# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Mega-MoE forward path and expert-weight prep shared by Deepseek V2/V4."""

from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.attention.dsv4 import (
    mega_moe_pre_dispatch,
    mega_moe_pre_dispatch_sm90,
)
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
from sglang.srt.layers.dp_attention import get_dp_global_num_tokens
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.models.deepseek_common.utils import _device_sm
from sglang.srt.server_args import get_global_server_args

if TYPE_CHECKING:
    from deep_gemm import SymmBuffer

    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE


_MEGA_MOE_SYMM_BUFFER: dict = {}
_SM120_ROUTED_MOE_STATE: dict = {}
_MEGA_MOE_DG_ENV_APPLIED = False


@dataclass(frozen=True)
class _MegaMoeArchConfig:
    name: str
    deep_gemm_entry: str
    run_recipe: tuple[int, int, int]
    scale_recipe: tuple[int, int]
    pre_dispatch_group_size: int
    fp4_weight_packed: bool
    uses_raw_fp32_scales: bool
    use_dp_max_tokens: bool
    fold_routed_scaling_in_pre_dispatch: bool
    uses_sm120_routed_api: bool = False


_SM90_FP8_CONFIG = _MegaMoeArchConfig(
    name="sm90_fp8",
    deep_gemm_entry="fp8_mega_moe",
    run_recipe=(128, 128, 128),
    scale_recipe=(128, 128),
    pre_dispatch_group_size=128,
    fp4_weight_packed=False,
    uses_raw_fp32_scales=True,
    use_dp_max_tokens=True,
    fold_routed_scaling_in_pre_dispatch=True,
)
_SM100_FP8_FP4_CONFIG = _MegaMoeArchConfig(
    name="sm100_fp8_fp4",
    deep_gemm_entry="fp8_fp4_mega_moe",
    run_recipe=(1, 1, 32),
    scale_recipe=(1, 32),
    pre_dispatch_group_size=32,
    fp4_weight_packed=True,
    uses_raw_fp32_scales=False,
    use_dp_max_tokens=False,
    fold_routed_scaling_in_pre_dispatch=False,
)
_SM90_MXFP4_CONFIG = _MegaMoeArchConfig(
    name="sm90_mxfp4",
    deep_gemm_entry="mxfp4_mega_moe",
    run_recipe=(1, 1, 32),
    scale_recipe=(1, 32),
    # 128, not the weight group size 32: SM90 activation quantization is
    # group-128 regardless of weight format; group 32 is weight-scale only.
    pre_dispatch_group_size=128,
    fp4_weight_packed=True,
    uses_raw_fp32_scales=True,
    use_dp_max_tokens=True,
    fold_routed_scaling_in_pre_dispatch=True,
)
_SM120_FP8_FP4_CONFIG = _MegaMoeArchConfig(
    name="sm120_fp8_fp4",
    deep_gemm_entry="fp8_fp4_routed_moe_sm120",
    run_recipe=(1, 1, 32),
    scale_recipe=(1, 32),
    pre_dispatch_group_size=32,
    fp4_weight_packed=True,
    uses_raw_fp32_scales=False,
    use_dp_max_tokens=True,
    fold_routed_scaling_in_pre_dispatch=False,
    uses_sm120_routed_api=True,
)
_MEGA_MOE_ARCH_CONFIGS = {
    config.name: config
    for config in (
        _SM90_FP8_CONFIG,
        _SM90_MXFP4_CONFIG,
        _SM100_FP8_FP4_CONFIG,
        _SM120_FP8_FP4_CONFIG,
    )
}

MEGA_MOE_SUPPORTED_SM = (90, 100, 120)


def _select_mega_moe_arch_config(
    w13: torch.Tensor, w2: torch.Tensor
) -> Optional[_MegaMoeArchConfig]:
    if (
        _device_sm == 90
        and w13.dtype == torch.float8_e4m3fn
        and w2.dtype == torch.float8_e4m3fn
    ):
        return _SM90_FP8_CONFIG
    if (
        _device_sm == 100
        and w13.dtype == torch.int8
        and w2.dtype == torch.int8
    ):
        return _SM100_FP8_FP4_CONFIG
    if (
        _device_sm == 90
        and w13.dtype == torch.int8
        and w2.dtype == torch.int8
    ):
        return _SM90_MXFP4_CONFIG
    if (
        _device_sm == 120
        and w13.dtype == torch.int8
        and w2.dtype == torch.int8
    ):
        return _SM120_FP8_FP4_CONFIG
    return None


def _get_built_mega_moe_arch_config(experts) -> Optional[_MegaMoeArchConfig]:
    return _MEGA_MOE_ARCH_CONFIGS.get(getattr(experts, "_mega_moe_arch", None))


def _apply_mega_moe_dg_env() -> None:
    """Forward sglang's FP4/MXF4 opt-in flags to DeepGEMM via env vars.

    DeepGEMM reads `DG_USE_FP4_ACTS` (and `DG_USE_MXF4_KIND`) at host-function
    call time — both `get_symm_buffer_for_mega_moe` and `fp8_fp4_mega_moe`.
    Forwarding once at first use is sufficient (these are static config
    flags, not per-request state) and matches the `setdefault` pattern so
    explicit `DG_USE_*` overrides from outside still win.
    """
    global _MEGA_MOE_DG_ENV_APPLIED
    if _MEGA_MOE_DG_ENV_APPLIED:
        return
    if envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_USE_FP4_ACTS.get():
        os.environ.setdefault("DG_USE_FP4_ACTS", "1")
    if envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_USE_MXF4_KIND.get():
        os.environ.setdefault("DG_USE_MXF4_KIND", "1")
    _MEGA_MOE_DG_ENV_APPLIED = True


def _get_mega_moe_symm_buffer(
    group,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    config: _MegaMoeArchConfig,
) -> SymmBuffer:
    import deep_gemm

    key = (
        id(group),
        num_max_tokens_per_rank,
        num_experts,
        num_topk,
        hidden,
        intermediate_hidden,
        config.name,
    )
    buf = _MEGA_MOE_SYMM_BUFFER.get(key)
    if buf is None:
        if config.name == _SM90_FP8_CONFIG.name:
            get_symm_buffer = getattr(
                deep_gemm,
                "get_symm_buffer_for_sm90_mega_moe",
                None,
            )
            if get_symm_buffer is None:
                raise RuntimeError(
                    "DeepGEMM SM90 MegaMoE requires "
                    "get_symm_buffer_for_sm90_mega_moe; update DeepGEMM."
                )
        else:
            # mega.hpp's mxfp4_mega_moe checks against the generic sizing fn,
            # not the sm90-specific one, which undersizes the buffer here.
            get_symm_buffer = deep_gemm.get_symm_buffer_for_mega_moe
        buf = get_symm_buffer(
            group,
            num_experts,
            num_max_tokens_per_rank,
            num_topk,
            hidden,
            intermediate_hidden,
            use_fp8_dispatch=True,
            activation="swiglu",
        )
        _MEGA_MOE_SYMM_BUFFER[key] = buf
    return buf


def _ensure_mega_moe_symm_buffer(moe: "DeepseekV2MoE") -> SymmBuffer:
    from sglang.srt.distributed.parallel_state import get_moe_ep_group

    config = _get_built_mega_moe_arch_config(moe.experts)
    assert config is not None, "MegaMoE weights must be built before forward"

    return _get_mega_moe_symm_buffer(
        get_moe_ep_group().device_group,
        num_experts=moe.experts.num_experts,
        num_max_tokens_per_rank=(
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
        ),
        num_topk=moe.config.num_experts_per_tok + moe.num_fused_shared_experts,
        hidden=moe.config.hidden_size,
        intermediate_hidden=moe.config.moe_intermediate_size,
        config=config,
    )


def _get_dp_global_num_tokens_or_none() -> Optional[list[int]]:
    try:
        return get_dp_global_num_tokens()
    except AttributeError:
        return None


def _deep_gemm_supports_mega_moe_config(config: _MegaMoeArchConfig) -> bool:
    try:
        import deep_gemm
    except ImportError:
        return False
    if not hasattr(deep_gemm, config.deep_gemm_entry):
        return False
    if config.uses_sm120_routed_api:
        has_api = all(
            hasattr(deep_gemm, name)
            for name in ("SM120RoutedMoESession", "SM120RoutedMoEWorkspace")
        )
        has_kernel = getattr(
            getattr(deep_gemm, "_C", None),
            "has_sm120_routed_moe",
            lambda: False,
        )
        return has_api and has_kernel()
    return True


def _get_sm120_routed_moe_state(group):
    import deep_gemm

    device = torch.cuda.current_device()
    world_size = group.size()
    key = (id(group), device, world_size)
    state = _SM120_ROUTED_MOE_STATE.get(key)
    if state is None:
        # Materialize the torch NCCL communicator consumed by DeepGEMM GIN.
        torch.distributed.barrier(group=group, device_ids=[device])
        session = deep_gemm.SM120RoutedMoESession(group, device)
        workspace = deep_gemm.SM120RoutedMoEWorkspace(
            device=device,
            world_size=world_size,
        )
        state = (session, workspace)
        _SM120_ROUTED_MOE_STATE[key] = state
    return state


def _get_prefill_cp_size_or_one() -> int:
    try:
        from sglang.srt.layers.attention.dsa.utils import is_dsa_enable_prefill_cp
        from sglang.srt.runtime_context import get_parallel

        if is_dsa_enable_prefill_cp():
            return int(get_parallel().attn_cp_size)
    except Exception:
        return 1
    return 1


def _get_max_tokens_per_rank(global_num_tokens: list[int]) -> int:
    """Largest per-rank token count behind the DP-synced counts.

    Under DSA prefill CP one attention DP group spans all CP ranks, so the
    DP-synced counts are whole-sequence counts while each CP rank holds only
    its round-robin share; the collective launch must be sized to the largest
    share, not to the whole sequence.
    """
    global_max = max(global_num_tokens)
    cp_size = _get_prefill_cp_size_or_one()
    if cp_size > 1:
        global_max = -(-global_max // cp_size)
    return global_max


def _get_effective_num_tokens(config: _MegaMoeArchConfig, num_tokens: int) -> int:
    if not config.use_dp_max_tokens:
        return num_tokens
    global_num_tokens = _get_dp_global_num_tokens_or_none()
    if not global_num_tokens:
        effective_num_tokens = num_tokens
    else:
        effective_num_tokens = max(
            _get_max_tokens_per_rank(global_num_tokens), num_tokens
        )
    if (
        0 < effective_num_tokens < config.pre_dispatch_group_size
        and _get_disaggregation_mode_or_none() == "prefill"
    ):
        return config.pre_dispatch_group_size
    return effective_num_tokens



def _get_disaggregation_mode_or_none() -> Optional[str]:
    try:
        return getattr(get_global_server_args(), "disaggregation_mode", None)
    except ValueError:
        return None


def should_use_mega_moe(moe: "DeepseekV2MoE", hidden_states: torch.Tensor) -> bool:
    if not get_moe_a2a_backend().is_megamoe():
        return False
    if not getattr(moe.experts, "_mega_moe_weights_built", False):
        return False

    config = _get_built_mega_moe_arch_config(moe.experts)
    if config is None or not _deep_gemm_supports_mega_moe_config(config):
        return False
    if config.uses_sm120_routed_api:
        return True
    is_capture_mode = get_is_capture_mode()
    max_tokens_per_rank = _get_effective_num_tokens(config, hidden_states.shape[0])
    if is_capture_mode:
        return True
    cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    return max_tokens_per_rank <= cap


def forward_mega_moe(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    forward_batch: Optional[ForwardBatch] = None,
    input_ids_global: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    num_tokens = hidden_states.shape[0]

    sbo_overlap_flag = (
        moe.alt_stream is not None
        and moe.num_fused_shared_experts == 0
        and num_tokens > 0
        and get_is_capture_mode()
    )

    if sbo_overlap_flag:
        current_stream = torch.cuda.current_stream()
        moe.alt_stream.wait_stream(current_stream)
        shared_output = moe._forward_shared_experts(hidden_states)
        mega_stream_ctx = torch.cuda.stream(moe.alt_stream)
    else:
        shared_output = moe._forward_shared_experts(hidden_states)
        mega_stream_ctx = nullcontext()

    with mega_stream_ctx:
        y = _run_mega_routed(
            moe, hidden_states, forward_batch, input_ids_global, num_tokens
        )

    if sbo_overlap_flag:
        current_stream.wait_stream(moe.alt_stream)

    if shared_output is not None:
        y.add_(shared_output)
    return y


def _run_mega_routed(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    forward_batch: Optional[ForwardBatch],
    input_ids_global: Optional[torch.Tensor],
    num_tokens: int,
) -> torch.Tensor:
    import deep_gemm

    from sglang.srt.distributed.parallel_state import get_moe_ep_group

    config = _get_built_mega_moe_arch_config(moe.experts)
    assert config is not None, "MegaMoE weights must be built before forward"

    hidden_size = moe.config.hidden_size
    effective_num_tokens = _get_effective_num_tokens(config, num_tokens)
    if config.use_dp_max_tokens and effective_num_tokens == 0:
        if not config.uses_sm120_routed_api:
            _ensure_mega_moe_symm_buffer(moe)
        return hidden_states.new_empty((0, hidden_size))

    if num_tokens > 0:
        router_logits = moe.gate(hidden_states, forward_batch=forward_batch)
        topk_kwargs = {"input_ids": input_ids_global} if moe.is_hash else {}
        with get_global_expert_distribution_recorder().with_current_layer(
            moe.layer_id
        ):
            topk_output = moe.topk(
                hidden_states,
                router_logits,
                num_token_non_padded=(
                    forward_batch.num_token_non_padded
                    if forward_batch is not None
                    else None
                ),
                expert_location_dispatch_info=ExpertLocationDispatchInfo.init_new(
                    layer_id=moe.layer_id,
                ),
                **topk_kwargs,
            )
        topk_ids = topk_output.topk_ids
        topk_weights = topk_output.topk_weights
    else:
        topk_ids = None
        topk_weights = None

    if config.uses_sm120_routed_api:
        chunks = -(-effective_num_tokens // 8192)
        if chunks <= 1:
            return _run_sm120_routed(
                moe,
                hidden_states,
                topk_ids,
                topk_weights,
                effective_num_tokens,
            )
        size = -(-effective_num_tokens // chunks)
        outputs = []
        for c in range(chunks):
            start, end = min(c * size, num_tokens), min((c + 1) * size, num_tokens)
            outputs.append(
                _run_sm120_routed(
                    moe,
                    hidden_states[start:end],
                    topk_ids[start:end] if topk_ids is not None else None,
                    topk_weights[start:end] if topk_weights is not None else None,
                    min(size, effective_num_tokens - c * size),
                )
            )
        return torch.cat(outputs)

    moe_ep_group = get_moe_ep_group()
    ep_group = moe_ep_group.device_group
    num_experts = moe.experts.num_experts
    top_k = moe.config.num_experts_per_tok + moe.num_fused_shared_experts
    intermediate_size = moe.config.moe_intermediate_size
    num_max_tokens_per_rank = (
        envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    )
    assert effective_num_tokens <= num_max_tokens_per_rank, (
        f"mega MoE: effective_num_tokens={effective_num_tokens} exceeds cap "
        f"SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK="
        f"{num_max_tokens_per_rank}; raise the env var or shrink "
        f"cuda_graph_max_bs / chunked_prefill_size accordingly"
    )
    buf = _get_mega_moe_symm_buffer(
        ep_group,
        num_experts=num_experts,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        num_topk=top_k,
        hidden=hidden_size,
        intermediate_hidden=intermediate_size,
        config=config,
    )
    dispatch_num_tokens = effective_num_tokens if config.use_dp_max_tokens else num_tokens
    dispatch_hidden_states = hidden_states
    pad_dispatch_inputs = dispatch_num_tokens > num_tokens
    if pad_dispatch_inputs:
        dispatch_hidden_states = hidden_states.new_zeros(
            (dispatch_num_tokens, hidden_size)
        )
        if num_tokens > 0:
            dispatch_hidden_states[:num_tokens].copy_(hidden_states)

    if num_tokens > 0:
        topk_ids_in = topk_ids.to(torch.int32)
        topk_weights_in = topk_weights.to(torch.float32)
    else:
        topk_ids_in = hidden_states.new_empty((0, top_k), dtype=torch.int32)
        topk_weights_in = hidden_states.new_empty((0, top_k), dtype=torch.float32)
    if pad_dispatch_inputs:
        padded_topk_ids = hidden_states.new_full(
            (dispatch_num_tokens, top_k), -1, dtype=torch.int32
        )
        padded_topk_weights = hidden_states.new_zeros(
            (dispatch_num_tokens, top_k), dtype=torch.float32
        )
        if config.fold_routed_scaling_in_pre_dispatch:
            num_experts_per_rank = num_experts // moe_ep_group.world_size
            dummy_expert_base = moe_ep_group.rank_in_group * num_experts_per_rank
            dummy_expert_ids = torch.arange(
                dummy_expert_base,
                dummy_expert_base + top_k,
                device=hidden_states.device,
                dtype=torch.int32,
            )
            padded_topk_ids[num_tokens:, :].copy_(dummy_expert_ids)
        if num_tokens > 0:
            padded_topk_ids[:num_tokens].copy_(topk_ids_in)
            padded_topk_weights[:num_tokens].copy_(topk_weights_in)
        topk_ids_in = padded_topk_ids
        topk_weights_in = padded_topk_weights

    fused_routed_scaling = False

    if config.fold_routed_scaling_in_pre_dispatch:
        if moe.experts.should_fuse_routed_scaling_factor_in_topk:
            scale = 1.0
        else:
            scale = float(moe.routed_scaling_factor)
            fused_routed_scaling = True
        mega_moe_pre_dispatch_sm90(
            dispatch_hidden_states,
            topk_ids_in,
            topk_weights_in,
            buf.x,
            buf.x_sf,
            buf.topk_idx,
            buf.topk_weights,
            routed_scaling_factor=scale,
            quant_group_size=config.pre_dispatch_group_size,
        )
    elif envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_USE_FP4_ACTS.get():
        # FP4 path goes through DeepGEMM's mega_moe_pre_dispatch which
        # handles the E2M1 packing variant. The jit implementation
        # only emits FP8.
        deep_gemm.mega_moe_pre_dispatch(
            dispatch_hidden_states,
            topk_ids_in,
            topk_weights_in,
            buf.x,
            buf.x_sf,
            buf.topk_idx,
            buf.topk_weights,
            num_tokens=dispatch_num_tokens,
            group_size=config.pre_dispatch_group_size,
            use_fp4_acts=True,
        )
    else:
        mega_moe_pre_dispatch(
            dispatch_hidden_states,
            topk_ids_in,
            topk_weights_in,
            buf.x,
            buf.x_sf,
            buf.topk_idx,
            buf.topk_weights,
            quant_group_size=config.pre_dispatch_group_size,
        )

    y_num_tokens = (
        effective_num_tokens if config.use_dp_max_tokens else max(num_tokens, 1)
    )
    y = torch.empty(
        (y_num_tokens, hidden_size),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    swiglu_limit = getattr(moe.config, "swiglu_limit", None)
    if config.name == _SM90_MXFP4_CONFIG.name:
        # mxfp4_mega_moe has no recipe/activation kwargs (SwiGLU-only).
        deep_gemm.mxfp4_mega_moe(
            y,
            moe.experts.mega_l1_weights,
            moe.experts.mega_l2_weights,
            buf,
            activation_clamp=swiglu_limit,
            fast_math=True,
        )
    else:
        getattr(deep_gemm, config.deep_gemm_entry)(
            y,
            moe.experts.mega_l1_weights,
            moe.experts.mega_l2_weights,
            buf,
            recipe=config.run_recipe,
            activation="swiglu",
            activation_clamp=swiglu_limit,
            fast_math=True,
        )
    y = y[:num_tokens]

    if (
        not moe.experts.should_fuse_routed_scaling_factor_in_topk
        and not fused_routed_scaling
    ):
        y.mul_(moe.routed_scaling_factor)
    return y


def _run_sm120_routed(
    moe: "DeepseekV2MoE",
    hidden_states: torch.Tensor,
    topk_ids: Optional[torch.Tensor],
    topk_weights: Optional[torch.Tensor],
    effective_num_tokens: int,
) -> torch.Tensor:
    import deep_gemm

    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8_ue8m0,
    )
    from sglang.srt.distributed.parallel_state import get_moe_ep_group

    num_tokens, hidden_size = hidden_states.shape
    top_k = moe.config.num_experts_per_tok
    if not num_tokens <= effective_num_tokens <= 8192:
        raise ValueError(
            "SM120 MegaMoE effective token count must be in "
            f"[{num_tokens}, 8192], got {effective_num_tokens}"
        )

    if effective_num_tokens == num_tokens:
        assert topk_ids is not None and topk_weights is not None
        launch_hidden_states = hidden_states
        launch_topk_ids = topk_ids.to(dtype=torch.int64).contiguous()
        launch_topk_weights = topk_weights.to(dtype=torch.float32).contiguous()
    else:
        launch_hidden_states = hidden_states.new_zeros(
            (effective_num_tokens, hidden_size)
        )
        launch_topk_ids = torch.full(
            (effective_num_tokens, top_k),
            -1,
            dtype=torch.int64,
            device=hidden_states.device,
        )
        launch_topk_weights = torch.zeros(
            (effective_num_tokens, top_k),
            dtype=torch.float32,
            device=hidden_states.device,
        )
        launch_hidden_states[:num_tokens].copy_(hidden_states)
        if num_tokens > 0:
            assert topk_ids is not None and topk_weights is not None
            launch_topk_ids[:num_tokens].copy_(topk_ids.to(dtype=torch.int64))
            launch_topk_weights[:num_tokens].copy_(
                topk_weights.to(dtype=torch.float32)
            )

    x, x_scales = sglang_per_token_group_quant_fp8_ue8m0(
        launch_hidden_states.contiguous(),
        group_size=32,
    )
    ep_group = get_moe_ep_group().device_group
    session, workspace = _get_sm120_routed_moe_state(ep_group)
    # Align DP ranks before the collective GIN launch.
    torch.distributed.barrier(
        group=ep_group,
        device_ids=[hidden_states.device.index],
    )
    torch.cuda.synchronize(hidden_states.device)
    y = deep_gemm.fp8_fp4_routed_moe_sm120(
        session,
        workspace,
        x.contiguous(),
        x_scales.contiguous(),
        launch_topk_ids,
        launch_topk_weights,
        moe.experts.mega_l1_weights,
        moe.experts.mega_l2_weights,
    )[:num_tokens]
    if not moe.experts.should_fuse_routed_scaling_factor_in_topk:
        y.mul_(moe.routed_scaling_factor)
    return y


def _interleave_l1_weight_only(weight: torch.Tensor, gran: int = 8) -> torch.Tensor:
    num_groups, n, *rest = weight.shape
    half = n // 2
    gate = weight[:, :half].reshape(num_groups, half // gran, gran, *rest)
    up = weight[:, half:].reshape(num_groups, half // gran, gran, *rest)
    return torch.empty_like(weight).copy_(
        torch.stack([gate, up], dim=2).reshape(num_groups, n, *rest)
    )


def _transform_sm120_weight_scales(
    scales: torch.Tensor,
    *,
    mn: int,
    k: int,
    num_groups: int,
    interleave_gate_up: bool = False,
) -> torch.Tensor:
    from deep_gemm import transform_sf_into_required_layout

    if interleave_gate_up:
        scales = _interleave_l1_weight_only(scales)
    transformed = transform_sf_into_required_layout(
        scales.contiguous(),
        mn=mn,
        k=k,
        recipe=(1, 32),
        num_groups=num_groups,
        disable_ue8m0_cast=False,
    )
    transformed = transformed.transpose(-1, -2).contiguous()
    expected_shape = (num_groups, k // 128, mn)
    if tuple(transformed.shape) != expected_shape:
        raise RuntimeError(
            "DeepGEMM returned an incompatible SM120 weight-scale layout: "
            f"got {tuple(transformed.shape)}, expected {expected_shape}"
        )
    return transformed


def _interleave_mega_moe_gate_up(t: torch.Tensor, gran: int = 8) -> torch.Tensor:
    # Match DeepGEMM's L1 gate/up layout:
    # [gate: 0..7, up: 0..7, gate: 8..15, up: 8..15, ...].
    num_groups, n, *rest = t.shape
    half = n // 2
    gate = t[:, :half].reshape(num_groups, half // gran, gran, *rest)
    up = t[:, half:].reshape(num_groups, half // gran, gran, *rest)
    result = torch.stack([gate, up], dim=2).reshape(num_groups, n, *rest)
    return torch.empty_like(t).copy_(result)


def _interleave_mega_moe_l1_weights(
    l1_weights: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        _interleave_mega_moe_gate_up(l1_weights[0]),
        _interleave_mega_moe_gate_up(l1_weights[1]),
    )


def _transpose_mega_moe_sf_for_utccp(sf: torch.Tensor) -> torch.Tensor:
    num_groups, mn, packed_sf_k = sf.shape
    assert sf.dtype == torch.int and mn % 128 == 0
    result = (
        sf.reshape(num_groups, -1, 4, 32, packed_sf_k)
        .transpose(2, 3)
        .reshape(num_groups, mn, packed_sf_k)
    )
    return torch.empty_like(sf).copy_(result)


def _repack_sequential_nibbles_to_marlin(packed: torch.Tensor) -> torch.Tensor:
    # Checkpoint nibbles are sequentially packed; DeepGEMM's dequant expects
    # quantize_to_mxfp4's Marlin chunk-of-8 permutation instead.
    *outer_shape, half_k = packed.shape
    assert half_k % 4 == 0
    lo = packed & 0xF
    hi = (packed >> 4) & 0xF
    nibbles = torch.empty(*outer_shape, half_k * 2, dtype=torch.uint8, device=packed.device)
    nibbles.view(*outer_shape, half_k, 2)[..., 0] = lo
    nibbles.view(*outer_shape, half_k, 2)[..., 1] = hi
    chunks = nibbles.view(*outer_shape, half_k * 2 // 8, 8)
    return (
        (chunks[..., 4:8] | (chunks[..., 0:4] << 4))
        .to(torch.uint8)
        .view(*outer_shape, half_k)
        .contiguous()
    )


def build_mega_moe_experts_weights(experts) -> bool:
    from deep_gemm import (
        transform_sf_into_required_layout,
        transform_weights_for_mega_moe,
    )

    if getattr(experts, "_mega_moe_weights_built", False):
        return _get_built_mega_moe_arch_config(experts) is not None

    w13 = experts.w13_weight.data
    w13_sf_fp32 = experts.w13_weight_scale_inv.data
    w2 = experts.w2_weight.data
    w2_sf_fp32 = experts.w2_weight_scale_inv.data
    config = _select_mega_moe_arch_config(w13, w2)
    if config is None:
        return False

    if config.name == _SM90_MXFP4_CONFIG.name:
        # MXFP4's group-32 E8M0 scales need the raw packed/E8M0-byte
        # transform, not the generic fp8/nvfp4 path below.
        from deep_gemm import transform_mxfp4_weights_for_mega_moe_sm90

        # Re-encode fp32 back to the E8M0 byte before viewing as uint8.
        w13_sf_e8m0 = w13_sf_fp32.to(torch.float8_e8m0fnu)
        w2_sf_e8m0 = w2_sf_fp32.to(torch.float8_e8m0fnu)

        w13_marlin = _repack_sequential_nibbles_to_marlin(w13.view(torch.uint8))
        w2_marlin = _repack_sequential_nibbles_to_marlin(w2.view(torch.uint8))
        l1_weights, l2_weights = transform_mxfp4_weights_for_mega_moe_sm90(
            (w13_marlin, w13_sf_e8m0.view(torch.uint8)),
            (w2_marlin, w2_sf_e8m0.view(torch.uint8)),
        )
        experts.mega_l1_weights = l1_weights
        experts.mega_l2_weights = l2_weights
        experts._mega_moe_arch = config.name
        experts._mega_moe_weights_built = True
        return True

    num_groups, n1, half_k1 = w13.shape
    _, n2, half_k2 = w2.shape

    # FP4 weights are packed as int8 and have last dim K//2; FP8 weights use K.
    k_factor = 2 if config.fp4_weight_packed else 1
    k1 = half_k1 * k_factor
    k2 = half_k2 * k_factor

    if config.uses_sm120_routed_api and (
        num_groups not in (32, 64)
        or (n1, k1) != (4096, 4096)
        or (n2, k2) != (4096, 2048)
    ):
        raise ValueError(
            "SM120 MegaMoE requires the DeepSeek-V4 routed-expert layout "
            "(EP4/EP8, W1=[local_experts,4096,4096], "
            "W2=[local_experts,4096,2048]); got "
            f"W1=[{num_groups},{n1},{k1}], W2=[{num_groups},{n2},{k2}]"
        )

    scale_group_mn, scale_group_k = config.scale_recipe
    assert k1 % scale_group_k == 0 and k2 % scale_group_k == 0, (
        f"invalid mega-moe K/group_size: k1={k1}, k2={k2}, "
        f"group_k={scale_group_k}"
    )
    expected_n_groups_1 = (n1 + scale_group_mn - 1) // scale_group_mn
    expected_n_groups_2 = (n2 + scale_group_mn - 1) // scale_group_mn
    expected_k_groups_1 = k1 // scale_group_k
    expected_k_groups_2 = k2 // scale_group_k
    assert w13_sf_fp32.shape[1] == expected_n_groups_1, (
        f"w13 scale N groups mismatch: got {w13_sf_fp32.shape[1]}, "
        f"expected {expected_n_groups_1} (n1={n1}, group_mn={scale_group_mn})"
    )
    assert w2_sf_fp32.shape[1] == expected_n_groups_2, (
        f"w2 scale N groups mismatch: got {w2_sf_fp32.shape[1]}, "
        f"expected {expected_n_groups_2} (n2={n2}, group_mn={scale_group_mn})"
    )
    assert w13_sf_fp32.shape[2] == expected_k_groups_1, (
        f"w13 scale K groups mismatch: got {w13_sf_fp32.shape[2]}, "
        f"expected {expected_k_groups_1} (k1={k1}, group_k={scale_group_k})"
    )
    assert w2_sf_fp32.shape[2] == expected_k_groups_2, (
        f"w2 scale K groups mismatch: got {w2_sf_fp32.shape[2]}, "
        f"expected {expected_k_groups_2} (k2={k2}, group_k={scale_group_k})"
    )

    fix_mega_moe_memory = envs.SGLANG_OPT_FIX_MEGA_MOE_MEMORY.get()
    if config.uses_sm120_routed_api:
        if not _deep_gemm_supports_mega_moe_config(config):
            raise RuntimeError(
                "SM120 MegaMoE requires a DeepGEMM build with the routed-MoE API"
            )
        w13_interleaved = _interleave_l1_weight_only(w13)
        w13_sf = _transform_sm120_weight_scales(
            w13_sf_fp32,
            mn=n1,
            k=k1,
            num_groups=num_groups,
            interleave_gate_up=True,
        )
        w2_sf = _transform_sm120_weight_scales(
            w2_sf_fp32,
            mn=n2,
            k=k2,
            num_groups=num_groups,
        )
        experts.w13_weight.data = w13_interleaved
        experts.w13_weight_scale_inv.data = w13_sf
        experts.w2_weight_scale_inv.data = w2_sf
        experts.w13_weight_scale_inv.format_ue8m0 = True
        experts.w2_weight_scale_inv.format_ue8m0 = True
        experts.mega_l1_weights = (
            experts.w13_weight.data,
            experts.w13_weight_scale_inv.data,
        )
        experts.mega_l2_weights = (
            experts.w2_weight.data,
            experts.w2_weight_scale_inv.data,
        )
    elif fix_mega_moe_memory and config.name == _SM90_FP8_CONFIG.name:
        # SM90 shares both fp8 weights and block-(128, 128) FP32 scales with the
        # DeepEP grouped-GEMM path. SM90 has no UTCCP scale transpose, and its
        # scale tensors stay in checkpoint layout.
        w13_interleaved = _interleave_l1_weight_only(w13)
        experts.w13_weight.data = w13_interleaved
        experts.mega_l1_weights = (
            experts.w13_weight.data,
            experts.w13_weight_scale_inv.data,
        )
        experts.mega_l2_weights = (
            experts.w2_weight.data,
            experts.w2_weight_scale_inv.data,
        )
    else:
        w13_sf = transform_sf_into_required_layout(
            w13_sf_fp32,
            mn=n1,
            k=k1,
            recipe=config.scale_recipe,
            num_groups=num_groups,
            disable_ue8m0_cast=config.uses_raw_fp32_scales,
        )
        w2_sf = transform_sf_into_required_layout(
            w2_sf_fp32,
            mn=n2,
            k=k2,
            recipe=config.scale_recipe,
            num_groups=num_groups,
            disable_ue8m0_cast=config.uses_raw_fp32_scales,
        )

        if fix_mega_moe_memory and config.name == _SM100_FP8_FP4_CONFIG.name:
            from deep_gemm.mega import _interleave_l1_weights, _transpose_sf_for_utccp

            # Build the interleaved L1 weight + scale once; share the weight buffer
            # between `w13_weight.data` (normal deep-ep path) and `mega_l1_weights[0]`
            # (mega moe path). Mega moe additionally needs a UTCCP-transposed scale;
            # the deep-ep path consumes the non-transposed interleaved scale and a
            # swizzle-aware activation kernel. L2 weight is untouched by the mega
            # transform, so the existing `w2_weight.data` is shared directly.
            w13_interleaved, w13_sf_interleaved = _interleave_l1_weights(
                (w13, w13_sf)
            )
            w13_sf_utccp = _transpose_sf_for_utccp(w13_sf_interleaved)
            w2_sf_utccp = _transpose_sf_for_utccp(w2_sf)

            experts.w13_weight.data = w13_interleaved
            experts.w13_weight_scale_inv.data = w13_sf_interleaved
            experts.w2_weight_scale_inv.data = w2_sf
            experts.w13_weight_scale_inv.format_ue8m0 = True
            experts.w2_weight_scale_inv.format_ue8m0 = True

            experts.mega_l1_weights = (experts.w13_weight.data, w13_sf_utccp)
            experts.mega_l2_weights = (experts.w2_weight.data, w2_sf_utccp)
        else:
            transform_fn = transform_weights_for_mega_moe
            if config.name == _SM90_FP8_CONFIG.name:
                from deep_gemm import transform_weights_for_mega_moe_sm90

                transform_fn = transform_weights_for_mega_moe_sm90

            l1_pair, l2_pair = transform_fn((w13, w13_sf), (w2, w2_sf))
            experts.mega_l1_weights = l1_pair
            experts.mega_l2_weights = l2_pair

    experts._mega_moe_arch = config.name
    experts._mega_moe_weights_built = True
    return True
