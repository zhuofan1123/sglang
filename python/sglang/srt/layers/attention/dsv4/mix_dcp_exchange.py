"""Segment exchanges of mix-dcp (the mixed DP/CP prefill) for DeepSeek-V4 under DP attention.

A request is cut into contiguous segments [s_k, s_{k+1}) that run on different DP ranks in the same forward.
On rank k the segment is an ordinary extend with prefix [0, s_k): the prefix is allocated locally (full KV pages, and
SWA pages for the last page before s_k) and filled during the forward, layer by layer:

* before a compressor runs, the previous segment's last compressor-input rows (kv_score) go to the next rank, which
  writes them into its ring state (C4 reads 4 rows across the boundary; C128 none when s_k % 128 == 0);
* after a compressor runs, every segment's compressed pages (C4 / C128 KV, indexer K) go to the later segments; the
  core compressor's exchange also carries the SWA page that ends at s_k from rank k-1 to rank k.

The last segment's rank (the holder) may already hold [0, s_0); it sends the pages of [have_k, s_0) that segment k
lacks (a helper keeps its copy while the request is split over several steps), and the ring rows and SWA page at s_0.
With ``SegPlan.side`` those prefix pages go on a side stream and communicator, all layers as soon as the step is
planned (``send_prefix``, before the batch is built), and each layer waits only for its own.

Boundaries are multiples of the KV page size, so whole pages move and nothing is re-indexed inside a page. Every rank
calls the same exchanges in the same order whenever the step has a plan, with empty parts on ranks that hold no
segment, and ``end_layer`` pads every layer to a fixed count for ranks that skip a compressor or the whole attention
(e.g. an idle forward), so the collectives stay matched."""
from __future__ import annotations

import dataclasses
import os
from typing import Dict, List, Optional

import torch
import torch.distributed as dist

C4_RING_ROWS = 4
_DEBUG = os.environ.get("SGLANG_MIX_DCP_DEBUG") == "1"


@dataclasses.dataclass
class SegGroup:
    """One split request: segment j covers [bounds[j], bounds[j+1]) on DP rank ranks[j] and already holds the prefix
    [0, have[j]); [0, bounds[0]) is on ranks[-1]."""

    bounds: List[int]
    ranks: List[int]
    have: Optional[List[int]] = None
    local: int = -1      # segment held by this rank, -1 if none
    batch_idx: int = -1  # index of that request in this rank's batch
    cache: dict = dataclasses.field(default_factory=dict, repr=False)

    @property
    def holder(self) -> int:
        return self.ranks[-1]

    def held(self, j: int) -> int:
        return self.have[j] if self.have else 0

    def sends_prefix(self) -> bool:
        return len(self.ranks) > 1 and any(self.held(j) < self.bounds[0] for j in range(len(self.ranks) - 1))


@dataclasses.dataclass
class SegPlan:
    groups: List[SegGroup]
    rank: int
    world: int
    side: bool = False
    side_events: Dict[int, torch.cuda.Event] = dataclasses.field(default_factory=dict, repr=False)

    def active(self) -> List[SegGroup]:
        return [g for g in self.groups if g.local >= 0]


_current: Optional[SegPlan] = None
_side_group = None
_side_stream: Optional[torch.cuda.Stream] = None
_early = None  # (pool, per-layer events) of the prefix transfer started by send_prefix


def set_current(plan: Optional[SegPlan]) -> None:
    """Plan of the step being run on this rank (read by idle forwards, which carry no batch plan)."""
    global _current, _early
    _current = plan
    if plan is None:
        _early = None


def get_plan(forward_batch) -> Optional[SegPlan]:
    plan = getattr(forward_batch, "mix_dcp", None)
    return plan if plan is not None else _current


def init_side_group(ranks: List[int]) -> None:
    """Communicator for the prefix transfer; every process of the default group must call it."""
    global _side_group
    _side_group = dist.new_group(ranks=ranks, backend="nccl")


def warm_up(world: int) -> None:
    """Create the NCCL communicators and every pair's connections while GPU memory is still free: NCCL allocates
    them outside the PyTorch allocator on first use, which fails once serving has filled the GPU."""
    x = torch.zeros(world, dtype=torch.uint8, device=torch.cuda.current_device())
    for group in [_group()] + ([_side_group] if _side_group is not None else []):
        out = torch.empty_like(x)
        dist.all_to_all_single(out, x, [1] * world, [1] * world, group=group)
    torch.cuda.synchronize()


def side_available() -> bool:
    return _side_group is not None


def _group():
    from sglang.srt.distributed import get_tp_group

    return get_tp_group().device_group


def _a2a(plan: SegPlan, send: Dict[int, List[torch.Tensor]], recv_bytes: Dict[int, int], device, group=None,
         count=True) -> Dict[int, torch.Tensor]:
    """All-to-all of uint8 payloads; every rank must call it, with empty parts where it has nothing."""
    empty = torch.empty(0, dtype=torch.uint8, device=device)
    parts = [torch.cat([t.reshape(-1) for t in send[r]]) if send.get(r) else empty for r in range(plan.world)]
    in_splits = [p.numel() for p in parts]
    out_splits = [recv_bytes.get(r, 0) for r in range(plan.world)]
    out = torch.empty(sum(out_splits), dtype=torch.uint8, device=device)
    if count:
        global _layer_calls
        _layer_calls += 1
    dist.all_to_all_single(out, torch.cat(parts) if sum(in_splits) else empty, out_splits, in_splits,
                           group=group if group is not None else _group())
    if _DEBUG:
        print(f"mix_dcp a2a rank {plan.rank} send {in_splits} recv {out_splits}", flush=True)
    res, off = {}, 0
    for r, n in enumerate(out_splits):
        if n:
            res[r] = out[off:off + n]
        off += n
    return res


class _Parts:
    """Send lists per destination and receive bookkeeping per source, in the order both sides add them."""

    def __init__(self):
        self.send: Dict[int, List[torch.Tensor]] = {}
        self.items = []
        self.bytes: Dict[int, int] = {}

    def put(self, dst: int, t: torch.Tensor) -> None:
        self.send.setdefault(dst, []).append(t)

    def get(self, src: int, n: int, write) -> None:
        self.items.append((src, n, write))
        self.bytes[src] = self.bytes.get(src, 0) + n

    def run(self, plan: SegPlan, device, group=None, count=True) -> None:
        got = _a2a(plan, self.send, self.bytes, device, group, count)
        taken: Dict[int, int] = {}
        for src, n, write in self.items:
            o = taken.get(src, 0)
            write(got[src][o:o + n])
            taken[src] = o + n


def _row(backend, forward_batch, g: SegGroup) -> torch.Tensor:
    row = g.cache.get("row")
    if row is None:
        if g.batch_idx >= forward_batch.batch_size:
            raise RuntimeError(f"mix_dcp: plan index {g.batch_idx} outside the forward batch "
                               f"{forward_batch.batch_size} {forward_batch.forward_mode} plan {g}")
        row = g.cache["row"] = backend.req_to_token[forward_batch.req_pool_indices[g.batch_idx]]
    return row


def _pages(row: torch.Tensor, g: SegGroup, lo: int, hi: int, page_size: int) -> torch.Tensor:
    key = ("p", lo, hi)
    pages = g.cache.get(key)
    if pages is None:
        pages = g.cache[key] = (row[lo:hi:page_size] // page_size).long()
    return pages


def _extend_end(forward_batch, g: SegGroup) -> int:
    end = g.cache.get("end")
    if end is None:
        lens = forward_batch.extend_seq_lens_cpu
        end = g.cache["end"] = sum(lens[: g.batch_idx + 1])
    return end


def _state_locs(backend, g: SegGroup, state_pool, row: torch.Tensor, start: int, end: int) -> torch.Tensor:
    key = ("s", state_pool.swa_page_size, state_pool.ring_size, start)
    locs = g.cache.get(key)
    if locs is None:
        pos = torch.arange(start, end, device=row.device)
        swa_loc = backend.token_to_kv_pool.full_to_swa_index_mapping[row[pos].long()]
        locs = g.cache[key] = state_pool.translate_from_swa_loc_to_state_loc(swa_loc.long())
    return locs


def _swa_page(backend, g: SegGroup, row: torch.Tensor, e: int) -> torch.Tensor:
    key = ("w", e)
    page = g.cache.get(key)
    if page is None:
        pool = backend.token_to_kv_pool
        swa_page = pool.swa_page_size
        page = g.cache[key] = (pool.full_to_swa_index_mapping[row[e - swa_page].long()] // swa_page).long().view(1)
    return page


def ring_exchange(backend, forward_batch, kv_score_input: torch.Tensor, state_pool, ratio: int) -> None:
    """Copy the compressor-input rows just before each segment into that segment's ring before compressing."""
    plan = get_plan(forward_batch)
    if plan is None:
        return
    if ratio != 4:
        for g in plan.groups:
            assert all(b % 128 == 0 for b in g.bounds[:-1]), "C128 needs 128-aligned segment boundaries"
        return
    buf = state_pool.kv_score_buffer.kv_score
    n = C4_RING_ROWS * buf[0].nbytes
    parts = _Parts()
    for g in plan.active():
        k, m = g.local, len(g.ranks)
        row = _row(backend, forward_batch, g)
        b0 = g.bounds[0]
        if b0 > 0 and k == m - 1 and m > 1:
            parts.put(g.ranks[0],
                      buf[_state_locs(backend, g, state_pool, row, b0 - C4_RING_ROWS, b0)].contiguous().view(torch.uint8))
        if k + 1 < m:
            end = _extend_end(forward_batch, g)
            parts.put(g.ranks[k + 1], kv_score_input[end - C4_RING_ROWS:end].contiguous().view(torch.uint8))
        src = g.ranks[k - 1] if k > 0 else (g.holder if b0 > 0 and m > 1 else None)
        if src is not None:
            s = g.bounds[k]
            locs = _state_locs(backend, g, state_pool, row, s - C4_RING_ROWS, s)

            def write(data, locs=locs):
                buf[locs] = data.view(buf.dtype).view(C4_RING_ROWS, -1)

            parts.get(src, n, write)
    parts.run(plan, kv_score_input.device)


def _page_parts(parts: _Parts, row_of, plan: SegPlan, buf: torch.Tensor, page_size: int, prefix: bool,
                own: bool = True) -> None:
    u8 = buf.view(torch.uint8).view(buf.shape[0], -1)
    page_bytes = u8.shape[1]

    def receive(src, pages):
        def write(data, pages=pages):
            u8[pages] = data.view(pages.numel(), page_bytes)

        parts.get(src, pages.numel() * page_bytes, write)

    for g in plan.active():
        row = row_of(g)
        k, m = g.local, len(g.ranks)
        b0 = g.bounds[0]
        if prefix and m > 1:
            if k == m - 1:
                for j in range(m - 1):
                    if g.held(j) < b0:
                        parts.put(g.ranks[j], u8[_pages(row, g, g.held(j), b0, page_size)])
            elif g.held(k) < b0:
                receive(g.holder, _pages(row, g, g.held(k), b0, page_size))
        if not own:
            continue
        s, e = g.bounds[k], g.bounds[k + 1]
        pages = _pages(row, g, s, e, page_size)
        for j in range(k + 1, m):
            parts.put(g.ranks[j], u8[pages])
        for j in range(k):
            receive(g.ranks[j], _pages(row, g, g.bounds[j], g.bounds[j + 1], page_size))


def _swa_parts(parts: _Parts, backend, forward_batch, plan: SegPlan, buf: torch.Tensor) -> None:
    u8 = buf.view(torch.uint8).view(buf.shape[0], -1)
    page_bytes = u8.shape[1]
    for g in plan.active():
        row = _row(backend, forward_batch, g)
        k, m = g.local, len(g.ranks)
        b0 = g.bounds[0]
        if b0 > 0 and k == m - 1 and m > 1:
            parts.put(g.ranks[0], u8[_swa_page(backend, g, row, b0)])
        if k + 1 < m:
            parts.put(g.ranks[k + 1], u8[_swa_page(backend, g, row, g.bounds[k + 1])])
        src = g.ranks[k - 1] if k > 0 else (g.holder if b0 > 0 and m > 1 else None)
        if src is not None:
            page = _swa_page(backend, g, row, g.bounds[k])

            def write(data, page=page):
                u8[page] = data.view(1, page_bytes)

            parts.get(src, page_bytes, write)


def page_exchange(backend, forward_batch, buf: torch.Tensor, page_size: int,
                  swa_buf: Optional[torch.Tensor] = None) -> None:
    """Send this rank's segment pages of a page-major buffer (row = one KV page) to every later segment, the holder's
    missing prefix pages to the other segments (unless they go on the side stream), and with ``swa_buf`` the SWA page
    that ends at each boundary to the segment after it."""
    plan = get_plan(forward_batch)
    if plan is None:
        return
    parts = _Parts()
    _page_parts(parts, lambda g: _row(backend, forward_batch, g), plan, buf, page_size, prefix=not plan.side)
    if swa_buf is not None:
        _swa_parts(parts, backend, forward_batch, plan, swa_buf)
    parts.run(plan, buf.device)


def swa_exchange(backend, forward_batch, buf: torch.Tensor) -> None:
    """SWA page exchange alone, for layers without a compressor."""
    plan = get_plan(forward_batch)
    if plan is None:
        return
    parts = _Parts()
    _swa_parts(parts, backend, forward_batch, plan, buf)
    parts.run(plan, buf.device)


def _send_prefix(plan: SegPlan, pool, row_of) -> Dict[int, torch.cuda.Event]:
    """Send the holders' prefix pages of every layer on the side stream; returns each layer's completion event."""
    global _side_stream
    device = pool.full_to_swa_index_mapping.device
    if _side_stream is None:
        _side_stream = torch.cuda.Stream(device=device)
    for g in plan.active():
        m, b0 = len(g.ranks), g.bounds[0]
        for j in (range(m - 1) if g.local == m - 1 else [g.local]):
            if g.held(j) < b0:
                _pages(row_of(g), g, g.held(j), b0, pool.page_size)
    _side_stream.wait_stream(torch.cuda.current_stream())
    events = {}
    with torch.cuda.stream(_side_stream):
        for layer_id in range(pool._stage_start, pool._stage_end):
            ratio, cid, cpool = pool.layer_mapping[layer_id]
            if cpool is None:
                continue
            parts = _Parts()
            _page_parts(parts, row_of, plan, cpool.kv_buffer[cid], pool.page_size, True, False)
            if ratio == 4:
                _page_parts(parts, row_of, plan, pool.c4_indexer_kv_pool.index_k_with_scale_buffer[cid],
                            pool.page_size, True, False)
            parts.run(plan, device, group=_side_group, count=False)
            events[layer_id] = _side_stream.record_event()
    return events


def send_prefix(plan: SegPlan, pool, rows: Dict[int, torch.Tensor]) -> None:
    """With ``plan.side``: start the prefix transfer right after planning; every rank calls it once per planned step.
    ``rows[id(g)]`` = this rank's KV slots of the request from position 0 (owner: cached prefix, helper: its
    allocated prefix). The forward picks the events up in ``start_prefix``."""
    global _early
    _early = None
    if plan.side and any(g.sends_prefix() for g in plan.groups):
        _early = pool, _send_prefix(plan, pool, lambda g: rows[id(g)])


def start_prefix(forward_batch, backend) -> None:
    """With ``plan.side``: attach the transfer ``send_prefix`` started, or send the prefix pages now, before the
    layers run."""
    global _early
    plan = get_plan(forward_batch)
    if plan is None or not plan.side or not any(g.sends_prefix() for g in plan.groups):
        return
    if _early is not None:
        (pool, plan.side_events), _early = _early, None
        assert pool is backend.token_to_kv_pool, "mix_dcp: prefix sent from another KV pool"
        return
    plan.side_events = _send_prefix(plan, backend.token_to_kv_pool, lambda g: _row(backend, forward_batch, g))


# All-to-alls per attention layer on the TP group: C4 = indexer ring, indexer pages, core ring, core pages + SWA;
# C128 = core pages + SWA (its ring needs no rows); SWA-only = SWA.
_LAYER_CALLS = {4: 4, 128: 1, 0: 1}
_layer_calls = 0


def begin_layer(forward_batch=None, layer_id: int = -1) -> None:
    global _layer_calls
    _layer_calls = 0
    if forward_batch is not None:
        plan = get_plan(forward_batch)
        if plan is not None and plan.side_events:
            ev = plan.side_events.get(layer_id)
            if ev is not None:
                torch.cuda.current_stream().wait_event(ev)


def end_layer(forward_batch, compress_ratio: int, device) -> None:
    """Pad with empty all-to-alls to the layer's fixed count: ranks that skip a compressor or the whole attention
    (idle, padded idle, empty batch) still match the others' collectives."""
    plan = get_plan(forward_batch)
    if plan is None:
        return
    want = _LAYER_CALLS[compress_ratio]
    assert _layer_calls <= want, (_layer_calls, want)
    while _layer_calls < want:
        _a2a(plan, {}, {}, device)
