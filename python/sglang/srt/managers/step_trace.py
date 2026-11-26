"""Per-step trace of a scheduler (SGLANG_STEP_TRACE_DIR): one JSON line per step with the loop start, forward start and
end times, every request in the batch with its role and token range, and the mix_dcp plan when there is one.
Read by dpcp-sim/exp1p1d/viz_steps.py."""
from __future__ import annotations

import json
import os
import time
from typing import TYPE_CHECKING, Callable, Dict, List, Optional

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch

DIR = os.environ.get("SGLANG_STEP_TRACE_DIR", "")


class StepTrace:
    def __init__(self, rank: int, cp_size: int):
        os.makedirs(DIR, exist_ok=True)
        self.f = open(os.path.join(DIR, f"rank{rank}-{os.getpid()}.jsonl"), "a", buffering=1)
        self.rank, self.cp = rank, cp_size
        self.t0 = self.t1 = 0.0

    def begin(self) -> None:
        self.t0 = time.time()

    def built(self) -> None:
        self.t1 = time.time()

    def record(self, batch: "ScheduleBatch", role: Optional[Callable] = None, plan: Optional[List[Dict]] = None) -> None:
        from sglang.srt.managers.mix_dcp_scheduler import _rid_hash

        reqs = []
        for r in batch.reqs:
            kind, rid = role(r) if role is not None else ("dp", None)
            reqs.append(dict(id=rid if rid is not None else _rid_hash(r.rid),
                             rid=None if kind == "helper" else str(r.rid)[:12], role=kind,
                             s=r.extend_range.start, e=r.extend_range.end, n=len(r.full_untruncated_fill_ids)))
        self.f.write(json.dumps(dict(rank=self.rank, cp=self.cp, t0=round(self.t0, 4), t1=round(self.t1, 4),
                                     t2=round(time.time(), 4), mode=str(batch.forward_mode).split(".")[-1],
                                     reqs=reqs, plan=plan or [])) + "\n")


def make(scheduler) -> Optional[StepTrace]:
    if not DIR:
        return None
    return StepTrace(scheduler.ps.tp_rank, getattr(scheduler.server_args, "attn_cp_size", 1) or 1)
