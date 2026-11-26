"""Per-step planning of mix-dcp, the mixed DP/CP prefill: DP-attention ranks whose long requests are split into
segments that several ranks compute (segment context parallelism, layers/attention/dsv4/mix_dcp_exchange.py).

A step computes at most world x chunk tokens, shared out before admission (CPU all-gather) by SGLANG_MIX_DCP_ADMIT:

* fcfs (default): the ranks gather their demand, the tokens each would compute in arrival order, its chunked request
  first, at most world x chunk, and unsplittable requests at most ``hard``. If they want more than the step holds, it
  is shared max-min fairly: a rank that wants less than an equal share gets all of it, the others the same amount.
  Each rank then admits its own requests first come first served up to its share, the last one possibly chunked.
* edf (earliest deadline first): a request is due ``SLACK`` x its new tokens / the measured tokens per second after
  it is first seen. The ranks gather their earliest-due requests and give the step's tokens out in due order over all
  ranks, one chunked request per rank and unsplittable requests at most ``hard`` per rank; a rank's chunked request
  gets at least a page.

After admission the ranks all-gather what they admitted and run the same planner, which balances the token counts:
ranks above a level hand the leading tokens of their requests to ranks below it. The level starts at the larger of the
mean load and the largest load a rank cannot hand off, and rises a page at a time until the moves fit. Requests with
fewer than two pages in the step stay whole, segments are whole pages, and a helper takes rows only while its KV pool
holds the request's prefix and the rows. Moves take first the requests with the least prefix per movable row, give
them first to a helper that already holds their prefix and otherwise to the helper with the most room, so a request
goes to as few helpers as possible.

A split request keeps its rank (the owner): the owner computes the last segment and ends the step holding the whole KV
and the ring / SWA state, so PD transfer and its radix cache are unchanged. The other ranks (helpers) run their segment
as a transient request; a helper keeps its full pages while the request is still being prefilled, so the next step
sends it only the pages it lacks. Token ids of the helper segments go from the owner after planning (CPU all-to-all),
and the prefix pages start on the side stream right away, while the batch is built (mix_dcp_exchange.send_prefix).

Enabled with SGLANG_MIX_DCP=1 under DP attention (attention TP 1) with the overlap scheduler off.
SGLANG_MIX_DCP_HARD_TOKENS bounds the tokens a rank computes in a step (default 2 x chunk)."""
from __future__ import annotations

import dataclasses
import hashlib
import logging
import os
import time
from array import array
from contextlib import contextmanager
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

from sglang.srt.layers.attention.dsv4 import mix_dcp_exchange
from sglang.srt.layers.attention.dsv4.mix_dcp_exchange import SegGroup, SegPlan

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)

LAYERWISE_RESTORE = os.environ.get("FLEXKV_ENABLE_LAYERWISE_TRANSFER", "0") not in ("", "0")
SIDE = os.environ.get("SGLANG_MIX_DCP_SIDE", "1") != "0"  # prefix pages on a side stream; 0 sends them in the layers
ADMIT = os.environ.get("SGLANG_MIX_DCP_ADMIT", "fcfs")
assert ADMIT in ("fcfs", "edf"), f"SGLANG_MIX_DCP_ADMIT must be fcfs or edf, not {ADMIT}"
SLACK = 2.0
RETAIN_TOKENS = 262144  # most full pages a rank keeps for helper segments of requests still being prefilled
LOG_EVERY = 500
N_ITEMS = 16
N_RET = 8
N_CAND = 32
HDR = 8
F_SPLIT, F_CHUNKED = 1, 2


def enabled(server_args) -> bool:
    if os.environ.get("SGLANG_MIX_DCP") != "1":
        return False
    problems = []
    if not server_args.enable_dp_attention or server_args.tp_size != server_args.dp_size:
        problems.append("needs DP attention with attention TP 1")
    if not server_args.disable_overlap_schedule:
        problems.append("needs --disable-overlap-schedule")
    if server_args.page_size not in (None, 256):
        problems.append("needs 256-token pages")
    if getattr(server_args, "pp_size", 1) != 1:
        problems.append("no pipeline parallelism")
    if server_args.speculative_algorithm is not None:
        problems.append("no speculative decoding")
    if problems:
        logger.warning("SGLANG_MIX_DCP=1 ignored: " + "; ".join(problems))
        return False
    return True


def _rid_hash(rid) -> int:
    return int.from_bytes(hashlib.blake2b(str(rid).encode(), digest_size=8).digest(), "little") >> 1


def fair_share(demand: List[int], pool: int, page: int) -> List[int]:
    """Max-min fair split of a step's ``pool`` tokens: if the ranks want more, those that want less than an equal share
    get all of it and the others an equal share of the rest (whole pages)."""
    if sum(demand) <= pool:
        return list(demand)
    left, level = pool, 0.0
    order = sorted(demand)
    for i, d in enumerate(order):
        share = left / (len(order) - i)
        if d > share:
            level = share
            break
        left -= d
    return [d if d <= level else max(page, int(level) // page * page) for d in demand]


def edf_quota(cands, world: int, pool: int, hard: int, page: int) -> Dict[int, int]:
    """Tokens per request of this step from cands = [(due, rank, rid, need, flags)]: the pool in due order, at most
    one chunked request per rank (the one it has, else the first that does not fit whole), requests without F_SPLIT
    at most ``hard`` per rank; a rank's chunked request gets at least a page. Quotas are whole pages, as admission
    charges them (a quota short of a page would make admission chunk a request that should fit)."""
    left, fixed, quota = pool, [0] * world, {}
    partial = [False] * world
    for _, r, _, _, f in cands:
        partial[r] = partial[r] or bool(f & F_CHUNKED)
    for _, r, h, need, f in sorted(cands):
        if left <= 0:
            break
        need = -(-need // page) * page
        k = min(need, left if f & F_SPLIT else min(left, hard - fixed[r]))
        if k < need:
            if partial[r] and not f & F_CHUNKED:
                continue
            k = k // page * page
            if k < page:
                continue
            partial[r] = True
        elif f & F_CHUNKED:
            partial[r] = False
        if not f & F_SPLIT:
            fixed[r] += k
        quota[h] = k
        left -= k
    for _, r, h, need, f in cands:
        if f & F_CHUNKED and h not in quota:
            quota[h] = page
    return quota


@dataclasses.dataclass
class Item:
    owner: int
    rid: int
    p: int
    e: int
    n: int
    flags: int
    helpers: Dict[int, int] = dataclasses.field(default_factory=dict)  # rank -> rows, in position order

    @property
    def w(self) -> int:
        return self.e - self.p - sum(self.helpers.values())


@dataclasses.dataclass
class Report:
    tokens: int
    budget: int
    cap: int
    slots: int
    hard: int
    items: List[Item]
    have: Dict[int, int]


class Planner:
    """Deterministic: every rank runs it on the same gathered reports."""

    def __init__(self, reports: List[Report], page: int):
        self.r = reports
        self.page = page
        self.world = len(reports)
        self.tok = [rep.tokens for rep in reports]
        self.cap = [rep.cap for rep in reports]
        self.slots = [rep.slots for rep in reports]

    def floor(self, x) -> int:
        return int(x) // self.page * self.page

    def _have(self, it: Item, h: int) -> int:
        return self.r[h].have.get(it.rid, 0)

    def plan(self) -> Tuple[List[Item], List[Item]]:
        """Returns (split requests, requests only cut back on their owner)."""
        items = [it for rep in self.r for it in rep.items if it.flags & F_SPLIT]
        if not items:
            return [], []
        e0 = {id(it): it.e for it in items}
        fixed = list(self.tok)
        for it in items:
            fixed[it.owner] -= max(0, it.w - self.page)
        level = max(-(-sum(self.tok) // self.world), max(fixed))
        while level < max(self.tok):
            moves = self._fill(items, level)
            if moves is not None:
                for it, h, rows in moves:
                    self._give(it, h, rows)
                break
            level += self.page
        self._trim(items)
        out, cut = [], []
        for it in items:
            if it.e < it.n and it.e % self.page and self.floor(it.e) - it.p - sum(it.helpers.values()) >= 1:
                self.tok[it.owner] -= it.e - self.floor(it.e)
                it.e = self.floor(it.e)
            if it.helpers:
                out.append(it)
            elif it.e != e0[id(it)]:
                cut.append(it)
        return out, cut

    def _fill(self, items: List[Item], level: int) -> Optional[List[Tuple[Item, int, int]]]:
        """Moves (request, helper, rows) that bring every rank to ``level`` or below, or None if they do not fit."""
        tok, cap, slots = list(self.tok), list(self.cap), list(self.slots)
        moved: Dict[int, int] = {}
        joined = set()
        moves = []
        for o in sorted(range(self.world), key=lambda r: (-tok[r], r)):
            need = -(-(tok[o] - level) // self.page) * self.page
            if need <= 0:
                continue
            mine = sorted((it for it in items if it.owner == o),
                          key=lambda it: (it.p / max(1, it.w - self.page), it.rid))
            for it in mine:
                while need > 0:
                    left = self.floor(it.w - self.page - moved.get(id(it), 0))
                    if left < self.page:
                        break
                    best = None
                    for h in range(self.world):
                        if h == o:
                            continue
                        new = (id(it), h) not in joined
                        prefix = max(0, it.e - self._have(it, h)) if new else 0
                        if new and it.rid not in self.r[h].have and slots[h] < 1:
                            continue
                        room = self.floor(min(level, self.r[h].hard) - tok[h])
                        rows = self.floor(min(need, left, room, cap[h] - prefix))
                        if rows < self.page:
                            continue
                        key = (self._have(it, h) > 0, room, -h)
                        if best is None or key > best[0]:
                            best = (key, h, rows, prefix, new)
                    if best is None:
                        break
                    _, h, rows, prefix, new = best
                    if new and it.rid not in self.r[h].have:
                        slots[h] -= 1
                    joined.add((id(it), h))
                    cap[h] -= rows + prefix
                    tok[h] += rows
                    tok[o] -= rows
                    moved[id(it)] = moved.get(id(it), 0) + rows
                    need -= rows
                    moves.append((it, h, rows))
            if need > 0:
                return None
        return moves

    def _give(self, it: Item, h: int, rows: int) -> None:
        if h not in it.helpers:
            if it.rid not in self.r[h].have:
                self.slots[h] -= 1
            self.cap[h] -= max(0, it.e - self._have(it, h))
        self.cap[h] -= rows
        it.helpers[h] = it.helpers.get(h, 0) + rows
        self.tok[h] += rows
        self.tok[it.owner] -= rows

    def _trim(self, items: List[Item]) -> None:
        """A rank still over ``hard`` (its helpers had no room) gives back the end of its chunked request."""
        for it in items:
            o = it.owner
            over = self.tok[o] - self.r[o].hard
            if over <= 0 or not it.flags & F_CHUNKED or it.e >= it.n:
                continue
            s = it.p + sum(it.helpers.values())
            e = max(self.floor(it.e - over), self.floor(s) + self.page)
            if e < it.e:
                self.tok[o] -= it.e - e
                it.e = e


class MixDcpScheduler:
    def __init__(self, scheduler: "Scheduler"):
        self.s = scheduler
        self.rank = scheduler.ps.tp_rank
        self.world = scheduler.ps.tp_size
        self.page = scheduler.page_size
        self.chunk = scheduler.chunked_prefill_size
        self.hard = int(os.environ.get("SGLANG_MIX_DCP_HARD_TOKENS", 2 * self.chunk))
        self.step_budget = self.chunk
        assert self.page == 256, "segment boundaries assume 256-token pages"
        self.groups: List[Tuple[Item, SegGroup]] = []
        self.helpers: List["Req"] = []
        self.owned: Dict[int, "Req"] = {}
        self.owner_swa_free: List[Tuple["Req", int, int]] = []
        self.reported: Dict[int, "Req"] = {}
        self.retained: Dict[int, Tuple["Req", int]] = {}
        self.quota: Dict[int, int] = {}
        self.partial: set = set()
        self.blocked = False
        self.rate = float(self.world * self.chunk)  # tokens per second, a moving average over the steps
        self.t_step, self.step_tokens = time.monotonic(), 0
        self.budget_steps = 0
        self.synced = False
        self.steps = 0
        self.side = False
        if SIDE:
            from sglang.srt.distributed import get_tp_group

            mix_dcp_exchange.init_side_group(get_tp_group().ranks)
            self.side = mix_dcp_exchange.side_available()
        mix_dcp_exchange.warm_up(self.world)

    def floor(self, x) -> int:
        return int(x) // self.page * self.page

    # ---- this rank's own admission ----------------------------------------------------------------------------------

    def begin_step(self) -> None:
        self.synced = False
        self.groups, self.helpers, self.owned = [], [], {}
        self.owner_swa_free = []
        mix_dcp_exchange.set_current(None)
        now = time.monotonic()
        if self.step_tokens:
            self.rate = 0.9 * self.rate + 0.1 * self.step_tokens / max(1e-3, now - self.t_step)
        self.t_step, self.step_tokens = now, 0
        self.blocked = False
        if ADMIT == "edf":
            self._edf(now)
        else:
            self._budget()

    def admit_budget(self, chunk: int) -> int:
        if ADMIT == "edf":
            # a request cut to its quota ends the admission loop, so it goes after the whole ones
            def order(r):
                h = _rid_hash(r.rid)
                return 2 if h not in self.quota else int(h in self.partial), getattr(r, "mix_dcp_dl", float("inf"))

            self.s.waiting_queue.sort(key=order)
        return max(self.page, self.step_budget)

    @contextmanager
    def share(self, adder, req: Optional["Req"]):
        """edf: a request takes at most its quota of the step."""
        orig = adder.rem_chunk_tokens
        q = self.quota.get(_rid_hash(req.rid)) if ADMIT == "edf" and req is not None else None
        want = len(req.full_untruncated_fill_ids) - len(req.prefix_indices) - req.host_hit_length if q else 0
        lim = max(self.page, self.floor(q)) if q and want > q else None
        if lim is None or orig is None or lim >= orig:
            yield
            return
        adder.rem_chunk_tokens = lim
        try:
            yield
        finally:
            adder.rem_chunk_tokens = orig - (lim - adder.rem_chunk_tokens)

    def defer(self, adder, req: "Req") -> bool:
        """A request that would be a rank's second chunked request waits (under fcfs with everything behind it);
        under edf also a request without a quota."""
        want = len(req.full_untruncated_fill_ids) - len(req.prefix_indices) - req.host_hit_length
        chunked = self.s.chunked_req is not None or adder.new_chunked_req is not None
        if ADMIT == "edf":
            q = self.quota.get(_rid_hash(req.rid))
            return q is None or (want > q and chunked)
        if not self.blocked and chunked and adder.rem_chunk_tokens is not None:
            self.blocked = -(-want // self.page) * self.page > adder.rem_chunk_tokens
        return self.blocked

    def _edf(self, now: float) -> None:
        """Every rank calls it once per iteration, before admission: due times on first sight, then the quotas of the
        step from every rank's earliest-due requests."""
        s, mine = self.s, []
        c = s.chunked_req
        if c is not None and c.extend_range.end < len(c.full_untruncated_fill_ids):
            split = F_SPLIT if self._splittable(c, c.extend_range.end) else 0
            mine.append((getattr(c, "mix_dcp_dl", now), len(c.full_untruncated_fill_ids) - c.extend_range.end,
                         F_CHUNKED | split, c))
        for req in s.waiting_queue:
            if req is c or s.tree_cache.has_uncommitted_restore(req):
                continue
            new = self._new_tokens(req)
            if getattr(req, "mix_dcp_dl", None) is None:
                req.mix_dcp_dl = now + SLACK * new / self.rate
            split = new >= 2 * self.page and self._splittable(req, len(req.prefix_indices) + req.host_hit_length)
            mine.append((req.mix_dcp_dl, new, F_SPLIT if split else 0, req))
        mine = sorted(mine, key=lambda x: (-(x[2] & F_CHUNKED), x[0]))[:N_CAND]
        flat = [v for dl, need, f, req in mine for v in (int(dl * 1e6), _rid_hash(req.rid), need, f)]
        t = torch.tensor([len(mine)] + flat + [0] * (4 * (N_CAND - len(mine))), dtype=torch.int64)
        out = [torch.empty_like(t) for _ in range(self.world)]
        dist.all_gather(out, t, group=s.tp_cpu_group)
        cands = []
        for r, o in enumerate(out):
            v = o.tolist()
            cands += [(v[1 + 4 * i], r, v[2 + 4 * i], v[3 + 4 * i], v[4 + 4 * i]) for i in range(v[0])]
        quota = edf_quota(cands, self.world, self.world * self.chunk, self.hard, self.page)
        self.quota = {h: quota[h] for _, r, h, _, _ in cands if r == self.rank and h in quota}
        self.partial = {h for _, r, h, need, _ in cands if r == self.rank and quota.get(h, need) < need}
        self.step_budget = sum(self.quota.values())
        if cands:
            self.budget_steps += 1
            if self.rank == 0 and (self.budget_steps <= 5 or self.budget_steps % LOG_EVERY == 0):
                tok = [sum(quota.get(h, 0) for _, r2, h, _, _ in cands if r2 == r) for r in range(self.world)]
                logger.info(f"mix_dcp edf {self.budget_steps}: {len(cands)} candidates, {len(quota)} admitted, "
                            f"tokens {tok}, rate {self.rate:.0f}/s")

    def _new_tokens(self, req: "Req") -> int:
        """Tokens a waiting request needs, from its cached prefix at first sight (the match admission repeats)."""
        new = getattr(req, "mix_dcp_new", None)
        if new is None:
            req.init_next_round_input(self.s.tree_cache)
            new = req.mix_dcp_new = max(1, len(req.full_untruncated_fill_ids) - len(req.prefix_indices)
                                      - req.host_hit_length)
        return new

    def _budget(self) -> None:
        """Every rank calls it once per iteration, before admission: this rank's share of the step's world x chunk
        tokens, from every rank's first-come-first-served demand."""
        s, pool = self.s, self.world * self.chunk
        demand = fixed = 0
        c = s.chunked_req
        if c is not None and c.extend_range.end < len(c.full_untruncated_fill_ids):
            demand = len(c.full_untruncated_fill_ids) - c.extend_range.end
            if not self._splittable(c, c.extend_range.end):
                demand = fixed = min(demand, self.hard)
        for req in s.waiting_queue:
            if demand >= pool:
                break
            if req is c or s.tree_cache.has_uncommitted_restore(req):
                continue
            new = -(-self._new_tokens(req) // self.page) * self.page
            if new < 2 * self.page or not self._splittable(req, len(req.prefix_indices) + req.host_hit_length):
                if fixed + new > self.hard:
                    break
                fixed += new
            demand += new
        t = torch.tensor([min(demand, pool)], dtype=torch.int64)
        out = [torch.empty_like(t) for _ in range(self.world)]
        dist.all_gather(out, t, group=s.tp_cpu_group)
        want = [int(x.item()) for x in out]
        share = fair_share(want, pool, self.page)
        self.step_budget = share[self.rank]
        if any(want):
            self.budget_steps += 1
            if self.rank == 0 and (self.budget_steps <= 5 or self.budget_steps % LOG_EVERY == 0):
                logger.info(f"mix_dcp budget {self.budget_steps}: want {want} get {share}")

    def _splittable(self, req: "Req", start: Optional[int] = None) -> bool:
        n = len(req.full_untruncated_fill_ids)
        start = req.extend_range.start if start is None else start
        return (start % self.page == 0
                and not (req.return_logprob and 0 <= req.logprob_start_len < n)
                and not (LAYERWISE_RESTORE and (req.req_pool_idx is None and req.host_hit_length
                                                or self.s.tree_cache.has_uncommitted_restore(req)))
                and req.multimodal_inputs is None
                and getattr(req, "input_embeds", None) is None
                and getattr(req, "positional_embed_overrides", None) is None
                and getattr(req, "lora_id", None) is None
                and not getattr(req, "return_hidden_states", False)
                and getattr(req, "session", None) is None)

    # ---- gather and plan ------------------------------------------------------------------------------------------

    def _capacity(self, own_tokens: int, new_reqs: int) -> Tuple[int, int]:
        alloc = self.s.token_to_kv_pool_allocator
        tree = self.s.tree_cache
        full = alloc.full_available_size() if hasattr(alloc, "full_available_size") else alloc.available_size()
        swa = alloc.swa_available_size() if hasattr(alloc, "swa_available_size") else full
        try:
            full += tree.full_evictable_size()
            swa += tree.swa_evictable_size()
        except Exception:
            full += tree.evictable_size()
        cap = min(full - own_tokens, swa - own_tokens) - 8 * self.page
        slots = self.s.req_to_token_pool.available_size() - new_reqs
        return max(0, cap), max(0, slots)

    def _report(self, reqs: List["Req"], chunked: List["Req"], can_help: bool) -> torch.Tensor:
        t = torch.zeros(HDR + 6 * N_ITEMS + 2 * N_RET, dtype=torch.int64)
        tokens = sum(r.extend_range.end - r.extend_range.start for r in reqs)
        cap, slots = self._capacity(tokens, sum(1 for r in reqs if r.req_pool_idx is None))
        if not can_help:
            cap = slots = 0
        items = []
        for r in reqs:
            p, e, n = r.extend_range.start, r.extend_range.end, len(r.full_untruncated_fill_ids)
            if e - p < 2 * self.page or not self._splittable(r):
                continue
            chunk = e < n and any(r is c for c in chunked)
            items.append((e - p, r, p, e, n, F_SPLIT | (F_CHUNKED if chunk else 0)))
        items.sort(key=lambda x: -x[0])
        items = items[:N_ITEMS]
        ret = list(self.retained.items())[:N_RET]
        self.reported = {}
        t[:HDR] = torch.tensor([1, tokens, self.step_budget, cap, slots, len(items), len(ret), self.hard])
        for i, (_, r, p, e, n, flags) in enumerate(items):
            h = _rid_hash(r.rid)
            self.reported[h] = r
            t[HDR + 6 * i:HDR + 6 * i + 6] = torch.tensor([h, p, e, n, flags, 0])
        for i, (h, (_, v)) in enumerate(ret):
            t[HDR + 6 * N_ITEMS + 2 * i:HDR + 6 * N_ITEMS + 2 * i + 2] = torch.tensor([h, v])
        return t

    @staticmethod
    def _parse(rank: int, t: torch.Tensor) -> Report:
        v = t.tolist()
        items = [Item(rank, *v[HDR + 6 * i:HDR + 6 * i + 5]) for i in range(v[5])]
        have = {v[HDR + 6 * N_ITEMS + 2 * i]: v[HDR + 6 * N_ITEMS + 2 * i + 1] for i in range(v[6])}
        return Report(tokens=v[1], budget=v[2], cap=v[3], slots=v[4], hard=v[7], items=items, have=have)

    def apply(self, adder, reqs: List["Req"], chunked: List["Req"], can_help: bool = True) -> None:
        """Gather, plan and apply; every rank calls it exactly once per iteration, before its prefill batch is
        allocated (``reqs`` = its admitted requests, ``chunked`` = those still chunked after this step)."""
        assert not self.synced
        self.synced = True
        tokens = sum(r.extend_range.end - r.extend_range.start for r in reqs)
        for req in chunked:
            p, e, n = req.extend_range.start, req.extend_range.end, len(req.full_untruncated_fill_ids)
            if tokens > self.hard and not self._splittable(req) and self.floor(e - (tokens - self.hard)) > p:
                cut = self.floor(e - (tokens - self.hard))
                tokens -= e - cut
                e = cut
            if e < n and e % self.page and self.floor(e) > p:
                e = self.floor(e)
            if e != req.extend_range.end:
                req.set_extend_range(p, e)
        self._trim_retained()
        mine = self._report(reqs, chunked, can_help)
        out = [torch.empty_like(mine) for _ in range(self.world)]
        dist.all_gather(out, mine, group=self.s.tp_cpu_group)
        reports = [self._parse(r, out[r]) for r in range(self.world)]
        self.step_tokens = sum(rep.tokens for rep in reports)
        live = {it.rid for rep in reports for it in rep.items}
        for h in [h for h in self.retained if h not in live]:
            self._drop_retained(h)
        plan, cut = Planner(reports, self.page).plan()
        for it in cut:
            if it.owner == self.rank:
                self.reported[it.rid].set_extend_range(it.p, it.e)
        if not plan:
            return
        self.steps += 1
        if self.steps <= 20 or self.steps % 100 == 0:
            logger.info(f"mix_dcp step {self.steps}: " + "; ".join(
                f"{it.rid % 10**6} r{it.owner} [{it.p},{it.e}) helpers {it.helpers}" for it in plan))
        for it in plan:
            ranks = list(it.helpers) + [it.owner]
            bounds = [it.p]
            for h in it.helpers:
                bounds.append(bounds[-1] + it.helpers[h])
            bounds.append(it.e)
            have = [reports[r].have.get(it.rid, 0) for r in it.helpers] + [0]
            self.groups.append((it, SegGroup(bounds=bounds, ranks=ranks, have=have)))
        ids = self._exchange_ids()
        rows = {}
        for it, g in self.groups:
            if it.owner == self.rank:
                self._apply_owner(adder, it, g)
                g.local, rows[id(g)] = len(g.ranks) - 1, self.owned[it.rid].prefix_indices
            elif self.rank in it.helpers:
                self.helpers.append(self._make_helper(it, g, ids))
                g.local, rows[id(g)] = g.ranks.index(self.rank), self.helpers[-1].prefix_indices
        plan = SegPlan(groups=[g for _, g in self.groups], rank=self.rank, world=self.world, side=self.side)
        mix_dcp_exchange.set_current(plan)
        if self.side:
            mix_dcp_exchange.send_prefix(plan, self.s.token_to_kv_pool_allocator.get_kvcache(), rows)

    def _apply_owner(self, adder, it: Item, g: SegGroup) -> None:
        req = self.reported[it.rid]
        b, s_last, e = g.bounds[0], g.bounds[-2], g.bounds[-1]
        assert len(req.prefix_indices) == b, (len(req.prefix_indices), b)
        if not req.retracted_stain:
            from sglang.srt.managers.schedule_batch import split_cached_prefix_by_tier

            req.cached_tokens += b - req.already_computed
            if not req._cache_breakdown_computed:
                req.cached_tokens_device, req.cached_tokens_host, req.cached_tokens_storage = (
                    split_cached_prefix_by_tier(prefix_len=b, host_hit_len=req.host_hit_length,
                                                storage_hit_len=req.storage_hit_length))
                req._cache_breakdown_computed = True
            req.already_computed = s_last
        loc = self._alloc(b, s_last, req.prefix_indices[-1:] if b > 0 else None)
        req.prefix_indices = torch.cat([req.prefix_indices, loc.to(req.prefix_indices.dtype)])
        req.set_extend_range(s_last, e)
        self.owned[it.rid] = req
        self._unchunk(adder, req)

    def _unchunk(self, adder, req: "Req") -> None:
        if req.extend_range.end >= len(req.full_untruncated_fill_ids):
            if self.s.chunked_req is req:
                self.s.chunked_req = None
            if adder is not None and adder.new_chunked_req is req:
                adder.new_chunked_req = None

    def _exchange_ids(self) -> Dict[Tuple[int, int], List[int]]:
        """Owners send the token ids of every helper segment (CPU all-to-all)."""
        send = [[] for _ in range(self.world)]
        recv_n = [0] * self.world
        for it, g in self.groups:
            for k, r in enumerate(g.ranks[:-1]):
                s, e = g.bounds[k], g.bounds[k + 1]
                if it.owner == self.rank:
                    send[r].extend(self.reported[it.rid].full_untruncated_fill_ids[s:e])
                if r == self.rank:
                    recv_n[it.owner] += e - s
        inp = torch.tensor([x for part in send for x in part], dtype=torch.int64)
        out = torch.empty(sum(recv_n), dtype=torch.int64)
        dist.all_to_all_single(out, inp, recv_n, [len(p) for p in send], group=self.s.tp_cpu_group)
        got = out.tolist()
        offs = [sum(recv_n[:r]) for r in range(self.world)]
        ids = {}
        for it, g in self.groups:
            for k, r in enumerate(g.ranks[:-1]):
                if r == self.rank:
                    n = g.bounds[k + 1] - g.bounds[k]
                    ids[(it.rid, k)] = got[offs[it.owner]:offs[it.owner] + n]
                    offs[it.owner] += n
        return ids

    # ---- helpers ----------------------------------------------------------------------------------------------------

    def _make_helper(self, it: Item, g: SegGroup, ids) -> "Req":
        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.sampling.sampling_params import SamplingParams

        k = g.ranks.index(self.rank)
        s, e = g.bounds[k], g.bounds[k + 1]
        fill = array("q", bytes(8 * s))
        fill.extend(ids[(it.rid, k)])
        old = self.retained.pop(it.rid, None)
        if old is not None:
            req, v = old
            assert v == g.have[k] and v <= s, (v, g.have[k], s)
            kept = self.s.req_to_token_pool.req_to_token[req.req_pool_idx, :v].to(torch.int64)
            if s > v:
                self.s.token_to_kv_pool_allocator.free_swa(kept[v - self.page:])
                prefix = torch.cat([kept, self._alloc(v, s, kept[-1:])])
            else:
                prefix = kept
            req.inflight_middle_chunks = 1
        else:
            req = Req(rid=f"mix_dcp-{it.rid}", origin_input_text="", origin_input_ids=fill,
                      sampling_params=SamplingParams(temperature=0, max_new_tokens=1))
            req.logprob_start_len = -1
            req.mix_dcp_helper = True
            req.mix_dcp_rid = it.rid
            prefix = self._alloc(0, s, None)
        req.origin_input_ids = fill
        req.full_untruncated_fill_ids = fill
        req.prefix_indices = prefix
        req.set_extend_range(s, e)
        return req

    def _alloc(self, start: int, end: int, last_loc) -> torch.Tensor:
        alloc = self.s.token_to_kv_pool_allocator
        dev = alloc.device
        if end <= start:
            return torch.empty(0, dtype=torch.int64, device=dev)
        from sglang.srt.mem_cache.common import evict_from_tree_cache

        evict_from_tree_cache(self.s.tree_cache, end - start, swa_num_tokens=self.page)
        t = lambda v, d=None: torch.tensor([v], dtype=torch.int64, device=d)
        loc = alloc.alloc_extend_swa_tail(
            prefix_lens=t(start, dev), prefix_lens_cpu=t(start), seq_lens=t(end, dev), seq_lens_cpu=t(end),
            last_loc=last_loc.to(torch.int64) if last_loc is not None else t(-1, dev),
            extend_num_tokens=end - start, swa_tail_len=self.page)
        if loc is None:
            raise RuntimeError(f"mix_dcp: out of KV pages for [{start}, {end})")
        return loc

    def _trim_retained(self) -> None:
        total = sum(v for _, v in self.retained.values())
        while self.retained and (len(self.retained) > N_RET or total > RETAIN_TOKENS):
            h = next(iter(self.retained))
            total -= self.retained[h][1]
            self._drop_retained(h)

    def _drop_retained(self, h: int) -> None:
        req, v = self.retained.pop(h)
        self.s.token_to_kv_pool_allocator.free(self.s.req_to_token_pool.req_to_token[req.req_pool_idx, :v])
        self.s.req_to_token_pool.free(req)
        req.req_pool_idx = None

    # ---- batch ------------------------------------------------------------------------------------------------------

    def skip_early_send(self, req: "Req") -> bool:
        """Helpers send nothing; a split owner's prefix includes pages the helpers fill during this forward, so its
        cached-prefix early send waits for the regular send after the step."""
        return getattr(req, "mix_dcp_helper", False) or any(r is req for r in self.owned.values())

    def attach(self, batch: Optional["ScheduleBatch"]) -> None:
        """Give the built batch this rank's view of the plan."""
        if not self.groups or batch is None:
            return
        pos = {id(r): i for i, r in enumerate(batch.reqs)}
        for it, g in self.groups:
            if it.owner == self.rank:
                req = self.owned[it.rid]
                g.local, g.batch_idx = len(g.ranks) - 1, pos[id(req)]
                # SWA the request still owns below the new boundary (e.g. the last page of a FlexKV restore, not yet
                # in the tree) is freed after the forward, before the tree takes the request's pages.
                lo = max(req.cache_protected_len, req.kv.swa_evicted_seqlen)
                hi = g.bounds[-2] - self.page
                if hi > lo:
                    self.owner_swa_free.append((req, lo, hi))
                req.kv.swa_evicted_seqlen = max(req.kv.swa_evicted_seqlen, hi)
            elif self.rank in it.helpers:
                g.local = g.ranks.index(self.rank)
                g.batch_idx = next(i for i, r in enumerate(batch.reqs)
                                   if getattr(r, "mix_dcp_helper", False) and r.mix_dcp_rid == it.rid)
        batch.mix_dcp = SegPlan(groups=[g for _, g in self.groups], rank=self.rank, world=self.world, side=self.side)
        mix_dcp_exchange.set_current(batch.mix_dcp)

    def complete(self, batch: Optional["ScheduleBatch"], can_help: bool = True) -> Optional["ScheduleBatch"]:
        """End of batch building on every rank: sync if the prefill path returned before it, and run the helper
        segments this rank was given as a batch of their own."""
        if self.synced:
            return batch
        assert batch is None, "prefill batch built without a mix_dcp sync"
        self.apply(None, [], [], can_help)
        if not self.helpers:
            return batch
        from sglang.srt.managers.schedule_batch import ScheduleBatch

        s = self.s
        new_batch = ScheduleBatch.init_new(self.helpers, s.req_to_token_pool, s.token_to_kv_pool_allocator,
                                           s.tree_cache, s.model_config, s.enable_overlap, s.spec_algorithm)
        new_batch.prepare_for_extend()
        self.attach(new_batch)
        from sglang.srt.managers.scheduler_components.metrics_reporter import PrefillStats
        from sglang.srt.observability.metrics_collector import QueueCount

        new_batch.prefill_stats = PrefillStats(log_input_tokens=0, log_hit_tokens=0, new_token_ratio=0.0,
                                               num_running_reqs=QueueCount(), num_new_seqs=0)
        return new_batch

    def trace_role(self, req: "Req"):
        """(role, id) of a request for the step trace: helper segments carry the split request's id."""
        if getattr(req, "mix_dcp_helper", False):
            return "helper", req.mix_dcp_rid
        if any(r is req for r in self.owned.values()):
            return "owner", None
        return "dp", None

    def trace_plan(self) -> List[Dict]:
        return [dict(id=it.rid, bounds=g.bounds, ranks=g.ranks) for it, g in self.groups]

    def finish(self, batch: "ScheduleBatch", result=None) -> None:
        """After the forward: drop the helper requests from the batch and the per-request results, and keep their
        full pages (and the last SWA page) for the next step of the same request."""
        mix_dcp_exchange.set_current(None)
        for req, lo, hi in self.owner_swa_free:
            row = self.s.req_to_token_pool.req_to_token[req.req_pool_idx]
            self.s.token_to_kv_pool_allocator.free_swa(row[lo:hi].to(torch.int64))
        self.owner_swa_free = []
        if not self.helpers or batch is None or not batch.reqs:
            return
        helper_ids = {id(r) for r in self.helpers}
        drop = [i for i, r in enumerate(batch.reqs) if id(r) in helper_ids]
        for i in drop:
            req = batch.reqs[i]
            s, e = req.extend_range.start, req.extend_range.end
            row = self.s.req_to_token_pool.req_to_token[req.req_pool_idx]
            self.s.token_to_kv_pool_allocator.free_swa(row[max(0, s - self.page):e - self.page].to(torch.int64))
            self.retained[req.mix_dcp_rid] = (req, e)
        self.helpers = []
        n = len(batch.reqs)
        keep = [i for i in range(n) if i not in set(drop)]
        batch.filter_batch(keep_indices=keep)
        if result is not None:
            for name in ("next_token_ids", "extend_input_len_per_req", "extend_logprob_start_len_per_req"):
                value = getattr(result, name, None)
                if value is None or len(value) != n:
                    continue
                if isinstance(value, torch.Tensor):
                    value = value[torch.tensor(keep, dtype=torch.long, device=value.device)]
                else:
                    value = [value[i] for i in keep]
                setattr(result, name, value)
