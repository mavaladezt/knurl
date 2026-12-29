"""Clean-room Python Diff-R2 codebases (part A: 8 train families)."""

from __future__ import annotations

from .types import CodebaseSpec, EditDelta

PYTHON_SPECS_A: tuple[CodebaseSpec, ...] = (
    # =========================================================================
    # 1. py_invoice_engine — Multi-currency invoice & tiered tax/discount engine
    # =========================================================================
    CodebaseSpec(
        family="py_invoice_engine",
        language="python",
        split="train",
        file_path="invoice_engine.py",
        all_symbols=(
            "LineItem",
            "TaxBracket",
            "line_subtotal",
            "apply_promo_discount",
            "compute_tiered_tax",
            "prorate_amount",
            "summarize_invoice",
        ),
        base_code='''from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LineItem:
    sku: str
    qty: int
    unit_cents: int
    taxable: bool = True


@dataclass(frozen=True)
class TaxBracket:
    up_to_cents: int
    rate_bps: int


def line_subtotal(item: LineItem) -> int:
    """Compute the extended subtotal in integer cents for a single line item."""
    if item.qty < 0 or item.unit_cents < 0:
        raise ValueError("negative quantity or unit price")
    return item.qty * item.unit_cents


def apply_promo_discount(
    subtotal_cents: int,
    percent_off: int,
    max_discount_cents: int | None = None,
) -> int:
    """Return the discount amount in cents for a promotional percentage code."""
    if subtotal_cents <= 0 or percent_off <= 0:
        return 0
    if percent_off > 100:
        raise ValueError("percent_off cannot exceed 100")
    discount = (subtotal_cents * percent_off) // 100
    if max_discount_cents is not None and discount > max_discount_cents:
        discount = max_discount_cents
    return discount


def compute_tiered_tax(
    taxable_cents: int,
    brackets: list[TaxBracket],
) -> int:
    """Compute progressive tax across sorted upper-bound brackets in basis points."""
    if taxable_cents <= 0 or not brackets:
        return 0
    ordered = sorted(brackets, key=lambda b: b.up_to_cents)
    tax = 0
    prev_cap = 0
    for br in ordered:
        if taxable_cents <= prev_cap:
            break
        span = min(taxable_cents, br.up_to_cents) - prev_cap
        if span > 0:
            tax += (span * br.rate_bps) // 10000
        prev_cap = br.up_to_cents
    return tax


def prorate_amount(
    monthly_cents: int,
    active_days: int,
    cycle_days: int = 30,
) -> int:
    """Prorate a monthly subscription fee over active_days in a billing cycle."""
    if cycle_days <= 0:
        raise ValueError("cycle_days must be positive")
    if active_days <= 0 or monthly_cents <= 0:
        return 0
    if active_days >= cycle_days:
        return monthly_cents
    return (monthly_cents * active_days) // cycle_days


def summarize_invoice(
    items: list[LineItem],
    brackets: list[TaxBracket],
    percent_off: int = 0,
    max_discount_cents: int | None = None,
    credit_cents: int = 0,
) -> dict[str, int]:
    """Return subtotal, discount, tax, credit, and final total due in cents."""
    gross = sum(line_subtotal(it) for it in items)
    taxable_gross = sum(line_subtotal(it) for it in items if it.taxable)
    discount = apply_promo_discount(gross, percent_off, max_discount_cents)
    net_subtotal = gross - discount
    if gross > 0:
        taxable_net = (taxable_gross * net_subtotal) // gross
    else:
        taxable_net = 0
    tax = compute_tiered_tax(taxable_net, brackets)
    applied_credit = max(0, credit_cents)
    total_due = net_subtotal + tax - applied_credit
    return {
        "subtotal": gross,
        "discount": discount,
        "tax": tax,
        "credit": applied_credit,
        "total_due": total_due,
    }
''',
        test_header="import invoice_engine as m\n",
        base_tests="""
assert m.line_subtotal(m.LineItem("A", 3, 250)) == 750
assert m.apply_promo_discount(1000, 10) == 100
assert m.prorate_amount(3000, 15, 30) == 1500
""",
        test_footer="print('OK')\n",
        deltas=(
            EditDelta(
                delta_id="bulk_discount_param",
                instruction="Add an optional `bulk_threshold: int = 0` and `bulk_rate_bps: int = 0` to `line_subtotal` so that when `bulk_threshold > 0` and `item.qty >= bulk_threshold`, the returned subtotal is reduced by `(raw * bulk_rate_bps) // 10000`.",
                old_block='''def line_subtotal(item: LineItem) -> int:
    """Compute the extended subtotal in integer cents for a single line item."""
    if item.qty < 0 or item.unit_cents < 0:
        raise ValueError("negative quantity or unit price")
    return item.qty * item.unit_cents''',
                new_block='''def line_subtotal(
    item: LineItem,
    bulk_threshold: int = 0,
    bulk_rate_bps: int = 0,
) -> int:
    """Compute the extended subtotal in integer cents for a single line item."""
    if item.qty < 0 or item.unit_cents < 0:
        raise ValueError("negative quantity or unit price")
    raw = item.qty * item.unit_cents
    if bulk_threshold > 0 and item.qty >= bulk_threshold and bulk_rate_bps > 0:
        raw -= (raw * bulk_rate_bps) // 10000
    return raw''',
                touched_symbols=("line_subtotal",),
                test_body="""
assert m.line_subtotal(m.LineItem("B", 10, 100), bulk_threshold=10, bulk_rate_bps=500) == 950
assert m.line_subtotal(m.LineItem("B", 9, 100), bulk_threshold=10, bulk_rate_bps=500) == 900
""",
                base_behavior_test="""
assert m.line_subtotal(m.LineItem("B", 10, 100)) == 1000
""",
            ),
            EditDelta(
                delta_id="promo_round_half_up",
                instruction="Update `apply_promo_discount` to round the percentage discount half-up to the nearest cent (`(subtotal_cents * percent_off + 50) // 100`) instead of truncating, and clamp `max_discount_cents` to at least 0 when negative.",
                old_block='''    discount = (subtotal_cents * percent_off) // 100
    if max_discount_cents is not None and discount > max_discount_cents:
        discount = max_discount_cents
    return discount''',
                new_block='''    discount = (subtotal_cents * percent_off + 50) // 100
    if max_discount_cents is not None:
        cap = max(0, max_discount_cents)
        if discount > cap:
            discount = cap
    return discount''',
                touched_symbols=("apply_promo_discount",),
                test_body="""
assert m.apply_promo_discount(105, 10) == 11
assert m.apply_promo_discount(1000, 10, max_discount_cents=-50) == 0
""",
                base_behavior_test="""
assert m.apply_promo_discount(105, 10) == 10
""",
            ),
            EditDelta(
                delta_id="tax_overflow_top_bracket",
                instruction="Fix `compute_tiered_tax` so that any taxable amount exceeding the highest bracket's `up_to_cents` continues to be taxed at the highest bracket's `rate_bps` instead of being untaxed.",
                old_block='''        if span > 0:
            tax += (span * br.rate_bps) // 10000
        prev_cap = br.up_to_cents
    return tax''',
                new_block='''        if span > 0:
            tax += (span * br.rate_bps) // 10000
        prev_cap = br.up_to_cents
    if taxable_cents > prev_cap:
        tax += ((taxable_cents - prev_cap) * ordered[-1].rate_bps) // 10000
    return tax''',
                touched_symbols=("compute_tiered_tax",),
                test_body="""
brs = [m.TaxBracket(1000, 500), m.TaxBracket(2000, 1000)]
assert m.compute_tiered_tax(3000, brs) == 50 + 100 + 100
""",
                base_behavior_test="""
brs = [m.TaxBracket(1000, 500), m.TaxBracket(2000, 1000)]
assert m.compute_tiered_tax(3000, brs) == 50 + 100
""",
            ),
            EditDelta(
                delta_id="prorate_ceiling_option",
                instruction="Add an optional `round_up: bool = False` flag to `prorate_amount` that rounds partial-day cents up (`(monthly_cents * active_days + cycle_days - 1) // cycle_days`) when enabled.",
                old_block='''def prorate_amount(
    monthly_cents: int,
    active_days: int,
    cycle_days: int = 30,
) -> int:
    """Prorate a monthly subscription fee over active_days in a billing cycle."""
    if cycle_days <= 0:
        raise ValueError("cycle_days must be positive")
    if active_days <= 0 or monthly_cents <= 0:
        return 0
    if active_days >= cycle_days:
        return monthly_cents
    return (monthly_cents * active_days) // cycle_days''',
                new_block='''def prorate_amount(
    monthly_cents: int,
    active_days: int,
    cycle_days: int = 30,
    round_up: bool = False,
) -> int:
    """Prorate a monthly subscription fee over active_days in a billing cycle."""
    if cycle_days <= 0:
        raise ValueError("cycle_days must be positive")
    if active_days <= 0 or monthly_cents <= 0:
        return 0
    if active_days >= cycle_days:
        return monthly_cents
    num = monthly_cents * active_days
    if round_up:
        return (num + cycle_days - 1) // cycle_days
    return num // cycle_days''',
                touched_symbols=("prorate_amount",),
                test_body="""
assert m.prorate_amount(1000, 1, 3, round_up=True) == 334
assert m.prorate_amount(1000, 1, 3, round_up=False) == 333
""",
                base_behavior_test="""
assert m.prorate_amount(1000, 1, 3) == 333
""",
            ),
            EditDelta(
                delta_id="clamp_credit_to_due",
                instruction="Fix `summarize_invoice` so `applied_credit` never exceeds `net_subtotal + tax` (preventing negative `total_due`), and reflect the actually applied credit in the returned `'credit'` field.",
                old_block='''    applied_credit = max(0, credit_cents)
    total_due = net_subtotal + tax - applied_credit''',
                new_block='''    pre_credit = net_subtotal + tax
    applied_credit = min(pre_credit, max(0, credit_cents))
    total_due = pre_credit - applied_credit''',
                touched_symbols=("summarize_invoice",),
                test_body="""
res = m.summarize_invoice([m.LineItem("X", 1, 500, taxable=False)], [], credit_cents=900)
assert res["credit"] == 500 and res["total_due"] == 0
""",
                base_behavior_test="""
res = m.summarize_invoice([m.LineItem("X", 1, 500, taxable=False)], [], credit_cents=900)
assert res["total_due"] == -400
""",
            ),
        ),
    ),
    # =========================================================================
    # 2. py_token_bucket — Rate limiter with token bucket & sliding window
    # =========================================================================
    CodebaseSpec(
        family="py_token_bucket",
        language="python",
        split="train",
        file_path="rate_limiter.py",
        all_symbols=(
            "BucketState",
            "refill_bucket",
            "try_consume",
            "retry_after_seconds",
            "prune_window",
            "sliding_window_allow",
            "effective_burst_limit",
        ),
        base_code='''from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class BucketState:
    capacity: float
    refill_per_sec: float
    tokens: float
    last_ts: float


def refill_bucket(state: BucketState, now: float) -> BucketState:
    """Return an updated BucketState refilled up to capacity at timestamp `now`."""
    elapsed = now - state.last_ts
    if elapsed <= 0.0:
        return BucketState(
            capacity=state.capacity,
            refill_per_sec=state.refill_per_sec,
            tokens=state.tokens,
            last_ts=state.last_ts,
        )
    added = elapsed * state.refill_per_sec
    new_tokens = min(state.capacity, state.tokens + added)
    return BucketState(
        capacity=state.capacity,
        refill_per_sec=state.refill_per_sec,
        tokens=new_tokens,
        last_ts=now,
    )


def try_consume(state: BucketState, cost: float, now: float) -> tuple[bool, BucketState]:
    """Attempt to deduct `cost` tokens at `now`. Returns (allowed, next_state)."""
    if cost < 0.0:
        raise ValueError("cost must be non-negative")
    updated = refill_bucket(state, now)
    if updated.tokens >= cost:
        return True, BucketState(
            capacity=updated.capacity,
            refill_per_sec=updated.refill_per_sec,
            tokens=updated.tokens - cost,
            last_ts=updated.last_ts,
        )
    return False, updated


def retry_after_seconds(state: BucketState, cost: float, now: float) -> float:
    """Compute how many seconds until `cost` tokens will be available."""
    updated = refill_bucket(state, now)
    deficit = cost - updated.tokens
    if deficit <= 0.0:
        return 0.0
    if updated.refill_per_sec <= 0.0:
        return math.inf
    return deficit / updated.refill_per_sec


def prune_window(timestamps: list[float], now: float, window_sec: float) -> list[float]:
    """Keep only timestamps strictly inside the trailing window (now - window_sec, now]."""
    cutoff = now - window_sec
    return [ts for ts in timestamps if ts > cutoff]


def sliding_window_allow(
    timestamps: list[float],
    now: float,
    window_sec: float,
    limit: int,
) -> tuple[bool, list[float]]:
    """Allow a request if fewer than `limit` events occurred in the trailing window."""
    recent = prune_window(timestamps, now, window_sec)
    if len(recent) < limit:
        return True, [*recent, now]
    return False, recent


def effective_burst_limit(base_limit: int, tier: str, load_factor: float) -> int:
    """Scale burst limit by customer tier and current system load factor."""
    tier_mult = {"free": 1.0, "pro": 2.0, "enterprise": 4.0}.get(tier, 1.0)
    scaled = int(base_limit * tier_mult)
    if load_factor > 0.8:
        scaled = int(scaled * 0.5)
    return max(1, scaled)
''',
        test_header="import math\nimport rate_limiter as m\n",
        base_tests="""
st = m.BucketState(10.0, 2.0, 4.0, 100.0)
ok, st2 = m.try_consume(st, 6.0, 102.0)
assert ok and abs(st2.tokens - 2.0) < 1e-9
assert m.effective_burst_limit(10, "pro", 0.5) == 20
""",
        test_footer="print('OK')\n",
        deltas=(
            EditDelta(
                delta_id="clamp_existing_tokens_on_refill",
                instruction="In `refill_bucket`, if `elapsed <= 0.0`, still clamp `tokens` to `state.capacity` so an overfilled bucket never exceeds capacity.",
                old_block='''    if elapsed <= 0.0:
        return BucketState(
            capacity=state.capacity,
            refill_per_sec=state.refill_per_sec,
            tokens=state.tokens,
            last_ts=state.last_ts,
        )''',
                new_block='''    if elapsed <= 0.0:
        return BucketState(
            capacity=state.capacity,
            refill_per_sec=state.refill_per_sec,
            tokens=min(state.capacity, state.tokens),
            last_ts=state.last_ts,
        )''',
                touched_symbols=("refill_bucket",),
                test_body="""
over = m.BucketState(5.0, 1.0, 9.0, 10.0)
assert m.refill_bucket(over, 10.0).tokens == 5.0
""",
                base_behavior_test="""
over = m.BucketState(5.0, 1.0, 9.0, 10.0)
assert m.refill_bucket(over, 10.0).tokens == 9.0
""",
            ),
            EditDelta(
                delta_id="allow_debt_mode",
                instruction="Add an optional `allow_debt: bool = False` parameter to `try_consume`. When `allow_debt=True`, allow the request whenever `updated.tokens > 0.0` (even if `updated.tokens < cost`), deducting `cost` so tokens may go negative.",
                old_block='''def try_consume(state: BucketState, cost: float, now: float) -> tuple[bool, BucketState]:
    """Attempt to deduct `cost` tokens at `now`. Returns (allowed, next_state)."""
    if cost < 0.0:
        raise ValueError("cost must be non-negative")
    updated = refill_bucket(state, now)
    if updated.tokens >= cost:
        return True, BucketState(
            capacity=updated.capacity,
            refill_per_sec=updated.refill_per_sec,
            tokens=updated.tokens - cost,
            last_ts=updated.last_ts,
        )
    return False, updated''',
                new_block='''def try_consume(
    state: BucketState,
    cost: float,
    now: float,
    allow_debt: bool = False,
) -> tuple[bool, BucketState]:
    """Attempt to deduct `cost` tokens at `now`. Returns (allowed, next_state)."""
    if cost < 0.0:
        raise ValueError("cost must be non-negative")
    updated = refill_bucket(state, now)
    if updated.tokens >= cost or (allow_debt and updated.tokens > 0.0):
        return True, BucketState(
            capacity=updated.capacity,
            refill_per_sec=updated.refill_per_sec,
            tokens=updated.tokens - cost,
            last_ts=updated.last_ts,
        )
    return False, updated''',
                touched_symbols=("try_consume",),
                test_body="""
st = m.BucketState(10.0, 1.0, 2.0, 0.0)
ok, nxt = m.try_consume(st, 5.0, 0.0, allow_debt=True)
assert ok and abs(nxt.tokens - (-3.0)) < 1e-9
ok2, _ = m.try_consume(nxt, 1.0, 0.0, allow_debt=True)
assert not ok2
""",
                base_behavior_test="""
st = m.BucketState(10.0, 1.0, 2.0, 0.0)
ok, _ = m.try_consume(st, 5.0, 0.0)
assert not ok
""",
            ),
            EditDelta(
                delta_id="retry_after_impossible_cost",
                instruction="Fix `retry_after_seconds` so that if `cost > updated.capacity`, it returns `math.inf` because the bucket can never accumulate more than its capacity.",
                old_block='''def retry_after_seconds(state: BucketState, cost: float, now: float) -> float:
    """Compute how many seconds until `cost` tokens will be available."""
    updated = refill_bucket(state, now)
    deficit = cost - updated.tokens''',
                new_block='''def retry_after_seconds(state: BucketState, cost: float, now: float) -> float:
    """Compute how many seconds until `cost` tokens will be available."""
    updated = refill_bucket(state, now)
    if cost > updated.capacity:
        return math.inf
    deficit = cost - updated.tokens''',
                touched_symbols=("retry_after_seconds",),
                test_body="""
st = m.BucketState(5.0, 2.0, 5.0, 0.0)
assert math.isinf(m.retry_after_seconds(st, 8.0, 0.0))
""",
                base_behavior_test="""
st = m.BucketState(5.0, 2.0, 5.0, 0.0)
assert abs(m.retry_after_seconds(st, 8.0, 0.0) - 1.5) < 1e-9
""",
            ),
            EditDelta(
                delta_id="prune_future_timestamps",
                instruction="Fix `prune_window` so that timestamps strictly in the future (`ts > now`) are excluded in addition to expired timestamps (`ts <= now - window_sec`).",
                old_block='''def prune_window(timestamps: list[float], now: float, window_sec: float) -> list[float]:
    """Keep only timestamps strictly inside the trailing window (now - window_sec, now]."""
    cutoff = now - window_sec
    return [ts for ts in timestamps if ts > cutoff]''',
                new_block='''def prune_window(timestamps: list[float], now: float, window_sec: float) -> list[float]:
    """Keep only timestamps strictly inside the trailing window (now - window_sec, now]."""
    cutoff = now - window_sec
    return [ts for ts in timestamps if cutoff < ts <= now]''',
                touched_symbols=("prune_window",),
                test_body="""
assert m.prune_window([1.0, 5.0, 10.0, 12.0], 10.0, 6.0) == [5.0, 10.0]
""",
                base_behavior_test="""
assert m.prune_window([1.0, 5.0, 10.0, 12.0], 10.0, 6.0) == [5.0, 10.0, 12.0]
""",
            ),
            EditDelta(
                delta_id="burst_case_insensitive_and_severe_load",
                instruction="Update `effective_burst_limit` to normalize `tier` with `.strip().lower()` and add a severe-load tier: when `load_factor > 0.95`, reduce the scaled limit to 25% (`int(scaled * 0.25)`) instead of 50%.",
                old_block='''def effective_burst_limit(base_limit: int, tier: str, load_factor: float) -> int:
    """Scale burst limit by customer tier and current system load factor."""
    tier_mult = {"free": 1.0, "pro": 2.0, "enterprise": 4.0}.get(tier, 1.0)
    scaled = int(base_limit * tier_mult)
    if load_factor > 0.8:
        scaled = int(scaled * 0.5)
    return max(1, scaled)''',
                new_block='''def effective_burst_limit(base_limit: int, tier: str, load_factor: float) -> int:
    """Scale burst limit by customer tier and current system load factor."""
    key = tier.strip().lower()
    tier_mult = {"free": 1.0, "pro": 2.0, "enterprise": 4.0}.get(key, 1.0)
    scaled = int(base_limit * tier_mult)
    if load_factor > 0.95:
        scaled = int(scaled * 0.25)
    elif load_factor > 0.8:
        scaled = int(scaled * 0.5)
    return max(1, scaled)''',
                touched_symbols=("effective_burst_limit",),
                test_body="""
assert m.effective_burst_limit(20, " PRO ", 0.5) == 40
assert m.effective_burst_limit(20, "enterprise", 0.98) == 20
""",
                base_behavior_test="""
assert m.effective_burst_limit(20, "enterprise", 0.98) == 40
""",
            ),
        ),
    ),
    # =========================================================================
    # 3. py_dag_scheduler — Topological DAG task scheduler
    # =========================================================================
    CodebaseSpec(
        family="py_dag_scheduler",
        language="python",
        split="train",
        file_path="dag_scheduler.py",
        all_symbols=(
            "Job",
            "validate_jobs",
            "topological_order",
            "execution_waves",
            "critical_path_duration",
            "ready_subset",
        ),
        base_code='''from __future__ import annotations

from dataclasses import dataclass
import heapq


@dataclass(frozen=True)
class Job:
    name: str
    duration: int
    deps: tuple[str, ...] = ()
    weight: int = 1


def validate_jobs(jobs: list[Job]) -> dict[str, Job]:
    """Index jobs by name and verify all referenced dependencies exist."""
    by_name: dict[str, Job] = {}
    for job in jobs:
        if job.name in by_name:
            raise ValueError(f"duplicate job: {job.name}")
        if job.duration < 0:
            raise ValueError(f"negative duration: {job.name}")
        by_name[job.name] = job
    for job in jobs:
        for dep in job.deps:
            if dep not in by_name:
                raise ValueError(f"unknown dependency: {dep}")
    return by_name


def topological_order(jobs: list[Job]) -> list[str]:
    """Return lexicographically smallest valid topological execution order."""
    by_name = validate_jobs(jobs)
    indeg = {name: 0 for name in by_name}
    dependents: dict[str, list[str]] = {name: [] for name in by_name}
    for job in jobs:
        for dep in job.deps:
            indeg[job.name] += 1
            dependents[dep].append(job.name)
    heap = [name for name, deg in indeg.items() if deg == 0]
    heapq.heapify(heap)
    order: list[str] = []
    while heap:
        cur = heapq.heappop(heap)
        order.append(cur)
        for nxt in dependents[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(heap, nxt)
    if len(order) != len(by_name):
        raise ValueError("cycle detected in job graph")
    return order


def execution_waves(jobs: list[Job]) -> list[list[str]]:
    """Group jobs into parallel execution waves sorted by job name within each wave."""
    by_name = validate_jobs(jobs)
    order = topological_order(jobs)
    depth: dict[str, int] = {}
    for name in order:
        deps = by_name[name].deps
        depth[name] = 0 if not deps else 1 + max(depth[d] for d in deps)
    max_d = max(depth.values(), default=-1)
    waves: list[list[str]] = [[] for _ in range(max_d + 1)]
    for name, d in depth.items():
        waves[d].append(name)
    for w in waves:
        w.sort()
    return waves


def critical_path_duration(jobs: list[Job]) -> int:
    """Compute the minimum total time to finish all jobs with infinite concurrency."""
    by_name = validate_jobs(jobs)
    order = topological_order(jobs)
    finish: dict[str, int] = {}
    for name in order:
        job = by_name[name]
        start = max((finish[d] for d in job.deps), default=0)
        finish[name] = start + job.duration
    return max(finish.values(), default=0)


def ready_subset(jobs: list[Job], completed: set[str], max_weight: int) -> list[str]:
    """Greedily pick runnable jobs not yet completed whose total weight <= max_weight."""
    by_name = validate_jobs(jobs)
    runnable = [
        job
        for job in by_name.values()
        if job.name not in completed and all(d in completed for d in job.deps)
    ]
    runnable.sort(key=lambda j: j.name)
    picked: list[str] = []
    used = 0
    for job in runnable:
        if used + job.weight <= max_weight:
            picked.append(job.name)
            used += job.weight
    return picked
''',
        test_header="import dag_scheduler as m\n",
        base_tests="""
jobs = [m.Job("a", 2), m.Job("b", 3, ("a",)), m.Job("c", 5, ("a",)), m.Job("d", 1, ("b", "c"))]
assert m.topological_order(jobs) == ["a", "b", "c", "d"]
assert m.critical_path_duration(jobs) == 8
""",
        test_footer="print('OK')\n",
        deltas=(
            EditDelta(
                delta_id="reject_self_dep_and_nonpositive_weight",
                instruction="In `validate_jobs`, reject jobs with `job.weight <= 0` and reject self-dependencies (`dep == job.name`) with a `ValueError`.",
                old_block='''        if job.duration < 0:
            raise ValueError(f"negative duration: {job.name}")
        by_name[job.name] = job
    for job in jobs:
        for dep in job.deps:
            if dep not in by_name:
                raise ValueError(f"unknown dependency: {dep}")''',
                new_block='''        if job.duration < 0:
            raise ValueError(f"negative duration: {job.name}")
        if job.weight <= 0:
            raise ValueError(f"non-positive weight: {job.name}")
        by_name[job.name] = job
    for job in jobs:
        for dep in job.deps:
            if dep == job.name:
                raise ValueError(f"self dependency: {job.name}")
            if dep not in by_name:
                raise ValueError(f"unknown dependency: {dep}")''',
                touched_symbols=("validate_jobs",),
                test_body="""
try:
    m.validate_jobs([m.Job("a", 1, (), weight=0)])
    assert False
except ValueError:
    pass
try:
    m.validate_jobs([m.Job("a", 1, ("a",))])
    assert False
except ValueError:
    pass
""",
                base_behavior_test="""
assert "a" in m.validate_jobs([m.Job("a", 1, (), weight=0)])
""",
            ),
            EditDelta(
                delta_id="topo_prefer_longest_flag",
                instruction="Add an optional `prefer_longest: bool = False` flag to `topological_order` so when `True`, ready jobs are popped by largest `duration` descending (breaking ties by `name` ascending) instead of lexicographical order.",
                old_block='''def topological_order(jobs: list[Job]) -> list[str]:
    """Return lexicographically smallest valid topological execution order."""
    by_name = validate_jobs(jobs)
    indeg = {name: 0 for name in by_name}
    dependents: dict[str, list[str]] = {name: [] for name in by_name}
    for job in jobs:
        for dep in job.deps:
            indeg[job.name] += 1
            dependents[dep].append(job.name)
    heap = [name for name, deg in indeg.items() if deg == 0]
    heapq.heapify(heap)
    order: list[str] = []
    while heap:
        cur = heapq.heappop(heap)
        order.append(cur)
        for nxt in dependents[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(heap, nxt)
    if len(order) != len(by_name):
        raise ValueError("cycle detected in job graph")
    return order''',
                new_block='''def topological_order(jobs: list[Job], prefer_longest: bool = False) -> list[str]:
    """Return lexicographically smallest valid topological execution order."""
    by_name = validate_jobs(jobs)
    indeg = {name: 0 for name in by_name}
    dependents: dict[str, list[str]] = {name: [] for name in by_name}
    for job in jobs:
        for dep in job.deps:
            indeg[job.name] += 1
            dependents[dep].append(job.name)
    key = lambda n: ((-by_name[n].duration, n) if prefer_longest else (0, n))
    heap = [key(name) for name, deg in indeg.items() if deg == 0]
    heapq.heapify(heap)
    order: list[str] = []
    while heap:
        _, cur = heapq.heappop(heap)
        order.append(cur)
        for nxt in dependents[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(heap, key(nxt))
    if len(order) != len(by_name):
        raise ValueError("cycle detected in job graph")
    return order''',
                touched_symbols=("topological_order",),
                test_body="""
jobs = [m.Job("a", 1), m.Job("b", 10), m.Job("c", 5)]
assert m.topological_order(jobs, prefer_longest=True) == ["b", "c", "a"]
""",
                base_behavior_test="""
jobs = [m.Job("a", 1), m.Job("b", 10), m.Job("c", 5)]
assert m.topological_order(jobs) == ["a", "b", "c"]
""",
            ),
            EditDelta(
                delta_id="execution_waves_max_width",
                instruction="Add an optional `max_width: int | None = None` parameter to `execution_waves`. When provided and positive, split any wave larger than `max_width` into consecutive chunks of at most `max_width` jobs.",
                old_block='''def execution_waves(jobs: list[Job]) -> list[list[str]]:
    """Group jobs into parallel execution waves sorted by job name within each wave."""
    by_name = validate_jobs(jobs)
    order = topological_order(jobs)
    depth: dict[str, int] = {}
    for name in order:
        deps = by_name[name].deps
        depth[name] = 0 if not deps else 1 + max(depth[d] for d in deps)
    max_d = max(depth.values(), default=-1)
    waves: list[list[str]] = [[] for _ in range(max_d + 1)]
    for name, d in depth.items():
        waves[d].append(name)
    for w in waves:
        w.sort()
    return waves''',
                new_block='''def execution_waves(jobs: list[Job], max_width: int | None = None) -> list[list[str]]:
    """Group jobs into parallel execution waves sorted by job name within each wave."""
    if max_width is not None and max_width <= 0:
        raise ValueError("max_width must be positive")
    by_name = validate_jobs(jobs)
    order = topological_order(jobs)
    depth: dict[str, int] = {}
    for name in order:
        deps = by_name[name].deps
        depth[name] = 0 if not deps else 1 + max(depth[d] for d in deps)
    max_d = max(depth.values(), default=-1)
    waves: list[list[str]] = [[] for _ in range(max_d + 1)]
    for name, d in depth.items():
        waves[d].append(name)
    out: list[list[str]] = []
    for w in waves:
        w.sort()
        if max_width is None:
            out.append(w)
        else:
            for i in range(0, len(w), max_width):
                out.append(w[i : i + max_width])
    return out''',
                touched_symbols=("execution_waves",),
                test_body="""
jobs = [m.Job("a", 1), m.Job("b", 1), m.Job("c", 1), m.Job("d", 1, ("a",))]
assert m.execution_waves(jobs, max_width=2) == [["a", "b"], ["c"], ["d"]]
""",
                base_behavior_test="""
jobs = [m.Job("a", 1), m.Job("b", 1), m.Job("c", 1), m.Job("d", 1, ("a",))]
assert m.execution_waves(jobs) == [["a", "b", "c"], ["d"]]
""",
            ),
            EditDelta(
                delta_id="critical_path_overhead",
                instruction="Add an optional `handoff_overhead: int = 0` parameter to `critical_path_duration` so every job with at least one dependency starts at `max(finish[d]) + handoff_overhead`.",
                old_block='''def critical_path_duration(jobs: list[Job]) -> int:
    """Compute the minimum total time to finish all jobs with infinite concurrency."""
    by_name = validate_jobs(jobs)
    order = topological_order(jobs)
    finish: dict[str, int] = {}
    for name in order:
        job = by_name[name]
        start = max((finish[d] for d in job.deps), default=0)
        finish[name] = start + job.duration
    return max(finish.values(), default=0)''',
                new_block='''def critical_path_duration(jobs: list[Job], handoff_overhead: int = 0) -> int:
    """Compute the minimum total time to finish all jobs with infinite concurrency."""
    by_name = validate_jobs(jobs)
    order = topological_order(jobs)
    finish: dict[str, int] = {}
    for name in order:
        job = by_name[name]
        start = max((finish[d] for d in job.deps), default=0)
        if job.deps:
            start += handoff_overhead
        finish[name] = start + job.duration
    return max(finish.values(), default=0)''',
                touched_symbols=("critical_path_duration",),
                test_body="""
jobs = [m.Job("a", 2), m.Job("b", 3, ("a",)), m.Job("c", 1, ("b",))]
assert m.critical_path_duration(jobs, handoff_overhead=2) == 10
""",
                base_behavior_test="""
jobs = [m.Job("a", 2), m.Job("b", 3, ("a",)), m.Job("c", 1, ("b",))]
assert m.critical_path_duration(jobs) == 6
""",
            ),
            EditDelta(
                delta_id="ready_subset_longest_first",
                instruction="Change `ready_subset` so runnable jobs are prioritized by longest `duration` descending (breaking ties by `name` ascending) before greedy weight packing.",
                old_block='''    runnable.sort(key=lambda j: j.name)''',
                new_block='''    runnable.sort(key=lambda j: (-j.duration, j.name))''',
                touched_symbols=("ready_subset",),
                test_body="""
jobs = [m.Job("a", 2, (), 2), m.Job("b", 9, (), 2), m.Job("c", 5, (), 2)]
assert m.ready_subset(jobs, set(), 4) == ["b", "c"]
""",
                base_behavior_test="""
jobs = [m.Job("a", 2, (), 2), m.Job("b", 9, (), 2), m.Job("c", 5, (), 2)]
assert m.ready_subset(jobs, set(), 4) == ["a", "b"]
""",
            ),
        ),
    ),
    # =========================================================================
    # 4. py_log_parser — Structured KV/syslog parser & latency analyzer
    # =========================================================================
    CodebaseSpec(
        family="py_log_parser",
        language="python",
        split="train",
        file_path="log_parser.py",
        all_symbols=(
            "LogEntry",
            "parse_kv_fields",
            "parse_log_line",
            "filter_entries",
            "detect_error_bursts",
            "latency_percentile",
        ),
        base_code='''from __future__ import annotations

from dataclasses import dataclass
import math


LEVEL_ORDER = {"DEBUG": 10, "INFO": 20, "WARN": 30, "ERROR": 40, "FATAL": 50}


@dataclass(frozen=True)
class LogEntry:
    ts: int
    level: str
    service: str
    fields: dict[str, str]


def parse_kv_fields(raw: str) -> dict[str, str]:
    """Parse whitespace-separated key=value tokens into a dictionary."""
    result: dict[str, str] = {}
    for token in raw.split():
        if "=" not in token:
            continue
        k, v = token.split("=", 1)
        if k:
            result[k] = v
    return result


def parse_log_line(line: str) -> LogEntry | None:
    """Parse `<ts> <LEVEL> <service> [k=v ...]` into a LogEntry or None if invalid."""
    parts = line.strip().split(None, 3)
    if len(parts) < 3:
        return None
    ts_str, level_raw, service = parts[0], parts[1], parts[2]
    if not ts_str.isdigit():
        return None
    level = level_raw.upper()
    if level not in LEVEL_ORDER:
        return None
    fields = parse_kv_fields(parts[3]) if len(parts) == 4 else {}
    return LogEntry(ts=int(ts_str), level=level, service=service, fields=fields)


def filter_entries(
    entries: list[LogEntry],
    min_level: str = "INFO",
    service: str | None = None,
) -> list[LogEntry]:
    """Filter log entries by minimum severity level and optional service name."""
    threshold = LEVEL_ORDER[min_level.upper()]
    out: list[LogEntry] = []
    for entry in entries:
        if LEVEL_ORDER[entry.level] < threshold:
            continue
        if service is not None and entry.service != service:
            continue
        out.append(entry)
    return out


def detect_error_bursts(
    entries: list[LogEntry],
    window_sec: int,
    min_count: int,
) -> list[tuple[int, int]]:
    """Find (start_ts, end_ts) windows where >= min_count ERROR/FATAL logs occurred."""
    errs = sorted(e.ts for e in entries if LEVEL_ORDER[e.level] >= LEVEL_ORDER["ERROR"])
    bursts: list[tuple[int, int]] = []
    left = 0
    for right, ts in enumerate(errs):
        while errs[left] < ts - window_sec:
            left += 1
        if right - left + 1 >= min_count:
            bursts.append((errs[left], ts))
    return bursts


def latency_percentile(entries: list[LogEntry], q: float) -> float | None:
    """Compute the q-th percentile (0 <= q <= 1) of `latency_ms` fields across entries."""
    vals: list[float] = []
    for entry in entries:
        raw = entry.fields.get("latency_ms")
        if raw is None:
            continue
        try:
            vals.append(float(raw))
        except ValueError:
            continue
    if not vals:
        return None
    vals.sort()
    idx = min(len(vals) - 1, int(len(vals) * q))
    return vals[idx]
''',
        test_header="import log_parser as m\n",
        base_tests="""
e1 = m.parse_log_line("100 INFO auth latency_ms=12 status=200")
assert e1 is not None and e1.ts == 100 and e1.fields["status"] == "200"
assert m.parse_log_line("bad line") is None
""",
        test_footer="print('OK')\n",
        deltas=(
            EditDelta(
                delta_id="quoted_kv_values",
                instruction="Update `parse_kv_fields` to support double-quoted values containing spaces (e.g., `msg=\"disk full\" code=500`), stripping the surrounding quotes.",
                old_block='''def parse_kv_fields(raw: str) -> dict[str, str]:
    """Parse whitespace-separated key=value tokens into a dictionary."""
    result: dict[str, str] = {}
    for token in raw.split():
        if "=" not in token:
            continue
        k, v = token.split("=", 1)
        if k:
            result[k] = v
    return result''',
                new_block='''def parse_kv_fields(raw: str) -> dict[str, str]:
    """Parse whitespace-separated key=value tokens into a dictionary."""
    result: dict[str, str] = {}
    i = 0
    n = len(raw)
    while i < n:
        while i < n and raw[i].isspace():
            i += 1
        if i >= n:
            break
        eq = raw.find("=", i)
        sp = i
        while sp < n and not raw[sp].isspace():
            sp += 1
        if eq == -1 or eq > sp:
            i = sp
            continue
        k = raw[i:eq]
        j = eq + 1
        if j < n and raw[j] == '"':
            j += 1
            start = j
            while j < n and raw[j] != '"':
                j += 1
            v = raw[start:j]
            i = j + 1 if j < n else n
        else:
            v = raw[j:sp]
            i = sp
        if k:
            result[k] = v
    return result''',
                touched_symbols=("parse_kv_fields",),
                test_body="""
f = m.parse_kv_fields('msg="disk full" code=500')
assert f == {"msg": "disk full", "code": "500"}
""",
                base_behavior_test="""
f = m.parse_kv_fields('code=500 host=web1')
assert f == {"code": "500", "host": "web1"}
""",
            ),
            EditDelta(
                delta_id="normalize_warning_alias",
                instruction="Update `parse_log_line` to normalize `'WARNING'` to `'WARN'` and `'CRITICAL'` to `'FATAL'` before validating against `LEVEL_ORDER`.",
                old_block='''    level = level_raw.upper()
    if level not in LEVEL_ORDER:
        return None''',
                new_block='''    aliases = {"WARNING": "WARN", "CRITICAL": "FATAL"}
    level = aliases.get(level_raw.upper(), level_raw.upper())
    if level not in LEVEL_ORDER:
        return None''',
                touched_symbols=("parse_log_line",),
                test_body="""
e = m.parse_log_line("200 WARNING api ok=1")
assert e is not None and e.level == "WARN"
e2 = m.parse_log_line("201 critical db ok=0")
assert e2 is not None and e2.level == "FATAL"
""",
                base_behavior_test="""
assert m.parse_log_line("200 WARNING api ok=1") is None
""",
            ),
            EditDelta(
                delta_id="filter_time_range",
                instruction="Add optional `start_ts: int | None = None` and `end_ts: int | None = None` inclusive bounds to `filter_entries`.",
                old_block='''def filter_entries(
    entries: list[LogEntry],
    min_level: str = "INFO",
    service: str | None = None,
) -> list[LogEntry]:
    """Filter log entries by minimum severity level and optional service name."""
    threshold = LEVEL_ORDER[min_level.upper()]
    out: list[LogEntry] = []
    for entry in entries:
        if LEVEL_ORDER[entry.level] < threshold:
            continue
        if service is not None and entry.service != service:
            continue
        out.append(entry)
    return out''',
                new_block='''def filter_entries(
    entries: list[LogEntry],
    min_level: str = "INFO",
    service: str | None = None,
    start_ts: int | None = None,
    end_ts: int | None = None,
) -> list[LogEntry]:
    """Filter log entries by minimum severity level and optional service name."""
    threshold = LEVEL_ORDER[min_level.upper()]
    out: list[LogEntry] = []
    for entry in entries:
        if LEVEL_ORDER[entry.level] < threshold:
            continue
        if service is not None and entry.service != service:
            continue
        if start_ts is not None and entry.ts < start_ts:
            continue
        if end_ts is not None and entry.ts > end_ts:
            continue
        out.append(entry)
    return out''',
                touched_symbols=("filter_entries",),
                test_body="""
es = [m.LogEntry(10, "INFO", "a", {}), m.LogEntry(20, "INFO", "a", {}), m.LogEntry(30, "INFO", "a", {})]
assert [e.ts for e in m.filter_entries(es, start_ts=15, end_ts=25)] == [20]
""",
                base_behavior_test="""
es = [m.LogEntry(10, "DEBUG", "a", {}), m.LogEntry(20, "ERROR", "a", {})]
assert [e.ts for e in m.filter_entries(es, min_level="WARN")] == [20]
""",
            ),
            EditDelta(
                delta_id="merge_overlapping_bursts",
                instruction="Update `detect_error_bursts` to merge overlapping or contiguous burst intervals `(s1, e1)` and `(s2, e2)` whenever `s2 <= e1`.",
                old_block='''        if right - left + 1 >= min_count:
            bursts.append((errs[left], ts))
    return bursts''',
                new_block='''        if right - left + 1 >= min_count:
            span = (errs[left], ts)
            if bursts and span[0] <= bursts[-1][1]:
                bursts[-1] = (bursts[-1][0], max(bursts[-1][1], span[1]))
            else:
                bursts.append(span)
    return bursts''',
                touched_symbols=("detect_error_bursts",),
                test_body="""
es = [m.LogEntry(t, "ERROR", "s", {}) for t in (10, 12, 14, 16, 40, 41, 42)]
assert m.detect_error_bursts(es, 5, 3) == [(10, 16), (40, 42)]
""",
                base_behavior_test="""
es = [m.LogEntry(t, "ERROR", "s", {}) for t in (10, 12, 14, 16)]
assert len(m.detect_error_bursts(es, 5, 3)) == 2
""",
            ),
            EditDelta(
                delta_id="latency_nearest_rank_and_nonneg",
                instruction="Update `latency_percentile` to ignore negative or non-finite (`nan`/`inf`) latency values, validate `0.0 <= q <= 1.0`, and use nearest-rank indexing (`max(0, math.ceil(q * len(vals)) - 1)`).",
                old_block='''def latency_percentile(entries: list[LogEntry], q: float) -> float | None:
    """Compute the q-th percentile (0 <= q <= 1) of `latency_ms` fields across entries."""
    vals: list[float] = []
    for entry in entries:
        raw = entry.fields.get("latency_ms")
        if raw is None:
            continue
        try:
            vals.append(float(raw))
        except ValueError:
            continue
    if not vals:
        return None
    vals.sort()
    idx = min(len(vals) - 1, int(len(vals) * q))
    return vals[idx]''',
                new_block='''def latency_percentile(entries: list[LogEntry], q: float) -> float | None:
    """Compute the q-th percentile (0 <= q <= 1) of `latency_ms` fields across entries."""
    if not (0.0 <= q <= 1.0):
        raise ValueError("q must be between 0.0 and 1.0")
    vals: list[float] = []
    for entry in entries:
        raw = entry.fields.get("latency_ms")
        if raw is None:
            continue
        try:
            v = float(raw)
        except ValueError:
            continue
        if math.isfinite(v) and v >= 0.0:
            vals.append(v)
    if not vals:
        return None
    vals.sort()
    idx = max(0, math.ceil(q * len(vals)) - 1)
    return vals[idx]''',
                touched_symbols=("latency_percentile",),
                test_body="""
es = [m.LogEntry(i, "INFO", "s", {"latency_ms": v}) for i, v in enumerate(["10", "20", "30", "40", "-5", "nan"])]
assert m.latency_percentile(es, 0.5) == 20.0
""",
                base_behavior_test="""
es = [m.LogEntry(i, "INFO", "s", {"latency_ms": v}) for i, v in enumerate(["10", "20", "30", "40"])]
assert m.latency_percentile(es, 0.5) == 30.0
""",
            ),
        ),
    ),
    # =========================================================================
    # 5. py_lru_ttl_cache — Bounded LRU + TTL weighted cache
    # =========================================================================
    CodebaseSpec(
        family="py_lru_ttl_cache",
        language="python",
        split="train",
        file_path="lru_ttl_cache.py",
        all_symbols=(
            "CacheItem",
            "LruTtlCache",
        ),
        base_code='''from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass


@dataclass
class CacheItem:
    value: object
    expires_at: float | None
    weight: int


class LruTtlCache:
    """Bounded LRU cache supporting per-key TTL expiration and weight budgets."""

    def __init__(self, max_weight: int) -> None:
        if max_weight <= 0:
            raise ValueError("max_weight must be positive")
        self.max_weight = max_weight
        self._items: OrderedDict[str, CacheItem] = OrderedDict()
        self._used_weight = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def purge_expired(self, now: float) -> int:
        """Remove all expired entries at `now` and return the count removed."""
        dead = [
            k
            for k, item in self._items.items()
            if item.expires_at is not None and item.expires_at <= now
        ]
        for k in dead:
            removed = self._items.pop(k)
            self._used_weight -= removed.weight
        return len(dead)

    def put(
        self,
        key: str,
        value: object,
        now: float,
        ttl: float | None = None,
        weight: int = 1,
    ) -> bool:
        """Insert or update `key`. Returns False if weight exceeds max_weight."""
        if weight <= 0:
            raise ValueError("weight must be positive")
        if weight > self.max_weight:
            return False
        self.purge_expired(now)
        if key in self._items:
            old = self._items.pop(key)
            self._used_weight -= old.weight
        while self._items and self._used_weight + weight > self.max_weight:
            _, evicted = self._items.popitem(last=False)
            self._used_weight -= evicted.weight
            self.evictions += 1
        expires_at = None if ttl is None else now + ttl
        self._items[key] = CacheItem(value=value, expires_at=expires_at, weight=weight)
        self._used_weight += weight
        return True

    def get(self, key: str, now: float) -> object | None:
        """Fetch `key` at `now`, updating recency on hit."""
        item = self._items.get(key)
        if item is None:
            self.misses += 1
            return None
        if item.expires_at is not None and item.expires_at <= now:
            self._items.pop(key)
            self._used_weight -= item.weight
            self.misses += 1
            return None
        self._items.move_to_end(key)
        self.hits += 1
        return item.value

    def invalidate_prefix(self, prefix: str) -> int:
        """Delete all keys starting with `prefix` and return count removed."""
        keys = [k for k in self._items if k.startswith(prefix)]
        for k in keys:
            removed = self._items.pop(k)
            self._used_weight -= removed.weight
        return len(keys)

    def hit_rate(self) -> float:
        """Return fraction of get() calls that were hits, or 0.0 if no calls."""
        total = self.hits + self.misses
        if total == 0:
            return 0.0
        return self.hits / total

    def snapshot(self, now: float) -> dict[str, object]:
        """Return a dict of live key -> value pairs in MRU-last order."""
        self.purge_expired(now)
        return {k: it.value for k, it in self._items.items()}
''',
        test_header="import lru_ttl_cache as m\n",
        base_tests="""
c = m.LruTtlCache(3)
assert c.put("a", 1, 0.0, weight=2)
assert c.put("b", 2, 0.0, weight=1)
assert c.get("a", 1.0) == 1
assert c.put("c", 3, 2.0, weight=1)
assert c.get("b", 2.0) is None and c.evictions == 1
""",
        test_footer="print('OK')\n",
        deltas=(
            EditDelta(
                delta_id="reject_nonpositive_ttl",
                instruction="In `LruTtlCache.put`, if `ttl is not None and ttl <= 0`, remove any existing entry for `key` (updating `_used_weight`) and return `False` without inserting an already-expired item.",
                old_block='''        if key in self._items:
            old = self._items.pop(key)
            self._used_weight -= old.weight
        while self._items and self._used_weight + weight > self.max_weight:''',
                new_block='''        if key in self._items:
            old = self._items.pop(key)
            self._used_weight -= old.weight
        if ttl is not None and ttl <= 0:
            return False
        while self._items and self._used_weight + weight > self.max_weight:''',
                touched_symbols=("LruTtlCache",),
                test_body="""
c = m.LruTtlCache(5)
c.put("x", 10, 0.0)
assert not c.put("x", 20, 1.0, ttl=0.0)
assert c.get("x", 1.0) is None and c._used_weight == 0
""",
                base_behavior_test="""
c = m.LruTtlCache(5)
assert c.put("x", 20, 1.0, ttl=0.0)
""",
            ),
            EditDelta(
                delta_id="get_default_and_touch",
                instruction="Add optional `default: object = None` and `touch: bool = True` parameters to `LruTtlCache.get`. When `touch=False`, do not update LRU recency order on a hit; on a miss return `default`.",
                old_block='''    def get(self, key: str, now: float) -> object | None:
        """Fetch `key` at `now`, updating recency on hit."""
        item = self._items.get(key)
        if item is None:
            self.misses += 1
            return None
        if item.expires_at is not None and item.expires_at <= now:
            self._items.pop(key)
            self._used_weight -= item.weight
            self.misses += 1
            return None
        self._items.move_to_end(key)
        self.hits += 1
        return item.value''',
                new_block='''    def get(
        self,
        key: str,
        now: float,
        default: object = None,
        touch: bool = True,
    ) -> object | None:
        """Fetch `key` at `now`, updating recency on hit."""
        item = self._items.get(key)
        if item is None:
            self.misses += 1
            return default
        if item.expires_at is not None and item.expires_at <= now:
            self._items.pop(key)
            self._used_weight -= item.weight
            self.misses += 1
            return default
        if touch:
            self._items.move_to_end(key)
        self.hits += 1
        return item.value''',
                touched_symbols=("LruTtlCache",),
                test_body="""
c = m.LruTtlCache(2)
c.put("a", 1, 0.0)
c.put("b", 2, 0.0)
assert c.get("a", 1.0, touch=False) == 1
assert c.get("missing", 1.0, default=-1) == -1
c.put("c", 3, 2.0)
assert c.get("a", 2.0) is None
""",
                base_behavior_test="""
c = m.LruTtlCache(2)
c.put("a", 1, 0.0)
c.put("b", 2, 0.0)
assert c.get("a", 1.0) == 1
c.put("c", 3, 2.0)
assert c.get("a", 2.0) == 1
""",
            ),
            EditDelta(
                delta_id="invalidate_empty_prefix_guard",
                instruction="In `LruTtlCache.invalidate_prefix`, if `prefix == ''`, return `0` without clearing the entire cache unless optional `allow_all: bool = False` is set to `True`.",
                old_block='''    def invalidate_prefix(self, prefix: str) -> int:
        """Delete all keys starting with `prefix` and return count removed."""
        keys = [k for k in self._items if k.startswith(prefix)]''',
                new_block='''    def invalidate_prefix(self, prefix: str, allow_all: bool = False) -> int:
        """Delete all keys starting with `prefix` and return count removed."""
        if not prefix and not allow_all:
            return 0
        keys = [k for k in self._items if k.startswith(prefix)]''',
                touched_symbols=("LruTtlCache",),
                test_body="""
c = m.LruTtlCache(5)
c.put("u:1", 1, 0.0)
c.put("p:1", 2, 0.0)
assert c.invalidate_prefix("") == 0 and len(c.snapshot(0.0)) == 2
assert c.invalidate_prefix("", allow_all=True) == 2
""",
                base_behavior_test="""
c = m.LruTtlCache(5)
c.put("u:1", 1, 0.0)
assert c.invalidate_prefix("") == 1
""",
            ),
            EditDelta(
                delta_id="stats_reset_method",
                instruction="Update `LruTtlCache.hit_rate` to accept optional `precision: int | None = None` that rounds the returned float to `precision` decimal places when provided.",
                old_block='''    def hit_rate(self) -> float:
        """Return fraction of get() calls that were hits, or 0.0 if no calls."""
        total = self.hits + self.misses
        if total == 0:
            return 0.0
        return self.hits / total''',
                new_block='''    def hit_rate(self, precision: int | None = None) -> float:
        """Return fraction of get() calls that were hits, or 0.0 if no calls."""
        total = self.hits + self.misses
        rate = 0.0 if total == 0 else self.hits / total
        return round(rate, precision) if precision is not None else rate''',
                touched_symbols=("LruTtlCache",),
                test_body="""
c = m.LruTtlCache(5)
c.put("a", 1, 0.0)
c.get("a", 0.0)
c.get("b", 0.0)
c.get("c", 0.0)
assert c.hit_rate(precision=2) == 0.33
""",
                base_behavior_test="""
c = m.LruTtlCache(5)
c.put("a", 1, 0.0)
c.get("a", 0.0)
c.get("b", 0.0)
assert c.hit_rate() == 0.5
""",
            ),
            EditDelta(
                delta_id="snapshot_sorted_option",
                instruction="Add an optional `sort_keys: bool = False` flag to `LruTtlCache.snapshot` that returns the snapshot dictionary ordered lexicographically by key when enabled.",
                old_block='''    def snapshot(self, now: float) -> dict[str, object]:
        """Return a dict of live key -> value pairs in MRU-last order."""
        self.purge_expired(now)
        return {k: it.value for k, it in self._items.items()}''',
                new_block='''    def snapshot(self, now: float, sort_keys: bool = False) -> dict[str, object]:
        """Return a dict of live key -> value pairs in MRU-last order."""
        self.purge_expired(now)
        keys = sorted(self._items) if sort_keys else list(self._items)
        return {k: self._items[k].value for k in keys}''',
                touched_symbols=("LruTtlCache",),
                test_body="""
c = m.LruTtlCache(5)
c.put("z", 1, 0.0)
c.put("a", 2, 0.0)
assert list(c.snapshot(0.0, sort_keys=True).keys()) == ["a", "z"]
""",
                base_behavior_test="""
c = m.LruTtlCache(5)
c.put("z", 1, 0.0)
c.put("a", 2, 0.0)
assert list(c.snapshot(0.0).keys()) == ["z", "a"]
""",
            ),
        ),
    ),
    # =========================================================================
    # 6. py_circuit_breaker — Sliding-window circuit breaker with backoff
    # =========================================================================
    CodebaseSpec(
        family="py_circuit_breaker",
        language="python",
        split="train",
        file_path="circuit_breaker.py",
        all_symbols=(
            "BreakerConfig",
            "CircuitBreaker",
            "compute_backoff",
        ),
        base_code='''from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BreakerConfig:
    failure_threshold: int = 3
    success_threshold: int = 2
    window_sec: float = 30.0
    cooldown_sec: float = 10.0


def compute_backoff(attempt: int, base_sec: float, max_sec: float) -> float:
    """Compute exponential backoff delay clamped to max_sec."""
    if attempt <= 0:
        return 0.0
    delay = base_sec * (2 ** (attempt - 1))
    return min(max_sec, delay)


class CircuitBreaker:
    """Three-state (CLOSED, OPEN, HALF_OPEN) circuit breaker."""

    def __init__(self, config: BreakerConfig) -> None:
        self.config = config
        self.state = "CLOSED"
        self._failures: list[float] = []
        self._opened_at: float | None = None
        self._half_open_successes = 0
        self.open_count = 0

    def _prune(self, now: float) -> None:
        cutoff = now - self.config.window_sec
        self._failures = [ts for ts in self._failures if ts > cutoff]

    def allow_request(self, now: float) -> bool:
        """Return True if a call may proceed at timestamp `now`."""
        if self.state == "CLOSED":
            return True
        if self.state == "OPEN":
            assert self._opened_at is not None
            if now - self._opened_at >= self.config.cooldown_sec:
                self.state = "HALF_OPEN"
                self._half_open_successes = 0
                return True
            return False
        return True

    def record_success(self, now: float) -> None:
        """Record a successful call at `now`."""
        self._prune(now)
        if self.state == "HALF_OPEN":
            self._half_open_successes += 1
            if self._half_open_successes >= self.config.success_threshold:
                self.state = "CLOSED"
                self._failures.clear()
                self._opened_at = None
                self._half_open_successes = 0

    def record_failure(self, now: float) -> None:
        """Record a failed call at `now`, tripping OPEN when threshold is reached."""
        if self.state == "HALF_OPEN":
            self.state = "OPEN"
            self._opened_at = now
            self._half_open_successes = 0
            self.open_count += 1
            return
        self._prune(now)
        self._failures.append(now)
        if len(self._failures) >= self.config.failure_threshold:
            self.state = "OPEN"
            self._opened_at = now
            self.open_count += 1

    def health_summary(self, now: float) -> dict[str, object]:
        """Return a snapshot of breaker state and recent failure count."""
        self._prune(now)
        return {
            "state": self.state,
            "recent_failures": len(self._failures),
            "open_count": self.open_count,
        }
''',
        test_header="import circuit_breaker as m\n",
        base_tests="""
cb = m.CircuitBreaker(m.BreakerConfig(failure_threshold=2, success_threshold=2, window_sec=10.0, cooldown_sec=5.0))
assert cb.allow_request(1.0)
cb.record_failure(1.0)
cb.record_failure(2.0)
assert cb.state == "OPEN" and not cb.allow_request(4.0)
assert cb.allow_request(7.0) and cb.state == "HALF_OPEN"
cb.record_success(7.5)
cb.record_success(8.0)
assert cb.state == "CLOSED"
""",
        test_footer="print('OK')\n",
        deltas=(
            EditDelta(
                delta_id="backoff_jitter_param",
                instruction="Add an optional `jitter_ratio: float = 0.0` parameter to `compute_backoff` that reduces the clamped delay by `delay * jitter_ratio` (clamping `jitter_ratio` into `[0.0, 0.5]`).",
                old_block='''def compute_backoff(attempt: int, base_sec: float, max_sec: float) -> float:
    """Compute exponential backoff delay clamped to max_sec."""
    if attempt <= 0:
        return 0.0
    delay = base_sec * (2 ** (attempt - 1))
    return min(max_sec, delay)''',
                new_block='''def compute_backoff(
    attempt: int,
    base_sec: float,
    max_sec: float,
    jitter_ratio: float = 0.0,
) -> float:
    """Compute exponential backoff delay clamped to max_sec."""
    if attempt <= 0:
        return 0.0
    delay = min(max_sec, base_sec * (2 ** (attempt - 1)))
    j = min(0.5, max(0.0, jitter_ratio))
    return delay * (1.0 - j)''',
                touched_symbols=("compute_backoff",),
                test_body="""
assert abs(m.compute_backoff(3, 1.0, 10.0, jitter_ratio=0.25) - 3.0) < 1e-9
assert abs(m.compute_backoff(3, 1.0, 10.0, jitter_ratio=0.9) - 2.0) < 1e-9
""",
                base_behavior_test="""
assert abs(m.compute_backoff(3, 1.0, 10.0) - 4.0) < 1e-9
""",
            ),
            EditDelta(
                delta_id="half_open_cooldown_strict",
                instruction="In `CircuitBreaker.allow_request`, when transitioning from `OPEN` to `HALF_OPEN` after cooldown, also clear `self._failures` so stale failure timestamps from before the outage cannot immediately re-trip the breaker after recovery.",
                old_block='''        if self.state == "OPEN":
            assert self._opened_at is not None
            if now - self._opened_at >= self.config.cooldown_sec:
                self.state = "HALF_OPEN"
                self._half_open_successes = 0
                return True
            return False''',
                new_block='''        if self.state == "OPEN":
            assert self._opened_at is not None
            if now - self._opened_at >= self.config.cooldown_sec:
                self.state = "HALF_OPEN"
                self._half_open_successes = 0
                self._failures.clear()
                return True
            return False''',
                touched_symbols=("CircuitBreaker",),
                test_body="""
cb = m.CircuitBreaker(m.BreakerConfig(failure_threshold=2, window_sec=100.0, cooldown_sec=5.0))
cb.record_failure(1.0)
cb.record_failure(2.0)
assert cb.allow_request(8.0) and cb.state == "HALF_OPEN"
assert cb.health_summary(8.0)["recent_failures"] == 0
""",
                base_behavior_test="""
cb = m.CircuitBreaker(m.BreakerConfig(failure_threshold=2, window_sec=100.0, cooldown_sec=5.0))
cb.record_failure(1.0)
cb.record_failure(2.0)
assert cb.allow_request(8.0) and cb.health_summary(8.0)["recent_failures"] == 2
""",
            ),
            EditDelta(
                delta_id="no_double_trip_when_open",
                instruction="Fix `CircuitBreaker.record_failure` so calling `record_failure` while already in `OPEN` state refreshes `_opened_at = now` without incrementing `open_count` again.",
                old_block='''        if self.state == "HALF_OPEN":
            self.state = "OPEN"
            self._opened_at = now
            self._half_open_successes = 0
            self.open_count += 1
            return
        self._prune(now)
        self._failures.append(now)
        if len(self._failures) >= self.config.failure_threshold:
            self.state = "OPEN"
            self._opened_at = now
            self.open_count += 1''',
                new_block='''        if self.state == "OPEN":
            self._opened_at = now
            return
        if self.state == "HALF_OPEN":
            self.state = "OPEN"
            self._opened_at = now
            self._half_open_successes = 0
            self.open_count += 1
            return
        self._prune(now)
        self._failures.append(now)
        if len(self._failures) >= self.config.failure_threshold:
            self.state = "OPEN"
            self._opened_at = now
            self.open_count += 1''',
                touched_symbols=("CircuitBreaker",),
                test_body="""
cb = m.CircuitBreaker(m.BreakerConfig(failure_threshold=1, cooldown_sec=5.0))
cb.record_failure(1.0)
cb.record_failure(3.0)
assert cb.open_count == 1 and not cb.allow_request(7.0) and cb.allow_request(8.0)
""",
                base_behavior_test="""
cb = m.CircuitBreaker(m.BreakerConfig(failure_threshold=1, cooldown_sec=5.0))
cb.record_failure(1.0)
cb.record_failure(3.0)
assert cb.open_count == 2
""",
            ),
            EditDelta(
                delta_id="closed_success_clears_oldest_failure",
                instruction="In `CircuitBreaker.record_success`, when `state == 'CLOSED'` and `self._failures` is non-empty, drop the oldest recorded failure (`self._failures.pop(0)`) to decay transient errors.",
                old_block='''    def record_success(self, now: float) -> None:
        """Record a successful call at `now`."""
        self._prune(now)
        if self.state == "HALF_OPEN":''',
                new_block='''    def record_success(self, now: float) -> None:
        """Record a successful call at `now`."""
        self._prune(now)
        if self.state == "CLOSED" and self._failures:
            self._failures.pop(0)
        if self.state == "HALF_OPEN":''',
                touched_symbols=("CircuitBreaker",),
                test_body="""
cb = m.CircuitBreaker(m.BreakerConfig(failure_threshold=2, window_sec=30.0))
cb.record_failure(1.0)
cb.record_success(2.0)
cb.record_failure(3.0)
assert cb.state == "CLOSED"
""",
                base_behavior_test="""
cb = m.CircuitBreaker(m.BreakerConfig(failure_threshold=2, window_sec=30.0))
cb.record_failure(1.0)
cb.record_success(2.0)
cb.record_failure(3.0)
assert cb.state == "OPEN"
""",
            ),
            EditDelta(
                delta_id="health_remaining_cooldown",
                instruction="Add a `'cooldown_remaining'` float field to `CircuitBreaker.health_summary(now)`: `max(0.0, self.config.cooldown_sec - (now - self._opened_at))` when `self.state == 'OPEN'` and `self._opened_at is not None`, else `0.0`.",
                old_block='''    def health_summary(self, now: float) -> dict[str, object]:
        """Return a snapshot of breaker state and recent failure count."""
        self._prune(now)
        return {
            "state": self.state,
            "recent_failures": len(self._failures),
            "open_count": self.open_count,
        }''',
                new_block='''    def health_summary(self, now: float) -> dict[str, object]:
        """Return a snapshot of breaker state and recent failure count."""
        self._prune(now)
        remaining = 0.0
        if self.state == "OPEN" and self._opened_at is not None:
            remaining = max(0.0, self.config.cooldown_sec - (now - self._opened_at))
        return {
            "state": self.state,
            "recent_failures": len(self._failures),
            "open_count": self.open_count,
            "cooldown_remaining": remaining,
        }''',
                touched_symbols=("CircuitBreaker",),
                test_body="""
cb = m.CircuitBreaker(m.BreakerConfig(failure_threshold=1, cooldown_sec=10.0))
cb.record_failure(2.0)
h = cb.health_summary(5.0)
assert abs(h["cooldown_remaining"] - 7.0) < 1e-9
""",
                base_behavior_test="""
cb = m.CircuitBreaker(m.BreakerConfig(failure_threshold=1, cooldown_sec=10.0))
assert "cooldown_remaining" not in cb.health_summary(5.0)
""",
            ),
        ),
    ),
    # =========================================================================
    # 7. py_markdown_lexer — Inline & block Markdown tokenizer
    # =========================================================================
    CodebaseSpec(
        family="py_markdown_lexer",
        language="python",
        split="train",
        file_path="markdown_lexer.py",
        all_symbols=(
            "Token",
            "parse_heading",
            "extract_links",
            "tokenize_blocks",
            "strip_inline_markup",
            "slugify_heading",
        ),
        base_code='''from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Token:
    kind: str
    text: str
    meta: str = ""


LINK_RE = re.compile(r"\\[([^\\]]+)\\]\\(([^)]+)\\)")


def parse_heading(line: str) -> Token | None:
    """Parse an ATX heading (`#` through `######`) into a Token or None."""
    stripped = line.lstrip()
    if not stripped.startswith("#"):
        return None
    hashes = 0
    while hashes < len(stripped) and stripped[hashes] == "#":
        hashes += 1
    if hashes > 6 or hashes == len(stripped) or stripped[hashes] != " ":
        return None
    text = stripped[hashes + 1 :].strip()
    return Token(kind="HEADING", text=text, meta=str(hashes))


def extract_links(text: str) -> list[tuple[str, str]]:
    """Extract all inline Markdown `[label](url)` links in order."""
    return [(m.group(1), m.group(2)) for m in LINK_RE.finditer(text)]


def tokenize_blocks(markdown: str) -> list[Token]:
    """Tokenize Markdown into HEADING, CODE, LIST_ITEM, and PARAGRAPH blocks."""
    tokens: list[Token] = []
    in_code = False
    code_lang = ""
    code_lines: list[str] = []
    for raw in markdown.splitlines():
        if raw.startswith("```"):
            if not in_code:
                in_code = True
                code_lang = raw[3:].strip()
                code_lines = []
            else:
                tokens.append(Token("CODE", "\\n".join(code_lines), code_lang))
                in_code = False
            continue
        if in_code:
            code_lines.append(raw)
            continue
        if not raw.strip():
            continue
        hd = parse_heading(raw)
        if hd is not None:
            tokens.append(hd)
        elif raw.lstrip().startswith("- "):
            tokens.append(Token("LIST_ITEM", raw.lstrip()[2:].strip()))
        else:
            tokens.append(Token("PARAGRAPH", raw.strip()))
    return tokens


def strip_inline_markup(text: str) -> str:
    """Remove bold, italic, inline code backticks, and link syntax keeping labels."""
    out = LINK_RE.sub(r"\\1", text)
    out = re.sub(r"`([^`]+)`", r"\\1", out)
    out = re.sub(r"\\*\\*([^*]+)\\*\\*", r"\\1", out)
    out = re.sub(r"\\*([^*]+)\\*", r"\\1", out)
    return out


def slugify_heading(text: str) -> str:
    """Convert heading text into a lowercase hyphen-separated URL anchor slug."""
    plain = strip_inline_markup(text).lower()
    slug = re.sub(r"[^a-z0-9]+", "-", plain).strip("-")
    return slug
''',
        test_header="import markdown_lexer as m\n",
        base_tests="""
assert m.parse_heading("## Hello World") == m.Token("HEADING", "Hello World", "2")
assert m.extract_links("see [docs](https://a.test)") == [("docs", "https://a.test")]
assert m.slugify_heading("Hello **World** 2!") == "hello-world-2"
""",
        test_footer="print('OK')\n",
        deltas=(
            EditDelta(
                delta_id="strip_closing_hashes_heading",
                instruction="Update `parse_heading` to strip optional trailing `#` markers preceded by whitespace (e.g., `## Title ##` -> `'Title'`), and return `None` if the resulting heading text is empty.",
                old_block='''    text = stripped[hashes + 1 :].strip()
    return Token(kind="HEADING", text=text, meta=str(hashes))''',
                new_block='''    text = stripped[hashes + 1 :].strip()
    text = re.sub(r"\\s+#+$", "", text).strip()
    if not text:
        return None
    return Token(kind="HEADING", text=text, meta=str(hashes))''',
                touched_symbols=("parse_heading",),
                test_body="""
assert m.parse_heading("## Title ##") == m.Token("HEADING", "Title", "2")
assert m.parse_heading("##   ") is None
""",
                base_behavior_test="""
assert m.parse_heading("## Title ##") == m.Token("HEADING", "Title ##", "2")
""",
            ),
            EditDelta(
                delta_id="ignore_image_links",
                instruction="Fix `extract_links` so Markdown image tags (`![alt](img.png)`) are excluded and only regular links (`[label](url)`) are returned.",
                old_block='''def extract_links(text: str) -> list[tuple[str, str]]:
    """Extract all inline Markdown `[label](url)` links in order."""
    return [(m.group(1), m.group(2)) for m in LINK_RE.finditer(text)]''',
                new_block='''def extract_links(text: str) -> list[tuple[str, str]]:
    """Extract all inline Markdown `[label](url)` links in order."""
    links: list[tuple[str, str]] = []
    for match in LINK_RE.finditer(text):
        start = match.start()
        if start > 0 and text[start - 1] == "!":
            continue
        links.append((match.group(1), match.group(2)))
    return links''',
                touched_symbols=("extract_links",),
                test_body="""
assert m.extract_links("![logo](a.png) and [site](https://b.test)") == [("site", "https://b.test")]
""",
                base_behavior_test="""
assert len(m.extract_links("![logo](a.png) and [site](https://b.test)")) == 2
""",
            ),
            EditDelta(
                delta_id="flush_unclosed_code_fence",
                instruction="Update `tokenize_blocks` to also recognize `* ` bullets as `LIST_ITEM` tokens and flush an unclosed fenced code block at EOF instead of silently dropping it.",
                old_block='''        elif raw.lstrip().startswith("- "):
            tokens.append(Token("LIST_ITEM", raw.lstrip()[2:].strip()))
        else:
            tokens.append(Token("PARAGRAPH", raw.strip()))
    return tokens''',
                new_block='''        elif raw.lstrip().startswith(("- ", "* ")):
            tokens.append(Token("LIST_ITEM", raw.lstrip()[2:].strip()))
        else:
            tokens.append(Token("PARAGRAPH", raw.strip()))
    if in_code:
        tokens.append(Token("CODE", "\\n".join(code_lines), code_lang))
    return tokens''',
                touched_symbols=("tokenize_blocks",),
                test_body="""
toks = m.tokenize_blocks("* item one\\n```py\\nx = 1")
assert toks == [m.Token("LIST_ITEM", "item one"), m.Token("CODE", "x = 1", "py")]
""",
                base_behavior_test="""
toks = m.tokenize_blocks("- item one\\n```py\\nx = 1\\n```")
assert toks == [m.Token("LIST_ITEM", "item one"), m.Token("CODE", "x = 1", "py")]
""",
            ),
            EditDelta(
                delta_id="strip_underscore_and_strike",
                instruction="Extend `strip_inline_markup` to also strip underscore bold/italic (`__text__`, `_text_`) and strikethrough (`~~text~~`).",
                old_block='''    out = re.sub(r"\\*\\*([^*]+)\\*\\*", r"\\1", out)
    out = re.sub(r"\\*([^*]+)\\*", r"\\1", out)
    return out''',
                new_block='''    out = re.sub(r"\\*\\*([^*]+)\\*\\*", r"\\1", out)
    out = re.sub(r"\\*([^*]+)\\*", r"\\1", out)
    out = re.sub(r"__([^_]+)__", r"\\1", out)
    out = re.sub(r"_([^_]+)_", r"\\1", out)
    out = re.sub(r"~~([^~]+)~~", r"\\1", out)
    return out''',
                touched_symbols=("strip_inline_markup",),
                test_body="""
assert m.strip_inline_markup("__bold__ _em_ ~~old~~") == "bold em old"
""",
                base_behavior_test="""
assert m.strip_inline_markup("__bold__") == "__bold__"
""",
            ),
            EditDelta(
                delta_id="slugify_dedupe_set",
                instruction="Add an optional `seen: set[str] | None = None` parameter to `slugify_heading`. When `seen` is provided, disambiguate colliding slugs as `<slug>-1`, `<slug>-2`, etc., and add the chosen slug to `seen`.",
                old_block='''def slugify_heading(text: str) -> str:
    """Convert heading text into a lowercase hyphen-separated URL anchor slug."""
    plain = strip_inline_markup(text).lower()
    slug = re.sub(r"[^a-z0-9]+", "-", plain).strip("-")
    return slug''',
                new_block='''def slugify_heading(text: str, seen: set[str] | None = None) -> str:
    """Convert heading text into a lowercase hyphen-separated URL anchor slug."""
    plain = strip_inline_markup(text).lower()
    base = re.sub(r"[^a-z0-9]+", "-", plain).strip("-")
    if seen is None:
        return base
    slug = base
    idx = 1
    while slug in seen:
        slug = f"{base}-{idx}"
        idx += 1
    seen.add(slug)
    return slug''',
                touched_symbols=("slugify_heading",),
                test_body="""
seen = set()
assert m.slugify_heading("Intro", seen) == "intro"
assert m.slugify_heading("Intro", seen) == "intro-1"
assert m.slugify_heading("Intro", seen) == "intro-2"
""",
                base_behavior_test="""
assert m.slugify_heading("Intro") == "intro"
""",
            ),
        ),
    ),
    # =========================================================================
    # 8. py_metrics_rollup — Time-series metrics aggregator & anomaly detector
    # =========================================================================
    CodebaseSpec(
        family="py_metrics_rollup",
        language="python",
        split="train",
        file_path="metrics_rollup.py",
        all_symbols=(
            "Sample",
            "counter_rates",
            "downsample_buckets",
            "histogram_counts",
            "zscore_anomalies",
            "ewma_series",
        ),
        base_code='''from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Sample:
    ts: int
    value: float


def counter_rates(samples: list[Sample]) -> list[tuple[int, float]]:
    """Compute per-second delta rates between consecutive monotonic counter samples."""
    ordered = sorted(samples, key=lambda s: s.ts)
    rates: list[tuple[int, float]] = []
    for prev, cur in zip(ordered, ordered[1:]):
        dt = cur.ts - prev.ts
        if dt <= 0:
            continue
        rates.append((cur.ts, (cur.value - prev.value) / dt))
    return rates


def downsample_buckets(
    samples: list[Sample],
    bucket_sec: int,
) -> list[tuple[int, float]]:
    """Aggregate samples into fixed time buckets using arithmetic mean."""
    if bucket_sec <= 0:
        raise ValueError("bucket_sec must be positive")
    groups: dict[int, list[float]] = {}
    for s in samples:
        b = (s.ts // bucket_sec) * bucket_sec
        groups.setdefault(b, []).append(s.value)
    return [(b, sum(vs) / len(vs)) for b, vs in sorted(groups.items())]


def histogram_counts(values: list[float], edges: list[float]) -> list[int]:
    """Count values into ascending upper-bound buckets plus one overflow bucket."""
    counts = [0] * (len(edges) + 1)
    for v in values:
        placed = False
        for idx, edge in enumerate(edges):
            if v <= edge:
                counts[idx] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
    return counts


def zscore_anomalies(samples: list[Sample], threshold: float = 2.5) -> list[Sample]:
    """Return samples whose absolute z-score exceeds `threshold`."""
    if len(samples) < 2:
        return []
    mean = sum(s.value for s in samples) / len(samples)
    var = sum((s.value - mean) ** 2 for s in samples) / len(samples)
    std = math.sqrt(var)
    if std == 0.0:
        return []
    return [s for s in samples if abs(s.value - mean) / std > threshold]


def ewma_series(values: list[float], alpha: float) -> list[float]:
    """Compute exponentially weighted moving average for a sequence of floats."""
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")
    if not values:
        return []
    out = [values[0]]
    for v in values[1:]:
        out.append(alpha * v + (1.0 - alpha) * out[-1])
    return out
''',
        test_header="import metrics_rollup as m\n",
        base_tests="""
s = [m.Sample(0, 10.0), m.Sample(10, 30.0), m.Sample(20, 50.0)]
assert m.counter_rates(s) == [(10, 2.0), (20, 2.0)]
assert m.histogram_counts([1.0, 5.0, 12.0], [2.0, 10.0]) == [1, 1, 1]
""",
        test_footer="print('OK')\n",
        deltas=(
            EditDelta(
                delta_id="counter_reset_handling",
                instruction="Fix `counter_rates` to handle counter resets (`cur.value < prev.value`) by treating the reset delta as `max(0.0, cur.value)` instead of producing a negative rate.",
                old_block='''        if dt <= 0:
            continue
        rates.append((cur.ts, (cur.value - prev.value) / dt))''',
                new_block='''        if dt <= 0:
            continue
        delta = cur.value - prev.value if cur.value >= prev.value else max(0.0, cur.value)
        rates.append((cur.ts, delta / dt))''',
                touched_symbols=("counter_rates",),
                test_body="""
s = [m.Sample(0, 100.0), m.Sample(10, 20.0)]
assert m.counter_rates(s) == [(10, 2.0)]
""",
                base_behavior_test="""
s = [m.Sample(0, 100.0), m.Sample(10, 20.0)]
assert m.counter_rates(s) == [(10, -8.0)]
""",
            ),
            EditDelta(
                delta_id="downsample_agg_mode",
                instruction="Add an optional `agg: str = 'avg'` parameter to `downsample_buckets` supporting `'avg'`, `'min'`, `'max'`, and `'sum'`, raising `ValueError` for unknown modes.",
                old_block='''def downsample_buckets(
    samples: list[Sample],
    bucket_sec: int,
) -> list[tuple[int, float]]:
    """Aggregate samples into fixed time buckets using arithmetic mean."""
    if bucket_sec <= 0:
        raise ValueError("bucket_sec must be positive")
    groups: dict[int, list[float]] = {}
    for s in samples:
        b = (s.ts // bucket_sec) * bucket_sec
        groups.setdefault(b, []).append(s.value)
    return [(b, sum(vs) / len(vs)) for b, vs in sorted(groups.items())]''',
                new_block='''def downsample_buckets(
    samples: list[Sample],
    bucket_sec: int,
    agg: str = "avg",
) -> list[tuple[int, float]]:
    """Aggregate samples into fixed time buckets using arithmetic mean."""
    if bucket_sec <= 0:
        raise ValueError("bucket_sec must be positive")
    if agg not in ("avg", "min", "max", "sum"):
        raise ValueError(f"unsupported agg: {agg}")
    groups: dict[int, list[float]] = {}
    for s in samples:
        b = (s.ts // bucket_sec) * bucket_sec
        groups.setdefault(b, []).append(s.value)
    out: list[tuple[int, float]] = []
    for b, vs in sorted(groups.items()):
        if agg == "avg":
            val = sum(vs) / len(vs)
        elif agg == "min":
            val = min(vs)
        elif agg == "max":
            val = max(vs)
        else:
            val = sum(vs)
        out.append((b, val))
    return out''',
                touched_symbols=("downsample_buckets",),
                test_body="""
s = [m.Sample(1, 2.0), m.Sample(4, 8.0), m.Sample(12, 3.0)]
assert m.downsample_buckets(s, 10, agg="max") == [(0, 8.0), (10, 3.0)]
assert m.downsample_buckets(s, 10, agg="sum") == [(0, 10.0), (10, 3.0)]
""",
                base_behavior_test="""
s = [m.Sample(1, 2.0), m.Sample(4, 8.0), m.Sample(12, 3.0)]
assert m.downsample_buckets(s, 10) == [(0, 5.0), (10, 3.0)]
""",
            ),
            EditDelta(
                delta_id="histogram_cumulative_flag",
                instruction="Add an optional `cumulative: bool = False` flag to `histogram_counts` that converts the returned bucket counts into cumulative counts, and validate that `edges` are strictly increasing.",
                old_block='''def histogram_counts(values: list[float], edges: list[float]) -> list[int]:
    """Count values into ascending upper-bound buckets plus one overflow bucket."""
    counts = [0] * (len(edges) + 1)
    for v in values:
        placed = False
        for idx, edge in enumerate(edges):
            if v <= edge:
                counts[idx] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
    return counts''',
                new_block='''def histogram_counts(
    values: list[float],
    edges: list[float],
    cumulative: bool = False,
) -> list[int]:
    """Count values into ascending upper-bound buckets plus one overflow bucket."""
    for a, b in zip(edges, edges[1:]):
        if b <= a:
            raise ValueError("edges must be strictly increasing")
    counts = [0] * (len(edges) + 1)
    for v in values:
        placed = False
        for idx, edge in enumerate(edges):
            if v <= edge:
                counts[idx] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
    if cumulative:
        running = 0
        for i, c in enumerate(counts):
            running += c
            counts[i] = running
    return counts''',
                touched_symbols=("histogram_counts",),
                test_body="""
assert m.histogram_counts([1.0, 5.0, 12.0], [2.0, 10.0], cumulative=True) == [1, 2, 3]
""",
                base_behavior_test="""
assert m.histogram_counts([1.0, 5.0, 12.0], [2.0, 10.0]) == [1, 1, 1]
""",
            ),
            EditDelta(
                delta_id="zscore_sample_std",
                instruction="Add an optional `ddof: int = 0` parameter to `zscore_anomalies` (requiring `len(samples) > ddof` and `ddof >= 0`) so callers can compute sample standard deviation (`ddof=1`).",
                old_block='''def zscore_anomalies(samples: list[Sample], threshold: float = 2.5) -> list[Sample]:
    """Return samples whose absolute z-score exceeds `threshold`."""
    if len(samples) < 2:
        return []
    mean = sum(s.value for s in samples) / len(samples)
    var = sum((s.value - mean) ** 2 for s in samples) / len(samples)''',
                new_block='''def zscore_anomalies(
    samples: list[Sample],
    threshold: float = 2.5,
    ddof: int = 0,
) -> list[Sample]:
    """Return samples whose absolute z-score exceeds `threshold`."""
    if ddof < 0:
        raise ValueError("ddof must be non-negative")
    if len(samples) < 2 or len(samples) <= ddof:
        return []
    mean = sum(s.value for s in samples) / len(samples)
    var = sum((s.value - mean) ** 2 for s in samples) / (len(samples) - ddof)''',
                touched_symbols=("zscore_anomalies",),
                test_body="""
xs = [m.Sample(i, 10.0) for i in range(9)] + [m.Sample(9, 100.0)]
assert len(m.zscore_anomalies(xs, threshold=2.85, ddof=0)) == 1
assert len(m.zscore_anomalies(xs, threshold=2.85, ddof=1)) == 0
""",
                base_behavior_test="""
xs = [m.Sample(i, 10.0) for i in range(9)] + [m.Sample(9, 100.0)]
assert len(m.zscore_anomalies(xs, threshold=2.5)) == 1
""",
            ),
            EditDelta(
                delta_id="ewma_initial_seed",
                instruction="Add an optional `initial: float | None = None` parameter to `ewma_series`. When provided, initialize the running average with `initial` before processing `values[0]`.",
                old_block='''def ewma_series(values: list[float], alpha: float) -> list[float]:
    """Compute exponentially weighted moving average for a sequence of floats."""
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")
    if not values:
        return []
    out = [values[0]]
    for v in values[1:]:
        out.append(alpha * v + (1.0 - alpha) * out[-1])
    return out''',
                new_block='''def ewma_series(
    values: list[float],
    alpha: float,
    initial: float | None = None,
) -> list[float]:
    """Compute exponentially weighted moving average for a sequence of floats."""
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")
    if not values:
        return []
    if initial is None:
        out = [values[0]]
        rest = values[1:]
    else:
        out = [alpha * values[0] + (1.0 - alpha) * initial]
        rest = values[1:]
    for v in rest:
        out.append(alpha * v + (1.0 - alpha) * out[-1])
    return out''',
                touched_symbols=("ewma_series",),
                test_body="""
res = m.ewma_series([10.0, 20.0], 0.5, initial=0.0)
assert abs(res[0] - 5.0) < 1e-9 and abs(res[1] - 12.5) < 1e-9
""",
                base_behavior_test="""
res = m.ewma_series([10.0, 20.0], 0.5)
assert abs(res[0] - 10.0) < 1e-9 and abs(res[1] - 15.0) < 1e-9
""",
            ),
        ),
    ),
)
