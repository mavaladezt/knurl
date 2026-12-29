"""Clean-room parameterized multi-step semantic debugging families for Py-v3 Round 2.

12 train-only bug families x 20 instances = 240 train rows.
3 val-only bug families x 12 instances = 36 val rows.
For every instance, buggy_code MUST fail at least one test case and solution_code
MUST pass 100% of boundary + randomized oracle test cases.
"""

from __future__ import annotations

import collections
import heapq
import math
import random
from functools import lru_cache
from typing import Any, Callable

DOMAINS = [
    ("telemetry", "readings"),
    ("warehouse", "loads"),
    ("ledger", "entries"),
    ("network", "packets"),
    ("scheduler", "weights"),
    ("sensor", "samples"),
    ("pipeline", "metrics"),
    ("cluster", "scores"),
    ("transit", "volumes"),
    ("factory", "batches"),
    ("archive", "records"),
    ("dispatch", "values"),
    ("routing", "costs"),
    ("storage", "blocks"),
    ("billing", "amounts"),
    ("compute", "units"),
    ("monitor", "signals"),
    ("gateway", "events"),
    ("queue", "items"),
    ("kernel", "ticks"),
]


def _pick_domain(idx: int) -> tuple[str, str]:
    return DOMAINS[idx % len(DOMAINS)]


def _fmt_dbg_prompt(fn: str, spec: str, buggy_code: str, failing_hint: str) -> str:
    return (
        f"Fix the semantic bug in `{fn}` so it satisfies the full specification and edge cases. "
        f"Preserve the exact function signature.\n\n"
        f"### Specification\n{spec}\n\n"
        f"### Buggy Implementation\n```python\n{buggy_code.strip()}\n```\n\n"
        f"### Failing Edge Case\n{failing_hint}\n"
    )


# ---------------------------------------------------------------------------
# 1. Wrong DP base case / sentinel initialization (TRAIN)
# ---------------------------------------------------------------------------

def dbg_dp_base_case(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, param = _pick_domain(idx)
    mode = idx % 2
    if mode == 0:
        fn = f"max_{dom}_contiguous_sum"
        spec = (
            f"Return the maximum sum of a non-empty contiguous subarray of `{param}`. "
            f"Elements may ALL be negative. Assume `{param}` is non-empty."
        )
        buggy = f"""def {fn}({param}: list[int]) -> int:
    best = 0
    cur = 0
    for val in {param}:
        cur = max(0, cur + val)
        best = max(best, cur)
    return best
"""
        fixed = f"""def {fn}({param}: list[int]) -> int:
    best = {param}[0]
    cur = {param}[0]
    for val in {param}[1:]:
        cur = val if cur < 0 else cur + val
        if cur > best:
            best = cur
    return best
"""
        def oracle(arr: list[int]) -> int:
            return max(sum(arr[i : j + 1]) for i in range(len(arr)) for j in range(i, len(arr)))

        cases = [([-5, -2, -8],), ([-1],), ([2, -1, 3, -5, 4],)]
        for _ in range(9):
            arr = [rng.randint(-12, 8) for _ in range(rng.randint(1, 18))]
            cases.append((arr,))
        tests = [(c, oracle(*c)) for c in cases]
        hint = f"`{fn}([-5, -2, -8])` returns `0` instead of `-2` because the base state allows empty subarrays."
    else:
        fn = f"min_{dom}_coins_exact"
        spec = (
            f"Given positive coin denominations `coins` and non-negative `target`, return the minimum number "
            f"of coins summing to `target`, or `-1` if impossible. When `target == 0`, return `0`."
        )
        buggy = f"""def {fn}(coins: list[int], target: int) -> int:
    inf = target + 1
    dp = [inf] * (target + 1)
    dp[0] = 1
    for c in coins:
        for amt in range(c, target + 1):
            dp[amt] = min(dp[amt], dp[amt - c] + 1)
    return -1 if dp[target] > target else dp[target]
"""
        fixed = f"""def {fn}(coins: list[int], target: int) -> int:
    inf = target + 1
    dp = [inf] * (target + 1)
    dp[0] = 0
    for c in coins:
        if c <= 0 or c > target:
            continue
        for amt in range(c, target + 1):
            cand = dp[amt - c] + 1
            if cand < dp[amt]:
                dp[amt] = cand
    return -1 if dp[target] > target else dp[target]
"""
        def oracle(coins: list[int], target: int) -> int:
            cs = sorted({c for c in coins if c > 0})
            @lru_cache(maxsize=None)
            def rec(rem: int) -> int:
                if rem == 0:
                    return 0
                best = 10**9
                for c in cs:
                    if c <= rem:
                        best = min(best, 1 + rec(rem - c))
                return best
            ans = rec(target)
            return -1 if ans >= 10**9 else ans

        cases = [([1, 3, 4], 6), ([2, 5], 0), ([2, 4], 7)]
        for _ in range(9):
            cs = [rng.randint(1, 8) for _ in range(rng.randint(1, 4))]
            cases.append((cs, rng.randint(0, 22)))
        tests = [(c, oracle(*c)) for c in cases]
        hint = f"`{fn}([1, 3, 4], 6)` returns `3` instead of `2` and `{fn}([2, 5], 0)` returns `1` instead of `0`."

    return {
        "family_id": "dbg_dp_base_case",
        "subtopic": "dp_base_case",
        "func_name": fn,
        "user_prompt": _fmt_dbg_prompt(fn, spec, buggy, hint),
        "buggy_code": buggy,
        "solution_code": fixed,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 2. Binary search boundary off-by-one (TRAIN)
# ---------------------------------------------------------------------------

def dbg_bsearch_boundary_off_by_one(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, param = _pick_domain(idx)
    mode = idx % 2
    if mode == 0:
        fn = f"{dom}_first_ge_index"
        spec = (
            f"Given a sorted non-decreasing list `{param}` and integer `target`, return the smallest index "
            f"`i` where `{param}[i] >= target`, or `len({param})` if all elements are smaller than `target`."
        )
        buggy = f"""def {fn}({param}: list[int], target: int) -> int:
    lo = 0
    hi = len({param}) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if {param}[mid] >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo
"""
        fixed = f"""def {fn}({param}: list[int], target: int) -> int:
    lo = 0
    hi = len({param})
    while lo < hi:
        mid = (lo + hi) // 2
        if {param}[mid] >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo
"""
        def oracle(arr: list[int], t: int) -> int:
            for i, x in enumerate(arr):
                if x >= t:
                    return i
            return len(arr)

        cases = [([], 5), ([1, 3, 5], 10), ([1, 3, 3, 5], 3), ([2, 4], 1)]
        for _ in range(9):
            arr = sorted(rng.randint(-10, 15) for _ in range(rng.randint(1, 15)))
            cases.append((arr, rng.randint(-12, 18)))
        tests = [(c, oracle(*c)) for c in cases]
        hint = f"`{fn}([1, 3, 5], 10)` returns `2` instead of `3` when `target` exceeds every element."
    else:
        fn = f"{dom}_last_le_index"
        spec = (
            f"Given a sorted non-decreasing list `{param}` and `target`, return the largest index `i` "
            f"with `{param}[i] <= target`, or `-1` if no such element exists (including empty input)."
        )
        buggy = f"""def {fn}({param}: list[int], target: int) -> int:
    lo = 0
    hi = len({param}) - 1
    ans = -1
    while lo < hi:
        mid = (lo + hi) // 2
        if {param}[mid] <= target:
            ans = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return ans
"""
        fixed = f"""def {fn}({param}: list[int], target: int) -> int:
    lo = 0
    hi = len({param}) - 1
    ans = -1
    while lo <= hi:
        mid = (lo + hi) // 2
        if {param}[mid] <= target:
            ans = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return ans
"""
        def oracle(arr: list[int], t: int) -> int:
            ans = -1
            for i, x in enumerate(arr):
                if x <= t:
                    ans = i
            return ans

        cases = [([], 5), ([4], 4), ([1, 2, 3], 3), ([2, 2, 5], 2), ([5, 8], 1)]
        for _ in range(9):
            arr = sorted(rng.randint(-10, 15) for _ in range(rng.randint(1, 15)))
            cases.append((arr, rng.randint(-12, 18)))
        tests = [(c, oracle(*c)) for c in cases]
        hint = f"`{fn}([4], 4)` returns `-1` instead of `0` and `{fn}([1, 2, 3], 3)` skips index `2`."

    return {
        "family_id": "dbg_bsearch_boundary_off_by_one",
        "subtopic": "bsearch_off_by_one",
        "func_name": fn,
        "user_prompt": _fmt_dbg_prompt(fn, spec, buggy, hint),
        "buggy_code": buggy,
        "solution_code": fixed,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 3. Heap tie-break / max-heap secondary order bug (TRAIN)
# ---------------------------------------------------------------------------

def dbg_heap_tiebreak_order(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    fn = f"dispatch_{dom}_top_k"
    spec = (
        f"Given `(name, priority)` tasks, select up to `k` tasks ordered by HIGHEST `priority` first; "
        f"when two tasks have the SAME `priority`, the lexicographically SMALLER `name` must come first. "
        f"Return the list of selected `name`s (or `[]` if `k <= 0`)."
    )
    buggy = f"""import heapq


def {fn}(tasks: list[tuple[str, int]], k: int) -> list[str]:
    if k <= 0:
        return []
    heap: list[tuple[int, str]] = []
    for name, prio in tasks:
        heapq.heappush(heap, (prio, name))
        if len(heap) > k:
            heapq.heappop(heap)
    out: list[str] = []
    while heap:
        out.append(heapq.heappop(heap)[1])
    out.reverse()
    return out
"""
    fixed = f"""import heapq


def {fn}(tasks: list[tuple[str, int]], k: int) -> list[str]:
    if k <= 0 or not tasks:
        return []
    heap: list[tuple[int, str]] = [(-prio, name) for name, prio in tasks]
    heapq.heapify(heap)
    out: list[str] = []
    for _ in range(min(k, len(heap))):
        out.append(heapq.heappop(heap)[1])
    return out
"""
    def oracle(tasks: list[tuple[str, int]], k: int) -> list[str]:
        if k <= 0:
            return []
        return [n for n, _ in sorted(tasks, key=lambda x: (-x[1], x[0]))[:k]]

    cases = [
        ([], 2),
        ([("beta", 5), ("alpha", 5), ("gamma", 5)], 2),
        ([("z", 10), ("a", 10), ("m", 3)], 2),
    ]
    names = ["alpha", "beta", "gamma", "delta", "eps", "zeta"]
    for _ in range(9):
        ts = [(rng.choice(names), rng.randint(1, 5)) for _ in range(rng.randint(2, 12))]
        cases.append((ts, rng.randint(1, len(ts))))
    tests = [(c, oracle(*c)) for c in cases]
    hint = f"`{fn}([('beta', 5), ('alpha', 5), ('gamma', 5)], 2)` returns `['gamma', 'beta']` instead of `['alpha', 'beta']` due to inverted min-heap tie eviction."

    return {
        "family_id": "dbg_heap_tiebreak_order",
        "subtopic": "heap_tiebreak",
        "func_name": fn,
        "user_prompt": _fmt_dbg_prompt(fn, spec, buggy, hint),
        "buggy_code": buggy,
        "solution_code": fixed,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 4. Mutable default / 2D grid row aliasing (TRAIN)
# ---------------------------------------------------------------------------

def dbg_mutable_default_aliasing(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    mode = idx % 2
    if mode == 0:
        fn = f"count_{dom}_reachable_cells"
        spec = (
            f"Given a rectangular grid of `0` (open) and `1` (wall), return the number of open cells "
            f"reachable from `(0, 0)` via 4-directional movement (including `(0, 0)` itself). Return `0` "
            f"if the grid is empty or `(0, 0)` is a wall."
        )
        buggy = f"""from collections import deque


def {fn}(grid: list[list[int]]) -> int:
    if not grid or not grid[0] or grid[0][0] == 1:
        return 0
    rows, cols = len(grid), len(grid[0])
    visited = [[False] * cols] * rows
    visited[0][0] = True
    q: deque[tuple[int, int]] = deque([(0, 0)])
    count = 0
    while q:
        r, c = q.popleft()
        count += 1
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 0 and not visited[nr][nc]:
                visited[nr][nc] = True
                q.append((nr, nc))
    return count
"""
        fixed = f"""from collections import deque


def {fn}(grid: list[list[int]]) -> int:
    if not grid or not grid[0] or grid[0][0] == 1:
        return 0
    rows, cols = len(grid), len(grid[0])
    visited = [[False] * cols for _ in range(rows)]
    visited[0][0] = True
    q: deque[tuple[int, int]] = deque([(0, 0)])
    count = 0
    while q:
        r, c = q.popleft()
        count += 1
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 0 and not visited[nr][nc]:
                visited[nr][nc] = True
                q.append((nr, nc))
    return count
"""
        def oracle(g: list[list[int]]) -> int:
            if not g or not g[0] or g[0][0] == 1:
                return 0
            R, C = len(g), len(g[0])
            seen = {(0, 0)}
            st = [(0, 0)]
            while st:
                r, c = st.pop()
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < R and 0 <= nc < C and g[nr][nc] == 0 and (nr, nc) not in seen:
                        seen.add((nr, nc))
                        st.append((nr, nc))
            return len(seen)

        cases = [([[0, 0], [0, 0]],), ([[0, 1], [0, 0]],), ([[1]],), ([],)]
        for _ in range(8):
            R, C = rng.randint(2, 5), rng.randint(2, 5)
            cases.append(([[1 if rng.random() < 0.3 else 0 for _ in range(C)] for _ in range(R)],))
        tests = [(c, oracle(*c)) for c in cases]
        hint = f"`{fn}([[0, 0], [0, 0]])` returns `2` instead of `4` because `[[False] * cols] * rows` aliases every row of `visited`."
    else:
        fn = f"collect_{dom}_running_totals"
        spec = (
            f"Given integer deltas `deltas` and an optional initial accumulator list `seed` (default empty), "
            f"return a new list containing `seed` followed by the running cumulative sums of `deltas` "
            f"(starting from `0` if `seed` is empty, or from `seed[-1]` if non-empty). Repeated calls with "
            f"the default `seed` must NOT leak state across calls or mutate the caller's list."
        )
        buggy = f"""def {fn}(deltas: list[int], seed: list[int] = []) -> list[int]:
    total = seed[-1] if seed else 0
    for d in deltas:
        total += d
        seed.append(total)
    return seed
"""
        fixed = f"""def {fn}(deltas: list[int], seed: list[int] | None = None) -> list[int]:
    out = list(seed) if seed is not None else []
    total = out[-1] if out else 0
    for d in deltas:
        total += d
        out.append(total)
    return out
"""
        def oracle(deltas: list[int], seed: list[int] | None = None) -> list[int]:
            res = [] if seed is None else list(seed)
            cur = res[-1] if res else 0
            for d in deltas:
                cur += d
                res.append(cur)
            return res

        cases: list[tuple[Any, ...]] = [
            ([1, 2, 3],),
            ([4, 5],),
            ([],),
            ([2, -1], [10]),
        ]
        for _ in range(8):
            ds = [rng.randint(-8, 8) for _ in range(rng.randint(1, 8))]
            cases.append((ds,))
        tests = [(c, oracle(*c)) for c in cases]
        hint = f"Calling `{fn}([1, 2, 3])` followed by `{fn}([4, 5])` returns `[1, 3, 6, 10, 15]` instead of `[4, 9]` due to a mutable default list."

    return {
        "family_id": "dbg_mutable_default_aliasing",
        "subtopic": "mutable_aliasing",
        "func_name": fn,
        "user_prompt": _fmt_dbg_prompt(fn, spec, buggy, hint),
        "buggy_code": buggy,
        "solution_code": fixed,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 5. Float precision / integer arithmetic bug (TRAIN)
# ---------------------------------------------------------------------------

def dbg_float_precision_accumulation(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    mode = idx % 2
    if mode == 0:
        fn = f"max_{dom}_collinear_points"
        spec = (
            f"Given a list of distinct 2D integer coordinates `points`, return the maximum number of points "
            f"that lie on the same straight line. Coordinates may be as large as `10**12`, so floating-point "
            f"slopes lose precision; use exact reduced integer fractions via `math.gcd`."
        )
        buggy = f"""def {fn}(points: list[tuple[int, int]]) -> int:
    n = len(points)
    if n <= 2:
        return n
    best = 2
    for i in range(n):
        slopes: dict[float, int] = {{}}
        x1, y1 = points[i]
        for j in range(i + 1, n):
            x2, y2 = points[j]
            key = float("inf") if x1 == x2 else (y2 - y1) / (x2 - x1)
            slopes[key] = slopes.get(key, 0) + 1
            if slopes[key] + 1 > best:
                best = slopes[key] + 1
    return best
"""
        fixed = f"""import math


def {fn}(points: list[tuple[int, int]]) -> int:
    n = len(points)
    if n <= 2:
        return n
    best = 2
    for i in range(n):
        slopes: dict[tuple[int, int], int] = {{}}
        x1, y1 = points[i]
        for j in range(i + 1, n):
            x2, y2 = points[j]
            dx = x2 - x1
            dy = y2 - y1
            if dx == 0:
                key = (1, 0)
            elif dy == 0:
                key = (0, 1)
            else:
                g = math.gcd(abs(dx), abs(dy))
                dx //= g
                dy //= g
                if dx < 0:
                    dx = -dx
                    dy = -dy
                key = (dy, dx)
            slopes[key] = slopes.get(key, 0) + 1
            if slopes[key] + 1 > best:
                best = slopes[key] + 1
    return best
"""
        def oracle(pts: list[tuple[int, int]]) -> int:
            n = len(pts)
            if n <= 2:
                return n
            best = 2
            for i in range(n):
                x1, y1 = pts[i]
                for j in range(i + 1, n):
                    x2, y2 = pts[j]
                    cnt = 2
                    for k in range(j + 1, n):
                        x3, y3 = pts[k]
                        if (y2 - y1) * (x3 - x1) == (y3 - y1) * (x2 - x1):
                            cnt += 1
                    best = max(best, cnt)
            return best

        big = 10**16 + 1
        cases = [
            ([],),
            ([(0, 0)],),
            ([(0, 0), (big, 1), (big + 1, 1)],),  # distinct slopes that collide in float64!
            ([(0, 0), (1, 1), (2, 2), (2, 0)],),
        ]
        for _ in range(7):
            pts = list({(rng.randint(-10, 10), rng.randint(-10, 10)) for _ in range(rng.randint(3, 10))})
            cases.append((pts,))
        tests = [(c, oracle(*c)) for c in cases]
        hint = f"`{fn}([(0, 0), ({big}, 1), ({big + 1}, 1)])` returns `3` instead of `2` because float64 rounds both slopes identically."
    else:
        fn = f"{dom}_exact_batches_needed"
        spec = (
            f"Given a list of positive item counts `counts` (up to `10**18`) and positive `batch_size`, "
            f"return `sum(ceil(c / batch_size))` using exact integer arithmetic without float rounding errors."
        )
        buggy = f"""import math


def {fn}(counts: list[int], batch_size: int) -> int:
    return sum(math.ceil(c / batch_size) for c in counts)
"""
        fixed = f"""def {fn}(counts: list[int], batch_size: int) -> int:
    return sum((c + batch_size - 1) // batch_size for c in counts)
"""
        def oracle(cs: list[int], b: int) -> int:
            tot = 0
            for c in cs:
                q, r = divmod(c, b)
                tot += q + (1 if r else 0)
            return tot

        huge = 10**18 + 1
        cases = [([], 5), ([huge], 10**18), ([10**18 - 1], 10**18), ([10, 11, 12], 5)]
        for _ in range(8):
            b = rng.randint(1, 20)
            cases.append(([rng.randint(1, 200) for _ in range(rng.randint(1, 10))], b))
        tests = [(c, oracle(*c)) for c in cases]
        hint = f"`{fn}([{huge}], 10**18)` returns `1` instead of `2` because float division `({huge}) / 10**18` rounds to `1.0`."

    return {
        "family_id": "dbg_float_precision_accumulation",
        "subtopic": "float_precision",
        "func_name": fn,
        "user_prompt": _fmt_dbg_prompt(fn, spec, buggy, hint),
        "buggy_code": buggy,
        "solution_code": fixed,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 6. Empty / singleton / duplicate edge-case bug (TRAIN)
# ---------------------------------------------------------------------------

def dbg_empty_singleton_edge(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, param = _pick_domain(idx)
    fn = f"{dom}_second_distinct_largest"
    spec = (
        f"Return the second largest DISTINCT integer in `{param}`, or `None` if fewer than 2 distinct "
        f"integers exist (including empty, single-element, or all-equal inputs). Values may be negative."
    )
    buggy = f"""def {fn}({param}: list[int]) -> int | None:
    first = {param}[0]
    second = -10**9
    for val in {param}[1:]:
        if val > first:
            second = first
            first = val
        elif val > second:
            second = val
    return second
"""
    fixed = f"""def {fn}({param}: list[int]) -> int | None:
    first: int | None = None
    second: int | None = None
    for val in {param}:
        if val == first or val == second:
            continue
        if first is None or val > first:
            second = first
            first = val
        elif second is None or val > second:
            second = val
    return second
"""
    def oracle(arr: list[int]) -> int | None:
        uniq = sorted(set(arr), reverse=True)
        return uniq[1] if len(uniq) >= 2 else None

    cases = [([],), ([7],), ([5, 5, 5],), ([5, 5, 3],), ([-10**12, -10**12 - 5],), ([1, 9, 9, 4],)]
    for _ in range(9):
        cases.append(([rng.randint(-15, 15) for _ in range(rng.randint(0, 15))],))
    tests = [(c, oracle(*c)) for c in cases]
    hint = f"Crashes on `[]`, returns `-10**9` on `[5, 5, 5]`, and returns `5` instead of `3` on `[5, 5, 3]` due to duplicate handling."

    return {
        "family_id": "dbg_empty_singleton_edge",
        "subtopic": "empty_singleton_edge",
        "func_name": fn,
        "user_prompt": _fmt_dbg_prompt(fn, spec, buggy, hint),
        "buggy_code": buggy,
        "solution_code": fixed,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 7. BFS visited-set / queue pop bug (TRAIN)
# ---------------------------------------------------------------------------

def dbg_bfs_visited_timing(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    fn = f"shortest_{dom}_hop_distance"
    spec = (
        f"Given an undirected graph on `n` nodes `0 .. n - 1` and `edges`, return the shortest path "
        f"length (in edges) from `start` to `goal`, or `-1` if unreachable."
    )
    buggy = f"""from collections import deque


def {fn}(n: int, edges: list[tuple[int, int]], start: int, goal: int) -> int:
    if start == goal:
        return 0
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    q: deque[tuple[int, int]] = deque([(start, 0)])
    visited = {{start}}
    while q:
        u, d = q.pop()
        for v in adj[u]:
            if v == goal:
                return d + 1
            if v not in visited:
                visited.add(v)
                q.append((v, d + 1))
    return -1
"""
    fixed = f"""from collections import deque


def {fn}(n: int, edges: list[tuple[int, int]], start: int, goal: int) -> int:
    if start == goal:
        return 0
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    q: deque[tuple[int, int]] = deque([(start, 0)])
    visited = {{start}}
    while q:
        u, d = q.popleft()
        for v in adj[u]:
            if v == goal:
                return d + 1
            if v not in visited:
                visited.add(v)
                q.append((v, d + 1))
    return -1
"""
    def oracle(n: int, edges: list[tuple[int, int]], s: int, g: int) -> int:
        dist = [10**9] * n
        dist[s] = 0
        for _ in range(n):
            for u, v in edges:
                dist[v] = min(dist[v], dist[u] + 1)
                dist[u] = min(dist[u], dist[v] + 1)
        return -1 if dist[g] >= 10**9 else dist[g]

    # Graph where DFS via pop() visits a longer branch before the direct 2-hop path!
    cases = [
        (5, [(0, 1), (1, 4), (0, 2), (2, 3), (3, 4)], 0, 4),
        (1, [], 0, 0),
        (3, [(0, 1)], 0, 2),
    ]
    for _ in range(9):
        n = rng.randint(3, 10)
        es = [(rng.randint(0, n - 1), rng.randint(0, n - 1)) for _ in range(rng.randint(2, n * 2))]
        cases.append((n, es, 0, n - 1))
    tests = [(c, oracle(*c)) for c in cases]
    hint = f"`{fn}(5, [(0, 1), (1, 4), (0, 2), (2, 3), (3, 4)], 0, 4)` returns `3` instead of `2` because `q.pop()` behaves as DFS instead of BFS."

    return {
        "family_id": "dbg_bfs_visited_timing",
        "subtopic": "bfs_bug",
        "func_name": fn,
        "user_prompt": _fmt_dbg_prompt(fn, spec, buggy, hint),
        "buggy_code": buggy,
        "solution_code": fixed,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 8. Sliding window shrink / zero-key deletion bug (TRAIN)
# ---------------------------------------------------------------------------

def dbg_sliding_window_shrink(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, param = _pick_domain(idx)
    fn = f"longest_{dom}_at_most_k_types"
    spec = (
        f"Return the length of the longest contiguous subarray of `{param}` with at most `k` distinct "
        f"values. Return `0` if `k <= 0` or `{param}` is empty."
    )
    buggy = f"""def {fn}({param}: list[int], k: int) -> int:
    if k <= 0 or not {param}:
        return 0
    counts: dict[int, int] = {{}}
    left = 0
    best = 0
    for right, val in enumerate({param}):
        counts[val] = counts.get(val, 0) + 1
        if len(counts) > k:
            lv = {param}[left]
            counts[lv] -= 1
            left += 1
        best = max(best, right - left + 1)
    return best
"""
    fixed = f"""def {fn}({param}: list[int], k: int) -> int:
    if k <= 0 or not {param}:
        return 0
    counts: dict[int, int] = {{}}
    left = 0
    best = 0
    for right, val in enumerate({param}):
        counts[val] = counts.get(val, 0) + 1
        while len(counts) > k:
            lv = {param}[left]
            counts[lv] -= 1
            if counts[lv] == 0:
                del counts[lv]
            left += 1
        best = max(best, right - left + 1)
    return best
"""
    def oracle(arr: list[int], k: int) -> int:
        if k <= 0:
            return 0
        best = 0
        for i in range(len(arr)):
            s: set[int] = set()
            for j in range(i, len(arr)):
                s.add(arr[j])
                if len(s) <= k:
                    best = max(best, j - i + 1)
                else:
                    break
        return best

    cases = [([], 2), ([1, 1, 2, 3, 3], 2), ([1, 2, 1, 2, 3], 2)]
    for _ in range(9):
        arr = [rng.randint(1, 6) for _ in range(rng.randint(2, 18))]
        cases.append((arr, rng.randint(1, 4)))
    tests = [(c, oracle(*c)) for c in cases]
    hint = f"`{fn}([1, 1, 2, 3, 3], 2)` returns `4` instead of `3` because it shrinks only once (`if`) and never removes zero-count keys from `counts`."

    return {
        "family_id": "dbg_sliding_window_shrink",
        "subtopic": "sliding_window_bug",
        "func_name": fn,
        "user_prompt": _fmt_dbg_prompt(fn, spec, buggy, hint),
        "buggy_code": buggy,
        "solution_code": fixed,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 9. Interval merge nested-end overwrite bug (TRAIN)
# ---------------------------------------------------------------------------

def dbg_interval_merge_sort_order(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    fn = f"merge_{dom}_spans"
    spec = (
        f"Merge all overlapping or touching closed intervals `[start, end]` (`start <= end`) and return "
        f"the sorted list of disjoint merged intervals."
    )
    buggy = f"""def {fn}(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e:
            merged[-1] = (prev_s, end)
        else:
            merged.append((start, end))
    return merged
"""
    fixed = f"""def {fn}(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e:
            if end > prev_e:
                merged[-1] = (prev_s, end)
        else:
            merged.append((start, end))
    return merged
"""
    def oracle(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
        if not ivs:
            return []
        pts = sorted({x for a, b in ivs for x in (a, b)})
        res: list[tuple[int, int]] = []
        for i, p in enumerate(pts):
            if any(a <= p <= b for a, b in ivs):
                if not res or res[-1][1] < p:
                    res.append((p, p))
            if i + 1 < len(pts):
                mid = (p + pts[i + 1]) / 2.0
                if any(a < mid < b for a, b in ivs):
                    res[-1] = (res[-1][0], pts[i + 1])
        return res

    cases = [([],), ([(1, 10), (2, 5), (6, 8)],), ([(1, 4), (4, 6)],)]
    for _ in range(9):
        ivs = [(a := rng.randint(0, 15), a + rng.randint(0, 10)) for _ in range(rng.randint(2, 10))]
        cases.append((ivs,))
    tests = [(c, oracle(*c)) for c in cases]
    hint = f"`{fn}([(1, 10), (2, 5), (6, 8)])` returns `[(1, 5), (6, 8)]` instead of `[(1, 10)]` because a nested interval shrinks `prev_e`."

    return {
        "family_id": "dbg_interval_merge_sort_order",
        "subtopic": "interval_merge_bug",
        "func_name": fn,
        "user_prompt": _fmt_dbg_prompt(fn, spec, buggy, hint),
        "buggy_code": buggy,
        "solution_code": fixed,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 10. Prefix sum hash-map update-before-query / missing zero init (TRAIN)
# ---------------------------------------------------------------------------

def dbg_prefix_sum_zero_init(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, param = _pick_domain(idx)
    fn = f"count_{dom}_zero_sum_or_target"
    spec = (
        f"Return the number of non-empty contiguous subarrays of `{param}` whose sum equals `target`. "
        f"Note that `target` may be `0` and elements may be negative, zero, or positive."
    )
    buggy = f"""def {fn}({param}: list[int], target: int) -> int:
    counts: dict[int, int] = {{0: 1}}
    prefix = 0
    total = 0
    for val in {param}:
        prefix += val
        counts[prefix] = counts.get(prefix, 0) + 1
        total += counts.get(prefix - target, 0)
    return total
"""
    fixed = f"""def {fn}({param}: list[int], target: int) -> int:
    counts: dict[int, int] = {{0: 1}}
    prefix = 0
    total = 0
    for val in {param}:
        prefix += val
        total += counts.get(prefix - target, 0)
        counts[prefix] = counts.get(prefix, 0) + 1
    return total
"""
    def oracle(arr: list[int], target: int) -> int:
        return sum(1 for i in range(len(arr)) for j in range(i, len(arr)) if sum(arr[i : j + 1]) == target)

    cases = [([], 0), ([1, 2, 3], 0), ([0, 0], 0), ([1, -1, 2], 0)]
    for _ in range(9):
        arr = [rng.randint(-5, 5) for _ in range(rng.randint(1, 15))]
        cases.append((arr, rng.randint(-4, 4)))
    tests = [(c, oracle(*c)) for c in cases]
    hint = f"`{fn}([1, 2, 3], 0)` returns `3` instead of `0` because inserting `prefix` into `counts` before querying `prefix - target` self-matches empty subarrays when `target == 0`."

    return {
        "family_id": "dbg_prefix_sum_zero_init",
        "subtopic": "prefix_sum_bug",
        "func_name": fn,
        "user_prompt": _fmt_dbg_prompt(fn, spec, buggy, hint),
        "buggy_code": buggy,
        "solution_code": fixed,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 11. Dijkstra greedy-first-visit / missing relaxation bug (TRAIN)
# ---------------------------------------------------------------------------

def dbg_dijkstra_stale_or_relax(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    fn = f"{dom}_shortest_weighted_path"
    spec = (
        f"Given a directed weighted graph on `n` nodes `0 .. n - 1` with non-negative edges `(u, v, w)`, "
        f"return the shortest path distance from `start` to `goal`, or `-1` if unreachable."
    )
    buggy = f"""import heapq


def {fn}(n: int, edges: list[tuple[int, int, int]], start: int, goal: int) -> int:
    if start == goal:
        return 0
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    visited = {{start}}
    pq: list[tuple[int, int]] = [(0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == goal:
            return d
        for v, w in adj[u]:
            if v not in visited:
                visited.add(v)
                heapq.heappush(pq, (d + w, v))
    return -1
"""
    fixed = f"""import heapq


def {fn}(n: int, edges: list[tuple[int, int, int]], start: int, goal: int) -> int:
    if start == goal:
        return 0
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    inf = 10**18
    dist = [inf] * n
    dist[start] = 0
    pq: list[tuple[int, int]] = [(0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if d != dist[u]:
            continue
        if u == goal:
            return d
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return -1
"""
    def oracle(n: int, edges: list[tuple[int, int, int]], s: int, g: int) -> int:
        inf = 10**18
        dist = [inf] * n
        dist[s] = 0
        for _ in range(n):
            for u, v, w in edges:
                if dist[u] + w < dist[v]:
                    dist[v] = dist[u] + w
        return -1 if dist[g] >= inf else dist[g]

    cases = [
        (3, [(0, 2, 10), (0, 1, 2), (1, 2, 3)], 0, 2),
        (1, [], 0, 0),
        (3, [(0, 1, 4)], 0, 2),
    ]
    for _ in range(9):
        n = rng.randint(3, 9)
        es = [(rng.randint(0, n - 1), rng.randint(0, n - 1), rng.randint(0, 15)) for _ in range(rng.randint(2, n * 2))]
        cases.append((n, es, 0, n - 1))
    tests = [(c, oracle(*c)) for c in cases]
    hint = f"`{fn}(3, [(0, 2, 10), (0, 1, 2), (1, 2, 3)], 0, 2)` returns `10` instead of `5` because marking `visited` on push blocks cheaper relaxations."

    return {
        "family_id": "dbg_dijkstra_stale_or_relax",
        "subtopic": "dijkstra_bug",
        "func_name": fn,
        "user_prompt": _fmt_dbg_prompt(fn, spec, buggy, hint),
        "buggy_code": buggy,
        "solution_code": fixed,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 12. Monotonic stack duplicate double-counting bug (TRAIN)
# ---------------------------------------------------------------------------

def dbg_mono_stack_strict_tie(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, param = _pick_domain(idx)
    mod = 10**9 + 7
    fn = f"sum_{dom}_subarray_minimums"
    spec = (
        f"Return the sum of `min(subarray)` over all non-empty contiguous subarrays of `{param}` "
        f"(non-negative integers), modulo `10**9 + 7`. Duplicates in `{param}` must be counted exactly once."
    )
    buggy = f"""def {fn}({param}: list[int]) -> int:
    mod = {mod}
    n = len({param})
    left = [0] * n
    right = [0] * n
    stack: list[int] = []
    for i, val in enumerate({param}):
        while stack and {param}[stack[-1]] >= val:
            stack.pop()
        left[i] = i - stack[-1] if stack else i + 1
        stack.append(i)
    stack.clear()
    for i in range(n - 1, -1, -1):
        val = {param}[i]
        while stack and {param}[stack[-1]] >= val:
            stack.pop()
        right[i] = stack[-1] - i if stack else n - i
        stack.append(i)
    total = 0
    for i, val in enumerate({param}):
        total = (total + val * left[i] * right[i]) % mod
    return total
"""
    fixed = f"""def {fn}({param}: list[int]) -> int:
    mod = {mod}
    n = len({param})
    left = [0] * n
    right = [0] * n
    stack: list[int] = []
    for i, val in enumerate({param}):
        while stack and {param}[stack[-1]] > val:
            stack.pop()
        left[i] = i - stack[-1] if stack else i + 1
        stack.append(i)
    stack.clear()
    for i in range(n - 1, -1, -1):
        val = {param}[i]
        while stack and {param}[stack[-1]] >= val:
            stack.pop()
        right[i] = stack[-1] - i if stack else n - i
        stack.append(i)
    total = 0
    for i, val in enumerate({param}):
        total = (total + val * left[i] * right[i]) % mod
    return total
"""
    def oracle(arr: list[int]) -> int:
        tot = 0
        for i in range(len(arr)):
            mn = arr[i]
            for j in range(i, len(arr)):
                mn = min(mn, arr[j])
                tot = (tot + mn) % mod
        return tot

    cases = [([],), ([2, 2],), ([3, 1, 2, 1],), ([5],)]
    for _ in range(9):
        cases.append(([rng.randint(1, 10) for _ in range(rng.randint(2, 16))],))
    tests = [(c, oracle(*c)) for c in cases]
    hint = f"`{fn}([2, 2])` returns `8` instead of `6` because using `>=` on both passes double-counts subarrays containing duplicate minimums."

    return {
        "family_id": "dbg_mono_stack_strict_tie",
        "subtopic": "mono_stack_bug",
        "func_name": fn,
        "user_prompt": _fmt_dbg_prompt(fn, spec, buggy, hint),
        "buggy_code": buggy,
        "solution_code": fixed,
        "tests": tests,
    }


# ===========================================================================
# VAL-ONLY BUG FAMILIES (3 completely disjoint families x 12 = 36 val rows)
# ===========================================================================

# ---------------------------------------------------------------------------
# VAL 1: Topological sort cycle / duplicate-edge bug
# ---------------------------------------------------------------------------

def dbg_val_topo_cycle_indegree(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    fn = f"can_{dom}_schedule_all"
    spec = (
        f"Given `n` tasks `0 .. n - 1` and directed prerequisites `(u, v)` (`u` before `v`), return `True` "
        f"if all `n` tasks can be completed without a cycle, or `False` otherwise. Parallel duplicate edges "
        f"or disconnected cycles must be handled accurately."
    )
    buggy = f"""from collections import deque


def {fn}(n: int, deps: list[tuple[int, int]]) -> bool:
    adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v in deps:
        adj[u].append(v)
        indeg[v] += 1
    q: deque[int] = deque(i for i in range(n) if indeg[i] == 0)
    if not q and n > 0:
        return False
    while q:
        u = q.popleft()
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return True
"""
    fixed = f"""from collections import deque


def {fn}(n: int, deps: list[tuple[int, int]]) -> bool:
    adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v in set(deps):
        adj[u].append(v)
        indeg[v] += 1
    q: deque[int] = deque(i for i in range(n) if indeg[i] == 0)
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return visited == n
"""
    def oracle(n: int, deps: list[tuple[int, int]]) -> bool:
        es = set(deps)
        rem = set(range(n))
        while rem:
            ready = {u for u in rem if all(a not in rem for a, b in es if b == u)}
            if not ready:
                return False
            rem -= ready
        return True

    cases = [
        (0, []),
        (3, [(1, 2), (2, 1)]),  # node 0 has indeg 0, so buggy returns True despite cycle 1<->2!
        (4, [(0, 1), (1, 2), (2, 3)]),
    ]
    for _ in range(9):
        n = rng.randint(2, 8)
        es = [(rng.randint(0, n - 1), rng.randint(0, n - 1)) for _ in range(rng.randint(1, n + 2))]
        cases.append((n, es))
    tests = [(c, oracle(*c)) for c in cases]
    hint = f"`{fn}(3, [(1, 2), (2, 1)])` returns `True` instead of `False` because node `0` seeds the queue while the disconnected cycle `1 <-> 2` is never visited."

    return {
        "family_id": "dbg_val_topo_cycle_indegree",
        "subtopic": "topo_cycle_bug",
        "func_name": fn,
        "user_prompt": _fmt_dbg_prompt(fn, spec, buggy, hint),
        "buggy_code": buggy,
        "solution_code": fixed,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# VAL 2: DSU raw parent comparison instead of find()
# ---------------------------------------------------------------------------

def dbg_val_dsu_root_comparison(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    fn = f"count_{dom}_final_groups"
    spec = (
        f"Given `n` elements `0 .. n - 1` and undirected union operations `edges`, return the final "
        f"number of connected components."
    )
    buggy = f"""def {fn}(n: int, edges: list[tuple[int, int]]) -> int:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        if find(u) != find(v):
            parent[u] = v
    return len({{find(i) for i in range(n)}})
"""
    fixed = f"""def {fn}(n: int, edges: list[tuple[int, int]]) -> int:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
    return len({{find(i) for i in range(n)}})
"""
    def oracle(n: int, edges: list[tuple[int, int]]) -> int:
        adj: list[list[int]] = [[] for _ in range(n)]
        for u, v in edges:
            adj[u].append(v)
            adj[v].append(u)
        seen = [False] * n
        comps = 0
        for i in range(n):
            if not seen[i]:
                comps += 1
                st = [i]
                seen[i] = True
                while st:
                    x = st.pop()
                    for y in adj[x]:
                        if not seen[y]:
                            seen[y] = True
                            st.append(y)
        return comps

    # Merging (0,1) -> parent[0]=1, then (0,2) sets parent[0]=2 detaching 1!
    cases = [
        (0, []),
        (3, [(0, 1), (0, 2)]),
        (5, [(0, 1), (1, 2), (0, 3), (3, 4)]),
    ]
    for _ in range(9):
        n = rng.randint(3, 10)
        es = [(rng.randint(0, n - 1), rng.randint(0, n - 1)) for _ in range(rng.randint(2, n + 3))]
        cases.append((n, es))
    tests = [(c, oracle(*c)) for c in cases]
    hint = f"`{fn}(3, [(0, 1), (0, 2)])` returns `2` instead of `1` because `parent[u] = v` overwrites `u`'s parent instead of linking roots `parent[find(u)] = find(v)`."

    return {
        "family_id": "dbg_val_dsu_root_comparison",
        "subtopic": "dsu_bug",
        "func_name": fn,
        "user_prompt": _fmt_dbg_prompt(fn, spec, buggy, hint),
        "buggy_code": buggy,
        "solution_code": fixed,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# VAL 3: 0/1 Knapsack forward-iteration reuse bug
# ---------------------------------------------------------------------------

def dbg_val_knapsack_iteration_dir(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    fn = f"max_{dom}_single_use_pack"
    spec = (
        f"Each item `(weight, value)` (`weight >= 1`, `value >= 0`) may be picked AT MOST ONCE. "
        f"Return the maximum total value fitting within integer `capacity`."
    )
    buggy = f"""def {fn}(items: list[tuple[int, int]], capacity: int) -> int:
    if capacity <= 0 or not items:
        return 0
    dp = [0] * (capacity + 1)
    for weight, value in items:
        for w in range(weight, capacity + 1):
            dp[w] = max(dp[w], dp[w - weight] + value)
    return dp[capacity]
"""
    fixed = f"""def {fn}(items: list[tuple[int, int]], capacity: int) -> int:
    if capacity <= 0 or not items:
        return 0
    dp = [0] * (capacity + 1)
    for weight, value in items:
        if weight > capacity:
            continue
        for w in range(capacity, weight - 1, -1):
            cand = dp[w - weight] + value
            if cand > dp[w]:
                dp[w] = cand
    return dp[capacity]
"""
    def oracle(items: list[tuple[int, int]], cap: int) -> int:
        @lru_cache(maxsize=None)
        def rec(i: int, rem: int) -> int:
            if i == len(items) or rem <= 0:
                return 0
            best = rec(i + 1, rem)
            if items[i][0] <= rem:
                best = max(best, items[i][1] + rec(i + 1, rem - items[i][0]))
            return best
        return rec(0, cap)

    cases = [([], 5), ([(2, 7)], 6), ([(2, 5), (3, 8), (4, 9)], 7)]
    for _ in range(9):
        its = [(rng.randint(1, 7), rng.randint(1, 20)) for _ in range(rng.randint(1, 9))]
        cases.append((its, rng.randint(2, 18)))
    tests = [(c, oracle(*c)) for c in cases]
    hint = f"`{fn}([(2, 7)], 6)` returns `21` instead of `7` because iterating `w` forward reuses the same item multiple times."

    return {
        "family_id": "dbg_val_knapsack_iteration_dir",
        "subtopic": "knapsack_dir_bug",
        "func_name": fn,
        "user_prompt": _fmt_dbg_prompt(fn, spec, buggy, hint),
        "buggy_code": buggy,
        "solution_code": fixed,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# Family Registries (strictly disjoint Train vs Val!)
# ---------------------------------------------------------------------------

TRAIN_FAMILIES: list[tuple[str, Callable[[int, random.Random], dict[str, Any]]]] = [
    ("dbg_dp_base_case", dbg_dp_base_case),
    ("dbg_bsearch_boundary_off_by_one", dbg_bsearch_boundary_off_by_one),
    ("dbg_heap_tiebreak_order", dbg_heap_tiebreak_order),
    ("dbg_mutable_default_aliasing", dbg_mutable_default_aliasing),
    ("dbg_float_precision_accumulation", dbg_float_precision_accumulation),
    ("dbg_empty_singleton_edge", dbg_empty_singleton_edge),
    ("dbg_bfs_visited_timing", dbg_bfs_visited_timing),
    ("dbg_sliding_window_shrink", dbg_sliding_window_shrink),
    ("dbg_interval_merge_sort_order", dbg_interval_merge_sort_order),
    ("dbg_prefix_sum_zero_init", dbg_prefix_sum_zero_init),
    ("dbg_dijkstra_stale_or_relax", dbg_dijkstra_stale_or_relax),
    ("dbg_mono_stack_strict_tie", dbg_mono_stack_strict_tie),
]

VAL_FAMILIES: list[tuple[str, Callable[[int, random.Random], dict[str, Any]]]] = [
    ("dbg_val_topo_cycle_indegree", dbg_val_topo_cycle_indegree),
    ("dbg_val_dsu_root_comparison", dbg_val_dsu_root_comparison),
    ("dbg_val_knapsack_iteration_dir", dbg_val_knapsack_iteration_dir),
]
