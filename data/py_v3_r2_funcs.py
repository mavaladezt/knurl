"""Clean-room parameterized algorithmic function synthesis families for Py-v3 Round 2.

24 train-only families x 20 instances = 480 train rows.
4 val-only families x 17 instances = 68 val rows.
Every instance produces an independent brute-force / reference oracle test suite
covering boundary (empty, single, duplicates, negatives, extremes) and randomized cases.
"""

from __future__ import annotations

import bisect
import collections
import heapq
import math
import random
from functools import lru_cache
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Helpers for realistic naming & clean prompt formatting
# ---------------------------------------------------------------------------

DOMAINS = [
    ("telemetry", "readings"),
    ("warehouse", "loads"),
    ("ledger", "deltas"),
    ("network", "packets"),
    ("scheduler", "weights"),
    ("sensor", "samples"),
    ("pipeline", "metrics"),
    ("cluster", "scores"),
    ("transit", "volumes"),
    ("factory", "batches"),
    ("archive", "entries"),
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


def _fmt_prompt(sig: str, doc: str, examples: list[tuple[str, Any]]) -> str:
    ex_lines = "\n".join(f"- `{call}` -> `{res!r}`" for call, res in examples)
    return (
        f"Implement the Python 3.12 function `{sig.split('(')[0].replace('def ', '').strip()}` "
        f"matching the exact signature and specification below.\n\n"
        f"### Signature\n```python\n{sig}\n```\n\n"
        f"### Specification\n{doc}\n\n"
        f"### Examples\n{ex_lines}\n"
    )


# ---------------------------------------------------------------------------
# 1. Prefix sums & modular subarrays (TRAIN)
# ---------------------------------------------------------------------------

def fam_prefix_mod_subarrays(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, param = _pick_domain(idx)
    mode = idx % 4
    if mode == 0:
        fn = f"count_{dom}_target_runs"
        sig = f"def {fn}({param}: list[int], target: int) -> int:"
        doc = (
            f"Return the total number of non-empty contiguous subarrays of `{param}` "
            f"whose element sum equals `target`. Elements may be negative, zero, or positive. "
            f"Achieve O(n) time complexity."
        )
        code = f"""def {fn}({param}: list[int], target: int) -> int:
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
            ans = 0
            for i in range(len(arr)):
                s = 0
                for j in range(i, len(arr)):
                    s += arr[j]
                    if s == target:
                        ans += 1
            return ans

        cases = [
            ([], 0), ([5], 5), ([5], 0), ([0, 0, 0], 0),
            ([-2, 2, -2, 2], 0), ([3, -1, -2, 4, -4, 3], 0),
        ]
        for _ in range(10):
            n = rng.randint(1, 25)
            arr = [rng.randint(-6, 6) for _ in range(n)]
            t = rng.randint(-10, 10)
            cases.append((arr, t))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[3:5]]
    elif mode == 1:
        fn = f"longest_{dom}_target_span"
        sig = f"def {fn}({param}: list[int], target: int) -> int:"
        doc = (
            f"Return the length of the longest contiguous subarray of `{param}` whose sum equals `target`. "
            f"Return `0` if no such subarray exists. Elements can be negative, zero, or positive. "
            f"Run in O(n) time."
        )
        code = f"""def {fn}({param}: list[int], target: int) -> int:
    first_seen: dict[int, int] = {{0: -1}}
    prefix = 0
    best = 0
    for i, val in enumerate({param}):
        prefix += val
        need = prefix - target
        if need in first_seen:
            best = max(best, i - first_seen[need])
        if prefix not in first_seen:
            first_seen[prefix] = i
    return best
"""
        def oracle(arr: list[int], target: int) -> int:
            best = 0
            for i in range(len(arr)):
                s = 0
                for j in range(i, len(arr)):
                    s += arr[j]
                    if s == target:
                        best = max(best, j - i + 1)
            return best

        cases = [
            ([], 3), ([4], 4), ([4], 2), ([0, 0, 0], 0),
            ([1, -1, 5, -2, 3], 3), ([-2, -1, 2, 1], 1),
        ]
        for _ in range(10):
            n = rng.randint(1, 25)
            arr = [rng.randint(-5, 5) for _ in range(n)]
            t = rng.randint(-8, 8)
            cases.append((arr, t))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[4:6]]
    elif mode == 2:
        mod = rng.choice([3, 5, 7, 11, 13])
        rem = rng.randint(0, mod - 1)
        fn = f"count_{dom}_mod{mod}_r{rem}"
        sig = f"def {fn}({param}: list[int]) -> int:"
        doc = (
            f"Return the number of non-empty contiguous subarrays of `{param}` whose sum satisfies "
            f"`subarray_sum % {mod} == {rem}` (using Python's non-negative modulo semantics). "
            f"Elements may be negative. Solve in O(n) time."
        )
        code = f"""def {fn}({param}: list[int]) -> int:
    mod = {mod}
    rem = {rem}
    seen: dict[int, int] = {{0: 1}}
    prefix = 0
    total = 0
    for val in {param}:
        prefix = (prefix + val) % mod
        need = (prefix - rem) % mod
        total += seen.get(need, 0)
        seen[prefix] = seen.get(prefix, 0) + 1
    return total
"""
        def oracle(arr: list[int], _m: int = mod, _r: int = rem) -> int:
            ans = 0
            for i in range(len(arr)):
                s = 0
                for j in range(i, len(arr)):
                    s += arr[j]
                    if s % _m == _r:
                        ans += 1
            return ans

        cases = [([],), ([rem],), ([-mod + rem],), ([0, 0, 0],), ([1, -2, 3, -4, 5],)]
        for _ in range(10):
            arr = [rng.randint(-15, 15) for _ in range(rng.randint(1, 25))]
            cases.append((arr,))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[1:3]]
    else:
        mod = rng.choice([4, 6, 8, 9])
        fn = f"longest_{dom}_divisible_by_{mod}"
        sig = f"def {fn}({param}: list[int]) -> int:"
        doc = (
            f"Return the length of the longest contiguous subarray of `{param}` whose sum is "
            f"divisible by `{mod}`. Return `0` if none exists. Elements may be negative. Solve in O(n) time."
        )
        code = f"""def {fn}({param}: list[int]) -> int:
    mod = {mod}
    first: dict[int, int] = {{0: -1}}
    prefix = 0
    best = 0
    for i, val in enumerate({param}):
        prefix = (prefix + val) % mod
        if prefix in first:
            best = max(best, i - first[prefix])
        else:
            first[prefix] = i
    return best
"""
        def oracle(arr: list[int], _m: int = mod) -> int:
            best = 0
            for i in range(len(arr)):
                s = 0
                for j in range(i, len(arr)):
                    s += arr[j]
                    if s % _m == 0:
                        best = max(best, j - i + 1)
            return best

        cases = [([],), ([mod],), ([1],), ([-1, 1, -mod, mod],)]
        for _ in range(10):
            arr = [rng.randint(-20, 20) for _ in range(rng.randint(1, 25))]
            cases.append((arr,))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[3:5]]

    return {
        "family_id": "func_prefix_mod_subarrays",
        "subtopic": "prefix_sums",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 2. Difference array range updates (TRAIN)
# ---------------------------------------------------------------------------

def fam_diff_array_range_peak(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    mode = idx % 3
    if mode == 0:
        fn = f"{dom}_range_peak_level"
        sig = f"def {fn}(size: int, updates: list[tuple[int, int, int]]) -> int:"
        doc = (
            f"Start with a zero-initialized array of length `size`. Each update `(left, right, delta)` "
            f"adds `delta` to every index `i` with `left <= i <= right` (0-indexed, inclusive). "
            f"Return the maximum final value in the array, or `0` if `size == 0`. Use O(size + len(updates)) time."
        )
        code = f"""def {fn}(size: int, updates: list[tuple[int, int, int]]) -> int:
    if size <= 0:
        return 0
    diff = [0] * (size + 1)
    for left, right, delta in updates:
        lo = max(0, left)
        hi = min(size - 1, right)
        if lo <= hi:
            diff[lo] += delta
            diff[hi + 1] -= delta
    cur = 0
    best = -(10**18)
    for i in range(size):
        cur += diff[i]
        if cur > best:
            best = cur
    return best
"""
        def oracle(size: int, updates: list[tuple[int, int, int]]) -> int:
            if size <= 0:
                return 0
            arr = [0] * size
            for l, r, d in updates:
                for i in range(max(0, l), min(size - 1, r) + 1):
                    arr[i] += d
            return max(arr)

        cases = [
            (0, []), (1, [(0, 0, -5)]), (5, []), (5, [(0, 4, -3), (1, 2, -2)]),
            (6, [(1, 3, 4), (2, 5, 3), (0, 2, -1)]),
        ]
        for _ in range(10):
            sz = rng.randint(1, 30)
            ups = []
            for _ in range(rng.randint(1, 20)):
                a = rng.randint(0, sz - 1)
                b = rng.randint(a, sz - 1)
                ups.append((a, b, rng.randint(-10, 10)))
            cases.append((sz, ups))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in [tests[3], tests[4]]]
    elif mode == 1:
        fn = f"count_{dom}_over_threshold"
        sig = f"def {fn}(size: int, updates: list[tuple[int, int, int]], threshold: int) -> int:"
        doc = (
            f"Start with an array of `size` zeros. Apply each inclusive range update `(left, right, delta)`. "
            f"Return how many indices have a final value strictly greater than `threshold`. "
            f"Use a difference array for O(size + len(updates)) time."
        )
        code = f"""def {fn}(size: int, updates: list[tuple[int, int, int]], threshold: int) -> int:
    if size <= 0:
        return 0
    diff = [0] * (size + 1)
    for left, right, delta in updates:
        lo = max(0, left)
        hi = min(size - 1, right)
        if lo <= hi:
            diff[lo] += delta
            diff[hi + 1] -= delta
    cur = 0
    count = 0
    for i in range(size):
        cur += diff[i]
        if cur > threshold:
            count += 1
    return count
"""
        def oracle(size: int, updates: list[tuple[int, int, int]], threshold: int) -> int:
            arr = [0] * max(0, size)
            for l, r, d in updates:
                for i in range(max(0, l), min(size - 1, r) + 1):
                    arr[i] += d
            return sum(1 for x in arr if x > threshold)

        cases = [
            (0, [], 0), (4, [], -1), (4, [(0, 2, 5), (1, 3, -2)], 3),
            (5, [(0, 4, -4)], -5),
        ]
        for _ in range(10):
            sz = rng.randint(1, 25)
            ups = [(a := rng.randint(0, sz - 1), rng.randint(a, sz - 1), rng.randint(-8, 8)) for _ in range(rng.randint(1, 15))]
            cases.append((sz, ups, rng.randint(-10, 10)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r}, {c[2]!r})", r) for c, r in tests[2:4]]
    else:
        fn = f"{dom}_clamped_range_total"
        sig = f"def {fn}(base: list[int], updates: list[tuple[int, int, int]], lo_cap: int, hi_cap: int) -> int:"
        doc = (
            f"Apply each inclusive range update `(left, right, delta)` to a copy of `base`, "
            f"then clamp every element into `[lo_cap, hi_cap]` and return the sum of all clamped elements. "
            f"Do not mutate `base`. Use O(len(base) + len(updates)) time."
        )
        code = f"""def {fn}(base: list[int], updates: list[tuple[int, int, int]], lo_cap: int, hi_cap: int) -> int:
    n = len(base)
    if n == 0:
        return 0
    diff = [0] * (n + 1)
    for left, right, delta in updates:
        lo = max(0, left)
        hi = min(n - 1, right)
        if lo <= hi:
            diff[lo] += delta
            diff[hi + 1] -= delta
    cur = 0
    total = 0
    for i, val in enumerate(base):
        cur += diff[i]
        v = val + cur
        if v < lo_cap:
            v = lo_cap
        elif v > hi_cap:
            v = hi_cap
        total += v
    return total
"""
        def oracle(base: list[int], updates: list[tuple[int, int, int]], lo_cap: int, hi_cap: int) -> int:
            arr = list(base)
            for l, r, d in updates:
                for i in range(max(0, l), min(len(arr) - 1, r) + 1):
                    arr[i] += d
            return sum(max(lo_cap, min(hi_cap, x)) for x in arr)

        cases = [
            ([], [], 0, 10), ([5], [(0, 0, 10)], 0, 8),
            ([1, 2, 3, 4], [(0, 2, 5), (1, 3, -4)], 0, 6),
        ]
        for _ in range(10):
            n = rng.randint(1, 25)
            base = [rng.randint(-10, 10) for _ in range(n)]
            ups = [(a := rng.randint(0, n - 1), rng.randint(a, n - 1), rng.randint(-8, 8)) for _ in range(rng.randint(0, 12))]
            lo_c = rng.randint(-10, 0)
            hi_c = rng.randint(lo_c, 15)
            cases.append((base, ups, lo_c, hi_c))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r}, {c[2]!r}, {c[3]!r})", r) for c, r in tests[1:3]]

    return {
        "family_id": "func_diff_array_range_peak",
        "subtopic": "prefix_sums",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 3. Sliding window with budget / distinct / bounds (TRAIN)
# ---------------------------------------------------------------------------

def fam_sliding_at_most_k_budget(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, param = _pick_domain(idx)
    mode = idx % 4
    if mode == 0:
        fn = f"longest_{dom}_k_distinct"
        sig = f"def {fn}({param}: list[int], max_distinct: int) -> int:"
        doc = (
            f"Return the length of the longest contiguous subarray of `{param}` containing "
            f"at most `max_distinct` distinct values. Return `0` if `max_distinct <= 0` or `{param}` is empty. "
            f"Run in O(n) time."
        )
        code = f"""def {fn}({param}: list[int], max_distinct: int) -> int:
    if max_distinct <= 0 or not {param}:
        return 0
    freq: dict[int, int] = {{}}
    left = 0
    best = 0
    for right, val in enumerate({param}):
        freq[val] = freq.get(val, 0) + 1
        while len(freq) > max_distinct:
            lv = {param}[left]
            freq[lv] -= 1
            if freq[lv] == 0:
                del freq[lv]
            left += 1
        best = max(best, right - left + 1)
    return best
"""
        def oracle(arr: list[int], k: int) -> int:
            if k <= 0:
                return 0
            best = 0
            for i in range(len(arr)):
                seen: set[int] = set()
                for j in range(i, len(arr)):
                    seen.add(arr[j])
                    if len(seen) <= k:
                        best = max(best, j - i + 1)
                    else:
                        break
            return best

        cases = [([], 2), ([1, 2, 3], 0), ([7], 1), ([1, 1, 1], 1), ([1, 2, 1, 3, 2, 2], 2)]
        for _ in range(10):
            arr = [rng.randint(0, 6) for _ in range(rng.randint(1, 25))]
            cases.append((arr, rng.randint(0, 5)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in [tests[1], tests[4]]]
    elif mode == 1:
        fn = f"count_{dom}_sum_in_bounds"
        sig = f"def {fn}({param}: list[int], low: int, high: int) -> int:"
        doc = (
            f"Given a list of non-negative integers `{param}`, return the number of non-empty contiguous "
            f"subarrays whose sum satisfies `low <= subarray_sum <= high`. Return `0` if `low > high`. "
            f"Achieve O(n) time using sliding windows."
        )
        code = f"""def {fn}({param}: list[int], low: int, high: int) -> int:
    if low > high or not {param}:
        return 0

    def at_most(limit: int) -> int:
        if limit < 0:
            return 0
        left = 0
        cur = 0
        total = 0
        for right, val in enumerate({param}):
            cur += val
            while cur > limit and left <= right:
                cur -= {param}[left]
                left += 1
            total += right - left + 1
        return total

    return at_most(high) - at_most(low - 1)
"""
        def oracle(arr: list[int], lo: int, hi: int) -> int:
            ans = 0
            for i in range(len(arr)):
                s = 0
                for j in range(i, len(arr)):
                    s += arr[j]
                    if lo <= s <= hi:
                        ans += 1
            return ans

        cases = [([], 0, 5), ([0, 0, 0], 0, 0), ([2, 1, 3, 0, 2], 2, 4), ([5, 6], 1, 3)]
        for _ in range(10):
            arr = [rng.randint(0, 6) for _ in range(rng.randint(1, 25))]
            lo = rng.randint(0, 10)
            hi = rng.randint(lo - 1, lo + 12)
            cases.append((arr, lo, hi))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r}, {c[2]!r})", r) for c, r in tests[1:3]]
    elif mode == 2:
        fn = f"shortest_{dom}_reaching_target"
        sig = f"def {fn}({param}: list[int], target: int) -> int:"
        doc = (
            f"Given positive integers `{param}` and a positive `target`, return the minimum length of a "
            f"contiguous subarray whose sum is at least `target`. Return `0` if no such subarray exists. "
            f"Run in O(n) time."
        )
        code = f"""def {fn}({param}: list[int], target: int) -> int:
    n = len({param})
    left = 0
    cur = 0
    best = n + 1
    for right, val in enumerate({param}):
        cur += val
        while cur >= target:
            if right - left + 1 < best:
                best = right - left + 1
            cur -= {param}[left]
            left += 1
    return 0 if best > n else best
"""
        def oracle(arr: list[int], target: int) -> int:
            best = len(arr) + 1
            for i in range(len(arr)):
                s = 0
                for j in range(i, len(arr)):
                    s += arr[j]
                    if s >= target:
                        best = min(best, j - i + 1)
                        break
            return 0 if best > len(arr) else best

        cases = [([], 5), ([10], 5), ([1, 1, 1], 10), ([2, 3, 1, 2, 4, 3], 7)]
        for _ in range(10):
            arr = [rng.randint(1, 10) for _ in range(rng.randint(1, 25))]
            cases.append((arr, rng.randint(1, sum(arr) + 5)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[2:4]]
    else:
        fn = f"longest_{dom}_k_spikes"
        sig = f"def {fn}({param}: list[int], limit: int, max_spikes: int) -> int:"
        doc = (
            f"An element of `{param}` is a spike if it is strictly greater than `limit`. "
            f"Return the length of the longest contiguous subarray containing at most `max_spikes` spikes. "
            f"Run in O(n) time."
        )
        code = f"""def {fn}({param}: list[int], limit: int, max_spikes: int) -> int:
    if max_spikes < 0:
        return 0
    left = 0
    spikes = 0
    best = 0
    for right, val in enumerate({param}):
        if val > limit:
            spikes += 1
        while spikes > max_spikes:
            if {param}[left] > limit:
                spikes -= 1
            left += 1
        best = max(best, right - left + 1)
    return best
"""
        def oracle(arr: list[int], limit: int, k: int) -> int:
            if k < 0:
                return 0
            best = 0
            for i in range(len(arr)):
                sp = 0
                for j in range(i, len(arr)):
                    if arr[j] > limit:
                        sp += 1
                    if sp <= k:
                        best = max(best, j - i + 1)
                    else:
                        break
            return best

        cases = [([], 5, 1), ([9, 9, 9], 5, 0), ([1, 8, 2, 9, 3, 4], 5, 1)]
        for _ in range(10):
            arr = [rng.randint(-5, 15) for _ in range(rng.randint(1, 25))]
            cases.append((arr, rng.randint(0, 10), rng.randint(0, 4)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r}, {c[2]!r})", r) for c, r in tests[1:3]]

    return {
        "family_id": "func_sliding_at_most_k_budget",
        "subtopic": "sliding_window",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 4. Fixed-size sliding window frequency / anagram matching (TRAIN)
# ---------------------------------------------------------------------------

def fam_sliding_freq_anagram_window(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    mode = idx % 3
    if mode == 0:
        fn = f"find_{dom}_anagram_starts"
        sig = f"def {fn}(stream: str, pattern: str) -> list[int]:"
        doc = (
            f"Return all 0-based start indices in `stream` where a substring of length `len(pattern)` "
            f"is an anagram of `pattern`. Return `[]` if `pattern` is empty or longer than `stream`. "
            f"Use an O(len(stream)) sliding frequency window."
        )
        code = f"""from collections import Counter


def {fn}(stream: str, pattern: str) -> list[int]:
    m = len(pattern)
    n = len(stream)
    if m == 0 or m > n:
        return []
    need = Counter(pattern)
    window = Counter(stream[:m])
    res: list[int] = []
    if window == need:
        res.append(0)
    for i in range(m, n):
        add_ch = stream[i]
        rem_ch = stream[i - m]
        window[add_ch] += 1
        window[rem_ch] -= 1
        if window[rem_ch] == 0:
            del window[rem_ch]
        if window == need:
            res.append(i - m + 1)
    return res
"""
        def oracle(s: str, p: str) -> list[int]:
            if not p or len(p) > len(s):
                return []
            sp = sorted(p)
            return [i for i in range(len(s) - len(p) + 1) if sorted(s[i : i + len(p)]) == sp]

        cases = [("", "a"), ("abc", ""), ("ab", "abc"), ("cbaebabacd", "abc"), ("aaaa", "aa")]
        alpha = "abcd"
        for _ in range(10):
            n = rng.randint(1, 25)
            m = rng.randint(1, min(6, n))
            s = "".join(rng.choice(alpha) for _ in range(n))
            p = "".join(rng.choice(alpha) for _ in range(m))
            cases.append((s, p))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[3:5]]
    elif mode == 1:
        fn = f"count_{dom}_unique_k_windows"
        sig = f"def {fn}(tokens: list[int], k: int) -> int:"
        doc = (
            f"Return the number of contiguous windows of exact length `k` in `tokens` whose elements "
            f"are all pairwise distinct. Return `0` if `k <= 0` or `k > len(tokens)`. Run in O(n) time."
        )
        code = f"""def {fn}(tokens: list[int], k: int) -> int:
    n = len(tokens)
    if k <= 0 or k > n:
        return 0
    freq: dict[int, int] = {{}}
    for val in tokens[:k]:
        freq[val] = freq.get(val, 0) + 1
    count = 1 if len(freq) == k else 0
    for i in range(k, n):
        add_v = tokens[i]
        rem_v = tokens[i - k]
        freq[add_v] = freq.get(add_v, 0) + 1
        freq[rem_v] -= 1
        if freq[rem_v] == 0:
            del freq[rem_v]
        if len(freq) == k:
            count += 1
    return count
"""
        def oracle(arr: list[int], k: int) -> int:
            if k <= 0 or k > len(arr):
                return 0
            return sum(1 for i in range(len(arr) - k + 1) if len(set(arr[i : i + k])) == k)

        cases = [([], 2), ([1, 2], 0), ([1, 2], 3), ([1, 2, 1, 3, 4, 2], 3), ([5, 5, 5], 1)]
        for _ in range(10):
            arr = [rng.randint(0, 6) for _ in range(rng.randint(1, 25))]
            cases.append((arr, rng.randint(1, 6)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[3:5]]
    else:
        fn = f"max_{dom}_distinct_window_sum"
        sig = f"def {fn}(values: list[int], k: int) -> int:"
        doc = (
            f"Find the maximum sum of any contiguous subarray of length `k` in `values` where all `k` "
            f"elements in the subarray are distinct. Return `0` if no such subarray exists (or `k <= 0`). "
            f"All values are non-negative. Run in O(n) time."
        )
        code = f"""def {fn}(values: list[int], k: int) -> int:
    n = len(values)
    if k <= 0 or k > n:
        return 0
    freq: dict[int, int] = {{}}
    cur_sum = 0
    best = 0
    for i, val in enumerate(values):
        cur_sum += val
        freq[val] = freq.get(val, 0) + 1
        if i >= k:
            rem = values[i - k]
            cur_sum -= rem
            freq[rem] -= 1
            if freq[rem] == 0:
                del freq[rem]
        if i >= k - 1 and len(freq) == k and cur_sum > best:
            best = cur_sum
    return best
"""
        def oracle(arr: list[int], k: int) -> int:
            if k <= 0 or k > len(arr):
                return 0
            best = 0
            for i in range(len(arr) - k + 1):
                win = arr[i : i + k]
                if len(set(win)) == k:
                    best = max(best, sum(win))
            return best

        cases = [([], 2), ([4, 4, 4], 2), ([1, 5, 4, 2, 9, 9, 9], 3), ([7], 1)]
        for _ in range(10):
            arr = [rng.randint(0, 12) for _ in range(rng.randint(1, 25))]
            cases.append((arr, rng.randint(1, 5)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[1:3]]

    return {
        "family_id": "func_sliding_freq_anagram_window",
        "subtopic": "sliding_window",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 5. Two pointers: pairs / triplets / closest (TRAIN)
# ---------------------------------------------------------------------------

def fam_two_ptr_sorted_pair_triplet(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, param = _pick_domain(idx)
    mode = idx % 4
    if mode == 0:
        fn = f"count_{dom}_pairs_within_sum"
        sig = f"def {fn}({param}: list[int], max_sum: int) -> int:"
        doc = (
            f"Return the number of index pairs `(i, j)` with `0 <= i < j < len({param})` such that "
            f"`{param}[i] + {param}[j] <= max_sum`. Do not mutate `{param}`. Solve in O(n log n) time."
        )
        code = f"""def {fn}({param}: list[int], max_sum: int) -> int:
    arr = sorted({param})
    left = 0
    right = len(arr) - 1
    total = 0
    while left < right:
        if arr[left] + arr[right] <= max_sum:
            total += right - left
            left += 1
        else:
            right -= 1
    return total
"""
        def oracle(arr: list[int], ms: int) -> int:
            return sum(1 for i in range(len(arr)) for j in range(i + 1, len(arr)) if arr[i] + arr[j] <= ms)

        cases = [([], 5), ([3], 10), ([2, 2, 2], 4), ([-5, 1, 3, 2, 0], 3)]
        for _ in range(10):
            arr = [rng.randint(-12, 12) for _ in range(rng.randint(0, 25))]
            cases.append((arr, rng.randint(-15, 15)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[2:4]]
    elif mode == 1:
        fn = f"count_{dom}_triplets_under_limit"
        sig = f"def {fn}({param}: list[int], limit: int) -> int:"
        doc = (
            f"Return the number of index triples `(i, j, k)` with `0 <= i < j < k < len({param})` "
            f"satisfying `{param}[i] + {param}[j] + {param}[k] < limit`. Solve in O(n^2) time."
        )
        code = f"""def {fn}({param}: list[int], limit: int) -> int:
    arr = sorted({param})
    n = len(arr)
    total = 0
    for i in range(n - 2):
        left = i + 1
        right = n - 1
        while left < right:
            if arr[i] + arr[left] + arr[right] < limit:
                total += right - left
                left += 1
            else:
                right -= 1
    return total
"""
        def oracle(arr: list[int], lim: int) -> int:
            n = len(arr)
            ans = 0
            for i in range(n):
                for j in range(i + 1, n):
                    for k in range(j + 1, n):
                        if arr[i] + arr[j] + arr[k] < lim:
                            ans += 1
            return ans

        cases = [([], 5), ([1, 2], 10), ([-2, 0, 1, 3], 2), ([1, 1, 1, 1], 4)]
        for _ in range(10):
            arr = [rng.randint(-8, 8) for _ in range(rng.randint(0, 14))]
            cases.append((arr, rng.randint(-10, 15)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[2:4]]
    elif mode == 2:
        fn = f"closest_{dom}_pair_sum"
        sig = f"def {fn}({param}: list[int], target: int) -> int | None:"
        doc = (
            f"Return the sum of two elements at distinct indices in `{param}` that is closest to `target`. "
            f"If there is a tie in absolute distance to `target`, return the smaller sum. "
            f"Return `None` if `len({param}) < 2`. Run in O(n log n) time."
        )
        code = f"""def {fn}({param}: list[int], target: int) -> int | None:
    if len({param}) < 2:
        return None
    arr = sorted({param})
    left = 0
    right = len(arr) - 1
    best_sum = arr[left] + arr[right]
    best_diff = abs(best_sum - target)
    while left < right:
        s = arr[left] + arr[right]
        d = abs(s - target)
        if d < best_diff or (d == best_diff and s < best_sum):
            best_diff = d
            best_sum = s
        if s < target:
            left += 1
        elif s > target:
            right -= 1
        else:
            return target
    return best_sum
"""
        def oracle(arr: list[int], target: int) -> int | None:
            if len(arr) < 2:
                return None
            best: int | None = None
            for i in range(len(arr)):
                for j in range(i + 1, len(arr)):
                    s = arr[i] + arr[j]
                    if best is None or (abs(s - target), s) < (abs(best - target), best):
                        best = s
            return best

        cases = [([], 0), ([5], 5), ([1, 4, 6, 9], 10), ([-4, -1, 2, 5], 0)]
        for _ in range(10):
            arr = [rng.randint(-15, 15) for _ in range(rng.randint(2, 20))]
            cases.append((arr, rng.randint(-20, 20)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[2:4]]
    else:
        fn = f"count_{dom}_pairs_abs_diff"
        sig = f"def {fn}({param}: list[int], max_diff: int) -> int:"
        doc = (
            f"Return the number of index pairs `(i, j)` with `0 <= i < j < len({param})` such that "
            f"`abs({param}[i] - {param}[j]) <= max_diff`. Return `0` if `max_diff < 0`. Solve in O(n log n) time."
        )
        code = f"""def {fn}({param}: list[int], max_diff: int) -> int:
    if max_diff < 0 or len({param}) < 2:
        return 0
    arr = sorted({param})
    left = 0
    total = 0
    for right, val in enumerate(arr):
        while val - arr[left] > max_diff:
            left += 1
        total += right - left
    return total
"""
        def oracle(arr: list[int], md: int) -> int:
            return sum(1 for i in range(len(arr)) for j in range(i + 1, len(arr)) if abs(arr[i] - arr[j]) <= md)

        cases = [([], 3), ([5], 3), ([1, 3, 1, 5], -1), ([1, 3, 1, 5], 2)]
        for _ in range(10):
            arr = [rng.randint(-15, 15) for _ in range(rng.randint(0, 25))]
            cases.append((arr, rng.randint(-1, 10)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[2:4]]

    return {
        "family_id": "func_two_ptr_sorted_pair_triplet",
        "subtopic": "two_pointers",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 6. Two pointers: containers / trapping / greedy two-end pairing (TRAIN)
# ---------------------------------------------------------------------------

def fam_two_ptr_container_trap(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, param = _pick_domain(idx)
    mode = idx % 3
    if mode == 0:
        fn = f"min_{dom}_pair_pods"
        sig = f"def {fn}({param}: list[int], capacity: int) -> int:"
        doc = (
            f"Each item in `{param}` has weight in `[1, capacity]`. Each pod holds at most 2 items "
            f"whose combined weight does not exceed `capacity`. Return the minimum number of pods needed "
            f"to carry all items. Run in O(n log n) time."
        )
        code = f"""def {fn}({param}: list[int], capacity: int) -> int:
    arr = sorted({param})
    left = 0
    right = len(arr) - 1
    pods = 0
    while left <= right:
        if left < right and arr[left] + arr[right] <= capacity:
            left += 1
        right -= 1
        pods += 1
    return pods
"""
        def oracle(arr: list[int], cap: int) -> int:
            rem = sorted(arr)
            pods = 0
            while rem:
                heavy = rem.pop()
                # pair with heaviest possible partner <= cap - heavy
                partner = -1
                for i in range(len(rem) - 1, -1, -1):
                    if rem[i] + heavy <= cap:
                        partner = i
                        break
                if partner != -1:
                    rem.pop(partner)
                pods += 1
            return pods

        cases = [([], 10), ([5], 5), ([3, 2, 2, 1], 3), ([3, 5, 3, 4], 5)]
        for _ in range(10):
            cap = rng.randint(5, 25)
            arr = [rng.randint(1, cap) for _ in range(rng.randint(1, 20))]
            cases.append((arr, cap))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[2:4]]
    elif mode == 1:
        fn = f"max_{dom}_reservoir_span"
        sig = f"def {fn}(heights: list[int]) -> int:"
        doc = (
            f"Given non-negative integer barrier `heights`, choose two indices `i < j` to maximize "
            f"`(j - i) * min(heights[i], heights[j])`. Return `0` if fewer than 2 barriers exist. "
            f"Solve in O(n) time."
        )
        code = f"""def {fn}(heights: list[int]) -> int:
    left = 0
    right = len(heights) - 1
    best = 0
    while left < right:
        h = heights[left] if heights[left] < heights[right] else heights[right]
        area = (right - left) * h
        if area > best:
            best = area
        if heights[left] < heights[right]:
            left += 1
        else:
            right -= 1
    return best
"""
        def oracle(h: list[int]) -> int:
            best = 0
            for i in range(len(h)):
                for j in range(i + 1, len(h)):
                    best = max(best, (j - i) * min(h[i], h[j]))
            return best

        cases = [([],), ([5],), ([0, 0, 0],), ([1, 8, 6, 2, 5, 4, 8, 3, 7],)]
        for _ in range(10):
            cases.append(([rng.randint(0, 20) for _ in range(rng.randint(2, 25))],))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[2:4]]
    else:
        fn = f"trapped_{dom}_basin_volume"
        sig = f"def {fn}(elevations: list[int]) -> int:"
        doc = (
            f"Given non-negative integer bar `elevations` of unit width, compute the total volume of fluid "
            f"trapped in pockets between bars after rainfall. Return `0` for fewer than 3 bars. "
            f"Solve in O(n) time and O(1) extra space."
        )
        code = f"""def {fn}(elevations: list[int]) -> int:
    if len(elevations) < 3:
        return 0
    left = 0
    right = len(elevations) - 1
    left_max = 0
    right_max = 0
    total = 0
    while left <= right:
        if elevations[left] <= elevations[right]:
            if elevations[left] >= left_max:
                left_max = elevations[left]
            else:
                total += left_max - elevations[left]
            left += 1
        else:
            if elevations[right] >= right_max:
                right_max = elevations[right]
            else:
                total += right_max - elevations[right]
            right -= 1
    return total
"""
        def oracle(h: list[int]) -> int:
            total = 0
            for i in range(len(h)):
                lm = max(h[: i + 1])
                rm = max(h[i:])
                total += max(0, min(lm, rm) - h[i])
            return total

        cases = [([],), ([4, 2],), ([3, 3, 3],), ([0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1],)]
        for _ in range(10):
            cases.append(([rng.randint(0, 12) for _ in range(rng.randint(0, 25))],))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[2:4]]

    return {
        "family_id": "func_two_ptr_container_trap",
        "subtopic": "two_pointers",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 7. Binary search on answer: contiguous partition capacity (TRAIN)
# ---------------------------------------------------------------------------

def fam_bsearch_partition_capacity(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, param = _pick_domain(idx)
    mode = idx % 2
    if mode == 0:
        fn = f"min_{dom}_shard_capacity"
        sig = f"def {fn}({param}: list[int], shards: int) -> int:"
        doc = (
            f"Partition `{param}` (all positive integers) in order into at most `shards` contiguous "
            f"non-empty groups (assuming `1 <= shards`). Return the minimum possible value of the "
            f"largest group sum. Return `0` if `{param}` is empty. Solve with binary search on the answer."
        )
        code = f"""def {fn}({param}: list[int], shards: int) -> int:
    if not {param}:
        return 0
    lo = max({param})
    hi = sum({param})
    while lo < hi:
        mid = (lo + hi) // 2
        used = 1
        cur = 0
        for val in {param}:
            if cur + val > mid:
                used += 1
                cur = val
            else:
                cur += val
        if used <= shards:
            hi = mid
        else:
            lo = mid + 1
    return lo
"""
        def oracle(arr: list[int], k: int) -> int:
            if not arr:
                return 0
            n = len(arr)
            k = min(k, n)
            pref = [0]
            for x in arr:
                pref.append(pref[-1] + x)

            @lru_cache(maxsize=None)
            def dp(i: int, rem: int) -> int:
                if rem == 1:
                    return pref[n] - pref[i]
                best = 10**18
                for j in range(i + 1, n - rem + 2):
                    best = min(best, max(pref[j] - pref[i], dp(j, rem - 1)))
                return best

            return dp(0, k)

        cases = [([], 3), ([9], 1), ([7, 2, 5, 10, 8], 2), ([1, 2, 3, 4, 5], 5)]
        for _ in range(10):
            n = rng.randint(1, 14)
            arr = [rng.randint(1, 20) for _ in range(n)]
            cases.append((arr, rng.randint(1, n + 2)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[2:4]]
    else:
        fn = f"max_{dom}_min_chunk_sum"
        sig = f"def {fn}({param}: list[int], chunks: int) -> int:"
        doc = (
            f"Split `{param}` (positive integers) into exactly `chunks` contiguous non-empty subarrays "
            f"(guaranteed `1 <= chunks <= len({param})`). Maximize the minimum sum among the `chunks` "
            f"subarrays and return that maximum achievable minimum sum. Use binary search on the answer."
        )
        code = f"""def {fn}({param}: list[int], chunks: int) -> int:
    lo = min({param})
    hi = sum({param}) // chunks
    while lo < hi:
        mid = (lo + hi + 1) // 2
        count = 0
        cur = 0
        for val in {param}:
            cur += val
            if cur >= mid:
                count += 1
                cur = 0
        if count >= chunks:
            lo = mid
        else:
            hi = mid - 1
    return lo
"""
        def oracle(arr: list[int], k: int) -> int:
            n = len(arr)
            pref = [0]
            for x in arr:
                pref.append(pref[-1] + x)

            @lru_cache(maxsize=None)
            def dp(i: int, rem: int) -> int:
                if rem == 1:
                    return pref[n] - pref[i]
                best = 0
                for j in range(i + 1, n - rem + 2):
                    best = max(best, min(pref[j] - pref[i], dp(j, rem - 1)))
                return best

            return dp(0, k)

        cases = [([8], 1), ([1, 2, 3, 4, 5, 6], 3), ([5, 5, 5, 5], 2)]
        for _ in range(10):
            n = rng.randint(2, 13)
            arr = [rng.randint(1, 15) for _ in range(n)]
            cases.append((arr, rng.randint(1, n)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[1:3]]

    return {
        "family_id": "func_bsearch_partition_capacity",
        "subtopic": "binary_search_answer",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 8. Binary search on answer: rate / spacing / cutting (TRAIN)
# ---------------------------------------------------------------------------

def fam_bsearch_rate_or_distance(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, param = _pick_domain(idx)
    mode = idx % 3
    if mode == 0:
        fn = f"max_{dom}_beacon_spacing"
        sig = f"def {fn}(positions: list[int], beacons: int) -> int:"
        doc = (
            f"Choose `beacons` distinct indices from `positions` (unsorted integer coordinates, "
            f"`2 <= beacons <= len(positions)`) to maximize the minimum distance between any two chosen "
            f"beacons. Return that maximum minimum distance. Solve in O(n log(max_coord)) time."
        )
        code = f"""def {fn}(positions: list[int], beacons: int) -> int:
    pts = sorted(positions)
    lo = 0
    hi = pts[-1] - pts[0]
    while lo < hi:
        mid = (lo + hi + 1) // 2
        placed = 1
        last = pts[0]
        for x in pts[1:]:
            if x - last >= mid:
                placed += 1
                last = x
                if placed == beacons:
                    break
        if placed >= beacons:
            lo = mid
        else:
            hi = mid - 1
    return lo
"""
        def oracle(pts: list[int], k: int) -> int:
            s = sorted(pts)
            ans = 0
            for d in range(s[-1] - s[0], -1, -1):
                cnt = 1
                last = s[0]
                for x in s[1:]:
                    if x - last >= d:
                        cnt += 1
                        last = x
                if cnt >= k:
                    ans = d
                    break
            return ans

        cases = [([1, 2, 8, 4, 9], 3), ([5, 5, 5], 2), ([10, 1], 2)]
        for _ in range(10):
            n = rng.randint(2, 16)
            pts = [rng.randint(0, 40) for _ in range(n)]
            cases.append((pts, rng.randint(2, n)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[:2]]
    elif mode == 1:
        fn = f"min_{dom}_throughput_rate"
        sig = f"def {fn}({param}: list[int], deadline_hours: int) -> int:"
        doc = (
            f"Each batch size in `{param}` (positive integers) takes `ceil(batch / rate)` integer hours "
            f"to process sequentially at integer rate `rate >= 1`. Given `deadline_hours >= len({param})`, "
            f"return the minimum integer `rate` that finishes all batches within `deadline_hours`. "
            f"Return `0` if `{param}` is empty. Use exact integer arithmetic."
        )
        code = f"""def {fn}({param}: list[int], deadline_hours: int) -> int:
    if not {param}:
        return 0
    lo = 1
    hi = max({param})
    while lo < hi:
        mid = (lo + hi) // 2
        hours = sum((v + mid - 1) // mid for v in {param})
        if hours <= deadline_hours:
            hi = mid
        else:
            lo = mid + 1
    return lo
"""
        def oracle(arr: list[int], h: int) -> int:
            if not arr:
                return 0
            for r in range(1, max(arr) + 1):
                if sum(math.ceil(v / r) for v in arr) <= h:
                    return r
            return max(arr)

        cases = [([], 5), ([3, 6, 7, 11], 8), ([30, 11, 23, 4, 20], 5), ([1, 1, 1], 3)]
        for _ in range(10):
            n = rng.randint(1, 15)
            arr = [rng.randint(1, 35) for _ in range(n)]
            cases.append((arr, rng.randint(n, n * 4)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[1:3]]
    else:
        fn = f"max_{dom}_segment_length"
        sig = f"def {fn}(lengths: list[int], required_pieces: int) -> int:"
        doc = (
            f"Cut integer-length rods in `lengths` into equal integer-length pieces of length `L >= 1` "
            f"such that at least `required_pieces` pieces are produced (fragments cannot be joined). "
            f"Return the maximum possible integer `L`, or `0` if impossible."
        )
        code = f"""def {fn}(lengths: list[int], required_pieces: int) -> int:
    if required_pieces <= 0 or not lengths:
        return 0
    lo = 0
    hi = max(lengths)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sum(x // mid for x in lengths) >= required_pieces:
            lo = mid
        else:
            hi = mid - 1
    return lo
"""
        def oracle(arr: list[int], req: int) -> int:
            if req <= 0 or not arr:
                return 0
            for L in range(max(arr), 0, -1):
                if sum(x // L for x in arr) >= req:
                    return L
            return 0

        cases = [([], 3), ([9, 7, 5], 3), ([9, 7, 5], 25), ([1, 1], 3)]
        for _ in range(10):
            arr = [rng.randint(0, 40) for _ in range(rng.randint(1, 15))]
            cases.append((arr, rng.randint(1, 30)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[1:3]]

    return {
        "family_id": "func_bsearch_rate_or_distance",
        "subtopic": "binary_search_answer",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 9. BFS on grids & 0-1 BFS (TRAIN)
# ---------------------------------------------------------------------------

def fam_bfs_grid_shortest_path(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    mode = idx % 3
    if mode == 0:
        fn = f"shortest_{dom}_grid_route"
        sig = f"def {fn}(grid: list[str]) -> int:"
        doc = (
            f"Given a rectangular grid of characters where `'.'` is open and `'#'` is blocked, "
            f"return the minimum number of 4-directional steps from `(0, 0)` to `(rows - 1, cols - 1)`. "
            f"Return `-1` if the grid is empty, start/end is blocked, or no path exists."
        )
        code = f"""from collections import deque


def {fn}(grid: list[str]) -> int:
    if not grid or not grid[0]:
        return -1
    rows, cols = len(grid), len(grid[0])
    if grid[0][0] == "#" or grid[rows - 1][cols - 1] == "#":
        return -1
    if rows == 1 and cols == 1:
        return 0
    q: deque[tuple[int, int, int]] = deque([(0, 0, 0)])
    visited = {{(0, 0)}}
    while q:
        r, c, d = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != "#" and (nr, nc) not in visited:
                if nr == rows - 1 and nc == cols - 1:
                    return d + 1
                visited.add((nr, nc))
                q.append((nr, nc, d + 1))
    return -1
"""
        def oracle(g: list[str]) -> int:
            if not g or not g[0] or g[0][0] == "#" or g[-1][-1] == "#":
                return -1
            R, C = len(g), len(g[0])
            dist = [[10**9] * C for _ in range(R)]
            dist[0][0] = 0
            for _ in range(R * C):
                changed = False
                for r in range(R):
                    for c in range(C):
                        if dist[r][c] == 10**9:
                            continue
                        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < R and 0 <= nc < C and g[nr][nc] != "#":
                                if dist[r][c] + 1 < dist[nr][nc]:
                                    dist[nr][nc] = dist[r][c] + 1
                                    changed = True
                if not changed:
                    break
            return -1 if dist[-1][-1] == 10**9 else dist[-1][-1]

        cases = [([],), (["."],), (["#"],), ([".#.", "..#", "#.."],), (["...", ".#.", "..."],)]
        for _ in range(8):
            R, C = rng.randint(2, 6), rng.randint(2, 6)
            g = ["".join("#" if rng.random() < 0.28 else "." for _ in range(C)) for _ in range(R)]
            cases.append((g,))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[3:5]]
    elif mode == 1:
        fn = f"{dom}_shortest_with_wall_breach"
        sig = f"def {fn}(grid: list[str], max_breaches: int) -> int:"
        doc = (
            f"Given a rectangular grid of `'.'` (open) and `'#'` (wall), return the minimum number of "
            f"4-directional steps from `(0, 0)` to `(rows - 1, cols - 1)` while passing through at most "
            f"`max_breaches` wall cells (including start/end if they are `'#'`). Return `-1` if impossible."
        )
        code = f"""from collections import deque


def {fn}(grid: list[str], max_breaches: int) -> int:
    if not grid or not grid[0] or max_breaches < 0:
        return -1
    rows, cols = len(grid), len(grid[0])
    start_b = 1 if grid[0][0] == "#" else 0
    if start_b > max_breaches:
        return -1
    if rows == 1 and cols == 1:
        return 0
    q: deque[tuple[int, int, int, int]] = deque([(0, 0, start_b, 0)])
    best_b = [[max_breaches + 1] * cols for _ in range(rows)]
    best_b[0][0] = start_b
    while q:
        r, c, b, d = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                nb = b + (1 if grid[nr][nc] == "#" else 0)
                if nb <= max_breaches and nb < best_b[nr][nc]:
                    if nr == rows - 1 and nc == cols - 1:
                        return d + 1
                    best_b[nr][nc] = nb
                    q.append((nr, nc, nb, d + 1))
    return -1
"""
        def oracle(g: list[str], k: int) -> int:
            if not g or not g[0] or k < 0:
                return -1
            R, C = len(g), len(g[0])
            sb = 1 if g[0][0] == "#" else 0
            if sb > k:
                return -1
            pq = [(0, 0, 0, sb)]
            seen: dict[tuple[int, int, int], int] = {(0, 0, sb): 0}
            while pq:
                d, r, c, b = heapq.heappop(pq)
                if d != seen[(r, c, b)]:
                    continue
                if r == R - 1 and c == C - 1:
                    return d
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < R and 0 <= nc < C:
                        nb = b + (1 if g[nr][nc] == "#" else 0)
                        if nb <= k and d + 1 < seen.get((nr, nc, nb), 10**9):
                            seen[(nr, nc, nb)] = d + 1
                            heapq.heappush(pq, (d + 1, nr, nc, nb))
            return -1

        cases = [([], 1), (["."], 0), (["#"], 0), (["#"], 1), ([".#.", ".#.", ".#."], 1), ([".#.", ".#.", ".#."], 0)]
        for _ in range(8):
            R, C = rng.randint(2, 5), rng.randint(2, 5)
            g = ["".join("#" if rng.random() < 0.4 else "." for _ in range(C)) for _ in range(R)]
            cases.append((g, rng.randint(0, 3)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[4:6]]
    else:
        fn = f"{dom}_min_toll_01_path"
        sig = f"def {fn}(grid: list[list[int]]) -> int:"
        doc = (
            f"Each cell in `grid` has an entry cost of `0` or `1`. Starting at `(0, 0)` (paying `grid[0][0]`), "
            f"move 4-directionally to `(rows - 1, cols - 1)` minimizing total cell cost. "
            f"Return `-1` if `grid` is empty. Solve using 0-1 BFS with a deque."
        )
        code = f"""from collections import deque


def {fn}(grid: list[list[int]]) -> int:
    if not grid or not grid[0]:
        return -1
    rows, cols = len(grid), len(grid[0])
    inf = 10**18
    dist = [[inf] * cols for _ in range(rows)]
    dist[0][0] = grid[0][0]
    dq: deque[tuple[int, int]] = deque([(0, 0)])
    while dq:
        r, c = dq.popleft()
        cur = dist[r][c]
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                w = grid[nr][nc]
                if cur + w < dist[nr][nc]:
                    dist[nr][nc] = cur + w
                    if w == 0:
                        dq.appendleft((nr, nc))
                    else:
                        dq.append((nr, nc))
    return dist[rows - 1][cols - 1]
"""
        def oracle(g: list[list[int]]) -> int:
            if not g or not g[0]:
                return -1
            R, C = len(g), len(g[0])
            pq = [(g[0][0], 0, 0)]
            dist = [[10**9] * C for _ in range(R)]
            dist[0][0] = g[0][0]
            while pq:
                d, r, c = heapq.heappop(pq)
                if d != dist[r][c]:
                    continue
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < R and 0 <= nc < C and d + g[nr][nc] < dist[nr][nc]:
                        dist[nr][nc] = d + g[nr][nc]
                        heapq.heappush(pq, (dist[nr][nc], nr, nc))
            return dist[-1][-1]

        cases = [([],), ([[1]],), ([[0, 1, 0], [0, 1, 0], [0, 0, 0]],)]
        for _ in range(9):
            R, C = rng.randint(2, 6), rng.randint(2, 6)
            g = [[rng.randint(0, 1) for _ in range(C)] for _ in range(R)]
            cases.append((g,))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[1:3]]

    return {
        "family_id": "func_bfs_grid_shortest_path",
        "subtopic": "bfs_grid",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 10. Topological sort & DAG scheduling (TRAIN)
# ---------------------------------------------------------------------------

def fam_topo_dag_schedule(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    mode = idx % 3
    if mode == 0:
        fn = f"{dom}_lex_build_order"
        sig = f"def {fn}(n: int, deps: list[tuple[int, int]]) -> list[int] | None:"
        doc = (
            f"There are `n` tasks labeled `0 .. n - 1`. Each dependency `(u, v)` means task `u` must "
            f"finish before task `v`. Duplicate edges may appear. Return the lexicographically smallest "
            f"valid topological ordering of all `n` tasks, or `None` if a cycle makes scheduling impossible."
        )
        code = f"""import heapq


def {fn}(n: int, deps: list[tuple[int, int]]) -> list[int] | None:
    adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v in set(deps):
        adj[u].append(v)
        indeg[v] += 1
    heap = [i for i in range(n) if indeg[i] == 0]
    heapq.heapify(heap)
    order: list[int] = []
    while heap:
        u = heapq.heappop(heap)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, v)
    return order if len(order) == n else None
"""
        def oracle(n: int, deps: list[tuple[int, int]]) -> list[int] | None:
            edges = set(deps)
            rem = set(range(n))
            order: list[int] = []
            while rem:
                ready = sorted(u for u in rem if all(a not in rem for a, b in edges if b == u))
                if not ready:
                    return None
                pick = ready[0]
                order.append(pick)
                rem.remove(pick)
            return order

        cases = [(0, []), (1, []), (3, [(0, 1), (1, 2), (2, 0)]), (4, [(2, 0), (3, 1), (2, 0)])]
        for _ in range(9):
            n = rng.randint(2, 9)
            perm = list(range(n))
            rng.shuffle(perm)
            edges = []
            for i in range(n):
                for j in range(i + 1, n):
                    if rng.random() < 0.35:
                        edges.append((perm[i], perm[j]))
            if rng.random() < 0.25 and n >= 2:
                edges.append((perm[-1], perm[0]))
            cases.append((n, edges))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[2:4]]
    elif mode == 1:
        fn = f"{dom}_critical_path_time"
        sig = f"def {fn}(durations: list[int], deps: list[tuple[int, int]]) -> int:"
        doc = (
            f"Task `i` (`0 <= i < len(durations)`) takes `durations[i]` units of time. Dependency `(u, v)` "
            f"requires `u` to finish before `v` begins; independent tasks run in parallel with unlimited "
            f"workers. Return the minimum total time to finish all tasks, `0` if empty, or `-1` on a cycle."
        )
        code = f"""from collections import deque


def {fn}(durations: list[int], deps: list[tuple[int, int]]) -> int:
    n = len(durations)
    if n == 0:
        return 0
    adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v in set(deps):
        adj[u].append(v)
        indeg[v] += 1
    finish = list(durations)
    q: deque[int] = deque(i for i in range(n) if indeg[i] == 0)
    done = 0
    while q:
        u = q.popleft()
        done += 1
        for v in adj[u]:
            if finish[u] + durations[v] > finish[v]:
                finish[v] = finish[u] + durations[v]
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return max(finish) if done == n else -1
"""
        def oracle(durs: list[int], deps: list[tuple[int, int]]) -> int:
            n = len(durs)
            if n == 0:
                return 0
            edges = set(deps)
            fin = list(durs)
            for _ in range(n):
                changed = False
                for u, v in edges:
                    if fin[u] + durs[v] > fin[v]:
                        fin[v] = fin[u] + durs[v]
                        changed = True
                if not changed:
                    return max(fin)
            # Check if still changing => cycle
            for u, v in edges:
                if fin[u] + durs[v] > fin[v]:
                    return -1
            # Also verify cycle with zero-duration edges
            adj: dict[int, list[int]] = {i: [] for i in range(n)}
            for u, v in edges:
                adj[u].append(v)
            state = [0] * n
            def has_cycle(u: int) -> bool:
                state[u] = 1
                for v in adj[u]:
                    if state[v] == 1 or (state[v] == 0 and has_cycle(v)):
                        return True
                state[u] = 2
                return False
            if any(state[i] == 0 and has_cycle(i) for i in range(n)):
                return -1
            return max(fin)

        cases = [([], []), ([5], []), ([2, 3, 4], [(0, 1), (1, 2), (2, 0)]), ([3, 2, 5, 1], [(0, 2), (1, 2), (2, 3)])]
        for _ in range(9):
            n = rng.randint(2, 9)
            durs = [rng.randint(1, 10) for _ in range(n)]
            perm = list(range(n))
            rng.shuffle(perm)
            edges = [(perm[i], perm[j]) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.35]
            if rng.random() < 0.25:
                edges.append((perm[-1], perm[0]))
            cases.append((durs, edges))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[2:4]]
    else:
        fn = f"{dom}_min_parallel_waves"
        sig = f"def {fn}(n: int, deps: list[tuple[int, int]]) -> int:"
        doc = (
            f"Given `n` tasks `0 .. n - 1` and directed prerequisites `(u, v)` (meaning `u` must run in an "
            f"earlier wave than `v`), return the minimum number of waves needed to complete all tasks. "
            f"Return `0` if `n == 0`, or `-1` if there is a cyclic dependency."
        )
        code = f"""from collections import deque


def {fn}(n: int, deps: list[tuple[int, int]]) -> int:
    if n == 0:
        return 0
    adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v in set(deps):
        adj[u].append(v)
        indeg[v] += 1
    q: deque[int] = deque(i for i in range(n) if indeg[i] == 0)
    waves = 0
    done = 0
    while q:
        waves += 1
        for _ in range(len(q)):
            u = q.popleft()
            done += 1
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
    return waves if done == n else -1
"""
        def oracle(n: int, deps: list[tuple[int, int]]) -> int:
            if n == 0:
                return 0
            edges = set(deps)
            rem = set(range(n))
            waves = 0
            while rem:
                batch = {u for u in rem if all(a not in rem for a, b in edges if b == u)}
                if not batch:
                    return -1
                rem -= batch
                waves += 1
            return waves

        cases = [(0, []), (3, []), (3, [(0, 1), (1, 0)]), (4, [(0, 1), (0, 2), (1, 3), (2, 3)])]
        for _ in range(9):
            n = rng.randint(2, 9)
            perm = list(range(n))
            rng.shuffle(perm)
            edges = [(perm[i], perm[j]) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.35]
            if rng.random() < 0.25:
                edges.append((perm[-1], perm[0]))
            cases.append((n, edges))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[2:4]]

    return {
        "family_id": "func_topo_dag_schedule",
        "subtopic": "topological_sort",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 11. DFS / Graph connected components & bipartite metrics (TRAIN)
# ---------------------------------------------------------------------------

def fam_dfs_connected_components_metric(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    mode = idx % 3
    if mode == 0:
        fn = f"max_{dom}_cluster_weight"
        sig = f"def {fn}(weights: list[int], edges: list[tuple[int, int]]) -> int:"
        doc = (
            f"Given an undirected graph on `len(weights)` nodes (`0 .. n-1`) where node `i` has integer "
            f"weight `weights[i]` (possibly negative), return the maximum total weight of any connected "
            f"component. Return `0` if `weights` is empty."
        )
        code = f"""def {fn}(weights: list[int], edges: list[tuple[int, int]]) -> int:
    n = len(weights)
    if n == 0:
        return 0
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    visited = [False] * n
    best = -(10**18)
    for start in range(n):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        total = 0
        while stack:
            u = stack.pop()
            total += weights[u]
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        if total > best:
            best = total
    return best
"""
        def oracle(w: list[int], edges: list[tuple[int, int]]) -> int:
            n = len(w)
            if n == 0:
                return 0
            reach = [[i == j for j in range(n)] for i in range(n)]
            for u, v in edges:
                reach[u][v] = reach[v][u] = True
            for k in range(n):
                for i in range(n):
                    if reach[i][k]:
                        for j in range(n):
                            if reach[k][j]:
                                reach[i][j] = True
            return max(sum(w[j] for j in range(n) if reach[i][j]) for i in range(n))

        cases = [([], []), ([-5, -2], []), ([3, -1, 4, 2], [(0, 1), (1, 2)])]
        for _ in range(9):
            n = rng.randint(1, 10)
            w = [rng.randint(-8, 10) for _ in range(n)]
            es = [(rng.randint(0, n - 1), rng.randint(0, n - 1)) for _ in range(rng.randint(0, n + 2))]
            cases.append((w, es))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[1:3]]
    elif mode == 1:
        fn = f"largest_{dom}_island_perimeter"
        sig = f"def {fn}(grid: list[list[int]]) -> int:"
        doc = (
            f"In a binary matrix `grid` (`1` = land, `0` = water), a 4-directionally connected component of "
            f"`1`s forms an island. Return the maximum perimeter among all islands, or `0` if there is no land."
        )
        code = f"""def {fn}(grid: list[list[int]]) -> int:
    if not grid or not grid[0]:
        return 0
    rows, cols = len(grid), len(grid[0])
    visited = [[False] * cols for _ in range(rows)]
    best = 0
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == 1 and not visited[r][c]:
                stack = [(r, c)]
                visited[r][c] = True
                perim = 0
                while stack:
                    cr, cc = stack.pop()
                    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 1:
                            if not visited[nr][nc]:
                                visited[nr][nc] = True
                                stack.append((nr, nc))
                        else:
                            perim += 1
                if perim > best:
                    best = perim
    return best
"""
        def oracle(g: list[list[int]]) -> int:
            if not g or not g[0]:
                return 0
            R, C = len(g), len(g[0])
            comp_id = [[-1] * C for _ in range(R)]
            cid = 0
            perims: list[int] = []
            for r in range(R):
                for c in range(C):
                    if g[r][c] == 1 and comp_id[r][c] == -1:
                        q = collections.deque([(r, c)])
                        comp_id[r][c] = cid
                        cells = []
                        while q:
                            cr, cc = q.popleft()
                            cells.append((cr, cc))
                            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                                nr, nc = cr + dr, cc + dc
                                if 0 <= nr < R and 0 <= nc < C and g[nr][nc] == 1 and comp_id[nr][nc] == -1:
                                    comp_id[nr][nc] = cid
                                    q.append((nr, nc))
                        p = sum(
                            1
                            for cr, cc in cells
                            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
                            if not (0 <= cr + dr < R and 0 <= cc + dc < C and g[cr + dr][cc + dc] == 1)
                        )
                        perims.append(p)
                        cid += 1
            return max(perims, default=0)

        cases = [([],), ([[0, 0], [0, 0]],), ([[1]],), ([[1, 1, 0], [1, 0, 1], [0, 0, 1]],)]
        for _ in range(9):
            R, C = rng.randint(2, 6), rng.randint(2, 6)
            cases.append(([[1 if rng.random() < 0.45 else 0 for _ in range(C)] for _ in range(R)],))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[2:4]]
    else:
        fn = f"count_{dom}_clusters_at_least"
        sig = f"def {fn}(n: int, edges: list[tuple[int, int]], min_size: int) -> int:"
        doc = (
            f"Given an undirected graph with `n` vertices `0 .. n - 1` and `edges`, return how many "
            f"connected components contain at least `min_size` vertices."
        )
        code = f"""def {fn}(n: int, edges: list[tuple[int, int]], min_size: int) -> int:
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    visited = [False] * n
    count = 0
    for start in range(n):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        size = 0
        while stack:
            u = stack.pop()
            size += 1
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        if size >= min_size:
            count += 1
    return count
"""
        def oracle(n: int, edges: list[tuple[int, int]], ms: int) -> int:
            parent = list(range(n))
            def find(x: int) -> int:
                while parent[x] != x:
                    x = parent[x]
                return x
            for u, v in edges:
                ru, rv = find(u), find(v)
                if ru != rv:
                    parent[ru] = rv
            cnts = collections.Counter(find(i) for i in range(n))
            return sum(1 for v in cnts.values() if v >= ms)

        cases = [(0, [], 1), (4, [], 1), (5, [(0, 1), (1, 2), (3, 4)], 2)]
        for _ in range(9):
            n = rng.randint(1, 12)
            es = [(rng.randint(0, n - 1), rng.randint(0, n - 1)) for _ in range(rng.randint(0, n))]
            cases.append((n, es, rng.randint(1, 4)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r}, {c[2]!r})", r) for c, r in tests[1:3]]

    return {
        "family_id": "func_dfs_connected_components_metric",
        "subtopic": "dfs_components",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 12. Dijkstra shortest path / minimax / coupon state graph (TRAIN)
# ---------------------------------------------------------------------------

def fam_dijkstra_state_graph(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    mode = idx % 3
    if mode == 0:
        fn = f"min_{dom}_directed_cost"
        sig = f"def {fn}(n: int, edges: list[tuple[int, int, int]], start: int, goal: int) -> int:"
        doc = (
            f"Given a directed graph with `n` vertices `0 .. n - 1` and non-negative weighted edges "
            f"`(u, v, w)` (parallel edges allowed), return the shortest path cost from `start` to `goal`, "
            f"or `-1` if `goal` is unreachable. Solve with Dijkstra's algorithm."
        )
        code = f"""import heapq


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
            for _ in range(n - 1):
                changed = False
                for u, v, w in edges:
                    if dist[u] + w < dist[v]:
                        dist[v] = dist[u] + w
                        changed = True
                if not changed:
                    break
            return -1 if dist[g] >= inf else dist[g]

        cases = [
            (1, [], 0, 0), (3, [(0, 1, 5)], 0, 2),
            (4, [(0, 1, 4), (0, 2, 1), (2, 1, 2), (1, 3, 1), (0, 1, 10)], 0, 3),
        ]
        for _ in range(9):
            n = rng.randint(2, 10)
            es = [(rng.randint(0, n - 1), rng.randint(0, n - 1), rng.randint(0, 15)) for _ in range(rng.randint(1, n * 2))]
            cases.append((n, es, 0, n - 1))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r}, {c[2]!r}, {c[3]!r})", r) for c, r in tests[1:3]]
    elif mode == 1:
        fn = f"min_{dom}_bottleneck_path"
        sig = f"def {fn}(n: int, edges: list[tuple[int, int, int]], start: int, goal: int) -> int:"
        doc = (
            f"Given an undirected weighted graph on `n` vertices `0 .. n - 1` with non-negative edge "
            f"weights `(u, v, w)`, find a path from `start` to `goal` that minimizes the maximum edge "
            f"weight along the path. Return `0` if `start == goal`, or `-1` if unreachable."
        )
        code = f"""import heapq


def {fn}(n: int, edges: list[tuple[int, int, int]], start: int, goal: int) -> int:
    if start == goal:
        return 0
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))
    inf = 10**18
    best = [inf] * n
    best[start] = 0
    pq: list[tuple[int, int]] = [(0, start)]
    while pq:
        cost, u = heapq.heappop(pq)
        if cost != best[u]:
            continue
        if u == goal:
            return cost
        for v, w in adj[u]:
            nc = cost if cost > w else w
            if nc < best[v]:
                best[v] = nc
                heapq.heappush(pq, (nc, v))
    return -1
"""
        def oracle(n: int, edges: list[tuple[int, int, int]], s: int, g: int) -> int:
            inf = 10**18
            best = [inf] * n
            best[s] = 0
            for _ in range(n):
                for u, v, w in edges:
                    best[v] = min(best[v], max(best[u], w))
                    best[u] = min(best[u], max(best[v], w))
            return -1 if best[g] >= inf else best[g]

        cases = [(1, [], 0, 0), (3, [(0, 1, 7)], 0, 2), (4, [(0, 1, 5), (1, 3, 2), (0, 2, 3), (2, 3, 4)], 0, 3)]
        for _ in range(9):
            n = rng.randint(2, 10)
            es = [(rng.randint(0, n - 1), rng.randint(0, n - 1), rng.randint(0, 20)) for _ in range(rng.randint(1, n * 2))]
            cases.append((n, es, 0, n - 1))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r}, {c[2]!r}, {c[3]!r})", r) for c, r in tests[1:3]]
    else:
        fn = f"{dom}_cost_with_one_discount"
        sig = f"def {fn}(n: int, edges: list[tuple[int, int, int]], start: int, goal: int) -> int:"
        doc = (
            f"Given a directed graph on `n` vertices `0 .. n - 1` with non-negative edge weights `(u, v, w)`, "
            f"you may halve the cost of at most ONE edge along your path using integer floor division `w // 2`. "
            f"Return the minimum cost from `start` to `goal`, or `-1` if unreachable."
        )
        code = f"""import heapq


def {fn}(n: int, edges: list[tuple[int, int, int]], start: int, goal: int) -> int:
    if start == goal:
        return 0
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    inf = 10**18
    dist = [[inf, inf] for _ in range(n)]
    dist[start][0] = 0
    pq: list[tuple[int, int, int]] = [(0, start, 0)]
    while pq:
        d, u, used = heapq.heappop(pq)
        if d != dist[u][used]:
            continue
        if u == goal:
            return d
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v][used]:
                dist[v][used] = nd
                heapq.heappush(pq, (nd, v, used))
            if used == 0:
                hd = d + (w // 2)
                if hd < dist[v][1]:
                    dist[v][1] = hd
                    heapq.heappush(pq, (hd, v, 1))
    ans = min(dist[goal][0], dist[goal][1])
    return -1 if ans >= inf else ans
"""
        def oracle(n: int, edges: list[tuple[int, int, int]], s: int, g: int) -> int:
            inf = 10**18
            dist = [[inf, inf] for _ in range(n)]
            dist[s][0] = 0
            for _ in range(2 * n):
                for u, v, w in edges:
                    dist[v][0] = min(dist[v][0], dist[u][0] + w)
                    dist[v][1] = min(dist[v][1], dist[u][1] + w, dist[u][0] + w // 2)
            ans = min(dist[g])
            return -1 if ans >= inf else ans

        cases = [(1, [], 0, 0), (3, [(0, 1, 9), (1, 2, 4)], 0, 2), (3, [(0, 1, 5)], 0, 2)]
        for _ in range(9):
            n = rng.randint(2, 9)
            es = [(rng.randint(0, n - 1), rng.randint(0, n - 1), rng.randint(0, 20)) for _ in range(rng.randint(1, n * 2))]
            cases.append((n, es, 0, n - 1))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r}, {c[2]!r}, {c[3]!r})", r) for c, r in tests[1:3]]

    return {
        "family_id": "func_dijkstra_state_graph",
        "subtopic": "dijkstra",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 13. Heaps: k-way merge / top-k / running k-th (TRAIN)
# ---------------------------------------------------------------------------

def fam_heap_k_way_merge_or_topk(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    mode = idx % 3
    if mode == 0:
        fn = f"merge_{dom}_sorted_streams"
        sig = f"def {fn}(streams: list[list[int]], limit: int) -> list[int]:"
        doc = (
            f"Each list in `streams` is sorted in non-decreasing order (some lists may be empty). "
            f"Return the first `limit` elements of the globally sorted merge of all streams "
            f"(or all elements if fewer than `limit` exist). Return `[]` if `limit <= 0`. "
            f"Use a min-heap for O((k + limit) log k) time."
        )
        code = f"""import heapq


def {fn}(streams: list[list[int]], limit: int) -> list[int]:
    if limit <= 0:
        return []
    heap: list[tuple[int, int, int]] = []
    for s_idx, stream in enumerate(streams):
        if stream:
            heapq.heappush(heap, (stream[0], s_idx, 0))
    out: list[int] = []
    while heap and len(out) < limit:
        val, s_idx, elem_idx = heapq.heappop(heap)
        out.append(val)
        nxt = elem_idx + 1
        if nxt < len(streams[s_idx]):
            heapq.heappush(heap, (streams[s_idx][nxt], s_idx, nxt))
    return out
"""
        def oracle(streams: list[list[int]], limit: int) -> list[int]:
            if limit <= 0:
                return []
            flat = sorted(x for s in streams for x in s)
            return flat[:limit]

        cases = [([], 5), ([[], [1, 4], [2, 2, 5]], 4), ([[3, 9], [1, 2]], 0)]
        for _ in range(9):
            k = rng.randint(1, 6)
            st = [sorted(rng.randint(-10, 20) for _ in range(rng.randint(0, 6))) for _ in range(k)]
            cases.append((st, rng.randint(0, 15)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[1:3]]
    elif mode == 1:
        fn = f"top_k_{dom}_ranked_keys"
        sig = f"def {fn}(records: list[tuple[str, int]], k: int) -> list[str]:"
        doc = (
            f"Aggregate total scores per string key across `records` (each `(key, score)` adds `score` "
            f"to `key`). Return up to `k` keys ordered by highest total score first, breaking ties "
            f"lexicographically by ascending key name. Return `[]` if `k <= 0`."
        )
        code = f"""import heapq


def {fn}(records: list[tuple[str, int]], k: int) -> list[str]:
    if k <= 0 or not records:
        return []
    totals: dict[str, int] = {{}}
    for key, score in records:
        totals[key] = totals.get(key, 0) + score
    ranked = heapq.nsmallest(k, totals.items(), key=lambda item: (-item[1], item[0]))
    return [key for key, _ in ranked]
"""
        def oracle(recs: list[tuple[str, int]], k: int) -> list[str]:
            if k <= 0:
                return []
            t: dict[str, int] = {}
            for key, sc in recs:
                t[key] = t.get(key, 0) + sc
            return [key for key, _ in sorted(t.items(), key=lambda it: (-it[1], it[0]))[:k]]

        cases = [([], 3), ([("b", 5), ("a", 5), ("c", 2), ("a", 0)], 2), ([("x", -3), ("y", -3)], 5)]
        names = ["alpha", "beta", "gamma", "delta", "eps", "zeta"]
        for _ in range(9):
            recs = [(rng.choice(names), rng.randint(-5, 10)) for _ in range(rng.randint(1, 18))]
            cases.append((recs, rng.randint(0, 6)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[1:3]]
    else:
        fn = f"running_kth_{dom}_stream"
        sig = f"def {fn}(stream: list[int], k: int) -> list[int | None]:"
        doc = (
            f"Process `stream` left-to-right. After each element, output the `k`-th largest value seen "
            f"so far (1-indexed), or `None` if fewer than `k` elements have been seen. "
            f"Assume `k >= 1`. Maintain a size-`k` min-heap for O(n log k) time."
        )
        code = f"""import heapq


def {fn}(stream: list[int], k: int) -> list[int | None]:
    heap: list[int] = []
    out: list[int | None] = []
    for val in stream:
        if len(heap) < k:
            heapq.heappush(heap, val)
        elif val > heap[0]:
            heapq.heapreplace(heap, val)
        out.append(heap[0] if len(heap) == k else None)
    return out
"""
        def oracle(arr: list[int], k: int) -> list[int | None]:
            out: list[int | None] = []
            seen: list[int] = []
            for x in arr:
                seen.append(x)
                seen.sort(reverse=True)
                out.append(seen[k - 1] if len(seen) >= k else None)
            return out

        cases = [([], 2), ([5], 1), ([4, 1, 7, 2, 7, 3], 2)]
        for _ in range(9):
            arr = [rng.randint(-10, 15) for _ in range(rng.randint(1, 18))]
            cases.append((arr, rng.randint(1, 5)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[1:3]]

    return {
        "family_id": "func_heap_k_way_merge_or_topk",
        "subtopic": "heaps",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 14. Heaps: greedy scheduling & resource allocation (TRAIN)
# ---------------------------------------------------------------------------

def fam_heap_greedy_scheduler(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    mode = idx % 3
    if mode == 0:
        fn = f"min_{dom}_concurrent_slots"
        sig = f"def {fn}(intervals: list[tuple[int, int]]) -> int:"
        doc = (
            f"Each booking `(start, end)` is half-open `[start, end)` with `start < end`. "
            f"Return the minimum number of parallel slots required so no overlapping bookings share a slot "
            f"(a booking ending at `t` does not conflict with one starting at `t`). Use a min-heap."
        )
        code = f"""import heapq


def {fn}(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    ordered = sorted(intervals)
    ends: list[int] = []
    for start, end in ordered:
        if ends and ends[0] <= start:
            heapq.heapreplace(ends, end)
        else:
            heapq.heappush(ends, end)
    return len(ends)
"""
        def oracle(ivs: list[tuple[int, int]]) -> int:
            if not ivs:
                return 0
            pts = sorted({x for iv in ivs for x in iv})
            best = 0
            for i in range(len(pts) - 1):
                mid = (pts[i] + pts[i + 1]) / 2.0
                best = max(best, sum(1 for a, b in ivs if a < mid < b))
            return best

        cases = [([],), ([(1, 5)],), ([(0, 5), (5, 10), (2, 7)],), ([(1, 4), (1, 4), (2, 3)],)]
        for _ in range(9):
            ivs = [(a := rng.randint(0, 20), a + rng.randint(1, 10)) for _ in range(rng.randint(1, 15))]
            cases.append((ivs,))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[2:4]]
    elif mode == 1:
        fn = f"{dom}_makespan_k_workers"
        sig = f"def {fn}(jobs: list[int], workers: int) -> int:"
        doc = (
            f"Jobs arrive in the exact order given by `jobs` (positive durations) and each job is assigned "
            f"immediately to whichever of the `workers` (`workers >= 1`) currently has the smallest total "
            f"assigned load. Return the final makespan (maximum worker load), or `0` if `jobs` is empty."
        )
        code = f"""import heapq


def {fn}(jobs: list[int], workers: int) -> int:
    if not jobs:
        return 0
    loads = [0] * workers
    heapq.heapify(loads)
    for dur in jobs:
        smallest = heapq.heappop(loads)
        heapq.heappush(loads, smallest + dur)
    return max(loads)
"""
        def oracle(jobs: list[int], w: int) -> int:
            if not jobs:
                return 0
            loads = [0] * w
            for d in jobs:
                i = loads.index(min(loads))
                loads[i] += d
            return max(loads)

        cases = [([], 3), ([5, 2, 7], 1), ([4, 3, 2, 5, 1], 2), ([3, 3, 3], 5)]
        for _ in range(9):
            jobs = [rng.randint(1, 15) for _ in range(rng.randint(1, 20))]
            cases.append((jobs, rng.randint(1, 5)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[2:4]]
    else:
        fn = f"max_{dom}_deadline_profit"
        sig = f"def {fn}(tasks: list[tuple[int, int]]) -> int:"
        doc = (
            f"Each unit-duration task `(deadline, profit)` (`deadline >= 1`, `profit >= 0`) takes 1 time slot "
            f"and must finish at or before `deadline` (slots are `1, 2, ...`, at most 1 task per slot). "
            f"Return the maximum total profit achievable. Solve in O(n log n) time using a min-heap."
        )
        code = f"""import heapq


def {fn}(tasks: list[tuple[int, int]]) -> int:
    chosen: list[int] = []
    for deadline, profit in sorted(tasks):
        if deadline <= 0:
            continue
        heapq.heappush(chosen, profit)
        if len(chosen) > deadline:
            heapq.heappop(chosen)
    return sum(chosen)
"""
        def oracle(tasks: list[tuple[int, int]]) -> int:
            # Greedy by descending profit placing in latest free slot <= deadline
            used: set[int] = set()
            total = 0
            for dl, prof in sorted(tasks, key=lambda x: -x[1]):
                for slot in range(dl, 0, -1):
                    if slot not in used:
                        used.add(slot)
                        total += prof
                        break
            return total

        cases = [([],), ([(1, 10), (1, 25)],), ([(2, 100), (1, 19), (2, 27), (1, 25), (3, 15)],)]
        for _ in range(9):
            ts = [(rng.randint(1, 6), rng.randint(0, 50)) for _ in range(rng.randint(1, 15))]
            cases.append((ts,))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[1:3]]

    return {
        "family_id": "func_heap_greedy_scheduler",
        "subtopic": "heaps",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 15. Interval merge / gaps / intersection (TRAIN)
# ---------------------------------------------------------------------------

def fam_interval_merge_gaps(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    mode = idx % 3
    if mode == 0:
        fn = f"merge_{dom}_intervals"
        sig = f"def {fn}(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:"
        doc = (
            f"Merge all overlapping or touching closed intervals `[start, end]` (`start <= end`) and "
            f"return the resulting disjoint intervals sorted by start. Return `[]` if input is empty."
        )
        code = f"""def {fn}(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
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
            # Elementary segment sweep
            pts = sorted({x for a, b in ivs for x in (a, b)})
            res: list[tuple[int, int]] = []
            # Check points and open gaps between consecutive points
            for i, p in enumerate(pts):
                covered_p = any(a <= p <= b for a, b in ivs)
                if covered_p:
                    if not res or res[-1][1] < p:
                        res.append((p, p))
                if i + 1 < len(pts):
                    mid = (p + pts[i + 1]) / 2.0
                    if any(a < mid < b for a, b in ivs):
                        res[-1] = (res[-1][0], pts[i + 1])
            return res

        cases = [([],), ([(3, 3)],), ([(1, 5), (2, 3), (5, 7), (9, 10)],)]
        for _ in range(9):
            ivs = [(a := rng.randint(-10, 20), a + rng.randint(0, 8)) for _ in range(rng.randint(1, 12))]
            cases.append((ivs,))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[1:3]]
    elif mode == 1:
        fn = f"{dom}_uncovered_window_length"
        sig = f"def {fn}(intervals: list[tuple[int, int]], start: int, end: int) -> int:"
        doc = (
            f"Given half-open covered spans `[a, b)` in `intervals`, return the total uncovered length "
            f"within the target window `[start, end)`. Return `0` if `start >= end`."
        )
        code = f"""def {fn}(intervals: list[tuple[int, int]], start: int, end: int) -> int:
    if start >= end:
        return 0
    clipped: list[tuple[int, int]] = []
    for a, b in intervals:
        lo = a if a > start else start
        hi = b if b < end else end
        if lo < hi:
            clipped.append((lo, hi))
    if not clipped:
        return end - start
    clipped.sort()
    covered = 0
    cur_s, cur_e = clipped[0]
    for a, b in clipped[1:]:
        if a <= cur_e:
            if b > cur_e:
                cur_e = b
        else:
            covered += cur_e - cur_s
            cur_s, cur_e = a, b
    covered += cur_e - cur_s
    return (end - start) - covered
"""
        def oracle(ivs: list[tuple[int, int]], s: int, e: int) -> int:
            if s >= e:
                return 0
            pts = sorted({s, e} | {max(s, min(e, x)) for a, b in ivs for x in (a, b)})
            uncov = 0
            for i in range(len(pts) - 1):
                mid = (pts[i] + pts[i + 1]) / 2.0
                if not any(a < mid < b for a, b in ivs):
                    uncov += pts[i + 1] - pts[i]
            return uncov

        cases = [([], 0, 10), ([(2, 5), (4, 8)], 0, 10), ([(0, 12)], 3, 8), ([(1, 3)], 5, 5)]
        for _ in range(9):
            s = rng.randint(-10, 5)
            e = s + rng.randint(0, 25)
            ivs = [(a := rng.randint(-12, 25), a + rng.randint(1, 10)) for _ in range(rng.randint(0, 10))]
            cases.append((ivs, s, e))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r}, {c[2]!r})", r) for c, r in tests[1:3]]
    else:
        fn = f"intersect_{dom}_schedules"
        sig = f"def {fn}(first: list[tuple[int, int]], second: list[tuple[int, int]]) -> list[tuple[int, int]]:"
        doc = (
            f"Given two lists of disjoint, sorted half-open intervals `[start, end)` (`start < end`), "
            f"return the sorted list of non-empty intersection intervals `[lo, hi)` (`lo < hi`). "
            f"Solve in O(len(first) + len(second)) time."
        )
        code = f"""def {fn}(first: list[tuple[int, int]], second: list[tuple[int, int]]) -> list[tuple[int, int]]:
    i = 0
    j = 0
    out: list[tuple[int, int]] = []
    while i < len(first) and j < len(second):
        lo = first[i][0] if first[i][0] > second[j][0] else second[j][0]
        hi = first[i][1] if first[i][1] < second[j][1] else second[j][1]
        if lo < hi:
            out.append((lo, hi))
        if first[i][1] < second[j][1]:
            i += 1
        else:
            j += 1
    return out
"""
        def oracle(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> list[tuple[int, int]]:
            res = []
            for s1, e1 in a:
                for s2, e2 in b:
                    lo, hi = max(s1, s2), min(e1, e2)
                    if lo < hi:
                        res.append((lo, hi))
            return sorted(res)

        def _gen_disjoint() -> list[tuple[int, int]]:
            cur = rng.randint(-5, 5)
            out = []
            for _ in range(rng.randint(0, 6)):
                s = cur + rng.randint(0, 4)
                e = s + rng.randint(1, 6)
                out.append((s, e))
                cur = e
            return out

        cases = [([], [(1, 5)]), ([(0, 4), (6, 10)], [(2, 7), (9, 12)]), ([(1, 3)], [(3, 5)])]
        for _ in range(9):
            cases.append((_gen_disjoint(), _gen_disjoint()))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[1:3]]

    return {
        "family_id": "func_interval_merge_gaps",
        "subtopic": "intervals",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 16. Sweep-line weighted event aggregation (TRAIN)
# ---------------------------------------------------------------------------

def fam_sweepline_max_overlap(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    mode = idx % 3
    if mode == 0:
        fn = f"peak_{dom}_weighted_load"
        sig = f"def {fn}(events: list[tuple[int, int, int]]) -> int:"
        doc = (
            f"Each event `(start, end, weight)` adds `weight` (positive) during the half-open interval "
            f"`[start, end)` (`start < end`). Return the peak concurrent total weight, or `0` if empty. "
            f"Solve in O(n log n) time using a sweep-line."
        )
        code = f"""def {fn}(events: list[tuple[int, int, int]]) -> int:
    if not events:
        return 0
    deltas: dict[int, int] = {{}}
    for start, end, weight in events:
        deltas[start] = deltas.get(start, 0) + weight
        deltas[end] = deltas.get(end, 0) - weight
    cur = 0
    peak = 0
    for ts in sorted(deltas):
        cur += deltas[ts]
        if cur > peak:
            peak = cur
    return peak
"""
        def oracle(evs: list[tuple[int, int, int]]) -> int:
            if not evs:
                return 0
            pts = sorted({x for s, e, _ in evs for x in (s, e)})
            best = 0
            for i in range(len(pts) - 1):
                mid = (pts[i] + pts[i + 1]) / 2.0
                best = max(best, sum(w for s, e, w in evs if s < mid < e))
            return best

        cases = [([],), ([(0, 5, 3), (5, 8, 4), (2, 6, 5)],), ([(1, 4, 2), (1, 4, 7)],)]
        for _ in range(9):
            evs = [(a := rng.randint(-5, 15), a + rng.randint(1, 8), rng.randint(1, 10)) for _ in range(rng.randint(1, 14))]
            cases.append((evs,))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[1:3]]
    elif mode == 1:
        fn = f"{dom}_duration_above_load"
        sig = f"def {fn}(events: list[tuple[int, int, int]], threshold: int) -> int:"
        doc = (
            f"Each event `(start, end, weight)` contributes `weight > 0` on half-open `[start, end)`. "
            f"Return the total duration where concurrent total weight is at least `threshold` "
            f"(assume `threshold >= 1`). Solve in O(n log n) time."
        )
        code = f"""def {fn}(events: list[tuple[int, int, int]], threshold: int) -> int:
    if not events:
        return 0
    deltas: dict[int, int] = {{}}
    for start, end, weight in events:
        deltas[start] = deltas.get(start, 0) + weight
        deltas[end] = deltas.get(end, 0) - weight
    times = sorted(deltas)
    cur = 0
    total = 0
    for i, ts in enumerate(times):
        if i > 0 and cur >= threshold:
            total += ts - times[i - 1]
        cur += deltas[ts]
    return total
"""
        def oracle(evs: list[tuple[int, int, int]], th: int) -> int:
            if not evs:
                return 0
            pts = sorted({x for s, e, _ in evs for x in (s, e)})
            tot = 0
            for i in range(len(pts) - 1):
                mid = (pts[i] + pts[i + 1]) / 2.0
                if sum(w for s, e, w in evs if s < mid < e) >= th:
                    tot += pts[i + 1] - pts[i]
            return tot

        cases = [([], 1), ([(0, 6, 2), (2, 8, 3)], 4), ([(0, 4, 5), (4, 9, 5)], 5)]
        for _ in range(9):
            evs = [(a := rng.randint(0, 15), a + rng.randint(1, 8), rng.randint(1, 6)) for _ in range(rng.randint(1, 12))]
            cases.append((evs, rng.randint(1, 12)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[1:3]]
    else:
        fn = f"earliest_{dom}_peak_time"
        sig = f"def {fn}(events: list[tuple[int, int, int]]) -> int | None:"
        doc = (
            f"Each event `(start, end, weight)` adds `weight > 0` during half-open `[start, end)`. "
            f"Return the earliest timestamp at which the global maximum concurrent weight is achieved, "
            f"or `None` if `events` is empty."
        )
        code = f"""def {fn}(events: list[tuple[int, int, int]]) -> int | None:
    if not events:
        return None
    deltas: dict[int, int] = {{}}
    for start, end, weight in events:
        deltas[start] = deltas.get(start, 0) + weight
        deltas[end] = deltas.get(end, 0) - weight
    cur = 0
    best = -1
    best_ts: int | None = None
    for ts in sorted(deltas):
        cur += deltas[ts]
        if cur > best:
            best = cur
            best_ts = ts
    return best_ts
"""
        def oracle(evs: list[tuple[int, int, int]]) -> int | None:
            if not evs:
                return None
            pts = sorted({x for s, e, _ in evs for x in (s, e)})
            best = -1
            best_ts = None
            for i in range(len(pts) - 1):
                mid = (pts[i] + pts[i + 1]) / 2.0
                w = sum(wt for s, e, wt in evs if s < mid < e)
                if w > best:
                    best = w
                    best_ts = pts[i]
            return best_ts

        cases = [([],), ([(1, 5, 3), (3, 7, 4), (10, 12, 7)],), ([(0, 4, 2), (4, 8, 2)],)]
        for _ in range(9):
            evs = [(a := rng.randint(-5, 15), a + rng.randint(1, 8), rng.randint(1, 8)) for _ in range(rng.randint(1, 12))]
            cases.append((evs,))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[1:3]]

    return {
        "family_id": "func_sweepline_max_overlap",
        "subtopic": "sweep_line",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 17. 1D DP: knapsack / coin change / subset ways (TRAIN)
# ---------------------------------------------------------------------------

def fam_dp_1d_knapsack_or_coin(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    mode = idx % 3
    if mode == 0:
        fn = f"min_{dom}_units_for_target"
        sig = f"def {fn}(denominations: list[int], target: int) -> int:"
        doc = (
            f"Given positive integer `denominations` (unbounded supply of each) and non-negative `target`, "
            f"return the minimum number of items whose sum equals `target`, or `-1` if unreachable."
        )
        code = f"""def {fn}(denominations: list[int], target: int) -> int:
    if target == 0:
        return 0
    inf = target + 1
    dp = [inf] * (target + 1)
    dp[0] = 0
    for coin in set(denominations):
        if coin <= 0 or coin > target:
            continue
        for amt in range(coin, target + 1):
            cand = dp[amt - coin] + 1
            if cand < dp[amt]:
                dp[amt] = cand
    return -1 if dp[target] > target else dp[target]
"""
        def oracle(denoms: list[int], target: int) -> int:
            cs = sorted({c for c in denoms if c > 0})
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

        cases = [([], 0), ([], 5), ([2, 4], 7), ([1, 3, 4], 6)]
        for _ in range(9):
            ds = [rng.randint(1, 10) for _ in range(rng.randint(1, 5))]
            cases.append((ds, rng.randint(0, 30)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[2:4]]
    elif mode == 1:
        fn = f"max_{dom}_01_budget_value"
        sig = f"def {fn}(items: list[tuple[int, int]], budget: int) -> int:"
        doc = (
            f"Each item `(cost, value)` (`cost >= 1`, `value >= 0`) may be chosen at most once. "
            f"Return the maximum total value achievable with total cost at most `budget`."
        )
        code = f"""def {fn}(items: list[tuple[int, int]], budget: int) -> int:
    if budget <= 0 or not items:
        return 0
    dp = [0] * (budget + 1)
    for cost, value in items:
        if cost > budget:
            continue
        for c in range(budget, cost - 1, -1):
            cand = dp[c - cost] + value
            if cand > dp[c]:
                dp[c] = cand
    return dp[budget]
"""
        def oracle(items: list[tuple[int, int]], budget: int) -> int:
            n = len(items)
            @lru_cache(maxsize=None)
            def rec(i: int, rem: int) -> int:
                if i == n or rem <= 0:
                    return 0
                best = rec(i + 1, rem)
                if items[i][0] <= rem:
                    best = max(best, items[i][1] + rec(i + 1, rem - items[i][0]))
                return best
            return rec(0, budget)

        cases = [([], 10), ([(5, 10)], 4), ([(2, 6), (2, 10), (3, 12)], 5)]
        for _ in range(9):
            its = [(rng.randint(1, 10), rng.randint(1, 20)) for _ in range(rng.randint(1, 12))]
            cases.append((its, rng.randint(0, 25)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[1:3]]
    else:
        mod = 10**9 + 7
        fn = f"count_{dom}_subset_target_mod"
        sig = f"def {fn}(nums: list[int], target: int) -> int:"
        doc = (
            f"Given non-negative integers `nums` and non-negative `target`, return the number of subsets "
            f"(by index) whose sum equals `target`, modulo `10**9 + 7`."
        )
        code = f"""def {fn}(nums: list[int], target: int) -> int:
    if target < 0:
        return 0
    mod = {mod}
    dp = [0] * (target + 1)
    dp[0] = 1
    for x in nums:
        if x > target:
            continue
        for s in range(target, x - 1, -1):
            dp[s] = (dp[s] + dp[s - x]) % mod
    return dp[target]
"""
        def oracle(nums: list[int], target: int) -> int:
            n = len(nums)
            @lru_cache(maxsize=None)
            def rec(i: int, rem: int) -> int:
                if rem < 0:
                    return 0
                if i == n:
                    return 1 if rem == 0 else 0
                return (rec(i + 1, rem) + rec(i + 1, rem - nums[i])) % mod
            return rec(0, target)

        cases = [([], 0), ([0, 0], 0), ([1, 2, 3, 3], 6)]
        for _ in range(9):
            nums = [rng.randint(0, 8) for _ in range(rng.randint(1, 12))]
            cases.append((nums, rng.randint(0, 20)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[1:3]]

    return {
        "family_id": "func_dp_1d_knapsack_or_coin",
        "subtopic": "dp_1d",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 18. 1D DP: linear state machine / cooldown / jump (TRAIN)
# ---------------------------------------------------------------------------

def fam_dp_1d_house_jump_state(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, param = _pick_domain(idx)
    mode = idx % 3
    if mode == 0:
        fn = f"max_{dom}_spaced_selection"
        sig = f"def {fn}({param}: list[int], min_gap: int) -> int:"
        doc = (
            f"Select a subset of indices from `{param}` (values may be negative) such that any two chosen "
            f"indices `i < j` satisfy `j - i > min_gap` (`min_gap >= 0`). Return the maximum possible sum "
            f"(choosing the empty subset gives `0`). Solve in O(n) time."
        )
        code = f"""def {fn}({param}: list[int], min_gap: int) -> int:
    n = len({param})
    if n == 0:
        return 0
    dp = [0] * (n + 1)
    for i in range(n):
        prev = dp[i - min_gap] if i >= min_gap else 0
        take = prev + {param}[i]
        dp[i + 1] = dp[i] if dp[i] >= take else take
    return dp[n]
"""
        def oracle(arr: list[int], gap: int) -> int:
            n = len(arr)
            @lru_cache(maxsize=None)
            def rec(i: int) -> int:
                if i >= n:
                    return 0
                return max(rec(i + 1), arr[i] + rec(i + gap + 1))
            return rec(0)

        cases = [([], 1), ([-5, -2], 1), ([2, 7, 9, 3, 1], 1), ([4, 1, 1, 9, 2], 2)]
        for _ in range(9):
            arr = [rng.randint(-6, 15) for _ in range(rng.randint(1, 18))]
            cases.append((arr, rng.randint(0, 4)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[2:4]]
    elif mode == 1:
        fn = f"max_{dom}_cooldown_profit"
        sig = f"def {fn}(prices: list[int], fee: int) -> int:"
        doc = (
            f"Given daily `prices` and a per-sale transaction `fee >= 0`, you may hold at most 1 unit at "
            f"a time. After selling on day `i`, you must rest on day `i + 1` (1-day cooldown) before "
            f"buying again. Return the maximum total profit achievable. Solve in O(n) time."
        )
        code = f"""def {fn}(prices: list[int], fee: int) -> int:
    if len(prices) < 2:
        return 0
    hold = -prices[0]
    sold = -(10**18)
    rest = 0
    for p in prices[1:]:
        prev_hold, prev_sold, prev_rest = hold, sold, rest
        hold = max(prev_hold, prev_rest - p)
        sold = prev_hold + p - fee
        rest = max(prev_rest, prev_sold)
    return max(sold, rest)
"""
        def oracle(prices: list[int], fee: int) -> int:
            n = len(prices)
            @lru_cache(maxsize=None)
            def rec(i: int, holding: bool) -> int:
                if i >= n:
                    return 0
                best = rec(i + 1, holding)
                if holding:
                    best = max(best, prices[i] - fee + rec(i + 2, False))
                else:
                    best = max(best, -prices[i] + rec(i + 1, True))
                return best
            return rec(0, False)

        cases = [([], 1), ([5], 0), ([1, 2, 3, 0, 2], 0), ([1, 3, 7, 5, 10, 3], 3)]
        for _ in range(9):
            ps = [rng.randint(1, 20) for _ in range(rng.randint(1, 14))]
            cases.append((ps, rng.randint(0, 5)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[2:4]]
    else:
        fn = f"min_{dom}_step_cost"
        sig = f"def {fn}(costs: list[int], max_step: int) -> int:"
        doc = (
            f"Start at index `0` paying `costs[0]` and reach index `len(costs) - 1` by jumping forward "
            f"between `1` and `max_step` indices at each move, paying `costs[j]` upon landing on `j`. "
            f"Return `0` if `costs` is empty. Solve in O(n * max_step) time."
        )
        code = f"""def {fn}(costs: list[int], max_step: int) -> int:
    n = len(costs)
    if n == 0:
        return 0
    inf = 10**18
    dp = [inf] * n
    dp[0] = costs[0]
    for i in range(1, n):
        lo = max(0, i - max_step)
        dp[i] = costs[i] + min(dp[lo:i])
    return dp[-1]
"""
        def oracle(costs: list[int], k: int) -> int:
            n = len(costs)
            if n == 0:
                return 0
            @lru_cache(maxsize=None)
            def rec(i: int) -> int:
                if i == n - 1:
                    return costs[i]
                return costs[i] + min(rec(j) for j in range(i + 1, min(n, i + k + 1)))
            return rec(0)

        cases = [([], 2), ([7], 3), ([10, 30, 40, 20], 2), ([1, 100, 1, 1, 100, 1], 2)]
        for _ in range(9):
            cs = [rng.randint(-5, 20) for _ in range(rng.randint(1, 15))]
            cases.append((cs, rng.randint(1, 4)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[2:4]]

    return {
        "family_id": "func_dp_1d_house_jump_state",
        "subtopic": "dp_1d",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 19. 2D DP: grid paths / LCS / weighted edit distance (TRAIN)
# ---------------------------------------------------------------------------

def fam_dp_2d_grid_path_or_lcs(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    mode = idx % 3
    if mode == 0:
        fn = f"{dom}_min_down_right_cost"
        sig = f"def {fn}(grid: list[list[int | None]]) -> int | None:"
        doc = (
            f"Each cell in `grid` is either an integer traversal cost (possibly negative) or `None` "
            f"(blocked). Moving only right or down from `(0, 0)` to `(rows - 1, cols - 1)`, return the "
            f"minimum total path cost (including both endpoints), or `None` if no valid path exists."
        )
        code = f"""def {fn}(grid: list[list[int | None]]) -> int | None:
    if not grid or not grid[0]:
        return None
    rows, cols = len(grid), len(grid[0])
    dp: list[list[int | None]] = [[None] * cols for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            val = grid[r][c]
            if val is None:
                continue
            if r == 0 and c == 0:
                dp[0][0] = val
                continue
            best: int | None = None
            if r > 0 and dp[r - 1][c] is not None:
                best = dp[r - 1][c]
            if c > 0 and dp[r][c - 1] is not None:
                cand = dp[r][c - 1]
                if best is None or (cand is not None and cand < best):
                    best = cand
            if best is not None:
                dp[r][c] = best + val
    return dp[rows - 1][cols - 1]
"""
        def oracle(g: list[list[int | None]]) -> int | None:
            if not g or not g[0]:
                return None
            R, C = len(g), len(g[0])
            @lru_cache(maxsize=None)
            def rec(r: int, c: int) -> int | None:
                if r >= R or c >= C or g[r][c] is None:
                    return None
                v = g[r][c]
                assert v is not None
                if r == R - 1 and c == C - 1:
                    return v
                a, b = rec(r + 1, c), rec(r, c + 1)
                opts = [x for x in (a, b) if x is not None]
                return None if not opts else v + min(opts)
            return rec(0, 0)

        cases = [([],), ([[None]],), ([[1, None], [2, 3]],), ([[1, 3, 1], [1, None, 1], [4, 2, 1]],)]
        for _ in range(8):
            R, C = rng.randint(2, 5), rng.randint(2, 5)
            g = [[None if rng.random() < 0.25 else rng.randint(-5, 10) for _ in range(C)] for _ in range(R)]
            cases.append((g,))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[2:4]]
    elif mode == 1:
        fn = f"{dom}_longest_common_subseq"
        sig = f"def {fn}(seq_a: str, seq_b: str) -> int:"
        doc = (
            f"Return the length of the longest common subsequence of `seq_a` and `seq_b`. "
            f"Solve in O(len(seq_a) * len(seq_b)) time using 2D dynamic programming."
        )
        code = f"""def {fn}(seq_a: str, seq_b: str) -> int:
    m = len(seq_b)
    prev = [0] * (m + 1)
    for ch_a in seq_a:
        curr = [0] * (m + 1)
        for j, ch_b in enumerate(seq_b, 1):
            if ch_a == ch_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    return prev[m]
"""
        def oracle(a: str, b: str) -> int:
            @lru_cache(maxsize=None)
            def rec(i: int, j: int) -> int:
                if i == len(a) or j == len(b):
                    return 0
                if a[i] == b[j]:
                    return 1 + rec(i + 1, j + 1)
                return max(rec(i + 1, j), rec(i, j + 1))
            return rec(0, 0)

        cases = [("", "abc"), ("abc", ""), ("abcde", "ace"), ("aaaa", "aa")]
        alpha = "abcde"
        for _ in range(8):
            a = "".join(rng.choice(alpha) for _ in range(rng.randint(1, 10)))
            b = "".join(rng.choice(alpha) for _ in range(rng.randint(1, 10)))
            cases.append((a, b))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[2:4]]
    else:
        ins_c = rng.randint(1, 3)
        del_c = rng.randint(1, 3)
        rep_c = rng.randint(1, 4)
        fn = f"{dom}_weighted_edit_cost"
        sig = f"def {fn}(src: str, dst: str) -> int:"
        doc = (
            f"Return the minimum cost to transform `src` into `dst` using character operations with costs: "
            f"insert = `{ins_c}`, delete = `{del_c}`, substitute = `{rep_c}` (matching characters cost `0`)."
        )
        code = f"""def {fn}(src: str, dst: str) -> int:
    ins_c, del_c, rep_c = {ins_c}, {del_c}, {rep_c}
    m = len(dst)
    prev = [j * ins_c for j in range(m + 1)]
    for i, ch_s in enumerate(src, 1):
        curr = [i * del_c] + [0] * m
        for j, ch_d in enumerate(dst, 1):
            if ch_s == ch_d:
                curr[j] = prev[j - 1]
            else:
                curr[j] = min(
                    prev[j] + del_c,
                    curr[j - 1] + ins_c,
                    prev[j - 1] + rep_c,
                )
        prev = curr
    return prev[m]
"""
        def oracle(s: str, t: str, ic: int = ins_c, dc: int = del_c, rc: int = rep_c) -> int:
            @lru_cache(maxsize=None)
            def rec(i: int, j: int) -> int:
                if i == len(s):
                    return (len(t) - j) * ic
                if j == len(t):
                    return (len(s) - i) * dc
                if s[i] == t[j]:
                    return rec(i + 1, j + 1)
                return min(dc + rec(i + 1, j), ic + rec(i, j + 1), rc + rec(i + 1, j + 1))
            return rec(0, 0)

        cases = [("", ""), ("", "ab"), ("ab", ""), ("kitten", "sitting")]
        alpha = "abcd"
        for _ in range(8):
            a = "".join(rng.choice(alpha) for _ in range(rng.randint(1, 8)))
            b = "".join(rng.choice(alpha) for _ in range(rng.randint(1, 8)))
            cases.append((a, b))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[1:3]]

    return {
        "family_id": "func_dp_2d_grid_path_or_lcs",
        "subtopic": "dp_2d",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 20. LIS & patience sorting (TRAIN)
# ---------------------------------------------------------------------------

def fam_dp_lis_patience(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, param = _pick_domain(idx)
    mode = idx % 3
    if mode == 0:
        fn = f"{dom}_strict_lis_length"
        sig = f"def {fn}({param}: list[int]) -> int:"
        doc = (
            f"Return the length of the longest strictly increasing subsequence of `{param}`. "
            f"Solve in O(n log n) time using patience sorting with `bisect_left`."
        )
        code = f"""from bisect import bisect_left


def {fn}({param}: list[int]) -> int:
    tails: list[int] = []
    for val in {param}:
        pos = bisect_left(tails, val)
        if pos == len(tails):
            tails.append(val)
        else:
            tails[pos] = val
    return len(tails)
"""
        def oracle(arr: list[int]) -> int:
            if not arr:
                return 0
            dp = [1] * len(arr)
            for i in range(len(arr)):
                for j in range(i):
                    if arr[j] < arr[i]:
                        dp[i] = max(dp[i], dp[j] + 1)
            return max(dp)

        cases = [([],), ([5],), ([4, 4, 4],), ([10, 9, 2, 5, 3, 7, 101, 18],)]
        for _ in range(9):
            cases.append(([rng.randint(-10, 15) for _ in range(rng.randint(1, 20))],))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[2:4]]
    elif mode == 1:
        fn = f"{dom}_non_decreasing_subseq_len"
        sig = f"def {fn}({param}: list[int]) -> int:"
        doc = (
            f"Return the length of the longest non-decreasing (`a <= b`) subsequence of `{param}`. "
            f"Solve in O(n log n) time using `bisect_right`."
        )
        code = f"""from bisect import bisect_right


def {fn}({param}: list[int]) -> int:
    tails: list[int] = []
    for val in {param}:
        pos = bisect_right(tails, val)
        if pos == len(tails):
            tails.append(val)
        else:
            tails[pos] = val
    return len(tails)
"""
        def oracle(arr: list[int]) -> int:
            if not arr:
                return 0
            dp = [1] * len(arr)
            for i in range(len(arr)):
                for j in range(i):
                    if arr[j] <= arr[i]:
                        dp[i] = max(dp[i], dp[j] + 1)
            return max(dp)

        cases = [([],), ([5],), ([4, 4, 4],), ([5, 2, 2, 3, 1, 3, 4],)]
        for _ in range(9):
            cases.append(([rng.randint(-5, 10) for _ in range(rng.randint(1, 20))],))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[2:4]]
    else:
        fn = f"min_{dom}_drops_for_strict_order"
        sig = f"def {fn}({param}: list[int]) -> int:"
        doc = (
            f"Return the minimum number of elements that must be deleted from `{param}` so the remaining "
            f"elements form a strictly increasing sequence. Solve in O(n log n) time."
        )
        code = f"""from bisect import bisect_left


def {fn}({param}: list[int]) -> int:
    tails: list[int] = []
    for val in {param}:
        pos = bisect_left(tails, val)
        if pos == len(tails):
            tails.append(val)
        else:
            tails[pos] = val
    return len({param}) - len(tails)
"""
        def oracle(arr: list[int]) -> int:
            if not arr:
                return 0
            dp = [1] * len(arr)
            for i in range(len(arr)):
                for j in range(i):
                    if arr[j] < arr[i]:
                        dp[i] = max(dp[i], dp[j] + 1)
            return len(arr) - max(dp)

        cases = [([],), ([1, 2, 3],), ([3, 2, 1],), ([5, 1, 6, 2, 3, 4],)]
        for _ in range(9):
            cases.append(([rng.randint(-8, 12) for _ in range(rng.randint(1, 20))],))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[2:4]]

    return {
        "family_id": "func_dp_lis_patience",
        "subtopic": "dp_lis",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 21. Monotonic stack: next greater / span / histogram / subarray mins (TRAIN)
# ---------------------------------------------------------------------------

def fam_mono_stack_next_greater_span(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, param = _pick_domain(idx)
    mode = idx % 4
    if mode == 0:
        fn = f"{dom}_next_higher_wait"
        sig = f"def {fn}({param}: list[int]) -> list[int]:"
        doc = (
            f"For each index `i` in `{param}`, return the distance `j - i` to the first index `j > i` "
            f"with `{param}[j] > {param}[i]`, or `0` if no such index exists. Solve in O(n) time."
        )
        code = f"""def {fn}({param}: list[int]) -> list[int]:
    n = len({param})
    ans = [0] * n
    stack: list[int] = []
    for i, val in enumerate({param}):
        while stack and {param}[stack[-1]] < val:
            prev = stack.pop()
            ans[prev] = i - prev
        stack.append(i)
    return ans
"""
        def oracle(arr: list[int]) -> list[int]:
            out = [0] * len(arr)
            for i in range(len(arr)):
                for j in range(i + 1, len(arr)):
                    if arr[j] > arr[i]:
                        out[i] = j - i
                        break
            return out

        cases = [([],), ([5],), ([4, 4, 4],), ([73, 74, 75, 71, 69, 72, 76, 73],)]
        for _ in range(9):
            cases.append(([rng.randint(-10, 20) for _ in range(rng.randint(1, 20))],))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[2:4]]
    elif mode == 1:
        fn = f"{dom}_consecutive_le_span"
        sig = f"def {fn}({param}: list[int]) -> list[int]:"
        doc = (
            f"For each index `i`, compute the maximum count of consecutive indices ending at `i` "
            f"(including `i`) whose values are less than or equal to `{param}[i]`. Solve in O(n) time."
        )
        code = f"""def {fn}({param}: list[int]) -> list[int]:
    ans: list[int] = []
    stack: list[tuple[int, int]] = []
    for val in {param}:
        span = 1
        while stack and stack[-1][0] <= val:
            span += stack.pop()[1]
        stack.append((val, span))
        ans.append(span)
    return ans
"""
        def oracle(arr: list[int]) -> list[int]:
            out = []
            for i in range(len(arr)):
                s = 1
                j = i - 1
                while j >= 0 and arr[j] <= arr[i]:
                    s += 1
                    j -= 1
                out.append(s)
            return out

        cases = [([],), ([5],), ([100, 80, 60, 70, 60, 75, 85],), ([3, 3, 3],)]
        for _ in range(9):
            cases.append(([rng.randint(-5, 15) for _ in range(rng.randint(1, 20))],))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[2:4]]
    elif mode == 2:
        fn = f"largest_{dom}_histogram_block"
        sig = f"def {fn}(heights: list[int]) -> int:"
        doc = (
            f"Given non-negative bar `heights` of unit width, return the maximum area of an axis-aligned "
            f"rectangle fully contained under the histogram. Solve in O(n) time using a monotonic stack."
        )
        code = f"""def {fn}(heights: list[int]) -> int:
    stack: list[int] = []
    best = 0
    for i, h in enumerate(heights + [0]):
        while stack and heights[stack[-1]] > h:
            height = heights[stack.pop()]
            width = i if not stack else i - stack[-1] - 1
            area = height * width
            if area > best:
                best = area
        stack.append(i)
    return best
"""
        def oracle(h: list[int]) -> int:
            best = 0
            for i in range(len(h)):
                mn = h[i]
                for j in range(i, len(h)):
                    mn = min(mn, h[j])
                    best = max(best, mn * (j - i + 1))
            return best

        cases = [([],), ([0, 0],), ([5],), ([2, 1, 5, 6, 2, 3],)]
        for _ in range(9):
            cases.append(([rng.randint(0, 15) for _ in range(rng.randint(1, 20))],))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[2:4]]
    else:
        mod = 10**9 + 7
        fn = f"sum_{dom}_subarray_mins_mod"
        sig = f"def {fn}({param}: list[int]) -> int:"
        doc = (
            f"Return the sum of `min(subarray)` over all non-empty contiguous subarrays of `{param}` "
            f"(non-negative integers), modulo `10**9 + 7`. Solve in O(n) time using a monotonic stack."
        )
        code = f"""def {fn}({param}: list[int]) -> int:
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

        cases = [([],), ([5],), ([3, 1, 2, 4],), ([2, 2, 2],)]
        for _ in range(9):
            cases.append(([rng.randint(0, 20) for _ in range(rng.randint(1, 20))],))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[2:4]]

    return {
        "family_id": "func_mono_stack_next_greater_span",
        "subtopic": "monotonic_stack",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 22. Monotonic deque: sliding extremum & bounded jump DP (TRAIN)
# ---------------------------------------------------------------------------

def fam_mono_deque_window_extremum(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, param = _pick_domain(idx)
    mode = idx % 3
    if mode == 0:
        fn = f"{dom}_window_maxima"
        sig = f"def {fn}({param}: list[int], k: int) -> list[int]:"
        doc = (
            f"Return a list of the maximum value inside every contiguous window of length `k` across "
            f"`{param}`. Return `[]` if `k <= 0` or `k > len({param})`. Solve in O(n) time using a deque."
        )
        code = f"""from collections import deque


def {fn}({param}: list[int], k: int) -> list[int]:
    n = len({param})
    if k <= 0 or k > n:
        return []
    dq: deque[int] = deque()
    out: list[int] = []
    for i, val in enumerate({param}):
        while dq and dq[0] <= i - k:
            dq.popleft()
        while dq and {param}[dq[-1]] <= val:
            dq.pop()
        dq.append(i)
        if i >= k - 1:
            out.append({param}[dq[0]])
    return out
"""
        def oracle(arr: list[int], k: int) -> list[int]:
            if k <= 0 or k > len(arr):
                return []
            return [max(arr[i : i + k]) for i in range(len(arr) - k + 1)]

        cases = [([], 2), ([1, 3, -1, -3, 5, 3, 6, 7], 3), ([5], 1), ([2, 2, 2], 4)]
        for _ in range(9):
            arr = [rng.randint(-15, 15) for _ in range(rng.randint(1, 20))]
            cases.append((arr, rng.randint(1, len(arr) + 1)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[1:3]]
    elif mode == 1:
        fn = f"max_{dom}_bounded_hop_score"
        sig = f"def {fn}({param}: list[int], max_jump: int) -> int:"
        doc = (
            f"Start at index `0` and jump forward by `1 .. max_jump` indices each step until landing on "
            f"`len({param}) - 1`. Collect `{param}[i]` at every visited index (values may be negative). "
            f"Return the maximum total score, or `0` if empty. Solve in O(n) time using a monotonic deque."
        )
        code = f"""from collections import deque


def {fn}({param}: list[int], max_jump: int) -> int:
    n = len({param})
    if n == 0:
        return 0
    dp = [0] * n
    dp[0] = {param}[0]
    dq: deque[int] = deque([0])
    for i in range(1, n):
        while dq and dq[0] < i - max_jump:
            dq.popleft()
        dp[i] = {param}[i] + dp[dq[0]]
        while dq and dp[dq[-1]] <= dp[i]:
            dq.pop()
        dq.append(i)
    return dp[-1]
"""
        def oracle(arr: list[int], k: int) -> int:
            n = len(arr)
            if n == 0:
                return 0
            dp = [-(10**18)] * n
            dp[0] = arr[0]
            for i in range(1, n):
                dp[i] = arr[i] + max(dp[max(0, i - k) : i])
            return dp[-1]

        cases = [([], 2), ([-5], 1), ([1, -1, -2, 4, -7, 3], 2), ([10, -5, -2, 4, 0, 3], 3)]
        for _ in range(9):
            arr = [rng.randint(-12, 12) for _ in range(rng.randint(1, 20))]
            cases.append((arr, rng.randint(1, 5)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[2:4]]
    else:
        fn = f"longest_{dom}_bounded_spread"
        sig = f"def {fn}({param}: list[int], max_spread: int) -> int:"
        doc = (
            f"Return the length of the longest contiguous subarray of `{param}` where "
            f"`max(subarray) - min(subarray) <= max_spread`. Return `0` if empty or `max_spread < 0`. "
            f"Solve in O(n) time using two monotonic deques."
        )
        code = f"""from collections import deque


def {fn}({param}: list[int], max_spread: int) -> int:
    if not {param} or max_spread < 0:
        return 0
    max_dq: deque[int] = deque()
    min_dq: deque[int] = deque()
    left = 0
    best = 0
    for right, val in enumerate({param}):
        while max_dq and {param}[max_dq[-1]] <= val:
            max_dq.pop()
        max_dq.append(right)
        while min_dq and {param}[min_dq[-1]] >= val:
            min_dq.pop()
        min_dq.append(right)
        while {param}[max_dq[0]] - {param}[min_dq[0]] > max_spread:
            left += 1
            if max_dq[0] < left:
                max_dq.popleft()
            if min_dq[0] < left:
                min_dq.popleft()
        best = max(best, right - left + 1)
    return best
"""
        def oracle(arr: list[int], lim: int) -> int:
            if lim < 0:
                return 0
            best = 0
            for i in range(len(arr)):
                lo = hi = arr[i]
                for j in range(i, len(arr)):
                    lo = min(lo, arr[j])
                    hi = max(hi, arr[j])
                    if hi - lo <= lim:
                        best = max(best, j - i + 1)
                    else:
                        break
            return best

        cases = [([], 3), ([5], 0), ([8, 2, 4, 7], 4), ([10, 1, 2, 4, 7, 2], 5)]
        for _ in range(9):
            arr = [rng.randint(-10, 15) for _ in range(rng.randint(1, 20))]
            cases.append((arr, rng.randint(0, 10)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[2:4]]

    return {
        "family_id": "func_mono_deque_window_extremum",
        "subtopic": "monotonic_deque",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 23. Union-Find (DSU): Kruskal MST / redundant edges / threshold (TRAIN)
# ---------------------------------------------------------------------------

def fam_dsu_mst_or_connectivity(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    mode = idx % 3
    if mode == 0:
        fn = f"{dom}_min_spanning_cost"
        sig = f"def {fn}(n: int, edges: list[tuple[int, int, int]]) -> int | None:"
        doc = (
            f"Given `n` nodes `0 .. n - 1` and undirected weighted edges `(u, v, weight)`, return the "
            f"total weight of a minimum spanning tree connecting all `n` nodes, `0` if `n <= 1`, or `None` "
            f"if the graph is disconnected. Implement Kruskal's algorithm with Union-Find."
        )
        code = f"""def {fn}(n: int, edges: list[tuple[int, int, int]]) -> int | None:
    if n <= 1:
        return 0
    parent = list(range(n))
    rank = [0] * n

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    total = 0
    used = 0
    for u, v, w in sorted(edges, key=lambda e: e[2]):
        ru, rv = find(u), find(v)
        if ru != rv:
            if rank[ru] < rank[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            if rank[ru] == rank[rv]:
                rank[ru] += 1
            total += w
            used += 1
            if used == n - 1:
                return total
    return None
"""
        def oracle(n: int, edges: list[tuple[int, int, int]]) -> int | None:
            if n <= 1:
                return 0
            adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
            for u, v, w in edges:
                adj[u].append((w, v))
                adj[v].append((w, u))
            seen = {0}
            pq = list(adj[0])
            heapq.heapify(pq)
            tot = 0
            while pq and len(seen) < n:
                w, v = heapq.heappop(pq)
                if v in seen:
                    continue
                seen.add(v)
                tot += w
                for nw, nxt in adj[v]:
                    if nxt not in seen:
                        heapq.heappush(pq, (nw, nxt))
            return tot if len(seen) == n else None

        cases = [(0, []), (1, []), (3, [(0, 1, 5)]), (4, [(0, 1, 1), (1, 2, 2), (2, 3, 3), (0, 3, 10), (0, 2, 4)])]
        for _ in range(9):
            n = rng.randint(2, 9)
            es = [(rng.randint(0, n - 1), rng.randint(0, n - 1), rng.randint(-5, 20)) for _ in range(rng.randint(1, n * 2))]
            cases.append((n, es))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[2:4]]
    elif mode == 1:
        fn = f"count_{dom}_redundant_links"
        sig = f"def {fn}(n: int, edges: list[tuple[int, int]]) -> int:"
        doc = (
            f"Process undirected edges `(u, v)` on nodes `0 .. n - 1` one by one. An edge is redundant if "
            f"its endpoints are already in the same connected component when processed (including self-loops). "
            f"Return the total count of redundant edges using Union-Find."
        )
        code = f"""def {fn}(n: int, edges: list[tuple[int, int]]) -> int:
    parent = list(range(n))
    size = [1] * n

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    redundant = 0
    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru == rv:
            redundant += 1
        else:
            if size[ru] < size[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            size[ru] += size[rv]
    return redundant
"""
        def oracle(n: int, edges: list[tuple[int, int]]) -> int:
            adj: list[set[int]] = [set() for _ in range(n)]
            red = 0
            for u, v in edges:
                # BFS check if v reachable from u
                seen = {u}
                q = collections.deque([u])
                while q:
                    x = q.popleft()
                    for y in adj[x]:
                        if y not in seen:
                            seen.add(y)
                            q.append(y)
                if v in seen:
                    red += 1
                else:
                    adj[u].add(v)
                    adj[v].add(u)
            return red

        cases = [(0, []), (3, [(0, 0), (0, 1), (1, 2), (0, 2)]), (4, [(0, 1), (2, 3)])]
        for _ in range(9):
            n = rng.randint(1, 10)
            es = [(rng.randint(0, n - 1), rng.randint(0, n - 1)) for _ in range(rng.randint(0, n * 2))]
            cases.append((n, es))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[1:3]]
    else:
        fn = f"{dom}_earliest_full_mesh"
        sig = f"def {fn}(n: int, links: list[tuple[int, int, int]]) -> int:"
        doc = (
            f"Undirected links `(timestamp, u, v)` become active at `timestamp`. Return the earliest "
            f"timestamp at which all `n` nodes `0 .. n - 1` belong to a single connected component, "
            f"`0` if `n <= 1`, or `-1` if they never all connect. Links may be given out of time order."
        )
        code = f"""def {fn}(n: int, links: list[tuple[int, int, int]]) -> int:
    if n <= 1:
        return 0
    parent = list(range(n))
    components = n

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for ts, u, v in sorted(links):
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            components -= 1
            if components == 1:
                return ts
    return -1
"""
        def oracle(n: int, links: list[tuple[int, int, int]]) -> int:
            if n <= 1:
                return 0
            adj: list[list[int]] = [[] for _ in range(n)]
            for ts, u, v in sorted(links):
                adj[u].append(v)
                adj[v].append(u)
                seen = {0}
                st = [0]
                while st:
                    x = st.pop()
                    for y in adj[x]:
                        if y not in seen:
                            seen.add(y)
                            st.append(y)
                if len(seen) == n:
                    return ts
            return -1

        cases = [(1, []), (3, [(10, 0, 1)]), (4, [(5, 0, 1), (2, 2, 3), (8, 1, 2), (4, 0, 1)])]
        for _ in range(9):
            n = rng.randint(2, 9)
            ls = [(rng.randint(1, 50), rng.randint(0, n - 1), rng.randint(0, n - 1)) for _ in range(rng.randint(1, n * 2))]
            cases.append((n, ls))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[1:3]]

    return {
        "family_id": "func_dsu_mst_or_connectivity",
        "subtopic": "union_find",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# 24. String / expression / nested token parsing (TRAIN)
# ---------------------------------------------------------------------------

def fam_parse_expr_or_rle(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    mode = idx % 3
    if mode == 0:
        fn = f"decode_{dom}_nested_pattern"
        sig = f"def {fn}(encoded: str) -> str:"
        doc = (
            f"Decode a nested repetition string where `k[body]` repeats `body` `k` times (`k >= 1`, "
            f"positive decimal integer) and expressions may be arbitrarily nested or concatenated "
            f"(e.g. `'a2[b3[c]]d'` -> `'abcccbcccd'`). Return `''` for empty input."
        )
        code = f"""def {fn}(encoded: str) -> str:
    stack: list[tuple[list[str], int]] = []
    cur: list[str] = []
    num = 0
    for ch in encoded:
        if ch.isdigit():
            num = num * 10 + int(ch)
        elif ch == "[":
            stack.append((cur, num))
            cur = []
            num = 0
        elif ch == "]":
            prev, repeat = stack.pop()
            prev.append("".join(cur) * repeat)
            cur = prev
        else:
            cur.append(ch)
    return "".join(cur)
"""
        def oracle(s: str) -> str:
            pos = 0
            def parse() -> str:
                nonlocal pos
                out: list[str] = []
                while pos < len(s) and s[pos] != "]":
                    if s[pos].isdigit():
                        k = 0
                        while pos < len(s) and s[pos].isdigit():
                            k = k * 10 + int(s[pos])
                            pos += 1
                        pos += 1  # '['
                        inner = parse()
                        pos += 1  # ']'
                        out.append(inner * k)
                    else:
                        out.append(s[pos])
                        pos += 1
                return "".join(out)
            return parse()

        def _gen_enc(depth: int) -> str:
            parts = []
            for _ in range(rng.randint(1, 3)):
                if depth > 0 and rng.random() < 0.55:
                    parts.append(f"{rng.randint(1, 3)}[{_gen_enc(depth - 1)}]")
                else:
                    parts.append("".join(rng.choice("abcxyz") for _ in range(rng.randint(1, 2))))
            return "".join(parts)

        cases = [("",), ("abc",), ("3[a]2[bc]",), ("a2[b3[c]]d",), ("10[x]",)]
        for _ in range(8):
            cases.append((_gen_enc(2),))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[2:4]]
    elif mode == 1:
        fn = f"eval_{dom}_arithmetic"
        sig = f"def {fn}(expr: str) -> int:"
        doc = (
            f"Evaluate an integer arithmetic expression containing non-negative integers, `+`, `-`, `*`, "
            f"parentheses `(` `)`, and optional spaces, respecting standard precedence (`*` before `+`/`-`, "
            f"left-to-right for equal precedence). Do not use `eval`."
        )
        code = f"""def {fn}(expr: str) -> int:
    tokens: list[str] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
        elif ch.isdigit():
            j = i
            while j < n and expr[j].isdigit():
                j += 1
            tokens.append(expr[i:j])
            i = j
        else:
            tokens.append(ch)
            i += 1

    pos = 0

    def parse_expr() -> int:
        nonlocal pos
        val = parse_term()
        while pos < len(tokens) and tokens[pos] in ("+", "-"):
            op = tokens[pos]
            pos += 1
            rhs = parse_term()
            val = val + rhs if op == "+" else val - rhs
        return val

    def parse_term() -> int:
        nonlocal pos
        val = parse_factor()
        while pos < len(tokens) and tokens[pos] == "*":
            pos += 1
            val *= parse_factor()
        return val

    def parse_factor() -> int:
        nonlocal pos
        if tokens[pos] == "(":
            pos += 1
            val = parse_expr()
            pos += 1
            return val
        val = int(tokens[pos])
        pos += 1
        return val

    return parse_expr()
"""
        def oracle(expr: str) -> int:
            # Independent shunting-yard evaluator
            prec = {"+": 1, "-": 1, "*": 2}
            vals: list[int] = []
            ops: list[str] = []
            def apply() -> None:
                b, a = vals.pop(), vals.pop()
                op = ops.pop()
                vals.append(a + b if op == "+" else a - b if op == "-" else a * b)
            i = 0
            while i < len(expr):
                ch = expr[i]
                if ch.isspace():
                    i += 1
                elif ch.isdigit():
                    j = i
                    while j < len(expr) and expr[j].isdigit():
                        j += 1
                    vals.append(int(expr[i:j]))
                    i = j
                elif ch == "(":
                    ops.append(ch)
                    i += 1
                elif ch == ")":
                    while ops[-1] != "(":
                        apply()
                    ops.pop()
                    i += 1
                else:
                    while ops and ops[-1] != "(" and prec[ops[-1]] >= prec[ch]:
                        apply()
                    ops.append(ch)
                    i += 1
            while ops:
                apply()
            return vals[0]

        def _gen_expr(depth: int) -> str:
            if depth == 0 or rng.random() < 0.45:
                return str(rng.randint(0, 12))
            lhs = _gen_expr(depth - 1)
            rhs = _gen_expr(depth - 1)
            op = rng.choice(["+", "-", "*"])
            if rng.random() < 0.5:
                return f"({lhs} {op} {rhs})"
            return f"{lhs} {op} {rhs}"

        cases = [("42",), ("2 + 3 * 4",), ("(2 + 3) * (7 - 4)",), ("10 - 3 - 2",)]
        for _ in range(9):
            cases.append((_gen_expr(2),))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[1:3]]
    else:
        fn = f"parse_{dom}_kv_aggregates"
        sig = f"def {fn}(lines: list[str]) -> dict[str, int]:"
        doc = (
            f"Each line in `lines` may contain whitespace, comments starting with `'#'`, or semicolon-separated "
            f"`key=delta` pairs (whitespace around keys, `'='`, and integer `delta` allowed; empty segments ignored). "
            f"Sum integer deltas per key and return only keys whose final total is non-zero."
        )
        code = f"""def {fn}(lines: list[str]) -> dict[str, int]:
    totals: dict[str, int] = {{}}
    for raw in lines:
        body = raw.split("#", 1)[0].strip()
        if not body:
            continue
        for part in body.split(";"):
            seg = part.strip()
            if not seg or "=" not in seg:
                continue
            k, v = seg.split("=", 1)
            key = k.strip()
            val = int(v.strip())
            totals[key] = totals.get(key, 0) + val
    return {{k: v for k, v in totals.items() if v != 0}}
"""
        def oracle(lines: list[str]) -> dict[str, int]:
            acc: dict[str, int] = collections.defaultdict(int)
            for ln in lines:
                idx_c = ln.find("#")
                if idx_c != -1:
                    ln = ln[:idx_c]
                for tok in ln.split(";"):
                    tok = tok.strip()
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        acc[k.strip()] += int(v.strip())
            return {k: v for k, v in acc.items() if v != 0}

        cases = [
            ([],),
            (["# full comment", "  a = 5 ; b=-2 # note", "a = -5; c = 3;"],),
            (["x=10; y=4", "y = -4 ; x = -3"],),
        ]
        keys = ["cpu", "mem", "io", "net", "disk"]
        for _ in range(9):
            lns = []
            for _ in range(rng.randint(1, 5)):
                segs = [f" {rng.choice(keys)} = {rng.randint(-5, 5)} " for _ in range(rng.randint(1, 3))]
                ln = ";".join(segs)
                if rng.random() < 0.4:
                    ln += " # ignored=99"
                lns.append(ln)
            cases.append((lns,))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[1:3]]

    return {
        "family_id": "func_parse_expr_or_rle",
        "subtopic": "parsing",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ===========================================================================
# VAL-ONLY FAMILIES (4 completely disjoint families x 17 = 68 val rows)
# ===========================================================================

# ---------------------------------------------------------------------------
# VAL 1: 2D Prefix Sums & Submatrix Stats
# ---------------------------------------------------------------------------

def fam_val_prefix_2d_submatrix(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    mode = idx % 3
    if mode == 0:
        fn = f"max_{dom}_subgrid_sum"
        sig = f"def {fn}(matrix: list[list[int]], h: int, w: int) -> int | None:"
        doc = (
            f"Given a rectangular integer `matrix` (values may be negative), return the maximum sum "
            f"of any contiguous `h x w` submatrix, or `None` if `h <= 0`, `w <= 0`, or the matrix is "
            f"smaller than `h x w`. Use 2D prefix sums for O(R * C) time."
        )
        code = f"""def {fn}(matrix: list[list[int]], h: int, w: int) -> int | None:
    if h <= 0 or w <= 0 or not matrix or not matrix[0]:
        return None
    rows, cols = len(matrix), len(matrix[0])
    if h > rows or w > cols:
        return None
    pref = [[0] * (cols + 1) for _ in range(rows + 1)]
    for r in range(rows):
        row_sum = 0
        for c in range(cols):
            row_sum += matrix[r][c]
            pref[r + 1][c + 1] = pref[r][c + 1] + row_sum
    best = -(10**18)
    for r in range(h, rows + 1):
        for c in range(w, cols + 1):
            s = pref[r][c] - pref[r - h][c] - pref[r][c - w] + pref[r - h][c - w]
            if s > best:
                best = s
    return best
"""
        def oracle(mat: list[list[int]], h: int, w: int) -> int | None:
            if h <= 0 or w <= 0 or not mat or not mat[0] or h > len(mat) or w > len(mat[0]):
                return None
            R, C = len(mat), len(mat[0])
            best = -(10**18)
            for r in range(R - h + 1):
                for c in range(C - w + 1):
                    s = sum(mat[rr][cc] for rr in range(r, r + h) for cc in range(c, c + w))
                    best = max(best, s)
            return best

        cases = [([], 1, 1), ([[1, 2]], 2, 1), ([[-3, -1], [-2, -4]], 1, 2), ([[1, -2, 3], [4, 5, -1], [-2, 1, 2]], 2, 2)]
        for _ in range(8):
            R, C = rng.randint(2, 6), rng.randint(2, 6)
            m = [[rng.randint(-10, 10) for _ in range(C)] for _ in range(R)]
            cases.append((m, rng.randint(1, R), rng.randint(1, C)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r}, {c[2]!r})", r) for c, r in tests[2:4]]
    elif mode == 1:
        fn = f"count_{dom}_hot_blocks"
        sig = f"def {fn}(matrix: list[list[int]], h: int, w: int, threshold: int) -> int:"
        doc = (
            f"Return how many contiguous `h x w` submatrices of `matrix` have a sum greater than or equal "
            f"to `threshold`. Return `0` if dimensions are invalid. Solve in O(R * C) time via 2D prefix sums."
        )
        code = f"""def {fn}(matrix: list[list[int]], h: int, w: int, threshold: int) -> int:
    if h <= 0 or w <= 0 or not matrix or not matrix[0]:
        return 0
    rows, cols = len(matrix), len(matrix[0])
    if h > rows or w > cols:
        return 0
    pref = [[0] * (cols + 1) for _ in range(rows + 1)]
    for r in range(rows):
        row_sum = 0
        for c in range(cols):
            row_sum += matrix[r][c]
            pref[r + 1][c + 1] = pref[r][c + 1] + row_sum
    count = 0
    for r in range(h, rows + 1):
        for c in range(w, cols + 1):
            s = pref[r][c] - pref[r - h][c] - pref[r][c - w] + pref[r - h][c - w]
            if s >= threshold:
                count += 1
    return count
"""
        def oracle(mat: list[list[int]], h: int, w: int, th: int) -> int:
            if h <= 0 or w <= 0 or not mat or not mat[0] or h > len(mat) or w > len(mat[0]):
                return 0
            R, C = len(mat), len(mat[0])
            return sum(
                1
                for r in range(R - h + 1)
                for c in range(C - w + 1)
                if sum(mat[rr][cc] for rr in range(r, r + h) for cc in range(c, c + w)) >= th
            )

        cases = [([], 1, 1, 0), ([[2, 3, 1], [1, 4, 2]], 2, 2, 9)]
        for _ in range(9):
            R, C = rng.randint(2, 6), rng.randint(2, 6)
            m = [[rng.randint(-5, 8) for _ in range(C)] for _ in range(R)]
            cases.append((m, rng.randint(1, R), rng.randint(1, C), rng.randint(-5, 15)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r}, {c[2]!r}, {c[3]!r})", r) for c, r in tests[1:3]]
    else:
        fn = f"largest_{dom}_solid_square"
        sig = f"def {fn}(grid: list[list[int]]) -> int:"
        doc = (
            f"Given a binary matrix `grid` of `0`s and `1`s, return the side length of the largest "
            f"square submatrix consisting exclusively of `1`s. Return `0` if none exists. Run in O(R * C) time."
        )
        code = f"""def {fn}(grid: list[list[int]]) -> int:
    if not grid or not grid[0]:
        return 0
    rows, cols = len(grid), len(grid[0])
    dp = [0] * (cols + 1)
    best = 0
    for r in range(rows):
        prev_diag = 0
        for c in range(1, cols + 1):
            temp = dp[c]
            if grid[r][c - 1] == 1:
                dp[c] = 1 + min(dp[c], dp[c - 1], prev_diag)
                if dp[c] > best:
                    best = dp[c]
            else:
                dp[c] = 0
            prev_diag = temp
    return best
"""
        def oracle(g: list[list[int]]) -> int:
            if not g or not g[0]:
                return 0
            R, C = len(g), len(g[0])
            best = 0
            for r in range(R):
                for c in range(C):
                    for s in range(1, min(R - r, C - c) + 1):
                        if all(g[rr][cc] == 1 for rr in range(r, r + s) for cc in range(c, c + s)):
                            best = max(best, s)
                        else:
                            break
            return best

        cases = [([],), ([[0, 0]],), ([[1, 1, 0], [1, 1, 1], [0, 1, 1]],)]
        for _ in range(9):
            R, C = rng.randint(2, 6), rng.randint(2, 6)
            cases.append(([[1 if rng.random() < 0.65 else 0 for _ in range(C)] for _ in range(R)],))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[1:3]]

    return {
        "family_id": "func_val_prefix_2d_submatrix",
        "subtopic": "prefix_2d",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# VAL 2: Binary search on value for k-th pair sum / diff
# ---------------------------------------------------------------------------

def fam_val_bsearch_kth_pair(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    mode = idx % 2
    if mode == 0:
        fn = f"kth_{dom}_pair_sum"
        sig = f"def {fn}(first: list[int], second: list[int], k: int) -> int:"
        doc = (
            f"Given two non-empty integer lists `first` and `second` and a 1-based rank `k` "
            f"(`1 <= k <= len(first) * len(second)`), return the `k`-th smallest sum `a + b` over all "
            f"`a in first`, `b in second`. Solve in O((n + m) log(value_range)) using binary search on value."
        )
        code = f"""def {fn}(first: list[int], second: list[int], k: int) -> int:
    a = sorted(first)
    b = sorted(second)
    lo = a[0] + b[0]
    hi = a[-1] + b[-1]
    while lo < hi:
        mid = (lo + hi) // 2
        count = 0
        j = len(b) - 1
        for x in a:
            while j >= 0 and x + b[j] > mid:
                j -= 1
            count += j + 1
        if count >= k:
            hi = mid
        else:
            lo = mid + 1
    return lo
"""
        def oracle(a: list[int], b: list[int], k: int) -> int:
            return sorted(x + y for x in a for y in b)[k - 1]

        cases = [([1], [2], 1), ([1, 7, 11], [2, 4, 6], 4), ([-5, 0, 2], [-3, 3], 3)]
        for _ in range(9):
            a = [rng.randint(-15, 15) for _ in range(rng.randint(1, 10))]
            b = [rng.randint(-15, 15) for _ in range(rng.randint(1, 10))]
            cases.append((a, b, rng.randint(1, len(a) * len(b))))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r}, {c[2]!r})", r) for c, r in tests[1:3]]
    else:
        fn = f"kth_{dom}_pair_distance"
        sig = f"def {fn}(values: list[int], k: int) -> int:"
        doc = (
            f"Given `values` with `len(values) >= 2`, consider all unordered index pairs `(i, j)` with "
            f"`0 <= i < j < len(values)` and their distances `abs(values[i] - values[j])`. Return the "
            f"`k`-th smallest distance (1-indexed). Solve with sorting + binary search + two pointers."
        )
        code = f"""def {fn}(values: list[int], k: int) -> int:
    arr = sorted(values)
    lo = 0
    hi = arr[-1] - arr[0]
    while lo < hi:
        mid = (lo + hi) // 2
        count = 0
        left = 0
        for right, val in enumerate(arr):
            while val - arr[left] > mid:
                left += 1
            count += right - left
        if count >= k:
            hi = mid
        else:
            lo = mid + 1
    return lo
"""
        def oracle(arr: list[int], k: int) -> int:
            dists = sorted(abs(arr[i] - arr[j]) for i in range(len(arr)) for j in range(i + 1, len(arr)))
            return dists[k - 1]

        cases = [([1, 3, 1], 1), ([1, 6, 1], 3), ([-4, 2, 9, 2], 4)]
        for _ in range(9):
            n = rng.randint(2, 12)
            arr = [rng.randint(-20, 20) for _ in range(n)]
            cases.append((arr, rng.randint(1, n * (n - 1) // 2)))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r}, {c[1]!r})", r) for c, r in tests[1:3]]

    return {
        "family_id": "func_val_bsearch_kth_pair",
        "subtopic": "binary_search_kth",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# VAL 3: Weighted Interval Scheduling DP
# ---------------------------------------------------------------------------

def fam_val_weighted_interval_dp(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    mode = idx % 2
    if mode == 0:
        fn = f"max_{dom}_non_overlap_reward"
        sig = f"def {fn}(jobs: list[tuple[int, int, int]]) -> int:"
        doc = (
            f"Each job `(start, end, reward)` occupies half-open `[start, end)` (`start < end`, `reward >= 0`). "
            f"Two jobs sharing only an endpoint (`end1 == start2`) do NOT overlap. Return the maximum total "
            f"reward from a non-overlapping subset. Solve in O(n log n) using sort + `bisect_right` + DP."
        )
        code = f"""from bisect import bisect_right


def {fn}(jobs: list[tuple[int, int, int]]) -> int:
    if not jobs:
        return 0
    ordered = sorted(jobs, key=lambda item: item[1])
    ends = [item[1] for item in ordered]
    n = len(ordered)
    dp = [0] * (n + 1)
    for i, (start, _end, reward) in enumerate(ordered, 1):
        prev = bisect_right(ends, start, 0, i - 1)
        take = dp[prev] + reward
        dp[i] = dp[i - 1] if dp[i - 1] >= take else take
    return dp[n]
"""
        def oracle(jobs: list[tuple[int, int, int]]) -> int:
            ordered = sorted(jobs)
            n = len(ordered)
            @lru_cache(maxsize=None)
            def rec(i: int, last_end: int) -> int:
                if i == n:
                    return 0
                best = rec(i + 1, last_end)
                if ordered[i][0] >= last_end:
                    best = max(best, ordered[i][2] + rec(i + 1, ordered[i][1]))
                return best
            return rec(0, -(10**9))

        cases = [([],), ([(1, 3, 50), (2, 4, 10), (3, 5, 40), (3, 6, 70)],), ([(0, 5, 10), (0, 5, 15)],)]
        for _ in range(9):
            js = [(a := rng.randint(0, 15), a + rng.randint(1, 7), rng.randint(1, 30)) for _ in range(rng.randint(1, 12))]
            cases.append((js,))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[1:3]]
    else:
        fn = f"min_{dom}_unscheduled_penalty"
        sig = f"def {fn}(jobs: list[tuple[int, int, int]]) -> int:"
        doc = (
            f"Each job `(start, end, penalty)` occupies `[start, end)`. You must choose a non-overlapping "
            f"subset to execute (touching endpoints allowed) and pay `penalty` for every job you skip. "
            f"Return the minimum total skipped penalty in O(n log n) time."
        )
        code = f"""from bisect import bisect_right


def {fn}(jobs: list[tuple[int, int, int]]) -> int:
    if not jobs:
        return 0
    total = sum(p for _, _, p in jobs)
    ordered = sorted(jobs, key=lambda item: item[1])
    ends = [item[1] for item in ordered]
    n = len(ordered)
    dp = [0] * (n + 1)
    for i, (start, _end, pen) in enumerate(ordered, 1):
        prev = bisect_right(ends, start, 0, i - 1)
        take = dp[prev] + pen
        dp[i] = dp[i - 1] if dp[i - 1] >= take else take
    return total - dp[n]
"""
        def oracle(jobs: list[tuple[int, int, int]]) -> int:
            ordered = sorted(jobs)
            n = len(ordered)
            @lru_cache(maxsize=None)
            def rec(i: int, last_end: int) -> int:
                if i == n:
                    return 0
                best = ordered[i][2] + rec(i + 1, last_end)
                if ordered[i][0] >= last_end:
                    best = min(best, rec(i + 1, ordered[i][1]))
                return best
            return rec(0, -(10**9))

        cases = [([],), ([(1, 4, 20), (2, 5, 15), (4, 7, 10)],), ([(0, 3, 5)],)]
        for _ in range(9):
            js = [(a := rng.randint(0, 12), a + rng.randint(1, 6), rng.randint(1, 25)) for _ in range(rng.randint(1, 11))]
            cases.append((js,))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[1:3]]

    return {
        "family_id": "func_val_weighted_interval_dp",
        "subtopic": "weighted_interval_dp",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# VAL 4: Grid spiral / diagonal / mirror laser simulation
# ---------------------------------------------------------------------------

def fam_val_grid_spiral_or_sim(idx: int, rng: random.Random) -> dict[str, Any]:
    dom, _ = _pick_domain(idx)
    mode = idx % 2
    if mode == 0:
        fn = f"{dom}_spiral_scan"
        sig = f"def {fn}(matrix: list[list[int]]) -> list[int]:"
        doc = (
            f"Return all elements of rectangular `matrix` visited in clockwise spiral order starting from "
            f"`(0, 0)` moving right. Return `[]` for an empty matrix."
        )
        code = f"""def {fn}(matrix: list[list[int]]) -> list[int]:
    if not matrix or not matrix[0]:
        return []
    top, bottom = 0, len(matrix) - 1
    left, right = 0, len(matrix[0]) - 1
    out: list[int] = []
    while top <= bottom and left <= right:
        for c in range(left, right + 1):
            out.append(matrix[top][c])
        top += 1
        for r in range(top, bottom + 1):
            out.append(matrix[r][right])
        right -= 1
        if top <= bottom:
            for c in range(right, left - 1, -1):
                out.append(matrix[bottom][c])
            bottom -= 1
        if left <= right:
            for r in range(bottom, top - 1, -1):
                out.append(matrix[r][left])
            left += 1
    return out
"""
        def oracle(mat: list[list[int]]) -> list[int]:
            if not mat or not mat[0]:
                return []
            R, C = len(mat), len(mat[0])
            seen = [[False] * C for _ in range(R)]
            dirs = [(0, 1), (1, 0), (0, -1), (-1, 0)]
            r = c = d = 0
            out = []
            for _ in range(R * C):
                out.append(mat[r][c])
                seen[r][c] = True
                nr, nc = r + dirs[d][0], c + dirs[d][1]
                if not (0 <= nr < R and 0 <= nc < C and not seen[nr][nc]):
                    d = (d + 1) % 4
                    nr, nc = r + dirs[d][0], c + dirs[d][1]
                r, c = nr, nc
            return out

        cases = [([],), ([[7]],), ([[1, 2, 3]],), ([[1], [2], [3]],), ([[1, 2, 3], [4, 5, 6], [7, 8, 9]],)]
        for _ in range(8):
            R, C = rng.randint(1, 5), rng.randint(1, 5)
            cases.append(([[rng.randint(-9, 9) for _ in range(C)] for _ in range(R)],))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[3:5]]
    else:
        fn = f"{dom}_mirror_beam_steps"
        sig = f"def {fn}(grid: list[str]) -> int:"
        doc = (
            f"A beam enters a rectangular chamber `grid` at `(0, 0)` heading RIGHT. Cells are `'.'` (pass straight), "
            f"`'/'` (reflects R<->U, L<->D), or `'\\\\'` (reflects R<->D, L<->U). Count how many cell visits "
            f"(including `(0, 0)`) occur before the beam exits the grid. Return `-1` if the beam enters an "
            f"infinite loop, or `0` if `grid` is empty."
        )
        code = f"""def {fn}(grid: list[str]) -> int:
    if not grid or not grid[0]:
        return 0
    rows, cols = len(grid), len(grid[0])
    # Directions: 0=R, 1=D, 2=L, 3=U
    dr = (0, 1, 0, -1)
    dc = (1, 0, -1, 0)
    slash = (3, 2, 1, 0)
    backslash = (1, 0, 3, 2)
    r, c, d = 0, 0, 0
    seen: set[tuple[int, int, int]] = set()
    steps = 0
    while 0 <= r < rows and 0 <= c < cols:
        state = (r, c, d)
        if state in seen:
            return -1
        seen.add(state)
        steps += 1
        ch = grid[r][c]
        if ch == "/":
            d = slash[d]
        elif ch == "\\\\":
            d = backslash[d]
        r += dr[d]
        c += dc[d]
    return steps
"""
        def oracle(g: list[str]) -> int:
            if not g or not g[0]:
                return 0
            R, C = len(g), len(g[0])
            r, c = 0, 0
            vr, vc = 0, 1
            seen = set()
            steps = 0
            while 0 <= r < R and 0 <= c < C:
                if (r, c, vr, vc) in seen:
                    return -1
                seen.add((r, c, vr, vc))
                steps += 1
                ch = g[r][c]
                if ch == "/":
                    vr, vc = -vc, -vr
                elif ch == "\\":
                    vr, vc = vc, vr
                r += vr
                c += vc
            return steps

        cases = [([],), (["."],), ([".\\", "\\/"],), ([".\\.", "./."],)]
        for _ in range(9):
            R, C = rng.randint(2, 5), rng.randint(2, 5)
            g = ["".join(rng.choices([".", "/", "\\"], weights=[6, 2, 2], k=C)) for _ in range(R)]
            cases.append((g,))
        tests = [(c, oracle(*c)) for c in cases]
        ex = [(f"{fn}({c[0]!r})", r) for c, r in tests[2:4]]

    return {
        "family_id": "func_val_grid_spiral_or_sim",
        "subtopic": "grid_simulation",
        "func_name": fn,
        "user_prompt": _fmt_prompt(sig, doc, ex),
        "solution_code": code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# Family Registries (strictly disjoint Train vs Val!)
# ---------------------------------------------------------------------------

TRAIN_FAMILIES: list[tuple[str, Callable[[int, random.Random], dict[str, Any]]]] = [
    ("func_prefix_mod_subarrays", fam_prefix_mod_subarrays),
    ("func_diff_array_range_peak", fam_diff_array_range_peak),
    ("func_sliding_at_most_k_budget", fam_sliding_at_most_k_budget),
    ("func_sliding_freq_anagram_window", fam_sliding_freq_anagram_window),
    ("func_two_ptr_sorted_pair_triplet", fam_two_ptr_sorted_pair_triplet),
    ("func_two_ptr_container_trap", fam_two_ptr_container_trap),
    ("func_bsearch_partition_capacity", fam_bsearch_partition_capacity),
    ("func_bsearch_rate_or_distance", fam_bsearch_rate_or_distance),
    ("func_bfs_grid_shortest_path", fam_bfs_grid_shortest_path),
    ("func_topo_dag_schedule", fam_topo_dag_schedule),
    ("func_dfs_connected_components_metric", fam_dfs_connected_components_metric),
    ("func_dijkstra_state_graph", fam_dijkstra_state_graph),
    ("func_heap_k_way_merge_or_topk", fam_heap_k_way_merge_or_topk),
    ("func_heap_greedy_scheduler", fam_heap_greedy_scheduler),
    ("func_interval_merge_gaps", fam_interval_merge_gaps),
    ("func_sweepline_max_overlap", fam_sweepline_max_overlap),
    ("func_dp_1d_knapsack_or_coin", fam_dp_1d_knapsack_or_coin),
    ("func_dp_1d_house_jump_state", fam_dp_1d_house_jump_state),
    ("func_dp_2d_grid_path_or_lcs", fam_dp_2d_grid_path_or_lcs),
    ("func_dp_lis_patience", fam_dp_lis_patience),
    ("func_mono_stack_next_greater_span", fam_mono_stack_next_greater_span),
    ("func_mono_deque_window_extremum", fam_mono_deque_window_extremum),
    ("func_dsu_mst_or_connectivity", fam_dsu_mst_or_connectivity),
    ("func_parse_expr_or_rle", fam_parse_expr_or_rle),
]

VAL_FAMILIES: list[tuple[str, Callable[[int, random.Random], dict[str, Any]]]] = [
    ("func_val_prefix_2d_submatrix", fam_val_prefix_2d_submatrix),
    ("func_val_bsearch_kth_pair", fam_val_bsearch_kth_pair),
    ("func_val_weighted_interval_dp", fam_val_weighted_interval_dp),
    ("func_val_grid_spiral_or_sim", fam_val_grid_spiral_or_sim),
]
