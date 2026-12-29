"""Clean-room parameterized stdin/stdout competitive-programming / CLI program families.

20 train-only families x 20 instances = 400 train rows.
4 val-only families x 14 instances = 56 val rows.
Every instance generates a complete standalone Python 3.12 script reading sys.stdin and
writing exact stdout, paired with independent brute-force oracle I/O test suites.
"""

from __future__ import annotations

import bisect
import collections
import heapq
import math
import random
from functools import lru_cache
from typing import Any, Callable

SCENARIOS = [
    ("Orbital Relay", "stations", "packets"),
    ("Cargo Terminal", "docks", "containers"),
    ("Grid Controller", "substations", "loads"),
    ("Packet Broker", "routers", "frames"),
    ("Sensor Array", "probes", "readings"),
    ("Warehouse Hub", "aisles", "crates"),
    ("Compute Cluster", "nodes", "jobs"),
    ("Metro Dispatch", "lines", "trains"),
    ("Pipeline Engine", "stages", "batches"),
    ("Vault Ledger", "accounts", "entries"),
    ("Signal Tower", "channels", "pulses"),
    ("Factory Floor", "bays", "units"),
    ("Cache Ring", "shards", "keys"),
    ("Drone Fleet", "beacons", "routes"),
    ("Harbor Gate", "berths", "vessels"),
    ("Telemetry Bus", "slots", "samples"),
    ("Archive Vault", "sectors", "blocks"),
    ("Build Farm", "targets", "tasks"),
    ("Queue Mesh", "workers", "tickets"),
    ("Fiber Spine", "switches", "links"),
]


def _pick_scene(idx: int) -> tuple[str, str, str]:
    return SCENARIOS[idx % len(SCENARIOS)]


def _fmt_cli_prompt(
    title: str,
    story: str,
    input_fmt: str,
    output_fmt: str,
    constraints: str,
    sample_in: str,
    sample_out: str,
) -> str:
    return (
        f"## {title}\n\n"
        f"{story}\n\n"
        f"### Input Format\n{input_fmt}\n\n"
        f"### Output Format\n{output_fmt}\n\n"
        f"### Constraints\n{constraints}\n\n"
        f"### Sample Input\n```\n{sample_in.strip()}\n```\n\n"
        f"### Sample Output\n```\n{sample_out.strip()}\n```\n"
    )


# ---------------------------------------------------------------------------
# 1. Multi-case prefix range queries (TRAIN)
# ---------------------------------------------------------------------------

def cli_multi_case_prefix_queries(idx: int, rng: random.Random) -> dict[str, Any]:
    title, _, items = _pick_scene(idx)
    mode = idx % 2
    if mode == 0:
        thresh = rng.randint(2, 12)
        story = (
            f"In the {title} system, you are given `T` test cases. Each case provides an array of `N` "
            f"integer {items} and `Q` range queries `[L, R]` (1-indexed, inclusive). For each query, "
            f"output the count of elements in `A[L..R]` that are strictly greater than `{thresh}`."
        )
        inp_fmt = (
            "First line: integer `T` (number of test cases).\n"
            "For each test case:\n"
            "- Line 1: two integers `N Q`\n"
            "- Line 2: `N` space-separated integers `A_1 ... A_N`\n"
            "- Next `Q` lines: two integers `L R` (`1 <= L <= R <= N`)"
        )
        out_fmt = "For each query across all test cases, print one integer on its own line."
        constraints = "`1 <= T <= 100`, `1 <= sum(N), sum(Q) <= 2e5`, `-1e9 <= A_i <= 1e9`."
        code = f"""import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    it = iter(data)
    t = int(next(it))
    out: list[str] = []
    thresh = {thresh}
    for _ in range(t):
        n = int(next(it))
        q = int(next(it))
        pref = [0] * (n + 1)
        for i in range(1, n + 1):
            val = int(next(it))
            pref[i] = pref[i - 1] + (1 if val > thresh else 0)
        for _ in range(q):
            l = int(next(it))
            r = int(next(it))
            out.append(str(pref[r] - pref[l - 1]))
    sys.stdout.write("\\n".join(out) + "\\n")


if __name__ == "__main__":
    solve()
"""
        def oracle_case(arr: list[int], qs: list[tuple[int, int]], th: int = thresh) -> list[int]:
            return [sum(1 for x in arr[l - 1 : r] if x > th) for l, r in qs]
    else:
        story = (
            f"In the {title} analyzer, you are given `T` test cases. Each case provides `N` integer {items} "
            f"and `Q` range queries `[L, R]` (1-indexed, inclusive). For each query, compute the alternating "
            f"signed sum `A[L] - A[L+1] + A[L+2] - ... + (-1)^(R-L) * A[R]`."
        )
        inp_fmt = (
            "First line: integer `T`.\n"
            "For each test case:\n"
            "- Line 1: `N Q`\n"
            "- Line 2: `N` integers `A_1 ... A_N`\n"
            "- Next `Q` lines: `L R` (`1 <= L <= R <= N`)"
        )
        out_fmt = "Print one integer per query on its own line."
        constraints = "`1 <= T <= 100`, `1 <= sum(N), sum(Q) <= 2e5`, `|A_i| <= 1e9`."
        code = """import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    it = iter(data)
    t = int(next(it))
    out: list[str] = []
    for _ in range(t):
        n = int(next(it))
        q = int(next(it))
        pref = [0] * (n + 1)
        for i in range(1, n + 1):
            val = int(next(it))
            pref[i] = pref[i - 1] + (val if (i & 1) else -val)
        for _ in range(q):
            l = int(next(it))
            r = int(next(it))
            raw = pref[r] - pref[l - 1]
            ans = raw if (l & 1) else -raw
            out.append(str(ans))
    sys.stdout.write("\\n".join(out) + "\\n")


if __name__ == "__main__":
    solve()
"""
        def oracle_case(arr: list[int], qs: list[tuple[int, int]]) -> list[int]:
            res = []
            for l, r in qs:
                s = 0
                sign = 1
                for x in arr[l - 1 : r]:
                    s += sign * x
                    sign = -sign
                res.append(s)
            return res

    def make_io(cases_spec: list[tuple[list[int], list[tuple[int, int]]]]) -> tuple[str, str]:
        lines = [str(len(cases_spec))]
        outs: list[str] = []
        for arr, qs in cases_spec:
            lines.append(f"{len(arr)} {len(qs)}")
            lines.append(" ".join(map(str, arr)))
            for l, r in qs:
                lines.append(f"{l} {r}")
            outs.extend(map(str, oracle_case(arr, qs)))
        return "\n".join(lines) + "\n", "\n".join(outs) + "\n"

    s_n = rng.randint(4, 6)
    s_arr = [rng.randint(-4, 18) for _ in range(s_n)]
    s_qs = [(1, s_n), (2, s_n - 1), (s_n // 2, s_n // 2)]
    s_in, s_out = make_io([
        (s_arr, s_qs),
        ([rng.randint(-8, 4), rng.randint(10, 25)], [(1, 2), (2, 2)]),
    ])
    io_tests = [(s_in, s_out)]
    # Boundary & randomized tests
    io_tests.append(make_io([([0], [(1, 1)])]))
    rand_cases = []
    for _ in range(4):
        n = rng.randint(1, 20)
        arr = [rng.randint(-15, 25) for _ in range(n)]
        qs = [(a := rng.randint(1, n), rng.randint(a, n)) for _ in range(rng.randint(1, 8))]
        rand_cases.append((arr, qs))
    io_tests.append(make_io(rand_cases))

    return {
        "family_id": "cli_multi_case_prefix_queries",
        "subtopic": "prefix_queries",
        "user_prompt": _fmt_cli_prompt(f"{title} Range Queries", story, inp_fmt, out_fmt, constraints, s_in, s_out),
        "solution_code": code,
        "io_tests": io_tests,
    }


# ---------------------------------------------------------------------------
# 2. Binary search on answer CLI (TRAIN)
# ---------------------------------------------------------------------------

def cli_binary_search_threshold(idx: int, rng: random.Random) -> dict[str, Any]:
    title, hosts, items = _pick_scene(idx)
    mode = idx % 2
    if mode == 0:
        story = (
            f"For each test case in {title}, you must split `N` sequential {items} of positive integer "
            f"sizes into at most `K` contiguous partitions assigned to {hosts}. Find the minimum possible "
            f"maximum partition sum."
        )
        inp_fmt = (
            "Line 1: `T`.\n"
            "Each test case:\n"
            "- Line 1: `N K`\n"
            "- Line 2: `N` positive integers `A_1 ... A_N`"
        )
        out_fmt = "One integer per test case: the minimum possible maximum partition sum."
        constraints = "`1 <= T <= 50`, `1 <= K <= N <= 1e5`, `1 <= A_i <= 1e9`."
        code = """import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    it = iter(data)
    t = int(next(it))
    out: list[str] = []
    for _ in range(t):
        n = int(next(it))
        k = int(next(it))
        arr = [int(next(it)) for _ in range(n)]
        lo = max(arr)
        hi = sum(arr)
        while lo < hi:
            mid = (lo + hi) // 2
            parts = 1
            cur = 0
            for x in arr:
                if cur + x > mid:
                    parts += 1
                    cur = x
                else:
                    cur += x
            if parts <= k:
                hi = mid
            else:
                lo = mid + 1
        out.append(str(lo))
    sys.stdout.write("\\n".join(out) + "\\n")


if __name__ == "__main__":
    solve()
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
                return min(max(pref[j] - pref[i], dp(j, rem - 1)) for j in range(i + 1, n - rem + 2))
            return dp(0, min(k, n))
    else:
        story = (
            f"In {title}, there are `N` candidate coordinates for {hosts}. You must pick exactly `K` "
            f"distinct indices so that the minimum distance between any two chosen coordinates is maximized."
        )
        inp_fmt = (
            "Line 1: `T`.\n"
            "Each test case:\n"
            "- Line 1: `N K`\n"
            "- Line 2: `N` integer coordinates `X_1 ... X_N` (not necessarily sorted)"
        )
        out_fmt = "One integer per test case: the maximum achievable minimum gap."
        constraints = "`1 <= T <= 50`, `2 <= K <= N <= 1e5`, `0 <= X_i <= 1e9`."
        code = """import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    it = iter(data)
    t = int(next(it))
    out: list[str] = []
    for _ in range(t):
        n = int(next(it))
        k = int(next(it))
        pts = sorted(int(next(it)) for _ in range(n))
        lo = 0
        hi = pts[-1] - pts[0]
        while lo < hi:
            mid = (lo + hi + 1) // 2
            cnt = 1
            last = pts[0]
            for x in pts[1:]:
                if x - last >= mid:
                    cnt += 1
                    last = x
                    if cnt == k:
                        break
            if cnt >= k:
                lo = mid
            else:
                hi = mid - 1
        out.append(str(lo))
    sys.stdout.write("\\n".join(out) + "\\n")


if __name__ == "__main__":
    solve()
"""
        def oracle(arr: list[int], k: int) -> int:
            s = sorted(arr)
            for d in range(s[-1] - s[0], -1, -1):
                cnt = 1
                last = s[0]
                for x in s[1:]:
                    if x - last >= d:
                        cnt += 1
                        last = x
                if cnt >= k:
                    return d
            return 0

    def make_io(cs: list[tuple[list[int], int]]) -> tuple[str, str]:
        lines = [str(len(cs))]
        outs = []
        for arr, k in cs:
            lines.append(f"{len(arr)} {k}")
            lines.append(" ".join(map(str, arr)))
            outs.append(str(oracle(arr, k)))
        return "\n".join(lines) + "\n", "\n".join(outs) + "\n"

    s_in, s_out = make_io([
        ([rng.randint(1, 15) for _ in range(5)], rng.randint(2, 3)),
        ([rng.randint(2, 9)] * 3, 2),
    ])
    io_tests = [(s_in, s_out)]
    io_tests.append(make_io([([7, 7], 2), ([1, 2, 3, 4, 5, 6], 2)]))
    rc = []
    for _ in range(4):
        n = rng.randint(2, 12)
        arr = [rng.randint(1, 30) for _ in range(n)]
        rc.append((arr, rng.randint(2, n)))
    io_tests.append(make_io(rc))

    return {
        "family_id": "cli_binary_search_threshold",
        "subtopic": "binary_search_cli",
        "user_prompt": _fmt_cli_prompt(f"{title} Optimal Allocation", story, inp_fmt, out_fmt, constraints, s_in, s_out),
        "solution_code": code,
        "io_tests": io_tests,
    }


# ---------------------------------------------------------------------------
# 3. Sorting & Greedy Pairing (TRAIN)
# ---------------------------------------------------------------------------

def cli_sorting_greedy_pairing(idx: int, rng: random.Random) -> dict[str, Any]:
    title, hosts, items = _pick_scene(idx)
    mode = idx % 2
    if mode == 0:
        story = (
            f"In {title}, there are `N` requests with required sizes `A_i` and `M` available {hosts} "
            f"with capacities `B_j`. Each host can satisfy at most one request `i` with `A_i <= B_j`. "
            f"Output the maximum number of requests that can be satisfied."
        )
        inp_fmt = (
            "Line 1: `N M`\n"
            "Line 2: `N` integers `A_1 ... A_N`\n"
            "Line 3: `M` integers `B_1 ... B_M`"
        )
        out_fmt = "A single integer: the maximum matched count."
        constraints = "`1 <= N, M <= 2e5`, `1 <= A_i, B_j <= 1e9`."
        code = """import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    n = int(data[0])
    m = int(data[1])
    reqs = sorted(int(x) for x in data[2 : 2 + n])
    caps = sorted(int(x) for x in data[2 + n : 2 + n + m])
    i = 0
    j = 0
    matched = 0
    while i < n and j < m:
        if reqs[i] <= caps[j]:
            matched += 1
            i += 1
            j += 1
        else:
            j += 1
    sys.stdout.write(f"{matched}\\n")


if __name__ == "__main__":
    solve()
"""
        def oracle(a: list[int], b: list[int]) -> int:
            rem = sorted(b)
            cnt = 0
            for req in sorted(a):
                pos = bisect.bisect_left(rem, req)
                if pos < len(rem):
                    rem.pop(pos)
                    cnt += 1
            return cnt

        def make_io(a: list[int], b: list[int]) -> tuple[str, str]:
            inp = f"{len(a)} {len(b)}\n{' '.join(map(str, a))}\n{' '.join(map(str, b))}\n"
            return inp, f"{oracle(a, b)}\n"

        s_in, s_out = make_io(
            [rng.randint(1, 12) for _ in range(4)],
            [rng.randint(1, 12) for _ in range(3)],
        )
        io_tests = [
            (s_in, s_out),
            make_io([10], [5]),
            make_io([3, 3, 3], [3, 3, 3, 3]),
            make_io([rng.randint(1, 20) for _ in range(15)], [rng.randint(1, 20) for _ in range(12)]),
        ]
    else:
        story = (
            f"In {title}, there are `N` {items}, each with `(duration, deadline)`. You process them "
            f"one at a time starting at `t = 0`. If item `i` finishes at `f_i`, its reward is `deadline_i - f_i` "
            f"(which may be negative). Choose an ordering to maximize total reward across all `N` items."
        )
        inp_fmt = "Line 1: `N`\nNext `N` lines: two integers `duration deadline`."
        out_fmt = "One integer: the maximum total reward."
        constraints = "`1 <= N <= 2e5`, `1 <= duration, deadline <= 1e6`."
        code = """import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    n = int(data[0])
    durs: list[int] = []
    deadlines_sum = 0
    idx = 1
    for _ in range(n):
        d = int(data[idx])
        dl = int(data[idx + 1])
        idx += 2
        durs.append(d)
        deadlines_sum += dl
    durs.sort()
    cur = 0
    finish_sum = 0
    for d in durs:
        cur += d
        finish_sum += cur
    sys.stdout.write(f"{deadlines_sum - finish_sum}\\n")


if __name__ == "__main__":
    solve()
"""
        def oracle(pairs: list[tuple[int, int]]) -> int:
            # Shortest processing time first maximizes sum(dl - f)
            t = 0
            tot = 0
            for d, dl in sorted(pairs, key=lambda x: x[0]):
                t += d
                tot += dl - t
            return tot

        def make_io(pairs: list[tuple[int, int]]) -> tuple[str, str]:
            lines = [str(len(pairs))] + [f"{d} {dl}" for d, dl in pairs]
            return "\n".join(lines) + "\n", f"{oracle(pairs)}\n"

        s_in, s_out = make_io([(rng.randint(2, 9), rng.randint(8, 20)) for _ in range(3)])
        io_tests = [
            (s_in, s_out),
            make_io([(5, 2)]),
            make_io([(rng.randint(1, 20), rng.randint(1, 30)) for _ in range(15)]),
        ]

    return {
        "family_id": "cli_sorting_greedy_pairing",
        "subtopic": "greedy_sorting",
        "user_prompt": _fmt_cli_prompt(f"{title} Greedy Matching", story, inp_fmt, out_fmt, constraints, s_in, s_out),
        "solution_code": code,
        "io_tests": io_tests,
    }


# ---------------------------------------------------------------------------
# 4. Sweep-line events CLI (TRAIN)
# ---------------------------------------------------------------------------

def cli_sweepline_events(idx: int, rng: random.Random) -> dict[str, Any]:
    title, _, items = _pick_scene(idx)
    story = (
        f"In {title}, `N` {items} are active during half-open intervals `[L_i, R_i)` with positive load `W_i`. "
        f"Compute two numbers: (1) the peak simultaneous load, and (2) the total length of time during which "
        f"the simultaneous load is at least `K`."
    )
    inp_fmt = "Line 1: `N K`\nNext `N` lines: three integers `L R W` (`L < R`, `W >= 1`)."
    out_fmt = "Print two space-separated integers: `peak_load duration_at_least_K`."
    constraints = "`1 <= N <= 2e5`, `1 <= K <= 1e12`, `-1e9 <= L < R <= 1e9`, `1 <= W <= 1e9`."
    code = """import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    n = int(data[0])
    k = int(data[1])
    deltas: dict[int, int] = {}
    pos = 2
    for _ in range(n):
        l = int(data[pos])
        r = int(data[pos + 1])
        w = int(data[pos + 2])
        pos += 3
        deltas[l] = deltas.get(l, 0) + w
        deltas[r] = deltas.get(r, 0) - w
    times = sorted(deltas)
    cur = 0
    peak = 0
    dur = 0
    for i, ts in enumerate(times):
        if i > 0 and cur >= k:
            dur += ts - times[i - 1]
        cur += deltas[ts]
        if cur > peak:
            peak = cur
    sys.stdout.write(f"{peak} {dur}\\n")


if __name__ == "__main__":
    solve()
"""
    def oracle(evs: list[tuple[int, int, int]], k: int) -> tuple[int, int]:
        pts = sorted({x for l, r, _ in evs for x in (l, r)})
        peak = 0
        dur = 0
        for i in range(len(pts) - 1):
            mid = (pts[i] + pts[i + 1]) / 2.0
            load = sum(w for l, r, w in evs if l < mid < r)
            peak = max(peak, load)
            if load >= k:
                dur += pts[i + 1] - pts[i]
        return peak, dur

    def make_io(evs: list[tuple[int, int, int]], k: int) -> tuple[str, str]:
        lines = [f"{len(evs)} {k}"] + [f"{l} {r} {w}" for l, r, w in evs]
        p, d = oracle(evs, k)
        return "\n".join(lines) + "\n", f"{p} {d}\n"

    s_evs = [(a := rng.randint(0, 6), a + rng.randint(2, 6), rng.randint(1, 6)) for _ in range(3)]
    s_in, s_out = make_io(s_evs, rng.randint(3, 8))
    io_tests = [
        (s_in, s_out),
        make_io([(0, 4, 2), (4, 9, 2)], 2),
        make_io([(a := rng.randint(-10, 15), a + rng.randint(1, 10), rng.randint(1, 8)) for _ in range(15)], rng.randint(2, 12)),
    ]
    return {
        "family_id": "cli_sweepline_events",
        "subtopic": "sweep_line_cli",
        "user_prompt": _fmt_cli_prompt(f"{title} Load Sweep", story, inp_fmt, out_fmt, constraints, s_in, s_out),
        "solution_code": code,
        "io_tests": io_tests,
    }


# ---------------------------------------------------------------------------
# 5. BFS shortest hops CLI (TRAIN)
# ---------------------------------------------------------------------------

def cli_bfs_shortest_hops(idx: int, rng: random.Random) -> dict[str, Any]:
    title, hosts, _ = _pick_scene(idx)
    story = (
        f"In {title}, there is an unweighted undirected network of `N` {hosts} (`1..N`) and `M` links. "
        f"For each test case, compute the shortest hop count from source `S` to target `D`, or `-1` if unreachable."
    )
    inp_fmt = (
        "Line 1: `T`\n"
        "Each test case:\n"
        "- Line 1: `N M S D`\n"
        "- Next `M` lines: `u v` (`1 <= u, v <= N`)"
    )
    out_fmt = "One integer per test case."
    constraints = "`1 <= T <= 50`, `1 <= sum(N), sum(M) <= 2e5`."
    code = """import sys
from collections import deque


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    it = iter(data)
    t = int(next(it))
    out: list[str] = []
    for _ in range(t):
        n = int(next(it))
        m = int(next(it))
        s = int(next(it))
        d = int(next(it))
        adj: list[list[int]] = [[] for _ in range(n + 1)]
        for _ in range(m):
            u = int(next(it))
            v = int(next(it))
            adj[u].append(v)
            adj[v].append(u)
        if s == d:
            out.append("0")
            continue
        dist = [-1] * (n + 1)
        dist[s] = 0
        q: deque[int] = deque([s])
        while q:
            u = q.popleft()
            if u == d:
                break
            du = dist[u] + 1
            for v in adj[u]:
                if dist[v] == -1:
                    dist[v] = du
                    q.append(v)
        out.append(str(dist[d]))
    sys.stdout.write("\\n".join(out) + "\\n")


if __name__ == "__main__":
    solve()
"""
    def oracle(n: int, edges: list[tuple[int, int]], s: int, d: int) -> int:
        dist = [10**9] * (n + 1)
        dist[s] = 0
        for _ in range(n):
            for u, v in edges:
                dist[v] = min(dist[v], dist[u] + 1)
                dist[u] = min(dist[u], dist[v] + 1)
        return -1 if dist[d] >= 10**9 else dist[d]

    def make_io(cs: list[tuple[int, list[tuple[int, int]], int, int]]) -> tuple[str, str]:
        lines = [str(len(cs))]
        outs = []
        for n, es, s, d in cs:
            lines.append(f"{n} {len(es)} {s} {d}")
            for u, v in es:
                lines.append(f"{u} {v}")
            outs.append(str(oracle(n, es, s, d)))
        return "\n".join(lines) + "\n", "\n".join(outs) + "\n"

    s_in, s_out = make_io([
        (5, [(1, 2), (2, 3), (3, 5), (1, 4), (4, 5)], 1, rng.choice([3, 5])),
        (3, [(1, 2)], 1, 3),
    ])
    rc = []
    for _ in range(4):
        n = rng.randint(1, 12)
        es = [(rng.randint(1, n), rng.randint(1, n)) for _ in range(rng.randint(0, n * 2))]
        rc.append((n, es, rng.randint(1, n), rng.randint(1, n)))
    io_tests = [(s_in, s_out), make_io([(1, [], 1, 1)]), make_io(rc)]

    return {
        "family_id": "cli_bfs_shortest_hops",
        "subtopic": "bfs_cli",
        "user_prompt": _fmt_cli_prompt(f"{title} Shortest Hops", story, inp_fmt, out_fmt, constraints, s_in, s_out),
        "solution_code": code,
        "io_tests": io_tests,
    }


# ---------------------------------------------------------------------------
# 6. Dijkstra weighted routing CLI (TRAIN)
# ---------------------------------------------------------------------------

def cli_dijkstra_routing(idx: int, rng: random.Random) -> dict[str, Any]:
    title, hosts, _ = _pick_scene(idx)
    story = (
        f"In {title}, there are `N` directed {hosts} (`1..N`) connected by `M` one-way links `(u, v, w)` "
        f"with non-negative latency `w`. Output the minimum latency from node `1` to every node `1..N` "
        f"(print `-1` for unreachable nodes)."
    )
    inp_fmt = "Line 1: `N M`\nNext `M` lines: `u v w` (`1 <= u, v <= N`, `0 <= w <= 1e9`)."
    out_fmt = "A single line with `N` space-separated integers: distances from node `1` to `1..N`."
    constraints = "`1 <= N <= 1e5`, `0 <= M <= 2e5`."
    code = """import heapq
import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    it = iter(data)
    n = int(next(it))
    m = int(next(it))
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n + 1)]
    for _ in range(m):
        u = int(next(it))
        v = int(next(it))
        w = int(next(it))
        adj[u].append((v, w))
    inf = 10**30
    dist = [inf] * (n + 1)
    dist[1] = 0
    pq: list[tuple[int, int]] = [(0, 1)]
    while pq:
        d, u = heapq.heappop(pq)
        if d != dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    out = [str(-1 if dist[i] >= inf else dist[i]) for i in range(1, n + 1)]
    sys.stdout.write(" ".join(out) + "\\n")


if __name__ == "__main__":
    solve()
"""
    def oracle(n: int, edges: list[tuple[int, int, int]]) -> list[int]:
        inf = 10**18
        dist = [inf] * (n + 1)
        dist[1] = 0
        for _ in range(n):
            for u, v, w in edges:
                if dist[u] + w < dist[v]:
                    dist[v] = dist[u] + w
        return [-1 if dist[i] >= inf else dist[i] for i in range(1, n + 1)]

    def make_io(n: int, edges: list[tuple[int, int, int]]) -> tuple[str, str]:
        lines = [f"{n} {len(edges)}"] + [f"{u} {v} {w}" for u, v, w in edges]
        return "\n".join(lines) + "\n", " ".join(map(str, oracle(n, edges))) + "\n"

    s_in, s_out = make_io(4, [(1, 2, rng.randint(3, 8)), (1, 3, rng.randint(1, 4)), (3, 2, rng.randint(1, 3)), (2, 4, rng.randint(1, 6))])
    n_r = rng.randint(4, 12)
    es_r = [(rng.randint(1, n_r), rng.randint(1, n_r), rng.randint(0, 20)) for _ in range(n_r * 2)]
    io_tests = [(s_in, s_out), make_io(1, []), make_io(3, [(2, 3, 4)]), make_io(n_r, es_r)]

    return {
        "family_id": "cli_dijkstra_routing",
        "subtopic": "dijkstra_cli",
        "user_prompt": _fmt_cli_prompt(f"{title} Latency Routing", story, inp_fmt, out_fmt, constraints, s_in, s_out),
        "solution_code": code,
        "io_tests": io_tests,
    }


# ---------------------------------------------------------------------------
# 7. Topological build order CLI (TRAIN)
# ---------------------------------------------------------------------------

def cli_topo_build_order(idx: int, rng: random.Random) -> dict[str, Any]:
    title, _, items = _pick_scene(idx)
    story = (
        f"In {title}, there are `N` {items} labeled `1..N` and `M` directed dependencies `u v` "
        f"(meaning `u` must complete before `v`). Output the lexicographically smallest valid execution "
        f"order of `1..N`, or `IMPOSSIBLE` if a dependency cycle exists."
    )
    inp_fmt = "Line 1: `N M`\nNext `M` lines: `u v` (`1 <= u, v <= N`)."
    out_fmt = "Space-separated permutation of `1..N`, or `IMPOSSIBLE`."
    constraints = "`1 <= N <= 1e5`, `0 <= M <= 2e5`."
    code = """import heapq
import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    it = iter(data)
    n = int(next(it))
    m = int(next(it))
    edges: set[tuple[int, int]] = set()
    for _ in range(m):
        u = int(next(it))
        v = int(next(it))
        edges.add((u, v))
    adj: list[list[int]] = [[] for _ in range(n + 1)]
    indeg = [0] * (n + 1)
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    pq = [i for i in range(1, n + 1) if indeg[i] == 0]
    heapq.heapify(pq)
    order: list[int] = []
    while pq:
        u = heapq.heappop(pq)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(pq, v)
    if len(order) != n:
        sys.stdout.write("IMPOSSIBLE\\n")
    else:
        sys.stdout.write(" ".join(map(str, order)) + "\\n")


if __name__ == "__main__":
    solve()
"""
    def oracle(n: int, edges: list[tuple[int, int]]) -> str:
        es = set(edges)
        rem = set(range(1, n + 1))
        out = []
        while rem:
            ready = sorted(x for x in rem if all(u not in rem for u, v in es if v == x))
            if not ready:
                return "IMPOSSIBLE"
            p = ready[0]
            out.append(str(p))
            rem.remove(p)
        return " ".join(out)

    def make_io(n: int, es: list[tuple[int, int]]) -> tuple[str, str]:
        lines = [f"{n} {len(es)}"] + [f"{u} {v}" for u, v in es]
        return "\n".join(lines) + "\n", oracle(n, es) + "\n"

    p4 = [1, 2, 3, 4]
    rng.shuffle(p4)
    s_in, s_out = make_io(4, [(p4[0], p4[2]), (p4[1], p4[3]), (p4[2], p4[3])])
    n_r = rng.randint(4, 10)
    perm = list(range(1, n_r + 1))
    rng.shuffle(perm)
    es_dag = [(perm[i], perm[j]) for i in range(n_r) for j in range(i + 1, n_r) if rng.random() < 0.3]
    io_tests = [
        (s_in, s_out),
        make_io(3, [(1, 2), (2, 3), (3, 1)]),
        make_io(1, []),
        make_io(n_r, es_dag),
    ]
    return {
        "family_id": "cli_topo_build_order",
        "subtopic": "topological_cli",
        "user_prompt": _fmt_cli_prompt(f"{title} Execution Order", story, inp_fmt, out_fmt, constraints, s_in, s_out),
        "solution_code": code,
        "io_tests": io_tests,
    }


# ---------------------------------------------------------------------------
# 8. DSU dynamic connectivity CLI (TRAIN)
# ---------------------------------------------------------------------------

def cli_dsu_dynamic_components(idx: int, rng: random.Random) -> dict[str, Any]:
    title, hosts, _ = _pick_scene(idx)
    story = (
        f"Maintain a network of `N` {hosts} (`1..N`) starting with no links. Process `Q` commands:\n"
        f"- `JOIN u v`: connect `u` and `v`.\n"
        f"- `CHECK u v`: print `YES` if `u` and `v` are connected, else `NO`.\n"
        f"- `SIZE u`: print the size of the connected component containing `u`.\n"
        f"- `COUNT`: print the current number of connected components."
    )
    inp_fmt = "Line 1: `N Q`\nNext `Q` lines: one command (`JOIN u v`, `CHECK u v`, `SIZE u`, or `COUNT`)."
    out_fmt = "One output line for each `CHECK`, `SIZE`, and `COUNT` command."
    constraints = "`1 <= N, Q <= 2e5`, `1 <= u, v <= N`."
    code = """import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    it = iter(data)
    n = int(next(it))
    q = int(next(it))
    parent = list(range(n + 1))
    size = [1] * (n + 1)
    comps = n

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    out: list[str] = []
    for _ in range(q):
        cmd = next(it)
        if cmd == "JOIN":
            u = find(int(next(it)))
            v = find(int(next(it)))
            if u != v:
                if size[u] < size[v]:
                    u, v = v, u
                parent[v] = u
                size[u] += size[v]
                comps -= 1
        elif cmd == "CHECK":
            u = find(int(next(it)))
            v = find(int(next(it)))
            out.append("YES" if u == v else "NO")
        elif cmd == "SIZE":
            u = find(int(next(it)))
            out.append(str(size[u]))
        elif cmd == "COUNT":
            out.append(str(comps))
    if out:
        sys.stdout.write("\\n".join(out) + "\\n")


if __name__ == "__main__":
    solve()
"""
    def oracle(n: int, cmds: list[tuple[Any, ...]]) -> list[str]:
        adj: list[set[int]] = [set() for _ in range(n + 1)]
        def comp_of(start: int) -> set[int]:
            seen = {start}
            st = [start]
            while st:
                u = st.pop()
                for v in adj[u]:
                    if v not in seen:
                        seen.add(v)
                        st.append(v)
            return seen
        out = []
        for c in cmds:
            if c[0] == "JOIN":
                adj[c[1]].add(c[2])
                adj[c[2]].add(c[1])
            elif c[0] == "CHECK":
                out.append("YES" if c[2] in comp_of(c[1]) else "NO")
            elif c[0] == "SIZE":
                out.append(str(len(comp_of(c[1]))))
            elif c[0] == "COUNT":
                vis: set[int] = set()
                cnt = 0
                for i in range(1, n + 1):
                    if i not in vis:
                        vis |= comp_of(i)
                        cnt += 1
                out.append(str(cnt))
        return out

    def make_io(n: int, cmds: list[tuple[Any, ...]]) -> tuple[str, str]:
        lines = [f"{n} {len(cmds)}"] + [" ".join(map(str, c)) for c in cmds]
        return "\n".join(lines) + "\n", "\n".join(oracle(n, cmds)) + "\n"

    s_in, s_out = make_io(4, [("COUNT",), ("JOIN", 1, 2), ("JOIN", 2, rng.choice([3, 4])), ("CHECK", 1, 3), ("SIZE", 2), ("COUNT",)])
    n_r = rng.randint(3, 10)
    cmds_r: list[tuple[Any, ...]] = []
    for _ in range(18):
        op = rng.choice(["JOIN", "CHECK", "SIZE", "COUNT"])
        if op in ("JOIN", "CHECK"):
            cmds_r.append((op, rng.randint(1, n_r), rng.randint(1, n_r)))
        elif op == "SIZE":
            cmds_r.append((op, rng.randint(1, n_r)))
        else:
            cmds_r.append((op,))
    cmds_r.append(("COUNT",))
    io_tests = [(s_in, s_out), make_io(n_r, cmds_r)]

    return {
        "family_id": "cli_dsu_dynamic_components",
        "subtopic": "dsu_cli",
        "user_prompt": _fmt_cli_prompt(f"{title} Dynamic Mesh", story, inp_fmt, out_fmt, constraints, s_in, s_out),
        "solution_code": code,
        "io_tests": io_tests,
    }


# ---------------------------------------------------------------------------
# 9. DP Knapsack / Subset Sum CLI (TRAIN)
# ---------------------------------------------------------------------------

def cli_dp_knapsack_budget(idx: int, rng: random.Random) -> dict[str, Any]:
    title, _, items = _pick_scene(idx)
    mode = idx % 2
    if mode == 0:
        story = (
            f"In {title}, you have `N` {items}, each with integer weight `w_i` and value `v_i`, "
            f"and a capacity `W`. Each item may be selected at most once. Output the maximum total value "
            f"with total weight at most `W`."
        )
        inp_fmt = "Line 1: `N W`\nNext `N` lines: `w_i v_i`."
        out_fmt = "A single integer: the maximum value."
        constraints = "`1 <= N <= 500`, `1 <= W <= 20000`, `1 <= w_i <= W`, `0 <= v_i <= 1e9`."
        code = """import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    n = int(data[0])
    cap = int(data[1])
    dp = [0] * (cap + 1)
    pos = 2
    for _ in range(n):
        w = int(data[pos])
        v = int(data[pos + 1])
        pos += 2
        if w > cap:
            continue
        for c in range(cap, w - 1, -1):
            cand = dp[c - w] + v
            if cand > dp[c]:
                dp[c] = cand
    sys.stdout.write(f"{dp[cap]}\\n")


if __name__ == "__main__":
    solve()
"""
        def oracle(its: list[tuple[int, int]], cap: int) -> int:
            @lru_cache(maxsize=None)
            def rec(i: int, rem: int) -> int:
                if i == len(its) or rem <= 0:
                    return 0
                best = rec(i + 1, rem)
                if its[i][0] <= rem:
                    best = max(best, its[i][1] + rec(i + 1, rem - its[i][0]))
                return best
            return rec(0, cap)

        def make_io(its: list[tuple[int, int]], cap: int) -> tuple[str, str]:
            lines = [f"{len(its)} {cap}"] + [f"{w} {v}" for w, v in its]
            return "\n".join(lines) + "\n", f"{oracle(its, cap)}\n"

        s_in, s_out = make_io([(rng.randint(2, 5), rng.randint(3, 10)) for _ in range(3)], rng.randint(5, 9))
        io_tests = [
            (s_in, s_out),
            make_io([(5, 10)], 4),
            make_io([(rng.randint(1, 10), rng.randint(1, 25)) for _ in range(10)], rng.randint(5, 25)),
        ]
    else:
        mod = 10**9 + 7
        story = (
            f"In {title}, there are `N` distinct positive coin denominations `c_1 .. c_N` (unlimited supply). "
            f"Output the number of unordered combinations (order does NOT matter) that sum to `X`, modulo `10^9 + 7`."
        )
        inp_fmt = "Line 1: `N X`\nLine 2: `N` distinct positive integers `c_1 ... c_N`."
        out_fmt = "A single integer: number of combinations modulo `10^9 + 7`."
        constraints = "`1 <= N <= 100`, `0 <= X <= 100000`, `1 <= c_i <= 1e6`."
        code = f"""import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    mod = {mod}
    n = int(data[0])
    target = int(data[1])
    coins = [int(x) for x in data[2 : 2 + n]]
    dp = [0] * (target + 1)
    dp[0] = 1
    for c in coins:
        if c <= target:
            for s in range(c, target + 1):
                dp[s] = (dp[s] + dp[s - c]) % mod
    sys.stdout.write(f"{{dp[target]}}\\n")


if __name__ == "__main__":
    solve()
"""
        def oracle(coins: list[int], target: int) -> int:
            @lru_cache(maxsize=None)
            def rec(i: int, rem: int) -> int:
                if rem == 0:
                    return 1
                if i == len(coins) or rem < 0:
                    return 0
                return (rec(i + 1, rem) + rec(i, rem - coins[i])) % mod
            return rec(0, target)

        def make_io(coins: list[int], target: int) -> tuple[str, str]:
            return f"{len(coins)} {target}\n{' '.join(map(str, coins))}\n", f"{oracle(coins, target)}\n"

        s_cs = sorted(rng.sample(range(1, 8), 3))
        s_in, s_out = make_io(s_cs, rng.randint(6, 12))
        cs_r = sorted(rng.sample(range(1, 12), rng.randint(2, 5)))
        io_tests = [(s_in, s_out), make_io([3, 5], 0), make_io([4, 6], 5), make_io(cs_r, rng.randint(5, 25))]

    return {
        "family_id": "cli_dp_knapsack_budget",
        "subtopic": "dp_knapsack_cli",
        "user_prompt": _fmt_cli_prompt(f"{title} Budget Optimization", story, inp_fmt, out_fmt, constraints, s_in, s_out),
        "solution_code": code,
        "io_tests": io_tests,
    }


# ---------------------------------------------------------------------------
# 10. 1D Sequence DP CLI (TRAIN)
# ---------------------------------------------------------------------------

def cli_dp_sequence_state(idx: int, rng: random.Random) -> dict[str, Any]:
    title, _, items = _pick_scene(idx)
    mode = idx % 2
    if mode == 0:
        story = (
            f"In {title}, for each test case you are given `N` integer {items} (may be negative). "
            f"Find the maximum sum of a non-empty contiguous subarray where you may delete at most ONE "
            f"element from inside the subarray (the remaining subarray must still be non-empty)."
        )
        inp_fmt = "Line 1: `T`\nEach case: Line 1 `N`, Line 2 `N` integers `A_1 ... A_N`."
        out_fmt = "One integer per test case."
        constraints = "`1 <= T <= 100`, `1 <= sum(N) <= 2e5`, `|A_i| <= 1e9`."
        code = """import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    it = iter(data)
    t = int(next(it))
    out: list[str] = []
    for _ in range(t):
        n = int(next(it))
        arr = [int(next(it)) for _ in range(n)]
        no_del = arr[0]
        one_del = -(10**30)
        best = arr[0]
        for x in arr[1:]:
            new_one = max(no_del, one_del + x)
            new_no = max(x, no_del + x)
            no_del, one_del = new_no, new_one
            if no_del > best:
                best = no_del
            if one_del > best:
                best = one_del
        out.append(str(best))
    sys.stdout.write("\\n".join(out) + "\\n")


if __name__ == "__main__":
    solve()
"""
        def oracle(arr: list[int]) -> int:
            best = -(10**18)
            n = len(arr)
            for i in range(n):
                for j in range(i, n):
                    seg = arr[i : j + 1]
                    s = sum(seg)
                    best = max(best, s)
                    if len(seg) >= 2:
                        best = max(best, s - min(seg))
            return best
    else:
        story = (
            f"In {title}, for each test case you are given `N` integer {items}. Select a subsequence "
            f"(not necessarily contiguous) of indices `i_1 < i_2 < ... < i_k` (`k >= 1`) maximizing "
            f"the alternating sum `A[i_1] - A[i_2] + A[i_3] - A[i_4] + ...`."
        )
        inp_fmt = "Line 1: `T`\nEach case: Line 1 `N`, Line 2 `N` integers `A_1 ... A_N`."
        out_fmt = "One integer per test case."
        constraints = "`1 <= T <= 100`, `1 <= sum(N) <= 2e5`, `|A_i| <= 1e9`."
        code = """import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    it = iter(data)
    t = int(next(it))
    out: list[str] = []
    for _ in range(t):
        n = int(next(it))
        arr = [int(next(it)) for _ in range(n)]
        plus = -(10**30)
        minus = -(10**30)
        for x in arr:
            new_plus = max(plus, x, minus + x)
            new_minus = max(minus, plus - x)
            plus, minus = new_plus, new_minus
        out.append(str(max(plus, minus)))
    sys.stdout.write("\\n".join(out) + "\\n")


if __name__ == "__main__":
    solve()
"""
        def oracle(arr: list[int]) -> int:
            n = len(arr)
            @lru_cache(maxsize=None)
            def rec(i: int, next_sign: int, taken: bool) -> int:
                if i == n:
                    return 0 if taken else -(10**18)
                best = rec(i + 1, next_sign, taken)
                best = max(best, next_sign * arr[i] + rec(i + 1, -next_sign, True))
                return best
            return rec(0, 1, False)

    def make_io(arrs: list[list[int]]) -> tuple[str, str]:
        lines = [str(len(arrs))]
        outs = []
        for a in arrs:
            lines.append(str(len(a)))
            lines.append(" ".join(map(str, a)))
            outs.append(str(oracle(a)))
        return "\n".join(lines) + "\n", "\n".join(outs) + "\n"

    s_in, s_out = make_io([[rng.randint(-4, 6) for _ in range(5)], [-rng.randint(1, 6), -rng.randint(1, 4), -rng.randint(2, 7)]])
    rc = [[rng.randint(-12, 12) for _ in range(rng.randint(1, 12))] for _ in range(5)]
    io_tests = [(s_in, s_out), make_io([[-7]]), make_io(rc)]

    return {
        "family_id": "cli_dp_sequence_state",
        "subtopic": "dp_sequence_cli",
        "user_prompt": _fmt_cli_prompt(f"{title} Sequence DP", story, inp_fmt, out_fmt, constraints, s_in, s_out),
        "solution_code": code,
        "io_tests": io_tests,
    }


# ---------------------------------------------------------------------------
# 11. 2D Grid DP paths CLI (TRAIN)
# ---------------------------------------------------------------------------

def cli_dp_grid_paths(idx: int, rng: random.Random) -> dict[str, Any]:
    title, _, _ = _pick_scene(idx)
    mod = 10**9 + 7
    story = (
        f"In {title}, an `R x C` grid contains `'.'` (open) and `'#'` (blocked). Starting at `(1, 1)`, "
        f"you may move only right or down to reach `(R, C)`. Count the number of valid paths modulo `10^9 + 7`."
    )
    inp_fmt = "Line 1: `R C`\nNext `R` lines: a string of length `C` consisting of `'.'` and `'#'`."
    out_fmt = "A single integer: path count modulo `10^9 + 7`."
    constraints = "`1 <= R, C <= 1000`."
    code = f"""import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    mod = {mod}
    rows = int(data[0])
    cols = int(data[1])
    grid = data[2 : 2 + rows]
    dp = [0] * cols
    dp[0] = 0 if grid[0][0] == "#" else 1
    for r in range(rows):
        row = grid[r]
        for c in range(cols):
            if row[c] == "#":
                dp[c] = 0
            elif c > 0:
                dp[c] = (dp[c] + dp[c - 1]) % mod
    sys.stdout.write(f"{{dp[cols - 1]}}\\n")


if __name__ == "__main__":
    solve()
"""
    def oracle(g: list[str]) -> int:
        R, C = len(g), len(g[0])
        @lru_cache(maxsize=None)
        def rec(r: int, c: int) -> int:
            if r >= R or c >= C or g[r][c] == "#":
                return 0
            if r == R - 1 and c == C - 1:
                return 1
            return (rec(r + 1, c) + rec(r, c + 1)) % mod
        return rec(0, 0)

    def make_io(g: list[str]) -> tuple[str, str]:
        return f"{len(g)} {len(g[0])}\n" + "\n".join(g) + "\n", f"{oracle(g)}\n"

    s_g = ["".join("#" if (r, c) == (1, 1) or (r == 0 and c == 2 and idx % 2 == 1) else "." for c in range(3)) for r in range(3)]
    s_in, s_out = make_io(s_g)
    R, C = rng.randint(3, 6), rng.randint(3, 6)
    g_r = ["".join("#" if rng.random() < 0.2 else "." for _ in range(C)) for _ in range(R)]
    io_tests = [(s_in, s_out), make_io(["#"]), make_io(["."]), make_io(g_r)]

    return {
        "family_id": "cli_dp_grid_paths",
        "subtopic": "dp_grid_cli",
        "user_prompt": _fmt_cli_prompt(f"{title} Grid Paths", story, inp_fmt, out_fmt, constraints, s_in, s_out),
        "solution_code": code,
        "io_tests": io_tests,
    }


# ---------------------------------------------------------------------------
# 12. Monotonic Stack CLI (TRAIN)
# ---------------------------------------------------------------------------

def cli_mono_stack_histogram_span(idx: int, rng: random.Random) -> dict[str, Any]:
    title, _, items = _pick_scene(idx)
    mode = idx % 2
    if mode == 0:
        story = (
            f"In {title}, given `N` integer {items} `A_1 ... A_N`, for each position `i` (`1..N`) "
            f"find the nearest index `j < i` such that `A_j < A_i`, or `0` if no such index exists."
        )
        inp_fmt = "Line 1: `N`\nLine 2: `N` integers `A_1 ... A_N`."
        out_fmt = "A single line of `N` space-separated integers."
        constraints = "`1 <= N <= 2e5`, `|A_i| <= 1e9`."
        code = """import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    n = int(data[0])
    arr = [int(x) for x in data[1 : 1 + n]]
    stack: list[int] = []
    ans = [0] * n
    for i, val in enumerate(arr):
        while stack and arr[stack[-1]] >= val:
            stack.pop()
        ans[i] = stack[-1] + 1 if stack else 0
        stack.append(i)
    sys.stdout.write(" ".join(map(str, ans)) + "\\n")


if __name__ == "__main__":
    solve()
"""
        def oracle(arr: list[int]) -> str:
            res = []
            for i, v in enumerate(arr):
                found = 0
                for j in range(i - 1, -1, -1):
                    if arr[j] < v:
                        found = j + 1
                        break
                res.append(str(found))
            return " ".join(res)
    else:
        story = (
            f"In {title}, given `N` non-negative bar heights `H_1 ... H_N` of unit width, compute the "
            f"maximum rectangular area under the histogram."
        )
        inp_fmt = "Line 1: `N`\nLine 2: `N` non-negative integers `H_1 ... H_N`."
        out_fmt = "One integer: the maximum rectangular area."
        constraints = "`1 <= N <= 2e5`, `0 <= H_i <= 1e9`."
        code = """import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    n = int(data[0])
    heights = [int(x) for x in data[1 : 1 + n]]
    stack: list[int] = []
    best = 0
    for i in range(n + 1):
        h = heights[i] if i < n else 0
        while stack and heights[stack[-1]] > h:
            ht = heights[stack.pop()]
            width = i if not stack else i - stack[-1] - 1
            area = ht * width
            if area > best:
                best = area
        stack.append(i)
    sys.stdout.write(f"{best}\\n")


if __name__ == "__main__":
    solve()
"""
        def oracle(arr: list[int]) -> str:
            best = 0
            for i in range(len(arr)):
                mn = arr[i]
                for j in range(i, len(arr)):
                    mn = min(mn, arr[j])
                    best = max(best, mn * (j - i + 1))
            return str(best)

    def make_io(arr: list[int]) -> tuple[str, str]:
        return f"{len(arr)}\n{' '.join(map(str, arr))}\n", oracle(arr) + "\n"

    s_in, s_out = make_io([rng.randint(1, 10) for _ in range(7)])
    io_tests = [
        (s_in, s_out),
        make_io([7]),
        make_io([4, 4, 4, 4]),
        make_io([rng.randint(0, 20) for _ in range(20)]),
    ]
    return {
        "family_id": "cli_mono_stack_histogram_span",
        "subtopic": "monotonic_stack_cli",
        "user_prompt": _fmt_cli_prompt(f"{title} Monotonic Scan", story, inp_fmt, out_fmt, constraints, s_in, s_out),
        "solution_code": code,
        "io_tests": io_tests,
    }


# ---------------------------------------------------------------------------
# 13. Sliding Window Subarray CLI (TRAIN)
# ---------------------------------------------------------------------------

def cli_sliding_window_subarray(idx: int, rng: random.Random) -> dict[str, Any]:
    title, _, items = _pick_scene(idx)
    story = (
        f"In {title}, for each test case you are given `N` integers `A_1 ... A_N` and an integer `K`. "
        f"Count the total number of non-empty contiguous subarrays that contain at most `K` distinct values."
    )
    inp_fmt = "Line 1: `T`\nEach case:\n- Line 1: `N K`\n- Line 2: `N` integers `A_1 ... A_N`"
    out_fmt = "One integer per test case."
    constraints = "`1 <= T <= 50`, `1 <= sum(N) <= 2e5`, `1 <= K <= N`."
    code = """import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    it = iter(data)
    t = int(next(it))
    out: list[str] = []
    for _ in range(t):
        n = int(next(it))
        k = int(next(it))
        arr = [int(next(it)) for _ in range(n)]
        freq: dict[int, int] = {}
        left = 0
        total = 0
        for right, val in enumerate(arr):
            freq[val] = freq.get(val, 0) + 1
            while len(freq) > k:
                lv = arr[left]
                freq[lv] -= 1
                if freq[lv] == 0:
                    del freq[lv]
                left += 1
            total += right - left + 1
        out.append(str(total))
    sys.stdout.write("\\n".join(out) + "\\n")


if __name__ == "__main__":
    solve()
"""
    def oracle(arr: list[int], k: int) -> int:
        ans = 0
        for i in range(len(arr)):
            s: set[int] = set()
            for j in range(i, len(arr)):
                s.add(arr[j])
                if len(s) <= k:
                    ans += 1
                else:
                    break
        return ans

    def make_io(cs: list[tuple[list[int], int]]) -> tuple[str, str]:
        lines = [str(len(cs))]
        outs = []
        for arr, k in cs:
            lines.append(f"{len(arr)} {k}")
            lines.append(" ".join(map(str, arr)))
            outs.append(str(oracle(arr, k)))
        return "\n".join(lines) + "\n", "\n".join(outs) + "\n"

    s_in, s_out = make_io([([rng.randint(1, 4) for _ in range(5)], 2), ([rng.randint(2, 8)] * 3, 1)])
    rc = [([rng.randint(1, 6) for _ in range(rng.randint(1, 15))], rng.randint(1, 4)) for _ in range(4)]
    io_tests = [(s_in, s_out), make_io([([9], 1)]), make_io(rc)]

    return {
        "family_id": "cli_sliding_window_subarray",
        "subtopic": "sliding_window_cli",
        "user_prompt": _fmt_cli_prompt(f"{title} Distinct Subarrays", story, inp_fmt, out_fmt, constraints, s_in, s_out),
        "solution_code": code,
        "io_tests": io_tests,
    }


# ---------------------------------------------------------------------------
# 14. Heap Stream Simulation CLI (TRAIN)
# ---------------------------------------------------------------------------

def cli_heap_stream_simulation(idx: int, rng: random.Random) -> dict[str, Any]:
    title, hosts, items = _pick_scene(idx)
    story = (
        f"In {title}, maintain a priority queue of {items} and process `Q` commands:\n"
        f"- `ADD prio name`: insert item with integer priority `prio` and string `name`.\n"
        f"- `POP`: remove and print the `name` with the highest `prio` (breaking ties by lexicographically "
        f"smallest `name`), or print `EMPTY` if the queue is empty.\n"
        f"- `TOP`: print the same top `name` without removing it (or `EMPTY`)."
    )
    inp_fmt = "Line 1: `Q`\nNext `Q` lines: `ADD prio name`, `POP`, or `TOP`."
    out_fmt = "One output line for each `POP` and `TOP` command."
    constraints = "`1 <= Q <= 2e5`, `|prio| <= 1e9`."
    code = """import heapq
import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    it = iter(data)
    q = int(next(it))
    heap: list[tuple[int, str]] = []
    out: list[str] = []
    for _ in range(q):
        cmd = next(it)
        if cmd == "ADD":
            prio = int(next(it))
            name = next(it)
            heapq.heappush(heap, (-prio, name))
        elif cmd == "POP":
            if heap:
                out.append(heapq.heappop(heap)[1])
            else:
                out.append("EMPTY")
        elif cmd == "TOP":
            out.append(heap[0][1] if heap else "EMPTY")
    if out:
        sys.stdout.write("\\n".join(out) + "\\n")


if __name__ == "__main__":
    solve()
"""
    def oracle(cmds: list[tuple[Any, ...]]) -> list[str]:
        items_list: list[tuple[int, str]] = []
        out = []
        for c in cmds:
            if c[0] == "ADD":
                items_list.append((c[1], c[2]))
            elif c[0] == "TOP":
                if not items_list:
                    out.append("EMPTY")
                else:
                    items_list.sort(key=lambda x: (-x[0], x[1]))
                    out.append(items_list[0][1])
            elif c[0] == "POP":
                if not items_list:
                    out.append("EMPTY")
                else:
                    items_list.sort(key=lambda x: (-x[0], x[1]))
                    out.append(items_list.pop(0)[1])
        return out

    def make_io(cmds: list[tuple[Any, ...]]) -> tuple[str, str]:
        lines = [str(len(cmds))] + [" ".join(map(str, c)) for c in cmds]
        return "\n".join(lines) + "\n", "\n".join(oracle(cmds)) + "\n"

    p_hi = rng.randint(8, 15)
    p_lo = rng.randint(2, 7)
    s_in, s_out = make_io([
        ("POP",), ("ADD", p_hi, "beta"), ("ADD", p_hi, "alpha"), ("ADD", p_lo, "gamma"),
        ("TOP",), ("POP",), ("POP",), ("POP",), ("TOP",),
    ])
    names = ["jobA", "jobB", "jobC", "jobD", "jobE", "jobF"]
    rc: list[tuple[Any, ...]] = []
    for _ in range(20):
        op = rng.choices(["ADD", "POP", "TOP"], weights=[5, 3, 2])[0]
        if op == "ADD":
            rc.append(("ADD", rng.randint(-5, 10), rng.choice(names)))
        else:
            rc.append((op,))
    rc.append(("TOP",))
    io_tests = [(s_in, s_out), make_io(rc)]

    return {
        "family_id": "cli_heap_stream_simulation",
        "subtopic": "heap_cli",
        "user_prompt": _fmt_cli_prompt(f"{title} Priority Queue", story, inp_fmt, out_fmt, constraints, s_in, s_out),
        "solution_code": code,
        "io_tests": io_tests,
    }


# ---------------------------------------------------------------------------
# 15. Coordinate Compression + Fenwick Tree (BIT) CLI (TRAIN)
# ---------------------------------------------------------------------------

def cli_coord_compress_fenwick(idx: int, rng: random.Random) -> dict[str, Any]:
    title, _, items = _pick_scene(idx)
    mode = idx % 2
    if mode == 0:
        story = (
            f"In {title}, given an array of `N` integers `A_1 ... A_N`, count the number of inversions: "
            f"pairs `(i, j)` with `1 <= i < j <= N` and `A_i > A_j`. Values can be arbitrarily large "
            f"or negative, so use coordinate compression + a Fenwick tree (BIT) for O(N log N) time."
        )
        inp_fmt = "Line 1: `N`\nLine 2: `N` integers `A_1 ... A_N`."
        out_fmt = "A single integer: the total inversion count."
        constraints = "`1 <= N <= 2e5`, `|A_i| <= 1e9`."
        code = """import sys
from bisect import bisect_left


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    n = int(data[0])
    arr = [int(x) for x in data[1 : 1 + n]]
    coords = sorted(set(arr))
    m = len(coords)
    bit = [0] * (m + 1)

    def add(idx: int) -> None:
        while idx <= m:
            bit[idx] += 1
            idx += idx & -idx

    def query(idx: int) -> int:
        s = 0
        while idx > 0:
            s += bit[idx]
            idx -= idx & -idx
        return s

    inv = 0
    for seen, val in enumerate(arr):
        rk = bisect_left(coords, val) + 1
        inv += seen - query(rk)
        add(rk)
    sys.stdout.write(f"{inv}\\n")


if __name__ == "__main__":
    solve()
"""
        def oracle(arr: list[int]) -> int:
            return sum(1 for i in range(len(arr)) for j in range(i + 1, len(arr)) if arr[i] > arr[j])

        def make_io(arr: list[int]) -> tuple[str, str]:
            return f"{len(arr)}\n{' '.join(map(str, arr))}\n", f"{oracle(arr)}\n"

        s_in, s_out = make_io([rng.randint(-5, 9) for _ in range(5)])
        io_tests = [
            (s_in, s_out),
            make_io([1, 2, 3, 4]),
            make_io([4, 3, 2, 1]),
            make_io([rng.randint(-1000, 1000) for _ in range(25)]),
        ]
    else:
        story = (
            f"In {title}, maintain an array `A[1..N]` of integers and process `Q` operations:\n"
            f"- `ADD idx delta`: add `delta` to `A[idx]`.\n"
            f"- `SUM l r`: print `A[l] + A[l+1] + ... + A[r]`.\n"
            f"Use a Fenwick tree (Binary Indexed Tree) for O((N + Q) log N) time."
        )
        inp_fmt = "Line 1: `N Q`\nLine 2: `N` integers `A_1 ... A_N`\nNext `Q` lines: `ADD idx delta` or `SUM l r`."
        out_fmt = "One integer per `SUM` query."
        constraints = "`1 <= N, Q <= 2e5`, `1 <= idx, l, r <= N`, `|A_i|, |delta| <= 1e9`."
        code = """import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    it = iter(data)
    n = int(next(it))
    q = int(next(it))
    bit = [0] * (n + 1)

    def add(i: int, d: int) -> None:
        while i <= n:
            bit[i] += d
            i += i & -i

    def pref(i: int) -> int:
        s = 0
        while i > 0:
            s += bit[i]
            i -= i & -i
        return s

    for i in range(1, n + 1):
        add(i, int(next(it)))

    out: list[str] = []
    for _ in range(q):
        op = next(it)
        if op == "ADD":
            idx = int(next(it))
            delta = int(next(it))
            add(idx, delta)
        else:
            l = int(next(it))
            r = int(next(it))
            out.append(str(pref(r) - pref(l - 1)))
    if out:
        sys.stdout.write("\\n".join(out) + "\\n")


if __name__ == "__main__":
    solve()
"""
        def oracle(arr: list[int], ops: list[tuple[Any, ...]]) -> list[int]:
            a = list(arr)
            out = []
            for op in ops:
                if op[0] == "ADD":
                    a[op[1] - 1] += op[2]
                else:
                    out.append(sum(a[op[1] - 1 : op[2]]))
            return out

        def make_io(arr: list[int], ops: list[tuple[Any, ...]]) -> tuple[str, str]:
            lines = [f"{len(arr)} {len(ops)}", " ".join(map(str, arr))] + [" ".join(map(str, o)) for o in ops]
            return "\n".join(lines) + "\n", "\n".join(map(str, oracle(arr, ops))) + "\n"

        s_in, s_out = make_io([rng.randint(1, 8) for _ in range(5)], [("SUM", 2, 4), ("ADD", 3, rng.randint(5, 15)), ("SUM", 1, 5)])
        n_r = rng.randint(4, 15)
        a_r = [rng.randint(-10, 10) for _ in range(n_r)]
        ops_r: list[tuple[Any, ...]] = []
        for _ in range(15):
            if rng.random() < 0.45:
                ops_r.append(("ADD", rng.randint(1, n_r), rng.randint(-10, 10)))
            else:
                l = rng.randint(1, n_r)
                ops_r.append(("SUM", l, rng.randint(l, n_r)))
        ops_r.append(("SUM", 1, n_r))
        io_tests = [(s_in, s_out), make_io(a_r, ops_r)]

    return {
        "family_id": "cli_coord_compress_fenwick",
        "subtopic": "fenwick_cli",
        "user_prompt": _fmt_cli_prompt(f"{title} Fenwick Analytics", story, inp_fmt, out_fmt, constraints, s_in, s_out),
        "solution_code": code,
        "io_tests": io_tests,
    }


# ---------------------------------------------------------------------------
# 16. Tree Diameter / Subtree Sizes CLI (TRAIN)
# ---------------------------------------------------------------------------

def cli_tree_diameter_or_subtree(idx: int, rng: random.Random) -> dict[str, Any]:
    title, hosts, _ = _pick_scene(idx)
    mode = idx % 2
    if mode == 0:
        story = (
            f"In {title}, `N` {hosts} (`1..N`) form an undirected tree with `N - 1` edges. "
            f"Compute the tree's diameter: the maximum distance (in edges) between any two nodes. "
            f"Solve in O(N) time without recursion depth issues."
        )
        inp_fmt = "Line 1: `N`\nNext `N - 1` lines: `u v` (`1 <= u, v <= N`)."
        out_fmt = "A single integer: the diameter of the tree."
        constraints = "`1 <= N <= 2e5`."
        code = """import sys
from collections import deque


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    n = int(data[0])
    if n <= 1:
        sys.stdout.write("0\\n")
        return
    adj: list[list[int]] = [[] for _ in range(n + 1)]
    pos = 1
    for _ in range(n - 1):
        u = int(data[pos])
        v = int(data[pos + 1])
        pos += 2
        adj[u].append(v)
        adj[v].append(u)

    def farthest(start: int) -> tuple[int, int]:
        dist = [-1] * (n + 1)
        dist[start] = 0
        q: deque[int] = deque([start])
        far_node = start
        while q:
            u = q.popleft()
            if dist[u] > dist[far_node]:
                far_node = u
            for v in adj[u]:
                if dist[v] == -1:
                    dist[v] = dist[u] + 1
                    q.append(v)
        return far_node, dist[far_node]

    end1, _ = farthest(1)
    _, diam = farthest(end1)
    sys.stdout.write(f"{diam}\\n")


if __name__ == "__main__":
    solve()
"""
        def oracle(n: int, edges: list[tuple[int, int]]) -> str:
            if n <= 1:
                return "0"
            dist = [[10**9] * (n + 1) for _ in range(n + 1)]
            for i in range(1, n + 1):
                dist[i][i] = 0
            for u, v in edges:
                dist[u][v] = dist[v][u] = 1
            for k in range(1, n + 1):
                for i in range(1, n + 1):
                    for j in range(1, n + 1):
                        if dist[i][k] + dist[k][j] < dist[i][j]:
                            dist[i][j] = dist[i][k] + dist[k][j]
            return str(max(dist[i][j] for i in range(1, n + 1) for j in range(1, n + 1)))
    else:
        story = (
            f"In {title}, a rooted tree on `N` {hosts} (`1..N`, rooted at `1`) has `N - 1` edges. "
            f"Output `N` integers: for each node `i = 1..N`, the number of nodes in its subtree "
            f"(including `i` itself). Use iterative traversal so deep trees never hit Python's recursion limit."
        )
        inp_fmt = "Line 1: `N`\nNext `N - 1` lines: `u v` (`1 <= u, v <= N`)."
        out_fmt = "One line of `N` space-separated integers: subtree sizes for nodes `1..N`."
        constraints = "`1 <= N <= 2e5`."
        code = """import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    n = int(data[0])
    adj: list[list[int]] = [[] for _ in range(n + 1)]
    pos = 1
    for _ in range(n - 1):
        u = int(data[pos])
        v = int(data[pos + 1])
        pos += 2
        adj[u].append(v)
        adj[v].append(u)
    parent = [0] * (n + 1)
    order: list[int] = [1]
    stack = [1]
    parent[1] = -1
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v != parent[u]:
                parent[v] = u
                order.append(v)
                stack.append(v)
    sub = [1] * (n + 1)
    for u in reversed(order):
        p = parent[u]
        if p > 0:
            sub[p] += sub[u]
    sys.stdout.write(" ".join(str(sub[i]) for i in range(1, n + 1)) + "\\n")


if __name__ == "__main__":
    solve()
"""
        def oracle(n: int, edges: list[tuple[int, int]]) -> str:
            adj: list[list[int]] = [[] for _ in range(n + 1)]
            for u, v in edges:
                adj[u].append(v)
                adj[v].append(u)
            sub = [0] * (n + 1)
            def dfs(u: int, p: int) -> int:
                s = 1
                for v in adj[u]:
                    if v != p:
                        s += dfs(v, u)
                sub[u] = s
                return s
            dfs(1, 0)
            return " ".join(str(sub[i]) for i in range(1, n + 1))

    def make_io(n: int, es: list[tuple[int, int]]) -> tuple[str, str]:
        lines = [str(n)] + [f"{u} {v}" for u, v in es]
        return "\n".join(lines) + "\n", oracle(n, es) + "\n"

    s_edges = [(1, 2), (1, 3), (3, 4), (rng.choice([2, 3, 4]), 5)]
    s_in, s_out = make_io(5, s_edges)
    n_r = rng.randint(4, 12)
    es_r = [(rng.randint(1, i - 1), i) for i in range(2, n_r + 1)]
    io_tests = [(s_in, s_out), make_io(1, []), make_io(n_r, es_r)]

    return {
        "family_id": "cli_tree_diameter_or_subtree",
        "subtopic": "tree_cli",
        "user_prompt": _fmt_cli_prompt(f"{title} Tree Analysis", story, inp_fmt, out_fmt, constraints, s_in, s_out),
        "solution_code": code,
        "io_tests": io_tests,
    }


# ---------------------------------------------------------------------------
# 17. String KMP Pattern / Period CLI (TRAIN)
# ---------------------------------------------------------------------------

def cli_string_rolling_or_kmp(idx: int, rng: random.Random) -> dict[str, Any]:
    title, _, _ = _pick_scene(idx)
    mode = idx % 2
    if mode == 0:
        story = (
            f"In {title}, given a text string `S` and a pattern string `P`, count the number of "
            f"(possibly overlapping) occurrences of `P` in `S` in O(|S| + |P|) time using KMP."
        )
        inp_fmt = "Line 1: string `S`\nLine 2: string `P`"
        out_fmt = "One integer: number of occurrences of `P` in `S`."
        constraints = "`1 <= |S|, |P| <= 5e5`, lowercase ASCII letters."
        code = """import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if len(data) < 2:
        return
    text, pat = data[0], data[1]
    m = len(pat)
    pi = [0] * m
    j = 0
    for i in range(1, m):
        while j > 0 and pat[i] != pat[j]:
            j = pi[j - 1]
        if pat[i] == pat[j]:
            j += 1
        pi[i] = j
    count = 0
    j = 0
    for ch in text:
        while j > 0 and ch != pat[j]:
            j = pi[j - 1]
        if ch == pat[j]:
            j += 1
            if j == m:
                count += 1
                j = pi[j - 1]
    sys.stdout.write(f"{count}\\n")


if __name__ == "__main__":
    solve()
"""
        def oracle(s: str, p: str) -> int:
            return sum(1 for i in range(len(s) - len(p) + 1) if s[i : i + len(p)] == p)

        def make_io(s: str, p: str) -> tuple[str, str]:
            return f"{s}\n{p}\n", f"{oracle(s, p)}\n"

        s_pat = "".join(rng.choice("ab") for _ in range(3))
        s_txt = s_pat + s_pat[1:] + s_pat
        s_in, s_out = make_io(s_txt, s_pat)
        alpha = "ab"
        s_r = "".join(rng.choice(alpha) for _ in range(30))
        p_r = "".join(rng.choice(alpha) for _ in range(rng.randint(1, 5)))
        io_tests = [(s_in, s_out), make_io("abc", "abcd"), make_io("aaaaa", "aa"), make_io(s_r, p_r)]
    else:
        story = (
            f"In {title}, for each of `T` strings `S`, find the smallest positive integer `k` (`1 <= k <= |S|`) "
            f"such that `S` is a prefix of `S[:k]` repeated infinitely (i.e., `S[i] == S[i % k]` for all `i`). "
            f"Use the KMP prefix function for O(|S|) time."
        )
        inp_fmt = "Line 1: `T`\nNext `T` lines: one non-empty string `S` per line."
        out_fmt = "One integer per test case: the smallest period length `k`."
        constraints = "`1 <= T <= 100`, `1 <= sum(|S|) <= 5e5`."
        code = """import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    t = int(data[0])
    out: list[str] = []
    for s in data[1 : 1 + t]:
        n = len(s)
        pi = [0] * n
        j = 0
        for i in range(1, n):
            while j > 0 and s[i] != s[j]:
                j = pi[j - 1]
            if s[i] == s[j]:
                j += 1
            pi[i] = j
        out.append(str(n - pi[-1]))
    sys.stdout.write("\\n".join(out) + "\\n")


if __name__ == "__main__":
    solve()
"""
        def oracle(s: str) -> int:
            for k in range(1, len(s) + 1):
                if all(s[i] == s[i % k] for i in range(len(s))):
                    return k
            return len(s)

        def make_io(ss: list[str]) -> tuple[str, str]:
            return f"{len(ss)}\n" + "\n".join(ss) + "\n", "\n".join(str(oracle(x)) for x in ss) + "\n"

        base_u = "".join(rng.choice("abc") for _ in range(3))
        s_in, s_out = make_io([base_u * 2 + base_u[:1], "aaaa", "abcd"])
        alpha = "ab"
        rs = ["".join(rng.choice(alpha) for _ in range(rng.randint(1, 14))) for _ in range(5)]
        io_tests = [(s_in, s_out), make_io(["z"]), make_io(rs)]

    return {
        "family_id": "cli_string_rolling_or_kmp",
        "subtopic": "string_kmp_cli",
        "user_prompt": _fmt_cli_prompt(f"{title} Pattern Scan", story, inp_fmt, out_fmt, constraints, s_in, s_out),
        "solution_code": code,
        "io_tests": io_tests,
    }


# ---------------------------------------------------------------------------
# 18. Number Theory: Sieve / SPF / Modular Power CLI (TRAIN)
# ---------------------------------------------------------------------------

def cli_number_theory_sieve_gcd(idx: int, rng: random.Random) -> dict[str, Any]:
    title, _, _ = _pick_scene(idx)
    mode = idx % 2
    if mode == 0:
        story = (
            f"In {title}, answer `Q` queries `[L, R]` asking how many prime numbers lie in the closed "
            f"interval `[L, R]`. Precompute with a Sieve of Eratosthenes + prefix sum."
        )
        inp_fmt = "Line 1: `Q`\nNext `Q` lines: two integers `L R` (`1 <= L <= R <= 10^6`)."
        out_fmt = "One integer per query."
        constraints = "`1 <= Q <= 2e5`, `1 <= L <= R <= 1e6`."
        code = """import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    q = int(data[0])
    queries: list[tuple[int, int]] = []
    max_r = 1
    pos = 1
    for _ in range(q):
        l = int(data[pos])
        r = int(data[pos + 1])
        pos += 2
        queries.append((l, r))
        if r > max_r:
            max_r = r
    is_prime = bytearray([1]) * (max_r + 1)
    is_prime[0] = 0
    if max_r >= 1:
        is_prime[1] = 0
    p = 2
    while p * p <= max_r:
        if is_prime[p]:
            is_prime[p * p : max_r + 1 : p] = bytearray(len(range(p * p, max_r + 1, p)))
        p += 1
    pref = [0] * (max_r + 1)
    acc = 0
    for i in range(1, max_r + 1):
        acc += is_prime[i]
        pref[i] = acc
    out = [str(pref[r] - pref[l - 1]) for l, r in queries]
    sys.stdout.write("\\n".join(out) + "\\n")


if __name__ == "__main__":
    solve()
"""
        def is_p(n: int) -> bool:
            if n < 2:
                return False
            d = 2
            while d * d <= n:
                if n % d == 0:
                    return False
                d += 1
            return True

        def oracle(qs: list[tuple[int, int]]) -> list[int]:
            return [sum(1 for x in range(l, r + 1) if is_p(x)) for l, r in qs]

        def make_io(qs: list[tuple[int, int]]) -> tuple[str, str]:
            lines = [str(len(qs))] + [f"{l} {r}" for l, r in qs]
            return "\n".join(lines) + "\n", "\n".join(map(str, oracle(qs))) + "\n"

        hi1 = rng.randint(10, 25)
        s_in, s_out = make_io([(1, hi1), (hi1 + 1, hi1 + 15), (1, 1)])
        rq = [(a := rng.randint(1, 120), rng.randint(a, 150)) for _ in range(8)]
        io_tests = [(s_in, s_out), make_io(rq)]
    else:
        story = (
            f"In {title}, for each of `T` queries `(A, B, M)`, compute `(A^B) mod M` (with `0^0 = 1 mod M`). "
            f"Use fast modular exponentiation."
        )
        inp_fmt = "Line 1: `T`\nNext `T` lines: `A B M` (`0 <= A, B <= 10^18`, `1 <= M <= 10^9`)."
        out_fmt = "One integer per query."
        constraints = "`1 <= T <= 1e5`."
        code = """import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    t = int(data[0])
    out: list[str] = []
    pos = 1
    for _ in range(t):
        a = int(data[pos])
        b = int(data[pos + 1])
        m = int(data[pos + 2])
        pos += 3
        out.append(str(pow(a, b, m)))
    sys.stdout.write("\\n".join(out) + "\\n")


if __name__ == "__main__":
    solve()
"""
        def oracle(qs: list[tuple[int, int, int]]) -> list[int]:
            res = []
            for a, b, m in qs:
                ans = 1 % m
                base = a % m
                e = b
                while e > 0:
                    if e & 1:
                        ans = (ans * base) % m
                    base = (base * base) % m
                    e >>= 1
                res.append(ans)
            return res

        def make_io(qs: list[tuple[int, int, int]]) -> tuple[str, str]:
            lines = [str(len(qs))] + [f"{a} {b} {m}" for a, b, m in qs]
            return "\n".join(lines) + "\n", "\n".join(map(str, oracle(qs))) + "\n"

        s_in, s_out = make_io([(rng.randint(2, 7), rng.randint(5, 15), 1000), (0, 0, 7), (5, 3, 1)])
        rq = [(rng.randint(0, 1000), rng.randint(0, 10**9), rng.randint(1, 10000)) for _ in range(8)]
        io_tests = [(s_in, s_out), make_io(rq)]

    return {
        "family_id": "cli_number_theory_sieve_gcd",
        "subtopic": "number_theory_cli",
        "user_prompt": _fmt_cli_prompt(f"{title} Number Theory", story, inp_fmt, out_fmt, constraints, s_in, s_out),
        "solution_code": code,
        "io_tests": io_tests,
    }


# ---------------------------------------------------------------------------
# 19. Two-Pointer Merge / Pair Count CLI (TRAIN)
# ---------------------------------------------------------------------------

def cli_two_ptr_merge_diff(idx: int, rng: random.Random) -> dict[str, Any]:
    title, _, items = _pick_scene(idx)
    story = (
        f"In {title}, given two integer lists `A` (length `N`) and `B` (length `M`) and a tolerance `D >= 0`, "
        f"count the number of index pairs `(i, j)` (`1 <= i <= N`, `1 <= j <= M`) satisfying "
        f"`|A_i - B_j| <= D`. Solve in O((N + M) log(N + M)) time using sorting + two pointers."
    )
    inp_fmt = "Line 1: `N M D`\nLine 2: `N` integers `A_1 ... A_N`\nLine 3: `M` integers `B_1 ... B_M`"
    out_fmt = "A single integer: the count of matching pairs."
    constraints = "`1 <= N, M <= 2e5`, `0 <= D <= 1e9`, `|A_i|, |B_j| <= 1e9`."
    code = """import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    n = int(data[0])
    m = int(data[1])
    d = int(data[2])
    a = sorted(int(x) for x in data[3 : 3 + n])
    b = sorted(int(x) for x in data[3 + n : 3 + n + m])
    lo = 0
    hi = 0
    total = 0
    for x in a:
        while lo < m and b[lo] < x - d:
            lo += 1
        while hi < m and b[hi] <= x + d:
            hi += 1
        total += hi - lo
    sys.stdout.write(f"{total}\\n")


if __name__ == "__main__":
    solve()
"""
    def oracle(a: list[int], b: list[int], d: int) -> int:
        return sum(1 for x in a for y in b if abs(x - y) <= d)

    def make_io(a: list[int], b: list[int], d: int) -> tuple[str, str]:
        inp = f"{len(a)} {len(b)} {d}\n{' '.join(map(str, a))}\n{' '.join(map(str, b))}\n"
        return inp, f"{oracle(a, b, d)}\n"

    s_in, s_out = make_io([rng.randint(0, 12) for _ in range(4)], [rng.randint(0, 12) for _ in range(4)], rng.randint(1, 4))
    io_tests = [
        (s_in, s_out),
        make_io([4, 4], [4, 4, 4], 0),
        make_io([rng.randint(-20, 20) for _ in range(15)], [rng.randint(-20, 20) for _ in range(15)], rng.randint(0, 8)),
    ]
    return {
        "family_id": "cli_two_ptr_merge_diff",
        "subtopic": "two_pointers_cli",
        "user_prompt": _fmt_cli_prompt(f"{title} Proximity Pairs", story, inp_fmt, out_fmt, constraints, s_in, s_out),
        "solution_code": code,
        "io_tests": io_tests,
    }


# ---------------------------------------------------------------------------
# 20. Structured Log / Record Aggregator CLI (TRAIN)
# ---------------------------------------------------------------------------

def cli_matrix_or_log_aggregator(idx: int, rng: random.Random) -> dict[str, Any]:
    title, _, _ = _pick_scene(idx)
    story = (
        f"In {title}, you receive `N` event lines of the form `timestamp key delta` (integer timestamp, "
        f"alphanumeric key, integer delta). Keep only events with `T_start <= timestamp <= T_end`, "
        f"sum `delta` per `key`, and print the top `K` keys ordered by descending total sum "
        f"(breaking ties by ascending lexicographic `key`). Each line should print `key total`."
    )
    inp_fmt = (
        "Line 1: `N K T_start T_end`\n"
        "Next `N` lines: `timestamp key delta`"
    )
    out_fmt = "Up to `K` lines, each formatted as `key total`. If no events fall in the window, print `NONE`."
    constraints = "`1 <= N <= 2e5`, `1 <= K <= 1e5`, `|timestamp|, |delta| <= 1e9`."
    code = """import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    it = iter(data)
    n = int(next(it))
    k = int(next(it))
    t_start = int(next(it))
    t_end = int(next(it))
    totals: dict[str, int] = {}
    for _ in range(n):
        ts = int(next(it))
        key = next(it)
        delta = int(next(it))
        if t_start <= ts <= t_end:
            totals[key] = totals.get(key, 0) + delta
    if not totals:
        sys.stdout.write("NONE\\n")
        return
    ranked = sorted(totals.items(), key=lambda item: (-item[1], item[0]))[:k]
    sys.stdout.write("\\n".join(f"{key} {val}" for key, val in ranked) + "\\n")


if __name__ == "__main__":
    solve()
"""
    def oracle(recs: list[tuple[int, str, int]], k: int, ts0: int, ts1: int) -> str:
        acc: dict[str, int] = collections.defaultdict(int)
        for ts, key, d in recs:
            if ts0 <= ts <= ts1:
                acc[key] += d
        if not acc:
            return "NONE"
        ranked = sorted(acc.items(), key=lambda x: (-x[1], x[0]))[:k]
        return "\n".join(f"{key} {val}" for key, val in ranked)

    def make_io(recs: list[tuple[int, str, int]], k: int, ts0: int, ts1: int) -> tuple[str, str]:
        lines = [f"{len(recs)} {k} {ts0} {ts1}"] + [f"{ts} {key} {d}" for ts, key, d in recs]
        return "\n".join(lines) + "\n", oracle(recs, k, ts0, ts1) + "\n"

    v_tie = rng.randint(4, 12)
    s_in, s_out = make_io([(10, "svcB", v_tie), (12, "svcA", v_tie), (25, "svcC", 99), (15, "svcC", rng.randint(1, 6))], 2, 10, 20)
    keys = ["api", "auth", "db", "edge", "mq"]
    rr = [(rng.randint(0, 30), rng.choice(keys), rng.randint(-10, 15)) for _ in range(18)]
    io_tests = [(s_in, s_out), make_io([(5, "a", 1)], 2, 10, 20), make_io(rr, 3, 5, 22)]

    return {
        "family_id": "cli_matrix_or_log_aggregator",
        "subtopic": "log_aggregator_cli",
        "user_prompt": _fmt_cli_prompt(f"{title} Windowed Rollup", story, inp_fmt, out_fmt, constraints, s_in, s_out),
        "solution_code": code,
        "io_tests": io_tests,
    }


# ===========================================================================
# VAL-ONLY CLI FAMILIES (4 completely disjoint families x 14 = 56 val rows)
# ===========================================================================

# ---------------------------------------------------------------------------
# VAL 1: Bipartite 2-Coloring CLI
# ---------------------------------------------------------------------------

def cli_val_bipartite_coloring(idx: int, rng: random.Random) -> dict[str, Any]:
    title, hosts, _ = _pick_scene(idx)
    story = (
        f"In {title}, an undirected graph has `N` {hosts} (`1..N`) and `M` conflict edges `(u, v)`. "
        f"Determine if the graph is bipartite (2-colorable). If not, print `NO`. If it is bipartite, "
        f"print `YES` followed by the maximum possible number of nodes that can share one color "
        f"(choosing the larger color class independently in each connected component)."
    )
    inp_fmt = "Line 1: `N M`\nNext `M` lines: `u v` (`1 <= u, v <= N`)."
    out_fmt = "Either `NO`, or `YES <max_single_color_count>`."
    constraints = "`1 <= N <= 2e5`, `0 <= M <= 2e5`."
    code = """import sys
from collections import deque


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    n = int(data[0])
    m = int(data[1])
    adj: list[list[int]] = [[] for _ in range(n + 1)]
    pos = 2
    for _ in range(m):
        u = int(data[pos])
        v = int(data[pos + 1])
        pos += 2
        if u == v:
            sys.stdout.write("NO\\n")
            return
        adj[u].append(v)
        adj[v].append(u)
    color = [-1] * (n + 1)
    max_pick = 0
    for start in range(1, n + 1):
        if color[start] != -1:
            continue
        color[start] = 0
        q: deque[int] = deque([start])
        counts = [1, 0]
        while q:
            u = q.popleft()
            nxt_c = 1 - color[u]
            for v in adj[u]:
                if color[v] == -1:
                    color[v] = nxt_c
                    counts[nxt_c] += 1
                    q.append(v)
                elif color[v] != nxt_c:
                    sys.stdout.write("NO\\n")
                    return
        max_pick += counts[0] if counts[0] >= counts[1] else counts[1]
    sys.stdout.write(f"YES {max_pick}\\n")


if __name__ == "__main__":
    solve()
"""
    def oracle(n: int, edges: list[tuple[int, int]]) -> str:
        # Brute force 2-coloring for small n
        adj = [set() for _ in range(n + 1)]
        for u, v in edges:
            if u == v:
                return "NO"
            adj[u].add(v)
            adj[v].add(u)
        col = {}
        tot = 0
        for s in range(1, n + 1):
            if s in col:
                continue
            comp = []
            st = [(s, 0)]
            col[s] = 0
            while st:
                u, c = st.pop()
                comp.append(c)
                for v in adj[u]:
                    if v in col:
                        if col[v] == c:
                            return "NO"
                    else:
                        col[v] = 1 - c
                        st.append((v, 1 - c))
            c0 = comp.count(0)
            tot += max(c0, len(comp) - c0)
        return f"YES {tot}"

    def make_io(n: int, es: list[tuple[int, int]]) -> tuple[str, str]:
        lines = [f"{n} {len(es)}"] + [f"{u} {v}" for u, v in es]
        return "\n".join(lines) + "\n", oracle(n, es) + "\n"

    s_in, s_out = make_io(5, [(1, 2), (2, 3), (4, 5)] + ([(3, 4)] if idx % 2 else []))
    n_r = rng.randint(4, 10)
    # Generate bipartite or odd-cycle test
    side = [rng.randint(0, 1) for _ in range(n_r + 1)]
    es_b = [(u, v) for u in range(1, n_r + 1) for v in range(u + 1, n_r + 1) if side[u] != side[v] and rng.random() < 0.35]
    io_tests = [(s_in, s_out), make_io(3, [(1, 2), (2, 3), (3, 1)]), make_io(n_r, es_b)]

    return {
        "family_id": "cli_val_bipartite_coloring",
        "subtopic": "bipartite_cli",
        "user_prompt": _fmt_cli_prompt(f"{title} Conflict Partition", story, inp_fmt, out_fmt, constraints, s_in, s_out),
        "solution_code": code,
        "io_tests": io_tests,
    }


# ---------------------------------------------------------------------------
# VAL 2: Iterative Segment Tree RMQ CLI
# ---------------------------------------------------------------------------

def cli_val_segtree_rmq(idx: int, rng: random.Random) -> dict[str, Any]:
    title, _, items = _pick_scene(idx)
    story = (
        f"In {title}, maintain an array `A[1..N]` of integer {items} under `Q` operations:\n"
        f"- `SET i v`: set `A[i] = v`.\n"
        f"- `MAX l r`: print `max(A[l..r])` (1-indexed, inclusive).\n"
        f"Use a segment tree for O((N + Q) log N) time."
    )
    inp_fmt = "Line 1: `N Q`\nLine 2: `N` integers `A_1 ... A_N`\nNext `Q` lines: `SET i v` or `MAX l r`."
    out_fmt = "One integer per `MAX` query."
    constraints = "`1 <= N, Q <= 2e5`, `|A_i|, |v| <= 1e9`."
    code = """import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    it = iter(data)
    n = int(next(it))
    q = int(next(it))
    size = 1
    while size < n:
        size <<= 1
    neg_inf = -(10**30)
    tree = [neg_inf] * (2 * size)
    for i in range(n):
        tree[size + i] = int(next(it))
    for i in range(size - 1, 0, -1):
        a, b = tree[2 * i], tree[2 * i + 1]
        tree[i] = a if a >= b else b

    out: list[str] = []
    for _ in range(q):
        op = next(it)
        if op == "SET":
            pos = size + int(next(it)) - 1
            tree[pos] = int(next(it))
            pos >>= 1
            while pos:
                a, b = tree[2 * pos], tree[2 * pos + 1]
                tree[pos] = a if a >= b else b
                pos >>= 1
        else:
            l = size + int(next(it)) - 1
            r = size + int(next(it)) - 1
            res = neg_inf
            while l <= r:
                if l & 1:
                    if tree[l] > res:
                        res = tree[l]
                    l += 1
                if not (r & 1):
                    if tree[r] > res:
                        res = tree[r]
                    r -= 1
                l >>= 1
                r >>= 1
            out.append(str(res))
    if out:
        sys.stdout.write("\\n".join(out) + "\\n")


if __name__ == "__main__":
    solve()
"""
    def oracle(arr: list[int], ops: list[tuple[Any, ...]]) -> list[int]:
        a = list(arr)
        out = []
        for op in ops:
            if op[0] == "SET":
                a[op[1] - 1] = op[2]
            else:
                out.append(max(a[op[1] - 1 : op[2]]))
        return out

    def make_io(arr: list[int], ops: list[tuple[Any, ...]]) -> tuple[str, str]:
        lines = [f"{len(arr)} {len(ops)}", " ".join(map(str, arr))] + [" ".join(map(str, o)) for o in ops]
        return "\n".join(lines) + "\n", "\n".join(map(str, oracle(arr, ops))) + "\n"

    s_in, s_out = make_io([rng.randint(-8, 10) for _ in range(5)], [("MAX", 1, 3), ("SET", 2, rng.randint(10, 20)), ("MAX", 1, 5)])
    n_r = rng.randint(4, 15)
    a_r = [rng.randint(-20, 20) for _ in range(n_r)]
    ops_r: list[tuple[Any, ...]] = []
    for _ in range(15):
        if rng.random() < 0.45:
            ops_r.append(("SET", rng.randint(1, n_r), rng.randint(-25, 25)))
        else:
            l = rng.randint(1, n_r)
            ops_r.append(("MAX", l, rng.randint(l, n_r)))
    ops_r.append(("MAX", 1, n_r))
    io_tests = [(s_in, s_out), make_io(a_r, ops_r)]

    return {
        "family_id": "cli_val_segtree_rmq",
        "subtopic": "segtree_cli",
        "user_prompt": _fmt_cli_prompt(f"{title} Dynamic Range Max", story, inp_fmt, out_fmt, constraints, s_in, s_out),
        "solution_code": code,
        "io_tests": io_tests,
    }


# ---------------------------------------------------------------------------
# VAL 3: Longest Strictly Increasing Subsequence + Count / Min Last CLI
# ---------------------------------------------------------------------------

def cli_val_lis_reconstruction(idx: int, rng: random.Random) -> dict[str, Any]:
    title, _, items = _pick_scene(idx)
    story = (
        f"In {title}, given `T` test cases, each containing an array of `N` integer {items}, "
        f"compute two values for each case: (1) the length `L` of the longest strictly increasing "
        f"subsequence, and (2) the smallest possible ending value of any strictly increasing subsequence "
        f"of length `L`. Solve in O(N log N) time."
    )
    inp_fmt = "Line 1: `T`\nEach case: Line 1 `N`, Line 2 `N` integers `A_1 ... A_N`."
    out_fmt = "For each test case, print `L min_last_value`."
    constraints = "`1 <= T <= 50`, `1 <= sum(N) <= 2e5`, `|A_i| <= 1e9`."
    code = """import sys
from bisect import bisect_left


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    it = iter(data)
    t = int(next(it))
    out: list[str] = []
    for _ in range(t):
        n = int(next(it))
        tails: list[int] = []
        for _ in range(n):
            val = int(next(it))
            pos = bisect_left(tails, val)
            if pos == len(tails):
                tails.append(val)
            else:
                tails[pos] = val
        out.append(f"{len(tails)} {tails[-1]}")
    sys.stdout.write("\\n".join(out) + "\\n")


if __name__ == "__main__":
    solve()
"""
    def oracle(arr: list[int]) -> tuple[int, int]:
        n = len(arr)
        dp = [1] * n
        for i in range(n):
            for j in range(i):
                if arr[j] < arr[i]:
                    dp[i] = max(dp[i], dp[j] + 1)
        best_l = max(dp)
        min_end = min(arr[i] for i in range(n) if dp[i] == best_l)
        return best_l, min_end

    def make_io(arrs: list[list[int]]) -> tuple[str, str]:
        lines = [str(len(arrs))]
        outs = []
        for a in arrs:
            lines.append(str(len(a)))
            lines.append(" ".join(map(str, a)))
            l, e = oracle(a)
            outs.append(f"{l} {e}")
        return "\n".join(lines) + "\n", "\n".join(outs) + "\n"

    s_in, s_out = make_io([[rng.randint(1, 10) for _ in range(6)], [rng.randint(2, 7)] * 3])
    rc = [[rng.randint(-15, 15) for _ in range(rng.randint(1, 16))] for _ in range(4)]
    io_tests = [(s_in, s_out), make_io([[-8]]), make_io(rc)]

    return {
        "family_id": "cli_val_lis_reconstruction",
        "subtopic": "lis_cli",
        "user_prompt": _fmt_cli_prompt(f"{title} Increasing Chain", story, inp_fmt, out_fmt, constraints, s_in, s_out),
        "solution_code": code,
        "io_tests": io_tests,
    }


# ---------------------------------------------------------------------------
# VAL 4: Minimum Interval Cover Greedy CLI
# ---------------------------------------------------------------------------

def cli_val_interval_cover_greedy(idx: int, rng: random.Random) -> dict[str, Any]:
    title, _, items = _pick_scene(idx)
    story = (
        f"In {title}, you must completely cover a continuous target span `[L, R]` (`L < R`) using "
        f"the minimum number of candidate {items} `[a_i, b_i]`. Segments may overlap and need only "
        f"touch (`b_i >= next_start`) to continue coverage. Print the minimum segment count, or `-1` if impossible."
    )
    inp_fmt = "Line 1: `N L R`\nNext `N` lines: `a_i b_i` (`a_i <= b_i`)."
    out_fmt = "One integer: minimum segments required, or `-1`."
    constraints = "`1 <= N <= 2e5`, `-1e9 <= L < R <= 1e9`, `-1e9 <= a_i <= b_i <= 1e9`."
    code = """import sys


def solve() -> None:
    data = sys.stdin.read().split()
    if not data:
        return
    n = int(data[0])
    target_l = int(data[1])
    target_r = int(data[2])
    segs: list[tuple[int, int]] = []
    pos = 3
    for _ in range(n):
        a = int(data[pos])
        b = int(data[pos + 1])
        pos += 2
        if b > target_l and a < target_r:
            segs.append((a, b))
    segs.sort()
    cur = target_l
    idx = 0
    used = 0
    m = len(segs)
    while cur < target_r:
        farthest = cur
        while idx < m and segs[idx][0] <= cur:
            if segs[idx][1] > farthest:
                farthest = segs[idx][1]
            idx += 1
        if farthest == cur:
            sys.stdout.write("-1\\n")
            return
        cur = farthest
        used += 1
    sys.stdout.write(f"{used}\\n")


if __name__ == "__main__":
    solve()
"""
    def oracle(segs: list[tuple[int, int]], L: int, R: int) -> int:
        # DP on compressed coordinates in [L, R]
        pts = sorted({L, R} | {max(L, min(R, x)) for a, b in segs for x in (a, b)})
        pos_map = {v: i for i, v in enumerate(pts)}
        m = len(pts)
        inf = 10**9
        dp = [inf] * m
        dp[0] = 0
        for i in range(m - 1):
            if dp[i] >= inf:
                continue
            x = pts[i]
            for a, b in segs:
                if a <= x < b:
                    j = pos_map[min(R, b)]
                    if dp[i] + 1 < dp[j]:
                        dp[j] = dp[i] + 1
        return -1 if dp[-1] >= inf else dp[-1]

    def make_io(segs: list[tuple[int, int]], L: int, R: int) -> tuple[str, str]:
        lines = [f"{len(segs)} {L} {R}"] + [f"{a} {b}" for a, b in segs]
        return "\n".join(lines) + "\n", f"{oracle(segs, L, R)}\n"

    mid_pt = rng.randint(3, 6)
    s_in, s_out = make_io([(0, mid_pt), (2, mid_pt + 3), (mid_pt, 10), (mid_pt + 3, 10)], 0, 10)
    rs = [(a := rng.randint(-5, 15), a + rng.randint(1, 10)) for _ in range(12)]
    io_tests = [(s_in, s_out), make_io([(0, 3), (5, 10)], 0, 10), make_io(rs, 0, 15)]

    return {
        "family_id": "cli_val_interval_cover_greedy",
        "subtopic": "interval_cover_cli",
        "user_prompt": _fmt_cli_prompt(f"{title} Span Coverage", story, inp_fmt, out_fmt, constraints, s_in, s_out),
        "solution_code": code,
        "io_tests": io_tests,
    }


# ---------------------------------------------------------------------------
# Family Registries (strictly disjoint Train vs Val!)
# ---------------------------------------------------------------------------

TRAIN_FAMILIES: list[tuple[str, Callable[[int, random.Random], dict[str, Any]]]] = [
    ("cli_multi_case_prefix_queries", cli_multi_case_prefix_queries),
    ("cli_binary_search_threshold", cli_binary_search_threshold),
    ("cli_sorting_greedy_pairing", cli_sorting_greedy_pairing),
    ("cli_sweepline_events", cli_sweepline_events),
    ("cli_bfs_shortest_hops", cli_bfs_shortest_hops),
    ("cli_dijkstra_routing", cli_dijkstra_routing),
    ("cli_topo_build_order", cli_topo_build_order),
    ("cli_dsu_dynamic_components", cli_dsu_dynamic_components),
    ("cli_dp_knapsack_budget", cli_dp_knapsack_budget),
    ("cli_dp_sequence_state", cli_dp_sequence_state),
    ("cli_dp_grid_paths", cli_dp_grid_paths),
    ("cli_mono_stack_histogram_span", cli_mono_stack_histogram_span),
    ("cli_sliding_window_subarray", cli_sliding_window_subarray),
    ("cli_heap_stream_simulation", cli_heap_stream_simulation),
    ("cli_coord_compress_fenwick", cli_coord_compress_fenwick),
    ("cli_tree_diameter_or_subtree", cli_tree_diameter_or_subtree),
    ("cli_string_rolling_or_kmp", cli_string_rolling_or_kmp),
    ("cli_number_theory_sieve_gcd", cli_number_theory_sieve_gcd),
    ("cli_two_ptr_merge_diff", cli_two_ptr_merge_diff),
    ("cli_matrix_or_log_aggregator", cli_matrix_or_log_aggregator),
]

VAL_FAMILIES: list[tuple[str, Callable[[int, random.Random], dict[str, Any]]]] = [
    ("cli_val_bipartite_coloring", cli_val_bipartite_coloring),
    ("cli_val_segtree_rmq", cli_val_segtree_rmq),
    ("cli_val_lis_reconstruction", cli_val_lis_reconstruction),
    ("cli_val_interval_cover_greedy", cli_val_interval_cover_greedy),
]
