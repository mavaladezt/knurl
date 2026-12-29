"""Advanced algorithm contracts with independent, exhaustive small-instance oracles."""

from itertools import combinations, pairwise, product
from random import Random
from textwrap import indent


def _cases():
    yield from (
        [],
        [0],
        [-5],
        [2, 2],
        [-6, 9],
        [4] * 7,
        [0, 3, -3, 4, 1, 1, 0, -3],
        list(range(-4, 5)),
    )
    rng = Random(7623)
    for n in range(2, 10):
        yield [rng.randrange(-8, 9) for _ in range(n)]


def _task(name, spec, body, oracle, bound=100):
    signature = f"long long {name}(const std::vector<int>& a)"
    prompt = (
        f"Implement {signature}. {spec} Entries are in [-100,100], "
        f"0 <= size <= {bound}. Use zero-based indexing."
    )
    header = (
        """#pragma once
#include <algorithm>
#include <cstdlib>
#include <map>
#include <vector>

inline """
        + signature
        + " {\n"
        + indent(body.strip(), "    ")
        + "\n}"
    )
    if "std::map" not in body:
        header = header.replace("#include <map>\n", "")
    tests = []
    for a in _cases():
        args = ", ".join(map(str, a))
        tests.append(f"assert(({name}({{{args}}}) == {oracle(a)}LL));")
    return name, prompt, header, "\n".join(tests)


# A sparse directed edge relation combined with a strictly positive transit cost.
def _networks():
    links = [
        ("a[i] < a[j]", lambda x, y: x < y),
        ("std::abs(a[i] - a[j]) <= 4", lambda x, y: abs(x - y) <= 4),
        ("a[i] + a[j] >= 1", lambda x, y: x + y >= 1),
        ("(a[i] - a[j]) % 3 != 0", lambda x, y: (x - y) % 3 != 0),
    ]
    fares = [
        ("1", lambda x, y: 1),
        ("1 + std::abs(a[j])", lambda x, y: 1 + abs(y)),
        ("1 + (a[i] - a[j]) * (a[i] - a[j])", lambda x, y: 1 + (x - y) ** 2),
    ]
    metrics = [
        (
            "commute",
            (
                "Sum minimum round-trip costs over unordered pairs of distinct "
                "vertices with routes both ways."
            ),
            """for (int i = 0; i < n; ++i)
    for (int j = 0; j < i; ++j)
        if (d[i][j] < inf && d[j][i] < inf)
            result += d[i][j] + d[j][i];""",
            lambda d: sum(
                row[j] + d[j][i]
                for i, row in enumerate(d)
                for j in range(i)
                if max(row[j], d[j][i]) < 10**8
            ),
        ),
        (
            "remoteness",
            (
                "For each source find the maximum finite shortest-path "
                "distance. Sum those maxima. A vertex reaches itself at cost zero."
            ),
            """for (const auto& row : d) {
    int far = 0;
    for (int cost : row)
        if (cost < inf) far = std::max(far, cost);
    result += far;
}""",
            lambda d: sum(max(x for x in row if x < 10**8) for row in d),
        ),
        (
            "transfers",
            (
                "Count ordered pairs of distinct vertices where a route exists "
                "and every cheapest route needs at least two edges."
            ),
            """for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
        if (i != j && d[i][j] < direct[i][j]) ++result;""",
            None,
        ),
        (
            "dispatch",
            (
                "Return the minimum sum of shortest distances from one vertex "
                "to all vertices including itself, or -1 if no such vertex (including empty)."
            ),
            """result = -1;
for (const auto& row : d) {
    if (std::find(row.begin(), row.end(), inf) != row.end()) continue;
    long long total = 0;
    for (int x : row) total += x;
    if (result < 0 || total < result) result = total;
}""",
            lambda d: min((sum(row) for row in d if max(row) < 10**8), default=-1),
        ),
    ]
    for (edge, linked), (cost, fare) in product(links, fares):
        # Include forward chain links even for directed predicates.
        edge = "j == i + 1 || " + edge
        spec = (
            f"Each index is a vertex. For i != j include directed edge i to j iff "
            f"{edge}, costing {cost}. Use O(n^3) time or better. "
        )
        base = f"""
const int n = static_cast<int>(a.size());
constexpr int inf = 100000000;
std::vector<std::vector<int>> d(n, std::vector<int>(n, inf));
for (int i = 0; i < n; ++i) {{
    d[i][i] = 0;
    for (int j = 0; j < n; ++j)
        if (i != j && ({edge}))
            d[i][j] = {cost};
}}
"""
        closure = """for (int k = 0; k < n; ++k)
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            d[i][j] = std::min(d[i][j], d[i][k] + d[k][j]);
long long result = 0;
"""
        for name, goal, tail, metric in metrics:

            def oracle(a, fare=fare, linked=linked, metric=metric):
                # Repeated single-source Dijkstra.
                indices = range(len(a))
                direct = [
                    [
                        fare(x, y) if j == i + 1 or linked(x, y) else 10**8
                        for j, y in enumerate(a)
                    ]
                    for i, x in enumerate(a)
                ]
                d = []
                for source in indices:
                    todo = set(indices)
                    row = [10**8] * len(a)
                    row[source] = 0
                    while todo:
                        v = min(todo, key=row.__getitem__)
                        todo.remove(v)
                        for w in todo:
                            row[w] = min(row[w], row[v] + direct[v][w])
                    d.append(row)
                if metric:
                    return metric(d)
                return sum(
                    d[i][j] < direct[i][j] for i in indices for j in indices if i != j
                )

            snapshot = "const auto direct = d;\n" if not metric else ""
            yield _task(
                name,
                spec + goal,
                base + snapshot + closure + tail + "\nreturn result;",
                oracle,
            )


def _chains():
    rules = [
        ("a[j] < a[i]", lambda x, y: x < y),
        ("a[j] * a[i] < 0", lambda x, y: x * y < 0),
        ("(a[j] + a[i]) % 2 != 0", lambda x, y: (x + y) % 2 != 0),
        ("std::abs(a[j] - a[i]) <= 4", lambda x, y: abs(x - y) <= 4),
    ]
    gaps = [
        ("i - j >= 2", lambda gap: gap >= 2),
        ("i - j <= 3", lambda gap: gap <= 3),
        ("(i - j) % 2 == 1", lambda gap: gap % 2 == 1),
    ]
    metrics = [
        (
            "chain_count",
            "Count these subsequences.",
            "1",
            "dp[i] += dp[j];",
            "result += dp[i];",
            len,
        ),
        (
            "chain_mass",
            "Return their maximum sum, or zero if none.",
            "a[i]",
            "dp[i] = std::max(dp[i], dp[j] + a[i]);",
            "if (!i || result < dp[i]) result = dp[i];",
            lambda rows: max(map(sum, rows), default=0),
        ),
        (
            "chain_volume",
            "Sum their lengths.",
            "1",
            "ways[i] += ways[j];\ndp[i] += dp[j] + ways[j];",
            "result += dp[i];",
            lambda rows: sum(map(len, rows)),
        ),
        (
            "chain_optima",
            "Count those of maximum length. Return zero on empty.",
            "1",
            """if (dp[i] < dp[j] + 1) {
    dp[i] = dp[j] + 1;
    ways[i] = ways[j];
} else if (dp[i] == dp[j] + 1) {
    ways[i] += ways[j];
}""",
            """if (dp[i] > best) {
    best = dp[i];
    result = 0;
}
if (dp[i] == best) result += ways[i];""",
            lambda rows: sum(len(row) == max(map(len, rows)) for row in rows),
        ),
    ]
    for (rule, ok), (gap, valid) in product(rules, gaps):
        spec = (
            "Consider nonempty subsequences distinguished by indices. Every consecutive "
            f"chosen pair j < i must satisfy {rule} and {gap}. Use O(n²) time. "
        )
        for name, goal, init, update, finish, metric in metrics:

            def oracle(a, metric=metric, valid=valid, ok=ok):
                return metric(
                    [
                        [a[i] for i in seq]
                        for k in range(1, len(a) + 1)
                        for seq in combinations(range(len(a)), k)
                        if all(
                            valid(i - j) and ok(a[j], a[i]) for j, i in pairwise(seq)
                        )
                    ]
                )

            extras = (
                "std::vector<long long> ways(a.size(), 1);" if "ways" in update else ""
            )
            if "best" in finish:
                extras += "\nlong long best = 0;"
            body = f"""
std::vector<long long> dp(a.size());
{extras}
long long result = 0;
for (std::size_t i = 0; i < a.size(); ++i) {{
    dp[i] = {init};
    for (std::size_t j = 0; j < i; ++j) {{
        if ({rule} && {gap}) {{
{indent(update, " " * 12)}
        }}
    }}
{indent(finish, " " * 4)}
}}
return result;"""
            yield _task(name, spec + goal, body, oracle, 50)


def _merges():
    tariffs = [
        ("std::abs(x - y)", lambda x, y: abs(x - y)),
        ("std::abs(x + y)", lambda x, y: abs(x + y)),
        ("std::abs(x * y)", lambda x, y: abs(x * y)),
        ("std::max(std::abs(x), std::abs(y))", lambda x, y: max(abs(x), abs(y))),
    ]
    adjustments = [
        ("1", lambda l, r: 1),
        ("l + r", lambda l, r: l + r),
        ("std::abs(l - r)", lambda l, r: abs(l - r)),
    ]
    for (cost, price), (factor, scale) in product(tariffs, adjustments):
        for name, metric, expr, combine in [
            ("merge_expense", "minimum total cost", "left + right + fee", min),
            (
                "merge_peak",
                "minimum possible largest single fee",
                "std::max({left, right, fee})",
                min,
            ),
            (
                "merge_latency",
                (
                    "minimum completion time assuming independent merges run in "
                    "parallel, each taking its fee in time after both inputs finish"
                ),
                "std::max(left, right) + fee",
                min,
            ),
            ("merge_revenue", "maximum total cost", "left + right + fee", max),
        ]:
            spec = (
                "Start with singleton blocks. Repeatedly merge two adjacent blocks "
                "until one remains. For left/right sums x,y and left/right lengths l,r, "
                f"each merge fee is ({cost}) * ({factor}). Compute the {metric}. "
                "Return zero for size < 2. Use O(n³) time."
            )

            def oracle(a, price=price, scale=scale, name=name, combine=combine):
                def scores(values):
                    if len(values) < 2:
                        return [0]
                    out = []
                    for k in range(1, len(values)):
                        x, y = values[:k], values[k:]
                        fee = price(sum(x), sum(y)) * scale(len(x), len(y))
                        for u, v in product(scores(x), scores(y)):
                            if name == "merge_peak":
                                out.append(max(fee, u, v))
                            elif name == "merge_latency":
                                out.append(max(u, v) + fee)
                            else:
                                out.append(u + v + fee)
                    return out

                return combine(scores(a))

            params = "" if factor == "1" else ", int l, int r"
            sizes = "" if factor == "1" else ", k - i, j - k"
            body = f"""
auto tariff = [](long long x, long long y{params}) {{
    return ({cost}) * ({factor});
}};
const int n = static_cast<int>(a.size());
std::vector<long long> sum(n + 1);
for (int i = 0; i < n; ++i) sum[i+1] = sum[i] + a[i];
std::vector<std::vector<long long>> dp(n+1, std::vector<long long>(n+1));
for (int width = 2; width <= n; ++width) {{
    for (int i = 0; i + width <= n; ++i) {{
        const int j = i + width;
        for (int k = i+1; k < j; ++k) {{
            const auto x = sum[k] - sum[i], y = sum[j] - sum[k];
            const long long fee = tariff(x, y{sizes});
            const auto left = dp[i][k], right = dp[k][j];
            const auto score = {expr};
            dp[i][j] = k == i+1 ? score : std::{combine.__name__}(dp[i][j], score);
        }}
    }}
}}
return dp[0][n];"""
            yield _task(name, spec, body, oracle)


def _prefixes():
    weights = [
        ("x", lambda x: x),
        ("x < 0 ? -1 : 1", lambda x: -1 if x < 0 else 1),
        ("x % 2 == 0 ? 1 : -1", lambda x: 1 if x % 2 == 0 else -1),
        ("x * x - 9", lambda x: x * x - 9),
    ]
    conditions = [
        ("is zero", "prefix", "0", lambda s, n: s == 0),
        ("equals the segment length", "prefix - i", "0", lambda s, n: s == n),
        ("is divisible by 5", "(prefix % 5 + 5) % 5", "0", lambda s, n: s % 5 == 0),
    ]
    metrics = [
        ("match_pairs", "Count them.", "result += s.count;", len),
        (
            "match_width",
            "Find their maximum length.",
            "if (s.count) result = std::max(result, i - s.first);",
            lambda lengths: max(lengths, default=0),
        ),
        (
            "match_squares",
            "Sum the squares of their lengths.",
            "result += s.count*i*i - 2*i*s.total + s.squares;",
            lambda lengths: sum(v * v for v in lengths),
        ),
        (
            "match_min",
            "Find their minimum length.",
            "if (s.count && (!result || i - s.last < result)) result = i - s.last;",
            lambda lengths: min(lengths, default=0),
        ),
    ]
    for (expr, weight), (desc, key, initial, ok) in product(weights, conditions):
        for name, goal, query, metric in metrics:
            spec = (
                f"Assign each entry x weight ({expr}). Consider all nonempty contiguous "
                f"segments whose weight sum {desc}, distinguished by position. "
                f"{goal} Return zero if none. Use O(n log n) time or better."
            )

            def oracle(a, metric=metric, ok=ok, weight=weight):
                return metric(
                    [
                        j - i
                        for i, j in combinations(range(len(a) + 1), 2)
                        if ok(sum(map(weight, a[i:j])), j - i)
                    ]
                )

            fields, update = ["count"], []
            if "first" in query:
                fields.append("first")
                update.append("if (!s.count) s.first = i;")
            if "last" in query:
                fields.append("last")
                update.append("s.last = i;")
            if "total" in query:
                fields.extend(["total", "squares"])
                update.extend(["s.total += i;", "s.squares += i*i;"])
            update.append("++s.count;")
            body = f"""
struct Stats {{
    long long {", ".join(field + " = 0" for field in fields)};
}};
std::map<long long, Stats> seen;
seen[{initial}].count = 1;
long long result = 0, prefix = 0;
for (long long i = 1; i <= static_cast<long long>(a.size()); ++i) {{
    const int x = a[i-1];
    prefix += ({expr});
    auto& s = seen[{key}];
    {query}
{indent(chr(10).join(update), " " * 4)}
}}
return result;"""
            yield _task(name, spec, body, oracle, 50000)


def tasks():
    yield from _networks()
    yield from _chains()
    yield from _merges()
    yield from _prefixes()
