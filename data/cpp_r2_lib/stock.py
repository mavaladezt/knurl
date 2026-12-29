"""Composable clean-room stream queries with Python oracles for hidden cases."""

import itertools
import json
import re
from collections import Counter
from textwrap import indent


def _graphs():
    yield (
        "hop_distance",
        "shortest edge distance from vertex 0 (-1 if unreachable)",
        """
if (n) {
    result[0] = 0;
    std::vector<int> queue{0};
    for (std::size_t pos = 0; pos < queue.size(); ++pos) {
        const int u = queue[pos];
        for (int v = 0; v < n; ++v)
            if (a[u][v] == '1' && result[v] == -1) {
                result[v] = result[u] + 1;
                queue.push_back(v);
            }
    }
}""",
        lambda i, a, d: d[0][i] if d[0][i] < 1000 else -1,
    )

    yield (
        "reach_size",
        "number of other vertices reachable by directed paths",
        """
for (int i = 0; i < n; ++i) {
    std::vector<bool> seen(n);
    seen[i] = true;
    std::vector<int> stack{i};
    result[i] = 0;
    while (!stack.empty()) {
        int u = stack.back();
        stack.pop_back();
        for (int j = 0; j < n; ++j)
            if (!seen[j] && a[u][j] == '1') {
                ++result[i];
                stack.push_back(j);
                seen[j] = true;
            }
    }
}""",
        lambda i, a, d: sum(x < 1000 for x in d[i]) - 1,
    )

    yield (
        "triangle_walks",
        "number of directed walks of exactly three edges starting and ending here",
        """
for (int i = 0; i < n; ++i) {
    result[i] = 0;
    for (int j = 0; j < n; ++j)
        if (a[i][j] == '1')
            for (int k = 0; k < n; ++k)
                result[i] += a[j][k] == '1' && a[k][i] == '1';
}""",
        lambda i, a, d: sum(
            a[i][j] == row[k] == a[k][i] == "1"
            for j, row in enumerate(a)
            for k in range(len(a))
        ),
    )

    yield (
        "flow_balance",
        "outdegree minus indegree",
        """
for (int i = 0; i < n; ++i) {
    result[i] = 0;
    for (int j = 0; j < n; ++j)
        result[i] += a[i][j] - a[j][i];
}""",
        lambda i, a, d: a[i].count("1") - sum(row[i] == "1" for row in a),
    )

    yield (
        "mutual_links",
        "number of distinct other vertices joined in both directions by direct edges",
        """
for (int i = 0; i < n; ++i) {
    result[i] = 0;
    for (int j = 0; j < n; ++j)
        if (i != j && a[i][j] == '1' && a[j][i] == '1') ++result[i];
}""",
        lambda i, a, d: sum(
            i != j and row[i] == a[i][j] == "1" for j, row in enumerate(a)
        ),
    )


def _distances(graph):
    d = [
        [0 if i == j else 1 if x == "1" else 1000 for j, x in enumerate(row)]
        for i, row in enumerate(graph)
    ]
    for k, row in enumerate(d):
        for src in d:
            for j, cost in enumerate(row):
                src[j] = min(src[j], src[k] + cost)
    return d


def _numbers():
    yield (
        "ending_sum",
        "for every index, the maximum sum of a nonempty contiguous slice ending there",
        """
for (int x : a)
    result.push_back(x + (result.empty() ? 0 : std::max(0, result.back())));""",
        (
            lambda a: [
                max(sum(a[j : i + 1]) for j in range(i + 1)) for i in range(len(a))
            ]
        ),
    )

    yield (
        "nonadjacent",
        "for each nonempty prefix, maximum sum of nonadjacent elements (allow choosing none)",
        """
int prev = 0, best = 0;
for (int x : a) {
    int next = std::max(best, prev + x);
    prev = best;
    best = next;
    result.push_back(best);
}""",
        lambda a: [_independent(a[:i]) for i in range(1, len(a) + 1)],
    )

    yield (
        "rising_chain",
        "for every index, length of the longest strictly increasing subsequence ending there",
        """
for (std::size_t i = 0; i < a.size(); ++i) {
    int length = 1;
    for (std::size_t j = 0; j < i; ++j)
        if (a[j] < a[i]) length = std::max(length, result[j] + 1);
    result.push_back(length);
}""",
        lambda a: [_chain(a[:i]) for i in range(1, len(a) + 1)],
    )

    yield (
        "jump_energy",
        "minimum cost from index 0 to each index, jumping forward by one or two and paying the absolute difference of endpoint values",
        """
if (!a.empty()) result.push_back(0);
for (std::size_t i = 1; i < a.size(); ++i) {
    int cost = result.back() + std::abs(a[i] - a[i-1]);
    if (i >= 2) cost = std::min(cost, result[i-2] + std::abs(a[i] - a[i-2]));
    result.push_back(cost);
}""",
        lambda a: [_jump(a[:i]) for i in range(1, len(a) + 1)],
    )

    yield (
        "pal_partition",
        "for each nonempty prefix, the minimum number of contiguous palindromes partitioning it",
        """
for (auto last = a.begin(); last != a.end(); ++last) {
    int best = static_cast<int>(a.size());
    for (auto first = a.begin(); first <= last; ++first)
        if (std::equal(first, last + 1, std::make_reverse_iterator(last + 1)))
            best = std::min(best, first == a.begin() ? 1 : result[first-a.begin()-1] + 1);
    result.push_back(best);
}""",
        lambda a: [_parts(a[:i]) for i in range(1, len(a) + 1)],
    )

    yield (
        "moving_median",
        "the median of every consecutive triple in left-to-right window order",
        """
for (std::size_t i = 2; i < a.size(); ++i) {
    int window[]{a[i-2], a[i-1], a[i]};
    std::sort(window, window+3);
    result.push_back(window[1]);
}""",
        lambda a: [sorted(a[i : i + 3])[1] for i in range(len(a) - 2)],
    )

    yield (
        "dense_rank",
        "the zero-based dense rank of each element (number of distinct smaller values in the entire input)",
        """
auto keys = a;
std::sort(keys.begin(), keys.end());
keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
for (int x : a)
    result.push_back(static_cast<int>(std::lower_bound(keys.begin(), keys.end(), x) - keys.begin()));""",
        (lambda a: [sorted(set(a)).index(x) for x in a]),
    )

    yield (
        "frequency_order",
        "each distinct value once, by descending frequency with smaller values first on ties",
        """
std::map<int, int> counts;
for (int x : a) ++counts[x];
for (auto entry : counts) result.push_back(entry.first);
std::sort(result.begin(), result.end(), [&](int x, int y) {
    return counts[x] == counts[y] ? x < y : counts[x] > counts[y];
});""",
        lambda a: sorted(Counter(a), key=lambda x: (-a.count(x), x)),
    )

    yield (
        "last_seen",
        "for each element, the index gap to its nearest previous equal element or -1 if absent",
        """
std::map<int, int> last;
int index = 0;
for (int x : a) {
    result.push_back(last.contains(x) ? index - last.at(x) : -1);
    last[x] = index++;
}""",
        lambda a: [
            1 + a[:i][::-1].index(x) if x in a[:i] else -1 for i, x in enumerate(a)
        ],
    )

    yield (
        "next_higher",
        "for each element, the value of the first strictly larger element to its right or 0 if absent",
        """
std::vector<int> stack;
for (auto it = a.rbegin(); it != a.rend(); ++it) {
    while (!stack.empty() && stack.back() <= *it) stack.pop_back();
    result.push_back(stack.empty() ? 0 : stack.back());
    stack.push_back(*it);
}
std::reverse(result.begin(), result.end());""",
        (
            lambda a: [
                next((y for y in a[i + 1 :] if y > x), 0) for i, x in enumerate(a)
            ]
        ),
    )


def _independent(a):
    return max(_independent(a[1:]), a[0] + _independent(a[2:])) if a else 0


def _chain(a):
    return 1 + max(
        (_chain(a[: i + 1]) for i, x in enumerate(a[:-1]) if x < a[-1]), default=0
    )


def _jump(a):
    return min(
        (_jump(a[:-j]) + abs(a[-1] - a[-1 - j]) for j in (1, 2) if len(a) > j),
        default=0,
    )


def _parts(a):
    return (
        1 + min(_parts(a[i:]) for i in range(1, len(a) + 1) if a[:i] == a[:i][::-1])
        if a
        else 0
    )


def _parsers():
    yield (
        "digit_runs",
        "emit the decimal value of each maximal run of digits (at most five digits per run)",
        """
int value = -1;
for (char c : a) {
    if (c >= '0' && c <= '9') value = std::max(value, 0) * 10 + (c - '0');
    else if (value >= 0) {
        result.push_back(value);
        value = -1;
    }
}
if (value >= 0) result.push_back(value);""",
        lambda s: list(map(int, re.findall(r"\d+", s))),
    )

    yield (
        "escaped_fields",
        "split on unescaped commas, emitting each decoded field length including empty fields. Backslash quotes the next byte and a final unmatched backslash counts as one byte. Empty input is one field",
        r"""
bool escape = false;
int length = 0;
for (char c : a) {
    if (escape) {
        ++length;
        escape = false;
    } else if (c == '\\') escape = true;
    else if (c == ',') {
        result.push_back(length);
        length = 0;
    } else ++length;
}
result.push_back(length + escape);""",
        lambda s: list(map(len, re.sub(r"\\.", "_", s).split(","))),
    )

    yield (
        "depth_trace",
        "emit the signed parenthesis balance after every '(' or ')' (open adds one, close subtracts one, ignore all other bytes)",
        """
int depth = 0;
for (char c : a) {
    if (c == '(') ++depth;
    else if (c == ')') --depth;
    else continue;
    result.push_back(depth);
}""",
        lambda s: list(
            itertools.accumulate(1 if c == "(" else -1 for c in s if c in "()")
        ),
    )

    yield (
        "hex_octets",
        "split on commas. Emit the unsigned value of each field of exactly two ASCII hex digits, ignoring invalid fields without trimming",
        """
auto digit = [](char c) {
    if ('0' <= c && c <= '9') return c - '0';
    if ('a' <= c && c <= 'f') return c - 'a' + 10;
    if ('A' <= c && c <= 'F') return c - 'A' + 10;
    return -1;
};
std::size_t start = 0;
for (std::size_t i = 0; i <= a.size(); ++i) {
    if (i != a.size() && a[i] != ',') continue;
    if (i - start == 2) {
        int hi = digit(a[start]), lo = digit(a[start+1]);
        if (hi >= 0 && lo >= 0) result.push_back(16 * hi + lo);
    }
    start = i + 1;
}""",
        lambda s: [
            int(x, 16) for x in s.split(",") if re.fullmatch("[a-fA-F0-9]{2}", x)
        ],
    )

    yield (
        "word_offsets",
        "emit the zero-based byte offset of every maximal run of ASCII letters",
        """
bool inside = false;
int offset = 0;
for (char c : a) {
    bool letter = ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z');
    if (!inside && letter) result.push_back(offset);
    inside = letter;
    ++offset;
}""",
        lambda s: [x.start() for x in re.finditer("[A-Za-z]+", s)],
    )


POLICIES = (
    (
        "delta",
        "Subtract the preceding term from each original term (zero before the first).",
        """int previous = 0;
for (int& x : result) {
    int old = x;
    x -= previous;
    previous = old;
}""",
        lambda a: [x - y for x, y in zip(a, [0] + a)],
    ),
    (
        "pair",
        "Sum consecutive disjoint pairs starting at the first term. Keep any unpaired last term.",
        """std::vector<int> pairs;
for (std::size_t i = 0; i < result.size(); i += 2)
    pairs.push_back(result[i] + (i+1 < result.size() ? result[i+1] : 0));
result.swap(pairs);""",
        lambda a: [sum(a[i : i + 2]) for i in range(0, len(a), 2)],
    ),
    (
        "peak",
        "Replace each term by the maximum of itself and the next original term. Leave the last term unchanged.",
        """for (std::size_t i = 1; i < result.size(); ++i)
    result[i-1] = std::max(result[i-1], result[i]);""",
        lambda a: [max(a[i : i + 2]) for i in range(len(a))],
    ),
)

REPORTS = (
    (
        "weight",
        "sum of terms weighted by one-based position",
        """long long sum = 0, weight = 1;
for (int x : result) sum += weight++ * x;
return sum;""",
        lambda a: sum(i * x for i, x in enumerate(a, 1)),
    ),
    (
        "middle",
        "lower median (index (size-1)/2 after sorting ascending)",
        """std::sort(result.begin(), result.end());
return result[(result.size()-1)/2];""",
        lambda a: sorted(a)[(len(a) - 1) // 2],
    ),
    (
        "range",
        "maximum minus minimum",
        """auto [lo, hi] = std::minmax_element(result.begin(), result.end());
return *hi - *lo;""",
        lambda a: max(a) - min(a),
    ),
    (
        "squares",
        "sum of squares",
        """long long sum = 0;
for (long long x : result) sum += x*x;
return sum;""",
        lambda a: sum(x * x for x in a),
    ),
    (
        "alternating",
        "alternating sum starting with plus",
        """long long sum = 0;
int sign = 1;
for (int x : result) {
    sum += sign * x;
    sign = -sign;
}
return sum;""",
        lambda a: sum(a[::2]) - sum(a[1::2]),
    ),
    (
        "mode",
        "most frequent term (smallest on ties)",
        """std::map<int, int> frequencies;
for (int x : result) ++frequencies[x];
int winner = result.front();
for (auto [x, count] : frequencies)
    if (count > frequencies[winner] || (count == frequencies[winner] && x < winner)) winner = x;
return winner;""",
        lambda a: min(a, key=lambda x: (-a.count(x), x)),
    ),
)


def _queries():
    graphs = [
        [],
        ["000", "001", "010"],
        ["000", "001", "111"],
        ["001", "001", "110"],
        ["0"],
        ["1"],
        ["01", "00"],
        ["011", "101", "110"],
        ["0101", "0010", "1000", "0000"],
        ["0010", "0000", "0100", "0111"],
        ["11001", "10100", "10010", "01110", "01010"],
        ["000", "000", "000"],
        ["01100", "10110", "11010", "11100", "00100"],
    ]
    for family, desc, code, oracle in _graphs():
        cases = []
        for a in graphs:
            distances = _distances(a)
            cases.append((a, [oracle(i, a, distances) for i in range(len(a))]))
        yield (
            family,
            "std::vector<std::string>",
            "Input is a square directed adjacency matrix of at most 80 rows of binary digits "
            "(row u, column v is '1' for an edge u to v, loops allowed). In vertex order compute "
            + desc,
            "const int n = static_cast<int>(a.size());\nstd::vector<int> result(n, -1);"
            + code,
            cases,
        )

    arrays = [
        [],
        [0],
        [-1],
        [5, 5],
        [1, 1, 1, 1],
        [-3, -2, -1],
        [1, 2, 3, 4, 5, 6],
        [7, 6, 4, 2, 1],
        [3, -2, 3, -2, 4, 3, 0],
        [-100, 100, 0, -3, 3, -5, 7, 7, -100],
        [2, 3, 1, 2, 5, 3, 1, 8, 4, 2],
        [4, 2, 2, 4, 8, 8, 9, 8, 8],
        [0, -4, -3, -9, -8, -3],
    ]
    for family, desc, code, oracle in _numbers():
        yield (
            family,
            "std::vector<int>",
            "Given up to 100 integers in [-100,100], compute in order: " + desc,
            "std::vector<int> result;" + code,
            [(a, oracle(a)) for a in arrays],
        )

    texts = [
        "",
        ",",
        "00",
        ")))a(((()))",
        "(a()b)()(",
        "12,34,AA,ff,10,00,1A,ff",
        "X9aa9b3_07",
        "a,\\,b,,c,",
        "a\\\\,bb,c\\",
        "99999a-07b12,0.15",
        "a0,1, ,zz,0f,F1,00a,",
        "0,A0,aa,1B,7f,00,FE,10,01",
        "a(B)c(23())(()((d))_Z",
    ]
    for family, desc, code, oracle in _parsers():
        yield (
            family,
            "std::string",
            "Read up to 1000 printable ASCII bytes left to right and " + desc,
            "std::vector<int> result;" + code,
            [(s, oracle(s)) for s in texts],
        )


def tasks():
    for family, arg, desc, code, cases in _queries():
        for policy, rule, policy_code, transform in POLICIES:
            for report, statistic, report_code, reduce in REPORTS:
                name = f"{family}_{policy}_{report}"
                signature = f"long long {name}(const {arg}& a)"
                prompt = (
                    f"Implement {signature}. {desc}. {rule} "
                    f"Return the {statistic} of the transformed sequence, or zero if empty."
                )
                headers = ["algorithm", "vector"]
                for symbol, header in [
                    ("std::map", "map"),
                    ("std::abs", "cstdlib"),
                    ("std::make_reverse_iterator", "iterator"),
                    ("std::string", "string"),
                ]:
                    if symbol in signature + code + report_code:
                        headers.append(header)
                body = f"{code}\n{policy_code}\nif (result.empty()) return 0;\n{report_code}"
                header = "#pragma once\n" + "".join(
                    f"#include <{h}>\n" for h in headers
                )
                header += f"\ninline {signature} {{\n{indent(body, '    ')}\n}}\n"
                tests = []
                for a, sequence in cases:
                    actual = transform(sequence)
                    expected = reduce(actual) if actual else 0
                    literal = json.dumps(a)
                    if isinstance(a, list):
                        literal = "{" + literal[1:-1] + "}"
                    tests.append(f"assert({name}({literal}) == {expected}LL);")
                yield family, prompt, header, "\n".join(tests)
