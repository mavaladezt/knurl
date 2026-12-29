"""Independent JVM algorithm exercises. Small exhaustive oracles check the faster solutions."""

from collections import Counter
from itertools import combinations
from random import Random
from textwrap import indent

from .spec import Task


def _slices(a):
    return (a[i:j] for j in range(1, len(a) + 1) for i in range(j))


def _subsets(a):
    return (ids for n in range(len(a) + 1) for ids in combinations(range(len(a)), n))


def _problems(k, alternate):
    sign = "-" if alternate else "+"
    direction = "at most -" if alternate else "at least "
    yield (
        "thresholdSpan",
        f"Find the shortest nonempty slice with sum {direction}{k}. Return 0 if absent. Use linear time.",
        f"""int[] prefix = new int[a.length + 1];
Deque<Integer> q = new ArrayDeque<>();
int best = a.length + 1;
for (int i = 0; i <= a.length; i++) {{
    if (i > 0) prefix[i] = prefix[i - 1] {sign} a[i - 1];
    while (!q.isEmpty() && prefix[i] - prefix[q.getFirst()] >= {k})
        best = Math.min(best, i - q.removeFirst());
    while (!q.isEmpty() && prefix[q.getLast()] >= prefix[i]) q.removeLast();
    q.addLast(i);
}}
return best > a.length ? 0 : best;""",
        f"""val prefix = IntArray(a.size + 1)
val q = ArrayDeque<Int>()
var best = a.size + 1
for (i in prefix.indices) {{
    if (i > 0) prefix[i] = prefix[i - 1] {sign} a[i - 1]
    while (q.isNotEmpty() && prefix[i] - prefix[q.first()] >= {k})
        best = minOf(best, i - q.removeFirst())
    while (q.isNotEmpty() && prefix[q.last()] >= prefix[i]) q.removeLast()
    q.addLast(i)
}}
return if (best > a.size) 0 else best""",
        lambda a: min((len(s) for s in _slices(a) if sum(s) * (-1 if alternate else 1) >= k), default=0),
    )

    target = -k if alternate else k
    yield (
        "tripleMultiplicity",
        f"Count index triples i < j < h with values summing to {target}. Use quadratic time or better.",
        f"""int count = 0;
for (int j = 1; j < a.length; j++) {{
    Map<Integer, Integer> left = new HashMap<>();
    for (int i = 0; i < j; i++) left.merge(a[i], 1, Integer::sum);
    for (int h = j + 1; h < a.length; h++)
        count += left.getOrDefault({target} - a[j] - a[h], 0);
}}
return count;""",
        f"""var count = 0
val left = mutableMapOf<Int, Int>()
for (j in a.indices) {{
    for (h in j + 1 until a.size)
        count += left.getOrDefault({target} - a[j] - a[h], 0)
    left[a[j]] = left.getOrDefault(a[j], 0) + 1
}}
return count""",
        lambda a: sum(sum(t) == target for t in combinations(a, 3)),
    )

    goal = "maximum" if alternate else "minimum"
    op = "max" if alternate else "min"
    gap = k + 1
    yield (
        "spacedSelection",
        f"Find the {goal} sum over subsets of indices separated pairwise by at least {gap}. "
        "Allow an empty subset. Use linear time.",
        f"""int[] dp = new int[a.length + 1];
for (int i = 1; i <= a.length; i++) {{
    int take = a[i - 1] + dp[Math.max(0, i - {gap})];
    dp[i] = Math.{op}(dp[i - 1], take);
}}
return dp[a.length];""",
        f"""val dp = IntArray(a.size + 1)
for (i in a.indices) {{
    val take = a[i] + dp[maxOf(0, i - {k})]
    dp[i + 1] = {op}Of(dp[i], take)
}}
return dp.last()""",
        lambda a: (max if alternate else min)(
            sum(a[i] for i in ids) for ids in _subsets(a)
            if all(y - x >= gap for x, y in zip(ids, ids[1:]))
        ),
    )

    cmp = "<=" if alternate else ">="
    yield (
        "jumpPath",
        f"Travel from index zero to the last index by forward jumps of 1 through {gap}. "
        f"Return the {goal} sum visited including endpoints, or 0 for empty input. Use a monotone queue.",
        f"""if (a.length == 0) return 0;
int[] cost = a.clone();
Deque<Integer> q = new ArrayDeque<>();
q.add(0);
for (int i = 1; i < a.length; i++) {{
    while (q.getFirst() < i - {gap}) q.removeFirst();
    cost[i] += cost[q.getFirst()];
    while (!q.isEmpty() && cost[q.getLast()] {cmp} cost[i]) q.removeLast();
    q.addLast(i);
}}
return cost[a.length - 1];""",
        f"""if (a.isEmpty()) return 0
val cost = a.copyOf()
val q = ArrayDeque<Int>()
q.addLast(0)
for (i in 1 until a.size) {{
    while (q.first() < i - {gap}) q.removeFirst()
    cost[i] += cost[q.first()]
    while (q.isNotEmpty() && cost[q.last()] {cmp} cost[i]) q.removeLast()
    q.addLast(i)
}}
return cost.last()""",
        lambda a: (max if alternate else min)(
            sum(a[i] for i in ids) for ids in _subsets(a)
            if ids and ids[0] == 0 and ids[-1] == len(a) - 1
            and all(y - x <= gap for x, y in zip(ids, ids[1:]))
        ) if a else 0,
    )

    yield (
        "rollingExtrema",
        f"Sum the {goal} values of all contiguous windows of width {gap}, or return zero if none. "
        "Use linear time and storage bounded by the window width.",
        f"""Deque<Integer> window = new ArrayDeque<>();
int total = 0;
for (int i = 0; i < a.length; i++) {{
    if (!window.isEmpty() && window.getFirst() <= i - {gap}) window.removeFirst();
    while (!window.isEmpty() && a[window.getLast()] {cmp} a[i]) window.removeLast();
    window.addLast(i);
    if (i >= {k}) total += a[window.getFirst()];
}}
return total;""",
        f"""val window = ArrayDeque<Int>()
var total = 0
for (i in a.indices) {{
    if (window.isNotEmpty() && window.first() <= i - {gap}) window.removeFirst()
    while (window.isNotEmpty() && a[window.last()] {cmp} a[i]) window.removeLast()
    window.addLast(i)
    if (i >= {k}) total += a[window.first()]
}}
return total""",
        lambda a: sum((max if alternate else min)(s) for s in _slices(a) if len(s) == gap),
    )

    diff = "a[j] - a[i]" if alternate else "a[i] - a[j]"
    yield (
        "stepChain",
        f"Return the longest subsequence length where every adjacent pair of selected indices "
        f"j < i satisfies {diff} >= {k}. Empty gives zero. Use quadratic time or better.",
        f"""int[] length = new int[a.length];
int best = 0;
for (int i = 0; i < a.length; i++) {{
    length[i] = 1;
    for (int j = 0; j < i; j++)
        if ({diff} >= {k}) length[i] = Math.max(length[i], length[j] + 1);
    best = Math.max(best, length[i]);
}}
return best;""",
        f"""val length = IntArray(a.size) {{ 1 }}
for (i in a.indices) {{
    for (j in 0 until i) {{
        if ({diff} >= {k}) length[i] = maxOf(length[i], length[j] + 1)
    }}
}}
return length.maxOrNull() ?: 0""",
        lambda a: max(len(ids) for ids in _subsets(a) if all(
            (a[i] - a[j]) * (-1 if alternate else 1) >= k for j, i in zip(ids, ids[1:])
        )),
    )

    metric = "distinct values" if alternate else "occurrences of any single value"
    illegal = f"freq.size() > {k}" if alternate else f"freq.get(a[r]) > {k}"
    kotlin_illegal = f"freq.size > {k}" if alternate else f"freq.getValue(a[r]) > {k}"
    yield (
        "frequencyBudget",
        f"Count nonempty contiguous slices with at most {k} {metric}. Use expected linear time.",
        f"""Map<Integer, Integer> freq = new HashMap<>();
int left = 0, count = 0;
for (int r = 0; r < a.length; r++) {{
    freq.merge(a[r], 1, Integer::sum);
    while ({illegal}) {{
        int v = a[left++];
        if (freq.merge(v, -1, Integer::sum) == 0) freq.remove(v);
    }}
    count += r - left + 1;
}}
return count;""",
        f"""val freq = mutableMapOf<Int, Int>()
var left = 0
var count = 0
for (r in a.indices) {{
    freq[a[r]] = freq.getOrDefault(a[r], 0) + 1
    while ({kotlin_illegal}) {{
        val v = a[left++]
        val n = freq.getValue(v) - 1
        if (n == 0) freq.remove(v) else freq[v] = n
    }}
    count += r - left + 1
}}
return count""",
        lambda a: sum((len(set(s)) if alternate else max(Counter(s).values())) <= k for s in _slices(a)),
    )

    yield (
        "prefixDistance",
        f"Find the longest contiguous slice with sum exactly {target}. Return its length or zero if none. "
        "Use expected linear time.",
        f"""Map<Integer, Integer> first = new HashMap<>();
first.put(0, 0);
int sum = 0, longest = 0;
for (int i = 1; i <= a.length; i++) {{
    sum += a[i - 1];
    Integer start = first.get(sum - ({target}));
    if (start != null) longest = Math.max(longest, i - start);
    first.putIfAbsent(sum, i);
}}
return longest;""",
        f"""val first = mutableMapOf(0 to 0)
var sum = 0
var longest = 0
a.forEachIndexed {{ i, x ->
    sum += x
    first[sum - ({target})]?.let {{ longest = maxOf(longest, i + 1 - it) }}
    first.putIfAbsent(sum, i + 1)
}}
return longest""",
        lambda a: max((len(s) for s in _slices(a) if sum(s) == target), default=0),
    )

    residue = k if alternate else 0
    yield (
        "residueCount",
        f"Count nonempty subsequences with sum congruent to {residue} modulo {gap}. "
        "Distinguish by indices. Use linear time for this modulus.",
        f"""int[] ways = new int[{gap}];
ways[0] = 1;
for (int v : a) {{
    int[] next = ways.clone();
    for (int i = 0; i < ways.length; i++)
        next[Math.floorMod(i + v, ways.length)] += ways[i];
    ways = next;
}}
return ways[{residue}]{'' if alternate else ' - 1'};""",
        f"""var ways = IntArray({gap})
ways[0] = 1
for (v in a) {{
    val next = ways.copyOf()
    for (i in ways.indices) next[(i + v).mod(ways.size)] += ways[i]
    ways = next
}}
return ways[{residue}]{'' if alternate else ' - 1'}""",
        lambda a: sum(sum(a[i] for i in ids) % gap == residue for ids in _subsets(a) if ids),
    )

    comparison = "==" if alternate else "<="
    condition = f"Math.abs(a[l] - a[r]) {comparison} {k}"
    yield (
        "mirrorPairs",
        f"Count contiguous slices of length at least two where every mirrored pair has absolute "
        f"difference {comparison} {k}. Ignore any unpaired center. Use constant extra space.",
        f"""int count = 0;
for (int center = 1; center < 2 * a.length - 1; center++) {{
    int l = (center - 1) / 2, r = center - l;
    while (l >= 0 && r < a.length && {condition}) {{
        count++;
        l--;
        r++;
    }}
}}
return count;""",
        f"""var count = 0
for (center in 1 until (2 * a.size - 1)) {{
    var l = (center - 1) / 2
    var r = center - l
    while (l >= 0 && r < a.size && {condition.replace("Math.abs", "kotlin.math.abs")}) {{
        count++
        l--
        r++
    }}
}}
return count""",
        lambda a: sum(all(
            (abs(s[i] - s[-1 - i]) == k if alternate else abs(s[i] - s[-1 - i]) <= k)
            for i in range(len(s) // 2)
        ) for s in _slices(a) if len(s) >= 2),
    )

    bound = ">=" if alternate else "<="
    move = "i++" if alternate else "j--"
    yield (
        "pairPacking",
        f"Find the largest number of disjoint index pairs with each pair's sum {bound} {target}. "
        "Use O(n log n) time or better.",
        f"""int[] b = a.clone();
Arrays.sort(b);
int i = 0, j = b.length - 1, count = 0;
while (i < j) {{
    if (b[i] + b[j] {bound} {target}) {{
        count++;
        i++;
        j--;
    }} else {{
        {move};
    }}
}}
return count;""",
        f"""val b = a.sortedArray()
var i = 0
var j = b.lastIndex
var count = 0
while (i < j) {{
    if (b[i] + b[j] {bound} {target}) {{
        count++
        i++
        j--
    }} else {{
        {move}
    }}
}}
return count""",
        lambda a: _pairs(tuple(a), target, alternate),
    )

    rank = "largest" if alternate else "smallest"
    order = "" if alternate else "Comparator.reverseOrder()"
    kt_order = "" if alternate else "reverseOrder<Int>()"
    yield (
        "runningRank",
        f"For each prefix of length at least {gap}, rank values from {rank} to "
        f"{'smallest' if alternate else 'largest'}. Sum values at rank {gap} (1-based, count duplicates). Use a single pass and space bounded by the rank.",
        f"""PriorityQueue<Integer> heap = new PriorityQueue<>({order});
int total = 0;
for (int x : a) {{
    heap.add(x);
    if (heap.size() > {gap}) heap.remove();
    if (heap.size() == {gap}) total += heap.element();
}}
return total;""",
        f"""val heap = java.util.PriorityQueue<Int>({kt_order})
var total = 0
for (x in a) {{
    heap.add(x)
    if (heap.size > {gap}) heap.remove()
    if (heap.size == {gap}) total += heap.element()
}}
return total""",
        lambda a: sum(sorted(a[:i], reverse=alternate)[k] for i in range(gap, len(a) + 1)),
    )


def _pairs(a, target, alternate):
    if len(a) < 2:
        return 0
    best = _pairs(a[1:], target, alternate)
    for i in range(1, len(a)):
        total = a[0] + a[i]
        if (total >= target if alternate else total <= target):
            best = max(best, 1 + _pairs(a[1:i] + a[i + 1:], target, alternate))
    return best


def tasks():
    for lang in ("java", "kotlin"):
        java = lang == "java"
        for index in range(8):
            k = 1 + index // 2 + (0 if java else 4)
            rng = Random(k * 10 + index)
            samples = [
                [], [0], [k], [-k], [k, 0, k, 0, k, 0, k, 0, k, 0],
                [1] * 10, [-k, k, k, -k], [2, -3, 1, -1, 3, -2, 2, -3, 3, 1],
                *[[rng.randint(-9, 9) for _ in range(10)] for _ in range(5)],
            ]
            for name, prompt, java_body, kt_body, oracle in _problems(k, bool(index % 2)):
                tests = []
                if java:
                    api = f"public static int {name}(int[] a)"
                    description = f"Implement {api} in public class Solution."
                    solution = (
                        "import java.util.*;\n\npublic class Solution {\n"
                        f"    {api} {{\n{indent(java_body, '        ')}\n    }}\n}}"
                    )
                else:
                    api = f"fun {name}(a: IntArray): Int"
                    description = f"Implement the top-level function {api}."
                    solution = f"{api} {{\n{indent(kt_body, '    ')}\n}}"
                for a in samples:
                    args = ", ".join(map(str, a))
                    expected = oracle(a)
                    if java:
                        tests.append(f"assert Solution.{name}(new int[]{{{args}}}) == {expected};")
                    else:
                        tests.append(f"check({name}(intArrayOf({args})) == {expected})")
                yield Task(
                    name, lang, index,
                    f"{description} {prompt} Do not mutate the input. All arithmetic fits signed 32-bit integers.",
                    solution, "\n".join(tests),
                )
