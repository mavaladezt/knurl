"""Paired Java/Kotlin tasks with expected results computed independently in Python."""

import json
from itertools import groupby
from textwrap import indent

from .spec import Task


def _literal(java, value):
    if isinstance(value, list):
        items = ", ".join(_literal(java, x) for x in value)
        if java:
            return ("Arrays.asList" if None in value else "List.of") + f"({items})"
        return f"listOf({items})" if items else "emptyList()"
    return json.dumps(value)


def _task(java, family, i, request, signature, body, cases, types=""):
    prefix = "Solution." if java else ""
    tests = []
    for args, result in cases:
        call = f"{prefix}{family}({args})"
        expected = _literal(java, result)
        if not java and result == []:
            element = "String" if signature.endswith("List<String>") or args.endswith('"') else "Int"
            expected = f"emptyList<{element}>()"
        tests.append(f"assert Objects.equals({call}, {expected});" if java
                     else f"check({call} == {expected})")
    if java:
        method = "public static " + signature
        solution = (
            "import java.util.*;\n\npublic class Solution {\n"
            + indent(types + method + " {\n" + indent(body, "    ") + "\n}", "    ")
            + "\n}"
        )
        api = "In public class Solution implement " + method
    else:
        api = "Implement top-level " + signature
        solution = types + signature + " {\n" + indent(body, "    ") + "\n}"
    return Task(family, "java" if java else "kotlin", i, f"{api}. {request}",
                solution, "\n".join(tests))


def _streams(java):
    projections = [
        ("their squares", "x * x", lambda x: x * x),
        ("absolute values", "Math.abs(x)", abs),
        ("nonnegative remainders modulo 4", "Math.floorMod(x, 4)", lambda x: x % 4),
        ("their signs (-1, 0 or 1)", "x < 0 ? -1 : x > 0 ? 1 : 0" if java
         else "x.compareTo(0)", lambda x: (x > 0) - (x < 0)),
        ("values clamped to [-3, 3]", "Math.min(3, Math.max(-3, x))",
         lambda x: min(3, max(-3, x))),
        ("the next even integer at or above each value", "x + Math.floorMod(x, 2)",
         lambda x: x + x % 2),
        ("their floor halves", "Math.floorDiv(x, 2)", lambda x: x // 2),
        ("distances to 3", "Math.abs(x - 3)", lambda x: abs(x - 3)),
        ("their cubes", "x * x * x", lambda x: x ** 3),
    ]
    samples = [[], [0], [-3, 2, 2, -3, -1, 3, 0, 8, -6], [1, 4, 4, 1, 7, 9, 11]]
    for i, (label, expr, project) in enumerate(projections):
        stream = (f"xs.stream().map(x -> {expr})" if java
                  else f"xs.asSequence().map {{ x -> {expr} }}")
        families = [
            ("rankLevels", "Return the three largest distinct results in descending order.",
             ".distinct().sorted(Comparator.reverseOrder()).limit(3)" if java
             else ".distinct().sortedDescending().take(3)", lambda a: sorted(set(a), reverse=True)[:3]),
            ("jumps", "Return differences (current minus previous) for adjacent results.",
             None, lambda a: [y - x for x, y in zip(a, a[1:])]),
            ("runningPeak", "Return the cumulative maxima, one per result.",
             None, lambda a: [max(a[:j + 1]) for j in range(len(a))]),
            ("debounce", "Collapse each consecutive run of equal results into one value.",
             None, lambda a: [x for x, _ in groupby(a)]),
            ("lowTail", "Discard the longest leading run of results below 3. Return the rest.",
             ".dropWhile(x -> x < 3)" if java else ".dropWhile { it < 3 }",
             lambda a: a[next((j for j, x in enumerate(a) if x >= 3), len(a)):]),
        ]
        for name, action, suffix, oracle in families:
            signature = (f"List<Integer> {name}(List<Integer> xs)" if java
                         else f"fun {name}(xs: List<Int>): List<Int>")
            if suffix:
                body = f"return {stream}{suffix}.toList()" + (";" if java else "")
            elif java:
                update = {
                    "jumps": "if (prev != null) out.add(value - prev);\n    prev = value;",
                    "runningPeak": "prev = prev == null ? value : Math.max(prev, value);\n    out.add(prev);",
                    "debounce": "if (!value.equals(prev)) out.add(value);\n    prev = value;",
                }[name]
                body = f"""List<Integer> out = new ArrayList<>();
Integer prev = null;
for (Integer value : {stream}.toList()) {{
    {update}
}}
return out;"""
            else:
                body = {
                    "jumps": f"return {stream}.zipWithNext {{ a, b -> b - a }}.toList()",
                    "runningPeak": f"return {stream}.runningReduce {{ a, b -> maxOf(a, b) }}.toList()",
                    "debounce": f"""val out = mutableListOf<Int>()
for (value in {stream}) {{
    if (value != out.lastOrNull()) out.add(value)
}}
return out""",
                }[name]
            request = ("Use " + ("a Stream" if java else "a Sequence")
                       + f" to transform integers in [-100, 100] into {label} in input order. {action}")
            yield _task(java, name, i, request, signature, body,
                        [(_literal(java, a), oracle(list(map(project, a)))) for a in samples])


def _labels(java):
    samples = [[], [None, None], ["", None, " A ", "a", "b", "  ", "c", " B ", "dx"],
               ["abc", "ABC", None, "ab", "b", "ABC", "", "bc", "ab", "x-y"],
               ["Aim", "C", " ac ", "B", "c", " C ", "b", "z", "aa", "cc", "a-b", None]]
    rules = [
        ("drop empty labels", "!s.isEmpty()" if java else "s.isNotEmpty()", bool),
        ("keep lengths at least two", "s.length() >= 2", lambda s: len(s) >= 2),
        ("exclude labels starting with a", '!s.startsWith("a")', lambda s: not s.startswith("a")),
        ("keep labels containing b", 's.contains("b")', lambda s: "b" in s),
        ("exclude labels ending with c", '!s.endsWith("c")', lambda s: not s.endswith("c")),
        ("keep only odd lengths", "s.length() % 2 == 1", lambda s: len(s) % 2),
        ("keep lengths below two", "s.length() < 2", lambda s: len(s) < 2),
        ("exclude labels containing a dash", '!s.contains("-")', lambda s: "-" not in s),
        ("keep labels starting with a", 's.startsWith("a")', lambda s: s.startswith("a")),
    ]
    for i, (rule, condition, keep) in enumerate(rules):
        if java:
            base = ("var labels = xs.stream().filter(Objects::nonNull)\n"
                    "    .map(s -> s.trim().toLowerCase(Locale.ROOT))\n"
                    f"    .filter(s -> {condition}).toList();\n")
        else:
            condition = condition.replace("length()", "length")
            base = ("val labels = xs.filterNotNull().map { it.trim().lowercase() }\n"
                    f"    .filter {{ s -> {condition} }}\n")
        families = [
            ("labelTrail", "Join first occurrences with a slash.",
             'return String.join("/", new LinkedHashSet<>(labels));',
             'return labels.distinct().joinToString("/")',
             lambda a: "/".join(dict.fromkeys(a))),
            ("repeatedLabel", "Return the first label to occur twice or # if none.",
             """Set<String> seen = new HashSet<>();
for (String s : labels) if (!seen.add(s)) return s;
return "#";""", 'val seen = mutableSetOf<String>()\nreturn labels.firstOrNull { !seen.add(it) } ?: "#"',
             lambda a: next((x for j, x in enumerate(a) if x in a[:j]), "#")),
            ("codeBook", "Return each label's zero-based index in the sorted distinct labels, in encounter order.",
             """var keys = labels.stream().distinct().sorted().toList();
return labels.stream().map(keys::indexOf).toList();""",
             "val keys = labels.distinct().sorted()\nreturn labels.map { keys.indexOf(it) }",
             lambda a: [sorted(set(a)).index(x) for x in a]),
            ("labelOffsets", "Return starting offsets of labels if concatenated without separators, including empty labels if kept.",
             """List<Integer> starts = new ArrayList<>();
int offset = 0;
for (String s : labels) {
    starts.add(offset);
    offset += s.length();
}
return starts;""", "return labels.scan(0) { n, s -> n + s.length }.dropLast(1)",
             lambda a: [sum(map(len, a[:j])) for j in range(len(a))]),
            ("singletons", "Return the labels occurring exactly once in encounter order.",
             "return labels.stream().filter(s -> Collections.frequency(labels, s) == 1).toList();",
             "val counts = labels.groupingBy { it }.eachCount()\nreturn labels.filter { counts[it] == 1 }",
             lambda a: [x for x in a if a.count(x) == 1]),
        ]
        for j, (name, action, jb, kb, oracle) in enumerate(families):
            result = "String" if j < 2 else ("List<String>" if j == 4 else
                                           "List<Integer>" if java else "List<Int>")
            signature = (f"{result} {name}(List<String> xs)" if java
                         else f"fun {name}(xs: List<String?>): {result}")
            request = ("Given printable ASCII labels, skip nulls, trim surrounding spaces, "
                       f"lowercase irrespective of locale, then {rule}. {action}")
            cases = []
            for xs in samples:
                labels = (s.strip().lower() for s in xs if s is not None)
                cases.append((_literal(java, xs), oracle(list(filter(keep, labels)))))
            yield _task(java, name, i, request, signature, base + (jb if java else kb), cases)


def _generic(java):
    samples = [
        ([7, 3, 3, 1, 2, 7, 8, 9, 1], 3),
        (["b", "z", "a", "z", "g", "a", "q"], "g"),
        ([], 5),
        ([3, 3, 3, 3], 3),
    ]
    modes = [
        ("below", "<", lambda x, p: x < p),
        ("above", ">", lambda x, p: x > p),
        ("different from", "!=", lambda x, p: x != p),
    ]
    orders = [
        ("original", "", lambda xs: xs),
        ("reverse input", ".reversed()", lambda xs: xs[::-1]),
        ("ascending", ".sorted()", sorted),
    ]
    for j, (relation, operator, match) in enumerate(modes):
        for k, (order, suffix, arrange) in enumerate(orders):
            if java:
                base = f"var items = xs.stream().filter(x -> x.compareTo(pivot) {operator} 0)"
                base += ".toList().reversed();\n" if k == 1 else suffix + ".toList();\n"
            else:
                base = f"val items = xs.filter {{ it.compareTo(pivot) {operator} 0 }}{suffix}\n"
            families = [
                ("interleavePivot", "Insert pivot between successive retained items.",
                 """List<T> out = new ArrayList<>();
for (T item : items) {
    if (!out.isEmpty()) out.add(pivot);
    out.add(item);
}
return out;""", """return buildList {
    items.forEachIndexed { i, x ->
        if (i > 0) add(pivot)
        add(x)
    }
}""", lambda a, p: [x for item in a for x in (p, item)][1:]),
                ("outerPairs", "Emit first, last, second, penultimate and so on, using each position exactly once.",
                 """List<T> out = new ArrayList<>();
for (int l = 0, r = items.size() - 1; l <= r; l++, r--) {
    out.add(items.get(l));
    if (l < r) out.add(items.get(r));
}
return out;""", """return List(items.size) { i ->
    items[if (i % 2 == 0) i / 2 else items.lastIndex - i / 2]
}""", lambda a, p: [a[i // 2 if i % 2 == 0 else -(i // 2) - 1] for i in range(len(a))]),
                ("rotateMiddle", "Move the first floor(n/2) retained items to the end as a block, where n is retained size.",
                 """List<T> out = new ArrayList<>(items);
Collections.rotate(out, -(out.size() / 2));
return out;""", "val mid = items.size / 2\nreturn items.drop(mid) + items.take(mid)",
                 lambda a, p: a[len(a) // 2:] + a[:len(a) // 2]),
                ("risingEdges", "Keep only items strictly greater than their immediate retained predecessor. Exclude the first.",
                 """List<T> out = new ArrayList<>();
for (int i = 1; i < items.size(); i++) {
    T x = items.get(i);
    if (x.compareTo(items.get(i - 1)) > 0) out.add(x);
}
return out;""", "return items.zipWithNext().filter { (a, b) -> b > a }.map { it.second }",
                 lambda a, p: [y for x, y in zip(a, a[1:]) if y > x]),
                ("lastPositions", "Retain only the last occurrence of each item by equality, in order of those last occurrences.",
                 """var unique = new LinkedHashSet<>(items.reversed());
return new ArrayList<T>(unique).reversed();""",
                 "return items.asReversed().distinct().reversed()",
                 lambda a, p: [x for i, x in enumerate(a) if x not in a[i + 1:]]),
            ]
            for name, action, jb, kb, oracle in families:
                signature = (f"<T extends Comparable<? super T>> List<T> {name}(List<? extends T> xs, T pivot)"
                             if java else f"fun <T : Comparable<T>> {name}(xs: List<T>, pivot: T): List<T>")
                request = (f"Using natural comparison, retain items {relation} pivot in {order} order. "
                           f"{action} Do not mutate xs.")
                cases = [(f"{_literal(java, xs)}, {_literal(java, pivot)}",
                          oracle(arrange([x for x in xs if match(x, pivot)]), pivot))
                         for xs, pivot in samples]
                yield _task(java, name, j * 3 + k, request, signature, base + (jb if java else kb), cases)


def _events(java):
    samples = [[], [None], [2, 5, None, -3, 0, None, None, 7], [-4, 1, -5, 7, 4, -2]]
    if java:
        types = """public sealed interface Event permits Shift, Reset {}
public record Shift(int amount) implements Event {}
public record Reset() implements Event {}

"""
        loop = """int level = 0;
List<Integer> trace = new ArrayList<>();
for (Event e : events) {
    level = switch (e) {
        case Shift s -> CHANGE;
        case Reset r -> RESET;
    };
    trace.add(level);
}
"""
    else:
        types = """sealed interface Event
data class Shift(val amount: Int) : Event
data object Reset : Event

"""
        loop = """var level = 0
val trace = events.map { e ->
    level = when (e) {
        is Shift -> CHANGE
        Reset -> RESET
    }
    level
}
"""
    shifts = [
        ("add its amount", "level + delta", lambda x, d: x + d),
        ("add its amount then clamp to zero from below", "Math.max(0, level + delta)",
         lambda x, d: max(0, x + d)),
        ("replace the level with the absolute difference between level and amount",
         "Math.abs(level - delta)", lambda x, d: abs(x - d)),
    ]
    resets = [
        ("clear the level to zero", "0", lambda x: 0),
        ("negate the level", "-level", lambda x: -x),
        ("halve the level rounding down", "Math.floorDiv(level, 2)", lambda x: x // 2),
    ]
    reports = [
        ("levelTrace", "Return the level after each event.",
         "return trace;", "return trace", lambda a: a),
        ("peakTimes", "Return zero-based event indices that set a new strict all-time high, including the initial zero as a baseline.",
         """int high = 0;
List<Integer> times = new ArrayList<>();
for (int i = 0; i < trace.size(); i++) {
    if (trace.get(i) > high) {
        high = trace.get(i);
        times.add(i);
    }
}
return times;""", """var high = 0
return trace.indices.filter { i ->
    (trace[i] > high).also { if (it) high = trace[i] }
}""", lambda a: [i for i, x in enumerate(a) if x > max([0] + a[:i])]),
        ("levelArea", "Sum absolute levels after each event.",
         "return trace.stream().mapToInt(Math::abs).sum();", "return trace.sumOf { Math.abs(it) }",
         lambda a: sum(map(abs, a))),
        ("zeroStreak", "Return the longest consecutive run of events ending at level zero.",
         """int longest = 0;
int run = 0;
for (int x : trace) {
    run = x == 0 ? run + 1 : 0;
    longest = Math.max(longest, run);
}
return longest;""", """var run = 0
return trace.maxOfOrNull { value ->
    run = if (value == 0) run + 1 else 0
    run
} ?: 0""", lambda a: max((len(list(g)) for v, g in groupby(a) if v == 0), default=0)),
        ("netTravel", "Sum the absolute changes in level, including the first change from zero.",
         """int total = 0;
int last = 0;
for (int x : trace) {
    total += Math.abs(x - last);
    last = x;
}
return total;""", "return (listOf(0) + trace).zipWithNext { a, b -> Math.abs(a - b) }.sum()",
         lambda a: sum(abs(x - y) for x, y in zip([0] + a, a))),
    ]
    for j, (shift, update, move) in enumerate(shifts):
        for k, (reset, expr, restore) in enumerate(resets):
            change = update.replace("delta", "s.amount()" if java else "e.amount")
            base = loop.replace("CHANGE", change).replace("RESET", expr)
            for n, (name, action, jb, kb, oracle) in enumerate(reports):
                signature = (("List<Integer>" if n < 2 else "int") + f" {name}(List<Event> events)"
                             if java else f"fun {name}(events: List<Event>): " + ("List<Int>" if n < 2 else "Int"))
                location = "inside Solution" if java else "at top level"
                request = (f"Define these types {location}:\n{types}Start at zero. On Shift, {shift}. "
                           f"On Reset, {reset}. {action} All arithmetic fits signed 32 bits.")
                cases = []
                for xs in samples:
                    events, trace = [], []
                    value = 0
                    for x in xs:
                        if x is None:
                            events.append("new Solution.Reset()" if java else "Reset")
                            value = restore(value)
                        else:
                            events.append(("new Solution." if java else "") + f"Shift({x})")
                            value = move(value, x)
                        trace.append(value)
                    args = ("List.of" if java else "listOf") + "(" + ", ".join(events) + ")"
                    cases.append((args, oracle(trace)))
                yield _task(java, name, j * 3 + k, request, signature, base + (jb if java else kb), cases, types)


def tasks():
    for category in (_streams, _labels, _generic, _events):
        for java in (True, False):
            yield from category(java)
