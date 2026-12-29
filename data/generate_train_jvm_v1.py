"""Generate 30 families of 20 JVM repairs per language, disjoint from evaluation."""

import operator
import re
from collections import Counter
from functools import reduce

if __package__:
    from .generate_eval_jvm_v1 import JAVA, KOTLIN, generate, task
else:
    from generate_eval_jvm_v1 import JAVA, KOTLIN, generate, task


def families(lang):
    """Substitute @ in each template and compute expected values independently."""
    java = lang == "java"
    records, generic, streams, locks = JAVA
    nullable, sealed, variance, collections = KOTLIN

    def pair(group, name, goal, j, k, cases):
        category = group[0 if java else 1]
        return category, name, goal, j if java else k, cases

    def model(name, goal, j, k, cases):
        return pair((records, sealed), name, goal, j, k, cases)

    yield model(
        "Tariff",
        "Charge @ per unit plus the base fee.",
        "record Tariff(int base) { int bill(int units) { return base «+¦-» units * @; } }",
        "data class Tariff(val base: Int) { fun bill(units: Int) = base «+¦-» units * @ }",
        lambda n: [("Tariff(5).bill(2)", 5 + 2 * n), ("Tariff(8).bill(0)", 8)],
    )
    yield model(
        "Gauge",
        "Clamp readings to the inclusive range 0 through @.",
        "record Gauge(int raw) { int level() { return Math.«min¦max»(@, Math.max(0, raw)); } }",
        "data class Gauge(val raw: Int) { fun level() = raw.«coerceIn¦coerceAtLeast»(0, @) }",
        lambda n: [("Gauge(-2).level()", 0), ("Gauge(99).level()", n), ("Gauge(1).level()", 1)],
    )
    yield model(
        "Tile",
        "Compute the area of a tile of fixed width @.",
        "record Tile(int height) { int area() { return height «*¦+» @; } }",
        "data class Tile(val height: Int) { fun area() = height «*¦+» @ }",
        lambda n: [("Tile(3).area()", 3 * n), ("Tile(0).area()", 0)],
    )
    yield model(
        "ClockFace",
        "Wrap signed positions around a dial of @ ticks.",
        "record ClockFace(int tick) { int position() { return «Math.floorMod(tick, @)¦tick % @»; } }",
        "data class ClockFace(val tick: Int) { fun position() = «tick.mod(@)¦tick % @» }",
        lambda n: [("ClockFace(-1).position()", n - 1), ("ClockFace(47).position()", 47 % n)],
    )
    yield model(
        "Window",
        "Check membership in the half-open window of length @.",
        "record Window(int start) { boolean has(int x) { return start <= x && x «<¦<=» start + @; } }",
        "data class Window(val start: Int) { fun has(x: Int) = x in start «until¦..» (start + @) }",
        lambda n: [
            ("Window(3).has(3)", True),
            (f"Window(3).has({3 + n})", False),
            ("Window(3).has(2)", False),
        ],
    )
    yield model(
        "Crate",
        "Round nonnegative item counts up to whole crates of @.",
        "record Crate(int items) { int needed() { return «Math.ceilDiv(items, @)¦items / @»; } }",
        "data class Crate(val items: Int) { fun needed() = (items «+ @ - 1¦») / @ }",
        lambda n: [("Crate(1).needed()", 1), (f"Crate({2 * n}).needed()", 2), ("Crate(0).needed()", 0)],
    )
    yield model(
        "Flag",
        "Test bit @ counting from the least significant bit as zero.",
        "record Flag(int mask) { boolean set() { return (mask «&¦|» (1 << @)) != 0; } }",
        "data class Flag(val mask: Int) { fun set() = (mask «and¦or» (1 shl @)) != 0 }",
        lambda n: [(f"Flag({1 << n}).set()", True), ("Flag(1).set()", False)],
    )
    yield model(
        "Vector",
        "Compute the Manhattan distance from (@, 0).",
        "record Vector(int x, int y) { int distance() { return Math.abs(x «-¦+» @) + Math.abs(y); } }",
        "data class Vector(val x: Int, val y: Int) { fun distance() = kotlin.math.abs(x «-¦+» @) + kotlin.math.abs(y) }",
        lambda n: [("Vector(-3,4).distance()", n + 7), (f"Vector({n},-1).distance()", 1)],
    )

    def typed(name, goal, j, k, cases):
        return pair((generic, variance), name, goal, j, k, cases)

    yield typed(
        "slot",
        "Read zero-based slot @ of a generic list.",
        "static <T> T slot(List<T> xs) { return xs.get(@«¦ - 1»); }",
        "fun <T> slot(xs: List<T>): T = xs[@«¦ - 1»]",
        lambda n: [("slot(RANGE)", n), ("slot(WORDS)", str(n))],
    )
    yield typed(
        "pad",
        "Return @ copies of a generic element.",
        "static <T> List<T> pad(T x) { return Collections.nCopies(@«¦ + 1», x); }",
        "fun <T> pad(x: T): List<T> = List(@«¦ + 1») { x }",
        lambda n: [('pad("a").SIZE', n), ("pad(7)[0]", 7)],
    )
    yield typed(
        "scale",
        "Multiply the integer part of any Number by @.",
        "static <T «extends Number¦»> int scale(T v) { return v.intValue() * @; }",
        "fun <T« : Number¦»> scale(v: T) = v.toInt() * @",
        lambda n: [("scale(2.75)", 2 * n), ("scale(-3)", -3 * n)],
    )
    yield typed(
        "width",
        "Check if a character sequence has length at least @.",
        "static <S extends CharSequence> boolean width(S s) { return s.length() «>=¦>» @; }",
        "fun <S : CharSequence> width(s: S) = s.length «>=¦>» @",
        lambda n: [(f'width("{"a" * n}")', True), ('width("")', False)],
    )
    yield typed(
        "priority",
        "Sort a copy by natural order and select zero-based rank @.",
        "static <T extends Comparable<? super T>> T priority(List<T> xs) { var a = new ArrayList<>(xs); a.«sort(null)¦sort(Collections.reverseOrder())»; return a.get(@); }",
        "fun <T : Comparable<T>> priority(xs: List<T>) = xs.«sorted¦sortedDescending»()[@]",
        lambda n: [("priority(DESC)", n), ("priority(RANGE)", n)],
    )
    yield typed(
        "tailItem",
        "Read the @th generic list item from the end, counting from one.",
        "static <T> T tailItem(List<T> a) { return a.get(a.size() - @«¦ + 1»); }",
        "fun <T> tailItem(a: List<T>) = a[a.size - @«¦ + 1»]",
        lambda n: [("tailItem(RANGE)", 24 - n), ("tailItem(WORDS)", str(24 - n))],
    )
    yield typed(
        "binding",
        "Associate a generic value with integer key @.",
        "static <V> Map<Integer,V> binding(V v) { return Map.of(«@, v¦v, @»); }",
        "fun <V> binding(v: V): Map<Int,V> = mapOf(«@ to v¦v to @»)",
        lambda n: [(f'binding("x").get({n})', "x"), (f"binding(9).get({n})", 9)],
    )

    # Independent Python oracles over boundary values, duplicates and empty lists.
    def pipeline(name, goal, j, k, oracle):
        def cases(n):
            return [
                (f"{name}(LIST({','.join(map(str, xs))}))", oracle(xs, n))
                for xs in ([n - 1, n, n + 1, n, -2, 0], [], [2, 3], list(range(24, -1, -1)))
            ]

        return pair(
            (streams, collections),
            name,
            goal,
            f"static int {name}(List<Integer> xs) {{ return xs.stream().{j}; }}",
            f"fun {name}(xs: List<Int>): Int = xs.asSequence().{k}",
            cases,
        )

    yield pipeline(
        "below",
        "Count entries strictly below @.",
        "filter(x -> x «<¦<=» @).mapToInt(x -> 1).sum()",
        "count { it «<¦<=» @ }",
        lambda xs, n: sum(x < n for x in xs),
    )
    yield pipeline(
        "dropSum",
        "Sum the entries after dropping the first @.",
        "«skip¦limit»(@).mapToInt(Integer::intValue).sum()",
        "«drop¦take»(@).sum()",
        lambda xs, n: sum(xs[n:]),
    )
    yield pipeline(
        "multiples",
        "Sum all multiples of @.",
        "filter(x -> x % @ «==¦!=» 0).reduce(0, Integer::sum)",
        "filter { it % @ «==¦!=» 0 }.sum()",
        lambda xs, n: sum(x for x in xs if x % n == 0),
    )
    yield pipeline(
        "excess",
        "Sum positive excesses over @.",
        "mapToInt(x -> Math.«max¦min»(0, x - @)).sum()",
        "sumOf { (it - @).«coerceAtLeast¦coerceAtMost»(0) }",
        lambda xs, n: sum(max(0, x - n) for x in xs),
    )
    yield pipeline(
        "search",
        "Find the first entry at least @ or return -1.",
        "filter(x -> x «>=¦>» @).findFirst().orElse(-1)",
        "firstOrNull { it «>=¦>» @ } ?: -1",
        lambda xs, n: next((x for x in xs if x >= n), -1),
    )
    yield pipeline(
        "smallestSum",
        "Sum the smallest @ entries, using all if shorter.",
        "«sorted().limit(@)¦limit(@).sorted()».mapToInt(x -> x).sum()",
        "«sorted().take(@)¦take(@).sorted()».sum()",
        lambda xs, n: sum(sorted(xs)[:n]),
    )
    yield pipeline(
        "checksum",
        "XOR all elements starting with seed @.",
        "mapToInt(Integer::intValue).reduce(@, (a,b) -> a «^¦+» b)",
        "fold(@) { a,b -> a «xor¦+» b }",
        lambda xs, n: reduce(operator.xor, xs, n),
    )
    yield pipeline(
        "distanceSum",
        "Sum absolute distances to @.",
        "mapToInt(x -> Math.abs(x «-¦+» @)).sum()",
        "sumOf { kotlin.math.abs(it «-¦+» @) }",
        lambda xs, n: sum(abs(x - n) for x in xs),
    )

    if java:
        for name, goal, field, body, oracle in [
            (
                "reserve",
                "Reserve @ units atomically and return the remaining balance.",
                "AtomicInteger a = new AtomicInteger(100)",
                "return a.«addAndGet¦getAndAdd»(-@);",
                lambda n, i: 100 - n * i,
            ),
            (
                "peak",
                "Track the largest observation starting at @.",
                "AtomicInteger a = new AtomicInteger(@)",
                "return a.accumulateAndGet(x, Math::«max¦min»);",
                lambda n, i: n if i == 1 else 50,
            ),
            (
                "swap",
                "Return the previous value on atomic exchange, initially @.",
                "AtomicInteger a = new AtomicInteger(@)",
                "return a.«getAndSet¦addAndGet»(x);",
                lambda n, i: n if i == 1 else 1,
            ),
            (
                "capacity",
                "Report free slots after inserting into a queue of capacity @.",
                "BlockingQueue<Integer> a = new ArrayBlockingQueue<>(@)",
                "a.add(x); return a.«remainingCapacity¦size»();",
                lambda n, i: n - i,
            ),
            (
                "batch",
                "Release @ permits per call and return the new count.",
                "Semaphore a = new Semaphore(0)",
                "a.release(«@¦@ - 1»); return a.availablePermits();",
                lambda n, i: i * n,
            ),
            (
                "locked",
                "Under a lock add @ times the input to the running total.",
                "int total; final Lock a = new ReentrantLock()",
                "a.lock(); try { total «+=¦=» x * @; return total; } finally { a.unlock(); }",
                lambda n, i: n if i == 1 else 51 * n,
            ),
            (
                "worker",
                "Increment a thread-local counter initialized to @ and return the new value.",
                "ThreadLocal<Integer> a = ThreadLocal.withInitial(() -> @)",
                "a.set(a.get() «+¦-» 1); return a.get();",
                lambda n, i: n + i,
            ),
        ]:
            if name in {"reserve", "batch", "worker"}:
                param, args = "", ("", "")
            else:
                param, args = "int x", ("1", "50")

            def calls(n, name=name, args=args, oracle=oracle):
                return [(f"s.{name}({x})", oracle(n, i)) for i, x in enumerate(args, 1)]

            yield locks, name, goal, f"{field};\nint {name}({param}) {{ {body} }}", calls
    else:
        for name, goal, param, expr, cases in [
            (
                "defaultInt",
                "Use @ only for missing integers.",
                "Int?",
                "x «?:¦+» @",
                lambda n: [("null", n), ("0", 0)],
            ),
            (
                "trimLimit",
                "Trim then take at most @ characters, preserving null.",
                "String?",
                "x?.trim()?.«take¦drop»(@)",
                lambda n: [
                    (' " abcdefghijklmnopqrstuvwxyz "', "abcdefghijklmnopqrstuvwxyz"[:n]),
                    ("null", None),
                ],
            ),
            (
                "safeIndex",
                "Return character @ as text or null for missing or short strings.",
                "String?",
                "x?.«getOrNull¦get»(@)?.toString()",
                lambda n: [
                    ('"abcdefghijklmnopqrstuvwxyz"', "abcdefghijklmnopqrstuvwxyz"[n]),
                    ('""', None),
                    ("null", None),
                ],
            ),
            (
                "limitAge",
                "Keep only ages at least @.",
                "Int?",
                "x?.«takeIf¦takeUnless» { it >= @ }",
                lambda n: [(str(n), n), ("1", None), ("null", None)],
            ),
            (
                "numberOr",
                "Convert numbers to Int, defaulting other inputs to @.",
                "Any?",
                "if (x «is¦!is» Number) x.toInt() else @",
                lambda n: [('"a"', n), ("1.5", 1), ("null", n)],
            ),
            (
                "missingCount",
                "Return list size or @ for a missing list.",
                "List<Int>?",
                "x«?.¦.»size ?: @",
                lambda n: [("null", n), ("emptyList()", 0), ("listOf(1)", 1)],
            ),
            (
                "radix",
                "Parse nullable text in base @, returning null on invalid input.",
                "String?",
                "x?.toIntOrNull(«@¦@ + 1»)",
                lambda n: [('"10"', n), ('"z"', None), ("null", None)],
            ),
        ]:

            def calls(n, name=name, cases=cases):
                return [(f"{name}({x})", y) for x, y in cases(n)]

            yield nullable, name, goal, f"fun {name}(x: {param}) = {expr}", calls


def checks(lang, category, cases):
    java = lang == "java"
    lines = ["var s = new Solution();"] if category == JAVA[3] else []
    for call, expected in cases:
        if category in (JAVA[0], KOTLIN[1]):
            call = ("new Solution." if java else "") + call
        elif java and category != JAVA[3]:
            call = "Solution." + call
        for token, values in [
            ("RANGE", range(24)),
            ("DESC", reversed(range(24))),
            ("WORDS", (f'"{i}"' for i in range(24))),
        ]:
            if token in call:
                call = call.replace(token, "LIST(" + ",".join(map(str, values)) + ")")
        call = call.replace("LIST(", "List.of(" if java else "listOf(")
        call = call.replace(".SIZE", ".size()" if java else ".size")
        if java:
            call = call.replace("[0]", ".get(0)")
        if isinstance(expected, str):
            value = f'"{expected}"'
        else:
            value = "null" if expected is None else str(expected).lower()
        lines.append(f"assert Objects.equals({call}, {value});" if java else f"assert({call} == {value})")
    return "\n".join(lines)


def build(lang, held):
    rows = []
    for category, name, goal, source, cases in families(lang):
        for n in range(2, 22):
            rows.append(
                task(
                    lang,
                    category,
                    name,
                    goal.replace("@", str(n)),
                    source.replace("@", str(n)),
                    checks(lang, category, cases(n)),
                    n,
                )
            )
    counts = Counter(r["family_id"] for r in rows)
    if len(counts) != 30 or set(counts.values()) != {20}:
        raise ValueError(counts)

    def shapes(tasks):
        return {
            re.sub(r"\s+", "", re.sub(r"\w+", "_", r[field]))
            for r in tasks
            for field in ("broken_code", "reference_solution")
        }

    overlap = shapes(rows) & shapes(held)
    if overlap:
        raise ValueError(f"{lang} evaluation overlap: {overlap}")
    print(f"{lang}: 30 families x 20, zero evaluation shape overlap")
    return rows


if __name__ == "__main__":
    generate("train", build)
