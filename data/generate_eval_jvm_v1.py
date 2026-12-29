"""Generate Java 21 and Kotlin 2.1 repair evaluations. Run live checks on an isolated host."""

import argparse
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from textwrap import indent

DATA = Path(__file__).resolve().parent
JAVA = ("records_sealed_pattern", "generics_wildcards", "streams_optionals", "concurrency_locks")
KOTLIN = ("null_safety_smartcast", "sealed_data_when", "generics_variance", "collections_sequences")


def task(lang, category, name, description, source, tests, variant=None):
    """Each «fix¦bug» marks a repair site. Keep the dry run dependency-free."""
    java = lang == "java"
    if java:
        source = (
            "import java.util.*;\nimport java.util.concurrent.*;\n"
            "import java.util.concurrent.atomic.*;\nimport java.util.concurrent.locks.*;\n\n"
            "public class Solution {\n" + indent(source, "    ") + "\n}"
        )
        tests = (
            "import java.util.*;\npublic class EvalTests {\n"
            "    public static void main(String[] args) throws Exception {\n"
            + indent(tests, "        ")
            + "\n    }\n}"
        )
    else:
        tests = "fun main() {\n" + indent(tests, "    ") + "\n}"
    fixed, broken = [re.sub(r"«([^¦»]*)¦([^»]*)»", lambda m, i=i: m[i], source) + "\n" for i in (1, 2)]
    if fixed == broken or any(c in fixed + broken for c in "«¦»"):
        raise ValueError(name)
    split = "eval" if variant is None else "train"
    key = f"{lang}_{split}_{name}"
    row = {
        "task_id": key,
        "category": category,
        "error_code": "REPAIR",
        "description": description,
        "broken_code": broken,
        "test_code": tests + "\n",
        "compiler_error": "",
        "reference_solution": fixed,
        "extra_files": {},
        "source": "synthetic_controlled",
        "license": "Apache-2.0",
        "solution_filename": "Solution.java" if java else "Solution.kt",
    }
    if variant is not None:
        row.update(family_id=name, task_id=f"{key}_{variant:02d}")
    return row


def java_eval():
    records, generic, streams, locks = JAVA

    def add(name, goal, body, checks):
        return task("java", category, name, goal, body, checks)

    category = records
    yield add(
        "span",
        "Reject inverted spans but allow equal endpoints.",
        "record Span(int a, int b) { Span { if (a «>¦>=» b) throw new IllegalArgumentException(); } }",
        """assert new Solution.Span(2, 2).a() == 2;
try { new Solution.Span(3, 1); assert false; } catch (IllegalArgumentException expected) {}""",
    )
    yield add(
        "snapshot",
        "Keep an immutable snapshot of the labels.",
        "record Labels(List<String> tags) { Labels { tags = «List.copyOf(tags)¦tags»; } }",
        """var t = new ArrayList<>(List.of("a"));
var labels = new Solution.Labels(t);
t.clear();
assert labels.tags().equals(List.of("a"));
try { labels.tags().clear(); assert false; } catch (UnsupportedOperationException expected) {}""",
    )
    yield add(
        "permits",
        "Permit both payment implementations.",
        """sealed interface Payment permits Cash«, Card¦» {}
record Cash(int cents) implements Payment {}
record Card(String id) implements Payment {}""",
        "assert Solution.Payment.class.getPermittedSubclasses().length == 2;",
    )
    yield add(
        "unpack",
        "Unpack a point and compute x minus y, returning zero otherwise.",
        """record Point(int x, int y) {}
static int delta(Object p) { return p instanceof Point(int x, int y) ? «x - y¦y - x» : 0; }""",
        "assert Solution.delta(new Solution.Point(7, 2)) == 5; assert Solution.delta(null) == 0;",
    )
    yield add(
        "nested",
        "Extract the identifier from a nested envelope pattern.",
        """record Key(int id) {}
record Envelope(Key key) {}
static int read(Object o) { return o instanceof Envelope(«Key(int id)¦int id») ? id : -1; }""",
        "assert Solution.read(new Solution.Envelope(new Solution.Key(8))) == 8; assert Solution.read(3) == -1;",
    )
    yield add(
        "guard",
        "Classify only positive integers as credits.",
        """static boolean credit(Object v) {
    return switch (v) {
        case Integer n when n «>¦>=» 0 -> true;
        default -> false;
    };
}""",
        'assert Solution.credit(1); assert !Solution.credit(0); assert !Solution.credit("1");',
    )
    yield add(
        "exhaust",
        "Evaluate both leaves and negations exhaustively.",
        """sealed interface Expr {}
record Lit(int n) implements Expr {}
record Neg(Expr inner) implements Expr {}
static int eval(Expr e) {
    return switch (e) {
        case Lit(int n) -> n;
        «case Neg(var child) -> -eval(child);¦»
    };
}""",
        "var x = new Solution.Lit(3); assert Solution.eval(x) == 3; assert Solution.eval(new Solution.Neg(x)) == -3;",
    )
    yield add(
        "normalize",
        "Trim the stored name in the compact constructor.",
        "record User(String name) { User { «name = ¦»name.strip(); } }",
        'assert new Solution.User(" abc ").name().equals("abc");',
    )
    yield add(
        "nullcase",
        "Return -1 for null, string length for strings and zero otherwise.",
        """static int measure(Object x) {
    return switch (x) {
        «case null -> -1;¦»
        case String s -> s.length();
        default -> 0;
    };
}""",
        'assert Solution.measure(null) == -1; assert Solution.measure("ab") == 2; assert Solution.measure(3) == 0;',
    )
    yield add(
        "scope",
        "Use flow scoping to check for nonblank strings.",
        "static boolean text(Object x) { return x instanceof String s «&&¦||» !s.isBlank(); }",
        'assert Solution.text("a"); assert !Solution.text(" "); assert !Solution.text(1);',
    )

    category = generic
    for name, goal, method, checks in [
        (
            "producer",
            "Read any list of numbers as doubles.",
            "static double head(List<«? extends Number¦Number»> xs) { return xs.getFirst().doubleValue(); }",
            "List<Integer> a = List.of(4); assert Solution.head(a) == 4; assert Solution.head(List.of(1.5)) == 1.5;",
        ),
        (
            "sink",
            "Append one integer to a compatible consumer.",
            "static void emit(List<? «super¦extends» Integer> out) { out.add(1); }",
            "var xs = new ArrayList<Number>(); Solution.emit(xs); assert xs.equals(List.of(1));",
        ),
        (
            "bound",
            "Return the larger naturally ordered value.",
            "static <T« extends Comparable<? super T>¦»> T larger(T a, T b) { return a.compareTo(b) > 0 ? a : b; }",
            'assert Solution.larger("b", "a").equals("b"); assert Solution.larger(1, 2) == 2;',
        ),
        (
            "capture",
            "Capture the list element type to rotate the head to the tail.",
            """static void cycle(List<?> xs) { move(xs); }
static «<T>¦» void move(List<«T¦?»> xs) { xs.add(xs.removeFirst()); }""",
            "var a = new ArrayList<>(List.of(1,2,3)); Solution.cycle(a); assert a.equals(List.of(2,3,1));",
        ),
        (
            "mapper",
            "Allow a function accepting a supertype of the input.",
            "static <T,R> R apply(T x, java.util.function.Function<«? super T¦? extends T», R> f) { return f.apply(x); }",
            'assert Solution.apply(12, Object::toString).equals("12");',
        ),
        (
            "factory",
            "Accept subtype suppliers and return their product.",
            "static <T> T make(java.util.function.Supplier<? «extends¦super» T> s) { return s.get(); }",
            "java.util.function.Supplier<Integer> s = () -> 7; assert Solution.<Number>make(s).intValue() == 7;",
        ),
        (
            "flatten",
            "Copy nested numeric lists into a flat list.",
            "static List<Number> flat(List<? extends List<«? extends Number¦Number»>> xs) { List<Number> r = new ArrayList<>(); xs.forEach(r::addAll); return r; }",
            "List<List<Integer>> a = List.of(List.of(1), List.of(2)); assert Solution.flat(a).equals(List.of(1,2));",
        ),
        (
            "compare",
            "Order strings with a comparator of any supertype.",
            "static boolean before(String a, String b, Comparator<? «super¦extends» String> c) { return c.compare(a,b) < 0; }",
            'Comparator<CharSequence> c = Comparator.comparingInt(CharSequence::length); assert Solution.before("a","bb",c);',
        ),
        (
            "lookup",
            "Read a numeric value from a subtype-valued map.",
            'static Number lookup(Map<String, ? «extends¦super» Number> m) { return m.get("n"); }',
            'Map<String, Long> m = Map.of("n", 9L); assert Solution.lookup(m).longValue() == 9;',
        ),
        (
            "reified",
            "Recognize lists of any element type at runtime.",
            "static boolean listed(Object o) { return o instanceof List<«?¦String»>; }",
            'assert Solution.listed(List.of(1)); assert !Solution.listed("a");',
        ),
    ]:
        yield add(name, goal, method, checks)

    category = streams
    for name, goal, expression, expected, empty in [
        ("distinct", "Count distinct values.", "«distinct().¦»count()", "3L", "0L"),
        (
            "positive",
            "Collect strictly positive values in order.",
            "filter(i -> i «>¦>=» 0).toList()",
            "List.of(3,3)",
            "List.of()",
        ),
        ("minimum", "Return the minimum or 99.", "«min¦max»(Integer::compare).orElse(99)", "-2", "99"),
        (
            "average",
            "Average the values or return zero.",
            "mapToInt(i -> i).average().orElse(«0¦1»)",
            "1.0",
            "0.0",
        ),
        ("product", "Multiply all elements with identity one.", "reduce(«1¦0», (a,b) -> a*b)", "0", "1"),
        (
            "prefix",
            "Take the initial positive run.",
            "«takeWhile¦filter»(i -> i > 0).toList()",
            "List.of(3)",
            "List.of()",
        ),
        (
            "first",
            "Double the first element using Optional.map.",
            "findFirst().«map¦flatMap»(i -> i*2)",
            "Optional.of(6)",
            "Optional.empty()",
        ),
        (
            "negative",
            "Check whether any element is negative.",
            "«anyMatch¦allMatch»(i -> i < 0)",
            "true",
            "false",
        ),
        (
            "join",
            "Join decimal values with commas.",
            'map(Object::toString).collect(java.util.stream.Collectors.joining("«,¦»"))',
            '"3,0,-2,3"',
            '""',
        ),
        (
            "partition",
            "Count occurrences of each value.",
            "collect(java.util.stream.Collectors.groupingBy(i -> i, java.util.stream.Collectors.«counting¦toList»()))",
            "Map.of(3,2L,0,1L,-2,1L)",
            "Map.of()",
        ),
    ]:
        yield add(
            name,
            goal,
            f"static Object {name}(List<Integer> xs) {{ return xs.stream().{expression}; }}",
            f"assert Solution.{name}(List.of(3,0,-2,3)).equals({expected});\nassert Solution.{name}(List.of()).equals({empty});",
        )

    category = locks
    for name, goal, field, action, checks in [
        (
            "ticket",
            "Issue consecutive tickets starting at zero.",
            "AtomicInteger a = new AtomicInteger()",
            "return a.«getAndIncrement¦incrementAndGet»();",
            "s.ticket() == 0 && s.ticket() == 1",
        ),
        (
            "once",
            "Allow exactly one successful claim.",
            "AtomicBoolean a = new AtomicBoolean()",
            "return a.compareAndSet(false, «true¦false»);",
            "s.once() && !s.once()",
        ),
        (
            "permit",
            "Consume a single available permit without blocking.",
            "Semaphore a = new Semaphore(1)",
            "return a.«tryAcquire¦availablePermits»();",
            "s.permit() && !s.permit()",
        ),
        (
            "arrival",
            "Signal one arrival and report remaining count.",
            "CountDownLatch a = new CountDownLatch(2)",
            "«a.countDown();¦» return a.getCount();",
            "s.arrival() == 1 && s.arrival() == 0",
        ),
        (
            "release",
            "Release the lock even on early return.",
            "ReentrantLock a = new ReentrantLock()",
            "a.lock(); try { return a.isHeldByCurrentThread(); } finally { «a.unlock();¦» }",
            "s.release() && !s.a.isLocked()",
        ),
        (
            "writer",
            "Acquire exclusive access and release it after checking ownership.",
            "ReentrantReadWriteLock a = new ReentrantReadWriteLock()",
            "var l = a.«writeLock¦readLock»(); l.lock(); try { return a.isWriteLockedByCurrentThread(); } finally { l.unlock(); }",
            "s.writer() && !s.a.isWriteLocked()",
        ),
        (
            "stamp",
            "Validate an optimistic read before any writes.",
            "StampedLock a = new StampedLock()",
            "long stamp = a.tryOptimisticRead(); return a.validate(«stamp¦0L»);",
            "s.stamp()",
        ),
        (
            "merge",
            "Accumulate two hits per call for key x.",
            "ConcurrentMap<String,Integer> a = new ConcurrentHashMap<>()",
            'return a.merge("x", 2, Integer::«sum¦max»);',
            "s.merge() == 2 && s.merge() == 4",
        ),
        (
            "drain",
            "Return and reset the accumulated total.",
            "LongAdder a = new LongAdder()",
            "return a.«sumThenReset¦sum»();",
            "s.drain() == 7 && s.drain() == 0",
        ),
        (
            "future",
            "Return the completed value plus one.",
            "CompletableFuture<Integer> a = CompletableFuture.completedFuture(5)",
            "return a.«thenApply¦thenCompose»(v -> v+1).join();",
            "s.future() == 6",
        ),
    ]:
        result = "long" if name in {"ticket", "arrival", "merge", "drain", "future"} else "boolean"
        setup = "s.a.add(7);" if name == "drain" else ""
        yield add(
            name,
            goal,
            f"final {field};\n{result} {name}() {{ {action} }}",
            f"var s = new Solution(); {setup}\nassert {checks};",
        )


def kotlin_eval():
    nullable, sealed, generic, collections = KOTLIN
    for name, goal, param, ret, expr, cases in [
        (
            "length",
            "Return length or zero.",
            "String?",
            "Int",
            "x«?.¦.»length ?: 0",
            [('"abc"', 3), ("null", 0)],
        ),
        (
            "parse",
            "Parse a decimal integer or return -1.",
            "String?",
            "Int",
            "x?.«toIntOrNull¦toInt»() ?: -1",
            [('"42"', 42), ('"bad"', -1), ("null", -1)],
        ),
        (
            "narrow",
            "Uppercase strings and ignore other objects.",
            "Any?",
            "String",
            'if (x «is¦!is» String) x.uppercase() else ""',
            [('"ab"', '"AB"'), ("2", '""')],
        ),
        ("safeCast", "Safely extract an Int.", "Any?", "Int?", "x «as?¦as» Int", [("3", 3), ('"a"', "null")]),
        (
            "initial",
            "Return the first character or a dash.",
            "String?",
            "Char",
            "x?.«firstOrNull¦first»() ?: '-'",
            [('""', "'-'"), ('"ab"', "'a'"), ("null", "'-'")],
        ),
        (
            "blank",
            "Treat null and whitespace as blank.",
            "String?",
            "Boolean",
            "x.«isNullOrBlank¦isNullOrEmpty»()",
            [(' " "', "true"), ("null", "true"), ('"a"', "false")],
        ),
        (
            "doubleEven",
            "Double even numbers and return null otherwise.",
            "Int?",
            "Int?",
            "x?.takeIf { it % 2 «==¦!=» 0 }?.let { it * 2 }",
            [("4", 8), ("1", "null"), ("null", "null")],
        ),
        (
            "total",
            "Sum the non-null elements.",
            "List<Int?>",
            "Int",
            "x.«filterNotNull().¦»sum()",
            [("listOf(1,null,2)", 3), ("emptyList()", 0)],
        ),
        (
            "nonempty",
            "Recognize nonempty lists of any type.",
            "Any?",
            "Boolean",
            "x is List<*> «&&¦||» x.isNotEmpty()",
            [("listOf(1)", "true"), ("null", "false"), ("emptyList<Int>()", "false")],
        ),
        (
            "fallback",
            "Default null to guest before trimming.",
            "String?",
            "String",
            '(x «?:¦&&» "guest").trim()',
            [("null", '"guest"'), ('" a "', '"a"')],
        ),
    ]:
        yield task(
            "kotlin",
            nullable,
            name,
            goal,
            f"fun {name}(x: {param}): {ret} = {expr}",
            "\n".join(f"assert({name}({x}) == {y})" for x, y in cases),
        )

    for name, goal, source, checks in [
        (
            "outcome",
            "Return the payload on success and -1 on failure.",
            """sealed interface ResultCode
data class Ok(val n: Int) : ResultCode
data object Failed : ResultCode
fun code(r: ResultCode) = when (r) {
    is Ok -> r.n
    «Failed -> -1¦»
}""",
            "assert(code(Ok(9)) == 9); assert(code(Failed) == -1)",
        ),
        (
            "copy",
            "Increment age without changing the name or original.",
            "data class Person(val name: String, val age: Int)\nfun older(p: Person) = p.copy(«age¦name» = p.age + 1)",
            'val p = Person("Jo",3); assert(older(p) == Person("Jo",4)); assert(p.age == 3)',
        ),
        (
            "destructure",
            "Compute width minus height using destructuring.",
            "data class Size(val w: Int, val h: Int)\nfun diff(s: Size): Int { val («w, h¦h, w») = s; return w - h }",
            "assert(diff(Size(5,2)) == 3); assert(diff(Size(1,4)) == -3)",
        ),
        (
            "equality",
            "Compare both coordinates structurally.",
            "«data ¦»class Pixel(val x: Int, val y: Int)",
            "assert(Pixel(1,2) == Pixel(1,2)); assert(Pixel(1,2) != Pixel(2,1))",
        ),
        (
            "component",
            "Expose both constructor properties in a data class.",
            "data class Entry(val id: Int, «val ¦»label: String)",
            'val (id, label) = Entry(2,"ok"); assert(id == 2 && label == "ok")',
        ),
        (
            "tree",
            "Count all leaves recursively.",
            """sealed class Tree
data object Leaf : Tree()
data class Fork(val a: Tree, val b: Tree) : Tree()
fun count(t: Tree): Int = when (t) {
    Leaf -> 1
    is Fork -> count(t.a) «+¦-» count(t.b)
}""",
            "assert(count(Fork(Leaf,Fork(Leaf,Leaf))) == 3); assert(count(Leaf) == 1)",
        ),
        (
            "signal",
            "Only Go permits passage.",
            """sealed interface Signal
data object Go : Signal
data object Stop : Signal
fun pass(s: Signal) = when (s) { Go -> true; Stop -> «false¦true» }""",
            "assert(pass(Go)); assert(!pass(Stop))",
        ),
        (
            "nullableState",
            "Distinguish missing, idle and active states.",
            """sealed interface State
data object Idle : State
data object Active : State
fun status(s: State?) = when (s) { Idle -> 0; Active -> 1«; null -> -1¦» }""",
            "assert(status(null) == -1); assert(status(Idle) == 0); assert(status(Active) == 1)",
        ),
        (
            "event",
            "Extract the text of a message or an empty string.",
            """sealed interface Event
data class Message(val text: String) : Event
data object End : Event
fun render(e: Event) = when (e) { «is ¦»Message -> e.text; End -> "" }""",
            'assert(render(Message("hi")) == "hi"); assert(render(End) == "")',
        ),
        (
            "default",
            "Default the retry count to three while supporting overrides.",
            "data class Request(val url: String, val retries: Int« = 3¦»)",
            'assert(Request("a").retries == 3); assert(Request("b",0).retries == 0)',
        ),
    ]:
        yield task("kotlin", sealed, name, goal, source, checks)

    for name, goal, source, checks in [
        (
            "covariant",
            "Allow widening read-only boxes.",
            "class Box<«out ¦»T>(val value: T)",
            "val b: Box<Int> = Box(2); val n: Box<Number> = b; assert(n.value.toInt() == 2)",
        ),
        (
            "contravariant",
            "Allow a general consumer to accept strings.",
            "fun interface Sink<«in ¦»T> { fun put(x: T) }",
            'val xs = mutableListOf<Any>(); val a = Sink<Any> { xs.add(it) }; val s: Sink<String> = a; s.put("x"); assert(xs.single() == "x")',
        ),
        (
            "project",
            "Read numbers from subtype arrays.",
            "fun read(a: Array<«out ¦»Number>) = a.first().toInt()",
            "val a = arrayOf(3,4); assert(read(a) == 3)",
        ),
        (
            "write",
            "Write an integer into a supertype array.",
            "fun write(a: Array<«in¦out» Int>) { a[0] = 7 }",
            "val a = arrayOf<Number>(2); write(a); assert(a.first().toInt() == 7)",
        ),
        (
            "star",
            "Return the size of a list of unknown type.",
            "fun size(a: Any) = if (a is List<«*¦String»>) a.size else -1",
            "assert(size(listOf(1,2)) == 2); assert(size(1) == -1)",
        ),
        (
            "reify",
            "Check the requested runtime type.",
            "inline fun <«reified ¦»T> matches(x: Any) = x is T",
            "assert(matches<Int>(1)); assert(!matches<String>(1))",
        ),
        (
            "bound",
            "Order comparable values.",
            "fun <T« : Comparable<T>¦»> less(a: T, b: T) = a < b",
            'assert(less(1,2)); assert(!less("z","a"))',
        ),
        (
            "nonNull",
            "Extract a non-null value from a nullable input.",
            "fun <T« : Any¦»> unwrap(v: T?): T = requireNotNull<T>(v)",
            'assert(unwrap("yes") == "yes"); assert(runCatching { unwrap<Int>(null) }.isFailure)',
        ),
        (
            "convert",
            "Transform the input to a distinct output type.",
            "fun <A,B> convert(x: A, f: (A) -> B): «B¦A» = f(x)",
            'assert(convert(12) { it.toString() } == "12")',
        ),
        (
            "transfer",
            "Copy integers to a mutable supertype list.",
            "fun transfer(src: List<Int>, dst: MutableList<«in¦out» Int>) { dst.addAll(src) }",
            "val a = mutableListOf<Number>(); transfer(listOf(1,2), a); assert(a == listOf(1,2))",
        ),
    ]:
        yield task("kotlin", generic, name, goal, source, checks)

    for name, goal, expr, result, empty in [
        ("unique", "Keep first occurrences.", "«distinct¦sorted»()", "listOf(3,1,2)", "emptyList<Int>()"),
        (
            "pairs",
            "Group into consecutive pairs including the remainder.",
            "«chunked¦windowed»(2)",
            "listOf(listOf(3,1),listOf(3,2),listOf(1))",
            "emptyList<List<Int>>()",
        ),
        (
            "gaps",
            "Return consecutive differences.",
            "zipWithNext { a,b -> «b-a¦a-b» }",
            "listOf(-2,2,-1,-1)",
            "emptyList<Int>()",
        ),
        (
            "odds",
            "Collect odd elements.",
            "filter { it % 2 «!=¦==» 0 }",
            "listOf(3,1,3,1)",
            "emptyList<Int>()",
        ),
        ("squares", "Sum squares.", "sumOf { it «*¦+» it }", "24", "0"),
        (
            "frequencies",
            "Count each value.",
            "groupingBy { it }.«eachCount¦count»()",
            "mapOf(1 to 2,2 to 1,3 to 2)",
            "emptyMap<Int,Int>()",
        ),
        (
            "largest",
            "Return the two largest values descending.",
            "«sortedDescending¦sorted»().take(2)",
            "listOf(3,3)",
            "emptyList<Int>()",
        ),
        (
            "suffix",
            "Discard the leading run above two.",
            "«dropWhile¦filterNot» { it > 2 }",
            "listOf(1,3,2,1)",
            "emptyList<Int>()",
        ),
        (
            "scan",
            "Return running totals starting at zero.",
            "runningFold(0) { a,b -> a «+¦-» b }",
            "listOf(0,3,4,7,9,10)",
            "listOf(0)",
        ),
        (
            "expand",
            "Flatten each value and its negative.",
            "«flatMap¦map» { listOf(it,-it) }",
            "listOf(3,-3,1,-1,3,-3,2,-2,1,-1)",
            "emptyList<Int>()",
        ),
    ]:
        tail = "" if name in {"squares", "frequencies"} else ".toList()"
        yield task(
            "kotlin",
            collections,
            name,
            goal,
            f"fun {name}(xs: List<Int>) = xs.asSequence().{expr}{tail}",
            f"assert({name}(listOf(3,1,3,2,1)) == {result})\nassert({name}(emptyList()) == {empty})",
        )


def verify(row):
    from verifier.java_sandbox import JavaTask, verify_java_candidate
    from verifier.kotlin_sandbox import KotlinTask, verify_kotlin_candidate

    cls, check = (
        (JavaTask, verify_java_candidate)
        if row["solution_filename"].endswith(".java")
        else (KotlinTask, verify_kotlin_candidate)
    )
    obj = cls.from_dict(row)
    for good, code in [(True, obj.reference_solution), (False, obj.broken_code)]:
        result = check(obj, code, is_raw_code=True, run_strict=good)
        diagnostic = result.check_stderr if not result.compile_pass else result.test_output
        if (
            result.infra_error
            or result.anti_cheat_triggered
            or not result.format_valid
            or diagnostic.startswith("TIMEOUT")
            or result.tests_pass != good
            or (good and not result.strict_clean)
            or (not good and not diagnostic)
        ):
            raise RuntimeError(f"{obj.task_id} reference={good}: {result}")
    row.update(error_code="TEST" if result.compile_pass else "COMPILE", compiler_error=diagnostic)


def generate(split, builder):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DATA)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    sys.path.insert(0, str(DATA.parent))
    for lang, categories, evaluation in [("java", JAVA, java_eval), ("kotlin", KOTLIN, kotlin_eval)]:
        held = list(evaluation())
        if Counter(r["category"] for r in held) != dict.fromkeys(categories, 10):
            raise ValueError(f"Invalid {lang} evaluation distribution")
        rows = builder(lang, held)
        for field in ("task_id", "broken_code", "reference_solution"):
            if len({r[field] for r in rows}) != len(rows):
                raise ValueError(f"Duplicate {lang} {field}")
        if not args.skip_verify:
            with ThreadPoolExecutor(args.workers) as pool:
                for i, _ in enumerate(pool.map(verify, rows), 1):
                    if i % 20 == 0:
                        print(f"{lang} verified {i}/{len(rows)}", flush=True)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        path = args.output_dir / f"{split}_{lang}_v1.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        print(f"{path}: {len(rows)} tasks", "(unverified)" if args.skip_verify else "(verified)")


if __name__ == "__main__":
    generate("eval", lambda lang, held: held)
