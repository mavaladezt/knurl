"""Clean-room JVM repair tasks. Expected results are computed outside the JVM."""
from textwrap import indent
from .spec import Task


def tasks():
    for i in range(9):
        for lang in ("java", "kotlin"):
            yield from _repairs(lang, i)


def _repairs(lang, i):
    java = lang == "java"
    n = i + 2

    def repair(family, description, j, k, fault, cases, imports=(), setup=""):
        header = "".join(f"import {p};\n" if java else f"import {p}\n" for p in imports)
        declaration = "public class Solution" if java else "object Solution"
        body = (j if java else k).replace("@", str(n))
        solution = header + declaration + " {\n" + indent(body, "    ") + "\n}"
        correct, wrong = (s.replace("@", str(n)) for s in fault)
        assert solution.count(correct) == 1, (family, lang, correct, solution)
        tests = [setup] if setup else []
        for call, expected in cases:
            expr = f"Solution.{call} == {expected}"
            tests.append(f"assert {expr};" if java else f"check({expr})")
        return Task(family, lang, i, description.replace("@", str(n)), solution,
                    "\n".join(tests), solution.replace(correct, wrong))

    # Incomplete inputs distinguish a genuine continuation from eager reads.
    future = "java.util.concurrent.CompletableFuture"
    cf = ("CompletableFuture<Integer>" if java else "CompletableFuture<Int>")
    imports = (future,)
    start = (f"var pending = new {future}<Integer>();" if java
             else f"val pending = {future}<Int>()")
    ready = f"{future}.completedFuture"
    ops = [
        ("double", "x * 2", lambda x: x*2),
        ("square", "x * x", lambda x: x*x),
        ("negate", "-x", lambda x: -x),
        ("take the absolute value of", "Math.abs(x)", abs),
        ("halve (truncate toward zero)", "x / 2", lambda x: int(x/2)),
        ("increment", "x + 1", lambda x: x+1),
        ("take the sign of", "Integer.signum(x)", lambda x: (x>0)-(x<0)),
        ("keep the low byte of", "x & 255" if java else "x and 255", lambda x: x & 255),
        ("cube", "x * x * x", lambda x: x**3),
    ]
    verb, transform, f = ops[i]
    yield repair(
        "future_map", f"Without blocking, {verb} the input value, then add a service fee of @. Propagate failures.",
        f"public static {cf} bill({cf} in) {{\n    return in.thenApply(x -> ({transform}) + @);\n}}",
        f"fun bill(input: {cf}): {cf} = input.thenApply {{ x -> ({transform}) + @ }}",
        ("+ @", "- @"),
        [("bill(pending).isDone" + ("()" if java else ""), "false")] +
        [(f"bill({ready}({x})).join()", f(x)+n) for x in (-7, 0, 13)], imports, start)

    yield repair(
        "future_join", "Combine two futures without waiting on the caller thread. Return the first value minus @ times the second.",
        f"public static {cf} credit({cf} a, {cf} b) {{\n    return a.thenCombine(b, (x, y) -> x - @ * y);\n}}",
        f"fun credit(a: {cf}, b: {cf}) = a.thenCombine(b) {{ x, y -> x - @ * y }}",
        ("x - @ * y", "(x - y) * @"),
        [(f"credit({ready}(4), pending).isDone" + ("()" if java else ""), "false")] +
        [(f"credit({ready}({x}), {ready}({y})).join()", x-n*y)
         for x, y in ((4, 1), (-1, 3), (0, -5))], imports, start)

    yield repair(
        "future_recovery", "Map any exceptional completion to -@, preserving all successful values. Do not block.",
        f"public static {cf} recover({cf} f) {{\n    return f.exceptionally(e -> -@);\n}}",
        f"fun recover(f: {cf}) = f.exceptionally {{ -@ }}",
        ("-@", "@"),
        [("recover(pending).join()", -n)] +
        [(f"recover({ready}({x})).join()", x) for x in (-42, 0, 20)], imports,
        start + "\npending.completeExceptionally(IllegalStateException());".replace(
            "IllegalStateException", "new IllegalStateException" if java else "IllegalStateException"))

    atomic = "java.util.concurrent.atomic.AtomicInteger"
    yield repair(
        "atomic_reservation", "Atomically reserve a block of @ tickets. Return the first reserved ticket (old counter value).",
        "public static int reserve(AtomicInteger next) {\n    return next.getAndAdd(@);\n}",
        "fun reserve(next: AtomicInteger): Int = next.getAndAdd(@)",
        ("getAndAdd", "addAndGet"),
        [("reserve(counter)", 13+n*m) for m in range(3)] +
        [("reserve(counter)", 13+3*n)], (atomic,),
        f"var counter = new {atomic}(13);" if java else f"val counter = {atomic}(13)")

    cmap = "java.util.concurrent.ConcurrentHashMap"
    yield repair(
        "atomic_tally", "Increment the count for key by @ atomically, treating missing counts as zero. Return the updated count.",
        "public static int hit(ConcurrentHashMap<String, Integer> map, String key) {\n"
        "    return map.merge(key, @, (a, b) -> a + b);\n}",
        "fun hit(map: ConcurrentHashMap<String, Int>, key: String) = map.merge(key, @) { a, b -> a + b }",
        ("a + b", "a - b"),
        [('hit(counts, "a")', n), ('hit(counts, "b")', n), ('hit(counts, "a")', 2*n),
         ('hit(counts, "a")', 3*n)], (cmap,),
        f"var counts = new {cmap}<String, Integer>();" if java else f"val counts = {cmap}<String, Int>()")

    yield repair(
        "reader_eof", "Read exactly one UTF-16 code unit from the supplied Reader. Return -@ on EOF and propagate I/O errors.",
        "public static int read(java.io.Reader source) throws java.io.IOException {\n"
        "    int c = source.read();\n    return c < 0 ? -@ : c;\n}",
        "fun read(source: java.io.Reader): Int {\n    val c = source.read()\n    return if (c < 0) -@ else c\n}",
        ("c < 0", "c <= 0"),
        [("read(source)", x) for x in (0, 65, -n, -n)],
        setup=('var source = new java.io.StringReader("\\0A");' if java
               else 'val source = java.io.StringReader("\\u0000A")'))

    yield repair(
        "checked_uri", "Parse a URI with java.net.URI. Return 1 for absolute, 0 for relative, and -@ on syntax errors.",
        "public static int classify(String s) {\n    try {\n        return new java.net.URI(s).isAbsolute() ? 1 : 0;\n"
        "    } catch (java.net.URISyntaxException e) {\n        return -@;\n    }\n}",
        "fun classify(s: String): Int = try {\n    if (java.net.URI(s).isAbsolute) 1 else 0\n"
        "} catch (e: java.net.URISyntaxException) {\n    -@\n}",
        ("-@", "0"),
        [('classify("urn:a")', 1), ('classify("/b")', 0), ('classify("a b")', -n),
         ('classify("%")', -n)])

    yield repair(
        "overflow_sentinel", "Multiply a signed 32-bit input by @. Return zero on overflow of a signed 32-bit result.",
        "public static int scale(int x) {\n    try {\n        return Math.multiplyExact(x, @);\n"
        "    } catch (ArithmeticException e) {\n        return 0;\n    }\n}",
        "fun scale(x: Int): Int = try {\n    Math.multiplyExact(x, @)\n} catch (e: ArithmeticException) {\n    0\n}",
        ("Math.multiplyExact(x, @)", "x * @"),
        [(f"scale({x})", x*n if -2**31 <= x*n < 2**31 else 0)
         for x in (-2147483647, -2, 0, 2147483647//n, 2147483647//n+1)])

    yield repair(
        "exception_translation", "Read a decimal Int via Integer.parseInt. Translate NumberFormatException "
        "to IllegalStateException with message E@ and preserve the original cause.",
        'public static int decode(String s) {\n    try {\n        return Integer.parseInt(s);\n'
        '    } catch (NumberFormatException e) {\n        throw new IllegalStateException("E@", e);\n    }\n}',
        'fun decode(s: String): Int = try {\n    s.toInt()\n} catch (e: NumberFormatException) {\n'
        '    throw IllegalStateException("E@", e)\n}',
        ('"E@", e', '"E@"'),
        [('decode("-3")', -3), ('decode("+40")', 40)],
        setup=(f'try {{ Solution.decode("bad"); throw new AssertionError(); }} catch (IllegalStateException ex) {{\n'
               f'    assert ex.getCause() instanceof NumberFormatException; assert "E{n}".equals(ex.getMessage());\n}}'
               if java else f'try {{ Solution.decode("bad"); error("expected E{n}") }} catch (ex: IllegalStateException) {{\n'
               f'    check(ex.cause is NumberFormatException && ex.message == "E{n}")\n}}'))

    yield repair(
        "array_default", "Read the element at the given zero-based index. Fall back to @ for any invalid index.",
        "public static int lookup(int[] a, int i) {\n    return i < 0 || i >= a.length ? @ : a[i];\n}",
        "fun lookup(a: IntArray, i: Int): Int = a.getOrElse(i) { @ }",
        ("i >= a.length", "i > a.length") if java else ("{ @ }", "{ -@ }"),
        [(f"lookup({a}, {idx})", answer)
         for a in (["new int[]{13, -7}"] if java else ["intArrayOf(13, -7)"])
         for idx, answer in [(-1, n), (0, 13), (1, -7), (2, n)]])

    def strings(*pairs):
        return [(f'parse("{s}")', expected) for s, expected in pairs]

    yield repair(
        "radix_decode", "Decode a signed Int in base @ with Integer.parseInt. Return 99 for malformed or out-of-range input.",
        "public static int parse(String s) {\n    try {\n        return Integer.parseInt(s, @);\n"
        "    } catch (NumberFormatException e) {\n        return 99;\n    }\n}",
        "fun parse(s: String): Int = s.toIntOrNull(@) ?: 99",
        (", @", f", {n+1}") if java else ("(@)", f"({n+1})"),
        strings(("10", n), ("-101", -n*n-1), ("", 99), ("a", 99), ("1"*40, 99)))

    yield repair(
        "field_count", "Validate exactly @ comma-separated fields including empty fields. Return 1 on a match and 0 otherwise.",
        'public static int parse(String s) {\n    return s.split(",", -1).length == @ ? 1 : 0;\n}',
        'fun parse(s: String) = if (s.split(",").size == @) 1 else 0',
        ('",", -1', '","') if java else ('.size == @', '.size >= @'),
        strings(("", 0), (","*(n-1), 1), (","*n, 0), ("a,"*(n-1)+"b", 1)))

    yield repair(
        "assignment_scan", "Scan semicolon-separated key=value entries. Return the UTF-16 length of the first "
        "value for key k@, or -1 if missing. Values can contain equals signs. Match literally.",
        'public static int parse(String s) {\n    String prefix = "k@=";\n    for (String part : s.split(";")) {\n'
        '        if (part.startsWith(prefix)) return part.length() - prefix.length();\n    }\n    return -1;\n}',
        'fun parse(s: String): Int {\n    val prefix = "k@="\n    for (part in s.split(";")) {\n'
        '        if (part.startsWith(prefix)) return part.length - prefix.length\n    }\n    return -1\n}',
        ("startsWith", "contains"),
        strings(("", -1), (f"xk{n}=a", -1), (f"k{n}=", 0), (f"x=b;k{n}=a=b;k{n}=xy", 3)))

    yield repair(
        "nesting_limit", "Check balanced parentheses with maximum depth @ inclusive. Ignore other characters. Return 1 for valid and 0 otherwise.",
        "public static int parse(String s) {\n    int depth = 0;\n    for (char c : s.toCharArray()) {\n"
        "        if (c == '(') depth++;\n        if (c == ')') depth--;\n"
        "        if (depth < 0 || depth > @) return 0;\n    }\n    return depth == 0 ? 1 : 0;\n}",
        "fun parse(s: String): Int {\n    var depth = 0\n    for (c in s) {\n"
        "        if (c == '(') depth++\n        if (c == ')') depth--\n"
        "        if (depth < 0 || depth > @) return 0\n    }\n    return if (depth == 0) 1 else 0\n}",
        ("depth > @", "depth >= @"),
        strings(("(", 0), (")(", 0), ("(a)()", 1), ("("*n+")"*n, 1), ("("*(n+1)+")"*(n+1), 0)))

    yield repair(
        "literal_token", "Find the first literal token [@] in text. Return the UTF-16 offset just after it, or -1 if absent.",
        'public static int parse(String s) {\n    String token = "[@]";\n    int pos = s.indexOf(token);\n'
        '    return pos < 0 ? -1 : pos + token.length();\n}',
        'fun parse(s: String): Int {\n    val token = "[@]"\n    val pos = s.indexOf(token)\n'
        '    return if (pos < 0) -1 else pos + token.length\n}',
        ("indexOf", "lastIndexOf"),
        strings(("", -1), (str(n), -1), (f"[{n}][{n}]", len(str(n))+2), (f"a[{n}]", len(str(n))+3)))

    # Multi-class collaboration faults: nested types keep the single-file API.
    yield repair(
        "parcel_billing", "Parcel weights are nonnegative grams under one million. Invoice charges one unit per started "
        "block of @ grams, including zero units for zero grams. Repair the collaboration while keeping the nested types.",
        "public record Parcel(int grams) {}\npublic static class Invoice {\n"
        "    int units(Parcel p) { return (p.grams() + @ - 1) / @; }\n}\n"
        "public static int bill(int grams) { return new Invoice().units(new Parcel(grams)); }",
        "data class Parcel(val grams: Int)\nclass Invoice {\n    fun units(p: Parcel) = (p.grams + @ - 1) / @\n}\n"
        "fun bill(grams: Int) = Invoice().units(Parcel(grams))",
        (" + @ - 1", ""),
        [(f"bill({x})", (x+n-1)//n) for x in (0, 1, n, n+1, 31)])

    yield repair(
        "quota_transfer", "Transfer up to @ units from a source wallet into a recipient with initial balance 4. "
        "Return the recipient balance. The source is nonnegative. Preserve both nested types.",
        "static class Wallet {\n    int balance;\n    Wallet(int initial) { balance = initial; }\n}\n"
        "static class Transfer {\n    void move(Wallet src, Wallet dst) {\n"
        "        int amount = Math.min(@, src.balance);\n        src.balance -= amount;\n        dst.balance += amount;\n    }\n}\n"
        "public static int after(int source) {\n    Wallet dst = new Wallet(4);\n"
        "    new Transfer().move(new Wallet(source), dst);\n    return dst.balance;\n}",
        "class Wallet(var balance: Int)\nclass Transfer {\n    fun move(src: Wallet, dst: Wallet) {\n"
        "        val amount = Math.min(@, src.balance)\n        src.balance -= amount\n        dst.balance += amount\n    }\n}\n"
        "fun after(source: Int): Int {\n    val dst = Wallet(4)\n    Transfer().move(Wallet(source), dst)\n    return dst.balance\n}",
        ("Math.min", "Math.max"),
        [(f"after({x})", 4+min(n,x)) for x in (0, 1, n, 40)])

    yield repair(
        "sensor_alarm", "The sensor has a positive bias of @ units. Correct the reading before checking the inclusive alarm "
        "threshold of 50. Keep Sensor and Alarm separate. Inputs range from 0 to 100.",
        "record Sensor(int raw) {\n    int adjusted() { return raw - @; }\n}\n"
        "static class Alarm {\n    boolean sounds(Sensor s) { return s.adjusted() >= 50; }\n}\n"
        "public static boolean alert(int x) { return new Alarm().sounds(new Sensor(x)); }",
        "data class Sensor(val raw: Int) {\n    fun adjusted() = raw - @\n}\n"
        "class Alarm {\n    fun sounds(s: Sensor) = s.adjusted() >= 50\n}\n"
        "fun alert(x: Int) = Alarm().sounds(Sensor(x))",
        ("raw - @", "raw + @"),
        [(f"alert({x})", str(x>=50+n).lower()) for x in (0, 50, 49+n, 50+n, 100)])

    yield repair(
        "nested_dispatch", "Keep both implementations of Rate. Choose the member rate of @ per unit when member is true, "
        "otherwise charge 15 per unit.",
        "interface Rate { int cost(int units); }\n"
        "static class Member implements Rate { public int cost(int units) { return units * @; } }\n"
        "static class Guest implements Rate { public int cost(int units) { return units * 15; } }\n"
        "public static int charge(boolean member, int units) {\n    Rate r = member ? new Member() : new Guest();\n"
        "    return r.cost(units);\n}",
        "interface Rate { fun cost(units: Int): Int }\n"
        "class Member : Rate { override fun cost(units: Int) = units * @ }\n"
        "class Guest : Rate { override fun cost(units: Int) = units * 15 }\n"
        "fun charge(member: Boolean, units: Int): Int {\n    val r: Rate = if (member) Member() else Guest()\n"
        "    return r.cost(units)\n}",
        ("= member ?", "= !member ?") if java else ("if (member)", "if (!member)"),
        [(f"charge({flag}, {units})", units*rate)
         for flag, rate in (("true", n), ("false", 15)) for units in (0, 1, 13)])

    yield repair(
        "page_locator", "For a zero-based nonnegative item index find its one-based position within its page. "
        "Each page has @ slots. Preserve the Page and Cursor types.",
        "record Page(int size) {\n    int offset(int index) { return index % size; }\n}\n"
        "record Cursor(Page page, int index) {\n    int position() { return page.offset(index) + 1; }\n}\n"
        "public static int locate(int index) { return new Cursor(new Page(@), index).position(); }",
        "data class Page(val size: Int) { fun offset(index: Int) = index % size }\n"
        "data class Cursor(val page: Page, val index: Int) { fun position() = page.offset(index) + 1 }\n"
        "fun locate(index: Int) = Cursor(Page(@), index).position()",
        ("index % size", "index / size"),
        [(f"locate({x})", x%n+1) for x in (0, 1, n-1, n, 91)])
