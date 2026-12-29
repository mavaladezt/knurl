"""Byte-stream tasks. Python oracles are independent of the Zig implementations."""

import itertools
import random
import textwrap
from collections import Counter
from dataclasses import dataclass
from functools import reduce
from math import gcd

SYSTEM = "You are a zig specialist. Return only the complete solution.zig in one zig code block."
IMPORT = 'const std = @import("std");\n'
CASES = [
    [],
    [0],
    [255],
    [1, 2, 3],
    [5, 5, 5, 5],
    [255, 0, 255, 0],
    [0, 1, 2, 8, 16, 32, 64, 128, 255],
    list(b"23058"),
    list(b"abcabccba"),
    [9, 1, 9, 3, 9, 1, 2, 2, 2, 9, 9, 9, 9],
    list(range(256)),
]
_rng = random.Random(814)
CASES += [_rng.choices(range(256), k=n) for n in (2, 7, 17, 41)]


@dataclass(frozen=True)
class Task:
    family: str
    variant: int
    prompt: str
    code: str
    tests: str

    @property
    def key(self):
        return f"zig_r2_{self.family}_{self.variant}"

    def messages(self):
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": self.prompt},
        ]


# Each stream encoding is applied before the family-specific algorithm.
ENCODINGS = [
    (
        "with the high nibble XORed into the low nibble",
        "b ^ (b >> 4)",
        lambda b: b ^ (b >> 4),
    ),
    ("unchanged", "b", lambda b: b),
    (
        "with nibbles swapped",
        "std.math.rotl(u8, b, 4)",
        lambda b: b // 16 + b % 16 * 16,
    ),
    ("with bits reversed", "@bitReverse(b)", lambda b: int(f"{b:08b}"[::-1], 2)),
    ("in reflected Gray code", "b ^ (b >> 1)", lambda b: b ^ (b >> 1)),
    ("complemented", "~b", lambda b: 255 - b),
    (
        "rotated left one bit",
        "std.math.rotl(u8, b, 1)",
        lambda b: (b * 2) % 256 + b // 128,
    ),
    ("multiplied by 17 modulo 256", "b *% 17", lambda b: b * 17 % 256),
    ("XORed with 0xA5", "b ^ 0xa5", lambda b: b ^ 165),
    ("with the sign bit flipped", "b ^ 128", lambda b: b ^ 128),
    ("incremented modulo 256", "b +% 1", lambda b: (b + 1) % 256),
    (
        "with the low nibble XORed into the high nibble",
        "b ^ (b << 4)",
        lambda b: b ^ ((b % 16) * 16),
    ),
    (
        "with adjacent bits exchanged",
        "((b & 85) << 1) | ((b & 170) >> 1)",
        lambda b: (b & 85) * 2 + (b & 170) // 2,
    ),
]


def task(
    name, i, desc, body, oracle, *, alloc=False, extra="", repair=False, errors=False
):
    label, expr, convert = ENCODINGS[i]
    signature = (
        f"pub fn {name}("
        + ("arena: std.mem.Allocator, " if alloc else "")
        + "data: []const u8) !u64"
    )
    code = IMPORT + f"fn decode(b: u8) u8 {{ return {expr}; }}\n" + extra
    code += signature + " {\n" + textwrap.indent(body, "    ") + "\n}\n"
    prompt = (
        f"Implement {signature} in solution.zig for Zig 0.14.0. "
        f"Interpret each input byte {label}. {desc} Input length is at most 4096. "
        "All indices start at zero. Return the integer result. Format with zig fmt."
    )
    if alloc:
        prompt += " Use the supplied allocator, propagate allocation errors and release all storage on every path."
    if repair:
        broken = code.replace("for (data", "for (data[1..]", 1)
        assert broken != code
        prompt += (
            "\nRepair this implementation which skips the first byte and crashes on empty input.\n```zig\n"
            + broken
            + "```"
        )
    tests = (
        IMPORT
        + 'const s = @import("solution.zig");\ntest "stream boundaries and mixed inputs" {\n'
    )
    # Exercise successful parsing and rare events even under non-identity encodings.
    inverse = {convert(x): x for x in range(256)}
    assert len(inverse) == 256
    probes = [
        b"0",
        b"00123",
        b"9999999999",
        b"8a",
        b"21",
        bytes([1, 2, 3, 2, 128]),
        bytes([17, 255, 240, 15, 17]),
        bytes([0, 0, 0, 1, 1, 1, 1]),
    ]
    for values in CASES + [[inverse[x] for x in probe] for probe in probes]:
        expected = oracle(list(map(convert, values)))
        call = f"s.{name}(" + ("std.testing.allocator, " if alloc else "")
        call += "&[_]u8{" + ",".join(map(str, values)) + "})"
        if expected is None:
            assert errors
            tests += f"    try std.testing.expectError(error.Invalid, {call});\n"
        else:
            assert 0 <= expected < 2**64
            tests += (
                f"    try std.testing.expectEqual(@as(u64, {expected}), try {call});\n"
            )
    return Task(name, i, prompt, code, tests + "}\n")


def pairs(a):
    return itertools.pairwise(a)


def stock(i):
    def make(*args, **kw):
        return task(args[0], i, *args[1:], **kw)

    # Element-wise reductions.
    for name, desc, expr, fn in [
        ("population", "set bits", "@popCount(x)", int.bit_count),
        (
            "prefixZeros",
            "leading zero bits (8 for zero)",
            "@clz(x)",
            lambda x: 8 - x.bit_length(),
        ),
        (
            "suffixZeros",
            "trailing zero bits (8 for zero)",
            "@ctz(x)",
            lambda x: 8 if not x else (x & -x).bit_length() - 1,
        ),
        ("quadratic", "squares", "@as(u64, x) * x", lambda x: x * x),
        (
            "triangles",
            "triangular numbers x*(x+1)/2",
            "@as(u64, x) * (@as(u64, x) + 1) / 2",
            lambda x: x * (x + 1) // 2,
        ),
        (
            "decimalWeight",
            "decimal digit sums",
            "x/100 + x/10%10 + x%10",
            lambda x: sum(map(int, str(x))),
        ),
        (
            "pageWaste",
            "padding bytes needed to round each value up to a multiple of 16",
            "(16 - x%16)%16",
            lambda x: -x % 16,
        ),
        (
            "midDistance",
            "absolute distances from 128",
            "if (x >= 128) x-128 else 128-x",
            lambda x: abs(x - 128),
        ),
        (
            "nibbleProduct",
            "products of upper and lower nibbles",
            "(x >> 4) * (x & 15)",
            lambda x: x // 16 * (x % 16),
        ),
        (
            "unaryLength",
            "bit lengths including one terminating bit",
            "9 - @as(u8, @clz(x))",
            lambda x: x.bit_length() + 1,
        ),
    ]:
        yield make(
            name,
            "Sum the " + desc + " over all bytes.",
            f"var total: u64 = 0;\nfor (data) |b| {{\n    const x = decode(b);\n    total += {expr};\n}}\nreturn total;",
            lambda a, fn=fn: sum(map(fn, a)),
            repair=name in ("quadratic", "decimalWeight"),
        )

    for name, desc, pred, fn in [
        (
            "oneHot",
            "nonzero powers of two",
            "x != 0 and x & (x-1) == 0",
            lambda x: x.bit_count() == 1,
        ),
        ("asciiDigit", "ASCII digits", "std.ascii.isDigit(x)", lambda x: 48 <= x <= 57),
        (
            "asciiSpace",
            "ASCII whitespace (9 through 13 or 32)",
            "(x>=9 and x<=13) or x==32",
            lambda x: x in [9, 10, 11, 12, 13, 32],
        ),
        (
            "oddParity",
            "values with odd bit parity",
            "@popCount(x)%2 == 1",
            lambda x: x.bit_count() % 2,
        ),
        (
            "mirrorBits",
            "bit palindromes",
            "x == @bitReverse(x)",
            lambda x: f"{x:08b}" == f"{x:08b}"[::-1],
        ),
        (
            "utfContinuation",
            "UTF-8 continuation bytes",
            "x & 0xc0 == 0x80",
            lambda x: 128 <= x < 192,
        ),
        (
            "bcd",
            "valid packed BCD bytes",
            "x>>4 < 10 and x&15 < 10",
            lambda x: x // 16 < 10 and x % 16 < 10,
        ),
        (
            "multipleSeven",
            "multiples of seven including zero",
            "x%7 == 0",
            lambda x: x % 7 == 0,
        ),
    ]:
        yield make(
            name,
            "Count " + desc + ".",
            f"var count: usize = 0;\nfor (data) |b| {{\n    const x = decode(b);\n    if ({pred}) count += 1;\n}}\nreturn count;",
            lambda a, fn=fn: sum(map(fn, a)),
            repair=name in ("bcd", "oneHot"),
        )

    for name, desc, expr, fn in [
        ("rises", "count strict increases", "@intFromBool(y > x)", lambda x, y: y > x),
        ("plateaus", "count equal pairs", "@intFromBool(x == y)", lambda x, y: x == y),
        (
            "travel",
            "sum absolute differences",
            "if (x>y) x-y else y-x",
            lambda x, y: abs(x - y),
        ),
        (
            "bitFlips",
            "sum Hamming distances",
            "@popCount(x ^ y)",
            lambda x, y: (x ^ y).bit_count(),
        ),
        ("adjacentDot", "sum products", "@as(u64,x)*y", lambda x, y: x * y),
        (
            "carries",
            "count additions overflowing u8",
            "@addWithOverflow(x,y)[1]",
            lambda x, y: x + y > 255,
        ),
        (
            "sharedBits",
            "sum the number of shared set bits",
            "@popCount(x & y)",
            lambda x, y: (x & y).bit_count(),
        ),
        (
            "bigEndian",
            "sum big-endian 16-bit words",
            "(@as(u64,x)<<8) | y",
            lambda x, y: x * 256 + y,
        ),
    ]:
        yield make(
            name,
            "For overlapping adjacent pairs, " + desc + ". Return zero without pairs.",
            f"var n: u64 = 0;\nif (data.len < 2) return 0;\nfor (data[1..], 0..) |b,j| {{\n    const x = decode(data[j]);\n    const y = decode(b);\n    n += {expr};\n}}\nreturn n;",
            lambda a, fn=fn: sum(fn(x, y) for x, y in pairs(a)),
        )

    for name, desc, expr, fn, init in [
        ("xorFold", "bitwise XOR", "v ^ x", lambda v, x: v ^ x, 0),
        ("intersection", "bitwise AND", "v & x", lambda v, x: v & x, 255),
        ("coverage", "bitwise OR", "v | x", lambda v, x: v | x, 0),
        ("minimum", "minimum", "@min(v,x)", min, 255),
        ("maximum", "maximum", "@max(v,x)", max, 0),
        (
            "rolling",
            "(v*257 + x) modulo 65521",
            "(v*257+x)%65521",
            lambda v, x: (v * 257 + x) % 65521,
            1,
        ),
        ("smooth", "floor((3*v+x)/4)", "(3*v+x)/4", lambda v, x: (3 * v + x) // 4, 128),
        (
            "modProduct",
            "v*(x+1) modulo 1009",
            "v*(@as(u64,x)+1)%1009",
            lambda v, x: v * (x + 1) % 1009,
            1,
        ),
    ]:
        yield make(
            name,
            f"Start v at {init}. For each x update v using {desc} of the accumulator and current byte. Return final v.",
            f"var v: u64 = {init};\nfor (data) |b| {{\n    const x = decode(b);\n    v = {expr};\n}}\nreturn v;",
            lambda a, fn=fn, init=init: reduce(fn, a, init),
        )

    yield make(
        "divisor",
        "Compute the greatest common divisor of all values, zero for empty or all-zero.",
        """var g: u8 = 0;
for (data) |b| {
    var t = decode(b);
    while (t != 0) {
        const r = g % t;
        g = t;
        t = r;
    }
}
return g;""",
        lambda a: gcd(*a),
    )
    yield make(
        "positions",
        "Sum each value times its one-based position.",
        "var n: u64 = 0;\nfor (data,1..) |b,j| n += j * decode(b);\nreturn n;",
        lambda a: sum(j * x for j, x in enumerate(a, 1)),
    )
    yield make(
        "firstZero",
        "Find the first zero index or input length if absent.",
        "for (data,0..) |b,j| { if (decode(b)==0) return j; }\nreturn data.len;",
        lambda a: a.index(0) if 0 in a else len(a),
    )
    yield make(
        "lastHigh",
        "Return the last index with bit 7 set, or input length if absent.",
        "var j = data.len;\nwhile (j>0) { j-=1; if (decode(data[j])>=128) return j; }\nreturn data.len;",
        lambda a: max((j for j, x in enumerate(a) if x >= 128), default=len(a)),
    )
    yield make(
        "distinct",
        "Use std.AutoHashMap to count distinct values.",
        """var seen = std.AutoHashMap(u8,void).init(arena);
defer seen.deinit();
for (data) |b| try seen.put(decode(b), {});
return seen.count();""",
        lambda a: len(set(a)),
        alloc=True,
    )
    yield make(
        "sentinelLength",
        "Copy into a zero-sentinel slice with allocSentinel and measure the length before the first zero using std.mem.len.",
        """const z = try arena.allocSentinel(u8,data.len,0);
defer arena.free(z);
for (data,0..) |b,j| z[j] = decode(b);
return std.mem.len(z.ptr);""",
        lambda a: next((j for j, x in enumerate(a) if not x), len(a)),
        alloc=True,
    )
    yield make(
        "rejectControl",
        "Allocate a decoded copy. Use errdefer for failure cleanup. Reject bytes below 32 with error.Invalid, otherwise sum.",
        """const buf = try arena.alloc(u8,data.len);
errdefer arena.free(buf);
for (data,0..) |b,j| {
    buf[j] = decode(b);
    if (buf[j]<32) return error.Invalid;
}
var n: u64 = 0;
for (buf) |x| n += x;
arena.free(buf);
return n;""",
        lambda a: None if any(x < 32 for x in a) else sum(a),
        alloc=True,
        errors=True,
    )
    yield make(
        "decimalParse",
        "Parse nonempty ASCII decimal digits modulo 997. Return error.Invalid on any malformed input.",
        """if (data.len==0) return error.Invalid;
var v: u64 = 0;
for (data) |b| {
    const x = decode(b);
    if (!std.ascii.isDigit(x)) return error.Invalid;
    v = (v*10+x-48)%997;
}
return v;""",
        lambda a: int(bytes(a)) % 997 if bytes(a).isdigit() else None,
        errors=True,
    )
    yield make(
        "packet",
        "Use a packed struct with low 5 bits payload and high 3 bits channel. Sum payloads on odd channels.",
        """const Packet = packed struct { payload: u5, channel: u3 };
var n: u64 = 0;
for (data) |b| {
    const p: Packet = @bitCast(decode(b));
    if (p.channel%2==1) n += p.payload;
}
return n;""",
        lambda a: sum(x % 32 for x in a if x & 32),
    )
    yield make(
        "eventSum",
        "Represent zero as reset and nonzero as add using a tagged union. Return the sum since the last reset.",
        """const Event = union(enum) { reset, add: u8 };
var n: u64 = 0;
for (data) |b| {
    const x = decode(b);
    const ev: Event = if (x==0) .reset else .{ .add=x };
    switch (ev) { .reset => n=0, .add => |v| n+=v, }
}
return n;""",
        lambda a: sum(bytes(a).split(b"\0")[-1]),
    )
    yield make(
        "widen",
        "Use a helper generic over a comptime integer type to widen each byte before cubing. Sum the cubes.",
        "var n: u64 = 0;\nfor (data) |b| n += cube(u64,decode(b));\nreturn n;",
        lambda a: sum(x**3 for x in a),
        extra="fn cube(comptime T: type, b: u8) T { const x:T=b; return x*x*x; }\n",
    )
    yield make(
        "recent",
        "Use a four-slot circular buffer to sum the last up to four bytes.",
        """var ring = [_]u8{0} ** 4;
for (data,0..) |b,j| ring[j%4]=decode(b);
var n: u64 = 0;
for (ring) |x| n+=x;
return n;""",
        lambda a: sum(a[-4:]),
    )


def hard(i):
    def make(name, desc, body, fn, **kw):
        return task(name, i, desc, body, fn, **kw)

    for name, desc, pred, fn in [
        ("inversions", "strict inversions", "x > y", lambda x, y: x > y),
        ("complements", "pairs summing to 255", "x == ~y", lambda x, y: x + y == 255),
        (
            "disjointMasks",
            "pairs sharing no set bits",
            "(x & y) == 0",
            lambda x, y: x & y == 0,
        ),
        (
            "nearMatches",
            "pairs differing by one bit",
            "@popCount(x ^ y) == 1",
            lambda x, y: (x ^ y).bit_count() == 1,
        ),
    ]:
        yield make(
            name,
            "Count " + desc + " among all index pairs j < k. Use a running histogram.",
            f"""var hist = [_]u64{{0}} ** 256;
var total: u64 = 0;
for (data) |b| {{
    const y = decode(b);
    for (hist,0..) |count,j| {{
        const x: u8 = @intCast(j);
        if ({pred}) total += count;
    }}
    hist[y] += 1;
}}
return total;""",
            lambda a, fn=fn: sum(fn(x, y) for j, x in enumerate(a) for y in a[j + 1 :]),
        )
    for name, desc, action, fn in [
        (
            "median",
            "upper median (sorted index len/2)",
            "return buf[buf.len/2];",
            lambda a: a[len(a) // 2],
        ),
        (
            "spread",
            "largest gap between consecutive sorted values, zero for singleton",
            "var best: u8 = 0;\nfor (buf[1..],0..) |x,j| best = @max(best,x-buf[j]);\nreturn best;",
            lambda a: max((y - x for x, y in pairs(a)), default=0),
        ),
        (
            "rankCost",
            "sum of absolute differences from the upper median",
            "const m = buf[buf.len/2];\nvar cost: u64 = 0;\nfor (buf) |x| cost += if (x>m) x-m else m-x;\nreturn cost;",
            lambda a: sum(abs(x - a[len(a) // 2]) for x in a),
        ),
        (
            "trimmed",
            "sum after dropping floor(len/4) values from each sorted end",
            "const drop = buf.len/4;\nvar n: u64 = 0;\nfor (buf[drop..buf.len-drop]) |x| n+=x;\nreturn n;",
            lambda a: sum(a[len(a) // 4 : len(a) - len(a) // 4]),
        ),
    ]:
        yield make(
            name,
            "Sort an allocated copy and compute the "
            + desc
            + ". Return zero on empty.",
            """if (data.len==0) return 0;
const buf = try arena.alloc(u8,data.len);
defer arena.free(buf);
for (data,0..) |b,j| buf[j]=decode(b);
std.mem.sort(u8,buf,{},std.sort.asc(u8));
"""
            + action,
            lambda a, fn=fn: fn(sorted(a)) if a else 0,
            alloc=True,
        )
    for name, desc, expr, fn in [
        (
            "singletons",
            "number of values occurring exactly once",
            "@intFromBool(n==1)",
            lambda n: n == 1,
        ),
        (
            "orderedPairs",
            "number of ordered equal-value index pairs with different indices",
            "n*(n-1)",
            lambda n: n * (n - 1),
        ),
        (
            "triplePacks",
            "number of disjoint identical triples (sum of floor(count/3))",
            "n/3",
            lambda n: n // 3,
        ),
        (
            "oddBuckets",
            "number of distinct values with odd frequency",
            "n%2",
            lambda n: n % 2,
        ),
    ]:
        yield make(
            name,
            "Use a hash map to compute the " + desc + ".",
            f"""var freq = std.AutoHashMap(u8,u64).init(arena);
defer freq.deinit();
for (data) |b| {{
    const r = try freq.getOrPut(decode(b));
    if (!r.found_existing) r.value_ptr.* = 0;
    r.value_ptr.* += 1;
}}
var it = freq.valueIterator();
var total: u64 = 0;
while (it.next()) |p| {{
    const n = p.*;
    total += {expr};
}}
return total;""",
            lambda a, fn=fn: sum(map(fn, Counter(a).values())),
            alloc=True,
        )
    for name, desc, op, fn in [
        ("climb", "strictly increasing", "<", lambda x, y: x < y),
        ("alternating", "alternating parity", "%2 !=", lambda x, y: x % 2 != y % 2),
        ("descent", "non-increasing", ">=", lambda x, y: x >= y),
        ("chain", "adjacent bit overlap", "&", lambda x, y: x & y),
    ]:

        def longest(a, fn=fn):
            run = best = int(bool(a))
            for x, y in pairs(a):
                run = run + 1 if fn(x, y) else 1
                best = max(run, best)
            return best

        check = {"chain": "(x & y) != 0", "alternating": "x%2 != y%2"}.get(
            name, f"x {op} y"
        )
        yield make(
            name,
            "Find the longest contiguous run with "
            + desc
            + " (each neighboring pair must satisfy the condition). Empty gives zero.",
            f"""var best: usize = 0;
var run: usize = 0;
var previous: ?u8 = null;
for (data) |b| {{
    const y = decode(b);
    if (previous) |x| {{
        if (!({check})) run = 0;
    }}
    run += 1;
    best = @max(best,run);
    previous = y;
}}
return best;""",
            longest,
        )


def validation(i):
    def make(name, desc, body, fn):
        return task(name, i, desc, body, fn)

    for name, desc, pred, fn in [
        ("peaks", "strict peaks", "x<y and y>z", lambda x, y, z: x < y > z),
        ("valleys", "strict valleys", "x>y and y<z", lambda x, y, z: x > y < z),
        (
            "arithmeticTriples",
            "three-term arithmetic progressions",
            "@as(u16,x)+z == @as(u16,y)*2",
            lambda x, y, z: x + z == 2 * y,
        ),
        (
            "echo",
            "triples with equal outer bytes and different middle",
            "x==z and x!=y",
            lambda x, y, z: x == z != y,
        ),
        (
            "xorTriples",
            "triples whose XOR is zero",
            "(x ^ y ^ z)==0",
            lambda x, y, z: x ^ y ^ z == 0,
        ),
    ]:
        yield make(
            name,
            "Count " + desc + " in all overlapping windows of length three.",
            f"""var total: u64 = 0;
var j: usize = 2;
while (j<data.len) : (j+=1) {{
    const x = decode(data[j-2]);
    const y = decode(data[j-1]);
    const z = decode(data[j]);
    if ({pred}) total += 1;
}}
return total;""",
            lambda a, fn=fn: sum(map(fn, a, a[1:], a[2:])),
        )
    for name, desc, expr, fn in [
        (
            "mirrorEdits",
            "count unequal pairs",
            "@intFromBool(x!=y)",
            lambda x, y: x != y,
        ),
        (
            "foldedCarry",
            "sum the high nibbles of pairwise wrapping byte sums",
            "(x +% y)>>4",
            lambda x, y: (x + y) % 256 // 16,
        ),
        (
            "outerArea",
            "sum minimum pair heights times index distance",
            "@min(x,y)*(data.len-1-2*j)",
            lambda x, y: min(x, y),
        ),
        (
            "reflection",
            "count pairs where left equals bit-reversed right",
            "@intFromBool(x==@bitReverse(y))",
            lambda x, y: x == int(f"{y:08b}"[::-1], 2),
        ),
        (
            "crossNibble",
            "sum left high nibble times right low nibble",
            "(x>>4)*(y&15)",
            lambda x, y: x // 16 * (y % 16),
        ),
    ]:
        yield make(
            name,
            "Pair outermost bytes then move inward, ignoring an unpaired center. For these pairs "
            + desc
            + ".",
            f"""var total: u64 = 0;
for (0..data.len/2) |j| {{
    const x = decode(data[j]);
    const y = decode(data[data.len-1-j]);
    total += {expr};
}}
return total;""",
            lambda a, fn=fn, name=name: sum(
                fn(x, a[-1 - j]) * (len(a) - 1 - 2 * j if name == "outerArea" else 1)
                for j, x in enumerate(a[: len(a) // 2])
            ),
        )


def catalog():
    train = [t for i in range(12) for t in stock(i)]
    authored = [t for i in range(9) for t in hard(i)]
    held = [t for i in range(13) for t in validation(i)][:128]
    groups = train, authored, held
    all_tasks = train + authored + held
    assert (
        len({t.key for t in all_tasks})
        == len({t.prompt for t in all_tasks})
        == len(all_tasks)
    )
    assert sum(len({t.family for t in group}) for group in groups) == len(
        {t.family for t in all_tasks}
    )
    return groups
