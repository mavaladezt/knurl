"""Generate 50 families of Zig 0.14.0 repairs, with 20 contracts per family."""

from __future__ import annotations

import re
from collections import Counter

if __package__:
    from . import generate_eval_zig_v1 as suite
else:
    import generate_eval_zig_v1 as suite

OPT, SLICE, GEN, ALLOC, RECORD = suite.CATEGORIES


def variant(index):
    rows = []
    n = index + 1

    def add(category, name, desc, signature, body, tests, declarations=""):
        parts = [part.replace("#", str(n)) for part in (desc, signature, body, tests, declarations)]
        # Alternate logic repairs with ownership faults on the same contracts.
        if category == ALLOC and index % 2 == 0:
            correct = suite.EDIT.sub(r"\1", parts[2])
            parts[2] = re.sub(r"(errdefer .*?;)", r"«\1¦»", correct)
        rows.append(suite.task(category, name, *parts, variant=index))

    for name, desc, expression, expected in [
        ("floorReading", "Clamp present values to a minimum of # and preserve null",
         "@«max¦min»(v, #)", [n, n, 42]),
        ("capReading", "Cap present values at # and preserve null",
         "@«min¦max»(v, #)", [1, n, n]),
        ("offsetReading", "Add # with saturation and preserve null",
         "v «+|¦-|» #", [1+n, 2*n, 42+n]),
        ("maskReading", "Toggle the bits selected by # and preserve null",
         "v «^¦|» #", [1^n, 0, 42^n]),
        ("rejectMarker", "Map # to null and preserve everything else",
         "if (v «==¦!=» #) null else v", [1, None, 42]),
    ]:
        checks = ["check($(null) == null);"]
        for x, y in zip((1, n, 42), expected):
            checks.append(f"check($({x}) == null);" if y is None else f"check($({x}).? == {y});")
        add(OPT, name, desc + ".", "(x: ?u8) ?u8",
            "const v = x orelse return null;\nreturn " + expression + ";", "\n".join(checks))

    for name, desc, condition, expr, good, bad, value in [
        ("reserve", "Subtract # or reject insufficient funds", "x «<¦<=» #", "x - #", n, 1, 0),
        ("pageCount", "Divide by # or reject nonmultiples", "x % # «!=¦==» 0", "x / #", 3*n, n+1, 3),
        ("slotNumber", "Convert a one-based position in 1 through # to zero-based or reject",
         "x == 0 or x «>¦>=» #", "x - 1", n, n+1, n-1),
        ("escapeCode", "Reject # and otherwise toggle the low bit", "x «==¦!=» #", "x ^ 1", n+1, n, (n+1)^1),
        ("bucket", "Reject zero and otherwise return the remainder modulo #", "x == 0", "x «%¦/» #", 3*n+1, 0, 1),
    ]:
        add(OPT, name, desc + ". Use error.Invalid for rejection.", "(x: u16) !u16",
            f"if ({condition}) return error.Invalid;\nreturn {expr};",
            f"check(try $({good}) == {value});\nfails(error.Invalid, $({bad}));")

    for name, desc, predicate, update, result in [
        ("aboveLimit", "Count bytes strictly above #", "x «>¦>=» #", "total += 1", 1),
        ("belowLimit", "Count bytes strictly below #", "x «<¦<=» #", "total += 1", 2),
        ("sumHigh", "Sum bytes at least #", "x «>=¦>» #", "total += x", 2*n+1),
        ("sumLow", "Sum bytes at most #", "x «<=¦<» #", "total += x", 2*n-1),
        ("sumDistances", "Sum excesses over #", "x > #", "total += x «-¦+» #", 1),
        ("padding", "Sum deficits below #", "x < #", "total += # «-¦+» x", n+1),
    ]:
        add(SLICE, name, desc + " before the 255 sentinel.", "(bytes: [:255]const u8) usize",
            f"var total: usize = 0;\nfor (bytes) |x| {{\n    if ({predicate}) {update};\n}}\nreturn total;",
            f"""const a = [_:255]u8{{ 0, {n-1}, #, {n+1} }};
check($(&a) == {result});
check($(a[a.len..]) == 0);""")

    for name, desc, op, values in [
        ("raiseBytes", "Add # to each byte with saturation", "«+|¦+%»=", [n, 2*n, 255]),
        ("lowerBytes", "Subtract # from each byte with saturation", "«-|¦-%»=", [0, 0, 255-n]),
        ("clearBits", "Clear bits selected by # in each byte", "&= «~¦»", [0, 0, 255-n]),
        ("toggleBits", "Toggle bits selected by # in each byte", "«^¦|»=", [n, 0, 255-n]),
    ]:
        rhs = op + ("@as(u8, #)" if name == "clearBits" else " #")
        add(SLICE, name, desc + " in place.", "(bytes: []u8) void",
            f"for (bytes) |*x| {{\n    x.* {rhs};\n}}",
            "var buf = [_]u8{ 0, #, 255 };\n$(&buf);\n"
            + "try std.testing.expectEqualSlices(u8, &.{ " + ", ".join(map(str, values)) + " }, &buf);")

    for name, desc, expr, expected in [
        ("scaleBy", "multiply by #", "x «*¦+» #", lambda x: x*n),
        ("shiftBias", "add # twice", "x + # «+¦-» #", lambda x: x+2*n),
        ("distanceFrom", "compute absolute distance from #", "@max(x, #) «-¦+» @min(x, #)", lambda x: abs(x-n)),
        ("roundDown", "round down to a multiple of #", "x «-¦+» x % #", lambda x: x-x%n),
        ("bitFilter", "keep only bits selected by #", "x «&¦|» #", lambda x: x&n),
        ("forceBits", "set bits selected by #", "x «|¦^» #", lambda x: x|n),
        ("groupIndex", "compute the quotient by #", "x «/¦%» #", lambda x: x//n),
        ("inverseScale", "subtract # times x from the maximum with saturation",
         "std.math.maxInt(T) «-|¦+|» (x *| #)", lambda x: -1-x*n),
    ]:
        cases = []
        for bits, x in [(16, n), (32, 3*n+1), (64, 1)]:
            y = expected(x) % (1 << bits)
            cases.append(f"try std.testing.expectEqual(@as(u{bits}, {y}), $(u{bits}, {x}));")
        add(GEN, name, "For unsigned integers, " + desc + ". Assume ordinary arithmetic fits.",
            "(comptime T: type, x: T) T", "const result: T = " + expr + ";\nreturn result;", "\n".join(cases))
    add(GEN, "laneType", "Return the type of an array of # elements of type T.",
        "(comptime T: type) type", "return [#«¦ + 1»]T;",
        "check($(u8) == [#]u8); check($(bool) == [#]bool);")
    add(GEN, "laneIndex", "Select the element at zero-based index # from an array of length # plus one.",
        "(comptime T: type, lanes: [# + 1]T) T", "return lanes[#«¦ - 1»];",
        "var a = [_]u8{0} ** (# + 1); a[#] = 42; check($(u8, a) == 42); check($(bool, [_]bool{true} ** (# + 1)));")

    for name, desc, expr, value in [
        ("buildRamp", "x plus the zero-based index", "x «+¦-» i", lambda i: 50+i),
        ("buildDescent", "x minus the zero-based index", "x «-¦+» i", lambda i: 50-i),
        ("buildXor", "x XOR the zero-based index", "x «^¦|» i", lambda i: 51^i),
        ("buildTable", "x times the one-based index", "x * (i «+ 1¦+ 0»)", lambda i: 50*(i+1)),
        ("buildSteps", "x plus twice the zero-based index", "x + i * «2¦3»", lambda i: 50+2*i),
    ]:
        # Use a seed with bit zero set to distinguish XOR from OR at length two.
        seed = 51 if name == "buildXor" else 50
        values = [value(i) for i in range(n)]
        add(ALLOC, name, "Return # caller-owned usize elements containing " + desc +
            ". Reject x below # with error.Small and free any allocation. Assume arithmetic fits.",
            "(a: std.mem.Allocator, x: usize) ![]usize",
            f"""const out = try a.alloc(usize, #);
errdefer a.free(out);
if (x < #) return error.Small;
for (out, 0..) |*slot, i| {{
    slot.* = {expr};
}}
return out;""",
            f"""const a = std.testing.allocator;
fails(error.Small, $(a, {n-1}));
const out = try $(a, {seed});
defer a.free(out);
try std.testing.expectEqualSlices(usize, &.{{ {", ".join(map(str, values))} }}, out);""")

    for name, desc, condition, values in [
        ("retainLarge", "at least #", "x «>=¦>» #", [n, n+1]),
        ("retainSmall", "at most #", "x «<=¦<» #", [1, n, 0]),
        ("excludeByte", "different from #", "x «!=¦==» #", [1, n+1, 0]),
        ("retainFactors", "that are multiples of #", "x % # «==¦!=» 0", [n, 0]),
        ("retainMasked", "with all bits of # set", "x & # «==¦!=» #", [x for x in (1,n,n+1,0) if x & n == n]),
    ]:
        add(ALLOC, name, "Return a caller-owned slice retaining only bytes " + desc +
            " in order. Reject 255 anywhere with error.Reserved and clean up.",
            "(a: std.mem.Allocator, bytes: []const u8) ![]u8",
            f"""var result = std.ArrayList(u8).init(a);
errdefer result.deinit();
for (bytes) |x| {{
    if (x == 255) return error.Reserved;
    if ({condition}) try result.append(x);
}}
return result.toOwnedSlice();""",
            f"""const a = std.testing.allocator;
fails(error.Reserved, $(a, &.{{ 1, #, 255 }}));
const out = try $(a, &.{{ 1, #, {n+1}, 0 }});
defer a.free(out);
try std.testing.expectEqualSlices(u8, &.{{ {", ".join(map(str, values))} }}, out);""")

    for name, desc, expr, y in [
        ("invoice", "base plus # times units", "r.base «+¦-» # * r.units", 100+3*n),
        ("discount", "base minus # times units", "r.base «-¦+» # * r.units", 100-3*n),
        ("weighted", "# times base plus units", "# * r.base «+¦-» r.units", 100*n+3),
        ("bundle", "# times the sum of both fields", "# * (r.base «+¦-» r.units)", 103*n),
        ("penalty", "the larger field plus #", "@«max¦min»(r.base, r.units) + #", 100+n),
    ]:
        add(RECORD, name, "Compute " + desc + " for fields in -1000 through 1000.",
            "(r: Entry) i32", "return " + expr + ";",
            f"try std.testing.expectEqual(@as(i32, {y}), $(.{{ .base = 100, .units = 3 }}));\n"
            f"check($(.{{ .base = 0, .units = 0 }}) == {n if name == 'penalty' else 0});",
            "pub const Entry = struct { base: i32, units: i32 };\n\n")
    for name, desc, expr, y in [
        ("signalGain", "multiply by #", "x «*¦+» #", 60*n),
        ("signalLoss", "subtract #", "x «-¦+» #", 60-n),
        ("signalClip", "cap at #", "@«min¦max»(x, #)", n),
        ("signalBoost", "add #", "x «+¦-» #", 60+n),
        ("signalInvert", "subtract the reading from #", "«# - x¦x - #»", n-60),
    ]:
        add(RECORD, name, "For readings in -1000 through 1000, " + desc +
            ". Return zero when idle and negative # on fault.", "(event: Signal) i32",
            f"""return switch (event) {{
    .reading => |x| {expr},
    .idle => 0,
    .fault => -#,
}};""",
            f"check($(.{{ .reading = 60 }}) == {y}); check($(.idle) == 0); check($(.fault) == -#);",
            "pub const Signal = union(enum) { reading: i32, idle, fault };\n\n")
    return rows


def build():
    return [row for index in range(1, 21) for row in variant(index)]


def fingerprints(rows):
    exact, skeletons, api = set(), set(), set()
    for row in rows:
        for field in ("broken_code", "reference_solution", "test_code"):
            code = row[field]
            api.update(re.findall(r"\bpub\s+(?:fn|const|var)\s+(\w+)", code))
            tokens = re.findall(r'''"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\w+|\S''', code)
            exact.add(tuple(tokens))
            skeletons.add(tuple("_" if t[0].isalnum() or t[0] in "_'\"" else t for t in tokens))
    return exact, skeletons, api


def audit(rows):
    families = Counter(row["family_id"] for row in rows)
    if len(families) != 50 or set(families.values()) != {20}:
        raise ValueError(families)
    for label, train, locked in zip(("exact", "skeleton", "API"), fingerprints(rows),
                                    fingerprints(suite.build())):
        overlap = train & locked
        if overlap:
            raise ValueError(f"{label} overlap: {next(iter(overlap))}")
    print("50 families x 20 variants. Eval overlap: 0 exact, 0 skeleton, 0 public API names.")


if __name__ == "__main__":
    tasks = build()
    audit(tasks)
    suite.generate(tasks, "train")
