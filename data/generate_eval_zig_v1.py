"""Generate Zig 0.14.0 repairs. Run live verification on an isolated host."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from textwrap import indent

DATA = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA.parent))
OPT, SLICE, GEN, ALLOC, RECORD = CATEGORIES = (
    "optionals_errors", "slices_sentinels", "comptime_generics",
    "allocators_errdefer", "unions_enums_structs",
)
STD = 'const std = @import("std");\n'
EDIT = re.compile(r"«(.*?)¦(.*?)»", re.S)


def task(category, name, description, signature, body, checks, declarations="", variant=None):
    """Render «reference¦fault» edits. $ denotes the function under test."""
    train = variant is not None
    family = f"zig_v1_{name}"
    code = declarations + "pub fn " + name + signature + " {\n" + indent(body, "    ") + "\n}\n"
    if "std." in code:
        code = STD + "\n" + code
    fixed, broken = (EDIT.sub(r"\1", code), EDIT.sub(r"\2", code))
    if fixed == broken or any(c in fixed + broken for c in "«¦»"):
        raise ValueError(name)
    checks = checks.replace("; ", ";\n").replace("$", "sol." + name).replace("check(", "try std.testing.expect(")
    checks = checks.replace("fails(", "try std.testing.expectError(")
    tests = STD + 'const sol = @import("solution.zig");\n\ntest "contract" {\n'
    return dict(
        task_id=family + (f"_t{variant:02d}" if train else ""), family_id=family,
        category=category, description=description, broken_code=broken,
        reference_solution=fixed, test_code=tests + indent(checks, "    ") + "\n}\n",
        error_code="TEST", compiler_error="", extra_files={}, license="Apache-2.0",
        source="parametric_train_zig_v1" if train else "curated_eval_zig_v1",
    )


def build():
    rows = []

    def add(*args):
        rows.append(task(*args))

    add(OPT, "fallback", "Choose the first present byte, including zero.",
        "(a: ?u8, b: ?u8) ?u8", "return «a orelse b¦b orelse a»;",
        "check($(0, 8).? == 0); check($(null, 7).? == 7); check($(null, null) == null);")
    add(OPT, "quotient", "Divide unsigned integers or report ZeroDivisor.",
        "(a: u32, b: u32) !u32", "if (b == 0) return «error.ZeroDivisor¦0»;\nreturn a / b;",
        "fails(error.ZeroDivisor, $(3, 0)); check(try $(9, 2) == 4);")
    add(OPT, "tailByte", "Return the last byte or null for empty input.",
        "(s: []const u8) ?u8", "if (s.len == 0) return null;\nreturn s[«s.len - 1¦0»];",
        'check($("ab").? == 98); check($("") == null);')
    add(OPT, "decimal", "Parse unsigned decimal u16, returning null on failure.",
        "(s: []const u8) ?u16", "return std.fmt.parseInt(u16, s, «10¦16») catch null;",
        'check($("12").? == 12); check($("x") == null); check($("65536") == null);')
    add(OPT, "successor", "Increment a byte or return null on overflow.",
        "(x: u8) ?u8", "const sum = @addWithOverflow(x, 1);\nreturn if (sum[1] == 0) sum[0] else «null¦0»;",
        "check($(255) == null); check($(254).? == 255);")
    add(OPT, "consume", "Take an optional byte and clear its slot.",
        "(slot: *?u8) ?u8", "const old = slot.*;\nslot.* = «null¦0»;\nreturn old;",
        "var v: ?u8 = 9; check($(&v).? == 9); check($(&v) == null);")
    add(OPT, "requireText", "Report Missing for null and Empty for an empty string. Otherwise return length.",
        "(s: ?[]const u8) !usize", "const text = s orelse return error.Missing;\nif (text.len == 0) return «error.Empty¦error.Missing»;\nreturn text.len;",
        'fails(error.Missing, $(null)); fails(error.Empty, $("")); check(try $("hi") == 2);')
    add(OPT, "recover", "Recover Lost as 42 and preserve successful values.",
        "(v: error{Lost}!u8) u8", "return v catch «42¦0»;",
        "check($(error.Lost) == 42); check($(3) == 3);")
    add(OPT, "firstOdd", "Find the first odd byte or null.",
        "(s: []const u8) ?u8", "for (s) |x| {\n    if (x % 2 == «1¦0») return x;\n}\nreturn null;",
        'check($("bac").? == 97); check($("bd") == null);')
    add(OPT, "narrow", "Convert signed i32 to u8 or report Range.",
        "(x: i32) !u8", "return std.math.cast(u8, x) orelse return «error.Range¦0»;",
        "fails(error.Range, $(-1)); fails(error.Range, $(256)); check(try $(255) == 255);")

    for name, desc, expr, cases in [
        ("dropHead", "Drop up to two leading bytes", "s[@min(s.len, «2¦1»)..]", [("abcd", "cd"), ("a", "")]),
        ("halfView", "Keep the first half rounded down", "s[0 .. s.len / «2¦3»]", [("abcde", "ab"), ("a", "")]),
        ("trimTabs", "Trim tabs from both ends", 'std.mem.«trim¦trimStart»(u8, s, "\\t")', [("\\ta\\t", "a"), (" a ", " a ")]),
        ("stem", "Remove the final dot and its suffix if present", "if (std.mem.«lastIndexOfScalar¦indexOfScalar»(u8, s, '.')) |i| s[0..i] else s", [("a.b.c", "a.b"), ("abc", "abc")]),
        ("afterColon", "Return everything after the first colon, or empty if absent", "if (std.mem.indexOfScalar(u8, s, ':')) |i| s[«i + 1 ..¦i..»] else s[0..0]", [("a:b:c", "b:c"), ("a", "")]),
    ]:
        add(SLICE, name, desc + ".", "(s: []const u8) []const u8", f"return {expr};",
            "\n".join(f'try std.testing.expectEqualStrings("{b}", $("{a}"));' for a, b in cases))
    add(SLICE, "sentinelTail", "Skip one byte if present and preserve the zero sentinel.",
        "(s: [:0]const u8) [:0]const u8", "return s[@min(«1¦0», s.len)..];",
        'const v = $("abc"); check(v.len == 2 and v[v.len] == 0); check($("").len == 0);')
    add(SLICE, "cLength", "Count bytes up to the first zero.",
        "(p: [*:0]const u8) usize", "return std.mem.len(p)«¦ + 1»;",
        'check($("a\\x00b") == 1); check($("") == 0);')
    add(SLICE, "swapEnds", "Exchange the first and last byte in place.",
        "(s: []u8) void", "if (s.len «> 1¦> 2») std.mem.swap(u8, &s[0], &s[s.len - 1]);",
        "var a = [_]u8{ 2, 3 }; $(&a); check(a[0] == 3 and a[1] == 2); $(a[0..0]);")
    add(SLICE, "starts", "Check for a byte prefix.", "(s: []const u8, prefix: []const u8) bool",
        "return std.mem.«startsWith¦endsWith»(u8, s, prefix);",
        'check($("abc", "ab")); check(!$("abc", "bc"));')
    add(SLICE, "window", "Return a two-byte view at offset i or null when out of bounds.",
        "(s: []const u8, i: usize) ?*const [2]u8",
        "if (i > s.len or s.len - i «<¦<=» 2) return null;\nreturn s[i..][0..2];",
        'check($("abc", 1).?[0] == 98); check($("abc", 2) == null);')

    for name, desc, expr, a, b in [
        ("least", "smaller", "@«min¦max»(a, b)", 2, -4),
        ("spanWidth", "absolute difference", "@max(a, b) «-¦+» @min(a, b)", 5, 7),
        ("bitMerge", "bitwise union", "a «|¦&» b", 7, -1),
        ("safeSum", "saturating sum", "a «+|¦-|» b", 9, -1),
    ]:
        add(GEN, name, f"Return the {desc} for integer inputs where the result fits.",
            "(comptime T: type, a: T, b: T) T", f"return {expr};",
            f"check($(u8, 7, 2) == {a}); check($(i32, -4, 3) == {b});")
    add(GEN, "storage", "Return the byte size of an array of n elements.",
        "(comptime T: type, comptime n: usize) usize", "return @«sizeOf¦bitSizeOf»([n]T);",
        "check($(u16, 3) == 6); check($(u8, 0) == 0);")
    add(GEN, "mirror", "Reverse a fixed-size array by value.",
        "(comptime T: type, comptime n: usize, a: [n]T) [n]T",
        "var out: [n]T = undefined;\ninline for (0..n) |i| {\n    out[i] = a[«n - 1 - i¦i»];\n}\nreturn out;",
        "check($(bool, 2, .{ true, false })[1]); check($(u8, 3, .{ 1, 2, 3 })[0] == 3);")
    add(GEN, "repeatValue", "Fill n slots with the supplied integer.",
        "(comptime T: type, comptime n: usize, x: T) [n]T", "return [_]T{«x¦x +| 1»} ** n;",
        "check($(i16, 3, -2)[2] == -2); check($(u8, 2, 7)[0] == 7);")
    add(GEN, "hasKey", "Check whether a struct type has a field named key.",
        "(comptime T: type) bool", 'return @hasField(T, "«key¦id»");',
        "check($(struct { key: u8 })); check(!$(struct { id: bool }));")
    add(GEN, "chooseSide", "Select a when left is true and b otherwise.",
        "(comptime left: bool, a: anytype, b: @TypeOf(a)) @TypeOf(a)", "return if («¦!»left) a else b;",
        "check($(true, true, false)); check($(false, @as(u8, 1), 2) == 2);")
    add(GEN, "countMatches", "Count elements equal to target.",
        "(comptime T: type, s: []const T, target: T) usize",
        "var n: usize = 0;\nfor (s) |x| {\n    if (x «==¦!=» target) n += 1;\n}\nreturn n;",
        'check($(u8, "aba", 97) == 2); check($(bool, &.{true}, false) == 0);')

    owned = "(a: std.mem.Allocator, s: []const u8) ![]u8"
    for name, desc, body, expected in [
        ("cloneBytes", "Duplicate every input byte into an independent copy", "return a.dupe(u8, s«¦[0..0]»);", "abc"),
        ("decorate", "Wrap the input in square brackets", 'return std.fmt.allocPrint(a, "«[{s}]¦({s})»", .{s});', "[abc]"),
        ("doubleText", "Concatenate the input with itself", "return std.mem.concat(a, u8, &.{ s, «s¦s[0..0]» });", "abcabc"),
        ("upperCopy", "Convert ASCII letters to uppercase", "const out = try a.dupe(u8, s);\nfor (out) |*x| {\n    x.* = std.ascii.to«Upper¦Lower»(x.*);\n}\nreturn out;", "ABC"),
        ("backwards", "Reverse the input", "const out = try a.dupe(u8, s);\nstd.mem.reverse(u8, «out¦out[0..0]»);\nreturn out;", "cba"),
        ("withoutB", "Remove lowercase b bytes", """var list = std.ArrayList(u8).init(a);
defer list.deinit();
for (s) |x| {
    if (x «!=¦==» 'b') try list.append(x);
}
return list.toOwnedSlice();""", "ac"),
    ]:
        add(ALLOC, name, desc + ". Return caller-owned bytes.", owned, body,
            f'''const a = std.testing.allocator;
const out = try $(a, "abc");
defer a.free(out);
try std.testing.expectEqualStrings("{expected}", out);
const empty = try $(a, "");
defer a.free(empty);
try std.testing.expectEqualStrings("{"[]" if name == "decorate" else ""}", empty);''')
    add(ALLOC, "uniqueBytes", "Count distinct bytes without leaking scratch memory.",
        "(a: std.mem.Allocator, s: []const u8) !usize",
        """var set = std.AutoHashMap(u8, void).init(a);
defer set.deinit();
for (s) |x| try set.put(x, {});
return set.count()«¦ + 1»;""",
        'check(try $(std.testing.allocator, "baba") == 2); check(try $(std.testing.allocator, "") == 0);')
    add(ALLOC, "boxed", "Allocate a caller-owned u32 containing x.",
        "(a: std.mem.Allocator, x: u32) !*u32", "const p = try a.create(u32);\np.* = x«¦ ^ 1»;\nreturn p;",
        "const a = std.testing.allocator; const p = try $(a, 99); defer a.destroy(p); check(p.* == 99);")
    add(ALLOC, "checkedCopy", "Copy bytes for the caller, rejecting embedded zeros with EmbeddedZero. Free on error.",
        owned, """const buf = try a.dupe(u8, s);
«errdefer a.free(buf);¦»
if (std.mem.indexOfScalar(u8, buf, 0) != null) return error.EmbeddedZero;
return buf;""",
        'const a = std.testing.allocator; fails(error.EmbeddedZero, $(a, "a\\x00")); const p = try $(a, "ok"); defer a.free(p); try std.testing.expectEqualStrings("ok", p);')
    add(ALLOC, "terminated", "Return an owned zero-terminated copy.",
        "(a: std.mem.Allocator, s: []const u8) ![:0]u8", "return a.dupeZ(u8, s«¦[0..0]»);",
        'const a = std.testing.allocator; const p = try $(a, "xy"); defer a.free(p); check(p.len == 2 and p[p.len] == 0);')

    for name, decl, sig, desc, body, tests in [
        ("advance", "Phase = enum { cold, warm, hot }", "(p: Phase) Phase", "Advance one phase, stopping at hot.",
         "return switch (p) {\n    .cold => .warm,\n    .warm, .hot => .«hot¦warm»,\n};",
         "check($(.cold) == .warm); check($(.warm) == .hot); check($(.hot) == .hot);"),
        ("ordinal", "Level = enum(u8) { low = 2, high = 8 }", "(x: Level) u8", "Return the explicit tag number.",
         "return @intFromEnum(x)«¦ + 1»;", "check($(.high) == 8); check($(.low) == 2);"),
        ("label", "Color = enum { red, blue }", "(c: Color) []const u8", "Return the enum name.",
         'return @tagName(«c¦if (c == .red) Color.blue else Color.red»);',
         'try std.testing.expectEqualStrings("red", $(.red)); try std.testing.expectEqualStrings("blue", $(.blue));'),
        ("area", "Rect = struct { w: u16, h: u16 }", "(r: Rect) u32", "Compute rectangle area.",
         "return @as(u32, r.w) «*¦+» r.h;", "check($(.{ .w = 4, .h = 3 }) == 12); check($(.{ .w = 0, .h = 9 }) == 0);"),
        ("flip", "Point = struct { x: i32, y: i32 }", "(p: Point) Point", "Exchange coordinates.",
         "return .{ .x = p.y, .y = p.«x¦y» };", "const p = $(.{ .x = -1, .y = 2 }); check(p.x == 2 and p.y == -1);"),
        ("bump", "Counter = struct { value: u8 = 0 }", "(c: *Counter) void", "Increment in place, saturating at 255.",
         "c.value +«|¦%»= 1;", "var c = sol.Counter{}; $(&c); check(c.value == 1); c.value = 255; $(&c); check(c.value == 255);"),
        ("payload", "Packet = union(enum) { data: u8, end }", "(p: Packet) ?u8", "Extract data or return null at end.",
         "return switch (p) {\n    .data => |v| v,\n    .end => «null¦0»,\n};",
         "check($(.end) == null); check($(.{ .data = 9 }).? == 9);"),
        ("measure", "Item = union(enum) { byte: u8, text: []const u8 }", "(x: Item) usize", "Count bytes in either payload.",
         "return switch (x) {\n    .byte => «1¦0»,\n    .text => |s| s.len,\n};",
         'check($(.{ .byte = 99 }) == 1); check($(.{ .text = "ab" }) == 2);'),
        ("apply", "Action = union(enum) { add: i16, reset }", "(x: i16, op: Action) i32", "Add the payload or reset to zero.",
         "return switch (op) {\n    .add => |n| @as(i32, x) «+¦-» n,\n    .reset => 0,\n};",
         "check($(5, .{ .add = 2 }) == 7); check($(4, .reset) == 0);"),
        ("isOpen", "State = union(enum) { open: u16, closed }", "(s: State) bool", "Test the open tag.",
         "return s «==¦!=» .open;", "check($(.{ .open = 0 })); check(!$(.closed));"),
    ]:
        add(RECORD, name, desc, sig, body, tests, "pub const " + decl + ";\n\n")
    return rows


def verify(row):
    from verifier.zig_sandbox import ZigTask, verify_zig_candidate

    item = ZigTask.from_dict(row)
    for fixed, code in ((True, item.reference_solution), (False, item.broken_code)):
        result = verify_zig_candidate(item, code, is_raw_code=True, run_strict=fixed)
        log = "\n".join(filter(None, (result.infra_error, result.check_stderr,
                                     result.test_output, result.strict_stderr)))
        passed = result.compile_pass and result.tests_pass
        if (result.infra_error or result.anti_cheat_triggered or "TIMEOUT after" in log
                or passed != fixed or (fixed and not result.strict_clean) or (not fixed and not log)):
            raise RuntimeError(f"{item.task_id} {fixed=}: {log[:2400]}")
    row["error_code"] = "TEST" if result.compile_pass else "COMPILE"
    row["compiler_error"] = log[:2400]


def generate(rows, split):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DATA)
    args = parser.parse_args()
    expected = 10 if split == "eval" else 200
    counts = Counter(r["category"] for r in rows)
    if counts != dict.fromkeys(CATEGORIES, expected):
        raise ValueError(counts)
    for field in ("task_id", "broken_code", "reference_solution"):
        if len({r[field] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate {field}")
    if not args.skip_verify:
        from verifier.zig_sandbox import _build_zig_env

        version = subprocess.check_output(["zig", "version"], env=_build_zig_env(), text=True).strip()
        if version != "0.14.0":
            raise RuntimeError(f"Expected Zig 0.14.0, found {version}")
        with ThreadPoolExecutor(args.workers) as pool:
            for i, _ in enumerate(pool.map(verify, rows), 1):
                if i % 25 == 0:
                    print(f"Verified {i}/{len(rows)}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / f"{split}_zig_v1.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(path, len(rows), counts)


if __name__ == "__main__":
    generate(build(), "eval")
