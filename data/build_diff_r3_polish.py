"""Metered pricing schedules with one faulty tier and executable invoice checks."""

import operator
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

if __package__:
    from .tier_b import common, row, sample
else:
    from tier_b import common, row, sample
from verifier.diff_sandbox import EXT, DiffTask, apply_patch, initial_messages

LANGS = list(EXT)
PLANS = "starter studio agency campus fleet partner".split()
RATES = [
    ("x * 3", "x + 3", lambda x: 3 * x),
    ("x + 8", "x - 8", lambda x: x + 8),
    ("x * x", "x + x", lambda x: x**2),
    ("x + x % 4", "x - x % 4", lambda x: x + x % 4),
    ("(x + 1) * 2", "x + 1 * 2", lambda x: 2 * x + 2),
    ("x * 4 - 1", "x * 4 + 1", lambda x: 4 * x - 1),
    ("x * (x + 1)", "x * (x - 1)", lambda x: x**2 + x),
    ("x - x % 3", "x + x % 3", lambda x: x // 3 * 3),
    ("2 * x + x % 2", "2 * x - x % 2", lambda x: 2 * x + x % 2),
    ("x * x + 5", "x * (x + 5)", lambda x: x * x + 5),
    ("(x + 2) * (x + 2)", "(x - 2) * (x + 2)", lambda x: (x + 2) ** 2),
    ("x * 3 + 7", "x + 3 + 7", lambda x: 3 * x + 7),
    ("x % 7 + 9", "x % 9 + 7", lambda x: 9 + x % 7),
    ("x * x - x", "x * x + x", lambda x: x * (x - 1)),
    ("(x % 5) * 6", "x % (5 * 6)", lambda x: 6 * (x % 5)),
    ("x + (x % 3) * 4", "(x + x % 3) * 4", lambda x: x + 4 * (x % 3)),
    ("x * 8 + 1", "x * 8 - 1", lambda x: x * 8 + 1),
    ("(x + 3) * x", "x + 3 * x", lambda x: x * x + 3 * x),
    ("x % 2 + x % 5", "x % 2 * x % 5", lambda x: x % 2 + x % 5),
    ("x * x + x % 3", "x * (x + x % 3)", lambda x: x**2 + x % 3),
    ("x - x % 6 + 1", "x - (x % 6 + 1)", lambda x: x // 6 * 6 + 1),
    ("3 * (x % 4 + 1)", "3 * (x % 4) + 1", lambda x: 3 * (1 + x % 4)),
    ("x * 2 + x * x", "x * (2 + x * x)", lambda x: x**2 + 2 * x),
    ("x * (x % 5 + 1)", "x * (x % 5) + 1", lambda x: x * (1 + x % 5)),
]


def function(lang, name, expr, boolean=False, guard=None):
    idx = LANGS.index(lang)
    result = (
        ("bool", "boolean", "bool", "bool", "bool")[idx]
        if boolean
        else ("int", "number", "int", "i32", "int")[idx]
    )
    header = [
        f"def {name}(x: int) -> {result}:",
        f"export function {name}(x: number): {result} {{",
        f"func {name}(x int) {result} {{",
        f"pub fn {name}(x: i32) -> {result} {{",
        f"{result} {name}(int x) {{",
    ][idx]
    lines = [header]
    if guard:
        lines += [
            ["    if not " + guard + ":", "        return 0"],
            ["    if (!" + guard + ") return 0;"],
            ["    if !" + guard + " { return 0 }"],
            ["    if !" + guard + " { return 0; }"],
            ["    if (!" + guard + ") return 0;"],
        ][idx]
    lines.append(
        "    " + ("" if idx == 3 else "return ") + expr + (";" if idx in (1, 4) else "")
    )
    if idx:
        lines.append("}")
    return "\n".join(lines)


def generate(lang, i):
    rate = i % len(RATES)
    k = 5 + i // len(RATES) * 3 + rate
    op, mutant, qualifies = [
        (">=", ">", operator.ge),
        ("<=", "<", operator.le),
        ("!=", "==", operator.ne),
        (">", ">=", operator.gt),
        ("<", "<=", operator.lt),
    ][i // 24]
    plan = PLANS[rate % 6]
    comment = "#" if lang == "python" else "//"
    lines = [comment + " Monthly metering. Input is an integer usage count in 0..100."]
    if lang == "go":
        lines.insert(0, "package main")
    edits = []
    good, bad, oracle = RATES[rate]
    for j, p in enumerate(PLANS):
        threshold = k + (j - rate % 6) * 2
        formula = RATES[(rate + j - rate % 6) % len(RATES)][0]
        fee = 2 + j
        lines.extend(
            [
                "",
                f"{comment} {p.title()} plan",
                function(lang, p + "_active", f"x {op} {threshold}", True),
                "",
                function(lang, p + "_usage", formula),
                "",
                function(lang, p + "_service", f"x % 3 + {fee}"),
                "",
                function(
                    lang,
                    p + "_invoice",
                    f"{p}_usage(x) + {p}_service(x)",
                    guard=p + "_active(x)",
                ),
            ]
        )
    fixed = "\n".join(lines) + "\n"
    original = fixed
    for part, right, wrong in [
        ("active", f"x {op} {k}", f"x {mutant} {k}"),
        ("usage", good, bad),
        ("service", f"x % 3 + {2 + rate % 6}", f"x % 3 - {2 + rate % 6}"),
    ][: 2 + i % 2]:
        correct = function(
            lang, plan + "_" + part, right, part == "active"
        ).splitlines()[1]
        broken = correct.replace(right, wrong)
        assert original.count(correct + "\n") == 1
        original = original.replace(correct + "\n", broken + "\n")
        edits.append((broken, correct))
    path = "pricing." + EXT[lang]
    desc = f"Repair {plan} billing only. Bill only when x {op} {k}, otherwise return zero. For qualifying usage charge {good} for usage plus a service fee of x % 3 + {2 + rate % 6}."
    task = DiffTask(str(i), plan, lang, desc, path, original, "")
    patch = (
        "```diff-edit\n"
        + "".join(
            f"<<<<<<< SEARCH {path}\n{a}\n=======\n{b}\n>>>>>>> REPLACE\n"
            for a, b in edits
        )
        + "```"
    )
    code, result = apply_patch(task, patch)
    assert (
        code == fixed
        and result.changed_lines == len(edits)
        and 80 <= len(code.splitlines()) <= 220
    )
    tests = {
        x: 0 if not qualifies(x, k) else oracle(x) + x % 3 + 2 + rate % 6
        for x in [0, 1, 2, 3, k - 1, k, k + 1, k + 2, 99, 100]
    }
    item = row(
        "surgical",
        f"{lang}-tariff-{rate}",
        i,
        initial_messages(task),
        patch,
        lang=lang,
        protocol="search_replace",
        num_hunks=len(edits),
    )
    return item, code, plan + "_invoice", tests


def run(lang, cases, strict):
    # Namespace complete files for one compiler invocation per language.
    body = []
    checks = []
    for i, (code, fn, tests) in enumerate(cases):
        if lang == "go" and not strict and not shutil.which("go"):
            # Exercise the patched guards and arithmetic even on hosts without Go.
            # This translation is restricted to the locally generated integer subset.
            code = code.removeprefix("package main\n").replace("//", "#")
            code = re.sub(r"func (\w+)\(x int\) (?:int|bool) \{", r"def \1(x):", code)
            code = re.sub(
                r"if !(\w+\(x\)) \{ return 0 \}", r"if not \1: return 0", code
            )
            code = code.replace("\n}", "")
        if lang == "python" or (lang == "go" and not strict and not shutil.which("go")):
            scope = {}
            exec(code, scope)
            assert all(scope[fn](x) == y for x, y in tests.items())
            continue
        for p in PLANS:
            code = code.replace(p + "_", f"m{i}_{p}_")
        body.append(code.removeprefix("package main\n"))
        for x, y in tests.items():
            call = f"m{i}_{fn}({x})"
            checks.append(
                {
                    "go": f'if {call} != {y} {{ panic("invoice") }}',
                    "typescript": f'if ({call} !== {y}) throw Error("invoice");',
                    "cpp": f"if ({call} != {y}) return 1;",
                    "rust": f"assert_eq!({call}, {y});",
                }[lang]
            )
    if lang == "python":
        return
    if lang == "go" and not strict and not shutil.which("go"):
        print("Deferred Go native invoice tests:", len(cases))
        return
    prefix, main = {
        "go": ("package main\n", "func main() {"),
        "cpp": ("", "int main() {"),
        "rust": ("", "fn main() {"),
        "typescript": ("", "{"),
    }[lang]
    src = prefix + "\n".join(body + [main] + checks + ["}"])
    with tempfile.TemporaryDirectory() as tmp:
        file = "prices." + EXT[lang]
        Path(tmp, file).write_text(src)
        commands = {
            "go": [["go", "run", file]],
            "cpp": [
                [
                    "clang++" if shutil.which("clang++") else "g++",
                    "-std=c++17",
                    file,
                    "-o",
                    "check",
                ],
                ["./check"],
            ],
            "rust": [["rustc", "--edition=2021", file, "-o", "check"], ["./check"]],
            "typescript": [
                ["tsc", "--strict", "--target", "es2020", "--module", "commonjs", file],
                ["node", "prices.js"],
            ],
        }[lang]
        if not strict and lang == "typescript" and not shutil.which("tsc"):
            commands = [["node", "--experimental-strip-types", file]]
        if not strict and lang == "rust" and not shutil.which("rustc"):
            print("Deferred Rust native invoice tests:", len(cases))
            return
        for cmd in commands:
            subprocess.run(cmd, cwd=tmp, check=True)


def build(strict=False):
    splits = []
    cases = defaultdict(list)
    for count, old in zip((500, 64), common.replay("diff_r2")):
        rows = sample(
            (r for r in old if r["protocol"] != "search_replace"),
            count,
            lambda r: r["protocol"] != "whole_file",
        )
        for j in range(count):
            lang = LANGS[j % 5]
            i = j // 5
            i = i % 20 + 24 * (i // 20) if count == 500 else 20 + i % 4 + 24 * (i // 4)
            item, *test = generate(lang, i)
            rows.append(item)
            cases[lang].append(test)
        splits.append(rows)
    for lang, tests in cases.items():
        run(lang, tests, strict)
    return splits


if __name__ == "__main__":
    common.main("diff", build, ("go", "rustc", "tsc", "node"))
