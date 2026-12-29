"""Generate deterministic test suites. --langs restricts verification, never truncates the corpus."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from textwrap import indent

DATA = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA.parent))
from verifier.testgen_sandbox import (
    EXT,
    Mutant,
    TestGenResult,
    TestGenTask,
    feedback,
    initial_messages,
    verify_testgen_candidate,
)

# Each entry pairs a contract with a plausible wrong implementation.
RULES = [
    ("floor", "x >= K", "x > K", "excludes the lower bound"),
    ("debt", "x < -K", "x <= -K", "includes the negative cutoff"),
    ("band", "x >= -K && x <= K", "x >= -K && x < K", "drops the upper endpoint"),
    ("outlier", "x < -K || x > K", "x > K", "misses negative outliers"),
    ("multiple", "x % K == 0", "x > 0 && x % K == 0", "ignores nonpositive multiples"),
    ("prefix", "i < K", "i > 0 && i < K", "skips the initial position"),
    ("warmup", "i >= K", "i > K", "skips the first eligible index"),
    ("stride", "i % K == 0", "i % K == 1", "uses a one-based stride offset"),
    ("ramp", "x > i + K", "x >= i + K", "includes values on the ramp"),
    ("offset", "x + i <= K", "x + i < K", "drops exact budget matches"),
]
HELD = [
    (
        "residual",
        "x * x > K * K + i",
        "x * x >= K * K + i",
        "accepts equality at the threshold",
    ),
    (
        "alternating",
        "i % 2 == 0 && x < K",
        "i % 2 == 0 && x <= K",
        "includes the limit on even positions",
    ),
    (
        "divisor",
        "x != 0 && K % x == 0",
        "x > 0 && K % x == 0",
        "excludes negative divisors",
    ),
    ("diagonal", "x == i * K", "x == (i + 1) * K", "starts at the wrong multiple"),
    (
        "corridor",
        "x >= i - K && x <= i + K",
        "x >= i - K && x < i + K",
        "misses the moving upper limit",
    ),
    ("quota", "i * i + x <= K", "i * i + x < K", "rejects exact quota"),
    ("exceptions", "x == -K || i == K", "x == -K", "forgets the position exception"),
    ("shift", "(x + i) % K != 0", "x % K != 0", "forgets the index shift"),
    ("penalty", "x * i < -K", "x * i <= -K", "includes the penalty boundary"),
    ("windows", "i / K == 1", "i / K <= 1", "includes the initial block"),
]
# name, extra guard, update, buggy guard, buggy update, symptom
FOLDS = [
    ("count", "", "a + 1", "", "a + 2", "increments twice per match"),
    ("sum", "", "a + x", "", "x", "overwrites the running sum"),
    ("energy", "", "a + x * x", "", "a + x", "sums raw values instead of squares"),
    ("weighted", "", "a + (i + 1) * x", "", "a + i * x", "uses zero-based weights"),
    (
        "first",
        "a == 0",
        "i + 1",
        "",
        "i + 1",
        "returns the last match instead of the first",
    ),
    ("last", "", "i + 1", "", "i", "returns a zero-based position"),
    (
        "peak",
        "x * x > a",
        "x * x",
        "x > a",
        "x",
        "tracks raw values instead of squared magnitudes",
    ),
    (
        "roll",
        "",
        "a * 2 + x",
        "",
        "a + 2 * x",
        "doubles the new sample instead of the accumulator",
    ),
    (
        "positions",
        "",
        "a + i + 1",
        "",
        "a + 1",
        "counts matches instead of summing positions",
    ),
    ("balance", "", "x - a", "", "a - x", "reverses subtraction order"),
]


def expressions(rule, fold, k, variant):
    _, good, bad, _ = rule
    _, guard, update, wrong, other, _ = fold
    if variant == 2:
        guard, update = wrong, other
    cond = (bad if variant == 1 else good).replace("K", str(k))
    return ("(" + cond + ") && " + guard if guard else cond), update


def py(expr):
    return expr.replace("&&", "and").replace("||", "or").replace(" / ", " // ")


def render(lang, name, expr):
    c, u = expr
    if lang == "rust":
        c = c.replace("values[a - 1]", "values[(a - 1) as usize]").replace(
            "values[i - 1]", "values[idx - 1]"
        )
    if lang == "python":
        return f"""def {name}(values: list[int]) -> int:
    a = 0
    for i, x in enumerate(values):
        if {py(c)}:
            a = {u}
    return a
"""
    if lang == "rust":
        return f"""pub fn {name}(values: &[i32]) -> i32 {{
    let mut a = 0;
    for (idx, &x) in values.iter().enumerate() {{
        let i = idx as i32;
        if {c} {{ a = {u}; }}
    }}
    a
}}
"""
    if lang == "go":
        return f"""package solution

func {name}(values []int) int {{
    a := 0
    for i, x := range values {{
        _, _ = i, x
        if {c} {{ a = {u} }}
    }}
    return a
}}
"""
    c = c.replace("i / 3", "Math.floor(i / 3)")
    return f"""export function {name}(values: number[]): number {{
    let a = 0;
    for (const [i, x] of values.entries()) {{
        if ({c}) a = {u};
    }}
    return a;
}}
"""


def suite(lang, name, cases):
    header, indent, tail = {
        "python": (f"from solution import {name}\n\ndef test_{name}():", "    ", ""),
        "rust": (f"#[test]\nfn test_{name}() {{", "    ", "\n}"),
        "go": (
            f'package solution\n\nimport "testing"\n\nfunc Test{name}(t *testing.T) {{',
            "    ",
            "\n}",
        ),
        "typescript": (
            f'import test from "node:test";\nimport assert from "node:assert/strict";\nimport {{ {name} }} from "./solution";\n\ntest("{name}", () => {{',
            "    ",
            "\n});",
        ),
    }[lang]
    lines = [header]
    for xs, y in cases:
        items = ", ".join(map(str, xs))
        lines.append(
            indent
            + {
                "python": f"assert {name}({xs}) == {y}",
                "rust": f"assert_eq!({name}(&{xs}), {y});",
                "typescript": f"assert.equal({name}({xs}), {y});",
                "go": f'if got := {name}([]int{{{items}}}); got != {y} {{ t.Errorf("got %d, want {y}", got) }}',
            }[lang]
        )
    fence = chr(96) * 3
    return header + "\n" + indent + "// add assertions".replace(
        "//", "#" if lang == "python" else "//"
    ) + tail, fence + lang + "\n" + "\n".join(lines) + tail + "\n" + fence


def witnesses(exprs, k):
    # Compile only our own arithmetic templates, never dataset text.
    funcs = []
    for e in exprs:
        scope = {}
        exec(render("python", "compute", e), scope)  # noqa: S102 - generator-owned arithmetic templates only
        funcs.append(scope["compute"])
    pool = [[], [0], [k, -k, k, 0, -k], [1, 1, -1, -1], [k + 1, -k - 1, 0, k, k]]
    pool.extend([v] * n for n in (1, 2, k + 1, 2 * k + 1) for v in range(-k - 2, k + 3))
    pool.extend([[j * k for j in range(6)], list(range(-3, 8)), [0, 1, -k, 2 * k, k]])
    pool.extend([[0, k, k, k + 1], [-1, -1, 0, 1], [1, 1, k + 1]])
    selected = [[], [0]]
    for f in funcs[1:]:
        match = next((xs for xs in pool if f(xs) != funcs[0](xs)), None)
        if match is None:
            raise ValueError(exprs)
        selected.append(match)
    selected.append(pool[2])
    cases = [(list(xs), funcs[0](xs)) for xs in dict.fromkeys(map(tuple, selected))]
    # Prefer a first attempt that already catches one bug.
    options = []
    for xs, y in reversed(cases):
        live = [i for i, f in enumerate(funcs[1:]) if f(xs) == y]
        if live:
            options.append((live, (xs, y)))
    live, weak = min(options, key=lambda item: len(item[0]))
    return cases, weak, live


# State-dependent contracts exercise behaviors beyond independent filtering.
SPECIAL = [
    (
        "winner",
        "a == 0 || x > values[a - 1] + K",
        "a == 0 || x >= values[a - 1] + K",
        "i + 1",
        "i",
        "replaces the incumbent on a margin tie",
        "returns a zero-based index",
    ),
    (
        "runs",
        "i == 0 || x != values[i - 1]",
        "i == 0 || x > values[i - 1]",
        "a + K",
        "a + 1",
        "ignores descending transitions",
        "forgets the per-run fee",
    ),
    (
        "limit",
        "a + x <= K",
        "a + x < K",
        "a + x",
        "x",
        "rejects the exact limit",
        "resets the balance on acceptance",
    ),
    (
        "invalid",
        "x < 0 || x > K",
        "x > K",
        "i + 1",
        "a + 1",
        "accepts negative readings",
        "counts errors instead of reporting the last invalid position",
    ),
    (
        "clipped",
        "x > K && x <= 2 * K",
        "x >= K && x <= 2 * K",
        "a + 1",
        "a + i + 1",
        "treats the cap as overflow",
        "adds positions instead of counting clipped samples",
    ),
]


def special_rows():
    for base, c, b, u, v, bug, other in SPECIAL:
        for k in range(2, 12):
            exprs = [
                (cond.replace("K", str(k)), update.replace("K", str(k)))
                for cond, update in [(c, u), (b, u), (c, v)]
            ]
            cases, _weak_case, _live = witnesses(exprs, k)
            for lang, ext in EXT.items():
                name = f"{base}_{k}"
                if lang == "go":
                    name = base.title() + str(k)
                codes = [render(lang, name, e) for e in exprs]
                stub, answer = suite(lang, name, cases)
                if lang == "python":
                    codes = [
                        "class Ledger:\n    @staticmethod\n" + indent(code, "    ")
                        for code in codes
                    ]
                    stub, answer = [
                        s.replace("import " + name, "import Ledger").replace(
                            " " + name + "(", " Ledger." + name + "("
                        )
                        for s in (stub, answer)
                    ]
                cond, update = exprs[0]
                t = TestGenTask(
                    f"{lang}-{base}-{k}",
                    f"{lang}-{base}",
                    lang,
                    f"Test {name} over integer lists. Start a at zero. For each zero-based index i and value x, if {cond}, set a to {update}. Return a.",
                    "solution." + ext,
                    codes[0],
                    [
                        Mutant("condition", bug, codes[1]),
                        Mutant("update", other, codes[2]),
                    ],
                    stub,
                    answer,
                    base,
                )
                yield {
                    **asdict(t),
                    "messages": initial_messages(t)
                    + [{"role": "assistant", "content": answer}],
                }


def generate(held=False):
    if not held:
        yield from special_rows()
    for j, rule in enumerate(HELD if held else RULES):
        for h, fold in enumerate(FOLDS):
            if held and j != h:
                continue
            for k in [3] if held else range(2, 4):
                exprs = [expressions(rule, fold, k, v) for v in range(3)]
                cases, weak_case, live = witnesses(exprs, k)
                for lang, ext in EXT.items():
                    base = rule[0] + "_" + fold[0]
                    name = base + "_" + str(k)
                    if lang == "go":
                        name = name.title().replace("_", "")
                    codes = [render(lang, name, e) for e in exprs]
                    stub, answer = suite(lang, name, cases)
                    c, u = exprs[0]
                    t = TestGenTask(
                        f"{lang}-{base}-{k}",
                        f"{lang}-{base}",
                        lang,
                        f"Test {name} on integer lists (length <= 12, values -20 to 20). Start a at zero. At each zero-based index i with value x, if {c}, set a to {u}. Return a. Division is integral.",
                        "solution." + ext,
                        codes[0],
                        [
                            Mutant("selection", rule[-1], codes[1]),
                            Mutant("aggregation", fold[-1], codes[2]),
                        ],
                        stub,
                        answer,
                        fold[0],
                    )
                    row = asdict(t)
                    if not held:
                        msgs = initial_messages(t)
                        if k == 2 and (j + h) % 2 == 0:
                            weak = suite(lang, name, [weak_case])[1]
                            msgs.extend(
                                [
                                    {"role": "assistant", "content": weak, "weight": 0},
                                    feedback(
                                        TestGenResult(
                                            survivors=[
                                                t.mutants[i].description for i in live
                                            ]
                                        )
                                    ),
                                ]
                            )
                        row["messages"] = msgs + [
                            {"role": "assistant", "content": answer}
                        ]
                    yield row


def verify(row):
    t = TestGenTask.from_dict(row)
    r = verify_testgen_candidate(t, t.reference_tests)
    if not r.tests_pass:
        raise ValueError((t.task_id, r))
    if len(row.get("messages", [])) == 5:
        r = verify_testgen_candidate(t, row["messages"][2]["content"])
        if (
            not r.ref_pass
            or r.infra_error
            or r.tests_pass
            or feedback(r) != row["messages"][3]
        ):
            raise ValueError((t.task_id, r))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true")
    p.add_argument("--langs", nargs="+", choices=EXT, default=list(EXT))
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    for split in ("eval", "train"):
        rows = list(generate(split == "eval"))
        if args.verify:
            chosen = [r for r in rows if r["language"] in args.langs]
            with ThreadPoolExecutor(args.jobs) as pool:
                for i, _ in enumerate(pool.map(verify, chosen), 1):
                    if i % 50 == 0:
                        print("verified", i, flush=True)
        (DATA / f"{split}_testgen_v1.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
        print(split, len(rows), flush=True)


if __name__ == "__main__":
    main()
