"""Deterministic clean-room telemetry and accounting libraries for edit training."""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verifier.diff_sandbox import (
    EXT,
    DiffTask,
    apply_patch,
    feedback,
    initial_messages,
    verify_diff_candidate,
)

# Independent per-record contributions. Inputs are small nonnegative integer units.
TRAIN = {
    "volume": "x",
    "expense": "y",
    "balance": "x - y",
    "traffic": "x + y",
    "product": "x * y",
    "energy": "x * x",
    "variance_cost": "(x - y) * (x - y)",
    "weighted": "x * k + y",
    "discount": "x - y * k",
    "premium": "(x + y) * k",
    "remainder": "x % k",
    "alignment": "(k - x % k) % k",
    "parity": "(x + y) % 2",
    "exposure": "x * (y + k)",
    "reserve": "k - x - y",
    "offset": "x + k",
    "spread": "x * x - y * y",
    "packed": "x * 256 + y",
    "band": "(x + y) % k",
    "checksum": "(x * 31 + y) % k",
    "footprint": "(x + k) * (y + k)",
    "square_load": "(x + y) * (x + y)",
    "margin": "(x - y) * k",
    "burden": "y * y + x",
}
EVAL = {
    "cross_charge": "x * y + k",
    "imbalance": "(x - y) * (x + k)",
    "tail_cost": "(x % k) * y",
    "round_down": "x - x % k",
    "pair_energy": "x * x + y * y",
    "wrapped_gap": "(x + k - y % k) % k",
    "headroom": "k * k - x * y",
    "combined_fee": "x + y + x * y",
    "quadratic_fee": "x * (x + y) + k",
    "interleave": "(x % k) * k + y % k",
}
# Held-out arithmetic faults, expressed before language-specific rendering.
# Each pair is (correct subexpression, faulty subexpression).
EVAL_FAULTS = {
    "imbalance": ("x + k", "x * k"),  # treating an offset as a multiplier
    "pair_energy": ("x * x + y * y", "x * x + y"),  # unsquared secondary reading
    "wrapped_gap": ("(x + k - y % k) % k", "(x + k - y % k)"),  # missing wrap
    "combined_fee": ("x + y + x * y", "(x + y + x) * y"),  # misplaced grouping
    "interleave": ("(x % k) * k", "(x % k) * (k + 1)"),  # wrong radix
}
DOMAINS = [
    "meter",
    "shipment",
    "order",
    "ledger",
    "sensor",
    "quota",
    "batch",
    "invoice",
    "packet",
    "inventory",
]


def patch(path, edits):
    return (
        "```diff-edit\n"
        + "".join(
            f"<<<<<<< SEARCH {path}\n{a}\n=======\n{b}\n>>>>>>> REPLACE\n"
            for a, b in edits
        )
        + "```"
    )


def generate(lang, index, v, held=False):
    name, expr = list((EVAL if held else TRAIN).items())[index]
    domain = DOMAINS[v]
    typ = domain.title()
    path = "solution." + EXT[lang]
    k = 3 + index + v
    if name == "checksum" and k == 31:
        k += 1  # Avoid cancelling the coefficient.
    rng = random.Random(f"{lang}-{name}-{v}")
    headers = {
        "python": f'''"""Integer summaries for daily {domain} reconciliation."""
from dataclasses import dataclass

SCALE = {k}


@dataclass(frozen=True)
class {typ}:
    """Primary and secondary readings in base units."""
    primary: int
    secondary: int''',
        "typescript": f"""/** Integer summaries for daily {domain} reconciliation. */
export const SCALE = {k};

export interface {typ} {{
    readonly primary: number;
    readonly secondary: number;
}}""",
        "go": f"""// Package reports reconciles daily {domain} readings.
package reports

const SCALE = {k}

type {typ} struct {{
    primary int
    secondary int
}}""",
        "rust": f"""// Integer summaries for daily {domain} reconciliation.
pub const SCALE: i32 = {k};

#[derive(Debug)]
pub struct {typ} {{
    pub primary: i32,
    pub secondary: i32,
}}""",
        "cpp": f"""// Integer summaries for daily {domain} reconciliation.
#include <vector>
#include <cstddef>

constexpr int SCALE = {k};

struct {typ} {{
    int primary;
    int secondary;
}};""",
    }
    policies = [
        ("", "all records"),
        ("row.primary > 0", "records with positive primary"),
        ("row.primary >= row.secondary", "records where primary is at least secondary"),
        ("row.secondary < SCALE", "records with secondary below SCALE"),
        ("row.primary % 2 == 0", "records with even primary"),
        ("row.primary != row.secondary", "records where the readings differ"),
        (
            "row.primary + row.secondary >= SCALE",
            "records whose sum reaches or exceeds SCALE",
        ),
        ("row.secondary > 0", "records with positive secondary"),
        ("row.secondary % 2 == 0", "records with even secondary"),
        ("row.primary <= SCALE", "records with primary at most SCALE"),
    ]
    condition, scope = policies[v]
    reduction = "sum"
    if not held and v in (1, 6):
        # Only minimize when an eligible record can beat the zero baseline.
        negative = {"balance", "discount", "reserve", "spread", "margin"}
        reduction = "floor" if v == 6 and name in negative else "peak"

    def render(key, formula):
        import re

        val = re.sub(
            r"\b[xyk]\b",
            lambda m: {"x": "row.primary", "y": "row.secondary", "k": "SCALE"}[m[0]],
            formula,
        )
        op = (
            reduction
            if key == name
            else ("sum", "peak", "floor", "sum", "count")[list(TRAIN).index(key) % 5]
        )
        verb = {
            "peak": "Find the maximum (at least zero) of",
            "floor": "Find the minimum (at most zero) of",
            "sum": "Sum",
            "count": "Count positive values of",
        }[op]
        title = f"{verb} {key.replace('_', ' ')} across eligible {domain} records."
        fn = key.title().replace("_", "") if lang == "go" else key
        signature, init, loop, ret = {
            "python": (
                f"def {fn}(rows: list[{typ}]) -> int:",
                "total = 0",
                "for row in rows:",
                "return total",
            ),
            "go": (
                f"func {fn}(rows []{typ}) int {{",
                "total := 0",
                "for _, row := range rows {",
                "return total",
            ),
            "rust": (
                f"pub fn {fn}(rows: &[{typ}]) -> i32 {{",
                "let mut total = 0;",
                "for row in rows {",
                "total",
            ),
            "cpp": (
                f"int {fn}(const std::vector<{typ}>& rows) {{",
                "int total = 0;",
                "for (const auto& row : rows) {",
                "return total;",
            ),
            "typescript": (
                f"export function {fn}(rows: readonly {typ}[]): number {{",
                "let total = 0;",
                "for (const row of rows) {",
                "return total;",
            ),
        }[lang]
        semi = ";" if lang in ("typescript", "rust", "cpp") else ""
        body = (
            [signature, '    """' + title + '"""']
            if lang == "python"
            else ["// " + title, signature]
        )
        body += ["    " + init, "    " + loop]
        guard = condition if key == name else policies[rng.randrange(len(policies))][0]
        if guard:
            if lang == "python":
                body += ["        if not (" + guard + "):", "            continue"]
            elif lang == "cpp" or lang == "typescript":
                body += ["        if (!(" + guard + ")) continue;"]
            else:
                body += ["        if !(" + guard + ") { continue" + semi + " }"]
        if op == "sum":
            body += ["        total += " + val + semi]
        else:
            decl = {
                "python": "value = ",
                "go": "value := ",
                "cpp": "const int value = ",
                "rust": "let value = ",
                "typescript": "const value = ",
            }[lang]
            body += ["        " + decl + val + semi]
            check = {
                "peak": "value > total",
                "floor": "value < total",
                "count": "value > 0",
            }[op]
            change = "total += 1" if op == "count" else "total = value"
            if lang == "python":
                body += ["        if " + check + ":", "            " + change]
            elif lang in ("cpp", "typescript"):
                body += ["        if (" + check + ") { " + change + "; }"]
            else:
                body += ["        if " + check + " { " + change + semi + " }"]
        if lang != "python":
            body += ["    }"]
        body += ["    " + ret]
        if lang != "python":
            body += ["}"]
        # Name extrema by metric so initializer repairs identify their family
        # without copying the entire function signature into both sides.
        if op in ("peak", "floor"):
            body = [line.replace("total", f"{key}_{op}") for line in body]
        return body, fn

    target, fn = render(name, expr)
    helpers = rng.sample(sorted(set(TRAIN) - {name}), 16 + v % 6)
    sections = [headers[lang]] + [
        "\n".join(render(key, TRAIN[key])[0]) for key in helpers
    ]
    slot = rng.randrange(1, len(sections) + 1)
    desc = f"Repair {fn}. Sum {expr} over {scope} where x is primary, y is secondary and k is SCALE. Return zero for empty input. Preserve the other summaries."
    if reduction != "sum":
        desc = desc.replace(
            "Sum ", ("Maximize " if reduction == "peak" else "Minimize ")
        ).replace("Return zero", "Always include zero as a candidate. Return zero")
    kind = "logic"
    fixed = target[:]
    update = next(
        i
        for i, line in enumerate(target)
        if "total +=" in line or " = value" in line
    )
    edits = []
    if held:
        if name == "cross_charge":
            # The service fee was charged once per batch instead of per record.
            kind = "multi"
            target[update] = target[update].replace(" + SCALE", "")
            ret = -1 if lang == "python" else -2
            target[ret] = fixed[ret].replace("total", "total + SCALE")
            edits = [("\n".join(target[update:]), "\n".join(fixed[update:]))]
        elif name in EVAL_FAULTS:
            good, bad = EVAL_FAULTS[name]
            target = render(name, expr.replace(good, bad))[0]
        else:
            # Eligibility boundary, inverted threshold, or wrong parity.
            old, new = {
                "tail_cost": (">=", ">"),
                "round_down": ("<", ">"),
                "headroom": (">=", "<"),
                "quadratic_fee": ("==", "!="),
            }[name]
            target[4] = target[4].replace(old, new)
    elif v in (5, 8):
        kind = "multi"
        target[2] = target[2].replace("0", "SCALE")
        target[update] = target[update].replace("+=", "-=")
        edits = [
            ("\n".join(target[:3]), "\n".join(fixed[:3])),
            (target[update], fixed[update]),
        ]
    elif v == 2:
        # A partial schema migration left the declaration and two readers stale.
        kind = "multi"
        desc += " Restore the primary field in the record declaration and both stale readers using legacy_value."
        for pos in [0] + rng.sample(
            [
                i
                for i in range(1, len(sections))
                if any(
                    "primary" in line
                    and ("+=" in line or "value =" in line or "value :=" in line)
                    for line in sections[i].splitlines()
                )
            ],
            2,
        ):
            lines = sections[pos].splitlines()
            a = next(
                i
                for i, line in enumerate(lines)
                if "primary" in line and "if " not in line
            )
            good = "\n".join(lines[: a + 1])
            lines[a] = lines[a].replace("primary", "legacy_value")
            edits.append(("\n".join(lines[: a + 1]), good))
            sections[pos] = "\n".join(lines)
    elif v in (1, 6):
        kind = "type"
        target[2] = target[2].replace("0", '"0"')
    elif v == 3 and lang == "rust":
        kind = "ownership"
        target[3] = "    for &row in rows {"
    elif v == 3 and lang == "cpp":
        kind = "ub"
        target[3] = (
            "    for (std::size_t i = 0; i <= rows.size(); ++i) {\n        const auto& row = rows[i];"
        )
    elif v == 3 and lang == "go":
        kind = "race"
        sections[0] = sections[0].replace(
            "package reports", 'package reports\n\nimport "sync"'
        )
        target[3] = (
            "    var wg sync.WaitGroup\n    for _, row := range rows {\n        wg.Add(1)\n        go func(row "
            + typ
            + ") {\n            defer wg.Done()"
        )
        # The filter runs inside the worker and must return instead of continuing.
        target[4] = target[4].replace("continue", "return")
        target[-3] = "        }(row)\n    }\n    wg.Wait()"
        desc += " Remove the race by accumulating sequentially."
        edits = [
            ("\n".join(target[3:-2]), "\n".join(fixed[3:-2])),
            ('import "sync"', ""),
        ]
    elif v in (4, 9) and "primary" in target[update]:
        target[update] = target[update].replace("primary", "secondary")
    elif v == 7:
        target[update] = target[update].replace("+=", "=")
    else:
        target[update] = target[update].replace("+=", "-=")
    sections.insert(slot, "\n".join(target))
    original = "\n\n\n".join(sections) + "\n"
    if not edits:
        i = next(i for i, line in enumerate(target) if line != fixed[i])
        # Generic loop edits otherwise leak identical answers
        # across unrelated formula families.
        j = 0 if kind in ("ownership", "ub") else i
        while original.count("\n" + "\n".join(target[j : i + 1]) + "\n") != 1:
            j -= 1
        edits = [("\n".join(target[j : i + 1]), "\n".join(fixed[j : i + 1]))]
    tests = {
        "python": f"from solution import {typ}, {fn}\n\ndef test_summary() -> None:\n",
        "typescript": 'const assert = require("node:assert/strict");\nconst api = require("./solution.js");\nrequire("node:test")("summary", () => {\n',
        "go": 'package reports\nimport "testing"\nfunc TestSummary(t *testing.T) {\n',
        "rust": 'include!("solution.rs");\n#[test]\nfn summary() {\n',
        "cpp": '#include "solution.cpp"\n#include <cassert>\nint main() {\n',
    }
    test = tests[lang]
    outputs = []
    for rows in [
        [],
        [(1, k + 2)],
        [(k + 1, 1)],
        [(7, 2), (2, 1), (1, 0), (0, 0), (k + 3, 2), (4, 4)],
        [(0, 4), (13, 3), (k, 1)],
        [(rng.randrange(40), rng.randrange(12)) for _ in range(12)],
    ]:
        # Only the fixed expression catalogue is evaluated.
        values = [
            eval(expr, {"__builtins__": {}}, {"x": x, "y": y, "k": k})
            for x, y in rows
            if not condition
            or eval(
                condition.replace("row.", ""),
                {"__builtins__": {}},
                {"primary": x, "secondary": y, "SCALE": k},
            )
        ]
        expected = {
            "sum": sum(values),
            "peak": max([0, *values]),
            "floor": min([0, *values]),
        }[reduction]
        outputs.append(expected)
        records = ", ".join(
            {
                "python": f"{typ}({x}, {y})",
                "cpp": f"{{{x}, {y}}}",
                "go": f"{{{x}, {y}}}",
                "rust": f"{typ} {{ primary: {x}, secondary: {y} }}",
                "typescript": f"{{primary: {x}, secondary: {y}}}",
            }[lang]
            for x, y in rows
        )
        test += (
            "    "
            + {
                "python": f"assert {fn}([{records}]) == {expected}",
                "typescript": f"assert.equal(api.{fn}([{records}]), {expected});",
                "go": f'if got := {fn}([]{typ}{{{records}}}); got != {expected} {{ t.Errorf("got %d, want {expected}", got) }}',
                "rust": f"assert_eq!({fn}(&[{records}]), {expected});",
                "cpp": f"assert({fn}({{{records}}}) == {expected});",
            }[lang]
            + "\n"
        )
    if lang != "python":
        test += "});\n" if lang == "typescript" else "}\n"
    assert any(outputs), (lang, name, v)
    family = f"{lang}-{name}"
    t = DiffTask(
        f"{family}-{domain}",
        family,
        lang,
        desc,
        path,
        original,
        test,
        reference_patch=patch(path, edits),
        category=kind,
    )
    code, result = apply_patch(t, t.reference_patch)
    assert (
        code and "\n".join(fixed) in code and 140 <= len(original.splitlines()) <= 320
    ), (t.task_id, result)
    row = asdict(t)
    if not held:
        messages = initial_messages(t)
        if (index + v) % 4 == 0:
            old, new = edits[0]
            attempt = patch(path, [("  " + old, new)])
            if (index + v) % 8 == 0:
                # Searching just the loop header misses the surrounding function context.
                attempt = patch(path, [(fixed[3], "\n".join(fixed[3 : update + 1]))])
            _, err = apply_patch(t, attempt)
            assert "SEARCH" in err.patch_error, (t.task_id, err)
            messages.extend(
                [{"role": "assistant", "content": attempt, "weight": 0}, feedback(err)]
            )
        row["messages"] = messages + [
            {"role": "assistant", "content": t.reference_patch}
        ]
    return row


def verify(row):
    t = DiffTask.from_dict(row)
    base = verify_diff_candidate(
        t, f"```{t.language}\n{t.original_code}```", whole_file=True
    )
    ref = verify_diff_candidate(t, t.reference_patch)
    if (
        base.infra_error
        or not base.patch_applied
        or base.tests_pass
        or not ref.tests_pass
    ):
        raise RuntimeError((t.task_id, base, ref))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--langs", nargs="+", default=list(EXT))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    langs = list(dict.fromkeys(",".join(args.langs).split(",")))
    if not set(langs) <= EXT.keys():
        p.error("unknown language")
    for held in (True, False):
        split = "eval" if held else "train"
        rows = [
            generate(l, i, v, held)
            for l in langs
            for i in range(len(EVAL if held else TRAIN))
            for v in ([i] if held else range(10))
        ]
        if args.verify:
            for row in rows:
                verify(row)
        # A filtered check must never truncate the release datasets.
        if set(langs) == EXT.keys() or not args.verify:
            suffix = "" if set(langs) == EXT.keys() else "_" + "_".join(langs)
            output = ROOT / "data" / f"{split}_diff_v1{suffix}.jsonl"
            with tempfile.NamedTemporaryFile(
                mode="w", dir=output.parent, delete=False
            ) as stream:
                for row in rows:
                    stream.write(json.dumps(row) + "\n")
            Path(stream.name).replace(output)
        print(split, len(rows), "verified" if args.verify else "generated", flush=True)


if __name__ == "__main__":
    main()
