"""Deterministic multi-site migrations in integer stream reporting libraries."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from importlib.util import find_spec
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verifier.diff_sandbox import (
    EXT, DiffTask, apply_patch, initial_messages, parse_patch, verify_diff_candidate,
)

# Family, input fields, legacy contribution, required contribution.
# Inputs are nonnegative. Keep remainder operands nonnegative across runtimes.
TRAIN = [
    ("stock", "received sold", "x + y", "x - y"),
    ("payroll", "hours rate", "x + y", "x * y"),
    ("freight", "weight distance", "x * y", "x * y + k"),
    ("refund", "gross returned", "x", "x - y"),
    ("battery", "charged drained", "y - x", "x - y"),
    ("visits", "direct referral", "x", "x + y"),
    ("tickets", "adult child", "x + y", "x * 2 + y"),
    ("storage", "pages metadata", "x * k", "x * k + y"),
    ("overtime", "hours bonus", "x + y", "(x + y) * k"),
    ("rewards", "points spent", "x - y", "x * k - y"),
    ("quota", "used pending", "k - x", "k - x - y"),
    ("pallet", "boxes loose", "x + y * k", "x * k + y"),
    ("excess", "actual budget", "x - k + 1", "x - y"),
    ("distance", "east north", "x * x", "x * x + y * y"),
    ("compute", "cpu gpu", "x * k + y", "x + y * k"),
    ("invoice", "subtotal credit", "x + k", "x + k - y"),
    ("penalty", "late missed", "x + y", "x + y * y"),
    ("throughput", "reads writes", "x - y", "x + y"),
    ("capacity", "slots reserved", "x * k - y", "(x - y) * k"),
    ("deposit", "cash checks", "x + k", "x + y"),
    ("harvest", "crates lost", "x - y", "x * k - y"),
    ("seating", "tables standing", "x * y", "x * k + y"),
    ("printing", "sheets copies", "x * y", "(x + 1) * y"),
    ("rental", "days extras", "x * k + y", "x * k + y + k"),
]
VAL = [
    ("packing", "items spare", "x + y", "(x + y) % k"),
    ("clock", "minutes offset", "x + y", "(x + y) % 60"),
    ("shard", "tenant bucket", "x * k + y", "(x * k + y) % 31"),
    ("sequence", "counter step", "x", "(x + y) % 256"),
    ("rotation", "angle delta", "x + y", "(x + y) % 360"),
    ("calendar", "weekday duration", "x", "(x + y) % 7"),
]
EVAL = [
    ("alignment", "size header", "k - (x + y) % k", "(k - (x + y) % k) % k"),
    ("codec", "high low", "x * 255 + y", "x * 256 + y"),
    ("drift", "observed target", "x * x - y * y", "(x - y) * (x - y)"),
    ("billing", "minutes calls", "x + y * k", "x + y * k + y"),
    ("variance", "sample baseline", "(x + y) * (x - y)", "(x - y) * (x - y)"),
    ("padding", "payload prefix", "x - x % k + y", "x + y - (x + y) % k"),
    ("latency", "seconds millis", "x * 60 + y", "x * 1000 + y"),
    ("ring", "cursor origin", "x + k - y % k", "(x % k + k - y % k) % k"),
    ("sensor", "reading bias", "x * k - y", "(x + y) * k"),
    ("risk", "events severity", "x * y + k", "x * y * y + k"),
    ("allocation", "blocks tail", "x * k + y", "x * k + y % k"),
    ("checksum", "seed byte", "(x + y) * 31 % k", "(x * 31 + y) % k"),
]
# Independent predicate regressions, paired with the calculation bugs above.
HELD_RULES = [
    ("x > 0", "x != 0 or y != 0", "empty_payload"),
    ("x <= 255", "x <= 255 and y <= 255", "unchecked_low_byte"),
    ("x > y", "x != y", "one_sided_drift"),
    ("x > k", "y > 0", "wrong_billing_gate"),
    ("x != 0", "y != 0", "missing_baseline"),
    ("x >= k", "x + y >= k", "excluded_prefix"),
    ("y <= 1000", "y < 1000", "invalid_milliseconds"),
    ("x != y", "x % k != y % k", "aliasing_cursors"),
    ("x >= y", "x + y <= k", "calibration_range"),
    ("x > 0 or y > 0", "x > 0 and y > 0", "partial_event"),
    ("y > 0", "x > 0 or y > 0", "lost_full_blocks"),
    ("y < k", "y < 256", "modulus_as_byte_limit"),
]
# Behavioral specs keep held-out prompts independent of the reference syntax.
SPECS = {
    "alignment": ("skip only entries with both lengths zero",
                  "return the minimum padding to align the combined length to LIMIT, including zero"),
    "codec": ("require both components to fit unsigned bytes",
              "pack the two bytes in big-endian order"),
    "drift": ("include deviations in either direction, excluding equality",
              "use the squared distance from the target"),
    "billing": ("bill all and only rows with calls",
                "charge one unit per minute plus LIMIT and one handling unit per call"),
    "variance": ("reject only zero baselines",
                 "use the squared deviation from the baseline"),
    "padding": ("require the combined payload and prefix to fill at least one LIMIT-sized block",
                "round the combined length down to a whole multiple of LIMIT"),
    "latency": ("reject millisecond components outside the canonical subsecond range",
                "convert the full interval to milliseconds"),
    "ring": ("skip positions that coincide on the LIMIT-slot ring, even across rotations",
             "measure forward distance from origin to cursor modulo LIMIT, always nonnegative"),
    "sensor": ("include only readings whose sum with bias is at most LIMIT",
               "add the bias before scaling by LIMIT"),
    "risk": ("require both a positive event count and positive severity",
             "charge LIMIT once per row plus squared severity per event"),
    "allocation": ("include every nonempty allocation, even with no tail",
                   "count LIMIT per block plus only the tail remainder modulo LIMIT"),
    "checksum": ("accept exactly unsigned byte inputs regardless of the checksum modulus",
                 "multiply only the seed by 31, then add the byte and reduce modulo LIMIT"),
}
TRAIN_RULES = [
    ("x > k", "x >= k", "inclusive_minimum"),
    ("x < k", "x <= k", "inclusive_cap"),
    ("x == k", "x >= k", "threshold_not_equality"),
    ("x >= k", "x < k", "inverted_band"),
    ("x <= k", "x != k", "excluded_sentinel"),
    ("x > k", "x + y > k", "combined_threshold"),
]
POOLS = {"train": TRAIN, "val": VAL, "eval": EVAL}
VARIANTS = {"train": 10, "val": 2, "eval": 1}
MODES = {
    "Total": "result + value",
    "Last": "value",
    "Peak": "value",
    "Floor": "value",
    "Squares": "result + value * value",
    "Positive": "result + 1",
    "Negative": "result + 1",
    "AboveLimit": "result + 1",
    "Nonzero": "result + 1",
    "AtLimit": "result + 1",
    "BelowLimit": "result + 1",
    "Zero": "result + 1",
    "PositiveTotal": "result + value",
    "NegativeTotal": "result + value",
}
FILTERS = {
    "Peak": "value > result", "Floor": "value < result",
    "Positive": "value > 0", "Negative": "value < 0",
    "AboveLimit": "value > k", "Nonzero": "value != 0",
    "AtLimit": "value == k", "BelowLimit": "value < k", "Zero": "value == 0",
    "PositiveTotal": "value > 0", "NegativeTotal": "value < 0",
}


def patch(path, edits):
    return "```diff-edit\n" + "".join(
        f"<<<<<<< SEARCH {path}\n{old}\n=======\n{new}\n>>>>>>> REPLACE\n"
        for old, new in edits
    ) + "```"


def render(lang, typ, fields, k):
    a, b = fields.split()
    header = {
        "python": f'from dataclasses import dataclass\n\nLIMIT = {k}\n\n@dataclass(frozen=True)\nclass {typ}:\n    {a}: int\n    {b}: int',
        "typescript": f'export const LIMIT = {k};\n\nexport interface {typ} {{\n    readonly {a}: number;\n    readonly {b}: number;\n}}',
        "go": f'package reports\n\nconst LIMIT = {k}\n\ntype {typ} struct {{\n    {a} int\n    {b} int\n}}',
        "rust": f'pub const LIMIT: i32 = {k};\n\npub struct {typ} {{\n    pub {a}: i32,\n    pub {b}: i32,\n}}',
        "cpp": f'#include <vector>\n\nconstexpr int LIMIT = {k};\n\nstruct {typ} {{\n    int {a};\n    int {b};\n}};',
    }[lang]

    def expr(s):
        names = {"x": "row." + a, "y": "row." + b, "k": "LIMIT"}
        s = re.sub(r"\b[xyk]\b", lambda m: names[m[0]], s)
        return s if lang == "python" else s.replace(" and ", " && ").replace(" or ", " || ")

    def function(name, mode, guard, formula):
        start = {
            "python": f"def {name}(rows: list[{typ}]) -> int:\n    result = 0\n    for row in rows:",
            "typescript": f"export function {name}(rows: readonly {typ}[]): number {{\n    let result = 0;\n    for (const row of rows) {{",
            "go": f"func {name}(rows []{typ}) int {{\n    result := 0\n    for _, row := range rows {{",
            "rust": f"pub fn {name}(rows: &[{typ}]) -> i32 {{\n    let mut result = 0;\n    for row in rows {{",
            "cpp": f"int {name}(const std::vector<{typ}>& rows) {{\n    int result = 0;\n    for (const auto& row : rows) {{",
        }[lang]
        semi = "" if lang in ("python", "go") else ";"
        decl = {"python": "value =", "go": "value :=", "typescript": "let value: number =",
                "cpp": "const int value =", "rust": "let value ="}[lang]
        lines = [start]

        def condition(test):
            if lang == "python":
                return f"if {test}:"
            if lang in ("rust", "go"):
                return f"if {test} {{"
            return f"if ({test}) {{"

        lines += ["        " + condition(expr(guard)), f"            {decl} {expr(formula)}{semi}"]
        indent = "            "
        if mode in FILTERS:
            lines.append(indent + condition(expr(FILTERS[mode])))
            indent += "    "
        lines.append(indent + "result = " + MODES[mode] + semi)
        if lang != "python":
            if mode in FILTERS:
                lines.append("            }")
            lines += ["        }", "    }"]
        lines.append("    result" if lang == "rust" else "    return result" + semi)
        if lang != "python":
            lines.append("}")
        return "\n".join(lines)

    return header, function, expr


def tests(lang, typ, fields, cases):
    a, b = fields.split()
    lines = [{
        "python": "import solution as api\n\ndef test_reports() -> None:",
        "typescript": 'const api = require("./solution.js");\nconst assert = require("node:assert/strict");\nrequire("node:test")("reports", () => {',
        "go": 'package reports\nimport "testing"\nfunc TestReports(t *testing.T) {',
        "rust": 'include!("solution.rs");\n#[test]\nfn reports() {',
        "cpp": '#include "solution.cpp"\n#include <cassert>\nint main() {',
    }[lang]]
    for i, (rows, checks) in enumerate(cases):
        data = ", ".join({
            "python": f"api.{typ}({x}, {y})", "typescript": f"{{{a}: {x}, {b}: {y}}}",
            "rust": f"{typ} {{ {a}: {x}, {b}: {y} }}",
            "go": f"{{{x}, {y}}}", "cpp": f"{{{x}, {y}}}",
        }[lang] for x, y in rows)
        var = f"batch{i}"
        lines.append("    " + {
            "python": f"{var} = [{data}]", "typescript": f"const {var} = [{data}];",
            "rust": f"let {var} = &[{data}];", "go": f"{var} := []{typ}{{{data}}}",
            "cpp": f"std::vector<{typ}> {var} = {{{data}}};",
        }[lang])
        for name, want in checks:
            call = f"{name}({var})"
            lines.append("    " + {
                "python": f"assert api.{call} == {want}",
                "typescript": f"assert.equal(api.{call}, {want});",
                "go": f'if {call} != {want} {{ t.Error("{call}") }}',
                "rust": f"assert_eq!({call}, {want});", "cpp": f"assert({call} == {want});",
            }[lang])
    if lang != "python":
        lines.append("});" if lang == "typescript" else "}")
    return "\n".join(lines) + "\n"


def score(mode, rule, rows, k):
    # Only expressions from the static catalogue above are evaluated.
    guard, formula = rule
    result = 0
    for x, y in rows:
        env = dict(x=x, y=y, k=k, result=result)
        if eval(guard, {"__builtins__": {}}, env):
            env["value"] = eval(formula, {"__builtins__": {}}, env)
            if mode not in FILTERS or eval(FILTERS[mode], {"__builtins__": {}}, env):
                result = eval(MODES[mode], {"__builtins__": {}}, env)
    return result


def generate(lang, split, index, variant):
    family, fields, old, new = POOLS[split][index]
    rng = random.Random(f"{family}-{variant}")
    k = 17 if family == "checksum" else 4 + index + variant
    if split == "train":
        guard, fixed, pattern = TRAIN_RULES[index % len(TRAIN_RULES)]
    elif split == "val":
        guard, fixed, pattern = "x == 0 and y > 0", "x == 0 or y > 0", "union_filter"
    else:
        guard, fixed, pattern = HELD_RULES[index]
    typ = family.title() + "Entry"
    header, function, expr = render(lang, typ, fields, k)
    path = "solution." + EXT[lang]
    count = 2 + (index + variant) % 3
    points = [(0, 1), (k, 2), (1, 0), (k + 1, k), (1, 2), (2, 1),
              (k, k), (k + 1, 0), (0, 0), (0, k), (1, 256), (2, 1000),
              (1, k + 1), (k + 2, 1), (k + 2, k + 3), (0, 360)]
    if family == "codec":
        points.append((256, 1))
    modes = list(MODES)
    if family in ("penalty", "distance", "latency", "codec", "drift", "variance", "risk"):
        modes.remove("Squares")
    rng.shuffle(modes)
    if split == "eval":
        # Include a direct numeric observation of each rule in the locked tests.
        modes.sort(key=lambda mode: mode not in ("Total", "Last"))
    legacy = (guard, old)
    targets = {}
    witnesses = []
    for j in range(count):
        rule = (fixed, old) if (j + variant) % 2 == 0 else (guard, new)
        for mode in modes:
            if mode in targets:
                continue
            witness = next((p for p in points if
                            score(mode, legacy, [p], k) != score(mode, rule, [p], k)), None)
            if witness is not None:
                targets[mode] = rule
                witnesses.append([witness])
                break
        else:
            raise ValueError((family, rule, "unobservable edit"))

    rng.shuffle(modes)
    sections, edits, requests, reports = [header], [], [], []
    for mode in modes:
        name = family.title() + mode
        rule = targets.get(mode, legacy)
        reports.append((name, mode, rule))
        before = function(name, mode, *legacy)
        sections.append(before)
        if mode in targets:
            after = function(name, mode, *rule)
            left, right = before.splitlines(), after.splitlines()
            end = next(i for i, (a, b) in enumerate(zip(left, right)) if a != b) + 1
            edits.append(("\n".join(left[:end]), "\n".join(right[:end])))
            if split == "eval":
                selection, calculation = SPECS[family]
                request = selection if rule[0] != guard else "for each accepted row, " + calculation
            else:
                request = (
                    f"accept exactly rows satisfying {expr(fixed)}" if rule[0] != guard
                    else f"compute each accepted value as {expr(new)}"
                )
            requests.append(f"{name}: {request}")
    batches = [[], *witnesses, points[:9], rng.sample(points, 6)]
    cases = [(rows, [(name, score(mode, rule, rows, k)) for name, mode, rule in reports])
             for rows in batches]
    rng.shuffle(requests)
    desc = (f"Correct the {family} reports for nonnegative inputs. "
            "Change only the listed rules. Keep each report's other logic and all unlisted reports intact.\n"
            + "\n".join("- " + request for request in requests))
    task = DiffTask(f"{lang}-{family}-{variant}", family, lang, desc, path,
                    "\n\n\n".join(sections) + "\n", tests(lang, typ, fields, cases),
                    reference_patch=patch(path, edits), category=pattern)
    row = asdict(task)
    row["bug_pattern"] = pattern
    row["scenario"] = f"{family}-{variant}"
    if split != "eval":
        row["messages"] = initial_messages(task) + [
            {"role": "assistant", "content": task.reference_patch}
        ]
    return row


def dataset():
    result = {}
    for split, families in POOLS.items():
        rows = [generate(lang, split, i, v) for i in range(len(families))
                for v in range(VARIANTS[split]) for lang in EXT]
        random.Random(42).shuffle(rows)
        result[split] = rows
    return result


def digest(body):
    return hashlib.sha256(body.strip().encode()).hexdigest()


def skeleton(body):
    body = re.sub(r"//[^\n]*|#[^\n]*|/\*.*?\*/|\"[^\"]*\"", "", body, flags=re.S)
    return re.sub(r"\s+", "", re.sub(r"\w+", "_", body))


def fingerprints(rows, split):
    keys = {key: set() for key in ("task_id", "family_id", "scenario", "bug_pattern",
                                   "prompt", "code", "skeleton", "patch", "edit_shape")}
    for row in rows:
        task = DiffTask.from_dict(row)
        for key in ("task_id", "family_id", "scenario", "bug_pattern"):
            if not row[key].strip() or (key == "task_id" and row[key] in keys[key]):
                raise ValueError(f"invalid {key}")
            keys[key].add(row[key])
        messages = initial_messages(task)
        if split != "eval" and row["messages"] != messages + [
            {"role": "assistant", "content": task.reference_patch}
        ]:
            raise ValueError("inconsistent messages")
        keys["prompt"].add(digest(json.dumps(messages, sort_keys=True)))
        keys["patch"].add(digest(task.reference_patch))
        hunks = parse_patch(task.reference_patch)
        code, result = apply_patch(task, task.reference_patch)
        lines = task.original_code.splitlines()
        if (not code or not task.test_code.strip() or not 120 <= len(lines) <= 260
                or not 2 <= len(hunks) <= 4 or result.changed_lines != len(hunks)):
            raise ValueError((task.task_id, result))
        end = -1
        for _, old, new in hunks:
            if (old[:-1] != new[:-1] or old[-1].strip() == new[-1].strip()
                    or lines.count(old[-1]) < 2 or len(old) < 2):
                raise ValueError("invalid edit or missing ambiguity")
            start = lines.index(old[0])
            if start <= end or lines[start:start + len(old)] != old:
                raise ValueError("hunks must be separated")
            end = start + len(old)
            keys["edit_shape"].add((skeleton(old[-1]), skeleton(new[-1])))
        for body in (task.original_code, code):
            keys["code"].add(digest(body))
            keys["skeleton"].add(digest(skeleton(body)))
    return keys


def audit(splits):
    keys = {}
    for split, families in POOLS.items():
        rows = splits[split]
        expected = len(families) * VARIANTS[split]
        if Counter(r["language"] for r in rows) != {lang: expected for lang in EXT}:
            raise ValueError("unexpected language counts")
        keys[split] = fingerprints(rows, split)
        if len(keys[split]["family_id"]) != len(families):
            raise ValueError("missing families")
    if len(keys["eval"]["bug_pattern"]) < 12:
        raise ValueError("missing archetypes")
    overlap = {}
    for a, b in combinations(keys, 2):
        counts = {k: len(keys[a][k] & keys[b][k]) for k in keys[a]}
        if any(counts.values()):
            raise ValueError(f"leakage {a}/{b} {counts}")
        overlap[f"{a}/{b}"] = counts
    return overlap


def missing(lang):
    if lang == "python":
        return [m for m in ("mypy", "pytest") if find_spec(m) is None]
    commands = {"go": ["go"], "typescript": ["tsc", "node"], "cpp": ["g++"], "rust": ["rustc"]}
    return [cmd for cmd in commands[lang] if not shutil.which(cmd)]


def verify(row):
    task = DiffTask.from_dict(row)
    result = verify_diff_candidate(task, task.reference_patch)
    if not result.tests_pass or result.infra_error:
        raise RuntimeError((task.task_id, result))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-missing-toolchains", action="store_true")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    splits = dataset()
    print(audit(splits), flush=True)
    absent = {lang: missing(lang) for lang in EXT if missing(lang)}
    if absent and not args.skip_missing_toolchains:
        parser.error(f"missing {absent}, use --skip-missing-toolchains to omit live checks")
    print("Skipped toolchains", absent, flush=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        for split in ("eval", "val", "train"):
            rows = [r for r in splits[split] if r["language"] not in absent]
            for i, _ in enumerate(pool.map(verify, rows), 1):
                if i % 60 == 0 or i == len(rows):
                    print(split, "verified", i, flush=True)
    for split, rows in splits.items():
        output = ROOT / "data" / f"{split}_diff_v2.jsonl"
        with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")
        Path(stream.name).replace(output)
        print(split, len(rows), Counter(len(parse_patch(r["reference_patch"])) for r in rows))


if __name__ == "__main__":
    main()
