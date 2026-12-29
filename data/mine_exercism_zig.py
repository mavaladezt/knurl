"""Mine verified Zig 0.14.0 repairs from MIT-licensed Exercism practice exercises."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from verifier.zig_sandbox import (
    ZigTask,
    _MASK,
    load_zig_rewards_config,
    verify_zig_candidate,
)

RAW_DIR = REPO_ROOT / "data/raw/exercism-zig/exercises/practice"
OUT_TRAIN = REPO_ROOT / "data/train_zig_exercism_v1.jsonl"
OUT_EVAL = REPO_ROOT / "data/eval_zig_exercism_v1.jsonl"


def _generate_mutations(src: str) -> list[tuple[str, str, str]]:
    """Change one code span per variant, preserving literal and comment contents."""
    signature = r"(\bpub fn \w+\([^)]*\)\s+)"
    rules = [
        ("drop_comptime", "comptime", r"\bcomptime\s+", ""),
        ("force_comptime", "comptime", r"\breturn (?=\w)", "return comptime "),
        ("allocator_pointer", "allocator", r"(: )(std\.mem\.Allocator)\b", r"\1*\2"),
        ("drop_allocator", "allocator", r"\b(?:allocator|alloc|gpa),\s*", ""),
        ("wrong_alloc", "allocator", r"\.alloc\(", ".create("),
        ("drop_free", "allocator", r"\bdefer\s+\w+\.free\([^;]+\);", ""),
        ("drop_try", "error_union", r"\btry\s+", ""),
        ("drop_error_union", "error_union", r"\)\s*!", ") "),
        ("error_as_null", "error_union", r"\breturn error\.\w+", "return null"),
        ("drop_optional", "optional", r"([:)]\s*)\?", r"\1"),
        ("drop_unwrap", "optional", r"\.\?", ""),
        ("wrong_fallback", "optional", r"\borelse\b", "catch"),
        ("mutable_slice", "slice", r"\[\]const ", "[]"),
        ("slice_pointer", "slice", r"\[\]", "[*]"),
        ("slice_length", "slice", r"\.len\b", ".length"),
        ("slice_start", "slice", r"\[0?\.\.", "[1.."),
        ("drop_cast", "types", r"@(?:intCast|floatCast|truncate)\(([\w.]+)\)", r"\1"),
        ("wrong_cast", "types", r"@intCast\(", "@intFromFloat("),
        ("immutable_local", "compiler", r"\bvar ", "const "),
        ("unused_mutability", "compiler", r"^([ \t]+)const ", r"\1var "),
        ("missing_return", "compiler", r"\breturn (?=[^;])", ""),
        ("wrong_argument", "types", r"(\b\w+: )(?:[iu]\d+|usize|f\d+)\b", r"\1bool"),
        ("wrong_result", "types", signature + r"[^{\n]+(?= \{)", r"\1void"),
        ("missing_export", "compiler", r"\bpub fn ", "fn "),
        ("wrong_name", "compiler", r"\bpub fn (\w+)", r"pub fn \1Impl"),
        ("missing_symbol", "compiler", r"\breturn\b", "return result +"),
    ]
    masked = _MASK.sub(lambda m: "~" * len(m[0]), src)
    seen = {src}
    variants = []
    for name, category, pattern, replacement in rules:
        match = re.search(pattern, masked, re.MULTILINE)
        if not match or "~" in match[0]:
            continue
        broken = src[:match.start()] + match.expand(replacement) + src[match.end():]
        if broken not in seen:
            seen.add(broken)
            variants.append((name, category, broken))
    return variants


def _load_tests(ex_dir: Path) -> tuple[str, dict[str, str]]:
    slug = ex_dir.name
    names = {slug, slug.replace("-", "_")}
    tests = {}
    for path in sorted(ex_dir.glob("test_*.zig")):
        names.add(path.stem.removeprefix("test_"))
        tests[path.name] = path.read_text(encoding="utf-8")
    if not tests:
        return "", {}
    pattern = r'@import\s*\(\s*"(?:' + "|".join(map(re.escape, sorted(names))) + r')\.zig"\s*\)'
    for name, body in tests.items():
        tests[name] = re.sub(pattern, '@import("solution.zig")', body)
    if not any('@import("solution.zig")' in body for body in tests.values()):
        return "", {}
    if len(tests) == 1:
        return next(iter(tests.values())), {}
    # Import separate test modules to avoid collisions between top-level declarations.
    imports = "".join(f'    _ = @import("{name}");\n' for name in tests)
    return "test {\n" + imports + "}\n", tests


def _mine_exercise(ex_dir: Path) -> list[dict[str, Any]]:
    example = ex_dir / ".meta/example.zig"
    tests, extras = _load_tests(ex_dir)
    if not example.is_file() or not tests:
        return []
    slug = ex_dir.name
    reference = example.read_text(encoding="utf-8")
    task = ZigTask(
        slug, "", "", "", "", tests, reference_solution=reference,
        extra_files=extras, source="exercism_zig_mined", license="MIT",
    )
    config = load_zig_rewards_config()

    def verify(code: str):
        result = verify_zig_candidate(
            task, code, rewards_config=config, is_raw_code=True, run_strict=False
        )
        if result.infra_error:
            raise RuntimeError(f"{slug}: {result.infra_error}")
        return result

    valid = verify(reference)
    if not valid.tests_pass or re.search(r"\b0 (?:tests )?passed\b", valid.test_output):
        return []

    rows = []
    for name, category, broken in _generate_mutations(reference):
        result = verify(broken)
        diag = result.test_output if result.compile_pass else result.check_stderr
        if result.tests_pass or not diag or diag.startswith("TIMEOUT"):
            continue
        rows.append({
            **task.to_dict(),
            "task_id": f"exzig_{slug}_{name}",
            "family_id": f"exercism_zig_{slug}",
            "description": f"Fix Zig error ({name}) in Exercism '{slug}'.",
            "category": category,
            "error_code": "TEST" if result.compile_pass else "COMPILE",
            "broken_code": broken,
            "broken_compile_pass": result.compile_pass,
            "compiler_error": diag[:2400],
        })
        if len(rows) == 8:
            break
    return rows


def _split_tasks(
    by_ex: dict[str, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if len(by_ex) < 25:
        sys.exit(f"Only {len(by_ex)} verified exercises, need 25 for holdout")
    ranked = sorted(
        by_ex, key=lambda slug: hashlib.sha256(f"knurl_zig_holdout_{slug}".encode()).digest()
    )
    holdout = set(ranked[:25])
    evaluation = [rows[0] for slug, rows in sorted(by_ex.items()) if slug in holdout]
    training = [row for slug, rows in sorted(by_ex.items()) if slug not in holdout for row in rows]
    return training, evaluation


def main() -> None:
    if not RAW_DIR.is_dir():
        sys.exit(f"Missing Exercism checkout at {RAW_DIR}")
    exercises = sorted(p for p in RAW_DIR.iterdir() if p.is_dir())
    print(f"Mining {len(exercises)} MIT Exercism Zig exercises...", flush=True)
    by_ex = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for path, rows in zip(exercises, pool.map(_mine_exercise, exercises)):
            if rows:
                by_ex[path.name] = rows
            else:
                print(f"Skipped {path.name}", flush=True)
    training, evaluation = _split_tasks(by_ex)
    for output, tasks in ((OUT_TRAIN, training), (OUT_EVAL, evaluation)):
        with output.open("w", encoding="utf-8") as stream:
            for task in tasks:
                stream.write(json.dumps(task) + "\n")
        print(f"Wrote {len(tasks)} tasks to {output}")


if __name__ == "__main__":
    main()
