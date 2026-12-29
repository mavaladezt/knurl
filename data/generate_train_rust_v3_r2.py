#!/usr/bin/env python3
"""Generate and compiler-verify the clean-room Round 2 Rust-v3 dataset & bundle.

Outputs:
  - data/rust_v3_r2_train.jsonl (exact 1,600 rows: 640 replay + 480 synth + 288 semantic + 192 ownership)
  - data/rust_v3_r2_val.jsonl   (exact 160 rows: 80 synth + 48 semantic + 32 ownership; 0 shared families with train)
  - data/rust_v3_r2_summary.json
  - dist/knurl_rust_v3_r2_bundle.tar.gz (rust_v3_r2_train.jsonl + rust_v3_r2_val.jsonl at archive root)
"""

from __future__ import annotations

import collections
import io
import json
import os
import random
import re
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from rust_v3_r2_lib import (  # noqa: E402
    REPAIR_SYSTEM_PROMPTS,
    STATIC_EXCLUSION_NAMES,
    SYNTH_SYSTEM_PROMPTS,
    ProblemCase,
)
from rust_v3_r2_lib.ownership_repair import build_ownership_repair  # noqa: E402
from rust_v3_r2_lib.semantic_repair import build_semantic_repair  # noqa: E402
from rust_v3_r2_lib.synth_part1 import build_synth_part1  # noqa: E402
from rust_v3_r2_lib.synth_part2 import build_synth_part2  # noqa: E402

REMOTE_HOST = os.environ.get("KNURL_REMOTE_HOST", "localhost")
REPLAY_BUNDLE = REPO_ROOT / "dist" / "knurl_rust_full_9b_bundle.tar.gz"
TRAIN_OUT = REPO_ROOT / "data" / "rust_v3_r2_train.jsonl"
VAL_OUT = REPO_ROOT / "data" / "rust_v3_r2_val.jsonl"
SUMMARY_OUT = REPO_ROOT / "data" / "rust_v3_r2_summary.json"
BUNDLE_OUT = REPO_ROOT / "dist" / "knurl_rust_v3_r2_bundle.tar.gz"

MAX_ROW_CHARS = 12_000
REPLAY_TARGET = 640
SEED = 20261222

FORBIDDEN_CODE_SNIPPETS = (
    "unsafe {",
    "unsafe fn",
    "todo!(",
    "unimplemented!(",
    "#[allow(",
    "#[expect(",
    "#[cfg(test)]",
)

REMOTE_RUNNER_PY = r'''
import concurrent.futures
import json
import os
import re
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
env = os.environ.copy()
env["PATH"] = f"{os.path.expanduser('~')}/.cargo/bin:{env.get('PATH', '')}"

def run_cmd(cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)

# 1. Compile & test all solution chunks
sol_files = sorted((root / "sol_chunks").glob("*.rs"))
def verify_sol_chunk(rs_path: Path):
    bin_path = rs_path.with_suffix(".bin")
    c = run_cmd(["rustc", "--edition", "2021", "--test", str(rs_path), "-o", str(bin_path)])
    if c.returncode != 0:
        return {"file": rs_path.name, "ok": False, "stage": "compile", "stderr": c.stderr[:4000]}
    t = run_cmd([str(bin_path), "--test-threads=4"])
    if t.returncode != 0:
        return {"file": rs_path.name, "ok": False, "stage": "test", "stdout": t.stdout[-4000:], "stderr": t.stderr[-2000:]}
    m = re.search(r"test result: ok\. (\d+) passed; (\d+) failed;", t.stdout)
    passed = int(m.group(1)) if m else 0
    failed = int(m.group(2)) if m else -1
    return {"file": rs_path.name, "ok": failed == 0 and passed > 0, "passed": passed, "failed": failed}

# 2. Compile & test all semantic-repair buggy chunks (MUST compile cleanly AND every test MUST fail)
bug_files = sorted((root / "bug_chunks").glob("*.rs"))
def verify_bug_chunk(rs_path: Path):
    bin_path = rs_path.with_suffix(".bin")
    c = run_cmd(["rustc", "--edition", "2021", "--test", str(rs_path), "-o", str(bin_path)])
    if c.returncode != 0:
        return {"file": rs_path.name, "ok": False, "stage": "compile", "stderr": c.stderr[:4000]}
    t = run_cmd([str(bin_path), "--test-threads=4"])
    m = re.search(r"test result: \w+\. (\d+) passed; (\d+) failed;", t.stdout)
    passed = int(m.group(1)) if m else -1
    failed = int(m.group(2)) if m else -1
    unexpected_pass = re.findall(r"test (\S+) \.\.\. ok", t.stdout)
    return {
        "file": rs_path.name,
        "ok": (passed == 0 and failed > 0),
        "passed": passed,
        "failed": failed,
        "unexpected_pass": unexpected_pass[:20],
    }

# 3. Compile all broken ownership files individually (MUST fail compile; capture real rustc stderr)
own_files = sorted((root / "broken_own").glob("*.rs"))
def verify_own_file(rs_path: Path):
    task_id = rs_path.stem
    out_rmeta = rs_path.with_suffix(".rmeta")
    c = run_cmd([
        "rustc", "--edition", "2021", "--crate-type", "lib",
        "--emit=metadata", "--color=never",
        str(rs_path), "-o", str(out_rmeta),
    ])
    err = c.stderr.replace(str(rs_path), "src/lib.rs")
    has_err = (c.returncode != 0) and ("error" in err)
    return {"task_id": task_id, "ok": has_err, "returncode": c.returncode, "stderr": err.strip()[:3000]}

with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
    sol_res = list(ex.map(verify_sol_chunk, sol_files))
    bug_res = list(ex.map(verify_bug_chunk, bug_files))
    own_res = list(ex.map(verify_own_file, own_files))

print(json.dumps({
    "sol": sol_res,
    "bug": bug_res,
    "own": own_res,
}))
'''


def _extract_pub_fn_names(rust_code: str) -> List[str]:
    return re.findall(r"\bpub\s+(?:async\s+)?fn\s+([a-zA-Z_][a-zA-Z0-9_]*)", rust_code)


def _check_static_exclusions(cases: List[ProblemCase]) -> None:
    hits = []
    for c in cases:
        names = {c.fn_name, c.family_id} | set(_extract_pub_fn_names(c.solution_code))
        overlap = names & STATIC_EXCLUSION_NAMES
        if overlap:
            hits.append((c.task_id, sorted(overlap)))
    if hits:
        raise ValueError(f"Static exclusion overlap detected: {hits[:10]}")


def _check_clean_code(cases: List[ProblemCase]) -> None:
    bad = []
    for c in cases:
        for tok in FORBIDDEN_CODE_SNIPPETS:
            if tok in c.solution_code:
                bad.append((c.task_id, tok))
    if bad:
        raise ValueError(f"Forbidden snippet in solution_code: {bad[:10]}")


def _make_test_chunk(items: List[Tuple[str, str, str]]) -> str:
    """Build a single Rust --test file with isolated modules for each (mod_name, code, test_body)."""
    parts = ["#![allow(unused, dead_code, unused_imports, unused_variables, unused_mut)]"]
    for mod_name, code, test_body in items:
        indented_test = "\n".join("        " + ln for ln in test_body.splitlines())
        parts.append(
            f"mod {mod_name} {{\n"
            f"{code}\n"
            f"    #[test]\n"
            f"    fn run_case() {{\n"
            f"{indented_test}\n"
            f"    }}\n"
            f"}}"
        )
    return "\n\n".join(parts) + "\n"


def _add_tar_bytes(tf: tarfile.TarFile, arcname: str, data: bytes) -> None:
    ti = tarfile.TarInfo(name=arcname)
    ti.size = len(data)
    tf.addfile(ti, io.BytesIO(data))


def verify_on_remote(cases: List[ProblemCase]) -> Dict[str, object]:
    """Run real rustc + unit tests on remote-host for every generated case."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        _add_tar_bytes(tf, "runner.py", REMOTE_RUNNER_PY.encode("utf-8"))

        # 1. All 1,120 solutions split into 8 chunks
        sol_chunks = 8
        chunk_size = (len(cases) + sol_chunks - 1) // sol_chunks
        for ci in range(sol_chunks):
            sub = cases[ci * chunk_size : (ci + 1) * chunk_size]
            if not sub:
                continue
            src = _make_test_chunk([(c.task_id, c.solution_code, c.test_code) for c in sub])
            _add_tar_bytes(tf, f"sol_chunks/sol_{ci:02d}.rs", src.encode("utf-8"))

        # 2. All 336 semantic-repair buggy versions split into 4 chunks
        sem_cases = [c for c in cases if c.category == "r2_semantic_repair"]
        bug_chunks = 4
        b_size = (len(sem_cases) + bug_chunks - 1) // bug_chunks
        for ci in range(bug_chunks):
            sub = sem_cases[ci * b_size : (ci + 1) * b_size]
            if not sub:
                continue
            src = _make_test_chunk([(c.task_id, c.buggy_code or "", c.test_code) for c in sub])
            _add_tar_bytes(tf, f"bug_chunks/bug_{ci:02d}.rs", src.encode("utf-8"))

        # 3. All 224 broken ownership files individually
        own_cases = [c for c in cases if c.category == "r2_ownership_behavior"]
        for c in own_cases:
            _add_tar_bytes(tf, f"broken_own/{c.task_id}.rs", (c.buggy_code or "").encode("utf-8"))

    payload = buf.getvalue()
    remote_dir = f"/tmp/knurl_r2_verify_{os.getpid()}"
    remote_cmd = (
        f"rm -rf {remote_dir} && mkdir -p {remote_dir} && "
        f"tar -xzf - -C {remote_dir} && "
        f"python3 {remote_dir}/runner.py {remote_dir}; "
        f"rc=$?; rm -rf {remote_dir}; exit $rc"
    )
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", REMOTE_HOST, remote_cmd],
        input=payload,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Remote verification failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout.decode('utf-8', 'replace')[:4000]}\n"
            f"STDERR:\n{proc.stderr.decode('utf-8', 'replace')[:4000]}"
        )
    report = json.loads(proc.stdout.decode("utf-8"))

    # Inspect solution results
    sol_failures = [r for r in report["sol"] if not r["ok"]]
    if sol_failures:
        raise RuntimeError(f"Solution verification failures:\n{json.dumps(sol_failures, indent=2)}")
    total_sol_passed = sum(r["passed"] for r in report["sol"])
    if total_sol_passed != len(cases):
        raise RuntimeError(f"Expected {len(cases)} passing solution tests, got {total_sol_passed}")

    # Inspect semantic buggy results
    bug_failures = [r for r in report["bug"] if not r["ok"]]
    if bug_failures:
        raise RuntimeError(f"Semantic buggy verification failures:\n{json.dumps(bug_failures, indent=2)}")
    total_bug_failed = sum(r["failed"] for r in report["bug"])
    if total_bug_failed != len(sem_cases):
        raise RuntimeError(f"Expected {len(sem_cases)} failing buggy tests, got {total_bug_failed}")

    # Inspect broken ownership compile results and attach real rustc errors
    own_failures = [r for r in report["own"] if not r["ok"]]
    if own_failures:
        raise RuntimeError(f"Ownership broken-code unexpectedly compiled:\n{json.dumps(own_failures[:5], indent=2)}")
    err_map = {r["task_id"]: r["stderr"] for r in report["own"]}
    for c in cases:
        if c.category == "r2_ownership_behavior":
            c.compiler_error = err_map[c.task_id]

    return {
        "solutions_compiled_and_passed": total_sol_passed,
        "solutions_expected": len(cases),
        "semantic_buggy_compiled_and_failed_tests": total_bug_failed,
        "semantic_buggy_expected": len(sem_cases),
        "ownership_broken_failed_compile_with_real_rustc": len(err_map),
        "ownership_broken_expected": len(own_cases),
    }


def sample_stratified_replay(target: int, rng: random.Random) -> Tuple[List[dict], Dict[str, int]]:
    """Stratified-sample `target` rows (< MAX_ROW_CHARS) from rust_full_9b_train.jsonl."""
    with tarfile.open(REPLAY_BUNDLE, "r:gz") as tf:
        raw_rows = [json.loads(line) for line in tf.extractfile("rust_full_9b_train.jsonl")]

    by_cat: Dict[str, List[dict]] = collections.defaultdict(list)
    for r in raw_rows:
        total_chars = sum(len(m["content"]) for m in r["messages"])
        if total_chars >= MAX_ROW_CHARS:
            continue
        cat = r.get("category") or "unknown"
        by_cat[cat].append(r)

    total_elig = sum(len(v) for v in by_cat.values())
    if total_elig < target:
        raise RuntimeError(f"Not enough eligible replay rows (<{MAX_ROW_CHARS} chars): {total_elig} < {target}")

    # Largest-remainder proportional allocation across all categories
    cats = sorted(by_cat.keys())
    exact = {cat: (len(by_cat[cat]) * target) / total_elig for cat in cats}
    alloc = {cat: min(len(by_cat[cat]), int(exact[cat])) for cat in cats}
    rem = target - sum(alloc.values())
    remainders = sorted(cats, key=lambda c: (exact[c] - alloc[c], len(by_cat[c])), reverse=True)
    for cat in remainders:
        if rem == 0:
            break
        if alloc[cat] < len(by_cat[cat]):
            alloc[cat] += 1
            rem -= 1

    sampled: List[dict] = []
    for cat in cats:
        pool = list(by_cat[cat])
        rng.shuffle(pool)
        for row in pool[: alloc[cat]]:
            # Normalize metadata cleanly while preserving original messages & category
            out_row = {
                "task_id": f"replay_{row.get('task_id', len(sampled))}",
                "root_task_id": row.get("root_task_id", row.get("task_id", "")),
                "family_id": f"replay::{row.get('family_id', cat)}",
                "category": f"replay_{cat}",
                "replay_orig_category": cat,
                "lang": "rust",
                "source_file": "rust_full_9b_train.jsonl",
                "mode": row.get("mode") or "reference",
                "kind": row.get("kind") or ("multi_turn" if len(row["messages"]) > 3 else "single_turn"),
                "messages": row["messages"],
            }
            sampled.append(out_row)

    assert len(sampled) == target, f"Expected {target} replay rows, got {len(sampled)}"
    return sampled, alloc


def format_case_row(c: ProblemCase, idx: int) -> dict:
    if c.category == "r2_synthesis":
        sys_prompt = SYNTH_SYSTEM_PROMPTS[idx % len(SYNTH_SYSTEM_PROMPTS)]
        user_content = (
            f"### Specification\n{c.spec}\n\n"
            f"Implement this in clean, safe standard-library Rust (edition 2021)."
        )
    elif c.category == "r2_semantic_repair":
        sys_prompt = REPAIR_SYSTEM_PROMPTS[idx % len(REPAIR_SYSTEM_PROMPTS)]
        user_content = (
            f"### Specification\n{c.spec}\n\n"
            f"### Current `src/lib.rs` (Compiles, but Fails Edge-Case Tests)\n"
            f"```rust\n{c.buggy_code}\n```\n\n"
            f"### Observed Test Failure\n{c.failure_hint}\n\n"
            f"Fix the implementation so it compiles cleanly and passes all edge cases."
        )
    elif c.category == "r2_ownership_behavior":
        sys_prompt = REPAIR_SYSTEM_PROMPTS[(idx + 1) % len(REPAIR_SYSTEM_PROMPTS)]
        user_content = (
            f"### Specification (Exact Runtime Behavior Must Be Preserved)\n{c.spec}\n\n"
            f"### Broken `src/lib.rs`\n"
            f"```rust\n{c.buggy_code}\n```\n\n"
            f"### `rustc` Compiler Error Output\n"
            f"```text\n{c.compiler_error}\n```\n\n"
            f"Fix the ownership/lifetime/trait error while preserving the exact behavior specified above."
        )
    else:
        raise ValueError(f"Unknown category: {c.category}")

    assistant_content = f"```rust\n{c.solution_code}\n```"
    return {
        "task_id": c.task_id,
        "root_task_id": c.task_id,
        "family_id": c.family_id,
        "category": c.category,
        "topic": c.topic,
        "lang": "rust",
        "source_file": "generate_train_rust_v3_r2.py",
        "mode": "reference",
        "kind": "single_turn",
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
    }


def main() -> None:
    rng = random.Random(SEED)

    # 1. Build all clean-room cases (already family-split BEFORE instantiation)
    all_cases: List[ProblemCase] = []
    all_cases.extend(build_synth_part1())
    all_cases.extend(build_synth_part2())
    all_cases.extend(build_semantic_repair())
    all_cases.extend(build_ownership_repair())

    # 2. Verify counts & disjoint families BEFORE compilation
    train_cases = [c for c in all_cases if c.split == "train"]
    val_cases = [c for c in all_cases if c.split == "val"]

    train_fams = {c.family_id for c in train_cases}
    val_fams = {c.family_id for c in val_cases}
    shared_fams = train_fams & val_fams
    if shared_fams:
        raise RuntimeError(f"Train/Val share problem families: {shared_fams}")

    train_by_cat = collections.Counter(c.category for c in train_cases)
    val_by_cat = collections.Counter(c.category for c in val_cases)
    assert train_by_cat == {"r2_synthesis": 480, "r2_semantic_repair": 288, "r2_ownership_behavior": 192}, train_by_cat
    assert val_by_cat == {"r2_synthesis": 80, "r2_semantic_repair": 48, "r2_ownership_behavior": 32}, val_by_cat

    # Unique task_ids check
    task_ids = [c.task_id for c in all_cases]
    assert len(task_ids) == len(set(task_ids)), "Duplicate task_id found!"

    # Static exclusion & code hygiene checks
    _check_static_exclusions(all_cases)
    _check_clean_code(all_cases)

    print(
        f"[1/4] Built {len(all_cases)} clean-room cases "
        f"(train={len(train_cases)} across {len(train_fams)} families, "
        f"val={len(val_cases)} across {len(val_fams)} disjoint families). "
        f"Static exclusion overlap: 0."
    )

    # 3. Remote compiler & unit-test verification on remote-host
    print(f"[2/4] Verifying all {len(all_cases)} solutions + 336 buggy semantic + 224 broken ownership on {REMOTE_HOST}...")
    verify_stats = verify_on_remote(all_cases)
    print(f"      Verification PASSED: {json.dumps(verify_stats)}")

    # 4. Stratified replay sampling (640 rows)
    print(f"[3/4] Sampling {REPLAY_TARGET} stratified replay rows from {REPLAY_BUNDLE.name}...")
    replay_rows, replay_alloc = sample_stratified_replay(REPLAY_TARGET, rng)

    # 5. Format ChatML JSONL rows
    new_train_rows = [format_case_row(c, i) for i, c in enumerate(train_cases)]
    val_rows = [format_case_row(c, i) for i, c in enumerate(val_cases)]
    train_rows = replay_rows + new_train_rows

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    # 6. Final strict assertions
    assert len(train_rows) == 1600, f"Expected 1600 train rows, got {len(train_rows)}"
    assert len(val_rows) == 160, f"Expected 160 val rows, got {len(val_rows)}"

    final_train_fams = {r["family_id"] for r in train_rows}
    final_val_fams = {r["family_id"] for r in val_rows}
    assert final_train_fams.isdisjoint(final_val_fams), "Final train/val family_id overlap!"

    max_train_chars = max(sum(len(m["content"]) for m in r["messages"]) for r in train_rows)
    max_val_chars = max(sum(len(m["content"]) for m in r["messages"]) for r in val_rows)
    assert max_train_chars < MAX_ROW_CHARS, f"Train row exceeds {MAX_ROW_CHARS} chars: {max_train_chars}"
    assert max_val_chars < MAX_ROW_CHARS, f"Val row exceeds {MAX_ROW_CHARS} chars: {max_val_chars}"

    unique_new_sys_prompts = {r["messages"][0]["content"] for r in new_train_rows + val_rows}
    assert len(unique_new_sys_prompts) == 6, f"Expected 6 new system prompts, got {len(unique_new_sys_prompts)}"

    # 7. Write JSONL files and package bundle
    TRAIN_OUT.parent.mkdir(parents=True, exist_ok=True)
    BUNDLE_OUT.parent.mkdir(parents=True, exist_ok=True)

    with TRAIN_OUT.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with VAL_OUT.open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with tarfile.open(BUNDLE_OUT, "w:gz") as tf:
        tf.add(TRAIN_OUT, arcname="rust_v3_r2_train.jsonl")
        tf.add(VAL_OUT, arcname="rust_v3_r2_val.jsonl")

    summary = {
        "bundle_path": str(BUNDLE_OUT),
        "bundle_size_bytes": BUNDLE_OUT.stat().st_size,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_breakdown": {
            "replay": len(replay_rows),
            "r2_synthesis": train_by_cat["r2_synthesis"],
            "r2_semantic_repair": train_by_cat["r2_semantic_repair"],
            "r2_ownership_behavior": train_by_cat["r2_ownership_behavior"],
        },
        "val_breakdown": {
            "r2_synthesis": val_by_cat["r2_synthesis"],
            "r2_semantic_repair": val_by_cat["r2_semantic_repair"],
            "r2_ownership_behavior": val_by_cat["r2_ownership_behavior"],
        },
        "replay_category_allocation": replay_alloc,
        "clean_room_families": {
            "train_families": len(train_fams),
            "val_families": len(val_fams),
            "shared_families": 0,
        },
        "all_families_disjoint": final_train_fams.isdisjoint(final_val_fams),
        "new_system_prompt_variants": len(unique_new_sys_prompts),
        "static_exclusion_overlap": 0,
        "max_row_chars": {
            "train": max_train_chars,
            "val": max_val_chars,
            "limit": MAX_ROW_CHARS,
        },
        "remote_verification": verify_stats,
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"[4/4] Wrote {TRAIN_OUT.name} ({len(train_rows)} rows), {VAL_OUT.name} ({len(val_rows)} rows)")
    print(f"      Packaged {BUNDLE_OUT} ({BUNDLE_OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
