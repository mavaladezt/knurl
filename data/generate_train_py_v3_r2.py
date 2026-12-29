#!/usr/bin/env python3
"""Clean-room Round 2 Py-v3 dataset & bundle generator for Knurl.

Generates:
  - data/py_v3_r2_train.jsonl (exact 1,600 rows):
      * 480 stratified replay rows from dist/knurl_py_v2_bundle.tar.gz (py_v2_train.jsonl)
      * 480 algorithmic function synthesis rows (24 train-only families x 20)
      * 400 complete stdin/stdout program rows (20 train-only families x 20)
      * 240 multi-step semantic debugging rows (12 train-only families x 20)
  - data/py_v3_r2_val.jsonl (exact 160 rows, 100% disjoint families from train):
      * 68 algorithmic function synthesis rows (4 val-only families x 17)
      * 56 complete stdin/stdout program rows (4 val-only families x 14)
      * 36 multi-step semantic debugging rows (3 val-only families x 12)
  - dist/knurl_py_v3_r2_bundle.tar.gz containing py_v3_r2_train.jsonl and
    py_v3_r2_val.jsonl at the archive root.

Every newly generated Python function, stdin/stdout script, and debugging fix
is executed in real python3 subprocesses and verified against an independent
brute-force / reference oracle.
"""

from __future__ import annotations

import ast
import collections
import concurrent.futures
import json
import os
import pickle
import random
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import py_v3_r2_cli as cli_mod
import py_v3_r2_debug as dbg_mod
import py_v3_r2_funcs as funcs_mod

V2_BUNDLE_PATH = REPO_ROOT / "dist" / "knurl_py_v2_bundle.tar.gz"
TRAIN_OUT_PATH = SCRIPT_DIR / "py_v3_r2_train.jsonl"
VAL_OUT_PATH = SCRIPT_DIR / "py_v3_r2_val.jsonl"
SUMMARY_OUT_PATH = SCRIPT_DIR / "py_v3_r2_summary.json"
V3_BUNDLE_PATH = REPO_ROOT / "dist" / "knurl_py_v3_r2_bundle.tar.gz"

# 6 natural equivalent system prompt variants (2 per new task category, no CoT / <think>)
SYS_PROMPTS_FUNC = [
    (
        "You are an expert Python 3.12 algorithm engineer. Implement the requested typed function "
        "accurately and efficiently. Return only the complete Python solution inside a single "
        "```python code block."
    ),
    (
        "Write clean, well-typed Python 3.12 code implementing the specified function and handling "
        "all edge cases. Output only a single ```python code block with no extra commentary."
    ),
]

SYS_PROMPTS_CLI = [
    (
        "You are a competitive programming specialist in Python 3.12. Write a complete standalone "
        "program that reads from sys.stdin and prints the exact required output to stdout. "
        "Return only the complete code in one ```python block."
    ),
    (
        "Solve the algorithmic problem in Python 3.12 as a complete script reading standard input "
        "and writing standard output. Handle all boundary cases and performance constraints. "
        "Output only a single ```python code block."
    ),
]

SYS_PROMPTS_DBG = [
    (
        "You are a senior Python 3.12 debugger. Fix the semantic bug in the provided implementation "
        "while preserving its exact signature and intended specification. Return only the corrected "
        "code inside a single ```python code block."
    ),
    (
        "Identify and repair the algorithmic defect in the given Python 3.12 code so it satisfies "
        "the full specification and edge cases. Respond with only the complete fixed code in one "
        "```python block."
    ),
]

MAX_CHARS_ALLOWED = 10000  # ~2,500-3,000 tokens max, well under 4096 tokens
SEED = 20261222


def _msg_total_chars(row: dict[str, Any]) -> int:
    return sum(len(m["content"]) for m in row["messages"])


def _assistant_chars(row: dict[str, Any]) -> int:
    return len(row["messages"][-1]["content"])


def _sample_replay_rows(rng: random.Random) -> list[dict[str, Any]]:
    """Stratified 480 replay rows from dist/knurl_py_v2_bundle.tar.gz (py_v2_train.jsonl).

    Preserves Python 3.12 typing, repair, multifile contracts, and natural-strict skills
    without letting short single-line repairs dominate, and keeps all rows well under 4096 tokens.
    """
    if not V2_BUNDLE_PATH.exists():
        raise FileNotFoundError(f"Missing v2 bundle: {V2_BUNDLE_PATH}")

    with tarfile.open(V2_BUNDLE_PATH, "r:gz") as tf:
        raw_rows = [json.loads(line) for line in tf.extractfile("py_v2_train.jsonl")]  # type: ignore[union-attr]

    # Filter well under 4096 tokens
    rows = [r for r in raw_rows if _msg_total_chars(r) <= 9500]
    selected: list[dict[str, Any]] = []

    # 1) train_py_v1_single.jsonl -> 240 rows (30 per each of 8 categories, preferring greenfield + longer repairs)
    single_rows = [r for r in rows if r.get("source_file") == "train_py_v1_single.jsonl"]
    by_cat: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in single_rows:
        by_cat[str(r["category"])].append(r)

    cats = sorted(by_cat.keys())
    assert len(cats) == 8, f"Expected 8 single-turn categories, got {cats}"
    for cat in cats:
        pool = by_cat[cat]
        # Balance greenfield (up to 16) + diverse longer reference repairs across families
        gf = [r for r in pool if r.get("mode") == "greenfield"]
        ref = [r for r in pool if r.get("mode") != "greenfield"]
        rng.shuffle(gf)
        gf_take = gf[:16]

        # Round-robin across families for reference rows, prioritizing longer solutions first
        by_fam: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in ref:
            by_fam[str(r["family_id"])].append(r)
        for flist in by_fam.values():
            flist.sort(key=lambda x: (-_assistant_chars(x), x["task_id"]))

        need_ref = 30 - len(gf_take)
        ref_take: list[dict[str, Any]] = []
        fams = sorted(by_fam.keys())
        rng.shuffle(fams)
        while len(ref_take) < need_ref:
            progressed = False
            for f in fams:
                if by_fam[f] and len(ref_take) < need_ref:
                    ref_take.append(by_fam[f].pop(0))
                    progressed = True
            if not progressed:
                break
        assert len(gf_take) + len(ref_take) == 30
        selected.extend(gf_take)
        selected.extend(ref_take)

    # 2) train_py_v1_multifile.jsonl -> 140 rows (10 per each of 14 package_contract families)
    multi_rows = [r for r in rows if r.get("source_file") == "train_py_v1_multifile.jsonl"]
    by_mfam: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in multi_rows:
        by_mfam[str(r["family_id"])].append(r)
    mfams = sorted(by_mfam.keys())
    assert len(mfams) == 14, f"Expected 14 multifile families, got {len(mfams)}"
    for mf in mfams:
        pool = by_mfam[mf]
        gf = [r for r in pool if r.get("mode") == "greenfield"]
        ref = [r for r in pool if r.get("mode") != "greenfield"]
        rng.shuffle(gf)
        rng.shuffle(ref)
        take = gf[:5] + ref[:5]
        if len(take) < 10:
            rem = [r for r in pool if r not in take]
            rng.shuffle(rem)
            take.extend(rem[: 10 - len(take)])
        assert len(take) == 10
        selected.extend(take)

    # 3) rlvr_py_exercism_natural_strict_14b.jsonl -> 70 rows (all 53 unique + 17 hardest/longest recovery/rej)
    nat_rows = [r for r in rows if r.get("source_file") == "rlvr_py_exercism_natural_strict_14b.jsonl"]
    uniq_by_sig: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in nat_rows:
        sig = json.dumps(r["messages"], sort_keys=True)
        uniq_by_sig[sig].append(r)
    nat_take: list[dict[str, Any]] = [grp[0] for grp in uniq_by_sig.values()]
    # Add 17 extra rows capped at max 2 per unique row, prioritizing genuine_recovery & rejection_sampled & longest
    extras_pool = [grp[1] for grp in uniq_by_sig.values() if len(grp) >= 2]
    mode_rank = {"genuine_recovery": 0, "rejection_sampled": 1, "greedy_replay": 2}
    extras_pool.sort(key=lambda r: (mode_rank.get(str(r.get("mode")), 3), -_assistant_chars(r), str(r.get("task_id"))))
    nat_take.extend(extras_pool[: 70 - len(nat_take)])
    assert len(nat_take) == 70, f"Expected 70 natural_strict rows, got {len(nat_take)}"
    selected.extend(nat_take)

    # 4) train_py_exercism_v1.jsonl -> 30 rows (stratified round-robin across families & categories)
    ex_rows = [r for r in rows if r.get("source_file") == "train_py_exercism_v1.jsonl"]
    by_efam: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in ex_rows:
        by_efam[str(r["family_id"])].append(r)
    for flist in by_efam.values():
        flist.sort(key=lambda x: (-_assistant_chars(x), x["task_id"]))
    efams = sorted(by_efam.keys())
    rng.shuffle(efams)
    ex_take: list[dict[str, Any]] = []
    while len(ex_take) < 30:
        progressed = False
        for f in efams:
            if by_efam[f] and len(ex_take) < 30:
                ex_take.append(by_efam[f].pop(0))
                progressed = True
        if not progressed:
            break
    assert len(ex_take) == 30
    selected.extend(ex_take)

    assert len(selected) == 480, f"Expected 480 replay rows, got {len(selected)}"

    # Normalize replay row metadata cleanly while keeping exact ChatML messages
    out: list[dict[str, Any]] = []
    for i, r in enumerate(selected):
        row = dict(r)
        row["bucket"] = "replay_py_v2"
        row["replay_index"] = i
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# Real python3 Subprocess Verification Harness
# ---------------------------------------------------------------------------

FUNC_RUNNER_CODE = r"""
import copy, pickle, sys

payload = pickle.loads(sys.stdin.buffer.read())
code = payload["code"]
func_name = payload["func_name"]
tests = payload["tests"]
expect_failure = payload["expect_failure"]

ns = {}
exec(compile(code, "<candidate>", "exec"), ns)
fn = ns[func_name]

failures = []
for idx, (args, expected) in enumerate(tests):
    args_copy = copy.deepcopy(args)
    try:
        actual = fn(*args_copy)
    except Exception as exc:
        failures.append((idx, f"EXCEPTION: {type(exc).__name__}: {exc}"))
        if expect_failure:
            break
        continue
    if actual != expected:
        failures.append((idx, f"MISMATCH: actual={actual!r} expected={expected!r}"))
        if expect_failure:
            break

if expect_failure:
    if not failures:
        sys.stderr.write("BUGGY_CODE_PASSED_ALL_TESTS\n")
        sys.exit(2)
    sys.exit(0)
else:
    if failures:
        for idx, msg in failures[:3]:
            sys.stderr.write(f"TEST {idx}: {msg}\n")
        sys.exit(1)
    sys.exit(0)
"""


def _verify_task_worker(task: dict[str, Any]) -> tuple[str, bool, str]:
    """Execute one task in real python3 subprocess(es) and verify against its oracle."""
    tid = task["task_id"]
    cat = task["category"]
    code = task["solution_code"]

    try:
        ast.parse(code)
    except SyntaxError as exc:
        return tid, False, f"SyntaxError in solution_code: {exc}"

    if cat == "algo_func_synthesis":
        payload = pickle.dumps({
            "code": code,
            "func_name": task["func_name"],
            "tests": task["tests"],
            "expect_failure": False,
        })
        proc = subprocess.run(
            [sys.executable, "-c", FUNC_RUNNER_CODE],
            input=payload,
            capture_output=True,
            timeout=10,
        )
        if proc.returncode != 0:
            return tid, False, proc.stderr.decode("utf-8", errors="replace").strip()
        return tid, True, f"passed {len(task['tests'])} oracle tests"

    if cat == "stdin_stdout_program":
        for t_idx, (stdin_str, expected_out) in enumerate(task["io_tests"]):
            proc = subprocess.run(
                [sys.executable, "-c", code],
                input=stdin_str,
                capture_output=True,
                text=True,
                timeout=10,
            )
            if proc.returncode != 0:
                return tid, False, f"io_test {t_idx} rc={proc.returncode} stderr={proc.stderr.strip()}"
            if proc.stderr.strip():
                return tid, False, f"io_test {t_idx} non-empty stderr={proc.stderr.strip()}"
            if proc.stdout.strip() != expected_out.strip():
                return (
                    tid,
                    False,
                    f"io_test {t_idx} stdout mismatch:\n  got: {proc.stdout.strip()!r}\n  exp: {expected_out.strip()!r}",
                )
        return tid, True, f"passed {len(task['io_tests'])} stdin/stdout oracle tests"

    if cat == "semantic_debugging":
        buggy = task["buggy_code"]
        try:
            ast.parse(buggy)
        except SyntaxError as exc:
            return tid, False, f"SyntaxError in buggy_code: {exc}"

        # 1) Buggy code MUST fail at least 1 test
        payload_bug = pickle.dumps({
            "code": buggy,
            "func_name": task["func_name"],
            "tests": task["tests"],
            "expect_failure": True,
        })
        proc_bug = subprocess.run(
            [sys.executable, "-c", FUNC_RUNNER_CODE],
            input=payload_bug,
            capture_output=True,
            timeout=10,
        )
        if proc_bug.returncode != 0:
            return tid, False, f"buggy_code failed to fail: {proc_bug.stderr.decode('utf-8', errors='replace').strip()}"

        # 2) Fixed code MUST pass 100% of tests
        payload_fix = pickle.dumps({
            "code": code,
            "func_name": task["func_name"],
            "tests": task["tests"],
            "expect_failure": False,
        })
        proc_fix = subprocess.run(
            [sys.executable, "-c", FUNC_RUNNER_CODE],
            input=payload_fix,
            capture_output=True,
            timeout=10,
        )
        if proc_fix.returncode != 0:
            return tid, False, f"fixed_code failed: {proc_fix.stderr.decode('utf-8', errors='replace').strip()}"
        return tid, True, f"buggy failed + fixed passed {len(task['tests'])} oracle tests"

    return tid, False, f"Unknown category: {cat}"


def _instantiate_tasks(
    split: str,
    families: list[tuple[str, Any]],
    per_family: int,
    category: str,
    sys_prompts: list[str],
    seed_offset: int,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for f_idx, (fam_id, builder) in enumerate(families):
        for i in range(per_family):
            rng = random.Random(SEED + seed_offset + f_idx * 1009 + i * 37)
            spec = builder(i, rng)
            assert spec["family_id"] == fam_id, f"Family mismatch: {spec['family_id']} != {fam_id}"
            tid = f"pyv3r2_{split}_{fam_id}_{i:02d}"
            sys_prompt = sys_prompts[(f_idx + i) % len(sys_prompts)]
            spec["task_id"] = tid
            spec["category"] = category
            spec["split"] = split
            spec["system_prompt"] = sys_prompt
            tasks.append(spec)
    return tasks


def _to_chatml_row(task: dict[str, Any]) -> dict[str, Any]:
    code = task["solution_code"].rstrip() + "\n"
    assistant_content = f"```python\n{code}```"
    return {
        "task_id": task["task_id"],
        "root_task_id": task["task_id"],
        "family_id": task["family_id"],
        "category": task["category"],
        "subtopic": task["subtopic"],
        "bucket": task["category"],
        "lang": "py",
        "source_file": f"py_v3_r2_{task['split']}_{task['category']}",
        "mode": "clean_room_oracle_verified",
        "kind": "single_turn",
        "messages": [
            {"role": "system", "content": task["system_prompt"]},
            {"role": "user", "content": task["user_prompt"]},
            {"role": "assistant", "content": assistant_content},
        ],
    }


def main() -> None:
    t0 = time.time()
    rng = random.Random(SEED)

    # Verify strict family disjointness BEFORE instantiation!
    train_new_fams = (
        {f for f, _ in funcs_mod.TRAIN_FAMILIES}
        | {f for f, _ in cli_mod.TRAIN_FAMILIES}
        | {f for f, _ in dbg_mod.TRAIN_FAMILIES}
    )
    val_new_fams = (
        {f for f, _ in funcs_mod.VAL_FAMILIES}
        | {f for f, _ in cli_mod.VAL_FAMILIES}
        | {f for f, _ in dbg_mod.VAL_FAMILIES}
    )
    assert len(train_new_fams & val_new_fams) == 0, f"Leakage in family registries: {train_new_fams & val_new_fams}"

    # Instantiate all 1,120 new train tasks + 160 new val tasks = 1,280 clean-room tasks
    train_tasks: list[dict[str, Any]] = []
    train_tasks.extend(_instantiate_tasks("train", funcs_mod.TRAIN_FAMILIES, 20, "algo_func_synthesis", SYS_PROMPTS_FUNC, 100_000))
    train_tasks.extend(_instantiate_tasks("train", cli_mod.TRAIN_FAMILIES, 20, "stdin_stdout_program", SYS_PROMPTS_CLI, 200_000))
    train_tasks.extend(_instantiate_tasks("train", dbg_mod.TRAIN_FAMILIES, 20, "semantic_debugging", SYS_PROMPTS_DBG, 300_000))

    val_tasks: list[dict[str, Any]] = []
    val_tasks.extend(_instantiate_tasks("val", funcs_mod.VAL_FAMILIES, 17, "algo_func_synthesis", SYS_PROMPTS_FUNC, 400_000))
    val_tasks.extend(_instantiate_tasks("val", cli_mod.VAL_FAMILIES, 14, "stdin_stdout_program", SYS_PROMPTS_CLI, 500_000))
    val_tasks.extend(_instantiate_tasks("val", dbg_mod.VAL_FAMILIES, 12, "semantic_debugging", SYS_PROMPTS_DBG, 600_000))

    assert len(train_tasks) == 1120, f"Expected 1120 new train tasks, got {len(train_tasks)}"
    assert len(val_tasks) == 160, f"Expected 160 val tasks, got {len(val_tasks)}"

    all_new_tasks = train_tasks + val_tasks
    print(f"Instantiated {len(all_new_tasks)} clean-room tasks ({len(train_tasks)} train + {len(val_tasks)} val).")
    print("Running real python3 subprocess execution + independent oracle verification...")

    max_workers = min(8, os.cpu_count() or 4)
    passed = 0
    failed: list[tuple[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for tid, ok, msg in pool.map(_verify_task_worker, all_new_tasks):
            if ok:
                passed += 1
            else:
                failed.append((tid, msg))

    if failed:
        print(f"VERIFICATION FAILED on {len(failed)}/{len(all_new_tasks)} tasks:")
        for tid, msg in failed[:20]:
            print(f"  [FAIL] {tid}: {msg}")
        sys.exit(1)

    print(f"Oracle verification PASSED: {passed}/{len(all_new_tasks)} (100.0%) in {time.time() - t0:.1f}s!")

    # Sample 480 replay rows from py_v2_train.jsonl
    replay_rows = _sample_replay_rows(rng)
    print(f"Sampled {len(replay_rows)} stratified replay rows from {V2_BUNDLE_PATH.name}.")

    # Assemble final train (1,600) & val (160) ChatML rows
    train_rows = replay_rows + [_to_chatml_row(t) for t in train_tasks]
    val_rows = [_to_chatml_row(t) for t in val_tasks]

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    # Final quality, schema, length, contamination, and disjointness audits
    assert len(train_rows) == 1600, f"Expected 1600 train rows, got {len(train_rows)}"
    assert len(val_rows) == 160, f"Expected 160 val rows, got {len(val_rows)}"

    train_fams_all = {str(r["family_id"]) for r in train_rows}
    val_fams_all = {str(r["family_id"]) for r in val_rows}
    overlap_fams = train_fams_all & val_fams_all
    assert not overlap_fams, f"Train/Val family overlap detected: {overlap_fams}"

    train_users = {r["messages"][1]["content"] for r in train_rows}
    val_users = {r["messages"][1]["content"] for r in val_rows}
    assert not (train_users & val_users), "Train/Val prompt overlap detected!"

    max_chars_train = 0
    max_chars_val = 0
    for scope, rlist in [("train", train_rows), ("val", val_rows)]:
        for r in rlist:
            msgs = r["messages"]
            assert msgs[0]["role"] == "system"
            assert msgs[-1]["role"] == "assistant"
            for m in msgs:
                assert "<think>" not in m["content"] and "</think>" not in m["content"]
            tc = _msg_total_chars(r)
            assert tc <= MAX_CHARS_ALLOWED, f"{scope} row {r['task_id']} too long: {tc} chars"
            if scope == "train":
                max_chars_train = max(max_chars_train, tc)
            else:
                max_chars_val = max(max_chars_val, tc)

    # Verify all 6 new system prompts are active
    new_sys_used = {r["messages"][0]["content"] for r in train_rows + val_rows if r.get("bucket") != "replay_py_v2"}
    expected_6 = set(SYS_PROMPTS_FUNC + SYS_PROMPTS_CLI + SYS_PROMPTS_DBG)
    assert new_sys_used == expected_6, f"Expected 6 system prompt variants, got {len(new_sys_used)}"

    # Write JSONL files
    with open(TRAIN_OUT_PATH, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(VAL_OUT_PATH, "w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Package dist/knurl_py_v3_r2_bundle.tar.gz with both JSONLs at archive root
    V3_BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(V3_BUNDLE_PATH, "w:gz") as tf:
        tf.add(TRAIN_OUT_PATH, arcname="py_v3_r2_train.jsonl")
        tf.add(VAL_OUT_PATH, arcname="py_v3_r2_val.jsonl")

    bundle_bytes = V3_BUNDLE_PATH.stat().st_size

    train_buckets = collections.Counter(r["bucket"] for r in train_rows)
    val_buckets = collections.Counter(r["bucket"] for r in val_rows)
    replay_sources = collections.Counter(r["source_file"] for r in train_rows if r["bucket"] == "replay_py_v2")
    train_new_subtopics = collections.Counter(r.get("subtopic") for r in train_rows if r["bucket"] != "replay_py_v2")
    val_subtopics = collections.Counter(r.get("subtopic") for r in val_rows)

    summary = {
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_buckets": dict(train_buckets),
        "val_buckets": dict(val_buckets),
        "replay_by_source": dict(replay_sources),
        "train_new_subtopics": dict(train_new_subtopics),
        "val_subtopics": dict(val_subtopics),
        "oracle_verified_new_tasks": passed,
        "oracle_total_new_tasks": len(all_new_tasks),
        "train_unique_families": len(train_fams_all),
        "val_unique_families": len(val_fams_all),
        "train_val_family_overlap": len(overlap_fams),
        "new_system_prompt_variants": len(new_sys_used),
        "max_chars_train": max_chars_train,
        "max_chars_val": max_chars_val,
        "max_tokens_est_train": round(max_chars_train / 3.5),
        "max_tokens_est_val": round(max_chars_val / 3.5),
        "bundle_path": str(V3_BUNDLE_PATH),
        "bundle_bytes": bundle_bytes,
    }
    SUMMARY_OUT_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== Py-v3 Round 2 Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
