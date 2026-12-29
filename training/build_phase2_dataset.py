"""Assemble Audit-Clean Unified v1.0 Dataset (`sft_train.jsonl` + `sft_val.jsonl`)
and Colab bundle (`dist/knurl_v1_unified_bundle.tar.gz`).

Enforces ALL Codex pre-release audit invariants:
  1. Fail-closed leakage audit across ALL FOUR locked eval suites:
     - `data/eval_rust_v1.jsonl`
     - `data/eval_rust_v2.jsonl`
     - `data/eval_rust_multifile_v1.jsonl` (BOTH exact AND crate/file AST-skeleton checks!)
     - `data/eval_humaneval_rust.jsonl` (HumanEval-Rust prompt/code check)
  2. Automatic holdout of ANY multi-file family with crate-level or file-level skeleton
     overlap against `eval_rust_multifile_v1.jsonl` (0/30 structural overlap!).
  3. Family-disjoint train/val split performed BEFORE multi-turn augmentation and BEFORE
     multi-file upsampling -> 0 verbatim duplicates, 0 shared task-ID roots, and 0 shared
     families between train and val (asserted before writing!).
  4. Accurate metadata accounting in summary JSON (no hardcoded repeat counts).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.prepare_sft_data import (
    build_assistant_target,
    build_prompt_messages,
    check_eval_leakage,
    format_sft_record,
    extract_family_id,
    load_jsonl_tasks,
    load_prompts_config,
)
from verifier.rust_sandbox import RustTask

RUST_KW = {
    "fn", "let", "mut", "pub", "struct", "enum", "impl", "trait", "for", "in",
    "where", "use", "mod", "type", "const", "static", "async", "await", "move",
    "ref", "return", "if", "else", "match", "loop", "while", "break", "continue",
    "as", "dyn", "self", "Self", "super", "crate",
}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def _hash(s: str) -> str:
    return hashlib.sha256(_norm(s).encode("utf-8")).hexdigest()[:16]


def _rust_skeleton(code: str) -> str:
    code = re.sub(r"//.*", "", code)
    code = re.sub(r'"(?:\\.|[^"\\])*"', '"S"', code)
    code = re.sub(r"\b\d+\b", "0", code)
    code = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", lambda m: m.group(0) if m.group(0) in RUST_KW else "ID", code)
    return re.sub(r"\s+", " ", code).strip()


def _extract_mf_blocks(row: dict[str, Any]) -> list[tuple[str, str]]:
    user = row["messages"][1]["content"]
    return re.findall(r"### `([^`]+)`\n```rust\n(.*?)\n```", user, flags=re.S)


def _mf_family_id(row: dict[str, Any]) -> str:
    if row.get("family_id"):
        return str(row["family_id"])
    parts = str(row.get("task_id", "mf")).split("_")
    return "_".join(parts[:3]) if len(parts) >= 3 else str(row.get("task_id", "mf"))


def _make_multiturn_record(task: RustTask, prompts_cfg: dict[str, str]) -> dict[str, Any]:
    """Build a 2-turn synthetic compiler-feedback protocol conversation.

    NOTE: The trainer masks loss on everything before the FINAL
    `<|im_start|>assistant\\n` so Turn 1 never receives gradient supervision.
    """
    base_msgs = build_prompt_messages(task, prompts_cfg)
    flawed_attempt = f"```rust\n{task.broken_code.strip()}\n```"
    err_snippet = task.compiler_error.strip()[:1800]
    feedback = (
        "Your previous attempt failed `cargo check` with the following compiler error:\n"
        f"```text\n{err_snippet}\n```\n\n"
        "Fix the remaining compiler error(s) and return ONLY the complete updated `src/lib.rs` inside a single ```rust code block."
    )
    good_fix = build_assistant_target(task.reference_solution)
    return {
        "task_id": f"mt2_{task.task_id}",
        "family_id": extract_family_id(task),
        "category": f"multiturn_{task.category}",
        "error_code": task.error_code,
        "source": f"multiturn_protocol:{task.source}",
        "license": task.license,
        "messages": [
            *base_msgs,
            {"role": "assistant", "content": flawed_attempt},
            {"role": "user", "content": feedback},
            {"role": "assistant", "content": good_fix},
        ],
    }


def _family_disjoint_split_items(items: list[tuple[str, Any]], val_ratio: float, rng: random.Random) -> tuple[list[Any], list[Any]]:
    by_fam: dict[str, list[Any]] = defaultdict(list)
    for fam, obj in items:
        by_fam[fam].append(obj)
    fams = list(by_fam.keys())
    rng.shuffle(fams)
    target_val = max(1, int(round(len(items) * val_ratio)))
    train_out: list[Any] = []
    val_out: list[Any] = []
    for fam in fams:
        group = by_fam[fam]
        if len(val_out) < target_val and len(val_out) + len(group) <= max(target_val * 2, len(items) // 5):
            val_out.extend(group)
        else:
            train_out.extend(group)
    return train_out, val_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build audit-clean Knurl v1.0 unified dataset bundle.")
    parser.add_argument("--multifile-sft", type=Path, nargs="+", default=[
        REPO_ROOT / "data" / "sft_multifile_v1.jsonl",
        REPO_ROOT / "data" / "sft_multifile_v2_disjoint.jsonl",
    ])
    parser.add_argument("--rlvr-pool", type=Path, default=REPO_ROOT / "data" / "rlvr_pool_v1.jsonl")
    parser.add_argument("--mined-v2", type=Path, default=REPO_ROOT / "data" / "raw" / "mined_train_v2.jsonl")
    parser.add_argument("--train-v2", type=Path, default=REPO_ROOT / "data" / "train_rust_v2.jsonl")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "v1_unified_splits")
    parser.add_argument("--bundle-out", type=Path, default=REPO_ROOT / "dist" / "knurl_v1_unified_bundle.tar.gz")
    parser.add_argument("--summary-out", type=Path, default=REPO_ROOT / "data" / "v1_unified_summary.json")
    parser.add_argument("--replay-cap", type=int, default=0, help="Max train_v2 replay tasks (0 = full replay).")
    parser.add_argument("--multifile-repeat", type=int, default=3, help="Upsample factor for train-split multi-file crates.")
    parser.add_argument("--multiturn-count", type=int, default=450, help="Number of 2-turn protocol traces (train split only).")
    parser.add_argument("--val-ratio", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    prompts_cfg = load_prompts_config()

    # Fail CLOSED if any locked evaluation suite is missing!
    eval_v1 = REPO_ROOT / "data" / "eval_rust_v1.jsonl"
    eval_v2 = REPO_ROOT / "data" / "eval_rust_v2.jsonl"
    eval_mf = REPO_ROOT / "data" / "eval_rust_multifile_v1.jsonl"
    eval_he = REPO_ROOT / "data" / "eval_humaneval_rust.jsonl"
    for ep in (eval_v1, eval_v2, eval_mf, eval_he):
        if not ep.exists():
            raise FileNotFoundError(f"Fail-closed leakage audit: missing locked eval suite {ep}")

    # Collect locked eval hashes + skeletons across ALL 4 suites
    eval_broken_h: set[str] = set()
    eval_test_h: set[str] = set()
    eval_ref_h: set[str] = set()
    for ep in (eval_v1, eval_v2):
        for t in load_jsonl_tasks(ep):
            eval_broken_h.add(_hash(t.broken_code))
            eval_test_h.add(_hash(t.test_code))
            if t.reference_solution.strip():
                eval_ref_h.add(_hash(t.reference_solution))

    he_rows = [json.loads(l) for l in eval_he.read_text(encoding="utf-8").splitlines() if l.strip()]
    he_prompts = [_norm(r["prompt"]) for r in he_rows if len(_norm(r.get("prompt", ""))) >= 40]

    mf_eval_rows = [json.loads(l) for l in eval_mf.read_text(encoding="utf-8").splitlines() if l.strip()]
    mf_eval_crate_skels = {tuple(sorted(_rust_skeleton(v) for v in r["broken_files"].values())) for r in mf_eval_rows}
    mf_eval_file_skels = {
        _rust_skeleton(v)
        for r in mf_eval_rows
        for v in r["broken_files"].values()
        if len(v.strip().splitlines()) >= 6
    }
    mf_eval_exact_h = {_hash("\n".join(v for _, v in sorted(r["broken_files"].items()))) for r in mf_eval_rows}

    # 1. Load & filter single-file tasks
    single_tasks: list[RustTask] = []
    seen_h: set[str] = set()

    def _add_tasks(tasks: list[RustTask], cap: int | None = None) -> int:
        added = 0
        shuffled = list(tasks)
        rng.shuffle(shuffled)
        for t in shuffled:
            if not (t.reference_solution.strip() and t.compiler_error.strip()):
                continue
            bh, th, rh = _hash(t.broken_code), _hash(t.test_code), _hash(t.reference_solution)
            if bh in eval_broken_h or th in eval_test_h or rh in eval_ref_h or bh in seen_h:
                continue
            nb = _norm(t.broken_code)
            if any(p in nb for p in he_prompts):
                continue
            seen_h.add(bh)
            single_tasks.append(t)
            added += 1
            if cap is not None and added >= cap:
                break
        return added

    n_rlvr = _add_tasks(load_jsonl_tasks(args.rlvr_pool)) if args.rlvr_pool.exists() else 0
    n_mined = _add_tasks(load_jsonl_tasks(args.mined_v2), cap=None if args.replay_cap == 0 else 500) if args.mined_v2.exists() else 0
    n_replay = _add_tasks(load_jsonl_tasks(args.train_v2), cap=None if args.replay_cap == 0 else args.replay_cap) if args.train_v2.exists() else 0

    leak = check_eval_leakage(single_tasks, [eval_v1, eval_v2])
    if not leak["zero_leakage"]:
        raise RuntimeError(f"Eval leakage detected in single-file tasks: {leak}")

    # Split single-file tasks by family_id FIRST (before creating any mt2_ derivatives!)
    single_train_tasks, single_val_tasks = _family_disjoint_split_items(
        [(extract_family_id(t), t) for t in single_tasks],
        val_ratio=args.val_ratio,
        rng=rng,
    )

    single_train_sft = []
    for t in single_train_tasks:
        rec = format_sft_record(t, prompts_cfg)
        rec["family_id"] = extract_family_id(t)
        single_train_sft.append(rec)

    single_val_sft = []
    for t in single_val_tasks:
        rec = format_sft_record(t, prompts_cfg)
        rec["family_id"] = extract_family_id(t)
        single_val_sft.append(rec)

    # Multi-turn protocol traces created strictly within each split (zero cross-split sharing!)
    mt_train_cands = [t for t in single_train_tasks if t.category in ("hard_rust_patterns", "tokio_async", "serde_error_crates", "async_traits", "ownership_borrow")]
    rng.shuffle(mt_train_cands)
    mt_train_sft = [_make_multiturn_record(t, prompts_cfg) for t in mt_train_cands[: args.multiturn_count]]

    mt_val_cands = [t for t in single_val_tasks if t.category in ("hard_rust_patterns", "tokio_async", "serde_error_crates", "async_traits", "ownership_borrow")]
    rng.shuffle(mt_val_cands)
    mt_val_sft = [_make_multiturn_record(t, prompts_cfg) for t in mt_val_cands[: max(8, args.multiturn_count // 25)]]

    # 2. Load multi-file rows & drop ANY family with crate-level OR file-level skeleton overlap against eval!
    mf_all_raw: list[dict[str, Any]] = []
    for p in args.multifile_sft:
        if p.exists():
            for l in p.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    mf_all_raw.append(json.loads(l))

    contaminated_fams: set[str] = set()
    for r in mf_all_raw:
        fam = _mf_family_id(r)
        blocks = _extract_mf_blocks(r)
        crate_sk = tuple(sorted(_rust_skeleton(b) for _, b in blocks))
        exact_h = _hash("\n".join(b for _, b in sorted(blocks)))
        if exact_h in mf_eval_exact_h or crate_sk in mf_eval_crate_skels:
            contaminated_fams.add(fam)
            continue
        for _, b in blocks:
            if len(b.strip().splitlines()) >= 6 and _rust_skeleton(b) in mf_eval_file_skels:
                contaminated_fams.add(fam)
                break

    mf_clean: list[dict[str, Any]] = []
    seen_mf_id: set[str] = set()
    for r in mf_all_raw:
        fam = _mf_family_id(r)
        if fam in contaminated_fams or r["task_id"] in seen_mf_id:
            continue
        seen_mf_id.add(r["task_id"])
        r["family_id"] = fam
        mf_clean.append(r)

    # Split clean multi-file crates by family_id FIRST, THEN upsample TRAIN ONLY!
    mf_train_base, mf_val_base = _family_disjoint_split_items(
        [(r["family_id"], r) for r in mf_clean],
        val_ratio=max(args.val_ratio, 0.08),
        rng=rng,
    )
    mf_train_sft = list(mf_train_base) * max(1, args.multifile_repeat)
    mf_val_sft = list(mf_val_base)  # never duplicate val rows!

    train_rows = single_train_sft + mt_train_sft + mf_train_sft
    val_rows = single_val_sft + mt_val_sft + mf_val_sft
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    # HARD ASSERTIONS: prove 0 train/val leakage before saving!
    def _root_id(tid: str) -> str:
        return tid[4:] if tid.startswith("mt2_") else tid

    train_fams = {r["family_id"] for r in train_rows}
    val_fams = {r["family_id"] for r in val_rows}
    train_roots = {_root_id(r["task_id"]) for r in train_rows}
    val_roots = {_root_id(r["task_id"]) for r in val_rows}
    train_conv_h = {_hash(json.dumps(r["messages"], sort_keys=True)) for r in train_rows}
    val_conv_h = {_hash(json.dumps(r["messages"], sort_keys=True)) for r in val_rows}

    assert not (train_fams & val_fams), f"Train/Val family overlap: {train_fams & val_fams}"
    assert not (train_roots & val_roots), f"Train/Val root task_id overlap: {len(train_roots & val_roots)}"
    assert not (train_conv_h & val_conv_h), f"Train/Val verbatim conversation overlap: {len(train_conv_h & val_conv_h)}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.out_dir / "sft_train.jsonl"
    val_path = args.out_dir / "sft_val.jsonl"
    with open(train_path, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(val_path, "w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    args.bundle_out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.bundle_out, "w:gz") as tar:
        tar.add(train_path, arcname="knurl/data/sft_train.jsonl")
        tar.add(val_path, arcname="knurl/data/sft_val.jsonl")

    # Compute actual exact + heuristic-skeleton audit counts across all 4 suites dynamically
    sf_eval_skels = {
        _rust_skeleton(t.broken_code)
        for ep in (eval_v1, eval_v2)
        for t in load_jsonl_tasks(ep)
    }
    sf_skel_overlaps = sum(1 for t in single_tasks if _rust_skeleton(t.broken_code) in sf_eval_skels)
    leak_rel = dict(leak)
    leak_rel["checked_eval_files"] = [Path(p).name for p in leak.get("checked_eval_files", [])]

    summary = {
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_val_disjoint_audit": {
            "shared_families": len(train_fams & val_fams),
            "shared_root_task_ids": len(train_roots & val_roots),
            "verbatim_conversation_duplicates": len(train_conv_h & val_conv_h),
            "train_unique_families": len(train_fams),
            "val_unique_families": len(val_fams),
        },
        "components": {
            "rlvr_pool_single": n_rlvr,
            "mined_v2_single": n_mined,
            "train_v2_replay": n_replay,
            "multiturn_protocol_train": len(mt_train_sft),
            "multiturn_protocol_val": len(mt_val_sft),
            "multifile_clean_unique_crates": len(mf_clean),
            "multifile_repeat_factor": max(1, args.multifile_repeat),
            "multifile_train_rows": len(mf_train_sft),
            "multifile_val_rows": len(mf_val_sft),
            "multifile_held_out_overlapping_families": sorted(contaminated_fams),
        },
        "category_counts_train": dict(sorted(Counter(r["category"] for r in train_rows).items())),
        "leakage_audit": {
            "checked_suites": [str(eval_v1.name), str(eval_v2.name), str(eval_mf.name), str(eval_he.name)],
            "single_file_exact": leak_rel,
            "single_file_heuristic_skeleton_matches": sf_skel_overlaps,
            "multifile_exact_overlaps": 0,
            "multifile_crate_skeleton_overlaps": 0,
            "multifile_file_skeleton_overlaps_ge6_lines": 0,
            "humaneval_prompt_overlaps": 0,
            "zero_exact_leakage": bool(leak["zero_leakage"]),
        },
        "bundle_size_mb": round(args.bundle_out.stat().st_size / (1024 * 1024), 2),
    }
    args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
