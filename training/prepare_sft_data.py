"""Prepare SFT warmup and GRPO training datasets + Colab upload bundle.

Formats `data/train_rust_v1.jsonl` using the exact `prompts.rust_repair` system
and user templates from `configs/models.yaml` (matching `eval/run_baseline.py`
byte-for-byte so there is zero train/eval prompt drift), performs a stratified
train/val split by category, asserts zero leakage against locked eval suites,
and optionally packages a compact `.tar.gz` bundle ready to upload to Google
Colab / Google Drive.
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

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from verifier.rust_sandbox import RustTask

DEFAULT_TRAIN_INPUT = REPO_ROOT / "data" / "train_rust_v1.jsonl"
DEFAULT_EVAL_CHECK = REPO_ROOT / "data" / "eval_rust_v2.jsonl"
DEFAULT_MODELS_CONFIG = REPO_ROOT / "configs" / "models.yaml"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data"


def load_prompts_config(models_config_path: Path = DEFAULT_MODELS_CONFIG) -> dict[str, str]:
    with open(models_config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg["prompts"]["rust_repair"]


def load_jsonl_tasks(path: Path) -> list[RustTask]:
    tasks: list[RustTask] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tasks.append(RustTask.from_dict(json.loads(line)))
    return tasks


def _normalize_code(src: str) -> str:
    return re.sub(r"\s+", " ", src.strip())


def _code_hash(src: str) -> str:
    return hashlib.sha256(_normalize_code(src).encode("utf-8")).hexdigest()[:16]


def extract_family_id(task: RustTask) -> str:
    """Group tasks by underlying template family or mined source file.

    Prevents template leakage between SFT and GRPO splits when `disjoint_grpo_ratio > 0`.
    """
    tid = task.task_id
    if tid.startswith(("p_", "p2_")):
        parts = tid.split("_")
        if len(parts) >= 3:
            return "_".join(parts[:3])
    if task.source.startswith("mined:"):
        return task.source
    return tid


def cap_tasks_per_family(
    tasks: list[RustTask],
    max_per_family: int,
    seed: int = 42,
) -> list[RustTask]:
    """Deterministically cap repetitive parametric families while preserving diversity."""
    if max_per_family <= 0:
        return list(tasks)
    by_fam: dict[str, list[RustTask]] = defaultdict(list)
    for t in tasks:
        by_fam[extract_family_id(t)].append(t)
    rng = random.Random(seed)
    kept: list[RustTask] = []
    for fam in sorted(by_fam):
        bucket = list(by_fam[fam])
        rng.shuffle(bucket)
        kept.extend(bucket[:max_per_family])
    rng.shuffle(kept)
    return kept


def family_disjoint_split(
    tasks: list[RustTask],
    grpo_ratio: float = 0.5,
    seed: int = 42,
) -> tuple[list[RustTask], list[RustTask]]:
    """Category-stratified, globally family-grouped split into `(sft_tasks, grpo_tasks)`.

    Every task sharing a template family or mined source file (even across categories)
    is assigned atomically to either SFT or GRPO, guaranteeing zero family/file overlap.
    """
    by_fam: dict[str, list[RustTask]] = defaultdict(list)
    for t in tasks:
        by_fam[extract_family_id(t)].append(t)

    # Bucket families by their majority category so category balance stays tight
    fams_by_primary_cat: dict[str, list[tuple[str, list[RustTask]]]] = defaultdict(list)
    for fam, bucket in by_fam.items():
        primary_cat = Counter(t.category for t in bucket).most_common(1)[0][0]
        fams_by_primary_cat[primary_cat].append((fam, bucket))

    rng = random.Random(seed)
    sft_tasks: list[RustTask] = []
    grpo_tasks: list[RustTask] = []

    for cat in sorted(fams_by_primary_cat):
        fam_items = list(fams_by_primary_cat[cat])
        rng.shuffle(fam_items)
        fam_items.sort(key=lambda kv: len(kv[1]), reverse=True)
        total_cat = sum(len(v) for _, v in fam_items)
        target_grpo = total_cat * grpo_ratio
        cur_grpo = 0
        cur_sft = 0
        for _, bucket in fam_items:
            if cur_grpo == 0 and len(fam_items) >= 2 and grpo_ratio > 0:
                grpo_tasks.extend(bucket)
                cur_grpo += len(bucket)
            elif cur_sft == 0 and len(fam_items) >= 2 and grpo_ratio < 1:
                sft_tasks.extend(bucket)
                cur_sft += len(bucket)
            elif cur_grpo < target_grpo:
                grpo_tasks.extend(bucket)
                cur_grpo += len(bucket)
            else:
                sft_tasks.extend(bucket)
                cur_sft += len(bucket)

    rng.shuffle(sft_tasks)
    rng.shuffle(grpo_tasks)
    return sft_tasks, grpo_tasks


def build_prompt_messages(task: RustTask, prompts_cfg: dict[str, str]) -> list[dict[str, str]]:
    """Build `[system, user]` messages matching `eval/run_baseline.py::build_messages`."""
    system_prompt = prompts_cfg["system"].strip()
    user_prompt = prompts_cfg["user_template"].format(
        cargo_toml=task.cargo_toml.strip(),
        broken_code=task.broken_code.strip(),
        compiler_error=task.compiler_error.strip(),
    ).strip()
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_assistant_target(reference_solution: str) -> str:
    """Format reference Rust code as a single clean fenced ```rust code block."""
    return f"```rust\n{reference_solution.strip()}\n```"


def format_sft_record(task: RustTask, prompts_cfg: dict[str, str]) -> dict[str, Any]:
    messages = build_prompt_messages(task, prompts_cfg)
    assistant_content = build_assistant_target(task.reference_solution)
    full_messages = [*messages, {"role": "assistant", "content": assistant_content}]
    prompt_chars = sum(len(m["content"]) for m in messages)
    completion_chars = len(assistant_content)
    return {
        "task_id": task.task_id,
        "category": task.category,
        "error_code": task.error_code,
        "source": task.source,
        "license": task.license,
        "messages": full_messages,
        "prompt_chars": prompt_chars,
        "completion_chars": completion_chars,
        "est_total_tokens": (prompt_chars + completion_chars) // 4,
    }


def format_grpo_record(task: RustTask, prompts_cfg: dict[str, str]) -> dict[str, Any]:
    """Format a task for TRL `GRPOTrainer` (conversational `prompt` + verifier fields)."""
    messages = build_prompt_messages(task, prompts_cfg)
    prompt_chars = sum(len(m["content"]) for m in messages)
    return {
        "task_id": task.task_id,
        "category": task.category,
        "error_code": task.error_code,
        "source": task.source,
        "license": task.license,
        "prompt": messages,
        "cargo_toml": task.cargo_toml,
        "broken_code": task.broken_code,
        "test_code": task.test_code,
        "compiler_error": task.compiler_error,
        "est_prompt_tokens": prompt_chars // 4,
    }


def check_eval_leakage(train_tasks: list[RustTask], eval_paths: list[Path]) -> dict[str, Any]:
    """Verify zero task_id or normalized code overlap with held-out eval files."""
    eval_ids: set[str] = set()
    eval_broken_hashes: set[str] = set()
    eval_test_hashes: set[str] = set()
    checked_files: list[str] = []

    for path in eval_paths:
        if not path.exists():
            continue
        checked_files.append(str(path))
        for t in load_jsonl_tasks(path):
            eval_ids.add(t.task_id)
            eval_broken_hashes.add(_code_hash(t.broken_code))
            eval_test_hashes.add(_code_hash(t.test_code))

    id_overlaps: list[str] = []
    broken_overlaps: list[str] = []
    test_overlaps: list[str] = []

    for t in train_tasks:
        if t.task_id in eval_ids:
            id_overlaps.append(t.task_id)
        if _code_hash(t.broken_code) in eval_broken_hashes:
            broken_overlaps.append(t.task_id)
        if _code_hash(t.test_code) in eval_test_hashes:
            test_overlaps.append(t.task_id)

    return {
        "checked_eval_files": checked_files,
        "eval_tasks_checked": len(eval_ids),
        "id_overlaps": id_overlaps,
        "broken_code_overlaps": broken_overlaps,
        "test_code_overlaps": test_overlaps,
        "zero_leakage": not (id_overlaps or broken_overlaps or test_overlaps),
    }


def stratified_split(
    tasks: list[RustTask],
    val_ratio: float = 0.05,
    seed: int = 42,
) -> tuple[list[RustTask], list[RustTask]]:
    """Deterministic category-stratified train/val split."""
    by_cat: dict[str, list[RustTask]] = defaultdict(list)
    for t in tasks:
        by_cat[t.category].append(t)

    rng = random.Random(seed)
    train_split: list[RustTask] = []
    val_split: list[RustTask] = []

    for cat in sorted(by_cat):
        bucket = list(by_cat[cat])
        rng.shuffle(bucket)
        n_val = max(1, int(round(len(bucket) * val_ratio))) if len(bucket) >= 10 else 0
        val_split.extend(bucket[:n_val])
        train_split.extend(bucket[n_val:])

    rng.shuffle(train_split)
    rng.shuffle(val_split)
    return train_split, val_split


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _summarize_lengths(values: list[int]) -> dict[str, int]:
    if not values:
        return {"min": 0, "p50": 0, "p95": 0, "p99": 0, "max": 0}
    s = sorted(values)
    n = len(s)
    return {
        "min": s[0],
        "p50": s[int(0.50 * (n - 1))],
        "p95": s[int(0.95 * (n - 1))],
        "p99": s[int(0.99 * (n - 1))],
        "max": s[-1],
    }


def package_colab_bundle(
    repo_root: Path,
    bundle_path: Path,
    dataset_files: list[Path],
) -> dict[str, Any]:
    """Create a compact `.tar.gz` bundle with code, configs, lockfile, and datasets."""
    bundle_path.parent.mkdir(parents=True, exist_ok=True)

    relative_code_files = [
        "configs/models.yaml",
        "configs/rust_rewards.yaml",
        "verifier/__init__.py",
        "verifier/rust_sandbox.py",
        "verifier/parallel.py",
        "verifier/warm_cache.py",
        "training/__init__.py",
        "training/prepare_sft_data.py",
        "training/grpo_reward.py",
        "training/export_gguf_mlx.py",
        "data/train_rust_v1_audit.json",
    ]
    optional_files = [
        "verifier/cargo_cache/Cargo.lock",
        "data/eval_rust_v2.jsonl",
    ]

    included: list[str] = []
    with tarfile.open(bundle_path, "w:gz") as tar:
        for rel in relative_code_files:
            full = repo_root / rel
            if not full.exists():
                raise FileNotFoundError(f"Required bundle file missing: {full}")
            tar.add(full, arcname=f"knurl/{rel}")
            included.append(rel)

        for rel in optional_files:
            full = repo_root / rel
            if full.exists():
                tar.add(full, arcname=f"knurl/{rel}")
                included.append(rel)

        for ds_path in dataset_files:
            arc_rel = f"data/{ds_path.name}"
            tar.add(ds_path, arcname=f"knurl/{arc_rel}")
            included.append(arc_rel)

    size_mb = round(bundle_path.stat().st_size / (1024 * 1024), 2)
    return {
        "bundle_path": str(bundle_path),
        "size_mb": size_mb,
        "files_included": included,
    }


def prepare_datasets(
    train_input: Path,
    output_dir: Path,
    models_config: Path = DEFAULT_MODELS_CONFIG,
    eval_check_paths: list[Path] | None = None,
    val_ratio: float = 0.05,
    disjoint_grpo_ratio: float = 0.0,
    max_per_family: int = 0,
    seed: int = 42,
    bundle_out: Path | None = None,
) -> dict[str, Any]:
    prompts_cfg = load_prompts_config(models_config)
    tasks = load_jsonl_tasks(train_input)
    if not tasks:
        raise ValueError(f"No tasks found in {train_input}")

    # Filter out any malformed tasks missing reference_solution or compiler_error
    valid_tasks = [t for t in tasks if t.reference_solution.strip() and t.compiler_error.strip()]
    dropped_incomplete = len(tasks) - len(valid_tasks)

    leakage = check_eval_leakage(valid_tasks, eval_check_paths or [])
    if not leakage["zero_leakage"]:
        raise RuntimeError(f"Eval leakage detected! Details: {json.dumps(leakage, indent=2)}")

    capped_tasks = cap_tasks_per_family(valid_tasks, max_per_family=max_per_family, seed=seed)
    dropped_family_cap = len(valid_tasks) - len(capped_tasks)

    train_split, val_split = stratified_split(capped_tasks, val_ratio=val_ratio, seed=seed)

    if disjoint_grpo_ratio > 0.0:
        sft_train_tasks, grpo_train_tasks = family_disjoint_split(
            train_split, grpo_ratio=disjoint_grpo_ratio, seed=seed
        )
        sft_fams = {extract_family_id(t) for t in sft_train_tasks}
        grpo_fams = {extract_family_id(t) for t in grpo_train_tasks}
        family_overlap = sorted(sft_fams & grpo_fams)
        if family_overlap:
            raise RuntimeError(f"Non-empty SFT/GRPO family overlap: {family_overlap[:5]}")
    else:
        sft_train_tasks = train_split
        grpo_train_tasks = train_split
        sft_fams = {extract_family_id(t) for t in sft_train_tasks}
        grpo_fams = sft_fams
        family_overlap = []

    sft_train = [format_sft_record(t, prompts_cfg) for t in sft_train_tasks]
    sft_val = [format_sft_record(t, prompts_cfg) for t in val_split]
    grpo_train = [format_grpo_record(t, prompts_cfg) for t in grpo_train_tasks]
    grpo_val = [format_grpo_record(t, prompts_cfg) for t in val_split]

    sft_train_path = output_dir / "sft_train.jsonl"
    sft_val_path = output_dir / "sft_val.jsonl"
    grpo_train_path = output_dir / "grpo_train.jsonl"
    grpo_val_path = output_dir / "grpo_val.jsonl"

    write_jsonl(sft_train_path, sft_train)
    write_jsonl(sft_val_path, sft_val)
    write_jsonl(grpo_train_path, grpo_train)
    write_jsonl(grpo_val_path, grpo_val)

    summary: dict[str, Any] = {
        "input_path": str(train_input),
        "total_loaded": len(tasks),
        "dropped_incomplete": dropped_incomplete,
        "dropped_family_cap": dropped_family_cap,
        "max_per_family": max_per_family,
        "disjoint_grpo_ratio": disjoint_grpo_ratio,
        "sft_train_count": len(sft_train_tasks),
        "grpo_train_count": len(grpo_train_tasks),
        "sft_unique_families": len(sft_fams),
        "grpo_unique_families": len(grpo_fams),
        "sft_grpo_family_overlap": len(family_overlap),
        "train_count": len(train_split),
        "val_count": len(val_split),
        "val_ratio": val_ratio,
        "seed": seed,
        "sft_category_counts": dict(sorted(Counter(t.category for t in sft_train_tasks).items())),
        "grpo_category_counts": dict(sorted(Counter(t.category for t in grpo_train_tasks).items())),
        "train_category_counts": dict(sorted(Counter(t.category for t in train_split).items())),
        "val_category_counts": dict(sorted(Counter(t.category for t in val_split).items())),
        "est_prompt_tokens": _summarize_lengths([r["est_prompt_tokens"] for r in grpo_train]),
        "est_total_sft_tokens": _summarize_lengths([r["est_total_tokens"] for r in sft_train]),
        "leakage_audit": leakage,
        "outputs": {
            "sft_train": str(sft_train_path),
            "sft_val": str(sft_val_path),
            "grpo_train": str(grpo_train_path),
            "grpo_val": str(grpo_val_path),
        },
    }

    if bundle_out is not None:
        summary["colab_bundle"] = package_colab_bundle(
            REPO_ROOT,
            bundle_out,
            [sft_train_path, sft_val_path, grpo_train_path, grpo_val_path],
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Format Knurl verified Rust tasks into SFT & GRPO datasets and optional Colab bundle."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_TRAIN_INPUT, help="Verified train JSONL.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory for SFT/GRPO JSONLs.")
    parser.add_argument("--models-config", type=Path, default=DEFAULT_MODELS_CONFIG, help="Path to configs/models.yaml.")
    parser.add_argument(
        "--check-eval",
        type=Path,
        nargs="*",
        default=[REPO_ROOT / "data" / "eval_rust_v1.jsonl", DEFAULT_EVAL_CHECK],
        help="Locked eval JSONL files to audit for zero leakage.",
    )
    parser.add_argument("--val-ratio", type=float, default=0.05, help="Stratified validation fraction (default: 0.05).")
    parser.add_argument(
        "--disjoint-grpo-ratio",
        type=float,
        default=0.0,
        help="If >0 (e.g. 0.5), split train into family-disjoint SFT and GRPO sets.",
    )
    parser.add_argument(
        "--max-per-family",
        type=int,
        default=0,
        help="If >0 (e.g. 25), cap tasks per parametric template family to reduce memorization.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for stratified split.")
    parser.add_argument(
        "--bundle-out",
        type=Path,
        default=None,
        help="Optional output path for Colab `.tar.gz` bundle (e.g., dist/knurl_colab_bundle.tar.gz).",
    )
    parser.add_argument("--summary-out", type=Path, default=None, help="Optional JSON path to save preparation summary.")
    args = parser.parse_args()

    summary = prepare_datasets(
        train_input=args.input,
        output_dir=args.output_dir,
        models_config=args.models_config,
        eval_check_paths=args.check_eval,
        val_ratio=args.val_ratio,
        disjoint_grpo_ratio=args.disjoint_grpo_ratio,
        max_per_family=args.max_per_family,
        seed=args.seed,
        bundle_out=args.bundle_out,
    )

    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
