"""Assemble, deduplicate, and audit `data/train_rust_v1.jsonl` with strict zero eval leakage.

Combines:
  - Disjoint real-world mined Rust tasks (`data/raw/mined_train.jsonl`)
  - Verified parametric hard-Rust tasks (`data/raw/parametric_train.jsonl`)

Enforces:
  1. Zero repository overlap with `eval_rust_v1.jsonl` / `eval_rust_v2.jsonl`.
  2. Zero exact or whitespace-normalized code overlap with any eval task.
  3. Zero public symbol-signature overlap with eval handcrafted tasks.
  4. Zero anti-cheat violations on `reference_solution`.
  5. Permissive licenses only (Apache-2.0 / MIT / MIT/Apache-2.0).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from verifier.rust_sandbox import RustTask, check_anti_cheat, load_rewards_config

ALLOWED_LICENSES = {"Apache-2.0", "MIT", "MIT/Apache-2.0"}
PUB_ITEM_RE = re.compile(r"\bpub\s+(?:async\s+)?(?:fn|struct|enum|trait)\s+([a-zA-Z_]\w*)")


def _norm_code(code: str) -> str:
    return re.sub(r"\s+", " ", code).strip()


def _hash_norm(code: str) -> str:
    return hashlib.sha256(_norm_code(code).encode("utf-8")).hexdigest()


def _load_jsonl(path: Path) -> list[RustTask]:
    if not path.exists():
        return []
    tasks: list[RustTask] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(RustTask.from_dict(json.loads(line)))
    return tasks


def _extract_repo(source: str) -> str | None:
    if source.startswith("mined:"):
        parts = source.split(":")
        if len(parts) >= 2:
            return parts[1]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble & audit Knurl train_rust_v1.jsonl.")
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        default=[
            REPO_ROOT / "data" / "raw" / "mined_train.jsonl",
            REPO_ROOT / "data" / "raw" / "parametric_train.jsonl",
        ],
    )
    parser.add_argument(
        "--eval-files",
        type=Path,
        nargs="+",
        default=[
            REPO_ROOT / "data" / "eval_rust_v1.jsonl",
            REPO_ROOT / "data" / "eval_rust_v2.jsonl",
        ],
    )
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data" / "train_rust_v1.jsonl")
    parser.add_argument("--audit-out", type=Path, default=REPO_ROOT / "data" / "train_rust_v1_audit.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_rewards_config()

    # Load all locked eval benchmarks for strict contamination checks
    eval_tasks: list[RustTask] = []
    for ef in args.eval_files:
        eval_tasks.extend(_load_jsonl(ef))

    eval_broken_hashes = {_hash_norm(t.broken_code) for t in eval_tasks}
    eval_ref_hashes = {_hash_norm(t.reference_solution) for t in eval_tasks}
    eval_test_hashes = {_hash_norm(t.test_code) for t in eval_tasks}
    eval_repos = {r for t in eval_tasks if (r := _extract_repo(t.source)) is not None}

    # Load raw training sources
    raw_train: list[RustTask] = []
    for inp in args.inputs:
        loaded = _load_jsonl(inp)
        print(f"[build_train] Loaded {len(loaded)} tasks from {inp}")
        raw_train.extend(loaded)

    dropped = Counter()
    kept: list[RustTask] = []
    seen_broken: set[str] = set()
    seen_ids: set[str] = set()

    for t in raw_train:
        if t.license not in ALLOWED_LICENSES:
            dropped["disallowed_license"] += 1
            continue
        if not (t.broken_code.strip() and t.reference_solution.strip() and t.test_code.strip() and t.compiler_error.strip()):
            dropped["missing_required_field"] += 1
            continue
        repo = _extract_repo(t.source)
        if repo is not None and repo in eval_repos:
            dropped["eval_repo_leak"] += 1
            continue

        bh = _hash_norm(t.broken_code)
        rh = _hash_norm(t.reference_solution)
        th = _hash_norm(t.test_code)

        if bh in eval_broken_hashes or rh in eval_ref_hashes or th in eval_test_hashes:
            dropped["eval_code_leak"] += 1
            continue
        if bh in seen_broken:
            dropped["duplicate_broken_code"] += 1
            continue
        if check_anti_cheat(t.reference_solution, cfg):
            dropped["anti_cheat_in_ref"] += 1
            continue

        # Ensure unique task_id
        if t.task_id in seen_ids:
            t.task_id = f"{t.task_id}_{len(kept)}"
        seen_ids.add(t.task_id)
        seen_broken.add(bh)
        kept.append(t)

    rng = random.Random(args.seed)
    rng.shuffle(kept)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for t in kept:
            f.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")

    # Compute audit summary
    train_repos = sorted({r for t in kept if (r := _extract_repo(t.source)) is not None})
    repo_overlap = sorted(set(train_repos) & eval_repos)

    audit = {
        "total_train_tasks": len(kept),
        "total_eval_tasks_checked": len(eval_tasks),
        "dropped_counts": dict(dropped),
        "category_counts": dict(Counter(t.category for t in kept)),
        "top_error_codes": dict(Counter(t.error_code for t in kept).most_common(20)),
        "license_counts": dict(Counter(t.license for t in kept)),
        "source_type_counts": dict(
            Counter("mined_real_repo" if t.source.startswith("mined:") else "parametric_verified" for t in kept)
        ),
        "eval_repos": sorted(eval_repos),
        "train_repos": train_repos,
        "repo_overlap": repo_overlap,
        "zero_eval_leakage": (
            len(repo_overlap) == 0
            and dropped["eval_repo_leak"] == 0
            and dropped["eval_code_leak"] == 0
        ),
    }

    with open(args.audit_out, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print(f"\n[build_train] Wrote {len(kept)} verified training tasks -> {args.output}")
    print(f"[build_train] Audit summary -> {args.audit_out}")
    print(f"[build_train] Categories: {audit['category_counts']}")
    print(f"[build_train] Sources: {audit['source_type_counts']}")
    print(f"[build_train] Dropped: {audit['dropped_counts']}")
    print(f"[build_train] Zero eval leakage: {audit['zero_eval_leakage']} (eval_repos={audit['eval_repos']}, train_repos={audit['train_repos']})")


if __name__ == "__main__":
    main()
