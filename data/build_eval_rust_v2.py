"""Build and compiler-verify the locked 165-task `data/eval_rust_v2.jsonl` benchmark.

Combines:
  1. 50 core `std` tasks (from `generate_eval_rust_v1.py`, with `rust_type_008` fixed)
  2. 30 hard `tokio_async` tasks (`eval_v2_tokio.py`)
  3. 25 hard `serde_error_crates` tasks (`eval_v2_crates.py`)
  4. 35 hard `hard_rust_patterns` tasks (`eval_v2_hard.py`)
  5. Optional held-out mined real-crate tasks (`data/raw/mined_eval.jsonl`, strictly
     disjoint repositories from `train_rust_v1.jsonl`)

Every task is verified via `verifier/parallel.py` against `rustc 1.99`,
`cargo test --test eval_tests`, `cargo clippy --lib -- -D warnings`, and anti-cheat.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.eval_v2_crates import build_crates_tasks
from data.eval_v2_hard import build_hard_tasks
from data.eval_v2_tokio import build_tokio_tasks
from data.generate_eval_rust_v1 import build_raw_tasks as build_v1_tasks
from verifier.parallel import verify_tasks_parallel
from verifier.rust_sandbox import DEFAULT_TARGET_DIR, RustTask


def load_mined_eval(mined_path: Path | None, limit: int = 25) -> list[RustTask]:
    if mined_path is None or not mined_path.exists():
        return []
    tasks: list[RustTask] = []
    with open(mined_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            t = RustTask.from_dict(json.loads(line))
            t.category = "real_crate_mined"
            tasks.append(t)
            if len(tasks) >= limit:
                break
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify Knurl eval_rust_v2.jsonl.")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data" / "eval_rust_v2.jsonl",
    )
    parser.add_argument(
        "--mined-eval",
        type=Path,
        default=REPO_ROOT / "data" / "raw" / "mined_eval.jsonl",
    )
    parser.add_argument("--max-mined", type=int, default=25)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET_DIR)
    parser.add_argument(
        "--only",
        choices=["all", "v1", "tokio", "crates", "hard"],
        default="all",
        help="Optionally verify a single subset while iterating.",
    )
    args = parser.parse_args()

    handcrafted: list[RustTask] = []
    if args.only in ("all", "v1"):
        handcrafted.extend(build_v1_tasks())
    if args.only in ("all", "tokio"):
        handcrafted.extend(build_tokio_tasks())
    if args.only in ("all", "crates"):
        handcrafted.extend(build_crates_tasks())
    if args.only in ("all", "hard"):
        handcrafted.extend(build_hard_tasks())

    # Check duplicate task_ids
    seen_ids: set[str] = set()
    for t in handcrafted:
        if t.task_id in seen_ids:
            raise SystemExit(f"Duplicate task_id: {t.task_id}")
        seen_ids.add(t.task_id)

    t0 = time.perf_counter()
    print(f"[eval_v2] Verifying {len(handcrafted)} handcrafted tasks across {args.workers} workers ...")

    def _progress(done: int, total: int, ok: bool, task: RustTask, msg: str) -> None:
        status = "OK" if ok else "FAIL"
        if not ok or done % 20 == 0 or done == total:
            print(f"  [{done:03d}/{total:03d}] {status} {task.task_id} ({task.category}/{task.error_code}) {msg[:100]}")

    verified, failures = verify_tasks_parallel(
        handcrafted,
        base_target_dir=args.target_dir,
        num_workers=args.workers,
        require_error_code=True,
        run_clippy=True,
        progress_cb=_progress,
    )

    if failures:
        print(f"\n[eval_v2] {len(failures)} VERIFICATION FAILURES:", file=sys.stderr)
        for fail in failures:
            print(f" - {fail}\n", file=sys.stderr)
        raise SystemExit(1)

    if args.only != "all":
        print(f"[eval_v2] Subset `{args.only}` passed: {len(verified)}/{len(handcrafted)} in {time.perf_counter()-t0:.1f}s.")
        return

    # Append pre-verified held-out mined tasks (already verified with rustc+test+clippy)
    mined = load_mined_eval(args.mined_eval, limit=args.max_mined)
    if mined:
        print(f"[eval_v2] Re-verifying {len(mined)} held-out mined tasks ...")
        mined_ok, mined_fail = verify_tasks_parallel(
            mined,
            base_target_dir=args.target_dir,
            num_workers=args.workers,
            require_error_code=False,
            run_clippy=True,
        )
        if mined_fail:
            print(f"[eval_v2] WARN: {len(mined_fail)} mined tasks skipped on re-verify", file=sys.stderr)
        verified.extend(mined_ok)

    # Deduplicate by broken_code hash
    unique_tasks: list[RustTask] = []
    seen_hashes: set[str] = set()
    for t in verified:
        h = hashlib.sha256(t.broken_code.encode("utf-8")).hexdigest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            unique_tasks.append(t)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for t in unique_tasks:
            f.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")

    cats = Counter(t.category for t in unique_tasks)
    dt = time.perf_counter() - t0
    print(f"\n[eval_v2] Wrote {len(unique_tasks)} locked verified tasks to {args.output} in {dt:.1f}s.")
    print(f"[eval_v2] Category breakdown: {dict(cats)}")


if __name__ == "__main__":
    main()
