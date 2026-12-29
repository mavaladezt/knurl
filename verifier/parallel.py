"""Parallel Rust sandbox verification using isolated worker CARGO_TARGET_DIR slots.

Cargo serializes concurrent invocations that share a single CARGO_TARGET_DIR via
`.cargo-lock`. Creating `N` worker target slots cloned from the warm base cache
enables true multi-core verification (~6-8x faster on Ubuntu's 16-thread CPU)
while keeping every crate build strictly offline and sub-second.
"""

from __future__ import annotations

import os
import queue
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from verifier.rust_sandbox import (
    DEFAULT_TARGET_DIR,
    RustTask,
    VerificationResult,
    capture_compiler_error,
    load_rewards_config,
    verify_candidate,
)


def prepare_worker_target_dirs(
    base_target_dir: Path = DEFAULT_TARGET_DIR,
    num_workers: int = 6,
    refresh: bool = False,
) -> list[Path]:
    """Create (or reuse) `num_workers` isolated target directories cloned from `base_target_dir`."""
    base_target_dir = base_target_dir.resolve()
    workers_root = base_target_dir.parent / "workers"
    workers_root.mkdir(parents=True, exist_ok=True)

    slot_dirs: list[Path] = []
    for idx in range(num_workers):
        slot = workers_root / f"w{idx}"
        if refresh and slot.exists():
            shutil.rmtree(slot)
        if not slot.exists():
            # Fast copy on Linux/macOS preserving mtimes so Cargo fingerprints stay warm
            if base_target_dir.exists():
                subprocess.run(["cp", "-a", str(base_target_dir), str(slot)], check=True)
            else:
                slot.mkdir(parents=True, exist_ok=True)
        slot_dirs.append(slot)
    return slot_dirs


def verify_task_pair(
    task: RustTask,
    target_dir: Path,
    rewards_config: dict[str, Any],
    require_error_code: bool = True,
    run_clippy: bool = True,
) -> tuple[bool, RustTask, str]:
    """Verify both `broken_code` (must fail) and `reference_solution` (must pass)."""
    compiled_ok, stderr = capture_compiler_error(
        task.cargo_toml,
        task.broken_code,
        target_dir=target_dir,
        offline=True,
    )
    if compiled_ok:
        return False, task, f"{task.task_id}: broken_code unexpectedly compiled"

    if require_error_code and task.error_code.startswith("E") and task.error_code not in stderr:
        return (
            False,
            task,
            f"{task.task_id}: expected {task.error_code} in rustc output, got: {stderr[:350]}",
        )

    task.compiler_error = stderr
    res = verify_candidate(
        task,
        task.reference_solution,
        rewards_config=rewards_config,
        target_dir=target_dir,
        run_clippy=run_clippy,
        is_raw_code=True,
    )
    ok = res.compile_pass and res.tests_pass and (res.clippy_clean if run_clippy else True) and not res.anti_cheat_triggered
    if not ok:
        reason = (
            f"{task.task_id}: reference_solution failed "
            f"(compile={res.compile_pass}, tests={res.tests_pass}, "
            f"clippy={res.clippy_clean}, anti_cheat={res.anti_cheat_violations})\n"
            f"check={res.check_stderr[:300]}\ntest={res.test_output[:300]}\nclippy={res.clippy_stderr[:300]}"
        )
        return False, task, reason

    return True, task, f"{res.verify_seconds:.2f}s"


def verify_tasks_parallel(
    tasks: list[RustTask],
    *,
    base_target_dir: Path = DEFAULT_TARGET_DIR,
    num_workers: int | None = None,
    require_error_code: bool = True,
    run_clippy: bool = True,
    progress_cb: Callable[[int, int, bool, RustTask, str], None] | None = None,
) -> tuple[list[RustTask], list[str]]:
    """Verify a list of RustTask objects in parallel across isolated target dirs."""
    if num_workers is None:
        num_workers = min(8, max(2, (os.cpu_count() or 4) // 2))

    cfg = load_rewards_config()
    slot_dirs = prepare_worker_target_dirs(base_target_dir, num_workers=num_workers)
    slot_queue: queue.Queue[Path] = queue.Queue()
    for d in slot_dirs:
        slot_queue.put(d)

    def _run_one(task: RustTask) -> tuple[bool, RustTask, str]:
        slot = slot_queue.get()
        try:
            return verify_task_pair(
                task,
                target_dir=slot,
                rewards_config=cfg,
                require_error_code=require_error_code,
                run_clippy=run_clippy,
            )
        finally:
            slot_queue.put(slot)

    results_by_id: dict[str, tuple[bool, RustTask, str]] = {}
    done = 0
    total = len(tasks)
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        future_map = {pool.submit(_run_one, t): t.task_id for t in tasks}
        for fut in as_completed(future_map):
            ok, task_out, msg = fut.result()
            results_by_id[task_out.task_id] = (ok, task_out, msg)
            done += 1
            if progress_cb is not None:
                progress_cb(done, total, ok, task_out, msg)

    verified: list[RustTask] = []
    failures: list[str] = []
    for t in tasks:
        ok, task_out, msg = results_by_id[t.task_id]
        if ok:
            verified.append(task_out)
        else:
            failures.append(msg)

    return verified, failures
