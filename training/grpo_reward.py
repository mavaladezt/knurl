"""Parallel Rust compiler/test/clippy reward scorer for TRL GRPOTrainer.

Designed for Colab A100/H100 VMs (typically 8-12+ vCPUs): uses isolated
`CARGO_TARGET_DIR` worker slots cloned from a pre-warmed offline cache so a
batch of 32-64 Rust GRPO rollouts scores in ~2-5 seconds with deterministic
rewards matching `configs/rust_rewards.yaml`.
"""

from __future__ import annotations

import json
import os
import queue
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from verifier.parallel import prepare_worker_target_dirs
from verifier.rust_sandbox import (
    DEFAULT_REWARDS_CONFIG,
    DEFAULT_TARGET_DIR,
    RustTask,
    VerificationResult,
    load_rewards_config,
    verify_candidate,
)

# Relative sampling weights for `hard_weighted` GRPO curriculum based on
# Qwen2.5-Coder-7B baseline pass@1 on eval_rust_v2.jsonl:
#   hard_rust_patterns (20%), tokio_async (30%), serde_error_crates (36%),
#   async_traits (42%), ownership_borrow (60%), lifetimes (92%), type_ergonomics (100%).
DEFAULT_HARD_WEIGHTS: dict[str, float] = {
    "hard_rust_patterns": 2.5,
    "tokio_async": 2.2,
    "serde_error_crates": 2.0,
    "async_traits": 1.8,
    "ownership_borrow": 1.2,
    "lifetimes": 0.7,
    "type_ergonomics": 0.5,
}


def build_curriculum_rows(
    rows: list[dict[str, Any]],
    mode: str = "hard_weighted",
    seed: int = 42,
    max_est_prompt_tokens: int = 1500,
    category_weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Filter and order/weight GRPO dataset rows for high reward variance.

    Modes:
      - `all_shuffled`: keep all tasks <= `max_est_prompt_tokens`, shuffled once.
      - `hard_weighted`: upsample weak categories and downsample near-saturated
        categories so GRPO groups keep non-zero advantage variance.
      - `easy_to_hard`: bucket by category difficulty (easiest -> hardest).
    """
    filtered = [r for r in rows if int(r.get("est_prompt_tokens", 0)) <= max_est_prompt_tokens]
    if not filtered:
        filtered = list(rows)

    rng = random.Random(seed)

    if mode == "all_shuffled":
        out = list(filtered)
        rng.shuffle(out)
        return out

    if mode == "easy_to_hard":
        order = [
            "type_ergonomics",
            "lifetimes",
            "ownership_borrow",
            "async_traits",
            "serde_error_crates",
            "tokio_async",
            "hard_rust_patterns",
        ]
        rank = {cat: idx for idx, cat in enumerate(order)}
        by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in filtered:
            by_cat[r.get("category", "other")].append(r)
        out: list[dict[str, Any]] = []
        for cat in sorted(by_cat, key=lambda c: rank.get(c, 99)):
            bucket = by_cat[cat]
            rng.shuffle(bucket)
            out.extend(bucket)
        return out

    if mode == "hard_weighted":
        weights = category_weights or DEFAULT_HARD_WEIGHTS
        by_cat = defaultdict(list)
        for r in filtered:
            by_cat[r.get("category", "other")].append(r)

        out = []
        for cat, bucket in sorted(by_cat.items()):
            w = float(weights.get(cat, 1.0))
            if w <= 0:
                continue
            rng.shuffle(bucket)
            whole = int(w)
            frac = w - whole
            for _ in range(whole):
                out.extend(bucket)
            if frac > 0:
                k = max(1, int(round(len(bucket) * frac)))
                out.extend(bucket[:k])
        rng.shuffle(out)
        return out

    raise ValueError(f"Unknown curriculum mode: {mode!r}")


def extract_completion_text(completion: Any) -> str:
    """Normalize TRL completion inputs (plain string or chat message list) to raw text."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        parts: list[str] = []
        for msg in completion:
            if isinstance(msg, dict) and "content" in msg:
                parts.append(str(msg["content"]))
            elif isinstance(msg, str):
                parts.append(msg)
        return "\n".join(parts)
    if isinstance(completion, dict) and "content" in completion:
        return str(completion["content"])
    return str(completion)


class ParallelRustRewardScorer:
    """Thread-safe parallel Rust verifier exposed as a TRL GRPO reward function.

    Usage with TRL `GRPOTrainer`:
        scorer = ParallelRustRewardScorer(num_workers=8, log_path=Path("grpo_log.jsonl"))
        trainer = GRPOTrainer(..., reward_funcs=[scorer])
    """

    __name__ = "knurl_rust_verifier_reward"

    def __init__(
        self,
        *,
        rewards_config_path: Path | str = DEFAULT_REWARDS_CONFIG,
        base_target_dir: Path | str = DEFAULT_TARGET_DIR,
        num_workers: int | None = None,
        run_clippy: bool = True,
        refresh_worker_slots: bool = False,
        task_lookup: dict[str, RustTask] | None = None,
        log_path: Path | str | None = None,
        verbose: bool = True,
    ) -> None:
        self.rewards_config = load_rewards_config(rewards_config_path)
        self.base_target_dir = Path(base_target_dir).resolve()
        self.run_clippy = run_clippy
        self.task_lookup = task_lookup or {}
        self.log_path = Path(log_path) if log_path is not None else None
        self.verbose = verbose

        if num_workers is None:
            cpu = os.cpu_count() or 4
            num_workers = min(12, max(2, cpu - 2))
        self.num_workers = num_workers

        slot_dirs = prepare_worker_target_dirs(
            self.base_target_dir,
            num_workers=self.num_workers,
            refresh=refresh_worker_slots,
        )
        self._slot_queue: queue.Queue[Path] = queue.Queue()
        for d in slot_dirs:
            self._slot_queue.put(d)

        self._executor = ThreadPoolExecutor(max_workers=self.num_workers)
        self._step = 0

        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def close(self) -> None:
        self._executor.shutdown(wait=True)

    def __enter__(self) -> ParallelRustRewardScorer:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _build_task_for_index(self, idx: int, kwargs: dict[str, Any]) -> RustTask:
        task_ids = kwargs.get("task_id")
        tid = str(task_ids[idx]) if task_ids is not None else f"grpo_item_{idx}"

        if tid in self.task_lookup:
            return self.task_lookup[tid]

        cargo_tomls = kwargs.get("cargo_toml")
        broken_codes = kwargs.get("broken_code")
        test_codes = kwargs.get("test_code")
        if cargo_tomls is None or broken_codes is None or test_codes is None:
            raise KeyError(
                f"Task {tid!r} not in task_lookup and dataset columns "
                "(cargo_toml, broken_code, test_code) were not passed to reward_func."
            )

        categories = kwargs.get("category")
        error_codes = kwargs.get("error_code")
        compiler_errors = kwargs.get("compiler_error")
        return RustTask(
            task_id=tid,
            category=str(categories[idx]) if categories is not None else "unknown",
            error_code=str(error_codes[idx]) if error_codes is not None else "unknown",
            description="",
            cargo_toml=str(cargo_tomls[idx]),
            broken_code=str(broken_codes[idx]),
            test_code=str(test_codes[idx]),
            compiler_error=str(compiler_errors[idx]) if compiler_errors is not None else "",
        )

    def _verify_one(self, task: RustTask, raw_text: str) -> VerificationResult:
        slot = self._slot_queue.get()
        try:
            return verify_candidate(
                task,
                raw_text,
                rewards_config=self.rewards_config,
                target_dir=slot,
                run_clippy=self.run_clippy,
                is_raw_code=False,
            )
        except Exception as exc:  # pragma: no cover - defensive guard for long RL runs
            res = VerificationResult(task_id=task.task_id, reward=0.0)
            res.extract_error = f"verifier_exception: {exc!r}"
            return res
        finally:
            self._slot_queue.put(slot)

    def score_batch(
        self,
        completions: list[Any],
        **kwargs: Any,
    ) -> tuple[list[float], list[VerificationResult], dict[str, Any]]:
        """Score a batch of completions in parallel and return `(rewards, results, step_stats)`."""
        t0 = time.perf_counter()
        n = len(completions)
        if n == 0:
            return [], [], {"step": self._step, "n": 0}

        tasks = [self._build_task_for_index(i, kwargs) for i in range(n)]
        texts = [extract_completion_text(c) for c in completions]

        futures = [self._executor.submit(self._verify_one, t, txt) for t, txt in zip(tasks, texts)]
        results = [f.result() for f in futures]
        rewards = [float(r.reward) for r in results]
        wall_s = round(time.perf_counter() - t0, 3)

        self._step += 1
        cat_counts: Counter[str] = Counter()
        cat_passes: Counter[str] = Counter()
        for t, r in zip(tasks, results):
            cat_counts[t.category] += 1
            if r.tests_pass:
                cat_passes[t.category] += 1

        step_stats: dict[str, Any] = {
            "step": self._step,
            "n": n,
            "mean_reward": round(sum(rewards) / n, 4),
            "format_rate": round(sum(1 for r in results if r.format_valid) / n, 4),
            "compile_rate": round(sum(1 for r in results if r.compile_pass) / n, 4),
            "pass_rate": round(sum(1 for r in results if r.tests_pass) / n, 4),
            "clippy_rate": round(sum(1 for r in results if r.clippy_clean) / n, 4),
            "anti_cheat_rate": round(sum(1 for r in results if r.anti_cheat_triggered) / n, 4),
            "verify_wall_s": wall_s,
            "cat_pass_rate": {
                cat: round(cat_passes[cat] / cnt, 3) for cat, cnt in sorted(cat_counts.items())
            },
        }

        if self.log_path is not None:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(step_stats) + "\n")

        if self.verbose:
            print(
                f"[knurl-grpo step {self._step:04d}] n={n} "
                f"reward={step_stats['mean_reward']:+.3f} "
                f"fmt={step_stats['format_rate']*100:4.1f}% "
                f"cmp={step_stats['compile_rate']*100:4.1f}% "
                f"pass={step_stats['pass_rate']*100:4.1f}% "
                f"clippy={step_stats['clippy_rate']*100:4.1f}% "
                f"cheat={step_stats['anti_cheat_rate']*100:3.1f}% "
                f"({wall_s:.2f}s)"
            )

        return rewards, results, step_stats

    def __call__(self, prompts: list[Any], completions: list[Any], **kwargs: Any) -> list[float]:
        """TRL `GRPOTrainer` reward function entry point."""
        rewards, _, _ = self.score_batch(completions, **kwargs)
        return rewards
