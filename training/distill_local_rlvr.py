"""Distill verified repairs from a local llama-server using eligible clean-room tasks."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from datetime import timedelta
from functools import partial
from itertools import cycle, islice
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@dataclass(frozen=True)
class Language:
    load: Callable
    prompt: Callable
    feedback: Callable
    verify: Callable
    lint: str

    def passed(self, result) -> bool:
        return (
            result.compile_pass and result.tests_pass
            and getattr(result, self.lint + "_clean")
            and not result.anti_cheat_triggered
            and bool(result.extracted_code.strip())
        )

    def repair_message(self, result) -> str:
        # The eval builders assume any post-compile failure is a test failure.
        if result.tests_pass and not result.anti_cheat_triggered:
            diagnostic = getattr(result, self.lint + "_stderr")
            return (
                f"Tests passed, but the {self.lint} check failed:\n"
                f"```text\n{diagnostic[:2400]}\n```\n\n"
                "Fix the diagnostics and return only the complete corrected file "
                "in the originally requested code block."
            )
        return self.feedback(result)


def language_for(lang: str) -> Language:
    if lang == "py":
        from eval.run_py_eval import build_py_feedback_message, build_py_initial_messages
        from verifier.py_sandbox import PyTask, verify_py_candidate

        return Language(PyTask.from_dict, build_py_initial_messages,
                        lambda r: build_py_feedback_message(r.to_dict()), verify_py_candidate, "lint")
    if lang == "ts":
        from eval.run_ts_eval import build_ts_feedback_message, build_ts_initial_messages
        from verifier.ts_sandbox import TsTask, verify_ts_candidate

        return Language(TsTask.from_dict, build_ts_initial_messages,
                        lambda r: build_ts_feedback_message(r.to_dict()), verify_ts_candidate, "strict")
    if lang == "go":
        from eval.run_go_eval import build_go_feedback_message, build_go_initial_messages
        from verifier.go_sandbox import GoTask, verify_go_candidate

        return Language(GoTask.from_dict, build_go_initial_messages,
                        lambda r: build_go_feedback_message(r.to_dict()), verify_go_candidate, "vet")

    from eval.run_baseline import build_messages, load_models_config
    from eval.run_multiturn_eval import _feedback_prompt
    from verifier.rust_sandbox import RustTask, verify_candidate

    prompt = partial(build_messages, prompts_cfg=load_models_config()["prompts"]["rust_repair"])
    return Language(RustTask.from_dict, prompt, _feedback_prompt, verify_candidate, "clippy")


@dataclass
class Attempt:
    messages: list[dict[str, str]]
    temperature: float
    result: Any


def distill(row, lang: Language, args, query: Callable) -> tuple[bool, list[dict]]:
    task = lang.load(row)
    initial = lang.prompt(task)

    def attempt(messages, temperature):
        raw = query(messages, temperature)
        result = lang.verify(task, raw)
        if (
            args.lang == "py"
            and result.compile_pass
            and result.tests_pass
            and not result.lint_clean
            and not result.anti_cheat_triggered
            and result.extracted_code.strip()
        ):
            ruff = shutil.which("ruff") or str(Path(sys.executable).parent / "ruff")
            if Path(ruff).exists():
                with tempfile.TemporaryDirectory(prefix="knurl_ruff_") as td:
                    sol = Path(td) / "solution.py"
                    sol.write_text(result.extracted_code, encoding="utf-8")
                    subprocess.run(
                        [ruff, "check", "--fix", "--select", "F,E,W,UP", "--target-version", "py312", str(sol)],
                        capture_output=True, text=True, timeout=15, check=False,
                    )
                    fixed = sol.read_text(encoding="utf-8")
                    if fixed != result.extracted_code:
                        wrapped = f"```python\n{fixed.rstrip()}\n```"
                        reverified = lang.verify(task, wrapped)
                        if lang.passed(reverified):
                            raw, result = wrapped, reverified
        return Attempt([*messages, {"role": "assistant", "content": raw}], temperature, result)

    greedy = attempt(initial, 0.0)
    greedy_pass = lang.passed(greedy.result)

    def record(mode, winner):
        return {
            "task_id": task.task_id,
            "family_id": row.get("family_id") or task.task_id,
            "category": task.category,
            "lang": args.lang,
            "mode": mode,
            "teacher_model": args.model,
            "temperature": winner.temperature,
            "greedy_pass": greedy_pass,
            "source": task.source,
            "license": task.license,
            "verifier_reward": winner.result.reward,
            "messages": winner.messages,
            **{k: row[k] for k in ("repo_commit", "mutation_id") if k in row},
        }

    if greedy_pass:
        return True, [record("greedy_replay", greedy)] if args.save_greedy_replay else []

    # Finish both branches before committing this task ID to the resume log.
    records = []
    feedback = lang.repair_message(greedy.result)
    repair = attempt([*greedy.messages, {"role": "user", "content": feedback}], 0.2)
    if lang.passed(repair.result):
        records.append(record("genuine_recovery", repair))

    winners = []
    for temp in islice(cycle(args.temps), args.max_samples):
        sample = attempt(initial, temp)
        if lang.passed(sample.result):
            winners.append(sample)
            if len(winners) == 2:
                break
    if winners:
        best = min(winners, key=lambda a: len(a.result.extracted_code.strip()))
        records.append(record("rejection_sampled", best))
    return False, records


def resume_ids(path: Path) -> set[str]:
    """Keep complete records, repairing only an interrupted final line."""
    done = set()
    with path.open("rb+") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.strip():
                continue
            try:
                done.add(json.loads(line)["task_id"])
            except (json.JSONDecodeError, UnicodeDecodeError):
                if line.endswith(b"\n"):
                    raise
                print("Discarding incomplete final output line", file=sys.stderr)
                stream.truncate(offset)
                break
            if not line.endswith(b"\n"):
                stream.write(b"\n")
    return done


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--lang", choices=("ts", "go", "rust", "py"), required=True)
    parser.add_argument("--input", type=Path, required=True, help="Production task JSONL")
    parser.add_argument("--output", type=Path, required=True, help="Verified SFT JSONL")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1", help="Local OpenAI-compatible API")
    parser.add_argument("--model", required=True, help="Teacher model served by llama-server")
    parser.add_argument("--resume", action="store_true", help="Append and skip task IDs already in output")
    parser.add_argument("--limit", type=int, help="Maximum pending tasks to process")
    parser.add_argument("--max-samples", type=int, choices=(4, 8), default=4, help="Sampling budget after repair")
    parser.add_argument("--temps", default="0.2,0.4,0.6,0.8", help="Comma-separated temperatures, cycled in order")
    parser.add_argument("--save-greedy-replay", action="store_true", help="Keep clean greedy solutions")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Completion token limit per attempt")
    args = parser.parse_args()
    try:
        args.temps = [float(t) for t in args.temps.split(",")]
    except ValueError:
        parser.error("--temps requires comma-separated numbers")
    if not all(math.isfinite(t) and t >= 0 for t in args.temps):
        parser.error("temperatures must be finite and nonnegative")
    if args.max_tokens < 1 or (args.limit is not None and args.limit < 0):
        parser.error("--max-tokens must be positive and --limit nonnegative")
    if args.output.exists() and args.input.samefile(args.output):
        parser.error("--input and --output must be different files")
    return args


def main():
    args = parse_args()
    import httpx
    from eval.run_baseline import query_openai_endpoint

    lang = language_for(args.lang)
    seen = resume_ids(args.output) if args.resume and args.output.exists() else set()
    pending = []
    with args.input.open(encoding="utf-8") as source:
        for line in source:
            if len(pending) == args.limit:
                break
            if line.strip():
                row = json.loads(line)
                if row["task_id"] not in seen:
                    pending.append(row)
                    seen.add(row["task_id"])

    counts = Counter()
    speed_sum = 0.0
    speed_count = 0
    start = time.monotonic()
    total = len(pending)
    print(f"{args.lang} | {total} pending tasks | {args.model}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=600, trust_env=False) as client, args.output.open(
        "a" if args.resume else "w", encoding="utf-8"
    ) as output:
        def query(messages, temperature):
            nonlocal speed_sum, speed_count
            response = query_openai_endpoint(
                client, args.base_url, "local", args.model, messages,
                temperature=temperature, max_tokens=args.max_tokens,
            )
            if response["tok_per_s"] > 0:
                speed_sum += response["tok_per_s"]
                speed_count += 1
            return response["raw_output"]

        for i, row in enumerate(pending, 1):
            greedy_pass, records = distill(row, lang, args, query)
            counts["greedy_pass"] += greedy_pass
            for record in records:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()
                counts[record["mode"]] += 1
            if i % 10 == 0 or i == total:
                eta = timedelta(seconds=round((time.monotonic() - start) * (total - i) / i))
                speed = speed_sum / speed_count if speed_count else 0
                print(
                    f"[{i}/{total}] greedy_pass={counts['greedy_pass']} "
                    f"rs_winners={counts['rejection_sampled']} genuine_recoveries={counts['genuine_recovery']} "
                    f"{speed:.1f} tok/s ETA {eta}", flush=True,
                )


if __name__ == "__main__":
    main()
