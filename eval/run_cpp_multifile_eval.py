"""Run Knurl multi-file C++ workspace evaluation."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.run_cpp_eval import CPP_RULES, run_eval
from verifier.cpp_multifile_sandbox import (
    CppMultiFileResult,
    CppMultiFileTask,
    verify_cpp_multifile_candidate,
)
from verifier.cpp_sandbox import is_test_file

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = REPO_ROOT / "data" / "eval_cpp_multifile_v1.jsonl"
DEFAULT_RESULTS_DIR = REPO_ROOT / "eval" / "results" / "cpp_multifile"

MF_FORMAT = (
    "Return each changed file in full under a <<<FILE: path>>> header with no prose."
)
CPP_MF_SYSTEM_PROMPT = CPP_RULES + MF_FORMAT


def build_cpp_mf_messages(
    task: CppMultiFileTask, disable_thinking: bool = False
) -> list[dict[str, str]]:
    files_blob = []
    for path, content in sorted(task.broken_files.items()):
        if is_test_file(path) or path == task.test_path:
            continue
        files_blob.append(f"<<<FILE: {path}>>>\n```cpp\n{content.strip()}\n```")
    diag = task.compiler_error.strip()[:2400]
    user_prompt = (
        f"{task.description}\n\n"
        + "\n\n".join(files_blob)
        + f"\n\n### Diagnostics\n```\n{diag}\n```\n\n"
        f"{MF_FORMAT}"
    )
    if disable_thinking:
        user_prompt = "/no_think\n" + user_prompt
    return [
        {"role": "system", "content": CPP_MF_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def load_dataset(path: Path, limit: int | None = None) -> list[CppMultiFileTask]:
    tasks: list[CppMultiFileTask] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tasks.append(CppMultiFileTask.from_dict(json.loads(line)))
            if limit is not None and len(tasks) >= limit:
                break
    return tasks


def _verify_turn(
    task: CppMultiFileTask, raw: str, cfg: dict[str, Any]
) -> CppMultiFileResult:
    result = verify_cpp_multifile_candidate(task, raw, rewards_config=cfg)
    # Subsequent turns can update just one of the previously modified files.
    if result.format_valid and not result.anti_cheat_triggered:
        task.broken_files.update(result.extracted_files)
    return result


def main() -> None:
    run_eval(
        DEFAULT_DATASET,
        DEFAULT_RESULTS_DIR,
        load_dataset,
        build_cpp_mf_messages,
        _verify_turn,
        MF_FORMAT,
        3072,
    )


if __name__ == "__main__":
    main()
