"""Verify allowlisted Python workspace edits against locked tests."""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from verifier.py_sandbox import (
    PyVerificationResult,
    _verify_sources,
    is_test_file,
    load_py_rewards_config,
    strip_thinking_blocks,
)

FILE_BLOCK_RE = re.compile(
    r"(?m)^<<<FILE:\s*([^\n>]+?)\s*>>>\s*\n(.*?)(?=^<<<FILE:|\Z)",
    flags=re.DOTALL,
)


@dataclass
class PyMultiFileTask:
    task_id: str
    category: str
    error_code: str
    description: str
    broken_files: dict[str, str]
    test_code: str
    test_path: str = "test_eval.py"
    compiler_error: str = ""
    reference_files: dict[str, str] = field(default_factory=dict)
    source: str = "curated_eval_py_multifile_v1"
    license: str = "Apache-2.0"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PyMultiFileTask:
        return cls(
            task_id=data["task_id"],
            category=data["category"],
            error_code=data["error_code"],
            description=data.get("description", ""),
            broken_files=dict(data["broken_files"]),
            test_code=data["test_code"],
            test_path=data.get("test_path", "test_eval.py"),
            compiler_error=data.get("compiler_error", ""),
            reference_files=dict(data.get("reference_files", {})),
            source=data.get("source", "curated_eval_py_multifile_v1"),
            license=data.get("license", "Apache-2.0"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PyMultiFileResult(PyVerificationResult):
    extracted_files: dict[str, str] = field(default_factory=dict)


def _normalize_rel_path(raw: str) -> str | None:
    rel = raw.strip().replace("\\", "/")
    if rel.startswith("./"):
        rel = rel[2:]
    p = Path(rel)
    if not rel or p.is_absolute() or ".." in p.parts:
        return None
    if not rel.endswith(".py") or is_test_file(rel):
        return None
    return p.as_posix()


def extract_py_multifile_candidate(
    raw_output: str,
    allowed_paths: set[str],
) -> tuple[dict[str, str] | None, bool, str]:
    if not raw_output or not raw_output.strip():
        return None, False, "empty_output"

    cleaned = strip_thinking_blocks(raw_output)
    if not cleaned:
        return None, False, "empty_after_strip_thinking"

    outer = re.fullmatch(r"```[a-zA-Z0-9_-]*\s*\n(.*?)\n```", cleaned, flags=re.DOTALL)
    if outer:
        cleaned = outer.group(1)

    matches = list(FILE_BLOCK_RE.finditer(cleaned))
    if not matches:
        return None, False, "no_file_blocks"

    extracted: dict[str, str] = {}
    for m in matches:
        norm = _normalize_rel_path(m.group(1))
        if norm is None or norm not in allowed_paths:
            return None, False, f"disallowed_file_path:{m.group(1).strip()}"
        if norm in extracted:
            return None, False, f"duplicate_file_entry:{norm}"

        body = m.group(2).strip()
        fenced = re.fullmatch(
            r"```(?:python3?|py)?\s*\n(.*?)```", body, flags=re.DOTALL | re.IGNORECASE
        )
        if fenced:
            body = fenced.group(1).strip()
        if not body:
            return None, False, f"empty_file_body:{norm}"
        extracted[norm] = body + "\n"

    return extracted, True, ""


def verify_py_multifile_candidate(
    task: PyMultiFileTask,
    raw_model_output: str,
    *,
    rewards_config: dict[str, Any] | None = None,
    run_lint: bool = True,
    is_raw_files: bool = False,
    raw_files: dict[str, str] | None = None,
) -> PyMultiFileResult:
    start = time.perf_counter()
    result = PyMultiFileResult(task.task_id)
    allowed = set(task.broken_files) - {task.test_path}
    if is_raw_files:
        files = dict(raw_files or {})
        result.format_valid = bool(files) and all(
            _normalize_rel_path(p) == p and p in allowed and body.strip()
            for p, body in files.items()
        )
        if not result.format_valid:
            result.extract_error = "invalid_raw_files"
    else:
        files, result.format_valid, result.extract_error = (
            extract_py_multifile_candidate(raw_model_output, allowed)
        )
    if result.format_valid and files:
        result.extracted_files = files
        result.extracted_code = "\n".join(
            f"<<<FILE: {p}>>>\n{s}" for p, s in files.items()
        )
        sources = task.broken_files | files
        if any(_normalize_rel_path(p) != p for p in sources):
            raise ValueError("Invalid workspace source path")
        _verify_sources(
            result,
            sources,
            {task.test_path: task.test_code},
            rewards_config or load_py_rewards_config(),
            run_lint,
        )
    result.verify_seconds = round(time.perf_counter() - start, 3)
    return result
