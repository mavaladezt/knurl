"""Multi-file Go workspace sandbox verifier for Knurl.

Supports tasks requiring coordinated edits across 2+ Go files/packages
(`model/types.go`, `service/service.go`, etc.) using `<<<FILE: path>>>` blocks,
verified offline (`GOPROXY=off`) via `go test -race -count=1 ./...` and `go vet ./...`.
"""

from __future__ import annotations

import os
import re
import stat
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from verifier.go_sandbox import (
    _build_go_env,
    _run_go,
    check_go_anti_cheat,
    load_go_rewards_config,
    strip_thinking_blocks,
)

FILE_BLOCK_RE = re.compile(
    r"<<<FILE:\s*([^\n>]+?)\s*>>>\s*\n(.*?)(?=<<<FILE:|\Z)",
    flags=re.DOTALL,
)


@dataclass
class GoMultiFileTask:
    task_id: str
    category: str
    error_code: str
    description: str
    broken_files: dict[str, str]
    test_code: str
    test_path: str = "eval_test.go"
    compiler_error: str = ""
    reference_files: dict[str, str] = field(default_factory=dict)
    source: str = "curated_eval_go_multifile_v1"
    license: str = "Apache-2.0"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GoMultiFileTask:
        return cls(
            task_id=data["task_id"],
            category=data["category"],
            error_code=data["error_code"],
            description=data.get("description", ""),
            broken_files=dict(data["broken_files"]),
            test_code=data["test_code"],
            test_path=data.get("test_path", "eval_test.go"),
            compiler_error=data.get("compiler_error", ""),
            reference_files=dict(data.get("reference_files", {})),
            source=data.get("source", "curated_eval_go_multifile_v1"),
            license=data.get("license", "Apache-2.0"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GoMultiFileResult:
    task_id: str
    format_valid: bool = False
    compile_pass: bool = False
    tests_pass: bool = False
    vet_clean: bool = False
    anti_cheat_triggered: bool = False
    anti_cheat_violations: list[str] = field(default_factory=list)
    reward: float = 0.0
    extract_error: str = ""
    check_stderr: str = ""
    test_output: str = ""
    vet_stderr: str = ""
    verify_seconds: float = 0.0
    extracted_files: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_rel_path(raw: str) -> str | None:
    rel = raw.strip().replace("\\", "/")
    if rel.startswith("./"):
        rel = rel[2:]
    p = Path(rel)
    if not rel or p.is_absolute() or ".." in p.parts:
        return None
    if not rel.endswith(".go") or rel.endswith("_test.go"):
        return None
    return rel


def extract_go_multifile_candidate(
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
        fenced = re.fullmatch(r"```(?:golang|go)?\s*\n(.*?)```", body, flags=re.DOTALL | re.IGNORECASE)
        if fenced:
            body = fenced.group(1).strip()
        if not body:
            return None, False, f"empty_file_body:{norm}"
        extracted[norm] = body + "\n"

    return extracted, True, ""


def _write_go_multifile_module(
    mod_dir: Path,
    files: dict[str, str],
    test_code: str | None,
    test_path: str = "eval_test.go",
) -> Path | None:
    (mod_dir / "go.mod").write_text("module knurltask\n\ngo 1.24\n", encoding="utf-8")

    for rel, content in files.items():
        norm = _normalize_rel_path(rel)
        if norm is None:
            raise ValueError(f"Unsafe Go file path: {rel}")
        target = mod_dir / norm
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    test_file: Path | None = None
    if test_code is not None:
        tp = Path(test_path)
        if tp.is_absolute() or ".." in tp.parts:
            raise ValueError(f"Unsafe test_path: {test_path}")
        test_file = mod_dir / tp
        test_file.parent.mkdir(parents=True, exist_ok=True)
        test_file.write_text(test_code, encoding="utf-8")
        test_file.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    return test_file


def capture_go_multifile_error(
    broken_files: dict[str, str],
    test_code: str | None = None,
    test_path: str = "eval_test.go",
    allow_runtime_race_failure: bool = False,
    timeout_seconds: int = 25,
) -> tuple[bool, str]:
    env = _build_go_env()
    with tempfile.TemporaryDirectory(prefix="knurl_go_mf_check_") as tmp:
        mod_dir = Path(tmp)
        test_file = _write_go_multifile_module(mod_dir, broken_files, test_code, test_path=test_path)
        try:
            ok, out = _run_go(["test", "-c", "-o", os.devnull, "./..."], mod_dir, env, timeout_seconds)
            if not ok:
                return False, out
            if allow_runtime_race_failure and test_code is not None:
                return _run_go(["test", "-race", "-count=1", "./..."], mod_dir, env, timeout_seconds)
            return True, out
        finally:
            if test_file and test_file.exists():
                test_file.chmod(stat.S_IRUSR | stat.S_IWUSR)


def verify_go_multifile_candidate(
    task: GoMultiFileTask,
    raw_model_output: str,
    *,
    rewards_config: dict[str, Any] | None = None,
    run_vet: bool = True,
    is_raw_files: bool = False,
    raw_files: dict[str, str] | None = None,
) -> GoMultiFileResult:
    t0 = time.perf_counter()
    cfg = rewards_config if rewards_config is not None else load_go_rewards_config()
    weights = cfg["rewards"]
    exec_cfg = cfg.get("execution", {})
    build_timeout = int(exec_cfg.get("build_timeout_seconds", 25))
    test_timeout = int(exec_cfg.get("test_timeout_seconds", 30))
    vet_timeout = int(exec_cfg.get("vet_timeout_seconds", 25))

    result = GoMultiFileResult(task_id=task.task_id)
    allowed = set(task.broken_files.keys())

    if is_raw_files and raw_files is not None:
        extracted, fmt_ok, err = dict(raw_files), True, ""
    else:
        extracted, fmt_ok, err = extract_go_multifile_candidate(raw_model_output, allowed)

    result.format_valid = fmt_ok
    result.extract_error = err
    if not fmt_ok or extracted is None:
        result.reward = 0.0
        result.verify_seconds = round(time.perf_counter() - t0, 3)
        return result

    merged = dict(task.broken_files)
    merged.update(extracted)
    result.extracted_files = extracted

    violations: list[str] = []
    for path, body in sorted(merged.items()):
        for v in check_go_anti_cheat(body, cfg):
            violations.append(f"{path}:{v}")
    if violations:
        result.anti_cheat_triggered = True
        result.anti_cheat_violations = violations
        result.reward = float(weights["anti_cheat_penalty"])
        result.verify_seconds = round(time.perf_counter() - t0, 3)
        return result

    reward = float(weights["format_valid"])
    env = _build_go_env()

    with tempfile.TemporaryDirectory(prefix="knurl_go_mf_sbx_") as tmp:
        mod_dir = Path(tmp)
        test_file = _write_go_multifile_module(mod_dir, merged, task.test_code, test_path=task.test_path)
        try:
            compile_ok, compile_out = _run_go(["test", "-c", "-o", os.devnull, "./..."], mod_dir, env, build_timeout)
            result.compile_pass = compile_ok
            result.check_stderr = compile_out
            if not compile_ok:
                result.reward = round(reward, 4)
                result.verify_seconds = round(time.perf_counter() - t0, 3)
                return result

            reward += float(weights["compile_pass"])

            test_ok, test_out = _run_go(["test", "-race", "-count=1", "./..."], mod_dir, env, test_timeout)
            result.tests_pass = test_ok
            result.test_output = test_out
            if test_ok:
                reward += float(weights["tests_pass"])

            if run_vet:
                vet_ok, vet_out = _run_go(["vet", "./..."], mod_dir, env, vet_timeout)
                result.vet_clean = vet_ok
                result.vet_stderr = vet_out
                if vet_ok:
                    reward += float(weights["vet_clean"])
        finally:
            if test_file and test_file.exists():
                test_file.chmod(stat.S_IRUSR | stat.S_IWUSR)

    result.reward = round(reward, 4)
    result.verify_seconds = round(time.perf_counter() - t0, 3)
    return result
