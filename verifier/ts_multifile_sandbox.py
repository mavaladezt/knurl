"""Multi-file TypeScript workspace sandbox verifier for Knurl.

Supports tasks requiring coordinated edits across 2+ TypeScript modules
(`src/types.ts`, `src/service.ts`, `src/index.ts`, etc.) using `<<<FILE: path>>>`
blocks, verified offline via `tsc --strict --noUncheckedIndexedAccess` and
locked read-only `node:test` integration tests.
"""

from __future__ import annotations

import json
import os
import re
import stat
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from verifier.ts_sandbox import (
    DEFAULT_TS_NODE_MODULES,
    DEFAULT_TS_REWARDS_CONFIG,
    DEFAULT_TSCONFIG,
    _build_node_env,
    _run_cmd,
    check_ts_anti_cheat,
    load_ts_rewards_config,
    strip_thinking_blocks,
)

FILE_BLOCK_RE = re.compile(
    r"<<<FILE:\s*([^\n>]+?)\s*>>>\s*\n(.*?)(?=<<<FILE:|\Z)",
    flags=re.DOTALL,
)


@dataclass
class TsMultiFileTask:
    task_id: str
    category: str
    error_code: str
    description: str
    broken_files: dict[str, str]
    test_code: str
    compiler_error: str = ""
    reference_files: dict[str, str] = field(default_factory=dict)
    source: str = "curated_eval_ts_multifile_v1"
    license: str = "Apache-2.0"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TsMultiFileTask:
        return cls(
            task_id=data["task_id"],
            category=data["category"],
            error_code=data["error_code"],
            description=data.get("description", ""),
            broken_files=dict(data["broken_files"]),
            test_code=data["test_code"],
            compiler_error=data.get("compiler_error", ""),
            reference_files=dict(data.get("reference_files", {})),
            source=data.get("source", "curated_eval_ts_multifile_v1"),
            license=data.get("license", "Apache-2.0"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TsMultiFileResult:
    task_id: str
    format_valid: bool = False
    compile_pass: bool = False
    tests_pass: bool = False
    strict_clean: bool = False
    anti_cheat_triggered: bool = False
    anti_cheat_violations: list[str] = field(default_factory=list)
    reward: float = 0.0
    extract_error: str = ""
    check_stderr: str = ""
    test_output: str = ""
    strict_stderr: str = ""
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
    if not rel.startswith("src/") or not rel.endswith(".ts"):
        return None
    if rel == "src/eval_tests.ts":
        return None
    return rel


def extract_ts_multifile_candidate(
    raw_output: str,
    allowed_paths: set[str],
) -> tuple[dict[str, str] | None, bool, str]:
    """Extract `<<<FILE: src/...>>>` blocks from model output.

    Rejects duplicate file entries, path escapes, or attempts to edit `src/eval_tests.ts`.
    """
    if not raw_output or not raw_output.strip():
        return None, False, "empty_output"

    cleaned = strip_thinking_blocks(raw_output)
    if not cleaned:
        return None, False, "empty_after_strip_thinking"

    # Strip an outer markdown fence if the whole response was wrapped in ```...```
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
        # Strip optional ```ts ... ``` inside a <<<FILE: ...>>> block
        fenced = re.fullmatch(r"```(?:typescript|ts|tsx)?\s*\n(.*?)```", body, flags=re.DOTALL | re.IGNORECASE)
        if fenced:
            body = fenced.group(1).strip()
        if not body:
            return None, False, f"empty_file_body:{norm}"
        extracted[norm] = body + "\n"

    return extracted, True, ""


def _write_multifile_project(
    proj_dir: Path,
    files: dict[str, str],
    test_code: str | None,
) -> Path | None:
    (proj_dir / "package.json").write_text(
        json.dumps({"name": "knurl-ts-mf-sandbox", "private": True, "type": "module"}, indent=2) + "\n",
        encoding="utf-8",
    )
    tsconfig = json.loads(json.dumps(DEFAULT_TSCONFIG))
    if DEFAULT_TS_NODE_MODULES.exists():
        os.symlink(DEFAULT_TS_NODE_MODULES, proj_dir / "node_modules")
        types_dir = DEFAULT_TS_NODE_MODULES / "@types"
        if types_dir.exists():
            tsconfig["compilerOptions"]["typeRoots"] = [str(types_dir)]
    (proj_dir / "tsconfig.json").write_text(json.dumps(tsconfig, indent=2) + "\n", encoding="utf-8")

    for rel, content in files.items():
        norm = _normalize_rel_path(rel)
        if norm is None:
            raise ValueError(f"Unsafe file path: {rel}")
        target = proj_dir / norm
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    test_file: Path | None = None
    if test_code is not None:
        test_file = proj_dir / "src" / "eval_tests.ts"
        test_file.parent.mkdir(parents=True, exist_ok=True)
        test_file.write_text(test_code, encoding="utf-8")
        test_file.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    return test_file


def capture_ts_multifile_error(
    broken_files: dict[str, str],
    test_code: str | None = None,
    timeout_seconds: int = 20,
) -> tuple[bool, str]:
    env = _build_node_env()
    with tempfile.TemporaryDirectory(prefix="knurl_ts_mf_check_") as tmp:
        proj_dir = Path(tmp)
        test_file = _write_multifile_project(proj_dir, broken_files, test_code)
        try:
            return _run_cmd(["tsc", "--noEmit", "--pretty", "false"], proj_dir, env, timeout_seconds)
        finally:
            if test_file and test_file.exists():
                test_file.chmod(stat.S_IRUSR | stat.S_IWUSR)


def verify_ts_multifile_candidate(
    task: TsMultiFileTask,
    raw_model_output: str,
    *,
    rewards_config: dict[str, Any] | None = None,
    run_strict_lint: bool = True,
    is_raw_files: bool = False,
    raw_files: dict[str, str] | None = None,
) -> TsMultiFileResult:
    t0 = time.perf_counter()
    cfg = rewards_config if rewards_config is not None else load_ts_rewards_config()
    weights = cfg["rewards"]
    exec_cfg = cfg.get("execution", {})
    typecheck_timeout = int(exec_cfg.get("typecheck_timeout_seconds", 20))
    test_timeout = int(exec_cfg.get("test_timeout_seconds", 20))
    strict_timeout = int(exec_cfg.get("strict_timeout_seconds", 20))

    result = TsMultiFileResult(task_id=task.task_id)
    allowed = set(task.broken_files.keys())

    if is_raw_files and raw_files is not None:
        extracted, fmt_ok, err = dict(raw_files), True, ""
    else:
        extracted, fmt_ok, err = extract_ts_multifile_candidate(raw_model_output, allowed)

    result.format_valid = fmt_ok
    result.extract_error = err
    if not fmt_ok or extracted is None:
        result.reward = 0.0
        result.verify_seconds = round(time.perf_counter() - t0, 3)
        return result

    # Merge partial file updates onto original broken_files
    merged_files = dict(task.broken_files)
    merged_files.update(extracted)
    result.extracted_files = extracted

    # Anti-cheat across all edited files
    violations: list[str] = []
    for path, body in sorted(merged_files.items()):
        for v in check_ts_anti_cheat(body, cfg):
            violations.append(f"{path}:{v}")
    if violations:
        result.anti_cheat_triggered = True
        result.anti_cheat_violations = violations
        result.reward = float(weights["anti_cheat_penalty"])
        result.verify_seconds = round(time.perf_counter() - t0, 3)
        return result

    reward = float(weights["format_valid"])
    env = _build_node_env()

    with tempfile.TemporaryDirectory(prefix="knurl_ts_mf_sandbox_") as tmp:
        proj_dir = Path(tmp)
        test_file = _write_multifile_project(proj_dir, merged_files, task.test_code)
        try:
            compile_ok, compile_out = _run_cmd(
                ["tsc", "--project", "tsconfig.json", "--pretty", "false"],
                proj_dir,
                env,
                typecheck_timeout,
            )
            result.compile_pass = compile_ok
            result.check_stderr = compile_out
            if not compile_ok:
                result.reward = round(reward, 4)
                result.verify_seconds = round(time.perf_counter() - t0, 3)
                return result

            reward += float(weights["compile_pass"])

            test_ok, test_out = _run_cmd(
                ["node", "--test", "dist/eval_tests.js"],
                proj_dir,
                env,
                test_timeout,
            )
            result.tests_pass = test_ok
            result.test_output = test_out
            if test_ok:
                reward += float(weights["tests_pass"])

            if run_strict_lint:
                strict_ok, strict_out = _run_cmd(
                    [
                        "tsc",
                        "--project",
                        "tsconfig.json",
                        "--noEmit",
                        "--pretty",
                        "false",
                        "--noUnusedLocals",
                        "--noUnusedParameters",
                    ],
                    proj_dir,
                    env,
                    strict_timeout,
                )
                result.strict_clean = strict_ok
                result.strict_stderr = strict_out
                if strict_ok:
                    reward += float(weights["strict_clean"])
        finally:
            if test_file and test_file.exists():
                test_file.chmod(stat.S_IRUSR | stat.S_IWUSR)

    result.reward = round(reward, 4)
    result.verify_seconds = round(time.perf_counter() - t0, 3)
    return result
