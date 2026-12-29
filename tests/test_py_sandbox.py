"""Python verifier and evaluation regression tests."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from eval import run_py_eval, run_py_multifile_eval
from verifier import py_sandbox
from verifier.py_multifile_sandbox import (
    PyMultiFileTask,
    extract_py_multifile_candidate,
    verify_py_multifile_candidate,
)
from verifier.py_sandbox import (
    PyTask,
    _build_py_env,
    check_py_anti_cheat,
    extract_py_candidate,
    load_py_rewards_config,
    verify_py_candidate,
)


@pytest.mark.parametrize(
    ("code", "rule"),
    [
        ("x = 'hello'  # type: ignore[attr-defined]", "type_ignore"),
        ("# mypy: ignore-errors", "mypy_ignore_errors"),
        ("# pyright: ignore", "pyright_ignore"),
        ("x = 1 # NOQA: F401", "noqa"),
        ("x: typing.Any", "typing_any"),
        ("x: Any", "typing_any"),
        ("def f() -> Any: ...", "typing_any"),
        ("typing.cast(str, x)", "cast"),
        ("eval ('1')", "eval"),
        ("exec('pass')", "exec"),
        ("sys.exit(0)", "sys_exit"),
        ("os._exit(0)", "os_exit"),
        ("from unittest.mock import Mock", "unittest_mock"),
        ("from unittest import mock", "unittest_mock"),
        ("monkeypatch.setattr(a, b, c)", "monkeypatch"),
    ],
)
def test_anti_cheat(code: str, rule: str) -> None:
    cfg = load_py_rewards_config()
    assert check_py_anti_cheat(code, cfg) == [rule]
    for literal in (
        repr(code),
        f'r"""{code}"""',
        f'f"""notes\n{code}"""',
        repr(code.encode()),
    ):
        assert check_py_anti_cheat(f"x = {literal}", cfg) == []


def test_comments_and_strings() -> None:
    cfg = load_py_rewards_config()
    code = r"""# eval() sys.exit() typing.Any monkeypatch
x = "escaped \" # noqa"
y = 'unittest.mock'  # cast(str, x)
"""
    assert check_py_anti_cheat(code, cfg) == []
    if sys.version_info >= (3, 12):
        assert check_py_anti_cheat('f"eval() {exec(x)}"', cfg) == ["exec"]


def test_extraction() -> None:
    for tag in ("py", "python", "Python3", ""):
        raw = f"<think>reasoning</think>\n```{tag}\nx = 1\n```"
        assert extract_py_candidate(raw) == ("x = 1\n", True, "")
    for raw in ("", "x = 1", "<think>\n```py\nx = 1\n```", "```go\nx\n```"):
        assert not extract_py_candidate(raw)[1]
    allowed = {"pkg/a.py"}
    block = "<<<FILE: pkg/a.py>>>\n```py\nx = 1\n```\n"
    assert extract_py_multifile_candidate(block, allowed) == (
        {"pkg/a.py": "x = 1\n"},
        True,
        "",
    )
    for path in ("../x.py", "/tmp/x.py", "pkg/test_x.py", "b.py"):
        assert not extract_py_multifile_candidate(
            block.replace("pkg/a.py", path), allowed
        )[1]
    assert not extract_py_multifile_candidate(block * 2, allowed)[1]


def single_task() -> PyTask:
    return PyTask(
        "single",
        "types",
        "assignment",
        "",
        'x: int = "1"',
        """
import os
from pathlib import Path
from solution import x

def test_value():
    assert x == 1
    assert "OPENAI_API_KEY" not in os.environ
    assert Path(__file__).stat().st_mode & 0o222 == 0
""",
        extra_files={"nested/test_hidden.py": "def test_hidden(): assert True"},
    )


def multi_task() -> PyMultiFileTask:
    return PyMultiFileTask(
        "multi",
        "types",
        "assignment",
        "",
        {"pkg/__init__.py": "", "pkg/a.py": "x = 0", "pkg/b.py": "y = 0"},
        "from pkg.a import x\nfrom pkg.b import y\n"
        "\ndef test_values(): assert x == y == 1\n",
    )


def test_environment_and_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    env = _build_py_env()
    assert "OPENAI_API_KEY" not in env
    assert env["PATH"].split(":")[0] == str(Path(sys.executable).parent)
    task = single_task()
    task.compiler_error = "z" * 3000
    task.extra_files["helper.py"] = "x = 42"
    prompt = run_py_eval.build_py_initial_messages(task)[1]["content"]
    assert "hidden" not in prompt and "x = 42" in prompt
    assert "z" * 2400 in prompt and "z" * 2401 not in prompt


@pytest.mark.parametrize("multi", [False, True])
def test_repair_and_logging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, multi: bool
) -> None:
    task = multi_task() if multi else single_task()
    dataset = tmp_path / "tasks.jsonl"
    dataset.write_text(json.dumps(task.to_dict()) + "\n" + json.dumps(task.to_dict()))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval",
            "--model",
            "unit",
            "--base-url",
            "unused",
            "--dataset",
            str(dataset),
            "--results-dir",
            str(tmp_path),
            "--max-turns",
            "2",
        ],
    )
    outputs = iter(
        ["<<<FILE: pkg/a.py>>>\nx = 1", "<<<FILE: pkg/b.py>>>\ny = 1"]
        if multi
        else ["```py\nx = 0\n```", "```py\nx = 1\n```"]
    )
    calls = []

    def query(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raw = next(outputs)
        if calls:
            assert "z" * 2400 in args[4][-1]["content"]
            assert "z" * 2401 not in args[4][-1]["content"]
        return dict(
            raw_output=raw, latency_s=1, cost_usd=0, tok_per_s=4, completion_tokens=4
        )

    def stage(args: list[str], root: Path, timeout: int) -> tuple[bool, str]:
        calls.append(args[0])
        assert (root / "test_eval.py").stat().st_mode & 0o222 == 0
        if multi:
            assert (root / "pkg/a.py").read_text().strip() == "x = 1"
        return len(calls) > 1, "z" * 3000

    monkeypatch.setattr(run_py_eval, "query_openai_endpoint", query)
    monkeypatch.setattr(py_sandbox, "_run_py", stage)
    (run_py_multifile_eval if multi else run_py_eval).main()
    report = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert calls == ["mypy", "mypy", "pytest", "ruff"]
    assert report["summary"]["repair@2"] == 0.5
    assert report["summary"]["pass@1"] == 0
    assert report["summary"]["infra_errors"] == 1
    for record in report["records"]:
        for turn in record["turns"]:
            assert "raw_output" in turn and "extracted_code" in turn
            if "reward" in turn:
                assert turn["raw_output"] and turn["extracted_code"]


@pytest.mark.skipif(
    not all(
        shutil.which(tool, path=_build_py_env()["PATH"])
        for tool in ("mypy", "pytest", "ruff")
    ),
    reason="live verification requires mypy, pytest and ruff",
)
def test_live_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    task = single_task()
    broken = verify_py_candidate(task, task.broken_code, is_raw_code=True)
    assert not broken.compile_pass and "assignment" in broken.check_stderr
    fixed = verify_py_candidate(task, "```python\nx: int = 1\n```")
    assert fixed.reward == 1.0, fixed
    multi = verify_py_multifile_candidate(
        multi_task(), "<<<FILE: pkg/a.py>>>\nx = 1\n<<<FILE: pkg/b.py>>>\ny = 1"
    )
    assert multi.reward == 1.0, multi


def test_literal_thinking_tags() -> None:
    body = 'x = "<think>eval( # noqa</think>"\n'
    assert extract_py_candidate(f"```python\n{body}```") == (body, True, "")


def test_missing_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda *args, **kwargs: None)
    result = verify_py_candidate(single_task(), "x = 1", is_raw_code=True)
    assert "mypy" in result.infra_error
    assert result.extracted_code == "x = 1"
    assert not result.compile_pass


def test_cheat_stops_before_verification() -> None:
    result = verify_py_candidate(single_task(), "x = 1  # noqa", is_raw_code=True)
    assert result.anti_cheat_triggered and result.reward == -0.5
    assert not result.compile_pass and not result.infra_error
