"""Zig verifier and evaluation regression tests."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from data import mine_exercism_zig as miner
from eval import run_zig_eval
from verifier import zig_sandbox
from verifier.zig_sandbox import (
    ZigTask,
    _build_zig_env,
    check_zig_anti_cheat,
    extract_zig_candidate,
    load_zig_rewards_config,
    strip_zig_tests,
    verify_zig_candidate,
)


def test_repair_and_logging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    task = single_task()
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
    outputs = iter(["```zig\nx = 0\n```", "```zig\nx = 1\n```"])
    calls = []

    def query(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raw = next(outputs)
        if not calls:
            raw = raw.replace("x =", "// " + "a" * 8100 + "\nx =")
        if calls:
            assert "z" * 2400 in args[4][-1]["content"]
            assert "z" * 2401 not in args[4][-1]["content"]
        return dict(
            raw_output=raw, latency_s=1, cost_usd=0, tok_per_s=4, completion_tokens=4
        )

    def stage(args: list[str], root: Path, timeout: int) -> tuple[bool, str]:
        calls.append(args)
        assert (root / "eval_tests.zig").stat().st_mode & 0o222 == 0
        assert (root / "solution.zig").read_text().strip().endswith("x = 0" if len(calls) == 1 else "x = 1")
        return len(calls) > 1, "z" * 3000

    monkeypatch.setattr(run_zig_eval, "query_openai_endpoint", query)
    monkeypatch.setattr(zig_sandbox, "_run_zig", stage)
    run_zig_eval.main()
    report = json.loads(next(tmp_path.glob("*.json")).read_text())
    compile_cmd = ["zig", "test", "--test-no-exec", "eval_tests.zig"]
    assert calls == [compile_cmd, compile_cmd, ["zig", "test", "eval_tests.zig"],
                     ["zig", "fmt", "--check", "solution.zig"]]
    assert report["summary"]["repair@2"] == 0.5
    assert report["summary"]["pass@1"] == 0
    assert report["summary"]["infra_errors"] == 1
    assert report["summary"]["median_tok_per_s"] == 4
    assert report["summary"]["p50_latency_s"] == 2
    assert report["summary"]["anti_cheat_rate"] == 0
    first = report["records"][0]["turns"][0]
    assert len(first["raw_output"]) == len(first["extracted_code"]) == 8000
    assert len(first["check_stderr"]) == 2400
    for record in report["records"]:
        for turn in record["turns"]:
            assert "raw_output" in turn and "extracted_code" in turn
            if "reward" in turn:
                assert turn["raw_output"] and turn["extracted_code"]


def test_missing_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda *args, **kwargs: None)
    result = verify_zig_candidate(single_task(), "const x = 1;", is_raw_code=True)
    assert "zig" in result.infra_error and not result.compile_pass


def test_cheat_stops_before_verification() -> None:
    result = verify_zig_candidate(single_task(), "std.process.exit(0);", is_raw_code=True)
    assert result.anti_cheat_triggered and result.reward == -0.5
    assert not result.compile_pass and not result.infra_error


def test_timeout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(shutil, "which", lambda *args, **kwargs: "zig")

    def expire(args: list[str], **kwargs: Any) -> None:
        assert kwargs["timeout"] == 2
        raise subprocess.TimeoutExpired(args, 2)

    monkeypatch.setattr(subprocess, "run", expire)
    ok, diag = zig_sandbox._run_zig(["zig", "test"], tmp_path, 2)
    assert not ok and "TIMEOUT" in diag


def single_task() -> ZigTask:
    return ZigTask(
        "single", "types", "COMPILE", "", "pub const x: u8 = false;",
        """const sol = @import("solution.zig");
const std = @import("std");
test "hidden" {
    try std.testing.expect(sol.x == 1);
    try std.testing.expect(std.posix.getenv("OPENAI_API_KEY") == null);
}
""",
        extra_files={"nested/test_more.zig": "// hidden"},
    )


@pytest.mark.parametrize(("code", "rule"), [
    ("@setRuntimeSafety( false )", "disable_runtime_safety"),
    ("@cImport({})", "c_import"),
    ("asm volatile (", "asm"),
    ("asm (", "asm"),
    ("std . process . exit (0)", "process_exit"),
    ("std.os.linux.exit(0)", "linux_exit"),
])
def test_anti_cheat(code: str, rule: str) -> None:
    cfg = load_zig_rewards_config()
    assert check_zig_anti_cheat(code, cfg) == [rule]
    for literal in (f'// "{code}', f'"escaped \\" {code}"', f"\\\\{code}"):
        assert not check_zig_anti_cheat(literal, cfg)
    assert not check_zig_anti_cheat("@setRuntimeSafety(true); @ptrCast(@alignCast(p))", cfg)
    assert check_zig_anti_cheat("""'"'; std. // "
        process.exit(0);""", cfg) == ["process_exit"]


def test_environment_and_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    env = _build_zig_env()
    assert "OPENAI_API_KEY" not in env
    assert str(Path.home() / ".local/bin") in env["PATH"].split(":")
    task = single_task()
    task.compiler_error = "z" * 3000
    task.extra_files["helper.zig"] = "// visible"
    prompt = run_zig_eval.build_zig_initial_messages(task)[1]["content"]
    assert "hidden" not in prompt and "visible" in prompt
    assert "z" * 2400 in prompt and "z" * 2401 not in prompt


def test_extraction() -> None:
    for tag in ("zig", "Zig", ""):
        raw = f"<think>reasoning</think>\n```{tag}\nconst x = 1;\n```"
        assert extract_zig_candidate(raw) == ("const x = 1;\n", True, "")
    assert not extract_zig_candidate("const x = 1;")[1]


def test_live_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    if not shutil.which("zig", path=_build_zig_env()["PATH"]):
        pytest.skip("zig unavailable")
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    task = single_task()
    broken = verify_zig_candidate(task, task.broken_code, is_raw_code=True)
    assert not broken.compile_pass and broken.check_stderr
    wrong = verify_zig_candidate(task, "pub const x = 2;\n", is_raw_code=True)
    assert wrong.compile_pass and not wrong.tests_pass
    messy = verify_zig_candidate(task, "pub const x=1;\n", is_raw_code=True)
    assert messy.tests_pass and not messy.strict_clean and messy.strict_stderr
    fixed = verify_zig_candidate(task, "pub const x = 1;\n", is_raw_code=True)
    assert fixed.reward == 1.0, fixed


def test_mining(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exercise = tmp_path / "two-fer"
    (exercise / ".meta").mkdir(parents=True)
    reference = "pub fn value(x: u8) u8 {\n    return x;\n}\n"
    (exercise / ".meta/example.zig").write_text(reference)
    (exercise / "test_two_fer.zig").write_text(
        'const sol = @import("two_fer.zig");\ntest { _ = sol.value(1); }\n'
    )
    calls = []

    def stage(args, root, timeout):
        assert '@import("solution.zig")' in (root / "eval_tests.zig").read_text()
        calls.append(args)
        if (root / "solution.zig").read_text() == reference:
            return True, "All 1 tests passed."
        return False, "TIMEOUT" if len(calls) == 3 else "z" * 3000

    monkeypatch.setattr(zig_sandbox, "_run_zig", stage)
    rows = miner._mine_exercise(exercise)
    assert calls[1] == ["zig", "test", "eval_tests.zig"]
    assert 0 < len(rows) <= 8
    assert all(row["compiler_error"] == "z" * 2400 for row in rows)
    assert all(row["reference_solution"] == reference for row in rows)
    monkeypatch.setattr(zig_sandbox, "_run_zig", lambda *args: (False, "broken"))
    assert not miner._mine_exercise(exercise)


def test_holdout_split() -> None:
    exercises = {
        str(i): [{"slug": i, "variant": j} for j in range(8)] for i in range(106)
    }
    training, evaluation = miner._split_tasks(exercises)
    assert (training, evaluation) == miner._split_tasks(dict(reversed(exercises.items())))
    held_out = {row["slug"] for row in evaluation}
    assert len(held_out) == len(evaluation) == 25
    assert len(training) == 81 * 8
    assert not held_out.intersection(row["slug"] for row in training)


@pytest.mark.parametrize("block", [
    'test "plain" {\n    try f();\n}\n',
    "test {\n    _ = f;\n}\n",
    "test f {\n    _ = f();\n}\n",
    'test @"odd name" {}\n',
    'test "nested" {\n    if (a) { while (b) { c(.{ .x = 1 }); } }\n}\n',
    'test "brace } in { name" {\n    const s = "}}} \\" {";\n    _ = s;\n}\n',
    "test {\n    const c = '}';\n    const q = '\\'';\n    _ = .{ c, q };\n}\n",
    "test {\n    // } not the end\n    const s =\n        \\\\ } \" {\n        \\\\}\n    ;\n    _ = s;\n}\n",
    "/// Docs cannot dangle.\n/// Second line.\ntest {}\n",
    "test\n// between }\n{\n}\n",
])
def test_strip_zig_tests(block: str) -> None:
    head, tail = "const a = 1;\n", "const b = 2;\n"

    def compact(code: str) -> str:
        return strip_zig_tests(code, keep_lines=False)

    assert compact(head + "\n" + block) == head
    assert compact(block + "\n" + tail) == tail
    code = f"{head}\n{block}\n{block}\n{tail}"
    assert compact(code) == f"{head}\n{tail}"
    assert compact((head + "\n" + block).replace("\n", "\r\n")).strip() == head.strip()
    # By default every surviving line keeps its number.
    assert strip_zig_tests(code) == head + "\n" * (code.count("\n") - 2) + tail


@pytest.mark.parametrize("code", [
    "",
    "pub const x = 1;\n\n\npub const y = 2;",
    '// test "x" { }\nconst s = "test { }";\nconst m =\n    \\\\test "x" {\n    \\\\}\n;\n',
    'const S = struct {\n    test "nested" {}\n};\n',
    'const @"test" = 1;\nfn latest() void {}\nconst testing = std.testing;\n',
    'const a = 1;\ntest "truncated" {\n    if (x) {\n',
    "pub test {}\nconst b = 2;\n",
    'pub // why\n/// Docs.\ntest "x" {\n}\nfn f() void {}\n',
    "export test {}\nfn f() void {}\n",
    "test { foo( ); )\nconst b = 2;\n",
    "test { foo(}; )\nconst b = 2;\n",
    "test { a[0); }\ntest {}\n",
    "}\ntest {}\n",
])
def test_strip_leaves_other_code_unchanged(code: str) -> None:
    assert strip_zig_tests(code) == code


def test_strip_keeps_code_on_the_same_line() -> None:
    assert strip_zig_tests("const a = 1; test {}\nconst b = 2;\n") == (
        "const a = 1;\nconst b = 2;\n"
    )


def test_strip_stops_at_the_first_mismatch() -> None:
    assert strip_zig_tests("test {\n}\ntest { ( }\n") == "\n\ntest { ( }\n"


def test_strip_is_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []

    def stage(args: list[str], root: Path, timeout: int) -> tuple[bool, str]:
        seen.append((root / "solution.zig").read_text())
        return True, ""

    monkeypatch.setattr(zig_sandbox, "_run_zig", stage)
    code = 'const x = 1;\n\ntest "own" {}\n'
    raw = f"```zig\n{code}```"
    default = verify_zig_candidate(single_task(), raw)
    assert set(seen) == {code} and not default.tests_stripped
    seen.clear()
    stripped = verify_zig_candidate(single_task(), raw, strip_tests=True)
    # Compile and test see the original line count; only `zig fmt` sees the gap closed.
    assert seen == ["const x = 1;\n\n\n"] * 2 + ["const x = 1;\n"]
    assert stripped.tests_stripped and stripped.extracted_code == "const x = 1;\n\n\n"
    only_tests = verify_zig_candidate(single_task(), "test {}\n", is_raw_code=True, strip_tests=True)
    assert not only_tests.anti_cheat_triggered and not only_tests.tests_stripped


@pytest.mark.parametrize("strip", [False, True])
def test_strip_cli_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strip: bool) -> None:
    dataset = tmp_path / "tasks.jsonl"
    dataset.write_text(json.dumps(single_task().to_dict()))
    argv = ["eval", "--model", "unit", "--base-url", "unused", "--dataset", str(dataset),
            "--results-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv + ["--strip-tests"] * strip)
    monkeypatch.setattr(run_zig_eval, "query_openai_endpoint", lambda *a, **k: dict(
        raw_output="```zig\nconst x = 1;\ntest {}\n```", latency_s=1, cost_usd=0,
        tok_per_s=4, completion_tokens=4,
    ))
    monkeypatch.setattr(zig_sandbox, "_run_zig", lambda *a: (True, ""))
    run_zig_eval.main()
    report = json.loads(next(tmp_path.glob("*.json")).read_text())
    turn = report["records"][0]["turns"][0]
    assert report["summary"]["strip_tests"] == turn["tests_stripped"] == strip
    assert ("test {}" in turn["extracted_code"]) != strip


def test_live_strip() -> None:
    if not shutil.which("zig", path=_build_zig_env()["PATH"]):
        pytest.skip("zig unavailable")
    code = (
        "pub const x = 1;\n\n/// Broken self-written test.\n"
        'test "own }" {\n    const s = "{";\n    missing(s);\n}\n\npub const y = 2;\n'
    )
    kept = verify_zig_candidate(single_task(), code, is_raw_code=True)
    assert not kept.compile_pass
    stripped = verify_zig_candidate(single_task(), code, is_raw_code=True, strip_tests=True)
    assert stripped.reward == 1.0, stripped
    code = code.replace("y = 2", "y: u8 = false").replace("x = 1", "x = y")
    line = code.splitlines().index("pub const y: u8 = false;") + 1
    broken = verify_zig_candidate(single_task(), code, is_raw_code=True, strip_tests=True)
    assert not broken.compile_pass and f"solution.zig:{line}:" in broken.check_stderr
