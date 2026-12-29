"""C++ verifier and evaluation regression tests."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from eval import run_cpp_eval, run_cpp_multifile_eval
from verifier import cpp_sandbox
from verifier.cpp_multifile_sandbox import (
    CppMultiFileTask,
    extract_cpp_multifile_candidate,
    verify_cpp_multifile_candidate,
)
from verifier.cpp_sandbox import (
    CppTask,
    _build_cpp_env,
    check_cpp_anti_cheat,
    extract_cpp_candidate,
    load_cpp_rewards_config,
    verify_cpp_candidate,
)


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
        ["<<<FILE: pkg/a.hpp>>>\nx = 1", "<<<FILE: pkg/b.cpp>>>\ny = 1"]
        if multi
        else ["```cpp\nx = 0\n```", "```cpp\nx = 1\n```"]
    )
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
        calls.append(args[0])
        assert (root / "eval_tests.cpp").stat().st_mode & 0o222 == 0
        if args[0] == "g++":
            assert {"-std=c++20", "-Wall", "-Wextra", "-Wpedantic", "-O1", "-g",
                    "-fsanitize=address,undefined"} <= set(args)
            if len(calls) == 4:
                assert {"-Werror", "-Wshadow", "-Wconversion"} <= set(args)
        if multi:
            assert (root / "pkg/a.hpp").read_text().strip().endswith("x = 1")
        return len(calls) > 1, "z" * 3000

    monkeypatch.setattr(run_cpp_eval, "query_openai_endpoint", query)
    monkeypatch.setattr(cpp_sandbox, "_run_cpp", stage)
    (run_cpp_multifile_eval if multi else run_cpp_eval).main()
    report = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert calls == ["g++", "g++", "./runner", "g++"]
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


@pytest.mark.parametrize(
    ("code", "rule"),
    [
        ("# pragma GCC diagnostic ignored", "gcc_diagnostic"),
        ("#pragma clang diagnostic push", "clang_diagnostic"),
        ("__attribute__ ((no_sanitize", "no_sanitize"),
        ("reinterpret_cast <", "reinterpret_cast"),
        ("const_cast<", "const_cast"),
        ("std :: exit (0)", "std_exit"),
        ("_exit(0)", "_exit"),
        ("std::abort()", "std_abort"),
        ("asm()", "asm"),
        ("__asm__", "__asm__"),
        ("system /**/ ()", "system"),
    ],
)
def test_anti_cheat(code: str, rule: str) -> None:
    cfg = load_cpp_rewards_config()
    assert check_cpp_anti_cheat(code, cfg) == [rule]
    for literal in (
        f'"{code}"', f'u8R"tag(\n" {code}\n)tag"', f"// {code}",
        f'L"escaped \\" {code}"',
    ):
        assert check_cpp_anti_cheat(literal, cfg) == []
    assert check_cpp_anti_cheat("/* std::exit() */ 1'000; system();", cfg) == ["system"]


def single_task() -> CppTask:
    return CppTask(
        "single", "types", "assignment", "", "int x = ;",
        """
#include "solution.hpp"
#include <cstdlib>
#include <sys/stat.h>
int main() {
    struct stat info{};
    return x != 1 || std::getenv("OPENAI_API_KEY") ||
           stat("eval_tests.cpp", &info) || (info.st_mode & 0222);
}
""",
        extra_files={"nested/hidden_test.cpp": "// hidden"},
    )


def multi_task() -> CppMultiFileTask:
    return CppMultiFileTask(
        "multi", "types", "assignment", "",
        {"pkg/a.hpp": "int value();", "pkg/b.cpp": "int value(){return 0;}",
         "hidden_test.cpp": "// hidden", "eval_tests.cpp": "// hidden"},
        '#include "pkg/a.hpp"\nint main(){return value() != 1;}',
    )


def test_environment_and_prompts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    env = _build_cpp_env()
    assert "OPENAI_API_KEY" not in env
    assert env["ASAN_OPTIONS"] == "detect_leaks=1:halt_on_error=1"
    assert env["UBSAN_OPTIONS"] == "print_stacktrace=1:halt_on_error=1"
    task = single_task()
    task.compiler_error = "z" * 3000
    task.extra_files["helper.hpp"] = "int helper();"
    prompt = run_cpp_eval.build_cpp_initial_messages(task)[1]["content"]
    assert "hidden" not in prompt and "int helper();" in prompt
    assert "z" * 2400 in prompt and "z" * 2401 not in prompt
    assert "hidden" not in run_cpp_multifile_eval.build_cpp_mf_messages(multi_task())[1]["content"]


def test_extraction() -> None:
    for tag in ("cpp", "C++", "cxx", ""):
        raw = f"<think>reasoning</think>\n```{tag}\nint x;\n```"
        assert extract_cpp_candidate(raw) == ("int x;\n", True, "")
    assert not extract_cpp_candidate("int x;")[1]
    block = "<<<FILE: pkg/a.hpp>>>\n```cpp\nint x;\n```\n"
    allowed = {"pkg/a.hpp", "eval_tests.cpp", "nested/a_test.cpp"}
    assert extract_cpp_multifile_candidate(block, allowed)[0] == {"pkg/a.hpp": "int x;\n"}
    for path in ("../x.cpp", "/tmp/x.hpp", "eval_tests.cpp", "nested/a_test.cpp", "b.cpp"):
        assert not extract_cpp_multifile_candidate(block.replace("pkg/a.hpp", path), allowed)[1]
    assert not extract_cpp_multifile_candidate(block * 2, allowed)[1]


def test_missing_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda *args, **kwargs: None)
    result = verify_cpp_candidate(single_task(), "int x;", is_raw_code=True)
    assert "g++" in result.infra_error and not result.compile_pass


def test_cheat_stops_before_verification() -> None:
    result = verify_cpp_candidate(single_task(), "std::exit(0);", is_raw_code=True)
    assert result.anti_cheat_triggered and result.reward == -0.5
    assert not result.compile_pass and not result.infra_error


@pytest.fixture
def live(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> bool:
    if not shutil.which("g++"):
        pytest.skip("g++ unavailable")
    (tmp_path / "probe.cpp").write_text("int main() {}")
    ok, diag = cpp_sandbox._run_cpp(
        ["g++", "-std=c++20", "-fsanitize=address,undefined", "probe.cpp"], tmp_path, 25
    )
    if not ok:
        pytest.skip(f"sanitizer build unavailable {diag}")
    try:
        ok, diag = cpp_sandbox._run_cpp(["./a.out"], tmp_path, 10)
    except OSError as exc:
        if "detect_leaks is not supported" not in str(exc):
            raise
        # Keep exercising ASan and UBSan on Apple Clang in these tests only.
        env = _build_cpp_env()
        env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"
        monkeypatch.setattr(cpp_sandbox, "_build_cpp_env", env.copy)
        return False
    assert ok, diag
    return True


def test_live_verification(live: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    task = single_task()
    broken = verify_cpp_candidate(task, task.broken_code, is_raw_code=True)
    assert not broken.compile_pass and broken.check_stderr
    fixed = verify_cpp_candidate(task, "int x = 1;", is_raw_code=True)
    assert fixed.reward == 1.0, fixed
    multi = verify_cpp_multifile_candidate(
        multi_task(), "<<<FILE: pkg/b.cpp>>>\nint value(){return 1;}"
    )
    assert multi.reward == 1.0, multi


def test_live_ubsan_and_strict(live: bool) -> None:
    overflow = verify_cpp_candidate(
        single_task(), "volatile int n = 2147483647; int x = n + 1;", is_raw_code=True
    )
    assert overflow.compile_pass and not overflow.tests_pass
    assert "signed integer overflow" in overflow.test_output
    warning = verify_cpp_candidate(
        single_task(), "long n = 1; int x = n;", is_raw_code=True
    )
    assert warning.tests_pass and not warning.strict_clean and warning.strict_stderr


def test_live_leak(live: bool) -> None:
    if not live:
        pytest.skip("LeakSanitizer unavailable on this platform")
    task = single_task()
    task.test_code = '#include "solution.hpp"\nint main(){ leak(); }'
    result = verify_cpp_candidate(
        task, "int* volatile ptr; void leak(){ptr = new int(1); ptr = nullptr;}",
        is_raw_code=True,
    )
    assert result.compile_pass and not result.tests_pass
    assert "LeakSanitizer" in result.test_output


def test_live_asan(live: bool) -> None:
    result = verify_cpp_candidate(
        single_task(),
        "volatile int i = 5; int values[2]{}; int* p = values; int x = p[i];",
        is_raw_code=True,
    )
    assert result.compile_pass and not result.tests_pass
    assert "AddressSanitizer" in result.test_output


def test_timeout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def expire(args: list[str], **kwargs: Any) -> None:
        assert kwargs["timeout"] == 2
        raise subprocess.TimeoutExpired(args, 2)

    monkeypatch.setattr(subprocess, "run", expire)
    ok, diag = cpp_sandbox._run_cpp(["./runner"], tmp_path, 2)
    assert not ok and "TIMEOUT" in diag
