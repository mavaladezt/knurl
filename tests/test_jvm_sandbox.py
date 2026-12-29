"""JVM verifier and evaluation regression tests."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from eval import run_jvm_eval
from verifier import java_sandbox as java, kotlin_sandbox as kotlin


def single_task(lang):
    if lang == "java":
        return java.JavaTask(
            "single", "types", "COMPILE", "", "public class Answer {",
            """public class EvalTests {
    public static void main(String[] args) {
        assert Answer.value() == 1;
        assert System.getenv("OPENAI_API_KEY") == null;
    }
}""", solution_filename="Answer.java",
        )
    return kotlin.KotlinTask(
        "single", "types", "COMPILE", "", "fun value(): Int = false",
        """fun main() {
    assert(value() == 1)
    assert(System.getenv("OPENAI_API_KEY") == null)
}""",
    )


COMMANDS = {
    "java": [
        "javac Answer.java EvalTests.java",
        "java -ea EvalTests",
        "javac -Xlint:all -Werror Answer.java EvalTests.java",
    ],
    "kotlin": [
        "kotlinc Solution.kt EvalTests.kt -include-runtime -d eval.jar",
        "java -ea -jar eval.jar",
        "kotlinc -Werror Solution.kt EvalTests.kt -d strict.jar",
    ],
}


@pytest.mark.parametrize("lang", COMMANDS)
def test_repair_and_logging(lang, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    task = single_task(lang)
    dataset = tmp_path / "tasks.jsonl"
    dataset.write_text(json.dumps(task.to_dict()) + "\n" + json.dumps(task.to_dict()))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval",
            "--lang", lang,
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
    outputs = iter([f"```{lang}\nx = 0\n```", f"```{lang}\nx = 1\n```"])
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
        assert (root / ("EvalTests" + Path(task.solution_filename).suffix)).stat().st_mode & 0o222 == 0
        assert (root / task.solution_filename).read_text().strip().endswith("x = 0" if len(calls) == 1 else "x = 1")
        return len(calls) > 1, "z" * 3000

    monkeypatch.setattr(run_jvm_eval, "query_openai_endpoint", query)
    monkeypatch.setattr(java if lang == "java" else kotlin, f"_run_{lang}", stage)
    run_jvm_eval.main()
    report = json.loads(next(tmp_path.glob("*.json")).read_text())
    commands = [cmd.split() for cmd in COMMANDS[lang]]
    assert calls == [commands[0], *commands]
    assert report["summary"]["lang"] == lang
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


@pytest.mark.parametrize("lang", COMMANDS)
def test_environment_and_prompt(lang, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    monkeypatch.setenv("JAVA_TOOL_OPTIONS", "secret")
    jdk = tmp_path / ".local/jvm/jdk21"
    jdk.mkdir(parents=True)
    env = java._build_java_env() if lang == "java" else kotlin._build_kotlin_env()
    assert set(env) == {"PATH", "JAVA_HOME"}
    assert env["JAVA_HOME"] == str(jdk)
    paths = env["PATH"].split(":")
    assert str(jdk / "bin") in paths and str(tmp_path / ".local/bin") in paths
    if lang == "kotlin":
        assert str(tmp_path / ".local/jvm/kotlinc/bin") in paths
    task = single_task(lang)
    task.extra_files = {"nested/MoreTests.kt": "hidden", "Helper.kt": "visible"}
    task.compiler_error = "z" * 3000
    prompt = run_jvm_eval.build_jvm_initial_messages(task)[1]["content"]
    assert "hidden" not in prompt and "visible" in prompt
    assert task.solution_filename in prompt and "OPENAI_API_KEY" not in prompt
    assert "z" * 2400 in prompt and "z" * 2401 not in prompt


@pytest.mark.parametrize("code", [
    "System /* ignored */ . exit(0)", "sun . misc.Unsafe", "setAccessible( true )",
    "@SuppressWarnings", "Runtime.getRuntime() . halt(1)", "jdk.internal.misc.Unsafe",
    r"Syst\u0065m.exit(1)",
])
def test_java_rules(code):
    cfg = java.load_java_rewards_config()
    assert java.check_java_anti_cheat(code, cfg)
    for literal in (f"// {code}", f'"escaped \\" {code}"', f'"""\n{code}\n"""'):
        assert not java.check_java_anti_cheat(literal, cfg)


@pytest.mark.parametrize("code", [
    "System.exit(0)", "sun.misc.Unsafe", "setAccessible(true)",
    "@Suppress(", "@file:Suppress(", "exitProcess /* ok */ (1)",
])
def test_kotlin_rules(code):
    cfg = kotlin.load_kotlin_rewards_config()
    assert kotlin.check_kotlin_anti_cheat(code, cfg)
    for literal in (f"// {code}", f'"escaped \\" {code}"', f'"""{code}"""',
                    f"/* /* nested */ {code} */", "value!!", "val Unsafe = 1"):
        assert not kotlin.check_kotlin_anti_cheat(literal, cfg)
    assert kotlin.check_kotlin_anti_cheat('"${exitProcess(1)}"', cfg)


@pytest.mark.parametrize("lang", COMMANDS)
def test_failures(lang, monkeypatch):
    task = single_task(lang)
    verify = java.verify_java_candidate if lang == "java" else kotlin.verify_kotlin_candidate
    monkeypatch.setattr(shutil, "which", lambda *a, **kw: None)
    assert not verify(task, "unfenced").format_valid
    blocked = verify(task, "System.exit(0)", is_raw_code=True)
    assert blocked.reward == -0.5 and not blocked.infra_error
    result = verify(task, "<think>ignore</think>\n\x60\x60\x60\nok\n\x60\x60\x60")
    assert result.extracted_code == "ok\n" and result.infra_error
    assert not result.compile_pass


@pytest.mark.parametrize("name", ["../Bad.java", "-X.java", "EvalTests.java", "/Bad.java"])
def test_invalid_filename(name):
    task = single_task("java")
    task.solution_filename = name
    assert java.verify_java_candidate(task, "class X {}", is_raw_code=True).infra_error


def test_timeout(monkeypatch, tmp_path):
    def expire(args, **kwargs):
        assert kwargs["timeout"] == 2
        raise subprocess.TimeoutExpired(args, 2)

    monkeypatch.setattr(shutil, "which", lambda *a, **kw: "javac")
    monkeypatch.setattr(subprocess, "run", expire)
    ok, diag = java._run_java(["javac"], tmp_path, 2)
    assert not ok and "TIMEOUT" in diag


@pytest.mark.parametrize("lang", COMMANDS)
def test_live_verification(lang, monkeypatch):
    env = java._build_java_env() if lang == "java" else kotlin._build_kotlin_env()
    compiler = "javac" if lang == "java" else "kotlinc"
    for tool in ("java", compiler):
        if not shutil.which(tool, path=env["PATH"]):
            pytest.skip(f"{tool} unavailable")
        probe = subprocess.run([tool, "-version"], env=env, capture_output=True, text=True)
        if probe.returncode:
            pytest.skip(f"{tool} unavailable: {probe.stderr}")

    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    task = single_task(lang)
    if lang == "java":
        verify = java.verify_java_candidate
        fixed = "public class Answer { public static int value() { return 1; } }"
        warning = fixed.replace("return", "java.util.List raw = null; return")
    else:
        verify = kotlin.verify_kotlin_candidate
        fixed = "fun value(): Int = 1"
        warning = '@Deprecated("old") fun old() = 1\nfun value() = old()'
    broken = verify(task, task.broken_code, is_raw_code=True)
    assert not broken.compile_pass and broken.check_stderr
    wrong = verify(task, fixed.replace("1", "2"), is_raw_code=True)
    assert wrong.compile_pass and not wrong.tests_pass and "AssertionError" in wrong.test_output
    noisy = verify(task, warning, is_raw_code=True)
    assert noisy.tests_pass and not noisy.strict_clean and noisy.strict_stderr, noisy
    clean = verify(task, fixed, is_raw_code=True)
    assert clean.reward == 1.0, clean


@pytest.mark.parametrize("lang", COMMANDS)
def test_pass1_with_warnings_and_cheating(lang, tmp_path, monkeypatch):
    task = single_task(lang)
    dataset = tmp_path / "tasks.jsonl"
    dataset.write_text((json.dumps(task.to_dict()) + "\n") * 2)
    monkeypatch.setattr(sys, "argv", [
        "eval", "--lang", lang, "--dataset", str(dataset), "--results-dir", str(tmp_path),
        "--model", "unit", "--base-url", "unused",
    ])
    candidates = iter(["ok", "System.exit(0)"])

    def query(*args, **kwargs):
        return dict(
            raw_output=f"\x60\x60\x60{lang}\n{next(candidates)}\n\x60\x60\x60",
            latency_s=1, cost_usd=0, tok_per_s=4, completion_tokens=4,
        )

    def stage(args, root, timeout):
        return "-Werror" not in args, "w" * 3000

    monkeypatch.setattr(run_jvm_eval, "query_openai_endpoint", query)
    monkeypatch.setattr(java if lang == "java" else kotlin, f"_run_{lang}", stage)
    run_jvm_eval.main()
    report = json.loads(next(tmp_path.glob("*.json")).read_text())
    summary = report["summary"]
    assert summary["pass@1"] == summary["anti_cheat_rate"] == 0.5
    assert summary["strict_clean_rate"] == summary["infra_errors"] == 0
    first, second = report["records"]
    assert first["reward"] == 0.9 and second["reward"] == -0.5
    assert len(first["turns"][0]["strict_stderr"]) == 2400
