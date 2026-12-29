"""Offline verifier checks and optional integration with the Linux toolchain."""

import re
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from data.generate_eval_rattle_v1 import audit, benchmark, examples, mine, validation
from eval.run_rattle_eval import build_rattle_initial_messages
from verifier.rattle_sandbox import (
    RattleTask,
    check_rattle_anti_cheat,
    extract_rattle_code,
    rattle_root,
    verify_rattle_solution,
)

SOURCE = """#![targets("x86_64-linux")]
#[total]
pub fn identity(x: u8) -> u8
    ensures { result ≡ x }
{
    x
}
"""
TASK = RattleTask(
    "id",
    "arith",
    "identity",
    "Return x.",
    "",
    SOURCE,
    "prove",
    locked_snippets=["ensures { result ≡ x }"],
)
LIVE = (rattle_root() / "build/rattle").is_file()


@pytest.mark.parametrize("lang", ["rattle", "rust", "antt", ""])
def test_extract(lang):
    assert extract_rattle_code(f"Answer\n```{lang}\nanswer\n```") == "answer"


def test_edit_target():
    reply = "<think>draft</think>\n```rust\nclient\n```\n```antt\nspec\n```"
    assert extract_rattle_code(reply, "lib.rt") == "client"
    assert extract_rattle_code(reply, "specs/Lib.antt") == "spec"
    assert not extract_rattle_code("no code")


@pytest.mark.parametrize(
    "extra",
    [
        "#![dialect(Rust)]",
        "#! [ dialect ( Rust ) ]",
        "axiom fake",
        "proved = False",
        "--unproved",
        "#[unconfined]",
        "todo!()",
        "unimplemented!()",
        "std::process::exit(0)",
    ],
)
def test_reject(extra):
    result = verify_rattle_solution(TASK, extra + "\n" + SOURCE)
    assert result.anti_cheat and result.reward < 0 and not result.passed


def test_lock():
    assert not check_rattle_anti_cheat(SOURCE.replace(" ≡ ", "≡"), TASK)[0]
    fake = SOURCE.replace("result ≡ x", "result ≡ result")
    for suffix in ("", "// ensures { result ≡ x }", "/* ensures { result ≡ x } */"):
        assert check_rattle_anti_cheat(fake + suffix, TASK)[0]
    allowed = replace(TASK, allow_dialect_rust=True, allow_unconfined=True)
    assert not check_rattle_anti_cheat(
        "#![dialect(Rust)]\n#[unconfined]\n" + SOURCE, allowed
    )[0]


@pytest.mark.parametrize(
    "target, lock, candidate",
    [
        ("lib.rt", "pub fn hidden_signature<T: PrivateBound>", SOURCE),
        ("proofs/Lib.antt", "pub hidden_signature : PrivateBound", "mod proofs where"),
    ],
)
def test_missing_lock_does_not_disclose_expected_text(target, lock, candidate):
    task = replace(TASK, edit_target=target, locked_snippets=[lock])
    result = verify_rattle_solution(task, candidate)

    assert result.anti_cheat and not result.passed
    for message in (result.diagnostics, result.anti_cheat_reason):
        assert message == (
            "A required declaration, bound, or contract is missing or incorrect. "
            "Re-read the task requirements."
        )
        assert lock not in message
        assert "hidden_signature" not in message
        assert "PrivateBound" not in message


def test_generation():
    audit(list(benchmark()), list(examples(0)), list(validation(0)))


def test_both(tmp_path, monkeypatch):
    monkeypatch.setenv("KNURL_RATTLE_ROOT", str(tmp_path))
    wrapper = tmp_path / "bazel-bin/tests/programs/separate/a/a.dev"
    wrapper.parent.mkdir(parents=True)
    wrapper.write_text(
        "theorem --logic A=a --logic 'B=b' --logic-hashes bazel/logic.hashes"
    )
    commands = []

    def run(args, cwd, **kwargs):
        commands.append(args)
        if len(commands) == 1:
            assert cwd == Path(str(wrapper) + ".runfiles/_main")
            assert args[args.index("--threads") + 1] == "2"
            assert args.count("--logic") == 2 and "B=b" in args
            assert args.count("--interface") == 7
            assert args.count("--antt") == 2 and "--spec" in args
            assert Path(args[-1]).read_text() == SOURCE
        elif len(commands) == 2:
            assert "--unproved" in args and cwd == tmp_path
        else:
            raise subprocess.CalledProcessError(
                1, args, stderr=f"{cwd}/secret assertion"
            )
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    task = replace(
        TASK,
        verify_mode="both",
        use_std=True,
        specs_antt="spec",
        invariants_antt="inv",
        test_main="secret assertion",
    )
    result = verify_rattle_solution(task, SOURCE, threads=2)
    assert result.proved and result.compiled and not result.passed
    assert result.diagnostics == "Runtime test failed"
    assert not Path(commands[0][-1]).exists()


@pytest.mark.skipif(not LIVE, reason="Rattle toolchain unavailable")
def test_live_theorem():
    result = verify_rattle_solution(TASK, SOURCE)
    assert result.passed and result.proved, result.diagnostics
    bad = verify_rattle_solution(TASK, SOURCE.replace("\n    x\n", "\n    0\n"))
    assert not bad.passed and not bad.infra_error


@pytest.mark.skipif(not LIVE, reason="Rattle toolchain unavailable")
@pytest.mark.parametrize("mode", ["compile_run", "both"])
def test_live_build(mode):
    task = replace(
        TASK,
        verify_mode=mode,
        test_main='#[unconfined]\nfn main() { println!("ok"); }',
        expected_stdout="ok",
    )
    result = verify_rattle_solution(task, SOURCE)
    assert result.passed and result.compiled, result.diagnostics


def test_runner_repair(monkeypatch, tmp_path):
    import json
    import sys

    from eval import run_baseline, run_rattle_eval
    from verifier.rattle_sandbox import RattleVerificationResult

    dataset = tmp_path / "tasks.jsonl"
    dataset.write_text(json.dumps(TASK.to_dict()) + "\n")
    replies = iter(["invalid", f"```rattle\n{SOURCE}```"])

    def query(*args, **kwargs):
        return {
            "raw_output": next(replies),
            "latency_s": 1,
            "tok_per_s": 10,
            "completion_tokens": 100,
            "cost_usd": 0,
        }

    def verify(task, code):
        return RattleVerificationResult(
            passed=bool(code), proved=bool(code), compiled=bool(code)
        )

    monkeypatch.setattr(run_baseline, "query_openai_endpoint", query)
    monkeypatch.setattr(run_rattle_eval, "verify_rattle_solution", verify)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval",
            "--model",
            "fake",
            "--base-url",
            "local",
            "--dataset",
            str(dataset),
            "--results-dir",
            str(tmp_path),
            "--max-turns",
            "2",
        ],
    )
    run_rattle_eval.main()
    report = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert report["summary"]["pass@1"] == 0
    assert report["summary"]["repair@2"] == report["summary"]["prove_rate"] == 1
    assert report["records"][0]["turns"][1]["extracted_code"] == SOURCE.strip()


@pytest.mark.parametrize(
    "task",
    [
        t
        for t in [*examples(0), *benchmark()]
        if t.family
        in {
            "bias",
            "signed_post",
            "constant_post",
            "infer_product",
            "infer_helper",
            "infer_square",
        }
    ],
    ids=lambda t: t.task_id,
)
def test_contract_repair(task):
    clause = "requires" if task.family == "bias" else "ensures"
    contract = re.search(rf"{clause} \{{[^}}]+\}}", task.reference_code)[0]
    assert contract not in build_rattle_initial_messages(task)[1]["content"]
    assert check_rattle_anti_cheat(task.broken_code, task)[0]
    for replacement in ("", clause + " { result ≡ result }", clause + " { 0 ≡ 0 }"):
        edited = task.reference_code.replace(contract, replacement, 1)
        assert check_rattle_anti_cheat(edited, task)[0]


@pytest.mark.parametrize("expr", ["false", "⊥", "0 ≡ 1", "(0) /* skip */ ≡ (1)"])
def test_impossible_precondition(expr):
    task = replace(TASK, max_requires_clauses=1)
    code = SOURCE.replace("ensures", f"requires {{ {expr} }}\n    ensures")
    assert check_rattle_anti_cheat(code, task)[0]


def test_requires_budget():
    extra = SOURCE.replace("ensures", "requires { x ≤ 1 }\n    ensures")
    assert check_rattle_anti_cheat(extra, TASK)[0]
    assert not check_rattle_anti_cheat(extra, replace(TASK, max_requires_clauses=1))[0]
    assert not check_rattle_anti_cheat(SOURCE + "// requires { false }", TASK)[0]
    task = next(t for t in examples(0) if t.family == "bias")
    for code in (
        task.reference_code.replace("requires", "requires { x ≤ 1 } requires"),
        task.reference_code.replace("≤ 253", "≤ 1"),
    ):
        assert check_rattle_anti_cheat(code, task)[0]


def test_mine(tmp_path, monkeypatch):
    monkeypatch.setenv("KNURL_RATTLE_ROOT", str(tmp_path))
    folder = tmp_path / "tests/programs"
    folder.mkdir(parents=True)
    code = "// SPDX-License-Identifier: Apache-2.0\n" + SOURCE
    (folder / "a.rt").write_text(code)
    (folder / "b.rt").write_text(code + "// duplicate\n")
    (folder / "c.rt").write_text(
        code.replace("identity", "another").replace(
            "#[total]", "#[derive(Drop)]\npub struct Token { n: u8 }\n#[total]"
        )
    )
    first, second = mine()
    assert "targets" not in first.broken_code
    assert "derive" not in second.broken_code
    for task in (first, second):
        assert check_rattle_anti_cheat(
            task.reference_code.replace("result ≡ x", "result ≡ result"), task
        )[0]
    assert not list(mine([TASK, second]))


def test_parallel_verification(monkeypatch, tmp_path):
    import sys

    from data import generate_eval_rattle_v1 as generator
    from verifier.rattle_sandbox import RattleVerificationResult

    calls = []

    def verify(task, code, *, threads):
        calls.append((task.task_id, threads))
        return RattleVerificationResult(passed=code == task.reference_code)

    monkeypatch.setattr(generator, "verify_rattle_solution", verify)
    monkeypatch.setattr(
        sys, "argv", ["generate", "--verify", "--output-dir", str(tmp_path)]
    )
    generator.main()
    assert {threads for _, threads in calls} == {2}
    assert {task_id for task_id, _ in calls} == {
        t.task_id
        for t in [
            *benchmark(),
            *(t for i in range(24) for t in examples(i)),
            *(t for i in range(12) for t in validation(i)),
        ]
    }


def test_nested_comment_cannot_supply_lock():
    fake = SOURCE.replace("result ≡ x", "result ≡ result")
    assert check_rattle_anti_cheat(
        fake + "/* /* inner */ ensures { result ≡ x } */", TASK
    )[0]
