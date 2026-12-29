import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from training.grpo_workflow_reward import (
    evaluate_group_variance, score_diff_completion, score_testgen_completion,
)
from training.mine_phase2_failures import reference, verify
from training.train_specialist_lora import compute_matched_rank_for_qwen35_9b
from training.workflow_pool import ROOT, clean, digest, generated, guard_path


TOOL_PATH = str(Path.home() / ".cargo/bin") + ":" + os.environ["PATH"]
needs_rust = pytest.mark.skipif(shutil.which("rustc", path=TOOL_PATH) is None, reason="rustc not installed")


@pytest.fixture(autouse=True)
def toolchain(monkeypatch):
    monkeypatch.setenv("PATH", TOOL_PATH)


def diff(i=1):
    # Distinct arithmetic expression trees exercise the real diversity audit.
    expr = "x" + "".join(" + 1" if bit == "1" else " - 1" for bit in f"{i:07b}")
    answer = f"""```diff-edit
<<<<<<< SEARCH calc.rs
    x * 0
=======
    {expr}
>>>>>>> REPLACE
```"""
    offset = 2 * i.bit_count() - 7
    return dict(task_id=f"calc{i}", family_id=f"family{i}", language="rust",
                description=f"Case {i}. Add {offset} to x", file_path="calc.rs",
                original_code="pub fn calc(x:i32)->i32 {\n    x * 0\n}\n",
                test_code=f'include!("calc.rs");\n#[test] fn check(){{assert_eq!(calc(100),{100+offset});}}',
                reference_patch=answer)


@needs_rust
def test_diff():
    row = diff()
    answer = reference(row)
    def score(raw):
        return score_diff_completion(row, raw)["reward"]
    assert score(answer) == 1
    assert score(answer.replace("x -", "x +", 1)) == .4
    assert score(answer.replace("x * 0", "missing")) == .15
    assert score(answer.replace("=======", "======")) <= 0
    assert score(answer.replace("calc.rs", "tests.rs")) == -.5
    assert score("") == -.5


def test_testgen():
    row = dict(task_id="sign", family_id="math", language="python", description="abs",
               file_path="solution.py", reference_code="def mag(x): return abs(x)",
               existing_test_stub="", reference_tests="", category="math",
               mutants=[dict(mutant_id=str(i), description=expr, code="def mag(x): return "+expr)
                        for i, expr in enumerate(["x", "-x"])])
    def score(src):
        return score_testgen_completion(row, src)["reward"]
    suite = "```python\nfrom solution import mag\ndef test_mag():\n    assert mag(-2)==2\n"
    assert score(suite + "    assert mag(2)==2\n```") == 1
    assert score(suite + "```") == .725
    assert score(suite.replace("==2", "==1") + "```") == .15
    assert score(suite + "    assert True\n```") == -.5
    assert score(suite.replace("solution", "missing_module") + "```") == -.5
    assert score(suite) == -.5


@pytest.mark.skipif(
    not (ROOT / "dist/knurl_diff_r3_polish_bundle.tar.gz").is_file(),
    reason="requires local training bundle dist/knurl_diff_r3_polish_bundle.tar.gz",
)
def test_mock_miner(tmp_path):
    tasks = [diff(i) for i in range(52)]
    tasks[0]["mock_outputs"] = [reference(tasks[0])]
    tasks[1]["mock_outputs"] = ["bad", "bad"]
    tasks[2]["mock_outputs"] = ["bad", reference(tasks[2]).replace("x -", "x + 0 -", 1), reference(tasks[2])]
    src = tmp_path / "train.jsonl"
    src.write_text("".join(json.dumps(t)+"\n" for t in tasks))
    out = tmp_path / "mock.tar.gz"
    cmd = [sys.executable, str(ROOT / "training/mine_phase2_failures.py"),
           "--mock", "--bit", "diff", "--pool-jsonl", str(src), "--target-recoveries", "50",
           "--samples", "1", "--out-bundle", str(out)]
    for _ in range(2):
        run = subprocess.run(cmd, capture_output=True, text=True)
        assert run.returncode == 0, run.stdout + run.stderr
        assert "VERDICT: PASS" in run.stdout
    with tarfile.open(out) as tf:
        assert set(tf.getnames()) == {"train.jsonl", "val.jsonl", "manifest.json"}
        manifest = json.load(tf.extractfile("manifest.json"))
        assert manifest["counts"] == dict(recovered=50, already_solved=1, failed=1)
        train = list(map(json.loads, tf.extractfile("train.jsonl")))
        assert len(train) == 100 and tf.extractfile("val.jsonl").read()
        recovered = {r["task_id"]: r["messages"] for r in train if r["source"] == "verified_recovery"}
        assert len(recovered) == manifest["replay"] == 50
        assert len(recovered["calc2"]) == 3
        assert recovered["calc2"][-1]["content"] == reference(tasks[2])


@needs_rust
def test_rust_and_go():
    rust = next(generated("rust"))
    assert verify("rust", rust, reference(rust))[0]
    assert not verify("rust", rust, "bad")[0]
    assert not verify("rust", rust, reference(rust)[:-3])[0]
    assert not verify("rust", rust, "```rust\npub fn unrelated() {}\n```")[0]
    assert not verify("rust", rust, "```rust\nunsafe fn x() {}\n```")[0]
    go = next(generated("go_mf"))
    assert not verify("go_mf", go, "bad")[0]
    assert not verify("go_mf", go, "<<<FILE: hack_test.go>>>\npackage station")[0]


def test_guard():
    for path in ("eval_fake.jsonl", "sealed_fake/train.jsonl"):
        with pytest.raises(ValueError):
            guard_path(Path(path))
    assert not clean({"task_id": "train", "original_code": "blocked"}, {digest("blocked")})
    assert not clean({"source": "curated_eval_go"}, set())


def test_budget():
    rank = compute_matched_rank_for_qwen35_9b("mlp_full_attn", 16)
    mlp = 96 * 16384
    assert rank == 14
    assert abs(rank * (mlp + 8 * (12288 + 5120 * 2 + 8192)) / (16 * mlp) - 1) < .08
    assert compute_matched_rank_for_qwen35_9b("mlp") == 16


def test_variance_and_canary():
    from training.train_grpo_lora import Canary

    assert not evaluate_group_variance([])
    assert not evaluate_group_variance([.2, .2])
    assert not evaluate_group_variance([.2, .249])
    assert evaluate_group_variance([.2, .25])
    for count in (3, 4, 5):
        gate = Canary()
        gate.observe([0, 0, 0, 1] * count + [0] * (4 * (20 - count)))
        assert not gate.abort(19)
        assert gate.abort(20) == (count < 4)
        assert not gate.abort(21)
    with pytest.raises(ValueError):
        Canary().observe([1, 2])


@needs_rust
def test_reward_callback_and_cli(tmp_path):
    from training.train_grpo_lora import Canary, workflow_reward
    gate = Canary(size=2)
    row = diff()
    raw = json.dumps(row)
    scores = workflow_reward("diff", gate)(
        [[dict(content=reference(row))], "bad"], [raw, raw])
    assert scores == [1, -.5]
    assert gate.mixed == gate.groups == 1
    src = tmp_path / "train.jsonl"
    src.write_text(raw)
    cli = [sys.executable, str(ROOT / "training/train_grpo_lora.py")]
    subprocess.run(cli + ["--self-test"], check=True)
    subprocess.run(cli + ["--dry-run", "--bit", "diff", "--prompts-jsonl", str(src)], check=True)


def test_go_protocol(monkeypatch):
    from verifier import go_multifile_sandbox as go
    row = next(generated("go_mf"))
    calls = []

    def run(args, *rest):
        calls.append(args)
        return True, ""
    monkeypatch.setattr(go, "_run_go", run)
    assert verify("go_mf", row, reference(row))[0]
    assert calls[-2:] == [["test", "-race", "-count=1", "./..."], ["vet", "./..."]]
    assert not verify("go_mf", row, reference(row).replace(">>>", ">>"))[0]
    assert not verify("go_mf", row, reference(row) + "\nfunc main(){os.Exit(0)}")[0]
    assert len(calls) == 3
    monkeypatch.setattr(go, "_run_go", lambda args, *rest: (False, "vet error") if args[0] == "vet" else (True, ""))
    assert verify("go_mf", row, reference(row)) == (False, "vet error")


def test_timeout(monkeypatch):
    from training import grpo_workflow_reward as reward
    monkeypatch.setattr(reward, "TIMEOUT", .001)
    result = reward.score_testgen_completion(next(generated("testgen")), "bad")
    assert result["reward"] == -.5 and "timed out" in result["diagnostic"]


@needs_rust
def test_online_mining():
    from types import SimpleNamespace
    import httpx
    from training.mine_phase2_failures import mine
    from training.workflow_pool import prompt

    row = diff()
    messages = prompt("diff", row)
    attempts = []
    answers = iter(["bad", reference(row) + "\n", reference(row), "bad"])

    def endpoint(request):
        assert request.url.path == "/v1/chat/completions"
        attempts.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": next(answers)}}]})

    args = SimpleNamespace(bit="diff", base_url="http://localhost", model="mock", samples=2, mock=False)
    with httpx.Client(transport=httpx.MockTransport(endpoint)) as client:
        status, result = mine(row, messages, args, set(), client)
    assert status == "recovered"
    assert [a["temperature"] for a in attempts] == [0, .2, .7, .7]
    assert "expected one diff-edit fence" in attempts[1]["messages"][-1]["content"]
    assert attempts[2]["messages"] == messages == result["messages"][:-1]


def test_offline_export(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from training.train_grpo_lora import export

    def cached(model, *, local_files_only):
        assert local_files_only and model == "org/model"
        return str(tmp_path / "snapshot")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=cached))
    args = SimpleNamespace(base_model="org/model", output_dir=tmp_path, bit="diff",
                           llama_cpp_dir=tmp_path)
    (tmp_path / "convert_lora_to_gguf.py").write_text(
        "import os, sys, pathlib\n"
        "assert os.environ['HF_HUB_OFFLINE'] == '1'\n"
        "assert sys.argv[2] == '--base' and sys.argv[3].endswith('snapshot')\n"
        "assert sys.argv[-2:] == ['--outtype', 'f16']\n"
        "pathlib.Path(sys.argv[5]).write_bytes(b'fixture')\n")
    export(args, tmp_path / "adapter")
    assert (tmp_path / "diff-lora.gguf").read_bytes() == b"fixture"


def test_wall_deadline(tmp_path):
    import signal
    (tmp_path / "adapter_config.json").write_text("{}")
    src = tmp_path / "train.jsonl"
    src.write_text(json.dumps(diff()))
    run = subprocess.run([sys.executable, str(ROOT / "training/train_grpo_lora.py"),
                          "--bit", "diff", "--prompts-jsonl", str(src),
                          "--resume-lora-dir", str(tmp_path), "--output-dir", str(tmp_path),
                          "--max-wall-hours", "0.00000001"], timeout=10)
    assert run.returncode == -signal.SIGALRM


def test_clean_solutions_and_training_ranges():
    from training.mine_phase2_failures import solution_text
    from training.workflow_pool import prompt
    from verifier.diff_sandbox import DiffTask, apply_patch

    for bit in ("rust", "go_mf"):
        row = next(generated(bit))
        answer = reference(row)
        assert solution_text(bit, row, "<think>draft</think>\n" + answer).strip() == answer.strip()
        assert row["test_code"] not in str(prompt(bit, row))
    for row in generated("diff"):
        assert apply_patch(DiffTask.from_dict(row), reference(row))[1].patch_applied
