"""Unit and integration tests for Knurl's Step #3 training & GRPO reward pipeline."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from eval.run_baseline import build_messages
from training.grpo_reward import (
    ParallelRustRewardScorer,
    build_curriculum_rows,
    extract_completion_text,
)
from training.prepare_sft_data import (
    build_prompt_messages,
    cap_tasks_per_family,
    check_eval_leakage,
    extract_family_id,
    family_disjoint_split,
    format_grpo_record,
    format_sft_record,
    load_prompts_config,
    stratified_split,
)
from verifier.rust_sandbox import RustTask

HAS_CARGO = shutil.which("cargo") is not None or (Path.home() / ".cargo" / "bin" / "cargo").exists()

SAMPLE_TOML = """\
[package]
name = "knurl_task"
version = "0.1.0"
edition = "2021"
"""


def _make_sample_task(task_id: str = "train_sample_001", category: str = "ownership_borrow") -> RustTask:
    return RustTask(
        task_id=task_id,
        category=category,
        error_code="E0382",
        description="Use after move",
        cargo_toml=SAMPLE_TOML,
        broken_code="""\
pub fn greet_len(name: String) -> (String, usize) {
    let msg = format!("Hi, {name}!");
    let moved = msg;
    let n = msg.len();
    (moved, n)
}
""",
        test_code="""\
use knurl_task::greet_len;

#[test]
fn test_greet() {
    assert_eq!(greet_len("Knurl".to_string()), ("Hi, Knurl!".to_string(), 10));
}
""",
        compiler_error="error[E0382]: borrow of moved value: `msg`",
        reference_solution="""\
pub fn greet_len(name: String) -> (String, usize) {
    let msg = format!("Hi, {name}!");
    let n = msg.len();
    (msg, n)
}
""",
    )


def test_sft_and_grpo_prompt_matches_eval_harness_byte_for_byte():
    prompts_cfg = load_prompts_config()
    task = _make_sample_task()

    eval_msgs = build_messages(task, prompts_cfg, disable_thinking=False)
    train_msgs = build_prompt_messages(task, prompts_cfg)
    assert train_msgs == eval_msgs

    sft_rec = format_sft_record(task, prompts_cfg)
    assert sft_rec["messages"][:2] == eval_msgs
    assert sft_rec["messages"][2]["role"] == "assistant"
    assert sft_rec["messages"][2]["content"].startswith("```rust\n")
    assert sft_rec["messages"][2]["content"].endswith("\n```")

    grpo_rec = format_grpo_record(task, prompts_cfg)
    assert grpo_rec["prompt"] == eval_msgs
    assert grpo_rec["test_code"] == task.test_code


def test_stratified_split_and_curriculum():
    tasks = [
        _make_sample_task(f"t_hard_{i}", "hard_rust_patterns") for i in range(20)
    ] + [
        _make_sample_task(f"t_type_{i}", "type_ergonomics") for i in range(20)
    ]
    train_s, val_s = stratified_split(tasks, val_ratio=0.1, seed=42)
    assert len(train_s) == 36
    assert len(val_s) == 4
    assert {t.task_id for t in train_s}.isdisjoint({t.task_id for t in val_s})

    prompts_cfg = load_prompts_config()
    grpo_rows = [format_grpo_record(t, prompts_cfg) for t in train_s]
    weighted = build_curriculum_rows(grpo_rows, mode="hard_weighted", seed=42)
    hard_cnt = sum(1 for r in weighted if r["category"] == "hard_rust_patterns")
    type_cnt = sum(1 for r in weighted if r["category"] == "type_ergonomics")
    assert hard_cnt > type_cnt * 3  # 2.5x vs 0.5x


def test_family_disjoint_split_and_cap():
    tasks = []
    for fam in ("p_hrd_a", "p_hrd_b", "p_hrd_c", "p_hrd_d"):
        for i in range(10):
            tasks.append(_make_sample_task(f"{fam}_dom{i}", "hard_rust_patterns"))
    capped = cap_tasks_per_family(tasks, max_per_family=5, seed=42)
    assert len(capped) == 20
    sft_t, grpo_t = family_disjoint_split(capped, grpo_ratio=0.5, seed=42)
    assert len(sft_t) == 10 and len(grpo_t) == 10
    sft_fams = {extract_family_id(t) for t in sft_t}
    grpo_fams = {extract_family_id(t) for t in grpo_t}
    assert sft_fams.isdisjoint(grpo_fams)


def test_leakage_checker_detects_overlap(tmp_path: Path):
    task = _make_sample_task("overlap_001")
    eval_file = tmp_path / "eval_mock.jsonl"
    eval_file.write_text(json.dumps(task.to_dict()) + "\n", encoding="utf-8")

    audit = check_eval_leakage([task], [eval_file])
    assert audit["zero_leakage"] is False
    assert "overlap_001" in audit["id_overlaps"]


def test_extract_completion_text_formats():
    assert extract_completion_text("```rust\nfn a() {}\n```") == "```rust\nfn a() {}\n```"
    assert extract_completion_text([{"role": "assistant", "content": "hello"}]) == "hello"
    assert extract_completion_text({"role": "assistant", "content": "world"}) == "world"


def test_notebooks_are_valid_json_nbformat():
    repo_root = Path(__file__).resolve().parent.parent
    for nb_name in ("colab_sft_lora.ipynb", "colab_grpo_rust.ipynb", "colab_overnight_sft_grpo.ipynb"):
        nb_path = repo_root / "training" / nb_name
        assert nb_path.exists(), f"Missing notebook: {nb_path}"
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert data["nbformat"] == 4
        assert len(data["cells"]) >= 6


def test_export_cli_check_env_and_dry_run():
    repo_root = Path(__file__).resolve().parent.parent
    script = repo_root / "training" / "export_gguf_mlx.py"

    proc = subprocess.run([sys.executable, str(script), "--check-env"], capture_output=True, text=True, check=True)
    info = json.loads(proc.stdout)
    assert "convert_hf_to_gguf" in info and "mlx_lm" in info

    proc2 = subprocess.run(
        [
            sys.executable,
            str(script),
            "--skip-merge",
            "--merged-dir",
            "/tmp/fake_merged",
            "--gguf-dir",
            "/tmp/fake_gguf",
            "--mlx-dir",
            "/tmp/fake_mlx",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[dry-run]" in proc2.stdout
    assert "Q4_K_M" in proc2.stdout
    assert "mlx_lm.convert" in proc2.stdout


@pytest.mark.skipif(not HAS_CARGO, reason="cargo toolchain not installed on this host")
def test_parallel_rust_reward_scorer_end_to_end(tmp_path: Path):
    task = _make_sample_task()
    log_file = tmp_path / "grpo_log.jsonl"

    with ParallelRustRewardScorer(
        base_target_dir=tmp_path / "base_target",
        num_workers=2,
        run_clippy=True,
        log_path=log_file,
        verbose=False,
    ) as scorer:
        completions = [
            [{"role": "assistant", "content": f"```rust\n{task.reference_solution}\n```"}],
            f"```rust\n{task.broken_code}\n```",
            [{"role": "assistant", "content": "```rust\npub fn greet_len(_: String) -> (String, usize) { todo!() }\n```"}],
            "No code block here.",
        ]
        kwargs = {
            "task_id": [task.task_id] * 4,
            "category": [task.category] * 4,
            "error_code": [task.error_code] * 4,
            "cargo_toml": [task.cargo_toml] * 4,
            "broken_code": [task.broken_code] * 4,
            "test_code": [task.test_code] * 4,
            "compiler_error": [task.compiler_error] * 4,
        }
        rewards = scorer(prompts=[[]] * 4, completions=completions, **kwargs)

    from verifier.rust_sandbox import _build_cargo_env
    expected_good = (
        1.1
        if subprocess.run(
            ["cargo", "clippy", "--version"],
            cwd=tmp_path,
            env=_build_cargo_env(tmp_path / "base_target"),
            capture_output=True,
        ).returncode == 0
        else 1.0
    )
    assert rewards == pytest.approx([expected_good, 0.2, -1.0, 0.0])
    logged = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(logged) == 1
    assert logged[0]["pass_rate"] == pytest.approx(0.25)
    assert logged[0]["anti_cheat_rate"] == pytest.approx(0.25)
