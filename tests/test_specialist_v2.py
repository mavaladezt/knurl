"""Regression checks for specialist data generation without a model or Go toolchain."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from data import generate_train_go_v2_extra as extra
from data.generate_train_py_v1 import build
from eval.run_py_eval import build_py_initial_messages
from training.build_lang_bundle import greenfield
from training.distill_local_rlvr import distill, language_for
from verifier.py_sandbox import PyTask, PyVerificationResult, verify_py_candidate


def test_python_distillation():
    lang = language_for("py")
    assert lang.verify is verify_py_candidate
    task = PyTask("sample", "natural_strict", "MYPY", "Type the function.",
                  "def f(): return 1", "assert f() == 1")
    assert lang.load(task.to_dict()) == task
    assert lang.prompt(task) == build_py_initial_messages(task)
    passed = PyVerificationResult(task.task_id, format_valid=True, compile_pass=True,
                                  tests_pass=True, lint_clean=True, extracted_code="def f() -> int: return 1")
    for flag in ("compile_pass", "tests_pass", "lint_clean"):
        assert not lang.passed(replace(passed, **{flag: False}))
    assert not lang.passed(replace(passed, anti_cheat_triggered=True))
    assert "F401" in lang.repair_message(replace(passed, lint_clean=False, lint_stderr="F401"))
    failed = replace(passed, compile_pass=False, tests_pass=False, check_stderr="missing annotation")
    results = iter([failed, passed])
    args = SimpleNamespace(lang="py", model="local", temps=[], max_samples=4)
    greedy, rows = distill(task.to_dict(), replace(lang, verify=lambda *_: next(results)),
                           args, lambda *_: "mock completion")
    assert not greedy and rows[0]["mode"] == "genuine_recovery"
    assert "mypy failed" in rows[0]["messages"][3]["content"]


def test_python_metric_contract():
    task = next(r for r in build() if r["task_id"] == "py_train_capacity_clamp")
    user = greenfield(task, "py")[1]["content"]
    assert "6 only for None" in user and "1 through 4" in user
    assert all(task[k].strip() not in user for k in ("test_code", "broken_code", "reference_solution"))
    assert greenfield(dict(task, source="exercism_python"), "py") is None


def test_extra_go_leakage():
    single, multi = extra.candidates()
    assert (len(single), len(multi)) == (260, 120)
    report = extra.audit(single, multi)
    assert report["overlaps"] == 0 and sum(report["eval_counts"].values()) == 87
    single[0]["family_id"] = extra.base.build_single_candidates()[0]["family_id"]
    with pytest.raises(SystemExit, match="overlap"):
        extra.audit(single, multi)


def test_python_v2_mix(tmp_path, monkeypatch):
    import json
    import tarfile

    from training import build_lang_bundle as bundle

    data = tmp_path / "data"
    data.mkdir()
    for suite in bundle.LOCKED["py_v2"]:
        name = f"eval_{suite}.jsonl"
        (data / name).symlink_to(bundle.ROOT / "data" / name)
    (tmp_path / "training").symlink_to(bundle.ROOT / "training")
    monkeypatch.setattr(bundle, "ROOT", tmp_path)

    def write(name, rows):
        (data / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))

    single = build()
    write("train_py_v1_single", single[:80])
    write("train_py_v1_multifile", build(True)[:20])
    write("train_py_exercism_v1", [single[80]])
    natural, replay = [], []
    for i, task in enumerate(single[100:112]):
        source = dict(task, category="natural_strict", reference_solution="",
                      family_id=f"expy_{i}", task_id=f"expy_{i}_natural", source="exercism_python")
        natural.append(source)
        replay.append(dict(task_id=source["task_id"], family_id=source["family_id"],
                           lang="py", mode="greedy_replay", category="natural_strict",
                           messages=bundle.prompt(source, "py") + [
                               {"role": "assistant", "content": bundle.answer(task, "py")}]))
    write("train_py_exercism_natural_strict_v1", natural)
    write("rlvr_py_exercism_natural_strict_14b", replay)
    bundle.build("py_v2", long_context_ratio=0)
    with tarfile.open(tmp_path / "dist/knurl_py_v2_bundle.tar.gz") as archive:
        train, val = ([json.loads(line) for line in archive.extractfile(f"py_v2_{split}.jsonl")]
                      for split in ("train", "val"))
    assert not {r["family_id"] for r in train}.intersection(r["family_id"] for r in val)
    assert len(val) == len({r["task_id"] for r in val})
    assert .25 <= sum(r["category"] == "natural_strict" for r in train) / len(train) <= .35
    assert .15 <= sum(r["mode"] == "greenfield" for r in train) / len(train) <= .21
    assert all(r["mode"] == "greedy_replay" for r in train + val if r["category"] == "natural_strict")
