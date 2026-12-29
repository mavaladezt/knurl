from dataclasses import replace

import pytest

from data.generate_rattle_v2_extra import (
    DATA, DIALECT, RattleTask, baseline, disjoint, fingerprints, read, row_for, tasks,
)
from training.build_rattle_v2_bundle import build
from verifier.rattle_sandbox import check_rattle_anti_cheat, extract_rattle_code


def test_extra_repairs():
    examples = tasks()
    rows = [row_for(t) for t in examples]
    held = [RattleTask.from_dict(r) for r in read(DATA / "eval_rattle_v1.jsonl")]
    assert len(held) == 50
    assert len(rows) == 420 and len({t.family for t in examples}) == 21
    assert sum(len(r["messages"]) == 5 for r in rows) == 105
    disjoint(fingerprints(rows), fingerprints(held))
    for task, row in zip(examples, rows, strict=True):
        messages = row["messages"]
        answer = extract_rattle_code(messages[-1]["content"], task.edit_target)
        assert answer == task.reference_code.strip()
        assert not check_rattle_anti_cheat(answer, task)[0]
        assert check_rattle_anti_cheat(DIALECT + answer, task)[0]
        assert check_rattle_anti_cheat("#[unconfined]\n" + answer, task)[0]
        if task.edit_target == "lib.rt":
            assert task.locked_snippets[0] in task.broken_code
            assert check_rattle_anti_cheat(answer.replace("ensures", "weakened"), task)[0]
        else:
            assert check_rattle_anti_cheat(answer.replace(task.locked_snippets[0], ""), task)[0]
        if len(messages) == 5:
            assert messages[2]["weight"] == 0
            assert messages[3]["content"].startswith("Verification failed")
    fake = replace(held[0], family="fresh", task_id="fresh",
                   broken_code="", reference_code=held[0].reference_code.replace("pub", "renamed"))
    with pytest.raises(ValueError, match="skeleton"):
        disjoint(fingerprints([fake]), fingerprints(held))


@pytest.mark.skipif(not (DATA / "rattle_v1_train.jsonl").exists(), reason="local v1 splits required")
def test_bundle_boundaries():
    base = baseline()
    extra = [row_for(t) for t in tasks()]
    train, val, report = build(extra, base)
    assert report["extra"]["verified"] is False
    assert not fingerprints(train) & fingerprints(val)
    assert not fingerprints(train + val) & fingerprints(base[2])
    extra[0]["messages"][-1]["content"] += DIALECT
    with pytest.raises(ValueError, match="invalid row"):
        build(extra, base)


def test_live_verification_gate(monkeypatch):
    from data import generate_rattle_v2_extra as generator
    from verifier.rattle_sandbox import RattleVerificationResult

    task = next(t for t in generator.examples(0) if t.category == generator.SPEC)

    def verify(task, code, *, threads):
        ok = code == task.reference_code
        return RattleVerificationResult(passed=ok, proved=ok, diagnostics="" if ok else "invalid bound")

    monkeypatch.setattr(generator, "verify_rattle_solution", verify)
    assert "invalid bound" in row_for(task, True)["messages"][3]["content"]
    monkeypatch.setattr(generator, "verify_rattle_solution",
                        lambda *a, **kw: RattleVerificationResult(infra_error="missing"))
    with pytest.raises(RuntimeError):
        row_for(task, True)
