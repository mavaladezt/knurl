import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from data.generate_reviewer_v1 import FILTERS, FOLDS, MATCH, answer, examples
from eval.run_reviewer_eval import run
from training.build_reviewer_v1_bundle import audit, read, split_rows
from verifier.reviewer_sandbox import EXT, ReviewTask, metrics, verify_reviewer_candidate as grade


def task(bug):
    return ReviewTask("id", "family", "python", "a.py", "", "",
                      "reject" if bug else "approve", "logic_bug" if bug else "clean",
                      7 if bug else None, "Contract check.")


def review(bug=True, line=7, category="logic_bug"):
    return answer(bug, category, line, "The upper boundary is excluded.")["content"]


def test_scores():
    for line in (5, 7, 9):
        assert grade(task(True), review(line=line)).passed
    for line in (4, 10, None):
        result = grade(task(True), review(line=line))
        assert result.format_valid and not result.passed and not result.line_correct
    assert not grade(task(True), review(category="null_safety")).passed
    assert not grade(task(False), review(False).replace("null", "7")).passed
    assert not grade(task(False), review(False).replace("clean", "logic_bug")).passed
    assert grade(task(False), review(False)).passed


def test_confusion():
    pairs = [(task(b), grade(task(b), review(p))) for b, p in
             [(True, True), (True, False), (False, True), (False, True), (False, False)]]
    m = metrics(pairs)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 2, 1, 1)
    assert m["precision"] == 1/3 and m["recall"] == .5
    assert m["f1"] == .4 and m["false_positive_rate"] == 2/3


@pytest.mark.parametrize("raw", [
    "", "prefix" + review(), review() + "suffix", review() * 2, review()[8:-4],
    review().replace("reject", "maybe"), review().replace("logic_bug", "unknown"),
    review().replace("The upper boundary is excluded.", "  "),
    review().replace("{", '{"line": 7,'), review().replace("{", '{"extra": 1,'),
    review().replace("7", "true"), review().replace("7", "7.0"), review().replace("}", ",}"),
])
def test_format(raw):
    result = grade(task(True), raw)
    assert result.anti_cheat_triggered and not result.format_valid and not result.passed


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "data/train_reviewer_v1.jsonl").is_file(),
    reason="requires local dataset data/train_reviewer_v1.jsonl",
)
def test_catalog():
    train, val, held = read("train"), read("val"), read("eval")
    rows = train + val
    assert not any(audit(rows, held).values())
    assert not any(audit(train, val).values())
    with pytest.raises(ValueError):
        audit(train, [train[0]])
    for group, count in [(train, 100), (val, 6), (held, 6)]:
        assert Counter((r["language"], r["expected_verdict"]) for r in group) == {
            (lang, v): count for lang in EXT for v in ("approve", "reject")}
    assert sum(len(r["messages"]) == 5 for r in train) == 200
    for row in rows:
        t = ReviewTask.from_dict(row)
        messages = row["messages"]
        assert grade(t, messages[-1]["content"]).passed
        if len(messages) == 5:
            assert messages[2]["weight"] == 0
            assert not grade(t, messages[2]["content"]).verdict_correct


def test_python_witnesses():
    # Only execute trusted templates generated locally, never dataset or model text.
    witnesses = {op + "_" + key: [MATCH[key] if op in {"energy", "budget", "pairs", "charge"} else x] for key, _, _, x in FILTERS for op, *_ in FOLDS}
    for name, old, variants, category, *_ in examples("python", False):
        if category == "concurrency_race":
            continue
        ns = {}
        exec(old, ns)
        x = witnesses.get(name)
        ref = ns[name](x)
        for bad, (src, hint) in enumerate(variants):
            assert 1 <= hint <= len(src.splitlines())
            exec(src, ns)
            if bad and x is None:
                with pytest.raises(TypeError):
                    ns[name](x)
            else:
                assert (ns[name](x) != ref) == bool(bad)


def test_endpoint():
    tasks = [ReviewTask.from_dict(r) for r in read("eval")]
    replies = iter([content for t in tasks for content in (
        "invalid", answer(t.expected_verdict == "reject", t.expected_category,
                          t.bug_line_hint, t.explanation)["content"])])
    def respond(request):
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(200, json={"choices": [{"message": {"content": next(replies)}}],
                                         "timings": {"predicted_per_second": 17}})
    args = SimpleNamespace(base_url="http://localhost/v1", model="mock", api_key="local",
                           temperature=0, max_tokens=512, repair2=True)
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        report = run(client, tasks, args)
    assert report["scored"] == 60 and report["infra_errors"] == 0
    assert report["full_pass@1"] == 0 and report["repair@2"] == 1
    assert report["tok_per_s"] == 17
