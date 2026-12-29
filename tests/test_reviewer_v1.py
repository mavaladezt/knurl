"""Audit generated catalogs and exercise the trusted scenario templates."""
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations, product
from types import SimpleNamespace

import httpx
import pytest

from data.generate_reviewer_v1 import CASES, answer, eval_examples
from eval.run_reviewer_eval import run
from training.build_reviewer_v1_bundle import apply_diff, audit, base_family, read
from verifier.reviewer_sandbox import ReviewTask, initial_messages, verify_reviewer_candidate

LANGUAGES = {"python", "rust", "typescript", "go", "cpp"}


@pytest.fixture(scope="module")
def catalogs():
    from pathlib import Path
    if not (Path(__file__).resolve().parents[1] / "data/train_reviewer_v1.jsonl").is_file():
        pytest.skip("requires local dataset data/train_reviewer_v1.jsonl")
    return {split: read(split) for split in ("train", "val", "eval")}


def test_balance_and_grading(catalogs):
    for split, rows in catalogs.items():
        assert Counter((r["language"], r["expected_verdict"]) for r in rows) == {
            (lang, verdict): 100 if split == "train" else 6
            for lang in LANGUAGES for verdict in ("approve", "reject")
        }
        for row in rows:
            task = ReviewTask.from_dict(row)
            reply = answer(task.expected_verdict == "reject", task.expected_category,
                           task.bug_line_hint, task.explanation)
            assert verify_reviewer_candidate(task, reply["content"]).passed
            if split != "eval":
                assert row["messages"][-1] == reply
                assert row["messages"][:2] == initial_messages(task)
            else:
                assert "messages" not in row
            if task.bug_line_hint:
                # Full-file hunks make the post-patch line index unambiguous.
                lines = task.diff_text.splitlines()
                assert lines[2].startswith("@@ -1,")
                post = [line for line in lines[3:] if not line.startswith("-")]
                assert post[task.bug_line_hint - 1].startswith("+")


def test_no_leakage(catalogs):
    def hashes(rows):
        for row in rows:
            prompt = json.dumps(initial_messages(ReviewTask.from_dict(row)), sort_keys=True)
            for text in (prompt, row["diff_text"]):
                yield hashlib.sha256(text.encode()).digest()

    for a, b in combinations(catalogs.values(), 2):
        assert not any(audit(a, b).values())
        assert set(hashes(a)).isdisjoint(hashes(b))
        assert set(map(base_family, a)).isdisjoint(map(base_family, b))
    held = {r["bug_class"] for r in catalogs["eval"]}
    for split in ("train", "val"):
        assert held.isdisjoint(r["bug_class"] for r in catalogs[split])


def test_diverse_matched_refactors(catalogs):
    families = defaultdict(dict)
    patterns = defaultdict(set)
    for r in catalogs["eval"]:
        families[r["family_id"]][r["expected_verdict"]] = r
        if r["expected_verdict"] == "reject":
            patterns[r["bug_class"]].add(r["language"])
    assert len(patterns) >= 15
    assert all(len(langs) == 2 for langs in patterns.values())
    assert len({base_family(r) for r in catalogs["eval"]}) >= 15
    for pair in families.values():
        good, bad = pair["approve"], pair["reject"]
        assert good["context_code"] == bad["context_code"]
        assert good["bug_class"] == bad["bug_class"]
        assert len(good["diff_text"].splitlines()) == len(bad["diff_text"].splitlines())
        after = [apply_diff(r["context_code"], r["diff_text"]).splitlines() for r in (good, bad)]
        assert len(after[0]) == len(after[1])
        assert [i for i, (a, b) in enumerate(zip(*after), 1) if a != b] == [bad["bug_line_hint"]]
        edits = [s for s in good["diff_text"].splitlines()[3:] if s.startswith(("+", "-"))]
        assert len(edits) >= 3


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_reference_and_witness(case):
    # Execute only locally authored Python templates, never JSONL or model text.
    name, pattern, _, _, _, _, witness, _ = case
    _, before, variants, _, _, _, actual = next(
        row for row in eval_examples("python", all_cases=True) if row[0] == name)
    assert actual == pattern

    def function(src):
        namespace = {}
        exec(src, namespace)
        return namespace[name]

    original = function(before)
    clean, broken = (function(src) for src, _ in variants)
    assert clean(witness) == original(witness) != broken(witness)
    lengths = (2,) if name in {"bid_winner", "pack_cost", "wire_word", "invoice"} else (
        (1,) if name in {"permissions", "clock_face"} else range(4))
    for length in lengths:
        for xs in product((1, 2, 3, 10, 11, 12, 50, 80, 99, 100), repeat=length):
            if name == "dedup":
                xs = sorted(xs)
            assert clean(xs) == original(xs)


def test_eval_runner(catalogs):
    tasks = [ReviewTask.from_dict(row) for row in catalogs["eval"]]
    replies = iter(answer(t.expected_verdict == "reject", t.expected_category,
                          t.bug_line_hint, t.explanation)["content"] for t in tasks)

    def respond(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": next(replies)}}]})

    args = SimpleNamespace(base_url="http://localhost/v1", model="mock", api_key="local",
                           temperature=0, max_tokens=512, repair2=False)
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        report = run(client, tasks, args)
    assert report["scored"] == 60 and report["infra_errors"] == 0
    assert report["full_pass@1"] == 1
