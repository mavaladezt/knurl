"""Regression checks for Cpp-R2 selection, sampling, and verification."""

import json
import shutil
from argparse import Namespace
from collections import Counter

import pytest

from data import build_cpp_r2_selfdistill as cpp

_HAS_CPP_BUNDLE = (cpp.ROOT / "dist/knurl_cpp_v1_bundle.tar.gz").is_file()
_NEED_CPP_BUNDLE = pytest.mark.skipif(
    not _HAS_CPP_BUNDLE,
    reason="requires local training bundle dist/knurl_cpp_v1_bundle.tar.gz",
)

TASK = cpp.Task(
    "example",
    "Write int answer().",
    "int answer(){return 42;}",
    "assert(answer()==42);",
)
GOOD = TASK.row("example")["messages"][-1]["content"]


@_NEED_CPP_BUNDLE
def test_replay_and_holdout():
    replay = cpp.replay()
    assert len(replay) == 640 and all(map(cpp.eligible, replay))
    assert max(Counter(map(cpp.skeleton, replay)).values()) <= 11
    assert max(Counter(r["family_id"] for r in replay).values()) <= 28
    pool, hard, val = cpp.catalog()
    assert len({t.key for t in pool + hard + val}) == 1000
    assert not {t.family for t in val}.intersection(r["family_id"] for r in replay)


def test_resume_and_repair(tmp_path, monkeypatch):
    args = Namespace(out=tmp_path / "cache.jsonl", limit=1, base_url="mock", workers=1)
    args.out.write_bytes(b'{"partial":')
    calls = []

    def respond(url, payload=None):
        if url.endswith("/models"):
            return {"data": [{"id": cpp.MODEL}]}
        assert payload["temperature"] == 0.7 and payload["top_p"] == 0.95
        messages = payload["messages"]
        assert TASK.tests not in str(messages)
        calls.append(len(messages))
        content = GOOD if len(messages) == 4 else "malformed"
        return {"choices": [{"message": {"content": content}}]}

    monkeypatch.setattr(cpp, "request_json", respond)
    monkeypatch.setattr(
        cpp, "verify", lambda header, tests: None if header == TASK.header else "wrong"
    )
    cpp.generate([TASK], args)
    cpp.generate([TASK], args)
    assert calls == [2, 4]
    record = cpp.read_cache(args.out)[TASK.key]
    assert record["repaired"] and record["answer"] == GOOD
    assert cpp.sample(TASK, "mock", cpp.MODEL)["attempts"] == 1
    with pytest.raises(ValueError, match="160"):
        cpp.verified_rows([TASK], args.out, 1)


def test_first_pass(monkeypatch):
    monkeypatch.setattr(
        cpp, "request_json", lambda *args: {"choices": [{"message": {"content": GOOD}}]}
    )
    monkeypatch.setattr(cpp, "verify", lambda *args: None)
    record = cpp.sample(TASK, "mock", cpp.MODEL)
    assert record["attempts"] == 1 and not record["repaired"]


@pytest.mark.skipif(not shutil.which("clang++"), reason="requires Clang")
def test_real_verifier():
    assert cpp.candidate_error(TASK, GOOD) is None
    assert cpp.candidate_error(TASK, GOOD.replace("42", "0"))
    assert cpp.candidate_error(TASK, GOOD.replace("42", "undefined_symbol"))
    assert cpp.candidate_error(TASK, GOOD.replace("42", "42 /* Exercism */"))
    overflow = "int answer(){volatile int n=2147483647; return n+1;}"
    assert "runtime error" in cpp.verify(overflow, "answer();")


def test_revalidate_cached_answers(monkeypatch, tmp_path):
    pool = [cpp.Task("example", str(i), TASK.header, TASK.tests) for i in range(450)]
    path = tmp_path / "cache.jsonl"
    with path.open("w") as stream:
        for index, task in enumerate(pool):
            record = {
                "key": task.key,
                "model": cpp.MODEL if index else "other",
                "attempts": 4,
                "repaired": False,
                "answer": GOOD if index != 1 else GOOD.replace("42", "0"),
            }
            print(json.dumps(record), file=stream)
    monkeypatch.setattr(cpp, "verify", lambda header, tests: header != TASK.header)
    rows = cpp.verified_rows(pool, path, 2)
    assert len(rows) == 448
    assert all(row["messages"][-1]["content"] == GOOD for row in rows)
    assert all(row["messages"][1]["content"] not in {"0", "1"} for row in rows)


def test_sampling_exhausted(monkeypatch):
    calls = []

    def respond(url, payload):
        calls.append(len(payload["messages"]))
        return {"choices": [{"message": {"content": "bad"}}]}

    monkeypatch.setattr(cpp, "request_json", respond)
    result = cpp.sample(TASK, "mock", cpp.MODEL)
    assert result["answer"] is None and result["attempts"] == 2
    assert calls == [2, 4, 2]


@_NEED_CPP_BUNDLE
def test_verified_fallback(tmp_path, monkeypatch):
    pool, hard, val = cpp.catalog()
    path = tmp_path / "cache.jsonl"
    monkeypatch.setattr(cpp, "verify", lambda *args: None)
    for passes in (159, 160):
        with path.open("w") as stream:
            for i, task in enumerate(pool):
                answer = task.row("stock")["messages"][-1]["content"] if i < passes else None
                record = dict(model=cpp.MODEL, key=task.key, attempts=i % 8 + 1,
                              answer=answer, repaired=False)
                print(json.dumps(record), file=stream)
        assert len(cpp.read_cache(path)) == len(pool)
        if passes < 160:
            with pytest.raises(ValueError, match="160"):
                cpp.verified_rows(pool, path, 2)
    rows = cpp.verified_rows(pool, path, 2)
    assert Counter(r["source"] for r in rows) == {"stock": 160, "authored_cleanroom_fallback": 288}
    assert {r["task_id"] for r in rows if r["source"] == "stock"} == {
        "cpp_r2_" + t.key for t in pool[:160]
    }
    cpp.assemble(tmp_path / "bundle.tar.gz", rows, hard, val, False)


def test_early_stop(tmp_path, monkeypatch):
    pool = cpp.catalog()[0]
    args = Namespace(out=tmp_path / "cache.jsonl", base_url="mock", limit=None,
                     workers=2, early_stop=True)
    monkeypatch.setattr(cpp, "request_json", lambda url: {"data": [{"id": cpp.MODEL}]})
    monkeypatch.setattr(cpp, "sample", lambda t, url, model: dict(
        key=t.key, family=t.family, model=model, attempts=1, answer=GOOD
    ))
    cpp.generate(pool, args)
    cpp.generate(pool, args)
    assert set(cpp.read_cache(args.out)) == {t.key for t in pool[:478]}
