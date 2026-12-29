import json
from collections import Counter
from types import SimpleNamespace

import pytest

from pathlib import Path

from data import build_testgen_r2_selfdistill as r2

_NEED_TESTGEN_BUNDLE = pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "dist/knurl_testgen_v1_bundle.tar.gz").is_file(),
    reason="requires local training bundle dist/knurl_testgen_v1_bundle.tar.gz",
)


@pytest.fixture(scope="module")
def groups():
    return r2.catalog()


@_NEED_TESTGEN_BUNDLE
def test_dry_run(groups, tmp_path):
    out = tmp_path / "dry.tar.gz"
    args = SimpleNamespace(out=out, dry_run=True, cache=tmp_path / "empty")
    r2.assemble(groups, args)
    train, val = r2.load_bundle(out)
    assert Counter(r["source"] for r in train) == {
        "v1": 384, "hard": 192, "dry_run_reference": 384,
    }
    assert len(val) == 128
    assert len({r["family"] for r in val}) == 10
    replay = [r for r in train if r["source"] == "v1"]
    assert max(Counter(map(r2.skeleton, replay)).values()) <= 6
    assert max(Counter(r["family"] for r in replay).values()) <= 17
    args.dry_run = False
    with pytest.raises(ValueError, match="0/384"):
        r2.assemble(groups, args)


def test_cache_and_repair(groups, tmp_path, monkeypatch):
    first, second = groups["stock"][:2]
    calls = []

    def sample(url, messages):
        calls.append(messages)
        if len(calls) <= 2:
            return "weak"
        return "good"

    monkeypatch.setattr(r2, "sample", sample)
    monkeypatch.setattr(r2, "check", lambda t, raw: None if raw == "good" else {
        "role": "user", "content": "Surviving bugs: threshold",
    })
    args = SimpleNamespace(out=tmp_path / "cache.jsonl", limit=1, workers=1, base_url="")
    r2.generate([first, second], args)
    assert len(calls) == 3 and len(calls[-1]) == 4
    with args.out.open("a") as stream:
        stream.write('{"task_id":')
    r2.generate([first, second], args)
    assert len(calls) == 4
    a, b = map(json.loads, args.out.read_text().splitlines())
    assert a["repaired"] and not b["repaired"]
    assert a["task_id"] == first.task_id and b["task_id"] == second.task_id
    assert len(r2.row(first, a["answer"], "stock")["messages"]) == 3


def test_mutant_import_failure(groups):
    t = next(t for t in groups["val"] if t.task_id == "disk-0")
    # This point is on the disk boundary. One mutant excludes it.
    raw = """```python
from solution import disk

def test_edge():
    if disk([(5, -3)]) != 5:
        from solution import missing_symbol_xyz
    assert disk([(5, -3)]) == 5
```"""
    assert "import" in r2.check(t, raw)["content"]


def test_stock_request_and_live_gate(groups, monkeypatch):
    import io

    task = groups["stock"][0]
    raw = r2.answer(task)
    calls = []

    def respond(request, timeout):
        assert request.full_url == "http://127.0.0.1:8090/v1/chat/completions"
        payload = json.loads(request.data)
        assert payload["messages"] == r2.initial_messages(task)
        assert payload["temperature"] == 0.7 and payload["top_p"] == 0.95
        assert payload["model"] == r2.MODEL
        calls.append(payload)
        return io.BytesIO(json.dumps({
            "model": r2.MODEL, "choices": [{"message": {"content": raw}}],
        }).encode())

    monkeypatch.setattr(r2.urllib.request, "urlopen", respond)
    result = r2.distill(task, "http://127.0.0.1:8090/v1")
    assert len(calls) == 1
    assert result["answer"] == raw
    assert not result["repaired"]


@_NEED_TESTGEN_BUNDLE
def test_legacy_counts_and_stock_floor(groups, tmp_path, monkeypatch):
    args = SimpleNamespace(cache=tmp_path / "cache", out=tmp_path / "tests.tar.gz",
                           dry_run=False, workers=1)
    checked = []
    monkeypatch.setattr(r2, "verify", lambda pairs, workers: checked.extend(pairs))
    stock = groups["stock"]

    def populate(n):
        with args.cache.open("w") as stream:
            for i, t in enumerate(stock):
                item = dict(task_id=t.task_id, digest=r2.fingerprint(t), model=r2.MODEL,
                            attempts=i % 8 + 1, repaired=False,
                            answer=r2.answer(t) if i < n else None)
                print(json.dumps(item), file=stream)

    populate(139)
    with pytest.raises(ValueError, match="at least 140"):
        r2.assemble(groups, args)
    populate(140)
    r2.assemble(groups, args)
    train, val = r2.load_bundle(args.out)
    assert (len(train), len(val)) == (960, 128)
    assert sum(r["source"] == "stock" for r in train) == 140
    fill = [r for r in train if r["source"] == "authored_cleanroom_fallback"]
    assert len(fill) == 244
    assert {r["task_id"] for r in fill} <= {t.task_id for t in stock[140:]}
    assert len(checked) == 704


def test_balanced_early_stop(groups, tmp_path, monkeypatch):
    args = SimpleNamespace(out=tmp_path / "cache", workers=4, early_stop=True,
                           limit=None, base_url="local")
    tasks = groups["stock"]
    monkeypatch.setattr(r2, "distill", lambda t, url: dict(
        task_id=t.task_id, digest=r2.fingerprint(t), model=r2.MODEL,
        attempts=1, repaired=False, answer=r2.answer(t)))
    r2.generate(tasks, args)
    r2.generate(tasks, args)
    cache = r2.read_cache(args.out, tasks)
    counts = Counter(t.family_id for t in tasks if t.task_id in cache)
    assert len(cache) == 414
    assert set(counts.values()) == {10, 11}
