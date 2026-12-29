import json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from data import build_zig_r2_selfdistill as builder

MODEL = "Qwen3.5-9B-Q8_0.gguf"
_NEED_ZIG_BUNDLE = pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "dist/knurl_zig_v1_bundle.tar.gz").is_file(),
    reason="requires local training bundle dist/knurl_zig_v1_bundle.tar.gz",
)


@_NEED_ZIG_BUNDLE
def test_catalog_and_dry_run(tmp_path):
    groups = builder.catalog()
    assert [len(g) for g in groups] == [552, 144, 128]
    assert [len({t.family for t in g}) for g in groups] == [46, 16, 10]
    for group in groups:
        for t in group:
            assert len(set(re.findall(r"@as\(u64, (\d+)\)", t.tests))) >= 2
    out = tmp_path / "test.tar.gz"
    args = SimpleNamespace(out=out, dry_run=True, workers=1, cache=tmp_path / "none")
    builder.assemble(args, *groups)
    train, val = builder.audit.load_bundle(out)
    assert Counter(r["source"] for r in train) == {
        "replay": 384,
        "dry_run_reference": 432,
        "hard": 144,
    }
    assert len(val) == 128
    assert all(builder.clean(r["messages"]) for r in train + val)
    assert len({r["task_id"] for r in train + val}) == 1088
    args.dry_run = False
    with pytest.raises(ValueError, match="220"):
        builder.assemble(args, *groups)


@pytest.mark.parametrize(
    "success,calls,repaired",
    [(1, 1, False), (2, 2, True), (3, 3, False), (4, 3, False)],
)
def test_sampling(monkeypatch, success, calls, repaired):
    task = builder.catalog()[0][0]
    requests = []

    def request(url, payload):
        assert payload["temperature"] == 0.7 and payload["top_p"] == 0.95
        requests.append(payload["messages"])
        code = "good" if len(requests) == success else "bad"
        return {"choices": [{"message": {"content": builder.fenced(code)}}]}

    monkeypatch.setattr(builder, "request", request)
    monkeypatch.setattr(
        builder,
        "verify",
        lambda t, c: (c, "") if c.strip() == "good" else (None, "zig test failed"),
    )
    record = builder.sample(task, "local", MODEL)
    assert len(requests) == calls
    assert record["repaired"] == repaired
    assert bool(record["code"]) == (success <= calls)
    if calls >= 2:
        assert [m["role"] for m in requests[1]] == [
            "system",
            "user",
            "assistant",
            "user",
        ]
        assert "zig test failed" in requests[1][-1]["content"]


def test_cache_resume(monkeypatch, tmp_path):
    tasks = builder.catalog()[0][:2]
    args = SimpleNamespace(
        base_url="local", out=tmp_path / "data.jsonl", limit=1, workers=1
    )
    monkeypatch.setattr(builder, "request", lambda url: {"data": [{"id": MODEL}]})

    def sample(t, url, model):
        return {
            "model": model,
            "task_id": t.key,
            "code": t.code,
            "fingerprint": builder.fingerprint(t),
            "samples": 4,
            "repaired": False,
            "zig": "0.14.0",
        }

    monkeypatch.setattr(builder, "sample", sample)
    builder.generate(args, tasks)
    with args.out.open("a") as f:
        f.write('{"incomplete"')
    builder.generate(args, tasks)
    assert [
        json.loads(line)["task_id"] for line in args.out.read_text().splitlines()
    ] == [t.key for t in tasks]


@_NEED_ZIG_BUNDLE
def test_verified_fallback(tmp_path, monkeypatch):
    stock, hard, val = builder.catalog()
    args = SimpleNamespace(out=tmp_path / "bundle.tar.gz", dry_run=False, workers=2,
                           cache=tmp_path / "cache.jsonl")
    monkeypatch.setattr(builder, "verify", lambda task, code, *args: (code, ""))
    for passes in (219, 220):
        with args.cache.open("w") as stream:
            for i, task in enumerate(stock):
                record = dict(model=MODEL, zig="0.14.0", task_id=task.key,
                              fingerprint=builder.fingerprint(task), samples=i % 8 + 1,
                              code=task.code if i < passes else None, repaired=False)
                print(json.dumps(record), file=stream)
        assert len(builder.cached(args.cache, {t.key: t for t in stock})) == len(stock)
        if passes < 220:
            with pytest.raises(ValueError, match="220"):
                builder.assemble(args, stock, hard, val)
    builder.assemble(args, stock, hard, val)
    train, _ = builder.audit.load_bundle(args.out)
    assert {r["task_id"] for r in train if r["source"] == "stock"} == {t.key for t in stock[:220]}
    fallback = [r for r in train if r["source"] == "authored_cleanroom_fallback"]
    assert len(fallback) == 212
    assert {r["task_id"] for r in fallback} <= {t.key for t in stock[220:]}


def test_early_stop(tmp_path, monkeypatch):
    tasks = builder.catalog()[0]
    args = SimpleNamespace(out=tmp_path / "cache.jsonl", base_url="mock", limit=None,
                           workers=2, early_stop=True)
    monkeypatch.setattr(builder, "request", lambda url: {"data": [{"id": MODEL}]})
    monkeypatch.setattr(builder, "sample", lambda t, url, model: dict(
        task_id=t.key, model=model, samples=1, zig="0.14.0",
        fingerprint=builder.fingerprint(t), code=t.code
    ))
    builder.generate(args, tasks)
    builder.generate(args, tasks)
    assert set(builder.cached(args.out, {t.key: t for t in tasks})) == {t.key for t in tasks[:462]}
