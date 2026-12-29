import json
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from data import build_jvm_r2_selfdistill as builder
from jvm_r2_lib.stock import cached, clean, sample
from jvm_r2_lib.spec import Task

from pathlib import Path

MODEL = "Qwen3.5-9B-Q8_0"
_NEED_JVM_BUNDLE = pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "dist/knurl_jvm_v1_bundle.tar.gz").is_file(),
    reason="requires local training bundle dist/knurl_jvm_v1_bundle.tar.gz",
)


@pytest.fixture(scope="module")
def catalog():
    return builder.catalog()


@_NEED_JVM_BUNDLE
def test_replay_caps():
    rows = builder.replay()
    assert len(rows) == len(set(map(builder.prompt, rows))) == 640
    assert max(Counter(map(builder.skeleton, rows)).values()) <= 11
    assert max(Counter(r["family"] for r in rows).values()) <= 28
    assert all(map(clean, rows))


def test_catalog(catalog):
    stock, hard, val = catalog
    assert (len(stock), len(hard), len(val)) == (720, 192, 128)
    assert Counter(t.lang for t in stock) == {"java": 360, "kotlin": 360}
    assert len(set(t.family for t in stock)) == 40
    assert not set(t.family for t in val).intersection(t.family for t in stock+hard)
    assert all(t.solution != t.broken for t in stock)


def test_context_and_contamination(catalog):
    t = catalog[0][0]
    row = t.row("stock")
    row["messages"][0]["content"] = "ExErCiSm"
    assert not clean(row)
    assert not clean(t.row("stock", "a"*12288))


@pytest.mark.parametrize("passes_on,requests", [(1, 1), (2, 2), (3, 3), (4, 3)])
def test_sample_and_repair(catalog, passes_on, requests):
    task = catalog[0][0]
    calls = []

    def complete(messages):
        calls.append(messages)
        return f"candidate{len(calls)}"

    def verify(answer):
        ok = len(calls) >= passes_on
        return SimpleNamespace(format_valid=True, anti_cheat_triggered=False,
                               compile_pass=ok, tests_pass=ok, strict_clean=ok,
                               check_stderr="bad type", extracted_code=task.solution)

    with patch.object(Task, "verify", side_effect=verify):
        result = sample(task, MODEL, complete)
    assert len(calls) == requests
    assert result["repaired"] == (passes_on == 2)
    assert bool(result["answer"]) == (passes_on <= 3)
    assert result["samples"] == (1 if requests <= 2 else 2)
    if requests >= 2:
        assert len(calls[1]) == 4 and "bad type" in calls[1][-1]["content"]
        assert "bad type" not in str(result)


def test_resume_ignores_stale_and_torn_records(tmp_path, catalog):
    tasks = catalog[0][:2]
    path = tmp_path/"cache.jsonl"
    records = [dict(task_id=t.key, digest=t.digest, samples=4, answer="ok", model=MODEL)
               for t in tasks]
    records[1]["digest"] = "old"
    path.write_text("".join(json.dumps(r)+"\n" for r in records)+'{"task_id":')
    assert list(cached(path, tasks, resume=True)) == [tasks[0].key]
    assert path.read_bytes().endswith(b"\n")


@_NEED_JVM_BUNDLE
def test_release_requires_stock(tmp_path, catalog):
    args = SimpleNamespace(out=tmp_path/"release.tar.gz", dry_run=False, cache=tmp_path/"missing")
    with pytest.raises(ValueError, match="200"):
        builder.assemble(args, *catalog)
    assert not args.out.exists()


def stock_record(t, success, samples=2):
    return dict(task_id=t.key, digest=t.digest, model=MODEL, samples=samples, repaired=False,
                answer=t.row("stock")["messages"][-1]["content"] if success else None)


def test_cache_budget_and_alias(tmp_path, catalog):
    tasks = catalog[0][:11]
    rows = [stock_record(t, True, n) for n, t in enumerate(tasks)]
    rows[-1].update(model="wrong", samples=2)
    path = tmp_path/"cache"
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))
    assert set(cached(path, tasks)) == {t.key for t in tasks[1:9]}


@_NEED_JVM_BUNDLE
def test_floor_and_fallback(tmp_path, catalog):
    tasks = catalog[0]
    args = SimpleNamespace(out=tmp_path/"release.tar.gz", dry_run=False,
                           cache=tmp_path/"cache", workers=1)
    wins = {t.key for t in tasks[:180] if t.lang == "java"}
    wins.update(t.key for t in tasks[:220] if t.lang == "kotlin")
    assert len(wins) == 200
    args.cache.write_text("".join(json.dumps(stock_record(t, t.key in wins))+"\n" for t in tasks))
    with patch.object(builder, "verify_all") as verify:
        builder.assemble(args, *catalog)
    checked = {t.key for t, _ in verify.call_args.args[0]}
    train, val = builder.load_bundle(args.out)
    rows = [r for r in train if r["source"] in ("stock", "authored_cleanroom_fallback")]
    assert Counter(r["lang"] for r in rows) == {"java": 224, "kotlin": 224}
    assert {r["task_id"] for r in rows if r["source"] == "stock"} == wins
    assert all(r["task_id"] in checked for r in rows)
    assert not {r["task_id"] for r in rows} & {r["task_id"] for r in val}
    lines = args.cache.read_text().splitlines()
    args.cache.write_text("\n".join(lines[:220]))
    with pytest.raises(ValueError, match="224"):
        builder.assemble(args, *catalog)
    args.cache.write_text("\n".join(lines[1:]))
    with pytest.raises(ValueError, match="200"):
        builder.assemble(args, *catalog)


def test_early_stop(tmp_path, catalog):
    from jvm_r2_lib import stock

    tasks = catalog[0]
    args = SimpleNamespace(out=None, cache=tmp_path/"cache", workers=4,
                           early_stop=True, limit=None, base_url="local")
    args.cache.write_text("".join(json.dumps(stock_record(t, True))+"\n" for t in tasks[:477]))
    with patch.object(stock, "request", return_value={"data": [{"id": MODEL}]}), \
         patch.object(stock, "sample", side_effect=lambda t, *_: stock_record(t, True)) as sample:
        stock.generate(tasks, args)
    assert sample.call_count == 1
    assert len(cached(args.cache, tasks)) == 478
