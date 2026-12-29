"""End-to-end Tier B generation and adversarial verification checks."""

import json
import re
import shutil
from collections import Counter
from types import SimpleNamespace

import pytest

from data import build_diff_r3_polish as diff
from data import build_reviewer_r3_polish as reviewer
from data import build_rust_r3_polish as rust
from data import build_sql_v6_polish as sql
from data.tier_b import common
from verifier.diff_sandbox import apply_patch, parse_patch


from pathlib import Path

_DIST = Path(__file__).resolve().parents[1] / "dist"
_R3_B_BUNDLES = (
    "knurl_rust_v3_r2_bundle.tar.gz",
    "knurl_diff_r2_bundle.tar.gz",
    "knurl_reviewer_r2_bundle.tar.gz",
    "knurl_sql_v5_r2_bundle.tar.gz",
)


@pytest.mark.skipif(
    not all((_DIST / name).is_file() for name in _R3_B_BUNDLES),
    reason="requires local R2 training bundles in dist/",
)
@pytest.mark.parametrize(
    "builder,kind,size,new,held",
    [
        (rust, "rust", 1200, 540, 58),
        (diff, "diff", 1000, 500, 64),
        (reviewer, "reviewer", 1000, 800, 100),
        (sql, "sql", 1200, 720, 77),
    ],
)
def test_round_trip(tmp_path, builder, kind, size, new, held):
    strict = builder is rust and all(shutil.which(tool) for tool in ("cargo", "rustc"))
    splits = builder.build(strict)
    path = tmp_path / f"{kind}.tar.gz"
    common.publish(path, kind, splits, strict)
    assert common.load_bundle(path) == tuple(splits)
    prompts = [
        common.digest(r["messages"][1]["content"]) for split in splits for r in split
    ]
    assert len(prompts) == len(set(prompts))
    for rows, total, count in zip(splits, [size, 128], [new, held]):
        assert len(rows) == total
        fresh = [r for r in rows if r["source"] != "r2"]
        assert len(fresh) == count
        if kind == "rust":
            assert all(
                "unsafe" not in r["messages"][-1]["content"]
                and ".unwrap()" not in r["messages"][-1]["content"]
                for r in fresh
            )
            assert len({r["family"] for r in fresh}) >= (30 if total == size else 4)
        if kind == "reviewer":
            labels = [
                json.loads(common.strip_fences(r["messages"][-1]["content"]))
                for r in rows
            ]
            assert Counter(r["verdict"] for r in labels) == {
                "approve": total // 2,
                "reject": total // 2,
            }
            for r in fresh:
                label = json.loads(common.strip_fences(r["messages"][-1]["content"]))
                patch = r["messages"][1]["content"].split("\nPatch\n")[1]
                assert patch.count("@@ -") >= 2
                added = set()
                for line in patch.splitlines():
                    if line.startswith("@@"):
                        pos = int(re.search(r"\+(\d+)", line)[1])
                    elif line.startswith("+") and not line.startswith("+++"):
                        added.add(pos)
                        pos += 1
                    elif line.startswith(" "):
                        pos += 1
                if label["verdict"] == "reject":
                    assert label["line"] in added
                else:
                    assert label["line"] is None and label["category"] == "clean"
        if kind == "diff":
            assert {r["lang"] for r in fresh} == set(diff.LANGS)
            for r in fresh:
                hunks = parse_patch(r["messages"][-1]["content"])
                assert 2 <= len(hunks) <= 3
                assert all(len(old) == len(new) == 1 for _, old, new in hunks)
        if kind == "sql":
            assert len({r["family"] for r in fresh}) >= (25 if total == size else 4)


@pytest.mark.parametrize("query", ["SELECT 1", "SELECT NULL", "SELECT 1 WHERE 0"])
def test_sql_rejects_degenerate_queries(query):
    domain = sql.DOMAINS[0]
    with pytest.raises(AssertionError):
        sql.verify(domain, sql.task(domain, 0)[0], query)


@pytest.mark.parametrize("language", diff.LANGS)
def test_nonunique_search_rejected(language):
    item, *_ = diff.generate(language, 1)
    patch = item["messages"][-1]["content"]
    source = (
        item["messages"][1]["content"].split("```" + language + "\n")[1].split("```")[0]
    )
    path, old, _ = parse_patch(patch)[0]
    task = SimpleNamespace(
        file_path=path, language=language, original_code=source + old[0] + "\n"
    )
    assert apply_patch(task, patch)[0] is None


def test_replay_excludes_blocked_field(monkeypatch):
    monkeypatch.setattr(common, "exclusions", lambda: {common.digest("blocked")})
    with pytest.raises(AssertionError):
        diff.sample([dict(task_id="blocked", messages=[])], 1)


def test_sql_chat_index_requires_fenced_answer():
    from data.generate_eval_sql_v2 import chat_index

    with pytest.raises(ValueError, match="Missing bundled SQL"):
        chat_index(
            [
                dict(
                    task_id="t",
                    family_id="report",
                    messages=[dict(role="assistant", content="SELECT 1")],
                )
            ]
        )


def test_go_fallback_catches_bad_invoice(monkeypatch):
    monkeypatch.setattr(diff.shutil, "which", lambda name: None)
    _, code, fn, tests = diff.generate("go", 0)
    with pytest.raises(AssertionError):
        diff.run("go", [(code.replace("x * 3", "x + 3"), fn, tests)], False)
