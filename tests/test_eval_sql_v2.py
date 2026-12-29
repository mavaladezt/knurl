"""Replay the exact published repairs and exercise isolation failures."""

import json
from collections import Counter

import pytest

from data import generate_eval_sql_v2 as suite


@pytest.fixture(scope="module")
def tasks():
    return suite.generate()


def test_published_suite(tasks):
    suite.verify(tasks)
    suite.audit(tasks)
    rows = [json.loads(line) for line in suite.OUTPUT.read_text().splitlines()]
    assert rows == [t.to_dict() for t in tasks]
    prior = [
        json.loads(line)
        for line in (suite.DATA / "eval_sql_v1.jsonl").read_text().splitlines()
    ]
    assert Counter(row["category"] for row in rows) == {
        row["category"]: 30 for row in prior
    }
    assert len({suite.skeleton(t.reference_solution) for t in tasks}) == 180
    for row in rows:
        assert row.keys() == prior[0].keys()
        task = suite.SqlTask.from_dict(row)
        assert task.compiler_error and task.extra_cases
        assert task.broken_code in suite.build_sql_initial_messages(task)[-1]["content"]
        for case in task.extra_cases:
            assert case["setup_sql"] != task.setup_sql
            assert case["expected_rows"] != task.expected_rows


@pytest.mark.parametrize(
    "label",
    [
        "task_id",
        "family_id",
        "base_family",
        "prompt_hash",
        "sql_hash",
        "skeleton",
        "table",
        "schema",
    ],
)
def test_overlap_rejected(tasks, label):
    target, source = tasks[0], tasks[-1]
    changes = {
        "task_id": {"task_id": target.task_id},
        "family_id": {"family_id": "sql_train_" + target.error_code},
        "base_family": {"error_code": target.error_code.rsplit("_", 1)[0] + "_99"},
        "prompt_hash": {"description": target.description.upper()},
        "sql_hash": {"broken_code": target.reference_solution},
        "skeleton": {
            "reference_solution": target.reference_solution.replace(
                "loomcards", "unseen"
            )
        },
        "table": {"setup_sql": source.setup_sql.replace("sundials", "LOOMCARDS")},
        "schema": {
            "setup_sql": target.setup_sql.replace("loomcards", "unseen").replace(
                "solo", "other"
            )
        },
    }
    new = suite.index([target.to_dict()])
    prior = suite.index([dict(source.to_dict(), **changes[label])])
    assert new[label] & prior[label]
    with pytest.raises(ValueError, match=label):
        suite.reject_overlap(new, {label: prior[label]}, "fixture")


def test_missing_summary_family_fails_closed(tasks, tmp_path):
    summary = json.loads((suite.DATA / "sql_v2_summary.json").read_text())
    summary["train_by_family"].popitem()
    (tmp_path / "sql_v2_summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="family summary"):
        suite.audit(tasks, tmp_path)
