"""Replay the emitted training messages independently of generator validation."""

import json
import re
import sqlite3
from contextlib import closing
from copy import deepcopy

import pytest

from data import generate_train_sql_v3_wide as wide


@pytest.fixture(scope="module")
def rows():
    return wide.generate()


def test_reproducible_and_unique(rows):
    assert len(rows) >= 600
    assert rows == wide.generate()
    assert len({r["task_id"] for r in rows}) == len(rows)
    assert len({r["messages"][1]["content"] for r in rows}) == len(rows)
    assert len({r["db_domain"] for r in rows}) == len(wide.DOMAINS) == 12
    assert len({r["family_id"] for r in rows}) >= 25
    assert all(r["difficulty"] and r["category"] for r in rows)


@pytest.mark.parametrize("domain", wide.DOMAINS, ids=lambda d: d.name)
def test_live_schema_and_answers(domain, rows):
    with closing(sqlite3.connect(":memory:")) as db:
        ddl = wide.build_db(db, domain)
        tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        assert 4 <= len(tables) <= 6
        columns = []
        references = set()
        for table in tables:
            columns.extend(r[1] for r in db.execute(f"PRAGMA table_info({table})"))
            references.update(r[2] for r in db.execute(f"PRAGMA foreign_key_list({table})"))
            assert 20 <= db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] <= 60
        assert len(references) >= 3
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        assert 25 <= len(columns) <= 45
        assert ddl.count("e.g.") == len(columns)
        assert set(" ()%-") <= set("".join(columns))

        answers = []
        for row in rows:
            if row["db_domain"] != domain.name:
                continue
            messages = row["messages"]
            assert [m["role"] for m in messages] == ["system", "user", "assistant"]
            schema, question = messages[1]["content"].split("\n\nQuestion: ")
            assert question and schema.endswith(ddl)
            if not answers:
                with closing(sqlite3.connect(":memory:")) as empty:
                    empty.executescript(schema)
            sql = re.fullmatch(r"```sql\n([^;]+;)\n```", messages[2]["content"]).group(1)
            answers.append(sql)
            cursor = db.execute(sql)
            results = cursor.fetchall()
            assert results and results == db.execute(sql).fetchall()
            family = row["family_id"]
            widths = {"best": 1, "above_threshold": 1, "global_mean": 1, "missing": 1, "roster": 3}
            assert len(cursor.description) == widths.get(family, 2)
            if family == "fraction":
                assert any(0 < v < 1 for _, v in results if v is not None)
            if family in {"coverage", "severity", "class_count"}:
                assert len(results) == 24
                assert any(v == 0 for _, v in results)
                assert any(v > 0 for _, v in results)
        for join in ("INNER JOIN", "LEFT JOIN"):
            assert {1, 2, 3} <= {sql.count(join) for sql in answers}
        for token in ('"', '`', "NULLIF(", "RANK(", "ROW_NUMBER(", "LAG(", "WITH ",
                      "HAVING ", "CASE WHEN", "COALESCE(", "LIMIT ", "NOT EXISTS"):
            assert any(token in sql for sql in answers)


def test_exclusions_fail_closed(rows):
    blocked = wide.exclusions()
    for version in (1, 2):
        with (wide.DATA / f"eval_sql_v{version}.jsonl").open() as source:
            example = json.loads(next(source))
        table = wide.TABLE.search(example["setup_sql"]).group(1)
        bad = deepcopy(rows[0])
        bad["messages"][1]["content"] += f' CREATE TABLE "{table.upper()}" (id INTEGER)'
        with pytest.raises(ValueError, match="Contamination"):
            wide.check(bad, blocked)
        bad = deepcopy(rows[0])
        bad["messages"][2]["content"] = f"```sql\n{example['reference_solution']}\n```"
        with pytest.raises(ValueError, match="Contamination"):
            wide.check(bad, blocked)
    for name in wide.FORBIDDEN:
        with pytest.raises(ValueError, match="Contamination"):
            wide.check(dict(rows[0], db_domain=name.upper()), blocked)
