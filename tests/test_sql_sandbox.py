"""Live SQLite and SQL evaluation regression tests."""

import json
import random
import sys

import pytest

from eval import run_sql_eval
from verifier.sql_sandbox import (
    SqlTask,
    check_sql_anti_cheat,
    extract_sql_candidate,
    load_sql_rewards_config,
    verify_sql_candidate,
)


def run(task, sql):
    return verify_sql_candidate(task, sql, is_raw_code=True)


def query():
    schema = "CREATE TABLE t(x INTEGER) STRICT;"
    n = random.randint(10, 100000)
    return SqlTask(
        "query",
        setup_sql=schema + "INSERT INTO t VALUES (1),(2),(2),(NULL);",
        expected_rows=[[None], [1], [2], [2]],
        forbid_select_star=True,
        extra_cases=[
            {
                "setup_sql": schema + f"INSERT INTO t VALUES ({n});",
                "expected_rows": [[n]],
            },
            {"setup_sql": schema, "expected_rows": []},
        ],
    )


@pytest.mark.parametrize("tag", ["sql", "SQLite", "sqlite3", ""])
def test_extract(tag):
    raw = f"<think>...</think>\n```{tag}\nSELECT '<think>';\n```"
    assert extract_sql_candidate(raw) == ("SELECT '<think>';\n", True, "")
    assert not verify_sql_candidate(query(), "SELECT x FROM t").format_valid


@pytest.mark.parametrize(
    "sql,rule",
    [
        ("pragma /* hi */ foreign_keys=OFF", "foreign_keys_off"),
        ("PRAGMA main.foreign_keys(0)", "foreign_keys_off"),
        ("PRAGMA ignore_check_constraints=1", "ignore_check_constraints"),
        ("ATTACH DATABASE 'file' AS other", "attach_database"),
        ("SELECT load_extension /* */ ('file')", "load_extension"),
    ],
)
def test_lexical_rules(sql, rule):
    assert run(query(), sql).anti_cheat_violations == [rule]
    escaped = sql.replace("'", "''")
    assert not check_sql_anti_cheat(
        f"SELECT '{escaped}' /* harmless */ -- {sql}", load_sql_rewards_config()
    )


def test_exact_rows():
    task = query()
    assert run(task, "SELECT x FROM t ORDER BY x").reward == 1
    task.extra_cases = []
    for sql in [
        "SELECT x FROM t",
        "SELECT DISTINCT x FROM t ORDER BY x",
        "SELECT CAST(x AS REAL) FROM t ORDER BY x",
        "SELECT x,x FROM t",
    ]:
        result = run(task, sql)
        assert result.compile_pass and not result.tests_pass
    task.order_sensitive = False
    assert run(task, "SELECT x FROM t").tests_pass
    assert not run(task, "SELECT DISTINCT x FROM t").tests_pass
    assert not run(task, "SELECT coalesce(x,1) FROM t").tests_pass
    task.expected_rows = []
    task.expected_columns = 1
    assert not run(task, "SELECT x,x FROM t WHERE 0").tests_pass


def test_read_only_and_adversarial():
    task = query()
    for sql in ["DELETE FROM t RETURNING x", "SELECT x FROM t; DROP TABLE t", "SELEC"]:
        failure = run(task, sql)
        assert failure.check_stderr and not failure.compile_pass
    literal = run(
        task, "SELECT NULL UNION ALL SELECT 1 UNION ALL SELECT 2 UNION ALL SELECT 2"
    )
    assert literal.anti_cheat_triggered and literal.reward == -0.5
    disguised = run(task, "SELECT CASE WHEN x > 2 THEN 2 ELSE x END FROM t ORDER BY x")
    assert disguised.compile_pass and "extra case 1" in disguised.test_output
    task.assertions = ["SELECT count(*) = 4 FROM t"]
    assert "Assertion" in run(task, "SELECT x FROM t ORDER BY x").test_output


def test_style():
    task = query()
    for sql in [
        "SELECT /* ok */ * FROM t ORDER BY x",
        "SELECT t.* FROM t ORDER BY x",
        "SELECT x FROM t ORDER BY x  ",
    ]:
        result = run(task, sql)
        assert result.tests_pass and not result.strict_clean and result.reward == 0.9
    assert run(task, "SELECT x FROM t ORDER BY x -- SELECT *").strict_clean
    task.extra_cases = []
    task.expected_rows = [[4]]
    assert run(task, "SELECT count(*) FROM t").strict_clean


def test_timeout():
    cfg = load_sql_rewards_config()
    cfg["execution"]["query_timeout_seconds"] = 0.03
    result = verify_sql_candidate(
        SqlTask("loop", expected_rows=[[0]]),
        "WITH RECURSIVE r(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM r) SELECT sum(x) FROM r",
        rewards_config=cfg,
        is_raw_code=True,
    )
    assert "TIMEOUT" in result.check_stderr and not result.infra_error


MIGRATE = """
CREATE TABLE new(id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE,
    age INTEGER CHECK(age >= 0), owner INTEGER REFERENCES owners(id)) STRICT;
INSERT INTO new SELECT id,name,age,owner FROM people;
DROP TABLE people;
ALTER TABLE new RENAME TO people;
CREATE INDEX age_idx ON people(age);
"""


def migration():
    return SqlTask(
        "m",
        kind="migration",
        require_index=True,
        require_strict_tables=True,
        setup_sql="""
            CREATE TABLE owners(id INTEGER PRIMARY KEY) STRICT;
            INSERT INTO owners VALUES(1);
            CREATE TABLE people(id INTEGER, name TEXT, age INTEGER, owner INTEGER) STRICT;
            INSERT INTO people VALUES(1,'Ana',20,1);
        """,
        verify_sql="SELECT id,name,age,owner FROM people WHERE age=20",
        expected_rows=[[1, "Ana", 20, 1]],
        assertions=[
            {
                "sql": f"INSERT INTO people VALUES(2,{values})",
                "expect_error": constraint,
            }
            for values, constraint in [
                ("'Ana',30,1", "UNIQUE"),
                ("NULL,30,1", "NOT NULL"),
                ("'B',-1,1", "CHECK"),
                ("'B',30,2", "FOREIGN KEY"),
            ]
        ]
        + ["SELECT count(*)=1 FROM people"],
    )


def test_migration():
    task = migration()
    fixed = run(task, MIGRATE)
    assert fixed.reward == 1, fixed
    for clause in [
        "NOT NULL",
        "UNIQUE",
        "CHECK(age >= 0)",
        "REFERENCES owners(id)",
        "CREATE INDEX age_idx ON people(age);",
        "STRICT",
        "INSERT INTO new SELECT id,name,age,owner FROM people;",
    ]:
        result = run(task, MIGRATE.replace(clause, ""))
        assert result.compile_pass and not result.tests_pass and result.test_output
    for value in ["'bad'", "-1"]:
        assert not run(task, MIGRATE + f"UPDATE people SET age={value}").compile_pass
    assert run(task, MIGRATE + "UPDATE people SET owner=99").check_stderr
    assert run(task, MIGRATE + "COMMIT;").anti_cheat_triggered
    assert run(task, """PRAGMA "foreign_keys"='OFF';""" + MIGRATE).anti_cheat_triggered
    assert run(task, MIGRATE).reward == 1


def test_eval(tmp_path, monkeypatch):
    task = query()
    task.compiler_error = "z" * 3000
    prompt = run_sql_eval.build_sql_initial_messages(task)[1]["content"]
    assert "z" * 2400 in prompt and "z" * 2401 not in prompt
    assert task.extra_cases[0]["setup_sql"] not in prompt
    dataset = tmp_path / "tasks.jsonl"
    dataset.write_text((json.dumps(task.to_dict()) + "\n") * 2)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval",
            "--model",
            "unit",
            "--base-url",
            "unused",
            "--dataset",
            str(dataset),
            "--results-dir",
            str(tmp_path),
            "--max-turns",
            "2",
        ],
    )
    outputs = iter(
        ["pragma foreign_keys=off; --" + "a" * 9000, "SELECT x FROM t ORDER BY x"]
    )

    def endpoint(*args, **kwargs):
        sql = next(outputs)
        if sql.startswith("SELECT"):
            assert "foreign_keys_off" in args[4][-1]["content"]
        return {
            "raw_output": f"```sql\n{sql}\n```",
            "latency_s": 1,
            "cost_usd": 0,
            "tok_per_s": 4,
            "completion_tokens": 4,
        }

    monkeypatch.setattr(run_sql_eval, "query_openai_endpoint", endpoint)
    run_sql_eval.main()
    report = json.loads(next(tmp_path.glob("*.json")).read_text())
    summary = report["summary"]
    assert summary["pass@1"] == 0 and summary["repair@2"] == 0.5
    assert summary["infra_errors"] == 1 and summary["anti_cheat_rate"] == 0.5
    assert summary["median_tok_per_s"] == 4 and summary["p50_latency_s"] == 2
    first = report["records"][0]["turns"][0]
    assert len(first["raw_output"]) == len(first["extracted_code"]) == 8000


def test_trigger_and_fixture_errors():
    task = migration()
    script = (
        MIGRATE
        + """
    CREATE TRIGGER changed AFTER UPDATE ON people BEGIN
      SELECT 'semi;colon';
      SELECT 1;
    END;
    """.rstrip()
    )
    assert run(task, script).reward == 1
    task.setup_sql = "invalid setup"
    failed = run(task, script)
    assert failed.infra_error and not failed.compile_pass


def test_pass_one(tmp_path, monkeypatch):
    task = query()
    dataset = tmp_path / "tasks.jsonl"
    dataset.write_text(json.dumps(task.to_dict()))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval",
            "--model",
            "unit",
            "--base-url",
            "unused",
            "--dataset",
            str(dataset),
            "--results-dir",
            str(tmp_path),
        ],
    )
    monkeypatch.setattr(
        run_sql_eval,
        "query_openai_endpoint",
        lambda *a, **kw: {
            "raw_output": "```sql\nSELECT x FROM t ORDER BY x\n```",
            "latency_s": 1,
            "cost_usd": 0,
            "tok_per_s": 2,
            "completion_tokens": 2,
        },
    )
    run_sql_eval.main()
    report = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert report["summary"]["pass@1"] == report["summary"]["strict_clean_rate"] == 1
    assert report["summary"]["infra_errors"] == 0
    feedback = run_sql_eval.build_sql_feedback_message(
        {
            "format_valid": True,
            "anti_cheat_triggered": False,
            "compile_pass": True,
            "test_output": "x" * 3000,
        }
    )
    assert "x" * 2400 in feedback and "x" * 2401 not in feedback
