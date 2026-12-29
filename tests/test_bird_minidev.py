"""BIRD Mini-Dev one-turn execution-error repair tests."""

import json
import sqlite3
import sys

import httpx
import pytest

from eval import run_bird_minidev as bird

GOLD = "SELECT name FROM people WHERE id = 7319"
RIGHT = "SELECT name FROM people WHERE name LIKE 'A%'"
BAD_COLUMN = "SELECT nmae FROM people"


def run_eval(tmp_path, monkeypatch, answers, repair=True, gold=GOLD):
    db = tmp_path / "extracted/minidev/MINIDEV/dev_databases/crew/crew.sqlite"
    db.parent.mkdir(parents=True)
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE people (id INTEGER, name TEXT)")
        conn.executemany("INSERT INTO people VALUES (?, ?)", [(7319, "Ada"), (2, "Bob")])
    conn.close()
    before = db.read_bytes()
    row = {"question_id": 1, "db_id": "crew", "question": "Who?", "SQL": gold}
    (tmp_path / "mini_dev_sqlite.jsonl").write_text(json.dumps(row))
    (tmp_path / "sqlite_schemas.json").write_text(json.dumps({"crew": "CREATE TABLE people"}))
    requests, replies = [], iter(answers)

    def respond(request):
        requests.append(json.loads(request.content)["messages"])
        reply = next(replies)
        if reply is None:
            return httpx.Response(500)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": f"```sql\n{reply}\n```"}}]}
        )

    client = httpx.Client
    monkeypatch.setattr(
        bird.httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(respond), **kw)
    )
    monkeypatch.setattr(bird.time, "sleep", lambda _: None)
    out = tmp_path / "out"
    argv = ["bird", "--data-dir", str(tmp_path), "--split", "all", "--base-url", "http://x/v1",
            "--model", "m", "--tag", "t", "--results-dir", str(out)]
    monkeypatch.setattr(sys, "argv", argv + ["--repair-exec-errors"] * repair)
    bird.main()
    assert db.read_bytes() == before
    return json.loads(next(out.glob("*.json")).read_text()), requests


@pytest.mark.parametrize("bad,hint", [
    (BAD_COLUMN, '"people"."name"'),
    ("SELECT name FROM peple", '"people"'),
    ("SELECT name FORM people", "syntax error"),
])
def test_repairs_execution_error(tmp_path, monkeypatch, bad, hint):
    report, requests = run_eval(tmp_path, monkeypatch, [bad, RIGHT])
    assert len(requests) == 2 and requests[1][:2] == requests[0]
    assert hint in requests[1][-1]["content"]
    record = report["records"][0]
    assert record["repair_attempted"] and record["exec_match"] and record["sql_valid"]
    assert not record["first_pass_exec_match"] and record["first_pass_error"]
    assert record["first_pass_sql"] == bad and record["pred_sql"] == RIGHT
    assert report["first_pass_exec_accuracy"] == 0 and report["exec_accuracy"] == 1
    assert report["repairs_attempted"] == report["repairs_matched"] == 1


def test_wrong_result_is_never_retried(tmp_path, monkeypatch):
    report, requests = run_eval(tmp_path, monkeypatch, ["SELECT name FROM people WHERE id = 2"])
    record = report["records"][0]
    assert len(requests) == 1 and record["sql_valid"]
    assert not record["exec_match"] and not record["repair_attempted"]


def test_flag_is_off_by_default(tmp_path, monkeypatch):
    report, requests = run_eval(tmp_path, monkeypatch, [BAD_COLUMN], repair=False)
    assert len(requests) == 1 and not report["repair_exec_errors"]
    assert report["first_pass_exec_accuracy"] == report["exec_accuracy"] == 0


def test_only_one_retry(tmp_path, monkeypatch):
    report, requests = run_eval(tmp_path, monkeypatch, [BAD_COLUMN, BAD_COLUMN])
    assert len(requests) == 2 and not report["records"][0]["exec_match"]


@pytest.mark.parametrize("gold", [GOLD, "SELECT id FROM people", "broken gold"])
def test_retry_prompt_ignores_gold(tmp_path, monkeypatch, gold):
    _, requests = run_eval(tmp_path, monkeypatch, [BAD_COLUMN, RIGHT], gold=gold)
    db = tmp_path / "extracted/minidev/MINIDEV/dev_databases/crew/crew.sqlite"
    raw = f"```sql\n{BAD_COLUMN}\n```"
    assert requests[1] == bird.build_repair_messages(
        requests[0], raw, "no such column: nmae", db
    )
    text = json.dumps(requests)
    assert gold not in text and "7319" not in text and "Ada" not in text


def test_failed_retry_request_keeps_first_pass(tmp_path, monkeypatch):
    report, requests = run_eval(tmp_path, monkeypatch, [BAD_COLUMN, None, None, None])
    record = report["records"][0]
    assert len(requests) == 4 and report["infra_errors"] == 1
    assert record["infra_error"] and record["pred_sql"] == BAD_COLUMN


@pytest.mark.parametrize("error,eligible", [
    ("no such column: x", True),
    ("no such table: x", True),
    ('near "FROM": syntax error', True),
    ("ambiguous column name: id", True),
    ("incomplete input", True),
    ("timeout", False),
    ("empty_sql", False),
    ("attempt to write a readonly database", False),
])
def test_repairable_errors(error, eligible):
    assert bird.is_repairable(GOLD, bird.SqliteExecutionError(error)) == eligible
    # The same text from the harness rather than SQLite never qualifies.
    assert not bird.is_repairable(GOLD, error)


@pytest.mark.parametrize("sql", [
    "DELETE FROM peple",
    "UPDATE people SET nmae = 'x'",
    "WITH a AS (SELECT 1) DELETE FROM peple",
    "/* SELECT */ DROP TABLE peple",
])
def test_writes_are_never_retried(tmp_path, monkeypatch, sql):
    report, requests = run_eval(tmp_path, monkeypatch, [sql])
    record = report["records"][0]
    # SQLite does report a repairable-looking error; the statement type rules it out.
    assert bird.REPAIRABLE_SQL_ERROR.search(record["first_pass_error"])
    assert len(requests) == 1 and not record["repair_attempted"]


@pytest.mark.parametrize("sql,read_only", [
    ("SELECT 1;", True),
    ("-- why\nwith a as (select 1) select * from a", True),
    ("VALUES (1)", True),
    ("EXPLAIN QUERY PLAN SELECT 1", True),
    ("SELECT REPLACE(name, 'DELETE; DROP', '') AS \"update\" FROM people", True),
    ("SELECT [create], `drop` FROM people", True),
    ("", False),
    ("SELEC 1", False),
    ("INSERT INTO people VALUES (1, 'x')", False),
    ("REPLACE INTO people VALUES (1, 'x')", False),
    ("WITH a AS (SELECT 1) REPLACE INTO people SELECT 1, 'x'", False),
    ("ALTER TABLE people ADD x", False),
    ("CREATE TABLE x (y)", False),
    ("ATTACH 'x.db' AS x", False),
    ("PRAGMA query_only=OFF", False),
    ("EXPLAIN PRAGMA user_version", False),
    ("EXPLAIN DELETE FROM people", False),
    ("SELECT 1; PRAGMA user_version", False),
])
def test_read_only_classification(sql, read_only):
    assert bird.is_read_only_sql(sql) == read_only


def test_connection_is_query_only(tmp_path):
    db = tmp_path / "x.sqlite"
    sqlite3.connect(db).close()
    assert bird.run_sql_timeout(db, "PRAGMA query_only") == (True, {(1,)})
    ok, error = bird.run_sql_timeout(db, "SELECT x")
    assert not ok and isinstance(error, bird.SqliteExecutionError)
    ok, error = bird.run_sql_timeout(db, "")
    assert not ok and not isinstance(error, bird.SqliteExecutionError)
