"""Evaluate SQL against trusted fixtures. Run untrusted code on an isolated host."""

from __future__ import annotations

import re
import sqlite3
import time
from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

from verifier.reward_config import load_policy

from verifier.py_sandbox import strip_thinking_blocks

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SQL_REWARDS_CONFIG = REPO_ROOT / "configs" / "sql_rewards.yaml"


@dataclass
class SqlTask:
    """Each extra case replaces setup and expected rows on a fresh database.

    Assertions are scalar SQL predicates returning 1, or dictionaries with sql
    and expected_rows or expect_error (True or a SQLite constraint suffix).
    Migration verify_sql follows the same predicate convention without rows.
    For empty results set expected_columns to check width.
    """

    task_id: str
    category: str = "sql"
    error_code: str = ""
    description: str = ""
    broken_code: str = ""
    kind: Literal["query", "migration"] = "query"
    setup_sql: str = ""
    expected_rows: list[list[Any]] | None = None
    expected_columns: int | None = None
    order_sensitive: bool = True
    verify_sql: str = ""
    assertions: list[str | dict[str, Any]] = field(default_factory=list)
    extra_cases: list[dict[str, Any]] = field(default_factory=list)
    require_index: bool = False
    index_sql: str = ""
    forbid_select_star: bool = False
    require_strict_tables: bool = False
    compiler_error: str = ""
    reference_solution: str = ""
    source: str = "synthetic_controlled"
    license: str = "Apache-2.0"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SqlTask:
        return cls(**{f.name: data[f.name] for f in fields(cls) if f.name in data})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SqlVerificationResult:
    task_id: str
    format_valid: bool = False
    compile_pass: bool = False
    tests_pass: bool = False
    strict_clean: bool = False
    anti_cheat_triggered: bool = False
    anti_cheat_violations: list[str] = field(default_factory=list)
    reward: float = 0.0
    extract_error: str = ""
    check_stderr: str = ""
    test_output: str = ""
    strict_stderr: str = ""
    verify_seconds: float = 0.0
    infra_error: str = ""
    extracted_code: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_sql_rewards_config(
    config_path: Path | str = DEFAULT_SQL_REWARDS_CONFIG,
) -> dict[str, Any]:
    return load_policy(config_path)


def extract_sql_candidate(raw_output: str) -> tuple[str | None, bool, str]:
    if not raw_output.strip():
        return None, False, "empty_output"
    cleaned = strip_thinking_blocks(raw_output)
    if not cleaned:
        return None, False, "empty_after_strip_thinking"
    blocks = re.findall(
        r"^```(sql|sqlite3?)?[ \t]*\r?\n(.*?)^```[ \t]*\r?$",
        cleaned,
        re.DOTALL | re.IGNORECASE | re.MULTILINE,
    )
    for tagged in (True, False):
        for tag, body in reversed(blocks):
            if bool(tag) == tagged and body.strip():
                return body.strip("\r\n") + "\n", True, ""
    return None, False, "no_valid_sql_code_block"


_LEX = re.compile(
    r"""--[^\n]*|/\*.*?(?:\*/|\Z)|'(?:''|[^'])*'|"(?:""|[^"])*"|`(?:``|[^`])*`|\[[^\]]*\]""",
    re.DOTALL,
)


def _mask(code: str) -> str:
    return _LEX.sub(lambda m: " " if m[0].startswith(("--", "/*")) else "?", code)


def check_sql_anti_cheat(code: str, config: dict[str, Any]) -> list[str]:
    source = _mask(code)
    if not source.strip(" ;\t\r\n"):
        return ["empty_code"]
    return [
        rule["name"]
        for rule in config["anti_cheat"]["forbidden_patterns"]
        if re.search(rule["pattern"], source)
    ]


class _Failure(Exception):
    """A candidate failed a behavioral check."""


def _compare(cur: sqlite3.Cursor, rows: list, ordered: bool, width: int | None) -> None:
    if width is None and rows:
        width = len(rows[0])
    if cur.description is None or (width is not None and len(cur.description) != width):
        raise _Failure(f"Expected {width} columns, got {len(cur.description or ())}")

    # SQLite INTEGER and REAL compare equal in Python without the type tag.
    def typed(row: Any) -> tuple:
        return tuple((type(v), v) for v in row)

    remaining = Counter(map(typed, rows)) if not ordered else Counter()
    count = 0
    for count, row in enumerate(cur, 1):
        i = count - 1
        if i >= len(rows):
            raise _Failure(f"More than {len(rows)} rows")
        key = typed(row)
        if ordered:
            if key != typed(rows[i]):
                raise _Failure(f"Row {i + 1} differs in value, type or order")
        elif remaining[key]:
            remaining[key] -= 1
        else:
            raise _Failure(f"Unexpected row or duplicate at row {i + 1}")
    if count != len(rows):
        raise _Failure("Too few rows")


def _assertion(db: sqlite3.Connection, spec: str | dict, ordered: bool) -> None:
    if isinstance(spec, str):
        spec = {"sql": spec}
    error = spec.get("expect_error")
    db.execute("SAVEPOINT probe")
    try:
        try:
            cur = db.execute(spec["sql"])
            if not error:
                _compare(cur, spec.get("expected_rows", [[1]]), ordered, None)
            else:
                for _ in cur:
                    pass
                raise _Failure(f"Expected constraint violation ({error})")
        except sqlite3.IntegrityError as exc:
            if not error or (
                error is not True
                and exc.sqlite_errorname
                != "SQLITE_CONSTRAINT_" + error.upper().replace(" ", "")
            ):
                raise
    finally:
        if db.in_transaction:
            db.execute("ROLLBACK TO probe")
            db.execute("RELEASE probe")


def _migration(db: sqlite3.Connection, code: str) -> None:
    # executescript implicitly commits an open transaction. Let SQLite recognize
    # statement boundaries, including embedded semicolons in trigger bodies.
    start = 0
    for end in re.finditer(";", code):
        statement = code[start : end.end()]
        if sqlite3.complete_statement(statement):
            db.execute(statement)
            start = end.end()
    if code[start:].strip():
        db.execute(code[start:])


def _case(
    task: SqlTask,
    result: SqlVerificationResult,
    setup: str,
    rows: list | None,
    timeout: float,
    primary: bool,
) -> None:
    code = result.extracted_code
    query = task.kind == "query"
    with closing(
        sqlite3.connect(":memory:", isolation_level=None, cached_statements=0)
    ) as db:
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA temp_store = MEMORY")
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 8_000_000)
        db.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
        deadline = time.monotonic() + timeout
        db.set_progress_handler(lambda: time.monotonic() >= deadline, 1000)
        try:
            db.executescript(setup)
            if db.in_transaction or db.execute("PRAGMA foreign_keys").fetchone() != (
                1,
            ):
                raise ValueError(
                    "Setup must leave foreign keys enabled and no open transaction"
                )
            tables = [
                r[1]
                for r in db.execute("PRAGMA main.table_list")
                if r[2] == "table" and not r[1].startswith("sqlite_")
            ]
            populated = query and any(
                db.execute(
                    'SELECT 1 FROM "' + t.replace('"', '""') + '" LIMIT 1'
                ).fetchone()
                for t in tables
            )
        except sqlite3.Error as exc:
            raise ValueError(f"Fixture setup failed: {exc}") from exc

        reads = set()

        def authorize(action, arg, value, schema, source):
            if (
                action == sqlite3.SQLITE_PRAGMA
                and arg.lower() == "foreign_keys"
                and (value or "").lower() in ("on", "1", "true", "yes")
            ):
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_READ:
                reads.add(arg)
            if action in (
                sqlite3.SQLITE_ATTACH,
                sqlite3.SQLITE_DETACH,
                sqlite3.SQLITE_TRANSACTION,
                sqlite3.SQLITE_SAVEPOINT,
                sqlite3.SQLITE_PRAGMA,
                sqlite3.SQLITE_CREATE_VTABLE,
                sqlite3.SQLITE_DROP_VTABLE,
            ) or (
                action == sqlite3.SQLITE_FUNCTION and value.lower() == "load_extension"
            ):
                result.anti_cheat_violations.append(
                    value
                    if action == sqlite3.SQLITE_FUNCTION
                    else arg or "unauthorized_sql"
                )
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        if query:
            db.execute("PRAGMA query_only = ON")
        else:
            db.execute("BEGIN")
        db.set_authorizer(authorize)
        try:
            if query:
                if rows is None:
                    raise ValueError("query requires expected_rows")
                cur = db.execute(code)
                if not cur.description:
                    raise sqlite3.OperationalError("Expected one query")
                if populated and not reads.intersection(tables):
                    result.anti_cheat_violations.append("literal_only")
                try:
                    width = task.expected_columns
                    if width is None and task.expected_rows:
                        width = len(task.expected_rows[0])
                    _compare(cur, rows, task.order_sensitive, width)
                except _Failure:
                    if primary:
                        result.compile_pass = True
                    raise
            else:
                _migration(db, code)
        finally:
            db.set_authorizer(None)
        if not query:
            if db.execute(
                "SELECT 1 FROM sqlite_temp_master WHERE type IN ('view','table')"
            ).fetchone():
                raise _Failure("Temporary objects may shadow migrated tables")
            db.commit()
        if primary:
            result.compile_pass = True

        if not query:
            if db.execute("PRAGMA foreign_key_check").fetchone():
                raise _Failure("Foreign key violation")
            if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise _Failure("Database integrity check failed")
            if task.verify_sql:
                _compare(
                    db.execute(task.verify_sql),
                    rows if rows is not None else [[1]],
                    task.order_sensitive,
                    task.expected_columns,
                )
        if task.require_strict_tables and any(
            not strict
            for _, name, kind, _, _, strict in db.execute("PRAGMA main.table_list")
            if kind == "table" and not name.startswith("sqlite_")
        ):
            raise _Failure("Expected STRICT tables")
        for n, spec in enumerate(task.assertions, 1):
            try:
                _assertion(db, spec, task.order_sensitive)
            except (_Failure, sqlite3.Error) as exc:
                raise _Failure(f"Assertion {n}: {exc}") from exc
        if task.require_index:
            sql = task.index_sql or (code if query else task.verify_sql)
            plan = db.execute("EXPLAIN QUERY PLAN " + sql)
            if not any(
                re.search(
                    r"\bUSING (?:COVERING )?INDEX\b|USING (?:INTEGER )?PRIMARY KEY",
                    r[3],
                )
                for r in plan
            ):
                result.strict_stderr = "Required index unused"
                raise _Failure(result.strict_stderr)


def verify_sql_candidate(
    task: SqlTask,
    raw_model_output: str,
    *,
    rewards_config: dict[str, Any] | None = None,
    is_raw_code: bool = False,
) -> SqlVerificationResult:
    start = time.perf_counter()
    result = SqlVerificationResult(task.task_id)
    if is_raw_code:
        code = raw_model_output
        result.format_valid = bool(code.strip())
    else:
        code, result.format_valid, result.extract_error = extract_sql_candidate(
            raw_model_output
        )
    if result.format_valid and code:
        result.extracted_code = code
        cfg = rewards_config or load_sql_rewards_config()
        weights = cfg["rewards"]
        result.anti_cheat_violations = check_sql_anti_cheat(code, cfg)
        if not result.anti_cheat_violations:
            label = "primary"
            try:
                if sqlite3.sqlite_version_info < (3, 46):
                    raise ValueError("SQLite 3.46+ required")
                if task.kind not in ("query", "migration"):
                    raise ValueError("Unknown task kind")
                if task.kind == "migration" and not (
                    task.verify_sql or task.assertions
                ):
                    raise ValueError("Migration needs verify_sql or assertions")
                if (
                    task.require_index
                    and task.kind == "migration"
                    and not (task.index_sql or task.verify_sql)
                ):
                    raise ValueError("Index check needs index_sql or verify_sql")
                timeout = float(cfg["execution"]["query_timeout_seconds"])
                _case(task, result, task.setup_sql, task.expected_rows, timeout, True)
                for i, case in enumerate(task.extra_cases, 1):
                    if result.anti_cheat_violations:
                        break
                    label = f"extra case {i}"
                    _case(
                        task,
                        result,
                        case["setup_sql"],
                        case["expected_rows"],
                        timeout,
                        False,
                    )
                result.tests_pass = True
                masked = _mask(code)
                if task.forbid_select_star and re.search(
                    r"(?:\bselect\s+(?:(?:all|distinct)\s+)?|,\s*)(?:(?:\w+|\?)\s*\.\s*)?\*",
                    masked,
                    re.IGNORECASE,
                ):
                    result.strict_stderr = "List columns explicitly instead of SELECT *"
                elif any(line.rstrip() != line for line in code.splitlines()):
                    result.strict_stderr = "Remove trailing whitespace"
                result.strict_clean = not result.strict_stderr
            except (sqlite3.Error, _Failure, OverflowError, UnicodeError) as exc:
                message = "TIMEOUT" if "interrupted" in str(exc) else str(exc)
                if result.compile_pass:
                    result.test_output = f"{label}: {message}"[:2400]
                else:
                    result.check_stderr = message[:2400]
            except (KeyError, ValueError, TypeError) as exc:
                result.infra_error = str(exc)[:2400]
        result.anti_cheat_triggered = bool(result.anti_cheat_violations)
        if result.anti_cheat_triggered:
            result.tests_pass = result.strict_clean = False
            result.reward = float(weights["anti_cheat_penalty"])
        else:
            result.reward = round(
                sum(
                    float(weights[k])
                    for k in (
                        "format_valid",
                        "compile_pass",
                        "tests_pass",
                        "strict_clean",
                    )
                    if getattr(result, k)
                ),
                4,
            )
    result.verify_seconds = round(time.perf_counter() - start, 3)
    return result
