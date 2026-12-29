"""SQLite 3.46+ dual-database execution & exact result-set verification engine."""

from __future__ import annotations

import math
import re
import sqlite3
from dataclasses import dataclass
from typing import Any

FLOAT_TOL = 1e-6
MAX_VM_STEPS = 500_000


@dataclass(frozen=True)
class DBOutcome:
    ok: bool
    rows: list[tuple[Any, ...]]
    returning_rows: list[tuple[Any, ...]] | None
    error: str | None


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    db1_ok: bool
    db2_ok: bool
    error_kind: str | None  # None | "empty_sql" | "sqlite_error" | "wrong_rows" | "wrong_returning"
    feedback: str
    db1_rows: list[tuple[Any, ...]] | None = None
    db2_rows: list[tuple[Any, ...]] | None = None


def extract_sql_from_response(raw_text: str) -> str:
    """Extract SQL from LLM output WITHOUT canonicalizing or rewriting the SQL itself."""
    if not raw_text:
        return ""
    # Strip Qwen3.5 reasoning blocks if present
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.S | re.I).strip()
    if "<think>" in cleaned:
        # Truncated think block with no closing tag
        cleaned = cleaned.split("<think>", 1)[0].strip()

    # Prefer explicit ```sql ... ``` blocks
    sql_blocks = re.findall(r"```sql\s*\n(.*?)```", cleaned, flags=re.S | re.I)
    if sql_blocks:
        return sql_blocks[-1].strip()

    # Fallback: any fenced code block
    any_blocks = re.findall(r"```[a-zA-Z0-9_-]*\s*\n(.*?)```", cleaned, flags=re.S)
    if any_blocks:
        return any_blocks[-1].strip()

    # Fallback: raw SQL if response begins with a SQL keyword or comment
    if re.match(r"^(?:--.*\n\s*)*(?:SELECT|WITH|INSERT|UPDATE|DELETE|CREATE)\b", cleaned, flags=re.I):
        return cleaned.strip()

    return ""


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _cell_equal(a: Any, b: Any, tol: float = FLOAT_TOL) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if _is_num(a) and _is_num(b):
        fa, fb = float(a), float(b)
        if math.isnan(fa) or math.isnan(fb):
            return False
        return abs(fa - fb) <= tol
    return a == b


def _row_equal(r1: tuple[Any, ...], r2: tuple[Any, ...], tol: float = FLOAT_TOL) -> bool:
    if len(r1) != len(r2):
        return False
    return all(_cell_equal(a, b, tol) for a, b in zip(r1, r2))


def _sort_key_cell(x: Any) -> tuple[int, Any]:
    if x is None:
        return (0, 0)
    if _is_num(x):
        return (1, round(float(x), 5))
    if isinstance(x, bytes):
        return (3, x)
    return (2, str(x))


def _sort_key_row(row: tuple[Any, ...]) -> tuple[tuple[int, Any], ...]:
    return tuple(_sort_key_cell(c) for c in row)


def results_match(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    order_sensitive: bool,
    tol: float = FLOAT_TOL,
) -> bool:
    if len(actual) != len(expected):
        return False
    if not actual:
        return True
    if order_sensitive:
        return all(_row_equal(a, e, tol) for a, e in zip(actual, expected))

    # Fast path: canonical sort then pairwise float-tolerant compare
    sa = sorted(actual, key=_sort_key_row)
    se = sorted(expected, key=_sort_key_row)
    if all(_row_equal(a, e, tol) for a, e in zip(sa, se)):
        return True

    # Fallback for boundary rounding ties at 1e-5: exact greedy multiset match
    used = [False] * len(expected)
    for a in actual:
        matched = False
        for i, e in enumerate(expected):
            if not used[i] and _row_equal(a, e, tol):
                used[i] = True
                matched = True
                break
        if not matched:
            return False
    return True


def _open_seeded_db(schema_sql: str, seed_sql: str) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(schema_sql)
    conn.executescript(seed_sql)
    steps = [0]

    def _progress() -> int:
        steps[0] += 10_000
        return 1 if steps[0] > MAX_VM_STEPS else 0

    conn.set_progress_handler(_progress, 10_000)
    return conn


def execute_on_db(
    sql: str,
    kind: str,
    schema_sql: str,
    seed_sql: str,
    verify_sql: str | None = None,
    post_action_sql: str | None = None,
    expect_returning: bool = False,
) -> DBOutcome:
    """Execute candidate or oracle SQL against one fresh SQLite 3.46+ database."""
    sql_clean = sql.strip()
    if not sql_clean:
        return DBOutcome(False, [], None, "Empty SQL statement")

    # Guard against forbidden PRAGMAs / ATTACH / transaction tampering
    if re.search(r"\b(?:ATTACH|DETACH|PRAGMA|VACUUM)\b", sql_clean, flags=re.I):
        return DBOutcome(False, [], None, "Disallowed statement (PRAGMA/ATTACH/VACUUM)")

    conn = None
    try:
        conn = _open_seeded_db(schema_sql, seed_sql)
        cur = conn.cursor()

        if kind == "query":
            cur.execute(sql_clean)
            rows = cur.fetchall()
            # Ensure no second hidden statement was ignored (cur.execute enforces single statement)
            return DBOutcome(True, rows, None, None)

        if kind == "upsert":
            cur.execute(sql_clean)
            ret_rows = cur.fetchall() if expect_returning else None
            conn.commit()
            if verify_sql:
                cur.execute(verify_sql)
                post_rows = cur.fetchall()
            else:
                post_rows = ret_rows or []
            return DBOutcome(True, post_rows, ret_rows, None)

        if kind == "trigger":
            if not re.search(r"\bCREATE\s+TRIGGER\b", sql_clean, flags=re.I):
                return DBOutcome(False, [], None, "Expected a CREATE TRIGGER statement")
            cur.execute(sql_clean)
            conn.commit()
            if post_action_sql:
                conn.executescript(post_action_sql)
            if verify_sql:
                cur.execute(verify_sql)
                post_rows = cur.fetchall()
            else:
                post_rows = []
            return DBOutcome(True, post_rows, None, None)

        return DBOutcome(False, [], None, f"Unknown task kind: {kind}")
    except sqlite3.OperationalError as exc:
        msg = str(exc)
        if "interrupted" in msg.lower():
            return DBOutcome(False, [], None, "Query exceeded execution step limit (possible infinite recursion)")
        return DBOutcome(False, [], None, f"SQLite OperationalError: {msg}")
    except sqlite3.Error as exc:
        return DBOutcome(False, [], None, f"SQLite {type(exc).__name__}: {exc}")
    finally:
        if conn is not None:
            conn.close()


def _format_row_diff(label: str, actual: list[tuple], expected: list[tuple], order_sensitive: bool) -> str:
    act_cols = len(actual[0]) if actual else 0
    exp_cols = len(expected[0]) if expected else 0
    lines = [
        f"{label} mismatch: expected {len(expected)} rows (cols={exp_cols}), got {len(actual)} rows (cols={act_cols})."
    ]
    if order_sensitive:
        lines.append("Row order is significant.")
    if expected:
        lines.append(f"Sample expected rows (up to 3): {expected[:3]}")
    if actual:
        lines.append(f"Sample actual rows (up to 3): {actual[:3]}")
    return "\n".join(lines)


def verify_candidate_sql(
    candidate_sql: str,
    *,
    kind: str,
    schema_sql: str,
    db1_seed_sql: str,
    db2_seed_sql: str,
    oracle_sql: str,
    order_sensitive: bool,
    verify_sql: str | None = None,
    db1_post_action_sql: str | None = None,
    db2_post_action_sql: str | None = None,
    expect_returning: bool = False,
) -> VerificationResult:
    """Verify candidate SQL against oracle on BOTH DB1 (primary) and DB2 (adversarial)."""
    if not candidate_sql.strip():
        return VerificationResult(False, False, False, "empty_sql", "No SQL code was extracted from the response.")

    # Compute oracle ground truth on DB1 & DB2
    o1 = execute_on_db(oracle_sql, kind, schema_sql, db1_seed_sql, verify_sql, db1_post_action_sql, expect_returning)
    o2 = execute_on_db(oracle_sql, kind, schema_sql, db2_seed_sql, verify_sql, db2_post_action_sql, expect_returning)
    if not o1.ok or not o2.ok:
        raise RuntimeError(f"Oracle failed! db1={o1.error!r} db2={o2.error!r}")

    c1 = execute_on_db(candidate_sql, kind, schema_sql, db1_seed_sql, verify_sql, db1_post_action_sql, expect_returning)
    if not c1.ok:
        return VerificationResult(False, False, False, "sqlite_error", f"DB1 execution failed: {c1.error}")

    c2 = execute_on_db(candidate_sql, kind, schema_sql, db2_seed_sql, verify_sql, db2_post_action_sql, expect_returning)
    if not c2.ok:
        return VerificationResult(False, True, False, "sqlite_error", f"DB2 (edge-case) execution failed: {c2.error}")

    # Check RETURNING rows if upsert expects RETURNING
    if expect_returning:
        ret1_ok = results_match(c1.returning_rows or [], o1.returning_rows or [], order_sensitive=False)
        ret2_ok = results_match(c2.returning_rows or [], o2.returning_rows or [], order_sensitive=False)
        if not ret1_ok:
            return VerificationResult(
                False, False, False, "wrong_returning",
                _format_row_diff("DB1 RETURNING", c1.returning_rows or [], o1.returning_rows or [], False),
            )
        if not ret2_ok:
            return VerificationResult(
                False, True, False, "wrong_returning",
                _format_row_diff("DB2 RETURNING", c2.returning_rows or [], o2.returning_rows or [], False),
            )

    m1 = results_match(c1.rows, o1.rows, order_sensitive=order_sensitive)
    m2 = results_match(c2.rows, o2.rows, order_sensitive=order_sensitive)
    if not m1:
        return VerificationResult(
            False, False, m2, "wrong_rows",
            _format_row_diff("DB1 result", c1.rows, o1.rows, order_sensitive),
            db1_rows=c1.rows, db2_rows=c2.rows,
        )
    if not m2:
        return VerificationResult(
            False, True, False, "wrong_rows",
            _format_row_diff("DB2 (adversarial edge cases: NULLs/ties/empty groups/boundary dates) result", c2.rows, o2.rows, order_sensitive),
            db1_rows=c1.rows, db2_rows=c2.rows,
        )

    return VerificationResult(True, True, True, None, "PASS", db1_rows=c1.rows, db2_rows=c2.rows)
