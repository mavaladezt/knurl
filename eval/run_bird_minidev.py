"""Official-style BIRD Mini-Dev (SQLite) execution accuracy evaluator with deterministic dev/sealed split."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import multiprocessing as mp
import re
import sqlite3
import statistics
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cli.knurl_profiles import format_sql_repair_diagnostic, inspect_sqlite_context

FENCE_RE = re.compile(r"```(?:sql|sqlite)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_sql(text: str) -> str:
    m = FENCE_RE.findall(text or "")
    sql = m[-1].strip() if m else (text or "").strip()
    # Strip trailing semicolon noise or leading 'sql\n'
    sql = re.sub(r"^\s*sql\s*\n", "", sql, flags=re.IGNORECASE).strip()
    return sql


def make_split_manifest(rows: list[dict], manifest_path: Path) -> dict[int, str]:
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return {int(k): v for k, v in data["splits"].items()}
    buckets: dict[tuple[str, str], list[int]] = defaultdict(list)
    for r in rows:
        buckets[(r["db_id"], r.get("difficulty", "unknown"))].append(int(r["question_id"]))
    splits: dict[int, str] = {}
    for key in sorted(buckets):
        qids = sorted(
            buckets[key],
            key=lambda q: hashlib.sha256(f"bird_minidev_v2026:{q}".encode()).hexdigest(),
        )
        half = len(qids) // 2
        for i, qid in enumerate(qids):
            splits[qid] = "dev" if i < half else "sealed"
    # Balance if odd buckets caused slight skew
    dev_ids = [q for q, s in splits.items() if s == "dev"]
    sealed_ids = [q for q, s in splits.items() if s == "sealed"]
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "created_utc": datetime.now(UTC).isoformat(),
                "total": len(rows),
                "dev_count": len(dev_ids),
                "sealed_count": len(sealed_ids),
                "splits": {str(k): v for k, v in sorted(splits.items())},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return splits


class SqliteExecutionError(str):
    """Message SQLite itself reported, unlike harness failures such as a timeout."""


def _exec_worker(db_path: str, sql: str, q: mp.Queue) -> None:
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10.0)
        conn.execute("PRAGMA query_only=ON")
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchall()
        conn.close()
        q.put(("ok", set(rows)))
    except sqlite3.OperationalError as exc:
        q.put(("sql_err", str(exc)[:240]))
    except Exception as exc:
        q.put(("err", str(exc)[:240]))


def run_sql_timeout(db_path: Path, sql: str, timeout_s: float = 15.0) -> tuple[bool, object]:
    if not sql.strip():
        return False, "empty_sql"
    import queue as _queue

    ctx = mp.get_context("fork")
    q: mp.Queue = ctx.Queue()
    p = ctx.Process(target=_exec_worker, args=(str(db_path), sql, q))
    p.start()
    try:
        status, payload = q.get(timeout=timeout_s)
    except _queue.Empty:
        if p.is_alive():
            p.terminate()
        p.join(2)
        if p.is_alive():
            p.kill()
            p.join(1)
        return False, "timeout"
    p.join(2)
    if p.is_alive():
        p.terminate()
        p.join(1)
    if status == "sql_err":
        payload = SqliteExecutionError(payload)
    return (status == "ok"), payload


def build_messages(schema: str, question: str, evidence: str, value_context: str = "") -> list[dict[str, str]]:
    ev = f"\nExternal knowledge / hint: {evidence.strip()}\n" if evidence and evidence.strip() else ""
    vc = f"\n### Sample Values & Enums (Read-Only)\n{value_context.strip()}\n" if value_context.strip() else ""
    user = (
        f"### SQLite Database Schema\n```sql\n{schema.strip()}\n```\n"
        f"{vc}{ev}\n"
        f"### Question\n{question.strip()}\n\n"
        "Write one valid SQLite SELECT query that answers the question exactly. "
        "Return only the SQL query inside a single ```sql code block."
    )
    return [
        {
            "role": "system",
            "content": "You are an expert SQLite engineer. Return only one valid SQLite query in a ```sql code block.",
        },
        {"role": "user", "content": user},
    ]


REPAIRABLE_SQL_ERROR = re.compile(
    r'^(?:near ".*": syntax error|unrecognized token|incomplete input'
    r"|no such (?:table|column)|ambiguous column name)",
    re.IGNORECASE | re.DOTALL,
)

# String literals, quoted identifiers and comments cannot contain statements.
_SQL_MASK = re.compile(
    r"--[^\n]*|/\*.*?(?:\*/|\Z)|'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|`(?:[^`]|``)*`|\[[^\]]*\]",
    re.DOTALL,
)
_READ_ONLY_START = re.compile(
    r"\s*(?:EXPLAIN\s+(?:QUERY\s+PLAN\s+)?)?(?:SELECT|WITH|VALUES)\b", re.IGNORECASE
)
# Reserved words, so never bare identifiers. This also catches `WITH ... DELETE`.
_WRITE_KEYWORD = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE\s+INTO)\b", re.IGNORECASE
)


def is_read_only_sql(sql: str) -> bool:
    """True when every statement is a SELECT, WITH, VALUES or an EXPLAIN of one."""
    masked = _SQL_MASK.sub(lambda m: " " if m[0][:2] in ("--", "/*") else ' "" ', sql)
    statements = [s for s in masked.split(";") if s.strip()]
    return bool(statements) and all(
        _READ_ONLY_START.match(s) and not _WRITE_KEYWORD.search(s) for s in statements
    )


def is_repairable(sql: str, error: object) -> bool:
    return (
        isinstance(error, SqliteExecutionError)
        and bool(REPAIRABLE_SQL_ERROR.search(error))
        and is_read_only_sql(sql)
    )


def build_repair_messages(msgs: list[dict], raw: str, error: str, db_path: Path) -> list[dict]:
    """Ask for one fix using only the model's own error and the database schema."""
    diag = format_sql_repair_diagnostic(error, db_path)
    return [
        *msgs,
        {"role": "assistant", "content": raw},
        {
            "role": "user",
            "content": (
                f"SQLite could not run that query:\n```\n{diag}\n```\n"
                "Return the corrected SQLite SELECT query inside a single ```sql code block."
            ),
        },
    ]


def request_completion(client: httpx.Client, args: argparse.Namespace, msgs: list[dict]) -> tuple[str, float, str]:
    """Return (text, tokens per second, infrastructure error)."""
    eff_max = args.max_tokens + (args.reasoning_budget if args.reasoning_budget and args.reasoning_budget > 0 else 0)
    req_payload: dict[str, object] = {
        "model": args.model,
        "messages": msgs,
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": eff_max,
    }
    if args.reasoning_budget is not None:
        req_payload["reasoning_budget_tokens"] = int(args.reasoning_budget)
        req_payload["chat_template_kwargs"] = {"enable_thinking": int(args.reasoning_budget) > 0}
    err_msg = ""
    for _attempt in range(3):
        try:
            resp = client.post(f"{args.base_url.rstrip('/')}/chat/completions", json=req_payload)
            resp.raise_for_status()
            body = resp.json()
            raw = body["choices"][0]["message"]["content"] or ""
            tps = float(body.get("timings", {}).get("predicted_per_second", 0.0) or 0.0)
            return raw, tps, ""
        except Exception as exc:
            err_msg = str(exc)[:200] or type(exc).__name__
            if _attempt < 2:
                time.sleep(2.5 * (_attempt + 1))
    return "", 0.0, err_msg


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate model on BIRD Mini-Dev SQLite.")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--split", choices=["dev", "sealed", "all"], default="dev")
    ap.add_argument("--base-url", type=str, required=True)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--reasoning-budget", type=int, default=None)
    ap.add_argument("--value-grounding", action="store_true")
    ap.add_argument(
        "--repair-exec-errors",
        action="store_true",
        help="retry a read-only query once when SQLite reports a syntax, table or column error (never on a wrong result)",
    )
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--api-key", type=str, default=os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY") or "")
    args = ap.parse_args()

    jsonl_path = args.data_dir / "mini_dev_sqlite.jsonl"
    schemas_path = args.data_dir / "sqlite_schemas.json"
    db_root = args.data_dir / "extracted/minidev/MINIDEV/dev_databases"
    manifest_path = args.data_dir / "split_manifest.json"

    all_rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    schemas = json.loads(schemas_path.read_text(encoding="utf-8"))
    splits = make_split_manifest(all_rows, manifest_path)

    rows = [r for r in all_rows if args.split == "all" or splits[int(r["question_id"])] == args.split]
    if args.limit:
        rows = rows[: args.limit]

    args.results_dir.mkdir(parents=True, exist_ok=True)
    print(f"[bird-minidev] tag={args.tag} split={args.split} tasks={len(rows)} url={args.base_url}", flush=True)

    records = []
    latencies, speeds = [], []
    by_diff: dict[str, list[bool]] = defaultdict(list)
    by_db: dict[str, list[bool]] = defaultdict(list)
    infra_errors = 0

    value_ctx_cache: dict[str, str] = {}
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    with httpx.Client(timeout=args.timeout, headers=headers) as client:
        for idx, row in enumerate(rows, 1):
            qid = int(row["question_id"])
            db_id = row["db_id"]
            db_path = db_root / db_id / f"{db_id}.sqlite"
            vctx = ""
            if args.value_grounding:
                if db_id not in value_ctx_cache:
                    value_ctx_cache[db_id] = inspect_sqlite_context(db_path)
                vctx = value_ctx_cache[db_id]
            msgs = build_messages(schemas[db_id], row["question"], row.get("evidence", ""), value_context=vctx)
            t0 = time.perf_counter()
            raw, tps, err_msg = request_completion(client, args, msgs)
            dt = time.perf_counter() - t0
            if tps > 0:
                speeds.append(tps)

            pred_sql = first_sql = extract_sql(raw)
            pred_ok, pred_res = first_ok, first_res = run_sql_timeout(db_path, pred_sql, timeout_s=15.0)

            # Decide and retry before the gold query runs, so it cannot influence either.
            repaired = bool(
                args.repair_exec_errors
                and not err_msg
                and not first_ok
                and is_repairable(first_sql, first_res)
            )
            if repaired:
                t0 = time.perf_counter()
                retry_raw, retry_tps, err_msg = request_completion(
                    client, args, build_repair_messages(msgs, raw, str(first_res), db_path)
                )
                dt += time.perf_counter() - t0
                if not err_msg:
                    raw, tps = retry_raw, retry_tps
                    if tps > 0:
                        speeds.append(tps)
                    pred_sql = extract_sql(raw)
                    pred_ok, pred_res = run_sql_timeout(db_path, pred_sql, timeout_s=15.0)
            if err_msg:
                infra_errors += 1
            latencies.append(dt)

            fmt_ok = bool(FENCE_RE.search(raw)) and bool(pred_sql)
            gold_ok, gold_res = run_sql_timeout(db_path, row["SQL"], timeout_s=20.0)
            first_match = bool(gold_ok and first_ok and gold_res == first_res)
            ex_match = bool(gold_ok and pred_ok and gold_res == pred_res)

            diff = row.get("difficulty", "unknown")
            by_diff[diff].append(ex_match)
            by_db[db_id].append(ex_match)
            records.append(
                {
                    "question_id": qid,
                    "db_id": db_id,
                    "difficulty": diff,
                    "format_valid": fmt_ok,
                    "sql_valid": pred_ok,
                    "gold_valid": gold_ok,
                    "exec_match": ex_match,
                    "first_pass_exec_match": first_match,
                    "first_pass_error": "" if first_ok else str(first_res)[:160],
                    "first_pass_sql": first_sql,
                    "repair_attempted": repaired,
                    "pred_error": "" if pred_ok else str(pred_res)[:160],
                    "infra_error": err_msg,
                    "latency_s": round(dt, 3),
                    "tok_s": round(tps, 2),
                    "pred_sql": pred_sql,
                }
            )
            if idx % 25 == 0 or idx == len(rows):
                ex_rate = sum(r["exec_match"] for r in records) / len(records)
                valid_rate = sum(r["sql_valid"] for r in records) / len(records)
                print(
                    f"  [{idx:3d}/{len(rows)}] EX={ex_rate*100:5.1f}% valid={valid_rate*100:5.1f}% "
                    f"p50={statistics.median(latencies):.2f}s tok/s={statistics.median(speeds) if speeds else 0:.1f}",
                    flush=True,
                )

    summary = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "tag": args.tag,
        "model": args.model,
        "split": args.split,
        "num_tasks": len(records),
        "exec_accuracy": round(sum(r["exec_match"] for r in records) / len(records), 4),
        "first_pass_exec_accuracy": round(sum(r["first_pass_exec_match"] for r in records) / len(records), 4),
        "repair_exec_errors": args.repair_exec_errors,
        "repairs_attempted": sum(r["repair_attempted"] for r in records),
        "repairs_matched": sum(r["repair_attempted"] and r["exec_match"] for r in records),
        "valid_sql_rate": round(sum(r["sql_valid"] for r in records) / len(records), 4),
        "format_valid_rate": round(sum(r["format_valid"] for r in records) / len(records), 4),
        "infra_errors": infra_errors,
        "p50_latency_s": round(statistics.median(latencies), 3),
        "median_tok_s": round(statistics.median(speeds), 2) if speeds else 0.0,
        "by_difficulty": {
            k: {"count": len(v), "exec_accuracy": round(sum(v) / len(v), 4)}
            for k, v in sorted(by_diff.items())
        },
        "by_db": {
            k: {"count": len(v), "exec_accuracy": round(sum(v) / len(v), 4)}
            for k, v in sorted(by_db.items())
        },
        "records": records,
    }
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_path = args.results_dir / f"{args.tag}_{args.split}_{ts}.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2), flush=True)
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
