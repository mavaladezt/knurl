#!/usr/bin/env python3
"""Clean-room Stock Qwen3.5-9B Verified Self-Distillation generator & assembler for SQL-v5.

Modes:
  1. --self-test
       Validates all 800 clean-room SQLite 3.46+ tasks (640 train across 40 domains +
       160 disjoint val across 10 held-out domains) on BOTH DB1 (primary) and DB2 (adversarial).
  2. --generate-stock --base-url http://127.0.0.1:8090/v1 --out <cache.jsonl> [--workers 4] [--limit N]
       Queries Stock Qwen3.5-9B Q8_0 via OpenAI-compatible llama-server API with pass@4 -> pass@8
       escalation + Turn-2 repair (repair@2 -> pass@1 distillation), verifying exact result match
       on BOTH DB1 and DB2 without canonicalizing Stock's SQL. Supports incremental resume.
  3. --assemble --stock-cache <cache.jsonl> --out-bundle dist/knurl_sql_v5_r2_bundle.tar.gz
       Assembles 1,600 train (1,040 audited replay from knurl_sql_v3 + 400 Stock-verified +
       160 independently authored hard rows) + 160 completely disjoint val rows, enforcing all
       Astra Round 2 anti-overfitting, skeleton-cap, alias-balance, and contamination gates.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import io
import json
import math
import random
import re
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Allow running directly as `python3 data/build_sql_v5_selfdistill.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "data") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "data"))

from sql_v5_lib import (  # noqa: E402
    SqlTask,
    VerificationResult,
    build_all_tasks,
    extract_sql_from_response,
    get_domains,
    verify_candidate_sql,
)
from sql_v5_lib.verifier import execute_on_db, results_match  # noqa: E402

FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "exercism",
    "california_schools",
    "card_games",
    "codebase_community",
    "debit_card_specializing",
    "european_football_2",
    "student_club",
    "thrombosis_prediction",
    "toxicology",
    "formula_1",
    "humaneval",
    "mbpp",
    "canitedit",
    "livecodebench",
)

SQL_KW = {
    "SELECT", "FROM", "WHERE", "JOIN", "INNER", "LEFT", "RIGHT", "OUTER", "CROSS",
    "ON", "GROUP", "BY", "HAVING", "ORDER", "ASC", "DESC", "LIMIT", "OFFSET",
    "AS", "AND", "OR", "NOT", "IN", "IS", "NULL", "CASE", "WHEN", "THEN", "ELSE",
    "END", "DISTINCT", "UNION", "ALL", "WITH", "RECURSIVE", "OVER", "PARTITION",
    "COUNT", "SUM", "AVG", "MIN", "MAX", "COALESCE", "NULLIF", "CAST", "ROUND",
    "STRFTIME", "SUBSTR", "BETWEEN", "LIKE", "EXISTS", "INSERT", "INTO", "VALUES",
    "UPDATE", "SET", "DELETE", "CREATE", "TABLE", "INDEX", "TRIGGER", "PRAGMA",
    "RETURNING", "CONFLICT", "DO", "NOTHING", "INTEGER", "TEXT", "REAL", "NUMERIC",
}

MAX_CHAT_CHARS = 12_288
TARGET_TRAIN_REPLAY = 1_040
TARGET_TRAIN_STOCK = 400
TARGET_TRAIN_AUTHORED = 160
TARGET_VAL = 160


# =============================================================================
# Shared Audit / Normalization Helpers (exact parity with scripts/audit_r2_bundle.py)
# =============================================================================
def strip_fences(text: str) -> str:
    m = re.findall(r"```[a-zA-Z0-9_+-]*\n(.*?)```", text, flags=re.S)
    return "\n".join(m).strip() if m else text.strip()


def normalize_sql_skeleton(ans: str) -> str:
    code = strip_fences(ans)
    s = re.sub(r"'[^']*'", "'STR'", code)
    s = re.sub(r'"[^"]+"|`[^`]+`', "IDENT", s)
    s = re.sub(r"\b\d+(?:\.\d+)?\b", "NUM", s)
    toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[(),=<>!+\-*/;.]", s)
    norm = [t.upper() if t.upper() in SQL_KW else ("ID" if re.match(r"^[A-Za-z_]", t) else t) for t in toks]
    return " ".join(norm)


def extract_sql_aliases(ans: str) -> list[str]:
    code = strip_fences(ans)
    aliases = re.findall(
        r"\b(?:FROM|JOIN)\s+(?:[\"`]?[A-Za-z_][A-Za-z0-9_\s\-]*[\"`]?)\s+(?:AS\s+)?([a-zA-Z][a-zA-Z0-9_]*)\b",
        code,
        flags=re.I,
    )
    return [a.lower() for a in aliases if a.upper() not in SQL_KW]


def message_hash(messages: list[dict[str, str]]) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", json.dumps(messages)).encode()).hexdigest()


def chat_char_len(messages: list[dict[str, str]]) -> int:
    return sum(len(m.get("content", "")) for m in messages)


def has_forbidden(messages: list[dict[str, str]]) -> str | None:
    blob = json.dumps(messages).lower()
    for tok in FORBIDDEN_SUBSTRINGS:
        if tok in blob:
            return tok
    return None


def wrap_sql_block(sql: str) -> str:
    """Wrap raw SQL in a single ```sql block without modifying/canonicalizing the SQL."""
    s = sql.strip()
    if s.startswith("```") and s.endswith("```"):
        return s
    return f"```sql\n{s}\n```"


def shannon_entropy(counter: collections.Counter) -> float:
    tot = sum(counter.values())
    if tot == 0:
        return 0.0
    return -sum((c / tot) * math.log2(c / tot) for c in counter.values() if c > 0)


# =============================================================================
# Mode 1: --self-test
# =============================================================================
def run_self_test() -> int:
    tasks = build_all_tasks("all")
    train_doms = {d.name for d in get_domains("train")}
    val_doms = {d.name for d in get_domains("val")}
    overlap_doms = train_doms & val_doms

    print(
        f"=== SQL-v5 SELF-TEST | total_tasks={len(tasks)} "
        f"(train={sum(1 for t in tasks if t.split == 'train')}, val={sum(1 for t in tasks if t.split == 'val')}) | "
        f"train_domains={len(train_doms)}, val_domains={len(val_doms)} ==="
    )

    failures: list[str] = []
    if overlap_doms:
        failures.append(f"Train/val domain overlap: {sorted(overlap_doms)}")
    if len(train_doms) < 35 or len(val_doms) < 10:
        failures.append(f"Domain count gate missed: train={len(train_doms)} (need >=35), val={len(val_doms)} (need >=10)")
    if len(tasks) < 600:
        failures.append(f"Task count < 600: {len(tasks)}")

    # Check zero overlap with eval_sql_v1 and eval_sql_v2 table names
    eval_tables: set[str] = set()
    for fn in ("data/eval_sql_v1.jsonl", "data/eval_sql_v2.jsonl"):
        p = REPO_ROOT / fn
        if p.is_file():
            for line in p.read_text().splitlines():
                if not line.strip():
                    continue
                for m in re.findall(r"CREATE TABLE(?:\s+IF NOT EXISTS)?\s+[`\"']?([A-Za-z_][A-Za-z0-9_]*)", line, re.I):
                    eval_tables.add(m.lower())

    our_tables: set[str] = set()
    for d in get_domains("all"):
        our_tables.update(tbl.lower() for tbl in d.tables.values())
    tbl_overlap = our_tables & eval_tables
    if tbl_overlap:
        failures.append(f"Table name overlap with eval_sql_v1/v2: {sorted(tbl_overlap)}")

    skel_train = collections.Counter()
    alias_train = collections.Counter()
    arch_counts = collections.Counter()
    identical_db1_db2 = 0
    empty_results = 0
    overlong = 0
    forbidden_hits = 0

    for task in tasks:
        arch_counts[task.archetype] += 1
        msgs = [
            {"role": "system", "content": task.system_prompt},
            {"role": "user", "content": task.user_prompt},
            {"role": "assistant", "content": wrap_sql_block(task.oracle_sql)},
        ]
        bad = has_forbidden(msgs)
        if bad:
            forbidden_hits += 1
            failures.append(f"{task.task_id}: forbidden substring {bad!r}")
        if chat_char_len(msgs) > MAX_CHAT_CHARS:
            overlong += 1
            failures.append(f"{task.task_id}: chat len {chat_char_len(msgs)} > {MAX_CHAT_CHARS}")

        o1 = execute_on_db(
            task.oracle_sql, task.kind, task.schema_sql, task.db1_seed_sql,
            task.verify_sql, task.db1_post_action_sql, task.expect_returning,
        )
        o2 = execute_on_db(
            task.oracle_sql, task.kind, task.schema_sql, task.db2_seed_sql,
            task.verify_sql, task.db2_post_action_sql, task.expect_returning,
        )
        if not o1.ok or not o2.ok:
            failures.append(f"{task.task_id}: oracle execution failed (db1={o1.error!r}, db2={o2.error!r})")
            continue
        if not o1.rows or not o2.rows:
            empty_results += 1
            failures.append(f"{task.task_id}: empty oracle result (db1={len(o1.rows)}, db2={len(o2.rows)})")
        elif results_match(o1.rows, o2.rows, order_sensitive=task.order_sensitive):
            identical_db1_db2 += 1

        # Also verify oracle passes verify_candidate_sql round-trip
        vr = verify_candidate_sql(
            task.oracle_sql,
            kind=task.kind,
            schema_sql=task.schema_sql,
            db1_seed_sql=task.db1_seed_sql,
            db2_seed_sql=task.db2_seed_sql,
            oracle_sql=task.oracle_sql,
            order_sensitive=task.order_sensitive,
            verify_sql=task.verify_sql,
            db1_post_action_sql=task.db1_post_action_sql,
            db2_post_action_sql=task.db2_post_action_sql,
            expect_returning=task.expect_returning,
        )
        if not vr.passed:
            failures.append(f"{task.task_id}: self-verify failed: {vr.feedback}")

        if task.split == "train":
            skel_train[normalize_sql_skeleton(msgs[-1]["content"])] += 1
            alias_train.update(extract_sql_aliases(msgs[-1]["content"]))

    top_skels = skel_train.most_common(10)
    top_aliases = alias_train.most_common(8)
    tot_a = sum(alias_train.values())
    max_a_pct = 100.0 * top_aliases[0][1] / max(1, tot_a) if top_aliases else 0.0

    print(f"  archetypes ({len(arch_counts)}): {dict(sorted(arch_counts.items()))}")
    print(f"  train oracle unique skeletons: {len(skel_train)} | top5 counts: {[c for _, c in top_skels[:5]]}")
    print(f"  train oracle alias entropy: {shannon_entropy(alias_train):.2f} bits | top aliases: {top_aliases[:6]} (max={max_a_pct:.2f}%)")
    print(f"  checks: forbidden={forbidden_hits}, overlong={overlong}, empty_oracle={empty_results}, identical_db1_db2={identical_db1_db2}/{len(tasks)}")

    if failures:
        print(f"  [FAIL] {len(failures)} failures (showing first 15):")
        for f in failures[:15]:
            print(f"    - {f}")
        return 1

    print("  => SELF-TEST VERDICT: PASS (100% oracles verified on DB1 + DB2)\n")
    return 0


# =============================================================================
# Mode 2: --generate-stock (Stock Qwen3.5-9B Q8_0 Verified Self-Distillation)
# =============================================================================
def _detect_model_name(base_url: str, explicit_model: str | None) -> str:
    if explicit_model:
        return explicit_model
    url = base_url.rstrip("/") + "/models"
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = data.get("data") or []
            if models and isinstance(models[0], dict) and models[0].get("id"):
                return str(models[0]["id"])
    except Exception:
        pass
    return "Qwen3.5-9B"


def _call_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_tokens: int = 1024,
    disable_thinking: bool = True,
    timeout_s: int = 180,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(4):
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                parsed = json.loads(resp.read().decode("utf-8"))
                choice = (parsed.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                return str(msg.get("content") or "")
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            time.sleep(min(8.0, 1.5 * (attempt + 1)))
    raise RuntimeError(f"llama-server request failed after retries: {last_err}")


def _verify_task(task: SqlTask, sql: str) -> VerificationResult:
    return verify_candidate_sql(
        sql,
        kind=task.kind,
        schema_sql=task.schema_sql,
        db1_seed_sql=task.db1_seed_sql,
        db2_seed_sql=task.db2_seed_sql,
        oracle_sql=task.oracle_sql,
        order_sensitive=task.order_sensitive,
        verify_sql=task.verify_sql,
        db1_post_action_sql=task.db1_post_action_sql,
        db2_post_action_sql=task.db2_post_action_sql,
        expect_returning=task.expect_returning,
    )


def _attempt_turn2_repair(
    task: SqlTask,
    base_url: str,
    model: str,
    failed_sql: str,
    vr: VerificationResult,
    disable_thinking: bool,
) -> tuple[bool, str, str, VerificationResult]:
    """Turn-2 repair (repair@2 -> pass@1 distillation): show Stock its SQL + SQLite error/diff."""
    repair_user = (
        f"Your SQL failed verification against the SQLite 3.46+ test databases.\n\n"
        f"Failure details:\n{vr.feedback}\n\n"
        f"Please fix the SQL so it satisfies every requirement (including edge cases such as NULLs, "
        f"ties, empty groups, boundary dates, and zero denominators) and return ONLY the corrected SQL "
        f"inside a single ```sql code block."
    )
    repair_msgs = [
        {"role": "system", "content": task.system_prompt},
        {"role": "user", "content": task.user_prompt},
        {"role": "assistant", "content": wrap_sql_block(failed_sql)},
        {"role": "user", "content": repair_user},
    ]
    raw_rep = _call_chat_completion(
        base_url, model, repair_msgs,
        temperature=0.5, top_p=0.95, max_tokens=1024, disable_thinking=disable_thinking,
    )
    rep_sql = extract_sql_from_response(raw_rep)
    rep_vr = _verify_task(task, rep_sql)
    return rep_vr.passed, rep_sql, raw_rep, rep_vr


def _distill_single_task(
    task: SqlTask,
    base_url: str,
    model: str,
    disable_thinking: bool,
) -> dict[str, Any]:
    t0 = time.time()
    base_msgs = [
        {"role": "system", "content": task.system_prompt},
        {"role": "user", "content": task.user_prompt},
    ]

    attempts = 0
    best_fail: tuple[str, VerificationResult] | None = None
    last_error = ""

    # Stage 1: up to 4 candidates, escalating to 8 candidates if first 4 fail.
    for stage_end in (4, 8):
        while attempts < stage_end:
            attempts += 1
            try:
                raw = _call_chat_completion(
                    base_url, model, base_msgs,
                    temperature=0.7, top_p=0.95, max_tokens=1024,
                    disable_thinking=disable_thinking,
                )
            except Exception as exc:
                last_error = f"http_error: {exc}"
                continue

            cand_sql = extract_sql_from_response(raw)
            vr = _verify_task(task, cand_sql)
            if vr.passed:
                return {
                    "task_id": task.task_id,
                    "split": task.split,
                    "domain": task.domain,
                    "topology": task.topology,
                    "archetype": task.archetype,
                    "family": task.family,
                    "passed": True,
                    "via_repair": False,
                    "attempts": attempts,
                    "stock_sql": cand_sql,
                    "error_summary": None,
                    "elapsed_s": round(time.time() - t0, 2),
                }

            last_error = f"{vr.error_kind}: {vr.feedback[:240]}"
            if cand_sql:
                # Prefer candidates that executed cleanly (wrong_rows) over syntax errors for Turn-2 repair
                if best_fail is None or (best_fail[1].error_kind != "wrong_rows" and vr.error_kind == "wrong_rows"):
                    best_fail = (cand_sql, vr)

        # After failing 4 candidates (and again after 8 if a new failure occurred), try 1 Turn-2 repair
        if best_fail is not None:
            fail_sql, fail_vr = best_fail
            try:
                rep_ok, rep_sql, _, rep_vr = _attempt_turn2_repair(
                    task, base_url, model, fail_sql, fail_vr, disable_thinking,
                )
                if rep_ok:
                    # Save fixed SQL as single-turn pass@1 target, verbatim (NO canonicalization!)
                    return {
                        "task_id": task.task_id,
                        "split": task.split,
                        "domain": task.domain,
                        "topology": task.topology,
                        "archetype": task.archetype,
                        "family": task.family,
                        "passed": True,
                        "via_repair": True,
                        "attempts": attempts,
                        "stock_sql": rep_sql,
                        "error_summary": None,
                        "elapsed_s": round(time.time() - t0, 2),
                    }
                last_error = f"repair_failed({rep_vr.error_kind}): {rep_vr.feedback[:240]}"
            except Exception as exc:
                last_error = f"repair_http_error: {exc}"
            best_fail = None  # don't repair the exact same failure twice

    return {
        "task_id": task.task_id,
        "split": task.split,
        "domain": task.domain,
        "topology": task.topology,
        "archetype": task.archetype,
        "family": task.family,
        "passed": False,
        "via_repair": False,
        "attempts": attempts,
        "stock_sql": None,
        "error_summary": last_error,
        "elapsed_s": round(time.time() - t0, 2),
    }


def run_generate_stock(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing cache for resume
    attempted: dict[str, dict[str, Any]] = {}
    if out_path.is_file():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                tid = rec.get("task_id")
                if tid:
                    attempted[tid] = rec
            except json.JSONDecodeError:
                continue

    all_tasks = build_all_tasks(args.split)
    pending: list[SqlTask] = []
    for task in all_tasks:
        prev = attempted.get(task.task_id)
        if prev is None:
            pending.append(task)
        elif args.retry_failed and not prev.get("passed"):
            pending.append(task)

    if args.limit is not None and args.limit > 0:
        pending = pending[: args.limit]

    model = _detect_model_name(args.base_url, args.model)
    print(
        f"=== SQL-v5 STOCK SELF-DISTILLATION ===\n"
        f"  base_url={args.base_url} | model={model} | workers={args.workers} | split={args.split}\n"
        f"  total_tasks={len(all_tasks)} | already_cached={len(attempted)} | pending={len(pending)} | out={out_path}"
    )
    if not pending:
        print("  Nothing to run (all requested tasks are already cached).")
        return 0

    lock = threading.Lock()
    stats = {"done": 0, "passed": 0, "repair": 0, "failed": 0}
    disable_thinking = not args.allow_thinking

    with out_path.open("a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(_distill_single_task, task, args.base_url, model, disable_thinking): task
                for task in pending
            }
            for fut in concurrent.futures.as_completed(futs):
                task = futs[fut]
                try:
                    rec = fut.result()
                except Exception as exc:
                    rec = {
                        "task_id": task.task_id,
                        "split": task.split,
                        "domain": task.domain,
                        "topology": task.topology,
                        "archetype": task.archetype,
                        "family": task.family,
                        "passed": False,
                        "via_repair": False,
                        "attempts": 0,
                        "stock_sql": None,
                        "error_summary": f"worker_exception: {exc}",
                        "elapsed_s": 0.0,
                    }
                with lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    stats["done"] += 1
                    if rec["passed"]:
                        stats["passed"] += 1
                        if rec.get("via_repair"):
                            stats["repair"] += 1
                    else:
                        stats["failed"] += 1
                    if stats["done"] % 5 == 0 or stats["done"] == len(pending):
                        rate = 100.0 * stats["passed"] / max(1, stats["done"])
                        print(
                            f"  [{stats['done']}/{len(pending)}] passed={stats['passed']} "
                            f"(repair@2={stats['repair']}) failed={stats['failed']} "
                            f"pass_rate={rate:.1f}% | last={task.task_id} ({'OK' if rec['passed'] else 'FAIL'})",
                            flush=True,
                        )

    print(
        f"=== DONE | processed={stats['done']} passed={stats['passed']} "
        f"(via_repair={stats['repair']}) failed={stats['failed']} ==="
    )
    return 0


# =============================================================================
# Mode 3: --assemble (1,040 replay + 400 Stock + 160 authored | 160 disjoint val)
# =============================================================================
def _load_v3_replay_pool(replay_bundle: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with tarfile.open(replay_bundle, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile() or not m.name.endswith(".jsonl"):
                continue
            fobj = tf.extractfile(m)
            if fobj is None:
                continue
            for line in fobj:
                if not line.strip():
                    continue
                rows.append(json.loads(line))
    return rows


def _select_replay_rows(
    raw_replay: list[dict[str, Any]],
    target: int,
    seed: int,
    global_hashes: set[str],
    global_skels: collections.Counter,
    global_fams: collections.Counter,
    global_aliases: collections.Counter,
    max_per_skel: int = 14,
    max_per_fam: int = 40,
    max_single_1letter_share: float = 0.125,
) -> list[dict[str, Any]]:
    """Filter, dedupe, skeleton-cap, and alias-rebalance replay rows from knurl_sql_v3."""
    rng = random.Random(seed)
    candidates: list[tuple[dict[str, Any], str, str, str, list[str], bool]] = []
    local_seen: set[str] = set()

    for r in raw_replay:
        msgs = r.get("messages") or []
        if len(msgs) < 2:
            continue
        if chat_char_len(msgs) > MAX_CHAT_CHARS:
            continue
        if has_forbidden(msgs) is not None:
            continue
        h = message_hash(msgs)
        if h in local_seen or h in global_hashes:
            continue
        local_seen.add(h)

        orig_fam = str(r.get("family") or r.get("family_id") or r.get("category") or "misc")
        fam = f"replay_{orig_fam}"
        ans = msgs[-1]["content"]
        skel = normalize_sql_skeleton(ans)
        aliases = extract_sql_aliases(ans)
        has_a = "a" in aliases
        candidates.append((r, h, fam, skel, aliases, has_a))

    rng.shuffle(candidates)
    # Sort so rows WITHOUT concentrated 1-letter alias 'a' are considered first,
    # while still keeping a healthy mix of wide & v1/v2 categories.
    no_a = [c for c in candidates if not c[5]]
    with_a = [c for c in candidates if c[5]]

    selected: list[dict[str, Any]] = []

    def _try_add(pool: list[tuple[dict[str, Any], str, str, str, list[str], bool]], enforce_alias_cap: bool) -> None:
        for r, h, fam, skel, aliases, _ in pool:
            if len(selected) >= target:
                break
            if h in global_hashes:
                continue
            if global_skels[skel] >= max_per_skel:
                continue
            if global_fams[fam] >= max_per_fam:
                continue
            if enforce_alias_cap and aliases:
                # Check if adding this row pushes any 1-letter alias above max_single_1letter_share
                tot_after = sum(global_aliases.values()) + len(aliases)
                if tot_after >= 100:
                    bad_alias = False
                    for al in set(aliases):
                        if len(al) == 1:
                            new_cnt = global_aliases[al] + aliases.count(al)
                            if (new_cnt / tot_after) > max_single_1letter_share:
                                bad_alias = True
                                break
                    if bad_alias:
                        continue

            row_out = {
                "task_id": r.get("task_id") or f"replay_{len(selected):04d}",
                "family": fam,
                "source": "replay",
                "category": r.get("category") or "replay_sql",
                "messages": r["messages"],
            }
            selected.append(row_out)
            global_hashes.add(h)
            global_skels[skel] += 1
            global_fams[fam] += 1
            global_aliases.update(aliases)

    # Pass 1: clean selection preferring non-'a' rows first, then balanced 'a' rows under alias cap
    _try_add(no_a, enforce_alias_cap=True)
    _try_add(with_a, enforce_alias_cap=True)
    # Pass 2 (if still slightly short): relax skeleton cap up to 18 (still 1.125% <= 1.8% gate)
    if len(selected) < target:
        old_max = max_per_skel
        max_per_skel = 18
        _try_add(no_a + with_a, enforce_alias_cap=True)
        max_per_skel = old_max

    if len(selected) < target:
        raise RuntimeError(f"Replay selector only found {len(selected)}/{target} qualifying rows from v3 bundle.")
    return selected


def _task_to_row(task: SqlTask, sql: str, source: str, via_repair: bool = False) -> dict[str, Any]:
    return {
        "task_id": task.task_id,
        "family": task.family,
        "domain": task.domain,
        "topology": task.topology,
        "archetype": task.archetype,
        "difficulty": task.difficulty,
        "source": source,
        "via_repair": via_repair,
        "messages": [
            {"role": "system", "content": task.system_prompt},
            {"role": "user", "content": task.user_prompt},
            {"role": "assistant", "content": wrap_sql_block(sql)},
        ],
    }


def _load_stock_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    """Load latest cache record per task_id (last line wins on resume/retry)."""
    latest: dict[str, dict[str, Any]] = {}
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        tid = rec.get("task_id")
        if tid:
            latest[tid] = rec
    return latest


def run_assemble(args: argparse.Namespace) -> int:
    stock_cache_path = Path(args.stock_cache)
    replay_bundle_path = Path(args.replay_bundle)
    out_bundle_path = Path(args.out_bundle)

    if not stock_cache_path.is_file():
        raise FileNotFoundError(f"Stock cache not found: {stock_cache_path}")
    if not replay_bundle_path.is_file():
        raise FileNotFoundError(f"Replay bundle not found: {replay_bundle_path}")

    all_tasks = build_all_tasks("all")
    train_tasks = [t for t in all_tasks if t.split == "train"]
    val_tasks = [t for t in all_tasks if t.split == "val"]
    train_by_id = {t.task_id: t for t in train_tasks}

    cache = _load_stock_cache(stock_cache_path)
    rng = random.Random(args.seed)

    global_hashes: set[str] = set()
    global_skels: collections.Counter = collections.Counter()
    global_fams: collections.Counter = collections.Counter()
    global_aliases: collections.Counter = collections.Counter()

    # 1. Select 1,040 audited replay rows (65%)
    raw_replay = _load_v3_replay_pool(replay_bundle_path)
    replay_rows = _select_replay_rows(
        raw_replay,
        target=TARGET_TRAIN_REPLAY,
        seed=args.seed,
        global_hashes=global_hashes,
        global_skels=global_skels,
        global_fams=global_fams,
        global_aliases=global_aliases,
        max_per_skel=14,
        max_per_fam=40,
        max_single_1letter_share=0.135,
    )

    # 2. Verify & select 400 Stock-verified train rows (25%)
    stock_candidates: list[tuple[SqlTask, str, bool]] = []
    stock_failed_ids: set[str] = set()
    for tid, rec in cache.items():
        task = train_by_id.get(tid)
        if task is None:
            continue
        if not rec.get("passed") or not rec.get("stock_sql"):
            stock_failed_ids.add(tid)
            continue
        sql = str(rec["stock_sql"])
        row = _task_to_row(task, sql, "stock_verified", via_repair=bool(rec.get("via_repair", False)))
        if chat_char_len(row["messages"]) > MAX_CHAT_CHARS or has_forbidden(row["messages"]) is not None:
            continue
        # Re-verify against DB1 + DB2 during assembly so cache can never slip unverified SQL!
        vr = _verify_task(task, sql)
        if not vr.passed:
            continue
        stock_candidates.append((task, sql, bool(rec.get("via_repair", False))))

    rng.shuffle(stock_candidates)

    # Diversity-aware greedy selection of 400 Stock rows:
    # Score candidates to minimize skeleton collision, balance domains/archetypes, and avoid 1-letter alias spikes.
    stock_rows: list[dict[str, Any]] = []
    used_train_task_ids: set[str] = set()
    dom_counts: collections.Counter = collections.Counter()
    arch_counts: collections.Counter = collections.Counter()
    remaining_stock = list(stock_candidates)

    while len(stock_rows) < TARGET_TRAIN_STOCK and remaining_stock:
        best_idx = -1
        best_score = (10**9, 10**9, 10**9, 10**9)
        tot_aliases = max(1, sum(global_aliases.values()))
        for idx, (task, sql, via_rep) in enumerate(remaining_stock):
            row = _task_to_row(task, sql, "stock_verified", via_repair=via_rep)
            h = message_hash(row["messages"])
            if h in global_hashes:
                continue
            skel = normalize_sql_skeleton(row["messages"][-1]["content"])
            if global_skels[skel] >= 18:
                continue
            al = extract_sql_aliases(row["messages"][-1]["content"])
            # Penalty if row introduces a 1-letter alias already near 14%
            alias_pen = 0
            for x in set(al):
                if len(x) == 1 and ((global_aliases[x] + al.count(x)) / (tot_aliases + len(al))) > 0.142:
                    alias_pen += 10
            sc = (alias_pen, global_skels[skel], dom_counts[task.domain], arch_counts[task.archetype])
            if sc < best_score:
                best_score = sc
                best_idx = idx
        if best_idx < 0:
            break
        task, sql, via_rep = remaining_stock.pop(best_idx)
        row = _task_to_row(task, sql, "stock_verified", via_repair=via_rep)
        h = message_hash(row["messages"])
        skel = normalize_sql_skeleton(row["messages"][-1]["content"])
        al = extract_sql_aliases(row["messages"][-1]["content"])
        stock_rows.append(row)
        used_train_task_ids.add(task.task_id)
        global_hashes.add(h)
        global_skels[skel] += 1
        global_fams[task.family] += 1
        global_aliases.update(al)
        dom_counts[task.domain] += 1
        arch_counts[task.archetype] += 1

    if len(stock_rows) < TARGET_TRAIN_STOCK:
        raise RuntimeError(
            f"Only {len(stock_rows)}/{TARGET_TRAIN_STOCK} verified Stock train rows available in {stock_cache_path}. "
            f"Run --generate-stock on more train tasks first!"
        )

    # 3. Select 160 independently authored hard rows (10%) from unused train tasks
    # Priority: (1) tasks Stock failed, (2) hard archetypes, (3) lowest skeleton count & domain balance
    unused_train = [t for t in train_tasks if t.task_id not in used_train_task_ids]
    authored_rows: list[dict[str, Any]] = []
    remaining_unused = list(unused_train)

    while len(authored_rows) < TARGET_TRAIN_AUTHORED and remaining_unused:
        best_idx = -1
        best_score = (10**9, 10**9, 10**9, 10**9)
        for idx, task in enumerate(remaining_unused):
            row = _task_to_row(task, task.oracle_sql, "authored", via_repair=False)
            h = message_hash(row["messages"])
            if h in global_hashes:
                continue
            skel = normalize_sql_skeleton(row["messages"][-1]["content"])
            if global_skels[skel] >= 18:
                continue
            stock_fail_prio = 0 if task.task_id in stock_failed_ids else 1
            diff_prio = 0 if task.difficulty == "hard" else 1
            sc = (stock_fail_prio, diff_prio, global_skels[skel], dom_counts[task.domain])
            if sc < best_score:
                best_score = sc
                best_idx = idx
        if best_idx < 0:
            break
        task = remaining_unused.pop(best_idx)
        vr = _verify_task(task, task.oracle_sql)
        if not vr.passed:
            continue
        row = _task_to_row(task, task.oracle_sql, "authored", via_repair=False)
        h = message_hash(row["messages"])
        skel = normalize_sql_skeleton(row["messages"][-1]["content"])
        al = extract_sql_aliases(row["messages"][-1]["content"])
        authored_rows.append(row)
        used_train_task_ids.add(task.task_id)
        global_hashes.add(h)
        global_skels[skel] += 1
        global_fams[task.family] += 1
        global_aliases.update(al)
        dom_counts[task.domain] += 1
        arch_counts[task.archetype] += 1

    if len(authored_rows) < TARGET_TRAIN_AUTHORED:
        raise RuntimeError(f"Only assembled {len(authored_rows)}/{TARGET_TRAIN_AUTHORED} authored hard rows.")

    train_rows = replay_rows + stock_rows + authored_rows
    rng.shuffle(train_rows)

    # 4. Build 160 completely disjoint val rows from the 10 held-out val domains
    val_rows: list[dict[str, Any]] = []
    for task in val_tasks[:TARGET_VAL]:
        cached_val = cache.get(task.task_id)
        use_sql = task.oracle_sql
        val_src = "authored"
        val_rep = False
        if cached_val and cached_val.get("passed") and cached_val.get("stock_sql"):
            cand_sql = str(cached_val["stock_sql"])
            if _verify_task(task, cand_sql).passed:
                use_sql = cand_sql
                val_src = "stock_verified"
                val_rep = bool(cached_val.get("via_repair", False))
        else:
            vr = _verify_task(task, use_sql)
            if not vr.passed:
                raise RuntimeError(f"Val task oracle failed: {task.task_id}: {vr.feedback}")
        row = _task_to_row(task, use_sql, val_src, via_repair=val_rep)
        if has_forbidden(row["messages"]) is not None or chat_char_len(row["messages"]) > MAX_CHAT_CHARS:
            raise RuntimeError(f"Val task failed cleanliness/length gate: {task.task_id}")
        val_rows.append(row)

    if len(val_rows) != TARGET_VAL:
        raise RuntimeError(f"Expected {TARGET_VAL} val rows, got {len(val_rows)}")

    # Final pre-write verification of Astra Round 2 gates
    tot_a = sum(global_aliases.values())
    top_a = global_aliases.most_common(5)
    max_a_pct = 100.0 * top_a[0][1] / max(1, tot_a) if top_a else 0.0
    max_1let_pct = max(
        (100.0 * c / max(1, tot_a) for al, c in global_aliases.items() if len(al) == 1),
        default=0.0,
    )
    max_skel_cnt = global_skels.most_common(1)[0][1]
    top10_skel_cnt = sum(c for _, c in global_skels.most_common(10))
    max_fam_cnt = global_fams.most_common(1)[0][1]
    val_fams = {r["family"] for r in val_rows}
    fam_overlap = set(global_fams.keys()) & val_fams

    summary = {
        "bundle": out_bundle_path.name,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "sources_train": dict(collections.Counter(r["source"] for r in train_rows)),
        "sources_val": dict(collections.Counter(r["source"] for r in val_rows)),
        "stock_via_repair_train": sum(1 for r in stock_rows if r.get("via_repair")),
        "train_domains_new": len({r["domain"] for r in stock_rows + authored_rows}),
        "val_domains_held_out": len({r["domain"] for r in val_rows}),
        "unique_skeletons_train": len(global_skels),
        "max_skeleton_pct": round(100.0 * max_skel_cnt / len(train_rows), 2),
        "top10_skeleton_pct": round(100.0 * top10_skel_cnt / len(train_rows), 2),
        "max_family_pct": round(100.0 * max_fam_cnt / len(train_rows), 2),
        "train_val_family_overlap": len(fam_overlap),
        "sql_alias_entropy": round(shannon_entropy(global_aliases), 3),
        "max_alias_pct": round(max_a_pct, 2),
        "max_1letter_alias_pct": round(max_1let_pct, 2),
        "top_aliases": top_a,
    }

    if fam_overlap:
        raise RuntimeError(f"Train/val family overlap detected: {sorted(fam_overlap)[:5]}")
    if max_1let_pct > 15.0:
        raise RuntimeError(f"1-letter SQL alias concentration {max_1let_pct:.2f}% exceeds 15.0% gate! top={top_a}")

    out_bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_bundle_path, "w:gz") as tf:
        for fname, content in (
            ("sql_v5_r2_train.jsonl", "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n"),
            ("sql_v5_r2_val.jsonl", "\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n"),
            ("sql_v5_r2_summary.json", json.dumps(summary, indent=2) + "\n"),
        ):
            raw_bytes = content.encode("utf-8")
            ti = tarfile.TarInfo(name=fname)
            ti.size = len(raw_bytes)
            ti.mtime = int(time.time())
            tf.addfile(ti, io.BytesIO(raw_bytes))

    print(f"=== ASSEMBLED: {out_bundle_path} ===")
    print(json.dumps(summary, indent=2))
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Clean-room Stock Qwen3.5-9B SQL-v5 Self-Distillation & Bundle Assembler")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="Verify all 800 task oracles locally against DB1 & DB2")
    mode.add_argument("--generate-stock", action="store_true", help="Sample & verify Stock Qwen3.5-9B Q8_0 completions via llama-server")
    mode.add_argument("--assemble", action="store_true", help="Assemble 1,600 train + 160 disjoint val SQL-v5 R2 bundle")

    # --generate-stock options
    ap.add_argument("--base-url", default="http://127.0.0.1:8090/v1", help="OpenAI-compatible llama-server base URL")
    ap.add_argument("--out", default="data/sql_v5_stock_cache.jsonl", help="Output JSONL cache path for --generate-stock")
    ap.add_argument("--workers", type=int, default=4, help="Concurrent worker threads for --generate-stock")
    ap.add_argument("--limit", type=int, default=None, help="Optional limit on number of pending tasks to run")
    ap.add_argument("--model", default=None, help="Optional explicit model ID (auto-detected from /v1/models if omitted)")
    ap.add_argument("--split", choices=("all", "train", "val"), default="all", help="Which task split to distill")
    ap.add_argument("--retry-failed", action="store_true", help="Re-attempt previously failed task_ids in --out cache")
    ap.add_argument("--allow-thinking", action="store_true", help="Do not pass enable_thinking=false to llama-server")

    # --assemble options
    ap.add_argument("--stock-cache", default="data/sql_v5_stock_cache.jsonl", help="Stock verification cache JSONL for --assemble")
    ap.add_argument("--replay-bundle", default=str(REPO_ROOT / "dist" / "knurl_sql_v3_bundle.tar.gz"), help="Audited v3 replay bundle")
    ap.add_argument("--out-bundle", default=str(REPO_ROOT / "dist" / "knurl_sql_v5_r2_bundle.tar.gz"), help="Output .tar.gz bundle path")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic assembly seed")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        sys.exit(run_self_test())
    elif args.generate_stock:
        sys.exit(run_generate_stock(args))
    elif args.assemble:
        sys.exit(run_assemble(args))


if __name__ == "__main__":
    main()
