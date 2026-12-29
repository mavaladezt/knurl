#!/usr/bin/env python3
"""Clean-room Stock Qwen3.5-9B Q8_0 Verified Self-Distillation generator & assembler for Diff-R2.

Implements Astra's Round 2 Diff-R2 Recipe (1,280 train + 128 disjoint val):
  - 512 audited replay rows (40%) from dist/knurl_diff_v2_bundle.tar.gz
  - 576 Stock Qwen3.5-9B Q8_0 verified self-distilled rows (45%):
      * 40% unified_diff (230)
      * 30% whole_file surgical edit (173) — CanItEdit prompt alignment
      * 30% search_replace / diff-edit (173) — eval_diff_v2 protocol alignment
  - 192 independently authored hard multi-hunk edits (15%):
      * 40% unified_diff (77) / 30% whole_file (58) / 30% search_replace (57)
  - 128 disjoint val rows from 10 completely held-out codebases/families

Usage:
  1) Local self-test (verify reference edits against real compilers & tests):
     python3 data/build_diff_r2_selfdistill.py --self-test

  2) Stock Qwen3.5-9B Q8_0 verified self-distillation (on Ubuntu with llama-server):
     python3 data/build_diff_r2_selfdistill.py --generate-stock \\
       --base-url http://127.0.0.1:8090/v1 \\
       --out data/diff_r2_stock_cache.jsonl --workers 4

  3) Assemble & bundle Diff-R2 tar.gz:
     python3 data/build_diff_r2_selfdistill.py --assemble \\
       --stock-cache data/diff_r2_stock_cache.jsonl \\
       --out-bundle dist/knurl_diff_r2_bundle.tar.gz --strict-stock
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import io
import json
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

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from diff_r2_lib import (  # noqa: E402
    FORBIDDEN_SUBSTRINGS,
    LANGUAGES,
    MAX_CHAT_CHARS,
    PROTOCOLS,
    EditTask,
    all_specs,
    build_all_tasks,
    build_messages,
    build_repair_feedback,
    detect_toolchains,
    format_reference_answer,
    run_code_tests,
    verify_candidate,
)

DEFAULT_REPLAY_BUNDLE = REPO_ROOT / "dist" / "knurl_diff_v2_bundle.tar.gz"
DEFAULT_OUT_BUNDLE = REPO_ROOT / "dist" / "knurl_diff_r2_bundle.tar.gz"

# Exact Diff-R2 Recipe targets
TRAIN_REPLAY_TARGET = 512
TRAIN_STOCK_TARGET = 576
TRAIN_HARD_TARGET = 192
TRAIN_TOTAL = TRAIN_REPLAY_TARGET + TRAIN_STOCK_TARGET + TRAIN_HARD_TARGET  # 1280
VAL_TOTAL = 128

STOCK_PROTOCOL_TARGETS = {
    "unified_diff": 230,   # 39.93% (~40%)
    "whole_file": 173,     # 30.03% (~30%)
    "search_replace": 173, # 30.03% (~30%)
}
HARD_PROTOCOL_TARGETS = {
    "unified_diff": 77,    # 40.10% (~40%)
    "whole_file": 58,      # 30.21% (~30%)
    "search_replace": 57,  # 29.69% (~30%)
}
VAL_PROTOCOL_TARGETS = {
    "unified_diff": 51,    # 39.84% (~40%)
    "whole_file": 39,      # 30.47% (~30%)
    "search_replace": 38,  # 29.69% (~30%)
}

MAX_FAMILY_SHARE = 0.045  # Strict 4.5% cap (below audit's 5.0% gate)
MAX_FAMILY_ROWS = int(TRAIN_TOTAL * MAX_FAMILY_SHARE)  # 57 rows

SEED = 20261222


def _msg_chars(messages: list[dict[str, str]]) -> int:
    return sum(len(m.get("content", "")) for m in messages)


def _msg_hash(messages: list[dict[str, str]]) -> str:
    norm = re.sub(r"\s+", " ", json.dumps(messages))
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _has_forbidden(messages: list[dict[str, str]]) -> str | None:
    blob = json.dumps(messages).lower()
    for tok in FORBIDDEN_SUBSTRINGS:
        if tok in blob:
            return tok
    return None


def _canonicalize_verified_answer(task: EditTask, proto: str, raw: str, applied_code: str | None) -> str:
    """Canonicalize exact protocol header/hunk line numbers while keeping 100% of Stock's verified edit."""
    if proto == "search_replace":
        # Extract the ```diff-edit block and ensure every bare '<<<<<<< SEARCH' includes task.file_path
        text = (raw or "").strip()
        m = re.search(r"```diff-edit\n(.*?)\n```", text, re.DOTALL)
        body = m.group(1) if m else text
        fixed_lines = [
            f"<<<<<<< SEARCH {task.file_path}" if ln.strip() == "<<<<<<< SEARCH" else ln
            for ln in body.split("\n")
        ]
        return "```diff-edit\n" + "\n".join(fixed_lines) + "\n```"
    if proto == "unified_diff" and applied_code is not None:
        import difflib
        old_lines = task.original_code.splitlines(keepends=True)
        new_lines = applied_code.splitlines(keepends=True)
        if old_lines and not old_lines[-1].endswith("\n"):
            old_lines[-1] += "\n"
        if new_lines and not new_lines[-1].endswith("\n"):
            new_lines[-1] += "\n"
        diff_lines = list(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"a/{task.file_path}",
                tofile=f"b/{task.file_path}",
                n=3,
            )
        )
        return "```diff\n" + "".join(diff_lines).rstrip("\n") + "\n```"
    return raw


def _det_rank(key: str, salt: str = "diff_r2") -> str:
    return hashlib.sha256(f"{salt}:{key}".encode("utf-8")).hexdigest()


def _assign_protocol_for_index(idx: int) -> str:
    """Deterministic 40/30/30 protocol cycle (4 unified_diff, 3 whole_file, 3 search_replace per 10)."""
    r = idx % 10
    if r in (0, 2, 5, 8):
        return "unified_diff"
    if r in (1, 4, 7):
        return "whole_file"
    return "search_replace"


def partition_task_pools(all_tasks: list[EditTask]) -> tuple[list[EditTask], list[EditTask], list[EditTask]]:
    """Split generated tasks deterministically into:
      1) hard_pool: reserved train 2-hunk & 3-hunk tasks for the 192 authored hard rows
      2) stock_pool: disjoint train 1/2/3-hunk tasks for Stock Qwen3.5-9B self-distillation
      3) val_pool: completely held-out val tasks from the 10 val-only families
    """
    train_tasks = [t for t in all_tasks if t.split == "train"]
    val_tasks = [t for t in all_tasks if t.split == "val"]

    by_fam: dict[str, list[EditTask]] = collections.defaultdict(list)
    for t in train_tasks:
        by_fam[t.family].append(t)

    hard_pool: list[EditTask] = []
    stock_pool: list[EditTask] = []
    for fam in sorted(by_fam):
        fam_tasks = sorted(by_fam[fam], key=lambda t: _det_rank(t.task_id, "pool"))
        # Reserve 6 hard multi-hunk (preferring 3-hunk and 2-hunk) per train family = 270 hard candidates
        multi = [t for t in fam_tasks if t.num_hunks >= 2]
        multi.sort(key=lambda t: (-t.num_hunks, _det_rank(t.task_id, "hard")))
        reserved_ids = {t.task_id for t in multi[:6]}
        for t in fam_tasks:
            if t.task_id in reserved_ids:
                hard_pool.append(t)
            else:
                stock_pool.append(t)

    # Sort pools interleaved across families and hunk counts for smooth stratified processing
    hard_pool.sort(key=lambda t: (_det_rank(t.task_id, "hard_ord")))
    stock_pool.sort(key=lambda t: (_det_rank(t.task_id, "stock_ord")))
    val_pool = sorted(val_tasks, key=lambda t: _det_rank(t.task_id, "val_ord"))
    return hard_pool, stock_pool, val_pool


# ---------------------------------------------------------------------------
# 1. Self-Test Mode (Real compilers & test suites across all 55 codebases)
# ---------------------------------------------------------------------------

def run_self_test(jobs: int = 6, full: bool = False, require_all_toolchains: bool = False) -> int:
    specs = all_specs()
    tasks = build_all_tasks()
    tools = detect_toolchains()

    print("=== DIFF-R2 SELF-TEST ===")
    print(f"Codebases: {len(specs)} (train={sum(s.split == 'train' for s in specs)}, val={sum(s.split == 'val' for s in specs)})")
    print(f"Total unique EditTasks: {len(tasks)} (train={sum(t.split == 'train' for t in tasks)}, val={sum(t.split == 'val' for t in tasks)})")
    print("Detected toolchains:")
    for lang in LANGUAGES:
        print(f"  {lang:10s}: {tools[lang]}")

    # Check codebase line counts & forbidden terms
    line_counts = [len(s.base_code.splitlines()) for s in specs]
    print(f"Base file line counts: min={min(line_counts)} median={sorted(line_counts)[len(line_counts)//2]} max={max(line_counts)}")
    for s in specs:
        low = s.base_code.lower()
        for tok in FORBIDDEN_SUBSTRINGS:
            if tok in low:
                print(f"[FAIL] Forbidden token {tok!r} in codebase {s.family}")
                return 1

    # Select tasks to live-verify:
    # Default: all single-hunk tasks (275) + 1 two-hunk + 1 three-hunk per codebase (110) = 385 tasks
    # Full: all 1,375 tasks
    if full:
        selected = tasks
    else:
        by_fam: dict[str, list[EditTask]] = collections.defaultdict(list)
        for t in tasks:
            by_fam[t.family].append(t)
        selected = []
        for fam in sorted(by_fam):
            ft = by_fam[fam]
            selected.extend(t for t in ft if t.num_hunks == 1)
            two = [t for t in ft if t.num_hunks == 2]
            three = [t for t in ft if t.num_hunks == 3]
            if two:
                selected.append(two[0])
            if three:
                selected.append(three[0])

    print(f"Verifying {len(selected)} tasks across all 3 protocols (unified_diff, whole_file, search_replace)...", flush=True)

    def _check_one(task: EditTask) -> tuple[str, str, bool, bool, str]:
        # 1) Apply & surgical check for all 3 protocols (always runs even if toolchain missing)
        applied_codes: dict[str, str] = {}
        for proto in PROTOCOLS:
            ref = format_reference_answer(task, proto)
            msgs = build_messages(task, proto) + [{"role": "assistant", "content": ref}]
            if _msg_chars(msgs) > MAX_CHAT_CHARS:
                return task.language, task.task_id, False, False, f"{proto}: exceeds {MAX_CHAT_CHARS} chars ({_msg_chars(msgs)})"
            bad = _has_forbidden(msgs)
            if bad:
                return task.language, task.task_id, False, False, f"{proto}: forbidden term {bad}"
            # Verify patch application + surgical check
            from diff_r2_lib.verifier import apply_candidate
            code, res = apply_candidate(task, proto, ref)
            if code is None or not res.patch_applied or not res.surgical_ok:
                return task.language, task.task_id, False, False, f"{proto}: apply failed: {res.error}"
            applied_codes[proto] = code

        # Ensure unified_diff, whole_file, and search_replace produce identical target code
        if not (applied_codes["unified_diff"] == applied_codes["whole_file"] == applied_codes["search_replace"]):
            return task.language, task.task_id, False, False, "protocol mismatch in applied target code"

        # 2) Run real toolchain on target_code (positive test)
        c_ok, t_ok, stderr, stdout, skipped = run_code_tests(
            task.language, task.file_path, applied_codes["unified_diff"], task.test_code
        )
        if skipped:
            return task.language, task.task_id, True, True, "skipped_toolchain"
        if not c_ok or not t_ok:
            return task.language, task.task_id, False, False, f"target failed (compile={c_ok}, test={t_ok}): {(stderr or stdout)[-400:]}"

        # 3) Negative non-triviality check on single-hunk tasks: base_code MUST fail the task's tests!
        if task.num_hunks == 1:
            bc_ok, bt_ok, _, _, _ = run_code_tests(
                task.language, task.file_path, task.original_code, task.test_code
            )
            if bc_ok and bt_ok:
                return task.language, task.task_id, False, False, "trivial test: unmodified base_code unexpectedly passed tests!"

        return task.language, task.task_id, True, False, ""

    stats = {lang: {"total": 0, "pass": 0, "skipped": 0, "fail": 0} for lang in LANGUAGES}
    failures: list[tuple[str, str, str]] = []
    t0 = time.perf_counter()

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
        for i, (lang, tid, ok, skipped, err) in enumerate(ex.map(_check_one, selected), 1):
            stats[lang]["total"] += 1
            if skipped:
                stats[lang]["skipped"] += 1
            elif ok:
                stats[lang]["pass"] += 1
            else:
                stats[lang]["fail"] += 1
                failures.append((lang, tid, err))
            if i % 50 == 0 or i == len(selected):
                print(f"  progress: {i}/{len(selected)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    print("\nPer-language self-test summary:")
    any_skipped = False
    for lang in LANGUAGES:
        st = stats[lang]
        live = st["total"] - st["skipped"]
        if st["skipped"] > 0:
            any_skipped = True
        rate = (100.0 * st["pass"] / live) if live > 0 else 0.0
        status = f"{st['pass']}/{live} ({rate:.1f}%)" if live > 0 else f"SKIPPED ({st['skipped']} patch-only verified)"
        print(f"  {lang:10s}: {status} | fail={st['fail']}")

    if failures:
        print(f"\n[FAIL] {len(failures)} task verification failures (showing first 15):")
        for lang, tid, err in failures[:15]:
            print(f"  - [{lang}] {tid}: {err}")
        return 1
    if require_all_toolchains and any_skipped:
        print("\n[FAIL] --require-all-toolchains set but some toolchains were skipped.")
        return 1

    print("\n=> SELF-TEST PASS")
    return 0


# ---------------------------------------------------------------------------
# 2. Stock Qwen3.5-9B Q8_0 Self-Distillation Generator (--generate-stock)
# ---------------------------------------------------------------------------

def _http_json(url: str, payload: dict[str, Any] | None = None, api_key: str = "local", timeout: float = 180.0) -> dict[str, Any]:
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _detect_model(base_url: str, api_key: str) -> str:
    body = _http_json(f"{base_url.rstrip('/')}/models", payload=None, api_key=api_key, timeout=20.0)
    models = body.get("data") or []
    if not models:
        raise RuntimeError(f"No models returned from {base_url}/models")
    return str(models[0]["id"])


def _strip_think_blocks(text: str) -> str:
    """Strip any accidental <think>...</think> reasoning wrapper if the server emits it."""
    if "<think>" in text and "</think>" in text:
        text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL)
    return text.strip()


def _sample_chat(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
    timeout: float,
) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    body = _http_json(f"{base_url.rstrip('/')}/chat/completions", payload=payload, api_key=api_key, timeout=timeout)
    content = body["choices"][0]["message"].get("content") or ""
    return _strip_think_blocks(content)


def run_generate_stock(args: argparse.Namespace) -> int:
    all_tasks = build_all_tasks()
    _, stock_pool, _ = partition_task_pools(all_tasks)

    model = args.model or _detect_model(args.base_url, args.api_key)
    print(f"[generate-stock] endpoint={args.base_url} model={model} pool={len(stock_pool)}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load resumable cache
    done_ids: set[str] = set()
    passed_count = 0
    proto_passed: collections.Counter[str] = collections.Counter()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                tid = rec.get("task_id")
                if tid:
                    if rec.get("passed"):
                        done_ids.add(tid)
                        passed_count += 1
                        proto_passed[str(rec.get("protocol") or "")] += 1
                    elif not args.retry_failed:
                        done_ids.add(tid)
            except json.JSONDecodeError:
                continue
        print(f"[generate-stock] resumed cache: {len(done_ids)} processed ({passed_count} verified passes: {dict(proto_passed)})", flush=True)

    proto_targets = {k: v + 15 for k, v in STOCK_PROTOCOL_TARGETS.items()}  # +15 safety margin per protocol
    if args.limit is None and all(proto_passed[k] >= v for k, v in proto_targets.items()):
        print(f"[generate-stock] All per-protocol targets already satisfied: {dict(proto_passed)} >= {proto_targets}")
        return 0

    # Pre-assign protocols deterministically in exact 40/30/30 ratio across the pool
    work_items: list[tuple[EditTask, str]] = []
    for idx, task in enumerate(stock_pool):
        if task.task_id in done_ids:
            continue
        proto = _assign_protocol_for_index(idx)
        work_items.append((task, proto))

    if getattr(args, "reverse", False):
        work_items.reverse()
    if args.limit is not None and args.limit > 0:
        work_items = work_items[: args.limit]

    if not work_items:
        print("[generate-stock] nothing left to process.")
        return 0

    print(
        f"[generate-stock] queuing {len(work_items)} tasks "
        f"(workers={args.workers}, max_samples={args.max_samples} + repair@2, targets={proto_targets})",
        flush=True,
    )
    lock = threading.Lock()
    stop_event = threading.Event()
    stats = {"processed": 0, "pass_t1": 0, "pass_repair2": 0, "failed": 0, "infra_err": 0}
    t0 = time.perf_counter()

    def _solve_one(item: tuple[EditTask, str]) -> dict[str, Any] | None:
        task, proto = item
        if stop_event.is_set():
            return None
        with lock:
            if args.limit is None and proto_passed[proto] >= proto_targets[proto]:
                return None
        base_msgs = build_messages(task, proto)
        max_toks = 3072 if proto == "whole_file" else 1536
        best_fail_raw: str | None = None
        best_fail_err: str = ""
        best_fail_rank = -1
        attempts = 0
        infra_errors = 0

        # Stage 1: 4 samples -> Stage 2: up to 8 samples (args.max_samples)
        stage_limits = [min(4, args.max_samples), args.max_samples]
        for limit in stage_limits:
            while attempts < limit:
                sample_seed = 1000 + attempts * 97 + (int(_det_rank(task.task_id)[:6], 16) % 10000)
                attempts += 1
                try:
                    raw = _sample_chat(
                        args.base_url,
                        args.api_key,
                        model,
                        base_msgs,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        max_tokens=max_toks,
                        seed=sample_seed,
                        timeout=args.timeout,
                    )
                except (urllib.error.URLError, TimeoutError, KeyError, ValueError, OSError) as exc:
                    infra_errors += 1
                    best_fail_err = f"http_error: {exc}"
                    continue

                if not raw:
                    continue
                res = verify_candidate(task, proto, raw, timeout=30.0)
                if res.skipped_toolchain:
                    return {
                        "task_id": task.task_id,
                        "family": task.family,
                        "lang": task.language,
                        "protocol": proto,
                        "num_hunks": task.num_hunks,
                        "passed": False,
                        "origin": "skipped_toolchain",
                        "error": res.infra_error,
                        "attempts": attempts,
                    }
                canon = _canonicalize_verified_answer(task, proto, raw, res.applied_code)
                full_msgs = base_msgs + [{"role": "assistant", "content": canon}]
                if (
                    res.tests_pass
                    and res.compile_pass
                    and res.patch_applied
                    and res.surgical_ok
                    and not res.anti_cheat_triggered
                    and _msg_chars(full_msgs) <= MAX_CHAT_CHARS
                    and _has_forbidden(full_msgs) is None
                ):
                    return {
                        "task_id": task.task_id,
                        "family": task.family,
                        "lang": task.language,
                        "protocol": proto,
                        "num_hunks": task.num_hunks,
                        "source": "stock_qwen35_9b_q8",
                        "origin": "stock_pass1",
                        "model": model,
                        "attempts": attempts,
                        "passed": True,
                        "messages": full_msgs,
                    }
                # Score failed attempt for repair@2 selection
                rank = (
                    (4 if res.compile_pass else 0)
                    + (2 if res.patch_applied else 0)
                    + (1 if res.format_valid else 0)
                )
                if rank > best_fail_rank:
                    best_fail_rank = rank
                    best_fail_raw = raw
                    best_fail_err = res.error or res.stderr or "verification failed"

        # Stage 3: 1 Turn-2 repair@2 -> pass@1 collapse
        if best_fail_raw is not None:
            repair_msgs = base_msgs + [
                {"role": "assistant", "content": best_fail_raw},
                build_repair_feedback(task, proto, best_fail_err),
            ]
            try:
                repaired = _sample_chat(
                    args.base_url,
                    args.api_key,
                    model,
                    repair_msgs,
                    temperature=0.3,
                    top_p=args.top_p,
                    max_tokens=max_toks,
                    seed=7777,
                    timeout=args.timeout,
                )
                if repaired:
                    res2 = verify_candidate(task, proto, repaired, timeout=30.0)
                    canon2 = _canonicalize_verified_answer(task, proto, repaired, res2.applied_code)
                    collapsed = base_msgs + [{"role": "assistant", "content": canon2}]
                    if (
                        res2.tests_pass
                        and res2.compile_pass
                        and res2.patch_applied
                        and res2.surgical_ok
                        and not res2.anti_cheat_triggered
                        and _msg_chars(collapsed) <= MAX_CHAT_CHARS
                        and _has_forbidden(collapsed) is None
                    ):
                        return {
                            "task_id": task.task_id,
                            "family": task.family,
                            "lang": task.language,
                            "protocol": proto,
                            "num_hunks": task.num_hunks,
                            "source": "stock_qwen35_9b_q8",
                            "origin": "stock_repair2_to_pass1",
                            "model": model,
                            "attempts": attempts + 1,
                            "passed": True,
                            "messages": collapsed,
                        }
                    best_fail_err = res2.error or best_fail_err
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError, OSError) as exc:
                infra_errors += 1
                best_fail_err = f"repair_http_error: {exc}"

        return {
            "task_id": task.task_id,
            "family": task.family,
            "lang": task.language,
            "protocol": proto,
            "num_hunks": task.num_hunks,
            "source": "stock_qwen35_9b_q8",
            "origin": "failed",
            "model": model,
            "attempts": attempts,
            "infra_errors": infra_errors,
            "passed": False,
            "error": best_fail_err[:500],
        }

    with out_path.open("a", encoding="utf-8") as fh:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_solve_one, item) for item in work_items]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                if rec is None:
                    continue
                with lock:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    stats["processed"] += 1
                    if rec.get("passed"):
                        proto_passed[str(rec.get("protocol") or "")] += 1
                        if rec.get("origin") == "stock_repair2_to_pass1":
                            stats["pass_repair2"] += 1
                        else:
                            stats["pass_t1"] += 1
                        if args.limit is None and all(proto_passed[k] >= v for k, v in proto_targets.items()) and not stop_event.is_set():
                            stop_event.set()
                            for f in futs:
                                f.cancel()
                            print(f"  [early-stop] All per-protocol targets met: {dict(proto_passed)}", flush=True)
                    else:
                        stats["failed"] += 1
                        if rec.get("infra_errors"):
                            stats["infra_err"] += 1
                    if stats["processed"] % 10 == 0 or stats["processed"] == len(work_items):
                        tot_pass = stats["pass_t1"] + stats["pass_repair2"]
                        rate = 100.0 * tot_pass / max(1, stats["processed"])
                        print(
                            f"  [{stats['processed']:4d}/{len(work_items)}] pass={tot_pass} ({rate:.1f}% | "
                            f"t1={stats['pass_t1']} r2={stats['pass_repair2']} | {dict(proto_passed)}) "
                            f"fail={stats['failed']} elapsed={time.perf_counter() - t0:.1f}s",
                            flush=True,
                        )

    print(f"[generate-stock] complete: {stats} | cache={out_path}")
    return 0


# ---------------------------------------------------------------------------
# 3. Audited Replay Loader & Final Bundle Assembler (--assemble)
# ---------------------------------------------------------------------------

def load_audited_replay_rows(replay_bundle: Path, target_count: int = TRAIN_REPLAY_TARGET) -> list[dict[str, Any]]:
    """Load, audit, dedupe, and stratify 512 replay rows from dist/knurl_diff_v2_bundle.tar.gz."""
    if not replay_bundle.exists():
        raise FileNotFoundError(f"Missing replay bundle: {replay_bundle}")

    raw_rows: list[dict[str, Any]] = []
    with tarfile.open(replay_bundle, "r:gz") as tf:
        for member in tf.getmembers():
            if member.isfile() and "train" in member.name and member.name.endswith(".jsonl"):
                for line in tf.extractfile(member):  # type: ignore[union-attr]
                    if line.strip():
                        raw_rows.append(json.loads(line))

    seen_hashes: set[str] = set()
    by_bucket: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for idx, r in enumerate(raw_rows):
        msgs = r.get("messages") or []
        if len(msgs) < 2:
            continue
        if _msg_chars(msgs) > MAX_CHAT_CHARS:
            continue
        if _has_forbidden(msgs) is not None:
            continue
        h = _msg_hash(msgs)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)

        user_text = msgs[1]["content"]
        lang_m = re.search(r"```(python|typescript|go|rust|cpp)\n", user_text)
        lang = lang_m.group(1) if lang_m else "python"
        fam_m = re.search(r"Correct the ([a-z0-9_]+) reports", user_text)
        bucket = fam_m.group(1) if fam_m else f"b{idx % 12}"
        family = f"replay_{lang}_{bucket}"
        hunk_cnt = msgs[-1]["content"].count("<<<<<<< SEARCH ")
        row = {
            "task_id": f"replay_diff_v2_{idx:04d}",
            "family": family,
            "protocol": "search_replace",
            "lang": lang,
            "source": "replay_diff_v2",
            "num_hunks": max(1, hunk_cnt),
            "messages": msgs,
        }
        by_bucket[(lang, bucket)].append(row)

    # Round-robin stratified pick across all (lang, bucket) groups so languages & families are maximally balanced
    rng = random.Random(SEED + 1)
    for rows in by_bucket.values():
        rng.shuffle(rows)

    keys = sorted(by_bucket.keys())
    selected: list[dict[str, Any]] = []
    fam_counts: collections.Counter[str] = collections.Counter()
    while len(selected) < target_count:
        progressed = False
        for k in keys:
            if len(selected) >= target_count:
                break
            rows = by_bucket[k]
            while rows:
                cand = rows.pop()
                if fam_counts[cand["family"]] >= MAX_FAMILY_ROWS:
                    continue
                selected.append(cand)
                fam_counts[cand["family"]] += 1
                progressed = True
                break
        if not progressed:
            break

    if len(selected) != target_count:
        raise RuntimeError(f"Only found {len(selected)} audited replay rows (need {target_count})")
    return selected


def _make_reference_row(task: EditTask, protocol: str, source: str) -> dict[str, Any]:
    ref_ans = format_reference_answer(task, protocol)
    msgs = build_messages(task, protocol) + [{"role": "assistant", "content": ref_ans}]
    return {
        "task_id": task.task_id,
        "family": task.family,
        "protocol": protocol,
        "lang": task.language,
        "source": source,
        "num_hunks": task.num_hunks,
        "messages": msgs,
    }


def _select_balanced_rows(
    candidates_by_proto: dict[str, list[dict[str, Any]]],
    proto_targets: dict[str, int],
    seen_hashes: set[str],
    seen_task_ids: set[str],
    fam_counts: collections.Counter[str],
    max_per_family: int,
) -> list[dict[str, Any]]:
    """Select exact protocol counts while balancing evenly across families and languages."""
    chosen: list[dict[str, Any]] = []
    for proto, target in proto_targets.items():
        pool = candidates_by_proto.get(proto, [])
        # Group by family so round-robin selection keeps family distribution super flat
        by_fam: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for row in pool:
            if row["task_id"] in seen_task_ids:
                continue
            msgs = row["messages"]
            if _msg_chars(msgs) > MAX_CHAT_CHARS or _has_forbidden(msgs) is not None:
                continue
            h = _msg_hash(msgs)
            if h in seen_hashes:
                continue
            by_fam[row["family"]].append(row)

        picked_proto = 0
        while picked_proto < target:
            # Prefer families with lowest current total count in fam_counts
            active_fams = [f for f, lst in by_fam.items() if lst and fam_counts[f] < max_per_family]
            if not active_fams:
                break
            active_fams.sort(key=lambda f: (fam_counts[f], f))
            progressed = False
            for fam in active_fams:
                if picked_proto >= target:
                    break
                while by_fam[fam]:
                    cand = by_fam[fam].pop(0)
                    h = _msg_hash(cand["messages"])
                    if cand["task_id"] in seen_task_ids or h in seen_hashes:
                        continue
                    seen_task_ids.add(cand["task_id"])
                    seen_hashes.add(h)
                    fam_counts[fam] += 1
                    chosen.append(cand)
                    picked_proto += 1
                    progressed = True
                    break
            if not progressed:
                break
    return chosen


def run_assemble(args: argparse.Namespace) -> int:
    all_tasks = build_all_tasks()
    hard_pool, stock_pool, val_pool = partition_task_pools(all_tasks)
    task_by_id = {t.task_id: t for t in all_tasks}

    # 1. Audited replay rows (512)
    replay_rows = load_audited_replay_rows(Path(args.replay_bundle), TRAIN_REPLAY_TARGET)
    seen_hashes: set[str] = {_msg_hash(r["messages"]) for r in replay_rows}
    seen_task_ids: set[str] = {r["task_id"] for r in replay_rows}
    fam_counts: collections.Counter[str] = collections.Counter(r["family"] for r in replay_rows)

    # 2. Load Stock Qwen3.5-9B Q8_0 cache if provided
    stock_by_proto: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    stock_cache_loaded = 0
    if args.stock_cache and Path(args.stock_cache).exists():
        for line in Path(args.stock_cache).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if not rec.get("passed"):
                continue
            tid = rec.get("task_id", "")
            proto = rec.get("protocol", "")
            if proto not in PROTOCOLS or tid not in task_by_id:
                continue
            t = task_by_id[tid]
            if t.split != "train":
                continue
            msgs = rec.get("messages") or []
            if len(msgs) < 2 or _msg_chars(msgs) > MAX_CHAT_CHARS or _has_forbidden(msgs) is not None:
                continue
            stock_by_proto[proto].append(
                {
                    "task_id": tid,
                    "family": t.family,
                    "protocol": proto,
                    "lang": t.language,
                    "source": rec.get("source", "stock_qwen35_9b_q8"),
                    "num_hunks": t.num_hunks,
                    "messages": msgs,
                }
            )
            stock_cache_loaded += 1

    stock_rows = _select_balanced_rows(
        stock_by_proto,
        STOCK_PROTOCOL_TARGETS,
        seen_hashes,
        seen_task_ids,
        fam_counts,
        MAX_FAMILY_ROWS,
    )

    # Check if Stock rows met target
    stock_proto_have = collections.Counter(r["protocol"] for r in stock_rows)
    missing_stock = {p: STOCK_PROTOCOL_TARGETS[p] - stock_proto_have[p] for p in PROTOCOLS if STOCK_PROTOCOL_TARGETS[p] > stock_proto_have[p]}
    if missing_stock:
        if args.strict_stock:
            raise RuntimeError(
                f"--strict-stock enabled but Stock cache only yielded {len(stock_rows)}/{TRAIN_STOCK_TARGET} "
                f"verified rows (missing by protocol: {missing_stock}). Run --generate-stock first!"
            )
        print(
            f"[WARN] Stock cache provided {len(stock_rows)}/{TRAIN_STOCK_TARGET} rows (loaded={stock_cache_loaded}). "
            f"Filling remaining {sum(missing_stock.values())} slots with verified reference_fallback (dry-run mode).",
            flush=True,
        )
        # Build fallback pool from remaining stock_pool tasks
        fb_by_proto: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for idx, task in enumerate(stock_pool):
            if task.task_id in seen_task_ids:
                continue
            # Allow filling whichever protocol is still short
            proto = _assign_protocol_for_index(idx)
            if proto in missing_stock:
                fb_by_proto[proto].append(_make_reference_row(task, proto, "reference_fallback"))
        # If any protocol still needs more, offer remaining unused tasks in that protocol
        for task in stock_pool:
            if task.task_id in seen_task_ids:
                continue
            for proto in missing_stock:
                fb_by_proto[proto].append(_make_reference_row(task, proto, "reference_fallback"))
        extra = _select_balanced_rows(
            fb_by_proto,
            missing_stock,
            seen_hashes,
            seen_task_ids,
            fam_counts,
            MAX_FAMILY_ROWS,
        )
        stock_rows.extend(extra)

    if len(stock_rows) != TRAIN_STOCK_TARGET:
        raise RuntimeError(f"Expected {TRAIN_STOCK_TARGET} self-distill rows, got {len(stock_rows)}")

    # 3. Independently authored hard multi-hunk edits (192)
    hard_by_proto: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for idx, task in enumerate(hard_pool):
        if task.task_id in seen_task_ids:
            continue
        proto = _assign_protocol_for_index(idx)
        hard_by_proto[proto].append(_make_reference_row(task, proto, "authored_hard_multihunk"))
    # Backup pass across remaining protocols in case rounding leaves a slot short
    for task in hard_pool:
        if task.task_id in seen_task_ids:
            continue
        for proto in PROTOCOLS:
            hard_by_proto[proto].append(_make_reference_row(task, proto, "authored_hard_multihunk"))

    hard_rows = _select_balanced_rows(
        hard_by_proto,
        HARD_PROTOCOL_TARGETS,
        seen_hashes,
        seen_task_ids,
        fam_counts,
        MAX_FAMILY_ROWS,
    )
    if len(hard_rows) != TRAIN_HARD_TARGET:
        raise RuntimeError(f"Expected {TRAIN_HARD_TARGET} authored hard rows, got {len(hard_rows)}")

    train_rows = replay_rows + stock_rows + hard_rows
    rng = random.Random(SEED)
    rng.shuffle(train_rows)

    # 4. Disjoint Val (128 rows from 10 completely held-out val families)
    val_seen_ids: set[str] = set()
    val_fam_counts: collections.Counter[str] = collections.Counter()
    val_by_proto: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for idx, task in enumerate(val_pool):
        proto = _assign_protocol_for_index(idx)
        val_by_proto[proto].append(_make_reference_row(task, proto, "val_cleanroom"))
    for task in val_pool:
        for proto in PROTOCOLS:
            val_by_proto[proto].append(_make_reference_row(task, proto, "val_cleanroom"))

    val_rows = _select_balanced_rows(
        val_by_proto,
        VAL_PROTOCOL_TARGETS,
        seen_hashes,
        val_seen_ids,
        val_fam_counts,
        max_per_family=15,
    )
    if len(val_rows) != VAL_TOTAL:
        raise RuntimeError(f"Expected {VAL_TOTAL} val rows, got {len(val_rows)}")
    rng.shuffle(val_rows)

    # Hard pre-bundle sanity assertions
    tr_fams = {r["family"] for r in train_rows}
    va_fams = {r["family"] for r in val_rows}
    assert not (tr_fams & va_fams), f"Train/val family overlap: {tr_fams & va_fams}"
    assert len(va_fams) == 10, f"Expected 10 held-out val families, got {len(va_fams)}"
    assert len(train_rows) == TRAIN_TOTAL and len(val_rows) == VAL_TOTAL

    summary = {
        "train_total": len(train_rows),
        "val_total": len(val_rows),
        "train_by_source": dict(collections.Counter(r["source"] for r in train_rows)),
        "train_by_protocol": dict(collections.Counter(r["protocol"] for r in train_rows)),
        "train_by_lang": dict(collections.Counter(r["lang"] for r in train_rows)),
        "train_unique_families": len(tr_fams),
        "train_max_family_rows": max(collections.Counter(r["family"] for r in train_rows).values()),
        "val_by_protocol": dict(collections.Counter(r["protocol"] for r in val_rows)),
        "val_by_lang": dict(collections.Counter(r["lang"] for r in val_rows)),
        "val_families": sorted(va_fams),
        "max_train_chat_chars": max(_msg_chars(r["messages"]) for r in train_rows),
        "max_val_chat_chars": max(_msg_chars(r["messages"]) for r in val_rows),
    }

    out_bundle = Path(args.out_bundle)
    out_bundle.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_bundle, "w:gz") as tf:
        for arcname, payload in (
            ("diff_r2_train.jsonl", "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n"),
            ("diff_r2_val.jsonl", "\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n"),
            ("diff_r2_summary.json", json.dumps(summary, indent=2) + "\n"),
        ):
            raw = payload.encode("utf-8")
            ti = tarfile.TarInfo(name=arcname)
            ti.size = len(raw)
            ti.mtime = 0
            tf.addfile(ti, io.BytesIO(raw))

    print(f"Wrote bundle: {out_bundle}")
    print(json.dumps(summary, indent=2))
    return 0


def run_stats() -> int:
    specs = all_specs()
    tasks = build_all_tasks()
    hard_pool, stock_pool, val_pool = partition_task_pools(tasks)
    print(f"Total codebases: {len(specs)} (train={sum(s.split == 'train' for s in specs)}, val={sum(s.split == 'val' for s in specs)})")
    print("Codebases by lang/split:", dict(collections.Counter((s.language, s.split) for s in specs)))
    print(f"Total tasks: {len(tasks)} | stock_pool={len(stock_pool)} | hard_pool={len(hard_pool)} | val_pool={len(val_pool)}")
    print("Tasks by lang:", dict(collections.Counter(t.language for t in tasks)))
    print("Tasks by num_hunks:", dict(collections.Counter(t.num_hunks for t in tasks)))
    lines = sorted(len(s.base_code.splitlines()) for s in specs)
    print(f"Base lines: min={lines[0]} p50={lines[len(lines)//2]} max={lines[-1]}")
    print("Toolchains:", detect_toolchains())
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Diff-R2 Verified Self-Distillation generator & assembler")
    ap.add_argument("--stats", action="store_true", help="Print catalog statistics and exit")
    ap.add_argument("--self-test", action="store_true", help="Verify reference edits against real compilers and test suites")
    ap.add_argument("--full", action="store_true", help="With --self-test, verify every single generated task (all 1,375)")
    ap.add_argument("--require-all-toolchains", action="store_true", help="Fail --self-test if any language toolchain is missing")
    ap.add_argument("--jobs", type=int, default=6, help="Parallel worker threads for --self-test")

    ap.add_argument("--generate-stock", action="store_true", help="Run Stock Qwen3.5-9B Q8_0 verified self-distillation")
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8090/v1", help="OpenAI-compatible server base URL")
    ap.add_argument("--api-key", type=str, default="local", help="API key for OpenAI-compatible server")
    ap.add_argument("--model", type=str, default="", help="Model name (auto-detected from /v1/models if omitted)")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "diff_r2_stock_cache.jsonl", help="Resumable JSONL cache path")
    ap.add_argument("--workers", type=int, default=4, help="Concurrent generation workers")
    ap.add_argument("--limit", type=int, default=None, help="Optional max tasks to process")
    ap.add_argument("--max-samples", type=int, default=8, help="Max Turn-1 samples (4->8)")
    ap.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    ap.add_argument("--top-p", type=float, default=0.95, help="Top-p nucleus sampling")
    ap.add_argument("--timeout", type=float, default=180.0, help="Per-request HTTP timeout seconds")
    ap.add_argument("--retry-failed", action="store_true", help="Retry previously failed tasks in cache")
    ap.add_argument("--reverse", action="store_true", help="Process task pool in reverse order (for dual-GPU sharding)")

    ap.add_argument("--assemble", action="store_true", help="Assemble final Diff-R2 tar.gz bundle")
    ap.add_argument("--stock-cache", type=Path, default=None, help="Stock verified self-distillation JSONL cache")
    ap.add_argument("--replay-bundle", type=Path, default=DEFAULT_REPLAY_BUNDLE, help="Replay source bundle")
    ap.add_argument("--out-bundle", type=Path, default=DEFAULT_OUT_BUNDLE, help="Output Diff-R2 .tar.gz bundle path")
    ap.add_argument("--strict-stock", action="store_true", help="Require all 576 self-distill rows to come from --stock-cache")

    args = ap.parse_args()
    if args.stats:
        sys.exit(run_stats())
    if args.self_test:
        sys.exit(run_self_test(jobs=args.jobs, full=args.full, require_all_toolchains=args.require_all_toolchains))
    if args.generate_stock:
        sys.exit(run_generate_stock(args))
    if args.assemble:
        sys.exit(run_assemble(args))
    ap.print_help()
    sys.exit(2)


if __name__ == "__main__":
    main()
