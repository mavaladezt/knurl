#!/usr/bin/env python3
"""Clean-room Stock Qwen3.5-9B Verified Self-Distillation generator & assembler for TS-R2.

CLI modes:
  1. --self-test [--workers 8] [--limit N]
     Compiles and executes ALL clean-room reference solutions locally via
     `tsc --strict --noUncheckedIndexedAccess` (+ `--exactOptionalPropertyTypes` where enabled)
     and `node`, verifies repair tasks' broken inputs fail, checks zero contamination,
     zero eval overlap, zero duplicates, and strict family/split invariants.

  2. --generate-stock --base-url http://127.0.0.1:8090/v1 --out <cache.jsonl> [--workers 4] [--limit N]
     Queries Stock Qwen3.5-9B Q8_0 via OpenAI-compatible chat completions:
       - Samples up to 4 candidates (temp=0.7, top_p=0.95, max_tokens=2048),
         escalating to 8 candidates if the first 4 fail.
       - Attempts 1 Turn-2 repair (`repair@2 -> pass@1`) per failing candidate using exact
         `tsc` / `node` test output, saving verified repairs as clean single-turn `pass@1` targets.
       - Preserves Stock's natural variable names, helper structure, and TypeScript style.
       - Resumable JSONL output with parallel ThreadPoolExecutor workers.

  3. --assemble --stock-cache <cache.jsonl> --out-bundle dist/knurl_ts_r2_bundle.tar.gz
     Assembles exact 1,600 train + 160 disjoint val rows:
       - 720 audited replay rows (45%) scrubbed from dist/knurl_ts_v3_bundle.tar.gz
       - 640 Stock-verified rows (40%) from <cache.jsonl>
       - 240 independently authored hard rows (15%) from disjoint train specs
       - 160 disjoint val rows from 10 completely held-out val families
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import io
import json
import os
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

from ts_v4_lib import (  # noqa: E402
    FORBIDDEN_SUBSTRINGS,
    TsSpec,
    check_anti_cheat,
    contains_forbidden,
    extract_multifile_ts,
    extract_single_ts,
    find_node_bin,
    find_tsc_cmd,
    format_multifile_answer,
    format_single_answer,
    normalize_ts_skeleton,
    stable_hash,
    verify_ts_files,
)
from ts_v4_lib.fam_async import build_async_specs  # noqa: E402
from ts_v4_lib.fam_generics import build_generics_specs  # noqa: E402
from ts_v4_lib.fam_parsers_ds import build_parsers_ds_specs  # noqa: E402
from ts_v4_lib.fam_strict_repair import build_strict_repair_specs  # noqa: E402
from ts_v4_lib.fam_unions import build_unions_specs  # noqa: E402

DEFAULT_REPLAY_BUNDLE = REPO_ROOT / "dist" / "knurl_ts_v3_bundle.tar.gz"
DEFAULT_OUT_BUNDLE = REPO_ROOT / "dist" / "knurl_ts_r2_bundle.tar.gz"
EVAL_FILES = (
    REPO_ROOT / "data" / "eval_ts_v1.jsonl",
    REPO_ROOT / "data" / "eval_ts_multifile_v1.jsonl",
    REPO_ROOT / "data" / "eval_ts_exercism_v1.jsonl",
)

TRAIN_TOTAL = 1600
REPLAY_TARGET = 720
STOCK_TARGET = 640
HARD_TARGET = 240
VAL_TARGET = 160

MAX_CHAT_CHARS = 12_000  # Strict margin below 12,288-char audit gate
MAX_FAMILY_TRAIN = 72  # 4.5% of 1,600 (audit gate <= 5.0%)
MAX_REPLAY_FAMILY = 68  # 4.25% of 1,600
MAX_SKELETON_TRAIN = 28  # 1.75% of 1,600 (audit gate <= 2.0%)
SEED = 20261222


def load_all_specs() -> list[TsSpec]:
    specs: list[TsSpec] = []
    specs.extend(build_async_specs())
    specs.extend(build_generics_specs())
    specs.extend(build_unions_specs())
    specs.extend(build_strict_repair_specs())
    specs.extend(build_parsers_ds_specs())
    return specs


def _extract_exported_symbols(code: str) -> set[str]:
    return set(
        re.findall(
            r"\bexport\s+(?:async\s+)?(?:function|class|const|interface|type)\s+([A-Za-z_][A-Za-z0-9_]*)",
            code,
        )
    )


def load_eval_fingerprints() -> tuple[set[str], set[str], set[str]]:
    eval_ids: set[str] = set()
    eval_symbols: set[str] = set()
    eval_hashes: set[str] = set()
    for path in EVAL_FILES:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                tid = str(row.get("task_id") or row.get("id") or "")
                if tid:
                    eval_ids.add(tid)
                ref = str(row.get("reference_solution") or "")
                if ref:
                    eval_symbols.update(_extract_exported_symbols(ref))
                    eval_hashes.add(stable_hash(ref))
                for body in (row.get("reference_files") or {}).values():
                    eval_symbols.update(_extract_exported_symbols(str(body)))
                    eval_hashes.add(stable_hash(str(body)))
    return eval_ids, eval_symbols, eval_hashes


# ---------------------------------------------------------------------------
# Mode 1: --self-test
# ---------------------------------------------------------------------------

def _verify_one_spec(spec: TsSpec) -> tuple[str, bool, str]:
    ok, stage, diag = verify_ts_files(
        spec.reference_files,
        spec.test_code,
        exact_optional=spec.exact_optional,
        check_cheat=True,
    )
    if not ok:
        return spec.task_id, False, f"reference failed ({stage}): {diag[:300]}"

    if spec.mode in ("single_repair", "multifile_repair"):
        b_ok, _, _ = verify_ts_files(
            spec.broken_files,
            spec.test_code,
            exact_optional=spec.exact_optional,
            check_cheat=False,
        )
        if b_ok:
            return spec.task_id, False, "broken_files unexpectedly passed tsc + runtime tests"

    return spec.task_id, True, ""


def run_self_test(workers: int, limit: int | None) -> int:
    t0 = time.perf_counter()
    tsc_cmd = find_tsc_cmd()
    node_bin = find_node_bin()
    print(f"[self-test] tsc={' '.join(tsc_cmd)} | node={node_bin}")

    specs = load_all_specs()
    train_specs = [s for s in specs if s.split == "train"]
    val_specs = [s for s in specs if s.split == "val"]
    train_fams = {s.family for s in train_specs}
    val_fams = {s.family for s in val_specs}
    all_fams = train_fams | val_fams

    print(
        f"[self-test] total={len(specs)} | train={len(train_specs)} ({len(train_fams)} families) | "
        f"val={len(val_specs)} ({len(val_fams)} families)"
    )

    errors: list[str] = []
    if len(specs) < 900:
        errors.append(f"Expected >= 900 total specs, got {len(specs)}")
    if len(all_fams) < 45:
        errors.append(f"Expected >= 45 total families, got {len(all_fams)}")
    if len(train_fams) < 35:
        errors.append(f"Expected >= 35 train families, got {len(train_fams)}")
    if len(val_fams) < 10 or len(val_specs) < 160:
        errors.append(f"Expected >= 10 val families and >= 160 val specs, got {len(val_fams)} / {len(val_specs)}")
    if train_fams & val_fams:
        errors.append(f"Train/val family overlap: {sorted(train_fams & val_fams)}")

    # Static checks: duplicates, forbidden terms, eval overlap, chat lengths
    eval_ids, eval_syms, eval_hashes = load_eval_fingerprints()
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_refs: set[str] = set()
    sym_overlaps: list[str] = []

    for s in specs:
        if s.task_id in seen_ids:
            errors.append(f"Duplicate task_id: {s.task_id}")
        seen_ids.add(s.task_id)
        if s.task_id in eval_ids:
            errors.append(f"Eval task_id overlap: {s.task_id}")

        user_p = s.render_user_prompt()
        asst_p = s.render_reference_assistant()
        sys_p = s.system_prompt()
        total_chars = len(sys_p) + len(user_p) + len(asst_p)
        if total_chars > MAX_CHAT_CHARS:
            errors.append(f"Overlong chat ({total_chars} chars): {s.task_id}")

        blob = "\n".join([s.task_id, s.family, sys_p, user_p, asst_p, s.test_code])
        forb = contains_forbidden(blob)
        if forb:
            errors.append(f"Forbidden substring '{forb}' in {s.task_id}")

        ph = stable_hash(user_p)
        if ph in seen_prompts:
            errors.append(f"Duplicate user prompt: {s.task_id}")
        seen_prompts.add(ph)

        rh = stable_hash(asst_p)
        if rh in seen_refs:
            errors.append(f"Duplicate reference answer: {s.task_id}")
        seen_refs.add(rh)

        for body in s.reference_files.values():
            if stable_hash(body) in eval_hashes:
                errors.append(f"Eval reference hash overlap: {s.task_id}")
            overlap = _extract_exported_symbols(body) & eval_syms
            if overlap:
                sym_overlaps.append(f"{s.task_id}:{sorted(overlap)}")

    if sym_overlaps:
        errors.append(f"Exported symbol overlap with eval_ts_*: {sym_overlaps[:10]} (total {len(sym_overlaps)})")

    if errors:
        print(f"[self-test] STATIC CHECKS FAILED ({len(errors)} issues):")
        for e in errors[:25]:
            print(f"  - {e}")
        return 1

    print("[self-test] Static checks PASSED (0 forbidden, 0 duplicates, 0 eval overlap).")

    target_specs = specs[:limit] if limit else specs
    passed = 0
    failed: list[tuple[str, str]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_verify_one_spec, s) for s in target_specs]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            tid, ok, msg = fut.result()
            if ok:
                passed += 1
            else:
                failed.append((tid, msg))
            if i % 100 == 0 or i == len(target_specs):
                elapsed = time.perf_counter() - t0
                print(f"  verified {i}/{len(target_specs)} | pass={passed} fail={len(failed)} ({elapsed:.1f}s)")

    if failed:
        print(f"[self-test] FAILURES ({len(failed)}):")
        for tid, msg in sorted(failed)[:20]:
            print(f"  [FAIL] {tid}: {msg}")
        return 1

    elapsed = time.perf_counter() - t0
    print(f"[self-test] ALL {passed}/{len(target_specs)} specs PASSED tsc + node verification in {elapsed:.1f}s!")
    return 0


# ---------------------------------------------------------------------------
# Mode 2: --generate-stock (Stock Qwen3.5-9B Q8_0 Verified Self-Distillation)
# ---------------------------------------------------------------------------

def _call_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float,
    top_p: float,
    max_tokens: int,
    timeout: int,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    choices = body.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or "")


def _extract_and_verify(spec: TsSpec, raw_output: str) -> tuple[bool, str, str, dict[str, str] | None]:
    """Extract candidate files from Stock output and verify with tsc + node."""
    if spec.is_multifile():
        allowed = set(spec.broken_files.keys())
        extracted, err = extract_multifile_ts(raw_output, allowed)
        if extracted is None:
            return False, "extract", err, None
        merged = dict(spec.broken_files)
        merged.update(extracted)
        ok, stage, diag = verify_ts_files(
            merged,
            spec.test_code,
            exact_optional=spec.exact_optional,
            check_cheat=True,
        )
        return ok, stage, diag, extracted

    code, err = extract_single_ts(raw_output)
    if code is None:
        return False, "extract", err, None
    files = {"src/solution.ts": code}
    ok, stage, diag = verify_ts_files(
        files,
        spec.test_code,
        exact_optional=spec.exact_optional,
        check_cheat=True,
    )
    return ok, stage, diag, files


def _build_repair_followup(spec: TsSpec, stage: str, diag: str) -> str:
    fmt_instr = (
        "Return ONLY the complete corrected files using `<<<FILE: src/...>>>` headers."
        if spec.is_multifile()
        else "Return ONLY the complete corrected `src/solution.ts` inside a single ```ts code block."
    )
    return (
        f"Your solution failed verification at stage `{stage}` under {spec.flags_str()}.\n\n"
        f"### Exact Diagnostic Output\n```\n{diag.strip()[:1800]}\n```\n\n"
        f"Fix every issue cleanly without using `any`, `as any`, `as unknown as`, `@ts-ignore`, "
        f"or `@ts-expect-error`, while preserving all public exports and your own helper structure. "
        f"{fmt_instr}"
    )


def _distill_one_spec(
    spec: TsSpec,
    *,
    base_url: str,
    model: str,
    timeout: int,
) -> dict[str, Any]:
    sys_p = spec.system_prompt()
    user_p = spec.render_user_prompt()
    base_messages = [
        {"role": "system", "content": sys_p},
        {"role": "user", "content": user_p},
    ]

    last_diag = ""
    attempts_used = 0

    # Up to 2 Stock candidates + 1 Turn-2 repair@2->pass@1 on first failure (max 3 calls/task)
    for cand_idx in range(1, 3):
        attempts_used = cand_idx
        try:
            raw = _call_chat_completion(
                base_url,
                model,
                base_messages,
                temperature=0.7,
                top_p=0.95,
                max_tokens=2048,
                timeout=timeout,
            )
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_diag = f"http_error:{exc}"
            continue

        ok, stage, diag, files = _extract_and_verify(spec, raw)
        if ok and files is not None:
            asst = format_multifile_answer(files) if spec.is_multifile() else format_single_answer(files["src/solution.ts"])
            if len(sys_p) + len(user_p) + len(asst) <= MAX_CHAT_CHARS and contains_forbidden(asst) is None:
                return {
                    "task_id": spec.task_id,
                    "family_id": spec.family,
                    "category": spec.category,
                    "split": spec.split,
                    "mode": spec.mode,
                    "difficulty": spec.difficulty,
                    "status": "verified",
                    "provenance": "stock_pass1",
                    "attempts": attempts_used,
                    "messages": [
                        {"role": "system", "content": sys_p},
                        {"role": "user", "content": user_p},
                        {"role": "assistant", "content": asst},
                    ],
                }
            last_diag = "overlong_or_forbidden"
            continue

        last_diag = f"{stage}: {diag[:300]}"
        if cand_idx <= 1 and stage in ("tsc", "runtime", "anti_cheat") and raw.strip():
            # Turn-2 repair (repair@2 -> pass@1): feed Stock its candidate + exact error output
            repair_messages = [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": user_p},
                {"role": "assistant", "content": raw},
                {"role": "user", "content": _build_repair_followup(spec, stage, diag)},
            ]
            try:
                repaired_raw = _call_chat_completion(
                    base_url,
                    model,
                    repair_messages,
                    temperature=0.5,
                    top_p=0.95,
                    max_tokens=2048,
                    timeout=timeout,
                )
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                last_diag = f"repair_http_error:{exc}"
                continue

            r_ok, r_stage, r_diag, r_files = _extract_and_verify(spec, repaired_raw)
            if r_ok and r_files is not None:
                asst = (
                    format_multifile_answer(r_files)
                    if spec.is_multifile()
                    else format_single_answer(r_files["src/solution.ts"])
                )
                if len(sys_p) + len(user_p) + len(asst) <= MAX_CHAT_CHARS and contains_forbidden(asst) is None:
                    # Save repaired TS as a clean single-turn pass@1 target!
                    return {
                        "task_id": spec.task_id,
                        "family_id": spec.family,
                        "category": spec.category,
                        "split": spec.split,
                        "mode": spec.mode,
                        "difficulty": spec.difficulty,
                        "status": "verified",
                        "provenance": "stock_repair2_to_pass1",
                        "attempts": attempts_used,
                        "messages": [
                            {"role": "system", "content": sys_p},
                            {"role": "user", "content": user_p},
                            {"role": "assistant", "content": asst},
                        ],
                    }
            else:
                last_diag = f"repair_{r_stage}: {r_diag[:300]}"

    return {
        "task_id": spec.task_id,
        "family_id": spec.family,
        "category": spec.category,
        "split": spec.split,
        "mode": spec.mode,
        "difficulty": spec.difficulty,
        "status": "failed",
        "provenance": "stock_exhausted",
        "attempts": attempts_used,
        "last_error": last_diag,
    }


def run_generate_stock(
    base_url: str,
    out_path: Path,
    *,
    workers: int,
    limit: int | None,
    split: str,
    model: str,
    timeout: int,
) -> int:
    # Fail fast if tsc / node unavailable
    tsc_cmd = find_tsc_cmd()
    node_bin = find_node_bin()
    print(f"[generate-stock] base_url={base_url} model={model} workers={workers} tsc={' '.join(tsc_cmd)} node={node_bin}")

    specs = load_all_specs()
    if split != "all":
        specs = [s for s in specs if s.split == split]

    # Resumable cache: skip already-attempted task_ids
    done_ids: set[str] = set()
    verified_so_far = 0
    if out_path.is_file():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    if rec.get("task_id"):
                        done_ids.add(str(rec["task_id"]))
                        if rec.get("status") == "verified":
                            verified_so_far += 1
                except json.JSONDecodeError:
                    continue

    pending_raw = [s for s in specs if s.task_id not in done_ids]
    # Round-robin interleave across families so early-stop stays balanced across all families
    fam_buckets: dict[str, list[TsSpec]] = collections.defaultdict(list)
    for s in pending_raw:
        fam_buckets[s.family].append(s)
    pending: list[TsSpec] = []
    fams_ordered = sorted(fam_buckets.keys())
    while any(fam_buckets.values()):
        for fam in fams_ordered:
            if fam_buckets[fam]:
                pending.append(fam_buckets[fam].pop(0))
    if limit is not None:
        pending = pending[:limit]

    stop_target = STOCK_TARGET + 45  # 685 verified rows -> safe margin above 640 target
    print(
        f"[generate-stock] total_specs={len(specs)} already_done={len(done_ids)} "
        f"(verified={verified_so_far}) pending={len(pending)} early_stop_verified={stop_target}",
        flush=True,
    )
    if not pending or (limit is None and verified_so_far >= stop_target):
        print("[generate-stock] Target already reached or nothing pending.")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_lock = threading.Lock()
    stop_event = threading.Event()
    stats = collections.Counter()
    t0 = time.perf_counter()

    def _run_guarded(spec: TsSpec) -> dict[str, Any] | None:
        if stop_event.is_set():
            return None
        return _distill_one_spec(spec, base_url=base_url, model=model, timeout=timeout)

    with out_path.open("a", encoding="utf-8") as out_f:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_guarded, s) for s in pending]
            processed = 0
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                if rec is None:
                    continue
                processed += 1
                with write_lock:
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_f.flush()
                stats[rec["provenance"]] += 1
                total_verified = verified_so_far + stats["stock_pass1"] + stats["stock_repair2_to_pass1"]
                if limit is None and total_verified >= stop_target and not stop_event.is_set():
                    stop_event.set()
                    for f in futs:
                        f.cancel()
                    print(
                        f"  [early-stop] Reached {total_verified} verified rows (>= {stop_target}); "
                        f"draining active workers...",
                        flush=True,
                    )
                if processed % 10 == 0 or processed == len(pending):
                    elapsed = time.perf_counter() - t0
                    verified = stats["stock_pass1"] + stats["stock_repair2_to_pass1"]
                    print(
                        f"  [{processed}/{len(pending)}] verified={verified} (total={total_verified}/{stop_target}) "
                        f"(pass1={stats['stock_pass1']}, repair2={stats['stock_repair2_to_pass1']}, "
                        f"failed={stats['stock_exhausted']}) | {elapsed:.1f}s",
                        flush=True,
                    )

    print(f"[generate-stock] Finished -> {out_path} | summary={dict(stats)}")
    return 0


# ---------------------------------------------------------------------------
# Mode 3: --assemble (1,600 train + 160 disjoint val bundle)
# ---------------------------------------------------------------------------

def _load_audited_replay_rows(replay_bundle: Path, rng: random.Random) -> list[dict[str, Any]]:
    if not replay_bundle.is_file():
        raise FileNotFoundError(f"Replay bundle not found: {replay_bundle}")

    raw_rows: list[dict[str, Any]] = []
    with tarfile.open(replay_bundle, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile() or not m.name.endswith(".jsonl") or "train" not in m.name:
                continue
            f = tf.extractfile(m)
            if f is None:
                continue
            for line in f:
                if line.strip():
                    raw_rows.append(json.loads(line))

    by_family: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    seen_hashes: set[str] = set()
    scrubbed_contam = 0
    scrubbed_overlong = 0
    scrubbed_dup = 0

    for row in raw_rows:
        # Scrub any forbidden substring across ALL messages AND metadata
        full_blob = json.dumps(row, ensure_ascii=False)
        if contains_forbidden(full_blob) is not None:
            scrubbed_contam += 1
            continue

        msgs = row.get("messages") or []
        if len(msgs) < 3:
            continue
        chat_chars = sum(len(str(m.get("content", ""))) for m in msgs)
        if chat_chars > MAX_CHAT_CHARS:
            scrubbed_overlong += 1
            continue

        h = stable_hash(json.dumps(msgs, ensure_ascii=False))
        if h in seen_hashes:
            scrubbed_dup += 1
            continue
        seen_hashes.add(h)

        cat = re.sub(r"[^a-z0-9_]+", "_", str(row.get("category") or "general").lower()).strip("_") or "general"
        mode = re.sub(r"[^a-z0-9_]+", "_", str(row.get("mode") or "repair").lower()).strip("_") or "repair"
        fam_tag = f"replay_{cat}_{mode}"

        clean_row = {
            "task_id": f"replay_{row.get('task_id') or h[:10]}",
            "family_id": fam_tag,
            "category": cat,
            "kind": row.get("kind") or "single_turn",
            "mode": mode,
            "source": "replay_ts_v3_audited",
            "messages": msgs,
        }
        by_family[fam_tag].append(clean_row)

    print(
        f"[assemble] replay pool loaded={len(raw_rows)} | scrubbed_contam={scrubbed_contam} "
        f"scrubbed_overlong={scrubbed_overlong} scrubbed_dup={scrubbed_dup} | "
        f"clean_families={len(by_family)} clean_total={sum(len(v) for v in by_family.values())}"
    )

    for fam_rows in by_family.values():
        rng.shuffle(fam_rows)

    selected: list[dict[str, Any]] = []
    fam_counts: collections.Counter[str] = collections.Counter()
    skel_counts: collections.Counter[str] = collections.Counter()

    fam_order = sorted(by_family.keys())
    made_progress = True
    while len(selected) < REPLAY_TARGET and made_progress:
        made_progress = False
        for fam in fam_order:
            if len(selected) >= REPLAY_TARGET:
                break
            if fam_counts[fam] >= MAX_REPLAY_FAMILY:
                continue
            bucket = by_family[fam]
            while bucket:
                cand = bucket.pop()
                skel = normalize_ts_skeleton(cand["messages"][-1]["content"])
                if skel_counts[skel] >= MAX_SKELETON_TRAIN:
                    continue
                selected.append(cand)
                fam_counts[fam] += 1
                skel_counts[skel] += 1
                made_progress = True
                break

    if len(selected) < REPLAY_TARGET:
        raise RuntimeError(f"Could only assemble {len(selected)}/{REPLAY_TARGET} audited replay rows")
    return selected


def _spec_to_row(spec: TsSpec, source: str, assistant_content: str | None = None) -> dict[str, Any]:
    asst = assistant_content if assistant_content is not None else spec.render_reference_assistant()
    return {
        "task_id": spec.task_id,
        "family_id": spec.family,
        "category": spec.category,
        "kind": "multifile" if spec.is_multifile() else "single_turn",
        "mode": spec.mode,
        "difficulty": spec.difficulty,
        "source": source,
        "messages": [
            {"role": "system", "content": spec.system_prompt()},
            {"role": "user", "content": spec.render_user_prompt()},
            {"role": "assistant", "content": asst},
        ],
    }


def _load_stock_cache(cache_path: Path | None) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if cache_path is None or not cache_path.is_file():
        return records
    with cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("status") != "verified":
                continue
            tid = str(rec.get("task_id") or "")
            msgs = rec.get("messages") or []
            if not tid or len(msgs) < 3:
                continue
            if contains_forbidden(json.dumps(msgs, ensure_ascii=False)) is not None:
                continue
            if sum(len(str(m.get("content", ""))) for m in msgs) > MAX_CHAT_CHARS:
                continue
            asst = str(msgs[-1].get("content", ""))
            if check_anti_cheat(asst):
                continue
            records[tid] = rec
    return records


def run_assemble(
    stock_cache: Path | None,
    out_bundle: Path,
    replay_bundle: Path,
    *,
    dry_run: bool,
) -> int:
    rng = random.Random(SEED)
    specs = load_all_specs()
    spec_by_id = {s.task_id: s for s in specs}
    train_specs = [s for s in specs if s.split == "train"]
    val_specs = [s for s in specs if s.split == "val"]

    # 1. 720 audited replay rows
    replay_rows = _load_audited_replay_rows(replay_bundle, rng)
    used_msg_hashes = {stable_hash(json.dumps(r["messages"], ensure_ascii=False)) for r in replay_rows}
    fam_counts: collections.Counter[str] = collections.Counter(r["family_id"] for r in replay_rows)
    skel_counts: collections.Counter[str] = collections.Counter(
        normalize_ts_skeleton(r["messages"][-1]["content"]) for r in replay_rows
    )

    # 2. 640 Stock-verified rows (40%)
    stock_map = _load_stock_cache(stock_cache)
    stock_train_by_fam: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for tid, rec in stock_map.items():
        sp = spec_by_id.get(tid)
        if sp is None or sp.split != "train":
            continue
        row = {
            "task_id": tid,
            "family_id": sp.family,
            "category": sp.category,
            "kind": "multifile" if sp.is_multifile() else "single_turn",
            "mode": sp.mode,
            "difficulty": sp.difficulty,
            "source": str(rec.get("provenance") or "stock_verified"),
            "messages": rec["messages"],
        }
        stock_train_by_fam[sp.family].append(row)

    if dry_run and sum(len(v) for v in stock_train_by_fam.values()) < STOCK_TARGET:
        print(
            f"[assemble] --dry-run enabled: simulating Stock cache rows from verified clean-room train specs "
            f"(real stock rows found={sum(len(v) for v in stock_train_by_fam.values())})"
        )
        existing_tids = {r["task_id"] for rows in stock_train_by_fam.values() for r in rows}
        # Reserve hardest specs for the 240 authored hard bucket first
        by_fam_specs: dict[str, list[TsSpec]] = collections.defaultdict(list)
        for sp in train_specs:
            if sp.task_id not in existing_tids:
                by_fam_specs[sp.family].append(sp)
        for fam, fam_specs in by_fam_specs.items():
            # Medium first for simulated stock, keeping hard specs for authored hard bucket
            fam_specs.sort(key=lambda s: (0 if s.difficulty == "medium" else 1, s.task_id))
            for sp in fam_specs[:18]:
                stock_train_by_fam[fam].append(_spec_to_row(sp, "dryrun_stock_simulated"))

    for fam_rows in stock_train_by_fam.values():
        rng.shuffle(fam_rows)

    stock_rows: list[dict[str, Any]] = []
    used_task_ids: set[str] = set()
    stock_fams = sorted(stock_train_by_fam.keys())
    made_progress = True
    while len(stock_rows) < STOCK_TARGET and made_progress:
        made_progress = False
        for fam in stock_fams:
            if len(stock_rows) >= STOCK_TARGET:
                break
            if fam_counts[fam] >= MAX_FAMILY_TRAIN:
                continue
            bucket = stock_train_by_fam[fam]
            while bucket:
                cand = bucket.pop()
                h = stable_hash(json.dumps(cand["messages"], ensure_ascii=False))
                skel = normalize_ts_skeleton(cand["messages"][-1]["content"])
                if h in used_msg_hashes or skel_counts[skel] >= MAX_SKELETON_TRAIN:
                    continue
                stock_rows.append(cand)
                used_msg_hashes.add(h)
                used_task_ids.add(cand["task_id"])
                fam_counts[fam] += 1
                skel_counts[skel] += 1
                made_progress = True
                break

    min_stock_floor = 400
    if len(stock_rows) < min_stock_floor and not dry_run:
        raise RuntimeError(
            f"Need at least {min_stock_floor} verified Stock train rows from {stock_cache} (target {STOCK_TARGET}), "
            f"found {len(stock_rows)}. Run --generate-stock first (or pass --dry-run for local pipeline testing)."
        )

    effective_hard_target = HARD_TARGET + max(0, STOCK_TARGET - len(stock_rows))
    if len(stock_rows) < STOCK_TARGET:
        print(
            f"[assemble] Stock cache yielded {len(stock_rows)}/{STOCK_TARGET} verified rows (>= {min_stock_floor} floor); "
            f"expanding disjoint authored_hard_cleanroom bucket {HARD_TARGET} -> {effective_hard_target} "
            f"from failed clean-room specs.",
            flush=True,
        )

    # 3. Independently authored hard rows from disjoint train specs (base 240 + any Stock shortfall)
    remaining_by_fam: dict[str, list[TsSpec]] = collections.defaultdict(list)
    for sp in train_specs:
        if sp.task_id in used_task_ids:
            continue
        remaining_by_fam[sp.family].append(sp)

    for fam_specs in remaining_by_fam.values():
        # Prioritize hard, 2-file, and exactOptionalPropertyTypes specs
        fam_specs.sort(
            key=lambda s: (
                0 if s.difficulty == "hard" else 1,
                0 if s.is_multifile() else 1,
                0 if s.exact_optional else 1,
                rng.random(),
            )
        )

    hard_rows: list[dict[str, Any]] = []
    rem_fams = sorted(remaining_by_fam.keys())
    made_progress = True
    while len(hard_rows) < effective_hard_target and made_progress:
        made_progress = False
        for fam in rem_fams:
            if len(hard_rows) >= effective_hard_target:
                break
            if fam_counts[fam] >= MAX_FAMILY_TRAIN:
                continue
            bucket = remaining_by_fam[fam]
            while bucket:
                sp = bucket.pop(0)
                cand = _spec_to_row(sp, "authored_hard_cleanroom")
                h = stable_hash(json.dumps(cand["messages"], ensure_ascii=False))
                skel = normalize_ts_skeleton(cand["messages"][-1]["content"])
                if h in used_msg_hashes or skel_counts[skel] >= MAX_SKELETON_TRAIN:
                    continue
                hard_rows.append(cand)
                used_msg_hashes.add(h)
                used_task_ids.add(sp.task_id)
                fam_counts[fam] += 1
                skel_counts[skel] += 1
                made_progress = True
                break

    if len(hard_rows) < effective_hard_target:
        raise RuntimeError(f"Could only select {len(hard_rows)}/{effective_hard_target} disjoint hard train rows")

    train_rows = replay_rows + stock_rows + hard_rows
    rng.shuffle(train_rows)

    # 4. 160 disjoint val rows from the 10 completely held-out val families
    val_by_fam: dict[str, list[TsSpec]] = collections.defaultdict(list)
    for sp in val_specs:
        val_by_fam[sp.family].append(sp)
    for fam_specs in val_by_fam.values():
        rng.shuffle(fam_specs)

    val_rows: list[dict[str, Any]] = []
    val_fams = sorted(val_by_fam.keys())
    train_fam_set = {r["family_id"] for r in train_rows}
    if train_fam_set & set(val_fams):
        raise RuntimeError(f"Train/val family overlap detected: {train_fam_set & set(val_fams)}")

    made_progress = True
    while len(val_rows) < VAL_TARGET and made_progress:
        made_progress = False
        for fam in val_fams:
            if len(val_rows) >= VAL_TARGET:
                break
            bucket = val_by_fam[fam]
            while bucket:
                sp = bucket.pop()
                cached = stock_map.get(sp.task_id)
                if cached is not None:
                    cand = {
                        "task_id": sp.task_id,
                        "family_id": sp.family,
                        "category": sp.category,
                        "kind": "multifile" if sp.is_multifile() else "single_turn",
                        "mode": sp.mode,
                        "difficulty": sp.difficulty,
                        "source": str(cached.get("provenance") or "stock_verified_val"),
                        "messages": cached["messages"],
                    }
                else:
                    cand = _spec_to_row(sp, "authored_val_cleanroom")
                h = stable_hash(json.dumps(cand["messages"], ensure_ascii=False))
                if h in used_msg_hashes:
                    continue
                val_rows.append(cand)
                used_msg_hashes.add(h)
                made_progress = True
                break

    if len(val_rows) < VAL_TARGET:
        raise RuntimeError(f"Could only assemble {len(val_rows)}/{VAL_TARGET} val rows")

    # Summary metadata
    tr_fams = collections.Counter(r["family_id"] for r in train_rows)
    va_fams = collections.Counter(r["family_id"] for r in val_rows)
    tr_sources = collections.Counter(r["source"] for r in train_rows)
    summary = {
        "bundle": out_bundle.name,
        "dry_run": dry_run,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "mix": {
            "replay": len(replay_rows),
            "stock_verified": len(stock_rows),
            "authored_hard": len(hard_rows),
        },
        "train_families": len(tr_fams),
        "val_families": len(va_fams),
        "max_train_family": tr_fams.most_common(1)[0] if tr_fams else None,
        "train_sources": dict(tr_sources),
        "val_family_counts": dict(va_fams),
    }

    out_bundle.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_bundle, "w:gz") as tf:
        def _add_bytes(name: str, raw: bytes) -> None:
            info = tarfile.TarInfo(name=name)
            info.size = len(raw)
            info.mtime = int(time.time())
            tf.addfile(info, io.BytesIO(raw))

        train_bytes = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows).encode("utf-8")
        val_bytes = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val_rows).encode("utf-8")
        sum_bytes = (json.dumps(summary, indent=2) + "\n").encode("utf-8")

        _add_bytes("ts_r2_train.jsonl", train_bytes)
        _add_bytes("ts_r2_val.jsonl", val_bytes)
        _add_bytes("ts_r2_summary.json", sum_bytes)

    print(
        f"[assemble] Wrote {out_bundle} | train={len(train_rows)} "
        f"(replay={len(replay_rows)}, stock={len(stock_rows)}, hard={len(hard_rows)}) | "
        f"val={len(val_rows)} ({len(va_fams)} disjoint families)"
    )
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="TS-R2 Clean-Room Stock Self-Distillation Generator & Assembler")
    mode_grp = ap.add_mutually_exclusive_group(required=True)
    mode_grp.add_argument("--self-test", action="store_true", help="Compile & run all clean-room specs locally")
    mode_grp.add_argument("--generate-stock", action="store_true", help="Generate verified Stock Qwen3.5-9B solutions")
    mode_grp.add_argument("--assemble", action="store_true", help="Assemble 1,600 train + 160 val TS-R2 bundle")

    ap.add_argument("--base-url", default="http://127.0.0.1:8090/v1", help="OpenAI-compatible llama-server base URL")
    ap.add_argument("--model", default="qwen3.5-9b", help="Model name for /v1/chat/completions")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "ts_r2_stock_cache.jsonl", help="Stock cache JSONL output")
    ap.add_argument("--workers", type=int, default=4, help="Parallel worker threads")
    ap.add_argument("--limit", type=int, default=None, help="Optional cap on specs to process")
    ap.add_argument("--split", choices=("all", "train", "val"), default="all", help="Split filter for --generate-stock")
    ap.add_argument("--timeout", type=int, default=120, help="HTTP request timeout seconds")

    ap.add_argument("--stock-cache", type=Path, default=None, help="Verified Stock JSONL cache for --assemble")
    ap.add_argument("--replay-bundle", type=Path, default=DEFAULT_REPLAY_BUNDLE, help="TS-v3 replay bundle path")
    ap.add_argument("--out-bundle", type=Path, default=DEFAULT_OUT_BUNDLE, help="Output .tar.gz bundle path")
    ap.add_argument("--dry-run", action="store_true", help="Simulate Stock cache during --assemble for pipeline verification")

    args = ap.parse_args()

    if args.self_test:
        sys.exit(run_self_test(workers=max(1, args.workers), limit=args.limit))
    if args.generate_stock:
        sys.exit(
            run_generate_stock(
                base_url=args.base_url,
                out_path=args.out,
                workers=max(1, args.workers),
                limit=args.limit,
                split=args.split,
                model=args.model,
                timeout=args.timeout,
            )
        )
    if args.assemble:
        sys.exit(
            run_assemble(
                stock_cache=args.stock_cache,
                out_bundle=args.out_bundle,
                replay_bundle=args.replay_bundle,
                dry_run=args.dry_run,
            )
        )


if __name__ == "__main__":
    main()
