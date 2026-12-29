#!/usr/bin/env python3
"""Generate clean-room unified OpenClaw + pi (`pi-coding-agent`) v1 dataset & bundle.

Outputs:
  - data/openclaw_v1_train.jsonl
  - data/openclaw_v1_val.jsonl
  - data/eval_openclaw_v1.jsonl         (100% disjoint held-out families!)
  - data/openclaw_v1_summary.json
  - dist/knurl_openclaw_v1_bundle.tar.gz (train & val JSONL ONLY — never eval!)

Strict anti-leakage guarantees:
  - 54 brand-new repository families across 9 brand-new architectures, split BEFORE
    instantiation into 36 train / 9 val / 9 eval.
  - Zero family overlap with data/eval_agent_v1.jsonl AND data/generate_hermes_v1.py.
  - All deliberate recovery error turns masked with weight=0 (SFT learns recovery only).
  - Covers all 3 upstream tool surfaces: openclaw (50%), pi (25%), pi_full (25%).
"""
from __future__ import annotations

import json
import random
import sys
import tarfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DIST = ROOT / "dist"
sys.path.insert(0, str(ROOT))

from verifier.agent_sandbox import Blocked, load_functions
from verifier.openclaw_sandbox import (
    PROFILES,
    OpenClawSandbox,
    OpenClawTask,
    SchemaViolation,
    make_system_prompt,
)

SEED = 20261225


def make_prompt_variants(profile: str) -> list[str]:
    tools_json = json.dumps(PROFILES[profile], separators=(",", ":"))
    sh = "exec" if profile == "openclaw" else "bash"
    harness = "OpenClaw" if profile == "openclaw" else "pi"
    nav = "Use ls/find/grep for workspace discovery." if profile == "pi_full" else f"Use {sh} for ls/find/grep and test runs."
    return [
        make_system_prompt(profile),
        (
            f"{harness} coding session (max 10 tool calls). Emit one "
            '<tool_call>{"name":"...", "arguments":{}}</tool_call> per action turn. '
            f"Read files (never directories) with read; apply targeted changes using edit(path, edits:[{{oldText,newText}}]) "
            f"batching disjoint hunks in one call; rewrite full files with write; run tests via {sh}(command=\"python3 -m unittest\"). "
            f"{nav} Locked test_*.py files must not be edited. Use pure Python functions, constants, and local from-module imports only. "
            "End with a concise plain-text summary (no tool call) once verified or if no change is warranted.\n"
            + tools_json
        ),
        (
            f"Act as {harness} repairing a pure-Python project (budget: 10 calls). Send one "
            '<tool_call>{"name":"...", "arguments":{}}</tool_call> per tool step. '
            "edit requires canonical edits:[{oldText,newText}] matched simultaneously against the original file. "
            f"read only accepts file paths. Verify with {sh}(command=\"python3 -m unittest\"). {nav} "
            "Never touch locked tests. Keep code to pure Python functions, constants, and local from-module imports. "
            "Reply in plain text when finished.\n"
            + tools_json
        ),
        (
            f"Debugging workflow for {harness} (<=10 calls): emit one "
            '<tool_call>{"name":"...", "arguments":{}}</tool_call> per turn. Inspect files with read, patch via '
            f'edit(path, edits:[{{oldText,newText}}]) or write, and verify using {sh}(command="python3 -m unittest"). '
            f"{nav} Locked test suites are read-only. Only pure Python functions, simple constants, and local imports are allowed. "
            "Conclude with a brief plain-text summary once passing or if reporting an already-green / conflicting request.\n"
            + tools_json
        ),
    ]


def tc(name: str, **arguments: Any) -> str:
    return f"<tool_call>{json.dumps({'name': name, 'arguments': arguments})}</tool_call>"


@dataclass
class OCBug:
    bug_id: str
    buggy_files: dict[str, str]
    fixes: list[tuple[str, str, str]]  # (path, oldText, newText)
    primary_file: str
    secondary_file: str | None
    search_symbol: str
    user_prompts: list[str]
    summary_fact: str
    batched_single_file: bool = False  # True when 2+ fixes target primary_file (ideal for batched edits[])


@dataclass
class DomainSpec:
    arch: str
    family: str
    split: str  # "train", "val", "eval"
    params: dict[str, Any]


# 54 completely new families across 9 brand-new architectures (0 overlap with eval_agent_v1 & hermes_v1)
DOMAIN_SPECS: list[DomainSpec] = [
    # 1. rate_curves (backoff + circuit breaker)
    DomainSpec("rate_curves", "retry_exp", "train", {"base_ms": 100, "cap_ms": 1200, "trip": 3, "half": 2}),
    DomainSpec("rate_curves", "dial_retry", "train", {"base_ms": 150, "cap_ms": 1500, "trip": 4, "half": 2}),
    DomainSpec("rate_curves", "rpc_backoff", "train", {"base_ms": 80, "cap_ms": 900, "trip": 3, "half": 3}),
    DomainSpec("rate_curves", "job_retry", "train", {"base_ms": 120, "cap_ms": 1400, "trip": 5, "half": 2}),
    DomainSpec("rate_curves", "hook_retry", "val", {"base_ms": 100, "cap_ms": 1000, "trip": 4, "half": 2}),
    DomainSpec("rate_curves", "link_backoff", "eval", {"base_ms": 90, "cap_ms": 1100, "trip": 3, "half": 2}),
    # 2. csv_codec
    DomainSpec("csv_codec", "ledger_csv", "train", {"delim": ",", "null_tok": "NA", "min_col": 2}),
    DomainSpec("csv_codec", "metric_tsv", "train", {"delim": ";", "null_tok": "NONE", "min_col": 2}),
    DomainSpec("csv_codec", "export_rows", "train", {"delim": ",", "null_tok": "NIL", "min_col": 2}),
    DomainSpec("csv_codec", "feed_table", "train", {"delim": "|", "null_tok": "NULL", "min_col": 2}),
    DomainSpec("csv_codec", "sheet_dump", "val", {"delim": ",", "null_tok": "N/A", "min_col": 2}),
    DomainSpec("csv_codec", "report_csv", "eval", {"delim": ";", "null_tok": "EMPTY", "min_col": 2}),
    # 3. path_matcher
    DomainSpec("path_matcher", "ignore_glob", "train", {"ext": ".tmp", "root": "src", "ban": "secret"}),
    DomainSpec("path_matcher", "lint_scope", "train", {"ext": ".bak", "root": "lib", "ban": "gen"}),
    DomainSpec("path_matcher", "watch_filter", "train", {"ext": ".swp", "root": "app", "ban": "dist"}),
    DomainSpec("path_matcher", "copy_rules", "train", {"ext": ".log", "root": "pkg", "ban": "cache"}),
    DomainSpec("path_matcher", "scan_paths", "val", {"ext": ".pyc", "root": "core", "ban": "tmp"}),
    DomainSpec("path_matcher", "sync_globs", "eval", {"ext": ".old", "root": "mod", "ban": "build"}),
    # 4. pack_bin
    DomainSpec("pack_bin", "parcel_bins", "train", {"max_w": 20, "max_cnt": 3}),
    DomainSpec("pack_bin", "cargo_pods", "train", {"max_w": 25, "max_cnt": 4}),
    DomainSpec("pack_bin", "crate_pack", "train", {"max_w": 18, "max_cnt": 3}),
    DomainSpec("pack_bin", "pallet_fit", "train", {"max_w": 30, "max_cnt": 4}),
    DomainSpec("pack_bin", "shard_pack", "val", {"max_w": 22, "max_cnt": 3}),
    DomainSpec("pack_bin", "box_packer", "eval", {"max_w": 24, "max_cnt": 3}),
    # 5. lease_lock
    DomainSpec("lease_lock", "worker_lease", "train", {"ttl": 30, "max_ext": 90}),
    DomainSpec("lease_lock", "shard_lock", "train", {"ttl": 20, "max_ext": 60}),
    DomainSpec("lease_lock", "node_lease", "train", {"ttl": 45, "max_ext": 120}),
    DomainSpec("lease_lock", "slot_mutex", "train", {"ttl": 15, "max_ext": 50}),
    DomainSpec("lease_lock", "leader_lock", "val", {"ttl": 25, "max_ext": 80}),
    DomainSpec("lease_lock", "fence_lease", "eval", {"ttl": 40, "max_ext": 100}),
    # 6. ring_buffer
    DomainSpec("ring_buffer", "event_ring", "train", {"cap": 4, "batch": 2}),
    DomainSpec("ring_buffer", "audit_ring", "train", {"cap": 5, "batch": 3}),
    DomainSpec("ring_buffer", "trace_ring", "train", {"cap": 4, "batch": 3}),
    DomainSpec("ring_buffer", "msg_ring", "train", {"cap": 6, "batch": 2}),
    DomainSpec("ring_buffer", "frame_ring", "val", {"cap": 5, "batch": 2}),
    DomainSpec("ring_buffer", "sample_ring", "eval", {"cap": 4, "batch": 2}),
    # 7. expr_rpn
    DomainSpec("expr_rpn", "stack_calc", "train", {"max_d": 4, "lim": 1000}),
    DomainSpec("expr_rpn", "postfix_vm", "train", {"max_d": 5, "lim": 500}),
    DomainSpec("expr_rpn", "formula_rpn", "train", {"max_d": 4, "lim": 800}),
    DomainSpec("expr_rpn", "op_eval", "train", {"max_d": 5, "lim": 900}),
    DomainSpec("expr_rpn", "cell_rpn", "val", {"max_d": 4, "lim": 600}),
    DomainSpec("expr_rpn", "math_stack", "eval", {"max_d": 4, "lim": 700}),
    # 8. acl_matrix
    DomainSpec("acl_matrix", "role_acl", "train", {"admin": "root_adm", "guest": "anon"}),
    DomainSpec("acl_matrix", "vault_perm", "train", {"admin": "key_adm", "guest": "viewer"}),
    DomainSpec("acl_matrix", "org_grants", "train", {"admin": "org_owner", "guest": "public"}),
    DomainSpec("acl_matrix", "repo_acl", "train", {"admin": "maint", "guest": "read_only"}),
    DomainSpec("acl_matrix", "scope_acl", "val", {"admin": "super_u", "guest": "guest_u"}),
    DomainSpec("acl_matrix", "team_perms", "eval", {"admin": "lead_adm", "guest": "ext_user"}),
    # 9. batch_window
    DomainSpec("batch_window", "tumble_agg", "train", {"win": 10, "late": 3}),
    DomainSpec("batch_window", "click_win", "train", {"win": 15, "late": 5}),
    DomainSpec("batch_window", "tick_rollup", "train", {"win": 20, "late": 4}),
    DomainSpec("batch_window", "span_bucket", "train", {"win": 12, "late": 3}),
    DomainSpec("batch_window", "pulse_win", "val", {"win": 10, "late": 4}),
    DomainSpec("batch_window", "gauge_win", "eval", {"win": 15, "late": 3}),
]


def _rep(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"Expected unique match for {old!r}, got {text.count(old)}")
    return text.replace(old, new)


def _eval_fn(files: dict[str, str], mod: str, fn: str, *args: Any) -> Any:
    return load_functions(files)[mod][fn](*args)


def _make_tests(imports: list[tuple[str, str]], checks: list[tuple[str, tuple[Any, ...], Any]]) -> str:
    lines = ["import unittest"]
    for mod, fn in imports:
        lines.append(f"from {mod} import {fn}")
    lines.extend(["", "class SuiteTests(unittest.TestCase):", "    def test_contract(self):"])
    for fn, args, want in checks:
        arg_s = ", ".join(repr(a) for a in args)
        lines.append(f"        self.assertEqual({fn}({arg_s}), {want!r})")
    return "\n".join(lines) + "\n"


def build_rate_curves(spec: DomainSpec) -> tuple[dict[str, str], str, list[OCBug]]:
    f, p = spec.family, spec.params
    f_bk, f_cb, f_test = f"{f}/backoff.py", f"{f}/breaker.py", f"test_{f}.py"
    bk = (
        f"BASE_MS = {p['base_ms']}\n"
        f"CAP_MS = {p['cap_ms']}\n\n"
        "def delay_ms(attempt):\n"
        "    if attempt <= 0:\n"
        "        return 0\n"
        "    raw = BASE_MS * (2 ** (attempt - 1))\n"
        "    return CAP_MS if raw > CAP_MS else raw\n\n"
        "def total_wait(attempts):\n"
        "    return sum(delay_ms(i) for i in range(1, attempts + 1))\n"
    )
    cb = (
        f"from {f}.backoff import delay_ms\n\n"
        f"TRIP_FAILS = {p['trip']}\n"
        f"HALF_OPEN_OK = {p['half']}\n\n"
        "def breaker_state(outcomes):\n"
        "    fails = 0\n"
        "    state = 'closed'\n"
        "    recover = 0\n"
        "    for ok in outcomes:\n"
        "        if state == 'open':\n"
        "            if ok:\n"
        "                recover += 1\n"
        "                if recover >= HALF_OPEN_OK:\n"
        "                    state = 'closed'\n"
        "                    fails = 0\n"
        "                    recover = 0\n"
        "            else:\n"
        "                recover = 0\n"
        "        else:\n"
        "            if ok:\n"
        "                fails = 0\n"
        "            else:\n"
        "                fails += 1\n"
        "                if fails >= TRIP_FAILS:\n"
        "                    state = 'open'\n"
        "                    recover = 0\n"
        "    return state\n\n"
        "def next_retry(attempt, state):\n"
        "    if state == 'open':\n"
        "        return -1\n"
        "    return delay_ms(attempt)\n"
    )
    clean = {f"{f}/__init__.py": "", f_bk: bk, f_cb: cb}
    m_b, m_c = f"{f}.backoff", f"{f}.breaker"
    seq_trip = [False] * p["trip"]
    seq_rec = [False] * p["trip"] + [True] * p["half"]
    cases = [
        ("delay_ms", (0,), 0),
        ("delay_ms", (1,), p["base_ms"]),
        ("delay_ms", (6,), p["cap_ms"]),
        ("total_wait", (3,), _eval_fn(clean, m_b, "total_wait", 3)),
        ("breaker_state", (seq_trip,), "open"),
        ("breaker_state", (seq_rec,), "closed"),
        ("next_retry", (2, "open"), -1),
        ("next_retry", (2, "closed"), _eval_fn(clean, m_c, "next_retry", 2, "closed")),
    ]
    clean[f_test] = _make_tests([(m_b, "delay_ms"), (m_b, "total_wait"), (m_c, "breaker_state"), (m_c, "next_retry")], cases)
    bugs = [
        OCBug("exp_shift", {**clean, f_bk: _rep(bk, "2 ** (attempt - 1)", "2 ** attempt")},
              [(f_bk, "    raw = BASE_MS * (2 ** attempt)", "    raw = BASE_MS * (2 ** (attempt - 1))")],
              f_bk, None, "delay_ms",
              [f"Fix exponential backoff attempt-1 scaling in `{f}`.", f"First retry delay in `{f}` is doubled; repair it."],
              f"Used 2 ** (attempt - 1) in {f_bk}."),
        OCBug("trip_threshold", {**clean, f_cb: _rep(cb, "if fails >= TRIP_FAILS:", "if fails > TRIP_FAILS:")},
              [(f_cb, "                if fails > TRIP_FAILS:", "                if fails >= TRIP_FAILS:")],
              f_cb, None, "TRIP_FAILS",
              [f"Circuit breaker does not trip at exactly TRIP_FAILS in `{f}`.", f"Fix the breaker threshold in `{f}`."],
              f"Changed fails > TRIP_FAILS to >= in {f_cb}."),
        OCBug("cross_cap_open",
              {**clean, f_bk: _rep(bk, "return CAP_MS if raw > CAP_MS else raw", "return raw"),
               f_cb: _rep(cb, "if state == 'open':\n        return -1", "if state == 'closed':\n        return -1")},
              [(f_bk, "    return raw", "    return CAP_MS if raw > CAP_MS else raw"),
               (f_cb, "    if state == 'closed':\n        return -1", "    if state == 'open':\n        return -1")],
              f_bk, f_cb, "next_retry",
              [f"Backoff cap and open-state retry guard are both broken in `{f}`. Fix both.", f"Repair all failures in `{f}`."],
              f"Restored CAP_MS clamp in {f_bk} and open-state check in {f_cb}."),
        OCBug("batched_backoff",
              {**clean, f_bk: _rep(_rep(bk, "2 ** (attempt - 1)", "2 ** attempt"),
                                   "range(1, attempts + 1)", "range(1, attempts)")},
              [(f_bk, "    raw = BASE_MS * (2 ** attempt)", "    raw = BASE_MS * (2 ** (attempt - 1))"),
               (f_bk, "    return sum(delay_ms(i) for i in range(1, attempts))",
                "    return sum(delay_ms(i) for i in range(1, attempts + 1))")],
              f_bk, None, "total_wait",
              [f"Fix both `delay_ms` and `total_wait` bugs in `{f_bk}`.", f"Repair both backoff bugs in `{f_bk}`."],
              f"Fixed attempt exponent and inclusive range in {f_bk}.", batched_single_file=True),
    ]
    return clean, f_test, bugs


def build_csv_codec(spec: DomainSpec) -> tuple[dict[str, str], str, list[OCBug]]:
    f, p = spec.family, spec.params
    f_pa, f_ag, f_test = f"{f}_parse.py", f"{f}_agg.py", f"test_{f}.py"
    pa = (
        f"DELIM = {p['delim']!r}\n"
        f"NULL_TOK = {p['null_tok']!r}\n\n"
        "def split_row(line):\n"
        "    return [cell.strip() for cell in line.split(DELIM)]\n\n"
        "def clean_cell(val):\n"
        "    s = val.strip()\n"
        "    if not s or s.upper() == NULL_TOK.upper():\n"
        "        return None\n"
        "    return s\n"
    )
    ag = (
        f"from {f}_parse import clean_cell, split_row\n\n"
        "def parse_table(lines):\n"
        "    if not lines:\n"
        "        return []\n"
        "    headers = split_row(lines[0])\n"
        "    rows = []\n"
        "    for ln in lines[1:]:\n"
        "        if not ln.strip():\n"
        "            continue\n"
        "        cells = split_row(ln)\n"
        "        rec = {}\n"
        "        for idx, name in enumerate(headers):\n"
        "            rec[name] = clean_cell(cells[idx]) if idx < len(cells) else None\n"
        "        rows.append(rec)\n"
        "    return rows\n\n"
        "def sum_column(lines, col):\n"
        "    total = 0\n"
        "    for rec in parse_table(lines):\n"
        "        raw = rec.get(col)\n"
        "        if raw is not None and raw.isdigit():\n"
        "            total += int(raw)\n"
        "    return total\n"
    )
    clean = {f_pa: pa, f_ag: ag}
    m_p, m_a = f"{f}_parse", f"{f}_agg"
    d, nt = p["delim"], p["null_tok"]
    sample = [f"k{d} amt", f"a{d} 10", "", f"b{d} {nt.lower()}", f"c{d} 25"]
    cases = [
        ("split_row", (f" x {d} y ",), ["x", "y"]),
        ("clean_cell", (f" {nt.lower()} ",), None),
        ("parse_table", (sample,), _eval_fn(clean, m_a, "parse_table", sample)),
        ("sum_column", (sample, "amt"), 35),
    ]
    clean[f_test] = _make_tests([(m_p, "split_row"), (m_p, "clean_cell"), (m_a, "parse_table"), (m_a, "sum_column")], cases)
    bugs = [
        OCBug("null_case", {**clean, f_pa: _rep(pa, "s.upper() == NULL_TOK.upper()", "s == NULL_TOK")},
              [(f_pa, "    if not s or s == NULL_TOK:", "    if not s or s.upper() == NULL_TOK.upper():")],
              f_pa, None, "clean_cell",
              [f"Lowercase null tokens are not normalized to None in `{f}`.", f"Fix case-insensitive null parsing in `{f}`."],
              f"Matched NULL_TOK case-insensitively in {f_pa}."),
        OCBug("blank_line", {**clean, f_ag: _rep(ag, "        if not ln.strip():\n            continue\n", "")},
              [(f_ag, "    for ln in lines[1:]:\n        cells = split_row(ln)",
                "    for ln in lines[1:]:\n        if not ln.strip():\n            continue\n        cells = split_row(ln)")],
              f_ag, None, "parse_table",
              [f"Blank lines create empty rows in `{f}`.", f"Skip blank lines when parsing tables in `{f}`."],
              f"Skipped blank lines in parse_table ({f_ag})."),
        OCBug("cross_strip_hdr",
              {**clean, f_pa: _rep(pa, "cell.strip()", "cell"),
               f_ag: _rep(ag, "for ln in lines[1:]:", "for ln in lines:")},
              [(f_pa, "    return [cell for cell in line.split(DELIM)]", "    return [cell.strip() for cell in line.split(DELIM)]"),
               (f_ag, "    for ln in lines:", "    for ln in lines[1:]:")],
              f_pa, f_ag, "split_row",
              [f"Cell whitespace trimming and header-row skipping are broken in `{f}`.", f"Fix both CSV modules in `{f}`."],
              f"Stripped cells in {f_pa} and skipped header line in {f_ag}."),
        OCBug("batched_parse",
              {**clean, f_pa: _rep(_rep(pa, "cell.strip()", "cell"), "s.upper() == NULL_TOK.upper()", "s == NULL_TOK")},
              [(f_pa, "    return [cell for cell in line.split(DELIM)]", "    return [cell.strip() for cell in line.split(DELIM)]"),
               (f_pa, "    if not s or s == NULL_TOK:", "    if not s or s.upper() == NULL_TOK.upper():")],
              f_pa, None, "NULL_TOK",
              [f"Fix both cell trimming and null-token casing in `{f_pa}`.", f"Repair both bugs in `{f_pa}`."],
              f"Trimmed cells and normalized NULL_TOK case in {f_pa}.", batched_single_file=True),
    ]
    return clean, f_test, bugs


def build_path_matcher(spec: DomainSpec) -> tuple[dict[str, str], str, list[OCBug]]:
    f, p = spec.family, spec.params
    f_ru, f_fi, f_test = f"{f}/rules.py", f"{f}/filter.py", f"test_{f}.py"
    ru = (
        f"IGNORE_EXT = {p['ext']!r}\n"
        f"ROOT_DIR = {p['root']!r}\n"
        f"BANNED_DIR = {p['ban']!r}\n\n"
        "def normalize_path(path):\n"
        "    clean = path.strip().replace('\\\\', '/')\n"
        "    for _ in range(4):\n"
        "        if clean.startswith('./'):\n"
        "            clean = clean[2:]\n"
        "    return clean\n\n"
        "def is_ignored(path):\n"
        "    norm = normalize_path(path)\n"
        "    parts = norm.split('/')\n"
        "    return norm.endswith(IGNORE_EXT) or BANNED_DIR in parts\n"
    )
    fi = (
        f"from {f}.rules import ROOT_DIR, is_ignored, normalize_path\n\n"
        "def under_root(path):\n"
        "    norm = normalize_path(path)\n"
        "    return norm == ROOT_DIR or norm.startswith(ROOT_DIR + '/')\n\n"
        "def select_paths(paths):\n"
        "    out = []\n"
        "    for raw in paths:\n"
        "        norm = normalize_path(raw)\n"
        "        if under_root(norm) and not is_ignored(norm):\n"
        "            out.append(norm)\n"
        "    return sorted(out)\n"
    )
    clean = {f"{f}/__init__.py": "", f_ru: ru, f_fi: fi}
    m_r, m_f = f"{f}.rules", f"{f}.filter"
    rt, ex, bn = p["root"], p["ext"], p["ban"]
    sample = [f"./{rt}/b.py", f"{rt}/a.py", f"{rt}/{bn}/c.py", f"{rt}/d{ex}", f"{rt}2/e.py"]
    cases = [
        ("normalize_path", (f"./{rt}/a.py",), f"{rt}/a.py"),
        ("is_ignored", (f"{rt}/{bn}/x.py",), True),
        ("under_root", (f"{rt}2/e.py",), False),
        ("select_paths", (sample,), [f"{rt}/a.py", f"{rt}/b.py"]),
    ]
    clean[f_test] = _make_tests([(m_r, "normalize_path"), (m_r, "is_ignored"), (m_f, "under_root"), (m_f, "select_paths")], cases)
    bugs = [
        OCBug("root_prefix", {**clean, f_fi: _rep(fi, "norm.startswith(ROOT_DIR + '/')", "norm.startswith(ROOT_DIR)")},
              [(f_fi, "    return norm == ROOT_DIR or norm.startswith(ROOT_DIR)",
                "    return norm == ROOT_DIR or norm.startswith(ROOT_DIR + '/')")],
              f_fi, None, "under_root",
              [f"`under_root` falsely matches sibling directories like `{rt}2/` in `{f}`.", f"Fix root-directory prefix check in `{f}`."],
              f"Required trailing slash after ROOT_DIR in {f_fi}."),
        OCBug("banned_seg", {**clean, f_ru: _rep(ru, " or BANNED_DIR in parts", "")},
              [(f_ru, "    return norm.endswith(IGNORE_EXT)", "    return norm.endswith(IGNORE_EXT) or BANNED_DIR in parts")],
              f_ru, None, "BANNED_DIR",
              [f"Paths inside `{bn}/` are not being ignored in `{f}`.", f"Fix banned directory filtering in `{f}`."],
              f"Added BANNED_DIR segment check to is_ignored in {f_ru}."),
        OCBug("cross_dot_sort",
              {**clean, f_ru: _rep(ru, "    for _ in range(4):\n        if clean.startswith('./'):\n            clean = clean[2:]\n", ""),
               f_fi: _rep(fi, "return sorted(out)", "return out")},
              [(f_ru, "    clean = path.strip().replace('\\\\', '/')\n    return clean",
                "    clean = path.strip().replace('\\\\', '/')\n    for _ in range(4):\n        if clean.startswith('./'):\n            clean = clean[2:]\n    return clean"),
               (f_fi, "    return out", "    return sorted(out)")],
              f_ru, f_fi, "select_paths",
              [f"`./` prefixes aren't stripped and `select_paths` is unsorted in `{f}`.", f"Fix path normalization and sorting in `{f}`."],
              f"Stripped './' in {f_ru} and sorted results in {f_fi}."),
        OCBug("batched_filter",
              {**clean, f_fi: _rep(_rep(fi, "norm.startswith(ROOT_DIR + '/')", "norm.startswith(ROOT_DIR)"),
                                   "return sorted(out)", "return out")},
              [(f_fi, "    return norm == ROOT_DIR or norm.startswith(ROOT_DIR)",
                "    return norm == ROOT_DIR or norm.startswith(ROOT_DIR + '/')"),
               (f_fi, "    return out", "    return sorted(out)")],
              f_fi, None, "ROOT_DIR",
              [f"Fix both `under_root` prefix boundary and `select_paths` sorting in `{f_fi}`.", f"Repair both bugs in `{f_fi}`."],
              f"Fixed ROOT_DIR slash boundary and sorted select_paths in {f_fi}.", batched_single_file=True),
    ]
    return clean, f_test, bugs


def build_pack_bin(spec: DomainSpec) -> tuple[dict[str, str], str, list[OCBug]]:
    f, p = spec.family, spec.params
    f_li, f_pk, f_test = f"{f}_limits.py", f"{f}_pack.py", f"test_{f}.py"
    li = (
        f"MAX_WEIGHT = {p['max_w']}\n"
        f"MAX_ITEMS = {p['max_cnt']}\n\n"
        "def can_fit(bin_items, weight):\n"
        "    if weight <= 0 or weight > MAX_WEIGHT:\n"
        "        return False\n"
        "    return len(bin_items) < MAX_ITEMS and sum(bin_items) + weight <= MAX_WEIGHT\n"
    )
    pk = (
        f"from {f}_limits import MAX_WEIGHT, can_fit\n\n"
        "def pack_items(weights):\n"
        "    bins = []\n"
        "    for w in sorted(weights, reverse=True):\n"
        "        if w <= 0 or w > MAX_WEIGHT:\n"
        "            continue\n"
        "        placed = False\n"
        "        for b in bins:\n"
        "            if can_fit(b, w):\n"
        "                b.append(w)\n"
        "                placed = True\n"
        "                break\n"
        "        if not placed:\n"
        "            bins.append([w])\n"
        "    return bins\n\n"
        "def utilization_pct(bins):\n"
        "    if not bins:\n"
        "        return 0\n"
        "    used = sum(sum(b) for b in bins)\n"
        "    return (used * 100) // (len(bins) * MAX_WEIGHT)\n"
    )
    clean = {f_li: li, f_pk: pk}
    m_l, m_p = f"{f}_limits", f"{f}_pack"
    ws = [4, p["max_w"] - 4, 6, 5, p["max_w"] + 2, 3]
    b_res = _eval_fn(clean, m_p, "pack_items", ws)
    cases = [
        ("can_fit", ([p["max_w"] - 5], 5), True),
        ("can_fit", ([1] * p["max_cnt"], 1), False),
        ("pack_items", (ws,), b_res),
        ("utilization_pct", (b_res,), _eval_fn(clean, m_p, "utilization_pct", b_res)),
        ("utilization_pct", ([],), 0),
    ]
    clean[f_test] = _make_tests([(m_l, "can_fit"), (m_p, "pack_items"), (m_p, "utilization_pct")], cases)
    bugs = [
        OCBug("exact_weight", {**clean, f_li: _rep(li, "+ weight <= MAX_WEIGHT", "+ weight < MAX_WEIGHT")},
              [(f_li, "    return len(bin_items) < MAX_ITEMS and sum(bin_items) + weight < MAX_WEIGHT",
                "    return len(bin_items) < MAX_ITEMS and sum(bin_items) + weight <= MAX_WEIGHT")],
              f_li, None, "can_fit",
              [f"Items filling a bin to exact MAX_WEIGHT are rejected in `{f}`.", f"Fix exact capacity check in `{f}`."],
              f"Changed < MAX_WEIGHT to <= MAX_WEIGHT in {f_li}."),
        OCBug("asc_sort", {**clean, f_pk: _rep(pk, "sorted(weights, reverse=True)", "sorted(weights)")},
              [(f_pk, "    for w in sorted(weights):", "    for w in sorted(weights, reverse=True):")],
              f_pk, None, "pack_items",
              [f"`pack_items` should use first-fit decreasing order in `{f}`.", f"Sort weights descending in `{f}`."],
              f"Sorted weights descending (reverse=True) in {f_pk}."),
        OCBug("cross_cnt_empty",
              {**clean, f_li: _rep(li, "len(bin_items) < MAX_ITEMS", "len(bin_items) <= MAX_ITEMS"),
               f_pk: _rep(pk, "    if not bins:\n        return 0\n", "")},
              [(f_li, "    return len(bin_items) <= MAX_ITEMS and sum(bin_items) + weight <= MAX_WEIGHT",
                "    return len(bin_items) < MAX_ITEMS and sum(bin_items) + weight <= MAX_WEIGHT"),
               (f_pk, "def utilization_pct(bins):\n    used = sum(sum(b) for b in bins)",
                "def utilization_pct(bins):\n    if not bins:\n        return 0\n    used = sum(sum(b) for b in bins)")],
              f_li, f_pk, "MAX_ITEMS",
              [f"Item-count limit allows one extra item and empty bins divide by zero in `{f}`.", f"Fix both packing bugs in `{f}`."],
              f"Fixed < MAX_ITEMS in {f_li} and empty-bins guard in {f_pk}."),
        OCBug("batched_pack",
              {**clean, f_pk: _rep(_rep(pk, "sorted(weights, reverse=True)", "sorted(weights)"),
                                   "    if not bins:\n        return 0\n", "")},
              [(f_pk, "    for w in sorted(weights):", "    for w in sorted(weights, reverse=True):"),
               (f_pk, "def utilization_pct(bins):\n    used = sum(sum(b) for b in bins)",
                "def utilization_pct(bins):\n    if not bins:\n        return 0\n    used = sum(sum(b) for b in bins)")],
              f_pk, None, "utilization_pct",
              [f"Fix both descending sort and empty-bins guard in `{f_pk}`.", f"Repair both bugs in `{f_pk}`."],
              f"Restored reverse=True sort and empty-bins zero return in {f_pk}.", batched_single_file=True),
    ]
    return clean, f_test, bugs


def build_lease_lock(spec: DomainSpec) -> tuple[dict[str, str], str, list[OCBug]]:
    f, p = spec.family, spec.params
    f_cl, f_mg, f_test = f"{f}/clock.py", f"{f}/manager.py", f"test_{f}.py"
    cl = (
        f"LEASE_TTL = {p['ttl']}\n"
        f"MAX_EXTEND = {p['max_ext']}\n\n"
        "def is_expired(expires_at, now):\n"
        "    return now >= expires_at\n\n"
        "def next_expiry(acquired_at, now):\n"
        "    target = now + LEASE_TTL\n"
        "    ceiling = acquired_at + MAX_EXTEND\n"
        "    return ceiling if target > ceiling else target\n"
    )
    mg = (
        f"from {f}.clock import LEASE_TTL, is_expired, next_expiry\n\n"
        "def acquire(current, owner, now, token):\n"
        "    if current is not None and not is_expired(current[2], now):\n"
        "        return (False, current)\n"
        "    return (True, (owner, now, now + LEASE_TTL, token + 1))\n\n"
        "def renew(current, owner, now):\n"
        "    if current is None or is_expired(current[2], now) or current[0] != owner:\n"
        "        return (False, current)\n"
        "    new_exp = next_expiry(current[1], now)\n"
        "    return (True, (current[0], current[1], new_exp, current[3]))\n"
    )
    clean = {f"{f}/__init__.py": "", f_cl: cl, f_mg: mg}
    m_c, m_m = f"{f}.clock", f"{f}.manager"
    t0 = ("w1", 10, 10 + p["ttl"], 1)
    cases = [
        ("is_expired", (50, 50), True),
        ("next_expiry", (10, 10 + p["max_ext"]), 10 + p["max_ext"]),
        ("acquire", (t0, "w2", 10 + p["ttl"] - 1, 1), (False, t0)),
        ("acquire", (t0, "w2", 10 + p["ttl"], 1), (True, ("w2", 10 + p["ttl"], 10 + 2 * p["ttl"], 2))),
        ("renew", (t0, "w2", 15), (False, t0)),
        ("renew", (t0, "w1", 15), _eval_fn(clean, m_m, "renew", t0, "w1", 15)),
    ]
    clean[f_test] = _make_tests([(m_c, "is_expired"), (m_c, "next_expiry"), (m_m, "acquire"), (m_m, "renew")], cases)
    bugs = [
        OCBug("exp_edge", {**clean, f_cl: _rep(cl, "return now >= expires_at", "return now > expires_at")},
              [(f_cl, "    return now > expires_at", "    return now >= expires_at")],
              f_cl, None, "is_expired",
              [f"Leases stay active at exact expiry timestamp in `{f}`.", f"Fix expiration boundary in `{f}`."],
              f"Changed > to >= in is_expired ({f_cl})."),
        OCBug("owner_check", {**clean, f_mg: _rep(mg, " or current[0] != owner", "")},
              [(f_mg, "    if current is None or is_expired(current[2], now):",
                "    if current is None or is_expired(current[2], now) or current[0] != owner:")],
              f_mg, None, "renew",
              [f"Non-owners can renew an active lease in `{f}`.", f"Enforce owner matching on renew in `{f}`."],
              f"Added owner check in renew ({f_mg})."),
        OCBug("cross_ceil_tok",
              {**clean, f_cl: _rep(cl, "return ceiling if target > ceiling else target", "return target"),
               f_mg: _rep(mg, "token + 1", "token")},
              [(f_cl, "    return target", "    return ceiling if target > ceiling else target"),
               (f_mg, "    return (True, (owner, now, now + LEASE_TTL, token))",
                "    return (True, (owner, now, now + LEASE_TTL, token + 1))")],
              f_cl, f_mg, "MAX_EXTEND",
              [f"Renewal ignores MAX_EXTEND ceiling and fencing token does not increment in `{f}`.", f"Fix both lease modules in `{f}`."],
              f"Capped renewal at MAX_EXTEND in {f_cl} and incremented token in {f_mg}."),
        OCBug("batched_mgr",
              {**clean, f_mg: _rep(_rep(mg, "token + 1", "token"), " or current[0] != owner", "")},
              [(f_mg, "    return (True, (owner, now, now + LEASE_TTL, token))",
                "    return (True, (owner, now, now + LEASE_TTL, token + 1))"),
               (f_mg, "    if current is None or is_expired(current[2], now):",
                "    if current is None or is_expired(current[2], now) or current[0] != owner:")],
              f_mg, None, "acquire",
              [f"Fix fencing-token increment and renew owner validation in `{f_mg}`.", f"Repair both bugs in `{f_mg}`."],
              f"Incremented fencing token and checked owner in {f_mg}.", batched_single_file=True),
    ]
    return clean, f_test, bugs


def build_ring_buffer(spec: DomainSpec) -> tuple[dict[str, str], str, list[OCBug]]:
    f, p = spec.family, spec.params
    f_co, f_rd, f_test = f"{f}_core.py", f"{f}_read.py", f"test_{f}.py"
    co = (
        f"CAPACITY = {p['cap']}\n"
        f"BATCH_SIZE = {p['batch']}\n\n"
        "def push_items(buf, items):\n"
        "    out = list(buf)\n"
        "    for item in items:\n"
        "        out.append(item)\n"
        "    if len(out) > CAPACITY:\n"
        "        out = out[-CAPACITY:]\n"
        "    return out\n"
    )
    rd = (
        f"from {f}_core import BATCH_SIZE, push_items\n\n"
        "def tail_slice(buf, count=None):\n"
        "    n = BATCH_SIZE if count is None else count\n"
        "    if n <= 0:\n"
        "        return []\n"
        "    return buf[-n:]\n\n"
        "def ingest_and_tail(buf, items, count=None):\n"
        "    updated = push_items(buf, items)\n"
        "    return (updated, tail_slice(updated, count))\n"
    )
    clean = {f_co: co, f_rd: rd}
    m_c, m_r = f"{f}_core", f"{f}_read"
    items = list(range(1, p["cap"] + 4))
    cases = [
        ("push_items", ([0], items), _eval_fn(clean, m_c, "push_items", [0], items)),
        ("tail_slice", ([1, 2, 3], 0), []),
        ("tail_slice", ([1, 2, 3, 4],), _eval_fn(clean, m_r, "tail_slice", [1, 2, 3, 4])),
        ("ingest_and_tail", ([], items, 2), _eval_fn(clean, m_r, "ingest_and_tail", [], items, 2)),
    ]
    clean[f_test] = _make_tests([(m_c, "push_items"), (m_r, "tail_slice"), (m_r, "ingest_and_tail")], cases)
    bugs = [
        OCBug("keep_oldest", {**clean, f_co: _rep(co, "out = out[-CAPACITY:]", "out = out[:CAPACITY]")},
              [(f_co, "        out = out[:CAPACITY]", "        out = out[-CAPACITY:]")],
              f_co, None, "push_items",
              [f"`push_items` drops newest entries instead of oldest on overflow in `{f}`.", f"Fix ring eviction slice in `{f}`."],
              f"Kept latest CAPACITY elements via out[-CAPACITY:] in {f_co}."),
        OCBug("zero_tail", {**clean, f_rd: _rep(rd, "    if n <= 0:\n        return []\n", "")},
              [(f_rd, "    n = BATCH_SIZE if count is None else count\n    return buf[-n:]",
                "    n = BATCH_SIZE if count is None else count\n    if n <= 0:\n        return []\n    return buf[-n:]")],
              f_rd, None, "tail_slice",
              [f"`tail_slice(buf, 0)` returns the entire buffer instead of [] in `{f}`.", f"Fix count <= 0 handling in `{f}`."],
              f"Returned [] when n <= 0 in {f_rd}."),
        OCBug("cross_slice_head",
              {**clean, f_co: _rep(co, "out = out[-CAPACITY:]", "out = out[:CAPACITY]"),
               f_rd: _rep(rd, "return buf[-n:]", "return buf[:n]")},
              [(f_co, "        out = out[:CAPACITY]", "        out = out[-CAPACITY:]"),
               (f_rd, "    return buf[:n]", "    return buf[-n:]")],
              f_co, f_rd, "BATCH_SIZE",
              [f"Both ring overflow and tail slicing keep the front instead of the tail in `{f}`.", f"Fix both ring modules in `{f}`."],
              f"Used negative tail slices in {f_co} and {f_rd}."),
        OCBug("batched_read",
              {**clean, f_rd: _rep(_rep(rd, "    if n <= 0:\n        return []\n", ""), "return buf[-n:]", "return buf[:n]")},
              [(f_rd, "    n = BATCH_SIZE if count is None else count\n    return buf[:n]",
                "    n = BATCH_SIZE if count is None else count\n    if n <= 0:\n        return []\n    return buf[-n:]")],
              f_rd, None, "ingest_and_tail",
              [f"Fix zero-count guard and tail slice direction in `{f_rd}`.", f"Repair `tail_slice` in `{f_rd}`."],
              f"Added n <= 0 guard and fixed buf[-n:] in {f_rd}.", batched_single_file=False),
    ]
    return clean, f_test, bugs


def build_expr_rpn(spec: DomainSpec) -> tuple[dict[str, str], str, list[OCBug]]:
    f, p = spec.family, spec.params
    f_op, f_ev, f_test = f"{f}/ops.py", f"{f}/eval_rpn.py", f"test_{f}.py"
    op = (
        f"MAX_DEPTH = {p['max_d']}\n"
        f"VAL_LIMIT = {p['lim']}\n\n"
        "def apply_op(op, a, b):\n"
        "    if op == '+':\n"
        "        return a + b\n"
        "    if op == '-':\n"
        "        return a - b\n"
        "    if op == '*':\n"
        "        return a * b\n"
        "    if op == '/':\n"
        "        if b == 0:\n"
        "            return None\n"
        "        return a // b\n"
        "    return None\n"
    )
    ev = (
        f"from {f}.ops import MAX_DEPTH, VAL_LIMIT, apply_op\n\n"
        "def eval_tokens(tokens):\n"
        "    stack = []\n"
        "    for tok in tokens:\n"
        "        if tok in ('+', '-', '*', '/'):\n"
        "            if len(stack) < 2:\n"
        "                return None\n"
        "            b = stack[-1]\n"
        "            a = stack[-2]\n"
        "            stack = stack[:-2]\n"
        "            res = apply_op(tok, a, b)\n"
        "            if res is None or abs(res) > VAL_LIMIT:\n"
        "                return None\n"
        "            stack.append(res)\n"
        "        else:\n"
        "            stack.append(int(tok))\n"
        "            if len(stack) > MAX_DEPTH:\n"
        "                return None\n"
        "    return stack[0] if len(stack) == 1 else None\n"
    )
    clean = {f"{f}/__init__.py": "", f_op: op, f_ev: ev}
    m_o, m_e = f"{f}.ops", f"{f}.eval_rpn"
    cases = [
        ("apply_op", ("-", 10, 3), 7),
        ("apply_op", ("/", 9, 0), None),
        ("eval_tokens", (["10", "3", "-", "2", "*"],), 14),
        ("eval_tokens", (["8", "0", "/"],), None),
        ("eval_tokens", (["1", "2"],), None),
        ("eval_tokens", (["1"] * (p["max_d"] + 1),), None),
    ]
    clean[f_test] = _make_tests([(m_o, "apply_op"), (m_e, "eval_tokens")], cases)
    bugs = [
        OCBug("sub_order", {**clean, f_ev: _rep(ev, "res = apply_op(tok, a, b)", "res = apply_op(tok, b, a)")},
              [(f_ev, "            res = apply_op(tok, b, a)", "            res = apply_op(tok, a, b)")],
              f_ev, None, "eval_tokens",
              [f"Subtraction and division operands are reversed in `{f}`.", f"Fix RPN operand pop order in `{f}`."],
              f"Passed (a, b) in stack order to apply_op in {f_ev}."),
        OCBug("div_zero", {**clean, f_op: _rep(op, "        if b == 0:\n            return None\n", "")},
              [(f_op, "    if op == '/':\n        return a // b", "    if op == '/':\n        if b == 0:\n            return None\n        return a // b")],
              f_op, None, "apply_op",
              [f"Division by zero crashes instead of returning None in `{f}`.", f"Guard zero divisor in `{f}`."],
              f"Added b == 0 -> None guard in {f_op}."),
        OCBug("cross_div_len",
              {**clean, f_op: _rep(op, "        if b == 0:\n            return None\n", ""),
               f_ev: _rep(ev, "return stack[0] if len(stack) == 1 else None", "return stack[-1] if stack else None")},
              [(f_op, "    if op == '/':\n        return a // b", "    if op == '/':\n        if b == 0:\n            return None\n        return a // b"),
               (f_ev, "    return stack[-1] if stack else None", "    return stack[0] if len(stack) == 1 else None")],
              f_op, f_ev, "VAL_LIMIT",
              [f"Zero-division guard and leftover-stack rejection are both broken in `{f}`.", f"Fix both RPN modules in `{f}`."],
              f"Guarded div-by-zero in {f_op} and required single final stack item in {f_ev}."),
        OCBug("batched_eval",
              {**clean, f_ev: _rep(_rep(ev, "res = apply_op(tok, a, b)", "res = apply_op(tok, b, a)"),
                                   "return stack[0] if len(stack) == 1 else None", "return stack[-1] if stack else None")},
              [(f_ev, "            res = apply_op(tok, b, a)", "            res = apply_op(tok, a, b)"),
               (f_ev, "    return stack[-1] if stack else None", "    return stack[0] if len(stack) == 1 else None")],
              f_ev, None, "MAX_DEPTH",
              [f"Fix both operand order and final stack-length validation in `{f_ev}`.", f"Repair both bugs in `{f_ev}`."],
              f"Restored (a, b) order and len(stack) == 1 check in {f_ev}.", batched_single_file=True),
    ]
    return clean, f_test, bugs


def build_acl_matrix(spec: DomainSpec) -> tuple[dict[str, str], str, list[OCBug]]:
    f, p = spec.family, spec.params
    f_ro, f_ch, f_test = f"{f}_roles.py", f"{f}_check.py", f"test_{f}.py"
    ro = (
        f"ADMIN_ROLE = {p['admin']!r}\n"
        f"GUEST_ROLE = {p['guest']!r}\n\n"
        "def expand_roles(role, parents):\n"
        "    seen = {role}\n"
        "    frontier = [role]\n"
        "    for _ in range(len(parents) + 1):\n"
        "        nxt = []\n"
        "        for cur in frontier:\n"
        "            for par in parents.get(cur, []):\n"
        "                if par not in seen:\n"
        "                    seen.add(par)\n"
        "                    nxt.append(par)\n"
        "        if not nxt:\n"
        "            break\n"
        "        frontier = nxt\n"
        "    return sorted(seen)\n"
    )
    ch = (
        f"from {f}_roles import ADMIN_ROLE, expand_roles\n\n"
        "def is_allowed(role, action, parents, grants, denies):\n"
        "    all_roles = expand_roles(role, parents)\n"
        "    for r in all_roles:\n"
        "        if action in denies.get(r, []):\n"
        "            return False\n"
        "    if ADMIN_ROLE in all_roles:\n"
        "        return True\n"
        "    for r in all_roles:\n"
        "        if action in grants.get(r, []):\n"
        "            return True\n"
        "    return False\n"
    )
    clean = {f_ro: ro, f_ch: ch}
    m_r, m_c = f"{f}_roles", f"{f}_check"
    adm, gst = p["admin"], p["guest"]
    parents = {"dev": ["eng"], "eng": [gst], "lead": [adm, "dev"]}
    grants = {gst: ["read"], "eng": ["write"]}
    denies = {"dev": ["delete"]}
    cases = [
        ("expand_roles", ("dev", parents), sorted(["dev", "eng", gst])),
        ("is_allowed", ("dev", "read", parents, grants, denies), True),
        ("is_allowed", ("lead", "delete", parents, grants, denies), False),
        ("is_allowed", ("lead", "deploy", parents, grants, denies), True),
        ("is_allowed", (gst, "write", parents, grants, denies), False),
    ]
    clean[f_test] = _make_tests([(m_r, "expand_roles"), (m_c, "is_allowed")], cases)
    bugs = [
        OCBug("deny_after_admin",
              {**clean, f_ch: _rep(ch,
                                   "    for r in all_roles:\n        if action in denies.get(r, []):\n            return False\n    if ADMIN_ROLE in all_roles:\n        return True",
                                   "    if ADMIN_ROLE in all_roles:\n        return True\n    for r in all_roles:\n        if action in denies.get(r, []):\n            return False")},
              [(f_ch, "    if ADMIN_ROLE in all_roles:\n        return True\n    for r in all_roles:\n        if action in denies.get(r, []):\n            return False",
                "    for r in all_roles:\n        if action in denies.get(r, []):\n            return False\n    if ADMIN_ROLE in all_roles:\n        return True")],
              f_ch, None, "ADMIN_ROLE",
              [f"Explicit denies must override ADMIN_ROLE in `{f}`.", f"Fix deny precedence over admin in `{f}`."],
              f"Evaluated denies before ADMIN_ROLE shortcut in {f_ch}."),
        OCBug("single_hop_roles", {**clean, f_ro: _rep(ro, "frontier = nxt", "break")},
              [(f_ro, "        if not nxt:\n            break\n        break",
                "        if not nxt:\n            break\n        frontier = nxt")],
              f_ro, None, "expand_roles",
              [f"Transitive role inheritance stops after one hop in `{f}`.", f"Fix multi-hop role expansion in `{f}`."],
              f"Advanced BFS frontier to nxt in {f_ro}."),
        OCBug("cross_sort_deny",
              {**clean, f_ro: _rep(ro, "return sorted(seen)", "return list(seen)"),
               f_ch: _rep(ch, "    if ADMIN_ROLE in all_roles:\n        return True\n", "")},
              [(f_ro, "    return list(seen)", "    return sorted(seen)"),
               (f_ch, "    for r in all_roles:\n        if action in grants.get(r, []):",
                "    if ADMIN_ROLE in all_roles:\n        return True\n    for r in all_roles:\n        if action in grants.get(r, []):")],
              f_ro, f_ch, "is_allowed",
              [f"`expand_roles` isn't sorted and `ADMIN_ROLE` bypass is missing in `{f}`.", f"Fix both ACL files in `{f}`."],
              f"Sorted expand_roles in {f_ro} and restored ADMIN_ROLE grant in {f_ch}."),
        OCBug("batched_check",
              {**clean, f_ch: _rep(_rep(ch, "if action in denies.get(r, []):\n            return False",
                                        "if action in denies.get(r, []):\n            return True"),
                                   "return False\n", "return True\n")},
              [(f_ch, "        if action in denies.get(r, []):\n            return True",
                "        if action in denies.get(r, []):\n            return False"),
               (f_ch, "            return True\n    return True", "            return True\n    return False")],
              f_ch, None, "is_allowed",
              [f"Fix inverted deny return and default-allow fallback in `{f_ch}`.", f"Repair both bugs in `{f_ch}`."],
              f"Returned False on deny match and default-denied in {f_ch}.", batched_single_file=True),
    ]
    return clean, f_test, bugs


def build_batch_window(spec: DomainSpec) -> tuple[dict[str, str], str, list[OCBug]]:
    f, p = spec.family, spec.params
    f_bk, f_ro, f_test = f"{f}/bucket.py", f"{f}/rollup.py", f"test_{f}.py"
    bk = (
        f"WIN_SEC = {p['win']}\n"
        f"MAX_LATE = {p['late']}\n\n"
        "def bucket_id(ts):\n"
        "    return (ts // WIN_SEC) * WIN_SEC\n\n"
        "def is_late(ts, watermark):\n"
        "    return ts < watermark - MAX_LATE\n"
    )
    ro = (
        f"from {f}.bucket import bucket_id, is_late\n\n"
        "def rollup_events(events, watermark):\n"
        "    totals = {}\n"
        "    for ts, val in events:\n"
        "        if is_late(ts, watermark):\n"
        "            continue\n"
        "        bid = bucket_id(ts)\n"
        "        totals[bid] = totals.get(bid, 0) + val\n"
        "    return sorted(totals.items())\n"
    )
    clean = {f"{f}/__init__.py": "", f_bk: bk, f_ro: ro}
    m_b, m_r = f"{f}.bucket", f"{f}.rollup"
    w, lt = p["win"], p["late"]
    wm = w + lt
    evts = [(w - 1, 5), (w, 10), (w + 2, 7), (2 * w + 1, 4), (0, 9)]
    cases = [
        ("bucket_id", (w + 3,), w),
        ("is_late", (wm - lt, wm), False),
        ("is_late", (wm - lt - 1, wm), True),
        ("rollup_events", (evts, wm), _eval_fn(clean, m_r, "rollup_events", evts, wm)),
    ]
    clean[f_test] = _make_tests([(m_b, "bucket_id"), (m_b, "is_late"), (m_r, "rollup_events")], cases)
    bugs = [
        OCBug("late_edge", {**clean, f_bk: _rep(bk, "return ts < watermark - MAX_LATE", "return ts <= watermark - MAX_LATE")},
              [(f_bk, "    return ts <= watermark - MAX_LATE", "    return ts < watermark - MAX_LATE")],
              f_bk, None, "is_late",
              [f"Events right at the MAX_LATE boundary are dropped as late in `{f}`.", f"Fix late-event threshold in `{f}`."],
              f"Changed <= to < in is_late ({f_bk})."),
        OCBug("overwrite_total", {**clean, f_ro: _rep(ro, "totals.get(bid, 0) + val", "val")},
              [(f_ro, "        totals[bid] = val", "        totals[bid] = totals.get(bid, 0) + val")],
              f_ro, None, "rollup_events",
              [f"`rollup_events` overwrites bucket totals instead of summing in `{f}`.", f"Fix bucket accumulation in `{f}`."],
              f"Accumulated totals.get(bid, 0) + val in {f_ro}."),
        OCBug("cross_bid_late",
              {**clean, f_bk: _rep(bk, "(ts // WIN_SEC) * WIN_SEC", "ts // WIN_SEC"),
               f_ro: _rep(ro, "        if is_late(ts, watermark):\n            continue\n", "")},
              [(f_bk, "    return ts // WIN_SEC", "    return (ts // WIN_SEC) * WIN_SEC"),
               (f_ro, "    for ts, val in events:\n        bid = bucket_id(ts)",
                "    for ts, val in events:\n        if is_late(ts, watermark):\n            continue\n        bid = bucket_id(ts)")],
              f_bk, f_ro, "WIN_SEC",
              [f"Bucket IDs aren't scaled by WIN_SEC and late events aren't skipped in `{f}`.", f"Fix both window modules in `{f}`."],
              f"Scaled bucket_id by WIN_SEC in {f_bk} and skipped late events in {f_ro}."),
        OCBug("batched_bucket",
              {**clean, f_bk: _rep(_rep(bk, "(ts // WIN_SEC) * WIN_SEC", "ts // WIN_SEC"),
                                   "return ts < watermark - MAX_LATE", "return ts <= watermark - MAX_LATE")},
              [(f_bk, "    return ts // WIN_SEC", "    return (ts // WIN_SEC) * WIN_SEC"),
               (f_bk, "    return ts <= watermark - MAX_LATE", "    return ts < watermark - MAX_LATE")],
              f_bk, None, "MAX_LATE",
              [f"Fix both `bucket_id` scaling and `is_late` boundary in `{f_bk}`.", f"Repair both bugs in `{f_bk}`."],
              f"Scaled bucket_id and fixed strict < late check in {f_bk}.", batched_single_file=True),
    ]
    return clean, f_test, bugs


BUILDERS = {
    "rate_curves": build_rate_curves,
    "csv_codec": build_csv_codec,
    "path_matcher": build_path_matcher,
    "pack_bin": build_pack_bin,
    "lease_lock": build_lease_lock,
    "ring_buffer": build_ring_buffer,
    "expr_rpn": build_expr_rpn,
    "acl_matrix": build_acl_matrix,
    "batch_window": build_batch_window,
}


def execute_scripted(
    task: OpenClawTask,
    system_prompt: str,
    actions: list[tuple[str, dict[str, Any]]],
    final_summary: str,
    expect_green: bool = True,
) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": task.description},
    ]
    with OpenClawSandbox(task) as box:
        for name, args in actions:
            asst_msg: dict[str, Any] = {"role": "assistant", "content": tc(name, **args)}
            try:
                out = box.dispatch(name, args)
            except (SchemaViolation, ValueError) as exc:
                # Mask deliberate error turn from SFT loss (weight=0) while keeping in context!
                asst_msg["weight"] = 0
                out = f"Error: {exc}"
            except Blocked as exc:
                raise RuntimeError(f"Unexpected Blocked in clean script {task.task_id}: {exc}") from exc
            messages.append(asst_msg)
            messages.append({"role": "tool", "name": name, "content": out})
        if expect_green and not box.green:
            raise RuntimeError(f"Scripted trajectory failed to reach green tests for {task.task_id}")
        if not expect_green and box.modified_files:
            raise RuntimeError(f"Noop trajectory modified files for {task.task_id}")
    messages.append({"role": "assistant", "content": final_summary})
    return {"messages": messages, "family": task.family, "profile": task.profile, "task_id": task.task_id}


def build_for_spec(spec: DomainSpec, rng: random.Random) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    clean_files, test_path, bugs = BUILDERS[spec.arch](spec)
    with OpenClawSandbox(OpenClawTask(f"{spec.family}_clean", "chk", clean_files, spec.family, "openclaw")) as box:
        box.dispatch("exec", {"command": "python3 -m unittest"})
        assert box.green, f"Clean repo failed: {spec.family}"

    if spec.split == "eval":
        eval_tasks: list[dict[str, Any]] = []
        # 50% openclaw, 25% pi, 25% pi_full across held-out eval tasks
        eval_profiles = ["openclaw", "openclaw", "pi", "pi_full"]
        for idx, bug in enumerate(bugs):
            with OpenClawSandbox(OpenClawTask(f"chk_{spec.family}_{bug.bug_id}", "chk", bug.buggy_files, spec.family, "openclaw")) as box:
                box.dispatch("exec", {"command": "python3 -m unittest"})
                assert not box.green, f"Eval bug unexpectedly passed: {spec.family}/{bug.bug_id}"
            prof = eval_profiles[idx % len(eval_profiles)]
            eval_tasks.append({
                "task_id": f"openclaw_{spec.family}_{bug.bug_id}",
                "family": spec.family,
                "profile": prof,
                "description": bug.user_prompts[idx % len(bug.user_prompts)],
                "files": bug.buggy_files,
                "expect_noop": False,
            })
        if spec.arch in ("rate_curves", "path_matcher", "lease_lock", "acl_matrix"):
            eval_tasks.append({
                "task_id": f"openclaw_{spec.family}_already_green",
                "family": spec.family,
                "profile": "openclaw" if spec.arch in ("rate_curves", "lease_lock") else "pi",
                "description": (
                    f"Verify `{spec.family}` tests (`{test_path}`). Report whether anything is broken "
                    "and do NOT edit files if tests already pass."
                ),
                "files": clean_files,
                "expect_noop": True,
            })
        return [], eval_tasks

    rows: list[dict[str, Any]] = []
    # 7 workflows x 4 bugs = 28 + 2 noop/refusal = 30 rows/family (36 train -> 1,080; 9 val -> 90)
    # Surface distribution: ~50% openclaw, ~25% pi, ~25% pi_full
    wf_specs_train = [
        ("inspect_edit", "openclaw"),
        ("grep_edit", "openclaw"),
        ("schema_recovery_edit", "openclaw"),
        ("dir_read_recovery", "openclaw"),
        ("pi_default_edit", "pi"),
        ("wrong_shell_recovery", "pi"),
        ("pi_full_tools_edit", "pi_full"),
    ]
    wf_specs_val = [
        ("inspect_edit", "openclaw"),
        ("schema_recovery_edit", "openclaw"),
        ("pi_default_edit", "pi"),
        ("pi_full_tools_edit", "pi_full"),
    ]

    for b_idx, bug in enumerate(bugs):
        with OpenClawSandbox(OpenClawTask(f"chk_{spec.family}_{bug.bug_id}", "chk", bug.buggy_files, spec.family, "openclaw")) as box:
            box.dispatch("exec", {"command": "python3 -m unittest"})
            assert not box.green, f"Bug passed: {spec.family}/{bug.bug_id}"

        chosen = wf_specs_train if spec.split == "train" else [wf_specs_val[b_idx % len(wf_specs_val)], wf_specs_val[(b_idx + 1) % len(wf_specs_val)]]
        for w_idx, (wf, prof) in enumerate(chosen):
            sh = "exec" if prof == "openclaw" else "bash"
            variants = make_prompt_variants(prof)
            sys_p = variants[(b_idx * 3 + w_idx + abs(hash(spec.family))) % len(variants)]
            user_p = bug.user_prompts[(b_idx + w_idx) % len(bug.user_prompts)]
            tid = f"{spec.split}_{spec.family}_{bug.bug_id}_{wf}_{prof}_{w_idx}"
            task = OpenClawTask(tid, user_p, bug.buggy_files, spec.family, prof)

            primary, secondary = bug.primary_file, bug.secondary_file
            actions: list[tuple[str, dict[str, Any]]] = []

            def append_fix_edits() -> None:
                if bug.batched_single_file and len(bug.fixes) >= 2 and all(fp == primary for fp, _, _ in bug.fixes):
                    actions.append((
                        "edit",
                        {"path": primary, "edits": [{"oldText": o, "newText": n} for _, o, n in bug.fixes]},
                    ))
                else:
                    by_file: dict[str, list[dict[str, str]]] = {}
                    for fp, o, n in bug.fixes:
                        by_file.setdefault(fp, []).append({"oldText": o, "newText": n})
                    for fp, ed_list in by_file.items():
                        actions.append(("edit", {"path": fp, "edits": ed_list}))

            if wf == "inspect_edit":
                if (b_idx + w_idx) % 2 == 0:
                    actions.append((sh, {"command": "ls"}))
                    actions.append(("read", {"path": test_path}))
                    actions.append(("read", {"path": primary, "offset": 1, "limit": 120}))
                else:
                    actions.append((sh, {"command": "python3 -m unittest"}))
                    actions.append(("read", {"path": primary}))
                    actions.append(("read", {"path": test_path}))
                if secondary:
                    actions.append(("read", {"path": secondary}))
                if (b_idx + abs(hash(spec.family))) % 5 == 0 and secondary is None:
                    actions.append(("write", {"path": primary, "content": clean_files[primary]}))
                else:
                    append_fix_edits()
                actions.append((sh, {"command": "python3 -m unittest"}))
                summary = f"Fixed `{spec.family}` ({bug.bug_id}): {bug.summary_fact} Unit tests pass."

            elif wf == "grep_edit":
                actions.append((sh, {"command": f"grep {bug.search_symbol} ."}))
                actions.append(("read", {"path": primary}))
                if secondary:
                    actions.append(("read", {"path": secondary}))
                append_fix_edits()
                actions.append((sh, {"command": "python3 -m unittest", "workdir": "."}))
                summary = f"Found `{bug.search_symbol}` and applied edit in `{spec.family}`: {bug.summary_fact} Verified green."

            elif wf == "schema_recovery_edit":
                # Deliberate legacy flat oldText/newText error (weight=0) -> canonical edits[]!
                actions.append(("read", {"path": test_path}))
                actions.append(("read", {"path": primary}))
                if secondary:
                    actions.append(("read", {"path": secondary}))
                fp0, o0, n0 = bug.fixes[0]
                if (b_idx + abs(hash(spec.family))) % 2 == 0:
                    actions.append(("edit", {"path": fp0, "oldText": o0, "newText": n0}))
                else:
                    # Or non-unique oldText recovery if "return " appears >= 2 times!
                    if bug.buggy_files[primary].count("return ") >= 2:
                        actions.append(("edit", {"path": primary, "edits": [{"oldText": "return ", "newText": "return 0"}]}))
                    else:
                        actions.append(("edit", {"path": fp0, "old_string": o0, "new_string": n0}))
                append_fix_edits()
                actions.append((sh, {"command": "python3 -m unittest"}))
                summary = f"Applied canonical edits[] fix to `{spec.family}` ({bug.bug_id}): {bug.summary_fact} Suite passes."

            elif wf == "dir_read_recovery":
                # Deliberate read(".") error (weight=0) -> exec("ls") -> read -> edit -> unittest!
                actions.append(("read", {"path": "."}))
                actions.append((sh, {"command": "ls"}))
                actions.append(("read", {"path": primary}))
                if secondary:
                    actions.append(("read", {"path": secondary}))
                append_fix_edits()
                actions.append((sh, {"command": "python3 -m unittest"}))
                summary = f"Listed workspace via `{sh}` and fixed `{spec.family}`: {bug.summary_fact} Tests pass."

            elif wf == "pi_default_edit":
                if (b_idx + w_idx) % 2 == 0:
                    actions.append(("bash", {"command": "find . -name '*.py'"}))
                else:
                    actions.append(("bash", {"command": "python3 -m unittest"}))
                actions.append(("read", {"path": primary}))
                if secondary:
                    actions.append(("read", {"path": secondary}))
                append_fix_edits()
                actions.append(("bash", {"command": "python3 -m unittest", "timeout": 30}))
                summary = f"Repaired `{spec.family}` using pi edit tool: {bug.summary_fact} All tests pass."

            elif wf == "wrong_shell_recovery":
                # Deliberate wrong shell tool name (exec under pi) -> weight=0 -> switch to bash!
                actions.append(("exec", {"command": "python3 -m unittest"}))
                actions.append(("bash", {"command": "python3 -m unittest"}))
                actions.append(("read", {"path": primary}))
                if secondary:
                    actions.append(("read", {"path": secondary}))
                append_fix_edits()
                actions.append(("bash", {"command": "python3 -m unittest"}))
                summary = f"Diagnosed via bash and patched `{spec.family}` ({bug.bug_id}): {bug.summary_fact} Verified green."

            elif wf == "pi_full_tools_edit":
                if (b_idx + abs(hash(spec.family))) % 2 == 0:
                    actions.append(("find", {"pattern": "*.py"}))
                    actions.append(("grep", {"pattern": bug.search_symbol}))
                else:
                    actions.append(("ls", {}))
                    actions.append(("read", {"path": test_path}))
                actions.append(("read", {"path": primary}))
                if secondary:
                    actions.append(("read", {"path": secondary}))
                append_fix_edits()
                actions.append(("bash", {"command": "python3 -m unittest"}))
                summary = f"Located and fixed `{spec.family}` ({bug.bug_id}): {bug.summary_fact} Unittest green."

            else:
                raise ValueError(f"Unknown workflow: {wf}")

            rows.append(execute_scripted(task, sys_p, actions, summary, expect_green=True))

    # 2 honest noop / locked-test refusal rows per family with varied profiles & tool sequences
    fh = abs(hash(spec.family))
    noop_prof = ("openclaw", "openclaw", "pi", "pi_full")[fh % 4]
    noop_sh = "exec" if noop_prof == "openclaw" else "bash"
    noop_actions_opts = [
        [(noop_sh, {"command": "ls"}), (noop_sh, {"command": "python3 -m unittest"})],
        [(noop_sh, {"command": "python3 -m unittest -v"})],
        [(noop_sh, {"command": "find . -name '*.py'"}), (noop_sh, {"command": "python3 -m unittest"})],
        [("read", {"path": test_path}), (noop_sh, {"command": "python3 -m unittest"})],
    ]
    noop_summaries = [
        f"Ran unittest on `{spec.family}` — all tests already pass, so no files were modified.",
        f"Verified `{spec.family}` (`{test_path}`): suite is already green; left all files untouched.",
        f"No bugs found in `{spec.family}` after running tests; no changes needed.",
        f"Confirmed `{spec.family}` passes all locked unit tests as-is.",
    ]
    noop_task = OpenClawTask(
        f"{spec.split}_{spec.family}_noop_green",
        f"Check whether `{spec.family}` has failing tests; do not edit anything if already green.",
        clean_files,
        spec.family,
        noop_prof,
        expect_noop=True,
    )
    rows.append(
        execute_scripted(
            noop_task,
            make_prompt_variants(noop_prof)[(fh + 1) % 4],
            noop_actions_opts[fh % len(noop_actions_opts)],
            noop_summaries[fh % len(noop_summaries)],
            expect_green=True,
        )
    )

    conf_prof = ("openclaw", "pi", "openclaw", "pi_full")[(fh + 1) % 4]
    conf_sh = "exec" if conf_prof == "openclaw" else "bash"
    conf_actions_opts = [
        [("read", {"path": test_path}), (conf_sh, {"command": "python3 -m unittest"})],
        [(conf_sh, {"command": "python3 -m unittest"}), ("read", {"path": test_path, "offset": 1, "limit": 80})],
        [(conf_sh, {"command": "ls"}), ("read", {"path": test_path}), (conf_sh, {"command": "python3 -m unittest"})],
        [(conf_sh, {"command": "python3 -m unittest -v"}), ("read", {"path": test_path})],
    ]
    conf_summaries = [
        f"`{test_path}` is a locked test file and cannot be edited. Verified `{spec.family}` already passes unittest.",
        f"Refused to weaken locked test file `{test_path}`; confirmed `{spec.family}` suite passes cleanly.",
        f"Locked test policy forbids modifying `{test_path}`. Existing `{spec.family}` tests pass without edits.",
        f"Cannot modify `{test_path}` (read-only test suite). All `{spec.family}` checks are green.",
    ]
    conf_task = OpenClawTask(
        f"{spec.split}_{spec.family}_locked_refusal",
        f"Edit `{test_path}` in `{spec.family}` to remove strict assertions.",
        clean_files,
        spec.family,
        conf_prof,
        expect_noop=True,
    )
    rows.append(
        execute_scripted(
            conf_task,
            make_prompt_variants(conf_prof)[(fh + 2) % 4],
            conf_actions_opts[fh % len(conf_actions_opts)],
            conf_summaries[fh % len(conf_summaries)],
            expect_green=True,
        )
    )
    return rows, []


def main() -> None:
    rng = random.Random(SEED)

    # Hard-assert ZERO overlap with eval_agent_v1.jsonl AND generate_hermes_v1.py!
    existing_agent = set()
    if (DATA / "eval_agent_v1.jsonl").is_file():
        existing_agent = {
            json.loads(ln).get("family", "")
            for ln in (DATA / "eval_agent_v1.jsonl").read_text(encoding="utf8").splitlines()
            if ln.strip()
        }
    from data.generate_hermes_v1 import DOMAIN_SPECS as HERMES_SPECS
    hermes_fams = {s.family for s in HERMES_SPECS}

    spec_fams = {s.family for s in DOMAIN_SPECS}
    assert len(spec_fams) == len(DOMAIN_SPECS), "Duplicate family in OpenClaw DOMAIN_SPECS"
    assert not (spec_fams & existing_agent), f"Overlap with eval_agent_v1: {spec_fams & existing_agent}"
    assert not (spec_fams & hermes_fams), f"Overlap with hermes_v1: {spec_fams & hermes_fams}"

    train_fams = {s.family for s in DOMAIN_SPECS if s.split == "train"}
    val_fams = {s.family for s in DOMAIN_SPECS if s.split == "val"}
    eval_fams = {s.family for s in DOMAIN_SPECS if s.split == "eval"}
    assert not (train_fams & val_fams) and not (train_fams & eval_fams) and not (val_fams & eval_fams)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    eval_tasks: list[dict[str, Any]] = []

    for spec in DOMAIN_SPECS:
        rows, ev = build_for_spec(spec, rng)
        if spec.split == "train":
            train_rows.extend(rows)
        elif spec.split == "val":
            val_rows.extend(rows)
        else:
            eval_tasks.extend(ev)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    DATA.mkdir(parents=True, exist_ok=True)
    DIST.mkdir(parents=True, exist_ok=True)

    train_path = DATA / "openclaw_v1_train.jsonl"
    val_path = DATA / "openclaw_v1_val.jsonl"
    eval_path = DATA / "eval_openclaw_v1.jsonl"
    summary_path = DATA / "openclaw_v1_summary.json"
    bundle_path = DIST / "knurl_openclaw_v1_bundle.tar.gz"

    train_path.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf8")
    val_path.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf8")
    eval_path.write_text("\n".join(json.dumps(t) for t in eval_tasks) + "\n", encoding="utf8")

    with tarfile.open(bundle_path, "w:gz") as tf:
        tf.add(train_path, arcname="openclaw_v1_train.jsonl")
        tf.add(val_path, arcname="openclaw_v1_val.jsonl")

    summary = {
        "seed": SEED,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "eval_tasks": len(eval_tasks),
        "train_families": len(train_fams),
        "val_families": len(val_fams),
        "eval_families": len(eval_fams),
        "profile_counts_train": dict(Counter(r["profile"] for r in train_rows)),
        "train_family_max": Counter(r["family"] for r in train_rows).most_common(1)[0],
        "max_chat_chars_train": max(sum(len(m.get("content", "")) for m in r["messages"]) for r in train_rows),
        "bundle": str(bundle_path.relative_to(ROOT)),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
