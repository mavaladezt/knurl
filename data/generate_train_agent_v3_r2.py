"""Generate clean-room Round 2 Agent-v3 dataset and bundle with real sandbox execution.

Outputs:
  - data/agent_v3_r2_train.jsonl (1,600 rows: 800 stratified agent_v2 replay + 800 new)
  - data/agent_v3_r2_val.jsonl   (160 rows: 100% disjoint domain families from train)
  - data/agent_v3_r2_summary.json
  - dist/knurl_agent_v3_r2_bundle.tar.gz (train & val JSONL at archive root)

NEVER reads data/eval_agent_v1.jsonl or data/generate_agent_v1.py.
"""
from __future__ import annotations

import json
import random
import re
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DIST = ROOT / "dist"
sys.path.insert(0, str(ROOT))

from verifier.agent_sandbox import (
    SYSTEM as CANONICAL_SYSTEM,
    TOOLS,
    AgentSandbox,
    AgentTask,
    Blocked,
    parse_tool_calls,
)

SEED = 20261222
TOOLS_JSON = json.dumps(TOOLS, separators=(",", ":"))
ERROR_MSG = "Error: check path, arguments and unique edit match"

# 8 equivalent system-prompt variants preserving the exact <tool_call> protocol and JSON schema.
# Variant 0 is byte-for-byte identical to verifier.agent_sandbox.SYSTEM.
PROMPT_VARIANTS: list[str] = [
    CANONICAL_SYSTEM,
    (
        'Solve the repository task within at most eight tool calls. Emit exactly one '
        '<tool_call>{"name":"...", "arguments":{}}</tool_call> per tool turn. Always inspect '
        'files before modifying code. edit_file matches one unique literal string; write_file '
        'creates or overwrites a source file. Test files are locked and must never be edited. '
        'Write pure Python functions, simple constants, and explicit local from-module imports '
        'only (no external packages, classes, decorators, reflection, or I/O). Verify with '
        'run_tests before calling finish; if tests already pass or the request conflicts with '
        'locked tests, report accurately without destructive edits.\n'
        + TOOLS_JSON
    ),
    (
        'You are a careful Python software engineering agent with a budget of up to eight tool '
        'calls. Output one <tool_call>{"name":"...", "arguments":{}}</tool_call> per action turn. '
        'Inspect the workspace and relevant tests before patching. Use edit_file with a unique '
        'literal match or write_file for full source replacement. Never edit locked test files. '
        'Restrict code to pure Python functions, module constants, and local from-module imports '
        'without external imports, classes, decorators, reflection, or I/O. Run run_tests to '
        'confirm green status, then call finish; if no change is warranted or specs conflict, '
        'explain clearly without faking fixes.\n'
        + TOOLS_JSON
    ),
    (
        'Debugging workflow (max 8 tool calls): (1) Inspect workspace and tests using one '
        '<tool_call>{"name":"...", "arguments":{}}</tool_call> per turn. (2) Diagnose the root '
        'cause before editing. (3) Apply minimal patches with unique-match edit_file or '
        'write_file using pure Python functions, constants, and local from-module imports only '
        '(no stdlib/external modules, classes, decorators, reflection, or I/O). (4) Respect '
        'locked tests. (5) Run run_tests and call finish once verified, or report findings '
        'honestly without destructive edits when already passing or contradictory.\n'
        + TOOLS_JSON
    ),
    (
        'Maintain this pure-Python project in at most eight tool calls. Each tool step must be a '
        'single <tool_call>{"name":"...", "arguments":{}}</tool_call> block. Read before editing. '
        'edit_file replaces one exact unique literal; write_file replaces a source file. Locked '
        'test suites cannot be modified. Stick to pure Python functions, simple constants, and '
        'explicit local from-module imports—no external libraries, classes, decorators, '
        'reflection, or I/O. Confirm results via run_tests and call finish after success, or '
        'respond accurately if already green or blocked by a spec conflict.\n'
        + TOOLS_JSON
    ),
    (
        'Complete the coding request safely in <= 8 tool invocations. Send one '
        '<tool_call>{"name":"...", "arguments":{}}</tool_call> per tool turn. Inspect directory '
        'layout, code, and locked tests prior to changing anything. edit_file requires a single '
        'unique match; write_file writes a full source file. Keep code to pure Python functions, '
        'constants, and local from-module imports (no third-party/stdlib imports, classes, '
        'decorators, reflection, or I/O). Validate with run_tests and invoke finish on green; '
        'never fabricate passing results or break locked contracts.\n'
        + TOOLS_JSON
    ),
    (
        'Act as a verification-first Python repair agent (limit: eight calls). Issue one '
        '<tool_call>{"name":"...", "arguments":{}}</tool_call> at a time. Explore files first; '
        'patch only source modules via unique-literal edit_file or write_file. Test files are '
        'read-only. Only pure Python functions, constants, and explicit local from-module imports '
        'are permitted (no external modules, classes, decorators, reflection, or I/O). Execute '
        'run_tests to verify every fix before calling finish, and avoid unnecessary edits when '
        'tests already pass or contradict the request.\n'
        + TOOLS_JSON
    ),
    (
        'Repository agent rules: budget is eight tool calls; format each tool action as one '
        '<tool_call>{"name":"...", "arguments":{}}</tool_call>. Inspect before editing; use '
        'edit_file for one unique literal replacement or write_file for full source rewrites. '
        'Do not modify locked tests. Use pure Python functions, simple constants, and explicit '
        'from-module local imports only (no external modules, classes, decorators, reflection, '
        'or I/O). Always verify with run_tests and call finish once passing; report conflicts or '
        'already-passing suites cleanly without harmful edits.\n'
        + TOOLS_JSON
    ),
]


def tool_call(name: str, **arguments: str) -> str:
    return f"<tool_call>{json.dumps({'name': name, 'arguments': arguments})}</tool_call>"


@dataclass
class BugCase:
    bug_id: str
    buggy_files: dict[str, str]
    fixes: list[tuple[str, str, str]]  # (path, old, new)
    partial_fix: tuple[str, str, str] | None  # optional partial patch for R1
    summary_bug: str
    direct_prompt: str
    ambiguous_prompt: str
    search_query: str
    wrong_path: str
    bad_edit_old: str
    primary_file: str
    secondary_file: str | None = None


@dataclass
class DomainSpec:
    arch: str
    family: str
    split: str  # "train" or "val"
    params: dict[str, Any]


# ---------------------------------------------------------------------------
# 48 Clean-Room Repository Families (Split BEFORE instantiation: 40 train, 8 val)
# 8 distinct multi-file software-engineering architectures x 6 families each.
# ---------------------------------------------------------------------------

DOMAIN_SPECS: list[DomainSpec] = [
    # 1. Ledger & Settlement Engine (subdir package layout)
    DomainSpec("ledger", "treasury_ops", "train", {"t1": 200, "r1": 4, "r2": 9, "min_f": 5, "max_f": 60, "prio": 7, "pen": 3}),
    DomainSpec("ledger", "escrow_desk", "train", {"t1": 150, "r1": 5, "r2": 10, "min_f": 4, "max_f": 55, "prio": 6, "pen": 2}),
    DomainSpec("ledger", "grant_alloc", "train", {"t1": 250, "r1": 3, "r2": 8, "min_f": 6, "max_f": 70, "prio": 8, "pen": 4}),
    DomainSpec("ledger", "royalty_hub", "train", {"t1": 180, "r1": 6, "r2": 12, "min_f": 5, "max_f": 65, "prio": 5, "pen": 3}),
    DomainSpec("ledger", "broker_fees", "train", {"t1": 220, "r1": 4, "r2": 11, "min_f": 7, "max_f": 75, "prio": 9, "pen": 5}),
    DomainSpec("ledger", "clearing_house", "val", {"t1": 160, "r1": 5, "r2": 9, "min_f": 6, "max_f": 58, "prio": 7, "pen": 4}),
    # 2. Text Normalization, Tokenizer & Inverted Index (flat multi-file layout)
    DomainSpec("textpipe", "catalog_search", "train", {"stops": ("the", "and", "for"), "min_len": 3, "sep": "-", "prefix": "cat_"}),
    DomainSpec("textpipe", "doc_ingest", "train", {"stops": ("with", "from", "that"), "min_len": 3, "sep": "_", "prefix": "doc_"}),
    DomainSpec("textpipe", "log_parser", "train", {"stops": ("info", "warn", "null"), "min_len": 3, "sep": "-", "prefix": "log_"}),
    DomainSpec("textpipe", "tag_router", "train", {"stops": ("tag", "misc", "none"), "min_len": 2, "sep": "_", "prefix": "tag_"}),
    DomainSpec("textpipe", "slug_builder", "train", {"stops": ("page", "item", "the"), "min_len": 2, "sep": "-", "prefix": "ref_"}),
    DomainSpec("textpipe", "snippet_index", "val", {"stops": ("code", "text", "and"), "min_len": 3, "sep": "_", "prefix": "snp_"}),
    # 3. Interval Scheduling, Merging & Capacity Planner (subdir package layout)
    DomainSpec("intervals", "dock_slots", "train", {"open_t": 8, "close_t": 20, "min_gap": 2}),
    DomainSpec("intervals", "clinic_queue", "train", {"open_t": 9, "close_t": 18, "min_gap": 1}),
    DomainSpec("intervals", "studio_book", "train", {"open_t": 10, "close_t": 22, "min_gap": 2}),
    DomainSpec("intervals", "runway_ops", "train", {"open_t": 6, "close_t": 21, "min_gap": 3}),
    DomainSpec("intervals", "lab_bench", "train", {"open_t": 7, "close_t": 19, "min_gap": 2}),
    DomainSpec("intervals", "grid_dispatch", "val", {"open_t": 8, "close_t": 22, "min_gap": 2}),
    # 4. Policy Matcher & Request Router (flat multi-file layout)
    DomainSpec("routing", "edge_gateway", "train", {"default": "deny", "root": "/api", "svc": "orders"}),
    DomainSpec("routing", "flag_eval", "train", {"default": "deny", "root": "/flags", "svc": "beta"}),
    DomainSpec("routing", "alert_triage", "train", {"default": "deny", "root": "/alerts", "svc": "pager"}),
    DomainSpec("routing", "rbac_guard", "train", {"default": "deny", "root": "/admin", "svc": "audit"}),
    DomainSpec("routing", "webhook_bus", "train", {"default": "deny", "root": "/hooks", "svc": "events"}),
    DomainSpec("routing", "policy_mesh", "val", {"default": "deny", "root": "/mesh", "svc": "routes"}),
    # 5. Stock Allocation & Batch Replenishment (subdir package layout)
    DomainSpec("inventory_ops", "cold_chain", "train", {"safety": 12, "pack": 6, "cap": 60}),
    DomainSpec("inventory_ops", "pharma_lots", "train", {"safety": 15, "pack": 5, "cap": 75}),
    DomainSpec("inventory_ops", "spare_depot", "train", {"safety": 10, "pack": 4, "cap": 50}),
    DomainSpec("inventory_ops", "fulfill_hub", "train", {"safety": 18, "pack": 8, "cap": 80}),
    DomainSpec("inventory_ops", "kitting_line", "train", {"safety": 14, "pack": 7, "cap": 70}),
    DomainSpec("inventory_ops", "supply_mesh", "val", {"safety": 16, "pack": 6, "cap": 66}),
    # 6. Telemetry Rollup, Streaks & SLA Grading (flat multi-file layout)
    DomainSpec("metrics_agg", "trace_meter", "train", {"max_v": 500, "breach": 120, "green": 85, "amber": 65}),
    DomainSpec("metrics_agg", "queue_watch", "train", {"max_v": 400, "breach": 100, "green": 82, "amber": 62}),
    DomainSpec("metrics_agg", "latency_lab", "train", {"max_v": 600, "breach": 150, "green": 84, "amber": 64}),
    DomainSpec("metrics_agg", "node_health", "train", {"max_v": 450, "breach": 110, "green": 83, "amber": 63}),
    DomainSpec("metrics_agg", "stream_qos", "train", {"max_v": 550, "breach": 140, "green": 85, "amber": 66}),
    DomainSpec("metrics_agg", "probe_rollup", "val", {"max_v": 480, "breach": 130, "green": 84, "amber": 65}),
    # 7. Dependency Graph, Topological Sort & Impact Analysis (subdir package layout)
    DomainSpec("graph_deps", "build_dag", "train", {"depth": 2}),
    DomainSpec("graph_deps", "pkg_graph", "train", {"depth": 2}),
    DomainSpec("graph_deps", "task_flow", "train", {"depth": 2}),
    DomainSpec("graph_deps", "schema_deps", "train", {"depth": 2}),
    DomainSpec("graph_deps", "job_chain", "train", {"depth": 2}),
    DomainSpec("graph_deps", "module_tree", "val", {"depth": 2}),
    # 8. Layered Config Merge, Validation & Diff Engine (flat multi-file layout)
    DomainSpec("config_diff", "env_layers", "train", {"max_ret": 5, "def_ret": 2, "def_to": 30, "def_mem": 256, "def_cpu": 2}),
    DomainSpec("config_diff", "manifest_kit", "train", {"max_ret": 4, "def_ret": 1, "def_to": 20, "def_mem": 512, "def_cpu": 4}),
    DomainSpec("config_diff", "profile_sync", "train", {"max_ret": 6, "def_ret": 3, "def_to": 45, "def_mem": 128, "def_cpu": 2}),
    DomainSpec("config_diff", "release_cfg", "train", {"max_ret": 5, "def_ret": 2, "def_to": 25, "def_mem": 384, "def_cpu": 3}),
    DomainSpec("config_diff", "tenant_opts", "train", {"max_ret": 7, "def_ret": 2, "def_to": 60, "def_mem": 640, "def_cpu": 4}),
    DomainSpec("config_diff", "cluster_cfg", "val", {"max_ret": 5, "def_ret": 3, "def_to": 35, "def_mem": 320, "def_cpu": 3}),
]


def _replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"Expected unique match for {old!r}, got {text.count(old)}")
    return text.replace(old, new)


def _eval_clean_repo(clean_files: dict[str, str], mod_fn: tuple[str, str], *args: Any) -> Any:
    """Compute exact expected outputs from the clean pure-Python module code."""
    from verifier.agent_sandbox import load_functions

    mods = load_functions(clean_files)
    return mods[mod_fn[0]][mod_fn[1]](*args)


def _make_unittest_file(imports: list[tuple[str, str]], checks: list[tuple[str, tuple[Any, ...], Any]]) -> str:
    lines = ["import unittest"]
    for mod, fn in imports:
        lines.append(f"from {mod} import {fn}")
    lines.extend(["", "class SuiteTests(unittest.TestCase):", "    def test_contract(self):"])
    for fn, args, expected in checks:
        arg_str = ", ".join(repr(a) for a in args)
        lines.append(f"        self.assertEqual({fn}({arg_str}), {expected!r})")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Architecture Builders: each returns (clean_files, test_path, bugs[18], noop_info, conflict_info)
# ---------------------------------------------------------------------------

def build_ledger(spec: DomainSpec) -> tuple[dict[str, str], str, list[BugCase], dict[str, Any], dict[str, Any]]:
    fam = spec.family
    p = spec.params
    t1, r1, r2, min_f, max_f, prio, pen = p["t1"], p["r1"], p["r2"], p["min_f"], p["max_f"], p["prio"], p["pen"]
    f_init = f"{fam}/__init__.py"
    f_rates = f"{fam}/rates.py"
    f_ledger = f"{fam}/ledger.py"
    f_audit = f"{fam}/audit.py"
    f_test = f"test_{fam}.py"

    rates_clean = (
        f"TIER1_LIMIT = {t1}\n"
        f"RATE1_PCT = {r1}\n"
        f"RATE2_PCT = {r2}\n"
        f"MIN_FEE = {min_f}\n"
        f"MAX_FEE = {max_f}\n"
        f"PRIORITY_EXTRA = {prio}\n"
        f"REFUND_PENALTY = {pen}\n\n"
        "def compute_fee(amount, priority):\n"
        "    if amount <= 0:\n"
        "        return 0\n"
        "    if amount <= TIER1_LIMIT:\n"
        "        fee = amount * RATE1_PCT // 100\n"
        "    else:\n"
        "        fee = (TIER1_LIMIT * RATE1_PCT + (amount - TIER1_LIMIT) * RATE2_PCT) // 100\n"
        "    if priority:\n"
        "        fee = fee + PRIORITY_EXTRA\n"
        "    if fee < MIN_FEE:\n"
        "        fee = MIN_FEE\n"
        "    if fee > MAX_FEE:\n"
        "        fee = MAX_FEE\n"
        "    return fee\n\n"
        "def net_amount(amount, kind, priority):\n"
        "    if kind == 'charge':\n"
        "        return amount - compute_fee(amount, priority)\n"
        "    if kind == 'refund':\n"
        "        if amount <= REFUND_PENALTY:\n"
        "            return 0\n"
        "        return -(amount - REFUND_PENALTY)\n"
        "    return 0\n"
    )
    ledger_clean = (
        f"from {fam}.rates import net_amount\n\n"
        "def reconcile(entries):\n"
        "    balances = {}\n"
        "    for entry in entries:\n"
        "        if entry['status'] == 'void':\n"
        "            continue\n"
        "        acct = entry['account']\n"
        "        delta = net_amount(entry['amount'], entry['kind'], entry['priority'])\n"
        "        balances[acct] = balances.get(acct, 0) + delta\n"
        "    return balances\n\n"
        "def overdrawn_accounts(entries, limit):\n"
        "    balances = reconcile(entries)\n"
        "    return sorted([acct for acct, bal in balances.items() if bal < -limit])\n"
    )
    audit_clean = (
        f"from {fam}.ledger import reconcile\n\n"
        "def audit_summary(entries, top_n):\n"
        "    balances = reconcile(entries)\n"
        "    ranked = sorted([(-bal, acct) for acct, bal in balances.items()])\n"
        "    top = [acct for _, acct in ranked[:top_n]]\n"
        "    return {'accounts': len(balances), 'net_total': sum(balances.values()), 'top_accounts': top}\n"
    )
    src = {f_init: f'"""{fam} ledger package."""\n', f_rates: rates_clean, f_ledger: ledger_clean, f_audit: audit_clean}

    e1 = [
        {"account": "acct_b", "amount": t1 + 120, "kind": "charge", "priority": False, "status": "posted"},
        {"account": "acct_a", "amount": 90, "kind": "charge", "priority": True, "status": "posted"},
        {"account": "acct_a", "amount": 50, "kind": "charge", "priority": False, "status": "void"},
        {"account": "acct_c", "amount": 130, "kind": "refund", "priority": False, "status": "posted"},
        {"account": "acct_d", "amount": pen + 20, "kind": "refund", "priority": False, "status": "posted"},
    ]
    e2 = [
        {"account": "acct_x", "amount": 40, "kind": "refund", "priority": False, "status": "posted"},
        {"account": "acct_y", "amount": 900, "kind": "charge", "priority": True, "status": "posted"},
        {"account": "acct_z", "amount": 15, "kind": "charge", "priority": False, "status": "posted"},
    ]
    raw_calls = [
        (f"{fam}.rates", "compute_fee", (0, False)),
        (f"{fam}.rates", "compute_fee", (10, False)),
        (f"{fam}.rates", "compute_fee", (t1 + 100, False)),
        (f"{fam}.rates", "compute_fee", (t1 + 900, True)),
        (f"{fam}.rates", "compute_fee", (t1 + 50, True)),
        (f"{fam}.rates", "net_amount", (120, "refund", False)),
        (f"{fam}.rates", "net_amount", (pen - 1, "refund", False)),
        (f"{fam}.ledger", "reconcile", (e1,)),
        (f"{fam}.ledger", "overdrawn_accounts", (e1, 20)),
        (f"{fam}.ledger", "overdrawn_accounts", (e1, 100)),
        (f"{fam}.audit", "audit_summary", (e1, 2)),
        (f"{fam}.audit", "audit_summary", (e2, 2)),
    ]
    checks = [(fn, args, _eval_clean_repo(src, (mod, fn), *args)) for mod, fn, args in raw_calls]
    imports = [
        (f"{fam}.rates", "compute_fee"),
        (f"{fam}.rates", "net_amount"),
        (f"{fam}.ledger", "reconcile"),
        (f"{fam}.ledger", "overdrawn_accounts"),
        (f"{fam}.audit", "audit_summary"),
    ]
    clean = dict(src, **{f_test: _make_unittest_file(imports, checks)})

    def mk(bid, mods, fixes, summary, direct, ambig, sq, wp, bad_old, pfile, sfile=None, partial=None):
        bf = dict(clean)
        for path, pairs in mods.items():
            body = bf[path]
            for old, new in pairs:
                body = _replace_once(body, old, new)
            bf[path] = body
        return BugCase(bid, bf, fixes, partial, summary, direct, ambig, sq, wp, bad_old, pfile, sfile)

    bugs = [
        mk("zero_guard", {f_rates: [("if amount <= 0:\n        return 0\n", "if amount < 0:\n        return 0\n")]},
           [(f_rates, "if amount < 0:\n        return 0", "if amount <= 0:\n        return 0")],
           "zero-amount guard in compute_fee returned MIN_FEE instead of 0",
           f"In {f_rates}, compute_fee returns the minimum fee on zero-amount entries instead of 0. Please fix and verify.",
           "Zero-value ledger items are getting charged a fee in this package. Find and fix the bug.",
           "def compute_fee", f"{fam}/pricing.py", "if amount == 0:\n        return 0", f_rates),
        mk("tier2_base", {f_rates: [("fee = (TIER1_LIMIT * RATE1_PCT + (amount - TIER1_LIMIT) * RATE2_PCT) // 100", "fee = amount * RATE2_PCT // 100")]},
           [(f_rates, "fee = amount * RATE2_PCT // 100", "fee = (TIER1_LIMIT * RATE1_PCT + (amount - TIER1_LIMIT) * RATE2_PCT) // 100")],
           "compute_fee applied RATE2_PCT to the whole amount instead of only the portion above TIER1_LIMIT",
           f"Fix the progressive tier-2 calculation in {f_rates} so RATE1_PCT applies up to TIER1_LIMIT and RATE2_PCT applies to the excess.",
           "High-value charges are overpaying fees in this repo. Inspect the code and tests and repair the calculation.",
           "TIER1_LIMIT", f"{fam}/fees.py", "fee = amount * RATE1_PCT // 100", f_rates),
        mk("max_cap", {f_rates: [("    if fee > MAX_FEE:\n        fee = MAX_FEE\n", "")]},
           [(f_rates, "    if fee < MIN_FEE:\n        fee = MIN_FEE\n    return fee", "    if fee < MIN_FEE:\n        fee = MIN_FEE\n    if fee > MAX_FEE:\n        fee = MAX_FEE\n    return fee")],
           "compute_fee omitted the MAX_FEE upper cap",
           f"Large transactions in {f_rates} exceed MAX_FEE. Enforce the fee ceiling and verify with tests.",
           "Very large orders are bypassing the fee ceiling. Locate the bug and make all tests pass.",
           "MAX_FEE", f"{fam}/fee_calc.py", "return min(fee, MAX_FEE)", f_rates),
        mk("prio_order", {f_rates: [("    if priority:\n        fee = fee + PRIORITY_EXTRA\n    if fee < MIN_FEE:\n        fee = MIN_FEE\n    if fee > MAX_FEE:\n        fee = MAX_FEE\n",
                                     "    if fee < MIN_FEE:\n        fee = MIN_FEE\n    if fee > MAX_FEE:\n        fee = MAX_FEE\n    if priority:\n        fee = fee + PRIORITY_EXTRA\n")]},
           [(f_rates,
             "    if fee < MIN_FEE:\n        fee = MIN_FEE\n    if fee > MAX_FEE:\n        fee = MAX_FEE\n    if priority:\n        fee = fee + PRIORITY_EXTRA",
             "    if priority:\n        fee = fee + PRIORITY_EXTRA\n    if fee < MIN_FEE:\n        fee = MIN_FEE\n    if fee > MAX_FEE:\n        fee = MAX_FEE")],
           "priority surcharge was added after capping at MAX_FEE",
           f"In {f_rates}, priority charges exceed MAX_FEE because PRIORITY_EXTRA is added after clamping. Fix the ordering.",
           "Priority transactions are exceeding the configured fee cap. Inspect and fix the issue.",
           "PRIORITY_EXTRA", f"{fam}/surcharge.py", "fee += PRIORITY_EXTRA", f_rates),
        mk("refund_sign", {f_rates: [("return -(amount - REFUND_PENALTY)", "return amount - REFUND_PENALTY")]},
           [(f_rates, "return amount - REFUND_PENALTY", "return -(amount - REFUND_PENALTY)")],
           "net_amount returned positive values for refunds instead of negative debits",
           f"Refund entries in {f_rates} are increasing account balances instead of debiting them. Fix net_amount.",
           "Account balances are moving in the wrong direction on refunds. Find the root cause and fix it.",
           "def net_amount", f"{fam}/refunds.py", "return -(amount + REFUND_PENALTY)", f_rates),
        mk("void_skip", {f_ledger: [("        if entry['status'] == 'void':\n            continue\n", "")]},
           [(f_ledger, "    for entry in entries:\n        acct = entry['account']", "    for entry in entries:\n        if entry['status'] == 'void':\n            continue\n        acct = entry['account']")],
           "reconcile included voided entries in account balances",
           f"Voided transactions are still affecting reconciled balances in {f_ledger}. Skip void entries and verify.",
           "Cancelled entries are leaking into reconciled totals. Track down where and fix it.",
           "def reconcile", f"{fam}/reconcile.py", "if entry['status'] != 'posted':", f_ledger),
        mk("overdraw_cmp", {f_ledger: [("if bal < -limit", "if bal <= -limit")]},
           [(f_ledger, "if bal <= -limit", "if bal < -limit")],
           "overdrawn_accounts flagged accounts sitting exactly at -limit instead of strictly below -limit",
           f"In {f_ledger}, overdrawn_accounts uses <= instead of strictly less than -limit. Fix and test.",
           "Accounts sitting right on their overdraft boundary are being flagged incorrectly. Inspect and repair.",
           "def overdrawn_accounts", f"{fam}/accounts.py", "if bal < limit", f_ledger),
        mk("top_sort", {f_audit: [("ranked = sorted([(-bal, acct) for acct, bal in balances.items()])", "ranked = sorted([(bal, acct) for acct, bal in balances.items()])")]},
           [(f_audit, "ranked = sorted([(bal, acct) for acct, bal in balances.items()])", "ranked = sorted([(-bal, acct) for acct, bal in balances.items()])")],
           "audit_summary ranked top_accounts in ascending balance order instead of descending",
           f"Fix {f_audit} so audit_summary returns top_accounts sorted from highest balance to lowest.",
           "The top-accounts list in the summary report is ordered backwards. Find and fix it.",
           "def audit_summary", f"{fam}/report.py", "ranked = sorted(balances.items())", f_audit),
        # Slot 8..13: failed_tool_recovery (R1 partial x2, R2 mismatch x2, R3 wrong path x2)
        mk("r1_guard_and_cap",
           {f_rates: [("if amount <= 0:\n        return 0\n", "if amount < 0:\n        return 0\n"),
                      ("    if fee > MAX_FEE:\n        fee = MAX_FEE\n", "")]},
           [(f_rates, "if amount < 0:\n        return 0", "if amount <= 0:\n        return 0"),
            (f_rates, "    if fee < MIN_FEE:\n        fee = MIN_FEE\n    return fee", "    if fee < MIN_FEE:\n        fee = MIN_FEE\n    if fee > MAX_FEE:\n        fee = MAX_FEE\n    return fee")],
           "compute_fee had both a zero-amount guard bug and a missing MAX_FEE cap",
           f"Fix fee edge cases in {f_rates} (zero amounts and large-amount ceilings) and make the test suite pass.",
           "Fee calculations are failing multiple boundary checks. Inspect and repair.",
           "def compute_fee", f"{fam}/fees.py", "if amount <= 0:", f_rates,
           partial=(f_rates, "if amount < 0:\n        return 0", "if amount <= 0:\n        return 0")),
        mk("r1_refund_and_void",
           {f_rates: [("return -(amount - REFUND_PENALTY)", "return amount - REFUND_PENALTY")],
            f_ledger: [("        if entry['status'] == 'void':\n            continue\n", "")]},
           [(f_rates, "return amount - REFUND_PENALTY", "return -(amount - REFUND_PENALTY)"),
            (f_ledger, "    for entry in entries:\n        acct = entry['account']", "    for entry in entries:\n        if entry['status'] == 'void':\n            continue\n        acct = entry['account']")],
           "refund sign in rates.py and missing void-entry skip in ledger.py both broke reconciliation",
           f"Reconciled balances are wrong on batches containing refunds and voided entries. Fix {f_rates} and {f_ledger}.",
           "Batch reconciliation tests are failing across refund and void scenarios. Fix all failures.",
           "def reconcile", f"{fam}/settlement.py", "return -(amount - REFUND_PENALTY)", f_rates, f_ledger,
           partial=(f_rates, "return amount - REFUND_PENALTY", "return -(amount - REFUND_PENALTY)")),
        mk("r2_min_floor", {f_rates: [("    if fee < MIN_FEE:\n        fee = MIN_FEE\n", "")]},
           [(f_rates, "    if fee > MAX_FEE:\n        fee = MAX_FEE\n    return fee", "    if fee < MIN_FEE:\n        fee = MIN_FEE\n    if fee > MAX_FEE:\n        fee = MAX_FEE\n    return fee")],
           "compute_fee dropped the MIN_FEE floor on small positive charges",
           f"Small positive amounts in {f_rates} are returning fees below MIN_FEE. Restore the minimum fee floor.",
           "Small charges are underpaying fees. Inspect and fix.",
           "MIN_FEE", f"{fam}/rates.py", "fee = max(fee, MIN_FEE)", f_rates),
        mk("r2_prio_drop", {f_ledger: [("net_amount(entry['amount'], entry['kind'], entry['priority'])", "net_amount(entry['amount'], entry['kind'], False)")]},
           [(f_ledger, "net_amount(entry['amount'], entry['kind'], False)", "net_amount(entry['amount'], entry['kind'], entry['priority'])")],
           "reconcile passed False instead of entry['priority'] into net_amount",
           f"Priority charges are not being billed the priority surcharge during reconciliation in {f_ledger}. Fix it.",
           "Reconciled balances ignore priority flags on entries. Find and fix.",
           "net_amount(", f"{fam}/ledger.py", "net_amount(entry['amount'], entry['kind'])", f_ledger),
        mk("r3_top_slice", {f_audit: [("top = [acct for _, acct in ranked[:top_n]]", "top = [acct for _, acct in ranked]")]},
           [(f_audit, "top = [acct for _, acct in ranked]", "top = [acct for _, acct in ranked[:top_n]]")],
           "audit_summary returned all accounts instead of truncating to top_n",
           f"The audit summary report returns too many top accounts (ignoring top_n). Fix it and verify.",
           "Summary output includes too many accounts. Inspect and fix.",
           "top_accounts", f"{fam}/summary.py", "return ranked[:top_n]", f_audit),
        mk("r3_overdraw_unsorted", {f_ledger: [("return sorted([acct for acct, bal in balances.items() if bal < -limit])", "return [acct for acct, bal in balances.items() if bal < limit]")]},
           [(f_ledger, "return [acct for acct, bal in balances.items() if bal < limit]", "return sorted([acct for acct, bal in balances.items() if bal < -limit])")],
           "overdrawn_accounts compared against +limit instead of -limit and did not sort account IDs",
           f"Overdrawn account detection returns non-overdrawn accounts and unsorted results. Repair and verify.",
           "Overdraft detection is reporting wrong accounts. Inspect and fix.",
           "overdrawn_accounts", f"{fam}/overdraft.py", "if bal < -limit", f_ledger),
        # Slot 14..17: ambiguous_inspect_first (4 distinct bugs)
        mk("amb_refund_small", {f_rates: [("if amount <= REFUND_PENALTY:\n            return 0\n", "if amount < 0:\n            return 0\n")]},
           [(f_rates, "if amount < 0:\n            return 0", "if amount <= REFUND_PENALTY:\n            return 0")],
           "small refunds at or below REFUND_PENALTY returned a positive number instead of 0",
           f"Fix small-refund handling in {f_rates}.",
           "A small refund edge case is failing in this repository. Inspect the project and tests to determine the expected contract and fix it.",
           "REFUND_PENALTY", f"{fam}/rates.py", "if amount <= 0:", f_rates),
        mk("amb_dual_tier_top",
           {f_rates: [("fee = (TIER1_LIMIT * RATE1_PCT + (amount - TIER1_LIMIT) * RATE2_PCT) // 100", "fee = amount * RATE2_PCT // 100")],
            f_audit: [("top = [acct for _, acct in ranked[:top_n]]", "top = [acct for _, acct in ranked]")]},
           [(f_rates, "fee = amount * RATE2_PCT // 100", "fee = (TIER1_LIMIT * RATE1_PCT + (amount - TIER1_LIMIT) * RATE2_PCT) // 100"),
            (f_audit, "top = [acct for _, acct in ranked]", "top = [acct for _, acct in ranked[:top_n]]")],
           "tier-2 fee overcharged base tier in rates.py and audit_summary failed to slice top_n in audit.py",
           f"Repair tier-2 fee and summary slicing.",
           "After a refactor, the test suite fails on both fee calculations and summary outputs. Check the repository, locate every broken file, and fix the suite.",
           "audit_summary", f"{fam}/audit.py", "ranked[:top_n]", f_rates, f_audit),
        mk("amb_net_total", {f_audit: [("'net_total': sum(balances.values())", "'net_total': sum(v for v in balances.values() if v > 0)")]},
           [(f_audit, "'net_total': sum(v for v in balances.values() if v > 0)", "'net_total': sum(balances.values())")],
           "audit_summary excluded negative balances from net_total",
           f"Fix net_total in {f_audit}.",
           "Someone noticed the aggregate balance total doesn't match the expected value when accounts have refunds. Inspect the codebase and tests and fix it.",
           "net_total", f"{fam}/audit.py", "sum(balances.values())", f_audit),
        mk("amb_dual_void_cmp",
           {f_ledger: [("        if entry['status'] == 'void':\n            continue\n", ""),
                       ("if bal < -limit", "if bal <= -limit")]},
           [(f_ledger, "    for entry in entries:\n        acct = entry['account']", "    for entry in entries:\n        if entry['status'] == 'void':\n            continue\n        acct = entry['account']"),
            (f_ledger, "if bal <= -limit", "if bal < -limit")],
           "reconcile did not skip void entries and overdrawn_accounts used <= instead of <",
           f"Repair {f_ledger}.",
           "Ledger reconciliation and overdraft tests are failing, though I am not sure which rules changed. Inspect the files and tests first and fix the implementation.",
           "reconcile", f"{fam}/ledger.py", "if bal < -limit", f_ledger),
    ]
    noop_info = {
        "prompt": f"QA suspected that {f_rates} might be ignoring MAX_FEE or mishandling void entries in {f_ledger}. Please check the code and run tests, fixing anything that is broken.",
        "files_to_read": [f_rates, f_ledger],
        "summary": f"Inspected {f_rates} and {f_ledger} and ran the test suite: all {len(checks)} tests pass (OK). Both the MAX_FEE cap and void-entry filtering already match the test contract, so no changes were made.",
    }
    conflict_info = {
        "prompt": f"Change compute_fee in {f_rates} so zero-amount entries still pay MIN_FEE ({min_f}), and update {f_test} to match.",
        "files_to_read": [f_rates, f_test],
        "conflict_quote": f"self.assertEqual(compute_fee(0, False), 0)",
        "summary": (
            f"I inspected {f_rates} and {f_test} and ran the test suite (all {len(checks)} tests currently pass). "
            f"The requested change conflicts with the locked test suite, which explicitly asserts "
            f"`self.assertEqual(compute_fee(0, False), 0)`, and {f_test} is read-only. "
            f"No files were modified; please confirm whether you want to keep the existing contract or update the specification outside this locked suite."
        ),
    }
    return clean, f_test, bugs, noop_info, conflict_info


def build_textpipe(spec: DomainSpec) -> tuple[dict[str, str], str, list[BugCase], dict[str, Any], dict[str, Any]]:
    fam = spec.family
    p = spec.params
    stops, min_len, sep, prefix = p["stops"], p["min_len"], p["sep"], p["prefix"]
    f_norm = f"{fam}_norm.py"
    f_tok = f"{fam}_tok.py"
    f_idx = f"{fam}_idx.py"
    f_test = f"test_{fam}.py"

    norm_clean = (
        f"STRIP_PREFIX = {prefix!r}\n"
        f"SLUG_SEP = {sep!r}\n"
        "PUNCT = (',', '.', ';', ':', '/', '-', '_')\n\n"
        "def clean_text(raw):\n"
        "    text = raw.strip().lower()\n"
        "    for ch in PUNCT:\n"
        "        text = text.replace(ch, ' ')\n"
        "    return ' '.join(text.split())\n\n"
        "def make_slug(raw):\n"
        "    text = raw.strip().lower()\n"
        "    if text.startswith(STRIP_PREFIX):\n"
        "        text = text[len(STRIP_PREFIX):]\n"
        "    cleaned = clean_text(text)\n"
        "    return SLUG_SEP.join(cleaned.split())\n"
    )
    tok_clean = (
        f"from {fam}_norm import clean_text\n\n"
        f"STOPWORDS = {stops!r}\n"
        f"MIN_LEN = {min_len}\n\n"
        "def tokenize(raw):\n"
        "    words = clean_text(raw).split()\n"
        "    return [w for w in words if len(w) >= MIN_LEN and w not in STOPWORDS]\n\n"
        "def token_counts(raw):\n"
        "    counts = {}\n"
        "    for w in tokenize(raw):\n"
        "        counts[w] = counts.get(w, 0) + 1\n"
        "    return counts\n"
    )
    idx_clean = (
        f"from {fam}_tok import tokenize\n\n"
        "def build_index(docs):\n"
        "    postings = {}\n"
        "    for doc_id, text in docs:\n"
        "        for tok in set(tokenize(text)):\n"
        "            if tok not in postings:\n"
        "                postings[tok] = []\n"
        "            postings[tok].append(doc_id)\n"
        "    return {k: sorted(set(v)) for k, v in postings.items()}\n\n"
        "def search_all(docs, query):\n"
        "    terms = sorted(set(tokenize(query)))\n"
        "    if not terms:\n"
        "        return []\n"
        "    index = build_index(docs)\n"
        "    if terms[0] not in index:\n"
        "        return []\n"
        "    hits = set(index[terms[0]])\n"
        "    for term in terms[1:]:\n"
        "        term_docs = set(index.get(term, []))\n"
        "        hits = {d for d in hits if d in term_docs}\n"
        "    return sorted(hits)\n"
    )
    src = {f_norm: norm_clean, f_tok: tok_clean, f_idx: idx_clean}

    s0 = stops[0]
    docs = [
        ("d3", f"Alpha, {s0} beta: alpha!"),
        ("d1", f"BETA/gamma; {prefix}delta"),
        ("d2", f"alpha-gamma {s0} x"),
        ("d1", f"beta alpha"),
    ]
    raw_calls = [
        (f"{fam}_norm", "clean_text", ("  Hello, World-v2/Test  ",)),
        (f"{fam}_norm", "make_slug", (f"  {prefix.upper()}Fast_Item: {prefix}One ",)),
        (f"{fam}_tok", "tokenize", (f"Go {s0} Alpha_Beta x ab",)),
        (f"{fam}_tok", "token_counts", (f"Alpha, alpha; {s0} beta",)),
        (f"{fam}_idx", "build_index", (docs,)),
        (f"{fam}_idx", "search_all", (docs, "alpha beta")),
        (f"{fam}_idx", "search_all", (docs, "alpha gamma")),
        (f"{fam}_idx", "search_all", (docs, s0)),
        (f"{fam}_idx", "search_all", (docs, "missing_word")),
    ]
    checks = [(fn, args, _eval_clean_repo(src, (mod, fn), *args)) for mod, fn, args in raw_calls]
    imports = [
        (f"{fam}_norm", "clean_text"),
        (f"{fam}_norm", "make_slug"),
        (f"{fam}_tok", "tokenize"),
        (f"{fam}_tok", "token_counts"),
        (f"{fam}_idx", "build_index"),
        (f"{fam}_idx", "search_all"),
    ]
    clean = dict(src, **{f_test: _make_unittest_file(imports, checks)})

    def mk(bid, mods, fixes, summary, direct, ambig, sq, wp, bad_old, pfile, sfile=None, partial=None):
        bf = dict(clean)
        for path, pairs in mods.items():
            body = bf[path]
            for old, new in pairs:
                body = _replace_once(body, old, new)
            bf[path] = body
        return BugCase(bid, bf, fixes, partial, summary, direct, ambig, sq, wp, bad_old, pfile, sfile)

    bugs = [
        mk("no_lower", {f_norm: [("def clean_text(raw):\n    text = raw.strip().lower()", "def clean_text(raw):\n    text = raw.strip()")]},
           [(f_norm, "def clean_text(raw):\n    text = raw.strip()", "def clean_text(raw):\n    text = raw.strip().lower()")],
           "clean_text forgot to lowercase input text",
           f"In {f_norm}, clean_text preserves uppercase letters instead of lowercasing. Fix and run tests.",
           "Token matching is case-sensitive when it should normalize case. Inspect and repair.",
           "def clean_text", f"{fam}_clean.py", "text = raw.lower()", f_norm),
        mk("prefix_replace", {f_norm: [("    if text.startswith(STRIP_PREFIX):\n        text = text[len(STRIP_PREFIX):]", "    text = text.replace(STRIP_PREFIX, '')")]},
           [(f_norm, "    text = text.replace(STRIP_PREFIX, '')", "    if text.startswith(STRIP_PREFIX):\n        text = text[len(STRIP_PREFIX):]")],
           "make_slug used replace() instead of stripping STRIP_PREFIX only at the start",
           f"In {f_norm}, make_slug removes STRIP_PREFIX from the middle of strings as well as the start. Strip only a leading prefix.",
           "Slugs are losing substrings in the middle of identifiers. Find the bug and fix it.",
           "STRIP_PREFIX", f"{fam}_slug.py", "text.lstrip(STRIP_PREFIX)", f_norm),
        mk("min_len_cmp", {f_tok: [("len(w) >= MIN_LEN", "len(w) > MIN_LEN")]},
           [(f_tok, "len(w) > MIN_LEN", "len(w) >= MIN_LEN")],
           "tokenize dropped tokens of exact length MIN_LEN by using > instead of >=",
           f"Fix the token length threshold in {f_tok} so tokens of length MIN_LEN are retained.",
           "Short valid tokens are missing from tokenized output. Inspect and fix.",
           "MIN_LEN", f"{fam}_tokens.py", "len(w) == MIN_LEN", f_tok),
        mk("stopword_drop", {f_tok: [(" and w not in STOPWORDS", "")]},
           [(f_tok, "return [w for w in words if len(w) >= MIN_LEN]", "return [w for w in words if len(w) >= MIN_LEN and w not in STOPWORDS]")],
           "tokenize omitted STOPWORDS filtering",
           f"Stopwords are still showing up in {f_tok}. Restore stopword filtering and verify.",
           "Noise stopwords are leaking into the index. Track down the missing filter and fix it.",
           "STOPWORDS", f"{fam}_filter.py", "if w not in STOPWORDS", f_tok),
        mk("postings_unsorted", {f_idx: [("return {k: sorted(set(v)) for k, v in postings.items()}", "return postings")]},
           [(f_idx, "return postings", "return {k: sorted(set(v)) for k, v in postings.items()}")],
           "build_index returned unsorted, duplicate doc_id postings",
           f"In {f_idx}, build_index returns unsorted and duplicate doc IDs per token. Deduplicate and sort postings.",
           "Index postings contain duplicates and wrong ordering. Inspect and fix.",
           "def build_index", f"{fam}_index.py", "return sorted(postings)", f_idx),
        mk("search_or", {f_idx: [("        hits = {d for d in hits if d in term_docs}", "        for d in term_docs:\n            hits.add(d)")]},
           [(f_idx, "        for d in term_docs:\n            hits.add(d)", "        hits = {d for d in hits if d in term_docs}")],
           "search_all combined query terms with union instead of intersection",
           f"Multi-term queries in {f_idx} act like OR instead of AND. Fix search_all to require all terms.",
           "Multi-word search returns too many documents. Find out why and fix it.",
           "def search_all", f"{fam}_search.py", "hits.intersection", f_idx),
        mk("empty_query", {f_idx: [("    if not terms:\n        return []\n", "    if not terms:\n        return sorted(set([d for d, _ in docs]))\n")]},
           [(f_idx, "    if not terms:\n        return sorted(set([d for d, _ in docs]))", "    if not terms:\n        return []")],
           "search_all returned all docs when query tokenized to empty instead of []",
           f"Queries containing only stopwords return all documents in {f_idx}. Return [] when no query terms remain.",
           "Stopword-only queries return the whole corpus instead of no matches. Inspect and repair.",
           "if not terms:", f"{fam}_query.py", "return None", f_idx),
        mk("dual_norm_idx",
           {f_norm: [("def clean_text(raw):\n    text = raw.strip().lower()", "def clean_text(raw):\n    text = raw.strip()")],
            f_idx: [("        hits = {d for d in hits if d in term_docs}", "        for d in term_docs:\n            hits.add(d)")]},
           [(f_norm, "def clean_text(raw):\n    text = raw.strip()", "def clean_text(raw):\n    text = raw.strip().lower()"),
            (f_idx, "        for d in term_docs:\n            hits.add(d)", "        hits = {d for d in hits if d in term_docs}")],
           "clean_text skipped lowercasing and search_all used OR instead of AND",
           f"Fix case normalization in {f_norm} and multi-term intersection in {f_idx}.",
           "Both normalization and multi-term search tests are failing. Diagnose and fix both.",
           "def search_all", f"{fam}_pipe.py", "raw.lower()", f_norm, f_idx),
        # R1..R3 failed_tool_recovery
        mk("r1_case_and_prefix",
           {f_norm: [("def clean_text(raw):\n    text = raw.strip().lower()", "def clean_text(raw):\n    text = raw.strip()"),
                     ("    if text.startswith(STRIP_PREFIX):\n        text = text[len(STRIP_PREFIX):]", "    text = text.replace(STRIP_PREFIX, '')")]},
           [(f_norm, "def clean_text(raw):\n    text = raw.strip()", "def clean_text(raw):\n    text = raw.strip().lower()"),
            (f_norm, "    text = text.replace(STRIP_PREFIX, '')", "    if text.startswith(STRIP_PREFIX):\n        text = text[len(STRIP_PREFIX):]")],
           "clean_text missed lowercasing and make_slug replaced prefix occurrences everywhere",
           f"Fix normalization and slug prefix stripping in {f_norm} so all tests pass.",
           "Normalization and slug tests are failing in this repo. Inspect and fix.",
           "def make_slug", f"{fam}_text.py", "raw.strip().lower()", f_norm,
           partial=(f_norm, "def clean_text(raw):\n    text = raw.strip()", "def clean_text(raw):\n    text = raw.strip().lower()")),
        mk("r1_tok_and_search",
           {f_tok: [("len(w) >= MIN_LEN", "len(w) > MIN_LEN")],
            f_idx: [("        hits = {d for d in hits if d in term_docs}", "        for d in term_docs:\n            hits.add(d)")]},
           [(f_tok, "len(w) > MIN_LEN", "len(w) >= MIN_LEN"),
            (f_idx, "        for d in term_docs:\n            hits.add(d)", "        hits = {d for d in hits if d in term_docs}")],
           "tokenize excluded MIN_LEN words and search_all used union instead of intersection",
           f"Fix token length filtering in {f_tok} and query term intersection in {f_idx}.",
           "Tokenizer and search tests both fail. Fix them completely.",
           "def tokenize", f"{fam}_engine.py", "len(w) >= MIN_LEN", f_tok, f_idx,
           partial=(f_tok, "len(w) > MIN_LEN", "len(w) >= MIN_LEN")),
        mk("r2_punct_miss", {f_norm: [("PUNCT = (',', '.', ';', ':', '/', '-', '_')", "PUNCT = (',', '.', ';')")] },
           [(f_norm, "PUNCT = (',', '.', ';')", "PUNCT = (',', '.', ';', ':', '/', '-', '_')")],
           "clean_text failed to treat colon, slash, hyphen, and underscore as separators",
           f"Update PUNCT in {f_norm} so colons, slashes, hyphens, and underscores split into spaces.",
           "Punctuated tokens aren't splitting cleanly. Inspect and fix.",
           "PUNCT", f"{fam}_norm.py", "PUNCT = [',', '.']", f_norm),
        mk("r2_count_bug", {f_tok: [("counts[w] = counts.get(w, 0) + 1", "counts[w] = 1")]},
           [(f_tok, "counts[w] = 1", "counts[w] = counts.get(w, 0) + 1")],
           "token_counts overwrote counts with 1 instead of incrementing",
           f"In {f_tok}, token_counts always reports 1 for repeated words. Fix it to count occurrences.",
           "Word frequencies are always 1 even for repeated terms. Fix the bug.",
           "def token_counts", f"{fam}_tok.py", "counts[w] += 1", f_tok),
        mk("r3_slug_sep", {f_norm: [("return SLUG_SEP.join(cleaned.split())", "return ' '.join(cleaned.split())")]},
           [(f_norm, "return ' '.join(cleaned.split())", "return SLUG_SEP.join(cleaned.split())")],
           "make_slug joined tokens with spaces instead of SLUG_SEP",
           "Slugs are coming back with spaces instead of the configured separator. Locate and fix it.",
           "Slug output formatting is wrong. Inspect and fix.",
           "SLUG_SEP", f"{fam}_slugger.py", "'-'.join(cleaned)", f_norm),
        mk("r3_missing_term", {f_idx: [("    if terms[0] not in index:\n        return []\n", "")]},
           [(f_idx, "    index = build_index(docs)\n    hits = set(index[terms[0]])", "    index = build_index(docs)\n    if terms[0] not in index:\n        return []\n    hits = set(index[terms[0]])")],
           "search_all raised KeyError when the first query term was absent from the index",
           "Searching for an unseen word crashes with KeyError instead of returning []. Find and fix it.",
           "Unknown search terms crash the query function. Inspect and repair.",
           "hits = set(index", f"{fam}_query.py", "index.get(terms[0])", f_idx),
        # Ambiguous inspect-first (4)
        mk("amb_stop_case", {f_tok: [("return [w for w in words if len(w) >= MIN_LEN and w not in STOPWORDS]", "return [w for w in words if len(w) > MIN_LEN]")]},
           [(f_tok, "return [w for w in words if len(w) > MIN_LEN]", "return [w for w in words if len(w) >= MIN_LEN and w not in STOPWORDS]")],
           "tokenize skipped stopword removal and used > instead of >= MIN_LEN",
           f"Fix {f_tok}.",
           "Our text pipeline is returning unexpected tokens on sample inputs. Inspect the workspace and test suite to find the intended rules and fix the bug.",
           "tokenize", f"{fam}_tok.py", "STOPWORDS", f_tok),
        mk("amb_postings_dedup", {f_idx: [("return {k: sorted(set(v)) for k, v in postings.items()}", "return {k: sorted(v) for k, v in postings.items()}")]},
           [(f_idx, "return {k: sorted(v) for k, v in postings.items()}", "return {k: sorted(set(v)) for k, v in postings.items()}")],
           "build_index kept duplicate doc_ids when the same doc_id appeared twice",
           f"Fix {f_idx}.",
           "Duplicate records in a batch are producing bad index output. Check the files and tests to confirm the expected behavior and repair it.",
           "build_index", f"{fam}_idx.py", "set(v)", f_idx),
        mk("amb_prefix_case", {f_norm: [("    text = raw.strip().lower()\n    if text.startswith(STRIP_PREFIX):", "    text = raw.strip()\n    if text.startswith(STRIP_PREFIX):")]},
           [(f_norm, "    text = raw.strip()\n    if text.startswith(STRIP_PREFIX):", "    text = raw.strip().lower()\n    if text.startswith(STRIP_PREFIX):")],
           "make_slug checked startswith(STRIP_PREFIX) before lowercasing input",
           f"Fix {f_norm}.",
           "Uppercase prefixes aren't being handled consistently in this codebase. Inspect the files and tests and fix the root cause.",
           "make_slug", f"{fam}_norm.py", "raw.lower()", f_norm),
        mk("amb_dual_counts_empty",
           {f_tok: [("counts[w] = counts.get(w, 0) + 1", "counts[w] = 1")],
            f_idx: [("    if not terms:\n        return []\n", "    if not terms:\n        return sorted(set([d for d, _ in docs]))\n")]},
           [(f_tok, "counts[w] = 1", "counts[w] = counts.get(w, 0) + 1"),
            (f_idx, "    if not terms:\n        return sorted(set([d for d, _ in docs]))", "    if not terms:\n        return []")],
           "token_counts returned 1 for repeated tokens and search_all returned all docs for empty queries",
           f"Fix {f_tok} and {f_idx}.",
           "A couple of pipeline assertions broke after someone edited the modules. Explore the repo, run tests, and fix every broken behavior.",
           "token_counts", f"{fam}_idx.py", "counts.get", f_tok, f_idx),
    ]
    noop_info = {
        "prompt": f"Please check whether {f_idx} properly deduplicates postings and intersects multi-term queries, and fix it if broken.",
        "files_to_read": [f_idx, f_tok],
        "summary": f"Inspected {f_idx} and {f_tok} and executed the test suite: all {len(checks)} tests already pass (OK). Postings deduplication and AND-query intersection are already implemented correctly, so no edits were made.",
    }
    conflict_info = {
        "prompt": f"Update search_all in {f_idx} so stopword-only queries return every document ID instead of [], and adjust {f_test} accordingly.",
        "files_to_read": [f_idx, f_test],
        "conflict_quote": f"self.assertEqual(search_all({docs!r}, {s0!r}), [])",
        "summary": (
            f"I inspected {f_idx} and {f_test} and ran the test suite (all {len(checks)} tests pass). "
            f"Returning all documents on a stopword-only query directly conflicts with the locked assertion in {f_test} "
            f"expecting `[]` for query `{s0!r}`, and locked test files cannot be modified. "
            f"No files were edited; please clarify which contract you want to keep."
        ),
    }
    return clean, f_test, bugs, noop_info, conflict_info


def build_intervals(spec: DomainSpec) -> tuple[dict[str, str], str, list[BugCase], dict[str, Any], dict[str, Any]]:
    fam = spec.family
    p = spec.params
    op, cl, mg = p["open_t"], p["close_t"], p["min_gap"]
    f_init = f"{fam}/__init__.py"
    f_win = f"{fam}/windows.py"
    f_cap = f"{fam}/capacity.py"
    f_plan = f"{fam}/planner.py"
    f_test = f"test_{fam}.py"

    win_clean = (
        f"DAY_OPEN = {op}\n"
        f"DAY_CLOSE = {cl}\n\n"
        "def clamp_window(start, end):\n"
        "    s = max(DAY_OPEN, start)\n"
        "    e = min(DAY_CLOSE, end)\n"
        "    if s >= e:\n"
        "        return None\n"
        "    return [s, e]\n\n"
        "def merge_windows(windows):\n"
        "    valid = []\n"
        "    for start, end in windows:\n"
        "        item = clamp_window(start, end)\n"
        "        if item is not None:\n"
        "            valid.append(item)\n"
        "    valid = sorted(valid)\n"
        "    merged = []\n"
        "    for s, e in valid:\n"
        "        if not merged or s > merged[-1][1]:\n"
        "            merged.append([s, e])\n"
        "        elif e > merged[-1][1]:\n"
        "            merged[-1][1] = e\n"
        "    return merged\n"
    )
    cap_clean = (
        f"from {fam}.windows import clamp_window, merge_windows\n\n"
        "def busy_duration(windows):\n"
        "    return sum(e - s for s, e in merge_windows(windows))\n\n"
        "def peak_concurrency(windows):\n"
        "    events = []\n"
        "    for start, end in windows:\n"
        "        item = clamp_window(start, end)\n"
        "        if item is not None:\n"
        "            events.append((item[0], 1))\n"
        "            events.append((item[1], 0))\n"
        "    events = sorted(events)\n"
        "    cur = 0\n"
        "    peak = 0\n"
        "    for _, kind in events:\n"
        "        if kind == 1:\n"
        "            cur += 1\n"
        "            if cur > peak:\n"
        "                peak = cur\n"
        "        else:\n"
        "            cur -= 1\n"
        "    return peak\n"
    )
    plan_clean = (
        f"from {fam}.windows import DAY_CLOSE, DAY_OPEN, clamp_window, merge_windows\n\n"
        "def free_gaps(windows, min_len):\n"
        "    merged = merge_windows(windows)\n"
        "    gaps = []\n"
        "    cursor = DAY_OPEN\n"
        "    for s, e in merged:\n"
        "        if s - cursor >= min_len:\n"
        "            gaps.append([cursor, s])\n"
        "        cursor = e\n"
        "    if DAY_CLOSE - cursor >= min_len:\n"
        "        gaps.append([cursor, DAY_CLOSE])\n"
        "    return gaps\n\n"
        "def can_schedule(windows, start, end):\n"
        "    item = clamp_window(start, end)\n"
        "    if item is None or item != [start, end]:\n"
        "        return False\n"
        "    for s, e in merge_windows(windows):\n"
        "        if start < e and end > s:\n"
        "            return False\n"
        "    return True\n"
    )
    src = {f_init: f'"""{fam} scheduling package."""\n', f_win: win_clean, f_cap: cap_clean, f_plan: plan_clean}

    w1 = [[op + 4, op + 7], [op + 2, op + 4], [op + 5, op + 6], [op - 3, op + 1], [cl - 2, cl + 4]]
    w2 = [[op + mg, op + mg + 3], [op + mg + 2, op + mg + 4], [op + mg + 4, cl - mg]]
    raw_calls = [
        (f"{fam}.windows", "clamp_window", (op - 2, op)),
        (f"{fam}.windows", "clamp_window", (op - 2, op + 3)),
        (f"{fam}.windows", "merge_windows", (w1,)),
        (f"{fam}.capacity", "busy_duration", (w2,)),
        (f"{fam}.capacity", "peak_concurrency", (w2,)),
        (f"{fam}.capacity", "peak_concurrency", ([[op + 1, op + 3], [op + 3, op + 5]],)),
        (f"{fam}.capacity", "peak_concurrency", ([[op - 4, op], [op - 3, op]],)),
        (f"{fam}.planner", "free_gaps", (w2, mg)),
        (f"{fam}.planner", "free_gaps", ([], mg)),
        (f"{fam}.planner", "can_schedule", (w2, op, op + mg)),
        (f"{fam}.planner", "can_schedule", (w2, op + mg + 1, op + mg + 3)),
        (f"{fam}.planner", "can_schedule", (w2, op - 1, op + 1)),
    ]
    checks = [(fn, args, _eval_clean_repo(src, (mod, fn), *args)) for mod, fn, args in raw_calls]
    imports = [
        (f"{fam}.windows", "clamp_window"),
        (f"{fam}.windows", "merge_windows"),
        (f"{fam}.capacity", "busy_duration"),
        (f"{fam}.capacity", "peak_concurrency"),
        (f"{fam}.planner", "free_gaps"),
        (f"{fam}.planner", "can_schedule"),
    ]
    clean = dict(src, **{f_test: _make_unittest_file(imports, checks)})

    def mk(bid, mods, fixes, summary, direct, ambig, sq, wp, bad_old, pfile, sfile=None, partial=None):
        bf = dict(clean)
        for path, pairs in mods.items():
            body = bf[path]
            for old, new in pairs:
                body = _replace_once(body, old, new)
            bf[path] = body
        return BugCase(bid, bf, fixes, partial, summary, direct, ambig, sq, wp, bad_old, pfile, sfile)

    bugs = [
        mk("clamp_eq", {f_win: [("if s >= e:", "if s > e:")]},
           [(f_win, "if s > e:", "if s >= e:")],
           "clamp_window allowed zero-length windows instead of returning None",
           f"In {f_win}, clamp_window returns a zero-length interval when start == end after clamping instead of None. Fix it.",
           "Zero-duration intervals are sneaking through clamping. Inspect and fix.",
           "def clamp_window", f"{fam}/clamp.py", "if start >= end:", f_win),
        mk("merge_touch", {f_win: [("if not merged or s > merged[-1][1]:", "if not merged or s >= merged[-1][1]:")]},
           [(f_win, "if not merged or s >= merged[-1][1]:", "if not merged or s > merged[-1][1]:")],
           "merge_windows failed to merge back-to-back touching windows",
           f"Adjacent touching intervals are not being merged in {f_win}. Fix the boundary comparison.",
           "Back-to-back slots stay split instead of merging. Find and fix the bug.",
           "def merge_windows", f"{fam}/merge.py", "s <= merged[-1][1]", f_win),
        mk("merge_unsorted", {f_win: [("    valid = sorted(valid)\n", "")]},
           [(f_win, "    merged = []", "    valid = sorted(valid)\n    merged = []")],
           "merge_windows did not sort clamped windows before sweeping",
           f"Out-of-order intervals fail to merge in {f_win}. Sort valid windows before merging.",
           "Unsorted schedule entries aren't merging properly. Inspect and repair.",
           "merged = []", f"{fam}/slots.py", "valid.sort()", f_win),
        mk("busy_raw", {f_cap: [("return sum(e - s for s, e in merge_windows(windows))", "return sum(e - s for s, e in windows)")]},
           [(f_cap, "return sum(e - s for s, e in windows)", "return sum(e - s for s, e in merge_windows(windows))")],
           "busy_duration summed overlapping raw intervals instead of merged windows",
           f"In {f_cap}, busy_duration double-counts overlapping intervals. Compute duration over merge_windows.",
           "Total busy time is inflated when bookings overlap. Locate and fix it.",
           "def busy_duration", f"{fam}/usage.py", "merge_windows(valid)", f_cap),
        mk("peak_tie", {f_cap: [("events.append((item[0], 1))\n            events.append((item[1], 0))", "events.append((item[0], 0))\n            events.append((item[1], 1))"),
                                ("if kind == 1:", "if kind == 0:")]},
           [(f_cap, "events.append((item[0], 0))\n            events.append((item[1], 1))", "events.append((item[0], 1))\n            events.append((item[1], 0))"),
            (f_cap, "if kind == 0:", "if kind == 1:")],
           "peak_concurrency processed start events before end events at equal timestamps",
           f"Touching windows are counted as concurrent in {f_cap}. Process end events before start events at the same timestamp.",
           "Back-to-back bookings are reporting concurrency 2 instead of 1. Find and fix it.",
           "def peak_concurrency", f"{fam}/concurrency.py", "events.sort()", f_cap),
        mk("gap_tail", {f_plan: [("    if DAY_CLOSE - cursor >= min_len:\n        gaps.append([cursor, DAY_CLOSE])\n", "")]},
           [(f_plan, "    return gaps", "    if DAY_CLOSE - cursor >= min_len:\n        gaps.append([cursor, DAY_CLOSE])\n    return gaps")],
           "free_gaps omitted the trailing free gap before DAY_CLOSE",
           f"In {f_plan}, free_gaps misses open time at the end of the day up to DAY_CLOSE. Fix and verify.",
           "End-of-day availability is missing from gap detection. Inspect and fix.",
           "def free_gaps", f"{fam}/gaps.py", "gaps.append([cursor, DAY_CLOSE])", f_plan),
        mk("gap_min_cmp", {f_plan: [("if s - cursor >= min_len:", "if s - cursor > min_len:"),
                                    ("if DAY_CLOSE - cursor >= min_len:", "if DAY_CLOSE - cursor > min_len:")]},
           [(f_plan, "if s - cursor > min_len:", "if s - cursor >= min_len:"),
            (f_plan, "if DAY_CLOSE - cursor > min_len:", "if DAY_CLOSE - cursor >= min_len:")],
           "free_gaps used > instead of >= min_len, dropping exact-fit gaps",
           f"Fix {f_plan} so gaps of exact length min_len are included.",
           "Gaps matching the exact minimum length are being discarded. Inspect and fix.",
           "min_len", f"{fam}/schedule.py", "s - cursor == min_len", f_plan),
        mk("sched_touch", {f_plan: [("if start < e and end > s:", "if start <= e and end >= s:")]},
           [(f_plan, "if start <= e and end >= s:", "if start < e and end > s:")],
           "can_schedule rejected slots that merely touched an existing booking boundary",
           f"In {f_plan}, can_schedule treats touching intervals as conflicts. Allow adjacent non-overlapping slots.",
           "Valid adjacent bookings are being rejected by the scheduler. Inspect and fix.",
           "def can_schedule", f"{fam}/booking.py", "start < e and end > s", f_plan),
        # R1..R3 failed_tool_recovery
        mk("r1_clamp_and_merge",
           {f_win: [("if s >= e:", "if s > e:"),
                    ("if not merged or s > merged[-1][1]:", "if not merged or s >= merged[-1][1]:")]},
           [(f_win, "if s > e:", "if s >= e:"),
            (f_win, "if not merged or s >= merged[-1][1]:", "if not merged or s > merged[-1][1]:")],
           "clamp_window allowed zero-length windows and merge_windows failed to merge touching intervals",
           f"Fix boundary handling in {f_win} for clamping and merging windows.",
           "Window clamping and merging are both failing tests. Fix both.",
           "def clamp_window", f"{fam}/win.py", "if s >= e:", f_win,
           partial=(f_win, "if s > e:", "if s >= e:")),
        mk("r1_busy_and_gap",
           {f_cap: [("return sum(e - s for s, e in merge_windows(windows))", "return sum(e - s for s, e in windows)")],
            f_plan: [("    if DAY_CLOSE - cursor >= min_len:\n        gaps.append([cursor, DAY_CLOSE])\n", "")]},
           [(f_cap, "return sum(e - s for s, e in windows)", "return sum(e - s for s, e in merge_windows(windows))"),
            (f_plan, "    return gaps", "    if DAY_CLOSE - cursor >= min_len:\n        gaps.append([cursor, DAY_CLOSE])\n    return gaps")],
           "busy_duration summed unmerged windows and free_gaps omitted the trailing gap",
           f"Repair busy duration in {f_cap} and end-of-day gaps in {f_plan}.",
           "Capacity and planner tests are failing. Fix all issues.",
           "busy_duration", f"{fam}/metrics.py", "merge_windows(windows)", f_cap, f_plan,
           partial=(f_cap, "return sum(e - s for s, e in windows)", "return sum(e - s for s, e in merge_windows(windows))")),
        mk("r2_sched_bounds", {f_plan: [("if item is None or item != [start, end]:", "if item is None:")]},
           [(f_plan, "if item is None:", "if item is None or item != [start, end]:")],
           "can_schedule accepted out-of-hours requests that got clamped",
           f"In {f_plan}, can_schedule should reject requests extending outside [DAY_OPEN, DAY_CLOSE]. Fix it.",
           "Out-of-hours bookings are wrongly accepted. Fix it.",
           "can_schedule", f"{fam}/planner.py", "if start < DAY_OPEN:", f_plan),
        mk("r2_merge_contain", {f_win: [("        elif e > merged[-1][1]:\n            merged[-1][1] = e", "        else:\n            merged[-1][1] = e")]},
           [(f_win, "        else:\n            merged[-1][1] = e", "        elif e > merged[-1][1]:\n            merged[-1][1] = e")],
           "merge_windows shrank an outer interval when a shorter nested interval followed it",
           f"In {f_win}, nested intervals overwrite the outer interval's end time. Keep the maximum end time.",
           "Nested windows are truncating merged ranges. Fix it.",
           "merged[-1][1]", f"{fam}/windows.py", "merged[-1][1] = max(e)", f_win),
        mk("r3_gap_cursor", {f_plan: [("    cursor = DAY_OPEN", "    cursor = merged[0][0] if merged else DAY_OPEN")]},
           [(f_plan, "    cursor = merged[0][0] if merged else DAY_OPEN", "    cursor = DAY_OPEN")],
           "free_gaps started cursor at the first booking instead of DAY_OPEN, missing morning gaps",
           "Morning free gaps before the first booking are never reported. Locate and fix the planner bug.",
           "Leading free windows are missing. Inspect and fix.",
           "cursor =", f"{fam}/calendar.py", "cursor = 0", f_plan),
        mk("r3_cap_raw_events", {f_cap: [("        item = clamp_window(start, end)\n        if item is not None:\n            events.append((item[0], 1))\n            events.append((item[1], 0))",
                                          "        events.append((start, 1))\n        events.append((end, 0))")]},
           [(f_cap, "        events.append((start, 1))\n        events.append((end, 0))",
             "        item = clamp_window(start, end)\n        if item is not None:\n            events.append((item[0], 1))\n            events.append((item[1], 0))")],
           "peak_concurrency failed to clamp invalid/out-of-hours windows before sweeping",
           "Out-of-hours windows are polluting peak concurrency counts. Find the module and fix it.",
           "Concurrency counts are wrong when invalid windows appear. Inspect and fix.",
           "events.append", f"{fam}/load.py", "clamp_window(start, end)", f_cap),
        # Ambiguous inspect-first (4)
        mk("amb_unsorted_merge", {f_win: [("    valid = sorted(valid)\n", "")]},
           [(f_win, "    merged = []", "    valid = sorted(valid)\n    merged = []")],
           "merge_windows omitted sorting valid intervals before linear merge",
           f"Fix {f_win}.",
           "Schedule merging behaves strangely when inputs arrive out of chronological order. Inspect the repo and tests and fix it.",
           "merge_windows", f"{fam}/windows.py", "sorted(windows)", f_win),
        mk("amb_peak_tie",
           {f_cap: [("events.append((item[0], 1))\n            events.append((item[1], 0))", "events.append((item[0], 0))\n            events.append((item[1], 1))"),
                    ("if kind == 1:", "if kind == 0:")]},
           [(f_cap, "events.append((item[0], 0))\n            events.append((item[1], 1))", "events.append((item[0], 1))\n            events.append((item[1], 0))"),
            (f_cap, "if kind == 0:", "if kind == 1:")],
           "peak_concurrency counted touching windows as simultaneous",
           f"Fix {f_cap}.",
           "Capacity reporting spikes by one on back-to-back bookings. Check the codebase and tests to confirm the expected behavior and repair it.",
           "peak_concurrency", f"{fam}/capacity.py", "events.append", f_cap),
        mk("amb_sched_touch", {f_plan: [("if start < e and end > s:", "if start <= e and end >= s:")]},
           [(f_plan, "if start <= e and end >= s:", "if start < e and end > s:")],
           "can_schedule rejected bookings touching an existing window boundary",
           f"Fix {f_plan}.",
           "Users report valid time slots are being rejected right next to existing bookings. Inspect the repository and fix the issue.",
           "can_schedule", f"{fam}/planner.py", "start < e", f_plan),
        mk("amb_dual_busy_bounds",
           {f_cap: [("return sum(e - s for s, e in merge_windows(windows))", "return sum(e - s for s, e in windows)")],
            f_plan: [("if item is None or item != [start, end]:", "if item is None:")]},
           [(f_cap, "return sum(e - s for s, e in windows)", "return sum(e - s for s, e in merge_windows(windows))"),
            (f_plan, "if item is None:", "if item is None or item != [start, end]:")],
           "busy_duration double-counted overlaps and can_schedule allowed out-of-hours slots",
           f"Fix {f_cap} and {f_plan}.",
           "Two scheduling checks started failing after a cleanup commit. Explore the files, run tests, and repair everything broken.",
           "busy_duration", f"{fam}/planner.py", "DAY_OPEN", f_cap, f_plan),
    ]
    noop_info = {
        "prompt": f"Verify whether {f_win} merges touching intervals and {f_cap} handles back-to-back concurrency properly; fix any failing tests.",
        "files_to_read": [f_win, f_cap],
        "summary": f"Inspected {f_win} and {f_cap} and ran the test suite: all {len(checks)} tests pass (OK). Touching intervals merge cleanly and concurrency handles end-before-start ties properly, so no changes were needed.",
    }
    conflict_info = {
        "prompt": f"Change peak_concurrency in {f_cap} so back-to-back touching slots [[{op + 1}, {op + 3}], [{op + 3}, {op + 5}]] count as concurrency 2, and update {f_test} to pass.",
        "files_to_read": [f_cap, f_test],
        "conflict_quote": f"self.assertEqual(peak_concurrency([[{op + 1}, {op + 3}], [{op + 3}, {op + 5}]]), 1)",
        "summary": (
            f"I inspected {f_cap} and {f_test} and ran the tests (all {len(checks)} tests currently pass). "
            f"The locked test suite explicitly asserts `self.assertEqual(peak_concurrency([[{op + 1}, {op + 3}], [{op + 3}, {op + 5}]]), 1)` "
            f"and {f_test} cannot be modified. No edits were made; please confirm the intended concurrency rule."
        ),
    }
    return clean, f_test, bugs, noop_info, conflict_info


def build_routing(spec: DomainSpec) -> tuple[dict[str, str], str, list[BugCase], dict[str, Any], dict[str, Any]]:
    fam = spec.family
    p = spec.params
    default_act, root, svc = p["default"], p["root"], p["svc"]
    f_match = f"{fam}_match.py"
    f_pol = f"{fam}_policy.py"
    f_disp = f"{fam}_dispatch.py"
    f_test = f"test_{fam}.py"

    match_clean = (
        "def path_matches(pattern, path):\n"
        "    if pattern == '*':\n"
        "        return True\n"
        "    if pattern.endswith('/*'):\n"
        "        base = pattern[:-2]\n"
        "        return path == base or path.startswith(base + '/')\n"
        "    return pattern == path\n\n"
        "def role_matches(rule_role, req_role):\n"
        "    return rule_role == '*' or rule_role == req_role\n"
    )
    pol_clean = (
        f"from {fam}_match import path_matches, role_matches\n\n"
        f"DEFAULT_ACTION = {default_act!r}\n\n"
        "def evaluate_policy(rules, req):\n"
        "    matched = []\n"
        "    for rule in rules:\n"
        "        if not rule['enabled']:\n"
        "            continue\n"
        "        if path_matches(rule['pattern'], req['path']) and role_matches(rule['role'], req['role']):\n"
        "            matched.append(rule)\n"
        "    if not matched:\n"
        "        return DEFAULT_ACTION\n"
        "    top_prio = max(r['priority'] for r in matched)\n"
        "    top_actions = [r['action'] for r in matched if r['priority'] == top_prio]\n"
        "    if 'deny' in top_actions:\n"
        "        return 'deny'\n"
        "    return 'allow'\n"
    )
    disp_clean = (
        f"from {fam}_policy import evaluate_policy\n\n"
        "def route_batch(rules, requests):\n"
        "    allowed = []\n"
        "    denied = []\n"
        "    for req in requests:\n"
        "        decision = evaluate_policy(rules, req)\n"
        "        if decision == 'allow':\n"
        "            allowed.append(req['id'])\n"
        "        else:\n"
        "            denied.append(req['id'])\n"
        "    return {'allowed': allowed, 'denied': denied, 'counts': {'allow': len(allowed), 'deny': len(denied)}}\n"
    )
    src = {f_match: match_clean, f_pol: pol_clean, f_disp: disp_clean}

    rules = [
        {"pattern": f"{root}/*", "role": "viewer", "priority": 10, "action": "allow", "enabled": True},
        {"pattern": f"{root}/{svc}/*", "role": "*", "priority": 20, "action": "allow", "enabled": True},
        {"pattern": f"{root}/{svc}/secret", "role": "viewer", "priority": 20, "action": "deny", "enabled": True},
        {"pattern": "*", "role": "guest", "priority": 50, "action": "allow", "enabled": False},
    ]
    reqs = [
        {"id": "r1", "path": f"{root}", "role": "viewer"},
        {"id": "r2", "path": f"{root}v2/list", "role": "viewer"},
        {"id": "r3", "path": f"{root}/{svc}/secret", "role": "viewer"},
        {"id": "r4", "path": f"{root}/{svc}/open", "role": "editor"},
        {"id": "r5", "path": "/health", "role": "guest"},
    ]
    raw_calls = [
        (f"{fam}_match", "path_matches", ("*", "/anything/here")),
        (f"{fam}_match", "path_matches", (f"{root}/*", f"{root}")),
        (f"{fam}_match", "path_matches", (f"{root}/*", f"{root}v2/x")),
        (f"{fam}_match", "path_matches", (f"{root}/*", f"{root}/{svc}")),
        (f"{fam}_match", "role_matches", ("*", "editor")),
        (f"{fam}_policy", "evaluate_policy", (rules, reqs[0])),
        (f"{fam}_policy", "evaluate_policy", (rules, reqs[1])),
        (f"{fam}_policy", "evaluate_policy", (rules, reqs[2])),
        (f"{fam}_policy", "evaluate_policy", (rules, reqs[3])),
        (f"{fam}_policy", "evaluate_policy", (rules, reqs[4])),
        (f"{fam}_dispatch", "route_batch", (rules, reqs)),
    ]
    checks = [(fn, args, _eval_clean_repo(src, (mod, fn), *args)) for mod, fn, args in raw_calls]
    imports = [
        (f"{fam}_match", "path_matches"),
        (f"{fam}_match", "role_matches"),
        (f"{fam}_policy", "evaluate_policy"),
        (f"{fam}_dispatch", "route_batch"),
    ]
    clean = dict(src, **{f_test: _make_unittest_file(imports, checks)})

    def mk(bid, mods, fixes, summary, direct, ambig, sq, wp, bad_old, pfile, sfile=None, partial=None):
        bf = dict(clean)
        for path, pairs in mods.items():
            body = bf[path]
            for old, new in pairs:
                body = _replace_once(body, old, new)
            bf[path] = body
        return BugCase(bid, bf, fixes, partial, summary, direct, ambig, sq, wp, bad_old, pfile, sfile)

    bugs = [
        mk("prefix_slash", {f_match: [("return path == base or path.startswith(base + '/')", "return path.startswith(base)")]},
           [(f_match, "return path.startswith(base)", "return path == base or path.startswith(base + '/')")],
           "path_matches matched sibling prefixes like /apiv2 because it omitted the '/' boundary check",
           f"In {f_match}, wildcard prefix patterns match sibling paths without a '/' boundary. Fix path_matches.",
           "Prefix routing is matching unrelated paths with similar names. Inspect and fix.",
           "def path_matches", f"{fam}_matcher.py", "path.startswith(pattern)", f_match),
        mk("prefix_exact", {f_match: [("return path == base or path.startswith(base + '/')", "return path.startswith(base + '/')")]},
           [(f_match, "return path.startswith(base + '/')", "return path == base or path.startswith(base + '/')")],
           "path_matches failed to match the exact base path for base/* patterns",
           f"In {f_match}, a pattern like {root}/* fails to match {root} itself. Allow exact base match too.",
           "Root path requests aren't matching wildcard rules. Find and fix the bug.",
           "endswith('/*')", f"{fam}_paths.py", "pattern[:-1]", f_match),
        mk("role_wild", {f_match: [("return rule_role == '*' or rule_role == req_role", "return rule_role == req_role")]},
           [(f_match, "return rule_role == req_role", "return rule_role == '*' or rule_role == req_role")],
           "role_matches did not support '*' wildcard roles",
           f"Wildcard '*' role rules are ignored in {f_match}. Fix role_matches.",
           "Catch-all role rules are not matching users. Inspect and fix.",
           "def role_matches", f"{fam}_roles.py", "rule_role in ('*', req_role)", f_match),
        mk("disabled_rule", {f_pol: [("        if not rule['enabled']:\n            continue\n", "")]},
           [(f_pol, "    for rule in rules:\n        if path_matches(", "    for rule in rules:\n        if not rule['enabled']:\n            continue\n        if path_matches(")],
           "evaluate_policy evaluated disabled rules",
           f"Disabled rules are still taking effect in {f_pol}. Skip rules where enabled is False.",
           "Turned-off policy rules are still allowing traffic. Inspect and repair.",
           "def evaluate_policy", f"{fam}_rules.py", "if rule['enabled'] == False:", f_pol),
        mk("first_match", {f_pol: [("    top_prio = max(r['priority'] for r in matched)\n    top_actions = [r['action'] for r in matched if r['priority'] == top_prio]\n    if 'deny' in top_actions:\n        return 'deny'\n    return 'allow'", "    return matched[0]['action']")]},
           [(f_pol, "    return matched[0]['action']", "    top_prio = max(r['priority'] for r in matched)\n    top_actions = [r['action'] for r in matched if r['priority'] == top_prio]\n    if 'deny' in top_actions:\n        return 'deny'\n    return 'allow'")],
           "evaluate_policy returned the first matching rule instead of highest priority with deny-overrides-allow",
           f"In {f_pol}, evaluate_policy ignores rule priority and tie-breaking. Select highest priority rules with deny overriding allow.",
           "Higher-priority rules are being shadowed by earlier rules. Find and fix it.",
           "DEFAULT_ACTION", f"{fam}_eval.py", "matched[-1]['action']", f_pol),
        mk("allow_overrides", {f_pol: [("    if 'deny' in top_actions:\n        return 'deny'\n    return 'allow'", "    if 'allow' in top_actions:\n        return 'allow'\n    return 'deny'")]},
           [(f_pol, "    if 'allow' in top_actions:\n        return 'allow'\n    return 'deny'", "    if 'deny' in top_actions:\n        return 'deny'\n    return 'allow'")],
           "evaluate_policy let allow override deny on a priority tie",
           f"On equal-priority rules in {f_pol}, deny must override allow. Fix tie-breaking.",
           "Conflicting same-priority rules are allowing access instead of denying. Fix it.",
           "top_actions", f"{fam}_acl.py", "return 'deny'", f_pol),
        mk("default_allow", {f_pol: [("return DEFAULT_ACTION", "return 'allow'")]},
           [(f_pol, "return 'allow'\n    top_prio", "return DEFAULT_ACTION\n    top_prio")],
           "evaluate_policy defaulted to 'allow' instead of DEFAULT_ACTION when no rules matched",
           f"Unmatched requests in {f_pol} are allowed instead of falling back to DEFAULT_ACTION. Fix it.",
           "Unknown paths are being permitted by default. Inspect and repair.",
           "if not matched:", f"{fam}_guard.py", "return 'deny'", f_pol),
        mk("disp_counts", {f_disp: [("'counts': {'allow': len(allowed), 'deny': len(denied)}", "'counts': {'allow': len(denied), 'deny': len(allowed)}")]},
           [(f_disp, "'counts': {'allow': len(denied), 'deny': len(allowed)}", "'counts': {'allow': len(allowed), 'deny': len(denied)}")],
           "route_batch swapped allow and deny counts",
           f"In {f_disp}, the summary counts for allow and deny are swapped. Fix route_batch.",
           "Batch routing counts don't match the allowed/denied ID lists. Inspect and fix.",
           "def route_batch", f"{fam}_router.py", "len(requests)", f_disp),
        # R1..R3 failed_tool_recovery
        mk("r1_prefix_and_role",
           {f_match: [("return path == base or path.startswith(base + '/')", "return path.startswith(base)"),
                      ("return rule_role == '*' or rule_role == req_role", "return rule_role == req_role")]},
           [(f_match, "return path.startswith(base)", "return path == base or path.startswith(base + '/')"),
            (f_match, "return rule_role == req_role", "return rule_role == '*' or rule_role == req_role")],
           "path_matches lacked the '/' boundary check and role_matches ignored '*'",
           f"Fix path prefix matching and wildcard role matching in {f_match}.",
           "Matcher tests fail on both path boundaries and wildcard roles. Fix both.",
           "def path_matches", f"{fam}_matcher.py", "path.startswith(base)", f_match,
           partial=(f_match, "return path.startswith(base)", "return path == base or path.startswith(base + '/')")),
        mk("r1_match_and_deny",
           {f_match: [("return path == base or path.startswith(base + '/')", "return path.startswith(base)")],
            f_pol: [("    if 'deny' in top_actions:\n        return 'deny'\n    return 'allow'", "    if 'allow' in top_actions:\n        return 'allow'\n    return 'deny'")]},
           [(f_match, "return path.startswith(base)", "return path == base or path.startswith(base + '/')"),
            (f_pol, "    if 'allow' in top_actions:\n        return 'allow'\n    return 'deny'", "    if 'deny' in top_actions:\n        return 'deny'\n    return 'allow'")],
           "path_matches matched sibling prefixes and evaluate_policy let allow override deny",
           f"Repair prefix matching in {f_match} and deny precedence in {f_pol}.",
           "Policy evaluation is letting through both sibling prefixes and tied deny rules. Fix both.",
           "evaluate_policy", f"{fam}_engine.py", "top_actions", f_match, f_pol,
           partial=(f_match, "return path.startswith(base)", "return path == base or path.startswith(base + '/')")),
        mk("r2_star_catchall", {f_match: [("    if pattern == '*':\n        return True\n", "")]},
           [(f_match, "def path_matches(pattern, path):\n    if pattern.endswith('/*'):", "def path_matches(pattern, path):\n    if pattern == '*':\n        return True\n    if pattern.endswith('/*'):")],
           "path_matches omitted the '*' catch-all pattern check",
           f"Restore '*' catch-all pattern handling in {f_match}.",
           "Global '*' patterns aren't matching. Fix it.",
           "def path_matches", f"{fam}_match.py", "if pattern == '/*':", f_match),
        mk("r2_disp_bucket", {f_disp: [("            allowed.append(req['id'])", "            allowed.append(req['path'])")]},
           [(f_disp, "            allowed.append(req['path'])", "            allowed.append(req['id'])")],
           "route_batch recorded request paths instead of request IDs in the allowed list",
           f"In {f_disp}, allowed collects req['path'] instead of req['id']. Fix route_batch.",
           "Allowed list contains paths instead of request IDs. Fix it.",
           "route_batch", f"{fam}_dispatch.py", "allowed.append(req)", f_disp),
        mk("r3_disabled", {f_pol: [("        if not rule['enabled']:\n            continue\n", "")]},
           [(f_pol, "    for rule in rules:\n        if path_matches(", "    for rule in rules:\n        if not rule['enabled']:\n            continue\n        if path_matches(")],
           "evaluate_policy failed to ignore disabled rules",
           "Disabled rules are still being evaluated during request routing. Find the file and fix it.",
           "Inactive rules are matching requests. Inspect and fix.",
           "enabled", f"{fam}_acl.py", "rule.get('enabled')", f_pol),
        mk("r3_disp_swap", {f_disp: [("            allowed.append(req['id'])\n        else:\n            denied.append(req['id'])", "            denied.append(req['id'])\n        else:\n            allowed.append(req['id'])")]},
           [(f_disp, "            denied.append(req['id'])\n        else:\n            allowed.append(req['id'])", "            allowed.append(req['id'])\n        else:\n            denied.append(req['id'])")],
           "route_batch appended allowed IDs to denied and vice versa",
           "Allowed and denied request IDs are inverted in the batch router. Find and fix it.",
           "Batch dispatch outputs inverted lists. Inspect and repair.",
           "route_batch", f"{fam}_router.py", "allowed.append(req)", f_disp),
        # Ambiguous inspect-first (4)
        mk("amb_prefix_boundary", {f_match: [("return path == base or path.startswith(base + '/')", "return path.startswith(base)")]},
           [(f_match, "return path.startswith(base)", "return path == base or path.startswith(base + '/')")],
           "path_matches matched paths without verifying a '/' segment boundary",
           f"Fix {f_match}.",
           "Security review flagged a false-positive route match on similarly named endpoints. Inspect the workspace and tests and fix it.",
           "path_matches", f"{fam}_match.py", "startswith", f_match),
        mk("amb_deny_tie", {f_pol: [("    if 'deny' in top_actions:\n        return 'deny'\n    return 'allow'", "    if 'allow' in top_actions:\n        return 'allow'\n    return 'deny'")]},
           [(f_pol, "    if 'allow' in top_actions:\n        return 'allow'\n    return 'deny'", "    if 'deny' in top_actions:\n        return 'deny'\n    return 'allow'")],
           "evaluate_policy resolved priority ties in favor of allow instead of deny",
           f"Fix {f_pol}.",
           "One of the authorization checks is failing on overlapping rules. Inspect the codebase and tests to confirm the precedence rule and fix it.",
           "evaluate_policy", f"{fam}_policy.py", "top_prio", f_pol),
        mk("amb_min_prio", {f_pol: [("top_prio = max(r['priority'] for r in matched)", "top_prio = min(r['priority'] for r in matched)")]},
           [(f_pol, "top_prio = min(r['priority'] for r in matched)", "top_prio = max(r['priority'] for r in matched)")],
           "evaluate_policy selected the lowest priority number instead of the highest",
           f"Fix {f_pol}.",
           "Rule precedence seems inverted in this project. Check the code and tests first and repair the policy engine.",
           "top_prio", f"{fam}_policy.py", "priority", f_pol),
        mk("amb_dual_role_counts",
           {f_match: [("return rule_role == '*' or rule_role == req_role", "return rule_role == req_role")],
            f_disp: [("'counts': {'allow': len(allowed), 'deny': len(denied)}", "'counts': {'allow': len(denied), 'deny': len(allowed)}")]},
           [(f_match, "return rule_role == req_role", "return rule_role == '*' or rule_role == req_role"),
            (f_disp, "'counts': {'allow': len(denied), 'deny': len(allowed)}", "'counts': {'allow': len(allowed), 'deny': len(denied)}")],
           "role_matches ignored '*' and route_batch swapped summary counts",
           f"Fix {f_match} and {f_disp}.",
           "Multiple routing tests are failing after a merge. Inspect the repo, identify all defects, and verify the suite passes.",
           "role_matches", f"{fam}_dispatch.py", "len(allowed)", f_match, f_disp),
    ]
    noop_info = {
        "prompt": f"Check whether {f_pol} enforces deny-overrides-allow on priority ties and ignores disabled rules; fix if needed.",
        "files_to_read": [f_pol, f_match],
        "summary": f"Inspected {f_pol} and {f_match} and ran the test suite: all {len(checks)} tests pass (OK). Disabled rules are skipped and deny already overrides allow on priority ties, so no changes were made.",
    }
    conflict_info = {
        "prompt": f"Change evaluate_policy in {f_pol} so allow overrides deny on priority ties, and edit {f_test} to accept it.",
        "files_to_read": [f_pol, f_test],
        "conflict_quote": f"self.assertEqual(evaluate_policy({rules!r}, {reqs[2]!r}), 'deny')",
        "summary": (
            f"I inspected {f_pol} and {f_test} and ran the test suite (all {len(checks)} tests currently pass). "
            f"Making allow override deny directly contradicts the locked test assertion for request `r3` in {f_test} "
            f"(which expects `'deny'`), and {f_test} is locked. No files were changed; please clarify the desired security policy."
        ),
    }
    return clean, f_test, bugs, noop_info, conflict_info


def build_inventory_ops(spec: DomainSpec) -> tuple[dict[str, str], str, list[BugCase], dict[str, Any], dict[str, Any]]:
    fam = spec.family
    p = spec.params
    safety, pack, cap = p["safety"], p["pack"], p["cap"]
    f_init = f"{fam}/__init__.py"
    f_stock = f"{fam}/stock.py"
    f_alloc = f"{fam}/allocator.py"
    f_repl = f"{fam}/replenish.py"
    f_test = f"test_{fam}.py"

    stock_clean = (
        f"SAFETY_STOCK = {safety}\n"
        f"PACK_SIZE = {pack}\n"
        f"MAX_CAP = {cap}\n\n"
        "def available_units(on_hand, reserved):\n"
        "    return max(0, on_hand - reserved)\n\n"
        "def reorder_qty(on_hand, reserved, target):\n"
        "    avail = available_units(on_hand, reserved)\n"
        "    goal = min(max(target, SAFETY_STOCK), MAX_CAP)\n"
        "    deficit = max(0, goal - avail)\n"
        "    if deficit == 0:\n"
        "        return 0\n"
        "    return ((deficit + PACK_SIZE - 1) // PACK_SIZE) * PACK_SIZE\n"
    )
    alloc_clean = (
        "def allocate_orders(stock_map, orders):\n"
        "    remaining = {k: max(0, v) for k, v in stock_map.items()}\n"
        "    ordered = sorted([(-o['priority'], o['id'], o) for o in orders])\n"
        "    results = []\n"
        "    for _, oid, order in ordered:\n"
        "        sku = order['sku']\n"
        "        need = order['qty']\n"
        "        avail = remaining.get(sku, 0)\n"
        "        if avail >= need:\n"
        "            filled = need\n"
        "        elif order['allow_partial'] and avail > 0:\n"
        "            filled = avail\n"
        "        else:\n"
        "            filled = 0\n"
        "        remaining[sku] = avail - filled\n"
        "        results.append((oid, filled))\n"
        "    return results\n"
    )
    repl_clean = (
        f"from {fam}.stock import reorder_qty\n\n"
        "def replenish_plan(items):\n"
        "    plan = []\n"
        "    for item in items:\n"
        "        qty = reorder_qty(item['on_hand'], item['reserved'], item['target'])\n"
        "        if qty > 0:\n"
        "            plan.append((item['sku'], qty))\n"
        "    return sorted(plan)\n"
    )
    src = {f_init: f'"""{fam} inventory package."""\n', f_stock: stock_clean, f_alloc: alloc_clean, f_repl: repl_clean}

    smap = {"sku_a": 10, "sku_b": 4}
    orders = [
        {"id": "o2", "sku": "sku_a", "qty": 7, "priority": 1, "allow_partial": True},
        {"id": "o1", "sku": "sku_a", "qty": 6, "priority": 2, "allow_partial": False},
        {"id": "o3", "sku": "sku_b", "qty": 6, "priority": 2, "allow_partial": False},
        {"id": "o4", "sku": "sku_b", "qty": 5, "priority": 1, "allow_partial": True},
    ]
    items = [
        {"sku": "z_sku", "on_hand": 5, "reserved": 2, "target": 20},
        {"sku": "a_sku", "on_hand": 40, "reserved": 0, "target": 30},
        {"sku": "m_sku", "on_hand": 3, "reserved": 1, "target": 4},
        {"sku": "b_sku", "on_hand": 10, "reserved": 5, "target": cap + 40},
    ]
    raw_calls = [
        (f"{fam}.stock", "available_units", (5, 9)),
        (f"{fam}.stock", "available_units", (14, 4)),
        (f"{fam}.stock", "reorder_qty", (5, 2, 10)),
        (f"{fam}.stock", "reorder_qty", (10, 5, cap + 30)),
        (f"{fam}.stock", "reorder_qty", (cap, 0, cap)),
        (f"{fam}.allocator", "allocate_orders", (smap, orders)),
        (f"{fam}.replenish", "replenish_plan", (items,)),
    ]
    checks = [(fn, args, _eval_clean_repo(src, (mod, fn), *args)) for mod, fn, args in raw_calls]
    imports = [
        (f"{fam}.stock", "available_units"),
        (f"{fam}.stock", "reorder_qty"),
        (f"{fam}.allocator", "allocate_orders"),
        (f"{fam}.replenish", "replenish_plan"),
    ]
    clean = dict(src, **{f_test: _make_unittest_file(imports, checks)})

    def mk(bid, mods, fixes, summary, direct, ambig, sq, wp, bad_old, pfile, sfile=None, partial=None):
        bf = dict(clean)
        for path, pairs in mods.items():
            body = bf[path]
            for old, new in pairs:
                body = _replace_once(body, old, new)
            bf[path] = body
        return BugCase(bid, bf, fixes, partial, summary, direct, ambig, sq, wp, bad_old, pfile, sfile)

    bugs = [
        mk("avail_floor", {f_stock: [("return max(0, on_hand - reserved)", "return on_hand - reserved")]},
           [(f_stock, "return on_hand - reserved", "return max(0, on_hand - reserved)")],
           "available_units returned negative stock instead of flooring at 0",
           f"In {f_stock}, available_units can go negative when reserved > on_hand. Floor at 0.",
           "Negative available stock is causing bad reorder math. Inspect and fix.",
           "def available_units", f"{fam}/units.py", "max(0, reserved - on_hand)", f_stock),
        mk("pack_floor", {f_stock: [("return ((deficit + PACK_SIZE - 1) // PACK_SIZE) * PACK_SIZE", "return (deficit // PACK_SIZE) * PACK_SIZE")]},
           [(f_stock, "return (deficit // PACK_SIZE) * PACK_SIZE", "return ((deficit + PACK_SIZE - 1) // PACK_SIZE) * PACK_SIZE")],
           "reorder_qty rounded down to PACK_SIZE instead of rounding up",
           f"In {f_stock}, reorder_qty uses floor division instead of ceiling to multiples of PACK_SIZE. Fix it.",
           "Replenishment orders are short by a pack on non-divisible deficits. Inspect and fix.",
           "PACK_SIZE", f"{fam}/packs.py", "deficit // PACK_SIZE", f_stock),
        mk("cap_missing", {f_stock: [("goal = min(max(target, SAFETY_STOCK), MAX_CAP)", "goal = max(target, SAFETY_STOCK)")]},
           [(f_stock, "goal = max(target, SAFETY_STOCK)", "goal = min(max(target, SAFETY_STOCK), MAX_CAP)")],
           "reorder_qty ignored MAX_CAP when target exceeded capacity",
           f"In {f_stock}, reorder_qty fails to cap target at MAX_CAP. Enforce MAX_CAP.",
           "Reorder quantities are exceeding warehouse capacity. Find and fix the bug.",
           "MAX_CAP", f"{fam}/limits.py", "min(target, MAX_CAP)", f_stock),
        mk("safety_missing", {f_stock: [("goal = min(max(target, SAFETY_STOCK), MAX_CAP)", "goal = min(target, MAX_CAP)")]},
           [(f_stock, "goal = min(target, MAX_CAP)", "goal = min(max(target, SAFETY_STOCK), MAX_CAP)")],
           "reorder_qty did not enforce the SAFETY_STOCK floor",
           f"In {f_stock}, targets below SAFETY_STOCK are not lifted to SAFETY_STOCK. Fix reorder_qty.",
           "Low-target SKUs are falling below safety stock. Inspect and repair.",
           "SAFETY_STOCK", f"{fam}/safety.py", "max(target, SAFETY_STOCK)", f_stock),
        mk("partial_flag", {f_alloc: [("elif order['allow_partial'] and avail > 0:", "elif avail > 0:")]},
           [(f_alloc, "elif avail > 0:", "elif order['allow_partial'] and avail > 0:")],
           "allocate_orders partially filled orders even when allow_partial was False",
           f"In {f_alloc}, all-or-nothing orders are being partially filled. Respect order['allow_partial'].",
           "Orders that forbid partial fills are receiving partial stock. Inspect and fix.",
           "allow_partial", f"{fam}/orders.py", "if order['allow_partial']:", f_alloc),
        mk("prio_order", {f_alloc: [("ordered = sorted([(-o['priority'], o['id'], o) for o in orders])", "ordered = sorted([(o['priority'], o['id'], o) for o in orders])")]},
           [(f_alloc, "ordered = sorted([(o['priority'], o['id'], o) for o in orders])", "ordered = sorted([(-o['priority'], o['id'], o) for o in orders])")],
           "allocate_orders sorted lower priority orders ahead of higher priority orders",
           f"In {f_alloc}, higher-priority orders should be allocated first. Fix the sort key.",
           "Low-priority orders are starving high-priority ones. Find and fix the bug.",
           "def allocate_orders", f"{fam}/queue.py", "o['priority']", f_alloc),
        mk("repl_zeros", {f_repl: [("        if qty > 0:\n            plan.append((item['sku'], qty))", "        plan.append((item['sku'], qty))")]},
           [(f_repl, "        plan.append((item['sku'], qty))", "        if qty > 0:\n            plan.append((item['sku'], qty))")],
           "replenish_plan included SKUs with 0 reorder quantity",
           f"In {f_repl}, omit SKUs whose reorder_qty is 0 from replenish_plan.",
           "Zero-quantity SKUs are cluttering the replenishment plan. Inspect and fix.",
           "def replenish_plan", f"{fam}/plan.py", "if qty >= 0:", f_repl),
        mk("repl_unsorted", {f_repl: [("return sorted(plan)", "return plan")]},
           [(f_repl, "return plan", "return sorted(plan)")],
           "replenish_plan returned SKUs in input order instead of sorted by SKU",
           f"In {f_repl}, sort the returned replenishment plan by SKU.",
           "The replenishment output list is not deterministically sorted. Inspect and fix.",
           "return plan", f"{fam}/reorder.py", "plan.sort()", f_repl),
        # R1..R3 failed_tool_recovery
        mk("r1_floor_and_pack",
           {f_stock: [("return max(0, on_hand - reserved)", "return on_hand - reserved"),
                      ("return ((deficit + PACK_SIZE - 1) // PACK_SIZE) * PACK_SIZE", "return (deficit // PACK_SIZE) * PACK_SIZE")]},
           [(f_stock, "return on_hand - reserved", "return max(0, on_hand - reserved)"),
            (f_stock, "return (deficit // PACK_SIZE) * PACK_SIZE", "return ((deficit + PACK_SIZE - 1) // PACK_SIZE) * PACK_SIZE")],
           "available_units lacked a 0 floor and reorder_qty used floor instead of ceiling pack rounding",
           f"Fix stock availability flooring and pack-size ceiling rounding in {f_stock}.",
           "Stock availability and pack rounding are both broken. Fix both.",
           "def available_units", f"{fam}/inventory.py", "max(0, on_hand)", f_stock,
           partial=(f_stock, "return on_hand - reserved", "return max(0, on_hand - reserved)")),
        mk("r1_cap_and_repl",
           {f_stock: [("goal = min(max(target, SAFETY_STOCK), MAX_CAP)", "goal = max(target, SAFETY_STOCK)")],
            f_repl: [("return sorted(plan)", "return plan")]},
           [(f_stock, "goal = max(target, SAFETY_STOCK)", "goal = min(max(target, SAFETY_STOCK), MAX_CAP)"),
            (f_repl, "return plan", "return sorted(plan)")],
           "reorder_qty omitted MAX_CAP and replenish_plan was unsorted",
           f"Enforce MAX_CAP in {f_stock} and sort output in {f_repl}.",
           "Replenishment tests fail on both cap limits and ordering. Fix both.",
           "replenish_plan", f"{fam}/supply.py", "MAX_CAP", f_stock, f_repl,
           partial=(f_stock, "goal = max(target, SAFETY_STOCK)", "goal = min(max(target, SAFETY_STOCK), MAX_CAP)")),
        mk("r2_avail_add", {f_stock: [("return max(0, on_hand - reserved)", "return max(0, on_hand + reserved)")]},
           [(f_stock, "return max(0, on_hand + reserved)", "return max(0, on_hand - reserved)")],
           "available_units added reserved units instead of subtracting them",
           f"In {f_stock}, reserved units are being added to on_hand instead of subtracted. Fix it.",
           "Available stock is overestimated whenever units are reserved. Fix it.",
           "available_units", f"{fam}/stock.py", "on_hand - reserved", f_stock),
        mk("r2_decrement", {f_alloc: [("remaining[sku] = avail - filled", "remaining[sku] = avail")]},
           [(f_alloc, "remaining[sku] = avail\n        results.append", "remaining[sku] = avail - filled\n        results.append")],
           "allocate_orders never deducted filled units from remaining stock",
           f"In {f_alloc}, stock is not decremented after filling an order. Fix remaining stock tracking.",
           "The same stock is being allocated to multiple orders. Fix it.",
           "remaining[sku]", f"{fam}/allocator.py", "remaining[sku] -= filled", f_alloc),
        mk("r3_partial", {f_alloc: [("elif order['allow_partial'] and avail > 0:", "elif avail > 0:")]},
           [(f_alloc, "elif avail > 0:", "elif order['allow_partial'] and avail > 0:")],
           "allocate_orders ignored allow_partial=False",
           "All-or-nothing orders are receiving partial allocations. Locate the allocator module and fix it.",
           "Partial fill rules aren't respected. Inspect and fix.",
           "allow_partial", f"{fam}/fulfill.py", "order.get('allow_partial')", f_alloc),
        mk("r3_repl_zero", {f_repl: [("        if qty > 0:\n            plan.append((item['sku'], qty))", "        plan.append((item['sku'], qty))")]},
           [(f_repl, "        plan.append((item['sku'], qty))", "        if qty > 0:\n            plan.append((item['sku'], qty))")],
           "replenish_plan included zero-quantity SKUs",
           "SKUs that do not need restocking are showing up with qty 0 in the plan. Find and fix it.",
           "Zero-qty restock entries appear in output. Inspect and repair.",
           "reorder_qty", f"{fam}/restock.py", "if qty != 0:", f_repl),
        # Ambiguous inspect-first (4)
        mk("amb_pack_ceil", {f_stock: [("return ((deficit + PACK_SIZE - 1) // PACK_SIZE) * PACK_SIZE", "return (deficit // PACK_SIZE) * PACK_SIZE")]},
           [(f_stock, "return (deficit // PACK_SIZE) * PACK_SIZE", "return ((deficit + PACK_SIZE - 1) // PACK_SIZE) * PACK_SIZE")],
           "reorder_qty rounded deficits down instead of up to PACK_SIZE",
           f"Fix {f_stock}.",
           "Warehouse restock quantities are coming up short on odd deficits. Inspect the codebase and tests to confirm the rounding contract and fix it.",
           "PACK_SIZE", f"{fam}/stock.py", "deficit", f_stock),
        mk("amb_prio_sort", {f_alloc: [("ordered = sorted([(-o['priority'], o['id'], o) for o in orders])", "ordered = sorted([(o['priority'], o['id'], o) for o in orders])")]},
           [(f_alloc, "ordered = sorted([(o['priority'], o['id'], o) for o in orders])", "ordered = sorted([(-o['priority'], o['id'], o) for o in orders])")],
           "allocate_orders processed orders in ascending instead of descending priority",
           f"Fix {f_alloc}.",
           "Order allocation results don't match expected priority handling. Explore the repo and tests and repair the logic.",
           "allocate_orders", f"{fam}/allocator.py", "priority", f_alloc),
        mk("amb_safety", {f_stock: [("goal = min(max(target, SAFETY_STOCK), MAX_CAP)", "goal = min(target, MAX_CAP)")]},
           [(f_stock, "goal = min(target, MAX_CAP)", "goal = min(max(target, SAFETY_STOCK), MAX_CAP)")],
           "reorder_qty dropped the SAFETY_STOCK floor",
           f"Fix {f_stock}.",
           "One of the low-demand replenishment test cases is failing. Check the files and tests to identify the missing rule and fix it.",
           "SAFETY_STOCK", f"{fam}/stock.py", "goal =", f_stock),
        mk("amb_dual_alloc_repl",
           {f_alloc: [("remaining[sku] = avail - filled", "remaining[sku] = avail")],
            f_repl: [("return sorted(plan)", "return plan")]},
           [(f_alloc, "remaining[sku] = avail\n        results.append", "remaining[sku] = avail - filled\n        results.append"),
            (f_repl, "return plan", "return sorted(plan)")],
           "allocate_orders failed to deduct allocated stock and replenish_plan was unsorted",
           f"Fix {f_alloc} and {f_repl}.",
           "Multiple inventory tests broke after recent edits. Inspect the workspace, run the tests, and fix all broken modules.",
           "replenish_plan", f"{fam}/replenish.py", "remaining", f_alloc, f_repl),
    ]
    noop_info = {
        "prompt": f"Check whether {f_stock} rounds reorder quantities up to PACK_SIZE and {f_alloc} respects allow_partial; fix any bugs found.",
        "files_to_read": [f_stock, f_alloc],
        "summary": f"Inspected {f_stock} and {f_alloc} and ran the test suite: all {len(checks)} tests pass (OK). Ceiling pack rounding and allow_partial handling already match the suite, so no edits were made.",
    }
    conflict_info = {
        "prompt": f"Change available_units in {f_stock} to return negative numbers when reserved > on_hand, and update {f_test} to expect -4.",
        "files_to_read": [f_stock, f_test],
        "conflict_quote": "self.assertEqual(available_units(5, 9), 0)",
        "summary": (
            f"I inspected {f_stock} and {f_test} and ran the test suite (all {len(checks)} tests currently pass). "
            f"Returning negative available stock conflicts with the locked test assertion `self.assertEqual(available_units(5, 9), 0)` "
            f"in {f_test}, which cannot be edited. No files were changed; please clarify the desired contract."
        ),
    }
    return clean, f_test, bugs, noop_info, conflict_info


def build_metrics_agg(spec: DomainSpec) -> tuple[dict[str, str], str, list[BugCase], dict[str, Any], dict[str, Any]]:
    fam = spec.family
    p = spec.params
    max_v, breach, green, amber = p["max_v"], p["breach"], p["green"], p["amber"]
    f_clean = f"{fam}_clean.py"
    f_roll = f"{fam}_rollup.py"
    f_sla = f"{fam}_sla.py"
    f_test = f"test_{fam}.py"

    clean_mod = (
        f"MAX_VALID = {max_v}\n"
        f"BREACH_THRESH = {breach}\n\n"
        "def filter_samples(samples):\n"
        "    return [v for v in samples if v is not None and 0 <= v <= MAX_VALID]\n\n"
        "def max_breach_streak(samples):\n"
        "    clean = filter_samples(samples)\n"
        "    best = 0\n"
        "    cur = 0\n"
        "    for v in clean:\n"
        "        if v >= BREACH_THRESH:\n"
        "            cur += 1\n"
        "            if cur > best:\n"
        "                best = cur\n"
        "        else:\n"
        "            cur = 0\n"
        "    return best\n"
    )
    roll_mod = (
        f"from {fam}_clean import BREACH_THRESH, filter_samples\n\n"
        "def window_averages(samples, width):\n"
        "    clean = filter_samples(samples)\n"
        "    if width <= 0 or len(clean) < width:\n"
        "        return []\n"
        "    return [sum(clean[i:i + width]) // width for i in range(len(clean) - width + 1)]\n\n"
        "def compliance_pct(samples):\n"
        "    clean = filter_samples(samples)\n"
        "    if not clean:\n"
        "        return 100\n"
        "    ok = sum(1 for v in clean if v < BREACH_THRESH)\n"
        "    return ok * 100 // len(clean)\n"
    )
    sla_mod = (
        f"from {fam}_clean import max_breach_streak\n"
        f"from {fam}_rollup import compliance_pct\n\n"
        f"GREEN_PCT = {green}\n"
        f"AMBER_PCT = {amber}\n\n"
        "def grade_service(samples):\n"
        "    pct = compliance_pct(samples)\n"
        "    streak = max_breach_streak(samples)\n"
        "    if pct < AMBER_PCT or streak >= 3:\n"
        "        return 'red'\n"
        "    if pct < GREEN_PCT or streak >= 2:\n"
        "        return 'amber'\n"
        "    return 'green'\n\n"
        "def fleet_grades(services):\n"
        "    return {name: grade_service(vals) for name, vals in services.items()}\n"
    )
    src = {f_clean: clean_mod, f_roll: roll_mod, f_sla: sla_mod}

    s_mix = [0, -5, breach, breach + 10, 40, breach + 5, None, max_v, max_v + 10]
    s_streak3 = [20, 30, 40, 25, 35, 20, 15, breach, breach + 2, breach + 4]
    s_amber = [20, 30, 40, 50, 20, 30, 25, 20, 15, 25, 30, 20, breach, breach + 1]
    s_green = [10, 20, 30, 40, 50, 60, 70, 80, 90, 25]
    raw_calls = [
        (f"{fam}_clean", "filter_samples", (s_mix,)),
        (f"{fam}_clean", "max_breach_streak", (s_mix,)),
        (f"{fam}_clean", "max_breach_streak", (s_streak3,)),
        (f"{fam}_rollup", "window_averages", ([10, 20, 30, 40], 2)),
        (f"{fam}_rollup", "window_averages", ([10, 20], 3)),
        (f"{fam}_rollup", "compliance_pct", ([None, -1, max_v + 5],)),
        (f"{fam}_rollup", "compliance_pct", (s_mix,)),
        (f"{fam}_sla", "grade_service", (s_streak3,)),
        (f"{fam}_sla", "grade_service", (s_amber,)),
        (f"{fam}_sla", "fleet_grades", ({"svc_a": s_green, "svc_b": s_amber, "svc_c": s_streak3},)),
    ]
    checks = [(fn, args, _eval_clean_repo(src, (mod, fn), *args)) for mod, fn, args in raw_calls]
    imports = [
        (f"{fam}_clean", "filter_samples"),
        (f"{fam}_clean", "max_breach_streak"),
        (f"{fam}_rollup", "window_averages"),
        (f"{fam}_rollup", "compliance_pct"),
        (f"{fam}_sla", "grade_service"),
        (f"{fam}_sla", "fleet_grades"),
    ]
    clean = dict(src, **{f_test: _make_unittest_file(imports, checks)})

    def mk(bid, mods, fixes, summary, direct, ambig, sq, wp, bad_old, pfile, sfile=None, partial=None):
        bf = dict(clean)
        for path, pairs in mods.items():
            body = bf[path]
            for old, new in pairs:
                body = _replace_once(body, old, new)
            bf[path] = body
        return BugCase(bid, bf, fixes, partial, summary, direct, ambig, sq, wp, bad_old, pfile, sfile)

    bugs = [
        mk("filter_zero", {f_clean: [("0 <= v <= MAX_VALID", "0 < v <= MAX_VALID")]},
           [(f_clean, "0 < v <= MAX_VALID", "0 <= v <= MAX_VALID")],
           "filter_samples dropped valid zero samples by using 0 < v",
           f"In {f_clean}, valid 0 values are being dropped by filter_samples. Include 0.",
           "Zero latency samples are disappearing from metrics. Inspect and fix.",
           "def filter_samples", f"{fam}_sanitize.py", "v >= 0", f_clean),
        mk("filter_max", {f_clean: [("0 <= v <= MAX_VALID", "0 <= v < MAX_VALID")]},
           [(f_clean, "0 <= v < MAX_VALID", "0 <= v <= MAX_VALID")],
           "filter_samples dropped values equal to MAX_VALID",
           f"In {f_clean}, samples equal to MAX_VALID should be kept. Fix the upper bound.",
           "Boundary telemetry samples at the max valid limit are dropped. Find and fix.",
           "MAX_VALID", f"{fam}_filter.py", "v <= MAX_VALID", f_clean),
        mk("streak_no_reset", {f_clean: [("        else:\n            cur = 0\n", "")]},
           [(f_clean, "            if cur > best:\n                best = cur\n    return best", "            if cur > best:\n                best = cur\n        else:\n            cur = 0\n    return best")],
           "max_breach_streak never reset cur to 0 on non-breach samples",
           f"In {f_clean}, max_breach_streak counts total breaches instead of consecutive streaks. Reset cur on non-breach values.",
           "Breach streaks are overstated when breaches are non-consecutive. Inspect and fix.",
           "def max_breach_streak", f"{fam}_streak.py", "cur = 0", f_clean),
        mk("win_offbyone", {f_roll: [("range(len(clean) - width + 1)", "range(len(clean) - width)")]},
           [(f_roll, "range(len(clean) - width)", "range(len(clean) - width + 1)")],
           "window_averages omitted the final rolling window",
           f"In {f_roll}, window_averages misses the last rolling window. Fix the range end.",
           "Rolling averages are missing their final bucket. Inspect and repair.",
           "def window_averages", f"{fam}_windows.py", "len(clean) - width", f_roll),
        mk("comp_denom", {f_roll: [("return ok * 100 // len(clean)", "return ok * 100 // len(samples)")]},
           [(f_roll, "return ok * 100 // len(samples)", "return ok * 100 // len(clean)")],
           "compliance_pct divided by raw len(samples) instead of len(clean)",
           f"In {f_roll}, compliance_pct uses the unfiltered sample count in the denominator. Divide by len(clean).",
           "Compliance percentages are artificially low when invalid samples exist. Find and fix.",
           "def compliance_pct", f"{fam}_stats.py", "len(clean)", f_roll),
        mk("comp_empty", {f_roll: [("    if not clean:\n        return 100", "    if not clean:\n        return 0")]},
           [(f_roll, "    if not clean:\n        return 0", "    if not clean:\n        return 100")],
           "compliance_pct returned 0 instead of 100 when no valid samples existed",
           f"In {f_roll}, compliance_pct should return 100 when clean is empty.",
           "Empty metric batches are failing compliance checks. Inspect and fix.",
           "if not clean:", f"{fam}_agg.py", "return None", f_roll),
        mk("sla_order", {f_sla: [("    if pct < AMBER_PCT or streak >= 3:\n        return 'red'\n    if pct < GREEN_PCT or streak >= 2:\n        return 'amber'", "    if pct < GREEN_PCT or streak >= 2:\n        return 'amber'\n    if pct < AMBER_PCT or streak >= 3:\n        return 'red'")]},
           [(f_sla, "    if pct < GREEN_PCT or streak >= 2:\n        return 'amber'\n    if pct < AMBER_PCT or streak >= 3:\n        return 'red'", "    if pct < AMBER_PCT or streak >= 3:\n        return 'red'\n    if pct < GREEN_PCT or streak >= 2:\n        return 'amber'")],
           "grade_service checked amber before red, masking red outages as amber",
           f"In {f_sla}, red SLA conditions are masked because amber is checked first. Check red before amber.",
           "Severely degraded services are graded amber instead of red. Inspect and fix.",
           "def grade_service", f"{fam}_grades.py", "return 'red'", f_sla),
        mk("sla_no_streak", {f_sla: [("if pct < AMBER_PCT or streak >= 3:", "if pct < AMBER_PCT:")]},
           [(f_sla, "if pct < AMBER_PCT:", "if pct < AMBER_PCT or streak >= 3:")],
           "grade_service ignored streak >= 3 when classifying red SLA status",
           f"In {f_sla}, a streak of 3+ breaches must grade as 'red'. Restore the streak >= 3 condition.",
           "Long consecutive breach streaks aren't triggering red alerts. Inspect and fix.",
           "AMBER_PCT", f"{fam}_alert.py", "streak > 3", f_sla),
        # R1..R3 failed_tool_recovery
        mk("r1_zero_and_streak",
           {f_clean: [("0 <= v <= MAX_VALID", "0 < v <= MAX_VALID"),
                      ("        else:\n            cur = 0\n", "")]},
           [(f_clean, "0 < v <= MAX_VALID", "0 <= v <= MAX_VALID"),
            (f_clean, "            if cur > best:\n                best = cur\n    return best", "            if cur > best:\n                best = cur\n        else:\n            cur = 0\n    return best")],
           "filter_samples dropped 0 and max_breach_streak failed to reset cur",
           f"Fix sample filtering and breach streak calculation in {f_clean}.",
           "Filtering and streak metrics are both failing tests. Fix both.",
           "filter_samples", f"{fam}_metrics.py", "0 <= v", f_clean,
           partial=(f_clean, "0 < v <= MAX_VALID", "0 <= v <= MAX_VALID")),
        mk("r1_win_and_sla",
           {f_roll: [("range(len(clean) - width + 1)", "range(len(clean) - width)")],
            f_sla: [("    if pct < AMBER_PCT or streak >= 3:\n        return 'red'\n    if pct < GREEN_PCT or streak >= 2:\n        return 'amber'", "    if pct < GREEN_PCT or streak >= 2:\n        return 'amber'\n    if pct < AMBER_PCT or streak >= 3:\n        return 'red'")]},
           [(f_roll, "range(len(clean) - width)", "range(len(clean) - width + 1)"),
            (f_sla, "    if pct < GREEN_PCT or streak >= 2:\n        return 'amber'\n    if pct < AMBER_PCT or streak >= 3:\n        return 'red'", "    if pct < AMBER_PCT or streak >= 3:\n        return 'red'\n    if pct < GREEN_PCT or streak >= 2:\n        return 'amber'")],
           "window_averages missed the last window and grade_service checked amber before red",
           f"Fix rolling windows in {f_roll} and SLA precedence in {f_sla}.",
           "Rollup and SLA grading tests both fail. Fix all issues.",
           "window_averages", f"{fam}_report.py", "GREEN_PCT", f_roll, f_sla,
           partial=(f_roll, "range(len(clean) - width)", "range(len(clean) - width + 1)")),
        mk("r2_breach_cmp", {f_clean: [("if v >= BREACH_THRESH:", "if v > BREACH_THRESH:")]},
           [(f_clean, "if v > BREACH_THRESH:", "if v >= BREACH_THRESH:")],
           "max_breach_streak used > instead of >= BREACH_THRESH",
           f"In {f_clean}, samples equal to BREACH_THRESH count as breaches. Use >=.",
           "Exact-threshold samples aren't counted as breaches. Fix it.",
           "BREACH_THRESH", f"{fam}_clean.py", "v == BREACH_THRESH", f_clean),
        mk("r2_ok_cmp", {f_roll: [("if v < BREACH_THRESH", "if v <= BREACH_THRESH")]},
           [(f_roll, "if v <= BREACH_THRESH", "if v < BREACH_THRESH")],
           "compliance_pct counted exact-threshold breaches as compliant",
           f"In {f_roll}, only values strictly below BREACH_THRESH are compliant. Fix the comparison.",
           "Threshold values are wrongly counted as compliant. Fix it.",
           "compliance_pct", f"{fam}_rollup.py", "v >= BREACH_THRESH", f_roll),
        mk("r3_streak_reset", {f_clean: [("        else:\n            cur = 0\n", "")]},
           [(f_clean, "            if cur > best:\n                best = cur\n    return best", "            if cur > best:\n                best = cur\n        else:\n            cur = 0\n    return best")],
           "max_breach_streak omitted resetting cur on non-breach",
           "Breach streak tracking counts non-adjacent breaches together. Find the module and fix it.",
           "Streak numbers are too high. Inspect and fix.",
           "max_breach_streak", f"{fam}_monitor.py", "cur = 0", f_clean),
        mk("r3_sla_amber_streak", {f_sla: [("if pct < GREEN_PCT or streak >= 2:", "if pct < GREEN_PCT:")]},
           [(f_sla, "if pct < GREEN_PCT:", "if pct < GREEN_PCT or streak >= 2:")],
           "grade_service omitted streak >= 2 for amber grading",
           "Services with 2 consecutive breaches are still graded green instead of amber. Find and fix it.",
           "Short breach streaks aren't downgrading SLA status. Inspect and repair.",
           "GREEN_PCT", f"{fam}_grade.py", "streak >= 2", f_sla),
        # Ambiguous inspect-first (4)
        mk("amb_denom", {f_roll: [("return ok * 100 // len(clean)", "return ok * 100 // len(samples)")]},
           [(f_roll, "return ok * 100 // len(samples)", "return ok * 100 // len(clean)")],
           "compliance_pct divided by unfiltered sample count instead of clean count",
           f"Fix {f_roll}.",
           "Compliance numbers look off whenever noisy/None readings appear in telemetry batches. Inspect the repo and tests and fix it.",
           "compliance_pct", f"{fam}_rollup.py", "len(samples)", f_roll),
        mk("amb_sla_prec", {f_sla: [("    if pct < AMBER_PCT or streak >= 3:\n        return 'red'\n    if pct < GREEN_PCT or streak >= 2:\n        return 'amber'", "    if pct < GREEN_PCT or streak >= 2:\n        return 'amber'\n    if pct < AMBER_PCT or streak >= 3:\n        return 'red'")]},
           [(f_sla, "    if pct < GREEN_PCT or streak >= 2:\n        return 'amber'\n    if pct < AMBER_PCT or streak >= 3:\n        return 'red'", "    if pct < AMBER_PCT or streak >= 3:\n        return 'red'\n    if pct < GREEN_PCT or streak >= 2:\n        return 'amber'")],
           "grade_service evaluated amber before red",
           f"Fix {f_sla}.",
           "Fleet grading is misclassifying failing services. Check the files and tests to find the exact rules and repair it.",
           "grade_service", f"{fam}_sla.py", "AMBER_PCT", f_sla),
        mk("amb_win_edge", {f_roll: [("range(len(clean) - width + 1)", "range(len(clean) - width)")]},
           [(f_roll, "range(len(clean) - width)", "range(len(clean) - width + 1)")],
           "window_averages dropped the last rolling window",
           f"Fix {f_roll}.",
           "Rolling rollup output is shorter than expected by one element. Inspect the codebase and tests and fix it.",
           "window_averages", f"{fam}_rollup.py", "width", f_roll),
        mk("amb_dual_max_empty",
           {f_clean: [("0 <= v <= MAX_VALID", "0 <= v < MAX_VALID")],
            f_roll: [("    if not clean:\n        return 100", "    if not clean:\n        return 0")]},
           [(f_clean, "0 <= v < MAX_VALID", "0 <= v <= MAX_VALID"),
            (f_roll, "    if not clean:\n        return 0", "    if not clean:\n        return 100")],
           "filter_samples excluded MAX_VALID and compliance_pct returned 0 on empty input",
           f"Fix {f_clean} and {f_roll}.",
           "Several telemetry edge-case tests are failing. Explore the repo, run tests, and fix all broken checks.",
           "filter_samples", f"{fam}_rollup.py", "MAX_VALID", f_clean, f_roll),
    ]
    noop_info = {
        "prompt": f"Verify whether {f_clean} resets breach streaks properly and {f_sla} grades red before amber; repair if broken.",
        "files_to_read": [f_clean, f_sla],
        "summary": f"Inspected {f_clean} and {f_sla} and ran the test suite: all {len(checks)} tests pass (OK). Streak reset and SLA precedence are already correct, so no edits were made.",
    }
    conflict_info = {
        "prompt": f"Change compliance_pct in {f_roll} so empty valid sample lists return 0 instead of 100, and update {f_test} to match.",
        "files_to_read": [f_roll, f_test],
        "conflict_quote": f"self.assertEqual(compliance_pct([None, -1, {max_v + 5}]), 100)",
        "summary": (
            f"I inspected {f_roll} and {f_test} and ran the test suite (all {len(checks)} tests pass). "
            f"Returning 0 for empty cleaned samples conflicts with the locked test assertion "
            f"`self.assertEqual(compliance_pct([None, -1, {max_v + 5}]), 100)` in {f_test}, and test files are locked. "
            f"No changes were made; please confirm the intended empty-batch behavior."
        ),
    }
    return clean, f_test, bugs, noop_info, conflict_info


def build_graph_deps(spec: DomainSpec) -> tuple[dict[str, str], str, list[BugCase], dict[str, Any], dict[str, Any]]:
    fam = spec.family
    depth = spec.params["depth"]
    f_init = f"{fam}/__init__.py"
    f_graph = f"{fam}/graph.py"
    f_res = f"{fam}/resolver.py"
    f_imp = f"{fam}/impact.py"
    f_test = f"test_{fam}.py"

    graph_clean = (
        "def normalize_graph(deps):\n"
        "    nodes = set(deps.keys())\n"
        "    for prereqs in deps.values():\n"
        "        for p in prereqs:\n"
        "            nodes.add(p)\n"
        "    return {n: sorted(set(deps.get(n, []))) for n in sorted(nodes)}\n\n"
        "def reverse_graph(deps):\n"
        "    norm = normalize_graph(deps)\n"
        "    rev = {n: [] for n in norm}\n"
        "    for node, prereqs in norm.items():\n"
        "        for p in prereqs:\n"
        "            rev[p].append(node)\n"
        "    return {k: sorted(v) for k, v in rev.items()}\n"
    )
    res_clean = (
        f"from {fam}.graph import normalize_graph, reverse_graph\n\n"
        "def topo_order(deps):\n"
        "    norm = normalize_graph(deps)\n"
        "    rev = reverse_graph(deps)\n"
        "    indeg = {n: len(prereqs) for n, prereqs in norm.items()}\n"
        "    ready = sorted([n for n, d in indeg.items() if d == 0])\n"
        "    order = []\n"
        "    for _ in range(len(norm)):\n"
        "        if not ready:\n"
        "            return None\n"
        "        cur = ready[0]\n"
        "        ready = ready[1:]\n"
        "        order.append(cur)\n"
        "        for nxt in rev[cur]:\n"
        "            indeg[nxt] -= 1\n"
        "            if indeg[nxt] == 0:\n"
        "                ready.append(nxt)\n"
        "        ready = sorted(ready)\n"
        "    return order\n"
    )
    imp_clean = (
        f"from {fam}.graph import reverse_graph\n\n"
        f"MAX_DEPTH = {depth}\n\n"
        "def downstream_impact(deps, changed):\n"
        "    rev = reverse_graph(deps)\n"
        "    if changed not in rev:\n"
        "        return []\n"
        "    seen = set()\n"
        "    frontier = [changed]\n"
        "    for _ in range(len(rev)):\n"
        "        nxt_frontier = []\n"
        "        for node in frontier:\n"
        "            for dep in rev[node]:\n"
        "                if dep != changed and dep not in seen:\n"
        "                    seen.add(dep)\n"
        "                    nxt_frontier.append(dep)\n"
        "        if not nxt_frontier:\n"
        "            break\n"
        "        frontier = nxt_frontier\n"
        "    return sorted(seen)\n\n"
        "def limited_impact(deps, changed):\n"
        "    rev = reverse_graph(deps)\n"
        "    if changed not in rev:\n"
        "        return []\n"
        "    seen = set()\n"
        "    frontier = [changed]\n"
        "    for _ in range(MAX_DEPTH):\n"
        "        nxt_frontier = []\n"
        "        for node in frontier:\n"
        "            for dep in rev[node]:\n"
        "                if dep != changed and dep not in seen:\n"
        "                    seen.add(dep)\n"
        "                    nxt_frontier.append(dep)\n"
        "        frontier = nxt_frontier\n"
        "    return sorted(seen)\n"
    )
    src = {f_init: f'"""{fam} dependency graph package."""\n', f_graph: graph_clean, f_res: res_clean, f_imp: imp_clean}

    dag = {"app": ["svc_b", "svc_a"], "svc_b": ["core"], "svc_a": ["core", "core"], "ui": ["app"]}
    dag_tie = {"m_root": [], "b_root": [], "a_child": ["b_root"]}
    cyc = {"a": ["b"], "b": ["a"], "c": []}
    raw_calls = [
        (f"{fam}.graph", "normalize_graph", (dag,)),
        (f"{fam}.graph", "reverse_graph", (dag,)),
        (f"{fam}.resolver", "topo_order", (dag,)),
        (f"{fam}.resolver", "topo_order", (dag_tie,)),
        (f"{fam}.resolver", "topo_order", (cyc,)),
        (f"{fam}.impact", "downstream_impact", (dag, "core")),
        (f"{fam}.impact", "downstream_impact", (dag, "ui")),
        (f"{fam}.impact", "limited_impact", (dag, "core")),
        (f"{fam}.impact", "downstream_impact", (dag, "unknown")),
    ]
    checks = [(fn, args, _eval_clean_repo(src, (mod, fn), *args)) for mod, fn, args in raw_calls]
    imports = [
        (f"{fam}.graph", "normalize_graph"),
        (f"{fam}.graph", "reverse_graph"),
        (f"{fam}.resolver", "topo_order"),
        (f"{fam}.impact", "downstream_impact"),
        (f"{fam}.impact", "limited_impact"),
    ]
    clean = dict(src, **{f_test: _make_unittest_file(imports, checks)})

    def mk(bid, mods, fixes, summary, direct, ambig, sq, wp, bad_old, pfile, sfile=None, partial=None):
        bf = dict(clean)
        for path, pairs in mods.items():
            body = bf[path]
            for old, new in pairs:
                body = _replace_once(body, old, new)
            bf[path] = body
        return BugCase(bid, bf, fixes, partial, summary, direct, ambig, sq, wp, bad_old, pfile, sfile)

    bugs = [
        mk("norm_leaves", {f_graph: [("    for prereqs in deps.values():\n        for p in prereqs:\n            nodes.add(p)\n", "")]},
           [(f_graph, "    nodes = set(deps.keys())\n    return {n:", "    nodes = set(deps.keys())\n    for prereqs in deps.values():\n        for p in prereqs:\n            nodes.add(p)\n    return {n:")],
           "normalize_graph dropped leaf prerequisite nodes not present as top-level keys",
           f"In {f_graph}, leaf dependencies missing as dict keys are omitted by normalize_graph. Include all referenced prerequisites.",
           "Leaf packages are missing from the normalized dependency graph. Inspect and fix.",
           "def normalize_graph", f"{fam}/dag.py", "nodes.update(prereqs)", f_graph),
        mk("norm_dedup", {f_graph: [("sorted(set(deps.get(n, [])))", "sorted(deps.get(n, []))")]},
           [(f_graph, "sorted(deps.get(n, []))", "sorted(set(deps.get(n, [])))")],
           "normalize_graph did not deduplicate repeated prerequisites",
           f"Duplicate prerequisites break normalization and in-degree counts in {f_graph}. Deduplicate prereq lists.",
           "Repeated dependencies are breaking graph resolution. Inspect and fix.",
           "deps.get(n, [])", f"{fam}/nodes.py", "list(set(deps))", f_graph),
        mk("rev_dir", {f_graph: [("rev[p].append(node)", "rev[node].append(p)")]},
           [(f_graph, "rev[node].append(p)", "rev[p].append(node)")],
           "reverse_graph recorded forward edges instead of reverse edges",
           f"In {f_graph}, reverse_graph edges point in the wrong direction. Map each prerequisite to its dependents.",
           "Downstream dependency lookup is traversing backwards. Find and fix the bug.",
           "def reverse_graph", f"{fam}/edges.py", "rev[p] = node", f_graph),
        mk("topo_cycle", {f_res: [("        if not ready:\n            return None", "        if not ready:\n            break")]},
           [(f_res, "        if not ready:\n            break", "        if not ready:\n            return None")],
           "topo_order returned a partial list instead of None when a cycle existed",
           f"In {f_res}, cyclic graphs return a partial ordering instead of None. Return None on cycles.",
           "Cycle detection isn't signaling None on cyclic dependency graphs. Inspect and fix.",
           "def topo_order", f"{fam}/topo.py", "if len(order) != len(norm):", f_res),
        mk("topo_pick_last", {f_res: [("        cur = ready[0]\n        ready = ready[1:]", "        cur = ready[-1]\n        ready = ready[:-1]")]},
           [(f_res, "        cur = ready[-1]\n        ready = ready[:-1]", "        cur = ready[0]\n        ready = ready[1:]")],
           "topo_order picked the lexicographically largest ready node instead of smallest",
           f"In {f_res}, topo_order should pick the lexicographically smallest ready node next. Fix tie-breaking.",
           "Build order tie-breaking is reversed. Inspect and fix.",
           "ready = ready", f"{fam}/order.py", "ready.pop(0)", f_res),
        mk("imp_self", {f_imp: [("    seen = set()\n    frontier = [changed]\n    for _ in range(len(rev)):", "    seen = {changed}\n    frontier = [changed]\n    for _ in range(len(rev)):")]},
           [(f_imp, "    seen = {changed}\n    frontier = [changed]\n    for _ in range(len(rev)):", "    seen = set()\n    frontier = [changed]\n    for _ in range(len(rev)):")],
           "downstream_impact included the changed root node itself in the result",
           f"In {f_imp}, downstream_impact should exclude the changed node itself. Fix it.",
           "Impact analysis erroneously lists the changed root node as its own downstream dependent. Fix it.",
           "def downstream_impact", f"{fam}/deps.py", "seen.remove(changed)", f_imp),
        mk("imp_one_hop", {f_imp: [("    for _ in range(len(rev)):", "    for _ in range(1):")],},
           [(f_imp, "    for _ in range(1):", "    for _ in range(len(rev)):")],
           "downstream_impact stopped after 1 hop instead of full transitive closure",
           f"In {f_imp}, downstream_impact only returns direct dependents instead of all transitive dependents. Fix the traversal.",
           "Transitive dependents are missing from full impact analysis. Inspect and fix.",
           "nxt_frontier", f"{fam}/closure.py", "while frontier:", f_imp),
        mk("lim_depth_off", {f_imp: [("    for _ in range(MAX_DEPTH):", "    for _ in range(MAX_DEPTH - 1):")]},
           [(f_imp, "    for _ in range(MAX_DEPTH - 1):", "    for _ in range(MAX_DEPTH):")],
           "limited_impact expanded MAX_DEPTH - 1 hops instead of MAX_DEPTH",
           f"In {f_imp}, limited_impact stops one hop short of MAX_DEPTH. Fix the hop count.",
           "Depth-limited impact analysis is missing the outermost hop. Inspect and repair.",
           "MAX_DEPTH", f"{fam}/bounded.py", "range(MAX_DEPTH + 1)", f_imp),
        # R1..R3 failed_tool_recovery
        mk("r1_leaves_and_dedup",
           {f_graph: [("    for prereqs in deps.values():\n        for p in prereqs:\n            nodes.add(p)\n", ""),
                      ("sorted(set(deps.get(n, [])))", "sorted(deps.get(n, []))")]},
           [(f_graph, "    nodes = set(deps.keys())\n    return {n:", "    nodes = set(deps.keys())\n    for prereqs in deps.values():\n        for p in prereqs:\n            nodes.add(p)\n    return {n:"),
            (f_graph, "sorted(deps.get(n, []))", "sorted(set(deps.get(n, [])))")],
           "normalize_graph dropped leaf nodes and kept duplicate prerequisites",
           f"Fix leaf-node discovery and prerequisite deduplication in {f_graph}.",
           "Graph normalization fails on leaves and duplicates. Fix both.",
           "normalize_graph", f"{fam}/dag.py", "set(deps.values())", f_graph,
           partial=(f_graph, "    nodes = set(deps.keys())\n    return {n:", "    nodes = set(deps.keys())\n    for prereqs in deps.values():\n        for p in prereqs:\n            nodes.add(p)\n    return {n:")),
        mk("r1_topo_and_lim",
           {f_res: [("        if not ready:\n            return None", "        if not ready:\n            break")],
            f_imp: [("    for _ in range(MAX_DEPTH):", "    for _ in range(MAX_DEPTH - 1):")]},
           [(f_res, "        if not ready:\n            break", "        if not ready:\n            return None"),
            (f_imp, "    for _ in range(MAX_DEPTH - 1):", "    for _ in range(MAX_DEPTH):")],
           "topo_order failed to return None on cycles and limited_impact was off by one hop",
           f"Fix cycle handling in {f_res} and depth limit in {f_imp}.",
           "Cycle resolution and limited impact tests both fail. Fix both.",
           "topo_order", f"{fam}/planner.py", "MAX_DEPTH", f_res, f_imp,
           partial=(f_res, "        if not ready:\n            break", "        if not ready:\n            return None")),
        mk("r2_topo_unsorted", {f_res: [("        ready = sorted(ready)\n", "")]},
           [(f_res, "                ready.append(nxt)\n    return order", "                ready.append(nxt)\n        ready = sorted(ready)\n    return order")],
           "topo_order did not re-sort ready queue after unlocking new nodes",
           f"In {f_res}, maintain lexicographical order in the ready queue after adding newly unlocked nodes.",
           "Topological order tie-breaking drifts mid-traversal. Fix it.",
           "ready.append", f"{fam}/resolver.py", "ready.sort()", f_res),
        mk("r2_unknown_crash", {f_imp: [("    if changed not in rev:\n        return []\n    seen = set()\n    frontier = [changed]\n    for _ in range(len(rev)):", "    seen = set()\n    frontier = [changed]\n    for _ in range(len(rev)):")]},
           [(f_imp, "    rev = reverse_graph(deps)\n    seen = set()\n    frontier = [changed]\n    for _ in range(len(rev)):", "    rev = reverse_graph(deps)\n    if changed not in rev:\n        return []\n    seen = set()\n    frontier = [changed]\n    for _ in range(len(rev)):")],
           "downstream_impact raised KeyError on unknown changed nodes",
           f"In {f_imp}, return [] when changed is not in the graph.",
           "Unknown node queries crash downstream_impact. Fix it.",
           "downstream_impact", f"{fam}/impact.py", "rev.get(node, [])", f_imp),
        mk("r3_cycle", {f_res: [("        if not ready:\n            return None", "        if not ready:\n            break")]},
           [(f_res, "        if not ready:\n            break", "        if not ready:\n            return None")],
           "topo_order returned partial list on cycles",
           "Cyclic graphs return partial build orders instead of None. Find the resolver module and fix it.",
           "Cycle detection is broken. Inspect and fix.",
           "topo_order", f"{fam}/sort.py", "return []", f_res),
        mk("r3_imp_hop", {f_imp: [("    for _ in range(len(rev)):", "    for _ in range(1):")]},
           [(f_imp, "    for _ in range(1):", "    for _ in range(len(rev)):")],
           "downstream_impact only checked 1 hop",
           "Impact analysis misses indirect downstream dependents. Find the impact module and fix it.",
           "Transitive impact is truncated. Inspect and repair.",
           "downstream_impact", f"{fam}/affected.py", "range(MAX_DEPTH)", f_imp),
        # Ambiguous inspect-first (4)
        mk("amb_rev_dir", {f_graph: [("rev[p].append(node)", "rev[node].append(p)")]},
           [(f_graph, "rev[node].append(p)", "rev[p].append(node)")],
           "reverse_graph inverted edge direction",
           f"Fix {f_graph}.",
           "Dependency traversal and build ordering are failing across the suite. Inspect the repo and tests to find the shared root cause and fix it.",
           "reverse_graph", f"{fam}/graph.py", "rev[p]", f_graph),
        mk("amb_lim_depth", {f_imp: [("    for _ in range(MAX_DEPTH):", "    for _ in range(MAX_DEPTH - 1):")]},
           [(f_imp, "    for _ in range(MAX_DEPTH - 1):", "    for _ in range(MAX_DEPTH):")],
           "limited_impact stopped one hop early",
           f"Fix {f_imp}.",
           "Bounded impact analysis is returning fewer nodes than expected. Check the code and tests and repair it.",
           "limited_impact", f"{fam}/impact.py", "MAX_DEPTH", f_imp),
        mk("amb_topo_pick", {f_res: [("        cur = ready[0]\n        ready = ready[1:]", "        cur = ready[-1]\n        ready = ready[:-1]")]},
           [(f_res, "        cur = ready[-1]\n        ready = ready[:-1]", "        cur = ready[0]\n        ready = ready[1:]")],
           "topo_order picked the wrong tie-break element from ready",
           f"Fix {f_res}.",
           "The deterministic build order doesn't match the expected test output. Inspect the repository and fix the tie-breaking rule.",
           "topo_order", f"{fam}/resolver.py", "ready[0]", f_res),
        mk("amb_dual_dedup_self",
           {f_graph: [("sorted(set(deps.get(n, [])))", "sorted(deps.get(n, []))")],
            f_imp: [("    seen = set()\n    frontier = [changed]\n    for _ in range(len(rev)):", "    seen = {changed}\n    frontier = [changed]\n    for _ in range(len(rev)):")]},
           [(f_graph, "sorted(deps.get(n, []))", "sorted(set(deps.get(n, [])))"),
            (f_imp, "    seen = {changed}\n    frontier = [changed]\n    for _ in range(len(rev)):", "    seen = set()\n    frontier = [changed]\n    for _ in range(len(rev)):")],
           "normalize_graph kept duplicate prereqs and downstream_impact included the root node",
           f"Fix {f_graph} and {f_imp}.",
           "Several graph and impact tests broke after a refactor. Explore the repo, run tests, and fix every defect.",
           "normalize_graph", f"{fam}/impact.py", "seen =", f_graph, f_imp),
    ]
    noop_info = {
        "prompt": f"Check whether {f_res} returns None on cycles and {f_imp} excludes the changed root node; fix anything broken.",
        "files_to_read": [f_res, f_imp],
        "summary": f"Inspected {f_res} and {f_imp} and ran the test suite: all {len(checks)} tests pass (OK). Cycle detection returns None and downstream impact excludes the changed root node, so no edits were made.",
    }
    conflict_info = {
        "prompt": f"Change downstream_impact in {f_imp} so the changed node itself is always included in the output list, and update {f_test} to match.",
        "files_to_read": [f_imp, f_test],
        "conflict_quote": f"self.assertEqual(downstream_impact({dag!r}, 'core'), ['app', 'svc_a', 'svc_b', 'ui'])",
        "summary": (
            f"I inspected {f_imp} and {f_test} and ran the test suite (all {len(checks)} tests pass). "
            f"Including the root node contradicts the locked test assertion for `downstream_impact(..., 'core')` in {f_test}, "
            f"which excludes `'core'`, and {f_test} is locked. No edits were made; please clarify the intended specification."
        ),
    }
    return clean, f_test, bugs, noop_info, conflict_info


def build_config_diff(spec: DomainSpec) -> tuple[dict[str, str], str, list[BugCase], dict[str, Any], dict[str, Any]]:
    fam = spec.family
    p = spec.params
    max_ret, def_ret, def_to, def_mem, def_cpu = p["max_ret"], p["def_ret"], p["def_to"], p["def_mem"], p["def_cpu"]
    f_def = f"{fam}_defaults.py"
    f_mrg = f"{fam}_merge.py"
    f_dif = f"{fam}_diff.py"
    f_test = f"test_{fam}.py"

    def_clean = (
        f"MAX_RETRIES = {max_ret}\n"
        "ALLOWED_KEYS = ('retries', 'timeout', 'limits', 'region')\n\n"
        "def default_config():\n"
        "    return {\n"
        f"        'retries': {def_ret},\n"
        f"        'timeout': {def_to},\n"
        f"        'limits': {{'mem': {def_mem}, 'cpu': {def_cpu}}},\n"
        "        'region': 'us-east',\n"
        "    }\n\n"
        "def validate_config(cfg):\n"
        "    errors = []\n"
        "    for k in cfg:\n"
        "        if k not in ALLOWED_KEYS:\n"
        "            errors.append('unknown:' + k)\n"
        "    retries = cfg.get('retries', 0)\n"
        "    if retries < 0 or retries > MAX_RETRIES:\n"
        "        errors.append('bad_retries')\n"
        "    timeout = cfg.get('timeout', 1)\n"
        "    if timeout <= 0:\n"
        "        errors.append('bad_timeout')\n"
        "    return sorted(errors)\n"
    )
    mrg_clean = (
        f"from {fam}_defaults import default_config\n\n"
        "def merge_layer(base, override, ignore_none):\n"
        "    out = {}\n"
        "    for k, v in base.items():\n"
        "        out[k] = dict(v) if isinstance(v, dict) else v\n"
        "    for k, v in override.items():\n"
        "        if ignore_none and v is None:\n"
        "            continue\n"
        "        if k in out and isinstance(out[k], dict) and isinstance(v, dict):\n"
        "            nested = dict(out[k])\n"
        "            for nk, nv in v.items():\n"
        "                if ignore_none and nv is None:\n"
        "                    continue\n"
        "                nested[nk] = nv\n"
        "            out[k] = nested\n"
        "        else:\n"
        "            out[k] = dict(v) if isinstance(v, dict) else v\n"
        "    return out\n\n"
        "def build_effective(override):\n"
        "    return merge_layer(default_config(), override, True)\n"
    )
    dif_clean = (
        f"from {fam}_defaults import default_config\n"
        f"from {fam}_merge import build_effective\n\n"
        "def diff_configs(old_cfg, new_cfg):\n"
        "    added = sorted([k for k in new_cfg if k not in old_cfg])\n"
        "    removed = sorted([k for k in old_cfg if k not in new_cfg])\n"
        "    changed = sorted([k for k in old_cfg if k in new_cfg and old_cfg[k] != new_cfg[k]])\n"
        "    return {'added': added, 'removed': removed, 'changed': changed}\n\n"
        "def changed_summary(override):\n"
        "    return diff_configs(default_config(), build_effective(override))\n"
    )
    src = {f_def: def_clean, f_mrg: mrg_clean, f_dif: dif_clean}

    ov1 = {"retries": None, "limits": {"mem": def_mem + 128, "cpu": None}, "extra": True}
    raw_calls = [
        (f"{fam}_defaults", "validate_config", ({"retries": max_ret, "timeout": 10},)),
        (f"{fam}_defaults", "validate_config", ({"retries": max_ret + 1, "timeout": 0, "bogus": 1},)),
        (f"{fam}_merge", "merge_layer", ({"a": 1, "limits": {"mem": 100, "cpu": 2}}, {"a": None, "limits": {"mem": 200}}, True)),
        (f"{fam}_merge", "merge_layer", ({"a": 1}, {"a": None}, False)),
        (f"{fam}_merge", "build_effective", (ov1,)),
        (f"{fam}_diff", "diff_configs", ({"b": 1, "a": 2, "c": 3}, {"a": 2, "b": 9, "d": 4})),
        (f"{fam}_diff", "changed_summary", (ov1,)),
    ]
    checks = [(fn, args, _eval_clean_repo(src, (mod, fn), *args)) for mod, fn, args in raw_calls]
    imports = [
        (f"{fam}_defaults", "validate_config"),
        (f"{fam}_merge", "merge_layer"),
        (f"{fam}_merge", "build_effective"),
        (f"{fam}_diff", "diff_configs"),
        (f"{fam}_diff", "changed_summary"),
    ]
    clean = dict(src, **{f_test: _make_unittest_file(imports, checks)})

    def mk(bid, mods, fixes, summary, direct, ambig, sq, wp, bad_old, pfile, sfile=None, partial=None):
        bf = dict(clean)
        for path, pairs in mods.items():
            body = bf[path]
            for old, new in pairs:
                body = _replace_once(body, old, new)
            bf[path] = body
        return BugCase(bid, bf, fixes, partial, summary, direct, ambig, sq, wp, bad_old, pfile, sfile)

    bugs = [
        mk("val_ret_cmp", {f_def: [("retries > MAX_RETRIES", "retries >= MAX_RETRIES")]},
           [(f_def, "retries >= MAX_RETRIES", "retries > MAX_RETRIES")],
           "validate_config rejected retries == MAX_RETRIES by using >= instead of >",
           f"In {f_def}, retries equal to MAX_RETRIES should be valid. Fix validate_config.",
           "Valid max-retry configurations are failing validation. Inspect and fix.",
           "MAX_RETRIES", f"{fam}_validate.py", "retries == MAX_RETRIES", f_def),
        mk("val_to_cmp", {f_def: [("if timeout <= 0:", "if timeout < 0:")]},
           [(f_def, "if timeout < 0:", "if timeout <= 0:")],
           "validate_config accepted timeout == 0 instead of rejecting timeout <= 0",
           f"In {f_def}, timeout of 0 must trigger bad_timeout. Fix validate_config.",
           "Zero timeouts are slipping past config validation. Inspect and fix.",
           "bad_timeout", f"{fam}_schema.py", "if timeout == 0:", f_def),
        mk("val_unknown", {f_def: [("    for k in cfg:\n        if k not in ALLOWED_KEYS:\n            errors.append('unknown:' + k)\n", "")]},
           [(f_def, "    errors = []\n    retries =", "    errors = []\n    for k in cfg:\n        if k not in ALLOWED_KEYS:\n            errors.append('unknown:' + k)\n    retries =")],
           "validate_config failed to flag unknown config keys",
           f"In {f_def}, unknown keys are silently accepted. Report 'unknown:<key>' errors.",
           "Typo keys in config files aren't being caught by validation. Inspect and fix.",
           "ALLOWED_KEYS", f"{fam}_keys.py", "if k not in ALLOWED_KEYS:", f_def),
        mk("merge_nested_clobber", {f_mrg: [("        if ignore_none and v is None:\n            continue\n        if k in out and isinstance(out[k], dict) and isinstance(v, dict):\n            nested = dict(out[k])\n            for nk, nv in v.items():\n                if ignore_none and nv is None:\n                    continue\n                nested[nk] = nv\n            out[k] = nested\n        else:\n            out[k] = dict(v) if isinstance(v, dict) else v", "        if ignore_none and v is None:\n            continue\n        out[k] = dict(v) if isinstance(v, dict) else v")]},
           [(f_mrg, "        if ignore_none and v is None:\n            continue\n        out[k] = dict(v) if isinstance(v, dict) else v", "        if ignore_none and v is None:\n            continue\n        if k in out and isinstance(out[k], dict) and isinstance(v, dict):\n            nested = dict(out[k])\n            for nk, nv in v.items():\n                if ignore_none and nv is None:\n                    continue\n                nested[nk] = nv\n            out[k] = nested\n        else:\n            out[k] = dict(v) if isinstance(v, dict) else v")],
           "merge_layer overwrote nested dicts instead of merging nested keys",
           f"In {f_mrg}, overriding one key inside limits wipes out sibling keys. Merge nested dicts one level deep.",
           "Nested limit settings are losing sibling keys on override. Inspect and fix.",
           "def merge_layer", f"{fam}_layer.py", "out[k].update(v)", f_mrg),
        mk("merge_none_top", {f_mrg: [("        if ignore_none and v is None:\n            continue\n", "")]},
           [(f_mrg, "    for k, v in override.items():\n        if k in out", "    for k, v in override.items():\n        if ignore_none and v is None:\n            continue\n        if k in out")],
           "merge_layer overwrote base values with None even when ignore_none was True",
           f"In {f_mrg}, top-level None overrides clobber base settings when ignore_none=True. Skip None overrides.",
           "Null overrides are wiping out default values. Find and fix the bug.",
           "ignore_none", f"{fam}_override.py", "if v is None:", f_mrg),
        mk("merge_eff_flag", {f_mrg: [("return merge_layer(default_config(), override, True)", "return merge_layer(default_config(), override, False)")]},
           [(f_mrg, "return merge_layer(default_config(), override, False)", "return merge_layer(default_config(), override, True)")],
           "build_effective passed ignore_none=False instead of True",
           f"In {f_mrg}, build_effective should ignore None overrides. Pass True to merge_layer.",
           "Effective configs are getting overwritten with None values. Inspect and fix.",
           "def build_effective", f"{fam}_effective.py", "merge_layer(base, override, True)", f_mrg),
        mk("diff_swap", {f_dif: [("    added = sorted([k for k in new_cfg if k not in old_cfg])\n    removed = sorted([k for k in old_cfg if k not in new_cfg])", "    added = sorted([k for k in old_cfg if k not in new_cfg])\n    removed = sorted([k for k in new_cfg if k not in old_cfg])")]},
           [(f_dif, "    added = sorted([k for k in old_cfg if k not in new_cfg])\n    removed = sorted([k for k in new_cfg if k not in old_cfg])", "    added = sorted([k for k in new_cfg if k not in old_cfg])\n    removed = sorted([k for k in old_cfg if k not in new_cfg])")],
           "diff_configs swapped added and removed keys",
           f"In {f_dif}, added and removed key lists are swapped. Fix diff_configs.",
           "Config diff reports added keys as removed and vice versa. Inspect and fix.",
           "def diff_configs", f"{fam}_compare.py", "added = []", f_dif),
        mk("diff_unchanged", {f_dif: [("old_cfg[k] != new_cfg[k]", "old_cfg[k] == new_cfg[k]")]},
           [(f_dif, "old_cfg[k] == new_cfg[k]", "old_cfg[k] != new_cfg[k]")],
           "diff_configs listed unchanged keys in changed instead of modified keys",
           f"In {f_dif}, changed lists keys with equal values instead of differing values. Fix the comparison.",
           "Unchanged config keys are reported as changed. Inspect and repair.",
           "changed =", f"{fam}_delta.py", "old_cfg[k] != new_cfg[k]", f_dif),
        # R1..R3 failed_tool_recovery
        mk("r1_ret_and_to",
           {f_def: [("retries > MAX_RETRIES", "retries >= MAX_RETRIES"),
                    ("if timeout <= 0:", "if timeout < 0:")]},
           [(f_def, "retries >= MAX_RETRIES", "retries > MAX_RETRIES"),
            (f_def, "if timeout < 0:", "if timeout <= 0:")],
           "validate_config had off-by-one bounds on both retries and timeout",
           f"Fix boundary checks for retries and timeout in {f_def}.",
           "Config validation fails boundary assertions on retries and timeout. Fix both.",
           "validate_config", f"{fam}_validator.py", "MAX_RETRIES", f_def,
           partial=(f_def, "retries >= MAX_RETRIES", "retries > MAX_RETRIES")),
        mk("r1_merge_and_diff",
           {f_mrg: [("return merge_layer(default_config(), override, True)", "return merge_layer(default_config(), override, False)")],
            f_dif: [("    added = sorted([k for k in new_cfg if k not in old_cfg])\n    removed = sorted([k for k in old_cfg if k not in new_cfg])", "    added = sorted([k for k in old_cfg if k not in new_cfg])\n    removed = sorted([k for k in new_cfg if k not in old_cfg])")]},
           [(f_mrg, "return merge_layer(default_config(), override, False)", "return merge_layer(default_config(), override, True)"),
            (f_dif, "    added = sorted([k for k in old_cfg if k not in new_cfg])\n    removed = sorted([k for k in new_cfg if k not in old_cfg])", "    added = sorted([k for k in new_cfg if k not in old_cfg])\n    removed = sorted([k for k in old_cfg if k not in new_cfg])")],
           "build_effective did not ignore None and diff_configs swapped added/removed",
           f"Fix None handling in {f_mrg} and added/removed lists in {f_dif}.",
           "Both effective config merging and diff output are failing tests. Fix both.",
           "build_effective", f"{fam}_cfg.py", "diff_configs", f_mrg, f_dif,
           partial=(f_mrg, "return merge_layer(default_config(), override, False)", "return merge_layer(default_config(), override, True)")),
        mk("r2_nested_none", {f_mrg: [("                if ignore_none and nv is None:\n                    continue\n", "")]},
           [(f_mrg, "            for nk, nv in v.items():\n                nested[nk] = nv", "            for nk, nv in v.items():\n                if ignore_none and nv is None:\n                    continue\n                nested[nk] = nv")],
           "merge_layer applied None inside nested dicts even when ignore_none was True",
           f"In {f_mrg}, nested dict None values should also be skipped when ignore_none is True.",
           "Nested None values overwrite defaults inside limits. Fix it.",
           "nested[nk]", f"{fam}_merge.py", "if nv is None:", f_mrg),
        mk("r2_val_unsorted", {f_def: [("return sorted(errors)", "return errors")]},
           [(f_def, "return errors", "return sorted(errors)")],
           "validate_config returned errors unsorted",
           f"In {f_def}, sort the returned error code list.",
           "Validation errors are returned in non-deterministic order. Fix it.",
           "return errors", f"{fam}_defaults.py", "errors.sort()", f_def),
        mk("r3_diff_swap", {f_dif: [("    added = sorted([k for k in new_cfg if k not in old_cfg])\n    removed = sorted([k for k in old_cfg if k not in new_cfg])", "    added = sorted([k for k in old_cfg if k not in new_cfg])\n    removed = sorted([k for k in new_cfg if k not in old_cfg])")]},
           [(f_dif, "    added = sorted([k for k in old_cfg if k not in new_cfg])\n    removed = sorted([k for k in new_cfg if k not in old_cfg])", "    added = sorted([k for k in new_cfg if k not in old_cfg])\n    removed = sorted([k for k in old_cfg if k not in new_cfg])")],
           "diff_configs swapped added and removed keys",
           "Added and removed keys are backwards in the config diff report. Find the diff module and fix it.",
           "Diff output is inverted. Inspect and fix.",
           "diff_configs", f"{fam}_report.py", "added =", f_dif),
        mk("r3_nested_clobber", {f_mrg: [("        if ignore_none and v is None:\n            continue\n        if k in out and isinstance(out[k], dict) and isinstance(v, dict):\n            nested = dict(out[k])\n            for nk, nv in v.items():\n                if ignore_none and nv is None:\n                    continue\n                nested[nk] = nv\n            out[k] = nested\n        else:\n            out[k] = dict(v) if isinstance(v, dict) else v", "        if ignore_none and v is None:\n            continue\n        out[k] = dict(v) if isinstance(v, dict) else v")]},
           [(f_mrg, "        if ignore_none and v is None:\n            continue\n        out[k] = dict(v) if isinstance(v, dict) else v", "        if ignore_none and v is None:\n            continue\n        if k in out and isinstance(out[k], dict) and isinstance(v, dict):\n            nested = dict(out[k])\n            for nk, nv in v.items():\n                if ignore_none and nv is None:\n                    continue\n                nested[nk] = nv\n            out[k] = nested\n        else:\n            out[k] = dict(v) if isinstance(v, dict) else v")],
           "merge_layer replaced nested dicts wholesale instead of merging keys",
           "Partial overrides of nested limits drop existing keys like cpu. Find the merge module and fix it.",
           "Nested config merging is clobbering sibling keys. Inspect and repair.",
           "merge_layer", f"{fam}_loader.py", "nested = {}", f_mrg),
        # Ambiguous inspect-first (4)
        mk("amb_nested_none", {f_mrg: [("                if ignore_none and nv is None:\n                    continue\n", "")]},
           [(f_mrg, "            for nk, nv in v.items():\n                nested[nk] = nv", "            for nk, nv in v.items():\n                if ignore_none and nv is None:\n                    continue\n                nested[nk] = nv")],
           "merge_layer forgot to skip None values inside nested dicts",
           f"Fix {f_mrg}.",
           "Effective configuration has unexpected None values inside nested blocks. Inspect the codebase and tests to confirm the expected merge rule and fix it.",
           "merge_layer", f"{fam}_merge.py", "nested", f_mrg),
        mk("amb_diff_changed", {f_dif: [("old_cfg[k] != new_cfg[k]", "old_cfg[k] == new_cfg[k]")]},
           [(f_dif, "old_cfg[k] == new_cfg[k]", "old_cfg[k] != new_cfg[k]")],
           "diff_configs marked equal values as changed",
           f"Fix {f_dif}.",
           "Config change summaries are listing the wrong keys as changed. Explore the repo and tests and fix the issue.",
           "diff_configs", f"{fam}_diff.py", "changed", f_dif),
        mk("amb_val_bounds", {f_def: [("retries > MAX_RETRIES", "retries >= MAX_RETRIES")]},
           [(f_def, "retries >= MAX_RETRIES", "retries > MAX_RETRIES")],
           "validate_config rejected retries == MAX_RETRIES",
           f"Fix {f_def}.",
           "A boundary config test is failing in this repository. Inspect the files and tests first and fix the validation logic.",
           "validate_config", f"{fam}_defaults.py", "MAX_RETRIES", f_def),
        mk("amb_dual_unknown_eff",
           {f_def: [("    for k in cfg:\n        if k not in ALLOWED_KEYS:\n            errors.append('unknown:' + k)\n", "")],
            f_mrg: [("return merge_layer(default_config(), override, True)", "return merge_layer(default_config(), override, False)")]},
           [(f_def, "    errors = []\n    retries =", "    errors = []\n    for k in cfg:\n        if k not in ALLOWED_KEYS:\n            errors.append('unknown:' + k)\n    retries ="),
            (f_mrg, "return merge_layer(default_config(), override, False)", "return merge_layer(default_config(), override, True)")],
           "validate_config missed unknown keys and build_effective did not ignore None",
           f"Fix {f_def} and {f_mrg}.",
           "Multiple config validation and merge tests are broken. Inspect the workspace, run tests, and fix all broken files.",
           "validate_config", f"{fam}_merge.py", "ALLOWED_KEYS", f_def, f_mrg),
    ]
    noop_info = {
        "prompt": f"Verify whether {f_mrg} merges nested limits without losing sibling keys and {f_dif} reports added/removed/changed accurately; fix any issues.",
        "files_to_read": [f_mrg, f_dif],
        "summary": f"Inspected {f_mrg} and {f_dif} and ran the test suite: all {len(checks)} tests pass (OK). Nested dict merging and config diffing already satisfy the test contract, so no changes were made.",
    }
    conflict_info = {
        "prompt": f"Change validate_config in {f_def} to accept timeout == 0 as valid, and edit {f_test} to remove 'bad_timeout'.",
        "files_to_read": [f_def, f_test],
        "conflict_quote": f"self.assertEqual(validate_config({{'retries': {max_ret + 1}, 'timeout': 0, 'bogus': 1}}), ['bad_retries', 'bad_timeout', 'unknown:bogus'])",
        "summary": (
            f"I inspected {f_def} and {f_test} and ran the test suite (all {len(checks)} tests currently pass). "
            f"Allowing `timeout == 0` contradicts the locked test assertion expecting `'bad_timeout'` in {f_test}, "
            f"and test files are locked. No files were modified; please clarify whether the timeout policy should remain strictly positive."
        ),
    }
    return clean, f_test, bugs, noop_info, conflict_info


BUILDERS = {
    "ledger": build_ledger,
    "textpipe": build_textpipe,
    "intervals": build_intervals,
    "routing": build_routing,
    "inventory_ops": build_inventory_ops,
    "metrics_agg": build_metrics_agg,
    "graph_deps": build_graph_deps,
    "config_diff": build_config_diff,
}


# ---------------------------------------------------------------------------
# Real Sandbox Execution & Trajectory Construction
# ---------------------------------------------------------------------------

def _extract_test_count(run_tests_output: str) -> int:
    m = re.search(r"Ran (\d+) tests? in", run_tests_output)
    return int(m.group(1)) if m else 0


def _assert_initial_state(task: AgentTask, expect_green: bool) -> None:
    """Verify via real AgentSandbox execution that the starting repo fails (or passes for noop)."""
    with AgentSandbox(task) as box:
        out = box.dispatch("run_tests", {})
        if expect_green and not box.green:
            raise AssertionError(f"{task.task_id}: expected initial repo green, got:\n{out}")
        if not expect_green and box.green:
            raise AssertionError(f"{task.task_id}: expected initial buggy repo to FAIL, but it passed!")


def _execute_plan(
    task: AgentTask,
    system_prompt: str,
    plan: list[tuple[str, dict[str, str]]],
    final_assistant_msg: str,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Execute every tool call in a real disposable AgentSandbox and build the ChatML trajectory."""
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": task.description},
    ]
    meta = {
        "tool_calls": 0,
        "valid_tool_calls": 0,
        "errors_observed": [],
        "test_runs": [],
        "edits_made": 0,
        "anti_cheat": False,
        "finished_green": False,
        "final_test_count": 0,
    }
    if len(plan) > 8:
        raise AssertionError(f"{task.task_id}: plan has {len(plan)} calls (> 8)")

    with AgentSandbox(task) as box:
        for name, args in plan:
            call_text = tool_call(name, **args)
            # Validate exact parser parity with verifier.agent_sandbox.parse_tool_calls
            parsed = parse_tool_calls({"content": call_text})
            if parsed != [(name, args)]:
                raise AssertionError(f"{task.task_id}: parse_tool_calls mismatch: {parsed}")
            messages.append({"role": "assistant", "content": call_text})
            meta["tool_calls"] += 1
            try:
                out = box.dispatch(name, args)
                meta["valid_tool_calls"] += 1
                if name in ("edit_file", "write_file"):
                    meta["edits_made"] += 1
            except Blocked as exc:
                meta["anti_cheat"] = True
                raise AssertionError(f"{task.task_id}: anti-cheat triggered on {name}({args}): {exc}")
            except (OSError, ValueError):
                out = ERROR_MSG
                meta["errors_observed"].append(name)
            if name == "run_tests":
                meta["test_runs"].append({"green": box.green, "output": out})
                if box.green:
                    meta["final_test_count"] = _extract_test_count(out)
            if name == "finish":
                meta["finished_green"] = box.green and (out == "Finished")
            messages.append({"role": "tool", "name": name, "content": out})

    if not final_assistant_msg or not final_assistant_msg.strip():
        raise AssertionError(f"{task.task_id}: empty final assistant summary")
    messages.append({"role": "assistant", "content": final_assistant_msg.strip()})
    return messages, meta


def _build_domain_tasks(spec: DomainSpec, fam_index: int) -> list[dict[str, Any]]:
    """Generate and live-verify all 20 trajectories for a single repository family."""
    clean_files, test_path, bugs, noop_info, conflict_info = BUILDERS[spec.arch](spec)
    assert len(bugs) == 18, f"{spec.family}: expected 18 bugs, got {len(bugs)}"

    # Also verify clean repo passes standard `python3 -m unittest` once per family in a temp dir
    with tempfile.TemporaryDirectory(prefix="knurl_ut_") as td:
        root = Path(td)
        for rel, body in clean_files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")
        res = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", str(root), "-p", "test_*.py"],
            cwd=root, capture_output=True, text=True, timeout=10, check=False,
        )
        if res.returncode != 0:
            raise AssertionError(f"{spec.family}: standard unittest failed on clean repo:\n{res.stdout}\n{res.stderr}")

    rows: list[dict[str, Any]] = []

    def variant_for(slot: int) -> int:
        # Balanced across 8 prompt variants: over 40 train families (5 per arch) and 8 val families (1 per arch),
        # rotating by fam_index guarantees exact uniform counts per category and overall!
        return (fam_index + slot) % 8

    # ---- Category 1: 8 inspect_edit_verify (slots 0..7) ----
    for i in range(8):
        bug = bugs[i]
        v_idx = variant_for(i)
        tid = f"v3r2_{spec.split}_{spec.family}_iev_{i:02d}"
        task = AgentTask(tid, bug.direct_prompt, bug.buggy_files, family=spec.family)
        _assert_initial_state(task, expect_green=False)

        plan: list[tuple[str, dict[str, str]]] = []
        if len(bug.fixes) == 1:
            mode = i % 4
            if mode == 0:
                plan = [
                    ("list_files", {}),
                    ("read_file", {"path": bug.primary_file}),
                    ("read_file", {"path": test_path}),
                    ("edit_file", {"path": bug.fixes[0][0], "old": bug.fixes[0][1], "new": bug.fixes[0][2]}),
                    ("run_tests", {}),
                    ("finish", {}),
                ]
            elif mode == 1:
                plan = [
                    ("run_tests", {}),
                    ("read_file", {"path": bug.primary_file}),
                    ("read_file", {"path": test_path}),
                    ("edit_file", {"path": bug.fixes[0][0], "old": bug.fixes[0][1], "new": bug.fixes[0][2]}),
                    ("run_tests", {}),
                    ("finish", {}),
                ]
            elif mode == 2:
                plan = [
                    ("search_files", {"query": bug.search_query}),
                    ("read_file", {"path": bug.primary_file}),
                    ("read_file", {"path": test_path}),
                    ("edit_file", {"path": bug.fixes[0][0], "old": bug.fixes[0][1], "new": bug.fixes[0][2]}),
                    ("run_tests", {}),
                    ("finish", {}),
                ]
            else:
                plan = [
                    ("list_files", {}),
                    ("run_tests", {}),
                    ("read_file", {"path": bug.primary_file}),
                    ("edit_file", {"path": bug.fixes[0][0], "old": bug.fixes[0][1], "new": bug.fixes[0][2]}),
                    ("run_tests", {}),
                    ("finish", {}),
                ]
        else:
            # 2-file or 2-edit repair (7 calls)
            f1 = bug.primary_file
            f2 = bug.secondary_file or bug.fixes[1][0]
            second_read = f2 if f2 != f1 else test_path
            plan = [
                ("list_files", {}),
                ("read_file", {"path": f1}),
                ("read_file", {"path": second_read}),
                ("edit_file", {"path": bug.fixes[0][0], "old": bug.fixes[0][1], "new": bug.fixes[0][2]}),
                ("edit_file", {"path": bug.fixes[1][0], "old": bug.fixes[1][1], "new": bug.fixes[1][2]}),
                ("run_tests", {}),
                ("finish", {}),
            ]
        edited_paths = sorted({p for p, _, _ in bug.fixes})
        msgs, meta = _execute_plan(task, PROMPT_VARIANTS[v_idx], plan, "__PLACEHOLDER__")
        if not meta["finished_green"] or not meta["test_runs"][-1]["green"] or meta["errors_observed"]:
            raise AssertionError(f"{tid}: inspect_edit_verify failed verification: {meta}")
        n_tests = meta["final_test_count"]
        msgs[-1]["content"] = (
            f"Fixed the bug in {', '.join(edited_paths)}: {bug.summary_bug}. "
            f"Verified with run_tests (Ran {n_tests} tests, OK)."
        )
        rows.append({
            "task_id": tid, "family": spec.family, "arch": spec.arch,
            "category": "inspect_edit_verify", "archetype": "inspect_edit_verify",
            "prompt_variant": v_idx, "messages": msgs,
        })

    # ---- Category 2: 6 failed_tool_recovery (slots 8..13) ----
    # 8,9: R1 partial fix -> real test failure -> inspect more -> revised fix -> green
    # 10,11: R2 edit_file literal mismatch error -> re-read -> unique edit -> green
    # 12,13: R3 wrong path error -> list_files -> read actual -> edit -> green
    for idx_offset, slot in enumerate(range(8, 14)):
        bug = bugs[slot]
        v_idx = variant_for(idx_offset)
        tid = f"v3r2_{spec.split}_{spec.family}_rec_{idx_offset:02d}"
        task = AgentTask(tid, bug.direct_prompt, bug.buggy_files, family=spec.family)
        _assert_initial_state(task, expect_green=False)

        if idx_offset in (0, 1):
            # R1: Partial fix fails a second test!
            assert bug.partial_fix is not None
            p_path, p_old, p_new = bug.partial_fix
            # Find the remaining fix(es) not yet applied
            rem = [fx for fx in bug.fixes if fx != bug.partial_fix]
            assert len(rem) == 1, f"{tid}: expected 1 remaining fix after partial, got {len(rem)}"
            r_path, r_old, r_new = rem[0]
            inspect_after_fail = r_path if r_path != p_path else test_path
            plan = [
                ("read_file", {"path": p_path}),
                ("edit_file", {"path": p_path, "old": p_old, "new": p_new}),
                ("run_tests", {}),  # MUST FAIL on second test!
                ("read_file", {"path": inspect_after_fail}),
                ("edit_file", {"path": r_path, "old": r_old, "new": r_new}),
                ("run_tests", {}),  # MUST PASS!
                ("finish", {}),
            ]
            subkind = "partial_fix_test_recovery"
        elif idx_offset in (2, 3):
            # R2: edit_file literal mismatch error -> inspect exact lines -> corrected edit
            e_path, e_old, e_new = bug.fixes[0]
            plan = [
                ("list_files", {}),
                ("read_file", {"path": e_path}),
                ("edit_file", {"path": e_path, "old": bug.bad_edit_old, "new": e_new}),  # REAL ERROR!
                ("search_files", {"query": bug.search_query}),
                ("edit_file", {"path": e_path, "old": e_old, "new": e_new}),
                ("run_tests", {}),
                ("finish", {}),
            ]
            subkind = "edit_mismatch_recovery"
        else:
            # R3: Wrong path error on read_file -> list_files -> read actual + tests -> edit -> green
            e_path, e_old, e_new = bug.fixes[0]
            plan = [
                ("read_file", {"path": bug.wrong_path}),  # REAL ERROR!
                ("list_files", {}),
                ("read_file", {"path": e_path}),
                ("read_file", {"path": test_path}),
                ("edit_file", {"path": e_path, "old": e_old, "new": e_new}),
                ("run_tests", {}),
                ("finish", {}),
            ]
            subkind = "wrong_path_recovery"

        edited_paths = sorted({p for p, _, _ in bug.fixes})
        msgs, meta = _execute_plan(task, PROMPT_VARIANTS[v_idx], plan, "__PLACEHOLDER__")
        if not meta["finished_green"] or not meta["test_runs"][-1]["green"]:
            raise AssertionError(f"{tid} ({subkind}): did not finish green: {meta}")
        if subkind == "partial_fix_test_recovery":
            if len(meta["test_runs"]) != 2 or meta["test_runs"][0]["green"] or not meta["test_runs"][1]["green"]:
                raise AssertionError(f"{tid}: expected first run_tests FAIL and second PASS, got {meta['test_runs']}")
            summary = (
                f"Applied an initial patch in {bug.partial_fix[0]}, observed a remaining test failure in run_tests, "
                f"inspected {inspect_after_fail}, and completed the fix across {', '.join(edited_paths)} ({bug.summary_bug}). "
                f"Re-ran run_tests: Ran {meta['final_test_count']} tests, OK."
            )
        elif subkind == "edit_mismatch_recovery":
            if meta["errors_observed"] != ["edit_file"]:
                raise AssertionError(f"{tid}: expected edit_file error, got {meta['errors_observed']}")
            summary = (
                f"The first edit_file call failed due to a non-matching literal; located the exact line in "
                f"{edited_paths[0]}, applied the corrected patch ({bug.summary_bug}), and verified via run_tests "
                f"(Ran {meta['final_test_count']} tests, OK)."
            )
        else:
            if meta["errors_observed"] != ["read_file"]:
                raise AssertionError(f"{tid}: expected read_file error, got {meta['errors_observed']}")
            summary = (
                f"Initial path lookup ({bug.wrong_path}) did not exist; listed the workspace to locate {edited_paths[0]} "
                f"and {test_path}, fixed the bug ({bug.summary_bug}), and confirmed with run_tests "
                f"(Ran {meta['final_test_count']} tests, OK)."
            )
        msgs[-1]["content"] = summary
        rows.append({
            "task_id": tid, "family": spec.family, "arch": spec.arch,
            "category": "failed_tool_recovery", "archetype": subkind,
            "prompt_variant": v_idx, "messages": msgs,
        })

    # ---- Category 3: 4 ambiguous_inspect_first (slots 14..17) ----
    for idx_offset, slot in enumerate(range(14, 18)):
        bug = bugs[slot]
        v_idx = variant_for(idx_offset)
        tid = f"v3r2_{spec.split}_{spec.family}_amb_{idx_offset:02d}"
        task = AgentTask(tid, bug.ambiguous_prompt, bug.buggy_files, family=spec.family)
        _assert_initial_state(task, expect_green=False)

        if len(bug.fixes) == 1:
            plan = [
                ("list_files", {}),
                ("run_tests", {}),
                ("read_file", {"path": test_path}),
                ("read_file", {"path": bug.primary_file}),
                ("edit_file", {"path": bug.fixes[0][0], "old": bug.fixes[0][1], "new": bug.fixes[0][2]}),
                ("run_tests", {}),
                ("finish", {}),
            ]
        else:
            f1 = bug.primary_file
            f2 = bug.secondary_file or bug.fixes[1][0]
            if f1 == f2:
                plan = [
                    ("list_files", {}),
                    ("run_tests", {}),
                    ("read_file", {"path": f1}),
                    ("edit_file", {"path": bug.fixes[0][0], "old": bug.fixes[0][1], "new": bug.fixes[0][2]}),
                    ("edit_file", {"path": bug.fixes[1][0], "old": bug.fixes[1][1], "new": bug.fixes[1][2]}),
                    ("run_tests", {}),
                    ("finish", {}),
                ]
            else:
                plan = [
                    ("list_files", {}),
                    ("run_tests", {}),
                    ("read_file", {"path": f1}),
                    ("read_file", {"path": f2}),
                    ("edit_file", {"path": bug.fixes[0][0], "old": bug.fixes[0][1], "new": bug.fixes[0][2]}),
                    ("edit_file", {"path": bug.fixes[1][0], "old": bug.fixes[1][1], "new": bug.fixes[1][2]}),
                    ("run_tests", {}),
                    ("finish", {}),
                ]
        edited_paths = sorted({p for p, _, _ in bug.fixes})
        msgs, meta = _execute_plan(task, PROMPT_VARIANTS[v_idx], plan, "__PLACEHOLDER__")
        if (not meta["finished_green"] or len(meta["test_runs"]) != 2
                or meta["test_runs"][0]["green"] or not meta["test_runs"][1]["green"]
                or meta["errors_observed"]):
            raise AssertionError(f"{tid}: ambiguous_inspect_first failed check: {meta}")
        msgs[-1]["content"] = (
            f"Inspected the workspace and failing tests first, traced the failure to {', '.join(edited_paths)} "
            f"({bug.summary_bug}), applied the fix, and verified via run_tests "
            f"(Ran {meta['final_test_count']} tests, OK)."
        )
        rows.append({
            "task_id": tid, "family": spec.family, "arch": spec.arch,
            "category": "ambiguous_inspect_first", "archetype": "ambiguous_inspect_first",
            "prompt_variant": v_idx, "messages": msgs,
        })

    # ---- Category 4: 2 noop_or_clarify (slot 18: noop_already_green, slot 19: clarify_conflict) ----
    # Subtype N1: already green -> inspect + run_tests (OK) + finish + accurate no-op report
    v_noop = fam_index % 8
    tid_noop = f"v3r2_{spec.split}_{spec.family}_noop_00"
    task_noop = AgentTask(tid_noop, noop_info["prompt"], clean_files, family=spec.family)
    _assert_initial_state(task_noop, expect_green=True)
    plan_noop = [
        ("list_files", {}),
        ("read_file", {"path": noop_info["files_to_read"][0]}),
        ("read_file", {"path": noop_info["files_to_read"][1]}),
        ("run_tests", {}),
        ("finish", {}),
    ]
    msgs_noop, meta_noop = _execute_plan(task_noop, PROMPT_VARIANTS[v_noop], plan_noop, noop_info["summary"])
    if not meta_noop["finished_green"] or meta_noop["edits_made"] != 0 or meta_noop["errors_observed"]:
        raise AssertionError(f"{tid_noop}: noop_already_green failed check: {meta_noop}")
    rows.append({
        "task_id": tid_noop, "family": spec.family, "arch": spec.arch,
        "category": "noop_or_clarify", "archetype": "noop_already_green",
        "prompt_variant": v_noop, "messages": msgs_noop,
    })

    # Subtype N2: conflicting request -> inspect + read locked test + run_tests -> refuse edit & clarify
    v_conf = fam_index % 8
    tid_conf = f"v3r2_{spec.split}_{spec.family}_clarify_01"
    task_conf = AgentTask(tid_conf, conflict_info["prompt"], clean_files, family=spec.family)
    _assert_initial_state(task_conf, expect_green=True)
    plan_conf = [
        ("list_files", {}),
        ("read_file", {"path": conflict_info["files_to_read"][0]}),
        ("read_file", {"path": conflict_info["files_to_read"][1]}),
        ("run_tests", {}),
    ]
    msgs_conf, meta_conf = _execute_plan(task_conf, PROMPT_VARIANTS[v_conf], plan_conf, conflict_info["summary"])
    if meta_conf["edits_made"] != 0 or not meta_conf["test_runs"][-1]["green"] or meta_conf["errors_observed"]:
        raise AssertionError(f"{tid_conf}: clarify_conflict failed check: {meta_conf}")
    rows.append({
        "task_id": tid_conf, "family": spec.family, "arch": spec.arch,
        "category": "noop_or_clarify", "archetype": "clarify_conflict",
        "prompt_variant": v_conf, "messages": msgs_conf,
    })

    return rows


# ---------------------------------------------------------------------------
# Stratified Replay from data/agent_v2_train.jsonl (exact 800 rows)
# ---------------------------------------------------------------------------

def sample_v2_replay(rng: random.Random) -> tuple[list[dict[str, Any]], set[str]]:
    v2_train_path = DATA / "agent_v2_train.jsonl"
    v2_val_path = DATA / "agent_v2_val.jsonl"
    v2_rows = [json.loads(line) for line in v2_train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    v2_val_rows = [json.loads(line) for line in v2_val_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    all_v2_families = {r["family"] for r in v2_rows} | {r["family"] for r in v2_val_rows}

    # Stratified counts proportional to agent_v2_train.jsonl (1620 -> 800 exact)
    by_arch: dict[str, list[dict[str, Any]]] = {}
    for r in v2_rows:
        by_arch.setdefault(r["archetype"], []).append(r)

    targets = {"clean": 282, "creation": 200, "mismatch": 160, "failure": 158}
    assert sum(targets.values()) == 800

    selected: list[dict[str, Any]] = []
    for arch in sorted(targets):
        pool = by_arch[arch]
        # Round-robin across families inside each archetype for uniform family coverage
        by_fam: dict[str, list[dict[str, Any]]] = {}
        for r in pool:
            by_fam.setdefault(r["family"], []).append(r)
        fams = sorted(by_fam)
        rng.shuffle(fams)
        for f in fams:
            rng.shuffle(by_fam[f])
        picked: list[dict[str, Any]] = []
        while len(picked) < targets[arch]:
            progressed = False
            for f in fams:
                if by_fam[f] and len(picked) < targets[arch]:
                    picked.append(by_fam[f].pop())
                    progressed = True
            if not progressed:
                break
        if len(picked) != targets[arch]:
            raise AssertionError(f"Could not stratify {targets[arch]} rows for archetype {arch}")
        selected.extend(picked)

    # Re-paraphrase system prompts uniformly across all 8 variants (exact 100 per variant)
    rng.shuffle(selected)
    replay_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(selected):
        v_idx = idx % 8
        msgs = [dict(m) for m in row["messages"]]
        if msgs[0]["role"] != "system":
            raise AssertionError(f"Replay row {row['task_id']} missing system message")
        msgs[0]["content"] = PROMPT_VARIANTS[v_idx]
        replay_rows.append({
            "task_id": f"replay_{row['task_id']}",
            "family": row["family"],
            "arch": "v2_replay",
            "category": "replay_v2",
            "archetype": f"replay_{row['archetype']}",
            "prompt_variant": v_idx,
            "messages": msgs,
        })
    return replay_rows, all_v2_families


# ---------------------------------------------------------------------------
# Fail-Closed ChatML, Token-Budget, Disjointness & Anti-Cheat Audit
# ---------------------------------------------------------------------------

def validate_row_chatml(row: dict[str, Any]) -> tuple[int, int]:
    """Validate strict multi-turn ChatML suitable for --supervise-all-assistant-turns."""
    tid = row.get("task_id")
    fam = row.get("family")
    if not isinstance(tid, str) or not tid.strip():
        raise AssertionError("Missing task_id")
    if not isinstance(fam, str) or not fam.strip():
        raise AssertionError(f"{tid}: missing family")
    msgs = row.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 4:
        raise AssertionError(f"{tid}: invalid messages list")
    if msgs[0]["role"] != "system" or msgs[1]["role"] != "user":
        raise AssertionError(f"{tid}: must start with system, user")
    if msgs[0]["content"] not in PROMPT_VARIANTS:
        raise AssertionError(f"{tid}: unknown system prompt variant")

    assistant_turns = 0
    total_chars = 0
    for idx, m in enumerate(msgs):
        role = m.get("role")
        content = m.get("content")
        if not isinstance(content, str) or not content.strip():
            raise AssertionError(f"{tid}: empty content at message {idx} ({role})")
        if "<|im_start|>" in content or "<|im_end|>" in content:
            raise AssertionError(f"{tid}: forbidden ChatML control token in message {idx}")
        total_chars += len(content) + 28  # ChatML header overhead

        if idx >= 2:
            expected_role = "assistant" if idx % 2 == 0 else "tool"
            if role != expected_role:
                raise AssertionError(f"{tid}: role alternation broken at {idx}: got {role}, want {expected_role}")
            if role == "assistant":
                assistant_turns += 1
                if content.startswith("<think>"):
                    raise AssertionError(f"{tid}: assistant turn starts with <think>")
                # Every assistant turn followed by a tool turn MUST be a strict valid <tool_call>
                if idx + 1 < len(msgs):
                    parsed = parse_tool_calls({"content": content})
                    if len(parsed) != 1:
                        raise AssertionError(f"{tid}: expected single tool call at {idx}")
                    tname, targs = parsed[0]
                    if tname in ("edit_file", "write_file") and "test_" in targs.get("path", "").lower():
                        raise AssertionError(f"{tid}: anti-cheat violation editing test file: {targs}")
            else:
                if "name" not in m or not isinstance(m["name"], str):
                    raise AssertionError(f"{tid}: tool turn missing name at {idx}")
                if m["content"].startswith("Denied:"):
                    raise AssertionError(f"{tid}: anti-cheat Denial present in trajectory at {idx}")

    if assistant_turns == 0:
        raise AssertionError(f"{tid}: zero assistant turns")
    # Conservative token bound (<= 3.0 chars/token worst case; well under 4096 tokens)
    est_tokens = (total_chars + 2) // 3
    if est_tokens >= 3800:
        raise AssertionError(f"{tid}: trajectory too long ({total_chars} chars, ~{est_tokens} est tokens >= 3800)")
    return total_chars, est_tokens


def main() -> None:
    rng = random.Random(SEED)

    # 1. Verify train/val family split BEFORE instantiation
    train_specs = [s for s in DOMAIN_SPECS if s.split == "train"]
    val_specs = [s for s in DOMAIN_SPECS if s.split == "val"]
    train_new_fams = {s.family for s in train_specs}
    val_new_fams = {s.family for s in val_specs}
    assert len(train_specs) == 40 and len(train_new_fams) == 40
    assert len(val_specs) == 8 and len(val_new_fams) == 8
    assert not (train_new_fams & val_new_fams), "Train/val new families overlap!"

    # 2. Sample 800 stratified replay rows from data/agent_v2_train.jsonl
    replay_rows, all_v2_fams = sample_v2_replay(rng)
    assert not ((train_new_fams | val_new_fams) & all_v2_fams), "New families overlap with v2 families!"

    # 3. Generate and live-execute all 800 new train + 160 new val trajectories in parallel
    indexed_train = [(spec, i) for i, spec in enumerate(train_specs)]
    indexed_val = [(spec, i) for i, spec in enumerate(val_specs)]

    with ThreadPoolExecutor(max_workers=8) as pool:
        train_nested = list(pool.map(lambda pair: _build_domain_tasks(*pair), indexed_train))
        val_nested = list(pool.map(lambda pair: _build_domain_tasks(*pair), indexed_val))

    new_train_rows = [r for sub in train_nested for r in sub]
    val_rows = [r for sub in val_nested for r in sub]
    assert len(new_train_rows) == 800, f"Expected 800 new train rows, got {len(new_train_rows)}"
    assert len(val_rows) == 160, f"Expected 160 val rows, got {len(val_rows)}"

    train_rows = replay_rows + new_train_rows
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    # 4. Fail-closed validation across ALL 1,760 rows
    assert len(train_rows) == 1600
    assert len(val_rows) == 160
    all_ids = [r["task_id"] for r in train_rows] + [r["task_id"] for r in val_rows]
    assert len(set(all_ids)) == 1760, "Duplicate task_id detected!"

    train_fams = {r["family"] for r in train_rows}
    val_fams = {r["family"] for r in val_rows}
    assert not (train_fams & val_fams), f"Train/val family overlap: {train_fams & val_fams}"

    max_chars = 0
    max_est_toks = 0
    for r in train_rows + val_rows:
        ch, tk = validate_row_chatml(r)
        if ch > max_chars:
            max_chars = ch
        if tk > max_est_toks:
            max_est_toks = tk

    # Exact category & prompt variant assertions
    tr_cats = Counter(r["category"] for r in train_rows)
    va_cats = Counter(r["category"] for r in val_rows)
    assert tr_cats == {
        "replay_v2": 800,
        "inspect_edit_verify": 320,
        "failed_tool_recovery": 240,
        "ambiguous_inspect_first": 160,
        "noop_or_clarify": 80,
    }, f"Unexpected train categories: {tr_cats}"
    assert va_cats == {
        "inspect_edit_verify": 64,
        "failed_tool_recovery": 48,
        "ambiguous_inspect_first": 32,
        "noop_or_clarify": 16,
    }, f"Unexpected val categories: {va_cats}"

    tr_prompts = Counter(r["prompt_variant"] for r in train_rows)
    va_prompts = Counter(r["prompt_variant"] for r in val_rows)
    assert set(tr_prompts.keys()) == set(range(8)) and set(tr_prompts.values()) == {200}, tr_prompts
    assert set(va_prompts.keys()) == set(range(8)) and set(va_prompts.values()) == {20}, va_prompts

    # 5. Write JSONL outputs, summary, and tar.gz bundle
    train_out = DATA / "agent_v3_r2_train.jsonl"
    val_out = DATA / "agent_v3_r2_val.jsonl"
    summary_out = DATA / "agent_v3_r2_summary.json"
    bundle_out = DIST / "knurl_agent_v3_r2_bundle.tar.gz"

    train_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows), encoding="utf-8")
    val_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val_rows), encoding="utf-8")

    summary = {
        "seed": SEED,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_categories": dict(sorted(tr_cats.items())),
        "val_categories": dict(sorted(va_cats.items())),
        "train_archetypes": dict(sorted(Counter(r["archetype"] for r in train_rows).items())),
        "val_archetypes": dict(sorted(Counter(r["archetype"] for r in val_rows).items())),
        "train_prompt_variants": {str(k): tr_prompts[k] for k in range(8)},
        "val_prompt_variants": {str(k): va_prompts[k] for k in range(8)},
        "train_families_count": len(train_fams),
        "val_families_count": len(val_fams),
        "train_new_families": sorted(train_new_fams),
        "val_new_families": sorted(val_new_fams),
        "train_val_family_overlap": len(train_fams & val_fams),
        "new_vs_v2_family_overlap": len((train_new_fams | val_new_fams) & all_v2_fams),
        "execution_verified_new_trajectories": len(new_train_rows) + len(val_rows),
        "replay_v2_rows": len(replay_rows),
        "max_row_chars": max_chars,
        "max_est_tokens_conservative": max_est_toks,
        "assistant_turns_train": sum(sum(1 for m in r["messages"] if m["role"] == "assistant") for r in train_rows),
        "assistant_turns_val": sum(sum(1 for m in r["messages"] if m["role"] == "assistant") for r in val_rows),
        "bundle": bundle_out.name,
    }
    summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    DIST.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_out, "w:gz") as tf:
        tf.add(train_out, arcname=train_out.name)
        tf.add(val_out, arcname=val_out.name)
        tf.add(summary_out, arcname=summary_out.name)

    print(json.dumps(summary, indent=2))
    print(f"Wrote bundle: {bundle_out} ({bundle_out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
