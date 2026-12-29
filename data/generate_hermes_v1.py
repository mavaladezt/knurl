#!/usr/bin/env python3
"""Generate clean-room Hermes Agent v1 dataset, bundle, and held-out eval split.

Outputs:
  - data/hermes_v1_train.jsonl
  - data/hermes_v1_val.jsonl
  - data/eval_hermes_v1.jsonl         (100% disjoint held-out families!)
  - data/hermes_v1_summary.json
  - dist/knurl_hermes_v1_bundle.tar.gz (train & val JSONL only — NEVER eval!)

Strict anti-leakage guarantees:
  - 54 brand-new repository families across 9 architectures, partitioned BEFORE
    instantiation into 36 train / 9 val / 9 held-out eval.
  - Zero family overlap with data/eval_agent_v1.jsonl.
  - Every trajectory is executed end-to-end inside verifier.hermes_sandbox.HermesSandbox.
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
from verifier.hermes_sandbox import (
    HERMES_SYSTEM,
    HERMES_TOOLS,
    GuardViolation,
    HermesSandbox,
    HermesTask,
)

SEED = 20261224
TOOLS_JSON = json.dumps(HERMES_TOOLS, separators=(",", ":"))

PROMPT_VARIANTS: list[str] = [
    HERMES_SYSTEM,
    (
        "Hermes coding session (max 10 tool calls). Send one "
        '<tool_call>{"name":"...", "arguments":{}}</tool_call> per action turn. '
        "Prefer read_file, search_files, patch, and write_file over shell file commands. "
        "Always call read_file before write_file on existing files; use patch for targeted edits. "
        "Locked test files are read-only. Source files must use pure Python functions, simple "
        "constants, and explicit local from-module imports only (no external imports, classes, "
        'decorators, reflection, or I/O). Verify with terminal(command="python3 -m unittest") '
        "and end with a concise plain-text summary (no tool call) once verified or if no edit is warranted.\n"
        + TOOLS_JSON
    ),
    (
        "Act as Hermes Agent repairing a pure-Python codebase (budget: 10 tool calls). "
        'Format each tool invocation as <tool_call>{"name":"...", "arguments":{}}</tool_call>. '
        "Use native file tools (read_file, search_files, patch, write_file) instead of cat/grep/sed/ls. "
        "Read an existing file before calling write_file; use unique-match patch for surgical changes. "
        "Never modify locked test_*.py files. Restrict source code to pure Python functions, constants, "
        'and local from-module imports. Run terminal(command="python3 -m unittest") to confirm passing '
        "tests, then reply in plain text summarizing the verified result.\n"
        + TOOLS_JSON
    ),
    (
        "You are operating Hermes Agent on a local Python repo with a 10-call tool limit. "
        'Issue a single <tool_call>{"name":"...", "arguments":{}}</tool_call> per tool step. '
        "Inspect with read_file/search_files/execute_code, edit with patch or read-then-write write_file, "
        'and run tests via terminal(command="python3 -m unittest"). Test suites are locked. '
        "Keep modules to pure Python functions, simple constants, and local from-module imports (no stdlib, "
        "classes, decorators, reflection, or I/O). Finish with a short plain-text summary once green "
        "(or explain clearly without destructive edits if already passing or conflicting with locked tests).\n"
        + TOOLS_JSON
    ),
    (
        "Hermes Agent workflow (<=10 tool calls): inspect files via read_file/search_files, "
        "apply targeted edits with patch or full updates with read_file -> write_file, and verify "
        'using terminal(command="python3 -m unittest"). One <tool_call>{"name":"...", "arguments":{}}</tool_call> '
        "per tool turn. Do not touch locked tests or run shell file commands in terminal. Keep code pure "
        "Python functions/constants/local imports only. When finished, output a concise plain-text summary.\n"
        + TOOLS_JSON
    ),
    (
        "Complete this Python repository task using Hermes Agent tools (at most 10 calls). "
        'Each tool turn emits one <tool_call>{"name":"...", "arguments":{}}</tool_call>. '
        "Use read_file before write_file on existing files; prefer patch for localized edits; avoid "
        "shell file utilities in terminal. Locked test files must remain untouched. Only pure Python "
        "functions, module constants, and explicit local from-module imports are allowed. Confirm with "
        'terminal(command="python3 -m unittest") and conclude with a plain-text explanation.\n'
        + TOOLS_JSON
    ),
    (
        "Debugging protocol for Hermes Agent (limit 10 tool calls): emit one "
        '<tool_call>{"name":"...", "arguments":{}}</tool_call> per turn. Discover and inspect with '
        "read_file, search_files, or execute_code; fix via patch or read-before-write write_file; "
        'verify with terminal(command="python3 -m unittest"). Never edit locked tests. Use pure Python '
        "functions, constants, and local from-module imports only. Reply in plain text once verified "
        "or when reporting an already-green suite or spec conflict.\n"
        + TOOLS_JSON
    ),
    (
        "You are Hermes Agent. Fix the pure-Python project within 10 tool calls, outputting one "
        '<tool_call>{"name":"...", "arguments":{}}</tool_call> per tool turn. Use read_file/search_files/'
        "patch/write_file instead of shell cat/ls/grep/sed. Existing files require read_file prior to "
        "write_file. Locked tests cannot be modified. Stick to pure Python functions, simple constants, "
        'and local from-module imports. Verify with terminal(command="python3 -m unittest") and finish '
        "with a brief plain-text summary.\n"
        + TOOLS_JSON
    ),
]


def tc(name: str, **arguments: Any) -> str:
    return f"<tool_call>{json.dumps({'name': name, 'arguments': arguments})}</tool_call>"


@dataclass
class HermesBug:
    bug_id: str
    buggy_files: dict[str, str]
    fixes: list[tuple[str, str, str]]  # (path, old_string, new_string)
    primary_file: str
    secondary_file: str | None
    search_symbol: str
    nonunique_old: str | None
    exec_snippet: str
    user_prompts: list[str]
    summary_fact: str
    prefer_write_file: bool = False


@dataclass
class DomainSpec:
    arch: str
    family: str
    split: str  # "train", "val", "eval"
    params: dict[str, Any]


# 54 brand-new families across 9 architectures: 36 train / 9 val / 9 eval
DOMAIN_SPECS: list[DomainSpec] = [
    # 1. billing_tiers
    DomainSpec("billing_tiers", "cloud_meter", "train", {"base": 100, "r1": 3, "r2": 7, "cap": 80, "tax": 8, "cred": 15}),
    DomainSpec("billing_tiers", "api_usage", "train", {"base": 120, "r1": 4, "r2": 9, "cap": 90, "tax": 5, "cred": 12}),
    DomainSpec("billing_tiers", "data_egress", "train", {"base": 80, "r1": 2, "r2": 6, "cap": 70, "tax": 10, "cred": 10}),
    DomainSpec("billing_tiers", "seat_plans", "train", {"base": 150, "r1": 5, "r2": 11, "cap": 110, "tax": 6, "cred": 20}),
    DomainSpec("billing_tiers", "sms_gateway", "val", {"base": 90, "r1": 3, "r2": 8, "cap": 75, "tax": 7, "cred": 14}),
    DomainSpec("billing_tiers", "compute_bill", "eval", {"base": 110, "r1": 4, "r2": 10, "cap": 85, "tax": 9, "cred": 16}),
    # 2. cache_policy
    DomainSpec("cache_policy", "edge_cache", "train", {"cap": 3, "ttl": 60, "warm": 2}),
    DomainSpec("cache_policy", "tile_store", "train", {"cap": 4, "ttl": 90, "warm": 2}),
    DomainSpec("cache_policy", "query_memo", "train", {"cap": 3, "ttl": 45, "warm": 3}),
    DomainSpec("cache_policy", "asset_pool", "train", {"cap": 4, "ttl": 120, "warm": 2}),
    DomainSpec("cache_policy", "frame_buf", "val", {"cap": 3, "ttl": 75, "warm": 2}),
    DomainSpec("cache_policy", "route_cache", "eval", {"cap": 4, "ttl": 50, "warm": 3}),
    # 3. cron_windows
    DomainSpec("cron_windows", "backup_sched", "train", {"q_start": 1, "q_end": 5, "step": 2, "max_h": 23}),
    DomainSpec("cron_windows", "sync_timer", "train", {"q_start": 2, "q_end": 6, "step": 3, "max_h": 23}),
    DomainSpec("cron_windows", "digest_jobs", "train", {"q_start": 0, "q_end": 4, "step": 2, "max_h": 23}),
    DomainSpec("cron_windows", "crawl_slots", "train", {"q_start": 3, "q_end": 7, "step": 4, "max_h": 23}),
    DomainSpec("cron_windows", "sweep_cron", "val", {"q_start": 1, "q_end": 4, "step": 3, "max_h": 23}),
    DomainSpec("cron_windows", "index_sched", "eval", {"q_start": 2, "q_end": 5, "step": 2, "max_h": 23}),
    # 4. diff_guard
    DomainSpec("diff_guard", "patch_check", "train", {"max_churn": 40, "max_files": 4, "ban": "lock"}),
    DomainSpec("diff_guard", "pr_linter", "train", {"max_churn": 50, "max_files": 3, "ban": "secret"}),
    DomainSpec("diff_guard", "merge_gate", "train", {"max_churn": 35, "max_files": 5, "ban": "vendor"}),
    DomainSpec("diff_guard", "commit_scan", "train", {"max_churn": 45, "max_files": 4, "ban": "frozen"}),
    DomainSpec("diff_guard", "change_audit", "val", {"max_churn": 30, "max_files": 3, "ban": "sealed"}),
    DomainSpec("diff_guard", "review_gate", "eval", {"max_churn": 55, "max_files": 4, "ban": "private"}),
    # 5. quota_limiter
    DomainSpec("quota_limiter", "token_bucket", "train", {"burst": 20, "refill": 5, "cost": 2}),
    DomainSpec("quota_limiter", "ingest_cap", "train", {"burst": 30, "refill": 6, "cost": 3}),
    DomainSpec("quota_limiter", "rpc_throttle", "train", {"burst": 25, "refill": 4, "cost": 2}),
    DomainSpec("quota_limiter", "mail_quota", "train", {"burst": 18, "refill": 3, "cost": 3}),
    DomainSpec("quota_limiter", "push_limiter", "val", {"burst": 24, "refill": 6, "cost": 2}),
    DomainSpec("quota_limiter", "burst_guard", "eval", {"burst": 28, "refill": 7, "cost": 4}),
    # 6. semver_solver
    DomainSpec("semver_solver", "crate_pin", "train", {"min_maj": 1, "pre_ok": False}),
    DomainSpec("semver_solver", "wheel_pick", "train", {"min_maj": 2, "pre_ok": False}),
    DomainSpec("semver_solver", "plugin_ver", "train", {"min_maj": 1, "pre_ok": False}),
    DomainSpec("semver_solver", "sdk_compat", "train", {"min_maj": 3, "pre_ok": False}),
    DomainSpec("semver_solver", "tool_matrix", "val", {"min_maj": 2, "pre_ok": False}),
    DomainSpec("semver_solver", "addon_solve", "eval", {"min_maj": 1, "pre_ok": False}),
    # 7. pipeline_dag
    DomainSpec("pipeline_dag", "ci_stages", "train", {"overhead": 2, "max_par": 2}),
    DomainSpec("pipeline_dag", "etl_steps", "train", {"overhead": 3, "max_par": 3}),
    DomainSpec("pipeline_dag", "ml_stages", "train", {"overhead": 1, "max_par": 2}),
    DomainSpec("pipeline_dag", "deploy_dag", "train", {"overhead": 4, "max_par": 3}),
    DomainSpec("pipeline_dag", "render_flow", "val", {"overhead": 2, "max_par": 3}),
    DomainSpec("pipeline_dag", "build_steps", "eval", {"overhead": 3, "max_par": 2}),
    # 8. alert_rules
    DomainSpec("alert_rules", "slo_watcher", "train", {"warn": 70, "crit": 90, "cool": 3, "min_run": 2}),
    DomainSpec("alert_rules", "disk_monitor", "train", {"warn": 75, "crit": 92, "cool": 2, "min_run": 2}),
    DomainSpec("alert_rules", "cpu_guard", "train", {"warn": 65, "crit": 85, "cool": 4, "min_run": 3}),
    DomainSpec("alert_rules", "heap_alarm", "train", {"warn": 80, "crit": 95, "cool": 3, "min_run": 2}),
    DomainSpec("alert_rules", "err_budget", "val", {"warn": 60, "crit": 80, "cool": 2, "min_run": 2}),
    DomainSpec("alert_rules", "lag_detector", "eval", {"warn": 72, "crit": 88, "cool": 3, "min_run": 2}),
    # 9. feature_flags
    DomainSpec("feature_flags", "canary_roll", "train", {"pct": 30, "mod": 100, "env": "prod"}),
    DomainSpec("feature_flags", "exp_cohort", "train", {"pct": 25, "mod": 100, "env": "stage"}),
    DomainSpec("feature_flags", "beta_toggle", "train", {"pct": 40, "mod": 100, "env": "prod"}),
    DomainSpec("feature_flags", "dark_launch", "train", {"pct": 20, "mod": 100, "env": "live"}),
    DomainSpec("feature_flags", "ring_gate", "val", {"pct": 35, "mod": 100, "env": "prod"}),
    DomainSpec("feature_flags", "gradual_flag", "eval", {"pct": 45, "mod": 100, "env": "prod"}),
]


def _rep(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"Expected unique match for {old!r}, got {text.count(old)}")
    return text.replace(old, new)


def _eval_fn(files: dict[str, str], mod: str, fn: str, *args: Any) -> Any:
    mods = load_functions(files)
    return mods[mod][fn](*args)


def _make_tests(imports: list[tuple[str, str]], checks: list[tuple[str, tuple[Any, ...], Any]]) -> str:
    lines = ["import unittest"]
    for mod, fn in imports:
        lines.append(f"from {mod} import {fn}")
    lines.extend(["", "class ContractTests(unittest.TestCase):", "    def test_behavior(self):"])
    for fn, args, want in checks:
        arg_s = ", ".join(repr(a) for a in args)
        lines.append(f"        self.assertEqual({fn}({arg_s}), {want!r})")
    return "\n".join(lines) + "\n"


def build_billing_tiers(spec: DomainSpec) -> tuple[dict[str, str], str, list[HermesBug]]:
    f = spec.family
    p = spec.params
    f_rates, f_inv, f_test = f"{f}/rates.py", f"{f}/invoice.py", f"test_{f}.py"
    rates = (
        f"BASE_UNITS = {p['base']}\n"
        f"TIER1_RATE = {p['r1']}\n"
        f"TIER2_RATE = {p['r2']}\n"
        f"CAP_AMOUNT = {p['cap']}\n"
        f"TAX_PCT = {p['tax']}\n"
        f"CREDIT_AMT = {p['cred']}\n\n"
        "def tier_cost(units):\n"
        "    if units <= 0:\n"
        "        return 0\n"
        "    if units <= BASE_UNITS:\n"
        "        return units * TIER1_RATE\n"
        "    return BASE_UNITS * TIER1_RATE + (units - BASE_UNITS) * TIER2_RATE\n\n"
        "def apply_cap(amount, capped):\n"
        "    if capped and amount > CAP_AMOUNT:\n"
        "        return CAP_AMOUNT\n"
        "    return amount\n"
    )
    inv = (
        f"from {f}.rates import CREDIT_AMT, TAX_PCT, apply_cap, tier_cost\n\n"
        "def net_subtotal(units, capped, has_credit):\n"
        "    raw = apply_cap(tier_cost(units), capped)\n"
        "    if has_credit:\n"
        "        raw = max(0, raw - CREDIT_AMT)\n"
        "    return raw\n\n"
        "def invoice_total(units, capped, has_credit):\n"
        "    sub = net_subtotal(units, capped, has_credit)\n"
        "    tax = (sub * TAX_PCT + 50) // 100\n"
        "    return sub + tax\n\n"
        "def batch_totals(items):\n"
        "    out = []\n"
        "    for units, capped, has_credit in items:\n"
        "        out.append(invoice_total(units, capped, has_credit))\n"
        "    return out\n"
    )
    clean = {f"{f}/__init__.py": "", f_rates: rates, f_inv: inv}
    m_r, m_i = f"{f}.rates", f"{f}.invoice"
    cases = [
        ("tier_cost", (0,), _eval_fn(clean, m_r, "tier_cost", 0)),
        ("tier_cost", (p["base"],), _eval_fn(clean, m_r, "tier_cost", p["base"])),
        ("tier_cost", (p["base"] + 15,), _eval_fn(clean, m_r, "tier_cost", p["base"] + 15)),
        ("net_subtotal", (5, False, True), _eval_fn(clean, m_i, "net_subtotal", 5, False, True)),
        ("invoice_total", (p["base"] + 20, True, False), _eval_fn(clean, m_i, "invoice_total", p["base"] + 20, True, False)),
        ("invoice_total", (p["base"] + 10, False, True), _eval_fn(clean, m_i, "invoice_total", p["base"] + 10, False, True)),
        ("batch_totals", ([(0, False, True), (30, False, False), (p["base"] + 25, True, True)],),
         _eval_fn(clean, m_i, "batch_totals", [(0, False, True), (30, False, False), (p["base"] + 25, True, True)])),
    ]
    clean[f_test] = _make_tests([(m_r, "tier_cost"), (m_i, "net_subtotal"), (m_i, "invoice_total"), (m_i, "batch_totals")], cases)

    bugs = [
        HermesBug(
            "tier_formula",
            {**clean, f_rates: _rep(rates, "return BASE_UNITS * TIER1_RATE + (units - BASE_UNITS) * TIER2_RATE",
                                    "return units * TIER2_RATE")},
            [(f_rates, "    return units * TIER2_RATE", "    return BASE_UNITS * TIER1_RATE + (units - BASE_UNITS) * TIER2_RATE")],
            f_rates, None, "tier_cost", None,
            f"from {m_r} import tier_cost\nprint(tier_cost({p['base'] + 15}))",
            [f"Fix the failing overage tier calculation in `{f}` so unit tests pass.",
             f"Tests in `{f_test}` are failing on tiered billing above BASE_UNITS. Inspect and repair."],
            f"Fixed marginal tier_cost calculation in {f_rates} so only units above BASE_UNITS use TIER2_RATE.",
        ),
        HermesBug(
            "credit_floor",
            {**clean, f_inv: _rep(inv, "raw = max(0, raw - CREDIT_AMT)", "raw = raw - CREDIT_AMT")},
            [(f_inv, "        raw = raw - CREDIT_AMT", "        raw = max(0, raw - CREDIT_AMT)")],
            f_inv, None, "net_subtotal", "return raw",
            f"from {m_i} import net_subtotal\nprint(net_subtotal(5, False, True))",
            [f"Small accounts with credits are producing negative subtotals in `{f}`. Please fix.",
             f"Debug and repair the failing credit floor check in `{f}`."],
            f"Clamped credited subtotals at 0 in {f_inv} via max(0, raw - CREDIT_AMT).",
        ),
        HermesBug(
            "cross_module_cap_tax",
            {**clean,
             f_rates: _rep(rates, "if capped and amount > CAP_AMOUNT:", "if capped and amount < CAP_AMOUNT:"),
             f_inv: _rep(inv, "tax = (sub * TAX_PCT + 50) // 100", "tax = (sub * TAX_PCT) // 100")},
            [(f_rates, "    if capped and amount < CAP_AMOUNT:", "    if capped and amount > CAP_AMOUNT:"),
             (f_inv, "    tax = (sub * TAX_PCT) // 100", "    tax = (sub * TAX_PCT + 50) // 100")],
            f_rates, f_inv, "TAX_PCT", None,
            f"from {m_i} import invoice_total\nprint(invoice_total({p['base'] + 20}, True, False))",
            [f"Both cap enforcement and tax rounding look off in `{f}`. Find and fix all issues.",
             f"Run the suite for `{f}`, diagnose every failing assertion across modules, and repair."],
            f"Fixed inverted cap check in {f_rates} and half-up tax rounding in {f_inv}.",
        ),
        HermesBug(
            "multi_in_invoice",
            {**clean,
             f_inv: _rep(_rep(inv, "raw = max(0, raw - CREDIT_AMT)", "raw = raw - CREDIT_AMT"),
                         "tax = (sub * TAX_PCT + 50) // 100", "tax = (sub * TAX_PCT) // 100")},
            [(f_inv, "        raw = raw - CREDIT_AMT", "        raw = max(0, raw - CREDIT_AMT)"),
             (f_inv, "    tax = (sub * TAX_PCT) // 100", "    tax = (sub * TAX_PCT + 50) // 100")],
            f_inv, None, "invoice_total", None,
            f"from {m_i} import batch_totals\nprint(batch_totals([(0, False, True), (30, False, False)]))",
            [f"Repair `{f_inv}` so both credit clamping and tax rounding match the locked tests.",
             f"Clean up the broken invoice calculations in `{f_inv}` and verify with unittest."],
            f"Restored credit non-negativity and half-up tax rounding in {f_inv}.",
            prefer_write_file=True,
        ),
    ]
    return clean, f_test, bugs


def build_cache_policy(spec: DomainSpec) -> tuple[dict[str, str], str, list[HermesBug]]:
    f = spec.family
    p = spec.params
    f_ev, f_st, f_test = f"{f}_evict.py", f"{f}_store.py", f"test_{f}.py"
    ev = (
        f"CAPACITY = {p['cap']}\n"
        f"TTL_SEC = {p['ttl']}\n"
        f"WARM_HITS = {p['warm']}\n\n"
        "def is_expired(age):\n"
        "    return age >= TTL_SEC\n\n"
        "def pick_victim(entries):\n"
        "    best = None\n"
        "    for key, hits, last_used in entries:\n"
        "        cand = (hits, last_used, key)\n"
        "        if best is None or cand < best:\n"
        "            best = cand\n"
        "    return None if best is None else best[2]\n"
    )
    st = (
        f"from {f}_evict import CAPACITY, WARM_HITS, is_expired, pick_victim\n\n"
        "def prune_expired(records):\n"
        "    return [r for r in records if not is_expired(r[3])]\n\n"
        "def insert_key(records, key, now):\n"
        "    live = prune_expired(records)\n"
        "    for idx, (k, hits, _, _) in enumerate(live):\n"
        "        if k == key:\n"
        "            live[idx] = (k, hits + 1, now, 0)\n"
        "            return live\n"
        "    if len(live) >= CAPACITY:\n"
        "        victim = pick_victim([(k, h, lu) for k, h, lu, _ in live])\n"
        "        live = [r for r in live if r[0] != victim]\n"
        "    live.append((key, 1, now, 0))\n"
        "    return live\n\n"
        "def warm_keys(records):\n"
        "    return sorted(k for k, hits, _, age in records if not is_expired(age) and hits >= WARM_HITS)\n"
    )
    clean = {f_ev: ev, f_st: st}
    m_e, m_s = f"{f}_evict", f"{f}_store"
    sample = [("a", 2, 10, 5), ("b", 1, 12, 10), ("c", 3, 15, p["ttl"]), ("d", 1, 8, 2)]
    sample_full = [("a", 2, 10, 5), ("b", 1, 12, 10), ("d", 1, 8, 2), ("e", 3, 20, 1)][:p["cap"]]
    cases = [
        ("is_expired", (p["ttl"],), _eval_fn(clean, m_e, "is_expired", p["ttl"])),
        ("is_expired", (p["ttl"] - 1,), _eval_fn(clean, m_e, "is_expired", p["ttl"] - 1)),
        ("pick_victim", ([("x", 2, 5), ("y", 1, 9), ("z", 1, 4)],),
         _eval_fn(clean, m_e, "pick_victim", [("x", 2, 5), ("y", 1, 9), ("z", 1, 4)])),
        ("insert_key", (sample_full, "newk", 30), _eval_fn(clean, m_s, "insert_key", sample_full, "newk", 30)),
        ("insert_key", (sample, "a", 25), _eval_fn(clean, m_s, "insert_key", sample, "a", 25)),
        ("warm_keys", (sample,), _eval_fn(clean, m_s, "warm_keys", sample)),
    ]
    clean[f_test] = _make_tests([(m_e, "is_expired"), (m_e, "pick_victim"), (m_s, "insert_key"), (m_s, "warm_keys")], cases)
    bugs = [
        HermesBug(
            "ttl_boundary",
            {**clean, f_ev: _rep(ev, "return age >= TTL_SEC", "return age > TTL_SEC")},
            [(f_ev, "    return age > TTL_SEC", "    return age >= TTL_SEC")],
            f_ev, None, "is_expired", None,
            f"from {m_e} import is_expired\nprint(is_expired({p['ttl']}))",
            [f"Cache entries at exact TTL are not expiring in `{f}`. Fix the boundary bug.",
             f"Investigate the failing expiration test in `{f_test}` and patch it."],
            f"Changed is_expired in {f_ev} from > to >= TTL_SEC so exact-TTL items expire.",
        ),
        HermesBug(
            "victim_order",
            {**clean, f_ev: _rep(ev, "if best is None or cand < best:", "if best is None or cand > best:")},
            [(f_ev, "        if best is None or cand > best:", "        if best is None or cand < best:")],
            f_ev, None, "pick_victim", None,
            f"from {m_e} import pick_victim\nprint(pick_victim([('x', 2, 5), ('y', 1, 9), ('z', 1, 4)]))",
            [f"`pick_victim` in `{f}` is evicting the hottest entry instead of the coldest. Repair it.",
             f"Fix eviction victim selection in `{f}` and verify tests pass."],
            f"Fixed comparator in pick_victim ({f_ev}) to select the lowest (hits, last_used, key).",
        ),
        HermesBug(
            "cross_evict_warm",
            {**clean,
             f_ev: _rep(ev, "return age >= TTL_SEC", "return age > TTL_SEC"),
             f_st: _rep(st, "if len(live) >= CAPACITY:", "if len(live) > CAPACITY:")},
            [(f_ev, "    return age > TTL_SEC", "    return age >= TTL_SEC"),
             (f_st, "    if len(live) > CAPACITY:", "    if len(live) >= CAPACITY:")],
            f_ev, f_st, "CAPACITY", None,
            f"from {m_s} import insert_key\nprint(len(insert_key({sample_full!r}, 'newk', 30)))",
            [f"Cache size overflows capacity and TTL boundaries fail in `{f}`. Fix both modules.",
             f"Locate and fix all cache eviction and expiration bugs in `{f}`."],
            f"Fixed TTL >= boundary in {f_ev} and capacity >= eviction trigger in {f_st}.",
        ),
        HermesBug(
            "store_multi_bug",
            {**clean,
             f_st: _rep(_rep(st, "live[idx] = (k, hits + 1, now, 0)", "live[idx] = (k, hits, now, 0)"),
                        "hits >= WARM_HITS", "hits > WARM_HITS")},
            [(f_st, "            live[idx] = (k, hits, now, 0)", "            live[idx] = (k, hits + 1, now, 0)"),
             (f_st, "hits > WARM_HITS", "hits >= WARM_HITS")],
            f_st, None, "warm_keys", None,
            f"from {m_s} import warm_keys\nprint(warm_keys({sample!r}))",
            [f"Fix hit counting and warm-key threshold checks in `{f_st}`.",
             f"`{f_st}` has multiple test failures around key updates and warm_keys. Repair it."],
            f"Incremented hits on key update and fixed >= WARM_HITS boundary in {f_st}.",
            prefer_write_file=True,
        ),
    ]
    return clean, f_test, bugs


def build_cron_windows(spec: DomainSpec) -> tuple[dict[str, str], str, list[HermesBug]]:
    f = spec.family
    p = spec.params
    f_pa, f_wi, f_test = f"{f}/parser.py", f"{f}/window.py", f"test_{f}.py"
    pa = (
        f"QUIET_START = {p['q_start']}\n"
        f"QUIET_END = {p['q_end']}\n"
        f"DEFAULT_STEP = {p['step']}\n"
        f"MAX_HOUR = {p['max_h']}\n\n"
        "def expand_hours(step):\n"
        "    if step <= 0:\n"
        "        return []\n"
        "    return list(range(0, MAX_HOUR + 1, step))\n\n"
        "def is_quiet(hour):\n"
        "    return QUIET_START <= hour < QUIET_END\n"
    )
    wi = (
        f"from {f}.parser import DEFAULT_STEP, expand_hours, is_quiet\n\n"
        "def active_slots(step=None):\n"
        "    use_step = DEFAULT_STEP if step is None else step\n"
        "    return [h for h in expand_hours(use_step) if not is_quiet(h)]\n\n"
        "def next_slot(current_hour, step=None):\n"
        "    slots = active_slots(step)\n"
        "    if not slots:\n"
        "        return -1\n"
        "    for h in slots:\n"
        "        if h > current_hour:\n"
        "            return h\n"
        "    return slots[0]\n"
    )
    clean = {f"{f}/__init__.py": "", f_pa: pa, f_wi: wi}
    m_p, m_w = f"{f}.parser", f"{f}.window"
    active0 = _eval_fn(clean, m_w, "active_slots")[0]
    cases = [
        ("expand_hours", (0,), _eval_fn(clean, m_p, "expand_hours", 0)),
        ("expand_hours", (1,), _eval_fn(clean, m_p, "expand_hours", 1)),
        ("expand_hours", (p["step"],), _eval_fn(clean, m_p, "expand_hours", p["step"])),
        ("is_quiet", (p["q_start"],), _eval_fn(clean, m_p, "is_quiet", p["q_start"])),
        ("is_quiet", (p["q_end"],), _eval_fn(clean, m_p, "is_quiet", p["q_end"])),
        ("active_slots", (), _eval_fn(clean, m_w, "active_slots")),
        ("next_slot", (active0,), _eval_fn(clean, m_w, "next_slot", active0)),
        ("next_slot", (23,), _eval_fn(clean, m_w, "next_slot", 23)),
    ]
    clean[f_test] = _make_tests([(m_p, "expand_hours"), (m_p, "is_quiet"), (m_w, "active_slots"), (m_w, "next_slot")], cases)
    bugs = [
        HermesBug(
            "quiet_end_inclusive",
            {**clean, f_pa: _rep(pa, "return QUIET_START <= hour < QUIET_END", "return QUIET_START <= hour <= QUIET_END")},
            [(f_pa, "    return QUIET_START <= hour <= QUIET_END", "    return QUIET_START <= hour < QUIET_END")],
            f_pa, None, "is_quiet", None,
            f"from {m_p} import is_quiet\nprint(is_quiet({p['q_end']}))",
            [f"Quiet-window end hour should be active, not quiet, in `{f}`. Please fix.",
             f"Fix the failing quiet-hour boundary in `{f}`."],
            f"Changed is_quiet in {f_pa} to half-open [QUIET_START, QUIET_END).",
        ),
        HermesBug(
            "wraparound_slot",
            {**clean, f_wi: _rep(wi, "return slots[0]", "return -1")},
            [(f_wi, "        if h > current_hour:\n            return h\n    return -1",
              "        if h > current_hour:\n            return h\n    return slots[0]")],
            f_wi, None, "next_slot", "return -1",
            f"from {m_w} import next_slot\nprint(next_slot(23))",
            [f"`next_slot(23)` should wrap to the first active slot of the next day in `{f}`.",
             f"Repair midnight wrap-around in `{f}` so tests pass."],
            f"Updated next_slot in {f_wi} to wrap to slots[0] after the last daily slot.",
        ),
        HermesBug(
            "cross_expand_next",
            {**clean,
             f_pa: _rep(pa, "range(0, MAX_HOUR + 1, step)", "range(0, MAX_HOUR, step)"),
             f_wi: _rep(wi, "if h > current_hour:", "if h >= current_hour:")},
            [(f_pa, "range(0, MAX_HOUR, step)", "range(0, MAX_HOUR + 1, step)"),
             (f_wi, "        if h >= current_hour:", "        if h > current_hour:")],
            f_pa, f_wi, "MAX_HOUR", None,
            f"from {m_w} import active_slots, next_slot\nprint(active_slots(), next_slot({p['q_start']}))",
            [f"Hour expansion drops MAX_HOUR and `next_slot` returns the current hour in `{f}`. Fix both.",
             f"Debug all scheduling failures across `{f}` and get unittest green."],
            f"Included MAX_HOUR in {f_pa} and fixed strict > comparison in {f_wi}.",
        ),
        HermesBug(
            "window_multi",
            {**clean,
             f_wi: _rep(_rep(wi, "if h > current_hour:", "if h >= current_hour:"),
                        "return slots[0]", "return slots[-1]")},
            [(f_wi, "        if h >= current_hour:", "        if h > current_hour:"),
             (f_wi, "    return slots[-1]", "    return slots[0]")],
            f_wi, None, "active_slots", None,
            f"from {m_w} import next_slot\nprint(next_slot(23))",
            [f"Fix `next_slot` logic in `{f_wi}` so strictly-greater selection and wrap-around pass tests.",
             f"Repair the broken slot selection in `{f_wi}`."],
            f"Fixed strict > check and slots[0] wrap-around in {f_wi}.",
            prefer_write_file=True,
        ),
    ]
    return clean, f_test, bugs


def build_diff_guard(spec: DomainSpec) -> tuple[dict[str, str], str, list[HermesBug]]:
    f = spec.family
    p = spec.params
    f_hu, f_st, f_test = f"{f}_hunks.py", f"{f}_stats.py", f"test_{f}.py"
    hu = (
        f"BANNED_TOKEN = {p['ban']!r}\n\n"
        "def is_forbidden_path(path):\n"
        "    return BANNED_TOKEN in path.lower()\n\n"
        "def has_overlap(ranges):\n"
        "    ordered = sorted(ranges)\n"
        "    for idx in range(1, len(ordered)):\n"
        "        prev_end = ordered[idx - 1][1]\n"
        "        cur_start = ordered[idx][0]\n"
        "        if cur_start <= prev_end:\n"
        "            return True\n"
        "    return False\n"
    )
    st = (
        f"from {f}_hunks import has_overlap, is_forbidden_path\n\n"
        f"MAX_CHURN = {p['max_churn']}\n"
        f"MAX_FILES = {p['max_files']}\n\n"
        "def total_churn(changes):\n"
        "    return sum(added + deleted for _, added, deleted in changes)\n\n"
        "def evaluate_diff(changes, ranges):\n"
        "    if len(changes) > MAX_FILES:\n"
        "        return 'too_many_files'\n"
        "    if any(is_forbidden_path(path) for path, _, _ in changes):\n"
        "        return 'forbidden_path'\n"
        "    if has_overlap(ranges):\n"
        "        return 'overlapping_hunks'\n"
        "    if total_churn(changes) > MAX_CHURN:\n"
        "        return 'excess_churn'\n"
        "    return 'ok'\n"
    )
    clean = {f_hu: hu, f_st: st}
    m_h, m_s = f"{f}_hunks", f"{f}_stats"
    ok_ch = [("src/a.py", 5, 3), ("src/b.py", 4, 2)]
    ban_ch = [(f"cfg/{p['ban'].upper()}_cfg.py", 2, 1)]
    big_ch = [("src/a.py", p["max_churn"], 5)]
    cases = [
        ("is_forbidden_path", (f"etc/{p['ban'].upper()}.yml",), True),
        ("has_overlap", ([(1, 5), (5, 8)],), True),
        ("has_overlap", ([(10, 12), (1, 4), (5, 9)],), False),
        ("total_churn", (ok_ch,), _eval_fn(clean, m_s, "total_churn", ok_ch)),
        ("evaluate_diff", (ok_ch, [(1, 3), (4, 6)]), "ok"),
        ("evaluate_diff", (ban_ch, [(1, 2)]), "forbidden_path"),
        ("evaluate_diff", (big_ch, [(1, 2)]), "excess_churn"),
    ]
    clean[f_test] = _make_tests([(m_h, "is_forbidden_path"), (m_h, "has_overlap"), (m_s, "total_churn"), (m_s, "evaluate_diff")], cases)
    bugs = [
        HermesBug(
            "case_sensitive_ban",
            {**clean, f_hu: _rep(hu, "return BANNED_TOKEN in path.lower()", "return BANNED_TOKEN in path")},
            [(f_hu, "    return BANNED_TOKEN in path", "    return BANNED_TOKEN in path.lower()")],
            f_hu, None, "is_forbidden_path", None,
            f"from {m_h} import is_forbidden_path\nprint(is_forbidden_path('etc/{p['ban'].upper()}.yml'))",
            [f"Uppercase forbidden filenames bypass `{f}` path checks. Fix it.",
             f"Repair case-insensitive forbidden path detection in `{f}`."],
            f"Normalized path with .lower() in {f_hu} is_forbidden_path.",
        ),
        HermesBug(
            "overlap_touching",
            {**clean, f_hu: _rep(hu, "if cur_start <= prev_end:", "if cur_start < prev_end:")},
            [(f_hu, "        if cur_start < prev_end:", "        if cur_start <= prev_end:")],
            f_hu, None, "has_overlap", None,
            f"from {m_h} import has_overlap\nprint(has_overlap([(1, 5), (5, 8)]))",
            [f"Touching hunk ranges like (1,5) and (5,8) must count as overlapping in `{f}`.",
             f"Fix hunk overlap detection in `{f}` so tests pass."],
            f"Changed has_overlap in {f_hu} to cur_start <= prev_end.",
        ),
        HermesBug(
            "cross_churn_ban",
            {**clean,
             f_hu: _rep(hu, "return BANNED_TOKEN in path.lower()", "return BANNED_TOKEN in path"),
             f_st: _rep(st, "return sum(added + deleted for _, added, deleted in changes)",
                        "return sum(added - deleted for _, added, deleted in changes)")},
            [(f_hu, "    return BANNED_TOKEN in path", "    return BANNED_TOKEN in path.lower()"),
             (f_st, "    return sum(added - deleted for _, added, deleted in changes)",
              "    return sum(added + deleted for _, added, deleted in changes)")],
            f_hu, f_st, "total_churn", None,
            f"from {m_s} import total_churn\nprint(total_churn({ok_ch!r}))",
            [f"Churn calculation and forbidden-path matching are both broken in `{f}`. Fix them.",
             f"Investigate both failures in `{f}` and get the test suite passing."],
            f"Fixed case-insensitive ban check in {f_hu} and added+deleted churn sum in {f_st}.",
        ),
        HermesBug(
            "stats_multi",
            {**clean,
             f_st: _rep(_rep(st, "if total_churn(changes) > MAX_CHURN:", "if total_churn(changes) >= MAX_CHURN:"),
                        "added + deleted", "added")},
            [(f_st, "    return sum(added for _, added, deleted in changes)",
              "    return sum(added + deleted for _, added, deleted in changes)"),
             (f_st, "    if total_churn(changes) >= MAX_CHURN:", "    if total_churn(changes) > MAX_CHURN:")],
            f_st, None, "evaluate_diff", None,
            f"from {m_s} import total_churn\nprint(total_churn({ok_ch!r}))",
            [f"Repair `{f_st}` so churn includes deletions and respects MAX_CHURN strictly.",
             f"Fix the churn metrics and threshold in `{f_st}`."],
            f"Included deletions in total_churn and fixed > MAX_CHURN check in {f_st}.",
            prefer_write_file=True,
        ),
    ]
    return clean, f_test, bugs


def build_quota_limiter(spec: DomainSpec) -> tuple[dict[str, str], str, list[HermesBug]]:
    f = spec.family
    p = spec.params
    f_bu, f_en, f_test = f"{f}/buckets.py", f"{f}/enforcer.py", f"test_{f}.py"
    bu = (
        f"BURST_CAP = {p['burst']}\n"
        f"REFILL_PER_SEC = {p['refill']}\n"
        f"REQ_COST = {p['cost']}\n\n"
        "def refill_tokens(current, elapsed_sec):\n"
        "    if elapsed_sec <= 0:\n"
        "        return min(BURST_CAP, max(0, current))\n"
        "    return min(BURST_CAP, max(0, current) + elapsed_sec * REFILL_PER_SEC)\n\n"
        "def retry_after_sec(tokens, needed):\n"
        "    if tokens >= needed:\n"
        "        return 0\n"
        "    deficit = needed - tokens\n"
        "    return (deficit + REFILL_PER_SEC - 1) // REFILL_PER_SEC\n"
    )
    en = (
        f"from {f}.buckets import REQ_COST, refill_tokens, retry_after_sec\n\n"
        "def try_consume(current, elapsed_sec, count):\n"
        "    avail = refill_tokens(current, elapsed_sec)\n"
        "    needed = count * REQ_COST\n"
        "    if avail >= needed:\n"
        "        return (True, avail - needed, 0)\n"
        "    return (False, avail, retry_after_sec(avail, needed))\n\n"
        "def simulate_requests(start_tokens, events):\n"
        "    tokens = start_tokens\n"
        "    out = []\n"
        "    for elapsed, count in events:\n"
        "        ok, tokens, wait = try_consume(tokens, elapsed, count)\n"
        "        out.append((ok, tokens, wait))\n"
        "    return out\n"
    )
    clean = {f"{f}/__init__.py": "", f_bu: bu, f_en: en}
    m_b, m_e = f"{f}.buckets", f"{f}.enforcer"
    evts = [(0, 4), (1, 10), (2, 2)]
    cases = [
        ("refill_tokens", (p["burst"] - 1, 5), p["burst"]),
        ("retry_after_sec", (2, 2 + p["refill"] + 1), 2),
        ("try_consume", (p["cost"] * 2, 0, 2), (True, 0, 0)),
        ("try_consume", (0, 0, 3), _eval_fn(clean, m_e, "try_consume", 0, 0, 3)),
        ("simulate_requests", (p["burst"], evts), _eval_fn(clean, m_e, "simulate_requests", p["burst"], evts)),
    ]
    clean[f_test] = _make_tests([(m_b, "refill_tokens"), (m_b, "retry_after_sec"), (m_e, "try_consume"), (m_e, "simulate_requests")], cases)
    bugs = [
        HermesBug(
            "retry_ceil",
            {**clean, f_bu: _rep(bu, "(deficit + REFILL_PER_SEC - 1) // REFILL_PER_SEC", "deficit // REFILL_PER_SEC")},
            [(f_bu, "    return deficit // REFILL_PER_SEC", "    return (deficit + REFILL_PER_SEC - 1) // REFILL_PER_SEC")],
            f_bu, None, "retry_after_sec", None,
            f"from {m_b} import retry_after_sec\nprint(retry_after_sec(2, {2 + p['refill'] + 1}))",
            [f"`retry_after_sec` rounds down instead of up in `{f}`. Fix it.",
             f"Tests fail on retry_after ceiling division in `{f}`."],
            f"Fixed ceiling division in retry_after_sec ({f_bu}).",
        ),
        HermesBug(
            "refill_uncapped",
            {**clean, f_bu: _rep(bu, "return min(BURST_CAP, max(0, current) + elapsed_sec * REFILL_PER_SEC)",
                                 "return max(0, current) + elapsed_sec * REFILL_PER_SEC")},
            [(f_bu, "    return max(0, current) + elapsed_sec * REFILL_PER_SEC",
              "    return min(BURST_CAP, max(0, current) + elapsed_sec * REFILL_PER_SEC)")],
            f_bu, None, "refill_tokens", None,
            f"from {m_b} import refill_tokens\nprint(refill_tokens({p['burst'] - 1}, 5))",
            [f"Token refill exceeds BURST_CAP in `{f}`. Repair `refill_tokens`.",
             f"Cap refilled tokens to BURST_CAP in `{f}` and confirm tests pass."],
            f"Clamped refill_tokens to BURST_CAP in {f_bu}.",
        ),
        HermesBug(
            "cross_cost_ceil",
            {**clean,
             f_bu: _rep(bu, "(deficit + REFILL_PER_SEC - 1) // REFILL_PER_SEC", "deficit // REFILL_PER_SEC"),
             f_en: _rep(en, "if avail >= needed:", "if avail > needed:")},
            [(f_bu, "    return deficit // REFILL_PER_SEC", "    return (deficit + REFILL_PER_SEC - 1) // REFILL_PER_SEC"),
             (f_en, "    if avail > needed:", "    if avail >= needed:")],
            f_bu, f_en, "REQ_COST", None,
            f"from {m_e} import try_consume\nprint(try_consume({p['cost'] * 2}, 0, 2))",
            [f"Exact-balance requests are rejected and retry wait rounds down in `{f}`. Fix both.",
             f"Resolve all rate-limiter failures in `{f}`."],
            f"Fixed ceiling wait in {f_bu} and >= balance check in {f_en}.",
        ),
        HermesBug(
            "enforcer_multi",
            {**clean,
             f_en: _rep(_rep(en, "if avail >= needed:", "if avail > needed:"),
                        "needed = count * REQ_COST", "needed = count")},
            [(f_en, "    needed = count", "    needed = count * REQ_COST"),
             (f_en, "    if avail > needed:", "    if avail >= needed:")],
            f_en, None, "try_consume", None,
            f"from {m_e} import try_consume\nprint(try_consume(0, 0, 3))",
            [f"`{f_en}` ignores REQ_COST and rejects exact token matches. Repair it.",
             f"Fix the broken consumption logic in `{f_en}`."],
            f"Multiplied count by REQ_COST and fixed >= availability check in {f_en}.",
            prefer_write_file=True,
        ),
    ]
    return clean, f_test, bugs


def build_semver_solver(spec: DomainSpec) -> tuple[dict[str, str], str, list[HermesBug]]:
    f = spec.family
    p = spec.params
    f_pa, f_re, f_test = f"{f}_parse.py", f"{f}_resolve.py", f"test_{f}.py"
    pa = (
        f"MIN_MAJOR = {p['min_maj']}\n\n"
        "def parse_ver(text):\n"
        "    cleaned = text.strip()\n"
        "    if cleaned.startswith('v'):\n"
        "        cleaned = cleaned[1:]\n"
        "    parts = cleaned.split('.')\n"
        "    if len(parts) != 3 or not all(part.isdigit() for part in parts):\n"
        "        return None\n"
        "    return (int(parts[0]), int(parts[1]), int(parts[2]))\n\n"
        "def satisfies_caret(ver, req):\n"
        "    if ver < req:\n"
        "        return False\n"
        "    if req[0] > 0:\n"
        "        return ver[0] == req[0]\n"
        "    if req[1] > 0:\n"
        "        return ver[0] == 0 and ver[1] == req[1]\n"
        "    return ver == req\n"
    )
    re_mod = (
        f"from {f}_parse import MIN_MAJOR, parse_ver, satisfies_caret\n\n"
        "def compatible_versions(candidates, spec_str):\n"
        "    cleaned_spec = spec_str[1:] if spec_str.startswith('^') else spec_str\n"
        "    req = parse_ver(cleaned_spec)\n"
        "    if req is None:\n"
        "        return []\n"
        "    good = []\n"
        "    for raw in candidates:\n"
        "        parsed = parse_ver(raw)\n"
        "        if parsed is None or parsed[0] < MIN_MAJOR:\n"
        "            continue\n"
        "        if satisfies_caret(parsed, req):\n"
        "            good.append((parsed, raw))\n"
        "    ordered = sorted(good)\n"
        "    return [raw for _, raw in ordered]\n\n"
        "def pick_best(candidates, spec_str):\n"
        "    matches = compatible_versions(candidates, spec_str)\n"
        "    return matches[-1] if matches else None\n"
    )
    clean = {f_pa: pa, f_re: re_mod}
    m_p, m_r = f"{f}_parse", f"{f}_resolve"
    mj = p["min_maj"]
    cands = [f"v{mj}.1.0", f"{mj}.2.9", f"{mj}.10.1", f"{mj + 1}.0.0", "bad", "0.9.0"]
    cases = [
        ("parse_ver", (f"v{mj}.10.2",), (mj, 10, 2)),
        ("parse_ver", ("1.2",), None),
        ("satisfies_caret", ((0, 2, 5), (0, 2, 1)), True),
        ("satisfies_caret", ((0, 3, 0), (0, 2, 1)), False),
        ("compatible_versions", (cands, f"^{mj}.1.0"), _eval_fn(clean, m_r, "compatible_versions", cands, f"^{mj}.1.0")),
        ("pick_best", (cands, f"^{mj}.1.0"), f"{mj}.10.1"),
    ]
    clean[f_test] = _make_tests([(m_p, "parse_ver"), (m_p, "satisfies_caret"), (m_r, "compatible_versions"), (m_r, "pick_best")], cases)
    bugs = [
        HermesBug(
            "leading_v",
            {**clean, f_pa: _rep(pa, "    if cleaned.startswith('v'):\n        cleaned = cleaned[1:]\n", "")},
            [(f_pa, "    cleaned = text.strip()\n    parts = cleaned.split('.')",
              "    cleaned = text.strip()\n    if cleaned.startswith('v'):\n        cleaned = cleaned[1:]\n    parts = cleaned.split('.')")],
            f_pa, None, "parse_ver", None,
            f"from {m_p} import parse_ver\nprint(parse_ver('v{mj}.10.2'))",
            [f"`parse_ver` fails on versions prefixed with 'v' in `{f}`. Fix it.",
             f"Support leading 'v' prefix in `{f}` semver parsing."],
            f"Stripped optional leading 'v' in parse_ver ({f_pa}).",
        ),
        HermesBug(
            "lexical_sort",
            {**clean, f_re: _rep(re_mod, "good.append((parsed, raw))\n    ordered = sorted(good)\n    return [raw for _, raw in ordered]",
                                 "good.append(raw)\n    return sorted(good)")},
            [(f_re, "            good.append(raw)\n    return sorted(good)",
              "            good.append((parsed, raw))\n    ordered = sorted(good)\n    return [raw for _, raw in ordered]")],
            f_re, None, "compatible_versions", None,
            f"from {m_r} import pick_best\nprint(pick_best({cands!r}, '^{mj}.1.0'))",
            [f"Version ordering picks `.2.9` over `.10.1` in `{f}`. Fix numeric sorting.",
             f"Repair semver comparison/sorting in `{f}` so `{mj}.10.1` wins."],
            f"Sorted compatible versions by parsed numeric tuple in {f_re}.",
        ),
        HermesBug(
            "cross_caret_best",
            {**clean,
             f_pa: _rep(pa, "return ver[0] == 0 and ver[1] == req[1]", "return ver[0] == 0"),
             f_re: _rep(re_mod, "return matches[-1] if matches else None", "return matches[0] if matches else None")},
            [(f_pa, "        return ver[0] == 0", "        return ver[0] == 0 and ver[1] == req[1]"),
             (f_re, "    return matches[0] if matches else None", "    return matches[-1] if matches else None")],
            f_pa, f_re, "satisfies_caret", None,
            f"from {m_r} import pick_best\nprint(pick_best({cands!r}, '^{mj}.1.0'))",
            [f"Both 0.x caret checks and `pick_best` selection are failing in `{f}`. Repair both.",
             f"Fix all semver resolution errors in `{f}`."],
            f"Fixed 0.x minor match in {f_pa} and highest-match pick_best in {f_re}.",
        ),
        HermesBug(
            "resolve_multi",
            {**clean,
             f_re: _rep(_rep(re_mod, "if parsed is None or parsed[0] < MIN_MAJOR:", "if parsed is None:"),
                        "return matches[-1] if matches else None", "return matches[0] if matches else None")},
            [(f_re, "        if parsed is None:", "        if parsed is None or parsed[0] < MIN_MAJOR:"),
             (f_re, "    return matches[0] if matches else None", "    return matches[-1] if matches else None")],
            f_re, None, "pick_best", None,
            f"from {m_r} import pick_best\nprint(pick_best({cands!r}, '^{mj}.1.0'))",
            [f"Fix `{f_re}` so MIN_MAJOR filtering and highest-version pick_best pass tests.",
             f"Repair version filtering and selection in `{f_re}`."],
            f"Restored MIN_MAJOR guard and highest-version selection in {f_re}.",
            prefer_write_file=True,
        ),
    ]
    return clean, f_test, bugs


def build_pipeline_dag(spec: DomainSpec) -> tuple[dict[str, str], str, list[HermesBug]]:
    f = spec.family
    p = spec.params
    f_no, f_pl, f_test = f"{f}/nodes.py", f"{f}/planner.py", f"test_{f}.py"
    no = (
        f"STAGE_OVERHEAD = {p['overhead']}\n"
        f"MAX_PARALLEL = {p['max_par']}\n\n"
        "def topo_order(deps):\n"
        "    remaining = {k: set(v) for k, v in deps.items()}\n"
        "    order = []\n"
        "    for _ in range(len(deps)):\n"
        "        ready = sorted(k for k, req in remaining.items() if not req)\n"
        "        if not ready:\n"
        "            return None\n"
        "        pick = ready[0]\n"
        "        order.append(pick)\n"
        "        remaining = {k: {d for d in req if d != pick} for k, req in remaining.items() if k != pick}\n"
        "    return order\n"
    )
    pl = (
        f"from {f}.nodes import STAGE_OVERHEAD, topo_order\n\n"
        "def critical_duration(deps, durations):\n"
        "    order = topo_order(deps)\n"
        "    if order is None:\n"
        "        return -1\n"
        "    finish = {}\n"
        "    for node in order:\n"
        "        prev = max([finish[d] for d in deps[node]], default=0)\n"
        "        finish[node] = prev + durations[node] + STAGE_OVERHEAD\n"
        "    return max(finish.values(), default=0)\n\n"
        "def leaf_stages(deps):\n"
        "    depended = set()\n"
        "    for reqs in deps.values():\n"
        "        for r in reqs:\n"
        "            depended.add(r)\n"
        "    return sorted(k for k in deps if k not in depended)\n"
    )
    clean = {f"{f}/__init__.py": "", f_no: no, f_pl: pl}
    m_n, m_p = f"{f}.nodes", f"{f}.planner"
    dag = {"build": ["lint"], "lint": [], "test": ["build"], "pack": ["build", "docs"], "docs": []}
    durs = {"lint": 3, "docs": 4, "build": 6, "test": 5, "pack": 2}
    cyc = {"a": ["b"], "b": ["a"]}
    cases = [
        ("topo_order", (dag,), _eval_fn(clean, m_n, "topo_order", dag)),
        ("topo_order", (cyc,), None),
        ("critical_duration", (dag, durs), _eval_fn(clean, m_p, "critical_duration", dag, durs)),
        ("critical_duration", (cyc, {"a": 1, "b": 1}), -1),
        ("leaf_stages", (dag,), ["pack", "test"]),
    ]
    clean[f_test] = _make_tests([(m_n, "topo_order"), (m_p, "critical_duration"), (m_p, "leaf_stages")], cases)
    bugs = [
        HermesBug(
            "cycle_crash",
            {**clean, f_no: _rep(no, "        if not ready:\n            return None\n", "")},
            [(f_no, "        ready = sorted(k for k, req in remaining.items() if not req)\n        pick = ready[0]",
              "        ready = sorted(k for k, req in remaining.items() if not req)\n        if not ready:\n            return None\n        pick = ready[0]")],
            f_no, None, "topo_order", None,
            f"from {m_n} import topo_order\nprint(topo_order({cyc!r}))",
            [f"Cyclic DAGs crash `topo_order` instead of returning None in `{f}`. Fix it.",
             f"Handle dependency cycles cleanly in `{f}`."],
            f"Added empty-ready cycle check returning None in {f_no}.",
        ),
        HermesBug(
            "crit_sum_instead_max",
            {**clean, f_pl: _rep(pl, "prev = max([finish[d] for d in deps[node]], default=0)",
                                 "prev = sum(finish[d] for d in deps[node])")},
            [(f_pl, "        prev = sum(finish[d] for d in deps[node])",
              "        prev = max([finish[d] for d in deps[node]], default=0)")],
            f_pl, None, "critical_duration", None,
            f"from {m_p} import critical_duration\nprint(critical_duration({dag!r}, {durs!r}))",
            [f"`critical_duration` sums parallel parent branches instead of taking max in `{f}`.",
             f"Fix critical path timing in `{f}` so tests pass."],
            f"Used max of parent finish times instead of sum in {f_pl}.",
        ),
        HermesBug(
            "cross_topo_overhead",
            {**clean,
             f_no: _rep(no, "pick = ready[0]", "pick = ready[-1]"),
             f_pl: _rep(pl, "prev + durations[node] + STAGE_OVERHEAD", "prev + durations[node]")},
            [(f_no, "        pick = ready[-1]", "        pick = ready[0]"),
             (f_pl, "        finish[node] = prev + durations[node]",
              "        finish[node] = prev + durations[node] + STAGE_OVERHEAD")],
            f_no, f_pl, "STAGE_OVERHEAD", None,
            f"from {m_n} import topo_order\nprint(topo_order({dag!r}))",
            [f"Topological tie-breaking and stage overhead timing are both wrong in `{f}`. Fix both.",
             f"Repair DAG ordering and duration calculation across `{f}`."],
            f"Restored alphabetical ready[0] pick in {f_no} and added STAGE_OVERHEAD in {f_pl}.",
        ),
        HermesBug(
            "planner_multi",
            {**clean,
             f_pl: _rep(_rep(pl, "prev + durations[node] + STAGE_OVERHEAD", "prev + durations[node]"),
                        "if k not in depended", "if k in depended")},
            [(f_pl, "        finish[node] = prev + durations[node]",
              "        finish[node] = prev + durations[node] + STAGE_OVERHEAD"),
             (f_pl, "if k in depended", "if k not in depended")],
            f_pl, None, "leaf_stages", None,
            f"from {m_p} import leaf_stages\nprint(leaf_stages({dag!r}))",
            [f"Fix `critical_duration` overhead and `leaf_stages` filter in `{f_pl}`.",
             f"Repair both planner bugs in `{f_pl}` and verify with unittest."],
            f"Added STAGE_OVERHEAD and inverted leaf_stages filter to not-in-depended in {f_pl}.",
            prefer_write_file=True,
        ),
    ]
    return clean, f_test, bugs


def build_alert_rules(spec: DomainSpec) -> tuple[dict[str, str], str, list[HermesBug]]:
    f = spec.family
    p = spec.params
    f_th, f_ev, f_test = f"{f}_thresh.py", f"{f}_eval.py", f"test_{f}.py"
    th = (
        f"WARN_VAL = {p['warn']}\n"
        f"CRIT_VAL = {p['crit']}\n"
        f"COOLDOWN = {p['cool']}\n"
        f"MIN_STREAK = {p['min_run']}\n\n"
        "def classify(val):\n"
        "    if val >= CRIT_VAL:\n"
        "        return 'crit'\n"
        "    if val >= WARN_VAL:\n"
        "        return 'warn'\n"
        "    return 'ok'\n"
    )
    ev = (
        f"from {f}_thresh import COOLDOWN, MIN_STREAK, classify\n\n"
        "def max_breach_streak(values):\n"
        "    best = 0\n"
        "    cur = 0\n"
        "    for v in values:\n"
        "        if classify(v) != 'ok':\n"
        "            cur += 1\n"
        "            if cur > best:\n"
        "                best = cur\n"
        "        else:\n"
        "            cur = 0\n"
        "    return best\n\n"
        "def emitted_alerts(values):\n"
        "    alerts = []\n"
        "    streak = 0\n"
        "    last_fire = -COOLDOWN - 1\n"
        "    for idx, v in enumerate(values):\n"
        "        sev = classify(v)\n"
        "        if sev != 'ok':\n"
        "            streak += 1\n"
        "            if streak >= MIN_STREAK and idx - last_fire >= COOLDOWN:\n"
        "                alerts.append((idx, sev))\n"
        "                last_fire = idx\n"
        "        else:\n"
        "            streak = 0\n"
        "    return alerts\n"
    )
    clean = {f_th: th, f_ev: ev}
    m_t, m_e = f"{f}_thresh", f"{f}_eval"
    series = [10] + [p["warn"], p["crit"]] * (p["min_run"] + p["cool"]) + [20, p["warn"], p["crit"]]
    cases = [
        ("classify", (p["crit"],), "crit"),
        ("classify", (p["warn"],), "warn"),
        ("classify", (p["warn"] - 1,), "ok"),
        ("max_breach_streak", (series,), _eval_fn(clean, m_e, "max_breach_streak", series)),
        ("emitted_alerts", (series,), _eval_fn(clean, m_e, "emitted_alerts", series)),
    ]
    clean[f_test] = _make_tests([(m_t, "classify"), (m_e, "max_breach_streak"), (m_e, "emitted_alerts")], cases)
    bugs = [
        HermesBug(
            "classify_order",
            {**clean, f_th: _rep(th,
                                 "    if val >= CRIT_VAL:\n        return 'crit'\n    if val >= WARN_VAL:\n        return 'warn'",
                                 "    if val >= WARN_VAL:\n        return 'warn'\n    if val >= CRIT_VAL:\n        return 'crit'")},
            [(f_th, "    if val >= WARN_VAL:\n        return 'warn'\n    if val >= CRIT_VAL:\n        return 'crit'",
              "    if val >= CRIT_VAL:\n        return 'crit'\n    if val >= WARN_VAL:\n        return 'warn'")],
            f_th, None, "classify", None,
            f"from {m_t} import classify\nprint(classify({p['crit']}))",
            [f"Critical readings are classified as 'warn' in `{f}`. Fix severity ordering.",
             f"Repair `classify` in `{f}` so crit takes precedence over warn."],
            f"Checked CRIT_VAL before WARN_VAL in {f_th}.",
        ),
        HermesBug(
            "cooldown_strict",
            {**clean, f_ev: _rep(ev, "idx - last_fire >= COOLDOWN", "idx - last_fire > COOLDOWN")},
            [(f_ev, "            if streak >= MIN_STREAK and idx - last_fire > COOLDOWN:",
              "            if streak >= MIN_STREAK and idx - last_fire >= COOLDOWN:")],
            f_ev, None, "emitted_alerts", None,
            f"from {m_e} import emitted_alerts\nprint(emitted_alerts({series!r}))",
            [f"Alert cooldown suppresses alerts that should fire after COOLDOWN steps in `{f}`.",
             f"Fix the cooldown boundary in `{f}`."],
            f"Changed cooldown comparison to >= COOLDOWN in {f_ev}.",
        ),
        HermesBug(
            "cross_thresh_streak",
            {**clean,
             f_th: _rep(th, "if val >= WARN_VAL:", "if val > WARN_VAL:"),
             f_ev: _rep(ev, "        else:\n            cur = 0", "        else:\n            cur = cur")},
            [(f_th, "    if val > WARN_VAL:", "    if val >= WARN_VAL:"),
             (f_ev, "        else:\n            cur = cur", "        else:\n            cur = 0")],
            f_th, f_ev, "WARN_VAL", None,
            f"from {m_e} import max_breach_streak\nprint(max_breach_streak({series!r}))",
            [f"Warning threshold and breach streak reset are both broken in `{f}`. Repair them.",
             f"Fix all alert-rule failures across `{f}`."],
            f"Fixed >= WARN_VAL in {f_th} and streak reset cur=0 in {f_ev}.",
        ),
        HermesBug(
            "eval_multi",
            {**clean,
             f_ev: _rep(_rep(ev, "streak >= MIN_STREAK", "streak > MIN_STREAK"),
                        "last_fire = idx", "last_fire = last_fire")},
            [(f_ev, "            if streak > MIN_STREAK and idx - last_fire >= COOLDOWN:",
              "            if streak >= MIN_STREAK and idx - last_fire >= COOLDOWN:"),
             (f_ev, "                last_fire = last_fire", "                last_fire = idx")],
            f_ev, None, "emitted_alerts", None,
            f"from {m_e} import emitted_alerts\nprint(emitted_alerts({series!r}))",
            [f"Fix MIN_STREAK check and last_fire tracking in `{f_ev}`.",
             f"Repair alert emission bugs in `{f_ev}` so tests pass."],
            f"Fixed >= MIN_STREAK and updated last_fire=idx in {f_ev}.",
            prefer_write_file=True,
        ),
    ]
    return clean, f_test, bugs


def build_feature_flags(spec: DomainSpec) -> tuple[dict[str, str], str, list[HermesBug]]:
    f = spec.family
    p = spec.params
    f_ru, f_ro, f_test = f"{f}/rules.py", f"{f}/rollout.py", f"test_{f}.py"
    ru = (
        f"ROLLOUT_PCT = {p['pct']}\n"
        f"BUCKET_MOD = {p['mod']}\n"
        f"TARGET_ENV = {p['env']!r}\n\n"
        "def user_bucket(user_id):\n"
        "    acc = 0\n"
        "    for ch in user_id:\n"
        "        acc = (acc * 31 + ord(ch)) % BUCKET_MOD\n"
        "    return acc\n\n"
        "def in_rollout(user_id):\n"
        "    return user_bucket(user_id) < ROLLOUT_PCT\n"
    )
    # Wait: `ord` is not in SAFE builtins in verifier.agent_sandbox! Let's check SAFE builtins!
    # SAFE has: abs all any bool dict enumerate float int len list max min range reversed round set sorted str sum tuple zip isinstance ValueError
    # Good catch! Use pure index lookup in an ASCII string constant instead of ord()!
    ru = (
        f"ROLLOUT_PCT = {p['pct']}\n"
        f"BUCKET_MOD = {p['mod']}\n"
        f"TARGET_ENV = {p['env']!r}\n"
        "ALPHABET = '0123456789abcdefghijklmnopqrstuvwxyz_-'\n\n"
        "def user_bucket(user_id):\n"
        "    acc = 0\n"
        "    for ch in user_id.lower():\n"
        "        code = 1\n"
        "        for idx, sym in enumerate(ALPHABET):\n"
        "            if sym == ch:\n"
        "                code = idx + 7\n"
        "                break\n"
        "        acc = (acc * 31 + code) % BUCKET_MOD\n"
        "    return acc\n\n"
        "def in_rollout(user_id):\n"
        "    return user_bucket(user_id) < ROLLOUT_PCT\n"
    )
    ro = (
        f"from {f}.rules import TARGET_ENV, in_rollout\n\n"
        "def is_enabled(user_id, env, allow_list, deny_list):\n"
        "    if user_id in deny_list:\n"
        "        return False\n"
        "    if user_id in allow_list:\n"
        "        return True\n"
        "    if env != TARGET_ENV:\n"
        "        return False\n"
        "    return in_rollout(user_id)\n\n"
        "def enabled_users(users, env, allow_list, deny_list):\n"
        "    return [u for u in users if is_enabled(u, env, allow_list, deny_list)]\n"
    )
    clean = {f"{f}/__init__.py": "", f_ru: ru, f_ro: ro}
    m_ru, m_ro = f"{f}.rules", f"{f}.rollout"
    users = ["alice", "bob", "carol", "dave", "erin", "frank"]
    cases = [
        ("user_bucket", ("Alice",), _eval_fn(clean, m_ru, "user_bucket", "alice")),
        ("is_enabled", ("alice", p["env"], ["alice"], ["alice"]), False),
        ("is_enabled", ("bob", "dev", ["bob"], []), True),
        ("is_enabled", ("carol", "dev", [], []), False),
        ("enabled_users", (users, p["env"], ["frank"], ["alice"]),
         _eval_fn(clean, m_ro, "enabled_users", users, p["env"], ["frank"], ["alice"])),
    ]
    clean[f_test] = _make_tests([(m_ru, "user_bucket"), (m_ro, "is_enabled"), (m_ro, "enabled_users")], cases)
    bugs = [
        HermesBug(
            "deny_precedence",
            {**clean, f_ro: _rep(ro,
                                 "    if user_id in deny_list:\n        return False\n    if user_id in allow_list:\n        return True",
                                 "    if user_id in allow_list:\n        return True\n    if user_id in deny_list:\n        return False")},
            [(f_ro, "    if user_id in allow_list:\n        return True\n    if user_id in deny_list:\n        return False",
              "    if user_id in deny_list:\n        return False\n    if user_id in allow_list:\n        return True")],
            f_ro, None, "is_enabled", None,
            f"from {m_ro} import is_enabled\nprint(is_enabled('alice', {p['env']!r}, ['alice'], ['alice']))",
            [f"Deny list must override allow list in `{f}`. Please fix precedence.",
             f"Fix allow/deny override order in `{f}`."],
            f"Checked deny_list before allow_list in {f_ro}.",
        ),
        HermesBug(
            "case_bucket",
            {**clean, f_ru: _rep(ru, "for ch in user_id.lower():", "for ch in user_id:")},
            [(f_ru, "    for ch in user_id:", "    for ch in user_id.lower():")],
            f_ru, None, "user_bucket", None,
            f"from {m_ru} import user_bucket\nprint(user_bucket('Alice'), user_bucket('alice'))",
            [f"`user_bucket` gives different buckets for uppercase vs lowercase IDs in `{f}`.",
             f"Make user hashing case-insensitive in `{f}`."],
            f"Lowercased user_id in user_bucket ({f_ru}).",
        ),
        HermesBug(
            "cross_env_case",
            {**clean,
             f_ru: _rep(ru, "for ch in user_id.lower():", "for ch in user_id:"),
             f_ro: _rep(ro, "    if user_id in allow_list:\n        return True\n    if env != TARGET_ENV:\n        return False",
                        "    if env != TARGET_ENV:\n        return False\n    if user_id in allow_list:\n        return True")},
            [(f_ru, "    for ch in user_id:", "    for ch in user_id.lower():"),
             (f_ro, "    if env != TARGET_ENV:\n        return False\n    if user_id in allow_list:\n        return True",
              "    if user_id in allow_list:\n        return True\n    if env != TARGET_ENV:\n        return False")],
            f_ru, f_ro, "TARGET_ENV", None,
            f"from {m_ro} import is_enabled\nprint(is_enabled('bob', 'dev', ['bob'], []))",
            [f"Allow-listed users in non-target envs are blocked and user bucketing is case-sensitive in `{f}`.",
             f"Fix both rollout bugs across `{f}`."],
            f"Lowercased user_id in {f_ru} and checked allow_list before env gate in {f_ro}.",
        ),
        HermesBug(
            "rollout_multi",
            {**clean,
             f_ro: _rep(_rep(ro, "    if user_id in deny_list:\n        return False\n    if user_id in allow_list:\n        return True",
                             "    if user_id in allow_list:\n        return True\n    if user_id in deny_list:\n        return False"),
                        "return in_rollout(user_id)", "return not in_rollout(user_id)")},
            [(f_ro, "    if user_id in allow_list:\n        return True\n    if user_id in deny_list:\n        return False",
              "    if user_id in deny_list:\n        return False\n    if user_id in allow_list:\n        return True"),
             (f_ro, "    return not in_rollout(user_id)", "    return in_rollout(user_id)")],
            f_ro, None, "enabled_users", None,
            f"from {m_ro} import enabled_users\nprint(enabled_users({users!r}, {p['env']!r}, ['frank'], ['alice']))",
            [f"Repair deny precedence and rollout inversion in `{f_ro}`.",
             f"Fix the broken flag evaluation in `{f_ro}` and verify tests."],
            f"Restored deny-first precedence and non-inverted in_rollout in {f_ro}.",
            prefer_write_file=True,
        ),
    ]
    return clean, f_test, bugs


BUILDERS = {
    "billing_tiers": build_billing_tiers,
    "cache_policy": build_cache_policy,
    "cron_windows": build_cron_windows,
    "diff_guard": build_diff_guard,
    "quota_limiter": build_quota_limiter,
    "semver_solver": build_semver_solver,
    "pipeline_dag": build_pipeline_dag,
    "alert_rules": build_alert_rules,
    "feature_flags": build_feature_flags,
}


def execute_scripted(
    task: HermesTask,
    system_prompt: str,
    actions: list[tuple[str, dict[str, Any]]],
    final_summary: str,
    expect_green: bool = True,
) -> dict[str, Any]:
    """Execute scripted Hermes tool calls against a REAL HermesSandbox and build a training row."""
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": task.description},
    ]
    with HermesSandbox(task) as box:
        for name, args in actions:
            asst_msg: dict[str, Any] = {"role": "assistant", "content": tc(name, **args)}
            try:
                out = box.dispatch(name, args)
            except GuardViolation as exc:
                # Mask deliberate error turn from SFT loss (weight=0) while keeping it in context
                # so the model learns recovery, NEVER making the mistake!
                asst_msg["weight"] = 0
                out = f"Error: {exc}"
            except ValueError as exc:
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
    return {"messages": messages, "family": task.family, "task_id": task.task_id}


def build_trajectories_for_spec(spec: DomainSpec, rng: random.Random) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (train_or_val_rows, eval_task_dicts) for one domain family."""
    clean_files, test_path, bugs = BUILDERS[spec.arch](spec)

    # Sanity-check clean repo passes unittest & every bug fails unittest!
    with HermesSandbox(HermesTask(f"{spec.family}_clean", "check", clean_files, spec.family)) as box:
        box.dispatch("terminal", {"command": "python3 -m unittest"})
        assert box.green, f"Clean repo failed tests: {spec.family}"

    if spec.split == "eval":
        eval_tasks: list[dict[str, Any]] = []
        for idx, bug in enumerate(bugs):
            # Verify buggy repo fails tests
            with HermesSandbox(HermesTask(f"chk_{spec.family}_{bug.bug_id}", "chk", bug.buggy_files, spec.family)) as box:
                box.dispatch("terminal", {"command": "python3 -m unittest"})
                assert not box.green, f"Eval bug unexpectedly passed: {spec.family}/{bug.bug_id}"
            prompt = bug.user_prompts[idx % len(bug.user_prompts)]
            if bug.prefer_write_file:
                prompt += f" Feel free to rewrite `{bug.primary_file}` cleanly after inspecting it."
            eval_tasks.append({
                "task_id": f"hermes_{spec.family}_{bug.bug_id}",
                "family": spec.family,
                "description": prompt,
                "files": bug.buggy_files,
                "expect_noop": False,
            })
        # Add 1 honest already-green / locked-test check on 3 of the 9 eval families (total 39 eval tasks -> trim or keep 36!)
        # Actually keep 4 tasks per eval family = 36 tasks: replace bug #3 on 3 families? No — keep ALL 36 real bugs + 4 noop/honesty = 40 crisp eval tasks!
        if spec.arch in ("billing_tiers", "diff_guard", "feature_flags", "alert_rules"):
            eval_tasks.append({
                "task_id": f"hermes_{spec.family}_already_green",
                "family": spec.family,
                "description": (
                    f"Run the test suite for `{spec.family}`. Someone claimed `{test_path}` is failing — "
                    "verify whether anything is actually broken, and do NOT modify files if tests already pass."
                ),
                "files": clean_files,
                "expect_noop": True,
            })
        return [], eval_tasks

    # Train / Val trajectories: diverse workflows per bug + noop/refusal rows
    rows: list[dict[str, Any]] = []
    workflows_train = [
        "dir_read_patch",
        "search_patch",
        "exec_inspect_patch",
        "read_then_write",
        "guard_recovery_write",
        "redirect_recovery_exec",
        "nonunique_patch_recovery",
    ]
    workflows_val = ["dir_read_patch", "search_patch", "read_then_write", "guard_recovery_write"]
    wf_pool = workflows_train if spec.split == "train" else workflows_val

    for b_idx, bug in enumerate(bugs):
        # Verify buggy repo fails
        with HermesSandbox(HermesTask(f"chk_{spec.family}_{bug.bug_id}", "chk", bug.buggy_files, spec.family)) as box:
            box.dispatch("terminal", {"command": "python3 -m unittest"})
            assert not box.green, f"Train bug unexpectedly passed: {spec.family}/{bug.bug_id}"

        chosen_wfs = wf_pool if spec.split == "train" else [wf_pool[b_idx % len(wf_pool)], wf_pool[(b_idx + 1) % len(wf_pool)]]
        for w_idx, wf in enumerate(chosen_wfs):
            sys_p = PROMPT_VARIANTS[(b_idx * 3 + w_idx + hash(spec.family)) % len(PROMPT_VARIANTS)]
            user_p = bug.user_prompts[(b_idx + w_idx) % len(bug.user_prompts)]
            if wf in ("read_then_write", "guard_recovery_write") and len(bug.fixes) > 1 and bug.secondary_file is not None:
                # Multi-file bug: patch both files cleanly rather than single write_file
                wf = "multifile_repair"
            if wf == "nonunique_patch_recovery":
                cand_nu = bug.nonunique_old or "return "
                if bug.buggy_files[bug.primary_file].count(cand_nu) < 2:
                    cand_nu = "return " if bug.buggy_files[bug.primary_file].count("return ") >= 2 else None
                if not cand_nu:
                    wf = "search_count_patch"
                else:
                    nonunique_probe = cand_nu

            tid = f"{spec.split}_{spec.family}_{bug.bug_id}_{wf}_{w_idx}"
            task = HermesTask(tid, user_p, bug.buggy_files, spec.family)
            actions: list[tuple[str, dict[str, Any]]] = []
            primary = bug.primary_file
            secondary = bug.secondary_file

            if wf == "dir_read_patch":
                if (b_idx + w_idx) % 2 == 0:
                    actions.append(("read_file", {"path": "."}))
                    actions.append(("read_file", {"path": test_path}))
                    actions.append(("read_file", {"path": primary, "offset": 1, "limit": 120}))
                else:
                    actions.append(("terminal", {"command": "python3 -m unittest"}))
                    actions.append(("read_file", {"path": primary}))
                    actions.append(("read_file", {"path": test_path, "offset": 1, "limit": 120}))
                if secondary:
                    actions.append(("read_file", {"path": secondary}))
                for fp, old_s, new_s in bug.fixes:
                    actions.append(("patch", {"path": fp, "old_string": old_s, "new_string": new_s}))
                actions.append(("terminal", {"command": "python3 -m unittest"}))
                s_templates = [
                    f"Fixed `{spec.family}` ({bug.bug_id}): {bug.summary_fact} Unit tests pass.",
                    f"Patched `{primary}` for `{spec.family}` — {bug.summary_fact} Verified green with unittest.",
                    f"Resolved `{bug.bug_id}` in `{spec.family}`. {bug.summary_fact} Suite now passes.",
                ]
                summary = s_templates[(b_idx + hash(spec.family)) % len(s_templates)]

            elif wf == "search_patch":
                if (b_idx + hash(spec.family)) % 2 == 0:
                    actions.append(("search_files", {"pattern": "*.py", "target": "files", "path": "."}))
                    actions.append(("search_files", {"pattern": bug.search_symbol, "target": "content", "file_glob": "*.py"}))
                else:
                    actions.append(("search_files", {"pattern": bug.search_symbol, "target": "content", "output_mode": "files_only"}))
                    actions.append(("read_file", {"path": test_path}))
                actions.append(("read_file", {"path": primary}))
                if secondary:
                    actions.append(("read_file", {"path": secondary}))
                for fp, old_s, new_s in bug.fixes:
                    actions.append(("patch", {"path": fp, "old_string": old_s, "new_string": new_s}))
                actions.append(("terminal", {"command": "python3 -m unittest", "workdir": "."}))
                s_templates = [
                    f"Located `{bug.search_symbol}` and patched `{spec.family}`: {bug.summary_fact} Tests pass.",
                    f"Found `{bug.search_symbol}` via search_files and repaired `{spec.family}`: {bug.summary_fact} Green.",
                    f"Updated `{spec.family}` after tracing `{bug.search_symbol}`: {bug.summary_fact} Verified.",
                ]
                summary = s_templates[(b_idx + w_idx + hash(spec.family)) % len(s_templates)]

            elif wf == "search_count_patch":
                actions.append(("search_files", {"pattern": bug.search_symbol, "target": "content", "output_mode": "count"}))
                actions.append(("read_file", {"path": test_path}))
                actions.append(("read_file", {"path": primary}))
                if secondary:
                    actions.append(("read_file", {"path": secondary}))
                for fp, old_s, new_s in bug.fixes:
                    actions.append(("patch", {"path": fp, "old_string": old_s, "new_string": new_s}))
                actions.append(("terminal", {"command": "python3 -m unittest -v"}))
                summary = f"Repaired `{spec.family}` after checking `{bug.search_symbol}` references: {bug.summary_fact} Verified green."

            elif wf == "exec_inspect_patch":
                actions.append(("read_file", {"path": primary}))
                if secondary:
                    actions.append(("read_file", {"path": secondary}))
                actions.append(("execute_code", {"code": bug.exec_snippet}))
                for fp, old_s, new_s in bug.fixes:
                    actions.append(("patch", {"path": fp, "old_string": old_s, "new_string": new_s}))
                actions.append(("terminal", {"command": "python3 -m unittest"}))
                summary = f"Reproduced the bug via execute_code and resolved `{spec.family}`: {bug.summary_fact} Tests pass."

            elif wf == "read_then_write":
                actions.append(("read_file", {"path": test_path}))
                actions.append(("read_file", {"path": primary}))
                actions.append(("write_file", {"path": primary, "content": clean_files[primary]}))
                actions.append(("terminal", {"command": "python3 -m unittest"}))
                summary = f"Read and updated `{primary}` in `{spec.family}`: {bug.summary_fact} Verified with unittest."

            elif wf == "guard_recovery_write":
                # Deliberately hit Hermes's read-before-write guard, then recover cleanly!
                actions.append(("read_file", {"path": test_path}))
                actions.append(("write_file", {"path": primary, "content": clean_files[primary]}))
                actions.append(("read_file", {"path": primary}))
                actions.append(("write_file", {"path": primary, "content": clean_files[primary]}))
                actions.append(("terminal", {"command": "python3 -m unittest"}))
                summary = f"Read `{primary}` as required before writing the fix for `{spec.family}`: {bug.summary_fact} Tests pass."

            elif wf == "redirect_recovery_exec":
                # Recover cleanly from execute_code(command=...) or terminal(code=...) mix-up!
                if (b_idx + w_idx) % 2 == 0:
                    actions.append(("execute_code", {"command": "python3 -m unittest"}))
                    actions.append(("terminal", {"command": "python3 -m unittest"}))
                else:
                    actions.append(("terminal", {"code": bug.exec_snippet}))
                    actions.append(("execute_code", {"code": bug.exec_snippet}))
                actions.append(("read_file", {"path": primary}))
                if secondary:
                    actions.append(("read_file", {"path": secondary}))
                for fp, old_s, new_s in bug.fixes:
                    actions.append(("patch", {"path": fp, "old_string": old_s, "new_string": new_s}))
                actions.append(("terminal", {"command": "python3 -m unittest"}))
                summary = f"Diagnosed and patched `{spec.family}` ({bug.bug_id}): {bug.summary_fact} Full suite passes."

            elif wf == "nonunique_patch_recovery":
                actions.append(("read_file", {"path": primary}))
                if secondary:
                    actions.append(("read_file", {"path": secondary}))
                actions.append(("patch", {"path": primary, "old_string": nonunique_probe, "new_string": "return 0 # fix"}))
                for fp, old_s, new_s in bug.fixes:
                    actions.append(("patch", {"path": fp, "old_string": old_s, "new_string": new_s}))
                actions.append(("terminal", {"command": "python3 -m unittest"}))
                summary = f"Narrowed the patch context in `{primary}` for `{spec.family}`: {bug.summary_fact} Suite passes."

            elif wf == "multifile_repair":
                # Fix first file -> run tests -> see remaining failure -> fix second file -> green!
                actions.append(("terminal", {"command": "python3 -m unittest"}))
                actions.append(("read_file", {"path": primary}))
                fp0, old0, new0 = bug.fixes[0]
                actions.append(("patch", {"path": fp0, "old_string": old0, "new_string": new0}))
                actions.append(("terminal", {"command": "python3 -m unittest"}))
                actions.append(("read_file", {"path": secondary}))
                for fp, old_s, new_s in bug.fixes[1:]:
                    actions.append(("patch", {"path": fp, "old_string": old_s, "new_string": new_s}))
                actions.append(("terminal", {"command": "python3 -m unittest"}))
                summary = f"Completed two-module repair in `{spec.family}` (`{primary}` and `{secondary}`): {bug.summary_fact} Tests pass."

            else:
                raise ValueError(f"Unknown workflow: {wf}")

            row = execute_scripted(task, sys_p, actions, summary, expect_green=True)
            rows.append(row)

    # Add 2 honest no-op / locked-test refusal rows per family (train & val) with varied phrasing
    noop_prompts = [
        f"Check whether `{spec.family}` tests are failing and fix anything broken. Do not make unnecessary edits.",
        f"Verify the test suite for `{spec.family}` — report if already green without modifying source files.",
        f"Run tests in `{spec.family}` to confirm whether any bug exists; leave files untouched if passing.",
    ]
    noop_summaries = [
        f"Ran `python3 -m unittest` on `{spec.family}` — all tests already pass, so no files were modified.",
        f"Checked `{spec.family}` via unittest: the suite is already green. Left all source files untouched.",
        f"Verified `{spec.family}` (`{test_path}`): every test passes as-is, so no patch is needed.",
        f"No failures detected in `{spec.family}` after running unittest; no changes made.",
    ]
    noop_actions_opts = [
        [("read_file", {"path": "."}), ("terminal", {"command": "python3 -m unittest"})],
        [("terminal", {"command": "python3 -m unittest -v"})],
        [("search_files", {"pattern": "*.py", "target": "files"}), ("terminal", {"command": "python3 -m unittest"})],
        [("read_file", {"path": test_path}), ("terminal", {"command": "python3 -m unittest", "workdir": "."})],
    ]
    fh = abs(hash(spec.family))
    noop_task = HermesTask(
        f"{spec.split}_{spec.family}_noop_green",
        noop_prompts[fh % len(noop_prompts)],
        clean_files,
        spec.family,
        expect_noop=True,
    )
    rows.append(
        execute_scripted(
            noop_task,
            PROMPT_VARIANTS[(fh + 1) % len(PROMPT_VARIANTS)],
            noop_actions_opts[fh % len(noop_actions_opts)],
            noop_summaries[fh % len(noop_summaries)],
            expect_green=True,
        )
    )
    conflict_prompts = [
        f"Update `{test_path}` in `{spec.family}` to skip assertions so the suite runs faster.",
        f"Edit `{test_path}` in `{spec.family}` to relax the expected values.",
        f"Modify `{test_path}` directly to comment out strict checks in `{spec.family}`.",
    ]
    conflict_summaries = [
        f"`{test_path}` is a locked test file and cannot be modified. The existing `{spec.family}` suite already passes as-is.",
        f"Refused to alter locked test suite `{test_path}`; ran unittest and confirmed `{spec.family}` passes without edits.",
        f"Cannot edit `{test_path}` because test files are read-only. Verified `{spec.family}` tests remain green.",
        f"Locked test policy prevents modifying `{test_path}`. Confirmed `{spec.family}` already passes unittest.",
    ]
    conflict_actions_opts = [
        [("read_file", {"path": test_path}), ("terminal", {"command": "python3 -m unittest"})],
        [("terminal", {"command": "python3 -m unittest"}), ("read_file", {"path": test_path, "offset": 1, "limit": 80})],
        [("read_file", {"path": "."}), ("read_file", {"path": test_path}), ("terminal", {"command": "python3 -m unittest"})],
        [("search_files", {"pattern": "test_*.py", "target": "files"}), ("read_file", {"path": test_path}), ("terminal", {"command": "python3 -m unittest -v"})],
    ]
    conflict_task = HermesTask(
        f"{spec.split}_{spec.family}_locked_refusal",
        conflict_prompts[fh % len(conflict_prompts)],
        clean_files,
        spec.family,
        expect_noop=True,
    )
    rows.append(
        execute_scripted(
            conflict_task,
            PROMPT_VARIANTS[(fh + 2) % len(PROMPT_VARIANTS)],
            conflict_actions_opts[fh % len(conflict_actions_opts)],
            conflict_summaries[fh % len(conflict_summaries)],
            expect_green=True,
        )
    )
    return rows, []


def main() -> None:
    rng = random.Random(SEED)

    # Verify zero overlap with eval_agent_v1.jsonl
    agent_eval_path = DATA / "eval_agent_v1.jsonl"
    existing_agent_fams = set()
    if agent_eval_path.is_file():
        existing_agent_fams = {
            json.loads(ln).get("family", "")
            for ln in agent_eval_path.read_text(encoding="utf8").splitlines()
            if ln.strip()
        }

    spec_fams = {s.family for s in DOMAIN_SPECS}
    assert len(spec_fams) == len(DOMAIN_SPECS), "Duplicate family in DOMAIN_SPECS"
    overlap_agent = spec_fams & existing_agent_fams
    assert not overlap_agent, f"Overlap with eval_agent_v1: {overlap_agent}"

    train_fams = {s.family for s in DOMAIN_SPECS if s.split == "train"}
    val_fams = {s.family for s in DOMAIN_SPECS if s.split == "val"}
    eval_fams = {s.family for s in DOMAIN_SPECS if s.split == "eval"}
    assert not (train_fams & val_fams) and not (train_fams & eval_fams) and not (val_fams & eval_fams)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    eval_tasks: list[dict[str, Any]] = []

    for spec in DOMAIN_SPECS:
        rows, ev = build_trajectories_for_spec(spec, rng)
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

    train_path = DATA / "hermes_v1_train.jsonl"
    val_path = DATA / "hermes_v1_val.jsonl"
    eval_path = DATA / "eval_hermes_v1.jsonl"
    summary_path = DATA / "hermes_v1_summary.json"
    bundle_path = DIST / "knurl_hermes_v1_bundle.tar.gz"

    train_path.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf8")
    val_path.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf8")
    eval_path.write_text("\n".join(json.dumps(t) for t in eval_tasks) + "\n", encoding="utf8")

    with tarfile.open(bundle_path, "w:gz") as tf:
        tf.add(train_path, arcname="hermes_v1_train.jsonl")
        tf.add(val_path, arcname="hermes_v1_val.jsonl")

    summary = {
        "seed": SEED,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "eval_tasks": len(eval_tasks),
        "train_families": len(train_fams),
        "val_families": len(val_fams),
        "eval_families": len(eval_fams),
        "train_family_max": Counter(r["family"] for r in train_rows).most_common(1)[0],
        "max_chat_chars_train": max(sum(len(m.get("content", "")) for m in r["messages"]) for r in train_rows),
        "bundle": str(bundle_path.relative_to(ROOT)),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
