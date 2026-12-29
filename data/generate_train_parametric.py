"""Generate and compiler-verify 2,500–3,000+ diverse parametric Rust training tasks.

Builds 47 distinct Rust bug-pattern families across all 7 categories:
  1. ownership_borrow   (8 families, ~500 tasks)
  2. lifetimes          (7 families, ~400 tasks)
  3. async_traits       (6 families, ~350 tasks)
  4. type_ergonomics    (7 families, ~350 tasks)
  5. tokio_async        (8 families, ~450 tasks)
  6. serde_error_crates (6 families, ~350 tasks)
  7. hard_rust_patterns (5 families, ~300 tasks)

Each family is parametrized over multiple structural/behavioral sub-variants and
20 distinct domain themes so generated tasks vary in data structures, types,
arities, control flow, error variants, and domain semantics — with zero overlap
with `generate_eval_rust_v1.py`, `eval_v2_*.py`, or `exercism-rust`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.cargo_templates import (  # noqa: F401
    COMMON_CARGO_TOML,
    ERRORS_CARGO_TOML,
    ITERTOOLS_CARGO_TOML,
    SERDE_CARGO_TOML,
    STD_CARGO_TOML,
    TOKIO_CARGO_TOML,
)
from verifier.parallel import verify_tasks_parallel
from verifier.rust_sandbox import DEFAULT_TARGET_DIR, RustTask


@dataclass(frozen=True)
class DomainTheme:
    domain: str
    entity: str
    item: str
    field_a: str
    field_b: str
    metric: str
    prefix: str
    sep_char: str
    sep_str: str
    words: tuple[str, str, str, str]
    nums: tuple[int, int, int, int]


DOMAIN_THEMES: tuple[DomainTheme, ...] = (
    DomainTheme("telemetry", "BeaconSpan", "sample", "trace_key", "region", "latency_ms", "tel", ':', "::", ("ingest", "probe", "edge", "collector"), (12, 27, 45, 80)),
    DomainTheme("billing", "ChargeLine", "invoice", "acct_code", "currency", "cents", "bil", '|', "||", ("starter", "pro", "overage", "credit"), (150, 420, 990, 2500)),
    DomainTheme("routing", "GatewayRule", "route", "zone_id", "upstream", "weight", "rte", '/', "//", ("alpha", "canary", "primary", "fallback"), (10, 25, 60, 100)),
    DomainTheme("inventory", "StockLot", "parcel", "sku_code", "aisle", "qty", "inv", '-', "--", ("bolts", "valves", "gaskets", "bearings"), (4, 18, 35, 90)),
    DomainTheme("scheduling", "LeaseSlot", "job", "runner_id", "queue_tag", "priority", "sch", ':', "::", ("nightly", "backfill", "compact", "vacuum"), (2, 7, 15, 30)),
    DomainTheme("caching", "ShardPage", "slot", "ns_key", "tier", "ttl_sec", "cch", '/', "//", ("hot", "warm", "cold", "pinned"), (30, 120, 300, 900)),
    DomainTheme("pipelines", "StageBatch", "artifact", "step_tag", "codec", "row_cnt", "pip", '|', "||", ("extract", "clean", "enrich", "publish"), (8, 32, 64, 128)),
    DomainTheme("auth", "ClaimGrant", "session", "subject", "scope", "exp_sec", "ath", ':', "::", ("reader", "writer", "auditor", "operator"), (60, 180, 600, 3600)),
    DomainTheme("metrics", "SeriesGauge", "point", "series_id", "unit", "reading", "mtr", '=', "==", ("cpu", "rss", "iops", "qps"), (5, 19, 51, 97)),
    DomainTheme("parser", "ClauseNode", "lexeme", "rule_name", "grammar", "span_len", "prs", ';', ";;", ("ident", "number", "literal", "operator"), (3, 9, 21, 48)),
    DomainTheme("graph", "FrontierEdge", "vertex", "node_key", "cluster", "hop_cost", "grp", '-', "--", ("root", "hub", "bridge", "leaf"), (6, 14, 29, 55)),
    DomainTheme("ledger", "JournalEntry", "posting", "book_id", "memo", "delta", "ldg", '|', "||", ("payroll", "clearing", "escrow", "reserve"), (50, 175, 320, 840)),
    DomainTheme("worker_pool", "DispatchTask", "permit", "pool_key", "lane", "load_pts", "wrk", ':', "::", ("fast", "bulk", "retry", "drain"), (11, 22, 44, 88)),
    DomainTheme("config", "ProfileFlag", "setting", "env_key", "section", "cap_val", "cfg", '=', "==", ("timeout", "retries", "max_conn", "buf_kb"), (16, 48, 96, 256)),
    DomainTheme("search", "FacetHit", "snippet", "corpus_id", "term", "rank_pts", "src", '/', "//", ("rust", "tokio", "serde", "async"), (13, 37, 73, 149)),
    DomainTheme("queue", "TopicFrame", "packet", "broker_id", "channel", "offset", "que", ':', "::", ("orders", "events", "alerts", "audits"), (101, 204, 309, 412)),
    DomainTheme("registry", "CatalogRev", "manifest", "svc_name", "release", "replicas", "reg", '-', "--", ("gateway", "indexer", "planner", "billing"), (2, 5, 9, 17)),
    DomainTheme("compiler", "IrUnit", "symbol", "mod_path", "target", "line_no", "cmp", ':', "::", ("mir", "hir", "codegen", "linker"), (24, 68, 115, 240)),
    DomainTheme("storage", "WalSegment", "chunk", "vol_name", "format", "byte_len", "stg", '/', "//", ("block", "journal", "index", "manifest"), (256, 512, 1024, 2048)),
    DomainTheme("stream", "WindowMark", "frame", "stream_id", "codec", "seq_no", "stm", '|', "||", ("tick", "bar", "candle", "summary"), (7, 23, 41, 79)),
)

# Relative target weights matching brief (~500, 400, 350, 350, 450, 350, 300 = 2700)
CATEGORY_WEIGHTS: dict[str, int] = {
    "ownership_borrow": 500,
    "lifetimes": 400,
    "async_traits": 350,
    "type_ergonomics": 350,
    "tokio_async": 450,
    "serde_error_crates": 350,
    "hard_rust_patterns": 300,
}


@dataclass(frozen=True)
class FamilySpec:
    family_id: str
    category: str
    cargo_toml: str
    num_subvariants: int
    builder: Callable[[DomainTheme, int, int], RustTask]


def _make_task(
    *,
    task_id: str,
    category: str,
    error_code: str,
    description: str,
    cargo_toml: str,
    broken_code: str,
    reference_solution: str,
    test_code: str,
) -> RustTask:
    return RustTask(
        task_id=task_id,
        category=category,
        error_code=error_code,
        description=description,
        cargo_toml=cargo_toml,
        broken_code=broken_code.strip() + "\n",
        reference_solution=reference_solution.strip() + "\n",
        test_code=test_code.strip() + "\n",
        source="parametric_train",
        license="Apache-2.0",
    )


# =============================================================================
# CATEGORY 1: ownership_borrow (8 families)
# =============================================================================


def fam_own_moved_string(d: DomainTheme, sub: int, salt: int) -> RustTask:
    w0, w1, w2, w3 = d.words
    if sub == 0:
        fn = f"{d.domain}_format_{d.item}_len_{salt}"
        sep = d.sep_str
        desc = f"Use of moved String when measuring {d.domain} {d.item} length"
        broken = f"""
/// Format a {d.domain} {d.item} with a prefix and return the formatted string plus its byte length.
pub fn {fn}(prefix: &str, {d.field_a}: String) -> (String, usize) {{
    let combined = format!("{{prefix}}{sep}{{{d.field_a}}}");
    let owned = combined;
    let byte_len = combined.len();
    (owned, byte_len)
}}
"""
        ref = f"""
/// Format a {d.domain} {d.item} with a prefix and return the formatted string plus its byte length.
pub fn {fn}(prefix: &str, {d.field_a}: String) -> (String, usize) {{
    let combined = format!("{{prefix}}{sep}{{{d.field_a}}}");
    let byte_len = combined.len();
    (combined, byte_len)
}}
"""
        expected_1 = f"{d.prefix}{sep}{w0}"
        expected_2 = f"{d.prefix}{sep}"
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}("{d.prefix}", "{w0}".into()), ("{expected_1}".into(), {len(expected_1)}));
    assert_eq!({fn}("{d.prefix}", String::new()), ("{expected_2}".into(), {len(expected_2)}));
}}
"""
    elif sub == 1:
        fn = f"{d.domain}_label_{d.item}s_{salt}"
        sep = d.sep_char
        desc = f"Owned String prefix moved inside loop across {d.domain} {d.item}s"
        broken = f"""
/// Prefix each {d.domain} {d.item} label with `ns` separated by '{sep}'.
pub fn {fn}(ns: String, items: &[&str]) -> Vec<String> {{
    let mut out = Vec::with_capacity(items.len());
    for item in items {{
        let mut line = ns;
        line.push('{sep}');
        line.push_str(item);
        out.push(line);
    }}
    out
}}
"""
        ref = f"""
/// Prefix each {d.domain} {d.item} label with `ns` separated by '{sep}'.
pub fn {fn}(ns: String, items: &[&str]) -> Vec<String> {{
    items.iter().map(|item| format!("{{ns}}{sep}{{item}}")).collect()
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let res = {fn}("{d.prefix}".into(), &["{w0}", "{w1}", "{w2}"]);
    assert_eq!(res, vec!["{d.prefix}{sep}{w0}", "{d.prefix}{sep}{w1}", "{d.prefix}{sep}{w2}"]);
    assert!({fn}("{d.prefix}".into(), &[]).is_empty());
}}
"""
    else:
        fn = f"{d.domain}_archive_{d.item}_{salt}"
        pfx = f"{d.prefix}-"
        desc = f"String moved into Vec before inspecting length and prefix in {d.domain}"
        broken = f"""
/// Push `{d.field_a}` into `archive` and return its length and whether it starts with `"{pfx}"`.
pub fn {fn}(archive: &mut Vec<String>, {d.field_a}: String) -> (usize, bool) {{
    archive.push({d.field_a});
    ({d.field_a}.len(), {d.field_a}.starts_with("{pfx}"))
}}
"""
        ref = f"""
/// Push `{d.field_a}` into `archive` and return its length and whether it starts with `"{pfx}"`.
pub fn {fn}(archive: &mut Vec<String>, {d.field_a}: String) -> (usize, bool) {{
    let len = {d.field_a}.len();
    let matched = {d.field_a}.starts_with("{pfx}");
    archive.push({d.field_a});
    (len, matched)
}}
"""
        s1 = f"{pfx}{w0}"
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let mut buf = Vec::new();
    assert_eq!({fn}(&mut buf, "{s1}".into()), ({len(s1)}, true));
    assert_eq!({fn}(&mut buf, "{w3}".into()), ({len(w3)}, false));
    assert_eq!(buf.len(), 2);
}}
"""
    return _make_task(
        task_id=f"p_own_str_{d.domain}_v{sub}_s{salt}",
        category="ownership_borrow",
        error_code="E0382",
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_own_moved_vec_struct(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, n3 = d.nums
    w0, w1, w2, _ = d.words
    if sub == 0:
        fn = f"{d.domain}_filtered_{d.metric}_{salt}"
        floor = n1 + salt
        desc = f"Vec moved in for-loop before reading length in {d.domain}"
        broken = f"""
/// Sum all {d.domain} {d.metric} values >= {floor} and return `(sum, total_input_count)`.
pub fn {fn}(values: Vec<i64>) -> (i64, usize) {{
    let mut total = 0;
    for v in values {{
        if v >= {floor} {{
            total += v;
        }}
    }}
    (total, values.len())
}}
"""
        ref = f"""
/// Sum all {d.domain} {d.metric} values >= {floor} and return `(sum, total_input_count)`.
pub fn {fn}(values: Vec<i64>) -> (i64, usize) {{
    let mut total = 0;
    for &v in &values {{
        if v >= {floor} {{
            total += v;
        }}
    }}
    (total, values.len())
}}
"""
        vals = [n0, n1 + salt, n2 + salt, n3]
        expected_sum = sum(v for v in vals if v >= floor)
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(vec!{vals}), ({expected_sum}, 4));
    assert_eq!({fn}(vec![]), (0, 0));
}}
"""
    elif sub == 1:
        st = f"{d.entity}Info{salt}"
        fn = f"{d.domain}_extract_and_format_{salt}"
        desc = f"Partial move of {st} field before borrowing whole struct"
        broken = f"""
/// A {d.domain} entity holding `{d.field_a}`, `{d.field_b}`, and `{d.metric}`.
pub struct {st} {{
    pub {d.field_a}: String,
    pub {d.field_b}: String,
    pub {d.metric}: u32,
}}

fn describe_entity(item: &{st}) -> String {{
    format!("{{}}#{{}}={{}}", item.{d.field_a}, item.{d.field_b}, item.{d.metric})
}}

/// Return the owned `{d.field_a}` and a formatted summary of the full `{st}`.
pub fn {fn}(item: {st}) -> (String, String) {{
    let primary = item.{d.field_a};
    let summary = describe_entity(&item);
    (primary, summary)
}}
"""
        ref = f"""
/// A {d.domain} entity holding `{d.field_a}`, `{d.field_b}`, and `{d.metric}`.
pub struct {st} {{
    pub {d.field_a}: String,
    pub {d.field_b}: String,
    pub {d.metric}: u32,
}}

fn describe_entity(item: &{st}) -> String {{
    format!("{{}}#{{}}={{}}", item.{d.field_a}, item.{d.field_b}, item.{d.metric})
}}

/// Return the owned `{d.field_a}` and a formatted summary of the full `{st}`.
pub fn {fn}(item: {st}) -> (String, String) {{
    let summary = describe_entity(&item);
    let primary = item.{d.field_a};
    (primary, summary)
}}
"""
        tests = f"""
use knurl_task::{{{st}, {fn}}};

#[test]
fn test_{fn}() {{
    let e = {st} {{
        {d.field_a}: "{w0}".into(),
        {d.field_b}: "{w1}".into(),
        {d.metric}: {n2},
    }};
    assert_eq!({fn}(e), ("{w0}".into(), "{w0}#{w1}={n2}".into()));
}}
"""
    else:
        fn = f"{d.domain}_unique_{d.item}_ratio_{salt}"
        desc = f"Vec<String> moved into BTreeSet before reading original count in {d.domain}"
        broken = f"""
use std::collections::BTreeSet;

/// Count total and unique {d.domain} {d.item} names.
pub fn {fn}(names: Vec<String>) -> (usize, usize) {{
    let distinct: BTreeSet<String> = names.into_iter().collect();
    (names.len(), distinct.len())
}}
"""
        ref = f"""
use std::collections::BTreeSet;

/// Count total and unique {d.domain} {d.item} names.
pub fn {fn}(names: Vec<String>) -> (usize, usize) {{
    let total = names.len();
    let distinct: BTreeSet<String> = names.into_iter().collect();
    (total, distinct.len())
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let input = vec!["{w0}".into(), "{w1}".into(), "{w0}".into(), "{w2}".into()];
    assert_eq!({fn}(input), (4, 3));
    assert_eq!({fn}(vec![]), (0, 0));
}}
"""
    return _make_task(
        task_id=f"p_own_vec_{d.domain}_v{sub}_s{salt}",
        category="ownership_borrow",
        error_code="E0382",
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_own_borrow_across_mut(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, n3 = d.nums
    w0, w1, _, _ = d.words
    if sub == 0:
        fn = f"{d.domain}_extend_head_{salt}"
        delta = (salt + 1) * 5
        desc = f"Immutable slice borrow held across Vec::push in {d.domain}"
        broken = f"""
/// If `values` is non-empty, append `first + {delta}` and return the original first element.
pub fn {fn}(values: &mut Vec<i64>) -> Option<i64> {{
    if let Some(first) = values.first() {{
        values.push(*first + {delta});
        Some(*first)
    }} else {{
        None
    }}
}}
"""
        ref = f"""
/// If `values` is non-empty, append `first + {delta}` and return the original first element.
pub fn {fn}(values: &mut Vec<i64>) -> Option<i64> {{
    let first = *values.first()?;
    values.push(first + {delta});
    Some(first)
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let mut v = vec![{n0}, {n1}];
    assert_eq!({fn}(&mut v), Some({n0}));
    assert_eq!(v, vec![{n0}, {n1}, {n0 + delta}]);
    let mut empty = Vec::new();
    assert_eq!({fn}(&mut empty), None);
}}
"""
    elif sub == 1:
        fn = f"{d.domain}_clone_entry_{salt}"
        desc = f"HashMap immutable borrow held across insert in {d.domain}"
        broken = f"""
use std::collections::HashMap;

/// Copy `{d.domain}` entry at `src` into `dst` prefixed with `"{d.prefix}:"`, returning original length.
pub fn {fn}(map: &mut HashMap<String, String>, src: &str, dst: &str) -> usize {{
    if let Some(val) = map.get(src) {{
        map.insert(dst.to_string(), format!("{d.prefix}:{{val}}"));
        val.len()
    }} else {{
        0
    }}
}}
"""
        ref = f"""
use std::collections::HashMap;

/// Copy `{d.domain}` entry at `src` into `dst` prefixed with `"{d.prefix}:"`, returning original length.
pub fn {fn}(map: &mut HashMap<String, String>, src: &str, dst: &str) -> usize {{
    if let Some(val) = map.get(src).cloned() {{
        let orig_len = val.len();
        map.insert(dst.to_string(), format!("{d.prefix}:{{val}}"));
        orig_len
    }} else {{
        0
    }}
}}
"""
        tests = f"""
use std::collections::HashMap;
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let mut m = HashMap::new();
    m.insert("{w0}".into(), "{w1}".into());
    assert_eq!({fn}(&mut m, "{w0}", "copy"), {len(w1)});
    assert_eq!(m.get("copy").map(String::as_str), Some("{d.prefix}:{w1}"));
    assert_eq!({fn}(&mut m, "missing", "copy2"), 0);
}}
"""
    elif sub == 2:
        fn = f"{d.domain}_echo_prefix_{salt}"
        sep = d.sep_char
        desc = f"String slice held across push_str mutation in {d.domain}"
        broken = f"""
/// Append '{sep}' followed by the first `limit` bytes of `buf` onto `buf`.
pub fn {fn}(buf: &mut String, limit: usize) {{
    let head = &buf[..limit.min(buf.len())];
    buf.push('{sep}');
    buf.push_str(head);
}}
"""
        ref = f"""
/// Append '{sep}' followed by the first `limit` bytes of `buf` onto `buf`.
pub fn {fn}(buf: &mut String, limit: usize) {{
    let head = buf[..limit.min(buf.len())].to_string();
    buf.push('{sep}');
    buf.push_str(&head);
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let mut s = "{w0}{w1}".to_string();
    {fn}(&mut s, 3);
    assert_eq!(s, "{w0}{w1}{sep}{(w0 + w1)[:3]}");
}}
"""
    else:
        st = f"{d.entity}Log{salt}"
        thresh = n1
        desc = f"Iterating &self.entries while mutating self.entries in {st}"
        broken = f"""
/// Stateful {d.domain} log storing `{d.metric}` observations.
#[derive(Debug, Default)]
pub struct {st} {{
    entries: Vec<i64>,
}}

impl {st} {{
    /// Create an empty `{st}`.
    pub fn new() -> Self {{
        Self::default()
    }}

    /// Record a new `{d.metric}` value.
    pub fn push_val(&mut self, v: i64) {{
        self.entries.push(v);
    }}

    /// For every entry strictly greater than {thresh}, append `entry - {thresh}`.
    pub fn spill_excess(&mut self) {{
        for &v in &self.entries {{
            if v > {thresh} {{
                self.entries.push(v - {thresh});
            }}
        }}
    }}

    /// View all stored entries.
    pub fn as_slice(&self) -> &[i64] {{
        &self.entries
    }}
}}
"""
        ref = f"""
/// Stateful {d.domain} log storing `{d.metric}` observations.
#[derive(Debug, Default)]
pub struct {st} {{
    entries: Vec<i64>,
}}

impl {st} {{
    /// Create an empty `{st}`.
    pub fn new() -> Self {{
        Self::default()
    }}

    /// Record a new `{d.metric}` value.
    pub fn push_val(&mut self, v: i64) {{
        self.entries.push(v);
    }}

    /// For every entry strictly greater than {thresh}, append `entry - {thresh}`.
    pub fn spill_excess(&mut self) {{
        let extras: Vec<i64> = self
            .entries
            .iter()
            .copied()
            .filter(|&v| v > {thresh})
            .map(|v| v - {thresh})
            .collect();
        self.entries.extend(extras);
    }}

    /// View all stored entries.
    pub fn as_slice(&self) -> &[i64] {{
        &self.entries
    }}
}}
"""
        tests = f"""
use knurl_task::{st};

#[test]
fn test_{st.lower()}() {{
    let mut log = {st}::new();
    log.push_val({n0});
    log.push_val({n2});
    log.push_val({n3});
    log.spill_excess();
    assert_eq!(log.as_slice(), &[{n0}, {n2}, {n3}, {n2 - thresh}, {n3 - thresh}]);
}}
"""
    return _make_task(
        task_id=f"p_own_mut_{d.domain}_v{sub}_s{salt}",
        category="ownership_borrow",
        error_code="E0502",
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_own_dangling_local_borrow(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, _, _ = d.nums
    w0, w1, w2, _ = d.words
    if sub == 0:
        fn = f"{d.domain}_effective_len_{salt}"
        desc = f"Dangling &str borrow to inner-scope fallback String in {d.domain}"
        broken = f"""
/// Measure the trimmed `{d.field_a}`, substituting `"{d.prefix}-none"` when blank.
pub fn {fn}(raw: &str) -> usize {{
    let chosen: &str;
    if raw.trim().is_empty() {{
        let fallback = "{d.prefix}-none".to_string();
        chosen = &fallback;
    }} else {{
        chosen = raw.trim();
    }}
    chosen.len() + chosen.bytes().filter(|&b| b == b'-').count()
}}
"""
        ref = f"""
/// Measure the trimmed `{d.field_a}`, substituting `"{d.prefix}-none"` when blank.
pub fn {fn}(raw: &str) -> usize {{
    let chosen = if raw.trim().is_empty() {{
        "{d.prefix}-none".to_string()
    }} else {{
        raw.trim().to_string()
    }};
    chosen.len() + chosen.bytes().filter(|&b| b == b'-').count()
}}
"""
        fb = f"{d.prefix}-none"
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}("   "), {len(fb) + 1});
    assert_eq!({fn}("  {w0}-{w1} "), {len(w0) + len(w1) + 2});
}}
"""
    elif sub == 1:
        fn = f"{d.domain}_normalize_join_{salt}"
        sep = d.sep_str
        desc = f"Vec<&str> holding references to loop-local lowered Strings in {d.domain}"
        broken = f"""
/// Trim, lowercase, drop empty {d.domain} labels, and join with `"{sep}"`.
pub fn {fn}(items: &[&str]) -> String {{
    let mut kept: Vec<&str> = Vec::new();
    for item in items {{
        let cleaned = item.trim().to_lowercase();
        if !cleaned.is_empty() {{
            kept.push(&cleaned);
        }}
    }}
    kept.join("{sep}")
}}
"""
        ref = f"""
/// Trim, lowercase, drop empty {d.domain} labels, and join with `"{sep}"`.
pub fn {fn}(items: &[&str]) -> String {{
    let mut kept: Vec<String> = Vec::new();
    for item in items {{
        let cleaned = item.trim().to_lowercase();
        if !cleaned.is_empty() {{
            kept.push(cleaned);
        }}
    }}
    kept.join("{sep}")
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let res = {fn}(&[" {w0.upper()} ", "  ", "{w1.capitalize()}", "{w2}"]);
    assert_eq!(res, "{w0}{sep}{w1}{sep}{w2}");
}}
"""
    else:
        fn = f"{d.domain}_default_series_sum_{salt}"
        step = salt + 3
        desc = f"Slice borrowing local fallback array inside if branch in {d.domain}"
        broken = f"""
/// Sum `values`, or `[base, base + {step}, base + {step * 2}]` when `values` is empty.
pub fn {fn}(values: &[i64], base: i64) -> i64 {{
    let view: &[i64] = if values.is_empty() {{
        let fallback = [base, base + {step}, base + {step * 2}];
        &fallback
    }} else {{
        values
    }};
    view.iter().sum()
}}
"""
        ref = f"""
/// Sum `values`, or `[base, base + {step}, base + {step * 2}]` when `values` is empty.
pub fn {fn}(values: &[i64], base: i64) -> i64 {{
    let fallback = [base, base + {step}, base + {step * 2}];
    let view: &[i64] = if values.is_empty() {{
        &fallback
    }} else {{
        values
    }};
    view.iter().sum()
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(&[], {n0}), {n0 * 3 + step * 3});
    assert_eq!({fn}(&[{n0}, {n1}], 99), {n0 + n1});
}}
"""
    return _make_task(
        task_id=f"p_own_dang_{d.domain}_v{sub}_s{salt}",
        category="ownership_borrow",
        error_code="E0597",
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_own_move_while_borrowed(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, _ = d.nums
    w0, w1, _, _ = d.words
    if sub == 0:
        fn = f"{d.domain}_store_and_preview_{salt}"
        desc = f"Moving String into Vec while slice preview is borrowed in {d.domain}"
        broken = f"""
/// Push `text` into `store` and return its first `width` bytes uppercased.
pub fn {fn}(store: &mut Vec<String>, text: String, width: usize) -> String {{
    let preview = &text[..text.len().min(width)];
    store.push(text);
    preview.to_uppercase()
}}
"""
        ref = f"""
/// Push `text` into `store` and return its first `width` bytes uppercased.
pub fn {fn}(store: &mut Vec<String>, text: String, width: usize) -> String {{
    let out = text[..text.len().min(width)].to_uppercase();
    store.push(text);
    out
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let mut store = Vec::new();
    assert_eq!({fn}(&mut store, "{w0}".into(), 3), "{w0[:3].upper()}");
    assert_eq!(store, vec!["{w0}"]);
}}
"""
    elif sub == 1:
        fn = f"{d.domain}_head_and_absorb_{salt}"
        desc = f"Moving Vec into helper while reference to first element is live in {d.domain}"
        broken = f"""
fn absorb_sum(items: Vec<i64>) -> i64 {{
    items.into_iter().sum()
}}

/// Return `(first_or_zero, sum)` for a {d.domain} `{d.metric}` batch.
pub fn {fn}(data: Vec<i64>) -> (i64, i64) {{
    let head = data.first();
    let total = absorb_sum(data);
    (head.copied().unwrap_or(0), total)
}}
"""
        ref = f"""
fn absorb_sum(items: Vec<i64>) -> i64 {{
    items.into_iter().sum()
}}

/// Return `(first_or_zero, sum)` for a {d.domain} `{d.metric}` batch.
pub fn {fn}(data: Vec<i64>) -> (i64, i64) {{
    let head = data.first().copied().unwrap_or(0);
    let total = absorb_sum(data);
    (head, total)
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(vec![{n0}, {n1}, {n2}]), ({n0}, {n0 + n1 + n2}));
    assert_eq!({fn}(vec![]), (0, 0));
}}
"""
    else:
        st = f"{d.entity}Ticket{salt}"
        fn = f"{d.domain}_stash_ticket_{salt}"
        desc = f"Moving {st} into archive Vec while field &str is still borrowed"
        broken = f"""
/// A {d.domain} ticket storing `{d.field_a}` and `{d.metric}`.
pub struct {st} {{
    pub {d.field_a}: String,
    pub {d.metric}: u64,
}}

/// Move `ticket` into `archive` and return the byte length of its `{d.field_a}`.
pub fn {fn}(archive: &mut Vec<{st}>, ticket: {st}) -> usize {{
    let name_ref = ticket.{d.field_a}.as_str();
    archive.push(ticket);
    name_ref.len()
}}
"""
        ref = f"""
/// A {d.domain} ticket storing `{d.field_a}` and `{d.metric}`.
pub struct {st} {{
    pub {d.field_a}: String,
    pub {d.metric}: u64,
}}

/// Move `ticket` into `archive` and return the byte length of its `{d.field_a}`.
pub fn {fn}(archive: &mut Vec<{st}>, ticket: {st}) -> usize {{
    let name_len = ticket.{d.field_a}.len();
    archive.push(ticket);
    name_len
}}
"""
        tests = f"""
use knurl_task::{{{st}, {fn}}};

#[test]
fn test_{fn}() {{
    let mut arch = Vec::new();
    let t = {st} {{ {d.field_a}: "{w1}".into(), {d.metric}: {n1} }};
    assert_eq!({fn}(&mut arch, t), {len(w1)});
    assert_eq!(arch.len(), 1);
}}
"""
    return _make_task(
        task_id=f"p_own_mwb_{d.domain}_v{sub}_s{salt}",
        category="ownership_borrow",
        error_code="E0505",
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_own_move_out_of_mut_ref(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, _ = d.nums
    w0, w1, _, _ = d.words
    if sub == 0:
        st = f"{d.entity}Inbox{salt}"
        desc = f"Moving Option<String> out of &mut self without Option::take in {st}"
        broken = f"""
/// Single-slot {d.domain} inbox holding an optional pending `{d.field_a}`.
pub struct {st} {{
    pending: Option<String>,
}}

impl {st} {{
    /// Create a `{st}` with an initial pending value.
    pub fn new(initial: String) -> Self {{
        Self {{ pending: Some(initial) }}
    }}

    /// Take and return the pending value, leaving the slot empty.
    pub fn drain_pending(&mut self) -> Option<String> {{
        self.pending
    }}
}}
"""
        ref = f"""
/// Single-slot {d.domain} inbox holding an optional pending `{d.field_a}`.
pub struct {st} {{
    pending: Option<String>,
}}

impl {st} {{
    /// Create a `{st}` with an initial pending value.
    pub fn new(initial: String) -> Self {{
        Self {{ pending: Some(initial) }}
    }}

    /// Take and return the pending value, leaving the slot empty.
    pub fn drain_pending(&mut self) -> Option<String> {{
        self.pending.take()
    }}
}}
"""
        tests = f"""
use knurl_task::{st};

#[test]
fn test_{st.lower()}() {{
    let mut box_slot = {st}::new("{w0}".into());
    assert_eq!(box_slot.drain_pending(), Some("{w0}".into()));
    assert_eq!(box_slot.drain_pending(), None);
}}
"""
    elif sub == 1:
        st = f"{d.entity}Spool{salt}"
        desc = f"Moving Vec out of &mut self without std::mem::take in {st}"
        broken = f"""
/// Buffered {d.domain} spool collecting `{d.metric}` readings before flush.
#[derive(Debug, Default)]
pub struct {st} {{
    buffer: Vec<i64>,
}}

impl {st} {{
    /// Create an empty `{st}`.
    pub fn new() -> Self {{
        Self::default()
    }}

    /// Queue a `{d.metric}` value.
    pub fn enqueue(&mut self, value: i64) {{
        self.buffer.push(value);
    }}

    /// Drain and return all queued values, resetting the internal buffer.
    pub fn flush_all(&mut self) -> Vec<i64> {{
        let out = self.buffer;
        self.buffer = Vec::new();
        out
    }}
}}
"""
        ref = f"""
/// Buffered {d.domain} spool collecting `{d.metric}` readings before flush.
#[derive(Debug, Default)]
pub struct {st} {{
    buffer: Vec<i64>,
}}

impl {st} {{
    /// Create an empty `{st}`.
    pub fn new() -> Self {{
        Self::default()
    }}

    /// Queue a `{d.metric}` value.
    pub fn enqueue(&mut self, value: i64) {{
        self.buffer.push(value);
    }}

    /// Drain and return all queued values, resetting the internal buffer.
    pub fn flush_all(&mut self) -> Vec<i64> {{
        std::mem::take(&mut self.buffer)
    }}
}}
"""
        tests = f"""
use knurl_task::{st};

#[test]
fn test_{st.lower()}() {{
    let mut spool = {st}::new();
    spool.enqueue({n0});
    spool.enqueue({n1});
    spool.enqueue({n2});
    assert_eq!(spool.flush_all(), vec![{n0}, {n1}, {n2}]);
    assert!(spool.flush_all().is_empty());
}}
"""
    else:
        st = f"{d.entity}Lease{salt}"
        desc = f"Moving String out of &mut self without std::mem::replace in {st}"
        broken = f"""
/// Active {d.domain} lease tracking the current `{d.field_a}`.
pub struct {st} {{
    active: String,
}}

impl {st} {{
    /// Construct a `{st}` with an initial `{d.field_a}`.
    pub fn new(initial: String) -> Self {{
        Self {{ active: initial }}
    }}

    /// Replace the active `{d.field_a}` with `next` and return the previous value.
    pub fn rotate(&mut self, next: String) -> String {{
        let prev = self.active;
        self.active = next;
        prev
    }}

    /// Inspect the current active `{d.field_a}`.
    pub fn current(&self) -> &str {{
        &self.active
    }}
}}
"""
        ref = f"""
/// Active {d.domain} lease tracking the current `{d.field_a}`.
pub struct {st} {{
    active: String,
}}

impl {st} {{
    /// Construct a `{st}` with an initial `{d.field_a}`.
    pub fn new(initial: String) -> Self {{
        Self {{ active: initial }}
    }}

    /// Replace the active `{d.field_a}` with `next` and return the previous value.
    pub fn rotate(&mut self, next: String) -> String {{
        std::mem::replace(&mut self.active, next)
    }}

    /// Inspect the current active `{d.field_a}`.
    pub fn current(&self) -> &str {{
        &self.active
    }}
}}
"""
        tests = f"""
use knurl_task::{st};

#[test]
fn test_{st.lower()}() {{
    let mut lease = {st}::new("{w0}".into());
    assert_eq!(lease.rotate("{w1}".into()), "{w0}");
    assert_eq!(lease.current(), "{w1}");
}}
"""
    return _make_task(
        task_id=f"p_own_mref_{d.domain}_v{sub}_s{salt}",
        category="ownership_borrow",
        error_code="E0507",
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_own_double_mut_borrow(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, _ = d.nums
    w0, w1, w2, _ = d.words
    if sub == 0:
        fn = f"{d.domain}_transfer_slot_{salt}"
        desc = f"Double mutable borrow on &mut [i64] slice in {d.domain}"
        broken = f"""
/// Move the `{d.metric}` value at index `src` into index `dst` (adding to `dst` and zeroing `src`).
pub fn {fn}(slots: &mut [i64], src: usize, dst: usize) {{
    if src == dst || src >= slots.len() || dst >= slots.len() {{
        return;
    }}
    let a = &mut slots[src];
    let b = &mut slots[dst];
    *b += *a;
    *a = 0;
}}
"""
        ref = f"""
/// Move the `{d.metric}` value at index `src` into index `dst` (adding to `dst` and zeroing `src`).
pub fn {fn}(slots: &mut [i64], src: usize, dst: usize) {{
    if src == dst || src >= slots.len() || dst >= slots.len() {{
        return;
    }}
    let amount = slots[src];
    slots[dst] += amount;
    slots[src] = 0;
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let mut v = vec![{n0}, {n1}, {n2}];
    {fn}(&mut v, 0, 2);
    assert_eq!(v, vec![0, {n1}, {n2 + n0}]);
    {fn}(&mut v, 2, 1);
    assert_eq!(v, vec![0, {n1 + n2 + n0}, 0]);
}}
"""
    elif sub == 1:
        fn = f"{d.domain}_splice_labels_{salt}"
        sep = d.sep_char
        desc = f"Double mutable borrow on &mut [String] requiring split_at_mut in {d.domain}"
        broken = f"""
/// When `left < right < items.len()`, append '{sep}' and `items[right]` onto `items[left]`, then clear `items[right]`.
pub fn {fn}(items: &mut [String], left: usize, right: usize) {{
    if left >= right || right >= items.len() {{
        return;
    }}
    let a = &mut items[left];
    let b = &mut items[right];
    a.push('{sep}');
    a.push_str(b);
    b.clear();
}}
"""
        ref = f"""
/// When `left < right < items.len()`, append '{sep}' and `items[right]` onto `items[left]`, then clear `items[right]`.
pub fn {fn}(items: &mut [String], left: usize, right: usize) {{
    if left >= right || right >= items.len() {{
        return;
    }}
    let (head, tail) = items.split_at_mut(right);
    let a = &mut head[left];
    let b = &mut tail[0];
    a.push('{sep}');
    a.push_str(b);
    b.clear();
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let mut arr = vec!["{w0}".into(), "{w1}".into(), "{w2}".into()];
    {fn}(&mut arr, 0, 2);
    assert_eq!(arr, vec!["{w0}{sep}{w2}".to_string(), "{w1}".to_string(), String::new()]);
}}
"""
    else:
        fn = f"{d.domain}_rebalance_map_{salt}"
        desc = f"Double get_mut borrow on HashMap in {d.domain}"
        broken = f"""
use std::collections::HashMap;

/// Transfer all `{d.metric}` from `from_key` into `to_key` if both exist and differ.
pub fn {fn}(map: &mut HashMap<String, i64>, from_key: &str, to_key: &str) -> bool {{
    if from_key == to_key {{
        return false;
    }}
    let src = map.get_mut(from_key);
    let dst = map.get_mut(to_key);
    if let (Some(s), Some(d)) = (src, dst) {{
        *d += *s;
        *s = 0;
        true
    }} else {{
        false
    }}
}}
"""
        ref = f"""
use std::collections::HashMap;

/// Transfer all `{d.metric}` from `from_key` into `to_key` if both exist and differ.
pub fn {fn}(map: &mut HashMap<String, i64>, from_key: &str, to_key: &str) -> bool {{
    if from_key == to_key || !map.contains_key(from_key) || !map.contains_key(to_key) {{
        return false;
    }}
    let amount = map[from_key];
    if let Some(s) = map.get_mut(from_key) {{
        *s = 0;
    }}
    if let Some(d) = map.get_mut(to_key) {{
        *d += amount;
    }}
    true
}}
"""
        tests = f"""
use std::collections::HashMap;
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let mut m = HashMap::from([("{w0}".into(), {n0}), ("{w1}".into(), {n1})]);
    assert!({fn}(&mut m, "{w0}", "{w1}"));
    assert_eq!(m["{w0}"], 0);
    assert_eq!(m["{w1}"], {n0 + n1});
    assert!(!{fn}(&mut m, "{w0}", "missing"));
}}
"""
    return _make_task(
        task_id=f"p_own_dmut_{d.domain}_v{sub}_s{salt}",
        category="ownership_borrow",
        error_code="E0499",
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_own_mut_and_closure_move(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, n3 = d.nums
    w0, w1, w2, _ = d.words
    if sub == 0:
        fn = f"{d.domain}_scale_above_{salt}"
        scale = salt + 2
        desc = f"Missing mut qualifier on accumulator Vec in {d.domain}"
        broken = f"""
/// Keep `{d.metric}` values >= `floor` and multiply each by {scale}.
pub fn {fn}(vals: &[i64], floor: i64) -> Vec<i64> {{
    let out = Vec::new();
    for &v in vals {{
        if v >= floor {{
            out.push(v * {scale});
        }}
    }}
    out
}}
"""
        ref = f"""
/// Keep `{d.metric}` values >= `floor` and multiply each by {scale}.
pub fn {fn}(vals: &[i64], floor: i64) -> Vec<i64> {{
    let mut out = Vec::new();
    for &v in vals {{
        if v >= floor {{
            out.push(v * {scale});
        }}
    }}
    out
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(&[{n0}, {n1}, {n2}, {n3}], {n1}), vec![{n1 * scale}, {n2 * scale}, {n3 * scale}]);
}}
"""
        code = "E0596"
    elif sub == 1:
        fn = f"{d.domain}_apply_hook_{salt}"
        desc = f"Missing mut on FnMut closure parameter in {d.domain}"
        broken = f"""
/// Apply stateful closure `hook` to every {d.domain} `{d.metric}` observation.
pub fn {fn}<F: FnMut(i64) -> i64>(vals: &[i64], hook: F) -> Vec<i64> {{
    let mut out = Vec::with_capacity(vals.len());
    for &v in vals {{
        out.push(hook(v));
    }}
    out
}}
"""
        ref = f"""
/// Apply stateful closure `hook` to every {d.domain} `{d.metric}` observation.
pub fn {fn}<F: FnMut(i64) -> i64>(vals: &[i64], mut hook: F) -> Vec<i64> {{
    let mut out = Vec::with_capacity(vals.len());
    for &v in vals {{
        out.push(hook(v));
    }}
    out
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let mut running = 0;
    let res = {fn}(&[{n0}, {n1}, {n2}], |x| {{
        running += x;
        running
    }});
    assert_eq!(res, vec![{n0}, {n0 + n1}, {n0 + n1 + n2}]);
}}
"""
        code = "E0596"
    else:
        fn = f"{d.domain}_filter_tag_{salt}"
        desc = f"Closure move captures owned String needed later in {d.domain}"
        broken = f"""
/// Filter `rows` containing `needle`, tag each match as `"{{needle}}:{{row}}"`, and return `(needle.len(), matches)`.
pub fn {fn}(needle: String, rows: &[&str]) -> (usize, Vec<String>) {{
    let matched: Vec<String> = rows
        .iter()
        .filter(move |row| row.contains(&needle))
        .map(|row| format!("{{needle}}:{{row}}"))
        .collect();
    (needle.len(), matched)
}}
"""
        ref = f"""
/// Filter `rows` containing `needle`, tag each match as `"{{needle}}:{{row}}"`, and return `(needle.len(), matches)`.
pub fn {fn}(needle: String, rows: &[&str]) -> (usize, Vec<String>) {{
    let matched: Vec<String> = rows
        .iter()
        .filter(|row| row.contains(&needle))
        .map(|row| format!("{{needle}}:{{row}}"))
        .collect();
    (needle.len(), matched)
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let (n, rows) = {fn}("{w0}".into(), &["{w0}-{w1}", "{w2}", "pre-{w0}"]);
    assert_eq!(n, {len(w0)});
    assert_eq!(rows, vec!["{w0}:{w0}-{w1}", "{w0}:pre-{w0}"]);
}}
"""
        code = "E0382"
    return _make_task(
        task_id=f"p_own_mcl_{d.domain}_v{sub}_s{salt}",
        category="ownership_borrow",
        error_code=code,
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


# =============================================================================
# CATEGORY 2: lifetimes (7 families)
# =============================================================================


def fam_lt_multi_ref_fn(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, n3 = d.nums
    w0, w1, w2, w3 = d.words
    if sub == 0:
        fn = f"{d.domain}_longer_{d.field_a}_{salt}"
        desc = f"Two &str parameters returning &str without lifetime parameter in {d.domain}"
        broken = f"""
/// Return the longer of two {d.domain} `{d.field_a}` slices (preferring `primary` on ties).
pub fn {fn}(primary: &str, secondary: &str) -> &str {{
    if primary.len() >= secondary.len() {{
        primary
    }} else {{
        secondary
    }}
}}
"""
        ref = f"""
/// Return the longer of two {d.domain} `{d.field_a}` slices (preferring `primary` on ties).
pub fn {fn}<'a>(primary: &'a str, secondary: &'a str) -> &'a str {{
    if primary.len() >= secondary.len() {{
        primary
    }} else {{
        secondary
    }}
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}("{w0}", "{w3}{w2}"), "{w3}{w2}");
    assert_eq!({fn}("aaa", "bbb"), "aaa");
}}
"""
    elif sub == 1:
        fn = f"{d.domain}_heavier_window_{salt}"
        desc = f"Two &[i64] slice parameters returning &[i64] without lifetime parameter in {d.domain}"
        broken = f"""
/// Return whichever {d.domain} `{d.metric}` slice has the larger sum (preferring `left` on ties).
pub fn {fn}(left: &[i64], right: &[i64]) -> &[i64] {{
    let lsum: i64 = left.iter().sum();
    let rsum: i64 = right.iter().sum();
    if lsum >= rsum {{
        left
    }} else {{
        right
    }}
}}
"""
        ref = f"""
/// Return whichever {d.domain} `{d.metric}` slice has the larger sum (preferring `left` on ties).
pub fn {fn}<'a>(left: &'a [i64], right: &'a [i64]) -> &'a [i64] {{
    let lsum: i64 = left.iter().sum();
    let rsum: i64 = right.iter().sum();
    if lsum >= rsum {{
        left
    }} else {{
        right
    }}
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(&[{n0}, {n1}], &[{n2}, {n3}]), &[{n2}, {n3}]);
    assert_eq!({fn}(&[{n3}], &[{n0}]), &[{n3}]);
}}
"""
    else:
        fn = f"{d.domain}_match_or_default_{salt}"
        desc = f"Finding matching &str from slice or returning fallback without lifetime parameter in {d.domain}"
        broken = f"""
/// Return the first candidate containing `needle`, or `fallback` if none match.
pub fn {fn}(candidates: &[&str], needle: &str, fallback: &str) -> &str {{
    candidates
        .iter()
        .copied()
        .find(|s| s.contains(needle))
        .unwrap_or(fallback)
}}
"""
        ref = f"""
/// Return the first candidate containing `needle`, or `fallback` if none match.
pub fn {fn}<'a>(candidates: &[&'a str], needle: &str, fallback: &'a str) -> &'a str {{
    candidates
        .iter()
        .copied()
        .find(|s| s.contains(needle))
        .unwrap_or(fallback)
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let pool = ["{w0}-{w1}", "{w2}-{w3}"];
    assert_eq!({fn}(&pool, "{w2}", "none"), "{w2}-{w3}");
    assert_eq!({fn}(&pool, "zzz", "none"), "none");
}}
"""
    return _make_task(
        task_id=f"p_lt_mref_{d.domain}_v{sub}_s{salt}",
        category="lifetimes",
        error_code="E0106",
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_lt_struct_enum_borrow(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, _ = d.nums
    w0, w1, _, _ = d.words
    if sub == 0:
        st = f"{d.entity}Pair{salt}"
        fn = f"{d.domain}_split_pair_{salt}"
        sep = d.sep_char
        desc = f"Struct {st} holding borrowed &str fields without lifetime parameter"
        broken = f"""
/// Borrowed {d.domain} pair parsed around '{sep}'.
#[derive(Debug, PartialEq, Eq)]
pub struct {st} {{
    pub {d.field_a}: &str,
    pub {d.field_b}: &str,
}}

/// Split `raw` on the first '{sep}' into a borrowed `{st}`.
pub fn {fn}(raw: &str) -> Option<{st}> {{
    let (a, b) = raw.split_once('{sep}')?;
    Some({st} {{
        {d.field_a}: a.trim(),
        {d.field_b}: b.trim(),
    }})
}}
"""
        ref = f"""
/// Borrowed {d.domain} pair parsed around '{sep}'.
#[derive(Debug, PartialEq, Eq)]
pub struct {st}<'a> {{
    pub {d.field_a}: &'a str,
    pub {d.field_b}: &'a str,
}}

/// Split `raw` on the first '{sep}' into a borrowed `{st}`.
pub fn {fn}(raw: &str) -> Option<{st}<'_>> {{
    let (a, b) = raw.split_once('{sep}')?;
    Some({st} {{
        {d.field_a}: a.trim(),
        {d.field_b}: b.trim(),
    }})
}}
"""
        tests = f"""
use knurl_task::{{{st}, {fn}}};

#[test]
fn test_{fn}() {{
    let parsed = {fn}(" {w0} {sep} {w1} ");
    assert_eq!(parsed, Some({st} {{ {d.field_a}: "{w0}", {d.field_b}: "{w1}" }}));
    assert_eq!({fn}("no_delimiter"), None);
}}
"""
    elif sub == 1:
        st = f"{d.entity}Window{salt}"
        desc = f"Struct {st} holding borrowed &str and &[i64] without lifetime parameter"
        broken = f"""
/// Borrowed view over a labeled {d.domain} `{d.metric}` slice.
#[derive(Debug, PartialEq, Eq)]
pub struct {st} {{
    pub label: &str,
    pub samples: &[i64],
}}

impl {st} {{
    /// Return the maximum sample value, if non-empty.
    pub fn peak(&self) -> Option<i64> {{
        self.samples.iter().copied().max()
    }}
}}
"""
        ref = f"""
/// Borrowed view over a labeled {d.domain} `{d.metric}` slice.
#[derive(Debug, PartialEq, Eq)]
pub struct {st}<'a> {{
    pub label: &'a str,
    pub samples: &'a [i64],
}}

impl<'a> {st}<'a> {{
    /// Return the maximum sample value, if non-empty.
    pub fn peak(&self) -> Option<i64> {{
        self.samples.iter().copied().max()
    }}
}}
"""
        tests = f"""
use knurl_task::{st};

#[test]
fn test_{st.lower()}() {{
    let data = [{n0}, {n2}, {n1}];
    let win = {st} {{ label: "{w0}", samples: &data }};
    assert_eq!(win.label, "{w0}");
    assert_eq!(win.peak(), Some({max(n0, n1, n2)}));
}}
"""
    else:
        en = f"{d.entity}TokenKind{salt}"
        fn = f"{d.domain}_tag_line_{salt}"
        pfx = f"{d.prefix}:"
        desc = f"Enum {en} holding borrowed &str variants without lifetime parameter"
        broken = f"""
/// Classified borrowed line in {d.domain}.
#[derive(Debug, PartialEq, Eq)]
pub enum {en} {{
    Prefixed(&str),
    Plain(&str),
    Blank,
}}

/// Classify a trimmed {d.domain} line as `Prefixed`, `Plain`, or `Blank`.
pub fn {fn}(line: &str) -> {en} {{
    let trimmed = line.trim();
    if trimmed.is_empty() {{
        {en}::Blank
    }} else if let Some(rest) = trimmed.strip_prefix("{pfx}") {{
        {en}::Prefixed(rest)
    }} else {{
        {en}::Plain(trimmed)
    }}
}}
"""
        ref = f"""
/// Classified borrowed line in {d.domain}.
#[derive(Debug, PartialEq, Eq)]
pub enum {en}<'a> {{
    Prefixed(&'a str),
    Plain(&'a str),
    Blank,
}}

/// Classify a trimmed {d.domain} line as `Prefixed`, `Plain`, or `Blank`.
pub fn {fn}(line: &str) -> {en}<'_> {{
    let trimmed = line.trim();
    if trimmed.is_empty() {{
        {en}::Blank
    }} else if let Some(rest) = trimmed.strip_prefix("{pfx}") {{
        {en}::Prefixed(rest)
    }} else {{
        {en}::Plain(trimmed)
    }}
}}
"""
        tests = f"""
use knurl_task::{{{en}, {fn}}};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}("  {pfx}{w0} "), {en}::Prefixed("{w0}"));
    assert_eq!({fn}(" {w1} "), {en}::Plain("{w1}"));
    assert_eq!({fn}("   "), {en}::Blank);
}}
"""
    return _make_task(
        task_id=f"p_lt_st_{d.domain}_v{sub}_s{salt}",
        category="lifetimes",
        error_code="E0106",
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_lt_fallback_mismatch(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, n3 = d.nums
    w0, w1, _, _ = d.words
    if sub == 0:
        fn = f"{d.domain}_resolve_label_{salt}"
        desc = f"Missing explicit lifetime 'a on fallback &str parameter in {d.domain}"
        broken = f"""
/// Return `primary` trimmed if non-empty, otherwise return `fallback`.
pub fn {fn}<'a>(primary: &'a str, fallback: &str) -> &'a str {{
    let t = primary.trim();
    if t.is_empty() {{
        fallback
    }} else {{
        t
    }}
}}
"""
        ref = f"""
/// Return `primary` trimmed if non-empty, otherwise return `fallback`.
pub fn {fn}<'a>(primary: &'a str, fallback: &'a str) -> &'a str {{
    let t = primary.trim();
    if t.is_empty() {{
        fallback
    }} else {{
        t
    }}
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}("  {w0} ", "{w1}"), "{w0}");
    assert_eq!({fn}("   ", "{w1}"), "{w1}");
}}
"""
    elif sub == 1:
        fn = f"{d.domain}_select_batch_{salt}"
        desc = f"Missing explicit lifetime 'a on backup &[u32] slice in {d.domain}"
        broken = f"""
/// Return `primary` if it has at least `min_len` items, otherwise return `backup`.
pub fn {fn}<'a>(primary: &'a [u32], backup: &[u32], min_len: usize) -> &'a [u32] {{
    if primary.len() >= min_len {{
        primary
    }} else {{
        backup
    }}
}}
"""
        ref = f"""
/// Return `primary` if it has at least `min_len` items, otherwise return `backup`.
pub fn {fn}<'a>(primary: &'a [u32], backup: &'a [u32], min_len: usize) -> &'a [u32] {{
    if primary.len() >= min_len {{
        primary
    }} else {{
        backup
    }}
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(&[{n0}], &[{n1}, {n2}, {n3}], 2), &[{n1}, {n2}, {n3}]);
    assert_eq!({fn}(&[{n0}, {n1}], &[{n2}], 2), &[{n0}, {n1}]);
}}
"""
    else:
        st = f"{d.entity}Stripper{salt}"
        desc = f"Method lifetime bound to &self instead of argument input in {st}"
        broken = f"""
/// Strips a configured {d.domain} prefix from borrowed input strings.
pub struct {st} {{
    prefix: String,
}}

impl {st} {{
    /// Create a `{st}` with the given prefix.
    pub fn new(prefix: &str) -> Self {{
        Self {{ prefix: prefix.to_string() }}
    }}

    /// Strip `self.prefix` from `input` if present, otherwise return `input` unchanged.
    pub fn trim_head<'a>(&'a self, input: &str) -> &'a str {{
        input.strip_prefix(&self.prefix).unwrap_or(input)
    }}
}}
"""
        ref = f"""
/// Strips a configured {d.domain} prefix from borrowed input strings.
pub struct {st} {{
    prefix: String,
}}

impl {st} {{
    /// Create a `{st}` with the given prefix.
    pub fn new(prefix: &str) -> Self {{
        Self {{ prefix: prefix.to_string() }}
    }}

    /// Strip `self.prefix` from `input` if present, otherwise return `input` unchanged.
    pub fn trim_head<'a>(&self, input: &'a str) -> &'a str {{
        input.strip_prefix(&self.prefix).unwrap_or(input)
    }}
}}
"""
        tests = f"""
use knurl_task::{st};

#[test]
fn test_{st.lower()}() {{
    let sp = {st}::new("{d.prefix}:");
    let stripped = sp.trim_head("{d.prefix}:{w0}");
    assert_eq!(stripped, "{w0}");
    assert_eq!(sp.trim_head("{w1}"), "{w1}");
}}
"""
    return _make_task(
        task_id=f"p_lt_fb_{d.domain}_v{sub}_s{salt}",
        category="lifetimes",
        error_code="E0621",
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_lt_return_local_ref(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, n3 = d.nums
    w0, w1, _, _ = d.words
    if sub == 0:
        fn = f"{d.domain}_build_key_{salt}"
        sep = d.sep_str
        desc = f"Returning &str referencing local formatted String in {d.domain}"
        broken = f"""
/// Build a canonical `{d.domain}` key `"{{ns}}{sep}{{id}}"`.
pub fn {fn}(ns: &str, id: u32) -> &str {{
    let key = format!("{{ns}}{sep}{{id}}");
    &key
}}
"""
        ref = f"""
/// Build a canonical `{d.domain}` key `"{{ns}}{sep}{{id}}"`.
pub fn {fn}(ns: &str, id: u32) -> String {{
    format!("{{ns}}{sep}{{id}}")
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}("{w0}", {n0}), "{w0}{sep}{n0}");
}}
"""
    elif sub == 1:
        fn = f"{d.domain}_above_floor_{salt}"
        desc = f"Returning &[i64] referencing local Vec in {d.domain}"
        broken = f"""
/// Return all `{d.metric}` readings >= `floor`.
pub fn {fn}(vals: &[i64], floor: i64) -> &[i64] {{
    let kept: Vec<i64> = vals.iter().copied().filter(|&v| v >= floor).collect();
    &kept
}}
"""
        ref = f"""
/// Return all `{d.metric}` readings >= `floor`.
pub fn {fn}(vals: &[i64], floor: i64) -> Vec<i64> {{
    vals.iter().copied().filter(|&v| v >= floor).collect()
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(&[{n0}, {n1}, {n2}, {n3}], {n2}), vec![{n2}, {n3}]);
}}
"""
    else:
        fn = f"{d.domain}_clean_tags_{salt}"
        desc = f"Returning Vec<&str> referencing locally owned Strings in {d.domain}"
        broken = f"""
/// Trim and lowercase each {d.domain} tag, returning owned normalized strings.
pub fn {fn}(raw: &[&str]) -> Vec<&str> {{
    let owned: Vec<String> = raw.iter().map(|s| s.trim().to_lowercase()).collect();
    owned.iter().map(String::as_str).collect()
}}
"""
        ref = f"""
/// Trim and lowercase each {d.domain} tag, returning owned normalized strings.
pub fn {fn}(raw: &[&str]) -> Vec<String> {{
    raw.iter().map(|s| s.trim().to_lowercase()).collect()
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(&[" {w0.upper()} ", "{w1}"]), vec!["{w0}".to_string(), "{w1}".to_string()]);
}}
"""
    return _make_task(
        task_id=f"p_lt_loc_{d.domain}_v{sub}_s{salt}",
        category="lifetimes",
        error_code="E0515",
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_lt_custom_iterator(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, n3 = d.nums
    w0, w1, w2, _ = d.words
    if sub == 0:
        st = f"{d.entity}SplitIter{salt}"
        sep = d.sep_char
        desc = f"Custom Iterator struct {st} yielding &'a str missing lifetime parameter"
        broken = f"""
/// Custom iterator yielding segments of a {d.domain} record split by `delim`.
pub struct {st} {{
    rest: &str,
    delim: char,
}}

impl {st} {{
    /// Create a new `{st}` over `input`.
    pub fn new(input: &str, delim: char) -> Self {{
        Self {{ rest: input, delim }}
    }}
}}

impl Iterator for {st} {{
    type Item = &str;

    fn next(&mut self) -> Option<Self::Item> {{
        if self.rest.is_empty() {{
            return None;
        }}
        match self.rest.find(self.delim) {{
            Some(idx) => {{
                let part = &self.rest[..idx];
                self.rest = &self.rest[idx + self.delim.len_utf8()..];
                Some(part)
            }}
            None => {{
                let part = self.rest;
                self.rest = "";
                Some(part)
            }}
        }}
    }}
}}
"""
        ref = f"""
/// Custom iterator yielding segments of a {d.domain} record split by `delim`.
pub struct {st}<'a> {{
    rest: &'a str,
    delim: char,
}}

impl<'a> {st}<'a> {{
    /// Create a new `{st}` over `input`.
    pub fn new(input: &'a str, delim: char) -> Self {{
        Self {{ rest: input, delim }}
    }}
}}

impl<'a> Iterator for {st}<'a> {{
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {{
        if self.rest.is_empty() {{
            return None;
        }}
        match self.rest.find(self.delim) {{
            Some(idx) => {{
                let part = &self.rest[..idx];
                self.rest = &self.rest[idx + self.delim.len_utf8()..];
                Some(part)
            }}
            None => {{
                let part = self.rest;
                self.rest = "";
                Some(part)
            }}
        }}
    }}
}}
"""
        tests = f"""
use knurl_task::{st};

#[test]
fn test_{st.lower()}() {{
    let parts: Vec<&str> = {st}::new("{w0}{sep}{w1}{sep}{w2}", '{sep}').collect();
    assert_eq!(parts, vec!["{w0}", "{w1}", "{w2}"]);
    assert!({st}::new("", '{sep}').next().is_none());
}}
"""
        code = "E0106"
    elif sub == 1:
        st = f"{d.entity}ChunkIter{salt}"
        desc = f"Custom Iterator struct {st} yielding &'a [i64] chunks missing lifetime parameter"
        broken = f"""
/// Custom iterator yielding fixed-size borrowed chunks of {d.domain} `{d.metric}` data.
pub struct {st} {{
    data: &[i64],
    width: usize,
}}

impl {st} {{
    /// Create a chunk iterator with chunk size `width` (clamped to >= 1).
    pub fn new(data: &[i64], width: usize) -> Self {{
        Self {{ data, width: width.max(1) }}
    }}
}}

impl Iterator for {st} {{
    type Item = &[i64];

    fn next(&mut self) -> Option<Self::Item> {{
        if self.data.is_empty() {{
            return None;
        }}
        let take = self.width.min(self.data.len());
        let (head, tail) = self.data.split_at(take);
        self.data = tail;
        Some(head)
    }}
}}
"""
        ref = f"""
/// Custom iterator yielding fixed-size borrowed chunks of {d.domain} `{d.metric}` data.
pub struct {st}<'a> {{
    data: &'a [i64],
    width: usize,
}}

impl<'a> {st}<'a> {{
    /// Create a chunk iterator with chunk size `width` (clamped to >= 1).
    pub fn new(data: &'a [i64], width: usize) -> Self {{
        Self {{ data, width: width.max(1) }}
    }}
}}

impl<'a> Iterator for {st}<'a> {{
    type Item = &'a [i64];

    fn next(&mut self) -> Option<Self::Item> {{
        if self.data.is_empty() {{
            return None;
        }}
        let take = self.width.min(self.data.len());
        let (head, tail) = self.data.split_at(take);
        self.data = tail;
        Some(head)
    }}
}}
"""
        tests = f"""
use knurl_task::{st};

#[test]
fn test_{st.lower()}() {{
    let vals = [{n0}, {n1}, {n2}, {n3}];
    let chunks: Vec<&[i64]> = {st}::new(&vals, 2).collect();
    assert_eq!(chunks, vec![&[{n0}, {n1}][..], &[{n2}, {n3}][..]]);
}}
"""
        code = "E0106"
    else:
        fn = f"{d.domain}_matching_lines_{salt}"
        desc = f"impl Iterator return type fails to capture second borrowed lifetime in {d.domain}"
        broken = f"""
/// Yield lines from `text` that contain `needle`.
pub fn {fn}<'a>(text: &'a str, needle: &str) -> impl Iterator<Item = &'a str> {{
    text.lines().filter(move |line| line.contains(needle))
}}
"""
        ref = f"""
/// Yield lines from `text` that contain `needle`.
pub fn {fn}<'a>(text: &'a str, needle: &'a str) -> impl Iterator<Item = &'a str> + 'a {{
    text.lines().filter(move |line| line.contains(needle))
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let doc = "{w0}-1\\n{w1}-2\\n{w0}-3";
    let matched: Vec<&str> = {fn}(doc, "{w0}").collect();
    assert_eq!(matched, vec!["{w0}-1", "{w0}-3"]);
}}
"""
        code = "E0700"
    return _make_task(
        task_id=f"p_lt_iter_{d.domain}_v{sub}_s{salt}",
        category="lifetimes",
        error_code=code,
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_lt_cow_propagation(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, _, _, _ = d.nums
    w0, w1, _, _ = d.words
    if sub == 0:
        fn = f"{d.domain}_cow_fallback_{salt}"
        desc = f"Cow<'a, str> lifetime mismatch on unannotated fallback parameter in {d.domain}"
        broken = f"""
use std::borrow::Cow;

/// Return `primary` trimmed if non-empty, `fallback` if non-empty, else an owned `"{d.prefix}-empty"`.
pub fn {fn}<'a>(primary: &'a str, fallback: &str) -> Cow<'a, str> {{
    let p = primary.trim();
    if !p.is_empty() {{
        Cow::Borrowed(p)
    }} else if !fallback.is_empty() {{
        Cow::Borrowed(fallback)
    }} else {{
        Cow::Owned("{d.prefix}-empty".to_string())
    }}
}}
"""
        ref = f"""
use std::borrow::Cow;

/// Return `primary` trimmed if non-empty, `fallback` if non-empty, else an owned `"{d.prefix}-empty"`.
pub fn {fn}<'a>(primary: &'a str, fallback: &'a str) -> Cow<'a, str> {{
    let p = primary.trim();
    if !p.is_empty() {{
        Cow::Borrowed(p)
    }} else if !fallback.is_empty() {{
        Cow::Borrowed(fallback)
    }} else {{
        Cow::Owned("{d.prefix}-empty".to_string())
    }}
}}
"""
        tests = f"""
use std::borrow::Cow;
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(" {w0} ", "{w1}"), Cow::Borrowed("{w0}"));
    assert_eq!({fn}("  ", "{w1}"), Cow::Borrowed("{w1}"));
    assert_eq!({fn}("", ""), Cow::<str>::Owned("{d.prefix}-empty".into()));
}}
"""
        code = "E0621"
    elif sub == 1:
        st = f"{d.entity}CowNote{salt}"
        desc = f"Struct {st} holding Cow<str> missing lifetime parameter"
        broken = f"""
use std::borrow::Cow;

/// Copy-on-write {d.domain} note with a `{d.metric}` score.
#[derive(Debug, PartialEq, Eq)]
pub struct {st} {{
    pub label: Cow<str>,
    pub {d.metric}: u32,
}}

impl {st} {{
    /// Borrow an existing label without allocating.
    pub fn borrowed(label: &str, {d.metric}: u32) -> Self {{
        Self {{ label: Cow::Borrowed(label), {d.metric} }}
    }}
}}
"""
        ref = f"""
use std::borrow::Cow;

/// Copy-on-write {d.domain} note with a `{d.metric}` score.
#[derive(Debug, PartialEq, Eq)]
pub struct {st}<'a> {{
    pub label: Cow<'a, str>,
    pub {d.metric}: u32,
}}

impl<'a> {st}<'a> {{
    /// Borrow an existing label without allocating.
    pub fn borrowed(label: &'a str, {d.metric}: u32) -> Self {{
        Self {{ label: Cow::Borrowed(label), {d.metric} }}
    }}
}}
"""
        tests = f"""
use knurl_task::{st};

#[test]
fn test_{st.lower()}() {{
    let n = {st}::borrowed("{w0}", {n0});
    assert_eq!(n.label.as_ref(), "{w0}");
    assert_eq!(n.{d.metric}, {n0});
}}
"""
        code = "E0106"
    else:
        fn = f"{d.domain}_cow_rewrite_{salt}"
        desc = f"Returning Cow::Borrowed referencing local replaced String in {d.domain}"
        broken = f"""
use std::borrow::Cow;

/// Replace `"__"` with `"-"` in a {d.domain} identifier without allocating when unnecessary.
pub fn {fn}(input: &str) -> Cow<'_, str> {{
    if input.contains("__") {{
        let cleaned = input.replace("__", "-");
        Cow::Borrowed(&cleaned)
    }} else {{
        Cow::Borrowed(input)
    }}
}}
"""
        ref = f"""
use std::borrow::Cow;

/// Replace `"__"` with `"-"` in a {d.domain} identifier without allocating when unnecessary.
pub fn {fn}(input: &str) -> Cow<'_, str> {{
    if input.contains("__") {{
        Cow::Owned(input.replace("__", "-"))
    }} else {{
        Cow::Borrowed(input)
    }}
}}
"""
        tests = f"""
use std::borrow::Cow;
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert!(matches!({fn}("{w0}"), Cow::Borrowed("{w0}")));
    assert_eq!({fn}("{w0}__{w1}"), "{w0}-{w1}");
}}
"""
        code = "E0515"
    return _make_task(
        task_id=f"p_lt_cow_{d.domain}_v{sub}_s{salt}",
        category="lifetimes",
        error_code=code,
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_lt_trait_impl_mismatch(d: DomainTheme, sub: int, salt: int) -> RustTask:
    w0, w1, _, _ = d.words
    if sub == 0:
        tr = f"{d.entity}Extractor{salt}"
        st = f"{d.entity}DelimExtractor{salt}"
        desc = f"Trait impl method lifetime bound to &self instead of argument in {st}"
        broken = f"""
/// Extracts a borrowed substring from a {d.domain} input line.
pub trait {tr} {{
    fn extract<'a>(&self, src: &'a str) -> Option<&'a str>;
}}

/// Extracts the portion after a configured delimiter.
pub struct {st} {{
    pub delim: char,
}}

impl {tr} for {st} {{
    fn extract<'a>(&'a self, src: &str) -> Option<&'a str> {{
        src.split_once(self.delim).map(|(_, rhs)| rhs)
    }}
}}
"""
        ref = f"""
/// Extracts a borrowed substring from a {d.domain} input line.
pub trait {tr} {{
    fn extract<'a>(&self, src: &'a str) -> Option<&'a str>;
}}

/// Extracts the portion after a configured delimiter.
pub struct {st} {{
    pub delim: char,
}}

impl {tr} for {st} {{
    fn extract<'a>(&self, src: &'a str) -> Option<&'a str> {{
        src.split_once(self.delim).map(|(_, rhs)| rhs)
    }}
}}
"""
        tests = f"""
use knurl_task::{{{tr}, {st}}};

#[test]
fn test_{st.lower()}() {{
    let ex = {st} {{ delim: '{d.sep_char}' }};
    assert_eq!(ex.extract("{w0}{d.sep_char}{w1}"), Some("{w1}"));
    assert_eq!(ex.extract("{w0}"), None);
}}
"""
    elif sub == 1:
        tr = f"{d.entity}ViewTrait{salt}"
        st = f"{d.entity}ViewHolder{salt}"
        desc = f"Trait impl method returns elided &self lifetime instead of trait &'a str in {st}"
        broken = f"""
/// Exposes a borrowed `'a` headline for a {d.domain} view.
pub trait {tr}<'a> {{
    fn headline(&self) -> &'a str;
}}

/// Holds a borrowed {d.domain} `{d.field_a}`.
pub struct {st}<'a> {{
    value: &'a str,
}}

impl<'a> {st}<'a> {{
    /// Create a new `{st}`.
    pub fn new(value: &'a str) -> Self {{
        Self {{ value }}
    }}
}}

impl<'a> {tr}<'a> for {st}<'a> {{
    fn headline(&self) -> &str {{
        self.value
    }}
}}
"""
        ref = f"""
/// Exposes a borrowed `'a` headline for a {d.domain} view.
pub trait {tr}<'a> {{
    fn headline(&self) -> &'a str;
}}

/// Holds a borrowed {d.domain} `{d.field_a}`.
pub struct {st}<'a> {{
    value: &'a str,
}}

impl<'a> {st}<'a> {{
    /// Create a new `{st}`.
    pub fn new(value: &'a str) -> Self {{
        Self {{ value }}
    }}
}}

impl<'a> {tr}<'a> for {st}<'a> {{
    fn headline(&self) -> &'a str {{
        self.value
    }}
}}
"""
        tests = f"""
use knurl_task::{{{tr}, {st}}};

#[test]
fn test_{st.lower()}() {{
    let text = String::from("{w0}");
    let out: &str = {{
        let holder = {st}::new(&text);
        holder.headline()
    }};
    assert_eq!(out, "{w0}");
}}
"""
    else:
        tr = f"{d.entity}Selector{salt}"
        st = f"{d.entity}LexSelector{salt}"
        desc = f"Trait impl omits explicit lifetime parameters on multi-arg select method in {st}"
        broken = f"""
/// Selects between two borrowed {d.domain} strings.
pub trait {tr} {{
    fn choose<'a>(&self, left: &'a str, right: &'a str) -> &'a str;
}}

/// Picks the lexicographically smaller string (or larger if `prefer_max` is true).
pub struct {st} {{
    pub prefer_max: bool,
}}

impl {tr} for {st} {{
    fn choose(&self, left: &str, right: &str) -> &str {{
        if self.prefer_max {{
            if left >= right {{ left }} else {{ right }}
        }} else if left <= right {{
            left
        }} else {{
            right
        }}
    }}
}}
"""
        ref = f"""
/// Selects between two borrowed {d.domain} strings.
pub trait {tr} {{
    fn choose<'a>(&self, left: &'a str, right: &'a str) -> &'a str;
}}

/// Picks the lexicographically smaller string (or larger if `prefer_max` is true).
pub struct {st} {{
    pub prefer_max: bool,
}}

impl {tr} for {st} {{
    fn choose<'a>(&self, left: &'a str, right: &'a str) -> &'a str {{
        if self.prefer_max {{
            if left >= right {{ left }} else {{ right }}
        }} else if left <= right {{
            left
        }} else {{
            right
        }}
    }}
}}
"""
        tests = f"""
use knurl_task::{{{tr}, {st}}};

#[test]
fn test_{st.lower()}() {{
    let lo = {st} {{ prefer_max: false }};
    let hi = {st} {{ prefer_max: true }};
    assert_eq!(lo.choose("alpha", "zeta"), "alpha");
    assert_eq!(hi.choose("alpha", "zeta"), "zeta");
}}
"""
    return _make_task(
        task_id=f"p_lt_tr_{d.domain}_v{sub}_s{salt}",
        category="lifetimes",
        error_code="E0308",
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


# =============================================================================
# CATEGORY 3: async_traits (6 families)
# =============================================================================


def fam_trait_thread_send_static(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, _ = d.nums
    if sub == 0:
        fn = f"{d.domain}_spawn_eval_{salt}"
        desc = f"Missing Send + 'static bounds for std::thread::spawn closure and return in {d.domain}"
        broken = f"""
/// Execute a {d.domain} computation on a background OS thread and return its result.
pub fn {fn}<F, T>(job: F) -> T
where
    F: FnOnce() -> T,
{{
    std::thread::spawn(job).join().expect("worker panicked")
}}
"""
        ref = f"""
/// Execute a {d.domain} computation on a background OS thread and return its result.
pub fn {fn}<F, T>(job: F) -> T
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{{
    std::thread::spawn(job).join().expect("worker panicked")
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let res = {fn}(|| {n0} + {n1});
    assert_eq!(res, {n0 + n1});
}}
"""
        code = "E0277"
    elif sub == 1:
        tr = f"{d.entity}Evaluator{salt}"
        fn = f"{d.domain}_eval_offthread_{salt}"
        desc = f"Trait {tr} missing Send + Sync supertraits for Arc<dyn {tr}> in std::thread::spawn"
        broken = f"""
use std::sync::Arc;

/// Evaluates a {d.domain} `{d.metric}` input value.
pub trait {tr} {{
    fn compute(&self, input: i64) -> i64;
}}

/// Run `evaluator` over `inputs` on a spawned thread and return the sum of outputs.
pub fn {fn}(evaluator: Arc<dyn {tr}>, inputs: Vec<i64>) -> i64 {{
    std::thread::spawn(move || inputs.into_iter().map(|x| evaluator.compute(x)).sum())
        .join()
        .expect("evaluator thread panicked")
}}
"""
        ref = f"""
use std::sync::Arc;

/// Evaluates a {d.domain} `{d.metric}` input value.
pub trait {tr}: Send + Sync {{
    fn compute(&self, input: i64) -> i64;
}}

/// Run `evaluator` over `inputs` on a spawned thread and return the sum of outputs.
pub fn {fn}(evaluator: Arc<dyn {tr}>, inputs: Vec<i64>) -> i64 {{
    std::thread::spawn(move || inputs.into_iter().map(|x| evaluator.compute(x)).sum())
        .join()
        .expect("evaluator thread panicked")
}}
"""
        tests = f"""
use std::sync::Arc;
use knurl_task::{{{tr}, {fn}}};

struct Scale(i64);
impl {tr} for Scale {{
    fn compute(&self, input: i64) -> i64 {{
        input * self.0
    }}
}}

#[test]
fn test_{fn}() {{
    let ev: Arc<dyn {tr}> = Arc::new(Scale(2));
    assert_eq!({fn}(ev, vec![{n0}, {n1}]), {(n0 + n1) * 2});
}}
"""
        code = "E0277"
    else:
        fn = f"{d.domain}_scoped_sum_{salt}"
        desc = f"Borrowed &[i64] captured by std::thread::spawn instead of std::thread::scope in {d.domain}"
        broken = f"""
/// Compute the weighted sum of a borrowed {d.domain} `{d.metric}` slice on a worker thread.
pub fn {fn}(data: &[i64], factor: i64) -> i64 {{
    let handle = std::thread::spawn(move || data.iter().map(|&x| x * factor).sum());
    handle.join().expect("worker panicked")
}}
"""
        ref = f"""
/// Compute the weighted sum of a borrowed {d.domain} `{d.metric}` slice on a worker thread.
pub fn {fn}(data: &[i64], factor: i64) -> i64 {{
    std::thread::scope(|s| {{
        s.spawn(|| data.iter().map(|&x| x * factor).sum())
            .join()
            .expect("worker panicked")
    }})
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(&[{n0}, {n1}, {n2}], 3), {(n0 + n1 + n2) * 3});
}}
"""
        code = "E0521"
    return _make_task(
        task_id=f"p_tr_send_{d.domain}_v{sub}_s{salt}",
        category="async_traits",
        error_code=code,
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_trait_rc_across_threads(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, n3 = d.nums
    w0, _, _, _ = d.words
    if sub == 0:
        fn = f"{d.domain}_parallel_bounds_{salt}"
        desc = f"Rc<Vec<i64>> moved into std::thread::spawn instead of Arc in {d.domain}"
        broken = f"""
use std::rc::Rc;

/// Compute `(min, max)` of a shared {d.domain} `{d.metric}` vector using two threads.
pub fn {fn}(values: Vec<i64>) -> Option<(i64, i64)> {{
    if values.is_empty() {{
        return None;
    }}
    let shared = Rc::new(values);
    let a = Rc::clone(&shared);
    let b = Rc::clone(&shared);
    let t1 = std::thread::spawn(move || *a.iter().min().unwrap());
    let t2 = std::thread::spawn(move || *b.iter().max().unwrap());
    Some((t1.join().unwrap(), t2.join().unwrap()))
}}
"""
        ref = f"""
use std::sync::Arc;

/// Compute `(min, max)` of a shared {d.domain} `{d.metric}` vector using two threads.
pub fn {fn}(values: Vec<i64>) -> Option<(i64, i64)> {{
    if values.is_empty() {{
        return None;
    }}
    let shared = Arc::new(values);
    let a = Arc::clone(&shared);
    let b = Arc::clone(&shared);
    let t1 = std::thread::spawn(move || *a.iter().min().unwrap());
    let t2 = std::thread::spawn(move || *b.iter().max().unwrap());
    Some((t1.join().unwrap(), t2.join().unwrap()))
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(vec![{n2}, {n0}, {n3}, {n1}]), Some(({min(n0, n1, n2, n3)}, {max(n0, n1, n2, n3)})));
    assert_eq!({fn}(vec![]), None);
}}
"""
    elif sub == 1:
        fn = f"{d.domain}_collect_threaded_{salt}"
        offset = salt + 1
        desc = f"Rc<RefCell<Vec<i64>>> mutated across std::thread::spawn instead of Arc<Mutex<...>> in {d.domain}"
        broken = f"""
use std::cell::RefCell;
use std::rc::Rc;

/// Push `x + {offset}` for each input across spawned threads and return the sorted results.
pub fn {fn}(inputs: Vec<i64>) -> Vec<i64> {{
    let bag = Rc::new(RefCell::new(Vec::new()));
    let mut handles = Vec::new();
    for x in inputs {{
        let b = Rc::clone(&bag);
        handles.push(std::thread::spawn(move || {{
            b.borrow_mut().push(x + {offset});
        }}));
    }}
    for h in handles {{
        h.join().unwrap();
    }}
    let mut out = bag.borrow().clone();
    out.sort();
    out
}}
"""
        ref = f"""
use std::sync::{{Arc, Mutex}};

/// Push `x + {offset}` for each input across spawned threads and return the sorted results.
pub fn {fn}(inputs: Vec<i64>) -> Vec<i64> {{
    let bag = Arc::new(Mutex::new(Vec::new()));
    let mut handles = Vec::new();
    for x in inputs {{
        let b = Arc::clone(&bag);
        handles.push(std::thread::spawn(move || {{
            b.lock().unwrap().push(x + {offset});
        }}));
    }}
    for h in handles {{
        h.join().unwrap();
    }}
    let mut out = bag.lock().unwrap().clone();
    out.sort();
    out
}}
"""
        expected = sorted([n0 + offset, n1 + offset, n2 + offset])
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(vec![{n2}, {n0}, {n1}]), vec!{expected});
}}
"""
    else:
        fn = f"{d.domain}_tag_workers_{salt}"
        desc = f"Rc<String> shared across worker threads instead of Arc<String> in {d.domain}"
        broken = f"""
use std::rc::Rc;

/// Format `0..count` with shared `prefix` across spawned threads and return sorted labels.
pub fn {fn}(prefix: &str, count: usize) -> Vec<String> {{
    let shared = Rc::new(prefix.to_string());
    let mut handles = Vec::new();
    for idx in 0..count {{
        let p = Rc::clone(&shared);
        handles.push(std::thread::spawn(move || format!("{{p}}-{{idx}}")));
    }}
    let mut out: Vec<String> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    out.sort();
    out
}}
"""
        ref = f"""
use std::sync::Arc;

/// Format `0..count` with shared `prefix` across spawned threads and return sorted labels.
pub fn {fn}(prefix: &str, count: usize) -> Vec<String> {{
    let shared = Arc::new(prefix.to_string());
    let mut handles = Vec::new();
    for idx in 0..count {{
        let p = Arc::clone(&shared);
        handles.push(std::thread::spawn(move || format!("{{p}}-{{idx}}")));
    }}
    let mut out: Vec<String> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    out.sort();
    out
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}("{w0}", 3), vec!["{w0}-0", "{w0}-1", "{w0}-2"]);
}}
"""
    return _make_task(
        task_id=f"p_tr_rc_{d.domain}_v{sub}_s{salt}",
        category="async_traits",
        error_code="E0277",
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_trait_dyn_object_safety(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, _, _ = d.nums
    if sub == 0:
        tr = f"{d.entity}Policy{salt}"
        fn = f"{d.domain}_run_policies_{salt}"
        desc = f"Trait {tr} has generic default method without where Self: Sized breaking dyn dispatch"
        broken = f"""
/// Scoring policy for {d.domain} `{d.metric}` inputs.
pub trait {tr} {{
    fn score(&self, val: i64) -> i64;

    /// Score every item in an iterator and return their sum.
    fn score_all<I: IntoIterator<Item = i64>>(&self, iter: I) -> i64 {{
        iter.into_iter().map(|v| self.score(v)).sum()
    }}
}}

/// Sum the outputs of all boxed policies applied to `val`.
pub fn {fn}(policies: &[Box<dyn {tr}>], val: i64) -> i64 {{
    policies.iter().map(|p| p.score(val)).sum()
}}
"""
        ref = f"""
/// Scoring policy for {d.domain} `{d.metric}` inputs.
pub trait {tr} {{
    fn score(&self, val: i64) -> i64;

    /// Score every item in an iterator and return their sum.
    fn score_all<I: IntoIterator<Item = i64>>(&self, iter: I) -> i64
    where
        Self: Sized,
    {{
        iter.into_iter().map(|v| self.score(v)).sum()
    }}
}}

/// Sum the outputs of all boxed policies applied to `val`.
pub fn {fn}(policies: &[Box<dyn {tr}>], val: i64) -> i64 {{
    policies.iter().map(|p| p.score(val)).sum()
}}
"""
        tests = f"""
use knurl_task::{{{tr}, {fn}}};

struct AddK(i64);
impl {tr} for AddK {{
    fn score(&self, val: i64) -> i64 {{
        val + self.0
    }}
}}

#[test]
fn test_{fn}() {{
    let p = AddK(3);
    assert_eq!(p.score_all([{n0}, {n1}]), {n0 + n1 + 6});
    let list: Vec<Box<dyn {tr}>> = vec![Box::new(AddK(1)), Box::new(AddK(4))];
    assert_eq!({fn}(&list, {n0}), {n0 * 2 + 5});
}}
"""
    elif sub == 1:
        tr = f"{d.entity}Handler{salt}"
        fn = f"{d.domain}_sum_handlers_{salt}"
        desc = f"Trait {tr} inherits Clone (Sized) preventing Box<dyn {tr}> object safety"
        broken = f"""
/// Dynamic handler for {d.domain} `{d.metric}` adjustments.
pub trait {tr}: Clone {{
    fn adjust(&self, val: i64) -> i64;
}}

/// Sum outputs across a slice of boxed `{tr}` handlers.
pub fn {fn}(handlers: &[Box<dyn {tr}>], val: i64) -> i64 {{
    handlers.iter().map(|h| h.adjust(val)).sum()
}}
"""
        ref = f"""
/// Dynamic handler for {d.domain} `{d.metric}` adjustments.
pub trait {tr} {{
    fn adjust(&self, val: i64) -> i64;
}}

/// Sum outputs across a slice of boxed `{tr}` handlers.
pub fn {fn}(handlers: &[Box<dyn {tr}>], val: i64) -> i64 {{
    handlers.iter().map(|h| h.adjust(val)).sum()
}}
"""
        tests = f"""
use knurl_task::{{{tr}, {fn}}};

#[derive(Clone)]
struct Mult(i64);
impl {tr} for Mult {{
    fn adjust(&self, val: i64) -> i64 {{
        val * self.0
    }}
}}

#[test]
fn test_{fn}() {{
    let list: Vec<Box<dyn {tr}>> = vec![Box::new(Mult(2)), Box::new(Mult(3))];
    assert_eq!({fn}(&list, {n0}), {n0 * 5});
}}
"""
    else:
        tr = f"{d.entity}MetricTrait{salt}"
        fn = f"{d.domain}_total_dyn_{salt}"
        desc = f"Trait {tr} method returning Self without where Self: Sized breaks &dyn {tr}"
        broken = f"""
/// Exposes a numeric reading for {d.domain} items.
pub trait {tr} {{
    fn reading(&self) -> i64;
    fn scaled(&self, factor: i64) -> Self;
}}

/// Sum readings across a slice of trait-object references.
pub fn {fn}(items: &[&dyn {tr}]) -> i64 {{
    items.iter().map(|it| it.reading()).sum()
}}
"""
        ref = f"""
/// Exposes a numeric reading for {d.domain} items.
pub trait {tr} {{
    fn reading(&self) -> i64;
    fn scaled(&self, factor: i64) -> Self
    where
        Self: Sized;
}}

/// Sum readings across a slice of trait-object references.
pub fn {fn}(items: &[&dyn {tr}]) -> i64 {{
    items.iter().map(|it| it.reading()).sum()
}}
"""
        tests = f"""
use knurl_task::{{{tr}, {fn}}};

struct Pt(i64);
impl {tr} for Pt {{
    fn reading(&self) -> i64 {{ self.0 }}
    fn scaled(&self, factor: i64) -> Self {{ Self(self.0 * factor) }}
}}

#[test]
fn test_{fn}() {{
    let a = Pt({n0});
    let b = a.scaled(2);
    let refs: [&dyn {tr}; 2] = [&a, &b];
    assert_eq!({fn}(&refs), {n0 * 3});
}}
"""
    return _make_task(
        task_id=f"p_tr_dyn_{d.domain}_v{sub}_s{salt}",
        category="async_traits",
        error_code="E0038",
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_trait_container_bounds(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, n3 = d.nums
    w0, w1, w2, _ = d.words
    if sub == 0:
        fn = f"{d.domain}_smallest_k_{salt}"
        desc = f"Generic top/bottom-k function missing Clone + Ord bounds in {d.domain}"
        broken = f"""
/// Return the `k` smallest {d.domain} items in ascending order.
pub fn {fn}<T>(items: &[T], k: usize) -> Vec<T> {{
    let mut sorted = items.to_vec();
    sorted.sort();
    sorted.truncate(k);
    sorted
}}
"""
        ref = f"""
/// Return the `k` smallest {d.domain} items in ascending order.
pub fn {fn}<T: Clone + Ord>(items: &[T], k: usize) -> Vec<T> {{
    let mut sorted = items.to_vec();
    sorted.sort();
    sorted.truncate(k);
    sorted
}}
"""
        expected = sorted([n3, n0, n2, n1])[:2]
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(&[{n3}, {n0}, {n2}, {n1}], 2), vec!{expected});
}}
"""
    elif sub == 1:
        fn = f"{d.domain}_intersect_unique_{salt}"
        desc = f"Generic HashSet intersection missing Clone + Eq + Hash bounds in {d.domain}"
        broken = f"""
use std::collections::HashSet;

/// Return unique items present in both `left` and `right`, preserving `left`'s order.
pub fn {fn}<T>(left: &[T], right: &[T]) -> Vec<T> {{
    let right_set: HashSet<&T> = right.iter().collect();
    let mut seen: HashSet<&T> = HashSet::new();
    let mut out = Vec::new();
    for item in left {{
        if right_set.contains(item) && seen.insert(item) {{
            out.push(item.clone());
        }}
    }}
    out
}}
"""
        ref = f"""
use std::collections::HashSet;
use std::hash::Hash;

/// Return unique items present in both `left` and `right`, preserving `left`'s order.
pub fn {fn}<T: Clone + Eq + Hash>(left: &[T], right: &[T]) -> Vec<T> {{
    let right_set: HashSet<&T> = right.iter().collect();
    let mut seen: HashSet<&T> = HashSet::new();
    let mut out = Vec::new();
    for item in left {{
        if right_set.contains(item) && seen.insert(item) {{
            out.push(item.clone());
        }}
    }}
    out
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(&["{w0}", "{w1}", "{w0}", "{w2}"], &["{w2}", "{w0}"]), vec!["{w0}", "{w2}"]);
}}
"""
    elif sub == 2:
        fn = f"{d.domain}_format_pairs_{salt}"
        desc = f"Generic pair formatter missing Display bounds in {d.domain}"
        broken = f"""
/// Render `(key, value)` {d.domain} pairs as `"key=value"` joined by `sep`.
pub fn {fn}<K, V>(entries: &[(K, V)], sep: &str) -> String {{
    entries
        .iter()
        .map(|(k, v)| format!("{{k}}={{v}}"))
        .collect::<Vec<_>>()
        .join(sep)
}}
"""
        ref = f"""
use std::fmt::Display;

/// Render `(key, value)` {d.domain} pairs as `"key=value"` joined by `sep`.
pub fn {fn}<K: Display, V: Display>(entries: &[(K, V)], sep: &str) -> String {{
    entries
        .iter()
        .map(|(k, v)| format!("{{k}}={{v}}"))
        .collect::<Vec<_>>()
        .join(sep)
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(&[("{w0}", {n0}), ("{w1}", {n1})], ", "), "{w0}={n0}, {w1}={n1}");
}}
"""
    else:
        fn = f"{d.domain}_diff_diagnostic_{salt}"
        desc = f"Generic diagnostic comparator missing Debug + PartialEq bounds in {d.domain}"
        broken = f"""
/// Return `None` if `expected == actual`, otherwise a formatted mismatch description.
pub fn {fn}<T>(expected: &T, actual: &T) -> Option<String> {{
    if expected == actual {{
        None
    }} else {{
        Some(format!("expected {{expected:?}}, got {{actual:?}}"))
    }}
}}
"""
        ref = f"""
use std::fmt::Debug;

/// Return `None` if `expected == actual`, otherwise a formatted mismatch description.
pub fn {fn}<T: Debug + PartialEq>(expected: &T, actual: &T) -> Option<String> {{
    if expected == actual {{
        None
    }} else {{
        Some(format!("expected {{expected:?}}, got {{actual:?}}"))
    }}
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(&{n0}, &{n0}), None);
    assert_eq!({fn}(&{n0}, &{n1}), Some("expected {n0}, got {n1}".into()));
}}
"""
    return _make_task(
        task_id=f"p_tr_bnd_{d.domain}_v{sub}_s{salt}",
        category="async_traits",
        error_code="E0277",
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_trait_closure_and_ops(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, n3 = d.nums
    if sub == 0:
        fn = f"{d.domain}_fold_items_{salt}"
        desc = f"FnOnce closure bound called inside loop instead of FnMut in {d.domain}"
        broken = f"""
/// Fold `items` starting from `init` using reducer `step`.
pub fn {fn}<F>(items: &[i64], init: i64, step: F) -> i64
where
    F: FnOnce(i64, i64) -> i64,
{{
    let mut acc = init;
    for &x in items {{
        acc = step(acc, x);
    }}
    acc
}}
"""
        ref = f"""
/// Fold `items` starting from `init` using reducer `step`.
pub fn {fn}<F>(items: &[i64], init: i64, mut step: F) -> i64
where
    F: FnMut(i64, i64) -> i64,
{{
    let mut acc = init;
    for &x in items {{
        acc = step(acc, x);
    }}
    acc
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let mut calls = 0;
    let total = {fn}(&[{n0}, {n1}, {n2}], 0, |acc, x| {{
        calls += 1;
        acc + x
    }});
    assert_eq!(total, {n0 + n1 + n2});
    assert_eq!(calls, 3);
}}
"""
        code = "E0382"
    elif sub == 1:
        fn = f"{d.domain}_dot_product_{salt}"
        desc = f"Generic weighted accumulation missing Copy + Add + Mul bounds in {d.domain}"
        broken = f"""
/// Compute the dot product of `xs` and `ws` starting from `zero`.
pub fn {fn}<T>(xs: &[T], ws: &[T], zero: T) -> T {{
    let mut acc = zero;
    for (x, w) in xs.iter().zip(ws.iter()) {{
        acc = acc + (*x * *w);
    }}
    acc
}}
"""
        ref = f"""
use std::ops::{{Add, Mul}};

/// Compute the dot product of `xs` and `ws` starting from `zero`.
pub fn {fn}<T>(xs: &[T], ws: &[T], zero: T) -> T
where
    T: Copy + Add<Output = T> + Mul<Output = T>,
{{
    let mut acc = zero;
    for (&x, &w) in xs.iter().zip(ws.iter()) {{
        acc = acc + (x * w);
    }}
    acc
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(&[{n0}, {n1}], &[2, 3], 0), {n0 * 2 + n1 * 3});
}}
"""
        code = "E0369"
    else:
        fn = f"{d.domain}_value_spread_{salt}"
        desc = f"Generic range spread missing Copy + Ord + Sub bounds in {d.domain}"
        broken = f"""
/// Compute `max - min` for a slice of {d.domain} `{d.metric}` values.
pub fn {fn}<T>(vals: &[T]) -> Option<T> {{
    let lo = *vals.iter().min()?;
    let hi = *vals.iter().max()?;
    Some(hi - lo)
}}
"""
        ref = f"""
use std::ops::Sub;

/// Compute `max - min` for a slice of {d.domain} `{d.metric}` values.
pub fn {fn}<T>(vals: &[T]) -> Option<T>
where
    T: Copy + Ord + Sub<Output = T>,
{{
    let lo = *vals.iter().min()?;
    let hi = *vals.iter().max()?;
    Some(hi - lo)
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(&[{n2}, {n0}, {n3}, {n1}]), Some({max(n0, n1, n2, n3) - min(n0, n1, n2, n3)}));
    assert_eq!({fn}(&[] as &[i64]), None);
}}
"""
        code = "E0369"
    return _make_task(
        task_id=f"p_tr_ops_{d.domain}_v{sub}_s{salt}",
        category="async_traits",
        error_code=code,
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_trait_hrtb_and_assoc(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, _ = d.nums
    w0, w1, _, _ = d.words
    if sub == 0:
        fn = f"{d.domain}_probe_formatted_{salt}"
        desc = f"Closure bound uses fixed fn lifetime instead of HRTB for<'a> Fn(&'a str) in {d.domain}"
        broken = f"""
/// Format each id with `prefix` and apply `probe` to the temporary formatted `&str`.
pub fn {fn}<'a, F>(ids: &[u32], prefix: &str, probe: F) -> Vec<usize>
where
    F: Fn(&'a str) -> usize,
{{
    ids.iter()
        .map(|id| {{
            let label = format!("{{prefix}}-{{id}}");
            probe(&label)
        }})
        .collect()
}}
"""
        ref = f"""
/// Format each id with `prefix` and apply `probe` to the temporary formatted `&str`.
pub fn {fn}<F>(ids: &[u32], prefix: &str, probe: F) -> Vec<usize>
where
    F: for<'a> Fn(&'a str) -> usize,
{{
    ids.iter()
        .map(|id| {{
            let label = format!("{{prefix}}-{{id}}");
            probe(&label)
        }})
        .collect()
}}
"""
        l0 = len(f"{d.prefix}-{n0}")
        l1 = len(f"{d.prefix}-{n1}")
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(&[{n0}, {n1}], "{d.prefix}", str::len), vec![{l0}, {l1}]);
}}
"""
        code = "E0597"
    elif sub == 1:
        tr = f"{d.entity}Feed{salt}"
        fn = f"{d.domain}_peak_feed_{salt}"
        desc = f"Missing associated type projection bound S::Item: Ord in {d.domain}"
        broken = f"""
/// Source of {d.domain} items.
pub trait {tr} {{
    type Item;
    fn snapshot(&self) -> Vec<Self::Item>;
}}

/// Return the maximum item produced by `feed`.
pub fn {fn}<S: {tr}>(feed: &S) -> Option<S::Item> {{
    feed.snapshot().into_iter().max()
}}
"""
        ref = f"""
/// Source of {d.domain} items.
pub trait {tr} {{
    type Item;
    fn snapshot(&self) -> Vec<Self::Item>;
}}

/// Return the maximum item produced by `feed`.
pub fn {fn}<S: {tr}>(feed: &S) -> Option<S::Item>
where
    S::Item: Ord,
{{
    feed.snapshot().into_iter().max()
}}
"""
        tests = f"""
use knurl_task::{{{tr}, {fn}}};

struct StaticFeed(Vec<i64>);
impl {tr} for StaticFeed {{
    type Item = i64;
    fn snapshot(&self) -> Vec<i64> {{ self.0.clone() }}
}}

#[test]
fn test_{fn}() {{
    let f = StaticFeed(vec![{n0}, {n2}, {n1}]);
    assert_eq!({fn}(&f), Some({max(n0, n1, n2)}));
}}
"""
        code = "E0277"
    else:
        fn = f"{d.domain}_total_text_bytes_{salt}"
        desc = f"Missing Iterator associated type bound I::Item: AsRef<str> in {d.domain}"
        broken = f"""
/// Sum the UTF-8 byte lengths of all string-like items yielded by `iter`.
pub fn {fn}<I: Iterator>(iter: I) -> usize {{
    iter.map(|s| s.as_ref().len()).sum()
}}
"""
        ref = f"""
/// Sum the UTF-8 byte lengths of all string-like items yielded by `iter`.
pub fn {fn}<I: Iterator>(iter: I) -> usize
where
    I::Item: AsRef<str>,
{{
    iter.map(|s| s.as_ref().len()).sum()
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(["{w0}", "{w1}"].into_iter()), {len(w0) + len(w1)});
    assert_eq!({fn}(vec!["{w0}".to_string()].into_iter()), {len(w0)});
}}
"""
        code = "E0599"
    return _make_task(
        task_id=f"p_tr_hrtb_{d.domain}_v{sub}_s{salt}",
        category="async_traits",
        error_code=code,
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


# =============================================================================
# CATEGORY 4: type_ergonomics (7 families)
# =============================================================================


def fam_type_result_option_qmark(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, _, _ = d.nums
    w0, _, _, _ = d.words
    if sub == 0:
        fn = f"{d.domain}_parse_kv_num_{salt}"
        sep = d.sep_char
        desc = f"Using ? on Option inside function returning Result in {d.domain}"
        broken = f"""
/// Parse `"<key>{sep}<u32>"` into `(key, value)` for {d.domain}.
pub fn {fn}(line: &str) -> Result<(String, u32), String> {{
    let (k, v) = line.split_once('{sep}')?;
    let parsed: u32 = v.trim().parse().map_err(|e: std::num::ParseIntError| e.to_string())?;
    Ok((k.trim().to_string(), parsed))
}}
"""
        ref = f"""
/// Parse `"<key>{sep}<u32>"` into `(key, value)` for {d.domain}.
pub fn {fn}(line: &str) -> Result<(String, u32), String> {{
    let (k, v) = line
        .split_once('{sep}')
        .ok_or_else(|| "missing separator".to_string())?;
    let parsed: u32 = v.trim().parse().map_err(|e: std::num::ParseIntError| e.to_string())?;
    Ok((k.trim().to_string(), parsed))
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(" {w0} {sep} {n0} "), Ok(("{w0}".into(), {n0})));
    assert!({fn}("no_sep").is_err());
    assert!({fn}("{w0}{sep}abc").is_err());
}}
"""
    elif sub == 1:
        en = f"{d.entity}ParseErr{salt}"
        fn = f"{d.domain}_decode_limit_{salt}"
        desc = f"Missing From<ParseIntError> implementation for custom error {en}"
        broken = f"""
use std::num::ParseIntError;

/// Error returned while parsing a {d.domain} `{d.metric}` value.
#[derive(Debug, PartialEq, Eq)]
pub enum {en} {{
    Empty,
    BadInt(ParseIntError),
}}

/// Parse a non-empty {d.domain} `{d.metric}` integer.
pub fn {fn}(raw: &str) -> Result<u64, {en}> {{
    let trimmed = raw.trim();
    if trimmed.is_empty() {{
        return Err({en}::Empty);
    }}
    let val: u64 = trimmed.parse()?;
    Ok(val)
}}
"""
        ref = f"""
use std::num::ParseIntError;

/// Error returned while parsing a {d.domain} `{d.metric}` value.
#[derive(Debug, PartialEq, Eq)]
pub enum {en} {{
    Empty,
    BadInt(ParseIntError),
}}

impl From<ParseIntError> for {en} {{
    fn from(err: ParseIntError) -> Self {{
        Self::BadInt(err)
    }}
}}

/// Parse a non-empty {d.domain} `{d.metric}` integer.
pub fn {fn}(raw: &str) -> Result<u64, {en}> {{
    let trimmed = raw.trim();
    if trimmed.is_empty() {{
        return Err({en}::Empty);
    }}
    let val: u64 = trimmed.parse()?;
    Ok(val)
}}
"""
        tests = f"""
use knurl_task::{{{en}, {fn}}};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(" {n1} "), Ok({n1}));
    assert_eq!({fn}("   "), Err({en}::Empty));
    assert!(matches!({fn}("xyz"), Err({en}::BadInt(_))));
}}
"""
    else:
        fn = f"{d.domain}_parse_positive_{salt}"
        desc = f"Using ? on Result inside function returning Option in {d.domain}"
        broken = f"""
/// Parse `raw` as a strictly positive {d.domain} `{d.metric}` value, returning `None` on failure or <= 0.
pub fn {fn}(raw: &str) -> Option<i64> {{
    let val: i64 = raw.trim().parse()?;
    if val > 0 {{
        Some(val)
    }} else {{
        None
    }}
}}
"""
        ref = f"""
/// Parse `raw` as a strictly positive {d.domain} `{d.metric}` value, returning `None` on failure or <= 0.
pub fn {fn}(raw: &str) -> Option<i64> {{
    let val: i64 = raw.trim().parse().ok()?;
    if val > 0 {{
        Some(val)
    }} else {{
        None
    }}
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(" {n0} "), Some({n0}));
    assert_eq!({fn}("0"), None);
    assert_eq!({fn}("-5"), None);
    assert_eq!({fn}("bad"), None);
}}
"""
    return _make_task(
        task_id=f"p_typ_qm_{d.domain}_v{sub}_s{salt}",
        category="type_ergonomics",
        error_code="E0277",
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_type_collect_result(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, _ = d.nums
    w0, w1, _, _ = d.words
    if sub == 0:
        fn = f"{d.domain}_parse_batch_{salt}"
        desc = f"Collecting iterator of Results into Vec instead of Result<Vec<_>, _> in {d.domain}"
        broken = f"""
/// Parse all {d.domain} numeric strings into `Vec<i64>`, short-circuiting on the first invalid entry.
pub fn {fn}(raw: &[&str]) -> Result<Vec<i64>, String> {{
    let nums: Vec<i64> = raw
        .iter()
        .map(|s| s.trim().parse::<i64>().map_err(|e| e.to_string()))
        .collect();
    Ok(nums)
}}
"""
        ref = f"""
/// Parse all {d.domain} numeric strings into `Vec<i64>`, short-circuiting on the first invalid entry.
pub fn {fn}(raw: &[&str]) -> Result<Vec<i64>, String> {{
    raw.iter()
        .map(|s| s.trim().parse::<i64>().map_err(|e| e.to_string()))
        .collect()
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(&["{n0}", " {n1} ", "{n2}"]), Ok(vec![{n0}, {n1}, {n2}]));
    assert!({fn}(&["{n0}", "oops"]).is_err());
}}
"""
    elif sub == 1:
        fn = f"{d.domain}_resolve_all_keys_{salt}"
        desc = f"Collecting iterator of Options into Vec instead of Option<Vec<_>> in {d.domain}"
        broken = f"""
use std::collections::HashMap;

/// Look up every key in `keys`, returning `None` if any key is absent from `table`.
pub fn {fn}(keys: &[&str], table: &HashMap<String, i64>) -> Option<Vec<i64>> {{
    let vals: Vec<i64> = keys.iter().map(|k| table.get(*k).copied()).collect();
    Some(vals)
}}
"""
        ref = f"""
use std::collections::HashMap;

/// Look up every key in `keys`, returning `None` if any key is absent from `table`.
pub fn {fn}(keys: &[&str], table: &HashMap<String, i64>) -> Option<Vec<i64>> {{
    keys.iter().map(|k| table.get(*k).copied()).collect()
}}
"""
        tests = f"""
use std::collections::HashMap;
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let tbl = HashMap::from([("{w0}".into(), {n0}), ("{w1}".into(), {n1})]);
    assert_eq!({fn}(&["{w0}", "{w1}"], &tbl), Some(vec![{n0}, {n1}]));
    assert_eq!({fn}(&["{w0}", "missing"], &tbl), None);
}}
"""
    else:
        fn = f"{d.domain}_parse_table_{salt}"
        sep = d.sep_char
        desc = f"Collecting Result pairs into BTreeMap directly instead of Result<BTreeMap<_, _>, _> in {d.domain}"
        broken = f"""
use std::collections::BTreeMap;

fn parse_line(line: &str) -> Result<(String, u32), String> {{
    let (k, v) = line
        .split_once('{sep}')
        .ok_or_else(|| "missing separator".to_string())?;
    let num: u32 = v.trim().parse().map_err(|e: std::num::ParseIntError| e.to_string())?;
    Ok((k.trim().to_string(), num))
}}

/// Parse `"key{sep}num"` lines into an ordered `BTreeMap`.
pub fn {fn}(lines: &[&str]) -> Result<BTreeMap<String, u32>, String> {{
    let map: BTreeMap<String, u32> = lines.iter().copied().map(parse_line).collect();
    Ok(map)
}}
"""
        ref = f"""
use std::collections::BTreeMap;

fn parse_line(line: &str) -> Result<(String, u32), String> {{
    let (k, v) = line
        .split_once('{sep}')
        .ok_or_else(|| "missing separator".to_string())?;
    let num: u32 = v.trim().parse().map_err(|e: std::num::ParseIntError| e.to_string())?;
    Ok((k.trim().to_string(), num))
}}

/// Parse `"key{sep}num"` lines into an ordered `BTreeMap`.
pub fn {fn}(lines: &[&str]) -> Result<BTreeMap<String, u32>, String> {{
    lines.iter().copied().map(parse_line).collect()
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let map = {fn}(&["{w0}{sep}{n0}", "{w1}{sep}{n1}"]).unwrap();
    assert_eq!(map["{w0}"], {n0});
    assert_eq!(map["{w1}"], {n1});
    assert!({fn}(&["bad"]).is_err());
}}
"""
    return _make_task(
        task_id=f"p_typ_col_{d.domain}_v{sub}_s{salt}",
        category="type_ergonomics",
        error_code="E0277",
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_type_cow_and_slice_coercion(d: DomainTheme, sub: int, salt: int) -> RustTask:
    w0, w1, w2, _ = d.words
    if sub == 0:
        fn = f"{d.domain}_sanitize_slug_{salt}"
        desc = f"Cow<'_, str> if/else branches returning bare String and &str in {d.domain}"
        broken = f"""
use std::borrow::Cow;

/// Replace spaces with `'_'` in a {d.domain} identifier, avoiding allocation if already clean.
pub fn {fn}(raw: &str) -> Cow<'_, str> {{
    if raw.contains(' ') {{
        raw.replace(' ', "_")
    }} else {{
        raw
    }}
}}
"""
        ref = f"""
use std::borrow::Cow;

/// Replace spaces with `'_'` in a {d.domain} identifier, avoiding allocation if already clean.
pub fn {fn}(raw: &str) -> Cow<'_, str> {{
    if raw.contains(' ') {{
        Cow::Owned(raw.replace(' ', "_"))
    }} else {{
        Cow::Borrowed(raw)
    }}
}}
"""
        tests = f"""
use std::borrow::Cow;
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert!(matches!({fn}("{w0}"), Cow::Borrowed("{w0}")));
    assert_eq!({fn}("{w0} {w1}"), "{w0}_{w1}");
}}
"""
    elif sub == 1:
        fn = f"{d.domain}_count_prefixed_{salt}"
        desc = f"Passing &[String] to helper expecting &[&str] in {d.domain}"
        broken = f"""
fn count_matches(items: &[&str], prefix: &str) -> usize {{
    items.iter().filter(|s| s.starts_with(prefix)).count()
}}

/// Count how many owned {d.domain} strings start with `prefix`.
pub fn {fn}(items: &[String], prefix: &str) -> usize {{
    count_matches(items, prefix)
}}
"""
        ref = f"""
fn count_matches<S: AsRef<str>>(items: &[S], prefix: &str) -> usize {{
    items.iter().filter(|s| s.as_ref().starts_with(prefix)).count()
}}

/// Count how many owned {d.domain} strings start with `prefix`.
pub fn {fn}(items: &[String], prefix: &str) -> usize {{
    count_matches(items, prefix)
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let vals = vec!["{d.prefix}-{w0}".into(), "{w1}".into(), "{d.prefix}-{w2}".into()];
    assert_eq!({fn}(&vals, "{d.prefix}-"), 2);
}}
"""
    else:
        fn = f"{d.domain}_opt_label_or_{salt}"
        desc = f"Option<&String> vs Option<&str> mismatch on unwrap_or in {d.domain}"
        broken = f"""
/// Return the inner string slice if `opt` is `Some`, otherwise return `fallback`.
pub fn {fn}<'a>(opt: &'a Option<String>, fallback: &'a str) -> &'a str {{
    opt.as_ref().unwrap_or(&fallback)
}}
"""
        ref = f"""
/// Return the inner string slice if `opt` is `Some`, otherwise return `fallback`.
pub fn {fn}<'a>(opt: &'a Option<String>, fallback: &'a str) -> &'a str {{
    opt.as_deref().unwrap_or(fallback)
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let some = Some("{w0}".to_string());
    let none: Option<String> = None;
    assert_eq!({fn}(&some, "{w1}"), "{w0}");
    assert_eq!({fn}(&none, "{w1}"), "{w1}");
}}
"""
    return _make_task(
        task_id=f"p_typ_cow_{d.domain}_v{sub}_s{salt}",
        category="type_ergonomics",
        error_code="E0308",
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_type_int_width_casts(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, n3 = d.nums
    if sub == 0:
        fn = f"{d.domain}_mean_floor_{salt}"
        desc = f"Dividing u64 sum by usize slice length without explicit cast in {d.domain}"
        broken = f"""
/// Compute the integer-floored mean of `{d.domain}` `{d.metric}` samples.
pub fn {fn}(nums: &[u64]) -> Option<u64> {{
    if nums.is_empty() {{
        return None;
    }}
    let total: u64 = nums.iter().sum();
    Some(total / nums.len())
}}
"""
        ref = f"""
/// Compute the integer-floored mean of `{d.domain}` `{d.metric}` samples.
pub fn {fn}(nums: &[u64]) -> Option<u64> {{
    if nums.is_empty() {{
        return None;
    }}
    let total: u64 = nums.iter().sum();
    Some(total / (nums.len() as u64))
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(&[{n0}, {n1}, {n2}]), Some({(n0 + n1 + n2) // 3}));
    assert_eq!({fn}(&[]), None);
}}
"""
    elif sub == 1:
        fn = f"{d.domain}_rank_weighted_{salt}"
        desc = f"Multiplying i64 value by usize enumeration index without cast in {d.domain}"
        broken = f"""
/// Compute the 1-based position-weighted sum of `{d.domain}` `{d.metric}` readings.
pub fn {fn}(vals: &[i64]) -> i64 {{
    vals.iter().enumerate().map(|(i, &v)| v * (i + 1)).sum()
}}
"""
        ref = f"""
/// Compute the 1-based position-weighted sum of `{d.domain}` `{d.metric}` readings.
pub fn {fn}(vals: &[i64]) -> i64 {{
    vals.iter()
        .enumerate()
        .map(|(i, &v)| v * ((i + 1) as i64))
        .sum()
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(&[{n0}, {n1}, {n2}]), {n0 + n1 * 2 + n2 * 3});
}}
"""
    else:
        fn = f"{d.domain}_remaining_budget_{salt}"
        desc = f"Subtracting u32 sum from u64 limit without widening conversion in {d.domain}"
        broken = f"""
/// Subtract the sum of `used` `{d.metric}` chunks from `limit`, saturating at zero.
pub fn {fn}(limit: u64, used: &[u32]) -> u64 {{
    let total: u32 = used.iter().sum();
    limit.saturating_sub(total)
}}
"""
        ref = f"""
/// Subtract the sum of `used` `{d.metric}` chunks from `limit`, saturating at zero.
pub fn {fn}(limit: u64, used: &[u32]) -> u64 {{
    let total: u64 = used.iter().map(|&x| u64::from(x)).sum();
    limit.saturating_sub(total)
}}
"""
        limit = n3 + n2
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}({limit}, &[{n0}, {n1}]), {max(0, limit - n0 - n1)});
    assert_eq!({fn}(10, &[{n3}, {n2}]), 0);
}}
"""
    return _make_task(
        task_id=f"p_typ_int_{d.domain}_v{sub}_s{salt}",
        category="type_ergonomics",
        error_code="E0308",
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_type_box_dyn_error(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, _, _ = d.nums
    if sub == 0:
        st = f"{d.entity}Fault{salt}"
        fn = f"{d.domain}_checked_parse_{salt}"
        desc = f"Custom error {st} missing Display and std::error::Error impls for Box<dyn Error>"
        broken = f"""
use std::error::Error;

/// Error raised when a {d.domain} input is rejected.
#[derive(Debug)]
pub struct {st}(pub String);

/// Parse a non-empty {d.domain} `{d.metric}` value into `u64`.
pub fn {fn}(raw: &str) -> Result<u64, Box<dyn Error>> {{
    let trimmed = raw.trim();
    if trimmed.is_empty() {{
        return Err(Box::new({st}("blank input".to_string())));
    }}
    Ok(trimmed.parse::<u64>()?)
}}
"""
        ref = f"""
use std::error::Error;
use std::fmt;

/// Error raised when a {d.domain} input is rejected.
#[derive(Debug)]
pub struct {st}(pub String);

impl fmt::Display for {st} {{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {{
        f.write_str(&self.0)
    }}
}}

impl Error for {st} {{}}

/// Parse a non-empty {d.domain} `{d.metric}` value into `u64`.
pub fn {fn}(raw: &str) -> Result<u64, Box<dyn Error>> {{
    let trimmed = raw.trim();
    if trimmed.is_empty() {{
        return Err(Box::new({st}("blank input".to_string())));
    }}
    Ok(trimmed.parse::<u64>()?)
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(" {n0} ").unwrap(), {n0});
    assert!({fn}("   ").is_err());
    assert!({fn}("abc").is_err());
}}
"""
        code = "E0277"
    elif sub == 1:
        fn = f"{d.domain}_parse_send_err_{salt}"
        desc = f"Propagating Box<dyn Error> into Box<dyn Error + Send + Sync> in {d.domain}"
        broken = f"""
use std::error::Error;

fn parse_inner(raw: &str) -> Result<u64, Box<dyn Error>> {{
    let trimmed = raw.trim();
    if trimmed.is_empty() {{
        return Err("empty".into());
    }}
    Ok(trimmed.parse::<u64>()?)
}}

/// Parse a {d.domain} `{d.metric}` value returning a thread-safe boxed error.
pub fn {fn}(raw: &str) -> Result<u64, Box<dyn Error + Send + Sync>> {{
    let v = parse_inner(raw)?;
    Ok(v + {n0})
}}
"""
        ref = f"""
use std::error::Error;

fn parse_inner(raw: &str) -> Result<u64, Box<dyn Error + Send + Sync>> {{
    let trimmed = raw.trim();
    if trimmed.is_empty() {{
        return Err("empty".into());
    }}
    Ok(trimmed.parse::<u64>()?)
}}

/// Parse a {d.domain} `{d.metric}` value returning a thread-safe boxed error.
pub fn {fn}(raw: &str) -> Result<u64, Box<dyn Error + Send + Sync>> {{
    let v = parse_inner(raw)?;
    Ok(v + {n0})
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}("{n1}").unwrap(), {n1 + n0});
    assert!({fn}("").is_err());
}}
"""
        code = "E0277"
    else:
        fn = f"{d.domain}_validate_num_{salt}"
        desc = f"Returning bare &str Err without .into() for Box<dyn Error> in {d.domain}"
        broken = f"""
use std::error::Error;

/// Parse `raw` as `u64` and ensure it is at least {n0}.
pub fn {fn}(raw: &str) -> Result<u64, Box<dyn Error>> {{
    let val: u64 = raw.trim().parse()?;
    if val < {n0} {{
        return Err("below minimum");
    }}
    Ok(val)
}}
"""
        ref = f"""
use std::error::Error;

/// Parse `raw` as `u64` and ensure it is at least {n0}.
pub fn {fn}(raw: &str) -> Result<u64, Box<dyn Error>> {{
    let val: u64 = raw.trim().parse()?;
    if val < {n0} {{
        return Err("below minimum".into());
    }}
    Ok(val)
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}("{n1}").unwrap(), {n1});
    assert!({fn}("0").is_err());
}}
"""
        code = "E0308"
    return _make_task(
        task_id=f"p_typ_boxe_{d.domain}_v{sub}_s{salt}",
        category="type_ergonomics",
        error_code=code,
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_type_recursive_box_and_phantom(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, _ = d.nums
    if sub == 0:
        en = f"{d.entity}Expr{salt}"
        desc = f"Recursive enum {en} has infinite size without Box indirection"
        broken = f"""
/// Recursive arithmetic expression tree for {d.domain} rules.
#[derive(Debug, PartialEq, Eq)]
pub enum {en} {{
    Const(i64),
    Add({en}, {en}),
    Neg({en}),
}}

impl {en} {{
    /// Evaluate the expression tree.
    pub fn eval(&self) -> i64 {{
        match self {{
            Self::Const(v) => *v,
            Self::Add(a, b) => a.eval() + b.eval(),
            Self::Neg(inner) => -inner.eval(),
        }}
    }}
}}
"""
        ref = f"""
/// Recursive arithmetic expression tree for {d.domain} rules.
#[derive(Debug, PartialEq, Eq)]
pub enum {en} {{
    Const(i64),
    Add(Box<{en}>, Box<{en}>),
    Neg(Box<{en}>),
}}

impl {en} {{
    /// Evaluate the expression tree.
    pub fn eval(&self) -> i64 {{
        match self {{
            Self::Const(v) => *v,
            Self::Add(a, b) => a.eval() + b.eval(),
            Self::Neg(inner) => -inner.eval(),
        }}
    }}
}}
"""
        tests = f"""
use knurl_task::{en};

#[test]
fn test_{en.lower()}() {{
    let expr = {en}::Add(
        Box::new({en}::Const({n1})),
        Box::new({en}::Neg(Box::new({en}::Const({n0})))),
    );
    assert_eq!(expr.eval(), {n1 - n0});
}}
"""
        code = "E0072"
    elif sub == 1:
        st = f"{d.entity}ChainNode{salt}"
        desc = f"Recursive struct {st} has infinite size without Option<Box<Self>>"
        broken = f"""
/// Singly linked {d.domain} chain node.
#[derive(Debug, PartialEq, Eq)]
pub struct {st} {{
    pub value: i64,
    pub next: Option<{st}>,
}}

impl {st} {{
    /// Sum all values along the chain starting at `self`.
    pub fn total(&self) -> i64 {{
        self.value + self.next.as_ref().map_or(0, |n| n.total())
    }}
}}
"""
        ref = f"""
/// Singly linked {d.domain} chain node.
#[derive(Debug, PartialEq, Eq)]
pub struct {st} {{
    pub value: i64,
    pub next: Option<Box<{st}>>,
}}

impl {st} {{
    /// Sum all values along the chain starting at `self`.
    pub fn total(&self) -> i64 {{
        self.value + self.next.as_ref().map_or(0, |n| n.total())
    }}
}}
"""
        tests = f"""
use knurl_task::{st};

#[test]
fn test_{st.lower()}() {{
    let chain = {st} {{
        value: {n0},
        next: Some(Box::new({st} {{
            value: {n1},
            next: Some(Box::new({st} {{ value: {n2}, next: None }})),
        }})),
    }};
    assert_eq!(chain.total(), {n0 + n1 + n2});
}}
"""
        code = "E0072"
    else:
        st = f"{d.entity}TypedId{salt}"
        desc = f"Unused generic marker parameter T in {st} requiring PhantomData<T>"
        broken = f"""
/// Strongly-typed numeric ID tagged by phantom category `T` for {d.domain}.
#[derive(Debug, PartialEq, Eq)]
pub struct {st}<T> {{
    raw: u64,
}}

impl<T> {st}<T> {{
    /// Construct a typed ID wrapping `raw`.
    pub fn new(raw: u64) -> Self {{
        Self {{ raw }}
    }}

    /// Extract the underlying `u64` value.
    pub fn raw(&self) -> u64 {{
        self.raw
    }}
}}
"""
        ref = f"""
use std::marker::PhantomData;

/// Strongly-typed numeric ID tagged by phantom category `T` for {d.domain}.
#[derive(Debug, PartialEq, Eq)]
pub struct {st}<T> {{
    raw: u64,
    marker: PhantomData<T>,
}}

impl<T> {st}<T> {{
    /// Construct a typed ID wrapping `raw`.
    pub fn new(raw: u64) -> Self {{
        Self {{
            raw,
            marker: PhantomData,
        }}
    }}

    /// Extract the underlying `u64` value.
    pub fn raw(&self) -> u64 {{
        self.raw
    }}
}}
"""
        tests = f"""
use knurl_task::{st};

#[derive(Debug, PartialEq, Eq)]
struct TagA;

#[test]
fn test_{st.lower()}() {{
    let id = {st}::<TagA>::new({n2});
    assert_eq!(id.raw(), {n2});
    assert_eq!(id, {st}::<TagA>::new({n2}));
}}
"""
        code = "E0392"
    return _make_task(
        task_id=f"p_typ_rec_{d.domain}_v{sub}_s{salt}",
        category="type_ergonomics",
        error_code=code,
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_type_asref_borrow_lookup(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, _, _ = d.nums
    w0, w1, w2, _ = d.words
    if sub == 0:
        fn = f"{d.domain}_lookup_hash_{salt}"
        desc = f"Generic HashMap lookup by &Q missing Borrow<Q> and Hash + Eq bounds in {d.domain}"
        broken = f"""
use std::collections::HashMap;
use std::hash::Hash;

/// Look up `key` in `map` by borrowed form `&Q`, returning `fallback` when missing.
pub fn {fn}<K, V, Q>(map: &HashMap<K, V>, key: &Q, fallback: V) -> V
where
    K: Eq + Hash,
    V: Copy,
    Q: ?Sized,
{{
    map.get(key).copied().unwrap_or(fallback)
}}
"""
        ref = f"""
use std::borrow::Borrow;
use std::collections::HashMap;
use std::hash::Hash;

/// Look up `key` in `map` by borrowed form `&Q`, returning `fallback` when missing.
pub fn {fn}<K, V, Q>(map: &HashMap<K, V>, key: &Q, fallback: V) -> V
where
    K: Eq + Hash + Borrow<Q>,
    V: Copy,
    Q: Eq + Hash + ?Sized,
{{
    map.get(key).copied().unwrap_or(fallback)
}}
"""
        tests = f"""
use std::collections::HashMap;
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let map = HashMap::from([("{w0}".to_string(), {n0})]);
    assert_eq!({fn}(&map, "{w0}", 0), {n0});
    assert_eq!({fn}(&map, "other", {n1}), {n1});
}}
"""
        code = "E0277"
    elif sub == 1:
        fn = f"{d.domain}_join_asref_{salt}"
        desc = f"Generic slice joiner calling .as_ref() without AsRef<str> bound in {d.domain}"
        broken = f"""
/// Join any slice of string-like {d.domain} items with `sep`.
pub fn {fn}<S>(parts: &[S], sep: &str) -> String {{
    parts
        .iter()
        .map(|p| p.as_ref())
        .collect::<Vec<&str>>()
        .join(sep)
}}
"""
        ref = f"""
/// Join any slice of string-like {d.domain} items with `sep`.
pub fn {fn}<S: AsRef<str>>(parts: &[S], sep: &str) -> String {{
    parts
        .iter()
        .map(AsRef::as_ref)
        .collect::<Vec<&str>>()
        .join(sep)
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(&["{w0}", "{w1}"], "{d.sep_str}"), "{w0}{d.sep_str}{w1}");
    let owned = vec!["{w1}".to_string(), "{w2}".to_string()];
    assert_eq!({fn}(&owned, "{d.sep_str}"), "{w1}{d.sep_str}{w2}");
}}
"""
        code = "E0599"
    else:
        fn = f"{d.domain}_lookup_btree_{salt}"
        desc = f"Generic BTreeMap lookup by &Q missing Borrow<Q> and Ord bounds in {d.domain}"
        broken = f"""
use std::collections::BTreeMap;

/// Look up `key` in a `BTreeMap` via borrowed `&Q` and clone the value if present.
pub fn {fn}<K, V, Q>(map: &BTreeMap<K, V>, key: &Q) -> Option<V>
where
    K: Ord,
    V: Clone,
    Q: ?Sized,
{{
    map.get(key).cloned()
}}
"""
        ref = f"""
use std::borrow::Borrow;
use std::collections::BTreeMap;

/// Look up `key` in a `BTreeMap` via borrowed `&Q` and clone the value if present.
pub fn {fn}<K, V, Q>(map: &BTreeMap<K, V>, key: &Q) -> Option<V>
where
    K: Ord + Borrow<Q>,
    V: Clone,
    Q: Ord + ?Sized,
{{
    map.get(key).cloned()
}}
"""
        tests = f"""
use std::collections::BTreeMap;
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let map = BTreeMap::from([("{w0}".to_string(), "{w1}".to_string())]);
    assert_eq!({fn}(&map, "{w0}"), Some("{w1}".to_string()));
    assert_eq!({fn}(&map, "absent"), None);
}}
"""
        code = "E0277"
    return _make_task(
        task_id=f"p_typ_brw_{d.domain}_v{sub}_s{salt}",
        category="type_ergonomics",
        error_code=code,
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


# =============================================================================
# CATEGORY 5: tokio_async (8 families)
# =============================================================================


def fam_tokio_std_mutex_across_await(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, _ = d.nums
    w0, w1, _, _ = d.words
    if sub == 0:
        fn = f"{d.domain}_async_record_pair_{salt}"
        desc = f"std::sync::MutexGuard held across .await inside tokio::spawn in {d.domain}"
        broken = f"""
use std::sync::{{Arc, Mutex}};
use tokio::time::{{sleep, Duration}};

/// Spawn a task that appends `first`, yields for 1ms, appends `second`, and returns all items.
pub async fn {fn}(first: i64, second: i64) -> Vec<i64> {{
    let log = Arc::new(Mutex::new(Vec::new()));
    let shared = Arc::clone(&log);
    let handle = tokio::spawn(async move {{
        let mut guard = shared.lock().unwrap();
        guard.push(first);
        sleep(Duration::from_millis(1)).await;
        guard.push(second);
    }});
    handle.await.unwrap();
    let out_guard = log.lock().unwrap();
    out_guard.clone()
}}
"""
        ref = f"""
use std::sync::{{Arc, Mutex}};
use tokio::time::{{sleep, Duration}};

/// Spawn a task that appends `first`, yields for 1ms, appends `second`, and returns all items.
pub async fn {fn}(first: i64, second: i64) -> Vec<i64> {{
    let log = Arc::new(Mutex::new(Vec::new()));
    let shared = Arc::clone(&log);
    let handle = tokio::spawn(async move {{
        {{
            let mut guard = shared.lock().unwrap();
            guard.push(first);
        }}
        sleep(Duration::from_millis(1)).await;
        {{
            let mut guard = shared.lock().unwrap();
            guard.push(second);
        }}
    }});
    handle.await.unwrap();
    let out_guard = log.lock().unwrap();
    out_guard.clone()
}}
"""
        tests = f"""
use knurl_task::{fn};

#[tokio::test]
async fn test_{fn}() {{
    assert_eq!({fn}({n0}, {n1}).await, vec![{n0}, {n1}]);
}}
"""
    elif sub == 1:
        fn = f"{d.domain}_async_bump_map_{salt}"
        desc = f"std::sync::MutexGuard on HashMap held across yield_now().await in tokio::spawn in {d.domain}"
        broken = f"""
use std::collections::HashMap;
use std::sync::{{Arc, Mutex}};

/// Increment `key` by `delta` across two yields inside a spawned task and return the final count.
pub async fn {fn}(key: String, delta: i64) -> i64 {{
    let counts = Arc::new(Mutex::new(HashMap::<String, i64>::new()));
    let shared = Arc::clone(&counts);
    let k = key.clone();
    tokio::spawn(async move {{
        let mut guard = shared.lock().unwrap();
        *guard.entry(k.clone()).or_insert(0) += delta;
        tokio::task::yield_now().await;
        *guard.entry(k).or_insert(0) += delta;
    }})
    .await
    .unwrap();
    let out_guard = counts.lock().unwrap();
    out_guard[&key]
}}
"""
        ref = f"""
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::Mutex;

/// Increment `key` by `delta` across two yields inside a spawned task and return the final count.
pub async fn {fn}(key: String, delta: i64) -> i64 {{
    let counts = Arc::new(Mutex::new(HashMap::<String, i64>::new()));
    let shared = Arc::clone(&counts);
    let k = key.clone();
    tokio::spawn(async move {{
        let mut guard = shared.lock().await;
        *guard.entry(k.clone()).or_insert(0) += delta;
        tokio::task::yield_now().await;
        *guard.entry(k).or_insert(0) += delta;
    }})
    .await
    .unwrap();
    let out_guard = counts.lock().await;
    out_guard[&key]
}}
"""
        tests = f"""
use knurl_task::{fn};

#[tokio::test]
async fn test_{fn}() {{
    assert_eq!({fn}("{w0}".into(), {n2}).await, {n2 * 2});
}}
"""
    else:
        fn = f"{d.domain}_async_append_note_{salt}"
        sep = d.sep_char
        desc = f"std::sync::Mutex<String> guard held across sleep().await in tokio::spawn in {d.domain}"
        broken = f"""
use std::sync::{{Arc, Mutex}};
use tokio::time::{{sleep, Duration}};

/// Build `"{{a}}{sep}{{b}}"` asynchronously inside a spawned task and return the string.
pub async fn {fn}(a: String, b: String) -> String {{
    let buf = Arc::new(Mutex::new(String::new()));
    let shared = Arc::clone(&buf);
    tokio::spawn(async move {{
        let mut guard = shared.lock().unwrap();
        guard.push_str(&a);
        guard.push('{sep}');
        sleep(Duration::from_millis(1)).await;
        guard.push_str(&b);
    }})
    .await
    .unwrap();
    let out_guard = buf.lock().unwrap();
    out_guard.clone()
}}
"""
        ref = f"""
use std::sync::{{Arc, Mutex}};
use tokio::time::{{sleep, Duration}};

/// Build `"{{a}}{sep}{{b}}"` asynchronously inside a spawned task and return the string.
pub async fn {fn}(a: String, b: String) -> String {{
    let buf = Arc::new(Mutex::new(String::new()));
    let shared = Arc::clone(&buf);
    tokio::spawn(async move {{
        {{
            let mut guard = shared.lock().unwrap();
            guard.push_str(&a);
            guard.push('{sep}');
        }}
        sleep(Duration::from_millis(1)).await;
        {{
            let mut guard = shared.lock().unwrap();
            guard.push_str(&b);
        }}
    }})
    .await
    .unwrap();
    let out_guard = buf.lock().unwrap();
    out_guard.clone()
}}
"""
        tests = f"""
use knurl_task::{fn};

#[tokio::test]
async fn test_{fn}() {{
    assert_eq!({fn}("{w0}".into(), "{w1}".into()).await, "{w0}{sep}{w1}");
}}
"""
    return _make_task(
        task_id=f"p_tok_mtx_{d.domain}_v{sub}_s{salt}",
        category="tokio_async",
        error_code="future_not_send",
        description=desc,
        cargo_toml=TOKIO_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_tokio_rc_refcell_await(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, _ = d.nums
    w0, _, _, _ = d.words
    if sub == 0:
        fn = f"{d.domain}_async_tag_rc_{salt}"
        desc = f"Rc<String> held across .await inside tokio::spawn in {d.domain}"
        broken = f"""
use std::rc::Rc;

/// Spawn a task that yields and formats `"{{prefix}}-{{id}}"`.
pub async fn {fn}(prefix: String, id: u32) -> String {{
    let label = Rc::new(prefix);
    tokio::spawn(async move {{
        tokio::task::yield_now().await;
        format!("{{label}}-{{id}}")
    }})
    .await
    .unwrap()
}}
"""
        ref = f"""
use std::sync::Arc;

/// Spawn a task that yields and formats `"{{prefix}}-{{id}}"`.
pub async fn {fn}(prefix: String, id: u32) -> String {{
    let label = Arc::new(prefix);
    tokio::spawn(async move {{
        tokio::task::yield_now().await;
        format!("{{label}}-{{id}}")
    }})
    .await
    .unwrap()
}}
"""
        tests = f"""
use knurl_task::{fn};

#[tokio::test]
async fn test_{fn}() {{
    assert_eq!({fn}("{w0}".into(), {n0}).await, "{w0}-{n0}");
}}
"""
    elif sub == 1:
        fn = f"{d.domain}_async_refcell_log_{salt}"
        desc = f"Rc<RefCell<Vec<i64>>> moved into tokio::spawn instead of Arc<tokio::sync::Mutex<_>> in {d.domain}"
        broken = f"""
use std::cell::RefCell;
use std::rc::Rc;

/// Collect doubled values asynchronously across spawned tasks and return sorted results.
pub async fn {fn}(items: Vec<i64>) -> Vec<i64> {{
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut handles = Vec::new();
    for x in items {{
        let slot = Rc::clone(&log);
        handles.push(tokio::spawn(async move {{
            tokio::task::yield_now().await;
            slot.borrow_mut().push(x * 2);
        }}));
    }}
    for h in handles {{
        h.await.unwrap();
    }}
    let mut out = log.borrow().clone();
    out.sort();
    out
}}
"""
        ref = f"""
use std::sync::Arc;
use tokio::sync::Mutex;

/// Collect doubled values asynchronously across spawned tasks and return sorted results.
pub async fn {fn}(items: Vec<i64>) -> Vec<i64> {{
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut handles = Vec::new();
    for x in items {{
        let slot = Arc::clone(&log);
        handles.push(tokio::spawn(async move {{
            tokio::task::yield_now().await;
            slot.lock().await.push(x * 2);
        }}));
    }}
    for h in handles {{
        h.await.unwrap();
    }}
    let mut out = log.lock().await.clone();
    out.sort();
    out
}}
"""
        expected = sorted([n0 * 2, n1 * 2, n2 * 2])
        tests = f"""
use knurl_task::{fn};

#[tokio::test]
async fn test_{fn}() {{
    assert_eq!({fn}(vec![{n2}, {n0}, {n1}]).await, vec!{expected});
}}
"""
    else:
        fn = f"{d.domain}_async_rc_slice_{salt}"
        desc = f"Rc<Vec<i64>> held across sleep().await in tokio::spawn in {d.domain}"
        broken = f"""
use std::rc::Rc;
use tokio::time::{{sleep, Duration}};

/// Sum a shared {d.domain} vector across two spawned tasks after a 1ms sleep.
pub async fn {fn}(vals: Vec<i64>) -> i64 {{
    let shared = Rc::new(vals);
    let a = Rc::clone(&shared);
    let b = Rc::clone(&shared);
    let t1 = tokio::spawn(async move {{
        sleep(Duration::from_millis(1)).await;
        a.iter().sum::<i64>()
    }});
    let t2 = tokio::spawn(async move {{
        sleep(Duration::from_millis(1)).await;
        b.len() as i64
    }});
    t1.await.unwrap() + t2.await.unwrap()
}}
"""
        ref = f"""
use std::sync::Arc;
use tokio::time::{{sleep, Duration}};

/// Sum a shared {d.domain} vector across two spawned tasks after a 1ms sleep.
pub async fn {fn}(vals: Vec<i64>) -> i64 {{
    let shared = Arc::new(vals);
    let a = Arc::clone(&shared);
    let b = Arc::clone(&shared);
    let t1 = tokio::spawn(async move {{
        sleep(Duration::from_millis(1)).await;
        a.iter().sum::<i64>()
    }});
    let t2 = tokio::spawn(async move {{
        sleep(Duration::from_millis(1)).await;
        b.len() as i64
    }});
    t1.await.unwrap() + t2.await.unwrap()
}}
"""
        tests = f"""
use knurl_task::{fn};

#[tokio::test]
async fn test_{fn}() {{
    assert_eq!({fn}(vec![{n0}, {n1}, {n2}]).await, {n0 + n1 + n2 + 3});
}}
"""
    return _make_task(
        task_id=f"p_tok_rc_{d.domain}_v{sub}_s{salt}",
        category="tokio_async",
        error_code="future_not_send",
        description=desc,
        cargo_toml=TOKIO_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_tokio_non_static_spawn(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, _ = d.nums
    w0, w1, _, _ = d.words
    if sub == 0:
        fn = f"{d.domain}_spawn_prefix_tags_{salt}"
        desc = f"Non-'static &str prefix borrowed into tokio::spawn in {d.domain}"
        broken = f"""
/// Prefix each item with `prefix` inside spawned tasks and return sorted results.
pub async fn {fn}(prefix: &str, items: Vec<String>) -> Vec<String> {{
    let mut handles = Vec::new();
    for item in items {{
        handles.push(tokio::spawn(async move {{
            tokio::task::yield_now().await;
            format!("{{prefix}}:{{item}}")
        }}));
    }}
    let mut out = Vec::new();
    for h in handles {{
        out.push(h.await.unwrap());
    }}
    out.sort();
    out
}}
"""
        ref = f"""
use std::sync::Arc;

/// Prefix each item with `prefix` inside spawned tasks and return sorted results.
pub async fn {fn}(prefix: &str, items: Vec<String>) -> Vec<String> {{
    let shared_prefix: Arc<str> = Arc::from(prefix);
    let mut handles = Vec::new();
    for item in items {{
        let p = Arc::clone(&shared_prefix);
        handles.push(tokio::spawn(async move {{
            tokio::task::yield_now().await;
            format!("{{p}}:{{item}}")
        }}));
    }}
    let mut out = Vec::new();
    for h in handles {{
        out.push(h.await.unwrap());
    }}
    out.sort();
    out
}}
"""
        expected = sorted([f"{d.prefix}:{w0}", f"{d.prefix}:{w1}"])
        tests = f"""
use knurl_task::{fn};

#[tokio::test]
async fn test_{fn}() {{
    assert_eq!(
        {fn}("{d.prefix}", vec!["{w1}".into(), "{w0}".into()]).await,
        vec!["{expected[0]}".to_string(), "{expected[1]}".to_string()]
    );
}}
"""
    elif sub == 1:
        fn = f"{d.domain}_spawn_weighted_sum_{salt}"
        desc = f"Non-'static &[i64] slice borrowed into tokio::spawn in {d.domain}"
        broken = f"""
/// Compute `sum(w * factor)` on a spawned Tokio task.
pub async fn {fn}(weights: &[i64], factor: i64) -> i64 {{
    tokio::spawn(async move {{
        tokio::task::yield_now().await;
        weights.iter().map(|&w| w * factor).sum()
    }})
    .await
    .unwrap()
}}
"""
        ref = f"""
/// Compute `sum(w * factor)` on a spawned Tokio task.
pub async fn {fn}(weights: &[i64], factor: i64) -> i64 {{
    let owned = weights.to_vec();
    tokio::spawn(async move {{
        tokio::task::yield_now().await;
        owned.iter().map(|&w| w * factor).sum()
    }})
    .await
    .unwrap()
}}
"""
        tests = f"""
use knurl_task::{fn};

#[tokio::test]
async fn test_{fn}() {{
    assert_eq!({fn}(&[{n0}, {n1}, {n2}], 2).await, {(n0 + n1 + n2) * 2});
}}
"""
    else:
        st = f"{d.entity}AsyncClient{salt}"
        desc = f"Borrowing &self inside tokio::spawn in async method of {st}"
        broken = f"""
/// Async {d.domain} client dispatching labeled work onto Tokio tasks.
pub struct {st} {{
    tag: String,
}}

impl {st} {{
    /// Create a new `{st}` with label `tag`.
    pub fn new(tag: &str) -> Self {{
        Self {{ tag: tag.to_string() }}
    }}

    /// Spawn a background task returning `"{{self.tag}}#{{seq}}"`.
    pub async fn dispatch(&self, seq: u32) -> String {{
        tokio::spawn(async move {{
            tokio::task::yield_now().await;
            format!("{{}}#{{seq}}", self.tag)
        }})
        .await
        .unwrap()
    }}
}}
"""
        ref = f"""
/// Async {d.domain} client dispatching labeled work onto Tokio tasks.
pub struct {st} {{
    tag: String,
}}

impl {st} {{
    /// Create a new `{st}` with label `tag`.
    pub fn new(tag: &str) -> Self {{
        Self {{ tag: tag.to_string() }}
    }}

    /// Spawn a background task returning `"{{self.tag}}#{{seq}}"`.
    pub async fn dispatch(&self, seq: u32) -> String {{
        let tag = self.tag.clone();
        tokio::spawn(async move {{
            tokio::task::yield_now().await;
            format!("{{tag}}#{{seq}}")
        }})
        .await
        .unwrap()
    }}
}}
"""
        tests = f"""
use knurl_task::{st};

#[tokio::test]
async fn test_{st.lower()}() {{
    let c = {st}::new("{w0}");
    assert_eq!(c.dispatch({n0}).await, "{w0}#{n0}");
}}
"""
    return _make_task(
        task_id=f"p_tok_stat_{d.domain}_v{sub}_s{salt}",
        category="tokio_async",
        error_code="E0521",
        description=desc,
        cargo_toml=TOKIO_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_tokio_mpsc_and_mutex_fanout(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, _ = d.nums
    w0, w1, _, _ = d.words
    scale = salt + 2
    if sub == 0:
        fn = f"{d.domain}_mpsc_fanout_{salt}"
        desc = f"mpsc::Sender moved into tokio::spawn inside loop without clone in {d.domain}"
        broken = f"""
use tokio::sync::mpsc;

/// Spawn one task per value to send `v * {scale}` over an `mpsc` channel and sum all received results.
pub async fn {fn}(values: Vec<i64>) -> i64 {{
    let (tx, mut rx) = mpsc::channel(values.len().max(1));
    for v in values {{
        tokio::spawn(async move {{
            let _ = tx.send(v * {scale}).await;
        }});
    }}
    drop(tx);
    let mut total = 0;
    while let Some(item) = rx.recv().await {{
        total += item;
    }}
    total
}}
"""
        ref = f"""
use tokio::sync::mpsc;

/// Spawn one task per value to send `v * {scale}` over an `mpsc` channel and sum all received results.
pub async fn {fn}(values: Vec<i64>) -> i64 {{
    let (tx, mut rx) = mpsc::channel(values.len().max(1));
    for v in values {{
        let sender = tx.clone();
        tokio::spawn(async move {{
            let _ = sender.send(v * {scale}).await;
        }});
    }}
    drop(tx);
    let mut total = 0;
    while let Some(item) = rx.recv().await {{
        total += item;
    }}
    total
}}
"""
        tests = f"""
use knurl_task::{fn};

#[tokio::test]
async fn test_{fn}() {{
    assert_eq!({fn}(vec![{n0}, {n1}, {n2}]).await, {(n0 + n1 + n2) * scale});
    assert_eq!({fn}(vec![]).await, 0);
}}
"""
    elif sub == 1:
        fn = f"{d.domain}_mutex_fanout_{salt}"
        desc = f"Arc<tokio::sync::Mutex<Vec<i64>>> moved into tokio::spawn loop without Arc::clone in {d.domain}"
        broken = f"""
use std::sync::Arc;
use tokio::sync::Mutex;

/// Push `v + {scale}` concurrently into a shared `tokio::sync::Mutex<Vec<i64>>` and return sorted results.
pub async fn {fn}(values: Vec<i64>) -> Vec<i64> {{
    let shared = Arc::new(Mutex::new(Vec::new()));
    let mut handles = Vec::new();
    for v in values {{
        handles.push(tokio::spawn(async move {{
            tokio::task::yield_now().await;
            shared.lock().await.push(v + {scale});
        }}));
    }}
    for h in handles {{
        h.await.unwrap();
    }}
    let mut out = shared.lock().await.clone();
    out.sort();
    out
}}
"""
        ref = f"""
use std::sync::Arc;
use tokio::sync::Mutex;

/// Push `v + {scale}` concurrently into a shared `tokio::sync::Mutex<Vec<i64>>` and return sorted results.
pub async fn {fn}(values: Vec<i64>) -> Vec<i64> {{
    let shared = Arc::new(Mutex::new(Vec::new()));
    let mut handles = Vec::new();
    for v in values {{
        let slot = Arc::clone(&shared);
        handles.push(tokio::spawn(async move {{
            tokio::task::yield_now().await;
            slot.lock().await.push(v + {scale});
        }}));
    }}
    for h in handles {{
        h.await.unwrap();
    }}
    let mut out = shared.lock().await.clone();
    out.sort();
    out
}}
"""
        expected = sorted([n0 + scale, n1 + scale, n2 + scale])
        tests = f"""
use knurl_task::{fn};

#[tokio::test]
async fn test_{fn}() {{
    assert_eq!({fn}(vec![{n2}, {n0}, {n1}]).await, vec!{expected});
}}
"""
    else:
        fn = f"{d.domain}_rwlock_fanout_{salt}"
        desc = f"Arc<tokio::sync::RwLock<BTreeMap<...>>> moved into tokio::spawn loop without Arc::clone in {d.domain}"
        broken = f"""
use std::collections::BTreeMap;
use std::sync::Arc;
use tokio::sync::RwLock;

/// Aggregate `(key, delta)` updates concurrently via `tokio::sync::RwLock<BTreeMap<String, i64>>`.
pub async fn {fn}(updates: Vec<(String, i64)>) -> BTreeMap<String, i64> {{
    let state = Arc::new(RwLock::new(BTreeMap::<String, i64>::new()));
    let mut handles = Vec::new();
    for (k, delta) in updates {{
        handles.push(tokio::spawn(async move {{
            tokio::task::yield_now().await;
            *state.write().await.entry(k).or_insert(0) += delta;
        }}));
    }}
    for h in handles {{
        h.await.unwrap();
    }}
    let out_guard = state.read().await;
    out_guard.clone()
}}
"""
        ref = f"""
use std::collections::BTreeMap;
use std::sync::Arc;
use tokio::sync::RwLock;

/// Aggregate `(key, delta)` updates concurrently via `tokio::sync::RwLock<BTreeMap<String, i64>>`.
pub async fn {fn}(updates: Vec<(String, i64)>) -> BTreeMap<String, i64> {{
    let state = Arc::new(RwLock::new(BTreeMap::<String, i64>::new()));
    let mut handles = Vec::new();
    for (k, delta) in updates {{
        let shared = Arc::clone(&state);
        handles.push(tokio::spawn(async move {{
            tokio::task::yield_now().await;
            *shared.write().await.entry(k).or_insert(0) += delta;
        }}));
    }}
    for h in handles {{
        h.await.unwrap();
    }}
    let out_guard = state.read().await;
    out_guard.clone()
}}
"""
        tests = f"""
use knurl_task::{fn};

#[tokio::test]
async fn test_{fn}() {{
    let map = {fn}(vec![("{w0}".into(), {n0}), ("{w1}".into(), {n1}), ("{w0}".into(), {n2})]).await;
    assert_eq!(map["{w0}"], {n0 + n2});
    assert_eq!(map["{w1}"], {n1});
}}
"""
    return _make_task(
        task_id=f"p_tok_fan_{d.domain}_v{sub}_s{salt}",
        category="tokio_async",
        error_code="E0382",
        description=desc,
        cargo_toml=TOKIO_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_tokio_rwlock_and_oneshot(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, _, _ = d.nums
    w0, w1, _, _ = d.words
    if sub == 0:
        st = f"{d.entity}Completer{salt}"
        desc = f"Moving tokio::sync::oneshot::Sender out of &mut self without Option::take in {st}"
        broken = f"""
use tokio::sync::oneshot;

/// One-shot responder wrapping a `tokio::sync::oneshot::Sender<i64>` for {d.domain}.
pub struct {st} {{
    tx: Option<oneshot::Sender<i64>>,
}}

impl {st} {{
    /// Create a `{st}` and its paired receiver.
    pub fn channel() -> (Self, oneshot::Receiver<i64>) {{
        let (tx, rx) = oneshot::channel();
        (Self {{ tx: Some(tx) }}, rx)
    }}

    /// Deliver `value` once; returns `true` on the first successful send and `false` thereafter.
    pub fn resolve(&mut self, value: i64) -> bool {{
        if let Some(tx) = self.tx {{
            tx.send(value).is_ok()
        }} else {{
            false
        }}
    }}
}}
"""
        ref = f"""
use tokio::sync::oneshot;

/// One-shot responder wrapping a `tokio::sync::oneshot::Sender<i64>` for {d.domain}.
pub struct {st} {{
    tx: Option<oneshot::Sender<i64>>,
}}

impl {st} {{
    /// Create a `{st}` and its paired receiver.
    pub fn channel() -> (Self, oneshot::Receiver<i64>) {{
        let (tx, rx) = oneshot::channel();
        (Self {{ tx: Some(tx) }}, rx)
    }}

    /// Deliver `value` once; returns `true` on the first successful send and `false` thereafter.
    pub fn resolve(&mut self, value: i64) -> bool {{
        if let Some(tx) = self.tx.take() {{
            tx.send(value).is_ok()
        }} else {{
            false
        }}
    }}
}}
"""
        tests = f"""
use knurl_task::{st};

#[tokio::test]
async fn test_{st.lower()}() {{
    let (mut comp, rx) = {st}::channel();
    assert!(comp.resolve({n0}));
    assert!(!comp.resolve({n1}));
    assert_eq!(rx.await.unwrap(), {n0});
}}
"""
        code = "E0507"
    elif sub == 1:
        st = f"{d.entity}AsyncStore{salt}"
        desc = f"Returning &str borrowed from tokio::sync::RwLockReadGuard in {st}"
        broken = f"""
use std::collections::HashMap;
use tokio::sync::RwLock;

/// Async key-value store backed by `tokio::sync::RwLock` for {d.domain}.
#[derive(Default)]
pub struct {st} {{
    inner: RwLock<HashMap<String, String>>,
}}

impl {st} {{
    /// Create an empty `{st}`.
    pub fn new() -> Self {{
        Self::default()
    }}

    /// Insert a `(key, value)` pair.
    pub async fn put(&self, key: String, value: String) {{
        self.inner.write().await.insert(key, value);
    }}

    /// Read the value for `key` if present.
    pub async fn get(&self, key: &str) -> Option<&str> {{
        let guard = self.inner.read().await;
        guard.get(key).map(String::as_str)
    }}
}}
"""
        ref = f"""
use std::collections::HashMap;
use tokio::sync::RwLock;

/// Async key-value store backed by `tokio::sync::RwLock` for {d.domain}.
#[derive(Default)]
pub struct {st} {{
    inner: RwLock<HashMap<String, String>>,
}}

impl {st} {{
    /// Create an empty `{st}`.
    pub fn new() -> Self {{
        Self::default()
    }}

    /// Insert a `(key, value)` pair.
    pub async fn put(&self, key: String, value: String) {{
        self.inner.write().await.insert(key, value);
    }}

    /// Read the value for `key` if present.
    pub async fn get(&self, key: &str) -> Option<String> {{
        let guard = self.inner.read().await;
        guard.get(key).cloned()
    }}
}}
"""
        tests = f"""
use knurl_task::{st};

#[tokio::test]
async fn test_{st.lower()}() {{
    let store = {st}::new();
    store.put("{w0}".into(), "{w1}".into()).await;
    assert_eq!(store.get("{w0}").await, Some("{w1}".to_string()));
    assert_eq!(store.get("missing").await, None);
}}
"""
        code = "E0515"
    else:
        fn = f"{d.domain}_rwlock_read_yield_{salt}"
        desc = f"std::sync::RwLockReadGuard held across .await inside tokio::spawn in {d.domain}"
        broken = f"""
use std::sync::{{Arc, RwLock}};

/// Read the length of a shared {d.domain} vector in a spawned task across a yield point.
pub async fn {fn}(items: Vec<i64>) -> (usize, i64) {{
    let shared = Arc::new(RwLock::new(items));
    let reader = Arc::clone(&shared);
    tokio::spawn(async move {{
        let guard = reader.read().unwrap();
        let len = guard.len();
        tokio::task::yield_now().await;
        let sum: i64 = guard.iter().sum();
        (len, sum)
    }})
    .await
    .unwrap()
}}
"""
        ref = f"""
use std::sync::{{Arc, RwLock}};

/// Read the length of a shared {d.domain} vector in a spawned task across a yield point.
pub async fn {fn}(items: Vec<i64>) -> (usize, i64) {{
    let shared = Arc::new(RwLock::new(items));
    let reader = Arc::clone(&shared);
    tokio::spawn(async move {{
        let len = reader.read().unwrap().len();
        tokio::task::yield_now().await;
        let sum: i64 = reader.read().unwrap().iter().sum();
        (len, sum)
    }})
    .await
    .unwrap()
}}
"""
        tests = f"""
use knurl_task::{fn};

#[tokio::test]
async fn test_{fn}() {{
    assert_eq!({fn}(vec![{n0}, {n1}]).await, (2, {n0 + n1}));
}}
"""
        code = "future_not_send"
    return _make_task(
        task_id=f"p_tok_rw_{d.domain}_v{sub}_s{salt}",
        category="tokio_async",
        error_code=code,
        description=desc,
        cargo_toml=TOKIO_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_tokio_select_pin(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, _ = d.nums
    if sub == 0:
        fn = f"{d.domain}_drain_until_done_{salt}"
        desc = f"Polling unpinned async block via &mut in tokio::select! without tokio::pin! in {d.domain}"
        broken = f"""
use tokio::sync::mpsc;
use tokio::time::{{sleep, Duration}};

/// Drain all items from `rx` until `delay_ms` elapses, returning `(items, "done")`.
pub async fn {fn}(mut rx: mpsc::Receiver<i64>, delay_ms: u64) -> (Vec<i64>, &'static str) {{
    let mut done = async {{
        sleep(Duration::from_millis(delay_ms)).await;
        "done"
    }};
    let mut seen = Vec::new();
    loop {{
        tokio::select! {{
            biased;
            Some(v) = rx.recv() => seen.push(v),
            status = &mut done => return (seen, status),
        }}
    }}
}}
"""
        ref = f"""
use tokio::sync::mpsc;
use tokio::time::{{sleep, Duration}};

/// Drain all items from `rx` until `delay_ms` elapses, returning `(items, "done")`.
pub async fn {fn}(mut rx: mpsc::Receiver<i64>, delay_ms: u64) -> (Vec<i64>, &'static str) {{
    let done = async {{
        sleep(Duration::from_millis(delay_ms)).await;
        "done"
    }};
    tokio::pin!(done);
    let mut seen = Vec::new();
    loop {{
        tokio::select! {{
            biased;
            Some(v) = rx.recv() => seen.push(v),
            status = &mut done => return (seen, status),
        }}
    }}
}}
"""
        tests = f"""
use tokio::sync::mpsc;
use knurl_task::{fn};

#[tokio::test]
async fn test_{fn}() {{
    let (tx, rx) = mpsc::channel(8);
    tx.send({n0}).await.unwrap();
    tx.send({n1}).await.unwrap();
    drop(tx);
    assert_eq!({fn}(rx, 2).await, (vec![{n0}, {n1}], "done"));
}}
"""
    elif sub == 1:
        fn = f"{d.domain}_sum_until_timer_{salt}"
        desc = f"Polling unpinned tokio::time::Sleep across tokio::select! loop without tokio::pin! in {d.domain}"
        broken = f"""
use tokio::sync::mpsc;
use tokio::time::{{sleep, Duration}};

/// Sum all `{d.metric}` values received from `rx` before `window_ms` expires.
pub async fn {fn}(mut rx: mpsc::Receiver<i64>, window_ms: u64) -> i64 {{
    let mut timer = sleep(Duration::from_millis(window_ms));
    let mut total = 0;
    loop {{
        tokio::select! {{
            biased;
            Some(v) = rx.recv() => total += v,
            _ = &mut timer => return total,
        }}
    }}
}}
"""
        ref = f"""
use tokio::sync::mpsc;
use tokio::time::{{sleep, Duration}};

/// Sum all `{d.metric}` values received from `rx` before `window_ms` expires.
pub async fn {fn}(mut rx: mpsc::Receiver<i64>, window_ms: u64) -> i64 {{
    let timer = sleep(Duration::from_millis(window_ms));
    tokio::pin!(timer);
    let mut total = 0;
    loop {{
        tokio::select! {{
            biased;
            Some(v) = rx.recv() => total += v,
            _ = &mut timer => return total,
        }}
    }}
}}
"""
        tests = f"""
use tokio::sync::mpsc;
use knurl_task::{fn};

#[tokio::test]
async fn test_{fn}() {{
    let (tx, rx) = mpsc::channel(8);
    tx.send({n0}).await.unwrap();
    tx.send({n2}).await.unwrap();
    drop(tx);
    assert_eq!({fn}(rx, 2).await, {n0 + n2});
}}
"""
    else:
        fn = f"{d.domain}_race_deadline_{salt}"
        desc = f"Polling generic !Unpin Future via &mut in tokio::select! without tokio::pin! in {d.domain}"
        broken = f"""
use std::future::Future;
use tokio::time::{{sleep, Duration}};

/// Race `fut` against a `limit_ms` deadline, returning `Some(val)` if `fut` finishes first.
pub async fn {fn}<F: Future<Output = i64>>(mut fut: F, limit_ms: u64) -> Option<i64> {{
    tokio::select! {{
        val = &mut fut => Some(val),
        _ = sleep(Duration::from_millis(limit_ms)) => None,
    }}
}}
"""
        ref = f"""
use std::future::Future;
use tokio::time::{{sleep, Duration}};

/// Race `fut` against a `limit_ms` deadline, returning `Some(val)` if `fut` finishes first.
pub async fn {fn}<F: Future<Output = i64>>(fut: F, limit_ms: u64) -> Option<i64> {{
    tokio::pin!(fut);
    tokio::select! {{
        val = &mut fut => Some(val),
        _ = sleep(Duration::from_millis(limit_ms)) => None,
    }}
}}
"""
        tests = f"""
use knurl_task::{fn};

#[tokio::test]
async fn test_{fn}() {{
    let fast = async {{
        tokio::task::yield_now().await;
        {n1}
    }};
    assert_eq!({fn}(fast, 5).await, Some({n1}));
}}
"""
    return _make_task(
        task_id=f"p_tok_sel_{d.domain}_v{sub}_s{salt}",
        category="tokio_async",
        error_code="E0277",
        description=desc,
        cargo_toml=TOKIO_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_tokio_timeout_and_try_join(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, _, _ = d.nums
    w0, _, _, _ = d.words
    if sub == 0:
        fn = f"{d.domain}_timeout_parse_{salt}"
        desc = f"Nested Result from tokio::time::timeout not unwrapped/mapped in {d.domain}"
        broken = f"""
use tokio::time::{{timeout, Duration}};

/// Parse `raw` asynchronously within `timeout_ms`, returning `"timeout"` on expiry.
pub async fn {fn}(raw: &str, timeout_ms: u64) -> Result<u64, String> {{
    let work = async {{
        tokio::task::yield_now().await;
        raw.trim().parse::<u64>().map_err(|e| e.to_string())
    }};
    let val: u64 = timeout(Duration::from_millis(timeout_ms), work).await?;
    Ok(val)
}}
"""
        ref = f"""
use tokio::time::{{timeout, Duration}};

/// Parse `raw` asynchronously within `timeout_ms`, returning `"timeout"` on expiry.
pub async fn {fn}(raw: &str, timeout_ms: u64) -> Result<u64, String> {{
    let work = async {{
        tokio::task::yield_now().await;
        raw.trim().parse::<u64>().map_err(|e| e.to_string())
    }};
    timeout(Duration::from_millis(timeout_ms), work)
        .await
        .map_err(|_| "timeout".to_string())?
}}
"""
        tests = f"""
use knurl_task::{fn};

#[tokio::test]
async fn test_{fn}() {{
    assert_eq!({fn}(" {n0} ", 5).await, Ok({n0}));
    assert!({fn}("bad", 5).await.is_err());
}}
"""
        code = "E0277"
    elif sub == 1:
        fn = f"{d.domain}_try_join_pair_{salt}"
        desc = f"tokio::try_join! branches returning mismatched error types in {d.domain}"
        broken = f"""
use std::num::ParseIntError;

async fn parse_metric(raw: &str) -> Result<i64, ParseIntError> {{
    tokio::task::yield_now().await;
    raw.trim().parse::<i64>()
}}

async fn check_tag(tag: &str) -> Result<String, String> {{
    tokio::task::yield_now().await;
    let t = tag.trim();
    if t.is_empty() {{
        Err("empty tag".to_string())
    }} else {{
        Ok(t.to_string())
    }}
}}

/// Concurrently parse `raw` and validate `tag`, returning `(metric, tag)` or a `String` error.
pub async fn {fn}(raw: &str, tag: &str) -> Result<(i64, String), String> {{
    tokio::try_join!(parse_metric(raw), check_tag(tag))
}}
"""
        ref = f"""
use std::num::ParseIntError;

async fn parse_metric(raw: &str) -> Result<i64, ParseIntError> {{
    tokio::task::yield_now().await;
    raw.trim().parse::<i64>()
}}

async fn check_tag(tag: &str) -> Result<String, String> {{
    tokio::task::yield_now().await;
    let t = tag.trim();
    if t.is_empty() {{
        Err("empty tag".to_string())
    }} else {{
        Ok(t.to_string())
    }}
}}

/// Concurrently parse `raw` and validate `tag`, returning `(metric, tag)` or a `String` error.
pub async fn {fn}(raw: &str, tag: &str) -> Result<(i64, String), String> {{
    tokio::try_join!(
        async {{ parse_metric(raw).await.map_err(|e| e.to_string()) }},
        check_tag(tag)
    )
}}
"""
        tests = f"""
use knurl_task::{fn};

#[tokio::test]
async fn test_{fn}() {{
    assert_eq!({fn}("{n1}", " {w0} ").await, Ok(({n1}, "{w0}".to_string())));
    assert!({fn}("nan", "{w0}").await.is_err());
    assert!({fn}("{n1}", "  ").await.is_err());
}}
"""
        code = "E0308"
    else:
        fn = f"{d.domain}_timeout_opt_{salt}"
        desc = f"Using ? on tokio::time::timeout Elapsed result inside Option-returning async fn in {d.domain}"
        broken = f"""
use tokio::time::{{sleep, timeout, Duration}};

/// Wait `work_ms` and return `Some(val)` if it completes within `limit_ms`, else `None`.
pub async fn {fn}(val: i64, work_ms: u64, limit_ms: u64) -> Option<i64> {{
    let work = async move {{
        sleep(Duration::from_millis(work_ms)).await;
        val
    }};
    let out = timeout(Duration::from_millis(limit_ms), work).await?;
    Some(out)
}}
"""
        ref = f"""
use tokio::time::{{sleep, timeout, Duration}};

/// Wait `work_ms` and return `Some(val)` if it completes within `limit_ms`, else `None`.
pub async fn {fn}(val: i64, work_ms: u64, limit_ms: u64) -> Option<i64> {{
    let work = async move {{
        sleep(Duration::from_millis(work_ms)).await;
        val
    }};
    timeout(Duration::from_millis(limit_ms), work).await.ok()
}}
"""
        tests = f"""
use knurl_task::{fn};

#[tokio::test]
async fn test_{fn}() {{
    assert_eq!({fn}({n0}, 1, 5).await, Some({n0}));
    assert_eq!({fn}({n0}, 5, 1).await, None);
}}
"""
        code = "E0277"
    return _make_task(
        task_id=f"p_tok_tmo_{d.domain}_v{sub}_s{salt}",
        category="tokio_async",
        error_code=code,
        description=desc,
        cargo_toml=TOKIO_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_tokio_semaphore_joinset_pinbox(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, _ = d.nums
    factor = salt + 2
    if sub == 0:
        fn = f"{d.domain}_bounded_workers_{salt}"
        desc = f"Semaphore::acquire() borrowed permit moved into tokio::spawn instead of acquire_owned in {d.domain}"
        broken = f"""
use std::sync::Arc;
use tokio::sync::Semaphore;

/// Multiply each value by {factor} with at most `max_conc` concurrent spawned tasks and return sorted results.
pub async fn {fn}(items: Vec<i64>, max_conc: usize) -> Vec<i64> {{
    let sem = Arc::new(Semaphore::new(max_conc.max(1)));
    let mut handles = Vec::new();
    for x in items {{
        let permit = sem.acquire().await.unwrap();
        handles.push(tokio::spawn(async move {{
            tokio::task::yield_now().await;
            drop(permit);
            x * {factor}
        }}));
    }}
    let mut out = Vec::new();
    for h in handles {{
        out.push(h.await.unwrap());
    }}
    out.sort();
    out
}}
"""
        ref = f"""
use std::sync::Arc;
use tokio::sync::Semaphore;

/// Multiply each value by {factor} with at most `max_conc` concurrent spawned tasks and return sorted results.
pub async fn {fn}(items: Vec<i64>, max_conc: usize) -> Vec<i64> {{
    let sem = Arc::new(Semaphore::new(max_conc.max(1)));
    let mut handles = Vec::new();
    for x in items {{
        let permit = Arc::clone(&sem).acquire_owned().await.unwrap();
        handles.push(tokio::spawn(async move {{
            tokio::task::yield_now().await;
            drop(permit);
            x * {factor}
        }}));
    }}
    let mut out = Vec::new();
    for h in handles {{
        out.push(h.await.unwrap());
    }}
    out.sort();
    out
}}
"""
        expected = sorted([n0 * factor, n1 * factor, n2 * factor])
        tests = f"""
use knurl_task::{fn};

#[tokio::test]
async fn test_{fn}() {{
    assert_eq!({fn}(vec![{n2}, {n0}, {n1}], 2).await, vec!{expected});
}}
"""
        code = "E0597"
    elif sub == 1:
        fn = f"{d.domain}_joinset_parse_{salt}"
        desc = f"JoinSet::join_next nested Result<Result<T, String>, JoinError> not mapped/flattened in {d.domain}"
        broken = f"""
use tokio::task::JoinSet;

/// Parse all strings concurrently in a `JoinSet` and return the sorted parsed values.
pub async fn {fn}(inputs: Vec<String>) -> Result<Vec<i64>, String> {{
    let mut set = JoinSet::new();
    for raw in inputs {{
        set.spawn(async move {{
            tokio::task::yield_now().await;
            raw.trim().parse::<i64>().map_err(|e| e.to_string())
        }});
    }}
    let mut out = Vec::new();
    while let Some(res) = set.join_next().await {{
        out.push(res?);
    }}
    out.sort();
    Ok(out)
}}
"""
        ref = f"""
use tokio::task::JoinSet;

/// Parse all strings concurrently in a `JoinSet` and return the sorted parsed values.
pub async fn {fn}(inputs: Vec<String>) -> Result<Vec<i64>, String> {{
    let mut set = JoinSet::new();
    for raw in inputs {{
        set.spawn(async move {{
            tokio::task::yield_now().await;
            raw.trim().parse::<i64>().map_err(|e| e.to_string())
        }});
    }}
    let mut out = Vec::new();
    while let Some(res) = set.join_next().await {{
        let val = res.map_err(|e| e.to_string())??;
        out.push(val);
    }}
    out.sort();
    Ok(out)
}}
"""
        expected = sorted([n0, n1, n2])
        tests = f"""
use knurl_task::{fn};

#[tokio::test]
async fn test_{fn}() {{
    let res = {fn}(vec!["{n2}".into(), " {n0} ".into(), "{n1}".into()]).await;
    assert_eq!(res, Ok(vec!{expected}));
    assert!({fn}(vec!["{n0}".into(), "bad".into()]).await.is_err());
}}
"""
        code = "E0277"
    else:
        ty = f"{d.entity}BoxFut{salt}"
        mk = f"{d.domain}_make_job_{salt}"
        fn = f"{d.domain}_run_job_{salt}"
        desc = f"Box<dyn Future + Send> awaited without Pin wrapper in {d.domain}"
        broken = f"""
use std::future::Future;

/// Heap-allocated future returned by {d.domain} task factories.
pub type {ty}<T> = Box<dyn Future<Output = T> + Send>;

/// Construct an async {d.domain} job computing `val * {factor}`.
pub fn {mk}(val: i64) -> {ty}<i64> {{
    Box::new(async move {{
        tokio::task::yield_now().await;
        val * {factor}
    }})
}}

/// Execute the boxed job and return its result.
pub async fn {fn}(val: i64) -> i64 {{
    {mk}(val).await
}}
"""
        ref = f"""
use std::future::Future;
use std::pin::Pin;

/// Heap-allocated pinned future returned by {d.domain} task factories.
pub type {ty}<T> = Pin<Box<dyn Future<Output = T> + Send>>;

/// Construct an async {d.domain} job computing `val * {factor}`.
pub fn {mk}(val: i64) -> {ty}<i64> {{
    Box::pin(async move {{
        tokio::task::yield_now().await;
        val * {factor}
    }})
}}

/// Execute the pinned boxed job and return its result.
pub async fn {fn}(val: i64) -> i64 {{
    {mk}(val).await
}}
"""
        tests = f"""
use knurl_task::{fn};

#[tokio::test]
async fn test_{fn}() {{
    assert_eq!({fn}({n1}).await, {n1 * factor});
}}
"""
        code = "E0277"
    return _make_task(
        task_id=f"p_tok_sem_{d.domain}_v{sub}_s{salt}",
        category="tokio_async",
        error_code=code,
        description=desc,
        cargo_toml=TOKIO_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


# =============================================================================
# CATEGORY 6: serde_error_crates (6 families)
# =============================================================================


def fam_serde_deserialize_owned(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, _, _ = d.nums
    w0, w1, _, _ = d.words
    if sub == 0:
        fn = f"{d.domain}_decode_json_{salt}"
        desc = f"Generic JSON loader uses Deserialize<'de> on local trimmed String instead of DeserializeOwned in {d.domain}"
        broken = f"""
use serde::Deserialize;

/// Trim whitespace and deserialize a JSON string into any owned `{d.domain}` type `T`.
pub fn {fn}<'de, T: Deserialize<'de>>(raw: &str) -> Result<T, serde_json::Error> {{
    let cleaned = raw.trim().to_string();
    serde_json::from_str(&cleaned)
}}
"""
        ref = f"""
use serde::de::DeserializeOwned;

/// Trim whitespace and deserialize a JSON string into any owned `{d.domain}` type `T`.
pub fn {fn}<T: DeserializeOwned>(raw: &str) -> Result<T, serde_json::Error> {{
    let cleaned = raw.trim().to_string();
    serde_json::from_str(&cleaned)
}}
"""
        tests = f"""
use serde::Deserialize;
use knurl_task::{fn};

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Item {{
    name: String,
    val: u32,
}}

#[test]
fn test_{fn}() {{
    let parsed: Item = {fn}(r#"  {{"name":"{w0}","val":{n0}}}  "#).unwrap();
    assert_eq!(parsed, Item {{ name: "{w0}".into(), val: {n0} }});
}}
"""
        code = "E0597"
    elif sub == 1:
        st = f"{d.entity}Envelope{salt}"
        fn = f"{d.domain}_roundtrip_env_{salt}"
        desc = f"Generic JSON envelope roundtrip missing Serialize + DeserializeOwned bounds in {d.domain}"
        broken = f"""
use serde::{{Deserialize, Serialize}};

/// Versioned JSON envelope for {d.domain} payloads.
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct {st}<T> {{
    pub version: u32,
    pub payload: T,
}}

/// Serialize and deserialize a `{st}<T>` through JSON.
pub fn {fn}<T>(version: u32, payload: T) -> Result<{st}<T>, serde_json::Error> {{
    let env = {st} {{ version, payload }};
    let encoded = serde_json::to_string(&env)?;
    serde_json::from_str(&encoded)
}}
"""
        ref = f"""
use serde::de::DeserializeOwned;
use serde::{{Deserialize, Serialize}};

/// Versioned JSON envelope for {d.domain} payloads.
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct {st}<T> {{
    pub version: u32,
    pub payload: T,
}}

/// Serialize and deserialize a `{st}<T>` through JSON.
pub fn {fn}<T>(version: u32, payload: T) -> Result<{st}<T>, serde_json::Error>
where
    T: Serialize + DeserializeOwned,
{{
    let env = {st} {{ version, payload }};
    let encoded = serde_json::to_string(&env)?;
    serde_json::from_str(&encoded)
}}
"""
        tests = f"""
use knurl_task::{{{st}, {fn}}};

#[test]
fn test_{fn}() {{
    let out = {fn}(2, vec![{n0}, {n1}]).unwrap();
    assert_eq!(out, {st} {{ version: 2, payload: vec![{n0}, {n1}] }});
}}
"""
        code = "E0277"
    else:
        fn = f"{d.domain}_decode_ndjson_{salt}"
        desc = f"Generic NDJSON line decoder uses Deserialize<'de> on owned line Strings instead of DeserializeOwned in {d.domain}"
        broken = f"""
use serde::Deserialize;

/// Decode non-empty, non-comment (`#`) NDJSON lines into `Vec<T>`.
pub fn {fn}<'de, T: Deserialize<'de>>(blob: &str) -> Result<Vec<T>, serde_json::Error> {{
    let mut out = Vec::new();
    for line in blob.lines() {{
        let owned = line.trim().to_string();
        if owned.is_empty() || owned.starts_with('#') {{
            continue;
        }}
        out.push(serde_json::from_str(&owned)?);
    }}
    Ok(out)
}}
"""
        ref = f"""
use serde::de::DeserializeOwned;

/// Decode non-empty, non-comment (`#`) NDJSON lines into `Vec<T>`.
pub fn {fn}<T: DeserializeOwned>(blob: &str) -> Result<Vec<T>, serde_json::Error> {{
    let mut out = Vec::new();
    for line in blob.lines() {{
        let owned = line.trim().to_string();
        if owned.is_empty() || owned.starts_with('#') {{
            continue;
        }}
        out.push(serde_json::from_str(&owned)?);
    }}
    Ok(out)
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let raw = "# header\\n\\"{w0}\\"\\n\\"{w1}\\"\\n";
    let items: Vec<String> = {fn}(raw).unwrap();
    assert_eq!(items, vec!["{w0}".to_string(), "{w1}".to_string()]);
}}
"""
        code = "E0597"
    return _make_task(
        task_id=f"p_srd_own_{d.domain}_v{sub}_s{salt}",
        category="serde_error_crates",
        error_code=code,
        description=desc,
        cargo_toml=SERDE_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_serde_borrow_and_value(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, _, _, _ = d.nums
    w0, w1, _, _ = d.words
    if sub == 0:
        st = f"{d.entity}BorrowedPacket{salt}"
        fn = f"{d.domain}_parse_zero_copy_{salt}"
        desc = f"Zero-copy Deserialize struct {st} with Vec<&'a str> missing #[serde(borrow)]"
        broken = f"""
use serde::Deserialize;

/// Zero-copy deserialized {d.domain} packet borrowing tag slices directly from JSON input.
#[derive(Debug, PartialEq, Eq, Deserialize)]
pub struct {st}<'a> {{
    pub id: u32,
    pub tags: Vec<&'a str>,
}}

/// Parse a `{st}` borrowing directly from `raw`.
pub fn {fn}(raw: &str) -> Result<{st}<'_>, serde_json::Error> {{
    serde_json::from_str(raw)
}}
"""
        ref = f"""
use serde::Deserialize;

/// Zero-copy deserialized {d.domain} packet borrowing tag slices directly from JSON input.
#[derive(Debug, PartialEq, Eq, Deserialize)]
pub struct {st}<'a> {{
    pub id: u32,
    #[serde(borrow)]
    pub tags: Vec<&'a str>,
}}

/// Parse a `{st}` borrowing directly from `raw`.
pub fn {fn}(raw: &str) -> Result<{st}<'_>, serde_json::Error> {{
    serde_json::from_str(raw)
}}
"""
        tests = f"""
use knurl_task::{{{st}, {fn}}};

#[test]
fn test_{fn}() {{
    let raw = r#"{{"id":{n0},"tags":["{w0}","{w1}"]}}"#;
    let pkt = {fn}(raw).unwrap();
    assert_eq!(pkt, {st} {{ id: {n0}, tags: vec!["{w0}", "{w1}"] }});
}}
"""
        code = "lifetime_escape"
    elif sub == 1:
        fn = f"{d.domain}_extract_json_str_{salt}"
        desc = f"Returning &str borrowed from temporary serde_json::Value in {d.domain}"
        broken = f"""
use serde_json::Value;

/// Extract the string field `key` from a JSON object (returning empty string if absent/non-string).
pub fn {fn}(raw: &str, key: &str) -> Result<&str, serde_json::Error> {{
    let parsed: Value = serde_json::from_str(raw)?;
    Ok(parsed.get(key).and_then(Value::as_str).unwrap_or(""))
}}
"""
        ref = f"""
use serde_json::Value;

/// Extract the string field `key` from a JSON object (returning empty string if absent/non-string).
pub fn {fn}(raw: &str, key: &str) -> Result<String, serde_json::Error> {{
    let parsed: Value = serde_json::from_str(raw)?;
    Ok(parsed
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned())
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let raw = r#"{{"{d.field_a}":"{w0}"}}"#;
    assert_eq!({fn}(raw, "{d.field_a}").unwrap(), "{w0}");
    assert_eq!({fn}(raw, "other").unwrap(), "");
}}
"""
        code = "E0515"
    else:
        en = f"{d.entity}Mode{salt}"
        st = f"{d.entity}Spec{salt}"
        fn = f"{d.domain}_load_spec_{salt}"
        desc = f"#[serde(default)] on {en} field missing Default implementation in {st}"
        broken = f"""
use serde::Deserialize;

/// Operating mode for {d.domain}.
#[derive(Debug, PartialEq, Eq, Deserialize)]
pub enum {en} {{
    Strict,
    Relaxed,
}}

/// Configuration spec for {d.domain} with defaulted `mode`.
#[derive(Debug, PartialEq, Eq, Deserialize)]
pub struct {st} {{
    pub {d.field_a}: String,
    #[serde(default)]
    pub mode: {en},
}}

/// Deserialize a `{st}` from JSON, defaulting `mode` to `{en}::Strict` when omitted.
pub fn {fn}(raw: &str) -> Result<{st}, serde_json::Error> {{
    serde_json::from_str(raw)
}}
"""
        ref = f"""
use serde::Deserialize;

/// Operating mode for {d.domain}.
#[derive(Debug, Default, PartialEq, Eq, Deserialize)]
pub enum {en} {{
    #[default]
    Strict,
    Relaxed,
}}

/// Configuration spec for {d.domain} with defaulted `mode`.
#[derive(Debug, PartialEq, Eq, Deserialize)]
pub struct {st} {{
    pub {d.field_a}: String,
    #[serde(default)]
    pub mode: {en},
}}

/// Deserialize a `{st}` from JSON, defaulting `mode` to `{en}::Strict` when omitted.
pub fn {fn}(raw: &str) -> Result<{st}, serde_json::Error> {{
    serde_json::from_str(raw)
}}
"""
        tests = f"""
use knurl_task::{{{en}, {st}, {fn}}};

#[test]
fn test_{fn}() {{
    let raw = r#"{{"{d.field_a}":"{w0}"}}"#;
    assert_eq!({fn}(raw).unwrap(), {st} {{ {d.field_a}: "{w0}".into(), mode: {en}::Strict }});
}}
"""
        code = "E0277"
    return _make_task(
        task_id=f"p_srd_brw_{d.domain}_v{sub}_s{salt}",
        category="serde_error_crates",
        error_code=code,
        description=desc,
        cargo_toml=SERDE_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_crates_thiserror(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, _, _, _ = d.nums
    w0, _, _, _ = d.words
    if sub == 0:
        en = f"{d.entity}DecodeErr{salt}"
        fn = f"{d.domain}_parse_field_{salt}"
        sep = d.sep_char
        desc = f"thiserror::Error variant missing #[from] for ParseIntError conversion in {en}"
        broken = f"""
use thiserror::Error;

/// Error returned while decoding a {d.domain} field.
#[derive(Debug, Error)]
pub enum {en} {{
    #[error("missing separator in {{0}}")]
    MissingSep(String),
    #[error("invalid integer: {{0}}")]
    BadInt(std::num::ParseIntError),
}}

/// Parse `"key{sep}u64"` into `(key, value)`.
pub fn {fn}(raw: &str) -> Result<(String, u64), {en}> {{
    let (k, v) = raw
        .split_once('{sep}')
        .ok_or_else(|| {en}::MissingSep(raw.to_string()))?;
    let val: u64 = v.trim().parse()?;
    Ok((k.trim().to_string(), val))
}}
"""
        ref = f"""
use thiserror::Error;

/// Error returned while decoding a {d.domain} field.
#[derive(Debug, Error)]
pub enum {en} {{
    #[error("missing separator in {{0}}")]
    MissingSep(String),
    #[error("invalid integer: {{0}}")]
    BadInt(#[from] std::num::ParseIntError),
}}

/// Parse `"key{sep}u64"` into `(key, value)`.
pub fn {fn}(raw: &str) -> Result<(String, u64), {en}> {{
    let (k, v) = raw
        .split_once('{sep}')
        .ok_or_else(|| {en}::MissingSep(raw.to_string()))?;
    let val: u64 = v.trim().parse()?;
    Ok((k.trim().to_string(), val))
}}
"""
        tests = f"""
use knurl_task::{{{en}, {fn}}};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}("{w0}{sep}{n0}").unwrap(), ("{w0}".into(), {n0}));
    assert!(matches!({fn}("{w0}{sep}bad"), Err({en}::BadInt(_))));
    assert!(matches!({fn}("plain"), Err({en}::MissingSep(_))));
}}
"""
        code = "E0277"
    elif sub == 1:
        st = f"{d.entity}WrappedErr{salt}"
        fn = f"{d.domain}_describe_wrapped_{salt}"
        desc = f"Generic thiserror #[source] helper missing std::error::Error + 'static bound for {st}<E>"
        broken = f"""
use thiserror::Error;

/// Wraps a lower-level error with a {d.domain} operation name.
#[derive(Debug, Error)]
#[error("{d.domain} op '{{op}}' failed: {{source}}")]
pub struct {st}<E> {{
    pub op: String,
    #[source]
    pub source: E,
}}

/// Format `err` and report whether it exposes an underlying `std::error::Error::source`.
pub fn {fn}<E>(err: &{st}<E>) -> (String, bool) {{
    (err.to_string(), std::error::Error::source(err).is_some())
}}
"""
        ref = f"""
use thiserror::Error;

/// Wraps a lower-level error with a {d.domain} operation name.
#[derive(Debug, Error)]
#[error("{d.domain} op '{{op}}' failed: {{source}}")]
pub struct {st}<E> {{
    pub op: String,
    #[source]
    pub source: E,
}}

/// Format `err` and report whether it exposes an underlying `std::error::Error::source`.
pub fn {fn}<E>(err: &{st}<E>) -> (String, bool)
where
    E: std::error::Error + 'static,
{{
    (err.to_string(), std::error::Error::source(err).is_some())
}}
"""
        tests = f"""
use knurl_task::{{{st}, {fn}}};

#[test]
fn test_{st.lower()}() {{
    let inner = "bad".parse::<u32>().unwrap_err();
    let wrapped = {st} {{ op: "{w0}".into(), source: inner }};
    let (msg, has_src) = {fn}(&wrapped);
    assert!(has_src);
    assert!(msg.contains("{w0}"));
}}
"""
        code = "E0277"
    else:
        en = f"{d.entity}IoErr{salt}"
        fn = f"{d.domain}_check_payload_{salt}"
        desc = f"thiserror::Error missing #[from] on std::io::Error variant in {en}"
        broken = f"""
use std::io::{{self, ErrorKind}};
use thiserror::Error;

/// Validation error for {d.domain} byte payloads.
#[derive(Debug, Error)]
pub enum {en} {{
    #[error("payload too short: {{0}} bytes")]
    TooShort(usize),
    #[error("io failure: {{0}}")]
    Io(io::Error),
}}

fn read_header(bytes: &[u8]) -> io::Result<&str> {{
    std::str::from_utf8(bytes).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))
}}

/// Validate UTF-8 payload with at least `min_len` bytes and return its trimmed string.
pub fn {fn}(bytes: &[u8], min_len: usize) -> Result<String, {en}> {{
    if bytes.len() < min_len {{
        return Err({en}::TooShort(bytes.len()));
    }}
    let text = read_header(bytes)?;
    Ok(text.trim().to_string())
}}
"""
        ref = f"""
use std::io::{{self, ErrorKind}};
use thiserror::Error;

/// Validation error for {d.domain} byte payloads.
#[derive(Debug, Error)]
pub enum {en} {{
    #[error("payload too short: {{0}} bytes")]
    TooShort(usize),
    #[error("io failure: {{0}}")]
    Io(#[from] io::Error),
}}

fn read_header(bytes: &[u8]) -> io::Result<&str> {{
    std::str::from_utf8(bytes).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))
}}

/// Validate UTF-8 payload with at least `min_len` bytes and return its trimmed string.
pub fn {fn}(bytes: &[u8], min_len: usize) -> Result<String, {en}> {{
    if bytes.len() < min_len {{
        return Err({en}::TooShort(bytes.len()));
    }}
    let text = read_header(bytes)?;
    Ok(text.trim().to_string())
}}
"""
        tests = f"""
use knurl_task::{{{en}, {fn}}};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(b" {w0} ", 2).unwrap(), "{w0}");
    assert!(matches!({fn}(b"a", 3), Err({en}::TooShort(1))));
    assert!(matches!({fn}(&[0xff, 0xfe, 0xfd], 2), Err({en}::Io(_))));
}}
"""
        code = "E0277"
    return _make_task(
        task_id=f"p_err_this_{d.domain}_v{sub}_s{salt}",
        category="serde_error_crates",
        error_code=code,
        description=desc,
        cargo_toml=ERRORS_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_crates_anyhow(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, _, _ = d.nums
    w0, _, _, _ = d.words
    if sub == 0:
        fn = f"{d.domain}_parse_ctx_{salt}"
        desc = f"Calling .with_context on Result without importing anyhow::Context in {d.domain}"
        broken = f"""
use anyhow::Result;

/// Parse `{d.metric}` from `raw`, attaching `label` as error context on failure.
pub fn {fn}(label: &str, raw: &str) -> Result<u64> {{
    let parsed = raw
        .trim()
        .parse::<u64>()
        .with_context(|| format!("invalid {d.domain} value for {{label}}"))?;
    Ok(parsed)
}}
"""
        ref = f"""
use anyhow::{{Context, Result}};

/// Parse `{d.metric}` from `raw`, attaching `label` as error context on failure.
pub fn {fn}(label: &str, raw: &str) -> Result<u64> {{
    let parsed = raw
        .trim()
        .parse::<u64>()
        .with_context(|| format!("invalid {d.domain} value for {{label}}"))?;
    Ok(parsed)
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}("{w0}", " {n0} ").unwrap(), {n0});
    let err = {fn}("{w0}", "abc").unwrap_err();
    assert!(err.to_string().contains("{w0}"));
}}
"""
        code = "E0599"
    elif sub == 1:
        fn = f"{d.domain}_wrap_anyhow_{salt}"
        desc = f"Generic Result-to-anyhow wrapper missing Error + Send + Sync + 'static bounds in {d.domain}"
        broken = f"""
use anyhow::{{Context, Result}};

/// Convert any `Result<T, E>` into `anyhow::Result<T>` annotated with `stage`.
pub fn {fn}<T, E>(res: std::result::Result<T, E>, stage: &str) -> Result<T> {{
    res.with_context(|| format!("{d.domain} stage {{stage}} failed"))
}}
"""
        ref = f"""
use anyhow::{{Context, Result}};

/// Convert any `Result<T, E>` into `anyhow::Result<T>` annotated with `stage`.
pub fn {fn}<T, E>(res: std::result::Result<T, E>, stage: &str) -> Result<T>
where
    E: std::error::Error + Send + Sync + 'static,
{{
    res.with_context(|| format!("{d.domain} stage {{stage}} failed"))
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let ok: Result<u32, std::num::ParseIntError> = Ok({n1});
    assert_eq!({fn}(ok, "{w0}").unwrap(), {n1});
    let bad = "nan".parse::<u32>();
    assert!({fn}(bad, "{w0}").unwrap_err().to_string().contains("{w0}"));
}}
"""
        code = "E0277"
    else:
        st = f"{d.entity}LocalErr{salt}"
        fn = f"{d.domain}_check_non_empty_{salt}"
        desc = f"Custom error holding non-Send Rc<String> converted into anyhow::Error via ? in {st}"
        broken = f"""
use anyhow::Result;
use std::fmt;
use std::rc::Rc;

/// Custom error carrying a shared message for {d.domain}.
#[derive(Debug)]
pub struct {st} {{
    pub detail: Rc<String>,
}}

impl fmt::Display for {st} {{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {{
        f.write_str(&self.detail)
    }}
}}

impl std::error::Error for {st} {{}}

/// Validate `input` is non-empty and return its trimmed copy, or return an error.
pub fn {fn}(input: &str) -> Result<String> {{
    let trimmed = input.trim();
    if trimmed.is_empty() {{
        Err({st} {{
            detail: Rc::new("{d.domain} input is empty".to_string()),
        }})?;
    }}
    Ok(trimmed.to_string())
}}
"""
        ref = f"""
use anyhow::Result;
use std::fmt;
use std::sync::Arc;

/// Custom error carrying a shared message for {d.domain}.
#[derive(Debug)]
pub struct {st} {{
    pub detail: Arc<String>,
}}

impl fmt::Display for {st} {{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {{
        f.write_str(&self.detail)
    }}
}}

impl std::error::Error for {st} {{}}

/// Validate `input` is non-empty and return its trimmed copy, or return an error.
pub fn {fn}(input: &str) -> Result<String> {{
    let trimmed = input.trim();
    if trimmed.is_empty() {{
        Err({st} {{
            detail: Arc::new("{d.domain} input is empty".to_string()),
        }})?;
    }}
    Ok(trimmed.to_string())
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(" {w0} ").unwrap(), "{w0}");
    assert!({fn}("   ").is_err());
}}
"""
        code = "E0277"
    return _make_task(
        task_id=f"p_err_any_{d.domain}_v{sub}_s{salt}",
        category="serde_error_crates",
        error_code=code,
        description=desc,
        cargo_toml=ERRORS_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_crates_itertools_grouping(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, n3 = d.nums
    if sub == 0:
        fn = f"{d.domain}_chunk_totals_{salt}"
        desc = f"Iterating itertools::ChunkBy by value instead of by reference (&chunks) in {d.domain}"
        broken = f"""
use itertools::Itertools;

/// Sum consecutive {d.domain} `(group_id, {d.metric})` pairs sharing the same `group_id`.
pub fn {fn}(items: &[(u32, i64)]) -> Vec<(u32, i64)> {{
    let mut out = Vec::new();
    let chunks = items.iter().chunk_by(|(k, _)| *k);
    for (key, group) in chunks {{
        let sum: i64 = group.map(|(_, v)| *v).sum();
        out.push((key, sum));
    }}
    out
}}
"""
        ref = f"""
use itertools::Itertools;

/// Sum consecutive {d.domain} `(group_id, {d.metric})` pairs sharing the same `group_id`.
pub fn {fn}(items: &[(u32, i64)]) -> Vec<(u32, i64)> {{
    let mut out = Vec::new();
    let chunks = items.iter().chunk_by(|(k, _)| *k);
    for (key, group) in &chunks {{
        let sum: i64 = group.map(|(_, v)| *v).sum();
        out.push((key, sum));
    }}
    out
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let data = [(1, {n0}), (1, {n1}), (2, {n2}), (1, {n3})];
    assert_eq!({fn}(&data), vec![(1, {n0 + n1}), (2, {n2}), (1, {n3})]);
}}
"""
        code = "E0277"
    elif sub == 1:
        fn = f"{d.domain}_zip_sum_longest_{salt}"
        desc = f"Destructuring itertools::zip_longest EitherOrBoth item as tuple in {d.domain}"
        broken = f"""
use itertools::Itertools;

/// Element-wise sum of two unequal-length {d.domain} slices (missing elements treated as 0).
pub fn {fn}(left: &[i64], right: &[i64]) -> Vec<i64> {{
    left.iter()
        .zip_longest(right.iter())
        .map(|(a, b)| a + b)
        .collect()
}}
"""
        ref = f"""
use itertools::{{EitherOrBoth, Itertools}};

/// Element-wise sum of two unequal-length {d.domain} slices (missing elements treated as 0).
pub fn {fn}(left: &[i64], right: &[i64]) -> Vec<i64> {{
    left.iter()
        .zip_longest(right.iter())
        .map(|pair| match pair {{
            EitherOrBoth::Both(a, b) => a + b,
            EitherOrBoth::Left(a) => *a,
            EitherOrBoth::Right(b) => *b,
        }})
        .collect()
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(&[{n0}, {n1}, {n2}], &[{n3}]), vec![{n0 + n3}, {n1}, {n2}]);
}}
"""
        code = "E0308"
    else:
        fn = f"{d.domain}_coalesce_spans_{salt}"
        desc = f"itertools::coalesce closure returning Option instead of Result<T, (T, T)> in {d.domain}"
        broken = f"""
use itertools::Itertools;

/// Merge overlapping or touching sorted `(start, end)` {d.domain} intervals.
pub fn {fn}(spans: Vec<(i64, i64)>) -> Vec<(i64, i64)> {{
    spans
        .into_iter()
        .coalesce(|(s1, e1), (s2, e2)| {{
            if s2 <= e1 {{
                Some((s1, e1.max(e2)))
            }} else {{
                None
            }}
        }})
        .collect()
}}
"""
        ref = f"""
use itertools::Itertools;

/// Merge overlapping or touching sorted `(start, end)` {d.domain} intervals.
pub fn {fn}(spans: Vec<(i64, i64)>) -> Vec<(i64, i64)> {{
    spans
        .into_iter()
        .coalesce(|(s1, e1), (s2, e2)| {{
            if s2 <= e1 {{
                Ok((s1, e1.max(e2)))
            }} else {{
                Err(((s1, e1), (s2, e2)))
            }}
        }})
        .collect()
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let input = vec![(1, 5), (4, 8), (10, 12), (12, 15)];
    assert_eq!({fn}(input), vec![(1, 8), (10, 15)]);
}}
"""
        code = "E0308"
    return _make_task(
        task_id=f"p_it_grp_{d.domain}_v{sub}_s{salt}",
        category="serde_error_crates",
        error_code=code,
        description=desc,
        cargo_toml=ITERTOOLS_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_crates_itertools_bounds(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, _ = d.nums
    w0, w1, w2, _ = d.words
    if sub == 0:
        fn = f"{d.domain}_unique_by_key_{salt}"
        desc = f"Generic itertools::unique_by helper missing Eq + Hash bounds on key K in {d.domain}"
        broken = f"""
use itertools::Itertools;

/// Keep the first {d.domain} item for each distinct key produced by `key_fn`.
pub fn {fn}<T, K, F>(items: Vec<T>, key_fn: F) -> Vec<T>
where
    F: FnMut(&T) -> K,
{{
    items.into_iter().unique_by(key_fn).collect()
}}
"""
        ref = f"""
use itertools::Itertools;
use std::hash::Hash;

/// Keep the first {d.domain} item for each distinct key produced by `key_fn`.
pub fn {fn}<T, K, F>(items: Vec<T>, key_fn: F) -> Vec<T>
where
    K: Eq + Hash,
    F: FnMut(&T) -> K,
{{
    items.into_iter().unique_by(key_fn).collect()
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let res = {fn}(vec![("{w0}", {n0}), ("{w1}", {n1}), ("{w0}", {n2})], |x| x.0);
    assert_eq!(res, vec![("{w0}", {n0}), ("{w1}", {n1})]);
}}
"""
    elif sub == 1:
        fn = f"{d.domain}_window_pairs_{salt}"
        desc = f"Generic itertools::tuple_windows over owned Vec<T> missing T: Clone bound in {d.domain}"
        broken = f"""
use itertools::Itertools;

/// Return overlapping adjacent pairs `(a, b)` from `items`.
pub fn {fn}<T>(items: Vec<T>) -> Vec<(T, T)> {{
    items.into_iter().tuple_windows().collect()
}}
"""
        ref = f"""
use itertools::Itertools;

/// Return overlapping adjacent pairs `(a, b)` from `items`.
pub fn {fn}<T: Clone>(items: Vec<T>) -> Vec<(T, T)> {{
    items.into_iter().tuple_windows().collect()
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(vec!["{w0}", "{w1}", "{w2}"]), vec![("{w0}", "{w1}"), ("{w1}", "{w2}")]);
}}
"""
    else:
        fn = f"{d.domain}_sorted_by_proj_{salt}"
        desc = f"Generic itertools::sorted_by_key helper missing K: Ord bound in {d.domain}"
        broken = f"""
use itertools::Itertools;

/// Sort `items` by the projection key returned by `key_fn`.
pub fn {fn}<T, K, F>(items: Vec<T>, key_fn: F) -> Vec<T>
where
    F: FnMut(&T) -> K,
{{
    items.into_iter().sorted_by_key(key_fn).collect()
}}
"""
        ref = f"""
use itertools::Itertools;

/// Sort `items` by the projection key returned by `key_fn`.
pub fn {fn}<T, K, F>(items: Vec<T>, key_fn: F) -> Vec<T>
where
    K: Ord,
    F: FnMut(&T) -> K,
{{
    items.into_iter().sorted_by_key(key_fn).collect()
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let input = vec![("{w2}", {n2}), ("{w0}", {n0}), ("{w1}", {n1})];
    let sorted = {fn}(input, |x| x.1);
    assert_eq!(sorted, vec![("{w0}", {n0}), ("{w1}", {n1}), ("{w2}", {n2})]);
}}
"""
    return _make_task(
        task_id=f"p_it_bnd_{d.domain}_v{sub}_s{salt}",
        category="serde_error_crates",
        error_code="E0277",
        description=desc,
        cargo_toml=ITERTOOLS_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


# =============================================================================
# CATEGORY 7: hard_rust_patterns (5 families)
# =============================================================================


def fam_hard_split_borrow_struct(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, _ = d.nums
    w0, w1, _, _ = d.words
    if sub == 0:
        st = f"{d.entity}Processor{salt}"
        desc = f"Iterating &self.inputs while calling &mut self helper method in {st}"
        broken = f"""
/// Stateful {d.domain} processor scaling queued inputs into `outputs`.
pub struct {st} {{
    inputs: Vec<i64>,
    outputs: Vec<i64>,
    scale: i64,
}}

impl {st} {{
    /// Create a processor with `inputs` and multiplier `scale`.
    pub fn new(inputs: Vec<i64>, scale: i64) -> Self {{
        Self {{
            inputs,
            outputs: Vec::new(),
            scale,
        }}
    }}

    fn record_scaled(&mut self, v: i64) {{
        self.outputs.push(v * self.scale);
    }}

    /// Process all queued inputs into `outputs`.
    pub fn run_all(&mut self) {{
        for &v in &self.inputs {{
            self.record_scaled(v);
        }}
    }}

    /// Inspect computed outputs.
    pub fn outputs(&self) -> &[i64] {{
        &self.outputs
    }}
}}
"""
        ref = f"""
/// Stateful {d.domain} processor scaling queued inputs into `outputs`.
pub struct {st} {{
    inputs: Vec<i64>,
    outputs: Vec<i64>,
    scale: i64,
}}

impl {st} {{
    /// Create a processor with `inputs` and multiplier `scale`.
    pub fn new(inputs: Vec<i64>, scale: i64) -> Self {{
        Self {{
            inputs,
            outputs: Vec::new(),
            scale,
        }}
    }}

    /// Process all queued inputs into `outputs`.
    pub fn run_all(&mut self) {{
        for &v in &self.inputs {{
            self.outputs.push(v * self.scale);
        }}
    }}

    /// Inspect computed outputs.
    pub fn outputs(&self) -> &[i64] {{
        &self.outputs
    }}
}}
"""
        tests = f"""
use knurl_task::{st};

#[test]
fn test_{st.lower()}() {{
    let mut p = {st}::new(vec![{n0}, {n1}, {n2}], 3);
    p.run_all();
    assert_eq!(p.outputs(), &[{n0 * 3}, {n1 * 3}, {n2 * 3}]);
}}
"""
    elif sub == 1:
        st = f"{d.entity}RuleCache{salt}"
        desc = f"Holding &self borrow from lookup method while calling &mut self store method in {st}"
        broken = f"""
use std::collections::HashMap;

/// Caches formatted rule expansions for {d.domain}.
pub struct {st} {{
    tag: String,
    rules: HashMap<String, String>,
    cache: HashMap<String, String>,
}}

impl {st} {{
    /// Create a `{st}` with a tag and rule table.
    pub fn new(tag: &str, rules: HashMap<String, String>) -> Self {{
        Self {{
            tag: tag.to_string(),
            rules,
            cache: HashMap::new(),
        }}
    }}

    fn find_rule(&self, key: &str) -> Option<&str> {{
        self.rules.get(key).map(String::as_str)
    }}

    fn store_cached(&mut self, key: &str, rule: &str) {{
        self.cache
            .insert(key.to_string(), format!("{{}}:{{rule}}", self.tag));
    }}

    /// Materialize the rule for `key` into the cache if it exists, returning `true` when cached.
    pub fn materialize(&mut self, key: &str) -> bool {{
        if let Some(rule) = self.find_rule(key) {{
            self.store_cached(key, rule);
            true
        }} else {{
            false
        }}
    }}

    /// Retrieve a cached expansion.
    pub fn cached(&self, key: &str) -> Option<&str> {{
        self.cache.get(key).map(String::as_str)
    }}
}}
"""
        ref = f"""
use std::collections::HashMap;

/// Caches formatted rule expansions for {d.domain}.
pub struct {st} {{
    tag: String,
    rules: HashMap<String, String>,
    cache: HashMap<String, String>,
}}

impl {st} {{
    /// Create a `{st}` with a tag and rule table.
    pub fn new(tag: &str, rules: HashMap<String, String>) -> Self {{
        Self {{
            tag: tag.to_string(),
            rules,
            cache: HashMap::new(),
        }}
    }}

    /// Materialize the rule for `key` into the cache if it exists, returning `true` when cached.
    pub fn materialize(&mut self, key: &str) -> bool {{
        if let Some(rule) = self.rules.get(key) {{
            self.cache
                .insert(key.to_string(), format!("{{}}:{{rule}}", self.tag));
            true
        }} else {{
            false
        }}
    }}

    /// Retrieve a cached expansion.
    pub fn cached(&self, key: &str) -> Option<&str> {{
        self.cache.get(key).map(String::as_str)
    }}
}}
"""
        tests = f"""
use std::collections::HashMap;
use knurl_task::{st};

#[test]
fn test_{st.lower()}() {{
    let mut c = {st}::new("{d.prefix}", HashMap::from([("{w0}".into(), "{w1}".into())]));
    assert!(c.materialize("{w0}"));
    assert!(!c.materialize("missing"));
    assert_eq!(c.cached("{w0}"), Some("{d.prefix}:{w1}"));
}}
"""
    else:
        st = f"{d.entity}Formatter{salt}"
        desc = f"Holding &mut self.rendered while calling &self formatting method in {st}"
        broken = f"""
/// Renders {d.domain} numeric values into prefixed lines.
pub struct {st} {{
    prefix: String,
    values: Vec<i64>,
    rendered: Vec<String>,
}}

impl {st} {{
    /// Create a `{st}` with `prefix` and `values`.
    pub fn new(prefix: &str, values: Vec<i64>) -> Self {{
        Self {{
            prefix: prefix.to_string(),
            values,
            rendered: Vec::new(),
        }}
    }}

    fn format_one(&self, v: i64) -> String {{
        format!("{{}}-{{v}}", self.prefix)
    }}

    /// Render all values into `rendered`.
    pub fn render_all(&mut self) {{
        let out = &mut self.rendered;
        for &v in &self.values {{
            out.push(self.format_one(v));
        }}
    }}

    /// Borrow rendered lines.
    pub fn lines(&self) -> &[String] {{
        &self.rendered
    }}
}}
"""
        ref = f"""
/// Renders {d.domain} numeric values into prefixed lines.
pub struct {st} {{
    prefix: String,
    values: Vec<i64>,
    rendered: Vec<String>,
}}

impl {st} {{
    /// Create a `{st}` with `prefix` and `values`.
    pub fn new(prefix: &str, values: Vec<i64>) -> Self {{
        Self {{
            prefix: prefix.to_string(),
            values,
            rendered: Vec::new(),
        }}
    }}

    /// Render all values into `rendered`.
    pub fn render_all(&mut self) {{
        let prefix = &self.prefix;
        for &v in &self.values {{
            self.rendered.push(format!("{{prefix}}-{{v}}"));
        }}
    }}

    /// Borrow rendered lines.
    pub fn lines(&self) -> &[String] {{
        &self.rendered
    }}
}}
"""
        tests = f"""
use knurl_task::{st};

#[test]
fn test_{st.lower()}() {{
    let mut f = {st}::new("{w0}", vec![{n0}, {n1}]);
    f.render_all();
    assert_eq!(f.lines(), &["{w0}-{n0}".to_string(), "{w0}-{n1}".to_string()]);
}}
"""
    return _make_task(
        task_id=f"p_hrd_splt_{d.domain}_v{sub}_s{salt}",
        category="hard_rust_patterns",
        error_code="E0502",
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_hard_refcell_guard_and_rwlock(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, n3 = d.nums
    w0, w1, _, _ = d.words
    if sub == 0:
        st = f"{d.entity}CellStore{salt}"
        desc = f"RefCell::borrow() guard escaping method returning Option<&str> in {st}"
        broken = f"""
use std::cell::RefCell;
use std::collections::HashMap;

/// Interior-mutable {d.domain} map backed by `RefCell`.
#[derive(Default)]
pub struct {st} {{
    entries: RefCell<HashMap<String, String>>,
}}

impl {st} {{
    /// Create an empty `{st}`.
    pub fn new() -> Self {{
        Self::default()
    }}

    /// Insert a key-value entry.
    pub fn insert(&self, key: String, val: String) {{
        self.entries.borrow_mut().insert(key, val);
    }}

    /// Fetch the stored value for `key`.
    pub fn get_entry(&self, key: &str) -> Option<&str> {{
        let map = self.entries.borrow();
        map.get(key).map(String::as_str)
    }}
}}
"""
        ref = f"""
use std::cell::RefCell;
use std::collections::HashMap;

/// Interior-mutable {d.domain} map backed by `RefCell`.
#[derive(Default)]
pub struct {st} {{
    entries: RefCell<HashMap<String, String>>,
}}

impl {st} {{
    /// Create an empty `{st}`.
    pub fn new() -> Self {{
        Self::default()
    }}

    /// Insert a key-value entry.
    pub fn insert(&self, key: String, val: String) {{
        self.entries.borrow_mut().insert(key, val);
    }}

    /// Fetch the stored value for `key`.
    pub fn get_entry(&self, key: &str) -> Option<String> {{
        self.entries.borrow().get(key).cloned()
    }}
}}
"""
        tests = f"""
use knurl_task::{st};

#[test]
fn test_{st.lower()}() {{
    let s = {st}::new();
    s.insert("{w0}".into(), "{w1}".into());
    assert_eq!(s.get_entry("{w0}"), Some("{w1}".to_string()));
    assert_eq!(s.get_entry("none"), None);
}}
"""
        code = "E0515"
    elif sub == 1:
        st = f"{d.entity}SharedIndex{salt}"
        desc = f"Arc<RwLock<HashMap<...>>> read guard escaping method returning Option<&i64> in {st}"
        broken = f"""
use std::collections::HashMap;
use std::sync::{{Arc, RwLock}};

/// Thread-safe {d.domain} counter index backed by `Arc<RwLock<HashMap<String, i64>>>`.
#[derive(Clone, Default)]
pub struct {st} {{
    table: Arc<RwLock<HashMap<String, i64>>>,
}}

impl {st} {{
    /// Create an empty `{st}`.
    pub fn new() -> Self {{
        Self::default()
    }}

    /// Add `delta` to `key`.
    pub fn add(&self, key: &str, delta: i64) {{
        let mut guard = self.table.write().unwrap();
        *guard.entry(key.to_string()).or_insert(0) += delta;
    }}

    /// Read the current counter value for `key`.
    pub fn lookup(&self, key: &str) -> Option<&i64> {{
        let guard = self.table.read().unwrap();
        guard.get(key)
    }}
}}
"""
        ref = f"""
use std::collections::HashMap;
use std::sync::{{Arc, RwLock}};

/// Thread-safe {d.domain} counter index backed by `Arc<RwLock<HashMap<String, i64>>>`.
#[derive(Clone, Default)]
pub struct {st} {{
    table: Arc<RwLock<HashMap<String, i64>>>,
}}

impl {st} {{
    /// Create an empty `{st}`.
    pub fn new() -> Self {{
        Self::default()
    }}

    /// Add `delta` to `key`.
    pub fn add(&self, key: &str, delta: i64) {{
        let mut guard = self.table.write().unwrap();
        *guard.entry(key.to_string()).or_insert(0) += delta;
    }}

    /// Read the current counter value for `key`.
    pub fn lookup(&self, key: &str) -> Option<i64> {{
        self.table.read().unwrap().get(key).copied()
    }}
}}
"""
        tests = f"""
use knurl_task::{st};

#[test]
fn test_{st.lower()}() {{
    let idx = {st}::new();
    idx.add("{w0}", {n0});
    idx.add("{w0}", {n1});
    assert_eq!(idx.lookup("{w0}"), Some({n0 + n1}));
    assert_eq!(idx.lookup("absent"), None);
}}
"""
        code = "E0515"
    else:
        fn = f"{d.domain}_scoped_chunk_sums_{salt}"
        desc = f"Borrowing slice chunks into std::thread::spawn instead of std::thread::scope in {d.domain}"
        broken = f"""
/// Compute the sum of each `chunk_size` slice chunk in parallel using OS threads.
pub fn {fn}(data: &[i64], chunk_size: usize) -> Vec<i64> {{
    let step = chunk_size.max(1);
    let mut handles = Vec::new();
    for chunk in data.chunks(step) {{
        handles.push(std::thread::spawn(move || chunk.iter().sum::<i64>()));
    }}
    handles.into_iter().map(|h| h.join().unwrap()).collect()
}}
"""
        ref = f"""
/// Compute the sum of each `chunk_size` slice chunk in parallel using OS threads.
pub fn {fn}(data: &[i64], chunk_size: usize) -> Vec<i64> {{
    let step = chunk_size.max(1);
    std::thread::scope(|s| {{
        let handles: Vec<_> = data
            .chunks(step)
            .map(|chunk| s.spawn(move || chunk.iter().sum::<i64>()))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    }})
}}
"""
        tests = f"""
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    assert_eq!({fn}(&[{n0}, {n1}, {n2}, {n3}], 2), vec![{n0 + n1}, {n2 + n3}]);
}}
"""
        code = "E0521"
    return _make_task(
        task_id=f"p_hrd_grd_{d.domain}_v{sub}_s{salt}",
        category="hard_rust_patterns",
        error_code=code,
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_hard_state_machine_replace(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, _ = d.nums
    w0, w1, _, _ = d.words
    if sub == 0:
        en = f"{d.entity}Phase{salt}"
        st = f"{d.entity}Machine{salt}"
        desc = f"State machine enum transition moving Vec out of &mut self without std::mem::replace in {st}"
        broken = f"""
/// Lifecycle phase for a {d.domain} batch.
#[derive(Debug, PartialEq, Eq)]
pub enum {en} {{
    Pending(Vec<i64>),
    Active {{ items: Vec<i64>, sum: i64 }},
    Closed(i64),
}}

/// State machine advancing a {d.domain} batch through Pending -> Active -> Closed.
pub struct {st} {{
    state: {en},
}}

impl {st} {{
    /// Start in `Pending` with `items`.
    pub fn new(items: Vec<i64>) -> Self {{
        Self {{ state: {en}::Pending(items) }}
    }}

    /// Move from `Pending` to `Active`, computing the sum without cloning `items`.
    pub fn activate(&mut self) -> bool {{
        match self.state {{
            {en}::Pending(items) => {{
                let sum = items.iter().sum();
                self.state = {en}::Active {{ items, sum }};
                true
            }}
            _ => false,
        }}
    }}

    /// Inspect the current phase.
    pub fn phase(&self) -> &{en} {{
        &self.state
    }}
}}
"""
        ref = f"""
/// Lifecycle phase for a {d.domain} batch.
#[derive(Debug, PartialEq, Eq)]
pub enum {en} {{
    Pending(Vec<i64>),
    Active {{ items: Vec<i64>, sum: i64 }},
    Closed(i64),
}}

/// State machine advancing a {d.domain} batch through Pending -> Active -> Closed.
pub struct {st} {{
    state: {en},
}}

impl {st} {{
    /// Start in `Pending` with `items`.
    pub fn new(items: Vec<i64>) -> Self {{
        Self {{ state: {en}::Pending(items) }}
    }}

    /// Move from `Pending` to `Active`, computing the sum without cloning `items`.
    pub fn activate(&mut self) -> bool {{
        let prev = std::mem::replace(&mut self.state, {en}::Closed(0));
        match prev {{
            {en}::Pending(items) => {{
                let sum = items.iter().sum();
                self.state = {en}::Active {{ items, sum }};
                true
            }}
            other => {{
                self.state = other;
                false
            }}
        }}
    }}

    /// Inspect the current phase.
    pub fn phase(&self) -> &{en} {{
        &self.state
    }}
}}
"""
        tests = f"""
use knurl_task::{{{en}, {st}}};

#[test]
fn test_{st.lower()}() {{
    let mut m = {st}::new(vec![{n0}, {n1}, {n2}]);
    assert!(m.activate());
    assert!(!m.activate());
    assert_eq!(m.phase(), &{en}::Active {{ items: vec![{n0}, {n1}, {n2}], sum: {n0 + n1 + n2} }});
}}
"""
    elif sub == 1:
        en = f"{d.entity}DraftState{salt}"
        st = f"{d.entity}Publisher{salt}"
        desc = f"Moving String payload out of &mut self enum variant without std::mem::replace in {st}"
        broken = f"""
/// Publication state for a {d.domain} document.
#[derive(Debug, PartialEq, Eq)]
pub enum {en} {{
    Empty,
    Staged(String),
    Published {{ bytes: usize, body: String }},
}}

/// Manages publication transitions for a {d.domain} payload.
pub struct {st} {{
    state: {en},
}}

impl {st} {{
    /// Create a staged publisher.
    pub fn staged(body: String) -> Self {{
        Self {{ state: {en}::Staged(body) }}
    }}

    /// Transition from `Staged` to `Published` without cloning the body.
    pub fn publish(&mut self) -> bool {{
        if let {en}::Staged(body) = self.state {{
            let bytes = body.len();
            self.state = {en}::Published {{ bytes, body }};
            true
        }} else {{
            false
        }}
    }}

    /// Inspect the current state.
    pub fn state(&self) -> &{en} {{
        &self.state
    }}
}}
"""
        ref = f"""
/// Publication state for a {d.domain} document.
#[derive(Debug, PartialEq, Eq)]
pub enum {en} {{
    Empty,
    Staged(String),
    Published {{ bytes: usize, body: String }},
}}

/// Manages publication transitions for a {d.domain} payload.
pub struct {st} {{
    state: {en},
}}

impl {st} {{
    /// Create a staged publisher.
    pub fn staged(body: String) -> Self {{
        Self {{ state: {en}::Staged(body) }}
    }}

    /// Transition from `Staged` to `Published` without cloning the body.
    pub fn publish(&mut self) -> bool {{
        let prev = std::mem::replace(&mut self.state, {en}::Empty);
        if let {en}::Staged(body) = prev {{
            let bytes = body.len();
            self.state = {en}::Published {{ bytes, body }};
            true
        }} else {{
            self.state = prev;
            false
        }}
    }}

    /// Inspect the current state.
    pub fn state(&self) -> &{en} {{
        &self.state
    }}
}}
"""
        tests = f"""
use knurl_task::{{{en}, {st}}};

#[test]
fn test_{st.lower()}() {{
    let mut p = {st}::staged("{w0}".into());
    assert!(p.publish());
    assert!(!p.publish());
    assert_eq!(p.state(), &{en}::Published {{ bytes: {len(w0)}, body: "{w0}".into() }});
}}
"""
    else:
        en = f"{d.entity}BatchStage{salt}"
        st = f"{d.entity}Pipeline{salt}"
        desc = f"Moving Vec<String> out of &mut self enum variant without std::mem::replace in {st}"
        broken = f"""
/// Stage of a {d.domain} string batch.
#[derive(Debug, PartialEq, Eq)]
pub enum {en} {{
    Idle,
    Raw(Vec<String>),
    Sorted(Vec<String>),
}}

/// Pipeline sorting a staged `Vec<String>` in place on commit.
pub struct {st} {{
    stage: {en},
}}

impl {st} {{
    /// Initialize with raw strings.
    pub fn new(items: Vec<String>) -> Self {{
        Self {{ stage: {en}::Raw(items) }}
    }}

    /// Move from `Raw` to `Sorted` by sorting the owned vector without cloning.
    pub fn finalize(&mut self) -> bool {{
        match self.stage {{
            {en}::Raw(mut items) => {{
                items.sort();
                self.stage = {en}::Sorted(items);
                true
            }}
            _ => false,
        }}
    }}

    /// View current stage.
    pub fn stage(&self) -> &{en} {{
        &self.stage
    }}
}}
"""
        ref = f"""
/// Stage of a {d.domain} string batch.
#[derive(Debug, PartialEq, Eq)]
pub enum {en} {{
    Idle,
    Raw(Vec<String>),
    Sorted(Vec<String>),
}}

/// Pipeline sorting a staged `Vec<String>` in place on commit.
pub struct {st} {{
    stage: {en},
}}

impl {st} {{
    /// Initialize with raw strings.
    pub fn new(items: Vec<String>) -> Self {{
        Self {{ stage: {en}::Raw(items) }}
    }}

    /// Move from `Raw` to `Sorted` by sorting the owned vector without cloning.
    pub fn finalize(&mut self) -> bool {{
        let prev = std::mem::replace(&mut self.stage, {en}::Idle);
        match prev {{
            {en}::Raw(mut items) => {{
                items.sort();
                self.stage = {en}::Sorted(items);
                true
            }}
            other => {{
                self.stage = other;
                false
            }}
        }}
    }}

    /// View current stage.
    pub fn stage(&self) -> &{en} {{
        &self.stage
    }}
}}
"""
        expected = sorted([w1, w0])
        tests = f"""
use knurl_task::{{{en}, {st}}};

#[test]
fn test_{st.lower()}() {{
    let mut p = {st}::new(vec!["{w1}".into(), "{w0}".into()]);
    assert!(p.finalize());
    assert!(!p.finalize());
    assert_eq!(
        p.stage(),
        &{en}::Sorted(vec!["{expected[0]}".to_string(), "{expected[1]}".to_string()])
    );
}}
"""
    return _make_task(
        task_id=f"p_hrd_fsm_{d.domain}_v{sub}_s{salt}",
        category="hard_rust_patterns",
        error_code="E0507",
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_hard_index_no_self_ref(d: DomainTheme, sub: int, salt: int) -> RustTask:
    w0, w1, w2, _ = d.words
    if sub == 0:
        st = f"{d.entity}IndexedDoc{salt}"
        sep = d.sep_char
        desc = f"Self-referential struct {st} borrowing its own String refactored to byte-offset ranges"
        broken = f"""
/// Owns a raw {d.domain} string alongside indexed slices of its '{sep}'-separated parts.
pub struct {st}<'a> {{
    raw: String,
    spans: Vec<&'a str>,
}}

impl<'a> {st}<'a> {{
    /// Build an indexed document by splitting `raw` on `delim`.
    pub fn build(raw: String, delim: char) -> Self {{
        let spans: Vec<&str> = raw.split(delim).collect();
        Self {{ raw, spans }}
    }}

    /// Return the `idx`-th part, if present.
    pub fn part(&self, idx: usize) -> Option<&str> {{
        self.spans.get(idx).copied()
    }}

    /// Return the full underlying string.
    pub fn full(&self) -> &str {{
        &self.raw
    }}
}}
"""
        ref = f"""
/// Owns a raw {d.domain} string alongside indexed byte-offset ranges of its parts.
pub struct {st} {{
    raw: String,
    spans: Vec<(usize, usize)>,
}}

impl {st} {{
    /// Build an indexed document by splitting `raw` on `delim`.
    pub fn build(raw: String, delim: char) -> Self {{
        let mut spans = Vec::new();
        let mut start = 0;
        for (idx, ch) in raw.char_indices() {{
            if ch == delim {{
                spans.push((start, idx));
                start = idx + ch.len_utf8();
            }}
        }}
        spans.push((start, raw.len()));
        Self {{ raw, spans }}
    }}

    /// Return the `idx`-th part, if present.
    pub fn part(&self, idx: usize) -> Option<&str> {{
        let &(start, end) = self.spans.get(idx)?;
        Some(&self.raw[start..end])
    }}

    /// Return the full underlying string.
    pub fn full(&self) -> &str {{
        &self.raw
    }}
}}
"""
        tests = f"""
use knurl_task::{st};

#[test]
fn test_{st.lower()}() {{
    let doc = {st}::build("{w0}{sep}{w1}{sep}{w2}".to_string(), '{sep}');
    assert_eq!(doc.part(0), Some("{w0}"));
    assert_eq!(doc.part(1), Some("{w1}"));
    assert_eq!(doc.part(2), Some("{w2}"));
    assert_eq!(doc.part(3), None);
    assert_eq!(doc.full(), "{w0}{sep}{w1}{sep}{w2}");
}}
"""
        code = "E0515"
    elif sub == 1:
        st = f"{d.entity}LazyTag{salt}"
        desc = f"OnceLock cache moving String into set() then returning dangling &str instead of get_or_init in {st}"
        broken = f"""
use std::sync::OnceLock;

/// Lazily computes and caches an uppercased {d.domain} tag via `OnceLock`.
pub struct {st} {{
    seed: String,
    cached: OnceLock<String>,
}}

impl {st} {{
    /// Create a `{st}` with raw `seed`.
    pub fn new(seed: String) -> Self {{
        Self {{
            seed,
            cached: OnceLock::new(),
        }}
    }}

    /// Compute `"{{PREFIX}}:{{SEED_UPPER}}"` once and return a borrowed `&str`.
    pub fn tag(&self) -> &str {{
        if let Some(v) = self.cached.get() {{
            v
        }} else {{
            let built = format!("{d.prefix.upper()}:{{}}", self.seed.to_uppercase());
            let _ = self.cached.set(built);
            &built
        }}
    }}
}}
"""
        ref = f"""
use std::sync::OnceLock;

/// Lazily computes and caches an uppercased {d.domain} tag via `OnceLock`.
pub struct {st} {{
    seed: String,
    cached: OnceLock<String>,
}}

impl {st} {{
    /// Create a `{st}` with raw `seed`.
    pub fn new(seed: String) -> Self {{
        Self {{
            seed,
            cached: OnceLock::new(),
        }}
    }}

    /// Compute `"{{PREFIX}}:{{SEED_UPPER}}"` once and return a borrowed `&str`.
    pub fn tag(&self) -> &str {{
        self.cached
            .get_or_init(|| format!("{d.prefix.upper()}:{{}}", self.seed.to_uppercase()))
            .as_str()
    }}
}}
"""
        tests = f"""
use knurl_task::{st};

#[test]
fn test_{st.lower()}() {{
    let lazy = {st}::new("{w0}".into());
    assert_eq!(lazy.tag(), "{d.prefix.upper()}:{w0.upper()}");
    assert_eq!(lazy.tag(), "{d.prefix.upper()}:{w0.upper()}");
}}
"""
        code = "E0382"
    else:
        st = f"{d.entity}LongestCatalog{salt}"
        desc = f"Self-referential struct {st} holding Option<&'a str> into its own Vec<String> refactored to Option<usize>"
        broken = f"""
/// Owns a list of {d.domain} names and tracks the longest entry.
pub struct {st}<'a> {{
    items: Vec<String>,
    longest: Option<&'a str>,
}}

impl<'a> {st}<'a> {{
    /// Construct a catalog and cache a handle to the longest string.
    pub fn from_items(items: Vec<String>) -> Self {{
        let longest = items.iter().max_by_key(|s| s.len()).map(String::as_str);
        Self {{ items, longest }}
    }}

    /// Return the longest item, if any.
    pub fn longest(&self) -> Option<&str> {{
        self.longest
    }}

    /// Return the total number of stored items.
    pub fn count(&self) -> usize {{
        self.items.len()
    }}
}}
"""
        ref = f"""
/// Owns a list of {d.domain} names and tracks the longest entry by index.
pub struct {st} {{
    items: Vec<String>,
    longest_idx: Option<usize>,
}}

impl {st} {{
    /// Construct a catalog and cache the index of the longest string.
    pub fn from_items(items: Vec<String>) -> Self {{
        let longest_idx = items
            .iter()
            .enumerate()
            .max_by_key(|(_, s)| s.len())
            .map(|(i, _)| i);
        Self {{ items, longest_idx }}
    }}

    /// Return the longest item, if any.
    pub fn longest(&self) -> Option<&str> {{
        self.longest_idx.map(|i| self.items[i].as_str())
    }}

    /// Return the total number of stored items.
    pub fn count(&self) -> usize {{
        self.items.len()
    }}
}}
"""
        tests = f"""
use knurl_task::{st};

#[test]
fn test_{st.lower()}() {{
    let cat = {st}::from_items(vec!["a".into(), "{w0}{w1}".into(), "bb".into()]);
    assert_eq!(cat.longest(), Some("{w0}{w1}"));
    assert_eq!(cat.count(), 3);
    assert_eq!({st}::from_items(vec![]).longest(), None);
}}
"""
        code = "E0505"
    return _make_task(
        task_id=f"p_hrd_idx_{d.domain}_v{sub}_s{salt}",
        category="hard_rust_patterns",
        error_code=code,
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


def fam_hard_map_entry_api(d: DomainTheme, sub: int, salt: int) -> RustTask:
    n0, n1, n2, _ = d.nums
    w0, w1, w2, _ = d.words
    if sub == 0:
        fn = f"{d.domain}_intern_id_{salt}"
        desc = f"Reading map.len() while holding mutable HashMap::entry borrow in {d.domain}"
        broken = f"""
use std::collections::HashMap;

/// Return the 1-based sequential ID for `key`, assigning `map.len() + 1` if newly inserted.
pub fn {fn}(map: &mut HashMap<String, usize>, key: &str) -> usize {{
    let slot = map.entry(key.to_string()).or_insert(0);
    if *slot == 0 {{
        *slot = map.len();
    }}
    *slot
}}
"""
        ref = f"""
use std::collections::HashMap;

/// Return the 1-based sequential ID for `key`, assigning `map.len() + 1` if newly inserted.
pub fn {fn}(map: &mut HashMap<String, usize>, key: &str) -> usize {{
    let next_id = map.len() + 1;
    *map.entry(key.to_string()).or_insert(next_id)
}}
"""
        tests = f"""
use std::collections::HashMap;
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let mut m = HashMap::new();
    assert_eq!({fn}(&mut m, "{w0}"), 1);
    assert_eq!({fn}(&mut m, "{w1}"), 2);
    assert_eq!({fn}(&mut m, "{w0}"), 1);
}}
"""
    elif sub == 1:
        fn = f"{d.domain}_merge_bucket_{salt}"
        desc = f"Reading BTreeMap::get while holding mutable BTreeMap::entry borrow in {d.domain}"
        broken = f"""
use std::collections::BTreeMap;

/// Append all values from bucket `src` onto bucket `dst` (no-op if `src == dst`) and return `dst`'s new length.
pub fn {fn}(map: &mut BTreeMap<String, Vec<i64>>, src: &str, dst: &str) -> usize {{
    if src == dst {{
        return map.get(src).map_or(0, Vec::len);
    }}
    let target = map.entry(dst.to_string()).or_default();
    if let Some(items) = map.get(src) {{
        target.extend_from_slice(items);
    }}
    target.len()
}}
"""
        ref = f"""
use std::collections::BTreeMap;

/// Append all values from bucket `src` onto bucket `dst` (no-op if `src == dst`) and return `dst`'s new length.
pub fn {fn}(map: &mut BTreeMap<String, Vec<i64>>, src: &str, dst: &str) -> usize {{
    if src == dst {{
        return map.get(src).map_or(0, Vec::len);
    }}
    let copied = map.get(src).cloned().unwrap_or_default();
    let target = map.entry(dst.to_string()).or_default();
    target.extend(copied);
    target.len()
}}
"""
        tests = f"""
use std::collections::BTreeMap;
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let mut m = BTreeMap::from([
        ("{w0}".into(), vec![{n0}, {n1}]),
        ("{w1}".into(), vec![{n2}]),
    ]);
    assert_eq!({fn}(&mut m, "{w0}", "{w1}"), 3);
    assert_eq!(m["{w1}"], vec![{n2}, {n0}, {n1}]);
}}
"""
    else:
        fn = f"{d.domain}_store_total_{salt}"
        desc = f"Summing map.values() while holding mutable HashMap::entry borrow in {d.domain}"
        broken = f"""
use std::collections::HashMap;

/// Compute the sum of all entries excluding `total_key`, store it under `total_key`, and return it.
pub fn {fn}(map: &mut HashMap<String, i64>, total_key: &str) -> i64 {{
    let entry = map.entry(total_key.to_string()).or_insert(0);
    *entry = 0;
    let sum: i64 = map.values().sum();
    *entry = sum;
    *entry
}}
"""
        ref = f"""
use std::collections::HashMap;

/// Compute the sum of all entries excluding `total_key`, store it under `total_key`, and return it.
pub fn {fn}(map: &mut HashMap<String, i64>, total_key: &str) -> i64 {{
    let sum: i64 = map
        .iter()
        .filter(|(k, _)| k.as_str() != total_key)
        .map(|(_, &v)| v)
        .sum();
    map.insert(total_key.to_string(), sum);
    sum
}}
"""
        tests = f"""
use std::collections::HashMap;
use knurl_task::{fn};

#[test]
fn test_{fn}() {{
    let mut m = HashMap::from([("{w0}".into(), {n0}), ("{w1}".into(), {n1})]);
    assert_eq!({fn}(&mut m, "{w2}"), {n0 + n1});
    assert_eq!(m["{w2}"], {n0 + n1});
    assert_eq!({fn}(&mut m, "{w2}"), {n0 + n1});
}}
"""
    return _make_task(
        task_id=f"p_hrd_map_{d.domain}_v{sub}_s{salt}",
        category="hard_rust_patterns",
        error_code="E0502",
        description=desc,
        cargo_toml=STD_CARGO_TOML,
        broken_code=broken,
        reference_solution=ref,
        test_code=tests,
    )


# =============================================================================
# FAMILY REGISTRY (47 distinct Rust bug-pattern families across 7 categories)
# =============================================================================

FAMILY_REGISTRY: tuple[FamilySpec, ...] = (
    # Category 1: ownership_borrow (8 families)
    FamilySpec("own_moved_string", "ownership_borrow", STD_CARGO_TOML, 3, fam_own_moved_string),
    FamilySpec("own_moved_vec_struct", "ownership_borrow", STD_CARGO_TOML, 3, fam_own_moved_vec_struct),
    FamilySpec("own_borrow_across_mut", "ownership_borrow", STD_CARGO_TOML, 4, fam_own_borrow_across_mut),
    FamilySpec("own_dangling_local_borrow", "ownership_borrow", STD_CARGO_TOML, 3, fam_own_dangling_local_borrow),
    FamilySpec("own_move_while_borrowed", "ownership_borrow", STD_CARGO_TOML, 3, fam_own_move_while_borrowed),
    FamilySpec("own_move_out_of_mut_ref", "ownership_borrow", STD_CARGO_TOML, 3, fam_own_move_out_of_mut_ref),
    FamilySpec("own_double_mut_borrow", "ownership_borrow", STD_CARGO_TOML, 3, fam_own_double_mut_borrow),
    FamilySpec("own_mut_and_closure_move", "ownership_borrow", STD_CARGO_TOML, 3, fam_own_mut_and_closure_move),
    # Category 2: lifetimes (7 families)
    FamilySpec("lt_multi_ref_fn", "lifetimes", STD_CARGO_TOML, 3, fam_lt_multi_ref_fn),
    FamilySpec("lt_struct_enum_borrow", "lifetimes", STD_CARGO_TOML, 3, fam_lt_struct_enum_borrow),
    FamilySpec("lt_fallback_mismatch", "lifetimes", STD_CARGO_TOML, 3, fam_lt_fallback_mismatch),
    FamilySpec("lt_return_local_ref", "lifetimes", STD_CARGO_TOML, 3, fam_lt_return_local_ref),
    FamilySpec("lt_custom_iterator", "lifetimes", STD_CARGO_TOML, 3, fam_lt_custom_iterator),
    FamilySpec("lt_cow_propagation", "lifetimes", STD_CARGO_TOML, 3, fam_lt_cow_propagation),
    FamilySpec("lt_trait_impl_mismatch", "lifetimes", STD_CARGO_TOML, 3, fam_lt_trait_impl_mismatch),
    # Category 3: async_traits (6 families)
    FamilySpec("trait_thread_send_static", "async_traits", STD_CARGO_TOML, 3, fam_trait_thread_send_static),
    FamilySpec("trait_rc_across_threads", "async_traits", STD_CARGO_TOML, 3, fam_trait_rc_across_threads),
    FamilySpec("trait_dyn_object_safety", "async_traits", STD_CARGO_TOML, 3, fam_trait_dyn_object_safety),
    FamilySpec("trait_container_bounds", "async_traits", STD_CARGO_TOML, 4, fam_trait_container_bounds),
    FamilySpec("trait_closure_and_ops", "async_traits", STD_CARGO_TOML, 3, fam_trait_closure_and_ops),
    FamilySpec("trait_hrtb_and_assoc", "async_traits", STD_CARGO_TOML, 3, fam_trait_hrtb_and_assoc),
    # Category 4: type_ergonomics (7 families)
    FamilySpec("type_result_option_qmark", "type_ergonomics", STD_CARGO_TOML, 3, fam_type_result_option_qmark),
    FamilySpec("type_collect_result", "type_ergonomics", STD_CARGO_TOML, 3, fam_type_collect_result),
    FamilySpec("type_cow_and_slice_coercion", "type_ergonomics", STD_CARGO_TOML, 3, fam_type_cow_and_slice_coercion),
    FamilySpec("type_int_width_casts", "type_ergonomics", STD_CARGO_TOML, 3, fam_type_int_width_casts),
    FamilySpec("type_box_dyn_error", "type_ergonomics", STD_CARGO_TOML, 3, fam_type_box_dyn_error),
    FamilySpec("type_recursive_box_and_phantom", "type_ergonomics", STD_CARGO_TOML, 3, fam_type_recursive_box_and_phantom),
    FamilySpec("type_asref_borrow_lookup", "type_ergonomics", STD_CARGO_TOML, 3, fam_type_asref_borrow_lookup),
    # Category 5: tokio_async (8 families)
    FamilySpec("tokio_std_mutex_across_await", "tokio_async", TOKIO_CARGO_TOML, 3, fam_tokio_std_mutex_across_await),
    FamilySpec("tokio_rc_refcell_await", "tokio_async", TOKIO_CARGO_TOML, 3, fam_tokio_rc_refcell_await),
    FamilySpec("tokio_non_static_spawn", "tokio_async", TOKIO_CARGO_TOML, 3, fam_tokio_non_static_spawn),
    FamilySpec("tokio_mpsc_and_mutex_fanout", "tokio_async", TOKIO_CARGO_TOML, 3, fam_tokio_mpsc_and_mutex_fanout),
    FamilySpec("tokio_rwlock_and_oneshot", "tokio_async", TOKIO_CARGO_TOML, 3, fam_tokio_rwlock_and_oneshot),
    FamilySpec("tokio_select_pin", "tokio_async", TOKIO_CARGO_TOML, 3, fam_tokio_select_pin),
    FamilySpec("tokio_timeout_and_try_join", "tokio_async", TOKIO_CARGO_TOML, 3, fam_tokio_timeout_and_try_join),
    FamilySpec("tokio_semaphore_joinset_pinbox", "tokio_async", TOKIO_CARGO_TOML, 3, fam_tokio_semaphore_joinset_pinbox),
    # Category 6: serde_error_crates (6 families)
    FamilySpec("serde_deserialize_owned", "serde_error_crates", SERDE_CARGO_TOML, 3, fam_serde_deserialize_owned),
    FamilySpec("serde_borrow_and_value", "serde_error_crates", SERDE_CARGO_TOML, 3, fam_serde_borrow_and_value),
    FamilySpec("crates_thiserror", "serde_error_crates", ERRORS_CARGO_TOML, 3, fam_crates_thiserror),
    FamilySpec("crates_anyhow", "serde_error_crates", ERRORS_CARGO_TOML, 3, fam_crates_anyhow),
    FamilySpec("crates_itertools_grouping", "serde_error_crates", ITERTOOLS_CARGO_TOML, 3, fam_crates_itertools_grouping),
    FamilySpec("crates_itertools_bounds", "serde_error_crates", ITERTOOLS_CARGO_TOML, 3, fam_crates_itertools_bounds),
    # Category 7: hard_rust_patterns (5 families)
    FamilySpec("hard_split_borrow_struct", "hard_rust_patterns", STD_CARGO_TOML, 3, fam_hard_split_borrow_struct),
    FamilySpec("hard_refcell_guard_and_rwlock", "hard_rust_patterns", STD_CARGO_TOML, 3, fam_hard_refcell_guard_and_rwlock),
    FamilySpec("hard_state_machine_replace", "hard_rust_patterns", STD_CARGO_TOML, 3, fam_hard_state_machine_replace),
    FamilySpec("hard_index_no_self_ref", "hard_rust_patterns", STD_CARGO_TOML, 3, fam_hard_index_no_self_ref),
    FamilySpec("hard_map_entry_api", "hard_rust_patterns", STD_CARGO_TOML, 3, fam_hard_map_entry_api),
)


def _compute_category_quotas(target_count: int) -> dict[str, int]:
    total_weight = sum(CATEGORY_WEIGHTS.values())
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    allocated = 0
    for cat, weight in CATEGORY_WEIGHTS.items():
        exact = target_count * weight / total_weight
        floor_q = int(exact)
        quotas[cat] = floor_q
        allocated += floor_q
        remainders.append((exact - floor_q, cat))
    remainders.sort(reverse=True)
    for _, cat in remainders[: max(0, target_count - allocated)]:
        quotas[cat] += 1
    return quotas


def build_parametric_tasks(
    target_count: int = 2600,
    seed: int = 42,
) -> tuple[list[RustTask], dict[str, int]]:
    """Build `target_count` deterministic, deduplicated Rust training tasks across all 47 families."""
    rng = random.Random(seed)
    quotas = _compute_category_quotas(target_count)
    families_by_cat: dict[str, list[FamilySpec]] = {}
    for fam in FAMILY_REGISTRY:
        families_by_cat.setdefault(fam.category, []).append(fam)

    selected: list[RustTask] = []
    family_counts: dict[str, int] = Counter()
    seen_hashes: set[str] = set()
    seen_ids: set[str] = set()

    for cat, cat_quota in quotas.items():
        fams = families_by_cat[cat]
        per_fam_base = cat_quota // len(fams)
        extra = cat_quota % len(fams)

        for fam_idx, fam in enumerate(fams):
            fam_target = per_fam_base + (1 if fam_idx < extra else 0)
            if fam_target <= 0:
                continue

            # Build candidate (theme, subvariant, salt) triples covering all subvariants & themes evenly
            base_pairs = [(theme, sub) for sub in range(fam.num_subvariants) for theme in DOMAIN_THEMES]
            fam_tasks: list[RustTask] = []
            salt = 1
            while len(fam_tasks) < fam_target:
                round_pairs = list(base_pairs)
                rng.shuffle(round_pairs)
                for theme, sub in round_pairs:
                    if len(fam_tasks) >= fam_target:
                        break
                    task = fam.builder(theme, sub, salt)
                    h = hashlib.sha256(task.broken_code.encode("utf-8")).hexdigest()
                    if h in seen_hashes or task.task_id in seen_ids:
                        continue
                    seen_hashes.add(h)
                    seen_ids.add(task.task_id)
                    fam_tasks.append(task)
                salt += 1

            selected.extend(fam_tasks)
            family_counts[fam.family_id] = len(fam_tasks)

    rng.shuffle(selected)
    return selected, dict(family_counts)


SYNTAX_ERROR_MARKERS = (
    "expected item, found",
    "unclosed delimiter",
    "unexpected closing delimiter",
    "expected one of",
    "this file contains an unclosed delimiter",
)


def is_syntax_error(stderr: str) -> bool:
    """Return True if rustc stderr looks like a pure syntax/parse error without a semantic error code."""
    if re.search(r"error\[E\d{4}\]", stderr):
        return False
    lower = stderr.lower()
    return any(marker in lower for marker in SYNTAX_ERROR_MARKERS)


def extract_real_error_code(stderr: str, fallback: str) -> str:
    """Extract the real `E0xxx` code from rustc diagnostics, or fall back to a descriptive label."""
    match = re.search(r"error\[(E\d{4})\]", stderr)
    if match:
        return match.group(1)
    if "cannot be sent between threads safely" in stderr:
        return "future_not_send"
    if "borrowed data escapes" in stderr or "lifetime may not live long enough" in stderr:
        return "lifetime_escape"
    if "implementation of" in stderr and "is not general enough" in stderr:
        return "higher_ranked_lifetime"
    return fallback


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate and compiler-verify diverse parametric Rust repair training tasks."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data" / "raw" / "parametric_train.jsonl",
        help="Destination JSONL path.",
    )
    parser.add_argument(
        "--target-count",
        type=int,
        default=2600,
        help="Target number of generated tasks (default: 2600).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed (default: 42).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Parallel Cargo verification worker slots (default: 8).",
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=DEFAULT_TARGET_DIR,
        help="Warm base CARGO_TARGET_DIR path.",
    )
    parser.add_argument(
        "--dry-run-count",
        action="store_true",
        help="Print generated counts per category and family without running cargo.",
    )
    parser.add_argument(
        "--verify-sample",
        type=int,
        default=0,
        help="If > 0, verify only the first N generated tasks (for fast smoke testing).",
    )
    args = parser.parse_args()

    tasks, family_counts = build_parametric_tasks(target_count=args.target_count, seed=args.seed)
    cat_counts = Counter(t.category for t in tasks)

    print(
        f"[parametric] Generated {len(tasks)} unique tasks across "
        f"{len(FAMILY_REGISTRY)} families and {len(cat_counts)} categories (seed={args.seed})."
    )
    print("[parametric] Category breakdown:")
    for cat in CATEGORY_WEIGHTS:
        print(f"  - {cat:22s}: {cat_counts.get(cat, 0)}")

    if args.dry_run_count:
        print(f"[parametric] Family breakdown ({len(FAMILY_REGISTRY)} families):")
        for fam in FAMILY_REGISTRY:
            print(f"  - {fam.family_id:34s} ({fam.category:18s}): {family_counts.get(fam.family_id, 0)}")
        return

    to_verify = tasks[: args.verify_sample] if args.verify_sample > 0 else tasks
    t0 = time.perf_counter()
    print(f"[parametric] Verifying {len(to_verify)} tasks across {args.workers} workers ...")

    def _progress(done: int, total: int, ok: bool, task: RustTask, msg: str) -> None:
        status = "OK" if ok else "FAIL"
        if not ok or done % 100 == 0 or done == total:
            print(
                f"  [{done:04d}/{total:04d}] {status} {task.task_id} "
                f"({task.category}/{task.error_code}) {msg[:110]}",
                flush=True,
            )

    verified, failures = verify_tasks_parallel(
        to_verify,
        base_target_dir=args.target_dir,
        num_workers=args.workers,
        require_error_code=False,
        run_clippy=True,
        progress_cb=_progress,
    )

    clean_verified: list[RustTask] = []
    seen_hashes: set[str] = set()
    syntax_rejected = 0
    for t in verified:
        if is_syntax_error(t.compiler_error):
            syntax_rejected += 1
            failures.append(f"{t.task_id}: rejected syntax error: {t.compiler_error[:200]}")
            continue
        t.error_code = extract_real_error_code(t.compiler_error, t.error_code)
        h = hashlib.sha256(t.broken_code.encode("utf-8")).hexdigest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            clean_verified.append(t)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for t in clean_verified:
            f.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")

    dt = time.perf_counter() - t0
    final_cats = Counter(t.category for t in clean_verified)
    top_codes = Counter(t.error_code for t in clean_verified).most_common(15)
    print(
        f"\n[parametric] Wrote {len(clean_verified)}/{len(to_verify)} verified tasks "
        f"to {args.output} in {dt:.1f}s (failures={len(failures)}, syntax_rejected={syntax_rejected})."
    )
    print(f"[parametric] Verified category breakdown: {dict(final_cats)}")
    print(f"[parametric] Top error codes: {top_codes}")

    if failures:
        print(f"\n[parametric] First 20 failures (of {len(failures)}):", file=sys.stderr)
        for fail in failures[:20]:
            print(f"  - {fail}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
