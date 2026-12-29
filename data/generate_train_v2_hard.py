"""Generate & compiler-verify 24 brand-new hard-Rust, Tokio, and Serde/Error/Itertools
parametric training families (`train_rust_v2_hard.jsonl`) to close Phase 1 gaps.

Covers 24 distinct Rust mechanics absent or underrepresented in `train_rust_v1.jsonl`:
  - hard_rust_patterns (10 families, 200 tasks):
      1. p2_hrd_recasync  - Recursive async fn requiring Pin<Box<dyn Future + Send>> (E0733)
      2. p2_hrd_objsafe   - Dyn-incompatible generic trait method -> Self: Sized / concrete (E0038)
      3. p2_hrd_hrtb      - Higher-ranked trait bound `for<'a> Fn(&'a str) -> ...` (lifetime/HRTB)
      4. p2_hrd_outlives  - Generic struct/method missing `T: 'a` outlives bound (E0309)
      5. p2_hrd_memtake   - Moving owned field out of `&mut self` via `std::mem::take` (E0507)
      6. p2_hrd_refcell   - `RefCell` / borrow guard conflicting across scopes (E0502/E0597)
      7. p2_hrd_closure   - Closure returning borrowed local / missing `move` for `'static` (E0373)
      8. p2_hrd_entrymut  - HashMap double mutable borrow fixed with `.entry()` API (E0499/E0502)
      9. p2_hrd_cowret    - Returning `&str` to local `String` fixed via `Cow<'a, str>` (E0515)
     10. p2_hrd_mutvar    - Invariant `&'a mut` / dual-lifetime coercion fix (E0623 / lifetime)
  - tokio_async (7 families, 140 tasks):
     11. p2_tok_mpsc      - `tokio::sync::mpsc` bounded channel with moved `Sender` across spawn
     12. p2_tok_oneshot   - `tokio::sync::oneshot` request/reply across `tokio::spawn` (`'static`)
     13. p2_tok_joinset   - `tokio::task::JoinSet` spawning owned tasks with `Arc` shared config
     14. p2_tok_watch     - `tokio::sync::watch` / `broadcast` cloned receivers across tasks
     15. p2_tok_pinsel    - `tokio::select!` in a loop requiring `tokio::pin!` on fused future
     16. p2_tok_stdmtx    - `std::sync::MutexGuard` held across `.await` (`future_not_send`)
     17. p2_tok_timeout   - `tokio::time::timeout` + `interval` owned state & cancellation safety
  - serde_error_crates (7 families, 140 tasks):
     18. p2_srd_deown     - Generic JSON parser needing `T: DeserializeOwned` (E0597)
     19. p2_srd_tagenum   - Internally tagged Serde enum + `#[serde(default)]` / derive fixes (E0277)
     20. p2_srd_bstr      - Zero-copy `#[serde(borrow)]` `Cow<'a, str>` struct deserialization
     21. p2_err_dupfrom   - `thiserror` enum with duplicate `#[from]` types -> `#[source]` / manual
     22. p2_err_anystat   - `anyhow::Error` requiring `'static` error (non-`'static` ref -> owned)
     23. p2_err_ctx       - `anyhow::Context` + `thiserror` error propagation across `?`
     24. p2_it_chunkwin   - `itertools::Itertools` (`chunk_by`/`tuple_windows`/`sorted_by`) ownership

All 480 tasks are strictly Apache-2.0, independent of locked eval suites, and verified
against `cargo check` (broken fails cleanly), `cargo test`, and `cargo clippy -- -D warnings`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.cargo_templates import (
    ERRORS_CARGO_TOML,
    ITERTOOLS_CARGO_TOML,
    SERDE_CARGO_TOML,
    STD_CARGO_TOML,
    TOKIO_CARGO_TOML,
)
from data.generate_train_parametric import DOMAIN_THEMES, DomainTheme
from verifier.parallel import verify_tasks_parallel
from verifier.rust_sandbox import DEFAULT_TARGET_DIR, RustTask

ERROR_CODE_RE = re.compile(r"error\[(E\d{4})\]")


def _extract_code(stderr: str, fallback: str) -> str:
    m = ERROR_CODE_RE.search(stderr)
    return m.group(1) if m else fallback


def _is_syntax_err(stderr: str) -> bool:
    low = stderr.lower()
    return "expected one of" in low or "unexpected closing delimiter" in low or "unclosed delimiter" in low


def _task(
    fam: str,
    t: DomainTheme,
    category: str,
    error_code: str,
    description: str,
    cargo_toml: str,
    broken_code: str,
    reference_solution: str,
    test_code: str,
) -> RustTask:
    return RustTask(
        task_id=f"{fam}_{t.domain}",
        category=category,
        error_code=error_code,
        description=description,
        cargo_toml=cargo_toml,
        broken_code=broken_code.strip() + "\n",
        reference_solution=reference_solution.strip() + "\n",
        test_code=test_code.strip() + "\n",
        compiler_error="",
        source="parametric_train_v2",
        license="Apache-2.0",
    )


# ============================================================================
# HARD RUST PATTERNS (10 families)
# ============================================================================

def fam_hrd_recasync(t: DomainTheme) -> RustTask:
    fn_name = f"sum_{t.item}_depth"
    w0, w1 = t.words[0], t.words[1]
    n0, n1 = t.nums[0], t.nums[1]
    broken = f"""\
pub struct {t.entity}Node {{
    pub {t.metric}: u64,
    pub label: String,
    pub children: Vec<{t.entity}Node>,
}}

pub async fn {fn_name}(node: &{t.entity}Node) -> u64 {{
    let mut total = node.{t.metric};
    for child in &node.children {{
        total += {fn_name}(child).await;
    }}
    total
}}
"""
    fixed = f"""\
use std::future::Future;
use std::pin::Pin;

pub struct {t.entity}Node {{
    pub {t.metric}: u64,
    pub label: String,
    pub children: Vec<{t.entity}Node>,
}}

pub fn {fn_name}(node: &{t.entity}Node) -> Pin<Box<dyn Future<Output = u64> + Send + '_>> {{
    Box::pin(async move {{
        let mut total = node.{t.metric};
        for child in &node.children {{
            total += {fn_name}(child).await;
        }}
        total
    }})
}}
"""
    test = f"""\
use knurl_task::{{{t.entity}Node, {fn_name}}};

#[tokio::test]
async fn test_recursive_async() {{
    let root = {t.entity}Node {{
        {t.metric}: {n0},
        label: "{w0}".to_string(),
        children: vec![
            {t.entity}Node {{ {t.metric}: {n1}, label: "{w1}".to_string(), children: vec![] }},
            {t.entity}Node {{
                {t.metric}: 5,
                label: "leaf".to_string(),
                children: vec![{t.entity}Node {{ {t.metric}: 3, label: "sub".to_string(), children: vec![] }}],
            }},
        ],
    }};
    assert_eq!({fn_name}(&root).await, {n0 + n1 + 8});
}}
"""
    return _task("p2_hrd_recasync", t, "hard_rust_patterns", "E0733", "Recursive async fn needs Box::pin", TOKIO_CARGO_TOML, broken, fixed, test)


def fam_hrd_objsafe(t: DomainTheme) -> RustTask:
    trait_name = f"{t.entity}Scorer"
    s1 = f"Flat{t.entity}"
    s2 = f"Bonus{t.entity}"
    n0, n1 = t.nums[0], t.nums[1]
    broken = f"""\
pub trait {trait_name} {{
    fn score(&self, base: u64) -> u64;
    fn tag_score<T: AsRef<str>>(&self, tag: T, base: u64) -> String {{
        format!("{{}}:{{}}", tag.as_ref(), self.score(base))
    }}
}}

pub struct {s1}(pub u64);
impl {trait_name} for {s1} {{
    fn score(&self, base: u64) -> u64 {{ base + self.0 }}
}}

pub struct {s2}(pub u64);
impl {trait_name} for {s2} {{
    fn score(&self, base: u64) -> u64 {{ base * self.0 }}
}}

pub fn total_dyn_score(scorers: &[Box<dyn {trait_name}>], base: u64) -> u64 {{
    scorers.iter().map(|s| s.score(base)).sum()
}}
"""
    fixed = f"""\
pub trait {trait_name} {{
    fn score(&self, base: u64) -> u64;
    fn tag_score<T: AsRef<str>>(&self, tag: T, base: u64) -> String
    where
        Self: Sized,
    {{
        format!("{{}}:{{}}", tag.as_ref(), self.score(base))
    }}
}}

pub struct {s1}(pub u64);
impl {trait_name} for {s1} {{
    fn score(&self, base: u64) -> u64 {{ base + self.0 }}
}}

pub struct {s2}(pub u64);
impl {trait_name} for {s2} {{
    fn score(&self, base: u64) -> u64 {{ base * self.0 }}
}}

pub fn total_dyn_score(scorers: &[Box<dyn {trait_name}>], base: u64) -> u64 {{
    scorers.iter().map(|s| s.score(base)).sum()
}}
"""
    test = f"""\
use knurl_task::{{{s1}, {s2}, {trait_name}, total_dyn_score}};

#[test]
fn test_dyn_trait_object_safety() {{
    let scorers: Vec<Box<dyn {trait_name}>> = vec![Box::new({s1}({n0})), Box::new({s2}(2))];
    assert_eq!(total_dyn_score(&scorers, {n1}), ({n1} + {n0}) + ({n1} * 2));
    assert_eq!({s1}({n0}).tag_score("{t.prefix}", {n1}), format!("{t.prefix}:{{}}", {n1} + {n0}));
}}
"""
    return _task("p2_hrd_objsafe", t, "hard_rust_patterns", "E0038", "Trait object safety via where Self: Sized", STD_CARGO_TOML, broken, fixed, test)


def fam_hrd_hrtb(t: DomainTheme) -> RustTask:
    fn_name = f"apply_{t.item}_transform"
    w0, w1 = t.words[0], t.words[1]
    broken = f"""\
pub fn {fn_name}<'a, F>(items: &[String], f: F) -> Vec<usize>
where
    F: Fn(&'a str) -> usize,
{{
    items
        .iter()
        .map(|s| {{
            let local = format!("{t.prefix}_{{s}}");
            f(local.as_str())
        }})
        .collect()
}}
"""
    fixed = f"""\
pub fn {fn_name}<F>(items: &[String], f: F) -> Vec<usize>
where
    F: for<'a> Fn(&'a str) -> usize,
{{
    items
        .iter()
        .map(|s| {{
            let local = format!("{t.prefix}_{{s}}");
            f(local.as_str())
        }})
        .collect()
}}
"""
    test = f"""\
use knurl_task::{fn_name};

#[test]
fn test_hrtb_local_borrow() {{
    let items = vec!["{w0}".to_string(), "{w1}".to_string()];
    let lens = {fn_name}(&items, |s| s.len());
    assert_eq!(lens, vec![{len(t.prefix) + 1 + len(w0)}, {len(t.prefix) + 1 + len(w1)}]);
}}
"""
    return _task("p2_hrd_hrtb", t, "hard_rust_patterns", "E0597", "Higher-ranked trait bound for local borrow", STD_CARGO_TOML, broken, fixed, test)


def fam_hrd_outlives(t: DomainTheme) -> RustTask:
    fn_name = f"box_{t.item}_display"
    w0 = t.words[0]
    n0 = t.nums[0]
    broken = f"""\
use std::fmt::Display;

pub fn {fn_name}<'a, T: Display>(tag: &'a str, value: T) -> (&'a str, Box<dyn Display + 'a>) {{
    (tag, Box::new(value))
}}
"""
    fixed = f"""\
use std::fmt::Display;

pub fn {fn_name}<'a, T: Display + 'a>(tag: &'a str, value: T) -> (&'a str, Box<dyn Display + 'a>) {{
    (tag, Box::new(value))
}}
"""
    test = f"""\
use knurl_task::{fn_name};

#[test]
fn test_outlives_bound() {{
    let v = {n0}u64;
    let (tag, boxed) = {fn_name}("{w0}", &v);
    assert_eq!(tag, "{w0}");
    assert_eq!(boxed.to_string(), "{n0}");
}}
"""
    return _task("p2_hrd_outlives", t, "hard_rust_patterns", "E0309", "Add T: 'a outlives bound for trait object", STD_CARGO_TOML, broken, fixed, test)


def fam_hrd_memtake(t: DomainTheme) -> RustTask:
    struct_name = f"{t.entity}Buffer"
    w0, w1 = t.words[0], t.words[1]
    broken = f"""\
pub struct {struct_name} {{
    pub {t.field_a}: String,
    pub entries: Vec<String>,
}}

impl {struct_name} {{
    pub fn drain_with_header(&mut self) -> (String, Vec<String>) {{
        let header = self.{t.field_a};
        let items = self.entries;
        self.{t.field_a} = String::new();
        self.entries = Vec::new();
        (header, items)
    }}
}}
"""
    fixed = f"""\
pub struct {struct_name} {{
    pub {t.field_a}: String,
    pub entries: Vec<String>,
}}

impl {struct_name} {{
    pub fn drain_with_header(&mut self) -> (String, Vec<String>) {{
        let header = std::mem::take(&mut self.{t.field_a});
        let items = std::mem::take(&mut self.entries);
        (header, items)
    }}
}}
"""
    test = f"""\
use knurl_task::{struct_name};

#[test]
fn test_mem_take_drain() {{
    let mut buf = {struct_name} {{
        {t.field_a}: "{w0}".to_string(),
        entries: vec!["{w1}".to_string()],
    }};
    let (h, e) = buf.drain_with_header();
    assert_eq!(h, "{w0}");
    assert_eq!(e, vec!["{w1}".to_string()]);
    assert!(buf.{t.field_a}.is_empty() && buf.entries.is_empty());
}}
"""
    return _task("p2_hrd_memtake", t, "hard_rust_patterns", "E0507", "Move owned fields out of &mut self with std::mem::take", STD_CARGO_TOML, broken, fixed, test)


def fam_hrd_refcell(t: DomainTheme) -> RustTask:
    struct_name = f"{t.entity}Store"
    w0, w1 = t.words[0], t.words[1]
    n0, n1 = t.nums[0], t.nums[1]
    broken = f"""\
use std::collections::HashMap;

pub struct {struct_name} {{
    pub counts: HashMap<String, usize>,
}}

impl {struct_name} {{
    pub fn bump_and_mirror(&mut self, key: &str, mirror_key: &str, delta: usize) -> usize {{
        let current = self.counts.get(key).copied().unwrap_or(0);
        let slot = self.counts.entry(key.to_string()).or_insert(0);
        *slot += delta;
        let mirror = self.counts.entry(mirror_key.to_string()).or_insert(0);
        *mirror += *slot;
        current + delta
    }}
}}
"""
    fixed = f"""\
use std::collections::HashMap;

pub struct {struct_name} {{
    pub counts: HashMap<String, usize>,
}}

impl {struct_name} {{
    pub fn bump_and_mirror(&mut self, key: &str, mirror_key: &str, delta: usize) -> usize {{
        let current = self.counts.get(key).copied().unwrap_or(0);
        let new_val = {{
            let slot = self.counts.entry(key.to_string()).or_insert(0);
            *slot += delta;
            *slot
        }};
        let mirror = self.counts.entry(mirror_key.to_string()).or_insert(0);
        *mirror += new_val;
        current + delta
    }}
}}
"""
    test = f"""\
use std::collections::HashMap;
use knurl_task::{struct_name};

#[test]
fn test_scoped_map_mutation() {{
    let mut store = {struct_name} {{ counts: HashMap::new() }};
    assert_eq!(store.bump_and_mirror("{w0}", "{w1}", {n0}), {n0});
    assert_eq!(store.bump_and_mirror("{w0}", "{w1}", {n1}), {n0 + n1});
    assert_eq!(store.counts.get("{w1}").copied(), Some({n0 + n0 + n1}));
}}
"""
    return _task("p2_hrd_refcell", t, "hard_rust_patterns", "E0499", "Release first mutable map borrow before second entry", STD_CARGO_TOML, broken, fixed, test)


def fam_hrd_closure(t: DomainTheme) -> RustTask:
    fn_name = f"make_{t.item}_matcher"
    w0, w1 = t.words[0], t.words[1]
    broken = f"""\
pub fn {fn_name}(prefix: &str, min_len: usize) -> Box<dyn Fn(&str) -> bool> {{
    let owned_prefix = format!("{{prefix}}{t.sep_char}");
    Box::new(|candidate: &str| {{
        candidate.starts_with(&owned_prefix) && candidate.len() >= min_len
    }})
}}
"""
    fixed = f"""\
pub fn {fn_name}(prefix: &str, min_len: usize) -> Box<dyn Fn(&str) -> bool> {{
    let owned_prefix = format!("{{prefix}}{t.sep_char}");
    Box::new(move |candidate: &str| {{
        candidate.starts_with(&owned_prefix) && candidate.len() >= min_len
    }})
}}
"""
    test = f"""\
use knurl_task::{fn_name};

#[test]
fn test_move_closure_static() {{
    let pred = {fn_name}("{w0}", {len(w0) + 2});
    assert!(pred("{w0}{t.sep_char}{w1}"));
    assert!(!pred("{w1}{t.sep_char}{w0}"));
}}
"""
    return _task("p2_hrd_closure", t, "hard_rust_patterns", "E0373", "Add move to closure capturing local owned String", STD_CARGO_TOML, broken, fixed, test)


def fam_hrd_entrymut(t: DomainTheme) -> RustTask:
    fn_name = f"group_{t.item}_totals"
    w0, w1 = t.words[0], t.words[1]
    n0, n1, n2 = t.nums[0], t.nums[1], t.nums[2]
    broken = f"""\
use std::collections::BTreeMap;

pub fn {fn_name}(records: &[(&str, u64)]) -> BTreeMap<String, Vec<u64>> {{
    let mut out: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    for (k, v) in records {{
        if let Some(list) = out.get_mut(*k) {{
            list.push(*v);
        }} else {{
            out.insert((*k).to_string(), vec![*v]);
        }}
        let len_ref = out.get(*k).unwrap();
        let mut_ref = out.get_mut(*k).unwrap();
        if len_ref.len() > 2 {{
            mut_ref.sort_unstable();
        }}
    }}
    out
}}
"""
    fixed = f"""\
use std::collections::BTreeMap;

pub fn {fn_name}(records: &[(&str, u64)]) -> BTreeMap<String, Vec<u64>> {{
    let mut out: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    for (k, v) in records {{
        let list = out.entry((*k).to_string()).or_default();
        list.push(*v);
        if list.len() > 2 {{
            list.sort_unstable();
        }}
    }}
    out
}}
"""
    test = f"""\
use knurl_task::{fn_name};

#[test]
fn test_entry_mut_grouping() {{
    let data = [("{w0}", {n2}), ("{w1}", {n0}), ("{w0}", {n0}), ("{w0}", {n1})];
    let grouped = {fn_name}(&data);
    assert_eq!(grouped.get("{w0}"), Some(&vec![{n0}, {n1}, {n2}]));
    assert_eq!(grouped.get("{w1}"), Some(&vec![{n0}]));
}}
"""
    return _task("p2_hrd_entrymut", t, "hard_rust_patterns", "E0502", "Replace overlapping get/get_mut with BTreeMap::entry", STD_CARGO_TOML, broken, fixed, test)


def fam_hrd_cowret(t: DomainTheme) -> RustTask:
    fn_name = f"normalize_{t.item}_key"
    w0, w1 = t.words[0], t.words[1]
    broken = f"""\
use std::borrow::Cow;

pub fn {fn_name}(raw: &str) -> Cow<'_, str> {{
    if raw.starts_with("{t.prefix}{t.sep_char}") {{
        Cow::Borrowed(raw)
    }} else {{
        let prefixed = format!("{t.prefix}{t.sep_char}{{raw}}");
        Cow::Borrowed(prefixed.as_str())
    }}
}}
"""
    fixed = f"""\
use std::borrow::Cow;

pub fn {fn_name}(raw: &str) -> Cow<'_, str> {{
    if raw.starts_with("{t.prefix}{t.sep_char}") {{
        Cow::Borrowed(raw)
    }} else {{
        Cow::Owned(format!("{t.prefix}{t.sep_char}{{raw}}"))
    }}
}}
"""
    test = f"""\
use std::borrow::Cow;
use knurl_task::{fn_name};

#[test]
fn test_cow_owned_vs_borrowed() {{
    let already = "{t.prefix}{t.sep_char}{w0}";
    assert!(matches!({fn_name}(already), Cow::Borrowed(_)));
    let fixed = {fn_name}("{w1}");
    assert_eq!(fixed.as_ref(), "{t.prefix}{t.sep_char}{w1}");
    assert!(matches!(fixed, Cow::Owned(_)));
}}
"""
    return _task("p2_hrd_cowret", t, "hard_rust_patterns", "E0515", "Return Cow::Owned instead of borrowing local String", STD_CARGO_TOML, broken, fixed, test)


def fam_hrd_mutvar(t: DomainTheme) -> RustTask:
    struct_name = f"{t.entity}Cursor"
    w0, w1 = t.words[0], t.words[1]
    broken = f"""\
pub struct {struct_name}<'a> {{
    pub items: &'a [&'a str],
    pub pos: usize,
}}

impl<'a> {struct_name}<'a> {{
    pub fn peek_next<'b>(&'b mut self) -> Option<&'b str> {{
        let s = *self.items.get(self.pos)?;
        self.pos += 1;
        Some(s)
    }}
}}

pub fn collect_two<'a>(cursor: &mut {struct_name}<'a>) -> Vec<&'a str> {{
    let mut out = Vec::new();
    if let Some(a) = cursor.peek_next() {{
        out.push(a);
    }}
    if let Some(b) = cursor.peek_next() {{
        out.push(b);
    }}
    out
}}
"""
    fixed = f"""\
pub struct {struct_name}<'a> {{
    pub items: &'a [&'a str],
    pub pos: usize,
}}

impl<'a> {struct_name}<'a> {{
    pub fn peek_next(&mut self) -> Option<&'a str> {{
        let s = *self.items.get(self.pos)?;
        self.pos += 1;
        Some(s)
    }}
}}

pub fn collect_two<'a>(cursor: &mut {struct_name}<'a>) -> Vec<&'a str> {{
    let mut out = Vec::new();
    if let Some(a) = cursor.peek_next() {{
        out.push(a);
    }}
    if let Some(b) = cursor.peek_next() {{
        out.push(b);
    }}
    out
}}
"""
    test = f"""\
use knurl_task::{{{struct_name}, collect_two}};

#[test]
fn test_cursor_lifetime_decouple() {{
    let items = ["{w0}", "{w1}", "extra"];
    let mut cursor = {struct_name} {{ items: &items, pos: 0 }};
    assert_eq!(collect_two(&mut cursor), vec!["{w0}", "{w1}"]);
    assert_eq!(cursor.pos, 2);
}}
"""
    return _task("p2_hrd_mutvar", t, "hard_rust_patterns", "E0499", "Tie returned slice to 'a instead of &mut self borrow", STD_CARGO_TOML, broken, fixed, test)


# ============================================================================
# TOKIO ASYNC (7 families)
# ============================================================================

def fam_tok_mpsc(t: DomainTheme) -> RustTask:
    fn_name = f"dispatch_{t.item}_mpsc"
    w0, w1 = t.words[0], t.words[1]
    n0, n1 = t.nums[0], t.nums[1]
    broken = f"""\
use tokio::sync::mpsc;

pub async fn {fn_name}(items: Vec<(String, u64)>) -> u64 {{
    let (tx, mut rx) = mpsc::channel::<u64>(16);
    for (name, val) in items {{
        tokio::spawn(async move {{
            let _ = name;
            let _ = tx.send(val).await;
        }});
    }}
    drop(tx);
    let mut total = 0;
    while let Some(v) = rx.recv().await {{
        total += v;
    }}
    total
}}
"""
    fixed = f"""\
use tokio::sync::mpsc;

pub async fn {fn_name}(items: Vec<(String, u64)>) -> u64 {{
    let (tx, mut rx) = mpsc::channel::<u64>(16);
    for (name, val) in items {{
        let tx_clone = tx.clone();
        tokio::spawn(async move {{
            let _ = name;
            let _ = tx_clone.send(val).await;
        }});
    }}
    drop(tx);
    let mut total = 0;
    while let Some(v) = rx.recv().await {{
        total += v;
    }}
    total
}}
"""
    test = f"""\
use knurl_task::{fn_name};

#[tokio::test]
async fn test_mpsc_fanout() {{
    let items = vec![("{w0}".to_string(), {n0}), ("{w1}".to_string(), {n1})];
    assert_eq!({fn_name}(items).await, {n0 + n1});
}}
"""
    return _task("p2_tok_mpsc", t, "tokio_async", "E0382", "Clone mpsc::Sender per spawned task before dropping original", TOKIO_CARGO_TOML, broken, fixed, test)


def fam_tok_oneshot(t: DomainTheme) -> RustTask:
    fn_name = f"request_{t.item}_reply"
    w0 = t.words[0]
    n0 = t.nums[0]
    broken = f"""\
use tokio::sync::oneshot;

pub async fn {fn_name}(tag: &str, value: u64) -> String {{
    let (tx, rx) = oneshot::channel::<String>();
    tokio::spawn(async move {{
        let reply = format!("{{tag}}={{}}", value * 2);
        let _ = tx.send(reply);
    }});
    rx.await.unwrap_or_default()
}}
"""
    fixed = f"""\
use tokio::sync::oneshot;

pub async fn {fn_name}(tag: &str, value: u64) -> String {{
    let (tx, rx) = oneshot::channel::<String>();
    let owned_tag = tag.to_string();
    tokio::spawn(async move {{
        let reply = format!("{{owned_tag}}={{}}", value * 2);
        let _ = tx.send(reply);
    }});
    rx.await.unwrap_or_default()
}}
"""
    test = f"""\
use knurl_task::{fn_name};

#[tokio::test]
async fn test_oneshot_reply() {{
    assert_eq!({fn_name}("{w0}", {n0}).await, "{w0}={n0 * 2}");
}}
"""
    return _task("p2_tok_oneshot", t, "tokio_async", "E0521", "Own borrowed &str before tokio::spawn with oneshot reply", TOKIO_CARGO_TOML, broken, fixed, test)


def fam_tok_joinset(t: DomainTheme) -> RustTask:
    fn_name = f"parallel_{t.item}_joinset"
    w0, w1 = t.words[0], t.words[1]
    n0, n1 = t.nums[0], t.nums[1]
    broken = f"""\
use tokio::task::JoinSet;

pub struct {t.entity}Cfg {{
    pub {t.field_a}: String,
    pub scale: u64,
}}

pub async fn {fn_name}(cfg: &{t.entity}Cfg, values: Vec<u64>) -> u64 {{
    let mut set = JoinSet::new();
    for v in values {{
        set.spawn(async move {{
            let _ = &cfg.{t.field_a};
            v * cfg.scale
        }});
    }}
    let mut sum = 0;
    while let Some(res) = set.join_next().await {{
        if let Ok(val) = res {{
            sum += val;
        }}
    }}
    sum
}}
"""
    fixed = f"""\
use tokio::task::JoinSet;

pub struct {t.entity}Cfg {{
    pub {t.field_a}: String,
    pub scale: u64,
}}

pub async fn {fn_name}(cfg: &{t.entity}Cfg, values: Vec<u64>) -> u64 {{
    let mut set = JoinSet::new();
    let scale = cfg.scale;
    for v in values {{
        let key = cfg.{t.field_a}.clone();
        set.spawn(async move {{
            let _ = key;
            v * scale
        }});
    }}
    let mut sum = 0;
    while let Some(res) = set.join_next().await {{
        if let Ok(val) = res {{
            sum += val;
        }}
    }}
    sum
}}
"""
    test = f"""\
use knurl_task::{{{t.entity}Cfg, {fn_name}}};

#[tokio::test]
async fn test_joinset_owned_cfg() {{
    let cfg = {t.entity}Cfg {{ {t.field_a}: "{w0}_{w1}".to_string(), scale: 3 }};
    assert_eq!({fn_name}(&cfg, vec![{n0}, {n1}]).await, ({n0} + {n1}) * 3);
}}
"""
    return _task("p2_tok_joinset", t, "tokio_async", "E0521", "Copy/clone borrowed cfg fields into JoinSet::spawn tasks", TOKIO_CARGO_TOML, broken, fixed, test)


def fam_tok_watch(t: DomainTheme) -> RustTask:
    fn_name = f"broadcast_{t.item}_state"
    n0, n1 = t.nums[0], t.nums[1]
    broken = f"""\
use tokio::sync::watch;

pub async fn {fn_name}(initial: u64, updated: u64, readers: usize) -> u64 {{
    let (tx, rx) = watch::channel(initial);
    let mut handles = Vec::new();
    for _ in 0..readers {{
        handles.push(tokio::spawn(async move {{
            let mut r = rx;
            let _ = r.changed().await;
            *r.borrow()
        }}));
    }}
    let _ = tx.send(updated);
    let mut total = 0;
    for h in handles {{
        if let Ok(v) = h.await {{
            total += v;
        }}
    }}
    total
}}
"""
    fixed = f"""\
use tokio::sync::watch;

pub async fn {fn_name}(initial: u64, updated: u64, readers: usize) -> u64 {{
    let (tx, rx) = watch::channel(initial);
    let mut handles = Vec::new();
    for _ in 0..readers {{
        let mut r = rx.clone();
        handles.push(tokio::spawn(async move {{
            let _ = r.changed().await;
            *r.borrow()
        }}));
    }}
    let _ = tx.send(updated);
    let mut total = 0;
    for h in handles {{
        if let Ok(v) = h.await {{
            total += v;
        }}
    }}
    total
}}
"""
    test = f"""\
use knurl_task::{fn_name};

#[tokio::test]
async fn test_watch_cloned_receivers() {{
    assert_eq!({fn_name}({n0}, {n1}, 3).await, {n1 * 3});
}}
"""
    return _task("p2_tok_watch", t, "tokio_async", "E0382", "Clone watch::Receiver per spawned reader task", TOKIO_CARGO_TOML, broken, fixed, test)


def fam_tok_pinsel(t: DomainTheme) -> RustTask:
    fn_name = f"drain_{t.item}_until_deadline"
    n0, n1 = t.nums[0], t.nums[1]
    broken = f"""\
use tokio::sync::mpsc;
use tokio::time::{{sleep, Duration}};

pub async fn {fn_name}(mut rx: mpsc::Receiver<u64>, limit_ms: u64) -> Vec<u64> {{
    let deadline = sleep(Duration::from_millis(limit_ms));
    let mut out = Vec::new();
    loop {{
        tokio::select! {{
            _ = &mut deadline => break,
            msg = rx.recv() => match msg {{
                Some(v) => out.push(v),
                None => break,
            }},
        }}
    }}
    out
}}
"""
    fixed = f"""\
use tokio::sync::mpsc;
use tokio::time::{{sleep, Duration}};

pub async fn {fn_name}(mut rx: mpsc::Receiver<u64>, limit_ms: u64) -> Vec<u64> {{
    let deadline = sleep(Duration::from_millis(limit_ms));
    tokio::pin!(deadline);
    let mut out = Vec::new();
    loop {{
        tokio::select! {{
            _ = &mut deadline => break,
            msg = rx.recv() => match msg {{
                Some(v) => out.push(v),
                None => break,
            }},
        }}
    }}
    out
}}
"""
    test = f"""\
use tokio::sync::mpsc;
use knurl_task::{fn_name};

#[tokio::test]
async fn test_select_pinned_sleep() {{
    let (tx, rx) = mpsc::channel(8);
    tx.send({n0}).await.unwrap();
    tx.send({n1}).await.unwrap();
    drop(tx);
    assert_eq!({fn_name}(rx, 200).await, vec![{n0}, {n1}]);
}}
"""
    return _task("p2_tok_pinsel", t, "tokio_async", "E0277", "Pin Sleep future with tokio::pin! before polling &mut in select!", TOKIO_CARGO_TOML, broken, fixed, test)


def fam_tok_stdmtx(t: DomainTheme) -> RustTask:
    fn_name = f"record_{t.item}_guarded"
    w0 = t.words[0]
    n0, n1 = t.nums[0], t.nums[1]
    broken = f"""\
use std::sync::{{Arc, Mutex}};
use tokio::task;

pub async fn {fn_name}(shared: Arc<Mutex<Vec<u64>>>, val: u64) -> usize {{
    task::spawn(async move {{
        let mut guard = shared.lock().unwrap();
        guard.push(val);
        task::yield_now().await;
        guard.len()
    }})
    .await
    .unwrap()
}}
"""
    fixed = f"""\
use std::sync::{{Arc, Mutex}};
use tokio::task;

pub async fn {fn_name}(shared: Arc<Mutex<Vec<u64>>>, val: u64) -> usize {{
    task::spawn(async move {{
        let len = {{
            let mut guard = shared.lock().unwrap();
            guard.push(val);
            guard.len()
        }};
        task::yield_now().await;
        len
    }})
    .await
    .unwrap()
}}
"""
    test = f"""\
use std::sync::{{Arc, Mutex}};
use knurl_task::{fn_name};

#[tokio::test]
async fn test_std_mutex_dropped_before_await() {{
    let _label = "{w0}";
    let shared = Arc::new(Mutex::new(vec![{n0}]));
    let n = {fn_name}(Arc::clone(&shared), {n1}).await;
    assert_eq!(n, 2);
}}
"""
    return _task("p2_tok_stdmtx", t, "tokio_async", "future_not_send", "Drop std::sync::MutexGuard before .await inside tokio::spawn", TOKIO_CARGO_TOML, broken, fixed, test)


def fam_tok_timeout(t: DomainTheme) -> RustTask:
    fn_name = f"collect_{t.item}_ticks"
    n0 = t.nums[0]
    broken = f"""\
use tokio::time::{{Duration, interval, timeout}};

pub async fn {fn_name}(count: usize, step_ms: u64) -> Vec<u64> {{
    let mut ticker = interval(Duration::from_millis(step_ms));
    let mut out = Vec::new();
    let res = timeout(Duration::from_millis(step_ms * (count as u64 + 5)), async move {{
        for i in 0..count {{
            ticker.tick().await;
            out.push({n0} + i as u64);
        }}
    }})
    .await;
    let _ = res;
    out
}}
"""
    fixed = f"""\
use tokio::time::{{Duration, interval, timeout}};

pub async fn {fn_name}(count: usize, step_ms: u64) -> Vec<u64> {{
    let mut ticker = interval(Duration::from_millis(step_ms));
    let mut out = Vec::new();
    let _ = timeout(Duration::from_millis(step_ms * (count as u64 + 5)), async {{
        for i in 0..count {{
            ticker.tick().await;
            out.push({n0} + i as u64);
        }}
    }})
    .await;
    out
}}
"""
    test = f"""\
use knurl_task::{fn_name};

#[tokio::test]
async fn test_timeout_borrow_not_move() {{
    let vals = {fn_name}(3, 2).await;
    assert_eq!(vals, vec![{n0}, {n0 + 1}, {n0 + 2}]);
}}
"""
    return _task("p2_tok_timeout", t, "tokio_async", "E0382", "Borrow accumulator in async block passed to tokio::time::timeout", TOKIO_CARGO_TOML, broken, fixed, test)


# ============================================================================
# SERDE / ERROR / ITERTOOLS CRATES (7 families)
# ============================================================================

def fam_srd_deown(t: DomainTheme) -> RustTask:
    fn_name = f"parse_{t.item}_wrapped"
    w0 = t.words[0]
    n0 = t.nums[0]
    broken = f"""\
use serde::Deserialize;

pub fn {fn_name}<'a, T: Deserialize<'a>>(raw: &str) -> Result<T, serde_json::Error> {{
    let trimmed = raw.trim().to_string();
    serde_json::from_str(&trimmed)
}}
"""
    fixed = f"""\
use serde::de::DeserializeOwned;

pub fn {fn_name}<T: DeserializeOwned>(raw: &str) -> Result<T, serde_json::Error> {{
    let trimmed = raw.trim().to_string();
    serde_json::from_str(&trimmed)
}}
"""
    test = f"""\
use serde::Deserialize;
use knurl_task::{fn_name};

#[derive(Debug, Deserialize, PartialEq)]
struct Sample {{ name: String, val: u64 }}

#[test]
fn test_deserialize_owned() {{
    let got: Sample = {fn_name}(r#"  {{"name":"{w0}","val":{n0}}}  "#).unwrap();
    assert_eq!(got, Sample {{ name: "{w0}".to_string(), val: {n0} }});
}}
"""
    return _task("p2_srd_deown", t, "serde_error_crates", "E0597", "Use DeserializeOwned when deserializing from a local String", SERDE_CARGO_TOML, broken, fixed, test)


def fam_srd_tagenum(t: DomainTheme) -> RustTask:
    enum_name = f"{t.entity}Event"
    w0 = t.words[0]
    n0 = t.nums[0]
    broken = f"""\
use serde::{{Deserialize, Serialize}};

#[derive(Debug, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum {enum_name} {{
    Created {{ {t.field_a}: String, #[serde(default)] {t.metric}: u64 }},
    Closed {{ {t.field_a}: String }},
}}

pub fn roundtrip_{t.item}_event(ev: &{enum_name}) -> Result<{enum_name}, serde_json::Error> {{
    let s = serde_json::to_string(ev)?;
    serde_json::from_str(&s)
}}
"""
    fixed = f"""\
use serde::{{Deserialize, Serialize}};

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum {enum_name} {{
    Created {{ {t.field_a}: String, #[serde(default)] {t.metric}: u64 }},
    Closed {{ {t.field_a}: String }},
}}

pub fn roundtrip_{t.item}_event(ev: &{enum_name}) -> Result<{enum_name}, serde_json::Error> {{
    let s = serde_json::to_string(ev)?;
    serde_json::from_str(&s)
}}
"""
    test = f"""\
use knurl_task::{{{enum_name}, roundtrip_{t.item}_event}};

#[test]
fn test_tagged_enum_serde() {{
    let ev = {enum_name}::Created {{ {t.field_a}: "{w0}".to_string(), {t.metric}: {n0} }};
    assert_eq!(roundtrip_{t.item}_event(&ev).unwrap(), ev);
    let parsed: {enum_name} = serde_json::from_str(r#"{{"kind":"created","{t.field_a}":"{w0}"}}"#).unwrap();
    assert_eq!(parsed, {enum_name}::Created {{ {t.field_a}: "{w0}".to_string(), {t.metric}: 0 }});
}}
"""
    return _task("p2_srd_tagenum", t, "serde_error_crates", "E0277", "Derive Serialize and Deserialize on tagged serde enum", SERDE_CARGO_TOML, broken, fixed, test)


def fam_srd_bstr(t: DomainTheme) -> RustTask:
    struct_name = f"Borrowed{t.entity}"
    w0, w1 = t.words[0], t.words[1]
    n0 = t.nums[0]
    broken = f"""\
use std::borrow::Cow;
use serde::Deserialize;

#[derive(Debug, Deserialize, PartialEq)]
pub struct {struct_name}<'a> {{
    pub {t.field_a}: &'a str,
    pub {t.field_b}: Cow<'a, str>,
    pub {t.metric}: u64,
}}

pub fn decode_{t.item}_borrowed<'a>(input: &'a str) -> Result<{struct_name}<'a>, serde_json::Error> {{
    let owned = input.to_string();
    serde_json::from_str(&owned)
}}
"""
    fixed = f"""\
use std::borrow::Cow;
use serde::Deserialize;

#[derive(Debug, Deserialize, PartialEq)]
pub struct {struct_name}<'a> {{
    pub {t.field_a}: &'a str,
    #[serde(borrow)]
    pub {t.field_b}: Cow<'a, str>,
    pub {t.metric}: u64,
}}

pub fn decode_{t.item}_borrowed<'a>(input: &'a str) -> Result<{struct_name}<'a>, serde_json::Error> {{
    serde_json::from_str(input)
}}
"""
    test = f"""\
use std::borrow::Cow;
use knurl_task::{{{struct_name}, decode_{t.item}_borrowed}};

#[test]
fn test_serde_borrowed_cow() {{
    let raw = r#"{{"{t.field_a}":"{w0}","{t.field_b}":"{w1}","{t.metric}":{n0}}}"#;
    let parsed = decode_{t.item}_borrowed(raw).unwrap();
    assert_eq!(parsed.{t.field_a}, "{w0}");
    assert!(matches!(parsed.{t.field_b}, Cow::Borrowed("{w1}")));
    assert_eq!(parsed.{t.metric}, {n0});
}}
"""
    return _task("p2_srd_bstr", t, "serde_error_crates", "E0515", "Deserialize zero-copy &'a str and #[serde(borrow)] Cow directly from input", SERDE_CARGO_TOML, broken, fixed, test)


def fam_err_dupfrom(t: DomainTheme) -> RustTask:
    err_name = f"{t.entity}Error"
    fn_name = f"parse_{t.item}_pair"
    n0, n1 = t.nums[0], t.nums[1]
    broken = f"""\
use std::num::ParseIntError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum {err_name} {{
    #[error("bad primary {t.metric}: {{0}}")]
    BadPrimary(#[from] ParseIntError),
    #[error("bad fallback {t.metric}: {{0}}")]
    BadFallback(#[from] ParseIntError),
}}

pub fn {fn_name}(a: &str, b: &str) -> Result<(u64, u64), {err_name}> {{
    let x = a.parse::<u64>().map_err({err_name}::BadPrimary)?;
    let y = b.parse::<u64>().map_err({err_name}::BadFallback)?;
    Ok((x, y))
}}
"""
    fixed = f"""\
use std::num::ParseIntError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum {err_name} {{
    #[error("bad primary {t.metric}: {{0}}")]
    BadPrimary(#[source] ParseIntError),
    #[error("bad fallback {t.metric}: {{0}}")]
    BadFallback(#[source] ParseIntError),
}}

pub fn {fn_name}(a: &str, b: &str) -> Result<(u64, u64), {err_name}> {{
    let x = a.parse::<u64>().map_err({err_name}::BadPrimary)?;
    let y = b.parse::<u64>().map_err({err_name}::BadFallback)?;
    Ok((x, y))
}}
"""
    test = f"""\
use knurl_task::{{{err_name}, {fn_name}}};

#[test]
fn test_thiserror_no_dup_from() {{
    assert_eq!({fn_name}("{n0}", "{n1}").unwrap(), ({n0}, {n1}));
    assert!(matches!({fn_name}("bad", "{n1}"), Err({err_name}::BadPrimary(_))));
    assert!(matches!({fn_name}("{n0}", "bad"), Err({err_name}::BadFallback(_))));
}}
"""
    return _task("p2_err_dupfrom", t, "serde_error_crates", "E0119", "Replace duplicate #[from] with #[source] in thiserror enum", ERRORS_CARGO_TOML, broken, fixed, test)


def fam_err_anystat(t: DomainTheme) -> RustTask:
    err_name = f"Borrowed{t.entity}Err"
    fn_name = f"validate_{t.item}_slice"
    w0 = t.words[0]
    broken = f"""\
use std::fmt;
use anyhow::Result;

#[derive(Debug)]
pub struct {err_name}<'a>(pub &'a str);

impl fmt::Display for {err_name}<'_> {{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {{
        write!(f, "invalid {t.item}: {{}}", self.0)
    }}
}}

impl std::error::Error for {err_name}<'_> {{}}

fn check_inner(s: &str) -> std::result::Result<usize, {err_name}<'_>> {{
    if s.is_empty() {{
        Err({err_name}(s))
    }} else {{
        Ok(s.len())
    }}
}}

pub fn {fn_name}(input: &str) -> Result<usize> {{
    let n = check_inner(input)?;
    Ok(n)
}}
"""
    fixed = f"""\
use std::fmt;
use anyhow::{{anyhow, Result}};

#[derive(Debug)]
pub struct {err_name}<'a>(pub &'a str);

impl fmt::Display for {err_name}<'_> {{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {{
        write!(f, "invalid {t.item}: {{}}", self.0)
    }}
}}

impl std::error::Error for {err_name}<'_> {{}}

fn check_inner(s: &str) -> std::result::Result<usize, {err_name}<'_>> {{
    if s.is_empty() {{
        Err({err_name}(s))
    }} else {{
        Ok(s.len())
    }}
}}

pub fn {fn_name}(input: &str) -> Result<usize> {{
    let n = check_inner(input).map_err(|e| anyhow!("{{e}}"))?;
    Ok(n)
}}
"""
    test = f"""\
use knurl_task::{fn_name};

#[test]
fn test_anyhow_non_static_error() {{
    assert_eq!({fn_name}("{w0}").unwrap(), {len(w0)});
    assert!({fn_name}("").is_err());
}}
"""
    return _task("p2_err_anystat", t, "serde_error_crates", "E0521", "Convert non-'static error to anyhow::Error via map_err", ERRORS_CARGO_TOML, broken, fixed, test)


def fam_err_ctx(t: DomainTheme) -> RustTask:
    fn_name = f"load_{t.item}_threshold"
    w0 = t.words[0]
    n0 = t.nums[0]
    broken = f"""\
use anyhow::Result;

pub fn {fn_name}(raw: &str, label: &str) -> Result<u64> {{
    let val = raw
        .trim()
        .parse::<u64>()
        .with_context(|| format!("failed parsing {t.metric} for {{label}}"))?;
    if val == 0 {{
        anyhow::bail!("{t.metric} for {{label}} must be > 0");
    }}
    Ok(val)
}}
"""
    fixed = f"""\
use anyhow::{{Context, Result}};

pub fn {fn_name}(raw: &str, label: &str) -> Result<u64> {{
    let val = raw
        .trim()
        .parse::<u64>()
        .with_context(|| format!("failed parsing {t.metric} for {{label}}"))?;
    if val == 0 {{
        anyhow::bail!("{t.metric} for {{label}} must be > 0");
    }}
    Ok(val)
}}
"""
    test = f"""\
use knurl_task::{fn_name};

#[test]
fn test_anyhow_context_trait() {{
    assert_eq!({fn_name}(" {n0} ", "{w0}").unwrap(), {n0});
    let err = {fn_name}("nope", "{w0}").unwrap_err().to_string();
    assert!(err.contains("{w0}"));
}}
"""
    return _task("p2_err_ctx", t, "serde_error_crates", "E0599", "Import anyhow::Context trait for with_context", ERRORS_CARGO_TOML, broken, fixed, test)


def fam_it_chunkwin(t: DomainTheme) -> RustTask:
    fn_name = f"summarize_{t.item}_runs"
    w0, w1 = t.words[0], t.words[1]
    n0, n1, n2 = t.nums[0], t.nums[1], t.nums[2]
    broken = f"""\
use itertools::Itertools;

pub fn {fn_name}(entries: &[(&str, u64)]) -> Vec<(String, u64)> {{
    let grouped = entries.iter().chunk_by(|(k, _)| *k);
    grouped
        .into_iter()
        .map(|(k, group)| (k.to_string(), group.map(|(_, v)| *v).sum()))
        .collect()
}}

pub fn max_{t.item}_delta(values: &[u64]) -> u64 {{
    values
        .iter()
        .tuple_windows()
        .map(|(a, b)| b.abs_diff(a))
        .max()
        .unwrap_or(0)
}}
"""
    fixed = f"""\
use itertools::Itertools;

pub fn {fn_name}(entries: &[(&str, u64)]) -> Vec<(String, u64)> {{
    let grouped = entries.iter().chunk_by(|(k, _)| *k);
    grouped
        .into_iter()
        .map(|(k, group)| (k.to_string(), group.map(|(_, v)| *v).sum()))
        .collect()
}}

pub fn max_{t.item}_delta(values: &[u64]) -> u64 {{
    values
        .iter()
        .copied()
        .tuple_windows()
        .map(|(a, b)| b.abs_diff(a))
        .max()
        .unwrap_or(0)
}}
"""
    test = f"""\
use knurl_task::{{{fn_name}, max_{t.item}_delta}};

#[test]
fn test_itertools_chunk_and_windows() {{
    let rows = [("{w0}", {n0}), ("{w0}", {n1}), ("{w1}", {n2})];
    assert_eq!({fn_name}(&rows), vec![("{w0}".to_string(), {n0 + n1}), ("{w1}".to_string(), {n2})]);
    assert_eq!(max_{t.item}_delta(&[{n0}, {n2}, {n1}]), {abs(n2 - n0)});
}}
"""
    return _task("p2_it_chunkwin", t, "serde_error_crates", "E0308", "Use .copied() before tuple_windows so abs_diff receives u64", ITERTOOLS_CARGO_TOML, broken, fixed, test)


FAMILIES: list[Callable[[DomainTheme], RustTask]] = [
    # 10 hard_rust_patterns
    fam_hrd_recasync,
    fam_hrd_objsafe,
    fam_hrd_hrtb,
    fam_hrd_outlives,
    fam_hrd_memtake,
    fam_hrd_refcell,
    fam_hrd_closure,
    fam_hrd_entrymut,
    fam_hrd_cowret,
    fam_hrd_mutvar,
    # 7 tokio_async
    fam_tok_mpsc,
    fam_tok_oneshot,
    fam_tok_joinset,
    fam_tok_watch,
    fam_tok_pinsel,
    fam_tok_stdmtx,
    fam_tok_timeout,
    # 7 serde_error_crates
    fam_srd_deown,
    fam_srd_tagenum,
    fam_srd_bstr,
    fam_err_dupfrom,
    fam_err_anystat,
    fam_err_ctx,
    fam_it_chunkwin,
]


def build_v2_hard_tasks() -> list[RustTask]:
    tasks: list[RustTask] = []
    for fn in FAMILIES:
        for theme in DOMAIN_THEMES:
            tasks.append(fn(theme))
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate & verify 480 new hard/tokio/serde v2 training tasks.")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data" / "raw" / "parametric_train_v2_hard.jsonl")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET_DIR)
    parser.add_argument("--sample-per-family", type=int, default=0, help="If >0, verify only N themes per family.")
    args = parser.parse_args()

    if args.sample_per_family > 0:
        tasks = [fn(t) for fn in FAMILIES for t in DOMAIN_THEMES[: args.sample_per_family]]
    else:
        tasks = build_v2_hard_tasks()

    t0 = time.perf_counter()
    print(f"[v2_hard] Verifying {len(tasks)} tasks across {len(FAMILIES)} families ({args.workers} workers)...", flush=True)

    def _progress(done: int, total: int, ok: bool, task: RustTask, msg: str) -> None:
        if not ok or done % 60 == 0 or done == total:
            status = "OK" if ok else "FAIL"
            print(f"  [{done:03d}/{total:03d}] {status} {task.task_id} ({task.category}) {msg[:100]}", flush=True)

    verified, failures = verify_tasks_parallel(
        tasks,
        base_target_dir=args.target_dir,
        num_workers=args.workers,
        require_error_code=False,
        run_clippy=True,
        progress_cb=_progress,
    )

    clean: list[RustTask] = []
    seen: set[str] = set()
    for t in verified:
        if _is_syntax_err(t.compiler_error):
            failures.append(f"{t.task_id}: syntax error rejected")
            continue
        t.error_code = _extract_code(t.compiler_error, t.error_code)
        h = hashlib.sha256(t.broken_code.encode("utf-8")).hexdigest()
        if h not in seen:
            seen.add(h)
            clean.append(t)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for t in clean:
            f.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")

    dt = time.perf_counter() - t0
    cats = Counter(t.category for t in clean)
    print(f"\n[v2_hard] Wrote {len(clean)}/{len(tasks)} verified tasks -> {args.output} in {dt:.1f}s (failures={len(failures)})")
    print(f"[v2_hard] Categories: {dict(cats)}")
    if failures:
        print(f"[v2_hard] First 20 failures:", file=sys.stderr)
        for fl in failures[:20]:
            print(f"  - {fl}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
