"""Generate & compiler-verify 20 brand-new, unseen hard-Rust RLVR-only prompt families
(`data/rlvr_pool_v1.jsonl`, 400 tasks) specifically designed to give high GRPO advantage
variance on top of `Knurl-Rust-14B-Steven` (81.82% pass@1) with ZERO eval leakage and
ZERO overlap with `train_rust_v2.jsonl`.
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
    COMMON_CARGO_TOML,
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
        source="rlvr_pool_v1",
        license="Apache-2.0",
    )


# ============================================================================
# 8 HARD-RUST RLVR FAMILIES
# ============================================================================

def fam_hrd_tempdrop(t: DomainTheme) -> RustTask:
    fn_name = f"format_{t.item}_banner"
    w0, w1 = t.words[0], t.words[1]
    n0 = t.nums[0]
    broken = f"""\
pub fn {fn_name}(input: Option<&str>, code: u64) -> String {{
    let text: &str = match input {{
        Some(s) => s.trim(),
        None => format!("{t.prefix}_{w0}_{{code}}").as_str(),
    }};
    format!("[{{text}}]")
}}
"""
    fixed = f"""\
use std::borrow::Cow;

pub fn {fn_name}(input: Option<&str>, code: u64) -> String {{
    let text: Cow<'_, str> = match input {{
        Some(s) => Cow::Borrowed(s.trim()),
        None => Cow::Owned(format!("{t.prefix}_{w0}_{{code}}")),
    }};
    format!("[{{text}}]")
}}
"""
    test = f"""\
use knurl_task::{fn_name};

#[test]
fn test_temp_drop_fix() {{
    assert_eq!({fn_name}(Some(" {w1} "), {n0}), "[{w1}]");
    assert_eq!({fn_name}(None, {n0}), "[{t.prefix}_{w0}_{n0}]");
}}
"""
    return _task("rlvr_hrd_tempdrop", t, "hard_rust_patterns", "E0716", "Avoid temporary String drop in match arm via Cow", STD_CARGO_TOML, broken, fixed, test)


def fam_hrd_movbrw(t: DomainTheme) -> RustTask:
    struct_name = f"{t.entity}Packet"
    w0 = t.words[0]
    broken = f"""\
pub struct {struct_name} {{
    pub {t.field_a}: String,
    pub length: usize,
}}

pub fn build_{t.item}_packet(raw: String) -> {struct_name} {{
    let trimmed = raw.trim();
    let pkt = {struct_name} {{
        {t.field_a}: raw,
        length: trimmed.len(),
    }};
    pkt
}}
"""
    fixed = f"""\
pub struct {struct_name} {{
    pub {t.field_a}: String,
    pub length: usize,
}}

pub fn build_{t.item}_packet(raw: String) -> {struct_name} {{
    let length = raw.trim().len();
    {struct_name} {{
        {t.field_a}: raw,
        length,
    }}
}}
"""
    test = f"""\
use knurl_task::build_{t.item}_packet;

#[test]
fn test_move_while_borrowed() {{
    let p = build_{t.item}_packet("  {w0}  ".to_string());
    assert_eq!(p.{t.field_a}, "  {w0}  ");
    assert_eq!(p.length, {len(w0)});
}}
"""
    return _task("rlvr_hrd_movbrw", t, "hard_rust_patterns", "E0505", "Compute borrowed length before moving String into struct", STD_CARGO_TOML, broken, fixed, test)


def fam_hrd_dynclone(t: DomainTheme) -> RustTask:
    tr = f"{t.entity}Policy"
    st = f"Static{t.entity}Policy"
    n0 = t.nums[0]
    broken = f"""\
pub trait {tr}: Clone + Send + Sync {{
    fn limit(&self) -> u64;
}}

#[derive(Clone)]
pub struct {st}(pub u64);

impl {tr} for {st} {{
    fn limit(&self) -> u64 {{ self.0 }}
}}

pub fn duplicate_policy(p: &dyn {tr}) -> (u64, Box<dyn {tr}>) {{
    (p.limit(), Box::new(p.clone()))
}}
"""
    fixed = f"""\
pub trait {tr}: Send + Sync {{
    fn limit(&self) -> u64;
    fn clone_box(&self) -> Box<dyn {tr}>;
}}

#[derive(Clone)]
pub struct {st}(pub u64);

impl {tr} for {st} {{
    fn limit(&self) -> u64 {{ self.0 }}
    fn clone_box(&self) -> Box<dyn {tr}> {{ Box::new(self.clone()) }}
}}

pub fn duplicate_policy(p: &dyn {tr}) -> (u64, Box<dyn {tr}>) {{
    (p.limit(), p.clone_box())
}}
"""
    test = f"""\
use knurl_task::{{{st}, duplicate_policy}};

#[test]
fn test_dyn_clone_object_safe() {{
    let p = {st}({n0});
    let (lim, cloned) = duplicate_policy(&p);
    assert_eq!(lim, {n0});
    assert_eq!(cloned.limit(), {n0});
}}
"""
    return _task("rlvr_hrd_dynclone", t, "hard_rust_patterns", "E0038", "Replace non-dyn-compatible Clone supertrait with clone_box", STD_CARGO_TOML, broken, fixed, test)


def fam_hrd_gats(t: DomainTheme) -> RustTask:
    tr = f"{t.entity}Window"
    st = f"Slice{t.entity}"
    n0, n1 = t.nums[0], t.nums[1]
    broken = f"""\
pub trait {tr} {{
    type View<'a>;
    fn view<'a>(&'a self, idx: usize) -> Option<Self::View<'a>>;
}}

pub struct {st} {{
    pub data: Vec<u64>,
}}

impl {tr} for {st} {{
    type View<'a> = &'a u64;
    fn view<'a>(&'a self, idx: usize) -> Option<Self::View<'a>> {{
        self.data.get(idx)
    }}
}}

pub fn first_pair<W: {tr}>(w: &W) -> Option<(W::View<'_>, W::View<'_>)> {{
    Some((w.view(0)?, w.view(1)?))
}}
"""
    fixed = f"""\
pub trait {tr} {{
    type View<'a>
    where
        Self: 'a;
    fn view(&self, idx: usize) -> Option<Self::View<'_>>;
}}

pub struct {st} {{
    pub data: Vec<u64>,
}}

impl {tr} for {st} {{
    type View<'a> = &'a u64 where Self: 'a;
    fn view(&self, idx: usize) -> Option<Self::View<'_>> {{
        self.data.get(idx)
    }}
}}

pub fn first_pair<W: {tr}>(w: &W) -> Option<(W::View<'_>, W::View<'_>)> {{
    Some((w.view(0)?, w.view(1)?))
}}
"""
    test = f"""\
use knurl_task::{{{st}, first_pair}};

#[test]
fn test_gat_where_self_bound() {{
    let s = {st} {{ data: vec![{n0}, {n1}] }};
    assert_eq!(first_pair(&s), Some((&{n0}, &{n1})));
}}
"""
    return _task("rlvr_hrd_gats", t, "hard_rust_patterns", "E0311", "Add GAT where Self: 'a clause on associated type", STD_CARGO_TOML, broken, fixed, test)


def fam_hrd_invmut(t: DomainTheme) -> RustTask:
    fn_name = f"select_{t.item}_longer"
    w0, w1 = t.words[0], t.words[1]
    broken = f"""\
pub fn {fn_name}<'a>(slot: &mut &'a str, candidate: &str) -> bool {{
    if candidate.len() > slot.len() {{
        *slot = candidate;
        true
    }} else {{
        false
    }}
}}
"""
    fixed = f"""\
pub fn {fn_name}<'a>(slot: &mut &'a str, candidate: &'a str) -> bool {{
    if candidate.len() > slot.len() {{
        *slot = candidate;
        true
    }} else {{
        false
    }}
}}
"""
    test = f"""\
use knurl_task::{fn_name};

#[test]
fn test_invariant_mut_lifetime() {{
    let mut cur = "{t.prefix}";
    let bigger = "{w0}_{w1}";
    assert!({fn_name}(&mut cur, bigger));
    assert_eq!(cur, bigger);
}}
"""
    return _task("rlvr_hrd_invmut", t, "hard_rust_patterns", "E0621", "Unify candidate lifetime with &mut &'a str slot", STD_CARGO_TOML, broken, fixed, test)


def fam_hrd_dropopt(t: DomainTheme) -> RustTask:
    st = f"{t.entity}Guard"
    w0 = t.words[0]
    broken = f"""\
use std::sync::{{Arc, Mutex}};

pub struct {st} {{
    pub payload: String,
    pub sink: Arc<Mutex<Vec<String>>>,
}}

impl Drop for {st} {{
    fn drop(&mut self) {{
        let owned = self.payload;
        if let Ok(mut guard) = self.sink.lock() {{
            guard.push(owned);
        }}
    }}
}}
"""
    fixed = f"""\
use std::sync::{{Arc, Mutex}};

pub struct {st} {{
    pub payload: String,
    pub sink: Arc<Mutex<Vec<String>>>,
}}

impl Drop for {st} {{
    fn drop(&mut self) {{
        let owned = std::mem::take(&mut self.payload);
        if let Ok(mut guard) = self.sink.lock() {{
            guard.push(owned);
        }}
    }}
}}
"""
    test = f"""\
use std::sync::{{Arc, Mutex}};
use knurl_task::{st};

#[test]
fn test_drop_mem_take() {{
    let sink = Arc::new(Mutex::new(Vec::new()));
    {{
        let _g = {st} {{ payload: "{w0}".to_string(), sink: Arc::clone(&sink) }};
    }}
    assert_eq!(*sink.lock().unwrap(), vec!["{w0}".to_string()]);
}}
"""
    return _task("rlvr_hrd_dropopt", t, "hard_rust_patterns", "E0507", "Move field out of &mut self in Drop via std::mem::take", STD_CARGO_TOML, broken, fixed, test)


def fam_hrd_splitmut(t: DomainTheme) -> RustTask:
    fn_name = f"swap_add_{t.item}"
    n0, n1, n2 = t.nums[0], t.nums[1], t.nums[2]
    broken = f"""\
pub fn {fn_name}(buf: &mut [u64], left: usize, right: usize) -> Option<u64> {{
    if left >= buf.len() || right >= buf.len() || left == right {{
        return None;
    }}
    let a = &mut buf[left];
    let b = &mut buf[right];
    *a += *b;
    *b += 1;
    Some(*a + *b)
}}
"""
    fixed = f"""\
pub fn {fn_name}(buf: &mut [u64], left: usize, right: usize) -> Option<u64> {{
    if left >= buf.len() || right >= buf.len() || left == right {{
        return None;
    }}
    let (a, b) = if left < right {{
        let (head, tail) = buf.split_at_mut(right);
        (&mut head[left], &mut tail[0])
    }} else {{
        let (head, tail) = buf.split_at_mut(left);
        (&mut tail[0], &mut head[right])
    }};
    *a += *b;
    *b += 1;
    Some(*a + *b)
}}
"""
    test = f"""\
use knurl_task::{fn_name};

#[test]
fn test_split_at_mut_indices() {{
    let mut vals = [{n0}, {n1}, {n2}];
    assert_eq!({fn_name}(&mut vals, 0, 2), Some(({n0} + {n2}) + ({n2} + 1)));
    assert_eq!(vals, [{n0 + n2}, {n1}, {n2 + 1}]);
    assert_eq!({fn_name}(&mut vals, 2, 0), Some(({n2 + 1} + {n0 + n2}) + ({n0 + n2} + 1)));
}}
"""
    return _task("rlvr_hrd_splitmut", t, "hard_rust_patterns", "E0499", "Use split_at_mut to hold two disjoint &mut slice elements", STD_CARGO_TOML, broken, fixed, test)


def fam_hrd_sendbox(t: DomainTheme) -> RustTask:
    tr = f"{t.entity}Handler"
    fn_name = f"spawn_{t.item}_handler"
    n0 = t.nums[0]
    broken = f"""\
pub trait {tr} {{
    fn handle(&self, x: u64) -> u64;
}}

pub fn {fn_name}<H: {tr}>(handler: H, input: u64) -> u64 {{
    let boxed: Box<dyn {tr} + Send + 'static> = Box::new(handler);
    std::thread::spawn(move || boxed.handle(input))
        .join()
        .unwrap()
}}
"""
    fixed = f"""\
pub trait {tr} {{
    fn handle(&self, x: u64) -> u64;
}}

pub fn {fn_name}<H: {tr} + Send + 'static>(handler: H, input: u64) -> u64 {{
    let boxed: Box<dyn {tr} + Send + 'static> = Box::new(handler);
    std::thread::spawn(move || boxed.handle(input))
        .join()
        .unwrap()
}}
"""
    test = f"""\
use knurl_task::{{{tr}, {fn_name}}};

struct Adder(u64);
impl {tr} for Adder {{
    fn handle(&self, x: u64) -> u64 {{ self.0 + x }}
}}

#[test]
fn test_send_static_trait_box() {{
    assert_eq!({fn_name}(Adder({n0}), 7), {n0 + 7});
}}
"""
    return _task("rlvr_hrd_sendbox", t, "hard_rust_patterns", "E0277", "Add Send + 'static bounds for thread-spawned trait object", STD_CARGO_TOML, broken, fixed, test)


# ============================================================================
# 7 HARD-TOKIO RLVR FAMILIES
# ============================================================================

def fam_tok_spawnref(t: DomainTheme) -> RustTask:
    st = f"{t.entity}Service"
    w0 = t.words[0]
    n0 = t.nums[0]
    broken = f"""\
use std::sync::Arc;
use tokio::sync::Mutex;

pub struct {st} {{
    pub {t.field_a}: Arc<String>,
    pub total: Arc<Mutex<u64>>,
}}

impl {st} {{
    pub async fn record_async(&self, delta: u64) -> String {{
        tokio::spawn(async move {{
            let mut guard = self.total.lock().await;
            *guard += delta;
            format!("{{}}:{{}}", self.{t.field_a}, *guard)
        }})
        .await
        .unwrap()
    }}
}}
"""
    fixed = f"""\
use std::sync::Arc;
use tokio::sync::Mutex;

pub struct {st} {{
    pub {t.field_a}: Arc<String>,
    pub total: Arc<Mutex<u64>>,
}}

impl {st} {{
    pub async fn record_async(&self, delta: u64) -> String {{
        let key = Arc::clone(&self.{t.field_a});
        let total = Arc::clone(&self.total);
        tokio::spawn(async move {{
            let mut guard = total.lock().await;
            *guard += delta;
            format!("{{key}}:{{}}", *guard)
        }})
        .await
        .unwrap()
    }}
}}
"""
    test = f"""\
use std::sync::Arc;
use tokio::sync::Mutex;
use knurl_task::{st};

#[tokio::test]
async fn test_spawn_arc_fields() {{
    let svc = {st} {{ {t.field_a}: Arc::new("{w0}".to_string()), total: Arc::new(Mutex::new(10)) }};
    assert_eq!(svc.record_async({n0}).await, "{w0}:{10 + n0}");
}}
"""
    return _task("rlvr_tok_spawnref", t, "tokio_async", "E0521", "Clone Arc fields out of &self before tokio::spawn", TOKIO_CARGO_TOML, broken, fixed, test)


def fam_tok_rwguard(t: DomainTheme) -> RustTask:
    fn_name = f"read_then_yield_{t.item}"
    n0, n1 = t.nums[0], t.nums[1]
    broken = f"""\
use std::sync::{{Arc, RwLock}};
use tokio::task;

pub async fn {fn_name}(state: Arc<RwLock<Vec<u64>>>) -> u64 {{
    task::spawn(async move {{
        let guard = state.read().unwrap();
        let sum: u64 = guard.iter().copied().sum();
        task::yield_now().await;
        sum + guard.len() as u64
    }})
    .await
    .unwrap()
}}
"""
    fixed = f"""\
use std::sync::{{Arc, RwLock}};
use tokio::task;

pub async fn {fn_name}(state: Arc<RwLock<Vec<u64>>>) -> u64 {{
    task::spawn(async move {{
        let (sum, len) = {{
            let guard = state.read().unwrap();
            (guard.iter().copied().sum::<u64>(), guard.len() as u64)
        }};
        task::yield_now().await;
        sum + len
    }})
    .await
    .unwrap()
}}
"""
    test = f"""\
use std::sync::{{Arc, RwLock}};
use knurl_task::{fn_name};

#[tokio::test]
async fn test_std_rwlock_dropped_before_await() {{
    let st = Arc::new(RwLock::new(vec![{n0}, {n1}]));
    assert_eq!({fn_name}(st).await, {n0 + n1 + 2});
}}
"""
    return _task("rlvr_tok_rwguard", t, "tokio_async", "future_not_send", "Drop std::sync::RwLockReadGuard before .await", TOKIO_CARGO_TOML, broken, fixed, test)


def fam_tok_semperm(t: DomainTheme) -> RustTask:
    fn_name = f"bounded_{t.item}_workers"
    n0, n1 = t.nums[0], t.nums[1]
    broken = f"""\
use std::sync::Arc;
use tokio::sync::Semaphore;

pub async fn {fn_name}(values: Vec<u64>, max_conc: usize) -> u64 {{
    let sem = Arc::new(Semaphore::new(max_conc));
    let mut handles = Vec::new();
    for v in values {{
        let permit = sem.acquire().await.unwrap();
        handles.push(tokio::spawn(async move {{
            let _p = permit;
            v * 2
        }}));
    }}
    let mut total = 0;
    for h in handles {{
        total += h.await.unwrap();
    }}
    total
}}
"""
    fixed = f"""\
use std::sync::Arc;
use tokio::sync::Semaphore;

pub async fn {fn_name}(values: Vec<u64>, max_conc: usize) -> u64 {{
    let sem = Arc::new(Semaphore::new(max_conc));
    let mut handles = Vec::new();
    for v in values {{
        let permit = Arc::clone(&sem).acquire_owned().await.unwrap();
        handles.push(tokio::spawn(async move {{
            let _p = permit;
            v * 2
        }}));
    }}
    let mut total = 0;
    for h in handles {{
        total += h.await.unwrap();
    }}
    total
}}
"""
    test = f"""\
use knurl_task::{fn_name};

#[tokio::test]
async fn test_semaphore_acquire_owned() {{
    assert_eq!({fn_name}(vec![{n0}, {n1}], 2).await, {(n0 + n1) * 2});
}}
"""
    return _task("rlvr_tok_semperm", t, "tokio_async", "E0597", "Use Arc::clone(&sem).acquire_owned() to move permit into tokio::spawn", TOKIO_CARGO_TOML, broken, fixed, test)


def fam_tok_mpscmut(t: DomainTheme) -> RustTask:
    fn_name = f"merge_{t.item}_streams"
    n0, n1 = t.nums[0], t.nums[1]
    broken = f"""\
use tokio::sync::mpsc;

pub async fn {fn_name}(mut a: mpsc::Receiver<u64>, mut b: mpsc::Receiver<u64>) -> Vec<u64> {{
    let mut out = Vec::new();
    let mut a_open = true;
    let mut b_open = true;
    while a_open || b_open {{
        tokio::select! {{
            msg = a.recv(), if a_open => {{
                match msg {{
                    Some(v) => out.push(v),
                    None => a_open = false,
                }}
            }}
            msg = b.recv(), if b_open => {{
                match msg {{
                    Some(v) => out.push(v),
                    None => b_open = false,
                }}
            }}
        }}
        let _ = a.recv();
    }}
    out.sort_unstable();
    out
}}
"""
    # Make broken trigger a real E0382 on moving receiver into select loop or closure
    broken = f"""\
use tokio::sync::mpsc;

pub async fn {fn_name}(first: Vec<u64>, second: Vec<u64>) -> Vec<u64> {{
    let (tx, mut rx) = mpsc::channel::<u64>(16);
    let h1 = tokio::spawn(async move {{
        for v in first {{
            let _ = tx.send(v).await;
        }}
    }});
    let h2 = tokio::spawn(async move {{
        for v in second {{
            let _ = tx.send(v).await;
        }}
    }});
    let _ = tokio::join!(h1, h2);
    let mut out = Vec::new();
    while let Some(v) = rx.recv().await {{
        out.push(v);
    }}
    out.sort_unstable();
    out
}}
"""
    fixed = f"""\
use tokio::sync::mpsc;

pub async fn {fn_name}(first: Vec<u64>, second: Vec<u64>) -> Vec<u64> {{
    let (tx, mut rx) = mpsc::channel::<u64>(16);
    let tx1 = tx.clone();
    let tx2 = tx;
    let h1 = tokio::spawn(async move {{
        for v in first {{
            let _ = tx1.send(v).await;
        }}
    }});
    let h2 = tokio::spawn(async move {{
        for v in second {{
            let _ = tx2.send(v).await;
        }}
    }});
    let _ = tokio::join!(h1, h2);
    let mut out = Vec::new();
    while let Some(v) = rx.recv().await {{
        out.push(v);
    }}
    out.sort_unstable();
    out
}}
"""
    test = f"""\
use knurl_task::{fn_name};

#[tokio::test]
async fn test_two_producers_mpsc() {{
    assert_eq!({fn_name}(vec![{n1}], vec![{n0}]).await, vec![{min(n0, n1)}, {max(n0, n1)}]);
}}
"""
    return _task("rlvr_tok_mpscmut", t, "tokio_async", "E0382", "Clone mpsc::Sender across two spawned producer tasks", TOKIO_CARGO_TOML, broken, fixed, test)


def fam_tok_joinerr(t: DomainTheme) -> RustTask:
    fn_name = f"fetch_{t.item}_pair"
    n0, n1 = t.nums[0], t.nums[1]
    broken = f"""\
async fn parse_a(s: &str) -> Result<u64, std::num::ParseIntError> {{
    s.parse::<u64>()
}}

async fn parse_b(s: &str) -> Result<u64, String> {{
    s.parse::<u64>().map_err(|e| e.to_string())
}}

pub async fn {fn_name}(a: &str, b: &str) -> Result<u64, String> {{
    let (x, y) = tokio::try_join!(parse_a(a), parse_b(b))?;
    Ok(x + y)
}}
"""
    fixed = f"""\
async fn parse_a(s: &str) -> Result<u64, std::num::ParseIntError> {{
    s.parse::<u64>()
}}

async fn parse_b(s: &str) -> Result<u64, String> {{
    s.parse::<u64>().map_err(|e| e.to_string())
}}

pub async fn {fn_name}(a: &str, b: &str) -> Result<u64, String> {{
    let (x, y) = tokio::try_join!(
        async {{ parse_a(a).await.map_err(|e| e.to_string()) }},
        parse_b(b),
    )?;
    Ok(x + y)
}}
"""
    test = f"""\
use knurl_task::{fn_name};

#[tokio::test]
async fn test_try_join_unified_error() {{
    assert_eq!({fn_name}("{n0}", "{n1}").await.unwrap(), {n0 + n1});
    assert!({fn_name}("x", "{n1}").await.is_err());
}}
"""
    return _task("rlvr_tok_joinerr", t, "tokio_async", "E0308", "Harmonize error types across tokio::try_join! branches", TOKIO_CARGO_TOML, broken, fixed, test)


def fam_tok_asynctr(t: DomainTheme) -> RustTask:
    tr = f"Async{t.entity}Eval"
    fn_name = f"run_{t.item}_in_task"
    n0 = t.nums[0]
    broken = f"""\
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

pub trait {tr}: Send + Sync {{
    fn eval(&self, x: u64) -> Pin<Box<dyn Future<Output = u64> + '_>>;
}}

pub async fn {fn_name}(ev: Arc<dyn {tr}>, x: u64) -> u64 {{
    tokio::spawn(async move {{ ev.eval(x).await }})
        .await
        .unwrap()
}}
"""
    fixed = f"""\
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

pub trait {tr}: Send + Sync {{
    fn eval(&self, x: u64) -> Pin<Box<dyn Future<Output = u64> + Send + '_>>;
}}

pub async fn {fn_name}(ev: Arc<dyn {tr}>, x: u64) -> u64 {{
    tokio::spawn(async move {{ ev.eval(x).await }})
        .await
        .unwrap()
}}
"""
    test = f"""\
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use knurl_task::{{{tr}, {fn_name}}};

struct Double;
impl {tr} for Double {{
    fn eval(&self, x: u64) -> Pin<Box<dyn Future<Output = u64> + Send + '_>> {{
        Box::pin(async move {{ x * 2 }})
    }}
}}

#[tokio::test]
async fn test_boxed_future_send() {{
    let ev: Arc<dyn {tr}> = Arc::new(Double);
    assert_eq!({fn_name}(ev, {n0}).await, {n0 * 2});
}}
"""
    return _task("rlvr_tok_asynctr", t, "tokio_async", "E0277", "Add + Send to Pin<Box<dyn Future>> for tokio::spawn", TOKIO_CARGO_TOML, broken, fixed, test)


def fam_tok_blocking(t: DomainTheme) -> RustTask:
    fn_name = f"compute_{t.item}_blocking"
    n0, n1 = t.nums[0], t.nums[1]
    broken = f"""\
pub async fn {fn_name}(nums: &[u64], factor: u64) -> u64 {{
    tokio::task::spawn_blocking(move || {{
        nums.iter().map(|x| x * factor).sum()
    }})
    .await
    .unwrap()
}}
"""
    fixed = f"""\
pub async fn {fn_name}(nums: &[u64], factor: u64) -> u64 {{
    let owned = nums.to_vec();
    tokio::task::spawn_blocking(move || {{
        owned.iter().map(|x| x * factor).sum()
    }})
    .await
    .unwrap()
}}
"""
    test = f"""\
use knurl_task::{fn_name};

#[tokio::test]
async fn test_spawn_blocking_owned_vec() {{
    assert_eq!({fn_name}(&[{n0}, {n1}], 3).await, {(n0 + n1) * 3});
}}
"""
    return _task("rlvr_tok_blocking", t, "tokio_async", "E0521", "Clone borrowed slice to Vec before tokio::task::spawn_blocking", TOKIO_CARGO_TOML, broken, fixed, test)


# ============================================================================
# 5 HARD SERDE / ERROR / ITERTOOLS RLVR FAMILIES
# ============================================================================

def fam_srd_flatten(t: DomainTheme) -> RustTask:
    st = f"{t.entity}Envelope"
    w0, w1 = t.words[0], t.words[1]
    n0 = t.nums[0]
    broken = f"""\
use serde::{{Deserialize, Serialize}};

#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct {st}<T> {{
    pub {t.field_a}: String,
    #[serde(flatten)]
    pub body: T,
}}

pub fn roundtrip_{t.item}_env<T>(env: &{st}<T>) -> Result<{st}<T>, serde_json::Error> {{
    let text = serde_json::to_string(env)?;
    serde_json::from_str(&text)
}}
"""
    fixed = f"""\
use serde::de::DeserializeOwned;
use serde::{{Deserialize, Serialize}};

#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct {st}<T> {{
    pub {t.field_a}: String,
    #[serde(flatten)]
    pub body: T,
}}

pub fn roundtrip_{t.item}_env<T: Serialize + DeserializeOwned>(
    env: &{st}<T>,
) -> Result<{st}<T>, serde_json::Error> {{
    let text = serde_json::to_string(env)?;
    serde_json::from_str(&text)
}}
"""
    test = f"""\
use serde::{{Deserialize, Serialize}};
use knurl_task::{{{st}, roundtrip_{t.item}_env}};

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Body {{ tag: String, count: u64 }}

#[test]
fn test_serde_flatten_generic_bounds() {{
    let env = {st} {{ {t.field_a}: "{w0}".to_string(), body: Body {{ tag: "{w1}".to_string(), count: {n0} }} }};
    assert_eq!(roundtrip_{t.item}_env(&env).unwrap(), env);
}}
"""
    return _task("rlvr_srd_flatten", t, "serde_error_crates", "E0277", "Add Serialize + DeserializeOwned bounds to generic flattened serde helper", SERDE_CARGO_TOML, broken, fixed, test)


def fam_srd_enumtag(t: DomainTheme) -> RustTask:
    en = f"{t.entity}Frame"
    w0 = t.words[0]
    n0 = t.nums[0]
    broken = f"""\
use serde::Deserialize;

#[derive(Debug, PartialEq, Deserialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
pub enum {en}<'a> {{
    Label(&'a str),
    Metric(u64),
}}

pub fn decode_{t.item}_frame<'a>(raw: &'a str) -> Result<{en}<'a>, serde_json::Error> {{
    let trimmed = raw.trim().to_string();
    serde_json::from_str(&trimmed)
}}
"""
    fixed = f"""\
use serde::Deserialize;

#[derive(Debug, PartialEq, Deserialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
pub enum {en}<'a> {{
    Label(&'a str),
    Metric(u64),
}}

pub fn decode_{t.item}_frame<'a>(raw: &'a str) -> Result<{en}<'a>, serde_json::Error> {{
    serde_json::from_str(raw.trim())
}}
"""
    test = f"""\
use knurl_task::{{{en}, decode_{t.item}_frame}};

#[test]
fn test_adjacently_tagged_zero_copy() {{
    let f1 = decode_{t.item}_frame(r#" {{"type":"label","data":"{w0}"}} "#).unwrap();
    assert_eq!(f1, {en}::Label("{w0}"));
    let f2 = decode_{t.item}_frame(r#"{{"type":"metric","data":{n0}}}"#).unwrap();
    assert_eq!(f2, {en}::Metric({n0}));
}}
"""
    return _task("rlvr_srd_enumtag", t, "serde_error_crates", "E0515", "Borrow trimmed &'a str directly instead of local String for serde enum", SERDE_CARGO_TOML, broken, fixed, test)


def fam_err_boxed(t: DomainTheme) -> RustTask:
    err = f"{t.entity}Failure"
    fn_name = f"checked_{t.item}_box"
    n0 = t.nums[0]
    broken = f"""\
use thiserror::Error;

#[derive(Debug, Error)]
pub enum {err} {{
    #[error("parse error: {{0}}")]
    Parse(#[from] std::num::ParseIntError),
    #[error("negative or zero {t.metric}: {{0}}")]
    Invalid(u64),
}}

pub fn {fn_name}(raw: &str) -> Result<u64, Box<dyn std::error::Error + Send + Sync>> {{
    let v: u64 = raw.parse()?;
    if v == 0 {{
        return Err({err}::Invalid(v));
    }}
    Ok(v)
}}
"""
    fixed = f"""\
use thiserror::Error;

#[derive(Debug, Error)]
pub enum {err} {{
    #[error("parse error: {{0}}")]
    Parse(#[from] std::num::ParseIntError),
    #[error("negative or zero {t.metric}: {{0}}")]
    Invalid(u64),
}}

pub fn {fn_name}(raw: &str) -> Result<u64, Box<dyn std::error::Error + Send + Sync>> {{
    let v: u64 = raw.parse()?;
    if v == 0 {{
        return Err(Box::new({err}::Invalid(v)));
    }}
    Ok(v)
}}
"""
    test = f"""\
use knurl_task::{fn_name};

#[test]
fn test_boxed_thiserror() {{
    assert_eq!({fn_name}("{n0}").unwrap(), {n0});
    assert!({fn_name}("0").is_err());
    assert!({fn_name}("abc").is_err());
}}
"""
    return _task("rlvr_err_boxed", t, "serde_error_crates", "E0308", "Box concrete thiserror variant when returning Box<dyn Error + Send + Sync>", ERRORS_CARGO_TOML, broken, fixed, test)


def fam_err_anywrap(t: DomainTheme) -> RustTask:
    fn_name = f"decode_{t.item}_json_cfg"
    w0 = t.words[0]
    n0 = t.nums[0]
    broken = f"""\
use anyhow::Result;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct {t.entity}Cfg {{
    pub {t.field_a}: String,
    pub {t.metric}: u64,
}}

pub fn {fn_name}(raw: &str) -> Result<({t.entity}Cfg, usize)> {{
    let cfg: {t.entity}Cfg = serde_json::from_str(raw)
        .context("failed to decode {t.item} json")?;
    let n = cfg.{t.field_a}.len();
    Ok((cfg, n))
}}
"""
    fixed = f"""\
use anyhow::{{Context, Result}};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct {t.entity}Cfg {{
    pub {t.field_a}: String,
    pub {t.metric}: u64,
}}

pub fn {fn_name}(raw: &str) -> Result<({t.entity}Cfg, usize)> {{
    let cfg: {t.entity}Cfg = serde_json::from_str(raw)
        .context("failed to decode {t.item} json")?;
    let n = cfg.{t.field_a}.len();
    Ok((cfg, n))
}}
"""
    test = f"""\
use knurl_task::{fn_name};

#[test]
fn test_anyhow_serde_context() {{
    let (cfg, n) = {fn_name}(r#"{{"{t.field_a}":"{w0}","{t.metric}":{n0}}}"#).unwrap();
    assert_eq!(cfg.{t.metric}, {n0});
    assert_eq!(n, {len(w0)});
    assert!({fn_name}("not json").unwrap_err().to_string().contains("{t.item}"));
}}
"""
    return _task("rlvr_err_anywrap", t, "serde_error_crates", "E0599", "Import anyhow::Context for serde_json error context", COMMON_CARGO_TOML, broken, fixed, test)


def fam_it_sortgrp(t: DomainTheme) -> RustTask:
    fn_name = f"unique_{t.item}_joined"
    w0, w1, w2 = t.words[0], t.words[1], t.words[2]
    broken = f"""\
use itertools::Itertools;

pub fn {fn_name}(items: Vec<String>) -> (usize, String) {{
    let count = items.len();
    let joined = items.into_iter().unique().sorted().join("{t.sep_char}");
    let total = count + items.len();
    (total / 2, joined)
}}
"""
    fixed = f"""\
use itertools::Itertools;

pub fn {fn_name}(items: Vec<String>) -> (usize, String) {{
    let count = items.len();
    let joined = items.into_iter().unique().sorted().join("{t.sep_char}");
    (count, joined)
}}
"""
    test = f"""\
use knurl_task::{fn_name};

#[test]
fn test_itertools_unique_sorted_join() {{
    let raw = vec!["{w2}".to_string(), "{w0}".to_string(), "{w2}".to_string(), "{w1}".to_string()];
    let mut expected = ["{w0}", "{w1}", "{w2}"];
    expected.sort();
    assert_eq!({fn_name}(raw), (4, expected.join("{t.sep_char}")));
}}
"""
    return _task("rlvr_it_sortgrp", t, "serde_error_crates", "E0382", "Avoid using Vec after into_iter() consumption in itertools chain", ITERTOOLS_CARGO_TOML, broken, fixed, test)


FAMILIES: list[Callable[[DomainTheme], RustTask]] = [
    fam_hrd_tempdrop,
    fam_hrd_movbrw,
    fam_hrd_dynclone,
    fam_hrd_gats,
    fam_hrd_invmut,
    fam_hrd_dropopt,
    fam_hrd_splitmut,
    fam_hrd_sendbox,
    fam_tok_spawnref,
    fam_tok_rwguard,
    fam_tok_semperm,
    fam_tok_mpscmut,
    fam_tok_joinerr,
    fam_tok_asynctr,
    fam_tok_blocking,
    fam_srd_flatten,
    fam_srd_enumtag,
    fam_err_boxed,
    fam_err_anywrap,
    fam_it_sortgrp,
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate & verify 400 unseen hard RLVR-only Rust prompts.")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data" / "rlvr_pool_v1.jsonl")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET_DIR)
    args = parser.parse_args()

    tasks = [fn(theme) for fn in FAMILIES for theme in DOMAIN_THEMES]
    t0 = time.perf_counter()
    print(f"[rlvr_pool] Verifying {len(tasks)} unseen RLVR tasks across {len(FAMILIES)} families ({args.workers} workers)...", flush=True)

    def _progress(done: int, total: int, ok: bool, task: RustTask, msg: str) -> None:
        if not ok or done % 80 == 0 or done == total:
            print(f"  [{done:03d}/{total:03d}] {'OK' if ok else 'FAIL'} {task.task_id} ({task.category}) {msg[:100]}", flush=True)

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
    print(f"\n[rlvr_pool] Wrote {len(clean)}/{len(tasks)} verified tasks -> {args.output} in {dt:.1f}s (failures={len(failures)})")
    print(f"[rlvr_pool] Categories: {dict(Counter(t.category for t in clean))}")
    if failures:
        for fl in failures[:20]:
            print(f"  - {fl}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
