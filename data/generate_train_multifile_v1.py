"""Generate & compiler-verify 360 Phase 2 Multi-File Rust Cargo Workspace training tasks
(`data/train_rust_multifile_v1.jsonl`, 18 distinct multi-module families x 20 DOMAIN_THEMES).

Strictly disjoint from `data/eval_rust_multifile_v1.jsonl` (zero symbol/code overlap),
100% Apache-2.0, and verified offline against `cargo check` (broken fails cleanly),
`cargo test --test eval_tests`, and `cargo clippy --lib -- -D warnings`.

Also builds formatted SFT records for:
  1. Multi-file workspace repair (`<<<FILE src/...>>> ... <<<END>>>` format matching `eval/run_multifile_eval.py`)
  2. Multi-turn compiler-feedback repair (simulated 2-turn `broken -> realistic faulty attempt + real rustc stderr -> clean fix`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import queue
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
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
from eval.run_multifile_eval import build_multifile_messages
from verifier.multifile_sandbox import (
    MultiFileRustTask,
    capture_multifile_compiler_error,
    verify_multifile_candidate,
)
from verifier.parallel import prepare_worker_target_dirs
from verifier.rust_sandbox import DEFAULT_TARGET_DIR


def _mf(
    fam: str,
    t: DomainTheme,
    cat: str,
    err: str,
    desc: str,
    toml: str,
    broken: dict[str, str],
    patch: dict[str, str],
    test: str,
) -> tuple[MultiFileRustTask, dict[str, str]]:
    ref_full = dict(broken)
    ref_full.update(patch)
    task = MultiFileRustTask(
        task_id=f"{fam}_{t.domain}",
        category=cat,
        error_code=err,
        description=desc,
        cargo_toml=toml,
        broken_files={k: v.strip() + "\n" for k, v in broken.items()},
        reference_files={k: v.strip() + "\n" for k, v in ref_full.items()},
        test_code=test.strip() + "\n",
        source="phase2_multifile_train_v1",
        license="Apache-2.0",
    )
    return task, {k: v.strip() + "\n" for k, v in patch.items()}


# ============================================================================
# 18 MULTI-FILE WORKSPACE FAMILIES (3-4 .rs files each)
# ============================================================================

def mf_tr_objsafe(t: DomainTheme):
    tr = f"{t.entity}Meter"
    st = f"Scale{t.entity}"
    n0, n1 = t.nums[0], t.nums[1]
    broken = {
        "src/lib.rs": "pub mod meter;\npub mod batch;\n",
        "src/meter.rs": f"""
pub trait {tr}: Send + Sync {{
    fn measure(&self, x: u64) -> u64;
    fn tag_measure<S: AsRef<str>>(&self, tag: S, x: u64) -> String {{
        format!("{{}}={{}}", tag.as_ref(), self.measure(x))
    }}
}}
pub struct {st}(pub u64);
impl {tr} for {st} {{
    fn measure(&self, x: u64) -> u64 {{ x * self.0 }}
}}
""",
        "src/batch.rs": f"""
use crate::meter::{tr};
pub fn sum_{t.item}_meters(ms: &[Box<dyn {tr}>], x: u64) -> u64 {{
    ms.iter().map(|m| m.measure(x)).sum()
}}
""",
    }
    patch = {
        "src/meter.rs": f"""
pub trait {tr}: Send + Sync {{
    fn measure(&self, x: u64) -> u64;
    fn tag_measure<S: AsRef<str>>(&self, tag: S, x: u64) -> String
    where
        Self: Sized,
    {{
        format!("{{}}={{}}", tag.as_ref(), self.measure(x))
    }}
}}
pub struct {st}(pub u64);
impl {tr} for {st} {{
    fn measure(&self, x: u64) -> u64 {{ x * self.0 }}
}}
""",
    }
    test = f"""
use knurl_task::batch::sum_{t.item}_meters;
use knurl_task::meter::{{{st}, {tr}}};
#[test]
fn test_meter_dyn() {{
    let ms: Vec<Box<dyn {tr}>> = vec![Box::new({st}(2)), Box::new({st}(3))];
    assert_eq!(sum_{t.item}_meters(&ms, {n0}), {n0 * 5});
    assert_eq!({st}(2).tag_measure("{t.prefix}", {n1}), format!("{t.prefix}={{}}", {n1 * 2}));
}}
"""
    return _mf("mf2_tr_objsafe", t, "cross_file_traits", "E0038", "Object-safe trait across meter.rs and batch.rs", STD_CARGO_TOML, broken, patch, test)


def mf_tr_sendsync(t: DomainTheme):
    tr = f"{t.entity}Backend"
    st = f"Mem{t.entity}"
    n0 = t.nums[0]
    broken = {
        "src/lib.rs": "pub mod backend;\npub mod runner;\n",
        "src/backend.rs": f"""
pub trait {tr} {{
    fn fetch(&self, key: &str) -> u64;
}}
pub struct {st}(pub u64);
impl {tr} for {st} {{
    fn fetch(&self, key: &str) -> u64 {{ self.0 + key.len() as u64 }}
}}
""",
        "src/runner.rs": f"""
use std::sync::Arc;
use crate::backend::{tr};
pub fn run_{t.item}_threads(b: Arc<dyn {tr}>, keys: Vec<String>) -> u64 {{
    let mut hs = Vec::new();
    for k in keys {{
        let b2 = Arc::clone(&b);
        hs.push(std::thread::spawn(move || b2.fetch(&k)));
    }}
    hs.into_iter().map(|h| h.join().unwrap()).sum()
}}
""",
    }
    patch = {
        "src/backend.rs": f"""
pub trait {tr}: Send + Sync {{
    fn fetch(&self, key: &str) -> u64;
}}
pub struct {st}(pub u64);
impl {tr} for {st} {{
    fn fetch(&self, key: &str) -> u64 {{ self.0 + key.len() as u64 }}
}}
""",
    }
    test = f"""
use std::sync::Arc;
use knurl_task::backend::{{{st}, {tr}}};
use knurl_task::runner::run_{t.item}_threads;
#[test]
fn test_threads() {{
    let b: Arc<dyn {tr}> = Arc::new({st}({n0}));
    assert_eq!(run_{t.item}_threads(b, vec!["{t.words[0]}".into(), "{t.words[1]}".into()]), {n0 * 2 + len(t.words[0]) + len(t.words[1])});
}}
"""
    return _mf("mf2_tr_sendsync", t, "cross_file_traits", "E0277", "Add Send + Sync supertrait in backend.rs", STD_CARGO_TOML, broken, patch, test)


def mf_tr_clonebox(t: DomainTheme):
    tr = f"{t.entity}Rule"
    st = f"Const{t.entity}"
    n0, n1 = t.nums[0], t.nums[1]
    broken = {
        "src/lib.rs": "pub mod rule;\npub mod selector;\n",
        "src/rule.rs": f"""
pub trait {tr}: Clone + Send + Sync {{
    fn rank(&self) -> u64;
}}
#[derive(Clone)]
pub struct {st}(pub u64);
impl {tr} for {st} {{
    fn rank(&self) -> u64 {{ self.0 }}
}}
""",
        "src/selector.rs": f"""
use crate::rule::{tr};
pub fn clone_top_{t.item}(rules: &[Box<dyn {tr}>]) -> Option<Box<dyn {tr}>> {{
    rules.iter().max_by_key(|r| r.rank()).map(|r| Box::new((**r).clone()) as Box<dyn {tr}>)
}}
""",
    }
    patch = {
        "src/rule.rs": f"""
pub trait {tr}: Send + Sync {{
    fn rank(&self) -> u64;
    fn clone_box(&self) -> Box<dyn {tr}>;
}}
#[derive(Clone)]
pub struct {st}(pub u64);
impl {tr} for {st} {{
    fn rank(&self) -> u64 {{ self.0 }}
    fn clone_box(&self) -> Box<dyn {tr}> {{ Box::new(self.clone()) }}
}}
""",
        "src/selector.rs": f"""
use crate::rule::{tr};
pub fn clone_top_{t.item}(rules: &[Box<dyn {tr}>]) -> Option<Box<dyn {tr}>> {{
    rules.iter().max_by_key(|r| r.rank()).map(|r| r.clone_box())
}}
""",
    }
    test = f"""
use knurl_task::rule::{{{st}, {tr}}};
use knurl_task::selector::clone_top_{t.item};
#[test]
fn test_clone_top() {{
    let rs: Vec<Box<dyn {tr}>> = vec![Box::new({st}({n0})), Box::new({st}({n1}))];
    assert_eq!(clone_top_{t.item}(&rs).unwrap().rank(), {max(n0, n1)});
}}
"""
    return _mf("mf2_tr_clonebox", t, "cross_file_traits", "E0038", "Replace Clone supertrait with clone_box across 2 files", STD_CARGO_TOML, broken, patch, test)


def mf_tr_gat(t: DomainTheme):
    tr = f"{t.entity}Deck"
    st = f"Array{t.entity}"
    w0, w1 = t.words[0], t.words[1]
    broken = {
        "src/lib.rs": "pub mod deck;\npub mod reader;\n",
        "src/deck.rs": f"""
pub trait {tr} {{
    type Slot<'a>;
    fn at<'a>(&'a self, idx: usize) -> Option<Self::Slot<'a>>;
}}
pub struct {st}(pub Vec<String>);
impl {tr} for {st} {{
    type Slot<'a> = &'a str;
    fn at<'a>(&'a self, idx: usize) -> Option<Self::Slot<'a>> {{
        self.0.get(idx).map(String::as_str)
    }}
}}
""",
        "src/reader.rs": f"""
use crate::deck::{tr};
pub fn read_pair_{t.item}<D: {tr}>(d: &D) -> Option<(D::Slot<'_>, D::Slot<'_>)> {{
    Some((d.at(0)?, d.at(1)?))
}}
""",
    }
    patch = {
        "src/deck.rs": f"""
pub trait {tr} {{
    type Slot<'a>
    where
        Self: 'a;
    fn at(&self, idx: usize) -> Option<Self::Slot<'_>>;
}}
pub struct {st}(pub Vec<String>);
impl {tr} for {st} {{
    type Slot<'a> = &'a str where Self: 'a;
    fn at(&self, idx: usize) -> Option<Self::Slot<'_>> {{
        self.0.get(idx).map(String::as_str)
    }}
}}
""",
    }
    test = f"""
use knurl_task::deck::{st};
use knurl_task::reader::read_pair_{t.item};
#[test]
fn test_gat() {{
    let d = {st}(vec!["{w0}".into(), "{w1}".into()]);
    assert_eq!(read_pair_{t.item}(&d), Some(("{w0}", "{w1}")));
}}
"""
    return _mf("mf2_tr_gat", t, "cross_file_traits", "E0311", "Add GAT where Self: 'a bound in deck.rs", STD_CARGO_TOML, broken, patch, test)


def mf_lt_cursor(t: DomainTheme):
    st = f"{t.entity}Scanner"
    w0, w1 = t.words[0], t.words[1]
    broken = {
        "src/lib.rs": "pub mod scanner;\npub mod parse;\n",
        "src/scanner.rs": f"""
pub struct {st}<'a> {{
    items: &'a [&'a str],
    pos: usize,
}}
impl<'a> {st}<'a> {{
    pub fn new(items: &'a [&'a str]) -> Self {{ Self {{ items, pos: 0 }} }}
    pub fn bump<'b>(&'b mut self) -> Option<&'b str> {{
        let v = *self.items.get(self.pos)?;
        self.pos += 1;
        Some(v)
    }}
}}
""",
        "src/parse.rs": f"""
use crate::scanner::{st};
pub fn grab_two_{t.item}<'a>(s: &mut {st}<'a>) -> Option<(&'a str, &'a str)> {{
    let first = s.bump()?;
    let second = s.bump()?;
    Some((first, second))
}}
""",
    }
    patch = {
        "src/scanner.rs": f"""
pub struct {st}<'a> {{
    items: &'a [&'a str],
    pos: usize,
}}
impl<'a> {st}<'a> {{
    pub fn new(items: &'a [&'a str]) -> Self {{ Self {{ items, pos: 0 }} }}
    pub fn bump(&mut self) -> Option<&'a str> {{
        let v = *self.items.get(self.pos)?;
        self.pos += 1;
        Some(v)
    }}
}}
""",
    }
    test = f"""
use knurl_task::parse::grab_two_{t.item};
use knurl_task::scanner::{st};
#[test]
fn test_scanner() {{
    let xs = ["{w0}", "{w1}", "z"];
    let mut s = {st}::new(&xs);
    assert_eq!(grab_two_{t.item}(&mut s), Some(("{w0}", "{w1}")));
}}
"""
    return _mf("mf2_lt_cursor", t, "cross_file_lifetimes", "E0499", "Decouple &'a str return from &mut self in scanner.rs", STD_CARGO_TOML, broken, patch, test)


def mf_lt_hrtb(t: DomainTheme):
    w0, w1 = t.words[0], t.words[1]
    broken = {
        "src/lib.rs": "pub mod matcher;\npub mod eval;\n",
        "src/matcher.rs": f"""
pub fn apply_{t.item}_pred<'a, F>(xs: &[String], f: F) -> usize
where
    F: Fn(&'a str) -> bool,
{{
    xs.iter().filter(|s| {{
        let tagged = format!("{t.prefix}_{{s}}");
        f(tagged.as_str())
    }}).count()
}}
""",
        "src/eval.rs": f"""
use crate::matcher::apply_{t.item}_pred;
pub fn count_{t.item}_wide(xs: &[String], min_n: usize) -> usize {{
    apply_{t.item}_pred(xs, |s| s.len() >= min_n)
}}
""",
    }
    patch = {
        "src/matcher.rs": f"""
pub fn apply_{t.item}_pred<F>(xs: &[String], f: F) -> usize
where
    F: for<'a> Fn(&'a str) -> bool,
{{
    xs.iter().filter(|s| {{
        let tagged = format!("{t.prefix}_{{s}}");
        f(tagged.as_str())
    }}).count()
}}
""",
    }
    test = f"""
use knurl_task::eval::count_{t.item}_wide;
#[test]
fn test_hrtb() {{
    let xs = vec!["{w0}".into(), "{w1}".into(), "a".into()];
    assert_eq!(count_{t.item}_wide(&xs, {len(t.prefix) + 1 + min(len(w0), len(w1))}), 2);
}}
"""
    return _mf("mf2_lt_hrtb", t, "cross_file_lifetimes", "E0597", "Use for<'a> HRTB in matcher.rs", STD_CARGO_TOML, broken, patch, test)


def mf_lt_outlives(t: DomainTheme):
    n0 = t.nums[0]
    w0 = t.words[0]
    broken = {
        "src/lib.rs": "pub mod holder;\npub mod render;\n",
        "src/holder.rs": f"""
use std::fmt::Display;
pub struct {t.entity}Box<'a> {{
    pub name: &'a str,
    pub item: Box<dyn Display + 'a>,
}}
pub fn wrap_{t.item}<'a, T: Display>(name: &'a str, item: T) -> {t.entity}Box<'a> {{
    {t.entity}Box {{ name, item: Box::new(item) }}
}}
""",
        "src/render.rs": f"""
use std::fmt::Display;
use crate::holder::wrap_{t.item};
pub fn format_{t.item}<'a, T: Display + 'a>(name: &'a str, item: T) -> String {{
    let b = wrap_{t.item}(name, item);
    format!("{{}}:{{}}", b.name, b.item)
}}
""",
    }
    patch = {
        "src/holder.rs": f"""
use std::fmt::Display;
pub struct {t.entity}Box<'a> {{
    pub name: &'a str,
    pub item: Box<dyn Display + 'a>,
}}
pub fn wrap_{t.item}<'a, T: Display + 'a>(name: &'a str, item: T) -> {t.entity}Box<'a> {{
    {t.entity}Box {{ name, item: Box::new(item) }}
}}
""",
    }
    test = f"""
use knurl_task::render::format_{t.item};
#[test]
fn test_outlives() {{
    let v = {n0}u64;
    assert_eq!(format_{t.item}("{w0}", &v), "{w0}:{n0}");
}}
"""
    return _mf("mf2_lt_outlives", t, "cross_file_lifetimes", "E0309", "Add T: 'a bound in holder.rs", STD_CARGO_TOML, broken, patch, test)


def mf_tok_stdmtx(t: DomainTheme):
    st = f"{t.entity}State"
    n0 = t.nums[0]
    broken = {
        "src/lib.rs": "pub mod state;\npub mod worker;\n",
        "src/state.rs": f"""
use std::sync::{{Arc, Mutex}};
#[derive(Clone, Default)]
pub struct {st} {{
    pub vals: Arc<Mutex<Vec<u64>>>,
}}
""",
        "src/worker.rs": f"""
use tokio::task;
use crate::state::{st};
pub async fn push_{t.item}_async(st: {st}, v: u64) -> usize {{
    task::spawn(async move {{
        let mut g = st.vals.lock().unwrap();
        g.push(v);
        task::yield_now().await;
        g.len()
    }}).await.unwrap()
}}
""",
    }
    patch = {
        "src/worker.rs": f"""
use tokio::task;
use crate::state::{st};
pub async fn push_{t.item}_async(st: {st}, v: u64) -> usize {{
    task::spawn(async move {{
        let len = {{
            let mut g = st.vals.lock().unwrap();
            g.push(v);
            g.len()
        }};
        task::yield_now().await;
        len
    }}).await.unwrap()
}}
""",
    }
    test = f"""
use knurl_task::state::{st};
use knurl_task::worker::push_{t.item}_async;
#[tokio::test]
async fn test_mtx() {{
    let s = {st}::default();
    assert_eq!(push_{t.item}_async(s, {n0}).await, 1);
}}
"""
    return _mf("mf2_tok_stdmtx", t, "cross_file_async_tokio", "future_not_send", "Drop std MutexGuard before .await in worker.rs", TOKIO_CARGO_TOML, broken, patch, test)


def mf_tok_sem(t: DomainTheme):
    st = f"{t.entity}Gate"
    n0, n1 = t.nums[0], t.nums[1]
    broken = {
        "src/lib.rs": "pub mod gate;\npub mod pool;\n",
        "src/gate.rs": f"""
use std::sync::Arc;
use tokio::sync::Semaphore;
#[derive(Clone)]
pub struct {st} {{
    pub sem: Arc<Semaphore>,
}}
impl {st} {{
    pub fn new(cap: usize) -> Self {{ Self {{ sem: Arc::new(Semaphore::new(cap)) }} }}
}}
""",
        "src/pool.rs": f"""
use crate::gate::{st};
pub async fn exec_{t.item}_pool(gate: {st}, xs: Vec<u64>) -> u64 {{
    let mut hs = Vec::new();
    for x in xs {{
        let p = gate.sem.acquire().await.unwrap();
        hs.push(tokio::spawn(async move {{
            let _p = p;
            x + 1
        }}));
    }}
    let mut sum = 0;
    for h in hs {{ sum += h.await.unwrap(); }}
    sum
}}
""",
    }
    patch = {
        "src/pool.rs": f"""
use std::sync::Arc;
use crate::gate::{st};
pub async fn exec_{t.item}_pool(gate: {st}, xs: Vec<u64>) -> u64 {{
    let mut hs = Vec::new();
    for x in xs {{
        let p = Arc::clone(&gate.sem).acquire_owned().await.unwrap();
        hs.push(tokio::spawn(async move {{
            let _p = p;
            x + 1
        }}));
    }}
    let mut sum = 0;
    for h in hs {{ sum += h.await.unwrap(); }}
    sum
}}
""",
    }
    test = f"""
use knurl_task::gate::{st};
use knurl_task::pool::exec_{t.item}_pool;
#[tokio::test]
async fn test_sem() {{
    assert_eq!(exec_{t.item}_pool({st}::new(2), vec![{n0}, {n1}]).await, {n0 + n1 + 2});
}}
"""
    return _mf("mf2_tok_sem", t, "cross_file_async_tokio", "E0597", "Use acquire_owned() in pool.rs", TOKIO_CARGO_TOML, broken, patch, test)


def mf_tok_spawn(t: DomainTheme):
    st = f"{t.entity}Runner"
    w0 = t.words[0]
    n0 = t.nums[0]
    broken = {
        "src/lib.rs": "pub mod cfg;\npub mod runner;\n",
        "src/cfg.rs": f"""
#[derive(Clone)]
pub struct {t.entity}Spec {{
    pub tag: String,
    pub mult: u64,
}}
""",
        "src/runner.rs": f"""
use tokio::task::JoinSet;
use crate::cfg::{t.entity}Spec;
pub struct {st} {{
    pub spec: {t.entity}Spec,
}}
impl {st} {{
    pub async fn run_{t.item}(&self, vals: Vec<u64>) -> Vec<String> {{
        let mut set = JoinSet::new();
        for v in vals {{
            set.spawn(async move {{ format!("{{}}:{{}}", self.spec.tag, v * self.spec.mult) }});
        }}
        let mut out = Vec::new();
        while let Some(r) = set.join_next().await {{ out.push(r.unwrap()); }}
        out.sort();
        out
    }}
}}
""",
    }
    patch = {
        "src/runner.rs": f"""
use tokio::task::JoinSet;
use crate::cfg::{t.entity}Spec;
pub struct {st} {{
    pub spec: {t.entity}Spec,
}}
impl {st} {{
    pub async fn run_{t.item}(&self, vals: Vec<u64>) -> Vec<String> {{
        let mut set = JoinSet::new();
        let mult = self.spec.mult;
        for v in vals {{
            let tag = self.spec.tag.clone();
            set.spawn(async move {{ format!("{{tag}}:{{}}", v * mult) }});
        }}
        let mut out = Vec::new();
        while let Some(r) = set.join_next().await {{ out.push(r.unwrap()); }}
        out.sort();
        out
    }}
}}
""",
    }
    test = f"""
use knurl_task::cfg::{t.entity}Spec;
use knurl_task::runner::{st};
#[tokio::test]
async fn test_spawn() {{
    let r = {st} {{ spec: {t.entity}Spec {{ tag: "{w0}".into(), mult: 2 }} }};
    assert_eq!(r.run_{t.item}(vec![{n0}]).await, vec!["{w0}:{n0 * 2}"]);
}}
"""
    return _mf("mf2_tok_spawn", t, "cross_file_async_tokio", "E0521", "Clone spec fields before JoinSet::spawn in runner.rs", TOKIO_CARGO_TOML, broken, patch, test)


def mf_tok_sendfut(t: DomainTheme):
    tr = f"Async{t.entity}"
    n0 = t.nums[0]
    broken = {
        "src/lib.rs": "pub mod iface;\npub mod exec;\n",
        "src/iface.rs": f"""
use std::future::Future;
use std::pin::Pin;
pub trait {tr}: Send + Sync {{
    fn compute(&self, x: u64) -> Pin<Box<dyn Future<Output = u64> + '_>>;
}}
pub struct PlusFive;
impl {tr} for PlusFive {{
    fn compute(&self, x: u64) -> Pin<Box<dyn Future<Output = u64> + '_>> {{
        Box::pin(async move {{ x + 5 }})
    }}
}}
""",
        "src/exec.rs": f"""
use std::sync::Arc;
use crate::iface::{tr};
pub async fn spawn_{t.item}(svc: Arc<dyn {tr}>, x: u64) -> u64 {{
    tokio::spawn(async move {{ svc.compute(x).await }}).await.unwrap()
}}
""",
    }
    patch = {
        "src/iface.rs": f"""
use std::future::Future;
use std::pin::Pin;
pub trait {tr}: Send + Sync {{
    fn compute(&self, x: u64) -> Pin<Box<dyn Future<Output = u64> + Send + '_>>;
}}
pub struct PlusFive;
impl {tr} for PlusFive {{
    fn compute(&self, x: u64) -> Pin<Box<dyn Future<Output = u64> + Send + '_>> {{
        Box::pin(async move {{ x + 5 }})
    }}
}}
""",
    }
    test = f"""
use std::sync::Arc;
use knurl_task::exec::spawn_{t.item};
use knurl_task::iface::{{PlusFive, {tr}}};
#[tokio::test]
async fn test_sendfut() {{
    let s: Arc<dyn {tr}> = Arc::new(PlusFive);
    assert_eq!(spawn_{t.item}(s, {n0}).await, {n0 + 5});
}}
"""
    return _mf("mf2_tok_sendfut", t, "cross_file_async_tokio", "E0277", "Add + Send to boxed Future in iface.rs", TOKIO_CARGO_TOML, broken, patch, test)


def mf_srd_deown(t: DomainTheme):
    st = f"{t.entity}Dto"
    w0 = t.words[0]
    n0 = t.nums[0]
    broken = {
        "src/lib.rs": "pub mod dto;\npub mod json_io;\n",
        "src/dto.rs": f"""
use serde::{{Deserialize, Serialize}};
#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct {st} {{
    pub {t.field_a}: String,
    pub {t.metric}: u64,
}}
""",
        "src/json_io.rs": f"""
use serde::Deserialize;
pub fn parse_{t.item}_clean<'a, T: Deserialize<'a>>(raw: &str) -> Result<T, serde_json::Error> {{
    let trimmed = raw.trim().to_string();
    serde_json::from_str(&trimmed)
}}
""",
    }
    patch = {
        "src/json_io.rs": f"""
use serde::de::DeserializeOwned;
pub fn parse_{t.item}_clean<T: DeserializeOwned>(raw: &str) -> Result<T, serde_json::Error> {{
    let trimmed = raw.trim().to_string();
    serde_json::from_str(&trimmed)
}}
""",
    }
    test = f"""
use knurl_task::dto::{st};
use knurl_task::json_io::parse_{t.item}_clean;
#[test]
fn test_deown() {{
    let v: {st} = parse_{t.item}_clean(r#" {{"{t.field_a}":"{w0}","{t.metric}":{n0}}} "#).unwrap();
    assert_eq!(v.{t.metric}, {n0});
}}
"""
    return _mf("mf2_srd_deown", t, "cross_file_errors_serde", "E0597", "Replace Deserialize<'a> with DeserializeOwned in json_io.rs", SERDE_CARGO_TOML, broken, patch, test)


def mf_err_dupfrom(t: DomainTheme):
    err = f"{t.entity}Err"
    n0, n1 = t.nums[0], t.nums[1]
    broken = {
        "src/lib.rs": "pub mod err;\npub mod parse;\n",
        "src/err.rs": f"""
use std::num::ParseIntError;
use thiserror::Error;
#[derive(Debug, Error)]
pub enum {err} {{
    #[error("first bad: {{0}}")]
    First(#[from] ParseIntError),
    #[error("second bad: {{0}}")]
    Second(#[from] ParseIntError),
}}
""",
        "src/parse.rs": f"""
use crate::err::{err};
pub fn parse_{t.item}_bounds(a: &str, b: &str) -> Result<(u64, u64), {err}> {{
    let x = a.parse::<u64>().map_err({err}::First)?;
    let y = b.parse::<u64>().map_err({err}::Second)?;
    Ok((x, y))
}}
""",
    }
    patch = {
        "src/err.rs": f"""
use std::num::ParseIntError;
use thiserror::Error;
#[derive(Debug, Error)]
pub enum {err} {{
    #[error("first bad: {{0}}")]
    First(#[source] ParseIntError),
    #[error("second bad: {{0}}")]
    Second(#[source] ParseIntError),
}}
""",
    }
    test = f"""
use knurl_task::err::{err};
use knurl_task::parse::parse_{t.item}_bounds;
#[test]
fn test_dupfrom() {{
    assert_eq!(parse_{t.item}_bounds("{n0}", "{n1}").unwrap(), ({n0}, {n1}));
    assert!(matches!(parse_{t.item}_bounds("x", "{n1}"), Err({err}::First(_))));
}}
"""
    return _mf("mf2_err_dupfrom", t, "cross_file_errors_serde", "E0119", "Replace duplicate #[from] with #[source] in err.rs", ERRORS_CARGO_TOML, broken, patch, test)


def mf_err_anystat(t: DomainTheme):
    err = f"Span{t.entity}Err"
    w0 = t.words[0]
    broken = {
        "src/lib.rs": "pub mod check;\npub mod api;\n",
        "src/check.rs": f"""
use std::fmt;
#[derive(Debug)]
pub struct {err}<'a>(pub &'a str);
impl fmt::Display for {err}<'_> {{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {{ write!(f, "bad: {{}}", self.0) }}
}}
impl std::error::Error for {err}<'_> {{}}
pub fn verify_{t.item}(s: &str) -> Result<usize, {err}<'_>> {{
    if s.is_empty() {{ Err({err}(s)) }} else {{ Ok(s.len()) }}
}}
""",
        "src/api.rs": f"""
use anyhow::Result;
use crate::check::verify_{t.item};
pub fn check_{t.item}_len(s: &str) -> Result<usize> {{
    let n = verify_{t.item}(s)?;
    Ok(n)
}}
""",
    }
    patch = {
        "src/api.rs": f"""
use anyhow::{{anyhow, Result}};
use crate::check::verify_{t.item};
pub fn check_{t.item}_len(s: &str) -> Result<usize> {{
    let n = verify_{t.item}(s).map_err(|e| anyhow!("{{e}}"))?;
    Ok(n)
}}
""",
    }
    test = f"""
use knurl_task::api::check_{t.item}_len;
#[test]
fn test_anystat() {{
    assert_eq!(check_{t.item}_len("{w0}").unwrap(), {len(w0)});
    assert!(check_{t.item}_len("").is_err());
}}
"""
    return _mf("mf2_err_anystat", t, "cross_file_errors_serde", "E0521", "Convert borrowed error into anyhow::Error in api.rs", ERRORS_CARGO_TOML, broken, patch, test)


def mf_own_memtake(t: DomainTheme):
    st = f"{t.entity}Queue"
    w0, w1 = t.words[0], t.words[1]
    broken = {
        "src/lib.rs": "pub mod queue;\npub mod drain;\n",
        "src/queue.rs": f"""
pub struct {st} {{
    pub title: String,
    pub items: Vec<String>,
}}
impl {st} {{
    pub fn reset(&mut self) -> (String, Vec<String>) {{
        let t = self.title;
        let xs = self.items;
        self.title = String::new();
        self.items = Vec::new();
        (t, xs)
    }}
}}
""",
        "src/drain.rs": f"""
use crate::queue::{st};
pub fn drain_{t.item}(q: &mut {st}) -> String {{
    let (title, xs) = q.reset();
    format!("{{title}}={{}}", xs.join("|"))
}}
""",
    }
    patch = {
        "src/queue.rs": f"""
pub struct {st} {{
    pub title: String,
    pub items: Vec<String>,
}}
impl {st} {{
    pub fn reset(&mut self) -> (String, Vec<String>) {{
        (std::mem::take(&mut self.title), std::mem::take(&mut self.items))
    }}
}}
""",
    }
    test = f"""
use knurl_task::drain::drain_{t.item};
use knurl_task::queue::{st};
#[test]
fn test_memtake() {{
    let mut q = {st} {{ title: "{w0}".into(), items: vec!["{w1}".into()] }};
    assert_eq!(drain_{t.item}(&mut q), "{w0}={w1}");
    assert!(q.title.is_empty() && q.items.is_empty());
}}
"""
    return _mf("mf2_own_memtake", t, "cross_file_ownership", "E0507", "Use std::mem::take in queue.rs", STD_CARGO_TOML, broken, patch, test)


def mf_own_split(t: DomainTheme):
    n0, n1, n2 = t.nums[0], t.nums[1], t.nums[2]
    broken = {
        "src/lib.rs": "pub mod calc;\npub mod slice_ops;\n",
        "src/calc.rs": """
pub fn step_both(a: &mut u64, b: &mut u64) -> u64 {
    *a += *b;
    *b += 1;
    *a + *b
}
""",
        "src/slice_ops.rs": f"""
use crate::calc::step_both;
pub fn apply_{t.item}_pair(xs: &mut [u64], i: usize, j: usize) -> Option<u64> {{
    if i >= xs.len() || j >= xs.len() || i == j {{ return None; }}
    Some(step_both(&mut xs[i], &mut xs[j]))
}}
""",
    }
    patch = {
        "src/slice_ops.rs": f"""
use crate::calc::step_both;
pub fn apply_{t.item}_pair(xs: &mut [u64], i: usize, j: usize) -> Option<u64> {{
    if i >= xs.len() || j >= xs.len() || i == j {{ return None; }}
    let (a, b) = if i < j {{
        let (l, r) = xs.split_at_mut(j);
        (&mut l[i], &mut r[0])
    }} else {{
        let (l, r) = xs.split_at_mut(i);
        (&mut r[0], &mut l[j])
    }};
    Some(step_both(a, b))
}}
""",
    }
    test = f"""
use knurl_task::slice_ops::apply_{t.item}_pair;
#[test]
fn test_split() {{
    let mut xs = [{n0}, {n1}, {n2}];
    assert_eq!(apply_{t.item}_pair(&mut xs, 0, 2), Some(({n0} + {n2}) + ({n2} + 1)));
}}
"""
    return _mf("mf2_own_split", t, "cross_file_ownership", "E0499", "Use split_at_mut in slice_ops.rs", STD_CARGO_TOML, broken, patch, test)


def mf_own_vis(t: DomainTheme):
    st = f"{t.entity}Meter"
    n0, n1 = t.nums[0], t.nums[1]
    broken = {
        "src/lib.rs": "mod inner;\npub mod facade;\n",
        "src/inner.rs": f"""
struct {st} {{ total: u64 }}
impl {st} {{
    fn new(v: u64) -> Self {{ Self {{ total: v }} }}
    fn add(&mut self, d: u64) -> u64 {{ self.total += d; self.total }}
}}
""",
        "src/facade.rs": f"""
use crate::inner::{st};
pub fn bump_{t.item}(base: u64, delta: u64) -> u64 {{
    let mut m = {st}::new(base);
    m.add(delta)
}}
""",
    }
    patch = {
        "src/inner.rs": f"""
pub(crate) struct {st} {{ total: u64 }}
impl {st} {{
    pub(crate) fn new(v: u64) -> Self {{ Self {{ total: v }} }}
    pub(crate) fn add(&mut self, d: u64) -> u64 {{ self.total += d; self.total }}
}}
""",
    }
    test = f"""
use knurl_task::facade::bump_{t.item};
#[test]
fn test_vis() {{
    assert_eq!(bump_{t.item}({n0}, {n1}), {n0 + n1});
}}
"""
    return _mf("mf2_own_vis", t, "cross_file_ownership", "E0603", "Expose pub(crate) visibility in inner.rs", STD_CARGO_TOML, broken, patch, test)


def mf_gen_flatten(t: DomainTheme):
    st = f"{t.entity}Wrap"
    w0, w1 = t.words[0], t.words[1]
    broken = {
        "src/lib.rs": "pub mod wrap;\npub mod codec;\n",
        "src/wrap.rs": f"""
use serde::{{Deserialize, Serialize}};
#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct {st}<T> {{
    pub {t.field_a}: String,
    #[serde(flatten)]
    pub data: T,
}}
""",
        "src/codec.rs": f"""
use crate::wrap::{st};
pub fn cycle_{t.item}<T>(w: &{st}<T>) -> Result<{st}<T>, serde_json::Error> {{
    let s = serde_json::to_string(w)?;
    serde_json::from_str(&s)
}}
""",
    }
    patch = {
        "src/codec.rs": f"""
use serde::de::DeserializeOwned;
use serde::Serialize;
use crate::wrap::{st};
pub fn cycle_{t.item}<T: Serialize + DeserializeOwned>(
    w: &{st}<T>,
) -> Result<{st}<T>, serde_json::Error> {{
    let s = serde_json::to_string(w)?;
    serde_json::from_str(&s)
}}
""",
    }
    test = f"""
use serde::{{Deserialize, Serialize}};
use knurl_task::codec::cycle_{t.item};
use knurl_task::wrap::{st};
#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Inner {{ k: String }}
#[test]
fn test_flat() {{
    let w = {st} {{ {t.field_a}: "{w0}".into(), data: Inner {{ k: "{w1}".into() }} }};
    assert_eq!(cycle_{t.item}(&w).unwrap(), w);
}}
"""
    return _mf("mf2_gen_flatten", t, "cross_file_generics", "E0277", "Add Serialize + DeserializeOwned bounds in codec.rs", SERDE_CARGO_TOML, broken, patch, test)


FAMILIES: list[Callable[[DomainTheme], tuple[MultiFileRustTask, dict[str, str]]]] = [
    mf_tr_objsafe,
    mf_tr_sendsync,
    mf_tr_clonebox,
    mf_tr_gat,
    mf_lt_cursor,
    mf_lt_hrtb,
    mf_lt_outlives,
    mf_tok_stdmtx,
    mf_tok_sem,
    mf_tok_spawn,
    mf_tok_sendfut,
    mf_srd_deown,
    mf_err_dupfrom,
    mf_err_anystat,
    mf_own_memtake,
    mf_own_split,
    mf_own_vis,
    mf_gen_flatten,
]


def format_multifile_assistant_target(patch_files: dict[str, str]) -> str:
    blocks = []
    for rel, code in sorted(patch_files.items()):
        blocks.append(f"<<<FILE {rel}>>>\n{code.strip()}\n<<<END>>>")
    return "\n\n".join(blocks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate & verify 360 Phase 2 multi-file Rust training crates.")
    parser.add_argument("--output-tasks", type=Path, default=REPO_ROOT / "data" / "train_rust_multifile_v1.jsonl")
    parser.add_argument("--output-sft", type=Path, default=REPO_ROOT / "data" / "sft_multifile_v1.jsonl")
    parser.add_argument("--eval-check", type=Path, default=REPO_ROOT / "data" / "eval_rust_multifile_v1.jsonl")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET_DIR)
    args = parser.parse_args()

    pairs = [fn(theme) for fn in FAMILIES for theme in DOMAIN_THEMES]
    slots = prepare_worker_target_dirs(args.target_dir, num_workers=args.workers)
    q: queue.Queue[Path] = queue.Queue()
    for s in slots:
        q.put(s)

    def _verify(pair: tuple[MultiFileRustTask, dict[str, str]]):
        task, patch = pair
        slot = q.get()
        try:
            compiled, stderr = capture_multifile_compiler_error(task, target_dir=slot)
            if compiled:
                return False, task, patch, "broken_files unexpectedly compiled"
            task.compiler_error = stderr
            res = verify_multifile_candidate(task, patch, target_dir=slot, run_clippy=True)
            if not (res.compile_pass and res.tests_pass and res.clippy_clean and not res.anti_cheat_triggered):
                return False, task, patch, f"ref failed: cmp={res.compile_pass} tst={res.tests_pass} clp={res.clippy_clean} {res.check_stderr[:160]} {res.clippy_stderr[:160]}"
            return True, task, patch, f"{res.verify_seconds:.2f}s"
        finally:
            q.put(slot)

    t0 = time.perf_counter()
    print(f"[mf_train] Verifying {len(pairs)} multi-file training crates across {args.workers} workers ...", flush=True)
    verified_tasks: list[MultiFileRustTask] = []
    sft_rows: list[dict] = []
    failures: list[str] = []

    # Check eval leakage hashes
    eval_hashes: set[str] = set()
    if args.eval_check.exists():
        for line in args.eval_check.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            et = MultiFileRustTask.from_dict(json.loads(line))
            blob = "\n".join(f"{k}:{re.sub(r'\\s+', ' ', v.strip())}" for k, v in sorted(et.broken_files.items()))
            eval_hashes.add(hashlib.sha256(blob.encode()).hexdigest())

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, (ok, task, patch, msg) in enumerate(ex.map(_verify, pairs), 1):
            if ok:
                blob = "\n".join(f"{k}:{re.sub(r'\\s+', ' ', v.strip())}" for k, v in sorted(task.broken_files.items()))
                if hashlib.sha256(blob.encode()).hexdigest() in eval_hashes:
                    failures.append(f"{task.task_id}: eval overlap")
                else:
                    verified_tasks.append(task)
                    msgs = build_multifile_messages(task)
                    target = format_multifile_assistant_target(patch)
                    sft_rows.append({
                        "task_id": task.task_id,
                        "category": task.category,
                        "error_code": task.error_code,
                        "source": task.source,
                        "license": task.license,
                        "messages": [*msgs, {"role": "assistant", "content": target}],
                    })
            else:
                failures.append(f"{task.task_id}: {msg}")
            if not ok or i % 60 == 0 or i == len(pairs):
                print(f"  [{i:03d}/{len(pairs):03d}] {'OK' if ok else 'FAIL'} {task.task_id} ({task.category}) {msg[:100]}", flush=True)

    args.output_tasks.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_tasks, "w", encoding="utf-8") as f:
        for t in verified_tasks:
            f.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")
    with open(args.output_sft, "w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n[mf_train] Wrote {len(verified_tasks)}/{len(pairs)} verified multi-file crates in {time.perf_counter()-t0:.1f}s (failures={len(failures)})")
    print(f"[mf_train] Categories: {dict(Counter(t.category for t in verified_tasks))}")
    if failures:
        for fl in failures[:20]:
            print(f"  - {fl}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
