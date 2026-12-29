"""Generate & verify Phase 2 locked Multi-File Rust eval suite (`data/eval_rust_multifile_v1.jsonl`).

30 realistic multi-module Cargo crates (3-4 source files each: `src/lib.rs`,
`src/types.rs`, `src/error.rs`, `src/traits.rs`, `src/service.rs`, `src/worker.rs`,
etc.) spanning 6 real cross-file Rust compiler-error categories (5 tasks each):
  1. cross_file_traits       (5)
  2. cross_file_lifetimes    (5)
  3. cross_file_async_tokio  (5)
  4. cross_file_errors_serde (5)
  5. cross_file_ownership    (5)
  6. cross_file_generics     (5)

Every task is verified offline against `cargo check` (broken fails cleanly),
`cargo test --test eval_tests`, and `cargo clippy --lib -- -D warnings`.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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
from verifier.multifile_sandbox import (
    MultiFileRustTask,
    capture_multifile_compiler_error,
    verify_multifile_candidate,
)
from verifier.parallel import prepare_worker_target_dirs
from verifier.rust_sandbox import DEFAULT_TARGET_DIR


def build_multifile_eval_tasks() -> list[MultiFileRustTask]:
    tasks: list[MultiFileRustTask] = []

    def add(
        tid: str,
        cat: str,
        err: str,
        desc: str,
        toml: str,
        broken: dict[str, str],
        ref_patch: dict[str, str],
        test: str,
    ) -> None:
        ref_full = dict(broken)
        ref_full.update(ref_patch)
        tasks.append(
            MultiFileRustTask(
                task_id=tid,
                category=cat,
                error_code=err,
                description=desc,
                cargo_toml=toml,
                broken_files={k: v.strip() + "\n" for k, v in broken.items()},
                reference_files={k: v.strip() + "\n" for k, v in ref_full.items()},
                test_code=test.strip() + "\n",
                source="phase2_multifile_v1",
                license="Apache-2.0",
            )
        )

    # ------------------------------------------------------------------
    # 1. CROSS-FILE TRAITS (5 tasks)
    # ------------------------------------------------------------------
    add(
        "mf_trait_001", "cross_file_traits", "E0038",
        "Object-safe trait in traits.rs with generic helper method used via dyn in registry.rs",
        STD_CARGO_TOML,
        {
            "src/lib.rs": "pub mod traits;\npub mod registry;\n",
            "src/traits.rs": """
pub trait MetricRule: Send + Sync {
    fn evaluate(&self, value: u64) -> u64;
    fn labeled<S: AsRef<str>>(&self, tag: S, value: u64) -> String {
        format!("{}:{}", tag.as_ref(), self.evaluate(value))
    }
}
pub struct Multiplier(pub u64);
impl MetricRule for Multiplier {
    fn evaluate(&self, value: u64) -> u64 { value * self.0 }
}
""",
            "src/registry.rs": """
use crate::traits::MetricRule;
pub fn sum_rules(rules: &[Box<dyn MetricRule>], value: u64) -> u64 {
    rules.iter().map(|r| r.evaluate(value)).sum()
}
""",
        },
        {
            "src/traits.rs": """
pub trait MetricRule: Send + Sync {
    fn evaluate(&self, value: u64) -> u64;
    fn labeled<S: AsRef<str>>(&self, tag: S, value: u64) -> String
    where
        Self: Sized,
    {
        format!("{}:{}", tag.as_ref(), self.evaluate(value))
    }
}
pub struct Multiplier(pub u64);
impl MetricRule for Multiplier {
    fn evaluate(&self, value: u64) -> u64 { value * self.0 }
}
""",
        },
        """
use knurl_task::registry::sum_rules;
use knurl_task::traits::{MetricRule, Multiplier};
#[test]
fn test_sum_rules() {
    let rules: Vec<Box<dyn MetricRule>> = vec![Box::new(Multiplier(2)), Box::new(Multiplier(3))];
    assert_eq!(sum_rules(&rules, 5), 25);
    assert_eq!(Multiplier(2).labeled("k", 5), "k:10");
}
""",
    )

    add(
        "mf_trait_002", "cross_file_traits", "E0277",
        "Missing Send + Sync supertraits on Store trait used across threads in engine.rs",
        STD_CARGO_TOML,
        {
            "src/lib.rs": "pub mod store;\npub mod engine;\n",
            "src/store.rs": """
pub trait KeyStore {
    fn lookup(&self, key: &str) -> Option<u64>;
}
pub struct StaticStore(pub u64);
impl KeyStore for StaticStore {
    fn lookup(&self, key: &str) -> Option<u64> {
        if key.is_empty() { None } else { Some(self.0 + key.len() as u64) }
    }
}
""",
            "src/engine.rs": """
use std::sync::Arc;
use crate::store::KeyStore;
pub fn parallel_lookup(store: Arc<dyn KeyStore>, keys: Vec<String>) -> u64 {
    let mut handles = Vec::new();
    for k in keys {
        let s = Arc::clone(&store);
        handles.push(std::thread::spawn(move || s.lookup(&k).unwrap_or(0)));
    }
    handles.into_iter().map(|h| h.join().unwrap()).sum()
}
""",
        },
        {
            "src/store.rs": """
pub trait KeyStore: Send + Sync {
    fn lookup(&self, key: &str) -> Option<u64>;
}
pub struct StaticStore(pub u64);
impl KeyStore for StaticStore {
    fn lookup(&self, key: &str) -> Option<u64> {
        if key.is_empty() { None } else { Some(self.0 + key.len() as u64) }
    }
}
""",
        },
        """
use std::sync::Arc;
use knurl_task::engine::parallel_lookup;
use knurl_task::store::{KeyStore, StaticStore};
#[test]
fn test_parallel_lookup() {
    let s: Arc<dyn KeyStore> = Arc::new(StaticStore(10));
    assert_eq!(parallel_lookup(s, vec!["ab".into(), "cde".into()]), 25);
}
""",
    )

    add(
        "mf_trait_003", "cross_file_traits", "E0038",
        "Non-dyn-compatible Clone supertrait across policy.rs and router.rs",
        STD_CARGO_TOML,
        {
            "src/lib.rs": "pub mod policy;\npub mod router;\n",
            "src/policy.rs": """
pub trait RoutePolicy: Clone + Send + Sync {
    fn weight(&self) -> u32;
}
#[derive(Clone)]
pub struct FixedWeight(pub u32);
impl RoutePolicy for FixedWeight {
    fn weight(&self) -> u32 { self.0 }
}
""",
            "src/router.rs": """
use crate::policy::RoutePolicy;
pub fn clone_heaviest(policies: &[Box<dyn RoutePolicy>]) -> Option<Box<dyn RoutePolicy>> {
    policies.iter().max_by_key(|p| p.weight()).map(|p| Box::new((**p).clone()) as Box<dyn RoutePolicy>)
}
""",
        },
        {
            "src/policy.rs": """
pub trait RoutePolicy: Send + Sync {
    fn weight(&self) -> u32;
    fn clone_box(&self) -> Box<dyn RoutePolicy>;
}
#[derive(Clone)]
pub struct FixedWeight(pub u32);
impl RoutePolicy for FixedWeight {
    fn weight(&self) -> u32 { self.0 }
    fn clone_box(&self) -> Box<dyn RoutePolicy> { Box::new(self.clone()) }
}
""",
            "src/router.rs": """
use crate::policy::RoutePolicy;
pub fn clone_heaviest(policies: &[Box<dyn RoutePolicy>]) -> Option<Box<dyn RoutePolicy>> {
    policies.iter().max_by_key(|p| p.weight()).map(|p| p.clone_box())
}
""",
        },
        """
use knurl_task::policy::{FixedWeight, RoutePolicy};
use knurl_task::router::clone_heaviest;
#[test]
fn test_clone_heaviest() {
    let ps: Vec<Box<dyn RoutePolicy>> = vec![Box::new(FixedWeight(3)), Box::new(FixedWeight(9))];
    assert_eq!(clone_heaviest(&ps).unwrap().weight(), 9);
}
""",
    )

    add(
        "mf_trait_004", "cross_file_traits", "E0311",
        "GAT trait missing where Self: 'a across buffer.rs and consumer.rs",
        STD_CARGO_TOML,
        {
            "src/lib.rs": "pub mod buffer;\npub mod consumer;\n",
            "src/buffer.rs": """
pub trait RingSource {
    type Entry<'a>;
    fn get<'a>(&'a self, idx: usize) -> Option<Self::Entry<'a>>;
}
pub struct VecRing(pub Vec<String>);
impl RingSource for VecRing {
    type Entry<'a> = &'a str;
    fn get<'a>(&'a self, idx: usize) -> Option<Self::Entry<'a>> {
        self.0.get(idx).map(String::as_str)
    }
}
""",
            "src/consumer.rs": """
use crate::buffer::RingSource;
pub fn first_two<R: RingSource>(ring: &R) -> Option<(R::Entry<'_>, R::Entry<'_>)> {
    Some((ring.get(0)?, ring.get(1)?))
}
""",
        },
        {
            "src/buffer.rs": """
pub trait RingSource {
    type Entry<'a>
    where
        Self: 'a;
    fn get(&self, idx: usize) -> Option<Self::Entry<'_>>;
}
pub struct VecRing(pub Vec<String>);
impl RingSource for VecRing {
    type Entry<'a> = &'a str where Self: 'a;
    fn get(&self, idx: usize) -> Option<Self::Entry<'_>> {
        self.0.get(idx).map(String::as_str)
    }
}
""",
        },
        """
use knurl_task::buffer::VecRing;
use knurl_task::consumer::first_two;
#[test]
fn test_gat_multifile() {
    let r = VecRing(vec!["alpha".into(), "beta".into()]);
    assert_eq!(first_two(&r), Some(("alpha", "beta")));
}
""",
    )

    add(
        "mf_trait_005", "cross_file_traits", "E0277",
        "Hash/Eq/Ord missing on domain key in key.rs used in BTreeMap/HashSet in cache.rs",
        STD_CARGO_TOML,
        {
            "src/lib.rs": "pub mod key;\npub mod cache;\n",
            "src/key.rs": """
#[derive(Debug, Clone)]
pub struct ShardKey {
    pub tenant: String,
    pub partition: u16,
}
""",
            "src/cache.rs": """
use std::collections::{BTreeMap, HashSet};
use crate::key::ShardKey;
pub fn index_unique(items: Vec<(ShardKey, u64)>) -> (usize, BTreeMap<ShardKey, u64>) {
    let mut seen = HashSet::new();
    let mut map = BTreeMap::new();
    for (k, v) in items {
        seen.insert(k.clone());
        *map.entry(k).or_insert(0) += v;
    }
    (seen.len(), map)
}
""",
        },
        {
            "src/key.rs": """
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ShardKey {
    pub tenant: String,
    pub partition: u16,
}
""",
        },
        """
use knurl_task::cache::index_unique;
use knurl_task::key::ShardKey;
#[test]
fn test_key_traits() {
    let k1 = ShardKey { tenant: "a".into(), partition: 1 };
    let k2 = ShardKey { tenant: "b".into(), partition: 2 };
    let (uniq, map) = index_unique(vec![(k1.clone(), 4), (k1.clone(), 6), (k2, 3)]);
    assert_eq!(uniq, 2);
    assert_eq!(map.get(&k1), Some(&10));
}
""",
    )

    # ------------------------------------------------------------------
    # 2. CROSS-FILE LIFETIMES (5 tasks)
    # ------------------------------------------------------------------
    add(
        "mf_lt_001", "cross_file_lifetimes", "E0499",
        "Cursor borrow lifetime tied to &mut self in cursor.rs blocking multi-token collect in parser.rs",
        STD_CARGO_TOML,
        {
            "src/lib.rs": "pub mod cursor;\npub mod parser;\n",
            "src/cursor.rs": """
pub struct TokenCursor<'a> {
    tokens: &'a [&'a str],
    idx: usize,
}
impl<'a> TokenCursor<'a> {
    pub fn new(tokens: &'a [&'a str]) -> Self { Self { tokens, idx: 0 } }
    pub fn next_token<'b>(&'b mut self) -> Option<&'b str> {
        let tok = *self.tokens.get(self.idx)?;
        self.idx += 1;
        Some(tok)
    }
}
""",
            "src/parser.rs": """
use crate::cursor::TokenCursor;
pub fn take_pair<'a>(cur: &mut TokenCursor<'a>) -> Option<(&'a str, &'a str)> {
    let a = cur.next_token()?;
    let b = cur.next_token()?;
    Some((a, b))
}
""",
        },
        {
            "src/cursor.rs": """
pub struct TokenCursor<'a> {
    tokens: &'a [&'a str],
    idx: usize,
}
impl<'a> TokenCursor<'a> {
    pub fn new(tokens: &'a [&'a str]) -> Self { Self { tokens, idx: 0 } }
    pub fn next_token(&mut self) -> Option<&'a str> {
        let tok = *self.tokens.get(self.idx)?;
        self.idx += 1;
        Some(tok)
    }
}
""",
        },
        """
use knurl_task::cursor::TokenCursor;
use knurl_task::parser::take_pair;
#[test]
fn test_take_pair() {
    let toks = ["let", "x", "=", "1"];
    let mut c = TokenCursor::new(&toks);
    assert_eq!(take_pair(&mut c), Some(("let", "x")));
}
""",
    )

    add(
        "mf_lt_002", "cross_file_lifetimes", "E0515",
        "Returning borrowed &str from local String across norm.rs and index.rs -> Cow",
        STD_CARGO_TOML,
        {
            "src/lib.rs": "pub mod norm;\npub mod index;\n",
            "src/norm.rs": """
use std::borrow::Cow;
pub fn canonical_tag(raw: &str) -> Cow<'_, str> {
    if raw.bytes().all(|b| !b.is_ascii_uppercase()) {
        Cow::Borrowed(raw)
    } else {
        let lower = raw.to_ascii_lowercase();
        Cow::Borrowed(lower.as_str())
    }
}
""",
            "src/index.rs": """
use crate::norm::canonical_tag;
pub fn count_matching(tags: &[&str], target: &str) -> usize {
    let want = canonical_tag(target);
    tags.iter().filter(|t| canonical_tag(t) == want).count()
}
""",
        },
        {
            "src/norm.rs": """
use std::borrow::Cow;
pub fn canonical_tag(raw: &str) -> Cow<'_, str> {
    if raw.bytes().all(|b| !b.is_ascii_uppercase()) {
        Cow::Borrowed(raw)
    } else {
        Cow::Owned(raw.to_ascii_lowercase())
    }
}
""",
        },
        """
use knurl_task::index::count_matching;
#[test]
fn test_canonical_tag() {
    assert_eq!(count_matching(&["Rust", "rust", "Go", "RUST"], "rust"), 3);
}
""",
    )

    add(
        "mf_lt_003", "cross_file_lifetimes", "E0621",
        "Missing lifetime link between query slice and returned reference across ast.rs and query.rs",
        STD_CARGO_TOML,
        {
            "src/lib.rs": "pub mod ast;\npub mod query;\n",
            "src/ast.rs": """
pub struct Doc<'a> {
    pub title: &'a str,
    pub body: &'a str,
}
""",
            "src/query.rs": """
use crate::ast::Doc;
pub fn pick_non_empty<'a>(doc: &Doc<'a>, fallback: &str) -> &'a str {
    if !doc.title.is_empty() {
        doc.title
    } else if !doc.body.is_empty() {
        doc.body
    } else {
        fallback
    }
}
""",
        },
        {
            "src/query.rs": """
use crate::ast::Doc;
pub fn pick_non_empty<'a>(doc: &Doc<'a>, fallback: &'a str) -> &'a str {
    if !doc.title.is_empty() {
        doc.title
    } else if !doc.body.is_empty() {
        doc.body
    } else {
        fallback
    }
}
""",
        },
        """
use knurl_task::ast::Doc;
use knurl_task::query::pick_non_empty;
#[test]
fn test_pick_non_empty() {
    let d = Doc { title: "", body: "" };
    assert_eq!(pick_non_empty(&d, "untitled"), "untitled");
    let d2 = Doc { title: "hi", body: "world" };
    assert_eq!(pick_non_empty(&d2, "untitled"), "hi");
}
""",
    )

    add(
        "mf_lt_004", "cross_file_lifetimes", "E0309",
        "Generic T missing + 'a outlives bound across view.rs and format.rs",
        STD_CARGO_TOML,
        {
            "src/lib.rs": "pub mod view;\npub mod format;\n",
            "src/view.rs": """
use std::fmt::Display;
pub struct LabeledBox<'a> {
    pub label: &'a str,
    pub inner: Box<dyn Display + 'a>,
}
pub fn make_labeled<'a, T: Display>(label: &'a str, value: T) -> LabeledBox<'a> {
    LabeledBox { label, inner: Box::new(value) }
}
""",
            "src/format.rs": """
use std::fmt::Display;
use crate::view::make_labeled;
pub fn render_pair<'a, T: Display + 'a>(label: &'a str, value: T) -> String {
    let lb = make_labeled(label, value);
    format!("{}={}", lb.label, lb.inner)
}
""",
        },
        {
            "src/view.rs": """
use std::fmt::Display;
pub struct LabeledBox<'a> {
    pub label: &'a str,
    pub inner: Box<dyn Display + 'a>,
}
pub fn make_labeled<'a, T: Display + 'a>(label: &'a str, value: T) -> LabeledBox<'a> {
    LabeledBox { label, inner: Box::new(value) }
}
""",
        },
        """
use knurl_task::format::render_pair;
#[test]
fn test_render_pair() {
    let n = 42u32;
    assert_eq!(render_pair("ans", &n), "ans=42");
}
""",
    )

    add(
        "mf_lt_005", "cross_file_lifetimes", "E0597",
        "HRTB closure bound needed in filter.rs when invoked on temporary Strings in pipeline.rs",
        STD_CARGO_TOML,
        {
            "src/lib.rs": "pub mod filter;\npub mod pipeline;\n",
            "src/filter.rs": """
pub fn count_prefixed<'a, F>(items: &[String], prefix: &str, pred: F) -> usize
where
    F: Fn(&'a str) -> bool,
{
    items
        .iter()
        .filter(|s| {
            let combined = format!("{prefix}:{s}");
            pred(combined.as_str())
        })
        .count()
}
""",
            "src/pipeline.rs": """
use crate::filter::count_prefixed;
pub fn count_long(items: &[String], prefix: &str, min_len: usize) -> usize {
    count_prefixed(items, prefix, |s| s.len() >= min_len)
}
""",
        },
        {
            "src/filter.rs": """
pub fn count_prefixed<F>(items: &[String], prefix: &str, pred: F) -> usize
where
    F: for<'a> Fn(&'a str) -> bool,
{
    items
        .iter()
        .filter(|s| {
            let combined = format!("{prefix}:{s}");
            pred(combined.as_str())
        })
        .count()
}
""",
        },
        """
use knurl_task::pipeline::count_long;
#[test]
fn test_hrtb_multifile() {
    let items = vec!["a".into(), "hello".into(), "world!".into()];
    assert_eq!(count_long(&items, "p", 7), 2);
}
""",
    )

    # ------------------------------------------------------------------
    # 3. CROSS-FILE ASYNC TOKIO (5 tasks)
    # ------------------------------------------------------------------
    add(
        "mf_tok_001", "cross_file_async_tokio", "future_not_send",
        "std::sync::MutexGuard held across .await in worker.rs using state from state.rs",
        TOKIO_CARGO_TOML,
        {
            "src/lib.rs": "pub mod state;\npub mod worker;\n",
            "src/state.rs": """
use std::sync::{Arc, Mutex};
#[derive(Clone, Default)]
pub struct SharedLog {
    pub entries: Arc<Mutex<Vec<String>>>,
}
""",
            "src/worker.rs": """
use tokio::task;
use crate::state::SharedLog;
pub async fn append_and_count(log: SharedLog, item: String) -> usize {
    task::spawn(async move {
        let mut guard = log.entries.lock().unwrap();
        guard.push(item);
        task::yield_now().await;
        guard.len()
    })
    .await
    .unwrap()
}
""",
        },
        {
            "src/worker.rs": """
use tokio::task;
use crate::state::SharedLog;
pub async fn append_and_count(log: SharedLog, item: String) -> usize {
    task::spawn(async move {
        let len = {
            let mut guard = log.entries.lock().unwrap();
            guard.push(item);
            guard.len()
        };
        task::yield_now().await;
        len
    })
    .await
    .unwrap()
}
""",
        },
        """
use knurl_task::state::SharedLog;
use knurl_task::worker::append_and_count;
#[tokio::test]
async fn test_append_and_count() {
    let log = SharedLog::default();
    assert_eq!(append_and_count(log.clone(), "a".into()).await, 1);
    assert_eq!(append_and_count(log, "b".into()).await, 2);
}
""",
    )

    add(
        "mf_tok_002", "cross_file_async_tokio", "E0597",
        "Semaphore::acquire borrowed across tokio::spawn split between limiter.rs and runner.rs",
        TOKIO_CARGO_TOML,
        {
            "src/lib.rs": "pub mod limiter;\npub mod runner;\n",
            "src/limiter.rs": """
use std::sync::Arc;
use tokio::sync::Semaphore;
#[derive(Clone)]
pub struct RateLimiter {
    pub sem: Arc<Semaphore>,
}
impl RateLimiter {
    pub fn new(max: usize) -> Self { Self { sem: Arc::new(Semaphore::new(max)) } }
}
""",
            "src/runner.rs": """
use crate::limiter::RateLimiter;
pub async fn run_bounded(limiter: RateLimiter, nums: Vec<u64>) -> u64 {
    let mut handles = Vec::new();
    for n in nums {
        let permit = limiter.sem.acquire().await.unwrap();
        handles.push(tokio::spawn(async move {
            let _p = permit;
            n * 3
        }));
    }
    let mut sum = 0;
    for h in handles {
        sum += h.await.unwrap();
    }
    sum
}
""",
        },
        {
            "src/runner.rs": """
use std::sync::Arc;
use crate::limiter::RateLimiter;
pub async fn run_bounded(limiter: RateLimiter, nums: Vec<u64>) -> u64 {
    let mut handles = Vec::new();
    for n in nums {
        let permit = Arc::clone(&limiter.sem).acquire_owned().await.unwrap();
        handles.push(tokio::spawn(async move {
            let _p = permit;
            n * 3
        }));
    }
    let mut sum = 0;
    for h in handles {
        sum += h.await.unwrap();
    }
    sum
}
""",
        },
        """
use knurl_task::limiter::RateLimiter;
use knurl_task::runner::run_bounded;
#[tokio::test]
async fn test_run_bounded() {
    let lim = RateLimiter::new(2);
    assert_eq!(run_bounded(lim, vec![2, 4, 6]).await, 36);
}
""",
    )

    add(
        "mf_tok_003", "cross_file_async_tokio", "E0521",
        "tokio::spawn capturing &self in scheduler.rs using config from config.rs",
        TOKIO_CARGO_TOML,
        {
            "src/lib.rs": "pub mod config;\npub mod scheduler;\n",
            "src/config.rs": """
#[derive(Clone)]
pub struct JobConfig {
    pub prefix: String,
    pub scale: u64,
}
""",
            "src/scheduler.rs": """
use tokio::task::JoinSet;
use crate::config::JobConfig;
pub struct Scheduler {
    pub cfg: JobConfig,
}
impl Scheduler {
    pub async fn run_all(&self, inputs: Vec<u64>) -> Vec<String> {
        let mut set = JoinSet::new();
        for x in inputs {
            set.spawn(async move {
                format!("{}:{}", self.cfg.prefix, x * self.cfg.scale)
            });
        }
        let mut out = Vec::new();
        while let Some(res) = set.join_next().await {
            out.push(res.unwrap());
        }
        out.sort();
        out
    }
}
""",
        },
        {
            "src/scheduler.rs": """
use tokio::task::JoinSet;
use crate::config::JobConfig;
pub struct Scheduler {
    pub cfg: JobConfig,
}
impl Scheduler {
    pub async fn run_all(&self, inputs: Vec<u64>) -> Vec<String> {
        let mut set = JoinSet::new();
        let scale = self.cfg.scale;
        for x in inputs {
            let prefix = self.cfg.prefix.clone();
            set.spawn(async move {
                format!("{prefix}:{}", x * scale)
            });
        }
        let mut out = Vec::new();
        while let Some(res) = set.join_next().await {
            out.push(res.unwrap());
        }
        out.sort();
        out
    }
}
""",
        },
        """
use knurl_task::config::JobConfig;
use knurl_task::scheduler::Scheduler;
#[tokio::test]
async fn test_scheduler() {
    let s = Scheduler { cfg: JobConfig { prefix: "job".into(), scale: 2 } };
    assert_eq!(s.run_all(vec![3, 1]).await, vec!["job:2", "job:6"]);
}
""",
    )

    add(
        "mf_tok_004", "cross_file_async_tokio", "E0277",
        "Async trait boxed future missing + Send in handler.rs called via tokio::spawn in server.rs",
        TOKIO_CARGO_TOML,
        {
            "src/lib.rs": "pub mod handler;\npub mod server;\n",
            "src/handler.rs": """
use std::future::Future;
use std::pin::Pin;
pub trait RpcHandler: Send + Sync {
    fn call(&self, payload: u64) -> Pin<Box<dyn Future<Output = u64> + '_>>;
}
pub struct AddTen;
impl RpcHandler for AddTen {
    fn call(&self, payload: u64) -> Pin<Box<dyn Future<Output = u64> + '_>> {
        Box::pin(async move { payload + 10 })
    }
}
""",
            "src/server.rs": """
use std::sync::Arc;
use crate::handler::RpcHandler;
pub async fn dispatch(h: Arc<dyn RpcHandler>, req: u64) -> u64 {
    tokio::spawn(async move { h.call(req).await }).await.unwrap()
}
""",
        },
        {
            "src/handler.rs": """
use std::future::Future;
use std::pin::Pin;
pub trait RpcHandler: Send + Sync {
    fn call(&self, payload: u64) -> Pin<Box<dyn Future<Output = u64> + Send + '_>>;
}
pub struct AddTen;
impl RpcHandler for AddTen {
    fn call(&self, payload: u64) -> Pin<Box<dyn Future<Output = u64> + Send + '_>> {
        Box::pin(async move { payload + 10 })
    }
}
""",
        },
        """
use std::sync::Arc;
use knurl_task::handler::{AddTen, RpcHandler};
use knurl_task::server::dispatch;
#[tokio::test]
async fn test_dispatch() {
    let h: Arc<dyn RpcHandler> = Arc::new(AddTen);
    assert_eq!(dispatch(h, 7).await, 17);
}
""",
    )

    add(
        "mf_tok_005", "cross_file_async_tokio", "E0277",
        "Unpinned Sleep future polled via &mut in tokio::select! loop across channel.rs and drainer.rs",
        TOKIO_CARGO_TOML,
        {
            "src/lib.rs": "pub mod channel;\npub mod drainer;\n",
            "src/channel.rs": """
use tokio::sync::mpsc;
pub async fn preload(items: Vec<u64>) -> mpsc::Receiver<u64> {
    let (tx, rx) = mpsc::channel(items.len().max(1));
    for v in items {
        tx.send(v).await.unwrap();
    }
    rx
}
""",
            "src/drainer.rs": """
use tokio::sync::mpsc;
use tokio::time::{sleep, Duration};
pub async fn drain_budget(mut rx: mpsc::Receiver<u64>, ms: u64) -> Vec<u64> {
    let timer = sleep(Duration::from_millis(ms));
    let mut out = Vec::new();
    loop {
        tokio::select! {
            _ = &mut timer => break,
            msg = rx.recv() => match msg {
                Some(v) => out.push(v),
                None => break,
            }
        }
    }
    out
}
""",
        },
        {
            "src/drainer.rs": """
use tokio::sync::mpsc;
use tokio::time::{sleep, Duration};
pub async fn drain_budget(mut rx: mpsc::Receiver<u64>, ms: u64) -> Vec<u64> {
    let timer = sleep(Duration::from_millis(ms));
    tokio::pin!(timer);
    let mut out = Vec::new();
    loop {
        tokio::select! {
            _ = &mut timer => break,
            msg = rx.recv() => match msg {
                Some(v) => out.push(v),
                None => break,
            }
        }
    }
    out
}
""",
        },
        """
use knurl_task::channel::preload;
use knurl_task::drainer::drain_budget;
#[tokio::test]
async fn test_drain_budget() {
    let rx = preload(vec![10, 20, 30]).await;
    assert_eq!(drain_budget(rx, 200).await, vec![10, 20, 30]);
}
""",
    )

    # ------------------------------------------------------------------
    # 4. CROSS-FILE ERRORS & SERDE (5 tasks)
    # ------------------------------------------------------------------
    add(
        "mf_err_001", "cross_file_errors_serde", "E0119",
        "Duplicate #[from] ParseIntError in error.rs used by parser.rs",
        ERRORS_CARGO_TOML,
        {
            "src/lib.rs": "pub mod error;\npub mod parser;\n",
            "src/error.rs": """
use std::num::ParseIntError;
use thiserror::Error;
#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("invalid port: {0}")]
    BadPort(#[from] ParseIntError),
    #[error("invalid retries: {0}")]
    BadRetries(#[from] ParseIntError),
}
""",
            "src/parser.rs": """
use crate::error::ConfigError;
pub fn parse_settings(port: &str, retries: &str) -> Result<(u16, u8), ConfigError> {
    let p = port.parse::<u16>().map_err(ConfigError::BadPort)?;
    let r = retries.parse::<u8>().map_err(ConfigError::BadRetries)?;
    Ok((p, r))
}
""",
        },
        {
            "src/error.rs": """
use std::num::ParseIntError;
use thiserror::Error;
#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("invalid port: {0}")]
    BadPort(#[source] ParseIntError),
    #[error("invalid retries: {0}")]
    BadRetries(#[source] ParseIntError),
}
""",
        },
        """
use knurl_task::error::ConfigError;
use knurl_task::parser::parse_settings;
#[test]
fn test_parse_settings() {
    assert_eq!(parse_settings("8080", "3").unwrap(), (8080, 3));
    assert!(matches!(parse_settings("x", "3"), Err(ConfigError::BadPort(_))));
    assert!(matches!(parse_settings("8080", "y"), Err(ConfigError::BadRetries(_))));
}
""",
    )

    add(
        "mf_err_002", "cross_file_errors_serde", "E0597",
        "Generic Deserialize<'a> instead of DeserializeOwned across models.rs and codec.rs",
        SERDE_CARGO_TOML,
        {
            "src/lib.rs": "pub mod models;\npub mod codec;\n",
            "src/models.rs": """
use serde::{Deserialize, Serialize};
#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub id: String,
    pub count: u64,
}
""",
            "src/codec.rs": """
use serde::Deserialize;
pub fn decode_trimmed<'a, T: Deserialize<'a>>(raw: &str) -> Result<T, serde_json::Error> {
    let clean = raw.trim().to_string();
    serde_json::from_str(&clean)
}
""",
        },
        {
            "src/codec.rs": """
use serde::de::DeserializeOwned;
pub fn decode_trimmed<T: DeserializeOwned>(raw: &str) -> Result<T, serde_json::Error> {
    let clean = raw.trim().to_string();
    serde_json::from_str(&clean)
}
""",
        },
        """
use knurl_task::codec::decode_trimmed;
use knurl_task::models::Record;
#[test]
fn test_decode_trimmed() {
    let r: Record = decode_trimmed(r#" {"id":"k1","count":9} "#).unwrap();
    assert_eq!(r, Record { id: "k1".into(), count: 9 });
}
""",
    )

    add(
        "mf_err_003", "cross_file_errors_serde", "E0277",
        "Missing Serialize/Deserialize derives on tagged DTO enum in dto.rs used by wire.rs",
        SERDE_CARGO_TOML,
        {
            "src/lib.rs": "pub mod dto;\npub mod wire;\n",
            "src/dto.rs": """
use serde::{Deserialize, Serialize};
#[derive(Debug, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WireMsg {
    Ping { seq: u64 },
    Data { key: String, #[serde(default)] weight: u32 },
}
""",
            "src/wire.rs": """
use crate::dto::WireMsg;
pub fn roundtrip(msg: &WireMsg) -> Result<WireMsg, serde_json::Error> {
    let s = serde_json::to_string(msg)?;
    serde_json::from_str(&s)
}
""",
        },
        {
            "src/dto.rs": """
use serde::{Deserialize, Serialize};
#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WireMsg {
    Ping { seq: u64 },
    Data { key: String, #[serde(default)] weight: u32 },
}
""",
        },
        """
use knurl_task::dto::WireMsg;
use knurl_task::wire::roundtrip;
#[test]
fn test_wire_roundtrip() {
    let m = WireMsg::Data { key: "k".into(), weight: 5 };
    assert_eq!(roundtrip(&m).unwrap(), m);
    let m2: WireMsg = serde_json::from_str(r#"{"type":"data","key":"a"}"#).unwrap();
    assert_eq!(m2, WireMsg::Data { key: "a".into(), weight: 0 });
}
""",
    )

    add(
        "mf_err_004", "cross_file_errors_serde", "E0521",
        "Non-'static borrowed error in lexer.rs propagated into anyhow::Result in loader.rs",
        ERRORS_CARGO_TOML,
        {
            "src/lib.rs": "pub mod lexer;\npub mod loader;\n",
            "src/lexer.rs": """
use std::fmt;
#[derive(Debug)]
pub struct LexErr<'a>(pub &'a str);
impl fmt::Display for LexErr<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, "bad token: {}", self.0) }
}
impl std::error::Error for LexErr<'_> {}
pub fn check_ident(s: &str) -> Result<usize, LexErr<'_>> {
    if s.is_empty() || s.contains(' ') { Err(LexErr(s)) } else { Ok(s.len()) }
}
""",
            "src/loader.rs": """
use anyhow::Result;
use crate::lexer::check_ident;
pub fn validate_name(input: &str) -> Result<usize> {
    let len = check_ident(input)?;
    Ok(len)
}
""",
        },
        {
            "src/loader.rs": """
use anyhow::{anyhow, Result};
use crate::lexer::check_ident;
pub fn validate_name(input: &str) -> Result<usize> {
    let len = check_ident(input).map_err(|e| anyhow!("{e}"))?;
    Ok(len)
}
""",
        },
        """
use knurl_task::loader::validate_name;
#[test]
fn test_validate_name() {
    assert_eq!(validate_name("knurl").unwrap(), 5);
    assert!(validate_name("bad name").is_err());
}
""",
    )

    add(
        "mf_err_005", "cross_file_errors_serde", "E0599",
        "Missing anyhow::Context import + custom thiserror bridge across error.rs and client.rs",
        COMMON_CARGO_TOML,
        {
            "src/lib.rs": "pub mod error;\npub mod client;\n",
            "src/error.rs": """
use serde::Deserialize;
#[derive(Debug, Deserialize)]
pub struct Payload {
    pub name: String,
    pub score: u64,
}
""",
            "src/client.rs": """
use anyhow::Result;
use crate::error::Payload;
pub fn load_score(json: &str) -> Result<(String, u64)> {
    let p: Payload = serde_json::from_str(json).context("invalid payload json")?;
    Ok((p.name, p.score))
}
""",
        },
        {
            "src/client.rs": """
use anyhow::{Context, Result};
use crate::error::Payload;
pub fn load_score(json: &str) -> Result<(String, u64)> {
    let p: Payload = serde_json::from_str(json).context("invalid payload json")?;
    Ok((p.name, p.score))
}
""",
        },
        """
use knurl_task::client::load_score;
#[test]
fn test_load_score() {
    assert_eq!(load_score(r#"{"name":"rust","score":99}"#).unwrap(), ("rust".into(), 99));
    assert!(load_score("bad").unwrap_err().to_string().contains("invalid payload json"));
}
""",
    )

    # ------------------------------------------------------------------
    # 5. CROSS-FILE OWNERSHIP & BORROWING (5 tasks)
    # ------------------------------------------------------------------
    add(
        "mf_own_001", "cross_file_ownership", "E0507",
        "Moving owned Vec/String out of &mut self in buffer.rs called by flush.rs",
        STD_CARGO_TOML,
        {
            "src/lib.rs": "pub mod buffer;\npub mod flush;\n",
            "src/buffer.rs": """
pub struct WriteBuffer {
    pub tag: String,
    pub lines: Vec<String>,
}
impl WriteBuffer {
    pub fn take_all(&mut self) -> (String, Vec<String>) {
        let t = self.tag;
        let ls = self.lines;
        self.tag = String::new();
        self.lines = Vec::new();
        (t, ls)
    }
}
""",
            "src/flush.rs": """
use crate::buffer::WriteBuffer;
pub fn flush_summary(buf: &mut WriteBuffer) -> String {
    let (tag, lines) = buf.take_all();
    format!("{tag}:{}", lines.join(","))
}
""",
        },
        {
            "src/buffer.rs": """
pub struct WriteBuffer {
    pub tag: String,
    pub lines: Vec<String>,
}
impl WriteBuffer {
    pub fn take_all(&mut self) -> (String, Vec<String>) {
        let t = std::mem::take(&mut self.tag);
        let ls = std::mem::take(&mut self.lines);
        (t, ls)
    }
}
""",
        },
        """
use knurl_task::buffer::WriteBuffer;
use knurl_task::flush::flush_summary;
#[test]
fn test_flush_summary() {
    let mut b = WriteBuffer { tag: "log".into(), lines: vec!["a".into(), "b".into()] };
    assert_eq!(flush_summary(&mut b), "log:a,b");
    assert!(b.tag.is_empty() && b.lines.is_empty());
}
""",
    )

    add(
        "mf_own_002", "cross_file_ownership", "E0499",
        "Double mutable slice index borrow across math.rs and ops.rs -> split_at_mut",
        STD_CARGO_TOML,
        {
            "src/lib.rs": "pub mod math;\npub mod ops;\n",
            "src/math.rs": """
pub fn combine_pair(a: &mut u64, b: &mut u64) -> u64 {
    *a += *b;
    *b *= 2;
    *a + *b
}
""",
            "src/ops.rs": """
use crate::math::combine_pair;
pub fn update_indices(data: &mut [u64], i: usize, j: usize) -> Option<u64> {
    if i >= data.len() || j >= data.len() || i == j {
        return None;
    }
    Some(combine_pair(&mut data[i], &mut data[j]))
}
""",
        },
        {
            "src/ops.rs": """
use crate::math::combine_pair;
pub fn update_indices(data: &mut [u64], i: usize, j: usize) -> Option<u64> {
    if i >= data.len() || j >= data.len() || i == j {
        return None;
    }
    let (a, b) = if i < j {
        let (left, right) = data.split_at_mut(j);
        (&mut left[i], &mut right[0])
    } else {
        let (left, right) = data.split_at_mut(i);
        (&mut right[0], &mut left[j])
    };
    Some(combine_pair(a, b))
}
""",
        },
        """
use knurl_task::ops::update_indices;
#[test]
fn test_update_indices() {
    let mut d = [3, 5, 7];
    assert_eq!(update_indices(&mut d, 0, 2), Some(10 + 14));
    assert_eq!(d, [10, 5, 14]);
}
""",
    )

    add(
        "mf_own_003", "cross_file_ownership", "E0502",
        "Overlapping immutable/mutable HashMap borrows across stats.rs and agg.rs",
        STD_CARGO_TOML,
        {
            "src/lib.rs": "pub mod stats;\npub mod agg;\n",
            "src/stats.rs": """
use std::collections::HashMap;
#[derive(Default)]
pub struct BucketStats {
    pub map: HashMap<String, Vec<u64>>,
}
""",
            "src/agg.rs": """
use crate::stats::BucketStats;
pub fn record_sorted(stats: &mut BucketStats, key: &str, val: u64) -> usize {
    if !stats.map.contains_key(key) {
        stats.map.insert(key.to_string(), Vec::new());
    }
    let immut = stats.map.get(key).unwrap();
    let mut_vec = stats.map.get_mut(key).unwrap();
    mut_vec.push(val);
    if immut.len() >= 1 {
        mut_vec.sort_unstable();
    }
    mut_vec.len()
}
""",
        },
        {
            "src/agg.rs": """
use crate::stats::BucketStats;
pub fn record_sorted(stats: &mut BucketStats, key: &str, val: u64) -> usize {
    let vec = stats.map.entry(key.to_string()).or_default();
    let had_items = !vec.is_empty();
    vec.push(val);
    if had_items {
        vec.sort_unstable();
    }
    vec.len()
}
""",
        },
        """
use knurl_task::agg::record_sorted;
use knurl_task::stats::BucketStats;
#[test]
fn test_record_sorted() {
    let mut st = BucketStats::default();
    assert_eq!(record_sorted(&mut st, "k", 9), 1);
    assert_eq!(record_sorted(&mut st, "k", 2), 2);
    assert_eq!(st.map.get("k"), Some(&vec![2, 9]));
}
""",
    )

    add(
        "mf_own_004", "cross_file_ownership", "E0373",
        "Factory closure capturing local String without move in factory.rs used by checker.rs",
        STD_CARGO_TOML,
        {
            "src/lib.rs": "pub mod factory;\npub mod checker;\n",
            "src/factory.rs": """
pub fn prefix_checker(ns: &str) -> Box<dyn Fn(&str) -> bool> {
    let full = format!("{ns}::");
    Box::new(|candidate: &str| candidate.starts_with(&full))
}
""",
            "src/checker.rs": """
use crate::factory::prefix_checker;
pub fn filter_namespace<'a>(ns: &str, items: &[&'a str]) -> Vec<&'a str> {
    let pred = prefix_checker(ns);
    items.iter().copied().filter(|s| pred(s)).collect()
}
""",
        },
        {
            "src/factory.rs": """
pub fn prefix_checker(ns: &str) -> Box<dyn Fn(&str) -> bool> {
    let full = format!("{ns}::");
    Box::new(move |candidate: &str| candidate.starts_with(&full))
}
""",
        },
        """
use knurl_task::checker::filter_namespace;
#[test]
fn test_filter_namespace() {
    assert_eq!(filter_namespace("core", &["core::a", "net::b", "core::c"]), vec!["core::a", "core::c"]);
}
""",
    )

    add(
        "mf_own_005", "cross_file_ownership", "E0603",
        "Private submodule/struct field visibility mismatch across internal.rs, api.rs, and lib.rs",
        STD_CARGO_TOML,
        {
            "src/lib.rs": "mod internal;\npub mod api;\n",
            "src/internal.rs": """
struct Counter {
    value: u64,
}
impl Counter {
    fn new(v: u64) -> Self { Self { value: v } }
    fn inc(&mut self, by: u64) -> u64 { self.value += by; self.value }
}
""",
            "src/api.rs": """
use crate::internal::Counter;
pub fn step_counter(start: u64, delta: u64) -> u64 {
    let mut c = Counter::new(start);
    c.inc(delta)
}
""",
        },
        {
            "src/internal.rs": """
pub(crate) struct Counter {
    value: u64,
}
impl Counter {
    pub(crate) fn new(v: u64) -> Self { Self { value: v } }
    pub(crate) fn inc(&mut self, by: u64) -> u64 { self.value += by; self.value }
}
""",
        },
        """
use knurl_task::api::step_counter;
#[test]
fn test_step_counter() {
    assert_eq!(step_counter(10, 5), 15);
}
""",
    )

    # ------------------------------------------------------------------
    # 6. CROSS-FILE GENERICS & ITERTOOLS (5 tasks)
    # ------------------------------------------------------------------
    add(
        "mf_gen_001", "cross_file_generics", "E0277",
        "Generic flattened serde envelope missing Serialize + DeserializeOwned across env.rs and io.rs",
        SERDE_CARGO_TOML,
        {
            "src/lib.rs": "pub mod env;\npub mod io;\n",
            "src/env.rs": """
use serde::{Deserialize, Serialize};
#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct Envelope<T> {
    pub version: u32,
    #[serde(flatten)]
    pub payload: T,
}
""",
            "src/io.rs": """
use crate::env::Envelope;
pub fn clone_via_json<T>(env: &Envelope<T>) -> Result<Envelope<T>, serde_json::Error> {
    let s = serde_json::to_string(env)?;
    serde_json::from_str(&s)
}
""",
        },
        {
            "src/io.rs": """
use serde::de::DeserializeOwned;
use serde::Serialize;
use crate::env::Envelope;
pub fn clone_via_json<T: Serialize + DeserializeOwned>(
    env: &Envelope<T>,
) -> Result<Envelope<T>, serde_json::Error> {
    let s = serde_json::to_string(env)?;
    serde_json::from_str(&s)
}
""",
        },
        """
use serde::{Deserialize, Serialize};
use knurl_task::env::Envelope;
use knurl_task::io::clone_via_json;
#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Body { name: String }
#[test]
fn test_clone_via_json() {
    let e = Envelope { version: 2, payload: Body { name: "knurl".into() } };
    assert_eq!(clone_via_json(&e).unwrap(), e);
}
""",
    )

    add(
        "mf_gen_002", "cross_file_generics", "E0308",
        "Itertools tuple_windows borrowing &u64 vs u64 across metrics.rs and report.rs",
        ITERTOOLS_CARGO_TOML,
        {
            "src/lib.rs": "pub mod metrics;\npub mod report;\n",
            "src/metrics.rs": """
use itertools::Itertools;
pub fn max_step(vals: &[u64]) -> u64 {
    vals.iter().tuple_windows().map(|(a, b)| b.abs_diff(a)).max().unwrap_or(0)
}
""",
            "src/report.rs": """
use crate::metrics::max_step;
pub fn format_peak(name: &str, vals: &[u64]) -> String {
    format!("{name}:peak={}", max_step(vals))
}
""",
        },
        {
            "src/metrics.rs": """
use itertools::Itertools;
pub fn max_step(vals: &[u64]) -> u64 {
    vals.iter().copied().tuple_windows().map(|(a, b)| b.abs_diff(a)).max().unwrap_or(0)
}
""",
        },
        """
use knurl_task::report::format_peak;
#[test]
fn test_format_peak() {
    assert_eq!(format_peak("cpu", &[10, 45, 30]), "cpu:peak=35");
}
""",
    )

    add(
        "mf_gen_003", "cross_file_generics", "E0382",
        "Itertools unique+sorted consuming Vec before reading len across clean.rs and summary.rs",
        ITERTOOLS_CARGO_TOML,
        {
            "src/lib.rs": "pub mod clean;\npub mod summary;\n",
            "src/clean.rs": """
use itertools::Itertools;
pub fn dedup_csv(items: Vec<String>) -> (usize, String) {
    let csv = items.into_iter().unique().sorted().join(",");
    (items.len(), csv)
}
""",
            "src/summary.rs": """
use crate::clean::dedup_csv;
pub fn describe(items: Vec<String>) -> String {
    let (raw_n, csv) = dedup_csv(items);
    format!("n={raw_n};[{csv}]")
}
""",
        },
        {
            "src/clean.rs": """
use itertools::Itertools;
pub fn dedup_csv(items: Vec<String>) -> (usize, String) {
    let raw_n = items.len();
    let csv = items.into_iter().unique().sorted().join(",");
    (raw_n, csv)
}
""",
        },
        """
use knurl_task::summary::describe;
#[test]
fn test_describe() {
    assert_eq!(describe(vec!["b".into(), "a".into(), "b".into()]), "n=3;[a,b]");
}
""",
    )

    add(
        "mf_gen_004", "cross_file_generics", "E0277",
        "Missing From<Inner> or Into bound across domain.rs and convert.rs",
        STD_CARGO_TOML,
        {
            "src/lib.rs": "pub mod domain;\npub mod convert;\n",
            "src/domain.rs": """
#[derive(Debug, PartialEq)]
pub struct Score(pub u64);
impl From<u32> for Score {
    fn from(v: u32) -> Self { Self(u64::from(v)) }
}
""",
            "src/convert.rs": """
use crate::domain::Score;
pub fn sum_scores<T>(items: Vec<T>) -> Score {
    let total = items.into_iter().map(|x| Score::from(x).0).sum();
    Score(total)
}
""",
        },
        {
            "src/convert.rs": """
use crate::domain::Score;
pub fn sum_scores<T: Into<Score>>(items: Vec<T>) -> Score {
    let total = items.into_iter().map(|x| x.into().0).sum();
    Score(total)
}
""",
        },
        """
use knurl_task::convert::sum_scores;
use knurl_task::domain::Score;
#[test]
fn test_sum_scores() {
    assert_eq!(sum_scores(vec![2u32, 5u32, 8u32]), Score(15));
}
""",
    )

    add(
        "mf_gen_005", "cross_file_generics", "E0505",
        "Move while borrowed across builder.rs and meta.rs",
        STD_CARGO_TOML,
        {
            "src/lib.rs": "pub mod meta;\npub mod builder;\n",
            "src/meta.rs": """
#[derive(Debug, PartialEq)]
pub struct Artifact {
    pub raw: String,
    pub trimmed_len: usize,
}
""",
            "src/builder.rs": """
use crate::meta::Artifact;
pub fn make_artifact(raw: String) -> Artifact {
    let s = raw.trim();
    Artifact { raw, trimmed_len: s.len() }
}
""",
        },
        {
            "src/builder.rs": """
use crate::meta::Artifact;
pub fn make_artifact(raw: String) -> Artifact {
    let trimmed_len = raw.trim().len();
    Artifact { raw, trimmed_len }
}
""",
        },
        """
use knurl_task::builder::make_artifact;
use knurl_task::meta::Artifact;
#[test]
fn test_make_artifact() {
    assert_eq!(make_artifact("  ok  ".into()), Artifact { raw: "  ok  ".into(), trimmed_len: 2 });
}
""",
    )

    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify Phase 2 locked 30-task multi-file Rust eval suite.")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data" / "eval_rust_multifile_v1.jsonl")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET_DIR)
    args = parser.parse_args()

    tasks = build_multifile_eval_tasks()
    slots = prepare_worker_target_dirs(args.target_dir, num_workers=args.workers)
    q: queue.Queue[Path] = queue.Queue()
    for s in slots:
        q.put(s)

    def _verify(task: MultiFileRustTask) -> tuple[bool, MultiFileRustTask, str]:
        slot = q.get()
        try:
            compiled, stderr = capture_multifile_compiler_error(task, target_dir=slot)
            if compiled:
                return False, task, "broken_files unexpectedly compiled"
            task.compiler_error = stderr
            res = verify_multifile_candidate(task, task.reference_files, target_dir=slot, run_clippy=True)
            if not (res.compile_pass and res.tests_pass and res.clippy_clean and not res.anti_cheat_triggered):
                return False, task, f"ref failed: cmp={res.compile_pass} tst={res.tests_pass} clp={res.clippy_clean} err={res.check_stderr[:200]} {res.clippy_stderr[:200]}"
            return True, task, f"{res.verify_seconds:.2f}s"
        finally:
            q.put(slot)

    t0 = time.perf_counter()
    print(f"[multifile_eval] Verifying {len(tasks)} multi-file crates across {args.workers} workers ...", flush=True)
    verified: list[MultiFileRustTask] = []
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, (ok, t, msg) in enumerate(ex.map(_verify, tasks), 1):
            if ok:
                verified.append(t)
            else:
                failures.append(f"{t.task_id}: {msg}")
            if not ok or i % 10 == 0 or i == len(tasks):
                print(f"  [{i:02d}/{len(tasks):02d}] {'OK' if ok else 'FAIL'} {t.task_id} ({t.category}) {msg[:110]}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for t in verified:
            f.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")

    print(f"\n[multifile_eval] Wrote {len(verified)}/{len(tasks)} verified multi-file crates -> {args.output} in {time.perf_counter()-t0:.1f}s")
    print(f"[multifile_eval] Categories: {dict(Counter(t.category for t in verified))}")
    if failures:
        for fl in failures:
            print(f"  - {fl}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
