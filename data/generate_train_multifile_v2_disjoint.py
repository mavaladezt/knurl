"""Generate & compiler-verify 12 brand-new, structurally disjoint multi-file Rust
training families (`data/sft_multifile_v2_disjoint.jsonl`, 12 families x 15 themes = 180 crates).

Strictly enforces ZERO crate-level AND ZERO file-level AST-skeleton overlap against
`data/eval_rust_multifile_v1.jsonl`, 100% Apache-2.0, and offline `cargo check` /
`cargo test` / `cargo clippy --lib -- -D warnings` verification.
"""

from __future__ import annotations

import argparse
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

from data.cargo_templates import ERRORS_CARGO_TOML, SERDE_CARGO_TOML, STD_CARGO_TOML, TOKIO_CARGO_TOML
from data.generate_train_parametric import DOMAIN_THEMES, DomainTheme
from eval.run_multifile_eval import build_multifile_messages
from verifier.multifile_sandbox import (
    MultiFileRustTask,
    capture_multifile_compiler_error,
    verify_multifile_candidate,
)
from verifier.parallel import prepare_worker_target_dirs
from verifier.rust_sandbox import DEFAULT_TARGET_DIR

RUST_KW = {
    "fn", "let", "mut", "pub", "struct", "enum", "impl", "trait", "for", "in",
    "where", "use", "mod", "type", "const", "static", "async", "await", "move",
    "ref", "return", "if", "else", "match", "loop", "while", "break", "continue",
    "as", "dyn", "self", "Self", "super", "crate",
}


def rust_skeleton(code: str) -> str:
    code = re.sub(r"//.*", "", code)
    code = re.sub(r'"(?:\\.|[^"\\])*"', '"S"', code)
    code = re.sub(r"\b\d+\b", "0", code)
    code = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", lambda m: m.group(0) if m.group(0) in RUST_KW else "ID", code)
    return re.sub(r"\s+", " ", code).strip()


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
        source="knurl_multifile_v2_disjoint",
        license="Apache-2.0",
    )
    return task, {k: v.strip() + "\n" for k, v in patch.items()}


# 1. Cross-file trait: orphan rule / newtype wrapper + Display across display.rs & domain.rs
def dj_tr_newtype(t: DomainTheme):
    st = f"{t.entity}Summary"
    broken = {
        "src/lib.rs": "pub mod model;\npub mod render;\n",
        "src/model.rs": f"""
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {st} {{
    pub label: String,
    pub total: u64,
}}
""",
        "src/render.rs": f"""
use std::fmt;
use crate::model::{st};

impl fmt::Display for Vec<{st}> {{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {{
        let parts: Vec<String> = self.iter().map(|s| format!("{{}}:{{}}", s.label, s.total)).collect();
        write!(f, "{{}}", parts.join(","))
    }}
}}

pub fn format_{t.item}_list(items: Vec<{st}>) -> String {{
    format!("{{}}", items)
}}
""",
    }
    patch = {
        "src/render.rs": f"""
use std::fmt;
use crate::model::{st};

pub struct {st}List(pub Vec<{st}>);

impl fmt::Display for {st}List {{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {{
        let parts: Vec<String> = self.0.iter().map(|s| format!("{{}}:{{}}", s.label, s.total)).collect();
        write!(f, "{{}}", parts.join(","))
    }}
}}

pub fn format_{t.item}_list(items: Vec<{st}>) -> String {{
    format!("{{}}", {st}List(items))
}}
""",
    }
    test = f"""
use knurl_task::model::{st};
use knurl_task::render::format_{t.item}_list;
#[test]
fn test_newtype_fmt() {{
    let xs = vec![
        {st} {{ label: "{t.words[0]}".into(), total: {t.nums[0]} }},
        {st} {{ label: "{t.words[1]}".into(), total: {t.nums[1]} }},
    ];
    assert_eq!(format_{t.item}_list(xs), "{t.words[0]}:{t.nums[0]},{t.words[1]}:{t.nums[1]}");
}}
"""
    return _mf("dj_tr_newtype", t, "cross_file_traits", "E0117", "Orphan rule Display impl on foreign Vec", STD_CARGO_TOML, broken, patch, test)


# 2. Cross-file trait: missing FromStr + bound mismatch across parse.rs & ops.rs
def dj_tr_fromstr(t: DomainTheme):
    st = f"{t.entity}Token"
    broken = {
        "src/lib.rs": "pub mod token;\npub mod batch;\n",
        "src/token.rs": f"""
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {st} {{
    pub key: String,
    pub weight: u32,
}}
""",
        "src/batch.rs": f"""
use std::str::FromStr;
use crate::token::{st};

pub fn parse_{t.item}_csv(raw: &str) -> Result<Vec<{st}>, String> {{
    raw.split(',').filter(|s| !s.is_empty()).map({st}::from_str).collect()
}}
""",
    }
    patch = {
        "src/token.rs": f"""
use std::str::FromStr;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {st} {{
    pub key: String,
    pub weight: u32,
}}

impl FromStr for {st} {{
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {{
        let (k, w) = s.split_once(':').ok_or_else(|| format!("bad token: {{s}}"))?;
        let weight = w.parse::<u32>().map_err(|e| e.to_string())?;
        Ok(Self {{ key: k.to_string(), weight }})
    }}
}}
""",
    }
    test = f"""
use knurl_task::batch::parse_{t.item}_csv;
#[test]
fn test_fromstr_csv() {{
    let out = parse_{t.item}_csv("{t.words[0]}:{t.nums[0]},{t.words[1]}:{t.nums[1]}").unwrap();
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].key, "{t.words[0]}");
    assert_eq!(out[1].weight, {t.nums[1]});
}}
"""
    return _mf("dj_tr_fromstr", t, "cross_file_traits", "E0599", "Implement FromStr in token module for batch parser", STD_CARGO_TOML, broken, patch, test)


# 3. Cross-file lifetimes: Cow<'a, str> borrowing across normalize.rs & index.rs
def dj_lt_cow(t: DomainTheme):
    st = f"{t.entity}Entry"
    broken = {
        "src/lib.rs": "pub mod entry;\npub mod norm;\n",
        "src/entry.rs": f"""
use std::borrow::Cow;

#[derive(Debug, PartialEq, Eq)]
pub struct {st}<'a> {{
    pub name: Cow<'a, str>,
    pub score: usize,
}}
""",
        "src/norm.rs": f"""
use std::borrow::Cow;
use crate::entry::{st};

pub fn make_{t.item}_entry<'a>(input: &'a str, upper: bool) -> {st}<'a> {{
    let name = if upper {{
        let owned = input.to_uppercase();
        Cow::Borrowed(owned.as_str())
    }} else {{
        Cow::Borrowed(input)
    }};
    {st} {{ name, score: input.len() }}
}}
""",
    }
    patch = {
        "src/norm.rs": f"""
use std::borrow::Cow;
use crate::entry::{st};

pub fn make_{t.item}_entry<'a>(input: &'a str, upper: bool) -> {st}<'a> {{
    let name = if upper {{
        Cow::Owned(input.to_uppercase())
    }} else {{
        Cow::Borrowed(input)
    }};
    {st} {{ name, score: input.len() }}
}}
""",
    }
    test = f"""
use knurl_task::norm::make_{t.item}_entry;
#[test]
fn test_cow_entry() {{
    let e1 = make_{t.item}_entry("{t.words[0]}", false);
    assert_eq!(e1.name, "{t.words[0]}");
    let e2 = make_{t.item}_entry("{t.words[1]}", true);
    assert_eq!(e2.name, "{t.words[1]}".to_uppercase());
}}
"""
    return _mf("dj_lt_cow", t, "cross_file_lifetimes", "E0515", "Returning Cow::Borrowed referencing local String", STD_CARGO_TOML, broken, patch, test)


# 4. Cross-file lifetimes: custom Iterator yielding borrowed slices from a multi-file scanner
def dj_lt_iter(t: DomainTheme):
    st = f"{t.entity}Splitter"
    broken = {
        "src/lib.rs": "pub mod split;\npub mod collect;\n",
        "src/split.rs": f"""
pub struct {st}<'a> {{
    rest: &'a str,
    delim: char,
}}

impl<'a> {st}<'a> {{
    pub fn new(src: &'a str, delim: char) -> Self {{
        Self {{ rest: src, delim }}
    }}
}}

impl<'a> Iterator for {st}<'a> {{
    type Item = &'static str;
    fn next(&mut self) -> Option<Self::Item> {{
        if self.rest.is_empty() {{
            return None;
        }}
        match self.rest.find(self.delim) {{
            Some(pos) => {{
                let head = &self.rest[..pos];
                self.rest = &self.rest[pos + self.delim.len_utf8()..];
                Some(head)
            }}
            None => {{
                let head = self.rest;
                self.rest = "";
                Some(head)
            }}
        }}
    }}
}}
""",
        "src/collect.rs": f"""
use crate::split::{st};

pub fn count_{t.item}_segments(src: &str, delim: char) -> usize {{
    {st}::new(src, delim).filter(|p| !p.is_empty()).count()
}}
""",
    }
    patch = {
        "src/split.rs": f"""
pub struct {st}<'a> {{
    rest: &'a str,
    delim: char,
}}

impl<'a> {st}<'a> {{
    pub fn new(src: &'a str, delim: char) -> Self {{
        Self {{ rest: src, delim }}
    }}
}}

impl<'a> Iterator for {st}<'a> {{
    type Item = &'a str;
    fn next(&mut self) -> Option<Self::Item> {{
        if self.rest.is_empty() {{
            return None;
        }}
        match self.rest.find(self.delim) {{
            Some(pos) => {{
                let head = &self.rest[..pos];
                self.rest = &self.rest[pos + self.delim.len_utf8()..];
                Some(head)
            }}
            None => {{
                let head = self.rest;
                self.rest = "";
                Some(head)
            }}
        }}
    }}
}}
""",
    }
    test = f"""
use knurl_task::collect::count_{t.item}_segments;
#[test]
fn test_splitter() {{
    assert_eq!(count_{t.item}_segments("{t.words[0]}|{t.words[1]}|{t.words[2]}", '|'), 3);
    assert_eq!(count_{t.item}_segments("", '|'), 0);
}}
"""
    return _mf("dj_lt_iter", t, "cross_file_lifetimes", "E0495", "Iterator Item uses 'static instead of 'a lifetime", STD_CARGO_TOML, broken, patch, test)


# 5. Cross-file async tokio: mpsc channel Send/move + JoinSet across producer.rs & consumer.rs
def dj_tok_mpsc(t: DomainTheme):
    st = f"{t.entity}Msg"
    broken = {
        "src/lib.rs": "pub mod msg;\npub mod pipe;\n",
        "src/msg.rs": f"""
#[derive(Debug, Clone)]
pub struct {st} {{
    pub id: u64,
    pub payload: String,
}}
""",
        "src/pipe.rs": f"""
use tokio::sync::mpsc;
use crate::msg::{st};

pub async fn run_{t.item}_pipeline(inputs: Vec<String>) -> Vec<u64> {{
    let (tx, mut rx) = mpsc::channel::<{st}>(16);
    let handle = tokio::spawn(async {{
        for (idx, p) in inputs.into_iter().enumerate() {{
            let _ = tx.send({st} {{ id: (idx as u64) + 1, payload: p }}).await;
        }}
    }});
    let mut ids = Vec::new();
    while let Some(m) = rx.recv().await {{
        ids.push(m.id + m.payload.len() as u64);
    }}
    let _ = handle.await;
    ids
}}
""",
    }
    patch = {
        "src/pipe.rs": f"""
use tokio::sync::mpsc;
use crate::msg::{st};

pub async fn run_{t.item}_pipeline(inputs: Vec<String>) -> Vec<u64> {{
    let (tx, mut rx) = mpsc::channel::<{st}>(16);
    let handle = tokio::spawn(async move {{
        for (idx, p) in inputs.into_iter().enumerate() {{
            let _ = tx.send({st} {{ id: (idx as u64) + 1, payload: p }}).await;
        }}
    }});
    let mut ids = Vec::new();
    while let Some(m) = rx.recv().await {{
        ids.push(m.id + m.payload.len() as u64);
    }}
    let _ = handle.await;
    ids
}}
""",
    }
    test = f"""
use knurl_task::pipe::run_{t.item}_pipeline;
#[tokio::test]
async fn test_mpsc_pipeline() {{
    let out = run_{t.item}_pipeline(vec!["{t.words[0]}".into(), "{t.words[1]}".into()]).await;
    assert_eq!(out, vec![1 + "{t.words[0]}".len() as u64, 2 + "{t.words[1]}".len() as u64]);
}}
"""
    return _mf("dj_tok_mpsc", t, "cross_file_async_tokio", "E0373", "tokio::spawn async block borrows tx and inputs without move", TOKIO_CARGO_TOML, broken, patch, test)


# 6. Cross-file async tokio: RwLock across await in cache.rs & service.rs
def dj_tok_rwlock(t: DomainTheme):
    st = f"{t.entity}Cache"
    broken = {
        "src/lib.rs": "pub mod cache;\npub mod service;\n",
        "src/cache.rs": f"""
use std::collections::HashMap;
use std::sync::RwLock;

pub struct {st} {{
    pub inner: RwLock<HashMap<String, u64>>,
}}

impl {st} {{
    pub fn new() -> Self {{
        Self {{ inner: RwLock::new(HashMap::new()) }}
    }}
}}

impl Default for {st} {{
    fn default() -> Self {{
        Self::new()
    }}
}}
""",
        "src/service.rs": f"""
use std::sync::Arc;
use crate::cache::{st};

pub async fn get_or_compute_{t.item}(cache: Arc<{st}>, key: String, val: u64) -> u64 {{
    let guard = cache.inner.read().unwrap();
    if let Some(&v) = guard.get(&key) {{
        return v;
    }}
    tokio::task::yield_now().await;
    drop(guard);
    let mut w = cache.inner.write().unwrap();
    *w.entry(key).or_insert(val)
}}

pub fn assert_send<T: Send>(_t: T) {{}}
""",
    }
    patch = {
        "src/service.rs": f"""
use std::sync::Arc;
use crate::cache::{st};

pub async fn get_or_compute_{t.item}(cache: Arc<{st}>, key: String, val: u64) -> u64 {{
    {{
        let guard = cache.inner.read().unwrap();
        if let Some(&v) = guard.get(&key) {{
            return v;
        }}
    }}
    tokio::task::yield_now().await;
    let mut w = cache.inner.write().unwrap();
    *w.entry(key).or_insert(val)
}}

pub fn assert_send<T: Send>(_t: T) {{}}
""",
    }
    test = f"""
use std::sync::Arc;
use knurl_task::cache::{st};
use knurl_task::service::{{assert_send, get_or_compute_{t.item}}};
#[tokio::test]
async fn test_rwlock_send() {{
    let c = Arc::new({st}::new());
    let fut = get_or_compute_{t.item}(Arc::clone(&c), "{t.words[0]}".into(), {t.nums[0]});
    assert_send(fut);
    let v = get_or_compute_{t.item}(c, "{t.words[0]}".into(), {t.nums[0]}).await;
    assert_eq!(v, {t.nums[0]});
}}
"""
    return _mf("dj_tok_rwlock", t, "cross_file_async_tokio", "E0277", "std::sync::RwLockReadGuard held across await", TOKIO_CARGO_TOML, broken, patch, test)


# 7. Cross-file errors/serde: thiserror enum + missing #[from] conversion across error.rs & loader.rs
def dj_err_thiserror(t: DomainTheme):
    en = f"{t.entity}Error"
    broken = {
        "src/lib.rs": "pub mod err;\npub mod load;\n",
        "src/err.rs": f"""
use thiserror::Error;

#[derive(Debug, Error)]
pub enum {en} {{
    #[error("parse int failed: {{0}}")]
    BadInt(std::num::ParseIntError),
    #[error("missing field: {{0}}")]
    Missing(&'static str),
}}
""",
        "src/load.rs": f"""
use crate::err::{en};

pub fn load_{t.item}_pair(raw: &str) -> Result<(u64, u64), {en}> {{
    let (a, b) = raw.split_once('=').ok_or({en}::Missing("pair"))?;
    let x: u64 = a.trim().parse()?;
    let y: u64 = b.trim().parse()?;
    Ok((x, y))
}}
""",
    }
    patch = {
        "src/err.rs": f"""
use thiserror::Error;

#[derive(Debug, Error)]
pub enum {en} {{
    #[error("parse int failed: {{0}}")]
    BadInt(#[from] std::num::ParseIntError),
    #[error("missing field: {{0}}")]
    Missing(&'static str),
}}
""",
    }
    test = f"""
use knurl_task::load::load_{t.item}_pair;
#[test]
fn test_thiserror_from() {{
    assert_eq!(load_{t.item}_pair("{t.nums[0]} = {t.nums[1]}").unwrap(), ({t.nums[0]}, {t.nums[1]}));
    assert!(load_{t.item}_pair("bad").is_err());
}}
"""
    return _mf("dj_err_thiserror", t, "cross_file_errors_serde", "E0277", "Missing #[from] on thiserror enum variant", ERRORS_CARGO_TOML, broken, patch, test)


# 8. Cross-file errors/serde: serde flatten + missing Serialize/Deserialize derive on nested struct
def dj_srd_nested(t: DomainTheme):
    meta = f"{t.entity}Meta"
    rec = f"{t.entity}Envelope"
    broken = {
        "src/lib.rs": "pub mod meta;\npub mod codec;\n",
        "src/meta.rs": f"""
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {meta} {{
    pub tag: String,
    pub rev: u32,
}}
""",
        "src/codec.rs": f"""
use serde::{{Deserialize, Serialize}};
use crate::meta::{meta};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct {rec} {{
    pub id: u64,
    #[serde(flatten)]
    pub meta: {meta},
}}

pub fn roundtrip_{t.item}(env: &{rec}) -> Result<{rec}, serde_json::Error> {{
    let s = serde_json::to_string(env)?;
    serde_json::from_str(&s)
}}
""",
    }
    patch = {
        "src/meta.rs": f"""
use serde::{{Deserialize, Serialize}};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct {meta} {{
    pub tag: String,
    pub rev: u32,
}}
""",
    }
    test = f"""
use knurl_task::codec::{{roundtrip_{t.item}, {rec}}};
use knurl_task::meta::{meta};
#[test]
fn test_serde_nested() {{
    let e = {rec} {{ id: {t.nums[0]}, meta: {meta} {{ tag: "{t.words[0]}".into(), rev: 2 }} }};
    assert_eq!(roundtrip_{t.item}(&e).unwrap(), e);
}}
"""
    return _mf("dj_srd_nested", t, "cross_file_errors_serde", "E0277", "Nested flattened struct missing Serialize/Deserialize", SERDE_CARGO_TOML, broken, patch, test)


# 9. Cross-file ownership: BTreeMap entry API double mutable borrow across store.rs & ops.rs
def dj_own_btreemap(t: DomainTheme):
    st = f"{t.entity}Ledger"
    broken = {
        "src/lib.rs": "pub mod store;\npub mod ops;\n",
        "src/store.rs": f"""
use std::collections::BTreeMap;

pub struct {st} {{
    pub counts: BTreeMap<String, u64>,
}}

impl {st} {{
    pub fn new() -> Self {{
        Self {{ counts: BTreeMap::new() }}
    }}
}}

impl Default for {st} {{
    fn default() -> Self {{
        Self::new()
    }}
}}
""",
        "src/ops.rs": f"""
use crate::store::{st};

pub fn bump_{t.item}_total(ledger: &mut {st}, key: &str, delta: u64) -> u64 {{
    if let Some(v) = ledger.counts.get_mut(key) {{
        *v += delta;
        let total_keys = ledger.counts.len() as u64;
        *v + total_keys
    }} else {{
        ledger.counts.insert(key.to_string(), delta);
        delta + ledger.counts.len() as u64
    }}
}}
""",
    }
    patch = {
        "src/ops.rs": f"""
use crate::store::{st};

pub fn bump_{t.item}_total(ledger: &mut {st}, key: &str, delta: u64) -> u64 {{
    if let Some(v) = ledger.counts.get_mut(key) {{
        *v += delta;
        let updated = *v;
        let total_keys = ledger.counts.len() as u64;
        updated + total_keys
    }} else {{
        ledger.counts.insert(key.to_string(), delta);
        delta + ledger.counts.len() as u64
    }}
}}
""",
    }
    test = f"""
use knurl_task::ops::bump_{t.item}_total;
use knurl_task::store::{st};
#[test]
fn test_btreemap_borrow() {{
    let mut l = {st}::new();
    assert_eq!(bump_{t.item}_total(&mut l, "{t.words[0]}", {t.nums[0]}), {t.nums[0]} + 1);
    assert_eq!(bump_{t.item}_total(&mut l, "{t.words[0]}", {t.nums[1]}), {t.nums[0]} + {t.nums[1]} + 1);
}}
"""
    return _mf("dj_own_btreemap", t, "cross_file_ownership", "E0502", "Immutable len() borrow while mutable get_mut ref is live", STD_CARGO_TOML, broken, patch, test)


# 10. Cross-file ownership: moving non-Copy field out of &mut self in builder.rs & runner.rs
def dj_own_builder(t: DomainTheme):
    st = f"{t.entity}Plan"
    broken = {
        "src/lib.rs": "pub mod plan;\npub mod exec;\n",
        "src/plan.rs": f"""
#[derive(Debug, Clone)]
pub struct {st} {{
    pub title: String,
    pub steps: Vec<String>,
}}
""",
        "src/exec.rs": f"""
use crate::plan::{st};

pub fn drain_{t.item}_titles(plan: &mut {st}) -> Vec<String> {{
    let prefix = plan.title;
    plan.steps.drain(..).map(|s| format!("{{prefix}}:{{s}}")).collect()
}}
""",
    }
    patch = {
        "src/exec.rs": f"""
use crate::plan::{st};

pub fn drain_{t.item}_titles(plan: &mut {st}) -> Vec<String> {{
    let prefix = plan.title.clone();
    plan.steps.drain(..).map(|s| format!("{{prefix}}:{{s}}")).collect()
}}
""",
    }
    test = f"""
use knurl_task::exec::drain_{t.item}_titles;
use knurl_task::plan::{st};
#[test]
fn test_drain_titles() {{
    let mut p = {st} {{ title: "{t.domain}".into(), steps: vec!["{t.words[0]}".into(), "{t.words[1]}".into()] }};
    let out = drain_{t.item}_titles(&mut p);
    assert_eq!(out, vec!["{t.domain}:{t.words[0]}", "{t.domain}:{t.words[1]}"]);
    assert!(p.steps.is_empty());
}}
"""
    return _mf("dj_own_builder", t, "cross_file_ownership", "E0507", "Moving String field out of &mut struct", STD_CARGO_TOML, broken, patch, test)


# 11. Cross-file generics: PhantomData typestate transition across state.rs & machine.rs
def dj_gen_phantom(t: DomainTheme):
    st = f"{t.entity}Draft"
    broken = {
        "src/lib.rs": "pub mod marker;\npub mod draft;\n",
        "src/marker.rs": """
pub struct Unchecked;
pub struct Verified;
""",
        "src/draft.rs": f"""
use std::marker::PhantomData;
use crate::marker::{{Unchecked, Verified}};

pub struct {st}<S> {{
    pub body: String,
    pub weight: u64,
    _state: PhantomData<S>,
}}

impl {st}<Unchecked> {{
    pub fn open(body: String, weight: u64) -> Self {{
        Self {{ body, weight, _state: PhantomData }}
    }}

    pub fn verify(self) -> Result<{st}<Verified>, &'static str> {{
        if self.body.is_empty() {{
            return Err("empty body");
        }}
        Ok(self)
    }}
}}

impl {st}<Verified> {{
    pub fn summary(&self) -> String {{
        format!("{{}}#{{}}", self.body, self.weight)
    }}
}}
""",
    }
    patch = {
        "src/draft.rs": f"""
use std::marker::PhantomData;
use crate::marker::{{Unchecked, Verified}};

pub struct {st}<S> {{
    pub body: String,
    pub weight: u64,
    _state: PhantomData<S>,
}}

impl {st}<Unchecked> {{
    pub fn open(body: String, weight: u64) -> Self {{
        Self {{ body, weight, _state: PhantomData }}
    }}

    pub fn verify(self) -> Result<{st}<Verified>, &'static str> {{
        if self.body.is_empty() {{
            return Err("empty body");
        }}
        Ok({st} {{
            body: self.body,
            weight: self.weight,
            _state: PhantomData,
        }})
    }}
}}

impl {st}<Verified> {{
    pub fn summary(&self) -> String {{
        format!("{{}}#{{}}", self.body, self.weight)
    }}
}}
""",
    }
    test = f"""
use knurl_task::draft::{st};
#[test]
fn test_typestate() {{
    let d = {st}::open("{t.words[0]}".into(), {t.nums[0]}).verify().unwrap();
    assert_eq!(d.summary(), "{t.words[0]}#{t.nums[0]}");
}}
"""
    return _mf("dj_gen_phantom", t, "cross_file_generics", "E0308", "Typestate transition returning Self<Unchecked> instead of Self<Verified>", STD_CARGO_TOML, broken, patch, test)


# 12. Cross-file generics: missing Ord/Eq bounds on generic dedup-sort across key.rs & sort.rs
def dj_gen_ord(t: DomainTheme):
    st = f"{t.entity}Key"
    broken = {
        "src/lib.rs": "pub mod key;\npub mod rank;\n",
        "src/key.rs": f"""
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {st} {{
    pub priority: u32,
    pub name: String,
}}
""",
        "src/rank.rs": f"""
use std::collections::BTreeSet;
use crate::key::{st};

pub fn unique_sorted_{t.item}s<T: Ord>(items: Vec<T>) -> Vec<T> {{
    let set: BTreeSet<T> = items.into_iter().collect();
    set.into_iter().collect()
}}

pub fn rank_{t.item}_keys(keys: Vec<{st}>) -> Vec<{st}> {{
    unique_sorted_{t.item}s(keys)
}}
""",
    }
    patch = {
        "src/key.rs": f"""
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct {st} {{
    pub priority: u32,
    pub name: String,
}}
""",
    }
    test = f"""
use knurl_task::key::{st};
use knurl_task::rank::rank_{t.item}_keys;
#[test]
fn test_rank_keys() {{
    let ks = vec![
        {st} {{ priority: 2, name: "{t.words[1]}".into() }},
        {st} {{ priority: 1, name: "{t.words[0]}".into() }},
        {st} {{ priority: 1, name: "{t.words[0]}".into() }},
    ];
    let out = rank_{t.item}_keys(ks);
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].priority, 1);
}}
"""
    return _mf("dj_gen_ord", t, "cross_file_generics", "E0277", "Missing PartialOrd/Ord derive on key struct used in BTreeSet", STD_CARGO_TOML, broken, patch, test)


FAMILIES: list[Callable[[DomainTheme], tuple[MultiFileRustTask, dict[str, str]]]] = [
    dj_tr_newtype,
    dj_tr_fromstr,
    dj_lt_cow,
    dj_lt_iter,
    dj_tok_mpsc,
    dj_tok_rwlock,
    dj_err_thiserror,
    dj_srd_nested,
    dj_own_btreemap,
    dj_own_builder,
    dj_gen_phantom,
    dj_gen_ord,
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate & verify 12 structurally disjoint multi-file Rust families.")
    parser.add_argument("--themes", type=int, default=15, help="Number of domain themes per family (max 20).")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sft-out", type=Path, default=REPO_ROOT / "data" / "sft_multifile_v2_disjoint.jsonl")
    parser.add_argument("--eval-suite", type=Path, default=REPO_ROOT / "data" / "eval_rust_multifile_v1.jsonl")
    args = parser.parse_args()

    # Load locked multi-file eval skeletons (BOTH crate-level AND file-level!)
    eval_rows = [json.loads(l) for l in args.eval_suite.read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_crate_skels = {tuple(sorted(rust_skeleton(v) for v in r["broken_files"].values())) for r in eval_rows}
    eval_file_skels = {
        rust_skeleton(v)
        for r in eval_rows
        for v in r["broken_files"].values()
        if len(v.strip().splitlines()) >= 6
    }

    themes = DOMAIN_THEMES[: args.themes]
    candidates: list[tuple[MultiFileRustTask, dict[str, str]]] = []
    for fam in FAMILIES:
        for theme in themes:
            task, patch = fam(theme)
            c_sk = tuple(sorted(rust_skeleton(v) for v in task.broken_files.values()))
            if c_sk in eval_crate_skels:
                raise RuntimeError(f"Crate skeleton collision with eval: {task.task_id}")
            for fn, code in task.broken_files.items():
                if len(code.strip().splitlines()) >= 6 and rust_skeleton(code) in eval_file_skels:
                    raise RuntimeError(f"File skeleton collision with eval: {task.task_id} ({fn})")
            candidates.append((task, patch))

    print(f"[mf_v2_disjoint] Pre-check passed: {len(candidates)} tasks, 0 crate/file skeleton overlap with eval!", flush=True)

    target_dirs = prepare_worker_target_dirs(DEFAULT_TARGET_DIR, args.workers)
    td_q: queue.Queue[Path] = queue.Queue()
    for td in target_dirs:
        td_q.put(td)

    t0 = time.perf_counter()

    def _verify_one(item: tuple[MultiFileRustTask, dict[str, str]]) -> dict | None:
        task, patch = item
        td = td_q.get()
        try:
            compiled_ok, err = capture_multifile_compiler_error(task, target_dir=td)
            if compiled_ok or not err.strip():
                print(f"  [SKIP] {task.task_id}: compiled_ok={compiled_ok}", flush=True)
                return None
            task.compiler_error = err
            cand = "\n\n".join(f"<<<FILE {p}>>>\n{c.rstrip()}\n<<<END>>>" for p, c in sorted(patch.items()))
            ver = verify_multifile_candidate(task, cand, target_dir=td, run_clippy=True)
            if not (ver.compile_pass and ver.tests_pass and ver.clippy_clean and not ver.anti_cheat_triggered):
                print(f"  [FAIL] {task.task_id}: cmp={ver.compile_pass} tst={ver.tests_pass} clp={ver.clippy_clean} {str(ver.to_dict())[:240]}", flush=True)
                return None
            msgs = build_multifile_messages(task)
            msgs.append({"role": "assistant", "content": cand})
            return {
                "task_id": task.task_id,
                "family_id": "_".join(task.task_id.split("_")[:3]),
                "category": task.category,
                "error_code": task.error_code,
                "source": task.source,
                "license": task.license,
                "messages": msgs,
            }
        finally:
            td_q.put(td)

    sft_rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(_verify_one, candidates):
            if res is not None:
                sft_rows.append(res)

    args.sft_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.sft_out, "w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    cats = Counter(r["category"] for r in sft_rows)
    print(f"[mf_v2_disjoint] Verified {len(sft_rows)}/{len(candidates)} in {time.perf_counter()-t0:.1f}s -> {args.sft_out}", flush=True)
    print(f"[mf_v2_disjoint] Categories: {dict(sorted(cats.items()))}", flush=True)


if __name__ == "__main__":
    main()
