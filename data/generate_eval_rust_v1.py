"""Generate and compiler-verify the 50-task Milestone 1 Rust eval suite.

Every task is validated by `rustc`, `cargo test`, and `cargo clippy`:
  1. `broken_code` MUST fail `cargo check` (and match its declared error_code).
  2. `reference_solution` MUST compile cleanly, pass all locked integration tests,
     pass `cargo clippy --lib -- -D warnings`, and trigger zero anti-cheat rules.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from verifier.rust_sandbox import (
    DEFAULT_TARGET_DIR,
    RustTask,
    capture_compiler_error,
    load_rewards_config,
    verify_candidate,
)

STD_CARGO_TOML = """\
[package]
name = "knurl_task"
version = "0.1.0"
edition = "2021"
"""


def build_raw_tasks() -> list[RustTask]:
    """Return 50 distinct Rust compiler/borrow-checker repair tasks across 4 categories."""
    specs: list[dict[str, str]] = [
        # =====================================================================
        # CATEGORY 1: ownership_borrow (15 tasks)
        # =====================================================================
        {
            "task_id": "rust_own_001",
            "category": "ownership_borrow",
            "error_code": "E0382",
            "description": "Use of moved String when computing length after transfer",
            "broken_code": """\
pub fn tag_and_measure(prefix: &str, body: String) -> (String, usize) {
    let full = format!("{prefix}: {body}");
    let owned = full;
    let byte_len = full.len();
    (owned, byte_len)
}
""",
            "reference_solution": """\
pub fn tag_and_measure(prefix: &str, body: String) -> (String, usize) {
    let full = format!("{prefix}: {body}");
    let byte_len = full.len();
    (full, byte_len)
}
""",
            "test_code": """\
use knurl_task::tag_and_measure;

#[test]
fn test_tag_and_measure() {
    assert_eq!(tag_and_measure("INFO", "started".into()), ("INFO: started".into(), 13));
    assert_eq!(tag_and_measure("ERR", String::new()), ("ERR: ".into(), 5));
}
""",
        },
        {
            "task_id": "rust_own_002",
            "category": "ownership_borrow",
            "error_code": "E0382",
            "description": "Vec moved inside for-loop iteration instead of borrowing",
            "broken_code": """\
pub fn sum_and_count(values: Vec<i64>) -> (i64, usize) {
    let mut total = 0;
    for v in values {
        total += v;
    }
    (total, values.len())
}
""",
            "reference_solution": """\
pub fn sum_and_count(values: Vec<i64>) -> (i64, usize) {
    let mut total = 0;
    for v in &values {
        total += *v;
    }
    (total, values.len())
}
""",
            "test_code": """\
use knurl_task::sum_and_count;

#[test]
fn test_sum_and_count() {
    assert_eq!(sum_and_count(vec![10, -3, 5]), (12, 3));
    assert_eq!(sum_and_count(vec![]), (0, 0));
}
""",
        },
        {
            "task_id": "rust_own_003",
            "category": "ownership_borrow",
            "error_code": "E0382",
            "description": "Value moved in previous loop iteration when building formatted lines",
            "broken_code": """\
pub fn prefix_all(prefix: String, items: &[&str]) -> Vec<String> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let line = prefix + ":" + item;
        out.push(line);
    }
    out
}
""",
            "reference_solution": """\
pub fn prefix_all(prefix: String, items: &[&str]) -> Vec<String> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(format!("{prefix}:{item}"));
    }
    out
}
""",
            "test_code": """\
use knurl_task::prefix_all;

#[test]
fn test_prefix_all() {
    assert_eq!(
        prefix_all("pkg".into(), &["a", "b"]),
        vec!["pkg:a".to_string(), "pkg:b".to_string()]
    );
    assert!(prefix_all("x".into(), &[]).is_empty());
}
""",
        },
        {
            "task_id": "rust_own_004",
            "category": "ownership_borrow",
            "error_code": "E0382",
            "description": "Partial move of struct field prevents passing struct to helper",
            "broken_code": """\
pub struct Record {
    pub id: u32,
    pub label: String,
}

fn describe(rec: &Record) -> String {
    format!("#{} {}", rec.id, rec.label)
}

pub fn extract_and_describe(rec: Record) -> (String, String) {
    let label = rec.label;
    let desc = describe(&rec);
    (label, desc)
}
""",
            "reference_solution": """\
pub struct Record {
    pub id: u32,
    pub label: String,
}

fn describe(rec: &Record) -> String {
    format!("#{} {}", rec.id, rec.label)
}

pub fn extract_and_describe(rec: Record) -> (String, String) {
    let desc = describe(&rec);
    (rec.label, desc)
}
""",
            "test_code": """\
use knurl_task::{extract_and_describe, Record};

#[test]
fn test_extract_and_describe() {
    let r = Record { id: 7, label: "alpha".into() };
    assert_eq!(extract_and_describe(r), ("alpha".into(), "#7 alpha".into()));
}
""",
        },
        {
            "task_id": "rust_own_005",
            "category": "ownership_borrow",
            "error_code": "E0382",
            "description": "Closure captures String by move, breaking subsequent usage",
            "broken_code": """\
pub fn filter_with_tag(tag: String, entries: &[&str]) -> (String, Vec<String>) {
    let matches: Vec<String> = entries
        .iter()
        .filter(|e| e.contains(&tag))
        .map(move |e| format!("[{tag}] {e}"))
        .collect();
    (tag, matches)
}
""",
            "reference_solution": """\
pub fn filter_with_tag(tag: String, entries: &[&str]) -> (String, Vec<String>) {
    let tag_ref = tag.as_str();
    let matches: Vec<String> = entries
        .iter()
        .filter(|e| e.contains(tag_ref))
        .map(|e| format!("[{tag_ref}] {e}"))
        .collect();
    (tag, matches)
}
""",
            "test_code": """\
use knurl_task::filter_with_tag;

#[test]
fn test_filter_with_tag() {
    let (tag, res) = filter_with_tag("err".into(), &["ok", "err:io", "err:net"]);
    assert_eq!(tag, "err");
    assert_eq!(res, vec!["[err] err:io", "[err] err:net"]);
}
""",
        },
        {
            "task_id": "rust_own_006",
            "category": "ownership_borrow",
            "error_code": "E0502",
            "description": "Immutable borrow of Vec element stays active across push mutation",
            "broken_code": """\
pub fn append_first_if_positive(nums: &mut Vec<i32>) -> Option<i32> {
    if let Some(first) = nums.first() {
        if *first > 0 {
            nums.push(*first);
            return Some(*first);
        }
    }
    None
}
""",
            "reference_solution": """\
pub fn append_first_if_positive(nums: &mut Vec<i32>) -> Option<i32> {
    if let Some(&first) = nums.first() {
        if first > 0 {
            nums.push(first);
            return Some(first);
        }
    }
    None
}
""",
            "test_code": """\
use knurl_task::append_first_if_positive;

#[test]
fn test_append_first() {
    let mut v = vec![4, 1];
    assert_eq!(append_first_if_positive(&mut v), Some(4));
    assert_eq!(v, vec![4, 1, 4]);

    let mut neg = vec![-2, 5];
    assert_eq!(append_first_if_positive(&mut neg), None);
    assert_eq!(neg, vec![-2, 5]);
}
""",
        },
        {
            "task_id": "rust_own_007",
            "category": "ownership_borrow",
            "error_code": "E0502",
            "description": "HashMap immutable lookup stays active across mutable insert",
            "broken_code": """\
use std::collections::HashMap;

pub fn copy_or_default(map: &mut HashMap<String, String>, src: &str, dst: &str) -> usize {
    if let Some(val) = map.get(src) {
        map.insert(dst.to_string(), val.clone());
        val.len()
    } else {
        let fallback = "missing".to_string();
        let len = fallback.len();
        map.insert(dst.to_string(), fallback);
        len
    }
}
""",
            "reference_solution": """\
use std::collections::HashMap;

pub fn copy_or_default(map: &mut HashMap<String, String>, src: &str, dst: &str) -> usize {
    let val = map
        .get(src)
        .cloned()
        .unwrap_or_else(|| "missing".to_string());
    let len = val.len();
    map.insert(dst.to_string(), val);
    len
}
""",
            "test_code": """\
use std::collections::HashMap;
use knurl_task::copy_or_default;

#[test]
fn test_copy_or_default() {
    let mut m = HashMap::from([("a".into(), "hello".into())]);
    assert_eq!(copy_or_default(&mut m, "a", "b"), 5);
    assert_eq!(copy_or_default(&mut m, "z", "c"), 7);
    assert_eq!(m.get("b").map(String::as_str), Some("hello"));
    assert_eq!(m.get("c").map(String::as_str), Some("missing"));
}
""",
        },
        {
            "task_id": "rust_own_008",
            "category": "ownership_borrow",
            "error_code": "E0502",
            "description": "Mutable and immutable borrow conflict on struct method call",
            "broken_code": """\
pub struct Ledger {
    pub entries: Vec<i64>,
    pub total: i64,
}

impl Ledger {
    pub fn record(&mut self, amount: i64) {
        self.entries.push(amount);
        self.total += amount;
    }

    pub fn replay_positives(&mut self) {
        for amount in &self.entries {
            if *amount > 0 {
                self.record(*amount);
            }
        }
    }
}
""",
            "reference_solution": """\
pub struct Ledger {
    pub entries: Vec<i64>,
    pub total: i64,
}

impl Ledger {
    pub fn record(&mut self, amount: i64) {
        self.entries.push(amount);
        self.total += amount;
    }

    pub fn replay_positives(&mut self) {
        let positives: Vec<i64> = self.entries.iter().copied().filter(|&x| x > 0).collect();
        for amount in positives {
            self.record(amount);
        }
    }
}
""",
            "test_code": """\
use knurl_task::Ledger;

#[test]
fn test_ledger_replay() {
    let mut l = Ledger { entries: vec![10, -5, 3], total: 8 };
    l.replay_positives();
    assert_eq!(l.entries, vec![10, -5, 3, 10, 3]);
    assert_eq!(l.total, 21);
}
""",
        },
        {
            "task_id": "rust_own_009",
            "category": "ownership_borrow",
            "error_code": "E0502",
            "description": "Borrowing slice of String while mutating the String",
            "broken_code": """\
pub fn duplicate_prefix(s: &mut String, n: usize) {
    let prefix = &s[..n.min(s.len())];
    s.push_str(prefix);
}
""",
            "reference_solution": """\
pub fn duplicate_prefix(s: &mut String, n: usize) {
    let prefix = s[..n.min(s.len())].to_string();
    s.push_str(&prefix);
}
""",
            "test_code": """\
use knurl_task::duplicate_prefix;

#[test]
fn test_duplicate_prefix() {
    let mut s = "abcdef".to_string();
    duplicate_prefix(&mut s, 3);
    assert_eq!(s, "abcdefabc");
}
""",
        },
        {
            "task_id": "rust_own_010",
            "category": "ownership_borrow",
            "error_code": "E0597",
            "description": "Borrowed temporary String does not live long enough outside block",
            "broken_code": """\
pub fn normalized_first_word(input: &str) -> String {
    let word: &str;
    {
        let lowered = input.trim().to_lowercase();
        word = lowered.split_whitespace().next().unwrap_or("");
    }
    word.to_string()
}
""",
            "reference_solution": """\
pub fn normalized_first_word(input: &str) -> String {
    let lowered = input.trim().to_lowercase();
    lowered
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_string()
}
""",
            "test_code": """\
use knurl_task::normalized_first_word;

#[test]
fn test_normalized_first_word() {
    assert_eq!(normalized_first_word("  Hello World "), "hello");
    assert_eq!(normalized_first_word("   "), "");
}
""",
        },
        {
            "task_id": "rust_own_011",
            "category": "ownership_borrow",
            "error_code": "E0597",
            "description": "Storing references to loop-local Strings in a Vec",
            "broken_code": """\
pub fn join_numbered(items: &[&str]) -> String {
    let mut refs: Vec<&str> = Vec::new();
    for (idx, item) in items.iter().enumerate() {
        let formatted = format!("{idx}:{item}");
        refs.push(&formatted);
    }
    refs.join(", ")
}
""",
            "reference_solution": """\
pub fn join_numbered(items: &[&str]) -> String {
    items
        .iter()
        .enumerate()
        .map(|(idx, item)| format!("{idx}:{item}"))
        .collect::<Vec<_>>()
        .join(", ")
}
""",
            "test_code": """\
use knurl_task::join_numbered;

#[test]
fn test_join_numbered() {
    assert_eq!(join_numbered(&["a", "b", "c"]), "0:a, 1:b, 2:c");
    assert_eq!(join_numbered(&[]), "");
}
""",
        },
        {
            "task_id": "rust_own_012",
            "category": "ownership_borrow",
            "error_code": "E0505",
            "description": "Moving String into Vec while a slice borrow is still active",
            "broken_code": """\
pub fn store_and_first_char(bucket: &mut Vec<String>, text: String) -> Option<char> {
    let slice: &str = text.as_str();
    bucket.push(text);
    slice.chars().next()
}
""",
            "reference_solution": """\
pub fn store_and_first_char(bucket: &mut Vec<String>, text: String) -> Option<char> {
    let first = text.chars().next();
    bucket.push(text);
    first
}
""",
            "test_code": """\
use knurl_task::store_and_first_char;

#[test]
fn test_store_and_first_char() {
    let mut b = Vec::new();
    assert_eq!(store_and_first_char(&mut b, "rust".into()), Some('r'));
    assert_eq!(store_and_first_char(&mut b, String::new()), None);
    assert_eq!(b, vec!["rust".to_string(), String::new()]);
}
""",
        },
        {
            "task_id": "rust_own_013",
            "category": "ownership_borrow",
            "error_code": "E0505",
            "description": "Explicit drop of owned Vec while shared slice reference is used later",
            "broken_code": """\
pub fn head_and_tail_sum(data: Vec<i32>) -> i32 {
    let first = data.first().copied().unwrap_or(0);
    let last_ref = data.last();
    drop(data);
    first + last_ref.copied().unwrap_or(0)
}
""",
            "reference_solution": """\
pub fn head_and_tail_sum(data: Vec<i32>) -> i32 {
    let first = data.first().copied().unwrap_or(0);
    let last = data.last().copied().unwrap_or(0);
    first + last
}
""",
            "test_code": """\
use knurl_task::head_and_tail_sum;

#[test]
fn test_head_and_tail_sum() {
    assert_eq!(head_and_tail_sum(vec![3, 10, 7]), 10);
    assert_eq!(head_and_tail_sum(vec![5]), 10);
    assert_eq!(head_and_tail_sum(vec![]), 0);
}
""",
        },
        {
            "task_id": "rust_own_014",
            "category": "ownership_borrow",
            "error_code": "E0507",
            "description": "Cannot move Option<String> out of &mut self without take()",
            "broken_code": """\
pub struct MailBox {
    pending: Option<String>,
}

impl MailBox {
    pub fn new(msg: String) -> Self {
        Self { pending: Some(msg) }
    }

    pub fn take_message(&mut self) -> Option<String> {
        let msg = self.pending;
        self.pending = None;
        msg
    }
}
""",
            "reference_solution": """\
pub struct MailBox {
    pending: Option<String>,
}

impl MailBox {
    pub fn new(msg: String) -> Self {
        Self { pending: Some(msg) }
    }

    pub fn take_message(&mut self) -> Option<String> {
        self.pending.take()
    }
}
""",
            "test_code": """\
use knurl_task::MailBox;

#[test]
fn test_mailbox() {
    let mut mb = MailBox::new("hi".into());
    assert_eq!(mb.take_message(), Some("hi".into()));
    assert_eq!(mb.take_message(), None);
}
""",
        },
        {
            "task_id": "rust_own_015",
            "category": "ownership_borrow",
            "error_code": "E0499",
            "description": "Two simultaneous mutable borrows of slice elements via indexing",
            "broken_code": """\
pub fn add_left_to_right(nums: &mut [i32], i: usize, j: usize) {
    if i == j || i >= nums.len() || j >= nums.len() {
        return;
    }
    let left = &mut nums[i];
    let right = &mut nums[j];
    *right += *left;
    *left = 0;
}
""",
            "reference_solution": """\
pub fn add_left_to_right(nums: &mut [i32], i: usize, j: usize) {
    if i == j || i >= nums.len() || j >= nums.len() {
        return;
    }
    let val = nums[i];
    nums[j] += val;
    nums[i] = 0;
}
""",
            "test_code": """\
use knurl_task::add_left_to_right;

#[test]
fn test_add_left_to_right() {
    let mut a = [2, 5, 8];
    add_left_to_right(&mut a, 0, 2);
    assert_eq!(a, [0, 5, 10]);
    add_left_to_right(&mut a, 1, 1);
    assert_eq!(a, [0, 5, 10]);
}
""",
        },
        # =====================================================================
        # CATEGORY 2: lifetimes (12 tasks)
        # =====================================================================
        {
            "task_id": "rust_life_001",
            "category": "lifetimes",
            "error_code": "E0106",
            "description": "Missing lifetime parameter on function choosing between two &str inputs",
            "broken_code": """\
pub fn longer_str(a: &str, b: &str) -> &str {
    if a.len() >= b.len() {
        a
    } else {
        b
    }
}
""",
            "reference_solution": """\
pub fn longer_str<'a>(a: &'a str, b: &'a str) -> &'a str {
    if a.len() >= b.len() {
        a
    } else {
        b
    }
}
""",
            "test_code": """\
use knurl_task::longer_str;

#[test]
fn test_longer_str() {
    assert_eq!(longer_str("rust", "go"), "rust");
    assert_eq!(longer_str("hi", "hello"), "hello");
    assert_eq!(longer_str("ab", "cd"), "ab");
}
""",
        },
        {
            "task_id": "rust_life_002",
            "category": "lifetimes",
            "error_code": "E0106",
            "description": "Struct holding borrowed &str fields without lifetime annotation",
            "broken_code": """\
pub struct KeyValue {
    pub key: &str,
    pub value: &str,
}

pub fn parse_kv(line: &str) -> Option<KeyValue> {
    let (k, v) = line.split_once('=')?;
    Some(KeyValue {
        key: k.trim(),
        value: v.trim(),
    })
}
""",
            "reference_solution": """\
pub struct KeyValue<'a> {
    pub key: &'a str,
    pub value: &'a str,
}

pub fn parse_kv(line: &str) -> Option<KeyValue<'_>> {
    let (k, v) = line.split_once('=')?;
    Some(KeyValue {
        key: k.trim(),
        value: v.trim(),
    })
}
""",
            "test_code": """\
use knurl_task::parse_kv;

#[test]
fn test_parse_kv() {
    let kv = parse_kv(" host = localhost ").unwrap();
    assert_eq!(kv.key, "host");
    assert_eq!(kv.value, "localhost");
    assert!(parse_kv("invalid").is_none());
}
""",
        },
        {
            "task_id": "rust_life_003",
            "category": "lifetimes",
            "error_code": "E0621",
            "description": "Explicit lifetime required on fallback parameter returned alongside input",
            "broken_code": """\
pub fn first_non_empty<'a>(primary: &'a str, fallback: &str) -> &'a str {
    if primary.trim().is_empty() {
        fallback
    } else {
        primary
    }
}
""",
            "reference_solution": """\
pub fn first_non_empty<'a>(primary: &'a str, fallback: &'a str) -> &'a str {
    if primary.trim().is_empty() {
        fallback
    } else {
        primary
    }
}
""",
            "test_code": """\
use knurl_task::first_non_empty;

#[test]
fn test_first_non_empty() {
    assert_eq!(first_non_empty("  ", "default"), "default");
    assert_eq!(first_non_empty("ok", "default"), "ok");
}
""",
        },
        {
            "task_id": "rust_life_004",
            "category": "lifetimes",
            "error_code": "E0106",
            "description": "Missing lifetime on slice window selector returning reference to one of two slices",
            "broken_code": """\
pub fn denser_slice(a: &[i32], b: &[i32]) -> &[i32] {
    let sum_a: i32 = a.iter().sum();
    let sum_b: i32 = b.iter().sum();
    if sum_a >= sum_b {
        a
    } else {
        b
    }
}
""",
            "reference_solution": """\
pub fn denser_slice<'a>(a: &'a [i32], b: &'a [i32]) -> &'a [i32] {
    let sum_a: i32 = a.iter().sum();
    let sum_b: i32 = b.iter().sum();
    if sum_a >= sum_b {
        a
    } else {
        b
    }
}
""",
            "test_code": """\
use knurl_task::denser_slice;

#[test]
fn test_denser_slice() {
    assert_eq!(denser_slice(&[1, 2], &[5]), &[5]);
    assert_eq!(denser_slice(&[3, 3], &[1, 2]), &[3, 3]);
}
""",
        },
        {
            "task_id": "rust_life_005",
            "category": "lifetimes",
            "error_code": "E0621",
            "description": "Method returning borrowed reference from argument instead of &self needs explicit lifetime",
            "broken_code": """\
pub struct PrefixMatcher {
    prefix: String,
}

impl PrefixMatcher {
    pub fn new(prefix: &str) -> Self {
        Self { prefix: prefix.to_string() }
    }

    pub fn strip<'a>(&'a self, text: &str) -> Option<&'a str> {
        text.strip_prefix(&self.prefix)
    }
}
""",
            "reference_solution": """\
pub struct PrefixMatcher {
    prefix: String,
}

impl PrefixMatcher {
    pub fn new(prefix: &str) -> Self {
        Self { prefix: prefix.to_string() }
    }

    pub fn strip<'a>(&self, text: &'a str) -> Option<&'a str> {
        text.strip_prefix(&self.prefix)
    }
}
""",
            "test_code": """\
use knurl_task::PrefixMatcher;

#[test]
fn test_prefix_matcher() {
    let text = String::from("api/v1/users");
    let stripped = {
        let m = PrefixMatcher::new("api/");
        m.strip(&text)
    };
    assert_eq!(stripped, Some("v1/users"));
}
""",
        },
        {
            "task_id": "rust_life_006",
            "category": "lifetimes",
            "error_code": "E0106",
            "description": "Struct with borrowed slice and custom iterator-like cursor missing lifetime",
            "broken_code": """\
pub struct StrCursor {
    remaining: &str,
}

impl StrCursor {
    pub fn new(input: &str) -> Self {
        Self { remaining: input }
    }

    pub fn next_token(&mut self) -> Option<&str> {
        self.remaining = self.remaining.trim_start();
        if self.remaining.is_empty() {
            return None;
        }
        match self.remaining.find(char::is_whitespace) {
            Some(idx) => {
                let tok = &self.remaining[..idx];
                self.remaining = &self.remaining[idx..];
                Some(tok)
            }
            None => {
                let tok = self.remaining;
                self.remaining = "";
                Some(tok)
            }
        }
    }
}
""",
            "reference_solution": """\
pub struct StrCursor<'a> {
    remaining: &'a str,
}

impl<'a> StrCursor<'a> {
    pub fn new(input: &'a str) -> Self {
        Self { remaining: input }
    }

    pub fn next_token(&mut self) -> Option<&'a str> {
        self.remaining = self.remaining.trim_start();
        if self.remaining.is_empty() {
            return None;
        }
        match self.remaining.find(char::is_whitespace) {
            Some(idx) => {
                let tok = &self.remaining[..idx];
                self.remaining = &self.remaining[idx..];
                Some(tok)
            }
            None => {
                let tok = self.remaining;
                self.remaining = "";
                Some(tok)
            }
        }
    }
}
""",
            "test_code": """\
use knurl_task::StrCursor;

#[test]
fn test_str_cursor() {
    let mut c = StrCursor::new("  alpha   beta gamma ");
    let t1 = c.next_token();
    let t2 = c.next_token();
    let t3 = c.next_token();
    let t4 = c.next_token();
    assert_eq!((t1, t2, t3, t4), (Some("alpha"), Some("beta"), Some("gamma"), None));
}
""",
        },
        {
            "task_id": "rust_life_007",
            "category": "lifetimes",
            "error_code": "E0515",
            "description": "Returning reference to locally constructed String",
            "broken_code": """\
pub fn make_banner(title: &str) -> &str {
    let banner = format!("=== {title} ===");
    &banner
}
""",
            "reference_solution": """\
pub fn make_banner(title: &str) -> String {
    format!("=== {title} ===")
}
""",
            "test_code": """\
use knurl_task::make_banner;

#[test]
fn test_make_banner() {
    assert_eq!(make_banner("Knurl"), "=== Knurl ===");
}
""",
        },
        {
            "task_id": "rust_life_008",
            "category": "lifetimes",
            "error_code": "E0621",
            "description": "Struct holding reference with over-constrained single lifetime across independent inputs",
            "broken_code": """\
pub struct Context<'a> {
    pub data: &'a str,
}

impl<'a> Context<'a> {
    pub fn new(data: &'a str) -> Self {
        Self { data }
    }

    pub fn find_in_data(&self, needle: &str) -> Option<&'a str> {
        let idx = self.data.find(needle)?;
        Some(&self.data[idx..idx + needle.len()])
    }
}

pub fn search_with_temp<'a>(ctx: &Context<'a>, parts: &[&str]) -> Option<&'a str> {
    let needle = parts.join("-");
    ctx.find_in_data(&needle)
}

pub fn pick_or_data<'a>(ctx: &Context<'a>, override_str: &str) -> &'a str {
    if override_str.is_empty() {
        ctx.data
    } else {
        override_str
    }
}
""",
            "reference_solution": """\
pub struct Context<'a> {
    pub data: &'a str,
}

impl<'a> Context<'a> {
    pub fn new(data: &'a str) -> Self {
        Self { data }
    }

    pub fn find_in_data(&self, needle: &str) -> Option<&'a str> {
        let idx = self.data.find(needle)?;
        Some(&self.data[idx..idx + needle.len()])
    }
}

pub fn search_with_temp<'a>(ctx: &Context<'a>, parts: &[&str]) -> Option<&'a str> {
    let needle = parts.join("-");
    ctx.find_in_data(&needle)
}

pub fn pick_or_data<'a>(ctx: &Context<'a>, override_str: &'a str) -> &'a str {
    if override_str.is_empty() {
        ctx.data
    } else {
        override_str
    }
}
""",
            "test_code": """\
use knurl_task::{pick_or_data, search_with_temp, Context};

#[test]
fn test_context_lifetimes() {
    let ctx = Context::new("foo-bar-baz");
    assert_eq!(search_with_temp(&ctx, &["bar", "baz"]), Some("bar-baz"));
    assert_eq!(pick_or_data(&ctx, ""), "foo-bar-baz");
    assert_eq!(pick_or_data(&ctx, "custom"), "custom");
}
""",
        },
        {
            "task_id": "rust_life_009",
            "category": "lifetimes",
            "error_code": "E0106",
            "description": "Generic container storing optional reference missing lifetime parameter",
            "broken_code": """\
pub struct CachedRef<T> {
    item: Option<&T>,
}

impl<T> CachedRef<T> {
    pub fn empty() -> Self {
        Self { item: None }
    }

    pub fn set(&mut self, value: &T) {
        self.item = Some(value);
    }

    pub fn get(&self) -> Option<&T> {
        self.item
    }
}
""",
            "reference_solution": """\
pub struct CachedRef<'a, T> {
    item: Option<&'a T>,
}

impl<'a, T> CachedRef<'a, T> {
    pub fn empty() -> Self {
        Self { item: None }
    }

    pub fn set(&mut self, value: &'a T) {
        self.item = Some(value);
    }

    pub fn get(&self) -> Option<&'a T> {
        self.item
    }
}
""",
            "test_code": """\
use knurl_task::CachedRef;

#[test]
fn test_cached_ref() {
    let val = 42;
    let mut cache = CachedRef::empty();
    assert_eq!(cache.get(), None);
    cache.set(&val);
    assert_eq!(cache.get(), Some(&42));
}
""",
        },
        {
            "task_id": "rust_life_010",
            "category": "lifetimes",
            "error_code": "lifetime_outlives",
            "description": "Returned boxed trait object borrows input without explicit lifetime bound",
            "broken_code": """\
pub fn make_prefix_checker(prefix: &str) -> Box<dyn Fn(&str) -> bool> {
    Box::new(move |s: &str| s.starts_with(prefix))
}
""",
            "reference_solution": """\
pub fn make_prefix_checker<'a>(prefix: &'a str) -> Box<dyn Fn(&str) -> bool + 'a> {
    Box::new(move |s: &str| s.starts_with(prefix))
}
""",
            "test_code": """\
use knurl_task::make_prefix_checker;

#[test]
fn test_prefix_checker() {
    let p = String::from("knurl_");
    let check = make_prefix_checker(&p);
    assert!(check("knurl_v1"));
    assert!(!check("other_v1"));
}
""",
        },
        {
            "task_id": "rust_life_011",
            "category": "lifetimes",
            "error_code": "lifetime_outlives",
            "description": "Returning Box<dyn Iterator<Item = &str>> from borrowed text without +'a",
            "broken_code": """\
pub fn non_empty_lines(text: &str) -> Box<dyn Iterator<Item = &str>> {
    Box::new(text.lines().map(str::trim).filter(|l| !l.is_empty()))
}
""",
            "reference_solution": """\
pub fn non_empty_lines<'a>(text: &'a str) -> Box<dyn Iterator<Item = &'a str> + 'a> {
    Box::new(text.lines().map(str::trim).filter(|l| !l.is_empty()))
}
""",
            "test_code": r"""use knurl_task::non_empty_lines;

#[test]
fn test_non_empty_lines() {
    let src = String::from("  one \n\n  two\n   \nthree");
    let lines: Vec<&str> = non_empty_lines(&src).collect();
    assert_eq!(lines, vec!["one", "two", "three"]);
}
""",
        },
        {
            "task_id": "rust_life_012",
            "category": "lifetimes",
            "error_code": "E0106",
            "description": "Enum holding borrowed slices missing lifetime parameter",
            "broken_code": """\
#[derive(Debug, PartialEq, Eq)]
pub enum Token {
    Word(&str),
    Number(i64),
}

pub fn classify(raw: &str) -> Token {
    let trimmed = raw.trim();
    if let Ok(n) = trimmed.parse::<i64>() {
        Token::Number(n)
    } else {
        Token::Word(trimmed)
    }
}
""",
            "reference_solution": """\
#[derive(Debug, PartialEq, Eq)]
pub enum Token<'a> {
    Word(&'a str),
    Number(i64),
}

pub fn classify(raw: &str) -> Token<'_> {
    let trimmed = raw.trim();
    if let Ok(n) = trimmed.parse::<i64>() {
        Token::Number(n)
    } else {
        Token::Word(trimmed)
    }
}
""",
            "test_code": """\
use knurl_task::{classify, Token};

#[test]
fn test_classify() {
    assert_eq!(classify(" 42 "), Token::Number(42));
    assert_eq!(classify(" rust "), Token::Word("rust"));
}
""",
        },
        # =====================================================================
        # CATEGORY 3: async_traits (12 tasks — Send/Sync/trait bounds/concurrency)
        # =====================================================================
        {
            "task_id": "rust_trait_001",
            "category": "async_traits",
            "error_code": "E0277",
            "description": "Rc<T> cannot be sent across threads in std::thread::spawn",
            "broken_code": """\
use std::rc::Rc;
use std::thread;

pub fn parallel_sum_offset(data: Vec<i32>, offset: i32) -> i32 {
    let shared = Rc::new(data);
    let shared_clone = Rc::clone(&shared);
    let handle = thread::spawn(move || {
        shared_clone.iter().map(|&x| x + offset).sum::<i32>()
    });
    handle.join().unwrap()
}
""",
            "reference_solution": """\
use std::sync::Arc;
use std::thread;

pub fn parallel_sum_offset(data: Vec<i32>, offset: i32) -> i32 {
    let shared = Arc::new(data);
    let shared_clone = Arc::clone(&shared);
    let handle = thread::spawn(move || {
        shared_clone.iter().map(|&x| x + offset).sum::<i32>()
    });
    handle.join().unwrap()
}
""",
            "test_code": """\
use knurl_task::parallel_sum_offset;

#[test]
fn test_parallel_sum_offset() {
    assert_eq!(parallel_sum_offset(vec![1, 2, 3], 10), 36);
    assert_eq!(parallel_sum_offset(vec![], 5), 0);
}
""",
        },
        {
            "task_id": "rust_trait_002",
            "category": "async_traits",
            "error_code": "E0277",
            "description": "Arc<RefCell<T>> is not Sync and cannot be shared across threads",
            "broken_code": """\
use std::cell::RefCell;
use std::sync::Arc;
use std::thread;

pub fn concurrent_increment(workers: usize, per_worker: usize) -> usize {
    let counter = Arc::new(RefCell::new(0usize));
    let mut handles = Vec::with_capacity(workers);
    for _ in 0..workers {
        let c = Arc::clone(&counter);
        handles.push(thread::spawn(move || {
            for _ in 0..per_worker {
                *c.borrow_mut() += 1;
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let val = *counter.borrow();
    val
}
""",
            "reference_solution": """\
use std::sync::{Arc, Mutex};
use std::thread;

pub fn concurrent_increment(workers: usize, per_worker: usize) -> usize {
    let counter = Arc::new(Mutex::new(0usize));
    let mut handles = Vec::with_capacity(workers);
    for _ in 0..workers {
        let c = Arc::clone(&counter);
        handles.push(thread::spawn(move || {
            for _ in 0..per_worker {
                *c.lock().unwrap() += 1;
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let val = *counter.lock().unwrap();
    val
}
""",
            "test_code": """\
use knurl_task::concurrent_increment;

#[test]
fn test_concurrent_increment() {
    assert_eq!(concurrent_increment(4, 250), 1000);
}
""",
        },
        {
            "task_id": "rust_trait_003",
            "category": "async_traits",
            "error_code": "E0277",
            "description": "Generic closure spawned on thread missing Send + 'static bounds",
            "broken_code": """\
use std::thread;

pub fn run_on_thread<F, T>(job: F) -> T
where
    F: FnOnce() -> T,
{
    thread::spawn(job).join().unwrap()
}
""",
            "reference_solution": """\
use std::thread;

pub fn run_on_thread<F, T>(job: F) -> T
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    thread::spawn(job).join().unwrap()
}
""",
            "test_code": """\
use knurl_task::run_on_thread;

#[test]
fn test_run_on_thread() {
    let v = run_on_thread(|| 21 * 2);
    assert_eq!(v, 42);
}
""",
        },
        {
            "task_id": "rust_trait_004",
            "category": "async_traits",
            "error_code": "E0277",
            "description": "Box<dyn FnOnce() -> i32> sent to worker thread lacks Send bound",
            "broken_code": """\
use std::thread;

pub fn execute_boxed(task: Box<dyn FnOnce() -> i32>) -> i32 {
    thread::spawn(task).join().unwrap()
}
""",
            "reference_solution": """\
use std::thread;

pub fn execute_boxed(task: Box<dyn FnOnce() -> i32 + Send>) -> i32 {
    thread::spawn(task).join().unwrap()
}
""",
            "test_code": """\
use knurl_task::execute_boxed;

#[test]
fn test_execute_boxed() {
    assert_eq!(execute_boxed(Box::new(|| 7 + 8)), 15);
}
""",
        },
        {
            "task_id": "rust_trait_005",
            "category": "async_traits",
            "error_code": "E0277",
            "description": "Generic frequency counter missing Eq + Hash bounds on key type",
            "broken_code": """\
use std::collections::HashMap;

pub fn count_frequencies<T>(items: Vec<T>) -> HashMap<T, usize> {
    let mut counts = HashMap::new();
    for item in items {
        *counts.entry(item).or_insert(0) += 1;
    }
    counts
}
""",
            "reference_solution": """\
use std::collections::HashMap;
use std::hash::Hash;

pub fn count_frequencies<T: Eq + Hash>(items: Vec<T>) -> HashMap<T, usize> {
    let mut counts = HashMap::new();
    for item in items {
        *counts.entry(item).or_insert(0) += 1;
    }
    counts
}
""",
            "test_code": """\
use knurl_task::count_frequencies;

#[test]
fn test_count_frequencies() {
    let map = count_frequencies(vec!["a", "b", "a", "c", "a"]);
    assert_eq!(map.get("a"), Some(&3));
    assert_eq!(map.get("b"), Some(&1));
    assert_eq!(map.get("z"), None);
}
""",
        },
        {
            "task_id": "rust_trait_006",
            "category": "async_traits",
            "error_code": "E0369",
            "description": "Generic min/max finder missing Ord bound on slice elements",
            "broken_code": """\
pub fn min_max<T>(slice: &[T]) -> Option<(&T, &T)> {
    let first = slice.first()?;
    let mut min_v = first;
    let mut max_v = first;
    for item in &slice[1..] {
        if item < min_v {
            min_v = item;
        }
        if item > max_v {
            max_v = item;
        }
    }
    Some((min_v, max_v))
}
""",
            "reference_solution": """\
pub fn min_max<T: Ord>(slice: &[T]) -> Option<(&T, &T)> {
    let first = slice.first()?;
    let mut min_v = first;
    let mut max_v = first;
    for item in &slice[1..] {
        if item < min_v {
            min_v = item;
        }
        if item > max_v {
            max_v = item;
        }
    }
    Some((min_v, max_v))
}
""",
            "test_code": """\
use knurl_task::min_max;

#[test]
fn test_min_max() {
    assert_eq!(min_max(&[4, 1, 9, 2]), Some((&1, &9)));
    assert_eq!(min_max::<i32>(&[]), None);
}
""",
        },
        {
            "task_id": "rust_trait_007",
            "category": "async_traits",
            "error_code": "E0277",
            "description": "Custom error type used with ? into Box<dyn Error> missing Display and Error impls",
            "broken_code": """\
use std::error::Error;

#[derive(Debug)]
pub struct EmptyInputError;

pub fn parse_non_empty_u32(s: &str) -> Result<u32, Box<dyn Error>> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(EmptyInputError)?;
    }
    Ok(trimmed.parse::<u32>()?)
}
""",
            "reference_solution": """\
use std::error::Error;
use std::fmt;

#[derive(Debug)]
pub struct EmptyInputError;

impl fmt::Display for EmptyInputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "input string is empty")
    }
}

impl Error for EmptyInputError {}

pub fn parse_non_empty_u32(s: &str) -> Result<u32, Box<dyn Error>> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(EmptyInputError.into());
    }
    Ok(trimmed.parse::<u32>()?)
}
""",
            "test_code": """\
use knurl_task::parse_non_empty_u32;

#[test]
fn test_parse_non_empty_u32() {
    assert_eq!(parse_non_empty_u32(" 123 ").unwrap(), 123);
    assert!(parse_non_empty_u32("   ").is_err());
    assert!(parse_non_empty_u32("abc").is_err());
}
""",
        },
        {
            "task_id": "rust_trait_008",
            "category": "async_traits",
            "error_code": "E0277",
            "description": "Generic deduplicator missing Clone + Eq + Hash bounds",
            "broken_code": """\
use std::collections::HashSet;

pub fn dedup_preserve_order<T>(items: &[T]) -> Vec<T> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for item in items {
        if seen.insert(item) {
            out.push(item.clone());
        }
    }
    out
}
""",
            "reference_solution": """\
use std::collections::HashSet;
use std::hash::Hash;

pub fn dedup_preserve_order<T: Clone + Eq + Hash>(items: &[T]) -> Vec<T> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for item in items {
        if seen.insert(item) {
            out.push(item.clone());
        }
    }
    out
}
""",
            "test_code": """\
use knurl_task::dedup_preserve_order;

#[test]
fn test_dedup_preserve_order() {
    assert_eq!(dedup_preserve_order(&[3, 1, 3, 2, 1]), vec![3, 1, 2]);
}
""",
        },
        {
            "task_id": "rust_trait_009",
            "category": "async_traits",
            "error_code": "E0277",
            "description": "Shared trait object in Arc across threads missing Send + Sync bounds",
            "broken_code": """\
use std::sync::Arc;
use std::thread;

pub trait Scorer {
    fn score(&self, input: &str) -> usize;
}

pub fn score_in_background(scorer: Arc<dyn Scorer>, text: String) -> usize {
    thread::spawn(move || scorer.score(&text)).join().unwrap()
}
""",
            "reference_solution": """\
use std::sync::Arc;
use std::thread;

pub trait Scorer: Send + Sync {
    fn score(&self, input: &str) -> usize;
}

pub fn score_in_background(scorer: Arc<dyn Scorer>, text: String) -> usize {
    thread::spawn(move || scorer.score(&text)).join().unwrap()
}
""",
            "test_code": """\
use std::sync::Arc;
use knurl_task::{score_in_background, Scorer};

struct LenScorer;
impl Scorer for LenScorer {
    fn score(&self, input: &str) -> usize {
        input.len()
    }
}

#[test]
fn test_score_in_background() {
    let s: Arc<dyn Scorer> = Arc::new(LenScorer);
    assert_eq!(score_in_background(s, "knurl".into()), 5);
}
""",
        },
        {
            "task_id": "rust_trait_010",
            "category": "async_traits",
            "error_code": "E0277",
            "description": "Polling a generic Future without Pin / Unpin bound",
            "broken_code": """\
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

fn noop_waker() -> Waker {
    fn clone(_: *const ()) -> RawWaker {
        RawWaker::new(std::ptr::null(), &VTABLE)
    }
    fn noop(_: *const ()) {}
    static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
    Waker::noop().clone()
}

pub fn poll_once<F: Future>(mut fut: F) -> Option<F::Output> {
    let waker = noop_waker();
    let mut cx = Context::from_waker(&waker);
    match Pin::new(&mut fut).poll(&mut cx) {
        Poll::Ready(v) => Some(v),
        Poll::Pending => None,
    }
}
""",
            "reference_solution": """\
use std::future::Future;
use std::task::{Context, Poll, Waker};

pub fn poll_once<F: Future>(fut: F) -> Option<F::Output> {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut fut = Box::pin(fut);
    match fut.as_mut().poll(&mut cx) {
        Poll::Ready(v) => Some(v),
        Poll::Pending => None,
    }
}
""",
            "test_code": """\
use knurl_task::poll_once;

#[test]
fn test_poll_once_async_block() {
    let val = poll_once(async { 10 + 32 });
    assert_eq!(val, Some(42));
}
""",
        },
        {
            "task_id": "rust_trait_011",
            "category": "async_traits",
            "error_code": "E0277",
            "description": "Generic channel worker function missing Send + 'static bounds on input/output",
            "broken_code": """\
use std::sync::mpsc;
use std::thread;

pub fn map_over_channel<A, B, F>(inputs: Vec<A>, f: F) -> Vec<B>
where
    F: Fn(A) -> B + Send + 'static,
{
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        for item in inputs {
            tx.send(f(item)).unwrap();
        }
    });
    rx.into_iter().collect()
}
""",
            "reference_solution": """\
use std::sync::mpsc;
use std::thread;

pub fn map_over_channel<A, B, F>(inputs: Vec<A>, f: F) -> Vec<B>
where
    A: Send + 'static,
    B: Send + 'static,
    F: Fn(A) -> B + Send + 'static,
{
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        for item in inputs {
            tx.send(f(item)).unwrap();
        }
    });
    rx.into_iter().collect()
}
""",
            "test_code": """\
use knurl_task::map_over_channel;

#[test]
fn test_map_over_channel() {
    assert_eq!(map_over_channel(vec![1, 2, 3], |x| x * 10), vec![10, 20, 30]);
}
""",
        },
        {
            "task_id": "rust_trait_012",
            "category": "async_traits",
            "error_code": "E0277",
            "description": "Generic formatting joiner missing Display bound on items",
            "broken_code": """\
pub fn join_display<T>(items: &[T], sep: &str) -> String {
    items
        .iter()
        .map(|item| format!("{item}"))
        .collect::<Vec<_>>()
        .join(sep)
}
""",
            "reference_solution": """\
use std::fmt::Display;

pub fn join_display<T: Display>(items: &[T], sep: &str) -> String {
    items
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(sep)
}
""",
            "test_code": """\
use knurl_task::join_display;

#[test]
fn test_join_display() {
    assert_eq!(join_display(&[1, 2, 3], "-"), "1-2-3");
    assert_eq!(join_display(&["a", "b"], "/"), "a/b");
}
""",
        },
        # =====================================================================
        # CATEGORY 4: type_ergonomics (11 tasks)
        # =====================================================================
        {
            "task_id": "rust_type_001",
            "category": "type_ergonomics",
            "error_code": "E0308",
            "description": "Match arms return mixed &str and String types",
            "broken_code": """\
pub fn describe_status(code: u16) -> String {
    match code {
        200 => "OK",
        404 => "Not Found",
        other => format!("HTTP {other}"),
    }
}
""",
            "reference_solution": """\
pub fn describe_status(code: u16) -> String {
    match code {
        200 => "OK".to_string(),
        404 => "Not Found".to_string(),
        other => format!("HTTP {other}"),
    }
}
""",
            "test_code": """\
use knurl_task::describe_status;

#[test]
fn test_describe_status() {
    assert_eq!(describe_status(200), "OK");
    assert_eq!(describe_status(404), "Not Found");
    assert_eq!(describe_status(503), "HTTP 503");
}
""",
        },
        {
            "task_id": "rust_type_002",
            "category": "type_ergonomics",
            "error_code": "E0277",
            "description": "Iterator yields &i32 when Vec<i32> is expected",
            "broken_code": """\
pub fn filter_evens(nums: &[i32]) -> Vec<i32> {
    nums.iter().filter(|&&x| x % 2 == 0).collect()
}
""",
            "reference_solution": """\
pub fn filter_evens(nums: &[i32]) -> Vec<i32> {
    nums.iter().copied().filter(|x| x % 2 == 0).collect()
}
""",
            "test_code": """\
use knurl_task::filter_evens;

#[test]
fn test_filter_evens() {
    assert_eq!(filter_evens(&[1, 2, 3, 4, 6]), vec![2, 4, 6]);
    assert!(filter_evens(&[1, 3]).is_empty());
}
""",
        },
        {
            "task_id": "rust_type_003",
            "category": "type_ergonomics",
            "error_code": "E0277",
            "description": "Using ? on ParseIntError inside Result<T, String> without map_err",
            "broken_code": """\
pub fn sum_csv(csv: &str) -> Result<i64, String> {
    let mut sum = 0i64;
    for part in csv.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let n: i64 = trimmed.parse()?;
        sum += n;
    }
    Ok(sum)
}
""",
            "reference_solution": """\
pub fn sum_csv(csv: &str) -> Result<i64, String> {
    let mut sum = 0i64;
    for part in csv.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let n: i64 = trimmed.parse().map_err(|e| format!("invalid int '{trimmed}': {e}"))?;
        sum += n;
    }
    Ok(sum)
}
""",
            "test_code": """\
use knurl_task::sum_csv;

#[test]
fn test_sum_csv() {
    assert_eq!(sum_csv("10, 20, -5"), Ok(25));
    assert_eq!(sum_csv(""), Ok(0));
    assert!(sum_csv("10, oops").is_err());
}
""",
        },
        {
            "task_id": "rust_type_004",
            "category": "type_ergonomics",
            "error_code": "E0277",
            "description": "Using ? on Option inside a function returning Result",
            "broken_code": """\
pub fn parse_port(addr: &str) -> Result<u16, String> {
    let (_, port_str) = addr.rsplit_once(':')?;
    port_str
        .parse::<u16>()
        .map_err(|e| format!("invalid port: {e}"))
}
""",
            "reference_solution": """\
pub fn parse_port(addr: &str) -> Result<u16, String> {
    let (_, port_str) = addr
        .rsplit_once(':')
        .ok_or_else(|| "missing ':' separator".to_string())?;
    port_str
        .parse::<u16>()
        .map_err(|e| format!("invalid port: {e}"))
}
""",
            "test_code": """\
use knurl_task::parse_port;

#[test]
fn test_parse_port() {
    assert_eq!(parse_port("127.0.0.1:8080"), Ok(8080));
    assert!(parse_port("localhost").is_err());
    assert!(parse_port("localhost:abc").is_err());
}
""",
        },
        {
            "task_id": "rust_type_005",
            "category": "type_ergonomics",
            "error_code": "E0277",
            "description": "Collecting Result items into Vec<i32> instead of Result<Vec<i32>, _>",
            "broken_code": """\
pub fn parse_all_ints(items: &[&str]) -> Result<Vec<i32>, String> {
    let parsed: Vec<i32> = items
        .iter()
        .map(|s| s.trim().parse::<i32>().map_err(|e| e.to_string()))
        .collect();
    Ok(parsed)
}
""",
            "reference_solution": """\
pub fn parse_all_ints(items: &[&str]) -> Result<Vec<i32>, String> {
    items
        .iter()
        .map(|s| s.trim().parse::<i32>().map_err(|e| e.to_string()))
        .collect()
}
""",
            "test_code": """\
use knurl_task::parse_all_ints;

#[test]
fn test_parse_all_ints() {
    assert_eq!(parse_all_ints(&[" 1", "2 ", "-3"]), Ok(vec![1, 2, -3]));
    assert!(parse_all_ints(&["1", "bad"]).is_err());
}
""",
        },
        {
            "task_id": "rust_type_006",
            "category": "type_ergonomics",
            "error_code": "E0308",
            "description": "Returning trailing semicolon expression as unit () instead of u64",
            "broken_code": """\
pub fn factorial(n: u64) -> u64 {
    let mut acc = 1u64;
    for k in 2..=n {
        acc *= k;
    }
    acc;
}
""",
            "reference_solution": """\
pub fn factorial(n: u64) -> u64 {
    let mut acc = 1u64;
    for k in 2..=n {
        acc *= k;
    }
    acc
}
""",
            "test_code": """\
use knurl_task::factorial;

#[test]
fn test_factorial() {
    assert_eq!(factorial(0), 1);
    assert_eq!(factorial(5), 120);
}
""",
        },
        {
            "task_id": "rust_type_007",
            "category": "type_ergonomics",
            "error_code": "E0308",
            "description": "Integer type mismatch between usize slice length and u64 arithmetic",
            "broken_code": """\
pub fn average_floor(nums: &[u64]) -> Option<u64> {
    if nums.is_empty() {
        return None;
    }
    let sum: u64 = nums.iter().sum();
    Some(sum / nums.len())
}
""",
            "reference_solution": """\
pub fn average_floor(nums: &[u64]) -> Option<u64> {
    let len = u64::try_from(nums.len()).ok()?;
    if len == 0 {
        return None;
    }
    let sum: u64 = nums.iter().sum();
    Some(sum / len)
}
""",
            "test_code": """\
use knurl_task::average_floor;

#[test]
fn test_average_floor() {
    assert_eq!(average_floor(&[10, 20, 31]), Some(20));
    assert_eq!(average_floor(&[]), None);
}
""",
        },
        {
            "task_id": "rust_type_008",
            "category": "type_ergonomics",
            "error_code": "E0308",
            "description": "Missing Some() wrapper after trimming value looked up from HashMap",
            "broken_code": """\
use std::collections::HashMap;

/// Looks up `key` in `map` and returns the trimmed string slice, if present.
pub fn lookup_trimmed<'a>(map: &'a HashMap<String, String>, key: &str) -> Option<&'a str> {
    let val = map.get(key)?;
    val.trim()
}
""",
            "reference_solution": """\
use std::collections::HashMap;

/// Looks up `key` in `map` and returns the trimmed string slice, if present.
pub fn lookup_trimmed<'a>(map: &'a HashMap<String, String>, key: &str) -> Option<&'a str> {
    map.get(key).map(|v| v.trim())
}
""",
            "test_code": """\
use std::collections::HashMap;
use knurl_task::lookup_trimmed;

#[test]
fn test_lookup_trimmed() {
    let map = HashMap::from([("k".into(), "  val  ".into())]);
    assert_eq!(lookup_trimmed(&map, "k"), Some("val"));
    assert_eq!(lookup_trimmed(&map, "missing"), None);
}
""",
        },
        {
            "task_id": "rust_type_009",
            "category": "type_ergonomics",
            "error_code": "E0308",
            "description": "Cow<str> branches return raw &str and String without Cow::Borrowed/Owned",
            "broken_code": r"""use std::borrow::Cow;

pub fn sanitize_spaces(input: &str) -> Cow<'_, str> {
    if input.contains('\t') {
        input.replace('\t', " ")
    } else {
        input
    }
}
""",
            "reference_solution": r"""use std::borrow::Cow;

pub fn sanitize_spaces(input: &str) -> Cow<'_, str> {
    if input.contains('\t') {
        Cow::Owned(input.replace('\t', " "))
    } else {
        Cow::Borrowed(input)
    }
}
""",
            "test_code": r"""use std::borrow::Cow;
use knurl_task::sanitize_spaces;

#[test]
fn test_sanitize_spaces() {
    assert!(matches!(sanitize_spaces("clean"), Cow::Borrowed("clean")));
    assert_eq!(sanitize_spaces("a\tb"), Cow::Owned::<str>("a b".into()));
}
""",
        },
        {
            "task_id": "rust_type_010",
            "category": "type_ergonomics",
            "error_code": "E0308",
            "description": "Passing &Vec<String> to function expecting &[&str] without conversion",
            "broken_code": """\
fn longest_len(items: &[&str]) -> usize {
    items.iter().map(|s| s.len()).max().unwrap_or(0)
}

pub fn max_line_width(lines: &[String]) -> usize {
    longest_len(lines)
}
""",
            "reference_solution": """\
fn longest_len(items: &[&str]) -> usize {
    items.iter().map(|s| s.len()).max().unwrap_or(0)
}

pub fn max_line_width(lines: &[String]) -> usize {
    let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
    longest_len(&refs)
}
""",
            "test_code": """\
use knurl_task::max_line_width;

#[test]
fn test_max_line_width() {
    let v = vec!["a".to_string(), "knurl".to_string(), "rs".to_string()];
    assert_eq!(max_line_width(&v), 5);
    assert_eq!(max_line_width(&[]), 0);
}
""",
        },
        {
            "task_id": "rust_type_011",
            "category": "type_ergonomics",
            "error_code": "E0308",
            "description": "Custom enum error conversion with From<ParseIntError> and missing Ok wrapper",
            "broken_code": """\
use std::num::ParseIntError;

#[derive(Debug, PartialEq, Eq)]
pub enum ConfigError {
    MissingKey,
    BadNumber,
}

impl From<ParseIntError> for ConfigError {
    fn from(_: ParseIntError) -> Self {
        Self::BadNumber
    }
}

pub fn parse_timeout(input: &str) -> Result<u64, ConfigError> {
    let (_, raw) = input.split_once('=').ok_or(ConfigError::MissingKey)?;
    let secs: u64 = raw.trim().parse()?;
    secs
}
""",
            "reference_solution": """\
use std::num::ParseIntError;

#[derive(Debug, PartialEq, Eq)]
pub enum ConfigError {
    MissingKey,
    BadNumber,
}

impl From<ParseIntError> for ConfigError {
    fn from(_: ParseIntError) -> Self {
        Self::BadNumber
    }
}

pub fn parse_timeout(input: &str) -> Result<u64, ConfigError> {
    let (_, raw) = input.split_once('=').ok_or(ConfigError::MissingKey)?;
    let secs: u64 = raw.trim().parse()?;
    Ok(secs)
}
""",
            "test_code": """\
use knurl_task::{parse_timeout, ConfigError};

#[test]
fn test_parse_timeout() {
    assert_eq!(parse_timeout("timeout=30"), Ok(30));
    assert_eq!(parse_timeout("timeout"), Err(ConfigError::MissingKey));
    assert_eq!(parse_timeout("timeout=abc"), Err(ConfigError::BadNumber));
}
""",
        },
    ]

    return [
        RustTask(
            task_id=s["task_id"],
            category=s["category"],
            error_code=s["error_code"],
            description=s["description"],
            cargo_toml=STD_CARGO_TOML,
            broken_code=s["broken_code"],
            test_code=s["test_code"],
            reference_solution=s["reference_solution"],
            source="synthetic_controlled_v1",
            license="Apache-2.0",
        )
        for s in specs
    ]


def generate_and_verify(output_path: Path, target_dir: Path) -> None:
    tasks = build_raw_tasks()
    cfg = load_rewards_config()
    verified_tasks: list[RustTask] = []
    failures: list[str] = []

    t0 = time.perf_counter()
    print(f"Verifying {len(tasks)} Rust eval tasks using target_dir={target_dir} ...")

    for idx, task in enumerate(tasks, start=1):
        # 1. Confirm broken_code fails cargo check and capture exact rustc diagnostic
        compiled_ok, stderr = capture_compiler_error(
            task.cargo_toml,
            task.broken_code,
            target_dir=target_dir,
            offline=True,
        )
        if compiled_ok:
            failures.append(f"{task.task_id}: broken_code unexpectedly compiled!")
            continue
        if task.error_code.startswith("E") and task.error_code not in stderr:
            failures.append(
                f"{task.task_id}: expected {task.error_code} in rustc output, got:\n{stderr[:400]}"
            )
            continue
        task.compiler_error = stderr

        # 2. Confirm reference_solution compiles, passes tests, passes clippy, zero anti-cheat
        res = verify_candidate(
            task,
            task.reference_solution,
            rewards_config=cfg,
            target_dir=target_dir,
            run_clippy=True,
            is_raw_code=True,
        )
        if not (res.compile_pass and res.tests_pass and res.clippy_clean and not res.anti_cheat_triggered):
            failures.append(
                f"{task.task_id}: reference_solution failed verification "
                f"(compile={res.compile_pass}, tests={res.tests_pass}, "
                f"clippy={res.clippy_clean}, anti_cheat={res.anti_cheat_violations})\n"
                f"check={res.check_stderr}\ntest={res.test_output}\nclippy={res.clippy_stderr}"
            )
            continue

        verified_tasks.append(task)
        print(
            f"  [{idx:02d}/{len(tasks)}] {task.task_id} ({task.category} / {task.error_code}) "
            f"verified in {res.verify_seconds:.2f}s"
        )

    if failures:
        print("\nVERIFICATION FAILURES:", file=sys.stderr)
        for f in failures:
            print(f" - {f}", file=sys.stderr)
        raise SystemExit(1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for task in verified_tasks:
            f.write(json.dumps(task.to_dict(), ensure_ascii=False) + "\n")

    dt = time.perf_counter() - t0
    print(f"\nWrote {len(verified_tasks)} compiler-verified tasks to {output_path} in {dt:.1f}s.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate & verify Knurl eval_rust_v1.jsonl.")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data" / "eval_rust_v1.jsonl",
        help="Output JSONL path.",
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=DEFAULT_TARGET_DIR,
        help="Shared CARGO_TARGET_DIR path.",
    )
    args = parser.parse_args()
    generate_and_verify(args.output, args.target_dir)


if __name__ == "__main__":
    main()
