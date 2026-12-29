"""Generate targeted Rust repairs. [[reference~fault]] marks coordinated edits."""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from textwrap import indent

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from data import generate_train_rust_v1_1 as old
from data.cargo_templates import (
    ERRORS_CARGO_TOML as ERR, SERDE_CARGO_TOML as JSON,
    STD_CARGO_TOML as STD, TOKIO_CARGO_TOML as TOK,
)

FAMILIES = {}


def family(name, cargo, goal, src, test):
    if name in FAMILIES or name in old.FAMILIES:
        raise ValueError(name)
    FAMILIES[name] = cargo, goal, src.strip(), test.strip()


family("envelope", JSON, 'Use adjacent keys "$key" and "data" with $case variant names.', """
#[derive(serde::Serialize, serde::Deserialize, PartialEq, Debug)]
#[serde(tag = "$key", [[content = "data",~]] rename_all = "$case")]
pub enum WireAction { SetLimit(u32), ClearAll }
""", """
let wire = serde_json::json!({"$key":"$variant", "data":$n});
assert_eq!(serde_json::to_value(WireAction::SetLimit($n)).unwrap(), wire);
assert_eq!(serde_json::from_value::<WireAction>(wire).unwrap(), WireAction::SetLimit($n));
""")

family("strict_patch", JSON, "Reject unknown keys and default missing retry_count to $n.", """
#[derive(serde::Deserialize)]
[[#[serde(deny_unknown_fields)]~]]
pub struct RetryPatch {
    [[#[serde(default = "fallback")]~#[serde(default)]]]
    pub retry_count: u32,
}
fn fallback() -> u32 { $n }
""", """
let read = |v| serde_json::from_value::<RetryPatch>(v).map(|p| p.retry_count);
assert_eq!(read(serde_json::json!({})).unwrap(), $n);
assert_eq!(read(serde_json::json!({"retry_count":0})).unwrap(), 0);
assert!(read(serde_json::json!({"$key":1})).is_err());
""")

family("extension_map", JSON, "Keep arbitrary extension keys at the top level beside $key.", """
#[derive(serde::Serialize, serde::Deserialize)]
pub struct HeaderBag {
    #[serde(rename = "$key")]
    pub revision: u32,
    [[#[serde(flatten)]~#[serde(default)]]]
    pub extras: std::collections::BTreeMap<String, serde_json::Value>,
}
""", """
let obj = serde_json::json!({"$key":$n, "ext":[true], "other":null});
let h: HeaderBag = serde_json::from_value(obj.clone()).unwrap();
assert_eq!(h.extras.len(), 2);
assert_eq!(serde_json::to_value(h).unwrap(), obj);
""")

family("decimal_codec", JSON, "Encode units as decimal strings and reject values over $n on both paths.", """
#[derive(serde::Serialize, serde::Deserialize)]
pub struct UnitsWire {
    #[serde(with = "decimal")]
    pub units: u32,
}
mod decimal {
    use serde::{Deserialize, Deserializer, Serializer};
    pub(super) fn serialize<S: Serializer>(v: &u32, s: S) -> Result<S::Ok, S::Error> {
        if *v > $n { return Err([[serde::ser::Error::custom("overflow")~"overflow"]]); }
        s.collect_str(v)
    }
    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<u32, D::Error> {
        let v = String::deserialize(d)?.parse::<u32>()[[.map_err(serde::de::Error::custom)~]]?;
        if v > $n { return Err(serde::de::Error::custom("overflow")); }
        Ok(v)
    }
}
""", """
let wire = serde_json::json!({"units":"$n"});
assert_eq!(serde_json::to_value(UnitsWire { units: $n }).unwrap(), wire);
assert_eq!(serde_json::from_value::<UnitsWire>(wire).unwrap().units, $n);
assert!(serde_json::to_value(UnitsWire { units: 999 }).is_err());
for s in ["999", "bad"] {
    assert!(serde_json::from_value::<UnitsWire>(serde_json::json!({"units":s})).is_err());
}
""")

family("narrow_chain", ERR, "Distinguish syntax and byte range errors, preserving both sources.", """
#[derive(Debug, thiserror::Error)]
pub enum ByteFault {
    #[error("$key syntax: {0}")]
    Syntax([[#[from]~#[source]]] std::num::ParseIntError),
    #[error("$key range: {0}")]
    Range([[#[from]~]] std::num::TryFromIntError),
}
pub fn decode_byte(s: &str) -> Result<u8, ByteFault> {
    let x = s.parse::<u32>()?;
    Ok(u8::try_from($op)?)
}
""", """
use std::error::Error;
assert_eq!(decode_byte("7").unwrap(), $a);
let syntax = decode_byte("x").unwrap_err();
assert!(syntax.source().unwrap().is::<std::num::ParseIntError>());
let range = decode_byte("10000").unwrap_err();
assert!(range.source().unwrap().is::<std::num::TryFromIntError>());
assert!(range.to_string().starts_with("$key range:"));
""")

family("io_provenance", ERR, "Expose the original IO error and display the $key row number.", """
#[derive(Debug, thiserror::Error)]
#[error("$key row {row}: {cause}")]
pub struct RowFault {
    pub row: u32,
    [[#[source]~#[from]]]
    pub cause: std::io::Error,
}
pub fn stamp_row(x: u32, cause: std::io::Error) -> RowFault {
    RowFault { row: $op, cause }
}
""", """
use std::error::Error;
let e = stamp_row(7, std::io::Error::other("short"));
assert_eq!(e.to_string(), "$key row $a: short");
assert!(e.source().unwrap().is::<std::io::Error>());
""")

family("context_recovery", ERR, "Keep parse errors downcastable under a lazy $key label.", """
use anyhow::Context;
pub fn load_counter(s: &str) -> anyhow::Result<u32> {
    let x = s.parse::<u32>()[[~.map_err(|e| anyhow::anyhow!("{e}"))]]
        .with_context(|| format!("$key: {s}"))?;
    Ok($op)
}
""", """
assert_eq!(load_counter("7").unwrap(), $a);
let e = load_counter("?").unwrap_err();
assert_eq!(e.to_string(), "$key: ?");
assert!(e.downcast_ref::<std::num::ParseIntError>().is_some());
""")

family("typed_retry", ERR, "Recover only interrupted IO errors, passing all other errors through intact.", """
pub fn retry_credit(result: anyhow::Result<u32>, x: u32) -> anyhow::Result<u32> {
    match result {
        Err(e) if e.[[downcast_ref~downcast]]::<std::io::Error>()
            .[[is_some_and~is_ok_and]](|io| io.kind() == std::io::ErrorKind::Interrupted) => Ok($op),
        other => other,
    }
}
""", """
let err = std::io::Error::from(std::io::ErrorKind::Interrupted);
assert_eq!(retry_credit(Err(err.into()), 7).unwrap(), $a);
assert_eq!(retry_credit(Ok(99), 7).unwrap(), 99);
assert_eq!(retry_credit(Err(anyhow::anyhow!("$key")), 7).unwrap_err().to_string(), "$key");
""")

family("scoped_projection", STD, "Apply a borrowed projection to two temporary formatted records.", """
pub fn compare_fields<F>(left: u32, right: u32, project: F) -> bool
where F: [[for<'r>~]] Fn(&'r str) -> &'r str {
    project(&format!("$key:{left}")) == project(&format!("$key:{right}"))
}
pub fn field_tail(s: &str) -> &str { s.trim_start_matches("$key:") }
""", """
assert!(compare_fields($n, $n, field_tail));
assert!(!compare_fields($n, 0, field_tail));
assert_eq!(field_tail("$key:ab"), "ab");
""")

family("slot_parse", STD, "Parse a one-based slot up to $n, distinguishing malformed numbers from invalid slots.", """
#[derive(Debug, PartialEq)]
pub struct Slot(pub u32);

#[derive(Debug, PartialEq)]
pub enum SlotError { InvalidNumber, OutOfBounds }

impl std::str::FromStr for Slot {
    type Err = SlotError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let slot = text.parse::<u32>()[[.map_err(|_| SlotError::InvalidNumber)~]]?;
        if !(1..=$n).contains(&slot) {
            return Err(SlotError::OutOfBounds);
        }
        Ok(Self(slot))
    }
}
""", """
assert_eq!("1".parse::<Slot>(), Ok(Slot(1)));
assert_eq!("$n".parse::<Slot>(), Ok(Slot($n)));
assert_eq!("0".parse::<Slot>(), Err(SlotError::OutOfBounds));
assert_eq!(($n + 1).to_string().parse::<Slot>(), Err(SlotError::OutOfBounds));
assert_eq!("$key".parse::<Slot>(), Err(SlotError::InvalidNumber));
""")

family("boxed_filter", STD, "Keep the generic helper callable on concrete types and the rule thread safe.", """
pub trait ByteRule[[: Send + Sync~]] {
    fn score_byte(&self, x: u32) -> u32;
    fn pair<T>(&self, value: T) -> (T, u32) [[where Self: Sized~]] {
        (value, self.score_byte(7))
    }
}
pub struct FixedRule;
impl ByteRule for FixedRule {
    fn score_byte(&self, x: u32) -> u32 { $op }
}
pub fn boxed_rule() -> Box<dyn ByteRule + Send + Sync> { Box::new(FixedRule) }
pub fn share_rule(rule: Box<dyn ByteRule>) -> Box<dyn ByteRule + Send + Sync> { rule }
""", """
assert_eq!(FixedRule.pair("hi"), ("hi", $a));
assert_eq!(share_rule(boxed_rule()).score_byte(11), $b);
""")

family("cow_escape", STD, "Borrow unchanged text and allocate only to replace $key.", """
use std::borrow::Cow;
pub fn redact_label<'a>(s: &'a str, replacement: &str) -> Cow<'a, str> {
    if s.contains("$key") {
        Cow::[[Owned~Borrowed]](s.replace("$key", replacement))
    } else {
        Cow::Borrowed(s)
    }
}
""", """
use std::borrow::Cow;
let out = redact_label("$key-$key", &String::from("z"));
assert!(matches!(out, Cow::Owned(_)));
assert_eq!(out, "z-z");
assert!(matches!(redact_label("!", "z"), Cow::Borrowed("!")));
""")

family("mapped_cell", STD, "Return a live borrow of one scored slot without copying.", """
use std::cell::{Ref, RefCell};
pub fn slot_view(data: &RefCell<[u32; 64]>, x: u32) -> Ref<'_, u32> {
    let offset = ($op) as usize % 64;
    [[Ref::map(data.borrow(), |a| &a[offset])~&data.borrow()[offset]]]
}
""", """
let data = std::cell::RefCell::new(std::array::from_fn(|i| i as u32));
let slot = slot_view(&data, 7);
assert_eq!(*slot, $a % 64);
assert!(data.try_borrow_mut().is_err());
drop(slot);
assert!(data.try_borrow_mut().is_ok());
""")

family("once_seed", STD, "Store only the first computed seed even across different calls.", """
use std::sync::OnceLock;
pub fn remember_seed(cell: &OnceLock<u32>, x: u32) -> &u32 {
    cell.[[get_or_init(|| $op)~get_or_init($op)]]
}
""", """
let c = std::sync::OnceLock::new();
assert_eq!(*remember_seed(&c, 7), $a);
assert_eq!(*remember_seed(&c, 11), $a);
assert_eq!(*remember_seed(&std::sync::OnceLock::new(), 11), $b);
""")

family("rollback_mark", STD, "Restore the old marker on drop unless explicitly committed.", """
use std::cell::Cell;
pub struct MarkScope<'a> { cell: &'a Cell<u32>, old: Option<u32> }
impl Drop for MarkScope<'_> {
    fn drop(&mut self) {
        if let Some(v) = self.old { self.cell.set(v); }
    }
}
impl MarkScope<'_> {
    pub fn commit_mark([[mut self~self]]) { self.old.take(); }
}
pub fn stage_mark(cell: &Cell<u32>, x: u32) -> MarkScope<'_> {
    MarkScope { cell, old: Some(cell.replace($op)) }
}
""", """
let c = std::cell::Cell::new(0);
let guard = stage_mark(&c, 7);
assert_eq!(c.get(), $a);
drop(guard);
assert_eq!(c.get(), 0);
stage_mark(&c, 11).commit_mark();
assert_eq!(c.get(), $b);
""")

family("borrowed_scan", STD, "Yield borrowed matching lines after removing the $key prefix.", """
pub fn matching_lines<'a>(text: &'a str, needle: &'a str) -> impl Iterator<Item = &'a str> + 'a {
    text.lines().filter_map([[move ~]]|line| {
        line.strip_prefix("$key:").filter(|rest| rest.contains(needle))
    })
}
""", """
let text = "$key:one\\nother:one\\n$key:two\\n$key:none";
assert_eq!(matching_lines(text, "on").collect::<Vec<_>>(), ["one", "none"]);
assert_eq!(matching_lines(text, "missing").count(), 0);
""")

family("atomic_refresh", TOK, "Serialize refreshes across suspension with an async mutex.", """
use std::sync::Arc;
use [[tokio~std]]::sync::Mutex;
pub async fn refresh_total(total: Arc<Mutex<u32>>) -> u32 {
    let mut slot = total.lock().[[await~unwrap()]];
    let x = *slot;
    tokio::task::yield_now().await;
    *slot = $op;
    *slot
}
pub fn start_refresh() -> tokio::task::JoinHandle<u32> {
    tokio::spawn(refresh_total(Arc::new(Mutex::new(7))))
}
""", """
assert_eq!(start_refresh().await.unwrap(), $a);
let total = std::sync::Arc::new(tokio::sync::Mutex::new(11));
assert_eq!(refresh_total(total.clone()).await, $b);
assert_eq!(*total.lock().await, $b);
""")

family("pinned_delivery", TOK, "Poll a delivery once behind a biased ready branch, then resume it without restarting.", """
pub async fn deliver_once(x: u32, calls: &std::cell::Cell<u32>) -> u32 {
    let delivery = async {
        calls.set(calls.get() + 1);
        tokio::task::yield_now().await;
        $op
    };
    [[tokio::pin!(delivery);~]]
    tokio::select! {
        biased;
        v = &mut delivery => return v,
        () = std::future::ready(()) => {}
    }
    delivery.await
}
""", """
let calls = std::cell::Cell::new(0);
assert_eq!(deliver_once(7, &calls).await, $a);
assert_eq!(deliver_once(11, &calls).await, $b);
assert_eq!(calls.get(), 2);
""")

family("cancel_receipt", TOK, "When both inputs are ready, favor cancellation and keep the acknowledgement pending.", """
use tokio::sync::oneshot::Receiver;
pub async fn poll_receipt(stop: Receiver<()>, ack: &mut Receiver<u32>) -> Option<u32> {
    tokio::select! {
        biased;
        [[_ = stop => None,~v = &mut *ack => v.ok().map(|x| $op),]]
        [[v = ack => v.ok().map(|x| $op),~_ = stop => None,]]
    }
}
""", """
let (tx, stop) = tokio::sync::oneshot::channel();
let (send, mut ack) = tokio::sync::oneshot::channel();
tx.send(()).unwrap();
send.send($n).unwrap();
assert_eq!(poll_receipt(stop, &mut ack).await, None);
assert_eq!(ack.await.unwrap(), $n);
let (_tx, stop) = tokio::sync::oneshot::channel();
let (send, mut ack) = tokio::sync::oneshot::channel();
send.send(11).unwrap();
assert_eq!(poll_receipt(stop, &mut ack).await, Some($b));
""")

family("bounded_return", TOK, "Return scored payloads rejected by a full or closed mailbox.", """
use tokio::sync::mpsc::Sender;
pub fn offer_sample(tx: &Sender<u32>, x: u32) -> Result<(), u32> {
    tx.try_send($op)[[.map_err(|e| e.into_inner())~?]]
}
""", """
let (tx, mut rx) = tokio::sync::mpsc::channel(1);
assert_eq!(offer_sample(&tx, 7), Ok(()));
assert_eq!(offer_sample(&tx, 11), Err($b));
assert_eq!(rx.recv().await, Some($a));
rx.close();
assert_eq!(offer_sample(&tx, 7), Err($a));
""")

family("watch_final", TOK, "Process the last unseen watch version exactly once even after sender shutdown.", """
pub async fn final_versions(mut rx: tokio::sync::watch::Receiver<u32>) -> Vec<u32> {
    let mut values = Vec::new();
    while rx.[[changed().await.is_ok()~has_changed().unwrap_or(false)]] {
        let x = *rx.borrow_and_update();
        values.push($op);
    }
    values
}
""", """
let (tx, rx) = tokio::sync::watch::channel($n);
tx.send(7).unwrap();
tx.send(11).unwrap();
drop(tx);
assert_eq!(final_versions(rx).await, vec![$b]);
let (tx, rx) = tokio::sync::watch::channel(7);
drop(tx);
assert!(final_versions(rx).await.is_empty());
""")

family("broadcast_gap", TOK, "Count skipped broadcasts and score retained values until the channel closes.", """
mod feed;
use tokio::sync::broadcast::{Receiver, error::RecvError};

pub async fn read_feed(mut rx: Receiver<u32>) -> (u64, Vec<u32>) {
    let mut skipped = 0;
    let mut scores = Vec::new();
    loop {
        match rx.recv().await {
            Ok(x) => scores.push(feed::score(x)),
            [[Err(RecvError::Lagged(count)) => skipped += count,~]]
            Err(RecvError::Closed) => return (skipped, scores),
        }
    }
}
---feed
pub(crate) fn score(x: u32) -> u32 {
    $op
}
""", """
let (tx, rx) = tokio::sync::broadcast::channel(2);
for value in [1, 2, 7, 11] {
    tx.send(value).unwrap();
}
let fresh = tx.subscribe();
drop(tx);
assert_eq!(read_feed(rx).await, (2, vec![$a, $b]));
assert_eq!(read_feed(fresh).await, (0, vec![]));
""")

family("spawn_stream", TOK, "Spawn a Send consumer that drains a channel until every sender closes.", """
mod worker;
pub fn launch_stream<T: Into<u32>[[ + Send + 'static~]]>(rx: tokio::sync::mpsc::Receiver<T>)
    -> tokio::task::JoinHandle<Vec<u32>> {
    tokio::spawn(worker::collect_all(rx))
}
---worker
pub(crate) async fn collect_all<T: Into<u32>>(mut rx: tokio::sync::mpsc::Receiver<T>) -> Vec<u32> {
    let mut out = Vec::new();
    while let Some(value) = rx.recv().await {
        let x: u32 = value.into();
        out.push($op);
    }
    out
}
""", """
let (tx, rx) = tokio::sync::mpsc::channel(1);
let handle = launch_stream(rx);
tx.send(7u16).await.unwrap();
tx.send(11).await.unwrap();
drop(tx);
assert_eq!(handle.await.unwrap(), [$a, $b]);
""")

family("join_scores", TOK, "Collect sorted task scores, propagating both join failures and worker errors.", """
mod batch;
use tokio::task::{JoinError, JoinSet};

#[derive(Debug)]
pub enum BatchError { Join(JoinError), Worker(&'static str) }

pub async fn collect_scores(mut jobs: JoinSet<Result<u32, &'static str>>)
    -> Result<Vec<u32>, BatchError> {
    let mut scores = Vec::new();
    while let Some(result) = jobs.join_next().await {
        let x = result.map_err(BatchError::Join)?[[.map_err(BatchError::Worker)?~]];
        scores.push(x);
    }
    batch::score_and_sort(&mut scores);
    Ok(scores)
}
---batch
pub(crate) fn score_and_sort(values: &mut [u32]) {
    for value in values.iter_mut() {
        let x = *value;
        *value = $op;
    }
    values.sort_unstable();
}
""", """
use tokio::task::JoinSet;
let mut jobs = JoinSet::new();
jobs.spawn(async { Ok(11) });
jobs.spawn(async { Ok(7) });
let mut expected = vec![$a, $b];
expected.sort_unstable();
assert_eq!(collect_scores(jobs).await.unwrap(), expected);

let mut jobs = JoinSet::new();
jobs.spawn(async { Err("rejected") });
assert!(matches!(collect_scores(jobs).await, Err(BatchError::Worker("rejected"))));

let mut jobs = JoinSet::new();
jobs.spawn(std::future::pending());
jobs.abort_all();
assert!(matches!(collect_scores(jobs).await, Err(BatchError::Join(e)) if e.is_cancelled()));
""")

# Keep the numerical policies total on u32 and small on the two test probes.
POLICIES = [
    ("x.saturating_add(13)", 20, 24),
    ("x.wrapping_mul(5)", 35, 55),
    ("x.saturating_sub(3)", 4, 8),
    ("x.abs_diff(28)", 21, 17),
    ("x.rotate_left(3)", 56, 88),
    ("x.div_ceil(3)", 3, 4),
    ("x.max(18)", 18, 18),
    ("x ^ 29", 26, 22),
    ("x | 16", 23, 27),
    ("x.saturating_pow(2)", 49, 121),
    ("x.wrapping_add(6) / 2", 6, 8),
    ("x.saturating_mul(3).max(24)", 24, 33),
    ("x.wrapping_sub(1).rotate_left(1)", 12, 20),
    ("x.saturating_add(x.count_ones())", 10, 14),
    ("x.saturating_mul(2).abs_diff(41)", 27, 19),
]
CASES = [("camelCase", "setLimit"), ("SCREAMING_SNAKE_CASE", "SET_LIMIT"),
         ("snake_case", "set_limit"), ("kebab-case", "set-limit"), ("PascalCase", "SetLimit")]
KEYS = "route batch phase topic zone region tag version group owner origin action scope mode event".split()
EDIT = re.compile(r"\[\[(.*?)~(.*?)\]\](?!\])", re.S)


def build():
    for name, (cargo, goal, src, test) in FAMILIES.items():
        for i, (op, a, b) in enumerate(POLICIES):
            case, variant = CASES[i % len(CASES)]
            values = dict(op=op, a=a, b=b, n=i+2, key=KEYS[i], case=case, variant=variant)

            def render(body):
                return re.sub(r"\$(\w+)", lambda m: str(values[m[1]]), body)

            desc = render(goal)
            good, bad = [render(EDIT.sub(rf"\{k}", src)) + "\n" for k in (1, 2)]
            attr = "#[tokio::test]\nasync " if cargo == TOK else "#[test]\n"
            tests = (f"use knurl_task::*;\n{attr}fn check_{name}() {{\n"
                     + indent(render(test), "    ") + "\n}\n")
            category = {STD: "hard_rust_patterns", TOK: "tokio_async"}.get(cargo, "serde_error_crates")
            fid = f"rust12_{name}"
            row = dict(task_id=f"{fid}_{i:02}", family_id=fid, description=desc,
                       cargo_toml=cargo, category=category, test_code=tests,
                       source="synthetic_train_rust_v1_2", license="Apache-2.0",
                       error_code="", compiler_error="", verified=False)
            if "\n---" in src:
                row["category"] = "cross_file_async_tokio"
                for field, code in (("broken_files", bad), ("reference_files", good)):
                    lib, module = code.split("\n---")
                    stem, body = module.split("\n", 1)
                    row[field] = {"src/lib.rs": "// " + desc + "\n" + lib + "\n", f"src/{stem}.rs": body}
            else:
                row.update(broken_code="// " + desc + "\n" + bad,
                           reference_solution="// " + desc + "\n" + good)
            yield row


def audit(rows, data=HERE, production=False):
    """Pin the expansion and screen whole projects, individual files and tests."""
    from training.build_lang_bundle import Audit, units

    if production and any(r.get("verified") is not True for r in rows):
        raise ValueError("FAIL-CLOSED: unverified preview")
    screen = Audit(data, "rust_v1_2")
    held = set()
    for file in screen.counts:
        for line in (data / file).read_text().splitlines():
            task = json.loads(line)
            if "name" in task:
                task = dict(task_id=task["name"], broken_code=task["prompt"], test_code=task["tests"])
            held.update(old.fingerprints(task))

    baseline = data / "train_rust_v1_1_hard.jsonl"
    previous = list(old.build())
    baseline_count = len(previous)
    if baseline.exists() or production:
        actual = [json.loads(line) for line in baseline.read_text().splitlines()]
        if len(actual) != len(previous) or {r["task_id"] for r in actual} != {r["task_id"] for r in previous}:
            raise ValueError("FAIL-CLOSED: incomplete v1.1 training set")
        previous.extend(actual)
    for task in previous:
        held.update(old.fingerprints(task))
        screen.families.add(task.get("family_id") or task["task_id"].rsplit("_", 1)[0])

    expected = {r["task_id"]: r for r in build()}
    if len(rows) != 360 or len({r["task_id"] for r in rows}) != 360:
        raise ValueError("FAIL-CLOSED: expected 360 distinct repairs")
    shapes = {}
    for row in rows:
        tid, fid = row["task_id"], row["family_id"]
        screen.check(row, units(row, "rust"))
        for key in old.fingerprints(row):
            if key in held:
                raise ValueError(f"FAIL-CLOSED: {key[0]} overlap for {tid}")
            if key[0] == "structure" and shapes.setdefault(key, fid) != fid:
                raise ValueError(f"Shared source skeleton across families for {tid}")
        if tid not in expected:
            raise ValueError(f"Unexpected task ID {tid}")
        template = expected[tid]
        if any(row.get(k) != v for k, v in template.items()
               if k not in ("verified", "compiler_error", "error_code")):
            raise ValueError(f"Unexpected task content for {tid}")
        if row.get("broken_code", row.get("broken_files")) == row.get("reference_solution", row.get("reference_files")):
            raise ValueError(f"Missing fault for {tid}")
    for single, multi in (("broken_code", "broken_files"), ("reference_solution", "reference_files"),
                          ("test_code", "test_code")):
        if len({json.dumps(r.get(single, r.get(multi)), sort_keys=True) for r in rows}) != len(rows):
            raise ValueError(f"Duplicate {single}")
    return dict(screen.finish(), families=len(set(shapes.values())),
                categories=Counter(r["category"] for r in rows), baseline_rows=baseline_count)


def verify(rows, target, workers):
    from verifier.multifile_sandbox import MultiFileRustTask, verify_multifile_candidate
    from verifier.rust_sandbox import load_rewards_config

    if load_rewards_config()["execution"]["offline"] is not True:
        raise ValueError("Offline Cargo verification required")
    old.verify([r for r in rows if "broken_code" in r], target, workers)
    for row in rows:
        if "broken_files" not in row:
            continue
        task = MultiFileRustTask.from_dict({k: row[k] for k in MultiFileRustTask.__dataclass_fields__})
        ref = verify_multifile_candidate(task, task.reference_files, target_dir=target)
        if not (ref.compile_pass and ref.tests_pass and ref.clippy_clean):
            raise ValueError(f"{task.task_id}: reference failed {ref}")
        bad = verify_multifile_candidate(task, task.broken_files, target_dir=target, run_clippy=False)
        error = re.search(r"(?m)^error(?:\[(E\d{4})\])?: .*?\n\s*-->\s+src/", bad.check_stderr)
        if bad.compile_pass or bad.anti_cheat_triggered or not error:
            raise ValueError(f"{task.task_id}: expected compiler failure {bad}")
        row.update(compiler_error=bad.check_stderr[error.start():][:2400],
                   error_code=error.group(1) or "compile_error")
    for row in rows:
        row["verified"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--target-dir", type=Path, default=HERE.parent / "verifier/cargo_cache/target")
    parser.add_argument("--output", type=Path, default=HERE / "train_rust_v1_2_extra.jsonl")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    rows = list(build())
    print(json.dumps(audit(rows)))
    if args.verify:
        verify(rows, args.target_dir, args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"Wrote {len(rows)} tasks to {args.output}, verified={args.verify}")


if __name__ == "__main__":
    main()
