"""35 challenging std-only Rust repair tasks (`hard_rust_patterns`) for Knurl eval v2.

Covers multi-function stateful structs, split-borrows, self-referential refactors,
dyn-compatibility (`E0038`), higher-ranked trait bounds (`for<'a>`), custom borrowed
iterators, invariant mutable-reference traps, `impl Trait` lifetime capture, `RefCell`
guards, scoped/shared-state multithreading, recursive ASTs, closure traits, map entry
APIs, associated-type projection bounds, `Cow`, `Borrow<Q>`, `mem::replace`/`take`,
`mpsc` fan-in, `PhantomData`, `OnceLock`, and `slice::split_at_mut`.
"""

from __future__ import annotations

from data.cargo_templates import STD_CARGO_TOML
from verifier.rust_sandbox import RustTask


def build_hard_tasks() -> list[RustTask]:
    """Return 35 distinct, challenging std-only `hard_rust_patterns` RustTask items."""
    specs: list[dict[str, str]] = [
        # =====================================================================
        # 001-002: Split-borrow refactors (E0502)
        # =====================================================================
        {
            "task_id": "rust_hard_001",
            "error_code": "E0502",
            "description": "Split-borrow refactor when calling &mut self helper while iterating &self.orders",
            "broken_code": """\
/// Tracks submitted orders, running reconciled total, and audit entries.
#[derive(Default)]
pub struct OrderLedger {
    orders: Vec<(String, i64)>,
    audit_log: Vec<String>,
    reconciled_total: i64,
}

impl OrderLedger {
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends an order `(id, amount)` to the ledger.
    pub fn add_order(&mut self, id: impl Into<String>, amount: i64) {
        self.orders.push((id.into(), amount));
    }

    fn record_audit(&mut self, id: &str, amount: i64) {
        self.reconciled_total += amount;
        self.audit_log.push(format!("{id}:{amount}"));
    }

    /// Reconciles every order with `amount >= min_amount`, recording `"<id>:<amount>"`
    /// in the audit log, adding to `reconciled_total`, and returning the count matched.
    pub fn reconcile(&mut self, min_amount: i64) -> usize {
        let mut matched = 0;
        for (id, amount) in &self.orders {
            if *amount >= min_amount {
                self.record_audit(id, *amount);
                matched += 1;
            }
        }
        matched
    }

    pub fn reconciled_total(&self) -> i64 {
        self.reconciled_total
    }

    pub fn audit_log(&self) -> &[String] {
        &self.audit_log
    }
}
""",
            "reference_solution": """\
/// Tracks submitted orders, running reconciled total, and audit entries.
#[derive(Default)]
pub struct OrderLedger {
    orders: Vec<(String, i64)>,
    audit_log: Vec<String>,
    reconciled_total: i64,
}

impl OrderLedger {
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends an order `(id, amount)` to the ledger.
    pub fn add_order(&mut self, id: impl Into<String>, amount: i64) {
        self.orders.push((id.into(), amount));
    }

    fn push_audit(log: &mut Vec<String>, total: &mut i64, id: &str, amount: i64) {
        *total += amount;
        log.push(format!("{id}:{amount}"));
    }

    /// Reconciles every order with `amount >= min_amount`, recording `"<id>:<amount>"`
    /// in the audit log, adding to `reconciled_total`, and returning the count matched.
    pub fn reconcile(&mut self, min_amount: i64) -> usize {
        let mut matched = 0;
        for (id, amount) in &self.orders {
            if *amount >= min_amount {
                Self::push_audit(&mut self.audit_log, &mut self.reconciled_total, id, *amount);
                matched += 1;
            }
        }
        matched
    }

    pub fn reconciled_total(&self) -> i64 {
        self.reconciled_total
    }

    pub fn audit_log(&self) -> &[String] {
        &self.audit_log
    }
}
""",
            "test_code": """\
use knurl_task::OrderLedger;

#[test]
fn test_order_ledger_reconcile() {
    let mut ledger = OrderLedger::new();
    ledger.add_order("ord-1", 50);
    ledger.add_order("ord-2", 150);
    ledger.add_order("ord-3", 200);

    assert_eq!(ledger.reconcile(100), 2);
    assert_eq!(ledger.reconciled_total(), 350);
    assert_eq!(ledger.audit_log(), &["ord-2:150", "ord-3:200"]);

    ledger.add_order("ord-4", 100);
    assert_eq!(ledger.reconcile(100), 3);
    assert_eq!(ledger.reconciled_total(), 800);
    assert_eq!(ledger.audit_log().len(), 5);
}
""",
        },
        {
            "task_id": "rust_hard_002",
            "error_code": "E0502",
            "description": "Split-borrow refactor when flushing pending metrics into HashMap totals and peak tracker",
            "broken_code": """\
use std::collections::HashMap;

/// Buffers raw metric samples and flushes qualifying samples into per-key totals.
#[derive(Default)]
pub struct MetricAggregator {
    pending: Vec<(String, u64)>,
    totals: HashMap<String, u64>,
    peak: u64,
}

impl MetricAggregator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Queues a metric sample `(name, value)` for the next flush.
    pub fn enqueue(&mut self, name: impl Into<String>, value: u64) {
        self.pending.push((name.into(), value));
    }

    fn record_metric(&mut self, name: &str, value: u64) {
        let entry = self.totals.entry(name.to_string()).or_insert(0);
        *entry += value;
        if *entry > self.peak {
            self.peak = *entry;
        }
    }

    /// Applies all queued samples with `value >= min_value` to `totals` and `peak`,
    /// clears the pending queue, and returns how many samples were applied.
    pub fn flush_above(&mut self, min_value: u64) -> usize {
        let mut applied = 0;
        for (name, value) in &self.pending {
            if *value >= min_value {
                self.record_metric(name, *value);
                applied += 1;
            }
        }
        self.pending.clear();
        applied
    }

    pub fn total_for(&self, name: &str) -> u64 {
        self.totals.get(name).copied().unwrap_or(0)
    }

    pub fn peak(&self) -> u64 {
        self.peak
    }
}
""",
            "reference_solution": """\
use std::collections::HashMap;

/// Buffers raw metric samples and flushes qualifying samples into per-key totals.
#[derive(Default)]
pub struct MetricAggregator {
    pending: Vec<(String, u64)>,
    totals: HashMap<String, u64>,
    peak: u64,
}

impl MetricAggregator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Queues a metric sample `(name, value)` for the next flush.
    pub fn enqueue(&mut self, name: impl Into<String>, value: u64) {
        self.pending.push((name.into(), value));
    }

    fn apply_entry(totals: &mut HashMap<String, u64>, peak: &mut u64, name: &str, value: u64) {
        let entry = totals.entry(name.to_string()).or_insert(0);
        *entry += value;
        if *entry > *peak {
            *peak = *entry;
        }
    }

    /// Applies all queued samples with `value >= min_value` to `totals` and `peak`,
    /// clears the pending queue, and returns how many samples were applied.
    pub fn flush_above(&mut self, min_value: u64) -> usize {
        let mut applied = 0;
        for (name, value) in &self.pending {
            if *value >= min_value {
                Self::apply_entry(&mut self.totals, &mut self.peak, name, *value);
                applied += 1;
            }
        }
        self.pending.clear();
        applied
    }

    pub fn total_for(&self, name: &str) -> u64 {
        self.totals.get(name).copied().unwrap_or(0)
    }

    pub fn peak(&self) -> u64 {
        self.peak
    }
}
""",
            "test_code": """\
use knurl_task::MetricAggregator;

#[test]
fn test_metric_aggregator_flush() {
    let mut agg = MetricAggregator::new();
    agg.enqueue("cpu", 3);
    agg.enqueue("cpu", 12);
    agg.enqueue("mem", 20);
    agg.enqueue("cpu", 15);

    assert_eq!(agg.flush_above(10), 3);
    assert_eq!(agg.total_for("cpu"), 27);
    assert_eq!(agg.total_for("mem"), 20);
    assert_eq!(agg.peak(), 27);

    // Pending buffer was cleared, so a second flush applies nothing.
    assert_eq!(agg.flush_above(0), 0);
    agg.enqueue("mem", 10);
    assert_eq!(agg.flush_above(5), 1);
    assert_eq!(agg.total_for("mem"), 30);
    assert_eq!(agg.peak(), 30);
}
""",
        },
        # =====================================================================
        # 003-004: Self-referential struct -> Range / offset index refactors
        # =====================================================================
        {
            "task_id": "rust_hard_003",
            "error_code": "E0515",
            "description": "Self-referential ParsedRecords storing slices into owned String refactored to byte Ranges",
            "broken_code": """\
/// Owns a raw text buffer and indexes trimmed non-empty fields separated by `delim`.
pub struct ParsedRecords<'a> {
    raw: String,
    spans: Vec<&'a str>,
}

impl<'a> ParsedRecords<'a> {
    /// Splits `raw` on `delim`, trims each piece, discards empty pieces, and indexes them.
    pub fn parse(raw: String, delim: char) -> Self {
        let spans: Vec<&str> = raw
            .split(delim)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        Self { raw, spans }
    }

    pub fn len(&self) -> usize {
        self.spans.len()
    }

    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    pub fn get(&self, index: usize) -> Option<&str> {
        self.spans.get(index).copied()
    }

    pub fn all(&self) -> Vec<&str> {
        self.spans.clone()
    }

    pub fn raw(&self) -> &str {
        &self.raw
    }
}
""",
            "reference_solution": """\
use std::ops::Range;

/// Owns a raw text buffer and indexes trimmed non-empty fields separated by `delim`.
pub struct ParsedRecords {
    raw: String,
    spans: Vec<Range<usize>>,
}

impl ParsedRecords {
    /// Splits `raw` on `delim`, trims each piece, discards empty pieces, and indexes them.
    pub fn parse(raw: String, delim: char) -> Self {
        let mut spans = Vec::new();
        let mut offset = 0;
        let delim_len = delim.len_utf8();
        for part in raw.split(delim) {
            let trimmed = part.trim();
            if !trimmed.is_empty() {
                let leading = part.len() - part.trim_start().len();
                let start = offset + leading;
                let end = start + trimmed.len();
                spans.push(start..end);
            }
            offset += part.len() + delim_len;
        }
        Self { raw, spans }
    }

    pub fn len(&self) -> usize {
        self.spans.len()
    }

    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    pub fn get(&self, index: usize) -> Option<&str> {
        self.spans.get(index).map(|r| &self.raw[r.clone()])
    }

    pub fn all(&self) -> Vec<&str> {
        self.spans.iter().map(|r| &self.raw[r.clone()]).collect()
    }

    pub fn raw(&self) -> &str {
        &self.raw
    }
}
""",
            "test_code": """\
use knurl_task::ParsedRecords;

#[test]
fn test_parsed_records_basic_and_utf8() {
    let doc = ParsedRecords::parse("  alpha , beta,  , café ".to_string(), ',');
    assert_eq!(doc.len(), 3);
    assert!(!doc.is_empty());
    assert_eq!(doc.get(0), Some("alpha"));
    assert_eq!(doc.get(1), Some("beta"));
    assert_eq!(doc.get(2), Some("café"));
    assert_eq!(doc.get(3), None);
    assert_eq!(doc.all(), vec!["alpha", "beta", "café"]);
    assert_eq!(doc.raw(), "  alpha , beta,  , café ");

    let empty = ParsedRecords::parse(" , , ".to_string(), ',');
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
}
""",
        },
        {
            "task_id": "rust_hard_004",
            "error_code": "E0515",
            "description": "Self-referential LineIndex storing Vec<&str> into owned String refactored to byte offsets",
            "broken_code": """\
/// Owns multi-line text and provides O(1) indexed access to individual lines
/// (matching `str::lines()` semantics, stripping trailing `\\n` and `\\r\\n`).
pub struct LineIndex<'a> {
    source: String,
    lines: Vec<&'a str>,
}

impl<'a> LineIndex<'a> {
    pub fn new(source: String) -> Self {
        let lines: Vec<&str> = source.lines().collect();
        Self { source, lines }
    }

    pub fn line_count(&self) -> usize {
        self.lines.len()
    }

    pub fn line(&self, index: usize) -> Option<&str> {
        self.lines.get(index).copied()
    }

    /// Returns the first `(line_index, line_text)` containing `needle`.
    pub fn find_line(&self, needle: &str) -> Option<(usize, &str)> {
        self.lines
            .iter()
            .enumerate()
            .find(|(_, line)| line.contains(needle))
            .map(|(idx, line)| (idx, *line))
    }

    pub fn source(&self) -> &str {
        &self.source
    }
}
""",
            "reference_solution": """\
/// Owns multi-line text and provides O(1) indexed access to individual lines
/// (matching `str::lines()` semantics, stripping trailing `\\n` and `\\r\\n`).
pub struct LineIndex {
    source: String,
    ranges: Vec<(usize, usize)>,
}

impl LineIndex {
    pub fn new(source: String) -> Self {
        let mut ranges = Vec::new();
        let bytes = source.as_bytes();
        let mut start = 0;
        while start < bytes.len() {
            let mut end = start;
            while end < bytes.len() && bytes[end] != b'\\n' {
                end += 1;
            }
            let line_end = if end > start && bytes[end - 1] == b'\\r' {
                end - 1
            } else {
                end
            };
            ranges.push((start, line_end));
            start = if end < bytes.len() {
                end + 1
            } else {
                bytes.len()
            };
        }
        Self { source, ranges }
    }

    pub fn line_count(&self) -> usize {
        self.ranges.len()
    }

    pub fn line(&self, index: usize) -> Option<&str> {
        self.ranges.get(index).map(|&(s, e)| &self.source[s..e])
    }

    /// Returns the first `(line_index, line_text)` containing `needle`.
    pub fn find_line(&self, needle: &str) -> Option<(usize, &str)> {
        self.ranges
            .iter()
            .enumerate()
            .find_map(|(idx, &(s, e))| {
                let text = &self.source[s..e];
                text.contains(needle).then_some((idx, text))
            })
    }

    pub fn source(&self) -> &str {
        &self.source
    }
}
""",
            "test_code": """\
use knurl_task::LineIndex;

#[test]
fn test_line_index_crlf_and_search() {
    let idx = LineIndex::new("first line\\r\\nsecond: target\\nthird\\n".to_string());
    assert_eq!(idx.line_count(), 3);
    assert_eq!(idx.line(0), Some("first line"));
    assert_eq!(idx.line(1), Some("second: target"));
    assert_eq!(idx.line(2), Some("third"));
    assert_eq!(idx.line(3), None);
    assert_eq!(idx.find_line("target"), Some((1, "second: target")));
    assert_eq!(idx.find_line("missing"), None);
    assert!(idx.source().starts_with("first"));

    let empty = LineIndex::new(String::new());
    assert_eq!(empty.line_count(), 0);
}
""",
        },
        # =====================================================================
        # 005-007: dyn Trait object safety (E0038)
        # =====================================================================
        {
            "task_id": "rust_hard_005",
            "error_code": "E0038",
            "description": "Make EventSink dyn-compatible by bounding generic record_batch with Self: Sized",
            "broken_code": """\
/// Receives string events; concrete sinks also support generic batch ingestion.
pub trait EventSink {
    fn record(&mut self, event: String);
    fn count(&self) -> usize;

    fn record_batch<I>(&mut self, events: I)
    where
        I: IntoIterator<Item = String>,
    {
        for event in events {
            self.record(event);
        }
    }
}

#[derive(Default)]
pub struct MemorySink {
    events: Vec<String>,
}

impl MemorySink {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn events(&self) -> &[String] {
        &self.events
    }
}

impl EventSink for MemorySink {
    fn record(&mut self, event: String) {
        self.events.push(event);
    }

    fn count(&self) -> usize {
        self.events.len()
    }
}

#[derive(Default)]
pub struct CountingSink {
    total: usize,
}

impl CountingSink {
    pub fn new() -> Self {
        Self::default()
    }
}

impl EventSink for CountingSink {
    fn record(&mut self, _event: String) {
        self.total += 1;
    }

    fn count(&self) -> usize {
        self.total
    }
}

/// Broadcasts events to a heterogeneous collection of boxed `EventSink` trait objects.
#[derive(Default)]
pub struct EventRouter {
    sinks: Vec<Box<dyn EventSink>>,
}

impl EventRouter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_sink(&mut self, sink: Box<dyn EventSink>) {
        self.sinks.push(sink);
    }

    pub fn broadcast(&mut self, event: &str) {
        for sink in &mut self.sinks {
            sink.record(event.to_string());
        }
    }

    pub fn total_recorded(&self) -> usize {
        self.sinks.iter().map(|s| s.count()).sum()
    }
}
""",
            "reference_solution": """\
/// Receives string events; concrete sinks also support generic batch ingestion.
pub trait EventSink {
    fn record(&mut self, event: String);
    fn count(&self) -> usize;

    fn record_batch<I>(&mut self, events: I)
    where
        Self: Sized,
        I: IntoIterator<Item = String>,
    {
        for event in events {
            self.record(event);
        }
    }
}

#[derive(Default)]
pub struct MemorySink {
    events: Vec<String>,
}

impl MemorySink {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn events(&self) -> &[String] {
        &self.events
    }
}

impl EventSink for MemorySink {
    fn record(&mut self, event: String) {
        self.events.push(event);
    }

    fn count(&self) -> usize {
        self.events.len()
    }
}

#[derive(Default)]
pub struct CountingSink {
    total: usize,
}

impl CountingSink {
    pub fn new() -> Self {
        Self::default()
    }
}

impl EventSink for CountingSink {
    fn record(&mut self, _event: String) {
        self.total += 1;
    }

    fn count(&self) -> usize {
        self.total
    }
}

/// Broadcasts events to a heterogeneous collection of boxed `EventSink` trait objects.
#[derive(Default)]
pub struct EventRouter {
    sinks: Vec<Box<dyn EventSink>>,
}

impl EventRouter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_sink(&mut self, sink: Box<dyn EventSink>) {
        self.sinks.push(sink);
    }

    pub fn broadcast(&mut self, event: &str) {
        for sink in &mut self.sinks {
            sink.record(event.to_string());
        }
    }

    pub fn total_recorded(&self) -> usize {
        self.sinks.iter().map(|s| s.count()).sum()
    }
}
""",
            "test_code": """\
use knurl_task::{CountingSink, EventRouter, EventSink, MemorySink};

#[test]
fn test_event_router_and_batch() {
    let mut mem = MemorySink::new();
    mem.record_batch(["boot".to_string(), "ready".to_string()]);
    assert_eq!(mem.events(), &["boot", "ready"]);
    assert_eq!(mem.count(), 2);

    let mut router = EventRouter::new();
    router.add_sink(Box::new(mem));
    router.add_sink(Box::new(CountingSink::new()));
    router.broadcast("ping");
    router.broadcast("pong");

    // MemorySink had 2 + 2 = 4; CountingSink had 2.
    assert_eq!(router.total_recorded(), 6);
}
""",
        },
        {
            "task_id": "rust_hard_006",
            "error_code": "E0038",
            "description": "Make clonable Box<dyn TextRule> dyn-compatible using the clone_box trait pattern",
            "broken_code": """\
/// A text transformation rule that can be stored in a clonable `RuleEngine`.
pub trait TextRule: Clone {
    fn apply(&self, input: &str) -> String;
}

#[derive(Clone, Default)]
pub struct TrimRule;

impl TextRule for TrimRule {
    fn apply(&self, input: &str) -> String {
        input.trim().to_string()
    }
}

#[derive(Clone)]
pub struct ReplaceRule {
    from: String,
    to: String,
}

impl ReplaceRule {
    pub fn new(from: impl Into<String>, to: impl Into<String>) -> Self {
        Self {
            from: from.into(),
            to: to.into(),
        }
    }
}

impl TextRule for ReplaceRule {
    fn apply(&self, input: &str) -> String {
        input.replace(&self.from, &self.to)
    }
}

/// Applies an ordered sequence of boxed `TextRule`s and supports deep cloning.
#[derive(Clone, Default)]
pub struct RuleEngine {
    rules: Vec<Box<dyn TextRule>>,
}

impl RuleEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_rule(&mut self, rule: Box<dyn TextRule>) {
        self.rules.push(rule);
    }

    pub fn run(&self, input: &str) -> String {
        let mut current = input.to_string();
        for rule in &self.rules {
            current = rule.apply(&current);
        }
        current
    }
}
""",
            "reference_solution": """\
/// Helper supertrait enabling cloning of `Box<dyn TextRule>` trait objects.
pub trait CloneRule {
    fn clone_box(&self) -> Box<dyn TextRule>;
}

impl<T> CloneRule for T
where
    T: TextRule + Clone + 'static,
{
    fn clone_box(&self) -> Box<dyn TextRule> {
        Box::new(self.clone())
    }
}

/// A text transformation rule that can be stored in a clonable `RuleEngine`.
pub trait TextRule: CloneRule {
    fn apply(&self, input: &str) -> String;
}

impl Clone for Box<dyn TextRule> {
    fn clone(&self) -> Self {
        self.as_ref().clone_box()
    }
}

#[derive(Clone, Default)]
pub struct TrimRule;

impl TextRule for TrimRule {
    fn apply(&self, input: &str) -> String {
        input.trim().to_string()
    }
}

#[derive(Clone)]
pub struct ReplaceRule {
    from: String,
    to: String,
}

impl ReplaceRule {
    pub fn new(from: impl Into<String>, to: impl Into<String>) -> Self {
        Self {
            from: from.into(),
            to: to.into(),
        }
    }
}

impl TextRule for ReplaceRule {
    fn apply(&self, input: &str) -> String {
        input.replace(&self.from, &self.to)
    }
}

/// Applies an ordered sequence of boxed `TextRule`s and supports deep cloning.
#[derive(Clone, Default)]
pub struct RuleEngine {
    rules: Vec<Box<dyn TextRule>>,
}

impl RuleEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_rule(&mut self, rule: Box<dyn TextRule>) {
        self.rules.push(rule);
    }

    pub fn run(&self, input: &str) -> String {
        let mut current = input.to_string();
        for rule in &self.rules {
            current = rule.apply(&current);
        }
        current
    }
}
""",
            "test_code": """\
use knurl_task::{ReplaceRule, RuleEngine, TrimRule};

#[test]
fn test_rule_engine_deep_clone() {
    let mut base = RuleEngine::new();
    base.add_rule(Box::new(TrimRule));
    base.add_rule(Box::new(ReplaceRule::new(" ", "_")));

    let mut extended = base.clone();
    extended.add_rule(Box::new(ReplaceRule::new("_", "-")));

    assert_eq!(base.run("  hello world  "), "hello_world");
    assert_eq!(extended.run("  hello world  "), "hello-world");
}
""",
        },
        {
            "task_id": "rust_hard_007",
            "error_code": "E0038",
            "description": "Make Formatter dyn-compatible by restricting associated Self constructor with where Self: Sized",
            "broken_code": """\
/// Formats text strings; concrete formatters also provide a default `identity()` constructor.
pub trait Formatter {
    fn identity() -> Self;
    fn label(&self) -> &str;
    fn format(&self, text: &str) -> String;
}

pub struct UpperFormatter;

impl Formatter for UpperFormatter {
    fn identity() -> Self {
        Self
    }

    fn label(&self) -> &str {
        "upper"
    }

    fn format(&self, text: &str) -> String {
        text.to_uppercase()
    }
}

pub struct BracketFormatter {
    open: String,
    close: String,
}

impl BracketFormatter {
    pub fn new(open: impl Into<String>, close: impl Into<String>) -> Self {
        Self {
            open: open.into(),
            close: close.into(),
        }
    }
}

impl Formatter for BracketFormatter {
    fn identity() -> Self {
        Self::new("[", "]")
    }

    fn label(&self) -> &str {
        "bracket"
    }

    fn format(&self, text: &str) -> String {
        format!("{}{text}{}", self.open, self.close)
    }
}

/// Runs a sequence of boxed `Formatter` stages over input text.
#[derive(Default)]
pub struct FormatChain {
    stages: Vec<Box<dyn Formatter>>,
}

impl FormatChain {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, stage: Box<dyn Formatter>) {
        self.stages.push(stage);
    }

    pub fn labels(&self) -> Vec<&str> {
        self.stages.iter().map(|s| s.label()).collect()
    }

    pub fn apply(&self, text: &str) -> String {
        let mut out = text.to_string();
        for stage in &self.stages {
            out = stage.format(&out);
        }
        out
    }
}
""",
            "reference_solution": """\
/// Formats text strings; concrete formatters also provide a default `identity()` constructor.
pub trait Formatter {
    fn identity() -> Self
    where
        Self: Sized;

    fn label(&self) -> &str;
    fn format(&self, text: &str) -> String;
}

pub struct UpperFormatter;

impl Formatter for UpperFormatter {
    fn identity() -> Self {
        Self
    }

    fn label(&self) -> &str {
        "upper"
    }

    fn format(&self, text: &str) -> String {
        text.to_uppercase()
    }
}

pub struct BracketFormatter {
    open: String,
    close: String,
}

impl BracketFormatter {
    pub fn new(open: impl Into<String>, close: impl Into<String>) -> Self {
        Self {
            open: open.into(),
            close: close.into(),
        }
    }
}

impl Formatter for BracketFormatter {
    fn identity() -> Self {
        Self::new("[", "]")
    }

    fn label(&self) -> &str {
        "bracket"
    }

    fn format(&self, text: &str) -> String {
        format!("{}{text}{}", self.open, self.close)
    }
}

/// Runs a sequence of boxed `Formatter` stages over input text.
#[derive(Default)]
pub struct FormatChain {
    stages: Vec<Box<dyn Formatter>>,
}

impl FormatChain {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, stage: Box<dyn Formatter>) {
        self.stages.push(stage);
    }

    pub fn labels(&self) -> Vec<&str> {
        self.stages.iter().map(|s| s.label()).collect()
    }

    pub fn apply(&self, text: &str) -> String {
        let mut out = text.to_string();
        for stage in &self.stages {
            out = stage.format(&out);
        }
        out
    }
}
""",
            "test_code": """\
use knurl_task::{BracketFormatter, FormatChain, Formatter, UpperFormatter};

#[test]
fn test_format_chain_and_identity() {
    let mut chain = FormatChain::new();
    chain.push(Box::new(UpperFormatter::identity()));
    chain.push(Box::new(BracketFormatter::identity()));
    chain.push(Box::new(BracketFormatter::new("<", ">")));

    assert_eq!(chain.labels(), vec!["upper", "bracket", "bracket"]);
    assert_eq!(chain.apply("rust"), "<[RUST]>");
}
""",
        },
        # =====================================================================
        # 008-009: Higher-Ranked Trait Bounds (for<'a> Fn(&'a str) -> &'a str)
        # =====================================================================
        {
            "task_id": "rust_hard_008",
            "error_code": "hrtb_mismatch",
            "description": "Replace fixed lifetime Fn(&'a str) -> &'a str with HRTB for<'a> Fn(&'a str) -> &'a str",
            "broken_code": """\
use std::marker::PhantomData;

/// Applies a borrowing slice extractor to locally constructed and borrowed lines.
pub struct LineProcessor<'a, F>
where
    F: Fn(&'a str) -> &'a str,
{
    extract: F,
    _marker: PhantomData<&'a ()>,
}

impl<'a, F> LineProcessor<'a, F>
where
    F: Fn(&'a str) -> &'a str,
{
    pub fn new(extract: F) -> Self {
        Self {
            extract,
            _marker: PhantomData,
        }
    }

    /// Formats `"{prefix}:{body}"` locally, applies the extractor, and returns an owned `String`.
    pub fn process_pair(&self, prefix: &str, body: &str) -> String {
        let combined = format!("{prefix}:{body}");
        (self.extract)(&combined).to_string()
    }

    /// Applies the extractor to every line of `text` and collects owned results.
    pub fn process_lines(&self, text: &str) -> Vec<String> {
        text.lines()
            .map(|line| (self.extract)(line).to_string())
            .collect()
    }
}
""",
            "reference_solution": """\
/// Applies a borrowing slice extractor to locally constructed and borrowed lines.
pub struct LineProcessor<F>
where
    F: for<'a> Fn(&'a str) -> &'a str,
{
    extract: F,
}

impl<F> LineProcessor<F>
where
    F: for<'a> Fn(&'a str) -> &'a str,
{
    pub fn new(extract: F) -> Self {
        Self { extract }
    }

    /// Formats `"{prefix}:{body}"` locally, applies the extractor, and returns an owned `String`.
    pub fn process_pair(&self, prefix: &str, body: &str) -> String {
        let combined = format!("{prefix}:{body}");
        (self.extract)(&combined).to_string()
    }

    /// Applies the extractor to every line of `text` and collects owned results.
    pub fn process_lines(&self, text: &str) -> Vec<String> {
        text.lines()
            .map(|line| (self.extract)(line).to_string())
            .collect()
    }
}
""",
            "test_code": """\
use knurl_task::LineProcessor;

#[test]
fn test_line_processor_hrtb() {
    let trimmer = LineProcessor::new(str::trim);
    assert_eq!(trimmer.process_pair("  key", "val  "), "key:val");
    assert_eq!(trimmer.process_lines("  a \\n b  \\n"), vec!["a", "b"]);

    let after_colon = LineProcessor::new(|s: &str| {
        s.split_once(':').map_or(s, |(_, rhs)| rhs.trim())
    });
    assert_eq!(after_colon.process_pair("tag", "  payload "), "payload");
    assert_eq!(after_colon.process_lines("k1: v1\\nk2: v2"), vec!["v1", "v2"]);
}
""",
        },
        {
            "task_id": "rust_hard_009",
            "error_code": "hrtb_mismatch",
            "description": "Use Box<dyn for<'a> Fn(&'a str) -> &'a str> in SlicePipeline so steps run on local Strings",
            "broken_code": """\
type SliceStep<'a> = Box<dyn Fn(&'a str) -> &'a str + 'a>;

/// Chains dynamic slice-to-slice steps over joined text.
#[derive(Default)]
pub struct SlicePipeline<'a> {
    steps: Vec<SliceStep<'a>>,
}

impl<'a> SlicePipeline<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_step<F>(&mut self, step: F)
    where
        F: Fn(&'a str) -> &'a str + 'a,
    {
        self.steps.push(Box::new(step));
    }

    /// Joins `parts` with `sep`, then feeds the string through each step in order.
    pub fn run_joined(&self, parts: &[&str], sep: &str) -> String {
        let mut current = parts.join(sep);
        for step in &self.steps {
            current = step(&current).to_string();
        }
        current
    }
}
""",
            "reference_solution": """\
type SliceStep = Box<dyn for<'a> Fn(&'a str) -> &'a str>;

/// Chains dynamic slice-to-slice steps over joined text.
#[derive(Default)]
pub struct SlicePipeline {
    steps: Vec<SliceStep>,
}

impl SlicePipeline {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_step<F>(&mut self, step: F)
    where
        F: for<'a> Fn(&'a str) -> &'a str + 'static,
    {
        self.steps.push(Box::new(step));
    }

    /// Joins `parts` with `sep`, then feeds the string through each step in order.
    pub fn run_joined(&self, parts: &[&str], sep: &str) -> String {
        let mut current = parts.join(sep);
        for step in &self.steps {
            current = step(&current).to_string();
        }
        current
    }
}
""",
            "test_code": """\
use knurl_task::SlicePipeline;

#[test]
fn test_slice_pipeline_hrtb_boxed() {
    let mut pipe = SlicePipeline::new();
    pipe.add_step(str::trim);
    pipe.add_step(|s: &str| s.strip_prefix("pkg/").unwrap_or(s));
    pipe.add_step(|s: &str| s.strip_suffix(".rs").unwrap_or(s));

    assert_eq!(pipe.run_joined(&["  pkg", "core", "lib.rs  "], "/"), "core/lib");
    assert_eq!(pipe.run_joined(&["  main.rs "], "/"), "main");
}
""",
        },
        # =====================================================================
        # 010-011: Custom Iterators yielding borrowed &'a mut [T] / &'a str
        # =====================================================================
        {
            "task_id": "rust_hard_010",
            "error_code": "lifetime_outlives",
            "description": "Custom Iterator yielding &'a mut [T] slices using std::mem::take to avoid lifetime lock",
            "broken_code": """\
/// Iterator yielding non-overlapping mutable chunks of length `chunk_size`
/// (with the final chunk possibly shorter).
pub struct MutChunks<'a, T> {
    slice: &'a mut [T],
    chunk_size: usize,
}

impl<'a, T> MutChunks<'a, T> {
    pub fn new(slice: &'a mut [T], chunk_size: usize) -> Self {
        assert!(chunk_size > 0, "chunk_size must be positive");
        Self { slice, chunk_size }
    }
}

impl<'a, T> Iterator for MutChunks<'a, T> {
    type Item = &'a mut [T];

    fn next(&mut self) -> Option<Self::Item> {
        if self.slice.is_empty() {
            return None;
        }
        let take = self.chunk_size.min(self.slice.len());
        let (head, tail) = self.slice.split_at_mut(take);
        self.slice = tail;
        Some(head)
    }
}

/// Multiplies every element in the `i`-th chunk (0-indexed) by `(i + 1) as i64`.
pub fn scale_chunks(data: &mut [i64], chunk_size: usize) {
    for (idx, chunk) in MutChunks::new(data, chunk_size).enumerate() {
        let factor = (idx + 1) as i64;
        for item in chunk {
            *item *= factor;
        }
    }
}
""",
            "reference_solution": """\
/// Iterator yielding non-overlapping mutable chunks of length `chunk_size`
/// (with the final chunk possibly shorter).
pub struct MutChunks<'a, T> {
    slice: &'a mut [T],
    chunk_size: usize,
}

impl<'a, T> MutChunks<'a, T> {
    pub fn new(slice: &'a mut [T], chunk_size: usize) -> Self {
        assert!(chunk_size > 0, "chunk_size must be positive");
        Self { slice, chunk_size }
    }
}

impl<'a, T> Iterator for MutChunks<'a, T> {
    type Item = &'a mut [T];

    fn next(&mut self) -> Option<Self::Item> {
        if self.slice.is_empty() {
            return None;
        }
        let slice = std::mem::take(&mut self.slice);
        let take = self.chunk_size.min(slice.len());
        let (head, tail) = slice.split_at_mut(take);
        self.slice = tail;
        Some(head)
    }
}

/// Multiplies every element in the `i`-th chunk (0-indexed) by `(i + 1) as i64`.
pub fn scale_chunks(data: &mut [i64], chunk_size: usize) {
    for (idx, chunk) in MutChunks::new(data, chunk_size).enumerate() {
        let factor = (idx + 1) as i64;
        for item in chunk {
            *item *= factor;
        }
    }
}
""",
            "test_code": """\
use knurl_task::{scale_chunks, MutChunks};

#[test]
fn test_mut_chunks_and_scale() {
    let mut vals = vec![1, 2, 3, 4, 5];
    scale_chunks(&mut vals, 2);
    assert_eq!(vals, vec![1, 2, 6, 8, 15]);

    let mut words = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    let mut chunks = MutChunks::new(&mut words, 2);
    let first = chunks.next().unwrap();
    let second = chunks.next().unwrap();
    assert!(chunks.next().is_none());
    first[0].push('!');
    second[0].push('?');
    assert_eq!(words, vec!["a!", "b", "c?"]);
}
""",
        },
        {
            "task_id": "rust_hard_011",
            "error_code": "lifetime_outlives",
            "description": "Custom &'a str Iterator decoupling input lifetime 'a from delimiter lifetime 'b",
            "broken_code": """\
/// Iterator yielding non-empty `&'a str` segments separated by `delim`.
pub struct SplitDelim<'a> {
    rest: &'a str,
    delim: &'a str,
}

impl<'a> SplitDelim<'a> {
    pub fn new(text: &'a str, delim: &'a str) -> Self {
        Self { rest: text, delim }
    }
}

impl<'a> Iterator for SplitDelim<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        if self.delim.is_empty() {
            if self.rest.is_empty() {
                return None;
            }
            let all = self.rest;
            self.rest = "";
            return Some(all);
        }
        loop {
            if self.rest.is_empty() {
                return None;
            }
            if let Some(idx) = self.rest.find(self.delim) {
                let head = &self.rest[..idx];
                self.rest = &self.rest[idx + self.delim.len()..];
                if !head.is_empty() {
                    return Some(head);
                }
            } else {
                let tail = self.rest;
                self.rest = "";
                return Some(tail);
            }
        }
    }
}

/// Owned text wrapper supporting splitting by dynamically constructed delimiters.
pub struct TextDoc {
    content: String,
}

impl TextDoc {
    pub fn new(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
        }
    }

    /// Splits the document by a single character repeated `repeat` times,
    /// returning borrowed slices pointing into `self`.
    pub fn split_by_repeated(&self, ch: char, repeat: usize) -> Vec<&str> {
        let delim = ch.to_string().repeat(repeat);
        SplitDelim::new(&self.content, &delim).collect()
    }
}
""",
            "reference_solution": """\
/// Iterator yielding non-empty `&'a str` segments separated by `delim`.
pub struct SplitDelim<'a, 'b> {
    rest: &'a str,
    delim: &'b str,
}

impl<'a, 'b> SplitDelim<'a, 'b> {
    pub fn new(text: &'a str, delim: &'b str) -> Self {
        Self { rest: text, delim }
    }
}

impl<'a, 'b> Iterator for SplitDelim<'a, 'b> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        if self.delim.is_empty() {
            if self.rest.is_empty() {
                return None;
            }
            let all = self.rest;
            self.rest = "";
            return Some(all);
        }
        loop {
            if self.rest.is_empty() {
                return None;
            }
            if let Some(idx) = self.rest.find(self.delim) {
                let head = &self.rest[..idx];
                self.rest = &self.rest[idx + self.delim.len()..];
                if !head.is_empty() {
                    return Some(head);
                }
            } else {
                let tail = self.rest;
                self.rest = "";
                return Some(tail);
            }
        }
    }
}

/// Owned text wrapper supporting splitting by dynamically constructed delimiters.
pub struct TextDoc {
    content: String,
}

impl TextDoc {
    pub fn new(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
        }
    }

    /// Splits the document by a single character repeated `repeat` times,
    /// returning borrowed slices pointing into `self`.
    pub fn split_by_repeated(&self, ch: char, repeat: usize) -> Vec<&str> {
        let delim = ch.to_string().repeat(repeat);
        SplitDelim::new(&self.content, &delim).collect()
    }
}
""",
            "test_code": """\
use knurl_task::{SplitDelim, TextDoc};

#[test]
fn test_split_delim_independent_lifetimes() {
    let doc = TextDoc::new("--alpha--beta----gamma--");
    assert_eq!(doc.split_by_repeated('-', 2), vec!["alpha", "beta", "gamma"]);
    assert_eq!(doc.split_by_repeated('-', 0), vec!["--alpha--beta----gamma--"]);

    let text = String::from("a::b::::c");
    let parts: Vec<&str> = {
        let delim = String::from("::");
        SplitDelim::new(&text, &delim).collect()
    };
    assert_eq!(parts, vec!["a", "b", "c"]);
}
""",
        },
        # =====================================================================
        # 012-013: Invariant mutable reference lifetime traps (E0499)
        # =====================================================================
        {
            "task_id": "rust_hard_012",
            "error_code": "E0499",
            "description": "Fix &'a mut self locking TokenScanner forever by separating self borrow from 'a",
            "broken_code": """\
/// Zero-copy whitespace token scanner over an input string slice.
pub struct TokenScanner<'a> {
    input: &'a str,
    pos: usize,
}

impl<'a> TokenScanner<'a> {
    pub fn new(input: &'a str) -> Self {
        Self { input, pos: 0 }
    }

    /// Advances past leading whitespace and returns the next whitespace-delimited token.
    pub fn next_token(&'a mut self) -> Option<&'a str> {
        let rest = &self.input[self.pos..];
        let trimmed = rest.trim_start();
        let skipped = rest.len() - trimmed.len();
        self.pos += skipped;
        if trimmed.is_empty() {
            return None;
        }
        let end = trimmed.find(char::is_whitespace).unwrap_or(trimmed.len());
        let token = &self.input[self.pos..self.pos + end];
        self.pos += end;
        Some(token)
    }

    /// Collects all remaining tokens into a `Vec` referencing the original input.
    pub fn collect_remaining(&'a mut self) -> Vec<&'a str> {
        let mut out = Vec::new();
        while let Some(tok) = self.next_token() {
            out.push(tok);
        }
        out
    }

    pub fn remaining(&self) -> &'a str {
        &self.input[self.pos..]
    }
}
""",
            "reference_solution": """\
/// Zero-copy whitespace token scanner over an input string slice.
pub struct TokenScanner<'a> {
    input: &'a str,
    pos: usize,
}

impl<'a> TokenScanner<'a> {
    pub fn new(input: &'a str) -> Self {
        Self { input, pos: 0 }
    }

    /// Advances past leading whitespace and returns the next whitespace-delimited token.
    pub fn next_token(&mut self) -> Option<&'a str> {
        let rest = &self.input[self.pos..];
        let trimmed = rest.trim_start();
        let skipped = rest.len() - trimmed.len();
        self.pos += skipped;
        if trimmed.is_empty() {
            return None;
        }
        let end = trimmed.find(char::is_whitespace).unwrap_or(trimmed.len());
        let token = &self.input[self.pos..self.pos + end];
        self.pos += end;
        Some(token)
    }

    /// Collects all remaining tokens into a `Vec` referencing the original input.
    pub fn collect_remaining(&mut self) -> Vec<&'a str> {
        let mut out = Vec::new();
        while let Some(tok) = self.next_token() {
            out.push(tok);
        }
        out
    }

    pub fn remaining(&self) -> &'a str {
        &self.input[self.pos..]
    }
}
""",
            "test_code": """\
use knurl_task::TokenScanner;

#[test]
fn test_token_scanner_sequential_borrows() {
    let text = String::from("  let   x = 42  ");
    let mut scanner = TokenScanner::new(&text);
    let first = scanner.next_token();
    let second = scanner.next_token();
    assert_eq!(first, Some("let"));
    assert_eq!(second, Some("x"));
    assert_eq!(scanner.remaining(), " = 42  ");
    let rest = scanner.collect_remaining();
    assert_eq!(rest, vec!["=", "42"]);
    assert_eq!(scanner.next_token(), None);
}
""",
        },
        {
            "task_id": "rust_hard_013",
            "error_code": "E0499",
            "description": "Fix invariant &'a mut &'a str parameter locking cursor across consecutive take_until calls",
            "broken_code": """\
/// Consumes and returns the prefix of `*cursor` before `delim` (or all of `*cursor`
/// if `delim` is absent), advancing `*cursor` past `delim`.
pub fn take_until<'a>(cursor: &'a mut &'a str, delim: char) -> &'a str {
    if let Some(idx) = cursor.find(delim) {
        let head = &cursor[..idx];
        *cursor = &cursor[idx + delim.len_utf8()..];
        head
    } else {
        let all = *cursor;
        *cursor = "";
        all
    }
}

/// Parses three `':'`-separated fields from `input`.
pub fn parse_triple(input: &str) -> (&str, &str, &str) {
    let mut cursor = input;
    let first = take_until(&mut cursor, ':');
    let second = take_until(&mut cursor, ':');
    let third = take_until(&mut cursor, ':');
    (first, second, third)
}

/// Parses `';'`-separated `"key=value"` pairs from `input`.
pub fn parse_kv_list(input: &str) -> Vec<(&str, &str)> {
    let mut cursor = input;
    let mut out = Vec::new();
    while !cursor.is_empty() {
        let mut entry = take_until(&mut cursor, ';');
        if entry.is_empty() {
            continue;
        }
        let key = take_until(&mut entry, '=');
        out.push((key, entry));
    }
    out
}
""",
            "reference_solution": """\
/// Consumes and returns the prefix of `*cursor` before `delim` (or all of `*cursor`
/// if `delim` is absent), advancing `*cursor` past `delim`.
pub fn take_until<'a>(cursor: &mut &'a str, delim: char) -> &'a str {
    if let Some(idx) = cursor.find(delim) {
        let head = &cursor[..idx];
        *cursor = &cursor[idx + delim.len_utf8()..];
        head
    } else {
        let all = *cursor;
        *cursor = "";
        all
    }
}

/// Parses three `':'`-separated fields from `input`.
pub fn parse_triple(input: &str) -> (&str, &str, &str) {
    let mut cursor = input;
    let first = take_until(&mut cursor, ':');
    let second = take_until(&mut cursor, ':');
    let third = take_until(&mut cursor, ':');
    (first, second, third)
}

/// Parses `';'`-separated `"key=value"` pairs from `input`.
pub fn parse_kv_list(input: &str) -> Vec<(&str, &str)> {
    let mut cursor = input;
    let mut out = Vec::new();
    while !cursor.is_empty() {
        let mut entry = take_until(&mut cursor, ';');
        if entry.is_empty() {
            continue;
        }
        let key = take_until(&mut entry, '=');
        out.push((key, entry));
    }
    out
}
""",
            "test_code": """\
use knurl_task::{parse_kv_list, parse_triple, take_until};

#[test]
fn test_invariant_cursor_parsers() {
    assert_eq!(parse_triple("host:8080:tls"), ("host", "8080", "tls"));
    assert_eq!(parse_triple("only-one"), ("only-one", "", ""));

    let pairs = parse_kv_list("a=1;b=two;;c=3");
    assert_eq!(pairs, vec![("a", "1"), ("b", "two"), ("c", "3")]);

    let mut cur = "x|y|z";
    let a = take_until(&mut cur, '|');
    let b = take_until(&mut cur, '|');
    assert_eq!((a, b, cur), ("x", "y", "z"));
}
""",
        },
        # =====================================================================
        # 014: Returning impl Iterator<Item = &'a str> + 'a capturing lifetimes
        # =====================================================================
        {
            "task_id": "rust_hard_014",
            "error_code": "impl_trait_capture",
            "description": "Capture multiple input lifetimes in returned impl Iterator<Item = &'a str> + 'a",
            "broken_code": """\
/// Stores catalog paths and supports lazy filtered iteration.
#[derive(Default)]
pub struct Catalog {
    entries: Vec<String>,
}

impl Catalog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, entry: impl Into<String>) {
        self.entries.push(entry.into());
    }

    /// Lazily yields all entries starting with `prefix` and containing `needle`.
    pub fn search<'a>(&'a self, prefix: &str, needle: &str) -> impl Iterator<Item = &'a str> {
        self.entries
            .iter()
            .map(String::as_str)
            .filter(move |s| s.starts_with(prefix) && s.contains(needle))
    }
}
""",
            "reference_solution": """\
/// Stores catalog paths and supports lazy filtered iteration.
#[derive(Default)]
pub struct Catalog {
    entries: Vec<String>,
}

impl Catalog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, entry: impl Into<String>) {
        self.entries.push(entry.into());
    }

    /// Lazily yields all entries starting with `prefix` and containing `needle`.
    pub fn search<'a>(
        &'a self,
        prefix: &'a str,
        needle: &'a str,
    ) -> impl Iterator<Item = &'a str> + 'a {
        self.entries
            .iter()
            .map(String::as_str)
            .filter(move |s| s.starts_with(prefix) && s.contains(needle))
    }
}
""",
            "test_code": """\
use knurl_task::Catalog;

#[test]
fn test_catalog_search_impl_iterator() {
    let mut cat = Catalog::new();
    cat.add("api/v1/users");
    cat.add("api/v2/users");
    cat.add("api/v2/orders");
    cat.add("web/v2/users");

    let prefix = String::from("api/");
    let needle = String::from("v2");
    let found: Vec<&str> = cat.search(&prefix, &needle).collect();
    assert_eq!(found, vec!["api/v2/users", "api/v2/orders"]);

    assert_eq!(cat.search("web/", "orders").count(), 0);
}
""",
        },
        # =====================================================================
        # 015-016: RefCell borrow-scope & Ref::filter_map guards
        # =====================================================================
        {
            "task_id": "rust_hard_015",
            "error_code": "E0505",
            "description": "Use Ref::filter_map to project Option<Ref<'_, str>> from RefCell<HashMap<String, String>>",
            "broken_code": """\
use std::cell::{Cell, Ref, RefCell};
use std::collections::HashMap;

/// Interior-mutable string lookup table tracking cache hit count without cloning on read.
#[derive(Default)]
pub struct MemoTable {
    map: RefCell<HashMap<String, String>>,
    hits: Cell<usize>,
}

impl MemoTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&self, key: impl Into<String>, value: impl Into<String>) {
        self.map.borrow_mut().insert(key.into(), value.into());
    }

    /// Returns a `Ref` guard to the stored string for `key` and increments `hits` if present.
    pub fn get(&self, key: &str) -> Option<Ref<'_, str>> {
        let guard = self.map.borrow();
        let val = guard.get(key)?;
        self.hits.set(self.hits.get() + 1);
        Some(Ref::map(guard, |_| val.as_str()))
    }

    pub fn hits(&self) -> usize {
        self.hits.get()
    }
}
""",
            "reference_solution": """\
use std::cell::{Cell, Ref, RefCell};
use std::collections::HashMap;

/// Interior-mutable string lookup table tracking cache hit count without cloning on read.
#[derive(Default)]
pub struct MemoTable {
    map: RefCell<HashMap<String, String>>,
    hits: Cell<usize>,
}

impl MemoTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&self, key: impl Into<String>, value: impl Into<String>) {
        self.map.borrow_mut().insert(key.into(), value.into());
    }

    /// Returns a `Ref` guard to the stored string for `key` and increments `hits` if present.
    pub fn get(&self, key: &str) -> Option<Ref<'_, str>> {
        let mapped = Ref::filter_map(self.map.borrow(), |m| m.get(key).map(String::as_str)).ok()?;
        self.hits.set(self.hits.get() + 1);
        Some(mapped)
    }

    pub fn hits(&self) -> usize {
        self.hits.get()
    }
}
""",
            "test_code": """\
use knurl_task::MemoTable;

#[test]
fn test_memo_table_ref_filter_map() {
    let table = MemoTable::new();
    table.insert("env", "prod");
    table.insert("region", "us-west");

    assert_eq!(table.get("missing").as_deref(), None);
    assert_eq!(table.hits(), 0);

    {
        let r1 = table.get("env").unwrap();
        let r2 = table.get("region").unwrap();
        assert_eq!(&*r1, "prod");
        assert_eq!(&*r2, "us-west");
    }
    assert_eq!(table.hits(), 2);

    // Guards were dropped, so mutating again succeeds cleanly.
    table.insert("env", "staging");
    assert_eq!(table.get("env").as_deref(), Some("staging"));
    assert_eq!(table.hits(), 3);
}
""",
        },
        {
            "task_id": "rust_hard_016",
            "error_code": "E0515",
            "description": "Avoid returning &str referencing local RefCell::borrow() guard and drop guard before borrow_mut",
            "broken_code": """\
use std::cell::RefCell;

/// Interior-mutable audit log supporting deduplicated appends and summary formatting.
#[derive(Default)]
pub struct AuditBuffer {
    entries: RefCell<Vec<String>>,
}

impl AuditBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&self, msg: impl Into<String>) {
        self.entries.borrow_mut().push(msg.into());
    }

    fn last_entry(&self) -> Option<&str> {
        let guard = self.entries.borrow();
        guard.last().map(String::as_str)
    }

    /// Appends `msg` only if it differs from the most recent entry; returns `true` if appended.
    pub fn record_dedup(&self, msg: &str) -> bool {
        if self.last_entry() == Some(msg) {
            return false;
        }
        self.entries.borrow_mut().push(msg.to_string());
        true
    }

    /// Returns `"<count>: <latest>"` or `None` if the buffer is empty.
    pub fn latest_summary(&self) -> Option<String> {
        let last = self.last_entry()?;
        let count = self.entries.borrow().len();
        Some(format!("{count}: {last}"))
    }

    pub fn len(&self) -> usize {
        self.entries.borrow().len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.borrow().is_empty()
    }
}
""",
            "reference_solution": """\
use std::cell::{Ref, RefCell};

/// Interior-mutable audit log supporting deduplicated appends and summary formatting.
#[derive(Default)]
pub struct AuditBuffer {
    entries: RefCell<Vec<String>>,
}

impl AuditBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&self, msg: impl Into<String>) {
        self.entries.borrow_mut().push(msg.into());
    }

    fn last_entry(&self) -> Option<Ref<'_, str>> {
        Ref::filter_map(self.entries.borrow(), |v| v.last().map(String::as_str)).ok()
    }

    /// Appends `msg` only if it differs from the most recent entry; returns `true` if appended.
    pub fn record_dedup(&self, msg: &str) -> bool {
        let is_dup = self.last_entry().as_deref() == Some(msg);
        if is_dup {
            return false;
        }
        self.entries.borrow_mut().push(msg.to_string());
        true
    }

    /// Returns `"<count>: <latest>"` or `None` if the buffer is empty.
    pub fn latest_summary(&self) -> Option<String> {
        let guard = self.entries.borrow();
        let last = guard.last()?;
        Some(format!("{}: {last}", guard.len()))
    }

    pub fn len(&self) -> usize {
        self.entries.borrow().len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.borrow().is_empty()
    }
}
""",
            "test_code": """\
use knurl_task::AuditBuffer;

#[test]
fn test_audit_buffer_dedup_and_summary() {
    let buf = AuditBuffer::new();
    assert!(buf.is_empty());
    assert_eq!(buf.latest_summary(), None);

    assert!(buf.record_dedup("start"));
    assert!(!buf.record_dedup("start"));
    buf.record("tick");
    assert!(buf.record_dedup("start"));
    assert_eq!(buf.len(), 3);
    assert_eq!(buf.latest_summary().as_deref(), Some("3: start"));
}
""",
        },
        # =====================================================================
        # 017-018: std::thread::scope & Arc<RwLock<HashMap<...>>>
        # =====================================================================
        {
            "task_id": "rust_hard_017",
            "error_code": "static_thread_bound",
            "description": "Use std::thread::scope instead of std::thread::spawn to borrow &[String] and &str across threads",
            "broken_code": """\
use std::thread;

fn count_occurrences(text: &str, keyword: &str) -> usize {
    if keyword.is_empty() {
        return 0;
    }
    let needle = keyword.to_lowercase();
    text.split_whitespace()
        .filter(|word| word.to_lowercase() == needle)
        .count()
}

/// Counts whole-word case-insensitive matches of `keyword` in each document in parallel,
/// preserving document order.
pub fn parallel_keyword_counts(docs: &[String], keyword: &str) -> Vec<usize> {
    let mut handles = Vec::with_capacity(docs.len());
    for doc in docs {
        handles.push(thread::spawn(move || count_occurrences(doc, keyword)));
    }
    let mut counts = Vec::with_capacity(handles.len());
    for handle in handles {
        counts.push(handle.join().expect("worker panicked"));
    }
    counts
}
""",
            "reference_solution": """\
use std::thread;

fn count_occurrences(text: &str, keyword: &str) -> usize {
    if keyword.is_empty() {
        return 0;
    }
    let needle = keyword.to_lowercase();
    text.split_whitespace()
        .filter(|word| word.to_lowercase() == needle)
        .count()
}

/// Counts whole-word case-insensitive matches of `keyword` in each document in parallel,
/// preserving document order.
pub fn parallel_keyword_counts(docs: &[String], keyword: &str) -> Vec<usize> {
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(docs.len());
        for doc in docs {
            handles.push(scope.spawn(move || count_occurrences(doc, keyword)));
        }
        let mut counts = Vec::with_capacity(handles.len());
        for handle in handles {
            counts.push(handle.join().expect("worker panicked"));
        }
        counts
    })
}
""",
            "test_code": """\
use knurl_task::parallel_keyword_counts;

#[test]
fn test_parallel_keyword_counts() {
    let docs = vec![
        "Rust makes rust fast".to_string(),
        "no matches here".to_string(),
        "RUST rust RuSt".to_string(),
    ];
    let kw = String::from("rust");
    assert_eq!(parallel_keyword_counts(&docs, &kw), vec![2, 0, 3]);
    assert_eq!(parallel_keyword_counts(&docs, ""), vec![0, 0, 0]);
}
""",
        },
        {
            "task_id": "rust_hard_018",
            "error_code": "E0277",
            "description": "Replace Rc<RefCell<HashMap>> with Arc<RwLock<HashMap>> for concurrent batch updates",
            "broken_code": """\
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;
use std::thread;

/// Thread-safe shared inventory supporting concurrent batch adjustments.
#[derive(Clone, Default)]
pub struct SharedInventory {
    counts: Rc<RefCell<HashMap<String, i64>>>,
}

impl SharedInventory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn adjust(&self, item: impl Into<String>, delta: i64) {
        let mut guard = self.counts.borrow_mut();
        *guard.entry(item.into()).or_insert(0) += delta;
    }

    pub fn get(&self, item: &str) -> i64 {
        self.counts.borrow().get(item).copied().unwrap_or(0)
    }

    /// Applies each batch of `(item, delta)` updates concurrently on separate threads.
    pub fn apply_batches(&self, batches: Vec<Vec<(String, i64)>>) {
        let mut handles = Vec::with_capacity(batches.len());
        for batch in batches {
            let counts = Rc::clone(&self.counts);
            handles.push(thread::spawn(move || {
                for (item, delta) in batch {
                    let mut guard = counts.borrow_mut();
                    *guard.entry(item).or_insert(0) += delta;
                }
            }));
        }
        for handle in handles {
            handle.join().expect("worker panicked");
        }
    }

    pub fn snapshot(&self) -> BTreeMap<String, i64> {
        self.counts
            .borrow()
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect()
    }
}
""",
            "reference_solution": """\
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, RwLock};
use std::thread;

/// Thread-safe shared inventory supporting concurrent batch adjustments.
#[derive(Clone, Default)]
pub struct SharedInventory {
    counts: Arc<RwLock<HashMap<String, i64>>>,
}

impl SharedInventory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn adjust(&self, item: impl Into<String>, delta: i64) {
        let mut guard = self.counts.write().expect("lock poisoned");
        *guard.entry(item.into()).or_insert(0) += delta;
    }

    pub fn get(&self, item: &str) -> i64 {
        let guard = self.counts.read().expect("lock poisoned");
        guard.get(item).copied().unwrap_or(0)
    }

    /// Applies each batch of `(item, delta)` updates concurrently on separate threads.
    pub fn apply_batches(&self, batches: Vec<Vec<(String, i64)>>) {
        let mut handles = Vec::with_capacity(batches.len());
        for batch in batches {
            let counts = Arc::clone(&self.counts);
            handles.push(thread::spawn(move || {
                for (item, delta) in batch {
                    let mut guard = counts.write().expect("lock poisoned");
                    *guard.entry(item).or_insert(0) += delta;
                }
            }));
        }
        for handle in handles {
            handle.join().expect("worker panicked");
        }
    }

    pub fn snapshot(&self) -> BTreeMap<String, i64> {
        let guard = self.counts.read().expect("lock poisoned");
        guard.iter().map(|(k, v)| (k.clone(), *v)).collect()
    }
}
""",
            "test_code": """\
use knurl_task::SharedInventory;
use std::collections::BTreeMap;

#[test]
fn test_shared_inventory_concurrent_batches() {
    let inv = SharedInventory::new();
    inv.adjust("bolts", 10);

    let batches = vec![
        vec![("bolts".into(), 5), ("nuts".into(), 20)],
        vec![("bolts".into(), -3), ("washers".into(), 7)],
        vec![("nuts".into(), 10), ("washers".into(), 3)],
    ];
    inv.apply_batches(batches);

    assert_eq!(inv.get("bolts"), 12);
    assert_eq!(inv.get("nuts"), 30);
    assert_eq!(inv.get("washers"), 10);
    assert_eq!(inv.get("missing"), 0);

    let expected = BTreeMap::from([
        ("bolts".to_string(), 12),
        ("nuts".to_string(), 30),
        ("washers".to_string(), 10),
    ]);
    assert_eq!(inv.snapshot(), expected);
}
""",
        },
        # =====================================================================
        # 019-020: Recursive AST (E0072) & tree pattern matching move (E0507)
        # =====================================================================
        {
            "task_id": "rust_hard_019",
            "error_code": "E0072",
            "description": "Box recursive Expr AST variants to give finite size and evaluate expressions",
            "broken_code": """\
/// Arithmetic expression AST supporting negation, addition, and multiplication.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expr {
    Num(i64),
    Neg(Expr),
    Add(Expr, Expr),
    Mul(Expr, Expr),
}

impl Expr {
    pub fn num(value: i64) -> Self {
        Self::Num(value)
    }

    pub fn negate(inner: Self) -> Self {
        Self::Neg(inner)
    }

    pub fn plus(lhs: Self, rhs: Self) -> Self {
        Self::Add(lhs, rhs)
    }

    pub fn times(lhs: Self, rhs: Self) -> Self {
        Self::Mul(lhs, rhs)
    }

    /// Evaluates the arithmetic expression.
    pub fn eval(&self) -> i64 {
        match self {
            Self::Num(n) => *n,
            Self::Neg(e) => -e.eval(),
            Self::Add(a, b) => a.eval() + b.eval(),
            Self::Mul(a, b) => a.eval() * b.eval(),
        }
    }

    /// Counts total AST nodes in this expression tree.
    pub fn node_count(&self) -> usize {
        match self {
            Self::Num(_) => 1,
            Self::Neg(e) => 1 + e.node_count(),
            Self::Add(a, b) | Self::Mul(a, b) => 1 + a.node_count() + b.node_count(),
        }
    }

    /// Formats the expression with explicit parentheses around unary/binary nodes.
    pub fn format_expr(&self) -> String {
        match self {
            Self::Num(n) => n.to_string(),
            Self::Neg(e) => format!("(-{})", e.format_expr()),
            Self::Add(a, b) => format!("({} + {})", a.format_expr(), b.format_expr()),
            Self::Mul(a, b) => format!("({} * {})", a.format_expr(), b.format_expr()),
        }
    }
}
""",
            "reference_solution": """\
/// Arithmetic expression AST supporting negation, addition, and multiplication.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expr {
    Num(i64),
    Neg(Box<Expr>),
    Add(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
}

impl Expr {
    pub fn num(value: i64) -> Self {
        Self::Num(value)
    }

    pub fn negate(inner: Self) -> Self {
        Self::Neg(Box::new(inner))
    }

    pub fn plus(lhs: Self, rhs: Self) -> Self {
        Self::Add(Box::new(lhs), Box::new(rhs))
    }

    pub fn times(lhs: Self, rhs: Self) -> Self {
        Self::Mul(Box::new(lhs), Box::new(rhs))
    }

    /// Evaluates the arithmetic expression.
    pub fn eval(&self) -> i64 {
        match self {
            Self::Num(n) => *n,
            Self::Neg(e) => -e.eval(),
            Self::Add(a, b) => a.eval() + b.eval(),
            Self::Mul(a, b) => a.eval() * b.eval(),
        }
    }

    /// Counts total AST nodes in this expression tree.
    pub fn node_count(&self) -> usize {
        match self {
            Self::Num(_) => 1,
            Self::Neg(e) => 1 + e.node_count(),
            Self::Add(a, b) | Self::Mul(a, b) => 1 + a.node_count() + b.node_count(),
        }
    }

    /// Formats the expression with explicit parentheses around unary/binary nodes.
    pub fn format_expr(&self) -> String {
        match self {
            Self::Num(n) => n.to_string(),
            Self::Neg(e) => format!("(-{})", e.format_expr()),
            Self::Add(a, b) => format!("({} + {})", a.format_expr(), b.format_expr()),
            Self::Mul(a, b) => format!("({} * {})", a.format_expr(), b.format_expr()),
        }
    }
}
""",
            "test_code": """\
use knurl_task::Expr;

#[test]
fn test_expr_ast_eval_and_format() {
    let expr = Expr::times(
        Expr::plus(Expr::num(2), Expr::num(3)),
        Expr::negate(Expr::num(4)),
    );
    assert_eq!(expr.eval(), -20);
    assert_eq!(expr.node_count(), 6);
    assert_eq!(expr.format_expr(), "((2 + 3) * (-4))");
}
""",
        },
        {
            "task_id": "rust_hard_020",
            "error_code": "E0507",
            "description": "Avoid moving owned fields out of &self when matching recursive ConfigNode enum",
            "broken_code": """\
/// Hierarchical configuration node representing either a scalar leaf or a named group.
#[derive(Debug, PartialEq, Eq)]
pub enum ConfigNode {
    Scalar(String),
    Group {
        name: String,
        children: Vec<ConfigNode>,
    },
}

impl ConfigNode {
    /// Collects borrowed references to all leaf scalar values in pre-order.
    pub fn collect_scalars(&self) -> Vec<&str> {
        let mut out = Vec::new();
        match *self {
            ConfigNode::Scalar(val) => out.push(val.as_str()),
            ConfigNode::Group { name: _, children } => {
                for child in children {
                    out.extend(child.collect_scalars());
                }
            }
        }
        out
    }

    /// Renders full `"/"`-delimited paths from each group down to every leaf scalar.
    pub fn render_paths(&self) -> Vec<String> {
        match *self {
            ConfigNode::Scalar(val) => vec![val],
            ConfigNode::Group { name, children } => {
                let mut out = Vec::new();
                for child in children {
                    for sub in child.render_paths() {
                        out.push(format!("{name}/{sub}"));
                    }
                }
                out
            }
        }
    }
}
""",
            "reference_solution": """\
/// Hierarchical configuration node representing either a scalar leaf or a named group.
#[derive(Debug, PartialEq, Eq)]
pub enum ConfigNode {
    Scalar(String),
    Group {
        name: String,
        children: Vec<ConfigNode>,
    },
}

impl ConfigNode {
    /// Collects borrowed references to all leaf scalar values in pre-order.
    pub fn collect_scalars(&self) -> Vec<&str> {
        let mut out = Vec::new();
        match self {
            ConfigNode::Scalar(val) => out.push(val.as_str()),
            ConfigNode::Group { children, .. } => {
                for child in children {
                    out.extend(child.collect_scalars());
                }
            }
        }
        out
    }

    /// Renders full `"/"`-delimited paths from each group down to every leaf scalar.
    pub fn render_paths(&self) -> Vec<String> {
        match self {
            ConfigNode::Scalar(val) => vec![val.clone()],
            ConfigNode::Group { name, children } => {
                let mut out = Vec::new();
                for child in children {
                    for sub in child.render_paths() {
                        out.push(format!("{name}/{sub}"));
                    }
                }
                out
            }
        }
    }
}
""",
            "test_code": """\
use knurl_task::ConfigNode;

#[test]
fn test_config_node_traversal() {
    let tree = ConfigNode::Group {
        name: "app".into(),
        children: vec![
            ConfigNode::Group {
                name: "db".into(),
                children: vec![
                    ConfigNode::Scalar("host=localhost".into()),
                    ConfigNode::Scalar("port=5432".into()),
                ],
            },
            ConfigNode::Scalar("debug=true".into()),
        ],
    };

    assert_eq!(
        tree.collect_scalars(),
        vec!["host=localhost", "port=5432", "debug=true"]
    );
    assert_eq!(
        tree.render_paths(),
        vec!["app/db/host=localhost", "app/db/port=5432", "app/debug=true"]
    );
}
""",
        },
        # =====================================================================
        # 021-022: Closure traits (Fn vs FnMut vs FnOnce)
        # =====================================================================
        {
            "task_id": "rust_hard_021",
            "error_code": "E0594",
            "description": "Relax Fn bounds to FnMut in RetryRunner and its helper so stateful closures compile",
            "broken_code": """\
/// Executes a fallible closure up to `max_attempts` times until it succeeds.
pub struct RetryRunner<F> {
    max_attempts: usize,
    action: F,
}

fn run_loop<T, E, G>(max_attempts: usize, action: G) -> Result<T, E>
where
    G: Fn() -> Result<T, E>,
{
    let mut last_err = None;
    for _ in 0..max_attempts {
        match action() {
            Ok(val) => return Ok(val),
            Err(err) => last_err = Some(err),
        }
    }
    Err(last_err.expect("max_attempts must be positive"))
}

impl<T, E, F> RetryRunner<F>
where
    F: Fn() -> Result<T, E>,
{
    pub fn new(max_attempts: usize, action: F) -> Self {
        assert!(max_attempts > 0, "max_attempts must be positive");
        Self {
            max_attempts,
            action,
        }
    }

    /// Runs the stored action until `Ok` or exhaustion, returning `(result, attempts_made)`.
    pub fn execute(&mut self) -> (Result<T, E>, usize) {
        let mut attempts = 0;
        let res = run_loop(self.max_attempts, || {
            attempts += 1;
            (self.action)()
        });
        (res, attempts)
    }
}
""",
            "reference_solution": """\
/// Executes a fallible closure up to `max_attempts` times until it succeeds.
pub struct RetryRunner<F> {
    max_attempts: usize,
    action: F,
}

fn run_loop<T, E, G>(max_attempts: usize, mut action: G) -> Result<T, E>
where
    G: FnMut() -> Result<T, E>,
{
    let mut last_err = None;
    for _ in 0..max_attempts {
        match action() {
            Ok(val) => return Ok(val),
            Err(err) => last_err = Some(err),
        }
    }
    Err(last_err.expect("max_attempts must be positive"))
}

impl<T, E, F> RetryRunner<F>
where
    F: FnMut() -> Result<T, E>,
{
    pub fn new(max_attempts: usize, action: F) -> Self {
        assert!(max_attempts > 0, "max_attempts must be positive");
        Self {
            max_attempts,
            action,
        }
    }

    /// Runs the stored action until `Ok` or exhaustion, returning `(result, attempts_made)`.
    pub fn execute(&mut self) -> (Result<T, E>, usize) {
        let mut attempts = 0;
        let res = run_loop(self.max_attempts, || {
            attempts += 1;
            (self.action)()
        });
        (res, attempts)
    }
}
""",
            "test_code": """\
use knurl_task::RetryRunner;

#[test]
fn test_retry_runner_stateful_fnmut() {
    let mut failures_left = 2;
    let mut runner = RetryRunner::new(4, || {
        if failures_left > 0 {
            failures_left -= 1;
            Err("transient")
        } else {
            Ok(99)
        }
    });
    assert_eq!(runner.execute(), (Ok(99), 3));

    let mut always_fail = RetryRunner::new(3, || Err::<i32, &str>("down"));
    assert_eq!(always_fail.execute(), (Err("down"), 3));
}
""",
        },
        {
            "task_id": "rust_hard_022",
            "error_code": "E0507",
            "description": "Change FnOnce bound to FnMut so StreamMapper can invoke its closure across multiple values",
            "broken_code": """\
/// Stateful mapper that applies a closure to slices of `i64` values and counts processed items.
pub struct StreamMapper<F> {
    func: F,
    processed: usize,
}

impl<F> StreamMapper<F>
where
    F: FnOnce(i64) -> i64,
{
    pub fn new(func: F) -> Self {
        Self { func, processed: 0 }
    }

    /// Applies `self.func` to every element in `values` and returns the mapped outputs.
    pub fn map_batch(&mut self, values: &[i64]) -> Vec<i64> {
        let mut out = Vec::with_capacity(values.len());
        for &v in values {
            out.push((self.func)(v));
            self.processed += 1;
        }
        out
    }

    pub fn processed(&self) -> usize {
        self.processed
    }
}
""",
            "reference_solution": """\
/// Stateful mapper that applies a closure to slices of `i64` values and counts processed items.
pub struct StreamMapper<F> {
    func: F,
    processed: usize,
}

impl<F> StreamMapper<F>
where
    F: FnMut(i64) -> i64,
{
    pub fn new(func: F) -> Self {
        Self { func, processed: 0 }
    }

    /// Applies `self.func` to every element in `values` and returns the mapped outputs.
    pub fn map_batch(&mut self, values: &[i64]) -> Vec<i64> {
        let mut out = Vec::with_capacity(values.len());
        for &v in values {
            out.push((self.func)(v));
            self.processed += 1;
        }
        out
    }

    pub fn processed(&self) -> usize {
        self.processed
    }
}
""",
            "test_code": """\
use knurl_task::StreamMapper;

#[test]
fn test_stream_mapper_running_sum() {
    let mut running = 0;
    let mut mapper = StreamMapper::new(|x| {
        running += x;
        running
    });
    assert_eq!(mapper.map_batch(&[1, 2, 3]), vec![1, 3, 6]);
    assert_eq!(mapper.map_batch(&[4, -1]), vec![10, 9]);
    assert_eq!(mapper.processed(), 5);
}
""",
        },
        # =====================================================================
        # 023-024: BTreeMap / HashMap entry API & split borrow / NLL Polonius
        # =====================================================================
        {
            "task_id": "rust_hard_023",
            "error_code": "E0499",
            "description": "Resolve conflicting &mut self borrow while updating BTreeMap entry and HashMap counts",
            "broken_code": """\
use std::collections::{BTreeMap, HashMap};

/// Inverted index mapping tags to document IDs while tracking per-document tag counts.
#[derive(Default)]
pub struct TagIndex {
    by_tag: BTreeMap<String, Vec<String>>,
    doc_tag_counts: HashMap<String, usize>,
}

impl TagIndex {
    pub fn new() -> Self {
        Self::default()
    }

    fn increment_doc(&mut self, doc: &str) {
        *self.doc_tag_counts.entry(doc.to_string()).or_insert(0) += 1;
    }

    /// Associates `doc` with `tag` if not already present, incrementing `doc`'s tag count.
    /// Returns `true` if newly added, `false` if already present.
    pub fn add_tag(&mut self, tag: &str, doc: &str) -> bool {
        let docs = self.by_tag.entry(tag.to_string()).or_default();
        if docs.iter().any(|d| d == doc) {
            return false;
        }
        self.increment_doc(doc);
        docs.push(doc.to_string());
        true
    }

    pub fn docs_for_tag(&self, tag: &str) -> &[String] {
        self.by_tag.get(tag).map_or(&[], Vec::as_slice)
    }

    pub fn tag_count_for_doc(&self, doc: &str) -> usize {
        self.doc_tag_counts.get(doc).copied().unwrap_or(0)
    }

    pub fn tags_ordered(&self) -> Vec<&str> {
        self.by_tag.keys().map(String::as_str).collect()
    }
}
""",
            "reference_solution": """\
use std::collections::{BTreeMap, HashMap};

/// Inverted index mapping tags to document IDs while tracking per-document tag counts.
#[derive(Default)]
pub struct TagIndex {
    by_tag: BTreeMap<String, Vec<String>>,
    doc_tag_counts: HashMap<String, usize>,
}

impl TagIndex {
    pub fn new() -> Self {
        Self::default()
    }

    fn increment_doc(&mut self, doc: &str) {
        *self.doc_tag_counts.entry(doc.to_string()).or_insert(0) += 1;
    }

    /// Associates `doc` with `tag` if not already present, incrementing `doc`'s tag count.
    /// Returns `true` if newly added, `false` if already present.
    pub fn add_tag(&mut self, tag: &str, doc: &str) -> bool {
        let docs = self.by_tag.entry(tag.to_string()).or_default();
        if docs.iter().any(|d| d == doc) {
            return false;
        }
        docs.push(doc.to_string());
        self.increment_doc(doc);
        true
    }

    pub fn docs_for_tag(&self, tag: &str) -> &[String] {
        self.by_tag.get(tag).map_or(&[], Vec::as_slice)
    }

    pub fn tag_count_for_doc(&self, doc: &str) -> usize {
        self.doc_tag_counts.get(doc).copied().unwrap_or(0)
    }

    pub fn tags_ordered(&self) -> Vec<&str> {
        self.by_tag.keys().map(String::as_str).collect()
    }
}
""",
            "test_code": """\
use knurl_task::TagIndex;

#[test]
fn test_tag_index_updates_and_ordering() {
    let mut idx = TagIndex::new();
    assert!(idx.add_tag("rust", "doc1"));
    assert!(!idx.add_tag("rust", "doc1"));
    assert!(idx.add_tag("async", "doc1"));
    assert!(idx.add_tag("rust", "doc2"));

    assert_eq!(idx.tags_ordered(), vec!["async", "rust"]);
    assert_eq!(idx.docs_for_tag("rust"), &["doc1", "doc2"]);
    assert_eq!(idx.docs_for_tag("none"), &[] as &[String]);
    assert_eq!(idx.tag_count_for_doc("doc1"), 2);
    assert_eq!(idx.tag_count_for_doc("doc2"), 1);
}
""",
        },
        {
            "task_id": "rust_hard_024",
            "error_code": "E0502",
            "description": "Replace NLL get-then-insert borrow conflict (Polonius case #3) with HashMap::entry API",
            "broken_code": """\
use std::collections::HashMap;

/// Caches computed string aliases and tracks cache misses.
#[derive(Default)]
pub struct AliasCache {
    aliases: HashMap<String, String>,
    misses: usize,
}

impl AliasCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the cached alias for `key`, or computes and stores one using `compute`
    /// while incrementing `misses` only on a cache miss.
    pub fn get_or_compute<F>(&mut self, key: &str, compute: F) -> &str
    where
        F: FnOnce(&str) -> String,
    {
        if let Some(existing) = self.aliases.get(key) {
            return existing;
        }
        self.misses += 1;
        let value = compute(key);
        self.aliases.insert(key.to_string(), value);
        self.aliases.get(key).expect("just inserted")
    }

    pub fn misses(&self) -> usize {
        self.misses
    }
}
""",
            "reference_solution": """\
use std::collections::HashMap;

/// Caches computed string aliases and tracks cache misses.
#[derive(Default)]
pub struct AliasCache {
    aliases: HashMap<String, String>,
    misses: usize,
}

impl AliasCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the cached alias for `key`, or computes and stores one using `compute`
    /// while incrementing `misses` only on a cache miss.
    pub fn get_or_compute<F>(&mut self, key: &str, compute: F) -> &str
    where
        F: FnOnce(&str) -> String,
    {
        let misses = &mut self.misses;
        self.aliases
            .entry(key.to_string())
            .or_insert_with(|| {
                *misses += 1;
                compute(key)
            })
            .as_str()
    }

    pub fn misses(&self) -> usize {
        self.misses
    }
}
""",
            "test_code": """\
use knurl_task::AliasCache;

#[test]
fn test_alias_cache_entry_api() {
    let mut cache = AliasCache::new();
    let v1 = cache.get_or_compute("srv", |k| format!("{k}.internal"));
    assert_eq!(v1, "srv.internal");
    assert_eq!(cache.misses(), 1);

    let v2 = cache.get_or_compute("srv", |_| panic!("should not recompute"));
    assert_eq!(v2, "srv.internal");
    assert_eq!(cache.misses(), 1);

    let v3 = cache.get_or_compute("db", |k| format!("{k}.local"));
    assert_eq!(v3, "db.local");
    assert_eq!(cache.misses(), 2);
}
""",
        },
        # =====================================================================
        # 025-026: Associated types & where-clause projection bounds (E0277)
        # =====================================================================
        {
            "task_id": "rust_hard_025",
            "error_code": "E0277",
            "description": "Add associated-type projection bounds S::Sample: Ord + fmt::Display on MetricSource",
            "broken_code": """\
use std::fmt;

/// A named series of metric samples with an associated sample type.
pub trait MetricSource {
    type Sample;

    fn name(&self) -> &str;
    fn samples(&self) -> &[Self::Sample];
}

pub struct IntSeries {
    name: String,
    values: Vec<i64>,
}

impl IntSeries {
    pub fn new(name: impl Into<String>, values: Vec<i64>) -> Self {
        Self {
            name: name.into(),
            values,
        }
    }
}

impl MetricSource for IntSeries {
    type Sample = i64;

    fn name(&self) -> &str {
        &self.name
    }

    fn samples(&self) -> &[Self::Sample] {
        &self.values
    }
}

pub struct LabelSeries {
    name: String,
    labels: Vec<String>,
}

impl LabelSeries {
    pub fn new(name: impl Into<String>, labels: Vec<String>) -> Self {
        Self {
            name: name.into(),
            labels,
        }
    }
}

impl MetricSource for LabelSeries {
    type Sample = String;

    fn name(&self) -> &str {
        &self.name
    }

    fn samples(&self) -> &[Self::Sample] {
        &self.labels
    }
}

/// For each source, sorts its samples in ascending order and formats `"<name>: <s1>, <s2>"`.
pub fn format_sorted_sources<S>(sources: &[S]) -> Vec<String>
where
    S: MetricSource,
{
    let mut lines = Vec::with_capacity(sources.len());
    for src in sources {
        let mut refs: Vec<&S::Sample> = src.samples().iter().collect();
        refs.sort();
        let mut rendered = Vec::with_capacity(refs.len());
        for sample in refs {
            rendered.push(sample.to_string());
        }
        lines.push(format!("{}: {}", src.name(), rendered.join(", ")));
    }
    lines
}
""",
            "reference_solution": """\
use std::fmt;

/// A named series of metric samples with an associated sample type.
pub trait MetricSource {
    type Sample;

    fn name(&self) -> &str;
    fn samples(&self) -> &[Self::Sample];
}

pub struct IntSeries {
    name: String,
    values: Vec<i64>,
}

impl IntSeries {
    pub fn new(name: impl Into<String>, values: Vec<i64>) -> Self {
        Self {
            name: name.into(),
            values,
        }
    }
}

impl MetricSource for IntSeries {
    type Sample = i64;

    fn name(&self) -> &str {
        &self.name
    }

    fn samples(&self) -> &[Self::Sample] {
        &self.values
    }
}

pub struct LabelSeries {
    name: String,
    labels: Vec<String>,
}

impl LabelSeries {
    pub fn new(name: impl Into<String>, labels: Vec<String>) -> Self {
        Self {
            name: name.into(),
            labels,
        }
    }
}

impl MetricSource for LabelSeries {
    type Sample = String;

    fn name(&self) -> &str {
        &self.name
    }

    fn samples(&self) -> &[Self::Sample] {
        &self.labels
    }
}

/// For each source, sorts its samples in ascending order and formats `"<name>: <s1>, <s2>"`.
pub fn format_sorted_sources<S>(sources: &[S]) -> Vec<String>
where
    S: MetricSource,
    S::Sample: Ord + fmt::Display,
{
    let mut lines = Vec::with_capacity(sources.len());
    for src in sources {
        let mut refs: Vec<&S::Sample> = src.samples().iter().collect();
        refs.sort();
        let mut rendered = Vec::with_capacity(refs.len());
        for sample in refs {
            rendered.push(sample.to_string());
        }
        lines.push(format!("{}: {}", src.name(), rendered.join(", ")));
    }
    lines
}
""",
            "test_code": """\
use knurl_task::{format_sorted_sources, IntSeries, LabelSeries};

#[test]
fn test_format_sorted_sources_projection_bounds() {
    let ints = vec![
        IntSeries::new("latency", vec![30, 10, 20]),
        IntSeries::new("errors", vec![5, 1]),
    ];
    assert_eq!(
        format_sorted_sources(&ints),
        vec!["latency: 10, 20, 30", "errors: 1, 5"]
    );

    let labels = vec![LabelSeries::new(
        "regions",
        vec!["us".into(), "ap".into(), "eu".into()],
    )];
    assert_eq!(format_sorted_sources(&labels), vec!["regions: ap, eu, us"]);
}
""",
        },
        {
            "task_id": "rust_hard_026",
            "error_code": "E0277",
            "description": "Add IntoIterator::Item: AsRef<str> projection bounds to StopWordFilter",
            "broken_code": """\
use std::collections::HashSet;

fn normalize_word(word: impl AsRef<str>) -> String {
    word.as_ref().trim().to_ascii_lowercase()
}

/// Filters out configured stop-words from any string-like iterator, returning sorted unique terms.
pub struct StopWordFilter {
    stop_words: HashSet<String>,
}

impl StopWordFilter {
    pub fn new<I>(words: I) -> Self
    where
        I: IntoIterator,
    {
        let stop_words = words
            .into_iter()
            .map(normalize_word)
            .filter(|w| !w.is_empty())
            .collect();
        Self { stop_words }
    }

    /// Normalizes each input item (trim + ASCII lowercase), drops empty items and stop-words,
    /// and returns the remaining terms sorted and deduplicated.
    pub fn filter_sorted<I>(&self, input: I) -> Vec<String>
    where
        I: IntoIterator,
    {
        let mut out: Vec<String> = input
            .into_iter()
            .map(normalize_word)
            .filter(|w| !w.is_empty() && !self.stop_words.contains(w))
            .collect();
        out.sort();
        out.dedup();
        out
    }
}
""",
            "reference_solution": """\
use std::collections::HashSet;

fn normalize_word(word: impl AsRef<str>) -> String {
    word.as_ref().trim().to_ascii_lowercase()
}

/// Filters out configured stop-words from any string-like iterator, returning sorted unique terms.
pub struct StopWordFilter {
    stop_words: HashSet<String>,
}

impl StopWordFilter {
    pub fn new<I>(words: I) -> Self
    where
        I: IntoIterator,
        I::Item: AsRef<str>,
    {
        let stop_words = words
            .into_iter()
            .map(normalize_word)
            .filter(|w| !w.is_empty())
            .collect();
        Self { stop_words }
    }

    /// Normalizes each input item (trim + ASCII lowercase), drops empty items and stop-words,
    /// and returns the remaining terms sorted and deduplicated.
    pub fn filter_sorted<I>(&self, input: I) -> Vec<String>
    where
        I: IntoIterator,
        I::Item: AsRef<str>,
    {
        let mut out: Vec<String> = input
            .into_iter()
            .map(normalize_word)
            .filter(|w| !w.is_empty() && !self.stop_words.contains(w))
            .collect();
        out.sort();
        out.dedup();
        out
    }
}
""",
            "test_code": """\
use knurl_task::StopWordFilter;
use std::collections::BTreeSet;

#[test]
fn test_stop_word_filter_generic_iterators() {
    let filter = StopWordFilter::new(["the", "AND", "  of  "]);

    let words = vec![
        String::from("Rust"),
        String::from("the"),
        String::from("  rust "),
        String::from("and"),
        String::from("Borrow"),
    ];
    assert_eq!(filter.filter_sorted(words), vec!["borrow", "rust"]);

    let set = BTreeSet::from(["Of".to_string(), "Safety".to_string(), "".to_string()]);
    assert_eq!(filter.filter_sorted(&set), vec!["safety"]);
}
""",
        },
        # =====================================================================
        # 027: Cow<'a, str> zero-copy normalizer (E0515)
        # =====================================================================
        {
            "task_id": "rust_hard_027",
            "error_code": "E0515",
            "description": "Return Cow::Borrowed for clean slices and Cow::Owned when normalizing dirty/long strings",
            "broken_code": """\
use std::borrow::Cow;

/// Sanitizes header path segments without allocating when input is already clean.
pub struct HeaderSanitizer {
    max_len: usize,
}

impl HeaderSanitizer {
    pub fn new(max_len: usize) -> Self {
        Self { max_len }
    }

    /// Trims surrounding whitespace. If the trimmed slice has length <= `max_len` and
    /// contains only ASCII alphanumeric characters or `'-'`, `'_'`, `'.'`, `'/'`,
    /// returns `Cow::Borrowed` without allocating. Otherwise replaces disallowed chars
    /// with `'_'`, truncates to `max_len` chars, and returns `Cow::Owned`.
    pub fn sanitize<'a>(&self, raw: &'a str) -> Cow<'a, str> {
        let trimmed = raw.trim();
        let is_clean = trimmed.len() <= self.max_len
            && trimmed
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/'));
        if is_clean {
            return Cow::Borrowed(trimmed);
        }
        let cleaned: String = trimmed
            .chars()
            .take(self.max_len)
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/') {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        Cow::Borrowed(cleaned.as_str())
    }
}
""",
            "reference_solution": """\
use std::borrow::Cow;

/// Sanitizes header path segments without allocating when input is already clean.
pub struct HeaderSanitizer {
    max_len: usize,
}

impl HeaderSanitizer {
    pub fn new(max_len: usize) -> Self {
        Self { max_len }
    }

    /// Trims surrounding whitespace. If the trimmed slice has length <= `max_len` and
    /// contains only ASCII alphanumeric characters or `'-'`, `'_'`, `'.'`, `'/'`,
    /// returns `Cow::Borrowed` without allocating. Otherwise replaces disallowed chars
    /// with `'_'`, truncates to `max_len` chars, and returns `Cow::Owned`.
    pub fn sanitize<'a>(&self, raw: &'a str) -> Cow<'a, str> {
        let trimmed = raw.trim();
        let is_clean = trimmed.len() <= self.max_len
            && trimmed
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/'));
        if is_clean {
            return Cow::Borrowed(trimmed);
        }
        let cleaned: String = trimmed
            .chars()
            .take(self.max_len)
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/') {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        Cow::Owned(cleaned)
    }
}
""",
            "test_code": """\
use knurl_task::HeaderSanitizer;
use std::borrow::Cow;

#[test]
fn test_header_sanitizer_cow_zero_copy() {
    let sanitizer = HeaderSanitizer::new(12);

    let clean = sanitizer.sanitize("  v1/ok-1.0  ");
    assert_eq!(clean, "v1/ok-1.0");
    assert!(matches!(clean, Cow::Borrowed(_)));

    let dirty = sanitizer.sanitize("bad value!");
    assert_eq!(dirty, "bad_value_");
    assert!(matches!(dirty, Cow::Owned(_)));

    let too_long = sanitizer.sanitize("abcdefghijklmnop");
    assert_eq!(too_long, "abcdefghijkl");
    assert!(matches!(too_long, Cow::Owned(_)));
}
""",
        },
        # =====================================================================
        # 028: Borrow<Q> generic lookup on HashMap<K, V> (E0277)
        # =====================================================================
        {
            "task_id": "rust_hard_028",
            "error_code": "E0308",
            "description": "Add K: Borrow<Q> bounds on LookupTable<K, V> so borrowed keys work without allocation",
            "broken_code": """\
use std::collections::HashMap;
use std::hash::Hash;

/// Generic key-value store supporting zero-allocation lookups via borrowed key forms.
pub struct LookupTable<K, V> {
    entries: HashMap<K, V>,
}

impl<K, V> Default for LookupTable<K, V> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }
}

impl<K, V> LookupTable<K, V> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl<K: Eq + Hash, V> LookupTable<K, V> {
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        self.entries.insert(key, value)
    }

    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        Q: Hash + Eq + ?Sized,
    {
        self.entries.get(key)
    }

    pub fn contains<Q>(&self, key: &Q) -> bool
    where
        Q: Hash + Eq + ?Sized,
    {
        self.entries.contains_key(key)
    }

    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        Q: Hash + Eq + ?Sized,
    {
        self.entries.remove(key)
    }
}
""",
            "reference_solution": """\
use std::borrow::Borrow;
use std::collections::HashMap;
use std::hash::Hash;

/// Generic key-value store supporting zero-allocation lookups via borrowed key forms.
pub struct LookupTable<K, V> {
    entries: HashMap<K, V>,
}

impl<K, V> Default for LookupTable<K, V> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }
}

impl<K, V> LookupTable<K, V> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl<K: Eq + Hash, V> LookupTable<K, V> {
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        self.entries.insert(key, value)
    }

    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.entries.get(key)
    }

    pub fn contains<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.entries.contains_key(key)
    }

    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.entries.remove(key)
    }
}
""",
            "test_code": """\
use knurl_task::LookupTable;

#[test]
fn test_lookup_table_borrowed_keys() {
    let mut strings: LookupTable<String, u32> = LookupTable::new();
    strings.insert("port".to_string(), 8080);
    strings.insert("workers".to_string(), 4);

    assert!(strings.contains("port"));
    assert_eq!(strings.get("port"), Some(&8080));
    assert_eq!(strings.remove("workers"), Some(4));
    assert_eq!(strings.len(), 1);

    let mut bytes: LookupTable<Vec<u8>, &str> = LookupTable::new();
    bytes.insert(vec![1, 2, 3], "sig");
    assert_eq!(bytes.get([1u8, 2, 3].as_slice()), Some(&"sig"));
}
""",
        },
        # =====================================================================
        # 029-030: mem::replace / mem::take state-machine & batch transitions
        # =====================================================================
        {
            "task_id": "rust_hard_029",
            "error_code": "E0507",
            "description": "Use std::mem::replace/take to move non-Clone payloads across JobRunner state transitions",
            "broken_code": """\
/// Non-Clone job lifecycle states transferring owned buffers between transitions.
#[derive(Debug, Default, PartialEq, Eq)]
pub enum JobState {
    #[default]
    Idle,
    Queued {
        name: String,
        payload: Vec<u8>,
    },
    Running {
        name: String,
        payload: Vec<u8>,
        worker_id: u32,
    },
    Completed {
        name: String,
        bytes_processed: usize,
    },
    Failed {
        name: String,
        reason: String,
    },
}

/// Finite state machine managing a single job without cloning payloads.
#[derive(Default)]
pub struct JobRunner {
    state: JobState,
}

impl JobRunner {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn state(&self) -> &JobState {
        &self.state
    }

    /// Transitions `Idle -> Queued`. Leaves state unchanged on error.
    pub fn enqueue(&mut self, name: String, payload: Vec<u8>) -> Result<(), &'static str> {
        match self.state {
            JobState::Idle => {
                self.state = JobState::Queued { name, payload };
                Ok(())
            }
            _ => Err("job must be idle to enqueue"),
        }
    }

    /// Transitions `Queued -> Running`. Leaves state unchanged on error.
    pub fn start(&mut self, worker_id: u32) -> Result<(), &'static str> {
        match self.state {
            JobState::Queued { name, payload } => {
                self.state = JobState::Running {
                    name,
                    payload,
                    worker_id,
                };
                Ok(())
            }
            _ => Err("job must be queued to start"),
        }
    }

    /// Transitions `Running -> Completed`, recording `payload.len()`. Leaves state unchanged on error.
    pub fn finish(&mut self) -> Result<usize, &'static str> {
        match self.state {
            JobState::Running { name, payload, .. } => {
                let len = payload.len();
                self.state = JobState::Completed {
                    name,
                    bytes_processed: len,
                };
                Ok(len)
            }
            _ => Err("job must be running to finish"),
        }
    }

    /// Transitions `Queued` or `Running` -> `Failed`. Leaves state unchanged on error.
    pub fn fail(&mut self, reason: String) -> Result<(), &'static str> {
        match self.state {
            JobState::Queued { name, .. } | JobState::Running { name, .. } => {
                self.state = JobState::Failed { name, reason };
                Ok(())
            }
            _ => Err("only queued or running jobs can fail"),
        }
    }
}
""",
            "reference_solution": """\
use std::mem;

/// Non-Clone job lifecycle states transferring owned buffers between transitions.
#[derive(Debug, Default, PartialEq, Eq)]
pub enum JobState {
    #[default]
    Idle,
    Queued {
        name: String,
        payload: Vec<u8>,
    },
    Running {
        name: String,
        payload: Vec<u8>,
        worker_id: u32,
    },
    Completed {
        name: String,
        bytes_processed: usize,
    },
    Failed {
        name: String,
        reason: String,
    },
}

/// Finite state machine managing a single job without cloning payloads.
#[derive(Default)]
pub struct JobRunner {
    state: JobState,
}

impl JobRunner {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn state(&self) -> &JobState {
        &self.state
    }

    /// Transitions `Idle -> Queued`. Leaves state unchanged on error.
    pub fn enqueue(&mut self, name: String, payload: Vec<u8>) -> Result<(), &'static str> {
        match self.state {
            JobState::Idle => {
                self.state = JobState::Queued { name, payload };
                Ok(())
            }
            _ => Err("job must be idle to enqueue"),
        }
    }

    /// Transitions `Queued -> Running`. Leaves state unchanged on error.
    pub fn start(&mut self, worker_id: u32) -> Result<(), &'static str> {
        match mem::take(&mut self.state) {
            JobState::Queued { name, payload } => {
                self.state = JobState::Running {
                    name,
                    payload,
                    worker_id,
                };
                Ok(())
            }
            other => {
                self.state = other;
                Err("job must be queued to start")
            }
        }
    }

    /// Transitions `Running -> Completed`, recording `payload.len()`. Leaves state unchanged on error.
    pub fn finish(&mut self) -> Result<usize, &'static str> {
        match mem::take(&mut self.state) {
            JobState::Running { name, payload, .. } => {
                let len = payload.len();
                self.state = JobState::Completed {
                    name,
                    bytes_processed: len,
                };
                Ok(len)
            }
            other => {
                self.state = other;
                Err("job must be running to finish")
            }
        }
    }

    /// Transitions `Queued` or `Running` -> `Failed`. Leaves state unchanged on error.
    pub fn fail(&mut self, reason: String) -> Result<(), &'static str> {
        match mem::take(&mut self.state) {
            JobState::Queued { name, .. } | JobState::Running { name, .. } => {
                self.state = JobState::Failed { name, reason };
                Ok(())
            }
            other => {
                self.state = other;
                Err("only queued or running jobs can fail")
            }
        }
    }
}
""",
            "test_code": """\
use knurl_task::{JobRunner, JobState};

#[test]
fn test_job_runner_transitions_and_preservation() {
    let mut runner = JobRunner::new();
    assert_eq!(runner.state(), &JobState::Idle);
    assert!(runner.start(1).is_err());

    runner.enqueue("etl".into(), vec![1, 2, 3, 4]).unwrap();
    // Invalid finish must preserve Queued state!
    assert!(runner.finish().is_err());
    assert!(matches!(runner.state(), JobState::Queued { .. }));

    runner.start(7).unwrap();
    assert_eq!(runner.finish(), Ok(4));
    assert_eq!(
        runner.state(),
        &JobState::Completed {
            name: "etl".into(),
            bytes_processed: 4,
        }
    );

    // Invalid fail after completion must preserve Completed state.
    assert!(runner.fail("late".into()).is_err());
    assert!(matches!(runner.state(), JobState::Completed { .. }));
}
""",
        },
        {
            "task_id": "rust_hard_030",
            "error_code": "E0507",
            "description": "Use std::mem::take to move non-Clone WorkItem batches out of &mut self",
            "broken_code": """\
/// Non-Clone work item stored in staged and committed batches.
#[derive(Debug, PartialEq, Eq)]
pub struct WorkItem {
    pub id: u64,
    pub payload: Vec<u8>,
}

/// Stages non-Clone `WorkItem`s and commits them in discrete batches.
#[derive(Default)]
pub struct BatchCommitter {
    staged: Vec<WorkItem>,
    committed: Vec<Vec<WorkItem>>,
}

impl BatchCommitter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn stage(&mut self, id: u64, payload: Vec<u8>) {
        self.staged.push(WorkItem { id, payload });
    }

    /// Moves all currently staged items into a new committed batch and returns its size.
    /// Does not create an empty batch if nothing is staged.
    pub fn commit(&mut self) -> usize {
        if self.staged.is_empty() {
            return 0;
        }
        let batch = self.staged;
        let count = batch.len();
        self.committed.push(batch);
        self.staged = Vec::new();
        count
    }

    /// Takes ownership of all committed batches, resetting the committed queue to empty.
    pub fn take_committed(&mut self) -> Vec<Vec<WorkItem>> {
        let out = self.committed;
        self.committed = Vec::new();
        out
    }

    pub fn staged_len(&self) -> usize {
        self.staged.len()
    }
}
""",
            "reference_solution": """\
use std::mem;

/// Non-Clone work item stored in staged and committed batches.
#[derive(Debug, PartialEq, Eq)]
pub struct WorkItem {
    pub id: u64,
    pub payload: Vec<u8>,
}

/// Stages non-Clone `WorkItem`s and commits them in discrete batches.
#[derive(Default)]
pub struct BatchCommitter {
    staged: Vec<WorkItem>,
    committed: Vec<Vec<WorkItem>>,
}

impl BatchCommitter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn stage(&mut self, id: u64, payload: Vec<u8>) {
        self.staged.push(WorkItem { id, payload });
    }

    /// Moves all currently staged items into a new committed batch and returns its size.
    /// Does not create an empty batch if nothing is staged.
    pub fn commit(&mut self) -> usize {
        if self.staged.is_empty() {
            return 0;
        }
        let batch = mem::take(&mut self.staged);
        let count = batch.len();
        self.committed.push(batch);
        count
    }

    /// Takes ownership of all committed batches, resetting the committed queue to empty.
    pub fn take_committed(&mut self) -> Vec<Vec<WorkItem>> {
        mem::take(&mut self.committed)
    }

    pub fn staged_len(&self) -> usize {
        self.staged.len()
    }
}
""",
            "test_code": """\
use knurl_task::{BatchCommitter, WorkItem};

#[test]
fn test_batch_committer_mem_take() {
    let mut bc = BatchCommitter::new();
    assert_eq!(bc.commit(), 0);

    bc.stage(1, vec![10, 20]);
    bc.stage(2, vec![30]);
    assert_eq!(bc.staged_len(), 2);
    assert_eq!(bc.commit(), 2);
    assert_eq!(bc.staged_len(), 0);

    bc.stage(3, vec![40]);
    assert_eq!(bc.commit(), 1);

    let batches = bc.take_committed();
    assert_eq!(batches.len(), 2);
    assert_eq!(
        batches[0],
        vec![
            WorkItem { id: 1, payload: vec![10, 20] },
            WorkItem { id: 2, payload: vec![30] },
        ]
    );
    assert_eq!(batches[1], vec![WorkItem { id: 3, payload: vec![40] }]);
    assert!(bc.take_committed().is_empty());
}
""",
        },
        # =====================================================================
        # 031: std::sync::mpsc::channel multi-producer fan-in (E0382)
        # =====================================================================
        {
            "task_id": "rust_hard_031",
            "error_code": "E0382",
            "description": "Clone mpsc::Sender, share mapper via Arc, and drop original Sender to prevent deadlock",
            "broken_code": """\
use std::sync::mpsc;
use std::thread;

/// Evaluates `mapper` over each chunk on a worker thread, fans results in via an `mpsc`
/// channel, and returns `(chunk_index, result)` sorted by `chunk_index`.
pub fn parallel_map_reduce<F>(chunks: Vec<Vec<i64>>, mapper: F) -> Vec<(usize, i64)>
where
    F: Fn(&[i64]) -> i64 + Send + Sync + 'static,
{
    let (tx, rx) = mpsc::channel();
    for (idx, chunk) in chunks.into_iter().enumerate() {
        thread::spawn(move || {
            let value = mapper(&chunk);
            tx.send((idx, value)).expect("receiver dropped");
        });
    }
    let mut results: Vec<(usize, i64)> = rx.iter().collect();
    results.sort_by_key(|&(idx, _)| idx);
    results
}
""",
            "reference_solution": """\
use std::sync::{mpsc, Arc};
use std::thread;

/// Evaluates `mapper` over each chunk on a worker thread, fans results in via an `mpsc`
/// channel, and returns `(chunk_index, result)` sorted by `chunk_index`.
pub fn parallel_map_reduce<F>(chunks: Vec<Vec<i64>>, mapper: F) -> Vec<(usize, i64)>
where
    F: Fn(&[i64]) -> i64 + Send + Sync + 'static,
{
    let (tx, rx) = mpsc::channel();
    let mapper = Arc::new(mapper);
    let mut handles = Vec::with_capacity(chunks.len());
    for (idx, chunk) in chunks.into_iter().enumerate() {
        let tx_clone = tx.clone();
        let mapper_clone = Arc::clone(&mapper);
        handles.push(thread::spawn(move || {
            let value = mapper_clone(&chunk);
            tx_clone.send((idx, value)).expect("receiver dropped");
        }));
    }
    drop(tx);
    let mut results: Vec<(usize, i64)> = rx.iter().collect();
    for handle in handles {
        handle.join().expect("worker panicked");
    }
    results.sort_by_key(|&(idx, _)| idx);
    results
}
""",
            "test_code": """\
use knurl_task::parallel_map_reduce;

#[test]
fn test_parallel_map_reduce_fan_in() {
    let chunks = vec![vec![1, 2, 3], vec![10, 20], vec![-5, 5, 100]];
    let res = parallel_map_reduce(chunks, |slice| slice.iter().sum());
    assert_eq!(res, vec![(0, 6), (1, 30), (2, 100)]);

    let empty = parallel_map_reduce(Vec::new(), |slice| slice.len() as i64);
    assert!(empty.is_empty());
}
""",
        },
        # =====================================================================
        # 032-033: PhantomData<T> typed ID & typestate builder (E0392)
        # =====================================================================
        {
            "task_id": "rust_hard_032",
            "error_code": "E0392",
            "description": "Add PhantomData marker to TypedId<T> so type-safe IDs work for any bare marker type T",
            "broken_code": """\
use std::collections::HashMap;
use std::fmt;
use std::hash::{Hash, Hasher};

/// Strongly typed numeric identifier parameterized by a zero-sized marker type `T`.
/// Must implement `Copy`, `Clone`, `PartialEq`, `Eq`, `Hash`, and `Debug` regardless of `T`.
pub struct TypedId<T> {
    raw: u64,
}

impl<T> TypedId<T> {
    pub fn new(raw: u64) -> Self {
        Self { raw }
    }

    pub fn raw(self) -> u64 {
        self.raw
    }
}

impl<T> Clone for TypedId<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for TypedId<T> {}

impl<T> PartialEq for TypedId<T> {
    fn eq(&self, other: &Self) -> bool {
        self.raw == other.raw
    }
}

impl<T> Eq for TypedId<T> {}

impl<T> Hash for TypedId<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.raw.hash(state);
    }
}

impl<T> fmt::Debug for TypedId<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "TypedId({})", self.raw)
    }
}

/// Auto-incrementing store keyed by `TypedId<T>` starting from ID 1.
pub struct EntityMap<T, V> {
    next_id: u64,
    items: HashMap<TypedId<T>, V>,
}

impl<T, V> Default for EntityMap<T, V> {
    fn default() -> Self {
        Self {
            next_id: 1,
            items: HashMap::new(),
        }
    }
}

impl<T, V> EntityMap<T, V> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, value: V) -> TypedId<T> {
        let id = TypedId::new(self.next_id);
        self.next_id += 1;
        self.items.insert(id, value);
        id
    }

    pub fn get(&self, id: TypedId<T>) -> Option<&V> {
        self.items.get(&id)
    }

    pub fn remove(&mut self, id: TypedId<T>) -> Option<V> {
        self.items.remove(&id)
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}
""",
            "reference_solution": """\
use std::collections::HashMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;

/// Strongly typed numeric identifier parameterized by a zero-sized marker type `T`.
/// Must implement `Copy`, `Clone`, `PartialEq`, `Eq`, `Hash`, and `Debug` regardless of `T`.
pub struct TypedId<T> {
    raw: u64,
    _marker: PhantomData<fn() -> T>,
}

impl<T> TypedId<T> {
    pub fn new(raw: u64) -> Self {
        Self {
            raw,
            _marker: PhantomData,
        }
    }

    pub fn raw(self) -> u64 {
        self.raw
    }
}

impl<T> Clone for TypedId<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for TypedId<T> {}

impl<T> PartialEq for TypedId<T> {
    fn eq(&self, other: &Self) -> bool {
        self.raw == other.raw
    }
}

impl<T> Eq for TypedId<T> {}

impl<T> Hash for TypedId<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.raw.hash(state);
    }
}

impl<T> fmt::Debug for TypedId<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "TypedId({})", self.raw)
    }
}

/// Auto-incrementing store keyed by `TypedId<T>` starting from ID 1.
pub struct EntityMap<T, V> {
    next_id: u64,
    items: HashMap<TypedId<T>, V>,
}

impl<T, V> Default for EntityMap<T, V> {
    fn default() -> Self {
        Self {
            next_id: 1,
            items: HashMap::new(),
        }
    }
}

impl<T, V> EntityMap<T, V> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, value: V) -> TypedId<T> {
        let id = TypedId::new(self.next_id);
        self.next_id += 1;
        self.items.insert(id, value);
        id
    }

    pub fn get(&self, id: TypedId<T>) -> Option<&V> {
        self.items.get(&id)
    }

    pub fn remove(&mut self, id: TypedId<T>) -> Option<V> {
        self.items.remove(&id)
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}
""",
            "test_code": """\
use knurl_task::{EntityMap, TypedId};

struct UserMarker;
struct OrderMarker;

#[test]
fn test_typed_id_and_entity_map() {
    let mut users: EntityMap<UserMarker, String> = EntityMap::new();
    let mut orders: EntityMap<OrderMarker, u64> = EntityMap::new();

    let u1: TypedId<UserMarker> = users.insert("alice".into());
    let u2 = users.insert("bob".into());
    let o1: TypedId<OrderMarker> = orders.insert(500);

    assert_eq!(u1.raw(), 1);
    assert_eq!(u2.raw(), 2);
    assert_eq!(o1.raw(), 1);
    assert_eq!(users.get(u1).map(String::as_str), Some("alice"));
    assert_eq!(orders.get(o1), Some(&500));
    assert_eq!(users.remove(u2), Some("bob".into()));
    assert_eq!(users.len(), 1);
    assert!(!users.is_empty());
}
""",
        },
        {
            "task_id": "rust_hard_033",
            "error_code": "E0392",
            "description": "Add PhantomData<S> to typestate RequestBuilder<S> enforcing compile-time signing",
            "broken_code": """\
/// Typestate marker: request is still being configured and cannot be built yet.
pub struct Draft;

/// Typestate marker: request has been signed and is ready to build.
pub struct Signed;

/// Finalized signed request produced only from `RequestBuilder<Signed>`.
#[derive(Debug, PartialEq, Eq)]
pub struct SignedRequest {
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub signature: String,
}

/// Typestate request builder enforcing `Draft -> sign() -> Signed -> build()`.
pub struct RequestBuilder<S> {
    url: String,
    headers: Vec<(String, String)>,
    signature: Option<String>,
}

impl RequestBuilder<Draft> {
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            headers: Vec::new(),
            signature: None,
        }
    }

    pub fn header(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((key.into(), value.into()));
        self
    }

    /// Computes signature `"{secret}:{url}:{header_count}"` and transitions to `Signed`.
    pub fn sign(self, secret: &str) -> RequestBuilder<Signed> {
        let sig = format!("{secret}:{}:{}", self.url, self.headers.len());
        RequestBuilder {
            url: self.url,
            headers: self.headers,
            signature: Some(sig),
        }
    }
}

impl RequestBuilder<Signed> {
    pub fn build(self) -> SignedRequest {
        SignedRequest {
            url: self.url,
            headers: self.headers,
            signature: self.signature.expect("signed builder always has signature"),
        }
    }
}
""",
            "reference_solution": """\
use std::marker::PhantomData;

/// Typestate marker: request is still being configured and cannot be built yet.
pub struct Draft;

/// Typestate marker: request has been signed and is ready to build.
pub struct Signed;

/// Finalized signed request produced only from `RequestBuilder<Signed>`.
#[derive(Debug, PartialEq, Eq)]
pub struct SignedRequest {
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub signature: String,
}

/// Typestate request builder enforcing `Draft -> sign() -> Signed -> build()`.
pub struct RequestBuilder<S> {
    url: String,
    headers: Vec<(String, String)>,
    signature: Option<String>,
    _state: PhantomData<S>,
}

impl RequestBuilder<Draft> {
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            headers: Vec::new(),
            signature: None,
            _state: PhantomData,
        }
    }

    pub fn header(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((key.into(), value.into()));
        self
    }

    /// Computes signature `"{secret}:{url}:{header_count}"` and transitions to `Signed`.
    pub fn sign(self, secret: &str) -> RequestBuilder<Signed> {
        let sig = format!("{secret}:{}:{}", self.url, self.headers.len());
        RequestBuilder {
            url: self.url,
            headers: self.headers,
            signature: Some(sig),
            _state: PhantomData,
        }
    }
}

impl RequestBuilder<Signed> {
    pub fn build(self) -> SignedRequest {
        SignedRequest {
            url: self.url,
            headers: self.headers,
            signature: self.signature.expect("signed builder always has signature"),
        }
    }
}
""",
            "test_code": """\
use knurl_task::{RequestBuilder, SignedRequest};

#[test]
fn test_typestate_request_builder() {
    let req = RequestBuilder::new("https://api.example.com/v1")
        .header("accept", "application/json")
        .header("x-trace", "abc")
        .sign("s3cr3t")
        .build();

    assert_eq!(
        req,
        SignedRequest {
            url: "https://api.example.com/v1".into(),
            headers: vec![
                ("accept".into(), "application/json".into()),
                ("x-trace".into(), "abc".into()),
            ],
            signature: "s3cr3t:https://api.example.com/v1:2".into(),
        }
    );
}
""",
        },
        # =====================================================================
        # 034: OnceLock lazy cached initialization with borrowed &str return
        # =====================================================================
        {
            "task_id": "rust_hard_034",
            "error_code": "E0596",
            "description": "Use std::sync::OnceLock for thread-safe lazy initialization returning borrowed &str from &self",
            "broken_code": """\
/// Lazily formats key-value sections once on first access and caches the resulting string.
pub struct LazyReport {
    sections: Vec<(String, String)>,
    cached: Option<String>,
}

impl LazyReport {
    pub fn new(sections: Vec<(String, String)>) -> Self {
        Self {
            sections,
            cached: None,
        }
    }

    /// Formats sections as `"key=value"` lines joined by `"\\n"`, caching the output
    /// on first call and returning a borrowed `&str` on `&self`.
    pub fn render(&self) -> &str {
        self.cached.get_or_insert_with(|| {
            self.sections
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join("\\n")
        })
    }

    pub fn is_cached(&self) -> bool {
        self.cached.is_some()
    }
}
""",
            "reference_solution": """\
use std::sync::OnceLock;

/// Lazily formats key-value sections once on first access and caches the resulting string.
pub struct LazyReport {
    sections: Vec<(String, String)>,
    cached: OnceLock<String>,
}

impl LazyReport {
    pub fn new(sections: Vec<(String, String)>) -> Self {
        Self {
            sections,
            cached: OnceLock::new(),
        }
    }

    /// Formats sections as `"key=value"` lines joined by `"\\n"`, caching the output
    /// on first call and returning a borrowed `&str` on `&self`.
    pub fn render(&self) -> &str {
        self.cached.get_or_init(|| {
            self.sections
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join("\\n")
        })
    }

    pub fn is_cached(&self) -> bool {
        self.cached.get().is_some()
    }
}
""",
            "test_code": """\
use knurl_task::LazyReport;
use std::thread;

#[test]
fn test_lazy_report_oncelock_sync() {
    let report = LazyReport::new(vec![
        ("host".into(), "localhost".into()),
        ("port".into(), "9000".into()),
    ]);
    assert!(!report.is_cached());

    let r1 = report.render();
    assert!(report.is_cached());
    assert_eq!(r1, "host=localhost\\nport=9000");

    let r2 = report.render();
    assert!(std::ptr::eq(r1, r2));

    thread::scope(|s| {
        let h1 = s.spawn(|| report.render());
        let h2 = s.spawn(|| report.render());
        assert_eq!(h1.join().unwrap(), r1);
        assert_eq!(h2.join().unwrap(), r1);
    });
}
""",
        },
        # =====================================================================
        # 035: slice::split_at_mut for disjoint mutable borrows (E0499)
        # =====================================================================
        {
            "task_id": "rust_hard_035",
            "error_code": "E0499",
            "description": "Use slice::split_at_mut for disjoint mutable borrows of two non-Copy Bucket elements",
            "broken_code": """\
/// Non-Copy, non-Clone bucket holding a label and an owned list of integers.
#[derive(Debug, PartialEq, Eq)]
pub struct Bucket {
    pub label: String,
    pub items: Vec<i32>,
}

/// Pool of buckets supporting in-place zero-clone merges between distinct buckets.
pub struct BucketPool {
    buckets: Vec<Bucket>,
}

impl BucketPool {
    pub fn new(buckets: Vec<Bucket>) -> Self {
        Self { buckets }
    }

    /// Moves all items from `buckets[src]` to the end of `buckets[dst]`, leaving
    /// `buckets[src].items` empty and returning the new length of `buckets[dst].items`.
    /// Returns `Err` if either index is out of bounds or `dst == src`.
    pub fn merge(&mut self, dst: usize, src: usize) -> Result<usize, String> {
        if dst >= self.buckets.len() || src >= self.buckets.len() {
            return Err("bucket index out of bounds".to_string());
        }
        if dst == src {
            return Err("cannot merge a bucket into itself".to_string());
        }
        let dst_bucket = &mut self.buckets[dst];
        let src_bucket = &mut self.buckets[src];
        dst_bucket.items.append(&mut src_bucket.items);
        Ok(dst_bucket.items.len())
    }

    pub fn get(&self, index: usize) -> Option<&Bucket> {
        self.buckets.get(index)
    }

    pub fn len(&self) -> usize {
        self.buckets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buckets.is_empty()
    }
}
""",
            "reference_solution": """\
use std::cmp::Ordering;

/// Non-Copy, non-Clone bucket holding a label and an owned list of integers.
#[derive(Debug, PartialEq, Eq)]
pub struct Bucket {
    pub label: String,
    pub items: Vec<i32>,
}

/// Pool of buckets supporting in-place zero-clone merges between distinct buckets.
pub struct BucketPool {
    buckets: Vec<Bucket>,
}

impl BucketPool {
    pub fn new(buckets: Vec<Bucket>) -> Self {
        Self { buckets }
    }

    /// Moves all items from `buckets[src]` to the end of `buckets[dst]`, leaving
    /// `buckets[src].items` empty and returning the new length of `buckets[dst].items`.
    /// Returns `Err` if either index is out of bounds or `dst == src`.
    pub fn merge(&mut self, dst: usize, src: usize) -> Result<usize, String> {
        let len = self.buckets.len();
        if dst >= len || src >= len {
            return Err("bucket index out of bounds".to_string());
        }
        let (dst_bucket, src_bucket) = match dst.cmp(&src) {
            Ordering::Equal => return Err("cannot merge a bucket into itself".to_string()),
            Ordering::Less => {
                let (left, right) = self.buckets.split_at_mut(src);
                (&mut left[dst], &mut right[0])
            }
            Ordering::Greater => {
                let (left, right) = self.buckets.split_at_mut(dst);
                (&mut right[0], &mut left[src])
            }
        };
        dst_bucket.items.append(&mut src_bucket.items);
        Ok(dst_bucket.items.len())
    }

    pub fn get(&self, index: usize) -> Option<&Bucket> {
        self.buckets.get(index)
    }

    pub fn len(&self) -> usize {
        self.buckets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buckets.is_empty()
    }
}
""",
            "test_code": """\
use knurl_task::{Bucket, BucketPool};

#[test]
fn test_bucket_pool_split_at_mut_merge() {
    let mut pool = BucketPool::new(vec![
        Bucket { label: "a".into(), items: vec![1, 2] },
        Bucket { label: "b".into(), items: vec![3, 4, 5] },
        Bucket { label: "c".into(), items: vec![6] },
    ]);

    assert_eq!(pool.len(), 3);
    assert!(!pool.is_empty());
    assert!(pool.merge(1, 1).is_err());
    assert!(pool.merge(0, 9).is_err());

    // dst < src
    assert_eq!(pool.merge(0, 2), Ok(3));
    assert_eq!(pool.get(0).unwrap().items, vec![1, 2, 6]);
    assert!(pool.get(2).unwrap().items.is_empty());

    // dst > src
    assert_eq!(pool.merge(1, 0), Ok(6));
    assert_eq!(pool.get(1).unwrap().items, vec![3, 4, 5, 1, 2, 6]);
    assert!(pool.get(0).unwrap().items.is_empty());
}
""",
        },
    ]

    return [
        RustTask(
            task_id=s["task_id"],
            category="hard_rust_patterns",
            error_code=s["error_code"],
            description=s["description"],
            cargo_toml=STD_CARGO_TOML,
            broken_code=s["broken_code"],
            test_code=s["test_code"],
            reference_solution=s["reference_solution"],
            source="synthetic_hard_v2",
            license="Apache-2.0",
        )
        for s in specs
    ]
