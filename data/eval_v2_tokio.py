"""30 hard `tokio_async` Rust repair tasks for the v2 evaluation suite.

All tasks use only the Tokio features available in `TOKIO_CARGO_TOML`:
`["rt", "rt-multi-thread", "macros", "sync", "time"]`.
"""

from __future__ import annotations

from data.cargo_templates import TOKIO_CARGO_TOML
from verifier.rust_sandbox import RustTask


def build_tokio_tasks() -> list[RustTask]:
    """Return 30 distinct, challenging `tokio_async` Rust repair tasks."""
    specs: list[dict[str, str]] = [
        # -----------------------------------------------------------------
        # 001: std::sync::MutexGuard held across .await inside tokio::spawn
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_001",
            "error_code": "send_across_await",
            "description": "std::sync::MutexGuard held across .await inside tokio::spawn (!Send)",
            "broken_code": """\
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Spawns a task that records `"start:{item}"`, waits `delay_ms` milliseconds,
/// and then records `"done:{item}"` into `log` for each item in order.
/// Returns a snapshot of `log` once the spawned task finishes.
pub async fn log_with_delay(
    log: Arc<Mutex<Vec<String>>>,
    items: Vec<String>,
    delay_ms: u64,
) -> Vec<String> {
    let log_clone = Arc::clone(&log);
    let handle = tokio::spawn(async move {
        for item in items {
            let mut guard = log_clone.lock().expect("mutex poisoned");
            guard.push(format!("start:{item}"));
            tokio::time::sleep(Duration::from_millis(delay_ms)).await;
            guard.push(format!("done:{item}"));
        }
    });
    handle.await.expect("logger task panicked");
    log.lock().expect("mutex poisoned").clone()
}
""",
            "reference_solution": """\
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Spawns a task that records `"start:{item}"`, waits `delay_ms` milliseconds,
/// and then records `"done:{item}"` into `log` for each item in order.
/// Returns a snapshot of `log` once the spawned task finishes.
pub async fn log_with_delay(
    log: Arc<Mutex<Vec<String>>>,
    items: Vec<String>,
    delay_ms: u64,
) -> Vec<String> {
    let log_clone = Arc::clone(&log);
    let handle = tokio::spawn(async move {
        for item in items {
            {
                let mut guard = log_clone.lock().expect("mutex poisoned");
                guard.push(format!("start:{item}"));
            }
            tokio::time::sleep(Duration::from_millis(delay_ms)).await;
            {
                let mut guard = log_clone.lock().expect("mutex poisoned");
                guard.push(format!("done:{item}"));
            }
        }
    });
    handle.await.expect("logger task panicked");
    log.lock().expect("mutex poisoned").clone()
}
""",
            "test_code": """\
use std::sync::{Arc, Mutex};
use knurl_task::log_with_delay;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_log_with_delay() {
    let log = Arc::new(Mutex::new(Vec::new()));
    let entries = log_with_delay(
        Arc::clone(&log),
        vec!["a".into(), "b".into()],
        2,
    )
    .await;
    assert_eq!(entries, vec!["start:a", "done:a", "start:b", "done:b"]);

    let empty = log_with_delay(Arc::new(Mutex::new(Vec::new())), vec![], 2).await;
    assert!(empty.is_empty());
}
""",
        },
        # -----------------------------------------------------------------
        # 002: Rc<RefCell<T>> moved into tokio::spawn (!Send)
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_002",
            "error_code": "send_across_await",
            "description": "Rc<RefCell<Vec<i32>>> captured by spawned tasks instead of Send synchronization",
            "broken_code": """\
use std::cell::RefCell;
use std::rc::Rc;

/// Doubles every value concurrently across spawned tasks and returns
/// the resulting values sorted in ascending order.
pub async fn double_all_concurrent(values: Vec<i32>) -> Vec<i32> {
    let results = Rc::new(RefCell::new(Vec::with_capacity(values.len())));
    let mut handles = Vec::with_capacity(values.len());
    for v in values {
        let shared = Rc::clone(&results);
        handles.push(tokio::spawn(async move {
            tokio::task::yield_now().await;
            shared.borrow_mut().push(v * 2);
        }));
    }
    for handle in handles {
        handle.await.expect("worker panicked");
    }
    let mut out = results.borrow().clone();
    out.sort_unstable();
    out
}
""",
            "reference_solution": """\
use std::sync::Arc;
use tokio::sync::Mutex;

/// Doubles every value concurrently across spawned tasks and returns
/// the resulting values sorted in ascending order.
pub async fn double_all_concurrent(values: Vec<i32>) -> Vec<i32> {
    let results = Arc::new(Mutex::new(Vec::with_capacity(values.len())));
    let mut handles = Vec::with_capacity(values.len());
    for v in values {
        let shared = Arc::clone(&results);
        handles.push(tokio::spawn(async move {
            tokio::task::yield_now().await;
            shared.lock().await.push(v * 2);
        }));
    }
    for handle in handles {
        handle.await.expect("worker panicked");
    }
    let mut out = results.lock().await.clone();
    out.sort_unstable();
    out
}
""",
            "test_code": """\
use knurl_task::double_all_concurrent;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_double_all_concurrent() {
    assert_eq!(double_all_concurrent(vec![3, -1, 5, 0]).await, vec![-2, 0, 6, 10]);
    assert_eq!(double_all_concurrent(vec![]).await, Vec::<i32>::new());
}
""",
        },
        # -----------------------------------------------------------------
        # 003: Non-'static &str slices borrowed into tokio::spawn
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_003",
            "error_code": "lifetime_outlives",
            "description": "Borrowed &str slices moved into 'static tokio::spawn tasks",
            "broken_code": """\
/// Spawns a task per line to check whether it contains `needle` (case-sensitive)
/// and returns the total number of matching lines.
pub async fn count_matching_lines(lines: &[&str], needle: &str) -> usize {
    let mut handles = Vec::with_capacity(lines.len());
    for &line in lines {
        handles.push(tokio::spawn(async move {
            tokio::task::yield_now().await;
            line.contains(needle)
        }));
    }
    let mut count = 0;
    for handle in handles {
        if handle.await.expect("matcher task panicked") {
            count += 1;
        }
    }
    count
}
""",
            "reference_solution": """\
use std::sync::Arc;

/// Spawns a task per line to check whether it contains `needle` (case-sensitive)
/// and returns the total number of matching lines.
pub async fn count_matching_lines(lines: &[&str], needle: &str) -> usize {
    let needle: Arc<str> = Arc::from(needle);
    let mut handles = Vec::with_capacity(lines.len());
    for &line in lines {
        let owned_line = line.to_owned();
        let needle_clone = Arc::clone(&needle);
        handles.push(tokio::spawn(async move {
            tokio::task::yield_now().await;
            owned_line.contains(needle_clone.as_ref())
        }));
    }
    let mut count = 0;
    for handle in handles {
        if handle.await.expect("matcher task panicked") {
            count += 1;
        }
    }
    count
}
""",
            "test_code": """\
use knurl_task::count_matching_lines;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_count_matching_lines() {
    let lines = vec!["error: timeout", "info: ok", "error: closed", "ERROR: upper"];
    assert_eq!(count_matching_lines(&lines, "error").await, 2);
    assert_eq!(count_matching_lines(&lines, "missing").await, 0);
    assert_eq!(count_matching_lines(&[], "error").await, 0);
}
""",
        },
        # -----------------------------------------------------------------
        # 004: tokio::sync::mpsc::Sender moved across loop iterations
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_004",
            "error_code": "E0382",
            "description": "mpsc::Sender moved into tokio::spawn inside loop without cloning and dropping original",
            "broken_code": """\
use tokio::sync::mpsc;

/// Computes `n * n` for each input in a separate spawned task, streams results
/// over an `mpsc` channel, and returns them sorted in ascending order.
pub async fn fan_out_squares(inputs: Vec<u64>) -> Vec<u64> {
    let (tx, mut rx) = mpsc::channel(16);
    for n in inputs {
        tokio::spawn(async move {
            tokio::task::yield_now().await;
            tx.send(n * n).await.ok();
        });
    }
    let mut out = Vec::new();
    while let Some(val) = rx.recv().await {
        out.push(val);
    }
    out.sort_unstable();
    out
}
""",
            "reference_solution": """\
use tokio::sync::mpsc;

/// Computes `n * n` for each input in a separate spawned task, streams results
/// over an `mpsc` channel, and returns them sorted in ascending order.
pub async fn fan_out_squares(inputs: Vec<u64>) -> Vec<u64> {
    let (tx, mut rx) = mpsc::channel(16);
    for n in inputs {
        let tx_clone = tx.clone();
        tokio::spawn(async move {
            tokio::task::yield_now().await;
            tx_clone.send(n * n).await.ok();
        });
    }
    drop(tx);
    let mut out = Vec::new();
    while let Some(val) = rx.recv().await {
        out.push(val);
    }
    out.sort_unstable();
    out
}
""",
            "test_code": """\
use knurl_task::fan_out_squares;

#[tokio::test]
async fn test_fan_out_squares() {
    assert_eq!(fan_out_squares(vec![4, 1, 3, 2]).await, vec![1, 4, 9, 16]);
    assert_eq!(fan_out_squares(vec![]).await, Vec::<u64>::new());
}
""",
        },
        # -----------------------------------------------------------------
        # 005: tokio::sync::RwLock read guard borrow conflict across .await
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_005",
            "error_code": "E0502",
            "description": "tokio::sync::RwLock read guard held across &mut self async method call",
            "broken_code": """\
use std::collections::HashMap;
use tokio::sync::RwLock;

/// An async key-value cache that tracks how many lookups hit an existing key.
#[derive(Default)]
pub struct AsyncCache {
    entries: RwLock<HashMap<String, String>>,
    hits: usize,
}

impl AsyncCache {
    /// Creates an empty cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or overwrites a key-value pair.
    pub async fn insert(&self, key: String, value: String) {
        self.entries.write().await.insert(key, value);
    }

    /// Looks up `key`, increments the hit counter if present, and returns the cloned value.
    pub async fn get_and_count(&mut self, key: &str) -> Option<String> {
        let guard = self.entries.read().await;
        let found = guard.get(key);
        if found.is_some() {
            self.bump_hits().await;
        }
        found.cloned()
    }

    /// Returns total cache hits recorded so far.
    pub fn hits(&self) -> usize {
        self.hits
    }

    async fn bump_hits(&mut self) {
        tokio::task::yield_now().await;
        self.hits += 1;
    }
}
""",
            "reference_solution": """\
use std::collections::HashMap;
use tokio::sync::RwLock;

/// An async key-value cache that tracks how many lookups hit an existing key.
#[derive(Default)]
pub struct AsyncCache {
    entries: RwLock<HashMap<String, String>>,
    hits: usize,
}

impl AsyncCache {
    /// Creates an empty cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or overwrites a key-value pair.
    pub async fn insert(&self, key: String, value: String) {
        self.entries.write().await.insert(key, value);
    }

    /// Looks up `key`, increments the hit counter if present, and returns the cloned value.
    pub async fn get_and_count(&mut self, key: &str) -> Option<String> {
        let found = {
            let guard = self.entries.read().await;
            guard.get(key).cloned()
        };
        if found.is_some() {
            self.bump_hits().await;
        }
        found
    }

    /// Returns total cache hits recorded so far.
    pub fn hits(&self) -> usize {
        self.hits
    }

    async fn bump_hits(&mut self) {
        tokio::task::yield_now().await;
        self.hits += 1;
    }
}
""",
            "test_code": """\
use knurl_task::AsyncCache;

#[tokio::test]
async fn test_async_cache() {
    let mut cache = AsyncCache::new();
    cache.insert("k1".into(), "v1".into()).await;
    assert_eq!(cache.get_and_count("k1").await, Some("v1".into()));
    assert_eq!(cache.get_and_count("missing").await, None);
    assert_eq!(cache.get_and_count("k1").await, Some("v1".into()));
    assert_eq!(cache.hits(), 2);
}
""",
        },
        # -----------------------------------------------------------------
        # 006: tokio::select! with unpinned tokio::time::Sleep (tokio::pin!)
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_006",
            "error_code": "E0277",
            "description": "Polling unpinned tokio::time::Sleep by &mut inside tokio::select! loop",
            "broken_code": """\
use std::time::Duration;
use tokio::sync::mpsc;

/// Collects items from `rx` until either `rx` closes or `deadline_ms` milliseconds
/// have elapsed since this function started.
pub async fn collect_until_deadline(
    mut rx: mpsc::Receiver<u32>,
    deadline_ms: u64,
) -> Vec<u32> {
    let mut out = Vec::new();
    let mut deadline = tokio::time::sleep(Duration::from_millis(deadline_ms));
    loop {
        tokio::select! {
            () = &mut deadline => break,
            msg = rx.recv() => {
                match msg {
                    Some(v) => out.push(v),
                    None => break,
                }
            }
        }
    }
    out
}
""",
            "reference_solution": """\
use std::time::Duration;
use tokio::sync::mpsc;

/// Collects items from `rx` until either `rx` closes or `deadline_ms` milliseconds
/// have elapsed since this function started.
pub async fn collect_until_deadline(
    mut rx: mpsc::Receiver<u32>,
    deadline_ms: u64,
) -> Vec<u32> {
    let mut out = Vec::new();
    let deadline = tokio::time::sleep(Duration::from_millis(deadline_ms));
    tokio::pin!(deadline);
    loop {
        tokio::select! {
            () = &mut deadline => break,
            msg = rx.recv() => {
                match msg {
                    Some(v) => out.push(v),
                    None => break,
                }
            }
        }
    }
    out
}
""",
            "test_code": """\
use tokio::sync::mpsc;
use knurl_task::collect_until_deadline;

#[tokio::test]
async fn test_collect_until_deadline() {
    let (tx, rx) = mpsc::channel(8);
    tx.send(10).await.unwrap();
    tx.send(20).await.unwrap();
    tx.send(30).await.unwrap();
    // Keep `tx` alive so collection terminates via the 15ms deadline
    let got = collect_until_deadline(rx, 15).await;
    drop(tx);
    assert_eq!(got, vec![10, 20, 30]);

    // Channel closes immediately before long deadline
    let (tx2, rx2) = mpsc::channel(4);
    tx2.send(7).await.unwrap();
    drop(tx2);
    assert_eq!(collect_until_deadline(rx2, 500).await, vec![7]);
}
""",
        },
        # -----------------------------------------------------------------
        # 007: tokio::select! moving oneshot::Receiver inside loop
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_007",
            "error_code": "E0382",
            "description": "oneshot::Receiver moved by value inside tokio::select! loop instead of borrowing &mut",
            "broken_code": """\
use tokio::sync::{mpsc, oneshot};

/// Drains messages from `rx` until either `rx` closes or `shutdown` resolves.
pub async fn drain_until_shutdown(
    mut rx: mpsc::Receiver<String>,
    shutdown: oneshot::Receiver<()>,
) -> Vec<String> {
    let mut collected = Vec::new();
    loop {
        tokio::select! {
            _ = shutdown => break,
            item = rx.recv() => {
                match item {
                    Some(msg) => collected.push(msg),
                    None => break,
                }
            }
        }
    }
    collected
}
""",
            "reference_solution": """\
use tokio::sync::{mpsc, oneshot};

/// Drains messages from `rx` until either `rx` closes or `shutdown` resolves.
pub async fn drain_until_shutdown(
    mut rx: mpsc::Receiver<String>,
    mut shutdown: oneshot::Receiver<()>,
) -> Vec<String> {
    let mut collected = Vec::new();
    loop {
        tokio::select! {
            _ = &mut shutdown => break,
            item = rx.recv() => {
                match item {
                    Some(msg) => collected.push(msg),
                    None => break,
                }
            }
        }
    }
    collected
}
""",
            "test_code": """\
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};
use knurl_task::drain_until_shutdown;

#[tokio::test]
async fn test_drain_until_shutdown() {
    let (tx, rx) = mpsc::channel(8);
    let (stop_tx, stop_rx) = oneshot::channel();
    tx.send("one".into()).await.unwrap();
    tx.send("two".into()).await.unwrap();

    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(10)).await;
        stop_tx.send(()).ok();
    });

    let got = drain_until_shutdown(rx, stop_rx).await;
    drop(tx);
    assert_eq!(got, vec!["one", "two"]);

    // Exits cleanly when mpsc sender closes before shutdown fires
    let (tx2, rx2) = mpsc::channel(4);
    let (_stop_tx2, stop_rx2) = oneshot::channel();
    tx2.send("only".into()).await.unwrap();
    drop(tx2);
    assert_eq!(drain_until_shutdown(rx2, stop_rx2).await, vec!["only"]);
}
""",
        },
        # -----------------------------------------------------------------
        # 008: tokio::sync::oneshot::Sender moved in loop (Option::take)
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_008",
            "error_code": "E0382",
            "description": "oneshot::Sender moved inside while-let loop instead of Option::take",
            "broken_code": """\
use tokio::sync::{mpsc, oneshot};

/// Reads all values from `rx` until the channel closes, returning the total count.
/// Sends the first value `>= threshold` through `alert` (at most once).
pub async fn notify_on_threshold(
    mut rx: mpsc::Receiver<i32>,
    threshold: i32,
    alert: oneshot::Sender<i32>,
) -> usize {
    let mut total = 0;
    while let Some(value) = rx.recv().await {
        total += 1;
        if value >= threshold {
            alert.send(value).ok();
        }
    }
    total
}
""",
            "reference_solution": """\
use tokio::sync::{mpsc, oneshot};

/// Reads all values from `rx` until the channel closes, returning the total count.
/// Sends the first value `>= threshold` through `alert` (at most once).
pub async fn notify_on_threshold(
    mut rx: mpsc::Receiver<i32>,
    threshold: i32,
    alert: oneshot::Sender<i32>,
) -> usize {
    let mut total = 0;
    let mut alert = Some(alert);
    while let Some(value) = rx.recv().await {
        total += 1;
        if value < threshold {
            continue;
        }
        if let Some(tx) = alert.take() {
            tx.send(value).ok();
        }
    }
    total
}
""",
            "test_code": """\
use tokio::sync::{mpsc, oneshot};
use knurl_task::notify_on_threshold;

#[tokio::test]
async fn test_notify_on_threshold() {
    let (tx, rx) = mpsc::channel(8);
    let (alert_tx, alert_rx) = oneshot::channel();
    for v in [2, 9, 12, 20, 5] {
        tx.send(v).await.unwrap();
    }
    drop(tx);
    let count = notify_on_threshold(rx, 10, alert_tx).await;
    assert_eq!(count, 5);
    assert_eq!(alert_rx.await.unwrap(), 12);

    // No value reaches threshold -> alert sender dropped
    let (tx2, rx2) = mpsc::channel(4);
    let (alert_tx2, alert_rx2) = oneshot::channel();
    tx2.send(1).await.unwrap();
    drop(tx2);
    assert_eq!(notify_on_threshold(rx2, 10, alert_tx2).await, 1);
    assert!(alert_rx2.await.is_err());
}
""",
        },
        # -----------------------------------------------------------------
        # 009: Arc<tokio::sync::Mutex<T>> moved across fan-out spawn loop
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_009",
            "error_code": "E0382",
            "description": "Arc<tokio::sync::Mutex<BTreeMap>> moved into first spawned task without Arc::clone",
            "broken_code": """\
use std::collections::BTreeMap;
use std::sync::Arc;
use tokio::sync::Mutex;

/// Counts whitespace-separated lowercase word frequencies across all `chunks`
/// concurrently using spawned tasks.
pub async fn aggregate_word_counts(chunks: Vec<String>) -> BTreeMap<String, usize> {
    let counts = Arc::new(Mutex::new(BTreeMap::new()));
    let mut handles = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        handles.push(tokio::spawn(async move {
            tokio::task::yield_now().await;
            let mut map = counts.lock().await;
            for word in chunk.split_whitespace() {
                *map.entry(word.to_lowercase()).or_insert(0) += 1;
            }
        }));
    }
    for handle in handles {
        handle.await.expect("word count task panicked");
    }
    let mut guard = counts.lock().await;
    std::mem::take(&mut *guard)
}
""",
            "reference_solution": """\
use std::collections::BTreeMap;
use std::sync::Arc;
use tokio::sync::Mutex;

/// Counts whitespace-separated lowercase word frequencies across all `chunks`
/// concurrently using spawned tasks.
pub async fn aggregate_word_counts(chunks: Vec<String>) -> BTreeMap<String, usize> {
    let counts = Arc::new(Mutex::new(BTreeMap::new()));
    let mut handles = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        let counts_clone = Arc::clone(&counts);
        handles.push(tokio::spawn(async move {
            tokio::task::yield_now().await;
            let mut map = counts_clone.lock().await;
            for word in chunk.split_whitespace() {
                *map.entry(word.to_lowercase()).or_insert(0) += 1;
            }
        }));
    }
    for handle in handles {
        handle.await.expect("word count task panicked");
    }
    let mut guard = counts.lock().await;
    std::mem::take(&mut *guard)
}
""",
            "test_code": """\
use std::collections::BTreeMap;
use knurl_task::aggregate_word_counts;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_aggregate_word_counts() {
    let got = aggregate_word_counts(vec![
        "Rust async rust".into(),
        "TOKIO async".into(),
    ])
    .await;
    let expected = BTreeMap::from([
        ("async".into(), 2),
        ("rust".into(), 2),
        ("tokio".into(), 1),
    ]);
    assert_eq!(got, expected);
}
""",
        },
        # -----------------------------------------------------------------
        # 010: tokio::task::JoinSet nested JoinError + inner Result handling
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_010",
            "error_code": "E0277",
            "description": "JoinSet::join_next returns Result<Result<T, E>, JoinError> propagated directly with ?",
            "broken_code": """\
use tokio::task::JoinSet;

/// Concurrently computes `x * x` for every non-negative input using a `JoinSet`.
/// Returns an error if any input is negative or if a task fails to join.
/// On success, returns the squared values sorted in ascending order.
pub async fn compute_all_checked(inputs: Vec<i32>) -> Result<Vec<i32>, String> {
    let mut set = JoinSet::new();
    for x in inputs {
        set.spawn(async move {
            tokio::task::yield_now().await;
            if x < 0 {
                Err(format!("negative input: {x}"))
            } else {
                Ok(x * x)
            }
        });
    }
    let mut out = Vec::new();
    while let Some(res) = set.join_next().await {
        let val: i32 = res?;
        out.push(val);
    }
    out.sort_unstable();
    Ok(out)
}
""",
            "reference_solution": """\
use tokio::task::JoinSet;

/// Concurrently computes `x * x` for every non-negative input using a `JoinSet`.
/// Returns an error if any input is negative or if a task fails to join.
/// On success, returns the squared values sorted in ascending order.
pub async fn compute_all_checked(inputs: Vec<i32>) -> Result<Vec<i32>, String> {
    let mut set = JoinSet::new();
    for x in inputs {
        set.spawn(async move {
            tokio::task::yield_now().await;
            if x < 0 {
                Err(format!("negative input: {x}"))
            } else {
                Ok(x * x)
            }
        });
    }
    let mut out = Vec::new();
    while let Some(joined) = set.join_next().await {
        let inner = joined.map_err(|e| format!("task join failed: {e}"))?;
        out.push(inner?);
    }
    out.sort_unstable();
    Ok(out)
}
""",
            "test_code": """\
use knurl_task::compute_all_checked;

#[tokio::test]
async fn test_compute_all_checked() {
    assert_eq!(compute_all_checked(vec![5, 0, 2]).await, Ok(vec![0, 4, 25]));
    let err = compute_all_checked(vec![3, -4, 1]).await.unwrap_err();
    assert!(err.contains("-4"));
}
""",
        },
        # -----------------------------------------------------------------
        # 011: Recursive async fn requiring Box::pin (E0733)
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_011",
            "error_code": "E0733",
            "description": "Direct recursion in async fn requires boxing with Pin<Box<dyn Future + Send + '_>>",
            "broken_code": """\
/// A recursive tree of integer leaves.
pub enum AsyncTree {
    Leaf(i64),
    Branch(Vec<AsyncTree>),
}

/// Recursively sums all leaf values in `node`, yielding once per visited node.
pub async fn sum_tree(node: &AsyncTree) -> i64 {
    tokio::task::yield_now().await;
    match node {
        AsyncTree::Leaf(v) => *v,
        AsyncTree::Branch(children) => {
            let mut total = 0;
            for child in children {
                total += sum_tree(child).await;
            }
            total
        }
    }
}
""",
            "reference_solution": """\
use std::future::Future;
use std::pin::Pin;

/// A recursive tree of integer leaves.
pub enum AsyncTree {
    Leaf(i64),
    Branch(Vec<AsyncTree>),
}

type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

fn sum_tree_boxed(node: &AsyncTree) -> BoxFuture<'_, i64> {
    Box::pin(async move {
        tokio::task::yield_now().await;
        match node {
            AsyncTree::Leaf(v) => *v,
            AsyncTree::Branch(children) => {
                let mut total = 0;
                for child in children {
                    total += sum_tree_boxed(child).await;
                }
                total
            }
        }
    })
}

/// Recursively sums all leaf values in `node`, yielding once per visited node.
pub async fn sum_tree(node: &AsyncTree) -> i64 {
    sum_tree_boxed(node).await
}
""",
            "test_code": """\
use knurl_task::{sum_tree, AsyncTree};

#[tokio::test]
async fn test_sum_tree() {
    let tree = AsyncTree::Branch(vec![
        AsyncTree::Leaf(10),
        AsyncTree::Branch(vec![AsyncTree::Leaf(4), AsyncTree::Leaf(-2)]),
        AsyncTree::Branch(vec![]),
    ]);
    assert_eq!(sum_tree(&tree).await, 12);
    assert_eq!(sum_tree(&AsyncTree::Leaf(42)).await, 42);
}
""",
        },
        # -----------------------------------------------------------------
        # 012: Boxed future trait return type missing + Send for tokio::spawn
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_012",
            "error_code": "send_across_await",
            "description": "Trait method returning Pin<Box<dyn Future>> missing + Send bound for tokio::spawn",
            "broken_code": """\
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

/// Boxed future returned by an `AsyncJob`.
pub type JobFuture = Pin<Box<dyn Future<Output = usize>>>;

/// Asynchronous job that can be executed on a multi-threaded Tokio runtime.
pub trait AsyncJob: Send + Sync + 'static {
    fn run(&self, input: String) -> JobFuture;
}

/// Counts whitespace-separated words in the input string.
pub struct WordCountJob;

impl AsyncJob for WordCountJob {
    fn run(&self, input: String) -> JobFuture {
        Box::pin(async move {
            tokio::task::yield_now().await;
            input.split_whitespace().count()
        })
    }
}

/// Spawns `job.run(input)` on the Tokio runtime and returns its output.
pub async fn run_job_in_background<J: AsyncJob>(job: Arc<J>, input: String) -> usize {
    let handle = tokio::spawn(async move { job.run(input).await });
    handle.await.expect("job task panicked")
}
""",
            "reference_solution": """\
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

/// Boxed future returned by an `AsyncJob`.
pub type JobFuture = Pin<Box<dyn Future<Output = usize> + Send>>;

/// Asynchronous job that can be executed on a multi-threaded Tokio runtime.
pub trait AsyncJob: Send + Sync + 'static {
    fn run(&self, input: String) -> JobFuture;
}

/// Counts whitespace-separated words in the input string.
pub struct WordCountJob;

impl AsyncJob for WordCountJob {
    fn run(&self, input: String) -> JobFuture {
        Box::pin(async move {
            tokio::task::yield_now().await;
            input.split_whitespace().count()
        })
    }
}

/// Spawns `job.run(input)` on the Tokio runtime and returns its output.
pub async fn run_job_in_background<J: AsyncJob>(job: Arc<J>, input: String) -> usize {
    let handle = tokio::spawn(async move { job.run(input).await });
    handle.await.expect("job task panicked")
}
""",
            "test_code": """\
use std::sync::Arc;
use knurl_task::{run_job_in_background, AsyncJob, JobFuture, WordCountJob};

struct CharCountJob;

impl AsyncJob for CharCountJob {
    fn run(&self, input: String) -> JobFuture {
        Box::pin(async move { input.chars().count() })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_run_job_in_background() {
    let words = run_job_in_background(Arc::new(WordCountJob), "hello async world".into()).await;
    assert_eq!(words, 3);
    let chars = run_job_in_background(Arc::new(CharCountJob), "rust".into()).await;
    assert_eq!(chars, 4);
}
""",
        },
        # -----------------------------------------------------------------
        # 013: Factory returning 'static boxed future capturing &self
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_013",
            "error_code": "lifetime_outlives",
            "description": "Factory method returning 'static boxed future borrows &self inside async move",
            "broken_code": """\
use std::future::Future;
use std::pin::Pin;

/// Formats values asynchronously with a configured prefix.
pub struct Prefixer {
    prefix: String,
}

impl Prefixer {
    /// Creates a new `Prefixer` with the given prefix.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Returns a `'static + Send` boxed future that resolves to `"{prefix}: {value}"`,
    /// allowing callers to spawn the returned future directly on Tokio tasks.
    pub fn format_async(&self, value: &str) -> Pin<Box<dyn Future<Output = String> + Send>> {
        let owned_value = value.to_owned();
        Box::pin(async move {
            tokio::task::yield_now().await;
            format!("{}: {owned_value}", self.prefix)
        })
    }
}
""",
            "reference_solution": """\
use std::future::Future;
use std::pin::Pin;

/// Formats values asynchronously with a configured prefix.
pub struct Prefixer {
    prefix: String,
}

impl Prefixer {
    /// Creates a new `Prefixer` with the given prefix.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Returns a `'static + Send` boxed future that resolves to `"{prefix}: {value}"`,
    /// allowing callers to spawn the returned future directly on Tokio tasks.
    pub fn format_async(&self, value: &str) -> Pin<Box<dyn Future<Output = String> + Send>> {
        let prefix = self.prefix.clone();
        let owned_value = value.to_owned();
        Box::pin(async move {
            tokio::task::yield_now().await;
            format!("{prefix}: {owned_value}")
        })
    }
}
""",
            "test_code": """\
use knurl_task::Prefixer;

#[tokio::test]
async fn test_prefixer_spawnable() {
    let prefixer = Prefixer::new("SVC");
    let fut = prefixer.format_async("started");
    drop(prefixer);
    let handle = tokio::spawn(fut);
    assert_eq!(handle.await.unwrap(), "SVC: started");
}
""",
        },
        # -----------------------------------------------------------------
        # 014: tokio::sync::watch::Ref borrow held across rx.changed().await
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_014",
            "error_code": "E0502",
            "description": "tokio::sync::watch::Ref borrow held across mutable rx.changed().await",
            "broken_code": """\
use tokio::sync::watch;

/// Observes the current value of `rx` and every subsequent update until a value
/// equal to `target` is seen (inclusive) or the sender is dropped.
pub async fn track_until_target(
    mut rx: watch::Receiver<String>,
    target: &str,
) -> Vec<String> {
    let mut history = Vec::new();
    loop {
        let current = rx.borrow();
        if *current == target {
            history.push(current.clone());
            break;
        }
        if rx.changed().await.is_err() {
            history.push(current.clone());
            break;
        }
        history.push(current.clone());
    }
    history
}
""",
            "reference_solution": """\
use tokio::sync::watch;

/// Observes the current value of `rx` and every subsequent update until a value
/// equal to `target` is seen (inclusive) or the sender is dropped.
pub async fn track_until_target(
    mut rx: watch::Receiver<String>,
    target: &str,
) -> Vec<String> {
    let mut history = Vec::new();
    loop {
        let current = rx.borrow_and_update().clone();
        let done = current == target;
        history.push(current);
        if done || rx.changed().await.is_err() {
            break;
        }
    }
    history
}
""",
            "test_code": """\
use std::time::Duration;
use tokio::sync::watch;
use knurl_task::track_until_target;

#[tokio::test]
async fn test_track_until_target() {
    // Already at target
    let (_tx0, rx0) = watch::channel("ready".to_string());
    assert_eq!(track_until_target(rx0, "ready").await, vec!["ready"]);

    // Progresses through updates to target
    let (tx, rx) = watch::channel("v0".to_string());
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(10)).await;
        tx.send("v1".into()).unwrap();
        tokio::time::sleep(Duration::from_millis(10)).await;
        tx.send("v2".into()).unwrap();
    });
    assert_eq!(track_until_target(rx, "v2").await, vec!["v0", "v1", "v2"]);

    // Sender dropped before target is reached
    let (tx2, rx2) = watch::channel("only".to_string());
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(5)).await;
        drop(tx2);
    });
    assert_eq!(track_until_target(rx2, "never").await, vec!["only"]);
}
""",
        },
        # -----------------------------------------------------------------
        # 015: tokio::time::timeout nested Result<Result<T, E>, Elapsed>
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_015",
            "error_code": "E0308",
            "description": "tokio::time::timeout produces nested Result<Result<T, E>, Elapsed> not flattened",
            "broken_code": """\
use std::future::Future;
use std::time::Duration;

/// Errors returned by `fetch_with_timeout`.
#[derive(Debug, PartialEq, Eq)]
pub enum FetchError {
    TimedOut,
    Failed(String),
}

/// Runs `fut` with a timeout of `limit_ms` milliseconds, converting an elapsed
/// timeout into `FetchError::TimedOut` and an inner `Err(msg)` into `FetchError::Failed(msg)`.
pub async fn fetch_with_timeout<F, T>(fut: F, limit_ms: u64) -> Result<T, FetchError>
where
    F: Future<Output = Result<T, String>>,
{
    tokio::time::timeout(Duration::from_millis(limit_ms), fut)
        .await
        .map_err(|_| FetchError::TimedOut)
}
""",
            "reference_solution": """\
use std::future::Future;
use std::time::Duration;

/// Errors returned by `fetch_with_timeout`.
#[derive(Debug, PartialEq, Eq)]
pub enum FetchError {
    TimedOut,
    Failed(String),
}

/// Runs `fut` with a timeout of `limit_ms` milliseconds, converting an elapsed
/// timeout into `FetchError::TimedOut` and an inner `Err(msg)` into `FetchError::Failed(msg)`.
pub async fn fetch_with_timeout<F, T>(fut: F, limit_ms: u64) -> Result<T, FetchError>
where
    F: Future<Output = Result<T, String>>,
{
    match tokio::time::timeout(Duration::from_millis(limit_ms), fut).await {
        Ok(Ok(val)) => Ok(val),
        Ok(Err(msg)) => Err(FetchError::Failed(msg)),
        Err(_) => Err(FetchError::TimedOut),
    }
}
""",
            "test_code": """\
use std::time::Duration;
use knurl_task::{fetch_with_timeout, FetchError};

#[tokio::test]
async fn test_fetch_with_timeout() {
    let ok = fetch_with_timeout(async { Ok::<_, String>(99) }, 50).await;
    assert_eq!(ok, Ok(99));

    let failed = fetch_with_timeout(async { Err::<i32, _>("boom".into()) }, 50).await;
    assert_eq!(failed, Err(FetchError::Failed("boom".into())));

    let slow = fetch_with_timeout(
        async {
            tokio::time::sleep(Duration::from_millis(80)).await;
            Ok::<_, String>(1)
        },
        5,
    )
    .await;
    assert_eq!(slow, Err(FetchError::TimedOut));
}
""",
        },
        # -----------------------------------------------------------------
        # 016: Semaphore::acquire() vs acquire_owned() moved into tokio::spawn
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_016",
            "error_code": "lifetime_outlives",
            "description": "Borrowed SemaphorePermit from acquire() moved into tokio::spawn instead of acquire_owned()",
            "broken_code": """\
use std::sync::Arc;
use tokio::sync::Semaphore;

/// Runs one spawned task per item, limiting concurrency to at most `max_concurrent`
/// tasks in flight at once, and returns each item multiplied by 10 sorted ascending.
pub async fn run_bounded(items: Vec<u32>, max_concurrent: usize) -> Vec<u32> {
    let sem = Arc::new(Semaphore::new(max_concurrent.max(1)));
    let mut handles = Vec::with_capacity(items.len());
    for item in items {
        let permit = sem.acquire().await.expect("semaphore closed");
        handles.push(tokio::spawn(async move {
            tokio::task::yield_now().await;
            let result = item * 10;
            drop(permit);
            result
        }));
    }
    let mut out = Vec::with_capacity(handles.len());
    for handle in handles {
        out.push(handle.await.expect("bounded worker panicked"));
    }
    out.sort_unstable();
    out
}
""",
            "reference_solution": """\
use std::sync::Arc;
use tokio::sync::Semaphore;

/// Runs one spawned task per item, limiting concurrency to at most `max_concurrent`
/// tasks in flight at once, and returns each item multiplied by 10 sorted ascending.
pub async fn run_bounded(items: Vec<u32>, max_concurrent: usize) -> Vec<u32> {
    let sem = Arc::new(Semaphore::new(max_concurrent.max(1)));
    let mut handles = Vec::with_capacity(items.len());
    for item in items {
        let permit = Arc::clone(&sem)
            .acquire_owned()
            .await
            .expect("semaphore closed");
        handles.push(tokio::spawn(async move {
            tokio::task::yield_now().await;
            let result = item * 10;
            drop(permit);
            result
        }));
    }
    let mut out = Vec::with_capacity(handles.len());
    for handle in handles {
        out.push(handle.await.expect("bounded worker panicked"));
    }
    out.sort_unstable();
    out
}
""",
            "test_code": """\
use knurl_task::run_bounded;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_run_bounded() {
    assert_eq!(run_bounded(vec![4, 1, 3, 2, 5], 2).await, vec![10, 20, 30, 40, 50]);
    assert_eq!(run_bounded(vec![], 2).await, Vec::<u32>::new());
}
""",
        },
        # -----------------------------------------------------------------
        # 017: tokio::try_join! error type mismatch across branches
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_017",
            "error_code": "E0308",
            "description": "tokio::try_join! branches return incompatible error types",
            "broken_code": """\
use std::num::ParseIntError;

/// Configuration parsing errors.
#[derive(Debug, PartialEq, Eq)]
pub enum ConfigError {
    InvalidPort(ParseIntError),
    InvalidHost(String),
}

async fn parse_port(raw: &str) -> Result<u16, ParseIntError> {
    tokio::task::yield_now().await;
    raw.trim().parse::<u16>()
}

async fn validate_host(raw: &str) -> Result<String, &'static str> {
    tokio::task::yield_now().await;
    let host = raw.trim();
    if host.is_empty() || host.contains(' ') {
        Err("host must be non-empty without spaces")
    } else {
        Ok(host.to_owned())
    }
}

/// Concurrently parses `raw_port` and validates `raw_host`, returning `(host, port)`.
pub async fn parse_endpoint(
    raw_host: &str,
    raw_port: &str,
) -> Result<(String, u16), ConfigError> {
    let (port, host) = tokio::try_join!(parse_port(raw_port), validate_host(raw_host))?;
    Ok((host, port))
}
""",
            "reference_solution": """\
use std::num::ParseIntError;

/// Configuration parsing errors.
#[derive(Debug, PartialEq, Eq)]
pub enum ConfigError {
    InvalidPort(ParseIntError),
    InvalidHost(String),
}

async fn parse_port(raw: &str) -> Result<u16, ParseIntError> {
    tokio::task::yield_now().await;
    raw.trim().parse::<u16>()
}

async fn validate_host(raw: &str) -> Result<String, &'static str> {
    tokio::task::yield_now().await;
    let host = raw.trim();
    if host.is_empty() || host.contains(' ') {
        Err("host must be non-empty without spaces")
    } else {
        Ok(host.to_owned())
    }
}

/// Concurrently parses `raw_port` and validates `raw_host`, returning `(host, port)`.
pub async fn parse_endpoint(
    raw_host: &str,
    raw_port: &str,
) -> Result<(String, u16), ConfigError> {
    let port_fut = async { parse_port(raw_port).await.map_err(ConfigError::InvalidPort) };
    let host_fut = async {
        validate_host(raw_host)
            .await
            .map_err(|e| ConfigError::InvalidHost(e.to_owned()))
    };
    let (port, host) = tokio::try_join!(port_fut, host_fut)?;
    Ok((host, port))
}
""",
            "test_code": """\
use knurl_task::{parse_endpoint, ConfigError};

#[tokio::test]
async fn test_parse_endpoint() {
    assert_eq!(
        parse_endpoint(" localhost ", " 8080 ").await,
        Ok(("localhost".into(), 8080))
    );
    assert!(matches!(
        parse_endpoint("localhost", "abc").await,
        Err(ConfigError::InvalidPort(_))
    ));
    assert!(matches!(
        parse_endpoint("bad host", "8080").await,
        Err(ConfigError::InvalidHost(_))
    ));
}
""",
        },
        # -----------------------------------------------------------------
        # 018: tokio::join! simultaneous &self and &mut self borrow conflict
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_018",
            "error_code": "E0502",
            "description": "tokio::join! borrows &self and &mut self concurrently on the same struct",
            "broken_code": """\
/// Holds numeric samples and a mutable label.
pub struct MetricsService {
    values: Vec<i64>,
    label: String,
}

impl MetricsService {
    /// Creates a new `MetricsService`.
    pub fn new(label: impl Into<String>, values: Vec<i64>) -> Self {
        Self {
            values,
            label: label.into(),
        }
    }

    /// Computes the sum of `values` while appending `suffix` to `label`
    /// (separated by `"-"`), returning `(sum, updated_label)`.
    pub async fn summarize_and_tag(&mut self, suffix: &str) -> (i64, String) {
        tokio::join!(self.compute_sum(), self.append_label(suffix))
    }

    async fn compute_sum(&self) -> i64 {
        tokio::task::yield_now().await;
        self.values.iter().sum()
    }

    async fn append_label(&mut self, suffix: &str) -> String {
        tokio::task::yield_now().await;
        self.label.push('-');
        self.label.push_str(suffix);
        self.label.clone()
    }
}
""",
            "reference_solution": """\
/// Holds numeric samples and a mutable label.
pub struct MetricsService {
    values: Vec<i64>,
    label: String,
}

impl MetricsService {
    /// Creates a new `MetricsService`.
    pub fn new(label: impl Into<String>, values: Vec<i64>) -> Self {
        Self {
            values,
            label: label.into(),
        }
    }

    /// Computes the sum of `values` while appending `suffix` to `label`
    /// (separated by `"-"`), returning `(sum, updated_label)`.
    pub async fn summarize_and_tag(&mut self, suffix: &str) -> (i64, String) {
        let values = &self.values;
        let label = &mut self.label;
        let sum_fut = async move {
            tokio::task::yield_now().await;
            values.iter().sum()
        };
        let label_fut = async move {
            tokio::task::yield_now().await;
            label.push('-');
            label.push_str(suffix);
            label.clone()
        };
        tokio::join!(sum_fut, label_fut)
    }
}
""",
            "test_code": """\
use knurl_task::MetricsService;

#[tokio::test]
async fn test_metrics_service() {
    let mut svc = MetricsService::new("cpu", vec![10, 25, -5]);
    assert_eq!(svc.summarize_and_tag("v1").await, (30, "cpu-v1".into()));
    assert_eq!(svc.summarize_and_tag("v2").await, (30, "cpu-v1-v2".into()));
}
""",
        },
        # -----------------------------------------------------------------
        # 019: tokio::sync::Notify moved into producer instead of Arc<Notify>
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_019",
            "error_code": "E0382",
            "description": "tokio::sync::Notify moved into producer task without sharing via Arc",
            "broken_code": """\
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::{Mutex, Notify};

/// Spawns a producer that pushes `items` into a shared queue (notifying after each push)
/// and a consumer that drains all items in FIFO order once notified.
pub async fn relay_via_notify(items: Vec<u32>) -> Vec<u32> {
    let queue = Arc::new(Mutex::new(VecDeque::new()));
    let done = Arc::new(AtomicBool::new(false));
    let notify = Notify::new();

    let q_prod = Arc::clone(&queue);
    let d_prod = Arc::clone(&done);
    let producer = tokio::spawn(async move {
        for item in items {
            q_prod.lock().await.push_back(item);
            notify.notify_one();
            tokio::task::yield_now().await;
        }
        d_prod.store(true, Ordering::Release);
        notify.notify_one();
    });

    let q_cons = Arc::clone(&queue);
    let d_cons = Arc::clone(&done);
    let consumer = tokio::spawn(async move {
        let mut received = Vec::new();
        loop {
            while let Some(v) = q_cons.lock().await.pop_front() {
                received.push(v);
            }
            if d_cons.load(Ordering::Acquire) {
                while let Some(v) = q_cons.lock().await.pop_front() {
                    received.push(v);
                }
                break;
            }
            notify.notified().await;
        }
        received
    });

    producer.await.expect("producer panicked");
    consumer.await.expect("consumer panicked")
}
""",
            "reference_solution": """\
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::{Mutex, Notify};

/// Spawns a producer that pushes `items` into a shared queue (notifying after each push)
/// and a consumer that drains all items in FIFO order once notified.
pub async fn relay_via_notify(items: Vec<u32>) -> Vec<u32> {
    let queue = Arc::new(Mutex::new(VecDeque::new()));
    let done = Arc::new(AtomicBool::new(false));
    let notify = Arc::new(Notify::new());

    let q_prod = Arc::clone(&queue);
    let d_prod = Arc::clone(&done);
    let n_prod = Arc::clone(&notify);
    let producer = tokio::spawn(async move {
        for item in items {
            q_prod.lock().await.push_back(item);
            n_prod.notify_one();
            tokio::task::yield_now().await;
        }
        d_prod.store(true, Ordering::Release);
        n_prod.notify_one();
    });

    let q_cons = Arc::clone(&queue);
    let d_cons = Arc::clone(&done);
    let n_cons = Arc::clone(&notify);
    let consumer = tokio::spawn(async move {
        let mut received = Vec::new();
        loop {
            while let Some(v) = q_cons.lock().await.pop_front() {
                received.push(v);
            }
            if d_cons.load(Ordering::Acquire) {
                while let Some(v) = q_cons.lock().await.pop_front() {
                    received.push(v);
                }
                break;
            }
            n_cons.notified().await;
        }
        received
    });

    producer.await.expect("producer panicked");
    consumer.await.expect("consumer panicked")
}
""",
            "test_code": """\
use knurl_task::relay_via_notify;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_relay_via_notify() {
    assert_eq!(relay_via_notify(vec![1, 2, 3, 4, 5]).await, vec![1, 2, 3, 4, 5]);
    assert_eq!(relay_via_notify(vec![]).await, Vec::<u32>::new());
}
""",
        },
        # -----------------------------------------------------------------
        # 020: tokio::sync::Barrier moved inside spawn loop without Arc
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_020",
            "error_code": "E0382",
            "description": "tokio::sync::Barrier moved into loop spawn instead of shared via Arc",
            "broken_code": """\
use std::sync::Arc;
use tokio::sync::{Barrier, Mutex};

/// Spawns one task per value in `values`. Each task adds its value to a shared
/// total, waits at a `Barrier` until all tasks have finished phase 1, and then
/// reads the finalized total. Returns `(final_total, leader_count)` where
/// `leader_count` is `1` for non-empty input and `0` for empty input.
pub async fn two_phase_sum(values: Vec<i64>) -> (i64, usize) {
    if values.is_empty() {
        return (0, 0);
    }
    let total = Arc::new(Mutex::new(0i64));
    let barrier = Barrier::new(values.len());
    let mut handles = Vec::with_capacity(values.len());

    for v in values {
        let total_clone = Arc::clone(&total);
        handles.push(tokio::spawn(async move {
            {
                let mut guard = total_clone.lock().await;
                *guard += v;
            }
            let wait_res = barrier.wait().await;
            let observed = *total_clone.lock().await;
            (observed, usize::from(wait_res.is_leader()))
        }));
    }

    let mut final_total = 0;
    let mut leaders = 0;
    for handle in handles {
        let (observed, is_leader) = handle.await.expect("barrier task panicked");
        final_total = observed;
        leaders += is_leader;
    }
    (final_total, leaders)
}
""",
            "reference_solution": """\
use std::sync::Arc;
use tokio::sync::{Barrier, Mutex};

/// Spawns one task per value in `values`. Each task adds its value to a shared
/// total, waits at a `Barrier` until all tasks have finished phase 1, and then
/// reads the finalized total. Returns `(final_total, leader_count)` where
/// `leader_count` is `1` for non-empty input and `0` for empty input.
pub async fn two_phase_sum(values: Vec<i64>) -> (i64, usize) {
    if values.is_empty() {
        return (0, 0);
    }
    let total = Arc::new(Mutex::new(0i64));
    let barrier = Arc::new(Barrier::new(values.len()));
    let mut handles = Vec::with_capacity(values.len());

    for v in values {
        let total_clone = Arc::clone(&total);
        let barrier_clone = Arc::clone(&barrier);
        handles.push(tokio::spawn(async move {
            {
                let mut guard = total_clone.lock().await;
                *guard += v;
            }
            let wait_res = barrier_clone.wait().await;
            let observed = *total_clone.lock().await;
            (observed, usize::from(wait_res.is_leader()))
        }));
    }

    let mut final_total = 0;
    let mut leaders = 0;
    for handle in handles {
        let (observed, is_leader) = handle.await.expect("barrier task panicked");
        final_total = observed;
        leaders += is_leader;
    }
    (final_total, leaders)
}
""",
            "test_code": """\
use knurl_task::two_phase_sum;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_two_phase_sum() {
    assert_eq!(two_phase_sum(vec![10, 20, 30, -5]).await, (55, 1));
    assert_eq!(two_phase_sum(vec![]).await, (0, 0));
}
""",
        },
        # -----------------------------------------------------------------
        # 021: Async state-machine method holding immutable borrow across &mut self .await
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_021",
            "error_code": "E0502",
            "description": "Immutable borrow of self.items held across &mut self async step",
            "broken_code": """\
/// An async FIFO processor that tracks how many items have been processed.
pub struct AsyncQueue {
    items: Vec<String>,
    processed: usize,
}

impl AsyncQueue {
    /// Creates a queue preloaded with `items`.
    pub fn new(items: Vec<String>) -> Self {
        Self {
            items,
            processed: 0,
        }
    }

    /// Removes and processes the front item, formatting it as `"{len}:{UPPER}"`
    /// and incrementing the processed count. Returns `None` if empty.
    pub async fn process_next(&mut self) -> Option<String> {
        let first = self.items.first()?;
        let upper = first.to_uppercase();
        self.record_step().await;
        let formatted = format!("{}:{upper}", first.len());
        self.items.remove(0);
        Some(formatted)
    }

    /// Returns the number of processed items.
    pub fn processed_count(&self) -> usize {
        self.processed
    }

    async fn record_step(&mut self) {
        tokio::task::yield_now().await;
        self.processed += 1;
    }
}
""",
            "reference_solution": """\
/// An async FIFO processor that tracks how many items have been processed.
pub struct AsyncQueue {
    items: Vec<String>,
    processed: usize,
}

impl AsyncQueue {
    /// Creates a queue preloaded with `items`.
    pub fn new(items: Vec<String>) -> Self {
        Self {
            items,
            processed: 0,
        }
    }

    /// Removes and processes the front item, formatting it as `"{len}:{UPPER}"`
    /// and incrementing the processed count. Returns `None` if empty.
    pub async fn process_next(&mut self) -> Option<String> {
        let (len, upper) = {
            let first = self.items.first()?;
            (first.len(), first.to_uppercase())
        };
        self.record_step().await;
        self.items.remove(0);
        Some(format!("{len}:{upper}"))
    }

    /// Returns the number of processed items.
    pub fn processed_count(&self) -> usize {
        self.processed
    }

    async fn record_step(&mut self) {
        tokio::task::yield_now().await;
        self.processed += 1;
    }
}
""",
            "test_code": """\
use knurl_task::AsyncQueue;

#[tokio::test]
async fn test_async_queue() {
    let mut q = AsyncQueue::new(vec!["hi".into(), "tokio".into()]);
    assert_eq!(q.process_next().await, Some("2:HI".into()));
    assert_eq!(q.process_next().await, Some("5:TOKIO".into()));
    assert_eq!(q.process_next().await, None);
    assert_eq!(q.processed_count(), 2);
}
""",
        },
        # -----------------------------------------------------------------
        # 022: tokio::sync::broadcast::Receiver moved in loop without subscribe()
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_022",
            "error_code": "E0382",
            "description": "broadcast::Receiver moved in loop instead of creating per-task subscriptions",
            "broken_code": """\
use tokio::sync::broadcast;

/// Broadcasts all `messages` to `subscriber_count` concurrent subscriber tasks.
/// Returns one `Vec<String>` of received messages per subscriber.
pub async fn broadcast_and_collect(
    messages: Vec<String>,
    subscriber_count: usize,
) -> Vec<Vec<String>> {
    let capacity = messages.len().max(1);
    let (tx, mut rx) = broadcast::channel(capacity);
    let mut handles = Vec::with_capacity(subscriber_count);

    for _ in 0..subscriber_count {
        handles.push(tokio::spawn(async move {
            let mut received = Vec::new();
            while let Ok(msg) = rx.recv().await {
                received.push(msg);
            }
            received
        }));
    }

    for msg in messages {
        tx.send(msg).ok();
    }
    drop(tx);

    let mut all = Vec::with_capacity(handles.len());
    for handle in handles {
        all.push(handle.await.expect("subscriber panicked"));
    }
    all
}
""",
            "reference_solution": """\
use tokio::sync::broadcast;

/// Broadcasts all `messages` to `subscriber_count` concurrent subscriber tasks.
/// Returns one `Vec<String>` of received messages per subscriber.
pub async fn broadcast_and_collect(
    messages: Vec<String>,
    subscriber_count: usize,
) -> Vec<Vec<String>> {
    let capacity = messages.len().max(1);
    let (tx, _) = broadcast::channel(capacity);
    let mut handles = Vec::with_capacity(subscriber_count);

    for _ in 0..subscriber_count {
        let mut rx = tx.subscribe();
        handles.push(tokio::spawn(async move {
            let mut received = Vec::new();
            while let Ok(msg) = rx.recv().await {
                received.push(msg);
            }
            received
        }));
    }

    for msg in messages {
        tx.send(msg).ok();
    }
    drop(tx);

    let mut all = Vec::with_capacity(handles.len());
    for handle in handles {
        all.push(handle.await.expect("subscriber panicked"));
    }
    all
}
""",
            "test_code": """\
use knurl_task::broadcast_and_collect;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_broadcast_and_collect() {
    let msgs = vec!["alpha".into(), "beta".into(), "gamma".into()];
    let received = broadcast_and_collect(msgs.clone(), 3).await;
    assert_eq!(received.len(), 3);
    for sub in received {
        assert_eq!(sub, msgs);
    }

    assert!(broadcast_and_collect(vec!["x".into()], 0).await.is_empty());
}
""",
        },
        # -----------------------------------------------------------------
        # 023: tokio::sync::Mutex::lock() vs lock_owned() moved into tokio::spawn
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_023",
            "error_code": "lifetime_outlives",
            "description": "Borrowed tokio::sync::MutexGuard moved into tokio::spawn instead of lock_owned()",
            "broken_code": """\
use std::sync::Arc;
use tokio::sync::Mutex;

/// Acquires the mutex lock and spawns a background task that appends `value`
/// and returns the new length of the vector.
pub async fn push_in_background(shared: Arc<Mutex<Vec<u32>>>, value: u32) -> usize {
    let mut guard = shared.lock().await;
    let handle = tokio::spawn(async move {
        tokio::task::yield_now().await;
        guard.push(value);
        guard.len()
    });
    handle.await.expect("background task panicked")
}
""",
            "reference_solution": """\
use std::sync::Arc;
use tokio::sync::Mutex;

/// Acquires the mutex lock and spawns a background task that appends `value`
/// and returns the new length of the vector.
pub async fn push_in_background(shared: Arc<Mutex<Vec<u32>>>, value: u32) -> usize {
    let mut guard = shared.lock_owned().await;
    let handle = tokio::spawn(async move {
        tokio::task::yield_now().await;
        guard.push(value);
        guard.len()
    });
    handle.await.expect("background task panicked")
}
""",
            "test_code": """\
use std::sync::Arc;
use tokio::sync::Mutex;
use knurl_task::push_in_background;

#[tokio::test]
async fn test_push_in_background() {
    let buf = Arc::new(Mutex::new(vec![10]));
    assert_eq!(push_in_background(Arc::clone(&buf), 20).await, 2);
    assert_eq!(push_in_background(Arc::clone(&buf), 30).await, 3);
    assert_eq!(*buf.lock().await, vec![10, 20, 30]);
}
""",
        },
        # -----------------------------------------------------------------
        # 024: Trait returning boxed future borrowing &self and &str missing + 'a
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_024",
            "error_code": "lifetime_outlives",
            "description": "Trait method returning Pin<Box<dyn Future + Send>> missing + 'a lifetime bound",
            "broken_code": """\
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;

/// An asynchronous key-value lookup store.
pub trait AsyncStore: Send + Sync {
    /// Looks up `key` asynchronously, borrowing both `self` and `key`.
    fn get<'a>(
        &'a self,
        key: &'a str,
    ) -> Pin<Box<dyn Future<Output = Option<String>> + Send>>;
}

/// In-memory implementation of `AsyncStore`.
pub struct MemoryStore {
    map: HashMap<String, String>,
}

impl MemoryStore {
    /// Creates a store initialized with `map`.
    pub fn new(map: HashMap<String, String>) -> Self {
        Self { map }
    }
}

impl AsyncStore for MemoryStore {
    fn get<'a>(
        &'a self,
        key: &'a str,
    ) -> Pin<Box<dyn Future<Output = Option<String>> + Send>> {
        Box::pin(async move {
            tokio::task::yield_now().await;
            self.map.get(key).cloned()
        })
    }
}

/// Looks up all `keys` sequentially in `store` and returns the results in order.
pub async fn lookup_many<S: AsyncStore>(store: &S, keys: &[&str]) -> Vec<Option<String>> {
    let mut results = Vec::with_capacity(keys.len());
    for &key in keys {
        results.push(store.get(key).await);
    }
    results
}
""",
            "reference_solution": """\
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;

/// An asynchronous key-value lookup store.
pub trait AsyncStore: Send + Sync {
    /// Looks up `key` asynchronously, borrowing both `self` and `key`.
    fn get<'a>(
        &'a self,
        key: &'a str,
    ) -> Pin<Box<dyn Future<Output = Option<String>> + Send + 'a>>;
}

/// In-memory implementation of `AsyncStore`.
pub struct MemoryStore {
    map: HashMap<String, String>,
}

impl MemoryStore {
    /// Creates a store initialized with `map`.
    pub fn new(map: HashMap<String, String>) -> Self {
        Self { map }
    }
}

impl AsyncStore for MemoryStore {
    fn get<'a>(
        &'a self,
        key: &'a str,
    ) -> Pin<Box<dyn Future<Output = Option<String>> + Send + 'a>> {
        Box::pin(async move {
            tokio::task::yield_now().await;
            self.map.get(key).cloned()
        })
    }
}

/// Looks up all `keys` sequentially in `store` and returns the results in order.
pub async fn lookup_many<S: AsyncStore>(store: &S, keys: &[&str]) -> Vec<Option<String>> {
    let mut results = Vec::with_capacity(keys.len());
    for &key in keys {
        results.push(store.get(key).await);
    }
    results
}
""",
            "test_code": """\
use std::collections::HashMap;
use knurl_task::{lookup_many, MemoryStore};

#[tokio::test]
async fn test_async_store() {
    let store = MemoryStore::new(HashMap::from([
        ("a".into(), "alpha".into()),
        ("b".into(), "beta".into()),
    ]));
    let got = lookup_many(&store, &["a", "missing", "b"]).await;
    assert_eq!(got, vec![Some("alpha".into()), None, Some("beta".into())]);
}
""",
        },
        # -----------------------------------------------------------------
        # 025: tokio::sync::OnceCell::get_or_try_init with non-async closure
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_025",
            "error_code": "E0277",
            "description": "OnceCell::get_or_try_init passed a synchronous closure instead of an async future",
            "broken_code": """\
use tokio::sync::OnceCell;

/// Lazily normalizes and caches a raw configuration string once.
pub struct LazyConfig {
    cell: OnceCell<String>,
    raw: String,
}

impl LazyConfig {
    /// Creates a new `LazyConfig` from a raw string.
    pub fn new(raw: impl Into<String>) -> Self {
        Self {
            cell: OnceCell::new(),
            raw: raw.into(),
        }
    }

    /// Initializes the cached value (trimmed and uppercased) on first call,
    /// returning an error if the trimmed input is empty.
    pub async fn load(&self) -> Result<&str, String> {
        self.cell
            .get_or_try_init(|| {
                let trimmed = self.raw.trim();
                if trimmed.is_empty() {
                    Err("empty configuration".to_string())
                } else {
                    Ok(trimmed.to_uppercase())
                }
            })
            .await
            .map(String::as_str)
    }
}
""",
            "reference_solution": """\
use tokio::sync::OnceCell;

/// Lazily normalizes and caches a raw configuration string once.
pub struct LazyConfig {
    cell: OnceCell<String>,
    raw: String,
}

impl LazyConfig {
    /// Creates a new `LazyConfig` from a raw string.
    pub fn new(raw: impl Into<String>) -> Self {
        Self {
            cell: OnceCell::new(),
            raw: raw.into(),
        }
    }

    /// Initializes the cached value (trimmed and uppercased) on first call,
    /// returning an error if the trimmed input is empty.
    pub async fn load(&self) -> Result<&str, String> {
        self.cell
            .get_or_try_init(|| async {
                tokio::task::yield_now().await;
                let trimmed = self.raw.trim();
                if trimmed.is_empty() {
                    Err("empty configuration".to_string())
                } else {
                    Ok(trimmed.to_uppercase())
                }
            })
            .await
            .map(String::as_str)
    }
}
""",
            "test_code": """\
use knurl_task::LazyConfig;

#[tokio::test]
async fn test_lazy_config() {
    let cfg = LazyConfig::new("  prod-us-east  ");
    assert_eq!(cfg.load().await, Ok("PROD-US-EAST"));
    assert_eq!(cfg.load().await, Ok("PROD-US-EAST"));

    let empty = LazyConfig::new("   ");
    assert!(empty.load().await.is_err());
}
""",
        },
        # -----------------------------------------------------------------
        # 026: RefCell::borrow_mut() (RefMut) held across .await in tokio::spawn
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_026",
            "error_code": "send_across_await",
            "description": "Local RefCell RefMut guard held across .await inside tokio::spawn (!Send)",
            "broken_code": """\
use std::cell::RefCell;

/// Spawns a task that tags each record with its 1-based sequence number
/// formatted as `"{seq}:{record}"`.
pub async fn number_records(records: Vec<String>) -> Vec<String> {
    let handle = tokio::spawn(async move {
        let counter = RefCell::new(0usize);
        let mut out = Vec::with_capacity(records.len());
        for record in records {
            let mut seq = counter.borrow_mut();
            *seq += 1;
            tokio::task::yield_now().await;
            out.push(format!("{}:{record}", *seq));
        }
        out
    });
    handle.await.expect("numbering task panicked")
}
""",
            "reference_solution": """\
/// Spawns a task that tags each record with its 1-based sequence number
/// formatted as `"{seq}:{record}"`.
pub async fn number_records(records: Vec<String>) -> Vec<String> {
    let handle = tokio::spawn(async move {
        let mut seq = 0usize;
        let mut out = Vec::with_capacity(records.len());
        for record in records {
            seq += 1;
            tokio::task::yield_now().await;
            out.push(format!("{seq}:{record}"));
        }
        out
    });
    handle.await.expect("numbering task panicked")
}
""",
            "test_code": """\
use knurl_task::number_records;

#[tokio::test]
async fn test_number_records() {
    let got = number_records(vec!["first".into(), "second".into(), "third".into()]).await;
    assert_eq!(got, vec!["1:first", "2:second", "3:third"]);
    assert!(number_records(vec![]).await.is_empty());
}
""",
        },
        # -----------------------------------------------------------------
        # 027: mpsc::Sender::reserve() vs reserve_owned() into tokio::spawn
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_027",
            "error_code": "lifetime_outlives",
            "description": "Borrowed mpsc::Permit from reserve() moved into spawned task instead of reserve_owned()",
            "broken_code": """\
use tokio::sync::mpsc;

/// Enforces backpressure by reserving a channel slot before spawning each worker
/// task that uppercases an item and sends it. Returns all uppercased items sorted.
pub async fn dispatch_with_backpressure(
    items: Vec<String>,
    capacity: usize,
) -> Vec<String> {
    let (tx, mut rx) = mpsc::channel(capacity.max(1));
    let producer = tokio::spawn(async move {
        for item in items {
            let permit = tx.reserve().await.expect("channel closed");
            tokio::spawn(async move {
                tokio::task::yield_now().await;
                permit.send(item.to_uppercase());
            });
        }
    });

    let mut out = Vec::new();
    while let Some(val) = rx.recv().await {
        out.push(val);
    }
    producer.await.expect("producer task panicked");
    out.sort();
    out
}
""",
            "reference_solution": """\
use tokio::sync::mpsc;

/// Enforces backpressure by reserving a channel slot before spawning each worker
/// task that uppercases an item and sends it. Returns all uppercased items sorted.
pub async fn dispatch_with_backpressure(
    items: Vec<String>,
    capacity: usize,
) -> Vec<String> {
    let (tx, mut rx) = mpsc::channel(capacity.max(1));
    let producer = tokio::spawn(async move {
        for item in items {
            let permit = tx.clone().reserve_owned().await.expect("channel closed");
            tokio::spawn(async move {
                tokio::task::yield_now().await;
                drop(permit.send(item.to_uppercase()));
            });
        }
    });

    let mut out = Vec::new();
    while let Some(val) = rx.recv().await {
        out.push(val);
    }
    producer.await.expect("producer task panicked");
    out.sort();
    out
}
""",
            "test_code": """\
use knurl_task::dispatch_with_backpressure;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_dispatch_with_backpressure() {
    let items = vec!["delta".into(), "alpha".into(), "charlie".into(), "bravo".into()];
    let got = dispatch_with_backpressure(items, 1).await;
    assert_eq!(got, vec!["ALPHA", "BRAVO", "CHARLIE", "DELTA"]);
    assert!(dispatch_with_backpressure(vec![], 2).await.is_empty());
}
""",
        },
        # -----------------------------------------------------------------
        # 028: tokio::task::spawn_blocking capturing borrowed &[i64] slice
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_028",
            "error_code": "lifetime_outlives",
            "description": "Borrowed slice chunk captured by 'static tokio::task::spawn_blocking closure",
            "broken_code": """\
/// Splits `data` into chunks of size `chunk_size` (minimum 1), sums each chunk
/// on Tokio's blocking thread pool, and returns the chunk sums in original order.
pub async fn parallel_chunk_sums(data: &[i64], chunk_size: usize) -> Vec<i64> {
    let size = chunk_size.max(1);
    let mut handles = Vec::new();
    for chunk in data.chunks(size) {
        handles.push(tokio::task::spawn_blocking(move || {
            chunk.iter().sum::<i64>()
        }));
    }
    let mut sums = Vec::with_capacity(handles.len());
    for handle in handles {
        sums.push(handle.await.expect("blocking task panicked"));
    }
    sums
}
""",
            "reference_solution": """\
/// Splits `data` into chunks of size `chunk_size` (minimum 1), sums each chunk
/// on Tokio's blocking thread pool, and returns the chunk sums in original order.
pub async fn parallel_chunk_sums(data: &[i64], chunk_size: usize) -> Vec<i64> {
    let size = chunk_size.max(1);
    let mut handles = Vec::new();
    for chunk in data.chunks(size) {
        let owned = chunk.to_vec();
        handles.push(tokio::task::spawn_blocking(move || {
            owned.into_iter().sum::<i64>()
        }));
    }
    let mut sums = Vec::with_capacity(handles.len());
    for handle in handles {
        sums.push(handle.await.expect("blocking task panicked"));
    }
    sums
}
""",
            "test_code": """\
use knurl_task::parallel_chunk_sums;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_parallel_chunk_sums() {
    assert_eq!(parallel_chunk_sums(&[1, 2, 3, 4, 5], 2).await, vec![3, 7, 5]);
    assert_eq!(parallel_chunk_sums(&[], 3).await, Vec::<i64>::new());
}
""",
        },
        # -----------------------------------------------------------------
        # 029: Generic tokio::spawn wrapper missing Send + 'static bounds
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_029",
            "error_code": "send_static_bounds",
            "description": "Generic concurrent map missing Send + 'static bounds on T, U, F, and Fut",
            "broken_code": """\
use std::future::Future;

/// Applies async function `f` to every item concurrently on spawned Tokio tasks,
/// preserving the original input order in the returned vector.
pub async fn map_concurrent<T, U, F, Fut>(items: Vec<T>, f: F) -> Vec<U>
where
    F: Fn(T) -> Fut + Clone,
    Fut: Future<Output = U>,
{
    let mut handles = Vec::with_capacity(items.len());
    for item in items {
        let f_clone = f.clone();
        handles.push(tokio::spawn(async move { f_clone(item).await }));
    }
    let mut out = Vec::with_capacity(handles.len());
    for handle in handles {
        out.push(handle.await.expect("map worker panicked"));
    }
    out
}
""",
            "reference_solution": """\
use std::future::Future;

/// Applies async function `f` to every item concurrently on spawned Tokio tasks,
/// preserving the original input order in the returned vector.
pub async fn map_concurrent<T, U, F, Fut>(items: Vec<T>, f: F) -> Vec<U>
where
    T: Send + 'static,
    U: Send + 'static,
    F: Fn(T) -> Fut + Clone + Send + 'static,
    Fut: Future<Output = U> + Send + 'static,
{
    let mut handles = Vec::with_capacity(items.len());
    for item in items {
        let f_clone = f.clone();
        handles.push(tokio::spawn(async move { f_clone(item).await }));
    }
    let mut out = Vec::with_capacity(handles.len());
    for handle in handles {
        out.push(handle.await.expect("map worker panicked"));
    }
    out
}
""",
            "test_code": """\
use knurl_task::map_concurrent;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_map_concurrent() {
    let out = map_concurrent(vec![2, 4, 6], |n| async move {
        tokio::task::yield_now().await;
        format!("val={}", n * 3)
    })
    .await;
    assert_eq!(out, vec!["val=6", "val=12", "val=18"]);
}
""",
        },
        # -----------------------------------------------------------------
        # 030: Returning impl Future + Send + 'static capturing borrowed &str
        # -----------------------------------------------------------------
        {
            "task_id": "rust_tokio_030",
            "error_code": "lifetime_outlives",
            "description": "Returned impl Future + Send + 'static captures borrowed &str inside async move",
            "broken_code": """\
use std::future::Future;
use std::time::Duration;

/// Returns a `'static + Send` future that waits `delay_ms` milliseconds
/// and resolves to `msg` converted to uppercase, suitable for passing
/// directly to `tokio::spawn`.
pub fn delayed_upper(
    msg: &str,
    delay_ms: u64,
) -> impl Future<Output = String> + Send + 'static {
    async move {
        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
        msg.to_uppercase()
    }
}
""",
            "reference_solution": """\
use std::future::Future;
use std::time::Duration;

/// Returns a `'static + Send` future that waits `delay_ms` milliseconds
/// and resolves to `msg` converted to uppercase, suitable for passing
/// directly to `tokio::spawn`.
pub fn delayed_upper(
    msg: &str,
    delay_ms: u64,
) -> impl Future<Output = String> + Send + 'static {
    let owned = msg.to_owned();
    async move {
        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
        owned.to_uppercase()
    }
}
""",
            "test_code": """\
use knurl_task::delayed_upper;

#[tokio::test]
async fn test_delayed_upper_spawnable() {
    let local = String::from("hello tokio");
    let fut = delayed_upper(&local, 2);
    drop(local);
    let handle = tokio::spawn(fut);
    assert_eq!(handle.await.unwrap(), "HELLO TOKIO");
}
""",
        },
    ]

    return [
        RustTask(
            task_id=s["task_id"],
            category="tokio_async",
            error_code=s["error_code"],
            description=s["description"],
            cargo_toml=TOKIO_CARGO_TOML,
            broken_code=s["broken_code"],
            test_code=s["test_code"],
            reference_solution=s["reference_solution"],
            source="synthetic_hard_v2",
            license="Apache-2.0",
        )
        for s in specs
    ]
