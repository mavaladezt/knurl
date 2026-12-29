"""25 hard crate-ecosystem Rust repair tasks (serde/serde_json, thiserror/anyhow, itertools).

Exports `build_crates_tasks() -> list[RustTask]` for Knurl eval v2.
"""

from __future__ import annotations

from data.cargo_templates import (
    COMMON_CARGO_TOML,
    ERRORS_CARGO_TOML,
    ITERTOOLS_CARGO_TOML,
    SERDE_CARGO_TOML,
)
from verifier.rust_sandbox import RustTask


def build_crates_tasks() -> list[RustTask]:
    """Return 25 hard crate-ecosystem Rust repair tasks (`rust_crate_001`..`rust_crate_025`)."""
    specs: list[dict[str, str]] = [
        # =====================================================================
        # SERDE / SERDE_JSON (10 tasks: rust_crate_001 .. rust_crate_010)
        # =====================================================================
        {
            "task_id": "rust_crate_001",
            "category": "serde_error_crates",
            "error_code": "E0597",
            "cargo_toml": SERDE_CARGO_TOML,
            "description": "Generic JSON parser missing DeserializeOwned when deserializing from a local String",
            "broken_code": """\
use serde::Deserialize;

/// Strips leading/trailing whitespace and an optional UTF-8 BOM from `raw`,
/// then deserializes the normalized JSON payload into `T`.
pub fn parse_normalized_json<'de, T: Deserialize<'de>>(
    raw: &str,
) -> Result<T, serde_json::Error> {
    let normalized = raw.trim_start_matches('\\u{feff}').trim().to_string();
    serde_json::from_str(&normalized)
}
""",
            "reference_solution": """\
use serde::de::DeserializeOwned;

/// Strips leading/trailing whitespace and an optional UTF-8 BOM from `raw`,
/// then deserializes the normalized JSON payload into `T`.
pub fn parse_normalized_json<T: DeserializeOwned>(raw: &str) -> Result<T, serde_json::Error> {
    let normalized = raw.trim_start_matches('\\u{feff}').trim().to_string();
    serde_json::from_str(&normalized)
}
""",
            "test_code": """\
use knurl_task::parse_normalized_json;
use serde::Deserialize;

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Payload {
    id: u32,
    name: String,
}

#[test]
fn test_parse_normalized_json() {
    let raw = "\\u{feff}  {\\"id\\": 7, \\"name\\": \\"alpha\\"}  \\n";
    let parsed: Payload = parse_normalized_json(raw).expect("should parse");
    assert_eq!(
        parsed,
        Payload {
            id: 7,
            name: "alpha".to_string(),
        }
    );

    let nums: Vec<i32> = parse_normalized_json(" [1, 2, 3] ").expect("should parse vec");
    assert_eq!(nums, vec![1, 2, 3]);
    assert!(parse_normalized_json::<Payload>("not json").is_err());
}
""",
        },
        {
            "task_id": "rust_crate_002",
            "category": "serde_error_crates",
            "error_code": "serde_borrow_lifetime",
            "cargo_toml": SERDE_CARGO_TOML,
            "description": "Zero-copy Deserialize struct containing Vec<Span<'a>> missing #[serde(borrow)]",
            "broken_code": """\
use serde::Deserialize;
use std::borrow::Cow;

#[derive(Debug, PartialEq, Eq, Deserialize)]
pub struct Span<'a> {
    pub label: &'a str,
    #[serde(borrow)]
    pub note: Cow<'a, str>,
}

/// Zero-copy trace record whose `spans` borrow directly from the JSON input.
#[derive(Debug, PartialEq, Eq, Deserialize)]
pub struct Trace<'a> {
    pub trace_id: String,
    pub spans: Vec<Span<'a>>,
}

/// Deserializes `input` into a `Trace` borrowing span strings from `input`.
pub fn parse_trace(input: &str) -> Result<Trace<'_>, serde_json::Error> {
    serde_json::from_str(input)
}
""",
            "reference_solution": """\
use serde::Deserialize;
use std::borrow::Cow;

#[derive(Debug, PartialEq, Eq, Deserialize)]
pub struct Span<'a> {
    pub label: &'a str,
    #[serde(borrow)]
    pub note: Cow<'a, str>,
}

/// Zero-copy trace record whose `spans` borrow directly from the JSON input.
#[derive(Debug, PartialEq, Eq, Deserialize)]
pub struct Trace<'a> {
    pub trace_id: String,
    #[serde(borrow)]
    pub spans: Vec<Span<'a>>,
}

/// Deserializes `input` into a `Trace` borrowing span strings from `input`.
pub fn parse_trace(input: &str) -> Result<Trace<'_>, serde_json::Error> {
    serde_json::from_str(input)
}
""",
            "test_code": """\
use knurl_task::parse_trace;
use std::borrow::Cow;

#[test]
fn test_parse_trace_zero_copy() {
    let raw = r#"{"trace_id":"t-42","spans":[{"label":"db","note":"fast"},{"label":"io","note":"line1\\nline2"}]}"#;
    let trace = parse_trace(raw).expect("valid trace json");
    assert_eq!(trace.trace_id, "t-42");
    assert_eq!(trace.spans.len(), 2);
    assert_eq!(trace.spans[0].label, "db");
    assert!(matches!(trace.spans[0].note, Cow::Borrowed("fast")));
    assert_eq!(trace.spans[1].label, "io");
    assert_eq!(trace.spans[1].note.as_ref(), "line1\\nline2");
}
""",
        },
        {
            "task_id": "rust_crate_003",
            "category": "serde_error_crates",
            "error_code": "E0515",
            "cargo_toml": SERDE_CARGO_TOML,
            "description": "Returning &str borrowed from a local serde_json::Value parsed inside a helper",
            "broken_code": """\
use serde_json::Value;

/// Parses `raw_json` and returns the `"author"` string field, defaulting
/// to `"anonymous"` if the field is missing or not a JSON string.
pub fn extract_author(raw_json: &str) -> Result<String, serde_json::Error> {
    let author = parse_author_ref(raw_json)?;
    Ok(author.to_string())
}

fn parse_author_ref(raw_json: &str) -> Result<&str, serde_json::Error> {
    let parsed: Value = serde_json::from_str(raw_json)?;
    let name = parsed
        .get("author")
        .and_then(Value::as_str)
        .unwrap_or("anonymous");
    Ok(name)
}
""",
            "reference_solution": """\
use serde_json::Value;

/// Parses `raw_json` and returns the `"author"` string field, defaulting
/// to `"anonymous"` if the field is missing or not a JSON string.
pub fn extract_author(raw_json: &str) -> Result<String, serde_json::Error> {
    let parsed: Value = serde_json::from_str(raw_json)?;
    let name = parsed
        .get("author")
        .and_then(Value::as_str)
        .unwrap_or("anonymous");
    Ok(name.to_string())
}
""",
            "test_code": """\
use knurl_task::extract_author;

#[test]
fn test_extract_author() {
    assert_eq!(extract_author(r#"{"author":"ada","year":1843}"#).unwrap(), "ada");
    assert_eq!(extract_author(r#"{"title":"notes"}"#).unwrap(), "anonymous");
    assert_eq!(extract_author(r#"{"author":123}"#).unwrap(), "anonymous");
    assert!(extract_author("{invalid").is_err());
}
""",
        },
        {
            "task_id": "rust_crate_004",
            "category": "serde_error_crates",
            "error_code": "E0277",
            "cargo_toml": SERDE_CARGO_TOML,
            "description": "#[serde(default)] missing Default impl on nested struct and wrong default fn arity",
            "broken_code": """\
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetryPolicy {
    pub max_attempts: u32,
    pub backoff_ms: u64,
}

/// Service configuration deserialized from JSON:
/// - missing `retry` defaults to `RetryPolicy { max_attempts: 3, backoff_ms: 250 }`
/// - missing `timeout_ms` defaults to `5000`
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceConfig {
    pub endpoint: String,
    #[serde(default)]
    pub retry: RetryPolicy,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
}

fn default_timeout_ms(multiplier: u64) -> u64 {
    5000 * multiplier
}

/// Parses a JSON object into `ServiceConfig`, applying defaults for omitted fields.
pub fn parse_service_config(raw: &str) -> Result<ServiceConfig, serde_json::Error> {
    serde_json::from_str(raw)
}
""",
            "reference_solution": """\
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetryPolicy {
    pub max_attempts: u32,
    pub backoff_ms: u64,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 3,
            backoff_ms: 250,
        }
    }
}

/// Service configuration deserialized from JSON:
/// - missing `retry` defaults to `RetryPolicy { max_attempts: 3, backoff_ms: 250 }`
/// - missing `timeout_ms` defaults to `5000`
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceConfig {
    pub endpoint: String,
    #[serde(default)]
    pub retry: RetryPolicy,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
}

fn default_timeout_ms() -> u64 {
    5000
}

/// Parses a JSON object into `ServiceConfig`, applying defaults for omitted fields.
pub fn parse_service_config(raw: &str) -> Result<ServiceConfig, serde_json::Error> {
    serde_json::from_str(raw)
}
""",
            "test_code": """\
use knurl_task::{parse_service_config, RetryPolicy, ServiceConfig};

#[test]
fn test_service_config_defaults_and_overrides() {
    let minimal = parse_service_config(r#"{"endpoint":"https://api.example.com"}"#).unwrap();
    assert_eq!(
        minimal,
        ServiceConfig {
            endpoint: "https://api.example.com".to_string(),
            retry: RetryPolicy {
                max_attempts: 3,
                backoff_ms: 250,
            },
            timeout_ms: 5000,
        }
    );

    let full = parse_service_config(
        r#"{"endpoint":"http://localhost","retry":{"max_attempts":5,"backoff_ms":100},"timeout_ms":1200}"#,
    )
    .unwrap();
    assert_eq!(full.retry.max_attempts, 5);
    assert_eq!(full.retry.backoff_ms, 100);
    assert_eq!(full.timeout_ms, 1200);
}
""",
        },
        {
            "task_id": "rust_crate_005",
            "category": "serde_error_crates",
            "error_code": "E0308",
            "cargo_toml": SERDE_CARGO_TOML,
            "description": "Custom #[serde(with = ...)] module with wrong parameter type and Deserializer error type",
            "broken_code": """\
use serde::{Deserialize, Serialize};

/// Article whose `tags` serialize as a single comma-separated JSON string
/// (empty `Vec` serializes as `""` and deserializes back to an empty `Vec`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Article {
    pub title: String,
    #[serde(with = "csv_tags")]
    pub tags: Vec<String>,
}

mod csv_tags {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S>(tags: Vec<String>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&tags.join(","))
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Vec<String>, serde_json::Error>
    where
        D: Deserializer<'de>,
    {
        let joined = String::deserialize(deserializer)?;
        if joined.is_empty() {
            Ok(Vec::new())
        } else {
            Ok(joined.split(',').map(str::to_string).collect())
        }
    }
}

/// Round-trips an `Article` through JSON, returning the serialized string and parsed value.
pub fn roundtrip_article(article: &Article) -> Result<(String, Article), serde_json::Error> {
    let json = serde_json::to_string(article)?;
    let parsed: Article = serde_json::from_str(&json)?;
    Ok((json, parsed))
}
""",
            "reference_solution": """\
use serde::{Deserialize, Serialize};

/// Article whose `tags` serialize as a single comma-separated JSON string
/// (empty `Vec` serializes as `""` and deserializes back to an empty `Vec`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Article {
    pub title: String,
    #[serde(with = "csv_tags")]
    pub tags: Vec<String>,
}

mod csv_tags {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S>(tags: &[String], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&tags.join(","))
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let joined = String::deserialize(deserializer)?;
        if joined.is_empty() {
            Ok(Vec::new())
        } else {
            Ok(joined.split(',').map(str::to_string).collect())
        }
    }
}

/// Round-trips an `Article` through JSON, returning the serialized string and parsed value.
pub fn roundtrip_article(article: &Article) -> Result<(String, Article), serde_json::Error> {
    let json = serde_json::to_string(article)?;
    let parsed: Article = serde_json::from_str(&json)?;
    Ok((json, parsed))
}
""",
            "test_code": """\
use knurl_task::{roundtrip_article, Article};

#[test]
fn test_article_csv_tags_roundtrip() {
    let article = Article {
        title: "Rust Lifetimes".to_string(),
        tags: vec!["rust".to_string(), "serde".to_string(), "types".to_string()],
    };
    let (json, parsed) = roundtrip_article(&article).unwrap();
    assert_eq!(json, r#"{"title":"Rust Lifetimes","tags":"rust,serde,types"}"#);
    assert_eq!(parsed, article);

    let empty = Article {
        title: "Untitled".to_string(),
        tags: Vec::new(),
    };
    let (empty_json, empty_parsed) = roundtrip_article(&empty).unwrap();
    assert_eq!(empty_json, r#"{"title":"Untitled","tags":""}"#);
    assert_eq!(empty_parsed, empty);
}
""",
        },
        {
            "task_id": "rust_crate_006",
            "category": "serde_error_crates",
            "error_code": "E0277",
            "cargo_toml": SERDE_CARGO_TOML,
            "description": "Generic Envelope<K: MessageKind> encoder/decoder missing Serialize and DeserializeOwned bounds on K::Payload",
            "broken_code": """\
use serde::{Deserialize, Serialize};

/// Marker trait mapping a message kind to its wire payload type.
/// Note that implementors `K` are marker types and need not implement `Serialize`/`Deserialize`.
pub trait MessageKind {
    type Payload;
}

/// Generic wire envelope whose body type is `K::Payload`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Envelope<K: MessageKind> {
    pub version: u8,
    pub payload: K::Payload,
}

/// Encodes an `Envelope<K>` as compact JSON.
pub fn encode_envelope<K: MessageKind>(env: &Envelope<K>) -> Result<String, serde_json::Error> {
    serde_json::to_string(env)
}

/// Decodes an `Envelope<K>` from a JSON string.
pub fn decode_envelope<K: MessageKind>(raw: &str) -> Result<Envelope<K>, serde_json::Error> {
    serde_json::from_str(raw)
}
""",
            "reference_solution": """\
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

/// Marker trait mapping a message kind to its wire payload type.
/// Note that implementors `K` are marker types and need not implement `Serialize`/`Deserialize`.
pub trait MessageKind {
    type Payload;
}

/// Generic wire envelope whose body type is `K::Payload`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound(
    serialize = "K::Payload: Serialize",
    deserialize = "K::Payload: Deserialize<'de>"
))]
pub struct Envelope<K: MessageKind> {
    pub version: u8,
    pub payload: K::Payload,
}

/// Encodes an `Envelope<K>` as compact JSON.
pub fn encode_envelope<K>(env: &Envelope<K>) -> Result<String, serde_json::Error>
where
    K: MessageKind,
    K::Payload: Serialize,
{
    serde_json::to_string(env)
}

/// Decodes an `Envelope<K>` from a JSON string.
pub fn decode_envelope<K>(raw: &str) -> Result<Envelope<K>, serde_json::Error>
where
    K: MessageKind,
    K::Payload: DeserializeOwned,
{
    serde_json::from_str(raw)
}
""",
            "test_code": """\
use knurl_task::{decode_envelope, encode_envelope, Envelope, MessageKind};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq)]
struct MetricKind;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct MetricPayload {
    key: String,
    count: u64,
}

impl MessageKind for MetricKind {
    type Payload = MetricPayload;
}

#[test]
fn test_envelope_associated_payload_serde() {
    let env: Envelope<MetricKind> = Envelope {
        version: 2,
        payload: MetricPayload {
            key: "reqs".to_string(),
            count: 99,
        },
    };
    let raw = encode_envelope(&env).unwrap();
    let decoded: Envelope<MetricKind> = decode_envelope(&raw).unwrap();
    assert_eq!(decoded, env);
}
""",
        },
        {
            "task_id": "rust_crate_007",
            "category": "serde_error_crates",
            "error_code": "E0502",
            "cargo_toml": SERDE_CARGO_TOML,
            "description": "Mutating serde_json::Map while iterating over borrowed keys",
            "broken_code": """\
use serde_json::{Map, Value};

/// Renames every key in `map` starting with `prefix` by removing `prefix`
/// (returning `0` without modifying `map` if `prefix` is empty).
/// Returns the number of renamed entries.
pub fn strip_key_prefix(map: &mut Map<String, Value>, prefix: &str) -> usize {
    if prefix.is_empty() {
        return 0;
    }
    let mut renamed = 0;
    for key in map.keys() {
        if let Some(rest) = key.strip_prefix(prefix) {
            let new_key = rest.to_string();
            if let Some(val) = map.remove(key) {
                map.insert(new_key, val);
                renamed += 1;
            }
        }
    }
    renamed
}
""",
            "reference_solution": """\
use serde_json::{Map, Value};

/// Renames every key in `map` starting with `prefix` by removing `prefix`
/// (returning `0` without modifying `map` if `prefix` is empty).
/// Returns the number of renamed entries.
pub fn strip_key_prefix(map: &mut Map<String, Value>, prefix: &str) -> usize {
    if prefix.is_empty() {
        return 0;
    }
    let matching_keys: Vec<String> = map
        .keys()
        .filter(|k| k.starts_with(prefix))
        .cloned()
        .collect();
    let mut renamed = 0;
    for key in matching_keys {
        if let Some(rest) = key.strip_prefix(prefix) {
            let new_key = rest.to_string();
            if let Some(val) = map.remove(&key) {
                map.insert(new_key, val);
                renamed += 1;
            }
        }
    }
    renamed
}
""",
            "test_code": """\
use knurl_task::strip_key_prefix;
use serde_json::{json, Map, Value};

#[test]
fn test_strip_key_prefix() {
    let mut map = Map::new();
    map.insert("tmp_a".to_string(), json!(1));
    map.insert("tmp_b".to_string(), json!("two"));
    map.insert("keep".to_string(), Value::Bool(true));

    assert_eq!(strip_key_prefix(&mut map, ""), 0);
    assert_eq!(strip_key_prefix(&mut map, "tmp_"), 2);
    assert_eq!(map.get("a"), Some(&json!(1)));
    assert_eq!(map.get("b"), Some(&json!("two")));
    assert_eq!(map.get("keep"), Some(&Value::Bool(true)));
    assert!(!map.contains_key("tmp_a"));
    assert!(!map.contains_key("tmp_b"));
}
""",
        },
        {
            "task_id": "rust_crate_008",
            "category": "serde_error_crates",
            "error_code": "E0277",
            "cargo_toml": SERDE_CARGO_TOML,
            "description": "Generic slice serialization functions missing Serialize trait bounds",
            "broken_code": """\
use serde::Serialize;

/// Serializes each element of `items` as a compact JSON line joined with `'\\n'`.
pub fn to_ndjson<T>(items: &[T]) -> Result<String, serde_json::Error> {
    let mut lines = Vec::with_capacity(items.len());
    for item in items {
        lines.push(serde_json::to_string(item)?);
    }
    Ok(lines.join("\\n"))
}

/// Serializes a slice of `(key, value)` pairs as a JSON array of 2-element arrays.
pub fn pairs_to_json_array<K, V>(pairs: &[(K, V)]) -> Result<String, serde_json::Error>
where
    K: Serialize,
{
    serde_json::to_string(pairs)
}
""",
            "reference_solution": """\
use serde::Serialize;

/// Serializes each element of `items` as a compact JSON line joined with `'\\n'`.
pub fn to_ndjson<T: Serialize>(items: &[T]) -> Result<String, serde_json::Error> {
    let mut lines = Vec::with_capacity(items.len());
    for item in items {
        lines.push(serde_json::to_string(item)?);
    }
    Ok(lines.join("\\n"))
}

/// Serializes a slice of `(key, value)` pairs as a JSON array of 2-element arrays.
pub fn pairs_to_json_array<K, V>(pairs: &[(K, V)]) -> Result<String, serde_json::Error>
where
    K: Serialize,
    V: Serialize,
{
    serde_json::to_string(pairs)
}
""",
            "test_code": """\
use knurl_task::{pairs_to_json_array, to_ndjson};
use serde::Serialize;

#[derive(Serialize)]
struct Point {
    x: i32,
    y: i32,
}

#[test]
fn test_slice_serialization() {
    let pts = [Point { x: 1, y: 2 }, Point { x: 3, y: 4 }];
    assert_eq!(
        to_ndjson(&pts).unwrap(),
        "{\\"x\\":1,\\"y\\":2}\\n{\\"x\\":3,\\"y\\":4}"
    );
    assert_eq!(to_ndjson::<i32>(&[]).unwrap(), "");

    let pairs = [("k1", 10u32), ("k2", 20u32)];
    assert_eq!(
        pairs_to_json_array(&pairs).unwrap(),
        r#"[["k1",10],["k2",20]]"#
    );
}
""",
        },
        {
            "task_id": "rust_crate_009",
            "category": "serde_error_crates",
            "error_code": "E0515",
            "cargo_toml": SERDE_CARGO_TOML,
            "description": "Conflated lifetime &'a BorrowedDoc<'a> prevents returning a borrowed &'a str slice",
            "broken_code": """\
use serde::Deserialize;

#[derive(Debug, PartialEq, Eq, Deserialize)]
pub struct BorrowedDoc<'a> {
    pub title: &'a str,
    pub sections: Vec<&'a str>,
}

/// Deserializes `raw_json` into a zero-copy `BorrowedDoc` and returns the
/// longest section slice borrowing directly from `raw_json` (falling back to
/// `title` when `sections` is empty).
pub fn longest_section<'a>(raw_json: &'a str) -> Result<&'a str, serde_json::Error> {
    let doc: BorrowedDoc<'a> = serde_json::from_str(raw_json)?;
    Ok(pick_longest(&doc))
}

fn pick_longest<'a>(doc: &'a BorrowedDoc<'a>) -> &'a str {
    doc.sections
        .iter()
        .copied()
        .max_by_key(|s| s.len())
        .unwrap_or(doc.title)
}
""",
            "reference_solution": """\
use serde::Deserialize;

#[derive(Debug, PartialEq, Eq, Deserialize)]
pub struct BorrowedDoc<'a> {
    pub title: &'a str,
    pub sections: Vec<&'a str>,
}

/// Deserializes `raw_json` into a zero-copy `BorrowedDoc` and returns the
/// longest section slice borrowing directly from `raw_json` (falling back to
/// `title` when `sections` is empty).
pub fn longest_section(raw_json: &str) -> Result<&str, serde_json::Error> {
    let doc: BorrowedDoc<'_> = serde_json::from_str(raw_json)?;
    Ok(pick_longest(&doc))
}

fn pick_longest<'a>(doc: &BorrowedDoc<'a>) -> &'a str {
    doc.sections
        .iter()
        .copied()
        .max_by_key(|s| s.len())
        .unwrap_or(doc.title)
}
""",
            "test_code": """\
use knurl_task::longest_section;

#[test]
fn test_longest_section() {
    let json = r#"{"title":"intro","sections":["a","longest_part","mid"]}"#;
    assert_eq!(longest_section(json).unwrap(), "longest_part");

    let empty_sections = r#"{"title":"fallback_title","sections":[]}"#;
    assert_eq!(longest_section(empty_sections).unwrap(), "fallback_title");
}
""",
        },
        {
            "task_id": "rust_crate_010",
            "category": "serde_error_crates",
            "error_code": "E0507",
            "cargo_toml": SERDE_CARGO_TOML,
            "description": "Moving serde_json::Value out of shared reference while decoding internally tagged enum",
            "broken_code": """\
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Internally tagged command enum using `"kind"` as its discriminator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Command {
    Create { name: String, priority: u8 },
    Delete { id: u64 },
}

/// Decodes a JSON array of command objects, skipping any element with `"kind": "noop"`.
/// Returns `(active_commands, total_input_count)`.
pub fn parse_active_commands(raw: &str) -> Result<(Vec<Command>, usize), serde_json::Error> {
    let values: Vec<Value> = serde_json::from_str(raw)?;
    let mut out = Vec::new();
    for val in &values {
        if val.get("kind").and_then(Value::as_str) == Some("noop") {
            continue;
        }
        let cmd: Command = serde_json::from_value(*val)?;
        out.push(cmd);
    }
    Ok((out, values.len()))
}
""",
            "reference_solution": """\
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Internally tagged command enum using `"kind"` as its discriminator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Command {
    Create { name: String, priority: u8 },
    Delete { id: u64 },
}

/// Decodes a JSON array of command objects, skipping any element with `"kind": "noop"`.
/// Returns `(active_commands, total_input_count)`.
pub fn parse_active_commands(raw: &str) -> Result<(Vec<Command>, usize), serde_json::Error> {
    let values: Vec<Value> = serde_json::from_str(raw)?;
    let total = values.len();
    let mut out = Vec::new();
    for val in values {
        if val.get("kind").and_then(Value::as_str) == Some("noop") {
            continue;
        }
        let cmd: Command = serde_json::from_value(val)?;
        out.push(cmd);
    }
    Ok((out, total))
}
""",
            "test_code": """\
use knurl_task::{parse_active_commands, Command};

#[test]
fn test_parse_active_commands() {
    let raw = r#"[
        {"kind":"create","name":"job1","priority":1},
        {"kind":"noop"},
        {"kind":"delete","id":99}
    ]"#;
    let (cmds, total) = parse_active_commands(raw).unwrap();
    assert_eq!(total, 3);
    assert_eq!(
        cmds,
        vec![
            Command::Create {
                name: "job1".to_string(),
                priority: 1,
            },
            Command::Delete { id: 99 },
        ]
    );
}
""",
        },
        # =====================================================================
        # THISERROR / ANYHOW (8 tasks: rust_crate_011 .. rust_crate_018)
        # =====================================================================
        {
            "task_id": "rust_crate_011",
            "category": "serde_error_crates",
            "error_code": "thiserror_duplicate_from",
            "cargo_toml": ERRORS_CARGO_TOML,
            "description": "Duplicate #[from] ParseIntError on two variants of a thiserror::Error enum",
            "broken_code": """\
use std::num::ParseIntError;
use thiserror::Error;

/// Errors produced while parsing a `"name=primary,fallback"` port specification.
#[derive(Debug, Error)]
pub enum PortConfigError {
    #[error("missing separator in line: {0}")]
    MissingSeparator(String),
    #[error("invalid primary port: {0}")]
    InvalidPrimaryPort(#[from] ParseIntError),
    #[error("invalid fallback port: {0}")]
    InvalidFallbackPort(#[from] ParseIntError),
}

/// Parses `"name=primary,fallback"` into `(name, primary_port, fallback_port)`.
/// Invalid primary and fallback ports must map to `InvalidPrimaryPort` and
/// `InvalidFallbackPort` respectively.
pub fn parse_port_spec(line: &str) -> Result<(String, u16, u16), PortConfigError> {
    let (name, ports) = line
        .split_once('=')
        .ok_or_else(|| PortConfigError::MissingSeparator(line.to_string()))?;
    let (p1, p2) = ports
        .split_once(',')
        .ok_or_else(|| PortConfigError::MissingSeparator(line.to_string()))?;
    let primary: u16 = p1.trim().parse()?;
    let fallback: u16 = p2.trim().parse()?;
    Ok((name.trim().to_string(), primary, fallback))
}
""",
            "reference_solution": """\
use std::num::ParseIntError;
use thiserror::Error;

/// Errors produced while parsing a `"name=primary,fallback"` port specification.
#[derive(Debug, Error)]
pub enum PortConfigError {
    #[error("missing separator in line: {0}")]
    MissingSeparator(String),
    #[error("invalid primary port: {0}")]
    InvalidPrimaryPort(#[source] ParseIntError),
    #[error("invalid fallback port: {0}")]
    InvalidFallbackPort(#[source] ParseIntError),
}

/// Parses `"name=primary,fallback"` into `(name, primary_port, fallback_port)`.
/// Invalid primary and fallback ports must map to `InvalidPrimaryPort` and
/// `InvalidFallbackPort` respectively.
pub fn parse_port_spec(line: &str) -> Result<(String, u16, u16), PortConfigError> {
    let (name, ports) = line
        .split_once('=')
        .ok_or_else(|| PortConfigError::MissingSeparator(line.to_string()))?;
    let (p1, p2) = ports
        .split_once(',')
        .ok_or_else(|| PortConfigError::MissingSeparator(line.to_string()))?;
    let primary: u16 = p1
        .trim()
        .parse()
        .map_err(PortConfigError::InvalidPrimaryPort)?;
    let fallback: u16 = p2
        .trim()
        .parse()
        .map_err(PortConfigError::InvalidFallbackPort)?;
    Ok((name.trim().to_string(), primary, fallback))
}
""",
            "test_code": """\
use knurl_task::{parse_port_spec, PortConfigError};
use std::error::Error;

#[test]
fn test_parse_port_spec() {
    assert_eq!(
        parse_port_spec("http = 8080, 8443").unwrap(),
        ("http".to_string(), 8080, 8443)
    );

    let err_primary = parse_port_spec("http=bad,8443").unwrap_err();
    assert!(matches!(err_primary, PortConfigError::InvalidPrimaryPort(_)));
    assert!(err_primary.source().is_some());

    let err_fallback = parse_port_spec("http=8080,nope").unwrap_err();
    assert!(matches!(err_fallback, PortConfigError::InvalidFallbackPort(_)));
    assert!(err_fallback.source().is_some());

    let err_sep = parse_port_spec("http:8080").unwrap_err();
    assert!(matches!(err_sep, PortConfigError::MissingSeparator(_)));
}
""",
        },
        {
            "task_id": "rust_crate_012",
            "category": "serde_error_crates",
            "error_code": "E0277",
            "cargo_toml": ERRORS_CARGO_TOML,
            "description": "Generic StageError<E> using #[source] missing Error + 'static and Send + Sync bounds",
            "broken_code": """\
use thiserror::Error;

/// Generic pipeline error wrapping an underlying stage failure `E`.
#[derive(Debug, Error)]
pub enum StageError<E> {
    #[error("stage '{stage}' failed: {source}")]
    Failed {
        stage: String,
        #[source]
        source: E,
    },
}

/// Runs `step` and lifts any error into `StageError::Failed` wrapped in `anyhow::Error`.
pub fn run_stage<T, E, F>(stage: &str, step: F) -> anyhow::Result<T>
where
    F: FnOnce() -> Result<T, E>,
{
    let value = step().map_err(|source| StageError::Failed {
        stage: stage.to_string(),
        source,
    })?;
    Ok(value)
}
""",
            "reference_solution": """\
use thiserror::Error;

/// Generic pipeline error wrapping an underlying stage failure `E`.
#[derive(Debug, Error)]
pub enum StageError<E: std::error::Error + 'static> {
    #[error("stage '{stage}' failed: {source}")]
    Failed {
        stage: String,
        #[source]
        source: E,
    },
}

/// Runs `step` and lifts any error into `StageError::Failed` wrapped in `anyhow::Error`.
pub fn run_stage<T, E, F>(stage: &str, step: F) -> anyhow::Result<T>
where
    F: FnOnce() -> Result<T, E>,
    E: std::error::Error + Send + Sync + 'static,
{
    let value = step().map_err(|source| StageError::Failed {
        stage: stage.to_string(),
        source,
    })?;
    Ok(value)
}
""",
            "test_code": """\
use knurl_task::{run_stage, StageError};
use std::io;

#[test]
fn test_run_stage() {
    let ok = run_stage("load", || Ok::<_, io::Error>(42u32)).unwrap();
    assert_eq!(ok, 42);

    let err = run_stage("disk", || Err::<u32, _>(io::Error::other("timeout"))).unwrap_err();
    assert!(err.to_string().contains("stage 'disk' failed"));
    assert!(err.to_string().contains("timeout"));
    assert!(err.downcast_ref::<StageError<io::Error>>().is_some());
}
""",
        },
        {
            "task_id": "rust_crate_013",
            "category": "serde_error_crates",
            "error_code": "anyhow_static_lifetime",
            "cargo_toml": ERRORS_CARGO_TOML,
            "description": "Converting borrowed-lifetime TokenError<'a> into anyhow::Error (requires 'static)",
            "broken_code": """\
use thiserror::Error;

/// Error reporting an invalid token and its byte offset in the input string.
#[derive(Debug, Error)]
#[error("invalid token '{token}' at byte {offset}")]
pub struct TokenError<'a> {
    pub token: &'a str,
    pub offset: usize,
}

/// Parses a comma-separated list of unsigned 64-bit integers, ignoring empty
/// segments and whitespace. On failure returns an `anyhow::Error` describing
/// the offending token and its byte offset.
pub fn parse_positive_list(input: &str) -> anyhow::Result<Vec<u64>> {
    let mut out = Vec::new();
    let mut offset = 0;
    for part in input.split(',') {
        let trimmed = part.trim();
        if !trimmed.is_empty() {
            let value = trimmed.parse::<u64>().map_err(|_| TokenError {
                token: trimmed,
                offset,
            })?;
            out.push(value);
        }
        offset += part.len() + 1;
    }
    Ok(out)
}
""",
            "reference_solution": """\
use thiserror::Error;

/// Error reporting an invalid token and its byte offset in the input string.
#[derive(Debug, Error)]
#[error("invalid token '{token}' at byte {offset}")]
pub struct TokenError {
    pub token: String,
    pub offset: usize,
}

/// Parses a comma-separated list of unsigned 64-bit integers, ignoring empty
/// segments and whitespace. On failure returns an `anyhow::Error` describing
/// the offending token and its byte offset.
pub fn parse_positive_list(input: &str) -> anyhow::Result<Vec<u64>> {
    let mut out = Vec::new();
    let mut offset = 0;
    for part in input.split(',') {
        let trimmed = part.trim();
        if !trimmed.is_empty() {
            let value = trimmed.parse::<u64>().map_err(|_| TokenError {
                token: trimmed.to_string(),
                offset,
            })?;
            out.push(value);
        }
        offset += part.len() + 1;
    }
    Ok(out)
}
""",
            "test_code": """\
use knurl_task::parse_positive_list;

#[test]
fn test_parse_positive_list() {
    assert_eq!(parse_positive_list("10, 20, , 30").unwrap(), vec![10, 20, 30]);
    assert_eq!(parse_positive_list("  ").unwrap(), Vec::<u64>::new());

    let err = parse_positive_list("10, oops, 30").unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("oops"), "unexpected msg: {msg}");
    assert!(msg.contains("3"), "unexpected msg: {msg}");
}
""",
        },
        {
            "task_id": "rust_crate_014",
            "category": "serde_error_crates",
            "error_code": "E0277",
            "cargo_toml": ERRORS_CARGO_TOML,
            "description": "Wrapping non-Send/Sync Rc<String> error type into anyhow::Error",
            "broken_code": """\
use std::rc::Rc;
use thiserror::Error;

/// Validation error describing a failing field and reason.
#[derive(Debug, Error)]
#[error("validation failed for '{field}': {reason}")]
pub struct ValidationError {
    pub field: Rc<String>,
    pub reason: Rc<String>,
}

/// Validates that `name` is non-empty and consists solely of ASCII alphanumeric
/// characters or underscores (`'_'`).
pub fn validate_identifier(name: &str) -> anyhow::Result<String> {
    if name.is_empty() {
        return Err(ValidationError {
            field: Rc::new("name".to_string()),
            reason: Rc::new("must not be empty".to_string()),
        }
        .into());
    }
    if !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return Err(ValidationError {
            field: Rc::new("name".to_string()),
            reason: Rc::new("contains invalid character".to_string()),
        }
        .into());
    }
    Ok(name.to_string())
}
""",
            "reference_solution": """\
use thiserror::Error;

/// Validation error describing a failing field and reason.
#[derive(Debug, Error)]
#[error("validation failed for '{field}': {reason}")]
pub struct ValidationError {
    pub field: String,
    pub reason: String,
}

/// Validates that `name` is non-empty and consists solely of ASCII alphanumeric
/// characters or underscores (`'_'`).
pub fn validate_identifier(name: &str) -> anyhow::Result<String> {
    if name.is_empty() {
        return Err(ValidationError {
            field: "name".to_string(),
            reason: "must not be empty".to_string(),
        }
        .into());
    }
    if !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return Err(ValidationError {
            field: "name".to_string(),
            reason: "contains invalid character".to_string(),
        }
        .into());
    }
    Ok(name.to_string())
}
""",
            "test_code": """\
use knurl_task::validate_identifier;

#[test]
fn test_validate_identifier() {
    assert_eq!(validate_identifier("worker_01").unwrap(), "worker_01");

    let empty_err = validate_identifier("").unwrap_err();
    assert!(empty_err.to_string().contains("must not be empty"));

    let bad_err = validate_identifier("bad-name").unwrap_err();
    assert!(bad_err.to_string().contains("invalid character"));
}
""",
        },
        {
            "task_id": "rust_crate_015",
            "category": "serde_error_crates",
            "error_code": "E0599",
            "cargo_toml": ERRORS_CARGO_TOML,
            "description": "Missing anyhow::Context trait import and Option vs Result return mismatch",
            "broken_code": """\
use anyhow::Result;
use std::collections::HashMap;

/// Looks up `key` in `config` and parses its trimmed value as a non-zero `u16` port.
/// Attaches contextual errors when `key` is missing, non-numeric, or zero.
pub fn require_nonzero_port(config: &HashMap<String, String>, key: &str) -> Result<u16> {
    let raw = lookup_trimmed(config, key)?;
    let port: u16 = raw
        .parse()
        .with_context(|| format!("invalid port '{raw}' for '{key}'"))?;
    if port == 0 {
        anyhow::bail!("port for '{key}' must be non-zero");
    }
    Ok(port)
}

fn lookup_trimmed<'a>(config: &'a HashMap<String, String>, key: &str) -> Option<&'a str> {
    let val = config
        .get(key)
        .with_context(|| format!("missing config key '{key}'"))?;
    Some(val.trim())
}
""",
            "reference_solution": """\
use anyhow::{Context, Result};
use std::collections::HashMap;

/// Looks up `key` in `config` and parses its trimmed value as a non-zero `u16` port.
/// Attaches contextual errors when `key` is missing, non-numeric, or zero.
pub fn require_nonzero_port(config: &HashMap<String, String>, key: &str) -> Result<u16> {
    let raw = lookup_trimmed(config, key)?;
    let port: u16 = raw
        .parse()
        .with_context(|| format!("invalid port '{raw}' for '{key}'"))?;
    if port == 0 {
        anyhow::bail!("port for '{key}' must be non-zero");
    }
    Ok(port)
}

fn lookup_trimmed<'a>(config: &'a HashMap<String, String>, key: &str) -> Result<&'a str> {
    let val = config
        .get(key)
        .with_context(|| format!("missing config key '{key}'"))?;
    Ok(val.trim())
}
""",
            "test_code": """\
use knurl_task::require_nonzero_port;
use std::collections::HashMap;

#[test]
fn test_require_nonzero_port() {
    let mut cfg = HashMap::new();
    cfg.insert("PORT".to_string(), " 9000 ".to_string());
    cfg.insert("ZERO".to_string(), "0".to_string());
    cfg.insert("BAD".to_string(), "abc".to_string());

    assert_eq!(require_nonzero_port(&cfg, "PORT").unwrap(), 9000);
    assert!(require_nonzero_port(&cfg, "MISSING")
        .unwrap_err()
        .to_string()
        .contains("missing config key 'MISSING'"));
    assert!(require_nonzero_port(&cfg, "BAD")
        .unwrap_err()
        .to_string()
        .contains("invalid port 'abc'"));
    assert!(require_nonzero_port(&cfg, "ZERO")
        .unwrap_err()
        .to_string()
        .contains("non-zero"));
}
""",
        },
        {
            "task_id": "rust_crate_016",
            "category": "serde_error_crates",
            "error_code": "E0277",
            "cargo_toml": COMMON_CARGO_TOML,
            "description": "Multi-step serde_json + ParseIntError pipeline with thiserror enum missing #[from]",
            "broken_code": """\
use serde::Deserialize;
use std::num::ParseIntError;
use thiserror::Error;

#[derive(Debug, Deserialize)]
struct RawMetric {
    name: String,
    value: String,
    scale: String,
}

/// Errors encountered while decoding and scaling a batch of JSON metrics.
#[derive(Debug, Error)]
pub enum MetricError {
    #[error("json parse error: {0}")]
    Json(serde_json::Error),
    #[error("integer parse error: {0}")]
    Int(ParseIntError),
    #[error("zero scale for metric '{0}'")]
    ZeroScale(String),
}

/// Parses a JSON array of `{name, value, scale}` objects (with integer strings
/// for `value` and `scale`) and returns `(name, value / scale)` pairs.
pub fn evaluate_metrics(raw_json: &str) -> Result<Vec<(String, i64)>, MetricError> {
    let records: Vec<RawMetric> = serde_json::from_str(raw_json)?;
    let mut results = Vec::with_capacity(records.len());
    for rec in records {
        let value: i64 = rec.value.trim().parse()?;
        let scale: i64 = rec.scale.trim().parse()?;
        if scale == 0 {
            return Err(MetricError::ZeroScale(rec.name));
        }
        results.push((rec.name, value / scale));
    }
    Ok(results)
}
""",
            "reference_solution": """\
use serde::Deserialize;
use std::num::ParseIntError;
use thiserror::Error;

#[derive(Debug, Deserialize)]
struct RawMetric {
    name: String,
    value: String,
    scale: String,
}

/// Errors encountered while decoding and scaling a batch of JSON metrics.
#[derive(Debug, Error)]
pub enum MetricError {
    #[error("json parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("integer parse error: {0}")]
    Int(#[from] ParseIntError),
    #[error("zero scale for metric '{0}'")]
    ZeroScale(String),
}

/// Parses a JSON array of `{name, value, scale}` objects (with integer strings
/// for `value` and `scale`) and returns `(name, value / scale)` pairs.
pub fn evaluate_metrics(raw_json: &str) -> Result<Vec<(String, i64)>, MetricError> {
    let records: Vec<RawMetric> = serde_json::from_str(raw_json)?;
    let mut results = Vec::with_capacity(records.len());
    for rec in records {
        let value: i64 = rec.value.trim().parse()?;
        let scale: i64 = rec.scale.trim().parse()?;
        if scale == 0 {
            return Err(MetricError::ZeroScale(rec.name));
        }
        results.push((rec.name, value / scale));
    }
    Ok(results)
}
""",
            "test_code": """\
use knurl_task::{evaluate_metrics, MetricError};
use std::error::Error;

#[test]
fn test_evaluate_metrics() {
    let raw = r#"[{"name":"cpu","value":"150","scale":"3"},{"name":"mem","value":"400","scale":"8"}]"#;
    assert_eq!(
        evaluate_metrics(raw).unwrap(),
        vec![("cpu".to_string(), 50), ("mem".to_string(), 50)]
    );

    let json_err = evaluate_metrics("not json").unwrap_err();
    assert!(matches!(json_err, MetricError::Json(_)));
    assert!(json_err.source().is_some());

    let int_err = evaluate_metrics(r#"[{"name":"cpu","value":"nan","scale":"2"}]"#).unwrap_err();
    assert!(matches!(int_err, MetricError::Int(_)));
    assert!(int_err.source().is_some());

    let zero_err = evaluate_metrics(r#"[{"name":"cpu","value":"10","scale":"0"}]"#).unwrap_err();
    assert!(matches!(zero_err, MetricError::ZeroScale(ref n) if n == "cpu"));
}
""",
        },
        {
            "task_id": "rust_crate_017",
            "category": "serde_error_crates",
            "error_code": "E0119",
            "cargo_toml": ERRORS_CARGO_TOML,
            "description": "#[derive(thiserror::Error)] missing Debug derive and conflicting manual Display impl",
            "broken_code": """\
use std::fmt;
use thiserror::Error;

/// Domain error for ledger balance transfers.
#[derive(Error)]
pub enum LedgerError {
    #[error("insufficient balance: have {available}, need {requested}")]
    InsufficientFunds { available: u64, requested: u64 },
    #[error("invalid transfer amount: {0}")]
    ZeroAmount(u64),
}

impl fmt::Display for LedgerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ledger error")
    }
}

/// Subtracts `amount` from `balance`, failing on zero amount or insufficient funds.
pub fn apply_transfer(balance: u64, amount: u64) -> Result<u64, LedgerError> {
    if amount == 0 {
        return Err(LedgerError::ZeroAmount(amount));
    }
    if amount > balance {
        return Err(LedgerError::InsufficientFunds {
            available: balance,
            requested: amount,
        });
    }
    Ok(balance - amount)
}
""",
            "reference_solution": """\
use thiserror::Error;

/// Domain error for ledger balance transfers.
#[derive(Debug, Error)]
pub enum LedgerError {
    #[error("insufficient balance: have {available}, need {requested}")]
    InsufficientFunds { available: u64, requested: u64 },
    #[error("invalid transfer amount: {0}")]
    ZeroAmount(u64),
}

/// Subtracts `amount` from `balance`, failing on zero amount or insufficient funds.
pub fn apply_transfer(balance: u64, amount: u64) -> Result<u64, LedgerError> {
    if amount == 0 {
        return Err(LedgerError::ZeroAmount(amount));
    }
    if amount > balance {
        return Err(LedgerError::InsufficientFunds {
            available: balance,
            requested: amount,
        });
    }
    Ok(balance - amount)
}
""",
            "test_code": """\
use knurl_task::{apply_transfer, LedgerError};
use std::error::Error;

#[test]
fn test_apply_transfer() {
    assert_eq!(apply_transfer(100, 35).unwrap(), 65);

    let zero_err = apply_transfer(100, 0).unwrap_err();
    assert!(matches!(zero_err, LedgerError::ZeroAmount(0)));
    assert_eq!(zero_err.to_string(), "invalid transfer amount: 0");

    let funds_err = apply_transfer(20, 50).unwrap_err();
    assert!(matches!(
        funds_err,
        LedgerError::InsufficientFunds {
            available: 20,
            requested: 50
        }
    ));
    assert_eq!(
        funds_err.to_string(),
        "insufficient balance: have 20, need 50"
    );
    let dyn_err: &dyn Error = &funds_err;
    assert!(dyn_err.source().is_none());
}
""",
        },
        {
            "task_id": "rust_crate_018",
            "category": "serde_error_crates",
            "error_code": "E0277",
            "cargo_toml": ERRORS_CARGO_TOML,
            "description": "Box<dyn Error> missing Send + Sync inside thiserror enum converted to anyhow::Error",
            "broken_code": """\
use std::error::Error as StdError;
use thiserror::Error;

/// Service-level error convertible into `anyhow::Error`.
#[derive(Debug, Error)]
pub enum ServiceError {
    #[error("unauthorized user: {0}")]
    Unauthorized(String),
    #[error("internal failure: {0}")]
    Internal(#[from] Box<dyn StdError>),
}

/// Verifies `user` appears in `allowed`, otherwise returns `ServiceError::Unauthorized`
/// wrapped in `anyhow::Error`.
pub fn check_access(user: &str, allowed: &[&str]) -> anyhow::Result<()> {
    if !allowed.contains(&user) {
        return Err(ServiceError::Unauthorized(user.to_string()).into());
    }
    Ok(())
}

/// Wraps an I/O error inside `ServiceError::Internal` and converts it to `anyhow::Error`.
pub fn wrap_io_error(err: std::io::Error) -> anyhow::Error {
    anyhow::Error::new(ServiceError::Internal(Box::new(err)))
}
""",
            "reference_solution": """\
use std::error::Error as StdError;
use thiserror::Error;

/// Service-level error convertible into `anyhow::Error`.
#[derive(Debug, Error)]
pub enum ServiceError {
    #[error("unauthorized user: {0}")]
    Unauthorized(String),
    #[error("internal failure: {0}")]
    Internal(#[from] Box<dyn StdError + Send + Sync>),
}

/// Verifies `user` appears in `allowed`, otherwise returns `ServiceError::Unauthorized`
/// wrapped in `anyhow::Error`.
pub fn check_access(user: &str, allowed: &[&str]) -> anyhow::Result<()> {
    if !allowed.contains(&user) {
        return Err(ServiceError::Unauthorized(user.to_string()).into());
    }
    Ok(())
}

/// Wraps an I/O error inside `ServiceError::Internal` and converts it to `anyhow::Error`.
pub fn wrap_io_error(err: std::io::Error) -> anyhow::Error {
    anyhow::Error::new(ServiceError::Internal(Box::new(err)))
}
""",
            "test_code": """\
use knurl_task::{check_access, wrap_io_error, ServiceError};
use std::io;

#[test]
fn test_service_error_anyhow_conversion() {
    assert!(check_access("alice", &["alice", "bob"]).is_ok());

    let denied = check_access("eve", &["alice", "bob"]).unwrap_err();
    assert!(denied.to_string().contains("unauthorized user: eve"));
    assert!(matches!(
        denied.downcast_ref::<ServiceError>(),
        Some(ServiceError::Unauthorized(u)) if u == "eve"
    ));

    let wrapped = wrap_io_error(io::Error::other("disk full"));
    assert!(wrapped.to_string().contains("disk full"));
    assert!(matches!(
        wrapped.downcast_ref::<ServiceError>(),
        Some(ServiceError::Internal(_))
    ));
}
""",
        },
        # =====================================================================
        # ITERTOOLS 0.13 (7 tasks: rust_crate_019 .. rust_crate_025)
        # =====================================================================
        {
            "task_id": "rust_crate_019",
            "category": "serde_error_crates",
            "error_code": "E0716",
            "cargo_toml": ITERTOOLS_CARGO_TOML,
            "description": "Itertools::chunk_by temporary ChunkBy dropped while borrowed by IntoIterator",
            "broken_code": """\
use itertools::Itertools;

/// Groups consecutive identical ASCII-lowercased characters in `input` and
/// returns `(lowercase_char, run_length)` pairs.
pub fn consecutive_char_runs(input: &str) -> Vec<(char, usize)> {
    let iter = (&input
        .chars()
        .map(|c| c.to_ascii_lowercase())
        .chunk_by(|&c| c))
        .into_iter();
    iter.map(|(ch, run)| (ch, run.count())).collect()
}
""",
            "reference_solution": """\
use itertools::Itertools;

/// Groups consecutive identical ASCII-lowercased characters in `input` and
/// returns `(lowercase_char, run_length)` pairs.
pub fn consecutive_char_runs(input: &str) -> Vec<(char, usize)> {
    let chunks = input
        .chars()
        .map(|c| c.to_ascii_lowercase())
        .chunk_by(|&c| c);
    let mut out = Vec::new();
    for (ch, run) in &chunks {
        out.push((ch, run.count()));
    }
    out
}
""",
            "test_code": """\
use knurl_task::consecutive_char_runs;

#[test]
fn test_consecutive_char_runs() {
    assert_eq!(
        consecutive_char_runs("AaAbBBccA"),
        vec![('a', 3), ('b', 3), ('c', 2), ('a', 1)]
    );
    assert_eq!(consecutive_char_runs(""), Vec::new());
}
""",
        },
        {
            "task_id": "rust_crate_020",
            "category": "serde_error_crates",
            "error_code": "itertools_sorted_key_lifetime",
            "cargo_toml": ITERTOOLS_CARGO_TOML,
            "description": "Itertools::sorted_by_key closure returning &str borrowed from &Self::Item",
            "broken_code": """\
use itertools::Itertools;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskItem {
    pub name: String,
    pub priority: u8,
}

/// Returns `items` sorted by ascending `priority`, breaking ties
/// lexicographically by `name`.
pub fn sort_tasks(items: Vec<TaskItem>) -> Vec<TaskItem> {
    items
        .into_iter()
        .sorted_by_key(|item| (item.priority, item.name.as_str()))
        .collect()
}
""",
            "reference_solution": """\
use itertools::Itertools;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskItem {
    pub name: String,
    pub priority: u8,
}

/// Returns `items` sorted by ascending `priority`, breaking ties
/// lexicographically by `name`.
pub fn sort_tasks(items: Vec<TaskItem>) -> Vec<TaskItem> {
    items
        .into_iter()
        .sorted_by(|a, b| a.priority.cmp(&b.priority).then_with(|| a.name.cmp(&b.name)))
        .collect()
}
""",
            "test_code": """\
use knurl_task::{sort_tasks, TaskItem};

#[test]
fn test_sort_tasks() {
    let input = vec![
        TaskItem { name: "zeta".into(), priority: 2 },
        TaskItem { name: "beta".into(), priority: 1 },
        TaskItem { name: "alpha".into(), priority: 1 },
        TaskItem { name: "gamma".into(), priority: 2 },
    ];
    let sorted = sort_tasks(input);
    let summary: Vec<(&str, u8)> = sorted.iter().map(|t| (t.name.as_str(), t.priority)).collect();
    assert_eq!(summary, vec![("alpha", 1), ("beta", 1), ("gamma", 2), ("zeta", 2)]);
}
""",
        },
        {
            "task_id": "rust_crate_021",
            "category": "serde_error_crates",
            "error_code": "E0308",
            "cargo_toml": ITERTOOLS_CARGO_TOML,
            "description": "Itertools::coalesce closure returning Err(T) instead of Err((T, T))",
            "broken_code": """\
use itertools::Itertools;

/// Merges consecutive `(tag, text)` entries sharing the same `tag` by joining
/// their `text` fields with `"; "`.
pub fn coalesce_tagged_lines(entries: Vec<(String, String)>) -> Vec<(String, String)> {
    entries
        .into_iter()
        .coalesce(|(tag_a, text_a), (tag_b, text_b)| {
            if tag_a == tag_b {
                Ok((tag_a, format!("{text_a}; {text_b}")))
            } else {
                Err((tag_b, text_b))
            }
        })
        .collect()
}
""",
            "reference_solution": """\
use itertools::Itertools;

/// Merges consecutive `(tag, text)` entries sharing the same `tag` by joining
/// their `text` fields with `"; "`.
pub fn coalesce_tagged_lines(entries: Vec<(String, String)>) -> Vec<(String, String)> {
    entries
        .into_iter()
        .coalesce(|(tag_a, text_a), (tag_b, text_b)| {
            if tag_a == tag_b {
                Ok((tag_a, format!("{text_a}; {text_b}")))
            } else {
                Err(((tag_a, text_a), (tag_b, text_b)))
            }
        })
        .collect()
}
""",
            "test_code": """\
use knurl_task::coalesce_tagged_lines;

#[test]
fn test_coalesce_tagged_lines() {
    let entries = vec![
        ("INFO".into(), "boot".into()),
        ("INFO".into(), "ready".into()),
        ("WARN".into(), "slow".into()),
        ("INFO".into(), "done".into()),
    ];
    assert_eq!(
        coalesce_tagged_lines(entries),
        vec![
            ("INFO".into(), "boot; ready".into()),
            ("WARN".into(), "slow".into()),
            ("INFO".into(), "done".into()),
        ]
    );
    assert_eq!(coalesce_tagged_lines(Vec::new()), Vec::new());
}
""",
        },
        {
            "task_id": "rust_crate_022",
            "category": "serde_error_crates",
            "error_code": "E0277",
            "cargo_toml": ITERTOOLS_CARGO_TOML,
            "description": "Itertools::tuple_combinations and tuple_windows missing Clone bounds on generic T and I::IntoIter",
            "broken_code": """\
use itertools::Itertools;

/// Returns all 2-element combinations `(a, b)` in input order where `a != b`.
pub fn distinct_pairs<T, I>(iter: I) -> Vec<(T, T)>
where
    I: IntoIterator<Item = T>,
    T: PartialEq,
{
    iter.into_iter()
        .tuple_combinations()
        .filter(|(a, b)| a != b)
        .collect()
}

/// Returns all contiguous 3-element sliding windows `(a, b, c)` from `items`.
pub fn triple_windows<T>(items: Vec<T>) -> Vec<(T, T, T)> {
    items.into_iter().tuple_windows().collect()
}
""",
            "reference_solution": """\
use itertools::Itertools;

/// Returns all 2-element combinations `(a, b)` in input order where `a != b`.
pub fn distinct_pairs<T, I>(iter: I) -> Vec<(T, T)>
where
    I: IntoIterator<Item = T>,
    I::IntoIter: Clone,
    T: Clone + PartialEq,
{
    iter.into_iter()
        .tuple_combinations()
        .filter(|(a, b)| a != b)
        .collect()
}

/// Returns all contiguous 3-element sliding windows `(a, b, c)` from `items`.
pub fn triple_windows<T: Clone>(items: Vec<T>) -> Vec<(T, T, T)> {
    items.into_iter().tuple_windows().collect()
}
""",
            "test_code": """\
use knurl_task::{distinct_pairs, triple_windows};

#[test]
fn test_tuple_combinations_and_windows() {
    let words = vec!["a".to_string(), "b".to_string(), "a".to_string()];
    assert_eq!(
        distinct_pairs(words),
        vec![
            ("a".to_string(), "b".to_string()),
            ("b".to_string(), "a".to_string()),
        ]
    );

    let wins = triple_windows(vec!["x".to_string(), "y".to_string(), "z".to_string(), "w".to_string()]);
    assert_eq!(
        wins,
        vec![
            ("x".to_string(), "y".to_string(), "z".to_string()),
            ("y".to_string(), "z".to_string(), "w".to_string()),
        ]
    );
    assert_eq!(triple_windows(vec![1, 2]), Vec::new());
}
""",
        },
        {
            "task_id": "rust_crate_023",
            "category": "serde_error_crates",
            "error_code": "E0277",
            "cargo_toml": ITERTOOLS_CARGO_TOML,
            "description": "Itertools::unique_by and into_group_map_by missing Eq + Hash bounds on key types",
            "broken_code": """\
use itertools::Itertools;
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub struct Tag {
    pub namespace: String,
    pub name: String,
}

/// Deduplicates `items` by `key_fn`, keeping the first occurrence of each key.
pub fn dedup_by_key<T, K, F>(items: Vec<T>, key_fn: F) -> Vec<T>
where
    F: FnMut(&T) -> K,
{
    items.into_iter().unique_by(key_fn).collect()
}

/// Groups `(Tag, message)` records by `Tag` and deduplicates messages within
/// each tag while preserving first-seen order.
pub fn index_unique_messages(records: Vec<(Tag, String)>) -> HashMap<Tag, Vec<String>> {
    let grouped = records.into_iter().into_group_map_by(|(tag, _)| tag.clone());
    grouped
        .into_iter()
        .map(|(tag, pairs)| {
            let msgs = dedup_by_key(
                pairs.into_iter().map(|(_, msg)| msg).collect(),
                String::clone,
            );
            (tag, msgs)
        })
        .collect()
}
""",
            "reference_solution": """\
use itertools::Itertools;
use std::collections::HashMap;
use std::hash::Hash;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Tag {
    pub namespace: String,
    pub name: String,
}

/// Deduplicates `items` by `key_fn`, keeping the first occurrence of each key.
pub fn dedup_by_key<T, K, F>(items: Vec<T>, key_fn: F) -> Vec<T>
where
    K: Eq + Hash,
    F: FnMut(&T) -> K,
{
    items.into_iter().unique_by(key_fn).collect()
}

/// Groups `(Tag, message)` records by `Tag` and deduplicates messages within
/// each tag while preserving first-seen order.
pub fn index_unique_messages(records: Vec<(Tag, String)>) -> HashMap<Tag, Vec<String>> {
    let grouped = records.into_iter().into_group_map_by(|(tag, _)| tag.clone());
    grouped
        .into_iter()
        .map(|(tag, pairs)| {
            let msgs = dedup_by_key(
                pairs.into_iter().map(|(_, msg)| msg).collect(),
                String::clone,
            );
            (tag, msgs)
        })
        .collect()
}
""",
            "test_code": """\
use knurl_task::{dedup_by_key, index_unique_messages, Tag};

#[test]
fn test_dedup_and_index_unique_messages() {
    let deduped = dedup_by_key(vec!["aa", "bb", "ac", "bd"], |s| s.as_bytes()[0]);
    assert_eq!(deduped, vec!["aa", "bb"]);

    let t1 = Tag {
        namespace: "net".into(),
        name: "http".into(),
    };
    let t2 = Tag {
        namespace: "db".into(),
        name: "sql".into(),
    };
    let map = index_unique_messages(vec![
        (t1.clone(), "ok".into()),
        (t2.clone(), "query".into()),
        (t1.clone(), "ok".into()),
        (t1.clone(), "retry".into()),
    ]);
    assert_eq!(map.get(&t1).unwrap(), &vec!["ok".to_string(), "retry".to_string()]);
    assert_eq!(map.get(&t2).unwrap(), &vec!["query".to_string()]);
}
""",
        },
        {
            "task_id": "rust_crate_024",
            "category": "serde_error_crates",
            "error_code": "E0277",
            "cargo_toml": ITERTOOLS_CARGO_TOML,
            "description": "Itertools::join missing Display bound and itertools::intersperse missing Clone bound",
            "broken_code": """\
use itertools::Itertools;

/// Formats `items` inside square brackets separated by `sep`, e.g. `[1 | 2 | 3]`.
pub fn format_bracketed<T>(items: &[T], sep: &str) -> String {
    format!("[{}]", items.iter().join(sep))
}

/// Inserts `sep` between every adjacent pair of elements in `items`.
pub fn intersperse_items<T>(items: Vec<T>, sep: T) -> Vec<T> {
    itertools::intersperse(items, sep).collect()
}
""",
            "reference_solution": """\
use itertools::Itertools;
use std::fmt::Display;

/// Formats `items` inside square brackets separated by `sep`, e.g. `[1 | 2 | 3]`.
pub fn format_bracketed<T: Display>(items: &[T], sep: &str) -> String {
    format!("[{}]", items.iter().join(sep))
}

/// Inserts `sep` between every adjacent pair of elements in `items`.
pub fn intersperse_items<T: Clone>(items: Vec<T>, sep: T) -> Vec<T> {
    itertools::intersperse(items, sep).collect()
}
""",
            "test_code": """\
use knurl_task::{format_bracketed, intersperse_items};

#[test]
fn test_join_and_intersperse() {
    assert_eq!(format_bracketed(&[1, 2, 3], " | "), "[1 | 2 | 3]");
    assert_eq!(format_bracketed::<&str>(&[], ", "), "[]");

    assert_eq!(
        intersperse_items(vec!["a".to_string(), "b".to_string(), "c".to_string()], "-".to_string()),
        vec!["a", "-", "b", "-", "c"]
    );
    assert_eq!(intersperse_items(vec![42], 0), vec![42]);
    assert_eq!(intersperse_items(Vec::<i32>::new(), 0), Vec::<i32>::new());
}
""",
        },
        {
            "task_id": "rust_crate_025",
            "category": "serde_error_crates",
            "error_code": "E0507",
            "cargo_toml": ITERTOOLS_CARGO_TOML,
            "description": "Itertools::zip_longest EitherOrBoth closure moving captured default Strings inside FnMut",
            "broken_code": """\
use itertools::{EitherOrBoth, Itertools};

/// Pairs `keys` and `values` positionally into `"key=value"` strings:
/// - Both present: `"{key}={value}"`
/// - Only key present: `"{key}={default_value}"`
/// - Only value present: `"{default_key}={value}"`
pub fn align_kv_pairs(
    keys: Vec<String>,
    values: Vec<String>,
    default_key: String,
    default_value: String,
) -> Vec<String> {
    keys.into_iter()
        .zip_longest(values)
        .map(|pair| match pair {
            EitherOrBoth::Both(k, v) => format!("{k}={v}"),
            EitherOrBoth::Left(k) => {
                let fallback = default_value;
                format!("{k}={fallback}")
            }
            EitherOrBoth::Right(v) => {
                let fallback = default_key;
                format!("{fallback}={v}")
            }
        })
        .collect()
}
""",
            "reference_solution": """\
use itertools::{EitherOrBoth, Itertools};

/// Pairs `keys` and `values` positionally into `"key=value"` strings:
/// - Both present: `"{key}={value}"`
/// - Only key present: `"{key}={default_value}"`
/// - Only value present: `"{default_key}={value}"`
pub fn align_kv_pairs(
    keys: Vec<String>,
    values: Vec<String>,
    default_key: String,
    default_value: String,
) -> Vec<String> {
    keys.into_iter()
        .zip_longest(values)
        .map(|pair| match pair {
            EitherOrBoth::Both(k, v) => format!("{k}={v}"),
            EitherOrBoth::Left(k) => format!("{k}={default_value}"),
            EitherOrBoth::Right(v) => format!("{default_key}={v}"),
        })
        .collect()
}
""",
            "test_code": """\
use knurl_task::align_kv_pairs;

#[test]
fn test_align_kv_pairs() {
    let left_longer = align_kv_pairs(
        vec!["a".into(), "b".into(), "c".into()],
        vec!["1".into()],
        "anon".into(),
        "none".into(),
    );
    assert_eq!(left_longer, vec!["a=1", "b=none", "c=none"]);

    let right_longer = align_kv_pairs(
        vec!["x".into()],
        vec!["10".into(), "20".into(), "30".into()],
        "anon".into(),
        "none".into(),
    );
    assert_eq!(right_longer, vec!["x=10", "anon=20", "anon=30"]);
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
            cargo_toml=s["cargo_toml"],
            broken_code=s["broken_code"],
            test_code=s["test_code"],
            reference_solution=s["reference_solution"],
            source="synthetic_hard_v2",
            license="Apache-2.0",
        )
        for s in specs
    ]
