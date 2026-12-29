"""Clean-room Rust Diff-R2 codebases (6 train + 2 held-out val families)."""

from __future__ import annotations

from .types import CodebaseSpec, EditDelta

RUST_SPECS: tuple[CodebaseSpec, ...] = (
    # =========================================================================
    # 1. rs_interval_tree — Half-open interval set with union/intersect/gaps
    # =========================================================================
    CodebaseSpec(
        family="rs_interval_tree",
        language="rust",
        split="train",
        file_path="interval_set.rs",
        all_symbols=(
            "Interval",
            "normalize_intervals",
            "total_coverage",
            "find_gaps",
            "intersect_sets",
            "point_depth",
        ),
        base_code='''#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Interval {
    pub start: i64,
    pub end: i64,
}

impl Interval {
    pub fn new(start: i64, end: i64) -> Self {
        Self { start, end }
    }

    pub fn len(&self) -> i64 {
        if self.end > self.start {
            self.end - self.start
        } else {
            0
        }
    }
}

pub fn normalize_intervals(raw: &[Interval]) -> Vec<Interval> {
    let mut valid: Vec<Interval> = raw.iter().copied().filter(|iv| iv.end > iv.start).collect();
    valid.sort_by_key(|iv| (iv.start, iv.end));
    let mut merged: Vec<Interval> = Vec::new();
    for iv in valid {
        if let Some(last) = merged.last_mut() {
            if iv.start <= last.end {
                if iv.end > last.end {
                    last.end = iv.end;
                }
                continue;
            }
        }
        merged.push(iv);
    }
    merged
}

pub fn total_coverage(raw: &[Interval]) -> i64 {
    normalize_intervals(raw).iter().map(|iv| iv.len()).sum()
}

pub fn find_gaps(raw: &[Interval], bound_start: i64, bound_end: i64) -> Vec<Interval> {
    if bound_end <= bound_start {
        return Vec::new();
    }
    let clipped: Vec<Interval> = raw
        .iter()
        .map(|iv| Interval::new(iv.start.max(bound_start), iv.end.min(bound_end)))
        .collect();
    let merged = normalize_intervals(&clipped);
    let mut gaps = Vec::new();
    let mut cursor = bound_start;
    for iv in merged {
        if iv.start > cursor {
            gaps.push(Interval::new(cursor, iv.start));
        }
        cursor = cursor.max(iv.end);
    }
    if cursor < bound_end {
        gaps.push(Interval::new(cursor, bound_end));
    }
    gaps
}

pub fn intersect_sets(a: &[Interval], b: &[Interval]) -> Vec<Interval> {
    let na = normalize_intervals(a);
    let nb = normalize_intervals(b);
    let mut out = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < na.len() && j < nb.len() {
        let lo = na[i].start.max(nb[j].start);
        let hi = na[i].end.min(nb[j].end);
        if lo < hi {
            out.push(Interval::new(lo, hi));
        }
        if na[i].end < nb[j].end {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

pub fn point_depth(raw: &[Interval], point: i64) -> usize {
    raw.iter()
        .filter(|iv| iv.start <= point && point < iv.end)
        .count()
}
''',
        test_header='include!("interval_set.rs");\n\n#[test]\nfn test_interval_set() {\n',
        base_tests='''    let a = [Interval::new(0, 10), Interval::new(5, 15)];
    assert_eq!(total_coverage(&a), 15);
    assert_eq!(find_gaps(&a, 0, 20), vec![Interval::new(15, 20)]);
    assert_eq!(intersect_sets(&a, &[Interval::new(10, 20)]), vec![Interval::new(10, 15)]);
''',
        test_footer="}\n",
        deltas=(
            EditDelta(
                delta_id="normalize_strict_overlap_only",
                instruction="Change `normalize_intervals` so strictly touching adjacent intervals (`iv.start == last.end`) are NOT merged—only overlapping intervals (`iv.start < last.end`) are merged.",
                old_block='''        if let Some(last) = merged.last_mut() {
            if iv.start <= last.end {''',
                new_block='''        if let Some(last) = merged.last_mut() {
            if iv.start < last.end {''',
                touched_symbols=("normalize_intervals",),
                test_body='''    assert_eq!(normalize_intervals(&[Interval::new(0, 5), Interval::new(5, 10)]).len(), 2);
''',
                base_behavior_test='''    assert_eq!(normalize_intervals(&[Interval::new(0, 5), Interval::new(5, 10)]).len(), 1);
''',
            ),
            EditDelta(
                delta_id="interval_len_saturating",
                instruction="Update `Interval::len` to use `saturating_sub` so wide intervals spanning negative to positive `i64` bounds cannot overflow.",
                old_block='''    pub fn len(&self) -> i64 {
        if self.end > self.start {
            self.end - self.start
        } else {
            0
        }
    }''',
                new_block='''    pub fn len(&self) -> i64 {
        if self.end > self.start {
            self.end.saturating_sub(self.start)
        } else {
            0
        }
    }''',
                touched_symbols=("Interval",),
                test_body='''    assert_eq!(Interval::new(-10, i64::MAX).len(), i64::MAX);
''',
                base_behavior_test='''    assert_eq!(Interval::new(2, 9).len(), 7);
''',
            ),
            EditDelta(
                delta_id="point_depth_inclusive_end",
                instruction="Change `point_depth` so intervals are treated as closed (`iv.start <= point && point <= iv.end`) while ignoring empty/inverted intervals (`iv.end <= iv.start`).",
                old_block='''pub fn point_depth(raw: &[Interval], point: i64) -> usize {
    raw.iter()
        .filter(|iv| iv.start <= point && point < iv.end)
        .count()
}''',
                new_block='''pub fn point_depth(raw: &[Interval], point: i64) -> usize {
    raw.iter()
        .filter(|iv| iv.end > iv.start && iv.start <= point && point <= iv.end)
        .count()
}''',
                touched_symbols=("point_depth",),
                test_body='''    assert_eq!(point_depth(&[Interval::new(0, 5), Interval::new(5, 5)], 5), 1);
''',
                base_behavior_test='''    assert_eq!(point_depth(&[Interval::new(0, 5)], 5), 0);
''',
            ),
            EditDelta(
                delta_id="contains_point_helper",
                instruction="Add a `pub fn contains_point(raw: &[Interval], point: i64) -> bool` helper right after `intersect_sets` that returns `true` iff any valid interval satisfies `iv.start <= point && point < iv.end`.",
                old_block='''        if na[i].end < nb[j].end {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}''',
                new_block='''        if na[i].end < nb[j].end {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

pub fn contains_point(raw: &[Interval], point: i64) -> bool {
    raw.iter().any(|iv| iv.start <= point && point < iv.end)
}''',
                touched_symbols=("intersect_sets", "contains_point"),
                test_body='''    assert!(contains_point(&[Interval::new(1, 5)], 3));
    assert!(!contains_point(&[Interval::new(1, 5)], 5));
''',
                base_behavior_test='''    assert_eq!(intersect_sets(&[Interval::new(0, 5)], &[Interval::new(3, 8)]), vec![Interval::new(3, 5)]);
''',
            ),
            EditDelta(
                delta_id="total_coverage_saturating_sum",
                instruction="Change `total_coverage` to accumulate lengths with `saturating_add` instead of `.sum()` to prevent signed overflow on huge intervals.",
                old_block='''pub fn total_coverage(raw: &[Interval]) -> i64 {
    normalize_intervals(raw).iter().map(|iv| iv.len()).sum()
}''',
                new_block='''pub fn total_coverage(raw: &[Interval]) -> i64 {
    normalize_intervals(raw)
        .iter()
        .fold(0i64, |acc, iv| acc.saturating_add(iv.len()))
}''',
                touched_symbols=("total_coverage",),
                test_body='''    let huge = [Interval::new(-10, 5), Interval::new(10, i64::MAX)];
    assert_eq!(total_coverage(&huge), i64::MAX);
''',
                base_behavior_test='''    assert_eq!(total_coverage(&[Interval::new(0, 4), Interval::new(6, 10)]), 8);
''',
            ),
        ),
    ),
    # =========================================================================
    # 2. rs_byte_framer — Length-prefixed binary frame codec with checksum
    # =========================================================================
    CodebaseSpec(
        family="rs_byte_framer",
        language="rust",
        split="train",
        file_path="byte_framer.rs",
        all_symbols=(
            "FrameError",
            "checksum16",
            "encode_frame",
            "decode_frame",
            "decode_stream",
            "frame_overhead",
        ),
        base_code='''#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameError {
    Incomplete,
    TooLarge,
    BadMagic,
    ChecksumMismatch,
}

pub const MAGIC: [u8; 2] = [0x4B, 0x4E];

pub fn checksum16(data: &[u8]) -> u16 {
    let mut sum: u32 = 0;
    for &b in data {
        sum = (sum + b as u32) & 0xFFFF;
    }
    sum as u16
}

pub fn frame_overhead() -> usize {
    // 2 magic + 2 length + 2 checksum
    6
}

pub fn encode_frame(payload: &[u8], max_payload: usize) -> Result<Vec<u8>, FrameError> {
    if payload.len() > max_payload || payload.len() > u16::MAX as usize {
        return Err(FrameError::TooLarge);
    }
    let len = payload.len() as u16;
    let csum = checksum16(payload);
    let mut out = Vec::with_capacity(frame_overhead() + payload.len());
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(payload);
    out.extend_from_slice(&csum.to_be_bytes());
    Ok(out)
}

pub fn decode_frame(buf: &[u8], max_payload: usize) -> Result<(Vec<u8>, usize), FrameError> {
    if buf.len() < frame_overhead() {
        return Err(FrameError::Incomplete);
    }
    if buf[0..2] != MAGIC {
        return Err(FrameError::BadMagic);
    }
    let len = u16::from_be_bytes([buf[2], buf[3]]) as usize;
    if len > max_payload {
        return Err(FrameError::TooLarge);
    }
    let total = frame_overhead() + len;
    if buf.len() < total {
        return Err(FrameError::Incomplete);
    }
    let payload = &buf[4..4 + len];
    let want = u16::from_be_bytes([buf[4 + len], buf[5 + len]]);
    if checksum16(payload) != want {
        return Err(FrameError::ChecksumMismatch);
    }
    Ok((payload.to_vec(), total))
}

pub fn decode_stream(buf: &[u8], max_payload: usize) -> Result<(Vec<Vec<u8>>, usize), FrameError> {
    let mut frames = Vec::new();
    let mut offset = 0;
    while offset < buf.len() {
        match decode_frame(&buf[offset..], max_payload) {
            Ok((payload, used)) => {
                frames.push(payload);
                offset += used;
            }
            Err(FrameError::Incomplete) => break,
            Err(e) => return Err(e),
        }
    }
    Ok((frames, offset))
}
''',
        test_header='include!("byte_framer.rs");\n\n#[test]\nfn test_byte_framer() {\n',
        base_tests='''    let f1 = encode_frame(b"hello", 64).unwrap();
    let f2 = encode_frame(b"world", 64).unwrap();
    let mut stream = f1.clone();
    stream.extend_from_slice(&f2);
    let (frames, consumed) = decode_stream(&stream, 64).unwrap();
    assert_eq!(frames, vec![b"hello".to_vec(), b"world".to_vec()]);
    assert_eq!(consumed, stream.len());
''',
        test_footer="}\n",
        deltas=(
            EditDelta(
                delta_id="fletcher16_checksum",
                instruction="Upgrade `checksum16` from a simple byte sum to Fletcher-16 (`s1 = (s1 + b) % 255`, `s2 = (s2 + s1) % 255`, returning `((s2 << 8) | s1) as u16`) so byte-order swaps are detected.",
                old_block='''pub fn checksum16(data: &[u8]) -> u16 {
    let mut sum: u32 = 0;
    for &b in data {
        sum = (sum + b as u32) & 0xFFFF;
    }
    sum as u16
}''',
                new_block='''pub fn checksum16(data: &[u8]) -> u16 {
    let mut s1: u16 = 0;
    let mut s2: u16 = 0;
    for &b in data {
        s1 = (s1 + b as u16) % 255;
        s2 = (s2 + s1) % 255;
    }
    (s2 << 8) | s1
}''',
                touched_symbols=("checksum16",),
                test_body='''    assert_ne!(checksum16(b"ab"), checksum16(b"ba"));
''',
                base_behavior_test='''    assert_eq!(checksum16(b"ab"), checksum16(b"ba"));
''',
            ),
            EditDelta(
                delta_id="decode_check_magic_before_length",
                instruction="Fix `decode_frame` so if `buf.len() >= 2` and `buf[0..2] != MAGIC`, it immediately returns `Err(FrameError::BadMagic)` even when `buf.len() < frame_overhead()`.",
                old_block='''pub fn decode_frame(buf: &[u8], max_payload: usize) -> Result<(Vec<u8>, usize), FrameError> {
    if buf.len() < frame_overhead() {
        return Err(FrameError::Incomplete);
    }
    if buf[0..2] != MAGIC {
        return Err(FrameError::BadMagic);
    }''',
                new_block='''pub fn decode_frame(buf: &[u8], max_payload: usize) -> Result<(Vec<u8>, usize), FrameError> {
    if buf.len() >= 2 && buf[0..2] != MAGIC {
        return Err(FrameError::BadMagic);
    }
    if buf.len() < frame_overhead() {
        return Err(FrameError::Incomplete);
    }''',
                touched_symbols=("decode_frame",),
                test_body='''    assert_eq!(decode_frame(&[0x00, 0x01, 0x02], 64), Err(FrameError::BadMagic));
''',
                base_behavior_test='''    assert_eq!(decode_frame(&[0x00, 0x01, 0x02], 64), Err(FrameError::Incomplete));
''',
            ),
            EditDelta(
                delta_id="encode_reject_empty_when_zero_cap",
                instruction="Update `encode_frame` to reject empty payloads (`payload.is_empty()`) by returning `Err(FrameError::Incomplete)`.",
                old_block='''pub fn encode_frame(payload: &[u8], max_payload: usize) -> Result<Vec<u8>, FrameError> {
    if payload.len() > max_payload || payload.len() > u16::MAX as usize {
        return Err(FrameError::TooLarge);
    }''',
                new_block='''pub fn encode_frame(payload: &[u8], max_payload: usize) -> Result<Vec<u8>, FrameError> {
    if payload.is_empty() {
        return Err(FrameError::Incomplete);
    }
    if payload.len() > max_payload || payload.len() > u16::MAX as usize {
        return Err(FrameError::TooLarge);
    }''',
                touched_symbols=("encode_frame",),
                test_body='''    assert_eq!(encode_frame(b"", 64), Err(FrameError::Incomplete));
''',
                base_behavior_test='''    assert!(encode_frame(b"", 64).is_ok());
''',
            ),
            EditDelta(
                delta_id="decode_stream_resync_on_bad_magic",
                instruction="Update `decode_stream` so on `Err(FrameError::BadMagic)`, it advances `offset += 1` to resynchronize with the next valid `MAGIC` header instead of aborting the stream.",
                old_block='''            Err(FrameError::Incomplete) => break,
            Err(e) => return Err(e),''',
                new_block='''            Err(FrameError::BadMagic) => offset += 1,
            Err(FrameError::Incomplete) => break,
            Err(e) => return Err(e),''',
                touched_symbols=("decode_stream",),
                test_body='''    let mut noisy = vec![0xFF, 0xAA, 0xBB];
    noisy.extend_from_slice(&encode_frame(b"ok", 64).unwrap());
    let (fs, used) = decode_stream(&noisy, 64).unwrap();
    assert_eq!(fs, vec![b"ok".to_vec()]);
    assert_eq!(used, noisy.len());
''',
                base_behavior_test='''    let mut noisy = vec![0xFF, 0xAA, 0xBB];
    noisy.extend_from_slice(&encode_frame(b"ok", 64).unwrap());
    assert_eq!(decode_stream(&noisy, 64), Err(FrameError::BadMagic));
''',
            ),
            EditDelta(
                delta_id="checksum_cover_length_header",
                instruction="Add a helper function `pub fn find_magic(buf: &[u8]) -> Option<usize>` right after `frame_overhead` that returns the first byte offset where `MAGIC` occurs in `buf`.",
                old_block='''pub fn frame_overhead() -> usize {
    // 2 magic + 2 length + 2 checksum
    6
}''',
                new_block='''pub fn frame_overhead() -> usize {
    // 2 magic + 2 length + 2 checksum
    6
}

pub fn find_magic(buf: &[u8]) -> Option<usize> {
    buf.windows(2).position(|w| w == MAGIC)
}''',
                touched_symbols=("frame_overhead", "find_magic"),
                test_body='''    assert_eq!(find_magic(&[0x00, 0x4B, 0x4E, 0x01]), Some(1));
    assert_eq!(find_magic(&[0x00, 0x4B]), None);
''',
                base_behavior_test='''    assert_eq!(frame_overhead(), 6);
''',
            ),
        ),
    ),
    # =========================================================================
    # 3. rs_expr_eval — Recursive-descent arithmetic expression evaluator
    # =========================================================================
    CodebaseSpec(
        family="rs_expr_eval",
        language="rust",
        split="train",
        file_path="expr_eval.rs",
        all_symbols=(
            "Tok",
            "tokenize",
            "Parser",
            "eval_expr",
        ),
        base_code='''use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Tok {
    Num(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    LParen,
    RParen,
}

pub fn tokenize(input: &str) -> Result<Vec<Tok>, String> {
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < bytes.len() {
        let ch = bytes[i] as char;
        if ch.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match ch {
            '+' => { out.push(Tok::Plus); i += 1; }
            '-' => { out.push(Tok::Minus); i += 1; }
            '*' => { out.push(Tok::Star); i += 1; }
            '/' => { out.push(Tok::Slash); i += 1; }
            '(' => { out.push(Tok::LParen); i += 1; }
            ')' => { out.push(Tok::RParen); i += 1; }
            '0'..='9' | '.' => {
                let start = i;
                while i < bytes.len() && ((bytes[i] as char).is_ascii_digit() || bytes[i] == b'.') {
                    i += 1;
                }
                let v: f64 = input[start..i].parse().map_err(|_| "bad number".to_string())?;
                out.push(Tok::Num(v));
            }
            'a'..='z' | 'A'..='Z' | '_' => {
                let start = i;
                while i < bytes.len() && ((bytes[i] as char).is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                out.push(Tok::Ident(input[start..i].to_string()));
            }
            _ => return Err(format!("unexpected char: {}", ch)),
        }
    }
    Ok(out)
}

pub struct Parser<'a> {
    toks: &'a [Tok],
    pos: usize,
    vars: &'a HashMap<String, f64>,
}

impl<'a> Parser<'a> {
    pub fn new(toks: &'a [Tok], vars: &'a HashMap<String, f64>) -> Self {
        Self { toks, pos: 0, vars }
    }

    pub fn parse_expr(&mut self) -> Result<f64, String> {
        let mut val = self.parse_term()?;
        while let Some(tok) = self.toks.get(self.pos) {
            match tok {
                Tok::Plus => { self.pos += 1; val += self.parse_term()?; }
                Tok::Minus => { self.pos += 1; val -= self.parse_term()?; }
                _ => break,
            }
        }
        Ok(val)
    }

    pub fn parse_term(&mut self) -> Result<f64, String> {
        let mut val = self.parse_factor()?;
        while let Some(tok) = self.toks.get(self.pos) {
            match tok {
                Tok::Star => { self.pos += 1; val *= self.parse_factor()?; }
                Tok::Slash => {
                    self.pos += 1;
                    let rhs = self.parse_factor()?;
                    if rhs == 0.0 {
                        return Err("division by zero".to_string());
                    }
                    val /= rhs;
                }
                _ => break,
            }
        }
        Ok(val)
    }

    pub fn parse_factor(&mut self) -> Result<f64, String> {
        match self.toks.get(self.pos) {
            Some(Tok::Minus) => {
                self.pos += 1;
                Ok(-self.parse_factor()?)
            }
            Some(Tok::Num(v)) => {
                let n = *v;
                self.pos += 1;
                Ok(n)
            }
            Some(Tok::Ident(name)) => {
                self.pos += 1;
                self.vars.get(name).copied().ok_or_else(|| format!("unknown var: {}", name))
            }
            Some(Tok::LParen) => {
                self.pos += 1;
                let v = self.parse_expr()?;
                match self.toks.get(self.pos) {
                    Some(Tok::RParen) => { self.pos += 1; Ok(v) }
                    _ => Err("missing ')'".to_string()),
                }
            }
            _ => Err("unexpected token".to_string()),
        }
    }
}

pub fn eval_expr(input: &str, vars: &HashMap<String, f64>) -> Result<f64, String> {
    let toks = tokenize(input)?;
    let mut parser = Parser::new(&toks, vars);
    let val = parser.parse_expr()?;
    if parser.pos != toks.len() {
        return Err("trailing tokens".to_string());
    }
    Ok(val)
}
''',
        test_header='include!("expr_eval.rs");\n\n#[test]\nfn test_expr_eval() {\n',
        base_tests='''    let mut vars = HashMap::new();
    vars.insert("x".to_string(), 4.0);
    assert!((eval_expr("2 + 3 * x", &vars).unwrap() - 14.0).abs() < 1e-9);
    assert!(eval_expr("10 / (2 - 2)", &vars).is_err());
''',
        test_footer="}\n",
        deltas=(
            EditDelta(
                delta_id="unary_plus_support",
                instruction="Update `Parser::parse_factor` to support unary `+` (e.g., `+5`, `+(2 + 3)`).",
                old_block='''    pub fn parse_factor(&mut self) -> Result<f64, String> {
        match self.toks.get(self.pos) {
            Some(Tok::Minus) => {
                self.pos += 1;
                Ok(-self.parse_factor()?)
            }''',
                new_block='''    pub fn parse_factor(&mut self) -> Result<f64, String> {
        match self.toks.get(self.pos) {
            Some(Tok::Plus) => {
                self.pos += 1;
                self.parse_factor()
            }
            Some(Tok::Minus) => {
                self.pos += 1;
                Ok(-self.parse_factor()?)
            }''',
                touched_symbols=("Parser",),
                test_body='''    let vars = HashMap::new();
    assert!((eval_expr("+5 + +(2 * 3)", &vars).unwrap() - 11.0).abs() < 1e-9);
''',
                base_behavior_test='''    let vars = HashMap::new();
    assert!(eval_expr("+5", &vars).is_err());
''',
            ),
            EditDelta(
                delta_id="empty_input_error_msg",
                instruction="In `eval_expr`, check `if toks.is_empty()` and return `Err(\"empty expression\".to_string())` before parsing.",
                old_block='''pub fn eval_expr(input: &str, vars: &HashMap<String, f64>) -> Result<f64, String> {
    let toks = tokenize(input)?;
    let mut parser = Parser::new(&toks, vars);''',
                new_block='''pub fn eval_expr(input: &str, vars: &HashMap<String, f64>) -> Result<f64, String> {
    let toks = tokenize(input)?;
    if toks.is_empty() {
        return Err("empty expression".to_string());
    }
    let mut parser = Parser::new(&toks, vars);''',
                touched_symbols=("eval_expr",),
                test_body='''    let vars = HashMap::new();
    assert_eq!(eval_expr("   ", &vars), Err("empty expression".to_string()));
''',
                base_behavior_test='''    let vars = HashMap::new();
    assert_eq!(eval_expr("   ", &vars), Err("unexpected token".to_string()));
''',
            ),
            EditDelta(
                delta_id="reject_nonfinite_result",
                instruction="In `eval_expr`, verify `val.is_finite()` after parsing and return `Err(\"non-finite result\".to_string())` if the evaluated value is infinite or NaN.",
                old_block='''    if parser.pos != toks.len() {
        return Err("trailing tokens".to_string());
    }
    Ok(val)''',
                new_block='''    if parser.pos != toks.len() {
        return Err("trailing tokens".to_string());
    }
    if !val.is_finite() {
        return Err("non-finite result".to_string());
    }
    Ok(val)''',
                touched_symbols=("eval_expr",),
                test_body='''    let mut vars = HashMap::new();
    vars.insert("big".to_string(), f64::MAX);
    assert_eq!(eval_expr("big * 2", &vars), Err("non-finite result".to_string()));
''',
                base_behavior_test='''    let mut vars = HashMap::new();
    vars.insert("big".to_string(), f64::MAX);
    assert!(eval_expr("big * 2", &vars).unwrap().is_infinite());
''',
            ),
            EditDelta(
                delta_id="tokenize_reject_bare_dot",
                instruction="Fix `tokenize` to reject a bare `.` or multiple decimal points in a number literal with `Err(\"bad number\".to_string())` and check `dot_count <= 1` explicitly.",
                old_block='''            '0'..='9' | '.' => {
                let start = i;
                while i < bytes.len() && ((bytes[i] as char).is_ascii_digit() || bytes[i] == b'.') {
                    i += 1;
                }
                let v: f64 = input[start..i].parse().map_err(|_| "bad number".to_string())?;
                out.push(Tok::Num(v));
            }''',
                new_block='''            '0'..='9' | '.' => {
                let start = i;
                let mut dots = 0;
                while i < bytes.len() && ((bytes[i] as char).is_ascii_digit() || bytes[i] == b'.') {
                    if bytes[i] == b'.' {
                        dots += 1;
                    }
                    i += 1;
                }
                let slice = &input[start..i];
                if dots > 1 || slice == "." || slice.ends_with('.') {
                    return Err("bad number".to_string());
                }
                let v: f64 = slice.parse().map_err(|_| "bad number".to_string())?;
                out.push(Tok::Num(v));
            }''',
                touched_symbols=("tokenize",),
                test_body='''    assert!(tokenize("3.").is_err());
    assert!(tokenize("3.5").is_ok());
''',
                base_behavior_test='''    assert!(tokenize("3.").is_ok());
''',
            ),
            EditDelta(
                delta_id="builtin_pi_constant",
                instruction="Update `Parser::parse_factor` so if an identifier is not found in `self.vars`, it resolves built-in constants `PI` (`std::f64::consts::PI`) and `E` (`std::f64::consts::E`) before returning an unknown-variable error.",
                old_block='''            Some(Tok::Ident(name)) => {
                self.pos += 1;
                self.vars.get(name).copied().ok_or_else(|| format!("unknown var: {}", name))
            }''',
                new_block='''            Some(Tok::Ident(name)) => {
                self.pos += 1;
                if let Some(&v) = self.vars.get(name) {
                    Ok(v)
                } else if name == "PI" {
                    Ok(std::f64::consts::PI)
                } else if name == "E" {
                    Ok(std::f64::consts::E)
                } else {
                    Err(format!("unknown var: {}", name))
                }
            }''',
                touched_symbols=("Parser",),
                test_body='''    let vars = HashMap::new();
    assert!((eval_expr("2 * PI", &vars).unwrap() - 2.0 * std::f64::consts::PI).abs() < 1e-9);
''',
                base_behavior_test='''    let vars = HashMap::new();
    assert!(eval_expr("2 * PI", &vars).is_err());
''',
            ),
        ),
    ),
    # =========================================================================
    # 4. rs_trie_index — Prefix trie autocomplete engine with weights
    # =========================================================================
    CodebaseSpec(
        family="rs_trie_index",
        language="rust",
        split="train",
        file_path="trie_index.rs",
        all_symbols=(
            "TrieNode",
            "TrieIndex",
        ),
        base_code='''use std::collections::BTreeMap;

#[derive(Default)]
pub struct TrieNode {
    children: BTreeMap<char, TrieNode>,
    weight: Option<u64>,
}

#[derive(Default)]
pub struct TrieIndex {
    root: TrieNode,
    count: usize,
}

impl TrieIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn insert(&mut self, word: &str, weight: u64) {
        let mut node = &mut self.root;
        for ch in word.chars() {
            node = node.children.entry(ch).or_default();
        }
        if node.weight.is_none() {
            self.count += 1;
        }
        node.weight = Some(weight);
    }

    pub fn get_weight(&self, word: &str) -> Option<u64> {
        let mut node = &self.root;
        for ch in word.chars() {
            node = node.children.get(&ch)?;
        }
        node.weight
    }

    pub fn remove(&mut self, word: &str) -> bool {
        let mut node = &mut self.root;
        for ch in word.chars() {
            match node.children.get_mut(&ch) {
                Some(next) => node = next,
                None => return false,
            }
        }
        if node.weight.take().is_some() {
            self.count -= 1;
            true
        } else {
            false
        }
    }

    fn collect(node: &TrieNode, buf: &mut String, out: &mut Vec<(String, u64)>) {
        if let Some(w) = node.weight {
            out.push((buf.clone(), w));
        }
        for (&ch, child) in &node.children {
            buf.push(ch);
            Self::collect(child, buf, out);
            buf.pop();
        }
    }

    pub fn suggest(&self, prefix: &str, limit: usize) -> Vec<String> {
        if limit == 0 {
            return Vec::new();
        }
        let mut node = &self.root;
        for ch in prefix.chars() {
            match node.children.get(&ch) {
                Some(next) => node = next,
                None => return Vec::new(),
            }
        }
        let mut matches = Vec::new();
        let mut buf = prefix.to_string();
        Self::collect(node, &mut buf, &mut matches);
        matches.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        matches.into_iter().take(limit).map(|(w, _)| w).collect()
    }

    pub fn count_prefix(&self, prefix: &str) -> usize {
        let mut node = &self.root;
        for ch in prefix.chars() {
            match node.children.get(&ch) {
                Some(next) => node = next,
                None => return 0,
            }
        }
        let mut matches = Vec::new();
        let mut buf = prefix.to_string();
        Self::collect(node, &mut buf, &mut matches);
        matches.len()
    }
}
''',
        test_header='include!("trie_index.rs");\n\n#[test]\nfn test_trie_index() {\n',
        base_tests='''    let mut t = TrieIndex::new();
    t.insert("rust", 10);
    t.insert("rustup", 25);
    t.insert("ruby", 15);
    assert_eq!(t.suggest("ru", 2), vec!["rustup".to_string(), "ruby".to_string()]);
    assert_eq!(t.count_prefix("rust"), 2);
''',
        test_footer="}\n",
        deltas=(
            EditDelta(
                delta_id="insert_accumulate_weight",
                instruction="Change `TrieIndex::insert` so inserting an already-present word ADDS `weight` to the existing weight (using `saturating_add`) instead of overwriting it.",
                old_block='''        if node.weight.is_none() {
            self.count += 1;
        }
        node.weight = Some(weight);''',
                new_block='''        match node.weight {
            Some(cur) => node.weight = Some(cur.saturating_add(weight)),
            None => {
                self.count += 1;
                node.weight = Some(weight);
            }
        }''',
                touched_symbols=("TrieIndex",),
                test_body='''    let mut t = TrieIndex::new();
    t.insert("go", 5);
    t.insert("go", 7);
    assert_eq!(t.get_weight("go"), Some(12));
''',
                base_behavior_test='''    let mut t = TrieIndex::new();
    t.insert("go", 5);
    t.insert("go", 7);
    assert_eq!(t.get_weight("go"), Some(7));
''',
            ),
            EditDelta(
                delta_id="get_weight_case_insensitive",
                instruction="Update `TrieIndex::get_weight` to lowercase `word` before traversal (`for ch in word.to_lowercase().chars()`).",
                old_block='''    pub fn get_weight(&self, word: &str) -> Option<u64> {
        let mut node = &self.root;
        for ch in word.chars() {
            node = node.children.get(&ch)?;
        }
        node.weight
    }''',
                new_block='''    pub fn get_weight(&self, word: &str) -> Option<u64> {
        let mut node = &self.root;
        for ch in word.to_lowercase().chars() {
            node = node.children.get(&ch)?;
        }
        node.weight
    }''',
                touched_symbols=("TrieIndex",),
                test_body='''    let mut t = TrieIndex::new();
    t.insert("cargo", 9);
    assert_eq!(t.get_weight("CARGO"), Some(9));
''',
                base_behavior_test='''    let mut t = TrieIndex::new();
    t.insert("cargo", 9);
    assert_eq!(t.get_weight("CARGO"), None);
''',
            ),
            EditDelta(
                delta_id="remove_reject_empty_key",
                instruction="In `TrieIndex::remove`, return `false` immediately if `word.is_empty()`.",
                old_block='''    pub fn remove(&mut self, word: &str) -> bool {
        let mut node = &mut self.root;''',
                new_block='''    pub fn remove(&mut self, word: &str) -> bool {
        if word.is_empty() {
            return false;
        }
        let mut node = &mut self.root;''',
                touched_symbols=("TrieIndex",),
                test_body='''    let mut t = TrieIndex::new();
    t.insert("", 1);
    assert!(!t.remove(""));
''',
                base_behavior_test='''    let mut t = TrieIndex::new();
    t.insert("", 1);
    assert!(t.remove(""));
''',
            ),
            EditDelta(
                delta_id="suggest_exclude_exact_match",
                instruction="Update `TrieIndex::suggest` to exclude entries whose weight is `0` from the returned suggestions.",
                old_block='''        Self::collect(node, &mut buf, &mut matches);
        matches.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        matches.into_iter().take(limit).map(|(w, _)| w).collect()''',
                new_block='''        Self::collect(node, &mut buf, &mut matches);
        matches.retain(|(_, w)| *w > 0);
        matches.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        matches.into_iter().take(limit).map(|(w, _)| w).collect()''',
                touched_symbols=("TrieIndex",),
                test_body='''    let mut t = TrieIndex::new();
    t.insert("alpha", 0);
    t.insert("alpine", 5);
    assert_eq!(t.suggest("al", 5), vec!["alpine".to_string()]);
''',
                base_behavior_test='''    let mut t = TrieIndex::new();
    t.insert("alpha", 0);
    t.insert("alpine", 5);
    assert_eq!(t.suggest("al", 5).len(), 2);
''',
            ),
            EditDelta(
                delta_id="count_prefix_no_alloc",
                instruction="Update `TrieIndex::count_prefix` to only count matching words with weight strictly greater than `0`.",
                old_block='''        Self::collect(node, &mut buf, &mut matches);
        matches.len()''',
                new_block='''        Self::collect(node, &mut buf, &mut matches);
        matches.iter().filter(|(_, w)| *w > 0).count()''',
                touched_symbols=("TrieIndex",),
                test_body='''    let mut t = TrieIndex::new();
    t.insert("cat", 0);
    t.insert("car", 3);
    assert_eq!(t.count_prefix("ca"), 1);
''',
                base_behavior_test='''    let mut t = TrieIndex::new();
    t.insert("cat", 0);
    t.insert("car", 3);
    assert_eq!(t.count_prefix("ca"), 2);
''',
            ),
        ),
    ),
    # =========================================================================
    # 5. rs_arena_pool — Generational-index slot arena with free-list recycling
    # =========================================================================
    CodebaseSpec(
        family="rs_arena_pool",
        language="rust",
        split="train",
        file_path="arena_pool.rs",
        all_symbols=(
            "Handle",
            "Slot",
            "Arena",
        ),
        base_code='''#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Handle {
    pub index: usize,
    pub generation: u64,
}

struct Slot<T> {
    generation: u64,
    value: Option<T>,
}

pub struct Arena<T> {
    slots: Vec<Slot<T>>,
    free_list: Vec<usize>,
    live: usize,
}

impl<T> Arena<T> {
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_list: Vec::new(),
            live: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.live
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub fn insert(&mut self, value: T) -> Handle {
        self.live += 1;
        if let Some(index) = self.free_list.pop() {
            let slot = &mut self.slots[index];
            slot.value = Some(value);
            return Handle {
                index,
                generation: slot.generation,
            };
        }
        let index = self.slots.len();
        self.slots.push(Slot {
            generation: 1,
            value: Some(value),
        });
        Handle {
            index,
            generation: 1,
        }
    }

    pub fn get(&self, handle: Handle) -> Option<&T> {
        let slot = self.slots.get(handle.index)?;
        if slot.generation != handle.generation {
            return None;
        }
        slot.value.as_ref()
    }

    pub fn get_mut(&mut self, handle: Handle) -> Option<&mut T> {
        let slot = self.slots.get_mut(handle.index)?;
        if slot.generation != handle.generation {
            return None;
        }
        slot.value.as_mut()
    }

    pub fn remove(&mut self, handle: Handle) -> Option<T> {
        let slot = self.slots.get_mut(handle.index)?;
        if slot.generation != handle.generation {
            return None;
        }
        let val = slot.value.take()?;
        slot.generation += 1;
        self.free_list.push(handle.index);
        self.live -= 1;
        Some(val)
    }

    pub fn handles(&self) -> Vec<Handle> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(index, slot)| {
                slot.value.as_ref().map(|_| Handle {
                    index,
                    generation: slot.generation,
                })
            })
            .collect()
    }

    pub fn clear(&mut self) {
        self.free_list.clear();
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.value.take().is_some() {
                slot.generation += 1;
            }
            self.free_list.push(idx);
        }
        self.live = 0;
    }
}
''',
        test_header='include!("arena_pool.rs");\n\n#[test]\nfn test_arena_pool() {\n',
        base_tests='''    let mut arena = Arena::new();
    let h1 = arena.insert(10);
    let h2 = arena.insert(20);
    assert_eq!(arena.remove(h1), Some(10));
    assert_eq!(arena.get(h1), None);
    let h3 = arena.insert(30);
    assert_eq!(h3.index, h1.index);
    assert_ne!(h3.generation, h1.generation);
    assert_eq!(arena.get(h2), Some(&20));
''',
        test_footer="}\n",
        deltas=(
            EditDelta(
                delta_id="remove_wrapping_generation",
                instruction="In `Arena::remove`, increment `slot.generation` with `slot.generation.wrapping_add(1)` (and skip `0` by setting to `1` if it wraps to `0`) so generation counters never panic on overflow.",
                old_block='''        let val = slot.value.take()?;
        slot.generation += 1;
        self.free_list.push(handle.index);''',
                new_block='''        let val = slot.value.take()?;
        slot.generation = slot.generation.wrapping_add(1);
        if slot.generation == 0 {
            slot.generation = 1;
        }
        self.free_list.push(handle.index);''',
                touched_symbols=("Arena",),
                test_body='''    let mut a = Arena::new();
    let mut h = a.insert(1);
    a.slots[h.index].generation = u64::MAX;
    h.generation = u64::MAX;
    assert_eq!(a.remove(h), Some(1));
    assert_eq!(a.slots[h.index].generation, 1);
''',
                base_behavior_test='''    let mut a = Arena::new();
    let h = a.insert(1);
    assert_eq!(a.remove(h), Some(1));
    assert_eq!(a.slots[h.index].generation, 2);
''',
            ),
            EditDelta(
                delta_id="clear_reverse_free_list_order",
                instruction="Update `Arena::clear` so `free_list` is populated in descending index order (`(0..self.slots.len()).rev()`) so subsequent `insert()` calls recycle index `0` first instead of the highest slot index.",
                old_block='''    pub fn clear(&mut self) {
        self.free_list.clear();
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.value.take().is_some() {
                slot.generation += 1;
            }
            self.free_list.push(idx);
        }
        self.live = 0;
    }''',
                new_block='''    pub fn clear(&mut self) {
        self.free_list.clear();
        for slot in &mut self.slots {
            if slot.value.take().is_some() {
                slot.generation += 1;
            }
        }
        for idx in (0..self.slots.len()).rev() {
            self.free_list.push(idx);
        }
        self.live = 0;
    }''',
                touched_symbols=("Arena",),
                test_body='''    let mut a = Arena::new();
    a.insert(1);
    a.insert(2);
    a.clear();
    assert_eq!(a.free_list, vec![1, 0]);
''',
                base_behavior_test='''    let mut a = Arena::new();
    a.insert(1);
    a.insert(2);
    a.clear();
    assert_eq!(a.free_list, vec![0, 1]);
''',
            ),
            EditDelta(
                delta_id="get_reject_zero_generation",
                instruction="In `Arena::get`, immediately return `None` if `handle.generation == 0`.",
                old_block='''    pub fn get(&self, handle: Handle) -> Option<&T> {
        let slot = self.slots.get(handle.index)?;''',
                new_block='''    pub fn get(&self, handle: Handle) -> Option<&T> {
        if handle.generation == 0 {
            return None;
        }
        let slot = self.slots.get(handle.index)?;''',
                touched_symbols=("Arena",),
                test_body='''    let mut a = Arena::new();
    a.insert(42);
    a.slots[0].generation = 0;
    assert_eq!(a.get(Handle { index: 0, generation: 0 }), None);
''',
                base_behavior_test='''    let mut a = Arena::new();
    a.insert(42);
    a.slots[0].generation = 0;
    assert_eq!(a.get(Handle { index: 0, generation: 0 }), Some(&42));
''',
            ),
            EditDelta(
                delta_id="insert_min_index_reuse",
                instruction="Update `Arena::insert` so when recycling from `free_list`, it picks the smallest available index instead of popping the last pushed slot.",
                old_block='''        if let Some(index) = self.free_list.pop() {
            let slot = &mut self.slots[index];''',
                new_block='''        if !self.free_list.is_empty() {
            let mut min_pos = 0;
            for i in 1..self.free_list.len() {
                if self.free_list[i] < self.free_list[min_pos] {
                    min_pos = i;
                }
            }
            let index = self.free_list.swap_remove(min_pos);
            let slot = &mut self.slots[index];''',
                touched_symbols=("Arena",),
                test_body='''    let mut a = Arena::new();
    let h0 = a.insert(10);
    let h1 = a.insert(20);
    a.remove(h0);
    a.remove(h1);
    assert_eq!(a.insert(30).index, 0);
''',
                base_behavior_test='''    let mut a = Arena::new();
    let h0 = a.insert(10);
    let h1 = a.insert(20);
    a.remove(h0);
    a.remove(h1);
    assert_eq!(a.insert(30).index, 1);
''',
            ),
            EditDelta(
                delta_id="capacity_free_count_check",
                instruction="Update `Arena::handles` to sort returned handles by `(generation, index)` ascending instead of slot index order.",
                old_block='''    pub fn handles(&self) -> Vec<Handle> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(index, slot)| {
                slot.value.as_ref().map(|_| Handle {
                    index,
                    generation: slot.generation,
                })
            })
            .collect()
    }''',
                new_block='''    pub fn handles(&self) -> Vec<Handle> {
        let mut out: Vec<Handle> = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(index, slot)| {
                slot.value.as_ref().map(|_| Handle {
                    index,
                    generation: slot.generation,
                })
            })
            .collect();
        out.sort_by_key(|h| (h.generation, h.index));
        out
    }''',
                touched_symbols=("Arena",),
                test_body='''    let mut a = Arena::new();
    let h0 = a.insert("a");
    let h1 = a.insert("b");
    a.remove(h0);
    let h0_new = a.insert("c");
    assert_eq!(a.handles(), vec![h1, h0_new]);
''',
                base_behavior_test='''    let mut a = Arena::new();
    let h0 = a.insert("a");
    let h1 = a.insert("b");
    a.remove(h0);
    let h0_new = a.insert("c");
    assert_eq!(a.handles(), vec![h0_new, h1]);
''',
            ),
        ),
    ),
    # =========================================================================
    # 6. rs_text_wrapper — Word wrapper, hanging indent & ANSI width stripper
    # =========================================================================
    CodebaseSpec(
        family="rs_text_wrapper",
        language="rust",
        split="train",
        file_path="text_wrapper.rs",
        all_symbols=(
            "strip_ansi",
            "visible_len",
            "wrap_words",
            "hanging_indent",
            "truncate_ellipsis",
        ),
        base_code='''pub fn strip_ansi(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            while let Some(c) = chars.next() {
                if c == 'm' {
                    break;
                }
            }
            continue;
        }
        out.push(ch);
    }
    out
}

pub fn visible_len(input: &str) -> usize {
    strip_ansi(input).chars().count()
}

pub fn wrap_words(text: &str, width: usize) -> Vec<String> {
    if width == 0 {
        return Vec::new();
    }
    let mut lines: Vec<String> = Vec::new();
    let mut cur = String::new();
    for word in text.split_whitespace() {
        if cur.is_empty() {
            cur.push_str(word);
        } else if cur.chars().count() + 1 + word.chars().count() <= width {
            cur.push(' ');
            cur.push_str(word);
        } else {
            lines.push(cur);
            cur = word.to_string();
        }
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    lines
}

pub fn hanging_indent(text: &str, width: usize, indent: usize) -> Vec<String> {
    if width == 0 {
        return Vec::new();
    }
    let first_lines = wrap_words(text, width);
    let pad = " ".repeat(indent);
    first_lines
        .into_iter()
        .enumerate()
        .map(|(i, ln)| if i == 0 { ln } else { format!("{}{}", pad, ln) })
        .collect()
}

pub fn truncate_ellipsis(input: &str, max_chars: usize) -> String {
    let chars: Vec<char> = input.chars().collect();
    if chars.len() <= max_chars {
        return input.to_string();
    }
    if max_chars <= 3 {
        return chars[..max_chars].iter().collect();
    }
    let prefix: String = chars[..max_chars - 3].iter().collect();
    format!("{}...", prefix)
}
''',
        test_header='include!("text_wrapper.rs");\n\n#[test]\nfn test_text_wrapper() {\n',
        base_tests='''    assert_eq!(strip_ansi("\x1b[31mred\x1b[0m"), "red");
    assert_eq!(wrap_words("one two three", 7), vec!["one two", "three"]);
    assert_eq!(truncate_ellipsis("abcdef", 5), "ab...");
''',
        test_footer="}\n",
        deltas=(
            EditDelta(
                delta_id="strip_ansi_any_csi_final_byte",
                instruction="Fix `strip_ansi` to terminate CSI escape sequences on ANY final byte in `'@'..='~'` (e.g., cursor moves `\x1b[2K`, `\x1b[1A`), not just `'m'`.",
                old_block='''            while let Some(c) = chars.next() {
                if c == 'm' {
                    break;
                }
            }''',
                new_block='''            while let Some(c) = chars.next() {
                if ('@'..='~').contains(&c) {
                    break;
                }
            }''',
                touched_symbols=("strip_ansi",),
                test_body='''    assert_eq!(strip_ansi("\x1b[2Khello\x1b[1A"), "hello");
''',
                base_behavior_test='''    assert_eq!(strip_ansi("\x1b[2Khello"), "");
''',
            ),
            EditDelta(
                delta_id="wrap_break_long_words",
                instruction="Update `wrap_words` so any single word longer than `width` characters is split into chunks of at most `width` characters instead of overflowing the line width.",
                old_block='''    for word in text.split_whitespace() {
        if cur.is_empty() {
            cur.push_str(word);
        } else if cur.chars().count() + 1 + word.chars().count() <= width {
            cur.push(' ');
            cur.push_str(word);
        } else {
            lines.push(cur);
            cur = word.to_string();
        }
    }''',
                new_block='''    for word in text.split_whitespace() {
        let wchars: Vec<char> = word.chars().collect();
        if wchars.len() > width {
            if !cur.is_empty() {
                lines.push(cur);
                cur = String::new();
            }
            for chunk in wchars.chunks(width) {
                lines.push(chunk.iter().collect());
            }
            continue;
        }
        if cur.is_empty() {
            cur.push_str(word);
        } else if cur.chars().count() + 1 + wchars.len() <= width {
            cur.push(' ');
            cur.push_str(word);
        } else {
            lines.push(cur);
            cur = word.to_string();
        }
    }''',
                touched_symbols=("wrap_words",),
                test_body='''    assert_eq!(wrap_words("hi abcdefg", 4), vec!["hi", "abcd", "efg"]);
''',
                base_behavior_test='''    assert_eq!(wrap_words("hi abcdefg", 4), vec!["hi", "abcdefg"]);
''',
            ),
            EditDelta(
                delta_id="hanging_indent_respect_total_width",
                instruction="Fix `hanging_indent` so continuation lines are wrapped to `width.saturating_sub(indent).max(1)` before prepending the `indent` spaces so total line width stays within `width`.",
                old_block='''pub fn hanging_indent(text: &str, width: usize, indent: usize) -> Vec<String> {
    if width == 0 {
        return Vec::new();
    }
    let first_lines = wrap_words(text, width);
    let pad = " ".repeat(indent);
    first_lines
        .into_iter()
        .enumerate()
        .map(|(i, ln)| if i == 0 { ln } else { format!("{}{}", pad, ln) })
        .collect()
}''',
                new_block='''pub fn hanging_indent(text: &str, width: usize, indent: usize) -> Vec<String> {
    if width == 0 {
        return Vec::new();
    }
    let pad = " ".repeat(indent);
    let cont_width = width.saturating_sub(indent).max(1);
    let mut lines: Vec<String> = Vec::new();
    let mut cur = String::new();
    for word in text.split_whitespace() {
        let limit = if lines.is_empty() { width } else { cont_width };
        if cur.is_empty() {
            cur.push_str(word);
        } else if cur.chars().count() + 1 + word.chars().count() <= limit {
            cur.push(' ');
            cur.push_str(word);
        } else {
            lines.push(if lines.is_empty() { cur } else { format!("{}{}", pad, cur) });
            cur = word.to_string();
        }
    }
    if !cur.is_empty() {
        lines.push(if lines.is_empty() { cur } else { format!("{}{}", pad, cur) });
    }
    lines
}''',
                touched_symbols=("hanging_indent",),
                test_body='''    let out = hanging_indent("aa bb cc dd", 6, 2);
    assert_eq!(out, vec!["aa bb", "  cc", "  dd"]);
''',
                base_behavior_test='''    let out = hanging_indent("aa bb cc dd", 6, 2);
    assert_eq!(out, vec!["aa bb", "  cc dd"]);
''',
            ),
            EditDelta(
                delta_id="truncate_trim_trailing_space_before_dots",
                instruction="Update `truncate_ellipsis` to trim trailing whitespace from the truncated prefix before appending `...`.",
                old_block='''    let prefix: String = chars[..max_chars - 3].iter().collect();
    format!("{}...", prefix)''',
                new_block='''    let prefix: String = chars[..max_chars - 3].iter().collect();
    format!("{}...", prefix.trim_end())''',
                touched_symbols=("truncate_ellipsis",),
                test_body='''    assert_eq!(truncate_ellipsis("hi world", 6), "hi...");
''',
                base_behavior_test='''    assert_eq!(truncate_ellipsis("hi world", 6), "hi ...");
''',
            ),
            EditDelta(
                delta_id="visible_len_expand_tabs",
                instruction="Update `visible_len` so tab characters (`'\\t'`) count as 4 columns instead of 1.",
                old_block='''pub fn visible_len(input: &str) -> usize {
    strip_ansi(input).chars().count()
}''',
                new_block=r'''pub fn visible_len(input: &str) -> usize {
    strip_ansi(input)
        .chars()
        .map(|c| if c == '\t' { 4 } else { 1 })
        .sum()
}''',
                touched_symbols=("visible_len",),
                test_body=r'''    assert_eq!(visible_len("a\tb"), 6);
''',
                base_behavior_test=r'''    assert_eq!(visible_len("a\tb"), 3);
''',
            ),
        ),
    ),
    # =========================================================================
    # 7. [VAL] rs_val_bloom_filter — Double-hashed Bloom filter (HELD-OUT VAL)
    # =========================================================================
    CodebaseSpec(
        family="rs_val_bloom_filter",
        language="rust",
        split="val",
        file_path="bloom_filter.rs",
        all_symbols=(
            "BloomFilter",
            "fnv1a_hash",
            "djb2_hash",
        ),
        base_code='''pub fn fnv1a_hash(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub fn djb2_hash(bytes: &[u8]) -> u64 {
    let mut h: u64 = 5381;
    for &b in bytes {
        h = h.wrapping_shl(5).wrapping_add(h).wrapping_add(b as u64);
    }
    h
}

pub struct BloomFilter {
    bits: Vec<u64>,
    num_bits: usize,
    num_hashes: usize,
    inserted: usize,
}

impl BloomFilter {
    pub fn new(num_bits: usize, num_hashes: usize) -> Self {
        let nb = num_bits.max(64);
        let nh = num_hashes.max(1);
        let words = (nb + 63) / 64;
        Self {
            bits: vec![0u64; words],
            num_bits: nb,
            num_hashes: nh,
            inserted: 0,
        }
    }

    fn positions(&self, item: &[u8]) -> Vec<usize> {
        let h1 = fnv1a_hash(item);
        let h2 = djb2_hash(item) | 1;
        (0..self.num_hashes)
            .map(|i| {
                let combined = h1.wrapping_add((i as u64).wrapping_mul(h2));
                (combined as usize) % self.num_bits
            })
            .collect()
    }

    pub fn insert(&mut self, item: &[u8]) {
        for pos in self.positions(item) {
            self.bits[pos / 64] |= 1u64 << (pos % 64);
        }
        self.inserted += 1;
    }

    pub fn contains(&self, item: &[u8]) -> bool {
        self.positions(item)
            .into_iter()
            .all(|pos| (self.bits[pos / 64] & (1u64 << (pos % 64))) != 0)
    }

    pub fn set_bits(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }

    pub fn fill_ratio(&self) -> f64 {
        self.set_bits() as f64 / self.num_bits as f64
    }

    pub fn union_with(&mut self, other: &BloomFilter) -> bool {
        if self.num_bits != other.num_bits || self.num_hashes != other.num_hashes {
            return false;
        }
        for (a, &b) in self.bits.iter_mut().zip(&other.bits) {
            *a |= b;
        }
        self.inserted += other.inserted;
        true
    }

    pub fn clear(&mut self) {
        for w in &mut self.bits {
            *w = 0;
        }
        self.inserted = 0;
    }
}
''',
        test_header='include!("bloom_filter.rs");\n\n#[test]\nfn test_bloom_filter() {\n',
        base_tests='''    let mut bf = BloomFilter::new(256, 3);
    bf.insert(b"alpha");
    bf.insert(b"beta");
    assert!(bf.contains(b"alpha"));
    assert!(bf.contains(b"beta"));
    assert!(!bf.contains(b"gamma_not_inserted_xyz"));
''',
        test_footer="}\n",
        deltas=(
            EditDelta(
                delta_id="insert_skip_empty_bytes",
                instruction="Update `BloomFilter::insert` to ignore empty slices (`item.is_empty()`) without setting bits or incrementing `self.inserted`.",
                old_block='''    pub fn insert(&mut self, item: &[u8]) {
        for pos in self.positions(item) {
            self.bits[pos / 64] |= 1u64 << (pos % 64);
        }
        self.inserted += 1;
    }''',
                new_block='''    pub fn insert(&mut self, item: &[u8]) {
        if item.is_empty() {
            return;
        }
        for pos in self.positions(item) {
            self.bits[pos / 64] |= 1u64 << (pos % 64);
        }
        self.inserted += 1;
    }''',
                touched_symbols=("BloomFilter",),
                test_body='''    let mut b = BloomFilter::new(128, 3);
    b.insert(b"");
    assert_eq!(b.set_bits(), 0);
''',
                base_behavior_test='''    let mut b = BloomFilter::new(128, 3);
    b.insert(b"");
    assert!(b.set_bits() > 0);
''',
            ),
            EditDelta(
                delta_id="contains_empty_returns_false",
                instruction="Update `BloomFilter::contains` to return `false` immediately when `item.is_empty()`.",
                old_block='''    pub fn contains(&self, item: &[u8]) -> bool {
        self.positions(item)''',
                new_block='''    pub fn contains(&self, item: &[u8]) -> bool {
        if item.is_empty() {
            return false;
        }
        self.positions(item)''',
                touched_symbols=("BloomFilter",),
                test_body='''    let mut b = BloomFilter::new(128, 3);
    for w in &mut b.bits { *w = u64::MAX; }
    assert!(!b.contains(b""));
''',
                base_behavior_test='''    let mut b = BloomFilter::new(128, 3);
    for w in &mut b.bits { *w = u64::MAX; }
    assert!(b.contains(b""));
''',
            ),
            EditDelta(
                delta_id="fill_ratio_fp_estimate",
                instruction="Update `BloomFilter::fill_ratio` to clamp the returned value into `[0.0, 1.0]` even if unused padding bits were set.",
                old_block='''    pub fn fill_ratio(&self) -> f64 {
        self.set_bits() as f64 / self.num_bits as f64
    }''',
                new_block='''    pub fn fill_ratio(&self) -> f64 {
        (self.set_bits() as f64 / self.num_bits as f64).min(1.0)
    }''',
                touched_symbols=("BloomFilter",),
                test_body='''    let mut b = BloomFilter::new(70, 2);
    for w in &mut b.bits { *w = u64::MAX; }
    assert_eq!(b.fill_ratio(), 1.0);
''',
                base_behavior_test='''    let mut b = BloomFilter::new(70, 2);
    for w in &mut b.bits { *w = u64::MAX; }
    assert!(b.fill_ratio() > 1.0);
''',
            ),
            EditDelta(
                delta_id="union_saturating_inserted",
                instruction="In `BloomFilter::union_with`, use `self.inserted.saturating_add(other.inserted)` and return `true` without modifying `self` if `other.inserted == 0`.",
                old_block='''        for (a, &b) in self.bits.iter_mut().zip(&other.bits) {
            *a |= b;
        }
        self.inserted += other.inserted;
        true''',
                new_block='''        if other.inserted == 0 {
            return true;
        }
        for (a, &b) in self.bits.iter_mut().zip(&other.bits) {
            *a |= b;
        }
        self.inserted = self.inserted.saturating_add(other.inserted);
        true''',
                touched_symbols=("BloomFilter",),
                test_body='''    let mut a = BloomFilter::new(64, 2);
    let mut b = BloomFilter::new(64, 2);
    a.inserted = usize::MAX;
    b.insert(b"x");
    assert!(a.union_with(&b));
    assert_eq!(a.inserted, usize::MAX);
''',
                base_behavior_test='''    let mut a = BloomFilter::new(64, 2);
    let mut b = BloomFilter::new(64, 2);
    a.insert(b"x");
    b.insert(b"y");
    assert!(a.union_with(&b));
    assert!(a.contains(b"x") && a.contains(b"y"));
''',
            ),
            EditDelta(
                delta_id="clear_shrink_false_reset",
                instruction="Update `BloomFilter::clear` to return the number of previously inserted items (`usize`) before resetting `self.inserted = 0`.",
                old_block='''    pub fn clear(&mut self) {
        for w in &mut self.bits {
            *w = 0;
        }
        self.inserted = 0;
    }''',
                new_block='''    pub fn clear(&mut self) -> usize {
        for w in &mut self.bits {
            *w = 0;
        }
        let prev = self.inserted;
        self.inserted = 0;
        prev
    }''',
                touched_symbols=("BloomFilter",),
                test_body='''    let mut b = BloomFilter::new(64, 2);
    b.insert(b"k1");
    b.insert(b"k2");
    assert_eq!(b.clear(), 2);
    assert_eq!(b.set_bits(), 0);
''',
                base_behavior_test='''    let mut b = BloomFilter::new(64, 2);
    b.insert(b"k1");
    b.clear();
    assert_eq!(b.set_bits(), 0);
''',
            ),
        ),
    ),
    # =========================================================================
    # 8. [VAL] rs_val_path_norm — POSIX path normalizer & sandbox jail checker
    # =========================================================================
    CodebaseSpec(
        family="rs_val_path_norm",
        language="rust",
        split="val",
        file_path="path_norm.rs",
        all_symbols=(
            "normalize_posix",
            "join_paths",
            "replace_extension",
            "is_within_root",
            "relative_to",
        ),
        base_code='''pub fn normalize_posix(path: &str) -> String {
    let abs = path.starts_with('/');
    let mut stack: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            if let Some(&top) = stack.last() {
                if top != ".." {
                    stack.pop();
                    continue;
                }
            }
            if !abs {
                stack.push("..");
            }
        } else {
            stack.push(seg);
        }
    }
    if abs {
        format!("/{}", stack.join("/"))
    } else if stack.is_empty() {
        ".".to_string()
    } else {
        stack.join("/")
    }
}

pub fn join_paths(base: &str, child: &str) -> String {
    if child.starts_with('/') {
        return normalize_posix(child);
    }
    let combined = format!("{}/{}", base, child);
    normalize_posix(&combined)
}

pub fn replace_extension(path: &str, new_ext: &str) -> String {
    let norm = normalize_posix(path);
    let slash_pos = norm.rfind('/').map(|i| i + 1).unwrap_or(0);
    let file = &norm[slash_pos..];
    let ext = new_ext.trim_start_matches('.');
    if let Some(dot) = file.rfind('.') {
        if dot > 0 {
            return format!("{}{}.{}", &norm[..slash_pos], &file[..dot], ext);
        }
    }
    format!("{}.{}", norm, ext)
}

pub fn is_within_root(root: &str, candidate: &str) -> bool {
    let r = normalize_posix(root);
    let c = normalize_posix(candidate);
    if r == "/" {
        return c.starts_with('/');
    }
    c == r || c.starts_with(&format!("{}/", r))
}

pub fn relative_to(root: &str, target: &str) -> Option<String> {
    let r = normalize_posix(root);
    let t = normalize_posix(target);
    if r == t {
        return Some(".".to_string());
    }
    let prefix = if r == "/" { "/".to_string() } else { format!("{}/", r) };
    t.strip_prefix(&prefix).map(|s| s.to_string())
}
''',
        test_header='include!("path_norm.rs");\n\n#[test]\nfn test_path_norm() {\n',
        base_tests='''    assert_eq!(normalize_posix("/a/b/../c//./d/"), "/a/c/d");
    assert_eq!(join_paths("/var/www", "../log/app.log"), "/var/log/app.log");
    assert!(is_within_root("/srv/app", "/srv/app/static/a.js"));
    assert!(!is_within_root("/srv/app", "/srv/app2/a.js"));
''',
        test_footer="}\n",
        deltas=(
            EditDelta(
                delta_id="replace_ext_empty_strips_extension",
                instruction="Update `replace_extension` so when `new_ext` (after trimming leading dots) is empty, it removes the existing extension without leaving a trailing dot.",
                old_block='''    if let Some(dot) = file.rfind('.') {
        if dot > 0 {
            return format!("{}{}.{}", &norm[..slash_pos], &file[..dot], ext);
        }
    }
    format!("{}.{}", norm, ext)''',
                new_block='''    if let Some(dot) = file.rfind('.') {
        if dot > 0 {
            if ext.is_empty() {
                return format!("{}{}", &norm[..slash_pos], &file[..dot]);
            }
            return format!("{}{}.{}", &norm[..slash_pos], &file[..dot], ext);
        }
    }
    if ext.is_empty() {
        return norm;
    }
    format!("{}.{}", norm, ext)''',
                touched_symbols=("replace_extension",),
                test_body='''    assert_eq!(replace_extension("/dir/file.tar.gz", ""), "/dir/file.tar");
    assert_eq!(replace_extension("/dir/README", ""), "/dir/README");
''',
                base_behavior_test='''    assert_eq!(replace_extension("/dir/file.txt", "md"), "/dir/file.md");
''',
            ),
            EditDelta(
                delta_id="join_paths_empty_base",
                instruction="Fix `join_paths` so when `base` is empty (`base.is_empty()`), it normalizes `child` directly instead of prepending a leading `/`.",
                old_block='''pub fn join_paths(base: &str, child: &str) -> String {
    if child.starts_with('/') {
        return normalize_posix(child);
    }
    let combined = format!("{}/{}", base, child);
    normalize_posix(&combined)
}''',
                new_block='''pub fn join_paths(base: &str, child: &str) -> String {
    if child.starts_with('/') || base.is_empty() {
        return normalize_posix(child);
    }
    let combined = format!("{}/{}", base, child);
    normalize_posix(&combined)
}''',
                touched_symbols=("join_paths",),
                test_body='''    assert_eq!(join_paths("", "src/lib.rs"), "src/lib.rs");
''',
                base_behavior_test='''    assert_eq!(join_paths("", "src/lib.rs"), "/src/lib.rs");
''',
            ),
            EditDelta(
                delta_id="is_within_root_require_absolute",
                instruction="Harden `is_within_root` to return `false` if either `root` or `candidate` is not an absolute path (does not start with `'/'`).",
                old_block='''pub fn is_within_root(root: &str, candidate: &str) -> bool {
    let r = normalize_posix(root);
    let c = normalize_posix(candidate);''',
                new_block='''pub fn is_within_root(root: &str, candidate: &str) -> bool {
    if !root.starts_with('/') || !candidate.starts_with('/') {
        return false;
    }
    let r = normalize_posix(root);
    let c = normalize_posix(candidate);''',
                touched_symbols=("is_within_root",),
                test_body='''    assert!(!is_within_root("app", "app/file.txt"));
''',
                base_behavior_test='''    assert!(is_within_root("app", "app/file.txt"));
''',
            ),
            EditDelta(
                delta_id="relative_to_parent_traversals",
                instruction="Extend `relative_to` so when `target` is outside `root` (and both are absolute paths), it computes the relative path using leading `..` segments instead of returning `None`.",
                old_block='''pub fn relative_to(root: &str, target: &str) -> Option<String> {
    let r = normalize_posix(root);
    let t = normalize_posix(target);
    if r == t {
        return Some(".".to_string());
    }
    let prefix = if r == "/" { "/".to_string() } else { format!("{}/", r) };
    t.strip_prefix(&prefix).map(|s| s.to_string())
}''',
                new_block='''pub fn relative_to(root: &str, target: &str) -> Option<String> {
    if root.starts_with('/') != target.starts_with('/') {
        return None;
    }
    let r = normalize_posix(root);
    let t = normalize_posix(target);
    if r == t {
        return Some(".".to_string());
    }
    let r_segs: Vec<&str> = r.split('/').filter(|s| !s.is_empty() && *s != ".").collect();
    let t_segs: Vec<&str> = t.split('/').filter(|s| !s.is_empty() && *s != ".").collect();
    let mut common = 0;
    while common < r_segs.len() && common < t_segs.len() && r_segs[common] == t_segs[common] {
        common += 1;
    }
    let mut out: Vec<&str> = Vec::new();
    for _ in common..r_segs.len() {
        out.push("..");
    }
    for &seg in &t_segs[common..] {
        out.push(seg);
    }
    Some(out.join("/"))
}''',
                touched_symbols=("relative_to",),
                test_body='''    assert_eq!(relative_to("/a/b/c", "/a/d/e"), Some("../../d/e".to_string()));
''',
                base_behavior_test='''    assert_eq!(relative_to("/a/b/c", "/a/d/e"), None);
''',
            ),
            EditDelta(
                delta_id="normalize_convert_backslash",
                instruction="Update `normalize_posix` to treat Windows backslashes `'\\'` as path separators `'/'` before splitting.",
                old_block='''pub fn normalize_posix(path: &str) -> String {
    let abs = path.starts_with('/');
    let mut stack: Vec<&str> = Vec::new();
    for seg in path.split('/') {''',
                new_block=r'''pub fn normalize_posix(path: &str) -> String {
    let cleaned = path.replace('\\', "/");
    let abs = cleaned.starts_with('/');
    let mut stack: Vec<&str> = Vec::new();
    for seg in cleaned.split('/') {''',
                touched_symbols=("normalize_posix",),
                test_body=r'''    assert_eq!(normalize_posix(r"\a\b\..\c"), "/a/c");
''',
                base_behavior_test='''    assert_eq!(normalize_posix("/a/b/../c"), "/a/c");
''',
            ),
        ),
    ),
)
