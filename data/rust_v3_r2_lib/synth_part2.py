"""Synthesis families 39-70 (Groups E, F, G, H): Parsing, Sorting/Ranking, Graphs/Grids, Stack/Queue/FSM."""

from typing import List
from . import ProblemCase


def _c(fam: str, idx: int, split: str, topic: str, fn_name: str, spec: str, sol: str, tests: str) -> ProblemCase:
    return ProblemCase(
        task_id=f"{fam}_{idx:02d}",
        family_id=fam,
        split=split,
        category="r2_synthesis",
        topic=topic,
        fn_name=fn_name,
        spec=spec.strip(),
        solution_code=sol.strip(),
        test_code=tests.strip(),
    )


def build_synth_part2() -> List[ProblemCase]:
    cases: List[ProblemCase] = []

    # =========================================================================
    # GROUP E: PARSING & FORMATTING (8 families: 7 train, 1 val)
    # =========================================================================

    # 39. synth_parse_semver_core (TRAIN)
    fam = "synth_parse_semver_core"
    configs = [
        ("parse_semver_strict", False, False),
        ("parse_semver_optional_v", True, False),
        ("parse_semver_ignore_prerelease", False, True),
        ("parse_semver_v_and_prerelease", True, True),
        ("decode_release_triplet", False, False),
        ("decode_tagged_version", True, False),
        ("extract_core_version_pre", False, True),
        ("extract_tagged_core_pre", True, True),
    ]
    for i, (fn, allow_v, strip_pre) in enumerate(configs):
        v_desc = " Allow a single optional leading `'v'`." if allow_v else " Reject any leading `'v'`."
        pre_desc = " Strip any trailing `'-...'` pre-release or `'+...'` build metadata suffix (rejecting empty suffix after `'-'`/`'+'`)." if strip_pre else " Reject any pre-release or build metadata suffix."
        v_code = "let s = input.strip_prefix('v').unwrap_or(input);" if allow_v else "let s = input;"
        if strip_pre:
            pre_code = """let core = match s.find(|c| c == '-' || c == '+') {
        Some(idx) => {
            if idx + 1 >= s.len() {
                return Err("empty metadata");
            }
            &s[..idx]
        }
        None => s,
    };"""
        else:
            pre_code = "let core = s;"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(input: &str) -> Result<(u32, u32, u32), &'static str>
```
Parse a semantic version string `"MAJOR.MINOR.PATCH"` into `(u32, u32, u32)`. Each numeric component must contain only ASCII digits, have no leading `+`/`-`, have no leading zeros (except `"0"` itself), and fit in `u32`.{v_desc}{pre_desc}"""
        sol = f"""fn parse_num(part: &str) -> Result<u32, &'static str> {{
    if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {{
        return Err("invalid digit");
    }}
    if part.len() > 1 && part.starts_with('0') {{
        return Err("leading zero");
    }}
    part.parse::<u32>().map_err(|_| "overflow")
}}

pub fn {fn}(input: &str) -> Result<(u32, u32, u32), &'static str> {{
    {v_code}
    {pre_code}
    let parts: Vec<&str> = core.split('.').collect();
    if parts.len() != 3 {{
        return Err("expected three components");
    }}
    Ok((parse_num(parts[0])?, parse_num(parts[1])?, parse_num(parts[2])?))
}}"""
        tests = f"""assert_eq!({fn}("0.1.2"), Ok((0, 1, 2)));
assert!({fn}("01.2.3").is_err());
assert!({fn}("1.2").is_err());
assert!({fn}("+1.2.3").is_err());
assert_eq!({fn}("v1.2.3").is_ok(), {str(allow_v).lower()});
assert_eq!({fn}("1.2.3-alpha.1").is_ok(), {str(strip_pre).lower()});"""
        cases.append(_c(fam, i, "train", "parsing", fn, spec, sol, tests))

    # 40. synth_parse_duration_str (TRAIN)
    fam = "synth_parse_duration_str"
    configs = [
        ("parse_hms_seconds", False, False),
        ("parse_dhms_seconds", True, False),
        ("parse_hms_strict_order", False, True),
        ("parse_dhms_strict_order", True, True),
        ("decode_compact_duration", False, False),
        ("decode_day_duration", True, False),
        ("parse_ordered_hms", False, True),
        ("parse_ordered_dhms", True, True),
    ]
    for i, (fn, allow_days, strict_order) in enumerate(configs):
        units_desc = "`d` (86400s), `h` (3600s), `m` (60s), `s` (1s)" if allow_days else "`h` (3600s), `m` (60s), `s` (1s)"
        ord_desc = " Units must appear in strictly decreasing order with no duplicate unit." if strict_order else " Units may appear in any order (and repeat), summing cleanly."
        d_arm = "'d' => (86_400u64, 4u8)," if allow_days else ""
        ord_check = """
        if rank >= prev_rank {
            return Err("invalid unit order");
        }
        prev_rank = rank;""" if strict_order else ""
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(input: &str) -> Result<u64, &'static str>
```
Parse a compact duration string composed of one or more `<u64><unit>` tokens (supporting {units_desc}) into total seconds using checked arithmetic.{ord_desc} Reject empty strings, whitespace, unknown units, missing digits, trailing digits, or overflow."""
        sol = f"""pub fn {fn}(input: &str) -> Result<u64, &'static str> {{
    if input.is_empty() {{
        return Err("empty duration");
    }}
    let bytes = input.as_bytes();
    let mut i = 0usize;
    let mut total = 0u64;
    let mut prev_rank = u8::MAX;
    let _ = prev_rank;
    while i < bytes.len() {{
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {{
            i += 1;
        }}
        if i == start || i >= bytes.len() {{
            return Err("malformed token");
        }}
        let num: u64 = input[start..i].parse().map_err(|_| "overflow")?;
        let unit = bytes[i] as char;
        i += 1;
        let (mult, rank) = match unit {{
            {d_arm}
            'h' => (3_600u64, 3u8),
            'm' => (60u64, 2u8),
            's' => (1u64, 1u8),
            _ => return Err("unknown unit"),
        }};
        let _ = rank;{ord_check}
        let add = num.checked_mul(mult).ok_or("overflow")?;
        total = total.checked_add(add).ok_or("overflow")?;
    }}
    Ok(total)
}}"""
        tests = f"""assert!({fn}("").is_err());
assert!({fn}("15").is_err());
assert!({fn}("h").is_err());
assert_eq!({fn}("1h30m5s"), Ok(5405));
assert_eq!({fn}("1d2h").is_ok(), {str(allow_days).lower()});
assert_eq!({fn}("5s1m").is_ok(), !{str(strict_order).lower()});
assert!({fn}("9999999999999999999h").is_err());"""
        cases.append(_c(fam, i, "train", "parsing", fn, spec, sol, tests))

    # 41. synth_parse_kv_config (TRAIN)
    fam = "synth_parse_kv_config"
    configs = [
        ("parse_kv_strict_unique", '=', True, '#'),
        ("parse_kv_last_wins", '=', False, '#'),
        ("parse_colon_kv_strict", ':', True, '#'),
        ("parse_colon_kv_override", ':', False, ';'),
        ("parse_env_lines_unique", '=', True, '#'),
        ("parse_env_lines_override", '=', False, ';'),
        ("load_header_pairs_unique", ':', True, '#'),
        ("load_setting_lines_override", '=', False, '#'),
    ]
    for i, (fn, sep, reject_dup, comment) in enumerate(configs):
        dup_desc = "Return `Err` on duplicate keys." if reject_dup else "Later occurrences of a key overwrite earlier ones."
        dup_code = """if map.contains_key(key) {
            return Err(format!("duplicate key: {}", key));
        }""" if reject_dup else ""
        spec = f"""Implement `{fn}`:
```rust
use std::collections::BTreeMap;

pub fn {fn}(text: &str) -> Result<BTreeMap<String, String>, String>
```
Parse multiline `key{sep}value` configuration text. Ignore blank lines and lines whose trimmed content starts with `{comment}`. Split each active line on the first `{sep}` (trimming whitespace around key and value). Return `Err` if a line has no `{sep}` or an empty key. {dup_desc}"""
        sol = f"""use std::collections::BTreeMap;

pub fn {fn}(text: &str) -> Result<BTreeMap<String, String>, String> {{
    let mut map = BTreeMap::new();
    for (idx, raw) in text.lines().enumerate() {{
        let line = raw.trim();
        if line.is_empty() || line.starts_with('{comment}') {{
            continue;
        }}
        let Some((k, v)) = line.split_once('{sep}') else {{
            return Err(format!("line {{}}: missing separator", idx + 1));
        }};
        let key = k.trim();
        if key.is_empty() {{
            return Err(format!("line {{}}: empty key", idx + 1));
        }}
        {dup_code}
        map.insert(key.to_string(), v.trim().to_string());
    }}
    Ok(map)
}}"""
        tests = f"""assert_eq!({fn}("").unwrap().len(), 0);
let cfg = format!("{comment} note\\n  host {sep} 127.0.0.1 \\n\\nport {sep} 8080{sep}extra ");
let m = {fn}(&cfg).unwrap();
assert_eq!(m["host"], "127.0.0.1");
assert_eq!(m["port"], format!("8080{sep}extra"));
let dup = format!("a{sep}1\\na{sep}2");
assert_eq!({fn}(&dup).is_ok(), !{str(reject_dup).lower()});
assert!({fn}("no_sep_here").is_err());"""
        cases.append(_c(fam, i, "train", "parsing", fn, spec, sol, tests))

    # 42. synth_parse_int_ranges (TRAIN)
    fam = "synth_parse_int_ranges"
    configs = [
        ("expand_u32_range_spec", False, 1000),
        ("expand_u32_range_capped", False, 50),
        ("expand_sorted_range_list", False, 500),
        ("parse_page_selection", False, 200),
        ("expand_unique_port_ranges", False, 100),
        ("decode_index_spans", False, 250),
        ("parse_step_free_ranges", False, 300),
        ("expand_bounded_id_list", False, 150),
    ]
    for i, (fn, _unused, cap) in enumerate(configs):
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(spec: &str) -> Result<Vec<u32>, &'static str>
```
Parse a comma-separated list of non-negative integers and inclusive ranges `"a-b"` (with optional surrounding spaces around tokens and numbers), such as `"1-3, 5, 2-4"`. Return a sorted, deduplicated `Vec<u32>`.
Return `Ok(vec![])` for an empty or whitespace-only string. Reject empty comma segments (e.g. `"1,,2"`), reversed ranges (`a > b`), invalid numbers, or any single range / total expansion exceeding `{cap}` elements."""
        sol = f"""pub fn {fn}(spec: &str) -> Result<Vec<u32>, &'static str> {{
    let trimmed = spec.trim();
    if trimmed.is_empty() {{
        return Ok(Vec::new());
    }}
    let mut vals = Vec::new();
    for part in trimmed.split(',') {{
        let tok = part.trim();
        if tok.is_empty() {{
            return Err("empty segment");
        }}
        if let Some((a_s, b_s)) = tok.split_once('-') {{
            if b_s.contains('-') {{
                return Err("malformed range");
            }}
            let a: u32 = a_s.trim().parse().map_err(|_| "bad number")?;
            let b: u32 = b_s.trim().parse().map_err(|_| "bad number")?;
            if a > b {{
                return Err("reversed range");
            }}
            let count = (b as u64 - a as u64) + 1;
            if count > {cap}u64 || (vals.len() as u64) + count > {cap}u64 {{
                return Err("cap exceeded");
            }}
            for v in a..=b {{
                vals.push(v);
            }}
        }} else {{
            let v: u32 = tok.parse().map_err(|_| "bad number")?;
            if vals.len() >= {cap} {{
                return Err("cap exceeded");
            }}
            vals.push(v);
        }}
    }}
    vals.sort();
    vals.dedup();
    Ok(vals)
}}"""
        tests = f"""assert_eq!({fn}("   "), Ok(vec![]));
assert_eq!({fn}("5, 1-3, 2-4"), Ok(vec![1, 2, 3, 4, 5]));
assert!({fn}("5-3").is_err());
assert!({fn}("1,,2").is_err());
assert!({fn}("0-100000").is_err());"""
        cases.append(_c(fam, i, "train", "parsing", fn, spec, sol, tests))

    # 43. synth_parse_escaped_rle (TRAIN)
    fam = "synth_parse_escaped_rle"
    configs = [
        ("decode_count_char_rle", 1024, False),
        ("decode_count_char_rle_opt1", 1024, True),
        ("expand_unicode_rle_strict", 512, False),
        ("expand_unicode_rle_implicit1", 512, True),
        ("decompress_glyph_runs_strict", 256, False),
        ("decompress_glyph_runs_opt1", 256, True),
        ("unpack_rle_bounded_strict", 2048, False),
        ("unpack_rle_bounded_opt1", 2048, True),
    ]
    for i, (fn, max_out, allow_implicit_one) in enumerate(configs):
        imp_desc = " A non-digit character without a preceding count represents count `1`." if allow_implicit_one else " Every character must be preceded by an explicit positive integer count (reject leading non-digits)."
        no_num_arm = "1usize" if allow_implicit_one else 'return Err("missing count")'
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(encoded: &str) -> Result<String, &'static str>
```
Decode a run-length encoded string of `<count><char>` tokens (where `<char>` may be any non-ASCII-digit Unicode character).{imp_desc} Reject count `0`, trailing digits with no following character, count overflow, or decoded output exceeding `{max_out}` characters."""
        sol = f"""pub fn {fn}(encoded: &str) -> Result<String, &'static str> {{
    let mut out = String::new();
    let mut out_chars = 0usize;
    let mut count: Option<usize> = None;
    for ch in encoded.chars() {{
        if ch.is_ascii_digit() {{
            let d = (ch as u8 - b'0') as usize;
            let next = count.unwrap_or(0).checked_mul(10).and_then(|x| x.checked_add(d)).ok_or("count overflow")?;
            count = Some(next);
        }} else {{
            let n = match count.take() {{
                Some(0) => return Err("zero count"),
                Some(v) => v,
                None => {no_num_arm},
            }};
            out_chars = out_chars.checked_add(n).ok_or("limit exceeded")?;
            if out_chars > {max_out} {{
                return Err("limit exceeded");
            }}
            for _ in 0..n {{
                out.push(ch);
            }}
        }}
    }}
    if count.is_some() {{
        return Err("trailing digits");
    }}
    Ok(out)
}}"""
        tests = f"""assert_eq!({fn}(""), Ok(String::new()));
assert_eq!({fn}("3é2🦀"), Ok("ééé🦀🦀".to_string()));
assert!({fn}("0a").is_err());
assert!({fn}("3a12").is_err());
assert_eq!({fn}("a2b").is_ok(), {str(allow_implicit_one).lower()});
assert!({fn}("999999a").is_err());"""
        cases.append(_c(fam, i, "train", "parsing", fn, spec, sol, tests))

    # 44. synth_parse_hex_bytes (TRAIN)
    fam = "synth_parse_hex_bytes"
    configs = [
        ("decode_hex_strict", False, False),
        ("decode_hex_optional_prefix", True, False),
        ("decode_hex_with_colons", False, True),
        ("decode_hex_flexible", True, True),
        ("parse_raw_hex_bytes", False, False),
        ("parse_prefixed_hex_bytes", True, False),
        ("parse_delimited_hex_mac", False, True),
        ("parse_annotated_hex_dump", True, True),
    ]
    for i, (fn, allow_0x, allow_sep) in enumerate(configs):
        p_desc = " Allow an optional leading `0x` or `0X` prefix." if allow_0x else " Reject any `0x`/`0X` prefix."
        s_desc = " Ignore `':'`, `'-'`, `'_'`, and ASCII whitespace separators between hex digits." if allow_sep else " Reject any whitespace or punctuation separators."
        p_code = 'let s = input.strip_prefix("0x").or_else(|| input.strip_prefix("0X")).unwrap_or(input);' if allow_0x else "let s = input;"
        s_code = "if matches!(b, b':' | b'-' | b'_' | b' ' | b'\\t' | b'\\n' | b'\\r') { continue; }" if allow_sep else ""
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(input: &str) -> Result<Vec<u8>, &'static str>
```
Decode a hexadecimal string into raw bytes (`Vec<u8>`), accepting uppercase and lowercase hex digits.{p_desc}{s_desc} Reject odd numbers of hex digits or invalid characters. Return `Ok(vec![])` for an empty payload."""
        sol = f"""fn hex_val(b: u8) -> Option<u8> {{
    match b {{
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }}
}}

pub fn {fn}(input: &str) -> Result<Vec<u8>, &'static str> {{
    {p_code}
    let mut nybbles = Vec::new();
    for b in s.bytes() {{
        {s_code}
        let v = hex_val(b).ok_or("invalid hex char")?;
        nybbles.push(v);
    }}
    if nybbles.len() % 2 != 0 {{
        return Err("odd length");
    }}
    Ok(nybbles.chunks_exact(2).map(|c| (c[0] << 4) | c[1]).collect())
}}"""
        tests = f"""assert_eq!({fn}(""), Ok(vec![]));
assert_eq!({fn}("0aFf"), Ok(vec![0x0a, 0xff]));
assert!({fn}("abc").is_err());
assert!({fn}("zz").is_err());
assert_eq!({fn}("0xdeadbeef").is_ok(), {str(allow_0x).lower()});
assert_eq!({fn}("aa:bb-cc").is_ok(), {str(allow_sep).lower()});"""
        cases.append(_c(fam, i, "train", "parsing", fn, spec, sol, tests))

    # 45. synth_parse_csv_numbers (TRAIN)
    fam = "synth_parse_csv_numbers"
    configs = [
        ("parse_csv_i64_strict", ',', None),
        ("parse_csv_i64_default_zero", ',', 0),
        ("parse_csv_i64_default_neg1", ',', -1),
        ("parse_semi_i64_strict", ';', None),
        ("parse_semi_i64_default_zero", ';', 0),
        ("parse_pipe_i64_strict", '|', None),
        ("parse_pipe_i64_default_zero", '|', 0),
        ("parse_tab_i64_strict", '\\t', None),
    ]
    for i, (fn, sep, empty_def) in enumerate(configs):
        if empty_def is None:
            e_desc = "Reject empty fields (e.g. `\"1,,2\"`) with `Err`."
            e_arm = 'return Err(format!("empty field at index {}", idx));'
        else:
            e_desc = f"Treat empty fields as `{empty_def}`."
            e_arm = f"out.push({empty_def}); continue;"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(line: &str) -> Result<Vec<i64>, String>
```
Parse a `'{sep}'`-delimited line of signed `i64` integers (trimming surrounding whitespace on each field). If `line.trim().is_empty()`, return `Ok(vec![])`. {e_desc} Return `Err` on unparseable numbers or overflow."""
        sol = f"""pub fn {fn}(line: &str) -> Result<Vec<i64>, String> {{
    if line.trim().is_empty() {{
        return Ok(Vec::new());
    }}
    let mut out = Vec::new();
    for (idx, part) in line.split('{sep}').enumerate() {{
        let tok = part.trim();
        if tok.is_empty() {{
            {e_arm}
        }}
        let val = tok.parse::<i64>().map_err(|_| format!("invalid integer at index {{}}", idx))?;
        out.push(val);
    }}
    Ok(out)
}}"""
        s_str = "\\t" if sep == "\\t" else sep
        tests = f"""assert_eq!({fn}("  "), Ok(vec![]));
let s = format!(" -10 {{}} 0 {{}} 42 ", "{s_str}", "{s_str}");
assert_eq!({fn}(&s), Ok(vec![-10, 0, 42]));
let empty_f = format!("1{{}}{{}}2", "{s_str}", "{s_str}");
assert_eq!({fn}(&empty_f).is_ok(), {str(empty_def is not None).lower()});
assert!({fn}("not_a_num").is_err());"""
        cases.append(_c(fam, i, "train", "parsing", fn, spec, sol, tests))

    # 46. synth_parse_ini_sections (VAL)
    fam = "synth_parse_ini_sections"
    configs = [
        ("parse_ini_strict_sections", False, False),
        ("parse_ini_default_global", True, False),
        ("parse_ini_lower_keys", False, True),
        ("parse_ini_global_lower", True, True),
        ("load_ini_sections_strict", False, False),
        ("load_ini_with_root", True, False),
        ("decode_ini_norm_keys", False, True),
        ("decode_ini_root_norm", True, True),
    ]
    for i, (fn, allow_global, lower_keys) in enumerate(configs):
        g_desc = 'Keys appearing before any `[section]` header go into section `"default"`.' if allow_global else "Return `Err` if a `key=value` line appears before any `[section]` header."
        k_desc = " Normalize section and key names with `.to_lowercase()`." if lower_keys else " Preserve original casing of section and key names."
        g_init = 'let mut cur_sec: Option<String> = Some("default".to_string());' if allow_global else "let mut cur_sec: Option<String> = None;"
        norm = ".to_lowercase()" if lower_keys else ".to_string()"
        spec = f"""Implement `{fn}`:
```rust
use std::collections::BTreeMap;

pub fn {fn}(text: &str) -> Result<BTreeMap<String, BTreeMap<String, String>>, String>
```
Parse INI text supporting `[section]` headers and `key = value` entries, ignoring blank lines and `#`/`;` comment lines. {g_desc}{k_desc} Return `Err` for empty section names (`[]`), unclosed `[section`, missing `=`, or empty keys."""
        sol = f"""use std::collections::BTreeMap;

pub fn {fn}(text: &str) -> Result<BTreeMap<String, BTreeMap<String, String>>, String> {{
    let mut out: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    {g_init}
    for (idx, raw) in text.lines().enumerate() {{
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {{
            continue;
        }}
        if line.starts_with('[') {{
            if !line.ends_with(']') {{
                return Err(format!("line {{}}: unclosed section", idx + 1));
            }}
            let name = line[1..line.len() - 1].trim();
            if name.is_empty() {{
                return Err(format!("line {{}}: empty section", idx + 1));
            }}
            let sec = name{norm};
            out.entry(sec.clone()).or_default();
            cur_sec = Some(sec);
        }} else {{
            let Some(sec) = cur_sec.as_ref() else {{
                return Err(format!("line {{}}: key before section", idx + 1));
            }};
            let Some((k, v)) = line.split_once('=') else {{
                return Err(format!("line {{}}: missing '='", idx + 1));
            }};
            let key = k.trim();
            if key.is_empty() {{
                return Err(format!("line {{}}: empty key", idx + 1));
            }}
            out.entry(sec.clone())
                .or_default()
                .insert(key{norm}, v.trim().to_string());
        }}
    }}
    Ok(out)
}}"""
        tests = f"""assert!({fn}("").unwrap().is_empty());
let txt = "; comment\\n[Server]\\nHost = localhost\\nPort = 9000\\n";
let m = {fn}(txt).unwrap();
let sec_k = if {str(lower_keys).lower()} {{ "server" }} else {{ "Server" }};
let host_k = if {str(lower_keys).lower()} {{ "host" }} else {{ "Host" }};
assert_eq!(m[sec_k][host_k], "localhost");
assert_eq!({fn}("a = 1").is_ok(), {str(allow_global).lower()});
assert!({fn}("[]\\na=1").is_err());"""
        cases.append(_c(fam, i, "val", "parsing", fn, spec, sol, tests))

    # =========================================================================
    # GROUP F: SORTING / DEDUP / RANKING / STATISTICS (8 families: 7 train, 1 val)
    # =========================================================================

    # 47. synth_sort_top_k_records (TRAIN)
    fam = "synth_sort_top_k_records"
    configs = [
        ("top_k_scores_desc_lex", True, True),
        ("top_k_scores_desc_rev_lex", True, False),
        ("bottom_k_scores_asc_lex", False, True),
        ("bottom_k_scores_asc_rev_lex", False, False),
        ("leaderboard_top_entries", True, True),
        ("lowest_latency_services", False, True),
        ("highest_priority_jobs", True, False),
        ("smallest_cost_routes", False, False),
    ]
    for i, (fn, score_desc, name_asc) in enumerate(configs):
        sc_cmp = "b.1.cmp(&a.1)" if score_desc else "a.1.cmp(&b.1)"
        nm_cmp = "a.0.cmp(&b.0)" if name_asc else "b.0.cmp(&a.0)"
        sc_word = "descending" if score_desc else "ascending"
        nm_word = "ascending" if name_asc else "descending"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(records: &[(&str, i64)], k: usize) -> Vec<(String, i64)>
```
Select up to `k` entries from `records` ordered by score {sc_word}, breaking score ties by name {nm_word}. Return an empty `Vec` if `k == 0` or `records` is empty."""
        sol = f"""pub fn {fn}(records: &[(&str, i64)], k: usize) -> Vec<(String, i64)> {{
    if k == 0 {{
        return Vec::new();
    }}
    let mut out: Vec<(String, i64)> = records.iter().map(|&(n, s)| (n.to_string(), s)).collect();
    out.sort_by(|a, b| {sc_cmp}.then_with(|| {nm_cmp}));
    out.truncate(k);
    out
}}"""
        tests = f"""assert_eq!({fn}(&[], 3), vec![]);
assert_eq!({fn}(&[("a", 1)], 0), vec![]);
let recs = vec![("beta", 10), ("alpha", 10), ("gamma", 20), ("delta", -5)];
let got = {fn}(&recs, 2);
assert_eq!(got.len(), 2);
if {str(score_desc).lower()} {{
    assert_eq!(got[0].0, "gamma");
    assert_eq!(got[1].0, if {str(name_asc).lower()} {{ "alpha" }} else {{ "beta" }});
}} else {{
    assert_eq!(got[0].0, "delta");
    assert_eq!(got[1].0, if {str(name_asc).lower()} {{ "alpha" }} else {{ "beta" }});
}}"""
        cases.append(_c(fam, i, "train", "sorting_ranking", fn, spec, sol, tests))

    # 48. synth_sort_stable_partition (TRAIN)
    fam = "synth_sort_stable_partition"
    configs = [
        ("stable_partition_evens_first", "even"),
        ("stable_partition_negatives_first", "neg"),
        ("stable_partition_nonzero_first", "nonzero"),
        ("stable_three_way_pivot", "pivot3"),
        ("stable_partition_odds_first", "odd"),
        ("stable_partition_positives_first", "pos"),
        ("stable_partition_zero_first", "zero"),
        ("stable_flag_band_pivot", "pivot3"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "pivot3":
            sig = f"pub fn {fn}(values: &[i64], pivot: i64) -> Vec<i64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Perform a stable 3-way partition of `values`: all elements `< pivot`, followed by all elements `== pivot`, followed by all elements `> pivot`, preserving original relative order within each group."""
            sol = f"""{sig} {{
    let mut lt = Vec::new();
    let mut eq = Vec::new();
    let mut gt = Vec::new();
    for &v in values {{
        if v < pivot {{
            lt.push(v);
        }} else if v == pivot {{
            eq.push(v);
        }} else {{
            gt.push(v);
        }}
    }}
    lt.extend(eq);
    lt.extend(gt);
    lt
}}"""
            tests = f"""assert_eq!({fn}(&[], 0), vec![]);
assert_eq!({fn}(&[5, 1, 3, 2, 3, -1, 4], 3), vec![1, 2, -1, 3, 3, 5, 4]);"""
        else:
            pred, desc = {
                "even": ("v % 2 == 0", "even integers (`v % 2 == 0`)"),
                "odd": ("v % 2 != 0", "odd integers (`v % 2 != 0`)"),
                "neg": ("v < 0", "strictly negative integers (`v < 0`)"),
                "pos": ("v > 0", "strictly positive integers (`v > 0`)"),
                "nonzero": ("v != 0", "non-zero integers (`v != 0`)"),
                "zero": ("v == 0", "zero values (`v == 0`)"),
            }[mode]
            sig = f"pub fn {fn}(values: &[i64]) -> Vec<i64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Stably partition `values` so all {desc} come first followed by all remaining elements, preserving relative order within both partitions."""
            sol = f"""{sig} {{
    let (mut yes, no): (Vec<i64>, Vec<i64>) = values.iter().copied().partition(|&v| {pred});
    yes.extend(no);
    yes
}}"""
            tests = f"""assert_eq!({fn}(&[]), vec![]);
let inp = vec![-3, 0, 4, -2, 5, 0, 1];
let got = {fn}(&inp);
assert_eq!(got.len(), inp.len());
let seen_false = got.iter().skip_while(|&&v| {pred}).any(|&v| {pred});
assert!(!seen_false);"""
        cases.append(_c(fam, i, "train", "sorting_ranking", fn, spec, sol, tests))

    # 49. synth_sort_dense_rank (TRAIN)
    fam = "synth_sort_dense_rank"
    configs = [
        ("dense_rank_scores_desc", "dense", True),
        ("competition_rank_scores_desc", "comp", True),
        ("dense_rank_scores_asc", "dense", False),
        ("competition_rank_scores_asc", "comp", False),
        ("assign_dense_leaderboard", "dense", True),
        ("assign_olympic_leaderboard", "comp", True),
        ("rank_lowest_time_dense", "dense", False),
        ("rank_lowest_time_comp", "comp", False),
    ]
    for i, (fn, style, desc) in enumerate(configs):
        sc_cmp = "b.1.cmp(&a.1)" if desc else "a.1.cmp(&b.1)"
        sc_word = "highest score first" if desc else "lowest score first"
        st_desc = "dense ranking (1, 1, 2, 3)" if style == "dense" else "standard competition ranking (1, 1, 3, 4)"
        rank_upd = "rank += 1;" if style == "dense" else "rank = idx + 1;"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(entries: &[(&str, i64)]) -> Vec<(String, usize)>
```
Sort `entries` by score ({sc_word}), breaking ties by name ascending, and return `(name, rank)` pairs using 1-based {st_desc}."""
        sol = f"""pub fn {fn}(entries: &[(&str, i64)]) -> Vec<(String, usize)> {{
    let mut sorted: Vec<(&str, i64)> = entries.to_vec();
    sorted.sort_by(|a, b| {sc_cmp}.then_with(|| a.0.cmp(b.0)));
    let mut out = Vec::with_capacity(sorted.len());
    let mut rank = 0usize;
    let mut prev_score: Option<i64> = None;
    for (idx, (name, score)) in sorted.into_iter().enumerate() {{
        match prev_score {{
            Some(ps) if ps == score => {{}}
            _ => {{
                {rank_upd}
                prev_score = Some(score);
            }}
        }}
        let _ = idx;
        out.push((name.to_string(), rank));
    }}
    out
}}"""
        tests = f"""assert_eq!({fn}(&[]), vec![]);
let data = vec![("b", 10), ("a", 10), ("c", 5), ("d", 20)];
let got = {fn}(&data);
if {str(desc).lower()} {{
    let exp_last = if "{style}" == "dense" {{ 3 }} else {{ 4 }};
    assert_eq!(got, vec![("d".into(), 1), ("a".into(), 2), ("b".into(), 2), ("c".into(), exp_last)]);
}} else {{
    let exp_last = if "{style}" == "dense" {{ 3 }} else {{ 4 }};
    assert_eq!(got, vec![("c".into(), 1), ("a".into(), 2), ("b".into(), 2), ("d".into(), exp_last)]);
}}"""
        cases.append(_c(fam, i, "train", "sorting_ranking", fn, spec, sol, tests))

    # 50. synth_sort_merge_two_sorted (TRAIN)
    fam = "synth_sort_merge_two_sorted"
    configs = [
        ("merge_sorted_keep_dups", False, False),
        ("merge_sorted_dedup", True, False),
        ("merge_sorted_bounded", False, True),
        ("merge_sorted_dedup_bounded", True, True),
        ("combine_ordered_streams", False, False),
        ("union_ordered_streams", True, False),
        ("take_k_merged_sorted", False, True),
        ("take_k_unique_merged", True, True),
    ]
    for i, (fn, dedup, bounded) in enumerate(configs):
        sig = f"pub fn {fn}(a: &[i64], b: &[i64], limit: usize) -> Vec<i64>" if bounded else f"pub fn {fn}(a: &[i64], b: &[i64]) -> Vec<i64>"
        lim_desc = " Stop once `limit` elements have been collected." if bounded else ""
        dedup_desc = ", deduplicating consecutive equal values" if dedup else ", preserving all duplicates"
        push_code = "if out.last().copied() != Some(v) { out.push(v); }" if dedup else "out.push(v);"
        lim_guard = "if out.len() >= limit { break; }\n        " if bounded else ""
        spec = f"""Implement `{fn}`:
```rust
{sig}
```
Merge two ascending-sorted slices `a` and `b` in linear time into a single ascending `Vec<i64>`{dedup_desc}.{lim_desc}"""
        sol = f"""{sig} {{
    let mut out = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() || j < b.len() {{
        {lim_guard}let v = match (a.get(i), b.get(j)) {{
            (Some(&x), Some(&y)) => {{
                if x <= y {{ i += 1; x }} else {{ j += 1; y }}
            }}
            (Some(&x), None) => {{ i += 1; x }}
            (None, Some(&y)) => {{ j += 1; y }}
            (None, None) => break,
        }};
        {push_code}
    }}
    out
}}"""
        if bounded:
            tests = f"""assert_eq!({fn}(&[1, 2], &[2, 3], 0), vec![]);
let got = {fn}(&[1, 2, 2, 5], &[2, 3, 6], 4);
if {str(dedup).lower()} {{ assert_eq!(got, vec![1, 2, 3, 5]); }}
else {{ assert_eq!(got, vec![1, 2, 2, 2]); }}"""
        else:
            tests = f"""assert_eq!({fn}(&[], &[]), vec![]);
let got = {fn}(&[1, 2, 2, 5], &[2, 3]);
if {str(dedup).lower()} {{ assert_eq!(got, vec![1, 2, 3, 5]); }}
else {{ assert_eq!(got, vec![1, 2, 2, 2, 3, 5]); }}"""
        cases.append(_c(fam, i, "train", "sorting_ranking", fn, spec, sol, tests))

    # 51. synth_sort_kth_distinct (TRAIN)
    fam = "synth_sort_kth_distinct"
    configs = [
        ("kth_smallest_distinct_0idx", True, 0),
        ("kth_largest_distinct_0idx", False, 0),
        ("kth_smallest_distinct_1idx", True, 1),
        ("kth_largest_distinct_1idx", False, 1),
        ("select_nth_unique_min_0", True, 0),
        ("select_nth_unique_max_0", False, 0),
        ("select_nth_unique_min_1", True, 1),
        ("select_nth_unique_max_1", False, 1),
    ]
    for i, (fn, smallest, base) in enumerate(configs):
        dir_w = "smallest" if smallest else "largest"
        idx_desc = "0-indexed (`k == 0` returns the extreme)" if base == 0 else "1-indexed (`k == 1` returns the extreme; `k == 0` returns `None`)"
        sort_stmt = "vals.sort();" if smallest else "vals.sort_by(|a, b| b.cmp(a));"
        idx_expr = "vals.get(k).copied()" if base == 0 else "if k == 0 { None } else { vals.get(k - 1).copied() }"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(values: &[i64], k: usize) -> Option<i64>
```
Return the `k`-th {dir_w} distinct integer in `values`, where `k` is {idx_desc}. Return `None` if fewer distinct values exist."""
        sol = f"""pub fn {fn}(values: &[i64], k: usize) -> Option<i64> {{
    let mut vals: Vec<i64> = values.to_vec();
    {sort_stmt}
    vals.dedup();
    {idx_expr}
}}"""
        tests = f"""assert_eq!({fn}(&[], {base}), None);
let d = vec![5, 1, 5, -2, 3, 1];
let k0 = {fn}(&d, {base});
let k1 = {fn}(&d, {base} + 1);
if {str(smallest).lower()} {{
    assert_eq!(k0, Some(-2));
    assert_eq!(k1, Some(1));
}} else {{
    assert_eq!(k0, Some(5));
    assert_eq!(k1, Some(3));
}}
if {base} == 1 {{ assert_eq!({fn}(&d, 0), None); }}"""
        cases.append(_c(fam, i, "train", "sorting_ranking", fn, spec, sol, tests))

    # 52. synth_sort_weighted_median (TRAIN)
    fam = "synth_sort_weighted_median"
    configs = [
        ("lower_weighted_median", "lower"),
        ("upper_weighted_median", "upper"),
        ("weighted_percentile_p90", "p90"),
        ("weighted_percentile_p25", "p25"),
        ("weighted_percentile_p75", "p75"),
        ("compute_lower_wmedian", "lower"),
        ("compute_upper_wmedian", "upper"),
        ("weighted_percentile_p95", "p95"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "lower":
            thresh = "(total + 1) / 2"
            desc = "the lower weighted median (first value after sorting ascending where cumulative weight `>= ceil(total_weight / 2)`)"
        elif mode == "upper":
            thresh = "total / 2 + 1"
            desc = "the upper weighted median (first value after sorting ascending where cumulative weight `> total_weight / 2`)"
        else:
            p = int(mode[1:])
            thresh = f"(total * {p}u128 + 99) / 100"
            desc = f"the {p}th weighted percentile (first value after sorting ascending where cumulative weight `>= ceil(total_weight * {p} / 100)`)"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(items: &[(i64, u64)]) -> Option<i64>
```
Given `(value, weight)` pairs, ignore entries with `weight == 0`, sort by `value` ascending, and return {desc}. Accumulate weights in `u128` to avoid overflow. Return `None` if no positive-weight entries exist."""
        sol = f"""pub fn {fn}(items: &[(i64, u64)]) -> Option<i64> {{
    let mut valid: Vec<(i64, u64)> = items.iter().copied().filter(|&(_, w)| w > 0).collect();
    if valid.is_empty() {{
        return None;
    }}
    valid.sort_by_key(|&(v, _)| v);
    let total: u128 = valid.iter().map(|&(_, w)| w as u128).sum();
    let target: u128 = {thresh};
    let mut acc = 0u128;
    for (v, w) in valid {{
        acc += w as u128;
        if acc >= target {{
            return Some(v);
        }}
    }}
    None
}}"""
        tests = f"""assert_eq!({fn}(&[]), None);
assert_eq!({fn}(&[(10, 0), (20, 0)]), None);
assert_eq!({fn}(&[(7, u64::MAX), (7, u64::MAX)]), Some(7));
let res = {fn}(&[(10, 2), (20, 2)]);
if "{mode}" == "lower" {{ assert_eq!(res, Some(10)); }}
else if "{mode}" == "upper" {{ assert_eq!(res, Some(20)); }}"""
        cases.append(_c(fam, i, "train", "sorting_ranking", fn, spec, sol, tests))

    # 53. synth_sort_group_lex_order (TRAIN)
    fam = "synth_sort_group_lex_order"
    configs = [
        ("group_words_by_char_len_asc", "len", True, False),
        ("group_words_by_char_len_desc", "len", False, True),
        ("group_words_by_initial_char", "first", True, False),
        ("group_words_by_initial_dedup", "first", True, True),
        ("bucket_strings_char_count", "len", True, True),
        ("bucket_strings_last_char", "last", True, False),
        ("bucket_strings_last_dedup", "last", False, True),
        ("group_labels_by_initial_desc", "first", False, False),
    ]
    for i, (fn, key_mode, asc_items, dedup) in enumerate(configs):
        sort_inner = "v.sort();" if asc_items else "v.sort_by(|a, b| b.cmp(a));"
        dedup_stmt = "\n        v.dedup();" if dedup else ""
        ord_w = "ascending" if asc_items else "descending"
        dd_w = "deduplicated and " if dedup else ""
        if key_mode == "len":
            ret_ty = "BTreeMap<usize, Vec<String>>"
            k_expr = "s.chars().count()"
            k_desc = "Unicode character length (`s.chars().count()`)"
            skip_empty = ""
        elif key_mode == "first":
            ret_ty = "BTreeMap<char, Vec<String>>"
            k_expr = "ch"
            k_desc = "first Unicode character (skipping empty strings)"
            skip_empty = "let Some(ch) = s.chars().next() else { continue; };\n        "
        else:
            ret_ty = "BTreeMap<char, Vec<String>>"
            k_expr = "ch"
            k_desc = "last Unicode character (skipping empty strings)"
            skip_empty = "let Some(ch) = s.chars().next_back() else { continue; };\n        "
        spec = f"""Implement `{fn}`:
```rust
use std::collections::BTreeMap;

pub fn {fn}(items: &[&str]) -> {ret_ty}
```
Group strings in `items` by their {k_desc}, returning a `BTreeMap` where each group's list is {dd_w}sorted in {ord_w} lexicographic order."""
        sol = f"""use std::collections::BTreeMap;

pub fn {fn}(items: &[&str]) -> {ret_ty} {{
    let mut map: {ret_ty} = BTreeMap::new();
    for &s in items {{
        {skip_empty}map.entry({k_expr}).or_default().push(s.to_string());
    }}
    for v in map.values_mut() {{
        {sort_inner}{dedup_stmt}
    }}
    map
}}"""
        tests = f"""assert!({fn}(&[]).is_empty());
let got = {fn}(&["", "café", "ab", "cd", "ab", "élan"]);
assert!(!got.is_empty());"""
        cases.append(_c(fam, i, "train", "sorting_ranking", fn, spec, sol, tests))

    # 54. synth_sort_version_tuples (VAL)
    fam = "synth_sort_version_tuples"
    configs = [
        ("sort_dotted_versions_asc", True, False),
        ("sort_dotted_versions_desc", False, False),
        ("sort_dotted_versions_dedup_asc", True, True),
        ("sort_dotted_versions_dedup_desc", False, True),
        ("order_release_tags_asc", True, False),
        ("order_release_tags_desc", False, False),
        ("unique_release_tags_asc", True, True),
        ("unique_release_tags_desc", False, True),
    ]
    for i, (fn, asc, dedup) in enumerate(configs):
        cmp_expr = "a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1))" if asc else "b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1))"
        ord_w = "ascending" if asc else "descending"
        dd_w = " Deduplicate identical normalized numeric tuples (keeping the lexicographically smallest raw string for each tuple)." if dedup else " Break numeric ties by raw string ascending."
        dd_code = """
    let mut out = Vec::new();
    let mut prev: Option<Vec<u64>> = None;
    for (nums, raw) in parsed {
        if prev.as_ref() == Some(&nums) {
            continue;
        }
        prev = Some(nums);
        out.push(raw);
    }
    Ok(out)""" if dedup else "\n    Ok(parsed.into_iter().map(|(_, raw)| raw).collect())"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(versions: &[&str]) -> Result<Vec<String>, &'static str>
```
Sort dot-separated numeric version strings (e.g. `"1.10"`, `"1.2.0"`, `"1.2"`) numerically in {ord_w} order by comparing component-by-component with trailing zero components treated as equal (so `"1.2"` == `"1.2.0"`).{dd_w} Reject empty strings or non-`u64` components with `Err`."""
        sol = f"""fn parse_norm(s: &str) -> Result<Vec<u64>, &'static str> {{
    if s.is_empty() {{
        return Err("empty version");
    }}
    let mut nums = Vec::new();
    for p in s.split('.') {{
        if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) {{
            return Err("invalid component");
        }}
        nums.push(p.parse::<u64>().map_err(|_| "overflow")?);
    }}
    while nums.len() > 1 && *nums.last().unwrap() == 0 {{
        nums.pop();
    }}
    Ok(nums)
}}

pub fn {fn}(versions: &[&str]) -> Result<Vec<String>, &'static str> {{
    let mut parsed: Vec<(Vec<u64>, String)> = Vec::with_capacity(versions.len());
    for &v in versions {{
        parsed.push((parse_norm(v)?, v.to_string()));
    }}
    parsed.sort_by(|a, b| {cmp_expr});{dd_code}
}}"""
        tests = f"""assert_eq!({fn}(&[]), Ok(vec![]));
assert!({fn}(&["1.a"]).is_err());
let got = {fn}(&["1.10", "1.2.0", "1.2", "2.0"]).unwrap();
if {str(asc).lower()} && !{str(dedup).lower()} {{
    assert_eq!(got, vec!["1.2", "1.2.0", "1.10", "2.0"]);
}} else if {str(asc).lower()} && {str(dedup).lower()} {{
    assert_eq!(got, vec!["1.2", "1.10", "2.0"]);
}} else if !{str(asc).lower()} && {str(dedup).lower()} {{
    assert_eq!(got, vec!["2.0", "1.10", "1.2"]);
}} else {{
    assert_eq!(got, vec!["2.0", "1.10", "1.2", "1.2.0"]);
}}"""
        cases.append(_c(fam, i, "val", "sorting_ranking", fn, spec, sol, tests))

    # =========================================================================
    # GROUP G: GRAPH & GRID TRAVERSAL (8 families: 7 train, 1 val)
    # =========================================================================

    # 55. synth_graph_bfs_shortest (TRAIN)
    fam = "synth_graph_bfs_shortest"
    configs = [
        ("shortest_directed_hops", True, False),
        ("shortest_undirected_hops", False, False),
        ("min_directed_path_nodes", True, True),
        ("min_undirected_path_nodes", False, True),
        ("bfs_directed_distance", True, False),
        ("bfs_undirected_distance", False, False),
        ("bfs_directed_lex_path", True, True),
        ("bfs_undirected_lex_path", False, True),
    ]
    for i, (fn, directed, return_path) in enumerate(configs):
        dir_w = "directed" if directed else "undirected"
        add_rev = "" if directed else "\n        adj[v].push(u);"
        if not return_path:
            sig = f"pub fn {fn}(n: usize, edges: &[(usize, usize)], src: usize, dst: usize) -> Option<usize>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Compute the shortest hop distance from `src` to `dst` in an unweighted {dir_w} graph with vertices `0..n`. Ignore any edge with an endpoint `>= n`. Return `None` if `src >= n`, `dst >= n`, or `dst` is unreachable from `src`. Return `Some(0)` if `src == dst < n`."""
            sol = f"""use std::collections::VecDeque;

{sig} {{
    if src >= n || dst >= n {{
        return None;
    }}
    if src == dst {{
        return Some(0);
    }}
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in edges {{
        if u < n && v < n {{
            adj[u].push(v);{add_rev}
        }}
    }}
    let mut dist = vec![None; n];
    let mut q = VecDeque::new();
    dist[src] = Some(0);
    q.push_back(src);
    while let Some(u) = q.pop_front() {{
        let d = dist[u].unwrap();
        for &w in &adj[u] {{
            if dist[w].is_none() {{
                if w == dst {{
                    return Some(d + 1);
                }}
                dist[w] = Some(d + 1);
                q.push_back(w);
            }}
        }}
    }}
    None
}}"""
            tests = f"""assert_eq!({fn}(0, &[], 0, 0), None);
assert_eq!({fn}(3, &[], 1, 1), Some(0));
let g = vec![(0, 1), (1, 2), (2, 3), (0, 3)];
assert_eq!({fn}(4, &g, 0, 3), Some(1));
assert_eq!({fn}(4, &[(1, 0)], 0, 1), if {str(directed).lower()} {{ None }} else {{ Some(1) }});"""
        else:
            sig = f"pub fn {fn}(n: usize, edges: &[(usize, usize)], src: usize, dst: usize) -> Option<Vec<usize>>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Return the lexicographically smallest shortest path (sequence of vertices from `src` to `dst`) in an unweighted {dir_w} graph on `0..n`. Ignore edges with out-of-range endpoints. Return `None` if `src >= n`, `dst >= n`, or unreachable."""
            sol = f"""use std::collections::VecDeque;

{sig} {{
    if src >= n || dst >= n {{
        return None;
    }}
    if src == dst {{
        return Some(vec![src]);
    }}
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in edges {{
        if u < n && v < n {{
            adj[u].push(v);{add_rev}
        }}
    }}
    for nbrs in &mut adj {{
        nbrs.sort_unstable();
        nbrs.dedup();
    }}
    let mut parent = vec![None; n];
    let mut visited = vec![false; n];
    let mut q = VecDeque::new();
    visited[src] = true;
    q.push_back(src);
    while let Some(u) = q.pop_front() {{
        if u == dst {{
            let mut path = vec![dst];
            let mut cur = dst;
            while let Some(p) = parent[cur] {{
                path.push(p);
                cur = p;
            }}
            path.reverse();
            return Some(path);
        }}
        for &w in &adj[u] {{
            if !visited[w] {{
                visited[w] = true;
                parent[w] = Some(u);
                q.push_back(w);
            }}
        }}
    }}
    None
}}"""
            tests = f"""assert_eq!({fn}(0, &[], 0, 0), None);
assert_eq!({fn}(3, &[], 2, 2), Some(vec![2]));
let g = vec![(0, 2), (2, 3), (0, 1), (1, 3)];
assert_eq!({fn}(4, &g, 0, 3), Some(vec![0, 1, 3]));
assert_eq!({fn}(4, &[(1, 0)], 0, 1), if {str(directed).lower()} {{ None }} else {{ Some(vec![0, 1]) }});"""
        cases.append(_c(fam, i, "train", "graphs_grids", fn, spec, sol, tests))

    # 56. synth_graph_connected_components (TRAIN)
    fam = "synth_graph_connected_components"
    configs = [
        ("count_graph_components", "count"),
        ("largest_component_size", "max_size"),
        ("sorted_component_groups", "groups"),
        ("count_isolated_vertices", "isolated"),
        ("num_undirected_clusters", "count"),
        ("max_cluster_cardinality", "max_size"),
        ("list_canonical_clusters", "groups"),
        ("count_singleton_clusters", "isolated"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "count":
            sig = f"pub fn {fn}(n: usize, edges: &[(usize, usize)]) -> usize"
            ret_desc = "the number of connected components"
            ret_expr = "comps.len()"
            test_exp = "assert_eq!(got, 3);"
        elif mode == "max_size":
            sig = f"pub fn {fn}(n: usize, edges: &[(usize, usize)]) -> usize"
            ret_desc = "the size of the largest connected component (`0` if `n == 0`)"
            ret_expr = "comps.iter().map(|c| c.len()).max().unwrap_or(0)"
            test_exp = "assert_eq!(got, 3);"
        elif mode == "isolated":
            sig = f"pub fn {fn}(n: usize, edges: &[(usize, usize)]) -> usize"
            ret_desc = "the number of connected components of size exactly `1`"
            ret_expr = "comps.iter().filter(|c| c.len() == 1).count()"
            test_exp = "assert_eq!(got, 1);"
        else:
            sig = f"pub fn {fn}(n: usize, edges: &[(usize, usize)]) -> Vec<Vec<usize>>"
            ret_desc = "all connected components with vertices sorted ascending inside each component and components sorted by their smallest vertex"
            ret_expr = "comps"
            test_exp = "assert_eq!(got, vec![vec![0, 1, 2], vec![3, 4], vec![5]]);"
        spec = f"""Implement `{fn}`:
```rust
{sig}
```
Given an undirected graph on vertices `0..n` and edge list `edges` (ignoring any edge with an endpoint `>= n`), return {ret_desc}."""
        sol = f"""{sig} {{
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in edges {{
        if u < n && v < n {{
            adj[u].push(v);
            adj[v].push(u);
        }}
    }}
    let mut visited = vec![false; n];
    let mut comps: Vec<Vec<usize>> = Vec::new();
    for start in 0..n {{
        if visited[start] {{
            continue;
        }}
        let mut stack = vec![start];
        visited[start] = true;
        let mut comp = Vec::new();
        while let Some(u) = stack.pop() {{
            comp.push(u);
            for &w in &adj[u] {{
                if !visited[w] {{
                    visited[w] = true;
                    stack.push(w);
                }}
            }}
        }}
        comp.sort_unstable();
        comps.push(comp);
    }}
    {ret_expr}
}}"""
        tests = f"""let got = {fn}(6, &[(0, 1), (1, 2), (3, 4), (99, 0)]);
{test_exp}
let empty = {fn}(0, &[]);
let _ = empty;"""
        cases.append(_c(fam, i, "train", "graphs_grids", fn, spec, sol, tests))

    # 57. synth_graph_topo_kahn (TRAIN)
    fam = "synth_graph_topo_kahn"
    configs = [
        ("lex_smallest_topo_order", True),
        ("lex_largest_topo_order", False),
        ("schedule_tasks_min_id", True),
        ("schedule_tasks_max_id", False),
        ("kahn_canonical_order", True),
        ("kahn_reverse_priority_order", False),
        ("resolve_dag_order_asc", True),
        ("resolve_dag_order_desc", False),
    ]
    for i, (fn, min_first) in enumerate(configs):
        if min_first:
            heap_ty = "BinaryHeap<Reverse<usize>>"
            push_u = "heap.push(Reverse(u));"
            push_w = "heap.push(Reverse(w));"
            pop_pat = "Some(Reverse(u))"
            pri_desc = "smallest vertex ID first"
            imp = "use std::cmp::Reverse;\nuse std::collections::BinaryHeap;"
        else:
            heap_ty = "BinaryHeap<usize>"
            push_u = "heap.push(u);"
            push_w = "heap.push(w);"
            pop_pat = "Some(u)"
            pri_desc = "largest vertex ID first"
            imp = "use std::collections::BinaryHeap;"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(n: usize, edges: &[(usize, usize)]) -> Option<Vec<usize>>
```
Compute a topological ordering of the directed graph on `0..n` where each edge `(u, v)` means `u` must precede `v`. Break ties among available zero-indegree vertices by picking the {pri_desc}. Ignore edges with vertices `>= n`, deduplicate parallel edges, and return `None` if the graph contains any cycle (including self-loops)."""
        sol = f"""{imp}

pub fn {fn}(n: usize, edges: &[(usize, usize)]) -> Option<Vec<usize>> {{
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in edges {{
        if u < n && v < n {{
            adj[u].push(v);
        }}
    }}
    let mut indeg = vec![0usize; n];
    for u in 0..n {{
        adj[u].sort_unstable();
        adj[u].dedup();
        for &v in &adj[u] {{
            indeg[v] += 1;
        }}
    }}
    let mut heap: {heap_ty} = BinaryHeap::new();
    for u in 0..n {{
        if indeg[u] == 0 {{
            {push_u}
        }}
    }}
    let mut order = Vec::with_capacity(n);
    while let {pop_pat} = heap.pop() {{
        order.push(u);
        for &w in &adj[u] {{
            indeg[w] -= 1;
            if indeg[w] == 0 {{
                {push_w}
            }}
        }}
    }}
    if order.len() == n {{ Some(order) }} else {{ None }}
}}"""
        tests = f"""assert_eq!({fn}(0, &[]), Some(vec![]));
assert_eq!({fn}(2, &[(0, 1), (1, 0)]), None);
assert_eq!({fn}(2, &[(0, 0)]), None);
let got = {fn}(4, &[(0, 2), (1, 2), (2, 3)]);
assert_eq!(got, if {str(min_first).lower()} {{ Some(vec![0, 1, 2, 3]) }} else {{ Some(vec![1, 0, 2, 3]) }});"""
        cases.append(_c(fam, i, "train", "graphs_grids", fn, spec, sol, tests))

    # 58. synth_graph_grid_flood_size (TRAIN)
    fam = "synth_graph_grid_flood_size"
    configs = [
        ("flood_region_area_4dir", False),
        ("flood_region_area_8dir", True),
        ("measure_zone_cells_4dir", False),
        ("measure_zone_cells_8dir", True),
        ("count_connected_tiles_4dir", False),
        ("count_connected_tiles_8dir", True),
        ("blob_size_from_seed_4dir", False),
        ("blob_size_from_seed_8dir", True),
    ]
    for i, (fn, diag) in enumerate(configs):
        dirs = "[(-1isize, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]" if diag else "[(-1isize, 0), (1, 0), (0, -1), (0, 1)]"
        d_desc = "8-directional (including diagonals)" if diag else "4-directional (up/down/left/right)"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(grid: &[Vec<u8>], start_r: usize, start_c: usize) -> usize
```
Return the number of cells in the {d_desc} connected region containing `(start_r, start_c)` whose cell value equals `grid[start_r][start_c]`. Handle empty or ragged grids and out-of-bounds starting coordinates by returning `0`. Use an iterative traversal (no recursion)."""
        sol = f"""pub fn {fn}(grid: &[Vec<u8>], start_r: usize, start_c: usize) -> usize {{
    if start_r >= grid.len() || start_c >= grid[start_r].len() {{
        return 0;
    }}
    let target = grid[start_r][start_c];
    let mut visited: Vec<Vec<bool>> = grid.iter().map(|row| vec![false; row.len()]).collect();
    let mut stack = vec![(start_r, start_c)];
    visited[start_r][start_c] = true;
    let mut count = 0usize;
    let dirs: &[(isize, isize)] = &{dirs};
    while let Some((r, c)) = stack.pop() {{
        count += 1;
        for &(dr, dc) in dirs {{
            let nr = r as isize + dr;
            let nc = c as isize + dc;
            if nr >= 0 && nc >= 0 {{
                let (ur, uc) = (nr as usize, nc as usize);
                if ur < grid.len() && uc < grid[ur].len() && !visited[ur][uc] && grid[ur][uc] == target {{
                    visited[ur][uc] = true;
                    stack.push((ur, uc));
                }}
            }}
        }}
    }}
    count
}}"""
        tests = f"""assert_eq!({fn}(&[], 0, 0), 0);
let g = vec![
    vec![1, 0, 1],
    vec![0, 1, 0],
    vec![1, 0, 0],
];
assert_eq!({fn}(&g, 1, 1), if {str(diag).lower()} {{ 4 }} else {{ 1 }});
assert_eq!({fn}(&g, 5, 5), 0);"""
        cases.append(_c(fam, i, "train", "graphs_grids", fn, spec, sol, tests))

    # 59. synth_graph_grid_shortest_path (TRAIN)
    fam = "synth_graph_grid_shortest_path"
    configs = [
        ("grid_shortest_4dir", False, 0),
        ("grid_shortest_8dir", True, 0),
        ("maze_min_steps_4dir", False, 0),
        ("maze_min_steps_8dir", True, 0),
        ("floor_bfs_4dir_pass1", False, 1),
        ("floor_bfs_8dir_pass1", True, 1),
        ("navigate_grid_4dir", False, 0),
        ("navigate_grid_8dir", True, 0),
    ]
    for i, (fn, diag, open_val) in enumerate(configs):
        dirs = "[(-1isize, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]" if diag else "[(-1isize, 0), (1, 0), (0, -1), (0, 1)]"
        d_desc = "8-directional" if diag else "4-directional"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(grid: &[Vec<u8>], start: (usize, usize), goal: (usize, usize)) -> Option<usize>
```
Find the minimum number of {d_desc} steps from `start` to `goal` traversing only cells equal to `{open_val}`. Return `None` if `start` or `goal` is out of bounds, blocked (not `{open_val}`), or unreachable. Return `Some(0)` if `start == goal` and that cell is open."""
        sol = f"""use std::collections::VecDeque;

pub fn {fn}(grid: &[Vec<u8>], start: (usize, usize), goal: (usize, usize)) -> Option<usize> {{
    let (sr, sc) = start;
    let (gr, gc) = goal;
    if sr >= grid.len() || sc >= grid[sr].len() || gr >= grid.len() || gc >= grid[gr].len() {{
        return None;
    }}
    if grid[sr][sc] != {open_val} || grid[gr][gc] != {open_val} {{
        return None;
    }}
    if start == goal {{
        return Some(0);
    }}
    let mut visited: Vec<Vec<bool>> = grid.iter().map(|r| vec![false; r.len()]).collect();
    let mut q = VecDeque::new();
    visited[sr][sc] = true;
    q.push_back((sr, sc, 0usize));
    let dirs: &[(isize, isize)] = &{dirs};
    while let Some((r, c, d)) = q.pop_front() {{
        for &(dr, dc) in dirs {{
            let nr = r as isize + dr;
            let nc = c as isize + dc;
            if nr >= 0 && nc >= 0 {{
                let (ur, uc) = (nr as usize, nc as usize);
                if ur < grid.len() && uc < grid[ur].len() && !visited[ur][uc] && grid[ur][uc] == {open_val} {{
                    if (ur, uc) == goal {{
                        return Some(d + 1);
                    }}
                    visited[ur][uc] = true;
                    q.push_back((ur, uc, d + 1));
                }}
            }}
        }}
    }}
    None
}}"""
        o = open_val
        w = 1 - open_val
        tests = f"""assert_eq!({fn}(&[], (0, 0), (0, 0)), None);
let g = vec![
    vec![{o}, {w}, {o}],
    vec![{o}, {o}, {w}],
    vec![{w}, {o}, {o}],
];
assert_eq!({fn}(&g, (0, 0), (0, 0)), Some(0));
assert_eq!({fn}(&g, (0, 0), (2, 2)), if {str(diag).lower()} {{ Some(2) }} else {{ Some(4) }});
assert_eq!({fn}(&g, (0, 1), (2, 2)), None);"""
        cases.append(_c(fam, i, "train", "graphs_grids", fn, spec, sol, tests))

    # 60. synth_graph_dag_longest_path (TRAIN)
    fam = "synth_graph_dag_longest_path"
    configs = [
        ("dag_max_edge_depth", "edges"),
        ("dag_max_node_chain", "nodes"),
        ("dag_weighted_critical_path", "weighted"),
        ("dag_longest_hop_chain", "edges"),
        ("dag_tallest_vertex_path", "nodes"),
        ("dag_critical_schedule_cost", "weighted"),
        ("compute_dag_height_edges", "edges"),
        ("compute_dag_height_nodes", "nodes"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "weighted":
            sig = f"pub fn {fn}(weights: &[u64], edges: &[(usize, usize)]) -> Option<u64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Compute the maximum sum of node weights along any directed path in the DAG on `0..weights.len()` (using saturating addition). Return `Some(0)` if `weights` is empty, ignore out-of-range edges, and return `None` if a cycle exists."""
            sol = f"""use std::collections::VecDeque;

{sig} {{
    let n = weights.len();
    let mut adj = vec![Vec::new(); n];
    let mut indeg = vec![0usize; n];
    for &(u, v) in edges {{
        if u < n && v < n {{
            adj[u].push(v);
            indeg[v] += 1;
        }}
    }}
    let mut dp = weights.to_vec();
    let mut q = VecDeque::new();
    for u in 0..n {{
        if indeg[u] == 0 {{
            q.push_back(u);
        }}
    }}
    let mut seen = 0usize;
    while let Some(u) = q.pop_front() {{
        seen += 1;
        for &v in &adj[u] {{
            dp[v] = dp[v].max(dp[u].saturating_add(weights[v]));
            indeg[v] -= 1;
            if indeg[v] == 0 {{
                q.push_back(v);
            }}
        }}
    }}
    if seen != n {{
        return None;
    }}
    Some(dp.into_iter().max().unwrap_or(0))
}}"""
            tests = f"""assert_eq!({fn}(&[], &[]), Some(0));
assert_eq!({fn}(&[3, 4, 2, 5], &[(0, 1), (0, 2), (1, 3), (2, 3)]), Some(12));
assert_eq!({fn}(&[1, 2], &[(0, 1), (1, 0)]), None);"""
        else:
            init_val = "0usize" if mode == "edges" else "1usize"
            empty_ret = "0"
            desc = "longest path length measured in edges (`0` for empty or edgeless graph)" if mode == "edges" else "maximum number of vertices on any directed path (`0` for empty graph, `1` for edgeless non-empty graph)"
            sig = f"pub fn {fn}(n: usize, edges: &[(usize, usize)]) -> Option<usize>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Compute the {desc} in the directed graph on `0..n`. Ignore out-of-range edges and return `None` if the graph contains any cycle."""
            sol = f"""use std::collections::VecDeque;

{sig} {{
    if n == 0 {{
        return Some({empty_ret});
    }}
    let mut adj = vec![Vec::new(); n];
    let mut indeg = vec![0usize; n];
    for &(u, v) in edges {{
        if u < n && v < n {{
            adj[u].push(v);
            indeg[v] += 1;
        }}
    }}
    let mut dp = vec![{init_val}; n];
    let mut q = VecDeque::new();
    for u in 0..n {{
        if indeg[u] == 0 {{
            q.push_back(u);
        }}
    }}
    let mut seen = 0usize;
    while let Some(u) = q.pop_front() {{
        seen += 1;
        for &v in &adj[u] {{
            dp[v] = dp[v].max(dp[u] + 1);
            indeg[v] -= 1;
            if indeg[v] == 0 {{
                q.push_back(v);
            }}
        }}
    }}
    if seen != n {{
        return None;
    }}
    Some(dp.into_iter().max().unwrap_or(0))
}}"""
            tests = f"""assert_eq!({fn}(0, &[]), Some(0));
assert_eq!({fn}(3, &[]), Some({init_val}));
assert_eq!({fn}(4, &[(0, 1), (1, 2), (0, 3)]), Some(if "{mode}" == "edges" {{ 2 }} else {{ 3 }}));
assert_eq!({fn}(2, &[(0, 1), (1, 0)]), None);"""
        cases.append(_c(fam, i, "train", "graphs_grids", fn, spec, sol, tests))

    # 61. synth_graph_island_perimeter (TRAIN)
    fam = "synth_graph_island_perimeter"
    configs = [
        ("total_land_perimeter", "perim"),
        ("max_island_area_4dir", "max_area"),
        ("count_distinct_islands", "count"),
        ("max_island_perimeter", "max_perim"),
        ("grid_boundary_edges", "perim"),
        ("largest_landmass_cells", "max_area"),
        ("tally_4dir_islands", "count"),
        ("largest_single_island_perim", "max_perim"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "perim":
            spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(grid: &[Vec<u8>]) -> usize
```
Compute the total perimeter of all land cells (`1`) in `grid` (each land cell contributes `4` minus the number of 4-directional neighbor cells that are also `1`). Handle empty or ragged grids safely."""
            sol = f"""pub fn {fn}(grid: &[Vec<u8>]) -> usize {{
    let mut total = 0usize;
    for r in 0..grid.len() {{
        for c in 0..grid[r].len() {{
            if grid[r][c] != 1 {{
                continue;
            }}
            let mut p = 4usize;
            if r > 0 && c < grid[r - 1].len() && grid[r - 1][c] == 1 {{ p -= 1; }}
            if r + 1 < grid.len() && c < grid[r + 1].len() && grid[r + 1][c] == 1 {{ p -= 1; }}
            if c > 0 && grid[r][c - 1] == 1 {{ p -= 1; }}
            if c + 1 < grid[r].len() && grid[r][c + 1] == 1 {{ p -= 1; }}
            total += p;
        }}
    }}
    total
}}"""
            tests = f"""assert_eq!({fn}(&[]), 0);
let g = vec![vec![1, 1, 0], vec![1, 0, 1]];
assert_eq!({fn}(&g), 12);"""
        elif mode == "max_area":
            spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(grid: &[Vec<u8>]) -> usize
```
Return the area (cell count) of the largest 4-directional connected component of `1`s in `grid` (`0` if none exist). Handle empty or ragged grids iteratively."""
            sol = f"""pub fn {fn}(grid: &[Vec<u8>]) -> usize {{
    let mut vis: Vec<Vec<bool>> = grid.iter().map(|r| vec![false; r.len()]).collect();
    let mut best = 0usize;
    let dirs = [(-1isize, 0), (1, 0), (0, -1), (0, 1)];
    for r in 0..grid.len() {{
        for c in 0..grid[r].len() {{
            if grid[r][c] != 1 || vis[r][c] {{
                continue;
            }}
            vis[r][c] = true;
            let mut stack = vec![(r, c)];
            let mut area = 0usize;
            while let Some((cr, cc)) = stack.pop() {{
                area += 1;
                for (dr, dc) in dirs {{
                    let nr = cr as isize + dr;
                    let nc = cc as isize + dc;
                    if nr >= 0 && nc >= 0 {{
                        let (ur, uc) = (nr as usize, nc as usize);
                        if ur < grid.len() && uc < grid[ur].len() && !vis[ur][uc] && grid[ur][uc] == 1 {{
                            vis[ur][uc] = true;
                            stack.push((ur, uc));
                        }}
                    }}
                }}
            }}
            best = best.max(area);
        }}
    }}
    best
}}"""
            tests = f"""assert_eq!({fn}(&[]), 0);
let g = vec![vec![1, 1, 0], vec![1, 0, 1], vec![0, 0, 1]];
assert_eq!({fn}(&g), 3);"""
        elif mode == "count":
            spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(grid: &[Vec<u8>]) -> usize
```
Count the number of distinct 4-directional connected components of `1` cells in `grid`. Handle empty or ragged grids iteratively."""
            sol = f"""pub fn {fn}(grid: &[Vec<u8>]) -> usize {{
    let mut vis: Vec<Vec<bool>> = grid.iter().map(|r| vec![false; r.len()]).collect();
    let mut islands = 0usize;
    let dirs = [(-1isize, 0), (1, 0), (0, -1), (0, 1)];
    for r in 0..grid.len() {{
        for c in 0..grid[r].len() {{
            if grid[r][c] != 1 || vis[r][c] {{
                continue;
            }}
            islands += 1;
            vis[r][c] = true;
            let mut stack = vec![(r, c)];
            while let Some((cr, cc)) = stack.pop() {{
                for (dr, dc) in dirs {{
                    let nr = cr as isize + dr;
                    let nc = cc as isize + dc;
                    if nr >= 0 && nc >= 0 {{
                        let (ur, uc) = (nr as usize, nc as usize);
                        if ur < grid.len() && uc < grid[ur].len() && !vis[ur][uc] && grid[ur][uc] == 1 {{
                            vis[ur][uc] = true;
                            stack.push((ur, uc));
                        }}
                    }}
                }}
            }}
        }}
    }}
    islands
}}"""
            tests = f"""assert_eq!({fn}(&[]), 0);
let g = vec![vec![1, 0, 1], vec![0, 1, 0]];
assert_eq!({fn}(&g), 3);"""
        else:
            spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(grid: &[Vec<u8>]) -> usize
```
Return the maximum perimeter of any single 4-directional connected island of `1`s in `grid` (`0` if no land exists). Handle empty or ragged grids safely."""
            sol = f"""pub fn {fn}(grid: &[Vec<u8>]) -> usize {{
    let mut vis: Vec<Vec<bool>> = grid.iter().map(|r| vec![false; r.len()]).collect();
    let mut best = 0usize;
    let dirs = [(-1isize, 0), (1, 0), (0, -1), (0, 1)];
    for r in 0..grid.len() {{
        for c in 0..grid[r].len() {{
            if grid[r][c] != 1 || vis[r][c] {{
                continue;
            }}
            vis[r][c] = true;
            let mut stack = vec![(r, c)];
            let mut perim = 0usize;
            while let Some((cr, cc)) = stack.pop() {{
                let mut cell_p = 4usize;
                for (dr, dc) in dirs {{
                    let nr = cr as isize + dr;
                    let nc = cc as isize + dc;
                    if nr >= 0 && nc >= 0 {{
                        let (ur, uc) = (nr as usize, nc as usize);
                        if ur < grid.len() && uc < grid[ur].len() && grid[ur][uc] == 1 {{
                            cell_p -= 1;
                            if !vis[ur][uc] {{
                                vis[ur][uc] = true;
                                stack.push((ur, uc));
                            }}
                        }}
                    }}
                }}
                perim += cell_p;
            }}
            best = best.max(perim);
        }}
    }}
    best
}}"""
            tests = f"""assert_eq!({fn}(&[]), 0);
let g = vec![vec![1, 1, 0], vec![1, 0, 1]];
assert_eq!({fn}(&g), 8);"""
        cases.append(_c(fam, i, "train", "graphs_grids", fn, spec, sol, tests))

    # 62. synth_graph_bipartite_check (VAL)
    fam = "synth_graph_bipartite_check"
    configs = [
        ("is_graph_two_colorable", "bool"),
        ("partition_bipartite_sides", "sides"),
        ("max_bipartite_color_size", "max_side"),
        ("check_conflict_graph_split", "bool"),
        ("assign_two_team_split", "sides"),
        ("count_larger_bipartite_side", "max_side"),
        ("verify_bipartite_undirected", "bool"),
        ("split_bipartite_canonical", "sides"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "bool":
            sig = f"pub fn {fn}(n: usize, edges: &[(usize, usize)]) -> bool"
            desc = "Return `true` iff the undirected graph on `0..n` is bipartite (2-colorable). Ignore edges with vertices `>= n`; any self-loop `(u, u)` makes the graph non-bipartite (`false`)."
            ret_fail = "return false;"
            ret_ok = "true"
            extra_test = f"assert!({fn}(0, &[]));\nassert!({fn}(4, &[(0, 1), (1, 2), (2, 3), (3, 0)]));\nassert!(!{fn}(3, &[(0, 1), (1, 2), (2, 0)]));\nassert!(!{fn}(2, &[(0, 0)]));"
        elif mode == "sides":
            sig = f"pub fn {fn}(n: usize, edges: &[(usize, usize)]) -> Option<(Vec<usize>, Vec<usize>)>"
            desc = "If the undirected graph on `0..n` is bipartite, return `Some((side_a, side_b))` where each component's smallest vertex is placed in `side_a` (color 0) and both vectors are sorted ascending. Ignore edges `>= n`; return `None` if an odd cycle or self-loop exists."
            ret_fail = "return None;"
            ret_ok = "let mut a = Vec::new(); let mut b = Vec::new(); for (i, c) in color.into_iter().enumerate() { if c == Some(0) { a.push(i); } else { b.push(i); } } Some((a, b))"
            extra_test = f"assert_eq!({fn}(0, &[]), Some((vec![], vec![])));\nassert_eq!({fn}(4, &[(0, 1), (2, 3)]), Some((vec![0, 2], vec![1, 3])));\nassert_eq!({fn}(3, &[(0, 1), (1, 2), (2, 0)]), None);\nassert_eq!({fn}(2, &[(1, 1)]), None);"
        else:
            sig = f"pub fn {fn}(n: usize, edges: &[(usize, usize)]) -> Option<usize>"
            desc = "If the undirected graph on `0..n` is bipartite, return `Some(max_independent_side)` summing `max(|color0|, |color1|)` independently over each connected component. Return `None` if not bipartite (odd cycle or self-loop)."
            ret_fail = "return None;"
            ret_ok = "Some(max_total)"
            extra_test = f"assert_eq!({fn}(0, &[]), Some(0));\nassert_eq!({fn}(5, &[(0, 1), (0, 2), (3, 4)]), Some(3));\nassert_eq!({fn}(3, &[(0, 1), (1, 2), (2, 0)]), None);"
        spec = f"""Implement `{fn}`:
```rust
{sig}
```
{desc}"""
        sol = f"""use std::collections::VecDeque;

{sig} {{
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in edges {{
        if u < n && v < n {{
            if u == v {{
                {ret_fail}
            }}
            adj[u].push(v);
            adj[v].push(u);
        }}
    }}
    let mut color: Vec<Option<u8>> = vec![None; n];
    let mut max_total = 0usize;
    let _ = &mut max_total;
    for start in 0..n {{
        if color[start].is_some() {{
            continue;
        }}
        color[start] = Some(0);
        let mut q = VecDeque::new();
        q.push_back(start);
        let (mut c0, mut c1) = (1usize, 0usize);
        while let Some(u) = q.pop_front() {{
            let cu = color[u].unwrap();
            for &w in &adj[u] {{
                match color[w] {{
                    None => {{
                        let cw = 1 - cu;
                        color[w] = Some(cw);
                        if cw == 0 {{ c0 += 1; }} else {{ c1 += 1; }}
                        q.push_back(w);
                    }}
                    Some(cw) if cw == cu => {{
                        {ret_fail}
                    }}
                    _ => {{}}
                }}
            }}
        }}
        max_total += c0.max(c1);
    }}
    {ret_ok}
}}"""
        cases.append(_c(fam, i, "val", "graphs_grids", fn, spec, sol, extra_test))

    # =========================================================================
    # GROUP H: STACK / QUEUE / STATE MACHINES (8 families: 7 train, 1 val)
    # =========================================================================

    # 63. synth_fsm_rpn_eval (TRAIN)
    fam = "synth_fsm_rpn_eval"
    configs = [
        ("eval_postfix_basic", False),
        ("eval_postfix_with_rem", True),
        ("compute_rpn_checked", False),
        ("compute_rpn_extended", True),
        ("run_stack_calc_basic", False),
        ("run_stack_calc_rem", True),
        ("evaluate_rpn_expr", False),
        ("evaluate_rpn_with_mod", True),
    ]
    for i, (fn, has_rem) in enumerate(configs):
        rem_arm = """"%" => {
                if b == 0 { return Err("division by zero"); }
                a.checked_rem(b).ok_or("overflow")?
            }""" if has_rem else ""
        ops_desc = "`+`, `-`, `*`, `/`, `%`" if has_rem else "`+`, `-`, `*`, `/`"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(tokens: &[&str]) -> Result<i64, &'static str>
```
Evaluate Reverse Polish Notation `tokens` supporting signed `i64` literals and binary operators {ops_desc} using checked arithmetic. Return `Err` on empty token list, stack underflow, division/remainder by zero, overflow (including `i64::MIN / -1`), unknown tokens, or if the final stack does not contain exactly one value."""
        sol = f"""pub fn {fn}(tokens: &[&str]) -> Result<i64, &'static str> {{
    if tokens.is_empty() {{
        return Err("empty expression");
    }}
    let mut stack: Vec<i64> = Vec::new();
    for &tok in tokens {{
        if matches!(tok, "+" | "-" | "*" | "/" {('| "%"' if has_rem else '')}) {{
            let b = stack.pop().ok_or("stack underflow")?;
            let a = stack.pop().ok_or("stack underflow")?;
            let res = match tok {{
                "+" => a.checked_add(b).ok_or("overflow")?,
                "-" => a.checked_sub(b).ok_or("overflow")?,
                "*" => a.checked_mul(b).ok_or("overflow")?,
                "/" => {{
                    if b == 0 {{ return Err("division by zero"); }}
                    a.checked_div(b).ok_or("overflow")?
                }}
                {rem_arm}
                _ => unreachable!(),
            }};
            stack.push(res);
        }} else {{
            let n = tok.parse::<i64>().map_err(|_| "invalid token")?;
            stack.push(n);
        }}
    }}
    if stack.len() != 1 {{
        return Err("leftover operands");
    }}
    Ok(stack[0])
}}"""
        tests = f"""assert!({fn}(&[]).is_err());
assert_eq!({fn}(&["3", "4", "+", "2", "*"]), Ok(14));
assert!({fn}(&["10", "0", "/"]).is_err());
assert!({fn}(&["-9223372036854775808", "-1", "/"]).is_err());
assert!({fn}(&["1", "2"]).is_err());
assert_eq!({fn}(&["10", "3", "%"]).is_ok(), {str(has_rem).lower()});"""
        cases.append(_c(fam, i, "train", "stack_queue_fsm", fn, spec, sol, tests))

    # 64. synth_fsm_bracket_depth (TRAIN)
    fam = "synth_fsm_bracket_depth"
    configs = [
        ("max_bracket_nesting", True, False),
        ("max_paren_nesting_only", False, False),
        ("max_bracket_nesting_angle", True, True),
        ("validate_nesting_depth_3", True, False),
        ("validate_paren_depth", False, False),
        ("validate_nesting_depth_4", True, True),
        ("measure_delimiter_depth", True, False),
        ("measure_all_bracket_depth", True, True),
    ]
    for i, (fn, multi, angle) in enumerate(configs):
        if not multi:
            pairs = "('(', ')')"
            d_desc = "`()`"
            open_match = "'(' => stack.push(')'),"
            close_match = "')' => { if stack.pop() != Some(')') { return None; } }"
        elif not angle:
            d_desc = "`()`, `[]`, `{}`"
            open_match = "'(' => stack.push(')'), '[' => stack.push(']'), '{' => stack.push('}'),"
            close_match = "')' | ']' | '}' => { if stack.pop() != Some(ch) { return None; } }"
        else:
            d_desc = "`()`, `[]`, `{}`, `<>`"
            open_match = "'(' => stack.push(')'), '[' => stack.push(']'), '{' => stack.push('}'), '<' => stack.push('>'),"
            close_match = "')' | ']' | '}' | '>' => { if stack.pop() != Some(ch) { return None; } }"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(input: &str) -> Option<usize>
```
Validate balanced delimiters ({d_desc}) in `input` while ignoring all other Unicode characters. If balanced, return `Some(max_depth)` (returning `Some(0)` if no delimiters appear); otherwise return `None`."""
        sol = f"""pub fn {fn}(input: &str) -> Option<usize> {{
    let mut stack: Vec<char> = Vec::new();
    let mut max_depth = 0usize;
    for ch in input.chars() {{
        match ch {{
            {open_match}
            {close_match}
            _ => continue,
        }}
        max_depth = max_depth.max(stack.len());
    }}
    if stack.is_empty() {{ Some(max_depth) }} else {{ None }}
}}"""
        tests = f"""assert_eq!({fn}(""), Some(0));
assert_eq!({fn}("café 🦀"), Some(0));
assert_eq!({fn}("((a)(b))"), Some(2));
assert_eq!({fn}("(()"), None);
if {str(multi).lower()} {{
    assert_eq!({fn}("([{{}}])"), Some(3));
    assert_eq!({fn}("([)]"), None);
}}
if {str(angle).lower()} {{
    assert_eq!({fn}("(<[x]>)"), Some(3));
    assert_eq!({fn}("<]"), None);
}}"""
        cases.append(_c(fam, i, "train", "stack_queue_fsm", fn, spec, sol, tests))

    # 65. synth_fsm_undo_redo_log (TRAIN)
    fam = "synth_fsm_undo_redo_log"
    configs = [
        ("replay_stack_history", "vec"),
        ("replay_counter_history", "counter"),
        ("simulate_buffer_undo_redo", "vec"),
        ("simulate_ledger_undo_redo", "counter"),
        ("apply_editor_ops_i64", "vec"),
        ("apply_balance_ops_i64", "counter"),
        ("run_versioned_stack_cmds", "vec"),
        ("run_versioned_sum_cmds", "counter"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "vec":
            spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(commands: &[&str]) -> Vec<i64>
```
Simulate commands on an initially empty `Vec<i64>` with undo/redo stacks:
- `"push <i64>"`: push value onto the list and clear the redo stack.
- `"pop"`: if non-empty, pop the last value and record it on the undo stack (clearing the redo stack); if empty, no-op.
- `"undo"`: revert the most recent mutating command (`push` or `pop`) and move it to the redo stack (no-op if empty).
- `"redo"`: reapply the most recently undone command and move it back to the undo stack (no-op if empty).
Ignore malformed commands cleanly."""
            sol = f"""#[derive(Clone, Copy)]
enum Op {{
    Push(i64),
    Pop(i64),
}}

pub fn {fn}(commands: &[&str]) -> Vec<i64> {{
    let mut data: Vec<i64> = Vec::new();
    let mut undo: Vec<Op> = Vec::new();
    let mut redo: Vec<Op> = Vec::new();
    for &cmd in commands {{
        let trimmed = cmd.trim();
        if let Some(rest) = trimmed.strip_prefix("push ") {{
            if let Ok(v) = rest.trim().parse::<i64>() {{
                data.push(v);
                undo.push(Op::Push(v));
                redo.clear();
            }}
        }} else if trimmed == "pop" {{
            if let Some(v) = data.pop() {{
                undo.push(Op::Pop(v));
                redo.clear();
            }}
        }} else if trimmed == "undo" {{
            if let Some(op) = undo.pop() {{
                match op {{
                    Op::Push(_) => {{ data.pop(); }}
                    Op::Pop(v) => {{ data.push(v); }}
                }}
                redo.push(op);
            }}
        }} else if trimmed == "redo" {{
            if let Some(op) = redo.pop() {{
                match op {{
                    Op::Push(v) => {{ data.push(v); }}
                    Op::Pop(_) => {{ data.pop(); }}
                }}
                undo.push(op);
            }}
        }}
    }}
    data
}}"""
            tests = f"""assert_eq!({fn}(&[]), vec![]);
assert_eq!({fn}(&["undo", "redo", "pop"]), vec![]);
assert_eq!({fn}(&["push 1", "push 2", "undo", "redo", "pop", "undo"]), vec![1, 2]);
assert_eq!({fn}(&["push 1", "push 2", "undo", "push 3", "redo"]), vec![1, 3]);"""
        else:
            spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(commands: &[&str]) -> i64
```
Simulate commands on an initially `0i64` accumulator with undo/redo history (using saturating arithmetic):
- `"add <i64>"`: add delta to accumulator, record old value on undo stack, clear redo stack.
- `"set <i64>"`: set accumulator to value, record old value on undo stack, clear redo stack.
- `"undo"`: restore previous accumulator value and push current value onto redo stack (no-op if empty).
- `"redo"`: restore value from redo stack and push current value onto undo stack (no-op if empty).
Ignore unrecognized/malformed commands."""
            sol = f"""pub fn {fn}(commands: &[&str]) -> i64 {{
    let mut cur = 0i64;
    let mut undo: Vec<i64> = Vec::new();
    let mut redo: Vec<i64> = Vec::new();
    for &cmd in commands {{
        let t = cmd.trim();
        if let Some(rest) = t.strip_prefix("add ") {{
            if let Ok(d) = rest.trim().parse::<i64>() {{
                undo.push(cur);
                cur = cur.saturating_add(d);
                redo.clear();
            }}
        }} else if let Some(rest) = t.strip_prefix("set ") {{
            if let Ok(v) = rest.trim().parse::<i64>() {{
                undo.push(cur);
                cur = v;
                redo.clear();
            }}
        }} else if t == "undo" {{
            if let Some(prev) = undo.pop() {{
                redo.push(cur);
                cur = prev;
            }}
        }} else if t == "redo" {{
            if let Some(next) = redo.pop() {{
                undo.push(cur);
                cur = next;
            }}
        }}
    }}
    cur
}}"""
            tests = f"""assert_eq!({fn}(&[]), 0);
assert_eq!({fn}(&["add 10", "set 3", "undo", "redo", "undo"]), 10);
assert_eq!({fn}(&["add 5", "undo", "add 2", "redo"]), 2);"""
        cases.append(_c(fam, i, "train", "stack_queue_fsm", fn, spec, sol, tests))

    # 66. synth_fsm_sliding_rate_limit (TRAIN)
    fam = "synth_fsm_sliding_rate_limit"
    configs = [
        ("allow_sliding_window_half_open", False),
        ("allow_sliding_window_closed", True),
        ("filter_requests_half_open", False),
        ("filter_requests_closed", True),
        ("gate_events_window_strict", False),
        ("gate_events_window_inclusive", True),
        ("throttle_timestamps_excl", False),
        ("throttle_timestamps_incl", True),
    ]
    for i, (fn, inclusive) in enumerate(configs):
        if inclusive:
            evict_cond = "ts.saturating_sub(front) > window"
            w_desc = "closed window `[ts - window, ts]` (so an earlier accepted request at `t` expires when `ts - t > window`)"
        else:
            evict_cond = "ts.saturating_sub(front) >= window"
            w_desc = "half-open window `(ts - window, ts]` (so an earlier accepted request at `t` expires when `ts - t >= window`)"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(timestamps: &[u64], window: u64, max_requests: usize) -> Vec<bool>
```
Given non-decreasing request `timestamps`, return a `Vec<bool>` indicating whether each request is accepted under a sliding-window rate limiter allowing at most `max_requests` accepted requests inside the {w_desc}. Only accepted requests count toward the quota. If `max_requests == 0`, every request is rejected."""
        sol = f"""use std::collections::VecDeque;

pub fn {fn}(timestamps: &[u64], window: u64, max_requests: usize) -> Vec<bool> {{
    let mut accepted: VecDeque<u64> = VecDeque::new();
    let mut out = Vec::with_capacity(timestamps.len());
    for &ts in timestamps {{
        while let Some(&front) = accepted.front() {{
            if {evict_cond} {{
                accepted.pop_front();
            }} else {{
                break;
            }}
        }}
        if accepted.len() < max_requests {{
            accepted.push_back(ts);
            out.push(true);
        }} else {{
            out.push(false);
        }}
    }}
    out
}}"""
        tests = f"""assert_eq!({fn}(&[], 10, 2), vec![]);
assert_eq!({fn}(&[1, 2], 10, 0), vec![false, false]);
let got = {fn}(&[0, 5, 10], 10, 2);
assert_eq!(got, if {str(inclusive).lower()} {{ vec![true, true, false] }} else {{ vec![true, true, true] }});"""
        cases.append(_c(fam, i, "train", "stack_queue_fsm", fn, spec, sol, tests))

    # 67. synth_fsm_simplify_posix_path (TRAIN)
    fam = "synth_fsm_simplify_posix_path"
    configs = [
        ("normalize_abs_posix_path", True),
        ("normalize_rel_or_abs_path", False),
        ("canonicalize_unix_abs", True),
        ("canonicalize_unix_mixed", False),
        ("clean_slash_path_abs", True),
        ("clean_slash_path_any", False),
        ("resolve_dot_segments_abs", True),
        ("resolve_dot_segments_any", False),
    ]
    for i, (fn, force_abs) in enumerate(configs):
        if force_abs:
            spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(path: &str) -> String
```
Normalize a POSIX-style path as an absolute path starting with `'/'`: collapse repeated `'/'`, ignore `'.'`, pop one directory on `'..'` (clamping at root `'/'`), and strip any trailing `'/'` (except for root `"/"` itself). Handle empty input (returns `"/"`) and Unicode directory names."""
            sol = f"""pub fn {fn}(path: &str) -> String {{
    let mut stack: Vec<&str> = Vec::new();
    for seg in path.split('/') {{
        match seg {{
            "" | "." => {{}}
            ".." => {{ stack.pop(); }}
            name => stack.push(name),
        }}
    }}
    if stack.is_empty() {{
        "/".to_string()
    }} else {{
        format!("/{{}}", stack.join("/"))
    }}
}}"""
            tests = f"""assert_eq!({fn}(""), "/");
assert_eq!({fn}("/a/./b/../../c/"), "/c");
assert_eq!({fn}("/../café//dir/."), "/café/dir");"""
        else:
            spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(path: &str) -> String
```
Normalize a POSIX-style path preserving whether it is absolute (starts with `'/'`) or relative: collapse repeated `'/'`, drop `'.'`, resolve `'..'` (clamping at root for absolute paths, or preserving leading `".."` segments for relative paths). Empty relative result becomes `"."`; empty absolute result becomes `"/"`."""
            sol = f"""pub fn {fn}(path: &str) -> String {{
    let is_abs = path.starts_with('/');
    let mut stack: Vec<&str> = Vec::new();
    for seg in path.split('/') {{
        match seg {{
            "" | "." => {{}}
            ".." => {{
                if let Some(&top) = stack.last() {{
                    if top != ".." {{
                        stack.pop();
                    }} else if !is_abs {{
                        stack.push("..");
                    }}
                }} else if !is_abs {{
                    stack.push("..");
                }}
            }}
            name => stack.push(name),
        }}
    }}
    if is_abs {{
        if stack.is_empty() {{ "/".to_string() }} else {{ format!("/{{}}", stack.join("/")) }}
    }} else if stack.is_empty() {{
        ".".to_string()
    }} else {{
        stack.join("/")
    }}
}}"""
            tests = f"""assert_eq!({fn}(""), ".");
assert_eq!({fn}("/../../a/"), "/a");
assert_eq!({fn}("a/b/../../..//café/."), "../café");"""
        cases.append(_c(fam, i, "train", "stack_queue_fsm", fn, spec, sol, tests))

    # 68. synth_fsm_ring_buffer_sim (TRAIN)
    fam = "synth_fsm_ring_buffer_sim"
    configs = [
        ("sim_ring_overwrite_final", True, "final"),
        ("sim_ring_drop_newest_final", False, "final"),
        ("sim_ring_overwrite_popped", True, "popped"),
        ("sim_ring_drop_newest_popped", False, "popped"),
        ("run_bounded_queue_evict", True, "final"),
        ("run_bounded_queue_reject", False, "final"),
        ("trace_ring_pops_evict", True, "popped"),
        ("trace_ring_pops_reject", False, "popped"),
    ]
    for i, (fn, overwrite, ret_mode) in enumerate(configs):
        pol_desc = "overwrite (evict) the oldest element when full" if overwrite else "drop (ignore) the newly pushed element when full"
        ret_desc = "the final queue contents from oldest to newest" if ret_mode == "final" else "all values returned by `None` (pop) operations in order (ignoring pops on an empty queue)"
        full_code = "q.pop_front(); q.push_back(v);" if overwrite else ""
        ret_code = "q.into_iter().collect()" if ret_mode == "final" else "popped"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(capacity: usize, ops: &[Option<i64>]) -> Vec<i64>
```
Simulate a FIFO ring buffer of capacity `capacity` executing `ops`, where `Some(v)` pushes `v` and `None` pops the oldest element. On push when full, {pol_desc}. If `capacity == 0`, pushes never store anything. Return {ret_desc}."""
        sol = f"""use std::collections::VecDeque;

pub fn {fn}(capacity: usize, ops: &[Option<i64>]) -> Vec<i64> {{
    let mut q: VecDeque<i64> = VecDeque::with_capacity(capacity);
    let mut popped: Vec<i64> = Vec::new();
    for &op in ops {{
        match op {{
            Some(v) => {{
                if capacity == 0 {{
                    continue;
                }}
                if q.len() == capacity {{
                    {full_code}
                }} else {{
                    q.push_back(v);
                }}
            }}
            None => {{
                if let Some(v) = q.pop_front() {{
                    popped.push(v);
                }}
            }}
        }}
    }}
    let _ = &popped;
    {ret_code}
}}"""
        tests = f"""assert_eq!({fn}(0, &[Some(1), None]), vec![]);
let ops = [Some(1), Some(2), Some(3), None, Some(4)];
let got = {fn}(2, &ops);
match ({str(overwrite).lower()}, "{ret_mode}") {{
    (true, "final") => assert_eq!(got, vec![3, 4]),
    (false, "final") => assert_eq!(got, vec![2, 4]),
    (true, "popped") => assert_eq!(got, vec![2]),
    _ => assert_eq!(got, vec![1]),
}}"""
        cases.append(_c(fam, i, "train", "stack_queue_fsm", fn, spec, sol, tests))

    # 69. synth_fsm_next_greater_elem (TRAIN)
    fam = "synth_fsm_next_greater_elem"
    configs = [
        ("next_greater_values", ">", "val"),
        ("next_smaller_values", "<", "val"),
        ("next_greater_distances", ">", "dist"),
        ("next_smaller_distances", "<", "dist"),
        ("next_ge_values", ">=", "val"),
        ("next_le_values", "<=", "val"),
        ("prev_greater_values", "prev_>", "val"),
        ("prev_smaller_values", "prev_<", "val"),
    ]
    for i, (fn, op, ret_kind) in enumerate(configs):
        if op.startswith("prev_"):
            cmp_op = op.split("_")[1]
            word = "strictly greater" if cmp_op == ">" else "strictly smaller"
            sig = f"pub fn {fn}(values: &[i64]) -> Vec<Option<i64>>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
For each index `i`, find the nearest element to its left (`j < i`) that is {word} than `values[i]`, returning `None` if no such element exists. Use an `O(n)` monotonic stack."""
            pop_cond = f"!(stack_top {cmp_op} v)"
            sol = f"""{sig} {{
    let mut stack: Vec<i64> = Vec::new();
    let mut out = Vec::with_capacity(values.len());
    for &v in values {{
        while let Some(&stack_top) = stack.last() {{
            if {pop_cond} {{
                stack.pop();
            }} else {{
                break;
            }}
        }}
        out.push(stack.last().copied());
        stack.push(v);
    }}
    out
}}"""
            tests = f"""assert_eq!({fn}(&[]), vec![]);
let got = {fn}(&[3, 1, 4, 2]);
if "{cmp_op}" == ">" {{
    assert_eq!(got, vec![None, Some(3), None, Some(4)]);
}} else {{
    assert_eq!(got, vec![None, None, Some(1), Some(1)]);
}}"""
        else:
            word = {">": "strictly greater", "<": "strictly smaller", ">=": "greater than or equal", "<=": "less than or equal"}[op]
            if ret_kind == "val":
                sig = f"pub fn {fn}(values: &[i64]) -> Vec<Option<i64>>"
                assign = "out[idx] = Some(v);"
                init_val = "None"
                ret_desc = f"the value of the nearest element to its right (`j > i`) that is {word} than `values[i]` (`None` if none)"
            else:
                sig = f"pub fn {fn}(values: &[i64]) -> Vec<usize>"
                assign = "out[idx] = i - idx;"
                init_val = "0usize"
                ret_desc = f"the index distance `j - i` to the nearest element to its right (`j > i`) that is {word} than `values[i]` (`0` if none)"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
For each index `i` in `values`, compute {ret_desc}. Use an `O(n)` monotonic stack."""
            sol = f"""{sig} {{
    let mut out = vec![{init_val}; values.len()];
    let mut stack: Vec<usize> = Vec::new();
    for (i, &v) in values.iter().enumerate() {{
        while let Some(&idx) = stack.last() {{
            if v {op} values[idx] {{
                stack.pop();
                {assign}
            }} else {{
                break;
            }}
        }}
        stack.push(i);
    }}
    out
}}"""
            tests = f"""assert!({fn}(&[]).is_empty());
let got = {fn}(&[2, 2, 5, 1]);
assert_eq!(got.len(), 4);"""
        cases.append(_c(fam, i, "train", "stack_queue_fsm", fn, spec, sol, tests))

    # 70. synth_fsm_token_bucket_sim (VAL)
    fam = "synth_fsm_token_bucket_sim"
    configs = [
        ("sim_token_bucket_full_start", True, False),
        ("sim_token_bucket_empty_start", False, False),
        ("sim_token_bucket_full_partial_ok", True, True),
        ("sim_token_bucket_empty_partial_ok", False, True),
        ("rate_limit_tokens_full", True, False),
        ("rate_limit_tokens_zero", False, False),
        ("burst_bucket_decisions_full", True, False),
        ("burst_bucket_decisions_empty", False, False),
    ]
    for i, (fn, start_full, allow_zero_cost_when_empty) in enumerate(configs):
        st_desc = "starts full (`tokens = capacity`) at the timestamp of the first request" if start_full else "starts empty (`tokens = 0`) at timestamp `0`"
        init_tokens = "capacity" if start_full else "0u64"
        init_time = "requests.first().map(|r| r.0).unwrap_or(0)" if start_full else "0u64"
        zero_note = " A request with `cost == 0` is always accepted without consuming tokens." if allow_zero_cost_when_empty else " A request with `cost > tokens` is rejected without consuming tokens."
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(capacity: u64, refill_per_tick: u64, requests: &[(u64, u64)]) -> Vec<bool>
```
Simulate a token bucket over non-decreasing `(timestamp, cost)` requests. The bucket {st_desc}. Before processing each request at `ts`, add `(ts.saturating_sub(last_ts)).saturating_mul(refill_per_tick)` tokens, capped at `capacity`, then update `last_ts = ts`. Accept and subtract `cost` if `tokens >= cost`; otherwise reject and leave `tokens` unchanged.{zero_note}"""
        sol = f"""pub fn {fn}(capacity: u64, refill_per_tick: u64, requests: &[(u64, u64)]) -> Vec<bool> {{
    let mut tokens = {init_tokens};
    let mut last_ts = {init_time};
    let mut out = Vec::with_capacity(requests.len());
    for &(ts, cost) in requests {{
        let elapsed = ts.saturating_sub(last_ts);
        let added = elapsed.saturating_mul(refill_per_tick);
        tokens = tokens.saturating_add(added).min(capacity);
        last_ts = ts;
        if tokens >= cost {{
            tokens -= cost;
            out.push(true);
        }} else {{
            out.push(false);
        }}
    }}
    out
}}"""
        tests = f"""assert_eq!({fn}(10, 2, &[]), vec![]);
let got = {fn}(5, 1, &[(0, 3), (1, 4), (3, 4)]);
if {str(start_full).lower()} {{
    assert_eq!(got, vec![true, false, true]);
}} else {{
    assert_eq!(got, vec![false, false, false]);
    assert_eq!({fn}(5, 2, &[(2, 3), (3, 3)]), vec![true, true]);
}}"""
        cases.append(_c(fam, i, "val", "stack_queue_fsm", fn, spec, sol, tests))

    return cases
