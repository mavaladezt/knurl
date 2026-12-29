"""Synthesis families 1-38 (Groups A, B, C, D): Collections, Strings/Unicode, Iterators, Arithmetic/Intervals."""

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


def build_synth_part1() -> List[ProblemCase]:
    cases: List[ProblemCase] = []

    # =========================================================================
    # GROUP A: COLLECTIONS (10 families: 8 train, 2 val)
    # =========================================================================

    # 1. synth_col_freq_threshold (TRAIN)
    fam = "synth_col_freq_threshold"
    configs = [
        ("tally_min_occurrences", "at least", ">=", False, 2, "desc_count_asc_val"),
        ("collect_exact_multiplicity", "exactly", "==", False, 2, "asc_val"),
        ("find_rare_readings", "at most", "<=", False, 1, "asc_val"),
        ("filter_frequent_codes", "at least", ">=", True, 3, "desc_count_asc_val"),
        ("select_repeated_ids", "strictly more than", ">", False, 1, "asc_val"),
        ("extract_bounded_counts", "at least", ">=", False, 2, "asc_val"),
        ("rank_common_signals", "at least", ">=", False, 2, "desc_count_desc_val"),
        ("list_singleton_markers", "exactly", "==", False, 1, "desc_val"),
    ]
    for i, (fn, phrase, op, nonneg, thresh, order) in enumerate(configs):
        filt = "if v < 0 { continue; }\n        " if nonneg else ""
        extra_spec = " Ignore negative input values before counting." if nonneg else ""
        if order == "desc_count_asc_val":
            sort_line = "out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));"
            ord_desc = "sorted by count descending, then value ascending"
        elif order == "desc_count_desc_val":
            sort_line = "out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0)));"
            ord_desc = "sorted by count descending, then value descending"
        elif order == "desc_val":
            sort_line = "out.sort_by(|a, b| b.0.cmp(&a.0));"
            ord_desc = "sorted by value descending"
        else:
            sort_line = "out.sort_by(|a, b| a.0.cmp(&b.0));"
            ord_desc = "sorted by value ascending"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(values: &[i64], threshold: usize) -> Vec<(i64, usize)>
```
Count occurrences of each integer in `values` and return `(value, count)` pairs for elements whose count is {phrase} `threshold`, {ord_desc}.{extra_spec}
Handle empty slices, single elements, negative numbers, and `i64::MIN`/`i64::MAX` cleanly."""
        sol = f"""use std::collections::HashMap;

pub fn {fn}(values: &[i64], threshold: usize) -> Vec<(i64, usize)> {{
    let mut counts: HashMap<i64, usize> = HashMap::new();
    for &v in values {{
        {filt}*counts.entry(v).or_insert(0) += 1;
    }}
    let mut out: Vec<(i64, usize)> = counts
        .into_iter()
        .filter(|&(_, c)| c {op} threshold)
        .collect();
    {sort_line}
    out
}}"""
        tests = f"""assert_eq!({fn}(&[], {thresh}), vec![]);
let data = vec![-5, 3, -5, 3, 3, 10, i64::MIN, i64::MIN, 10, -5];
let res = {fn}(&data, {thresh});
let mut exp_map = std::collections::HashMap::new();
for &v in &data {{ {filt}*exp_map.entry(v).or_insert(0usize) += 1; }}
let mut exp: Vec<(i64, usize)> = exp_map.into_iter().filter(|&(_, c)| c {op} {thresh}).collect();
{sort_line.replace("out.", "exp.")}
assert_eq!(res, exp);
let single = vec![42];
let s_res = {fn}(&single, {thresh});
assert_eq!(s_res.is_empty(), !(1usize {op} {thresh}));"""
        cases.append(_c(fam, i, "train", "collections", fn, spec, sol, tests))

    # 2. synth_col_invert_multimap (TRAIN)
    fam = "synth_col_invert_multimap"
    configs = [
        ("invert_tag_index", True, 1, False),
        ("group_owners_by_role", True, 2, False),
        ("map_buckets_to_items", False, 1, False),
        ("build_reverse_catalog", True, 1, True),
        ("index_aliases_by_target", False, 2, False),
        ("cluster_keys_by_label", True, 1, False),
        ("reverse_dependency_map", True, 2, True),
        ("pivot_attribute_pairs", False, 1, True),
    ]
    for i, (fn, dedup, min_grp, rev_keys) in enumerate(configs):
        key_sort = "ks.sort_by(|a, b| b.cmp(a));" if rev_keys else "ks.sort();"
        dedup_line = "\n        ks.dedup();" if dedup else ""
        dedup_desc = "deduplicated and " if dedup else ""
        ord_desc = "descending" if rev_keys else "ascending"
        min_desc = f" Omit any target value whose resulting key list has fewer than {min_grp} entries." if min_grp > 1 else ""
        spec = f"""Implement `{fn}`:
```rust
use std::collections::BTreeMap;

pub fn {fn}(pairs: &[(&str, &str)]) -> BTreeMap<String, Vec<String>>
```
Invert `(key, value)` pairs into a `BTreeMap<String, Vec<String>>` mapping each `value` to its associated `key`s, with each key list {dedup_desc}sorted in {ord_desc} lexicographic order.{min_desc}
Handle empty input, duplicate pairs, and Unicode strings."""
        sol = f"""use std::collections::BTreeMap;

pub fn {fn}(pairs: &[(&str, &str)]) -> BTreeMap<String, Vec<String>> {{
    let mut map: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for &(k, v) in pairs {{
        map.entry(v.to_string()).or_default().push(k.to_string());
    }}
    let mut out = BTreeMap::new();
    for (v, mut ks) in map {{
        {key_sort}{dedup_line}
        if ks.len() >= {min_grp} {{
            out.insert(v, ks);
        }}
    }}
    out
}}"""
        tests = f"""assert!({fn}(&[]).is_empty());
let inp = vec![("α", "g1"), ("β", "g1"), ("α", "g1"), ("γ", "g2"), ("δ", "g1")];
let got = {fn}(&inp);
let g1 = got.get("g1").unwrap();
let mut exp1 = vec!["α".to_string(), "β".to_string(), "α".to_string(), "δ".to_string()];
{key_sort.replace("ks.", "exp1.")}{dedup_line.replace("ks.", "exp1.")}
assert_eq!(g1, &exp1);
assert_eq!(got.contains_key("g2"), 1 >= {min_grp});"""
        cases.append(_c(fam, i, "train", "collections", fn, spec, sol, tests))

    # 3. synth_col_set_diff_sym (TRAIN)
    fam = "synth_col_set_diff_sym"
    configs = [
        ("symmetric_unique_diff", "sym", True, False),
        ("symmetric_diff_desc", "sym", False, False),
        ("sorted_unique_intersection", "inter", True, False),
        ("shared_positive_elements", "inter", True, True),
        ("left_only_distinct", "left", True, False),
        ("right_only_desc", "right", False, False),
        ("union_unique_sorted", "union", True, False),
        ("left_only_nonneg", "left", True, True),
    ]
    for i, (fn, op, asc, nonneg) in enumerate(configs):
        op_desc = {
            "sym": "symmetric difference (elements in exactly one of `a` or `b`)",
            "inter": "intersection (elements present in both `a` and `b`)",
            "left": "relative complement `a \\ b` (elements in `a` but not `b`)",
            "right": "relative complement `b \\ a` (elements in `b` but not `a`)",
            "union": "union (elements present in `a` or `b`)",
        }[op]
        op_expr = {
            "sym": "sa.symmetric_difference(&sb)",
            "inter": "sa.intersection(&sb)",
            "left": "sa.difference(&sb)",
            "right": "sb.difference(&sa)",
            "union": "sa.union(&sb)",
        }[op]
        sort_stmt = "out.sort();" if asc else "out.sort_by(|x, y| y.cmp(x));"
        filt_stmt = ".filter(|&x| x >= 0)" if nonneg else ""
        extra = " Include only non-negative (`>= 0`) values." if nonneg else ""
        ord_word = "ascending" if asc else "descending"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(a: &[i64], b: &[i64]) -> Vec<i64>
```
Return the deduplicated {op_desc}, sorted in {ord_word} order.{extra}
Handle empty slices, duplicates within each input, and negative/extreme `i64` values."""
        sol = f"""use std::collections::HashSet;

pub fn {fn}(a: &[i64], b: &[i64]) -> Vec<i64> {{
    let sa: HashSet<i64> = a.iter().copied(){filt_stmt}.collect();
    let sb: HashSet<i64> = b.iter().copied(){filt_stmt}.collect();
    let mut out: Vec<i64> = {op_expr}.copied().collect();
    {sort_stmt}
    out
}}"""
        tests = f"""assert_eq!({fn}(&[], &[]), vec![]);
let a = vec![-3, 1, 2, 2, 5, i64::MAX];
let b = vec![2, 5, 8, -3, -3];
let got = {fn}(&a, &b);
let sa: std::collections::HashSet<i64> = a.iter().copied(){filt_stmt}.collect();
let sb: std::collections::HashSet<i64> = b.iter().copied(){filt_stmt}.collect();
let mut exp: Vec<i64> = {op_expr}.copied().collect();
{sort_stmt.replace("out.", "exp.")}
assert_eq!(got, exp);"""
        cases.append(_c(fam, i, "train", "collections", fn, spec, sol, tests))

    # 4. synth_col_group_sum_btree (TRAIN)
    fam = "synth_col_group_sum_btree"
    configs = [
        ("accumulate_ledger_balances", "sum_sat", True),
        ("aggregate_metric_totals", "sum_sat", False),
        ("peak_score_per_channel", "max", False),
        ("lowest_reading_per_sensor", "min", False),
        ("nonzero_account_deltas", "sum_sat", True),
        ("max_positive_by_bucket", "max", True),
        ("min_nonzero_by_tag", "min", True),
        ("sum_clamped_by_region", "sum_sat", False),
    ]
    for i, (fn, mode, drop_zero) in enumerate(configs):
        if mode == "sum_sat":
            upd = "let e = map.entry(k.to_string()).or_insert(0);\n        *e = e.saturating_add(v);"
            m_desc = "saturating sum"
        elif mode == "max":
            upd = "map.entry(k.to_string()).and_modify(|e| *e = (*e).max(v)).or_insert(v);"
            m_desc = "maximum value"
        else:
            upd = "map.entry(k.to_string()).and_modify(|e| *e = (*e).min(v)).or_insert(v);"
            m_desc = "minimum value"
        drop_stmt = "\n    map.retain(|_, v| *v != 0);" if drop_zero else ""
        drop_desc = " Drop any key whose final aggregated value equals `0`." if drop_zero else ""
        spec = f"""Implement `{fn}`:
```rust
use std::collections::BTreeMap;

pub fn {fn}(entries: &[(&str, i64)]) -> BTreeMap<String, i64>
```
Aggregate `(key, value)` records into a `BTreeMap<String, i64>` computing the {m_desc} per key.{drop_desc}
Handle empty input, negative values, `i64::MAX`/`i64::MIN` without overflow, and Unicode keys."""
        sol = f"""use std::collections::BTreeMap;

pub fn {fn}(entries: &[(&str, i64)]) -> BTreeMap<String, i64> {{
    let mut map: BTreeMap<String, i64> = BTreeMap::new();
    for &(k, v) in entries {{
        {upd}
    }}{drop_stmt}
    map
}}"""
        tests = f"""assert!({fn}(&[]).is_empty());
let data = vec![("α", 5), ("α", -5), ("β", i64::MAX), ("β", 10), ("γ", -4)];
let got = {fn}(&data);
if "{mode}" == "sum_sat" {{
    assert_eq!(got.get("β"), Some(&i64::MAX));
    assert_eq!(got.contains_key("α"), !{str(drop_zero).lower()});
}} else if "{mode}" == "max" {{
    assert_eq!(got.get("α"), Some(&5));
    assert_eq!(got.get("β"), Some(&i64::MAX));
}} else {{
    assert_eq!(got.get("α"), Some(&-5));
    assert_eq!(got.get("β"), Some(&10));
}}
assert_eq!(got.get("γ"), Some(&-4));"""
        cases.append(_c(fam, i, "train", "collections", fn, spec, sol, tests))

    # 5. synth_col_dedup_keep_policy (TRAIN)
    fam = "synth_col_dedup_keep_policy"
    configs = [
        ("dedup_keep_first_str", "str", "first", False),
        ("dedup_keep_last_str", "str", "last", False),
        ("dedup_casefold_first", "str", "first", True),
        ("dedup_casefold_last", "str", "last", True),
        ("dedup_keep_first_i64", "i64", "first", False),
        ("dedup_keep_last_i64", "i64", "last", False),
        ("dedup_abs_keep_first", "i64", "first", True),
        ("dedup_abs_keep_last", "i64", "last", True),
    ]
    for i, (fn, ty, keep, fold) in enumerate(configs):
        if ty == "str":
            sig = f"pub fn {fn}(items: &[&str]) -> Vec<String>"
            key_expr = "s.to_lowercase()" if fold else "s.to_string()"
            eq_desc = "treating strings as duplicates if their Unicode `to_lowercase()` matches" if fold else "comparing strings for exact equality"
            keep_desc = "first occurrence (preserving original casing and order)" if keep == "first" else "last occurrence (preserving original casing and final order)"
            if keep == "first":
                body = f"""    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for &s in items {{
        if seen.insert({key_expr}) {{
            out.push(s.to_string());
        }}
    }}
    out"""
            else:
                body = f"""    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for &s in items.iter().rev() {{
        if seen.insert({key_expr}) {{
            out.push(s.to_string());
        }}
    }}
    out.reverse();
    out"""
            tests = f"""assert_eq!({fn}(&[]), Vec::<String>::new());
let inp = vec!["Café", "tea", "café", "TEA", "ω"];
let got = {fn}(&inp);
if {str(fold).lower()} {{
    if "{keep}" == "first" {{
        assert_eq!(got, vec!["Café", "tea", "ω"]);
    }} else {{
        assert_eq!(got, vec!["café", "TEA", "ω"]);
    }}
}} else {{
    assert_eq!(got, vec!["Café", "tea", "café", "TEA", "ω"]);
    let dup = vec!["a", "b", "a", "c", "b"];
    let dgot = {fn}(&dup);
    if "{keep}" == "first" {{ assert_eq!(dgot, vec!["a", "b", "c"]); }}
    else {{ assert_eq!(dgot, vec!["a", "c", "b"]); }}
}}"""
        else:
            sig = f"pub fn {fn}(items: &[i64]) -> Vec<i64>"
            key_expr = "v.unsigned_abs()" if fold else "v"
            eq_desc = "treating integers as duplicates if they have the same absolute value (handling `i64::MIN` safely via `unsigned_abs()`)" if fold else "comparing integers for exact equality"
            keep_desc = "first occurrence in order" if keep == "first" else "last occurrence in order"
            if keep == "first":
                body = f"""    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for &v in items {{
        if seen.insert({key_expr}) {{
            out.push(v);
        }}
    }}
    out"""
            else:
                body = f"""    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for &v in items.iter().rev() {{
        if seen.insert({key_expr}) {{
            out.push(v);
        }}
    }}
    out.reverse();
    out"""
            tests = f"""assert_eq!({fn}(&[]), Vec::<i64>::new());
let inp = vec![-2, 3, 2, -3, i64::MIN, 5];
let got = {fn}(&inp);
if {str(fold).lower()} {{
    if "{keep}" == "first" {{ assert_eq!(got, vec![-2, 3, i64::MIN, 5]); }}
    else {{ assert_eq!(got, vec![2, -3, i64::MIN, 5]); }}
}} else {{
    let d = vec![1, 2, 1, 3, 2];
    let g = {fn}(&d);
    if "{keep}" == "first" {{ assert_eq!(g, vec![1, 2, 3]); }}
    else {{ assert_eq!(g, vec![1, 3, 2]); }}
}}"""
        spec = f"""Implement `{fn}`:
```rust
{sig}
```
Deduplicate `items`, {eq_desc}, keeping the {keep_desc}. Handle empty slices and single elements cleanly."""
        sol = f"""use std::collections::HashSet;

{sig} {{
{body}
}}"""
        cases.append(_c(fam, i, "train", "collections", fn, spec, sol, tests))

    # 6. synth_col_window_distinct_counts (TRAIN)
    fam = "synth_col_window_distinct_counts"
    configs = [
        ("sliding_distinct_counts", "distinct"),
        ("window_unique_cardinality", "distinct"),
        ("window_max_frequency", "max_freq"),
        ("sliding_duplicate_count", "dup_excess"),
        ("window_singleton_counts", "singletons"),
        ("rolling_distinct_signals", "distinct"),
        ("window_peak_multiplicity", "max_freq"),
        ("window_unique_only_count", "singletons"),
    ]
    for i, (fn, metric) in enumerate(configs):
        metric_desc = {
            "distinct": "the number of distinct elements in each window",
            "max_freq": "the highest frequency of any element in each window",
            "dup_excess": "the number of duplicate elements (`window - distinct`) in each window",
            "singletons": "the number of elements appearing exactly once in each window",
        }[metric]
        metric_expr = {
            "distinct": "counts.len()",
            "max_freq": "counts.values().copied().max().unwrap_or(0)",
            "dup_excess": "window - counts.len()",
            "singletons": "counts.values().filter(|&&c| c == 1).count()",
        }[metric]
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(values: &[i64], window: usize) -> Vec<usize>
```
For every contiguous sliding window of length `window` in `values`, compute {metric_desc}.
Return an empty `Vec` if `window == 0` or `window > values.len()`. Maintain frequencies incrementally with a `HashMap`."""
        sol = f"""use std::collections::HashMap;

pub fn {fn}(values: &[i64], window: usize) -> Vec<usize> {{
    if window == 0 || window > values.len() {{
        return Vec::new();
    }}
    let mut counts: HashMap<i64, usize> = HashMap::new();
    for &v in &values[..window] {{
        *counts.entry(v).or_insert(0) += 1;
    }}
    let mut out = Vec::with_capacity(values.len() - window + 1);
    out.push({metric_expr});
    for i in window..values.len() {{
        let old = values[i - window];
        if let Some(c) = counts.get_mut(&old) {{
            *c -= 1;
            if *c == 0 {{
                counts.remove(&old);
            }}
        }}
        *counts.entry(values[i]).or_insert(0) += 1;
        out.push({metric_expr});
    }}
    out
}}"""
        tests = f"""assert_eq!({fn}(&[], 3), vec![]);
assert_eq!({fn}(&[1, 2, 3], 0), vec![]);
assert_eq!({fn}(&[1, 2], 3), vec![]);
let xs = vec![1, 2, 1, 3, 3, 3];
let got = {fn}(&xs, 3);
let exp = match "{metric}" {{
    "distinct" => vec![2, 3, 2, 1],
    "max_freq" => vec![2, 1, 2, 3],
    "dup_excess" => vec![1, 0, 1, 2],
    _ => vec![1, 3, 1, 0],
}};
assert_eq!(got, exp);
assert_eq!({fn}(&[42], 1), vec![if "{metric}" == "dup_excess" {{ 0 }} else {{ 1 }}]);"""
        cases.append(_c(fam, i, "train", "collections", fn, spec, sol, tests))

    # 7. synth_col_partition_buckets (TRAIN)
    fam = "synth_col_partition_buckets"
    configs = [
        ("bucket_by_euclid_width", False, False),
        ("sorted_euclid_buckets", True, False),
        ("desc_euclid_buckets", True, True),
        ("group_samples_by_stride", False, False),
        ("bin_integers_sorted", True, False),
        ("partition_by_band_desc", True, True),
        ("cluster_euclid_bands", False, False),
        ("arrange_sorted_bins", True, False),
    ]
    for i, (fn, do_sort, desc) in enumerate(configs):
        sort_code = ""
        sort_desc = "preserving original relative order within each bucket"
        if do_sort and not desc:
            sort_code = "\n    for vals in map.values_mut() {\n        vals.sort();\n    }"
            sort_desc = "with elements inside each bucket sorted ascending"
        elif do_sort and desc:
            sort_code = "\n    for vals in map.values_mut() {\n        vals.sort_by(|a, b| b.cmp(a));\n    }"
            sort_desc = "with elements inside each bucket sorted descending"
        spec = f"""Implement `{fn}`:
```rust
use std::collections::BTreeMap;

pub fn {fn}(values: &[i64], width: i64) -> BTreeMap<i64, Vec<i64>>
```
Group `values` into buckets keyed by Euclidean quotient `v.div_euclid(width)` (so negative values like `-1` with `width = 10` map to bucket `-1`, not `0`), {sort_desc}.
Return an empty map if `width <= 0` or `values` is empty."""
        sol = f"""use std::collections::BTreeMap;

pub fn {fn}(values: &[i64], width: i64) -> BTreeMap<i64, Vec<i64>> {{
    let mut map: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    if width <= 0 {{
        return map;
    }}
    for &v in values {{
        map.entry(v.div_euclid(width)).or_default().push(v);
    }}{sort_code}
    map
}}"""
        tests = f"""assert!({fn}(&[], 10).is_empty());
assert!({fn}(&[1, 2, 3], 0).is_empty());
assert!({fn}(&[1, 2, 3], -5).is_empty());
let got = {fn}(&[-1, -10, 0, 9, 10, -11, 5], 10);
assert_eq!(got.keys().copied().collect::<Vec<_>>(), vec![-2, -1, 0, 1]);
let b0 = got.get(&0).unwrap();
if {str(do_sort).lower()} {{
    if {str(desc).lower()} {{ assert_eq!(b0, &vec![9, 5, 0]); }}
    else {{ assert_eq!(b0, &vec![0, 5, 9]); }}
}} else {{
    assert_eq!(b0, &vec![0, 9, 5]);
}}"""
        cases.append(_c(fam, i, "train", "collections", fn, spec, sol, tests))

    # 8. synth_col_merge_kv_precedence (TRAIN)
    fam = "synth_col_merge_kv_precedence"
    configs = [
        ("merge_kv_right_wins", "right", True),
        ("merge_kv_left_wins", "left", True),
        ("merge_kv_saturating_sum", "sum", True),
        ("merge_kv_take_max", "max", True),
        ("merge_kv_take_min", "min", True),
        ("merge_kv_right_desc", "right", False),
        ("merge_kv_sum_desc", "sum", False),
        ("merge_kv_max_desc", "max", False),
    ]
    for i, (fn, policy, asc) in enumerate(configs):
        pol_desc = {
            "right": "later entries overwrite earlier entries (with `right` taking precedence over `left`)",
            "left": "the first seen entry wins (`left` takes precedence over `right`, and earlier entries within a slice win)",
            "sum": "duplicate keys are combined using `saturating_add`",
            "max": "duplicate keys keep the maximum value",
            "min": "duplicate keys keep the minimum value",
        }[policy]
        ins = {
            "right": "map.insert(k.to_string(), v);",
            "left": "map.entry(k.to_string()).or_insert(v);",
            "sum": "map.entry(k.to_string()).and_modify(|e| *e = e.saturating_add(v)).or_insert(v);",
            "max": "map.entry(k.to_string()).and_modify(|e| *e = (*e).max(v)).or_insert(v);",
            "min": "map.entry(k.to_string()).and_modify(|e| *e = (*e).min(v)).or_insert(v);",
        }[policy]
        ord_desc = "ascending key order" if asc else "descending key order"
        collect = "map.into_iter().collect()" if asc else "map.into_iter().rev().collect()"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(left: &[(&str, i64)], right: &[(&str, i64)]) -> Vec<(String, i64)>
```
Merge key-value pairs from `left` followed by `right` where {pol_desc}. Return the merged pairs in {ord_desc}.
Handle empty slices, duplicate keys within a single slice, and `i64::MAX`/`i64::MIN` safely."""
        sol = f"""use std::collections::BTreeMap;

pub fn {fn}(left: &[(&str, i64)], right: &[(&str, i64)]) -> Vec<(String, i64)> {{
    let mut map: BTreeMap<String, i64> = BTreeMap::new();
    for &(k, v) in left.iter().chain(right.iter()) {{
        {ins}
    }}
    {collect}
}}"""
        tests = f"""assert_eq!({fn}(&[], &[]), vec![]);
let got = {fn}(&[("a", 10), ("b", 2), ("a", 5)], &[("b", 7), ("c", -1)]);
let map: std::collections::HashMap<_, _> = got.iter().cloned().collect();
match "{policy}" {{
    "right" => {{ assert_eq!(map["a"], 5); assert_eq!(map["b"], 7); }},
    "left" => {{ assert_eq!(map["a"], 10); assert_eq!(map["b"], 2); }},
    "sum" => {{ assert_eq!(map["a"], 15); assert_eq!(map["b"], 9); }},
    "max" => {{ assert_eq!(map["a"], 10); assert_eq!(map["b"], 7); }},
    _ => {{ assert_eq!(map["a"], 5); assert_eq!(map["b"], 2); }},
}}
assert_eq!(map["c"], -1);
if {str(asc).lower()} {{ assert_eq!(got[0].0, "a"); }} else {{ assert_eq!(got[0].0, "c"); }}"""
        cases.append(_c(fam, i, "train", "collections", fn, spec, sol, tests))

    # 9. synth_col_majority_quorum (VAL)
    fam = "synth_col_majority_quorum"
    configs = [
        ("quorum_elements_half", 2, True),
        ("quorum_elements_third", 3, True),
        ("quorum_elements_quarter", 4, True),
        ("quorum_elements_fifth", 5, True),
        ("quorum_elements_half_desc", 2, False),
        ("quorum_elements_third_desc", 3, False),
        ("quorum_elements_quarter_desc", 4, False),
        ("quorum_elements_sixth", 6, True),
    ]
    for i, (fn, denom, asc) in enumerate(configs):
        sort_stmt = "out.sort();" if asc else "out.sort_by(|a, b| b.cmp(a));"
        ord_w = "ascending" if asc else "descending"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(values: &[i64]) -> Vec<i64>
```
Return all distinct integers that appear strictly more than `values.len() / {denom}` times in `values`, sorted in {ord_w} order.
Return an empty `Vec` for empty input. Handle ties and negative integers."""
        sol = f"""use std::collections::HashMap;

pub fn {fn}(values: &[i64]) -> Vec<i64> {{
    if values.is_empty() {{
        return Vec::new();
    }}
    let mut counts: HashMap<i64, usize> = HashMap::new();
    for &v in values {{
        *counts.entry(v).or_insert(0) += 1;
    }}
    let limit = values.len() / {denom};
    let mut out: Vec<i64> = counts
        .into_iter()
        .filter(|&(_, c)| c > limit)
        .map(|(k, _)| k)
        .collect();
    {sort_stmt}
    out
}}"""
        tests = f"""assert_eq!({fn}(&[]), vec![]);
assert_eq!({fn}(&[-7]), vec![-7]);
let data = vec![1, 2, 1, 2, 3, 1];
let got = {fn}(&data);
let mut exp = Vec::new();
if 3 > 6 / {denom} {{ exp.push(1); }}
if 2 > 6 / {denom} {{ exp.push(2); }}
if 1 > 6 / {denom} {{ exp.push(3); }}
{sort_stmt.replace("out.", "exp.")}
assert_eq!(got, exp);"""
        cases.append(_c(fam, i, "val", "collections", fn, spec, sol, tests))

    # 10. synth_col_pair_complement_counts (VAL)
    fam = "synth_col_pair_complement_counts"
    configs = [
        ("count_sum_pairs_checked", "sum", False),
        ("count_unique_sum_pairs", "sum", True),
        ("count_diff_pairs_checked", "diff", False),
        ("count_unique_diff_pairs", "diff", True),
        ("tally_target_sum_pairs", "sum", False),
        ("tally_distinct_sum_pairs", "sum", True),
        ("tally_signed_diff_pairs", "diff", False),
        ("tally_distinct_diff_pairs", "diff", True),
    ]
    for i, (fn, mode, distinct_vals) in enumerate(configs):
        if mode == "sum" and not distinct_vals:
            desc = "Count index pairs `(i, j)` with `i < j` such that `values[i] + values[j] == target`, using checked arithmetic so overflow pairs never panic."
            sol = f"""use std::collections::HashMap;

pub fn {fn}(values: &[i64], target: i64) -> usize {{
    let mut seen: HashMap<i64, usize> = HashMap::new();
    let mut total = 0usize;
    for &v in values {{
        if let Some(need) = target.checked_sub(v) {{
            if let Some(&c) = seen.get(&need) {{
                total += c;
            }}
        }}
        *seen.entry(v).or_insert(0) += 1;
    }}
    total
}}"""
            tests = f"""assert_eq!({fn}(&[], 0), 0);
assert_eq!({fn}(&[5], 10), 0);
assert_eq!({fn}(&[2, 2, 2], 4), 3);
assert_eq!({fn}(&[1, 3, 2, 2, -1, 5], 4), 3);
assert_eq!({fn}(&[i64::MIN, i64::MAX, 0], 1), 0);"""
        elif mode == "sum" and distinct_vals:
            desc = "Count unordered distinct value pairs `{a, b}` (with `a <= b`) that can be formed from two distinct indices `i < j` such that `a + b == target`, using checked arithmetic."
            sol = f"""use std::collections::{{HashMap, HashSet}};

pub fn {fn}(values: &[i64], target: i64) -> usize {{
    let mut seen: HashMap<i64, usize> = HashMap::new();
    let mut pairs: HashSet<(i64, i64)> = HashSet::new();
    for &v in values {{
        if let Some(need) = target.checked_sub(v) {{
            if seen.contains_key(&need) {{
                let pair = if v <= need {{ (v, need) }} else {{ (need, v) }};
                pairs.insert(pair);
            }}
        }}
        *seen.entry(v).or_insert(0) += 1;
    }}
    pairs.len()
}}"""
            tests = f"""assert_eq!({fn}(&[], 0), 0);
assert_eq!({fn}(&[2, 2, 2], 4), 1);
assert_eq!({fn}(&[1, 3, 2, 2, 3, 1], 4), 2);
assert_eq!({fn}(&[i64::MIN, -1], 5), 0);"""
        elif mode == "diff" and not distinct_vals:
            desc = "Count ordered index pairs `(i, j)` with `i < j` such that `values[j] - values[i] == target`, using checked arithmetic."
            sol = f"""use std::collections::HashMap;

pub fn {fn}(values: &[i64], target: i64) -> usize {{
    let mut seen: HashMap<i64, usize> = HashMap::new();
    let mut total = 0usize;
    for &v in values {{
        if let Some(need) = v.checked_sub(target) {{
            if let Some(&c) = seen.get(&need) {{
                total += c;
            }}
        }}
        *seen.entry(v).or_insert(0) += 1;
    }}
    total
}}"""
            tests = f"""assert_eq!({fn}(&[], 2), 0);
assert_eq!({fn}(&[1, 3, 1, 3], 2), 3);
assert_eq!({fn}(&[5, 5, 5], 0), 3);
assert_eq!({fn}(&[i64::MIN, i64::MAX], 5), 0);"""
        else:
            desc = "Count distinct ordered value pairs `(a, b)` where `a` appears before `b` in `values` and `b - a == target`, using checked arithmetic."
            sol = f"""use std::collections::HashSet;

pub fn {fn}(values: &[i64], target: i64) -> usize {{
    let mut seen: HashSet<i64> = HashSet::new();
    let mut pairs: HashSet<(i64, i64)> = HashSet::new();
    for &v in values {{
        if let Some(need) = v.checked_sub(target) {{
            if seen.contains(&need) {{
                pairs.insert((need, v));
            }}
        }}
        seen.insert(v);
    }}
    pairs.len()
}}"""
            tests = f"""assert_eq!({fn}(&[], 2), 0);
assert_eq!({fn}(&[1, 3, 1, 3, 5], 2), 2);
assert_eq!({fn}(&[5, 5, 5], 0), 1);
assert_eq!({fn}(&[i64::MIN, 0], i64::MAX), 0);"""
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(values: &[i64], target: i64) -> usize
```
{desc}"""
        cases.append(_c(fam, i, "val", "collections", fn, spec, sol, tests))

    # =========================================================================
    # GROUP B: STRINGS & UNICODE (10 families: 8 train, 2 val)
    # =========================================================================

    # 11. synth_str_char_window_slice (TRAIN)
    fam = "synth_str_char_window_slice"
    configs = [
        ("slice_char_span", False, ""),
        ("extract_utf8_subslice", False, ""),
        ("crop_char_range_ellipsis", True, "..."),
        ("crop_char_range_unicode_dots", True, "…"),
        ("take_char_window_safe", False, ""),
        ("slice_scalar_interval", False, ""),
        ("excerpt_chars_with_mark", True, "~"),
        ("clip_unicode_segment", True, ".."),
    ]
    for i, (fn, add_ell, ell) in enumerate(configs):
        ell_desc = f" If the slice ends before the end of `s` (i.e., `end < char_count`) and `start < end`, append `\"{ell}\"`." if add_ell else ""
        ell_code = f"""
    if start < total && end < total && !out.is_empty() {{
        out.push_str("{ell}");
    }}""" if add_ell else ""
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(s: &str, start: usize, end: usize) -> String
```
Extract the substring spanning Unicode character indices `[start..end)` from `s` safely (never panicking on multi-byte UTF-8 such as emojis or accented letters, nor when `start >= end` or indices exceed the character count).{ell_desc}"""
        sol = f"""pub fn {fn}(s: &str, start: usize, end: usize) -> String {{
    if start >= end {{
        return String::new();
    }}
    let total = s.chars().count();
    if start >= total {{
        return String::new();
    }}
    let mut out: String = s.chars().skip(start).take(end - start).collect();{ell_code}
    out
}}"""
        exp_mid = f"fé🚀{ell}" if add_ell else "fé🚀"
        tests = f"""assert_eq!({fn}("", 0, 5), "");
assert_eq!({fn}("café🚀日本語", 2, 5), "{exp_mid}");
assert_eq!({fn}("café🚀", 5, 10), "");
assert_eq!({fn}("café🚀", 3, 2), "");
assert_eq!({fn}("café", 0, 10), "café");"""
        cases.append(_c(fam, i, "train", "strings_unicode", fn, spec, sol, tests))

    # 12. synth_str_unicode_word_wrap (TRAIN)
    fam = "synth_str_unicode_word_wrap"
    configs = [
        ("wrap_unicode_lines", False),
        ("reflow_paragraph_chars", False),
        ("wrap_lines_preserve_empty", True),
        ("fold_utf8_columns", False),
        ("wrap_caption_width", True),
        ("paginate_line_chars", False),
        ("break_text_scalar_width", True),
        ("layout_wrapped_lines", False),
    ]
    for i, (fn, keep_empty) in enumerate(configs):
        emp_ret = "vec![String::new()]" if keep_empty else "Vec::<String>::new()"
        emp_desc = "If `text` has no non-whitespace words, return `vec![String::new()]`." if keep_empty else "If `text` has no non-whitespace words, return an empty `Vec`."
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(text: &str, max_chars: usize) -> Vec<String>
```
Wrap `text` (splitting on Unicode whitespace) into lines whose Unicode character length (`chars().count()`) is at most `max_chars`. Join words on the same line with a single `' '`. If a single word has more than `max_chars` characters, hard-split it into chunks of `max_chars` characters. Return an empty `Vec` if `max_chars == 0`. {emp_desc}"""
        sol = f"""pub fn {fn}(text: &str, max_chars: usize) -> Vec<String> {{
    if max_chars == 0 {{
        return Vec::new();
    }}
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {{
        return {emp_ret};
    }}
    let mut lines: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut cur_len = 0usize;
    for w in words {{
        let wlen = w.chars().count();
        if wlen > max_chars {{
            if !cur.is_empty() {{
                lines.push(std::mem::take(&mut cur));
                cur_len = 0;
            }}
            let chars: Vec<char> = w.chars().collect();
            for chunk in chars.chunks(max_chars) {{
                let s: String = chunk.iter().collect();
                if chunk.len() == max_chars {{
                    lines.push(s);
                }} else {{
                    cur = s;
                    cur_len = chunk.len();
                }}
            }}
        }} else if cur.is_empty() {{
            cur.push_str(w);
            cur_len = wlen;
        }} else if cur_len + 1 + wlen <= max_chars {{
            cur.push(' ');
            cur.push_str(w);
            cur_len += 1 + wlen;
        }} else {{
            lines.push(std::mem::take(&mut cur));
            cur.push_str(w);
            cur_len = wlen;
        }}
    }}
    if !cur.is_empty() {{
        lines.push(cur);
    }}
    lines
}}"""
        tests = f"""assert_eq!({fn}("abc", 0), Vec::<String>::new());
let e = {fn}("   \\t  ", 5);
assert_eq!(e, {emp_ret});
assert_eq!({fn}("café naïve 日本語test", 6), vec!["café", "naïve", "日本語tes", "t"]);
assert_eq!({fn}("a b c d", 3), vec!["a b", "c d"]);"""
        cases.append(_c(fam, i, "train", "strings_unicode", fn, spec, sol, tests))

    # 13. synth_str_normalize_ws_case (TRAIN)
    fam = "synth_str_normalize_ws_case"
    configs = [
        ("collapse_ws_lower", " ", "lower"),
        ("collapse_ws_upper", " ", "upper"),
        ("slugify_ws_hyphen_lower", "-", "lower"),
        ("snake_ws_underscore_lower", "_", "lower"),
        ("title_words_space", " ", "title"),
        ("kebab_ws_upper", "-", "upper"),
        ("dot_join_lower", ".", "lower"),
        ("slash_join_title", "/", "title"),
    ]
    for i, (fn, sep, mode) in enumerate(configs):
        if mode == "lower":
            tr = "w.to_lowercase()"
            m_desc = "converted to Unicode lowercase"
        elif mode == "upper":
            tr = "w.to_uppercase()"
            m_desc = "converted to Unicode uppercase"
        else:
            tr = """{
                let mut chs = w.chars();
                match chs.next() {
                    Some(first) => format!("{}{}", first.to_uppercase(), chs.as_str().to_lowercase()),
                    None => String::new(),
                }
            }"""
            m_desc = "title-cased (first Unicode character uppercased, remaining characters lowercased)"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(input: &str) -> String
```
Trim leading/trailing Unicode whitespace, collapse any internal run of Unicode whitespace into a single `"{sep}"`, and transform each word to be {m_desc}.
Return an empty `String` for empty or whitespace-only input."""
        sol = f"""pub fn {fn}(input: &str) -> String {{
    input
        .split_whitespace()
        .map(|w| {tr})
        .collect::<Vec<String>>()
        .join("{sep}")
}}"""
        tests = f"""assert_eq!({fn}(""), "");
assert_eq!({fn}("   \\t\\n\\u{{00A0}}  "), "");
let got = {fn}("  héllo\\t  WÖRLD  ");
match "{mode}" {{
    "lower" => assert_eq!(got, format!("héllo{{}}wörld", "{sep}")),
    "upper" => assert_eq!(got, format!("HÉLLO{{}}WÖRLD", "{sep}")),
    _ => assert_eq!(got, format!("Héllo{{}}Wörld", "{sep}")),
}}"""
        cases.append(_c(fam, i, "train", "strings_unicode", fn, spec, sol, tests))

    # 14. synth_str_prefix_suffix_strip_all (TRAIN)
    fam = "synth_str_prefix_suffix_strip_all"
    configs = [
        ("strip_prefix_repeated", "prefix", False),
        ("strip_suffix_repeated", "suffix", False),
        ("strip_prefix_bounded", "prefix", True),
        ("strip_suffix_bounded", "suffix", True),
        ("trim_leading_pattern_all", "prefix", False),
        ("trim_trailing_pattern_all", "suffix", False),
        ("trim_leading_pattern_cap", "prefix", True),
        ("trim_trailing_pattern_cap", "suffix", True),
    ]
    for i, (fn, side, bounded) in enumerate(configs):
        method = "strip_prefix" if side == "prefix" else "strip_suffix"
        if bounded:
            sig = f"pub fn {fn}<'a>(s: &'a str, pat: &str, max_strips: usize) -> &'a str"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Repeatedly remove `{side}` `pat` from `s` at most `max_strips` times and return the remaining borrowed `&'a str`.
If `pat` is empty or `max_strips == 0`, return `s` unchanged without looping infinitely."""
            sol = f"""{sig} {{
    if pat.is_empty() {{
        return s;
    }}
    let mut cur = s;
    for _ in 0..max_strips {{
        match cur.{method}(pat) {{
            Some(rest) => cur = rest,
            None => break,
        }}
    }}
    cur
}}"""
            tests = f"""assert_eq!({fn}("abc", "", 5), "abc");
assert_eq!({fn}("", "ab", 3), "");
if "{side}" == "prefix" {{
    assert_eq!({fn}("éééx", "é", 2), "éx");
    assert_eq!({fn}("ééx", "é", 0), "ééx");
}} else {{
    assert_eq!({fn}("xééé", "é", 2), "xé");
    assert_eq!({fn}("xéé", "é", 0), "xéé");
}}"""
        else:
            sig = f"pub fn {fn}<'a>(s: &'a str, pat: &str) -> &'a str"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Repeatedly remove every consecutive `{side}` occurrence of `pat` from `s` and return the remaining borrowed `&'a str`.
If `pat` is empty, return `s` unchanged without looping infinitely."""
            sol = f"""{sig} {{
    if pat.is_empty() {{
        return s;
    }}
    let mut cur = s;
    while let Some(rest) = cur.{method}(pat) {{
        cur = rest;
    }}
    cur
}}"""
            tests = f"""assert_eq!({fn}("abc", ""), "abc");
assert_eq!({fn}("", "é"), "");
if "{side}" == "prefix" {{
    assert_eq!({fn}("😀😀ok", "😀"), "ok");
}} else {{
    assert_eq!({fn}("ok😀😀", "😀"), "ok");
}}"""
        cases.append(_c(fam, i, "train", "strings_unicode", fn, spec, sol, tests))

    # 15. synth_str_char_freq_top (TRAIN)
    fam = "synth_str_char_freq_top"
    configs = [
        ("top_chars_non_ws", True, False, True),
        ("top_chars_all_exact", False, False, True),
        ("top_alpha_chars_lower", True, True, True),
        ("top_chars_non_ws_desc_char", True, False, False),
        ("top_non_ascii_or_all", False, True, True),
        ("rank_frequent_glyphs", True, False, True),
        ("most_common_letters_ci", True, True, True),
        ("dominant_chars_all", False, False, False),
    ]
    for i, (fn, skip_ws, alpha_lower, asc_char) in enumerate(configs):
        if alpha_lower:
            filt_code = "for ch in s.chars().flat_map(|c| c.to_lowercase()) {\n        if !ch.is_alphabetic() { continue; }\n        *counts.entry(ch).or_insert(0) += 1;\n    }"
            f_desc = "Unicode-lowercased alphabetic characters (`is_alphabetic()`)"
        elif skip_ws:
            filt_code = "for ch in s.chars() {\n        if ch.is_whitespace() { continue; }\n        *counts.entry(ch).or_insert(0) += 1;\n    }"
            f_desc = "non-whitespace Unicode characters"
        else:
            filt_code = "for ch in s.chars() {\n        *counts.entry(ch).or_insert(0) += 1;\n    }"
            f_desc = "all Unicode characters (including whitespace)"
        tie_cmp = "a.0.cmp(&b.0)" if asc_char else "b.0.cmp(&a.0)"
        tie_desc = "character ascending" if asc_char else "character descending"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(s: &str, k: usize) -> Vec<(char, usize)>
```
Count frequencies of {f_desc} in `s`, sort by count descending and then {tie_desc}, and return at most `k` pairs.
Return an empty `Vec` if `k == 0` or no eligible characters exist."""
        sol = f"""use std::collections::HashMap;

pub fn {fn}(s: &str, k: usize) -> Vec<(char, usize)> {{
    if k == 0 {{
        return Vec::new();
    }}
    let mut counts: HashMap<char, usize> = HashMap::new();
    {filt_code}
    let mut out: Vec<(char, usize)> = counts.into_iter().collect();
    out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| {tie_cmp}));
    out.truncate(k);
    out
}}"""
        tests = f"""assert_eq!({fn}("abc", 0), vec![]);
assert_eq!({fn}("", 3), vec![]);
let got = {fn}("Éé  bb a!", 2);
if {str(alpha_lower).lower()} {{
    let exp = if {str(asc_char).lower()} {{ vec![('b', 2), ('é', 2)] }} else {{ vec![('é', 2), ('b', 2)] }};
    assert_eq!(got, exp);
}} else if {str(skip_ws).lower()} {{
    assert_eq!(got[0], ('b', 2));
    assert_eq!(got.len(), 2);
}} else {{
    assert_eq!(got.len(), 2);
    assert_eq!(got[0], (' ', 3));
}}"""
        cases.append(_c(fam, i, "train", "strings_unicode", fn, spec, sol, tests))

    # 16. synth_str_balanced_quote_split (TRAIN)
    fam = "synth_str_balanced_quote_split"
    configs = [
        ("split_quoted_commas", ',', True),
        ("split_quoted_semicolons", ';', True),
        ("split_quoted_pipes", '|', False),
        ("split_quoted_tabs", '\\t', False),
        ("parse_quoted_colon_fields", ':', True),
        ("tokenize_quoted_commas_raw", ',', False),
        ("split_quoted_spaces", ' ', False),
        ("parse_quoted_semi_raw", ';', False),
    ]
    for i, (fn, delim, trim_unquoted) in enumerate(configs):
        delim_lit = f"'{delim}'"
        trim_desc = " Trim surrounding whitespace from each field only if the field had no quoted content." if trim_unquoted else ""
        # Keep semantics super crisp: unescape \" and \\ inside quotes, detect unclosed quotes and trailing escape
        trim_logic = "if !had_quote { cur = cur.trim().to_string(); }" if trim_unquoted else ""
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(input: &str) -> Result<Vec<String>, &'static str>
```
Split `input` on delimiter `{delim_lit}` outside double-quoted segments (`"..."`). Inside quotes, `\\"` represents a literal `"` and `\\\\` represents a literal `\\` (any other `\\x` yields `Err("invalid escape")`). Return `Err("unclosed quote")` if a quote is never closed or ends on a dangling `\\`.
For an empty input string, return `Ok(Vec::new())`.{trim_desc} Preserve multi-byte UTF-8 safely."""
        sol = f"""pub fn {fn}(input: &str) -> Result<Vec<String>, &'static str> {{
    if input.is_empty() {{
        return Ok(Vec::new());
    }}
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut escaped = false;
    let mut had_quote = false;
    for ch in input.chars() {{
        if in_quotes {{
            if escaped {{
                match ch {{
                    '"' | '\\\\' => cur.push(ch),
                    _ => return Err("invalid escape"),
                }}
                escaped = false;
            }} else if ch == '\\\\' {{
                escaped = true;
            }} else if ch == '"' {{
                in_quotes = false;
            }} else {{
                cur.push(ch);
            }}
        }} else if ch == '"' {{
            in_quotes = true;
            had_quote = true;
        }} else if ch == {delim_lit} {{
            {trim_logic}
            out.push(std::mem::take(&mut cur));
            had_quote = false;
        }} else {{
            cur.push(ch);
        }}
    }}
    if in_quotes || escaped {{
        return Err("unclosed quote");
    }}
    {trim_logic}
    out.push(cur);
    Ok(out)
}}"""
        d_str = "\\t" if delim == "\\t" else delim
        tests = f"""assert_eq!({fn}(""), Ok(vec![]));
let sample = format!("a{{}}\\"b{{}}\\\\\\"c\\"{{}}café", "{d_str}", "{d_str}", "{d_str}");
let got = {fn}(&sample).unwrap();
assert_eq!(got.len(), 3);
assert_eq!(got[1], format!("b{{}}\\"c", "{d_str}"));
assert!({fn}("\\"unclosed").is_err());
assert!({fn}("\\"bad\\\\q\\"").is_err());"""
        cases.append(_c(fam, i, "train", "strings_unicode", fn, spec, sol, tests))

    # 17. synth_str_common_char_affix (TRAIN)
    fam = "synth_str_common_char_affix"
    configs = [
        ("longest_shared_char_prefix", "prefix", False),
        ("longest_shared_char_suffix", "suffix", False),
        ("common_utf8_prefix_ci", "prefix", True),
        ("common_utf8_suffix_ci", "suffix", True),
        ("shared_path_char_prefix", "prefix", False),
        ("shared_ending_chars", "suffix", False),
        ("find_common_lead_chars", "prefix", False),
        ("find_common_tail_chars", "suffix", False),
    ]
    for i, (fn, side, ci) in enumerate(configs):
        if side == "prefix" and not ci:
            sol = f"""pub fn {fn}(items: &[&str]) -> String {{
    let Some((&first, rest)) = items.split_first() else {{
        return String::new();
    }};
    let mut prefix: Vec<char> = first.chars().collect();
    for &s in rest {{
        let common = prefix.iter().zip(s.chars()).take_while(|&(a, b)| *a == b).count();
        prefix.truncate(common);
        if prefix.is_empty() {{
            break;
        }}
    }}
    prefix.into_iter().collect()
}}"""
        elif side == "suffix" and not ci:
            sol = f"""pub fn {fn}(items: &[&str]) -> String {{
    let Some((&first, rest)) = items.split_first() else {{
        return String::new();
    }};
    let mut suffix_rev: Vec<char> = first.chars().rev().collect();
    for &s in rest {{
        let common = suffix_rev.iter().zip(s.chars().rev()).take_while(|&(a, b)| *a == b).count();
        suffix_rev.truncate(common);
        if suffix_rev.is_empty() {{
            break;
        }}
    }}
    suffix_rev.into_iter().rev().collect()
}}"""
        elif side == "prefix" and ci:
            sol = f"""pub fn {fn}(items: &[&str]) -> String {{
    let Some((&first, rest)) = items.split_first() else {{
        return String::new();
    }};
    let mut prefix: Vec<char> = first.to_lowercase().chars().collect();
    for &s in rest {{
        let low = s.to_lowercase();
        let common = prefix.iter().zip(low.chars()).take_while(|&(a, b)| *a == b).count();
        prefix.truncate(common);
        if prefix.is_empty() {{
            break;
        }}
    }}
    prefix.into_iter().collect()
}}"""
        else:
            sol = f"""pub fn {fn}(items: &[&str]) -> String {{
    let Some((&first, rest)) = items.split_first() else {{
        return String::new();
    }};
    let mut suffix_rev: Vec<char> = first.to_lowercase().chars().rev().collect();
    for &s in rest {{
        let low = s.to_lowercase();
        let common = suffix_rev.iter().zip(low.chars().rev()).take_while(|&(a, b)| *a == b).count();
        suffix_rev.truncate(common);
        if suffix_rev.is_empty() {{
            break;
        }}
    }}
    suffix_rev.into_iter().rev().collect()
}}"""
        ci_desc = " comparing case-insensitively (`to_lowercase()`) and returning the lowercase result" if ci else " comparing exact Unicode scalar values (never raw UTF-8 bytes)"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(items: &[&str]) -> String
```
Return the longest common {side} across all strings in `items`,{ci_desc}. Return an empty `String` if `items` is empty."""
        tests = f"""assert_eq!({fn}(&[]), "");
assert_eq!({fn}(&["café"]), if {str(ci).lower()} {{ "café" }} else {{ "café" }});
if "{side}" == "prefix" {{
    assert_eq!({fn}(&["éa", "èa"]), "");
    assert_eq!({fn}(&["Café1", "café2"]), if {str(ci).lower()} {{ "café" }} else {{ "" }});
}} else {{
    assert_eq!({fn}(&["aé", "aè"]), "");
    assert_eq!({fn}(&["1Café", "2café"]), if {str(ci).lower()} {{ "café" }} else {{ "afé" }});
}}"""
        cases.append(_c(fam, i, "train", "strings_unicode", fn, spec, sol, tests))

    # 18. synth_str_template_subst (TRAIN)
    fam = "synth_str_template_subst"
    configs = [
        ("render_strict_placeholders", "err", "{{", "}}"),
        ("render_keep_missing_braces", "keep", "{{", "}}"),
        ("render_empty_missing_braces", "empty", "{{", "}}"),
        ("expand_bracket_strict", "err", "[[", "]]"),
        ("expand_bracket_keep", "keep", "[[", "]]"),
        ("expand_angle_strict", "err", "<<", ">>"),
        ("expand_angle_empty", "empty", "<<", ">>"),
        ("render_percent_strict", "err", "%{", "}%"),
    ]
    for i, (fn, missing, op_tok, cl_tok) in enumerate(configs):
        miss_desc = {
            "err": "Return `Err(\"missing key\")` if a placeholder key is not found in `bindings`.",
            "keep": "If a placeholder key is not found in `bindings`, leave the original placeholder token verbatim.",
            "empty": "If a placeholder key is not found in `bindings`, replace it with an empty string.",
        }[missing]
        miss_arm = {
            "err": 'return Err("missing key");',
            "keep": f'out.push_str("{op_tok}"); out.push_str(key); out.push_str("{cl_tok}");',
            "empty": "",
        }[missing]
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(template: &str, bindings: &[(&str, &str)]) -> Result<String, &'static str>
```
Expand placeholders delimited by `{op_tok}` and `{cl_tok}` (trimming whitespace around the key name inside) using `bindings` (if duplicate keys exist in `bindings`, the last one wins). Return `Err("unclosed placeholder")` if an opening `{op_tok}` has no matching `{cl_tok}`. {miss_desc}
Handle empty templates, empty keys, and multi-byte UTF-8 cleanly."""
        sol = f"""use std::collections::HashMap;

pub fn {fn}(template: &str, bindings: &[(&str, &str)]) -> Result<String, &'static str> {{
    let mut map: HashMap<&str, &str> = HashMap::new();
    for &(k, v) in bindings {{
        map.insert(k, v);
    }}
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(start) = rest.find("{op_tok}") {{
        out.push_str(&rest[..start]);
        let after_open = &rest[start + "{op_tok}".len()..];
        let Some(end) = after_open.find("{cl_tok}") else {{
            return Err("unclosed placeholder");
        }};
        let raw_key = &after_open[..end];
        let key = raw_key.trim();
        if let Some(&val) = map.get(key) {{
            out.push_str(val);
        }} else {{
            {miss_arm}
        }}
        rest = &after_open[end + "{cl_tok}".len()..];
    }}
    out.push_str(rest);
    Ok(out)
}}"""
        tests = f"""assert_eq!({fn}("", &[]), Ok(String::new()));
let tpl = format!("Hi {{}}name{{}} — {{}}emoji{{}}!", "{op_tok}", "{cl_tok}", "{op_tok}", "{cl_tok}");
assert_eq!({fn}(&tpl, &[("name", "Ana"), ("name", "Åsa"), ("emoji", "🦀")]), Ok("Hi Åsa — 🦀!".to_string()));
let unclosed = format!("Hi {{}}oops", "{op_tok}");
assert_eq!({fn}(&unclosed, &[]), Err("unclosed placeholder"));
let miss = format!("A {{}}x{{}} B", "{op_tok}", "{cl_tok}");
let mgot = {fn}(&miss, &[]);
match "{missing}" {{
    "err" => assert_eq!(mgot, Err("missing key")),
    "keep" => assert_eq!(mgot, Ok(format!("A {{}}x{{}} B", "{op_tok}", "{cl_tok}"))),
    _ => assert_eq!(mgot, Ok("A  B".to_string())),
}}"""
        cases.append(_c(fam, i, "train", "strings_unicode", fn, spec, sol, tests))

    # 19. synth_str_reverse_words_keep_sep (VAL)
    fam = "synth_str_reverse_words_keep_sep"
    configs = [
        ("reverse_each_word_in_place", "chars_in_word", "ws"),
        ("reverse_alpha_tokens_in_place", "chars_in_word", "alnum"),
        ("reverse_word_order_keep_ws", "word_order", "ws"),
        ("reverse_alnum_order_keep_punct", "word_order", "alnum"),
        ("flip_unicode_words_preserve_ws", "chars_in_word", "ws"),
        ("flip_ident_runs_keep_sep", "chars_in_word", "alnum"),
        ("mirror_token_sequence_ws", "word_order", "ws"),
        ("mirror_alnum_sequence_sep", "word_order", "alnum"),
    ]
    for i, (fn, mode, tok) in enumerate(configs):
        pred = "!c.is_whitespace()" if tok == "ws" else "c.is_alphanumeric()"
        tok_desc = "non-whitespace tokens" if tok == "ws" else "alphanumeric runs (`char::is_alphanumeric()`)"
        if mode == "chars_in_word":
            m_desc = f"Reverse the Unicode characters inside each {tok_desc} while leaving every separator character in its exact original position."
            sol = f"""pub fn {fn}(input: &str) -> String {{
    let mut out = String::with_capacity(input.len());
    let mut buf: Vec<char> = Vec::new();
    for c in input.chars() {{
        if {pred} {{
            buf.push(c);
        }} else {{
            for ch in buf.drain(..).rev() {{
                out.push(ch);
            }}
            out.push(c);
        }}
    }}
    for ch in buf.into_iter().rev() {{
        out.push(ch);
    }}
    out
}}"""
            tests = f"""assert_eq!({fn}(""), "");
if "{tok}" == "ws" {{
    assert_eq!({fn}("  café\\t🦀ok  "), "  éfac\\tko🦀  ");
}} else {{
    assert_eq!({fn}("café-🦀-12!"), "éfac-🦀-21!");
}}"""
        else:
            m_desc = f"Reverse the order of {tok_desc} across the string while keeping every separator segment in its exact original position."
            sol = f"""pub fn {fn}(input: &str) -> String {{
    let mut segments: Vec<(bool, String)> = Vec::new();
    for c in input.chars() {{
        let is_tok = {pred};
        if let Some(last) = segments.last_mut() {{
            if last.0 == is_tok {{
                last.1.push(c);
                continue;
            }}
        }}
        segments.push((is_tok, c.to_string()));
    }}
    let mut toks: Vec<String> = segments
        .iter()
        .filter(|(is_tok, _)| *is_tok)
        .map(|(_, s)| s.clone())
        .collect();
    toks.reverse();
    let mut tok_it = toks.into_iter();
    let mut out = String::with_capacity(input.len());
    for (is_tok, seg) in segments {{
        if is_tok {{
            if let Some(t) = tok_it.next() {{
                out.push_str(&t);
            }}
        }} else {{
            out.push_str(&seg);
        }}
    }}
    out
}}"""
            tests = f"""assert_eq!({fn}(""), "");
if "{tok}" == "ws" {{
    assert_eq!({fn}("  one\\t  café! "), "  café!\\t  one ");
}} else {{
    assert_eq!({fn}("α1, β2! γ3"), "γ3, β2! α1");
}}"""
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(input: &str) -> String
```
{m_desc} Handle empty strings, separator-only strings, and multi-byte UTF-8."""
        cases.append(_c(fam, i, "val", "strings_unicode", fn, spec, sol, tests))

    # 20. synth_str_truncate_utf8_bytes (VAL)
    fam = "synth_str_truncate_utf8_bytes"
    configs = [
        ("truncate_utf8_bytes_plain", ""),
        ("truncate_utf8_bytes_dots", "..."),
        ("truncate_utf8_bytes_ellipsis", "…"),
        ("truncate_utf8_bytes_tilde", "~"),
        ("fit_utf8_budget_plain", ""),
        ("fit_utf8_budget_dots", ".."),
        ("fit_utf8_budget_plus", "+"),
        ("fit_utf8_budget_arrow", "→"),
    ]
    for i, (fn, suffix) in enumerate(configs):
        if suffix == "":
            spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(s: &str, max_bytes: usize) -> &str
```
Return the longest prefix of `s` whose UTF-8 byte length is `<= max_bytes`, never splitting a multi-byte UTF-8 character."""
            sol = f"""pub fn {fn}(s: &str, max_bytes: usize) -> &str {{
    if s.len() <= max_bytes {{
        return s;
    }}
    let mut idx = max_bytes;
    while idx > 0 && !s.is_char_boundary(idx) {{
        idx -= 1;
    }}
    &s[..idx]
}}"""
            tests = f"""assert_eq!({fn}("", 0), "");
assert_eq!({fn}("café🚀", 0), "");
assert_eq!({fn}("café🚀", 4), "caf");
assert_eq!({fn}("café🚀", 5), "café");
assert_eq!({fn}("café🚀", 8), "café");
assert_eq!({fn}("café🚀", 9), "café🚀");"""
        else:
            spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(s: &str, max_bytes: usize) -> String
```
If `s.len() <= max_bytes`, return `s.to_string()`. Otherwise truncate `s` on a valid UTF-8 character boundary and append `"{suffix}"` so the total UTF-8 byte length is `<= max_bytes`. If `max_bytes < "{suffix}".len()`, return the longest valid UTF-8 prefix of `"{suffix}"` that fits within `max_bytes`."""
            sol = f"""pub fn {fn}(s: &str, max_bytes: usize) -> String {{
    if s.len() <= max_bytes {{
        return s.to_string();
    }}
    let suf = "{suffix}";
    if max_bytes < suf.len() {{
        let mut idx = max_bytes;
        while idx > 0 && !suf.is_char_boundary(idx) {{
            idx -= 1;
        }}
        return suf[..idx].to_string();
    }}
    let mut idx = max_bytes - suf.len();
    while idx > 0 && !s.is_char_boundary(idx) {{
        idx -= 1;
    }}
    let mut out = String::with_capacity(idx + suf.len());
    out.push_str(&s[..idx]);
    out.push_str(suf);
    out
}}"""
            tests = f"""assert_eq!({fn}("", 0), "");
assert_eq!({fn}("hi", 10), "hi");
let res = {fn}("café🚀日本語", 7);
assert!(res.len() <= 7);
assert!(res.ends_with("{suffix}"));
let tiny = {fn}("abcdef", 0);
assert_eq!(tiny, "");"""
        cases.append(_c(fam, i, "val", "strings_unicode", fn, spec, sol, tests))

    # =========================================================================
    # GROUP C: ITERATORS / WINDOWS / CHUNKS / SCAN (9 families: 8 train, 1 val)
    # =========================================================================

    # 21. synth_iter_monotone_runs (TRAIN)
    fam = "synth_iter_monotone_runs"
    configs = [
        ("split_strict_ascending_runs", ">", 1),
        ("split_nondecreasing_runs", ">=", 1),
        ("split_strict_descending_runs", "<", 1),
        ("split_nonincreasing_runs", "<=", 1),
        ("filter_strict_asc_runs_min2", ">", 2),
        ("filter_nondec_runs_min2", ">=", 2),
        ("filter_strict_desc_runs_min2", "<", 2),
        ("filter_noninc_runs_min3", "<=", 3),
    ]
    for i, (fn, op, min_len) in enumerate(configs):
        rel = {">": "strictly increasing (`next > prev`)", ">=": "non-decreasing (`next >= prev`)", "<": "strictly decreasing (`next < prev`)", "<=": "non-increasing (`next <= prev`)"}[op]
        filt_desc = f" Keep only runs of length `>= {min_len}`." if min_len > 1 else ""
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(values: &[i64]) -> Vec<Vec<i64>>
```
Partition `values` into maximal contiguous {rel} runs.{filt_desc} Return an empty `Vec` for empty input."""
        sol = f"""pub fn {fn}(values: &[i64]) -> Vec<Vec<i64>> {{
    if values.is_empty() {{
        return Vec::new();
    }}
    let mut runs: Vec<Vec<i64>> = Vec::new();
    let mut cur = vec![values[0]];
    for &v in &values[1..] {{
        if v {op} *cur.last().unwrap() {{
            cur.push(v);
        }} else {{
            if cur.len() >= {min_len} {{
                runs.push(cur);
            }}
            cur = vec![v];
        }}
    }}
    if cur.len() >= {min_len} {{
        runs.push(cur);
    }}
    runs
}}"""
        tests = f"""assert_eq!({fn}(&[]), Vec::<Vec<i64>>::new());
let s = {fn}(&[42]);
assert_eq!(s.len(), if 1 >= {min_len} {{ 1 }} else {{ 0 }});
let got = {fn}(&[1, 2, 2, 5, 3, 1, 1, 0]);
for r in &got {{
    assert!(r.len() >= {min_len});
    for w in r.windows(2) {{ assert!(w[1] {op} w[0]); }}
}}"""
        cases.append(_c(fam, i, "train", "iterators", fn, spec, sol, tests))

    # 22. synth_iter_moving_agg (TRAIN)
    fam = "synth_iter_moving_agg"
    configs = [
        ("sliding_window_max", "max"),
        ("sliding_window_min", "min"),
        ("sliding_window_span", "span"),
        ("sliding_window_floor_avg", "avg_floor"),
        ("sliding_window_sat_sum", "sum_sat"),
        ("rolling_peak_readings", "max"),
        ("rolling_trough_readings", "min"),
        ("rolling_amplitude_u64", "span"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "span":
            ret_ty = "Vec<u64>"
            expr = "let mn = w.iter().copied().min().unwrap(); let mx = w.iter().copied().max().unwrap(); mx.abs_diff(mn)"
            desc = "the overflow-free range (`max - min` as `u64` via `abs_diff`)"
        elif mode == "max":
            ret_ty = "Vec<i64>"
            expr = "w.iter().copied().max().unwrap()"
            desc = "the maximum value"
        elif mode == "min":
            ret_ty = "Vec<i64>"
            expr = "w.iter().copied().min().unwrap()"
            desc = "the minimum value"
        elif mode == "avg_floor":
            ret_ty = "Vec<i64>"
            expr = "let sum: i128 = w.iter().map(|&x| x as i128).sum(); sum.div_euclid(w.len() as i128) as i64"
            desc = "the Euclidean floor average (computed in `i128` to avoid overflow)"
        else:
            ret_ty = "Vec<i64>"
            expr = "w.iter().copied().fold(0i64, |acc, x| acc.saturating_add(x))"
            desc = "the saturating sum"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(values: &[i64], window: usize) -> {ret_ty}
```
For each contiguous window of length `window` in `values`, compute {desc}. Return an empty `Vec` if `window == 0` or `window > values.len()`."""
        sol = f"""pub fn {fn}(values: &[i64], window: usize) -> {ret_ty} {{
    if window == 0 || window > values.len() {{
        return Vec::new();
    }}
    values
        .windows(window)
        .map(|w| {{ {expr} }})
        .collect()
}}"""
        tests = f"""assert!({fn}(&[], 2).is_empty());
assert!({fn}(&[1, 2], 0).is_empty());
assert!({fn}(&[1, 2], 3).is_empty());
let got = {fn}(&[-3, 1, 4, -2], 2);
assert_eq!(got.len(), 3);
let big = {fn}(&[i64::MIN, i64::MAX], 2);
assert_eq!(big.len(), 1);"""
        cases.append(_c(fam, i, "train", "iterators", fn, spec, sol, tests))

    # 23. synth_iter_chunk_reduce (TRAIN)
    fam = "synth_iter_chunk_reduce"
    configs = [
        ("chunk_sum_keep_tail", "sum", True),
        ("chunk_sum_drop_tail", "sum", False),
        ("chunk_max_keep_tail", "max", True),
        ("chunk_max_drop_tail", "max", False),
        ("chunk_alt_sum_keep_tail", "alt", True),
        ("chunk_alt_sum_drop_tail", "alt", False),
        ("chunk_prod_sat_keep_tail", "prod", True),
        ("chunk_prod_sat_drop_tail", "prod", False),
    ]
    for i, (fn, mode, keep_tail) in enumerate(configs):
        iter_call = "values.chunks(chunk_size)" if keep_tail else "values.chunks_exact(chunk_size)"
        tail_desc = "including a shorter final chunk if present" if keep_tail else "dropping any trailing elements that do not fill a complete chunk"
        if mode == "sum":
            body = "c.iter().copied().fold(0i64, |a, x| a.saturating_add(x))"
            m_desc = "saturating sum"
        elif mode == "max":
            body = "c.iter().copied().max().unwrap()"
            m_desc = "maximum element"
        elif mode == "alt":
            body = "c.iter().enumerate().fold(0i64, |a, (i, &x)| if i % 2 == 0 { a.saturating_add(x) } else { a.saturating_sub(x) })"
            m_desc = "alternating saturating sum (`c[0] - c[1] + c[2] - ...`)"
        else:
            body = "c.iter().copied().fold(1i64, |a, x| a.saturating_mul(x))"
            m_desc = "saturating product"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(values: &[i64], chunk_size: usize) -> Vec<i64>
```
Split `values` into chunks of length `chunk_size` ({tail_desc}) and reduce each chunk to its {m_desc}.
Return an empty `Vec` if `chunk_size == 0` or `values` is empty."""
        sol = f"""pub fn {fn}(values: &[i64], chunk_size: usize) -> Vec<i64> {{
    if chunk_size == 0 {{
        return Vec::new();
    }}
    {iter_call}.map(|c| {body}).collect()
}}"""
        tests = f"""assert_eq!({fn}(&[], 3), vec![]);
assert_eq!({fn}(&[1, 2, 3], 0), vec![]);
let got = {fn}(&[2, 5, 1, 4, 3], 2);
assert_eq!(got.len(), if {str(keep_tail).lower()} {{ 3 }} else {{ 2 }});
if "{mode}" == "alt" {{ assert_eq!(got[0], -3); assert_eq!(got[1], -3); }}
if "{mode}" == "prod" {{ assert_eq!(got[0], 10); assert_eq!(got[1], 4); }}"""
        cases.append(_c(fam, i, "train", "iterators", fn, spec, sol, tests))

    # 24. synth_iter_prefix_extremes (TRAIN)
    fam = "synth_iter_prefix_extremes"
    configs = [
        ("running_clamped_sum", "clamped_sum"),
        ("running_reset_on_neg", "reset_neg"),
        ("running_prefix_min", "min"),
        ("running_prefix_max", "max"),
        ("running_delta_from_min", "drawup"),
        ("running_drawdown_from_max", "drawdown"),
        ("running_capped_accumulator", "clamped_sum"),
        ("running_positive_streak_sum", "reset_neg"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "clamped_sum":
            sig = f"pub fn {fn}(deltas: &[i64], lo: i64, hi: i64) -> Vec<i64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Compute the running saturating sum of `deltas`, clamping the accumulator to `[lo, hi]` after every step (if `lo > hi`, return an empty `Vec`). Start the accumulator at `0i64.clamp(lo, hi)`."""
            sol = f"""{sig} {{
    if lo > hi {{
        return Vec::new();
    }}
    let mut acc = 0i64.clamp(lo, hi);
    deltas
        .iter()
        .map(|&d| {{
            acc = acc.saturating_add(d).clamp(lo, hi);
            acc
        }})
        .collect()
}}"""
            tests = f"""assert_eq!({fn}(&[], 0, 10), vec![]);
assert_eq!({fn}(&[1, 2], 5, 2), vec![]);
assert_eq!({fn}(&[5, 8, -20, 3], -5, 10), vec![5, 10, -5, -2]);"""
        elif mode == "reset_neg":
            sig = f"pub fn {fn}(values: &[i64]) -> Vec<i64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Compute a running saturating sum over `values`, resetting the accumulator to `0` whenever adding the next value produces a negative sum (`< 0`)."""
            sol = f"""{sig} {{
    let mut acc = 0i64;
    values
        .iter()
        .map(|&v| {{
            let next = acc.saturating_add(v);
            acc = if next < 0 {{ 0 }} else {{ next }};
            acc
        }})
        .collect()
}}"""
            tests = f"""assert_eq!({fn}(&[]), vec![]);
assert_eq!({fn}(&[3, -5, 2, 4, -1, -10, 7]), vec![3, 0, 2, 6, 5, 0, 7]);"""
        elif mode == "min":
            sig = f"pub fn {fn}(values: &[i64]) -> Vec<i64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Return the running prefix minimum at each index of `values`."""
            sol = f"""{sig} {{
    values
        .iter()
        .copied()
        .scan(i64::MAX, |m, v| {{
            *m = (*m).min(v);
            Some(*m)
        }})
        .collect()
}}"""
            tests = f"""assert_eq!({fn}(&[]), vec![]);
assert_eq!({fn}(&[5, 3, 4, -2, -1]), vec![5, 3, 3, -2, -2]);"""
        elif mode == "max":
            sig = f"pub fn {fn}(values: &[i64]) -> Vec<i64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Return the running prefix maximum at each index of `values`."""
            sol = f"""{sig} {{
    values
        .iter()
        .copied()
        .scan(i64::MIN, |m, v| {{
            *m = (*m).max(v);
            Some(*m)
        }})
        .collect()
}}"""
            tests = f"""assert_eq!({fn}(&[]), vec![]);
assert_eq!({fn}(&[-5, -3, -4, 2, 1]), vec![-5, -3, -3, 2, 2]);"""
        elif mode == "drawup":
            sig = f"pub fn {fn}(values: &[i64]) -> Vec<u64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
At each index `i`, return `values[i].abs_diff(min_so_far)` where `min_so_far = min(values[0..=i])` (using `abs_diff` to avoid overflow)."""
            sol = f"""{sig} {{
    let mut mn = i64::MAX;
    values
        .iter()
        .map(|&v| {{
            mn = mn.min(v);
            v.abs_diff(mn)
        }})
        .collect()
}}"""
            tests = f"""assert_eq!({fn}(&[]), vec![]);
assert_eq!({fn}(&[10, 4, 7, 2, 9]), vec![0, 0, 3, 0, 7]);"""
        else:
            sig = f"pub fn {fn}(values: &[i64]) -> Vec<u64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
At each index `i`, return `max_so_far.abs_diff(values[i])` where `max_so_far = max(values[0..=i])` (using `abs_diff` to avoid overflow)."""
            sol = f"""{sig} {{
    let mut mx = i64::MIN;
    values
        .iter()
        .map(|&v| {{
            mx = mx.max(v);
            mx.abs_diff(v)
        }})
        .collect()
}}"""
            tests = f"""assert_eq!({fn}(&[]), vec![]);
assert_eq!({fn}(&[5, 10, 7, 12, 3]), vec![0, 0, 3, 0, 9]);"""
        cases.append(_c(fam, i, "train", "iterators", fn, spec, sol, tests))

    # 25. synth_iter_zip_aligned_ops (TRAIN)
    fam = "synth_iter_zip_aligned_ops"
    configs = [
        ("zip_add_pad_default", "add", "pad"),
        ("zip_sub_pad_default", "sub", "pad"),
        ("zip_max_pad_default", "max", "pad"),
        ("zip_mul_truncate", "mul", "trunc"),
        ("zip_add_truncate", "add", "trunc"),
        ("zip_min_pad_default", "min", "pad"),
        ("zip_sub_truncate", "sub", "trunc"),
        ("zip_max_truncate", "max", "trunc"),
    ]
    for i, (fn, op, align) in enumerate(configs):
        expr = {
            "add": "x.saturating_add(y)",
            "sub": "x.saturating_sub(y)",
            "mul": "x.saturating_mul(y)",
            "max": "x.max(y)",
            "min": "x.min(y)",
        }[op]
        op_name = {"add": "saturating sum", "sub": "saturating difference `a[i] - b[i]`", "mul": "saturating product", "max": "maximum", "min": "minimum"}[op]
        if align == "pad":
            sig = f"pub fn {fn}(a: &[i64], b: &[i64], pad: i64) -> Vec<i64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Elementwise combine `a` and `b` using {op_name}, padding whichever slice is shorter with `pad` up to `a.len().max(b.len())`."""
            sol = f"""{sig} {{
    let len = a.len().max(b.len());
    (0..len)
        .map(|i| {{
            let x = a.get(i).copied().unwrap_or(pad);
            let y = b.get(i).copied().unwrap_or(pad);
            {expr}
        }})
        .collect()
}}"""
            tests = f"""assert_eq!({fn}(&[], &[], 7), vec![]);
let got = {fn}(&[1, 5], &[2, 3, 9], 0);
assert_eq!(got.len(), 3);"""
        else:
            sig = f"pub fn {fn}(a: &[i64], b: &[i64]) -> Vec<i64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Elementwise combine `a` and `b` using {op_name}, stopping at the length of the shorter slice."""
            sol = f"""{sig} {{
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {expr})
        .collect()
}}"""
            tests = f"""assert_eq!({fn}(&[], &[1, 2]), vec![]);
let got = {fn}(&[2, 5, 9], &[3, 1]);
assert_eq!(got.len(), 2);"""
        cases.append(_c(fam, i, "train", "iterators", fn, spec, sol, tests))

    # 26. synth_iter_local_extrema_idx (TRAIN)
    fam = "synth_iter_local_extrema_idx"
    configs = [
        ("strict_interior_peaks", "max", False),
        ("strict_interior_valleys", "min", False),
        ("strict_peaks_with_edges", "max", True),
        ("strict_valleys_with_edges", "min", True),
        ("find_local_high_indices", "max", False),
        ("find_local_low_indices", "min", False),
        ("locate_boundary_peaks", "max", True),
        ("locate_boundary_valleys", "min", True),
    ]
    for i, (fn, kind, include_edges) in enumerate(configs):
        cmp_op = ">" if kind == "max" else "<"
        word = "maxima" if kind == "max" else "minima"
        edge_desc = "Include index `0` if `values[0]` is strictly greater/less than `values[1]` (or if `values.len() == 1`), and include the last index symmetrically." if include_edges else "Consider only interior indices `1..values.len() - 1` (so slices with `< 3` elements return empty)."
        if include_edges:
            sol = f"""pub fn {fn}(values: &[i64]) -> Vec<usize> {{
    let n = values.len();
    if n == 0 {{
        return Vec::new();
    }}
    if n == 1 {{
        return vec![0];
    }}
    let mut out = Vec::new();
    if values[0] {cmp_op} values[1] {{
        out.push(0);
    }}
    for i in 1..n - 1 {{
        if values[i] {cmp_op} values[i - 1] && values[i] {cmp_op} values[i + 1] {{
            out.push(i);
        }}
    }}
    if values[n - 1] {cmp_op} values[n - 2] {{
        out.push(n - 1);
    }}
    out
}}"""
        else:
            sol = f"""pub fn {fn}(values: &[i64]) -> Vec<usize> {{
    if values.len() < 3 {{
        return Vec::new();
    }}
    values
        .windows(3)
        .enumerate()
        .filter_map(|(i, w)| {{
            if w[1] {cmp_op} w[0] && w[1] {cmp_op} w[2] {{
                Some(i + 1)
            }} else {{
                None
            }}
        }})
        .collect()
}}"""
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(values: &[i64]) -> Vec<usize>
```
Return sorted indices of all strict local {word} in `values`. {edge_desc}"""
        tests = f"""assert_eq!({fn}(&[]), vec![]);
assert_eq!({fn}(&[9]), if {str(include_edges).lower()} {{ vec![0] }} else {{ vec![] }});
let got = {fn}(&[5, 2, 7, 7, 3, 9]);
if "{kind}" == "max" {{
    assert_eq!(got, if {str(include_edges).lower()} {{ vec![0, 5] }} else {{ vec![] }});
}} else {{
    assert_eq!(got, vec![1, 4]);
}}"""
        cases.append(_c(fam, i, "train", "iterators", fn, spec, sol, tests))

    # 27. synth_iter_rle_compress_slice (TRAIN)
    fam = "synth_iter_rle_compress_slice"
    configs = [
        ("compress_i64_runs", "i64", 0),
        ("compress_i64_runs_capped3", "i64", 3),
        ("compress_i64_runs_capped4", "i64", 4),
        ("compress_char_runs", "char", 0),
        ("compress_char_runs_capped2", "char", 2),
        ("compress_char_runs_capped5", "char", 5),
        ("encode_byte_streaks", "u8", 0),
        ("encode_byte_streaks_cap3", "u8", 3),
    ]
    for i, (fn, ty, cap) in enumerate(configs):
        if ty == "char":
            sig = f"pub fn {fn}(s: &str) -> Vec<(char, usize)>"
            iter_src = "s.chars()"
            in_desc = "Unicode characters of `s`"
        else:
            sig = f"pub fn {fn}(values: &[{ty}]) -> Vec<({ty}, usize)>"
            iter_src = "values.iter().copied()"
            in_desc = f"elements of `values`"
        cap_cond = f" && last.1 < {cap}" if cap > 0 else ""
        cap_desc = f" Split any contiguous run longer than `{cap}` into consecutive chunks of at most `{cap}`." if cap > 0 else ""
        spec = f"""Implement `{fn}`:
```rust
{sig}
```
Group consecutive identical {in_desc} into `(value, count)` run-length pairs.{cap_desc} Return an empty `Vec` on empty input."""
        sol = f"""{sig} {{
    let mut out: Vec<({ty}, usize)> = Vec::new();
    for item in {iter_src} {{
        if let Some(last) = out.last_mut() {{
            if last.0 == item{cap_cond} {{
                last.1 += 1;
                continue;
            }}
        }}
        out.push((item, 1));
    }}
    out
}}"""
        if ty == "char":
            tests = f"""assert_eq!({fn}(""), vec![]);
let got = {fn}("éééé🦀");
let exp = if {cap} == 2 {{ vec![('é', 2), ('é', 2), ('🦀', 1)] }} else {{ vec![('é', 4), ('🦀', 1)] }};
assert_eq!(got, exp);"""
        else:
            tests = f"""assert_eq!({fn}(&[]), vec![]);
let got = {fn}(&[1, 1, 1, 1, 2]);
let exp = match {cap} {{
    3 => vec![(1, 3), (1, 1), (2, 1)],
    4 => vec![(1, 4), (2, 1)],
    _ => vec![(1, 4), (2, 1)],
}};
assert_eq!(got, exp);"""
        cases.append(_c(fam, i, "train", "iterators", fn, spec, sol, tests))

    # 28. synth_iter_interleave_k (TRAIN)
    fam = "synth_iter_interleave_k"
    configs = [
        ("interleave_round_robin_1", 1, False),
        ("interleave_stride_2", 2, False),
        ("interleave_stride_3", 3, False),
        ("interleave_reverse_order_1", 1, True),
        ("interleave_reverse_stride_2", 2, True),
        ("weave_streams_unit", 1, False),
        ("weave_streams_pair", 2, False),
        ("weave_streams_triple", 3, False),
    ]
    for i, (fn, stride, rev_order) in enumerate(configs):
        ord_desc = "visiting the input sequences from last to first on each round" if rev_order else "visiting the input sequences from first to last on each round"
        src_init = "let mut iters: Vec<_> = lists.iter().rev().map(|v| v.iter().copied()).collect();" if rev_order else "let mut iters: Vec<_> = lists.iter().map(|v| v.iter().copied()).collect();"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(lists: &[Vec<i64>]) -> Vec<i64>
```
Interleave all sequences in `lists` by taking up to `{stride}` element(s) per sequence in round-robin passes ({ord_desc}) until all sequences are exhausted. Handle empty outer slices and empty inner sequences gracefully."""
        sol = f"""pub fn {fn}(lists: &[Vec<i64>]) -> Vec<i64> {{
    {src_init}
    let mut out = Vec::new();
    loop {{
        let mut progressed = false;
        for it in &mut iters {{
            for _ in 0..{stride} {{
                if let Some(v) = it.next() {{
                    out.push(v);
                    progressed = true;
                }} else {{
                    break;
                }}
            }}
        }}
        if !progressed {{
            break;
        }}
    }}
    out
}}"""
        tests = f"""assert_eq!({fn}(&[]), vec![]);
assert_eq!({fn}(&[vec![], vec![]]), vec![]);
let inp = vec![vec![1, 2, 3], vec![], vec![10, 20]];
let got = {fn}(&inp);
assert_eq!(got.len(), 5);
if {stride} == 1 && !{str(rev_order).lower()} {{
    assert_eq!(got, vec![1, 10, 2, 20, 3]);
}} else if {stride} == 1 && {str(rev_order).lower()} {{
    assert_eq!(got, vec![10, 1, 20, 2, 3]);
}}"""
        cases.append(_c(fam, i, "train", "iterators", fn, spec, sol, tests))

    # 29. synth_iter_longest_plateau (VAL)
    fam = "synth_iter_longest_plateau"
    configs = [
        ("longest_equal_span", "eq", True),
        ("longest_equal_span_last", "eq", False),
        ("longest_bounded_step_span", "step", True),
        ("longest_bounded_step_last", "step", False),
        ("longest_stable_band_first", "band", True),
        ("longest_stable_band_last", "band", False),
        ("find_earliest_plateau", "eq", True),
        ("find_latest_smooth_run", "step", False),
    ]
    for i, (fn, mode, earliest) in enumerate(configs):
        tie_op = ">" if earliest else ">="
        tie_desc = "earliest start index" if earliest else "latest start index"
        if mode == "eq":
            sig = f"pub fn {fn}(values: &[i64]) -> Option<(usize, usize)>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Return `Some((start_index, length))` for the longest contiguous run of equal values in `values`, breaking length ties by {tie_desc}. Return `None` for an empty slice."""
            sol = f"""{sig} {{
    if values.is_empty() {{
        return None;
    }}
    let mut best = (0usize, 1usize);
    let mut cur_start = 0usize;
    let mut cur_len = 1usize;
    for i in 1..values.len() {{
        if values[i] == values[i - 1] {{
            cur_len += 1;
        }} else {{
            cur_start = i;
            cur_len = 1;
        }}
        if cur_len {tie_op} best.1 {{
            best = (cur_start, cur_len);
        }}
    }}
    Some(best)
}}"""
            tests = f"""assert_eq!({fn}(&[]), None);
assert_eq!({fn}(&[5]), Some((0, 1)));
assert_eq!({fn}(&[1, 1, 2, 3, 3]), if {str(earliest).lower()} {{ Some((0, 2)) }} else {{ Some((3, 2)) }});"""
        elif mode == "step":
            sig = f"pub fn {fn}(values: &[i64], max_step: u64) -> Option<(usize, usize)>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Return `Some((start_index, length))` for the longest contiguous subarray where every adjacent pair satisfies `values[i].abs_diff(values[i - 1]) <= max_step`, breaking length ties by {tie_desc}. Return `None` for an empty slice."""
            sol = f"""{sig} {{
    if values.is_empty() {{
        return None;
    }}
    let mut best = (0usize, 1usize);
    let mut cur_start = 0usize;
    let mut cur_len = 1usize;
    for i in 1..values.len() {{
        if values[i].abs_diff(values[i - 1]) <= max_step {{
            cur_len += 1;
        }} else {{
            cur_start = i;
            cur_len = 1;
        }}
        if cur_len {tie_op} best.1 {{
            best = (cur_start, cur_len);
        }}
    }}
    Some(best)
}}"""
            tests = f"""assert_eq!({fn}(&[], 2), None);
assert_eq!({fn}(&[i64::MIN], 0), Some((0, 1)));
assert_eq!({fn}(&[1, 2, 10, 11], 1), if {str(earliest).lower()} {{ Some((0, 2)) }} else {{ Some((2, 2)) }});"""
        else:
            sig = f"pub fn {fn}(values: &[i64], max_spread: u64) -> Option<(usize, usize)>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Return `Some((start_index, length))` for the longest contiguous subarray whose overall spread `max - min <= max_spread` (computed with `abs_diff`), breaking length ties by {tie_desc}. Return `None` for an empty slice."""
            sol = f"""{sig} {{
    if values.is_empty() {{
        return None;
    }}
    let mut best = (0usize, 1usize);
    for s in 0..values.len() {{
        let mut mn = values[s];
        let mut mx = values[s];
        for e in s..values.len() {{
            mn = mn.min(values[e]);
            mx = mx.max(values[e]);
            if mx.abs_diff(mn) > max_spread {{
                break;
            }}
            let len = e - s + 1;
            if len {tie_op} best.1 {{
                best = (s, len);
            }}
        }}
    }}
    Some(best)
}}"""
            tests = f"""assert_eq!({fn}(&[], 2), None);
assert_eq!({fn}(&[5, 6, 10, 11], 1), if {str(earliest).lower()} {{ Some((0, 2)) }} else {{ Some((2, 2)) }});"""
        cases.append(_c(fam, i, "val", "iterators", fn, spec, sol, tests))

    # =========================================================================
    # GROUP D: INTEGER / CHECKED ARITHMETIC / INTERVALS / BITS (9 families: 8 train, 1 val)
    # =========================================================================

    # 30. synth_num_checked_dot_product (TRAIN)
    fam = "synth_num_checked_dot_product"
    configs = [
        ("checked_dot_i64", "dot"),
        ("checked_weighted_sum", "dot"),
        ("checked_sum_of_squares", "sq"),
        ("checked_l1_distance_i64", "l1"),
        ("checked_scaled_sum", "scale"),
        ("checked_inner_product", "dot"),
        ("checked_squared_diff_sum", "sqdiff"),
        ("checked_affine_accumulate", "scale"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "dot":
            sig = f"pub fn {fn}(a: &[i64], b: &[i64]) -> Option<i64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Compute the exact dot product `sum(a[i] * b[i])` using checked arithmetic. Return `None` if `a.len() != b.len()` or if any multiplication or addition overflows `i64`. Return `Some(0)` for two empty slices."""
            sol = f"""{sig} {{
    if a.len() != b.len() {{
        return None;
    }}
    let mut acc = 0i64;
    for (&x, &y) in a.iter().zip(b.iter()) {{
        let prod = x.checked_mul(y)?;
        acc = acc.checked_add(prod)?;
    }}
    Some(acc)
}}"""
            tests = f"""assert_eq!({fn}(&[], &[]), Some(0));
assert_eq!({fn}(&[1], &[1, 2]), None);
assert_eq!({fn}(&[2, -3], &[4, 5]), Some(-7));
assert_eq!({fn}(&[i64::MIN], &[-1]), None);
assert_eq!({fn}(&[i64::MAX, 1], &[1, 1]), None);"""
        elif mode == "sq":
            sig = f"pub fn {fn}(values: &[i64]) -> Option<i64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Compute the checked sum of squares `sum(v * v)` in `i64`, returning `None` on overflow and `Some(0)` on empty input."""
            sol = f"""{sig} {{
    let mut acc = 0i64;
    for &v in values {{
        let sq = v.checked_mul(v)?;
        acc = acc.checked_add(sq)?;
    }}
    Some(acc)
}}"""
            tests = f"""assert_eq!({fn}(&[]), Some(0));
assert_eq!({fn}(&[-3, 4]), Some(25));
assert_eq!({fn}(&[i64::MAX]), None);"""
        elif mode == "l1":
            sig = f"pub fn {fn}(a: &[i64], b: &[i64]) -> Option<u64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Compute the checked L1 distance `sum(a[i].abs_diff(b[i]))` in `u64`, returning `None` if lengths differ or if the sum overflows `u64`."""
            sol = f"""{sig} {{
    if a.len() != b.len() {{
        return None;
    }}
    let mut acc = 0u64;
    for (&x, &y) in a.iter().zip(b.iter()) {{
        acc = acc.checked_add(x.abs_diff(y))?;
    }}
    Some(acc)
}}"""
            tests = f"""assert_eq!({fn}(&[], &[]), Some(0));
assert_eq!({fn}(&[1], &[]), None);
assert_eq!({fn}(&[i64::MIN], &[i64::MAX]), Some(u64::MAX));
assert_eq!({fn}(&[i64::MIN, 0], &[i64::MAX, 1]), None);"""
        elif mode == "sqdiff":
            sig = f"pub fn {fn}(a: &[i64], b: &[i64]) -> Option<u64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Compute `sum((a[i].abs_diff(b[i]))^2)` using checked `u64` arithmetic, returning `None` if lengths differ or any operation overflows."""
            sol = f"""{sig} {{
    if a.len() != b.len() {{
        return None;
    }}
    let mut acc = 0u64;
    for (&x, &y) in a.iter().zip(b.iter()) {{
        let d = x.abs_diff(y);
        let sq = d.checked_mul(d)?;
        acc = acc.checked_add(sq)?;
    }}
    Some(acc)
}}"""
            tests = f"""assert_eq!({fn}(&[], &[]), Some(0));
assert_eq!({fn}(&[1, -2], &[4, 2]), Some(25));
assert_eq!({fn}(&[i64::MIN], &[i64::MAX]), None);"""
        else:
            sig = f"pub fn {fn}(values: &[i64], factor: i64, bias: i64) -> Option<i64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Compute `bias + sum(v * factor)` using checked `i64` arithmetic at every step, returning `None` on any overflow."""
            sol = f"""{sig} {{
    let mut acc = bias;
    for &v in values {{
        let term = v.checked_mul(factor)?;
        acc = acc.checked_add(term)?;
    }}
    Some(acc)
}}"""
            tests = f"""assert_eq!({fn}(&[], 5, 10), Some(10));
assert_eq!({fn}(&[2, -3], 4, 1), Some(-3));
assert_eq!({fn}(&[i64::MIN], -1, 0), None);"""
        cases.append(_c(fam, i, "train", "arithmetic_intervals", fn, spec, sol, tests))

    # 31. synth_num_merge_intervals (TRAIN)
    fam = "synth_num_merge_intervals"
    configs = [
        ("merge_closed_touching", "closed_touch", True),
        ("merge_closed_adjacent_int", "closed_adj", True),
        ("merge_half_open_spans", "half_open", False),
        ("coalesce_overlapping_ranges", "closed_touch", False),
        ("coalesce_integer_segments", "closed_adj", False),
        ("merge_normalized_closed", "closed_touch", True),
        ("merge_strict_half_open", "half_open", False),
        ("unite_contiguous_int_spans", "closed_adj", True),
    ]
    for i, (fn, kind, norm_inv) in enumerate(configs):
        if kind == "half_open":
            spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(spans: &[(i64, i64)]) -> Vec<(i64, i64)>
```
Merge overlapping or adjacent half-open intervals `[start, end)`. Ignore empty/inverted intervals where `start >= end`. Return canonical sorted disjoint spans."""
            sol = f"""pub fn {fn}(spans: &[(i64, i64)]) -> Vec<(i64, i64)> {{
    let mut clean: Vec<(i64, i64)> = spans.iter().copied().filter(|&(s, e)| s < e).collect();
    clean.sort();
    let mut out: Vec<(i64, i64)> = Vec::new();
    for (s, e) in clean {{
        if let Some(last) = out.last_mut() {{
            if s <= last.1 {{
                last.1 = last.1.max(e);
                continue;
            }}
        }}
        out.push((s, e));
    }}
    out
}}"""
            tests = f"""assert_eq!({fn}(&[]), vec![]);
assert_eq!({fn}(&[(5, 5), (4, 2)]), vec![]);
assert_eq!({fn}(&[(5, 8), (1, 3), (3, 5), (10, 12)]), vec![(1, 8), (10, 12)]);"""
        else:
            norm_line = "let mut clean: Vec<(i64, i64)> = spans.iter().map(|&(a, b)| if a <= b { (a, b) } else { (b, a) }).collect();" if norm_inv else "let mut clean: Vec<(i64, i64)> = spans.iter().copied().filter(|&(a, b)| a <= b).collect();"
            inv_desc = "Normalize any inverted interval `(a, b)` with `a > b` to `(b, a)`." if norm_inv else "Ignore any inverted interval with `a > b`."
            if kind == "closed_adj":
                cond = "last.1.checked_add(1).map_or(true, |adj| s <= adj)"
                m_desc = "overlapping or integer-adjacent (`next.0 <= cur.1 + 1`, avoiding `i64::MAX + 1` overflow)"
            else:
                cond = "s <= last.1"
                m_desc = "overlapping or endpoint-touching (`next.0 <= cur.1`)"
            spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(spans: &[(i64, i64)]) -> Vec<(i64, i64)>
```
Merge closed integer intervals `[start, end]` that are {m_desc}. {inv_desc} Return canonical sorted disjoint intervals."""
            sol = f"""pub fn {fn}(spans: &[(i64, i64)]) -> Vec<(i64, i64)> {{
    {norm_line}
    clean.sort();
    let mut out: Vec<(i64, i64)> = Vec::new();
    for (s, e) in clean {{
        if let Some(last) = out.last_mut() {{
            if {cond} {{
                last.1 = last.1.max(e);
                continue;
            }}
        }}
        out.push((s, e));
    }}
    out
}}"""
            tests = f"""assert_eq!({fn}(&[]), vec![]);
let got = {fn}(&[(5, 7), (1, 3), (4, 4), (3, 3), (10, i64::MAX)]);
if "{kind}" == "closed_adj" {{
    assert_eq!(got, vec![(1, 7), (10, i64::MAX)]);
}} else {{
    assert_eq!(got, vec![(1, 3), (4, 4), (5, 7), (10, i64::MAX)]);
}}"""
        cases.append(_c(fam, i, "train", "arithmetic_intervals", fn, spec, sol, tests))

    # 32. synth_num_interval_gaps (TRAIN)
    fam = "synth_num_interval_gaps"
    configs = [
        ("find_uncovered_half_open_gaps", "half_open"),
        ("find_uncovered_closed_gaps", "closed"),
        ("missing_schedule_slots", "half_open"),
        ("uncovered_integer_ranges", "closed"),
        ("compute_free_windows", "half_open"),
        ("extract_integer_holes", "closed"),
        ("list_idle_time_spans", "half_open"),
        ("detect_missing_id_spans", "closed"),
    ]
    for i, (fn, kind) in enumerate(configs):
        if kind == "half_open":
            spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(bounds: (i64, i64), covered: &[(i64, i64)]) -> Vec<(i64, i64)>
```
Given a half-open bounding interval `[lo, hi)` and unsorted/overlapping half-open covered spans, return sorted disjoint uncovered gaps within `[lo, hi)`. Ignore empty/inverted covered spans; return empty if `lo >= hi`."""
            sol = f"""pub fn {fn}(bounds: (i64, i64), covered: &[(i64, i64)]) -> Vec<(i64, i64)> {{
    let (lo, hi) = bounds;
    if lo >= hi {{
        return Vec::new();
    }}
    let mut clipped: Vec<(i64, i64)> = covered
        .iter()
        .filter_map(|&(s, e)| {{
            if s >= e {{
                return None;
            }}
            let cs = s.max(lo);
            let ce = e.min(hi);
            if cs < ce {{ Some((cs, ce)) }} else {{ None }}
        }})
        .collect();
    clipped.sort();
    let mut gaps = Vec::new();
    let mut cursor = lo;
    for (s, e) in clipped {{
        if s > cursor {{
            gaps.push((cursor, s));
        }}
        if e > cursor {{
            cursor = e;
        }}
    }}
    if cursor < hi {{
        gaps.push((cursor, hi));
    }}
    gaps
}}"""
            tests = f"""assert_eq!({fn}((10, 10), &[]), vec![]);
assert_eq!({fn}((0, 10), &[]), vec![(0, 10)]);
assert_eq!({fn}((0, 10), &[(-5, 2), (4, 6), (5, 8), (12, 20)]), vec![(2, 4), (8, 10)]);"""
        else:
            spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(bounds: (i64, i64), covered: &[(i64, i64)]) -> Vec<(i64, i64)>
```
Given a closed bounding integer range `[lo, hi]` and unsorted/overlapping closed covered ranges, return sorted disjoint uncovered closed integer ranges within `[lo, hi]`. Ignore inverted covered intervals (`s > e`); handle `i64::MIN`/`i64::MAX` without overflow."""
            sol = f"""pub fn {fn}(bounds: (i64, i64), covered: &[(i64, i64)]) -> Vec<(i64, i64)> {{
    let (lo, hi) = bounds;
    if lo > hi {{
        return Vec::new();
    }}
    let mut clipped: Vec<(i64, i64)> = covered
        .iter()
        .filter_map(|&(s, e)| {{
            if s > e || e < lo || s > hi {{
                return None;
            }}
            Some((s.max(lo), e.min(hi)))
        }})
        .collect();
    clipped.sort();
    let mut gaps = Vec::new();
    let mut cursor = lo;
    let mut done = false;
    for (s, e) in clipped {{
        if done {{
            break;
        }}
        if s > cursor {{
            gaps.push((cursor, s - 1));
        }}
        if e >= cursor {{
            match e.checked_add(1) {{
                Some(next) => cursor = next,
                None => done = true,
            }}
        }}
    }}
    if !done && cursor <= hi {{
        gaps.push((cursor, hi));
    }}
    gaps
}}"""
            tests = f"""assert_eq!({fn}((5, 2), &[]), vec![]);
assert_eq!({fn}((1, 10), &[(2, 4), (3, 5), (8, 8)]), vec![(1, 1), (6, 7), (9, 10)]);
assert_eq!({fn}((i64::MAX - 2, i64::MAX), &[(i64::MAX - 1, i64::MAX)]), vec![(i64::MAX - 2, i64::MAX - 2)]);"""
        cases.append(_c(fam, i, "train", "arithmetic_intervals", fn, spec, sol, tests))

    # 33. synth_num_saturating_poly (TRAIN)
    fam = "synth_num_saturating_poly"
    configs = [
        ("eval_poly_checked_desc", "checked", True),
        ("eval_poly_checked_asc", "checked", False),
        ("eval_poly_sat_desc", "sat", True),
        ("eval_poly_sat_asc", "sat", False),
        ("horner_checked_high_first", "checked", True),
        ("horner_checked_const_first", "checked", False),
        ("horner_sat_high_first", "sat", True),
        ("horner_sat_const_first", "sat", False),
    ]
    for i, (fn, mode, desc) in enumerate(configs):
        ord_desc = "highest-degree coefficient first (`coeffs[0]*x^(n-1) + ... + coeffs[n-1]`)" if desc else "constant term first (`coeffs[0] + coeffs[1]*x + ... + coeffs[n-1]*x^(n-1)`)"
        it_expr = "coeffs.iter()" if desc else "coeffs.iter().rev()"
        if mode == "checked":
            sig = f"pub fn {fn}(coeffs: &[i64], x: i64) -> Option<i64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Evaluate the polynomial defined by `coeffs` in {ord_desc} order at `x` using Horner's method with checked `i64` arithmetic. Return `Some(0)` if `coeffs` is empty, and `None` on overflow."""
            sol = f"""{sig} {{
    let mut acc = 0i64;
    for &c in {it_expr} {{
        acc = acc.checked_mul(x)?.checked_add(c)?;
    }}
    Some(acc)
}}"""
            tests = f"""assert_eq!({fn}(&[], 5), Some(0));
if {str(desc).lower()} {{
    assert_eq!({fn}(&[2, -3, 1], 3), Some(10));
}} else {{
    assert_eq!({fn}(&[1, -3, 2], 3), Some(10));
}}
assert_eq!({fn}(&[i64::MAX, 1], 2), None);"""
        else:
            sig = f"pub fn {fn}(coeffs: &[i64], x: i64) -> i64"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Evaluate the polynomial defined by `coeffs` in {ord_desc} order at `x` using Horner's method with saturating `i64` arithmetic. Return `0` if `coeffs` is empty."""
            sol = f"""{sig} {{
    let mut acc = 0i64;
    for &c in {it_expr} {{
        acc = acc.saturating_mul(x).saturating_add(c);
    }}
    acc
}}"""
            tests = f"""assert_eq!({fn}(&[], 5), 0);
if {str(desc).lower()} {{
    assert_eq!({fn}(&[2, -3, 1], -2), 15);
    assert_eq!({fn}(&[i64::MAX, 1], 2), i64::MAX);
}} else {{
    assert_eq!({fn}(&[1, -3, 2], -2), 15);
    assert_eq!({fn}(&[1, i64::MAX], 2), i64::MAX);
}}"""
        cases.append(_c(fam, i, "train", "arithmetic_intervals", fn, spec, sol, tests))

    # 34. synth_num_euclid_div_mod (TRAIN)
    fam = "synth_num_euclid_div_mod"
    configs = [
        ("shortest_ring_delta", "delta", 360),
        ("shortest_clock_minute_delta", "delta", 60),
        ("shortest_compass_delta", "delta", 360),
        ("shortest_modulo_delta_generic", "delta_param", 0),
        ("normalize_ring_positions", "norm", 360),
        ("normalize_clock_minutes", "norm", 1440),
        ("advance_cyclic_index", "advance", 0),
        ("wrap_signed_offset", "advance", 0),
    ]
    for i, (fn, mode, fixed_m) in enumerate(configs):
        if mode == "delta":
            sig = f"pub fn {fn}(from: i64, to: i64) -> i64"
            half = fixed_m // 2
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Given two signed positions on a ring of size `{fixed_m}`, return the shortest signed delta `d` in `(-{half}, {half}]` such that `(from + d) ≡ to (mod {fixed_m})`. On an exact half-turn tie, prefer `+{half}`."""
            sol = f"""{sig} {{
    let m = {fixed_m}i64;
    let a = from.rem_euclid(m);
    let b = to.rem_euclid(m);
    let diff = (b - a).rem_euclid(m);
    if diff > m / 2 {{ diff - m }} else {{ diff }}
}}"""
            tests = f"""assert_eq!({fn}(0, 0), 0);
assert_eq!({fn}(-{fixed_m} + 1, {fixed_m} - 1), -2);
assert_eq!({fn}(0, {half}), {half});
assert_eq!({fn}(1, {fixed_m} - 1), -2);"""
        elif mode == "delta_param":
            sig = f"pub fn {fn}(from: i64, to: i64, modulus: i64) -> Option<i64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Return `None` if `modulus <= 0`. Otherwise return the shortest signed delta `d` such that `(from + d) ≡ to (mod modulus)`, breaking exact half-turn ties in favor of the positive direction (`+modulus / 2`)."""
            sol = f"""{sig} {{
    if modulus <= 0 {{
        return None;
    }}
    let a = from.rem_euclid(modulus);
    let b = to.rem_euclid(modulus);
    let diff = (b - a).rem_euclid(modulus);
    if diff > modulus / 2 {{ Some(diff - modulus) }} else {{ Some(diff) }}
}}"""
            tests = f"""assert_eq!({fn}(0, 5, 0), None);
assert_eq!({fn}(0, 5, -10), None);
assert_eq!({fn}(1, 9, 10), Some(-2));
assert_eq!({fn}(0, 5, 10), Some(5));"""
        elif mode == "norm":
            sig = f"pub fn {fn}(values: &[i64]) -> Vec<i64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Normalize every signed value in `values` into `[0, {fixed_m})` using Euclidean remainder (`rem_euclid`)."""
            sol = f"""{sig} {{
    values.iter().map(|&v| v.rem_euclid({fixed_m})).collect()
}}"""
            tests = f"""assert_eq!({fn}(&[]), vec![]);
assert_eq!({fn}(&[-1, 0, {fixed_m}, -{fixed_m}]), vec![{fixed_m - 1}, 0, 0, 0]);"""
        else:
            sig = f"pub fn {fn}(len: usize, start: usize, delta: i64) -> Option<usize>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Advance index `start` by signed `delta` on a circular buffer of length `len`, wrapping cleanly for negative and large deltas without overflow. Return `None` if `len == 0`."""
            sol = f"""{sig} {{
    if len == 0 {{
        return None;
    }}
    let m = len as i128;
    let pos = ((start % len) as i128 + delta as i128).rem_euclid(m);
    Some(pos as usize)
}}"""
            tests = f"""assert_eq!({fn}(0, 0, 5), None);
assert_eq!({fn}(5, 1, -3), Some(3));
assert_eq!({fn}(4, 2, i64::MIN), Some(2));"""
        cases.append(_c(fam, i, "train", "arithmetic_intervals", fn, spec, sol, tests))

    # 35. synth_num_bit_run_stats (TRAIN)
    fam = "synth_num_bit_run_stats"
    configs = [
        ("longest_one_bit_run", "ones_run"),
        ("longest_zero_bit_run_u64", "zeros_run"),
        ("count_bit_transitions", "transitions"),
        ("extract_bitfield_safe", "field"),
        ("max_contiguous_set_bits", "ones_run"),
        ("max_contiguous_clear_bits", "zeros_run"),
        ("count_adjacent_bit_flips", "transitions"),
        ("slice_u64_bits_checked", "field"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "ones_run":
            sig = f"pub fn {fn}(x: u64) -> u32"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Return the length of the longest run of consecutive `1` bits in the 64-bit representation of `x`."""
            sol = f"""{sig} {{
    let mut best = 0u32;
    let mut cur = 0u32;
    for i in 0..64 {{
        if (x >> i) & 1 == 1 {{
            cur += 1;
            best = best.max(cur);
        }} else {{
            cur = 0;
        }}
    }}
    best
}}"""
            tests = f"""assert_eq!({fn}(0), 0);
assert_eq!({fn}(u64::MAX), 64);
assert_eq!({fn}(0b11011101), 3);"""
        elif mode == "zeros_run":
            sig = f"pub fn {fn}(x: u64) -> u32"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Return the length of the longest run of consecutive `0` bits in the full 64-bit representation of `x`."""
            sol = f"""{sig} {{
    let mut best = 0u32;
    let mut cur = 0u32;
    for i in 0..64 {{
        if (x >> i) & 1 == 0 {{
            cur += 1;
            best = best.max(cur);
        }} else {{
            cur = 0;
        }}
    }}
    best
}}"""
            tests = f"""assert_eq!({fn}(0), 64);
assert_eq!({fn}(u64::MAX), 0);
assert_eq!({fn}(u64::MAX ^ 0b11100), 3);"""
        elif mode == "transitions":
            sig = f"pub fn {fn}(x: u64) -> u32"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Count the number of adjacent bit positions `(i, i + 1)` for `0 <= i < 63` in `x` where bit `i` differs from bit `i + 1`."""
            sol = f"""{sig} {{
    let diff = (x ^ (x >> 1)) & ((1u64 << 63) - 1);
    diff.count_ones()
}}"""
            tests = f"""assert_eq!({fn}(0), 0);
assert_eq!({fn}(u64::MAX), 0);
assert_eq!({fn}(0x5555_5555_5555_5555), 63);
assert_eq!({fn}(1), 1);"""
        else:
            sig = f"pub fn {fn}(x: u64, offset: u32, width: u32) -> Option<u64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Extract `width` bits starting at bit index `offset` (0 = LSB) from `x` without shift-overflow panics. Return `None` if `offset > 64` or `offset.saturating_add(width) > 64`. If `width == 0` and `offset <= 64`, return `Some(0)`."""
            sol = f"""{sig} {{
    if offset > 64 || offset.checked_add(width)? > 64 {{
        return None;
    }}
    if width == 0 {{
        return Some(0);
    }}
    let shifted = x >> offset;
    if width == 64 {{
        Some(shifted)
    }} else {{
        Some(shifted & ((1u64 << width) - 1))
    }}
}}"""
            tests = f"""assert_eq!({fn}(u64::MAX, 0, 64), Some(u64::MAX));
assert_eq!({fn}(0xABCD, 4, 8), Some(0xBC));
assert_eq!({fn}(0xABCD, 64, 0), Some(0));
assert_eq!({fn}(0xABCD, 60, 5), None);"""
        cases.append(_c(fam, i, "train", "arithmetic_intervals", fn, spec, sol, tests))

    # 36. synth_num_checked_factorial_comb (TRAIN)
    fam = "synth_num_checked_factorial_comb"
    configs = [
        ("checked_binomial_u64", "comb"),
        ("checked_choose_u64", "comb"),
        ("checked_falling_perm_u64", "perm"),
        ("checked_arrangements_u64", "perm"),
        ("checked_pow_mod_u64", "powmod"),
        ("checked_modular_exp", "powmod"),
        ("checked_gcd_slice", "gcd"),
        ("checked_lcm_slice", "lcm"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "comb":
            sig = f"pub fn {fn}(n: u64, k: u64) -> Option<u64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Compute the binomial coefficient `C(n, k)` returning `Some(0)` if `k > n`, and `None` only if the exact mathematical result exceeds `u64::MAX` (reduce by `gcd` before multiplying so intermediate values do not overflow unnecessarily)."""
            sol = f"""fn gcd_u64(mut a: u64, mut b: u64) -> u64 {{
    while b != 0 {{
        let r = a % b;
        a = b;
        b = r;
    }}
    a
}}

{sig} {{
    if k > n {{
        return Some(0);
    }}
    let k = k.min(n - k);
    let mut acc: u64 = 1;
    for i in 1..=k {{
        let mut num = n - k + i;
        let mut den = i;
        let g1 = gcd_u64(num, den);
        num /= g1;
        den /= g1;
        let g2 = gcd_u64(acc, den);
        acc /= g2;
        den /= g2;
        acc = acc.checked_mul(num)? / den;
    }}
    Some(acc)
}}"""
            tests = f"""assert_eq!({fn}(5, 6), Some(0));
assert_eq!({fn}(0, 0), Some(1));
assert_eq!({fn}(60, 30), Some(118_264_581_564_861_424));
assert_eq!({fn}(100, 50), None);"""
        elif mode == "perm":
            sig = f"pub fn {fn}(n: u64, k: u64) -> Option<u64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Compute the falling factorial `P(n, k) = n * (n-1) * ... * (n-k+1)` using checked `u64` arithmetic. Return `Some(0)` if `k > n`, `Some(1)` if `k == 0`, and `None` on overflow."""
            sol = f"""{sig} {{
    if k > n {{
        return Some(0);
    }}
    let mut acc = 1u64;
    for i in 0..k {{
        acc = acc.checked_mul(n - i)?;
    }}
    Some(acc)
}}"""
            tests = f"""assert_eq!({fn}(5, 0), Some(1));
assert_eq!({fn}(5, 6), Some(0));
assert_eq!({fn}(6, 3), Some(120));
assert_eq!({fn}(30, 20), None);"""
        elif mode == "powmod":
            sig = f"pub fn {fn}(base: u64, exp: u64, modulus: u64) -> Option<u64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Compute `(base^exp) % modulus` using binary exponentiation in `u128` to prevent intermediate overflow. Return `None` if `modulus == 0`."""
            sol = f"""{sig} {{
    if modulus == 0 {{
        return None;
    }}
    let m = modulus as u128;
    let mut b = (base as u128) % m;
    let mut e = exp;
    let mut res = 1u128 % m;
    while e > 0 {{
        if e & 1 == 1 {{
            res = (res * b) % m;
        }}
        b = (b * b) % m;
        e >>= 1;
    }}
    Some(res as u64)
}}"""
            tests = f"""assert_eq!({fn}(2, 10, 0), None);
assert_eq!({fn}(2, 10, 1), Some(0));
assert_eq!({fn}(2, 10, 1000), Some(24));
assert_eq!({fn}(u64::MAX, 2, u64::MAX - 1), Some(1));"""
        elif mode == "gcd":
            sig = f"pub fn {fn}(values: &[u64]) -> u64"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Compute the greatest common divisor of all numbers in `values` (returning `0` for an empty slice or all-zero slice)."""
            sol = f"""{sig} {{
    values.iter().copied().fold(0u64, |mut a, mut b| {{
        while b != 0 {{
            let r = a % b;
            a = b;
            b = r;
        }}
        a
    }})
}}"""
            tests = f"""assert_eq!({fn}(&[]), 0);
assert_eq!({fn}(&[0, 0]), 0);
assert_eq!({fn}(&[24, 36, 60]), 12);"""
        else:
            sig = f"pub fn {fn}(values: &[u64]) -> Option<u64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Compute the checked least common multiple of all numbers in `values`. Return `Some(1)` for an empty slice, `Some(0)` if any element is `0`, and `None` on `u64` overflow."""
            sol = f"""{sig} {{
    let mut acc = 1u64;
    for &v in values {{
        if v == 0 || acc == 0 {{
            return Some(0);
        }}
        let mut a = acc;
        let mut b = v;
        while b != 0 {{
            let r = a % b;
            a = b;
            b = r;
        }}
        acc = (acc / a).checked_mul(v)?;
    }}
    Some(acc)
}}"""
            tests = f"""assert_eq!({fn}(&[]), Some(1));
assert_eq!({fn}(&[6, 0, 9]), Some(0));
assert_eq!({fn}(&[12, 18, 20]), Some(180));
assert_eq!({fn}(&[u64::MAX, u64::MAX - 1]), None);"""
        cases.append(_c(fam, i, "train", "arithmetic_intervals", fn, spec, sol, tests))

    # 37. synth_num_interval_intersection (TRAIN)
    fam = "synth_num_interval_intersection"
    configs = [
        ("intersect_closed_spans", "closed"),
        ("intersect_half_open_spans", "half_open"),
        ("overlap_closed_windows", "closed"),
        ("overlap_half_open_windows", "half_open"),
        ("common_closed_ranges", "closed"),
        ("common_half_open_ranges", "half_open"),
        ("clip_closed_schedule", "closed"),
        ("clip_half_open_schedule", "half_open"),
    ]
    for i, (fn, kind) in enumerate(configs):
        if kind == "closed":
            valid_cmp = "a <= b"
            overlap_cmp = "s <= e"
            kind_desc = "closed intervals `[start, end]` (ignoring inverted intervals `start > end`)"
        else:
            valid_cmp = "a < b"
            overlap_cmp = "s < e"
            kind_desc = "half-open intervals `[start, end)` (ignoring empty/inverted intervals `start >= end`)"
        spec = f"""Implement `{fn}`:
```rust
pub fn {fn}(first: &[(i64, i64)], second: &[(i64, i64)]) -> Vec<(i64, i64)>
```
Compute the intersection of two lists of unsorted, possibly overlapping {kind_desc}. Return canonical sorted, merged, disjoint intervals."""
        sol = f"""fn normalize_spans(spans: &[(i64, i64)]) -> Vec<(i64, i64)> {{
    let mut clean: Vec<(i64, i64)> = spans.iter().copied().filter(|&(a, b)| {valid_cmp}).collect();
    clean.sort();
    let mut merged: Vec<(i64, i64)> = Vec::new();
    for (s, e) in clean {{
        if let Some(last) = merged.last_mut() {{
            if s <= last.1 {{
                last.1 = last.1.max(e);
                continue;
            }}
        }}
        merged.push((s, e));
    }}
    merged
}}

pub fn {fn}(first: &[(i64, i64)], second: &[(i64, i64)]) -> Vec<(i64, i64)> {{
    let a = normalize_spans(first);
    let b = normalize_spans(second);
    let mut out = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {{
        let s = a[i].0.max(b[j].0);
        let e = a[i].1.min(b[j].1);
        if {overlap_cmp} {{
            out.push((s, e));
        }}
        if a[i].1 < b[j].1 {{
            i += 1;
        }} else {{
            j += 1;
        }}
    }}
    out
}}"""
        tests = f"""assert_eq!({fn}(&[], &[(1, 5)]), vec![]);
let got = {fn}(&[(1, 5), (4, 8), (10, 12)], &[(3, 6), (8, 11)]);
if "{kind}" == "closed" {{
    assert_eq!(got, vec![(3, 6), (8, 8), (10, 11)]);
}} else {{
    assert_eq!(got, vec![(3, 6), (10, 11)]);
}}"""
        cases.append(_c(fam, i, "train", "arithmetic_intervals", fn, spec, sol, tests))

    # 38. synth_num_safe_midpoint_clamp (VAL)
    fam = "synth_num_safe_midpoint_clamp"
    configs = [
        ("midpoint_floor_i64", "floor", False),
        ("midpoint_ceil_i64", "ceil", False),
        ("midpoint_floor_clamped", "floor", True),
        ("midpoint_ceil_clamped", "ceil", True),
        ("safe_bisect_mid_floor", "floor", False),
        ("safe_bisect_mid_ceil", "ceil", False),
        ("clamped_mid_floor_i64", "floor", True),
        ("clamped_mid_ceil_i64", "ceil", True),
    ]
    for i, (fn, mode, clamped) in enumerate(configs):
        if mode == "floor":
            mid_expr = "((a as i128 + b as i128).div_euclid(2)) as i64"
            m_desc = "floor (`-infinity`) midpoint `floor((a + b) / 2)`"
        else:
            mid_expr = "let s = a as i128 + b as i128; let q = s.div_euclid(2); let r = s.rem_euclid(2); (q + r) as i64"
            m_desc = "ceiling (`+infinity`) midpoint `ceil((a + b) / 2)`"
        if clamped:
            sig = f"pub fn {fn}(a: i64, b: i64, lo: i64, hi: i64) -> Option<i64>"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Compute the overflow-free {m_desc} of `a` and `b`, then clamp it to `[lo, hi]`. Return `None` if `lo > hi`. Must work across the full `i64::MIN..=i64::MAX` range."""
            sol = f"""{sig} {{
    if lo > hi {{
        return None;
    }}
    let mid = {{ {mid_expr} }};
    Some(mid.clamp(lo, hi))
}}"""
            tests = f"""assert_eq!({fn}(0, 10, 5, 2), None);
assert_eq!({fn}(i64::MAX, i64::MAX, i64::MIN, i64::MAX), Some(i64::MAX));
assert_eq!({fn}(i64::MIN, i64::MIN, i64::MIN, i64::MAX), Some(i64::MIN));
let odd = {fn}(-3, -2, -10, 10);
assert_eq!(odd, if "{mode}" == "floor" {{ Some(-3) }} else {{ Some(-2) }});"""
        else:
            sig = f"pub fn {fn}(a: i64, b: i64) -> i64"
            spec = f"""Implement `{fn}`:
```rust
{sig}
```
Compute the overflow-free {m_desc} of `a` and `b` across the full `i64::MIN..=i64::MAX` range."""
            sol = f"""{sig} {{
    {mid_expr}
}}"""
            tests = f"""assert_eq!({fn}(i64::MAX, i64::MAX), i64::MAX);
assert_eq!({fn}(i64::MIN, i64::MIN), i64::MIN);
assert_eq!({fn}(i64::MIN, i64::MAX), if "{mode}" == "floor" {{ -1 }} else {{ 0 }});
assert_eq!({fn}(-3, -2), if "{mode}" == "floor" {{ -3 }} else {{ -2 }});"""
        cases.append(_c(fam, i, "val", "arithmetic_intervals", fn, spec, sol, tests))

    return cases
