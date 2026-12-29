"""Ownership/lifetime behavioral-preservation families (28 families: 24 train + 4 val; 8 variants each = 192 train + 32 val = 224 cases).

Every buggy_code FAILS compilation with a real rustc borrow/lifetime/move/trait error;
every solution_code compiles cleanly AND passes strict behavioral unit tests.
"""

from typing import List
from . import ProblemCase


def _o(
    fam: str, idx: int, split: str, topic: str, fn_name: str,
    spec: str, broken: str, sol: str, tests: str,
) -> ProblemCase:
    return ProblemCase(
        task_id=f"{fam}_{idx:02d}",
        family_id=fam,
        split=split,
        category="r2_ownership_behavior",
        topic=topic,
        fn_name=fn_name,
        spec=spec.strip(),
        buggy_code=broken.strip(),
        solution_code=sol.strip(),
        test_code=tests.strip(),
    )


def build_ownership_repair() -> List[ProblemCase]:
    cases: List[ProblemCase] = []

    # =========================================================================
    # SUBGROUP 3A: SIMULTANEOUS MUTABLE + IMMUTABLE BORROWS (7 families: 6 train, 1 val)
    # =========================================================================

    # 1. own_borrow_vec_push_ref (TRAIN)
    fam = "own_borrow_vec_push_ref"
    configs = [
        ("append_doubled_snapshot", 2, 0),
        ("append_tripled_snapshot", 3, 0),
        ("append_shifted_plus_one", 1, 1),
        ("append_negated_snapshot", -1, 0),
        ("mirror_scaled_by_2_plus_1", 2, 1),
        ("duplicate_offset_minus_1", 1, -1),
        ("extend_quad_snapshot", 4, 0),
        ("extend_scaled_minus_2", -2, 0),
    ]
    for i, (fn, mul, add) in enumerate(configs):
        spec = f"""Fix the borrow-checker error in `{fn}` while preserving exact behavior:
```rust
pub fn {fn}(values: &mut Vec<i64>)
```
Append `v.saturating_mul({mul}).saturating_add({add})` for each element `v` originally in `values` (in original order, without infinitely iterating over newly pushed items)."""
        broken = f"""pub fn {fn}(values: &mut Vec<i64>) {{
    for v in values.iter() {{
        values.push(v.saturating_mul({mul}).saturating_add({add}));
    }}
}}"""
        sol = f"""pub fn {fn}(values: &mut Vec<i64>) {{
    let orig_len = values.len();
    values.reserve(orig_len);
    for i in 0..orig_len {{
        let v = values[i];
        values.push(v.saturating_mul({mul}).saturating_add({add}));
    }}
}}"""
        tests = f"""let mut v = vec![1, -2, 3];
{fn}(&mut v);
assert_eq!(v, vec![1, -2, 3, 1 * {mul} + {add}, -2 * {mul} + {add}, 3 * {mul} + {add}]);
let mut empty = vec![];
{fn}(&mut empty);
assert!(empty.is_empty());"""
        cases.append(_o(fam, i, "train", "borrow_conflict", fn, spec, broken, sol, tests))

    # 2. own_borrow_map_update_from_key (TRAIN)
    fam = "own_borrow_map_update_from_key"
    configs = [
        ("transfer_map_balance", "transfer"),
        ("copy_and_bump_entry", "copy_bump"),
        ("alias_value_into_target", "alias"),
        ("accumulate_from_source_key", "accum"),
        ("shift_quota_between_keys", "transfer"),
        ("clone_metric_with_delta", "copy_bump"),
        ("mirror_score_key", "alias"),
        ("add_source_into_dest", "accum"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "transfer":
            spec = f"""Fix the borrow-checker error in `{fn}` while preserving exact semantics:
```rust
use std::collections::HashMap;
pub fn {fn}(map: &mut HashMap<String, i64>, src: &str, dst: &str, amount: i64) -> bool
```
If `src` exists in `map` and `map[src] >= amount` (and `amount >= 0`), subtract `amount` from `src` and add `amount` to `dst` (inserting `dst` with `0` if absent, handling `src == dst` as a valid no-op returning `true`), then return `true`. Otherwise leave `map` unchanged and return `false`."""
            broken = f"""use std::collections::HashMap;

pub fn {fn}(map: &mut HashMap<String, i64>, src: &str, dst: &str, amount: i64) -> bool {{
    if amount < 0 {{ return false; }}
    if let Some(s_val) = map.get_mut(src) {{
        if *s_val < amount {{ return false; }}
        let d_val = map.entry(dst.to_string()).or_insert(0);
        *s_val -= amount;
        *d_val = d_val.saturating_add(amount);
        return true;
    }}
    false
}}"""
            sol = f"""use std::collections::HashMap;

pub fn {fn}(map: &mut HashMap<String, i64>, src: &str, dst: &str, amount: i64) -> bool {{
    if amount < 0 {{
        return false;
    }}
    let Some(&cur) = map.get(src) else {{
        return false;
    }};
    if cur < amount {{
        return false;
    }}
    if src == dst {{
        return true;
    }}
    if let Some(s_val) = map.get_mut(src) {{
        *s_val -= amount;
    }}
    let d_val = map.entry(dst.to_string()).or_insert(0);
    *d_val = d_val.saturating_add(amount);
    true
}}"""
            tests = f"""let mut m = std::collections::HashMap::from([("a".into(), 10), ("b".into(), 2)]);
assert!({fn}(&mut m, "a", "b", 4));
assert_eq!(m["a"], 6);
assert_eq!(m["b"], 6);
assert!({fn}(&mut m, "a", "a", 6));
assert_eq!(m["a"], 6);
assert!(!{fn}(&mut m, "a", "b", 20));"""
        elif mode == "copy_bump":
            spec = f"""Fix the borrow-checker error in `{fn}`:
```rust
use std::collections::HashMap;
pub fn {fn}(map: &mut HashMap<String, i64>, src: &str, dst: &str, delta: i64) -> bool
```
If `src` is present in `map`, insert `dst` with `map[src].saturating_add(delta)` and return `true`; otherwise return `false`."""
            broken = f"""use std::collections::HashMap;

pub fn {fn}(map: &mut HashMap<String, i64>, src: &str, dst: &str, delta: i64) -> bool {{
    if let Some(v) = map.get(src) {{
        map.insert(dst.to_string(), v.saturating_add(delta));
        let _ = *v;
        return true;
    }}
    false
}}"""
            sol = f"""use std::collections::HashMap;

pub fn {fn}(map: &mut HashMap<String, i64>, src: &str, dst: &str, delta: i64) -> bool {{
    if let Some(&v) = map.get(src) {{
        map.insert(dst.to_string(), v.saturating_add(delta));
        true
    }} else {{
        false
    }}
}}"""
            tests = f"""let mut m = std::collections::HashMap::from([("x".into(), 5)]);
assert!({fn}(&mut m, "x", "y", 3));
assert_eq!(m["y"], 8);
assert!({fn}(&mut m, "y", "y", 2));
assert_eq!(m["y"], 10);
assert!(!{fn}(&mut m, "z", "w", 1));"""
        elif mode == "alias":
            spec = f"""Fix the borrow-checker error in `{fn}`:
```rust
use std::collections::HashMap;
pub fn {fn}(map: &mut HashMap<String, String>, src: &str, dst: &str) -> bool
```
If `src` exists in `map`, clone its value and store it under `dst`, returning `true`; otherwise return `false`."""
            broken = f"""use std::collections::HashMap;

pub fn {fn}(map: &mut HashMap<String, String>, src: &str, dst: &str) -> bool {{
    if let Some(val) = map.get(src) {{
        map.insert(dst.to_string(), val.clone());
        return !val.is_empty() || true;
    }}
    false
}}"""
            sol = f"""use std::collections::HashMap;

pub fn {fn}(map: &mut HashMap<String, String>, src: &str, dst: &str) -> bool {{
    if let Some(val) = map.get(src).cloned() {{
        map.insert(dst.to_string(), val);
        true
    }} else {{
        false
    }}
}}"""
            tests = f"""let mut m = std::collections::HashMap::from([("k1".into(), "café".into())]);
assert!({fn}(&mut m, "k1", "k2"));
assert_eq!(m["k2"], "café");
assert!(!{fn}(&mut m, "missing", "k3"));"""
        else:
            spec = f"""Fix the borrow-checker error in `{fn}`:
```rust
use std::collections::HashMap;
pub fn {fn}(map: &mut HashMap<String, i64>, src: &str, dst: &str) -> Option<i64>
```
If `src` exists in `map`, add `map[src]` (saturating) to `dst` (inserting `dst` with `0` first if absent) and return `Some(new_dst_value)`. If `src` is absent, return `None`."""
            broken = f"""use std::collections::HashMap;

pub fn {fn}(map: &mut HashMap<String, i64>, src: &str, dst: &str) -> Option<i64> {{
    let sv = map.get(src)?;
    let entry = map.entry(dst.to_string()).or_insert(0);
    *entry = entry.saturating_add(*sv);
    Some(*entry)
}}"""
            sol = f"""use std::collections::HashMap;

pub fn {fn}(map: &mut HashMap<String, i64>, src: &str, dst: &str) -> Option<i64> {{
    let sv = *map.get(src)?;
    let entry = map.entry(dst.to_string()).or_insert(0);
    *entry = entry.saturating_add(sv);
    Some(*entry)
}}"""
            tests = f"""let mut m = std::collections::HashMap::from([("a".into(), 4)]);
assert_eq!({fn}(&mut m, "a", "b"), Some(4));
assert_eq!({fn}(&mut m, "a", "a"), Some(8));
assert_eq!({fn}(&mut m, "none", "b"), None);"""
        cases.append(_o(fam, i, "train", "borrow_conflict", fn, spec, broken, sol, tests))

    # 3. own_borrow_struct_split_fields (TRAIN)
    fam = "own_borrow_struct_split_fields"
    configs = [
        ("LedgerAudit", "apply_all", 1),
        ("MetricBuffer", "ingest_all", 2),
        ("ScoreTracker", "record_all", 3),
        ("BatchCounter", "process_all", 5),
        ("SignalWindow", "accumulate_all", 10),
        ("EventTally", "drain_and_sum", 1),
        ("QuotaJournal", "apply_batch", 4),
        ("SampleStats", "fold_inputs", 2),
    ]
    for i, (st, meth, weight) in enumerate(configs):
        spec = f"""Fix the simultaneous `&self` / `&mut self` borrow error on `{st}::{meth}` while preserving exact behavior:
Iterate over `self.inputs`, adding `v.saturating_mul({weight})` into `self.total` and incrementing `self.processed` for each item."""
        broken = f"""pub struct {st} {{
    pub inputs: Vec<i64>,
    pub total: i64,
    pub processed: usize,
}}

impl {st} {{
    fn add_one(&mut self, v: i64) {{
        self.total = self.total.saturating_add(v.saturating_mul({weight}));
        self.processed += 1;
    }}

    pub fn {meth}(&mut self) {{
        for &v in &self.inputs {{
            self.add_one(v);
        }}
    }}
}}"""
        sol = f"""pub struct {st} {{
    pub inputs: Vec<i64>,
    pub total: i64,
    pub processed: usize,
}}

impl {st} {{
    pub fn {meth}(&mut self) {{
        for &v in &self.inputs {{
            self.total = self.total.saturating_add(v.saturating_mul({weight}));
            self.processed += 1;
        }}
    }}
}}"""
        tests = f"""let mut x = {st} {{ inputs: vec![2, -1, 4], total: 10, processed: 0 }};
x.{meth}();
assert_eq!(x.total, 10 + (2 - 1 + 4) * {weight});
assert_eq!(x.processed, 3);"""
        cases.append(_o(fam, i, "train", "borrow_conflict", meth, spec, broken, sol, tests))

    # 4. own_borrow_split_at_mut_swap (TRAIN)
    fam = "own_borrow_split_at_mut_swap"
    configs = [
        ("combine_pair_sum_diff", "sum_diff"),
        ("order_pair_ascending", "order_asc"),
        ("order_pair_descending", "order_desc"),
        ("add_into_second_slot", "add_to_j"),
        ("swap_with_bonus_one", "swap_bonus"),
        ("equalize_pair_floor", "avg"),
        ("sort_two_indices_asc", "order_asc"),
        ("sort_two_indices_desc", "order_desc"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "order_asc":
            op_desc = "ensure `slice[i] <= slice[j]` by swapping them if `slice[i] > slice[j]` (no-op if `i == j` or either index is out of bounds)"
            bug_op = "if *a > *b { std::mem::swap(a, b); }"
            fix_op = "if *a > *b { std::mem::swap(a, b); }"
            test_check = f"let mut v = vec![5, 1, 3]; {fn}(&mut v, 0, 2); assert_eq!(v, vec![3, 1, 5]); {fn}(&mut v, 2, 0); assert_eq!(v, vec![5, 1, 3]); {fn}(&mut v, 1, 1); assert_eq!(v, vec![5, 1, 3]);"
        elif mode == "order_desc":
            op_desc = "ensure `slice[i] >= slice[j]` by swapping them if `slice[i] < slice[j]` (no-op if `i == j` or out of bounds)"
            bug_op = "if *a < *b { std::mem::swap(a, b); }"
            fix_op = "if *a < *b { std::mem::swap(a, b); }"
            test_check = f"let mut v = vec![1, 5, 3]; {fn}(&mut v, 0, 2); assert_eq!(v, vec![3, 5, 1]);"
        elif mode == "sum_diff":
            op_desc = "set `slice[i] = old_i.saturating_add(old_j)` and `slice[j] = old_i.saturating_sub(old_j)` when `i != j` and both are in bounds (no-op otherwise)"
            bug_op = "let (x, y) = (*a, *b); *a = x.saturating_add(y); *b = x.saturating_sub(y);"
            fix_op = bug_op
            test_check = f"let mut v = vec![10, 4, 2]; {fn}(&mut v, 0, 2); assert_eq!(v, vec![12, 4, 8]); {fn}(&mut v, 2, 0); assert_eq!(v, vec![-4, 4, 20]);"
        elif mode == "add_to_j":
            op_desc = "add `slice[i]` (saturating) into `slice[j]` when `i != j` and both are in bounds (no-op otherwise)"
            bug_op = "*b = b.saturating_add(*a);"
            fix_op = bug_op
            test_check = f"let mut v = vec![3, 7, 1]; {fn}(&mut v, 2, 0); assert_eq!(v, vec![4, 7, 1]);"
        elif mode == "swap_bonus":
            op_desc = "swap `slice[i]` and `slice[j]` and add `1` (saturating) to both when `i != j` and both are in bounds"
            bug_op = "std::mem::swap(a, b); *a = a.saturating_add(1); *b = b.saturating_add(1);"
            fix_op = bug_op
            test_check = f"let mut v = vec![2, 9, 5]; {fn}(&mut v, 0, 2); assert_eq!(v, vec![6, 9, 3]);"
        else:
            op_desc = "replace both `slice[i]` and `slice[j]` with their overflow-free floor midpoint when `i != j` and both are in bounds"
            bug_op = "let mid = ((*a as i128 + *b as i128).div_euclid(2)) as i64; *a = mid; *b = mid;"
            fix_op = bug_op
            test_check = f"let mut v = vec![2, 9, 6]; {fn}(&mut v, 0, 2); assert_eq!(v, vec![4, 9, 4]);"
        spec = f"""Fix the double mutable borrow (`E0499`) in `{fn}` using `split_at_mut` while preserving exact behavior for `i < j`, `i > j`, `i == j`, and out-of-bounds indices:
```rust
pub fn {fn}(slice: &mut [i64], i: usize, j: usize)
```
Operation: {op_desc}."""
        broken = f"""pub fn {fn}(slice: &mut [i64], i: usize, j: usize) {{
    if i == j || i >= slice.len() || j >= slice.len() {{
        return;
    }}
    let a = &mut slice[i];
    let b = &mut slice[j];
    {bug_op}
}}"""
        sol = f"""pub fn {fn}(slice: &mut [i64], i: usize, j: usize) {{
    if i == j || i >= slice.len() || j >= slice.len() {{
        return;
    }}
    let (a, b) = if i < j {{
        let (left, right) = slice.split_at_mut(j);
        (&mut left[i], &mut right[0])
    }} else {{
        let (left, right) = slice.split_at_mut(i);
        (&mut right[0], &mut left[j])
    }};
    {fix_op}
}}"""
        cases.append(_o(fam, i, "train", "borrow_conflict", fn, spec, broken, sol, test_check))

    # 5. own_borrow_vec_retain_lookup (TRAIN)
    fam = "own_borrow_vec_retain_lookup"
    configs = [
        ("retain_above_mean", "gt_mean"),
        ("retain_at_least_median_like", "ge_max_half"),
        ("retain_strictly_below_max", "lt_max"),
        ("retain_strictly_above_min", "gt_min"),
        ("keep_greater_than_avg", "gt_mean"),
        ("keep_below_peak", "lt_max"),
        ("keep_above_floor", "gt_min"),
        ("keep_ge_half_peak", "ge_max_half"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "lt_max":
            spec = f"Fix the borrow error in `{fn}`: retain only elements strictly less than the slice's maximum value (preserving order; empty slice stays empty)."
            broken = f"""pub fn {fn}(values: &mut Vec<i64>) {{
    if let Some(mx) = values.iter().max() {{
        values.retain(|x| x < mx);
    }}
}}"""
            sol = f"""pub fn {fn}(values: &mut Vec<i64>) {{
    if let Some(&mx) = values.iter().max() {{
        values.retain(|&x| x < mx);
    }}
}}"""
            tests = f"""let mut v = vec![3, 7, 2, 7, 5];
{fn}(&mut v);
assert_eq!(v, vec![3, 2, 5]);"""
        elif mode == "gt_min":
            spec = f"Fix the borrow error in `{fn}`: retain only elements strictly greater than the slice's minimum value (preserving order)."
            broken = f"""pub fn {fn}(values: &mut Vec<i64>) {{
    if let Some(mn) = values.iter().min() {{
        values.retain(|x| x > mn);
    }}
}}"""
            sol = f"""pub fn {fn}(values: &mut Vec<i64>) {{
    if let Some(&mn) = values.iter().min() {{
        values.retain(|&x| x > mn);
    }}
}}"""
            tests = f"""let mut v = vec![3, 1, 5, 1, 2];
{fn}(&mut v);
assert_eq!(v, vec![3, 5, 2]);"""
        elif mode == "gt_mean":
            spec = f"Fix the borrow error in `{fn}`: retain only elements strictly greater than the Euclidean floor mean of `values` (preserving order)."
            broken = f"""pub fn {fn}(values: &mut Vec<i64>) {{
    if values.is_empty() {{ return; }}
    let first_ref = &values[0];
    let avg = (values.iter().map(|&x| x as i128).sum::<i128>().div_euclid(values.len() as i128)) as i64;
    values.retain(|&x| x > avg);
    let _ = first_ref;
}}"""
            sol = f"""pub fn {fn}(values: &mut Vec<i64>) {{
    if values.is_empty() {{
        return;
    }}
    let avg = (values.iter().map(|&x| x as i128).sum::<i128>().div_euclid(values.len() as i128)) as i64;
    values.retain(|&x| x > avg);
}}"""
            tests = f"""let mut v = vec![1, 2, 3, 10];
{fn}(&mut v);
assert_eq!(v, vec![10]);"""
        else:
            spec = f"Fix the borrow error in `{fn}`: retain only elements `>= max / 2` (using Euclidean division by 2) in original order."
            broken = f"""pub fn {fn}(values: &mut Vec<i64>) {{
    if let Some(mx) = values.iter().max() {{
        values.retain(|&x| x >= mx.div_euclid(2));
    }}
}}"""
            sol = f"""pub fn {fn}(values: &mut Vec<i64>) {{
    if let Some(&mx) = values.iter().max() {{
        let cutoff = mx.div_euclid(2);
        values.retain(|&x| x >= cutoff);
    }}
}}"""
            tests = f"""let mut v = vec![2, 5, 10, 4, 8];
{fn}(&mut v);
assert_eq!(v, vec![5, 10, 8]);"""
        cases.append(_o(fam, i, "train", "borrow_conflict", fn, spec, broken, sol, tests))

    # 6. own_borrow_cache_entry_get_or_compute (TRAIN)
    fam = "own_borrow_cache_entry_get_or_compute"
    configs = [
        ("get_or_square_cached", "x.saturating_mul(x)", 3, 9),
        ("get_or_double_cached", "x.saturating_mul(2)", 4, 8),
        ("get_or_cube_cached", "x.saturating_mul(x).saturating_mul(x)", 3, 27),
        ("get_or_inc_ten_cached", "x.saturating_add(10)", 5, 15),
        ("memoize_square_ref", "x.saturating_mul(x)", -4, 16),
        ("memoize_double_ref", "x.saturating_mul(2)", -3, -6),
        ("memoize_triple_ref", "x.saturating_mul(3)", 5, 15),
        ("memoize_abs_ref", "x.saturating_abs()", -7, 7),
    ]
    for i, (fn, expr, sample_in, sample_out) in enumerate(configs):
        spec = f"""Fix the NLL borrow-checker error (`E0502`) when returning `&i64` from `&mut HashMap<i64, i64>` in `{fn}`:
```rust
use std::collections::HashMap;
pub fn {fn}(cache: &mut HashMap<i64, i64>, x: i64) -> &i64
```
If `x` is already in `cache`, return a reference to the existing cached value WITHOUT overwriting it; otherwise compute `{expr}`, insert it, and return a reference to the inserted value."""
        broken = f"""use std::collections::HashMap;

pub fn {fn}(cache: &mut HashMap<i64, i64>, x: i64) -> &i64 {{
    if let Some(v) = cache.get(&x) {{
        return v;
    }}
    let computed = {expr};
    cache.insert(x, computed);
    cache.get(&x).unwrap()
}}"""
        sol = f"""use std::collections::HashMap;

pub fn {fn}(cache: &mut HashMap<i64, i64>, x: i64) -> &i64 {{
    cache.entry(x).or_insert_with(|| {expr})
}}"""
        tests = f"""let mut c = std::collections::HashMap::new();
assert_eq!(*{fn}(&mut c, {sample_in}), {sample_out});
c.insert({sample_in}, 999);
assert_eq!(*{fn}(&mut c, {sample_in}), 999);"""
        cases.append(_o(fam, i, "train", "borrow_conflict", fn, spec, broken, sol, tests))

    # 7. own_borrow_deque_rotate_update (VAL)
    fam = "own_borrow_deque_rotate_update"
    configs = [
        ("cycle_front_add_one", 1),
        ("cycle_front_add_two", 2),
        ("cycle_front_sub_one", -1),
        ("cycle_front_add_five", 5),
        ("requeue_front_inc_1", 1),
        ("requeue_front_inc_3", 3),
        ("requeue_front_dec_2", -2),
        ("requeue_front_inc_10", 10),
    ]
    for i, (fn, delta) in enumerate(configs):
        spec = f"""Fix the borrow-checker error in `{fn}` while preserving exact FIFO semantics:
```rust
use std::collections::VecDeque;
pub fn {fn}(q: &mut VecDeque<i64>) -> Option<i64>
```
If `q` is empty, return `None`. Otherwise remove the front element `v`, push `v.saturating_add({delta})` to the back of `q`, and return `Some(v)` (the original popped value)."""
        broken = f"""use std::collections::VecDeque;

pub fn {fn}(q: &mut VecDeque<i64>) -> Option<i64> {{
    let front = q.front()?;
    q.push_back(front.saturating_add({delta}));
    let original = *front;
    q.pop_front();
    Some(original)
}}"""
        sol = f"""use std::collections::VecDeque;

pub fn {fn}(q: &mut VecDeque<i64>) -> Option<i64> {{
    let v = q.pop_front()?;
    q.push_back(v.saturating_add({delta}));
    Some(v)
}}"""
        tests = f"""let mut q = std::collections::VecDeque::from([10, 20]);
assert_eq!({fn}(&mut q), Some(10));
assert_eq!(q.into_iter().collect::<Vec<_>>(), vec![20, 10 + {delta}]);
let mut empty = std::collections::VecDeque::new();
assert_eq!({fn}(&mut empty), None);"""
        cases.append(_o(fam, i, "val", "borrow_conflict", fn, spec, broken, sol, tests))

    # =========================================================================
    # SUBGROUP 3B: EXPLICIT LIFETIMES & BORROWING (7 families: 6 train, 1 val)
    # =========================================================================

    # 8. own_life_two_slice_select (TRAIN)
    fam = "own_life_two_slice_select"
    configs = [
        ("longer_str_prefer_first", "long", True),
        ("longer_str_prefer_second", "long", False),
        ("shorter_str_prefer_first", "short", True),
        ("shorter_str_prefer_second", "short", False),
        ("lex_min_str_slice", "lex_min", True),
        ("lex_max_str_slice", "lex_max", True),
        ("pick_wider_chars_first", "long", True),
        ("pick_narrower_chars_second", "short", False),
    ]
    for i, (fn, mode, pref_first) in enumerate(configs):
        if mode == "long":
            cmp_expr = "a.chars().count() >= b.chars().count()" if pref_first else "a.chars().count() > b.chars().count()"
            tie_w = "`a`" if pref_first else "`b`"
            desc = f"Return the slice with more Unicode characters (`chars().count()`), returning {tie_w} on a tie."
            test_t = f'assert_eq!({fn}("café", "rust"), if {str(pref_first).lower()} {{ "café" }} else {{ "rust" }}); assert_eq!({fn}("a", "日本語"), "日本語");'
        elif mode == "short":
            cmp_expr = "a.chars().count() <= b.chars().count()" if pref_first else "a.chars().count() < b.chars().count()"
            tie_w = "`a`" if pref_first else "`b`"
            desc = f"Return the slice with fewer Unicode characters (`chars().count()`), returning {tie_w} on a tie."
            test_t = f'assert_eq!({fn}("café", "rust"), if {str(pref_first).lower()} {{ "café" }} else {{ "rust" }}); assert_eq!({fn}("a", "日本語"), "a");'
        elif mode == "lex_min":
            cmp_expr = "a <= b"
            desc = "Return the lexicographically smaller slice (`a` on equality)."
            test_t = f'assert_eq!({fn}("beta", "alpha"), "alpha");'
        else:
            cmp_expr = "a >= b"
            desc = "Return the lexicographically larger slice (`a` on equality)."
            test_t = f'assert_eq!({fn}("beta", "alpha"), "beta");'
        spec = f"""Fix the missing lifetime parameter (`E0106`) in `{fn}` while preserving exact comparison & tie-breaking behavior:
{desc}"""
        broken = f"""pub fn {fn}(a: &str, b: &str) -> &str {{
    if {cmp_expr} {{ a }} else {{ b }}
}}"""
        sol = f"""pub fn {fn}<'a>(a: &'a str, b: &'a str) -> &'a str {{
    if {cmp_expr} {{ a }} else {{ b }}
}}"""
        cases.append(_o(fam, i, "train", "lifetimes", fn, spec, broken, sol, test_t))

    # 9. own_life_struct_window_cursor (TRAIN)
    fam = "own_life_struct_window_cursor"
    configs = [
        ("SliceCursor", "next_chunk", 2),
        ("TokenCursor", "next_chunk", 3),
        ("BatchReader", "next_chunk", 4),
        ("StreamScanner", "next_chunk", 1),
        ("FrameCursor", "next_chunk", 2),
        ("PacketReader", "next_chunk", 3),
        ("RecordCursor", "next_chunk", 4),
        ("BlockScanner", "next_chunk", 5),
    ]
    for i, (st, meth, step) in enumerate(configs):
        spec = f"""Fix the missing lifetime annotation (`E0106`) on struct `{st}` and its `impl` block:
`{st}` borrows a `&[i64]` slice and advances `pos` by up to `{step}` elements on each `{meth}()` call, returning `Some(&'a [i64])` until exhausted, then `None`."""
        broken = f"""pub struct {st} {{
    data: &[i64],
    pos: usize,
}}

impl {st} {{
    pub fn new(data: &[i64]) -> Self {{
        Self {{ data, pos: 0 }}
    }}

    pub fn {meth}(&mut self) -> Option<&[i64]> {{
        if self.pos >= self.data.len() {{
            return None;
        }}
        let end = (self.pos + {step}).min(self.data.len());
        let chunk = &self.data[self.pos..end];
        self.pos = end;
        Some(chunk)
    }}
}}"""
        sol = f"""pub struct {st}<'a> {{
    data: &'a [i64],
    pos: usize,
}}

impl<'a> {st}<'a> {{
    pub fn new(data: &'a [i64]) -> Self {{
        Self {{ data, pos: 0 }}
    }}

    pub fn {meth}(&mut self) -> Option<&'a [i64]> {{
        if self.pos >= self.data.len() {{
            return None;
        }}
        let end = (self.pos + {step}).min(self.data.len());
        let chunk = &self.data[self.pos..end];
        self.pos = end;
        Some(chunk)
    }}
}}"""
        tests = f"""let arr = vec![1, 2, 3, 4, 5];
let mut cur = {st}::new(&arr);
let mut collected = Vec::new();
while let Some(c) = cur.{meth}() {{
    assert!(c.len() <= {step} && !c.is_empty());
    collected.extend_from_slice(c);
}}
assert_eq!(collected, arr);"""
        cases.append(_o(fam, i, "train", "lifetimes", meth, spec, broken, sol, tests))

    # 10. own_life_return_local_ref (TRAIN)
    fam = "own_life_return_local_ref"
    configs = [
        ("trim_and_borrow_prefix", "prefix", ">>"),
        ("trim_and_borrow_suffix", "suffix", "<<"),
        ("strip_ws_and_tag_prefix", "prefix", "#"),
        ("strip_ws_and_tag_suffix", "suffix", "!"),
        ("extract_unquoted_inner", "both", '"'),
        ("extract_bracket_inner", "brackets", ""),
        ("clean_prefix_marker", "prefix", "::"),
        ("clean_suffix_marker", "suffix", ";"),
    ]
    for i, (fn, kind, mark) in enumerate(configs):
        if kind == "prefix":
            spec = f"""Fix the dangling local reference (`E0515`) in `{fn}` WITHOUT changing the signature `pub fn {fn}(s: &str) -> &str`:
Trim surrounding whitespace from `s`, then strip a single leading `"{mark}"` if present, returning a borrowed subslice of `s`."""
            broken = f"""pub fn {fn}(s: &str) -> &str {{
    let owned = s.trim().to_string();
    owned.strip_prefix("{mark}").unwrap_or(&owned)
}}"""
            sol = f"""pub fn {fn}(s: &str) -> &str {{
    let trimmed = s.trim();
    trimmed.strip_prefix("{mark}").unwrap_or(trimmed)
}}"""
            tests = f"""assert_eq!({fn}("  {mark}café  "), "café");
assert_eq!({fn}("  plain  "), "plain");"""
        elif kind == "suffix":
            spec = f"""Fix the dangling local reference (`E0515`) in `{fn}` WITHOUT changing the signature `pub fn {fn}(s: &str) -> &str`:
Trim surrounding whitespace from `s`, then strip a single trailing `"{mark}"` if present, returning a borrowed subslice of `s`."""
            broken = f"""pub fn {fn}(s: &str) -> &str {{
    let owned = s.trim().to_string();
    owned.strip_suffix("{mark}").unwrap_or(&owned)
}}"""
            sol = f"""pub fn {fn}(s: &str) -> &str {{
    let trimmed = s.trim();
    trimmed.strip_suffix("{mark}").unwrap_or(trimmed)
}}"""
            tests = f"""assert_eq!({fn}("  café{mark}  "), "café");
assert_eq!({fn}("  plain  "), "plain");"""
        elif kind == "both":
            spec = f"""Fix the dangling local reference (`E0515`) in `{fn}` WITHOUT changing the signature `pub fn {fn}(s: &str) -> &str`:
Trim surrounding whitespace and strip one matching pair of surrounding double quotes `"` if both ends have `"`."""
            broken = f"""pub fn {fn}(s: &str) -> &str {{
    let owned = s.trim().to_string();
    owned.strip_prefix('"').and_then(|r| r.strip_suffix('"')).unwrap_or(&owned)
}}"""
            sol = f"""pub fn {fn}(s: &str) -> &str {{
    let t = s.trim();
    t.strip_prefix('"').and_then(|r| r.strip_suffix('"')).unwrap_or(t)
}}"""
            tests = f"""assert_eq!({fn}("  \\"café\\"  "), "café");
assert_eq!({fn}("  \\"only_left  "), "\\"only_left");"""
        else:
            spec = f"""Fix the dangling local reference (`E0515`) in `{fn}` WITHOUT changing the signature `pub fn {fn}(s: &str) -> &str`:
Trim surrounding whitespace and strip one matching `[` ... `]` pair if present."""
            broken = f"""pub fn {fn}(s: &str) -> &str {{
    let owned = s.trim().to_string();
    owned.strip_prefix('[').and_then(|r| r.strip_suffix(']')).unwrap_or(&owned)
}}"""
            sol = f"""pub fn {fn}(s: &str) -> &str {{
    let t = s.trim();
    t.strip_prefix('[').and_then(|r| r.strip_suffix(']')).unwrap_or(t)
}}"""
            tests = f"""assert_eq!({fn}("  [item] "), "item");
assert_eq!({fn}("  [open "), "[open");"""
        cases.append(_o(fam, i, "train", "lifetimes", fn, spec, broken, sol, tests))

    # 11. own_life_distinct_input_lifetimes (TRAIN)
    fam = "own_life_distinct_input_lifetimes"
    configs = [
        ("tail_after_marker", "after"),
        ("head_before_marker", "before"),
        ("strip_exact_tag_prefix", "prefix"),
        ("strip_exact_tag_suffix", "suffix"),
        ("remainder_past_delim", "after"),
        ("prefix_until_delim", "before"),
        ("drop_leading_needle", "prefix"),
        ("drop_trailing_needle", "suffix"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "after":
            body = "haystack.split_once(needle).map(|(_, after)| after)"
            desc = "return `Some(after)` for the subslice after the first occurrence of `needle`, or `None`"
            test_code = f"""let text = String::from("alpha::beta::gamma");
let found = {{
    let local_delim = String::from("::");
    {fn}(&text, &local_delim)
}};
assert_eq!(found, Some("beta::gamma"));"""
        elif mode == "before":
            body = "haystack.split_once(needle).map(|(before, _)| before)"
            desc = "return `Some(before)` for the subslice before the first occurrence of `needle`, or `None`"
            test_code = f"""let text = String::from("alpha::beta");
let found = {{
    let local_delim = String::from("::");
    {fn}(&text, &local_delim)
}};
assert_eq!(found, Some("alpha"));"""
        elif mode == "prefix":
            body = "haystack.strip_prefix(needle)"
            desc = "return `haystack.strip_prefix(needle)`"
            test_code = f"""let text = String::from("pre_body");
let found = {{
    let local_p = String::from("pre_");
    {fn}(&text, &local_p)
}};
assert_eq!(found, Some("body"));"""
        else:
            body = "haystack.strip_suffix(needle)"
            desc = "return `haystack.strip_suffix(needle)`"
            test_code = f"""let text = String::from("body_suf");
let found = {{
    let local_s = String::from("_suf");
    {fn}(&text, &local_s)
}};
assert_eq!(found, Some("body"));"""
        spec = f"""Fix the lifetime signature in `{fn}` so the returned `Option<&'a str>` is tied ONLY to `haystack` (allowing `needle` to have a shorter independent lifetime):
Behavior: {desc}."""
        broken = f"""pub fn {fn}(haystack: &str, needle: &str) -> Option<&str> {{
    {body}
}}"""
        sol = f"""pub fn {fn}<'a>(haystack: &'a str, needle: &str) -> Option<&'a str> {{
    {body}
}}"""
        cases.append(_o(fam, i, "train", "lifetimes", fn, spec, broken, sol, test_code))

    # 12. own_life_iterator_borrowing_chunks (TRAIN)
    fam = "own_life_iterator_borrowing_chunks"
    configs = [
        ("WordSplitIter", ' '),
        ("CommaFieldIter", ','),
        ("ColonSegIter", ':'),
        ("PipeFieldIter", '|'),
        ("SlashPartIter", '/'),
        ("SemiPartIter", ';'),
        ("DotLabelIter", '.'),
        ("DashPartIter", '-'),
    ]
    for i, (st, delim) in enumerate(configs):
        spec = f"""Fix the lifetime error in the `Iterator` implementation for `{st}`:
Yield non-empty sub-slices of `rest` separated by `'{delim}'` (skipping consecutive delimiters)."""
        broken = f"""pub struct {st}<'a> {{
    rest: &'a str,
}}

impl<'a> {st}<'a> {{
    pub fn new(s: &'a str) -> Self {{
        Self {{ rest: s }}
    }}
}}

impl<'a> Iterator for {st}<'a> {{
    type Item = &str;

    fn next(&mut self) -> Option<Self::Item> {{
        self.rest = self.rest.trim_start_matches('{delim}');
        if self.rest.is_empty() {{
            return None;
        }}
        match self.rest.find('{delim}') {{
            Some(idx) => {{
                let tok = &self.rest[..idx];
                self.rest = &self.rest[idx + 1..];
                Some(tok)
            }}
            None => {{
                let tok = self.rest;
                self.rest = "";
                Some(tok)
            }}
        }}
    }}
}}"""
        sol = f"""pub struct {st}<'a> {{
    rest: &'a str,
}}

impl<'a> {st}<'a> {{
    pub fn new(s: &'a str) -> Self {{
        Self {{ rest: s }}
    }}
}}

impl<'a> Iterator for {st}<'a> {{
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {{
        self.rest = self.rest.trim_start_matches('{delim}');
        if self.rest.is_empty() {{
            return None;
        }}
        match self.rest.find('{delim}') {{
            Some(idx) => {{
                let tok = &self.rest[..idx];
                self.rest = &self.rest[idx + 1..];
                Some(tok)
            }}
            None => {{
                let tok = self.rest;
                self.rest = "";
                Some(tok)
            }}
        }}
    }}
}}"""
        tests = f"""let inp = format!("{delim}{delim}café{delim}{delim}rust{delim}");
let got: Vec<&str> = {st}::new(&inp).collect();
assert_eq!(got, vec!["café", "rust"]);"""
        cases.append(_o(fam, i, "train", "lifetimes", st, spec, broken, sol, tests))

    # 13. own_life_longest_token_slice (TRAIN)
    fam = "own_life_longest_token_slice"
    configs = [
        ("find_word_ci_original", "exact"),
        ("find_prefix_word_ci", "starts"),
        ("find_suffix_word_ci", "ends"),
        ("find_contains_word_ci", "contains"),
        ("locate_ci_token", "exact"),
        ("locate_ci_prefixed", "starts"),
        ("locate_ci_suffixed", "ends"),
        ("locate_ci_substring", "contains"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "exact":
            cond_fix = "w.to_lowercase() == q"
            cond_desc = "whose Unicode lowercase equals `query.to_lowercase()`"
            sample_q = "CAFÉ"
            exp = "Café"
        elif mode == "starts":
            cond_fix = "w.to_lowercase().starts_with(&q)"
            cond_desc = "whose Unicode lowercase starts with `query.to_lowercase()`"
            sample_q = "CAF"
            exp = "Café"
        elif mode == "ends":
            cond_fix = "w.to_lowercase().ends_with(&q)"
            cond_desc = "whose Unicode lowercase ends with `query.to_lowercase()`"
            sample_q = "FÉ"
            exp = "Café"
        else:
            cond_fix = "w.to_lowercase().contains(&q)"
            cond_desc = "whose Unicode lowercase contains `query.to_lowercase()`"
            sample_q = "AF"
            exp = "Café"
        spec = f"""Fix the lifetime error (`E0515`) in `{fn}` while preserving exact behavior:
```rust
pub fn {fn}<'a>(text: &'a str, query: &str) -> Option<&'a str>
```
Return the FIRST whitespace-separated word in `text` (preserving its ORIGINAL casing as a borrowed `&'a str` slice of `text`) {cond_desc}."""
        broken = f"""pub fn {fn}<'a>(text: &'a str, query: &str) -> Option<&'a str> {{
    let low_text = text.to_lowercase();
    let q = query.to_lowercase();
    low_text.split_whitespace().find(|w| {{
        let w = *w;
        {cond_fix}
    }})
}}"""
        sol = f"""pub fn {fn}<'a>(text: &'a str, query: &str) -> Option<&'a str> {{
    let q = query.to_lowercase();
    text.split_whitespace().find(|w| {cond_fix})
}}"""
        tests = f"""assert_eq!({fn}("tea Café latte", "{sample_q}"), Some("{exp}"));
assert_eq!({fn}("tea latte", "zzz"), None);"""
        cases.append(_o(fam, i, "train", "lifetimes", fn, spec, broken, sol, tests))

    # 14. own_life_cow_normalize (VAL)
    fam = "own_life_cow_normalize"
    configs = [
        ("cow_strip_cr", '\\r', ""),
        ("cow_replace_tabs_space", '\\t', " "),
        ("cow_replace_dash_under", '-', "_"),
        ("cow_replace_space_under", ' ', "_"),
        ("cow_clean_newlines", '\\n', " "),
        ("cow_escape_slashes", '\\\\', "/"),
        ("cow_normalize_semi", ';', ","),
        ("cow_replace_pipe_comma", '|', ","),
    ]
    for i, (fn, from_ch, to_str) in enumerate(configs):
        spec = f"""Fix the dangling reference error (`E0515`) in `{fn}` while preserving zero-copy `Cow::Borrowed` when no replacement is needed:
```rust
use std::borrow::Cow;
pub fn {fn}<'a>(input: &'a str) -> Cow<'a, str>
```
If `input` does not contain `'{from_ch}'`, return `Cow::Borrowed(input)` without allocating. Otherwise replace every `'{from_ch}'` with `"{to_str}"` and return `Cow::Owned(...)`."""
        broken = f"""use std::borrow::Cow;

pub fn {fn}<'a>(input: &'a str) -> Cow<'a, str> {{
    if !input.contains('{from_ch}') {{
        return Cow::Borrowed(input);
    }}
    let replaced = input.replace('{from_ch}', "{to_str}");
    Cow::Borrowed(&replaced)
}}"""
        sol = f"""use std::borrow::Cow;

pub fn {fn}<'a>(input: &'a str) -> Cow<'a, str> {{
    if !input.contains('{from_ch}') {{
        Cow::Borrowed(input)
    }} else {{
        Cow::Owned(input.replace('{from_ch}', "{to_str}"))
    }}
}}"""
        tests = f"""let clean = {fn}("café_ok");
assert!(matches!(clean, std::borrow::Cow::Borrowed("café_ok")));
let dirty_in = format!("a{from_ch}b{from_ch}c");
let dirty = {fn}(&dirty_in);
assert!(matches!(dirty, std::borrow::Cow::Owned(_)));
assert_eq!(dirty.as_ref(), format!("a{to_str}b{to_str}c"));"""
        cases.append(_o(fam, i, "val", "lifetimes", fn, spec, broken, sol, tests))

    # =========================================================================
    # SUBGROUP 3C: MOVES, PARTIAL MOVES & USE-AFTER-MOVE (7 families: 6 train, 1 val)
    # =========================================================================

    # 15. own_move_vec_reuse_after_loop (TRAIN)
    fam = "own_move_vec_reuse_after_loop"
    configs = [
        ("total_chars_and_keep", "chars"),
        ("total_bytes_and_keep", "bytes"),
        ("count_nonempty_and_keep", "nonempty"),
        ("max_len_and_keep", "max_len"),
        ("sum_char_widths_return", "chars"),
        ("sum_byte_widths_return", "bytes"),
        ("tally_present_and_keep", "nonempty"),
        ("longest_width_and_keep", "max_len"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "chars":
            agg = "total += s.chars().count();"
            desc = "the total Unicode character count across all strings in `items`"
            exp_val = 6
        elif mode == "bytes":
            agg = "total += s.len();"
            desc = "the total UTF-8 byte count across all strings in `items`"
            exp_val = 7
        elif mode == "nonempty":
            agg = "if !s.is_empty() { total += 1; }"
            desc = "the count of non-empty strings in `items`"
            exp_val = 2
        else:
            agg = "total = total.max(s.chars().count());"
            desc = "the maximum Unicode character count among strings in `items`"
            exp_val = 4
        spec = f"""Fix the use-after-move error (`E0382`) in `{fn}` while preserving the exact return tuple `(usize, Vec<String>)`:
Compute {desc} and return `(metric, items)` with `items` intact in original order."""
        broken = f"""pub fn {fn}(items: Vec<String>) -> (usize, Vec<String>) {{
    let mut total = 0usize;
    for s in items {{
        {agg}
    }}
    (total, items)
}}"""
        sol = f"""pub fn {fn}(items: Vec<String>) -> (usize, Vec<String>) {{
    let mut total = 0usize;
    for s in &items {{
        {agg}
    }}
    (total, items)
}}"""
        tests = f"""let inp = vec!["café".to_string(), "".to_string(), "hi".to_string()];
let (m, back) = {fn}(inp.clone());
assert_eq!(m, {exp_val});
assert_eq!(back, inp);"""
        cases.append(_o(fam, i, "train", "moves", fn, spec, broken, sol, tests))

    # 16. own_move_out_of_borrowed_struct (TRAIN)
    fam = "own_move_out_of_borrowed_struct"
    configs = [
        ("take_buffered_logs", "LogSink"),
        ("drain_pending_tasks", "TaskQueue"),
        ("extract_queued_events", "EventBox"),
        ("flush_staged_lines", "LineStage"),
        ("harvest_collected_notes", "NotePad"),
        ("pop_all_messages", "Inbox"),
        ("clear_and_return_tags", "TagStore"),
        ("take_accumulated_items", "ItemBag"),
    ]
    for i, (fn, st) in enumerate(configs):
        spec = f"""Fix the move-out-of-borrowed-content error (`E0507`) in `{fn}` using `std::mem::take`:
```rust
pub struct {st} {{
    pub items: Vec<String>,
    pub flushes: usize,
}}
pub fn {fn}(store: &mut {st}) -> Vec<String>
```
Move and return all items currently in `store.items` (leaving `store.items` empty) and increment `store.flushes` by `1`."""
        broken = f"""pub struct {st} {{
    pub items: Vec<String>,
    pub flushes: usize,
}}

pub fn {fn}(store: &mut {st}) -> Vec<String> {{
    let out = store.items;
    store.items = Vec::new();
    store.flushes += 1;
    out
}}"""
        sol = f"""pub struct {st} {{
    pub items: Vec<String>,
    pub flushes: usize,
}}

pub fn {fn}(store: &mut {st}) -> Vec<String> {{
    let out = std::mem::take(&mut store.items);
    store.flushes += 1;
    out
}}"""
        tests = f"""let mut s = {st} {{ items: vec!["a".into(), "b".into()], flushes: 0 }};
assert_eq!({fn}(&mut s), vec!["a", "b"]);
assert!(s.items.is_empty());
assert_eq!(s.flushes, 1);"""
        cases.append(_o(fam, i, "train", "moves", fn, spec, broken, sol, tests))

    # 17. own_move_match_option_ref (TRAIN)
    fam = "own_move_match_option_ref"
    configs = [
        ("label_or_fallback_len", "len"),
        ("format_opt_label", "fmt"),
        ("resolve_opt_or_default", "clone_def"),
        ("inspect_res_msg_len", "res_len"),
        ("opt_trimmed_or_anon", "clone_def"),
        ("describe_opt_tag", "fmt"),
        ("measure_opt_chars", "len"),
        ("measure_res_chars", "res_len"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "len":
            sig = f"pub fn {fn}(opt: &Option<String>) -> usize"
            spec = f"Fix `E0507` in `{fn}`: return the Unicode character count of the inner string if `Some`, or `0` if `None`, without moving out of `&Option<String>`."
            broken = f"""{sig} {{
    match *opt {{
        Some(s) => s.chars().count(),
        None => 0,
    }}
}}"""
            sol = f"""{sig} {{
    match opt {{
        Some(s) => s.chars().count(),
        None => 0,
    }}
}}"""
            tests = f"""assert_eq!({fn}(&None), 0);
assert_eq!({fn}(&Some("café".into())), 4);"""
        elif mode == "fmt":
            sig = f"pub fn {fn}(opt: &Option<String>) -> String"
            spec = f'Fix `E0507` in `{fn}`: return `"val:<inner>"` if `Some`, or `"none"` if `None`.'
            broken = f"""{sig} {{
    match *opt {{
        Some(s) => format!("val:{{}}", s),
        None => "none".to_string(),
    }}
}}"""
            sol = f"""{sig} {{
    match opt.as_deref() {{
        Some(s) => format!("val:{{}}", s),
        None => "none".to_string(),
    }}
}}"""
            tests = f"""assert_eq!({fn}(&None), "none");
assert_eq!({fn}(&Some("ok".into())), "val:ok");"""
        elif mode == "clone_def":
            sig = f"pub fn {fn}(opt: &Option<String>, fallback: &str) -> String"
            spec = f"Fix `E0507` in `{fn}`: return the trimmed inner string if `Some` and non-empty after trimming, otherwise `fallback.to_string()`."
            broken = f"""{sig} {{
    match *opt {{
        Some(s) => {{
            let t = s.trim();
            if t.is_empty() {{ fallback.to_string() }} else {{ t.to_string() }}
        }}
        None => fallback.to_string(),
    }}
}}"""
            sol = f"""{sig} {{
    match opt.as_deref().map(str::trim) {{
        Some(t) if !t.is_empty() => t.to_string(),
        _ => fallback.to_string(),
    }}
}}"""
            tests = f"""assert_eq!({fn}(&Some("  hi  ".into()), "def"), "hi");
assert_eq!({fn}(&Some("   ".into()), "def"), "def");
assert_eq!({fn}(&None, "def"), "def");"""
        else:
            sig = f"pub fn {fn}(res: &Result<String, String>) -> usize"
            spec = f"Fix `E0507` in `{fn}`: return the Unicode char count of the `Ok` or `Err` string without moving out of `&Result<String, String>`."
            broken = f"""{sig} {{
    match *res {{
        Ok(s) => s.chars().count(),
        Err(e) => e.chars().count(),
    }}
}}"""
            sol = f"""{sig} {{
    match res {{
        Ok(s) => s.chars().count(),
        Err(e) => e.chars().count(),
    }}
}}"""
            tests = f"""assert_eq!({fn}(&Ok("café".into())), 4);
assert_eq!({fn}(&Err("🦀!".into())), 2);"""
        cases.append(_o(fam, i, "train", "moves", fn, spec, broken, sol, tests))

    # 18. own_move_closure_double_use (TRAIN)
    fam = "own_move_closure_double_use"
    configs = [
        ("prefix_all_and_report", ": "),
        ("decorate_with_tag", " -> "),
        ("join_with_header", "/"),
        ("annotate_lines_with_key", "="),
        ("stamp_entries_prefix", "::"),
        ("label_items_with_sep", " | "),
        ("prepend_scope_to_all", "."),
        ("attach_namespace_all", "::"),
    ]
    for i, (fn, sep) in enumerate(configs):
        spec = f"""Fix the use-after-move error (`E0382`) in `{fn}` while preserving exact output:
```rust
pub fn {fn}(prefix: String, items: &[&str]) -> (Vec<String>, String)
```
Format every item as `format!("{{}}{{}}{{}}", prefix, "{sep}", item)` and return `(formatted_items, prefix)` with `prefix` still owned and returned intact."""
        broken = f"""pub fn {fn}(prefix: String, items: &[&str]) -> (Vec<String>, String) {{
    let out = items
        .iter()
        .map(move |item| format!("{{}}{sep}{{}}", prefix, item))
        .collect();
    (out, prefix)
}}"""
        sol = f"""pub fn {fn}(prefix: String, items: &[&str]) -> (Vec<String>, String) {{
    let out = items
        .iter()
        .map(|item| format!("{{}}{sep}{{}}", prefix, item))
        .collect();
    (out, prefix)
}}"""
        tests = f"""let (v, p) = {fn}("ns".into(), &["a", "b"]);
assert_eq!(v, vec![format!("ns{sep}a"), format!("ns{sep}b")]);
assert_eq!(p, "ns");"""
        cases.append(_o(fam, i, "train", "moves", fn, spec, broken, sol, tests))

    # 19. own_move_partial_struct_destructure (TRAIN)
    fam = "own_move_partial_struct_destructure"
    configs = [
        ("PacketMeta", "summarize_packet"),
        ("JobSpec", "summarize_job"),
        ("UserNote", "summarize_note"),
        ("BuildArtifact", "summarize_artifact"),
        ("MetricSample", "summarize_sample"),
        ("ConfigEntry", "summarize_entry"),
        ("RouteInfo", "summarize_route"),
        ("AlertRecord", "summarize_alert"),
    ]
    for i, (st, fn) in enumerate(configs):
        spec = f"""Fix the partial-move error (`E0382`) in `{fn}` while preserving exact return value `(String, usize)`:
Extract `rec.name` and return `(rec.name, rec.score_with_len())` where `score_with_len(&self)` returns `self.name.chars().count() + self.weight`."""
        broken = f"""pub struct {st} {{
    pub name: String,
    pub weight: usize,
}}

impl {st} {{
    pub fn score_with_len(&self) -> usize {{
        self.name.chars().count() + self.weight
    }}
}}

pub fn {fn}(rec: {st}) -> (String, usize) {{
    let name = rec.name;
    let total = rec.score_with_len();
    (name, total)
}}"""
        sol = f"""pub struct {st} {{
    pub name: String,
    pub weight: usize,
}}

impl {st} {{
    pub fn score_with_len(&self) -> usize {{
        self.name.chars().count() + self.weight
    }}
}}

pub fn {fn}(rec: {st}) -> (String, usize) {{
    let total = rec.score_with_len();
    (rec.name, total)
}}"""
        tests = f"""let r = {st} {{ name: "café".into(), weight: 10 }};
assert_eq!({fn}(r), ("café".into(), 14));"""
        cases.append(_o(fam, i, "train", "moves", fn, spec, broken, sol, tests))

    # 20. own_move_vec_index_non_copy (TRAIN)
    fam = "own_move_vec_index_non_copy"
    configs = [
        ("extract_and_keep_order", "remove"),
        ("peek_owned_clone", "clone"),
        ("take_first_and_last_owned", "ends"),
        ("pop_at_index_ordered", "remove"),
        ("clone_at_index_safe", "clone"),
        ("first_last_strings_clone", "ends"),
        ("remove_ordered_slot", "remove"),
        ("copy_string_at_slot", "clone"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "remove":
            sig = f"pub fn {fn}(items: &mut Vec<String>, idx: usize) -> Option<String>"
            spec = f"Fix `E0507` in `{fn}`: if `idx < items.len()`, remove and return `items[idx]` while preserving the exact relative order of all remaining elements; otherwise return `None`."
            broken = f"""{sig} {{
    if idx >= items.len() {{ return None; }}
    let val = items[idx];
    items.remove(idx);
    Some(val)
}}"""
            sol = f"""{sig} {{
    if idx >= items.len() {{
        None
    }} else {{
        Some(items.remove(idx))
    }}
}}"""
            tests = f"""let mut v = vec!["a".into(), "b".into(), "c".into()];
assert_eq!({fn}(&mut v, 1), Some("b".into()));
assert_eq!(v, vec!["a", "c"]);
assert_eq!({fn}(&mut v, 5), None);"""
        elif mode == "clone":
            sig = f"pub fn {fn}(items: &[String], idx: usize) -> Option<String>"
            spec = f"Fix `E0507` in `{fn}`: return a cloned `Option<String>` at `idx` without moving out of the slice."
            broken = f"""{sig} {{
    if idx >= items.len() {{ return None; }}
    let val = items[idx];
    Some(val)
}}"""
            sol = f"""{sig} {{
    items.get(idx).cloned()
}}"""
            tests = f"""let v = vec!["x".into(), "y".into()];
assert_eq!({fn}(&v, 1), Some("y".into()));
assert_eq!({fn}(&v, 9), None);"""
        else:
            sig = f"pub fn {fn}(items: &[String]) -> Option<(String, String)>"
            spec = f"Fix `E0507` in `{fn}`: return `Some((first, last))` cloned from `items`, or `None` if empty."
            broken = f"""{sig} {{
    if items.is_empty() {{ return None; }}
    let a = items[0];
    let b = items[items.len() - 1];
    Some((a, b))
}}"""
            sol = f"""{sig} {{
    let a = items.first()?.clone();
    let b = items.last()?.clone();
    Some((a, b))
}}"""
            tests = f"""assert_eq!({fn}(&[]), None);
assert_eq!({fn}(&["only".into()]), Some(("only".into(), "only".into())));"""
        cases.append(_o(fam, i, "train", "moves", fn, spec, broken, sol, tests))

    # 21. own_move_loop_accumulator_consume (VAL)
    fam = "own_move_loop_accumulator_consume"
    configs = [
        ("build_joined_steps", ","),
        ("build_arrow_chain", " -> "),
        ("build_pipe_chain", " | "),
        ("build_slash_chain", "/"),
        ("trace_colon_chain", ":"),
        ("trace_dash_chain", "-"),
        ("format_semi_chain", "; "),
        ("format_plus_chain", " + "),
    ]
    for i, (fn, sep) in enumerate(configs):
        spec = f"""Fix the moved-in-previous-iteration error (`E0382`) in `{fn}` while preserving exact output:
```rust
pub fn {fn}(parts: &[&str]) -> String
```
Join non-empty trimmed elements of `parts` with `"{sep}"` in order (returning `""` if none remain)."""
        broken = f"""fn append_step(mut acc: String, part: &str) -> String {{
    if !acc.is_empty() {{
        acc.push_str("{sep}");
    }}
    acc.push_str(part);
    acc
}}

pub fn {fn}(parts: &[&str]) -> String {{
    let acc = String::new();
    let mut last = String::new();
    for &p in parts {{
        let t = p.trim();
        if !t.is_empty() {{
            last = append_step(acc, t);
        }}
    }}
    last
}}"""
        sol = f"""fn append_step(acc: &mut String, part: &str) {{
    if !acc.is_empty() {{
        acc.push_str("{sep}");
    }}
    acc.push_str(part);
}}

pub fn {fn}(parts: &[&str]) -> String {{
    let mut acc = String::new();
    for &p in parts {{
        let t = p.trim();
        if !t.is_empty() {{
            append_step(&mut acc, t);
        }}
    }}
    acc
}}"""
        tests = f"""assert_eq!({fn}(&["  ", ""]), "");
assert_eq!({fn}(&[" alpha ", "", "café", "  ", "end"]), format!("alpha{sep}café{sep}end"));"""
        cases.append(_o(fam, i, "val", "moves", fn, spec, broken, sol, tests))

    # =========================================================================
    # SUBGROUP 3D: CLOSURES (Fn/FnMut), MUTABILITY & TRAIT BOUNDS (7 families: 6 train, 1 val)
    # =========================================================================

    # 22. own_trait_fn_vs_fnmut_counter (TRAIN)
    fam = "own_trait_fn_vs_fnmut_counter"
    configs = [
        ("map_with_stateful_fn", "map"),
        ("filter_with_stateful_pred", "filter"),
        ("fold_with_observer", "for_each"),
        ("transform_in_place_fn", "inplace"),
        ("apply_stateful_mapper", "map"),
        ("select_stateful_predicate", "filter"),
        ("scan_and_invoke_cb", "for_each"),
        ("mutate_slice_via_cb", "inplace"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "map":
            spec = f"""Fix the `Fn` vs `FnMut` error in `{fn}` so callers can pass stateful closures mutating captured variables:
Apply `f` to each element in order and return the resulting `Vec<i64>`."""
            broken = f"""pub fn {fn}<F: Fn(i64) -> i64>(values: &[i64], f: F) -> Vec<i64> {{
    values.iter().map(|&v| f(v)).collect()
}}

pub fn run_stateful_demo(values: &[i64]) -> (Vec<i64>, i64) {{
    let mut running = 0i64;
    let out = {fn}(values, |v| {{
        running += v;
        running
    }});
    (out, running)
}}"""
            sol = f"""pub fn {fn}<F: FnMut(i64) -> i64>(values: &[i64], mut f: F) -> Vec<i64> {{
    values.iter().map(|&v| f(v)).collect()
}}

pub fn run_stateful_demo(values: &[i64]) -> (Vec<i64>, i64) {{
    let mut running = 0i64;
    let out = {fn}(values, |v| {{
        running += v;
        running
    }});
    (out, running)
}}"""
            tests = f"""assert_eq!(run_stateful_demo(&[1, 2, 3]), (vec![1, 3, 6], 6));"""
        elif mode == "filter":
            spec = f"""Fix the `Fn` vs `FnMut` error in `{fn}` so stateful predicates compile and run in exact element order."""
            broken = f"""pub fn {fn}<F: Fn(i64) -> bool>(values: &[i64], pred: F) -> Vec<i64> {{
    values.iter().copied().filter(|&v| pred(v)).collect()
}}

pub fn keep_first_n_positive(values: &[i64], limit: usize) -> Vec<i64> {{
    let mut kept = 0usize;
    {fn}(values, |v| {{
        if v > 0 && kept < limit {{
            kept += 1;
            true
        }} else {{
            false
        }}
    }})
}}"""
            sol = f"""pub fn {fn}<F: FnMut(i64) -> bool>(values: &[i64], mut pred: F) -> Vec<i64> {{
    values.iter().copied().filter(|&v| pred(v)).collect()
}}

pub fn keep_first_n_positive(values: &[i64], limit: usize) -> Vec<i64> {{
    let mut kept = 0usize;
    {fn}(values, |v| {{
        if v > 0 && kept < limit {{
            kept += 1;
            true
        }} else {{
            false
        }}
    }})
}}"""
            tests = f"""assert_eq!(keep_first_n_positive(&[-1, 5, 0, 3, 9], 2), vec![5, 3]);"""
        elif mode == "for_each":
            spec = f"""Fix the `Fn` vs `FnMut` error in `{fn}` so callback `cb` can mutate captured state as each element is visited."""
            broken = f"""pub fn {fn}<F: Fn(usize, i64)>(values: &[i64], cb: F) {{
    for (i, &v) in values.iter().enumerate() {{
        cb(i, v);
    }}
}}

pub fn collect_weighted_sum(values: &[i64]) -> i64 {{
    let mut total = 0i64;
    {fn}(values, |i, v| {{
        total = total.saturating_add((i as i64 + 1).saturating_mul(v));
    }});
    total
}}"""
            sol = f"""pub fn {fn}<F: FnMut(usize, i64)>(values: &[i64], mut cb: F) {{
    for (i, &v) in values.iter().enumerate() {{
        cb(i, v);
    }}
}}

pub fn collect_weighted_sum(values: &[i64]) -> i64 {{
    let mut total = 0i64;
    {fn}(values, |i, v| {{
        total = total.saturating_add((i as i64 + 1).saturating_mul(v));
    }});
    total
}}"""
            tests = f"""assert_eq!(collect_weighted_sum(&[10, 20, 30]), 140);"""
        else:
            spec = f"""Fix the `Fn` vs `FnMut` error in `{fn}` so `f` can mutate captured state while updating `values` in place."""
            broken = f"""pub fn {fn}<F: Fn(i64) -> i64>(values: &mut [i64], f: F) {{
    for v in values.iter_mut() {{
        *v = f(*v);
    }}
}}

pub fn apply_prefix_xor(values: &mut [i64]) {{
    let mut acc = 0i64;
    {fn}(values, |v| {{
        acc ^= v;
        acc
    }});
}}"""
            sol = f"""pub fn {fn}<F: FnMut(i64) -> i64>(values: &mut [i64], mut f: F) {{
    for v in values.iter_mut() {{
        *v = f(*v);
    }}
}}

pub fn apply_prefix_xor(values: &mut [i64]) {{
    let mut acc = 0i64;
    {fn}(values, |v| {{
        acc ^= v;
        acc
    }});
}}"""
            tests = f"""let mut a = vec![1, 3, 2];
apply_prefix_xor(&mut a);
assert_eq!(a, vec![1, 2, 0]);"""
        cases.append(_o(fam, i, "train", "traits_closures", fn, spec, broken, sol, tests))

    # 23. own_trait_generic_ord_clone (TRAIN)
    fam = "own_trait_generic_ord_clone"
    configs = [
        ("sorted_unique_asc", True),
        ("sorted_unique_desc", False),
        ("top_k_distinct_generic", False),
        ("bottom_k_distinct_generic", True),
        ("canonical_dedup_asc", True),
        ("canonical_dedup_desc", False),
        ("pick_largest_k_unique", False),
        ("pick_smallest_k_unique", True),
    ]
    for i, (fn, asc) in enumerate(configs):
        has_k = "_k_" in fn
        sort_stmt = "out.sort();" if asc else "out.sort_by(|a, b| b.cmp(a));"
        ord_w = "ascending" if asc else "descending"
        if has_k:
            sig_bad = f"pub fn {fn}<T>(items: &[T], k: usize) -> Vec<T>"
            sig_good = f"pub fn {fn}<T: Ord + Clone>(items: &[T], k: usize) -> Vec<T>"
            trunc = "\n    out.truncate(k);"
            spec = f"Add the missing generic trait bounds to `{fn}` so it returns up to `k` distinct elements sorted {ord_w}."
            tests = f"""assert_eq!({fn}(&[3, 1, 3, 2], 2), if {str(asc).lower()} {{ vec![1, 2] }} else {{ vec![3, 2] }});
assert_eq!({fn}(&["b", "a", "b"], 1), if {str(asc).lower()} {{ vec!["a"] }} else {{ vec!["b"] }});"""
        else:
            sig_bad = f"pub fn {fn}<T>(items: &[T]) -> Vec<T>"
            sig_good = f"pub fn {fn}<T: Ord + Clone>(items: &[T]) -> Vec<T>"
            trunc = ""
            spec = f"Add the missing generic trait bounds to `{fn}` so it returns all distinct elements sorted {ord_w}."
            tests = f"""assert_eq!({fn}(&[3, 1, 3, 2]), if {str(asc).lower()} {{ vec![1, 2, 3] }} else {{ vec![3, 2, 1] }});"""
        broken = f"""{sig_bad} {{
    let mut out = items.to_vec();
    {sort_stmt}
    out.dedup();{trunc}
    out
}}"""
        sol = f"""{sig_good} {{
    let mut out = items.to_vec();
    {sort_stmt}
    out.dedup();{trunc}
    out
}}"""
        cases.append(_o(fam, i, "train", "traits_closures", fn, spec, broken, sol, tests))

    # 24. own_trait_hashmap_key_bounds (TRAIN)
    fam = "own_trait_hashmap_key_bounds"
    configs = [
        ("generic_freq_sorted", True),
        ("generic_freq_desc_key_asc", False),
        ("generic_mode_min_key", True),
        ("generic_repeated_keys", True),
        ("tally_generic_items_asc", True),
        ("rank_generic_items_freq", False),
        ("most_common_generic", True),
        ("find_duplicates_generic", True),
    ]
    for i, (fn, asc_key) in enumerate(configs):
        if "mode" in fn or "most_common" in fn:
            sig_bad = f"pub fn {fn}<T>(items: &[T]) -> Option<T>"
            sig_good = f"pub fn {fn}<T: Eq + Hash + Ord + Clone>(items: &[T]) -> Option<T>"
            spec = f"Add the missing generic trait bounds to `{fn}`: return the most frequent item in `items`, breaking ties by smallest key (`None` if empty)."
            body = """    let mut counts: HashMap<T, usize> = HashMap::new();
    for item in items {
        *counts.entry(item.clone()).or_insert(0) += 1;
    }
    let mut pairs: Vec<(T, usize)> = counts.into_iter().collect();
    pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs.into_iter().next().map(|(k, _)| k)"""
            tests = f"""assert_eq!({fn}(&["b", "a", "b", "a"]), Some("a"));
assert_eq!({fn}(&Vec::<i32>::new()), None);"""
        elif "repeated" in fn or "duplicates" in fn:
            sig_bad = f"pub fn {fn}<T>(items: &[T]) -> Vec<T>"
            sig_good = f"pub fn {fn}<T: Eq + Hash + Ord + Clone>(items: &[T]) -> Vec<T>"
            spec = f"Add the missing generic trait bounds to `{fn}`: return all elements appearing at least twice, sorted ascending."
            body = """    let mut counts: HashMap<T, usize> = HashMap::new();
    for item in items {
        *counts.entry(item.clone()).or_insert(0) += 1;
    }
    let mut out: Vec<T> = counts.into_iter().filter(|(_, c)| *c >= 2).map(|(k, _)| k).collect();
    out.sort();
    out"""
            tests = f"""assert_eq!({fn}(&[3, 1, 2, 1, 3, 3]), vec![1, 3]);"""
        else:
            sig_bad = f"pub fn {fn}<T>(items: &[T]) -> Vec<(T, usize)>"
            sig_good = f"pub fn {fn}<T: Eq + Hash + Ord + Clone>(items: &[T]) -> Vec<(T, usize)>"
            sort_line = "pairs.sort_by(|a, b| a.0.cmp(&b.0));" if asc_key else "pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));"
            ord_d = "key ascending" if asc_key else "frequency descending, then key ascending"
            spec = f"Add the missing generic trait bounds to `{fn}`: return `(item, count)` pairs sorted by {ord_d}."
            body = f"""    let mut counts: HashMap<T, usize> = HashMap::new();
    for item in items {{
        *counts.entry(item.clone()).or_insert(0) += 1;
    }}
    let mut pairs: Vec<(T, usize)> = counts.into_iter().collect();
    {sort_line}
    pairs"""
            tests = f"""let got = {fn}(&["b", "a", "b"]);
assert_eq!(got, if {str(asc_key).lower()} {{ vec![("a", 1), ("b", 2)] }} else {{ vec![("b", 2), ("a", 1)] }});"""
        broken = f"""use std::collections::HashMap;
use std::hash::Hash;

{sig_bad} {{
{body}
}}"""
        sol = f"""use std::collections::HashMap;
use std::hash::Hash;

{sig_good} {{
{body}
}}"""
        cases.append(_o(fam, i, "train", "traits_closures", fn, spec, broken, sol, tests))

    # 25. own_trait_mut_binding_accumulate (TRAIN)
    fam = "own_trait_mut_binding_accumulate"
    configs = [
        ("add_offset_to_all", "add", 5),
        ("sub_offset_from_all", "sub", 3),
        ("negate_positive_only", "neg_pos", 0),
        ("cap_values_at_limit", "cap", 10),
        ("bump_entries_by_1", "add", 1),
        ("decay_entries_by_2", "sub", 2),
        ("flip_positive_signs", "neg_pos", 0),
        ("ceiling_entries_at_100", "cap", 100),
    ]
    for i, (fn, mode, arg) in enumerate(configs):
        if mode == "add":
            upd = f"*x = x.saturating_add({arg});"
            desc = f"add `{arg}` (saturating) to every element in place"
            t = f"let mut a = vec![1, -2]; {fn}(&mut a); assert_eq!(a, vec![1 + {arg}, -2 + {arg}]);"
        elif mode == "sub":
            upd = f"*x = x.saturating_sub({arg});"
            desc = f"subtract `{arg}` (saturating) from every element in place"
            t = f"let mut a = vec![5, 0]; {fn}(&mut a); assert_eq!(a, vec![5 - {arg}, -{arg}]);"
        elif mode == "neg_pos":
            upd = "if *x > 0 { *x = -*x; }"
            desc = "negate every strictly positive element in place (leaving `<= 0` unchanged)"
            t = f"let mut a = vec![-3, 0, 4]; {fn}(&mut a); assert_eq!(a, vec![-3, 0, -4]);"
        else:
            upd = f"if *x > {arg} {{ *x = {arg}; }}"
            desc = f"cap every element at `{arg}` in place"
            t = f"let mut a = vec![-1, {arg}, {arg} + 5]; {fn}(&mut a); assert_eq!(a, vec![-1, {arg}, {arg}]);"
        spec = f"""Fix the mutability error (`E0594`) in `{fn}` while preserving exact in-place mutation semantics:
{desc}."""
        broken = f"""pub fn {fn}(values: &mut [i64]) {{
    for x in values.iter() {{
        {upd}
    }}
}}"""
        sol = f"""pub fn {fn}(values: &mut [i64]) {{
    for x in values.iter_mut() {{
        {upd}
    }}
}}"""
        cases.append(_o(fam, i, "train", "traits_closures", fn, spec, broken, sol, t))

    # 26. own_trait_closure_capture_lifetime (TRAIN)
    fam = "own_trait_closure_capture_lifetime"
    configs = [
        ("make_affine_mapper", "affine"),
        ("make_threshold_checker", "thresh"),
        ("make_modulo_bucketer", "mod"),
        ("make_clamped_adder", "clamp_add"),
        ("build_linear_fn", "affine"),
        ("build_cutoff_pred", "thresh"),
        ("build_ring_mapper", "mod"),
        ("build_bounded_shift", "clamp_add"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "affine":
            sig = f"pub fn {fn}(slope: i64, bias: i64) -> impl Fn(i64) -> i64"
            spec = f"Fix the closure capture lifetime error (`E0373`) in `{fn}`: return a closure computing `x.saturating_mul(slope).saturating_add(bias)`."
            broken = f"""{sig} {{
    |x| x.saturating_mul(slope).saturating_add(bias)
}}"""
            sol = f"""{sig} {{
    move |x| x.saturating_mul(slope).saturating_add(bias)
}}"""
            tests = f"""let f = {fn}(3, -2);
assert_eq!(f(4), 10);
assert_eq!(f(-1), -5);"""
        elif mode == "thresh":
            sig = f"pub fn {fn}(lo: i64, hi: i64) -> impl Fn(i64) -> bool"
            spec = f"Fix `E0373` in `{fn}`: return a closure returning `true` iff `lo <= x && x <= hi`."
            broken = f"""{sig} {{
    |x| x >= lo && x <= hi
}}"""
            sol = f"""{sig} {{
    move |x| x >= lo && x <= hi
}}"""
            tests = f"""let p = {fn}(-2, 5);
assert!(p(-2) && p(5) && !p(6));"""
        elif mode == "mod":
            sig = f"pub fn {fn}(modulus: i64) -> impl Fn(i64) -> i64"
            spec = f"Fix `E0373` in `{fn}`: return a closure returning `x.rem_euclid(modulus)` when `modulus > 0`, or `0` otherwise."
            broken = f"""{sig} {{
    |x| if modulus > 0 {{ x.rem_euclid(modulus) }} else {{ 0 }}
}}"""
            sol = f"""{sig} {{
    move |x| if modulus > 0 {{ x.rem_euclid(modulus) }} else {{ 0 }}
}}"""
            tests = f"""let m = {fn}(7);
assert_eq!(m(-1), 6);
assert_eq!({fn}(0)(5), 0);"""
        else:
            sig = f"pub fn {fn}(delta: i64, lo: i64, hi: i64) -> impl Fn(i64) -> i64"
            spec = f"Fix `E0373` in `{fn}`: return a closure computing `x.saturating_add(delta).clamp(lo, hi)` (assuming `lo <= hi`)."
            broken = f"""{sig} {{
    |x| x.saturating_add(delta).clamp(lo, hi)
}}"""
            sol = f"""{sig} {{
    move |x| x.saturating_add(delta).clamp(lo, hi)
}}"""
            tests = f"""let f = {fn}(5, 0, 10);
assert_eq!(f(8), 10);
assert_eq!(f(-10), 0);"""
        cases.append(_o(fam, i, "train", "traits_closures", fn, spec, broken, sol, tests))

    # 27. own_trait_display_debug_format (TRAIN)
    fam = "own_trait_display_debug_format"
    configs = [
        ("join_display_comma", ", "),
        ("join_display_pipe", " | "),
        ("join_display_slash", "/"),
        ("join_display_arrow", " -> "),
        ("format_csv_items", ","),
        ("format_spaced_items", " "),
        ("format_semicolon_items", "; "),
        ("format_colon_items", ":"),
    ]
    for i, (fn, sep) in enumerate(configs):
        spec = f"""Fix the missing `std::fmt::Display` trait bound (`E0277`) in `{fn}`:
Format all elements of `items` using `Display` joined by `"{sep}"` (no trailing separator; empty slice returns `""`)."""
        broken = f"""use std::fmt::Write;

pub fn {fn}<T>(items: &[T]) -> String {{
    let mut out = String::new();
    for (i, item) in items.iter().enumerate() {{
        if i > 0 {{
            out.push_str("{sep}");
        }}
        let _ = write!(out, "{{}}", item);
    }}
    out
}}"""
        sol = f"""use std::fmt::{{Display, Write}};

pub fn {fn}<T: Display>(items: &[T]) -> String {{
    let mut out = String::new();
    for (i, item) in items.iter().enumerate() {{
        if i > 0 {{
            out.push_str("{sep}");
        }}
        let _ = write!(out, "{{}}", item);
    }}
    out
}}"""
        tests = f"""assert_eq!({fn}(&Vec::<i32>::new()), "");
assert_eq!({fn}(&[1, 2, 3]), format!("1{sep}2{sep}3"));
assert_eq!({fn}(&["α", "β"]), format!("α{sep}β"));"""
        cases.append(_o(fam, i, "train", "traits_closures", fn, spec, broken, sol, tests))

    # 28. own_trait_sort_key_fnmut_ref (VAL)
    fam = "own_trait_sort_key_fnmut_ref"
    configs = [
        ("filter_and_sort_asc", True, False),
        ("filter_and_sort_desc", False, False),
        ("filter_dedup_sort_asc", True, True),
        ("filter_dedup_sort_desc", False, True),
        ("select_ordered_asc", True, False),
        ("select_ordered_desc", False, False),
        ("select_unique_ordered_asc", True, True),
        ("select_unique_ordered_desc", False, True),
    ]
    for i, (fn, asc, dedup) in enumerate(configs):
        sort_stmt = "out.sort();" if asc else "out.sort_by(|a, b| b.cmp(a));"
        dd_stmt = "\n    out.dedup();" if dedup else ""
        ord_w = "ascending" if asc else "descending"
        dd_w = " and deduplicated" if dedup else ""
        spec = f"""Fix the closure and generic trait bounds in `{fn}` while preserving exact behavior:
Filter `items` using stateful predicate `pred: F` (called once per item in input order), clone matching items, sort {ord_w}{dd_w}, and return the `Vec<T>`."""
        broken = f"""pub fn {fn}<T, F>(items: &[T], pred: F) -> Vec<T>
where
    F: Fn(&T) -> bool,
{{
    let mut out = Vec::new();
    for item in items {{
        if pred(item) {{
            out.push(item.clone());
        }}
    }}
    {sort_stmt}{dd_stmt}
    out
}}

pub fn demo_{fn}(values: &[i64], limit: usize) -> Vec<i64> {{
    let mut seen = 0usize;
    {fn}(values, |&x| {{
        if x > 0 && seen < limit {{
            seen += 1;
            true
        }} else {{
            false
        }}
    }})
}}"""
        sol = f"""pub fn {fn}<T, F>(items: &[T], mut pred: F) -> Vec<T>
where
    T: Ord + Clone,
    F: FnMut(&T) -> bool,
{{
    let mut out = Vec::new();
    for item in items {{
        if pred(item) {{
            out.push(item.clone());
        }}
    }}
    {sort_stmt}{dd_stmt}
    out
}}

pub fn demo_{fn}(values: &[i64], limit: usize) -> Vec<i64> {{
    let mut seen = 0usize;
    {fn}(values, |&x| {{
        if x > 0 && seen < limit {{
            seen += 1;
            true
        }} else {{
            false
        }}
    }})
}}"""
        tests = f"""let got = demo_{fn}(&[3, -1, 1, 3, 2], 3);
let mut exp = vec![3, 1, 3];
{sort_stmt.replace("out.", "exp.")}{dd_stmt.replace("out.", "exp.")}
assert_eq!(got, exp);"""
        cases.append(_o(fam, i, "val", "traits_closures", fn, spec, broken, sol, tests))

    return cases
