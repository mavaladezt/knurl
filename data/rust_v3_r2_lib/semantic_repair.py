"""Semantic-repair families (42 families: 36 train + 6 val; 8 variants each = 288 train + 48 val = 336 cases).

Every buggy_code compiles cleanly with rustc AND fails unit tests; every solution_code compiles and passes all tests.
"""

from typing import List
from . import ProblemCase


def _s(
    fam: str, idx: int, split: str, topic: str, fn_name: str,
    spec: str, buggy: str, sol: str, tests: str, hint: str,
) -> ProblemCase:
    return ProblemCase(
        task_id=f"{fam}_{idx:02d}",
        family_id=fam,
        split=split,
        category="r2_semantic_repair",
        topic=topic,
        fn_name=fn_name,
        spec=spec.strip(),
        buggy_code=buggy.strip(),
        solution_code=sol.strip(),
        test_code=tests.strip(),
        failure_hint=hint.strip(),
    )


def build_semantic_repair() -> List[ProblemCase]:
    cases: List[ProblemCase] = []

    # =========================================================================
    # CLASS 1: OFF-BY-ONE BOUNDS & INDEXING (6 families: 5 train, 1 val)
    # =========================================================================

    # 1. sem_obo_window_max_sum (TRAIN)
    fam = "sem_obo_window_max_sum"
    configs = [
        ("max_window_sum", "max", True),
        ("min_window_sum", "min", True),
        ("max_window_product_sat", "max_prod", True),
        ("count_windows_above_sum", "count_gt", False),
        ("best_segment_total", "max", True),
        ("lowest_segment_total", "min", True),
        ("peak_sliding_sum", "max", True),
        ("trough_sliding_sum", "min", True),
    ]
    for i, (fn, mode, _opt) in enumerate(configs):
        if mode == "count_gt":
            sig = f"pub fn {fn}(values: &[i64], k: usize, limit: i64) -> usize"
            spec = f"Count contiguous windows of length `k` in `values` whose saturating sum is strictly greater than `limit`. Return `0` if `k == 0` or `k > values.len()`."
            buggy = f"""{sig} {{
    if k == 0 || k > values.len() {{
        return 0;
    }}
    let mut cnt = 0;
    for start in 0..(values.len() - k) {{
        let sum = values[start..start + k].iter().copied().fold(0i64, i64::saturating_add);
        if sum > limit {{
            cnt += 1;
        }}
    }}
    cnt
}}"""
            sol = f"""{sig} {{
    if k == 0 || k > values.len() {{
        return 0;
    }}
    values
        .windows(k)
        .filter(|w| w.iter().copied().fold(0i64, i64::saturating_add) > limit)
        .count()
}}"""
            tests = f"""assert_eq!({fn}(&[1, 2, 10], 2, 10), 1);
assert_eq!({fn}(&[5, 6], 2, 10), 1);
assert_eq!({fn}(&[], 2, 0), 0);"""
            hint = "Fails when the qualifying window is the final window (or when `k == values.len()`): loop `0..(values.len() - k)` skips the last window."
        elif mode == "max_prod":
            sig = f"pub fn {fn}(values: &[i64], k: usize) -> Option<i64>"
            spec = f"Return the maximum saturating product among all contiguous windows of length `k` in `values`. Return `None` if `k == 0` or `k > values.len()`."
            buggy = f"""{sig} {{
    if k == 0 || k > values.len() {{
        return None;
    }}
    let mut best = None;
    for start in 0..(values.len() - k) {{
        let prod = values[start..start + k].iter().copied().fold(1i64, i64::saturating_mul);
        best = Some(best.map_or(prod, |b: i64| b.max(prod)));
    }}
    best
}}"""
            sol = f"""{sig} {{
    if k == 0 || k > values.len() {{
        return None;
    }}
    values
        .windows(k)
        .map(|w| w.iter().copied().fold(1i64, i64::saturating_mul))
        .max()
}}"""
            tests = f"""assert_eq!({fn}(&[1, 2, 5, 6], 2), Some(30));
assert_eq!({fn}(&[3, 4], 2), Some(12));
assert_eq!({fn}(&[], 1), None);"""
            hint = "Misses the final window (and returns `None` when `k == values.len()`)."
        else:
            op_m = "max" if mode == "max" else "min"
            word = "maximum" if mode == "max" else "minimum"
            sig = f"pub fn {fn}(values: &[i64], k: usize) -> Option<i64>"
            spec = f"Return the {word} saturating sum among all contiguous windows of length `k` in `values`. Return `None` if `k == 0` or `k > values.len()`."
            buggy = f"""{sig} {{
    if k == 0 || k > values.len() {{
        return None;
    }}
    let mut best = None;
    for start in 0..(values.len() - k) {{
        let sum = values[start..start + k].iter().copied().fold(0i64, i64::saturating_add);
        best = Some(best.map_or(sum, |b: i64| b.{op_m}(sum)));
    }}
    best
}}"""
            sol = f"""{sig} {{
    if k == 0 || k > values.len() {{
        return None;
    }}
    values
        .windows(k)
        .map(|w| w.iter().copied().fold(0i64, i64::saturating_add))
        .{op_m}()
}}"""
            edge_vals = "[1, 1, 10, 10]" if mode == "max" else "[10, 10, -5, -5]"
            exp_val = 20 if mode == "max" else -10
            tests = f"""assert_eq!({fn}(&{edge_vals}, 2), Some({exp_val}));
assert_eq!({fn}(&[4, 5], 2), Some(9));
assert_eq!({fn}(&[], 1), None);"""
            hint = f"Loop `0..(values.len() - k)` omits the final window and returns `None` when `k == values.len()`."
        cases.append(_s(fam, i, "train", "off_by_one", fn, spec, buggy, sol, tests, hint))

    # 2. sem_obo_binary_search_first (TRAIN)
    fam = "sem_obo_binary_search_first"
    configs = [
        ("lower_bound_idx", "lower"),
        ("upper_bound_idx", "upper"),
        ("find_first_occurrence", "first_eq"),
        ("find_last_occurrence", "last_eq"),
        ("sorted_insert_left", "lower"),
        ("sorted_insert_right", "upper"),
        ("first_index_matching", "first_eq"),
        ("last_index_matching", "last_eq"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "lower":
            sig = f"pub fn {fn}(sorted: &[i64], target: i64) -> usize"
            spec = "Return the smallest index `i` in `0..=sorted.len()` where `sorted[i] >= target` (or `sorted.len()` if all elements are `< target`)."
            buggy = f"""{sig} {{
    if sorted.is_empty() {{ return 0; }}
    let (mut lo, mut hi) = (0usize, sorted.len() - 1);
    while lo < hi {{
        let mid = lo + (hi - lo) / 2;
        if sorted[mid] < target {{ lo = mid + 1; }} else {{ hi = mid; }}
    }}
    lo
}}"""
            sol = f"""{sig} {{
    sorted.partition_point(|&x| x < target)
}}"""
            tests = f"""assert_eq!({fn}(&[], 5), 0);
assert_eq!({fn}(&[1, 3, 5], 10), 3);
assert_eq!({fn}(&[1, 3, 3, 5], 3), 1);"""
            hint = "When `target` is greater than every element in `sorted`, returns `sorted.len() - 1` instead of `sorted.len()`."
        elif mode == "upper":
            sig = f"pub fn {fn}(sorted: &[i64], target: i64) -> usize"
            spec = "Return the smallest index `i` in `0..=sorted.len()` where `sorted[i] > target` (or `sorted.len()` if all elements are `<= target`)."
            buggy = f"""{sig} {{
    if sorted.is_empty() {{ return 0; }}
    let (mut lo, mut hi) = (0usize, sorted.len() - 1);
    while lo < hi {{
        let mid = lo + (hi - lo) / 2;
        if sorted[mid] <= target {{ lo = mid + 1; }} else {{ hi = mid; }}
    }}
    lo
}}"""
            sol = f"""{sig} {{
    sorted.partition_point(|&x| x <= target)
}}"""
            tests = f"""assert_eq!({fn}(&[], 5), 0);
assert_eq!({fn}(&[1, 3, 5], 5), 3);
assert_eq!({fn}(&[1, 3, 3, 5], 3), 3);"""
            hint = "When `target >= sorted.last()`, returns `sorted.len() - 1` instead of `sorted.len()`."
        elif mode == "first_eq":
            sig = f"pub fn {fn}(sorted: &[i64], target: i64) -> Option<usize>"
            spec = "In an ascending-sorted slice `sorted`, return the smallest index `i` with `sorted[i] == target`, or `None` if absent."
            buggy = f"""{sig} {{
    sorted.binary_search(&target).ok()
}}"""
            sol = f"""{sig} {{
    let idx = sorted.partition_point(|&x| x < target);
    if sorted.get(idx) == Some(&target) {{ Some(idx) }} else {{ None }}
}}"""
            tests = f"""assert_eq!({fn}(&[], 1), None);
assert_eq!({fn}(&[1, 2, 2, 2, 2, 2, 3], 2), Some(1));
assert_eq!({fn}(&[1, 2, 3], 4), None);"""
            hint = "`binary_search` returns an arbitrary matching index when duplicates exist, not the first index."
        else:
            sig = f"pub fn {fn}(sorted: &[i64], target: i64) -> Option<usize>"
            spec = "In an ascending-sorted slice `sorted`, return the largest index `i` with `sorted[i] == target`, or `None` if absent."
            buggy = f"""{sig} {{
    let idx = sorted.partition_point(|&x| x < target);
    if sorted.get(idx) == Some(&target) {{ Some(idx) }} else {{ None }}
}}"""
            sol = f"""{sig} {{
    let idx = sorted.partition_point(|&x| x <= target);
    if idx > 0 && sorted[idx - 1] == target {{ Some(idx - 1) }} else {{ None }}
}}"""
            tests = f"""assert_eq!({fn}(&[], 1), None);
assert_eq!({fn}(&[1, 2, 2, 2, 2, 2, 3], 2), Some(5));
assert_eq!({fn}(&[1, 2, 3], 4), None);"""
            hint = "Uses `partition_point(|&x| x < target)`, returning the FIRST occurrence of `target` instead of the LAST when duplicates exist."
        cases.append(_s(fam, i, "train", "off_by_one", fn, spec, buggy, sol, tests, hint))

    # 3. sem_obo_slice_tail_n (TRAIN)
    fam = "sem_obo_slice_tail_n"
    configs = [
        ("take_last_n_items", False),
        ("take_last_n_reversed", True),
        ("tail_slice_values", False),
        ("tail_slice_rev_order", True),
        ("recent_k_samples", False),
        ("recent_k_newest_first", True),
        ("suffix_window_items", False),
        ("suffix_window_rev", True),
    ]
    for i, (fn, rev) in enumerate(configs):
        rev_desc = " in reverse order (newest first)" if rev else " preserving original order"
        rev_bug = ".into_iter().rev().collect()" if rev else ""
        rev_fix = "slice.iter().copied().rev().collect()" if rev else "slice.to_vec()"
        spec = f"Return up to the last `n` elements of `values`{rev_desc}. Return empty if `n == 0` or `values` is empty; return all elements if `n >= values.len()`."
        buggy = f"""pub fn {fn}(values: &[i64], n: usize) -> Vec<i64> {{
    if n == 0 || values.is_empty() {{
        return Vec::new();
    }}
    let start = if n >= values.len() {{ 0 }} else {{ values.len() - n + 1 }};
    let out = values[start..].to_vec();
    out{rev_bug}
}}"""
        sol = f"""pub fn {fn}(values: &[i64], n: usize) -> Vec<i64> {{
    let start = values.len().saturating_sub(n);
    let slice = &values[start..];
    {rev_fix}
}}"""
        exp = "[5, 4, 3]" if rev else "[3, 4, 5]"
        tests = f"""assert_eq!({fn}(&[], 3), vec![]);
assert_eq!({fn}(&[1, 2, 3, 4, 5], 0), vec![]);
assert_eq!({fn}(&[1, 2, 3, 4, 5], 3), vec!{exp});
assert_eq!({fn}(&[1, 2], 5), if {str(rev).lower()} {{ vec![2, 1] }} else {{ vec![1, 2] }});"""
        hint = "Computes `values.len() - n + 1`, returning only `n - 1` elements when `0 < n < values.len()`."
        cases.append(_s(fam, i, "train", "off_by_one", fn, spec, buggy, sol, tests, hint))

    # 4. sem_obo_step_range_sum (TRAIN)
    fam = "sem_obo_step_range_sum"
    configs = [
        ("sum_stepped_inclusive", "sum"),
        ("count_stepped_inclusive", "count"),
        ("collect_stepped_inclusive", "vec"),
        ("sum_multiples_inclusive", "mult_sum"),
        ("total_arithmetic_grid", "sum"),
        ("tally_arithmetic_grid", "count"),
        ("list_arithmetic_grid", "vec"),
        ("sum_divisible_range", "mult_sum"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "sum":
            sig = f"pub fn {fn}(start: i64, end: i64, step: usize) -> i64"
            spec = "Sum `start, start + step, ...` up to and INCLUDING `end` using saturating addition. Return `0` if `step == 0` or `start > end`."
            buggy = f"""{sig} {{
    if step == 0 || start > end {{ return 0; }}
    (start..end).step_by(step).fold(0i64, i64::saturating_add)
}}"""
            sol = f"""{sig} {{
    if step == 0 || start > end {{ return 0; }}
    (start..=end).step_by(step).fold(0i64, i64::saturating_add)
}}"""
            tests = f"""assert_eq!({fn}(0, 10, 2), 30);
assert_eq!({fn}(5, 5, 1), 5);
assert_eq!({fn}(5, 2, 1), 0);"""
        elif mode == "count":
            sig = f"pub fn {fn}(start: i64, end: i64, step: usize) -> usize"
            spec = "Count values in `start, start + step, ...` up to and INCLUDING `end`. Return `0` if `step == 0` or `start > end`."
            buggy = f"""{sig} {{
    if step == 0 || start > end {{ return 0; }}
    (start..end).step_by(step).count()
}}"""
            sol = f"""{sig} {{
    if step == 0 || start > end {{ return 0; }}
    (start..=end).step_by(step).count()
}}"""
            tests = f"""assert_eq!({fn}(0, 10, 2), 6);
assert_eq!({fn}(5, 5, 3), 1);
assert_eq!({fn}(5, 2, 1), 0);"""
        elif mode == "vec":
            sig = f"pub fn {fn}(start: i64, end: i64, step: usize) -> Vec<i64>"
            spec = "Collect `start, start + step, ...` up to and INCLUDING `end`. Return empty if `step == 0` or `start > end`."
            buggy = f"""{sig} {{
    if step == 0 || start > end {{ return Vec::new(); }}
    (start..end).step_by(step).collect()
}}"""
            sol = f"""{sig} {{
    if step == 0 || start > end {{ return Vec::new(); }}
    (start..=end).step_by(step).collect()
}}"""
            tests = f"""assert_eq!({fn}(0, 6, 2), vec![0, 2, 4, 6]);
assert_eq!({fn}(3, 3, 1), vec![3]);"""
        else:
            sig = f"pub fn {fn}(lo: i64, hi: i64, div: i64) -> i64"
            spec = "Sum all integers `x` in the closed range `lo..=hi` divisible by `div` (`x % div == 0`). Return `0` if `div == 0` or `lo > hi`."
            buggy = f"""{sig} {{
    if div == 0 || lo > hi {{ return 0; }}
    (lo..hi).filter(|&x| x % div == 0).fold(0i64, i64::saturating_add)
}}"""
            sol = f"""{sig} {{
    if div == 0 || lo > hi {{ return 0; }}
    (lo..=hi).filter(|&x| x % div == 0).fold(0i64, i64::saturating_add)
}}"""
            tests = f"""assert_eq!({fn}(1, 6, 3), 9);
assert_eq!({fn}(6, 6, 3), 6);
assert_eq!({fn}(1, 6, 0), 0);"""
        hint = "Uses exclusive range `..` instead of inclusive `..=`, omitting `end`/`hi` when it lands on the boundary."
        cases.append(_s(fam, i, "train", "off_by_one", fn, spec, buggy, sol, tests, hint))

    # 5. sem_obo_prefix_match_len (TRAIN)
    fam = "sem_obo_prefix_match_len"
    configs = [
        ("common_prefix_elem_count", "prefix"),
        ("common_suffix_elem_count", "suffix"),
        ("leading_zero_elem_count", "lead_zero"),
        ("trailing_zero_elem_count", "trail_zero"),
        ("shared_head_length", "prefix"),
        ("shared_tail_length", "suffix"),
        ("count_prefix_zeros", "lead_zero"),
        ("count_suffix_zeros", "trail_zero"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "prefix":
            sig = f"pub fn {fn}(a: &[i64], b: &[i64]) -> usize"
            spec = "Return the number of matching elements at the start of slices `a` and `b`."
            buggy = f"""{sig} {{
    let n = a.len().min(b.len());
    if n == 0 {{ return 0; }}
    let mut i = 0;
    while i + 1 < n && a[i] == b[i] {{
        i += 1;
    }}
    i
}}"""
            sol = f"""{sig} {{
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}}"""
            tests = f"""assert_eq!({fn}(&[1, 2, 3], &[1, 2, 3]), 3);
assert_eq!({fn}(&[7], &[7]), 1);
assert_eq!({fn}(&[], &[1]), 0);"""
            hint = "Stops loop at `i + 1 < n`, undercounting by 1 when the entire shorter slice matches."
        elif mode == "suffix":
            sig = f"pub fn {fn}(a: &[i64], b: &[i64]) -> usize"
            spec = "Return the number of matching elements at the end of slices `a` and `b`."
            buggy = f"""{sig} {{
    let n = a.len().min(b.len());
    if n == 0 {{ return 0; }}
    let mut c = 0;
    while c + 1 < n && a[a.len() - 1 - c] == b[b.len() - 1 - c] {{
        c += 1;
    }}
    c
}}"""
            sol = f"""{sig} {{
    a.iter().rev().zip(b.iter().rev()).take_while(|(x, y)| x == y).count()
}}"""
            tests = f"""assert_eq!({fn}(&[1, 2, 3], &[1, 2, 3]), 3);
assert_eq!({fn}(&[7], &[7]), 1);
assert_eq!({fn}(&[], &[1]), 0);"""
            hint = "Stops at `c + 1 < n`, missing the final matching element when one slice is a suffix of the other."
        elif mode == "lead_zero":
            sig = f"pub fn {fn}(values: &[i64]) -> usize"
            spec = "Count consecutive `0` elements at the beginning of `values`."
            buggy = f"""{sig} {{
    if values.is_empty() {{ return 0; }}
    let mut i = 0;
    while i + 1 < values.len() && values[i] == 0 {{
        i += 1;
    }}
    i
}}"""
            sol = f"""{sig} {{
    values.iter().take_while(|&&x| x == 0).count()
}}"""
            tests = f"""assert_eq!({fn}(&[0, 0, 0]), 3);
assert_eq!({fn}(&[0]), 1);
assert_eq!({fn}(&[0, 1]), 1);"""
            hint = "Loop condition `i + 1 < values.len()` misses the final element when all elements are `0`."
        else:
            sig = f"pub fn {fn}(values: &[i64]) -> usize"
            spec = "Count consecutive `0` elements at the end of `values`."
            buggy = f"""{sig} {{
    if values.is_empty() {{ return 0; }}
    let mut c = 0;
    while c + 1 < values.len() && values[values.len() - 1 - c] == 0 {{
        c += 1;
    }}
    c
}}"""
            sol = f"""{sig} {{
    values.iter().rev().take_while(|&&x| x == 0).count()
}}"""
            tests = f"""assert_eq!({fn}(&[0, 0, 0]), 3);
assert_eq!({fn}(&[0]), 1);
assert_eq!({fn}(&[1, 0]), 1);"""
            hint = "Loop condition `c + 1 < values.len()` undercounts by 1 when the entire slice is zeros."
        cases.append(_s(fam, i, "train", "off_by_one", fn, spec, buggy, sol, tests, hint))

    # 6. sem_obo_matrix_diag_sum (VAL)
    fam = "sem_obo_matrix_diag_sum"
    configs = [
        ("sum_both_diagonals_unique", "sum"),
        ("count_nonzero_on_diagonals", "count_nz"),
        ("max_on_both_diagonals", "sum"),
        ("sum_border_cells_unique", "border"),
        ("total_cross_diagonals", "sum"),
        ("tally_positive_diagonals", "count_nz"),
        ("perimeter_cells_sum", "border"),
        ("frame_sum_unique_corners", "border"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "sum":
            sig = f"pub fn {fn}(mat: &[Vec<i64>]) -> i64"
            spec = "Given an `n x n` square matrix `mat`, sum all cells on the main diagonal and anti-diagonal, counting the center cell ONLY ONCE when `n` is odd. Return `0` for empty input."
            buggy = f"""{sig} {{
    let n = mat.len();
    let mut total = 0i64;
    for i in 0..n {{
        total = total.saturating_add(mat[i][i]);
        total = total.saturating_add(mat[i][n - 1 - i]);
    }}
    total
}}"""
            sol = f"""{sig} {{
    let n = mat.len();
    let mut total = 0i64;
    for i in 0..n {{
        total = total.saturating_add(mat[i][i]);
        let j = n - 1 - i;
        if j != i {{
            total = total.saturating_add(mat[i][j]);
        }}
    }}
    total
}}"""
            tests = f"""assert_eq!({fn}(&[]), 0);
assert_eq!({fn}(&[vec![7]]), 7);
assert_eq!({fn}(&[vec![1, 2, 3], vec![4, 5, 6], vec![7, 8, 9]]), 25);"""
            hint = "Double-counts the center cell `mat[n/2][n/2]` when `n` is odd."
        elif mode == "count_nz":
            sig = f"pub fn {fn}(mat: &[Vec<i64>]) -> usize"
            spec = "Count distinct cells on the main or anti-diagonal of square matrix `mat` whose value is strictly positive (`> 0`). Do not double-count the center cell for odd `n`."
            buggy = f"""{sig} {{
    let n = mat.len();
    let mut cnt = 0usize;
    for i in 0..n {{
        if mat[i][i] > 0 {{ cnt += 1; }}
        if mat[i][n - 1 - i] > 0 {{ cnt += 1; }}
    }}
    cnt
}}"""
            sol = f"""{sig} {{
    let n = mat.len();
    let mut cnt = 0usize;
    for i in 0..n {{
        if mat[i][i] > 0 {{ cnt += 1; }}
        let j = n - 1 - i;
        if j != i && mat[i][j] > 0 {{ cnt += 1; }}
    }}
    cnt
}}"""
            tests = f"""assert_eq!({fn}(&[]), 0);
assert_eq!({fn}(&[vec![5]]), 1);
assert_eq!({fn}(&[vec![1, 0, 1], vec![0, 2, 0], vec![1, 0, 0]]), 4);"""
            hint = "Double-counts the center cell when `n` is odd and `mat[n/2][n/2] > 0`."
        else:
            sig = f"pub fn {fn}(mat: &[Vec<i64>]) -> i64"
            spec = "Given a rectangular `rows x cols` matrix `mat`, sum all cells on the outer border (first/last row and first/last column), counting every cell at most once (including corners, 1-row, and 1-col matrices)."
            buggy = f"""{sig} {{
    if mat.is_empty() || mat[0].is_empty() {{ return 0; }}
    let r = mat.len();
    let c = mat[0].len();
    let mut s = 0i64;
    for j in 0..c {{ s += mat[0][j] + mat[r - 1][j]; }}
    for i in 0..r {{ s += mat[i][0] + mat[i][c - 1]; }}
    s
}}"""
            sol = f"""{sig} {{
    if mat.is_empty() || mat[0].is_empty() {{ return 0; }}
    let rows = mat.len();
    let cols = mat[0].len();
    let mut total = 0i64;
    for r in 0..rows {{
        for c in 0..cols {{
            if r == 0 || r + 1 == rows || c == 0 || c + 1 == cols {{
                total = total.saturating_add(mat[r][c]);
            }}
        }}
    }}
    total
}}"""
            tests = f"""assert_eq!({fn}(&[]), 0);
assert_eq!({fn}(&[vec![5]]), 5);
assert_eq!({fn}(&[vec![1, 2, 3], vec![4, 5, 6], vec![7, 8, 9]]), 40);"""
            hint = "Double-counts all 4 corners (and every cell in 1-row or 1-column matrices)."
        cases.append(_s(fam, i, "val", "off_by_one", fn, spec, buggy, sol, tests, hint))

    # =========================================================================
    # CLASS 2: INTEGER OVERFLOW / UNDERFLOW / SIGNEDNESS (6 families: 5 train, 1 val)
    # =========================================================================

    # 7. sem_ovf_abs_diff_i64 (TRAIN)
    fam = "sem_ovf_abs_diff_i64"
    configs = [
        ("max_adjacent_gap_u64", "adj_max"),
        ("total_adjacent_variation", "adj_sum"),
        ("max_span_range_u64", "span"),
        ("pair_abs_gap_u64", "pair"),
        ("largest_step_jump", "adj_max"),
        ("sum_step_distances", "adj_sum"),
        ("amplitude_u64", "span"),
        ("distance_between_i64", "pair"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "pair":
            sig = f"pub fn {fn}(a: i64, b: i64) -> u64"
            spec = "Return `|a - b|` as `u64` without ever overflowing, including for `(i64::MIN, i64::MAX)`."
            buggy = f"""{sig} {{
    (a - b).abs() as u64
}}"""
            sol = f"""{sig} {{
    a.abs_diff(b)
}}"""
            tests = f"""assert_eq!({fn}(i64::MIN, i64::MAX), u64::MAX);
assert_eq!({fn}(-3, 5), 8);"""
            hint = "`(a - b).abs()` panics with arithmetic overflow on `(i64::MIN, i64::MAX)`."
        elif mode == "span":
            sig = f"pub fn {fn}(values: &[i64]) -> Option<u64>"
            spec = "Return `Some(max - min)` as `u64` without overflow (`None` if empty)."
            buggy = f"""{sig} {{
    let mn = values.iter().copied().min()?;
    let mx = values.iter().copied().max()?;
    Some((mx - mn) as u64)
}}"""
            sol = f"""{sig} {{
    let mn = values.iter().copied().min()?;
    let mx = values.iter().copied().max()?;
    Some(mx.abs_diff(mn))
}}"""
            tests = f"""assert_eq!({fn}(&[]), None);
assert_eq!({fn}(&[i64::MIN, i64::MAX]), Some(u64::MAX));
assert_eq!({fn}(&[-2, 5, 1]), Some(7));"""
            hint = "`mx - mn` overflows `i64` when `mn = i64::MIN` and `mx = i64::MAX`."
        elif mode == "adj_max":
            sig = f"pub fn {fn}(values: &[i64]) -> Option<u64>"
            spec = "Return the maximum `|values[i+1] - values[i]|` as `u64` without overflow (`None` if fewer than 2 elements)."
            buggy = f"""{sig} {{
    values.windows(2).map(|w| (w[1] - w[0]).abs() as u64).max()
}}"""
            sol = f"""{sig} {{
    values.windows(2).map(|w| w[1].abs_diff(w[0])).max()
}}"""
            tests = f"""assert_eq!({fn}(&[1]), None);
assert_eq!({fn}(&[i64::MIN, i64::MAX]), Some(u64::MAX));"""
            hint = "`(w[1] - w[0]).abs()` overflows on extreme `i64` pairs."
        else:
            sig = f"pub fn {fn}(values: &[i64]) -> u128"
            spec = "Return the sum of `|values[i+1] - values[i]|` across all adjacent pairs as `u128` without overflow."
            buggy = f"""{sig} {{
    values.windows(2).map(|w| (w[1] - w[0]).abs() as u128).sum()
}}"""
            sol = f"""{sig} {{
    values.windows(2).map(|w| w[1].abs_diff(w[0]) as u128).sum()
}}"""
            tests = f"""assert_eq!({fn}(&[]), 0);
assert_eq!({fn}(&[i64::MIN, i64::MAX, i64::MIN]), (u64::MAX as u128) * 2);"""
            hint = "`(w[1] - w[0]).abs()` overflows `i64` before casting to `u128`."
        cases.append(_s(fam, i, "train", "overflow", fn, spec, buggy, sol, tests, hint))

    # 8. sem_ovf_mean_i64 (TRAIN)
    fam = "sem_ovf_mean_i64"
    configs = [
        ("floor_mean_i64", "floor"),
        ("trunc_mean_i64", "trunc"),
        ("midpoint_pair_i64", "mid"),
        ("mean_excluding_extremes", "trimmed"),
        ("safe_average_floor", "floor"),
        ("safe_average_trunc", "trunc"),
        ("average_two_i64", "mid"),
        ("trimmed_floor_mean", "trimmed"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "mid":
            sig = f"pub fn {fn}(a: i64, b: i64) -> i64"
            spec = "Compute `floor((a + b) / 2)` without ever overflowing `i64`."
            buggy = f"""{sig} {{
    (a + b).div_euclid(2)
}}"""
            sol = f"""{sig} {{
    ((a as i128 + b as i128).div_euclid(2)) as i64
}}"""
            tests = f"""assert_eq!({fn}(i64::MAX, i64::MAX), i64::MAX);
assert_eq!({fn}(i64::MIN, i64::MIN), i64::MIN);
assert_eq!({fn}(-3, -2), -3);"""
            hint = "`a + b` overflows `i64` for `(i64::MAX, i64::MAX)` and `(i64::MIN, i64::MIN)`."
        elif mode == "trimmed":
            sig = f"pub fn {fn}(values: &[i64]) -> Option<i64>"
            spec = "Drop one minimum and one maximum value from `values` and return the Euclidean floor average of the remaining elements (using `i128` accumulation). Return `None` if `values.len() < 3`."
            buggy = f"""{sig} {{
    if values.len() < 3 {{ return None; }}
    let mut v = values.to_vec();
    v.sort();
    let mid = &v[1..v.len() - 1];
    let sum: i64 = mid.iter().sum();
    Some(sum.div_euclid(mid.len() as i64))
}}"""
            sol = f"""{sig} {{
    if values.len() < 3 {{ return None; }}
    let mut v = values.to_vec();
    v.sort();
    let mid = &v[1..v.len() - 1];
    let sum: i128 = mid.iter().map(|&x| x as i128).sum();
    Some(sum.div_euclid(mid.len() as i128) as i64)
}}"""
            tests = f"""assert_eq!({fn}(&[1, 2]), None);
assert_eq!({fn}(&[0, i64::MAX, i64::MAX, i64::MAX]), Some(i64::MAX));"""
            hint = "Summing `mid` in `i64` overflows when elements are near `i64::MAX`."
        elif mode == "floor":
            sig = f"pub fn {fn}(values: &[i64]) -> Option<i64>"
            spec = "Compute the Euclidean floor average of `values` without intermediate overflow (`None` if empty)."
            buggy = f"""{sig} {{
    if values.is_empty() {{ return None; }}
    let sum: i64 = values.iter().sum();
    Some(sum.div_euclid(values.len() as i64))
}}"""
            sol = f"""{sig} {{
    if values.is_empty() {{ return None; }}
    let sum: i128 = values.iter().map(|&x| x as i128).sum();
    Some(sum.div_euclid(values.len() as i128) as i64)
}}"""
            tests = f"""assert_eq!({fn}(&[]), None);
assert_eq!({fn}(&[i64::MAX, i64::MAX]), Some(i64::MAX));
assert_eq!({fn}(&[-3, -2]), Some(-3));"""
            hint = "Summing `values` in `i64` overflows on `[i64::MAX, i64::MAX]`."
        else:
            sig = f"pub fn {fn}(values: &[i64]) -> Option<i64>"
            spec = "Compute the truncating-toward-zero integer average of `values` without intermediate overflow (`None` if empty)."
            buggy = f"""{sig} {{
    if values.is_empty() {{ return None; }}
    let sum: i64 = values.iter().sum();
    Some(sum / values.len() as i64)
}}"""
            sol = f"""{sig} {{
    if values.is_empty() {{ return None; }}
    let sum: i128 = values.iter().map(|&x| x as i128).sum();
    Some((sum / values.len() as i128) as i64)
}}"""
            tests = f"""assert_eq!({fn}(&[]), None);
assert_eq!({fn}(&[i64::MIN, i64::MIN]), Some(i64::MIN));
assert_eq!({fn}(&[-3, -2]), Some(-2));"""
            hint = "Summing `values` in `i64` overflows on `[i64::MIN, i64::MIN]`."
        cases.append(_s(fam, i, "train", "overflow", fn, spec, buggy, sol, tests, hint))

    # 9. sem_ovf_usize_sub_empty (TRAIN)
    fam = "sem_ovf_usize_sub_empty"
    configs = [
        ("count_strict_increases", ">"),
        ("count_strict_decreases", "<"),
        ("count_adjacent_equals", "=="),
        ("count_adjacent_changes", "!="),
        ("is_nondecreasing_slice", ">="),
        ("is_nonincreasing_slice", "<="),
        ("count_step_rises", ">"),
        ("count_step_drops", "<"),
    ]
    for i, (fn, op) in enumerate(configs):
        is_bool = fn.startswith("is_")
        if is_bool:
            sig = f"pub fn {fn}(values: &[i64]) -> bool"
            spec = f"Return `true` iff every adjacent pair satisfies `values[i + 1] {op} values[i]` (returns `true` for empty and 1-element slices)."
            buggy = f"""{sig} {{
    for i in 0..values.len() - 1 {{
        if !(values[i + 1] {op} values[i]) {{
            return false;
        }}
    }}
    true
}}"""
            sol = f"""{sig} {{
    values.windows(2).all(|w| w[1] {op} w[0])
}}"""
            tests = f"""assert!({fn}(&[]));
assert!({fn}(&[5]));
assert!({fn}(&[3, 3, 3]));"""
        else:
            sig = f"pub fn {fn}(values: &[i64]) -> usize"
            spec = f"Count adjacent indices `i` where `values[i + 1] {op} values[i]` (returns `0` for empty or 1-element slices)."
            buggy = f"""{sig} {{
    let mut cnt = 0;
    for i in 0..values.len() - 1 {{
        if values[i + 1] {op} values[i] {{
            cnt += 1;
        }}
    }}
    cnt
}}"""
            sol = f"""{sig} {{
    values.windows(2).filter(|w| w[1] {op} w[0]).count()
}}"""
            tests = f"""assert_eq!({fn}(&[]), 0);
assert_eq!({fn}(&[1]), 0);
let _ = {fn}(&[1, 2, 2, 1]);"""
        hint = "`values.len() - 1` underflows `usize` and panics when `values` is empty (`&[]`)."
        cases.append(_s(fam, i, "train", "overflow", fn, spec, buggy, sol, tests, hint))

    # 10. sem_ovf_checked_mul_chain (TRAIN)
    fam = "sem_ovf_checked_mul_chain"
    configs = [
        ("checked_slice_product", "prod"),
        ("checked_power_i64", "pow"),
        ("checked_rect_area_u64", "area"),
        ("checked_cubic_volume_u64", "vol"),
        ("safe_factorial_u64", "fact"),
        ("checked_compound_scale", "prod"),
        ("checked_int_exp_i64", "pow"),
        ("safe_u64_factorial", "fact"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "prod":
            sig = f"pub fn {fn}(values: &[i64]) -> Option<i64>"
            spec = "Compute the product of `values` using checked `i64` multiplication, returning `Some(1)` for empty input and `None` on overflow."
            buggy = f"""{sig} {{
    let mut acc = 1i64;
    for &v in values {{
        acc *= v;
    }}
    Some(acc)
}}"""
            sol = f"""{sig} {{
    let mut acc = 1i64;
    for &v in values {{
        acc = acc.checked_mul(v)?;
    }}
    Some(acc)
}}"""
            tests = f"""assert_eq!({fn}(&[]), Some(1));
assert_eq!({fn}(&[2, -3, 4]), Some(-24));
assert_eq!({fn}(&[i64::MAX, 2]), None);"""
            hint = "Uses unchecked `acc *= v` which panics on overflow instead of returning `None`."
        elif mode == "pow":
            sig = f"pub fn {fn}(base: i64, exp: u32) -> Option<i64>"
            spec = "Compute `base^exp` in `i64`, returning `None` on overflow."
            buggy = f"""{sig} {{
    Some(base.pow(exp))
}}"""
            sol = f"""{sig} {{
    base.checked_pow(exp)
}}"""
            tests = f"""assert_eq!({fn}(2, 10), Some(1024));
assert_eq!({fn}(10, 25), None);"""
            hint = "`base.pow(exp)` panics on overflow instead of returning `None`."
        elif mode == "area":
            sig = f"pub fn {fn}(w: u64, h: u64) -> Option<u64>"
            spec = "Return `Some(w * h)` or `None` on `u64` overflow."
            buggy = f"""{sig} {{
    Some(w * h)
}}"""
            sol = f"""{sig} {{
    w.checked_mul(h)
}}"""
            tests = f"""assert_eq!({fn}(3, 4), Some(12));
assert_eq!({fn}(u64::MAX, 2), None);"""
            hint = "Uses unchecked `w * h` which panics on overflow."
        elif mode == "vol":
            sig = f"pub fn {fn}(w: u64, h: u64, d: u64) -> Option<u64>"
            spec = "Return `Some(w * h * d)` or `None` on `u64` overflow."
            buggy = f"""{sig} {{
    Some(w * h * d)
}}"""
            sol = f"""{sig} {{
    w.checked_mul(h)?.checked_mul(d)
}}"""
            tests = f"""assert_eq!({fn}(2, 3, 4), Some(24));
assert_eq!({fn}(u64::MAX, 2, 1), None);"""
            hint = "Uses unchecked multiplication which panics on overflow."
        else:
            sig = f"pub fn {fn}(n: u64) -> Option<u64>"
            spec = "Compute `n!` in `u64`, returning `None` if it overflows `u64`."
            buggy = f"""{sig} {{
    let mut acc = 1u64;
    for i in 2..=n {{
        acc *= i;
    }}
    Some(acc)
}}"""
            sol = f"""{sig} {{
    let mut acc = 1u64;
    for i in 2..=n {{
        acc = acc.checked_mul(i)?;
    }}
    Some(acc)
}}"""
            tests = f"""assert_eq!({fn}(0), Some(1));
assert_eq!({fn}(20), Some(2_432_902_008_176_640_000));
assert_eq!({fn}(21), None);"""
            hint = "`acc *= i` overflows and panics for `n >= 21` instead of returning `None`."
        cases.append(_s(fam, i, "train", "overflow", fn, spec, buggy, sol, tests, hint))

    # 11. sem_ovf_neg_mod_bucket (TRAIN)
    fam = "sem_ovf_neg_mod_bucket"
    configs = [
        ("wrap_ring_index", 10),
        ("hour_of_day_signed", 24),
        ("weekday_offset_signed", 7),
        ("minute_of_hour_signed", 60),
        ("degree_mod_360", 360),
        ("bucket_mod_16", 16),
        ("phase_mod_12", 12),
        ("slot_mod_8", 8),
    ]
    for i, (fn, m) in enumerate(configs):
        sig = f"pub fn {fn}(x: i64) -> usize"
        spec = f"Map any signed integer `x` into its canonical Euclidean remainder in `0..{m}` (for example, `-1` maps to `{m - 1}`)."
        buggy = f"""{sig} {{
    (x % {m}) as usize
}}"""
        sol = f"""{sig} {{
    x.rem_euclid({m}) as usize
}}"""
        tests = f"""assert_eq!({fn}(0), 0);
assert_eq!({fn}(-1), {m - 1});
assert_eq!({fn}(-{m} - 1), {m - 1});"""
        hint = "Rust's `%` operator keeps the sign of the dividend, so `(-1 % m) as usize` wraps to `usize::MAX`!"
        cases.append(_s(fam, i, "train", "overflow", fn, spec, buggy, sol, tests, hint))

    # 12. sem_ovf_i64_min_negate (VAL)
    fam = "sem_ovf_i64_min_negate"
    configs = [
        ("max_abs_magnitude", "max_abs"),
        ("sum_abs_magnitudes", "sum_abs"),
        ("safe_negate_i64", "neg"),
        ("count_even_abs_values", "even_abs"),
        ("largest_magnitude_u64", "max_abs"),
        ("total_magnitude_u128", "sum_abs"),
        ("checked_invert_sign", "neg"),
        ("min_abs_magnitude", "min_abs"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "max_abs":
            sig = f"pub fn {fn}(values: &[i64]) -> Option<u64>"
            spec = "Return the maximum absolute value in `values` as `u64` (handling `i64::MIN` safely without overflow). Return `None` for empty slices."
            buggy = f"""{sig} {{
    values.iter().map(|&v| v.abs() as u64).max()
}}"""
            sol = f"""{sig} {{
    values.iter().map(|&v| v.unsigned_abs()).max()
}}"""
            tests = f"""assert_eq!({fn}(&[]), None);
assert_eq!({fn}(&[i64::MIN, 5]), Some(1u64 << 63));"""
            hint = "`i64::MIN.abs()` panics with overflow; use `v.unsigned_abs()`."
        elif mode == "min_abs":
            sig = f"pub fn {fn}(values: &[i64]) -> Option<u64>"
            spec = "Return the minimum absolute value in `values` as `u64`, handling `i64::MIN` safely (`None` if empty)."
            buggy = f"""{sig} {{
    values.iter().map(|&v| v.abs() as u64).min()
}}"""
            sol = f"""{sig} {{
    values.iter().map(|&v| v.unsigned_abs()).min()
}}"""
            tests = f"""assert_eq!({fn}(&[]), None);
assert_eq!({fn}(&[i64::MIN]), Some(1u64 << 63));"""
            hint = "`i64::MIN.abs()` panics with overflow; use `v.unsigned_abs()`."
        elif mode == "sum_abs":
            sig = f"pub fn {fn}(values: &[i64]) -> u128"
            spec = "Return the sum of absolute values in `values` as `u128`, handling `i64::MIN` safely."
            buggy = f"""{sig} {{
    values.iter().map(|&v| v.abs() as u128).sum()
}}"""
            sol = f"""{sig} {{
    values.iter().map(|&v| v.unsigned_abs() as u128).sum()
}}"""
            tests = f"""assert_eq!({fn}(&[]), 0);
assert_eq!({fn}(&[i64::MIN, -1]), (1u128 << 63) + 1);"""
            hint = "`i64::MIN.abs()` panics on overflow before widening to `u128`."
        elif mode == "neg":
            sig = f"pub fn {fn}(x: i64) -> Option<i64>"
            spec = "Return `Some(-x)` if `-x` fits in `i64`, or `None` for `i64::MIN`."
            buggy = f"""{sig} {{
    Some(-x)
}}"""
            sol = f"""{sig} {{
    x.checked_neg()
}}"""
            tests = f"""assert_eq!({fn}(5), Some(-5));
assert_eq!({fn}(i64::MIN), None);"""
            hint = "`-i64::MIN` panics with overflow instead of returning `None`."
        else:
            sig = f"pub fn {fn}(values: &[i64]) -> usize"
            spec = "Count elements in `values` whose absolute value is even, handling `i64::MIN` without overflow."
            buggy = f"""{sig} {{
    values.iter().filter(|&&v| v.abs() % 2 == 0).count()
}}"""
            sol = f"""{sig} {{
    values.iter().filter(|&&v| v.unsigned_abs() % 2 == 0).count()
}}"""
            tests = f"""assert_eq!({fn}(&[i64::MIN, -3, 0, 2]), 3);"""
            hint = "`i64::MIN.abs()` panics with overflow."
        cases.append(_s(fam, i, "val", "overflow", fn, spec, buggy, sol, tests, hint))

    # =========================================================================
    # CLASS 3: UNICODE BYTE-VS-CHAR INDEXING (6 families: 5 train, 1 val)
    # =========================================================================

    # 13. sem_uni_truncate_chars (TRAIN)
    fam = "sem_uni_truncate_chars"
    configs = [
        ("head_n_chars", False, ""),
        ("head_n_chars_dots", True, "..."),
        ("clip_n_scalars", False, ""),
        ("clip_n_scalars_ell", True, "…"),
        ("preview_chars_plain", False, ""),
        ("preview_chars_tilde", True, "~"),
        ("prefix_k_chars", False, ""),
        ("prefix_k_chars_mark", True, ".."),
    ]
    for i, (fn, add_s, suf) in enumerate(configs):
        if not add_s:
            sig = f"pub fn {fn}(s: &str, max_chars: usize) -> String"
            spec = "Return the first `max_chars` Unicode characters of `s` (or all of `s` if it has `<= max_chars` characters), never panicking on multi-byte UTF-8."
            buggy = f"""{sig} {{
    if s.len() <= max_chars {{
        s.to_string()
    }} else {{
        s[..max_chars].to_string()
    }}
}}"""
            sol = f"""{sig} {{
    s.chars().take(max_chars).collect()
}}"""
            tests = f"""assert_eq!({fn}("café🚀", 4), "café");
assert_eq!({fn}("日本語", 2), "日本");
assert_eq!({fn}("", 3), "");"""
        else:
            sig = f"pub fn {fn}(s: &str, max_chars: usize) -> String"
            spec = f'If `s` has `<= max_chars` Unicode characters, return `s.to_string()`. Otherwise return the first `max_chars` Unicode characters followed by `"{suf}"`.'
            buggy = f"""{sig} {{
    if s.len() <= max_chars {{
        s.to_string()
    }} else {{
        format!("{{}}{suf}", &s[..max_chars])
    }}
}}"""
            sol = f"""{sig} {{
    if s.chars().count() <= max_chars {{
        s.to_string()
    }} else {{
        let mut out: String = s.chars().take(max_chars).collect();
        out.push_str("{suf}");
        out
    }}
}}"""
            tests = f"""assert_eq!({fn}("café", 4), "café");
assert_eq!({fn}("日本語a", 2), "日本{suf}");"""
        hint = "Slices `&s[..max_chars]` by raw UTF-8 byte offset, panicking inside multi-byte characters and counting bytes instead of `char`s."
        cases.append(_s(fam, i, "train", "unicode", fn, spec, buggy, sol, tests, hint))

    # 14. sem_uni_char_len_filter (TRAIN)
    fam = "sem_uni_char_len_filter"
    configs = [
        ("filter_short_unicode_words", "<="),
        ("filter_long_unicode_words", ">="),
        ("count_exact_char_len", "=="),
        ("max_char_length_str", "max"),
        ("keep_within_char_limit", "<="),
        ("keep_above_char_floor", ">="),
        ("tally_char_width_match", "=="),
        ("longest_unicode_len", "max"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "max":
            sig = f"pub fn {fn}(items: &[&str]) -> usize"
            spec = "Return the maximum Unicode character count (`chars().count()`) among strings in `items` (`0` if empty)."
            buggy = f"""{sig} {{
    items.iter().map(|s| s.len()).max().unwrap_or(0)
}}"""
            sol = f"""{sig} {{
    items.iter().map(|s| s.chars().count()).max().unwrap_or(0)
}}"""
            tests = f"""assert_eq!({fn}(&[]), 0);
assert_eq!({fn}(&["café", "日本語", "hi"]), 4);"""
        elif mode == "==":
            sig = f"pub fn {fn}(items: &[&str], target_chars: usize) -> usize"
            spec = "Count strings in `items` whose Unicode character count (`chars().count()`) equals `target_chars`."
            buggy = f"""{sig} {{
    items.iter().filter(|s| s.len() == target_chars).count()
}}"""
            sol = f"""{sig} {{
    items.iter().filter(|s| s.chars().count() == target_chars).count()
}}"""
            tests = f"""assert_eq!({fn}(&["café", "abcd", "🦀🚀🔥✨"], 4), 3);"""
        else:
            sig = f"pub fn {fn}(items: &[&str], limit: usize) -> Vec<String>"
            spec = f"Return strings in `items` whose Unicode character count (`chars().count()`) is `{mode} limit`, preserving order."
            buggy = f"""{sig} {{
    items.iter().filter(|s| s.len() {mode} limit).map(|s| s.to_string()).collect()
}}"""
            sol = f"""{sig} {{
    items.iter().filter(|s| s.chars().count() {mode} limit).map(|s| s.to_string()).collect()
}}"""
            if mode == "<=":
                tests = f"""assert_eq!({fn}(&["café", "日本語", "abcdef"], 4), vec!["café", "日本語"]);"""
            else:
                tests = f"""assert_eq!({fn}(&["éé", "abcd", "🚀🔥"], 4), vec!["abcd"]);"""
        hint = "Uses `s.len()` (UTF-8 byte count) instead of `s.chars().count()` (Unicode character count)."
        cases.append(_s(fam, i, "train", "unicode", fn, spec, buggy, sol, tests, hint))

    # 15. sem_uni_reverse_bytes_vs_chars (TRAIN)
    fam = "sem_uni_reverse_bytes_vs_chars"
    configs = [
        ("mirror_utf8_text", "rev"),
        ("is_utf8_mirror", "pal"),
        ("reverse_non_ws_utf8", "rev_nows"),
        ("mirror_words_utf8", "rev_words"),
        ("flip_utf8_chars", "rev"),
        ("check_unicode_symmetric", "pal"),
        ("reverse_trimmed_utf8", "rev_nows"),
        ("flip_each_word_utf8", "rev_words"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "rev":
            sig = f"pub fn {fn}(s: &str) -> String"
            spec = "Reverse the Unicode characters of `s` cleanly without corrupting multi-byte UTF-8."
            buggy = f"""{sig} {{
    s.bytes().rev().map(|b| b as char).collect()
}}"""
            sol = f"""{sig} {{
    s.chars().rev().collect()
}}"""
            tests = f"""assert_eq!({fn}("café🦀"), "🦀éfac");"""
        elif mode == "pal":
            sig = f"pub fn {fn}(s: &str) -> bool"
            spec = "Return `true` iff `s` reads identically forward and backward by Unicode `char`s."
            buggy = f"""{sig} {{
    s.bytes().eq(s.bytes().rev())
}}"""
            sol = f"""{sig} {{
    s.chars().eq(s.chars().rev())
}}"""
            tests = f"""assert!({fn}("éaé"));
assert!({fn}("🦀"));
assert!(!{fn}("café"));"""
        elif mode == "rev_nows":
            sig = f"pub fn {fn}(s: &str) -> String"
            spec = "Trim surrounding whitespace from `s` and reverse its Unicode characters."
            buggy = f"""{sig} {{
    s.trim().bytes().rev().map(|b| b as char).collect()
}}"""
            sol = f"""{sig} {{
    s.trim().chars().rev().collect()
}}"""
            tests = f"""assert_eq!({fn}("  日本語  "), "語本日");"""
        else:
            sig = f"pub fn {fn}(s: &str) -> String"
            spec = "Split `s` on ASCII spaces `' '`, reverse each token's Unicode characters, and rejoin with `' '`."
            buggy = f"""{sig} {{
    s.split(' ')
        .map(|w| w.bytes().rev().map(|b| b as char).collect::<String>())
        .collect::<Vec<_>>()
        .join(" ")
}}"""
            sol = f"""{sig} {{
    s.split(' ')
        .map(|w| w.chars().rev().collect::<String>())
        .collect::<Vec<_>>()
        .join(" ")
}}"""
            tests = f"""assert_eq!({fn}("café 🦀ok"), "éfac ko🦀");"""
        hint = "Operates on raw UTF-8 `bytes()` instead of Unicode `chars()`, corrupting multi-byte characters."
        cases.append(_s(fam, i, "train", "unicode", fn, spec, buggy, sol, tests, hint))

    # 16. sem_uni_nth_char_index (TRAIN)
    fam = "sem_uni_nth_char_index"
    configs = [
        ("char_at_index", "nth"),
        ("last_unicode_char", "last"),
        ("char_from_end", "rev_nth"),
        ("first_and_last_char", "ends"),
        ("get_scalar_at", "nth"),
        ("peek_final_scalar", "last"),
        ("get_scalar_from_back", "rev_nth"),
        ("boundary_chars_pair", "ends"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "nth":
            sig = f"pub fn {fn}(s: &str, idx: usize) -> Option<char>"
            spec = "Return the `idx`-th Unicode character (0-indexed) of `s`, or `None` if out of bounds."
            buggy = f"""{sig} {{
    s.as_bytes().get(idx).map(|&b| b as char)
}}"""
            sol = f"""{sig} {{
    s.chars().nth(idx)
}}"""
            tests = f"""assert_eq!({fn}("é🚀z", 1), Some('🚀'));
assert_eq!({fn}("é🚀z", 2), Some('z'));
assert_eq!({fn}("é", 1), None);"""
        elif mode == "last":
            sig = f"pub fn {fn}(s: &str) -> Option<char>"
            spec = "Return the last Unicode character of `s`, or `None` if empty."
            buggy = f"""{sig} {{
    s.as_bytes().last().map(|&b| b as char)
}}"""
            sol = f"""{sig} {{
    s.chars().next_back()
}}"""
            tests = f"""assert_eq!({fn}(""), None);
assert_eq!({fn}("café"), Some('é'));"""
        elif mode == "rev_nth":
            sig = f"pub fn {fn}(s: &str, rev_idx: usize) -> Option<char>"
            spec = "Return the `rev_idx`-th Unicode character from the end of `s` (`0` = last char), or `None`."
            buggy = f"""{sig} {{
    let bs = s.as_bytes();
    if rev_idx >= bs.len() {{ return None; }}
    Some(bs[bs.len() - 1 - rev_idx] as char)
}}"""
            sol = f"""{sig} {{
    s.chars().rev().nth(rev_idx)
}}"""
            tests = f"""assert_eq!({fn}("aé🦀", 0), Some('🦀'));
assert_eq!({fn}("aé🦀", 1), Some('é'));"""
        else:
            sig = f"pub fn {fn}(s: &str) -> Option<(char, char)>"
            spec = "Return `Some((first_char, last_char))` of `s`, or `None` if empty."
            buggy = f"""{sig} {{
    let bs = s.as_bytes();
    if bs.is_empty() {{ return None; }}
    Some((bs[0] as char, bs[bs.len() - 1] as char))
}}"""
            sol = f"""{sig} {{
    let first = s.chars().next()?;
    let last = s.chars().next_back()?;
    Some((first, last))
}}"""
            tests = f"""assert_eq!({fn}(""), None);
assert_eq!({fn}("é🦀"), Some(('é', '🦀')));"""
        hint = "Indexes `s.as_bytes()` and casts a single UTF-8 byte `as char`, returning corrupted characters on multi-byte input."
        cases.append(_s(fam, i, "train", "unicode", fn, spec, buggy, sol, tests, hint))

    # 17. sem_uni_pad_right_width (TRAIN)
    fam = "sem_uni_pad_right_width"
    configs = [
        ("pad_right_to_chars", "right"),
        ("pad_left_to_chars", "left"),
        ("center_pad_chars", "center"),
        ("align_right_dots", "left"),
        ("align_left_spaces", "right"),
        ("pad_trailing_chars", "right"),
        ("pad_leading_chars", "left"),
        ("center_align_unicode", "center"),
    ]
    for i, (fn, side) in enumerate(configs):
        sig = f"pub fn {fn}(s: &str, width: usize, fill: char) -> String"
        if side == "right":
            spec = "Right-pad `s` with `fill` characters so its Unicode character length (`chars().count()`) is at least `width`."
            buggy = f"""{sig} {{
    let pad = width.saturating_sub(s.len());
    let mut out = s.to_string();
    for _ in 0..pad {{ out.push(fill); }}
    out
}}"""
            sol = f"""{sig} {{
    let pad = width.saturating_sub(s.chars().count());
    let mut out = s.to_string();
    for _ in 0..pad {{ out.push(fill); }}
    out
}}"""
            tests = f"""assert_eq!({fn}("café", 6, '.'), "café..");
assert_eq!({fn}("日本語", 3, ' '), "日本語");"""
        elif side == "left":
            spec = "Left-pad `s` with `fill` characters so its Unicode character length (`chars().count()`) is at least `width`."
            buggy = f"""{sig} {{
    let pad = width.saturating_sub(s.len());
    let mut out: String = std::iter::repeat(fill).take(pad).collect();
    out.push_str(s);
    out
}}"""
            sol = f"""{sig} {{
    let pad = width.saturating_sub(s.chars().count());
    let mut out: String = std::iter::repeat(fill).take(pad).collect();
    out.push_str(s);
    out
}}"""
            tests = f"""assert_eq!({fn}("café", 6, '.'), "..café");
assert_eq!({fn}("🦀", 3, '0'), "00🦀");"""
        else:
            spec = "Center-pad `s` with `fill` so its Unicode character length is at least `width` (putting `pad / 2` fills on the left and `pad - pad / 2` on the right)."
            buggy = f"""{sig} {{
    let pad = width.saturating_sub(s.len());
    let left = pad / 2;
    let right = pad - left;
    let mut out: String = std::iter::repeat(fill).take(left).collect();
    out.push_str(s);
    for _ in 0..right {{ out.push(fill); }}
    out
}}"""
            sol = f"""{sig} {{
    let pad = width.saturating_sub(s.chars().count());
    let left = pad / 2;
    let right = pad - left;
    let mut out: String = std::iter::repeat(fill).take(left).collect();
    out.push_str(s);
    for _ in 0..right {{ out.push(fill); }}
    out
}}"""
            tests = f"""assert_eq!({fn}("é", 4, '-'), "-é--");"""
        hint = "Computes padding using `s.len()` (bytes) instead of `s.chars().count()`, under-padding multi-byte Unicode strings."
        cases.append(_s(fam, i, "train", "unicode", fn, spec, buggy, sol, tests, hint))

    # 18. sem_uni_split_at_char_pos (VAL)
    fam = "sem_uni_split_at_char_pos"
    configs = [
        ("split_utf8_at_char", "split"),
        ("insert_at_char_pos", "insert"),
        ("remove_char_at_pos", "remove"),
        ("tail_after_n_chars", "tail"),
        ("divide_str_by_char_idx", "split"),
        ("splice_str_at_char", "insert"),
        ("delete_scalar_at", "remove"),
        ("skip_first_n_chars", "tail"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "split":
            sig = f"pub fn {fn}(s: &str, char_idx: usize) -> (&str, &str)"
            spec = "Split `s` into `(left, right)` at Unicode character index `char_idx`. If `char_idx >= s.chars().count()`, return `(s, \"\")`."
            buggy = f"""{sig} {{
    let idx = char_idx.min(s.len());
    s.split_at(idx)
}}"""
            sol = f"""{sig} {{
    match s.char_indices().nth(char_idx) {{
        Some((byte_idx, _)) => s.split_at(byte_idx),
        None => (s, ""),
    }}
}}"""
            tests = f"""assert_eq!({fn}("ééab", 1), ("é", "éab"));
assert_eq!({fn}("éé", 5), ("éé", ""));"""
        elif mode == "insert":
            sig = f"pub fn {fn}(s: &str, char_idx: usize, ins: &str) -> String"
            spec = "Insert `ins` into `s` at Unicode character index `char_idx` (appending at the end if `char_idx >= s.chars().count()`)."
            buggy = f"""{sig} {{
    let mut out = s.to_string();
    let idx = char_idx.min(out.len());
    out.insert_str(idx, ins);
    out
}}"""
            sol = f"""{sig} {{
    let byte_idx = s.char_indices().nth(char_idx).map_or(s.len(), |(i, _)| i);
    let mut out = String::with_capacity(s.len() + ins.len());
    out.push_str(&s[..byte_idx]);
    out.push_str(ins);
    out.push_str(&s[byte_idx..]);
    out
}}"""
            tests = f"""assert_eq!({fn}("é🦀a", 1, "!"), "é!🦀a");
assert_eq!({fn}("é", 10, "!"), "é!");"""
        elif mode == "remove":
            sig = f"pub fn {fn}(s: &str, char_idx: usize) -> String"
            spec = "Remove the Unicode character at `char_idx` from `s` (leaving `s` unchanged if `char_idx` is out of bounds)."
            buggy = f"""{sig} {{
    let mut out = s.to_string();
    if char_idx < out.len() {{
        out.remove(char_idx);
    }}
    out
}}"""
            sol = f"""{sig} {{
    s.chars()
        .enumerate()
        .filter(|&(i, _)| i != char_idx)
        .map(|(_, c)| c)
        .collect()
}}"""
            tests = f"""assert_eq!({fn}("é🦀z", 1), "éz");
assert_eq!({fn}("é", 5), "é");"""
        else:
            sig = f"pub fn {fn}(s: &str, n: usize) -> &str"
            spec = "Return the borrowed subslice of `s` after skipping the first `n` Unicode characters (or `\"\"` if `n >= s.chars().count()`)."
            buggy = f"""{sig} {{
    if n >= s.len() {{ "" }} else {{ &s[n..] }}
}}"""
            sol = f"""{sig} {{
    match s.char_indices().nth(n) {{
        Some((byte_idx, _)) => &s[byte_idx..],
        None => "",
    }}
}}"""
            tests = f"""assert_eq!({fn}("é🦀z", 1), "🦀z");
assert_eq!({fn}("é🦀", 5), "");"""
        hint = "Passes a `char` index to a UTF-8 byte-offset API (`split_at`/`insert_str`/`remove`/`&s[n..]`), panicking on multi-byte characters."
        cases.append(_s(fam, i, "val", "unicode", fn, spec, buggy, sol, tests, hint))

    # =========================================================================
    # CLASS 4: WRONG TIE-BREAKING & SORT STABILITY (6 families: 5 train, 1 val)
    # =========================================================================

    # 19. sem_tie_max_by_key_first (TRAIN)
    fam = "sem_tie_max_by_key_first"
    configs = [
        ("first_longest_word", "len_str"),
        ("first_highest_scorer", "score"),
        ("first_max_abs_elem", "abs"),
        ("first_largest_chunk_sum", "chunk"),
        ("earliest_longest_label", "len_str"),
        ("earliest_top_candidate", "score"),
        ("earliest_peak_magnitude", "abs"),
        ("earliest_heaviest_row", "chunk"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "len_str":
            sig = f"pub fn {fn}<'a>(words: &'a [&'a str]) -> Option<&'a str>"
            spec = "Return the word with the greatest Unicode character length, breaking ties in favor of the FIRST occurrence in `words`."
            buggy = f"""{sig} {{
    words.iter().copied().max_by_key(|w| w.chars().count())
}}"""
            sol = f"""{sig} {{
    let mut best: Option<(&'a str, usize)> = None;
    for &w in words {{
        let len = w.chars().count();
        if best.map_or(true, |(_, blen)| len > blen) {{
            best = Some((w, len));
        }}
    }}
    best.map(|(w, _)| w)
}}"""
            tests = f"""assert_eq!({fn}(&[]), None);
assert_eq!({fn}(&["hi", "café", "rust", "ok"]), Some("café"));"""
        elif mode == "score":
            sig = f"pub fn {fn}<'a>(items: &'a [(&'a str, i64)]) -> Option<&'a str>"
            spec = "Return the name with the highest score, breaking ties in favor of the FIRST entry in `items`."
            buggy = f"""{sig} {{
    items.iter().max_by_key(|&&(_, s)| s).map(|&(n, _)| n)
}}"""
            sol = f"""{sig} {{
    let mut best: Option<(&'a str, i64)> = None;
    for &(n, s) in items {{
        if best.map_or(true, |(_, bs)| s > bs) {{
            best = Some((n, s));
        }}
    }}
    best.map(|(n, _)| n)
}}"""
            tests = f"""assert_eq!({fn}(&[]), None);
assert_eq!({fn}(&[("a", 5), ("b", 9), ("c", 9), ("d", 3)]), Some("b"));"""
        elif mode == "abs":
            sig = f"pub fn {fn}(values: &[i64]) -> Option<i64>"
            spec = "Return the element with the largest `unsigned_abs()`, breaking ties in favor of the FIRST occurrence in `values`."
            buggy = f"""{sig} {{
    values.iter().copied().max_by_key(|v| v.unsigned_abs())
}}"""
            sol = f"""{sig} {{
    let mut best: Option<i64> = None;
    for &v in values {{
        if best.map_or(true, |b| v.unsigned_abs() > b.unsigned_abs()) {{
            best = Some(v);
        }}
    }}
    best
}}"""
            tests = f"""assert_eq!({fn}(&[]), None);
assert_eq!({fn}(&[1, -5, 5, 3]), Some(-5));"""
        else:
            sig = f"pub fn {fn}(rows: &[Vec<i64>]) -> Option<usize>"
            spec = "Return the index of the row with the largest saturating sum, breaking ties in favor of the SMALLEST index."
            buggy = f"""{sig} {{
    rows.iter()
        .enumerate()
        .max_by_key(|(_, r)| r.iter().copied().fold(0i64, i64::saturating_add))
        .map(|(i, _)| i)
}}"""
            sol = f"""{sig} {{
    let mut best: Option<(usize, i64)> = None;
    for (i, r) in rows.iter().enumerate() {{
        let s = r.iter().copied().fold(0i64, i64::saturating_add);
        if best.map_or(true, |(_, bs)| s > bs) {{
            best = Some((i, s));
        }}
    }}
    best.map(|(i, _)| i)
}}"""
            tests = f"""assert_eq!({fn}(&[]), None);
assert_eq!({fn}(&[vec![1, 4], vec![5], vec![2, 3]]), Some(0));"""
        hint = "In Rust, `Iterator::max_by_key` returns the LAST maximum element on ties, whereas the spec requires the FIRST."
        cases.append(_s(fam, i, "train", "tie_breaking", fn, spec, buggy, sol, tests, hint))

    # 20. sem_tie_min_by_key_last (TRAIN)
    fam = "sem_tie_min_by_key_last"
    configs = [
        ("last_shortest_word", "len_str"),
        ("last_lowest_cost_item", "score"),
        ("last_min_abs_elem", "abs"),
        ("latest_min_index", "idx"),
        ("most_recent_shortest_tag", "len_str"),
        ("most_recent_cheapest", "score"),
        ("latest_smallest_mag", "abs"),
        ("rightmost_minimum_idx", "idx"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "len_str":
            sig = f"pub fn {fn}<'a>(words: &'a [&'a str]) -> Option<&'a str>"
            spec = "Return the word with the smallest Unicode character length, breaking ties in favor of the LAST occurrence in `words`."
            buggy = f"""{sig} {{
    words.iter().copied().min_by_key(|w| w.chars().count())
}}"""
            sol = f"""{sig} {{
    let mut best: Option<(&'a str, usize)> = None;
    for &w in words {{
        let len = w.chars().count();
        if best.map_or(true, |(_, blen)| len <= blen) {{
            best = Some((w, len));
        }}
    }}
    best.map(|(w, _)| w)
}}"""
            tests = f"""assert_eq!({fn}(&[]), None);
assert_eq!({fn}(&["long", "éa", "bc", "xyz"]), Some("bc"));"""
        elif mode == "score":
            sig = f"pub fn {fn}<'a>(items: &'a [(&'a str, i64)]) -> Option<&'a str>"
            spec = "Return the name with the lowest score, breaking ties in favor of the LAST entry in `items`."
            buggy = f"""{sig} {{
    items.iter().min_by_key(|&&(_, s)| s).map(|&(n, _)| n)
}}"""
            sol = f"""{sig} {{
    let mut best: Option<(&'a str, i64)> = None;
    for &(n, s) in items {{
        if best.map_or(true, |(_, bs)| s <= bs) {{
            best = Some((n, s));
        }}
    }}
    best.map(|(n, _)| n)
}}"""
            tests = f"""assert_eq!({fn}(&[]), None);
assert_eq!({fn}(&[("a", 5), ("b", 2), ("c", 2), ("d", 9)]), Some("c"));"""
        elif mode == "abs":
            sig = f"pub fn {fn}(values: &[i64]) -> Option<i64>"
            spec = "Return the element with the smallest `unsigned_abs()`, breaking ties in favor of the LAST occurrence."
            buggy = f"""{sig} {{
    values.iter().copied().min_by_key(|v| v.unsigned_abs())
}}"""
            sol = f"""{sig} {{
    let mut best: Option<i64> = None;
    for &v in values {{
        if best.map_or(true, |b| v.unsigned_abs() <= b.unsigned_abs()) {{
            best = Some(v);
        }}
    }}
    best
}}"""
            tests = f"""assert_eq!({fn}(&[]), None);
assert_eq!({fn}(&[5, -2, 2, 9]), Some(2));"""
        else:
            sig = f"pub fn {fn}(values: &[i64]) -> Option<usize>"
            spec = "Return the LARGEST index containing the minimum value in `values` (`None` if empty)."
            buggy = f"""{sig} {{
    values.iter().enumerate().min_by_key(|&(_, v)| v).map(|(i, _)| i)
}}"""
            sol = f"""{sig} {{
    let mut best: Option<(usize, i64)> = None;
    for (i, &v) in values.iter().enumerate() {{
        if best.map_or(true, |(_, bv)| v <= bv) {{
            best = Some((i, v));
        }}
    }}
    best.map(|(i, _)| i)
}}"""
            tests = f"""assert_eq!({fn}(&[]), None);
assert_eq!({fn}(&[3, 1, 4, 1, 5]), Some(3));"""
        hint = "In Rust, `Iterator::min_by_key` returns the FIRST minimum element on ties, whereas the spec requires the LAST."
        cases.append(_s(fam, i, "train", "tie_breaking", fn, spec, buggy, sol, tests, hint))

    # 21. sem_tie_sort_secondary_dir (TRAIN)
    fam = "sem_tie_sort_secondary_dir"
    configs = [
        ("rank_score_desc_name_asc", True, True),
        ("rank_score_asc_name_desc", False, False),
        ("sort_freq_desc_key_asc", True, True),
        ("sort_cost_asc_id_desc", False, False),
        ("order_points_desc_alpha", True, True),
        ("order_latency_asc_rev_name", False, False),
        ("leaderboard_desc_asc", True, True),
        ("priority_asc_desc", False, False),
    ]
    for i, (fn, s_desc, n_asc) in enumerate(configs):
        sc_w = "descending" if s_desc else "ascending"
        nm_w = "ascending" if n_asc else "descending"
        bug_cmp = "b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0))" if s_desc else "a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0))"
        fix_cmp = ("b.1.cmp(&a.1)" if s_desc else "a.1.cmp(&b.1)") + ".then_with(|| " + ("a.0.cmp(&b.0)" if n_asc else "b.0.cmp(&a.0)") + ")"
        sig = f"pub fn {fn}(items: &[(&str, i64)]) -> Vec<(String, i64)>"
        spec = f"Sort `items` by score {sc_w}, breaking ties by name {nm_w}."
        buggy = f"""{sig} {{
    let mut out: Vec<(String, i64)> = items.iter().map(|&(n, s)| (n.to_string(), s)).collect();
    out.sort_by(|a, b| {bug_cmp});
    out
}}"""
        sol = f"""{sig} {{
    let mut out: Vec<(String, i64)> = items.iter().map(|&(n, s)| (n.to_string(), s)).collect();
    out.sort_by(|a, b| {fix_cmp});
    out
}}"""
        exp_first = "alpha" if n_asc else "beta"
        tests = f"""let got = {fn}(&[("beta", 10), ("alpha", 10)]);
assert_eq!(got[0].0, "{exp_first}");"""
        hint = "Secondary tie-break comparison is in the wrong direction."
        cases.append(_s(fam, i, "train", "tie_breaking", fn, spec, buggy, sol, tests, hint))

    # 22. sem_tie_mode_smallest (TRAIN)
    fam = "sem_tie_mode_smallest"
    configs = [
        ("mode_smallest_value", True),
        ("mode_largest_value", False),
        ("most_frequent_min_tie", True),
        ("most_frequent_max_tie", False),
        ("dominant_code_smallest", True),
        ("dominant_code_largest", False),
        ("peak_freq_lowest_key", True),
        ("peak_freq_highest_key", False),
    ]
    for i, (fn, small) in enumerate(configs):
        w = "smallest" if small else "largest"
        bug_tie = "b.0.cmp(&a.0)" if small else "a.0.cmp(&b.0)"
        fix_tie = "a.0.cmp(&b.0)" if small else "b.0.cmp(&a.0)"
        sig = f"pub fn {fn}(values: &[i64]) -> Option<i64>"
        spec = f"Return the most frequent integer in `values`, breaking frequency ties in favor of the {w} integer (`None` if empty)."
        buggy = f"""use std::collections::HashMap;

{sig} {{
    let mut counts: HashMap<i64, usize> = HashMap::new();
    for &v in values {{ *counts.entry(v).or_insert(0) += 1; }}
    let mut pairs: Vec<(i64, usize)> = counts.into_iter().collect();
    pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| {bug_tie}));
    pairs.first().map(|&(k, _)| k)
}}"""
        sol = f"""use std::collections::HashMap;

{sig} {{
    let mut counts: HashMap<i64, usize> = HashMap::new();
    for &v in values {{ *counts.entry(v).or_insert(0) += 1; }}
    let mut pairs: Vec<(i64, usize)> = counts.into_iter().collect();
    pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| {fix_tie}));
    pairs.first().map(|&(k, _)| k)
}}"""
        exp = -2 if small else 5
        tests = f"""assert_eq!({fn}(&[]), None);
assert_eq!({fn}(&[5, -2, 5, -2, 1]), Some({exp}));"""
        hint = f"Tie-breaker chooses the wrong extreme when two values share the maximum frequency (needs {w})."
        cases.append(_s(fam, i, "train", "tie_breaking", fn, spec, buggy, sol, tests, hint))

    # 23. sem_tie_top_k_unstable_cut (TRAIN)
    fam = "sem_tie_top_k_unstable_cut"
    configs = [
        ("top_k_words_by_len", "len_desc"),
        ("shortest_k_words_lex", "len_asc"),
        ("top_k_abs_value", "abs_desc"),
        ("bottom_k_abs_value", "abs_asc"),
        ("longest_k_tags_lex", "len_desc"),
        ("briefest_k_tags_lex", "len_asc"),
        ("largest_k_magnitudes", "abs_desc"),
        ("smallest_k_magnitudes", "abs_asc"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode.startswith("len_"):
            desc = mode.endswith("desc")
            sig = f"pub fn {fn}(words: &[&str], k: usize) -> Vec<String>"
            w = "longest" if desc else "shortest"
            bug_cmp = "b.chars().count().cmp(&a.chars().count())" if desc else "a.chars().count().cmp(&b.chars().count())"
            fix_cmp = f"{bug_cmp}.then_with(|| a.cmp(b))"
            spec = f"Return up to `k` {w} words by Unicode char length, breaking length ties lexicographically ascending."
            buggy = f"""{sig} {{
    let mut out: Vec<String> = words.iter().map(|s| s.to_string()).collect();
    out.sort_by(|a, b| {bug_cmp});
    out.truncate(k);
    out
}}"""
            sol = f"""{sig} {{
    let mut out: Vec<String> = words.iter().map(|s| s.to_string()).collect();
    out.sort_by(|a, b| {fix_cmp});
    out.truncate(k);
    out
}}"""
            tests = f"""assert_eq!({fn}(&["zz", "aa", "mm"], 2), vec!["aa", "mm"]);"""
        else:
            desc = mode.endswith("desc")
            sig = f"pub fn {fn}(values: &[i64], k: usize) -> Vec<i64>"
            w = "largest" if desc else "smallest"
            bug_cmp = "b.unsigned_abs().cmp(&a.unsigned_abs())" if desc else "a.unsigned_abs().cmp(&b.unsigned_abs())"
            fix_cmp = f"{bug_cmp}.then_with(|| a.cmp(b))"
            spec = f"Return up to `k` elements with the {w} `unsigned_abs()`, breaking ties by signed value ascending (e.g. `-5` before `5`)."
            buggy = f"""{sig} {{
    let mut out = values.to_vec();
    out.sort_by(|a, b| {bug_cmp});
    out.truncate(k);
    out
}}"""
            sol = f"""{sig} {{
    let mut out = values.to_vec();
    out.sort_by(|a, b| {fix_cmp});
    out.truncate(k);
    out
}}"""
            tests = f"""assert_eq!({fn}(&[5, -5], 1), vec![-5]);"""
        hint = "Comparator omits the secondary tie-breaker before `.truncate(k)`, returning input-order winners on ties."
        cases.append(_s(fam, i, "train", "tie_breaking", fn, spec, buggy, sol, tests, hint))

    # 24. sem_tie_closest_to_target (VAL)
    fam = "sem_tie_closest_to_target"
    configs = [
        ("nearest_prefer_smaller", True),
        ("nearest_prefer_larger", False),
        ("closest_sample_low_tie", True),
        ("closest_sample_high_tie", False),
        ("snap_to_nearest_floor_tie", True),
        ("snap_to_nearest_ceil_tie", False),
        ("best_approx_min_tie", True),
        ("best_approx_max_tie", False),
    ]
    for i, (fn, pref_small) in enumerate(configs):
        w = "smaller" if pref_small else "larger"
        fix_cmp = "v.abs_diff(target).cmp(&b.abs_diff(target)).then_with(|| v.cmp(&b))" if pref_small else "v.abs_diff(target).cmp(&b.abs_diff(target)).then_with(|| b.cmp(&v))"
        sig = f"pub fn {fn}(values: &[i64], target: i64) -> Option<i64>"
        spec = f"Return the element in `values` closest to `target` (using `abs_diff`), breaking distance ties in favor of the {w} value (`None` if empty)."
        buggy = f"""{sig} {{
    values.iter().copied().min_by_key(|v| v.abs_diff(target))
}}"""
        sol = f"""{sig} {{
    let mut best: Option<i64> = None;
    for &v in values {{
        match best {{
            None => best = Some(v),
            Some(b) => {{
                if ({fix_cmp}).is_lt() {{
                    best = Some(v);
                }}
            }}
        }}
    }}
    best
}}"""
        arr = "[12, 8]" if pref_small else "[8, 12]"
        exp = 8 if pref_small else 12
        tests = f"""assert_eq!({fn}(&[], 10), None);
assert_eq!({fn}(&{arr}, 10), Some({exp}));
assert_eq!({fn}(&[i64::MIN, i64::MAX], 0), Some(i64::MAX));"""
        hint = f"`min_by_key` keeps the first element on equal distance instead of consistently preferring the {w} value."
        cases.append(_s(fam, i, "val", "tie_breaking", fn, spec, buggy, sol, tests, hint))

    # =========================================================================
    # CLASS 5: INCLUSIVE / EXCLUSIVE BOUNDS (6 families: 5 train, 1 val)
    # =========================================================================

    # 25. sem_bnd_interval_merge_touch (TRAIN)
    fam = "sem_bnd_interval_merge_touch"
    configs = [
        ("merge_touching_spans", True),
        ("merge_strict_overlap_only", False),
        ("coalesce_touching_closed", True),
        ("coalesce_strict_overlap", False),
        ("join_endpoint_touching", True),
        ("join_interior_overlapping", False),
        ("pack_touching_ranges", True),
        ("pack_strict_ranges", False),
    ]
    for i, (fn, merge_touch) in enumerate(configs):
        bug_cond = "s < last.1" if merge_touch else "s <= last.1"
        fix_cond = "s <= last.1" if merge_touch else "s < last.1"
        desc = "merge intervals that overlap OR touch at an endpoint (`next.0 <= cur.1`)" if merge_touch else "merge ONLY intervals with strict interior overlap (`next.0 < cur.1`); keep endpoint-touching intervals like `(1, 3)` and `(3, 5)` separate"
        sig = f"pub fn {fn}(spans: &[(i64, i64)]) -> Vec<(i64, i64)>"
        spec = f"Sort valid spans (`s <= e`) and {desc}."
        buggy = f"""{sig} {{
    let mut clean: Vec<(i64, i64)> = spans.iter().copied().filter(|&(s, e)| s <= e).collect();
    clean.sort();
    let mut out: Vec<(i64, i64)> = Vec::new();
    for (s, e) in clean {{
        if let Some(last) = out.last_mut() {{
            if {bug_cond} {{
                last.1 = last.1.max(e);
                continue;
            }}
        }}
        out.push((s, e));
    }}
    out
}}"""
        sol = f"""{sig} {{
    let mut clean: Vec<(i64, i64)> = spans.iter().copied().filter(|&(s, e)| s <= e).collect();
    clean.sort();
    let mut out: Vec<(i64, i64)> = Vec::new();
    for (s, e) in clean {{
        if let Some(last) = out.last_mut() {{
            if {fix_cond} {{
                last.1 = last.1.max(e);
                continue;
            }}
        }}
        out.push((s, e));
    }}
    out
}}"""
        exp = "vec![(1, 5)]" if merge_touch else "vec![(1, 3), (3, 5)]"
        tests = f"""assert_eq!({fn}(&[(3, 5), (1, 3)]), {exp});"""
        hint = "Uses `<` vs `<=` incorrectly on touching interval endpoints `(1, 3)` and `(3, 5)`."
        cases.append(_s(fam, i, "train", "bounds", fn, spec, buggy, sol, tests, hint))

    # 26. sem_bnd_clamp_range_check (TRAIN)
    fam = "sem_bnd_clamp_range_check"
    configs = [
        ("count_closed_band", True, True),
        ("count_half_open_band", True, False),
        ("count_open_band", False, False),
        ("count_left_open_band", False, True),
        ("filter_closed_band", True, True),
        ("filter_half_open_band", True, False),
        ("filter_open_band", False, False),
        ("filter_left_open_band", False, True),
    ]
    for i, (fn, inc_lo, inc_hi) in enumerate(configs):
        lo_op = ">=" if inc_lo else ">"
        hi_op = "<=" if inc_hi else "<"
        bug_lo = ">" if inc_lo else ">="
        bug_hi = "<" if inc_hi else "<="
        br = ("[" if inc_lo else "(") + "lo, hi" + ("]" if inc_hi else ")")
        is_cnt = fn.startswith("count_")
        if is_cnt:
            sig = f"pub fn {fn}(values: &[i64], lo: i64, hi: i64) -> usize"
            spec = f"Count values falling inside the interval `{br}`."
            buggy = f"""{sig} {{
    values.iter().filter(|&&v| v {bug_lo} lo && v {bug_hi} hi).count()
}}"""
            sol = f"""{sig} {{
    values.iter().filter(|&&v| v {lo_op} lo && v {hi_op} hi).count()
}}"""
            exp = (2 if inc_lo else 0) + 1 + (1 if inc_hi else 0)
            tests = f"""assert_eq!({fn}(&[0, 1, 1, 5, 10, 11], 1, 10), {exp});"""
        else:
            sig = f"pub fn {fn}(values: &[i64], lo: i64, hi: i64) -> Vec<i64>"
            spec = f"Return values falling inside the interval `{br}`, preserving order."
            buggy = f"""{sig} {{
    values.iter().copied().filter(|&v| v {bug_lo} lo && v {bug_hi} hi).collect()
}}"""
            sol = f"""{sig} {{
    values.iter().copied().filter(|&v| v {lo_op} lo && v {hi_op} hi).collect()
}}"""
            exp_vec = ([1] if inc_lo else []) + [5] + ([10] if inc_hi else [])
            tests = f"""assert_eq!({fn}(&[0, 1, 5, 10, 11], 1, 10), vec!{exp_vec});"""
        hint = f"Boundary inclusivity is inverted for `{br}`."
        cases.append(_s(fam, i, "train", "bounds", fn, spec, buggy, sol, tests, hint))

    # 27. sem_bnd_overlap_strict (TRAIN)
    fam = "sem_bnd_overlap_strict"
    configs = [
        ("closed_spans_intersect", True),
        ("half_open_spans_intersect", False),
        ("count_overlapping_closed", True),
        ("count_overlapping_half_open", False),
        ("check_closed_collision", True),
        ("check_half_open_collision", False),
        ("tally_closed_conflicts", True),
        ("tally_half_open_conflicts", False),
    ]
    for i, (fn, closed) in enumerate(configs):
        is_count = fn.startswith("count_") or fn.startswith("tally_")
        bug_cond = "a.0 < b.1 && b.0 < a.1" if closed else "a.0 <= b.1 && b.0 <= a.1"
        fix_cond = "a.0 <= b.1 && b.0 <= a.1" if closed else "a.0 < b.1 && b.0 < a.1"
        k_desc = "closed intervals `[a.0, a.1]` (touching endpoints count as overlapping)" if closed else "half-open intervals `[a.0, a.1)` (touching endpoints like `[1, 3)` and `[3, 5)` do NOT overlap)"
        if not is_count:
            sig = f"pub fn {fn}(a: (i64, i64), b: (i64, i64)) -> bool"
            spec = f"Return `true` iff two valid {k_desc} overlap."
            buggy = f"""{sig} {{
    {bug_cond}
}}"""
            sol = f"""{sig} {{
    {fix_cond}
}}"""
            tests = f"""assert_eq!({fn}((1, 3), (3, 5)), {str(closed).lower()});
assert!({fn}((1, 4), (2, 5)));
assert!(!{fn}((1, 2), (4, 5)));"""
        else:
            sig = f"pub fn {fn}(spans: &[(i64, i64)], probe: (i64, i64)) -> usize"
            spec = f"Count how many {k_desc} in `spans` overlap `probe`."
            buggy = f"""{sig} {{
    spans.iter().filter(|&&a| {{ let b = probe; {bug_cond} }}).count()
}}"""
            sol = f"""{sig} {{
    spans.iter().filter(|&&a| {{ let b = probe; {fix_cond} }}).count()
}}"""
            tests = f"""assert_eq!({fn}(&[(1, 3), (3, 5), (2, 4)], (3, 6)), if {str(closed).lower()} {{ 3 }} else {{ 2 }});"""
        hint = "Endpoint-touching overlap check uses the wrong strict/non-strict inequality."
        cases.append(_s(fam, i, "train", "bounds", fn, spec, buggy, sol, tests, hint))

    # 28. sem_bnd_window_expiry (TRAIN)
    fam = "sem_bnd_window_expiry"
    configs = [
        ("active_in_closed_window", True),
        ("active_in_half_open_window", False),
        ("prune_expired_closed", True),
        ("prune_expired_half_open", False),
        ("count_recent_closed", True),
        ("count_recent_half_open", False),
        ("retain_recent_closed", True),
        ("retain_recent_half_open", False),
    ]
    for i, (fn, closed) in enumerate(configs):
        is_vec = fn.startswith("prune_") or fn.startswith("retain_")
        bug_cond = "now.saturating_sub(ts) < window" if closed else "now.saturating_sub(ts) <= window"
        fix_cond = "now.saturating_sub(ts) <= window" if closed else "now.saturating_sub(ts) < window"
        w_desc = "closed age `now - ts <= window` (and `ts <= now`)" if closed else "strict age `now - ts < window` (and `ts <= now`)"
        if not is_vec:
            sig = f"pub fn {fn}(timestamps: &[u64], now: u64, window: u64) -> usize"
            spec = f"Count timestamps with `ts <= now` inside the {w_desc}."
            buggy = f"""{sig} {{
    timestamps.iter().filter(|&&ts| ts <= now && {bug_cond}).count()
}}"""
            sol = f"""{sig} {{
    timestamps.iter().filter(|&&ts| ts <= now && {fix_cond}).count()
}}"""
            tests = f"""assert_eq!({fn}(&[0, 5, 10, 12], 10, 10), if {str(closed).lower()} {{ 3 }} else {{ 2 }});"""
        else:
            sig = f"pub fn {fn}(timestamps: &[u64], now: u64, window: u64) -> Vec<u64>"
            spec = f"Retain timestamps with `ts <= now` inside the {w_desc}, preserving order."
            buggy = f"""{sig} {{
    timestamps.iter().copied().filter(|&ts| ts <= now && {bug_cond}).collect()
}}"""
            sol = f"""{sig} {{
    timestamps.iter().copied().filter(|&ts| ts <= now && {fix_cond}).collect()
}}"""
            tests = f"""assert_eq!({fn}(&[0, 5, 10, 12], 10, 10), if {str(closed).lower()} {{ vec![0, 5, 10] }} else {{ vec![5, 10] }});"""
        hint = "Window expiry boundary condition uses `<` vs `<=` incorrectly at `now - ts == window`."
        cases.append(_s(fam, i, "train", "bounds", fn, spec, buggy, sol, tests, hint))

    # 29. sem_bnd_bisect_upper (TRAIN)
    fam = "sem_bnd_bisect_upper"
    configs = [
        ("count_le_sorted", True),
        ("count_lt_sorted", False),
        ("count_ge_sorted", True),
        ("count_gt_sorted", False),
        ("rank_at_most_sorted", True),
        ("rank_strictly_below", False),
        ("tail_at_least_sorted", True),
        ("tail_strictly_above", False),
    ]
    for i, (fn, inclusive) in enumerate(configs):
        is_upper_tail = "ge" in fn or "least" in fn or "gt" in fn or "above" in fn
        sig = f"pub fn {fn}(sorted: &[i64], target: i64) -> usize"
        if not is_upper_tail:
            op_w = "<=" if inclusive else "<"
            bug_op = "<" if inclusive else "<="
            spec = f"Given an ascending-sorted slice `sorted`, count elements `{op_w} target` in `O(log n)`."
            buggy = f"""{sig} {{
    sorted.partition_point(|&x| x {bug_op} target)
}}"""
            sol = f"""{sig} {{
    sorted.partition_point(|&x| x {op_w} target)
}}"""
            tests = f"""assert_eq!({fn}(&[1, 3, 3, 5], 3), if {str(inclusive).lower()} {{ 3 }} else {{ 1 }});"""
        else:
            op_w = ">=" if inclusive else ">"
            bug_pred = "<=" if inclusive else "<"
            fix_pred = "<" if inclusive else "<="
            spec = f"Given an ascending-sorted slice `sorted`, count elements `{op_w} target` in `O(log n)`."
            buggy = f"""{sig} {{
    sorted.len() - sorted.partition_point(|&x| x {bug_pred} target)
}}"""
            sol = f"""{sig} {{
    sorted.len() - sorted.partition_point(|&x| x {fix_pred} target)
}}"""
            tests = f"""assert_eq!({fn}(&[1, 3, 3, 5], 3), if {str(inclusive).lower()} {{ 3 }} else {{ 1 }});"""
        hint = "`partition_point` predicate uses `<` vs `<=` incorrectly when `target` is present in `sorted`."
        cases.append(_s(fam, i, "train", "bounds", fn, spec, buggy, sol, tests, hint))

    # 30. sem_bnd_bin_edges (VAL)
    fam = "sem_bnd_bin_edges"
    configs = [
        ("histogram_closed_right_bin", "hist"),
        ("classify_bin_closed_end", "idx"),
        ("tally_bucket_edges_closed", "hist"),
        ("find_bin_index_closed", "idx"),
        ("count_into_edge_bins", "hist"),
        ("map_value_to_bin", "idx"),
        ("aggregate_edge_histogram", "hist"),
        ("locate_histogram_slot", "idx"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "hist":
            sig = f"pub fn {fn}(values: &[i64], edges: &[i64]) -> Vec<usize>"
            spec = "Given strictly increasing `edges` (length `k >= 2`, defining `k - 1` bins `[e0, e1), ..., [e_{k-2}, e_{k-1}]` where the FINAL bin is closed on the right), count how many values fall in each bin (ignoring values outside `[e0, e_{k-1}]`). Return empty if `edges.len() < 2`."
            buggy = f"""{sig} {{
    if edges.len() < 2 {{ return Vec::new(); }}
    let mut counts = vec![0usize; edges.len() - 1];
    for &v in values {{
        for b in 0..counts.len() {{
            if v >= edges[b] && v < edges[b + 1] {{
                counts[b] += 1;
                break;
            }}
        }}
    }}
    counts
}}"""
            sol = f"""{sig} {{
    if edges.len() < 2 {{ return Vec::new(); }}
    let num_bins = edges.len() - 1;
    let mut counts = vec![0usize; num_bins];
    for &v in values {{
        for b in 0..num_bins {{
            let in_bin = if b + 1 == num_bins {{
                v >= edges[b] && v <= edges[b + 1]
            }} else {{
                v >= edges[b] && v < edges[b + 1]
            }};
            if in_bin {{
                counts[b] += 1;
                break;
            }}
        }}
    }}
    counts
}}"""
            tests = f"""assert_eq!({fn}(&[0, 5, 10, 20], &[0, 10, 20]), vec![2, 2]);
assert_eq!({fn}(&[1], &[5]), vec![]);"""
        else:
            sig = f"pub fn {fn}(value: i64, edges: &[i64]) -> Option<usize>"
            spec = "Given strictly increasing `edges` (defining `edges.len() - 1` bins `[e0, e1), ..., [e_{k-2}, e_{k-1}]` with the final bin inclusive of `e_{k-1}`), return `Some(bin_index)` or `None`."
            buggy = f"""{sig} {{
    if edges.len() < 2 {{ return None; }}
    for b in 0..edges.len() - 1 {{
        if value >= edges[b] && value < edges[b + 1] {{
            return Some(b);
        }}
    }}
    None
}}"""
            sol = f"""{sig} {{
    if edges.len() < 2 {{ return None; }}
    let last = edges.len() - 2;
    for b in 0..=last {{
        let ok = if b == last {{
            value >= edges[b] && value <= edges[b + 1]
        }} else {{
            value >= edges[b] && value < edges[b + 1]
        }};
        if ok {{
            return Some(b);
        }}
    }}
    None
}}"""
            tests = f"""assert_eq!({fn}(20, &[0, 10, 20]), Some(1));
assert_eq!({fn}(10, &[0, 10, 20]), Some(1));
assert_eq!({fn}(21, &[0, 10, 20]), None);"""
        hint = "Final bin uses strict `< edges[last]` instead of `<= edges[last]`, dropping values equal to the upper boundary."
        cases.append(_s(fam, i, "val", "bounds", fn, spec, buggy, sol, tests, hint))

    # =========================================================================
    # CLASS 6: EMPTY-SLICE / SINGLE-ELEMENT / ZERO-ARG EDGE CASES (6 families: 5 train, 1 val)
    # =========================================================================

    # 31. sem_edge_first_elem_panic (TRAIN)
    fam = "sem_edge_first_elem_panic"
    configs = [
        ("safe_slice_max", "max"),
        ("safe_slice_min", "min"),
        ("safe_first_last_sum", "ends_sum"),
        ("safe_dedup_adjacent", "dedup"),
        ("optional_peak_val", "max"),
        ("optional_floor_val", "min"),
        ("checked_endpoints_sum", "ends_sum"),
        ("collapse_adjacent_eq", "dedup"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "max":
            sig = f"pub fn {fn}(values: &[i64]) -> Option<i64>"
            spec = "Return `Some(max)` for non-empty `values` and `None` for empty `values` without panicking."
            buggy = f"""{sig} {{
    let mut best = values[0];
    for &v in &values[1..] {{
        if v > best {{ best = v; }}
    }}
    Some(best)
}}"""
            sol = f"""{sig} {{
    values.iter().copied().max()
}}"""
            tests = f"""assert_eq!({fn}(&[]), None);
assert_eq!({fn}(&[-5, -2, -9]), Some(-2));"""
        elif mode == "min":
            sig = f"pub fn {fn}(values: &[i64]) -> Option<i64>"
            spec = "Return `Some(min)` for non-empty `values` and `None` for empty `values` without panicking."
            buggy = f"""{sig} {{
    let mut best = values[0];
    for &v in &values[1..] {{
        if v < best {{ best = v; }}
    }}
    Some(best)
}}"""
            sol = f"""{sig} {{
    values.iter().copied().min()
}}"""
            tests = f"""assert_eq!({fn}(&[]), None);
assert_eq!({fn}(&[5, 2, 9]), Some(2));"""
        elif mode == "ends_sum":
            sig = f"pub fn {fn}(values: &[i64]) -> Option<i64>"
            spec = "Return `Some(first.saturating_add(last))` for non-empty `values`, or `None` if `values` is empty."
            buggy = f"""{sig} {{
    Some(values[0].saturating_add(values[values.len() - 1]))
}}"""
            sol = f"""{sig} {{
    let first = *values.first()?;
    let last = *values.last()?;
    Some(first.saturating_add(last))
}}"""
            tests = f"""assert_eq!({fn}(&[]), None);
assert_eq!({fn}(&[7]), Some(14));
assert_eq!({fn}(&[3, 9, 4]), Some(7));"""
        else:
            sig = f"pub fn {fn}(values: &[i64]) -> Vec<i64>"
            spec = "Collapse consecutive duplicate values in `values`, returning an empty `Vec` for empty input."
            buggy = f"""{sig} {{
    let mut out = vec![values[0]];
    for &v in &values[1..] {{
        if v != *out.last().unwrap() {{
            out.push(v);
        }}
    }}
    out
}}"""
            sol = f"""{sig} {{
    let mut out = Vec::new();
    for &v in values {{
        if out.last().copied() != Some(v) {{
            out.push(v);
        }}
    }}
    out
}}"""
            tests = f"""assert_eq!({fn}(&[]), vec![]);
assert_eq!({fn}(&[1, 1, 2, 2, 1]), vec![1, 2, 1]);"""
        hint = "Unconditionally indexes `values[0]` without checking `values.is_empty()`, panicking on `&[]`."
        cases.append(_s(fam, i, "train", "edge_cases", fn, spec, buggy, sol, tests, hint))

    # 32. sem_edge_chunks_zero_panic (TRAIN)
    fam = "sem_edge_chunks_zero_panic"
    configs = [
        ("chunk_totals_safe", "sum"),
        ("chunk_maximums_safe", "max"),
        ("window_means_safe", "win"),
        ("split_batches_safe", "vec"),
        ("batch_sums_zero_guard", "sum"),
        ("batch_peaks_zero_guard", "max"),
        ("sliding_max_zero_guard", "win"),
        ("partition_blocks_safe", "vec"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "sum":
            sig = f"pub fn {fn}(values: &[i64], size: usize) -> Vec<i64>"
            spec = "Return the saturating sum of each chunk of `size` elements, returning an empty `Vec` if `size == 0`."
            buggy = f"""{sig} {{
    values.chunks(size).map(|c| c.iter().copied().fold(0i64, i64::saturating_add)).collect()
}}"""
            sol = f"""{sig} {{
    if size == 0 {{ return Vec::new(); }}
    values.chunks(size).map(|c| c.iter().copied().fold(0i64, i64::saturating_add)).collect()
}}"""
            tests = f"""assert_eq!({fn}(&[1, 2, 3], 0), vec![]);
assert_eq!({fn}(&[1, 2, 3], 2), vec![3, 3]);"""
        elif mode == "max":
            sig = f"pub fn {fn}(values: &[i64], size: usize) -> Vec<i64>"
            spec = "Return the maximum of each chunk of `size` elements, returning an empty `Vec` if `size == 0`."
            buggy = f"""{sig} {{
    values.chunks(size).map(|c| c.iter().copied().max().unwrap()).collect()
}}"""
            sol = f"""{sig} {{
    if size == 0 {{ return Vec::new(); }}
    values.chunks(size).map(|c| c.iter().copied().max().unwrap()).collect()
}}"""
            tests = f"""assert_eq!({fn}(&[1, 2, 3], 0), vec![]);
assert_eq!({fn}(&[1, 5, 3], 2), vec![5, 3]);"""
        elif mode == "win":
            sig = f"pub fn {fn}(values: &[i64], size: usize) -> Vec<i64>"
            spec = "Return the maximum of each sliding window of length `size`, returning an empty `Vec` if `size == 0` or `size > values.len()`."
            buggy = f"""{sig} {{
    values.windows(size).map(|w| w.iter().copied().max().unwrap()).collect()
}}"""
            sol = f"""{sig} {{
    if size == 0 {{ return Vec::new(); }}
    values.windows(size).map(|w| w.iter().copied().max().unwrap()).collect()
}}"""
            tests = f"""assert_eq!({fn}(&[1, 2, 3], 0), vec![]);
assert_eq!({fn}(&[1, 5, 3], 2), vec![5, 5]);"""
        else:
            sig = f"pub fn {fn}(values: &[i64], size: usize) -> Vec<Vec<i64>>"
            spec = "Split `values` into chunks of length `size`, returning an empty `Vec` if `size == 0`."
            buggy = f"""{sig} {{
    values.chunks(size).map(|c| c.to_vec()).collect()
}}"""
            sol = f"""{sig} {{
    if size == 0 {{ return Vec::new(); }}
    values.chunks(size).map(|c| c.to_vec()).collect()
}}"""
            tests = f"""assert_eq!({fn}(&[1, 2, 3], 0), Vec::<Vec<i64>>::new());
assert_eq!({fn}(&[1, 2, 3], 2), vec![vec![1, 2], vec![3]]);"""
        hint = "Calls `.chunks(size)` / `.windows(size)` without guarding `size == 0`, which panics in Rust std."
        cases.append(_s(fam, i, "train", "edge_cases", fn, spec, buggy, sol, tests, hint))

    # 33. sem_edge_single_elem_diff (TRAIN)
    fam = "sem_edge_single_elem_diff"
    configs = [
        ("second_largest_distinct", "max2"),
        ("second_smallest_distinct", "min2"),
        ("min_pair_gap_sorted", "min_gap"),
        ("max_pair_profit", "profit"),
        ("runner_up_unique_high", "max2"),
        ("runner_up_unique_low", "min2"),
        ("closest_adjacent_gap", "min_gap"),
        ("best_buy_sell_gain", "profit"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "max2":
            sig = f"pub fn {fn}(values: &[i64]) -> Option<i64>"
            spec = "Return the second-largest DISTINCT integer in `values`, or `None` if fewer than 2 distinct integers exist."
            buggy = f"""{sig} {{
    if values.len() < 2 {{ return None; }}
    let mut v = values.to_vec();
    v.sort();
    Some(v[v.len() - 2])
}}"""
            sol = f"""{sig} {{
    let mut v = values.to_vec();
    v.sort();
    v.dedup();
    if v.len() < 2 {{ None }} else {{ Some(v[v.len() - 2]) }}
}}"""
            tests = f"""assert_eq!({fn}(&[5, 5, 5]), None);
assert_eq!({fn}(&[5, 5, 2, 3]), Some(3));"""
            hint = "Does not deduplicate equal maximums, returning `5` for `[5, 5, 5]` instead of `None`."
        elif mode == "min2":
            sig = f"pub fn {fn}(values: &[i64]) -> Option<i64>"
            spec = "Return the second-smallest DISTINCT integer in `values`, or `None` if fewer than 2 distinct integers exist."
            buggy = f"""{sig} {{
    if values.len() < 2 {{ return None; }}
    let mut v = values.to_vec();
    v.sort();
    Some(v[1])
}}"""
            sol = f"""{sig} {{
    let mut v = values.to_vec();
    v.sort();
    v.dedup();
    v.get(1).copied()
}}"""
            tests = f"""assert_eq!({fn}(&[2, 2, 2]), None);
assert_eq!({fn}(&[2, 2, 5, 3]), Some(3));"""
            hint = "Fails to deduplicate equal minimums, returning `2` on `[2, 2, 2]` instead of `None`."
        elif mode == "min_gap":
            sig = f"pub fn {fn}(values: &[i64]) -> Option<u64>"
            spec = "Return the minimum `abs_diff` between any two elements at different indices in `values`, or `None` if `values.len() < 2`."
            buggy = f"""{sig} {{
    let mut v = values.to_vec();
    v.sort();
    let mut best = u64::MAX;
    for w in v.windows(2) {{
        best = best.min(w[1].abs_diff(w[0]));
    }}
    Some(best)
}}"""
            sol = f"""{sig} {{
    if values.len() < 2 {{ return None; }}
    let mut v = values.to_vec();
    v.sort();
    v.windows(2).map(|w| w[1].abs_diff(w[0])).min()
}}"""
            tests = f"""assert_eq!({fn}(&[]), None);
assert_eq!({fn}(&[42]), None);
assert_eq!({fn}(&[10, 3, 7]), Some(3));"""
            hint = "Returns `Some(u64::MAX)` on empty or 1-element slices instead of `None`."
        else:
            sig = f"pub fn {fn}(prices: &[i64]) -> Option<u64>"
            spec = "Return `Some(max_gain)` for buying at index `i` and selling at `j > i` (`prices[j] - prices[i]` as `u64`, clamped at `0` if prices only fall), or `None` if `prices.len() < 2`."
            buggy = f"""{sig} {{
    let mut min_p = prices.first().copied()?;
    let mut best = 0u64;
    for &p in &prices[1..] {{
        if p > min_p {{
            best = best.max(p.abs_diff(min_p));
        }} else {{
            min_p = p;
        }}
    }}
    Some(best)
}}"""
            sol = f"""{sig} {{
    if prices.len() < 2 {{ return None; }}
    let mut min_p = prices[0];
    let mut best = 0u64;
    for &p in &prices[1..] {{
        if p > min_p {{
            best = best.max(p.abs_diff(min_p));
        }} else {{
            min_p = p;
        }}
    }}
    Some(best)
}}"""
            tests = f"""assert_eq!({fn}(&[]), None);
assert_eq!({fn}(&[10]), None);
assert_eq!({fn}(&[7, 2, 8, 1, 9]), Some(8));"""
            hint = "Returns `Some(0)` for a single-element slice instead of `None`."
        cases.append(_s(fam, i, "train", "edge_cases", fn, spec, buggy, sol, tests, hint))

    # 34. sem_edge_empty_str_split (TRAIN)
    fam = "sem_edge_empty_str_split"
    configs = [
        ("count_comma_tokens", ','),
        ("count_colon_tokens", ':'),
        ("count_pipe_tokens", '|'),
        ("split_nonempty_commas", ','),
        ("split_nonempty_semis", ';'),
        ("count_semi_fields", ';'),
        ("extract_slash_parts", '/'),
        ("count_slash_parts", '/'),
    ]
    for i, (fn, sep) in enumerate(configs):
        is_cnt = fn.startswith("count_")
        if is_cnt:
            sig = f"pub fn {fn}(s: &str) -> usize"
            spec = f"Count `'{sep}'`-delimited fields in `s`, returning `0` when `s` is empty (note: Rust's `\"\".split('{sep}').count()` returns `1`!)."
            buggy = f"""{sig} {{
    s.split('{sep}').count()
}}"""
            sol = f"""{sig} {{
    if s.is_empty() {{ 0 }} else {{ s.split('{sep}').count() }}
}}"""
            tests = f"""assert_eq!({fn}(""), 0);
assert_eq!({fn}("a"), 1);
assert_eq!({fn}(&format!("a{sep}b{sep}c")), 3);"""
        else:
            sig = f"pub fn {fn}(s: &str) -> Vec<String>"
            spec = f"Split `s` on `'{sep}'` into `Vec<String>`, returning an empty `Vec` when `s` is empty."
            buggy = f"""{sig} {{
    s.split('{sep}').map(|p| p.to_string()).collect()
}}"""
            sol = f"""{sig} {{
    if s.is_empty() {{ Vec::new() }} else {{ s.split('{sep}').map(|p| p.to_string()).collect() }}
}}"""
            tests = f"""assert_eq!({fn}(""), Vec::<String>::new());
assert_eq!({fn}(&format!("x{sep}y")), vec!["x", "y"]);"""
        hint = "Rust's `\"\".split(sep)` yields one empty slice `\"\"`, producing count `1` / `vec![\"\"]` on empty input."
        cases.append(_s(fam, i, "train", "edge_cases", fn, spec, buggy, sol, tests, hint))

    # 35. sem_edge_all_negative_max_subarray (TRAIN)
    fam = "sem_edge_all_negative_max_subarray"
    configs = [
        ("max_nonempty_subarray_sum", "max"),
        ("min_nonempty_subarray_sum", "min"),
        ("best_contiguous_gain", "max"),
        ("worst_contiguous_loss", "min"),
        ("kadane_nonempty_max", "max"),
        ("kadane_nonempty_min", "min"),
        ("peak_subslice_sum", "max"),
        ("trough_subslice_sum", "min"),
    ]
    for i, (fn, mode) in enumerate(configs):
        sig = f"pub fn {fn}(values: &[i64]) -> Option<i64>"
        if mode == "max":
            spec = "Return the maximum sum of any NON-EMPTY contiguous subarray of `values` (`None` if `values` is empty). Works even when all values are negative."
            buggy = f"""{sig} {{
    if values.is_empty() {{ return None; }}
    let mut best = 0i64;
    let mut cur = 0i64;
    for &v in values {{
        cur = (cur + v).max(0);
        best = best.max(cur);
    }}
    Some(best)
}}"""
            sol = f"""{sig} {{
    let (&first, rest) = values.split_first()?;
    let mut best = first;
    let mut cur = first;
    for &v in rest {{
        cur = cur.saturating_add(v).max(v);
        best = best.max(cur);
    }}
    Some(best)
}}"""
            tests = f"""assert_eq!({fn}(&[]), None);
assert_eq!({fn}(&[-5, -2, -8]), Some(-2));
assert_eq!({fn}(&[-2, 1, -3, 4, -1, 2, 1]), Some(6));"""
            hint = "Initializes `best = 0` and clamps `cur` at `0`, returning `Some(0)` instead of `Some(-2)` when all elements are negative."
        else:
            spec = "Return the minimum sum of any NON-EMPTY contiguous subarray of `values` (`None` if `values` is empty). Works even when all values are positive."
            buggy = f"""{sig} {{
    if values.is_empty() {{ return None; }}
    let mut best = 0i64;
    let mut cur = 0i64;
    for &v in values {{
        cur = (cur + v).min(0);
        best = best.min(cur);
    }}
    Some(best)
}}"""
            sol = f"""{sig} {{
    let (&first, rest) = values.split_first()?;
    let mut best = first;
    let mut cur = first;
    for &v in rest {{
        cur = cur.saturating_add(v).min(v);
        best = best.min(cur);
    }}
    Some(best)
}}"""
            tests = f"""assert_eq!({fn}(&[]), None);
assert_eq!({fn}(&[5, 2, 8]), Some(2));
assert_eq!({fn}(&[3, -4, 2, -3, -1, 7]), Some(-6));"""
            hint = "Initializes `best = 0` and clamps `cur` at `0`, returning `Some(0)` instead of `Some(2)` when all elements are positive."
        cases.append(_s(fam, i, "train", "edge_cases", fn, spec, buggy, sol, tests, hint))

    # 36. sem_edge_zero_divisor_ratio (VAL)
    fam = "sem_edge_zero_divisor_ratio"
    configs = [
        ("safe_percent_floor", 100),
        ("safe_permille_floor", 1000),
        ("safe_bps_floor", 10_000),
        ("safe_ratio_scaled_100", 100),
        ("compute_completion_pct", 100),
        ("compute_hit_rate_bps", 10_000),
        ("compute_yield_permille", 1000),
        ("compute_scaled_share_100", 100),
    ]
    for i, (fn, scale) in enumerate(configs):
        sig = f"pub fn {fn}(num: u64, den: u64) -> Option<u64>"
        spec = f"Compute `floor(num * {scale} / den)` using `u128` intermediate math to prevent overflow, returning `None` if `den == 0` or the quotient exceeds `u64::MAX`."
        buggy = f"""{sig} {{
    Some((num * {scale}) / den)
}}"""
        sol = f"""{sig} {{
    if den == 0 {{
        return None;
    }}
    let q = (num as u128 * {scale}u128) / (den as u128);
    u64::try_from(q).ok()
}}"""
        tests = f"""assert_eq!({fn}(5, 0), None);
assert_eq!({fn}(u64::MAX, u64::MAX), Some({scale}));
assert_eq!({fn}(1, 4), Some({scale // 4}));"""
        hint = "Panics on `den == 0` and overflows `num * scale` in `u64` for large `num`."
        cases.append(_s(fam, i, "val", "edge_cases", fn, spec, buggy, sol, tests, hint))

    # =========================================================================
    # CLASS 7: MUTATION ALIASING / IN-PLACE / STATE BUGS (6 families: 6 train, 0 val)
    # =========================================================================

    # 37. sem_mut_inplace_shift_overwrite (TRAIN)
    fam = "sem_mut_inplace_shift_overwrite"
    configs = [
        ("shift_right_by_one_fill", "right1"),
        ("rotate_right_by_k", "rot_r"),
        ("shift_left_by_one_fill", "left1"),
        ("rotate_left_by_k", "rot_l"),
        ("slide_right_zero_fill", "right1"),
        ("cyclic_shift_right", "rot_r"),
        ("slide_left_zero_fill", "left1"),
        ("cyclic_shift_left", "rot_l"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "right1":
            sig = f"pub fn {fn}(buf: &mut [i64], fill: i64)"
            spec = "Shift every element of `buf` one position to the right in place (`buf[i]` becomes old `buf[i - 1]`) and set `buf[0] = fill` (no-op if empty)."
            buggy = f"""{sig} {{
    if buf.is_empty() {{ return; }}
    for i in 1..buf.len() {{
        buf[i] = buf[i - 1];
    }}
    buf[0] = fill;
}}"""
            sol = f"""{sig} {{
    if buf.is_empty() {{ return; }}
    for i in (1..buf.len()).rev() {{
        buf[i] = buf[i - 1];
    }}
    buf[0] = fill;
}}"""
            tests = f"""let mut a = vec![1, 2, 3, 4];
{fn}(&mut a, 9);
assert_eq!(a, vec![9, 1, 2, 3]);
let mut e: Vec<i64> = vec![];
{fn}(&mut e, 0);
assert!(e.is_empty());"""
            hint = "Iterates forward `1..buf.len()`, overwriting `buf[i]` with `buf[0]` across the whole slice instead of iterating in reverse."
        elif mode == "left1":
            sig = f"pub fn {fn}(buf: &mut [i64], fill: i64)"
            spec = "Shift every element of `buf` one position to the left in place (`buf[i]` becomes old `buf[i + 1]`) and set the last element to `fill` (no-op if empty)."
            buggy = f"""{sig} {{
    if buf.is_empty() {{ return; }}
    for i in (0..buf.len() - 1).rev() {{
        buf[i] = buf[i + 1];
    }}
    let last = buf.len() - 1;
    buf[last] = fill;
}}"""
            sol = f"""{sig} {{
    if buf.is_empty() {{ return; }}
    for i in 0..buf.len() - 1 {{
        buf[i] = buf[i + 1];
    }}
    let last = buf.len() - 1;
    buf[last] = fill;
}}"""
            tests = f"""let mut a = vec![1, 2, 3, 4];
{fn}(&mut a, 9);
assert_eq!(a, vec![2, 3, 4, 9]);"""
            hint = "Iterates in reverse for a left shift, propagating the last element backward across the entire slice."
        elif mode == "rot_r":
            sig = f"pub fn {fn}(buf: &mut [i64], k: usize)"
            spec = "Rotate `buf` right by `k` positions in place (supporting `k >= buf.len()` and empty slices)."
            buggy = f"""{sig} {{
    if buf.is_empty() {{ return; }}
    buf.rotate_right(k);
}}"""
            sol = f"""{sig} {{
    if buf.is_empty() {{ return; }}
    let shift = k % buf.len();
    buf.rotate_right(shift);
}}"""
            tests = f"""let mut a = vec![1, 2, 3];
{fn}(&mut a, 5);
assert_eq!(a, vec![2, 3, 1]);
let mut e: Vec<i64> = vec![];
{fn}(&mut e, 3);"""
            hint = "`buf.rotate_right(k)` panics when `k > buf.len()` instead of reducing modulo `buf.len()`."
        else:
            sig = f"pub fn {fn}(buf: &mut [i64], k: usize)"
            spec = "Rotate `buf` left by `k` positions in place (supporting `k >= buf.len()` and empty slices)."
            buggy = f"""{sig} {{
    if buf.is_empty() {{ return; }}
    buf.rotate_left(k);
}}"""
            sol = f"""{sig} {{
    if buf.is_empty() {{ return; }}
    let shift = k % buf.len();
    buf.rotate_left(shift);
}}"""
            tests = f"""let mut a = vec![1, 2, 3];
{fn}(&mut a, 5);
assert_eq!(a, vec![3, 1, 2]);"""
            hint = "`buf.rotate_left(k)` panics when `k > buf.len()` instead of reducing modulo `buf.len()`."
        cases.append(_s(fam, i, "train", "mutation_state", fn, spec, buggy, sol, tests, hint))

    # 38. sem_mut_dedup_adjacent_vs_global (TRAIN)
    fam = "sem_mut_dedup_adjacent_vs_global"
    configs = [
        ("unique_order_preserving_i64", "i64"),
        ("unique_order_preserving_str", "str"),
        ("count_distinct_i64_slice", "cnt_i64"),
        ("count_distinct_str_slice", "cnt_str"),
        ("dedup_global_i64", "i64"),
        ("dedup_global_str", "str"),
        ("cardinality_i64_vals", "cnt_i64"),
        ("cardinality_str_vals", "cnt_str"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "i64":
            sig = f"pub fn {fn}(values: &[i64]) -> Vec<i64>"
            spec = "Remove ALL duplicate values from `values`, keeping the first occurrence of each distinct value in original order."
            buggy = f"""{sig} {{
    let mut v = values.to_vec();
    v.dedup();
    v
}}"""
            sol = f"""use std::collections::HashSet;

{sig} {{
    let mut seen = HashSet::new();
    values.iter().copied().filter(|&x| seen.insert(x)).collect()
}}"""
            tests = f"""assert_eq!({fn}(&[1, 2, 1, 3, 2]), vec![1, 2, 3]);"""
        elif mode == "str":
            sig = f"pub fn {fn}(items: &[&str]) -> Vec<String>"
            spec = "Remove ALL duplicate strings from `items`, keeping the first occurrence of each distinct string in original order."
            buggy = f"""{sig} {{
    let mut v: Vec<String> = items.iter().map(|s| s.to_string()).collect();
    v.dedup();
    v
}}"""
            sol = f"""use std::collections::HashSet;

{sig} {{
    let mut seen = HashSet::new();
    items.iter().filter(|&&s| seen.insert(s)).map(|s| s.to_string()).collect()
}}"""
            tests = f"""assert_eq!({fn}(&["a", "b", "a", "c"]), vec!["a", "b", "c"]);"""
        elif mode == "cnt_i64":
            sig = f"pub fn {fn}(values: &[i64]) -> usize"
            spec = "Return the number of distinct integers in `values`."
            buggy = f"""{sig} {{
    let mut v = values.to_vec();
    v.dedup();
    v.len()
}}"""
            sol = f"""use std::collections::HashSet;

{sig} {{
    values.iter().copied().collect::<HashSet<i64>>().len()
}}"""
            tests = f"""assert_eq!({fn}(&[3, 1, 3, 2, 1]), 3);"""
        else:
            sig = f"pub fn {fn}(items: &[&str]) -> usize"
            spec = "Return the number of distinct strings in `items`."
            buggy = f"""{sig} {{
    let mut v = items.to_vec();
    v.dedup();
    v.len()
}}"""
            sol = f"""use std::collections::HashSet;

{sig} {{
    items.iter().copied().collect::<HashSet<&str>>().len()
}}"""
            tests = f"""assert_eq!({fn}(&["x", "y", "x"]), 2);"""
        hint = "`Vec::dedup()` only removes CONSECUTIVE duplicates, leaving non-adjacent duplicates intact."
        cases.append(_s(fam, i, "train", "mutation_state", fn, spec, buggy, sol, tests, hint))

    # 39. sem_mut_stale_accumulator (TRAIN)
    fam = "sem_mut_stale_accumulator"
    configs = [
        ("longest_equal_streak_len", "eq"),
        ("longest_rising_streak_len", "inc"),
        ("longest_falling_streak_len", "dec"),
        ("longest_char_repeat_len", "char"),
        ("max_identical_run", "eq"),
        ("max_increasing_run", "inc"),
        ("max_decreasing_run", "dec"),
        ("max_glyph_repeat", "char"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "char":
            sig = f"pub fn {fn}(s: &str) -> usize"
            spec = "Return the length of the longest run of consecutive identical Unicode characters (`0` if empty)."
            buggy = f"""{sig} {{
    let chars: Vec<char> = s.chars().collect();
    if chars.is_empty() {{ return 0; }}
    let mut best = 1usize;
    let mut cur = 1usize;
    for i in 1..chars.len() {{
        if chars[i] == chars[i - 1] {{
            cur += 1;
            best = best.max(cur);
        }} else {{
            cur = 0;
        }}
    }}
    best
}}"""
            sol = f"""{sig} {{
    let mut best = 0usize;
    let mut cur = 0usize;
    let mut prev: Option<char> = None;
    for c in s.chars() {{
        if prev == Some(c) {{
            cur += 1;
        }} else {{
            cur = 1;
            prev = Some(c);
        }}
        best = best.max(cur);
    }}
    best
}}"""
            tests = f"""assert_eq!({fn}(""), 0);
assert_eq!({fn}("aééé"), 3);"""
        else:
            op = {"eq": "==", "inc": ">", "dec": "<"}[mode]
            w = {"eq": "equal", "inc": "strictly increasing", "dec": "strictly decreasing"}[mode]
            sig = f"pub fn {fn}(values: &[i64]) -> usize"
            spec = f"Return the length of the longest contiguous {w} run in `values` (`0` if empty)."
            buggy = f"""{sig} {{
    if values.is_empty() {{ return 0; }}
    let mut best = 1usize;
    let mut cur = 1usize;
    for i in 1..values.len() {{
        if values[i] {op} values[i - 1] {{
            cur += 1;
            best = best.max(cur);
        }} else {{
            cur = 0;
        }}
    }}
    best
}}"""
            sol = f"""{sig} {{
    if values.is_empty() {{ return 0; }}
    let mut best = 1usize;
    let mut cur = 1usize;
    for i in 1..values.len() {{
        if values[i] {op} values[i - 1] {{
            cur += 1;
            best = best.max(cur);
        }} else {{
            cur = 1;
        }}
    }}
    best
}}"""
            sample = {"eq": "[1, 2, 2, 2]", "inc": "[5, 1, 2, 3]", "dec": "[1, 5, 4, 3]"}[mode]
            tests = f"""assert_eq!({fn}(&[]), 0);
assert_eq!({fn}(&{sample}), 3);"""
        hint = "Resets `cur = 0` instead of `cur = 1` when starting a new run, undercounting every run after the first by 1."
        cases.append(_s(fam, i, "train", "mutation_state", fn, spec, buggy, sol, tests, hint))

    # 40. sem_mut_remove_while_iter_idx (TRAIN)
    fam = "sem_mut_remove_while_iter_idx"
    configs = [
        ("remove_at_indices", "rm_idx"),
        ("drop_even_indices", "even_idx"),
        ("remove_matching_positions", "rm_idx"),
        ("strip_odd_positions", "odd_idx"),
        ("delete_selected_slots", "rm_idx"),
        ("purge_even_positions", "even_idx"),
        ("omit_listed_indices", "rm_idx"),
        ("purge_odd_positions", "odd_idx"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "rm_idx":
            sig = f"pub fn {fn}(items: &mut Vec<i64>, indices: &[usize])"
            spec = "Remove all elements at the original indices listed in `indices` (ignoring duplicates and out-of-bounds indices), preserving the relative order of remaining elements."
            buggy = f"""{sig} {{
    let mut idxs = indices.to_vec();
    idxs.sort();
    idxs.dedup();
    for idx in idxs {{
        if idx < items.len() {{
            items.remove(idx);
        }}
    }}
}}"""
            sol = f"""use std::collections::HashSet;

{sig} {{
    let drop_set: HashSet<usize> = indices.iter().copied().collect();
    let mut i = 0usize;
    items.retain(|_| {{
        let keep = !drop_set.contains(&i);
        i += 1;
        keep
    }});
}}"""
            tests = f"""let mut v = vec![10, 20, 30, 40, 50];
{fn}(&mut v, &[1, 3, 1, 99]);
assert_eq!(v, vec![10, 30, 50]);"""
            hint = "Calls `items.remove(idx)` in ascending index order, shifting subsequent elements left and removing the wrong indices."
        elif mode == "even_idx":
            sig = f"pub fn {fn}(items: &mut Vec<i64>)"
            spec = "Remove all elements originally at even indices (`0, 2, 4, ...`), preserving order of the remaining elements."
            buggy = f"""{sig} {{
    let n = items.len();
    for i in (0..n).step_by(2) {{
        if i < items.len() {{
            items.remove(i);
        }}
    }}
}}"""
            sol = f"""{sig} {{
    let mut i = 0usize;
    items.retain(|_| {{
        let keep = i % 2 == 1;
        i += 1;
        keep
    }});
}}"""
            tests = f"""let mut v = vec![10, 20, 30, 40, 50];
{fn}(&mut v);
assert_eq!(v, vec![20, 40]);"""
            hint = "Calls `items.remove(i)` in ascending order, shifting indices mid-loop."
        else:
            sig = f"pub fn {fn}(items: &mut Vec<i64>)"
            spec = "Remove all elements originally at odd indices (`1, 3, 5, ...`), preserving order of the remaining elements."
            buggy = f"""{sig} {{
    let n = items.len();
    for i in (1..n).step_by(2) {{
        if i < items.len() {{
            items.remove(i);
        }}
    }}
}}"""
            sol = f"""{sig} {{
    let mut i = 0usize;
    items.retain(|_| {{
        let keep = i % 2 == 0;
        i += 1;
        keep
    }});
}}"""
            tests = f"""let mut v = vec![10, 20, 30, 40, 50];
{fn}(&mut v);
assert_eq!(v, vec![10, 30, 50]);"""
            hint = "Calls `items.remove(i)` in ascending order, shifting indices mid-loop."
        cases.append(_s(fam, i, "train", "mutation_state", fn, spec, buggy, sol, tests, hint))

    # 41. sem_mut_grid_visited_late (TRAIN)
    fam = "sem_mut_grid_visited_late"
    configs = [
        ("reachable_node_count", "graph"),
        ("reachable_open_cells", "grid"),
        ("count_bfs_visited_nodes", "graph"),
        ("count_flood_cells", "grid"),
        ("component_card_from_src", "graph"),
        ("open_zone_area", "grid"),
        ("measure_reachable_graph", "graph"),
        ("measure_reachable_grid", "grid"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "graph":
            sig = f"pub fn {fn}(n: usize, edges: &[(usize, usize)], start: usize) -> usize"
            spec = "Count the exact number of distinct vertices reachable from `start` in an undirected graph on `0..n` (`0` if `start >= n`)."
            buggy = f"""use std::collections::VecDeque;

{sig} {{
    if start >= n {{ return 0; }}
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in edges {{
        if u < n && v < n {{ adj[u].push(v); adj[v].push(u); }}
    }}
    let mut vis = vec![false; n];
    let mut q = VecDeque::new();
    q.push_back(start);
    let mut cnt = 0;
    while let Some(u) = q.pop_front() {{
        vis[u] = true;
        cnt += 1;
        for &w in &adj[u] {{
            if !vis[w] {{ q.push_back(w); }}
        }}
    }}
    cnt
}}"""
            sol = f"""use std::collections::VecDeque;

{sig} {{
    if start >= n {{ return 0; }}
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in edges {{
        if u < n && v < n {{ adj[u].push(v); adj[v].push(u); }}
    }}
    let mut vis = vec![false; n];
    let mut q = VecDeque::new();
    vis[start] = true;
    q.push_back(start);
    let mut cnt = 0;
    while let Some(u) = q.pop_front() {{
        cnt += 1;
        for &w in &adj[u] {{
            if !vis[w] {{
                vis[w] = true;
                q.push_back(w);
            }}
        }}
    }}
    cnt
}}"""
            tests = f"""assert_eq!({fn}(4, &[(0, 1), (0, 2), (1, 3), (2, 3)], 0), 4);
assert_eq!({fn}(2, &[], 5), 0);"""
        else:
            sig = f"pub fn {fn}(grid: &[Vec<u8>], sr: usize, sc: usize) -> usize"
            spec = "Count the exact number of `0` cells reachable 4-directionally from `(sr, sc)` (`0` if out of bounds or `grid[sr][sc] != 0`)."
            buggy = f"""use std::collections::VecDeque;

{sig} {{
    if sr >= grid.len() || sc >= grid[sr].len() || grid[sr][sc] != 0 {{ return 0; }}
    let mut vis: Vec<Vec<bool>> = grid.iter().map(|r| vec![false; r.len()]).collect();
    let mut q = VecDeque::new();
    q.push_back((sr, sc));
    let mut cnt = 0;
    while let Some((r, c)) = q.pop_front() {{
        vis[r][c] = true;
        cnt += 1;
        for (dr, dc) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {{
            let (nr, nc) = (r as isize + dr, c as isize + dc);
            if nr >= 0 && nc >= 0 {{
                let (ur, uc) = (nr as usize, nc as usize);
                if ur < grid.len() && uc < grid[ur].len() && !vis[ur][uc] && grid[ur][uc] == 0 {{
                    q.push_back((ur, uc));
                }}
            }}
        }}
    }}
    cnt
}}"""
            sol = f"""use std::collections::VecDeque;

{sig} {{
    if sr >= grid.len() || sc >= grid[sr].len() || grid[sr][sc] != 0 {{ return 0; }}
    let mut vis: Vec<Vec<bool>> = grid.iter().map(|r| vec![false; r.len()]).collect();
    let mut q = VecDeque::new();
    vis[sr][sc] = true;
    q.push_back((sr, sc));
    let mut cnt = 0;
    while let Some((r, c)) = q.pop_front() {{
        cnt += 1;
        for (dr, dc) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {{
            let (nr, nc) = (r as isize + dr, c as isize + dc);
            if nr >= 0 && nc >= 0 {{
                let (ur, uc) = (nr as usize, nc as usize);
                if ur < grid.len() && uc < grid[ur].len() && !vis[ur][uc] && grid[ur][uc] == 0 {{
                    vis[ur][uc] = true;
                    q.push_back((ur, uc));
                }}
            }}
        }}
    }}
    cnt
}}"""
            tests = f"""let g = vec![vec![0, 0], vec![0, 0]];
assert_eq!({fn}(&g, 0, 0), 4);"""
        hint = "Marks nodes visited on pop instead of on enqueue, causing diamond/cycle nodes to be enqueued and counted multiple times."
        cases.append(_s(fam, i, "train", "mutation_state", fn, spec, buggy, sol, tests, hint))

    # 42. sem_mut_shadowed_update (TRAIN)
    fam = "sem_mut_shadowed_update"
    configs = [
        ("scale_values_in_place", "scale"),
        ("clamp_values_in_place", "clamp"),
        ("increment_map_counters", "map_inc"),
        ("zero_negatives_in_place", "zero_neg"),
        ("double_slice_elements", "scale"),
        ("bound_slice_elements", "clamp"),
        ("bump_key_tallies", "map_inc"),
        ("rectify_slice_in_place", "zero_neg"),
    ]
    for i, (fn, mode) in enumerate(configs):
        if mode == "scale":
            sig = f"pub fn {fn}(values: &mut [i64], factor: i64)"
            spec = "Multiply each element of `values` in place by `factor` using `saturating_mul`."
            buggy = f"""{sig} {{
    for &v in values.iter() {{
        let _scaled = v.saturating_mul(factor);
    }}
}}"""
            sol = f"""{sig} {{
    for v in values.iter_mut() {{
        *v = v.saturating_mul(factor);
    }}
}}"""
            tests = f"""let mut a = vec![2, -3, 5];
{fn}(&mut a, 3);
assert_eq!(a, vec![6, -9, 15]);"""
        elif mode == "clamp":
            sig = f"pub fn {fn}(values: &mut [i64], lo: i64, hi: i64)"
            spec = "Clamp each element of `values` in place to `[lo, hi]` (no-op if `lo > hi`)."
            buggy = f"""{sig} {{
    if lo > hi {{ return; }}
    for &mut mut v in values.iter_mut() {{
        v = v.clamp(lo, hi);
        let _ = v;
    }}
}}"""
            sol = f"""{sig} {{
    if lo > hi {{ return; }}
    for v in values.iter_mut() {{
        *v = (*v).clamp(lo, hi);
    }}
}}"""
            tests = f"""let mut a = vec![-5, 3, 20];
{fn}(&mut a, 0, 10);
assert_eq!(a, vec![0, 3, 10]);"""
        elif mode == "map_inc":
            sig = f"pub fn {fn}(counts: &mut std::collections::HashMap<String, i64>, keys: &[&str], delta: i64)"
            spec = "Add `delta` (saturating) to each key in `keys`, inserting `delta` if absent."
            buggy = f"""{sig} {{
    for &k in keys {{
        let mut cur = counts.get(k).copied().unwrap_or(0);
        cur = cur.saturating_add(delta);
        let _ = cur;
    }}
}}"""
            sol = f"""{sig} {{
    for &k in keys {{
        let e = counts.entry(k.to_string()).or_insert(0);
        *e = e.saturating_add(delta);
    }}
}}"""
            tests = f"""let mut m = std::collections::HashMap::new();
{fn}(&mut m, &["a", "b", "a"], 2);
assert_eq!(m.get("a"), Some(&4));
assert_eq!(m.get("b"), Some(&2));"""
        else:
            sig = f"pub fn {fn}(values: &mut [i64])"
            spec = "Replace every negative element in `values` with `0` in place."
            buggy = f"""{sig} {{
    for &mut mut v in values.iter_mut() {{
        if v < 0 {{ v = 0; }}
        let _ = v;
    }}
}}"""
            sol = f"""{sig} {{
    for v in values.iter_mut() {{
        if *v < 0 {{ *v = 0; }}
    }}
}}"""
            tests = f"""let mut a = vec![-3, 0, 4, -1];
{fn}(&mut a);
assert_eq!(a, vec![0, 0, 4, 0]);"""
        hint = "Mutates a copied local `i64` binding instead of writing back through `&mut` into the collection."
        cases.append(_s(fam, i, "train", "mutation_state", fn, spec, buggy, sol, tests, hint))

    return cases
