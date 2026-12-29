"""Strict noUncheckedIndexedAccess + exactOptionalPropertyTypes repair families for TS-R2.

Includes BOTH single-file repairs and 2-file cross-module repairs (`<<<FILE: src/...>>>`).
8 train families x 24 + 2 val families x 18 = 228 tasks.

Train families (8):
  1. repair_indexed_arrays       (single-file noUncheckedIndexedAccess)
  2. repair_indexed_records      (single-file noUncheckedIndexedAccess)
  3. repair_exact_optional_single(single-file exactOptionalPropertyTypes: true)
  4. repair_narrowing_bugs       (single-file strict narrowing / catch unknown)
  5. repair_2file_contract       (2-file exactOptionalPropertyTypes + interface drift)
  6. repair_2file_indexed        (2-file noUncheckedIndexedAccess)
  7. repair_2file_generics       (2-file cross-module generics)
  8. repair_runtime_strict_logic (single-file strict TS runtime logic bugs)

Val families (2, strictly held-out):
  9. val_repair_2file_exact_opt  (2-file exactOptionalPropertyTypes + indexed)
 10. val_repair_async_strict     (single-file strict async/abort/optional repairs)
"""

from __future__ import annotations

from ts_v4_lib import TsSpec


def _srep(
    task_id: str,
    family: str,
    split: str,
    difficulty: str,
    description: str,
    broken: str,
    fixed: str,
    test_code: str,
    hint: str,
    prompt_variant: int,
    exact_optional: bool = False,
) -> TsSpec:
    return TsSpec(
        task_id=task_id,
        family=family,
        category="strict_repair",
        split=split,
        mode="single_repair",
        difficulty=difficulty,
        description=description,
        api_signature="",
        broken_files={"src/solution.ts": broken.strip() + "\n"},
        reference_files={"src/solution.ts": fixed.strip() + "\n"},
        test_code=test_code.strip() + "\n",
        compiler_hint=hint,
        exact_optional=exact_optional,
        prompt_variant=prompt_variant,
    )


def _mrep(
    task_id: str,
    family: str,
    split: str,
    difficulty: str,
    description: str,
    broken_files: dict[str, str],
    fixed_files: dict[str, str],
    test_code: str,
    hint: str,
    prompt_variant: int,
    exact_optional: bool = False,
) -> TsSpec:
    return TsSpec(
        task_id=task_id,
        family=family,
        category="strict_repair_2file",
        split=split,
        mode="multifile_repair",
        difficulty=difficulty,
        description=description,
        api_signature="",
        broken_files={k: v.strip() + "\n" for k, v in broken_files.items()},
        reference_files={k: v.strip() + "\n" for k, v in fixed_files.items()},
        test_code=test_code.strip() + "\n",
        compiler_hint=hint,
        exact_optional=exact_optional,
        prompt_variant=prompt_variant,
    )


def _build_indexed_arrays() -> list[TsSpec]:
    fam = "repair_indexed_arrays"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Sliding window max sum under noUncheckedIndexedAccess (4 variants)
    for t_name, fn_name in [
        ("WindowMaxResult", "maxWindowTotal"),
        ("SlicePeak", "bestContiguousSum"),
        ("SpanPeak", "highestSpanSum"),
        ("FramePeak", "maxKWindowSum"),
    ]:
        broken = f"""
export interface {t_name} {{ readonly sum: number; readonly startIndex: number; }}
export function {fn_name}(nums: readonly number[], k: number): {t_name} | null {{
  if (k <= 0 || k > nums.length) return null;
  let win = 0;
  for (let i = 0; i < k; i++) win += nums[i];
  let best = win;
  let startIndex = 0;
  for (let i = k; i < nums.length; i++) {{
    win += nums[i] - nums[i - k];
    if (win > best) {{ best = win; startIndex = i - k + 1; }}
  }}
  return {{ sum: best, startIndex }};
}}
"""
        fixed = f"""
export interface {t_name} {{ readonly sum: number; readonly startIndex: number; }}
export function {fn_name}(nums: readonly number[], k: number): {t_name} | null {{
  if (!Number.isInteger(k) || k <= 0 || k > nums.length) return null;
  let win = 0;
  for (let i = 0; i < k; i++) {{
    const v = nums[i];
    if (v === undefined) return null;
    win += v;
  }}
  let best = win;
  let startIndex = 0;
  for (let i = k; i < nums.length; i++) {{
    const addV = nums[i];
    const dropV = nums[i - k];
    if (addV === undefined || dropV === undefined) break;
    win += addV - dropV;
    if (win > best) {{
      best = win;
      startIndex = i - k + 1;
    }}
  }}
  return {{ sum: best, startIndex }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}([1, 4, 2, 10, 2, 3], 3), {{ sum: 16, startIndex: 1 }});
assertEq({fn_name}([-5, -2, -8], 2), {{ sum: -7, startIndex: 0 }});
assertEq({fn_name}([1, 2], 5), null);
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix `noUncheckedIndexedAccess` errors in `{fn_name}` finding max sum window of length `k`.", broken, fixed, test, "TS2532: Object is possibly 'undefined' when indexing `nums[i]`.", idx))
        idx += 1

    # Archetype 2: 2D grid 4-neighbor sum under noUncheckedIndexedAccess (4 variants)
    for t_name, fn_name in [
        ("GridCoord", "sumOrthogonalNeighbors"),
        ("CellPos", "neighborTotal"),
        ("MatrixPoint", "sumAdjacentCells"),
        ("BoardCell", "cardinalNeighborSum"),
    ]:
        broken = f"""
export interface {t_name} {{ readonly row: number; readonly col: number; }}
export function {fn_name}(grid: readonly (readonly number[])[], pos: {t_name}): number {{
  const dirs = [[-1, 0], [1, 0], [0, -1], [0, 1]] as const;
  let total = 0;
  for (const [dr, dc] of dirs) {{
    const r = pos.row + dr;
    const c = pos.col + dc;
    if (r >= 0 && r < grid.length && c >= 0 && c < grid[r].length) {{
      total += grid[r][c];
    }}
  }}
  return total;
}}
"""
        fixed = f"""
export interface {t_name} {{ readonly row: number; readonly col: number; }}
export function {fn_name}(grid: readonly (readonly number[])[], pos: {t_name}): number {{
  const dirs: ReadonlyArray<readonly [number, number]> = [[-1, 0], [1, 0], [0, -1], [0, 1]];
  let total = 0;
  for (const [dr, dc] of dirs) {{
    const row = grid[pos.row + dr];
    if (row === undefined) continue;
    const cell = row[pos.col + dc];
    if (cell !== undefined) total += cell;
  }}
  return total;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const g = [[1, 2, 3], [4, 5, 6], [7, 8, 9]];
assertEq({fn_name}(g, {{ row: 1, col: 1 }}), 20);
assertEq({fn_name}(g, {{ row: 0, col: 0 }}), 6);
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix 2D matrix indexing errors in `{fn_name}` under `noUncheckedIndexedAccess`.", broken, fixed, test, "TS2532: `grid[r]` and `grid[r][c]` are possibly 'undefined'.", idx))
        idx += 1

    # Archetype 3: Binary search insertion index / lower bound (4 variants)
    for t_name, fn_name in [
        ("SearchBound", "lowerBoundIndex"),
        ("SortedLookup", "findInsertIndex"),
        ("BisectPos", "bisectLeftStrict"),
        ("RankIndex", "binaryLowerBound"),
    ]:
        broken = f"""
export type {t_name} = number;
export function {fn_name}(sorted: readonly number[], target: number): {t_name} {{
  let lo = 0;
  let hi = sorted.length;
  while (lo < hi) {{
    const mid = (lo + hi) >>> 1;
    if (sorted[mid] < target) lo = mid + 1;
    else hi = mid;
  }}
  return lo;
}}
"""
        fixed = f"""
export type {t_name} = number;
export function {fn_name}(sorted: readonly number[], target: number): {t_name} {{
  let lo = 0;
  let hi = sorted.length;
  while (lo < hi) {{
    const mid = (lo + hi) >>> 1;
    const val = sorted[mid];
    if (val !== undefined && val < target) lo = mid + 1;
    else hi = mid;
  }}
  return lo;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}([1, 3, 3, 7], 3), 1);
assertEq({fn_name}([1, 3, 3, 7], 0), 0);
assertEq({fn_name}([1, 3, 3, 7], 9), 4);
assertEq({fn_name}([], 5), 0);
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix unchecked array access `sorted[mid]` in binary search `{fn_name}`.", broken, fixed, test, "TS2532: `sorted[mid]` is possibly 'undefined'.", idx))
        idx += 1

    # Archetype 4: Run-length encoder under noUncheckedIndexedAccess (4 variants)
    for t_name, fn_name in [
        ("RunEntry", "encodeRunsStrict"),
        ("CompressedRun", "runLengthEncode"),
        ("SpanRun", "compressRuns"),
        ("StreakItem", "packStreaks"),
    ]:
        broken = f"""
export interface {t_name}<T> {{ readonly value: T; readonly count: number; }}
export function {fn_name}<T>(items: readonly T[]): {t_name}<T>[] {{
  if (items.length === 0) return [];
  const out: {{ value: T; count: number }}[] = [{{ value: items[0], count: 1 }}];
  for (let i = 1; i < items.length; i++) {{
    const prev = out[out.length - 1];
    if (Object.is(items[i], prev.value)) prev.count++;
    else out.push({{ value: items[i], count: 1 }});
  }}
  return out;
}}
"""
        fixed = f"""
export interface {t_name}<T> {{ readonly value: T; readonly count: number; }}
export function {fn_name}<T>(items: readonly T[]): {t_name}<T>[] {{
  const out: Array<{{ value: T; count: number }}> = [];
  for (const item of items) {{
    const prev = out[out.length - 1];
    if (prev !== undefined && Object.is(item, prev.value)) {{
      prev.count++;
    }} else {{
      out.push({{ value: item, count: 1 }});
    }}
  }}
  return out;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}(["a", "a", "b", "c", "c", "c"]), [{{ value: "a", count: 2 }}, {{ value: "b", count: 1 }}, {{ value: "c", count: 3 }}]);
assertEq({fn_name}([]), []);
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix unchecked indexing in run-length encoder `{fn_name}`.", broken, fixed, test, "TS2322 / TS2532 under noUncheckedIndexedAccess.", idx))
        idx += 1

    # Archetype 5: In-place Fisher-Yates / deterministic swap-partition under noUncheckedIndexedAccess (4 variants)
    for t_name, fn_name in [
        ("RotatedSlice", "rotateArrayRight"),
        ("ShiftedSeq", "cyclicShiftRight"),
        ("WrappedArr", "shiftRightByK"),
        ("CycledList", "rotateItemsRight"),
    ]:
        broken = f"""
export type {t_name}<T> = T[];
export function {fn_name}<T>(items: readonly T[], steps: number): {t_name}<T> {{
  const n = items.length;
  if (n === 0) return [];
  const k = ((steps % n) + n) % n;
  const out = new Array<T>(n);
  for (let i = 0; i < n; i++) {{
    out[(i + k) % n] = items[i];
  }}
  return out;
}}
"""
        fixed = f"""
export type {t_name}<T> = T[];
export function {fn_name}<T>(items: readonly T[], steps: number): {t_name}<T> {{
  const n = items.length;
  if (n === 0) return [];
  const k = ((steps % n) + n) % n;
  if (k === 0) return [...items];
  return [...items.slice(n - k), ...items.slice(0, n - k)];
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}([1, 2, 3, 4, 5], 2), [4, 5, 1, 2, 3]);
assertEq({fn_name}([1, 2, 3], -1), [2, 3, 1]);
assertEq({fn_name}([], 3), []);
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix `noUncheckedIndexedAccess` assignment error in `{fn_name}`.", broken, fixed, test, "TS2322: Type 'T | undefined' is not assignable to type 'T'.", idx))
        idx += 1

    # Archetype 6: Merge two sorted arrays strictly without unchecked index reads (4 variants)
    for t_name, fn_name in [
        ("MergedSorted", "mergeSortedStrict"),
        ("CombinedAsc", "mergeTwoSorted"),
        ("SortedUnion", "interleaveSorted"),
        ("AscMerge", "mergeOrderedArrays"),
    ]:
        broken = f"""
export type {t_name} = number[];
export function {fn_name}(a: readonly number[], b: readonly number[]): {t_name} {{
  const out: number[] = [];
  let i = 0, j = 0;
  while (i < a.length && j < b.length) {{
    if (a[i] <= b[j]) out.push(a[i++]);
    else out.push(b[j++]);
  }}
  while (i < a.length) out.push(a[i++]);
  while (j < b.length) out.push(b[j++]);
  return out;
}}
"""
        fixed = f"""
export type {t_name} = number[];
export function {fn_name}(a: readonly number[], b: readonly number[]): {t_name} {{
  const out: number[] = [];
  let i = 0;
  let j = 0;
  while (i < a.length && j < b.length) {{
    const va = a[i];
    const vb = b[j];
    if (va === undefined || vb === undefined) break;
    if (va <= vb) {{
      out.push(va);
      i++;
    }} else {{
      out.push(vb);
      j++;
    }}
  }}
  while (i < a.length) {{
    const va = a[i++];
    if (va !== undefined) out.push(va);
  }}
  while (j < b.length) {{
    const vb = b[j++];
    if (vb !== undefined) out.push(vb);
  }}
  return out;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}([1, 4, 7], [2, 3, 7, 9]), [1, 2, 3, 4, 7, 7, 9]);
assertEq({fn_name}([], [5]), [5]);
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix `noUncheckedIndexedAccess` errors in two-pointer merge `{fn_name}`.", broken, fixed, test, "TS2532 / TS2345 on `a[i]` and `b[j]`.", idx))
        idx += 1

    return out


def _build_indexed_records() -> list[TsSpec]:
    fam = "repair_indexed_records"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Histogram counter on Record<string, number> (4 variants)
    for t_name, fn_name in [
        ("WordFreqMap", "countTokenFreqs"),
        ("TagCounts", "tallyStringTags"),
        ("LabelHist", "buildLabelHistogram"),
        ("KeyTally", "countOccurrences"),
    ]:
        broken = f"""
export type {t_name} = Record<string, number>;
export function {fn_name}(tokens: readonly string[]): {t_name} {{
  const counts: Record<string, number> = {{}};
  for (const raw of tokens) {{
    const t = raw.trim().toLowerCase();
    if (!t) continue;
    counts[t] = counts[t] + 1;
  }}
  return counts;
}}
"""
        fixed = f"""
export type {t_name} = Record<string, number>;
export function {fn_name}(tokens: readonly string[]): {t_name} {{
  const counts: Record<string, number> = Object.create(null) as Record<string, number>;
  for (const raw of tokens) {{
    const t = raw.trim().toLowerCase();
    if (!t) continue;
    counts[t] = (counts[t] ?? 0) + 1;
  }}
  return {{ ...counts }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}(["Go", " go ", "", "TS", "ts"]), {{ go: 2, ts: 2 }});
assertEq({fn_name}(["constructor", "toString"]), {{ constructor: 1, tostring: 1 }});
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix `noUncheckedIndexedAccess` (and prototype-key safety) in `{fn_name}`.", broken, fixed, test, "TS2532: `counts[t]` is possibly 'undefined'.", idx))
        idx += 1

    # Archetype 2: Inverted index Record<string, string[]> builder (4 variants)
    for t_name, fn_name in [
        ("InvertedDocMap", "buildInvertedIndex"),
        ("TagDocIndex", "indexDocsByTag"),
        ("TermPostings", "createPostingsMap"),
        ("KeywordIndex", "mapTermsToIds"),
    ]:
        broken = f"""
export interface {t_name}Doc {{ readonly id: string; readonly tags: readonly string[]; }}
export function {fn_name}(docs: readonly {t_name}Doc[]): Record<string, string[]> {{
  const index: Record<string, string[]> = {{}};
  for (const doc of docs) {{
    for (const tag of doc.tags) {{
      if (!index[tag]) index[tag] = [];
      index[tag].push(doc.id);
    }}
  }}
  return index;
}}
"""
        fixed = f"""
export interface {t_name}Doc {{ readonly id: string; readonly tags: readonly string[]; }}
export function {fn_name}(docs: readonly {t_name}Doc[]): Record<string, string[]> {{
  const index: Record<string, string[]> = {{}};
  for (const doc of docs) {{
    for (const tag of doc.tags) {{
      let bucket = index[tag];
      if (bucket === undefined) {{
        bucket = [];
        index[tag] = bucket;
      }}
      if (!bucket.includes(doc.id)) bucket.push(doc.id);
    }}
  }}
  return index;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}([{{ id: "d1", tags: ["a", "b", "a"] }}, {{ id: "d2", tags: ["b"] }}]), {{ a: ["d1"], b: ["d1", "d2"] }});
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix unchecked Record bucket indexing and deduplicate doc IDs per tag in `{fn_name}`.", broken, fixed, test, "TS2532: `index[tag]` is possibly 'undefined'.", idx))
        idx += 1

    # Archetype 3: Adjacency list degree calculator on Record<string, string[]> (4 variants)
    for t_name, fn_name in [
        ("DegreeStats", "computeNodeDegrees"),
        ("GraphDegrees", "tallyEdgeDegrees"),
        ("VertexDegree", "countInOutDegrees"),
        ("EdgeDegreeMap", "summarizeGraphDegrees"),
    ]:
        broken = f"""
export interface {t_name} {{ readonly inDeg: number; readonly outDeg: number; }}
export function {fn_name}(edges: ReadonlyArray<readonly [string, string]>): Record<string, {t_name}> {{
  const map: Record<string, {{ inDeg: number; outDeg: number }}> = {{}};
  for (const [u, v] of edges) {{
    if (!(u in map)) map[u] = {{ inDeg: 0, outDeg: 0 }};
    if (!(v in map)) map[v] = {{ inDeg: 0, outDeg: 0 }};
  }}
  for (const [u, v] of edges) {{
    map[u].outDeg++;
    map[v].inDeg++;
  }}
  return map;
}}
"""
        fixed = f"""
export interface {t_name} {{ readonly inDeg: number; readonly outDeg: number; }}
export function {fn_name}(edges: ReadonlyArray<readonly [string, string]>): Record<string, {t_name}> {{
  const map: Record<string, {{ inDeg: number; outDeg: number }}> = {{}};
  const ensure = (node: string): {{ inDeg: number; outDeg: number }} => {{
    let rec = map[node];
    if (rec === undefined) {{
      rec = {{ inDeg: 0, outDeg: 0 }};
      map[node] = rec;
    }}
    return rec;
  }};
  for (const [u, v] of edges) {{
    ensure(u).outDeg++;
    ensure(v).inDeg++;
  }}
  return map;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}([["a", "b"], ["a", "c"], ["b", "c"]]), {{
  a: {{ inDeg: 0, outDeg: 2 }},
  b: {{ inDeg: 1, outDeg: 1 }},
  c: {{ inDeg: 2, outDeg: 0 }},
}});
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix `noUncheckedIndexedAccess` property mutations on `map[u]` and `map[v]` in `{fn_name}`.", broken, fixed, test, "TS2532: `map[u]` / `map[v]` is possibly 'undefined'.", idx))
        idx += 1

    # Archetype 4: Top-K frequency keys from Record/Map (4 variants)
    for t_name, fn_name in [
        ("TopFreqEntry", "topKFrequent"),
        ("RankedToken", "mostCommonTokens"),
        ("HotKeyStat", "selectTopKKeys"),
        ("FreqRankItem", "extractTopK"),
    ]:
        broken = f"""
export interface {t_name} {{ readonly key: string; readonly count: number; }}
export function {fn_name}(items: readonly string[], k: number): {t_name}[] {{
  const freq: Record<string, number> = {{}};
  for (const it of items) freq[it] = freq[it] + 1;
  return Object.keys(freq)
    .map((key) => ({{ key, count: freq[key] }}))
    .sort((a, b) => b.count - a.count || a.key.localeCompare(b.key))
    .slice(0, Math.max(0, k));
}}
"""
        fixed = f"""
export interface {t_name} {{ readonly key: string; readonly count: number; }}
export function {fn_name}(items: readonly string[], k: number): {t_name}[] {{
  const freq = new Map<string, number>();
  for (const it of items) freq.set(it, (freq.get(it) ?? 0) + 1);
  return [...freq.entries()]
    .map(([key, count]) => ({{ key, count }}))
    .sort((a, b) => b.count - a.count || a.key.localeCompare(b.key))
    .slice(0, Math.max(0, k));
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}(["b", "a", "b", "c", "a", "a"], 2), [{{ key: "a", count: 3 }}, {{ key: "b", count: 2 }}]);
assertEq({fn_name}(["x", "a"], 1), [{{ key: "a", count: 1 }}]);
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix `noUncheckedIndexedAccess` errors in `{fn_name}` returning top-K items sorted by descending count then key.", broken, fixed, test, "TS2532 / TS2322 on `freq[key]`.", idx))
        idx += 1

    # Archetype 5: Nested two-level Record<string, Record<string, number>> aggregator (4 variants)
    for t_name, fn_name in [
        ("SalesCell", "pivotSumTable"),
        ("MetricPivot", "aggregateNestedMap"),
        ("RegionMetric", "rollupTwoLevel"),
        ("PivotEntry", "sumByRowAndCol"),
    ]:
        broken = f"""
export interface {t_name} {{ readonly row: string; readonly col: string; readonly amount: number; }}
export function {fn_name}(entries: readonly {t_name}[]): Record<string, Record<string, number>> {{
  const out: Record<string, Record<string, number>> = {{}};
  for (const e of entries) {{
    if (!out[e.row]) out[e.row] = {{}};
    out[e.row][e.col] = (out[e.row][e.col] ?? 0) + e.amount;
  }}
  return out;
}}
"""
        fixed = f"""
export interface {t_name} {{ readonly row: string; readonly col: string; readonly amount: number; }}
export function {fn_name}(entries: readonly {t_name}[]): Record<string, Record<string, number>> {{
  const out: Record<string, Record<string, number>> = {{}};
  for (const e of entries) {{
    let rowRec = out[e.row];
    if (rowRec === undefined) {{
      rowRec = {{}};
      out[e.row] = rowRec;
    }}
    rowRec[e.col] = (rowRec[e.col] ?? 0) + e.amount;
  }}
  return out;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}([
  {{ row: "us", col: "q1", amount: 10 }},
  {{ row: "us", col: "q1", amount: 5 }},
  {{ row: "eu", col: "q2", amount: 8 }},
]), {{ us: {{ q1: 15 }}, eu: {{ q2: 8 }} }});
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix nested Record indexing errors in `{fn_name}` under `noUncheckedIndexedAccess`.", broken, fixed, test, "TS2532: `out[e.row]` is possibly 'undefined'.", idx))
        idx += 1

    # Archetype 6: Map-backed running average per key (4 variants)
    for t_name, fn_name in [
        ("SamplePoint", "averageByKey"),
        ("MetricSample", "meanPerGroup"),
        ("ReadingEntry", "computeGroupMeans"),
        ("ProbeReading", "groupAverages"),
    ]:
        broken = f"""
export interface {t_name} {{ readonly key: string; readonly value: number; }}
export function {fn_name}(samples: readonly {t_name}[]): Record<string, number> {{
  const sums: Record<string, {{ total: number; count: number }}> = {{}};
  for (const s of samples) {{
    if (!sums[s.key]) sums[s.key] = {{ total: 0, count: 0 }};
    sums[s.key].total += s.value;
    sums[s.key].count += 1;
  }}
  const res: Record<string, number> = {{}};
  for (const k of Object.keys(sums)) {{
    res[k] = sums[k].total / sums[k].count;
  }}
  return res;
}}
"""
        fixed = f"""
export interface {t_name} {{ readonly key: string; readonly value: number; }}
export function {fn_name}(samples: readonly {t_name}[]): Record<string, number> {{
  const sums = new Map<string, {{ total: number; count: number }}>();
  for (const s of samples) {{
    const cur = sums.get(s.key);
    if (cur === undefined) sums.set(s.key, {{ total: s.value, count: 1 }});
    else {{
      cur.total += s.value;
      cur.count += 1;
    }}
  }}
  const res: Record<string, number> = {{}};
  for (const [k, acc] of sums.entries()) {{
    res[k] = acc.total / acc.count;
  }}
  return res;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}([{{ key: "a", value: 10 }}, {{ key: "a", value: 20 }}, {{ key: "b", value: 5 }}]), {{ a: 15, b: 5 }});
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix `noUncheckedIndexedAccess` errors in `{fn_name}` computing per-key averages.", broken, fixed, test, "TS2532: `sums[s.key]` and `sums[k]` are possibly 'undefined'.", idx))
        idx += 1

    return out


def _build_exact_optional_single() -> list[TsSpec]:
    fam = "repair_exact_optional_single"
    out: list[TsSpec] = []
    idx = 0

    # ALL 24 tasks here enable `exactOptionalPropertyTypes: true`!
    # Archetype 1: Constructing interface with optional property from `string | undefined` (4 variants)
    for t_name, fn_name in [
        ("ProfileDto", "buildProfileDto"),
        ("UserCard", "createUserCard"),
        ("MemberBadge", "makeMemberBadge"),
        ("AccountMeta", "composeAccountMeta"),
    ]:
        broken = f"""
export interface {t_name} {{
  readonly id: string;
  readonly nickname?: string;
  readonly bio?: string;
}}
export function {fn_name}(id: string, nickname: string | undefined, bio: string | undefined): {t_name} {{
  return {{ id, nickname: nickname?.trim() || undefined, bio: bio?.trim() || undefined }};
}}
"""
        fixed = f"""
export interface {t_name} {{
  readonly id: string;
  readonly nickname?: string;
  readonly bio?: string;
}}
export function {fn_name}(id: string, nickname: string | undefined, bio: string | undefined): {t_name} {{
  const cleanNick = nickname?.trim();
  const cleanBio = bio?.trim();
  return {{
    id,
    ...(cleanNick ? {{ nickname: cleanNick }} : {{}}),
    ...(cleanBio ? {{ bio: cleanBio }} : {{}}),
  }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const a = {fn_name}("u1", "  ada ", undefined);
assertEq(a, {{ id: "u1", nickname: "ada" }});
assert(!("bio" in a), "omitted optional key must not exist with undefined value");
const b = {fn_name}("u2", "   ", "dev");
assertEq(b, {{ id: "u2", bio: "dev" }});
assert(!("nickname" in b));
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "hard", f"Fix `exactOptionalPropertyTypes` violation in `{fn_name}` so empty/undefined optional fields are omitted rather than assigned `undefined`.", broken, fixed, test, "TS2375: Type '{ id: string; nickname: string | undefined; ... }' is not assignable with 'exactOptionalPropertyTypes: true'.", idx, exact_optional=True))
        idx += 1

    # Archetype 2: Partial patch sanitizer stripping undefined keys under exactOptionalPropertyTypes (4 variants)
    for t_name, fn_name in [
        ("ServerOpts", "mergeServerOpts"),
        ("ClientPrefs", "applyClientPrefs"),
        ("RunnerCfg", "patchRunnerCfg"),
        ("HttpConfig", "updateHttpConfig"),
    ]:
        broken = f"""
export interface {t_name} {{
  readonly host: string;
  readonly timeoutMs?: number;
  readonly retries?: number;
}}
export function {fn_name}(
  base: {t_name},
  patch: {{ readonly host?: string | undefined; readonly timeoutMs?: number | undefined; readonly retries?: number | undefined }},
): {t_name} {{
  return {{
    host: patch.host ?? base.host,
    timeoutMs: patch.timeoutMs ?? base.timeoutMs,
    retries: patch.retries ?? base.retries,
  }};
}}
"""
        fixed = f"""
export interface {t_name} {{
  readonly host: string;
  readonly timeoutMs?: number;
  readonly retries?: number;
}}
export function {fn_name}(
  base: {t_name},
  patch: {{ readonly host?: string | undefined; readonly timeoutMs?: number | undefined; readonly retries?: number | undefined }},
): {t_name} {{
  const timeoutMs = patch.timeoutMs ?? base.timeoutMs;
  const retries = patch.retries ?? base.retries;
  return {{
    host: patch.host ?? base.host,
    ...(timeoutMs !== undefined ? {{ timeoutMs }} : {{}}),
    ...(retries !== undefined ? {{ retries }} : {{}}),
  }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const m1 = {fn_name}({{ host: "a", retries: 2 }}, {{ timeoutMs: 0 }});
assertEq(m1, {{ host: "a", timeoutMs: 0, retries: 2 }});
const m2 = {fn_name}({{ host: "a" }}, {{ timeoutMs: undefined }});
assertEq(m2, {{ host: "a" }});
assert(!("timeoutMs" in m2) && !("retries" in m2));
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "hard", f"Fix `exactOptionalPropertyTypes` error in `{fn_name}` while preserving `0` values and omitting absent optional fields.", broken, fixed, test, "TS2375: Type 'number | undefined' is not assignable to optional property with exactOptionalPropertyTypes.", idx, exact_optional=True))
        idx += 1

    # Archetype 3: Clearing/resetting an optional field via `delete` instead of `= undefined` (4 variants)
    for t_name, fn_name in [
        ("DraftTicket", "clearAssignee"),
        ("TaskRecord", "resetOwner"),
        ("NoteItem", "clearReminder"),
        ("EventDraft", "clearLocation"),
    ]:
        broken = f"""
export interface {t_name} {{
  id: string;
  owner?: string;
}}
export function {fn_name}(src: Readonly<{t_name}>, nextOwner: string | null): {t_name} {{
  const copy: {t_name} = {{ ...src }};
  if (nextOwner === null) {{
    copy.owner = undefined;
  }} else {{
    copy.owner = nextOwner;
  }}
  return copy;
}}
"""
        fixed = f"""
export interface {t_name} {{
  id: string;
  owner?: string;
}}
export function {fn_name}(src: Readonly<{t_name}>, nextOwner: string | null): {t_name} {{
  const copy: {t_name} = {{ ...src }};
  if (nextOwner === null) {{
    delete copy.owner;
  }} else {{
    copy.owner = nextOwner;
  }}
  return copy;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const a = {fn_name}({{ id: "1", owner: "ada" }}, null);
assertEq(a, {{ id: "1" }});
assert(!("owner" in a));
assertEq({fn_name}({{ id: "1" }}, "bob"), {{ id: "1", owner: "bob" }});
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix `exactOptionalPropertyTypes` error in `{fn_name}` by deleting the optional property on `null`.", broken, fixed, test, "TS2412: Type 'undefined' is not assignable to type 'string' with exactOptionalPropertyTypes.", idx, exact_optional=True))
        idx += 1

    # Archetype 4: Class builder accumulating exact optional fields (4 variants)
    for cfg_t, cls_name in [
        ("FetchSpec", "FetchSpecBuilder"),
        ("QueryOpts", "QueryOptsBuilder"),
        ("JobParams", "JobParamsBuilder"),
        ("CacheSpec", "CacheSpecBuilder"),
    ]:
        broken = f"""
export interface {cfg_t} {{
  readonly url: string;
  readonly tag?: string;
  readonly maxBytes?: number;
}}
export class {cls_name} {{
  private tag: string | undefined;
  private maxBytes: number | undefined;
  constructor(private readonly url: string) {{}}
  withTag(tag: string | undefined): this {{ this.tag = tag; return this; }}
  withMaxBytes(n: number | undefined): this {{ this.maxBytes = n; return this; }}
  build(): {cfg_t} {{
    return {{ url: this.url, tag: this.tag, maxBytes: this.maxBytes }};
  }}
}}
"""
        fixed = f"""
export interface {cfg_t} {{
  readonly url: string;
  readonly tag?: string;
  readonly maxBytes?: number;
}}
export class {cls_name} {{
  private tag: string | undefined;
  private maxBytes: number | undefined;
  constructor(private readonly url: string) {{}}
  withTag(tag: string | undefined): this {{ this.tag = tag; return this; }}
  withMaxBytes(n: number | undefined): this {{ this.maxBytes = n; return this; }}
  build(): {cfg_t} {{
    const out: {{ url: string; tag?: string; maxBytes?: number }} = {{ url: this.url }};
    if (this.tag !== undefined) out.tag = this.tag;
    if (this.maxBytes !== undefined) out.maxBytes = this.maxBytes;
    return out;
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
const a = new {cls_name}("/api").withTag("v1").build();
assertEq(a, {{ url: "/api", tag: "v1" }});
assert(!("maxBytes" in a));
const b = new {cls_name}("/api").withMaxBytes(512).build();
assertEq(b, {{ url: "/api", maxBytes: 512 }});
assert(!("tag" in b));
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "hard", f"Fix `exactOptionalPropertyTypes` error in `{cls_name}.build()`.", broken, fixed, test, "TS2375 in build() return object under exactOptionalPropertyTypes.", idx, exact_optional=True))
        idx += 1

    # Archetype 5: Event payload factory with conditional optional metadata (4 variants)
    for ev_t, fn_name in [
        ("TelemetrySpan", "makeTelemetrySpan"),
        ("AuditRecord", "createAuditRecord"),
        ("LogFrame", "buildLogFrame"),
        ("MetricEvent", "createMetricEvent"),
    ]:
        broken = f"""
export interface {ev_t} {{
  readonly name: string;
  readonly durationMs: number;
  readonly errorCode?: string;
  readonly region?: string;
}}
export function {fn_name}(name: string, durationMs: number, opts?: {{ errorCode?: string | undefined; region?: string | undefined }}): {ev_t} {{
  return {{
    name,
    durationMs,
    errorCode: opts?.errorCode,
    region: opts?.region,
  }};
}}
"""
        fixed = f"""
export interface {ev_t} {{
  readonly name: string;
  readonly durationMs: number;
  readonly errorCode?: string;
  readonly region?: string;
}}
export function {fn_name}(name: string, durationMs: number, opts?: {{ errorCode?: string | undefined; region?: string | undefined }}): {ev_t} {{
  return {{
    name,
    durationMs,
    ...(opts?.errorCode !== undefined ? {{ errorCode: opts.errorCode }} : {{}}),
    ...(opts?.region !== undefined ? {{ region: opts.region }} : {{}}),
  }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const s1 = {fn_name}("db.query", 14);
assertEq(s1, {{ name: "db.query", durationMs: 14 }});
assert(!("errorCode" in s1) && !("region" in s1));
const s2 = {fn_name}("db.query", 20, {{ errorCode: "E_CONN" }});
assertEq(s2, {{ name: "db.query", durationMs: 20, errorCode: "E_CONN" }});
assert(!("region" in s2));
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix `exactOptionalPropertyTypes` error in `{fn_name}`.", broken, fixed, test, "TS2375 on optional fields `errorCode` and `region`.", idx, exact_optional=True))
        idx += 1

    # Archetype 6: Generic `stripUndefinedProps` helper compatible with `exactOptionalPropertyTypes` (4 variants)
    for t_name, fn_name in [
        ("DefinedProps", "stripUndefinedFields"),
        ("ExactPatch", "compactOptionalFields"),
        ("CleanOptions", "pruneUndefinedKeys"),
        ("StrictPartial", "cleanOptionalPatch"),
    ]:
        broken = f"""
export type {t_name}<T> = {{ [K in keyof T]?: Exclude<T[K], undefined> }};
export function {fn_name}<T extends Record<string, unknown>>(obj: T): {t_name}<T> {{
  const out: {t_name}<T> = {{}};
  for (const k of Object.keys(obj) as Array<keyof T>) {{
    out[k] = obj[k];
  }}
  return out;
}}
"""
        fixed = f"""
export type {t_name}<T> = {{ [K in keyof T]?: Exclude<T[K], undefined> }};
export function {fn_name}<T extends Record<string, unknown>>(obj: T): {t_name}<T> {{
  const out: {t_name}<T> = {{}};
  for (const k of Object.keys(obj) as Array<keyof T>) {{
    const val = obj[k];
    if (val !== undefined) {{
      out[k] = val as Exclude<T[typeof k], undefined>;
    }}
  }}
  return out;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const cleaned = {fn_name}({{ a: 1 as number | undefined, b: undefined as string | undefined, c: "" as string | undefined }});
assertEq(cleaned, {{ a: 1, c: "" }});
assert(!("b" in cleaned));
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "hard", f"Fix `exactOptionalPropertyTypes` assignment in generic `{fn_name}` so `undefined` keys are omitted.", broken, fixed, test, "TS2412: Type 'T[keyof T]' is not assignable to 'Exclude<T[keyof T], undefined>'.", idx, exact_optional=True))
        idx += 1

    return out


def _build_narrowing_bugs() -> list[TsSpec]:
    fam = "repair_narrowing_bugs"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: useUnknownInCatchVariables error normalizer (4 variants)
    for t_name, fn_name in [
        ("NormalizedErr", "normalizeCaughtError"),
        ("ErrorInfo", "extractErrorDetails"),
        ("FaultReport", "describeThrownValue"),
        ("CaughtSummary", "formatUnknownError"),
    ]:
        broken = f"""
export interface {t_name} {{ readonly name: string; readonly message: string; readonly code?: string; }}
export function {fn_name}(fn: () => void): {t_name} | null {{
  try {{
    fn();
    return null;
  }} catch (err) {{
    return {{ name: err.name ?? "Error", message: err.message, code: err.code }};
  }}
}}
"""
        fixed = f"""
export interface {t_name} {{ readonly name: string; readonly message: string; readonly code?: string; }}
export function {fn_name}(fn: () => void): {t_name} | null {{
  try {{
    fn();
    return null;
  }} catch (err: unknown) {{
    if (err instanceof Error) {{
      const rec = err as Error & {{ code?: unknown }};
      return typeof rec.code === "string"
        ? {{ name: err.name, message: err.message, code: rec.code }}
        : {{ name: err.name, message: err.message }};
    }}
    if (typeof err === "object" && err !== null) {{
      const rec = err as Record<string, unknown>;
      const name = typeof rec["name"] === "string" ? rec["name"] : "Error";
      const message = typeof rec["message"] === "string" ? rec["message"] : String(err);
      const code = rec["code"];
      return typeof code === "string" ? {{ name, message, code }} : {{ name, message }};
    }}
    return {{ name: "Error", message: String(err) }};
  }}
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}(() => {{}}), null);
const e1 = {fn_name}(() => {{ const e = new TypeError("bad"); (e as Error & {{ code?: string }}).code = "E1"; throw e; }});
assertEq(e1, {{ name: "TypeError", message: "bad", code: "E1" }});
assertEq({fn_name}(() => {{ throw "plain"; }}), {{ name: "Error", message: "plain" }});
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix `useUnknownInCatchVariables` errors in `{fn_name}` without using `any`.", broken, fixed, test, "TS18046: 'err' is of type 'unknown'.", idx))
        idx += 1

    # Archetype 2: Regex match group extraction under strictNullChecks + noUncheckedIndexedAccess (4 variants)
    for t_name, fn_name in [
        ("ParsedKvLine", "parseAssignedLine"),
        ("HeaderPair", "parseColonHeader"),
        ("TagVersion", "parseNameAtVersion"),
        ("HostPort", "parseHostAndPort"),
    ]:
        if "Header" in t_name:
            pat, sample, exp = r"^([A-Za-z0-9-]+)\s*:\s*(.+)$", "X-Trace: abc-1", '{ left: "X-Trace", right: "abc-1" }'
        elif "Version" in t_name:
            pat, sample, exp = r"^([a-z0-9-]+)@(\d+\.\d+\.\d+)$", "knurl@2.1.0", '{ left: "knurl", right: "2.1.0" }'
        elif "Host" in t_name:
            pat, sample, exp = r"^([a-z0-9.-]+):(\d+)$", "api.local:8080", '{ left: "api.local", right: "8080" }'
        else:
            pat, sample, exp = r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", "PORT = 3000", '{ left: "PORT", right: "3000" }'
        broken = f"""
export interface {t_name} {{ readonly left: string; readonly right: string; }}
export function {fn_name}(line: string): {t_name} | null {{
  const m = line.trim().match(/{pat}/);
  if (!m) return null;
  return {{ left: m[1].trim(), right: m[2].trim() }};
}}
"""
        fixed = f"""
export interface {t_name} {{ readonly left: string; readonly right: string; }}
export function {fn_name}(line: string): {t_name} | null {{
  const m = line.trim().match(/{pat}/);
  const left = m?.[1];
  const right = m?.[2];
  if (left === undefined || right === undefined) return null;
  return {{ left: left.trim(), right: right.trim() }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}("{sample}"), {exp});
assertEq({fn_name}("invalid"), null);
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix regex capture group narrowing in `{fn_name}` under `noUncheckedIndexedAccess`.", broken, fixed, test, "TS2532: `m[1]` and `m[2]` are possibly 'undefined'.", idx))
        idx += 1

    # Archetype 3: Strict property initialization on class with lazy/builder init (4 variants)
    for cls_name in ["MetricsBuffer", "SessionTracker", "AuditCollector", "EventJournal"]:
        broken = f"""
export class {cls_name} {{
  private entries: string[];
  private maxLen: number;
  constructor(maxLen: number) {{
    this.reset(maxLen);
  }}
  reset(maxLen: number): void {{
    this.maxLen = Math.max(1, maxLen);
    this.entries = [];
  }}
  record(entry: string): void {{
    this.entries.push(entry);
    if (this.entries.length > this.maxLen) this.entries.shift();
  }}
  list(): string[] {{
    return [...this.entries];
  }}
}}
"""
        fixed = f"""
export class {cls_name} {{
  private entries: string[] = [];
  private maxLen: number;
  constructor(maxLen: number) {{
    this.maxLen = Math.max(1, maxLen);
    this.entries = [];
  }}
  reset(maxLen: number): void {{
    this.maxLen = Math.max(1, maxLen);
    this.entries = [];
  }}
  record(entry: string): void {{
    this.entries.push(entry);
    if (this.entries.length > this.maxLen) this.entries.shift();
  }}
  list(): string[] {{
    return [...this.entries];
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
const b = new {cls_name}(2);
b.record("a"); b.record("b"); b.record("c");
assertEq(b.list(), ["b", "c"]);
b.reset(1);
b.record("x");
assertEq(b.list(), ["x"]);
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix `strictPropertyInitialization` (TS2564) in `{cls_name}` without definite assignment cheats if avoidable.", broken, fixed, test, "TS2564: Property 'entries' / 'maxLen' has no initializer and is not definitely assigned in the constructor.", idx))
        idx += 1

    # Archetype 4: Custom type predicate guard for unknown JSON payloads (4 variants)
    for t_name, guard_fn, parse_fn in [
        ("WebhookBody", "isWebhookBody", "parseWebhookList"),
        ("MetricPoint", "isMetricPoint", "filterMetricPoints"),
        ("UserRecord", "isUserRecord", "extractValidUsers"),
        ("TaskRow", "isTaskRow", "filterValidTasks"),
    ]:
        broken = f"""
export interface {t_name} {{ readonly id: string; readonly count: number; }}
export function {guard_fn}(val: unknown): boolean {{
  return typeof val === "object" && val !== null && typeof (val as Record<string, unknown>)["id"] === "string" && typeof (val as Record<string, unknown>)["count"] === "number";
}}
export function {parse_fn}(items: readonly unknown[]): {t_name}[] {{
  return items.filter({guard_fn});
}}
"""
        fixed = f"""
export interface {t_name} {{ readonly id: string; readonly count: number; }}
export function {guard_fn}(val: unknown): val is {t_name} {{
  if (typeof val !== "object" || val === null) return false;
  const rec = val as Record<string, unknown>;
  return typeof rec["id"] === "string" && typeof rec["count"] === "number" && Number.isFinite(rec["count"]);
}}
export function {parse_fn}(items: readonly unknown[]): {t_name}[] {{
  return items.filter({guard_fn});
}}
"""
        test = f"""
import {{ {guard_fn}, {parse_fn} }} from "./solution.js";
const valid = {parse_fn}([{{ id: "a", count: 2 }}, {{ id: "b", count: "x" }}, null, {{ id: "c", count: 5 }}]);
assertEq(valid, [{{ id: "a", count: 2 }}, {{ id: "c", count: 5 }}]);
assert({guard_fn}({{ id: "k", count: 0 }}) && !{guard_fn}({{ id: "k", count: NaN }}));
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix missing type predicate return type on `{guard_fn}` so `{parse_fn}` narrows cleanly.", broken, fixed, test, "TS2322: Type 'unknown[]' is not assignable to type '" + t_name + "[]'.", idx))
        idx += 1

    # Archetype 5: Missing return path under `noImplicitReturns` + union narrowing (4 variants)
    for t_name, fn_name in [
        ("AlertLevel", "priorityWeight"),
        ("SeverityTag", "severityScore"),
        ("TierKind", "tierMultiplier"),
        ("StageKind", "stageOrder"),
    ]:
        broken = f"""
export type {t_name} = "low" | "medium" | "high" | "critical";
export function {fn_name}(level: {t_name}): number {{
  switch (level) {{
    case "low": return 1;
    case "medium": return 2;
    case "high": return 5;
  }}
}}
"""
        fixed = f"""
export type {t_name} = "low" | "medium" | "high" | "critical";
export function {fn_name}(level: {t_name}): number {{
  switch (level) {{
    case "low": return 1;
    case "medium": return 2;
    case "high": return 5;
    case "critical": return 10;
  }}
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}("low"), 1);
assertEq({fn_name}("medium"), 2);
assertEq({fn_name}("high"), 5);
assertEq({fn_name}("critical"), 10);
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix `noImplicitReturns` / unhandled `'critical'` branch in `{fn_name}` (critical must return `10`).", broken, fixed, test, "TS2366: Function lacks ending return statement and return type does not include 'undefined'.", idx))
        idx += 1

    # Archetype 6: Narrowing closure-mutated variable cleanly (4 variants)
    for t_name, fn_name in [
        ("FoundHit", "findFirstPositive"),
        ("MatchedItem", "captureBestScore"),
        ("SelectedVal", "pickHighestValid"),
        ("WinnerEntry", "locateMaxEntry"),
    ]:
        broken = f"""
export interface {t_name} {{ readonly id: string; readonly score: number; }}
export function {fn_name}(items: readonly {t_name}[]): string | null {{
  let best: {t_name} | null = null;
  items.forEach((item) => {{
    if (best === null || item.score > best.score) best = item;
  }});
  if (best === null) return null;
  return best.id;
}}
"""
        fixed = f"""
export interface {t_name} {{ readonly id: string; readonly score: number; }}
export function {fn_name}(items: readonly {t_name}[]): string | null {{
  let best: {t_name} | null = null;
  for (const item of items) {{
    if (best === null || item.score > best.score) best = item;
  }}
  return best === null ? null : best.id;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}([]), null);
assertEq({fn_name}([{{ id: "a", score: 5 }}, {{ id: "b", score: 12 }}, {{ id: "c", score: 9 }}]), "b");
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix TypeScript control-flow narrowing failure across closure mutation in `{fn_name}`.", broken, fixed, test, "TS2339: Property 'id' does not exist on type 'never'.", idx))
        idx += 1

    return out


def _build_2file_contract() -> list[TsSpec]:
    fam = "repair_2file_contract"
    out: list[TsSpec] = []
    idx = 0

    # 2-file module repairs combining exactOptionalPropertyTypes & cross-module contract sync!
    # Archetype 1: 2-file exactOptionalPropertyTypes DTO mapper (`src/model.ts` + `src/mapper.ts`) (4 variants)
    for t_name, fn_name in [
        ("ContactDto", "toContactDto"),
        ("DeviceDto", "toDeviceDto"),
        ("VendorDto", "toVendorDto"),
        ("TenantDto", "toTenantDto"),
    ]:
        b_model = f"""
export interface RawInput {{
  readonly id: string;
  readonly label?: string | undefined;
  readonly notes?: string | undefined;
}}
export interface {t_name} {{
  readonly id: string;
  readonly label?: string;
  readonly notes?: string;
}}
"""
        b_map = f"""
import type {{ RawInput, {t_name} }} from "./model.js";
export function {fn_name}(raw: RawInput): {t_name} {{
  return {{
    id: raw.id.trim(),
    label: raw.label?.trim(),
    notes: raw.notes?.trim(),
  }};
}}
"""
        f_map = f"""
import type {{ RawInput, {t_name} }} from "./model.js";
export function {fn_name}(raw: RawInput): {t_name} {{
  const label = raw.label?.trim();
  const notes = raw.notes?.trim();
  return {{
    id: raw.id.trim(),
    ...(label !== undefined && label.length > 0 ? {{ label }} : {{}}),
    ...(notes !== undefined && notes.length > 0 ? {{ notes }} : {{}}),
  }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./mapper.js";
const a = {fn_name}({{ id: " 1 ", label: " core ", notes: undefined }});
assertEq(a, {{ id: "1", label: "core" }});
assert(!("notes" in a));
const b = {fn_name}({{ id: "2", label: "   " }});
assertEq(b, {{ id: "2" }});
assert(!("label" in b));
"""
        out.append(_mrep(f"{fam}_{idx:02d}", fam, "train", "hard", f"Fix `exactOptionalPropertyTypes` violation between `src/model.ts` and `src/mapper.ts` in `{fn_name}`, omitting blank/undefined optional strings.", {"src/model.ts": b_model, "src/mapper.ts": b_map}, {"src/model.ts": b_model, "src/mapper.ts": f_map}, test, "TS2375 in src/mapper.ts under exactOptionalPropertyTypes: true.", idx, exact_optional=True))
        idx += 1

    # Archetype 2: 2-file union variant propagation (`src/events.ts` + `src/handler.ts`) (4 variants)
    for ev_t, fn_name in [
        ("SyncEvent", "formatSyncEvent"),
        ("QueueMsg", "renderQueueMsg"),
        ("BuildSignal", "describeBuildSignal"),
        ("DeployNotice", "summarizeDeployNotice"),
    ]:
        b_ev = f"""
export type {ev_t} =
  | {{ readonly kind: "started"; readonly id: string }}
  | {{ readonly kind: "finished"; readonly id: string; readonly ms: number }}
  | {{ readonly kind: "cancelled"; readonly id: string; readonly by: string }};
"""
        b_h = f"""
import type {{ {ev_t} }} from "./events.js";
export function {fn_name}(ev: {ev_t}): string {{
  switch (ev.kind) {{
    case "started": return `start:${{ev.id}}`;
    case "finished": return `done:${{ev.id}}:${{ev.ms}}ms`;
  }}
}}
"""
        f_h = f"""
import type {{ {ev_t} }} from "./events.js";
export function {fn_name}(ev: {ev_t}): string {{
  switch (ev.kind) {{
    case "started": return `start:${{ev.id}}`;
    case "finished": return `done:${{ev.id}}:${{ev.ms}}ms`;
    case "cancelled": return `cancel:${{ev.id}}:${{ev.by}}`;
  }}
}}
"""
        test = f"""
import {{ {fn_name} }} from "./handler.js";
assertEq({fn_name}({{ kind: "started", id: "j1" }}), "start:j1");
assertEq({fn_name}({{ kind: "finished", id: "j1", ms: 42 }}), "done:j1:42ms");
assertEq({fn_name}({{ kind: "cancelled", id: "j1", by: "ops" }}), "cancel:j1:ops");
"""
        out.append(_mrep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Handle the `'cancelled'` variant of `{ev_t}` in `src/handler.ts` formatting as `cancel:<id>:<by>`.", {"src/events.ts": b_ev, "src/handler.ts": b_h}, {"src/events.ts": b_ev, "src/handler.ts": f_h}, test, "TS2366 in src/handler.ts: Function lacks ending return statement.", idx))
        idx += 1

    # Archetype 3: 2-file readonly array contract drift (`src/schema.ts` + `src/ops.ts`) (4 variants)
    for rec_t, fn_name in [
        ("CatalogBatch", "appendSortedTag"),
        ("PolicyBundle", "withAddedScope"),
        ("IndexSpec", "addSortedColumn"),
        ("RouteGroup", "registerSortedPath"),
    ]:
        b_sch = f"""
export interface {rec_t} {{
  readonly name: string;
  readonly items: readonly string[];
}}
"""
        b_ops = f"""
import type {{ {rec_t} }} from "./schema.js";
export function {fn_name}(bundle: {rec_t}, nextItem: string): {rec_t} {{
  if (!bundle.items.includes(nextItem)) {{
    bundle.items.push(nextItem);
    bundle.items.sort();
  }}
  return bundle;
}}
"""
        f_ops = f"""
import type {{ {rec_t} }} from "./schema.js";
export function {fn_name}(bundle: {rec_t}, nextItem: string): {rec_t} {{
  if (bundle.items.includes(nextItem)) return bundle;
  const items = [...bundle.items, nextItem].sort();
  return {{ ...bundle, items }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./ops.js";
const orig = {{ name: "g", items: ["b", "c"] as readonly string[] }};
const next = {fn_name}(orig, "a");
assertEq(next, {{ name: "g", items: ["a", "b", "c"] }});
assertEq(orig.items, ["b", "c"]);
"""
        out.append(_mrep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix readonly array mutation error in `src/ops.ts` (`{fn_name}`) by returning a new sorted copy without mutating `bundle.items`.", {"src/schema.ts": b_sch, "src/ops.ts": b_ops}, {"src/schema.ts": b_sch, "src/ops.ts": f_ops}, test, "TS2339: Property 'push' / 'sort' does not exist on type 'readonly string[]'.", idx))
        idx += 1

    # Archetype 4: 2-file branded ID propagation (`src/ids.ts` + `src/store.ts`) (4 variants)
    for id_t, cls_name in [
        ("WorkspaceId", "WorkspaceStore"),
        ("PortfolioId", "PortfolioStore"),
        ("ClusterId", "ClusterStore"),
        ("BucketId", "BucketStore"),
    ]:
        b_ids = f"""
declare const idBrand: unique symbol;
export type {id_t} = string & {{ readonly [idBrand]: "{id_t}" }};
export function make{id_t}(raw: string): {id_t} {{
  const clean = raw.trim();
  if (!clean) throw new Error("empty id");
  return clean as {id_t};
}}
"""
        b_store = f"""
import {{ make{id_t}, type {id_t} }} from "./ids.js";
export class {cls_name} {{
  private readonly data = new Map<{id_t}, string>();
  put(rawId: string, name: string): {id_t} {{
    this.data.set(rawId, name);
    return rawId;
  }}
  get(id: {id_t}): string | undefined {{
    return this.data.get(id);
  }}
}}
"""
        f_store = f"""
import {{ make{id_t}, type {id_t} }} from "./ids.js";
export class {cls_name} {{
  private readonly data = new Map<{id_t}, string>();
  put(rawId: string, name: string): {id_t} {{
    const id = make{id_t}(rawId);
    this.data.set(id, name);
    return id;
  }}
  get(id: {id_t}): string | undefined {{
    return this.data.get(id);
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./store.js";
const s = new {cls_name}();
const id = s.put("  ws-1 ", "Alpha");
assertEq(s.get(id), "Alpha");
"""
        out.append(_mrep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix branded `{id_t}` construction in `src/store.ts` using `make{id_t}` from `src/ids.ts`.", {"src/ids.ts": b_ids, "src/store.ts": b_store}, {"src/ids.ts": b_ids, "src/store.ts": f_store}, test, f"TS2345 / TS2322: Argument of type 'string' is not assignable to parameter of type '{id_t}'.", idx))
        idx += 1

    # Archetype 5: 2-file interface drift across `src/types.ts` and `src/runner.ts` (4 variants)
    for cfg_t, fn_name in [
        ("RetrySpec", "computeRetryDelay"),
        ("PollConfig", "computePollInterval"),
        ("BackoffSpec", "nextBackoffMs"),
        ("TimerPolicy", "resolveWaitMs"),
    ]:
        b_types = f"""
export interface {cfg_t} {{
  readonly baseMs: number;
  readonly maxMs: number;
  readonly factor?: number;
}}
"""
        b_run = f"""
import type {{ {cfg_t} }} from "./types.js";
export function {fn_name}(spec: {cfg_t}, attempt: number): number {{
  const raw = spec.baseDelayMs * Math.pow(spec.factor, Math.max(0, attempt - 1));
  return Math.min(spec.maxMs, raw);
}}
"""
        f_run = f"""
import type {{ {cfg_t} }} from "./types.js";
export function {fn_name}(spec: {cfg_t}, attempt: number): number {{
  const factor = spec.factor ?? 2;
  const raw = spec.baseMs * Math.pow(factor, Math.max(0, attempt - 1));
  return Math.min(spec.maxMs, raw);
}}
"""
        test = f"""
import {{ {fn_name} }} from "./runner.js";
assertEq({fn_name}({{ baseMs: 10, maxMs: 50 }}, 1), 10);
assertEq({fn_name}({{ baseMs: 10, maxMs: 50 }}, 3), 40);
assertEq({fn_name}({{ baseMs: 10, maxMs: 50, factor: 3 }}, 3), 50);
"""
        out.append(_mrep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix property name drift (`baseDelayMs` -> `baseMs`) and optional `factor` default (`2`) in `src/runner.ts`.", {"src/types.ts": b_types, "src/runner.ts": b_run}, {"src/types.ts": b_types, "src/runner.ts": f_run}, test, "TS2339 / TS2345 in src/runner.ts.", idx))
        idx += 1

    # Archetype 6: 2-file exactOptionalPropertyTypes config merger (`src/options.ts` + `src/merge.ts`) (4 variants)
    for opt_t, fn_name in [
        ("LoggerOptions", "resolveLoggerOpts"),
        ("TracerOptions", "resolveTracerOpts"),
        ("WorkerOptions", "resolveWorkerOpts"),
        ("SyncOptions", "resolveSyncOpts"),
    ]:
        b_opt = f"""
export interface {opt_t} {{
  readonly level: "info" | "warn" | "error";
  readonly prefix?: string;
  readonly sampleRate?: number;
}}
"""
        b_m = f"""
import type {{ {opt_t} }} from "./options.js";
export function {fn_name}(
  level: {opt_t}["level"],
  prefix: string | undefined,
  sampleRate: number | undefined,
): {opt_t} {{
  return {{ level, prefix, sampleRate }};
}}
"""
        f_m = f"""
import type {{ {opt_t} }} from "./options.js";
export function {fn_name}(
  level: {opt_t}["level"],
  prefix: string | undefined,
  sampleRate: number | undefined,
): {opt_t} {{
  return {{
    level,
    ...(prefix !== undefined ? {{ prefix }} : {{}}),
    ...(sampleRate !== undefined ? {{ sampleRate }} : {{}}),
  }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./merge.js";
const o1 = {fn_name}("info", undefined, 0.5);
assertEq(o1, {{ level: "info", sampleRate: 0.5 }});
assert(!("prefix" in o1));
const o2 = {fn_name}("warn", "svc", undefined);
assertEq(o2, {{ level: "warn", prefix: "svc" }});
assert(!("sampleRate" in o2));
"""
        out.append(_mrep(f"{fam}_{idx:02d}", fam, "train", "hard", f"Fix `exactOptionalPropertyTypes` error across `src/options.ts` and `src/merge.ts` in `{fn_name}`.", {"src/options.ts": b_opt, "src/merge.ts": b_m}, {"src/options.ts": b_opt, "src/merge.ts": f_m}, test, "TS2375 in src/merge.ts under exactOptionalPropertyTypes: true.", idx, exact_optional=True))
        idx += 1

    return out


def _build_2file_indexed() -> list[TsSpec]:
    fam = "repair_2file_indexed"
    out: list[TsSpec] = []
    idx = 0

    # 2-file repairs specifically targeting `noUncheckedIndexedAccess` across producer/consumer modules!
    # Archetype 1: Matrix storage + diagonal/column sum (`src/grid.ts` + `src/stats.ts`) (4 variants)
    for t_name, fn_name in [
        ("NumGrid", "sumMainDiagonal"),
        ("SquareMatrix", "traceOfMatrix"),
        ("TableGrid", "diagonalTotal"),
        ("CellMatrix", "sumMatrixDiag"),
    ]:
        b_g = f"""
export interface {t_name} {{
  readonly rows: readonly (readonly number[])[];
}}
"""
        b_s = f"""
import type {{ {t_name} }} from "./grid.js";
export function {fn_name}(g: {t_name}): number {{
  let sum = 0;
  for (let i = 0; i < g.rows.length; i++) {{
    if (i < g.rows[i].length) {{
      sum += g.rows[i][i];
    }}
  }}
  return sum;
}}
"""
        f_s = f"""
import type {{ {t_name} }} from "./grid.js";
export function {fn_name}(g: {t_name}): number {{
  let sum = 0;
  for (let i = 0; i < g.rows.length; i++) {{
    const row = g.rows[i];
    const cell = row?.[i];
    if (cell !== undefined) sum += cell;
  }}
  return sum;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./stats.js";
assertEq({fn_name}({{ rows: [[1, 2], [3, 4]] }}), 5);
assertEq({fn_name}({{ rows: [[7], [1, 2, 3]] }}), 9);
assertEq({fn_name}({{ rows: [] }}), 0);
"""
        out.append(_mrep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix `noUncheckedIndexedAccess` errors in `src/stats.ts` (`{fn_name}`).", {"src/grid.ts": b_g, "src/stats.ts": b_s}, {"src/grid.ts": b_g, "src/stats.ts": f_s}, test, "TS2532: `g.rows[i]` and `g.rows[i][i]` are possibly 'undefined'.", idx))
        idx += 1

    # Archetype 2: Bucketed metrics store + percentile report (`src/store.ts` + `src/report.ts`) (4 variants)
    for t_name, fn_name in [
        ("LatencyStore", "p50ByRoute"),
        ("TimingBuckets", "medianByKey"),
        ("SampleStore", "groupMedians"),
        ("DurationStore", "routeMedians"),
    ]:
        b_st = f"""
export interface {t_name} {{
  readonly buckets: Readonly<Record<string, readonly number[]>>;
}}
"""
        b_rp = f"""
import type {{ {t_name} }} from "./store.js";
export function {fn_name}(store: {t_name}): Record<string, number> {{
  const out: Record<string, number> = {{}};
  for (const key of Object.keys(store.buckets)) {{
    const sorted = [...store.buckets[key]].sort((a, b) => a - b);
    if (sorted.length === 0) continue;
    const mid = Math.floor(sorted.length / 2);
    out[key] = sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
  }}
  return out;
}}
"""
        f_rp = f"""
import type {{ {t_name} }} from "./store.js";
export function {fn_name}(store: {t_name}): Record<string, number> {{
  const out: Record<string, number> = {{}};
  for (const [key, vals] of Object.entries(store.buckets)) {{
    const sorted = [...vals].sort((a, b) => a - b);
    if (sorted.length === 0) continue;
    const mid = Math.floor(sorted.length / 2);
    const hi = sorted[mid];
    if (hi === undefined) continue;
    if (sorted.length % 2 === 1) {{
      out[key] = hi;
    }} else {{
      const lo = sorted[mid - 1];
      if (lo !== undefined) out[key] = (lo + hi) / 2;
    }}
  }}
  return out;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./report.js";
assertEq({fn_name}({{ buckets: {{ "/a": [30, 10, 20], "/b": [10, 40], "/empty": [] }} }}), {{ "/a": 20, "/b": 25 }});
"""
        out.append(_mrep(f"{fam}_{idx:02d}", fam, "train", "hard", f"Fix `noUncheckedIndexedAccess` errors in `src/report.ts` computing median per bucket.", {"src/store.ts": b_st, "src/report.ts": b_rp}, {"src/store.ts": b_st, "src/report.ts": f_rp}, test, "TS2488 / TS2532 on `store.buckets[key]` and `sorted[mid]`.", idx))
        idx += 1

    # Archetype 3: Ring buffer storage + reader (`src/ring.ts` + `src/reader.ts`) (4 variants)
    for t_name, fn_name in [
        ("RingData", "readRingSpan"),
        ("CircularBuf", "sliceCircular"),
        ("WrapBuffer", "extractRingItems"),
        ("CycleStorage", "collectFromRing"),
    ]:
        b_r = f"""
export interface {t_name}<T> {{
  readonly buf: readonly T[];
  readonly head: number;
  readonly count: number;
}}
"""
        b_rd = f"""
import type {{ {t_name} }} from "./ring.js";
export function {fn_name}<T>(ring: {t_name}<T>): T[] {{
  const out: T[] = [];
  const cap = ring.buf.length;
  if (cap === 0) return out;
  for (let i = 0; i < Math.min(ring.count, cap); i++) {{
    out.push(ring.buf[(ring.head + i) % cap]);
  }}
  return out;
}}
"""
        f_rd = f"""
import type {{ {t_name} }} from "./ring.js";
export function {fn_name}<T>(ring: {t_name}<T>): T[] {{
  const out: T[] = [];
  const cap = ring.buf.length;
  if (cap === 0) return out;
  const n = Math.min(ring.count, cap);
  for (let i = 0; i < n; i++) {{
    const item = ring.buf[(ring.head + i) % cap];
    if (item !== undefined) out.push(item);
  }}
  return out;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./reader.js";
assertEq({fn_name}({{ buf: ["c", "d", "a", "b"], head: 2, count: 4 }}), ["a", "b", "c", "d"]);
assertEq({fn_name}({{ buf: ["x", "y", "z"], head: 1, count: 2 }}), ["y", "z"]);
"""
        out.append(_mrep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix `noUncheckedIndexedAccess` error in `src/reader.ts` (`{fn_name}`).", {"src/ring.ts": b_r, "src/reader.ts": b_rd}, {"src/ring.ts": b_r, "src/reader.ts": f_rd}, test, "TS2345: Argument of type 'T | undefined' is not assignable to parameter of type 'T'.", idx))
        idx += 1

    # Archetype 4: Route table + longest prefix lookup (`src/table.ts` + `src/matcher.ts`) (4 variants)
    for t_name, fn_name in [
        ("PrefixRoute", "matchBestRoute"),
        ("PathRule", "findLongestRule"),
        ("MountSpec", "resolveMountTarget"),
        ("EndpointRule", "selectBestEndpoint"),
    ]:
        b_tb = f"""
export interface {t_name} {{
  readonly prefix: string;
  readonly target: string;
}}
"""
        b_mt = f"""
import type {{ {t_name} }} from "./table.js";
export function {fn_name}(routes: readonly {t_name}[], path: string): string | null {{
  const matches = routes.filter((r) => path.startsWith(r.prefix));
  if (matches.length === 0) return null;
  matches.sort((a, b) => b.prefix.length - a.prefix.length);
  return matches[0].target;
}}
"""
        f_mt = f"""
import type {{ {t_name} }} from "./table.js";
export function {fn_name}(routes: readonly {t_name}[], path: string): string | null {{
  let best: {t_name} | undefined;
  for (const r of routes) {{
    if (path.startsWith(r.prefix) && (best === undefined || r.prefix.length > best.prefix.length)) {{
      best = r;
    }}
  }}
  return best?.target ?? null;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./matcher.js";
const rs = [{{ prefix: "/", target: "root" }}, {{ prefix: "/api/v1", target: "v1" }}, {{ prefix: "/api", target: "api" }}];
assertEq({fn_name}(rs, "/api/v1/users"), "v1");
assertEq({fn_name}(rs, "/other"), "root");
assertEq({fn_name}([], "/a"), null);
"""
        out.append(_mrep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix `noUncheckedIndexedAccess` on `matches[0]` in `src/matcher.ts`.", {"src/table.ts": b_tb, "src/matcher.ts": b_mt}, {"src/table.ts": b_tb, "src/matcher.ts": f_mt}, test, "TS2532: `matches[0]` is possibly 'undefined'.", idx))
        idx += 1

    # Archetype 5: Schedule slots + gap finder (`src/slots.ts` + `src/planner.ts`) (4 variants)
    for t_name, fn_name in [
        ("TimeBlock", "findFreeGaps"),
        ("BusySpan", "computeOpenSlots"),
        ("WindowSlot", "extractIdleGaps"),
        ("BookedSpan", "listAvailableGaps"),
    ]:
        b_sl = f"""
export interface {t_name} {{ readonly start: number; readonly end: number; }}
"""
        b_pl = f"""
import type {{ {t_name} }} from "./slots.js";
export function {fn_name}(busy: readonly {t_name}[]): {t_name}[] {{
  const sorted = [...busy].sort((a, b) => a.start - b.start);
  const gaps: {t_name}[] = [];
  for (let i = 1; i < sorted.length; i++) {{
    if (sorted[i].start > sorted[i - 1].end) {{
      gaps.push({{ start: sorted[i - 1].end, end: sorted[i].start }});
    }}
  }}
  return gaps;
}}
"""
        f_pl = f"""
import type {{ {t_name} }} from "./slots.js";
export function {fn_name}(busy: readonly {t_name}[]): {t_name}[] {{
  const sorted = [...busy].sort((a, b) => a.start - b.start || a.end - b.end);
  const gaps: {t_name}[] = [];
  let maxEnd: number | undefined;
  for (const cur of sorted) {{
    if (maxEnd !== undefined && cur.start > maxEnd) {{
      gaps.push({{ start: maxEnd, end: cur.start }});
    }}
    maxEnd = maxEnd === undefined ? cur.end : Math.max(maxEnd, cur.end);
  }}
  return gaps;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./planner.js";
assertEq({fn_name}([{{ start: 1, end: 10 }}, {{ start: 2, end: 5 }}, {{ start: 12, end: 15 }}]), [{{ start: 10, end: 12 }}]);
assertEq({fn_name}([]), []);
"""
        out.append(_mrep(f"{fam}_{idx:02d}", fam, "train", "hard", f"Fix `noUncheckedIndexedAccess` AND overlapping-interval gap bug in `src/planner.ts` (`{fn_name}`).", {"src/slots.ts": b_sl, "src/planner.ts": b_pl}, {"src/slots.ts": b_sl, "src/planner.ts": f_pl}, test, "TS2532 on sorted[i]/sorted[i-1] and wrong gap when earlier interval encloses next.", idx))
        idx += 1

    # Archetype 6: Catalog index + batch price lookup (`src/catalog.ts` + `src/pricing.ts`) (4 variants)
    for t_name, fn_name in [
        ("SkuCatalog", "totalOrderCents"),
        ("PriceBook", "sumCartCents"),
        ("RateTable", "computeBasketCost"),
        ("ItemCatalog", "priceLineItems"),
    ]:
        b_c = f"""
export interface {t_name} {{
  readonly prices: Readonly<Record<string, number>>;
}}
export interface OrderLine {{ readonly sku: string; readonly qty: number; }}
"""
        b_p = f"""
import type {{ {t_name}, OrderLine }} from "./catalog.js";
export function {fn_name}(cat: {t_name}, lines: readonly OrderLine[]): {{ readonly total: number; readonly missing: string[] }} {{
  let total = 0;
  const missing: string[] = [];
  for (const line of lines) {{
    if (line.sku in cat.prices) {{
      total += cat.prices[line.sku] * line.qty;
    }} else {{
      missing.push(line.sku);
    }}
  }}
  return {{ total, missing }};
}}
"""
        f_p = f"""
import type {{ {t_name}, OrderLine }} from "./catalog.js";
export function {fn_name}(cat: {t_name}, lines: readonly OrderLine[]): {{ readonly total: number; readonly missing: string[] }} {{
  let total = 0;
  const missing: string[] = [];
  for (const line of lines) {{
    const price = Object.hasOwn(cat.prices, line.sku) ? cat.prices[line.sku] : undefined;
    if (price !== undefined) {{
      total += price * line.qty;
    }} else {{
      missing.push(line.sku);
    }}
  }}
  return {{ total, missing }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./pricing.js";
assertEq({fn_name}({{ prices: {{ a: 100, b: 250 }} }}, [{{ sku: "a", qty: 2 }}, {{ sku: "x", qty: 1 }}, {{ sku: "b", qty: 1 }}]), {{ total: 450, missing: ["x"] }});
"""
        out.append(_mrep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix `noUncheckedIndexedAccess` lookup on `cat.prices[line.sku]` in `src/pricing.ts`.", {"src/catalog.ts": b_c, "src/pricing.ts": b_p}, {"src/catalog.ts": b_c, "src/pricing.ts": f_p}, test, "TS2532: `cat.prices[line.sku]` is possibly 'undefined'.", idx))
        idx += 1

    return out


def _build_2file_generics() -> list[TsSpec]:
    fam = "repair_2file_generics"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Generic Codec interface + Registry (`src/codec.ts` + `src/registry.ts`) (4 variants)
    for c_t, reg_cls in [
        ("WireCodec", "CodecRegistry"),
        ("Serializer", "FormatRegistry"),
        ("ValueCodec", "TypedCodecBook"),
        ("RecordCodec", "EncoderRegistry"),
    ]:
        b_c = f"""
export interface {c_t}<T> {{
  encode(value: T): string;
  decode(raw: string): T;
}}
"""
        b_r = f"""
import type {{ {c_t} }} from "./codec.js";
export class {reg_cls}<M extends Record<string, unknown>> {{
  private readonly codecs = new Map<keyof M, {c_t}<unknown>>();
  register<K extends keyof M>(key: K, codec: {c_t}<M[K]>): void {{
    this.codecs.set(key, codec);
  }}
  roundtrip<K extends keyof M>(key: K, value: M[K]): M[K] {{
    const c = this.codecs.get(key);
    if (!c) throw new Error(`Missing codec: ${{String(key)}}`);
    return c.decode(c.encode(value));
  }}
}}
"""
        f_r = f"""
import type {{ {c_t} }} from "./codec.js";
export class {reg_cls}<M extends Record<string, unknown>> {{
  private readonly codecs = new Map<keyof M, {c_t}<never>>();
  register<K extends keyof M>(key: K, codec: {c_t}<M[K]>): void {{
    this.codecs.set(key, codec as {c_t}<never>);
  }}
  roundtrip<K extends keyof M>(key: K, value: M[K]): M[K] {{
    const c = this.codecs.get(key) as {c_t}<M[K]> | undefined;
    if (!c) throw new Error(`Missing codec: ${{String(key)}}`);
    return c.decode(c.encode(value));
  }}
}}
"""
        test = f"""
import {{ {reg_cls} }} from "./registry.js";
type Schema = {{ num: number; flag: boolean }};
const r = new {reg_cls}<Schema>();
r.register("num", {{ encode: (n) => String(n), decode: (s) => Number(s) }});
const n: number = r.roundtrip("num", 42);
assertEq(n, 42);
"""
        out.append(_mrep(f"{fam}_{idx:02d}", fam, "train", "hard", f"Fix generic variance and return type errors in `src/registry.ts` (`{reg_cls}`).", {"src/codec.ts": b_c, "src/registry.ts": b_r}, {"src/codec.ts": b_c, "src/registry.ts": f_r}, test, "TS2345 / TS2322: invariant `Codec<M[K]>` not assignable to `Codec<unknown>`.", idx))
        idx += 1

    # Archetype 2: Generic Stage + Compose across 2 files (`src/stage.ts` + `src/compose.ts`) (4 variants)
    for s_t, fn_name in [
        ("TransformStage", "chainTwoStages"),
        ("StepFn", "composeTwoSteps"),
        ("PipeStage", "linkStages"),
        ("MapStage", "connectStages"),
    ]:
        b_s = f"""
export interface {s_t}<In, Out> {{
  readonly name: string;
  apply(input: In): Out;
}}
"""
        b_c = f"""
import type {{ {s_t} }} from "./stage.js";
export function {fn_name}<A, B, C>(first: {s_t}<A, B>, second: {s_t}<B, C>): {s_t}<A, C> {{
  return {{
    name: `${{first.name}}->${{second.name}}`,
    apply(input: A): B {{
      return second.apply(first.apply(input));
    }},
  }};
}}
"""
        f_c = f"""
import type {{ {s_t} }} from "./stage.js";
export function {fn_name}<A, B, C>(first: {s_t}<A, B>, second: {s_t}<B, C>): {s_t}<A, C> {{
  return {{
    name: `${{first.name}}->${{second.name}}`,
    apply(input: A): C {{
      return second.apply(first.apply(input));
    }},
  }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./compose.js";
const p = {fn_name}(
  {{ name: "len", apply: (s: string) => s.length }},
  {{ name: "even", apply: (n: number) => n % 2 === 0 }},
);
const ok: boolean = p.apply("abcd");
assertEq([p.name, ok], ["len->even", true]);
"""
        out.append(_mrep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix mismatched generic return type annotation in `src/compose.ts` (`{fn_name}`).", {"src/stage.ts": b_s, "src/compose.ts": b_c}, {"src/stage.ts": b_s, "src/compose.ts": f_c}, test, "TS2322: Type 'C' is not assignable to type 'B'.", idx))
        idx += 1

    # Archetype 3: Generic KeyedRepo constraint (`src/base.ts` + `src/adapter.ts`) (4 variants)
    for b_t, cls_name in [
        ("Identifiable", "MemoryKeyRepo"),
        ("HasKey", "InMemoryKeyStore"),
        ("KeyedModel", "MapEntityStore"),
        ("RecordWithId", "TypedRecordRepo"),
    ]:
        b_base = f"""
export interface {b_t} {{ readonly id: string; }}
export interface BaseRepo<T extends {b_t}> {{
  save(item: T): void;
  findById(id: string): T | undefined;
  all(): T[];
}}
"""
        b_ad = f"""
import type {{ {b_t}, BaseRepo }} from "./base.js";
export class {cls_name}<T> implements BaseRepo<T> {{
  private readonly items = new Map<string, T>();
  save(item: T): void {{
    this.items.set(item.id, item);
  }}
  findById(id: string): T | undefined {{
    return this.items.get(id);
  }}
  all(): T[] {{
    return [...this.items.values()];
  }}
}}
"""
        f_ad = f"""
import type {{ {b_t}, BaseRepo }} from "./base.js";
export class {cls_name}<T extends {b_t}> implements BaseRepo<T> {{
  private readonly items = new Map<string, T>();
  save(item: T): void {{
    this.items.set(item.id, item);
  }}
  findById(id: string): T | undefined {{
    return this.items.get(id);
  }}
  all(): T[] {{
    return [...this.items.values()];
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./adapter.js";
const repo = new {cls_name}<{{ id: string; label: string }}>();
repo.save({{ id: "1", label: "a" }});
assertEq(repo.findById("1"), {{ id: "1", label: "a" }});
assertEq(repo.all().length, 1);
"""
        out.append(_mrep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix missing generic constraint `T extends {b_t}` in `src/adapter.ts` (`{cls_name}`).", {"src/base.ts": b_base, "src/adapter.ts": b_ad}, {"src/base.ts": b_base, "src/adapter.ts": f_ad}, test, f"TS2344: Type 'T' does not satisfy the constraint '{b_t}'.", idx))
        idx += 1

    # Archetype 4: Generic Cache + Async Loader (`src/cache.ts` + `src/loader.ts`) (4 variants)
    for c_t, fn_name in [
        ("SimpleCache", "loadThroughCache"),
        ("KvCache", "fetchOrPopulate"),
        ("StoreCache", "readThrough"),
        ("MemoStore", "getOrComputeAsync"),
    ]:
        b_c = f"""
export interface {c_t}<K, V> {{
  get(key: K): V | undefined;
  set(key: K, value: V): void;
  has(key: K): boolean;
}}
"""
        b_l = f"""
import type {{ {c_t} }} from "./cache.js";
export async function {fn_name}<K, V>(
  cache: {c_t}<K, V>,
  key: K,
  compute: (k: K) => Promise<V>,
): Promise<V> {{
  if (cache.has(key)) {{
    return cache.get(key);
  }}
  const value = await compute(key);
  cache.set(key, value);
  return value;
}}
"""
        f_l = f"""
import type {{ {c_t} }} from "./cache.js";
export async function {fn_name}<K, V>(
  cache: {c_t}<K, V>,
  key: K,
  compute: (k: K) => Promise<V>,
): Promise<V> {{
  if (cache.has(key)) {{
    return cache.get(key) as V;
  }}
  const value = await compute(key);
  cache.set(key, value);
  return value;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./loader.js";
async function main() {{
  const m = new Map<string, number | undefined>();
  let runs = 0;
  const v1 = await {fn_name}(m, "a", async () => {{ runs++; return 42; }});
  const v2 = await {fn_name}(m, "a", async () => {{ runs++; return 99; }});
  assertEq([v1, v2, runs], [42, 42, 1]);
}}
main();
"""
        out.append(_mrep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix strict return type narrowing in `src/loader.ts` (`{fn_name}`) when `cache.has(key)` is true.", {"src/cache.ts": b_c, "src/loader.ts": b_l}, {"src/cache.ts": b_c, "src/loader.ts": f_l}, test, "TS2322: Type 'V | undefined' is not assignable to type 'V'.", idx))
        idx += 1

    # Archetype 5: Generic Validator Rules + Runner (`src/rules.ts` + `src/runner.ts`) (4 variants)
    for r_t, fn_name in [
        ("RuleCheck", "runAllRules"),
        ("ConstraintRule", "evaluateRules"),
        ("PolicyRule", "verifyAllRules"),
        ("CheckSpec", "collectRuleErrors"),
    ]:
        b_r = f"""
export interface {r_t}<T> {{
  readonly code: string;
  readonly check: (value: T) => boolean;
}}
"""
        b_run = f"""
import type {{ {r_t} }} from "./rules.js";
export function {fn_name}<T>(value: T, rules: readonly {r_t}<unknown>[]): string[] {{
  const failed: string[] = [];
  for (const r of rules) {{
    if (!r.check(value)) failed.push(r.code);
  }}
  return failed;
}}
"""
        f_run = f"""
import type {{ {r_t} }} from "./rules.js";
export function {fn_name}<T>(value: T, rules: readonly {r_t}<T>[]): string[] {{
  const failed: string[] = [];
  for (const r of rules) {{
    if (!r.check(value)) failed.push(r.code);
  }}
  return failed;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./runner.js";
const errs = {fn_name}(15, [
  {{ code: "pos", check: (n: number) => n > 0 }},
  {{ code: "small", check: (n: number) => n < 10 }},
]);
assertEq(errs, ["small"]);
"""
        out.append(_mrep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix over-broad parameter type `readonly {r_t}<unknown>[]` in `src/runner.ts` so callers can pass typed `{r_t}<T>` rules.", {"src/rules.ts": b_r, "src/runner.ts": b_run}, {"src/rules.ts": b_r, "src/runner.ts": f_run}, test, "TS2322: Type '(n: number) => boolean' is not assignable to type '(value: unknown) => boolean'.", idx))
        idx += 1

    # Archetype 6: Generic Comparator + DedupeSorted (`src/order.ts` + `src/dedupe.ts`) (4 variants)
    for c_t, fn_name in [
        ("OrderCmp", "uniqueSortedBy"),
        ("CompareFn", "dedupeOrdered"),
        ("RankCmp", "sortAndUnique"),
        ("SortCmp", "distinctSorted"),
    ]:
        b_o = f"""
export type {c_t}<T> = (a: T, b: T) => number;
"""
        b_d = f"""
import type {{ {c_t} }} from "./order.js";
export function {fn_name}<T>(items: readonly T[], cmp: {c_t}<T>): T[] {{
  if (items.length === 0) return [];
  const sorted = [...items].sort(cmp);
  const out: T[] = [sorted[0]];
  for (let i = 1; i < sorted.length; i++) {{
    if (cmp(sorted[i - 1], sorted[i]) !== 0) out.push(sorted[i]);
  }}
  return out;
}}
"""
        f_d = f"""
import type {{ {c_t} }} from "./order.js";
export function {fn_name}<T>(items: readonly T[], cmp: {c_t}<T>): T[] {{
  const sorted = [...items].sort(cmp);
  const out: T[] = [];
  for (const item of sorted) {{
    const prev = out[out.length - 1];
    if (prev === undefined || cmp(prev, item) !== 0) out.push(item);
  }}
  return out;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./dedupe.js";
assertEq({fn_name}([{{ id: 2 }}, {{ id: 1 }}, {{ id: 2 }}], (a, b) => a.id - b.id), [{{ id: 1 }}, {{ id: 2 }}]);
assertEq({fn_name}([], (a: number, b: number) => a - b), []);
"""
        out.append(_mrep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix `noUncheckedIndexedAccess` errors in `src/dedupe.ts` (`{fn_name}`).", {"src/order.ts": b_o, "src/dedupe.ts": b_d}, {"src/order.ts": b_o, "src/dedupe.ts": f_d}, test, "TS2322 / TS2345 on `sorted[0]` and `sorted[i]`.", idx))
        idx += 1

    return out


def _build_runtime_strict_logic() -> list[TsSpec]:
    fam = "repair_runtime_strict_logic"
    out: list[TsSpec] = []
    idx = 0

    # Subtle runtime bugs in strict TypeScript (compiles cleanly or fails runtime tests!)
    # Archetype 1: `||` falsy trap losing explicit `0`, `""`, or `false` -> fix with `??` (4 variants)
    for t_name, fn_name in [
        ("RetryOverrides", "resolveRetryConfig"),
        ("PoolSettings", "resolvePoolSettings"),
        ("CacheOptions", "resolveCacheOptions"),
        ("WorkerTuning", "resolveWorkerTuning"),
    ]:
        broken = f"""
export interface {t_name} {{
  readonly retries?: number;
  readonly prefix?: string;
  readonly enabled?: boolean;
}}
export function {fn_name}(ov: {t_name}): Required<{t_name}> {{
  return {{
    retries: ov.retries || 3,
    prefix: ov.prefix || "app",
    enabled: ov.enabled || true,
  }};
}}
"""
        fixed = f"""
export interface {t_name} {{
  readonly retries?: number;
  readonly prefix?: string;
  readonly enabled?: boolean;
}}
export function {fn_name}(ov: {t_name}): Required<{t_name}> {{
  return {{
    retries: ov.retries ?? 3,
    prefix: ov.prefix ?? "app",
    enabled: ov.enabled ?? true,
  }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}({{ retries: 0, prefix: "", enabled: false }}), {{ retries: 0, prefix: "", enabled: false }});
assertEq({fn_name}({{}}), {{ retries: 3, prefix: "app", enabled: true }});
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix the falsy-default bug in `{fn_name}` so explicit `0`, `''`, and `false` overrides are preserved.", broken, fixed, test, "Runtime test failure: `{ retries: 0, prefix: '', enabled: false }` was overwritten by defaults.", idx))
        idx += 1

    # Archetype 2: Prototype-property collision (`key in obj` vs `Object.hasOwn`) (4 variants)
    for t_name, fn_name in [
        ("DictLookup", "safeLookupOrDefault"),
        ("EnvTable", "readEnvStrict"),
        ("HeaderMap", "getOwnHeader"),
        ("AttrBag", "readOwnAttr"),
    ]:
        broken = f"""
export type {t_name} = Readonly<Record<string, string>>;
export function {fn_name}(table: {t_name}, key: string, fallback: string): string {{
  if (key in table) {{
    return table[key] ?? fallback;
  }}
  return fallback;
}}
"""
        fixed = f"""
export type {t_name} = Readonly<Record<string, string>>;
export function {fn_name}(table: {t_name}, key: string, fallback: string): string {{
  if (Object.hasOwn(table, key)) {{
    return table[key] ?? fallback;
  }}
  return fallback;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}({{ a: "1" }}, "a", "def"), "1");
assertEq({fn_name}({{ a: "1" }}, "toString", "def"), "def");
assertEq({fn_name}({{ a: "1" }}, "constructor", "def"), "def");
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix prototype-chain lookup bug in `{fn_name}` so inherited keys like `toString` or `constructor` return `fallback`.", broken, fixed, test, "Runtime failure: `toString` returned `Object.prototype.toString` instead of fallback.", idx))
        idx += 1

    # Archetype 3: Shared mutable default array across calls/instances (4 variants)
    for t_name, fn_name in [
        ("TagBundle", "createTagBundle"),
        ("ScopeEntry", "makeScopeEntry"),
        ("RuleGroup", "buildRuleGroup"),
        ("FlagList", "initFlagList"),
    ]:
        broken = f"""
export interface {t_name} {{ readonly name: string; readonly tags: string[]; }}
const DEFAULT_TAGS: string[] = [];
export function {fn_name}(name: string, extraTag?: string): {t_name} {{
  const tags = DEFAULT_TAGS;
  if (extraTag) tags.push(extraTag);
  return {{ name, tags }};
}}
"""
        fixed = f"""
export interface {t_name} {{ readonly name: string; readonly tags: string[]; }}
export function {fn_name}(name: string, extraTag?: string): {t_name} {{
  const tags: string[] = [];
  if (extraTag) tags.push(extraTag);
  return {{ name, tags }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const a = {fn_name}("first", "x");
const b = {fn_name}("second", "y");
assertEq(a.tags, ["x"]);
assertEq(b.tags, ["y"]);
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix shared mutable default array bug in `{fn_name}` so separate calls do not leak tags.", broken, fixed, test, "Runtime failure: second call mutated first call's `tags` array.", idx))
        idx += 1

    # Archetype 4: `Array.prototype.sort()` default lexicographical sort on numbers (4 variants)
    for t_name, fn_name in [
        ("NumericRank", "sortAscendingCopy"),
        ("ScoreOrder", "rankNumbersAsc"),
        ("LatencySort", "sortDurationsAsc"),
        ("MetricOrder", "orderMetricsAsc"),
    ]:
        broken = f"""
export type {t_name} = number[];
export function {fn_name}(values: readonly number[]): {t_name} {{
  return [...values].sort();
}}
"""
        fixed = f"""
export type {t_name} = number[];
export function {fn_name}(values: readonly number[]): {t_name} {{
  return [...values].sort((a, b) => a - b);
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}([10, 2, -5, 100, 1]), [-5, 1, 2, 10, 100]);
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix lexicographical `.sort()` bug in `{fn_name}` so numbers sort numerically ascending.", broken, fixed, test, "Runtime failure: `[10, 2, -5, 100, 1]` sorted as `[-5, 1, 10, 100, 2]`.", idx))
        idx += 1

    # Archetype 5: UTF-16 surrogate pair codepoint truncation / length bug (4 variants)
    for t_name, fn_name in [
        ("UnicodePreview", "truncateCodePoints"),
        ("GlyphSlice", "sliceByCodePoints"),
        ("SafeExcerpt", "limitCodePoints"),
        ("CharPreview", "takeFirstCodePoints"),
    ]:
        broken = f"""
export type {t_name} = string;
export function {fn_name}(text: string, maxChars: number): {t_name} {{
  if (text.length <= maxChars) return text;
  return text.slice(0, maxChars);
}}
"""
        fixed = f"""
export type {t_name} = string;
export function {fn_name}(text: string, maxChars: number): {t_name} {{
  const chars = Array.from(text);
  if (chars.length <= maxChars) return text;
  return chars.slice(0, Math.max(0, maxChars)).join("");
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}("a🚀b🔥c", 3), "a🚀b");
assertEq({fn_name}("🚀🔥", 2), "🚀🔥");
assertEq({fn_name}("hello", 0), "");
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix UTF-16 surrogate-splitting bug in `{fn_name}` so truncation counts Unicode code points without splitting emoji.", broken, fixed, test, "Runtime failure: `'a🚀b🔥c'` truncated to 3 split the surrogate pair.", idx))
        idx += 1

    # Archetype 6: Stateful global RegExp `lastIndex` bug across repeated calls (4 variants)
    for t_name, fn_name in [
        ("EmailCheck", "isIdentifierToken"),
        ("CodeCheck", "matchesSlugToken"),
        ("KeyValidator", "validateKeyToken"),
        ("NameCheck", "isValidCodeName"),
    ]:
        broken = f"""
export type {t_name} = boolean;
const RE = /^[a-z][a-z0-9_-]*$/g;
export function {fn_name}(s: string): {t_name} {{
  return RE.test(s);
}}
"""
        fixed = f"""
export type {t_name} = boolean;
const RE = /^[a-z][a-z0-9_-]*$/;
export function {fn_name}(s: string): {t_name} {{
  return RE.test(s);
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assert({fn_name}("alpha_1"));
assert({fn_name}("alpha_1"), "second call failed due to stateful /g lastIndex");
assert({fn_name}("beta-2"));
assert(!{fn_name}("9bad"));
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "train", "medium", f"Fix stateful global RegExp `/g` `lastIndex` bug in `{fn_name}`.", broken, fixed, test, "Runtime failure: repeated calls to `RE.test('alpha_1')` alternate true/false.", idx))
        idx += 1

    return out


# ---------------------------------------------------------------------------
# Held-out VAL Strict Repair Families (2 families x 18 = 36 val tasks)
# ---------------------------------------------------------------------------

def _build_val_2file_exact_opt() -> list[TsSpec]:
    fam = "val_repair_2file_exact_opt"
    out: list[TsSpec] = []
    idx = 0

    # 6 archetypes x 3 variants = 18 held-out 2-file exactOptionalPropertyTypes + noUncheckedIndexedAccess repairs!
    # Archetype 1: Telemetry span builder across `src/span.ts` + `src/builder.ts`
    for sp_t, fn_name in [("SpanRecord", "finishSpan"), ("TraceEntry", "sealTrace"), ("PerfSpan", "completeSpan")]:
        b1 = f"""
export interface {sp_t} {{
  readonly id: string;
  readonly durationMs: number;
  readonly parentId?: string;
  readonly error?: string;
}}
"""
        b2 = f"""
import type {{ {sp_t} }} from "./span.js";
export function {fn_name}(
  id: string,
  durationMs: number,
  parentId: string | undefined,
  errors: readonly string[],
): {sp_t} {{
  return {{
    id,
    durationMs,
    parentId,
    error: errors[0],
  }};
}}
"""
        f2 = f"""
import type {{ {sp_t} }} from "./span.js";
export function {fn_name}(
  id: string,
  durationMs: number,
  parentId: string | undefined,
  errors: readonly string[],
): {sp_t} {{
  const firstErr = errors[0];
  return {{
    id,
    durationMs,
    ...(parentId !== undefined ? {{ parentId }} : {{}}),
    ...(firstErr !== undefined ? {{ error: firstErr }} : {{}}),
  }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./builder.js";
const a = {fn_name}("s1", 12, undefined, []);
assertEq(a, {{ id: "s1", durationMs: 12 }});
assert(!("parentId" in a) && !("error" in a));
const b = {fn_name}("s2", 5, "p1", ["boom"]);
assertEq(b, {{ id: "s2", durationMs: 5, parentId: "p1", error: "boom" }});
"""
        out.append(_mrep(f"{fam}_{idx:02d}", fam, "val", "hard", f"Fix `exactOptionalPropertyTypes` + `noUncheckedIndexedAccess` errors in `src/builder.ts` (`{fn_name}`).", {"src/span.ts": b1, "src/builder.ts": b2}, {"src/span.ts": b1, "src/builder.ts": f2}, test, "TS2375 in src/builder.ts under exactOptionalPropertyTypes: true.", idx, exact_optional=True))
        idx += 1

    # Archetype 2: Webhook subscription patcher across `src/sub.ts` + `src/patch.ts`
    for sub_t, fn_name in [("WebhookSub", "patchSubscription"), ("HookTarget", "updateHookTarget"), ("CallbackReg", "applyHookPatch")]:
        b1 = f"""
export interface {sub_t} {{
  readonly url: string;
  readonly secret?: string;
  readonly retryLimit?: number;
}}
"""
        b2 = f"""
import type {{ {sub_t} }} from "./sub.js";
export function {fn_name}(
  cur: {sub_t},
  secret: string | null,
  retryLimit: number | null,
): {sub_t} {{
  const next: {{ url: string; secret?: string; retryLimit?: number }} = {{ ...cur }};
  next.secret = secret === null ? undefined : secret;
  next.retryLimit = retryLimit === null ? undefined : retryLimit;
  return next;
}}
"""
        f2 = f"""
import type {{ {sub_t} }} from "./sub.js";
export function {fn_name}(
  cur: {sub_t},
  secret: string | null,
  retryLimit: number | null,
): {sub_t} {{
  const next: {{ url: string; secret?: string; retryLimit?: number }} = {{ ...cur }};
  if (secret === null) delete next.secret;
  else next.secret = secret;
  if (retryLimit === null) delete next.retryLimit;
  else next.retryLimit = retryLimit;
  return next;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./patch.js";
const u = {fn_name}({{ url: "https://a", secret: "old", retryLimit: 3 }}, null, 5);
assertEq(u, {{ url: "https://a", retryLimit: 5 }});
assert(!("secret" in u));
"""
        out.append(_mrep(f"{fam}_{idx:02d}", fam, "val", "hard", f"Fix `exactOptionalPropertyTypes` error in `src/patch.ts` by deleting cleared optional keys.", {"src/sub.ts": b1, "src/patch.ts": b2}, {"src/sub.ts": b1, "src/patch.ts": f2}, test, "TS2412 under exactOptionalPropertyTypes: true.", idx, exact_optional=True))
        idx += 1

    # Archetype 3: Feature-flag override merger across `src/flags.ts` + `src/resolve.ts`
    for f_t, fn_name in [("FlagEntry", "mergeFlagOverride"), ("ToggleConfig", "resolveToggle"), ("SwitchSpec", "combineSwitch")]:
        b1 = f"""
export interface {f_t} {{
  readonly key: string;
  readonly enabled: boolean;
  readonly owner?: string;
}}
"""
        b2 = f"""
import type {{ {f_t} }} from "./flags.js";
export function {fn_name}(items: readonly {f_t}[], idx: number, overrideOwner?: string): {f_t} | null {{
  if (idx < 0 || idx >= items.length) return null;
  const item = items[idx];
  return {{ key: item.key, enabled: item.enabled, owner: overrideOwner ?? item.owner }};
}}
"""
        f2 = f"""
import type {{ {f_t} }} from "./flags.js";
export function {fn_name}(items: readonly {f_t}[], idx: number, overrideOwner?: string): {f_t} | null {{
  const item = items[idx];
  if (item === undefined) return null;
  const owner = overrideOwner ?? item.owner;
  return {{
    key: item.key,
    enabled: item.enabled,
    ...(owner !== undefined ? {{ owner }} : {{}}),
  }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./resolve.js";
const list = [{{ key: "dark", enabled: true }}];
const r1 = {fn_name}(list, 0);
assertEq(r1, {{ key: "dark", enabled: true }});
assert(r1 !== null && !("owner" in r1));
assertEq({fn_name}(list, 0, "team-a"), {{ key: "dark", enabled: true, owner: "team-a" }});
assertEq({fn_name}(list, 9), null);
"""
        out.append(_mrep(f"{fam}_{idx:02d}", fam, "val", "hard", f"Fix both `noUncheckedIndexedAccess` and `exactOptionalPropertyTypes` errors in `src/resolve.ts`.", {"src/flags.ts": b1, "src/resolve.ts": b2}, {"src/flags.ts": b1, "src/resolve.ts": f2}, test, "TS2532 + TS2375 in src/resolve.ts.", idx, exact_optional=True))
        idx += 1

    # Archetype 4: Session cookie options serializer (`src/cookie.ts` + `src/format.ts`)
    for c_t, fn_name in [("CookieOpts", "buildCookieOpts"), ("SessionCookie", "makeCookieSpec"), ("AuthCookie", "createCookieOpts")]:
        b1 = f"""
export interface {c_t} {{
  readonly name: string;
  readonly value: string;
  readonly maxAge?: number;
  readonly domain?: string;
}}
"""
        b2 = f"""
import type {{ {c_t} }} from "./cookie.js";
export function {fn_name}(name: string, value: string, meta: Readonly<Record<string, string>>): {c_t} {{
  const ageRaw = meta["maxAge"];
  const maxAge = ageRaw !== undefined ? Number(ageRaw) : undefined;
  return {{
    name,
    value,
    maxAge: maxAge !== undefined && Number.isFinite(maxAge) ? maxAge : undefined,
    domain: meta["domain"],
  }};
}}
"""
        f2 = f"""
import type {{ {c_t} }} from "./cookie.js";
export function {fn_name}(name: string, value: string, meta: Readonly<Record<string, string>>): {c_t} {{
  const ageRaw = meta["maxAge"];
  const parsedAge = ageRaw !== undefined && ageRaw.trim() !== "" ? Number(ageRaw) : NaN;
  const domain = meta["domain"];
  return {{
    name,
    value,
    ...(Number.isFinite(parsedAge) ? {{ maxAge: parsedAge }} : {{}}),
    ...(domain !== undefined ? {{ domain }} : {{}}),
  }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./format.js";
const c1 = {fn_name}("sid", "abc", {{ maxAge: "3600" }});
assertEq(c1, {{ name: "sid", value: "abc", maxAge: 3600 }});
assert(!("domain" in c1));
const c2 = {fn_name}("sid", "abc", {{ maxAge: "bad", domain: "ex.com" }});
assertEq(c2, {{ name: "sid", value: "abc", domain: "ex.com" }});
assert(!("maxAge" in c2));
"""
        out.append(_mrep(f"{fam}_{idx:02d}", fam, "val", "hard", f"Fix `exactOptionalPropertyTypes` error in `src/format.ts` (`{fn_name}`).", {"src/cookie.ts": b1, "src/format.ts": b2}, {"src/cookie.ts": b1, "src/format.ts": f2}, test, "TS2375 in src/format.ts under exactOptionalPropertyTypes: true.", idx, exact_optional=True))
        idx += 1

    # Archetype 5: Invoice draft normalizer (`src/invoice.ts` + `src/normalize.ts`)
    for inv_t, fn_name in [("InvoiceDraft", "normalizeInvoice"), ("BillDraft", "cleanBillDraft"), ("ReceiptDraft", "prepareReceipt")]:
        b1 = f"""
export interface {inv_t} {{
  readonly totalCents: number;
  readonly poNumber?: string;
  readonly memo?: string;
}}
"""
        b2 = f"""
import type {{ {inv_t} }} from "./invoice.js";
export function {fn_name}(items: readonly number[], po?: string, memo?: string): {inv_t} {{
  let totalCents = 0;
  for (let i = 0; i < items.length; i++) totalCents += items[i];
  return {{ totalCents, poNumber: po, memo }};
}}
"""
        f2 = f"""
import type {{ {inv_t} }} from "./invoice.js";
export function {fn_name}(items: readonly number[], po?: string, memo?: string): {inv_t} {{
  let totalCents = 0;
  for (const n of items) totalCents += n;
  return {{
    totalCents,
    ...(po !== undefined ? {{ poNumber: po }} : {{}}),
    ...(memo !== undefined ? {{ memo }} : {{}}),
  }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./normalize.js";
const d = {fn_name}([100, 250], "PO-7");
assertEq(d, {{ totalCents: 350, poNumber: "PO-7" }});
assert(!("memo" in d));
"""
        out.append(_mrep(f"{fam}_{idx:02d}", fam, "val", "hard", f"Fix `noUncheckedIndexedAccess` and `exactOptionalPropertyTypes` errors in `src/normalize.ts`.", {"src/invoice.ts": b1, "src/normalize.ts": b2}, {"src/invoice.ts": b1, "src/normalize.ts": f2}, test, "TS2532 + TS2375 in src/normalize.ts.", idx, exact_optional=True))
        idx += 1

    # Archetype 6: Schedule window updater (`src/window.ts` + `src/update.ts`)
    for w_t, fn_name in [("ScheduleWindow", "cloneWindowWithNote"), ("MaintSlot", "attachSlotNote"), ("CronWindow", "withWindowLabel")]:
        b1 = f"""
export interface {w_t} {{
  readonly startMin: number;
  readonly endMin: number;
  readonly note?: string;
}}
"""
        b2 = f"""
import type {{ {w_t} }} from "./window.js";
export function {fn_name}(w: {w_t}, note: string | undefined): {w_t} {{
  return {{ startMin: w.startMin, endMin: w.endMin, note }};
}}
"""
        f2 = f"""
import type {{ {w_t} }} from "./window.js";
export function {fn_name}(w: {w_t}, note: string | undefined): {w_t} {{
  return {{
    startMin: w.startMin,
    endMin: w.endMin,
    ...(note !== undefined ? {{ note }} : {{}}),
  }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./update.js";
const a = {fn_name}({{ startMin: 10, endMin: 20, note: "old" }}, undefined);
assertEq(a, {{ startMin: 10, endMin: 20 }});
assert(!("note" in a));
assertEq({fn_name}({{ startMin: 10, endMin: 20 }}, "ok"), {{ startMin: 10, endMin: 20, note: "ok" }});
"""
        out.append(_mrep(f"{fam}_{idx:02d}", fam, "val", "medium", f"Fix `exactOptionalPropertyTypes` error in `src/update.ts` (`{fn_name}`).", {"src/window.ts": b1, "src/update.ts": b2}, {"src/window.ts": b1, "src/update.ts": f2}, test, "TS2375 in src/update.ts under exactOptionalPropertyTypes: true.", idx, exact_optional=True))
        idx += 1

    return out


def _build_val_async_strict() -> list[TsSpec]:
    fam = "val_repair_async_strict"
    out: list[TsSpec] = []
    idx = 0

    # 6 archetypes x 3 variants = 18 held-out single-file strict async/error/optional repairs
    # Archetype 1: Unknown catch error narrowing in async batch runner
    for t_name, fn_name in [("BatchFailItem", "runStrictBatch"), ("JobRunOutcome", "collectAsyncOutcomes"), ("StepAttempt", "executeAsyncSteps")]:
        broken = f"""
export type {t_name}<T> = {{ readonly ok: true; readonly value: T }} | {{ readonly ok: false; readonly message: string }};
export async function {fn_name}<T>(fns: readonly (() => Promise<T>)[]): Promise<{t_name}<T>[]> {{
  const out: {t_name}<T>[] = [];
  for (let i = 0; i < fns.length; i++) {{
    try {{
      out.push({{ ok: true, value: await fns[i]() }});
    }} catch (e) {{
      out.push({{ ok: false, message: e.message }});
    }}
  }}
  return out;
}}
"""
        fixed = f"""
export type {t_name}<T> = {{ readonly ok: true; readonly value: T }} | {{ readonly ok: false; readonly message: string }};
export async function {fn_name}<T>(fns: readonly (() => Promise<T>)[]): Promise<{t_name}<T>[]> {{
  const out: {t_name}<T>[] = [];
  for (const fn of fns) {{
    try {{
      out.push({{ ok: true, value: await fn() }});
    }} catch (e: unknown) {{
      const message = e instanceof Error ? e.message : String(e);
      out.push({{ ok: false, message }});
    }}
  }}
  return out;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  const r = await {fn_name}([async () => 1, async () => {{ throw new Error("bad"); }}, async () => {{ throw "str"; }}]);
  assertEq(r, [{{ ok: true, value: 1 }}, {{ ok: false, message: "bad" }}, {{ ok: false, message: "str" }}]);
}}
main();
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "val", "medium", f"Fix `noUncheckedIndexedAccess` and `useUnknownInCatchVariables` errors in `{fn_name}`.", broken, fixed, test, "TS2722 + TS18046 in src/solution.ts.", idx))
        idx += 1

    # Archetype 2: Exact optional callback in async hook runner
    for opt_t, fn_name in [("AsyncHookOpts", "runWithOptionalHooks"), ("TaskCallbacks", "executeWithHooks"), ("PipelineHooks", "invokeHookedAsync")]:
        broken = f"""
export interface {opt_t}<T> {{
  readonly onSuccess?: (val: T) => void;
  readonly onError?: (msg: string) => void;
}}
export async function {fn_name}<T>(
  op: () => Promise<T>,
  onSuccess: ((val: T) => void) | undefined,
): Promise<T> {{
  const opts: {opt_t}<T> = {{ onSuccess }};
  const val = await op();
  opts.onSuccess?.(val);
  return val;
}}
"""
        fixed = f"""
export interface {opt_t}<T> {{
  readonly onSuccess?: (val: T) => void;
  readonly onError?: (msg: string) => void;
}}
export async function {fn_name}<T>(
  op: () => Promise<T>,
  onSuccess: ((val: T) => void) | undefined,
): Promise<T> {{
  const opts: {opt_t}<T> = onSuccess !== undefined ? {{ onSuccess }} : {{}};
  const val = await op();
  opts.onSuccess?.(val);
  return val;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  let seen = 0;
  assertEq(await {fn_name}(async () => 7, (v) => {{ seen = v; }}), 7);
  assertEq(seen, 7);
  assertEq(await {fn_name}(async () => 9, undefined), 9);
}}
main();
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "val", "hard", f"Fix `exactOptionalPropertyTypes` error in `{fn_name}`.", broken, fixed, test, "TS2375 under exactOptionalPropertyTypes: true.", idx, exact_optional=True))
        idx += 1

    # Archetype 3: Async parallel map preserving order under noUncheckedIndexedAccess
    for t_name, fn_name in [("ParallelOut", "mapAsyncOrdered"), ("IndexedAsyncRes", "collectOrderedAsync"), ("ConcurrentOut", "runOrderedMap")]:
        broken = f"""
export type {t_name}<R> = R[];
export async function {fn_name}<T, R>(items: readonly T[], fn: (x: T) => Promise<R>): Promise<{t_name}<R>> {{
  const out = new Array<R>(items.length);
  await Promise.all(items.map(async (_x, i) => {{
    out[i] = await fn(items[i]);
  }}));
  return out;
}}
"""
        fixed = f"""
export type {t_name}<R> = R[];
export async function {fn_name}<T, R>(items: readonly T[], fn: (x: T) => Promise<R>): Promise<{t_name}<R>> {{
  return Promise.all(items.map((item) => fn(item)));
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  const r = await {fn_name}([10, 2, 5], async (ms) => {{
    await new Promise((res) => setTimeout(res, ms));
    return ms * 2;
  }});
  assertEq(r, [20, 4, 10]);
}}
main();
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "val", "medium", f"Fix `noUncheckedIndexedAccess` error on `items[i]` in `{fn_name}`.", broken, fixed, test, "TS2345: Argument of type 'T | undefined' is not assignable to parameter of type 'T'.", idx))
        idx += 1

    # Archetype 4: Missing `await` causing unhandled error escape in try/catch
    for t_name, fn_name in [("SafeAsyncVal", "catchAsyncToNull"), ("GuardedCall", "tryOrNullAsync"), ("FallbackAsync", "resolveOrNull")]:
        broken = f"""
export type {t_name}<T> = T | null;
export async function {fn_name}<T>(op: () => Promise<T>): Promise<{t_name}<T>> {{
  try {{
    return op();
  }} catch {{
    return null;
  }}
}}
"""
        fixed = f"""
export type {t_name}<T> = T | null;
export async function {fn_name}<T>(op: () => Promise<T>): Promise<{t_name}<T>> {{
  try {{
    return await op();
  }} catch {{
    return null;
  }}
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  assertEq(await {fn_name}(async () => 42), 42);
  assertEq(await {fn_name}(async () => {{ throw new Error("boom"); }}), null);
}}
main();
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "val", "medium", f"Fix the missing `await` bug in `{fn_name}` so rejected promises are caught and converted to `null`.", broken, fixed, test, "Runtime failure: rejected promise escaped `try { return op(); } catch`.", idx))
        idx += 1

    # Archetype 5: Async sequential reduce with unchecked index access
    for t_name, fn_name in [("FoldOut", "reduceAsyncSerial"), ("ChainResult", "foldAsyncLeft"), ("SeqAccum", "serialAsyncReduce")]:
        broken = f"""
export type {t_name}<A> = A;
export async function {fn_name}<T, A>(items: readonly T[], init: A, fn: (acc: A, x: T) => Promise<A>): Promise<{t_name}<A>> {{
  let acc = init;
  for (let i = 0; i < items.length; i++) {{
    acc = await fn(acc, items[i]);
  }}
  return acc;
}}
"""
        fixed = f"""
export type {t_name}<A> = A;
export async function {fn_name}<T, A>(items: readonly T[], init: A, fn: (acc: A, x: T) => Promise<A>): Promise<{t_name}<A>> {{
  let acc = init;
  for (const item of items) {{
    acc = await fn(acc, item);
  }}
  return acc;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  assertEq(await {fn_name}([1, 2, 3], 10, async (a, b) => a + b), 16);
}}
main();
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "val", "medium", f"Fix `noUncheckedIndexedAccess` error in `{fn_name}`.", broken, fixed, test, "TS2345 on `items[i]`.", idx))
        idx += 1

    # Archetype 6: AbortSignal check + listener cleanup leak fix
    for t_name, fn_name in [("DelayRes", "delayCleanly"), ("SleepOutcome", "sleepCancellable"), ("WaitResult", "waitMsAbortable")]:
        broken = f"""
export type {t_name} = "done" | "aborted";
export function {fn_name}(ms: number, signal?: AbortSignal): Promise<{t_name}> {{
  return new Promise<{t_name}>((resolve) => {{
    const t = setTimeout(() => resolve("done"), ms);
    signal?.addEventListener("abort", () => {{
      clearTimeout(t);
      resolve("aborted");
    }});
  }});
}}
"""
        fixed = f"""
export type {t_name} = "done" | "aborted";
export function {fn_name}(ms: number, signal?: AbortSignal): Promise<{t_name}> {{
  if (signal?.aborted) return Promise.resolve("aborted");
  return new Promise<{t_name}>((resolve) => {{
    const onAbort = (): void => {{
      clearTimeout(t);
      resolve("aborted");
    }};
    const t = setTimeout(() => {{
      signal?.removeEventListener("abort", onAbort);
      resolve("done");
    }}, Math.max(0, ms));
    signal?.addEventListener("abort", onAbort, {{ once: true }});
  }});
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  const ac1 = new AbortController();
  ac1.abort();
  const t0 = Date.now();
  assertEq(await {fn_name}(200, ac1.signal), "aborted");
  assert(Date.now() - t0 < 80, "pre-aborted signal should resolve immediately");
  assertEq(await {fn_name}(5), "done");
}}
main();
"""
        out.append(_srep(f"{fam}_{idx:02d}", fam, "val", "hard", f"Fix `{fn_name}` so pre-aborted signals resolve immediately as `'aborted'` and completed timers remove their abort listener.", broken, fixed, test, "Runtime failure: pre-aborted AbortSignal waited full 200ms and returned 'done'.", idx))
        idx += 1

    return out


def build_strict_repair_specs() -> list[TsSpec]:
    specs: list[TsSpec] = []
    specs.extend(_build_indexed_arrays())
    specs.extend(_build_indexed_records())
    specs.extend(_build_exact_optional_single())
    specs.extend(_build_narrowing_bugs())
    specs.extend(_build_2file_contract())
    specs.extend(_build_2file_indexed())
    specs.extend(_build_2file_generics())
    specs.extend(_build_runtime_strict_logic())
    specs.extend(_build_val_2file_exact_opt())
    specs.extend(_build_val_async_strict())
    return specs
