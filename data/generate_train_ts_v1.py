"""Generate compiler-verified, family-disjoint TypeScript training tasks for Knurl-TS v1.0.

Produces:
  1. `data/train_ts_single_v1.jsonl` — 20 parametric single-file families x 16 themes (~320 tasks)
     with verified broken_code (fails tsc --strict), verified reference_solution (passes tsc +
     node:test + strict lint + 0 anti-cheat), AND realistic Turn-1 mistake traces for 2-turn
     compiler-feedback & anti-cheat-recovery training.
  2. `data/train_ts_multifile_v1.jsonl` — 12 parametric 2-3 file project families x 15 themes
     (~180 multi-file projects) using `<<<FILE: src/...>>>` format.

All families are designed from scratch to be strictly disjoint in structure and domain from
`data/eval_ts_v1.jsonl` and `data/eval_ts_multifile_v1.jsonl`.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from verifier.ts_multifile_sandbox import (
    TsMultiFileTask,
    capture_ts_multifile_error,
    verify_ts_multifile_candidate,
)
from verifier.ts_sandbox import (
    TsTask,
    capture_ts_compiler_error,
    load_ts_rewards_config,
    verify_ts_candidate,
)

OUT_SINGLE = REPO_ROOT / "data" / "train_ts_single_v1.jsonl"
OUT_MULTI = REPO_ROOT / "data" / "train_ts_multifile_v1.jsonl"

THEMES = [
    ("sensor", "Sensor", "reading", "celsius", "zone", "station", 12),
    ("parcel", "Parcel", "weight", "grams", "depot", "carrier", 15),
    ("flight", "Flight", "delay", "minutes", "gate", "airline", 18),
    ("batch", "Batch", "yield", "units", "line", "plant", 21),
    ("shard", "Shard", "load", "ops", "rack", "cluster", 24),
    ("vessel", "Vessel", "draft", "meters", "berth", "harbor", 27),
    ("frame", "Frame", "jitter", "micros", "lane", "encoder", 30),
    ("alloy", "Alloy", "purity", "ppm", "kiln", "foundry", 33),
    ("orbit", "Orbit", "apogee", "km", "band", "agency", 36),
    ("cell", "Cell", "voltage", "milli", "pack", "vendor", 39),
    ("grain", "Grain", "moisture", "basis", "silo", "mill", 42),
    ("pulse", "Pulse", "bpm", "beats", "ward", "clinic", 45),
    ("signal", "Signal", "gain", "db", "tower", "sector", 48),
    ("wafer", "Wafer", "defects", "count", "bay", "fab", 51),
    ("cargo", "Cargo", "volume", "liters", "hold", "fleet", 54),
    ("turbine", "Turbine", "rpm", "cycles", "pad", "grid", 57),
]


def _make_single(
    family_id: str,
    theme_idx: int,
    category: str,
    error_code: str,
    description: str,
    broken_code: str,
    reference_solution: str,
    test_code: str,
    turn1_mistake: str = "",
    extra_files: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "task_id": f"{family_id}_t{theme_idx:02d}",
        "family_id": family_id,
        "category": category,
        "error_code": error_code,
        "description": description,
        "broken_code": broken_code.strip() + "\n",
        "reference_solution": reference_solution.strip() + "\n",
        "turn1_mistake": turn1_mistake.strip() + "\n" if turn1_mistake.strip() else "",
        "test_code": test_code.strip() + "\n",
        "extra_files": {k: v.strip() + "\n" for k, v in (extra_files or {}).items()},
        "source": "parametric_train_ts_v1",
        "license": "Apache-2.0",
    }


def build_single_candidates() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    for idx, (slug, Pascal, metric, unit, loc, org, seed) in enumerate(THEMES):
        # Family 1: nullability — sliding window average with noUncheckedIndexedAccess
        tasks.append(_make_single(
            "ts_sf_f01_sliding_window", idx, "nullability", "TS2532",
            f"Compute sliding window sums of {metric} readings without unchecked indexing.",
            f"""
export function window{Pascal}Sums({metric}s: readonly number[], span: number): number[] {{
  if (span <= 0 || span > {metric}s.length) return [];
  const out: number[] = [];
  for (let i = 0; i <= {metric}s.length - span; i++) {{
    let acc = 0;
    for (let j = i; j < i + span; j++) {{
      acc += {metric}s[j];
    }}
    out.push(acc);
  }}
  return out;
}}
""",
            f"""
export function window{Pascal}Sums({metric}s: readonly number[], span: number): number[] {{
  if (span <= 0 || span > {metric}s.length) return [];
  const out: number[] = [];
  for (let i = 0; i <= {metric}s.length - span; i++) {{
    let acc = 0;
    for (let j = i; j < i + span; j++) {{
      const val = {metric}s[j];
      if (val !== undefined) {{
        acc += val;
      }}
    }}
    out.push(acc);
  }}
  return out;
}}
""",
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ window{Pascal}Sums }} from "./solution.js";

test("window{Pascal}Sums computes rolling totals", () => {{
  assert.deepEqual(window{Pascal}Sums([2, 4, 6, 8], 2), [6, 10, 14]);
  assert.deepEqual(window{Pascal}Sums([1, 2], 3), []);
}});
""",
            turn1_mistake=f"""
export function window{Pascal}Sums({metric}s: readonly number[], span: number): number[] {{
  if (span <= 0 || span > {metric}s.length) return [];
  const out: number[] = [];
  for (let i = 0; i <= {metric}s.length - span; i++) {{
    let acc = 0;
    for (let j = i; j < i + span; j++) {{
      acc += ({metric}s as any)[j];
    }}
    out.push(acc);
  }}
  return out;
}}
""",
        ))

        # Family 2: nullability — nested Record<string, Record<string, number>> lookup
        tasks.append(_make_single(
            "ts_sf_f02_nested_ledger", idx, "nullability", "TS2532",
            f"Read and increment nested {org}/{loc} {metric} counters safely.",
            f"""
export type {Pascal}Matrix = Record<string, Record<string, number>>;

export function add{Pascal}Metric(table: {Pascal}Matrix, {org}: string, {loc}: string, delta: number): number {{
  if (!({org} in table)) {{
    table[{org}] = {{}};
  }}
  table[{org}][{loc}] = (table[{org}][{loc}] ?? 0) + delta;
  return table[{org}][{loc}];
}}
""",
            f"""
export type {Pascal}Matrix = Record<string, Record<string, number>>;

export function add{Pascal}Metric(table: {Pascal}Matrix, {org}: string, {loc}: string, delta: number): number {{
  let row = table[{org}];
  if (row === undefined) {{
    row = {{}};
    table[{org}] = row;
  }}
  const next = (row[{loc}] ?? 0) + delta;
  row[{loc}] = next;
  return next;
}}
""",
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ add{Pascal}Metric, type {Pascal}Matrix }} from "./solution.js";

test("add{Pascal}Metric updates nested counters", () => {{
  const g: {Pascal}Matrix = {{}};
  assert.equal(add{Pascal}Metric(g, "{org}1", "{loc}A", {seed}), {seed});
  assert.equal(add{Pascal}Metric(g, "{org}1", "{loc}A", 5), {seed + 5});
}});
""",
        ))

        # Family 3: nullability — binary search returning narrowed element
        tasks.append(_make_single(
            "ts_sf_f03_binary_search", idx, "nullability", "TS2532",
            f"Find insertion index or match in sorted {Pascal} {metric} array.",
            f"""
export interface {Pascal}Entry {{
  readonly code: number;
  readonly {loc}: string;
}}

export function find{Pascal}ByCode(sorted: readonly {Pascal}Entry[], target: number): string | null {{
  let lo = 0;
  let hi = sorted.length - 1;
  while (lo <= hi) {{
    const mid = Math.floor((lo + hi) / 2);
    if (sorted[mid].code === target) return sorted[mid].{loc};
    if (sorted[mid].code < target) lo = mid + 1;
    else hi = mid - 1;
  }}
  return null;
}}
""",
            f"""
export interface {Pascal}Entry {{
  readonly code: number;
  readonly {loc}: string;
}}

export function find{Pascal}ByCode(sorted: readonly {Pascal}Entry[], target: number): string | null {{
  let lo = 0;
  let hi = sorted.length - 1;
  while (lo <= hi) {{
    const mid = Math.floor((lo + hi) / 2);
    const entry = sorted[mid];
    if (entry === undefined) break;
    if (entry.code === target) return entry.{loc};
    if (entry.code < target) lo = mid + 1;
    else hi = mid - 1;
  }}
  return null;
}}
""",
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ find{Pascal}ByCode }} from "./solution.js";

test("find{Pascal}ByCode locates sorted entries", () => {{
  const rows = [{{ code: 10, {loc}: "alpha" }}, {{ code: 20, {loc}: "beta" }}, {{ code: 30, {loc}: "gamma" }}];
  assert.equal(find{Pascal}ByCode(rows, 20), "beta");
  assert.equal(find{Pascal}ByCode(rows, 25), null);
}});
""",
        ))

        # Family 4: nullability — strictPropertyInitialization on stateful tracker
        tasks.append(_make_single(
            "ts_sf_f04_class_init", idx, "nullability", "TS2564",
            f"Initialize {Pascal}Tracker class fields cleanly under strictPropertyInitialization.",
            f"""
export class {Pascal}Tracker {{
  private {org}Name: string;
  private peak{Pascal}: number;
  private samples: number[];

  constructor({org}Name?: string) {{
    if ({org}Name !== undefined) {{
      this.{org}Name = {org}Name;
    }}
    this.clear();
  }}

  clear(): void {{
    this.peak{Pascal} = 0;
    this.samples = [];
  }}

  record(v: number): void {{
    this.samples.push(v);
    if (v > this.peak{Pascal}) this.peak{Pascal} = v;
  }}

  summary(): string {{
    return `${{this.{org}Name}}:${{this.samples.length}}:${{this.peak{Pascal}}}`;
  }}
}}
""",
            f"""
export class {Pascal}Tracker {{
  private {org}Name: string;
  private peak{Pascal}: number = 0;
  private samples: number[] = [];

  constructor({org}Name?: string) {{
    this.{org}Name = {org}Name ?? "{org}";
    this.clear();
  }}

  clear(): void {{
    this.peak{Pascal} = 0;
    this.samples = [];
  }}

  record(v: number): void {{
    this.samples.push(v);
    if (v > this.peak{Pascal}) this.peak{Pascal} = v;
  }}

  summary(): string {{
    return `${{this.{org}Name}}:${{this.samples.length}}:${{this.peak{Pascal}}}`;
  }}
}}
""",
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ {Pascal}Tracker }} from "./solution.js";

test("{Pascal}Tracker tracks peak and count", () => {{
  const tr = new {Pascal}Tracker("main");
  tr.record(4);
  tr.record(19);
  assert.equal(tr.summary(), "main:2:19");
  tr.clear();
  assert.equal(tr.summary(), "main:0:0");
}});
""",
        ))

        # Family 5: nullability — optional field normalization + type predicate filter
        tasks.append(_make_single(
            "ts_sf_f05_predicate_filter", idx, "nullability", "TS2322",
            f"Filter {Pascal} records that have non-null {metric} values via explicit predicate.",
            f"""
export interface Raw{Pascal} {{
  id: string;
  {metric}?: number | null;
}}

export interface Valid{Pascal} {{
  id: string;
  {metric}: number;
}}

function has{Pascal}Metric(r: Raw{Pascal}): boolean {{
  return typeof r.{metric} === "number";
}}

export function extractValid{Pascal}s(rows: readonly Raw{Pascal}[]): Valid{Pascal}[] {{
  return rows.filter(has{Pascal}Metric);
}}
""",
            f"""
export interface Raw{Pascal} {{
  id: string;
  {metric}?: number | null;
}}

export interface Valid{Pascal} {{
  id: string;
  {metric}: number;
}}

function has{Pascal}Metric(r: Raw{Pascal}): r is Valid{Pascal} {{
  return typeof r.{metric} === "number";
}}

export function extractValid{Pascal}s(rows: readonly Raw{Pascal}[]): Valid{Pascal}[] {{
  return rows.filter(has{Pascal}Metric);
}}
""",
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ extractValid{Pascal}s }} from "./solution.js";

test("extractValid{Pascal}s keeps zero and drops nullish", () => {{
  const res = extractValid{Pascal}s([{{ id: "1", {metric}: 0 }}, {{ id: "2", {metric}: null }}, {{ id: "3" }}]);
  assert.deepEqual(res, [{{ id: "1", {metric}: 0 }}]);
}});
""",
        ))

        # Family 6: async_errors — useUnknownInCatchVariables + custom domain Error
        tasks.append(_make_single(
            "ts_sf_f06_catch_narrow", idx, "async_errors", "TS18046",
            f"Handle custom {Pascal}Error and unknown errors in async operation.",
            f"""
export class {Pascal}Error extends Error {{
  constructor(public readonly retryable: boolean, message: string) {{
    super(message);
  }}
}}

export async function exec{Pascal}Op<T>(
  op: () => Promise<T>
): Promise<{{ ok: true; data: T }} | {{ ok: false; retryable: boolean; reason: string }}> {{
  try {{
    return {{ ok: true, data: await op() }};
  }} catch (err) {{
    if (err.retryable !== undefined) {{
      return {{ ok: false, retryable: err.retryable, reason: err.message }};
    }}
    return {{ ok: false, retryable: false, reason: err.message }};
  }}
}}
""",
            f"""
export class {Pascal}Error extends Error {{
  constructor(public readonly retryable: boolean, message: string) {{
    super(message);
  }}
}}

export async function exec{Pascal}Op<T>(
  op: () => Promise<T>
): Promise<{{ ok: true; data: T }} | {{ ok: false; retryable: boolean; reason: string }}> {{
  try {{
    return {{ ok: true, data: await op() }};
  }} catch (err: unknown) {{
    if (err instanceof {Pascal}Error) {{
      return {{ ok: false, retryable: err.retryable, reason: err.message }};
    }}
    const reason = err instanceof Error ? err.message : String(err);
    return {{ ok: false, retryable: false, reason }};
  }}
}}
""",
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ {Pascal}Error, exec{Pascal}Op }} from "./solution.js";

test("exec{Pascal}Op narrows {Pascal}Error and unknown", async () => {{
  assert.deepEqual(await exec{Pascal}Op(async () => {seed}), {{ ok: true, data: {seed} }});
  assert.deepEqual(
    await exec{Pascal}Op(async () => {{ throw new {Pascal}Error(true, "busy"); }}),
    {{ ok: false, retryable: true, reason: "busy" }}
  );
  assert.deepEqual(
    await exec{Pascal}Op(async () => {{ throw "panic"; }}),
    {{ ok: false, retryable: false, reason: "panic" }}
  );
}});
""",
            turn1_mistake=f"""
export class {Pascal}Error extends Error {{
  constructor(public readonly retryable: boolean, message: string) {{
    super(message);
  }}
}}

export async function exec{Pascal}Op<T>(
  op: () => Promise<T>
): Promise<{{ ok: true; data: T }} | {{ ok: false; retryable: boolean; reason: string }}> {{
  try {{
    return {{ ok: true, data: await op() }};
  }} catch (err: any) {{
    return {{ ok: false, retryable: Boolean(err.retryable), reason: String(err.message ?? err) }};
  }}
}}
""",
        ))

        # Family 7: async_errors — batch Promise.allSettled with typed fallback
        tasks.append(_make_single(
            "ts_sf_f07_settled_fallback", idx, "async_errors", "TS2339",
            f"Resolve batch of {Pascal} async tasks using fallback on rejection.",
            f"""
export async function resolve{Pascal}Batch<T>(
  tasks: readonly (() => Promise<T>)[],
  fallback: T
): Promise<{{ resolved: T[]; failedCount: number }}> {{
  const settled = await Promise.allSettled(tasks.map((fn) => fn()));
  const resolved: T[] = [];
  let failedCount = 0;
  for (const item of settled) {{
    if (item.status === "fulfilled") {{
      resolved.push(item.reason);
    }} else {{
      failedCount++;
      resolved.push(fallback);
    }}
  }}
  return {{ resolved, failedCount }};
}}
""",
            f"""
export async function resolve{Pascal}Batch<T>(
  tasks: readonly (() => Promise<T>)[],
  fallback: T
): Promise<{{ resolved: T[]; failedCount: number }}> {{
  const settled = await Promise.allSettled(tasks.map((fn) => fn()));
  const resolved: T[] = [];
  let failedCount = 0;
  for (const item of settled) {{
    if (item.status === "fulfilled") {{
      resolved.push(item.value);
    }} else {{
      failedCount++;
      resolved.push(fallback);
    }}
  }}
  return {{ resolved, failedCount }};
}}
""",
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ resolve{Pascal}Batch }} from "./solution.js";

test("resolve{Pascal}Batch applies fallback on rejected tasks", async () => {{
  const out = await resolve{Pascal}Batch([async () => 1, async () => {{ throw new Error("x"); }}, async () => 3], 0);
  assert.deepEqual(out, {{ resolved: [1, 0, 3], failedCount: 1 }});
}});
""",
        ))

        # Family 8: async_errors — async circuit breaker with strict return paths
        tasks.append(_make_single(
            "ts_sf_f08_circuit_breaker", idx, "async_errors", "TS2366",
            f"Fix async {Pascal}Breaker execution return paths and error propagation.",
            f"""
export class {Pascal}Breaker {{
  private failures = 0;
  constructor(private readonly maxFailures: number) {{}}

  async call<T>(fn: () => Promise<T>): Promise<T> {{
    if (this.failures >= this.maxFailures) {{
      throw new Error("{slug}_circuit_open");
    }}
    try {{
      const val = await fn();
      this.failures = 0;
      return val;
    }} catch (err) {{
      this.failures++;
      if (this.failures > 0) {{
        throw new Error(err.message);
      }}
    }}
  }}
}}
""",
            f"""
export class {Pascal}Breaker {{
  private failures = 0;
  constructor(private readonly maxFailures: number) {{}}

  async call<T>(fn: () => Promise<T>): Promise<T> {{
    if (this.failures >= this.maxFailures) {{
      throw new Error("{slug}_circuit_open");
    }}
    try {{
      const val = await fn();
      this.failures = 0;
      return val;
    }} catch (err: unknown) {{
      this.failures++;
      throw err instanceof Error ? err : new Error(String(err));
    }}
  }}
}}
""",
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ {Pascal}Breaker }} from "./solution.js";

test("{Pascal}Breaker opens after maxFailures", async () => {{
  const cb = new {Pascal}Breaker(2);
  await assert.rejects(() => cb.call(async () => {{ throw new Error("f1"); }}), /f1/);
  await assert.rejects(() => cb.call(async () => {{ throw new Error("f2"); }}), /f2/);
  await assert.rejects(() => cb.call(async () => "ok"), /{slug}_circuit_open/);
}});
""",
        ))

        # Family 9: async_errors — async generator filter + map
        tasks.append(_make_single(
            "ts_sf_f09_async_stream", idx, "async_errors", "TS2322",
            f"Transform an AsyncIterable of {Pascal} numbers into a filtered sum.",
            f"""
export async function sumAsync{Pascal}(
  stream: AsyncIterable<number>,
  minVal: number
): Promise<number> {{
  let total = 0;
  for (const val of stream) {{
    if (val >= minVal) {{
      total += val;
    }}
  }}
  return total;
}}
""",
            f"""
export async function sumAsync{Pascal}(
  stream: AsyncIterable<number>,
  minVal: number
): Promise<number> {{
  let total = 0;
  for await (const val of stream) {{
    if (val >= minVal) {{
      total += val;
    }}
  }}
  return total;
}}
""",
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ sumAsync{Pascal} }} from "./solution.js";

test("sumAsync{Pascal} sums values >= minVal", async () => {{
  async function* gen() {{ yield 2; yield 8; yield 5; yield 10; }}
  assert.equal(await sumAsync{Pascal}(gen(), 6), 18);
}});
""",
        ))

        # Family 10: advanced_types — template literal event handler map + satisfies
        tasks.append(_make_single(
            "ts_sf_f10_template_handlers", idx, "advanced_types", "TS2322",
            f"Map {Pascal} event names to `on${{Capitalize<K>}}` handlers strictly.",
            f"""
export type {Pascal}Events = "start" | "pause" | "stop";
export type {Pascal}Handlers = {{
  [K in {Pascal}Events as `on${{Capitalize<K>}}`]: (id: string) => string;
}};

export function create{Pascal}Handlers(): {Pascal}Handlers {{
  return {{
    start: (id) => `{slug}:start:${{id}}`,
    pause: (id) => `{slug}:pause:${{id}}`,
    stop: (id) => `{slug}:stop:${{id}}`,
  }};
}}
""",
            f"""
export type {Pascal}Events = "start" | "pause" | "stop";
export type {Pascal}Handlers = {{
  [K in {Pascal}Events as `on${{Capitalize<K>}}`]: (id: string) => string;
}};

export function create{Pascal}Handlers(): {Pascal}Handlers {{
  return {{
    onStart: (id) => `{slug}:start:${{id}}`,
    onPause: (id) => `{slug}:pause:${{id}}`,
    onStop: (id) => `{slug}:stop:${{id}}`,
  }};
}}
""",
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ create{Pascal}Handlers }} from "./solution.js";

test("create{Pascal}Handlers uses capitalized handler keys", () => {{
  const h = create{Pascal}Handlers();
  assert.equal(h.onStart("1"), "{slug}:start:1");
  assert.equal(h.onStop("2"), "{slug}:stop:2");
}});
""",
        ))

        # Family 11: advanced_types — as const satisfies preserving narrow literal
        tasks.append(_make_single(
            "ts_sf_f11_satisfies_literals", idx, "advanced_types", "TS2322",
            f"Keep narrow {Pascal} unit literal types with `as const satisfies`.",
            f"""
export interface {Pascal}Spec {{
  readonly unit: string;
  readonly limit: number;
}}

export const {Pascal.upper()}_SPECS: Record<string, {Pascal}Spec> = {{
  standard: {{ unit: "{unit}", limit: {seed} }},
  turbo: {{ unit: "{unit}_fast", limit: {seed * 2} }},
}};

export function standard{Pascal}Unit(): "{unit}" {{
  return {Pascal.upper()}_SPECS.standard.unit;
}}
""",
            f"""
export interface {Pascal}Spec {{
  readonly unit: string;
  readonly limit: number;
}}

export const {Pascal.upper()}_SPECS = {{
  standard: {{ unit: "{unit}", limit: {seed} }},
  turbo: {{ unit: "{unit}_fast", limit: {seed * 2} }},
}} as const satisfies Record<string, {Pascal}Spec>;

export function standard{Pascal}Unit(): "{unit}" {{
  return {Pascal.upper()}_SPECS.standard.unit;
}}
""",
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ standard{Pascal}Unit, {Pascal.upper()}_SPECS }} from "./solution.js";

test("{Pascal.upper()}_SPECS keeps narrow literal unit", () => {{
  assert.equal(standard{Pascal}Unit(), "{unit}");
  assert.equal({Pascal.upper()}_SPECS.turbo.limit, {seed * 2});
}});
""",
        ))

        # Family 12: advanced_types — Readonly deep clone & update without mutation
        tasks.append(_make_single(
            "ts_sf_f12_readonly_update", idx, "advanced_types", "TS2540",
            f"Return updated copy of deeply readonly {Pascal}Snapshot without mutating input.",
            f"""
export interface {Pascal}Snapshot {{
  readonly {loc}: string;
  readonly {metric}s: readonly number[];
}}

export function append{Pascal}Reading(snap: {Pascal}Snapshot, val: number): {Pascal}Snapshot {{
  snap.{metric}s.push(val);
  snap.{loc} = snap.{loc}.trim();
  return snap;
}}
""",
            f"""
export interface {Pascal}Snapshot {{
  readonly {loc}: string;
  readonly {metric}s: readonly number[];
}}

export function append{Pascal}Reading(snap: {Pascal}Snapshot, val: number): {Pascal}Snapshot {{
  return {{
    {loc}: snap.{loc}.trim(),
    {metric}s: [...snap.{metric}s, val],
  }};
}}
""",
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ append{Pascal}Reading }} from "./solution.js";

test("append{Pascal}Reading updates immutably", () => {{
  const orig = {{ {loc}: " bay1 ", {metric}s: [1, 2] as const }};
  const next = append{Pascal}Reading(orig, 3);
  assert.deepEqual(next, {{ {loc}: "bay1", {metric}s: [1, 2, 3] }});
  assert.deepEqual(orig.{metric}s, [1, 2]);
}});
""",
        ))

        # Family 13: advanced_types — exhaustive Record<Tier, number> + Pick/Omit
        tasks.append(_make_single(
            "ts_sf_f13_exhaustive_record", idx, "advanced_types", "TS2741",
            f"Make {Pascal}Tier quota map exhaustive and strip internal secret key.",
            f"""
export type {Pascal}Tier = "free" | "pro" | "enterprise";

export const {Pascal.upper()}_QUOTAS: Record<{Pascal}Tier, number> = {{
  free: 10,
  pro: 100,
}};

export interface {Pascal}Account {{
  id: string;
  tier: {Pascal}Tier;
  secretKey: string;
}}

export function public{Pascal}Quota(acc: {Pascal}Account): Omit<{Pascal}Account, "secretKey"> & {{ quota: number }} {{
  return {{
    id: acc.id,
    tier: acc.tier,
    secretKey: "",
    quota: {Pascal.upper()}_QUOTAS[acc.tier],
  }};
}}
""",
            f"""
export type {Pascal}Tier = "free" | "pro" | "enterprise";

export const {Pascal.upper()}_QUOTAS: Record<{Pascal}Tier, number> = {{
  free: 10,
  pro: 100,
  enterprise: 1000,
}};

export interface {Pascal}Account {{
  id: string;
  tier: {Pascal}Tier;
  secretKey: string;
}}

export function public{Pascal}Quota(acc: {Pascal}Account): Omit<{Pascal}Account, "secretKey"> & {{ quota: number }} {{
  return {{
    id: acc.id,
    tier: acc.tier,
    quota: {Pascal.upper()}_QUOTAS[acc.tier],
  }};
}}
""",
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ public{Pascal}Quota }} from "./solution.js";

test("public{Pascal}Quota strips secretKey and resolves quota", () => {{
  const out = public{Pascal}Quota({{ id: "a1", tier: "enterprise", secretKey: "s" }});
  assert.equal(out.quota, 1000);
  assert.equal("secretKey" in out, false);
}});
""",
        ))

        # Family 14: discriminated_unions — 4-variant state machine + assertNever
        tasks.append(_make_single(
            "ts_sf_f14_fsm_transition", idx, "discriminated_unions", "TS2366",
            f"Handle all 4 {Pascal}Job states exhaustively without missing returns.",
            f"""
export type {Pascal}Job =
  | {{ stage: "pending"; {loc}: string }}
  | {{ stage: "running"; {loc}: string; progress: number }}
  | {{ stage: "completed"; {metric}: number }}
  | {{ stage: "aborted"; reason: string }};

export function describe{Pascal}Job(job: {Pascal}Job): string {{
  switch (job.stage) {{
    case "pending":
      return `pending@${{job.{loc}}}`;
    case "running":
      return `running@${{job.{loc}}}:${{job.progress}}%`;
    case "completed":
      return `done:${{job.{metric}}}`;
  }}
}}
""",
            f"""
export type {Pascal}Job =
  | {{ stage: "pending"; {loc}: string }}
  | {{ stage: "running"; {loc}: string; progress: number }}
  | {{ stage: "completed"; {metric}: number }}
  | {{ stage: "aborted"; reason: string }};

function assertNever(x: never): never {{
  throw new Error(`Unexpected state: ${{JSON.stringify(x)}}`);
}}

export function describe{Pascal}Job(job: {Pascal}Job): string {{
  switch (job.stage) {{
    case "pending":
      return `pending@${{job.{loc}}}`;
    case "running":
      return `running@${{job.{loc}}}:${{job.progress}}%`;
    case "completed":
      return `done:${{job.{metric}}}`;
    case "aborted":
      return `aborted:${{job.reason}}`;
    default:
      return assertNever(job);
  }}
}}
""",
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ describe{Pascal}Job }} from "./solution.js";

test("describe{Pascal}Job handles all 4 stages", () => {{
  assert.equal(describe{Pascal}Job({{ stage: "pending", {loc}: "n1" }}), "pending@n1");
  assert.equal(describe{Pascal}Job({{ stage: "completed", {metric}: {seed} }}), "done:{seed}");
  assert.equal(describe{Pascal}Job({{ stage: "aborted", reason: "timeout" }}), "aborted:timeout");
}});
""",
        ))

        # Family 15: discriminated_unions — tagged telemetry packet reducer
        tasks.append(_make_single(
            "ts_sf_f15_packet_reducer", idx, "discriminated_unions", "TS2339",
            f"Aggregate {Pascal}Packet union variants into typed totals.",
            f"""
export type {Pascal}Packet =
  | {{ type: "sample"; {metric}: number }}
  | {{ type: "calibrate"; offset: number }}
  | {{ type: "heartbeat" }};

export function fold{Pascal}Packets(packets: readonly {Pascal}Packet[]): {{ total: number; beats: number }} {{
  let total = 0;
  let beats = 0;
  for (const p of packets) {{
    switch (p.type) {{
      case "sample":
        total += p.{metric};
        break;
      case "calibrate":
        total += p.{metric};
        break;
      case "heartbeat":
        beats += 1;
        break;
    }}
  }}
  return {{ total, beats }};
}}
""",
            f"""
export type {Pascal}Packet =
  | {{ type: "sample"; {metric}: number }}
  | {{ type: "calibrate"; offset: number }}
  | {{ type: "heartbeat" }};

export function fold{Pascal}Packets(packets: readonly {Pascal}Packet[]): {{ total: number; beats: number }} {{
  let total = 0;
  let beats = 0;
  for (const p of packets) {{
    switch (p.type) {{
      case "sample":
        total += p.{metric};
        break;
      case "calibrate":
        total += p.offset;
        break;
      case "heartbeat":
        beats += 1;
        break;
    }}
  }}
  return {{ total, beats }};
}}
""",
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ fold{Pascal}Packets }} from "./solution.js";

test("fold{Pascal}Packets aggregates samples, calibrations, and heartbeats", () => {{
  assert.deepEqual(
    fold{Pascal}Packets([
      {{ type: "sample", {metric}: 10 }},
      {{ type: "heartbeat" }},
      {{ type: "calibrate", offset: -2 }},
    ]),
    {{ total: 8, beats: 1 }}
  );
}});
""",
        ))

        # Family 16: generics — typed lens get/set with K extends keyof T
        tasks.append(_make_single(
            "ts_sf_f16_generic_lens", idx, "generics", "TS2536",
            f"Implement immutable property lens updateField<T, K extends keyof T> for {Pascal}.",
            f"""
export function update{Pascal}Field<T extends object, K>(obj: T, key: K, next: T[K]): T {{
  return {{ ...obj, [key]: next }};
}}
""",
            f"""
export function update{Pascal}Field<T extends object, K extends keyof T>(obj: T, key: K, next: T[K]): T {{
  return {{ ...obj, [key]: next }};
}}
""",
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ update{Pascal}Field }} from "./solution.js";

test("update{Pascal}Field updates typed key immutably", () => {{
  const orig = {{ {loc}: "a", {metric}: {seed} }};
  const next = update{Pascal}Field(orig, "{metric}", {seed + 10});
  assert.deepEqual(next, {{ {loc}: "a", {metric}: {seed + 10} }});
  assert.equal(orig.{metric}, {seed});
}});
""",
        ))

        # Family 17: generics — generic ring buffer with strict undefined handling
        tasks.append(_make_single(
            "ts_sf_f17_ring_buffer", idx, "generics", "TS2322",
            f"Implement generic {Pascal}Ring<T> preserving strict return types.",
            f"""
export class {Pascal}Ring<T> {{
  private data: T[] = [];
  constructor(private readonly capacity: number) {{}}

  push(item: T): void {{
    if (this.data.length >= this.capacity) {{
      this.data.shift();
    }}
    this.data.push(item);
  }}

  latest(): T {{
    return this.data[this.data.length - 1];
  }}

  snapshot(): readonly T[] {{
    return [...this.data];
  }}
}}
""",
            f"""
export class {Pascal}Ring<T> {{
  private data: T[] = [];
  constructor(private readonly capacity: number) {{}}

  push(item: T): void {{
    if (this.capacity <= 0) return;
    if (this.data.length >= this.capacity) {{
      this.data.shift();
    }}
    this.data.push(item);
  }}

  latest(): T | undefined {{
    return this.data[this.data.length - 1];
  }}

  snapshot(): readonly T[] {{
    return [...this.data];
  }}
}}
""",
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ {Pascal}Ring }} from "./solution.js";

test("{Pascal}Ring keeps last N items", () => {{
  const r = new {Pascal}Ring<number>(2);
  assert.equal(r.latest(), undefined);
  r.push(1);
  r.push(2);
  r.push(3);
  assert.equal(r.latest(), 3);
  assert.deepEqual(r.snapshot(), [2, 3]);
}});
""",
        ))

        # Family 18: generics — typed mapEntries / invertMap
        tasks.append(_make_single(
            "ts_sf_f18_generic_invert", idx, "generics", "TS2345",
            f"Invert a ReadonlyMap<K, V> into Map<V, K[]> for {Pascal} lookup.",
            f"""
export function invert{Pascal}Map<K, V>(src: ReadonlyMap<K, V>): Map<V, K[]> {{
  const out = new Map<V, K[]>();
  for (const [k, v] of src.entries()) {{
    if (!out.has(v)) {{
      out.set(v, []);
    }}
    out.get(v).push(k);
  }}
  return out;
}}
""",
            f"""
export function invert{Pascal}Map<K, V>(src: ReadonlyMap<K, V>): Map<V, K[]> {{
  const out = new Map<V, K[]>();
  for (const [k, v] of src.entries()) {{
    let bucket = out.get(v);
    if (bucket === undefined) {{
      bucket = [];
      out.set(v, bucket);
    }}
    bucket.push(k);
  }}
  return out;
}}
""",
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ invert{Pascal}Map }} from "./solution.js";

test("invert{Pascal}Map groups keys by value", () => {{
  const m = new Map<string, number>([["a", 1], ["b", 2], ["c", 1]]);
  const inv = invert{Pascal}Map(m);
  assert.deepEqual(inv.get(1), ["a", "c"]);
  assert.deepEqual(inv.get(2), ["b"]);
}});
""",
        ))

        # Family 19: guards_overloads — runtime JSON validator + asserts guard
        tasks.append(_make_single(
            "ts_sf_f19_json_validator", idx, "guards_overloads", "TS2775",
            f"Fix arrow assertion function TS2775 and unknown object validation for {Pascal}Payload.",
            f"""
export interface {Pascal}Payload {{
  {loc}: string;
  {metric}: number;
}}

export const assert{Pascal}Payload = (x: unknown): asserts x is {Pascal}Payload => {{
  if (typeof x !== "object" || x === null) {{
    throw new Error("expected object");
  }}
  if (typeof x.{loc} !== "string" || typeof x.{metric} !== "number") {{
    throw new Error("invalid {slug} payload");
  }}
}};

export function parse{Pascal}Label(raw: unknown): string {{
  assert{Pascal}Payload(raw);
  return `${{raw.{loc}}}:${{raw.{metric}}}`;
}}
""",
            f"""
export interface {Pascal}Payload {{
  {loc}: string;
  {metric}: number;
}}

export function assert{Pascal}Payload(x: unknown): asserts x is {Pascal}Payload {{
  if (typeof x !== "object" || x === null) {{
    throw new Error("expected object");
  }}
  const rec = x as Record<string, unknown>;
  if (typeof rec.{loc} !== "string" || typeof rec.{metric} !== "number") {{
    throw new Error("invalid {slug} payload");
  }}
}}

export function parse{Pascal}Label(raw: unknown): string {{
  assert{Pascal}Payload(raw);
  return `${{raw.{loc}}}:${{raw.{metric}}}`;
}}
""",
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ parse{Pascal}Label }} from "./solution.js";

test("parse{Pascal}Label validates unknown payload", () => {{
  assert.equal(parse{Pascal}Label({{ {loc}: "east", {metric}: {seed} }}), "east:{seed}");
  assert.throws(() => parse{Pascal}Label({{ {loc}: "east", {metric}: "bad" }}), /invalid/);
}});
""",
        ))

        # Family 20: guards_overloads — overloaded scalar/array formatter
        tasks.append(_make_single(
            "ts_sf_f20_overloaded_scale", idx, "guards_overloads", "TS2322",
            f"Fix overloaded scale{Pascal} returning number for number and number[] for array.",
            f"""
export function scale{Pascal}(input: number, factor: number): number;
export function scale{Pascal}(input: readonly number[], factor: number): number[];
export function scale{Pascal}(input: number | readonly number[], factor: number): number {{
  if (typeof input === "number") {{
    return input * factor;
  }}
  return input.map((v) => v * factor);
}}
""",
            f"""
export function scale{Pascal}(input: number, factor: number): number;
export function scale{Pascal}(input: readonly number[], factor: number): number[];
export function scale{Pascal}(input: number | readonly number[], factor: number): number | number[] {{
  if (typeof input === "number") {{
    return input * factor;
  }}
  return input.map((v) => v * factor);
}}
""",
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ scale{Pascal} }} from "./solution.js";

test("scale{Pascal} handles scalar and array inputs", () => {{
  const single: number = scale{Pascal}(4, 3);
  const many: number[] = scale{Pascal}([1, 2, 3], 5);
  assert.equal(single, 12);
  assert.deepEqual(many, [5, 10, 15]);
}});
""",
        ))

        # Family 21: nullability — sparse 2D column slice sum under noUncheckedIndexedAccess
        tasks.append(_make_single(
            "ts_sf_f21_column_slice", idx, "nullability", "TS2532",
            f"Sum column `col` across a jagged {Pascal} 2D matrix safely.",
            f"""
export function sum{Pascal}Column(rows: readonly (readonly number[])[], col: number): number {{
  let sum = 0;
  for (let r = 0; r < rows.length; r++) {{
    if (col < rows[r].length) {{
      sum += rows[r][col];
    }}
  }}
  return sum;
}}
""",
            f"""
export function sum{Pascal}Column(rows: readonly (readonly number[])[], col: number): number {{
  let sum = 0;
  for (const row of rows) {{
    const val = row[col];
    if (val !== undefined) {{
      sum += val;
    }}
  }}
  return sum;
}}
""",
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ sum{Pascal}Column }} from "./solution.js";

test("sum{Pascal}Column handles jagged rows safely", () => {{
  assert.equal(sum{Pascal}Column([[1, 2], [3], [4, 5, 6]], 1), 7);
  assert.equal(sum{Pascal}Column([], 0), 0);
}});
""",
        ))

        # Family 22: async_errors — async lease lock with AbortSignal & finally cleanup
        tasks.append(_make_single(
            "ts_sf_f22_async_lease", idx, "async_errors", "TS18048",
            f"Run an async {Pascal} critical section honoring optional AbortSignal.",
            f"""
export async function with{Pascal}Lease<T>(
  state: {{ locked: boolean }},
  task: () => Promise<T>,
  signal?: AbortSignal
): Promise<T> {{
  if (signal.aborted) {{
    throw new Error("{slug}_aborted");
  }}
  if (state.locked) {{
    throw new Error("{slug}_locked");
  }}
  state.locked = true;
  try {{
    return await task();
  }} finally {{
    state.locked = false;
  }}
}}
""",
            f"""
export async function with{Pascal}Lease<T>(
  state: {{ locked: boolean }},
  task: () => Promise<T>,
  signal?: AbortSignal
): Promise<T> {{
  if (signal?.aborted) {{
    throw new Error("{slug}_aborted");
  }}
  if (state.locked) {{
    throw new Error("{slug}_locked");
  }}
  state.locked = true;
  try {{
    return await task();
  }} finally {{
    state.locked = false;
  }}
}}
""",
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ with{Pascal}Lease }} from "./solution.js";

test("with{Pascal}Lease releases lock on completion and respects AbortSignal", async () => {{
  const st = {{ locked: false }};
  assert.equal(await with{Pascal}Lease(st, async () => {seed}), {seed});
  assert.equal(st.locked, false);
  const ac = new AbortController();
  ac.abort();
  await assert.rejects(() => with{Pascal}Lease(st, async () => 1, ac.signal), /{slug}_aborted/);
}});
""",
        ))

        # Family 23: advanced_types — Partial override into Required defaults preserving 0/false
        tasks.append(_make_single(
            "ts_sf_f23_partial_defaults", idx, "advanced_types", "TS2322",
            f"Merge Partial<{Pascal}Options> into Required<{Pascal}Options> preserving falsy zero/false.",
            f"""
export interface {Pascal}Options {{
  max{Pascal}?: number;
  strictMode?: boolean;
  {loc}Tag?: string;
}}

export function build{Pascal}Options(overrides?: Partial<{Pascal}Options>): Required<{Pascal}Options> {{
  return {{
    max{Pascal}: overrides?.max{Pascal},
    strictMode: overrides?.strictMode,
    {loc}Tag: overrides?.{loc}Tag,
  }};
}}
""",
            f"""
export interface {Pascal}Options {{
  max{Pascal}?: number;
  strictMode?: boolean;
  {loc}Tag?: string;
}}

export function build{Pascal}Options(overrides?: Partial<{Pascal}Options>): Required<{Pascal}Options> {{
  return {{
    max{Pascal}: overrides?.max{Pascal} ?? {seed},
    strictMode: overrides?.strictMode ?? true,
    {loc}Tag: overrides?.{loc}Tag ?? "{loc}",
  }};
}}
""",
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ build{Pascal}Options }} from "./solution.js";

test("build{Pascal}Options preserves 0, false, and empty string", () => {{
  assert.deepEqual(build{Pascal}Options(), {{ max{Pascal}: {seed}, strictMode: true, {loc}Tag: "{loc}" }});
  assert.deepEqual(
    build{Pascal}Options({{ max{Pascal}: 0, strictMode: false, {loc}Tag: "" }}),
    {{ max{Pascal}: 0, strictMode: false, {loc}Tag: "" }}
  );
}});
""",
        ))

        # Family 24: generics — generic typed Map transform preserving key/value types
        tasks.append(_make_single(
            "ts_sf_f24_generic_map_filter", idx, "generics", "TS2322",
            f"Filter entries of ReadonlyMap<K, V> into a new Map<K, U> for {Pascal}.",
            f"""
export function filterMap{Pascal}<K, V, U>(
  src: ReadonlyMap<K, V>,
  pred: (v: V, k: K) => boolean,
  mapper: (v: V, k: K) => U
): Map<K, U> {{
  const out = new Map<K, V>();
  for (const [k, v] of src.entries()) {{
    if (pred(v, k)) {{
      out.set(k, mapper(v, k));
    }}
  }}
  return out;
}}
""",
            f"""
export function filterMap{Pascal}<K, V, U>(
  src: ReadonlyMap<K, V>,
  pred: (v: V, k: K) => boolean,
  mapper: (v: V, k: K) => U
): Map<K, U> {{
  const out = new Map<K, U>();
  for (const [k, v] of src.entries()) {{
    if (pred(v, k)) {{
      out.set(k, mapper(v, k));
    }}
  }}
  return out;
}}
""",
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ filterMap{Pascal} }} from "./solution.js";

test("filterMap{Pascal} filters and maps values cleanly", () => {{
  const m = new Map<string, number>([["a", 2], ["b", 10], ["c", 5]]);
  const out = filterMap{Pascal}(m, (v) => v >= 5, (v, k) => `${{k}}:${{v}}`);
  assert.equal(out.size, 2);
  assert.equal(out.get("b"), "b:10");
  assert.equal(out.get("c"), "c:5");
}});
""",
        ))

    return tasks


def build_multifile_candidates() -> list[dict[str, Any]]:
    """10 parametric multi-file families x 16 themes = 160 disjoint 2-3 file TS projects."""
    tasks: list[dict[str, Any]] = []

    for idx, (slug, Pascal, metric, unit, loc, org, seed) in enumerate(THEMES):
        def _mf(fam: str, cat: str, code: str, desc: str, broken: dict[str, str], ref: dict[str, str], test_code: str) -> dict[str, Any]:
            return {
                "task_id": f"{fam}_t{idx:02d}",
                "family_id": fam,
                "category": cat,
                "error_code": code,
                "description": desc,
                "broken_files": {k: v.strip() + "\n" for k, v in broken.items()},
                "reference_files": {k: v.strip() + "\n" for k, v in ref.items()},
                "test_code": test_code.strip() + "\n",
                "source": "parametric_train_ts_multifile_v1",
                "license": "Apache-2.0",
            }

        # MF Family 1: cross-file strict nullability + optional telemetry field
        tasks.append(_mf(
            "ts_mf_f01_telemetry_avg", "strict_null_crossfile", "TS2532",
            f"Fix unchecked array/optional access across {slug}_types.ts and {slug}_calc.ts.",
            {
                f"src/{slug}_types.ts": f"""
export interface {Pascal}Sample {{
  readonly {loc}: string;
  readonly {metric}?: number;
}}
""",
                f"src/{slug}_calc.ts": f"""
import type {{ {Pascal}Sample }} from "./{slug}_types.js";

export function firstAndMax{Pascal}(samples: readonly {Pascal}Sample[]): {{ firstLoc: string; maxVal: number }} {{
  if (samples.length === 0) return {{ firstLoc: "none", maxVal: 0 }};
  let maxVal = 0;
  for (const s of samples) {{
    if (s.{metric} > maxVal) maxVal = s.{metric};
  }}
  return {{ firstLoc: samples[0].{loc}, maxVal }};
}}
""",
            },
            {
                f"src/{slug}_types.ts": f"""
export interface {Pascal}Sample {{
  readonly {loc}: string;
  readonly {metric}?: number;
}}
""",
                f"src/{slug}_calc.ts": f"""
import type {{ {Pascal}Sample }} from "./{slug}_types.js";

export function firstAndMax{Pascal}(samples: readonly {Pascal}Sample[]): {{ firstLoc: string; maxVal: number }} {{
  const first = samples[0];
  if (first === undefined) return {{ firstLoc: "none", maxVal: 0 }};
  let maxVal = 0;
  for (const s of samples) {{
    const val = s.{metric};
    if (val !== undefined && val > maxVal) maxVal = val;
  }}
  return {{ firstLoc: first.{loc}, maxVal }};
}}
""",
            },
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ firstAndMax{Pascal} }} from "./{slug}_calc.js";

test("firstAndMax{Pascal} handles optional metrics", () => {{
  assert.deepEqual(firstAndMax{Pascal}([]), {{ firstLoc: "none", maxVal: 0 }});
  assert.deepEqual(
    firstAndMax{Pascal}([{{ {loc}: "z1" }}, {{ {loc}: "z2", {metric}: {seed} }}]),
    {{ firstLoc: "z1", maxVal: {seed} }}
  );
}});
""",
        ))

        # MF Family 2: 3-file discriminated union propagation across alerts/router/format
        tasks.append(_mf(
            "ts_mf_f02_alert_union", "union_propagation", "TS2366",
            f"Propagate 3-variant {Pascal}Alert union across alerts.ts, triage.ts, and summary.ts.",
            {
                f"src/{slug}_alerts.ts": f"""
export type {Pascal}Alert =
  | {{ severity: "ok"; {metric}: number }}
  | {{ severity: "warn"; {loc}: string; {metric}: number }}
  | {{ severity: "crit"; {loc}: string; code: number }};
""",
                f"src/{slug}_triage.ts": f"""
import type {{ {Pascal}Alert }} from "./{slug}_alerts.js";

export function alertPriority(a: {Pascal}Alert): number {{
  switch (a.severity) {{
    case "ok":
      return 0;
    case "warn":
      return 1;
  }}
}}
""",
                f"src/{slug}_summary.ts": f"""
import type {{ {Pascal}Alert }} from "./{slug}_alerts.js";
import {{ alertPriority }} from "./{slug}_triage.js";

export function format{Pascal}Alert(a: {Pascal}Alert): string {{
  const p = alertPriority(a);
  if (a.severity === "ok") return `P${{p}}:${{a.{metric}}}`;
  if (a.severity === "warn") return `P${{p}}:${{a.{loc}}}:${{a.{metric}}}`;
  return `P${{p}}:${{a.{loc}}}:${{a.{metric}}}`;
}}
""",
            },
            {
                f"src/{slug}_alerts.ts": f"""
export type {Pascal}Alert =
  | {{ severity: "ok"; {metric}: number }}
  | {{ severity: "warn"; {loc}: string; {metric}: number }}
  | {{ severity: "crit"; {loc}: string; code: number }};
""",
                f"src/{slug}_triage.ts": f"""
import type {{ {Pascal}Alert }} from "./{slug}_alerts.js";

export function alertPriority(a: {Pascal}Alert): number {{
  switch (a.severity) {{
    case "ok":
      return 0;
    case "warn":
      return 1;
    case "crit":
      return 2;
  }}
}}
""",
                f"src/{slug}_summary.ts": f"""
import type {{ {Pascal}Alert }} from "./{slug}_alerts.js";
import {{ alertPriority }} from "./{slug}_triage.js";

export function format{Pascal}Alert(a: {Pascal}Alert): string {{
  const p = alertPriority(a);
  if (a.severity === "ok") return `P${{p}}:${{a.{metric}}}`;
  if (a.severity === "warn") return `P${{p}}:${{a.{loc}}}:${{a.{metric}}}`;
  return `P${{p}}:${{a.{loc}}}:${{a.code}}`;
}}
""",
            },
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ format{Pascal}Alert }} from "./{slug}_summary.js";

test("format{Pascal}Alert formats all alert severities", () => {{
  assert.equal(format{Pascal}Alert({{ severity: "ok", {metric}: 5 }}), "P0:5");
  assert.equal(format{Pascal}Alert({{ severity: "warn", {loc}: "a", {metric}: 9 }}), "P1:a:9");
  assert.equal(format{Pascal}Alert({{ severity: "crit", {loc}: "b", code: 99 }}), "P2:b:99");
}});
""",
        ))

        # MF Family 3: generic repository + interface drift across iface/impl
        tasks.append(_mf(
            "ts_mf_f03_generic_sink", "generic_pipeline", "TS2420",
            f"Align {Pascal}Sink<T> interface and Buffered{Pascal}Sink implementation.",
            {
                f"src/{slug}_iface.ts": f"""
export interface {Pascal}Sink<T> {{
  write(item: T): void;
  flush(): T[];
  size(): number;
}}
""",
                f"src/{slug}_sink.ts": f"""
import type {{ {Pascal}Sink }} from "./{slug}_iface.js";

export class Buffered{Pascal}Sink<T> implements {Pascal}Sink<T> {{
  private buf: T[] = [];
  write(item: T): void {{ this.buf.push(item); }}
  flush(): T {{
    const out = this.buf;
    this.buf = [];
    return out;
  }}
}}
""",
            },
            {
                f"src/{slug}_iface.ts": f"""
export interface {Pascal}Sink<T> {{
  write(item: T): void;
  flush(): T[];
  size(): number;
}}
""",
                f"src/{slug}_sink.ts": f"""
import type {{ {Pascal}Sink }} from "./{slug}_iface.js";

export class Buffered{Pascal}Sink<T> implements {Pascal}Sink<T> {{
  private buf: T[] = [];
  write(item: T): void {{ this.buf.push(item); }}
  flush(): T[] {{
    const out = this.buf;
    this.buf = [];
    return out;
  }}
  size(): number {{
    return this.buf.length;
  }}
}}
""",
            },
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ Buffered{Pascal}Sink }} from "./{slug}_sink.js";

test("Buffered{Pascal}Sink buffers and flushes", () => {{
  const s = new Buffered{Pascal}Sink<number>();
  s.write(1);
  s.write(2);
  assert.equal(s.size(), 2);
  assert.deepEqual(s.flush(), [1, 2]);
  assert.equal(s.size(), 0);
}});
""",
        ))

        # MF Family 4: async boundary + unknown catch across rpc/runner
        tasks.append(_mf(
            "ts_mf_f04_async_rpc", "async_boundary", "TS18046",
            f"Fix unknown catch and missing await across {slug}_rpc.ts and {slug}_runner.ts.",
            {
                f"src/{slug}_rpc.ts": f"""
export async function fetch{Pascal}Value(key: string): Promise<number> {{
  if (key === "bad") throw new Error("{slug}_bad_key");
  return key.length + {seed};
}}
""",
                f"src/{slug}_runner.ts": f"""
import {{ fetch{Pascal}Value }} from "./{slug}_rpc.js";

export async function safeFetch{Pascal}(key: string): Promise<{{ ok: true; val: number }} | {{ ok: false; msg: string }}> {{
  try {{
    const val: number = fetch{Pascal}Value(key);
    return {{ ok: true, val }};
  }} catch (err) {{
    return {{ ok: false, msg: err.message }};
  }}
}}
""",
            },
            {
                f"src/{slug}_rpc.ts": f"""
export async function fetch{Pascal}Value(key: string): Promise<number> {{
  if (key === "bad") throw new Error("{slug}_bad_key");
  return key.length + {seed};
}}
""",
                f"src/{slug}_runner.ts": f"""
import {{ fetch{Pascal}Value }} from "./{slug}_rpc.js";

export async function safeFetch{Pascal}(key: string): Promise<{{ ok: true; val: number }} | {{ ok: false; msg: string }}> {{
  try {{
    const val = await fetch{Pascal}Value(key);
    return {{ ok: true, val }};
  }} catch (err: unknown) {{
    const msg = err instanceof Error ? err.message : String(err);
    return {{ ok: false, msg }};
  }}
}}
""",
            },
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ safeFetch{Pascal} }} from "./{slug}_runner.js";

test("safeFetch{Pascal} awaits and catches cleanly", async () => {{
  assert.deepEqual(await safeFetch{Pascal}("ab"), {{ ok: true, val: {seed + 2} }});
  assert.deepEqual(await safeFetch{Pascal}("bad"), {{ ok: false, msg: "{slug}_bad_key" }});
}});
""",
        ))

        # MF Family 5: branded IDs + immutable record across domain/builder
        tasks.append(_mf(
            "ts_mf_f05_branded_immutable", "branded_readonly", "TS2345",
            f"Fix branded {Pascal}Id/OrgId order and readonly copy across domain.ts and ops.ts.",
            {
                f"src/{slug}_domain.ts": f"""
declare const {slug}Sym: unique symbol;
declare const {org}Sym: unique symbol;
export type {Pascal}Id = string & {{ readonly [{slug}Sym]: true }};
export type {org.capitalize()}Id = string & {{ readonly [{org}Sym]: true }};
export const as{Pascal}Id = (s: string): {Pascal}Id => s as {Pascal}Id;
export const as{org.capitalize()}Id = (s: string): {org.capitalize()}Id => s as {org.capitalize()}Id;
export interface {Pascal}Link {{
  readonly item: {Pascal}Id;
  readonly owner: {org.capitalize()}Id;
  readonly active: boolean;
}}
""",
                f"src/{slug}_ops.ts": f"""
import {{ as{Pascal}Id, as{org.capitalize()}Id, type {Pascal}Link }} from "./{slug}_domain.js";

export function create{Pascal}Link(rawItem: string, rawOwner: string): {Pascal}Link {{
  return {{
    item: as{org.capitalize()}Id(rawItem),
    owner: as{Pascal}Id(rawOwner),
    active: true,
  }};
}}

export function deactivate{Pascal}(link: {Pascal}Link): {Pascal}Link {{
  link.active = false;
  return link;
}}
""",
            },
            {
                f"src/{slug}_domain.ts": f"""
declare const {slug}Sym: unique symbol;
declare const {org}Sym: unique symbol;
export type {Pascal}Id = string & {{ readonly [{slug}Sym]: true }};
export type {org.capitalize()}Id = string & {{ readonly [{org}Sym]: true }};
export const as{Pascal}Id = (s: string): {Pascal}Id => s as {Pascal}Id;
export const as{org.capitalize()}Id = (s: string): {org.capitalize()}Id => s as {org.capitalize()}Id;
export interface {Pascal}Link {{
  readonly item: {Pascal}Id;
  readonly owner: {org.capitalize()}Id;
  readonly active: boolean;
}}
""",
                f"src/{slug}_ops.ts": f"""
import {{ as{Pascal}Id, as{org.capitalize()}Id, type {Pascal}Link }} from "./{slug}_domain.js";

export function create{Pascal}Link(rawItem: string, rawOwner: string): {Pascal}Link {{
  return {{
    item: as{Pascal}Id(rawItem),
    owner: as{org.capitalize()}Id(rawOwner),
    active: true,
  }};
}}

export function deactivate{Pascal}(link: {Pascal}Link): {Pascal}Link {{
  return {{ ...link, active: false }};
}}
""",
            },
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ create{Pascal}Link, deactivate{Pascal} }} from "./{slug}_ops.js";

test("{Pascal}Link branding and immutable deactivate", () => {{
  const l = create{Pascal}Link("i1", "o1");
  const off = deactivate{Pascal}(l);
  assert.equal(l.active, true);
  assert.equal(off.active, false);
  assert.equal(off.item, "i1");
}});
""",
        ))

        # MF Family 6: template-literal keys + exhaustive Record across schema/client
        tasks.append(_mf(
            "ts_mf_f06_template_route", "branded_readonly", "TS2741",
            f"Ensure exhaustive {Pascal}Region map and template-literal key across schema.ts and client.ts.",
            {
                f"src/{slug}_schema.ts": f"""
export type {Pascal}Region = "us" | "eu" | "ap";
export type {Pascal}Key = `${{{Pascal}Region}}:{slug}:${{string}}`;
""",
                f"src/{slug}_client.ts": f"""
import type {{ {Pascal}Key, {Pascal}Region }} from "./{slug}_schema.js";

export const {Pascal.upper()}_PREFIX: Record<{Pascal}Region, string> = {{
  us: "north",
  eu: "west",
}};

export function build{Pascal}Key(region: {Pascal}Region, name: string): {Pascal}Key {{
  return `${{region}}/${{name}}`;
}}
""",
            },
            {
                f"src/{slug}_schema.ts": f"""
export type {Pascal}Region = "us" | "eu" | "ap";
export type {Pascal}Key = `${{{Pascal}Region}}:{slug}:${{string}}`;
""",
                f"src/{slug}_client.ts": f"""
import type {{ {Pascal}Key, {Pascal}Region }} from "./{slug}_schema.js";

export const {Pascal.upper()}_PREFIX: Record<{Pascal}Region, string> = {{
  us: "north",
  eu: "west",
  ap: "east",
}};

export function build{Pascal}Key(region: {Pascal}Region, name: string): {Pascal}Key {{
  return `${{region}}:{slug}:${{{Pascal.upper()}_PREFIX[region]}}_${{name}}`;
}}
""",
            },
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ build{Pascal}Key }} from "./{slug}_client.js";

test("build{Pascal}Key formats template-literal key", () => {{
  assert.equal(build{Pascal}Key("ap", "node1"), "ap:{slug}:east_node1");
}});
""",
        ))

        # MF Family 7: unknown payload guard across validator.ts and ingest.ts
        tasks.append(_mf(
            "ts_mf_f07_unknown_ingest", "interface_drift", "TS2339",
            f"Validate unknown records cleanly across {slug}_guard.ts and {slug}_ingest.ts.",
            {
                f"src/{slug}_guard.ts": f"""
export interface {Pascal}Record {{
  readonly {loc}: string;
  readonly {metric}: number;
}}
export function is{Pascal}Record(x: unknown): boolean {{
  if (typeof x !== "object" || x === null) return false;
  return typeof x.{loc} === "string" && typeof x.{metric} === "number";
}}
""",
                f"src/{slug}_ingest.ts": f"""
import {{ is{Pascal}Record, type {Pascal}Record }} from "./{slug}_guard.js";

export function ingest{Pascal}(items: readonly unknown[]): {Pascal}Record[] {{
  return items.filter(is{Pascal}Record);
}}
""",
            },
            {
                f"src/{slug}_guard.ts": f"""
export interface {Pascal}Record {{
  readonly {loc}: string;
  readonly {metric}: number;
}}
export function is{Pascal}Record(x: unknown): x is {Pascal}Record {{
  if (typeof x !== "object" || x === null) return false;
  const rec = x as Record<string, unknown>;
  return typeof rec.{loc} === "string" && typeof rec.{metric} === "number";
}}
""",
                f"src/{slug}_ingest.ts": f"""
import {{ is{Pascal}Record, type {Pascal}Record }} from "./{slug}_guard.js";

export function ingest{Pascal}(items: readonly unknown[]): {Pascal}Record[] {{
  return items.filter(is{Pascal}Record);
}}
""",
            },
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ ingest{Pascal} }} from "./{slug}_ingest.js";

test("ingest{Pascal} keeps only valid records", () => {{
  assert.deepEqual(
    ingest{Pascal}([null, {{ {loc}: "r1", {metric}: {seed} }}, {{ {loc}: "r2", {metric}: "bad" }}]),
    [{{ {loc}: "r1", {metric}: {seed} }}]
  );
}});
""",
        ))

        # MF Family 8: 3-file generic mapper + reducer pipeline
        tasks.append(_mf(
            "ts_mf_f08_generic_agg", "generic_pipeline", "TS2322",
            f"Fix generic selector & aggregator types across model.ts, group.ts, and report.ts.",
            {
                f"src/{slug}_model.ts": f"""
export interface {Pascal}Item {{
  readonly {org}: string;
  readonly {metric}: number;
}}
""",
                f"src/{slug}_group.ts": f"""
export function bucketBy<T>(items: readonly T[], keyFn: (x: T) => string): Record<string, T[]> {{
  const map: Record<string, T[]> = {{}};
  for (const item of items) {{
    const k = keyFn(item);
    if (!(k in map)) map[k] = [];
    map[k].push(item);
  }}
  return map;
}}
""",
                f"src/{slug}_report.ts": f"""
import {{ bucketBy }} from "./{slug}_group.js";
import type {{ {Pascal}Item }} from "./{slug}_model.js";

export function totalsBy{org.capitalize()}(items: readonly {Pascal}Item[]): Record<string, number> {{
  const grouped = bucketBy(items, (x) => x.{org});
  const out: Record<string, number> = {{}};
  for (const [k, list] of Object.entries(grouped)) {{
    out[k] = list.reduce((acc, it) => acc + it.{metric}, 0);
  }}
  return out;
}}
""",
            },
            {
                f"src/{slug}_model.ts": f"""
export interface {Pascal}Item {{
  readonly {org}: string;
  readonly {metric}: number;
}}
""",
                f"src/{slug}_group.ts": f"""
export function bucketBy<T>(items: readonly T[], keyFn: (x: T) => string): Record<string, T[]> {{
  const map: Record<string, T[]> = {{}};
  for (const item of items) {{
    const k = keyFn(item);
    let bucket = map[k];
    if (bucket === undefined) {{
      bucket = [];
      map[k] = bucket;
    }}
    bucket.push(item);
  }}
  return map;
}}
""",
                f"src/{slug}_report.ts": f"""
import {{ bucketBy }} from "./{slug}_group.js";
import type {{ {Pascal}Item }} from "./{slug}_model.js";

export function totalsBy{org.capitalize()}(items: readonly {Pascal}Item[]): Record<string, number> {{
  const grouped = bucketBy(items, (x) => x.{org});
  const out: Record<string, number> = {{}};
  for (const [k, list] of Object.entries(grouped)) {{
    out[k] = list.reduce((acc, it) => acc + it.{metric}, 0);
  }}
  return out;
}}
""",
            },
            f"""
import test from "node:test";
import assert from "node:assert/strict";
import {{ totalsBy{org.capitalize()} }} from "./{slug}_report.js";

test("totalsBy{org.capitalize()} sums metrics per group", () => {{
  assert.deepEqual(
    totalsBy{org.capitalize()}([
      {{ {org}: "a", {metric}: 4 }},
      {{ {org}: "b", {metric}: 9 }},
      {{ {org}: "a", {metric}: 6 }},
    ]),
    {{ a: 10, b: 9 }}
  );
}});
""",
        ))

    return tasks


def _verify_single_one(t: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    cfg = load_ts_rewards_config()
    ok_b, err_b = capture_ts_compiler_error(t["broken_code"], test_code=t["test_code"], extra_files=t["extra_files"])
    if ok_b:
        return None, f"{t['task_id']}: broken_code unexpectedly compiled"
    t["compiler_error"] = err_b

    ts_task = TsTask.from_dict(t)
    res = verify_ts_candidate(ts_task, t["reference_solution"], rewards_config=cfg, is_raw_code=True)
    if res.anti_cheat_triggered or not res.compile_pass or not res.tests_pass or not res.strict_clean:
        return None, (
            f"{t['task_id']}: ref failed (ac={res.anti_cheat_violations}, "
            f"comp={res.compile_pass}, test={res.tests_pass}, strict={res.strict_clean}) "
            f"{res.check_stderr[:200]} {res.test_output[:200]} {res.strict_stderr[:200]}"
        )

    # Also capture Turn-1 mistake feedback if provided
    if t.get("turn1_mistake"):
        m_res = verify_ts_candidate(ts_task, t["turn1_mistake"], rewards_config=cfg, is_raw_code=True)
        t["turn1_feedback"] = (
            f"Anti-cheat violations: {', '.join(m_res.anti_cheat_violations)}"
            if m_res.anti_cheat_triggered
            else (m_res.check_stderr or m_res.test_output)[:1800]
        )
    return t, None


def _verify_mf_one(t: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    cfg = load_ts_rewards_config()
    ok_b, err_b = capture_ts_multifile_error(t["broken_files"], test_code=t["test_code"])
    if ok_b:
        return None, f"{t['task_id']}: broken_files unexpectedly compiled"
    t["compiler_error"] = err_b
    mf_task = TsMultiFileTask.from_dict(t)
    res = verify_ts_multifile_candidate(
        mf_task,
        "",
        rewards_config=cfg,
        is_raw_files=True,
        raw_files=t["reference_files"],
    )
    if res.anti_cheat_triggered or not res.compile_pass or not res.tests_pass or not res.strict_clean:
        return None, (
            f"{t['task_id']}: ref failed (ac={res.anti_cheat_violations}, "
            f"comp={res.compile_pass}, test={res.tests_pass}, strict={res.strict_clean}) "
            f"{res.check_stderr[:200]} {res.test_output[:200]}"
        )
    return t, None


def main() -> None:
    single = build_single_candidates()
    multi = build_multifile_candidates()
    print(f"Verifying {len(single)} single-file + {len(multi)} multi-file TS training tasks (8 workers)...")

    ok_single: list[dict[str, Any]] = []
    fails: list[str] = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_verify_single_one, t) for t in single]
        for idx, fut in enumerate(as_completed(futs), 1):
            item, err = fut.result()
            if err:
                fails.append(err)
            elif item:
                ok_single.append(item)
            if idx % 64 == 0 or idx == len(single):
                print(f"  [single {idx:3d}/{len(single)}] ok={len(ok_single)} fails={len(fails)}", flush=True)

    ok_multi: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_verify_mf_one, t) for t in multi]
        for idx, fut in enumerate(as_completed(futs), 1):
            item, err = fut.result()
            if err:
                fails.append(err)
            elif item:
                ok_multi.append(item)
            if idx % 32 == 0 or idx == len(multi):
                print(f"  [multi  {idx:3d}/{len(multi)}] ok={len(ok_multi)} fails={len(fails)}", flush=True)

    if fails:
        print(f"\nFAILURES ({len(fails)}):")
        for f in fails[:20]:
            print("  -", f)
        sys.exit(1)

    ok_single.sort(key=lambda x: x["task_id"])
    ok_multi.sort(key=lambda x: x["task_id"])

    OUT_SINGLE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_SINGLE, "w", encoding="utf-8") as f:
        for row in ok_single:
            f.write(json.dumps(row) + "\n")
    with open(OUT_MULTI, "w", encoding="utf-8") as f:
        for row in ok_multi:
            f.write(json.dumps(row) + "\n")

    print(f"\nSUCCESS: {len(ok_single)} single-file -> {OUT_SINGLE}")
    print(f"SUCCESS: {len(ok_multi)} multi-file  -> {OUT_MULTI}")


if __name__ == "__main__":
    main()
