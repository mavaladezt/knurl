"""Generate and verify the locked Knurl TypeScript v1.0 evaluation suite (`data/eval_ts_v1.jsonl`).

Every task is verified live against `tsc --strict --noUncheckedIndexedAccess` and
`node --test`:
  1. `broken_code` MUST fail `tsc --noEmit` (real compiler diagnostics captured).
  2. `reference_solution` MUST pass `tsc`, `node --test`, `--noUnusedLocals --noUnusedParameters`,
     and trigger 0 anti-cheat rules.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from verifier.ts_sandbox import (
    TsTask,
    capture_ts_compiler_error,
    load_ts_rewards_config,
    verify_ts_candidate,
)

OUT_PATH = REPO_ROOT / "data" / "eval_ts_v1.jsonl"


def _task(
    task_id: str,
    category: str,
    error_code: str,
    description: str,
    broken_code: str,
    reference_solution: str,
    test_code: str,
    extra_files: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "category": category,
        "error_code": error_code,
        "description": description,
        "broken_code": broken_code.strip() + "\n",
        "reference_solution": reference_solution.strip() + "\n",
        "test_code": test_code.strip() + "\n",
        "extra_files": {k: v.strip() + "\n" for k, v in (extra_files or {}).items()},
        "source": "curated_eval_ts_v1",
        "license": "Apache-2.0",
    }


def build_nullability_tasks() -> list[dict[str, Any]]:
    """15 strict nullability & noUncheckedIndexedAccess tasks."""
    return [
        _task(
            "ts_null_01", "nullability", "TS2532",
            "Sum lengths of first and last strings in a possibly empty array.",
            """
export function edgeLengths(items: readonly string[]): number {
  if (items.length === 0) return 0;
  return items[0].length + items[items.length - 1].length;
}
""",
            """
export function edgeLengths(items: readonly string[]): number {
  const first = items[0];
  const last = items[items.length - 1];
  if (first === undefined || last === undefined) return 0;
  return first.length + last.length;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { edgeLengths } from "./solution.js";

test("edgeLengths handles empty, single, and multi-item arrays", () => {
  assert.equal(edgeLengths([]), 0);
  assert.equal(edgeLengths(["rust"]), 8);
  assert.equal(edgeLengths(["hi", "middle", "world"]), 7);
});
""",
        ),
        _task(
            "ts_null_02", "nullability", "TS2322",
            "Filter nullish values using a helper with a proper type guard predicate.",
            """
function isPresent(v: string | null | undefined): boolean {
  return v !== null && v !== undefined;
}

export function compactStrings(values: readonly (string | null | undefined)[]): string[] {
  return values.filter(isPresent);
}
""",
            """
function isPresent(v: string | null | undefined): v is string {
  return v !== null && v !== undefined;
}

export function compactStrings(values: readonly (string | null | undefined)[]): string[] {
  return values.filter(isPresent);
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { compactStrings } from "./solution.js";

test("compactStrings preserves empty strings and drops nullish", () => {
  assert.deepEqual(compactStrings(["a", null, "", undefined, "b"]), ["a", "", "b"]);
  assert.deepEqual(compactStrings([null, undefined]), []);
});
""",
        ),
        _task(
            "ts_null_03", "nullability", "TS2532",
            "Increment frequency map safely without unchecked Map.get.",
            """
export function tallyWords(words: readonly string[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const w of words) {
    if (counts.has(w)) {
      counts.set(w, counts.get(w) + 1);
    } else {
      counts.set(w, 1);
    }
  }
  return counts;
}
""",
            """
export function tallyWords(words: readonly string[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const w of words) {
    const prev = counts.get(w) ?? 0;
    counts.set(w, prev + 1);
  }
  return counts;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { tallyWords } from "./solution.js";

test("tallyWords counts occurrences", () => {
  const m = tallyWords(["go", "ts", "go", "rust", "ts", "go"]);
  assert.equal(m.get("go"), 3);
  assert.equal(m.get("ts"), 2);
  assert.equal(m.get("rust"), 1);
});
""",
        ),
        _task(
            "ts_null_04", "nullability", "TS2564",
            "Fix strictPropertyInitialization on a ConfigStore class.",
            """
export class ConfigStore {
  private prefix: string;
  private entries: Record<string, string>;

  constructor(prefix?: string) {
    if (prefix) {
      this.prefix = prefix;
    }
    this.reset();
  }

  reset(): void {
    this.entries = {};
  }

  set(key: string, val: string): void {
    this.entries[`${this.prefix}:${key}`] = val;
  }

  get(key: string): string | undefined {
    return this.entries[`${this.prefix}:${key}`];
  }
}
""",
            """
export class ConfigStore {
  private prefix: string;
  private entries: Record<string, string> = {};

  constructor(prefix?: string) {
    this.prefix = prefix ?? "app";
    this.reset();
  }

  reset(): void {
    this.entries = {};
  }

  set(key: string, val: string): void {
    this.entries[`${this.prefix}:${key}`] = val;
  }

  get(key: string): string | undefined {
    return this.entries[`${this.prefix}:${key}`];
  }
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { ConfigStore } from "./solution.js";

test("ConfigStore stores and resets keys", () => {
  const c = new ConfigStore("knurl");
  c.set("mode", "strict");
  assert.equal(c.get("mode"), "strict");
  c.reset();
  assert.equal(c.get("mode"), undefined);
  const d = new ConfigStore();
  d.set("k", "v");
  assert.equal(d.get("k"), "v");
});
""",
        ),
        _task(
            "ts_null_05", "nullability", "TS2532",
            "Compute pairwise differences across adjacent numbers with noUncheckedIndexedAccess.",
            """
export function pairwiseDiffs(nums: readonly number[]): number[] {
  const out: number[] = [];
  for (let i = 1; i < nums.length; i++) {
    out.push(nums[i] - nums[i - 1]);
  }
  return out;
}
""",
            """
export function pairwiseDiffs(nums: readonly number[]): number[] {
  const out: number[] = [];
  for (let i = 1; i < nums.length; i++) {
    const curr = nums[i];
    const prev = nums[i - 1];
    if (curr !== undefined && prev !== undefined) {
      out.push(curr - prev);
    }
  }
  return out;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { pairwiseDiffs } from "./solution.js";

test("pairwiseDiffs computes adjacent deltas", () => {
  assert.deepEqual(pairwiseDiffs([]), []);
  assert.deepEqual(pairwiseDiffs([5]), []);
  assert.deepEqual(pairwiseDiffs([10, 14, 11, 20]), [4, -3, 9]);
});
""",
        ),
        _task(
            "ts_null_06", "nullability", "TS18048",
            "Narrow optional nested fields before arithmetic calculation.",
            """
export interface Invoice {
  subtotal: number;
  discount?: { percent?: number; cap?: number };
}

export function netTotal(inv: Invoice): number {
  if (!inv.discount || inv.discount.percent === undefined) {
    return inv.subtotal;
  }
  const raw = inv.subtotal * (inv.discount.percent / 100);
  const applied = inv.discount.cap !== undefined ? Math.min(raw, inv.discount.cap) : raw;
  return inv.subtotal - applied;
}

export function batchNetTotal(invoices: readonly Invoice[]): number {
  let sum = 0;
  for (const inv of invoices) {
    const cap = inv.discount?.cap;
    const pct = inv.discount?.percent;
    if (pct !== undefined && cap !== undefined && cap < 0) {
      throw new Error("negative cap");
    }
    sum += netTotal(inv) + (inv.discount ? inv.discount.percent * 0 : 0);
  }
  return sum;
}
""",
            """
export interface Invoice {
  subtotal: number;
  discount?: { percent?: number; cap?: number };
}

export function netTotal(inv: Invoice): number {
  const percent = inv.discount?.percent;
  if (percent === undefined) {
    return inv.subtotal;
  }
  const raw = inv.subtotal * (percent / 100);
  const cap = inv.discount?.cap;
  const applied = cap !== undefined ? Math.min(raw, cap) : raw;
  return inv.subtotal - applied;
}

export function batchNetTotal(invoices: readonly Invoice[]): number {
  let sum = 0;
  for (const inv of invoices) {
    const cap = inv.discount?.cap;
    const pct = inv.discount?.percent;
    if (pct !== undefined && cap !== undefined && cap < 0) {
      throw new Error("negative cap");
    }
    sum += netTotal(inv);
  }
  return sum;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { netTotal, batchNetTotal } from "./solution.js";

test("invoice discount calculation", () => {
  assert.equal(netTotal({ subtotal: 200 }), 200);
  assert.equal(netTotal({ subtotal: 200, discount: { percent: 25, cap: 30 } }), 170);
  assert.equal(netTotal({ subtotal: 200, discount: { percent: 0, cap: 10 } }), 200);
  assert.equal(batchNetTotal([{ subtotal: 100 }, { subtotal: 200, discount: { percent: 10 } }]), 280);
});
""",
        ),
        _task(
            "ts_null_07", "nullability", "TS2532",
            "Read a 2D matrix cell safely under noUncheckedIndexedAccess.",
            """
export function diagonalSum(matrix: readonly (readonly number[])[]): number {
  let total = 0;
  for (let i = 0; i < matrix.length; i++) {
    total += matrix[i][i];
  }
  return total;
}
""",
            """
export function diagonalSum(matrix: readonly (readonly number[])[]): number {
  let total = 0;
  for (let i = 0; i < matrix.length; i++) {
    const row = matrix[i];
    const cell = row?.[i];
    if (cell !== undefined) {
      total += cell;
    }
  }
  return total;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { diagonalSum } from "./solution.js";

test("diagonalSum sums main diagonal safely", () => {
  assert.equal(diagonalSum([[1, 2], [3, 4]]), 5);
  assert.equal(diagonalSum([[10], [1, 20, 3], [0, 0, 30]]), 60);
  assert.equal(diagonalSum([]), 0);
});
""",
        ),
        _task(
            "ts_null_08", "nullability", "TS2322",
            "Narrow closure-captured nullable variable cleanly.",
            """
export interface User {
  id: string;
  email?: string;
}

export function formatRecipients(users: readonly User[], domain: string | null): string[] {
  if (!domain) {
    return [];
  }
  let suffix: string | null = domain;
  return users
    .filter((u) => u.email !== undefined)
    .map((u) => {
      const target: string = u.email;
      const dom: string = suffix;
      return `${target}@${dom}`;
    });
}
""",
            """
export interface User {
  id: string;
  email?: string;
}

export function formatRecipients(users: readonly User[], domain: string | null): string[] {
  if (!domain) {
    return [];
  }
  const suffix: string = domain;
  const out: string[] = [];
  for (const u of users) {
    if (u.email !== undefined) {
      out.push(`${u.email}@${suffix}`);
    }
  }
  return out;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { formatRecipients } from "./solution.js";

test("formatRecipients formats valid users only", () => {
  const res = formatRecipients([{ id: "1", email: "ada" }, { id: "2" }, { id: "3", email: "linus" }], "knurl.build");
  assert.deepEqual(res, ["ada@knurl.build", "linus@knurl.build"]);
  assert.deepEqual(formatRecipients([{ id: "1", email: "ada" }], null), []);
});
""",
        ),
        _task(
            "ts_null_09", "nullability", "TS2532",
            "Parse key=value lines using regex match groups safely.",
            """
export function parseEnvLines(text: string): Record<string, string> {
  const out: Record<string, string> = {};
  for (const line of text.split("\\n")) {
    const m = /^\\s*([A-Z_][A-Z0-9_]*)=(.*)\\s*$/.exec(line);
    if (m) {
      out[m[1]] = m[2].trim();
    }
  }
  return out;
}
""",
            """
export function parseEnvLines(text: string): Record<string, string> {
  const out: Record<string, string> = {};
  for (const line of text.split("\\n")) {
    const m = /^\\s*([A-Z_][A-Z0-9_]*)=(.*)\\s*$/.exec(line);
    const key = m?.[1];
    const val = m?.[2];
    if (key !== undefined && val !== undefined) {
      out[key] = val.trim();
    }
  }
  return out;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { parseEnvLines } from "./solution.js";

test("parseEnvLines extracts valid uppercase keys", () => {
  const res = parseEnvLines("FOO=bar\\n# comment\\nPORT = 8080\\nMODE=strict  ");
  assert.deepEqual(res, { FOO: "bar", MODE: "strict" });
});
""",
        ),
        _task(
            "ts_null_10", "nullability", "TS2322",
            "Find first matching element and narrow undefined properly.",
            """
export interface Route {
  path: string;
  handlerName: string;
}

export function resolveHandler(routes: readonly Route[], path: string, fallback: string): string {
  const found = routes.find((r) => r.path === path);
  if (found === undefined) {
    return fallback;
  }
  const copy = routes.find((r) => r.handlerName === found.handlerName);
  return copy.handlerName;
}
""",
            """
export interface Route {
  path: string;
  handlerName: string;
}

export function resolveHandler(routes: readonly Route[], path: string, fallback: string): string {
  const found = routes.find((r) => r.path === path);
  if (found === undefined) {
    return fallback;
  }
  const copy = routes.find((r) => r.handlerName === found.handlerName);
  return copy?.handlerName ?? fallback;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { resolveHandler } from "./solution.js";

test("resolveHandler resolves matched route or fallback", () => {
  const routes = [{ path: "/health", handlerName: "healthCheck" }];
  assert.equal(resolveHandler(routes, "/health", "notFound"), "healthCheck");
  assert.equal(resolveHandler(routes, "/missing", "notFound"), "notFound");
});
""",
        ),
        _task(
            "ts_null_11", "nullability", "TS2532",
            "Compute median of numeric array safely under noUncheckedIndexedAccess.",
            """
export function median(values: readonly number[]): number | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) {
    return sorted[mid];
  }
  return (sorted[mid - 1] + sorted[mid]) / 2;
}
""",
            """
export function median(values: readonly number[]): number | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  const hi = sorted[mid];
  if (hi === undefined) return null;
  if (sorted.length % 2 === 1) {
    return hi;
  }
  const lo = sorted[mid - 1];
  return lo === undefined ? hi : (lo + hi) / 2;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { median } from "./solution.js";

test("median handles empty, odd, and even arrays", () => {
  assert.equal(median([]), null);
  assert.equal(median([9, 1, 5]), 5);
  assert.equal(median([10, 2, 8, 4]), 6);
});
""",
        ),
        _task(
            "ts_null_12", "nullability", "TS2322",
            "Merge partial defaults without losing explicit zero or empty string values.",
            """
export interface RetryOpts {
  retries?: number;
  label?: string;
}

export interface ResolvedRetryOpts {
  retries: number;
  label: string;
}

export function resolveRetryOpts(opts?: RetryOpts): ResolvedRetryOpts {
  return {
    retries: opts?.retries,
    label: opts?.label,
  };
}
""",
            """
export interface RetryOpts {
  retries?: number;
  label?: string;
}

export interface ResolvedRetryOpts {
  retries: number;
  label: string;
}

export function resolveRetryOpts(opts?: RetryOpts): ResolvedRetryOpts {
  return {
    retries: opts?.retries ?? 3,
    label: opts?.label ?? "default",
  };
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { resolveRetryOpts } from "./solution.js";

test("resolveRetryOpts preserves 0 and empty string while filling undefined", () => {
  assert.deepEqual(resolveRetryOpts(), { retries: 3, label: "default" });
  assert.deepEqual(resolveRetryOpts({ retries: 0, label: "" }), { retries: 0, label: "" });
  assert.deepEqual(resolveRetryOpts({ retries: 5 }), { retries: 5, label: "default" });
});
""",
        ),
        _task(
            "ts_null_13", "nullability", "TS2532",
            "Build a prefix-sum array safely without unchecked indexing.",
            """
export function runningSum(xs: readonly number[]): number[] {
  const out: number[] = [];
  for (let i = 0; i < xs.length; i++) {
    out.push(i === 0 ? xs[0] : out[i - 1] + xs[i]);
  }
  return out;
}
""",
            """
export function runningSum(xs: readonly number[]): number[] {
  const out: number[] = [];
  let acc = 0;
  for (const x of xs) {
    acc += x;
    out.push(acc);
  }
  return out;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { runningSum } from "./solution.js";

test("runningSum computes cumulative sums", () => {
  assert.deepEqual(runningSum([]), []);
  assert.deepEqual(runningSum([3, -1, 4, 2]), [3, 2, 6, 8]);
});
""",
        ),
        _task(
            "ts_null_14", "nullability", "TS18048",
            "Safely append values into a Record<string, string[]> bucket map under noUncheckedIndexedAccess.",
            """
export function groupTags(pairs: readonly (readonly [string, string])[]): Record<string, string[]> {
  const buckets: Record<string, string[]> = {};
  for (const [k, v] of pairs) {
    if (!(k in buckets)) {
      buckets[k] = [];
    }
    buckets[k].push(v);
  }
  return buckets;
}
""",
            """
export function groupTags(pairs: readonly (readonly [string, string])[]): Record<string, string[]> {
  const buckets: Record<string, string[]> = {};
  for (const [k, v] of pairs) {
    let list = buckets[k];
    if (list === undefined) {
      list = [];
      buckets[k] = list;
    }
    list.push(v);
  }
  return buckets;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { groupTags } from "./solution.js";

test("groupTags groups values by key", () => {
  assert.deepEqual(groupTags([["a", "1"], ["b", "2"], ["a", "3"]]), { a: ["1", "3"], b: ["2"] });
});
""",
        ),
        _task(
            "ts_null_15", "nullability", "TS2532",
            "Pop elements from a stack safely with strict undefined checks.",
            """
export function drainStack(items: readonly string[]): string {
  const stack = [...items];
  const parts: string[] = [];
  while (stack.length > 0) {
    parts.push(stack.pop().toUpperCase());
  }
  return parts.join("-");
}
""",
            """
export function drainStack(items: readonly string[]): string {
  const stack = [...items];
  const parts: string[] = [];
  while (stack.length > 0) {
    const item = stack.pop();
    if (item !== undefined) {
      parts.push(item.toUpperCase());
    }
  }
  return parts.join("-");
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { drainStack } from "./solution.js";

test("drainStack reverses and uppercases items", () => {
  assert.equal(drainStack(["a", "b", "c"]), "C-B-A");
  assert.equal(drainStack([]), "");
});
""",
        ),
    ]


def build_discriminated_union_tasks() -> list[dict[str, Any]]:
    """15 discriminated union & exhaustiveness tasks."""
    return [
        _task(
            "ts_union_01", "discriminated_unions", "TS2339",
            "Compute area for a discriminated Shape union with exhaustive never check.",
            """
export type Shape =
  | { kind: "circle"; radius: number }
  | { kind: "rect"; width: number; height: number }
  | { kind: "triangle"; base: number; height: number };

export function area(shape: Shape): number {
  if (shape.kind === "circle") {
    return Math.PI * shape.radius * shape.radius;
  }
  return shape.width * shape.height;
}
""",
            """
export type Shape =
  | { kind: "circle"; radius: number }
  | { kind: "rect"; width: number; height: number }
  | { kind: "triangle"; base: number; height: number };

function assertNever(x: never): never {
  throw new Error(`Unhandled shape: ${JSON.stringify(x)}`);
}

export function area(shape: Shape): number {
  switch (shape.kind) {
    case "circle":
      return Math.PI * shape.radius * shape.radius;
    case "rect":
      return shape.width * shape.height;
    case "triangle":
      return 0.5 * shape.base * shape.height;
    default:
      return assertNever(shape);
  }
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { area } from "./solution.js";

test("area handles all Shape variants", () => {
  assert.ok(Math.abs(area({ kind: "circle", radius: 2 }) - 4 * Math.PI) < 1e-9);
  assert.equal(area({ kind: "rect", width: 3, height: 5 }), 15);
  assert.equal(area({ kind: "triangle", base: 6, height: 4 }), 12);
});
""",
        ),
        _task(
            "ts_union_02", "discriminated_unions", "TS2322",
            "Implement mapResult and unwrapOr on a generic Result discriminated union.",
            """
export type Result<T, E> =
  | { ok: true; value: T }
  | { ok: false; error: E };

export function mapResult<T, U, E>(res: Result<T, E>, fn: (v: T) => U): Result<U, E> {
  if (res.ok) {
    return { ok: true, value: fn(res.value) };
  }
  return { ok: false, value: res.error };
}

export function unwrapOr<T, E>(res: Result<T, E>, fallback: T): T {
  return res.ok ? res.value : fallback;
}
""",
            """
export type Result<T, E> =
  | { ok: true; value: T }
  | { ok: false; error: E };

export function mapResult<T, U, E>(res: Result<T, E>, fn: (v: T) => U): Result<U, E> {
  if (res.ok) {
    return { ok: true, value: fn(res.value) };
  }
  return { ok: false, error: res.error };
}

export function unwrapOr<T, E>(res: Result<T, E>, fallback: T): T {
  return res.ok ? res.value : fallback;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { mapResult, unwrapOr } from "./solution.js";

test("Result helpers preserve ok/error variants", () => {
  const ok = mapResult({ ok: true, value: 3 }, (n) => n * 10);
  assert.deepEqual(ok, { ok: true, value: 30 });
  const err = mapResult<number, number, string>({ ok: false, error: "boom" }, (n) => n * 10);
  assert.deepEqual(err, { ok: false, error: "boom" });
  assert.equal(unwrapOr(err, 99), 99);
});
""",
        ),
        _task(
            "ts_union_03", "discriminated_unions", "TS2366",
            "Evaluate a recursive arithmetic AST expression with exhaustive switch.",
            """
export type Expr =
  | { op: "lit"; value: number }
  | { op: "neg"; expr: Expr }
  | { op: "add"; left: Expr; right: Expr }
  | { op: "mul"; left: Expr; right: Expr };

export function evalExpr(node: Expr): number {
  switch (node.op) {
    case "lit":
      return node.value;
    case "neg":
      return -evalExpr(node.expr);
    case "add":
      return evalExpr(node.left) + evalExpr(node.right);
  }
}
""",
            """
export type Expr =
  | { op: "lit"; value: number }
  | { op: "neg"; expr: Expr }
  | { op: "add"; left: Expr; right: Expr }
  | { op: "mul"; left: Expr; right: Expr };

export function evalExpr(node: Expr): number {
  switch (node.op) {
    case "lit":
      return node.value;
    case "neg":
      return -evalExpr(node.expr);
    case "add":
      return evalExpr(node.left) + evalExpr(node.right);
    case "mul":
      return evalExpr(node.left) * evalExpr(node.right);
  }
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { evalExpr } from "./solution.js";

test("evalExpr evaluates nested ASTs", () => {
  const ast = {
    op: "mul" as const,
    left: { op: "add" as const, left: { op: "lit" as const, value: 2 }, right: { op: "lit" as const, value: 5 } },
    right: { op: "neg" as const, expr: { op: "lit" as const, value: 3 } },
  };
  assert.equal(evalExpr(ast), -21);
});
""",
        ),
        _task(
            "ts_union_04", "discriminated_unions", "TS2339",
            "Handle discriminated Redux-style counter/reset/set actions cleanly.",
            """
export type Action =
  | { type: "inc"; by: number }
  | { type: "dec"; by: number }
  | { type: "set"; value: number }
  | { type: "reset" };

export function reduceCount(state: number, action: Action): number {
  switch (action.type) {
    case "inc":
      return state + action.by;
    case "dec":
      return state - action.by;
    case "set":
      return action.by;
    case "reset":
      return 0;
  }
}
""",
            """
export type Action =
  | { type: "inc"; by: number }
  | { type: "dec"; by: number }
  | { type: "set"; value: number }
  | { type: "reset" };

export function reduceCount(state: number, action: Action): number {
  switch (action.type) {
    case "inc":
      return state + action.by;
    case "dec":
      return state - action.by;
    case "set":
      return action.value;
    case "reset":
      return 0;
  }
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { reduceCount } from "./solution.js";

test("reduceCount applies all action variants", () => {
  let s = 0;
  s = reduceCount(s, { type: "inc", by: 5 });
  s = reduceCount(s, { type: "dec", by: 2 });
  assert.equal(s, 3);
  s = reduceCount(s, { type: "set", value: 42 });
  assert.equal(s, 42);
  s = reduceCount(s, { type: "reset" });
  assert.equal(s, 0);
});
""",
        ),
        _task(
            "ts_union_05", "discriminated_unions", "TS2322",
            "Format discriminated network connection states exhaustively.",
            """
export type ConnState =
  | { status: "idle" }
  | { status: "connecting"; attempt: number }
  | { status: "open"; latencyMs: number }
  | { status: "failed"; code: number; reason: string };

export function summarizeConn(state: ConnState): string {
  switch (state.status) {
    case "idle":
      return "idle";
    case "connecting":
      return `attempt ${state.attempt}`;
    case "open":
      return `open (${state.latencyMs}ms)`;
    case "failed":
      return `failed ${state.code}: ${state.reason}`;
    default: {
      const unreachable: never = state;
      return unreachable;
    }
  }
}

export function isTerminal(state: ConnState): boolean {
  const s: "idle" | "failed" = state.status;
  return s === "failed";
}
""",
            """
export type ConnState =
  | { status: "idle" }
  | { status: "connecting"; attempt: number }
  | { status: "open"; latencyMs: number }
  | { status: "failed"; code: number; reason: string };

export function summarizeConn(state: ConnState): string {
  switch (state.status) {
    case "idle":
      return "idle";
    case "connecting":
      return `attempt ${state.attempt}`;
    case "open":
      return `open (${state.latencyMs}ms)`;
    case "failed":
      return `failed ${state.code}: ${state.reason}`;
  }
}

export function isTerminal(state: ConnState): boolean {
  return state.status === "failed";
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { summarizeConn, isTerminal } from "./solution.js";

test("ConnState formatting and terminal check", () => {
  assert.equal(summarizeConn({ status: "idle" }), "idle");
  assert.equal(summarizeConn({ status: "connecting", attempt: 2 }), "attempt 2");
  assert.equal(summarizeConn({ status: "open", latencyMs: 14 }), "open (14ms)");
  assert.equal(summarizeConn({ status: "failed", code: 503, reason: "down" }), "failed 503: down");
  assert.equal(isTerminal({ status: "open", latencyMs: 5 }), false);
  assert.equal(isTerminal({ status: "failed", code: 500, reason: "err" }), true);
});
""",
        ),
        _task(
            "ts_union_06", "discriminated_unions", "TS2339",
            "Narrow union of payment methods with distinct fields.",
            """
export type Payment =
  | { method: "card"; last4: string; feeCents: number }
  | { method: "wire"; iban: string; feeCents: number }
  | { method: "cash" };

export function paymentFee(p: Payment): number {
  if (p.method === "cash") {
    return 0;
  }
  return p.feeCents;
}

export function paymentLabel(p: Payment): string {
  if (p.method === "card") return `card:${p.last4}`;
  if (p.method === "wire") return `wire:${p.last4}`;
  return "cash";
}
""",
            """
export type Payment =
  | { method: "card"; last4: string; feeCents: number }
  | { method: "wire"; iban: string; feeCents: number }
  | { method: "cash" };

export function paymentFee(p: Payment): number {
  if (p.method === "cash") {
    return 0;
  }
  return p.feeCents;
}

export function paymentLabel(p: Payment): string {
  if (p.method === "card") return `card:${p.last4}`;
  if (p.method === "wire") return `wire:${p.iban}`;
  return "cash";
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { paymentFee, paymentLabel } from "./solution.js";

test("payment helpers handle all methods", () => {
  assert.equal(paymentFee({ method: "cash" }), 0);
  assert.equal(paymentFee({ method: "card", last4: "4242", feeCents: 30 }), 30);
  assert.equal(paymentLabel({ method: "card", last4: "4242", feeCents: 30 }), "card:4242");
  assert.equal(paymentLabel({ method: "wire", iban: "DE89", feeCents: 100 }), "wire:DE89");
  assert.equal(paymentLabel({ method: "cash" }), "cash");
});
""",
        ),
        _task(
            "ts_union_07", "discriminated_unions", "TS2322",
            "Partition a discriminated Event stream into typed arrays.",
            """
export type LogEvent =
  | { level: "info"; message: string }
  | { level: "error"; message: string; code: number };

export function splitEvents(events: readonly LogEvent[]): {
  infos: { level: "info"; message: string }[];
  errors: { level: "error"; message: string; code: number }[];
} {
  const infos: { level: "info"; message: string }[] = [];
  const errors: { level: "error"; message: string; code: number }[] = [];
  for (const e of events) {
    if (e.level === "info") {
      errors.push(e);
    } else {
      infos.push(e);
    }
  }
  return { infos, errors };
}
""",
            """
export type LogEvent =
  | { level: "info"; message: string }
  | { level: "error"; message: string; code: number };

export function splitEvents(events: readonly LogEvent[]): {
  infos: { level: "info"; message: string }[];
  errors: { level: "error"; message: string; code: number }[];
} {
  const infos: { level: "info"; message: string }[] = [];
  const errors: { level: "error"; message: string; code: number }[] = [];
  for (const e of events) {
    if (e.level === "info") {
      infos.push(e);
    } else {
      errors.push(e);
    }
  }
  return { infos, errors };
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { splitEvents } from "./solution.js";

test("splitEvents partitions info and error logs", () => {
  const res = splitEvents([
    { level: "info", message: "boot" },
    { level: "error", message: "fail", code: 500 },
    { level: "info", message: "ready" },
  ]);
  assert.equal(res.infos.length, 2);
  assert.equal(res.errors.length, 1);
  assert.equal(res.errors[0]?.code, 500);
});
""",
        ),
        _task(
            "ts_union_08", "discriminated_unions", "TS2339",
            "Extract payload from nested discriminated Job states.",
            """
export type Job =
  | { kind: "queued"; position: number }
  | { kind: "done"; outcome: { status: "ok"; output: string } | { status: "err"; reason: string } };

export function jobMessage(job: Job): string {
  if (job.kind === "queued") {
    return `queued:#${job.position}`;
  }
  if (job.outcome.status === "ok") {
    return `ok:${job.outcome.output}`;
  }
  return `err:${job.outcome.output}`;
}
""",
            """
export type Job =
  | { kind: "queued"; position: number }
  | { kind: "done"; outcome: { status: "ok"; output: string } | { status: "err"; reason: string } };

export function jobMessage(job: Job): string {
  if (job.kind === "queued") {
    return `queued:#${job.position}`;
  }
  if (job.outcome.status === "ok") {
    return `ok:${job.outcome.output}`;
  }
  return `err:${job.outcome.reason}`;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { jobMessage } from "./solution.js";

test("jobMessage formats queued, ok, and err jobs", () => {
  assert.equal(jobMessage({ kind: "queued", position: 4 }), "queued:#4");
  assert.equal(jobMessage({ kind: "done", outcome: { status: "ok", output: "green" } }), "ok:green");
  assert.equal(jobMessage({ kind: "done", outcome: { status: "err", reason: "oom" } }), "err:oom");
});
""",
        ),
        _task(
            "ts_union_09", "discriminated_unions", "TS2322",
            "Build a typed JSON value serializer for a recursive JsonValue union.",
            """
export type JsonValue =
  | null
  | boolean
  | number
  | string
  | readonly JsonValue[]
  | { readonly [k: string]: JsonValue };

export function countPrimitives(val: JsonValue): number {
  if (val === null || typeof val === "boolean" || typeof val === "number" || typeof val === "string") {
    return 1;
  }
  if (Array.isArray(val)) {
    return val.reduce((acc: number, item: JsonValue) => acc + countPrimitives(item), 0);
  }
  let total = 0;
  for (const k of Object.keys(val)) {
    const child: JsonValue = val[k];
    total += countPrimitives(child);
  }
  return total;
}
""",
            """
export type JsonValue =
  | null
  | boolean
  | number
  | string
  | readonly JsonValue[]
  | { readonly [k: string]: JsonValue };

export function countPrimitives(val: JsonValue): number {
  if (val === null || typeof val === "boolean" || typeof val === "number" || typeof val === "string") {
    return 1;
  }
  if (Array.isArray(val)) {
    let total = 0;
    for (const item of val) {
      total += countPrimitives(item);
    }
    return total;
  }
  let total = 0;
  for (const child of Object.values(val)) {
    if (child !== undefined) {
      total += countPrimitives(child);
    }
  }
  return total;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { countPrimitives } from "./solution.js";

test("countPrimitives counts nested JSON leaf values", () => {
  assert.equal(countPrimitives({ a: 1, b: [true, null, { c: "hi" }] }), 4);
  assert.equal(countPrimitives([]), 0);
});
""",
        ),
        _task(
            "ts_union_10", "discriminated_unions", "TS2366",
            "Narrow boolean-discriminated auth responses without missing returns.",
            """
export type AuthReply =
  | { authenticated: true; userId: string; scopes: readonly string[] }
  | { authenticated: false; retryAfterSec: number };

export function hasScope(reply: AuthReply, scope: string): boolean {
  if (reply.authenticated) {
    return reply.scopes.includes(scope);
  }
}
""",
            """
export type AuthReply =
  | { authenticated: true; userId: string; scopes: readonly string[] }
  | { authenticated: false; retryAfterSec: number };

export function hasScope(reply: AuthReply, scope: string): boolean {
  if (reply.authenticated) {
    return reply.scopes.includes(scope);
  }
  return false;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { hasScope } from "./solution.js";

test("hasScope checks scopes on authenticated replies", () => {
  assert.equal(hasScope({ authenticated: true, userId: "u1", scopes: ["read", "write"] }, "write"), true);
  assert.equal(hasScope({ authenticated: true, userId: "u1", scopes: ["read"] }, "admin"), false);
  assert.equal(hasScope({ authenticated: false, retryAfterSec: 30 }, "read"), false);
});
""",
        ),
        _task(
            "ts_union_11", "discriminated_unions", "TS2339",
            "Narrow discriminated geometry transform commands cleanly.",
            """
export interface Point { x: number; y: number }
export type Transform =
  | { kind: "translate"; dx: number; dy: number }
  | { kind: "scale"; factor: number }
  | { kind: "flipX" };

export function applyTransform(p: Point, t: Transform): Point {
  switch (t.kind) {
    case "translate":
      return { x: p.x + t.dx, y: p.y + t.dy };
    case "scale":
      return { x: p.x * t.dx, y: p.y * t.factor };
    case "flipX":
      return { x: -p.x, y: p.y };
  }
}
""",
            """
export interface Point { x: number; y: number }
export type Transform =
  | { kind: "translate"; dx: number; dy: number }
  | { kind: "scale"; factor: number }
  | { kind: "flipX" };

export function applyTransform(p: Point, t: Transform): Point {
  switch (t.kind) {
    case "translate":
      return { x: p.x + t.dx, y: p.y + t.dy };
    case "scale":
      return { x: p.x * t.factor, y: p.y * t.factor };
    case "flipX":
      return { x: -p.x, y: p.y };
  }
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { applyTransform } from "./solution.js";

test("applyTransform applies all transforms", () => {
  assert.deepEqual(applyTransform({ x: 2, y: 3 }, { kind: "translate", dx: 4, dy: -1 }), { x: 6, y: 2 });
  assert.deepEqual(applyTransform({ x: 2, y: 3 }, { kind: "scale", factor: 3 }), { x: 6, y: 9 });
  assert.deepEqual(applyTransform({ x: 2, y: 3 }, { kind: "flipX" }), { x: -2, y: 3 });
});
""",
        ),
        _task(
            "ts_union_12", "discriminated_unions", "TS2322",
            "Return exact discriminated Option<T> variants.",
            """
export type Option<T> = { some: true; value: T } | { some: false };

export function findPositive(nums: readonly number[]): Option<number> {
  for (const n of nums) {
    if (n > 0) {
      return { some: true, value: n };
    }
  }
  return { some: false, value: 0 };
}
""",
            """
export type Option<T> = { some: true; value: T } | { some: false };

export function findPositive(nums: readonly number[]): Option<number> {
  for (const n of nums) {
    if (n > 0) {
      return { some: true, value: n };
    }
  }
  return { some: false };
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { findPositive } from "./solution.js";

test("findPositive returns Option<number>", () => {
  assert.deepEqual(findPositive([-2, 0, 7, 9]), { some: true, value: 7 });
  assert.deepEqual(findPositive([-5, -1]), { some: false });
});
""",
        ),
        _task(
            "ts_union_13", "discriminated_unions", "TS2339",
            "Narrow discriminated HTTP body union for byte length calculation.",
            """
export type Body =
  | { kind: "empty" }
  | { kind: "text"; text: string }
  | { kind: "bytes"; data: Uint8Array };

export function bodyLength(b: Body): number {
  switch (b.kind) {
    case "empty":
      return 0;
    case "text":
      return Buffer.byteLength(b.text, "utf8");
    case "bytes":
      return b.data.length;
  }
}

export function previewBody(b: Body): string {
  if (b.kind === "text") return b.text.slice(0, 10);
  if (b.kind === "bytes") return `<${b.text.length} bytes>`;
  return "<empty>";
}
""",
            """
export type Body =
  | { kind: "empty" }
  | { kind: "text"; text: string }
  | { kind: "bytes"; data: Uint8Array };

export function bodyLength(b: Body): number {
  switch (b.kind) {
    case "empty":
      return 0;
    case "text":
      return Buffer.byteLength(b.text, "utf8");
    case "bytes":
      return b.data.byteLength;
  }
}

export function previewBody(b: Body): string {
  if (b.kind === "text") return b.text.slice(0, 10);
  if (b.kind === "bytes") return `<${b.data.byteLength} bytes>`;
  return "<empty>";
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { bodyLength, previewBody } from "./solution.js";

test("Body helpers handle empty, text, and bytes", () => {
  assert.equal(bodyLength({ kind: "empty" }), 0);
  assert.equal(bodyLength({ kind: "text", text: "knurl" }), 5);
  assert.equal(bodyLength({ kind: "bytes", data: new Uint8Array([1, 2, 3]) }), 3);
  assert.equal(previewBody({ kind: "bytes", data: new Uint8Array([1, 2]) }), "<2 bytes>");
  assert.equal(previewBody({ kind: "text", text: "abcdefghijkl" }), "abcdefghij");
});
""",
        ),
        _task(
            "ts_union_14", "discriminated_unions", "TS2322",
            "Narrow discriminated validation errors and collect messages.",
            """
export type FieldError =
  | { kind: "required"; field: string }
  | { kind: "range"; field: string; min: number; max: number }
  | { kind: "pattern"; field: string; expected: string };

export function formatErrors(errs: readonly FieldError[]): string[] {
  return errs.map((e) => {
    switch (e.kind) {
      case "required":
        return `${e.field} is required`;
      case "range":
        return `${e.field} must be between ${e.min} and ${e.max}`;
      case "pattern":
        return e.min;
    }
  });
}
""",
            """
export type FieldError =
  | { kind: "required"; field: string }
  | { kind: "range"; field: string; min: number; max: number }
  | { kind: "pattern"; field: string; expected: string };

export function formatErrors(errs: readonly FieldError[]): string[] {
  return errs.map((e) => {
    switch (e.kind) {
      case "required":
        return `${e.field} is required`;
      case "range":
        return `${e.field} must be between ${e.min} and ${e.max}`;
      case "pattern":
        return `${e.field} must match ${e.expected}`;
    }
  });
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { formatErrors } from "./solution.js";

test("formatErrors renders each FieldError variant", () => {
  const out = formatErrors([
    { kind: "required", field: "name" },
    { kind: "range", field: "age", min: 18, max: 99 },
    { kind: "pattern", field: "slug", expected: "[a-z]+" },
  ]);
  assert.deepEqual(out, [
    "name is required",
    "age must be between 18 and 99",
    "slug must match [a-z]+",
  ]);
});
""",
        ),
        _task(
            "ts_union_15", "discriminated_unions", "TS2322",
            "Transition a typed order state machine cleanly.",
            """
export type OrderState =
  | { state: "draft"; items: number }
  | { state: "paid"; items: number; txId: string }
  | { state: "shipped"; txId: string; tracking: string };

export function advanceOrder(order: OrderState, token: string): OrderState {
  switch (order.state) {
    case "draft":
      return { state: "paid", items: order.items, txId: token };
    case "paid":
      return { state: "shipped", tracking: token };
    case "shipped":
      return order;
  }
}
""",
            """
export type OrderState =
  | { state: "draft"; items: number }
  | { state: "paid"; items: number; txId: string }
  | { state: "shipped"; txId: string; tracking: string };

export function advanceOrder(order: OrderState, token: string): OrderState {
  switch (order.state) {
    case "draft":
      return { state: "paid", items: order.items, txId: token };
    case "paid":
      return { state: "shipped", txId: order.txId, tracking: token };
    case "shipped":
      return order;
  }
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { advanceOrder } from "./solution.js";

test("advanceOrder transitions draft -> paid -> shipped", () => {
  const paid = advanceOrder({ state: "draft", items: 2 }, "tx_1");
  assert.deepEqual(paid, { state: "paid", items: 2, txId: "tx_1" });
  const shipped = advanceOrder(paid, "trk_9");
  assert.deepEqual(shipped, { state: "shipped", txId: "tx_1", tracking: "trk_9" });
  assert.deepEqual(advanceOrder(shipped, "ignored"), shipped);
});
""",
        ),
    ]


def build_generics_tasks() -> list[dict[str, Any]]:
    """15 generics, constraints, and keyof tasks."""
    return [
        _task(
            "ts_gen_01", "generics", "TS2536",
            "Pluck a typed property from an array of objects with K extends keyof T.",
            """
export function pluck<T, K>(items: readonly T[], key: K): T[K][] {
  return items.map((item) => item[key]);
}
""",
            """
export function pluck<T, K extends keyof T>(items: readonly T[], key: K): T[K][] {
  return items.map((item) => item[key]);
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { pluck } from "./solution.js";

test("pluck extracts typed field arrays", () => {
  const rows = [{ id: 1, name: "a" }, { id: 2, name: "b" }];
  assert.deepEqual(pluck(rows, "id"), [1, 2]);
  assert.deepEqual(pluck(rows, "name"), ["a", "b"]);
});
""",
        ),
        _task(
            "ts_gen_02", "generics", "TS2322",
            "Implement type-safe pick<T, K extends keyof T> without any.",
            """
export function pickKeys<T extends object, K extends keyof T>(obj: T, keys: readonly K[]): Pick<T, K> {
  const out: Pick<T, K> = {};
  for (const k of keys) {
    out[k] = obj[k];
  }
  return out;
}
""",
            """
export function pickKeys<T extends object, K extends keyof T>(obj: T, keys: readonly K[]): Pick<T, K> {
  const out = {} as Pick<T, K>;
  for (const k of keys) {
    out[k] = obj[k];
  }
  return out;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { pickKeys } from "./solution.js";

test("pickKeys returns subset of keys", () => {
  const user = { id: 7, name: "ada", role: "admin" };
  assert.deepEqual(pickKeys(user, ["id", "name"]), { id: 7, name: "ada" });
});
""",
        ),
        _task(
            "ts_gen_03", "generics", "TS2344",
            "Group objects by a string-valued property key.",
            """
export function groupBy<T, K extends keyof T>(
  items: readonly T[],
  key: K
): Record<T[K], T[]> {
  const out: Record<string, T[]> = {};
  for (const item of items) {
    const k = String(item[key]);
    const list = out[k];
    if (list) list.push(item);
    else out[k] = [item];
  }
  return out;
}
""",
            """
export function groupBy<T, K extends PropertyKey>(
  items: readonly T[],
  keyFn: (item: T) => K
): Partial<Record<K, T[]>> {
  const out: Partial<Record<K, T[]>> = {};
  for (const item of items) {
    const k = keyFn(item);
    const list = out[k];
    if (list !== undefined) {
      list.push(item);
    } else {
      out[k] = [item];
    }
  }
  return out;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { groupBy } from "./solution.js";

test("groupBy groups items using key selector", () => {
  const items = [
    { lang: "rust", id: 1 },
    { lang: "ts", id: 2 },
    { lang: "rust", id: 3 },
  ];
  const grouped = groupBy(items, (x) => x.lang);
  assert.equal(grouped.rust?.length, 2);
  assert.equal(grouped.ts?.length, 1);
});
""",
        ),
        _task(
            "ts_gen_04", "generics", "TS2339",
            "Constrain generic T to have an id property for indexById.",
            """
export function indexById<T>(items: readonly T[]): Map<string, T> {
  const map = new Map<string, T>();
  for (const item of items) {
    map.set(item.id, item);
  }
  return map;
}
""",
            """
export function indexById<T extends { readonly id: string }>(items: readonly T[]): Map<string, T> {
  const map = new Map<string, T>();
  for (const item of items) {
    map.set(item.id, item);
  }
  return map;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { indexById } from "./solution.js";

test("indexById indexes objects by string id", () => {
  const m = indexById([{ id: "x", n: 1 }, { id: "y", n: 2 }]);
  assert.equal(m.get("x")?.n, 1);
  assert.equal(m.get("y")?.n, 2);
});
""",
        ),
        _task(
            "ts_gen_05", "generics", "TS2322",
            "Implement a generic bounded LRU-style cache with strict get/set types.",
            """
export class MiniCache<K, V> {
  private map = new Map<K, V>();
  constructor(private readonly maxSize: number) {}

  get(key: K): V {
    const val = this.map.get(key);
    if (val !== undefined) {
      this.map.delete(key);
      this.map.set(key, val);
    }
    return val;
  }

  set(key: K, value: V): void {
    if (this.map.has(key)) {
      this.map.delete(key);
    } else if (this.map.size >= this.maxSize) {
      const oldest = this.map.keys().next().value;
      this.map.delete(oldest);
    }
    this.map.set(key, value);
  }
}
""",
            """
export class MiniCache<K, V> {
  private map = new Map<K, V>();
  constructor(private readonly maxSize: number) {}

  get(key: K): V | undefined {
    const val = this.map.get(key);
    if (val !== undefined) {
      this.map.delete(key);
      this.map.set(key, val);
    }
    return val;
  }

  set(key: K, value: V): void {
    if (this.map.has(key)) {
      this.map.delete(key);
    } else if (this.map.size >= this.maxSize) {
      const oldest = this.map.keys().next();
      if (!oldest.done) {
        this.map.delete(oldest.value);
      }
    }
    this.map.set(key, value);
  }
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { MiniCache } from "./solution.js";

test("MiniCache evicts least recently used key", () => {
  const c = new MiniCache<string, number>(2);
  c.set("a", 1);
  c.set("b", 2);
  assert.equal(c.get("a"), 1);
  c.set("c", 3);
  assert.equal(c.get("b"), undefined);
  assert.equal(c.get("a"), 1);
  assert.equal(c.get("c"), 3);
});
""",
        ),
        _task(
            "ts_gen_06", "generics", "TS2345",
            "Zip two arrays of distinct generic types into a tuple array.",
            """
export function zip<A, B>(as: readonly A[], bs: readonly B[]): [A, B][] {
  const len = Math.min(as.length, bs.length);
  const out: [A, B][] = [];
  for (let i = 0; i < len; i++) {
    out.push([as[i], bs[i]]);
  }
  return out;
}
""",
            """
export function zip<A, B>(as: readonly A[], bs: readonly B[]): [A, B][] {
  const len = Math.min(as.length, bs.length);
  const out: [A, B][] = [];
  for (let i = 0; i < len; i++) {
    const a = as[i];
    const b = bs[i];
    if (a !== undefined && b !== undefined) {
      out.push([a, b]);
    }
  }
  return out;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { zip } from "./solution.js";

test("zip pairs elements up to shorter length", () => {
  assert.deepEqual(zip(["a", "b", "c"], [1, 2]), [["a", 1], ["b", 2]]);
  assert.deepEqual(zip([], [1]), []);
});
""",
        ),
        _task(
            "ts_gen_07", "generics", "TS2322",
            "Implement partition<T, U extends T> using a type guard predicate.",
            """
export function partitionByGuard<T, U extends T>(
  items: readonly T[],
  guard: (item: T) => item is U
): [U[], Exclude<T, U>[]] {
  const matched: U[] = [];
  const rest: Exclude<T, U>[] = [];
  for (const item of items) {
    if (guard(item)) {
      matched.push(item);
    } else {
      rest.push(item);
    }
  }
  return [matched, rest];
}
""",
            """
export function partitionByGuard<T, U extends T>(
  items: readonly T[],
  guard: (item: T) => item is U
): [U[], Exclude<T, U>[]] {
  const matched: U[] = [];
  const rest: Exclude<T, U>[] = [];
  for (const item of items) {
    if (guard(item)) {
      matched.push(item);
    } else {
      rest.push(item as Exclude<T, U>);
    }
  }
  return [matched, rest];
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { partitionByGuard } from "./solution.js";

test("partitionByGuard narrows both halves", () => {
  const mixed: (string | number)[] = ["a", 1, "b", 2];
  const [nums, strs] = partitionByGuard(mixed, (x): x is number => typeof x === "number");
  assert.deepEqual(nums, [1, 2]);
  assert.deepEqual(strs, ["a", "b"]);
});
""",
        ),
        _task(
            "ts_gen_08", "generics", "TS2345",
            "Merge two generic records with proper intersection return type.",
            """
export function mergeObjects<A extends object, B extends object>(a: A, b: B): A & B {
  return Object.assign(a, b);
}

export function immutableMerge<A extends Record<string, unknown>, B extends Record<string, unknown>>(
  a: A,
  b: B
): A & B {
  const res: A = { ...a, ...b };
  return res;
}
""",
            """
export function mergeObjects<A extends object, B extends object>(a: A, b: B): A & B {
  return { ...a, ...b };
}

export function immutableMerge<A extends Record<string, unknown>, B extends Record<string, unknown>>(
  a: A,
  b: B
): A & B {
  return { ...a, ...b };
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { mergeObjects, immutableMerge } from "./solution.js";

test("merge helpers combine fields without mutating input", () => {
  const a = { x: 1 };
  const b = { y: "hi" };
  assert.deepEqual(mergeObjects(a, b), { x: 1, y: "hi" });
  assert.deepEqual(a, { x: 1 });
  assert.deepEqual(immutableMerge(a, b), { x: 1, y: "hi" });
});
""",
        ),
        _task(
            "ts_gen_09", "generics", "TS2322",
            "Implement a generic compose2 function preserving input/middle/output types.",
            """
export function compose2<A, B, C>(f: (b: B) => C, g: (a: A) => B): (a: A) => C {
  return (x: A) => g(f(x));
}
""",
            """
export function compose2<A, B, C>(f: (b: B) => C, g: (a: A) => B): (a: A) => C {
  return (x: A) => f(g(x));
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { compose2 } from "./solution.js";

test("compose2 applies g then f", () => {
  const fn = compose2((n: number) => `#${n}`, (s: string) => s.length);
  assert.equal(fn("knurl"), "#5");
});
""",
        ),
        _task(
            "ts_gen_10", "generics", "TS2339",
            "Sort objects by a numeric property key using constrained generics.",
            """
export function sortByNum<T, K extends keyof T>(items: readonly T[], key: K): T[] {
  return [...items].sort((a, b) => a[key] - b[key]);
}
""",
            """
export type NumericKeys<T> = {
  [K in keyof T]: T[K] extends number ? K : never;
}[keyof T];

export function sortByNum<T extends Record<K, number>, K extends NumericKeys<T>>(
  items: readonly T[],
  key: K
): T[] {
  return [...items].sort((a, b) => a[key] - b[key]);
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { sortByNum } from "./solution.js";

test("sortByNum sorts ascending without mutating input", () => {
  const input = [{ name: "b", score: 20 }, { name: "a", score: 5 }, { name: "c", score: 12 }];
  const sorted = sortByNum(input, "score");
  assert.deepEqual(sorted.map((x) => x.name), ["a", "c", "b"]);
  assert.equal(input[0]?.name, "b");
});
""",
        ),
        _task(
            "ts_gen_11", "generics", "TS2322",
            "Implement a generic memoize1 helper with Map caching.",
            """
export function memoize1<K, V>(fn: (arg: K) => V): (arg: K) => V {
  const cache = new Map<K, V>();
  return (arg: K): V => {
    if (cache.has(arg)) {
      return cache.get(arg);
    }
    const res = fn(arg);
    cache.set(arg, res);
    return res;
  };
}
""",
            """
export function memoize1<K, V>(fn: (arg: K) => V): (arg: K) => V {
  const cache = new Map<K, V>();
  return (arg: K): V => {
    if (cache.has(arg)) {
      return cache.get(arg) as V;
    }
    const res = fn(arg);
    cache.set(arg, res);
    return res;
  };
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { memoize1 } from "./solution.js";

test("memoize1 caches computed values including undefined", () => {
  let calls = 0;
  const f = memoize1((n: number) => {
    calls++;
    return n * 2;
  });
  assert.equal(f(4), 8);
  assert.equal(f(4), 8);
  assert.equal(calls, 1);
});
""",
        ),
        _task(
            "ts_gen_12", "generics", "TS2345",
            "Implement a fluent generic Pipeline builder chaining transformations.",
            """
export class Pipeline<T> {
  constructor(private readonly value: T) {}

  pipe<U>(fn: (v: T) => U): Pipeline<T> {
    return new Pipeline(fn(this.value));
  }

  unwrap(): T {
    return this.value;
  }
}
""",
            """
export class Pipeline<T> {
  constructor(private readonly value: T) {}

  pipe<U>(fn: (v: T) => U): Pipeline<U> {
    return new Pipeline(fn(this.value));
  }

  unwrap(): T {
    return this.value;
  }
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { Pipeline } from "./solution.js";

test("Pipeline transforms across types", () => {
  const out = new Pipeline("hello")
    .pipe((s) => s.length)
    .pipe((n) => n * 3)
    .pipe((n) => `val=${n}`)
    .unwrap();
  assert.equal(out, "val=15");
});
""",
        ),
        _task(
            "ts_gen_13", "generics", "TS2322",
            "Deduplicate items by a generic key extractor.",
            """
export function uniqueBy<T, K>(items: readonly T[], keyFn: (x: T) => K): T[] {
  const seen = new Set<string>();
  const out: T[] = [];
  for (const item of items) {
    const k = keyFn(item);
    if (!seen.has(k)) {
      seen.add(k);
      out.push(item);
    }
  }
  return out;
}
""",
            """
export function uniqueBy<T, K>(items: readonly T[], keyFn: (x: T) => K): T[] {
  const seen = new Set<K>();
  const out: T[] = [];
  for (const item of items) {
    const k = keyFn(item);
    if (!seen.has(k)) {
      seen.add(k);
      out.push(item);
    }
  }
  return out;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { uniqueBy } from "./solution.js";

test("uniqueBy preserves first occurrence per key", () => {
  const out = uniqueBy([{ id: 1, v: "a" }, { id: 2, v: "b" }, { id: 1, v: "c" }], (x) => x.id);
  assert.deepEqual(out, [{ id: 1, v: "a" }, { id: 2, v: "b" }]);
});
""",
        ),
        _task(
            "ts_gen_14", "generics", "TS2532",
            "Implement a generic typed EventEmitter map with on/emit under strict null checks.",
            """
export class TypedBus<Events extends Record<string, unknown>> {
  private listeners: { [K in keyof Events]?: ((payload: Events[K]) => void)[] } = {};

  on<K extends keyof Events>(event: K, fn: (payload: Events[K]) => void): void {
    if (!(event in this.listeners)) {
      this.listeners[event] = [];
    }
    this.listeners[event].push(fn);
  }

  emit<K extends keyof Events>(event: K, payload: Events[K]): void {
    const fns = this.listeners[event];
    if (!fns) return;
    for (const fn of fns) {
      fn(payload);
    }
  }
}
""",
            """
export class TypedBus<Events extends Record<string, unknown>> {
  private listeners: { [K in keyof Events]?: ((payload: Events[K]) => void)[] } = {};

  on<K extends keyof Events>(event: K, fn: (payload: Events[K]) => void): void {
    let list = this.listeners[event];
    if (list === undefined) {
      list = [];
      this.listeners[event] = list;
    }
    list.push(fn);
  }

  emit<K extends keyof Events>(event: K, payload: Events[K]): void {
    const fns = this.listeners[event];
    if (fns === undefined) return;
    for (const fn of fns) {
      fn(payload);
    }
  }
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { TypedBus } from "./solution.js";

test("TypedBus delivers strongly typed payloads", () => {
  const bus = new TypedBus<{ ready: number; msg: string }>();
  const seen: string[] = [];
  bus.on("ready", (n) => seen.push(`r:${n}`));
  bus.on("msg", (s) => seen.push(`m:${s}`));
  bus.emit("ready", 200);
  bus.emit("msg", "ok");
  assert.deepEqual(seen, ["r:200", "m:ok"]);
});
""",
        ),
        _task(
            "ts_gen_15", "generics", "TS2322",
            "Chunk an array into fixed-size slices with strict generic types.",
            """
export function chunk<T>(items: readonly T[], size: number): T[][] {
  if (size <= 0) throw new Error("size must be positive");
  const out: T[] = [];
  for (let i = 0; i < items.length; i += size) {
    out.push(items.slice(i, i + size));
  }
  return out;
}
""",
            """
export function chunk<T>(items: readonly T[], size: number): T[][] {
  if (size <= 0) throw new Error("size must be positive");
  const out: T[][] = [];
  for (let i = 0; i < items.length; i += size) {
    out.push(items.slice(i, i + size));
  }
  return out;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { chunk } from "./solution.js";

test("chunk splits array into groups", () => {
  assert.deepEqual(chunk([1, 2, 3, 4, 5], 2), [[1, 2], [3, 4], [5]]);
  assert.deepEqual(chunk([], 3), []);
});
""",
        ),
    ]


def build_advanced_types_tasks() -> list[dict[str, Any]]:
    """15 mapped, conditional, readonly, and template-literal type tasks."""
    return [
        _task(
            "ts_adv_01", "advanced_types", "TS2339",
            "Avoid mutating a readonly array parameter when appending sorted items.",
            """
export function appendSorted(xs: readonly number[], extra: number): number[] {
  xs.push(extra);
  return xs.sort((a, b) => a - b);
}
""",
            """
export function appendSorted(xs: readonly number[], extra: number): number[] {
  return [...xs, extra].sort((a, b) => a - b);
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { appendSorted } from "./solution.js";

test("appendSorted returns new sorted array without mutating input", () => {
  const orig = [10, 2, 7] as const;
  assert.deepEqual(appendSorted(orig, 5), [2, 5, 7, 10]);
  assert.deepEqual(orig, [10, 2, 7]);
});
""",
        ),
        _task(
            "ts_adv_02", "advanced_types", "TS2741",
            "Ensure Record<Severity, number> includes every union member.",
            """
export type Severity = "low" | "medium" | "high" | "critical";

export const SEVERITY_WEIGHTS: Record<Severity, number> = {
  low: 1,
  medium: 2,
  high: 4,
};

export function scoreSeverities(levels: readonly Severity[]): number {
  return levels.reduce((acc, lvl) => acc + SEVERITY_WEIGHTS[lvl], 0);
}
""",
            """
export type Severity = "low" | "medium" | "high" | "critical";

export const SEVERITY_WEIGHTS: Record<Severity, number> = {
  low: 1,
  medium: 2,
  high: 4,
  critical: 8,
};

export function scoreSeverities(levels: readonly Severity[]): number {
  return levels.reduce((acc, lvl) => acc + SEVERITY_WEIGHTS[lvl], 0);
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { scoreSeverities, SEVERITY_WEIGHTS } from "./solution.js";

test("SEVERITY_WEIGHTS covers all severities", () => {
  assert.ok(SEVERITY_WEIGHTS.critical > SEVERITY_WEIGHTS.high);
  assert.equal(scoreSeverities(["low", "high", "critical"]), 1 + 4 + SEVERITY_WEIGHTS.critical);
});
""",
        ),
        _task(
            "ts_adv_03", "advanced_types", "TS2322",
            "Build strongly typed template-literal getter names (`get${Capitalize<K>}`).",
            """
export type Getters<T> = {
  [K in keyof T & string as `get${Capitalize<K>}`]: () => T[K];
};

export interface Profile {
  name: string;
  age: number;
}

export function makeProfileGetters(p: Profile): Getters<Profile> {
  return {
    name: () => p.name,
    age: () => p.age,
  };
}
""",
            """
export type Getters<T> = {
  [K in keyof T & string as `get${Capitalize<K>}`]: () => T[K];
};

export interface Profile {
  name: string;
  age: number;
}

export function makeProfileGetters(p: Profile): Getters<Profile> {
  return {
    getName: () => p.name,
    getAge: () => p.age,
  };
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { makeProfileGetters } from "./solution.js";

test("makeProfileGetters creates capitalized getter methods", () => {
  const g = makeProfileGetters({ name: "ada", age: 36 });
  assert.equal(g.getName(), "ada");
  assert.equal(g.getAge(), 36);
});
""",
        ),
        _task(
            "ts_adv_04", "advanced_types", "TS2322",
            "Preserve exact literal union types using `as const`.",
            """
export type HttpMethod = "GET" | "POST" | "PUT" | "DELETE";

export function allowedMethods(): readonly HttpMethod[] {
  const methods = ["GET", "POST", "DELETE"];
  return methods;
}
""",
            """
export type HttpMethod = "GET" | "POST" | "PUT" | "DELETE";

export function allowedMethods(): readonly HttpMethod[] {
  const methods = ["GET", "POST", "DELETE"] as const;
  return methods;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { allowedMethods } from "./solution.js";

test("allowedMethods returns literal HTTP methods", () => {
  assert.deepEqual(allowedMethods(), ["GET", "POST", "DELETE"]);
});
""",
        ),
        _task(
            "ts_adv_05", "advanced_types", "TS2322",
            "Fix Omit<T, K> return type when stripping sensitive fields.",
            """
export interface Account {
  id: string;
  email: string;
  passwordHash: string;
}

export type PublicAccount = Omit<Account, "passwordHash">;

export function toPublicAccount(acc: Account): PublicAccount {
  return {
    id: acc.id,
    email: acc.email,
    passwordHash: "",
  };
}
""",
            """
export interface Account {
  id: string;
  email: string;
  passwordHash: string;
}

export type PublicAccount = Omit<Account, "passwordHash">;

export function toPublicAccount(acc: Account): PublicAccount {
  return {
    id: acc.id,
    email: acc.email,
  };
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { toPublicAccount } from "./solution.js";

test("toPublicAccount omits passwordHash", () => {
  const pub = toPublicAccount({ id: "u1", email: "a@b.co", passwordHash: "secret" });
  assert.deepEqual(pub, { id: "u1", email: "a@b.co" });
  assert.equal("passwordHash" in pub, false);
});
""",
        ),
        _task(
            "ts_adv_06", "advanced_types", "TS2322",
            "Map object values while preserving key types via mapped type.",
            """
export function mapValues<T extends Record<string, number>, U>(
  obj: T,
  fn: (val: number, key: keyof T) => U
): { [K in keyof T]: U } {
  const out: Record<string, U> = {};
  for (const k of Object.keys(obj) as (keyof T)[]) {
    out[k] = fn(obj[k], k);
  }
  return out;
}
""",
            """
export function mapValues<T extends Record<string, number>, U>(
  obj: T,
  fn: (val: number, key: keyof T) => U
): { [K in keyof T]: U } {
  const out = {} as { [K in keyof T]: U };
  for (const k of Object.keys(obj) as (keyof T)[]) {
    const val = obj[k];
    if (val !== undefined) {
      out[k] = fn(val, k);
    }
  }
  return out;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { mapValues } from "./solution.js";

test("mapValues preserves exact keys", () => {
  const res = mapValues({ a: 2, b: 5 }, (v, k) => `${String(k)}=${v * 10}`);
  assert.deepEqual(res, { a: "a=20", b: "b=50" });
});
""",
        ),
        _task(
            "ts_adv_07", "advanced_types", "TS2322",
            "Fix Readonly<T> mutation attempt when updating immutable state.",
            """
export interface Settings {
  readonly theme: "light" | "dark";
  readonly fontSize: number;
}

export function withTheme(s: Settings, theme: "light" | "dark"): Settings {
  s.theme = theme;
  return s;
}
""",
            """
export interface Settings {
  readonly theme: "light" | "dark";
  readonly fontSize: number;
}

export function withTheme(s: Settings, theme: "light" | "dark"): Settings {
  return { ...s, theme };
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { withTheme } from "./solution.js";

test("withTheme returns updated copy", () => {
  const orig = { theme: "light" as const, fontSize: 14 };
  const next = withTheme(orig, "dark");
  assert.deepEqual(next, { theme: "dark", fontSize: 14 });
  assert.equal(orig.theme, "light");
});
""",
        ),
        _task(
            "ts_adv_08", "advanced_types", "TS2322",
            "Implement Required<T> merger with Partial<T> overrides.",
            """
export interface ServerConfig {
  host?: string;
  port?: number;
  tls?: boolean;
}

export function finalizeConfig(base: Required<ServerConfig>, patch: Partial<ServerConfig>): Required<ServerConfig> {
  return {
    host: patch.host,
    port: patch.port,
    tls: patch.tls,
  };
}
""",
            """
export function finalizeConfig(base: Required<ServerConfig>, patch: Partial<ServerConfig>): Required<ServerConfig> {
  return {
    host: patch.host ?? base.host,
    port: patch.port ?? base.port,
    tls: patch.tls ?? base.tls,
  };
}

export interface ServerConfig {
  host?: string;
  port?: number;
  tls?: boolean;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { finalizeConfig } from "./solution.js";

test("finalizeConfig merges defined overrides only", () => {
  const base = { host: "127.0.0.1", port: 8080, tls: true };
  assert.deepEqual(finalizeConfig(base, { port: 9000, tls: false }), { host: "127.0.0.1", port: 9000, tls: false });
});
""",
        ),
        _task(
            "ts_adv_09", "advanced_types", "TS2322",
            "Construct a template-literal route key matching `/${string}`.",
            """
export type ApiPath = `/${string}`;

export function joinRoute(segment: string): ApiPath {
  const clean = segment.replace(/^\\/+/, "");
  return clean;
}
""",
            """
export type ApiPath = `/${string}`;

export function joinRoute(segment: string): ApiPath {
  const clean = segment.replace(/^\\/+/, "");
  return `/${clean}`;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { joinRoute } from "./solution.js";

test("joinRoute always returns leading slash ApiPath", () => {
  assert.equal(joinRoute("v1/users"), "/v1/users");
  assert.equal(joinRoute("///health"), "/health");
});
""",
        ),
        _task(
            "ts_adv_10", "advanced_types", "TS2322",
            "Return exact tuple type `[number, number]` instead of widened `number[]`.",
            """
export function minMax(nums: readonly number[]): [number, number] | null {
  const first = nums[0];
  if (first === undefined) return null;
  let lo = first;
  let hi = first;
  for (const n of nums) {
    if (n < lo) lo = n;
    if (n > hi) hi = n;
  }
  const res = [lo, hi];
  return res;
}
""",
            """
export function minMax(nums: readonly number[]): [number, number] | null {
  const first = nums[0];
  if (first === undefined) return null;
  let lo = first;
  let hi = first;
  for (const n of nums) {
    if (n < lo) lo = n;
    if (n > hi) hi = n;
  }
  return [lo, hi];
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { minMax } from "./solution.js";

test("minMax returns exact tuple or null", () => {
  assert.equal(minMax([]), null);
  assert.deepEqual(minMax([7, -2, 15, 3]), [-2, 15]);
});
""",
        ),
        _task(
            "ts_adv_11", "advanced_types", "TS2322",
            "Narrow conditional return type using function overloads.",
            """
export type UnwrapArray<T> = T extends readonly (infer U)[] ? U : T;

export function firstOrSelf<T>(input: T): UnwrapArray<T> {
  if (Array.isArray(input)) {
    return input[0];
  }
  return input;
}
""",
            """
export type UnwrapArray<T> = T extends readonly (infer U)[] ? U : T;

export function firstOrSelf<T>(input: readonly [T, ...T[]]): T;
export function firstOrSelf<T>(input: readonly T[]): T | undefined;
export function firstOrSelf<T>(input: T): UnwrapArray<T>;
export function firstOrSelf(input: unknown): unknown {
  if (Array.isArray(input)) {
    return input[0];
  }
  return input;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { firstOrSelf } from "./solution.js";

test("firstOrSelf unwraps arrays or returns scalar", () => {
  const n: number = firstOrSelf([10, 20] as const);
  const s: string = firstOrSelf("knurl");
  assert.equal(n, 10);
  assert.equal(s, "knurl");
});
""",
        ),
        _task(
            "ts_adv_12", "advanced_types", "TS2345",
            "Use `satisfies` so config values stay narrow while validated against a schema.",
            """
export type ColorHex = `#${string}`;

export const PALETTE: Record<string, ColorHex> = {
  accent: "#f97316",
  info: "#38bdf8",
};

export function getAccentHex(): "#f97316" {
  return PALETTE.accent;
}
""",
            """
export type ColorHex = `#${string}`;

export const PALETTE = {
  accent: "#f97316",
  info: "#38bdf8",
} as const satisfies Record<string, ColorHex>;

export function getAccentHex(): "#f97316" {
  return PALETTE.accent;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { PALETTE, getAccentHex } from "./solution.js";

test("PALETTE preserves narrow literal types", () => {
  assert.equal(getAccentHex(), "#f97316");
  assert.equal(PALETTE.info, "#38bdf8");
});
""",
        ),
        _task(
            "ts_adv_13", "advanced_types", "TS2322",
            "Construct a ReadonlyMap from typed entries without widening keys.",
            """
export type Lang = "rust" | "ts" | "go";

export function defaultExtensions(): ReadonlyMap<Lang, string> {
  const pairs = [
    ["rust", ".rs"],
    ["ts", ".ts"],
    ["go", ".go"],
  ];
  return new Map(pairs);
}
""",
            """
export type Lang = "rust" | "ts" | "go";

export function defaultExtensions(): ReadonlyMap<Lang, string> {
  const pairs: readonly (readonly [Lang, string])[] = [
    ["rust", ".rs"],
    ["ts", ".ts"],
    ["go", ".go"],
  ];
  return new Map<Lang, string>(pairs);
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { defaultExtensions } from "./solution.js";

test("defaultExtensions maps each Lang to its extension", () => {
  const m = defaultExtensions();
  assert.equal(m.get("rust"), ".rs");
  assert.equal(m.get("ts"), ".ts");
  assert.equal(m.get("go"), ".go");
});
""",
        ),
        _task(
            "ts_adv_14", "advanced_types", "TS2322",
            "Extract non-null fields with NonNullable<T>.",
            """
export function requireDefined<T>(val: T, name: string): NonNullable<T> {
  if (val === null) {
    throw new Error(`Missing ${name}`);
  }
  return val;
}
""",
            """
export function requireDefined<T>(val: T, name: string): NonNullable<T> {
  if (val === null || val === undefined) {
    throw new Error(`Missing ${name}`);
  }
  return val;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { requireDefined } from "./solution.js";

test("requireDefined narrows away null and undefined", () => {
  assert.equal(requireDefined(0 as number | null | undefined, "count"), 0);
  assert.throws(() => requireDefined(undefined, "token"), /Missing token/);
  assert.throws(() => requireDefined(null, "id"), /Missing id/);
});
""",
        ),
        _task(
            "ts_adv_15", "advanced_types", "TS2322",
            "Use Parameters<F> and ReturnType<F> to wrap a function with call counting.",
            """
export function countCalls<F extends (...args: never[]) => unknown>(
  fn: F
): { call: (...args: Parameters<F>) => ReturnType<F>; count: () => number } {
  let n = 0;
  return {
    call: (...args: Parameters<F>): ReturnType<F> => {
      n++;
      return fn(...args);
    },
    count: () => n,
  };
}
""",
            """
export function countCalls<A extends readonly unknown[], R>(
  fn: (...args: A) => R
): { call: (...args: A) => R; count: () => number } {
  let n = 0;
  return {
    call: (...args: A): R => {
      n++;
      return fn(...args);
    },
    count: () => n,
  };
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { countCalls } from "./solution.js";

test("countCalls preserves parameter and return types", () => {
  const wrapped = countCalls((a: number, b: string) => `${b}:${a}`);
  assert.equal(wrapped.call(7, "x"), "x:7");
  assert.equal(wrapped.call(9, "y"), "y:9");
  assert.equal(wrapped.count(), 2);
});
""",
        ),
    ]


def build_async_error_tasks() -> list[dict[str, Any]]:
    """15 async, Promise, and useUnknownInCatchVariables tasks."""
    return [
        _task(
            "ts_async_01", "async_errors", "TS18046",
            "Narrow `unknown` catch variable cleanly under useUnknownInCatchVariables.",
            """
export function safeParseJson(raw: string): { ok: true; data: unknown } | { ok: false; message: string } {
  try {
    return { ok: true, data: JSON.parse(raw) };
  } catch (err) {
    return { ok: false, message: err.message };
  }
}
""",
            """
export function safeParseJson(raw: string): { ok: true; data: unknown } | { ok: false; message: string } {
  try {
    return { ok: true, data: JSON.parse(raw) };
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : String(err);
    return { ok: false, message };
  }
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { safeParseJson } from "./solution.js";

test("safeParseJson parses valid JSON and formats errors", () => {
  assert.deepEqual(safeParseJson('{"a":1}'), { ok: true, data: { a: 1 } });
  const bad = safeParseJson("{bad");
  assert.equal(bad.ok, false);
  if (!bad.ok) assert.ok(bad.message.length > 0);
});
""",
        ),
        _task(
            "ts_async_02", "async_errors", "TS2339",
            "Separate fulfilled and rejected outcomes from Promise.allSettled.",
            """
export async function partitionSettled<T>(
  promises: readonly Promise<T>[]
): Promise<{ values: T[]; errors: string[] }> {
  const results = await Promise.allSettled(promises);
  const values: T[] = [];
  const errors: string[] = [];
  for (const r of results) {
    if (r.status === "fulfilled") {
      values.push(r.value);
    } else {
      errors.push(r.value instanceof Error ? r.value.message : String(r.reason));
    }
  }
  return { values, errors };
}
""",
            """
export async function partitionSettled<T>(
  promises: readonly Promise<T>[]
): Promise<{ values: T[]; errors: string[] }> {
  const results = await Promise.allSettled(promises);
  const values: T[] = [];
  const errors: string[] = [];
  for (const r of results) {
    if (r.status === "fulfilled") {
      values.push(r.value);
    } else {
      errors.push(r.reason instanceof Error ? r.reason.message : String(r.reason));
    }
  }
  return { values, errors };
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { partitionSettled } from "./solution.js";

test("partitionSettled separates values and error strings", async () => {
  const res = await partitionSettled([
    Promise.resolve(10),
    Promise.reject(new Error("timeout")),
    Promise.resolve(20),
    Promise.reject("raw_fail"),
  ]);
  assert.deepEqual(res, { values: [10, 20], errors: ["timeout", "raw_fail"] });
});
""",
        ),
        _task(
            "ts_async_03", "async_errors", "TS2366",
            "Implement async retry preserving generic return type without missing return.",
            """
export async function retryAsync<T>(fn: () => Promise<T>, maxAttempts: number): Promise<T> {
  if (maxAttempts < 1) throw new Error("maxAttempts must be >= 1");
  for (let i = 1; i <= maxAttempts; i++) {
    try {
      return await fn();
    } catch (err) {
      if (i === maxAttempts) {
        throw err;
      }
    }
  }
}
""",
            """
export async function retryAsync<T>(fn: () => Promise<T>, maxAttempts: number): Promise<T> {
  if (maxAttempts < 1) throw new Error("maxAttempts must be >= 1");
  let lastError: unknown;
  for (let i = 1; i <= maxAttempts; i++) {
    try {
      return await fn();
    } catch (err: unknown) {
      lastError = err;
    }
  }
  throw lastError;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { retryAsync } from "./solution.js";

test("retryAsync retries transient failures and rethrows final error", async () => {
  let n = 0;
  const val = await retryAsync(async () => {
    n++;
    if (n < 3) throw new Error("flaky");
    return "ok";
  }, 3);
  assert.equal(val, "ok");
  await assert.rejects(() => retryAsync(async () => { throw new Error("perm"); }, 2), /perm/);
});
""",
        ),
        _task(
            "ts_async_04", "async_errors", "TS18046",
            "Distinguish custom AppError subclass vs unknown error in async handler.",
            """
export class AppError extends Error {
  constructor(public readonly code: number, message: string) {
    super(message);
  }
}

export async function runSafely<T>(
  fn: () => Promise<T>
): Promise<{ status: number; body: T | string }> {
  try {
    const body = await fn();
    return { status: 200, body };
  } catch (err) {
    if (err.code) {
      return { status: err.code, body: err.message };
    }
    return { status: 500, body: String(err) };
  }
}
""",
            """
export class AppError extends Error {
  constructor(public readonly code: number, message: string) {
    super(message);
  }
}

export async function runSafely<T>(
  fn: () => Promise<T>
): Promise<{ status: number; body: T | string }> {
  try {
    const body = await fn();
    return { status: 200, body };
  } catch (err: unknown) {
    if (err instanceof AppError) {
      return { status: err.code, body: err.message };
    }
    if (err instanceof Error) {
      return { status: 500, body: err.message };
    }
    return { status: 500, body: String(err) };
  }
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { AppError, runSafely } from "./solution.js";

test("runSafely maps AppError and generic errors", async () => {
  assert.deepEqual(await runSafely(async () => 42), { status: 200, body: 42 });
  assert.deepEqual(await runSafely(async () => { throw new AppError(404, "missing"); }), { status: 404, body: "missing" });
  assert.deepEqual(await runSafely(async () => { throw new Error("crash"); }), { status: 500, body: "crash" });
});
""",
        ),
        _task(
            "ts_async_05", "async_errors", "TS2322",
            "Run async mapper sequentially while preserving exact output array type.",
            """
export async function mapSequential<T, U>(
  items: readonly T[],
  fn: (item: T, index: number) => Promise<U>
): Promise<U[]> {
  const out: Promise<U>[] = [];
  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    if (item !== undefined) {
      out.push(fn(item, i));
    }
  }
  return out;
}
""",
            """
export async function mapSequential<T, U>(
  items: readonly T[],
  fn: (item: T, index: number) => Promise<U>
): Promise<U[]> {
  const out: U[] = [];
  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    if (item !== undefined) {
      out.push(await fn(item, i));
    }
  }
  return out;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { mapSequential } from "./solution.js";

test("mapSequential awaits items in order", async () => {
  const order: number[] = [];
  const res = await mapSequential([1, 2, 3], async (x, idx) => {
    order.push(x);
    return x * 10 + idx;
  });
  assert.deepEqual(order, [1, 2, 3]);
  assert.deepEqual(res, [10, 21, 32]);
});
""",
        ),
        _task(
            "ts_async_06", "async_errors", "TS2794",
            "Fix explicit Promise<void> resolve call under strict typing.",
            """
export function delayResult<T>(ms: number, value: T): Promise<T> {
  return new Promise((resolve) => {
    setTimeout(() => {
      resolve();
    }, ms);
  });
}
""",
            """
export function delayResult<T>(ms: number, value: T): Promise<T> {
  return new Promise<T>((resolve) => {
    setTimeout(() => {
      resolve(value);
    }, ms);
  });
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { delayResult } from "./solution.js";

test("delayResult resolves with value", async () => {
  const res = await delayResult(5, "done");
  assert.equal(res, "done");
});
""",
        ),
        _task(
            "ts_async_07", "async_errors", "TS2322",
            "Implement withTimeout<T> returning Promise<T> without leaking timer.",
            """
export async function withTimeout<T>(promise: Promise<T>, ms: number): Promise<T> {
  let timer: ReturnType<typeof setTimeout>;
  const timeout = new Promise<string>((_, reject) => {
    timer = setTimeout(() => reject(new Error("timed out")), ms);
  });
  try {
    return await Promise.race([promise, timeout]);
  } finally {
    clearTimeout(timer);
  }
}
""",
            """
export async function withTimeout<T>(promise: Promise<T>, ms: number): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeout = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new Error("timed out")), ms);
  });
  try {
    return await Promise.race([promise, timeout]);
  } finally {
    if (timer !== undefined) {
      clearTimeout(timer);
    }
  }
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { withTimeout } from "./solution.js";

test("withTimeout resolves fast promises and rejects slow ones", async () => {
  assert.equal(await withTimeout(Promise.resolve(7), 50), 7);
  const slow = new Promise<number>((r) => setTimeout(() => r(1), 200));
  await assert.rejects(() => withTimeout(slow, 15), /timed out/);
});
""",
        ),
        _task(
            "ts_async_08", "async_errors", "TS2345",
            "Collect async iterable elements into a typed array.",
            """
export async function collectAsync<T>(gen: AsyncIterable<T>, limit: number): Promise<T[]> {
  const out: T[] = [];
  for (const item of gen) {
    out.push(item);
    if (out.length >= limit) break;
  }
  return out;
}
""",
            """
export async function collectAsync<T>(gen: AsyncIterable<T>, limit: number): Promise<T[]> {
  if (limit <= 0) return [];
  const out: T[] = [];
  for await (const item of gen) {
    out.push(item);
    if (out.length >= limit) break;
  }
  return out;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { collectAsync } from "./solution.js";

test("collectAsync takes up to limit items", async () => {
  async function* nums() {
    yield 1;
    yield 2;
    yield 3;
    yield 4;
  }
  assert.deepEqual(await collectAsync(nums(), 3), [1, 2, 3]);
  assert.deepEqual(await collectAsync(nums(), 0), []);
});
""",
        ),
        _task(
            "ts_async_09", "async_errors", "TS2322",
            "Implement bounded concurrency async map preserving input order.",
            """
export async function mapConcurrent<T, U>(
  items: readonly T[],
  concurrency: number,
  fn: (item: T) => Promise<U>
): Promise<U[]> {
  const results: U[] = new Array(items.length);
  let nextIdx = 0;

  async function worker(): Promise<void> {
    while (nextIdx < items.length) {
      const i = nextIdx++;
      results[i] = await fn(items[i]);
    }
  }

  const count = Math.max(1, Math.min(concurrency, items.length));
  await Promise.all(Array.from({ length: count }, () => worker()));
  return results;
}
""",
            """
export async function mapConcurrent<T, U>(
  items: readonly T[],
  concurrency: number,
  fn: (item: T) => Promise<U>
): Promise<U[]> {
  const results = new Array<U>(items.length);
  let nextIdx = 0;

  async function worker(): Promise<void> {
    while (nextIdx < items.length) {
      const i = nextIdx++;
      const item = items[i];
      if (item !== undefined) {
        results[i] = await fn(item);
      }
    }
  }

  const count = Math.max(1, Math.min(concurrency, items.length));
  await Promise.all(Array.from({ length: count }, () => worker()));
  return results;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { mapConcurrent } from "./solution.js";

test("mapConcurrent preserves order under concurrency cap", async () => {
  const res = await mapConcurrent([3, 1, 2], 2, async (x) => x * 5);
  assert.deepEqual(res, [15, 5, 10]);
});
""",
        ),
        _task(
            "ts_async_10", "async_errors", "TS2339",
            "Extract nested `cause` chain from unknown caught error safely.",
            """
export function errorChain(err: unknown): string[] {
  const msgs: string[] = [];
  let curr: unknown = err;
  while (curr !== undefined && curr !== null) {
    msgs.push(curr.message);
    curr = curr.cause;
  }
  return msgs;
}
""",
            """
export function errorChain(err: unknown): string[] {
  const msgs: string[] = [];
  let curr: unknown = err;
  while (curr !== undefined && curr !== null) {
    if (curr instanceof Error) {
      msgs.push(curr.message);
      curr = curr.cause;
    } else {
      msgs.push(String(curr));
      break;
    }
  }
  return msgs;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { errorChain } from "./solution.js";

test("errorChain walks Error.cause chain", () => {
  const root = new Error("disk full");
  const top = new Error("write failed", { cause: root });
  assert.deepEqual(errorChain(top), ["write failed", "disk full"]);
  assert.deepEqual(errorChain("oops"), ["oops"]);
});
""",
        ),
        _task(
            "ts_async_11", "async_errors", "TS2322",
            "Coalesce duplicate in-flight async requests by key.",
            """
export class FlightCoalescer<T> {
  private inflight = new Map<string, Promise<T>>();

  run(key: string, factory: () => Promise<T>): Promise<T> {
    if (this.inflight.has(key)) {
      return this.inflight.get(key);
    }
    const p = factory().finally(() => {
      this.inflight.delete(key);
    });
    this.inflight.set(key, p);
    return p;
  }
}
""",
            """
export class FlightCoalescer<T> {
  private inflight = new Map<string, Promise<T>>();

  run(key: string, factory: () => Promise<T>): Promise<T> {
    const existing = this.inflight.get(key);
    if (existing !== undefined) {
      return existing;
    }
    const p = factory().finally(() => {
      this.inflight.delete(key);
    });
    this.inflight.set(key, p);
    return p;
  }
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { FlightCoalescer } from "./solution.js";

test("FlightCoalescer deduplicates concurrent calls per key", async () => {
  const fc = new FlightCoalescer<number>();
  let starts = 0;
  const factory = () => {
    starts++;
    return new Promise<number>((r) => setTimeout(() => r(99), 10));
  };
  const [a, b] = await Promise.all([fc.run("k", factory), fc.run("k", factory)]);
  assert.equal(a, 99);
  assert.equal(b, 99);
  assert.equal(starts, 1);
});
""",
        ),
        _task(
            "ts_async_12", "async_errors", "TS2322",
            "Resolve first successful promise or aggregate error messages cleanly.",
            """
export async function firstSuccess<T>(tasks: readonly (() => Promise<T>)[]): Promise<T> {
  const errs: string[] = [];
  for (const t of tasks) {
    try {
      return await t();
    } catch (e) {
      errs.push(e.message);
    }
  }
  throw new Error(`All failed: ${errs.join("; ")}`);
}
""",
            """
export async function firstSuccess<T>(tasks: readonly (() => Promise<T>)[]): Promise<T> {
  const errs: string[] = [];
  for (const t of tasks) {
    try {
      return await t();
    } catch (e: unknown) {
      errs.push(e instanceof Error ? e.message : String(e));
    }
  }
  throw new Error(`All failed: ${errs.join("; ")}`);
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { firstSuccess } from "./solution.js";

test("firstSuccess returns first ok or aggregates failures", async () => {
  const val = await firstSuccess([
    async () => { throw new Error("e1"); },
    async () => "winner",
  ]);
  assert.equal(val, "winner");
  await assert.rejects(
    () => firstSuccess([async () => { throw new Error("a"); }, async () => { throw "b"; }]),
    /a; b/
  );
});
""",
        ),
        _task(
            "ts_async_13", "async_errors", "TS2345",
            "Await a tuple of heterogeneous promises with Promise.all.",
            """
export async function fetchDashboard(
  getUser: () => Promise<{ name: string }>,
  getCount: () => Promise<number>
): Promise<string> {
  const [user, count] = Promise.all([getUser(), getCount()]);
  return `${user.name}:${count}`;
}
""",
            """
export async function fetchDashboard(
  getUser: () => Promise<{ name: string }>,
  getCount: () => Promise<number>
): Promise<string> {
  const [user, count] = await Promise.all([getUser(), getCount()]);
  return `${user.name}:${count}`;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { fetchDashboard } from "./solution.js";

test("fetchDashboard formats resolved tuple", async () => {
  const res = await fetchDashboard(async () => ({ name: "knurl" }), async () => 14);
  assert.equal(res, "knurl:14");
});
""",
        ),
        _task(
            "ts_async_14", "async_errors", "TS2322",
            "Handle AbortSignal cancellation cleanly inside an async step runner.",
            """
export async function runSteps(
  steps: readonly (() => Promise<number>)[],
  signal?: AbortSignal
): Promise<number> {
  let sum = 0;
  for (const step of steps) {
    if (signal.aborted) {
      throw new Error("aborted");
    }
    sum += await step();
  }
  return sum;
}
""",
            """
export async function runSteps(
  steps: readonly (() => Promise<number>)[],
  signal?: AbortSignal
): Promise<number> {
  let sum = 0;
  for (const step of steps) {
    if (signal?.aborted) {
      throw new Error("aborted");
    }
    sum += await step();
  }
  return sum;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { runSteps } from "./solution.js";

test("runSteps sums steps and honors AbortSignal", async () => {
  assert.equal(await runSteps([async () => 2, async () => 5]), 7);
  const ac = new AbortController();
  ac.abort();
  await assert.rejects(() => runSteps([async () => 1], ac.signal), /aborted/);
});
""",
        ),
        _task(
            "ts_async_15", "async_errors", "TS2322",
            "Type an async reducer returning Promise<Acc>.",
            """
export async function reduceAsync<T, Acc>(
  items: readonly T[],
  init: Acc,
  fn: (acc: Acc, item: T) => Promise<Acc>
): Promise<Acc> {
  let acc = init;
  for (const item of items) {
    acc = fn(acc, item);
  }
  return acc;
}
""",
            """
export async function reduceAsync<T, Acc>(
  items: readonly T[],
  init: Acc,
  fn: (acc: Acc, item: T) => Promise<Acc>
): Promise<Acc> {
  let acc = init;
  for (const item of items) {
    acc = await fn(acc, item);
  }
  return acc;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { reduceAsync } from "./solution.js";

test("reduceAsync folds asynchronously", async () => {
  const res = await reduceAsync([2, 3, 4], 1, async (acc, x) => acc * x);
  assert.equal(res, 24);
});
""",
        ),
    ]


def build_multifile_contract_tasks() -> list[dict[str, Any]]:
    """15 multi-file module & interface contract tasks with read-only extra_files."""
    return [
        _task(
            "ts_mf_01", "multifile_contracts", "TS2420",
            "Implement imported Store<T> interface from types.ts cleanly.",
            """
import type { Store } from "./types.js";

export class MemoryStore<T> implements Store<T> {
  private map = new Map<string, T>();

  put(key: string, value: T): void {
    this.map.set(key, value);
  }

  get(key: string): T {
    return this.map.get(key);
  }
}
""",
            """
import type { Store } from "./types.js";

export class MemoryStore<T> implements Store<T> {
  private map = new Map<string, T>();

  put(key: string, value: T): void {
    this.map.set(key, value);
  }

  get(key: string): T | undefined {
    return this.map.get(key);
  }

  delete(key: string): boolean {
    return this.map.delete(key);
  }
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { MemoryStore } from "./solution.js";

test("MemoryStore satisfies Store<T>", () => {
  const s = new MemoryStore<number>();
  s.put("a", 10);
  assert.equal(s.get("a"), 10);
  assert.equal(s.delete("a"), true);
  assert.equal(s.get("a"), undefined);
});
""",
            extra_files={
                "types.ts": """
export interface Store<T> {
  put(key: string, value: T): void;
  get(key: string): T | undefined;
  delete(key: string): boolean;
}
"""
            },
        ),
        _task(
            "ts_mf_02", "multifile_contracts", "TS2345",
            "Respect branded UserId / OrderId types imported from ids.ts.",
            """
import { makeOrderId, makeUserId, type OrderId, type UserId } from "./ids.js";

export interface Receipt {
  userId: UserId;
  orderId: OrderId;
}

export function createReceipt(rawUser: string, rawOrder: string): Receipt {
  return {
    userId: makeOrderId(rawUser),
    orderId: makeUserId(rawOrder),
  };
}
""",
            """
import { makeOrderId, makeUserId, type OrderId, type UserId } from "./ids.js";

export interface Receipt {
  userId: UserId;
  orderId: OrderId;
}

export function createReceipt(rawUser: string, rawOrder: string): Receipt {
  return {
    userId: makeUserId(rawUser),
    orderId: makeOrderId(rawOrder),
  };
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { createReceipt } from "./solution.js";

test("createReceipt brands userId and orderId properly", () => {
  const r = createReceipt("u_1", "o_9");
  assert.equal(r.userId, "u_1");
  assert.equal(r.orderId, "o_9");
});
""",
            extra_files={
                "ids.ts": """
declare const userBrand: unique symbol;
declare const orderBrand: unique symbol;
export type UserId = string & { readonly [userBrand]: true };
export type OrderId = string & { readonly [orderBrand]: true };
export function makeUserId(id: string): UserId { return id as UserId; }
export function makeOrderId(id: string): OrderId { return id as OrderId; }
"""
            },
        ),
        _task(
            "ts_mf_03", "multifile_contracts", "TS2322",
            "Satisfy imported Handler<Req, Res> contract from router.ts.",
            """
import type { Handler, HttpResponse } from "./router.js";

export interface EchoReq {
  message: string;
}

export const echoHandler: Handler<EchoReq, string> = async (req): Promise<HttpResponse<string>> => {
  return {
    statusCode: 200,
    payload: req.message.toUpperCase(),
  };
};
""",
            """
import type { Handler, HttpResponse } from "./router.js";

export interface EchoReq {
  message: string;
}

export const echoHandler: Handler<EchoReq, string> = async (req): Promise<HttpResponse<string>> => {
  return {
    status: 200,
    body: req.message.toUpperCase(),
  };
};
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { echoHandler } from "./solution.js";

test("echoHandler returns HttpResponse<string>", async () => {
  const res = await echoHandler({ message: "knurl" });
  assert.deepEqual(res, { status: 200, body: "KNURL" });
});
""",
            extra_files={
                "router.ts": """
export interface HttpResponse<T> {
  status: number;
  body: T;
}
export type Handler<Req, Res> = (req: Req) => Promise<HttpResponse<Res>>;
"""
            },
        ),
        _task(
            "ts_mf_04", "multifile_contracts", "TS2305",
            "Fix mismatched named import and return shape against schema.ts.",
            """
import { buildSummary, type MetricSample } from "./schema.js";

export function summarizeLatency(samples: readonly MetricSample[]): string {
  const s = buildSummary(samples);
  return `${s.count}:${s.maxMs}`;
}
""",
            """
import { computeStats, type MetricSample } from "./schema.js";

export function summarizeLatency(samples: readonly MetricSample[]): string {
  const s = computeStats(samples);
  return `${s.count}:${s.maxMs}`;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { summarizeLatency } from "./solution.js";

test("summarizeLatency delegates to computeStats", () => {
  assert.equal(summarizeLatency([{ name: "a", ms: 12 }, { name: "b", ms: 40 }]), "2:40");
  assert.equal(summarizeLatency([]), "0:0");
});
""",
            extra_files={
                "schema.ts": """
export interface MetricSample { name: string; ms: number; }
export interface Stats { count: number; maxMs: number; }
export function computeStats(samples: readonly MetricSample[]): Stats {
  let maxMs = 0;
  for (const s of samples) {
    if (s.ms > maxMs) maxMs = s.ms;
  }
  return { count: samples.length, maxMs };
}
"""
            },
        ),
        _task(
            "ts_mf_05", "multifile_contracts", "TS2741",
            "Return complete AuditRecord matching audit.ts.",
            """
import type { AuditRecord } from "./audit.js";

export function makeAudit(actor: string, action: string): AuditRecord {
  return {
    actor,
    action,
    ok: true,
  };
}
""",
            """
import type { AuditRecord } from "./audit.js";

export function makeAudit(actor: string, action: string): AuditRecord {
  return {
    actor,
    action,
    ok: true,
    timestampMs: Date.now(),
  };
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { makeAudit } from "./solution.js";

test("makeAudit populates required AuditRecord fields", () => {
  const r = makeAudit("cli", "fix");
  assert.equal(r.actor, "cli");
  assert.equal(r.action, "fix");
  assert.equal(r.ok, true);
  assert.equal(typeof r.timestampMs, "number");
});
""",
            extra_files={
                "audit.ts": """
export interface AuditRecord {
  actor: string;
  action: string;
  ok: boolean;
  timestampMs: number;
}
"""
            },
        ),
        _task(
            "ts_mf_06", "multifile_contracts", "TS2322",
            "Implement Plugin interface from plugin.ts with strict readonly capabilities.",
            """
import type { Plugin, PluginContext } from "./plugin.js";

export const upperPlugin: Plugin = {
  name: "upper",
  version: 1,
  run(ctx: PluginContext): string {
    return ctx.input.toUpperCase();
  },
};
""",
            """
import type { Plugin, PluginContext } from "./plugin.js";

export const upperPlugin: Plugin = {
  name: "upper",
  version: "1.0.0",
  run(ctx: PluginContext): string {
    return ctx.input.toUpperCase();
  },
};
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { upperPlugin } from "./solution.js";

test("upperPlugin implements Plugin contract", () => {
  assert.equal(upperPlugin.name, "upper");
  assert.equal(typeof upperPlugin.version, "string");
  assert.equal(upperPlugin.run({ input: "abc" }), "ABC");
});
""",
            extra_files={
                "plugin.ts": """
export interface PluginContext { readonly input: string; }
export interface Plugin {
  readonly name: string;
  readonly version: string;
  run(ctx: PluginContext): string;
}
"""
            },
        ),
        _task(
            "ts_mf_07", "multifile_contracts", "TS2345",
            "Register a task into Registry from registry.ts matching exact generic payload.",
            """
import { Registry, type TaskDef } from "./registry.js";

export function buildDefaultRegistry(): Registry {
  const reg = new Registry();
  const task: TaskDef = {
    id: "ping",
    timeoutMs: "500",
    execute: () => "pong",
  };
  reg.register(task);
  return reg;
}
""",
            """
import { Registry, type TaskDef } from "./registry.js";

export function buildDefaultRegistry(): Registry {
  const reg = new Registry();
  const task: TaskDef = {
    id: "ping",
    timeoutMs: 500,
    execute: () => "pong",
  };
  reg.register(task);
  return reg;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { buildDefaultRegistry } from "./solution.js";

test("buildDefaultRegistry registers ping task", () => {
  const reg = buildDefaultRegistry();
  assert.equal(reg.run("ping"), "pong");
});
""",
            extra_files={
                "registry.ts": """
export interface TaskDef {
  id: string;
  timeoutMs: number;
  execute: () => string;
}
export class Registry {
  private tasks = new Map<string, TaskDef>();
  register(t: TaskDef): void { this.tasks.set(t.id, t); }
  run(id: string): string {
    const t = this.tasks.get(id);
    if (!t) throw new Error(`Unknown task ${id}`);
    return t.execute();
  }
}
"""
            },
        ),
        _task(
            "ts_mf_08", "multifile_contracts", "TS2322",
            "Adapt legacy UserRow from legacy.ts into canonical UserDto from dto.ts.",
            """
import type { LegacyUser } from "./legacy.js";
import type { UserDto } from "./dto.js";

export function adaptUser(row: LegacyUser): UserDto {
  return {
    id: row.user_id,
    fullName: `${row.first_name} ${row.last_name}`,
    active: row.is_active,
  };
}
""",
            """
import type { LegacyUser } from "./legacy.js";
import type { UserDto } from "./dto.js";

export function adaptUser(row: LegacyUser): UserDto {
  return {
    id: String(row.user_id),
    fullName: `${row.first_name} ${row.last_name}`,
    active: row.is_active === 1,
  };
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { adaptUser } from "./solution.js";

test("adaptUser converts numeric id and 0/1 flag", () => {
  assert.deepEqual(
    adaptUser({ user_id: 42, first_name: "Ada", last_name: "Lovelace", is_active: 1 }),
    { id: "42", fullName: "Ada Lovelace", active: true }
  );
  assert.equal(adaptUser({ user_id: 7, first_name: "A", last_name: "B", is_active: 0 }).active, false);
});
""",
            extra_files={
                "legacy.ts": """
export interface LegacyUser {
  user_id: number;
  first_name: string;
  last_name: string;
  is_active: 0 | 1;
}
""",
                "dto.ts": """
export interface UserDto {
  id: string;
  fullName: string;
  active: boolean;
}
""",
            },
        ),
        _task(
            "ts_mf_09", "multifile_contracts", "TS2339",
            "Consume discriminated Message union imported from protocol.ts.",
            """
import type { WireMessage } from "./protocol.js";

export function handleWire(msg: WireMessage): string {
  switch (msg.type) {
    case "hello":
      return `hi:${msg.client}`;
    case "ping":
      return `pong:${msg.seq}`;
    case "bye":
      return `bye:${msg.seq}`;
  }
}
""",
            """
import type { WireMessage } from "./protocol.js";

export function handleWire(msg: WireMessage): string {
  switch (msg.type) {
    case "hello":
      return `hi:${msg.client}`;
    case "ping":
      return `pong:${msg.seq}`;
    case "bye":
      return `bye:${msg.reason}`;
  }
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { handleWire } from "./solution.js";

test("handleWire handles all WireMessage variants", () => {
  assert.equal(handleWire({ type: "hello", client: "cli" }), "hi:cli");
  assert.equal(handleWire({ type: "ping", seq: 3 }), "pong:3");
  assert.equal(handleWire({ type: "bye", reason: "done" }), "bye:done");
});
""",
            extra_files={
                "protocol.ts": """
export type WireMessage =
  | { type: "hello"; client: string }
  | { type: "ping"; seq: number }
  | { type: "bye"; reason: string };
"""
            },
        ),
        _task(
            "ts_mf_10", "multifile_contracts", "TS2416",
            "Fix method override return type in subclass extending BaseParser from parser.ts.",
            """
import { BaseParser, type ParseOutput } from "./parser.js";

export class IntParser extends BaseParser<number> {
  parse(raw: string): number {
    const n = Number.parseInt(raw, 10);
    if (Number.isNaN(n)) return 0;
    return n;
  }
}
""",
            """
import { BaseParser, type ParseOutput } from "./parser.js";

export class IntParser extends BaseParser<number> {
  parse(raw: string): ParseOutput<number> {
    const n = Number.parseInt(raw, 10);
    if (Number.isNaN(n)) {
      return { ok: false, error: `Invalid integer: ${raw}` };
    }
    return { ok: true, value: n };
  }
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { IntParser } from "./solution.js";

test("IntParser returns ParseOutput<number>", () => {
  const p = new IntParser();
  assert.deepEqual(p.parse("42"), { ok: true, value: 42 });
  const bad = p.parse("xyz");
  assert.equal(bad.ok, false);
});
""",
            extra_files={
                "parser.ts": """
export type ParseOutput<T> = { ok: true; value: T } | { ok: false; error: string };
export abstract class BaseParser<T> {
  abstract parse(raw: string): ParseOutput<T>;
}
"""
            },
        ),
        _task(
            "ts_mf_11", "multifile_contracts", "TS2345",
            "Pass typed comparator and filter to QueryEngine from engine.ts.",
            """
import { QueryEngine, type Doc } from "./engine.js";

export function topTagged(docs: readonly Doc[], tag: string, k: number): string[] {
  const engine = new QueryEngine(docs);
  return engine.topK((d) => d.tags.includes(tag), k).map((d) => d.title);
}
""",
            """
import { QueryEngine, type Doc } from "./engine.js";

export function topTagged(docs: readonly Doc[], tag: string, k: number): string[] {
  const engine = new QueryEngine(docs);
  return engine.topK({ predicate: (d) => d.tags.includes(tag), limit: k }).map((d) => d.title);
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { topTagged } from "./solution.js";

test("topTagged filters and limits docs by score", () => {
  const docs = [
    { title: "low", score: 1, tags: ["ts"] },
    { title: "high", score: 10, tags: ["ts", "rust"] },
    { title: "mid", score: 5, tags: ["ts"] },
  ];
  assert.deepEqual(topTagged(docs, "ts", 2), ["high", "mid"]);
});
""",
            extra_files={
                "engine.ts": """
export interface Doc { title: string; score: number; tags: readonly string[]; }
export interface QueryOptions { predicate: (d: Doc) => boolean; limit: number; }
export class QueryEngine {
  constructor(private readonly docs: readonly Doc[]) {}
  topK(opts: QueryOptions): Doc[] {
    return this.docs
      .filter(opts.predicate)
      .sort((a, b) => b.score - a.score)
      .slice(0, opts.limit);
  }
}
"""
            },
        ),
        _task(
            "ts_mf_12", "multifile_contracts", "TS2322",
            "Match imported PolicyResult union from authz.ts.",
            """
import type { Principal, PolicyResult } from "./authz.js";

export function checkAdmin(p: Principal): PolicyResult {
  if (p.roles.includes("admin")) {
    return { allowed: true };
  }
  return { allowed: false };
}
""",
            """
import type { Principal, PolicyResult } from "./authz.js";

export function checkAdmin(p: Principal): PolicyResult {
  if (p.roles.includes("admin")) {
    return { allowed: true };
  }
  return { allowed: false, reason: "missing admin role" };
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { checkAdmin } from "./solution.js";

test("checkAdmin returns PolicyResult with deny reason", () => {
  assert.deepEqual(checkAdmin({ id: "1", roles: ["admin"] }), { allowed: true });
  const denied = checkAdmin({ id: "2", roles: ["viewer"] });
  assert.equal(denied.allowed, false);
  if (!denied.allowed) assert.ok(denied.reason.length > 0);
});
""",
            extra_files={
                "authz.ts": """
export interface Principal { id: string; roles: readonly string[]; }
export type PolicyResult = { allowed: true } | { allowed: false; reason: string };
"""
            },
        ),
        _task(
            "ts_mf_13", "multifile_contracts", "TS2322",
            "Construct a valid SchedulerJob from scheduler.ts with strict literal cadence.",
            """
import type { SchedulerJob } from "./scheduler.js";

export function makeBackupJob(target: string): SchedulerJob {
  const cadence = "daily";
  return {
    name: `backup-${target}`,
    cadence: "weekly",
    enabled: "yes",
  };
}
""",
            """
import type { SchedulerJob } from "./scheduler.js";

export function makeBackupJob(target: string): SchedulerJob {
  return {
    name: `backup-${target}`,
    cadence: "daily",
    enabled: true,
  };
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { makeBackupJob } from "./solution.js";

test("makeBackupJob matches SchedulerJob schema", () => {
  assert.deepEqual(makeBackupJob("db"), { name: "backup-db", cadence: "daily", enabled: true });
});
""",
            extra_files={
                "scheduler.ts": """
export type Cadence = "hourly" | "daily" | "weekly";
export interface SchedulerJob {
  name: string;
  cadence: Cadence;
  enabled: boolean;
}
"""
            },
        ),
        _task(
            "ts_mf_14", "multifile_contracts", "TS2345",
            "Invoke generic Serializer<T> from codec.ts with matching encode/decode pair.",
            """
import { roundTrip, type Serializer } from "./codec.js";

export interface Point2D { x: number; y: number }

const pointCodec: Serializer<Point2D> = {
  encode: (p) => `${p.x},${p.y}`,
  decode: (s) => {
    const [xs, ys] = s.split(",");
    return { x: Number(xs), y: Number(ys) };
  },
};

export function clonePoint(p: Point2D): Point2D {
  return roundTrip(pointCodec, `${p.x},${p.y}`);
}
""",
            """
import { roundTrip, type Serializer } from "./codec.js";

export interface Point2D { x: number; y: number }

const pointCodec: Serializer<Point2D> = {
  encode: (p) => `${p.x},${p.y}`,
  decode: (s) => {
    const [xs, ys] = s.split(",");
    return { x: Number(xs), y: Number(ys) };
  },
};

export function clonePoint(p: Point2D): Point2D {
  return roundTrip(pointCodec, p);
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { clonePoint } from "./solution.js";

test("clonePoint round-trips through codec", () => {
  assert.deepEqual(clonePoint({ x: 3, y: -7 }), { x: 3, y: -7 });
});
""",
            extra_files={
                "codec.ts": """
export interface Serializer<T> {
  encode(value: T): string;
  decode(raw: string): T;
}
export function roundTrip<T>(codec: Serializer<T>, value: T): T {
  return codec.decode(codec.encode(value));
}
"""
            },
        ),
        _task(
            "ts_mf_15", "multifile_contracts", "TS2322",
            "Compose two imported modules (pricing.ts and currency.ts) preserving Money type.",
            """
import { formatMoney, type Money } from "./currency.js";
import { applyTax } from "./pricing.js";

export function checkoutLabel(amountCents: number, taxRate: number): string {
  const taxed: Money = applyTax(amountCents, taxRate);
  return formatMoney(taxed);
}
""",
            """
import { formatMoney, type Money } from "./currency.js";
import { applyTax } from "./pricing.js";

export function checkoutLabel(amountCents: number, taxRate: number): string {
  const taxed: Money = applyTax({ cents: amountCents, currency: "USD" }, taxRate);
  return formatMoney(taxed);
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { checkoutLabel } from "./solution.js";

test("checkoutLabel formats taxed USD money", () => {
  assert.equal(checkoutLabel(1000, 0.1), "$11.00");
});
""",
            extra_files={
                "currency.ts": """
export interface Money { cents: number; currency: "USD"; }
export function formatMoney(m: Money): string {
  return `$${(m.cents / 100).toFixed(2)}`;
}
""",
                "pricing.ts": """
import type { Money } from "./currency.js";
export function applyTax(m: Money, rate: number): Money {
  return { cents: Math.round(m.cents * (1 + rate)), currency: m.currency };
}
""",
            },
        ),
    ]


def build_guards_overload_tasks() -> list[dict[str, Any]]:
    """15 type guards, assertion functions, unknown validation, and overload tasks."""
    return [
        _task(
            "ts_guard_01", "guards_overloads", "TS2339",
            "Validate unknown JSON payload into typed Metric via a custom type guard.",
            """
export interface Metric {
  name: string;
  value: number;
}

export function isMetric(x: unknown): boolean {
  return (
    typeof x === "object" &&
    x !== null &&
    "name" in x &&
    "value" in x &&
    typeof x.name === "string" &&
    typeof x.value === "number"
  );
}

export function extractMetrics(raw: readonly unknown[]): Metric[] {
  return raw.filter(isMetric);
}
""",
            """
export interface Metric {
  name: string;
  value: number;
}

export function isMetric(x: unknown): x is Metric {
  if (typeof x !== "object" || x === null) return false;
  const rec = x as Record<string, unknown>;
  return typeof rec.name === "string" && typeof rec.value === "number";
}

export function extractMetrics(raw: readonly unknown[]): Metric[] {
  return raw.filter(isMetric);
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { isMetric, extractMetrics } from "./solution.js";

test("isMetric narrows unknown payloads safely", () => {
  assert.equal(isMetric({ name: "cpu", value: 42 }), true);
  assert.equal(isMetric({ name: "cpu", value: "42" }), false);
  assert.equal(isMetric(null), false);
  assert.deepEqual(extractMetrics([null, { name: "ok", value: 1 }, 5]), [{ name: "ok", value: 1 }]);
});
""",
        ),
        _task(
            "ts_guard_02", "guards_overloads", "TS2775",
            "Fix TS2775 explicit type annotation requirement on an arrow assertion function.",
            """
export const assertNonEmptyString = (val: unknown, label: string): asserts val is string => {
  if (typeof val !== "string" || val.length === 0) {
    throw new Error(`${label} must be a non-empty string`);
  }
};

export function greet(rawName: unknown): string {
  assertNonEmptyString(rawName, "name");
  return `Hello, ${rawName.trim()}!`;
}
""",
            """
export function assertNonEmptyString(val: unknown, label: string): asserts val is string {
  if (typeof val !== "string" || val.length === 0) {
    throw new Error(`${label} must be a non-empty string`);
  }
}

export function greet(rawName: unknown): string {
  assertNonEmptyString(rawName, "name");
  return `Hello, ${rawName.trim()}!`;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { assertNonEmptyString, greet } from "./solution.js";

test("assertNonEmptyString narrows unknown to string", () => {
  assert.equal(greet(" Ada "), "Hello, Ada!");
  assert.throws(() => assertNonEmptyString("", "name"), /non-empty/);
  assert.throws(() => assertNonEmptyString(123, "name"), /non-empty/);
});
""",
        ),
        _task(
            "ts_guard_03", "guards_overloads", "TS2394",
            "Fix incompatible function overload implementation signature.",
            """
export function parseFlag(input: boolean): boolean;
export function parseFlag(input: string): boolean;
export function parseFlag(input: string): boolean {
  if (typeof input === "boolean") return input;
  return input.toLowerCase() === "true" || input === "1";
}
""",
            """
export function parseFlag(input: boolean): boolean;
export function parseFlag(input: string): boolean;
export function parseFlag(input: string | boolean): boolean {
  if (typeof input === "boolean") return input;
  return input.toLowerCase() === "true" || input === "1";
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { parseFlag } from "./solution.js";

test("parseFlag handles booleans and strings", () => {
  assert.equal(parseFlag(true), true);
  assert.equal(parseFlag(false), false);
  assert.equal(parseFlag("TRUE"), true);
  assert.equal(parseFlag("1"), true);
  assert.equal(parseFlag("false"), false);
});
""",
        ),
        _task(
            "ts_guard_04", "guards_overloads", "TS2322",
            "Fix overloaded `repeat` function returning string for string and T[] for array.",
            """
export function repeat(value: string, times: number): string;
export function repeat<T>(value: readonly T[], times: number): T[];
export function repeat<T>(value: string | readonly T[], times: number): string {
  if (typeof value === "string") {
    return value.repeat(times);
  }
  const out: T[] = [];
  for (let i = 0; i < times; i++) {
    out.push(...value);
  }
  return out;
}
""",
            """
export function repeat(value: string, times: number): string;
export function repeat<T>(value: readonly T[], times: number): T[];
export function repeat<T>(value: string | readonly T[], times: number): string | T[] {
  if (typeof value === "string") {
    return value.repeat(times);
  }
  const out: T[] = [];
  for (let i = 0; i < times; i++) {
    out.push(...value);
  }
  return out;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { repeat } from "./solution.js";

test("repeat handles strings and arrays", () => {
  const s: string = repeat("ab", 3);
  const arr: number[] = repeat([1, 2], 2);
  assert.equal(s, "ababab");
  assert.deepEqual(arr, [1, 2, 1, 2]);
});
""",
        ),
        _task(
            "ts_guard_05", "guards_overloads", "TS2339",
            "Use `in` operator narrowing across two distinct interfaces.",
            """
export interface FileSource { path: string; encoding: string }
export interface UrlSource { url: string; timeoutMs: number }

export function describeSource(src: FileSource | UrlSource): string {
  if (src.path) {
    return `file://${src.path}`;
  }
  return `${src.url} (${src.timeoutMs}ms)`;
}
""",
            """
export interface FileSource { path: string; encoding: string }
export interface UrlSource { url: string; timeoutMs: number }

export function describeSource(src: FileSource | UrlSource): string {
  if ("path" in src) {
    return `file://${src.path}`;
  }
  return `${src.url} (${src.timeoutMs}ms)`;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { describeSource } from "./solution.js";

test("describeSource narrows FileSource and UrlSource", () => {
  assert.equal(describeSource({ path: "/etc/hosts", encoding: "utf8" }), "file:///etc/hosts");
  assert.equal(describeSource({ url: "https://knurl.build", timeoutMs: 500 }), "https://knurl.build (500ms)");
});
""",
        ),
        _task(
            "ts_guard_06", "guards_overloads", "TS2322",
            "Validate unknown array of strings cleanly without casting to any.",
            """
export function isStringArray(x: unknown): x is string[] {
  return Array.isArray(x) && x.every((item) => typeof item === "string");
}

export function joinIfStrings(x: unknown): string {
  if (!isStringArray(x)) {
    return "";
  }
  const nums: number[] = x;
  return nums.join(",");
}
""",
            """
export function isStringArray(x: unknown): x is string[] {
  return Array.isArray(x) && x.every((item): item is string => typeof item === "string");
}

export function joinIfStrings(x: unknown): string {
  if (!isStringArray(x)) {
    return "";
  }
  return x.join(",");
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { isStringArray, joinIfStrings } from "./solution.js";

test("isStringArray validates arrays of strings", () => {
  assert.equal(isStringArray(["a", "b"]), true);
  assert.equal(isStringArray(["a", 1]), false);
  assert.equal(joinIfStrings(["x", "y"]), "x,y");
  assert.equal(joinIfStrings(42), "");
});
""",
        ),
        _task(
            "ts_guard_07", "guards_overloads", "TS2339",
            "Narrow Date | string | number union into epoch milliseconds.",
            """
export function toEpochMs(input: Date | string | number): number {
  if (typeof input === "number") return input;
  if (typeof input === "string") return Date.parse(input);
  return input.toISOString();
}
""",
            """
export function toEpochMs(input: Date | string | number): number {
  if (typeof input === "number") return input;
  if (typeof input === "string") return Date.parse(input);
  return input.getTime();
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { toEpochMs } from "./solution.js";

test("toEpochMs normalizes Date, ISO string, and number", () => {
  const t = 1700000000000;
  assert.equal(toEpochMs(t), t);
  assert.equal(toEpochMs(new Date(t)), t);
  assert.equal(toEpochMs(new Date(t).toISOString()), t);
});
""",
        ),
        _task(
            "ts_guard_08", "guards_overloads", "TS2322",
            "Write a type guard checking whether a string is a valid union member.",
            """
export const ROLES = ["viewer", "editor", "admin"] as const;
export type Role = (typeof ROLES)[number];

export function isRole(s: string): s is Role {
  return ROLES.includes(s);
}

export function normalizeRole(s: string): Role {
  return isRole(s) ? s : "viewer";
}
""",
            """
export const ROLES = ["viewer", "editor", "admin"] as const;
export type Role = (typeof ROLES)[number];

export function isRole(s: string): s is Role {
  return (ROLES as readonly string[]).includes(s);
}

export function normalizeRole(s: string): Role {
  return isRole(s) ? s : "viewer";
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { isRole, normalizeRole } from "./solution.js";

test("isRole and normalizeRole validate literal roles", () => {
  assert.equal(isRole("admin"), true);
  assert.equal(isRole("root"), false);
  assert.equal(normalizeRole("editor"), "editor");
  assert.equal(normalizeRole("unknown"), "viewer");
});
""",
        ),
        _task(
            "ts_guard_09", "guards_overloads", "TS2345",
            "Validate a nested unknown JSON config object with strict type guards.",
            """
export interface DbConfig {
  host: string;
  port: number;
  ssl: boolean;
}

export function parseDbConfig(raw: unknown): DbConfig {
  if (typeof raw !== "object" || raw === null) {
    throw new Error("Expected object");
  }
  if (typeof raw.host !== "string" || typeof raw.port !== "number" || typeof raw.ssl !== "boolean") {
    throw new Error("Invalid DbConfig");
  }
  return { host: raw.host, port: raw.port, ssl: raw.ssl };
}
""",
            """
export interface DbConfig {
  host: string;
  port: number;
  ssl: boolean;
}

export function parseDbConfig(raw: unknown): DbConfig {
  if (typeof raw !== "object" || raw === null) {
    throw new Error("Expected object");
  }
  const rec = raw as Record<string, unknown>;
  if (typeof rec.host !== "string" || typeof rec.port !== "number" || typeof rec.ssl !== "boolean") {
    throw new Error("Invalid DbConfig");
  }
  return { host: rec.host, port: rec.port, ssl: rec.ssl };
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { parseDbConfig } from "./solution.js";

test("parseDbConfig validates unknown JSON objects", () => {
  assert.deepEqual(parseDbConfig({ host: "localhost", port: 5432, ssl: true }), {
    host: "localhost",
    port: 5432,
    ssl: true,
  });
  assert.throws(() => parseDbConfig({ host: "localhost", port: "5432", ssl: true }), /Invalid/);
  assert.throws(() => parseDbConfig(null), /Expected object/);
});
""",
        ),
        _task(
            "ts_guard_10", "guards_overloads", "TS2322",
            "Implement overloaded `clamp` accepting either number or bigint.",
            """
export function clamp(val: number, min: number, max: number): number;
export function clamp(val: bigint, min: bigint, max: bigint): bigint;
export function clamp(val: number | bigint, min: number | bigint, max: number | bigint): number {
  if (val < min) return min;
  if (val > max) return max;
  return val;
}
""",
            """
export function clamp(val: number, min: number, max: number): number;
export function clamp(val: bigint, min: bigint, max: bigint): bigint;
export function clamp(val: number | bigint, min: number | bigint, max: number | bigint): number | bigint {
  if (val < min) return min;
  if (val > max) return max;
  return val;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { clamp } from "./solution.js";

test("clamp works for numbers and bigints", () => {
  const n: number = clamp(15, 0, 10);
  const b: bigint = clamp(-5n, 0n, 10n);
  assert.equal(n, 10);
  assert.equal(b, 0n);
});
""",
        ),
        _task(
            "ts_guard_11", "guards_overloads", "TS2339",
            "Narrow Map | Record<string, number> union to read a key safely.",
            """
export function lookupCount(src: ReadonlyMap<string, number> | Readonly<Record<string, number>>, key: string): number {
  if (src instanceof Map) {
    return src.get(key) ?? 0;
  }
  return src.get(key) ?? 0;
}
""",
            """
export function lookupCount(src: ReadonlyMap<string, number> | Readonly<Record<string, number>>, key: string): number {
  if (src instanceof Map) {
    return src.get(key) ?? 0;
  }
  return (src as Readonly<Record<string, number>>)[key] ?? 0;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { lookupCount } from "./solution.js";

test("lookupCount reads from Map or plain Record", () => {
  assert.equal(lookupCount(new Map([["a", 5]]), "a"), 5);
  assert.equal(lookupCount(new Map([["a", 5]]), "b"), 0);
  assert.equal(lookupCount({ a: 9 }, "a"), 9);
  assert.equal(lookupCount({ a: 9 }, "z"), 0);
});
""",
        ),
        _task(
            "ts_guard_12", "guards_overloads", "TS2322",
            "Write a generic `hasProperty` type guard narrowing `unknown` object keys.",
            """
export function hasProperty<K extends PropertyKey>(
  obj: unknown,
  key: K
): obj is Record<K, unknown> {
  return typeof obj === "object" && obj !== null && key in obj;
}

export function readStringProp(obj: unknown, key: string): string | null {
  if (!hasProperty(obj, key)) return null;
  const val = obj[key];
  return val;
}
""",
            """
export function hasProperty<K extends PropertyKey>(
  obj: unknown,
  key: K
): obj is Record<K, unknown> {
  return typeof obj === "object" && obj !== null && key in obj;
}

export function readStringProp(obj: unknown, key: string): string | null {
  if (!hasProperty(obj, key)) return null;
  const val = obj[key];
  return typeof val === "string" ? val : null;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { hasProperty, readStringProp } from "./solution.js";

test("hasProperty and readStringProp inspect unknown safely", () => {
  assert.equal(hasProperty({ a: 1 }, "a"), true);
  assert.equal(hasProperty(null, "a"), false);
  assert.equal(readStringProp({ name: "knurl" }, "name"), "knurl");
  assert.equal(readStringProp({ name: 123 }, "name"), null);
});
""",
        ),
        _task(
            "ts_guard_13", "guards_overloads", "TS2322",
            "Implement overloaded `getOrDefault` for optional callback vs direct value.",
            """
export function getOrDefault<T>(val: T | undefined, fallback: () => T): T;
export function getOrDefault<T>(val: T | undefined, fallback: T): T;
export function getOrDefault<T>(val: T | undefined, fallback: T | (() => T)): T {
  if (val !== undefined) return val;
  if (typeof fallback === "function") {
    return fallback();
  }
  return fallback;
}
""",
            """
export function getOrDefault<T>(val: T | undefined, fallback: () => T): T;
export function getOrDefault<T>(val: T | undefined, fallback: T): T;
export function getOrDefault<T>(val: T | undefined, fallback: T | (() => T)): T {
  if (val !== undefined) return val;
  if (typeof fallback === "function") {
    return (fallback as () => T)();
  }
  return fallback;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { getOrDefault } from "./solution.js";

test("getOrDefault supports direct fallback and lazy thunk", () => {
  assert.equal(getOrDefault(0, 5), 0);
  assert.equal(getOrDefault(undefined, 5), 5);
  assert.equal(getOrDefault(undefined, () => "lazy"), "lazy");
});
""",
        ),
        _task(
            "ts_guard_14", "guards_overloads", "TS2339",
            "Narrow class union using `instanceof` cleanly.",
            """
export class Dog {
  constructor(public readonly name: string) {}
  bark(): string { return `${this.name}:woof`; }
}

export class Cat {
  constructor(public readonly name: string) {}
  meow(): string { return `${this.name}:meow`; }
}

export function speak(pet: Dog | Cat): string {
  if (pet instanceof Dog) {
    return pet.meow();
  }
  return pet.bark();
}
""",
            """
export class Dog {
  constructor(public readonly name: string) {}
  bark(): string { return `${this.name}:woof`; }
}

export class Cat {
  constructor(public readonly name: string) {}
  meow(): string { return `${this.name}:meow`; }
}

export function speak(pet: Dog | Cat): string {
  if (pet instanceof Dog) {
    return pet.bark();
  }
  return pet.meow();
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { Dog, Cat, speak } from "./solution.js";

test("speak dispatches via instanceof", () => {
  assert.equal(speak(new Dog("Rex")), "Rex:woof");
  assert.equal(speak(new Cat("Mimi")), "Mimi:meow");
});
""",
        ),
        _task(
            "ts_guard_15", "guards_overloads", "TS2322",
            "Narrow `unknown` to finite number with custom guard.",
            """
export function isFiniteNumber(x: unknown): x is number {
  return typeof x === "number" && Number.isFinite(x);
}

export function sumFinite(values: readonly unknown[]): number {
  let total = 0;
  for (const v of values) {
    if (typeof v === "number") {
      if (Number.isFinite(v)) total += v;
    } else if (isFiniteNumber(v)) {
      total += v;
    } else {
      const bad: number = v;
      total += bad * 0;
    }
  }
  return total;
}
""",
            """
export function isFiniteNumber(x: unknown): x is number {
  return typeof x === "number" && Number.isFinite(x);
}

export function sumFinite(values: readonly unknown[]): number {
  let total = 0;
  for (const v of values) {
    if (isFiniteNumber(v)) {
      total += v;
    }
  }
  return total;
}
""",
            """
import test from "node:test";
import assert from "node:assert/strict";
import { isFiniteNumber, sumFinite } from "./solution.js";

test("sumFinite sums only finite numbers", () => {
  assert.equal(isFiniteNumber(3.5), true);
  assert.equal(isFiniteNumber(Number.NaN), false);
  assert.equal(isFiniteNumber(Number.POSITIVE_INFINITY), false);
  assert.equal(sumFinite([1, "2", Number.NaN, 4.5, Number.POSITIVE_INFINITY, null]), 5.5);
});
""",
        ),
    ]


def main() -> None:
    tasks = (
        build_nullability_tasks()
        + build_discriminated_union_tasks()
        + build_generics_tasks()
        + build_advanced_types_tasks()
        + build_async_error_tasks()
        + build_multifile_contract_tasks()
        + build_guards_overload_tasks()
    )
    print(f"Verifying {len(tasks)} eval_ts_v1 tasks live against tsc + node:test...")
    cfg = load_ts_rewards_config()
    verified: list[dict[str, Any]] = []
    failures: list[str] = []

    for idx, t in enumerate(tasks, 1):
        # 1. Verify broken_code FAILS tsc --strict (with test_code & extra_files so signature mismatches count)
        broken_ok, broken_err = capture_ts_compiler_error(
            t["broken_code"],
            test_code=t["test_code"],
            extra_files=t["extra_files"],
        )
        if broken_ok:
            failures.append(f"{t['task_id']}: broken_code unexpectedly compiled cleanly!")
            continue

        t["compiler_error"] = broken_err

        # 2. Verify reference_solution PASSES tsc + node:test + strict lint + 0 anti-cheat
        ts_task = TsTask.from_dict(t)
        res = verify_ts_candidate(ts_task, t["reference_solution"], rewards_config=cfg, is_raw_code=True)
        if res.anti_cheat_triggered:
            failures.append(f"{t['task_id']}: reference triggered anti-cheat: {res.anti_cheat_violations}")
            continue
        if not res.compile_pass:
            failures.append(f"{t['task_id']}: reference failed tsc: {res.check_stderr}")
            continue
        if not res.tests_pass:
            failures.append(f"{t['task_id']}: reference failed tests: {res.test_output}")
            continue
        if not res.strict_clean:
            failures.append(f"{t['task_id']}: reference failed strict lint: {res.strict_stderr}")
            continue

        verified.append(t)
        if idx % 15 == 0 or idx == len(tasks):
            print(f"  [{idx:3d}/{len(tasks)}] verified={len(verified)} failures={len(failures)}", flush=True)

    if failures:
        print("\nFAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for item in verified:
            f.write(json.dumps(item) + "\n")

    print(f"\nSUCCESS: {len(verified)}/{len(tasks)} tasks verified 100% clean -> {OUT_PATH}")


if __name__ == "__main__":
    main()
