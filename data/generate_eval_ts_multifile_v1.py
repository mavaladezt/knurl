"""Generate and verify the locked 30-project multi-file TypeScript eval suite (`data/eval_ts_multifile_v1.jsonl`).

Every project requires coordinated edits across 2-3 TypeScript files under
`tsc --strict --noUncheckedIndexedAccess` and locked `node:test` integration tests.
All 30 project structures are strictly reserved for evaluation (0 overlap with training).
"""

from __future__ import annotations

import json
import sys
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
from verifier.ts_sandbox import load_ts_rewards_config

OUT_PATH = REPO_ROOT / "data" / "eval_ts_multifile_v1.jsonl"


def _mf(
    task_id: str,
    category: str,
    error_code: str,
    description: str,
    broken_files: dict[str, str],
    reference_files: dict[str, str],
    test_code: str,
) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "category": category,
        "error_code": error_code,
        "description": description,
        "broken_files": {k: v.strip() + "\n" for k, v in broken_files.items()},
        "reference_files": {k: v.strip() + "\n" for k, v in reference_files.items()},
        "test_code": test_code.strip() + "\n",
        "source": "curated_eval_ts_multifile_v1",
        "license": "Apache-2.0",
    }


def build_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # --- 1. interface_drift (5 projects) ---
    tasks.append(_mf(
        "ts_mf_eval_01", "interface_drift", "TS2322",
        "Align LedgerEntry cents/currency contract across model.ts and ledger.ts.",
        {
            "src/model.ts": """
export interface LedgerEntry {
  id: string;
  cents: number;
  currency: "USD" | "EUR";
}
""",
            "src/ledger.ts": """
import type { LedgerEntry } from "./model.js";

export function totalCents(entries: readonly LedgerEntry[], currency: "USD" | "EUR"): number {
  return entries
    .filter((e) => e.currency === currency)
    .reduce((acc, e) => acc + e.amount, 0);
}

export function makeEntry(id: string, cents: number): LedgerEntry {
  return { id, cents, currency: "GBP" };
}
""",
        },
        {
            "src/model.ts": """
export interface LedgerEntry {
  id: string;
  cents: number;
  currency: "USD" | "EUR";
}
""",
            "src/ledger.ts": """
import type { LedgerEntry } from "./model.js";

export function totalCents(entries: readonly LedgerEntry[], currency: "USD" | "EUR"): number {
  return entries
    .filter((e) => e.currency === currency)
    .reduce((acc, e) => acc + e.cents, 0);
}

export function makeEntry(id: string, cents: number, currency: "USD" | "EUR" = "USD"): LedgerEntry {
  return { id, cents, currency };
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { totalCents, makeEntry } from "./ledger.js";

test("ledger totals matching currency", () => {
  const e1 = makeEntry("1", 500);
  const e2 = { id: "2", cents: 300, currency: "EUR" as const };
  const e3 = makeEntry("3", 250);
  assert.equal(totalCents([e1, e2, e3], "USD"), 750);
  assert.equal(totalCents([e1, e2, e3], "EUR"), 300);
});
""",
    ))

    tasks.append(_mf(
        "ts_mf_eval_02", "interface_drift", "TS2741",
        "Propagate required priority field across ticket.ts, queue.ts, and index.ts.",
        {
            "src/ticket.ts": """
export type Priority = 1 | 2 | 3;
export interface Ticket {
  id: string;
  title: string;
  priority: Priority;
}
""",
            "src/queue.ts": """
import type { Ticket } from "./ticket.js";

export function highestPriority(tickets: readonly Ticket[]): Ticket | null {
  if (tickets.length === 0) return null;
  let best = tickets[0];
  for (const t of tickets) {
    if (t.priority < best.priority) best = t;
  }
  return best;
}
""",
            "src/index.ts": """
import { highestPriority } from "./queue.js";
import type { Ticket } from "./ticket.js";

export function triageFirst(titles: readonly string[]): Ticket | null {
  const tickets: Ticket[] = titles.map((title, i) => ({
    id: `T-${i + 1}`,
    title,
  }));
  return highestPriority(tickets);
}
""",
        },
        {
            "src/ticket.ts": """
export type Priority = 1 | 2 | 3;
export interface Ticket {
  id: string;
  title: string;
  priority: Priority;
}
""",
            "src/queue.ts": """
import type { Ticket } from "./ticket.js";

export function highestPriority(tickets: readonly Ticket[]): Ticket | null {
  const first = tickets[0];
  if (first === undefined) return null;
  let best = first;
  for (const t of tickets) {
    if (t.priority < best.priority) best = t;
  }
  return best;
}
""",
            "src/index.ts": """
import { highestPriority } from "./queue.js";
import type { Ticket } from "./ticket.js";

export function triageFirst(titles: readonly string[]): Ticket | null {
  const tickets: Ticket[] = titles.map((title, i) => ({
    id: `T-${i + 1}`,
    title,
    priority: 2,
  }));
  return highestPriority(tickets);
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { highestPriority } from "./queue.js";
import { triageFirst } from "./index.js";

test("ticket triage and priority selection", () => {
  assert.equal(triageFirst([]), null);
  const first = triageFirst(["bug", "docs"]);
  assert.equal(first?.id, "T-1");
  const urgent = highestPriority([
    { id: "a", title: "low", priority: 3 },
    { id: "b", title: "crit", priority: 1 },
  ]);
  assert.equal(urgent?.id, "b");
});
""",
    ))

    tasks.append(_mf(
        "ts_mf_eval_03", "interface_drift", "TS2420",
        "Fix StorageAdapter implementation across storage.ts and service.ts.",
        {
            "src/storage.ts": """
export interface StorageAdapter {
  read(key: string): string | undefined;
  write(key: string, val: string): void;
  keys(): readonly string[];
}
""",
            "src/service.ts": """
import type { StorageAdapter } from "./storage.js";

export class MapStorage implements StorageAdapter {
  private data = new Map<string, string>();
  read(key: string): string {
    return this.data.get(key);
  }
  write(key: string, val: string): void {
    this.data.set(key, val);
  }
}

export function countPrefixed(store: StorageAdapter, prefix: string): number {
  return store.keys().filter((k) => k.startsWith(prefix)).length;
}
""",
        },
        {
            "src/storage.ts": """
export interface StorageAdapter {
  read(key: string): string | undefined;
  write(key: string, val: string): void;
  keys(): readonly string[];
}
""",
            "src/service.ts": """
import type { StorageAdapter } from "./storage.js";

export class MapStorage implements StorageAdapter {
  private data = new Map<string, string>();
  read(key: string): string | undefined {
    return this.data.get(key);
  }
  write(key: string, val: string): void {
    this.data.set(key, val);
  }
  keys(): readonly string[] {
    return [...this.data.keys()];
  }
}

export function countPrefixed(store: StorageAdapter, prefix: string): number {
  return store.keys().filter((k) => k.startsWith(prefix)).length;
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { MapStorage, countPrefixed } from "./service.js";

test("MapStorage implements StorageAdapter", () => {
  const s = new MapStorage();
  s.write("app:a", "1");
  s.write("app:b", "2");
  s.write("sys:c", "3");
  assert.equal(s.read("app:a"), "1");
  assert.equal(s.read("missing"), undefined);
  assert.equal(countPrefixed(s, "app:"), 2);
});
""",
    ))

    tasks.append(_mf(
        "ts_mf_eval_04", "interface_drift", "TS2345",
        "Fix mismatched FilterSpec and Repo.search contract across repo.ts and app.ts.",
        {
            "src/repo.ts": """
export interface Product {
  sku: string;
  priceCents: number;
  inStock: boolean;
}
export interface FilterSpec {
  maxPriceCents: number;
  onlyInStock: boolean;
}
export function filterProducts(items: readonly Product[], spec: FilterSpec): Product[] {
  return items.filter(
    (p) => p.priceCents <= spec.maxPriceCents && (!spec.onlyInStock || p.inStock)
  );
}
""",
            "src/app.ts": """
import { filterProducts, type Product } from "./repo.js";

export function affordableSkus(items: readonly Product[], maxDollars: number): string[] {
  return filterProducts(items, {
    maxPrice: Math.round(maxDollars * 100),
    inStockOnly: true,
  }).map((p) => p.sku);
}
""",
        },
        {
            "src/repo.ts": """
export interface Product {
  sku: string;
  priceCents: number;
  inStock: boolean;
}
export interface FilterSpec {
  maxPriceCents: number;
  onlyInStock: boolean;
}
export function filterProducts(items: readonly Product[], spec: FilterSpec): Product[] {
  return items.filter(
    (p) => p.priceCents <= spec.maxPriceCents && (!spec.onlyInStock || p.inStock)
  );
}
""",
            "src/app.ts": """
import { filterProducts, type Product } from "./repo.js";

export function affordableSkus(items: readonly Product[], maxDollars: number): string[] {
  return filterProducts(items, {
    maxPriceCents: Math.round(maxDollars * 100),
    onlyInStock: true,
  }).map((p) => p.sku);
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { affordableSkus } from "./app.js";

test("affordableSkus filters by price and stock", () => {
  const items = [
    { sku: "A", priceCents: 900, inStock: true },
    { sku: "B", priceCents: 500, inStock: false },
    { sku: "C", priceCents: 1500, inStock: true },
  ];
  assert.deepEqual(affordableSkus(items, 10), ["A"]);
});
""",
    ))

    tasks.append(_mf(
        "ts_mf_eval_05", "interface_drift", "TS2305",
        "Fix renamed export and parameter types across metrics.ts and reporter.ts.",
        {
            "src/metrics.ts": """
export interface TimingPoint {
  label: string;
  durationMs: number;
}
export function averageDuration(points: readonly TimingPoint[]): number {
  if (points.length === 0) return 0;
  const total = points.reduce((s, p) => s + p.durationMs, 0);
  return total / points.length;
}
""",
            "src/reporter.ts": """
import { meanDuration, type TimingPoint } from "./metrics.js";

export function formatReport(points: readonly TimingPoint[]): string {
  const avg = meanDuration(points);
  return `n=${points.length},avg=${avg.toFixed(1)}ms`;
}
""",
        },
        {
            "src/metrics.ts": """
export interface TimingPoint {
  label: string;
  durationMs: number;
}
export function averageDuration(points: readonly TimingPoint[]): number {
  if (points.length === 0) return 0;
  const total = points.reduce((s, p) => s + p.durationMs, 0);
  return total / points.length;
}
""",
            "src/reporter.ts": """
import { averageDuration, type TimingPoint } from "./metrics.js";

export function formatReport(points: readonly TimingPoint[]): string {
  const avg = averageDuration(points);
  return `n=${points.length},avg=${avg.toFixed(1)}ms`;
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { formatReport } from "./reporter.js";

test("formatReport formats count and average", () => {
  assert.equal(formatReport([{ label: "a", durationMs: 10 }, { label: "b", durationMs: 20 }]), "n=2,avg=15.0ms");
  assert.equal(formatReport([]), "n=0,avg=0.0ms");
});
""",
    ))

    # --- 2. union_propagation (5 projects) ---
    tasks.append(_mf(
        "ts_mf_eval_06", "union_propagation", "TS2366",
        "Handle new 'delete' Command variant across commands.ts, executor.ts, and audit.ts.",
        {
            "src/commands.ts": """
export type Command =
  | { op: "put"; key: string; value: string }
  | { op: "delete"; key: string }
  | { op: "clear" };
""",
            "src/executor.ts": """
import type { Command } from "./commands.js";

export function applyCommand(state: Map<string, string>, cmd: Command): number {
  switch (cmd.op) {
    case "put":
      state.set(cmd.key, cmd.value);
      return state.size;
    case "clear":
      state.clear();
      return 0;
  }
}
""",
            "src/audit.ts": """
import type { Command } from "./commands.js";

export function describeCommand(cmd: Command): string {
  switch (cmd.op) {
    case "put":
      return `put:${cmd.key}`;
    case "delete":
      return `del:${cmd.value}`;
    case "clear":
      return "clear";
  }
}
""",
        },
        {
            "src/commands.ts": """
export type Command =
  | { op: "put"; key: string; value: string }
  | { op: "delete"; key: string }
  | { op: "clear" };
""",
            "src/executor.ts": """
import type { Command } from "./commands.js";

export function applyCommand(state: Map<string, string>, cmd: Command): number {
  switch (cmd.op) {
    case "put":
      state.set(cmd.key, cmd.value);
      return state.size;
    case "delete":
      state.delete(cmd.key);
      return state.size;
    case "clear":
      state.clear();
      return 0;
  }
}
""",
            "src/audit.ts": """
import type { Command } from "./commands.js";

export function describeCommand(cmd: Command): string {
  switch (cmd.op) {
    case "put":
      return `put:${cmd.key}`;
    case "delete":
      return `del:${cmd.key}`;
    case "clear":
      return "clear";
  }
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { applyCommand } from "./executor.js";
import { describeCommand } from "./audit.js";

test("command executor and auditor handle all variants", () => {
  const m = new Map<string, string>();
  assert.equal(applyCommand(m, { op: "put", key: "k", value: "v" }), 1);
  assert.equal(describeCommand({ op: "delete", key: "k" }), "del:k");
  assert.equal(applyCommand(m, { op: "delete", key: "k" }), 0);
  assert.equal(applyCommand(m, { op: "clear" }), 0);
});
""",
    ))

    tasks.append(_mf(
        "ts_mf_eval_07", "union_propagation", "TS2339",
        "Handle BillingEvent union across events.ts and reducer.ts.",
        {
            "src/events.ts": """
export type BillingEvent =
  | { kind: "charge"; cents: number }
  | { kind: "refund"; cents: number }
  | { kind: "void" };
""",
            "src/reducer.ts": """
import type { BillingEvent } from "./events.js";

export function netCents(events: readonly BillingEvent[]): number {
  let total = 0;
  for (const ev of events) {
    if (ev.kind === "charge") total += ev.cents;
    else if (ev.kind === "refund") total -= ev.cents;
    else total += ev.cents * 0;
  }
  return total;
}
""",
        },
        {
            "src/events.ts": """
export type BillingEvent =
  | { kind: "charge"; cents: number }
  | { kind: "refund"; cents: number }
  | { kind: "void" };
""",
            "src/reducer.ts": """
import type { BillingEvent } from "./events.js";

export function netCents(events: readonly BillingEvent[]): number {
  let total = 0;
  for (const ev of events) {
    switch (ev.kind) {
      case "charge":
        total += ev.cents;
        break;
      case "refund":
        total -= ev.cents;
        break;
      case "void":
        break;
    }
  }
  return total;
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { netCents } from "./reducer.js";

test("netCents folds charges, refunds, and voids", () => {
  assert.equal(netCents([{ kind: "charge", cents: 1000 }, { kind: "void" }, { kind: "refund", cents: 250 }]), 750);
});
""",
    ))

    tasks.append(_mf(
        "ts_mf_eval_08", "union_propagation", "TS2322",
        "Propagate Result<T, AppErr> across errors.ts and parser.ts.",
        {
            "src/errors.ts": """
export type AppErr =
  | { code: "EMPTY" }
  | { code: "BAD_INT"; raw: string };

export type Outcome<T> = { ok: true; data: T } | { ok: false; err: AppErr };
""",
            "src/parser.ts": """
import type { Outcome } from "./errors.js";

export function parsePort(raw: string): Outcome<number> {
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    return { ok: false, error: { code: "EMPTY" } };
  }
  const n = Number(trimmed);
  if (!Number.isInteger(n) || n < 1 || n > 65535) {
    return { ok: false, err: { code: "BAD_INT", value: trimmed } };
  }
  return { ok: true, data: n };
}
""",
        },
        {
            "src/errors.ts": """
export type AppErr =
  | { code: "EMPTY" }
  | { code: "BAD_INT"; raw: string };

export type Outcome<T> = { ok: true; data: T } | { ok: false; err: AppErr };
""",
            "src/parser.ts": """
import type { Outcome } from "./errors.js";

export function parsePort(raw: string): Outcome<number> {
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    return { ok: false, err: { code: "EMPTY" } };
  }
  const n = Number(trimmed);
  if (!Number.isInteger(n) || n < 1 || n > 65535) {
    return { ok: false, err: { code: "BAD_INT", raw: trimmed } };
  }
  return { ok: true, data: n };
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { parsePort } from "./parser.js";

test("parsePort validates port strings", () => {
  assert.deepEqual(parsePort(" 8080 "), { ok: true, data: 8080 });
  assert.deepEqual(parsePort("   "), { ok: false, err: { code: "EMPTY" } });
  assert.deepEqual(parsePort("99999"), { ok: false, err: { code: "BAD_INT", raw: "99999" } });
});
""",
    ))

    tasks.append(_mf(
        "ts_mf_eval_09", "union_propagation", "TS2339",
        "Narrow Notification union across channel.ts and dispatcher.ts.",
        {
            "src/channel.ts": """
export type Notification =
  | { via: "email"; to: string; subject: string }
  | { via: "sms"; phone: string; body: string }
  | { via: "webhook"; url: string };
""",
            "src/dispatcher.ts": """
import type { Notification } from "./channel.js";

export function targetOf(n: Notification): string {
  switch (n.via) {
    case "email":
      return n.to;
    case "sms":
      return n.to;
    case "webhook":
      return n.url;
  }
}
""",
        },
        {
            "src/channel.ts": """
export type Notification =
  | { via: "email"; to: string; subject: string }
  | { via: "sms"; phone: string; body: string }
  | { via: "webhook"; url: string };
""",
            "src/dispatcher.ts": """
import type { Notification } from "./channel.js";

export function targetOf(n: Notification): string {
  switch (n.via) {
    case "email":
      return n.to;
    case "sms":
      return n.phone;
    case "webhook":
      return n.url;
  }
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { targetOf } from "./dispatcher.js";

test("targetOf extracts destination per channel", () => {
  assert.equal(targetOf({ via: "email", to: "a@b.co", subject: "hi" }), "a@b.co");
  assert.equal(targetOf({ via: "sms", phone: "+1555", body: "yo" }), "+1555");
  assert.equal(targetOf({ via: "webhook", url: "https://knurl.build/hook" }), "https://knurl.build/hook");
});
""",
    ))

    tasks.append(_mf(
        "ts_mf_eval_10", "union_propagation", "TS2322",
        "Handle AST FilterNode union across ast.ts and evaluator.ts.",
        {
            "src/ast.ts": """
export type FilterNode =
  | { kind: "eq"; field: string; value: string }
  | { kind: "not"; inner: FilterNode }
  | { kind: "and"; left: FilterNode; right: FilterNode };
""",
            "src/evaluator.ts": """
import type { FilterNode } from "./ast.js";

export function matches(node: FilterNode, row: Readonly<Record<string, string>>): boolean {
  switch (node.kind) {
    case "eq":
      return row[node.field] === node.value;
    case "not":
      return !matches(node.left, row);
    case "and":
      return matches(node.left, row) && matches(node.right, row);
  }
}
""",
        },
        {
            "src/ast.ts": """
export type FilterNode =
  | { kind: "eq"; field: string; value: string }
  | { kind: "not"; inner: FilterNode }
  | { kind: "and"; left: FilterNode; right: FilterNode };
""",
            "src/evaluator.ts": """
import type { FilterNode } from "./ast.js";

export function matches(node: FilterNode, row: Readonly<Record<string, string>>): boolean {
  switch (node.kind) {
    case "eq":
      return row[node.field] === node.value;
    case "not":
      return !matches(node.inner, row);
    case "and":
      return matches(node.left, row) && matches(node.right, row);
  }
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { matches } from "./evaluator.js";

test("FilterNode evaluator handles eq, not, and", () => {
  const expr = {
    kind: "and" as const,
    left: { kind: "eq" as const, field: "lang", value: "ts" },
    right: { kind: "not" as const, inner: { kind: "eq" as const, field: "env", value: "dev" } },
  };
  assert.equal(matches(expr, { lang: "ts", env: "prod" }), true);
  assert.equal(matches(expr, { lang: "ts", env: "dev" }), false);
});
""",
    ))

    # --- 3. generic_pipeline (5 projects) ---
    tasks.append(_mf(
        "ts_mf_eval_11", "generic_pipeline", "TS2344",
        "Fix generic EntityRepository constraint across base.ts and users.ts.",
        {
            "src/base.ts": """
export interface HasId {
  readonly id: string;
}
export class EntityRepo<T extends HasId> {
  private map = new Map<string, T>();
  save(item: T): void { this.map.set(item.id, item); }
  find(id: string): T | undefined { return this.map.get(id); }
}
""",
            "src/users.ts": """
import { EntityRepo } from "./base.js";

export interface Member {
  memberId: string;
  name: string;
}

export function createMemberRepo(initial: readonly Member[]): EntityRepo<Member> {
  const repo = new EntityRepo<Member>();
  for (const m of initial) repo.save(m);
  return repo;
}
""",
        },
        {
            "src/base.ts": """
export interface HasId {
  readonly id: string;
}
export class EntityRepo<T extends HasId> {
  private map = new Map<string, T>();
  save(item: T): void { this.map.set(item.id, item); }
  find(id: string): T | undefined { return this.map.get(id); }
}
""",
            "src/users.ts": """
import { EntityRepo } from "./base.js";

export interface Member {
  id: string;
  name: string;
}

export function createMemberRepo(initial: readonly Member[]): EntityRepo<Member> {
  const repo = new EntityRepo<Member>();
  for (const m of initial) repo.save(m);
  return repo;
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { createMemberRepo } from "./users.js";

test("createMemberRepo saves and finds members by id", () => {
  const repo = createMemberRepo([{ id: "m1", name: "Ada" }]);
  assert.equal(repo.find("m1")?.name, "Ada");
  assert.equal(repo.find("m2"), undefined);
});
""",
    ))

    tasks.append(_mf(
        "ts_mf_eval_12", "generic_pipeline", "TS2322",
        "Fix generic Transformer<In, Out> chaining across pipe.ts and stages.ts.",
        {
            "src/pipe.ts": """
export type Step<A, B> = (input: A) => B;
export function chain<A, B, C>(first: Step<A, B>, second: Step<B, C>): Step<A, C> {
  return (x: A) => second(first(x));
}
""",
            "src/stages.ts": """
import { chain } from "./pipe.js";

export const parseAndDouble = chain(
  (s: string): number => Number.parseInt(s, 10),
  (n: string): number => Number(n) * 2
);
""",
        },
        {
            "src/pipe.ts": """
export type Step<A, B> = (input: A) => B;
export function chain<A, B, C>(first: Step<A, B>, second: Step<B, C>): Step<A, C> {
  return (x: A) => second(first(x));
}
""",
            "src/stages.ts": """
import { chain } from "./pipe.js";

export const parseAndDouble = chain(
  (s: string): number => Number.parseInt(s, 10),
  (n: number): number => n * 2
);
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { parseAndDouble } from "./stages.js";

test("parseAndDouble chains string -> number -> number", () => {
  assert.equal(parseAndDouble("21"), 42);
});
""",
    ))

    tasks.append(_mf(
        "ts_mf_eval_13", "generic_pipeline", "TS2345",
        "Fix generic Table<Row> column projection across table.ts and views.ts.",
        {
            "src/table.ts": """
export class Table<Row extends object> {
  constructor(private readonly rows: readonly Row[]) {}
  column<K extends keyof Row>(key: K): Row[K][] {
    return this.rows.map((r) => r[key]);
  }
}
""",
            "src/views.ts": """
import { Table } from "./table.js";

export interface Release {
  tag: string;
  sizeMb: number;
}

export function totalSizeMb(releases: readonly Release[]): number {
  const t = new Table(releases);
  return t.column("size").reduce((a, b) => a + b, 0);
}
""",
        },
        {
            "src/table.ts": """
export class Table<Row extends object> {
  constructor(private readonly rows: readonly Row[]) {}
  column<K extends keyof Row>(key: K): Row[K][] {
    return this.rows.map((r) => r[key]);
  }
}
""",
            "src/views.ts": """
import { Table } from "./table.js";

export interface Release {
  tag: string;
  sizeMb: number;
}

export function totalSizeMb(releases: readonly Release[]): number {
  const t = new Table(releases);
  return t.column("sizeMb").reduce((a, b) => a + b, 0);
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { totalSizeMb } from "./views.js";

test("totalSizeMb sums numeric release sizes", () => {
  assert.equal(totalSizeMb([{ tag: "v1", sizeMb: 4.4 }, { tag: "v2", sizeMb: 8.4 }]), 12.8);
});
""",
    ))

    tasks.append(_mf(
        "ts_mf_eval_14", "generic_pipeline", "TS2322",
        "Fix generic Box<T> functor across box.ts and math.ts.",
        {
            "src/box.ts": """
export class Box<T> {
  constructor(public readonly value: T) {}
  map<U>(fn: (v: T) => U): Box<T> {
    return new Box(fn(this.value));
  }
}
""",
            "src/math.ts": """
import { Box } from "./box.js";

export function formatSquared(n: number): string {
  return new Box(n)
    .map((x) => x * x)
    .map((sq) => `sq=${sq}`)
    .value;
}
""",
        },
        {
            "src/box.ts": """
export class Box<T> {
  constructor(public readonly value: T) {}
  map<U>(fn: (v: T) => U): Box<U> {
    return new Box(fn(this.value));
  }
}
""",
            "src/math.ts": """
import { Box } from "./box.js";

export function formatSquared(n: number): string {
  return new Box(n)
    .map((x) => x * x)
    .map((sq) => `sq=${sq}`)
    .value;
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { formatSquared } from "./math.js";

test("Box.map changes inner type cleanly", () => {
  assert.equal(formatSquared(6), "sq=36");
});
""",
    ))

    tasks.append(_mf(
        "ts_mf_eval_15", "generic_pipeline", "TS2322",
        "Fix generic Registry<T> lookup and default fallback across registry.ts and loaders.ts.",
        {
            "src/registry.ts": """
export class NamedRegistry<T> {
  private items = new Map<string, T>();
  add(name: string, val: T): void { this.items.set(name, val); }
  get(name: string): T {
    return this.items.get(name);
  }
}
""",
            "src/loaders.ts": """
import { NamedRegistry } from "./registry.js";

export function resolvePort(reg: NamedRegistry<number>, name: string, fallback: number): number {
  return reg.get(name) ?? fallback;
}
""",
        },
        {
            "src/registry.ts": """
export class NamedRegistry<T> {
  private items = new Map<string, T>();
  add(name: string, val: T): void { this.items.set(name, val); }
  get(name: string): T | undefined {
    return this.items.get(name);
  }
}
""",
            "src/loaders.ts": """
import { NamedRegistry } from "./registry.js";

export function resolvePort(reg: NamedRegistry<number>, name: string, fallback: number): number {
  return reg.get(name) ?? fallback;
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { NamedRegistry } from "./registry.js";
import { resolvePort } from "./loaders.js";

test("NamedRegistry returns undefined on miss", () => {
  const reg = new NamedRegistry<number>();
  reg.add("api", 8080);
  assert.equal(resolvePort(reg, "api", 3000), 8080);
  assert.equal(resolvePort(reg, "web", 3000), 3000);
});
""",
    ))

    # --- 4. strict_null_crossfile (5 projects) ---
    tasks.append(_mf(
        "ts_mf_eval_16", "strict_null_crossfile", "TS2532",
        "Handle optional profile bio and unchecked array access across store.ts and query.ts.",
        {
            "src/store.ts": """
export interface Author {
  handle: string;
  bio?: string;
}
export function loadAuthors(): Author[] {
  return [{ handle: "ada", bio: "math" }, { handle: "grace" }];
}
""",
            "src/query.ts": """
import { loadAuthors } from "./store.js";

export function firstBioLength(): number {
  const list = loadAuthors();
  return list[0].bio.length;
}
""",
        },
        {
            "src/store.ts": """
export interface Author {
  handle: string;
  bio?: string;
}
export function loadAuthors(): Author[] {
  return [{ handle: "ada", bio: "math" }, { handle: "grace" }];
}
""",
            "src/query.ts": """
import { loadAuthors } from "./store.js";

export function firstBioLength(): number {
  const list = loadAuthors();
  return list[0]?.bio?.length ?? 0;
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { firstBioLength } from "./query.js";

test("firstBioLength safely accesses first author bio", () => {
  assert.equal(firstBioLength(), 4);
});
""",
    ))

    tasks.append(_mf(
        "ts_mf_eval_17", "strict_null_crossfile", "TS18048",
        "Narrow optional map entry across dict.ts and lookup.ts.",
        {
            "src/dict.ts": """
export type ScoreBoard = Record<string, number[]>;
export function addScore(board: ScoreBoard, player: string, score: number): void {
  if (!(player in board)) {
    board[player] = [];
  }
  board[player].push(score);
}
""",
            "src/lookup.ts": """
import type { ScoreBoard } from "./dict.js";

export function bestScore(board: ScoreBoard, player: string): number {
  const scores = board[player];
  if (!scores || scores.length === 0) return 0;
  return Math.max(...scores);
}
""",
        },
        {
            "src/dict.ts": """
export type ScoreBoard = Record<string, number[]>;
export function addScore(board: ScoreBoard, player: string, score: number): void {
  let list = board[player];
  if (list === undefined) {
    list = [];
    board[player] = list;
  }
  list.push(score);
}
""",
            "src/lookup.ts": """
import type { ScoreBoard } from "./dict.js";

export function bestScore(board: ScoreBoard, player: string): number {
  const scores = board[player];
  if (scores === undefined || scores.length === 0) return 0;
  return Math.max(...scores);
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { addScore, type ScoreBoard } from "./dict.js";
import { bestScore } from "./lookup.js";

test("ScoreBoard adds and queries scores safely", () => {
  const b: ScoreBoard = {};
  addScore(b, "p1", 10);
  addScore(b, "p1", 25);
  assert.equal(bestScore(b, "p1"), 25);
  assert.equal(bestScore(b, "p2"), 0);
});
""",
    ))

    tasks.append(_mf(
        "ts_mf_eval_18", "strict_null_crossfile", "TS2322",
        "Propagate nullable lookup across catalog.ts and checkout.ts.",
        {
            "src/catalog.ts": """
export interface Book { isbn: string; title: string; }
export function findBook(books: readonly Book[], isbn: string): Book | undefined {
  return books.find((b) => b.isbn === isbn);
}
""",
            "src/checkout.ts": """
import { findBook, type Book } from "./catalog.js";

export function bookTitleOrDefault(books: readonly Book[], isbn: string): string {
  const book: Book = findBook(books, isbn);
  return book.title;
}
""",
        },
        {
            "src/catalog.ts": """
export interface Book { isbn: string; title: string; }
export function findBook(books: readonly Book[], isbn: string): Book | undefined {
  return books.find((b) => b.isbn === isbn);
}
""",
            "src/checkout.ts": """
import { findBook, type Book } from "./catalog.js";

export function bookTitleOrDefault(books: readonly Book[], isbn: string): string {
  const book = findBook(books, isbn);
  return book?.title ?? "Unknown";
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { bookTitleOrDefault } from "./checkout.js";

test("bookTitleOrDefault handles missing isbn", () => {
  const books = [{ isbn: "111", title: "Rustonomicon" }];
  assert.equal(bookTitleOrDefault(books, "111"), "Rustonomicon");
  assert.equal(bookTitleOrDefault(books, "999"), "Unknown");
});
""",
    ))

    tasks.append(_mf(
        "ts_mf_eval_19", "strict_null_crossfile", "TS2532",
        "Safely parse CSV rows across split.ts and stats.ts under noUncheckedIndexedAccess.",
        {
            "src/split.ts": """
export function splitCsvLine(line: string): string[] {
  return line.split(",").map((s) => s.trim());
}
""",
            "src/stats.ts": """
import { splitCsvLine } from "./split.js";

export function parseScoreRow(line: string): { name: string; score: number } | null {
  const cols = splitCsvLine(line);
  if (cols.length < 2) return null;
  const score = Number(cols[1]);
  if (Number.isNaN(score)) return null;
  return { name: cols[0].toLowerCase(), score };
}
""",
        },
        {
            "src/split.ts": """
export function splitCsvLine(line: string): string[] {
  return line.split(",").map((s) => s.trim());
}
""",
            "src/stats.ts": """
import { splitCsvLine } from "./split.js";

export function parseScoreRow(line: string): { name: string; score: number } | null {
  const cols = splitCsvLine(line);
  const rawName = cols[0];
  const rawScore = cols[1];
  if (rawName === undefined || rawScore === undefined) return null;
  const score = Number(rawScore);
  if (Number.isNaN(score)) return null;
  return { name: rawName.toLowerCase(), score };
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { parseScoreRow } from "./stats.js";

test("parseScoreRow parses valid CSV rows", () => {
  assert.deepEqual(parseScoreRow(" Ada , 98 "), { name: "ada", score: 98 });
  assert.equal(parseScoreRow("only_one"), null);
  assert.equal(parseScoreRow("ada,nan"), null);
});
""",
    ))

    tasks.append(_mf(
        "ts_mf_eval_20", "strict_null_crossfile", "TS2532",
        "Narrow stack peek/pop across stack.ts and runner.ts.",
        {
            "src/stack.ts": """
export class Stack<T> {
  private buf: T[] = [];
  push(x: T): void { this.buf.push(x); }
  pop(): T | undefined { return this.buf.pop(); }
  get size(): number { return this.buf.length; }
}
""",
            "src/runner.ts": """
import { Stack } from "./stack.js";

export function reverseJoin(words: readonly string[]): string {
  const st = new Stack<string>();
  for (const w of words) st.push(w);
  const out: string[] = [];
  while (st.size > 0) {
    out.push(st.pop().trim());
  }
  return out.join(":");
}
""",
        },
        {
            "src/stack.ts": """
export class Stack<T> {
  private buf: T[] = [];
  push(x: T): void { this.buf.push(x); }
  pop(): T | undefined { return this.buf.pop(); }
  get size(): number { return this.buf.length; }
}
""",
            "src/runner.ts": """
import { Stack } from "./stack.js";

export function reverseJoin(words: readonly string[]): string {
  const st = new Stack<string>();
  for (const w of words) st.push(w);
  const out: string[] = [];
  while (st.size > 0) {
    const item = st.pop();
    if (item !== undefined) {
      out.push(item.trim());
    }
  }
  return out.join(":");
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { reverseJoin } from "./runner.js";

test("reverseJoin reverses and trims words", () => {
  assert.equal(reverseJoin([" a ", " b ", " c "]), "c:b:a");
});
""",
    ))

    # --- 5. async_boundary (5 projects) ---
    tasks.append(_mf(
        "ts_mf_eval_21", "async_boundary", "TS18046",
        "Narrow unknown caught errors across err_fmt.ts and fetcher.ts.",
        {
            "src/err_fmt.ts": """
export function formatError(err: unknown): string {
  return err.message;
}
""",
            "src/fetcher.ts": """
import { formatError } from "./err_fmt.js";

export async function safeCall<T>(fn: () => Promise<T>): Promise<{ ok: true; value: T } | { ok: false; error: string }> {
  try {
    return { ok: true, value: await fn() };
  } catch (err) {
    return { ok: false, error: formatError(err) };
  }
}
""",
        },
        {
            "src/err_fmt.ts": """
export function formatError(err: unknown): string {
  if (err instanceof Error) return err.message;
  return String(err);
}
""",
            "src/fetcher.ts": """
import { formatError } from "./err_fmt.js";

export async function safeCall<T>(fn: () => Promise<T>): Promise<{ ok: true; value: T } | { ok: false; error: string }> {
  try {
    return { ok: true, value: await fn() };
  } catch (err: unknown) {
    return { ok: false, error: formatError(err) };
  }
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { safeCall } from "./fetcher.js";

test("safeCall catches Error and non-Error throws", async () => {
  assert.deepEqual(await safeCall(async () => 123), { ok: true, value: 123 });
  assert.deepEqual(await safeCall(async () => { throw new Error("boom"); }), { ok: false, error: "boom" });
  assert.deepEqual(await safeCall(async () => { throw "str_err"; }), { ok: false, error: "str_err" });
});
""",
    ))

    tasks.append(_mf(
        "ts_mf_eval_22", "async_boundary", "TS2322",
        "Fix un-awaited async helper across client.ts and orchestrator.ts.",
        {
            "src/client.ts": """
export async function fetchScore(id: string): Promise<number> {
  return id.length * 10;
}
""",
            "src/orchestrator.ts": """
import { fetchScore } from "./client.js";

export async function sumScores(ids: readonly string[]): Promise<number> {
  let total = 0;
  for (const id of ids) {
    total += fetchScore(id);
  }
  return total;
}
""",
        },
        {
            "src/client.ts": """
export async function fetchScore(id: string): Promise<number> {
  return id.length * 10;
}
""",
            "src/orchestrator.ts": """
import { fetchScore } from "./client.js";

export async function sumScores(ids: readonly string[]): Promise<number> {
  let total = 0;
  for (const id of ids) {
    total += await fetchScore(id);
  }
  return total;
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { sumScores } from "./orchestrator.js";

test("sumScores awaits fetchScore for each id", async () => {
  assert.equal(await sumScores(["a", "bc", "def"]), 60);
});
""",
    ))

    tasks.append(_mf(
        "ts_mf_eval_23", "async_boundary", "TS2366",
        "Fix retry loop missing return path across retry.ts and task.ts.",
        {
            "src/retry.ts": """
export async function withRetry<T>(attempts: number, fn: () => Promise<T>): Promise<T> {
  for (let i = 0; i < attempts; i++) {
    try {
      return await fn();
    } catch (e) {
      if (i === attempts - 1) throw e;
    }
  }
}
""",
            "src/task.ts": """
import { withRetry } from "./retry.js";

export async function runFlaky(failTimes: number): Promise<string> {
  let seen = 0;
  return withRetry(failTimes + 1, async () => {
    seen++;
    if (seen <= failTimes) throw new Error("retry");
    return `ok:${seen}`;
  });
}
""",
        },
        {
            "src/retry.ts": """
export async function withRetry<T>(attempts: number, fn: () => Promise<T>): Promise<T> {
  if (attempts < 1) throw new Error("attempts must be >= 1");
  let lastErr: unknown;
  for (let i = 0; i < attempts; i++) {
    try {
      return await fn();
    } catch (e: unknown) {
      lastErr = e;
    }
  }
  throw lastErr;
}
""",
            "src/task.ts": """
import { withRetry } from "./retry.js";

export async function runFlaky(failTimes: number): Promise<string> {
  let seen = 0;
  return withRetry(failTimes + 1, async () => {
    seen++;
    if (seen <= failTimes) throw new Error("retry");
    return `ok:${seen}`;
  });
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { runFlaky } from "./task.js";

test("runFlaky succeeds after transient errors", async () => {
  assert.equal(await runFlaky(2), "ok:3");
});
""",
    ))

    tasks.append(_mf(
        "ts_mf_eval_24", "async_boundary", "TS2339",
        "Fix Promise.allSettled handling across batch.ts and summary.ts.",
        {
            "src/batch.ts": """
export async function runBatch<T>(fns: readonly (() => Promise<T>)[]): Promise<PromiseSettledResult<T>[]> {
  return Promise.allSettled(fns.map((f) => f()));
}
""",
            "src/summary.ts": """
import { runBatch } from "./batch.js";

export async function collectOkValues<T>(fns: readonly (() => Promise<T>)[]): Promise<T[]> {
  const settled = await runBatch(fns);
  const out: T[] = [];
  for (const r of settled) {
    if (r.status === "ok") {
      out.push(r.value);
    }
  }
  return out;
}
""",
        },
        {
            "src/batch.ts": """
export async function runBatch<T>(fns: readonly (() => Promise<T>)[]): Promise<PromiseSettledResult<T>[]> {
  return Promise.allSettled(fns.map((f) => f()));
}
""",
            "src/summary.ts": """
import { runBatch } from "./batch.js";

export async function collectOkValues<T>(fns: readonly (() => Promise<T>)[]): Promise<T[]> {
  const settled = await runBatch(fns);
  const out: T[] = [];
  for (const r of settled) {
    if (r.status === "fulfilled") {
      out.push(r.value);
    }
  }
  return out;
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { collectOkValues } from "./summary.js";

test("collectOkValues keeps only fulfilled values", async () => {
  const res = await collectOkValues([
    async () => 1,
    async () => { throw new Error("fail"); },
    async () => 3,
  ]);
  assert.deepEqual(res, [1, 3]);
});
""",
    ))

    tasks.append(_mf(
        "ts_mf_eval_25", "async_boundary", "TS2345",
        "Fix async iterable consumption across stream.ts and consumer.ts.",
        {
            "src/stream.ts": """
export async function* rangeAsync(n: number): AsyncGenerator<number> {
  for (let i = 0; i < n; i++) {
    yield i;
  }
}
""",
            "src/consumer.ts": """
import { rangeAsync } from "./stream.js";

export async function sumRange(n: number): Promise<number> {
  let sum = 0;
  for (const x of rangeAsync(n)) {
    sum += x;
  }
  return sum;
}
""",
        },
        {
            "src/stream.ts": """
export async function* rangeAsync(n: number): AsyncGenerator<number> {
  for (let i = 0; i < n; i++) {
    yield i;
  }
}
""",
            "src/consumer.ts": """
import { rangeAsync } from "./stream.js";

export async function sumRange(n: number): Promise<number> {
  let sum = 0;
  for await (const x of rangeAsync(n)) {
    sum += x;
  }
  return sum;
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { sumRange } from "./consumer.js";

test("sumRange sums 0..n-1 asynchronously", async () => {
  assert.equal(await sumRange(5), 10);
});
""",
    ))

    # --- 6. branded_readonly (5 projects) ---
    tasks.append(_mf(
        "ts_mf_eval_26", "branded_readonly", "TS2345",
        "Fix swapped branded TenantId/ProjectId across brands.ts and access.ts.",
        {
            "src/brands.ts": """
declare const tenantTag: unique symbol;
declare const projectTag: unique symbol;
export type TenantId = string & { readonly [tenantTag]: true };
export type ProjectId = string & { readonly [projectTag]: true };
export const toTenantId = (s: string): TenantId => s as TenantId;
export const toProjectId = (s: string): ProjectId => s as ProjectId;
""",
            "src/access.ts": """
import { toProjectId, toTenantId, type ProjectId, type TenantId } from "./brands.js";

export function formatScope(tenant: TenantId, project: ProjectId): string {
  return `${tenant}/${project}`;
}

export function buildScope(rawTenant: string, rawProject: string): string {
  return formatScope(toProjectId(rawProject), toTenantId(rawTenant));
}
""",
        },
        {
            "src/brands.ts": """
declare const tenantTag: unique symbol;
declare const projectTag: unique symbol;
export type TenantId = string & { readonly [tenantTag]: true };
export type ProjectId = string & { readonly [projectTag]: true };
export const toTenantId = (s: string): TenantId => s as TenantId;
export const toProjectId = (s: string): ProjectId => s as ProjectId;
""",
            "src/access.ts": """
import { toProjectId, toTenantId, type ProjectId, type TenantId } from "./brands.js";

export function formatScope(tenant: TenantId, project: ProjectId): string {
  return `${tenant}/${project}`;
}

export function buildScope(rawTenant: string, rawProject: string): string {
  return formatScope(toTenantId(rawTenant), toProjectId(rawProject));
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { buildScope } from "./access.js";

test("buildScope preserves branded TenantId/ProjectId order", () => {
  assert.equal(buildScope("acme", "knurl"), "acme/knurl");
});
""",
    ))

    tasks.append(_mf(
        "ts_mf_eval_27", "branded_readonly", "TS2540",
        "Avoid mutating Readonly<Config> across config.ts and override.ts.",
        {
            "src/config.ts": """
export interface AppConfig {
  readonly env: "dev" | "prod";
  readonly workers: number;
}
""",
            "src/override.ts": """
import type { AppConfig } from "./config.js";

export function scaleWorkers(cfg: AppConfig, factor: number): AppConfig {
  cfg.workers = cfg.workers * factor;
  return cfg;
}
""",
        },
        {
            "src/config.ts": """
export interface AppConfig {
  readonly env: "dev" | "prod";
  readonly workers: number;
}
""",
            "src/override.ts": """
import type { AppConfig } from "./config.js";

export function scaleWorkers(cfg: AppConfig, factor: number): AppConfig {
  return { ...cfg, workers: cfg.workers * factor };
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { scaleWorkers } from "./override.js";

test("scaleWorkers returns new immutable AppConfig", () => {
  const base = { env: "prod" as const, workers: 4 };
  const scaled = scaleWorkers(base, 3);
  assert.deepEqual(scaled, { env: "prod", workers: 12 });
  assert.equal(base.workers, 4);
});
""",
    ))

    tasks.append(_mf(
        "ts_mf_eval_28", "branded_readonly", "TS2322",
        "Preserve literal template event names across topics.ts and pub.ts.",
        {
            "src/topics.ts": """
export type Domain = "auth" | "billing";
export type TopicName = `${Domain}.${string}`;
export function validateTopic(t: TopicName): string { return t; }
""",
            "src/pub.ts": """
import { validateTopic, type Domain } from "./topics.js";

export function makeTopic(domain: Domain, action: string): string {
  const topic = domain + ":" + action;
  return validateTopic(topic);
}
""",
        },
        {
            "src/topics.ts": """
export type Domain = "auth" | "billing";
export type TopicName = `${Domain}.${string}`;
export function validateTopic(t: TopicName): string { return t; }
""",
            "src/pub.ts": """
import { validateTopic, type Domain, type TopicName } from "./topics.js";

export function makeTopic(domain: Domain, action: string): string {
  const topic: TopicName = `${domain}.${action}`;
  return validateTopic(topic);
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { makeTopic } from "./pub.js";

test("makeTopic produces template-literal TopicName", () => {
  assert.equal(makeTopic("auth", "login"), "auth.login");
  assert.equal(makeTopic("billing", "paid"), "billing.paid");
});
""",
    ))

    tasks.append(_mf(
        "ts_mf_eval_29", "branded_readonly", "TS2339",
        "Avoid mutating readonly tuple/array across points.ts and path.ts.",
        {
            "src/points.ts": """
export type Coord = readonly [number, number];
export function origin(): Coord { return [0, 0] as const; }
""",
            "src/path.ts": """
import type { Coord } from "./points.js";

export function shiftPath(path: readonly Coord[], dx: number, dy: number): Coord[] {
  const out: Coord[] = [];
  for (const pt of path) {
    pt[0] += dx;
    pt[1] += dy;
    out.push(pt);
  }
  return out;
}
""",
        },
        {
            "src/points.ts": """
export type Coord = readonly [number, number];
export function origin(): Coord { return [0, 0] as const; }
""",
            "src/path.ts": """
import type { Coord } from "./points.js";

export function shiftPath(path: readonly Coord[], dx: number, dy: number): Coord[] {
  return path.map(([x, y]): Coord => [x + dx, y + dy]);
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { shiftPath } from "./path.js";

test("shiftPath translates coordinates immutably", () => {
  const pts = [[1, 2] as const, [3, 4] as const];
  assert.deepEqual(shiftPath(pts, 10, -1), [[11, 1], [13, 3]]);
  assert.deepEqual(pts[0], [1, 2]);
});
""",
    ))

    tasks.append(_mf(
        "ts_mf_eval_30", "branded_readonly", "TS2741",
        "Ensure exhaustive Record<Env, string> across env.ts and endpoints.ts.",
        {
            "src/env.ts": """
export type Env = "local" | "staging" | "prod";
""",
            "src/endpoints.ts": """
import type { Env } from "./env.js";

export const ENDPOINTS: Record<Env, string> = {
  local: "http://127.0.0.1:8080",
  prod: "https://api.knurl.build",
};

export function getEndpoint(env: Env): string {
  return ENDPOINTS[env];
}
""",
        },
        {
            "src/env.ts": """
export type Env = "local" | "staging" | "prod";
""",
            "src/endpoints.ts": """
import type { Env } from "./env.js";

export const ENDPOINTS: Record<Env, string> = {
  local: "http://127.0.0.1:8080",
  staging: "https://staging.knurl.build",
  prod: "https://api.knurl.build",
};

export function getEndpoint(env: Env): string {
  return ENDPOINTS[env];
}
""",
        },
        """
import test from "node:test";
import assert from "node:assert/strict";
import { getEndpoint } from "./endpoints.js";

test("ENDPOINTS maps all Env variants", () => {
  assert.equal(getEndpoint("local"), "http://127.0.0.1:8080");
  assert.ok(getEndpoint("staging").startsWith("https://"));
  assert.equal(getEndpoint("prod"), "https://api.knurl.build");
});
""",
    ))

    return tasks


def main() -> None:
    tasks = build_tasks()
    print(f"Verifying {len(tasks)} multi-file TypeScript eval tasks...")
    cfg = load_ts_rewards_config()
    verified: list[dict[str, Any]] = []
    failures: list[str] = []

    for idx, t in enumerate(tasks, 1):
        broken_ok, broken_err = capture_ts_multifile_error(t["broken_files"], test_code=t["test_code"])
        if broken_ok:
            failures.append(f"{t['task_id']}: broken_files unexpectedly compiled cleanly!")
            continue

        t["compiler_error"] = broken_err
        mf_task = TsMultiFileTask.from_dict(t)
        res = verify_ts_multifile_candidate(
            mf_task,
            "",
            rewards_config=cfg,
            is_raw_files=True,
            raw_files=t["reference_files"],
        )
        if res.anti_cheat_triggered:
            failures.append(f"{t['task_id']}: reference anti-cheat: {res.anti_cheat_violations}")
            continue
        if not res.compile_pass:
            failures.append(f"{t['task_id']}: reference tsc fail: {res.check_stderr}")
            continue
        if not res.tests_pass:
            failures.append(f"{t['task_id']}: reference tests fail: {res.test_output}")
            continue
        if not res.strict_clean:
            failures.append(f"{t['task_id']}: reference strict lint fail: {res.strict_stderr}")
            continue
        verified.append(t)
        if idx % 10 == 0 or idx == len(tasks):
            print(f"  [{idx:2d}/{len(tasks)}] verified={len(verified)} failures={len(failures)}", flush=True)

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for item in verified:
            f.write(json.dumps(item) + "\n")
    print(f"SUCCESS: {len(verified)}/{len(tasks)} multi-file TS eval tasks verified -> {OUT_PATH}")


if __name__ == "__main__":
    main()
