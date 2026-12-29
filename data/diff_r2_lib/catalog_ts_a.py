"""Clean-room TypeScript Diff-R2 codebases (part A: 7 train families)."""

from __future__ import annotations

from .types import CodebaseSpec, EditDelta

TS_SPECS_A: tuple[CodebaseSpec, ...] = (
    # =========================================================================
    # 1. ts_event_bus — Typed pub/sub event bus with topic patterns
    # =========================================================================
    CodebaseSpec(
        family="ts_event_bus",
        language="typescript",
        split="train",
        file_path="event_bus.ts",
        all_symbols=(
            "Subscription",
            "DispatchReport",
            "topicMatches",
            "EventBus",
            "summarizeTopics",
        ),
        base_code='''export interface Subscription {
  readonly id: number;
  readonly pattern: string;
  readonly priority: number;
  readonly once: boolean;
  readonly handler: (payload: string) => void;
}

export interface DispatchReport {
  readonly delivered: number;
  readonly failed: number;
  readonly matchedIds: number[];
}

export function topicMatches(pattern: string, topic: string): boolean {
  if (pattern === topic) {
    return true;
  }
  const pParts = pattern.split(".");
  const tParts = topic.split(".");
  if (pParts.length !== tParts.length) {
    return false;
  }
  for (let i = 0; i < pParts.length; i++) {
    if (pParts[i] !== "*" && pParts[i] !== tParts[i]) {
      return false;
    }
  }
  return true;
}

export class EventBus {
  private nextId: number = 1;
  private subs: Subscription[] = [];
  private deadLetters: Array<{ topic: string; payload: string }> = [];

  subscribe(
    pattern: string,
    handler: (payload: string) => void,
    priority: number = 0,
    once: boolean = false
  ): number {
    const id = this.nextId++;
    this.subs.push({ id, pattern, priority, once, handler });
    this.subs.sort((a, b) => b.priority - a.priority || a.id - b.id);
    return id;
  }

  unsubscribe(id: number): boolean {
    const before = this.subs.length;
    this.subs = this.subs.filter((s) => s.id !== id);
    return this.subs.length < before;
  }

  publish(topic: string, payload: string): DispatchReport {
    const matched = this.subs.filter((s) => topicMatches(s.pattern, topic));
    if (matched.length === 0) {
      this.deadLetters.push({ topic, payload });
      return { delivered: 0, failed: 0, matchedIds: [] };
    }
    let delivered = 0;
    let failed = 0;
    const matchedIds: number[] = [];
    const toRemove = new Set<number>();
    for (const sub of matched) {
      matchedIds.push(sub.id);
      if (sub.once) {
        toRemove.add(sub.id);
      }
      try {
        sub.handler(payload);
        delivered++;
      } catch {
        failed++;
      }
    }
    if (toRemove.size > 0) {
      this.subs = this.subs.filter((s) => !toRemove.has(s.id));
    }
    return { delivered, failed, matchedIds };
  }

  getDeadLetters(): Array<{ topic: string; payload: string }> {
    return this.deadLetters.slice();
  }

  countSubscriptions(pattern?: string): number {
    if (pattern === undefined) {
      return this.subs.length;
    }
    return this.subs.filter((s) => s.pattern === pattern).length;
  }
}

export function summarizeTopics(topics: readonly string[]): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const t of topics) {
    const root = t.split(".")[0] ?? "";
    counts[root] = (counts[root] ?? 0) + 1;
  }
  return counts;
}
''',
        test_header='import assert from "node:assert/strict";\nimport * as api from "./event_bus";\n',
        base_tests="""
const bus = new api.EventBus();
const seen: string[] = [];
bus.subscribe("orders.*", (p) => seen.push("w:" + p), 1);
bus.subscribe("orders.created", (p) => seen.push("e:" + p), 5, true);
const r1 = bus.publish("orders.created", "100");
assert.equal(r1.delivered, 2);
assert.deepEqual(seen, ["e:100", "w:100"]);
assert.equal(bus.countSubscriptions(), 1);
""",
        test_footer='console.log("OK");\n',
        deltas=(
            EditDelta(
                delta_id="multi_segment_wildcard",
                instruction="Extend `topicMatches` to support a trailing `#` multi-level wildcard segment (e.g., `orders.#` matches `orders.created` and `orders.eu.shipped`, requiring at least one segment after the prefix).",
                old_block='''export function topicMatches(pattern: string, topic: string): boolean {
  if (pattern === topic) {
    return true;
  }
  const pParts = pattern.split(".");
  const tParts = topic.split(".");
  if (pParts.length !== tParts.length) {
    return false;
  }
  for (let i = 0; i < pParts.length; i++) {
    if (pParts[i] !== "*" && pParts[i] !== tParts[i]) {
      return false;
    }
  }
  return true;
}''',
                new_block='''export function topicMatches(pattern: string, topic: string): boolean {
  if (pattern === topic) {
    return true;
  }
  const pParts = pattern.split(".");
  const tParts = topic.split(".");
  if (pParts[pParts.length - 1] === "#") {
    const prefixLen = pParts.length - 1;
    if (tParts.length <= prefixLen) {
      return false;
    }
    for (let i = 0; i < prefixLen; i++) {
      if (pParts[i] !== "*" && pParts[i] !== tParts[i]) {
        return false;
      }
    }
    return true;
  }
  if (pParts.length !== tParts.length) {
    return false;
  }
  for (let i = 0; i < pParts.length; i++) {
    if (pParts[i] !== "*" && pParts[i] !== tParts[i]) {
      return false;
    }
  }
  return true;
}''',
                touched_symbols=("topicMatches",),
                test_body="""
assert.equal(api.topicMatches("orders.#", "orders.eu.shipped"), true);
assert.equal(api.topicMatches("orders.#", "orders"), false);
""",
                base_behavior_test="""
assert.equal(api.topicMatches("orders.#", "orders.eu.shipped"), false);
""",
            ),
            EditDelta(
                delta_id="reject_empty_pattern",
                instruction="In `EventBus.subscribe`, trim `pattern` and throw an `Error('pattern must be non-empty')` if the trimmed pattern is empty.",
                old_block='''  subscribe(
    pattern: string,
    handler: (payload: string) => void,
    priority: number = 0,
    once: boolean = false
  ): number {
    const id = this.nextId++;
    this.subs.push({ id, pattern, priority, once, handler });''',
                new_block='''  subscribe(
    pattern: string,
    handler: (payload: string) => void,
    priority: number = 0,
    once: boolean = false
  ): number {
    const clean = pattern.trim();
    if (!clean) {
      throw new Error("pattern must be non-empty");
    }
    const id = this.nextId++;
    this.subs.push({ id, pattern: clean, priority, once, handler });''',
                touched_symbols=("EventBus",),
                test_body="""
const b = new api.EventBus();
assert.throws(() => b.subscribe("   ", () => {}));
""",
                base_behavior_test="""
const b = new api.EventBus();
assert.equal(b.subscribe("a.b", () => {}), 1);
""",
            ),
            EditDelta(
                delta_id="dead_letter_on_all_failed",
                instruction="In `EventBus.publish`, also record the event in `deadLetters` if all matched handlers threw errors (`delivered === 0 && failed > 0`).",
                old_block='''    if (toRemove.size > 0) {
      this.subs = this.subs.filter((s) => !toRemove.has(s.id));
    }
    return { delivered, failed, matchedIds };''',
                new_block='''    if (toRemove.size > 0) {
      this.subs = this.subs.filter((s) => !toRemove.has(s.id));
    }
    if (delivered === 0 && failed > 0) {
      this.deadLetters.push({ topic, payload });
    }
    return { delivered, failed, matchedIds };''',
                touched_symbols=("EventBus",),
                test_body="""
const b = new api.EventBus();
b.subscribe("fail.ev", () => { throw new Error("boom"); });
const rep = b.publish("fail.ev", "x");
assert.equal(rep.failed, 1);
assert.equal(b.getDeadLetters().length, 1);
""",
                base_behavior_test="""
const b = new api.EventBus();
b.subscribe("fail.ev", () => { throw new Error("boom"); });
b.publish("fail.ev", "x");
assert.equal(b.getDeadLetters().length, 0);
""",
            ),
            EditDelta(
                delta_id="drain_dead_letters_flag",
                instruction="Add an optional `clear: boolean = false` flag to `EventBus.getDeadLetters` that empties `this.deadLetters` after copying when `clear` is `true`.",
                old_block='''  getDeadLetters(): Array<{ topic: string; payload: string }> {
    return this.deadLetters.slice();
  }''',
                new_block='''  getDeadLetters(clear: boolean = false): Array<{ topic: string; payload: string }> {
    const out = this.deadLetters.slice();
    if (clear) {
      this.deadLetters = [];
    }
    return out;
  }''',
                touched_symbols=("EventBus",),
                test_body="""
const b = new api.EventBus();
b.publish("unhandled.x", "p");
assert.equal(b.getDeadLetters(true).length, 1);
assert.equal(b.getDeadLetters().length, 0);
""",
                base_behavior_test="""
const b = new api.EventBus();
b.publish("unhandled.x", "p");
assert.equal(b.getDeadLetters().length, 1);
assert.equal(b.getDeadLetters().length, 1);
""",
            ),
            EditDelta(
                delta_id="summarize_skip_empty_topics",
                instruction="Update `summarizeTopics` to skip empty/whitespace-only topic strings and normalize the root namespace to lowercase.",
                old_block='''export function summarizeTopics(topics: readonly string[]): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const t of topics) {
    const root = t.split(".")[0] ?? "";
    counts[root] = (counts[root] ?? 0) + 1;
  }
  return counts;
}''',
                new_block='''export function summarizeTopics(topics: readonly string[]): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const t of topics) {
    const trimmed = t.trim();
    if (!trimmed) {
      continue;
    }
    const root = (trimmed.split(".")[0] ?? "").toLowerCase();
    counts[root] = (counts[root] ?? 0) + 1;
  }
  return counts;
}''',
                touched_symbols=("summarizeTopics",),
                test_body="""
assert.deepEqual(api.summarizeTopics(["Orders.new", "orders.paid", "  ", ""]), { orders: 2 });
""",
                base_behavior_test="""
assert.deepEqual(api.summarizeTopics(["orders.new", "auth.login"]), { orders: 1, auth: 1 });
""",
            ),
        ),
    ),
    # =========================================================================
    # 2. ts_query_builder — Parameterized filter & pagination query builder
    # =========================================================================
    CodebaseSpec(
        family="ts_query_builder",
        language="typescript",
        split="train",
        file_path="query_builder.ts",
        all_symbols=(
            "FilterClause",
            "SortSpec",
            "BuiltQuery",
            "validateIdentifier",
            "buildWhere",
            "buildOrderBy",
            "encodeCursor",
            "buildSelectQuery",
        ),
        base_code='''export interface FilterClause {
  readonly column: string;
  readonly op: "=" | "!=" | ">" | ">=" | "<" | "<=" | "IN";
  readonly value: string | number | readonly (string | number)[];
}

export interface SortSpec {
  readonly column: string;
  readonly direction: "ASC" | "DESC";
}

export interface BuiltQuery {
  readonly sql: string;
  readonly params: Array<string | number>;
}

const IDENT_RE = /^[a-zA-Z_][a-zA-Z0-9_]*$/;

export function validateIdentifier(name: string): string {
  if (!IDENT_RE.test(name)) {
    throw new Error(`invalid identifier: ${name}`);
  }
  return name;
}

export function buildWhere(
  filters: readonly FilterClause[],
  startIndex: number = 1
): { clause: string; params: Array<string | number> } {
  if (filters.length === 0) {
    return { clause: "", params: [] };
  }
  const parts: string[] = [];
  const params: Array<string | number> = [];
  let idx = startIndex;
  for (const f of filters) {
    const col = validateIdentifier(f.column);
    if (f.op === "IN") {
      if (!Array.isArray(f.value) || f.value.length === 0) {
        throw new Error("IN filter requires a non-empty array");
      }
      const placeholders: string[] = [];
      for (const item of f.value) {
        placeholders.push(`$${idx++}`);
        params.push(item);
      }
      parts.push(`${col} IN (${placeholders.join(", ")})`);
    } else {
      if (Array.isArray(f.value)) {
        throw new Error(`scalar op ${f.op} does not accept array`);
      }
      parts.push(`${col} ${f.op} $${idx++}`);
      params.push(f.value as string | number);
    }
  }
  return { clause: "WHERE " + parts.join(" AND "), params };
}

export function buildOrderBy(sorts: readonly SortSpec[]): string {
  if (sorts.length === 0) {
    return "";
  }
  const items = sorts.map((s) => `${validateIdentifier(s.column)} ${s.direction}`);
  return "ORDER BY " + items.join(", ");
}

export function encodeCursor(page: number, limit: number): string {
  if (page < 1 || limit < 1) {
    throw new Error("page and limit must be >= 1");
  }
  const offset = (page - 1) * limit;
  return `p=${page};l=${limit};o=${offset}`;
}

export function buildSelectQuery(
  table: string,
  columns: readonly string[],
  filters: readonly FilterClause[] = [],
  sorts: readonly SortSpec[] = [],
  limit?: number
): BuiltQuery {
  const tbl = validateIdentifier(table);
  const cols = columns.length > 0 ? columns.map(validateIdentifier).join(", ") : "*";
  const where = buildWhere(filters, 1);
  const order = buildOrderBy(sorts);
  const segments = [`SELECT ${cols} FROM ${tbl}`];
  if (where.clause) {
    segments.push(where.clause);
  }
  if (order) {
    segments.push(order);
  }
  const params = where.params.slice();
  if (limit !== undefined) {
    if (limit < 0) {
      throw new Error("limit must be non-negative");
    }
    segments.push(`LIMIT $${params.length + 1}`);
    params.push(limit);
  }
  return { sql: segments.join(" "), params };
}
''',
        test_header='import assert from "node:assert/strict";\nimport * as api from "./query_builder";\n',
        base_tests="""
const q = api.buildSelectQuery("orders", ["id", "total"], [{ column: "status", op: "=", value: "paid" }], [{ column: "id", direction: "DESC" }], 25);
assert.equal(q.sql, "SELECT id, total FROM orders WHERE status = $1 ORDER BY id DESC LIMIT $2");
assert.deepEqual(q.params, ["paid", 25]);
""",
        test_footer='console.log("OK");\n',
        deltas=(
            EditDelta(
                delta_id="allow_qualified_table_col",
                instruction="Update `validateIdentifier` to also allow single-dot table-qualified identifiers like `orders.id` (each side matching `^[a-zA-Z_][a-zA-Z0-9_]*$`).",
                old_block='''export function validateIdentifier(name: string): string {
  if (!IDENT_RE.test(name)) {
    throw new Error(`invalid identifier: ${name}`);
  }
  return name;
}''',
                new_block='''export function validateIdentifier(name: string): string {
  const parts = name.split(".");
  if (parts.length > 2 || parts.some((p) => !IDENT_RE.test(p))) {
    throw new Error(`invalid identifier: ${name}`);
  }
  return name;
}''',
                touched_symbols=("validateIdentifier",),
                test_body="""
assert.equal(api.validateIdentifier("orders.total"), "orders.total");
assert.throws(() => api.validateIdentifier("a.b.c"));
""",
                base_behavior_test="""
assert.throws(() => api.validateIdentifier("orders.total"));
""",
            ),
            EditDelta(
                delta_id="where_empty_in_false",
                instruction="Update `buildWhere` so an `IN` filter with an empty array produces `1 = 0` instead of throwing an error.",
                old_block='''    if (f.op === "IN") {
      if (!Array.isArray(f.value) || f.value.length === 0) {
        throw new Error("IN filter requires a non-empty array");
      }
      const placeholders: string[] = [];''',
                new_block='''    if (f.op === "IN") {
      if (!Array.isArray(f.value)) {
        throw new Error("IN filter requires an array");
      }
      if (f.value.length === 0) {
        parts.push("1 = 0");
        continue;
      }
      const placeholders: string[] = [];''',
                touched_symbols=("buildWhere",),
                test_body="""
const w = api.buildWhere([{ column: "id", op: "IN", value: [] }]);
assert.equal(w.clause, "WHERE 1 = 0");
assert.deepEqual(w.params, []);
""",
                base_behavior_test="""
assert.throws(() => api.buildWhere([{ column: "id", op: "IN", value: [] }]));
""",
            ),
            EditDelta(
                delta_id="order_by_dedupe_columns",
                instruction="Update `buildOrderBy` to deduplicate repeated sort columns, keeping only the first occurrence of each column.",
                old_block='''export function buildOrderBy(sorts: readonly SortSpec[]): string {
  if (sorts.length === 0) {
    return "";
  }
  const items = sorts.map((s) => `${validateIdentifier(s.column)} ${s.direction}`);
  return "ORDER BY " + items.join(", ");
}''',
                new_block='''export function buildOrderBy(sorts: readonly SortSpec[]): string {
  if (sorts.length === 0) {
    return "";
  }
  const seen = new Set<string>();
  const items: string[] = [];
  for (const s of sorts) {
    const col = validateIdentifier(s.column);
    if (seen.has(col)) {
      continue;
    }
    seen.add(col);
    items.push(`${col} ${s.direction}`);
  }
  return "ORDER BY " + items.join(", ");
}''',
                touched_symbols=("buildOrderBy",),
                test_body="""
assert.equal(api.buildOrderBy([{ column: "id", direction: "ASC" }, { column: "id", direction: "DESC" }]), "ORDER BY id ASC");
""",
                base_behavior_test="""
assert.equal(api.buildOrderBy([{ column: "id", direction: "ASC" }, { column: "id", direction: "DESC" }]), "ORDER BY id ASC, id DESC");
""",
            ),
            EditDelta(
                delta_id="encode_cursor_max_limit_clamp",
                instruction="Add an optional `maxLimit: number = 1000` parameter to `encodeCursor` that clamps `limit` to `Math.min(limit, maxLimit)` before computing `offset` and encoding the cursor.",
                old_block='''export function encodeCursor(page: number, limit: number): string {
  if (page < 1 || limit < 1) {
    throw new Error("page and limit must be >= 1");
  }
  const offset = (page - 1) * limit;
  return `p=${page};l=${limit};o=${offset}`;
}''',
                new_block='''export function encodeCursor(page: number, limit: number, maxLimit: number = 1000): string {
  if (page < 1 || limit < 1 || maxLimit < 1) {
    throw new Error("page, limit, and maxLimit must be >= 1");
  }
  const effLimit = Math.min(limit, maxLimit);
  const offset = (page - 1) * effLimit;
  return `p=${page};l=${effLimit};o=${offset}`;
}''',
                touched_symbols=("encodeCursor",),
                test_body="""
assert.equal(api.encodeCursor(3, 500, 100), "p=3;l=100;o=200");
""",
                base_behavior_test="""
assert.equal(api.encodeCursor(3, 50), "p=3;l=50;o=100");
""",
            ),
            EditDelta(
                delta_id="select_offset_param",
                instruction="Add an optional `offset?: number` parameter to `buildSelectQuery` that validates `offset >= 0` and appends `OFFSET $<next>` with `offset` added to `params` when provided.",
                old_block='''export function buildSelectQuery(
  table: string,
  columns: readonly string[],
  filters: readonly FilterClause[] = [],
  sorts: readonly SortSpec[] = [],
  limit?: number
): BuiltQuery {
  const tbl = validateIdentifier(table);
  const cols = columns.length > 0 ? columns.map(validateIdentifier).join(", ") : "*";
  const where = buildWhere(filters, 1);
  const order = buildOrderBy(sorts);
  const segments = [`SELECT ${cols} FROM ${tbl}`];
  if (where.clause) {
    segments.push(where.clause);
  }
  if (order) {
    segments.push(order);
  }
  const params = where.params.slice();
  if (limit !== undefined) {
    if (limit < 0) {
      throw new Error("limit must be non-negative");
    }
    segments.push(`LIMIT $${params.length + 1}`);
    params.push(limit);
  }
  return { sql: segments.join(" "), params };
}''',
                new_block='''export function buildSelectQuery(
  table: string,
  columns: readonly string[],
  filters: readonly FilterClause[] = [],
  sorts: readonly SortSpec[] = [],
  limit?: number,
  offset?: number
): BuiltQuery {
  const tbl = validateIdentifier(table);
  const cols = columns.length > 0 ? columns.map(validateIdentifier).join(", ") : "*";
  const where = buildWhere(filters, 1);
  const order = buildOrderBy(sorts);
  const segments = [`SELECT ${cols} FROM ${tbl}`];
  if (where.clause) {
    segments.push(where.clause);
  }
  if (order) {
    segments.push(order);
  }
  const params = where.params.slice();
  if (limit !== undefined) {
    if (limit < 0) {
      throw new Error("limit must be non-negative");
    }
    segments.push(`LIMIT $${params.length + 1}`);
    params.push(limit);
  }
  if (offset !== undefined) {
    if (offset < 0) {
      throw new Error("offset must be non-negative");
    }
    segments.push(`OFFSET $${params.length + 1}`);
    params.push(offset);
  }
  return { sql: segments.join(" "), params };
}''',
                touched_symbols=("buildSelectQuery",),
                test_body="""
const q = api.buildSelectQuery("users", ["id"], [], [], 10, 20);
assert.equal(q.sql, "SELECT id FROM users LIMIT $1 OFFSET $2");
assert.deepEqual(q.params, [10, 20]);
""",
                base_behavior_test="""
const q = api.buildSelectQuery("users", ["id"], [], [], 10);
assert.equal(q.sql, "SELECT id FROM users LIMIT $1");
""",
            ),
        ),
    ),
    # =========================================================================
    # 3. ts_retry_queue — Deterministic priority job queue with backoff & leases
    # =========================================================================
    CodebaseSpec(
        family="ts_retry_queue",
        language="typescript",
        split="train",
        file_path="retry_queue.ts",
        all_symbols=(
            "JobRecord",
            "RetryQueue",
            "nextDelayMs",
        ),
        base_code='''export interface JobRecord {
  readonly id: string;
  readonly dedupeKey: string;
  readonly priority: number;
  attempts: number;
  readonly maxAttempts: number;
  availableAt: number;
  leaseUntil: number | null;
  status: "PENDING" | "IN_FLIGHT" | "DONE" | "DEAD";
}

export function nextDelayMs(attempts: number, baseMs: number, maxMs: number): number {
  if (attempts <= 0) {
    return 0;
  }
  const exp = baseMs * Math.pow(2, attempts - 1);
  return Math.min(maxMs, exp);
}

export class RetryQueue {
  private jobs: Map<string, JobRecord> = new Map();
  private activeKeys: Set<string> = new Set();

  enqueue(
    id: string,
    dedupeKey: string,
    priority: number,
    now: number,
    maxAttempts: number = 3
  ): boolean {
    if (this.jobs.has(id) || this.activeKeys.has(dedupeKey)) {
      return false;
    }
    const rec: JobRecord = {
      id,
      dedupeKey,
      priority,
      attempts: 0,
      maxAttempts,
      availableAt: now,
      leaseUntil: null,
      status: "PENDING",
    };
    this.jobs.set(id, rec);
    this.activeKeys.add(dedupeKey);
    return true;
  }

  reclaimExpired(now: number): number {
    let reclaimed = 0;
    for (const job of this.jobs.values()) {
      if (job.status === "IN_FLIGHT" && job.leaseUntil !== null && job.leaseUntil <= now) {
        job.status = "PENDING";
        job.leaseUntil = null;
        job.availableAt = now;
        reclaimed++;
      }
    }
    return reclaimed;
  }

  leaseNext(now: number, leaseMs: number): JobRecord | null {
    this.reclaimExpired(now);
    const ready: JobRecord[] = [];
    for (const job of this.jobs.values()) {
      if (job.status === "PENDING" && job.availableAt <= now) {
        ready.push(job);
      }
    }
    if (ready.length === 0) {
      return null;
    }
    ready.sort((a, b) => b.priority - a.priority || a.availableAt - b.availableAt || a.id.localeCompare(b.id));
    const chosen = ready[0]!;
    chosen.status = "IN_FLIGHT";
    chosen.attempts += 1;
    chosen.leaseUntil = now + leaseMs;
    return chosen;
  }

  ack(id: string): boolean {
    const job = this.jobs.get(id);
    if (!job || job.status !== "IN_FLIGHT") {
      return false;
    }
    job.status = "DONE";
    job.leaseUntil = null;
    this.activeKeys.delete(job.dedupeKey);
    return true;
  }

  nack(id: string, now: number, baseBackoffMs: number, maxBackoffMs: number): "RETRY" | "DEAD" | "IGNORED" {
    const job = this.jobs.get(id);
    if (!job || job.status !== "IN_FLIGHT") {
      return "IGNORED";
    }
    job.leaseUntil = null;
    if (job.attempts >= job.maxAttempts) {
      job.status = "DEAD";
      this.activeKeys.delete(job.dedupeKey);
      return "DEAD";
    }
    job.status = "PENDING";
    job.availableAt = now + nextDelayMs(job.attempts, baseBackoffMs, maxBackoffMs);
    return "RETRY";
  }

  countsByStatus(): Record<string, number> {
    const res: Record<string, number> = { PENDING: 0, IN_FLIGHT: 0, DONE: 0, DEAD: 0 };
    for (const job of this.jobs.values()) {
      res[job.status] = (res[job.status] ?? 0) + 1;
    }
    return res;
  }
}
''',
        test_header='import assert from "node:assert/strict";\nimport * as api from "./retry_queue";\n',
        base_tests="""
const q = new api.RetryQueue();
assert.equal(q.enqueue("j1", "k1", 1, 0, 2), true);
assert.equal(q.enqueue("j2", "k1", 5, 0, 2), false);
const l = q.leaseNext(0, 100);
assert.equal(l?.id, "j1");
assert.equal(q.nack("j1", 10, 50, 500), "RETRY");
assert.equal(q.leaseNext(59, 100), null);
assert.equal(q.leaseNext(60, 100)?.id, "j1");
assert.equal(q.nack("j1", 70, 50, 500), "DEAD");
""",
        test_footer='console.log("OK");\n',
        deltas=(
            EditDelta(
                delta_id="next_delay_linear_mode",
                instruction="Add an optional `linear: boolean = false` flag to `nextDelayMs` that computes `Math.min(maxMs, baseMs * attempts)` instead of exponential backoff when enabled.",
                old_block='''export function nextDelayMs(attempts: number, baseMs: number, maxMs: number): number {
  if (attempts <= 0) {
    return 0;
  }
  const exp = baseMs * Math.pow(2, attempts - 1);
  return Math.min(maxMs, exp);
}''',
                new_block='''export function nextDelayMs(
  attempts: number,
  baseMs: number,
  maxMs: number,
  linear: boolean = false
): number {
  if (attempts <= 0) {
    return 0;
  }
  const raw = linear ? baseMs * attempts : baseMs * Math.pow(2, attempts - 1);
  return Math.min(maxMs, raw);
}''',
                touched_symbols=("nextDelayMs",),
                test_body="""
assert.equal(api.nextDelayMs(3, 100, 1000, true), 300);
assert.equal(api.nextDelayMs(3, 100, 1000, false), 400);
""",
                base_behavior_test="""
assert.equal(api.nextDelayMs(3, 100, 1000), 400);
""",
            ),
            EditDelta(
                delta_id="enqueue_validate_max_attempts",
                instruction="In `RetryQueue.enqueue`, throw an `Error('maxAttempts must be >= 1')` if `maxAttempts < 1`.",
                old_block='''  enqueue(
    id: string,
    dedupeKey: string,
    priority: number,
    now: number,
    maxAttempts: number = 3
  ): boolean {
    if (this.jobs.has(id) || this.activeKeys.has(dedupeKey)) {
      return false;
    }''',
                new_block='''  enqueue(
    id: string,
    dedupeKey: string,
    priority: number,
    now: number,
    maxAttempts: number = 3
  ): boolean {
    if (maxAttempts < 1) {
      throw new Error("maxAttempts must be >= 1");
    }
    if (this.jobs.has(id) || this.activeKeys.has(dedupeKey)) {
      return false;
    }''',
                touched_symbols=("RetryQueue",),
                test_body="""
const q = new api.RetryQueue();
assert.throws(() => q.enqueue("bad", "kbad", 1, 0, 0));
""",
                base_behavior_test="""
const q = new api.RetryQueue();
assert.equal(q.enqueue("ok", "kok", 1, 0, 0), true);
""",
            ),
            EditDelta(
                delta_id="reclaim_marks_exhausted_dead",
                instruction="Fix `RetryQueue.reclaimExpired` so an expired `IN_FLIGHT` job whose `attempts >= maxAttempts` transitions directly to `'DEAD'` (and releases its `dedupeKey` from `activeKeys`) instead of returning to `'PENDING'`.",
                old_block='''      if (job.status === "IN_FLIGHT" && job.leaseUntil !== null && job.leaseUntil <= now) {
        job.status = "PENDING";
        job.leaseUntil = null;
        job.availableAt = now;
        reclaimed++;
      }''',
                new_block='''      if (job.status === "IN_FLIGHT" && job.leaseUntil !== null && job.leaseUntil <= now) {
        job.leaseUntil = null;
        if (job.attempts >= job.maxAttempts) {
          job.status = "DEAD";
          this.activeKeys.delete(job.dedupeKey);
        } else {
          job.status = "PENDING";
          job.availableAt = now;
        }
        reclaimed++;
      }''',
                touched_symbols=("RetryQueue",),
                test_body="""
const q = new api.RetryQueue();
q.enqueue("j1", "k1", 1, 0, 1);
q.leaseNext(0, 50);
assert.equal(q.reclaimExpired(50), 1);
assert.equal(q.countsByStatus().DEAD, 1);
""",
                base_behavior_test="""
const q = new api.RetryQueue();
q.enqueue("j1", "k1", 1, 0, 1);
q.leaseNext(0, 50);
q.reclaimExpired(50);
assert.equal(q.countsByStatus().PENDING, 1);
""",
            ),
            EditDelta(
                delta_id="lease_validate_positive_duration",
                instruction="In `RetryQueue.leaseNext`, throw an `Error('leaseMs must be positive')` when `leaseMs <= 0`.",
                old_block='''  leaseNext(now: number, leaseMs: number): JobRecord | null {
    this.reclaimExpired(now);''',
                new_block='''  leaseNext(now: number, leaseMs: number): JobRecord | null {
    if (leaseMs <= 0) {
      throw new Error("leaseMs must be positive");
    }
    this.reclaimExpired(now);''',
                touched_symbols=("RetryQueue",),
                test_body="""
const q = new api.RetryQueue();
assert.throws(() => q.leaseNext(0, 0));
""",
                base_behavior_test="""
const q = new api.RetryQueue();
assert.equal(q.leaseNext(0, 0), null);
""",
            ),
            EditDelta(
                delta_id="counts_include_total",
                instruction="Add a `TOTAL` key to the object returned by `RetryQueue.countsByStatus()` equal to `this.jobs.size`.",
                old_block='''  countsByStatus(): Record<string, number> {
    const res: Record<string, number> = { PENDING: 0, IN_FLIGHT: 0, DONE: 0, DEAD: 0 };
    for (const job of this.jobs.values()) {
      res[job.status] = (res[job.status] ?? 0) + 1;
    }
    return res;
  }''',
                new_block='''  countsByStatus(): Record<string, number> {
    const res: Record<string, number> = { PENDING: 0, IN_FLIGHT: 0, DONE: 0, DEAD: 0, TOTAL: 0 };
    for (const job of this.jobs.values()) {
      res[job.status] = (res[job.status] ?? 0) + 1;
    }
    res.TOTAL = this.jobs.size;
    return res;
  }''',
                touched_symbols=("RetryQueue",),
                test_body="""
const q = new api.RetryQueue();
q.enqueue("a", "ka", 1, 0);
q.enqueue("b", "kb", 1, 0);
assert.equal(q.countsByStatus().TOTAL, 2);
""",
                base_behavior_test="""
const q = new api.RetryQueue();
q.enqueue("a", "ka", 1, 0);
assert.equal(q.countsByStatus().TOTAL, undefined);
""",
            ),
        ),
    ),
    # =========================================================================
    # 4. ts_form_validator — Composable nested form/schema validator
    # =========================================================================
    CodebaseSpec(
        family="ts_form_validator",
        language="typescript",
        split="train",
        file_path="form_validator.ts",
        all_symbols=(
            "FieldRule",
            "ValidationError",
            "validateString",
            "validateNumber",
            "validateRecord",
            "formatErrorPaths",
        ),
        base_code='''export interface FieldRule {
  readonly name: string;
  readonly kind: "string" | "number" | "boolean";
  readonly required?: boolean;
  readonly min?: number;
  readonly max?: number;
  readonly pattern?: RegExp;
}

export interface ValidationError {
  readonly field: string;
  readonly message: string;
}

export function validateString(
  field: string,
  val: unknown,
  minLen?: number,
  maxLen?: number,
  pattern?: RegExp
): ValidationError[] {
  if (typeof val !== "string") {
    return [{ field, message: "expected string" }];
  }
  const errs: ValidationError[] = [];
  if (minLen !== undefined && val.length < minLen) {
    errs.push({ field, message: `min length ${minLen}` });
  }
  if (maxLen !== undefined && val.length > maxLen) {
    errs.push({ field, message: `max length ${maxLen}` });
  }
  if (pattern !== undefined && !pattern.test(val)) {
    errs.push({ field, message: "pattern mismatch" });
  }
  return errs;
}

export function validateNumber(
  field: string,
  val: unknown,
  min?: number,
  max?: number
): ValidationError[] {
  if (typeof val !== "number" || Number.isNaN(val)) {
    return [{ field, message: "expected number" }];
  }
  const errs: ValidationError[] = [];
  if (min !== undefined && val < min) {
    errs.push({ field, message: `min value ${min}` });
  }
  if (max !== undefined && val > max) {
    errs.push({ field, message: `max value ${max}` });
  }
  return errs;
}

export function validateRecord(
  payload: Record<string, unknown>,
  rules: readonly FieldRule[]
): ValidationError[] {
  const errors: ValidationError[] = [];
  for (const r of rules) {
    const hasVal = payload[r.name] !== undefined && payload[r.name] !== null;
    if (!hasVal) {
      if (r.required) {
        errors.push({ field: r.name, message: "required" });
      }
      continue;
    }
    const v = payload[r.name];
    if (r.kind === "string") {
      errors.push(...validateString(r.name, v, r.min, r.max, r.pattern));
    } else if (r.kind === "number") {
      errors.push(...validateNumber(r.name, v, r.min, r.max));
    } else if (typeof v !== "boolean") {
      errors.push({ field: r.name, message: "expected boolean" });
    }
  }
  return errors;
}

export function formatErrorPaths(errors: readonly ValidationError[]): string[] {
  return errors.map((e) => `${e.field}: ${e.message}`);
}
''',
        test_header='import assert from "node:assert/strict";\nimport * as api from "./form_validator";\n',
        base_tests="""
const rules: api.FieldRule[] = [
  { name: "email", kind: "string", required: true, min: 5 },
  { name: "age", kind: "number", min: 18, max: 120 },
];
assert.equal(api.validateRecord({ email: "a@b.co", age: 25 }, rules).length, 0);
assert.equal(api.validateRecord({ age: 10 }, rules).length, 2);
""",
        test_footer='console.log("OK");\n',
        deltas=(
            EditDelta(
                delta_id="string_trim_option",
                instruction="Add an optional `trim: boolean = false` parameter to `validateString` that trims `val` before checking `minLen`, `maxLen`, and `pattern`.",
                old_block='''export function validateString(
  field: string,
  val: unknown,
  minLen?: number,
  maxLen?: number,
  pattern?: RegExp
): ValidationError[] {
  if (typeof val !== "string") {
    return [{ field, message: "expected string" }];
  }
  const errs: ValidationError[] = [];
  if (minLen !== undefined && val.length < minLen) {
    errs.push({ field, message: `min length ${minLen}` });
  }
  if (maxLen !== undefined && val.length > maxLen) {
    errs.push({ field, message: `max length ${maxLen}` });
  }
  if (pattern !== undefined && !pattern.test(val)) {
    errs.push({ field, message: "pattern mismatch" });
  }
  return errs;
}''',
                new_block='''export function validateString(
  field: string,
  val: unknown,
  minLen?: number,
  maxLen?: number,
  pattern?: RegExp,
  trim: boolean = false
): ValidationError[] {
  if (typeof val !== "string") {
    return [{ field, message: "expected string" }];
  }
  const s = trim ? val.trim() : val;
  const errs: ValidationError[] = [];
  if (minLen !== undefined && s.length < minLen) {
    errs.push({ field, message: `min length ${minLen}` });
  }
  if (maxLen !== undefined && s.length > maxLen) {
    errs.push({ field, message: `max length ${maxLen}` });
  }
  if (pattern !== undefined && !pattern.test(s)) {
    errs.push({ field, message: "pattern mismatch" });
  }
  return errs;
}''',
                touched_symbols=("validateString",),
                test_body="""
assert.equal(api.validateString("u", "   ", 1, undefined, undefined, true).length, 1);
assert.equal(api.validateString("u", "  ok  ", 2, 2, undefined, true).length, 0);
""",
                base_behavior_test="""
assert.equal(api.validateString("u", "   ", 1).length, 0);
""",
            ),
            EditDelta(
                delta_id="number_reject_infinity",
                instruction="Fix `validateNumber` to reject `Infinity` and `-Infinity` (check `!Number.isFinite(val)`) as `'expected finite number'`.",
                old_block='''  if (typeof val !== "number" || Number.isNaN(val)) {
    return [{ field, message: "expected number" }];
  }''',
                new_block='''  if (typeof val !== "number" || !Number.isFinite(val)) {
    return [{ field, message: "expected finite number" }];
  }''',
                touched_symbols=("validateNumber",),
                test_body="""
const errs = api.validateNumber("n", Infinity);
assert.equal(errs.length, 1);
assert.equal(errs[0]?.message, "expected finite number");
""",
                base_behavior_test="""
assert.equal(api.validateNumber("n", Infinity).length, 0);
""",
            ),
            EditDelta(
                delta_id="validate_record_strict_unknown",
                instruction="Add an optional `rejectUnknown: boolean = false` flag to `validateRecord`. When `true`, report `{ field: key, message: 'unknown field' }` for every key in `payload` not defined in `rules` (sorted alphabetically).",
                old_block='''export function validateRecord(
  payload: Record<string, unknown>,
  rules: readonly FieldRule[]
): ValidationError[] {
  const errors: ValidationError[] = [];
  for (const r of rules) {''',
                new_block='''export function validateRecord(
  payload: Record<string, unknown>,
  rules: readonly FieldRule[],
  rejectUnknown: boolean = false
): ValidationError[] {
  const errors: ValidationError[] = [];
  if (rejectUnknown) {
    const allowed = new Set(rules.map((r) => r.name));
    for (const k of Object.keys(payload).sort()) {
      if (!allowed.has(k)) {
        errors.push({ field: k, message: "unknown field" });
      }
    }
  }
  for (const r of rules) {''',
                touched_symbols=("validateRecord",),
                test_body="""
const errs = api.validateRecord({ a: "hi", extra: 1 }, [{ name: "a", kind: "string" }], true);
assert.deepEqual(errs, [{ field: "extra", message: "unknown field" }]);
""",
                base_behavior_test="""
const errs = api.validateRecord({ a: "hi", extra: 1 }, [{ name: "a", kind: "string" }]);
assert.equal(errs.length, 0);
""",
            ),
            EditDelta(
                delta_id="format_errors_prefix",
                instruction="Add an optional `prefix: string = ''` parameter to `formatErrorPaths`. When non-empty, format each line as `<prefix>.<field>: <message>`.",
                old_block='''export function formatErrorPaths(errors: readonly ValidationError[]): string[] {
  return errors.map((e) => `${e.field}: ${e.message}`);
}''',
                new_block='''export function formatErrorPaths(errors: readonly ValidationError[], prefix: string = ""): string[] {
  return errors.map((e) => (prefix ? `${prefix}.${e.field}: ${e.message}` : `${e.field}: ${e.message}`));
}''',
                touched_symbols=("formatErrorPaths",),
                test_body="""
assert.deepEqual(api.formatErrorPaths([{ field: "zip", message: "required" }], "address"), ["address.zip: required"]);
""",
                base_behavior_test="""
assert.deepEqual(api.formatErrorPaths([{ field: "zip", message: "required" }]), ["zip: required"]);
""",
            ),
            EditDelta(
                delta_id="required_blank_string",
                instruction="In `validateRecord`, treat an empty string `''` on a required string field as missing (`{ field: r.name, message: 'required' }`) instead of passing it to `validateString`.",
                old_block='''    const hasVal = payload[r.name] !== undefined && payload[r.name] !== null;
    if (!hasVal) {
      if (r.required) {
        errors.push({ field: r.name, message: "required" });
      }
      continue;
    }''',
                new_block='''    const raw = payload[r.name];
    const isMissing = raw === undefined || raw === null || (r.kind === "string" && raw === "");
    if (isMissing) {
      if (r.required) {
        errors.push({ field: r.name, message: "required" });
      }
      continue;
    }''',
                touched_symbols=("validateRecord",),
                test_body="""
const errs = api.validateRecord({ name: "" }, [{ name: "name", kind: "string", required: true }]);
assert.deepEqual(errs, [{ field: "name", message: "required" }]);
""",
                base_behavior_test="""
const errs = api.validateRecord({ name: "" }, [{ name: "name", kind: "string", required: true }]);
assert.deepEqual(errs, []);
""",
            ),
        ),
    ),
    # =========================================================================
    # 5. ts_color_palette — RGB/Hex color converter & WCAG contrast calculator
    # =========================================================================
    CodebaseSpec(
        family="ts_color_palette",
        language="typescript",
        split="train",
        file_path="color_palette.ts",
        all_symbols=(
            "RgbColor",
            "parseHex",
            "toHex",
            "relativeLuminance",
            "contrastRatio",
            "pickReadableForeground",
            "blendColors",
        ),
        base_code='''export interface RgbColor {
  readonly r: number;
  readonly g: number;
  readonly b: number;
}

function clampByte(n: number): number {
  return Math.max(0, Math.min(255, Math.round(n)));
}

export function parseHex(hex: string): RgbColor {
  const clean = hex.trim().replace(/^#/, "");
  if (!/^[0-9a-fA-F]{6}$/.test(clean)) {
    throw new Error(`invalid hex color: ${hex}`);
  }
  return {
    r: parseInt(clean.slice(0, 2), 16),
    g: parseInt(clean.slice(2, 4), 16),
    b: parseInt(clean.slice(4, 6), 16),
  };
}

export function toHex(c: RgbColor): string {
  const part = (v: number): string => clampByte(v).toString(16).padStart(2, "0");
  return `#${part(c.r)}${part(c.g)}${part(c.b)}`;
}

function linearize(channel: number): number {
  const s = clampByte(channel) / 255;
  return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
}

export function relativeLuminance(c: RgbColor): number {
  return 0.2126 * linearize(c.r) + 0.7152 * linearize(c.g) + 0.0722 * linearize(c.b);
}

export function contrastRatio(a: RgbColor, b: RgbColor): number {
  const la = relativeLuminance(a);
  const lb = relativeLuminance(b);
  const lighter = Math.max(la, lb);
  const darker = Math.min(la, lb);
  return (lighter + 0.05) / (darker + 0.05);
}

export function pickReadableForeground(bg: RgbColor): RgbColor {
  const black: RgbColor = { r: 0, g: 0, b: 0 };
  const white: RgbColor = { r: 255, g: 255, b: 255 };
  return contrastRatio(bg, black) >= contrastRatio(bg, white) ? black : white;
}

export function blendColors(a: RgbColor, b: RgbColor, t: number): RgbColor {
  const w = Math.max(0, Math.min(1, t));
  return {
    r: clampByte(a.r + (b.r - a.r) * w),
    g: clampByte(a.g + (b.g - a.g) * w),
    b: clampByte(a.b + (b.b - a.b) * w),
  };
}
''',
        test_header='import assert from "node:assert/strict";\nimport * as api from "./color_palette";\n',
        base_tests="""
assert.deepEqual(api.parseHex("#ff8000"), { r: 255, g: 128, b: 0 });
assert.equal(api.toHex({ r: 255, g: 128, b: 0 }), "#ff8000");
assert.ok(Math.abs(api.contrastRatio({ r: 0, g: 0, b: 0 }, { r: 255, g: 255, b: 255 }) - 21) < 1e-6);
""",
        test_footer='console.log("OK");\n',
        deltas=(
            EditDelta(
                delta_id="parse_3digit_hex",
                instruction="Extend `parseHex` to also accept 3-digit shorthand hex colors (e.g., `#f80` expanded to `#ff8800`).",
                old_block='''export function parseHex(hex: string): RgbColor {
  const clean = hex.trim().replace(/^#/, "");
  if (!/^[0-9a-fA-F]{6}$/.test(clean)) {
    throw new Error(`invalid hex color: ${hex}`);
  }
  return {
    r: parseInt(clean.slice(0, 2), 16),
    g: parseInt(clean.slice(2, 4), 16),
    b: parseInt(clean.slice(4, 6), 16),
  };
}''',
                new_block='''export function parseHex(hex: string): RgbColor {
  let clean = hex.trim().replace(/^#/, "");
  if (/^[0-9a-fA-F]{3}$/.test(clean)) {
    clean = clean[0]! + clean[0]! + clean[1]! + clean[1]! + clean[2]! + clean[2]!;
  }
  if (!/^[0-9a-fA-F]{6}$/.test(clean)) {
    throw new Error(`invalid hex color: ${hex}`);
  }
  return {
    r: parseInt(clean.slice(0, 2), 16),
    g: parseInt(clean.slice(2, 4), 16),
    b: parseInt(clean.slice(4, 6), 16),
  };
}''',
                touched_symbols=("parseHex",),
                test_body="""
assert.deepEqual(api.parseHex("#f80"), { r: 255, g: 136, b: 0 });
""",
                base_behavior_test="""
assert.throws(() => api.parseHex("#f80"));
""",
            ),
            EditDelta(
                delta_id="to_hex_uppercase_option",
                instruction="Add an optional `uppercase: boolean = false` flag to `toHex` that outputs uppercase hex digits (`#FF8000`) when `true`.",
                old_block='''export function toHex(c: RgbColor): string {
  const part = (v: number): string => clampByte(v).toString(16).padStart(2, "0");
  return `#${part(c.r)}${part(c.g)}${part(c.b)}`;
}''',
                new_block='''export function toHex(c: RgbColor, uppercase: boolean = false): string {
  const part = (v: number): string => clampByte(v).toString(16).padStart(2, "0");
  const out = `#${part(c.r)}${part(c.g)}${part(c.b)}`;
  return uppercase ? out.toUpperCase() : out;
}''',
                touched_symbols=("toHex",),
                test_body="""
assert.equal(api.toHex({ r: 10, g: 171, b: 255 }, true), "#0AABFF");
""",
                base_behavior_test="""
assert.equal(api.toHex({ r: 10, g: 171, b: 255 }), "#0aabff");
""",
            ),
            EditDelta(
                delta_id="luminance_custom_gamma",
                instruction="Add an optional `gamma: number = 2.4` parameter to `relativeLuminance` (and pass it to `linearize(channel, gamma)` so custom sRGB gamma exponents like `2.2` are supported).",
                old_block='''function linearize(channel: number): number {
  const s = clampByte(channel) / 255;
  return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
}

export function relativeLuminance(c: RgbColor): number {
  return 0.2126 * linearize(c.r) + 0.7152 * linearize(c.g) + 0.0722 * linearize(c.b);
}''',
                new_block='''function linearize(channel: number, gamma: number = 2.4): number {
  const s = clampByte(channel) / 255;
  return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, gamma);
}

export function relativeLuminance(c: RgbColor, gamma: number = 2.4): number {
  return 0.2126 * linearize(c.r, gamma) + 0.7152 * linearize(c.g, gamma) + 0.0722 * linearize(c.b, gamma);
}''',
                touched_symbols=("linearize", "relativeLuminance"),
                test_body="""
const l24 = api.relativeLuminance({ r: 128, g: 128, b: 128 }, 2.4);
const l22 = api.relativeLuminance({ r: 128, g: 128, b: 128 }, 2.2);
assert.ok(l22 > l24 + 0.01);
""",
                base_behavior_test="""
const l = api.relativeLuminance({ r: 128, g: 128, b: 128 });
assert.ok(l > 0.2 && l < 0.23);
""",
            ),
            EditDelta(
                delta_id="pick_foreground_custom_candidates",
                instruction="Add an optional `candidates?: readonly RgbColor[]` parameter to `pickReadableForeground` so when non-empty it selects the candidate with the highest `contrastRatio(bg, c)` (preserving order on ties).",
                old_block='''export function pickReadableForeground(bg: RgbColor): RgbColor {
  const black: RgbColor = { r: 0, g: 0, b: 0 };
  const white: RgbColor = { r: 255, g: 255, b: 255 };
  return contrastRatio(bg, black) >= contrastRatio(bg, white) ? black : white;
}''',
                new_block='''export function pickReadableForeground(
  bg: RgbColor,
  candidates?: readonly RgbColor[]
): RgbColor {
  const pool: readonly RgbColor[] =
    candidates && candidates.length > 0
      ? candidates
      : [{ r: 0, g: 0, b: 0 }, { r: 255, g: 255, b: 255 }];
  let best = pool[0]!;
  let bestScore = contrastRatio(bg, best);
  for (let i = 1; i < pool.length; i++) {
    const score = contrastRatio(bg, pool[i]!);
    if (score > bestScore) {
      bestScore = score;
      best = pool[i]!;
    }
  }
  return best;
}''',
                touched_symbols=("pickReadableForeground",),
                test_body="""
const chosen = api.pickReadableForeground({ r: 20, g: 20, b: 20 }, [{ r: 60, g: 60, b: 60 }, { r: 240, g: 240, b: 0 }]);
assert.deepEqual(chosen, { r: 240, g: 240, b: 0 });
""",
                base_behavior_test="""
assert.deepEqual(api.pickReadableForeground({ r: 20, g: 20, b: 20 }), { r: 255, g: 255, b: 255 });
""",
            ),
            EditDelta(
                delta_id="blend_throw_on_nan",
                instruction="In `blendColors`, throw an `Error('blend factor must be finite')` if `!Number.isFinite(t)` instead of silently producing NaN channels.",
                old_block='''export function blendColors(a: RgbColor, b: RgbColor, t: number): RgbColor {
  const w = Math.max(0, Math.min(1, t));''',
                new_block='''export function blendColors(a: RgbColor, b: RgbColor, t: number): RgbColor {
  if (!Number.isFinite(t)) {
    throw new Error("blend factor must be finite");
  }
  const w = Math.max(0, Math.min(1, t));''',
                touched_symbols=("blendColors",),
                test_body="""
assert.throws(() => api.blendColors({ r: 0, g: 0, b: 0 }, { r: 255, g: 255, b: 255 }, Number.NaN));
""",
                base_behavior_test="""
const c = api.blendColors({ r: 0, g: 0, b: 0 }, { r: 100, g: 200, b: 50 }, 0.5);
assert.deepEqual(c, { r: 50, g: 100, b: 25 });
""",
            ),
        ),
    ),
    # =========================================================================
    # 6. ts_inventory_alloc — Multi-warehouse inventory allocator
    # =========================================================================
    CodebaseSpec(
        family="ts_inventory_alloc",
        language="typescript",
        split="train",
        file_path="inventory_alloc.ts",
        all_symbols=(
            "WarehouseStock",
            "AllocationLeg",
            "AllocationPlan",
            "totalAvailable",
            "rankWarehouses",
            "planAllocation",
            "reserveFromPlan",
            "backorderSummary",
        ),
        base_code='''export interface WarehouseStock {
  readonly warehouseId: string;
  readonly zoneDistance: number;
  available: number;
  reserved: number;
}

export interface AllocationLeg {
  readonly warehouseId: string;
  readonly qty: number;
}

export interface AllocationPlan {
  readonly legs: AllocationLeg[];
  readonly fulfilled: number;
  readonly backordered: number;
}

export function totalAvailable(warehouses: readonly WarehouseStock[]): number {
  let sum = 0;
  for (const w of warehouses) {
    sum += Math.max(0, w.available);
  }
  return sum;
}

export function rankWarehouses(warehouses: readonly WarehouseStock[]): WarehouseStock[] {
  return warehouses
    .slice()
    .sort((a, b) => a.zoneDistance - b.zoneDistance || b.available - a.available || a.warehouseId.localeCompare(b.warehouseId));
}

export function planAllocation(
  warehouses: readonly WarehouseStock[],
  requestedQty: number
): AllocationPlan {
  if (requestedQty <= 0) {
    return { legs: [], fulfilled: 0, backordered: 0 };
  }
  const ranked = rankWarehouses(warehouses);
  let remaining = requestedQty;
  const legs: AllocationLeg[] = [];
  for (const w of ranked) {
    if (remaining <= 0) {
      break;
    }
    if (w.available <= 0) {
      continue;
    }
    const take = Math.min(w.available, remaining);
    legs.push({ warehouseId: w.warehouseId, qty: take });
    remaining -= take;
  }
  return {
    legs,
    fulfilled: requestedQty - remaining,
    backordered: remaining,
  };
}

export function reserveFromPlan(
  warehouses: WarehouseStock[],
  plan: AllocationPlan
): number {
  const byId = new Map<string, WarehouseStock>();
  for (const w of warehouses) {
    byId.set(w.warehouseId, w);
  }
  let reservedTotal = 0;
  for (const leg of plan.legs) {
    const wh = byId.get(leg.warehouseId);
    if (!wh || wh.available < leg.qty) {
      throw new Error(`insufficient stock in ${leg.warehouseId}`);
    }
    wh.available -= leg.qty;
    wh.reserved += leg.qty;
    reservedTotal += leg.qty;
  }
  return reservedTotal;
}

export function backorderSummary(plans: readonly AllocationPlan[]): {
  totalFulfilled: number;
  totalBackordered: number;
  splitShipments: number;
} {
  let totalFulfilled = 0;
  let totalBackordered = 0;
  let splitShipments = 0;
  for (const p of plans) {
    totalFulfilled += p.fulfilled;
    totalBackordered += p.backordered;
    if (p.legs.length > 1) {
      splitShipments++;
    }
  }
  return { totalFulfilled, totalBackordered, splitShipments };
}
''',
        test_header='import assert from "node:assert/strict";\nimport * as api from "./inventory_alloc";\n',
        base_tests="""
const ws: api.WarehouseStock[] = [
  { warehouseId: "W2", zoneDistance: 5, available: 10, reserved: 0 },
  { warehouseId: "W1", zoneDistance: 2, available: 4, reserved: 0 },
];
const plan = api.planAllocation(ws, 7);
assert.deepEqual(plan.legs, [{ warehouseId: "W1", qty: 4 }, { warehouseId: "W2", qty: 3 }]);
assert.equal(api.reserveFromPlan(ws, plan), 7);
assert.equal(ws[1]!.available, 0);
""",
        test_footer='console.log("OK");\n',
        deltas=(
            EditDelta(
                delta_id="total_available_max_distance",
                instruction="Add an optional `maxDistance?: number` filter to `totalAvailable` that only counts warehouses with `w.zoneDistance <= maxDistance` when provided.",
                old_block='''export function totalAvailable(warehouses: readonly WarehouseStock[]): number {
  let sum = 0;
  for (const w of warehouses) {
    sum += Math.max(0, w.available);
  }
  return sum;
}''',
                new_block='''export function totalAvailable(
  warehouses: readonly WarehouseStock[],
  maxDistance?: number
): number {
  let sum = 0;
  for (const w of warehouses) {
    if (maxDistance !== undefined && w.zoneDistance > maxDistance) {
      continue;
    }
    sum += Math.max(0, w.available);
  }
  return sum;
}''',
                touched_symbols=("totalAvailable",),
                test_body="""
const ws: api.WarehouseStock[] = [
  { warehouseId: "A", zoneDistance: 2, available: 5, reserved: 0 },
  { warehouseId: "B", zoneDistance: 9, available: 20, reserved: 0 },
];
assert.equal(api.totalAvailable(ws, 5), 5);
""",
                base_behavior_test="""
const ws: api.WarehouseStock[] = [
  { warehouseId: "A", zoneDistance: 2, available: 5, reserved: 0 },
  { warehouseId: "B", zoneDistance: 9, available: 20, reserved: 0 },
];
assert.equal(api.totalAvailable(ws), 25);
""",
            ),
            EditDelta(
                delta_id="plan_prefer_single_warehouse",
                instruction="Add an optional `preferSingle: boolean = false` flag to `planAllocation`. When `true`, if any warehouse alone has `available >= requestedQty`, fulfill the entire order from the highest-ranked such single warehouse instead of splitting across closer partial warehouses.",
                old_block='''export function planAllocation(
  warehouses: readonly WarehouseStock[],
  requestedQty: number
): AllocationPlan {
  if (requestedQty <= 0) {
    return { legs: [], fulfilled: 0, backordered: 0 };
  }
  const ranked = rankWarehouses(warehouses);''',
                new_block='''export function planAllocation(
  warehouses: readonly WarehouseStock[],
  requestedQty: number,
  preferSingle: boolean = false
): AllocationPlan {
  if (requestedQty <= 0) {
    return { legs: [], fulfilled: 0, backordered: 0 };
  }
  const ranked = rankWarehouses(warehouses);
  if (preferSingle) {
    const single = ranked.find((w) => w.available >= requestedQty);
    if (single) {
      return {
        legs: [{ warehouseId: single.warehouseId, qty: requestedQty }],
        fulfilled: requestedQty,
        backordered: 0,
      };
    }
  }''',
                touched_symbols=("planAllocation",),
                test_body="""
const ws: api.WarehouseStock[] = [
  { warehouseId: "Near", zoneDistance: 1, available: 3, reserved: 0 },
  { warehouseId: "Far", zoneDistance: 4, available: 10, reserved: 0 },
];
const p = api.planAllocation(ws, 6, true);
assert.deepEqual(p.legs, [{ warehouseId: "Far", qty: 6 }]);
""",
                base_behavior_test="""
const ws: api.WarehouseStock[] = [
  { warehouseId: "Near", zoneDistance: 1, available: 3, reserved: 0 },
  { warehouseId: "Far", zoneDistance: 4, available: 10, reserved: 0 },
];
assert.equal(api.planAllocation(ws, 6).legs.length, 2);
""",
            ),
            EditDelta(
                delta_id="reserve_atomic_validation",
                instruction="Fix `reserveFromPlan` to validate ALL legs before mutating any warehouse's `available`/`reserved` counters, so a failure on a later leg leaves every warehouse untouched.",
                old_block='''  let reservedTotal = 0;
  for (const leg of plan.legs) {
    const wh = byId.get(leg.warehouseId);
    if (!wh || wh.available < leg.qty) {
      throw new Error(`insufficient stock in ${leg.warehouseId}`);
    }
    wh.available -= leg.qty;
    wh.reserved += leg.qty;
    reservedTotal += leg.qty;
  }
  return reservedTotal;''',
                new_block='''  for (const leg of plan.legs) {
    const wh = byId.get(leg.warehouseId);
    if (!wh || wh.available < leg.qty) {
      throw new Error(`insufficient stock in ${leg.warehouseId}`);
    }
  }
  let reservedTotal = 0;
  for (const leg of plan.legs) {
    const wh = byId.get(leg.warehouseId)!;
    wh.available -= leg.qty;
    wh.reserved += leg.qty;
    reservedTotal += leg.qty;
  }
  return reservedTotal;''',
                touched_symbols=("reserveFromPlan",),
                test_body="""
const ws: api.WarehouseStock[] = [
  { warehouseId: "A", zoneDistance: 1, available: 5, reserved: 0 },
  { warehouseId: "B", zoneDistance: 2, available: 1, reserved: 0 },
];
assert.throws(() => api.reserveFromPlan(ws, { legs: [{ warehouseId: "A", qty: 3 }, { warehouseId: "B", qty: 5 }], fulfilled: 8, backordered: 0 }));
assert.equal(ws[0]!.available, 5);
""",
                base_behavior_test="""
const ws: api.WarehouseStock[] = [
  { warehouseId: "A", zoneDistance: 1, available: 5, reserved: 0 },
  { warehouseId: "B", zoneDistance: 2, available: 1, reserved: 0 },
];
assert.throws(() => api.reserveFromPlan(ws, { legs: [{ warehouseId: "A", qty: 3 }, { warehouseId: "B", qty: 5 }], fulfilled: 8, backordered: 0 }));
assert.equal(ws[0]!.available, 2);
""",
            ),
            EditDelta(
                delta_id="rank_exclude_empty",
                instruction="Add an optional `inStockOnly: boolean = false` flag to `rankWarehouses` that filters out warehouses with `available <= 0` before sorting.",
                old_block='''export function rankWarehouses(warehouses: readonly WarehouseStock[]): WarehouseStock[] {
  return warehouses
    .slice()
    .sort((a, b) => a.zoneDistance - b.zoneDistance || b.available - a.available || a.warehouseId.localeCompare(b.warehouseId));
}''',
                new_block='''export function rankWarehouses(
  warehouses: readonly WarehouseStock[],
  inStockOnly: boolean = false
): WarehouseStock[] {
  const base = inStockOnly ? warehouses.filter((w) => w.available > 0) : warehouses.slice();
  return base.sort(
    (a, b) => a.zoneDistance - b.zoneDistance || b.available - a.available || a.warehouseId.localeCompare(b.warehouseId)
  );
}''',
                touched_symbols=("rankWarehouses",),
                test_body="""
const ws: api.WarehouseStock[] = [
  { warehouseId: "A", zoneDistance: 1, available: 0, reserved: 0 },
  { warehouseId: "B", zoneDistance: 2, available: 4, reserved: 0 },
];
assert.equal(api.rankWarehouses(ws, true).length, 1);
""",
                base_behavior_test="""
const ws: api.WarehouseStock[] = [
  { warehouseId: "A", zoneDistance: 1, available: 0, reserved: 0 },
  { warehouseId: "B", zoneDistance: 2, available: 4, reserved: 0 },
];
assert.equal(api.rankWarehouses(ws).length, 2);
""",
            ),
            EditDelta(
                delta_id="backorder_summary_fill_rate",
                instruction="Add a `fillRate: number` field (`totalFulfilled / (totalFulfilled + totalBackordered)`, or `1` when total requested is `0`) to the return object of `backorderSummary`.",
                old_block='''export function backorderSummary(plans: readonly AllocationPlan[]): {
  totalFulfilled: number;
  totalBackordered: number;
  splitShipments: number;
} {
  let totalFulfilled = 0;
  let totalBackordered = 0;
  let splitShipments = 0;
  for (const p of plans) {
    totalFulfilled += p.fulfilled;
    totalBackordered += p.backordered;
    if (p.legs.length > 1) {
      splitShipments++;
    }
  }
  return { totalFulfilled, totalBackordered, splitShipments };
}''',
                new_block='''export function backorderSummary(plans: readonly AllocationPlan[]): {
  totalFulfilled: number;
  totalBackordered: number;
  splitShipments: number;
  fillRate: number;
} {
  let totalFulfilled = 0;
  let totalBackordered = 0;
  let splitShipments = 0;
  for (const p of plans) {
    totalFulfilled += p.fulfilled;
    totalBackordered += p.backordered;
    if (p.legs.length > 1) {
      splitShipments++;
    }
  }
  const total = totalFulfilled + totalBackordered;
  const fillRate = total === 0 ? 1 : totalFulfilled / total;
  return { totalFulfilled, totalBackordered, splitShipments, fillRate };
}''',
                touched_symbols=("backorderSummary",),
                test_body="""
const s = api.backorderSummary([{ legs: [{ warehouseId: "A", qty: 3 }], fulfilled: 3, backordered: 1 }]);
assert.equal(s.fillRate, 0.75);
""",
                base_behavior_test="""
const s = api.backorderSummary([{ legs: [{ warehouseId: "A", qty: 3 }], fulfilled: 3, backordered: 1 }]);
assert.equal(s.totalFulfilled, 3);
""",
            ),
        ),
    ),
    # =========================================================================
    # 7. ts_table_paginator — Virtualized data grid sort, filter & pagination
    # =========================================================================
    CodebaseSpec(
        family="ts_table_paginator",
        language="typescript",
        split="train",
        file_path="table_paginator.ts",
        all_symbols=(
            "GridRow",
            "PageResult",
            "filterRows",
            "sortRows",
            "paginateRows",
            "facetCounts",
            "numericColumnStats",
        ),
        base_code='''export type CellValue = string | number | boolean | null;
export type GridRow = Record<string, CellValue>;

export interface PageResult {
  readonly items: GridRow[];
  readonly total: number;
  readonly page: number;
  readonly pageSize: number;
  readonly totalPages: number;
}

export function filterRows(
  rows: readonly GridRow[],
  predicates: Record<string, CellValue>
): GridRow[] {
  const entries = Object.entries(predicates);
  if (entries.length === 0) {
    return rows.slice();
  }
  return rows.filter((row) => entries.every(([k, v]) => row[k] === v));
}

export function sortRows(
  rows: readonly GridRow[],
  column: string,
  desc: boolean = false
): GridRow[] {
  const mult = desc ? -1 : 1;
  return rows.slice().sort((a, b) => {
    const va = a[column] ?? "";
    const vb = b[column] ?? "";
    if (va === vb) {
      return 0;
    }
    if (typeof va === "number" && typeof vb === "number") {
      return (va - vb) * mult;
    }
    return String(va).localeCompare(String(vb)) * mult;
  });
}

export function paginateRows(
  rows: readonly GridRow[],
  page: number,
  pageSize: number
): PageResult {
  if (pageSize <= 0) {
    throw new Error("pageSize must be positive");
  }
  const total = rows.length;
  const totalPages = Math.max(1, Math.ceil(total / pageSize));
  const safePage = Math.max(1, Math.min(page, totalPages));
  const start = (safePage - 1) * pageSize;
  return {
    items: rows.slice(start, start + pageSize),
    total,
    page: safePage,
    pageSize,
    totalPages,
  };
}

export function facetCounts(rows: readonly GridRow[], column: string): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const r of rows) {
    const key = String(r[column] ?? "null");
    counts[key] = (counts[key] ?? 0) + 1;
  }
  return counts;
}

export function numericColumnStats(
  rows: readonly GridRow[],
  column: string
): { count: number; sum: number; min: number | null; max: number | null } {
  let count = 0;
  let sum = 0;
  let min: number | null = null;
  let max: number | null = null;
  for (const r of rows) {
    const v = r[column];
    if (typeof v === "number" && Number.isFinite(v)) {
      count++;
      sum += v;
      min = min === null ? v : Math.min(min, v);
      max = max === null ? v : Math.max(max, v);
    }
  }
  return { count, sum, min, max };
}
''',
        test_header='import assert from "node:assert/strict";\nimport * as api from "./table_paginator";\n',
        base_tests="""
const rows: api.GridRow[] = [
  { id: 1, team: "core", score: 80 },
  { id: 2, team: "ml", score: 95 },
  { id: 3, team: "core", score: 70 },
];
assert.equal(api.filterRows(rows, { team: "core" }).length, 2);
assert.equal(api.sortRows(rows, "score", true)[0]?.id, 2);
assert.equal(api.paginateRows(rows, 2, 2).items.length, 1);
""",
        test_footer='console.log("OK");\n',
        deltas=(
            EditDelta(
                delta_id="filter_case_insensitive_strings",
                instruction="Add an optional `caseInsensitive: boolean = false` flag to `filterRows` so string comparisons ignore case when enabled.",
                old_block='''export function filterRows(
  rows: readonly GridRow[],
  predicates: Record<string, CellValue>
): GridRow[] {
  const entries = Object.entries(predicates);
  if (entries.length === 0) {
    return rows.slice();
  }
  return rows.filter((row) => entries.every(([k, v]) => row[k] === v));
}''',
                new_block='''export function filterRows(
  rows: readonly GridRow[],
  predicates: Record<string, CellValue>,
  caseInsensitive: boolean = false
): GridRow[] {
  const entries = Object.entries(predicates);
  if (entries.length === 0) {
    return rows.slice();
  }
  return rows.filter((row) =>
    entries.every(([k, v]) => {
      const rv = row[k];
      if (caseInsensitive && typeof rv === "string" && typeof v === "string") {
        return rv.toLowerCase() === v.toLowerCase();
      }
      return rv === v;
    })
  );
}''',
                touched_symbols=("filterRows",),
                test_body="""
assert.equal(api.filterRows([{ team: "Core" }], { team: "core" }, true).length, 1);
""",
                base_behavior_test="""
assert.equal(api.filterRows([{ team: "Core" }], { team: "core" }).length, 0);
""",
            ),
            EditDelta(
                delta_id="sort_nulls_always_last",
                instruction="Fix `sortRows` so `null` or `undefined` cell values always sort AFTER non-null values regardless of `desc` direction.",
                old_block='''  return rows.slice().sort((a, b) => {
    const va = a[column] ?? "";
    const vb = b[column] ?? "";
    if (va === vb) {
      return 0;
    }''',
                new_block='''  return rows.slice().sort((a, b) => {
    const ra = a[column];
    const rb = b[column];
    const aNull = ra === null || ra === undefined;
    const bNull = rb === null || rb === undefined;
    if (aNull && bNull) {
      return 0;
    }
    if (aNull) {
      return 1;
    }
    if (bNull) {
      return -1;
    }
    const va = ra;
    const vb = rb;
    if (va === vb) {
      return 0;
    }''',
                touched_symbols=("sortRows",),
                test_body="""
const out = api.sortRows([{ id: 1, v: null }, { id: 2, v: 5 }, { id: 3, v: 10 }], "v", true);
assert.deepEqual(out.map((r) => r.id), [3, 2, 1]);
const outAsc = api.sortRows([{ id: 1, v: null }, { id: 2, v: 5 }], "v", false);
assert.deepEqual(outAsc.map((r) => r.id), [2, 1]);
""",
                base_behavior_test="""
const out = api.sortRows([{ id: 1, v: 2 }, { id: 2, v: 5 }], "v", true);
assert.deepEqual(out.map((r) => r.id), [2, 1]);
""",
            ),
            EditDelta(
                delta_id="paginate_strict_bounds_flag",
                instruction="Add an optional `clampPage: boolean = true` parameter to `paginateRows`. When `clampPage` is `false` and `page < 1` or `page > totalPages`, return empty `items: []` with `page` preserved instead of clamping into `[1, totalPages]`.",
                old_block='''export function paginateRows(
  rows: readonly GridRow[],
  page: number,
  pageSize: number
): PageResult {
  if (pageSize <= 0) {
    throw new Error("pageSize must be positive");
  }
  const total = rows.length;
  const totalPages = Math.max(1, Math.ceil(total / pageSize));
  const safePage = Math.max(1, Math.min(page, totalPages));
  const start = (safePage - 1) * pageSize;
  return {
    items: rows.slice(start, start + pageSize),
    total,
    page: safePage,
    pageSize,
    totalPages,
  };
}''',
                new_block='''export function paginateRows(
  rows: readonly GridRow[],
  page: number,
  pageSize: number,
  clampPage: boolean = true
): PageResult {
  if (pageSize <= 0) {
    throw new Error("pageSize must be positive");
  }
  const total = rows.length;
  const totalPages = Math.max(1, Math.ceil(total / pageSize));
  if (!clampPage && (page < 1 || page > totalPages)) {
    return { items: [], total, page, pageSize, totalPages };
  }
  const safePage = Math.max(1, Math.min(page, totalPages));
  const start = (safePage - 1) * pageSize;
  return {
    items: rows.slice(start, start + pageSize),
    total,
    page: safePage,
    pageSize,
    totalPages,
  };
}''',
                touched_symbols=("paginateRows",),
                test_body="""
const r = api.paginateRows([{ id: 1 }, { id: 2 }], 5, 2, false);
assert.deepEqual(r.items, []);
assert.equal(r.page, 5);
""",
                base_behavior_test="""
const r = api.paginateRows([{ id: 1 }, { id: 2 }], 5, 2);
assert.equal(r.page, 1);
assert.equal(r.items.length, 2);
""",
            ),
            EditDelta(
                delta_id="facet_counts_skip_null",
                instruction="Add an optional `skipNull: boolean = false` flag to `facetCounts` that omits rows where `r[column]` is `null` or `undefined`.",
                old_block='''export function facetCounts(rows: readonly GridRow[], column: string): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const r of rows) {
    const key = String(r[column] ?? "null");
    counts[key] = (counts[key] ?? 0) + 1;
  }
  return counts;
}''',
                new_block='''export function facetCounts(
  rows: readonly GridRow[],
  column: string,
  skipNull: boolean = false
): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const r of rows) {
    const raw = r[column];
    if (skipNull && (raw === null || raw === undefined)) {
      continue;
    }
    const key = String(raw ?? "null");
    counts[key] = (counts[key] ?? 0) + 1;
  }
  return counts;
}''',
                touched_symbols=("facetCounts",),
                test_body="""
assert.deepEqual(api.facetCounts([{ c: "a" }, { c: null }], "c", true), { a: 1 });
""",
                base_behavior_test="""
assert.deepEqual(api.facetCounts([{ c: "a" }, { c: null }], "c"), { a: 1, null: 1 });
""",
            ),
            EditDelta(
                delta_id="numeric_stats_avg",
                instruction="Add an `avg: number | null` field (`count > 0 ? sum / count : null`) to the object returned by `numericColumnStats`.",
                old_block='''export function numericColumnStats(
  rows: readonly GridRow[],
  column: string
): { count: number; sum: number; min: number | null; max: number | null } {
  let count = 0;
  let sum = 0;
  let min: number | null = null;
  let max: number | null = null;
  for (const r of rows) {
    const v = r[column];
    if (typeof v === "number" && Number.isFinite(v)) {
      count++;
      sum += v;
      min = min === null ? v : Math.min(min, v);
      max = max === null ? v : Math.max(max, v);
    }
  }
  return { count, sum, min, max };
}''',
                new_block='''export function numericColumnStats(
  rows: readonly GridRow[],
  column: string
): { count: number; sum: number; avg: number | null; min: number | null; max: number | null } {
  let count = 0;
  let sum = 0;
  let min: number | null = null;
  let max: number | null = null;
  for (const r of rows) {
    const v = r[column];
    if (typeof v === "number" && Number.isFinite(v)) {
      count++;
      sum += v;
      min = min === null ? v : Math.min(min, v);
      max = max === null ? v : Math.max(max, v);
    }
  }
  return { count, sum, avg: count > 0 ? sum / count : null, min, max };
}''',
                touched_symbols=("numericColumnStats",),
                test_body="""
assert.equal(api.numericColumnStats([{ x: 10 }, { x: 20 }], "x").avg, 15);
assert.equal(api.numericColumnStats([], "x").avg, null);
""",
                base_behavior_test="""
assert.equal(api.numericColumnStats([{ x: 10 }, { x: 20 }], "x").sum, 30);
""",
            ),
        ),
    ),
)
