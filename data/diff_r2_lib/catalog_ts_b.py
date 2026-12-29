"""Clean-room TypeScript Diff-R2 codebases (part B: 4 train + 2 held-out val families)."""

from __future__ import annotations

from .types import CodebaseSpec, EditDelta

TS_SPECS_B: tuple[CodebaseSpec, ...] = (
    # =========================================================================
    # 8. ts_permission_rbac — Hierarchical RBAC/ABAC policy evaluator
    # =========================================================================
    CodebaseSpec(
        family="ts_permission_rbac",
        language="typescript",
        split="train",
        file_path="permission_rbac.ts",
        all_symbols=(
            "RoleDef",
            "PolicyRule",
            "scopeMatches",
            "expandRoles",
            "effectivePermissions",
            "evaluateAccess",
            "diffPermissions",
        ),
        base_code='''export interface RoleDef {
  readonly name: string;
  readonly inherits: readonly string[];
  readonly permissions: readonly string[];
}

export interface PolicyRule {
  readonly effect: "ALLOW" | "DENY";
  readonly scope: string;
}

export function scopeMatches(pattern: string, requested: string): boolean {
  if (pattern === "*" || pattern === requested) {
    return true;
  }
  if (pattern.endsWith(":*")) {
    const prefix = pattern.slice(0, -1);
    return requested.startsWith(prefix);
  }
  return false;
}

export function expandRoles(
  assigned: readonly string[],
  catalog: Readonly<Record<string, RoleDef>>
): string[] {
  const visited = new Set<string>();
  const stack = assigned.slice();
  while (stack.length > 0) {
    const name = stack.pop()!;
    if (visited.has(name)) {
      continue;
    }
    const role = catalog[name];
    if (!role) {
      continue;
    }
    visited.add(name);
    for (const parent of role.inherits) {
      if (!visited.has(parent)) {
        stack.push(parent);
      }
    }
  }
  return Array.from(visited).sort();
}

export function effectivePermissions(
  assignedRoles: readonly string[],
  catalog: Readonly<Record<string, RoleDef>>
): string[] {
  const roles = expandRoles(assignedRoles, catalog);
  const perms = new Set<string>();
  for (const rName of roles) {
    const role = catalog[rName];
    if (!role) {
      continue;
    }
    for (const p of role.permissions) {
      perms.add(p);
    }
  }
  return Array.from(perms).sort();
}

export function evaluateAccess(
  rules: readonly PolicyRule[],
  requestedScope: string
): boolean {
  let allowed = false;
  for (const rule of rules) {
    if (!scopeMatches(rule.scope, requestedScope)) {
      continue;
    }
    if (rule.effect === "DENY") {
      return false;
    }
    allowed = true;
  }
  return allowed;
}

export function diffPermissions(
  before: readonly string[],
  after: readonly string[]
): { added: string[]; removed: string[] } {
  const bSet = new Set(before);
  const aSet = new Set(after);
  const added = Array.from(aSet).filter((p) => !bSet.has(p)).sort();
  const removed = Array.from(bSet).filter((p) => !aSet.has(p)).sort();
  return { added, removed };
}
''',
        test_header='import assert from "node:assert/strict";\nimport * as api from "./permission_rbac";\n',
        base_tests="""
const cat: Record<string, api.RoleDef> = {
  viewer: { name: "viewer", inherits: [], permissions: ["doc:read"] },
  editor: { name: "editor", inherits: ["viewer"], permissions: ["doc:write"] },
};
assert.deepEqual(api.effectivePermissions(["editor"], cat), ["doc:read", "doc:write"]);
assert.equal(api.evaluateAccess([{ effect: "ALLOW", scope: "doc:*" }, { effect: "DENY", scope: "doc:delete" }], "doc:delete"), false);
""",
        test_footer='console.log("OK");\n',
        deltas=(
            EditDelta(
                delta_id="scope_case_insensitive",
                instruction="Update `scopeMatches` to compare `pattern` and `requested` case-insensitively after trimming whitespace.",
                old_block='''export function scopeMatches(pattern: string, requested: string): boolean {
  if (pattern === "*" || pattern === requested) {
    return true;
  }
  if (pattern.endsWith(":*")) {
    const prefix = pattern.slice(0, -1);
    return requested.startsWith(prefix);
  }
  return false;
}''',
                new_block='''export function scopeMatches(pattern: string, requested: string): boolean {
  const p = pattern.trim().toLowerCase();
  const r = requested.trim().toLowerCase();
  if (p === "*" || p === r) {
    return true;
  }
  if (p.endsWith(":*")) {
    const prefix = p.slice(0, -1);
    return r.startsWith(prefix);
  }
  return false;
}''',
                touched_symbols=("scopeMatches",),
                test_body="""
assert.equal(api.scopeMatches("Doc:*", "doc:READ"), true);
""",
                base_behavior_test="""
assert.equal(api.scopeMatches("Doc:*", "doc:READ"), false);
""",
            ),
            EditDelta(
                delta_id="expand_roles_strict_unknown",
                instruction="Add an optional `strict: boolean = false` flag to `expandRoles` that throws `Error('unknown role: <name>')` when an assigned or inherited role is not found in `catalog`.",
                old_block='''export function expandRoles(
  assigned: readonly string[],
  catalog: Readonly<Record<string, RoleDef>>
): string[] {
  const visited = new Set<string>();
  const stack = assigned.slice();
  while (stack.length > 0) {
    const name = stack.pop()!;
    if (visited.has(name)) {
      continue;
    }
    const role = catalog[name];
    if (!role) {
      continue;
    }''',
                new_block='''export function expandRoles(
  assigned: readonly string[],
  catalog: Readonly<Record<string, RoleDef>>,
  strict: boolean = false
): string[] {
  const visited = new Set<string>();
  const stack = assigned.slice();
  while (stack.length > 0) {
    const name = stack.pop()!;
    if (visited.has(name)) {
      continue;
    }
    const role = catalog[name];
    if (!role) {
      if (strict) {
        throw new Error(`unknown role: ${name}`);
      }
      continue;
    }''',
                touched_symbols=("expandRoles",),
                test_body="""
assert.throws(() => api.expandRoles(["ghost"], {}, true));
""",
                base_behavior_test="""
assert.deepEqual(api.expandRoles(["ghost"], {}), []);
""",
            ),
            EditDelta(
                delta_id="effective_perms_exclude_list",
                instruction="Add an optional `revoked: readonly string[] = []` parameter to `effectivePermissions` that strips any permission present in `revoked` from the final sorted list.",
                old_block='''export function effectivePermissions(
  assignedRoles: readonly string[],
  catalog: Readonly<Record<string, RoleDef>>
): string[] {
  const roles = expandRoles(assignedRoles, catalog);
  const perms = new Set<string>();
  for (const rName of roles) {
    const role = catalog[rName];
    if (!role) {
      continue;
    }
    for (const p of role.permissions) {
      perms.add(p);
    }
  }
  return Array.from(perms).sort();
}''',
                new_block='''export function effectivePermissions(
  assignedRoles: readonly string[],
  catalog: Readonly<Record<string, RoleDef>>,
  revoked: readonly string[] = []
): string[] {
  const roles = expandRoles(assignedRoles, catalog);
  const revokedSet = new Set(revoked);
  const perms = new Set<string>();
  for (const rName of roles) {
    const role = catalog[rName];
    if (!role) {
      continue;
    }
    for (const p of role.permissions) {
      if (!revokedSet.has(p)) {
        perms.add(p);
      }
    }
  }
  return Array.from(perms).sort();
}''',
                touched_symbols=("effectivePermissions",),
                test_body="""
const cat: Record<string, api.RoleDef> = { r: { name: "r", inherits: [], permissions: ["a", "b"] } };
assert.deepEqual(api.effectivePermissions(["r"], cat, ["b"]), ["a"]);
""",
                base_behavior_test="""
const cat: Record<string, api.RoleDef> = { r: { name: "r", inherits: [], permissions: ["a", "b"] } };
assert.deepEqual(api.effectivePermissions(["r"], cat), ["a", "b"]);
""",
            ),
            EditDelta(
                delta_id="evaluate_reject_empty_scope",
                instruction="Fix `evaluateAccess` so an empty or whitespace-only `requestedScope` always returns `false` even when an `ALLOW *` rule exists.",
                old_block='''export function evaluateAccess(
  rules: readonly PolicyRule[],
  requestedScope: string
): boolean {
  let allowed = false;''',
                new_block='''export function evaluateAccess(
  rules: readonly PolicyRule[],
  requestedScope: string
): boolean {
  if (!requestedScope.trim()) {
    return false;
  }
  let allowed = false;''',
                touched_symbols=("evaluateAccess",),
                test_body="""
assert.equal(api.evaluateAccess([{ effect: "ALLOW", scope: "*" }], "   "), false);
""",
                base_behavior_test="""
assert.equal(api.evaluateAccess([{ effect: "ALLOW", scope: "*" }], "   "), true);
""",
            ),
            EditDelta(
                delta_id="diff_permissions_unchanged",
                instruction="Add an `unchanged: string[]` sorted list to the object returned by `diffPermissions` containing permissions present in both `before` and `after`.",
                old_block='''export function diffPermissions(
  before: readonly string[],
  after: readonly string[]
): { added: string[]; removed: string[] } {
  const bSet = new Set(before);
  const aSet = new Set(after);
  const added = Array.from(aSet).filter((p) => !bSet.has(p)).sort();
  const removed = Array.from(bSet).filter((p) => !aSet.has(p)).sort();
  return { added, removed };
}''',
                new_block='''export function diffPermissions(
  before: readonly string[],
  after: readonly string[]
): { added: string[]; removed: string[]; unchanged: string[] } {
  const bSet = new Set(before);
  const aSet = new Set(after);
  const added = Array.from(aSet).filter((p) => !bSet.has(p)).sort();
  const removed = Array.from(bSet).filter((p) => !aSet.has(p)).sort();
  const unchanged = Array.from(aSet).filter((p) => bSet.has(p)).sort();
  return { added, removed, unchanged };
}''',
                touched_symbols=("diffPermissions",),
                test_body="""
assert.deepEqual(api.diffPermissions(["a", "b"], ["b", "c"]), { added: ["c"], removed: ["a"], unchanged: ["b"] });
""",
                base_behavior_test="""
assert.deepEqual(api.diffPermissions(["a", "b"], ["b", "c"]), { added: ["c"], removed: ["a"] });
""",
            ),
        ),
    ),
    # =========================================================================
    # 9. ts_template_engine — Lightweight mustache string template renderer
    # =========================================================================
    CodebaseSpec(
        family="ts_template_engine",
        language="typescript",
        split="train",
        file_path="template_engine.ts",
        all_symbols=(
            "escapeHtml",
            "resolvePath",
            "extractVariables",
            "renderTemplate",
            "renderLines",
        ),
        base_code=r'''export type Context = Record<string, unknown>;

export function escapeHtml(input: string): string {
  return input
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function resolvePath(ctx: Context, path: string): unknown {
  const parts = path.trim().split(".");
  let cur: unknown = ctx;
  for (const part of parts) {
    if (cur === null || cur === undefined || typeof cur !== "object") {
      return undefined;
    }
    cur = (cur as Record<string, unknown>)[part];
  }
  return cur;
}

export function extractVariables(template: string): string[] {
  const found = new Set<string>();
  const re = /\{\{\s*([a-zA-Z0-9_.]+)\s*\}\}/g;
  let m: RegExpExecArray | null = re.exec(template);
  while (m !== null) {
    if (m[1]) {
      found.add(m[1]);
    }
    m = re.exec(template);
  }
  return Array.from(found).sort();
}

export function renderTemplate(
  template: string,
  ctx: Context,
  autoEscape: boolean = true
): string {
  return template.replace(/\{\{\s*([a-zA-Z0-9_.]+)\s*\}\}/g, (_match, expr: string) => {
    const val = resolvePath(ctx, expr);
    if (val === undefined || val === null) {
      return "";
    }
    const text = String(val);
    return autoEscape ? escapeHtml(text) : text;
  });
}

export function renderLines(
  templates: readonly string[],
  ctx: Context,
  autoEscape: boolean = true
): string[] {
  return templates.map((t) => renderTemplate(t, ctx, autoEscape));
}
''',
        test_header='import assert from "node:assert/strict";\nimport * as api from "./template_engine";\n',
        base_tests="""
assert.equal(api.renderTemplate("Hi {{ user.name }}!", { user: { name: "<Ada>" } }), "Hi &lt;Ada&gt;!");
assert.deepEqual(api.extractVariables("{{ b }} and {{ a.x }}"), ["a.x", "b"]);
""",
        test_footer='console.log("OK");\n',
        deltas=(
            EditDelta(
                delta_id="escape_single_quote",
                instruction="Update `escapeHtml` to also escape single quotes `'` as `&#39;`.",
                old_block='''export function escapeHtml(input: string): string {
  return input
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}''',
                new_block='''export function escapeHtml(input: string): string {
  return input
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}''',
                touched_symbols=("escapeHtml",),
                test_body="""
assert.equal(api.escapeHtml("O'Reilly"), "O&#39;Reilly");
""",
                base_behavior_test="""
assert.equal(api.escapeHtml("O'Reilly"), "O'Reilly");
""",
            ),
            EditDelta(
                delta_id="resolve_block_proto_keys",
                instruction="Harden `resolvePath` to return `undefined` if any path segment is `__proto__`, `constructor`, or `prototype` (preventing prototype-chain traversal) and only read own properties via `Object.prototype.hasOwnProperty.call`.",
                old_block='''  for (const part of parts) {
    if (cur === null || cur === undefined || typeof cur !== "object") {
      return undefined;
    }
    cur = (cur as Record<string, unknown>)[part];
  }''',
                new_block='''  for (const part of parts) {
    if (part === "__proto__" || part === "constructor" || part === "prototype") {
      return undefined;
    }
    if (cur === null || cur === undefined || typeof cur !== "object") {
      return undefined;
    }
    if (!Object.prototype.hasOwnProperty.call(cur, part)) {
      return undefined;
    }
    cur = (cur as Record<string, unknown>)[part];
  }''',
                touched_symbols=("resolvePath",),
                test_body="""
assert.equal(api.resolvePath({ a: 1 }, "toString"), undefined);
assert.equal(api.resolvePath({ a: 1 }, "constructor"), undefined);
""",
                base_behavior_test="""
assert.notEqual(api.resolvePath({ a: 1 }, "toString"), undefined);
""",
            ),
            EditDelta(
                delta_id="render_default_fallback_pipe",
                instruction="Extend `renderTemplate` to support default fallback syntax `{{ path | fallback text }}`: when `resolvePath(ctx, path)` is `undefined` or `null`, render the trimmed fallback text instead of `''` (still applying `autoEscape` when enabled).",
                old_block=r'''export function renderTemplate(
  template: string,
  ctx: Context,
  autoEscape: boolean = true
): string {
  return template.replace(/\{\{\s*([a-zA-Z0-9_.]+)\s*\}\}/g, (_match, expr: string) => {
    const val = resolvePath(ctx, expr);
    if (val === undefined || val === null) {
      return "";
    }
    const text = String(val);
    return autoEscape ? escapeHtml(text) : text;
  });
}''',
                new_block=r'''export function renderTemplate(
  template: string,
  ctx: Context,
  autoEscape: boolean = true
): string {
  return template.replace(
    /\{\{\s*([a-zA-Z0-9_.]+)(?:\s*\|\s*([^}]+?))?\s*\}\}/g,
    (_match, expr: string, fallback?: string) => {
      const val = resolvePath(ctx, expr);
      const text =
        val === undefined || val === null
          ? (fallback !== undefined ? fallback.trim() : "")
          : String(val);
      return autoEscape ? escapeHtml(text) : text;
    }
  );
}''',
                touched_symbols=("renderTemplate",),
                test_body="""
assert.equal(api.renderTemplate("Hello {{ name | Guest }}!", {}), "Hello Guest!");
""",
                base_behavior_test="""
assert.equal(api.renderTemplate("Hello {{ name }}!", {}), "Hello !");
""",
            ),
            EditDelta(
                delta_id="extract_vars_order_option",
                instruction="Add an optional `preserveOrder: boolean = false` flag to `extractVariables` that returns unique variable names in first-appearance order instead of alphabetical order when `true`.",
                old_block=r'''export function extractVariables(template: string): string[] {
  const found = new Set<string>();
  const re = /\{\{\s*([a-zA-Z0-9_.]+)\s*\}\}/g;
  let m: RegExpExecArray | null = re.exec(template);
  while (m !== null) {
    if (m[1]) {
      found.add(m[1]);
    }
    m = re.exec(template);
  }
  return Array.from(found).sort();
}''',
                new_block=r'''export function extractVariables(template: string, preserveOrder: boolean = false): string[] {
  const found = new Set<string>();
  const re = /\{\{\s*([a-zA-Z0-9_.]+)\s*\}\}/g;
  let m: RegExpExecArray | null = re.exec(template);
  while (m !== null) {
    if (m[1]) {
      found.add(m[1]);
    }
    m = re.exec(template);
  }
  const arr = Array.from(found);
  return preserveOrder ? arr : arr.sort();
}''',
                touched_symbols=("extractVariables",),
                test_body="""
assert.deepEqual(api.extractVariables("{{ z }} {{ a }} {{ z }}", true), ["z", "a"]);
""",
                base_behavior_test="""
assert.deepEqual(api.extractVariables("{{ z }} {{ a }} {{ z }}"), ["a", "z"]);
""",
            ),
            EditDelta(
                delta_id="render_lines_skip_blank",
                instruction="Add an optional `skipEmpty: boolean = false` flag to `renderLines` that drops any rendered line whose trimmed result is empty.",
                old_block='''export function renderLines(
  templates: readonly string[],
  ctx: Context,
  autoEscape: boolean = true
): string[] {
  return templates.map((t) => renderTemplate(t, ctx, autoEscape));
}''',
                new_block='''export function renderLines(
  templates: readonly string[],
  ctx: Context,
  autoEscape: boolean = true,
  skipEmpty: boolean = false
): string[] {
  const rendered = templates.map((t) => renderTemplate(t, ctx, autoEscape));
  return skipEmpty ? rendered.filter((ln) => ln.trim().length > 0) : rendered;
}''',
                touched_symbols=("renderLines",),
                test_body="""
assert.deepEqual(api.renderLines(["{{ a }}", "{{ missing }}"], { a: "ok" }, true, true), ["ok"]);
""",
                base_behavior_test="""
assert.deepEqual(api.renderLines(["{{ a }}", "{{ missing }}"], { a: "ok" }), ["ok", ""]);
""",
            ),
        ),
    ),
    # =========================================================================
    # 10. ts_graph_pagerank — Directed graph analyzer & centrality scorer
    # =========================================================================
    CodebaseSpec(
        family="ts_graph_pagerank",
        language="typescript",
        split="train",
        file_path="graph_analyzer.ts",
        all_symbols=(
            "Edge",
            "buildAdjacency",
            "shortestPath",
            "reachableFrom",
            "outDegrees",
            "pageRank",
        ),
        base_code='''export interface Edge {
  readonly from: string;
  readonly to: string;
}

export function buildAdjacency(edges: readonly Edge[]): Map<string, string[]> {
  const adj = new Map<string, string[]>();
  for (const e of edges) {
    if (!adj.has(e.from)) {
      adj.set(e.from, []);
    }
    if (!adj.has(e.to)) {
      adj.set(e.to, []);
    }
    adj.get(e.from)!.push(e.to);
  }
  for (const [, nbrs] of adj) {
    nbrs.sort();
  }
  return adj;
}

export function shortestPath(
  adj: ReadonlyMap<string, readonly string[]>,
  start: string,
  goal: string
): string[] | null {
  if (!adj.has(start) || !adj.has(goal)) {
    return null;
  }
  if (start === goal) {
    return [start];
  }
  const parent = new Map<string, string>();
  const visited = new Set<string>([start]);
  const queue: string[] = [start];
  let head = 0;
  while (head < queue.length) {
    const cur = queue[head++]!;
    for (const nxt of adj.get(cur) ?? []) {
      if (visited.has(nxt)) {
        continue;
      }
      visited.add(nxt);
      parent.set(nxt, cur);
      if (nxt === goal) {
        const path: string[] = [goal];
        let node = goal;
        while (node !== start) {
          node = parent.get(node)!;
          path.push(node);
        }
        return path.reverse();
      }
      queue.push(nxt);
    }
  }
  return null;
}

export function reachableFrom(
  adj: ReadonlyMap<string, readonly string[]>,
  start: string
): string[] {
  if (!adj.has(start)) {
    return [];
  }
  const visited = new Set<string>([start]);
  const stack: string[] = [start];
  while (stack.length > 0) {
    const cur = stack.pop()!;
    for (const nxt of adj.get(cur) ?? []) {
      if (!visited.has(nxt)) {
        visited.add(nxt);
        stack.push(nxt);
      }
    }
  }
  return Array.from(visited).sort();
}

export function outDegrees(adj: ReadonlyMap<string, readonly string[]>): Record<string, number> {
  const res: Record<string, number> = {};
  for (const [k, nbrs] of adj) {
    res[k] = nbrs.length;
  }
  return res;
}

export function pageRank(
  adj: ReadonlyMap<string, readonly string[]>,
  damping: number = 0.85,
  iterations: number = 20
): Record<string, number> {
  const nodes = Array.from(adj.keys()).sort();
  const n = nodes.length;
  if (n === 0) {
    return {};
  }
  let ranks = new Map<string, number>();
  for (const node of nodes) {
    ranks.set(node, 1 / n);
  }
  for (let it = 0; it < iterations; it++) {
    const next = new Map<string, number>();
    for (const node of nodes) {
      next.set(node, (1 - damping) / n);
    }
    for (const node of nodes) {
      const nbrs = adj.get(node) ?? [];
      const r = ranks.get(node) ?? 0;
      if (nbrs.length > 0) {
        const share = (damping * r) / nbrs.length;
        for (const dst of nbrs) {
          next.set(dst, (next.get(dst) ?? 0) + share);
        }
      }
    }
    ranks = next;
  }
  const out: Record<string, number> = {};
  for (const node of nodes) {
    out[node] = ranks.get(node) ?? 0;
  }
  return out;
}
''',
        test_header='import assert from "node:assert/strict";\nimport * as api from "./graph_analyzer";\n',
        base_tests="""
const adj = api.buildAdjacency([{ from: "a", to: "b" }, { from: "b", to: "c" }, { from: "c", to: "a" }]);
assert.deepEqual(api.shortestPath(adj, "a", "c"), ["a", "b", "c"]);
assert.deepEqual(api.reachableFrom(adj, "a"), ["a", "b", "c"]);
""",
        test_footer='console.log("OK");\n',
        deltas=(
            EditDelta(
                delta_id="adj_dedupe_parallel_edges",
                instruction="Add an optional `dedupe: boolean = false` flag to `buildAdjacency` that removes duplicate parallel edges to the same target neighbor.",
                old_block='''export function buildAdjacency(edges: readonly Edge[]): Map<string, string[]> {
  const adj = new Map<string, string[]>();
  for (const e of edges) {
    if (!adj.has(e.from)) {
      adj.set(e.from, []);
    }
    if (!adj.has(e.to)) {
      adj.set(e.to, []);
    }
    adj.get(e.from)!.push(e.to);
  }
  for (const [, nbrs] of adj) {
    nbrs.sort();
  }
  return adj;
}''',
                new_block='''export function buildAdjacency(
  edges: readonly Edge[],
  dedupe: boolean = false
): Map<string, string[]> {
  const adj = new Map<string, string[]>();
  for (const e of edges) {
    if (!adj.has(e.from)) {
      adj.set(e.from, []);
    }
    if (!adj.has(e.to)) {
      adj.set(e.to, []);
    }
    const list = adj.get(e.from)!;
    if (!dedupe || !list.includes(e.to)) {
      list.push(e.to);
    }
  }
  for (const [, nbrs] of adj) {
    nbrs.sort();
  }
  return adj;
}''',
                touched_symbols=("buildAdjacency",),
                test_body="""
const adj = api.buildAdjacency([{ from: "a", to: "b" }, { from: "a", to: "b" }], true);
assert.deepEqual(adj.get("a"), ["b"]);
""",
                base_behavior_test="""
const adj = api.buildAdjacency([{ from: "a", to: "b" }, { from: "a", to: "b" }]);
assert.deepEqual(adj.get("a"), ["b", "b"]);
""",
            ),
            EditDelta(
                delta_id="shortest_path_max_hops",
                instruction="Add an optional `maxHops?: number` parameter to `shortestPath` that returns `null` if no path of length `<= maxHops` edges exists.",
                old_block='''export function shortestPath(
  adj: ReadonlyMap<string, readonly string[]>,
  start: string,
  goal: string
): string[] | null {
  if (!adj.has(start) || !adj.has(goal)) {
    return null;
  }
  if (start === goal) {
    return [start];
  }
  const parent = new Map<string, string>();
  const visited = new Set<string>([start]);
  const queue: string[] = [start];
  let head = 0;
  while (head < queue.length) {
    const cur = queue[head++]!;
    for (const nxt of adj.get(cur) ?? []) {
      if (visited.has(nxt)) {
        continue;
      }
      visited.add(nxt);
      parent.set(nxt, cur);
      if (nxt === goal) {
        const path: string[] = [goal];
        let node = goal;
        while (node !== start) {
          node = parent.get(node)!;
          path.push(node);
        }
        return path.reverse();
      }
      queue.push(nxt);
    }
  }
  return null;
}''',
                new_block='''export function shortestPath(
  adj: ReadonlyMap<string, readonly string[]>,
  start: string,
  goal: string,
  maxHops?: number
): string[] | null {
  if (!adj.has(start) || !adj.has(goal)) {
    return null;
  }
  if (start === goal) {
    return [start];
  }
  const parent = new Map<string, string>();
  const dist = new Map<string, number>([[start, 0]]);
  const queue: string[] = [start];
  let head = 0;
  while (head < queue.length) {
    const cur = queue[head++]!;
    const d = dist.get(cur) ?? 0;
    if (maxHops !== undefined && d >= maxHops) {
      continue;
    }
    for (const nxt of adj.get(cur) ?? []) {
      if (dist.has(nxt)) {
        continue;
      }
      dist.set(nxt, d + 1);
      parent.set(nxt, cur);
      if (nxt === goal) {
        const path: string[] = [goal];
        let node = goal;
        while (node !== start) {
          node = parent.get(node)!;
          path.push(node);
        }
        return path.reverse();
      }
      queue.push(nxt);
    }
  }
  return null;
}''',
                touched_symbols=("shortestPath",),
                test_body="""
const adj = api.buildAdjacency([{ from: "a", to: "b" }, { from: "b", to: "c" }]);
assert.equal(api.shortestPath(adj, "a", "c", 1), null);
assert.deepEqual(api.shortestPath(adj, "a", "c", 2), ["a", "b", "c"]);
""",
                base_behavior_test="""
const adj = api.buildAdjacency([{ from: "a", to: "b" }, { from: "b", to: "c" }]);
assert.deepEqual(api.shortestPath(adj, "a", "c"), ["a", "b", "c"]);
""",
            ),
            EditDelta(
                delta_id="reachable_exclude_start_flag",
                instruction="Add an optional `includeStart: boolean = true` flag to `reachableFrom`. When `false`, exclude `start` unless `start` is reachable back from itself via a non-empty cycle.",
                old_block='''export function reachableFrom(
  adj: ReadonlyMap<string, readonly string[]>,
  start: string
): string[] {
  if (!adj.has(start)) {
    return [];
  }
  const visited = new Set<string>([start]);
  const stack: string[] = [start];
  while (stack.length > 0) {
    const cur = stack.pop()!;
    for (const nxt of adj.get(cur) ?? []) {
      if (!visited.has(nxt)) {
        visited.add(nxt);
        stack.push(nxt);
      }
    }
  }
  return Array.from(visited).sort();
}''',
                new_block='''export function reachableFrom(
  adj: ReadonlyMap<string, readonly string[]>,
  start: string,
  includeStart: boolean = true
): string[] {
  if (!adj.has(start)) {
    return [];
  }
  const visited = new Set<string>(includeStart ? [start] : []);
  const stack: string[] = [start];
  const expanded = new Set<string>([start]);
  while (stack.length > 0) {
    const cur = stack.pop()!;
    for (const nxt of adj.get(cur) ?? []) {
      visited.add(nxt);
      if (!expanded.has(nxt)) {
        expanded.add(nxt);
        stack.push(nxt);
      }
    }
  }
  return Array.from(visited).sort();
}''',
                touched_symbols=("reachableFrom",),
                test_body="""
const adj = api.buildAdjacency([{ from: "a", to: "b" }]);
assert.deepEqual(api.reachableFrom(adj, "a", false), ["b"]);
""",
                base_behavior_test="""
const adj = api.buildAdjacency([{ from: "a", to: "b" }]);
assert.deepEqual(api.reachableFrom(adj, "a"), ["a", "b"]);
""",
            ),
            EditDelta(
                delta_id="out_degrees_min_threshold",
                instruction="Add an optional `minDegree: number = 0` filter to `outDegrees` that only includes nodes with `nbrs.length >= minDegree`.",
                old_block='''export function outDegrees(adj: ReadonlyMap<string, readonly string[]>): Record<string, number> {
  const res: Record<string, number> = {};
  for (const [k, nbrs] of adj) {
    res[k] = nbrs.length;
  }
  return res;
}''',
                new_block='''export function outDegrees(
  adj: ReadonlyMap<string, readonly string[]>,
  minDegree: number = 0
): Record<string, number> {
  const res: Record<string, number> = {};
  for (const [k, nbrs] of adj) {
    if (nbrs.length >= minDegree) {
      res[k] = nbrs.length;
    }
  }
  return res;
}''',
                touched_symbols=("outDegrees",),
                test_body="""
const adj = api.buildAdjacency([{ from: "a", to: "b" }]);
assert.deepEqual(api.outDegrees(adj, 1), { a: 1 });
""",
                base_behavior_test="""
const adj = api.buildAdjacency([{ from: "a", to: "b" }]);
assert.deepEqual(api.outDegrees(adj), { a: 1, b: 0 });
""",
            ),
            EditDelta(
                delta_id="pagerank_dangling_redistribution",
                instruction="Fix `pageRank` to redistribute dangling-node mass (nodes with 0 outgoing edges) uniformly across all `n` nodes (`damping * danglingSum / n`) so total PageRank sum stays conserved at `1.0`.",
                old_block='''    for (const node of nodes) {
      const nbrs = adj.get(node) ?? [];
      const r = ranks.get(node) ?? 0;
      if (nbrs.length > 0) {
        const share = (damping * r) / nbrs.length;
        for (const dst of nbrs) {
          next.set(dst, (next.get(dst) ?? 0) + share);
        }
      }
    }''',
                new_block='''    let danglingSum = 0;
    for (const node of nodes) {
      const nbrs = adj.get(node) ?? [];
      const r = ranks.get(node) ?? 0;
      if (nbrs.length > 0) {
        const share = (damping * r) / nbrs.length;
        for (const dst of nbrs) {
          next.set(dst, (next.get(dst) ?? 0) + share);
        }
      } else {
        danglingSum += r;
      }
    }
    if (danglingSum > 0) {
      const bonus = (damping * danglingSum) / n;
      for (const node of nodes) {
        next.set(node, (next.get(node) ?? 0) + bonus);
      }
    }''',
                touched_symbols=("pageRank",),
                test_body="""
const adj = api.buildAdjacency([{ from: "a", to: "b" }]);
const pr = api.pageRank(adj, 0.85, 25);
const sum = Object.values(pr).reduce((acc, v) => acc + v, 0);
assert.ok(Math.abs(sum - 1.0) < 1e-6);
""",
                base_behavior_test="""
const adj = api.buildAdjacency([{ from: "a", to: "b" }]);
const pr = api.pageRank(adj, 0.85, 25);
const sum = Object.values(pr).reduce((acc, v) => acc + v, 0);
assert.ok(sum < 0.7);
""",
            ),
        ),
    ),
    # =========================================================================
    # 11. ts_cart_pricing — Shopping cart pricing, BOGO & shipping calculator
    # =========================================================================
    CodebaseSpec(
        family="ts_cart_pricing",
        language="typescript",
        split="train",
        file_path="cart_pricing.ts",
        all_symbols=(
            "CartItem",
            "Coupon",
            "itemRawSubtotal",
            "bogoDiscount",
            "applyCoupon",
            "shippingCost",
            "priceCart",
        ),
        base_code='''export interface CartItem {
  readonly sku: string;
  readonly qty: number;
  readonly unitCents: number;
  readonly bogoEligible?: boolean;
}

export interface Coupon {
  readonly code: string;
  readonly percentOff?: number;
  readonly flatCentsOff?: number;
  readonly minSubtotalCents?: number;
}

export function itemRawSubtotal(items: readonly CartItem[]): number {
  let sum = 0;
  for (const it of items) {
    if (it.qty < 0 || it.unitCents < 0) {
      throw new Error("negative cart values");
    }
    sum += it.qty * it.unitCents;
  }
  return sum;
}

export function bogoDiscount(items: readonly CartItem[]): number {
  let discount = 0;
  for (const it of items) {
    if (!it.bogoEligible || it.qty < 2) {
      continue;
    }
    const freeUnits = Math.floor(it.qty / 2);
    discount += freeUnits * it.unitCents;
  }
  return discount;
}

export function applyCoupon(subtotalCents: number, coupon: Coupon | null): number {
  if (!coupon || subtotalCents <= 0) {
    return 0;
  }
  if (coupon.minSubtotalCents !== undefined && subtotalCents < coupon.minSubtotalCents) {
    return 0;
  }
  let off = 0;
  if (coupon.percentOff !== undefined && coupon.percentOff > 0) {
    off += Math.floor((subtotalCents * coupon.percentOff) / 100);
  }
  if (coupon.flatCentsOff !== undefined && coupon.flatCentsOff > 0) {
    off += coupon.flatCentsOff;
  }
  return Math.min(subtotalCents, off);
}

export function shippingCost(netSubtotalCents: number, freeThresholdCents: number, flatRateCents: number): number {
  if (netSubtotalCents <= 0) {
    return 0;
  }
  return netSubtotalCents >= freeThresholdCents ? 0 : flatRateCents;
}

export function priceCart(
  items: readonly CartItem[],
  coupon: Coupon | null,
  freeShippingAt: number = 5000,
  flatShipping: number = 799
): { subtotal: number; bogoOff: number; couponOff: number; shipping: number; total: number } {
  const subtotal = itemRawSubtotal(items);
  const bogoOff = bogoDiscount(items);
  const afterBogo = subtotal - bogoOff;
  const couponOff = applyCoupon(afterBogo, coupon);
  const net = afterBogo - couponOff;
  const shipping = shippingCost(net, freeShippingAt, flatShipping);
  return {
    subtotal,
    bogoOff,
    couponOff,
    shipping,
    total: net + shipping,
  };
}
''',
        test_header='import assert from "node:assert/strict";\nimport * as api from "./cart_pricing";\n',
        base_tests="""
const items: api.CartItem[] = [{ sku: "S1", qty: 2, unitCents: 1000, bogoEligible: true }];
const res = api.priceCart(items, { code: "SAVE10", percentOff: 10 }, 5000, 500);
assert.equal(res.subtotal, 2000);
assert.equal(res.bogoOff, 1000);
assert.equal(res.couponOff, 100);
assert.equal(res.shipping, 500);
assert.equal(res.total, 1400);
""",
        test_footer='console.log("OK");\n',
        deltas=(
            EditDelta(
                delta_id="bogo_half_off_mode",
                instruction="Add an optional `secondPercentOff: number = 100` parameter to `bogoDiscount` (e.g., `50` for Buy-One-Get-One-50%-Off), discounting `Math.floor((freeUnits * it.unitCents * secondPercentOff) / 100)`.",
                old_block='''export function bogoDiscount(items: readonly CartItem[]): number {
  let discount = 0;
  for (const it of items) {
    if (!it.bogoEligible || it.qty < 2) {
      continue;
    }
    const freeUnits = Math.floor(it.qty / 2);
    discount += freeUnits * it.unitCents;
  }
  return discount;
}''',
                new_block='''export function bogoDiscount(
  items: readonly CartItem[],
  secondPercentOff: number = 100
): number {
  let discount = 0;
  for (const it of items) {
    if (!it.bogoEligible || it.qty < 2) {
      continue;
    }
    const freeUnits = Math.floor(it.qty / 2);
    discount += Math.floor((freeUnits * it.unitCents * secondPercentOff) / 100);
  }
  return discount;
}''',
                touched_symbols=("bogoDiscount",),
                test_body="""
assert.equal(api.bogoDiscount([{ sku: "A", qty: 3, unitCents: 1000, bogoEligible: true }], 50), 500);
""",
                base_behavior_test="""
assert.equal(api.bogoDiscount([{ sku: "A", qty: 3, unitCents: 1000, bogoEligible: true }]), 1000);
""",
            ),
            EditDelta(
                delta_id="coupon_max_percent_guard",
                instruction="In `applyCoupon`, clamp `coupon.percentOff` to at most `100` and ignore coupons whose `code.trim()` is empty.",
                old_block='''  if (!coupon || subtotalCents <= 0) {
    return 0;
  }
  if (coupon.minSubtotalCents !== undefined && subtotalCents < coupon.minSubtotalCents) {
    return 0;
  }
  let off = 0;
  if (coupon.percentOff !== undefined && coupon.percentOff > 0) {
    off += Math.floor((subtotalCents * coupon.percentOff) / 100);
  }''',
                new_block='''  if (!coupon || !coupon.code.trim() || subtotalCents <= 0) {
    return 0;
  }
  if (coupon.minSubtotalCents !== undefined && subtotalCents < coupon.minSubtotalCents) {
    return 0;
  }
  let off = 0;
  if (coupon.percentOff !== undefined && coupon.percentOff > 0) {
    const pct = Math.min(100, coupon.percentOff);
    off += Math.floor((subtotalCents * pct) / 100);
  }''',
                touched_symbols=("applyCoupon",),
                test_body="""
assert.equal(api.applyCoupon(1000, { code: "  ", percentOff: 20 }), 0);
""",
                base_behavior_test="""
assert.equal(api.applyCoupon(1000, { code: "  ", percentOff: 20 }), 200);
""",
            ),
            EditDelta(
                delta_id="shipping_express_surcharge",
                instruction="Add an optional `expressSurchargeCents: number = 0` parameter to `shippingCost` that is always added when `netSubtotalCents > 0`, even if standard shipping qualifies for the free threshold.",
                old_block='''export function shippingCost(netSubtotalCents: number, freeThresholdCents: number, flatRateCents: number): number {
  if (netSubtotalCents <= 0) {
    return 0;
  }
  return netSubtotalCents >= freeThresholdCents ? 0 : flatRateCents;
}''',
                new_block='''export function shippingCost(
  netSubtotalCents: number,
  freeThresholdCents: number,
  flatRateCents: number,
  expressSurchargeCents: number = 0
): number {
  if (netSubtotalCents <= 0) {
    return 0;
  }
  const base = netSubtotalCents >= freeThresholdCents ? 0 : flatRateCents;
  return base + Math.max(0, expressSurchargeCents);
}''',
                touched_symbols=("shippingCost",),
                test_body="""
assert.equal(api.shippingCost(6000, 5000, 799, 1200), 1200);
assert.equal(api.shippingCost(2000, 5000, 799, 1200), 1999);
""",
                base_behavior_test="""
assert.equal(api.shippingCost(6000, 5000, 799), 0);
""",
            ),
            EditDelta(
                delta_id="subtotal_ignore_zero_qty_validation",
                instruction="In `itemRawSubtotal`, also throw an `Error('non-integer quantity')` if `!Number.isInteger(it.qty)`.",
                old_block='''  for (const it of items) {
    if (it.qty < 0 || it.unitCents < 0) {
      throw new Error("negative cart values");
    }''',
                new_block='''  for (const it of items) {
    if (!Number.isInteger(it.qty)) {
      throw new Error("non-integer quantity");
    }
    if (it.qty < 0 || it.unitCents < 0) {
      throw new Error("negative cart values");
    }''',
                touched_symbols=("itemRawSubtotal",),
                test_body="""
assert.throws(() => api.itemRawSubtotal([{ sku: "A", qty: 1.5, unitCents: 100 }]));
""",
                base_behavior_test="""
assert.equal(api.itemRawSubtotal([{ sku: "A", qty: 1.5, unitCents: 100 }]), 150);
""",
            ),
            EditDelta(
                delta_id="price_cart_tax_bps",
                instruction="Add an optional `taxBps: number = 0` parameter to `priceCart` that computes `tax = Math.floor((net * taxBps) / 10000)` on the discounted merchandise subtotal and adds `tax` to `total` (also returning `tax` in the result object).",
                old_block='''export function priceCart(
  items: readonly CartItem[],
  coupon: Coupon | null,
  freeShippingAt: number = 5000,
  flatShipping: number = 799
): { subtotal: number; bogoOff: number; couponOff: number; shipping: number; total: number } {
  const subtotal = itemRawSubtotal(items);
  const bogoOff = bogoDiscount(items);
  const afterBogo = subtotal - bogoOff;
  const couponOff = applyCoupon(afterBogo, coupon);
  const net = afterBogo - couponOff;
  const shipping = shippingCost(net, freeShippingAt, flatShipping);
  return {
    subtotal,
    bogoOff,
    couponOff,
    shipping,
    total: net + shipping,
  };
}''',
                new_block='''export function priceCart(
  items: readonly CartItem[],
  coupon: Coupon | null,
  freeShippingAt: number = 5000,
  flatShipping: number = 799,
  taxBps: number = 0
): { subtotal: number; bogoOff: number; couponOff: number; tax: number; shipping: number; total: number } {
  const subtotal = itemRawSubtotal(items);
  const bogoOff = bogoDiscount(items);
  const afterBogo = subtotal - bogoOff;
  const couponOff = applyCoupon(afterBogo, coupon);
  const net = afterBogo - couponOff;
  const tax = taxBps > 0 ? Math.floor((net * taxBps) / 10000) : 0;
  const shipping = shippingCost(net, freeShippingAt, flatShipping);
  return {
    subtotal,
    bogoOff,
    couponOff,
    tax,
    shipping,
    total: net + tax + shipping,
  };
}''',
                touched_symbols=("priceCart",),
                test_body="""
const r = api.priceCart([{ sku: "A", qty: 1, unitCents: 2000 }], null, 5000, 500, 1000);
assert.equal(r.tax, 200);
assert.equal(r.total, 2700);
""",
                base_behavior_test="""
const r = api.priceCart([{ sku: "A", qty: 1, unitCents: 2000 }], null, 5000, 500);
assert.equal(r.total, 2500);
""",
            ),
        ),
    ),
    # =========================================================================
    # 12. [VAL] ts_val_ini_config — Typed INI config parser & interpolator
    # =========================================================================
    CodebaseSpec(
        family="ts_val_ini_config",
        language="typescript",
        split="val",
        file_path="ini_config.ts",
        all_symbols=(
            "IniDocument",
            "parseIni",
            "getIniValue",
            "interpolateValue",
            "coerceBool",
            "serializeIni",
        ),
        base_code='''export type IniDocument = Record<string, Record<string, string>>;

export function parseIni(source: string): IniDocument {
  const doc: IniDocument = { default: {} };
  let section = "default";
  for (const rawLine of source.split(/\\r?\\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#") || line.startsWith(";")) {
      continue;
    }
    if (line.startsWith("[") && line.endsWith("]")) {
      section = line.slice(1, -1).trim();
      if (!doc[section]) {
        doc[section] = {};
      }
      continue;
    }
    const eq = line.indexOf("=");
    if (eq === -1) {
      continue;
    }
    const key = line.slice(0, eq).trim();
    const val = line.slice(eq + 1).trim();
    if (key) {
      doc[section]![key] = val;
    }
  }
  return doc;
}

export function getIniValue(
  doc: IniDocument,
  section: string,
  key: string,
  fallback?: string
): string | undefined {
  const sec = doc[section];
  if (sec && sec[key] !== undefined) {
    return sec[key];
  }
  const def = doc.default;
  if (def && def[key] !== undefined) {
    return def[key];
  }
  return fallback;
}

export function interpolateValue(
  doc: IniDocument,
  section: string,
  raw: string
): string {
  return raw.replace(/\\$\\{([a-zA-Z0-9_.-]+)\\}/g, (_m, ref: string) => {
    const found = getIniValue(doc, section, ref);
    return found !== undefined ? found : "";
  });
}

export function coerceBool(raw: string | undefined, defaultVal: boolean): boolean {
  if (raw === undefined) {
    return defaultVal;
  }
  const low = raw.trim().toLowerCase();
  if (low === "true" || low === "1" || low === "yes") {
    return true;
  }
  if (low === "false" || low === "0" || low === "no") {
    return false;
  }
  return defaultVal;
}

export function serializeIni(doc: IniDocument): string {
  const sections = Object.keys(doc).sort();
  const blocks: string[] = [];
  for (const sec of sections) {
    const entries = Object.entries(doc[sec] ?? {}).sort(([a], [b]) => a.localeCompare(b));
    if (entries.length === 0) {
      continue;
    }
    const lines = [`[${sec}]`];
    for (const [k, v] of entries) {
      lines.push(`${k} = ${v}`);
    }
    blocks.push(lines.join("\\n"));
  }
  return blocks.join("\\n\\n");
}
''',
        test_header='import assert from "node:assert/strict";\nimport * as api from "./ini_config";\n',
        base_tests="""
const doc = api.parseIni("host = localhost\\n[db]\\nport = 5432\\nurl = pg://${host}:${port}\\n");
assert.equal(api.getIniValue(doc, "db", "host"), "localhost");
assert.equal(api.interpolateValue(doc, "db", doc.db!.url!), "pg://localhost:5432");
""",
        test_footer='console.log("OK");\n',
        deltas=(
            EditDelta(
                delta_id="ini_strip_quoted_values",
                instruction="Update `parseIni` to strip matching outer double quotes (`\"...\"`) or single quotes (`'...'`) around parsed values.",
                old_block='''    const key = line.slice(0, eq).trim();
    const val = line.slice(eq + 1).trim();
    if (key) {
      doc[section]![key] = val;
    }''',
                new_block='''    const key = line.slice(0, eq).trim();
    let val = line.slice(eq + 1).trim();
    if (
      val.length >= 2 &&
      ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'")))
    ) {
      val = val.slice(1, -1);
    }
    if (key) {
      doc[section]![key] = val;
    }''',
                touched_symbols=("parseIni",),
                test_body="""
const d = api.parseIni('[app]\\nname = "My App"\\n');
assert.equal(d.app!.name, "My App");
""",
                base_behavior_test="""
const d = api.parseIni('[app]\\nname = "My App"\\n');
assert.equal(d.app!.name, '"My App"');
""",
            ),
            EditDelta(
                delta_id="get_ini_no_default_fallback",
                instruction="Add an optional `inheritDefault: boolean = true` flag to `getIniValue`. When `false`, skip falling back to `doc.default` and return `fallback` directly if `section` does not contain `key`.",
                old_block='''export function getIniValue(
  doc: IniDocument,
  section: string,
  key: string,
  fallback?: string
): string | undefined {
  const sec = doc[section];
  if (sec && sec[key] !== undefined) {
    return sec[key];
  }
  const def = doc.default;
  if (def && def[key] !== undefined) {
    return def[key];
  }
  return fallback;
}''',
                new_block='''export function getIniValue(
  doc: IniDocument,
  section: string,
  key: string,
  fallback?: string,
  inheritDefault: boolean = true
): string | undefined {
  const sec = doc[section];
  if (sec && sec[key] !== undefined) {
    return sec[key];
  }
  if (inheritDefault) {
    const def = doc.default;
    if (def && def[key] !== undefined) {
      return def[key];
    }
  }
  return fallback;
}''',
                touched_symbols=("getIniValue",),
                test_body="""
const d = api.parseIni("k = global\\n[sec]\\nother = 1\\n");
assert.equal(api.getIniValue(d, "sec", "k", "none", false), "none");
""",
                base_behavior_test="""
const d = api.parseIni("k = global\\n[sec]\\nother = 1\\n");
assert.equal(api.getIniValue(d, "sec", "k", "none"), "global");
""",
            ),
            EditDelta(
                delta_id="interpolate_cross_section_ref",
                instruction="Extend `interpolateValue` to support `${otherSection.key}` cross-section references: if `ref` contains a dot, look up `key` in `otherSection` (without falling back to `default`), otherwise look up `ref` in `section`.",
                old_block='''export function interpolateValue(
  doc: IniDocument,
  section: string,
  raw: string
): string {
  return raw.replace(/\\$\\{([a-zA-Z0-9_.-]+)\\}/g, (_m, ref: string) => {
    const found = getIniValue(doc, section, ref);
    return found !== undefined ? found : "";
  });
}''',
                new_block='''export function interpolateValue(
  doc: IniDocument,
  section: string,
  raw: string
): string {
  return raw.replace(/\\$\\{([a-zA-Z0-9_.-]+)\\}/g, (_m, ref: string) => {
    const dot = ref.indexOf(".");
    if (dot !== -1) {
      const targetSec = ref.slice(0, dot);
      const targetKey = ref.slice(dot + 1);
      const found = doc[targetSec]?.[targetKey];
      return found !== undefined ? found : "";
    }
    const found = getIniValue(doc, section, ref);
    return found !== undefined ? found : "";
  });
}''',
                touched_symbols=("interpolateValue",),
                test_body="""
const d = api.parseIni("[net]\\nhost = db.local\\n[app]\\ndsn = ${net.host}:5432\\n");
assert.equal(api.interpolateValue(d, "app", d.app!.dsn!), "db.local:5432");
""",
                base_behavior_test="""
const d = api.parseIni("[net]\\nhost = db.local\\n[app]\\ndsn = ${net.host}:5432\\n");
assert.equal(api.interpolateValue(d, "app", d.app!.dsn!), ":5432");
""",
            ),
            EditDelta(
                delta_id="coerce_bool_on_off",
                instruction="Extend `coerceBool` to recognize `'on'` as `true` and `'off'` as `false` (case-insensitively).",
                old_block='''  if (low === "true" || low === "1" || low === "yes") {
    return true;
  }
  if (low === "false" || low === "0" || low === "no") {
    return false;
  }''',
                new_block='''  if (low === "true" || low === "1" || low === "yes" || low === "on") {
    return true;
  }
  if (low === "false" || low === "0" || low === "no" || low === "off") {
    return false;
  }''',
                touched_symbols=("coerceBool",),
                test_body="""
assert.equal(api.coerceBool("ON", false), true);
assert.equal(api.coerceBool("off", true), false);
""",
                base_behavior_test="""
assert.equal(api.coerceBool("ON", false), false);
""",
            ),
            EditDelta(
                delta_id="serialize_quote_spaces",
                instruction="Update `serializeIni` so values with leading or trailing whitespace or containing `#` or `;` are wrapped in double quotes when serialized.",
                old_block='''    for (const [k, v] of entries) {
      lines.push(`${k} = ${v}`);
    }''',
                new_block='''    for (const [k, v] of entries) {
      const needsQuote = v !== v.trim() || v.includes("#") || v.includes(";");
      lines.push(`${k} = ${needsQuote ? `"${v}"` : v}`);
    }''',
                touched_symbols=("serializeIni",),
                test_body="""
assert.equal(api.serializeIni({ app: { note: "a#b" } }), '[app]\\nnote = "a#b"');
""",
                base_behavior_test="""
assert.equal(api.serializeIni({ app: { note: "a#b" } }), "[app]\\nnote = a#b");
""",
            ),
        ),
    ),
    # =========================================================================
    # 13. [VAL] ts_val_feature_flags — Deterministic rollout & segment evaluator
    # =========================================================================
    CodebaseSpec(
        family="ts_val_feature_flags",
        language="typescript",
        split="val",
        file_path="feature_flags.ts",
        all_symbols=(
            "TargetRule",
            "FlagConfig",
            "UserContext",
            "bucketHash",
            "matchesRule",
            "evaluateFlag",
            "evaluateBatch",
            "rolloutCoverage",
        ),
        base_code='''export interface TargetRule {
  readonly attr: string;
  readonly op: "eq" | "in" | "prefix";
  readonly values: readonly string[];
  readonly serve: boolean;
}

export interface FlagConfig {
  readonly key: string;
  readonly enabled: boolean;
  readonly rolloutPct: number; // 0..100
  readonly overrides: Readonly<Record<string, boolean>>;
  readonly rules: readonly TargetRule[];
}

export interface UserContext {
  readonly userId: string;
  readonly attrs: Readonly<Record<string, string>>;
}

export function bucketHash(flagKey: string, userId: string): number {
  const input = `${flagKey}:${userId}`;
  let h = 2166136261;
  for (let i = 0; i < input.length; i++) {
    h ^= input.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0) % 100;
}

export function matchesRule(rule: TargetRule, user: UserContext): boolean {
  const val = user.attrs[rule.attr];
  if (val === undefined) {
    return false;
  }
  if (rule.op === "eq") {
    return rule.values.length > 0 && val === rule.values[0];
  }
  if (rule.op === "in") {
    return rule.values.includes(val);
  }
  return rule.values.some((p) => val.startsWith(p));
}

export function evaluateFlag(flag: FlagConfig, user: UserContext): boolean {
  if (!flag.enabled) {
    return false;
  }
  if (Object.prototype.hasOwnProperty.call(flag.overrides, user.userId)) {
    return flag.overrides[user.userId]!;
  }
  for (const rule of flag.rules) {
    if (matchesRule(rule, user)) {
      return rule.serve;
    }
  }
  const pct = Math.max(0, Math.min(100, flag.rolloutPct));
  return bucketHash(flag.key, user.userId) < pct;
}

export function evaluateBatch(
  flags: readonly FlagConfig[],
  user: UserContext
): Record<string, boolean> {
  const out: Record<string, boolean> = {};
  for (const f of flags) {
    out[f.key] = evaluateFlag(f, user);
  }
  return out;
}

export function rolloutCoverage(
  flag: FlagConfig,
  users: readonly UserContext[]
): number {
  if (users.length === 0) {
    return 0;
  }
  let enabledCount = 0;
  for (const u of users) {
    if (evaluateFlag(flag, u)) {
      enabledCount++;
    }
  }
  return enabledCount / users.length;
}
''',
        test_header='import assert from "node:assert/strict";\nimport * as api from "./feature_flags";\n',
        base_tests="""
const flag: api.FlagConfig = {
  key: "new_ui",
  enabled: true,
  rolloutPct: 0,
  overrides: { u1: true },
  rules: [{ attr: "plan", op: "eq", values: ["pro"], serve: true }],
};
assert.equal(api.evaluateFlag(flag, { userId: "u1", attrs: {} }), true);
assert.equal(api.evaluateFlag(flag, { userId: "u2", attrs: { plan: "pro" } }), true);
assert.equal(api.evaluateFlag(flag, { userId: "u3", attrs: { plan: "free" } }), false);
""",
        test_footer='console.log("OK");\n',
        deltas=(
            EditDelta(
                delta_id="bucket_hash_salt_param",
                instruction="Add an optional `salt: string = ''` parameter to `bucketHash` that appends `:${salt}` to `input` when `salt` is non-empty.",
                old_block='''export function bucketHash(flagKey: string, userId: string): number {
  const input = `${flagKey}:${userId}`;''',
                new_block='''export function bucketHash(flagKey: string, userId: string, salt: string = ""): number {
  const input = salt ? `${flagKey}:${userId}:${salt}` : `${flagKey}:${userId}`;''',
                touched_symbols=("bucketHash",),
                test_body="""
const a = api.bucketHash("f", "u1", "s1");
const b = api.bucketHash("f", "u1", "s2");
assert.ok(a >= 0 && a < 100 && b >= 0 && b < 100 && a !== b);
""",
                base_behavior_test="""
const a = api.bucketHash("f", "u1");
assert.ok(a >= 0 && a < 100);
""",
            ),
            EditDelta(
                delta_id="matches_rule_userid_builtin",
                instruction="Update `matchesRule` so when `rule.attr === 'userId'`, it reads `user.userId` instead of `user.attrs['userId']`.",
                old_block='''export function matchesRule(rule: TargetRule, user: UserContext): boolean {
  const val = user.attrs[rule.attr];''',
                new_block='''export function matchesRule(rule: TargetRule, user: UserContext): boolean {
  const val = rule.attr === "userId" ? user.userId : user.attrs[rule.attr];''',
                touched_symbols=("matchesRule",),
                test_body="""
assert.equal(api.matchesRule({ attr: "userId", op: "prefix", values: ["beta_"], serve: true }, { userId: "beta_42", attrs: {} }), true);
""",
                base_behavior_test="""
assert.equal(api.matchesRule({ attr: "userId", op: "prefix", values: ["beta_"], serve: true }, { userId: "beta_42", attrs: {} }), false);
""",
            ),
            EditDelta(
                delta_id="evaluate_flag_empty_userid_guard",
                instruction="In `evaluateFlag`, if `user.userId` is empty (`!user.userId.trim()`), bypass percentage bucket hashing and return `false` when no override or targeting rule matched.",
                old_block='''  const pct = Math.max(0, Math.min(100, flag.rolloutPct));
  return bucketHash(flag.key, user.userId) < pct;''',
                new_block='''  if (!user.userId.trim()) {
    return false;
  }
  const pct = Math.max(0, Math.min(100, flag.rolloutPct));
  return bucketHash(flag.key, user.userId) < pct;''',
                touched_symbols=("evaluateFlag",),
                test_body="""
const f: api.FlagConfig = { key: "k", enabled: true, rolloutPct: 100, overrides: {}, rules: [] };
assert.equal(api.evaluateFlag(f, { userId: "  ", attrs: {} }), false);
""",
                base_behavior_test="""
const f: api.FlagConfig = { key: "k", enabled: true, rolloutPct: 100, overrides: {}, rules: [] };
assert.equal(api.evaluateFlag(f, { userId: "  ", attrs: {} }), true);
""",
            ),
            EditDelta(
                delta_id="evaluate_batch_prefix_filter",
                instruction="Add an optional `keyPrefix?: string` filter to `evaluateBatch` that only evaluates and includes flags whose `key` starts with `keyPrefix`.",
                old_block='''export function evaluateBatch(
  flags: readonly FlagConfig[],
  user: UserContext
): Record<string, boolean> {
  const out: Record<string, boolean> = {};
  for (const f of flags) {
    out[f.key] = evaluateFlag(f, user);
  }
  return out;
}''',
                new_block='''export function evaluateBatch(
  flags: readonly FlagConfig[],
  user: UserContext,
  keyPrefix?: string
): Record<string, boolean> {
  const out: Record<string, boolean> = {};
  for (const f of flags) {
    if (keyPrefix !== undefined && !f.key.startsWith(keyPrefix)) {
      continue;
    }
    out[f.key] = evaluateFlag(f, user);
  }
  return out;
}''',
                touched_symbols=("evaluateBatch",),
                test_body="""
const fs: api.FlagConfig[] = [
  { key: "ui.dark", enabled: true, rolloutPct: 100, overrides: {}, rules: [] },
  { key: "api.v2", enabled: true, rolloutPct: 100, overrides: {}, rules: [] },
];
assert.deepEqual(api.evaluateBatch(fs, { userId: "u1", attrs: {} }, "ui."), { "ui.dark": true });
""",
                base_behavior_test="""
const fs: api.FlagConfig[] = [
  { key: "ui.dark", enabled: true, rolloutPct: 100, overrides: {}, rules: [] },
  { key: "api.v2", enabled: true, rolloutPct: 100, overrides: {}, rules: [] },
];
assert.equal(Object.keys(api.evaluateBatch(fs, { userId: "u1", attrs: {} })).length, 2);
""",
            ),
            EditDelta(
                delta_id="rollout_coverage_percent_mode",
                instruction="Add an optional `asPercent: boolean = false` flag to `rolloutCoverage` that returns the percentage `0..100` (`(enabledCount * 100) / users.length`) when `true`.",
                old_block='''export function rolloutCoverage(
  flag: FlagConfig,
  users: readonly UserContext[]
): number {
  if (users.length === 0) {
    return 0;
  }
  let enabledCount = 0;
  for (const u of users) {
    if (evaluateFlag(flag, u)) {
      enabledCount++;
    }
  }
  return enabledCount / users.length;
}''',
                new_block='''export function rolloutCoverage(
  flag: FlagConfig,
  users: readonly UserContext[],
  asPercent: boolean = false
): number {
  if (users.length === 0) {
    return 0;
  }
  let enabledCount = 0;
  for (const u of users) {
    if (evaluateFlag(flag, u)) {
      enabledCount++;
    }
  }
  const ratio = enabledCount / users.length;
  return asPercent ? ratio * 100 : ratio;
}''',
                touched_symbols=("rolloutCoverage",),
                test_body="""
const f: api.FlagConfig = { key: "k", enabled: true, rolloutPct: 0, overrides: { u1: true }, rules: [] };
assert.equal(api.rolloutCoverage(f, [{ userId: "u1", attrs: {} }, { userId: "u2", attrs: {} }], true), 50);
""",
                base_behavior_test="""
const f: api.FlagConfig = { key: "k", enabled: true, rolloutPct: 0, overrides: { u1: true }, rules: [] };
assert.equal(api.rolloutCoverage(f, [{ userId: "u1", attrs: {} }, { userId: "u2", attrs: {} }]), 0.5);
""",
            ),
        ),
    ),
)
