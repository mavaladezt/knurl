"""Discriminated union & exhaustiveness narrowing families for TS-R2 (8 train x 24 + 2 val x 18 = 228 tasks).

Train families (8):
  1. union_ast_eval
  2. union_protocol_fsm
  3. union_schema_validator
  4. union_order_workflow
  5. union_command_cqrs
  6. union_http_routing
  7. union_tree_visitors
  8. union_diagnostic_errors

Val families (2, strictly held-out):
  9. val_union_query_planner
 10. val_union_access_policy
"""

from __future__ import annotations

from ts_v4_lib import TsSpec


def _spec(
    task_id: str,
    family: str,
    split: str,
    difficulty: str,
    description: str,
    api_signature: str,
    code: str,
    test_code: str,
    prompt_variant: int,
) -> TsSpec:
    return TsSpec(
        task_id=task_id,
        family=family,
        category="discriminated_unions",
        split=split,
        mode="greenfield",
        difficulty=difficulty,
        description=description,
        api_signature=api_signature,
        reference_files={"src/solution.ts": code.strip() + "\n"},
        test_code=test_code.strip() + "\n",
        prompt_variant=prompt_variant,
    )


def _build_ast_eval() -> list[TsSpec]:
    fam = "union_ast_eval"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Arithmetic AST evaluator with division-by-zero & variable env Result (4 variants)
    for node_t, res_t, fn_name in [
        ("ArithNode", "EvalOutcome", "evalArithAst"),
        ("CalcAst", "CalcResult", "evaluateCalcTree"),
        ("NumExpr", "NumEvalRes", "computeNumExpr"),
        ("MathAst", "MathOutcome", "runMathAst"),
    ]:
        api = f"export type {node_t} = {{ readonly tag: 'num'; readonly value: number }} | {{ readonly tag: 'var'; readonly name: string }} | {{ readonly tag: 'neg'; readonly inner: {node_t} }} | {{ readonly tag: 'bin'; readonly op: '+' | '-' | '*' | '/'; readonly left: {node_t}; readonly right: {node_t} }};\nexport type {res_t} = {{ readonly ok: true; readonly value: number }} | {{ readonly ok: false; readonly error: string }};\nexport function {fn_name}(node: {node_t}, env: Readonly<Record<string, number>>): {res_t};"
        code = f"""
export type {node_t} =
  | {{ readonly tag: "num"; readonly value: number }}
  | {{ readonly tag: "var"; readonly name: string }}
  | {{ readonly tag: "neg"; readonly inner: {node_t} }}
  | {{ readonly tag: "bin"; readonly op: "+" | "-" | "*" | "/"; readonly left: {node_t}; readonly right: {node_t} }};

export type {res_t} =
  | {{ readonly ok: true; readonly value: number }}
  | {{ readonly ok: false; readonly error: string }};

function absurd(x: never): never {{
  throw new Error(`Unhandled node: ${{String(x)}}`);
}}

export function {fn_name}(node: {node_t}, env: Readonly<Record<string, number>>): {res_t} {{
  switch (node.tag) {{
    case "num":
      return {{ ok: true, value: node.value }};
    case "var": {{
      const v = env[node.name];
      return v === undefined ? {{ ok: false, error: `Unknown variable: ${{node.name}}` }} : {{ ok: true, value: v }};
    }}
    case "neg": {{
      const r = {fn_name}(node.inner, env);
      return r.ok ? {{ ok: true, value: -r.value }} : r;
    }}
    case "bin": {{
      const l = {fn_name}(node.left, env);
      if (!l.ok) return l;
      const r = {fn_name}(node.right, env);
      if (!r.ok) return r;
      switch (node.op) {{
        case "+": return {{ ok: true, value: l.value + r.value }};
        case "-": return {{ ok: true, value: l.value - r.value }};
        case "*": return {{ ok: true, value: l.value * r.value }};
        case "/":
          return r.value === 0
            ? {{ ok: false, error: "Division by zero" }}
            : {{ ok: true, value: l.value / r.value }};
      }}
    }}
    default:
      return absurd(node);
  }}
}}
"""
        test = f"""
import {{ {fn_name}, type {node_t} }} from "./solution.js";
const ast: {node_t} = {{
  tag: "bin",
  op: "/",
  left: {{ tag: "bin", op: "+", left: {{ tag: "var", name: "x" }}, right: {{ tag: "num", value: 4 }} }},
  right: {{ tag: "neg", inner: {{ tag: "num", value: -2 }} }},
}};
assertEq({fn_name}(ast, {{ x: 6 }}), {{ ok: true, value: 5 }});
assertEq({fn_name}({{ tag: "bin", op: "/", left: {{ tag: "num", value: 1 }}, right: {{ tag: "num", value: 0 }} }}, {{}}), {{ ok: false, error: "Division by zero" }});
assert(!{fn_name}({{ tag: "var", name: "missing" }}, {{}}).ok);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement exhaustive arithmetic AST evaluator `{fn_name}` handling variables, unary negation, binary ops, and division by zero.", api, code, test, idx))
        idx += 1

    # Archetype 2: Constant-folding AST optimizer (4 variants)
    for node_t, fn_name in [
        ("FoldExpr", "foldConstants"),
        ("OptAst", "simplifyArithAst"),
        ("ConstAst", "optimizeExprTree"),
        ("SimpNode", "reduceConstantAst"),
    ]:
        api = f"export type {node_t} = {{ readonly kind: 'lit'; readonly value: number }} | {{ readonly kind: 'sym'; readonly id: string }} | {{ readonly kind: 'add'; readonly a: {node_t}; readonly b: {node_t} }} | {{ readonly kind: 'mul'; readonly a: {node_t}; readonly b: {node_t} }};\nexport function {fn_name}(node: {node_t}): {node_t};"
        code = f"""
export type {node_t} =
  | {{ readonly kind: "lit"; readonly value: number }}
  | {{ readonly kind: "sym"; readonly id: string }}
  | {{ readonly kind: "add"; readonly a: {node_t}; readonly b: {node_t} }}
  | {{ readonly kind: "mul"; readonly a: {node_t}; readonly b: {node_t} }};

export function {fn_name}(node: {node_t}): {node_t} {{
  switch (node.kind) {{
    case "lit":
    case "sym":
      return node;
    case "add": {{
      const a = {fn_name}(node.a);
      const b = {fn_name}(node.b);
      if (a.kind === "lit" && b.kind === "lit") return {{ kind: "lit", value: a.value + b.value }};
      if (a.kind === "lit" && a.value === 0) return b;
      if (b.kind === "lit" && b.value === 0) return a;
      return {{ kind: "add", a, b }};
    }}
    case "mul": {{
      const a = {fn_name}(node.a);
      const b = {fn_name}(node.b);
      if (a.kind === "lit" && b.kind === "lit") return {{ kind: "lit", value: a.value * b.value }};
      if ((a.kind === "lit" && a.value === 0) || (b.kind === "lit" && b.value === 0)) return {{ kind: "lit", value: 0 }};
      if (a.kind === "lit" && a.value === 1) return b;
      if (b.kind === "lit" && b.value === 1) return a;
      return {{ kind: "mul", a, b }};
    }}
  }}
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}({{ kind: "add", a: {{ kind: "lit", value: 2 }}, b: {{ kind: "mul", a: {{ kind: "lit", value: 3 }}, b: {{ kind: "lit", value: 4 }} }} }}), {{ kind: "lit", value: 14 }});
assertEq({fn_name}({{ kind: "mul", a: {{ kind: "sym", id: "x" }}, b: {{ kind: "lit", value: 0 }} }}), {{ kind: "lit", value: 0 }});
assertEq({fn_name}({{ kind: "add", a: {{ kind: "sym", id: "y" }}, b: {{ kind: "lit", value: 0 }} }}), {{ kind: "sym", id: "y" }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement constant folding & algebraic identity simplification (`+0`, `*0`, `*1`) in `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 3: Boolean formula AST evaluator + free-variable collector (4 variants)
    for node_t, eval_fn, vars_fn in [
        ("BoolAst", "evalBoolAst", "freeBoolVars"),
        ("LogicTree", "evalLogicTree", "collectLogicVars"),
        ("PropFormula", "evaluateFormula", "extractFormulaVars"),
        ("PredTree", "runPredicateTree", "listPredicateVars"),
    ]:
        api = f"export type {node_t} = {{ readonly type: 'const'; readonly value: boolean }} | {{ readonly type: 'atom'; readonly name: string }} | {{ readonly type: 'not'; readonly expr: {node_t} }} | {{ readonly type: 'and'; readonly left: {node_t}; readonly right: {node_t} }} | {{ readonly type: 'or'; readonly left: {node_t}; readonly right: {node_t} }};\nexport function {eval_fn}(node: {node_t}, vals: Readonly<Record<string, boolean>>): boolean;\nexport function {vars_fn}(node: {node_t}): string[];"
        code = f"""
export type {node_t} =
  | {{ readonly type: "const"; readonly value: boolean }}
  | {{ readonly type: "atom"; readonly name: string }}
  | {{ readonly type: "not"; readonly expr: {node_t} }}
  | {{ readonly type: "and"; readonly left: {node_t}; readonly right: {node_t} }}
  | {{ readonly type: "or"; readonly left: {node_t}; readonly right: {node_t} }};

export function {eval_fn}(node: {node_t}, vals: Readonly<Record<string, boolean>>): boolean {{
  switch (node.type) {{
    case "const": return node.value;
    case "atom": return vals[node.name] ?? false;
    case "not": return !{eval_fn}(node.expr, vals);
    case "and": return {eval_fn}(node.left, vals) && {eval_fn}(node.right, vals);
    case "or": return {eval_fn}(node.left, vals) || {eval_fn}(node.right, vals);
  }}
}}

export function {vars_fn}(node: {node_t}): string[] {{
  const seen = new Set<string>();
  const walk = (cur: {node_t}): void => {{
    switch (cur.type) {{
      case "const": return;
      case "atom": seen.add(cur.name); return;
      case "not": walk(cur.expr); return;
      case "and":
      case "or":
        walk(cur.left);
        walk(cur.right);
        return;
    }}
  }};
  walk(node);
  return [...seen].sort();
}}
"""
        test = f"""
import {{ {eval_fn}, {vars_fn}, type {node_t} }} from "./solution.js";
const f: {node_t} = {{
  type: "and",
  left: {{ type: "or", left: {{ type: "atom", name: "b" }}, right: {{ type: "atom", name: "a" }} }},
  right: {{ type: "not", expr: {{ type: "atom", name: "c" }} }},
}};
assert({eval_fn}(f, {{ a: true, b: false, c: false }}));
assert(!{eval_fn}(f, {{ a: true, b: false, c: true }}));
assertEq({vars_fn}(f), ["a", "b", "c"]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement boolean AST evaluator `{eval_fn}` and sorted unique variable extractor `{vars_fn}`.", api, code, test, idx))
        idx += 1

    # Archetype 4: Let-binding scoped expression evaluator (4 variants)
    for node_t, fn_name in [
        ("ScopedExpr", "evalScopedExpr"),
        ("LetAst", "evaluateLetAst"),
        ("BindExpr", "runLetExpr"),
        ("MiniLangNode", "execMiniExpr"),
    ]:
        api = f"export type {node_t} = {{ readonly op: 'int'; readonly n: number }} | {{ readonly op: 'ref'; readonly name: string }} | {{ readonly op: 'add'; readonly l: {node_t}; readonly r: {node_t} }} | {{ readonly op: 'let'; readonly name: string; readonly value: {node_t}; readonly body: {node_t} }};\nexport function {fn_name}(expr: {node_t}, scope?: ReadonlyMap<string, number>): number;"
        code = f"""
export type {node_t} =
  | {{ readonly op: "int"; readonly n: number }}
  | {{ readonly op: "ref"; readonly name: string }}
  | {{ readonly op: "add"; readonly l: {node_t}; readonly r: {node_t} }}
  | {{ readonly op: "let"; readonly name: string; readonly value: {node_t}; readonly body: {node_t} }};

export function {fn_name}(expr: {node_t}, scope: ReadonlyMap<string, number> = new Map()): number {{
  switch (expr.op) {{
    case "int": return expr.n;
    case "ref": {{
      const v = scope.get(expr.name);
      if (v === undefined) throw new Error(`Unbound identifier: ${{expr.name}}`);
      return v;
    }}
    case "add":
      return {fn_name}(expr.l, scope) + {fn_name}(expr.r, scope);
    case "let": {{
      const val = {fn_name}(expr.value, scope);
      const next = new Map(scope);
      next.set(expr.name, val);
      return {fn_name}(expr.body, next);
    }}
  }}
}}
"""
        test = f"""
import {{ {fn_name}, type {node_t} }} from "./solution.js";
const prog: {node_t} = {{
  op: "let", name: "x", value: {{ op: "int", n: 5 }},
  body: {{
    op: "add",
    l: {{ op: "let", name: "x", value: {{ op: "int", n: 20 }}, body: {{ op: "ref", name: "x" }} }},
    r: {{ op: "ref", name: "x" }},
  }},
}};
assertEq({fn_name}(prog), 25);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement lexical-scoping `let`-expression evaluator `{fn_name}` preserving proper shadowing without mutating outer scopes.", api, code, test, idx))
        idx += 1

    # Archetype 5: String template AST renderer with fallback & transform nodes (4 variants)
    for node_t, fn_name in [
        ("TplNode", "renderTemplateAst"),
        ("TextPart", "evaluateTextAst"),
        ("FmtNode", "formatTemplateNodes"),
        ("MsgChunk", "renderMsgAst"),
    ]:
        api = f"export type {node_t} = {{ readonly kind: 'text'; readonly value: string }} | {{ readonly kind: 'var'; readonly key: string; readonly fallback?: string }} | {{ readonly kind: 'upper'; readonly inner: {node_t} }} | {{ readonly kind: 'join'; readonly sep: string; readonly items: readonly {node_t}[] }};\nexport function {fn_name}(node: {node_t}, vars: Readonly<Record<string, string>>): string;"
        code = f"""
export type {node_t} =
  | {{ readonly kind: "text"; readonly value: string }}
  | {{ readonly kind: "var"; readonly key: string; readonly fallback?: string }}
  | {{ readonly kind: "upper"; readonly inner: {node_t} }}
  | {{ readonly kind: "join"; readonly sep: string; readonly items: readonly {node_t}[] }};

export function {fn_name}(node: {node_t}, vars: Readonly<Record<string, string>>): string {{
  switch (node.kind) {{
    case "text": return node.value;
    case "var": return vars[node.key] ?? node.fallback ?? "";
    case "upper": return {fn_name}(node.inner, vars).toUpperCase();
    case "join": return node.items.map((it) => {fn_name}(it, vars)).join(node.sep);
  }}
}}
"""
        test = f"""
import {{ {fn_name}, type {node_t} }} from "./solution.js";
const tpl: {node_t} = {{
  kind: "join", sep: " ",
  items: [
    {{ kind: "text", value: "Hello" }},
    {{ kind: "upper", inner: {{ kind: "var", key: "user", fallback: "guest" }} }},
  ],
}};
assertEq({fn_name}(tpl, {{ user: "ada" }}), "Hello ADA");
assertEq({fn_name}(tpl, {{}}), "Hello GUEST");
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement recursive string template AST renderer `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 6: Stack-bytecode AST compiler (compiles Expr AST to instruction union & executes VM) (4 variants)
    for node_t, ins_t, comp_fn, run_fn in [
        ("StackAst", "VmOp", "compileAstToOps", "runStackVm"),
        ("ByteExpr", "StackInstr", "emitInstructions", "execStackOps"),
        ("CodeNode", "BytecodeOp", "compileToBytecode", "evalBytecode"),
        ("IrExpr", "MachineOp", "lowerExprToOps", "executeMachineOps"),
    ]:
        api = f"export type {node_t} = {{ readonly t: 'push'; readonly v: number }} | {{ readonly t: 'bin'; readonly op: '+' | '-' | '*'; readonly l: {node_t}; readonly r: {node_t} }};\nexport type {ins_t} = {{ readonly op: 'PUSH'; readonly value: number }} | {{ readonly op: 'ADD' }} | {{ readonly op: 'SUB' }} | {{ readonly op: 'MUL' }};\nexport function {comp_fn}(node: {node_t}): {ins_t}[];\nexport function {run_fn}(ops: readonly {ins_t}[]): number;"
        code = f"""
export type {node_t} =
  | {{ readonly t: "push"; readonly v: number }}
  | {{ readonly t: "bin"; readonly op: "+" | "-" | "*"; readonly l: {node_t}; readonly r: {node_t} }};

export type {ins_t} =
  | {{ readonly op: "PUSH"; readonly value: number }}
  | {{ readonly op: "ADD" }}
  | {{ readonly op: "SUB" }}
  | {{ readonly op: "MUL" }};

export function {comp_fn}(node: {node_t}): {ins_t}[] {{
  const out: {ins_t}[] = [];
  const emit = (cur: {node_t}): void => {{
    if (cur.t === "push") {{
      out.push({{ op: "PUSH", value: cur.v }});
      return;
    }}
    emit(cur.l);
    emit(cur.r);
    if (cur.op === "+") out.push({{ op: "ADD" }});
    else if (cur.op === "-") out.push({{ op: "SUB" }});
    else out.push({{ op: "MUL" }});
  }};
  emit(node);
  return out;
}}

export function {run_fn}(ops: readonly {ins_t}[]): number {{
  const stack: number[] = [];
  for (const ins of ops) {{
    switch (ins.op) {{
      case "PUSH":
        stack.push(ins.value);
        break;
      case "ADD":
      case "SUB":
      case "MUL": {{
        const b = stack.pop();
        const a = stack.pop();
        if (a === undefined || b === undefined) throw new Error("Stack underflow");
        stack.push(ins.op === "ADD" ? a + b : ins.op === "SUB" ? a - b : a * b);
        break;
      }}
    }}
  }}
  if (stack.length !== 1) throw new Error("Invalid stack depth");
  return stack[0] as number;
}}
"""
        test = f"""
import {{ {comp_fn}, {run_fn} }} from "./solution.js";
const ops = {comp_fn}({{ t: "bin", op: "*", l: {{ t: "bin", op: "-", l: {{ t: "push", v: 10 }}, r: {{ t: "push", v: 3 }} }}, r: {{ t: "push", v: 4 }} }});
assertEq({run_fn}(ops), 28);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement AST-to-stack-bytecode compiler `{comp_fn}` and VM executor `{run_fn}`.", api, code, test, idx))
        idx += 1

    return out


def _build_protocol_fsm() -> list[TsSpec]:
    fam = "union_protocol_fsm"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Handshake session FSM (idle -> syn_sent -> established -> closed) (4 variants)
    for st_t, ev_t, fn_name in [
        ("HandshakeState", "HandshakeEvent", "stepHandshake"),
        ("LinkPhase", "LinkSignal", "transitionLink"),
        ("SessionPhase", "SessionInput", "advanceSession"),
        ("SocketFsm", "SocketEvent", "reduceSocketFsm"),
    ]:
        api = f"export type {st_t} = {{ readonly phase: 'idle' }} | {{ readonly phase: 'connecting'; readonly attempt: number }} | {{ readonly phase: 'open'; readonly sessionId: string }} | {{ readonly phase: 'closed'; readonly reason: string }};\nexport type {ev_t} = {{ readonly type: 'connect' }} | {{ readonly type: 'ack'; readonly sessionId: string }} | {{ readonly type: 'timeout' }} | {{ readonly type: 'close'; readonly reason: string }};\nexport function {fn_name}(state: {st_t}, event: {ev_t}): {st_t};"
        code = f"""
export type {st_t} =
  | {{ readonly phase: "idle" }}
  | {{ readonly phase: "connecting"; readonly attempt: number }}
  | {{ readonly phase: "open"; readonly sessionId: string }}
  | {{ readonly phase: "closed"; readonly reason: string }};

export type {ev_t} =
  | {{ readonly type: "connect" }}
  | {{ readonly type: "ack"; readonly sessionId: string }}
  | {{ readonly type: "timeout" }}
  | {{ readonly type: "close"; readonly reason: string }};

export function {fn_name}(state: {st_t}, event: {ev_t}): {st_t} {{
  switch (state.phase) {{
    case "idle":
      if (event.type === "connect") return {{ phase: "connecting", attempt: 1 }};
      if (event.type === "close") return {{ phase: "closed", reason: event.reason }};
      return state;
    case "connecting":
      switch (event.type) {{
        case "ack": return {{ phase: "open", sessionId: event.sessionId }};
        case "timeout":
          return state.attempt >= 3
            ? {{ phase: "closed", reason: "max_retries" }}
            : {{ phase: "connecting", attempt: state.attempt + 1 }};
        case "close": return {{ phase: "closed", reason: event.reason }};
        case "connect": return state;
      }}
    case "open":
      if (event.type === "close") return {{ phase: "closed", reason: event.reason }};
      return state;
    case "closed":
      return state;
  }}
}}
"""
        test = f"""
import {{ {fn_name}, type {st_t} }} from "./solution.js";
let s: {st_t} = {{ phase: "idle" }};
s = {fn_name}(s, {{ type: "connect" }});
assertEq(s, {{ phase: "connecting", attempt: 1 }});
s = {fn_name}(s, {{ type: "timeout" }});
assertEq(s, {{ phase: "connecting", attempt: 2 }});
s = {fn_name}(s, {{ type: "ack", sessionId: "s-9" }});
assertEq(s, {{ phase: "open", sessionId: "s-9" }});
s = {fn_name}(s, {{ type: "close", reason: "done" }});
assertEq(s, {{ phase: "closed", reason: "done" }});
s = {fn_name}(s, {{ type: "connect" }});
assertEq(s, {{ phase: "closed", reason: "done" }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement pure exhaustive protocol FSM `{fn_name}` closing on 3rd connecting timeout and keeping `closed` terminal.", api, code, test, idx))
        idx += 1

    # Archetype 2: Chunked upload protocol FSM with checksum validation (4 variants)
    for st_t, ev_t, fn_name in [
        ("UploadState", "UploadEvent", "stepUploadFsm"),
        ("TransferFsm", "TransferEvent", "advanceTransfer"),
        ("StreamUploadSt", "ChunkEvent", "reduceUploadState"),
        ("BlobSyncState", "BlobEvent", "stepBlobUpload"),
    ]:
        api = f"export type {st_t} = {{ readonly status: 'init'; readonly totalBytes: number }} | {{ readonly status: 'receiving'; readonly totalBytes: number; readonly received: number }} | {{ readonly status: 'complete'; readonly etag: string }} | {{ readonly status: 'aborted'; readonly error: string }};\nexport type {ev_t} = {{ readonly type: 'chunk'; readonly bytes: number }} | {{ readonly type: 'finalize'; readonly etag: string }} | {{ readonly type: 'abort'; readonly error: string }};\nexport function {fn_name}(state: {st_t}, event: {ev_t}): {st_t};"
        code = f"""
export type {st_t} =
  | {{ readonly status: "init"; readonly totalBytes: number }}
  | {{ readonly status: "receiving"; readonly totalBytes: number; readonly received: number }}
  | {{ readonly status: "complete"; readonly etag: string }}
  | {{ readonly status: "aborted"; readonly error: string }};

export type {ev_t} =
  | {{ readonly type: "chunk"; readonly bytes: number }}
  | {{ readonly type: "finalize"; readonly etag: string }}
  | {{ readonly type: "abort"; readonly error: string }};

export function {fn_name}(state: {st_t}, event: {ev_t}): {st_t} {{
  if (state.status === "complete" || state.status === "aborted") return state;
  if (event.type === "abort") return {{ status: "aborted", error: event.error }};
  const receivedSoFar = state.status === "init" ? 0 : state.received;
  if (event.type === "chunk") {{
    if (event.bytes <= 0) return {{ status: "aborted", error: "non_positive_chunk" }};
    const next = receivedSoFar + event.bytes;
    if (next > state.totalBytes) return {{ status: "aborted", error: "overflow" }};
    return {{ status: "receiving", totalBytes: state.totalBytes, received: next }};
  }}
  if (receivedSoFar !== state.totalBytes) {{
    return {{ status: "aborted", error: "size_mismatch" }};
  }}
  return {{ status: "complete", etag: event.etag }};
}}
"""
        test = f"""
import {{ {fn_name}, type {st_t} }} from "./solution.js";
let s: {st_t} = {{ status: "init", totalBytes: 10 }};
s = {fn_name}(s, {{ type: "chunk", bytes: 4 }});
s = {fn_name}(s, {{ type: "chunk", bytes: 6 }});
s = {fn_name}(s, {{ type: "finalize", etag: "abc" }});
assertEq(s, {{ status: "complete", etag: "abc" }});
assertEq({fn_name}({{ status: "init", totalBytes: 10 }}, {{ type: "finalize", etag: "x" }}), {{ status: "aborted", error: "size_mismatch" }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement upload FSM `{fn_name}` validating chunk bounds, overflow, and exact byte count on finalize.", api, code, test, idx))
        idx += 1

    # Archetype 3: Auth token lifecycle FSM (anon -> active -> refreshing -> revoked) (4 variants)
    for st_t, ev_t, fn_name in [
        ("AuthState", "AuthEvent", "reduceAuthState"),
        ("TokenSession", "TokenAction", "stepTokenSession"),
        ("CredFsm", "CredEvent", "transitionCreds"),
        ("LoginLifecycle", "LoginEvent", "advanceLoginFsm"),
    ]:
        api = f"export type {st_t} = {{ readonly kind: 'anon' }} | {{ readonly kind: 'active'; readonly token: string; readonly exp: number }} | {{ readonly kind: 'refreshing'; readonly prevToken: string }} | {{ readonly kind: 'revoked' }};\nexport type {ev_t} = {{ readonly kind: 'login'; readonly token: string; readonly exp: number }} | {{ readonly kind: 'tick'; readonly now: number }} | {{ readonly kind: 'refreshed'; readonly token: string; readonly exp: number }} | {{ readonly kind: 'logout' }};\nexport function {fn_name}(state: {st_t}, event: {ev_t}): {st_t};"
        code = f"""
export type {st_t} =
  | {{ readonly kind: "anon" }}
  | {{ readonly kind: "active"; readonly token: string; readonly exp: number }}
  | {{ readonly kind: "refreshing"; readonly prevToken: string }}
  | {{ readonly kind: "revoked" }};

export type {ev_t} =
  | {{ readonly kind: "login"; readonly token: string; readonly exp: number }}
  | {{ readonly kind: "tick"; readonly now: number }}
  | {{ readonly kind: "refreshed"; readonly token: string; readonly exp: number }}
  | {{ readonly kind: "logout" }};

export function {fn_name}(state: {st_t}, event: {ev_t}): {st_t} {{
  if (event.kind === "logout") return {{ kind: "revoked" }};
  switch (state.kind) {{
    case "anon":
    case "revoked":
      return event.kind === "login"
        ? {{ kind: "active", token: event.token, exp: event.exp }}
        : state;
    case "active":
      if (event.kind === "tick" && event.now >= state.exp) {{
        return {{ kind: "refreshing", prevToken: state.token }};
      }}
      return state;
    case "refreshing":
      if (event.kind === "refreshed") {{
        return {{ kind: "active", token: event.token, exp: event.exp }};
      }}
      return state;
  }}
}}
"""
        test = f"""
import {{ {fn_name}, type {st_t} }} from "./solution.js";
let s: {st_t} = {{ kind: "anon" }};
s = {fn_name}(s, {{ kind: "login", token: "t1", exp: 100 }});
s = {fn_name}(s, {{ kind: "tick", now: 50 }});
assertEq(s.kind, "active");
s = {fn_name}(s, {{ kind: "tick", now: 100 }});
assertEq(s, {{ kind: "refreshing", prevToken: "t1" }});
s = {fn_name}(s, {{ kind: "refreshed", token: "t2", exp: 200 }});
assertEq(s, {{ kind: "active", token: "t2", exp: 200 }});
s = {fn_name}(s, {{ kind: "logout" }});
assertEq(s, {{ kind: "revoked" }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement auth token lifecycle FSM `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 4: Job worker FSM with side-effect commands (effect-returning reducer!) (4 variants)
    for st_t, ev_t, eff_t, fn_name in [
        ("JobFsmState", "JobFsmEvent", "JobEffect", "stepJobWithEffects"),
        ("TaskMachine", "TaskSignal", "WorkerEffect", "transitionTaskFsm"),
        ("RunState", "RunInput", "SideEffect", "reduceWorkerMachine"),
        ("QueueJobSt", "QueueJobEv", "DispatchEffect", "advanceJobMachine"),
    ]:
        api = f"export type {st_t} = {{ readonly state: 'queued'; readonly id: string }} | {{ readonly state: 'running'; readonly id: string; readonly attempt: number }} | {{ readonly state: 'done'; readonly id: string }} | {{ readonly state: 'dead'; readonly id: string }};\nexport type {ev_t} = {{ readonly type: 'start' }} | {{ readonly type: 'succeed' }} | {{ readonly type: 'fail'; readonly retryable: boolean }};\nexport type {eff_t} = {{ readonly effect: 'exec'; readonly id: string; readonly attempt: number }} | {{ readonly effect: 'notify_dlq'; readonly id: string }};\nexport function {fn_name}(s: {st_t}, e: {ev_t}, maxAttempts: number): {{ readonly state: {st_t}; readonly effects: {eff_t}[] }};"
        code = f"""
export type {st_t} =
  | {{ readonly state: "queued"; readonly id: string }}
  | {{ readonly state: "running"; readonly id: string; readonly attempt: number }}
  | {{ readonly state: "done"; readonly id: string }}
  | {{ readonly state: "dead"; readonly id: string }};

export type {ev_t} =
  | {{ readonly type: "start" }}
  | {{ readonly type: "succeed" }}
  | {{ readonly type: "fail"; readonly retryable: boolean }};

export type {eff_t} =
  | {{ readonly effect: "exec"; readonly id: string; readonly attempt: number }}
  | {{ readonly effect: "notify_dlq"; readonly id: string }};

export function {fn_name}(
  s: {st_t},
  e: {ev_t},
  maxAttempts: number,
): {{ readonly state: {st_t}; readonly effects: {eff_t}[] }} {{
  switch (s.state) {{
    case "queued":
      if (e.type === "start") {{
        return {{
          state: {{ state: "running", id: s.id, attempt: 1 }},
          effects: [{{ effect: "exec", id: s.id, attempt: 1 }}],
        }};
      }}
      return {{ state: s, effects: [] }};
    case "running":
      if (e.type === "succeed") return {{ state: {{ state: "done", id: s.id }}, effects: [] }};
      if (e.type === "fail") {{
        if (e.retryable && s.attempt < maxAttempts) {{
          const nextAttempt = s.attempt + 1;
          return {{
            state: {{ state: "running", id: s.id, attempt: nextAttempt }},
            effects: [{{ effect: "exec", id: s.id, attempt: nextAttempt }}],
          }};
        }}
        return {{
          state: {{ state: "dead", id: s.id }},
          effects: [{{ effect: "notify_dlq", id: s.id }}],
        }};
      }}
      return {{ state: s, effects: [] }};
    case "done":
    case "dead":
      return {{ state: s, effects: [] }};
  }}
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const r1 = {fn_name}({{ state: "queued", id: "j1" }}, {{ type: "start" }}, 2);
assertEq(r1, {{ state: {{ state: "running", id: "j1", attempt: 1 }}, effects: [{{ effect: "exec", id: "j1", attempt: 1 }}] }});
const r2 = {fn_name}(r1.state, {{ type: "fail", retryable: true }}, 2);
assertEq(r2, {{ state: {{ state: "running", id: "j1", attempt: 2 }}, effects: [{{ effect: "exec", id: "j1", attempt: 2 }}] }});
const r3 = {fn_name}(r2.state, {{ type: "fail", retryable: true }}, 2);
assertEq(r3, {{ state: {{ state: "dead", id: "j1" }}, effects: [{{ effect: "notify_dlq", id: "j1" }}] }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement effect-returning job FSM `{fn_name}` emitting typed `{eff_t}` commands.", api, code, test, idx))
        idx += 1

    # Archetype 5: Binary frame decoder state machine (header -> payload -> complete) (4 variants)
    for st_t, fn_name in [
        ("FrameParserState", "feedFrameBytes"),
        ("PacketFsm", "consumePacketBytes"),
        ("WireDecoderSt", "stepWireDecoder"),
        ("MsgFrameFsm", "decodeFrameChunk"),
    ]:
        api = f"export type {st_t} = {{ readonly mode: 'need_len' }} | {{ readonly mode: 'need_body'; readonly expected: number; readonly buf: number[] }} | {{ readonly mode: 'ready'; readonly payload: number[]; readonly leftover: number[] }} | {{ readonly mode: 'error'; readonly msg: string }};\nexport function {fn_name}(state: {st_t}, bytes: readonly number[]): {st_t};"
        code = f"""
export type {st_t} =
  | {{ readonly mode: "need_len" }}
  | {{ readonly mode: "need_body"; readonly expected: number; readonly buf: number[] }}
  | {{ readonly mode: "ready"; readonly payload: number[]; readonly leftover: number[] }}
  | {{ readonly mode: "error"; readonly msg: string }};

export function {fn_name}(state: {st_t}, bytes: readonly number[]): {st_t} {{
  if (state.mode === "ready" || state.mode === "error") return state;
  let offset = 0;
  let expected: number;
  let buf: number[];
  if (state.mode === "need_len") {{
    const len = bytes[0];
    if (len === undefined) return state;
    if (len < 0 || len > 255) return {{ mode: "error", msg: "invalid_length" }};
    offset = 1;
    expected = len;
    buf = [];
  }} else {{
    expected = state.expected;
    buf = [...state.buf];
  }}
  while (offset < bytes.length && buf.length < expected) {{
    buf.push(bytes[offset++] as number);
  }}
  if (buf.length === expected) {{
    return {{ mode: "ready", payload: buf, leftover: bytes.slice(offset) }};
  }}
  return {{ mode: "need_body", expected, buf }};
}}
"""
        test = f"""
import {{ {fn_name}, type {st_t} }} from "./solution.js";
let s: {st_t} = {{ mode: "need_len" }};
s = {fn_name}(s, [3, 10]);
assertEq(s, {{ mode: "need_body", expected: 3, buf: [10] }});
s = {fn_name}(s, [20, 30, 99]);
assertEq(s, {{ mode: "ready", payload: [10, 20, 30], leftover: [99] }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement length-prefixed frame decoder FSM `{fn_name}` returning parsed payload plus leftover bytes.", api, code, test, idx))
        idx += 1

    # Archetype 6: Door / elevator / lock safety FSM with explicit error rejection on illegal transitions (4 variants)
    for st_t, act_t, res_t, fn_name in [
        ("VaultState", "VaultCmd", "VaultStep", "stepVaultLock"),
        ("AirlockState", "AirlockCmd", "AirlockStep", "stepAirlock"),
        ("GateState", "GateCmd", "GateStep", "stepSafetyGate"),
        ("HatchState", "HatchCmd", "HatchStep", "stepHatchFsm"),
    ]:
        api = f"export type {st_t} = 'locked' | 'unlocked' | 'open';\nexport type {act_t} = 'unlock' | 'lock' | 'open' | 'close';\nexport type {res_t} = {{ readonly ok: true; readonly state: {st_t} }} | {{ readonly ok: false; readonly reason: string }};\nexport function {fn_name}(state: {st_t}, cmd: {act_t}): {res_t};"
        code = f"""
export type {st_t} = "locked" | "unlocked" | "open";
export type {act_t} = "unlock" | "lock" | "open" | "close";
export type {res_t} =
  | {{ readonly ok: true; readonly state: {st_t} }}
  | {{ readonly ok: false; readonly reason: string }};

export function {fn_name}(state: {st_t}, cmd: {act_t}): {res_t} {{
  switch (state) {{
    case "locked":
      if (cmd === "unlock") return {{ ok: true, state: "unlocked" }};
      return {{ ok: false, reason: `cannot ${{cmd}} while locked` }};
    case "unlocked":
      if (cmd === "lock") return {{ ok: true, state: "locked" }};
      if (cmd === "open") return {{ ok: true, state: "open" }};
      return {{ ok: false, reason: `cannot ${{cmd}} while unlocked` }};
    case "open":
      if (cmd === "close") return {{ ok: true, state: "unlocked" }};
      return {{ ok: false, reason: `cannot ${{cmd}} while open` }};
  }}
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}("locked", "open").ok, false);
assertEq({fn_name}("locked", "unlock"), {{ ok: true, state: "unlocked" }});
assertEq({fn_name}("unlocked", "open"), {{ ok: true, state: "open" }});
assertEq({fn_name}("open", "lock").ok, false);
assertEq({fn_name}("open", "close"), {{ ok: true, state: "unlocked" }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement safety-checked transition function `{fn_name}` rejecting illegal state transitions with descriptive error reasons.", api, code, test, idx))
        idx += 1

    return out


def _build_schema_validator() -> list[TsSpec]:
    fam = "union_schema_validator"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Recursive JSON Schema union validator with dotted error paths (4 variants)
    for sch_t, err_t, fn_name in [
        ("JsonSchemaNode", "SchemaIssue", "validateJsonSchema"),
        ("PayloadSchema", "ValidationErr", "checkPayloadSchema"),
        ("DataSchema", "FieldProblem", "validateDataNode"),
        ("ValueSchema", "SchemaFault", "verifyValueSchema"),
    ]:
        api = f"export type {sch_t} = {{ readonly type: 'string'; readonly minLen?: number }} | {{ readonly type: 'number'; readonly min?: number; readonly max?: number }} | {{ readonly type: 'boolean' }} | {{ readonly type: 'array'; readonly item: {sch_t} }} | {{ readonly type: 'object'; readonly props: Readonly<Record<string, {sch_t}>> }};\nexport interface {err_t} {{ readonly path: string; readonly message: string; }}\nexport function {fn_name}(schema: {sch_t}, value: unknown, path?: string): {err_t}[];"
        code = f"""
export type {sch_t} =
  | {{ readonly type: "string"; readonly minLen?: number }}
  | {{ readonly type: "number"; readonly min?: number; readonly max?: number }}
  | {{ readonly type: "boolean" }}
  | {{ readonly type: "array"; readonly item: {sch_t} }}
  | {{ readonly type: "object"; readonly props: Readonly<Record<string, {sch_t}>> }};

export interface {err_t} {{
  readonly path: string;
  readonly message: string;
}}

export function {fn_name}(schema: {sch_t}, value: unknown, path = "$"): {err_t}[] {{
  switch (schema.type) {{
    case "string":
      if (typeof value !== "string") return [{{ path, message: "expected string" }}];
      if (schema.minLen !== undefined && value.length < schema.minLen) {{
        return [{{ path, message: `minLen ${{schema.minLen}}` }}];
      }}
      return [];
    case "number":
      if (typeof value !== "number" || !Number.isFinite(value)) return [{{ path, message: "expected finite number" }}];
      if (schema.min !== undefined && value < schema.min) return [{{ path, message: `min ${{schema.min}}` }}];
      if (schema.max !== undefined && value > schema.max) return [{{ path, message: `max ${{schema.max}}` }}];
      return [];
    case "boolean":
      return typeof value === "boolean" ? [] : [{{ path, message: "expected boolean" }}];
    case "array": {{
      if (!Array.isArray(value)) return [{{ path, message: "expected array" }}];
      const issues: {err_t}[] = [];
      for (let i = 0; i < value.length; i++) {{
        issues.push(...{fn_name}(schema.item, value[i], `${{path}}[${{i}}]`));
      }}
      return issues;
    }}
    case "object": {{
      if (value === null || typeof value !== "object" || Array.isArray(value)) {{
        return [{{ path, message: "expected object" }}];
      }}
      const rec = value as Record<string, unknown>;
      const issues: {err_t}[] = [];
      for (const [k, sub] of Object.entries(schema.props)) {{
        issues.push(...{fn_name}(sub, rec[k], `${{path}}.${{k}}`));
      }}
      return issues;
    }}
  }}
}}
"""
        test = f"""
import {{ {fn_name}, type {sch_t} }} from "./solution.js";
const sch: {sch_t} = {{
  type: "object",
  props: {{
    name: {{ type: "string", minLen: 2 }},
    scores: {{ type: "array", item: {{ type: "number", min: 0, max: 100 }} }},
  }},
}};
assertEq({fn_name}(sch, {{ name: "Ada", scores: [10, 95] }}), []);
const errs = {fn_name}(sch, {{ name: "A", scores: [50, 120] }});
assertEq(errs.map((e) => e.path), ["$.name", "$.scores[1]"]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement recursive schema validator `{fn_name}` producing exact `$`-rooted paths for every violation.", api, code, test, idx))
        idx += 1

    # Archetype 2: Literal / enum / union / nullable schema validator (4 variants)
    for sch_t, fn_name in [
        ("UnionSchema", "matchesUnionSchema"),
        ("TagRuleSchema", "checkUnionRule"),
        ("AltSchema", "validateAltSchema"),
        ("ChoiceSchema", "verifyChoiceSchema"),
    ]:
        api = f"export type {sch_t} = {{ readonly kind: 'literal'; readonly value: string | number | boolean }} | {{ readonly kind: 'nullable'; readonly inner: {sch_t} }} | {{ readonly kind: 'oneOf'; readonly options: readonly {sch_t}[] }} | {{ readonly kind: 'tuple'; readonly items: readonly {sch_t}[] }};\nexport function {fn_name}(schema: {sch_t}, value: unknown): boolean;"
        code = f"""
export type {sch_t} =
  | {{ readonly kind: "literal"; readonly value: string | number | boolean }}
  | {{ readonly kind: "nullable"; readonly inner: {sch_t} }}
  | {{ readonly kind: "oneOf"; readonly options: readonly {sch_t}[] }}
  | {{ readonly kind: "tuple"; readonly items: readonly {sch_t}[] }};

export function {fn_name}(schema: {sch_t}, value: unknown): boolean {{
  switch (schema.kind) {{
    case "literal":
      return Object.is(value, schema.value);
    case "nullable":
      return value === null || {fn_name}(schema.inner, value);
    case "oneOf":
      return schema.options.some((opt) => {fn_name}(opt, value));
    case "tuple":
      if (!Array.isArray(value) || value.length !== schema.items.length) return false;
      return schema.items.every((sub, i) => {fn_name}(sub, value[i]));
  }}
}}
"""
        test = f"""
import {{ {fn_name}, type {sch_t} }} from "./solution.js";
const s: {sch_t} = {{
  kind: "tuple",
  items: [
    {{ kind: "oneOf", options: [{{ kind: "literal", value: "ok" }}, {{ kind: "literal", value: "err" }}] }},
    {{ kind: "nullable", inner: {{ kind: "literal", value: 200 }} }},
  ],
}};
assert({fn_name}(s, ["ok", 200]));
assert({fn_name}(s, ["err", null]));
assert(!{fn_name}(s, ["bad", 200]));
assert(!{fn_name}(s, ["ok"]));
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}` checking literal, nullable, oneOf, and fixed-length tuple schemas.", api, code, test, idx))
        idx += 1

    # Archetype 3: Strict-extra-keys object schema with optional fields (4 variants)
    for f_t, fn_name in [
        ("FieldSpec", "validateStrictObject"),
        ("PropRule", "checkStrictRecord"),
        ("KeyDef", "verifyExactObject"),
        ("AttrSpec", "auditObjectShape"),
    ]:
        api = f"export interface {f_t} {{ readonly type: 'string' | 'number' | 'boolean'; readonly optional?: boolean; }}\nexport function {fn_name}(spec: Readonly<Record<string, {f_t}>>, input: unknown, allowExtra?: boolean): {{ readonly valid: boolean; readonly errors: string[] }};"
        code = f"""
export interface {f_t} {{
  readonly type: "string" | "number" | "boolean";
  readonly optional?: boolean;
}}

export function {fn_name}(
  spec: Readonly<Record<string, {f_t}>>,
  input: unknown,
  allowExtra = false,
): {{ readonly valid: boolean; readonly errors: string[] }} {{
  if (input === null || typeof input !== "object" || Array.isArray(input)) {{
    return {{ valid: false, errors: ["input must be an object"] }};
  }}
  const rec = input as Record<string, unknown>;
  const errors: string[] = [];
  for (const [key, rule] of Object.entries(spec)) {{
    const present = Object.hasOwn(rec, key) && rec[key] !== undefined;
    if (!present) {{
      if (!rule.optional) errors.push(`missing:${{key}}`);
      continue;
    }}
    if (typeof rec[key] !== rule.type) {{
      errors.push(`type:${{key}}`);
    }}
  }}
  if (!allowExtra) {{
    for (const key of Object.keys(rec)) {{
      if (!Object.hasOwn(spec, key)) errors.push(`extra:${{key}}`);
    }}
  }}
  return {{ valid: errors.length === 0, errors }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const spec = {{ id: {{ type: "number" as const }}, note: {{ type: "string" as const, optional: true }} }};
assertEq({fn_name}(spec, {{ id: 1 }}), {{ valid: true, errors: [] }});
assertEq({fn_name}(spec, {{ id: 1, extra: true }}), {{ valid: false, errors: ["extra:extra"] }});
assertEq({fn_name}(spec, {{ id: 1, extra: true }}, true), {{ valid: true, errors: [] }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}` checking required/optional fields, primitive types, and unknown extra keys.", api, code, test, idx))
        idx += 1

    # Archetype 4: Schema default-filler & normalizer (4 variants)
    for d_t, fn_name in [
        ("DefaultFieldRule", "hydrateWithSchema"),
        ("CoerceFieldSpec", "normalizeRecordSchema"),
        ("HydrateSpec", "applySchemaDefaults"),
        ("FieldDefaultDef", "coerceAndFill"),
    ]:
        api = f"export type {d_t} = {{ readonly type: 'string'; readonly default: string; readonly trim?: boolean }} | {{ readonly type: 'number'; readonly default: number }} | {{ readonly type: 'boolean'; readonly default: boolean }};\nexport function {fn_name}(schema: Readonly<Record<string, {d_t}>>, raw: Readonly<Record<string, unknown>>): Record<string, string | number | boolean>;"
        code = f"""
export type {d_t} =
  | {{ readonly type: "string"; readonly default: string; readonly trim?: boolean }}
  | {{ readonly type: "number"; readonly default: number }}
  | {{ readonly type: "boolean"; readonly default: boolean }};

export function {fn_name}(
  schema: Readonly<Record<string, {d_t}>>,
  raw: Readonly<Record<string, unknown>>,
): Record<string, string | number | boolean> {{
  const out: Record<string, string | number | boolean> = {{}};
  for (const [key, rule] of Object.entries(schema)) {{
    const val = raw[key];
    switch (rule.type) {{
      case "string":
        if (typeof val === "string") out[key] = rule.trim ? val.trim() : val;
        else out[key] = rule.default;
        break;
      case "number":
        if (typeof val === "number" && Number.isFinite(val)) out[key] = val;
        else if (typeof val === "string" && val.trim() !== "" && Number.isFinite(Number(val))) out[key] = Number(val);
        else out[key] = rule.default;
        break;
      case "boolean":
        if (typeof val === "boolean") out[key] = val;
        else if (val === "true") out[key] = true;
        else if (val === "false") out[key] = false;
        else out[key] = rule.default;
        break;
    }}
  }}
  return out;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const out = {fn_name}(
  {{ host: {{ type: "string", default: "localhost", trim: true }}, port: {{ type: "number", default: 80 }}, tls: {{ type: "boolean", default: false }} }},
  {{ host: "  api  ", port: "443", tls: "true" }},
);
assertEq(out, {{ host: "api", port: 443, tls: true }});
assertEq({fn_name}({{ port: {{ type: "number", default: 80 }} }}, {{ port: "bad" }}), {{ port: 80 }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement schema coercer & default-filler `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 5: Discriminated-object validator (dispatches schema by tag field) (4 variants)
    for t_name, fn_name in [
        ("TaggedObjectRule", "validateTaggedUnion"),
        ("VariantSchemaMap", "verifyDiscriminatedObj"),
        ("PolymorphicRule", "checkTaggedPayload"),
        ("DiscrimSchema", "validateByTagField"),
    ]:
        api = f"export type {t_name} = Readonly<Record<string, Readonly<Record<string, 'string' | 'number' | 'boolean'>>>>;\nexport function {fn_name}(tagField: string, variants: {t_name}, input: unknown): {{ readonly ok: true; readonly tag: string }} | {{ readonly ok: false; readonly error: string }};"
        code = f"""
export type {t_name} = Readonly<
  Record<string, Readonly<Record<string, "string" | "number" | "boolean">>>
>;

export function {fn_name}(
  tagField: string,
  variants: {t_name},
  input: unknown,
): {{ readonly ok: true; readonly tag: string }} | {{ readonly ok: false; readonly error: string }} {{
  if (input === null || typeof input !== "object" || Array.isArray(input)) {{
    return {{ ok: false, error: "not_an_object" }};
  }}
  const rec = input as Record<string, unknown>;
  const tagVal = rec[tagField];
  if (typeof tagVal !== "string") {{
    return {{ ok: false, error: `missing_tag:${{tagField}}` }};
  }}
  const shape = variants[tagVal];
  if (!shape) {{
    return {{ ok: false, error: `unknown_variant:${{tagVal}}` }};
  }}
  for (const [k, expectedType] of Object.entries(shape)) {{
    if (typeof rec[k] !== expectedType) {{
      return {{ ok: false, error: `invalid_field:${{k}}` }};
    }}
  }}
  return {{ ok: true, tag: tagVal }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const variants = {{ email: {{ to: "string" as const }}, sms: {{ code: "number" as const }} }};
assertEq({fn_name}("kind", variants, {{ kind: "email", to: "a@b.c" }}), {{ ok: true, tag: "email" }});
assertEq({fn_name}("kind", variants, {{ kind: "sms", code: "bad" }}), {{ ok: false, error: "invalid_field:code" }});
assertEq({fn_name}("kind", variants, {{ kind: "push" }}), {{ ok: false, error: "unknown_variant:push" }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement discriminated-object runtime validator `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 6: Schema compatibility checker (is schema A a subtype of schema B?) (4 variants)
    for t_name, fn_name in [
        ("SimpleTypeNode", "isSchemaAssignable"),
        ("TypeDescriptor", "isSubtypeSchema"),
        ("ContractType", "checkSchemaCompat"),
        ("WireTypeNode", "isWireCompatible"),
    ]:
        api = f"export type {t_name} = {{ readonly k: 'never' }} | {{ readonly k: 'unknown' }} | {{ readonly k: 'prim'; readonly name: 'string' | 'number' | 'boolean' }} | {{ readonly k: 'lit'; readonly value: string | number | boolean }} | {{ readonly k: 'union'; readonly members: readonly {t_name}[] }};\nexport function {fn_name}(sub: {t_name}, sup: {t_name}): boolean;"
        code = f"""
export type {t_name} =
  | {{ readonly k: "never" }}
  | {{ readonly k: "unknown" }}
  | {{ readonly k: "prim"; readonly name: "string" | "number" | "boolean" }}
  | {{ readonly k: "lit"; readonly value: string | number | boolean }}
  | {{ readonly k: "union"; readonly members: readonly {t_name}[] }};

export function {fn_name}(sub: {t_name}, sup: {t_name}): boolean {{
  if (sub.k === "never" || sup.k === "unknown") return true;
  if (sub.k === "union") return sub.members.every((m) => {fn_name}(m, sup));
  if (sup.k === "union") return sup.members.some((m) => {fn_name}(sub, m));
  if (sub.k === "lit" && sup.k === "lit") return Object.is(sub.value, sup.value);
  if (sub.k === "lit" && sup.k === "prim") return typeof sub.value === sup.name;
  if (sub.k === "prim" && sup.k === "prim") return sub.name === sup.name;
  return false;
}}
"""
        test = f"""
import {{ {fn_name}, type {t_name} }} from "./solution.js";
const litA: {t_name} = {{ k: "lit", value: "a" }};
const strT: {t_name} = {{ k: "prim", name: "string" }};
const numT: {t_name} = {{ k: "prim", name: "number" }};
const strOrNum: {t_name} = {{ k: "union", members: [strT, numT] }};
assert({fn_name}(litA, strT));
assert({fn_name}(litA, strOrNum));
assert(!{fn_name}(strOrNum, strT));
assert({fn_name}({{ k: "never" }}, numT));
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement structural subtype checker `{fn_name}` over `{t_name}`.", api, code, test, idx))
        idx += 1

    return out


def _build_order_workflow() -> list[TsSpec]:
    fam = "union_order_workflow"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: E-commerce checkout lifecycle reducer (4 variants)
    for st_t, ev_t, fn_name in [
        ("CheckoutStatus", "CheckoutEvent", "applyCheckoutEvent"),
        ("FulfillmentSt", "FulfillmentEv", "reduceFulfillment"),
        ("PurchaseState", "PurchaseAction", "stepPurchaseState"),
        ("CartOrderState", "CartOrderEvent", "transitionCartOrder"),
    ]:
        api = f"export type {st_t} = {{ readonly status: 'draft'; readonly totalCents: number }} | {{ readonly status: 'paid'; readonly totalCents: number; readonly paidAt: number }} | {{ readonly status: 'shipped'; readonly totalCents: number; readonly tracking: string }} | {{ readonly status: 'refunded'; readonly refundedCents: number }};\nexport type {ev_t} = {{ readonly type: 'pay'; readonly at: number }} | {{ readonly type: 'ship'; readonly tracking: string }} | {{ readonly type: 'refund'; readonly cents: number }};\nexport function {fn_name}(state: {st_t}, event: {ev_t}): {{ readonly ok: true; readonly state: {st_t} }} | {{ readonly ok: false; readonly error: string }};"
        code = f"""
export type {st_t} =
  | {{ readonly status: "draft"; readonly totalCents: number }}
  | {{ readonly status: "paid"; readonly totalCents: number; readonly paidAt: number }}
  | {{ readonly status: "shipped"; readonly totalCents: number; readonly tracking: string }}
  | {{ readonly status: "refunded"; readonly refundedCents: number }};

export type {ev_t} =
  | {{ readonly type: "pay"; readonly at: number }}
  | {{ readonly type: "ship"; readonly tracking: string }}
  | {{ readonly type: "refund"; readonly cents: number }};

export function {fn_name}(
  state: {st_t},
  event: {ev_t},
): {{ readonly ok: true; readonly state: {st_t} }} | {{ readonly ok: false; readonly error: string }} {{
  switch (state.status) {{
    case "draft":
      if (event.type === "pay") {{
        return {{ ok: true, state: {{ status: "paid", totalCents: state.totalCents, paidAt: event.at }} }};
      }}
      return {{ ok: false, error: `cannot ${{event.type}} draft` }};
    case "paid":
      if (event.type === "ship") {{
        return {{ ok: true, state: {{ status: "shipped", totalCents: state.totalCents, tracking: event.tracking }} }};
      }}
      if (event.type === "refund") {{
        if (event.cents <= 0 || event.cents > state.totalCents) return {{ ok: false, error: "invalid_refund_amount" }};
        return {{ ok: true, state: {{ status: "refunded", refundedCents: event.cents }} }};
      }}
      return {{ ok: false, error: "already_paid" }};
    case "shipped":
      if (event.type === "refund") {{
        if (event.cents <= 0 || event.cents > state.totalCents) return {{ ok: false, error: "invalid_refund_amount" }};
        return {{ ok: true, state: {{ status: "refunded", refundedCents: event.cents }} }};
      }}
      return {{ ok: false, error: `cannot ${{event.type}} shipped` }};
    case "refunded":
      return {{ ok: false, error: "order_already_refunded" }};
  }}
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const s1 = {fn_name}({{ status: "draft", totalCents: 500 }}, {{ type: "pay", at: 10 }});
assert(s1.ok);
const s2 = {fn_name}(s1.state, {{ type: "ship", tracking: "TRK-1" }});
assert(s2.ok && s2.state.status === "shipped");
const badRef = {fn_name}(s2.state, {{ type: "refund", cents: 999 }});
assert(!badRef.ok);
const okRef = {fn_name}(s2.state, {{ type: "refund", cents: 500 }});
assertEq(okRef, {{ ok: true, state: {{ status: "refunded", refundedCents: 500 }} }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement strict order workflow transitioner `{fn_name}` enforcing valid status transitions and refund bounds.", api, code, test, idx))
        idx += 1

    # Archetype 2: Payment settlement & chargeback ledger reducer (4 variants)
    for tx_t, sum_t, fn_name in [
        ("SettlementTx", "BalanceReport", "summarizeSettlements"),
        ("MerchantEvent", "PayoutLedger", "reduceMerchantLedger"),
        ("ChargeEvent", "AccountSummary", "computeChargeSummary"),
        ("PayoutEntry", "SettlementTotals", "tallyPayoutEntries"),
    ]:
        api = f"export type {tx_t} = {{ readonly kind: 'capture'; readonly cents: number }} | {{ readonly kind: 'fee'; readonly cents: number }} | {{ readonly kind: 'refund'; readonly cents: number }} | {{ readonly kind: 'dispute'; readonly cents: number; readonly won: boolean }};\nexport interface {sum_t} {{ readonly gross: number; readonly fees: number; readonly refunds: number; readonly net: number; }}\nexport function {fn_name}(events: readonly {tx_t}[]): {sum_t};"
        code = f"""
export type {tx_t} =
  | {{ readonly kind: "capture"; readonly cents: number }}
  | {{ readonly kind: "fee"; readonly cents: number }}
  | {{ readonly kind: "refund"; readonly cents: number }}
  | {{ readonly kind: "dispute"; readonly cents: number; readonly won: boolean }};

export interface {sum_t} {{
  readonly gross: number;
  readonly fees: number;
  readonly refunds: number;
  readonly net: number;
}}

export function {fn_name}(events: readonly {tx_t}[]): {sum_t} {{
  let gross = 0;
  let fees = 0;
  let refunds = 0;
  let lostDisputes = 0;
  for (const ev of events) {{
    switch (ev.kind) {{
      case "capture": gross += ev.cents; break;
      case "fee": fees += ev.cents; break;
      case "refund": refunds += ev.cents; break;
      case "dispute": if (!ev.won) lostDisputes += ev.cents; break;
    }}
  }}
  return {{ gross, fees, refunds, net: gross - fees - refunds - lostDisputes }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const r = {fn_name}([
  {{ kind: "capture", cents: 1000 }},
  {{ kind: "fee", cents: 30 }},
  {{ kind: "refund", cents: 200 }},
  {{ kind: "dispute", cents: 100, won: true }},
  {{ kind: "dispute", cents: 50, won: false }},
]);
assertEq(r, {{ gross: 1000, fees: 30, refunds: 200, net: 720 }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}` reducing payment events into gross, fees, refunds, and net cents (deducting lost disputes).", api, code, test, idx))
        idx += 1

    # Archetype 3: Inventory reservation state reducer (4 variants)
    for ev_t, st_t, fn_name in [
        ("StockEvent", "StockSnapshot", "reduceInventory"),
        ("WarehouseOp", "SkuBalance", "applyStockEvents"),
        ("ReserveAction", "InventoryState", "stepStockBalance"),
        ("SupplyEvent", "StockSummary", "computeStockState"),
    ]:
        api = f"export type {ev_t} = {{ readonly op: 'restock'; readonly qty: number }} | {{ readonly op: 'reserve'; readonly id: string; readonly qty: number }} | {{ readonly op: 'commit'; readonly id: string }} | {{ readonly op: 'release'; readonly id: string }};\nexport interface {st_t} {{ readonly available: number; readonly reserved: number; }}\nexport function {fn_name}(initial: number, events: readonly {ev_t}[]): {st_t};"
        code = f"""
export type {ev_t} =
  | {{ readonly op: "restock"; readonly qty: number }}
  | {{ readonly op: "reserve"; readonly id: string; readonly qty: number }}
  | {{ readonly op: "commit"; readonly id: string }}
  | {{ readonly op: "release"; readonly id: string }};

export interface {st_t} {{
  readonly available: number;
  readonly reserved: number;
}}

export function {fn_name}(initial: number, events: readonly {ev_t}[]): {st_t} {{
  let available = initial;
  const holds = new Map<string, number>();
  for (const ev of events) {{
    switch (ev.op) {{
      case "restock":
        available += ev.qty;
        break;
      case "reserve":
        if (!holds.has(ev.id) && ev.qty > 0 && ev.qty <= available) {{
          available -= ev.qty;
          holds.set(ev.id, ev.qty);
        }}
        break;
      case "commit":
        holds.delete(ev.id);
        break;
      case "release": {{
        const qty = holds.get(ev.id);
        if (qty !== undefined) {{
          holds.delete(ev.id);
          available += qty;
        }}
        break;
      }}
    }}
  }}
  let reserved = 0;
  for (const q of holds.values()) reserved += q;
  return {{ available, reserved }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const st = {fn_name}(10, [
  {{ op: "reserve", id: "r1", qty: 4 }},
  {{ op: "reserve", id: "r2", qty: 7 }},
  {{ op: "restock", qty: 5 }},
  {{ op: "reserve", id: "r2", qty: 7 }},
  {{ op: "commit", id: "r1" }},
  {{ op: "release", id: "r2" }},
]);
assertEq(st, {{ available: 11, reserved: 0 }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{fn_name}` managing stock reservations, commits, releases, and restocks without overselling.", api, code, test, idx))
        idx += 1

    # Archetype 4: Subscription billing state machine (trial -> active -> past_due -> canceled) (4 variants)
    for st_t, ev_t, fn_name in [
        ("SubStatus", "SubEvent", "reduceSubscription"),
        ("PlanState", "BillingSignal", "stepPlanBilling"),
        ("MembershipSt", "MemberEvent", "transitionMembership"),
        ("RecurState", "RecurEvent", "advanceSubscription"),
    ]:
        api = f"export type {st_t} = {{ readonly status: 'trial'; readonly daysLeft: number }} | {{ readonly status: 'active'; readonly plan: string }} | {{ readonly status: 'past_due'; readonly plan: string; readonly failedCount: number }} | {{ readonly status: 'canceled' }};\nexport type {ev_t} = {{ readonly type: 'convert'; readonly plan: string }} | {{ readonly type: 'charge_ok' }} | {{ readonly type: 'charge_fail' }} | {{ readonly type: 'cancel' }};\nexport function {fn_name}(state: {st_t}, ev: {ev_t}): {st_t};"
        code = f"""
export type {st_t} =
  | {{ readonly status: "trial"; readonly daysLeft: number }}
  | {{ readonly status: "active"; readonly plan: string }}
  | {{ readonly status: "past_due"; readonly plan: string; readonly failedCount: number }}
  | {{ readonly status: "canceled" }};

export type {ev_t} =
  | {{ readonly type: "convert"; readonly plan: string }}
  | {{ readonly type: "charge_ok" }}
  | {{ readonly type: "charge_fail" }}
  | {{ readonly type: "cancel" }};

export function {fn_name}(state: {st_t}, ev: {ev_t}): {st_t} {{
  if (state.status === "canceled") return state;
  if (ev.type === "cancel") return {{ status: "canceled" }};
  switch (state.status) {{
    case "trial":
      return ev.type === "convert" ? {{ status: "active", plan: ev.plan }} : state;
    case "active":
      if (ev.type === "charge_fail") return {{ status: "past_due", plan: state.plan, failedCount: 1 }};
      if (ev.type === "convert") return {{ status: "active", plan: ev.plan }};
      return state;
    case "past_due":
      if (ev.type === "charge_ok") return {{ status: "active", plan: state.plan }};
      if (ev.type === "charge_fail") {{
        return state.failedCount + 1 >= 3
          ? {{ status: "canceled" }}
          : {{ status: "past_due", plan: state.plan, failedCount: state.failedCount + 1 }};
      }}
      return state;
  }}
}}
"""
        test = f"""
import {{ {fn_name}, type {st_t} }} from "./solution.js";
let s: {st_t} = {{ status: "trial", daysLeft: 14 }};
s = {fn_name}(s, {{ type: "convert", plan: "pro" }});
s = {fn_name}(s, {{ type: "charge_fail" }});
assertEq(s, {{ status: "past_due", plan: "pro", failedCount: 1 }});
s = {fn_name}(s, {{ type: "charge_fail" }});
s = {fn_name}(s, {{ type: "charge_fail" }});
assertEq(s, {{ status: "canceled" }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement subscription billing FSM `{fn_name}` canceling automatically on 3rd consecutive charge failure.", api, code, test, idx))
        idx += 1

    # Archetype 5: Discount / pricing rule union calculator (4 variants)
    for rule_t, fn_name in [
        ("DiscountRule", "applyDiscounts"),
        ("PromoPolicy", "computeDiscountedCents"),
        ("PricingRule", "evaluatePromos"),
        ("CouponAction", "calculateFinalCents"),
    ]:
        api = f"export type {rule_t} = {{ readonly kind: 'flat'; readonly cents: number }} | {{ readonly kind: 'percent'; readonly pct: number }} | {{ readonly kind: 'threshold'; readonly minCents: number; readonly offCents: number }} | {{ readonly kind: 'cap'; readonly maxCents: number }};\nexport function {fn_name}(subtotalCents: number, rules: readonly {rule_t}[]): number;"
        code = f"""
export type {rule_t} =
  | {{ readonly kind: "flat"; readonly cents: number }}
  | {{ readonly kind: "percent"; readonly pct: number }}
  | {{ readonly kind: "threshold"; readonly minCents: number; readonly offCents: number }}
  | {{ readonly kind: "cap"; readonly maxCents: number }};

export function {fn_name}(subtotalCents: number, rules: readonly {rule_t}[]): number {{
  let cur = Math.max(0, subtotalCents);
  for (const r of rules) {{
    switch (r.kind) {{
      case "flat":
        cur = Math.max(0, cur - r.cents);
        break;
      case "percent":
        cur = Math.max(0, Math.round((cur * (100 - r.pct)) / 100));
        break;
      case "threshold":
        if (cur >= r.minCents) cur = Math.max(0, cur - r.offCents);
        break;
      case "cap":
        cur = Math.min(cur, Math.max(0, r.maxCents));
        break;
    }}
  }}
  return cur;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const price = {fn_name}(2000, [
  {{ kind: "threshold", minCents: 1500, offCents: 300 }},
  {{ kind: "percent", pct: 10 }},
  {{ kind: "flat", cents: 30 }},
  {{ kind: "cap", maxCents: 1400 }},
]);
assertEq(price, 1400);
assertEq({fn_name}(500, [{{ kind: "flat", cents: 900 }}]), 0);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement sequential pricing rule evaluator `{fn_name}` with zero-flooring and exact cent rounding.", api, code, test, idx))
        idx += 1

    # Archetype 6: Split-payment tender allocator (4 variants)
    for t_t, res_t, fn_name in [
        ("TenderSource", "SplitChargePlan", "allocateTenders"),
        ("PaymentMethod", "TenderAllocation", "planSplitPayment"),
        ("FundingSource", "ChargeBreakdown", "splitOrderCharge"),
        ("PayInstrument", "TenderResult", "distributeCharge"),
    ]:
        api = f"export type {t_t} = {{ readonly kind: 'gift_card'; readonly id: string; readonly balance: number }} | {{ readonly kind: 'credit'; readonly id: string; readonly limit: number }} | {{ readonly kind: 'points'; readonly id: string; readonly points: number; readonly centsPerPoint: number }};\nexport interface {res_t} {{ readonly charges: Array<{{ readonly id: string; readonly cents: number }}>; readonly remaining: number; }}\nexport function {fn_name}(amountCents: number, sources: readonly {t_t}[]): {res_t};"
        code = f"""
export type {t_t} =
  | {{ readonly kind: "gift_card"; readonly id: string; readonly balance: number }}
  | {{ readonly kind: "credit"; readonly id: string; readonly limit: number }}
  | {{ readonly kind: "points"; readonly id: string; readonly points: number; readonly centsPerPoint: number }};

export interface {res_t} {{
  readonly charges: Array<{{ readonly id: string; readonly cents: number }}>;
  readonly remaining: number;
}}

export function {fn_name}(amountCents: number, sources: readonly {t_t}[]): {res_t} {{
  let remaining = Math.max(0, amountCents);
  const charges: Array<{{ readonly id: string; readonly cents: number }}> = [];
  for (const src of sources) {{
    if (remaining === 0) break;
    let avail: number;
    switch (src.kind) {{
      case "gift_card": avail = Math.max(0, src.balance); break;
      case "credit": avail = Math.max(0, src.limit); break;
      case "points": avail = Math.max(0, src.points * src.centsPerPoint); break;
    }}
    const take = Math.min(remaining, avail);
    if (take > 0) {{
      charges.push({{ id: src.id, cents: take }});
      remaining -= take;
    }}
  }}
  return {{ charges, remaining }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const plan = {fn_name}(1000, [
  {{ kind: "points", id: "pts", points: 30, centsPerPoint: 10 }},
  {{ kind: "gift_card", id: "gc1", balance: 400 }},
  {{ kind: "credit", id: "cc1", limit: 500 }},
]);
assertEq(plan, {{ charges: [{{ id: "pts", cents: 300 }}, {{ id: "gc1", cents: 400 }}, {{ id: "cc1", cents: 300 }}], remaining: 0 }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement split-tender allocator `{fn_name}` across gift cards, points, and credit instruments.", api, code, test, idx))
        idx += 1

    return out


def _build_command_cqrs() -> list[TsSpec]:
    fam = "union_command_cqrs"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Shopping cart event-sourced aggregate (4 variants)
    for ev_t, st_t, fn_name in [
        ("CartEvent", "CartProjection", "projectCartEvents"),
        ("BasketEvent", "BasketState", "replayBasketLog"),
        ("BagDomainEv", "BagSnapshot", "foldBagEvents"),
        ("CartLogEntry", "CartView", "rebuildCartState"),
    ]:
        api = f"export type {ev_t} = {{ readonly type: 'add'; readonly sku: string; readonly qty: number; readonly unitCents: number }} | {{ readonly type: 'remove'; readonly sku: string; readonly qty: number }} | {{ readonly type: 'clear' }};\nexport interface {st_t} {{ readonly items: Record<string, {{ readonly qty: number; readonly unitCents: number }}>; readonly totalCents: number; }}\nexport function {fn_name}(events: readonly {ev_t}[]): {st_t};"
        code = f"""
export type {ev_t} =
  | {{ readonly type: "add"; readonly sku: string; readonly qty: number; readonly unitCents: number }}
  | {{ readonly type: "remove"; readonly sku: string; readonly qty: number }}
  | {{ readonly type: "clear" }};

export interface {st_t} {{
  readonly items: Record<string, {{ readonly qty: number; readonly unitCents: number }}>;
  readonly totalCents: number;
}}

export function {fn_name}(events: readonly {ev_t}[]): {st_t} {{
  const map = new Map<string, {{ qty: number; unitCents: number }}>();
  for (const ev of events) {{
    switch (ev.type) {{
      case "add": {{
        if (ev.qty <= 0) break;
        const prev = map.get(ev.sku);
        map.set(ev.sku, {{ qty: (prev?.qty ?? 0) + ev.qty, unitCents: ev.unitCents }});
        break;
      }}
      case "remove": {{
        const prev = map.get(ev.sku);
        if (!prev) break;
        const nextQty = prev.qty - ev.qty;
        if (nextQty <= 0) map.delete(ev.sku);
        else map.set(ev.sku, {{ qty: nextQty, unitCents: prev.unitCents }});
        break;
      }}
      case "clear":
        map.clear();
        break;
    }}
  }}
  const items: Record<string, {{ readonly qty: number; readonly unitCents: number }}> = {{}};
  let totalCents = 0;
  for (const [sku, entry] of map.entries()) {{
    items[sku] = entry;
    totalCents += entry.qty * entry.unitCents;
  }}
  return {{ items, totalCents }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const view = {fn_name}([
  {{ type: "add", sku: "pen", qty: 2, unitCents: 150 }},
  {{ type: "add", sku: "pad", qty: 1, unitCents: 400 }},
  {{ type: "remove", sku: "pen", qty: 1 }},
]);
assertEq(view, {{ items: {{ pen: {{ qty: 1, unitCents: 150 }}, pad: {{ qty: 1, unitCents: 400 }} }}, totalCents: 550 }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement event-sourced cart projector `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 2: Issue tracker workflow event projection (4 variants)
    for ev_t, st_t, fn_name in [
        ("IssueEvent", "IssueView", "projectIssue"),
        ("TicketEv", "TicketState", "replayTicketEvents"),
        ("BugEvent", "BugSnapshot", "foldBugHistory"),
        ("WorkItemEv", "WorkItemView", "rebuildWorkItem"),
    ]:
        api = f"export type {ev_t} = {{ readonly op: 'open'; readonly title: string }} | {{ readonly op: 'assign'; readonly user: string | null }} | {{ readonly op: 'label'; readonly tag: string }} | {{ readonly op: 'unlabel'; readonly tag: string }} | {{ readonly op: 'close' }} | {{ readonly op: 'reopen' }};\nexport interface {st_t} {{ readonly title: string; readonly status: 'open' | 'closed'; readonly assignee: string | null; readonly labels: string[]; }}\nexport function {fn_name}(events: readonly {ev_t}[]): {st_t};"
        code = f"""
export type {ev_t} =
  | {{ readonly op: "open"; readonly title: string }}
  | {{ readonly op: "assign"; readonly user: string | null }}
  | {{ readonly op: "label"; readonly tag: string }}
  | {{ readonly op: "unlabel"; readonly tag: string }}
  | {{ readonly op: "close" }}
  | {{ readonly op: "reopen" }};

export interface {st_t} {{
  readonly title: string;
  readonly status: "open" | "closed";
  readonly assignee: string | null;
  readonly labels: string[];
}}

export function {fn_name}(events: readonly {ev_t}[]): {st_t} {{
  let title = "";
  let status: "open" | "closed" = "open";
  let assignee: string | null = null;
  const labels = new Set<string>();
  for (const ev of events) {{
    switch (ev.op) {{
      case "open": title = ev.title; status = "open"; break;
      case "assign": assignee = ev.user; break;
      case "label": labels.add(ev.tag); break;
      case "unlabel": labels.delete(ev.tag); break;
      case "close": status = "closed"; break;
      case "reopen": status = "open"; break;
    }}
  }}
  return {{ title, status, assignee, labels: [...labels].sort() }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const view = {fn_name}([
  {{ op: "open", title: "Fix race" }},
  {{ op: "label", tag: "p1" }},
  {{ op: "label", tag: "async" }},
  {{ op: "assign", user: "ada" }},
  {{ op: "unlabel", tag: "p1" }},
  {{ op: "close" }},
]);
assertEq(view, {{ title: "Fix race", status: "closed", assignee: "ada", labels: ["async"] }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}` projecting issue lifecycle events with sorted deduplicated labels.", api, code, test, idx))
        idx += 1

    # Archetype 3: Text document edit log (insert/delete/undo/redo CQRS) (4 variants)
    for cmd_t, fn_name in [
        ("DocEditCmd", "applyDocCommands"),
        ("TextEditOp", "replayTextEdits"),
        ("BufferCmd", "runBufferHistory"),
        ("EditorAction", "foldEditorActions"),
    ]:
        api = f"export type {cmd_t} = {{ readonly kind: 'insert'; readonly pos: number; readonly text: string }} | {{ readonly kind: 'delete'; readonly pos: number; readonly len: number }} | {{ readonly kind: 'undo' }} | {{ readonly kind: 'redo' }};\nexport function {fn_name}(initial: string, cmds: readonly {cmd_t}[]): string;"
        code = f"""
export type {cmd_t} =
  | {{ readonly kind: "insert"; readonly pos: number; readonly text: string }}
  | {{ readonly kind: "delete"; readonly pos: number; readonly len: number }}
  | {{ readonly kind: "undo" }}
  | {{ readonly kind: "redo" }};

export function {fn_name}(initial: string, cmds: readonly {cmd_t}[]): string {{
  let cur = initial;
  const undoStack: string[] = [];
  const redoStack: string[] = [];
  for (const cmd of cmds) {{
    switch (cmd.kind) {{
      case "insert": {{
        const p = Math.max(0, Math.min(cur.length, cmd.pos));
        undoStack.push(cur);
        redoStack.length = 0;
        cur = cur.slice(0, p) + cmd.text + cur.slice(p);
        break;
      }}
      case "delete": {{
        const p = Math.max(0, Math.min(cur.length, cmd.pos));
        const end = Math.min(cur.length, p + Math.max(0, cmd.len));
        undoStack.push(cur);
        redoStack.length = 0;
        cur = cur.slice(0, p) + cur.slice(end);
        break;
      }}
      case "undo": {{
        const prev = undoStack.pop();
        if (prev !== undefined) {{
          redoStack.push(cur);
          cur = prev;
        }}
        break;
      }}
      case "redo": {{
        const next = redoStack.pop();
        if (next !== undefined) {{
          undoStack.push(cur);
          cur = next;
        }}
        break;
      }}
    }}
  }}
  return cur;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const res = {fn_name}("hello", [
  {{ kind: "insert", pos: 5, text: " world" }},
  {{ kind: "delete", pos: 0, len: 6 }},
  {{ kind: "undo" }},
  {{ kind: "undo" }},
  {{ kind: "redo" }},
]);
assertEq(res, "hello world");
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement undo/redo text editor command processor `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 4: Feature flag rollout evaluator (4 variants)
    for rule_t, fn_name in [
        ("FlagRule", "evaluateFeatureFlag"),
        ("RolloutRule", "resolveFlagDecision"),
        ("ToggleRule", "checkFeatureRollout"),
        ("GateRule", "evalToggleRule"),
    ]:
        api = f"export type {rule_t} = {{ readonly kind: 'all'; readonly enabled: boolean }} | {{ readonly kind: 'allowlist'; readonly users: readonly string[] }} | {{ readonly kind: 'bucket'; readonly percentage: number }} | {{ readonly kind: 'env'; readonly allowedEnvs: readonly string[] }};\nexport interface FlagContext {{ readonly userId: string; readonly env: string; readonly bucket: number; }}\nexport function {fn_name}(rule: {rule_t}, ctx: FlagContext): boolean;"
        code = f"""
export type {rule_t} =
  | {{ readonly kind: "all"; readonly enabled: boolean }}
  | {{ readonly kind: "allowlist"; readonly users: readonly string[] }}
  | {{ readonly kind: "bucket"; readonly percentage: number }}
  | {{ readonly kind: "env"; readonly allowedEnvs: readonly string[] }};

export interface FlagContext {{
  readonly userId: string;
  readonly env: string;
  readonly bucket: number;
}}

export function {fn_name}(rule: {rule_t}, ctx: FlagContext): boolean {{
  switch (rule.kind) {{
    case "all": return rule.enabled;
    case "allowlist": return rule.users.includes(ctx.userId);
    case "bucket": return ctx.bucket >= 0 && ctx.bucket < rule.percentage;
    case "env": return rule.allowedEnvs.includes(ctx.env);
  }}
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const ctx = {{ userId: "u42", env: "prod", bucket: 19 }};
assert({fn_name}({{ kind: "bucket", percentage: 20 }}, ctx));
assert(!{fn_name}({{ kind: "bucket", percentage: 19 }}, ctx));
assert({fn_name}({{ kind: "allowlist", users: ["u1", "u42"] }}, ctx));
assert(!{fn_name}({{ kind: "env", allowedEnvs: ["dev"] }}, ctx));
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement feature flag rule evaluator `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 5: Wallet double-entry command validator + event emitter (4 variants)
    for cmd_t, ev_t, fn_name in [
        ("WalletCmd", "WalletEvent", "handleWalletCmd"),
        ("LedgerCmd", "LedgerEvent", "decideLedgerCmd"),
        ("VaultOp", "VaultEvent", "processVaultOp"),
        ("AcctCmd", "AcctEvent", "executeAcctCmd"),
    ]:
        api = f"export type {cmd_t} = {{ readonly type: 'deposit'; readonly cents: number }} | {{ readonly type: 'withdraw'; readonly cents: number }} | {{ readonly type: 'freeze' }};\nexport type {ev_t} = {{ readonly event: 'deposited'; readonly cents: number }} | {{ readonly event: 'withdrawn'; readonly cents: number }} | {{ readonly event: 'frozen' }};\nexport interface WalletState {{ readonly balance: number; readonly frozen: boolean; }}\nexport function {fn_name}(state: WalletState, cmd: {cmd_t}): {{ readonly ok: true; readonly event: {ev_t}; readonly next: WalletState }} | {{ readonly ok: false; readonly reason: string }};"
        code = f"""
export type {cmd_t} =
  | {{ readonly type: "deposit"; readonly cents: number }}
  | {{ readonly type: "withdraw"; readonly cents: number }}
  | {{ readonly type: "freeze" }};

export type {ev_t} =
  | {{ readonly event: "deposited"; readonly cents: number }}
  | {{ readonly event: "withdrawn"; readonly cents: number }}
  | {{ readonly event: "frozen" }};

export interface WalletState {{
  readonly balance: number;
  readonly frozen: boolean;
}}

export function {fn_name}(
  state: WalletState,
  cmd: {cmd_t},
): {{ readonly ok: true; readonly event: {ev_t}; readonly next: WalletState }} | {{ readonly ok: false; readonly reason: string }} {{
  if (state.frozen) return {{ ok: false, reason: "account_frozen" }};
  switch (cmd.type) {{
    case "deposit":
      if (cmd.cents <= 0) return {{ ok: false, reason: "non_positive" }};
      return {{
        ok: true,
        event: {{ event: "deposited", cents: cmd.cents }},
        next: {{ balance: state.balance + cmd.cents, frozen: false }},
      }};
    case "withdraw":
      if (cmd.cents <= 0) return {{ ok: false, reason: "non_positive" }};
      if (cmd.cents > state.balance) return {{ ok: false, reason: "insufficient_funds" }};
      return {{
        ok: true,
        event: {{ event: "withdrawn", cents: cmd.cents }},
        next: {{ balance: state.balance - cmd.cents, frozen: false }},
      }};
    case "freeze":
      return {{
        ok: true,
        event: {{ event: "frozen" }},
        next: {{ balance: state.balance, frozen: true }},
      }};
  }}
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const r1 = {fn_name}({{ balance: 100, frozen: false }}, {{ type: "withdraw", cents: 40 }});
assert(r1.ok && r1.next.balance === 60 && r1.event.event === "withdrawn");
assert(!{fn_name}(r1.next, {{ type: "withdraw", cents: 80 }}).ok);
const r2 = {fn_name}(r1.next, {{ type: "freeze" }});
assert(r2.ok && r2.next.frozen);
assert(!{fn_name}(r2.next, {{ type: "deposit", cents: 10 }}).ok);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement CQRS command decider `{fn_name}` emitting typed domain events and updated state.", api, code, test, idx))
        idx += 1

    # Archetype 6: Booking slot calendar reducer (reserve/cancel/check conflicts) (4 variants)
    for ev_t, fn_name in [
        ("SlotEvent", "replaySlotBookings"),
        ("RoomCmd", "applyRoomBookings"),
        ("SeatAction", "foldSeatBookings"),
        ("DeskEvent", "projectDeskSchedule"),
    ]:
        api = f"export type {ev_t} = {{ readonly type: 'book'; readonly id: string; readonly start: number; readonly end: number }} | {{ readonly type: 'cancel'; readonly id: string }};\nexport interface BookingEntry {{ readonly id: string; readonly start: number; readonly end: number; }}\nexport function {fn_name}(events: readonly {ev_t}[]): {{ readonly active: BookingEntry[]; readonly rejected: string[] }};"
        code = f"""
export type {ev_t} =
  | {{ readonly type: "book"; readonly id: string; readonly start: number; readonly end: number }}
  | {{ readonly type: "cancel"; readonly id: string }};

export interface BookingEntry {{
  readonly id: string;
  readonly start: number;
  readonly end: number;
}}

export function {fn_name}(
  events: readonly {ev_t}[],
): {{ readonly active: BookingEntry[]; readonly rejected: string[] }} {{
  const map = new Map<string, BookingEntry>();
  const rejected: string[] = [];
  for (const ev of events) {{
    if (ev.type === "cancel") {{
      map.delete(ev.id);
      continue;
    }}
    if (ev.end <= ev.start || map.has(ev.id)) {{
      rejected.push(ev.id);
      continue;
    }}
    let conflict = false;
    for (const cur of map.values()) {{
      if (ev.start < cur.end && cur.start < ev.end) {{
        conflict = true;
        break;
      }}
    }}
    if (conflict) rejected.push(ev.id);
    else map.set(ev.id, {{ id: ev.id, start: ev.start, end: ev.end }});
  }}
  const active = [...map.values()].sort((a, b) => a.start - b.start);
  return {{ active, rejected }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const res = {fn_name}([
  {{ type: "book", id: "b1", start: 10, end: 20 }},
  {{ type: "book", id: "b2", start: 15, end: 25 }},
  {{ type: "book", id: "b3", start: 20, end: 30 }},
  {{ type: "cancel", id: "b1" }},
  {{ type: "book", id: "b4", start: 12, end: 18 }},
]);
assertEq(res.rejected, ["b2"]);
assertEq(res.active.map((x) => x.id), ["b4", "b3"]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement non-overlapping slot booking projector `{fn_name}` treating half-open `[start, end)` intervals cleanly.", api, code, test, idx))
        idx += 1

    return out


def _build_http_routing() -> list[TsSpec]:
    fam = "union_http_routing"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Typed HTTP response union mapper to wire envelope (4 variants)
    for res_t, wire_t, fn_name in [
        ("ApiResponse", "WireEnvelope", "encodeApiResponse"),
        ("HttpOutcome", "HttpFrame", "serializeHttpOutcome"),
        ("EndpointRes", "ResponseWire", "formatEndpointRes"),
        ("HandlerReply", "EncodedReply", "toWireReply"),
    ]:
        api = f"export type {res_t}<T> = {{ readonly status: 200; readonly data: T }} | {{ readonly status: 204 }} | {{ readonly status: 302; readonly location: string }} | {{ readonly status: 400 | 404 | 500; readonly message: string }};\nexport interface {wire_t} {{ readonly status: number; readonly headers: Record<string, string>; readonly body: string; }}\nexport function {fn_name}<T>(res: {res_t}<T>): {wire_t};"
        code = f"""
export type {res_t}<T> =
  | {{ readonly status: 200; readonly data: T }}
  | {{ readonly status: 204 }}
  | {{ readonly status: 302; readonly location: string }}
  | {{ readonly status: 400 | 404 | 500; readonly message: string }};

export interface {wire_t} {{
  readonly status: number;
  readonly headers: Record<string, string>;
  readonly body: string;
}}

export function {fn_name}<T>(res: {res_t}<T>): {wire_t} {{
  switch (res.status) {{
    case 200:
      return {{ status: 200, headers: {{ "content-type": "application/json" }}, body: JSON.stringify(res.data) }};
    case 204:
      return {{ status: 204, headers: {{}}, body: "" }};
    case 302:
      return {{ status: 302, headers: {{ location: res.location }}, body: "" }};
    case 400:
    case 404:
    case 500:
      return {{ status: res.status, headers: {{ "content-type": "application/json" }}, body: JSON.stringify({{ error: res.message }}) }};
  }}
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}({{ status: 200, data: {{ ok: true }} }}), {{ status: 200, headers: {{ "content-type": "application/json" }}, body: '{{"ok":true}}' }});
assertEq({fn_name}({{ status: 204 }}), {{ status: 204, headers: {{}}, body: "" }});
assertEq({fn_name}({{ status: 302, location: "/home" }}), {{ status: 302, headers: {{ location: "/home" }}, body: "" }});
assertEq({fn_name}({{ status: 404, message: "gone" }}).body, '{{"error":"gone"}}');
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}` exhaustively serializing `{res_t}<T>` variants to `{wire_t}`.", api, code, test, idx))
        idx += 1

    # Archetype 2: Retryable vs terminal HTTP/network error classifier (4 variants)
    for err_t, act_t, fn_name in [
        ("TransportErr", "RetryDirective", "classifyTransportErr"),
        ("RpcFailure", "RecoveryPlan", "decideRpcRecovery"),
        ("FetchProblem", "RetryAdvice", "analyzeFetchProblem"),
        ("ClientError", "BackoffDirective", "classifyClientErr"),
    ]:
        api = f"export type {err_t} = {{ readonly kind: 'http'; readonly status: number; readonly retryAfterMs?: number }} | {{ readonly kind: 'timeout'; readonly ms: number }} | {{ readonly kind: 'dns'; readonly host: string }} | {{ readonly kind: 'parse'; readonly detail: string }};\nexport type {act_t} = {{ readonly retry: true; readonly delayMs: number }} | {{ readonly retry: false; readonly fatal: string }};\nexport function {fn_name}(err: {err_t}, defaultDelayMs: number): {act_t};"
        code = f"""
export type {err_t} =
  | {{ readonly kind: "http"; readonly status: number; readonly retryAfterMs?: number }}
  | {{ readonly kind: "timeout"; readonly ms: number }}
  | {{ readonly kind: "dns"; readonly host: string }}
  | {{ readonly kind: "parse"; readonly detail: string }};

export type {act_t} =
  | {{ readonly retry: true; readonly delayMs: number }}
  | {{ readonly retry: false; readonly fatal: string }};

export function {fn_name}(err: {err_t}, defaultDelayMs: number): {act_t} {{
  switch (err.kind) {{
    case "http":
      if (err.status === 429 || err.status >= 500) {{
        return {{ retry: true, delayMs: err.retryAfterMs ?? defaultDelayMs }};
      }}
      return {{ retry: false, fatal: `http_${{err.status}}` }};
    case "timeout":
      return {{ retry: true, delayMs: defaultDelayMs }};
    case "dns":
      return {{ retry: true, delayMs: defaultDelayMs * 2 }};
    case "parse":
      return {{ retry: false, fatal: `parse:${{err.detail}}` }};
  }}
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}({{ kind: "http", status: 429, retryAfterMs: 250 }}, 50), {{ retry: true, delayMs: 250 }});
assertEq({fn_name}({{ kind: "http", status: 503 }}, 50), {{ retry: true, delayMs: 50 }});
assertEq({fn_name}({{ kind: "http", status: 400 }}, 50), {{ retry: false, fatal: "http_400" }});
assertEq({fn_name}({{ kind: "dns", host: "a.io" }}, 50), {{ retry: true, delayMs: 100 }});
assertEq({fn_name}({{ kind: "parse", detail: "eof" }}, 50), {{ retry: false, fatal: "parse:eof" }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement error classifier `{fn_name}` over `{err_t}`.", api, code, test, idx))
        idx += 1

    # Archetype 3: JSON-RPC 2.0 envelope union codec & dispatcher (4 variants)
    for req_t, rep_t, fn_name in [
        ("RpcFrame", "RpcReply", "dispatchRpcFrame"),
        ("JsonRpcMsg", "JsonRpcOut", "handleJsonRpc"),
        ("RpcEnvelope", "RpcOutcome", "routeRpcEnvelope"),
        ("WireRpcReq", "WireRpcRes", "processRpcWire"),
    ]:
        api = f"export type {req_t} = {{ readonly kind: 'call'; readonly id: string; readonly method: 'ping' | 'echo' | 'sum'; readonly args: readonly number[] | string }} | {{ readonly kind: 'notify'; readonly method: 'log'; readonly message: string }};\nexport type {rep_t} = {{ readonly kind: 'result'; readonly id: string; readonly value: unknown }} | {{ readonly kind: 'error'; readonly id: string; readonly code: number }} | {{ readonly kind: 'none' }};\nexport function {fn_name}(msg: {req_t}): {rep_t};"
        code = f"""
export type {req_t} =
  | {{ readonly kind: "call"; readonly id: string; readonly method: "ping" | "echo" | "sum"; readonly args: readonly number[] | string }}
  | {{ readonly kind: "notify"; readonly method: "log"; readonly message: string }};

export type {rep_t} =
  | {{ readonly kind: "result"; readonly id: string; readonly value: unknown }}
  | {{ readonly kind: "error"; readonly id: string; readonly code: number }}
  | {{ readonly kind: "none" }};

export function {fn_name}(msg: {req_t}): {rep_t} {{
  if (msg.kind === "notify") return {{ kind: "none" }};
  switch (msg.method) {{
    case "ping":
      return {{ kind: "result", id: msg.id, value: "pong" }};
    case "echo":
      return typeof msg.args === "string"
        ? {{ kind: "result", id: msg.id, value: msg.args }}
        : {{ kind: "error", id: msg.id, code: -32602 }};
    case "sum":
      return Array.isArray(msg.args)
        ? {{ kind: "result", id: msg.id, value: msg.args.reduce((a, b) => a + b, 0) }}
        : {{ kind: "error", id: msg.id, code: -32602 }};
  }}
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}({{ kind: "call", id: "1", method: "ping", args: "" }}), {{ kind: "result", id: "1", value: "pong" }});
assertEq({fn_name}({{ kind: "call", id: "2", method: "sum", args: [2, 3, 5] }}), {{ kind: "result", id: "2", value: 10 }});
assertEq({fn_name}({{ kind: "call", id: "3", method: "sum", args: "bad" }}), {{ kind: "error", id: "3", code: -32602 }});
assertEq({fn_name}({{ kind: "notify", method: "log", message: "hi" }}), {{ kind: "none" }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement RPC dispatcher `{fn_name}` validating argument shapes per method and returning `none` for notifications.", api, code, test, idx))
        idx += 1

    # Archetype 4: Webhook event union router with handler table (4 variants)
    for ev_t, fn_name in [
        ("WebhookEvent", "routeWebhook"),
        ("HookPayload", "dispatchHookEvent"),
        ("InboundHook", "processWebhook"),
        ("ExternalEvent", "handleInboundHook"),
    ]:
        api = f"export type {ev_t} = {{ readonly event: 'push'; readonly branch: string; readonly commits: number }} | {{ readonly event: 'pr'; readonly id: number; readonly action: 'open' | 'merge' }} | {{ readonly event: 'release'; readonly tag: string }};\nexport function {fn_name}(ev: {ev_t}): string;"
        code = f"""
export type {ev_t} =
  | {{ readonly event: "push"; readonly branch: string; readonly commits: number }}
  | {{ readonly event: "pr"; readonly id: number; readonly action: "open" | "merge" }}
  | {{ readonly event: "release"; readonly tag: string }};

export function {fn_name}(ev: {ev_t}): string {{
  switch (ev.event) {{
    case "push": return `push:${{ev.branch}}:${{ev.commits}}`;
    case "pr": return `pr#${{ev.id}}:${{ev.action}}`;
    case "release": return `rel:${{ev.tag}}`;
  }}
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}({{ event: "push", branch: "main", commits: 3 }}), "push:main:3");
assertEq({fn_name}({{ event: "pr", id: 12, action: "merge" }}), "pr#12:merge");
assertEq({fn_name}({{ event: "release", tag: "v2.0" }}), "rel:v2.0");
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement exhaustive webhook formatter `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 5: Auth credential union parser (Bearer / Basic / ApiKey / None) (4 variants)
    for c_t, fn_name in [
        ("ParsedAuth", "parseAuthHeader"),
        ("AuthScheme", "decodeAuthHeader"),
        ("CredentialUnion", "extractCredential"),
        ("HeaderAuth", "classifyAuthHeader"),
    ]:
        api = f"export type {c_t} = {{ readonly scheme: 'bearer'; readonly token: string }} | {{ readonly scheme: 'apikey'; readonly key: string }} | {{ readonly scheme: 'none' }} | {{ readonly scheme: 'invalid'; readonly raw: string }};\nexport function {fn_name}(header: string | undefined): {c_t};"
        code = f"""
export type {c_t} =
  | {{ readonly scheme: "bearer"; readonly token: string }}
  | {{ readonly scheme: "apikey"; readonly key: string }}
  | {{ readonly scheme: "none" }}
  | {{ readonly scheme: "invalid"; readonly raw: string }};

export function {fn_name}(header: string | undefined): {c_t} {{
  if (header === undefined || header.trim() === "") return {{ scheme: "none" }};
  const trimmed = header.trim();
  const spaceIdx = trimmed.indexOf(" ");
  if (spaceIdx <= 0) return {{ scheme: "invalid", raw: trimmed }};
  const prefix = trimmed.slice(0, spaceIdx).toLowerCase();
  const value = trimmed.slice(spaceIdx + 1).trim();
  if (!value) return {{ scheme: "invalid", raw: trimmed }};
  if (prefix === "bearer") return {{ scheme: "bearer", token: value }};
  if (prefix === "apikey") return {{ scheme: "apikey", key: value }};
  return {{ scheme: "invalid", raw: trimmed }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}(undefined), {{ scheme: "none" }});
assertEq({fn_name}("Bearer tok-123"), {{ scheme: "bearer", token: "tok-123" }});
assertEq({fn_name}("ApiKey k_9"), {{ scheme: "apikey", key: "k_9" }});
assertEq({fn_name}("Basic abc").scheme, "invalid");
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement case-insensitive authorization header parser `{fn_name}` returning `{c_t}`.", api, code, test, idx))
        idx += 1

    # Archetype 6: Content-negotiation encoder union (4 variants)
    for fmt_t, fn_name in [
        ("NegotiatedOut", "encodeByAccept"),
        ("MediaReply", "formatContentType"),
        ("PayloadFormat", "renderAcceptedBody"),
        ("EncodedBody", "negotiatePayload"),
    ]:
        api = f"export type {fmt_t} = {{ readonly format: 'json'; readonly body: string }} | {{ readonly format: 'csv'; readonly body: string }} | {{ readonly format: 'text'; readonly body: string }} | {{ readonly format: 'unsupported'; readonly accept: string }};\nexport function {fn_name}(accept: string, pairs: ReadonlyArray<readonly [string, string]>): {fmt_t};"
        code = f"""
export type {fmt_t} =
  | {{ readonly format: "json"; readonly body: string }}
  | {{ readonly format: "csv"; readonly body: string }}
  | {{ readonly format: "text"; readonly body: string }}
  | {{ readonly format: "unsupported"; readonly accept: string }};

export function {fn_name}(
  accept: string,
  pairs: ReadonlyArray<readonly [string, string]>,
): {fmt_t} {{
  const norm = accept.split(";")[0]?.trim().toLowerCase() ?? "";
  if (norm === "application/json" || norm === "*/*") {{
    const obj: Record<string, string> = {{}};
    for (const [k, v] of pairs) obj[k] = v;
    return {{ format: "json", body: JSON.stringify(obj) }};
  }}
  if (norm === "text/csv") {{
    return {{ format: "csv", body: pairs.map(([k, v]) => `${{k}},${{v}}`).join("\\n") }};
  }}
  if (norm === "text/plain") {{
    return {{ format: "text", body: pairs.map(([k, v]) => `${{k}}=${{v}}`).join("\\n") }};
  }}
  return {{ format: "unsupported", accept }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const pairs = [["a", "1"], ["b", "2"]] as const;
assertEq({fn_name}("application/json; charset=utf-8", pairs), {{ format: "json", body: '{{"a":"1","b":"2"}}' }});
assertEq({fn_name}("text/csv", pairs), {{ format: "csv", body: "a,1\\nb,2" }});
assertEq({fn_name}("text/plain", pairs), {{ format: "text", body: "a=1\\nb=2" }});
assertEq({fn_name}("application/xml", pairs).format, "unsupported");
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement content-negotiation encoder `{fn_name}`.", api, code, test, idx))
        idx += 1

    return out


def _build_tree_visitors() -> list[TsSpec]:
    fam = "union_tree_visitors"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Filesystem tree union stats (file | dir | symlink) (4 variants)
    for node_t, stat_t, fn_name in [
        ("FsEntry", "FsStats", "summarizeFsTree"),
        ("VfsNode", "VfsReport", "measureVfsTree"),
        ("DiskItem", "DiskUsage", "computeDiskUsage"),
        ("ArchiveNode", "ArchiveStats", "inspectArchiveTree"),
    ]:
        api = f"export type {node_t} = {{ readonly kind: 'file'; readonly name: string; readonly bytes: number }} | {{ readonly kind: 'symlink'; readonly name: string; readonly target: string }} | {{ readonly kind: 'dir'; readonly name: string; readonly children: readonly {node_t}[] }};\nexport interface {stat_t} {{ readonly files: number; readonly dirs: number; readonly symlinks: number; readonly totalBytes: number; }}\nexport function {fn_name}(root: {node_t}): {stat_t};"
        code = f"""
export type {node_t} =
  | {{ readonly kind: "file"; readonly name: string; readonly bytes: number }}
  | {{ readonly kind: "symlink"; readonly name: string; readonly target: string }}
  | {{ readonly kind: "dir"; readonly name: string; readonly children: readonly {node_t}[] }};

export interface {stat_t} {{
  readonly files: number;
  readonly dirs: number;
  readonly symlinks: number;
  readonly totalBytes: number;
}}

export function {fn_name}(root: {node_t}): {stat_t} {{
  let files = 0, dirs = 0, symlinks = 0, totalBytes = 0;
  const walk = (n: {node_t}): void => {{
    switch (n.kind) {{
      case "file": files++; totalBytes += n.bytes; return;
      case "symlink": symlinks++; return;
      case "dir":
        dirs++;
        for (const ch of n.children) walk(ch);
        return;
    }}
  }};
  walk(root);
  return {{ files, dirs, symlinks, totalBytes }};
}}
"""
        test = f"""
import {{ {fn_name}, type {node_t} }} from "./solution.js";
const tree: {node_t} = {{
  kind: "dir", name: "root",
  children: [
    {{ kind: "file", name: "a.ts", bytes: 120 }},
    {{ kind: "symlink", name: "cur", target: "a.ts" }},
    {{ kind: "dir", name: "sub", children: [{{ kind: "file", name: "b.ts", bytes: 80 }}] }},
  ],
}};
assertEq({fn_name}(tree), {{ files: 2, dirs: 2, symlinks: 1, totalBytes: 200 }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement recursive filesystem tree aggregator `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 2: UI Box layout tree bounding size calculator (leaf | hstack | vstack | pad) (4 variants)
    for node_t, sz_t, fn_name in [
        ("LayoutBox", "BoxDims", "measureLayoutBox"),
        ("UiPanel", "PanelSize", "computePanelSize"),
        ("FlexNode", "Size2D", "measureFlexNode"),
        ("WidgetTree", "WidgetBounds", "calculateBounds"),
    ]:
        api = f"export type {node_t} = {{ readonly kind: 'leaf'; readonly w: number; readonly h: number }} | {{ readonly kind: 'hstack'; readonly gap: number; readonly children: readonly {node_t}[] }} | {{ readonly kind: 'vstack'; readonly gap: number; readonly children: readonly {node_t}[] }} | {{ readonly kind: 'pad'; readonly inset: number; readonly child: {node_t} }};\nexport interface {sz_t} {{ readonly w: number; readonly h: number; }}\nexport function {fn_name}(node: {node_t}): {sz_t};"
        code = f"""
export type {node_t} =
  | {{ readonly kind: "leaf"; readonly w: number; readonly h: number }}
  | {{ readonly kind: "hstack"; readonly gap: number; readonly children: readonly {node_t}[] }}
  | {{ readonly kind: "vstack"; readonly gap: number; readonly children: readonly {node_t}[] }}
  | {{ readonly kind: "pad"; readonly inset: number; readonly child: {node_t} }};

export interface {sz_t} {{
  readonly w: number;
  readonly h: number;
}}

export function {fn_name}(node: {node_t}): {sz_t} {{
  switch (node.kind) {{
    case "leaf": return {{ w: node.w, h: node.h }};
    case "pad": {{
      const inner = {fn_name}(node.child);
      return {{ w: inner.w + 2 * node.inset, h: inner.h + 2 * node.inset }};
    }}
    case "hstack": {{
      if (node.children.length === 0) return {{ w: 0, h: 0 }};
      let w = node.gap * (node.children.length - 1);
      let h = 0;
      for (const c of node.children) {{
        const s = {fn_name}(c);
        w += s.w;
        if (s.h > h) h = s.h;
      }}
      return {{ w, h }};
    }}
    case "vstack": {{
      if (node.children.length === 0) return {{ w: 0, h: 0 }};
      let w = 0;
      let h = node.gap * (node.children.length - 1);
      for (const c of node.children) {{
        const s = {fn_name}(c);
        if (s.w > w) w = s.w;
        h += s.h;
      }}
      return {{ w, h }};
    }}
  }}
}}
"""
        test = f"""
import {{ {fn_name}, type {node_t} }} from "./solution.js";
const box: {node_t} = {{
  kind: "pad", inset: 5,
  child: {{
    kind: "hstack", gap: 4,
    children: [
      {{ kind: "leaf", w: 10, h: 20 }},
      {{ kind: "vstack", gap: 2, children: [{{ kind: "leaf", w: 8, h: 12 }}, {{ kind: "leaf", w: 15, h: 10 }}] }},
    ],
  }},
}};
assertEq({fn_name}(box), {{ w: 39, h: 34 }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement recursive UI box-layout sizer `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 3: Inline Markdown AST to HTML renderer with escaping (4 variants)
    for node_t, fn_name in [
        ("InlineMd", "renderInlineHtml"),
        ("RichSpan", "formatSpansToHtml"),
        ("MarkupNode", "compileMarkupHtml"),
        ("DocInline", "emitInlineHtml"),
    ]:
        api = f"export type {node_t} = {{ readonly kind: 'text'; readonly text: string }} | {{ readonly kind: 'bold'; readonly children: readonly {node_t}[] }} | {{ readonly kind: 'code'; readonly raw: string }} | {{ readonly kind: 'link'; readonly href: string; readonly label: readonly {node_t}[] }};\nexport function {fn_name}(nodes: readonly {node_t}[]): string;"
        code = f"""
export type {node_t} =
  | {{ readonly kind: "text"; readonly text: string }}
  | {{ readonly kind: "bold"; readonly children: readonly {node_t}[] }}
  | {{ readonly kind: "code"; readonly raw: string }}
  | {{ readonly kind: "link"; readonly href: string; readonly label: readonly {node_t}[] }};

function escapeHtml(s: string): string {{
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}}

export function {fn_name}(nodes: readonly {node_t}[]): string {{
  return nodes
    .map((n): string => {{
      switch (n.kind) {{
        case "text": return escapeHtml(n.text);
        case "bold": return `<strong>${{{fn_name}(n.children)}}</strong>`;
        case "code": return `<code>${{escapeHtml(n.raw)}}</code>`;
        case "link": return `<a href="${{escapeHtml(n.href)}}">${{{fn_name}(n.label)}}</a>`;
      }}
    }})
    .join("");
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const html = {fn_name}([
  {{ kind: "text", text: "a < b & " }},
  {{ kind: "bold", children: [{{ kind: "code", raw: "<T>" }}] }},
  {{ kind: "link", href: "/x?a=1&b=2", label: [{{ kind: "text", text: "go" }}] }},
]);
assertEq(html, 'a &lt; b &amp; <strong><code>&lt;T&gt;</code></strong><a href="/x?a=1&amp;b=2">go</a>');
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement HTML-escaping inline AST renderer `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 4: Permission-filtered navigation menu tree pruning empty groups (4 variants)
    for node_t, fn_name in [
        ("NavNode", "filterNavTree"),
        ("MenuNode", "pruneMenuByRole"),
        ("SidebarItem", "filterSidebarTree"),
        ("RouteMenu", "resolveVisibleMenu"),
    ]:
        api = f"export type {node_t} = {{ readonly kind: 'item'; readonly label: string; readonly role?: string }} | {{ readonly kind: 'group'; readonly title: string; readonly children: readonly {node_t}[] }};\nexport function {fn_name}(nodes: readonly {node_t}[], roles: ReadonlySet<string>): {node_t}[];"
        code = f"""
export type {node_t} =
  | {{ readonly kind: "item"; readonly label: string; readonly role?: string }}
  | {{ readonly kind: "group"; readonly title: string; readonly children: readonly {node_t}[] }};

export function {fn_name}(nodes: readonly {node_t}[], roles: ReadonlySet<string>): {node_t}[] {{
  const out: {node_t}[] = [];
  for (const n of nodes) {{
    if (n.kind === "item") {{
      if (n.role === undefined || roles.has(n.role)) out.push(n);
    }} else {{
      const kept = {fn_name}(n.children, roles);
      if (kept.length > 0) out.push({{ kind: "group", title: n.title, children: kept }});
    }}
  }}
  return out;
}}
"""
        test = f"""
import {{ {fn_name}, type {node_t} }} from "./solution.js";
const menu: {node_t}[] = [
  {{ kind: "item", label: "Home" }},
  {{ kind: "group", title: "Admin", children: [{{ kind: "item", label: "Users", role: "admin" }}] }},
  {{ kind: "group", title: "Ops", children: [{{ kind: "item", label: "Logs", role: "ops" }}] }},
];
assertEq({fn_name}(menu, new Set(["ops"])), [
  {{ kind: "item", label: "Home" }},
  {{ kind: "group", title: "Ops", children: [{{ kind: "item", label: "Logs", role: "ops" }}] }},
]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}` pruning unauthorized leaf items and removing groups that become empty.", api, code, test, idx))
        idx += 1

    # Archetype 5: Org-chart budget rollup tree (employee | department) (4 variants)
    for node_t, fn_name in [
        ("OrgUnit", "computeOrgBudget"),
        ("TeamNode", "sumTeamCost"),
        ("CostTree", "rollupDepartmentCost"),
        ("StaffNode", "aggregateStaffBudget"),
    ]:
        api = f"export type {node_t} = {{ readonly kind: 'person'; readonly name: string; readonly salary: number }} | {{ readonly kind: 'dept'; readonly name: string; readonly overhead: number; readonly members: readonly {node_t}[] }};\nexport function {fn_name}(node: {node_t}): {{ readonly headcount: number; readonly totalCost: number }};"
        code = f"""
export type {node_t} =
  | {{ readonly kind: "person"; readonly name: string; readonly salary: number }}
  | {{ readonly kind: "dept"; readonly name: string; readonly overhead: number; readonly members: readonly {node_t}[] }};

export function {fn_name}(node: {node_t}): {{ readonly headcount: number; readonly totalCost: number }} {{
  if (node.kind === "person") return {{ headcount: 1, totalCost: node.salary }};
  let headcount = 0;
  let totalCost = node.overhead;
  for (const m of node.members) {{
    const sub = {fn_name}(m);
    headcount += sub.headcount;
    totalCost += sub.totalCost;
  }}
  return {{ headcount, totalCost }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const org = {{
  kind: "dept" as const, name: "Eng", overhead: 50,
  members: [
    {{ kind: "person" as const, name: "A", salary: 100 }},
    {{ kind: "dept" as const, name: "Infra", overhead: 20, members: [{{ kind: "person" as const, name: "B", salary: 130 }}] }},
  ],
}};
assertEq({fn_name}(org), {{ headcount: 2, totalCost: 300 }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement recursive org-tree rollup `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 6: Decision tree classifier union (4 variants)
    for node_t, fn_name in [
        ("DecisionNode", "classifyDecisionTree"),
        ("RuleBranch", "evaluateDecisionTree"),
        ("SplitTree", "predictFromTree"),
        ("ScoreTree", "runScoreTree"),
    ]:
        api = f"export type {node_t}<L> = {{ readonly kind: 'leaf'; readonly label: L }} | {{ readonly kind: 'threshold'; readonly feature: string; readonly cutoff: number; readonly below: {node_t}<L>; readonly atOrAbove: {node_t}<L> }};\nexport function {fn_name}<L>(tree: {node_t}<L>, features: Readonly<Record<string, number>>): L;"
        code = f"""
export type {node_t}<L> =
  | {{ readonly kind: "leaf"; readonly label: L }}
  | {{ readonly kind: "threshold"; readonly feature: string; readonly cutoff: number; readonly below: {node_t}<L>; readonly atOrAbove: {node_t}<L> }};

export function {fn_name}<L>(
  tree: {node_t}<L>,
  features: Readonly<Record<string, number>>,
): L {{
  let cur: {node_t}<L> = tree;
  while (cur.kind === "threshold") {{
    const val = features[cur.feature] ?? 0;
    cur = val < cur.cutoff ? cur.below : cur.atOrAbove;
  }}
  return cur.label;
}}
"""
        test = f"""
import {{ {fn_name}, type {node_t} }} from "./solution.js";
const t: {node_t}<"low" | "med" | "high"> = {{
  kind: "threshold", feature: "age", cutoff: 30,
  below: {{ kind: "leaf", label: "low" }},
  atOrAbove: {{ kind: "threshold", feature: "score", cutoff: 80, below: {{ kind: "leaf", label: "med" }}, atOrAbove: {{ kind: "leaf", label: "high" }} }},
}};
assertEq({fn_name}(t, {{ age: 25, score: 99 }}), "low");
assertEq({fn_name}(t, {{ age: 35, score: 79 }}), "med");
assertEq({fn_name}(t, {{ age: 35, score: 80 }}), "high");
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement iterative decision-tree classifier `{fn_name}`.", api, code, test, idx))
        idx += 1

    return out


def _build_diagnostic_errors() -> list[TsSpec]:
    fam = "union_diagnostic_errors"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Compiler diagnostic union formatter & severity rollup (4 variants)
    for diag_t, rep_t, fn_name in [
        ("CompilerDiag", "DiagSummary", "summarizeDiagnostics"),
        ("LintIssue", "LintSummary", "rollupLintIssues"),
        ("BuildMsg", "BuildReport", "aggregateBuildMsgs"),
        ("CheckNotice", "CheckSummary", "summarizeNotices"),
    ]:
        api = f"export type {diag_t} = {{ readonly level: 'error'; readonly file: string; readonly line: number; readonly msg: string }} | {{ readonly level: 'warn'; readonly file: string; readonly msg: string }} | {{ readonly level: 'info'; readonly msg: string }};\nexport interface {rep_t} {{ readonly errors: number; readonly warnings: number; readonly passed: boolean; readonly formatted: string[]; }}\nexport function {fn_name}(items: readonly {diag_t}[]): {rep_t};"
        code = f"""
export type {diag_t} =
  | {{ readonly level: "error"; readonly file: string; readonly line: number; readonly msg: string }}
  | {{ readonly level: "warn"; readonly file: string; readonly msg: string }}
  | {{ readonly level: "info"; readonly msg: string }};

export interface {rep_t} {{
  readonly errors: number;
  readonly warnings: number;
  readonly passed: boolean;
  readonly formatted: string[];
}}

export function {fn_name}(items: readonly {diag_t}[]): {rep_t} {{
  let errors = 0;
  let warnings = 0;
  const formatted: string[] = [];
  for (const item of items) {{
    switch (item.level) {{
      case "error":
        errors++;
        formatted.push(`ERR ${{item.file}}:${{item.line}} ${{item.msg}}`);
        break;
      case "warn":
        warnings++;
        formatted.push(`WARN ${{item.file}} ${{item.msg}}`);
        break;
      case "info":
        formatted.push(`INFO ${{item.msg}}`);
        break;
    }}
  }}
  return {{ errors, warnings, passed: errors === 0, formatted }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const r = {fn_name}([
  {{ level: "info", msg: "start" }},
  {{ level: "warn", file: "a.ts", msg: "unused" }},
  {{ level: "error", file: "b.ts", line: 12, msg: "bad type" }},
]);
assertEq(r, {{ errors: 1, warnings: 1, passed: false, formatted: ["INFO start", "WARN a.ts unused", "ERR b.ts:12 bad type"] }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement diagnostic rollup `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 2: Health-check probe union aggregator (healthy | degraded | down) (4 variants)
    for pr_t, ov_t, fn_name in [
        ("ProbeOutcome", "ClusterHealth", "aggregateHealth"),
        ("ServiceProbe", "SystemStatus", "evaluateServiceHealth"),
        ("CheckResult", "HealthRollup", "rollupProbes"),
        ("TargetProbe", "FleetHealth", "summarizeFleetHealth"),
    ]:
        api = f"export type {pr_t} = {{ readonly name: string; readonly state: 'up'; readonly latencyMs: number }} | {{ readonly name: string; readonly state: 'degraded'; readonly reason: string }} | {{ readonly name: string; readonly state: 'down'; readonly error: string }};\nexport interface {ov_t} {{ readonly overall: 'up' | 'degraded' | 'down'; readonly failing: string[]; readonly maxLatencyMs: number; }}\nexport function {fn_name}(probes: readonly {pr_t}[]): {ov_t};"
        code = f"""
export type {pr_t} =
  | {{ readonly name: string; readonly state: "up"; readonly latencyMs: number }}
  | {{ readonly name: string; readonly state: "degraded"; readonly reason: string }}
  | {{ readonly name: string; readonly state: "down"; readonly error: string }};

export interface {ov_t} {{
  readonly overall: "up" | "degraded" | "down";
  readonly failing: string[];
  readonly maxLatencyMs: number;
}}

export function {fn_name}(probes: readonly {pr_t}[]): {ov_t} {{
  let overall: "up" | "degraded" | "down" = "up";
  const failing: string[] = [];
  let maxLatencyMs = 0;
  for (const p of probes) {{
    switch (p.state) {{
      case "up":
        if (p.latencyMs > maxLatencyMs) maxLatencyMs = p.latencyMs;
        break;
      case "degraded":
        if (overall === "up") overall = "degraded";
        break;
      case "down":
        overall = "down";
        failing.push(p.name);
        break;
    }}
  }}
  return {{ overall, failing, maxLatencyMs }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}([{{ name: "db", state: "up", latencyMs: 12 }}, {{ name: "cache", state: "degraded", reason: "slow" }}]), {{ overall: "degraded", failing: [], maxLatencyMs: 12 }});
assertEq({fn_name}([{{ name: "db", state: "up", latencyMs: 5 }}, {{ name: "api", state: "down", error: "500" }}]), {{ overall: "down", failing: ["api"], maxLatencyMs: 5 }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement probe aggregator `{fn_name}` computing worst-case overall status and max healthy latency.", api, code, test, idx))
        idx += 1

    # Archetype 3: Batch import row outcome tallier (inserted | updated | skipped | failed) (4 variants)
    for row_t, rep_t, fn_name in [
        ("ImportRowOutcome", "ImportTally", "tallyImportOutcomes"),
        ("SyncRecordRes", "SyncSummary", "summarizeSyncRows"),
        ("IngestOutcome", "IngestStats", "aggregateIngest"),
        ("MigrationRowRes", "MigrationTally", "countMigrationRows"),
    ]:
        api = f"export type {row_t} = {{ readonly status: 'inserted'; readonly id: string }} | {{ readonly status: 'updated'; readonly id: string }} | {{ readonly status: 'skipped'; readonly reason: string }} | {{ readonly status: 'failed'; readonly row: number; readonly error: string }};\nexport interface {rep_t} {{ readonly inserted: number; readonly updated: number; readonly skipped: number; readonly failedRows: number[]; }}\nexport function {fn_name}(rows: readonly {row_t}[]): {rep_t};"
        code = f"""
export type {row_t} =
  | {{ readonly status: "inserted"; readonly id: string }}
  | {{ readonly status: "updated"; readonly id: string }}
  | {{ readonly status: "skipped"; readonly reason: string }}
  | {{ readonly status: "failed"; readonly row: number; readonly error: string }};

export interface {rep_t} {{
  readonly inserted: number;
  readonly updated: number;
  readonly skipped: number;
  readonly failedRows: number[];
}}

export function {fn_name}(rows: readonly {row_t}[]): {rep_t} {{
  let inserted = 0, updated = 0, skipped = 0;
  const failedRows: number[] = [];
  for (const r of rows) {{
    switch (r.status) {{
      case "inserted": inserted++; break;
      case "updated": updated++; break;
      case "skipped": skipped++; break;
      case "failed": failedRows.push(r.row); break;
    }}
  }}
  return {{ inserted, updated, skipped, failedRows }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const t = {fn_name}([
  {{ status: "inserted", id: "1" }},
  {{ status: "failed", row: 2, error: "bad" }},
  {{ status: "updated", id: "3" }},
  {{ status: "skipped", reason: "dup" }},
]);
assertEq(t, {{ inserted: 1, updated: 1, skipped: 1, failedRows: [2] }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}` tallying batch import outcomes exhaustively.", api, code, test, idx))
        idx += 1

    # Archetype 4: Config load error union formatter with actionable exit codes (4 variants)
    for err_t, fn_name in [
        ("ConfigLoadErr", "formatConfigError"),
        ("BootError", "describeBootError"),
        ("StartupFault", "renderStartupFault"),
        ("EnvLoadErr", "classifyEnvError"),
    ]:
        api = f"export type {err_t} = {{ readonly kind: 'missing_file'; readonly path: string }} | {{ readonly kind: 'syntax'; readonly line: number; readonly detail: string }} | {{ readonly kind: 'missing_key'; readonly key: string }} | {{ readonly kind: 'out_of_range'; readonly key: string; readonly min: number; readonly max: number }};\nexport function {fn_name}(err: {err_t}): {{ readonly code: number; readonly text: string }};"
        code = f"""
export type {err_t} =
  | {{ readonly kind: "missing_file"; readonly path: string }}
  | {{ readonly kind: "syntax"; readonly line: number; readonly detail: string }}
  | {{ readonly kind: "missing_key"; readonly key: string }}
  | {{ readonly kind: "out_of_range"; readonly key: string; readonly min: number; readonly max: number }};

export function {fn_name}(err: {err_t}): {{ readonly code: number; readonly text: string }} {{
  switch (err.kind) {{
    case "missing_file": return {{ code: 2, text: `Missing file: ${{err.path}}` }};
    case "syntax": return {{ code: 3, text: `Syntax error at line ${{err.line}}: ${{err.detail}}` }};
    case "missing_key": return {{ code: 4, text: `Missing key: ${{err.key}}` }};
    case "out_of_range": return {{ code: 5, text: `Key ${{err.key}} outside [${{err.min}}, ${{err.max}}]` }};
  }}
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}({{ kind: "missing_file", path: "app.ini" }}), {{ code: 2, text: "Missing file: app.ini" }});
assertEq({fn_name}({{ kind: "out_of_range", key: "port", min: 1, max: 65535 }}), {{ code: 5, text: "Key port outside [1, 65535]" }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement exhaustive config error formatter `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 5: Migration step plan & rollback planner (4 variants)
    for st_t, fn_name in [
        ("MigrationResult", "planRollbackIds"),
        ("DeployStepRes", "collectRollbackSteps"),
        ("StageOutcome", "computeUndoList"),
        ("ReleaseStep", "findRollbackTargets"),
    ]:
        api = f"export type {st_t} = {{ readonly id: string; readonly outcome: 'applied'; readonly reversible: boolean }} | {{ readonly id: string; readonly outcome: 'noop' }} | {{ readonly id: string; readonly outcome: 'failed'; readonly reason: string }};\nexport function {fn_name}(steps: readonly {st_t}[]): {{ readonly ok: true; readonly rollbackIds: string[] }} | {{ readonly ok: false; readonly blockedBy: string }};"
        code = f"""
export type {st_t} =
  | {{ readonly id: string; readonly outcome: "applied"; readonly reversible: boolean }}
  | {{ readonly id: string; readonly outcome: "noop" }}
  | {{ readonly id: string; readonly outcome: "failed"; readonly reason: string }};

export function {fn_name}(
  steps: readonly {st_t}[],
): {{ readonly ok: true; readonly rollbackIds: string[] }} | {{ readonly ok: false; readonly blockedBy: string }} {{
  const rollbackIds: string[] = [];
  for (let i = steps.length - 1; i >= 0; i--) {{
    const s = steps[i];
    if (!s) continue;
    switch (s.outcome) {{
      case "applied":
        if (!s.reversible) return {{ ok: false, blockedBy: s.id }};
        rollbackIds.push(s.id);
        break;
      case "noop":
      case "failed":
        break;
    }}
  }}
  return {{ ok: true, rollbackIds }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}([
  {{ id: "m1", outcome: "applied", reversible: true }},
  {{ id: "m2", outcome: "noop" }},
  {{ id: "m3", outcome: "applied", reversible: true }},
  {{ id: "m4", outcome: "failed", reason: "boom" }},
]), {{ ok: true, rollbackIds: ["m3", "m1"] }});
assertEq({fn_name}([{{ id: "m1", outcome: "applied", reversible: false }}]), {{ ok: false, blockedBy: "m1" }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement reverse-order rollback planner `{fn_name}` halting if any applied step is irreversible.", api, code, test, idx))
        idx += 1

    # Archetype 6: Audit verdict combinator (pass | warn | fail) with severity policy (4 variants)
    for v_t, fn_name in [
        ("GateVerdict", "combineVerdicts"),
        ("AuditFinding", "evaluateGatePolicy"),
        ("ReviewCheck", "resolveFinalVerdict"),
        ("PolicyCheck", "mergeAuditChecks"),
    ]:
        api = f"export type {v_t} = {{ readonly status: 'pass'; readonly rule: string }} | {{ readonly status: 'warn'; readonly rule: string; readonly note: string }} | {{ readonly status: 'fail'; readonly rule: string; readonly reason: string }};\nexport function {fn_name}(checks: readonly {v_t}[], failOnWarn: boolean): {{ readonly verdict: 'PASS' | 'FAIL'; readonly failedRules: string[] }};"
        code = f"""
export type {v_t} =
  | {{ readonly status: "pass"; readonly rule: string }}
  | {{ readonly status: "warn"; readonly rule: string; readonly note: string }}
  | {{ readonly status: "fail"; readonly rule: string; readonly reason: string }};

export function {fn_name}(
  checks: readonly {v_t}[],
  failOnWarn: boolean,
): {{ readonly verdict: "PASS" | "FAIL"; readonly failedRules: string[] }} {{
  const failedRules: string[] = [];
  for (const c of checks) {{
    switch (c.status) {{
      case "pass": break;
      case "warn":
        if (failOnWarn) failedRules.push(c.rule);
        break;
      case "fail":
        failedRules.push(c.rule);
        break;
    }}
  }}
  return {{ verdict: failedRules.length === 0 ? "PASS" : "FAIL", failedRules }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const list = [{{ status: "pass" as const, rule: "r1" }}, {{ status: "warn" as const, rule: "r2", note: "old" }}];
assertEq({fn_name}(list, false), {{ verdict: "PASS", failedRules: [] }});
assertEq({fn_name}(list, true), {{ verdict: "FAIL", failedRules: ["r2"] }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}` evaluating gate verdicts with configurable `failOnWarn` strictness.", api, code, test, idx))
        idx += 1

    return out


# ---------------------------------------------------------------------------
# Held-out VAL Union Families (2 families x 18 tasks = 36 val tasks)
# ---------------------------------------------------------------------------

def _build_val_query_planner() -> list[TsSpec]:
    fam = "val_union_query_planner"
    out: list[TsSpec] = []
    idx = 0

    # 6 archetypes x 3 variants = 18 held-out val tasks
    # Archetype 1: Relational query-plan cost estimator
    for p_t, fn_name in [("RelPlan", "estimatePlanCost"), ("QueryPlanNode", "computePlanCost"), ("ExecPlan", "scoreQueryPlan")]:
        api = f"export type {p_t} = {{ readonly op: 'scan'; readonly table: string; readonly rows: number }} | {{ readonly op: 'filter'; readonly selectivity: number; readonly input: {p_t} }} | {{ readonly op: 'join'; readonly left: {p_t}; readonly right: {p_t} }} | {{ readonly op: 'limit'; readonly maxRows: number; readonly input: {p_t} }};\nexport function {fn_name}(plan: {p_t}): {{ readonly estRows: number; readonly cost: number }};"
        code = f"""
export type {p_t} =
  | {{ readonly op: "scan"; readonly table: string; readonly rows: number }}
  | {{ readonly op: "filter"; readonly selectivity: number; readonly input: {p_t} }}
  | {{ readonly op: "join"; readonly left: {p_t}; readonly right: {p_t} }}
  | {{ readonly op: "limit"; readonly maxRows: number; readonly input: {p_t} }};

export function {fn_name}(plan: {p_t}): {{ readonly estRows: number; readonly cost: number }} {{
  switch (plan.op) {{
    case "scan":
      return {{ estRows: plan.rows, cost: plan.rows }};
    case "filter": {{
      const inner = {fn_name}(plan.input);
      const estRows = Math.ceil(inner.estRows * plan.selectivity);
      return {{ estRows, cost: inner.cost + inner.estRows }};
    }}
    case "join": {{
      const l = {fn_name}(plan.left);
      const r = {fn_name}(plan.right);
      const estRows = Math.max(1, Math.ceil((l.estRows * r.estRows) / 10));
      return {{ estRows, cost: l.cost + r.cost + l.estRows + r.estRows }};
    }}
    case "limit": {{
      const inner = {fn_name}(plan.input);
      return {{ estRows: Math.min(inner.estRows, plan.maxRows), cost: inner.cost }};
    }}
  }}
}}
"""
        test = f"""
import {{ {fn_name}, type {p_t} }} from "./solution.js";
const p: {p_t} = {{
  op: "limit", maxRows: 5,
  input: {{
    op: "filter", selectivity: 0.2,
    input: {{ op: "scan", table: "users", rows: 100 }},
  }},
}};
assertEq({fn_name}(p), {{ estRows: 5, cost: 200 }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "hard", f"Implement relational query plan cost estimator `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 2: Referenced table collector across query-plan AST
    for p_t, fn_name in [("PlanTree", "collectReferencedTables"), ("SqlPlan", "extractPlanTables"), ("AlgebraNode", "listSourceTables")]:
        api = f"export type {p_t} = {{ readonly op: 'scan'; readonly table: string }} | {{ readonly op: 'project'; readonly cols: readonly string[]; readonly input: {p_t} }} | {{ readonly op: 'join'; readonly left: {p_t}; readonly right: {p_t} }} | {{ readonly op: 'union'; readonly branches: readonly {p_t}[] }};\nexport function {fn_name}(plan: {p_t}): string[];"
        code = f"""
export type {p_t} =
  | {{ readonly op: "scan"; readonly table: string }}
  | {{ readonly op: "project"; readonly cols: readonly string[]; readonly input: {p_t} }}
  | {{ readonly op: "join"; readonly left: {p_t}; readonly right: {p_t} }}
  | {{ readonly op: "union"; readonly branches: readonly {p_t}[] }};

export function {fn_name}(plan: {p_t}): string[] {{
  const seen = new Set<string>();
  const walk = (n: {p_t}): void => {{
    switch (n.op) {{
      case "scan": seen.add(n.table); return;
      case "project": walk(n.input); return;
      case "join": walk(n.left); walk(n.right); return;
      case "union": for (const b of n.branches) walk(b); return;
    }}
  }};
  walk(plan);
  return [...seen].sort();
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}({{
  op: "union",
  branches: [
    {{ op: "join", left: {{ op: "scan", table: "orders" }}, right: {{ op: "scan", table: "users" }} }},
    {{ op: "project", cols: ["id"], input: {{ op: "scan", table: "orders" }} }},
  ],
}}), ["orders", "users"]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement `{fn_name}` extracting sorted unique referenced tables from `{p_t}`.", api, code, test, idx))
        idx += 1

    # Archetype 3: Predicate pushdown rewrite (push Filter below Project when column is preserved)
    for p_t, fn_name in [("OptPlan", "pushFilterBelowProject"), ("RewriteNode", "optimizeFilterPushdown"), ("PlanIr", "rewritePlanPushdown")]:
        api = f"export type {p_t} = {{ readonly op: 'scan'; readonly table: string }} | {{ readonly op: 'project'; readonly cols: readonly string[]; readonly input: {p_t} }} | {{ readonly op: 'filter'; readonly col: string; readonly expr: string; readonly input: {p_t} }};\nexport function {fn_name}(plan: {p_t}): {p_t};"
        code = f"""
export type {p_t} =
  | {{ readonly op: "scan"; readonly table: string }}
  | {{ readonly op: "project"; readonly cols: readonly string[]; readonly input: {p_t} }}
  | {{ readonly op: "filter"; readonly col: string; readonly expr: string; readonly input: {p_t} }};

export function {fn_name}(plan: {p_t}): {p_t} {{
  switch (plan.op) {{
    case "scan": return plan;
    case "project":
      return {{ op: "project", cols: plan.cols, input: {fn_name}(plan.input) }};
    case "filter": {{
      const inner = {fn_name}(plan.input);
      if (inner.op === "project" && inner.cols.includes(plan.col)) {{
        return {{
          op: "project",
          cols: inner.cols,
          input: {fn_name}({{ op: "filter", col: plan.col, expr: plan.expr, input: inner.input }}),
        }};
      }}
      return {{ op: "filter", col: plan.col, expr: plan.expr, input: inner }};
    }}
  }}
}}
"""
        test = f"""
import {{ {fn_name}, type {p_t} }} from "./solution.js";
const raw: {p_t} = {{
  op: "filter", col: "id", expr: "> 5",
  input: {{ op: "project", cols: ["id", "name"], input: {{ op: "scan", table: "t" }} }},
}};
assertEq({fn_name}(raw), {{
  op: "project", cols: ["id", "name"],
  input: {{ op: "filter", col: "id", expr: "> 5", input: {{ op: "scan", table: "t" }} }},
}});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "hard", f"Implement recursive filter-pushdown optimizer `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 4: Query plan pretty-printer with indentation
    for p_t, fn_name in [("ExplainNode", "formatExplainPlan"), ("PlanFmt", "renderQueryPlan"), ("OpTree", "printPlanTree")]:
        api = f"export type {p_t} = {{ readonly op: 'scan'; readonly table: string }} | {{ readonly op: 'filter'; readonly pred: string; readonly child: {p_t} }} | {{ readonly op: 'join'; readonly kind: 'inner' | 'left'; readonly left: {p_t}; readonly right: {p_t} }};\nexport function {fn_name}(node: {p_t}): string;"
        code = f"""
export type {p_t} =
  | {{ readonly op: "scan"; readonly table: string }}
  | {{ readonly op: "filter"; readonly pred: string; readonly child: {p_t} }}
  | {{ readonly op: "join"; readonly kind: "inner" | "left"; readonly left: {p_t}; readonly right: {p_t} }};

export function {fn_name}(node: {p_t}): string {{
  const lines: string[] = [];
  const visit = (n: {p_t}, depth: number): void => {{
    const pad = "  ".repeat(depth);
    switch (n.op) {{
      case "scan":
        lines.push(`${{pad}}SCAN ${{n.table}}`);
        return;
      case "filter":
        lines.push(`${{pad}}FILTER ${{n.pred}}`);
        visit(n.child, depth + 1);
        return;
      case "join":
        lines.push(`${{pad}}JOIN ${{n.kind.toUpperCase()}}`);
        visit(n.left, depth + 1);
        visit(n.right, depth + 1);
        return;
    }}
  }};
  visit(node, 0);
  return lines.join("\\n");
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const out = {fn_name}({{
  op: "join", kind: "left",
  left: {{ op: "filter", pred: "x>0", child: {{ op: "scan", table: "a" }} }},
  right: {{ op: "scan", table: "b" }},
}});
assertEq(out, "JOIN LEFT\\n  FILTER x>0\\n    SCAN a\\n  SCAN b");
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement 2-space indented EXPLAIN plan formatter `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 5: Join-tree depth & bushy-join detector
    for p_t, fn_name in [("JoinTreeNode", "analyzeJoinShape"), ("JoinAst", "inspectJoinTree"), ("PlanJoinNode", "measureJoinDepth")]:
        api = f"export type {p_t} = {{ readonly kind: 'leaf'; readonly name: string }} | {{ readonly kind: 'join'; readonly left: {p_t}; readonly right: {p_t} }};\nexport function {fn_name}(root: {p_t}): {{ readonly maxDepth: number; readonly isBushy: boolean }};"
        code = f"""
export type {p_t} =
  | {{ readonly kind: "leaf"; readonly name: string }}
  | {{ readonly kind: "join"; readonly left: {p_t}; readonly right: {p_t} }};

export function {fn_name}(root: {p_t}): {{ readonly maxDepth: number; readonly isBushy: boolean }} {{
  let isBushy = false;
  const depth = (n: {p_t}): number => {{
    if (n.kind === "leaf") return 0;
    if (n.left.kind === "join" && n.right.kind === "join") isBushy = true;
    return 1 + Math.max(depth(n.left), depth(n.right));
  }};
  return {{ maxDepth: depth(root), isBushy }};
}}
"""
        test = f"""
import {{ {fn_name}, type {p_t} }} from "./solution.js";
const leftDeep: {p_t} = {{ kind: "join", left: {{ kind: "join", left: {{ kind: "leaf", name: "a" }}, right: {{ kind: "leaf", name: "b" }} }}, right: {{ kind: "leaf", name: "c" }} }};
assertEq({fn_name}(leftDeep), {{ maxDepth: 2, isBushy: false }});
const bushy: {p_t} = {{ kind: "join", left: {{ kind: "join", left: {{ kind: "leaf", name: "a" }}, right: {{ kind: "leaf", name: "b" }} }}, right: {{ kind: "join", left: {{ kind: "leaf", name: "c" }}, right: {{ kind: "leaf", name: "d" }} }} }};
assertEq({fn_name}(bushy), {{ maxDepth: 2, isBushy: true }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement join-tree analyzer `{fn_name}` computing max join depth and whether any join has two join children (`isBushy`).", api, code, test, idx))
        idx += 1

    # Archetype 6: Flatten nested AND/OR filter conjuncts into canonical list
    for f_t, fn_name in [("CondExpr", "flattenConjuncts"), ("WhereClause", "splitTopConjuncts"), ("FilterClause", "extractAndTerms")]:
        api = f"export type {f_t} = {{ readonly kind: 'cmp'; readonly col: string; readonly val: string }} | {{ readonly kind: 'and'; readonly terms: readonly {f_t}[] }} | {{ readonly kind: 'or'; readonly terms: readonly {f_t}[] }};\nexport function {fn_name}(expr: {f_t}): {f_t}[];"
        code = f"""
export type {f_t} =
  | {{ readonly kind: "cmp"; readonly col: string; readonly val: string }}
  | {{ readonly kind: "and"; readonly terms: readonly {f_t}[] }}
  | {{ readonly kind: "or"; readonly terms: readonly {f_t}[] }};

export function {fn_name}(expr: {f_t}): {f_t}[] {{
  if (expr.kind !== "and") return [expr];
  const out: {f_t}[] = [];
  for (const t of expr.terms) out.push(...{fn_name}(t));
  return out;
}}
"""
        test = f"""
import {{ {fn_name}, type {f_t} }} from "./solution.js";
const e: {f_t} = {{
  kind: "and",
  terms: [
    {{ kind: "and", terms: [{{ kind: "cmp", col: "a", val: "1" }}, {{ kind: "cmp", col: "b", val: "2" }}] }},
    {{ kind: "or", terms: [{{ kind: "cmp", col: "c", val: "3" }}] }},
  ],
}};
assertEq({fn_name}(e).length, 3);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement top-level AND flattener `{fn_name}` preserving OR subtrees intact.", api, code, test, idx))
        idx += 1

    return out


def _build_val_access_policy() -> list[TsSpec]:
    fam = "val_union_access_policy"
    out: list[TsSpec] = []
    idx = 0

    # 6 archetypes x 3 variants = 18 held-out val tasks
    # Archetype 1: Deny-overrides policy combinator (allow | deny | abstain)
    for eff_t, fn_name in [("PolicyVote", "combineDenyOverrides"), ("RuleEffect", "resolveAccessVotes"), ("AuthzDecision", "mergePolicyVotes")]:
        api = f"export type {eff_t} = {{ readonly effect: 'allow'; readonly ruleId: string }} | {{ readonly effect: 'deny'; readonly ruleId: string; readonly reason: string }} | {{ readonly effect: 'abstain' }};\nexport function {fn_name}(votes: readonly {eff_t}[]): {{ readonly allowed: boolean; readonly decidedBy: string }};"
        code = f"""
export type {eff_t} =
  | {{ readonly effect: "allow"; readonly ruleId: string }}
  | {{ readonly effect: "deny"; readonly ruleId: string; readonly reason: string }}
  | {{ readonly effect: "abstain" }};

export function {fn_name}(
  votes: readonly {eff_t}[],
): {{ readonly allowed: boolean; readonly decidedBy: string }} {{
  let firstAllow: string | undefined;
  for (const v of votes) {{
    switch (v.effect) {{
      case "deny":
        return {{ allowed: false, decidedBy: v.ruleId }};
      case "allow":
        if (firstAllow === undefined) firstAllow = v.ruleId;
        break;
      case "abstain":
        break;
    }}
  }}
  if (firstAllow !== undefined) return {{ allowed: true, decidedBy: firstAllow }};
  return {{ allowed: false, decidedBy: "default_deny" }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}([{{ effect: "allow", ruleId: "r1" }}, {{ effect: "deny", ruleId: "r2", reason: "x" }}]), {{ allowed: false, decidedBy: "r2" }});
assertEq({fn_name}([{{ effect: "abstain" }}, {{ effect: "allow", ruleId: "r1" }}]), {{ allowed: true, decidedBy: "r1" }});
assertEq({fn_name}([{{ effect: "abstain" }}]), {{ allowed: false, decidedBy: "default_deny" }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement deny-overrides policy combinator `{fn_name}` defaulting to deny when all rules abstain.", api, code, test, idx))
        idx += 1

    # Archetype 2: ABAC condition AST evaluator (role | owner | ipPrefix | timeWindow | all | any)
    for c_t, fn_name in [("AbacCond", "evalAbacCondition"), ("AccessExpr", "evaluateAccessExpr"), ("GuardPolicy", "checkPolicyAst")]:
        api = f"export type {c_t} = {{ readonly kind: 'role'; readonly role: string }} | {{ readonly kind: 'owner' }} | {{ readonly kind: 'hourRange'; readonly start: number; readonly end: number }} | {{ readonly kind: 'all'; readonly rules: readonly {c_t}[] }} | {{ readonly kind: 'any'; readonly rules: readonly {c_t}[] }};\nexport interface AccessCtx {{ readonly userId: string; readonly ownerId: string; readonly roles: readonly string[]; readonly hour: number; }}\nexport function {fn_name}(cond: {c_t}, ctx: AccessCtx): boolean;"
        code = f"""
export type {c_t} =
  | {{ readonly kind: "role"; readonly role: string }}
  | {{ readonly kind: "owner" }}
  | {{ readonly kind: "hourRange"; readonly start: number; readonly end: number }}
  | {{ readonly kind: "all"; readonly rules: readonly {c_t}[] }}
  | {{ readonly kind: "any"; readonly rules: readonly {c_t}[] }};

export interface AccessCtx {{
  readonly userId: string;
  readonly ownerId: string;
  readonly roles: readonly string[];
  readonly hour: number;
}}

export function {fn_name}(cond: {c_t}, ctx: AccessCtx): boolean {{
  switch (cond.kind) {{
    case "role": return ctx.roles.includes(cond.role);
    case "owner": return ctx.userId === ctx.ownerId;
    case "hourRange": return ctx.hour >= cond.start && ctx.hour < cond.end;
    case "all": return cond.rules.every((r) => {fn_name}(r, ctx));
    case "any": return cond.rules.some((r) => {fn_name}(r, ctx));
  }}
}}
"""
        test = f"""
import {{ {fn_name}, type {c_t} }} from "./solution.js";
const pol: {c_t} = {{
  kind: "any",
  rules: [
    {{ kind: "role", role: "admin" }},
    {{ kind: "all", rules: [{{ kind: "owner" }}, {{ kind: "hourRange", start: 9, end: 17 }}] }},
  ],
}};
assert({fn_name}(pol, {{ userId: "u1", ownerId: "u1", roles: [], hour: 10 }}));
assert(!{fn_name}(pol, {{ userId: "u1", ownerId: "u1", roles: [], hour: 20 }}));
assert({fn_name}(pol, {{ userId: "u2", ownerId: "u1", roles: ["admin"], hour: 20 }}));
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "hard", f"Implement ABAC policy tree evaluator `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 3: Resource scope matcher (exact | prefix | wildcard-segment)
    for sc_t, fn_name in [("ResourceScope", "matchesScopeRule"), ("ArnPattern", "matchResourceRule"), ("TargetMatcher", "evalScopeUnion")]:
        api = f"export type {sc_t} = {{ readonly kind: 'exact'; readonly resource: string }} | {{ readonly kind: 'prefix'; readonly prefix: string }} | {{ readonly kind: 'wildcard'; readonly pattern: string }};\nexport function {fn_name}(rule: {sc_t}, resource: string): boolean;"
        code = f"""
export type {sc_t} =
  | {{ readonly kind: "exact"; readonly resource: string }}
  | {{ readonly kind: "prefix"; readonly prefix: string }}
  | {{ readonly kind: "wildcard"; readonly pattern: string }};

export function {fn_name}(rule: {sc_t}, resource: string): boolean {{
  switch (rule.kind) {{
    case "exact": return resource === rule.resource;
    case "prefix": return resource.startsWith(rule.prefix);
    case "wildcard": {{
      const pSegs = rule.pattern.split(":");
      const rSegs = resource.split(":");
      if (pSegs.length !== rSegs.length) return false;
      return pSegs.every((p, i) => p === "*" || p === rSegs[i]);
    }}
  }}
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assert({fn_name}({{ kind: "wildcard", pattern: "svc:*:read" }}, "svc:billing:read"));
assert(!{fn_name}({{ kind: "wildcard", pattern: "svc:*:read" }}, "svc:billing:write"));
assert({fn_name}({{ kind: "prefix", prefix: "org/" }}, "org/123"));
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement colon-segment resource scope matcher `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 4: Role hierarchy transitive permission expander
    for p_t, fn_name in [("RoleGrant", "expandRolePerms"), ("RbacRule", "resolveEffectivePerms"), ("RoleEntry", "computeInheritedPerms")]:
        api = f"export type {p_t} = {{ readonly kind: 'perm'; readonly perm: string }} | {{ readonly kind: 'inherits'; readonly parentRole: string }};\nexport function {fn_name}(role: string, defs: Readonly<Record<string, readonly {p_t}[]>>): string[];"
        code = f"""
export type {p_t} =
  | {{ readonly kind: "perm"; readonly perm: string }}
  | {{ readonly kind: "inherits"; readonly parentRole: string }};

export function {fn_name}(
  role: string,
  defs: Readonly<Record<string, readonly {p_t}[]>>,
): string[] {{
  const visited = new Set<string>();
  const perms = new Set<string>();
  const walk = (r: string): void => {{
    if (visited.has(r)) return;
    visited.add(r);
    for (const entry of defs[r] ?? []) {{
      if (entry.kind === "perm") perms.add(entry.perm);
      else walk(entry.parentRole);
    }}
  }};
  walk(role);
  return [...perms].sort();
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const defs = {{
  viewer: [{{ kind: "perm" as const, perm: "read" }}],
  editor: [{{ kind: "inherits" as const, parentRole: "viewer" }}, {{ kind: "perm" as const, perm: "write" }}],
  admin: [{{ kind: "inherits" as const, parentRole: "editor" }}, {{ kind: "inherits" as const, parentRole: "admin" }}, {{ kind: "perm" as const, perm: "delete" }}],
}};
assertEq({fn_name}("admin", defs), ["delete", "read", "write"]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "hard", f"Implement cycle-safe RBAC role-inheritance permission resolver `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 5: Quota-rule union evaluator (rate | daily | concurrent | unlimited)
    for q_t, fn_name in [("QuotaLimit", "checkQuotaUsage"), ("UsageRule", "evaluateQuota"), ("CapPolicy", "verifyQuotaPolicy")]:
        api = f"export type {q_t} = {{ readonly kind: 'unlimited' }} | {{ readonly kind: 'daily'; readonly maxCalls: number }} | {{ readonly kind: 'concurrent'; readonly maxActive: number }};\nexport interface UsageStats {{ readonly todayCalls: number; readonly activeNow: number; }}\nexport function {fn_name}(policy: {q_t}, stats: UsageStats): {{ readonly ok: true }} | {{ readonly ok: false; readonly limit: string }};"
        code = f"""
export type {q_t} =
  | {{ readonly kind: "unlimited" }}
  | {{ readonly kind: "daily"; readonly maxCalls: number }}
  | {{ readonly kind: "concurrent"; readonly maxActive: number }};

export interface UsageStats {{
  readonly todayCalls: number;
  readonly activeNow: number;
}}

export function {fn_name}(
  policy: {q_t},
  stats: UsageStats,
): {{ readonly ok: true }} | {{ readonly ok: false; readonly limit: string }} {{
  switch (policy.kind) {{
    case "unlimited": return {{ ok: true }};
    case "daily":
      return stats.todayCalls < policy.maxCalls
        ? {{ ok: true }}
        : {{ ok: false, limit: `daily:${{policy.maxCalls}}` }};
    case "concurrent":
      return stats.activeNow < policy.maxActive
        ? {{ ok: true }}
        : {{ ok: false, limit: `concurrent:${{policy.maxActive}}` }};
  }}
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}({{ kind: "unlimited" }}, {{ todayCalls: 9999, activeNow: 99 }}), {{ ok: true }});
assertEq({fn_name}({{ kind: "daily", maxCalls: 10 }}, {{ todayCalls: 10, activeNow: 0 }}), {{ ok: false, limit: "daily:10" }});
assertEq({fn_name}({{ kind: "concurrent", maxActive: 5 }}, {{ todayCalls: 0, activeNow: 4 }}), {{ ok: true }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement quota policy checker `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 6: Audit-trace policy evaluator returning explanation trace
    for st_t, fn_name in [("PolicyStep", "tracePolicyEval"), ("CheckNode", "explainPolicyDecision"), ("GuardStep", "auditPolicySteps")]:
        api = f"export type {st_t} = {{ readonly id: string; readonly kind: 'require'; readonly ok: boolean }} | {{ readonly id: string; readonly kind: 'forbid'; readonly triggered: boolean }};\nexport function {fn_name}(steps: readonly {st_t}[]): {{ readonly allowed: boolean; readonly trace: string[] }};"
        code = f"""
export type {st_t} =
  | {{ readonly id: string; readonly kind: "require"; readonly ok: boolean }}
  | {{ readonly id: string; readonly kind: "forbid"; readonly triggered: boolean }};

export function {fn_name}(
  steps: readonly {st_t}[],
): {{ readonly allowed: boolean; readonly trace: string[] }} {{
  const trace: string[] = [];
  for (const s of steps) {{
    if (s.kind === "require") {{
      trace.push(`${{s.id}}:${{s.ok ? "pass" : "miss"}}`);
      if (!s.ok) return {{ allowed: false, trace }};
    }} else {{
      trace.push(`${{s.id}}:${{s.triggered ? "blocked" : "clear"}}`);
      if (s.triggered) return {{ allowed: false, trace }};
    }}
  }}
  return {{ allowed: true, trace }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}([
  {{ id: "mfa", kind: "require", ok: true }},
  {{ id: "ban", kind: "forbid", triggered: true }},
  {{ id: "geo", kind: "require", ok: true }},
]), {{ allowed: false, trace: ["mfa:pass", "ban:blocked"] }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement short-circuiting audit-trace evaluator `{fn_name}`.", api, code, test, idx))
        idx += 1

    return out


def build_unions_specs() -> list[TsSpec]:
    specs: list[TsSpec] = []
    specs.extend(_build_ast_eval())
    specs.extend(_build_protocol_fsm())
    specs.extend(_build_schema_validator())
    specs.extend(_build_order_workflow())
    specs.extend(_build_command_cqrs())
    specs.extend(_build_http_routing())
    specs.extend(_build_tree_visitors())
    specs.extend(_build_diagnostic_errors())
    specs.extend(_build_val_query_planner())
    specs.extend(_build_val_access_policy())
    return specs
