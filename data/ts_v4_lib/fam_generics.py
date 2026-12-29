"""Strict generics & type-level utility families for TS-R2 (8 train x 24 + 2 val x 18 = 228 tasks).

Train families (8):
  1. gen_mapped_transforms
  2. gen_conditional_extract
  3. gen_template_literal_paths
  4. gen_typed_event_bus
  5. gen_query_builder
  6. gen_result_monad
  7. gen_option_monad
  8. gen_branded_phantom

Val families (2, strictly held-out):
  9. val_gen_lens_optics
 10. val_gen_di_container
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
    exact_optional: bool = False,
) -> TsSpec:
    return TsSpec(
        task_id=task_id,
        family=family,
        category="strict_generics",
        split=split,
        mode="greenfield",
        difficulty=difficulty,
        description=description,
        api_signature=api_signature,
        reference_files={"src/solution.ts": code.strip() + "\n"},
        test_code=test_code.strip() + "\n",
        exact_optional=exact_optional,
        prompt_variant=prompt_variant,
    )


def _build_mapped_transforms() -> list[TsSpec]:
    fam = "gen_mapped_transforms"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Strongly-typed mapObjectValues (4 variants)
    for t_name, fn_name in [
        ("MappedValues", "mapObjectEntries"),
        ("ProjectedMap", "transformRecordProps"),
        ("RecordMapped", "remapValuesStrict"),
        ("TypedPropMap", "convertRecordValues"),
    ]:
        api = f"export type {t_name}<T extends Record<string, unknown>, R> = {{ [K in keyof T]: R }};\nexport function {fn_name}<T extends Record<string, unknown>, R>(obj: T, fn: <K extends keyof T>(value: T[K], key: K) => R): {t_name}<T, R>;"
        code = f"""
export type {t_name}<T extends Record<string, unknown>, R> = {{
  [K in keyof T]: R;
}};

export function {fn_name}<T extends Record<string, unknown>, R>(
  obj: T,
  fn: <K extends keyof T>(value: T[K], key: K) => R,
): {t_name}<T, R> {{
  const out = {{}} as {t_name}<T, R>;
  for (const key of Object.keys(obj) as Array<keyof T>) {{
    out[key] = fn(obj[key], key);
  }}
  return out;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const res = {fn_name}({{ a: 2, b: 5 }}, (v, k) => `${{String(k)}}=${{Number(v) * 2}}`);
const checkA: string = res.a;
assertEq(checkA, "a=4");
assertEq(res, {{ a: "a=4", b: "b=10" }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement mapped type `{t_name}` and generic helper `{fn_name}` preserving exact literal keys.", api, code, test, idx))
        idx += 1

    # Archetype 2: Strict pickKeys / omitKeys preserving Pick/Omit types (4 variants)
    for mode, t_name, fn_name in [
        ("pick", "PickedSubset", "selectExactKeys"),
        ("omit", "OmittedView", "excludeExactKeys"),
        ("pick", "ProjectedFields", "extractTypedKeys"),
        ("omit", "StrippedRecord", "dropTypedKeys"),
    ]:
        if mode == "pick":
            api = f"export type {t_name}<T, K extends keyof T> = {{ [P in K]: T[P] }};\nexport function {fn_name}<T extends object, const K extends readonly (keyof T)[]>(src: T, keys: K): {t_name}<T, K[number]>;"
            code = f"""
export type {t_name}<T, K extends keyof T> = {{
  [P in K]: T[P];
}};

export function {fn_name}<T extends object, const K extends readonly (keyof T)[]>(
  src: T,
  keys: K,
): {t_name}<T, K[number]> {{
  const out = {{}} as {t_name}<T, K[number]>;
  for (const k of keys) {{
    out[k] = src[k];
  }}
  return out;
}}
"""
            test = f"""
import {{ {fn_name} }} from "./solution.js";
const row = {{ id: 7, title: "ok", secret: "x" }};
const sub = {fn_name}(row, ["id", "title"]);
const id: number = sub.id;
const title: string = sub.title;
assertEq([id, title], [7, "ok"]);
assertEq(Object.keys(sub).sort(), ["id", "title"]);
"""
        else:
            api = f"export type {t_name}<T, K extends keyof T> = {{ [P in Exclude<keyof T, K>]: T[P] }};\nexport function {fn_name}<T extends object, const K extends readonly (keyof T)[]>(src: T, keys: K): {t_name}<T, K[number]>;"
            code = f"""
export type {t_name}<T, K extends keyof T> = {{
  [P in Exclude<keyof T, K>]: T[P];
}};

export function {fn_name}<T extends object, const K extends readonly (keyof T)[]>(
  src: T,
  keys: K,
): {t_name}<T, K[number]> {{
  const drop = new Set<PropertyKey>(keys);
  const out = {{}} as {t_name}<T, K[number]>;
  for (const k of Object.keys(src) as Array<keyof T>) {{
    if (!drop.has(k)) {{
      const kept = k as Exclude<keyof T, K[number]>;
      out[kept] = src[kept];
    }}
  }}
  return out;
}}
"""
            test = f"""
import {{ {fn_name} }} from "./solution.js";
const row = {{ id: 7, title: "ok", secret: "x" }};
const sub = {fn_name}(row, ["secret"]);
const id: number = sub.id;
assertEq(id, 7);
assertEq(sub, {{ id: 7, title: "ok" }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{t_name}` and `{fn_name}` using mapped types and `const` tuple key inference.", api, code, test, idx))
        idx += 1

    # Archetype 3: Key-remapping mapped type with prefix (`as \`${P}${K}\``) (4 variants)
    for t_name, fn_name, sep in [
        ("PrefixedKeys", "prefixRecordKeys", "_"),
        ("NamespacedObj", "namespaceKeys", ":"),
        ("TaggedFields", "prependKeyTag", "."),
        ("ScopedProps", "scopeRecordKeys", "-"),
    ]:
        api = f"export type {t_name}<T extends Record<string, unknown>, P extends string> = {{ [K in keyof T & string as `${{P}}{sep}${{K}}`]: T[K] }};\nexport function {fn_name}<T extends Record<string, unknown>, const P extends string>(obj: T, prefix: P): {t_name}<T, P>;"
        code = f"""
export type {t_name}<T extends Record<string, unknown>, P extends string> = {{
  [K in keyof T & string as `${{P}}{sep}${{K}}`]: T[K];
}};

export function {fn_name}<T extends Record<string, unknown>, const P extends string>(
  obj: T,
  prefix: P,
): {t_name}<T, P> {{
  const result: Record<string, unknown> = {{}};
  for (const [k, v] of Object.entries(obj)) {{
    result[`${{prefix}}{sep}${{k}}`] = v;
  }}
  return result as {t_name}<T, P>;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const out = {fn_name}({{ host: "db", port: 5432 }}, "pg");
const h: string = out["pg{sep}host"];
const p: number = out["pg{sep}port"];
assertEq([h, p], ["db", 5432]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement template-literal key-remapping type `{t_name}` and runtime helper `{fn_name}` joining prefix and keys with `{sep}`.", api, code, test, idx))
        idx += 1

    # Archetype 4: Invert string-literal record (`Record<K, V>` -> `Record<V, K>`) (4 variants)
    for t_name, fn_name in [
        ("InvertedMap", "invertStringRecord"),
        ("SwappedDict", "flipBijectiveMap"),
        ("ReverseLookup", "buildReverseDict"),
        ("DualKeyMap", "transposeStringMap"),
    ]:
        api = f"export type {t_name}<T extends Record<string, string>> = {{ [K in keyof T as T[K]]: K }};\nexport function {fn_name}<const T extends Record<string, string>>(map: T): {t_name}<T>;"
        code = f"""
export type {t_name}<T extends Record<string, string>> = {{
  [K in keyof T as T[K]]: K;
}};

export function {fn_name}<const T extends Record<string, string>>(map: T): {t_name}<T> {{
  const seen = new Set<string>();
  const out: Record<string, string> = {{}};
  for (const [k, v] of Object.entries(map)) {{
    if (seen.has(v)) throw new Error(`Duplicate value cannot be inverted: ${{v}}`);
    seen.add(v);
    out[v] = k;
  }}
  return out as {t_name}<T>;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const inv = {fn_name}({{ ok: "200", missing: "404" }});
const k: "ok" = inv["200"];
assertEq(k, "ok");
assertEq(inv, {{ "200": "ok", "404": "missing" }});
let threw = false;
try {{ {fn_name}({{ a: "dup", b: "dup" }}); }} catch {{ threw = true; }}
assert(threw);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{t_name}` and `{fn_name}` inverting a bijective string record while throwing on duplicate values.", api, code, test, idx))
        idx += 1

    # Archetype 5: DeepReadonly recursive mapped type + runtime deepFreeze (4 variants)
    for t_name, fn_name in [
        ("ImmutableDeep", "deepFreezeValue"),
        ("FrozenGraph", "freezeRecursively"),
        ("DeepConst", "lockObjectTree"),
        ("ReadonlyTree", "sealDeepReadonly"),
    ]:
        api = f"export type {t_name}<T> = T extends (...args: never[]) => unknown ? T : T extends readonly (infer U)[] ? readonly {t_name}<U>[] : T extends object ? {{ readonly [K in keyof T]: {t_name}<T[K]> }} : T;\nexport function {fn_name}<T>(value: T): {t_name}<T>;"
        code = f"""
export type {t_name}<T> = T extends (...args: never[]) => unknown
  ? T
  : T extends readonly (infer U)[]
    ? readonly {t_name}<U>[]
    : T extends object
      ? {{ readonly [K in keyof T]: {t_name}<T[K]> }}
      : T;

export function {fn_name}<T>(value: T): {t_name}<T> {{
  if (value === null || typeof value !== "object") {{
    return value as {t_name}<T>;
  }}
  const visited = new WeakSet<object>();
  const walk = (node: unknown): void => {{
    if (node === null || typeof node !== "object") return;
    if (visited.has(node)) return;
    visited.add(node);
    if (Array.isArray(node)) {{
      for (const item of node) walk(item);
    }} else {{
      for (const v of Object.values(node as Record<string, unknown>)) walk(v);
    }}
    Object.freeze(node);
  }};
  walk(value);
  return value as {t_name}<T>;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const cfg = {fn_name}({{ db: {{ hosts: ["a", "b"], port: 5432 }} }});
assert(Object.isFrozen(cfg));
assert(Object.isFrozen(cfg.db));
assert(Object.isFrozen(cfg.db.hosts));
const port: number = cfg.db.port;
assertEq(port, 5432);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement recursive mapped type `{t_name}<T>` and cycle-safe runtime deep-freezer `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 6: Merge default config preserving exact required output type (4 variants)
    for t_name, fn_name in [
        ("ResolvedDefaults", "applyTypedDefaults"),
        ("HydratedConfig", "fillMissingProps"),
        ("CompletedSpec", "mergeWithDefaults"),
        ("FullSettings", "resolvePartialConfig"),
    ]:
        api = f"export type {t_name}<T extends Record<string, unknown>> = {{ readonly [K in keyof T]-?: Exclude<T[K], undefined> }};\nexport function {fn_name}<T extends Record<string, unknown>>(defaults: T, overrides: Partial<T>): {t_name}<T>;"
        code = f"""
export type {t_name}<T extends Record<string, unknown>> = {{
  readonly [K in keyof T]-?: Exclude<T[K], undefined>;
}};

export function {fn_name}<T extends Record<string, unknown>>(
  defaults: T,
  overrides: Partial<T>,
): {t_name}<T> {{
  const out: Record<string, unknown> = {{ ...defaults }};
  for (const key of Object.keys(defaults)) {{
    const ov = overrides[key as keyof T];
    if (ov !== undefined) {{
      out[key] = ov;
    }}
  }}
  return out as {t_name}<T>;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const cfg = {fn_name}({{ retries: 3, prefix: "app", enabled: true }}, {{ retries: 0, prefix: "", enabled: undefined }});
assertEq(cfg, {{ retries: 0, prefix: "", enabled: true }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{t_name}` and `{fn_name}` overriding defaults only when override values are not `undefined` (preserving `0`, `''`, and `false`).", api, code, test, idx))
        idx += 1

    return out


def _build_conditional_extract() -> list[TsSpec]:
    fam = "gen_conditional_extract"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Recursive array flattener with conditional `DeepElem<T>` type (4 variants)
    for t_name, fn_name in [
        ("FlatElement", "flattenDeepTyped"),
        ("LeafItem", "unwrapNestedArrays"),
        ("RecursiveElem", "collapseArrayDepth"),
        ("InnerValue", "flattenArbitraryNesting"),
    ]:
        api = f"export type {t_name}<T> = T extends readonly (infer U)[] ? {t_name}<U> : T;\nexport function {fn_name}<T>(input: readonly T[]): {t_name}<T>[];"
        code = f"""
export type {t_name}<T> = T extends readonly (infer U)[] ? {t_name}<U> : T;

export function {fn_name}<T>(input: readonly T[]): {t_name}<T>[] {{
  const out: {t_name}<T>[] = [];
  const stack: unknown[] = [...input].reverse();
  while (stack.length > 0) {{
    const cur = stack.pop();
    if (Array.isArray(cur)) {{
      for (let i = cur.length - 1; i >= 0; i--) stack.push(cur[i]);
    }} else {{
      out.push(cur as {t_name}<T>);
    }}
  }}
  return out;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const flat = {fn_name}([1, [2, [3, 4]], 5] as const);
const first: number | undefined = flat[0];
assertEq(first, 1);
assertEq(flat, [1, 2, 3, 4, 5]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement conditional type `{t_name}<T>` and iterative deep flattener `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 2: Type-guard partitioner splitting `T[]` into `[S[], Exclude<T, S>[]]` (4 variants)
    for t_name, fn_name in [
        ("GuardSplit", "partitionWithGuard"),
        ("NarrowedPair", "splitByPredicate"),
        ("BifurcatedList", "separateByTypeGuard"),
        ("TypedPartition", "divideWithTypeGuard"),
    ]:
        api = f"export interface {t_name}<A, B> {{ readonly matched: A[]; readonly rest: B[]; }}\nexport function {fn_name}<T, S extends T>(items: readonly T[], guard: (item: T) => item is S): {t_name}<S, Exclude<T, S>>;"
        code = f"""
export interface {t_name}<A, B> {{
  readonly matched: A[];
  readonly rest: B[];
}}

export function {fn_name}<T, S extends T>(
  items: readonly T[],
  guard: (item: T) => item is S,
): {t_name}<S, Exclude<T, S>> {{
  const matched: S[] = [];
  const rest: Exclude<T, S>[] = [];
  for (const item of items) {{
    if (guard(item)) matched.push(item);
    else rest.push(item as Exclude<T, S>);
  }}
  return {{ matched, rest }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const mixed: Array<string | number> = ["a", 1, "b", 2];
const split = {fn_name}(mixed, (x): x is string => typeof x === "string");
const s: string[] = split.matched;
const n: number[] = split.rest;
assertEq(s, ["a", "b"]);
assertEq(n, [1, 2]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{t_name}` and `{fn_name}` narrowing both `matched` and `rest` via `Exclude<T, S>`.", api, code, test, idx))
        idx += 1

    # Archetype 3: Extract properties matching value type `KeysOfValueType<T, V>` (4 variants)
    for t_name, fn_name, target_desc in [
        ("KeysMatching", "pickByValueGuard", "Extract subset of keys whose values satisfy a type-guard predicate."),
        ("TypedKeyFilter", "filterPropsByType", "Filter object properties by a runtime type guard and type the output using `KeysMatching`."),
        ("ValueMatchedKeys", "collectTypedProps", "Select all keys of `T` whose values match `guard`, preserving exact property types."),
        ("NarrowedRecord", "extractPropsOfType", "Return a new object containing only entries matching a type guard with narrowed key type."),
    ]:
        api = f"export type {t_name}<T, V> = {{ [K in keyof T]: T[K] extends V ? K : never }}[keyof T];\nexport function {fn_name}<T extends Record<string, unknown>, V>(obj: T, guard: (v: unknown) => v is V): Pick<T, {t_name}<T, V>>;"
        code = f"""
export type {t_name}<T, V> = {{
  [K in keyof T]: T[K] extends V ? K : never;
}}[keyof T];

export function {fn_name}<T extends Record<string, unknown>, V>(
  obj: T,
  guard: (v: unknown) => v is V,
): Pick<T, {t_name}<T, V>> {{
  const out: Record<string, unknown> = {{}};
  for (const [k, v] of Object.entries(obj)) {{
    if (guard(v)) out[k] = v;
  }}
  return out as Pick<T, {t_name}<T, V>>;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const sample = {{ id: 1, name: "k", score: 99, active: true }};
const nums = {fn_name}(sample, (v): v is number => typeof v === "number");
const id: number = nums.id;
const sc: number = nums.score;
assertEq([id, sc], [1, 99]);
assertEq(Object.keys(nums).sort(), ["id", "score"]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement conditional key-filter type `{t_name}` and `{fn_name}`. {target_desc}", api, code, test, idx))
        idx += 1

    # Archetype 4: Tuple zip preserving exact tuple element types (4 variants)
    for t_name, fn_name in [
        ("ZippedTuples", "zipExactTuples"),
        ("PairedTuple", "pairFixedTuples"),
        ("TupleZipResult", "combineParallelTuples"),
        ("AlignedPairs", "zipLengthMatched"),
    ]:
        api = f"export type {t_name}<A extends readonly unknown[], B extends readonly unknown[]> = A extends readonly [infer AH, ...infer AT] ? (B extends readonly [infer BH, ...infer BT] ? [readonly [AH, BH], ...{t_name}<AT, BT>] : []) : [];\nexport function {fn_name}<const A extends readonly unknown[], const B extends readonly unknown[]>(a: A, b: B): {t_name}<A, B>;"
        code = f"""
export type {t_name}<
  A extends readonly unknown[],
  B extends readonly unknown[],
> = A extends readonly [infer AH, ...infer AT]
  ? B extends readonly [infer BH, ...infer BT]
    ? [readonly [AH, BH], ...{t_name}<AT, BT>]
    : []
  : [];

export function {fn_name}<
  const A extends readonly unknown[],
  const B extends readonly unknown[],
>(a: A, b: B): {t_name}<A, B> {{
  const len = Math.min(a.length, b.length);
  const res: Array<readonly [unknown, unknown]> = [];
  for (let i = 0; i < len; i++) {{
    res.push([a[i], b[i]]);
  }}
  return res as {t_name}<A, B>;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const z = {fn_name}(["a", 1, true], [10, "x"]);
const firstPair: readonly ["a", 10] = z[0];
const secondPair: readonly [1, "x"] = z[1];
assertEq(firstPair, ["a", 10]);
assertEq(secondPair, [1, "x"]);
assertEq(z.length, 2);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement recursive tuple conditional type `{t_name}` and `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 5: Discriminated union variant extractor via `Extract<U, { type: K }>` (4 variants)
    for t_name, fn_name, disc in [
        ("VariantByKind", "filterByKind", "kind"),
        ("BranchByTag", "selectTaggedItems", "tag"),
        ("MatchedVariant", "collectByDiscriminant", "type"),
        ("VariantSubset", "extractUnionBranch", "op"),
    ]:
        api = f"export type {t_name}<U extends {{ readonly {disc}: string }}, K extends U['{disc}']> = Extract<U, {{ readonly {disc}: K }}>;\nexport function {fn_name}<U extends {{ readonly {disc}: string }}, K extends U['{disc}']>(items: readonly U[], key: K): {t_name}<U, K>[];"
        code = f"""
export type {t_name}<
  U extends {{ readonly {disc}: string }},
  K extends U["{disc}"],
> = Extract<U, {{ readonly {disc}: K }}>;

export function {fn_name}<
  U extends {{ readonly {disc}: string }},
  K extends U["{disc}"],
>(items: readonly U[], key: K): {t_name}<U, K>[] {{
  const out: {t_name}<U, K>[] = [];
  for (const item of items) {{
    if (item.{disc} === key) {{
      out.push(item as {t_name}<U, K>);
    }}
  }}
  return out;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
type Ev = {{ readonly {disc}: "add"; readonly n: number }} | {{ readonly {disc}: "msg"; readonly text: string }};
const list: Ev[] = [{{ {disc}: "add", n: 3 }}, {{ {disc}: "msg", text: "hi" }}, {{ {disc}: "add", n: 4 }}];
const adds = {fn_name}(list, "add");
const sum = adds.reduce((acc, e) => acc + e.n, 0);
assertEq(sum, 7);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{t_name}` and `{fn_name}` filtering a union on discriminant `{disc}` with exact `Extract` return typing.", api, code, test, idx))
        idx += 1

    # Archetype 6: Infer return & parameter wrapper (memoize single-arg typed fn) (4 variants)
    for t_name, fn_name in [
        ("FnParam", "memoizeUnary"),
        ("UnaryArg", "cacheTypedFn"),
        ("InputOf", "wrapWithMapCache"),
        ("ArgExtract", "memoizeStrict"),
    ]:
        api = f"export type {t_name}<F> = F extends (arg: infer A) => unknown ? A : never;\nexport type ReturnOf<F> = F extends (arg: never) => infer R ? R : never;\nexport function {fn_name}<A, R>(fn: (arg: A) => R): (arg: A) => R;"
        code = f"""
export type {t_name}<F> = F extends (arg: infer A) => unknown ? A : never;
export type ReturnOf<F> = F extends (arg: never) => infer R ? R : never;

export function {fn_name}<A, R>(fn: (arg: A) => R): (arg: A) => R {{
  const cache = new Map<A, R>();
  return (arg: A): R => {{
    if (cache.has(arg)) {{
      return cache.get(arg) as R;
    }}
    const computed = fn(arg);
    cache.set(arg, computed);
    return computed;
  }};
}}
"""
        test = f"""
import {{ {fn_name}, type {t_name}, type ReturnOf }} from "./solution.js";
let calls = 0;
const dbl = (x: number): string => {{ calls++; return `v${{x * 2}}`; }};
const m = {fn_name}(dbl);
const argCheck: {t_name}<typeof dbl> = 5;
const retCheck: ReturnOf<typeof dbl> = m(argCheck);
assertEq(retCheck, "v10");
assertEq(m(5), "v10");
assertEq(calls, 1);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement conditional `infer` utilities `{t_name}`, `ReturnOf`, and Map-backed typed memoizer `{fn_name}`.", api, code, test, idx))
        idx += 1

    return out


def _build_template_literal_paths() -> list[TsSpec]:
    fam = "gen_template_literal_paths"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Extract `:param` names from URL route template literal type (4 variants)
    for t_name, fn_name in [
        ("RouteParams", "matchRouteTemplate"),
        ("PathParamRecord", "parseColonRoute"),
        ("UrlVars", "extractRouteVars"),
        ("SegmentParams", "decodeRoutePath"),
    ]:
        api = f"export type {t_name}<P extends string> = P extends `${{string}}:${{infer Param}}/${{infer Rest}}` ? {{ [K in Param | keyof {t_name}<`/${{Rest}}`>]: string }} : P extends `${{string}}:${{infer Param}}` ? {{ [K in Param]: string }} : Record<never, never>;\nexport function {fn_name}<const P extends string>(pattern: P, actual: string): {t_name}<P> | null;"
        code = f"""
export type {t_name}<P extends string> =
  P extends `${{string}}:${{infer Param}}/${{infer Rest}}`
    ? {{ [K in Param | keyof {t_name}<`/${{Rest}}`>]: string }}
    : P extends `${{string}}:${{infer Param}}`
      ? {{ [K in Param]: string }}
      : Record<never, never>;

export function {fn_name}<const P extends string>(
  pattern: P,
  actual: string,
): {t_name}<P> | null {{
  const pParts = pattern.split("/").filter((s) => s.length > 0);
  const aParts = actual.split("/").filter((s) => s.length > 0);
  if (pParts.length !== aParts.length) return null;
  const out: Record<string, string> = {{}};
  for (let i = 0; i < pParts.length; i++) {{
    const pp = pParts[i];
    const ap = aParts[i];
    if (pp === undefined || ap === undefined) return null;
    if (pp.startsWith(":")) {{
      if (ap.length === 0) return null;
      out[pp.slice(1)] = ap;
    }} else if (pp !== ap) {{
      return null;
    }}
  }}
  return out as {t_name}<P>;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const m = {fn_name}("/orgs/:orgId/repos/:repo", "/orgs/acme/repos/knurl");
assert(m !== null);
const org: string = m.orgId;
const repo: string = m.repo;
assertEq([org, repo], ["acme", "knurl"]);
assertEq({fn_name}("/orgs/:orgId/repos/:repo", "/users/1"), null);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement template-literal route parser type `{t_name}<P>` and matcher `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 2: Type-safe route formatter (`formatRoute("/u/:id", { id: "7" })`) (4 variants)
    for t_name, fn_name in [
        ("TemplateVars", "formatRouteUrl"),
        ("PathInputs", "buildTypedPath"),
        ("SlugParams", "interpolateRoute"),
        ("HrefParams", "compileRoutePattern"),
    ]:
        api = f"export type {t_name}<P extends string> = P extends `${{string}}:${{infer Param}}/${{infer Rest}}` ? {{ [K in Param | keyof {t_name}<`/${{Rest}}`>]: string | number }} : P extends `${{string}}:${{infer Param}}` ? {{ [K in Param]: string | number }} : Record<never, never>;\nexport function {fn_name}<const P extends string>(pattern: P, params: {t_name}<P>): string;"
        code = f"""
export type {t_name}<P extends string> =
  P extends `${{string}}:${{infer Param}}/${{infer Rest}}`
    ? {{ [K in Param | keyof {t_name}<`/${{Rest}}`>]: string | number }}
    : P extends `${{string}}:${{infer Param}}`
      ? {{ [K in Param]: string | number }}
      : Record<never, never>;

export function {fn_name}<const P extends string>(
  pattern: P,
  params: {t_name}<P>,
): string {{
  const dict = params as Record<string, string | number>;
  return pattern.replace(/:([A-Za-z_][A-Za-z0-9_]*)/g, (_m, key: string) => {{
    const val = dict[key];
    if (val === undefined) throw new Error(`Missing route param: ${{key}}`);
    return encodeURIComponent(String(val));
  }});
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const url = {fn_name}("/teams/:team/items/:id", {{ team: "core", id: 42 }});
assertEq(url, "/teams/core/items/42");
const enc = {fn_name}("/search/:q", {{ q: "a b" }});
assertEq(enc, "/search/a%20b");
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{t_name}` and `{fn_name}` with URI-encoded parameter substitution.", api, code, test, idx))
        idx += 1

    # Archetype 3: Type-safe dot-path getter (`getByPath(obj, "a.b.c")`) (4 variants)
    for t_name, fn_name in [
        ("PathValue", "getNestedByPath"),
        ("DeepProp", "readDotPath"),
        ("PropAtPath", "resolveDotPath"),
        ("LeafAtPath", "lookupNestedPath"),
    ]:
        api = f"export type {t_name}<T, P extends string> = P extends `${{infer Head}}.${{infer Tail}}` ? (Head extends keyof T ? {t_name}<T[Head], Tail> : never) : (P extends keyof T ? T[P] : never);\nexport function {fn_name}<T extends Record<string, unknown>, const P extends string>(obj: T, path: P): {t_name}<T, P>;"
        code = f"""
export type {t_name}<T, P extends string> =
  P extends `${{infer Head}}.${{infer Tail}}`
    ? Head extends keyof T
      ? {t_name}<T[Head], Tail>
      : never
    : P extends keyof T
      ? T[P]
      : never;

export function {fn_name}<T extends Record<string, unknown>, const P extends string>(
  obj: T,
  path: P,
): {t_name}<T, P> {{
  const parts = path.split(".");
  let cur: unknown = obj;
  for (const part of parts) {{
    if (cur === null || typeof cur !== "object" || !(part in cur)) {{
      throw new Error(`Invalid path segment: ${{part}}`);
    }}
    cur = (cur as Record<string, unknown>)[part];
  }}
  return cur as {t_name}<T, P>;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const state = {{ server: {{ tls: {{ port: 8443, enabled: true }} }} }};
const port: number = {fn_name}(state, "server.tls.port");
const en: boolean = {fn_name}(state, "server.tls.enabled");
assertEq([port, en], [8443, true]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement recursive template-literal path lookup type `{t_name}<T, P>` and runtime getter `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 4: Split template literal string (`Split<"a.b.c", ".">`) (4 variants)
    for t_name, fn_name, delim in [
        ("SplitTuple", "splitByDot", "."),
        ("PathTokens", "splitSlashTuple", "/"),
        ("ColonParts", "splitColonTuple", ":"),
        ("DashSegments", "splitDashTuple", "-"),
    ]:
        api = f"export type {t_name}<S extends string, D extends string> = S extends `${{infer Head}}${{D}}${{infer Tail}}` ? [Head, ...{t_name}<Tail, D>] : [S];\nexport function {fn_name}<const S extends string>(input: S): {t_name}<S, '{delim}'>;"
        code = f"""
export type {t_name}<S extends string, D extends string> =
  S extends `${{infer Head}}${{D}}${{infer Tail}}`
    ? [Head, ...{t_name}<Tail, D>]
    : [S];

export function {fn_name}<const S extends string>(input: S): {t_name}<S, "{delim}"> {{
  return input.split("{delim}") as {t_name}<S, "{delim}">;
}}
"""
        sample = f"alpha{delim}beta{delim}gamma"
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const parts = {fn_name}("{sample}");
const a: "alpha" = parts[0];
const b: "beta" = parts[1];
const c: "gamma" = parts[2];
assertEq([a, b, c], ["alpha", "beta", "gamma"]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement template-literal splitter type `{t_name}` and `{fn_name}` on delimiter `{delim}`.", api, code, test, idx))
        idx += 1

    # Archetype 5: Parse typed event topic `domain:action` (4 variants)
    for t_name, fn_name, sep in [
        ("ParsedTopic", "parseEventTopic", ":"),
        ("ChannelRef", "splitChannelKey", "."),
        ("ScopedAction", "decodeCommandTag", "/"),
        ("MetricName", "parseMetricKey", "_"),
    ]:
        api = f"export type {t_name}<S extends string> = S extends `${{infer Domain}}{sep}${{infer Action}}` ? {{ readonly domain: Domain; readonly action: Action }} : never;\nexport function {fn_name}<const S extends `${{string}}{sep}${{string}}`>(topic: S): {t_name}<S>;"
        code = f"""
export type {t_name}<S extends string> =
  S extends `${{infer Domain}}{sep}${{infer Action}}`
    ? {{ readonly domain: Domain; readonly action: Action }}
    : never;

export function {fn_name}<const S extends `${{string}}{sep}${{string}}`>(topic: S): {t_name}<S> {{
  const idx = topic.indexOf("{sep}");
  const domain = topic.slice(0, idx);
  const action = topic.slice(idx + 1);
  return {{ domain, action }} as {t_name}<S>;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const parsed = {fn_name}("billing{sep}charged");
const d: "billing" = parsed.domain;
const a: "charged" = parsed.action;
assertEq([d, a], ["billing", "charged"]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{t_name}` and `{fn_name}` splitting a template-constrained string on `{sep}`.", api, code, test, idx))
        idx += 1

    # Archetype 6: Strip prefix from keys via template-literal key remapping (4 variants)
    for t_name, fn_name in [
        ("UnprefixedEnv", "extractEnvGroup"),
        ("StrippedMap", "pickPrefixedStrip"),
        ("LocalConfig", "slicePrefixKeys"),
        ("SubNamespace", "unwrapPrefixProps"),
    ]:
        api = f"export type {t_name}<T extends Record<string, unknown>, P extends string> = {{ [K in keyof T & string as K extends `${{P}}${{infer Rest}}` ? Rest : never]: T[K] }};\nexport function {fn_name}<T extends Record<string, unknown>, const P extends string>(src: T, prefix: P): {t_name}<T, P>;"
        code = f"""
export type {t_name}<T extends Record<string, unknown>, P extends string> = {{
  [K in keyof T & string as K extends `${{P}}${{infer Rest}}` ? Rest : never]: T[K];
}};

export function {fn_name}<T extends Record<string, unknown>, const P extends string>(
  src: T,
  prefix: P,
): {t_name}<T, P> {{
  const out: Record<string, unknown> = {{}};
  for (const [k, v] of Object.entries(src)) {{
    if (k.startsWith(prefix)) {{
      out[k.slice(prefix.length)] = v;
    }}
  }}
  return out as {t_name}<T, P>;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const env = {{ APP_PORT: 8080, APP_HOST: "localhost", OTHER: "ignore" }};
const app = {fn_name}(env, "APP_");
const port: number = app.PORT;
const host: string = app.HOST;
assertEq([port, host], [8080, "localhost"]);
assertEq(Object.keys(app).sort(), ["HOST", "PORT"]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{t_name}` and `{fn_name}` selecting only keys starting with `prefix` and stripping that prefix at both type and runtime level.", api, code, test, idx))
        idx += 1

    return out


def _build_typed_event_bus() -> list[TsSpec]:
    fam = "gen_typed_event_bus"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Strongly-typed EventBus with on/off/emit + unsubscribe closure (4 variants)
    for cls_name, method_sub in [
        ("TypedEventHub", "on"),
        ("StrictSignalBus", "subscribe"),
        ("ChannelEventBus", "listen"),
        ("EventMapDispatcher", "on"),
    ]:
        api = f"export type EventListener<P> = (payload: P) => void;\nexport class {cls_name}<M extends Record<string, unknown>> {{ {method_sub}<K extends keyof M>(event: K, fn: EventListener<M[K]>): () => void; emit<K extends keyof M>(event: K, payload: M[K]): number; listenerCount<K extends keyof M>(event: K): number; }}"
        code = f"""
export type EventListener<P> = (payload: P) => void;

export class {cls_name}<M extends Record<string, unknown>> {{
  private readonly handlers = new Map<keyof M, Set<EventListener<never>>>();

  {method_sub}<K extends keyof M>(event: K, fn: EventListener<M[K]>): () => void {{
    let set = this.handlers.get(event);
    if (!set) {{
      set = new Set();
      this.handlers.set(event, set);
    }}
    const ref = fn as EventListener<never>;
    set.add(ref);
    return () => {{
      set?.delete(ref);
      if (set && set.size === 0) this.handlers.delete(event);
    }};
  }}

  emit<K extends keyof M>(event: K, payload: M[K]): number {{
    const set = this.handlers.get(event);
    if (!set) return 0;
    const snapshot = [...set] as Array<EventListener<M[K]>>;
    for (const fn of snapshot) fn(payload);
    return snapshot.length;
  }}

  listenerCount<K extends keyof M>(event: K): number {{
    return this.handlers.get(event)?.size ?? 0;
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
type EvMap = {{ login: {{ user: string }}; tick: number }};
const bus = new {cls_name}<EvMap>();
const seen: string[] = [];
const unsub = bus.{method_sub}("login", (p) => seen.push(p.user));
assertEq(bus.listenerCount("login"), 1);
assertEq(bus.emit("login", {{ user: "ada" }}), 1);
unsub();
assertEq(bus.emit("login", {{ user: "bob" }}), 0);
assertEq(seen, ["ada"]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement strongly-typed event bus `{cls_name}<M>` with `{method_sub}` returning an unsubscribe function, `emit`, and `listenerCount`.", api, code, test, idx))
        idx += 1

    # Archetype 2: Once-listener + waitFor(event) Promise emitter (4 variants)
    for cls_name in ["OnceTypedBus", "AwaitableEventBus", "PromiseEventHub", "OneShotEmitter"]:
        api = f"export class {cls_name}<M extends Record<string, unknown>> {{ on<K extends keyof M>(event: K, fn: (p: M[K]) => void): () => void; once<K extends keyof M>(event: K, fn: (p: M[K]) => void): () => void; waitFor<K extends keyof M>(event: K): Promise<M[K]>; emit<K extends keyof M>(event: K, payload: M[K]): void; }}"
        code = f"""
export class {cls_name}<M extends Record<string, unknown>> {{
  private readonly map = new Map<keyof M, Set<(p: never) => void>>();

  on<K extends keyof M>(event: K, fn: (p: M[K]) => void): () => void {{
    let set = this.map.get(event);
    if (!set) {{
      set = new Set();
      this.map.set(event, set);
    }}
    const wrapped = fn as (p: never) => void;
    set.add(wrapped);
    return () => {{
      set?.delete(wrapped);
    }};
  }}

  once<K extends keyof M>(event: K, fn: (p: M[K]) => void): () => void {{
    const off = this.on(event, (p) => {{
      off();
      fn(p);
    }});
    return off;
  }}

  waitFor<K extends keyof M>(event: K): Promise<M[K]> {{
    return new Promise<M[K]>((resolve) => {{
      this.once(event, (payload) => resolve(payload));
    }});
  }}

  emit<K extends keyof M>(event: K, payload: M[K]): void {{
    const set = this.map.get(event);
    if (!set) return;
    for (const fn of [...set] as Array<(p: M[K]) => void>) {{
      fn(payload);
    }}
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
type M = {{ ready: number; close: string }};
async function main() {{
  const bus = new {cls_name}<M>();
  let onceCalls = 0;
  bus.once("ready", () => {{ onceCalls++; }});
  const waited = bus.waitFor("ready");
  bus.emit("ready", 7);
  bus.emit("ready", 8);
  assertEq(await waited, 7);
  assertEq(onceCalls, 1);
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{cls_name}<M>` supporting `on`, `once`, `waitFor`, and `emit`.", api, code, test, idx))
        idx += 1

    # Archetype 3: Replay-last-event typed bus (4 variants)
    for cls_name in ["ReplayEventBus", "StickyTopicBus", "StatefulEventHub", "LastValueBus"]:
        api = f"export class {cls_name}<M extends Record<string, unknown>> {{ emit<K extends keyof M>(event: K, payload: M[K]): void; subscribe<K extends keyof M>(event: K, fn: (p: M[K]) => void, replayLast?: boolean): () => void; last<K extends keyof M>(event: K): M[K] | undefined; }}"
        code = f"""
export class {cls_name}<M extends Record<string, unknown>> {{
  private readonly subs = new Map<keyof M, Set<(p: never) => void>>();
  private readonly latest = new Map<keyof M, unknown>();

  emit<K extends keyof M>(event: K, payload: M[K]): void {{
    this.latest.set(event, payload);
    const set = this.subs.get(event);
    if (!set) return;
    for (const fn of [...set] as Array<(p: M[K]) => void>) fn(payload);
  }}

  subscribe<K extends keyof M>(
    event: K,
    fn: (p: M[K]) => void,
    replayLast = false,
  ): () => void {{
    let set = this.subs.get(event);
    if (!set) {{
      set = new Set();
      this.subs.set(event, set);
    }}
    const wrapped = fn as (p: never) => void;
    set.add(wrapped);
    if (replayLast && this.latest.has(event)) {{
      fn(this.latest.get(event) as M[K]);
    }}
    return () => {{
      set?.delete(wrapped);
    }};
  }}

  last<K extends keyof M>(event: K): M[K] | undefined {{
    return this.latest.get(event) as M[K] | undefined;
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
type M = {{ status: "up" | "down"; count: number }};
const b = new {cls_name}<M>();
b.emit("status", "up");
const seen: string[] = [];
const off = b.subscribe("status", (s) => seen.push(s), true);
b.emit("status", "down");
off();
assertEq(seen, ["up", "down"]);
assertEq(b.last("status"), "down");
assertEq(b.last("count"), undefined);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{cls_name}<M>` storing the last payload per event and optionally replaying it on subscribe.", api, code, test, idx))
        idx += 1

    # Archetype 4: Async sequential & parallel typed event emitter (4 variants)
    for cls_name, sequential in [
        ("AsyncSerialBus", True),
        ("AsyncParallelBus", False),
        ("OrderedAsyncHub", True),
        ("ConcurrentEventHub", False),
    ]:
        mode_desc = "sequentially in registration order" if sequential else "concurrently via Promise.all"
        api = f"export class {cls_name}<M extends Record<string, unknown>> {{ on<K extends keyof M>(event: K, fn: (p: M[K]) => Promise<void> | void): () => void; emitAsync<K extends keyof M>(event: K, payload: M[K]): Promise<void>; }}"
        body = (
            "for (const fn of list) await fn(payload);"
            if sequential
            else "await Promise.all(list.map((fn) => fn(payload)));"
        )
        code = f"""
export class {cls_name}<M extends Record<string, unknown>> {{
  private readonly listeners = new Map<keyof M, Array<(p: never) => Promise<void> | void>>();

  on<K extends keyof M>(event: K, fn: (p: M[K]) => Promise<void> | void): () => void {{
    const list = this.listeners.get(event) ?? [];
    const ref = fn as (p: never) => Promise<void> | void;
    list.push(ref);
    this.listeners.set(event, list);
    return () => {{
      const cur = this.listeners.get(event);
      if (!cur) return;
      const idx = cur.indexOf(ref);
      if (idx >= 0) cur.splice(idx, 1);
    }};
  }}

  async emitAsync<K extends keyof M>(event: K, payload: M[K]): Promise<void> {{
    const list = [...(this.listeners.get(event) ?? [])] as Array<(p: M[K]) => Promise<void> | void>;
    {body}
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
type M = {{ save: string }};
async function main() {{
  const bus = new {cls_name}<M>();
  const log: string[] = [];
  bus.on("save", async (s) => {{ await new Promise((r) => setTimeout(r, 8)); log.push("1:" + s); }});
  bus.on("save", async (s) => {{ log.push("2:" + s); }});
  await bus.emitAsync("save", "doc");
  assertEq(log.length, 2);
  {"assertEq(log, ['1:doc', '2:doc']);" if sequential else "assertEq(log, ['2:doc', '1:doc']);"}
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{cls_name}<M>` dispatching async event handlers {mode_desc}.", api, code, test, idx))
        idx += 1

    # Archetype 5: Wildcard-observing typed event bus (4 variants)
    for cls_name, rec_t in [
        ("AuditedEventBus", "WildcardEntry"),
        ("ObservedTopicHub", "AnyEventFrame"),
        ("TapEventEmitter", "EventTapRecord"),
        ("MonitorEventBus", "BusAuditEvent"),
    ]:
        api = f"export type {rec_t}<M extends Record<string, unknown>> = {{ [K in keyof M]: {{ readonly event: K; readonly payload: M[K] }} }}[keyof M];\nexport class {cls_name}<M extends Record<string, unknown>> {{ on<K extends keyof M>(event: K, fn: (p: M[K]) => void): () => void; onAny(fn: (entry: {rec_t}<M>) => void): () => void; emit<K extends keyof M>(event: K, payload: M[K]): void; }}"
        code = f"""
export type {rec_t}<M extends Record<string, unknown>> = {{
  [K in keyof M]: {{ readonly event: K; readonly payload: M[K] }};
}}[keyof M];

export class {cls_name}<M extends Record<string, unknown>> {{
  private readonly handlers = new Map<keyof M, Set<(p: never) => void>>();
  private readonly anyHandlers = new Set<(entry: {rec_t}<M>) => void>();

  on<K extends keyof M>(event: K, fn: (p: M[K]) => void): () => void {{
    let set = this.handlers.get(event);
    if (!set) {{
      set = new Set();
      this.handlers.set(event, set);
    }}
    const ref = fn as (p: never) => void;
    set.add(ref);
    return () => {{ set?.delete(ref); }};
  }}

  onAny(fn: (entry: {rec_t}<M>) => void): () => void {{
    this.anyHandlers.add(fn);
    return () => {{ this.anyHandlers.delete(fn); }};
  }}

  emit<K extends keyof M>(event: K, payload: M[K]): void {{
    const set = this.handlers.get(event);
    if (set) {{
      for (const fn of [...set] as Array<(p: M[K]) => void>) fn(payload);
    }}
    const frame = {{ event, payload }} as {rec_t}<M>;
    for (const fn of [...this.anyHandlers]) fn(frame);
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
type M = {{ add: number; msg: string }};
const bus = new {cls_name}<M>();
const audit: string[] = [];
bus.onAny((e) => {{
  if (e.event === "add") audit.push(`+${{e.payload}}`);
  else audit.push(e.payload);
}});
bus.emit("add", 5);
bus.emit("msg", "ok");
assertEq(audit, ["+5", "ok"]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{cls_name}<M>` with a discriminated union wildcard type `{rec_t}<M>` for `onAny`.", api, code, test, idx))
        idx += 1

    # Archetype 6: Scoped / filtered typed event pipe (4 variants)
    for cls_name in ["FilteredEventPipe", "GuardEventBus", "PredicateTopicBus", "RoutingEventHub"]:
        api = f"export class {cls_name}<M extends Record<string, unknown>> {{ onWhere<K extends keyof M>(event: K, pred: (p: M[K]) => boolean, fn: (p: M[K]) => void): () => void; emit<K extends keyof M>(event: K, payload: M[K]): number; }}"
        code = f"""
export class {cls_name}<M extends Record<string, unknown>> {{
  private readonly subs = new Map<keyof M, Set<{{ pred: (p: never) => boolean; fn: (p: never) => void }}>>();

  onWhere<K extends keyof M>(
    event: K,
    pred: (p: M[K]) => boolean,
    fn: (p: M[K]) => void,
  ): () => void {{
    let set = this.subs.get(event);
    if (!set) {{
      set = new Set();
      this.subs.set(event, set);
    }}
    const entry = {{
      pred: pred as (p: never) => boolean,
      fn: fn as (p: never) => void,
    }};
    set.add(entry);
    return () => {{ set?.delete(entry); }};
  }}

  emit<K extends keyof M>(event: K, payload: M[K]): number {{
    const set = this.subs.get(event);
    if (!set) return 0;
    let invoked = 0;
    for (const entry of [...set]) {{
      const pred = entry.pred as (p: M[K]) => boolean;
      const fn = entry.fn as (p: M[K]) => void;
      if (pred(payload)) {{
        fn(payload);
        invoked++;
      }}
    }}
    return invoked;
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
type M = {{ temp: number }};
const b = new {cls_name}<M>();
const high: number[] = [];
b.onWhere("temp", (t) => t >= 100, (t) => high.push(t));
assertEq(b.emit("temp", 50), 0);
assertEq(b.emit("temp", 105), 1);
assertEq(high, [105]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{cls_name}<M>` supporting predicate-filtered subscriptions returning invoked listener count.", api, code, test, idx))
        idx += 1

    return out


def _build_query_builder() -> list[TsSpec]:
    fam = "gen_query_builder"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Immutable chainable table query (where + orderBy + select) (4 variants)
    for cls_name in ["TypedTableQuery", "ImmutableRowQuery", "CollectionQuery", "StrictDataQuery"]:
        api = f"export class {cls_name}<Row extends Record<string, unknown>> {{ constructor(rows: readonly Row[]); where(pred: (row: Row) => boolean): {cls_name}<Row>; orderBy<K extends keyof Row>(key: K, dir?: 'asc' | 'desc'): {cls_name}<Row>; select<const K extends readonly (keyof Row)[]>(keys: K): Array<Pick<Row, K[number]>>; toArray(): Row[]; }}"
        code = f"""
export class {cls_name}<Row extends Record<string, unknown>> {{
  private readonly rows: readonly Row[];

  constructor(rows: readonly Row[]) {{
    this.rows = [...rows];
  }}

  where(pred: (row: Row) => boolean): {cls_name}<Row> {{
    return new {cls_name}(this.rows.filter(pred));
  }}

  orderBy<K extends keyof Row>(key: K, dir: "asc" | "desc" = "asc"): {cls_name}<Row> {{
    const mul = dir === "asc" ? 1 : -1;
    const copy = [...this.rows].sort((a, b) => {{
      const va = a[key];
      const vb = b[key];
      if (va === vb) return 0;
      if (typeof va === "number" && typeof vb === "number") return (va - vb) * mul;
      return String(va).localeCompare(String(vb)) * mul;
    }});
    return new {cls_name}(copy);
  }}

  select<const K extends readonly (keyof Row)[]>(keys: K): Array<Pick<Row, K[number]>> {{
    return this.rows.map((row) => {{
      const out = {{}} as Pick<Row, K[number]>;
      for (const k of keys) out[k] = row[k];
      return out;
    }});
  }}

  toArray(): Row[] {{
    return [...this.rows];
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
const base = new {cls_name}([
  {{ id: 1, name: "b", score: 20 }},
  {{ id: 2, name: "a", score: 50 }},
  {{ id: 3, name: "c", score: 35 }},
]);
const top = base.where((r) => r.score >= 30).orderBy("score", "desc").select(["name", "score"]);
assertEq(top, [{{ name: "a", score: 50 }}, {{ name: "c", score: 35 }}]);
assertEq(base.toArray().length, 3);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement immutable typed query builder `{cls_name}<Row>` with `where`, `orderBy`, `select`, and `toArray`.", api, code, test, idx))
        idx += 1

    # Archetype 2: Type-safe GroupBy + Aggregate builder (4 variants)
    for t_name, fn_name in [
        ("GroupSummary", "groupAndAggregate"),
        ("BucketRollup", "aggregateByField"),
        ("GroupedStats", "rollupTypedRows"),
        ("FieldAggregation", "summarizeByKey"),
    ]:
        api = f"export interface {t_name}<K, R> {{ readonly key: K; readonly count: number; readonly result: R; }}\nexport function {fn_name}<Row, K extends keyof Row, R>(rows: readonly Row[], groupKey: K, agg: (group: readonly Row[]) => R): Array<{t_name}<Row[K], R>>;"
        code = f"""
export interface {t_name}<K, R> {{
  readonly key: K;
  readonly count: number;
  readonly result: R;
}}

export function {fn_name}<Row, K extends keyof Row, R>(
  rows: readonly Row[],
  groupKey: K,
  agg: (group: readonly Row[]) => R,
): Array<{t_name}<Row[K], R>> {{
  const map = new Map<Row[K], Row[]>();
  for (const row of rows) {{
    const k = row[groupKey];
    const bucket = map.get(k) ?? [];
    bucket.push(row);
    map.set(k, bucket);
  }}
  const out: Array<{t_name}<Row[K], R>> = [];
  for (const [key, group] of map.entries()) {{
    out.push({{ key, count: group.length, result: agg(group) }});
  }}
  return out;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const rows = [
  {{ dept: "eng", pay: 10 }},
  {{ dept: "ops", pay: 5 }},
  {{ dept: "eng", pay: 20 }},
] as const;
const res = {fn_name}(rows, "dept", (g) => g.reduce((s, r) => s + r.pay, 0));
assertEq(res, [
  {{ key: "eng", count: 2, result: 30 }},
  {{ key: "ops", count: 1, result: 5 }},
]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{t_name}` and `{fn_name}` preserving insertion order of group keys and exact `Row[K]` key typing.", api, code, test, idx))
        idx += 1

    # Archetype 3: Type-safe inner & left join on key selectors (4 variants)
    for join_kind, t_name, fn_name in [
        ("inner", "InnerJoinRow", "innerJoinByKey"),
        ("left", "LeftJoinRow", "leftJoinByKey"),
        ("inner", "MatchedJoin", "joinExactInner"),
        ("left", "OuterLeftJoin", "joinExactLeft"),
    ]:
        if join_kind == "inner":
            api = f"export interface {t_name}<L, R> {{ readonly left: L; readonly right: R; }}\nexport function {fn_name}<L, R, K>(left: readonly L[], right: readonly R[], leftKey: (l: L) => K, rightKey: (r: R) => K): Array<{t_name}<L, R>>;"
            code = f"""
export interface {t_name}<L, R> {{
  readonly left: L;
  readonly right: R;
}}

export function {fn_name}<L, R, K>(
  left: readonly L[],
  right: readonly R[],
  leftKey: (l: L) => K,
  rightKey: (r: R) => K,
): Array<{t_name}<L, R>> {{
  const index = new Map<K, R[]>();
  for (const r of right) {{
    const k = rightKey(r);
    const arr = index.get(k) ?? [];
    arr.push(r);
    index.set(k, arr);
  }}
  const out: Array<{t_name}<L, R>> = [];
  for (const l of left) {{
    const matches = index.get(leftKey(l));
    if (!matches) continue;
    for (const r of matches) out.push({{ left: l, right: r }});
  }}
  return out;
}}
"""
            test = f"""
import {{ {fn_name} }} from "./solution.js";
const users = [{{ id: 1, name: "a" }}, {{ id: 2, name: "b" }}];
const orders = [{{ uid: 1, total: 5 }}, {{ uid: 1, total: 9 }}, {{ uid: 3, total: 1 }}];
const j = {fn_name}(users, orders, (u) => u.id, (o) => o.uid);
assertEq(j.length, 2);
assertEq(j[1]?.right.total, 9);
"""
        else:
            api = f"export interface {t_name}<L, R> {{ readonly left: L; readonly right: R | null; }}\nexport function {fn_name}<L, R, K>(left: readonly L[], right: readonly R[], leftKey: (l: L) => K, rightKey: (r: R) => K): Array<{t_name}<L, R>>;"
            code = f"""
export interface {t_name}<L, R> {{
  readonly left: L;
  readonly right: R | null;
}}

export function {fn_name}<L, R, K>(
  left: readonly L[],
  right: readonly R[],
  leftKey: (l: L) => K,
  rightKey: (r: R) => K,
): Array<{t_name}<L, R>> {{
  const index = new Map<K, R[]>();
  for (const r of right) {{
    const k = rightKey(r);
    const arr = index.get(k) ?? [];
    arr.push(r);
    index.set(k, arr);
  }}
  const out: Array<{t_name}<L, R>> = [];
  for (const l of left) {{
    const matches = index.get(leftKey(l));
    if (!matches || matches.length === 0) {{
      out.push({{ left: l, right: null }});
    }} else {{
      for (const r of matches) out.push({{ left: l, right: r }});
    }}
  }}
  return out;
}}
"""
            test = f"""
import {{ {fn_name} }} from "./solution.js";
const users = [{{ id: 1, name: "a" }}, {{ id: 2, name: "b" }}];
const orders = [{{ uid: 1, total: 5 }}];
const j = {fn_name}(users, orders, (u) => u.id, (o) => o.uid);
assertEq(j, [{{ left: {{ id: 1, name: "a" }}, right: {{ uid: 1, total: 5 }} }}, {{ left: {{ id: 2, name: "b" }}, right: null }}]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement hash-indexed {join_kind} join `{fn_name}` with exact generic types `{t_name}<L, R>`.", api, code, test, idx))
        idx += 1

    # Archetype 4: Composable typed FilterSpec AST (`eq`, `gt`, `in`, `and`, `or`, `not`) (4 variants)
    for t_name, fn_name in [
        ("RowFilterExpr", "evaluateFilterExpr"),
        ("QueryPredicate", "matchTypedPredicate"),
        ("RecordCriteria", "testRecordCriteria"),
        ("FieldMatcher", "runFieldMatcher"),
    ]:
        api = f"export type {t_name}<T> = {{ readonly kind: 'eq'; readonly field: keyof T; readonly value: T[keyof T] }} | {{ readonly kind: 'in'; readonly field: keyof T; readonly values: readonly T[keyof T][] }} | {{ readonly kind: 'and'; readonly items: readonly {t_name}<T>[] }} | {{ readonly kind: 'or'; readonly items: readonly {t_name}<T>[] }} | {{ readonly kind: 'not'; readonly inner: {t_name}<T> }};\nexport function {fn_name}<T>(row: T, expr: {t_name}<T>): boolean;"
        code = f"""
export type {t_name}<T> =
  | {{ readonly kind: "eq"; readonly field: keyof T; readonly value: T[keyof T] }}
  | {{ readonly kind: "in"; readonly field: keyof T; readonly values: readonly T[keyof T][] }}
  | {{ readonly kind: "and"; readonly items: readonly {t_name}<T>[] }}
  | {{ readonly kind: "or"; readonly items: readonly {t_name}<T>[] }}
  | {{ readonly kind: "not"; readonly inner: {t_name}<T> }};

export function {fn_name}<T>(row: T, expr: {t_name}<T>): boolean {{
  switch (expr.kind) {{
    case "eq":
      return Object.is(row[expr.field], expr.value);
    case "in":
      return expr.values.some((v) => Object.is(row[expr.field], v));
    case "and":
      return expr.items.every((sub) => {fn_name}(row, sub));
    case "or":
      return expr.items.some((sub) => {fn_name}(row, sub));
    case "not":
      return !{fn_name}(row, expr.inner);
  }}
}}
"""
        test = f"""
import {{ {fn_name}, type {t_name} }} from "./solution.js";
type Item = {{ role: string; level: number }};
const f: {t_name}<Item> = {{
  kind: "and",
  items: [
    {{ kind: "in", field: "role", values: ["admin", "ops"] }},
    {{ kind: "not", inner: {{ kind: "eq", field: "level", value: 0 }} }},
  ],
}};
assert({fn_name}({{ role: "ops", level: 2 }}, f));
assert(!{fn_name}({{ role: "ops", level: 0 }}, f));
assert(!{fn_name}({{ role: "guest", level: 2 }}, f));
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement generic filter AST `{t_name}<T>` and exhaustive evaluator `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 5: Type-safe cursor pagination helper (4 variants)
    for t_name, fn_name in [
        ("CursorPage", "paginateByCursor"),
        ("SliceWindow", "fetchCursorPage"),
        ("KeysetPage", "sliceKeysetPage"),
        ("PageResult", "readAfterCursor"),
    ]:
        api = f"export interface {t_name}<T, C> {{ readonly items: T[]; readonly nextCursor: C | null; readonly hasMore: boolean; }}\nexport function {fn_name}<T, C>(rows: readonly T[], cursorOf: (row: T) => C, after: C | null, limit: number): {t_name}<T, C>;"
        code = f"""
export interface {t_name}<T, C> {{
  readonly items: T[];
  readonly nextCursor: C | null;
  readonly hasMore: boolean;
}}

export function {fn_name}<T, C>(
  rows: readonly T[],
  cursorOf: (row: T) => C,
  after: C | null,
  limit: number,
): {t_name}<T, C> {{
  const size = Math.max(1, Math.floor(limit));
  let start = 0;
  if (after !== null) {{
    const idx = rows.findIndex((r) => Object.is(cursorOf(r), after));
    start = idx >= 0 ? idx + 1 : rows.length;
  }}
  const items = rows.slice(start, start + size);
  const hasMore = start + size < rows.length;
  const last = items[items.length - 1];
  const nextCursor = hasMore && last !== undefined ? cursorOf(last) : null;
  return {{ items, nextCursor, hasMore }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const data = [{{ id: "a" }}, {{ id: "b" }}, {{ id: "c" }}, {{ id: "d" }}, {{ id: "e" }}];
const p1 = {fn_name}(data, (r) => r.id, null, 2);
assertEq(p1, {{ items: [{{ id: "a" }}, {{ id: "b" }}], nextCursor: "b", hasMore: true }});
const p2 = {fn_name}(data, (r) => r.id, p1.nextCursor, 2);
assertEq(p2, {{ items: [{{ id: "c" }}, {{ id: "d" }}], nextCursor: "d", hasMore: true }});
const p3 = {fn_name}(data, (r) => r.id, p2.nextCursor, 2);
assertEq(p3, {{ items: [{{ id: "e" }}], nextCursor: null, hasMore: false }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement cursor-based paginator `{fn_name}` returning `{t_name}<T, C>`.", api, code, test, idx))
        idx += 1

    # Archetype 6: Type-safe index builder (`indexUnique` / `indexMulti`) (4 variants)
    for t_name, fn_name, multi in [
        ("UniqueIndex", "buildUniqueIndex", False),
        ("MultiIndex", "buildMultiIndex", True),
        ("KeyLookupMap", "indexUniqueRows", False),
        ("BucketedIndex", "indexMultiRows", True),
    ]:
        if not multi:
            api = f"export type {t_name}<K, V> = ReadonlyMap<K, V>;\nexport function {fn_name}<T, K>(rows: readonly T[], keyOf: (row: T) => K): {t_name}<K, T>;"
            code = f"""
export type {t_name}<K, V> = ReadonlyMap<K, V>;

export function {fn_name}<T, K>(
  rows: readonly T[],
  keyOf: (row: T) => K,
): {t_name}<K, T> {{
  const map = new Map<K, T>();
  for (const row of rows) {{
    const k = keyOf(row);
    if (map.has(k)) throw new Error(`Duplicate index key: ${{String(k)}}`);
    map.set(k, row);
  }}
  return map;
}}
"""
            test = f"""
import {{ {fn_name} }} from "./solution.js";
const idx = {fn_name}([{{ id: 1, v: "x" }}, {{ id: 2, v: "y" }}], (r) => r.id);
assertEq(idx.get(2)?.v, "y");
let dup = false;
try {{ {fn_name}([{{ id: 1 }}, {{ id: 1 }}], (r) => r.id); }} catch {{ dup = true; }}
assert(dup);
"""
        else:
            api = f"export type {t_name}<K, V> = ReadonlyMap<K, readonly V[]>;\nexport function {fn_name}<T, K>(rows: readonly T[], keyOf: (row: T) => K): {t_name}<K, T>;"
            code = f"""
export type {t_name}<K, V> = ReadonlyMap<K, readonly V[]>;

export function {fn_name}<T, K>(
  rows: readonly T[],
  keyOf: (row: T) => K,
): {t_name}<K, T> {{
  const map = new Map<K, T[]>();
  for (const row of rows) {{
    const k = keyOf(row);
    const list = map.get(k);
    if (list) list.push(row);
    else map.set(k, [row]);
  }}
  return map;
}}
"""
            test = f"""
import {{ {fn_name} }} from "./solution.js";
const idx = {fn_name}([{{ tag: "a", n: 1 }}, {{ tag: "b", n: 2 }}, {{ tag: "a", n: 3 }}], (r) => r.tag);
assertEq(idx.get("a")?.map((x) => x.n), [1, 3]);
assertEq(idx.get("b")?.map((x) => x.n), [2]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{t_name}` and `{fn_name}`.", api, code, test, idx))
        idx += 1

    return out


def _build_result_monad() -> list[TsSpec]:
    fam = "gen_result_monad"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Railway Result<T, E> core combinators (ok, err, map, flatMap, mapErr, unwrapOr) (4 variants)
    for res_t, ok_fn, err_fn, map_fn, bind_fn in [
        ("SafeResult", "okRes", "errRes", "mapRes", "flatMapRes"),
        ("Fallible", "succeed", "failWith", "mapValue", "chainValue"),
        ("TryResult", "makeOk", "makeErr", "fmapResult", "bindResult"),
        ("CheckedOutcome", "wrapOk", "wrapErr", "transformOk", "andThenOk"),
    ]:
        api = f"export type {res_t}<T, E> = {{ readonly ok: true; readonly value: T }} | {{ readonly ok: false; readonly error: E }};\nexport function {ok_fn}<T>(value: T): {res_t}<T, never>;\nexport function {err_fn}<E>(error: E): {res_t}<never, E>;\nexport function {map_fn}<T, U, E>(r: {res_t}<T, E>, fn: (v: T) => U): {res_t}<U, E>;\nexport function {bind_fn}<T, U, E1, E2>(r: {res_t}<T, E1>, fn: (v: T) => {res_t}<U, E2>): {res_t}<U, E1 | E2>;"
        code = f"""
export type {res_t}<T, E> =
  | {{ readonly ok: true; readonly value: T }}
  | {{ readonly ok: false; readonly error: E }};

export function {ok_fn}<T>(value: T): {res_t}<T, never> {{
  return {{ ok: true, value }};
}}

export function {err_fn}<E>(error: E): {res_t}<never, E> {{
  return {{ ok: false, error }};
}}

export function {map_fn}<T, U, E>(r: {res_t}<T, E>, fn: (v: T) => U): {res_t}<U, E> {{
  return r.ok ? {{ ok: true, value: fn(r.value) }} : r;
}}

export function {bind_fn}<T, U, E1, E2>(
  r: {res_t}<T, E1>,
  fn: (v: T) => {res_t}<U, E2>,
): {res_t}<U, E1 | E2> {{
  return r.ok ? fn(r.value) : r;
}}
"""
        test = f"""
import {{ {ok_fn}, {err_fn}, {map_fn}, {bind_fn}, type {res_t} }} from "./solution.js";
const div = (n: number): {res_t}<number, "div0"> => n === 0 ? {err_fn}("div0") : {ok_fn}(100 / n);
const a = {map_fn}({bind_fn}({ok_fn}(4), div), (x) => x + 1);
assertEq(a, {{ ok: true, value: 26 }});
const b = {bind_fn}({ok_fn}(0), div);
assertEq(b, {{ ok: false, error: "div0" }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{res_t}<T, E>` railway combinators preserving widened union error types `E1 | E2` in `{bind_fn}`.", api, code, test, idx))
        idx += 1

    # Archetype 2: sequenceAll / combineResults (fail-fast vs accumulate-all errors) (4 variants)
    for res_t, fn_name, accum in [
        ("SeqResult", "sequenceResults", False),
        ("ValidatedList", "collectAllOrErrors", True),
        ("BatchResult", "combineFailFast", False),
        ("AccumResult", "validateAllResults", True),
    ]:
        if not accum:
            api = f"export type {res_t}<T, E> = {{ readonly ok: true; readonly value: T }} | {{ readonly ok: false; readonly error: E }};\nexport function {fn_name}<T, E>(items: readonly {res_t}<T, E>[]): {res_t}<T[], E>;"
            code = f"""
export type {res_t}<T, E> =
  | {{ readonly ok: true; readonly value: T }}
  | {{ readonly ok: false; readonly error: E }};

export function {fn_name}<T, E>(items: readonly {res_t}<T, E>[]): {res_t}<T[], E> {{
  const values: T[] = [];
  for (const item of items) {{
    if (!item.ok) return item;
    values.push(item.value);
  }}
  return {{ ok: true, value: values }};
}}
"""
            test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}([{{ ok: true, value: 1 }}, {{ ok: true, value: 2 }}]), {{ ok: true, value: [1, 2] }});
assertEq({fn_name}([{{ ok: true, value: 1 }}, {{ ok: false, error: "e1" }}, {{ ok: false, error: "e2" }}]), {{ ok: false, error: "e1" }});
"""
        else:
            api = f"export type {res_t}<T, E> = {{ readonly ok: true; readonly value: T }} | {{ readonly ok: false; readonly error: E }};\nexport function {fn_name}<T, E>(items: readonly {res_t}<T, E>[]): {res_t}<T[], E[]>;"
            code = f"""
export type {res_t}<T, E> =
  | {{ readonly ok: true; readonly value: T }}
  | {{ readonly ok: false; readonly error: E }};

export function {fn_name}<T, E>(items: readonly {res_t}<T, E>[]): {res_t}<T[], E[]> {{
  const values: T[] = [];
  const errors: E[] = [];
  for (const item of items) {{
    if (item.ok) values.push(item.value);
    else errors.push(item.error);
  }}
  return errors.length > 0 ? {{ ok: false, error: errors }} : {{ ok: true, value: values }};
}}
"""
            test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}([{{ ok: true, value: 1 }}, {{ ok: true, value: 2 }}]), {{ ok: true, value: [1, 2] }});
assertEq({fn_name}([{{ ok: true, value: 1 }}, {{ ok: false, error: "e1" }}, {{ ok: false, error: "e2" }}]), {{ ok: false, error: ["e1", "e2"] }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}` for `{res_t}<T, E>` ({'accumulating all errors' if accum else 'failing fast on first error'}).", api, code, test, idx))
        idx += 1

    # Archetype 3: Partition Results into `{ oks, errs }` (4 variants)
    for res_t, part_t, fn_name in [
        ("SplitRes", "PartitionedResults", "partitionResults"),
        ("TryItem", "ResultSplit", "splitOksAndErrors"),
        ("EvalRes", "SeparatedOutcomes", "separateResults"),
        ("CheckRes", "OkErrPartition", "divideOutcomes"),
    ]:
        api = f"export type {res_t}<T, E> = {{ readonly ok: true; readonly value: T }} | {{ readonly ok: false; readonly error: E }};\nexport interface {part_t}<T, E> {{ readonly oks: T[]; readonly errs: E[]; }}\nexport function {fn_name}<T, E>(items: readonly {res_t}<T, E>[]): {part_t}<T, E>;"
        code = f"""
export type {res_t}<T, E> =
  | {{ readonly ok: true; readonly value: T }}
  | {{ readonly ok: false; readonly error: E }};

export interface {part_t}<T, E> {{
  readonly oks: T[];
  readonly errs: E[];
}}

export function {fn_name}<T, E>(items: readonly {res_t}<T, E>[]): {part_t}<T, E> {{
  const oks: T[] = [];
  const errs: E[] = [];
  for (const r of items) {{
    if (r.ok) oks.push(r.value);
    else errs.push(r.error);
  }}
  return {{ oks, errs }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const p = {fn_name}([{{ ok: true, value: 10 }}, {{ ok: false, error: "x" }}, {{ ok: true, value: 20 }}]);
assertEq(p, {{ oks: [10, 20], errs: ["x"] }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}` separating `{res_t}<T, E>` items into `{part_t}<T, E>`.", api, code, test, idx))
        idx += 1

    # Archetype 4: Async Result traverse & catch wrapper (4 variants)
    for res_t, fn_name in [
        ("AsyncRes", "traverseAsyncResults"),
        ("StepRes", "mapAsyncRailway"),
        ("TaskRes", "runAsyncResultChain"),
        ("FlowRes", "collectAsyncResults"),
    ]:
        api = f"export type {res_t}<T, E> = {{ readonly ok: true; readonly value: T }} | {{ readonly ok: false; readonly error: E }};\nexport function {fn_name}<T, U, E>(items: readonly T[], fn: (item: T) => Promise<{res_t}<U, E>>): Promise<{res_t}<U[], E>>;"
        code = f"""
export type {res_t}<T, E> =
  | {{ readonly ok: true; readonly value: T }}
  | {{ readonly ok: false; readonly error: E }};

export async function {fn_name}<T, U, E>(
  items: readonly T[],
  fn: (item: T) => Promise<{res_t}<U, E>>,
): Promise<{res_t}<U[], E>> {{
  const out: U[] = [];
  for (const item of items) {{
    const r = await fn(item);
    if (!r.ok) return r;
    out.push(r.value);
  }}
  return {{ ok: true, value: out }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  let visited = 0;
  const r = await {fn_name}([1, 2, -1, 4], async (x) => {{
    visited++;
    return x > 0 ? {{ ok: true, value: x * 2 }} : {{ ok: false, error: `neg:${{x}}` }};
  }});
  assertEq(r, {{ ok: false, error: "neg:-1" }});
  assertEq(visited, 3);
  const ok = await {fn_name}([1, 2], async (x) => ({{ ok: true, value: x + 1 }}));
  assertEq(ok, {{ ok: true, value: [2, 3] }});
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement short-circuiting sequential async Result traversal `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 5: tryCatchSync & tryCatchAsync with typed error mapper (4 variants)
    for res_t, sync_fn, async_fn in [
        ("CapturedResult", "trySyncResult", "tryAsyncResult"),
        ("GuardedTry", "catchSyncTyped", "catchAsyncTyped"),
        ("SafeTryRes", "runSafeSync", "runSafeAsync"),
        ("TrappedOutcome", "captureSync", "captureAsync"),
    ]:
        api = f"export type {res_t}<T, E> = {{ readonly ok: true; readonly value: T }} | {{ readonly ok: false; readonly error: E }};\nexport function {sync_fn}<T, E>(fn: () => T, mapErr: (e: unknown) => E): {res_t}<T, E>;\nexport function {async_fn}<T, E>(fn: () => Promise<T>, mapErr: (e: unknown) => E): Promise<{res_t}<T, E>>;"
        code = f"""
export type {res_t}<T, E> =
  | {{ readonly ok: true; readonly value: T }}
  | {{ readonly ok: false; readonly error: E }};

export function {sync_fn}<T, E>(fn: () => T, mapErr: (e: unknown) => E): {res_t}<T, E> {{
  try {{
    return {{ ok: true, value: fn() }};
  }} catch (err: unknown) {{
    return {{ ok: false, error: mapErr(err) }};
  }}
}}

export async function {async_fn}<T, E>(
  fn: () => Promise<T>,
  mapErr: (e: unknown) => E,
): Promise<{res_t}<T, E>> {{
  try {{
    return {{ ok: true, value: await fn() }};
  }} catch (err: unknown) {{
    return {{ ok: false, error: mapErr(err) }};
  }}
}}
"""
        test = f"""
import {{ {sync_fn}, {async_fn} }} from "./solution.js";
async function main() {{
  assertEq({sync_fn}(() => JSON.parse('{{"a":1}}') as {{ a: number }}, (e) => String(e)), {{ ok: true, value: {{ a: 1 }} }});
  const bad = {sync_fn}(() => {{ throw new Error("oops"); }}, (e) => e instanceof Error ? e.message : "other");
  assertEq(bad, {{ ok: false, error: "oops" }});
  const abad = await {async_fn}(async () => {{ throw new Error("async-err"); }}, (e) => e instanceof Error ? e.message : "other");
  assertEq(abad, {{ ok: false, error: "async-err" }});
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{sync_fn}` and `{async_fn}` mapping caught `unknown` exceptions into typed `{res_t}<T, E>`.", api, code, test, idx))
        idx += 1

    # Archetype 6: Fluent class-based Result container with recover / match (4 variants)
    for cls_name in ["ResultBox", "EitherResult", "RailwayValue", "TypedOutcome"]:
        api = f"export class {cls_name}<T, E> {{ static ok<T>(v: T): {cls_name}<T, never>; static err<E>(e: E): {cls_name}<never, E>; map<U>(fn: (v: T) => U): {cls_name}<U, E>; mapErr<F>(fn: (e: E) => F): {cls_name}<T, F>; recover<U>(fn: (e: E) => U): {cls_name}<T | U, never>; match<R>(handlers: {{ ok: (v: T) => R; err: (e: E) => R }}): R; }}"
        code = f"""
export class {cls_name}<T, E> {{
  private constructor(
    private readonly isOk: boolean,
    private readonly val: T | undefined,
    private readonly errVal: E | undefined,
  ) {{}}

  static ok<T>(v: T): {cls_name}<T, never> {{
    return new {cls_name}<T, never>(true, v, undefined);
  }}

  static err<E>(e: E): {cls_name}<never, E> {{
    return new {cls_name}<never, E>(false, undefined, e);
  }}

  map<U>(fn: (v: T) => U): {cls_name}<U, E> {{
    return this.isOk
      ? {cls_name}.ok(fn(this.val as T))
      : {cls_name}.err(this.errVal as E);
  }}

  mapErr<F>(fn: (e: E) => F): {cls_name}<T, F> {{
    return this.isOk
      ? {cls_name}.ok(this.val as T)
      : {cls_name}.err(fn(this.errVal as E));
  }}

  recover<U>(fn: (e: E) => U): {cls_name}<T | U, never> {{
    return this.isOk
      ? {cls_name}.ok<T | U>(this.val as T)
      : {cls_name}.ok<T | U>(fn(this.errVal as E));
  }}

  match<R>(handlers: {{ ok: (v: T) => R; err: (e: E) => R }}): R {{
    return this.isOk ? handlers.ok(this.val as T) : handlers.err(this.errVal as E);
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
const a = {cls_name}.ok(10).map((x) => x * 3).match({{ ok: (v) => v, err: () => -1 }});
assertEq(a, 30);
const b = {cls_name}.err("bad").mapErr((e) => e.toUpperCase()).recover((e) => e.length).match({{ ok: (v) => v, err: () => -1 }});
assertEq(b, 3);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement fluent generic class `{cls_name}<T, E>` with `ok`, `err`, `map`, `mapErr`, `recover`, and `match`.", api, code, test, idx))
        idx += 1

    return out


def _build_option_monad() -> list[TsSpec]:
    fam = "gen_option_monad"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Maybe<T> core combinators (fromNullable, map, flatMap, unwrapOrElse) (4 variants)
    for opt_t, from_fn, map_fn, unwrap_fn in [
        ("MaybeVal", "fromNullable", "mapMaybe", "unwrapOrElse"),
        ("OptBox", "ofNullable", "mapOpt", "getOrElse"),
        ("OptionalVal", "toOptional", "fmapOptional", "orElseCompute"),
        ("PresentOrNone", "wrapNullable", "transformOpt", "unwrapLazy"),
    ]:
        api = f"export type {opt_t}<T> = {{ readonly some: true; readonly value: T }} | {{ readonly some: false }};\nexport function {from_fn}<T>(v: T | null | undefined): {opt_t}<T>;\nexport function {map_fn}<T, U>(o: {opt_t}<T>, fn: (v: T) => U): {opt_t}<U>;\nexport function {unwrap_fn}<T>(o: {opt_t}<T>, fallback: () => T): T;"
        code = f"""
export type {opt_t}<T> =
  | {{ readonly some: true; readonly value: T }}
  | {{ readonly some: false }};

export function {from_fn}<T>(v: T | null | undefined): {opt_t}<T> {{
  return v === null || v === undefined ? {{ some: false }} : {{ some: true, value: v }};
}}

export function {map_fn}<T, U>(o: {opt_t}<T>, fn: (v: T) => U): {opt_t}<U> {{
  return o.some ? {{ some: true, value: fn(o.value) }} : {{ some: false }};
}}

export function {unwrap_fn}<T>(o: {opt_t}<T>, fallback: () => T): T {{
  return o.some ? o.value : fallback();
}}
"""
        test = f"""
import {{ {from_fn}, {map_fn}, {unwrap_fn} }} from "./solution.js";
let fbCalls = 0;
assertEq({unwrap_fn}({map_fn}({from_fn}(0), (n) => n + 5), () => {{ fbCalls++; return 99; }}), 5);
assertEq(fbCalls, 0);
assertEq({unwrap_fn}({map_fn}({from_fn}<number>(null), (n) => n + 5), () => {{ fbCalls++; return 99; }}), 99);
assertEq(fbCalls, 1);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{opt_t}<T>` combinators preserving falsy values (`0`, `''`, `false`) and lazy fallback evaluation.", api, code, test, idx))
        idx += 1

    # Archetype 2: zipOptions & combineOptionTuple (4 variants)
    for opt_t, fn_name in [
        ("ZipOpt", "zipTwoOptions"),
        ("PairMaybe", "combineOptions"),
        ("OptEntry", "zipStrictOptions"),
        ("MaybePair", "pairOptionalValues"),
    ]:
        api = f"export type {opt_t}<T> = {{ readonly some: true; readonly value: T }} | {{ readonly some: false }};\nexport function {fn_name}<A, B>(a: {opt_t}<A>, b: {opt_t}<B>): {opt_t}<readonly [A, B]>;"
        code = f"""
export type {opt_t}<T> =
  | {{ readonly some: true; readonly value: T }}
  | {{ readonly some: false }};

export function {fn_name}<A, B>(
  a: {opt_t}<A>,
  b: {opt_t}<B>,
): {opt_t}<readonly [A, B]> {{
  if (a.some && b.some) {{
    return {{ some: true, value: [a.value, b.value] as const }};
  }}
  return {{ some: false }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}({{ some: true, value: "k" }}, {{ some: true, value: 3 }}), {{ some: true, value: ["k", 3] }});
assertEq({fn_name}({{ some: false }}, {{ some: true, value: 3 }}), {{ some: false }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}` combining two `{opt_t}` values into a readonly tuple option.", api, code, test, idx))
        idx += 1

    # Archetype 3: filterMapOption over arrays (4 variants)
    for opt_t, fn_name in [
        ("StepOpt", "filterMapOptions"),
        ("ItemMaybe", "compactOptions"),
        ("FoundOpt", "collectSomeMapped"),
        ("SelectOpt", "chooseSomeValues"),
    ]:
        api = f"export type {opt_t}<T> = {{ readonly some: true; readonly value: T }} | {{ readonly some: false }};\nexport function {fn_name}<T, U>(items: readonly T[], fn: (item: T, index: number) => {opt_t}<U>): U[];"
        code = f"""
export type {opt_t}<T> =
  | {{ readonly some: true; readonly value: T }}
  | {{ readonly some: false }};

export function {fn_name}<T, U>(
  items: readonly T[],
  fn: (item: T, index: number) => {opt_t}<U>,
): U[] {{
  const out: U[] = [];
  for (let i = 0; i < items.length; i++) {{
    const r = fn(items[i] as T, i);
    if (r.some) out.push(r.value);
  }}
  return out;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const res = {fn_name}(["10", "nope", "0"], (s) => {{
  const n = Number(s);
  return Number.isNaN(n) ? {{ some: false }} : {{ some: true, value: n }};
}});
assertEq(res, [10, 0]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}` collecting unwrapped `some` values in order.", api, code, test, idx))
        idx += 1

    # Archetype 4: firstSome lazy chain fallback (4 variants)
    for opt_t, fn_name in [
        ("LazyOpt", "firstSomeLazy"),
        ("ProbeMaybe", "findFirstPresent"),
        ("ChoiceOpt", "coalesceLazyOptions"),
        ("LookupOpt", "firstMatchingOption"),
    ]:
        api = f"export type {opt_t}<T> = {{ readonly some: true; readonly value: T }} | {{ readonly some: false }};\nexport function {fn_name}<T>(providers: readonly (() => {opt_t}<T>)[]): {opt_t}<T>;"
        code = f"""
export type {opt_t}<T> =
  | {{ readonly some: true; readonly value: T }}
  | {{ readonly some: false }};

export function {fn_name}<T>(providers: readonly (() => {opt_t}<T>)[]): {opt_t}<T> {{
  for (const provider of providers) {{
    const res = provider();
    if (res.some) return res;
  }}
  return {{ some: false }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
let thirdRan = false;
const hit = {fn_name}([
  () => ({{ some: false }}),
  () => ({{ some: true, value: "found" }}),
  () => {{ thirdRan = true; return {{ some: true, value: "late" }}; }},
]);
assertEq(hit, {{ some: true, value: "found" }});
assert(!thirdRan);
assertEq({fn_name}([]), {{ some: false }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement short-circuiting `{fn_name}` returning the first `some` option without evaluating later thunks.", api, code, test, idx))
        idx += 1

    # Archetype 5: sequenceOptionRecord (all-or-nothing object of Options) (4 variants)
    for opt_t, fn_name in [
        ("FieldOpt", "sequenceOptionRecord"),
        ("PropMaybe", "allFieldsPresent"),
        ("SlotOpt", "combineOptionStruct"),
        ("RecOpt", "unwrapOptionObject"),
    ]:
        api = f"export type {opt_t}<T> = {{ readonly some: true; readonly value: T }} | {{ readonly some: false }};\nexport type UnwrapOpts<R extends Record<string, {opt_t}<unknown>>> = {{ [K in keyof R]: R[K] extends {opt_t}<infer U> ? U : never }};\nexport function {fn_name}<R extends Record<string, {opt_t}<unknown>>>(rec: R): {opt_t}<UnwrapOpts<R>>;"
        code = f"""
export type {opt_t}<T> =
  | {{ readonly some: true; readonly value: T }}
  | {{ readonly some: false }};

export type UnwrapOpts<R extends Record<string, {opt_t}<unknown>>> = {{
  [K in keyof R]: R[K] extends {opt_t}<infer U> ? U : never;
}};

export function {fn_name}<R extends Record<string, {opt_t}<unknown>>>(
  rec: R,
): {opt_t}<UnwrapOpts<R>> {{
  const out: Record<string, unknown> = {{}};
  for (const [k, opt] of Object.entries(rec)) {{
    if (!opt.some) return {{ some: false }};
    out[k] = opt.value;
  }}
  return {{ some: true, value: out as UnwrapOpts<R> }};
}}
"""
        test = f"""
import {{ {fn_name}, type {opt_t} }} from "./solution.js";
const ok = {fn_name}({{
  host: {{ some: true, value: "db" }} as {opt_t}<string>,
  port: {{ some: true, value: 5432 }} as {opt_t}<number>,
}});
assert(ok.some);
const p: number = ok.value.port;
assertEq([ok.value.host, p], ["db", 5432]);
const miss = {fn_name}({{ a: {{ some: true, value: 1 }}, b: {{ some: false }} }});
assertEq(miss, {{ some: false }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement mapped conditional type `UnwrapOpts` and `{fn_name}` lifting a record of `{opt_t}` values into one `{opt_t}` of unwrapped fields.", api, code, test, idx))
        idx += 1

    # Archetype 6: Option-to-Result conversion & safe array index lookup (4 variants)
    for opt_t, fn_name in [
        ("IndexOpt", "safeAtOption"),
        ("ElemMaybe", "getIndexOption"),
        ("AtOpt", "lookupArrayOption"),
        ("SlotMaybe", "readElementOption"),
    ]:
        api = f"export type {opt_t}<T> = {{ readonly some: true; readonly value: T }} | {{ readonly some: false }};\nexport function {fn_name}<T>(items: readonly T[], index: number): {opt_t}<T>;"
        code = f"""
export type {opt_t}<T> =
  | {{ readonly some: true; readonly value: T }}
  | {{ readonly some: false }};

export function {fn_name}<T>(items: readonly T[], index: number): {opt_t}<T> {{
  if (!Number.isInteger(index)) return {{ some: false }};
  const resolved = index < 0 ? items.length + index : index;
  if (resolved < 0 || resolved >= items.length) return {{ some: false }};
  return {{ some: true, value: items[resolved] as T }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}(["a", "b", "c"], 1), {{ some: true, value: "b" }});
assertEq({fn_name}(["a", "b", "c"], -1), {{ some: true, value: "c" }});
assertEq({fn_name}(["a", "b"], 5), {{ some: false }});
assertEq({fn_name}(["a", "b"], 1.5), {{ some: false }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}` supporting negative indexing and integer bounds checks under `noUncheckedIndexedAccess`.", api, code, test, idx))
        idx += 1

    return out


def _build_branded_phantom() -> list[TsSpec]:
    fam = "gen_branded_phantom"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Branded opaque validated ID / slug / email constructors (4 variants)
    for brand_t, parse_fn, pattern, good_val, bad_val in [
        ("SlugId", "parseSlugId", r"^[a-z0-9]+(?:-[a-z0-9]+)*$", "hello-world-2", "Bad Slug!"),
        ("SemTag", "parseReleaseTag", r"^v\d+\.\d+\.\d+$", "v1.2.3", "1.2.3"),
        ("IsoCurrency", "parseCurrencyCode", r"^[A-Z]{3}$", "USD", "usd"),
        ("TenantKey", "parseTenantKey", r"^[a-z][a-z0-9_]{2,19}$", "acme_01", "9bad"),
    ]:
        api = f"declare const brandSym: unique symbol;\nexport type {brand_t} = string & {{ readonly [brandSym]: '{brand_t}' }};\nexport function {parse_fn}(raw: string): {brand_t} | null;\nexport function is{brand_t}(raw: string): raw is {brand_t};"
        code = f"""
declare const brandSym: unique symbol;
export type {brand_t} = string & {{ readonly [brandSym]: "{brand_t}" }};

const PATTERN = /{pattern}/;

export function is{brand_t}(raw: string): raw is {brand_t} {{
  return PATTERN.test(raw);
}}

export function {parse_fn}(raw: string): {brand_t} | null {{
  return is{brand_t}(raw) ? raw : null;
}}
"""
        test = f"""
import {{ {parse_fn}, is{brand_t}, type {brand_t} }} from "./solution.js";
const ok = {parse_fn}("{good_val}");
assert(ok !== null);
const typed: {brand_t} = ok;
assertEq(typed, "{good_val}");
assertEq({parse_fn}("{bad_val}"), null);
assert(is{brand_t}("{good_val}") && !is{brand_t}("{bad_val}"));
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement unique-symbol branded type `{brand_t}`, type guard `is{brand_t}`, and parser `{parse_fn}` matching `/{pattern}/`.", api, code, test, idx))
        idx += 1

    # Archetype 2: Phantom-unit Quantity<U> preventing unit mismatch at compile time (4 variants)
    for q_t, make_fn, add_fn, scale_fn in [
        ("Measured", "measure", "addMeasured", "scaleMeasured"),
        ("UnitQty", "qty", "sumQty", "mulQty"),
        ("ScalarUnit", "scalar", "plusScalar", "timesScalar"),
        ("TaggedAmount", "amount", "combineAmount", "scaleAmount"),
    ]:
        api = f"export interface {q_t}<U extends string> {{ readonly value: number; readonly unit: U; }}\nexport function {make_fn}<const U extends string>(value: number, unit: U): {q_t}<U>;\nexport function {add_fn}<U extends string>(a: {q_t}<U>, b: {q_t}<U>): {q_t}<U>;\nexport function {scale_fn}<U extends string>(q: {q_t}<U>, factor: number): {q_t}<U>;"
        code = f"""
export interface {q_t}<U extends string> {{
  readonly value: number;
  readonly unit: U;
}}

export function {make_fn}<const U extends string>(value: number, unit: U): {q_t}<U> {{
  if (!Number.isFinite(value)) throw new RangeError("value must be finite");
  return {{ value, unit }};
}}

export function {add_fn}<U extends string>(a: {q_t}<U>, b: {q_t}<U>): {q_t}<U> {{
  return {{ value: a.value + b.value, unit: a.unit }};
}}

export function {scale_fn}<U extends string>(q: {q_t}<U>, factor: number): {q_t}<U> {{
  if (!Number.isFinite(factor)) throw new RangeError("factor must be finite");
  return {{ value: q.value * factor, unit: q.unit }};
}}
"""
        test = f"""
import {{ {make_fn}, {add_fn}, {scale_fn} }} from "./solution.js";
const a = {make_fn}(10, "ms");
const b = {make_fn}(15, "ms");
const sum = {add_fn}(a, b);
const doubled = {scale_fn}(sum, 2);
const u: "ms" = doubled.unit;
assertEq([doubled.value, u], [50, "ms"]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement unit-safe phantom-tagged `{q_t}<U>` arithmetic (`{make_fn}`, `{add_fn}`, `{scale_fn}`).", api, code, test, idx))
        idx += 1

    # Archetype 3: NonEmptyList<T> branded tuple with total head/last/reduce1 (4 variants)
    for ne_t, ctor_fn, head_fn, red_fn in [
        ("NonEmptyArr", "toNonEmpty", "firstOf", "reduceNonEmpty"),
        ("AtLeastOne", "makeNonEmpty", "headItem", "foldNonEmpty"),
        ("PopulatedList", "ensureNonEmpty", "getHead", "reduceStrict"),
        ("NonEmptySeq", "asNonEmpty", "peekFirst", "fold1"),
    ]:
        api = f"export type {ne_t}<T> = readonly [T, ...T[]];\nexport function {ctor_fn}<T>(items: readonly T[]): {ne_t}<T> | null;\nexport function {head_fn}<T>(items: {ne_t}<T>): T;\nexport function {red_fn}<T>(items: {ne_t}<T>, fn: (acc: T, item: T) => T): T;"
        code = f"""
export type {ne_t}<T> = readonly [T, ...T[]];

export function {ctor_fn}<T>(items: readonly T[]): {ne_t}<T> | null {{
  if (items.length === 0) return null;
  return [items[0] as T, ...items.slice(1)];
}}

export function {head_fn}<T>(items: {ne_t}<T>): T {{
  return items[0];
}}

export function {red_fn}<T>(items: {ne_t}<T>, fn: (acc: T, item: T) => T): T {{
  let acc: T = items[0];
  for (let i = 1; i < items.length; i++) {{
    acc = fn(acc, items[i] as T);
  }}
  return acc;
}}
"""
        test = f"""
import {{ {ctor_fn}, {head_fn}, {red_fn} }} from "./solution.js";
assertEq({ctor_fn}([]), null);
const ne = {ctor_fn}([3, 7, 2]);
assert(ne !== null);
const h: number = {head_fn}(ne);
assertEq(h, 3);
assertEq({red_fn}(ne, (a, b) => Math.max(a, b)), 7);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{ne_t}<T>` tuple type with total `{head_fn}` and seedless `{red_fn}`.", api, code, test, idx))
        idx += 1

    # Archetype 4: Phantom-typed state machine builder (Draft -> Validated -> Published) (4 variants)
    for doc_t, create_fn, val_fn, pub_fn in [
        ("ArticleDoc", "createDraft", "validateDraft", "publishValidated"),
        ("DeployPlan", "newPlanDraft", "verifyPlan", "executeVerified"),
        ("ReleaseNote", "draftRelease", "approveRelease", "shipApproved"),
        ("PolicyDoc", "openDraft", "sealDraft", "activateSealed"),
    ]:
        api = f"export interface {doc_t}<S extends 'draft' | 'verified' | 'live'> {{ readonly state: S; readonly title: string; readonly body: string; }}\nexport function {create_fn}(title: string, body: string): {doc_t}<'draft'>;\nexport function {val_fn}(doc: {doc_t}<'draft'>): {doc_t}<'verified'> | null;\nexport function {pub_fn}(doc: {doc_t}<'verified'>): {doc_t}<'live'>;"
        code = f"""
export interface {doc_t}<S extends "draft" | "verified" | "live"> {{
  readonly state: S;
  readonly title: string;
  readonly body: string;
}}

export function {create_fn}(title: string, body: string): {doc_t}<"draft"> {{
  return {{ state: "draft", title: title.trim(), body: body.trim() }};
}}

export function {val_fn}(doc: {doc_t}<"draft">): {doc_t}<"verified"> | null {{
  if (doc.title.length === 0 || doc.body.length === 0) return null;
  return {{ state: "verified", title: doc.title, body: doc.body }};
}}

export function {pub_fn}(doc: {doc_t}<"verified">): {doc_t}<"live"> {{
  return {{ state: "live", title: doc.title, body: doc.body }};
}}
"""
        test = f"""
import {{ {create_fn}, {val_fn}, {pub_fn} }} from "./solution.js";
assertEq({val_fn}({create_fn}("   ", "body")), null);
const d = {create_fn}("v1", "ready");
const v = {val_fn}(d);
assert(v !== null);
const live = {pub_fn}(v);
assertEq(live, {{ state: "live", title: "v1", body: "ready" }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement phantom-state typestate pipeline `{doc_t}<S>` enforcing draft -> verified -> live transitions at compile time.", api, code, test, idx))
        idx += 1

    # Archetype 5: Branded bounded integer (`PortNumber`, `PercentInt`, `ByteVal`, `HttpStatus`) (4 variants)
    for b_t, fn_name, lo, hi in [
        ("PortInt", "parsePortInt", 1, 65535),
        ("PercentInt", "parsePercentInt", 0, 100),
        ("OctetByte", "parseOctetByte", 0, 255),
        ("StatusCode", "parseStatusCode", 100, 599),
    ]:
        api = f"declare const rangeSym: unique symbol;\nexport type {b_t} = number & {{ readonly [rangeSym]: '{b_t}' }};\nexport function {fn_name}(n: number): {b_t} | null;\nexport function clamp{b_t}(n: number): {b_t};"
        code = f"""
declare const rangeSym: unique symbol;
export type {b_t} = number & {{ readonly [rangeSym]: "{b_t}" }};

export function {fn_name}(n: number): {b_t} | null {{
  if (!Number.isInteger(n) || n < {lo} || n > {hi}) return null;
  return n as {b_t};
}}

export function clamp{b_t}(n: number): {b_t} {{
  const floored = Math.trunc(Number.isFinite(n) ? n : {lo});
  const clamped = Math.min({hi}, Math.max({lo}, floored));
  return clamped as {b_t};
}}
"""
        test = f"""
import {{ {fn_name}, clamp{b_t}, type {b_t} }} from "./solution.js";
const ok = {fn_name}({lo});
assert(ok !== null);
const v: {b_t} = ok;
assertEq(v, {lo});
assertEq({fn_name}({lo - 1}), null);
assertEq({fn_name}({hi + 1}), null);
assertEq({fn_name}({lo} + 0.5), null);
assertEq(clamp{b_t}({hi + 50}), {hi});
assertEq(clamp{b_t}({lo - 50}), {lo});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement branded integer `{b_t}` in `[{lo}, {hi}]` with `{fn_name}` and `clamp{b_t}`.", api, code, test, idx))
        idx += 1

    # Archetype 6: Phantom currency integer-cent Money<C> preventing cross-currency arithmetic (4 variants)
    for m_t, ctor_fn, add_fn, split_fn in [
        ("CentMoney", "centsOf", "addCents", "splitEvenly"),
        ("MinorMoney", "minorUnits", "sumMinor", "allocateEvenly"),
        ("TaggedCash", "cashCents", "plusCash", "divideCash"),
        ("LedgerMoney", "makeMoney", "addMoney", "splitMoney"),
    ]:
        api = f"export interface {m_t}<C extends string> {{ readonly cents: number; readonly currency: C; }}\nexport function {ctor_fn}<const C extends string>(cents: number, currency: C): {m_t}<C>;\nexport function {add_fn}<C extends string>(a: {m_t}<C>, b: {m_t}<C>): {m_t}<C>;\nexport function {split_fn}<C extends string>(m: {m_t}<C>, ways: number): Array<{m_t}<C>>;"
        code = f"""
export interface {m_t}<C extends string> {{
  readonly cents: number;
  readonly currency: C;
}}

export function {ctor_fn}<const C extends string>(cents: number, currency: C): {m_t}<C> {{
  if (!Number.isSafeInteger(cents)) throw new RangeError("cents must be a safe integer");
  return {{ cents, currency }};
}}

export function {add_fn}<C extends string>(a: {m_t}<C>, b: {m_t}<C>): {m_t}<C> {{
  return {{ cents: a.cents + b.cents, currency: a.currency }};
}}

export function {split_fn}<C extends string>(m: {m_t}<C>, ways: number): Array<{m_t}<C>> {{
  if (!Number.isInteger(ways) || ways < 1) throw new RangeError("ways must be >= 1");
  const base = Math.trunc(m.cents / ways);
  const rem = m.cents - base * ways;
  const sign = rem >= 0 ? 1 : -1;
  const absRem = Math.abs(rem);
  return Array.from({{ length: ways }}, (_, i) => ({{
    cents: base + (i < absRem ? sign : 0),
    currency: m.currency,
  }}));
}}
"""
        test = f"""
import {{ {ctor_fn}, {add_fn}, {split_fn} }} from "./solution.js";
const total = {add_fn}({ctor_fn}(50, "EUR"), {ctor_fn}(50, "EUR"));
const parts = {split_fn}(total, 3);
assertEq(parts.map((p) => p.cents), [34, 33, 33]);
const cur: "EUR" = parts[0]!.currency;
assertEq(cur, "EUR");
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement integer-cent currency-safe `{m_t}<C>` with exact penny-preserving `{split_fn}`.", api, code, test, idx))
        idx += 1

    return out


# ---------------------------------------------------------------------------
# Held-out VAL Generics Families (2 families x 18 tasks = 36 val tasks)
# ---------------------------------------------------------------------------

def _build_val_lens_optics() -> list[TsSpec]:
    fam = "val_gen_lens_optics"
    out: list[TsSpec] = []
    idx = 0

    # 6 archetypes x 3 variants = 18 held-out val tasks
    # Archetype 1: Property lens + immutable set & over
    for l_t, fn_name in [("PropLens", "makePropLens"), ("FieldOptic", "lensForKey"), ("ImmutableLens", "createKeyLens")]:
        api = f"export interface {l_t}<S, A> {{ get(s: S): A; set(s: S, a: A): S; over(s: S, fn: (a: A) => A): S; }}\nexport function {fn_name}<S extends object, K extends keyof S>(key: K): {l_t}<S, S[K]>;"
        code = f"""
export interface {l_t}<S, A> {{
  get(s: S): A;
  set(s: S, a: A): S;
  over(s: S, fn: (a: A) => A): S;
}}

export function {fn_name}<S extends object, K extends keyof S>(key: K): {l_t}<S, S[K]> {{
  const get = (s: S): S[K] => s[key];
  const set = (s: S, a: S[K]): S => (Object.is(s[key], a) ? s : {{ ...s, [key]: a }});
  const over = (s: S, fn: (a: S[K]) => S[K]): S => set(s, fn(get(s)));
  return {{ get, set, over }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
type User = {{ readonly name: string; readonly age: number }};
const ageLens = {fn_name}<User, "age">("age");
const u: User = {{ name: "Ada", age: 30 }};
assertEq(ageLens.get(u), 30);
const u2 = ageLens.over(u, (a) => a + 1);
assertEq(u2, {{ name: "Ada", age: 31 }});
assertEq(u.age, 30);
assert(ageLens.set(u, 30) === u);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement `{l_t}<S, A>` and `{fn_name}` preserving reference identity on no-op `set`.", api, code, test, idx))
        idx += 1

    # Archetype 2: Lens composition (`composeLens`)
    for l_t, fn_name in [("FocusLens", "composeLenses"), ("PathLens", "chainLenses"), ("NestedOptic", "composeOptics")]:
        api = f"export interface {l_t}<S, A> {{ get(s: S): A; set(s: S, a: A): S; }}\nexport function {fn_name}<S, M, A>(outer: {l_t}<S, M>, inner: {l_t}<M, A>): {l_t}<S, A>;"
        code = f"""
export interface {l_t}<S, A> {{
  get(s: S): A;
  set(s: S, a: A): S;
}}

export function {fn_name}<S, M, A>(
  outer: {l_t}<S, M>,
  inner: {l_t}<M, A>,
): {l_t}<S, A> {{
  return {{
    get: (s: S): A => inner.get(outer.get(s)),
    set: (s: S, a: A): S => outer.set(s, inner.set(outer.get(s), a)),
  }};
}}
"""
        test = f"""
import {{ {fn_name}, type {l_t} }} from "./solution.js";
type Inner = {{ count: number }};
type Outer = {{ inner: Inner; label: string }};
const l1: {l_t}<Outer, Inner> = {{ get: (o) => o.inner, set: (o, inner) => ({{ ...o, inner }}) }};
const l2: {l_t}<Inner, number> = {{ get: (i) => i.count, set: (i, count) => ({{ ...i, count }}) }};
const deep = {fn_name}(l1, l2);
const orig: Outer = {{ inner: {{ count: 1 }}, label: "x" }};
const next = deep.set(orig, 9);
assertEq(deep.get(next), 9);
assertEq(orig.inner.count, 1);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement immutable lens composition `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 3: Array-index Optional optic (under noUncheckedIndexedAccess)
    for o_t, fn_name in [("IndexOptic", "arrayIndexOptic"), ("ElemPrism", "optionalAtIndex"), ("SliceOptic", "makeIndexOptional")]:
        api = f"export interface {o_t}<T> {{ get(arr: readonly T[]): T | undefined; set(arr: readonly T[], val: T): T[]; modify(arr: readonly T[], fn: (v: T) => T): T[]; }}\nexport function {fn_name}<T>(index: number): {o_t}<T>;"
        code = f"""
export interface {o_t}<T> {{
  get(arr: readonly T[]): T | undefined;
  set(arr: readonly T[], val: T): T[];
  modify(arr: readonly T[], fn: (v: T) => T): T[];
}}

export function {fn_name}<T>(index: number): {o_t}<T> {{
  const inBounds = (arr: readonly T[]): boolean =>
    Number.isInteger(index) && index >= 0 && index < arr.length;

  return {{
    get: (arr) => (inBounds(arr) ? arr[index] : undefined),
    set: (arr, val) => {{
      if (!inBounds(arr)) return [...arr];
      const next = [...arr];
      next[index] = val;
      return next;
    }},
    modify: (arr, fn) => {{
      if (!inBounds(arr)) return [...arr];
      const cur = arr[index] as T;
      const next = [...arr];
      next[index] = fn(cur);
      return next;
    }},
  }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const at1 = {fn_name}<number>(1);
const src = [10, 20, 30];
assertEq(at1.get(src), 20);
assertEq(at1.modify(src, (x) => x + 5), [10, 25, 30]);
assertEq(src, [10, 20, 30]);
const oob = {fn_name}<number>(9);
assertEq(oob.get(src), undefined);
assertEq(oob.set(src, 99), [10, 20, 30]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement `{o_t}<T>` and `{fn_name}` safely handling out-of-bounds indices without mutating input.", api, code, test, idx))
        idx += 1

    # Archetype 4: Union Prism optic (`preview`, `review`, `modify`)
    for p_t, fn_name in [("UnionPrism", "makeVariantPrism"), ("TagPrism", "prismByKind"), ("BranchOptic", "createKindPrism")]:
        api = f"export interface {p_t}<U, V extends U> {{ preview(u: U): V | undefined; review(v: V): U; modify(u: U, fn: (v: V) => V): U; }}\nexport function {fn_name}<U extends {{ readonly kind: string }}, K extends U['kind']>(kind: K): {p_t}<U, Extract<U, {{ readonly kind: K }}>>;"
        code = f"""
export interface {p_t}<U, V extends U> {{
  preview(u: U): V | undefined;
  review(v: V): U;
  modify(u: U, fn: (v: V) => V): U;
}}

export function {fn_name}<
  U extends {{ readonly kind: string }},
  K extends U["kind"],
>(kind: K): {p_t}<U, Extract<U, {{ readonly kind: K }}>> {{
  type V = Extract<U, {{ readonly kind: K }}>;
  const isV = (u: U): u is V => u.kind === kind;
  return {{
    preview: (u) => (isV(u) ? u : undefined),
    review: (v) => v,
    modify: (u, fn) => (isV(u) ? fn(u) : u),
  }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
type Shape = {{ readonly kind: "circle"; readonly r: number }} | {{ readonly kind: "box"; readonly w: number }};
const circlePrism = {fn_name}<Shape, "circle">("circle");
const c: Shape = {{ kind: "circle", r: 3 }};
const b: Shape = {{ kind: "box", w: 5 }};
assertEq(circlePrism.preview(c)?.r, 3);
assertEq(circlePrism.preview(b), undefined);
assertEq(circlePrism.modify(c, (x) => ({{ ...x, r: x.r * 2 }})), {{ kind: "circle", r: 6 }});
assertEq(circlePrism.modify(b, (x) => x), b);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "hard", f"Implement union prism `{p_t}` and `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 5: Record-key lens with default value on get
    for l_t, fn_name in [("DefaultRecordLens", "recordKeyLens"), ("MapDefaultOptic", "dictKeyOptic"), ("FallbackKeyLens", "makeRecordLens")]:
        api = f"export interface {l_t}<V> {{ get(rec: Readonly<Record<string, V>>): V; set(rec: Readonly<Record<string, V>>, val: V): Record<string, V>; remove(rec: Readonly<Record<string, V>>): Record<string, V>; }}\nexport function {fn_name}<V>(key: string, defaultValue: V): {l_t}<V>;"
        code = f"""
export interface {l_t}<V> {{
  get(rec: Readonly<Record<string, V>>): V;
  set(rec: Readonly<Record<string, V>>, val: V): Record<string, V>;
  remove(rec: Readonly<Record<string, V>>): Record<string, V>;
}}

export function {fn_name}<V>(key: string, defaultValue: V): {l_t}<V> {{
  return {{
    get: (rec) => (Object.hasOwn(rec, key) ? (rec[key] as V) : defaultValue),
    set: (rec, val) => ({{ ...rec, [key]: val }}),
    remove: (rec) => {{
      const copy: Record<string, V> = {{ ...rec }};
      delete copy[key];
      return copy;
    }},
  }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const l = {fn_name}("retries", 3);
assertEq(l.get({{}}), 3);
const updated = l.set({{ a: 1 }}, 0);
assertEq(l.get(updated), 0);
assertEq(l.remove(updated), {{ a: 1 }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement `{l_t}<V>` and `{fn_name}` using `Object.hasOwn` safely.", api, code, test, idx))
        idx += 1

    # Archetype 6: Multi-field immutable batch updater (`patchFields`)
    for fn_name, t_name in [
        ("applyTypedUpdaters", "FieldUpdaterMap"),
        ("transformSelectedProps", "PropMutatorMap"),
        ("evolveRecord", "RecordEvolvers"),
    ]:
        api = f"export type {t_name}<T> = {{ readonly [K in keyof T]?: (cur: T[K]) => T[K] }};\nexport function {fn_name}<T extends Record<string, unknown>>(obj: T, updaters: {t_name}<T>): T;"
        code = f"""
export type {t_name}<T> = {{
  readonly [K in keyof T]?: (cur: T[K]) => T[K];
}};

export function {fn_name}<T extends Record<string, unknown>>(
  obj: T,
  updaters: {t_name}<T>,
): T {{
  const next = {{ ...obj }};
  for (const key of Object.keys(updaters) as Array<keyof T>) {{
    const fn = updaters[key];
    if (fn !== undefined) {{
      next[key] = fn(obj[key]);
    }}
  }}
  return next;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const s = {{ count: 1, tag: "v1", ok: true }};
const s2 = {fn_name}(s, {{ count: (c) => c + 10, tag: (t) => t.toUpperCase() }});
assertEq(s2, {{ count: 11, tag: "V1", ok: true }});
assertEq(s.count, 1);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement mapped updater type `{t_name}<T>` and immutable evolver `{fn_name}`.", api, code, test, idx))
        idx += 1

    return out


def _build_val_di_container() -> list[TsSpec]:
    fam = "val_gen_di_container"
    out: list[TsSpec] = []
    idx = 0

    # 6 archetypes x 3 variants = 18 held-out val tasks
    # Archetype 1: Strongly-typed service token DI container with lazy singletons
    for tok_t, cls_name in [("ServiceToken", "TypedContainer"), ("InjectKey", "ServiceLocator"), ("DepToken", "LazyDiContainer")]:
        api = f"export interface {tok_t}<T> {{ readonly name: string; readonly __phantom?: T; }}\nexport function createToken<T>(name: string): {tok_t}<T>;\nexport class {cls_name} {{ registerSingleton<T>(token: {tok_t}<T>, factory: (c: {cls_name}) => T): this; registerTransient<T>(token: {tok_t}<T>, factory: (c: {cls_name}) => T): this; resolve<T>(token: {tok_t}<T>): T; }}"
        code = f"""
export interface {tok_t}<T> {{
  readonly name: string;
  readonly __phantom?: T;
}}

export function createToken<T>(name: string): {tok_t}<T> {{
  return {{ name }};
}}

interface Entry {{
  readonly singleton: boolean;
  readonly factory: (c: {cls_name}) => unknown;
  cached?: boolean;
  value?: unknown;
}}

export class {cls_name} {{
  private readonly entries = new Map<{tok_t}<unknown>, Entry>();
  private readonly resolving = new Set<{tok_t}<unknown>>();

  registerSingleton<T>(token: {tok_t}<T>, factory: (c: {cls_name}) => T): this {{
    this.entries.set(token as {tok_t}<unknown>, {{ singleton: true, factory }});
    return this;
  }}

  registerTransient<T>(token: {tok_t}<T>, factory: (c: {cls_name}) => T): this {{
    this.entries.set(token as {tok_t}<unknown>, {{ singleton: false, factory }});
    return this;
  }}

  resolve<T>(token: {tok_t}<T>): T {{
    const key = token as {tok_t}<unknown>;
    const entry = this.entries.get(key);
    if (!entry) throw new Error(`Unregistered token: ${{token.name}}`);
    if (entry.singleton && entry.cached) return entry.value as T;
    if (this.resolving.has(key)) throw new Error(`Circular dependency: ${{token.name}}`);
    this.resolving.add(key);
    try {{
      const val = entry.factory(this) as T;
      if (entry.singleton) {{
        entry.cached = true;
        entry.value = val;
      }}
      return val;
    }} finally {{
      this.resolving.delete(key);
    }}
  }}
}}
"""
        test = f"""
import {{ createToken, {cls_name} }} from "./solution.js";
const cfgTok = createToken<{{ port: number }}>("cfg");
const seqTok = createToken<number>("seq");
let n = 0;
const c = new {cls_name}()
  .registerSingleton(cfgTok, () => ({{ port: 8080 }}))
  .registerTransient(seqTok, () => ++n);
const a = c.resolve(cfgTok);
const b = c.resolve(cfgTok);
assert(a === b && a.port === 8080);
assertEq([c.resolve(seqTok), c.resolve(seqTok)], [1, 2]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "hard", f"Implement `{tok_t}<T>`, `createToken`, and `{cls_name}` with singleton caching, transient creation, and cycle detection.", api, code, test, idx))
        idx += 1

    # Archetype 2: Scoped child DI container inheriting parent bindings
    for cls_name in ["ScopedDiContainer", "HierarchicalContainer", "LayeredRegistry"]:
        api = f"export class {cls_name}<M extends Record<string, unknown>> {{ constructor(parent?: {cls_name}<M>); set<K extends keyof M>(key: K, value: M[K]): this; get<K extends keyof M>(key: K): M[K]; has<K extends keyof M>(key: K): boolean; createChild(): {cls_name}<M>; }}"
        code = f"""
export class {cls_name}<M extends Record<string, unknown>> {{
  private readonly parent: {cls_name}<M> | undefined;
  private readonly own = new Map<keyof M, unknown>();

  constructor(parent?: {cls_name}<M>) {{
    this.parent = parent;
  }}

  set<K extends keyof M>(key: K, value: M[K]): this {{
    this.own.set(key, value);
    return this;
  }}

  has<K extends keyof M>(key: K): boolean {{
    return this.own.has(key) || (this.parent ? this.parent.has(key) : false);
  }}

  get<K extends keyof M>(key: K): M[K] {{
    if (this.own.has(key)) return this.own.get(key) as M[K];
    if (this.parent) return this.parent.get(key);
    throw new Error(`Missing binding: ${{String(key)}}`);
  }}

  createChild(): {cls_name}<M> {{
    return new {cls_name}<M>(this);
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
type Services = {{ env: string; reqId: number }};
const root = new {cls_name}<Services>().set("env", "prod");
const child = root.createChild().set("reqId", 7);
assertEq(child.get("env"), "prod");
assertEq(child.get("reqId"), 7);
child.set("env", "staging");
assertEq(root.get("env"), "prod");
assertEq(child.get("env"), "staging");
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement scoped generic container `{cls_name}<M>` with parent lookup and non-mutating child overrides.", api, code, test, idx))
        idx += 1

    # Archetype 3: Type-enriching middleware chain (`pipe` returning expanded context `Ctx & Extra`)
    for cls_name in ["ContextChain", "TypedMiddlewareFlow", "EnrichPipeline"]:
        api = f"export class {cls_name}<In, Out> {{ static start<T>(): {cls_name}<T, T>; add<Extra extends Record<string, unknown>>(step: (ctx: Out) => Extra): {cls_name}<In, Out & Extra>; run(input: In): Out; }}"
        code = f"""
export class {cls_name}<In, Out> {{
  private readonly fn: (input: In) => Out;

  private constructor(fn: (input: In) => Out) {{
    this.fn = fn;
  }}

  static start<T>(): {cls_name}<T, T> {{
    return new {cls_name}<T, T>((x) => x);
  }}

  add<Extra extends Record<string, unknown>>(
    step: (ctx: Out) => Extra,
  ): {cls_name}<In, Out & Extra> {{
    return new {cls_name}<In, Out & Extra>((input: In) => {{
      const cur = this.fn(input);
      const extra = step(cur);
      return {{ ...cur, ...extra }} as Out & Extra;
    }});
  }}

  run(input: In): Out {{
    return this.fn(input);
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
const flow = {cls_name}
  .start<{{ raw: string }}>()
  .add((c) => ({{ len: c.raw.length }}))
  .add((c) => ({{ big: c.len > 3 }}));
const out = flow.run({{ raw: "knurl" }});
const b: boolean = out.big;
assertEq([out.len, b], [5, true]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "hard", f"Implement type-accumulating context builder `{cls_name}<In, Out>`.", api, code, test, idx))
        idx += 1

    # Archetype 4: Typed plugin hook waterfall (`applyWaterfall` transforms value sequentially)
    for cls_name in ["TypedHookBus", "PluginWaterfall", "HookRegistry"]:
        api = f"export class {cls_name}<Hooks extends Record<string, unknown>> {{ tap<K extends keyof Hooks>(name: K, fn: (val: Hooks[K]) => Hooks[K]): () => void; runWaterfall<K extends keyof Hooks>(name: K, initial: Hooks[K]): Hooks[K]; }}"
        code = f"""
export class {cls_name}<Hooks extends Record<string, unknown>> {{
  private readonly hooks = new Map<keyof Hooks, Array<(v: never) => unknown>>();

  tap<K extends keyof Hooks>(name: K, fn: (val: Hooks[K]) => Hooks[K]): () => void {{
    const list = this.hooks.get(name) ?? [];
    const ref = fn as (v: never) => unknown;
    list.push(ref);
    this.hooks.set(name, list);
    return () => {{
      const cur = this.hooks.get(name);
      if (!cur) return;
      const i = cur.indexOf(ref);
      if (i >= 0) cur.splice(i, 1);
    }};
  }}

  runWaterfall<K extends keyof Hooks>(name: K, initial: Hooks[K]): Hooks[K] {{
    const list = (this.hooks.get(name) ?? []) as Array<(v: Hooks[K]) => Hooks[K]>;
    let acc = initial;
    for (const fn of list) acc = fn(acc);
    return acc;
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
type H = {{ title: string; score: number }};
const reg = new {cls_name}<H>();
reg.tap("title", (s) => s.trim());
reg.tap("title", (s) => s.toUpperCase());
assertEq(reg.runWaterfall("title", "  hi "), "HI");
assertEq(reg.runWaterfall("score", 5), 5);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement typed plugin waterfall registry `{cls_name}<Hooks>`.", api, code, test, idx))
        idx += 1

    # Archetype 5: Composable typed validator combinator (`object`, `string`, `number`, `optional`)
    for res_t, fn_obj in [
        ("ParseRes", "makeObjectValidator"),
        ("CheckOut", "buildRecordSchema"),
        ("DecodeOutcome", "createStructValidator"),
    ]:
        api = f"export type {res_t}<T> = {{ readonly ok: true; readonly value: T }} | {{ readonly ok: false; readonly errors: string[] }};\nexport type FieldValidator<T> = (v: unknown) => {res_t}<T>;\nexport type InferShape<S extends Record<string, FieldValidator<unknown>>> = {{ [K in keyof S]: S[K] extends FieldValidator<infer U> ? U : never }};\nexport function {fn_obj}<S extends Record<string, FieldValidator<unknown>>>(shape: S): FieldValidator<InferShape<S>>;"
        code = f"""
export type {res_t}<T> =
  | {{ readonly ok: true; readonly value: T }}
  | {{ readonly ok: false; readonly errors: string[] }};

export type FieldValidator<T> = (v: unknown) => {res_t}<T>;

export type InferShape<S extends Record<string, FieldValidator<unknown>>> = {{
  [K in keyof S]: S[K] extends FieldValidator<infer U> ? U : never;
}};

export function {fn_obj}<S extends Record<string, FieldValidator<unknown>>>(
  shape: S,
): FieldValidator<InferShape<S>> {{
  return (input: unknown): {res_t}<InferShape<S>> => {{
    if (input === null || typeof input !== "object" || Array.isArray(input)) {{
      return {{ ok: false, errors: ["expected object"] }};
    }}
    const src = input as Record<string, unknown>;
    const out: Record<string, unknown> = {{}};
    const errors: string[] = [];
    for (const [key, validator] of Object.entries(shape)) {{
      const r = validator(src[key]);
      if (r.ok) out[key] = r.value;
      else errors.push(...r.errors.map((e) => `${{key}}: ${{e}}`));
    }}
    return errors.length > 0
      ? {{ ok: false, errors }}
      : {{ ok: true, value: out as InferShape<S> }};
  }};
}}
"""
        test = f"""
import {{ {fn_obj}, type FieldValidator }} from "./solution.js";
const strV: FieldValidator<string> = (v) => typeof v === "string" ? {{ ok: true, value: v }} : {{ ok: false, errors: ["not string"] }};
const numV: FieldValidator<number> = (v) => typeof v === "number" ? {{ ok: true, value: v }} : {{ ok: false, errors: ["not number"] }};
const userV = {fn_obj}({{ name: strV, age: numV }});
const ok = userV({{ name: "Ada", age: 30 }});
assert(ok.ok);
const age: number = ok.value.age;
assertEq([ok.value.name, age], ["Ada", 30]);
const bad = userV({{ name: 1, age: "x" }});
assert(!bad.ok && bad.errors.length === 2);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "hard", f"Implement schema inference type `InferShape<S>` and struct validator combinator `{fn_obj}`.", api, code, test, idx))
        idx += 1

    # Archetype 6: Onion-style async middleware composer (`composeMiddleware`)
    for mw_t, fn_name in [
        ("AsyncMiddleware", "composeOnion"),
        ("RequestHandler", "composeAsyncStack"),
        ("StageMiddleware", "buildMiddlewareChain"),
    ]:
        api = f"export type {mw_t}<Ctx> = (ctx: Ctx, next: () => Promise<void>) => Promise<void>;\nexport function {fn_name}<Ctx>(middlewares: readonly {mw_t}<Ctx>[]): (ctx: Ctx) => Promise<void>;"
        code = f"""
export type {mw_t}<Ctx> = (ctx: Ctx, next: () => Promise<void>) => Promise<void>;

export function {fn_name}<Ctx>(
  middlewares: readonly {mw_t}<Ctx>[],
): (ctx: Ctx) => Promise<void> {{
  return async (ctx: Ctx): Promise<void> => {{
    let lastIndex = -1;
    const dispatch = async (i: number): Promise<void> => {{
      if (i <= lastIndex) throw new Error("next() called multiple times");
      lastIndex = i;
      const fn = middlewares[i];
      if (!fn) return;
      await fn(ctx, () => dispatch(i + 1));
    }};
    await dispatch(0);
  }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  const trace: string[] = [];
  const run = {fn_name}<{{ trace: string[] }}>([
    async (c, next) => {{ c.trace.push("a-in"); await next(); c.trace.push("a-out"); }},
    async (c, next) => {{ c.trace.push("b-in"); await next(); c.trace.push("b-out"); }},
  ]);
  await run({{ trace }});
  assertEq(trace, ["a-in", "b-in", "b-out", "a-out"]);
  const bad = {fn_name}<null>([async (_c, next) => {{ await next(); await next(); }}]);
  await assertRejects(() => bad(null), "multiple times");
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "hard", f"Implement onion-style async middleware composer `{fn_name}` detecting duplicate `next()` invocations.", api, code, test, idx))
        idx += 1

    return out


def build_generics_specs() -> list[TsSpec]:
    specs: list[TsSpec] = []
    specs.extend(_build_mapped_transforms())
    specs.extend(_build_conditional_extract())
    specs.extend(_build_template_literal_paths())
    specs.extend(_build_typed_event_bus())
    specs.extend(_build_query_builder())
    specs.extend(_build_result_monad())
    specs.extend(_build_option_monad())
    specs.extend(_build_branded_phantom())
    specs.extend(_build_val_lens_optics())
    specs.extend(_build_val_di_container())
    return specs
