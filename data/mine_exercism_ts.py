"""Mine MIT-licensed Exercism TypeScript exercises into verified strict-TS repair tasks.

Reads `data/raw/exercism-typescript/exercises/practice/*`:
  - Converts `@jest/globals` tests to a zero-dependency Node `node:test` + `node:assert/strict`
    shim inline in test_code, enabling all `xit`/`xdescribe` test cases.
  - Saves solution-only indexed access failures separately for distillation.
  - Before mutation, verifies each `.meta/proof.ci.ts` passes `tsc --strict --noUncheckedIndexedAccess`,
    `node --test`, `--noUnusedLocals --noUnusedParameters`, and zero anti-cheat violations.
  - Deterministically holds out 20 unseen exercises into `data/eval_ts_exercism_v1.jsonl`
    (strictly excluded from training).
  - Applies clean-room strict-TS compiler/nullability/type/readonly/signature mutations to
    the remaining exercises, verifying every broken variant FAILS `tsc` or `node --test`
    and capturing real `tsc` diagnostics.
  - Writes verified real-world training tasks to `data/train_ts_exercism_v1.jsonl`.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from verifier.ts_sandbox import (
    TsTask,
    capture_ts_compiler_error,
    check_ts_anti_cheat,
    load_ts_rewards_config,
    verify_ts_candidate,
)

RAW_DIR = REPO_ROOT / "data" / "raw" / "exercism-typescript" / "exercises" / "practice"
OUT_TRAIN = REPO_ROOT / "data" / "train_ts_exercism_v1.jsonl"
OUT_EVAL = REPO_ROOT / "data" / "eval_ts_exercism_v1.jsonl"

OUT_NATURAL = OUT_TRAIN.with_name("train_ts_exercism_natural_null_v1.jsonl")

# Zero-dependency strict-TS Jest compatibility shim backed by node:test + node:assert/strict.
# Compiles cleanly with strict, noUncheckedIndexedAccess, noUnusedLocals, noUnusedParameters.
JEST_SHIM_TS = """import assert from 'node:assert/strict'

interface Matchers {
  not: Matchers
  toEqual(expected: unknown): void
  toStrictEqual(expected: unknown): void
  toBe(expected: unknown): void
  toBeTruthy(): void
  toBeFalsy(): void
  toBeUndefined(): void
  toBeNull(): void
  toBeDefined(): void
  toBeCloseTo(expected: number, numDigits?: number): void
  toBeGreaterThan(expected: number): void
  toBeGreaterThanOrEqual(expected: number): void
  toBeLessThan(expected: number): void
  toBeLessThanOrEqual(expected: number): void
  toContain(expected: unknown): void
  toMatch(expected: string | RegExp): void
  toBeInstanceOf(expected: Function): void
  toThrow(expected?: string | RegExp | Error | Function): void
}

function normalizeNegZero(val: unknown): unknown {
  if (Object.is(val, -0)) return 0
  if (Array.isArray(val)) return val.map(normalizeNegZero)
  if (val && typeof val === 'object' && Object.getPrototypeOf(val) === Object.prototype) {
    const out: Record<string, unknown> = {}
    for (const [k, v] of Object.entries(val as Record<string, unknown>)) {
      if (v !== undefined) out[k] = normalizeNegZero(v)
    }
    return out
  }
  return val
}

function makeMatchers(actual: unknown, negated: boolean): Matchers {
  const check = (pass: boolean, msg: string): void => {
    if (negated ? pass : !pass) {
      throw new assert.AssertionError({ message: negated ? `Expected NOT: ${msg}` : msg })
    }
  }

  const m: Matchers = {
    get not(): Matchers {
      return makeMatchers(actual, !negated)
    },
    toEqual(expected: unknown): void {
      let ok = false
      try {
        assert.deepStrictEqual(normalizeNegZero(actual), normalizeNegZero(expected))
        ok = true
      } catch {
        ok = false
      }
      check(ok, `Expected ${JSON.stringify(actual)} to equal ${JSON.stringify(expected)}`)
    },
    toStrictEqual(expected: unknown): void {
      let ok = false
      try {
        assert.deepStrictEqual(actual, expected)
        ok = true
      } catch {
        ok = false
      }
      check(ok, `Expected ${JSON.stringify(actual)} to strictly equal ${JSON.stringify(expected)}`)
    },
    toBe(expected: unknown): void {
      check(Object.is(actual, expected), `Expected ${String(actual)} to be ${String(expected)}`)
    },
    toBeTruthy(): void {
      check(Boolean(actual), `Expected ${String(actual)} to be truthy`)
    },
    toBeFalsy(): void {
      check(!Boolean(actual), `Expected ${String(actual)} to be falsy`)
    },
    toBeUndefined(): void {
      check(actual === undefined, `Expected ${String(actual)} to be undefined`)
    },
    toBeNull(): void {
      check(actual === null, `Expected ${String(actual)} to be null`)
    },
    toBeDefined(): void {
      check(actual !== undefined, `Expected value to be defined`)
    },
    toBeCloseTo(expected: number, numDigits = 2): void {
      const diff = Math.abs(Number(actual) - expected)
      const ok = diff < Math.pow(10, -numDigits) / 2
      check(ok, `Expected ${String(actual)} to be close to ${expected} (digits=${numDigits})`)
    },
    toBeGreaterThan(expected: number): void {
      check(Number(actual) > expected, `Expected ${String(actual)} > ${expected}`)
    },
    toBeGreaterThanOrEqual(expected: number): void {
      check(Number(actual) >= expected, `Expected ${String(actual)} >= ${expected}`)
    },
    toBeLessThan(expected: number): void {
      check(Number(actual) < expected, `Expected ${String(actual)} < ${expected}`)
    },
    toBeLessThanOrEqual(expected: number): void {
      check(Number(actual) <= expected, `Expected ${String(actual)} <= ${expected}`)
    },
    toContain(expected: unknown): void {
      const ok =
        typeof actual === 'string'
          ? actual.includes(String(expected))
          : Array.isArray(actual)
            ? actual.includes(expected)
            : false
      check(ok, `Expected ${JSON.stringify(actual)} to contain ${JSON.stringify(expected)}`)
    },
    toMatch(expected: string | RegExp): void {
      const s = String(actual)
      const ok = expected instanceof RegExp ? expected.test(s) : s.includes(expected)
      check(ok, `Expected "${s}" to match ${String(expected)}`)
    },
    toBeInstanceOf(expected: Function): void {
      check(actual instanceof expected, `Expected value to be instance of ${expected.name}`)
    },
    toThrow(expected?: string | RegExp | Error | Function): void {
      if (typeof actual !== 'function') {
        throw new assert.AssertionError({ message: 'toThrow requires a function' })
      }
      let threw = false
      let caught: unknown = undefined
      try {
        ;(actual as () => unknown)()
      } catch (err: unknown) {
        threw = true
        caught = err
      }
      if (negated) {
        check(threw, 'Expected function not to throw')
        return
      }
      if (!threw) {
        check(false, 'Expected function to throw, but it did not')
        return
      }
      if (expected === undefined) {
        check(true, '')
        return
      }
      const msg = caught instanceof Error ? caught.message : String(caught)
      if (typeof expected === 'string') {
        check(msg.includes(expected), `Expected error "${msg}" to include "${expected}"`)
      } else if (expected instanceof RegExp) {
        check(expected.test(msg), `Expected error "${msg}" to match ${String(expected)}`)
      } else if (expected instanceof Error) {
        check(msg === expected.message, `Expected error "${msg}" to equal "${expected.message}"`)
      } else if (typeof expected === 'function') {
        check(caught instanceof expected, `Expected error to be instance of ${expected.name}`)
      }
    },
  }

  return m
}

function expect(actual: unknown): Matchers {
  return makeMatchers(actual, false)
}
"""


def _rewrite_test_file(test_txt: str, slug: str) -> str | None:
    # Skip custom Jest extenders (e.g. expect.extend)
    if "expect.extend" in test_txt or "from 'expect'" in test_txt or 'from "expect"' in test_txt:
        return None
    # Import only used bindings. Aliasing skipped suites to live Node suites enables them.
    jest_import = re.compile(
        r"""(?m)^[ \t]*import\s*\{([^{}]*)\}\s*from\s*['"]@jest/globals['"][ \t]*;?[ \t]*"""
    )
    out = jest_import.sub("", test_txt)
    bindings = {"describe": "describe", "xdescribe": "describe", "it": "it", "xit": "it",
                "test": "it", "beforeEach": "beforeEach", "afterEach": "afterEach"}
    imports = []
    shim = ""
    for clause in jest_import.findall(test_txt):
        for item in clause.split(","):
            if not item.strip():
                continue
            name, _, alias = item.strip().partition(" as ")
            local = alias or name
            if not re.search(rf"\b{re.escape(local)}\s*(?=[(.])", out):
                continue
            if name == "expect":
                shim = JEST_SHIM_TS.replace("function expect(", f"function {local}(")
            elif name in bindings:
                target = bindings[name]
                imports.append(target if target == local else f"{target} as {local}")
            else:
                return None
    if imports:
        shim = "import { " + ", ".join(imports) + " } from 'node:test'\n" + shim
    # Rewrite local exercise import (`./slug.ts` or `./slug`) to `./solution.js`
    out = re.sub(
        rf"""from\s+['"]\./{re.escape(slug)}(?:\.ts|\.js)?['"]""",
        "from './solution.js'",
        out,
    )
    return shim + "\n" + out.lstrip()


def _generate_mutations(src: str) -> list[tuple[str, str, str]]:
    """Return list of (mut_name, category, broken_code) for a valid strict-TS source file."""
    muts: list[tuple[str, str, str]] = []

    seen = {src}

    def mutate(name, category, pattern, replacement):
        broken = re.sub(pattern, replacement, src, count=1, flags=re.MULTILINE)
        if broken not in seen:
            seen.add(broken)
            muts.append((name, category, broken))

    null = "nullability"
    guard = "guards_overloads"
    generic = "generics_inference"
    readonly = "readonly_variance"
    param = r"(\bfunction\s+\w+\s*(?:<[^>]+>)?\s*\(\s*\w+)"
    primitive = r"(string|number|boolean)"
    end = r"(?=\s*[,)=])"

    def swap(m):
        return m[1] + ("number" if m[2] == "string" else "string")

    mutate("implicit_any_param", generic, param + r"\s*:\s*(?:readonly\s+)?\w+(?:\[\])*" + end, r"\1")
    mutate("drop_default_param", null, r"""(\(\s*\w+(?:\s*:\s*\w+)?)\s*=\s*('[^']*'|"[^"]*"|\d+|true|false)""" + end,
           lambda m: m[1] if ":" in m[1] else m[1] + ": " + (
               "number" if m[2].isdigit() else "boolean" if m[2] in ("true", "false") else "string"))
    mutate("drop_nullish_fallback", null, r"""\s*\?\?\s*(?:'[^']*'|"[^"]*"|\[\]|-?\w+(?:\.\w+)*)""", "")
    mutate("wrong_return_type", guard, r"(\)\s*:\s*)" + primitive + r"(?=\s*(?:\{|=>))", swap)
    mutate("readonly_arr_mutation", readonly,
           r"(\b(\w+)\s*:\s*)(\w+\[\])(?=[\s\S]*\b\2\.(?:push|sort|splice|reverse|pop)\()", r"\1readonly \3")
    mutate("drop_null_guard", null,
           r"\bif\s*\(\s*(?:!\w+|\w+\s*===?\s*(?:null|undefined))\s*\)\s*"
           r"(?:\{\s*(?:return|throw)[^{};]*;?\s*\}|(?:return|throw)[^;\n{}]*;?)", "")
    mutate("drop_primitive_conv", guard, r"\b(?:Number|String)\(([\w.\[\]]+)\)", r"\1")
    mutate("wrong_map_key", generic, r"(\bMap<\s*)" + primitive + r"(?=\s*,)", swap)
    mutate("wrong_set_generic", generic, r"(\bSet<\s*)" + primitive + r"(?=\s*>)", swap)
    if "class " in src:
        mutate("uninit_class_prop", null,
               r"^([ \t]+(?:(?:private|protected|public|readonly)\s+)*\w+\s*:\s*[\w<>, \[\]]+?)\s*=\s*[^;\n]+", r"\1")
    mutate("drop_optional_chain", null, r"\?\.(?=[\[(])|\?\.", lambda m: "" if src[m.end():m.end()+1] in ("[", "(") else ".")
    mutate("drop_non_null_assertion", null, r"(?<=[\w\])])!(?=[.;,\s)\[]|$)", "")
    mutate("nullable_param", null, param + r"(\s*:\s*\w+(?:\[\])*)" + end, r"\1\2 | null")
    mutate("wrong_param_type", guard, r"(\(\s*\w+\s*:\s*)" + primitive + end, swap)
    mutate("wrong_array_element", generic, r"(:\s*)" + primitive + r"(?=\[\])", swap)
    mutate("drop_generic_constraint", generic, r"(<\w+)\s+extends\s+\w+(?:\[\])?(?=>)", r"\1")
    mutate("invert_typeof", guard, r"(\btypeof\s+[\w.]+\s*)===", r"\1!==")
    mutate("invert_instanceof", guard, r"\b(\w+ instanceof \w+)", r"!(\1)")
    mutate("unknown_catch", guard, r"(\bcatch\s*\(\s*(\w+)(?:\s*:\s*unknown)?\s*\)\s*\{)", r"\1\n  console.error(\2.message)\n")
    mutate("wrong_arity", guard, r"(\.(?:get|set|includes|indexOf|charAt|replace)\()[^()\n]+(\))", r"\1\2")
    mutate("wrong_overload", guard, r"(\bfunction\s+\w+\([^)\n]*\):\s*)" + primitive + r"(?=;?[ \t]*$)", swap)
    mutate("missing_return_branch", guard,
           r"(\bif\s*\([^{}\n]*\)\s*(?:\{\s*)?)return[ \t]+([^;\n{}]+)", r"\1void (\2)")
    mutate("wrong_union_member", guard, r"""(\breturn\s+)['"][\w -]+['"]""", r"\1'unknown'")
    mutate("invalid_index", null, r"(\b\w+)\[\d+\]", r"\1[\1.length]")
    mutate("wrong_predicate", guard, r"(\)\s*:\s*\w+\s+is\s+)" + primitive, swap)
    mutate("readonly_field", readonly, r"(\b(?:private|public|protected)\s+)(\w+)(?=\s*[:=])", r"\1readonly \2")
    mutate("wrong_local_type", generic, r"(\b(?:const|let)\s+\w+\s*:\s*)" + primitive + r"(?=\s*=)", swap)
    return muts


def _mine_exercise(ex_dir: Path) -> list[dict[str, Any]]:
    slug = ex_dir.name
    proof = ex_dir / ".meta" / "proof.ci.ts"
    if not proof.exists():
        return []
    test_files = sorted(ex_dir.glob("*.test.ts"))
    if len(test_files) != 1:
        return []

    ref_code = proof.read_text(encoding="utf-8")
    if len(ref_code) > 6500:
        return []

    cfg = load_ts_rewards_config()
    if check_ts_anti_cheat(ref_code, cfg):
        return []

    raw_test = test_files[0].read_text(encoding="utf-8")
    if len(raw_test) > 25000:
        return []
    test_code = _rewrite_test_file(raw_test, slug)
    if test_code is None:
        return []

    # Check if reference passes strict TS + noUncheckedIndexedAccess + tests + strict lint
    extra_files = {}
    ref_task = TsTask(
        task_id=f"exts_{slug}_ref",
        category="exercism_ts",
        error_code="REF",
        tsconfig_overrides={"noUncheckedIndexedAccess": True},
        description="",
        broken_code=ref_code,
        test_code=test_code,
        extra_files=extra_files,
        source="exercism_ts_mined",
        license="MIT",
    )
    vr = verify_ts_candidate(ref_task, ref_code, rewards_config=cfg, run_strict_lint=True, is_raw_code=True)
    if not vr.compile_pass:
        # Inspect the complete diagnostic stream before truncating anything for prompts.
        errors = [line for line in vr.check_stderr.splitlines() if re.search(r"error TS\d+:", line)]
        if not errors or not all(re.match(r"src/solution\.ts\(\d+,\d+\): error TS\d+:", line) for line in errors):
            return []
        ref_task.tsconfig_overrides = {"noUncheckedIndexedAccess": False}
        relaxed = verify_ts_candidate(ref_task, ref_code, rewards_config=cfg, run_strict_lint=False, is_raw_code=True)
        if not (relaxed.compile_pass and relaxed.tests_pass and not relaxed.anti_cheat_triggered):
            return []
        # Unsolved distillation input. The relaxed proof is not a strict reference.
        return [{
            "task_id": f"exts_{slug}_natural_null",
            "family_id": f"exercism_ts_{slug}",
            "category": "nullability",
            "error_code": errors[0].split("error ")[1].split(":")[0],
            "description": f"Fix unchecked indexed access in Exercism '{slug}' while preserving behavior.",
            "broken_code": ref_code,
            "test_code": test_code,
            "extra_files": extra_files,
            "tsconfig_overrides": {"noUncheckedIndexedAccess": True},
            "broken_compile_pass": False,
            "compiler_error": vr.check_stderr[:2400],
            "source": "exercism_ts_natural_null",
            "license": "MIT",
        }]
    if not (vr.compile_pass and vr.tests_pass and vr.strict_clean and not vr.anti_cheat_triggered):
        return []

    # Generate & verify real mutations
    results: list[dict[str, Any]] = []
    for mut_name, category, broken_code in _generate_mutations(ref_code):
        if check_ts_anti_cheat(broken_code, cfg):
            continue
        ok_comp, diag_comp = capture_ts_compiler_error(
            broken_code,
            test_code=test_code,
            extra_files=extra_files,
            timeout_seconds=15,
        )
        if not ok_comp:
            m_err = re.search(r"error (TS\d+):", diag_comp)
            if not m_err:
                continue
            err_code = m_err.group(1)
            diag = diag_comp[:2400]
            broken_compile_pass = False
        else:
            b_task = TsTask(
                task_id=f"exts_{slug}_{mut_name}",
                category=category,
                error_code="RUNTIME",
                description="",
                broken_code=broken_code,
                test_code=test_code,
                extra_files=extra_files,
            )
            b_vr = verify_ts_candidate(b_task, broken_code, rewards_config=cfg, run_strict_lint=False, is_raw_code=True)
            if not b_vr.compile_pass or b_vr.tests_pass or b_vr.test_output.startswith(("TIMEOUT", "ERROR:")):
                continue
            err_code = "RUNTIME_TEST"
            diag = (b_vr.test_output or "Runtime test failure")[:2400]
            broken_compile_pass = True

        results.append({
            "task_id": f"exts_{slug}_{mut_name}",
            "family_id": f"exercism_ts_{slug}",
            "category": category,
            "error_code": err_code,
            "description": f"Fix strict TypeScript error ({mut_name}) in Exercism '{slug}'.",
            "broken_code": broken_code.strip() + "\n",
            "reference_solution": ref_code.strip() + "\n",
            "test_code": test_code.strip() + "\n",
            "extra_files": extra_files,
            "broken_compile_pass": broken_compile_pass,
            "compiler_error": diag,
            "source": "exercism_ts_mined",
            "license": "MIT",
        })
        if len(results) >= 10:
            break

    return results


def main() -> None:
    if not RAW_DIR.exists():
        print(f"ERROR: {RAW_DIR} not found.")
        sys.exit(1)

    ex_dirs = sorted(p for p in RAW_DIR.iterdir() if p.is_dir())
    print(f"Mining {len(ex_dirs)} MIT Exercism TypeScript exercises with 8 workers...")

    natural: dict[str, dict[str, Any]] = {}
    by_ex: dict[str, list[dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_mine_exercise, d): d.name for d in ex_dirs}
        for idx, fut in enumerate(as_completed(futs), 1):
            slug = futs[fut]
            rows = fut.result()
            if rows and rows[0]["source"] == "exercism_ts_natural_null":
                natural[slug] = rows[0]
            elif rows:
                by_ex[slug] = rows
            if idx % 20 == 0 or idx == len(ex_dirs):
                total_rows = sum(len(v) for v in by_ex.values())
                print(f"  [{idx:3d}/{len(ex_dirs)}] exercises_ok={len(by_ex)} tasks={total_rows}", flush=True)

    # Deterministic 20-exercise holdout for unseen real-world TS evaluation (1 task per held-out exercise)
    slugs = sorted(by_ex.keys(), key=lambda s: hashlib.sha256(f"knurl_ts_holdout_{s}".encode()).hexdigest())
    eval_slugs = set(slugs[:20])

    eval_rows: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []
    for slug in sorted(by_ex.keys()):
        if slug in eval_slugs:
            eval_rows.append(by_ex[slug][0])
        else:
            train_rows.extend(by_ex[slug])

    OUT_TRAIN.parent.mkdir(parents=True, exist_ok=True)
    natural_slugs = sorted(natural.keys() - eval_slugs)
    with open(OUT_NATURAL, "w", encoding="utf-8") as f:
        for slug in natural_slugs:
            f.write(json.dumps(natural[slug]) + "\n")
    with open(OUT_TRAIN, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r) + "\n")
    with open(OUT_EVAL, "w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r) + "\n")

    print(f"\nDONE! Mined {len(by_ex)} unique MIT Exercism TypeScript exercises:")
    print(f"  Train: {len(train_rows)} tasks across {len(by_ex) - len(eval_slugs)} exercises -> {OUT_TRAIN}")
    print(f"  Natural: {len(natural_slugs)} strict upgrades -> {OUT_NATURAL}")
    print(f"  Eval:  {len(eval_rows)} unseen exercises -> {OUT_EVAL}")


if __name__ == "__main__":
    main()
