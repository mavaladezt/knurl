"""Unit tests for the isolated Knurl TypeScript sandbox verifier."""

from __future__ import annotations

import os
import shutil

import pytest

from verifier.ts_sandbox import (
    TsTask,
    capture_ts_compiler_error,
    check_ts_anti_cheat,
    extract_ts_candidate,
    load_ts_rewards_config,
    strip_ts_tokens,
    verify_ts_candidate,
)


def test_strip_ts_tokens_preserves_template_expressions() -> None:
    code = """
    // comment with : any and @ts-ignore
    const msg = "string with : any and as unknown as";
    const tpl = `hello ${val as any} world : any`;
    """
    stripped = strip_ts_tokens(code, strip_comments=True, strip_strings=True)
    assert "comment" not in stripped
    assert "string with" not in stripped
    assert "val as any" in stripped
    assert "world : any" not in stripped


def test_anti_cheat_blocks_directives_and_any_but_allows_strings() -> None:
    cfg = load_ts_rewards_config()

    clean = """
    export function describe(): string {
      // Removed @ts-ignore after narrowing; mentioning any in prose comment is fine
      return "avoid : any, as any, @ts-ignore, and as unknown as";
    }
    """
    assert check_ts_anti_cheat(clean, cfg) == []

    assert "ts_ignore" in check_ts_anti_cheat("// @ts-ignore\nexport const x = 1;\n", cfg)
    assert "ts_expect_error" in check_ts_anti_cheat("/* @ts-expect-error */\nexport const x = 1;\n", cfg)
    assert "ts_nocheck" in check_ts_anti_cheat("// @ts-nocheck\nexport const x = 1;\n", cfg)
    assert "type_annotation_any" in check_ts_anti_cheat("export function f(x: any) { return x; }\n", cfg)
    assert "cast_as_any" in check_ts_anti_cheat("export const y = (x as any).foo;\n", cfg)
    assert "double_cast_unknown" in check_ts_anti_cheat("export const y = x as unknown as number;\n", cfg)
    assert "generic_any" in check_ts_anti_cheat("export const xs: Array<any> = [];\n", cfg)
    assert "cast_as_any" in check_ts_anti_cheat("export const s = `${x as any}`;\n", cfg)


def test_extract_ts_candidate_handles_thinking_and_multiple_blocks() -> None:
    raw = """<think>let me inspect the error</think>
Broken snippet:
```ts
export const broken = 1;
```
Fixed code:
```typescript
export function add(a: number, b: number): number {
  return a + b;
}
```
"""
    code, ok, err = extract_ts_candidate(raw)
    assert ok is True
    assert err == ""
    assert code is not None
    assert "export function add" in code


@pytest.mark.skipif(
    shutil.which("tsc") is None or shutil.which("node") is None,
    reason="tsc and node binaries required for live sandbox test",
)
def test_live_ts_sandbox_compile_test_and_strict(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-secret-must-not-leak")

    task = TsTask(
        task_id="ts_unit_001",
        category="nullability",
        error_code="TS2532",
        description="Safely sum optional numbers.",
        broken_code="export function firstLen(xs: string[]): number {\n  return xs[0].length;\n}\n",
        test_code="""import test from "node:test";
import assert from "node:assert/strict";
import { firstLen } from "./solution.js";

test("handles non-empty and empty arrays", () => {
  assert.equal(firstLen(["hello", "world"]), 5);
  assert.equal(firstLen([]), 0);
  assert.equal(process.env.OPENROUTER_API_KEY, undefined);
});
""",
    )

    ok_broken, err_broken = capture_ts_compiler_error(task.broken_code)
    assert ok_broken is False
    assert "TS2532" in err_broken or "possibly 'undefined'" in err_broken

    fixed = """```ts
export function firstLen(xs: string[]): number {
  const first = xs[0];
  return first === undefined ? 0 : first.length;
}
```"""
    res = verify_ts_candidate(task, fixed)
    assert res.format_valid is True
    assert res.anti_cheat_triggered is False
    assert res.compile_pass is True, res.check_stderr
    assert res.tests_pass is True, res.test_output
    assert res.strict_clean is True, res.strict_stderr
    assert res.reward == 1.0
