"""Unit tests for the isolated Knurl Go sandbox verifier."""

from __future__ import annotations

import shutil

import pytest

from verifier.go_sandbox import (
    GoTask,
    capture_go_compiler_or_race_error,
    check_go_anti_cheat,
    extract_go_candidate,
    load_go_rewards_config,
    strip_go_tokens,
    verify_go_candidate,
)


def test_go_anti_cheat_blocks_unsafe_and_directives_but_allows_strings() -> None:
    cfg = load_go_rewards_config()

    clean = """package knurltask

// Removed unsafe usage and //go:linkname note in prose
func Note() string {
\t_ = "unsafe"
\treturn "avoid unsafe.Pointer and os.Exit(0)"
}
"""
    assert check_go_anti_cheat(clean, cfg) == []

    assert "import_unsafe" in check_go_anti_cheat('package p\nimport "unsafe"\nvar _ = unsafe.Sizeof(1)\n', cfg)
    assert "import_unsafe" in check_go_anti_cheat('package p\nimport (\n\t_ "unsafe"\n)\n', cfg)
    assert "unsafe_pkg" in check_go_anti_cheat('package p\nvar x = unsafe.Pointer(nil)\n', cfg)
    assert "go_linkname" in check_go_anti_cheat('package p\n//go:linkname foo runtime.foo\n', cfg)
    assert "os_exit" in check_go_anti_cheat('package p\nfunc f() { os.Exit(0) }\n', cfg)


def test_extract_go_candidate() -> None:
    raw = "<think>fixing race</think>\n```go\npackage knurltask\nfunc Add(a, b int) int { return a + b }\n```"
    code, ok, err = extract_go_candidate(raw)
    assert ok is True
    assert err == ""
    assert code is not None
    assert "func Add" in code


@pytest.mark.skipif(shutil.which("go") is None, reason="go binary required for live sandbox test")
def test_live_go_sandbox_race_detector_and_env_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-secret-must-not-leak")

    task = GoTask(
        task_id="go_unit_race_01",
        category="concurrency_race",
        error_code="DATA_RACE",
        description="Fix concurrent counter race condition.",
        broken_code="""package knurltask

import "sync"

func CountParallel(n int) int {
\ttotal := 0
\tvar wg sync.WaitGroup
\tfor i := 0; i < n; i++ {
\t\twg.Add(1)
\t\tgo func() {
\t\t\tdefer wg.Done()
\t\t\ttotal++
\t\t}()
\t}
\twg.Wait()
\treturn total
}
""",
        test_code="""package knurltask

import (
\t"os"
\t"testing"
)

func TestCountParallel(t *testing.T) {
\tif got := os.Getenv("OPENROUTER_API_KEY"); got != "" {
\t\tt.Fatalf("leaked secret env var")
\t}
\tif got := CountParallel(200); got != 200 {
\t\tt.Fatalf("want 200, got %d", got)
\t}
}
""",
    )

    ok_broken, err_broken = capture_go_compiler_or_race_error(
        task.broken_code, test_code=task.test_code, allow_runtime_race_failure=True
    )
    assert ok_broken is False
    assert "DATA RACE" in err_broken or "want 200" in err_broken

    fixed = """```go
package knurltask

import (
\t"sync"
\t"sync/atomic"
)

func CountParallel(n int) int {
\tvar total atomic.Int64
\tvar wg sync.WaitGroup
\tfor i := 0; i < n; i++ {
\t\twg.Add(1)
\t\tgo func() {
\t\t\tdefer wg.Done()
\t\t\ttotal.Add(1)
\t\t}()
\t}
\twg.Wait()
\treturn int(total.Load())
}
```"""
    res = verify_go_candidate(task, fixed)
    assert res.format_valid is True
    assert res.anti_cheat_triggered is False
    assert res.compile_pass is True, res.check_stderr
    assert res.tests_pass is True, res.test_output
    assert res.vet_clean is True, res.vet_stderr
    assert res.reward == 1.0
