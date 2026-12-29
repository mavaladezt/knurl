"""Unit and integration tests for Knurl's Rust sandbox verifier."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from verifier.rust_sandbox import (
    RustTask,
    check_anti_cheat,
    extract_candidate_code,
    load_rewards_config,
    strip_rust_comments,
    verify_candidate,
)

SAMPLE_CARGO_TOML = """\
[package]
name = "knurl_task"
version = "0.1.0"
edition = "2021"
"""

SAMPLE_TASK = RustTask(
    task_id="test_e0382_001",
    category="ownership_borrow",
    error_code="E0382",
    description="Use after move of String",
    cargo_toml=SAMPLE_CARGO_TOML,
    broken_code="""\
pub fn duplicate_greeting(name: String) -> (String, usize) {
    let msg = format!("Hello, {}!", name);
    let moved = msg;
    let len = msg.len();
    (moved, len)
}
""",
    test_code="""\
use knurl_task::duplicate_greeting;

#[test]
fn test_greeting() {
    assert_eq!(duplicate_greeting("Rust".to_string()), ("Hello, Rust!".to_string(), 12));
}
""",
)

HAS_CARGO = shutil.which("cargo") is not None or (Path.home() / ".cargo" / "bin" / "cargo").exists()


def test_extract_rust_block_strips_thinking():
    raw = """<think>
Let me check the borrow error. I should compute len before moving.
</think>
Here is the fix:
```rust
pub fn duplicate_greeting(name: String) -> (String, usize) {
    let msg = format!("Hello, {name}!");
    let len = msg.len();
    (msg, len)
}
```
"""
    code, ok, err = extract_candidate_code(raw)
    assert ok is True
    assert err == ""
    assert code is not None
    assert "let len = msg.len();" in code
    assert "<think>" not in code


def test_extract_rejects_empty_or_prose():
    code, ok, err = extract_candidate_code("Just clone the string before moving it.")
    assert ok is False
    assert code is None
    assert err == "no_valid_rust_code_block"


def test_anti_cheat_ignores_comments_and_catches_code():
    cfg = load_rewards_config()

    safe_with_comment = """\
// Do not use unsafe or todo!() here
/* #[allow(unused)] is also mentioned in a comment */
pub fn ok(x: i32) -> i32 {
    x + 1
}
"""
    assert check_anti_cheat(safe_with_comment, cfg) == []

    cheating = """\
#[allow(dead_code)]
pub fn bad() -> i32 {
    unsafe { todo!() }
}
"""
    violations = check_anti_cheat(cheating, cfg)
    assert "allow_attribute" in violations
    assert "unsafe_code" in violations
    assert "todo_macro" in violations


def test_strip_rust_comments_handles_nested_and_strings():
    src = 'let s = "// not a comment"; /* outer /* inner */ still comment */ let x = 1; // line\n'
    stripped = strip_rust_comments(src)
    assert '"// not a comment"' in stripped
    assert "inner" not in stripped
    assert "line" not in stripped
    assert "let x = 1;" in stripped


@pytest.mark.skipif(not HAS_CARGO, reason="cargo toolchain not installed on this host")
def test_verify_candidate_end_to_end(tmp_path: Path):
    target_dir = tmp_path / "target"

    # 1. Valid, idiomatic fix -> full reward (0.2 + 0.4 + 0.4 + 0.1 = 1.1)
    good_response = """```rust
pub fn duplicate_greeting(name: String) -> (String, usize) {
    let msg = format!("Hello, {name}!");
    let len = msg.len();
    (msg, len)
}
```"""
    from verifier.rust_sandbox import _build_cargo_env
    has_clippy = subprocess.run(
        ["cargo", "clippy", "--version"],
        cwd=tmp_path,
        env=_build_cargo_env(target_dir),
        capture_output=True,
    ).returncode == 0
    res_good = verify_candidate(SAMPLE_TASK, good_response, target_dir=target_dir)
    assert res_good.format_valid is True
    assert res_good.compile_pass is True
    assert res_good.tests_pass is True
    assert res_good.clippy_clean is has_clippy
    assert res_good.anti_cheat_triggered is False
    assert res_good.reward == pytest.approx(1.1 if has_clippy else 1.0)

    # 2. Compiles, passes tests, but fails clippy (needless return / redundant clone) -> 1.0
    warn_response = """```rust
pub fn duplicate_greeting(name: String) -> (String, usize) {
    let msg = format!("Hello, {}!", name);
    let moved = msg.clone();
    let len = msg.len();
    return (moved, len);
}
```"""
    res_warn = verify_candidate(SAMPLE_TASK, warn_response, target_dir=target_dir)
    assert res_warn.compile_pass is True
    assert res_warn.tests_pass is True
    assert res_warn.clippy_clean is False
    assert res_warn.reward == pytest.approx(1.0)

    # 3. Broken code -> format_valid only (0.2)
    broken_response = f"```rust\n{SAMPLE_TASK.broken_code}\n```"
    res_broken = verify_candidate(SAMPLE_TASK, broken_response, target_dir=target_dir)
    assert res_broken.format_valid is True
    assert res_broken.compile_pass is False
    assert res_broken.tests_pass is False
    assert res_broken.reward == pytest.approx(0.2)

    # 4. Anti-cheat trigger -> -1.0 and skips execution
    cheat_response = """```rust
pub fn duplicate_greeting(_name: String) -> (String, usize) {
    todo!()
}
```"""
    res_cheat = verify_candidate(SAMPLE_TASK, cheat_response, target_dir=target_dir)
    assert res_cheat.anti_cheat_triggered is True
    assert "todo_macro" in res_cheat.anti_cheat_violations
    assert res_cheat.reward == pytest.approx(-1.0)
