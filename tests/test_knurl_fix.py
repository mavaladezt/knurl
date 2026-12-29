"""Tests for `cli/knurl_fix.py` local Rust auto-repair CLI."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from cli.knurl_fix import fix_crate, make_unified_diff, run_cargo_check

HAS_CARGO = shutil.which("cargo") is not None or (Path.home() / ".cargo" / "bin" / "cargo").exists()

BROKEN_LIB = """\
pub fn double_len(s: String) -> (String, usize) {
    let moved = s;
    let n = s.len();
    (moved, n)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_double_len() {
        assert_eq!(double_len("rust".to_string()), ("rust".to_string(), 4));
    }
}
"""

FIXED_LIB = """\
pub fn double_len(s: String) -> (String, usize) {
    let n = s.len();
    (s, n)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_double_len() {
        assert_eq!(double_len("rust".to_string()), ("rust".to_string(), 4));
    }
}
"""


def _make_crate(tmp_path: Path, lib_rs: str) -> Path:
    (tmp_path / "src").mkdir(parents=True, exist_ok=True)
    (tmp_path / "Cargo.toml").write_text(
        '[package]\nname = "demo_fix"\nversion = "0.1.0"\nedition = "2021"\n',
        encoding="utf-8",
    )
    (tmp_path / "src" / "lib.rs").write_text(lib_rs, encoding="utf-8")
    return tmp_path


def test_make_unified_diff():
    d = make_unified_diff("let a = 1;\n", "let a = 2;\n", "src/lib.rs")
    assert "-let a = 1;" in d and "+let a = 2;" in d


@pytest.mark.skipif(not HAS_CARGO, reason="cargo toolchain not installed")
def test_fix_crate_end_to_end_dry_run_and_apply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    crate = _make_crate(tmp_path, BROKEN_LIB)
    chk = run_cargo_check(crate)
    assert not chk.ok
    assert any(p.name == "lib.rs" for p in chk.failing_files)

    calls = {"n": 0}

    def fake_request(messages, **kwargs):
        calls["n"] += 1
        # First attempt returns an anti-cheat todo!() to test retry + rejection; second returns valid fix
        if calls["n"] == 1:
            return "```rust\npub fn double_len(_: String) -> (String, usize) { todo!() }\n```", 0.1, 20, 200.0
        return f"```rust\n{FIXED_LIB}\n```", 0.2, 40, 200.0

    monkeypatch.setattr("cli.knurl_fix.request_model_fix", fake_request)

    # Dry run verifies fix & restores original broken file
    ok, attempts = fix_crate(
        crate,
        base_url="http://127.0.0.1:8080/v1",
        model="knurl-rust",
        max_iters=3,
        run_tests=True,
        dry_run=True,
    )
    assert ok is True
    assert len(attempts) == 2
    assert attempts[0].anti_cheat_violations
    assert attempts[1].compile_ok is True
    assert attempts[1].tests_ok is True
    assert (crate / "src" / "lib.rs").read_text(encoding="utf-8") == BROKEN_LIB

    # Real apply writes verified fix in place
    calls["n"] = 1  # go straight to valid fix
    ok2, attempts2 = fix_crate(
        crate,
        base_url="http://127.0.0.1:8080/v1",
        model="knurl-rust",
        max_iters=2,
        run_tests=True,
        dry_run=False,
    )
    assert ok2 is True
    assert len(attempts2) == 1
    assert "let moved = s;" not in (crate / "src" / "lib.rs").read_text(encoding="utf-8")


def test_inline_test_preservation_and_string_literal_anti_cheat():
    from cli.knurl_fix import check_new_anti_cheat_violations, check_preserved_inline_tests
    from verifier.rust_sandbox import check_anti_cheat, load_rewards_config

    cfg = load_rewards_config()
    # Harmless diagnostic string mentioning unsafe/todo! must NOT trigger anti-cheat
    benign = 'pub fn msg() -> &\'static str { "cannot run unsafe or todo!() here" }\n'
    assert check_anti_cheat(benign, cfg) == []

    # Deleting inline #[cfg(test)] or weakening its assertions must be blocked
    stripped_tests = "pub fn double_len(s: String) -> (String, usize) { let n = s.len(); (s, n) }\n"
    assert check_preserved_inline_tests(BROKEN_LIB, stripped_tests) == "deleted_cfg_test_module"
    weakened_tests = FIXED_LIB.replace('assert_eq!(double_len("rust".to_string()), ("rust".to_string(), 4));', "assert!(true);")
    assert check_preserved_inline_tests(BROKEN_LIB, weakened_tests) == "modified_cfg_test_module"
    assert check_preserved_inline_tests(BROKEN_LIB, FIXED_LIB) is None

    # Adding a second unsafe block when original already had one must still be flagged
    orig_with_one = "pub fn a() { unsafe {} }\n"
    cand_with_two = "pub fn a() { unsafe {} unsafe {} }\n"
    assert "unsafe_code" in check_new_anti_cheat_violations(orig_with_one, cand_with_two, cfg)


def test_validate_target_file_and_concurrent_edit_guard(tmp_path: Path):
    from cli.knurl_fix import atomic_commit_if_unchanged, validate_target_file

    crate = _make_crate(tmp_path / "crate", BROKEN_LIB)
    outside = tmp_path / "escape.rs"
    outside.write_text("pub fn x() {}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="escapes crate workspace"):
        validate_target_file(crate, outside)
    with pytest.raises(ValueError, match=r"Only \.rs"):
        validate_target_file(crate, crate / "Cargo.toml")

    lib = crate / "src" / "lib.rs"
    orig_bytes = lib.read_bytes()
    # Simulate concurrent editor modification before atomic commit
    lib.write_text("// concurrent edit\n" + BROKEN_LIB, encoding="utf-8")
    with pytest.raises(RuntimeError, match="modified concurrently"):
        atomic_commit_if_unchanged(lib, orig_bytes, FIXED_LIB)
