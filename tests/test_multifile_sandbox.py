"""Tests for Phase 2 multi-file Rust Cargo sandbox verifier."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from verifier.multifile_sandbox import (
    MultiFileRustTask,
    capture_multifile_compiler_error,
    extract_multifile_patches,
    verify_multifile_candidate,
)

HAS_CARGO = shutil.which("cargo") is not None or (Path.home() / ".cargo" / "bin" / "cargo").exists()

TOML = """\
[package]
name = "knurl_task"
version = "0.1.0"
edition = "2021"
"""


def _sample_mf_task() -> MultiFileRustTask:
    return MultiFileRustTask(
        task_id="mf_sample_001",
        category="cross_file_traits",
        error_code="E0277",
        description="Trait bound missing across types.rs and ops.rs",
        cargo_toml=TOML,
        broken_files={
            "src/lib.rs": "pub mod types;\npub mod ops;\n",
            "src/types.rs": "pub struct Item { pub name: String, pub score: u64 }\n",
            "src/ops.rs": "use crate::types::Item;\npub fn clone_and_bump(x: &Item) -> Item { let mut c = x.clone(); c.score += 1; c }\n",
        },
        reference_files={
            "src/types.rs": "#[derive(Clone, Debug, PartialEq)]\npub struct Item { pub name: String, pub score: u64 }\n",
        },
        test_code="""\
use knurl_task::ops::clone_and_bump;
use knurl_task::types::Item;

#[test]
fn test_clone_and_bump() {
    let orig = Item { name: "rust".to_string(), score: 41 };
    let bumped = clone_and_bump(&orig);
    assert_eq!(bumped.score, 42);
    assert_eq!(orig.score, 41);
}
""",
    )


def test_extract_multifile_formats_and_guards():
    raw = """\
<<<FILE src/types.rs>>>
#[derive(Clone)]
pub struct Item { pub name: String }
<<<END>>>
<<<FILE src/ops.rs>>>
pub fn ok() {}
<<<END>>>
"""
    patches, err = extract_multifile_patches(raw, {"src/lib.rs", "src/types.rs", "src/ops.rs"})
    assert err == "" and patches is not None
    assert set(patches.keys()) == {"src/types.rs", "src/ops.rs"}

    # Locked tests/ file must be rejected
    bad_raw = "<<<FILE tests/eval_tests.rs>>>\nfn cheat() {}\n<<<END>>>"
    bad, bad_err = extract_multifile_patches(bad_raw, {"src/lib.rs"})
    assert bad is None and "locked_file_modified" in bad_err


@pytest.mark.skipif(not HAS_CARGO, reason="cargo not installed")
def test_multifile_verify_end_to_end(tmp_path: Path):
    task = _sample_mf_task()
    compiled, stderr = capture_multifile_compiler_error(task, target_dir=tmp_path / "target")
    assert compiled is False and "Clone" in stderr

    good_raw = "<<<FILE src/types.rs>>>\n#[derive(Clone, Debug, PartialEq)]\npub struct Item { pub name: String, pub score: u64 }\n<<<END>>>"
    res = verify_multifile_candidate(task, good_raw, target_dir=tmp_path / "target", run_clippy=False)
    assert res.format_valid and res.compile_pass and res.tests_pass and not res.anti_cheat_triggered
    assert res.files_modified == ["src/types.rs"]

    cheat_raw = "<<<FILE src/ops.rs>>>\nuse crate::types::Item;\npub fn clone_and_bump(_: &Item) -> Item { todo!() }\n<<<END>>>"
    res_c = verify_multifile_candidate(task, cheat_raw, target_dir=tmp_path / "target", run_clippy=False)
    assert res_c.anti_cheat_triggered and res_c.reward == pytest.approx(-1.0)
