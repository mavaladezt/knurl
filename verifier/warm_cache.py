"""Pre-warm the shared Cargo target cache for sub-second Rust verification.

Builds a minimal dummy crate into `verifier/cargo_cache/target` so standard
library artifacts and optional common dependencies are cached locally.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from verifier.rust_sandbox import DEFAULT_TARGET_DIR

STD_ONLY_TOML = """\
[package]
name = "knurl_task"
version = "0.1.0"
edition = "2021"
"""

COMMON_DEPS_TOML = """\
[package]
name = "knurl_task"
version = "0.1.0"
edition = "2021"

[dependencies]
anyhow = "1"
itertools = "0.13"
serde = { version = "1", features = ["derive"] }
serde_json = "1"
thiserror = "1"
tokio = { version = "1", features = ["rt", "rt-multi-thread", "macros", "sync", "time"] }
"""

WARM_LIB_RS = """\
pub fn warm_check(x: i32) -> i32 {
    x + 1
}
"""

WARM_TEST_RS = """\
use knurl_task::warm_check;

#[test]
fn test_warm() {
    assert_eq!(warm_check(1), 2);
}
"""


def warm_cache(target_dir: Path, with_common_crates: bool = False) -> None:
    target_dir = target_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    cargo_bin = str(Path.home() / ".cargo" / "bin")
    if cargo_bin not in env.get("PATH", "").split(os.pathsep):
        env["PATH"] = cargo_bin + os.pathsep + env.get("PATH", "")
    env["CARGO_TARGET_DIR"] = str(target_dir)

    cargo_toml = COMMON_DEPS_TOML if with_common_crates else STD_ONLY_TOML

    with tempfile.TemporaryDirectory(prefix="knurl_warm_") as tmp:
        root = Path(tmp)
        (root / "src").mkdir()
        (root / "tests").mkdir()
        (root / "Cargo.toml").write_text(cargo_toml, encoding="utf-8")
        (root / "src" / "lib.rs").write_text(WARM_LIB_RS, encoding="utf-8")
        (root / "tests" / "eval_tests.rs").write_text(WARM_TEST_RS, encoding="utf-8")

        for cmd in (
            ["cargo", "check", "--lib"],
            ["cargo", "test", "--test", "eval_tests"],
            ["cargo", "clippy", "--lib", "--", "-D", "warnings"],
        ):
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, cwd=str(root), env=env, capture_output=True, text=True)
            dt = time.perf_counter() - t0
            if proc.returncode != 0:
                raise RuntimeError(f"Command {' '.join(cmd)} failed:\n{proc.stderr}")
            print(f"[warm_cache] {' '.join(cmd)} ok ({dt:.2f}s)")

        # Save Cargo.lock alongside the target dir so offline sandboxes resolve
        # identical dependency versions and hit the warm cache with zero rebuilds.
        lock_src = root / "Cargo.lock"
        if with_common_crates and lock_src.exists():
            lock_dst = target_dir.parent / "Cargo.lock"
            lock_dst.write_text(lock_src.read_text(encoding="utf-8"), encoding="utf-8")
            print(f"[warm_cache] saved lockfile to {lock_dst}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-warm Knurl CARGO_TARGET_DIR cache.")
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=DEFAULT_TARGET_DIR,
        help="Shared CARGO_TARGET_DIR path.",
    )
    parser.add_argument(
        "--with-common-crates",
        action="store_true",
        help="Also fetch & pre-compile serde/tokio/anyhow/thiserror/itertools (requires network once).",
    )
    args = parser.parse_args()
    warm_cache(args.target_dir, with_common_crates=args.with_common_crates)


if __name__ == "__main__":
    main()
