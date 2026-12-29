"""Canonical Cargo.toml templates shared by warm_cache, eval suites, and training datasets.

Keeping dependency versions and feature flags identical ensures every sandbox
verification hits the pre-warmed `CARGO_TARGET_DIR` + `Cargo.lock` offline cache
with zero recompilation of third-party crates.
"""

STD_CARGO_TOML = """\
[package]
name = "knurl_task"
version = "0.1.0"
edition = "2021"
"""

TOKIO_CARGO_TOML = """\
[package]
name = "knurl_task"
version = "0.1.0"
edition = "2021"

[dependencies]
tokio = { version = "1", features = ["rt", "rt-multi-thread", "macros", "sync", "time"] }
"""

SERDE_CARGO_TOML = """\
[package]
name = "knurl_task"
version = "0.1.0"
edition = "2021"

[dependencies]
serde = { version = "1", features = ["derive"] }
serde_json = "1"
"""

ERRORS_CARGO_TOML = """\
[package]
name = "knurl_task"
version = "0.1.0"
edition = "2021"

[dependencies]
anyhow = "1"
thiserror = "1"
"""

ITERTOOLS_CARGO_TOML = """\
[package]
name = "knurl_task"
version = "0.1.0"
edition = "2021"

[dependencies]
itertools = "0.13"
"""

COMMON_CARGO_TOML = """\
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
