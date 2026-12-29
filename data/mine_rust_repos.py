"""Mine real-world Rust modules & unit tests from permissive MIT/Apache-2.0 repos
and generate compiler-verified borrow-checker / type / lifetime / trait repair tasks.

Design invariants:
1. Strict repository-level split: `eval` and `train` repos are completely disjoint.
2. Permissive license hygiene: every repository is MIT or Apache-2.0.
3. Standalone extraction:
   - Mode A: self-contained `.rs` modules with inline `#[cfg(test)] mod tests { ... }`.
   - Mode B: Exercism-style exercise directories with `.meta/example.rs` + `tests/*.rs`.
   Only safe Rust files (no `unsafe`, no `crate::`/`super::` internal deps, only `std`
   or Knurl's cached crates) are extracted.
4. Semantic Rust fault injection: applies targeted compiler-error mutations
   (ownership/move, mutability/borrow, lifetimes, trait bounds, type conversions,
   error propagation) and strictly verifies:
     - `broken_code` FAILS `cargo check` with a real non-syntax Rust error
     - `reference_solution` PASSES `cargo check`, `cargo test --test eval_tests`,
       `cargo clippy --lib -- -D warnings`, and zero anti-cheat rules.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.cargo_templates import (
    COMMON_CARGO_TOML,
    ERRORS_CARGO_TOML,
    ITERTOOLS_CARGO_TOML,
    SERDE_CARGO_TOML,
    STD_CARGO_TOML,
    TOKIO_CARGO_TOML,
)
from verifier.parallel import verify_tasks_parallel
from verifier.rust_sandbox import (
    DEFAULT_TARGET_DIR,
    RustTask,
    check_anti_cheat,
    load_rewards_config,
)


@dataclass(frozen=True)
class RepoSpec:
    name: str
    url: str
    license: str
    split: str  # "eval" or "train"


# Strictly disjoint permissive MIT / Apache-2.0 Rust repositories.
# EVAL repos are NEVER included in training data.
REPO_REGISTRY: list[RepoSpec] = [
    # --- HELD-OUT EVAL REPOS (never used in train) ---
    RepoSpec(
        name="exercism-rust",
        url="https://github.com/exercism/rust.git",
        license="MIT",
        split="eval",
    ),
    RepoSpec(
        name="EbTech-rust-algorithms",
        url="https://github.com/EbTech/rust-algorithms.git",
        license="MIT",
        split="eval",
    ),
    RepoSpec(
        name="textwrap",
        url="https://github.com/mgeisler/textwrap.git",
        license="MIT",
        split="eval",
    ),
    # --- TRAINING REPOS (100% disjoint from eval) ---
    RepoSpec(
        name="TheAlgorithms-Rust",
        url="https://github.com/TheAlgorithms/Rust.git",
        license="MIT",
        split="train",
    ),
    RepoSpec(
        name="too-many-lists",
        url="https://github.com/rust-unofficial/too-many-lists.git",
        license="MIT/Apache-2.0",
        split="train",
    ),
    RepoSpec(
        name="rustlings",
        url="https://github.com/rust-lang/rustlings.git",
        license="MIT",
        split="train",
    ),
    RepoSpec(
        name="rust-by-example",
        url="https://github.com/rust-lang/rust-by-example.git",
        license="MIT/Apache-2.0",
        split="train",
    ),
    RepoSpec(
        name="rust-patterns",
        url="https://github.com/rust-unofficial/patterns.git",
        license="MIT/Apache-2.0",
        split="train",
    ),
    RepoSpec(
        name="mini-redis",
        url="https://github.com/tokio-rs/mini-redis.git",
        license="MIT",
        split="train",
    ),
    RepoSpec(
        name="walkdir",
        url="https://github.com/BurntSushi/walkdir.git",
        license="MIT",
        split="train",
    ),
    RepoSpec(
        name="itoa",
        url="https://github.com/dtolnay/itoa.git",
        license="MIT/Apache-2.0",
        split="train",
    ),
    RepoSpec(
        name="petgraph",
        url="https://github.com/petgraph/petgraph.git",
        license="MIT/Apache-2.0",
        split="train",
    ),
    RepoSpec(
        name="rust-cookbook",
        url="https://github.com/rust-lang-nursery/rust-cookbook.git",
        license="MIT/Apache-2.0",
        split="train",
    ),
]


ALLOWED_EXTERNAL_CRATES = {
    "std",
    "core",
    "alloc",
    "tokio",
    "serde",
    "serde_json",
    "anyhow",
    "thiserror",
    "itertools",
}

DISQUALIFY_RE = re.compile(
    r"\b(unsafe|extern\s+crate|include!|include_str!|include_bytes!|proc_macro|macro_export|crate::|super::|mod\s+\w+\s*;)\b"
)

ERROR_CODE_RE = re.compile(r"error\[(E\d{4})\]")


def clone_repo(repo: RepoSpec, repos_dir: Path) -> Path | None:
    dest = repos_dir / repo.name
    if (dest / ".git").exists():
        return dest
    repos_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    proc = subprocess.run(
        ["git", "clone", "--depth", "1", "--quiet", repo.url, str(dest)],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    if proc.returncode != 0:
        print(f"[mine] WARN: failed to clone {repo.name}: {proc.stderr.strip()[:200]}", file=sys.stderr)
        return None
    return dest


def _find_matching_brace(src: str, open_idx: int) -> int:
    depth = 0
    i = open_idx
    n = len(src)
    in_str = False
    in_char = False
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if in_char:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "'":
                in_char = False
            i += 1
            continue
        if ch == "/" and nxt == "/":
            nl = src.find("\n", i)
            i = n if nl == -1 else nl + 1
            continue
        if ch == "/" and nxt == "*":
            end = src.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "'" and i + 2 < n and (src[i + 2] == "'" or (src[i + 1] == "\\" and i + 3 < n)):
            in_char = True
            i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _has_disallowed_imports(code: str) -> bool:
    for use_m in re.finditer(r"^\s*(?:pub\s+)?use\s+([a-zA-Z_]\w*)::", code, re.MULTILINE):
        root_crate = use_m.group(1)
        if root_crate not in ALLOWED_EXTERNAL_CRATES and root_crate not in {"self", "knurl_task"}:
            return True
    return False


def split_lib_and_tests(source: str) -> tuple[str, str] | None:
    """Split a standalone Rust file with inline `#[cfg(test)] mod tests { ... }`."""
    m = re.search(r"#\[cfg\(test\)\]\s*(?:pub\s+)?mod\s+(\w+)\s*\{", source)
    if not m:
        return None
    open_brace = m.end() - 1
    close_brace = _find_matching_brace(source, open_brace)
    if close_brace == -1:
        return None

    lib_part = (source[: m.start()].rstrip() + "\n" + source[close_brace + 1 :].lstrip()).strip() + "\n"
    test_body = source[open_brace + 1 : close_brace]

    if "#[test]" not in test_body and "#[tokio::test" not in test_body:
        return None
    if "#[cfg(test)]" in lib_part or DISQUALIFY_RE.search(lib_part):
        return None
    if _has_disallowed_imports(lib_part):
        return None

    rewritten_tests = re.sub(r"\buse\s+super::", "use knurl_task::", test_body)
    rewritten_tests = re.sub(r"\bsuper::", "knurl_task::", rewritten_tests)
    rewritten_tests = re.sub(r"\bcrate::", "knurl_task::", rewritten_tests)

    lines = rewritten_tests.splitlines()
    non_empty = [ln for ln in lines if ln.strip()]
    if non_empty and all(ln.startswith("    ") for ln in non_empty):
        lines = [ln[4:] if ln.startswith("    ") else ln for ln in lines]
    rewritten_tests = "\n".join(lines).strip() + "\n"

    if "use knurl_task::" not in rewritten_tests:
        rewritten_tests = "use knurl_task::*;\n\n" + rewritten_tests

    if _has_disallowed_imports(rewritten_tests):
        return None

    lib_part = re.sub(
        r"^(fn|struct|enum|trait|type|const)\s+",
        r"pub \1 ",
        lib_part,
        flags=re.MULTILINE,
    )

    lib_lines = lib_part.splitlines()
    if len(lib_lines) < 12 or len(lib_lines) > 220:
        return None

    return lib_part, rewritten_tests


def extract_exercism_exercises(repo_path: Path) -> list[tuple[str, str, str]]:
    """Extract standalone `(rel_label, lib_rs, test_rs)` pairs from `exercism/rust`."""
    extracted: list[tuple[str, str, str]] = []
    practice_dir = repo_path / "exercises" / "practice"
    if not practice_dir.exists():
        return extracted

    for ex_dir in sorted(practice_dir.iterdir()):
        if not ex_dir.is_dir():
            continue
        example_rs = ex_dir / ".meta" / "example.rs"
        cargo_toml = ex_dir / "Cargo.toml"
        tests_dir = ex_dir / "tests"
        if not (example_rs.exists() and cargo_toml.exists() and tests_dir.exists()):
            continue

        toml_text = cargo_toml.read_text(encoding="utf-8", errors="ignore")
        # Require zero external crate dependencies for clean std-only verification
        deps_match = re.search(r"\[dependencies\](.*)", toml_text, flags=re.DOTALL)
        if deps_match:
            deps_body = "\n".join(
                ln.strip()
                for ln in deps_match.group(1).splitlines()
                if ln.strip() and not ln.strip().startswith("#") and not ln.strip().startswith("[")
            )
            if deps_body:
                continue

        name_match = re.search(r'^\s*name\s*=\s*"([^"]+)"', toml_text, flags=re.MULTILINE)
        if not name_match:
            continue
        crate_name = name_match.group(1).replace("-", "_")

        test_files = sorted(tests_dir.glob("*.rs"))
        if len(test_files) != 1:
            continue

        lib_rs = example_rs.read_text(encoding="utf-8", errors="ignore")
        test_rs = test_files[0].read_text(encoding="utf-8", errors="ignore")

        if DISQUALIFY_RE.search(lib_rs) or "#[cfg(test)]" in lib_rs:
            continue
        lib_lines = lib_rs.splitlines()
        if len(lib_lines) < 12 or len(lib_lines) > 220:
            continue

        # Rewrite crate name -> knurl_task and enable all #[ignore] tests
        rewritten_tests = re.sub(rf"\b{re.escape(crate_name)}::", "knurl_task::", test_rs)
        rewritten_tests = re.sub(rf"\buse\s+{re.escape(crate_name)}\b", "use knurl_task", rewritten_tests)
        rewritten_tests = re.sub(r"^\s*#\[ignore(?:[^\]]*)\]\s*\n", "", rewritten_tests, flags=re.MULTILINE)

        if _has_disallowed_imports(lib_rs) or _has_disallowed_imports(rewritten_tests):
            continue

        extracted.append((f"exercises/practice/{ex_dir.name}", lib_rs, rewritten_tests))

    return extracted


def infer_cargo_toml(lib_rs: str, test_rs: str) -> str:
    combined = lib_rs + "\n" + test_rs
    uses_tokio = "tokio::" in combined
    uses_serde = "serde::" in combined or "serde_json::" in combined
    uses_err = "anyhow::" in combined or "thiserror::" in combined
    uses_iter = "itertools::" in combined

    used = sum([uses_tokio, uses_serde, uses_err, uses_iter])
    if used == 0:
        return STD_CARGO_TOML
    if used > 1:
        return COMMON_CARGO_TOML
    if uses_tokio:
        return TOKIO_CARGO_TOML
    if uses_serde:
        return SERDE_CARGO_TOML
    if uses_err:
        return ERRORS_CARGO_TOML
    return ITERTOOLS_CARGO_TOML


def generate_semantic_mutations(lib_rs: str) -> list[tuple[str, str, str]]:
    """Generate candidate `(category, mutation_name, broken_code)` variants from clean Rust code."""
    candidates: list[tuple[str, str, str]] = []
    seen_hashes: set[str] = {hashlib.sha256(lib_rs.encode()).hexdigest()}

    def _add(category: str, name: str, mutated: str) -> None:
        if mutated == lib_rs:
            return
        h = hashlib.sha256(mutated.encode()).hexdigest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            candidates.append((category, name, mutated))

    # 1. Ownership / Move
    for pat, repl, label in [
        (r"\.clone\(\)", "", "drop_clone"),
        (r"\.cloned\(\)", "", "drop_cloned"),
        (r"\.copied\(\)", "", "drop_copied"),
        (r"\.to_owned\(\)", "", "drop_to_owned"),
        (r"\.to_string\(\)", "", "drop_to_string"),
        (r"\.take\(\)", "", "drop_option_take"),
        (r"\.as_ref\(\)", "", "drop_as_ref"),
        (r"\.as_mut\(\)", "", "drop_as_mut"),
        (r"for\s+(\w+)\s+in\s+&(\w+)", r"for \1 in \2", "move_in_for_loop"),
        (r"for\s+(\w+)\s+in\s+(\w+)\.iter\(\)", r"for \1 in \2", "into_iter_move"),
    ]:
        for idx, m in enumerate(re.finditer(pat, lib_rs)):
            if idx >= 2:
                break
            mutated = lib_rs[: m.start()] + re.sub(pat, repl, m.group(0), count=1) + lib_rs[m.end() :]
            _add("ownership_borrow", label, mutated)

    # 2. Mutability & Borrow checker
    for pat, repl, label in [
        (r"&mut\s+", "&", "drop_ref_mut"),
        (r"\blet\s+mut\s+", "let ", "drop_let_mut"),
    ]:
        for idx, m in enumerate(re.finditer(pat, lib_rs)):
            if idx >= 2:
                break
            mutated = lib_rs[: m.start()] + repl + lib_rs[m.end() :]
            _add("ownership_borrow", label, mutated)

    # 3. Lifetimes
    if "'a" in lib_rs:
        m_fn = re.search(r"fn\s+\w+<'a([^>]*)>\s*\(([^)]*)\)\s*->\s*([^{]+)\{", lib_rs)
        if m_fn:
            sig = m_fn.group(0)
            stripped = re.sub(r"<'a\s*,?\s*", "<", sig)
            stripped = stripped.replace("<>", "")
            stripped = stripped.replace("&'a ", "&").replace("&'a mut ", "&mut ")
            mutated = lib_rs[: m_fn.start()] + stripped + lib_rs[m_fn.end() :]
            _add("lifetimes", "strip_fn_lifetime", mutated)

    # 4. Trait bounds & Derives
    for m in list(re.finditer(r"(#\[derive\()([^)]+)(\)\])", lib_rs))[:2]:
        traits = [t.strip() for t in m.group(2).split(",") if t.strip()]
        for drop_trait in ("Clone", "Copy", "Ord", "PartialOrd", "Eq", "PartialEq", "Hash", "Default", "Debug"):
            if drop_trait in traits and len(traits) >= 1:
                remaining = [t for t in traits if t != drop_trait]
                replacement = f"#[derive({', '.join(remaining)})]" if remaining else ""
                mutated = lib_rs[: m.start()] + replacement + lib_rs[m.end() :]
                _add("async_traits", f"drop_derive_{drop_trait.lower()}", mutated)
                break

    for m in list(re.finditer(r"([A-Z]\w*:\s*)([A-Za-z0-9_:]+(?:\s*\+\s*[A-Za-z0-9_:']+)+)", lib_rs))[:2]:
        bounds = [b.strip() for b in m.group(2).split("+")]
        if len(bounds) >= 2:
            for drop_idx in range(min(2, len(bounds))):
                rem = [b for i, b in enumerate(bounds) if i != drop_idx]
                mutated = lib_rs[: m.start()] + m.group(1) + " + ".join(rem) + lib_rs[m.end() :]
                _add("async_traits", "drop_trait_bound", mutated)

    # 5. Type ergonomics & conversions
    for pat, repl, label in [
        (r"\s+as\s+(?:usize|isize|i32|i64|u32|u64|f64|u8)\b", "", "drop_numeric_cast"),
        (r"\.as_str\(\)", "", "drop_as_str"),
        (r"\.as_slice\(\)", "", "drop_as_slice"),
        (r"\.as_deref\(\)", "", "drop_as_deref"),
        (r"\.into\(\)", "", "drop_into"),
        (r"\bBox::new\(([^()\n]+)\)", r"\1", "drop_box_new"),
        (r"\bOk\(([^()\n]+)\)", r"\1", "drop_ok_wrapper"),
        (r"\bSome\(([^()\n]+)\)", r"\1", "drop_some_wrapper"),
    ]:
        for idx, m in enumerate(re.finditer(pat, lib_rs)):
            if idx >= 1:
                break
            mutated = lib_rs[: m.start()] + re.sub(pat, repl, m.group(0), count=1) + lib_rs[m.end() :]
            _add("type_ergonomics", label, mutated)

    return candidates


def extract_error_code(stderr: str) -> str:
    m = ERROR_CODE_RE.search(stderr)
    if m:
        return m.group(1)
    if "lifetime may not live long enough" in stderr:
        return "lifetime_outlives"
    if "future cannot be sent between threads safely" in stderr:
        return "send_across_await"
    return "rustc_error"


def is_syntax_only_error(stderr: str) -> bool:
    syntax_markers = (
        "expected one of",
        "unexpected token",
        "unclosed delimiter",
        "expected item, found",
        "expected expression, found",
        "expected `;`",
    )
    lower = stderr.lower()
    if any(m in lower for m in syntax_markers) and not ERROR_CODE_RE.search(stderr):
        return True
    return False


def mine_split(
    split: str,
    repos_dir: Path,
    output_path: Path,
    *,
    max_tasks: int = 2000,
    max_per_file: int = 3,
    num_workers: int = 6,
    target_dir: Path = DEFAULT_TARGET_DIR,
    require_clippy: bool = True,
    category_override: str | None = None,
) -> list[RustTask]:
    cfg = load_rewards_config()
    repos = [r for r in REPO_REGISTRY if r.split == split]
    if not repos:
        raise ValueError(f"No repos registered for split={split!r}")

    print(f"[mine] Split={split}: cloning/scanning {len(repos)} permissive repos ...")
    raw_candidates: list[RustTask] = []
    file_counter = 0

    for repo in repos:
        repo_path = clone_repo(repo, repos_dir)
        if repo_path is None:
            continue

        extracted_modules: list[tuple[str, str, str]] = []

        # Mode B: Exercism layout
        if (repo_path / "exercises" / "practice").exists():
            extracted_modules.extend(extract_exercism_exercises(repo_path))

        # Mode A: Inline #[cfg(test)] modules
        for rs_file in sorted(repo_path.rglob("*.rs")):
            rel = str(rs_file.relative_to(repo_path))
            if any(skip in rel.split("/") for skip in ("target", "benches", "examples", "tests", ".meta")):
                continue
            try:
                content = rs_file.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            split_res = split_lib_and_tests(content)
            if split_res is not None:
                extracted_modules.append((rel, split_res[0], split_res[1]))

        repo_files_used = 0
        for rel, lib_rs, test_rs in extracted_modules:
            if check_anti_cheat(lib_rs, cfg):
                continue
            cargo_toml = infer_cargo_toml(lib_rs, test_rs)
            mutations = generate_semantic_mutations(lib_rs)
            if not mutations:
                continue

            file_counter += 1
            repo_files_used += 1
            for m_idx, (cat, mut_name, broken_code) in enumerate(mutations[: max_per_file * 3], start=1):
                task_id = f"mined_{split}_{repo.name.lower().replace('-', '_')}_{file_counter:04d}_{m_idx}"
                raw_candidates.append(
                    RustTask(
                        task_id=task_id,
                        category=category_override or cat,
                        error_code="PENDING",
                        description=f"Fix compiler error ({mut_name}) in real module `{rel}` from {repo.name}",
                        cargo_toml=cargo_toml,
                        broken_code=broken_code,
                        test_code=test_rs,
                        reference_solution=lib_rs,
                        source=f"mined:{repo.name}:{rel}",
                        license=repo.license,
                    )
                )

        print(f"  [mine] {repo.name}: {repo_files_used} candidate modules -> running total {len(raw_candidates)} mutations")

    cap = min(len(raw_candidates), max_tasks * 4)
    raw_candidates = raw_candidates[:cap]
    print(f"[mine] Verifying {len(raw_candidates)} candidate tasks across {num_workers} parallel Cargo slots ...")

    t0 = time.perf_counter()

    def _progress(done: int, total: int, ok: bool, task: RustTask, msg: str) -> None:
        if done % 100 == 0 or done == total:
            dt = time.perf_counter() - t0
            print(f"  [mine] verified {done}/{total} ({dt:.1f}s)")

    verified_all, _failures = verify_tasks_parallel(
        raw_candidates,
        base_target_dir=target_dir,
        num_workers=num_workers,
        require_error_code=False,
        run_clippy=require_clippy,
        progress_cb=_progress,
    )

    final_tasks: list[RustTask] = []
    per_file_counts: dict[str, int] = {}
    seen_broken: set[str] = set()

    for task in verified_all:
        if is_syntax_only_error(task.compiler_error):
            continue
        code_sig = hashlib.sha256(task.broken_code.encode()).hexdigest()
        if code_sig in seen_broken:
            continue
        if per_file_counts.get(task.source, 0) >= max_per_file:
            continue

        task.error_code = extract_error_code(task.compiler_error)
        seen_broken.add(code_sig)
        per_file_counts[task.source] = per_file_counts.get(task.source, 0) + 1
        final_tasks.append(task)
        if len(final_tasks) >= max_tasks:
            break

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for task in final_tasks:
            f.write(json.dumps(task.to_dict(), ensure_ascii=False) + "\n")

    dt = time.perf_counter() - t0
    print(
        f"[mine] Wrote {len(final_tasks)} verified tasks (from {len(per_file_counts)} modules) "
        f"to {output_path} in {dt:.1f}s."
    )
    return final_tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine MIT/Apache-2.0 Rust repos for Knurl tasks.")
    parser.add_argument("--split", choices=["eval", "train"], required=True)
    parser.add_argument("--repos-dir", type=Path, default=REPO_ROOT / "data" / "raw" / "repos")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-tasks", type=int, default=2000)
    parser.add_argument("--max-per-file", type=int, default=3)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET_DIR)
    parser.add_argument("--no-clippy", action="store_true")
    parser.add_argument("--category-override", type=str, default=None)
    args = parser.parse_args()

    mine_split(
        split=args.split,
        repos_dir=args.repos_dir,
        output_path=args.output,
        max_tasks=args.max_tasks,
        max_per_file=args.max_per_file,
        num_workers=args.workers,
        target_dir=args.target_dir,
        require_clippy=not args.no_clippy,
        category_override=args.category_override,
    )


if __name__ == "__main__":
    main()
