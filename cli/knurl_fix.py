"""`knurl fix` — Local Rust compiler & borrow-checker auto-repair CLI.

Connects to any OpenAI-compatible local inference server (`llama-server`, Ollama,
or `mlx_lm.server`) hosting a Knurl-Rust checkpoint, runs `cargo check`, feeds
the exact compiler error + `Cargo.toml` + failing source file into the model
using a dedicated CLI prompt that preserves existing inline tests, verifies the
candidate patch inside a disposable temp workspace (sharing `CARGO_TARGET_DIR`
for instant incremental builds), and atomically writes the verified fix only if
compilation (+ tests + optional clippy) passes AND the file was not modified
concurrently on disk.

Usage:
    uv run python cli/knurl_fix.py /path/to/crate --base-url http://127.0.0.1:8080/v1
    uv run python cli/knurl_fix.py /path/to/crate --dry-run --run-tests
"""

from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cli import knurl_router as router
from verifier import diff_sandbox
from verifier.rust_sandbox import (
    DEFAULT_REWARDS_CONFIG,
    check_anti_cheat,
    extract_candidate_code,
    load_rewards_config,
    strip_rust_comments,
)

DEFAULT_MODELS_CONFIG = REPO_ROOT / "configs" / "models.yaml"

# Dedicated CLI repair prompt: explicitly preserves user's inline #[cfg(test)] modules & tests!
CLI_SYSTEM_PROMPT = """\
You are an expert Rust compiler and borrow-checker specialist repairing a user's real Rust source file.
Given `Cargo.toml`, the current Rust source file, and the exact `cargo check` compiler error output, fix the compiler error(s) with minimal, idiomatic Rust changes.

Strict rules:
1. Preserve ALL existing public APIs, behavior, doc-comments, and inline `#[cfg(test)]` / `#[test]` / `#[tokio::test]` modules intact. Do NOT delete or weaken existing tests.
2. Do NOT introduce `unsafe`, `todo!()`, `unimplemented!()`, `#[allow(...)]`, or `#[expect(...)]`.
3. Return ONLY the complete updated Rust source file inside a single ```rust code block. No prose before or after.
"""

CLI_USER_TEMPLATE = """\
### Cargo.toml
```toml
{cargo_toml}
```

### Failing Source File (`{rel_path}`)
```rust
{broken_code}
```

### `cargo check` Error Output
```text
{compiler_error}
```

Fix the compiler error(s) while keeping all existing inline tests intact, and return ONLY the complete updated Rust source file inside a single ```rust code block.
"""


@dataclass
class CargoCheckResult:
    ok: bool
    stderr: str
    failing_files: list[Path]


@dataclass
class FixAttempt:
    iteration: int
    target_file: Path
    compile_ok: bool
    tests_ok: bool | None
    clippy_ok: bool | None
    anti_cheat_violations: list[str]
    latency_s: float
    completion_tokens: int
    tokens_per_sec: float
    diff: str
    error_summary: str


def _cargo_env(target_dir: Path | None = None) -> dict[str, str]:
    allowed_keys = ("PATH", "HOME", "USER", "TMPDIR", "CARGO_HOME", "RUSTUP_HOME", "LANG", "LC_ALL")
    env = {k: os.environ[k] for k in allowed_keys if k in os.environ}
    cargo_bin = str(Path.home() / ".cargo" / "bin")
    if cargo_bin not in env.get("PATH", ""):
        env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}" if env.get("PATH") else cargo_bin
    if target_dir is not None:
        env["CARGO_TARGET_DIR"] = str(target_dir)
    return env


def _strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", text)


def validate_target_file(crate_dir: Path, target_file: Path) -> Path:
    """Ensure `target_file` canonicalizes strictly inside `crate_dir` and is an editable `.rs` file."""
    crate_root = crate_dir.resolve()
    fpath = target_file if target_file.is_absolute() else (crate_root / target_file)
    fpath = fpath.resolve()
    if not fpath.is_relative_to(crate_root):
        raise ValueError(f"Target file escapes crate workspace: {fpath} not inside {crate_root}")
    if fpath.suffix != ".rs":
        raise ValueError(f"Only .rs Rust source files may be edited: {fpath}")
    if not fpath.exists() or not fpath.is_file():
        raise FileNotFoundError(f"Rust source file not found: {fpath}")
    return fpath


def _extract_cfg_test_block(code: str) -> str | None:
    """Extract the first inline `#[cfg(test)] ... { ... }` block if present."""
    m = re.search(r"#\[\s*cfg\s*\(\s*test\s*\)\s*\]", code)
    if not m:
        return None
    brace_start = code.find("{", m.end())
    if brace_start == -1:
        return None
    depth = 0
    for idx in range(brace_start, len(code)):
        ch = code[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return code[m.start() : idx + 1]
    return None


def check_preserved_inline_tests(original_code: str, candidate_code: str) -> str | None:
    """Reject candidates that delete or modify existing inline #[cfg(test)] blocks or reduce #[test] count."""
    orig_clean = strip_rust_comments(original_code, strip_strings=True)
    cand_clean = strip_rust_comments(candidate_code, strip_strings=True)

    has_orig_cfg_test = bool(re.search(r"#\[\s*cfg\s*\(\s*test\s*\)\s*\]", orig_clean))
    has_cand_cfg_test = bool(re.search(r"#\[\s*cfg\s*\(\s*test\s*\)\s*\]", cand_clean))
    if has_orig_cfg_test and not has_cand_cfg_test:
        return "deleted_cfg_test_module"

    orig_block = _extract_cfg_test_block(orig_clean)
    cand_block = _extract_cfg_test_block(cand_clean)
    if orig_block is not None and cand_block is not None:
        if re.sub(r"\s+", " ", orig_block).strip() != re.sub(r"\s+", " ", cand_block).strip():
            return "modified_cfg_test_module"

    test_attr_re = re.compile(r"#\[\s*(?:[a-zA-Z0-9_]+::)*test\b")
    orig_tests = len(test_attr_re.findall(orig_clean))
    cand_tests = len(test_attr_re.findall(cand_clean))
    if orig_tests > 0 and cand_tests < orig_tests:
        return f"deleted_inline_tests:{orig_tests}->{cand_tests}"
    return None


def _count_anti_cheat_occurrences(code: str, config: dict[str, Any]) -> dict[str, int]:
    stripped = strip_rust_comments(code, strip_strings=True)
    counts: dict[str, int] = {}
    for rule in config.get("anti_cheat", {}).get("forbidden_patterns", []):
        name = rule["name"]
        if name == "cfg_test_injection":
            continue  # Inline user tests are explicitly preserved in CLI mode
        counts[name] = len(re.findall(rule["pattern"], stripped))
    return counts


def check_new_anti_cheat_violations(original_code: str, candidate_code: str, config: dict[str, Any]) -> list[str]:
    """Flag any forbidden pattern whose occurrence count increased relative to `original_code`."""
    if not candidate_code.strip():
        return ["empty_code"]
    orig_counts = _count_anti_cheat_occurrences(original_code, config)
    cand_counts = _count_anti_cheat_occurrences(candidate_code, config)
    return [name for name, cnt in cand_counts.items() if cnt > orig_counts.get(name, 0)]


def run_cargo_check(crate_dir: Path, timeout: int = 120, target_dir: Path | None = None) -> CargoCheckResult:
    """Run `cargo check --message-format=json` to get structured diagnostics + rendered stderr."""
    proc = subprocess.run(
        ["cargo", "check", "--message-format=json-diagnostic-rendered-ansi"],
        cwd=crate_dir,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=_cargo_env(target_dir),
    )
    rendered_errors: list[str] = []
    failing_files: list[Path] = []
    seen_files: set[Path] = set()

    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if msg.get("reason") != "compiler-message":
            continue
        inner = msg.get("message", {})
        if inner.get("level") != "error":
            continue
        rendered = inner.get("rendered", "")
        if rendered:
            clean = _strip_ansi(rendered).strip()
            if clean:
                rendered_errors.append(clean)
        for span in inner.get("spans", []):
            fname = span.get("file_name")
            if fname and span.get("is_primary", False):
                fpath = (crate_dir / fname).resolve()
                if fpath.exists() and fpath.is_relative_to(crate_dir.resolve()) and fpath not in seen_files:
                    seen_files.add(fpath)
                    failing_files.append(fpath)

    err_text = "\n\n".join(rendered_errors) if rendered_errors else _strip_ansi(proc.stderr).strip()
    return CargoCheckResult(ok=(proc.returncode == 0), stderr=err_text, failing_files=failing_files)


def run_cargo_test(crate_dir: Path, timeout: int = 180, target_dir: Path | None = None) -> tuple[bool, str]:
    proc = subprocess.run(
        ["cargo", "test", "--quiet"],
        cwd=crate_dir,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=_cargo_env(target_dir),
    )
    out = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode == 0, out


def run_cargo_clippy(crate_dir: Path, timeout: int = 120, target_dir: Path | None = None) -> tuple[bool, str]:
    proc = subprocess.run(
        ["cargo", "clippy", "--all-targets", "--", "-D", "warnings"],
        cwd=crate_dir,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=_cargo_env(target_dir),
    )
    out = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode == 0, out


_IGNORE_BUILD_ARTIFACTS = shutil.ignore_patterns(
    "target", ".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache",
)


def _verification_target(root: Path) -> Path:
    crate_hash = hashlib.sha1(str(root).encode("utf-8")).hexdigest()[:12]
    return Path(tempfile.gettempdir()) / f"knurl_verify_target_{crate_hash}"


def verify_candidate_in_disposable_workspace(
    crate_dir: Path,
    rel_file: Path,
    candidate_code: str,
    *,
    run_tests: bool = True,
    run_clippy: bool = False,
) -> tuple[bool, bool, bool | None, bool | None, str]:
    """Copy `crate_dir` (excluding `target/` and `.git/`) into a temp workspace, write
    `candidate_code`, and verify with `cargo check`/`test`/`clippy` without mutating live files.
    """
    crate_root = crate_dir.resolve()
    # Keep verification target isolated from crate_root/target so disposable checks
    # never poison the user's real Cargo fingerprint cache.
    shared_target = _verification_target(crate_root)

    with tempfile.TemporaryDirectory(prefix="knurl_cli_verify_") as tmp:
        stage = Path(tmp) / "crate"
        shutil.copytree(crate_root, stage, ignore=_IGNORE_BUILD_ARTIFACTS)
        (stage / rel_file).write_text(candidate_code, encoding="utf-8")

        chk = run_cargo_check(stage, target_dir=shared_target)
        tests_ok: bool | None = None
        clippy_ok: bool | None = None
        err_msg = chk.stderr

        if chk.ok and run_tests:
            tests_ok, test_out = run_cargo_test(stage, target_dir=shared_target)
            if not tests_ok:
                err_msg = test_out
        if chk.ok and (tests_ok is not False) and run_clippy:
            clippy_ok, clippy_out = run_cargo_clippy(stage, target_dir=shared_target)
            if not clippy_ok:
                err_msg = clippy_out

        success = chk.ok and (tests_ok is not False) and (clippy_ok is not False)
        return success, chk.ok, tests_ok, clippy_ok, err_msg


def atomic_commit_if_unchanged(fpath: Path, original_bytes: bytes, new_text: str) -> None:
    """Atomically replace `fpath` via temp-file + `os.replace`, preserving permissions and refusing concurrent edits."""
    orig_mode = stat.S_IMODE(fpath.stat().st_mode)
    current_bytes = fpath.read_bytes()
    if current_bytes != original_bytes:
        raise RuntimeError(f"Aborted write: {fpath} was modified concurrently during verification.")
    new_bytes = new_text.encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".knurl_tmp_", dir=str(fpath.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(new_bytes)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp_name, orig_mode)
        os.replace(tmp_name, fpath)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


DEFAULT_CONTEXT_BUDGET = 18_000
_SOURCE_EXTENSIONS = {".rs", ".ts", ".tsx", ".js", ".jsx", ".go", ".py", ".zig",
                      ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".inl"}


def _excluded(path: Path) -> bool:
    for part in path.parts:
        name = part.lower()
        if (name.startswith((".env", "credentials", "secrets", ".git"))
                or name.endswith(".key") or name in {"target", "node_modules", "conftest.py", "testdata"}
                or re.search(r"(?:^|[_.-])(?:tests?|specs?)(?:$|[_.-])", name)
                or re.search(r"(?:Test|Spec)s?\.", part)):
            return True
    return False


def _context_file(root: Path, path: Path) -> Path | None:
    """Check both the requested name and its destination before reading."""
    try:
        path = root / path
        if _excluded(path.relative_to(root)) or path.suffix.lower() not in _SOURCE_EXTENSIONS:
            return None
        resolved = path.resolve(strict=True)
        if (_excluded(resolved.relative_to(root)) or resolved.suffix.lower() != path.suffix.lower()
                or not resolved.is_file()):
            return None
        return resolved
    except (OSError, RuntimeError, ValueError):
        return None


def _python_dependencies(root: Path, target: Path, source: str) -> Iterator[Path]:
    try:
        imports = list(ast.walk(ast.parse(source)))
    except SyntaxError:
        imports = []
        for line in source.splitlines():
            if line.lstrip().startswith(("import ", "from ")):
                try:
                    imports.extend(ast.parse(line.strip()).body)
                except SyntaxError:
                    pass
    for node in imports:
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        level = getattr(node, "level", 0)
        if level > len(target.relative_to(root).parts) - 1:
            continue
        bases = [target.parents[level - 1]] if level else [target.parent, root]
        module = getattr(node, "module", None)
        names = [module] if module else [alias.name for alias in node.names]
        for name in names:
            for base in bases:
                path = base.joinpath(*name.split("."))
                file = _context_file(root, path.with_suffix(".py"))
                if file:
                    yield file
                    break
                package = _context_file(root, path / "__init__.py")
                if package:
                    yield package
                    if module:
                        for alias in node.names:
                            yield path / (alias.name + ".py")
                    break


def _local_dependencies(root: Path, target: Path, source: str) -> Iterator[Path]:
    base, ext = target.parent, target.suffix
    if ext in {".rs", ".ts", ".tsx", ".js", ".jsx", ".zig"}:
        source = strip_rust_comments(source, strip_strings=ext == ".rs")
    if ext == ".rs":
        src = next((p for p in target.parents if p.name == "src" and p.is_relative_to(root)), base)
        module_dir = base if target.stem in {"lib", "main", "mod"} else target.with_suffix("")
        for name in re.findall(r"(?m)(?:^|(?<=;))\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*;", source):
            yield module_dir / (name + ".rs")
            yield module_dir / name / "mod.rs"
        for group in re.findall(r"\buse\s+crate::([^;]+)", source):
            parent, _, children = group.partition("{")
            for child in children.rstrip("}").split(","):
                path = src
                for name in re.findall(r"\w+", (parent + child.strip()).split(" as ")[0]):
                    path /= name
                    yield path.with_suffix(".rs")
                    yield path / "mod.rs"
    elif ext in {".ts", ".tsx", ".js", ".jsx"}:
        for name in re.findall(r"""\bimport\s*(?:[\w\s{},*$]+?\s+from\s*)?["'](\.{1,2}/[^"'\n]+)["']""", source):
            path = base / name
            for candidate in [path] + [p for suffix in (".ts", ".tsx", ".js", ".jsx")
                                       for p in (Path(str(path) + suffix), path / ("index" + suffix))]:
                found = _context_file(root, candidate)
                if found:
                    yield found
                    break
    elif ext == ".go":
        yield from sorted(base.glob("*.go"))
    elif ext == ".py":
        yield from _python_dependencies(root, target, source)
    elif ext == ".zig":
        for name in re.findall(r'@import\(\s*"([^"]+)"\s*\)', source):
            yield base / name
    else:
        for name in re.findall(r'(?m)^\s*#\s*include\s*"([^"]+)"', source):
            for directory in (base, root, root / "include"):
                found = _context_file(root, directory / name)
                if found:
                    yield found
                    break


_PUBLIC = {
    ".rs": r"pub(?:\([^)]*\))?\s+(?:(?:async|unsafe|const)\s+)*(?:fn|struct|trait|enum|type|mod|use)\b",
    ".ts": r"export\s+(?:default\s+)?(?:(?:async|abstract|declare)\s+)*(?:function|interface|type|class|enum|const|let|var)\b",
    ".go": r"(?:func\s+(?:\([^)]*\)\s*)?|(?:type|var|const)\s+)[A-Z]",
    ".zig": r"pub\s+(?:fn|const|var)\b",
    ".py": r"(?:(?:async\s+)?def|class)\s+[^_\s]",
}
_CPP_PUBLIC = r"(?!(?:static|return|if|while|for|switch)\b)(?:(?:class|struct|enum|using|typedef)\s+|[\w:<>,*& ]+\s+\w+\s*\()"


def _public_signatures(source: str, ext: str) -> str:
    """Best-effort declaration headers, without implementation bodies."""
    if ext in {".tsx", ".js", ".jsx"}:
        ext = ".ts"
    if ext == ".py":
        try:
            tree = ast.parse(source)
        except SyntaxError:
            pass  # Fall back to line-based headers for incomplete modules.
        else:
            def signatures(nodes: list[ast.stmt]) -> Iterator[str]:
                for node in nodes:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        if node.name.startswith("_"):
                            continue
                        members = node.body
                        node.decorator_list = []
                        node.body = [ast.Pass()]
                        yield ast.unparse(node).splitlines()[0].removesuffix(":")
                        if isinstance(node, ast.ClassDef):
                            yield from ("    " + sig for sig in signatures(members))
            return "\n".join(signatures(tree.body))
    pattern = _PUBLIC.get(ext, _CPP_PUBLIC)
    headers = []
    lines = iter(source.splitlines())
    for line in lines:
        header = line.strip()
        if not re.match(pattern, header):
            continue
        while header.count("(") > header.count(")") and len(header) < 1000:
            continuation = next(lines, None)
            if continuation is None:
                break
            header += " " + continuation.strip()
        header = header.split("{", 1)[0].split("//", 1)[0]
        if ext == ".py":
            header = header.split("):", 1)[0] + ")" if "):" in header else header.rsplit(":", 1)[0]
        elif re.match(r"(?:export |pub )?(?:const|var|let) ", header):
            if ext == ".ts" and "=>" in header:
                header = header.partition("=>")[0]
            elif ext != ".zig" or not re.search(r"=\s*(?:struct|enum|union|opaque)\b", header):
                header = header.partition("=")[0]
        headers.append(header.strip())
    return "\n".join(headers)


def build_sliced_repo_context(target_file: Path, compiler_error: str, project_root: Path,
                              context_budget_chars: int = DEFAULT_CONTEXT_BUDGET) -> str:
    """Prefer diagnostic files, then direct imports. Budget includes all framing."""
    root = Path(project_root).resolve()
    target = _context_file(root, Path(target_file))
    prefix = "### Read-only repository context (dependencies and API signatures)\n"
    if not target or context_budget_chars <= len(prefix):
        return ""
    source = target.read_text(encoding="utf-8")
    package = re.search(r"(?m)^\s*package\s+(\w+)", source)
    mentioned = {}
    diagnostic_names = re.findall(r"""(?:^|[\s(`'":])([\w./+-]+\.\w+)\b""", _strip_ansi(compiler_error))
    for name in dict.fromkeys(diagnostic_names):
        path = _context_file(root, Path(name))
        if not path and "/" not in name:
            path = _context_file(root, target.parent / name)
        if path:
            mentioned[path] = None

    seen = {target}
    chunks = []
    remaining = context_budget_chars - len(prefix)
    for candidate in chain(mentioned, _local_dependencies(root, target, source)):
        path = _context_file(root, candidate)
        if not path or path in seen:
            continue
        seen.add(path)
        try:
            body = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        label = ""
        if path not in mentioned:
            if target.suffix == ".go" and (not package or not re.search(
                    rf"(?m)^\s*package\s+{re.escape(package[1])}\b", body)):
                continue
            if len(body.splitlines()) > 120:
                body = _public_signatures(body, path.suffix)
                label = " (API signatures)"
        header = f"\n#### {path.relative_to(root)}{label}\n```\n"
        room = remaining - len(header) - len("\n```\n")
        if room <= 0 or not body.strip():
            continue
        chunk = header + body.strip()[:room] + "\n```\n"
        chunks.append(chunk)
        remaining -= len(chunk)
        if remaining <= 0:
            break
    return prefix + "".join(chunks) if chunks else ""


def build_fix_messages(
    cargo_toml: str,
    broken_code: str,
    compiler_error: str,
    rel_path: str = "src/lib.rs",
    repo_context: str = "",
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": CLI_SYSTEM_PROMPT.strip()},
        {
            "role": "user",
            "content": (repo_context + "\n" if repo_context else "") + CLI_USER_TEMPLATE.format(
                cargo_toml=cargo_toml.strip(),
                rel_path=rel_path,
                broken_code=broken_code.strip(),
                compiler_error=compiler_error.strip(),
            ).strip(),
        },
    ]


def __getattr__(name: str):
    """Keep fix.httpx available to callers without loading it during discovery."""
    if name == "httpx":
        import httpx
        return httpx
    raise AttributeError(name)


def _request_chat(
    messages: list[dict[str, str]],
    *,
    base_url: str,
    model: str,
    api_key: str = "local",
    temperature: float = 0.0,
    max_tokens: int = 2048,
    timeout: float = 120.0,
    client=None,
    cache_prompt: bool = False,
    lora_id: int | None = None,
    route: router.RouteDecision | None = None,
    n_parallel: int = 1,
) -> tuple[dict, float]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if route is not None:
        payload["lora"] = route.lora_payload
    elif lora_id is not None:
        if type(lora_id) is not int or lora_id < 0:
            raise ValueError("Invalid LoRA ID")
        payload["lora"] = [{"id": lora_id, "scale": 1.0}]
    if "lora" in payload and n_parallel == 1:
        payload["id_slot"] = 0
    if cache_prompt:
        payload["cache_prompt"] = True
    t0 = time.perf_counter()
    import httpx

    with nullcontext(client) if client is not None else httpx.Client(trust_env=False) as session:
        resp = session.post(url, headers=headers, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
    dt = max(1e-6, time.perf_counter() - t0)

    return data, dt


def request_model_fix(messages: list[dict[str, str]], **kwargs) -> tuple[str, float, int, float]:
    data, dt = _request_chat(messages, **kwargs)
    content = data["choices"][0]["message"].get("content") or ""
    usage = data.get("usage", {})
    comp_toks = int(usage.get("completion_tokens") or max(1, len(content) // 4))
    timings = data.get("timings", {})
    tok_s = float(timings.get("predicted_per_second") or (comp_toks / dt))
    return content, round(dt, 3), comp_toks, round(tok_s, 1)


def make_unified_diff(old_text: str, new_text: str, filename: str) -> str:
    return "".join(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"a/{filename}",
            tofile=f"b/{filename}",
        )
    )


def fix_crate(
    crate_dir: Path,
    *,
    base_url: str,
    model: str,
    api_key: str = "local",
    target_file: Path | None = None,
    max_iters: int = 3,
    run_tests: bool = True,
    run_clippy: bool = False,
    dry_run: bool = False,
    allow_unsafe: bool = False,
    context_budget_chars: int = DEFAULT_CONTEXT_BUDGET,
    cache_prompt: bool = False,
    lora_id: int | None = None,
    max_prompt_tokens: int | None = None,
    models_config: Path = DEFAULT_MODELS_CONFIG,
    rewards_config_path: Path = DEFAULT_REWARDS_CONFIG,
) -> tuple[bool, list[FixAttempt]]:
    """Run an automated `cargo check` -> Knurl repair -> disposable-sandbox verify -> atomic commit loop."""
    del models_config  # Dedicated CLI prompt preserves inline user tests
    crate_dir = crate_dir.resolve()
    cargo_toml_path = crate_dir / "Cargo.toml"
    if not cargo_toml_path.exists():
        raise FileNotFoundError(f"Cargo.toml not found in {crate_dir}")
    if cargo_toml_path.is_symlink():
        raise ValueError("Cannot use a symlinked Cargo.toml for repair")
    cargo_toml = cargo_toml_path.read_text(encoding="utf-8")
    rewards_cfg = load_rewards_config(rewards_config_path)

    initial = run_cargo_check(crate_dir)
    if initial.ok:
        return True, []

    raw_target = target_file if target_file is not None else (
        initial.failing_files[0] if initial.failing_files else (crate_dir / "src" / "lib.rs")
    )
    fpath = validate_target_file(crate_dir, raw_target)
    rel_path = fpath.relative_to(crate_dir)

    if _excluded(rel_path):
        raise ValueError("Cannot send test or sensitive files for repair")
    original_bytes = fpath.read_bytes()
    original_code = original_bytes.decode("utf-8")
    current_code = original_code
    context = build_sliced_repo_context(fpath, initial.stderr, crate_dir, context_budget_chars)
    messages = build_fix_messages(cargo_toml, original_code, initial.stderr, str(rel_path), context)
    attempts: list[FixAttempt] = []

    def retry(reply: str, feedback: str) -> list[dict[str, str]]:
        # Keep previously submitted messages byte-identical for prefix caching.
        return [
            *messages,
            {"role": "assistant", "content": reply},
            {"role": "user", "content": feedback + "\nReturn the complete corrected Rust file in one Rust code block."},
        ]

    import httpx

    with httpx.Client(trust_env=False) as client:
        for it in range(1, max_iters + 1):
            temp = 0.0 if it == 1 else 0.2
            raw_reply, lat_s, comp_toks, tok_s = request_model_fix(
                router.enforce_handoff_budget(messages, max_prompt_tokens) if max_prompt_tokens is not None else messages,
                **({"lora_id": lora_id} if lora_id is not None else {}),
                base_url=base_url,
                model=model,
                api_key=api_key, client=client,
                temperature=temp,
                cache_prompt=cache_prompt,
            )
            extracted, _, extract_err = extract_candidate_code(raw_reply, broken_code=current_code)

            if extracted is None:
                attempts.append(
                    FixAttempt(
                        iteration=it,
                        target_file=fpath,
                        compile_ok=False,
                        tests_ok=None,
                        clippy_ok=None,
                        anti_cheat_violations=[],
                        latency_s=lat_s,
                        completion_tokens=comp_toks,
                        tokens_per_sec=tok_s,
                        diff="",
                        error_summary=f"extract_error: {extract_err}",
                    )
                )
                messages = retry(raw_reply, f"Could not extract source: {extract_err}")
                continue

            candidate = extracted.rstrip() + "\n"
            violations: list[str] = []
            if not allow_unsafe:
                violations.extend(check_new_anti_cheat_violations(original_code, candidate, rewards_cfg))
            test_violation = check_preserved_inline_tests(original_code, candidate)
            if test_violation:
                violations.append(test_violation)

            diff = make_unified_diff(original_code, candidate, str(rel_path))
            if violations:
                attempts.append(
                    FixAttempt(
                        iteration=it,
                        target_file=fpath,
                        compile_ok=False,
                        tests_ok=None,
                        clippy_ok=None,
                        anti_cheat_violations=violations,
                        latency_s=lat_s,
                        completion_tokens=comp_toks,
                        tokens_per_sec=tok_s,
                        diff=diff,
                        error_summary=f"safety/test guard rejected: {violations}",
                    )
                )
                messages = retry(
                    raw_reply,
                    f"Previous candidate was rejected for violating safety/test preservation rules: {violations}. "
                    f"Preserve all existing inline tests and fix cleanly without forbidden constructs.\n\nOriginal error:\n{initial.stderr}"
                )
                continue

            success, compile_ok, tests_ok, clippy_ok, err_msg = verify_candidate_in_disposable_workspace(
                crate_dir,
                rel_path,
                candidate,
                run_tests=run_tests,
                run_clippy=run_clippy,
            )
            attempts.append(
                FixAttempt(
                    iteration=it,
                    target_file=fpath,
                    compile_ok=compile_ok,
                    tests_ok=tests_ok,
                    clippy_ok=clippy_ok,
                    anti_cheat_violations=[],
                    latency_s=lat_s,
                    completion_tokens=comp_toks,
                    tokens_per_sec=tok_s,
                    diff=diff,
                    error_summary="" if success else err_msg[:1200],
                )
            )

            if success:
                if not dry_run:
                    atomic_commit_if_unchanged(fpath, original_bytes, candidate)
                return True, attempts

            current_code = candidate
            messages = retry(raw_reply, err_msg or initial.stderr)

    return False, attempts


def build_llama_server_cmd(model: str | Path, *, ctx: int = 32768, kv: str = "q8_0",
                           speculative_lookup: bool = False, draft_model: str | Path | None = None,
                           lora: str | Path | None = None) -> list[str]:
    """Build argv without launching the server or interpreting shell syntax."""
    if ctx not in (16384, 32768, 65536) or kv not in ("q8_0", "q4_0"):
        raise ValueError("Invalid context size or KV cache type")
    cmd = ["llama-server", "-m", str(model), "--ctx-size", str(ctx),
           "--cache-type-k", kv, "--cache-type-v", kv, "--flash-attn", "on"]
    if ctx > 32768:
        cmd.extend(["--rope-scaling", "yarn", "--rope-scale", "2"])
    if speculative_lookup:
        cmd.extend(["--spec-type", "ngram-simple,draft-simple" if draft_model else "ngram-simple"])
    if draft_model and speculative_lookup:
        cmd.extend(router.draft_args(draft_model))
    elif draft_model:
        # Preserve the legacy draft-only serve-cmd contract.
        cmd.extend(["-md", str(draft_model), "--spec-draft-n-max", "12"])
    if lora:
        cmd.extend(["--lora", str(lora)])
    return cmd


def _verify_source(root: Path, rel: Path, source: str, language: str) -> str:
    """Return compile diagnostics, or an empty string on success. Never run the output."""
    if language == "python":
        try:
            compile(source, str(rel), "exec")
        except SyntaxError as exc:
            return str(exc)
        return ""
    with tempfile.TemporaryDirectory(prefix="knurl_patch_") as tmp:
        stage = Path(tmp) / "project"
        shutil.copytree(root, stage, symlinks=True,
                        ignore=_IGNORE_BUILD_ARTIFACTS)
        target = stage / rel
        if target.resolve() != stage.resolve() / rel:
            raise ValueError("Unexpected symlink in staged target")
        target.write_text(source, encoding="utf-8")
        if language == "rust":
            if (stage / "Cargo.toml").is_file():
                result = run_cargo_check(stage, target_dir=_verification_target(root))
                return "" if result.ok else result.stderr or "cargo check failed"
            cmd = ["rustc", "--edition=2021", "--emit=metadata", "--crate-type=lib", str(target)]
        elif language == "typescript":
            cmd = ["tsc", "--noEmit", "--pretty", "false", "--target", "es2020", str(rel)]
        elif language == "go":
            cmd = ["go", "build", "./" + str(rel.parent) if (stage / "go.mod").exists() else str(rel)]
        elif language == "cpp":
            cmd = ["c++", "-std=c++20", "-fsyntax-only", "-Iinclude", str(target)]
        else:
            raise ValueError("Unsupported language")
        proc = subprocess.run(cmd, cwd=stage, capture_output=True, text=True,
                              timeout=120, env=_cargo_env())
        return "" if not proc.returncode else (proc.stderr + proc.stdout).strip() or "Build failed"


def patch_file(project_dir: Path, file: Path, *, base_url: str, model: str, lora_id: int | None = None,
               route: router.RouteDecision | None = None,
               description="Fix the compiler error.", compiler_error="", api_key="local",
               max_iters=3, max_prompt_tokens=4096, dry_run=False, n_parallel=1):
    if (route is None) == (lora_id is None) or (route and route.mode != "diff"):
        raise ValueError("Specify a diff route or an explicit LoRA ID")
    started = time.perf_counter()
    root = project_dir.resolve()
    path = (root / file).resolve(strict=True)
    rel = path.relative_to(root)
    languages = {f".{ext}": lang for lang, ext in diff_sandbox.EXT.items()}
    languages.update(dict.fromkeys((".cc", ".cxx", ".hpp", ".hh", ".hxx", ".h"), "cpp"))
    language = languages.get(rel.suffix)
    if not language or _excluded(rel) or not path.is_file() or max_iters < 1:
        raise ValueError("Unsupported patch target or iteration count")
    original = path.read_bytes()
    source = original.decode("utf-8").replace("\r\n", "\n")
    verify_s = 0.0
    if not compiler_error:
        before = time.perf_counter()
        compiler_error = _verify_source(root, rel, source, language)
        verify_s = time.perf_counter() - before
    task = diff_sandbox.DiffTask("cli", "cli", language, description, str(rel), source, "",
                                 compiler_error=compiler_error)
    messages = diff_sandbox.initial_messages(task)
    context = build_sliced_repo_context(path, compiler_error, root)
    messages[1]["content"] = context + "### Repair task\n" + messages[1]["content"]
    attempts = []
    import httpx

    with httpx.Client(trust_env=False) as client:
        for iteration in range(max_iters):
            prompt = router.enforce_handoff_budget(messages, max_prompt_tokens)
            data, _ = _request_chat(prompt, client=client, base_url=base_url, model=model, api_key=api_key,
                                    lora_id=lora_id, route=route, n_parallel=n_parallel, cache_prompt=True,
                                    temperature=0.2 if iteration else 0.0)
            reply = data["choices"][0]["message"]["content"] or ""
            before = time.perf_counter()
            candidate, result = diff_sandbox.apply_patch(task, reply)
            if candidate is not None:
                if not candidate.strip() or candidate == source:
                    result.patch_error = "Empty or unchanged candidate"
                elif language == "rust":
                    violations = check_new_anti_cheat_violations(source, candidate, load_rewards_config())
                    result.patch_error = check_preserved_inline_tests(source, candidate) or ", ".join(violations)
                if not result.patch_error:
                    result.stderr = _verify_source(root, rel, candidate, language)
            verify_s += time.perf_counter() - before
            error = result.patch_error or result.stderr
            ok = candidate is not None and not error
            diff = ""
            if ok:
                diff = make_unified_diff(source, candidate, str(rel))
                if not dry_run:
                    if b"\r\n" in original:
                        candidate = candidate.replace("\n", "\r\n")
                    atomic_commit_if_unchanged(path, original, candidate)
            metrics = router.extract_timing_metrics(data, time.perf_counter() - started, verify_s)
            attempts.append(dict(iteration=iteration + 1, error=error[:1500], **metrics))
            if ok:
                break
            messages.extend([{"role": "assistant", "content": reply}, diff_sandbox.feedback(result)])
    return dict(ok=ok, applied=ok and not dry_run, language=language, diff=diff, attempts=attempts,
                wall_s=metrics["wall_s"], verify_s=verify_s)


def _serve_multi():
    parser = argparse.ArgumentParser(prog="knurl serve-multi")
    parser.add_argument("--model", "--base-model", required=True)
    parser.add_argument("--base-size", choices=router.SUPPORTED_BASE_SIZES)
    parser.add_argument("--vram", choices=tuple(router.VRAM_PRESETS.keys()),
                        help="Serving preset for GPU or unified memory")
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--adapters-dir", type=Path, default=Path("adapters"))
    parser.add_argument("--packs", nargs="+", help="Space or comma separated pack names")
    parser.add_argument("--manifest", type=Path, default=Path(os.getenv("KNURL_ADAPTER_MANIFEST", router.MANIFEST)),
                        help="Output manifest of selected server slots and adapter IDs")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--kv", default=None)
    parser.add_argument("--no-spec", action="store_true")
    parser.add_argument("--spec-type", help="Override speculative decoding mode or use none to disable")
    parser.add_argument("--draft-model", help="Draft GGUF path for speculative decoding")
    parser.add_argument("--draft-kv", choices=router.DRAFT_KV_TYPES, default="q4_0")
    parser.add_argument("--draft-n-max", type=int, help="Maximum draft tokens (default 4 with a draft model)")
    parser.add_argument("--draft-p-min", type=float, help="Minimum draft probability (default 0.75 with a draft model)")
    parser.add_argument("--ngram-n", type=int, help="Override ngram-simple match size")
    parser.add_argument("--ngram-m", type=int, help="Override ngram-simple draft size")
    parser.add_argument("--reasoning-off", action="store_true",
                        help="Pass --reasoning off (recommended for Qwen3 / Qwen3.5 / Qwen3.8 bases)")
    parser.add_argument("--print-server-cmd", "--dry-run", action="store_true")
    for name in ("ctx", "n-parallel", "batch", "ubatch", "cache-ram", "ctx-checkpoints"):
        parser.add_argument("--" + name, type=int, default=None)
    args = parser.parse_args(sys.argv[2:])
    knobs = router.resolve_vram_preset(
        args.vram, ctx=args.ctx, kv=args.kv, batch=args.batch,
        ubatch=args.ubatch, n_parallel=args.n_parallel,
        cache_ram=args.cache_ram, ctx_checkpoints=args.ctx_checkpoints,
        spec_type=args.spec_type, ngram_n=args.ngram_n, ngram_m=args.ngram_m,
    )
    size = router.model_size(args.model, args.base_size)
    packs = (",".join(args.packs).split(",") if args.packs else
             router.detect_project_packs(args.project_dir))
    catalog = args.adapters_dir / router.MANIFEST
    if catalog.is_file():
        registry = router.AdapterRegistry.load(catalog, size)
    else:
        registry = router.AdapterRegistry.discover(args.adapters_dir, size, packs if args.packs else None)
    registry = registry.select(packs, knobs["n_parallel"])
    missing = set(packs) - registry.ids.keys()
    if args.packs and missing:
        parser.error(f"Missing {size} adapters: {sorted(missing)}")
    if args.no_spec or knobs.get("spec_type") == "none":
        # Drop inherited sizes on opt-out, preserving explicit overrides for validation.
        knobs.update(ngram_n=args.ngram_n, ngram_m=args.ngram_m)
    try:
        cmd = router.build_launch_command(
            args.model, registry.adapters, base_size=size, host=args.host, port=args.port,
            draft_model=args.draft_model, draft_kv=args.draft_kv,
            draft_n_max=args.draft_n_max, draft_p_min=args.draft_p_min,
            spec=not args.no_spec, reasoning_off=args.reasoning_off, **knobs)
    except ValueError as e:
        parser.error(str(e))
    if args.print_server_cmd:
        print(shlex.join(cmd))
        return
    if args.manifest.resolve() in (catalog.resolve(), Path(args.model).resolve()) or args.manifest.suffix != ".json":
        parser.error("Use a separate .json launch manifest")
    args.manifest.resolve().parent.mkdir(parents=True, exist_ok=True)
    registry.save(args.manifest)
    os.execvp(cmd[0], cmd)


def _patch_cli():
    parser = argparse.ArgumentParser(prog="knurl patch")
    parser.add_argument("path", type=Path, help="Target file, or project root with --file")
    parser.add_argument("--file", type=Path)
    parser.add_argument("--description", default="Fix the compiler error.")
    parser.add_argument("--compiler-error", default="")
    parser.add_argument("--manifest", default=os.getenv("KNURL_ADAPTER_MANIFEST", router.MANIFEST))
    parser.add_argument("--blend-scale", type=float)
    parser.add_argument("--lora-id", type=int)
    parser.add_argument("--max-prompt-tokens", type=int, default=4096)
    parser.add_argument("--max-iters", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--model", default=os.getenv("KNURL_MODEL", "knurl-diff"))
    parser.add_argument("--base-url", default=os.getenv("KNURL_BASE_URL", "http://127.0.0.1:8080/v1"))
    parser.add_argument("--api-key", default=os.getenv("KNURL_API_KEY", "local"))
    options = vars(parser.parse_args(sys.argv[2:]))
    path, file = options.pop("path"), options.pop("file")
    if file:
        root = path
    elif path.is_absolute() or ".." in path.parts:
        root, file = path.parent, Path(path.name)
    else:
        root, file = Path.cwd(), path
    manifest = options.pop("manifest")
    blend = options.pop("blend_scale")
    if options["lora_id"] is not None and blend is not None:
        parser.error("--blend-scale requires manifest routing")
    if options["lora_id"] is None:
        registry = router.AdapterRegistry.load(manifest, os.getenv("KNURL_BASE_SIZE"))
        options.update(route=registry.route_request(file, role="diff", blend_scale=blend),
                       n_parallel=registry.n_parallel)
    result = patch_file(root, file, **options)
    print(json.dumps(result, indent=2))
    if not result["ok"]:
        sys.exit(1)


TOP_HELP = """Knurl — local coding models (Nano 9B & Bolt 26B) with task-specialized adapters.

Usage:
  knurl <command> [options]

Quickstart:
  knurl up --pull
  knurl verify --smoke --json

Commands:
  up          Download verified weights (--pull) and start the local loopback gateway
  pull        Download and SHA-256 verify tier weights and adapters
  status      Show live local gateway status (--json)
  doctor      Run offline machine, weight, and toolchain preflight (--json)
  verify      Run disposable-fixture local wiring smoke test (--smoke --json)
  init        Configure project-scoped MCP Sidekick (--client claude|cursor|codex|antigravity)
  mcp         Run the Knurl MCP stdio server
  serve       Run standalone Sidekick engine against an existing llama-server
  console     Print or open the local loopback console URL
  bench       Run local benchmark and bake-off harnesses
  forge       Inspect or check local adapter/training manifests
  patch       Apply a single verified Knurl-Diff edit
  serve-multi Launch llama-server directly with a custom adapter catalog

Legacy Rust fixer:
  knurl <crate_dir> [options]   (use `knurl --legacy-help` for legacy Rust CLI flags)

Options:
  -h, --help     Show this help message and exit
  -V, --version  Print Knurl CLI version and exit
"""


def main() -> None:
    from cli import __version__

    first = sys.argv[1] if len(sys.argv) > 1 else None
    if first in ("-V", "--version"):
        print(f"knurl {__version__}")
        return
    if first in (None, "-h", "--help"):
        print(TOP_HELP, end="")
        return
    if first == "--legacy-help":
        sys.argv[1] = "--help"
    if first in {"doctor", "init", "forge", "mcp", "bench", "pull", "up", "status", "verify"}:
        from cli.knurl_cli_cmds import main as runtime
        raise SystemExit(runtime(sys.argv[1:]))
    if first == "console":
        from cli.knurl_serve import console_main
        return console_main(sys.argv[2:])
    if first == "serve":
        from cli.knurl_serve import main as serve
        return serve(sys.argv[2:])
    if first == "serve-multi":
        return _serve_multi()
    if first == "patch":
        return _patch_cli()
    parser = argparse.ArgumentParser(
        description="Knurl local Rust compiler-error auto-fixer CLI.",
        epilog="Other commands: up, pull, init, doctor, forge check, mcp, console, serve --help, serve-cmd, serve-multi --help, patch --help.",
    )
    parser.add_argument("crate_dir", nargs="?", type=Path, help="Path to the Rust crate directory (containing Cargo.toml).")
    parser.add_argument("--file", type=Path, default=None, help="Explicit Rust source file to repair (auto-detected by default).")
    parser.add_argument("--base-url", type=str, default=os.environ.get("KNURL_BASE_URL", "http://127.0.0.1:8080/v1"))
    parser.add_argument("--model", type=str, default=os.environ.get("KNURL_MODEL", "knurl-rust"))
    parser.add_argument("--api-key", type=str, default=os.environ.get("KNURL_API_KEY", "local"))
    parser.add_argument("--max-iters", type=int, default=3, help="Max compiler-feedback repair iterations (default: 3).")
    parser.add_argument("--run-tests", action="store_true", default=True, help="Verify `cargo test` passes before accepting patch (default: enabled).")
    parser.add_argument("--no-tests", action="store_false", dest="run_tests", help="Skip `cargo test` verification.")
    parser.add_argument("--run-clippy", action="store_true", help="Also verify `cargo clippy -D warnings` passes.")
    parser.add_argument("--dry-run", action="store_true", help="Verify fix in temp workspace and print unified diff without modifying live files.")
    parser.add_argument("--allow-unsafe", action="store_true", help="Skip Knurl anti-cheat guard (not recommended).")
    parser.add_argument("--context-budget-chars", type=int, default=DEFAULT_CONTEXT_BUDGET,
                        help="Read-only dependency budget in characters (default 18000, 0 disables).")
    parser.add_argument("--cache-prompt", "--llama-server", action="store_true",
                        help="Send llama-server's cache_prompt extension.")
    parser.add_argument("--lora-id", type=int)
    parser.add_argument("--max-prompt-tokens", type=int)
    server = parser.add_argument_group("serve-cmd (use --model for the GGUF path)")
    server.add_argument("--print-server-cmd", action="store_true", help="Print the llama-server command and exit.")
    server.add_argument("--ctx", type=int, choices=(16384, 32768, 65536), default=32768)
    server.add_argument("--kv", choices=("q8_0", "q4_0"), default="q8_0")
    server.add_argument("--speculative-lookup", action="store_true")
    server.add_argument("--draft-model", type=Path)
    server.add_argument("--lora", type=Path)
    args = parser.parse_args()
    if args.print_server_cmd or args.crate_dir == Path("serve-cmd"):
        print(shlex.join(build_llama_server_cmd(
            args.model, ctx=args.ctx, kv=args.kv, speculative_lookup=args.speculative_lookup,
            draft_model=args.draft_model, lora=args.lora,
        )))
        return
    if args.crate_dir is None:
        parser.error("crate_dir is required for repair")
    if args.context_budget_chars < 0:
        parser.error("--context-budget-chars must be non-negative")

    ok, attempts = fix_crate(
        args.crate_dir,
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        target_file=args.file,
        max_iters=args.max_iters,
        run_tests=args.run_tests,
        run_clippy=args.run_clippy,
        dry_run=args.dry_run,
        allow_unsafe=args.allow_unsafe,
        context_budget_chars=args.context_budget_chars,
        cache_prompt=args.cache_prompt,
        lora_id=args.lora_id,
        max_prompt_tokens=args.max_prompt_tokens,
    )

    if ok and not attempts:
        print(f"[knurl fix] {args.crate_dir} already compiles cleanly — nothing to fix.")
        return

    for a in attempts:
        status = "PASS" if (a.compile_ok and a.tests_ok is not False and a.clippy_ok is not False) else "RETRY"
        print(
            f"[knurl fix] iter {a.iteration}: {status} "
            f"(compile={a.compile_ok}, tests={a.tests_ok}, clippy={a.clippy_ok}, "
            f"{a.latency_s:.2f}s, {a.tokens_per_sec:.1f} tok/s)"
        )

    if ok:
        last = attempts[-1]
        mode = "DRY-RUN (unchanged)" if args.dry_run else "APPLIED"
        print(f"\n[knurl fix] SUCCESS ({mode}) on {last.target_file}:\n")
        print(last.diff)
    else:
        print(f"\n[knurl fix] FAILED after {len(attempts)} iteration(s). Live files were never modified.", file=sys.stderr)
        if attempts:
            print(f"Last error:\n{attempts[-1].error_summary}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
