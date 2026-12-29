"""Knurl MCP Server (Model Context Protocol over stdio JSON-RPC 2.0).

Default v1 uses the shared local engine or a loopback daemon.
Legacy Rust tools (--profile legacy):
Security guardrails:
  - Optional `KNURL_ALLOWED_ROOTS` (comma-separated paths) or `--allowed-root`
    restricts all operations to explicitly trusted workspace roots.
  - All edited target files must canonicalize strictly inside `crate_dir` and
    use a supported source extension.
  - Inference endpoints are constrained to loopback (`127.0.0.1` / `localhost` /
    `::1`) unless `KNURL_ALLOW_REMOTE_ENDPOINT=1` is explicitly set.
  - Patch verification runs in a disposable workspace before atomic `os.replace`
    with concurrent-modification detection and inline-test preservation.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlparse

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cli import __version__, knurl_router as router
from cli.knurl_workspace import RECEIPT_FAILURES, digest
from cli.knurl_init import service_port
from cli.knurl_fix import (
    patch_file,
    DEFAULT_CONTEXT_BUDGET,
    atomic_commit_if_unchanged,
    check_new_anti_cheat_violations,
    check_preserved_inline_tests,
    fix_crate,
    make_unified_diff,
    run_cargo_check,
    validate_target_file,
    verify_candidate_in_disposable_workspace,
)
from verifier.rust_sandbox import load_rewards_config

SERVER_INFO = {
    "name": "knurl-mcp",
    "version": __version__,
}
PROTOCOL_VERSION = "2024-11-05"
VALID_RECEIPT_BITS = frozenset((*router.PACKS, "base"))

_ALLOWED_ROOTS: list[Path] = []


def estimate_tokens(text: str) -> int:
    """Budget one token per digit and per three remaining bytes for compact ASCII payloads."""
    return (len(text.encode()) + 2 * sum(c.isdigit() for c in text) + 2) // 3


def _schema(name, description, **limits):
    props = {key: dict(type="string", minLength=1, maxLength=size) for key, size in limits.items()}
    return dict(name=name, description=description,
                inputSchema=dict(type="object", properties=props, required=list(props),
                                 additionalProperties=False))


DEFAULT_TOOLS = [
    _schema("knurl_check", "Run configured local checks for one saved source file. Read only.", path=160),
    _schema("knurl_repair", "Fix one reproducible build failure. Apply only after checks pass. "
            "Two attempts total.", path=160, intent=240),
]
_CHECKS = frozenset("""
    py_compile py_unit go_package go_build go_unit cpp_syntax rust_check rust_metadata rust_unit
    ts_project ts_noemit kotlin_compile java_compile zig_ast sql_schema sql_explain rattle_build
""".split())
_FAILURES = RECEIPT_FAILURES


def _failure(reason):
    return dict(v=1, status="ESCALATE", id=secrets.token_hex(8), bit=None, tries=0, check=None,
                passed=None, total=None, applied=False, ms=0, reason=reason)


def _receipt(operation, raw):
    """Rebuild from allowlisted fields even for responses from a local daemon."""
    fields = ("v", "status", "id", "bit", "tries", "check", "passed", "total", "applied", "ms", "reason")
    result = {key: raw[key] for key in fields}
    tries, passed, total = raw["tries"], raw["passed"], raw["total"]
    repair = operation == "repair"
    status, reason, applied = raw["status"], raw["reason"], raw["applied"]
    if type(raw["v"]) is not int or raw["v"] != 1 or not re.fullmatch("[a-fA-F0-9]{1,16}", raw["id"]):
        raise ValueError("Invalid receipt identity")
    if raw["bit"] not in (*VALID_RECEIPT_BITS, None) or (raw["check"] is not None and raw["check"] not in _CHECKS):
        raise ValueError("Invalid receipt profile")
    if type(tries) is not int or not 0 <= tries <= (2 if repair else 0):
        raise ValueError("Invalid attempt count")
    if type(raw["ms"]) is not int or not 0 <= raw["ms"] <= 999_999_999:
        raise ValueError("Invalid duration")
    if passed is not None or total is not None:
        if type(passed) is not int or type(total) is not int or not 0 <= passed <= total <= 999_999_999:
            raise ValueError("Invalid test count")

    if status == "ESCALATE":
        valid = reason in _FAILURES and applied is False
    elif not raw["bit"] or not raw["check"] or passed != total:
        valid = False
    elif status == "PASS":
        valid = reason == "ok" and applied is repair and bool(tries) == repair
    else:
        valid = (status == "UNCHANGED" and repair and reason == "already_green"
                 and applied is False and not tries)
    if not valid:
        raise ValueError("Invalid receipt outcome")
    return result


def _call_v1(params, request, allow_edits):
    name = params.get("name")
    args = params.get("arguments")
    spec = next((tool for tool in DEFAULT_TOOLS if tool["name"] == name), None)
    if not spec:
        raise ValueError("Unknown tool")
    properties = spec["inputSchema"]["properties"]
    if (not isinstance(args, dict) or args.keys() != properties.keys()
            or any(not isinstance(value, str) or not 1 <= len(value) <= properties[key]["maxLength"]
                   for key, value in args.items())):
        raise ValueError("Invalid arguments")
    operation = name.removeprefix("knurl_")
    if operation == "repair" and not allow_edits:
        receipt = _failure("unsafe")
    elif request is None:
        receipt = _failure("unavailable")
    else:
        try:
            receipt = _receipt(operation, request(operation, args))
        except (httpx.ConnectError, httpx.ConnectTimeout):
            receipt = _failure("unavailable")
        except Exception:
            # A lost reply after publication must never be reported as "no write".
            if operation == "repair":
                raise RuntimeError("Indeterminate repair") from None
            receipt = _failure("unavailable")
    return dict(content=[dict(type="text", text=json.dumps(receipt, separators=(",", ":")))],
                isError=receipt["status"] == "ESCALATE")


def _daemon(url, root, *, allow_edits=False):
    port = service_port(url)
    headers = {"X-Knurl-Root": digest(os.fsencode(root.resolve()))} if root else {}

    def request(operation, payload):
        request_headers = headers.copy()
        if allow_edits and operation == "repair" and root:
            journal = Path.home() / ".knurl/journal" / headers["X-Knurl-Root"]
            token = journal / f"gateway-{port}.token"
            if token.is_file() and not token.is_symlink():
                request_headers["X-Knurl-Edit"] = token.read_text()
        response = httpx.post(f"http://127.0.0.1:{port}/v1/{operation}", json=payload,
                              headers=request_headers, trust_env=False, follow_redirects=False, timeout=130)
        if response.status_code == 403:
            try:
                err = response.json().get("error")
            except Exception:
                err = None
            return _failure("wrong_root" if err == "wrong_root" else "unsafe")
        if response.status_code == 503:
            try:
                body = response.json()
                err = body.get("error", "")
            except Exception:
                err = ""
            if isinstance(err, str) and (
                err == "sidekick_disabled" or "sidekick" in err.lower() or "manifest" in err.lower()
            ):
                return _failure("sidekick_disabled")
            return _failure("unavailable")
        return response.raise_for_status().json()

    return request


LEGACY_TOOLS: list[dict[str, Any]] = [
    {
        "name": "knurl_check_crate",
        "description": "Run `cargo check --message-format=json` in a Rust crate directory and return structured compiler errors and failing file paths.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "crate_dir": {"type": "string", "description": "Absolute or relative path to the Rust crate (containing Cargo.toml)."},
            },
            "required": ["crate_dir"],
        },
    },
    {
        "name": "knurl_fix_crate",
        "description": "Auto-repair Rust borrow-checker, lifetime, Tokio, or Serde compiler errors using a local Knurl-Rust model (`Poppy 7B` or `Steven 14B`), verifying the patch in a disposable workspace before applying atomically.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "crate_dir": {"type": "string", "description": "Path to the Rust crate directory."},
                "file": {"type": "string", "description": "Optional specific `.rs` source file inside `crate_dir` to repair."},
                "base_url": {"type": "string", "description": "OpenAI-compatible loopback server URL (default: $KNURL_BASE_URL or http://127.0.0.1:8080/v1)."},
                "model": {"type": "string", "description": "Model name on the local server (default: $KNURL_MODEL or knurl-rust)."},
                "context_budget_chars": {"type": "integer", "minimum": 0, "default": DEFAULT_CONTEXT_BUDGET,
                                         "description": "Read-only sliced dependency context budget. Zero disables it."},
                "cache_prompt": {"type": "boolean", "default": False, "description": "Enable llama-server prompt caching."},
                "max_iters": {"type": "integer", "description": "Max compiler-feedback repair iterations (default: 3)."},
                "run_tests": {"type": "boolean", "description": "Verify `cargo test` passes before accepting patch (default: true)."},
                "run_clippy": {"type": "boolean", "description": "Verify `cargo clippy -D warnings` passes (default: false)."},
                "dry_run": {"type": "boolean", "description": "Verify patch in temp workspace and return unified diff without modifying live files (default: false)."},
            },
            "required": ["crate_dir"],
        },
    },
    {
        "name": "knurl_verify_patch",
        "description": "Test a candidate Rust source file replacement in a disposable workspace against `cargo check`, optional `cargo test` and `cargo clippy`, inline-test preservation, and Knurl's anti-cheat guard.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "crate_dir": {"type": "string", "description": "Path to the Rust crate directory."},
                "file": {"type": "string", "description": "Relative or absolute `.rs` path inside `crate_dir`."},
                "candidate_code": {"type": "string", "description": "Complete proposed Rust source contents for `file`."},
                "run_tests": {"type": "boolean", "description": "Run `cargo test` (default: true)."},
                "run_clippy": {"type": "boolean", "description": "Run `cargo clippy -D warnings` (default: false)."},
                "dry_run": {"type": "boolean", "description": "Do not apply patch to live file (default: true)."},
            },
            "required": ["crate_dir", "file", "candidate_code"],
        },
    },
    {
        "name": "knurl_route_status",
        "description": "Report the configured launch manifest and local routing decision.",
        "inputSchema": {"type": "object", "properties": {
            "file_path": {"type": "string"}, "language": {"type": "string"},
            "role": {"enum": list(router.ROLES)}, "line_count": {"type": "integer", "minimum": 0},
            "blend_scale": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
        }},
    },
    {
        "name": "knurl_patch_file",
        "description": "Apply exact Knurl-Diff edits after compilation checks. Set dry_run to preview.",
        "inputSchema": {"type": "object", "required": ["project_dir", "file"], "properties": {
            "project_dir": {"type": "string"}, "file": {"type": "string"},
            "blend_scale": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
            "description": {"type": "string"}, "compiler_error": {"type": "string"},
            "base_url": {"type": "string"}, "model": {"type": "string"},
            "max_iters": {"type": "integer", "minimum": 1, "maximum": 10},
            "max_prompt_tokens": {"type": "integer", "minimum": 1, "default": 4096},
            "dry_run": {"type": "boolean", "default": False},
        }},
    },
]


def _effective_allowed_roots() -> list[Path]:
    if _ALLOWED_ROOTS:
        return list(_ALLOWED_ROOTS)
    env_roots = os.environ.get("KNURL_ALLOWED_ROOTS", "").strip()
    if env_roots:
        return [Path(p.strip()).resolve() for p in env_roots.split(",") if p.strip()]
    # Fail-closed default: only permit crates under current working directory unless explicitly configured
    return [Path.cwd().resolve()]


def _validate_crate_dir(raw_crate_dir: str) -> Path:
    crate_dir = Path(raw_crate_dir).resolve()
    if not (crate_dir / "Cargo.toml").is_file():
        raise FileNotFoundError(f"Cargo.toml not found in crate_dir: {crate_dir}")
    roots = _effective_allowed_roots()
    if roots and not any(crate_dir.is_relative_to(r) for r in roots):
        raise PermissionError(f"crate_dir {crate_dir} is outside allowed workspace roots: {[str(r) for r in roots]}")
    return crate_dir


def _validate_endpoint(base_url: str) -> str:
    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported endpoint scheme: {base_url}")
    if os.environ.get("KNURL_ALLOW_REMOTE_ENDPOINT") != "1":
        host = (parsed.hostname or "").lower()
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise PermissionError(
                f"Remote inference endpoint blocked by default ({base_url}); set KNURL_ALLOW_REMOTE_ENDPOINT=1 to allow."
            )
    return base_url


def _tool_check_crate(args: dict[str, Any]) -> dict[str, Any]:
    crate_dir = _validate_crate_dir(args["crate_dir"])
    res = run_cargo_check(crate_dir)
    return {
        "ok": res.ok,
        "failing_files": [str(p) for p in res.failing_files],
        "stderr": res.stderr,
    }


def _tool_fix_crate(args: dict[str, Any]) -> dict[str, Any]:
    crate_dir = _validate_crate_dir(args["crate_dir"])
    target_file = validate_target_file(crate_dir, Path(args["file"])) if args.get("file") else None
    base_url = _validate_endpoint(str(args.get("base_url") or os.environ.get("KNURL_BASE_URL", "http://127.0.0.1:8080/v1")))
    model = str(args.get("model") or os.environ.get("KNURL_MODEL", "knurl-rust"))
    api_key = str(os.environ.get("KNURL_API_KEY", "local"))
    max_iters = max(1, min(10, int(args.get("max_iters", 3))))
    run_tests = bool(args.get("run_tests", True))
    run_clippy = bool(args.get("run_clippy", False))
    dry_run = bool(args.get("dry_run", False))

    budget = args.get("context_budget_chars", DEFAULT_CONTEXT_BUDGET)
    cache_prompt = args.get("cache_prompt", False)
    if type(budget) is not int or budget < 0 or not isinstance(cache_prompt, bool):
        raise ValueError("Expected non-negative integer context_budget_chars and boolean cache_prompt")

    ok, attempts = fix_crate(
        crate_dir,
        context_budget_chars=budget,
        cache_prompt=cache_prompt,
        base_url=base_url,
        model=model,
        api_key=api_key,
        target_file=target_file,
        max_iters=max_iters,
        run_tests=run_tests,
        run_clippy=run_clippy,
        dry_run=dry_run,
    )
    return {
        "ok": ok,
        "dry_run": dry_run,
        "attempts": [
            {
                "iteration": a.iteration,
                "target_file": str(a.target_file),
                "compile_ok": a.compile_ok,
                "tests_ok": a.tests_ok,
                "clippy_ok": a.clippy_ok,
                "anti_cheat_violations": a.anti_cheat_violations,
                "latency_s": a.latency_s,
                "completion_tokens": a.completion_tokens,
                "tokens_per_sec": a.tokens_per_sec,
                "diff": a.diff,
                "error_summary": a.error_summary,
            }
            for a in attempts
        ],
    }


def _tool_verify_patch(args: dict[str, Any]) -> dict[str, Any]:
    crate_dir = _validate_crate_dir(args["crate_dir"])
    fpath = validate_target_file(crate_dir, Path(args["file"]))
    rel_path = fpath.relative_to(crate_dir)

    original_bytes = fpath.read_bytes()
    original = original_bytes.decode("utf-8")
    candidate = str(args["candidate_code"]).rstrip() + "\n"
    run_tests = bool(args.get("run_tests", True))
    run_clippy = bool(args.get("run_clippy", False))
    dry_run = bool(args.get("dry_run", True))

    rewards_cfg = load_rewards_config()
    violations = check_new_anti_cheat_violations(original, candidate, rewards_cfg)
    test_violation = check_preserved_inline_tests(original, candidate)
    if test_violation:
        violations.append(test_violation)
    diff = make_unified_diff(original, candidate, str(rel_path))

    if violations:
        return {
            "ok": False,
            "applied": False,
            "compile_ok": False,
            "tests_ok": None,
            "clippy_ok": None,
            "anti_cheat_violations": violations,
            "diff": diff,
            "error": f"Safety/test-preservation violations: {violations}",
        }

    ok, compile_ok, tests_ok, clippy_ok, err = verify_candidate_in_disposable_workspace(
        crate_dir,
        rel_path,
        candidate,
        run_tests=run_tests,
        run_clippy=run_clippy,
    )
    applied = False
    if ok and not dry_run:
        atomic_commit_if_unchanged(fpath, original_bytes, candidate)
        applied = True

    return {
        "ok": ok,
        "applied": applied,
        "compile_ok": compile_ok,
        "tests_ok": tests_ok,
        "clippy_ok": clippy_ok,
        "anti_cheat_violations": [],
        "diff": diff,
        "error": "" if ok else err[:1500],
    }


def _tool_route_status(args):
    registry = router.configured_registry()
    if not any(args.get(k) for k in ("file_path", "language", "role")):
        return {**registry.manifest(), "decision": None}
    decision = registry.route_request(
        args.get("file_path"), args.get("language"), args.get("role"),
        args.get("line_count", 0), blend_scale=args.get("blend_scale"))
    return {**registry.manifest(), "decision": asdict(decision)}


def _tool_patch_file(args):
    root = Path(args["project_dir"]).resolve(strict=True)
    if not any(root.is_relative_to(r) for r in _effective_allowed_roots()):
        raise PermissionError("Project outside allowed workspace roots")
    url = _validate_endpoint(args.get("base_url") or os.getenv("KNURL_BASE_URL", "http://127.0.0.1:8080/v1"))
    budget = args.get("max_prompt_tokens", 4096)
    iterations = args.get("max_iters", 3)
    dry_run = args.get("dry_run", False)
    if (type(budget) is not int or budget < 1 or type(iterations) is not int
            or not 1 <= iterations <= 10 or type(dry_run) is not bool):
        raise ValueError("Invalid budget, iteration count or dry_run")
    registry = router.configured_registry()
    decision = registry.route_request(args["file"], role="diff", blend_scale=args.get("blend_scale"))
    return patch_file(
        root, Path(args["file"]), base_url=url, model=args.get("model") or os.getenv("KNURL_MODEL", "knurl-diff"),
        api_key=os.getenv("KNURL_API_KEY", "local"), route=decision,
        n_parallel=registry.n_parallel, description=args.get("description", "Fix the compiler error."),
        compiler_error=args.get("compiler_error", ""), max_iters=iterations,
        max_prompt_tokens=budget, dry_run=dry_run,
    )


def handle_jsonrpc_request(req: dict[str, Any], *, profile="v1", request=None, allow_edits=False) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP message and return response dict (or None for notifications)."""
    if not isinstance(req, dict):
        return dict(jsonrpc="2.0", id=None, error=dict(code=-32600, message="Invalid request"))
    method = req.get("method")
    req_id = req.get("id")
    params = req.get("params") or {}

    if req_id is None:
        return None

    try:
        if method == "initialize":
            result = {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO if profile == "legacy" else dict(name="knurl", version=__version__),
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            v1_tools = DEFAULT_TOOLS if allow_edits else [t for t in DEFAULT_TOOLS if t["name"] != "knurl_repair"]
            result = {"tools": LEGACY_TOOLS if profile == "legacy" else v1_tools}
        elif method == "tools/call" and profile != "legacy":
            try:
                result = _call_v1(params, request, allow_edits)
            except (ValueError, AttributeError):
                return dict(jsonrpc="2.0", id=req_id, error=dict(code=-32602, message="Invalid tool or arguments"))
        elif method == "tools/call":
            name = params.get("name")
            tool_args = params.get("arguments") or {}
            if name == "knurl_route_status":
                payload = _tool_route_status(tool_args)
            elif name == "knurl_patch_file":
                if not bool(tool_args.get("dry_run", False)) and not allow_edits:
                    raise PermissionError("Edits disabled; restart with --allow-edits or set dry_run=true")
                payload = _tool_patch_file(tool_args)
            elif name == "knurl_check_crate":
                payload = _tool_check_crate(tool_args)
            elif name == "knurl_fix_crate":
                if not bool(tool_args.get("dry_run", False)) and not allow_edits:
                    raise PermissionError("Edits disabled; restart with --allow-edits or set dry_run=true")
                payload = _tool_fix_crate(tool_args)
            elif name == "knurl_verify_patch":
                if not bool(tool_args.get("dry_run", True)) and not allow_edits:
                    raise PermissionError("Edits disabled; restart with --allow-edits or set dry_run=true")
                payload = _tool_verify_patch(tool_args)
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown tool: {name}"},
                }
            result = {
                "content": [{"type": "text", "text": json.dumps(payload, separators=(",", ":"))}],
                "isError": not bool(payload.get("ok", True)) and name != "knurl_check_crate",
            }
        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": "Method not found"},
            }
        return {"jsonrpc": "2.0", "id": req_id, "result": result}
    except Exception as exc:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32000, "message": str(exc) if profile == "legacy" else "Indeterminate result. Check local journal."},
        }


def serve_stdio(**options) -> None:
    """Run newline-delimited JSON-RPC 2.0 MCP server loop over stdin/stdout."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            sys.stdout.write(json.dumps(resp, separators=(",", ":")) + "\n")
            sys.stdout.flush()
            continue

        resp = handle_jsonrpc_request(req, **options)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, separators=(",", ":")) + "\n")
            sys.stdout.flush()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Knurl MCP stdio server.")
    parser.add_argument("--profile", choices=("v1", "legacy"), default="v1")
    parser.add_argument("--allowed-root", action="append", type=Path, default=[], help="Legacy roots")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--service-url")
    parser.add_argument("--allow-edits", action="store_true")
    parser.add_argument("--manifest", default=os.getenv("KNURL_ADAPTER_MANIFEST"))
    parser.add_argument("--backend-port", type=int, default=8081)
    parser.add_argument("--journal", type=Path)
    args = parser.parse_args(argv)
    if args.profile == "legacy":
        _ALLOWED_ROOTS[:] = [p.resolve() for p in args.allowed_root + ([args.root] if args.root else [])]
        return serve_stdio(profile="legacy", allow_edits=args.allow_edits)
    if args.allowed_root:
        parser.error("Use --root for v1")
    if args.service_url:
        try:
            request = _daemon(args.service_url, args.root, allow_edits=args.allow_edits)
        except ValueError as exc:
            parser.error(str(exc))
        return serve_stdio(request=request, allow_edits=args.allow_edits)
    if not args.root:
        parser.error("Standalone v1 requires --root")
    from cli.knurl_serve import Engine

    manifest = Path(args.manifest or router.MANIFEST)
    if args.manifest or manifest.exists():
        registry = router.AdapterRegistry.load(manifest)
        backend = router.LocalBackend(registry, args.backend_port)
    else:
        # Local compilers need no inference server. Without a manifest, never infer.
        backend = None
    try:
        engine = Engine(args.root, backend or _VerifierOnly(), journal=args.journal,
                        slots=min(4, backend.registry.n_parallel) if backend else 1,
                        allow_edits=args.allow_edits)
        serve_stdio(request=engine.request, allow_edits=args.allow_edits)
    finally:
        if backend:
            backend.close()


class _VerifierOnly:
    registry = SimpleNamespace(ids=router.PACKS)

    def __call__(self, *args, **kwargs):
        raise RuntimeError("Adapter manifest unavailable")


if __name__ == "__main__":
    main()
