"""Local runtime command dispatch and offline preflight."""
from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import sys
import time
from urllib.parse import urlsplit

from cli import __version__, knurl_profiles as profiles, knurl_router as router
from cli.knurl_init import (
    PLAYBOOK,
    detected_gpu_vram_gib,
    hardware_tier,
    has_managed_project_grant,
    ram_bytes,
    service_port,
)

__all__ = ["PLAYBOOK", "main"]


def _inventory(path):
    """Accept SHA256SUMS or a v1 JSON inventory relative to the manifest."""
    if not path.is_file() or path.stat().st_size > 2**20:
        raise ValueError
    raw = path.read_text(encoding="utf-8")
    if raw.lstrip().startswith("{"):
        doc = json.loads(raw)
        if doc.get("v", doc.get("version", 1)) != 1:
            raise ValueError
        if "adapters" in doc and "files" not in doc:
            router.AdapterRegistry.load(path)
        files = doc.get("files", doc.get("adapters", {}))
        if isinstance(files, dict):
            yield from files.items()
        else:
            for entry in files:
                yield entry["path"], entry["sha256"]
    else:
        for line in raw.splitlines():
            if line.strip() and not line.startswith("#"):
                checksum, name = line.split(maxsplit=1)
                yield name.removeprefix("*"), checksum


def verify_manifest(path, deadline):
    """Bound cold reads. Never count an unchecked weight as verified."""
    checked = 0
    try:
        for name, expected in _inventory(path):
            target = path.parent / name
            if not re.fullmatch("[0-9a-fA-F]{64}", expected) or not target.is_file():
                raise ValueError
            digest = hashlib.sha256()
            with target.open("rb") as stream:
                while True:
                    if time.monotonic() >= deadline:
                        return {"status": "incomplete", "verified": checked}
                    block = stream.read(1024 * 1024)
                    if not block:
                        break
                    digest.update(block)
            if digest.hexdigest() != expected.lower():
                raise ValueError
            checked += 1
        if not checked:
            raise ValueError
    except (OSError, KeyError, TypeError, ValueError, RecursionError, AttributeError):
        return {"status": "failed", "verified": checked}
    return {"status": "passed", "verified": checked}


def _loopback():
    try:
        url = urlsplit(os.getenv("KNURL_BASE_URL", "http://127.0.0.1:8080/v1"))
        return (os.getenv("KNURL_ALLOW_REMOTE_ENDPOINT") != "1"
                and url.scheme == "http" and url.hostname in {"127.0.0.1", "::1", "localhost"}
                and url.username is None and url.port != 0)
    except ValueError:
        return False


def _port_state(port: int = 8080) -> str:
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
            return "free"
        except OSError as exc:
            return "in_use" if exc.errno == errno.EADDRINUSE else "error"


def _free_disk_bytes(path: Path) -> int:
    probe = path.expanduser()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return int(shutil.disk_usage(probe).free)
    except OSError:
        return 0


def doctor(argv):
    from cli import knurl_up as up
    from cli.knurl_mcp import DEFAULT_TOOLS, estimate_tokens

    parser = argparse.ArgumentParser(prog="knurl doctor", description="Offline runtime diagnostics")
    parser.add_argument("--offline", action="store_true", help="Always enabled")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--models-dir", type=Path, default=Path.home() / ".knurl" / "models")
    parser.add_argument("--manifest", type=Path, help="SHA256SUMS or JSON with files [{path,sha256}]")
    args = parser.parse_args(argv)
    deadline = time.monotonic() + 3.5
    root = args.root
    trusted = (root.is_dir() and not root.is_symlink() and root.resolve().parent != root.resolve()
               and os.access(root, os.R_OK | os.X_OK))
    extensions = set()
    try:
        packs = router.detect_project_packs(root, include_roles=(), deadline=deadline,
                                            extensions=extensions) if trusted else []
        complete = trusted
    except TimeoutError:
        packs, complete = [], False
    tools = {"rust": ["cargo", "rustc"], "go": ["go"], "cpp": ["c++"], "ts": ["tsc"],
             "jvm": ["javac"], "zig": ["zig"], "py": [sys.executable],
             "sql": [sys.executable], "rattle": [profiles.rattle_binary()]}
    if "kt" in extensions:
        tools["jvm"] = ["kotlinc"] + (["javac"] if "java" in extensions else [])
    compilers = {pack: {Path(tool).name: shutil.which(tool, path=profiles._PATH)
                        for tool in tools[pack]} for pack in packs}
    backend = {"darwin": "sandbox-exec", "linux": "bwrap"}.get(sys.platform)
    sandbox = backend and shutil.which(backend, path=profiles._PATH)
    llama = shutil.which("llama-server")
    llama_probe = up.probe_llama_server(llama, timeout=3) if llama else {
        "binary": None, "checked": False, "ok": False,
        "has_spec_type": None, "has_lora_init": None, "missing": [], "error": None,
    }
    loopback = _loopback()
    # An edit registration advertises every tool, a check-only one just knurl_check.
    tokens, check_tokens = (
        estimate_tokens(json.dumps({"tools": tools_list}, separators=(",", ":")))
        for tools_list in (DEFAULT_TOOLS, [t for t in DEFAULT_TOOLS if t["name"] != "knurl_repair"]))
    manifest = (verify_manifest(args.manifest, deadline) if args.manifest
                else {"status": "not_requested"})
    memory = ram_bytes()
    hw_tier = hardware_tier()
    rec_tier = "bolt" if hw_tier in up.PROFILES["bolt"] else "nano"
    gpu_vram = detected_gpu_vram_gib()
    weights = {}
    for t in ("nano", "bolt"):
        found = up.discover_tier_assets(t, args.models_dir)
        weights[t] = {
            "base_present": found["base_model"] is not None,
            "draft_present": found["draft_model"] is not None if t == "nano" else None,
            "adapters_present": found["manifest"] is not None,
            "base_path": str(found["base_model"]) if found["base_model"] else None,
            "manifest_path": str(found["manifest"]) if found["manifest"] else None,
        }
    mcp_reg, mcp_edits = has_managed_project_grant(root) if trusted else (False, False)
    port_8080 = _port_state(8080)
    disk_free = _free_disk_bytes(args.models_dir)

    standalone_missing = []
    if not llama:
        standalone_missing.append("llama-server")
    elif not llama_probe["ok"]:
        standalone_missing.append(f"llama-server flags ({', '.join(llama_probe['missing']) or llama_probe['error']})")
    if not weights[rec_tier]["base_present"]:
        standalone_missing.append(f"{rec_tier} base weights")
    if not weights[rec_tier]["adapters_present"]:
        standalone_missing.append(f"{rec_tier} adapter manifest")

    sidekick_missing = list(standalone_missing)
    if not trusted:
        sidekick_missing.append("trusted project root")
    if not sandbox:
        sidekick_missing.append("bubblewrap" if backend == "bwrap" else f"sandbox ({backend or sys.platform})")
    if not mcp_reg:
        sidekick_missing.append("knurl init MCP registration")

    if not llama:
        next_cmd = "brew install llama.cpp" if sys.platform == "darwin" else "install llama.cpp (llama-server)"
    elif not weights[rec_tier]["base_present"] or not weights[rec_tier]["adapters_present"]:
        next_cmd = f"knurl up --tier {rec_tier} --pull"
    elif not mcp_reg and trusted:
        next_cmd = "knurl init --client claude"
    else:
        next_cmd = "knurl verify --smoke --json"

    warnings = [f"Missing optional compiler {tool} for {pack}"
                for pack, group in compilers.items() for tool, path in group.items() if not path]
    if llama and not llama_probe["ok"]:
        warnings.append(f"llama-server probe failed: {llama_probe['error']}" if llama_probe["error"] else
                        f"llama-server missing flags: {', '.join(llama_probe['missing'])}")
    if not sandbox:
        # Only Sidekick runs project code. The standalone endpoint does not need a sandbox.
        warnings.append("Sidekick needs bubblewrap. Fix: sudo apt install bubblewrap" if backend == "bwrap"
                        else f"Sidekick sandbox unavailable ({backend or sys.platform})")
    checks = [
        (complete, "Project discovery timed out" if trusted else "Invalid or unreadable project root"),
        (memory, "Could not determine system memory"),
        (loopback, "Local serving requires a loopback endpoint with remote access disabled"),
        (llama, "llama-server missing from PATH"),
        (tokens <= 350, f"MCP tools exceed the 350-token limit ({tokens})"),
        (manifest["status"] in {"passed", "not_requested"}, f"Manifest verification {manifest['status']}"),
    ]
    failures = [reason for passed, reason in checks if not passed]
    ok = not failures
    report = dict(
        schema_version=2,
        version=__version__,
        ok=ok,
        offline=True,
        os=platform.system(),
        ram_bytes=memory,
        gpu_vram_gib=round(gpu_vram, 2) if gpu_vram is not None else None,
        tier=hw_tier,
        recommended_tier=rec_tier,
        trusted_root=trusted,
        loopback=loopback,
        packs=packs,
        discovery_complete=complete,
        toolchains=compilers,
        sandbox=sandbox,
        llama_server=llama,
        llama_server_probe=llama_probe,
        disk_free_bytes=disk_free,
        gateway_port_8080=port_8080,
        weights=weights,
        mcp_registered={"registered": mcp_reg, "allow_edits": mcp_edits},
        readiness={
            "standalone": {"ready": not standalone_missing, "missing": standalone_missing},
            "sidekick": {"ready": not sidekick_missing, "missing": sidekick_missing},
        },
        next_command=next_cmd,
        manifest=manifest,
        mcp_tokens=tokens,
        mcp_tokens_check_only=check_tokens,
        warnings=warnings,
        failures=failures,
    )
    if args.json:
        print(json.dumps(report, separators=(",", ":")))
    else:
        for name, value in report.items():
            print(f"{name:18} {value}")
    return 0 if ok else 1


def status(argv):
    import httpx

    parser = argparse.ArgumentParser(prog="knurl status", description="Check local Knurl gateway status")
    parser.add_argument("--service-url", default="http://127.0.0.1:8080", help="Loopback gateway URL")
    parser.add_argument("--port", type=int, help="Override loopback gateway port")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    url = f"http://127.0.0.1:{args.port}" if args.port else args.service_url
    try:
        port = service_port(url)
    except ValueError as exc:
        print(f"knurl status: {exc}", file=sys.stderr)
        return 1
    base = f"http://127.0.0.1:{port}"
    report = {
        "running": False,
        "version": __version__,
        "url": base,
        "next_command": "knurl up --pull",
    }
    code = 1
    try:
        with httpx.Client(base_url=base, trust_env=False, follow_redirects=False, timeout=2.0) as client:
            response = client.get("/health")
            try:
                health = response.json()
            except ValueError:
                health = None
            if response.status_code != 200 or not isinstance(health, dict) or health.get("ok") is not True:
                detail = health.get("error") if isinstance(health, dict) else None
                report.update(status_code=response.status_code, error=str(detail or "Gateway unhealthy"),
                              next_command="knurl doctor --json")
                raise ValueError("unhealthy")
            st = client.get("/v1/status").json()
        report = {
            "running": True,
            "version": __version__,
            "url": base,
            "health": health,
            "status": st,
            "next_command": "knurl verify --smoke --json",
        }
        code = 0
    except (httpx.HTTPError, ValueError, OSError) as exc:
        report.setdefault("error", str(exc) or type(exc).__name__)
    if args.json:
        print(json.dumps(report, separators=(",", ":")))
    else:
        if report["running"]:
            h = report["health"]
            print(f"Knurl gateway running at {base} (tier={h.get('tier', 'unknown')}, model={h.get('model', 'unknown')})")
        elif "status_code" in report:
            print(f"Knurl gateway unhealthy at {base} (HTTP {report['status_code']}: {report['error']}). "
                  f"Diagnose with: {report['next_command']}")
        else:
            print(f"Knurl gateway not running at {base}. Start with: knurl up --pull")
    return code


def main(argv):
    command, *args = argv
    if command == "doctor":
        return doctor(args)
    if command == "status":
        return status(args)
    if command == "verify":
        from cli.knurl_smoke import main as run
    elif command == "init":
        from cli.knurl_init import main as run
    elif command == "bench":
        from cli.knurl_bench import main as run
    elif command == "forge":
        from cli.knurl_forge import main as run
    elif command == "mcp":
        from cli.knurl_mcp import main as run
    elif command == "up":
        from cli.knurl_up import main as run
    elif command == "pull":
        from cli.knurl_pull import main as run
    else:
        raise ValueError(command)
    return run(args)
