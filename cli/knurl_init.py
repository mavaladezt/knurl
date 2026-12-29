"""Project-scoped MCP configuration and opt-in frontier instructions."""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

from cli.knurl_router import detect_project_packs

PLAYBOOK = """Knurl runs a single-slot local gateway on 127.0.0.1.
For a saved single file with a reproducible build or test error, call knurl_repair once with a relative path and brief error or intent. Never paste files, logs or secrets.
Trust PASS only for the reported check (Python files without tests run py_compile syntax checks only). On UNCHANGED, reassess. On ESCALATE, take over immediately. Never retry after two attempts.
Handle architecture, multi-file refactors, security changes and migrations directly.
"""
CURSOR_HEADER = "---\nalwaysApply: true\n---\n"
CLIENTS = {
    "claude": (".mcp.json", "CLAUDE.md"),
    "cursor": (".cursor/mcp.json", ".cursor/rules/knurl.mdc"),
    "codex": (".codex/config.toml", "AGENTS.md"),
    "antigravity": (".gemini/antigravity/mcp_config.json", "AGENTS.md"),
}


_REPO_BIN = Path(__file__).resolve().parents[1] / "knurl"
# -P keeps a project's own cli/ package from shadowing Knurl when a client starts the server.
_MODULE_ARGS = ["-P", "-m", "cli.knurl_fix"]


def _launcher() -> tuple[str, list[str]]:
    """Command and leading arguments an MCP client can start from any directory."""
    # The checkout wrapper needs its own .venv. An editable install may use another one.
    if _REPO_BIN.is_file() and os.access(_REPO_BIN.parent / ".venv/bin/python", os.X_OK):
        return str(_REPO_BIN), []
    sibling = Path(sys.executable).parent / "knurl"
    if sibling.is_file() and os.access(sibling, os.X_OK):
        return str(sibling), []
    try:
        subprocess.run([sys.executable, "-P", "-c", "import cli.knurl_mcp"], cwd="/", check=True,
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=15)
        return sys.executable, list(_MODULE_ARGS)
    except (OSError, subprocess.SubprocessError):
        pass
    if _REPO_BIN.is_file():
        return str(_REPO_BIN), []
    return shutil.which("knurl") or "knurl", []


def _grant_path(root: Path) -> Path:
    digest = hashlib.sha256(str(root.resolve()).encode("utf-8")).hexdigest()
    return Path.home() / ".knurl" / "grants" / f"{digest}.json"


def _write_edit_grant(root: Path, allow_edits: bool) -> None:
    path = _grant_path(root)
    if not allow_edits:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    payload = json.dumps({"root": str(root.resolve()), "allow_edits": True}) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(payload)


def _has_user_edit_grant(root: Path) -> bool:
    path = _grant_path(root)
    try:
        if path.is_symlink() or not path.is_file():
            return False
        doc = json.loads(path.read_text(encoding="utf-8"))
        return doc.get("root") == str(root.resolve()) and doc.get("allow_edits") is True
    except (OSError, ValueError):
        return False


def _trusted_python_commands() -> set[str]:
    cmds = {str(sys.executable), str(Path(sys.executable).resolve())}
    for name in ("python3", "python"):
        found = shutil.which(name)
        if found:
            cmds.add(found)
            try:
                cmds.add(str(Path(found).resolve()))
            except OSError:
                pass
    for std in ("/usr/bin/python3", "/usr/local/bin/python3", "/opt/homebrew/bin/python3"):
        cmds.add(std)
    return cmds


def _managed_args(entry) -> list[str] | None:
    """Return the `mcp ...` arguments of a registration Knurl wrote, otherwise None."""
    if not isinstance(entry, dict) or set(entry) != {"command", "args"}:
        return None
    command, args = entry["command"], entry["args"]
    if (not isinstance(command, str) or not isinstance(args, list)
            or any(not isinstance(arg, str) for arg in args)):
        return None
    if command in _trusted_python_commands():
        args = args[1:] if args[:1] == ["-P"] else args
        if args[:3] == ["-m", "cli.knurl_fix", "mcp"]:
            args = args[2:]
        elif args[:2] == ["-m", "cli.knurl_mcp"]:
            args = ["mcp", *args[2:]]
        else:
            return None
    elif command not in {str(_REPO_BIN), str(Path(sys.executable).parent / "knurl"),
                         shutil.which("knurl") or "knurl"}:
        return None
    if (len(args) < 5 or args[:2] != ["mcp", "--root"] or args[3] != "--service-url"
            or args[5:] not in ([], ["--allow-edits"])):
        return None
    try:
        service_port(args[4])
    except ValueError:
        return None
    return args


def service_port(url):
    match = re.fullmatch(r"http://(?:127\.0\.0\.1|localhost):([0-9]{1,5})/?", url)
    if not match or not 1 <= int(match[1]) <= 65535:
        raise ValueError("Expected loopback service URL with port")
    return int(match[1])


def _probe(*args):
    try:
        return subprocess.check_output(args, stderr=subprocess.DEVNULL, timeout=1, text=True)
    except (OSError, subprocess.SubprocessError):
        return ""


def ram_bytes():
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError):
        return int(_probe("/usr/sbin/sysctl", "-n", "hw.memsize") or 0)


def _amd_vram_gib() -> float | None:
    """Detect discrete AMD GPU VRAM in GiB via sysfs DRM or rocm-smi."""
    vram_gib: list[float] = []
    drm = Path("/sys/class/drm")
    if drm.is_dir():
        for entry in sorted(drm.glob("card*/device/mem_info_vram_total")):
            try:
                raw = entry.read_text(encoding="utf-8").strip()
                if raw.isdigit():
                    vram_gib.append(int(raw) / (1024 ** 3))
            except OSError:
                continue
    if vram_gib:
        return max(vram_gib)
    raw_rocm = _probe("rocm-smi", "--showmeminfo", "vram", "--json")
    if raw_rocm:
        try:
            doc = json.loads(raw_rocm)
            for card in doc.values() if isinstance(doc, dict) else ():
                if isinstance(card, dict):
                    total = card.get("VRAM Total Memory (B)")
                    if isinstance(total, (int, str)) and str(total).isdigit():
                        vram_gib.append(int(total) / (1024 ** 3))
        except (ValueError, TypeError):
            pass
    return max(vram_gib, default=None)


def detected_gpu_vram_gib() -> float | None:
    if sys.platform == "darwin":
        return None
    gpu = _probe("/usr/bin/nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits")
    if not gpu:
        gpu = _probe("nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits")
    vram = max((int(v) / 1024 for v in gpu.split() if v.isdigit()), default=None)
    if vram is not None:
        return vram
    return _amd_vram_gib()


def hardware_tier():
    memory = ram_bytes() / 2**30
    if sys.platform == "darwin":
        if memory >= 24:
            return "24gb" if memory >= 48 else "16gb"
        if memory <= 10:
            return "8gb-nano"
        return "16gb-nano" if memory >= 16 else "12gb"
    vram = detected_gpu_vram_gib()
    if vram is None:
        # Non-macOS host with no detected discrete GPU: default conservatively to Nano.
        if memory <= 10:
            return "8gb-nano"
        return "16gb-nano"
    # Allow for a small amount of driver-reserved memory.
    if vram <= 10:
        return "8gb-nano"
    return "24gb" if vram >= 23 else "16gb" if vram >= 15 else "12gb"


def recommended_tier() -> str:
    return "bolt" if hardware_tier() in ("16gb", "24gb") else "nano"


def _block(old, body, *, toml=False):
    start, end = (("# knurl:start", "# knurl:end") if toml else
                  ("<!-- knurl:start -->", "<!-- knurl:end -->"))
    if start in old or end in old:
        if old.count(start) != 1 or old.count(end) != 1 or old.index(start) > old.index(end):
            raise ValueError("Malformed Knurl markers")
        before, _, tail = old.partition(start)
        after = tail.partition(end)[2].removeprefix("\n")
        if not body:
            return before.removesuffix("\n") + after
    else:
        if not body:
            return old
        before, after = old + ("\n" if old else ""), ""
    return before + start + "\n" + body + end + "\n" + after


def _config(old, config, uninstall, *, toml):
    obj = tomllib.loads(old) if toml else json.loads(old or "{}")
    key = "mcp_servers" if toml else "mcpServers"
    if not isinstance(obj, dict) or not isinstance(obj.get(key, {}), dict):
        raise ValueError(f"Expected a configuration object with an optional {key} table")
    servers = obj.get(key, {})
    if "knurl" in servers:
        # A managed install may move to a different launcher or loopback port.
        args = _managed_args(servers["knurl"])
        if args is None or args[2] != _managed_args(config)[2] or (toml and "# knurl:start" not in old):
            raise ValueError("Refusing to overwrite an unmanaged knurl server")
    elif uninstall:
        return old
    if toml:
        body = "[mcp_servers.knurl]\n" + "".join(
            f"{k} = {json.dumps(v, ensure_ascii=False)}\n" for k, v in config.items())
        new = _block(old, "" if uninstall else body, toml=True)
        tomllib.loads(new)
        return new
    if uninstall:
        del servers["knurl"]
        if not servers:
            del obj[key]
    else:
        obj.setdefault(key, {})["knurl"] = config
    return json.dumps(obj, indent=2, ensure_ascii=False) + "\n" if obj else ""


def _shared_rules_in_use(root, files, rule):
    """Codex and Antigravity can share the same managed AGENTS.md block."""
    for cfg, other_rule in CLIENTS.values():
        if other_rule != rule or cfg in files:
            continue
        path = root / cfg
        if path.resolve() != path or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if cfg.endswith(".toml"):
            servers = tomllib.loads(text).get("mcp_servers", {})
        else:
            servers = json.loads(text).get("mcpServers", {})
        if "--allow-edits" in (_managed_args(servers.get("knurl")) or ()):
            return True
    return False


def _write(path, content):
    if not content:
        path.unlink()
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            tmp.write(content.encode())
            tmp.close()
            if path.exists():
                temp.chmod(path.stat().st_mode & 0o777)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def detect_clients(root: Path) -> list[str]:
    """Return client names whose config or parent directory already exists in root."""
    found = []
    for name, (cfg, _) in CLIENTS.items():
        path = root / cfg
        if path.is_file() or (path.parent != root and path.parent.is_dir()):
            found.append(name)
    return found


def has_managed_project_grant(root: Path) -> tuple[bool, bool]:
    """Check whether root has a loopback registration, written by Knurl, for this directory.

    Returns (registered, allow_edits).
    """
    resolved = str(root.resolve())
    registered = False
    allow_edits = False
    for cfg, _ in CLIENTS.values():
        path = root / cfg
        try:
            if path.is_symlink() or not path.is_file() or path.resolve() != path:
                continue
            text = path.read_text(encoding="utf-8")
            if cfg.endswith(".toml"):
                servers = tomllib.loads(text).get("mcp_servers", {})
            else:
                servers = json.loads(text).get("mcpServers", {})
        except (OSError, ValueError):
            continue
        args = _managed_args(servers.get("knurl")) if isinstance(servers, dict) else None
        if args and args[2] == resolved:
            registered = True
            allow_edits |= "--allow-edits" in args
    if allow_edits and not _has_user_edit_grant(root):
        allow_edits = False
    return registered, allow_edits


def main(argv=None):
    parser = argparse.ArgumentParser(prog="knurl init")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--service-url", default="http://127.0.0.1:8080")
    parser.add_argument("--client", choices=[*CLIENTS, "all"], default=None,
                        help="Target MCP client (default: auto-detect existing client configs)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--uninstall", action="store_true")
    parser.add_argument("--allow-edits", action="store_true",
                        help="enable local repair and install the guarded agent instructions")
    args = parser.parse_args(argv)
    try:
        root = args.root.resolve(strict=True)
        if not root.is_dir() or root == root.parent:
            raise ValueError("Expected a project directory")
        port = service_port(args.service_url)
        if args.client is None:
            detected = detect_clients(root)
            if not detected:
                raise ValueError(
                    "No existing client config detected; specify --client "
                    f"({'|'.join([*CLIENTS, 'all'])})"
                )
            selected_clients = detected
        elif args.client == "all":
            selected_clients = list(CLIENTS)
        else:
            selected_clients = [args.client]
        tier = hardware_tier()
        print(f"Tier {tier} · Bits {', '.join(detect_project_packs(root))}")
        body = PLAYBOOK
        launcher, prefix = _launcher()
        command = [*prefix, "mcp", "--root", str(root), "--service-url", f"http://127.0.0.1:{port}"]
        if args.allow_edits:
            command.append("--allow-edits")
        config = {"command": launcher, "args": command}
        if _managed_args(config) is None:
            raise ValueError(f"Cannot register {launcher}; run init from an installed knurl")
        files = {}
        for client in selected_clients:
            cfg, rules = CLIENTS[client]
            files[cfg] = True
            files[rules] = False

        # Validate every merge before touching any client files.
        changes = {}
        for name, is_config in files.items():
            path = root / name
            if path.resolve() != path or (path.exists() and not path.is_file()):
                raise ValueError(f"Unsafe configuration path {name}")
            old = path.read_bytes().decode() if path.exists() else ""
            if is_config:
                new = _config(old, config, args.uninstall, toml=name.endswith(".toml"))
            else:
                cursor = name.endswith(".mdc")
                managed_header = cursor and old.startswith(CURSOR_HEADER + "<!-- knurl:start -->")
                rules = old.removeprefix(CURSOR_HEADER) if managed_header else old
                install = args.allow_edits and not args.uninstall
                if not install and "<!-- knurl:start -->" in rules and _shared_rules_in_use(root, files, name):
                    continue
                new = _block(rules, body if install else "")
                if cursor and new and (not old or managed_header):
                    new = CURSOR_HEADER + new
            if new != old:
                changes[path] = new
                if args.dry_run:
                    if is_config:
                        # Other servers may contain credentials. Preview our entry alone.
                        action = "remove knurl" if args.uninstall else json.dumps({"knurl": config})
                        print(name, action)
                    else:
                        print("".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                                           fromfile=name, tofile=name, n=0)))
        if not args.dry_run:
            for path, content in changes.items():
                _write(path, content)
                print(path.relative_to(root))
            if args.allow_edits and not args.uninstall:
                _write_edit_grant(root, True)
            elif _has_user_edit_grant(root):
                # Revoke existing user edit grant if no remaining managed client requests --allow-edits.
                still_editing = False
                resolved = str(root.resolve())
                for cfg, _ in CLIENTS.values():
                    p = root / cfg
                    try:
                        if p.is_symlink() or not p.is_file() or p.resolve() != p:
                            continue
                        text = p.read_text(encoding="utf-8")
                        servers = tomllib.loads(text).get("mcp_servers", {}) if cfg.endswith(".toml") else json.loads(text).get("mcpServers", {})
                        margs = _managed_args(servers.get("knurl")) if isinstance(servers, dict) else None
                        if margs and margs[2] == resolved and "--allow-edits" in margs:
                            still_editing = True
                            break
                    except (OSError, ValueError):
                        continue
                _write_edit_grant(root, still_editing)
            if root / ".mcp.json" in changes and not args.uninstall:
                print("Note: .mcp.json contains absolute paths for this machine. To keep it out of "
                      "Git, add .mcp.json to .git/info/exclude or .gitignore.", file=sys.stderr)
        return 0
    except (ValueError, OSError) as exc:
        print(f"knurl init: {exc}", file=sys.stderr)
        return 1
