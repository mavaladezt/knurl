"""Launch a loopback-only Knurl OpenAI endpoint."""
from __future__ import annotations

import argparse
import atexit
import errno
import http.client
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import httpx

from cli import (
    knurl_init, knurl_profiles as profiles, knurl_pull, knurl_releases, knurl_router as router, knurl_serve,
)

HOST = "127.0.0.1"
ROOT = Path(__file__).resolve().parents[1]
PROFILES = {"nano": ("8gb-nano", "16gb-nano"), "bolt": ("16gb", "24gb")}


def resolve_tier(requested: str | None = None) -> tuple[str, str]:
    hw = knurl_init.hardware_tier()
    if requested in (None, "auto"):
        requested = "bolt" if hw in PROFILES["bolt"] else "nano"
    if requested == "nano":
        return requested, "8gb-nano" if hw == "8gb-nano" else "16gb-nano"
    if requested == "bolt":
        return requested, "24gb" if hw == "24gb" else "16gb"
    raise ValueError(f"Unknown tier {requested!r}")


def discover_tier_assets(tier, models_dir, *, use_draft=True):
    if tier not in PROFILES:
        raise ValueError(f"Unknown tier {tier!r}")
    spec = knurl_pull.TIERS[tier]
    directory = Path(models_dir).expanduser().resolve() / tier
    locations = [directory]
    if Path.cwd().is_relative_to(ROOT) and (
        (ROOT / "cli" / "releases" / "v1.json").is_file() or (ROOT / "knurl_blueprint.md").is_file()
    ):
        locations.append(ROOT / "models")

    def find(filename):
        for folder in locations:
            if folder.is_symlink() or not folder.is_dir():
                continue
            for path in folder.iterdir():
                if path.name.casefold() == filename.casefold() and not path.is_symlink() and path.is_file():
                    return path
        return None

    manifest = find(router.MANIFEST)
    if manifest:
        doc = json.loads(manifest.read_text())
        if manifest.parent != directory and doc.get("base_size") != spec["base_size"]:
            manifest = None
        else:
            for adapter in doc["adapters"]:
                path = manifest.parent / adapter["path"]
                if path.resolve() != path or not path.is_relative_to(manifest.parent):
                    raise ValueError(f"Unsafe adapter path {path}")
    return {
        "base_model": find(spec["base_file"]),
        "draft_model": find(spec["draft_file"]) if use_draft and tier == "nano" else None,
        "manifest": manifest,
    }


def _check_port(port):
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Port must be in 1..65535")


def _check_port_available(port: int) -> None:
    _check_port(port)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((HOST, port))
            sock.listen()
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                raise OSError(exc.errno, f"Gateway port {port} is already in use") from exc
            raise


def probe_llama_server(binary: str, *, timeout: float = 15) -> dict:
    """Probe llama-server --help for required Knurl flags. Unreadable help fails the probe."""
    required = knurl_releases.load_release()["min_llama_cpp"]["required_flags"]
    info = {"binary": binary, "checked": False, "ok": True,
            "has_spec_type": None, "has_lora_init": None, "missing": [], "error": None}
    name = Path(binary).name.lower()
    if "llama-server" not in name and "llama_server" not in name:
        return info
    try:
        proc = subprocess.run([binary, "--help"], capture_output=True, text=True, errors="replace", timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        return dict(info, ok=False, error=f"could not run --help ({type(exc).__name__})")
    text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if "--host" not in text and "usage" not in text.lower():
        return dict(info, ok=False, error=f"unusable --help output (exit {proc.returncode})")
    missing = [flag for flag in required if not re.search(rf"(?<![\w-]){re.escape(flag)}(?![\w-])", text)]
    return dict(info, checked=True, ok=not missing, missing=missing,
                has_spec_type="--spec-type" not in missing,
                has_lora_init="--lora-init-without-apply" not in missing)


def build_up_command(tier, profile, base_model, *, port=8080, draft_model=None,
                     manifest=None, llama_server="llama-server", registry=None, weight_lock=None):
    _check_port(port)
    if profile not in PROFILES.get(tier, ()):
        raise ValueError(f"Invalid profile {profile!r} for {tier}")
    size = knurl_pull.TIERS[tier]["base_size"]
    weight_lock = weight_lock or router.tier_lock(size, checkout_root=ROOT)
    if manifest and registry is None:
        registry = router.AdapterRegistry.load(manifest, base_size=size, weight_lock=weight_lock)
    adapters = registry.adapters if registry else ()
    for adapter in adapters:
        if not adapter.path.is_file():
            raise ValueError(f"Missing adapter {adapter.path}")
    # Both Bolt targets use the single-slot 32K launch, including on larger hosts.
    if tier == "bolt":
        preset = router.resolve_vram_preset("16gb", cache_ram=256, ctx_checkpoints=8)
        draft_model = None
    else:
        preset = router.resolve_vram_preset(profile)
    cmd = router.build_multi_lora_serve_cmd(
        base_model, adapters, host=HOST, port=port, base_size=size,
        allow_base_only=True, weight_lock=weight_lock, draft_model=draft_model, **preset,
    )
    cmd[cmd.index("--cache-type-k")] = "-ctk"
    cmd[cmd.index("--cache-type-v")] = "-ctv"
    cmd[0] = str(llama_server)
    return [*cmd, "--jinja", "--alias", f"knurl-{tier}"]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def wait_for_ready(port, timeout_s=90.0, *, check_child=None, api_key=None):
    _check_port(port)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    if api_key:
        opener.addheaders = [("Authorization", f"Bearer {api_key}")]
    deadline = time.monotonic() + timeout_s

    def fetch(path):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Readiness deadline reached")
        with opener.open(f"http://{HOST}:{port}{path}", timeout=min(remaining, 2)) as response:
            return json.loads(response.read(1024 * 1024))

    last = "no response"
    while time.monotonic() < deadline:
        if check_child:
            check_child()
        try:
            health = fetch("/health")
            if isinstance(health, dict) and health.get("status") == "ok":
                models = fetch("/v1/models")
                data = models.get("data") if isinstance(models, dict) else None
                if isinstance(data, list):
                    ids = [m.get("id") for m in data if isinstance(m, dict)]
                    if ids and all(isinstance(i, str) and i for i in ids):
                        return ids
                last = "no valid IDs at /v1/models"
            else:
                last = "unhealthy"
        except (OSError, ValueError, http.client.HTTPException) as exc:
            last = str(exc)
        time.sleep(max(0, min(0.25, deadline - time.monotonic())))
    raise TimeoutError(f"llama-server on port {port} did not become ready ({last})")


def format_connect_banner(tier, port, model_id, *, draft_enabled, ready=True, adapters=(), ctx_size=None,
                          planned=()):
    url = f"http://{HOST}:{port}/v1"
    service = "" if port == 8080 else f" --service-url http://{HOST}:{port}"
    draft = "ON (Qwen3.5-0.8B)" if draft_enabled else "OFF"
    status = "ready" if ready else "not probed (dry run)"
    ctx = ctx_size or (32768 if tier == "bolt" else 16384)
    if adapters or planned:
        mode = (("Loaded Bits: " + ", ".join(adapters)) if adapters else
                "Planned Bits (after download): " + ", ".join(planned))
        mode += f"\nPin a Bit with model {model_id}:<bit> or header X-Knurl-Bit. A pin overrides automatic and tool routing."
    else:
        mode = "Mode: base-only (no specialist adapters loaded)"
    provider = {"baseUrl": url, "api": "openai-completions", "apiKey": "local",
                "models": [{"id": model_id, "name": model_id, "contextWindow": ctx}]}
    pi = {"providers": {"knurl": provider}}
    opencode = {"provider": {"knurl": {
        "npm": "@ai-sdk/openai-compatible", "options": {"baseURL": url, "apiKey": "local"},
        "models": {model_id: {"name": model_id, "limit": {"context": ctx}}},
    }}, "model": f"knurl/{model_id}"}
    return f"""Knurl {tier}  |  {model_id}  |  ctx {ctx}  |  drafter {draft}
{url}  |  /v1/models {status}
{mode}

OMP / Pi  (~/.omp/agent/models.yml or ~/.pi/agent/models.json)
{json.dumps(pi)}
OpenCode  (opencode.json)
{json.dumps(opencode)}
Cline / Roo / Zed / Goose / Hermes / OpenClaw (OpenAI-compatible)
  Base URL  {url}    Model  {model_id}    API key  local    Context  {ctx}
  export OPENAI_BASE_URL={url} OPENAI_API_KEY=local
Aider
  aider --model openai/{model_id} --openai-api-base {url} --openai-api-key local
Claude Code / Cursor (MCP Sidekick)
  Run knurl init and knurl up in the same repo, or pass --root PATH to knurl up.
  --root is check-only. Add --allow-edits to knurl up, or use the init commands below, for repairs.
  knurl init --client claude --allow-edits{service}
  knurl init --client cursor --allow-edits{service}"""


CHAT_TIMEOUT = httpx.Timeout(connect=10.0, read=None, write=60.0, pool=10.0)
# The edit format is a contract for the whole conversation. Prose applies to its own turn.
DIFF_FORMAT = re.compile(r"<<<<<<< SEARCH|SEARCH/REPLACE", re.I)
DIFF_PATTERN = re.compile(DIFF_FORMAT.pattern + r"|\b(unified|surgical)\s+diff\b", re.I)
# Hermes puts tool schemas in the prompt instead of the OpenAI tools field.
HERMES_PROMPT = re.compile(
    r"<tools>|\bHermes Agent\b|"
    r"\"type\"\s*:\s*\"function\"\s*,\s*\"function\"\s*:\s*\{")
BASE_ENDPOINTS = {"/v1/completions", "/v1/embeddings", "/v1/responses"}
_SQL_NAME = r"[\"`\[]?[A-Za-z_][\w.]*[\"`\]]?"
LANGUAGE_PATTERNS = {
    "zig": re.compile(r"\bstd\.testing\b|\bcomptime\b|\b[\w./-]+\.zig\b"),
    "jvm": re.compile(
        r"\bpublic\s+class\b|\bimport\s+java\.|\b[\w./-]+\.(?:java|kt)\b"
        # Kotlin. Go's undotted "package main" and prose such as "the package" must not match.
        r"|\bfun\s+main\s*\(|\bdata\s+class\s+[A-Z]\w*|\bval\s+\w+\s*(?::\s*[A-Z][^=\n]*)?="
        r"|(?m:^[ \t]*package[ \t]+[a-z_]\w*(?:\.\w+)+[ \t]*;?[ \t]*$)"),
    # Require statement structure, since prose can also capitalize SELECT and FROM.
    "sql": re.compile(
        r"\bCREATE\s+(?:TEMP(?:ORARY)?\s+)?TABLE\b|\bPRAGMA\s+\w+|\bEXPLAIN\s+QUERY\s+PLAN\b"
        rf"|\bSELECT\b[\s\S]{{1,200}}?\bFROM\s+{_SQL_NAME}(?:\s*;|(?:\s+(?:AS\s+)?\w+)?\s+"
        r"(?:WHERE|(?:(?:INNER|LEFT|RIGHT|FULL|CROSS|OUTER|NATURAL)\s+)*JOIN|GROUP\s+BY|ORDER\s+BY|LIMIT)\b)"),
    "rattle": re.compile(r"\bAnTT\b|(?i:\brattle\b[\s\S]{0,60}\b(proof|lemma|spec|verify)\b)"),
}
_FILENAME = re.compile(r"\b[\w-]+\.(" + "|".join(map(re.escape, router.EXTENSIONS)) + r")\b")
_ALIAS = re.compile(r"\A(knurl-(?:nano|bolt)):(.*)\Z", re.S)
ROUTING_WINDOW = 6


class UnknownBit(ValueError):
    """The caller pinned an adapter that this gateway did not load."""


def _text(message):
    content = message.get("content")
    if isinstance(content, list):
        content = "\n".join(p["text"] for p in content
                            if isinstance(p, dict) and isinstance(p.get("text"), str))
    return content if isinstance(content, str) else ""


def pinned_bit(model, header, alias):
    """Bit pinned by a knurl-{tier}:{bit} model alias or X-Knurl-Bit, or None."""
    match = _ALIAS.fullmatch(model) if isinstance(model, str) else None
    bit = match[2].strip().lower() if match else None
    if match and match[1] != alias:
        raise UnknownBit(f"{match[1]} is not served here; use {alias}")
    if header is not None:
        header = header.strip().lower()
        if bit is not None and header != bit:
            raise UnknownBit("Model alias and X-Knurl-Bit select different Bits")
        bit = header
    return bit


def _language(messages, registry):
    """Newest user evidence first, then system prompts."""
    for role in ("user", "system"):
        for message in reversed(messages):
            if message["role"] != role:
                continue
            text = _text(message)
            for key, pattern in LANGUAGE_PATTERNS.items():
                if key in registry.ids and pattern.search(text):
                    return key
            # A newer file in a stock-routed language ends the previous language's turn.
            if any(router.EXTENSIONS[ext] not in registry.ids for ext in _FILENAME.findall(text)):
                return None
    return None


def select_chat_route(payload, registry, routing="auto", *, bit=None, base_default=False):
    """Choose (Bit label, lora payload) for one request.

    Precedence: --routing base, then a pinned Bit (knurl-{tier}:{bit} or X-Knurl-Bit), then
    the caller's own lora, then automatic routing. A pin therefore overrides tool routing.
    base_default skips automatic routing for endpoints without chat messages.
    """
    zero = registry.zero_lora_payload() if registry and registry.ids else None
    if routing == "base":
        return "base", zero
    if bit is not None:
        if bit == "base":
            return "base", zero
        if not registry or bit not in registry.ids:
            loaded = ", ".join(["base", *(registry.ids if registry else ())])
            raise UnknownBit(f"Unknown Bit {bit[:40]!r}; loaded: {loaded}")
        registry.verify_adapter(bit)
        return bit, [{"id": registry.ids[bit], "scale": registry.default_scale(bit)}]
    if "lora" in payload:
        return "explicit", payload["lora"]
    if zero is None or base_default:
        return "base", zero

    messages = [m for m in payload.get("messages", []) if isinstance(m, dict)]
    allow_tools = payload.get("tool_choice") != "none"
    active = allow_tools and (payload.get("tools") or any(
        m.get("role") == "tool" or m.get("tool_calls") for m in messages[-4:]))
    prompts = [m for m in messages if m.get("role") in ("user", "system")]
    window = prompts[-ROUTING_WINDOW:]
    system = [m for m in prompts if m["role"] == "system"]
    # Long chats must not lose a harness's instructions, so system prompts are always read.
    sys_tool_call = allow_tools and any("<tool_call>" in _text(m) for m in system)
    tool_call = sys_tool_call or (
        allow_tools and not active and any("<tool_call>" in _text(m) for m in window))
    hermes = sys_tool_call or (allow_tools and any(HERMES_PROMPT.search(_text(m)) for m in system))
    latest = next((m for m in reversed(window) if m["role"] == "user"), None)

    def first(*bits):
        return next((b for b in bits if b in registry.ids), None)

    if hermes and "hermes" in registry.ids:
        bit = "hermes"
    elif active:
        bit = first("openclaw", "hermes", "agent")
    elif tool_call and "hermes" in registry.ids:
        bit = "hermes"
    elif "diff" in registry.ids and (
            any(DIFF_FORMAT.search(_text(m)) for m in [*system, *window])
            or (latest and DIFF_PATTERN.search(_text(latest)))):
        bit = "diff"
    elif tool_call:
        bit = first("agent")
    else:
        bit = _language(window, registry)
    if bit is None:
        return "base", zero
    route = registry.route_request(**({"role": bit} if bit in router.ROLES else {"language": bit}))
    return route.pack_name, route.lora_payload


class GatewayHandler(knurl_serve.Handler):
    allow_chunked = True
    bit = None

    def end_headers(self):
        # Errors before routing report "none", so every chat response has the header.
        if self.bit or self.path.partition("?")[0] == "/v1/chat/completions":
            self.send_header("X-Knurl-Bit", self.bit or "none")
        super().end_headers()

    def handle_get(self):
        self.path = self.path.partition("?")[0]
        server = self.server
        if self.path in ("/health", "/v1/models"):
            health = self.path == "/health"
            try:
                response = server.backend.client.get(self.path, timeout=2)
                response.raise_for_status()
                doc = response.json()
                if not isinstance(doc, dict):
                    raise ValueError
                if health:
                    if doc.get("status") != "ok":
                        raise ValueError
                    return self.reply(200, dict(ok=True, tier=server.tier, model=server.alias,
                                                backend_port=server.backend_port, draft_enabled=server.draft_enabled,
                                                adapters=server.adapters))
                models = [m for m in doc.get("data", []) if isinstance(m, dict)]
                model = next((m for m in models if m.get("id") == server.alias), models[0] if models else {})
                model = dict(model, id=server.alias, object="model", owned_by="knurl")
                # Clients that take data[0] keep automatic routing.
                pins = ([*server.adapters, "base"]
                        if server.adapters and server.routing != "base" else [])
                return self.reply(200, dict(doc, object="list", data=[
                    model, *(dict(model, id=f"{server.alias}:{bit}") for bit in pins)]))
            except (httpx.HTTPError, ValueError, TypeError):
                return self.reply(503, {"ok": False, "error": "Backend unavailable"})
        if server.engine is None:
            if self.path == "/v1/status":
                return self.reply(200, dict(ok=True, mode="chat-only" if server.adapters else "base-only",
                                            tier=server.tier, adapters=server.adapters))
            return self.reply(404)
        return super().handle_get()

    def handle_post(self):
        self.path = self.path.partition("?")[0]
        server = self.server
        if self.path != "/v1/chat/completions" and self.path not in BASE_ENDPOINTS:
            if server.engine is None:
                if self.path in ("/v1/check", "/v1/repair"):
                    if server.adapters:
                        return self.reply(503, {"error": "sidekick_disabled",
                                                "message": "Sidekick disabled. Run knurl up --root PATH."})
                    return self.reply(503, {"error": "sidekick_disabled",
                                            "message": "No adapter manifest loaded; run knurl up --pull"})
                return self.reply(404)
            return super().handle_post()
        payload = self.read_json(8 * 1024 * 1024)
        if payload is None:
            return
        if not isinstance(payload, dict) or not isinstance(payload.get("messages", []), list):
            return self.reply(400)
        started = False
        try:
            registry = server.backend.registry
            chat = self.path not in BASE_ENDPOINTS
            try:
                pin = None if server.routing == "base" else pinned_bit(
                    payload.get("model"), self.headers.get("X-Knurl-Bit"), server.alias)
                bit, lora = select_chat_route(payload, registry, server.routing, bit=pin, base_default=not chat)
            except UnknownBit as exc:
                return self.reply(400, {"error": {"message": str(exc), "type": "invalid_request_error",
                                                  "code": "unknown_bit"}})
            if isinstance(payload.get("model"), str):
                payload["model"] = _ALIAS.sub(r"\1", payload["model"])
            self.bit = bit
            size = registry.base_size if registry else knurl_pull.TIERS[server.tier]["base_size"]
            if chat and size == "26b" and "messages" in payload:
                if payload.get("tools"):
                    payload.setdefault("parallel_tool_calls", False)
                payload["messages"] = router.gemma_tool_messages(payload["messages"])
            if chat and bit not in ("base", "explicit") and payload.keys().isdisjoint(
                    {"chat_template_kwargs", "reasoning_budget", "reasoning_budget_tokens", "enable_thinking"}):
                policy = profiles.generation_policy(bit, base_size=registry.base_size)
                payload["chat_template_kwargs"] = {"enable_thinking": policy.reasoning_enabled}
                if not policy.reasoning_enabled or policy.reasoning_budget > 0:
                    payload["reasoning_budget_tokens"] = policy.reasoning_budget if policy.reasoning_enabled else 0
            if lora is not None:
                payload["lora"] = lora
            elif bit == "base":
                payload.pop("lora", None)
            with server.backend.client.stream("POST", self.path, json=payload, timeout=CHAT_TIMEOUT) as response:
                self.send_response(response.status_code)
                self.send_header("Content-Type", response.headers.get("Content-Type", "application/json"))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                started = True
                for chunk in response.iter_bytes():
                    self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError):
            # Leaving the stream context closes the backend response immediately.
            return
        except (httpx.HTTPError, ValueError, RecursionError):
            if not started:
                return self.reply(502, {"error": "Backend request failed"})


class KnurlGatewayServer(knurl_serve.Server):
    allow_reuse_address = True

    def __init__(self, port, backend_port, tier, *, registry=None, engine=None,
                 draft_enabled=False, routing="auto", api_key=None):
        self.tier = tier
        self.alias = f"knurl-{tier}"
        self.backend_port = backend_port
        self.draft_enabled = draft_enabled
        self.routing = routing
        self.adapters = list(registry.ids) if registry else []
        self.backend = router.LocalBackend(registry, backend_port, model=self.alias, api_key=api_key)
        try:
            super().__init__(engine, port, handler=GatewayHandler)
        except BaseException as exc:
            self.backend.close()
            if isinstance(exc, OSError) and exc.errno == errno.EADDRINUSE:
                raise OSError(exc.errno, f"Gateway port {port} is already in use") from exc
            raise

    def mount(self, root, profile, *, allow_edits=False):
        if not self.adapters and root is None:
            return
        if root is None:
            cwd = Path.cwd()
            resolved = cwd.resolve()
            if (resolved == resolved.parent or resolved == Path.home().resolve()
                    or cwd.is_symlink() or not cwd.is_dir()):
                print("Sidekick /v1/repair disabled (run from a project directory or pass --root PATH)",
                      file=sys.stderr)
                return
            registered, granted = knurl_init.has_managed_project_grant(cwd)
            if not registered:
                print("Sidekick /v1/repair disabled (standalone /v1 mode; run knurl init or pass --root PATH)",
                      file=sys.stderr)
                return
            project = cwd
        else:
            project = Path(root).expanduser()
            granted = False
        try:
            resolved = project.resolve()
            if (resolved == resolved.parent or resolved == Path.home().resolve()
                    or project.is_symlink() or not project.is_dir()):
                raise ValueError("Explicit trusted project directory required for --root")
            if not self.adapters:
                return
            if root is not None:
                _, granted = knurl_init.has_managed_project_grant(resolved)
            # --root alone names a project to check. Editing needs its own opt-in.
            allow_edits = allow_edits or granted
            self.engine = knurl_serve.Engine(project, self.backend, slots=1, vram=profile,
                                             allow_edits=allow_edits, allow_base_fallback=True)
        except (ValueError, OSError, TimeoutError):
            if root is not None:
                raise
            print("Sidekick /v1/repair disabled (run from a project directory or pass --root PATH)",
                  file=sys.stderr)
            return
        if not allow_edits:
            print("Sidekick is check-only. Pass --allow-edits or run knurl init --allow-edits for repairs.",
                  file=sys.stderr)
            return
        self.publish_edit_token()

    def server_close(self):
        super().server_close()
        self.backend.close()


def _backend_port(port, requested):
    if requested is not None:
        _check_port(requested)
        if requested == port:
            raise ValueError("Choose distinct gateway and backend ports")
    candidates = [requested] if requested else range(port + 1, 65536)
    for candidate in candidates:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((HOST, candidate))
                sock.listen()
                return candidate
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE:
                    raise
                if requested:
                    raise OSError(exc.errno, f"Backend port {candidate} is already in use") from exc
    raise ValueError("No free backend port above gateway port, specify --backend-port")


def _stop_group(child):
    # The group can outlive its leader, including after a backend crash.
    deadline = time.monotonic() + 5
    try:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        else:
            while time.monotonic() < deadline:
                os.killpg(child.pid, 0)
                time.sleep(0.05)
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    if child.returncode is None:
        child.wait()


def _serve(cmd, port, alias, banner, *, backend_port, registry, profile, root, draft_enabled, routing,
           allow_edits=False, ready_timeout=90.0):
    stopped = None

    def request_stop(signum, frame):
        nonlocal stopped
        stopped = signum

    previous = {}
    child = None
    api_key = secrets.token_hex(32)
    with (
        tempfile.NamedTemporaryFile(mode="w", prefix="knurl-key-") as key_file,
        KnurlGatewayServer(port, backend_port, alias.removeprefix("knurl-"), registry=registry,
                           draft_enabled=draft_enabled, routing=routing, api_key=api_key) as gateway,
    ):
        key_file.write(api_key + "\n")
        key_file.flush()
        try:
            for name in ("SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT"):
                if hasattr(signal, name):
                    sig = getattr(signal, name)
                    previous[sig] = signal.signal(sig, request_stop)
            gateway.mount(root, profile, allow_edits=allow_edits)
            if stopped:
                return 128 + stopped
            child = subprocess.Popen([*cmd, "--api-key-file", key_file.name], start_new_session=True)
            atexit.register(_stop_group, child)

            def check_child():
                if stopped:
                    raise InterruptedError
                if child.poll() is not None:
                    raise RuntimeError(f"llama-server exited during startup ({child.returncode})")

            ids = wait_for_ready(backend_port, ready_timeout, check_child=check_child, api_key=api_key)
            check_child()
            if alias not in ids:
                raise RuntimeError(f"/v1/models did not advertise {alias}")
            print(banner, flush=True)
            gateway.timeout = 0.2
            while not stopped:
                if child.poll() is not None:
                    raise RuntimeError(f"llama-server exited after readiness ({child.returncode})")
                gateway.handle_request()
            return 128 + stopped
        except InterruptedError:
            if not stopped:
                raise
            return 128 + stopped
        finally:
            try:
                if child is not None:
                    _stop_group(child)
                    atexit.unregister(_stop_group)
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)


def verify_tier_weights(tier: str, assets: dict, *, custom_base: bool = False, custom_draft: bool = False,
                        custom_manifest: bool = False) -> None:
    """Verify cached official weights against the pinned release.

    Adapter bytes are hashed when the registry loads. Here the cached registry itself must
    agree with the release, or a rewritten one could approve different weights or scales.
    """
    spec = knurl_pull.TIERS.get(tier, {})
    if not custom_base and assets.get("base_model") and spec.get("base_sha256"):
        knurl_pull.fingerprint(assets["base_model"], spec["base_sha256"])
    if not custom_draft and assets.get("draft_model") and spec.get("draft_sha256"):
        knurl_pull.fingerprint(assets["draft_model"], spec["draft_sha256"])
    if custom_manifest or not assets.get("manifest") or spec.get("hf_repo") != spec.get("official_hf_repo"):
        return
    manifest = Path(assets["manifest"])
    release = {a["bit_id"]: a for a in spec["adapters"]}
    for entry in json.loads(manifest.read_text(encoding="utf-8"))["adapters"]:
        bit = entry["pack_name"]
        pinned = release.get(bit)
        if (not pinned or Path(entry["path"]).name != pinned["filename"]
                or entry.get("sha256") != pinned["sha256"]
                or entry.get("scale", 1.0) != pinned["scale"]
                or bool(entry.get("baked", False)) != bool(pinned.get("baked", False))):
            raise ValueError(f"Cached {bit} adapter in {manifest} differs from the pinned release. "
                             f"Run knurl pull --tier {tier}, or pass --manifest PATH to use it anyway.")


def _missing_bytes(directory: Path, filename: str, size: int) -> int:
    """Bytes still to download, allowing for a finished file or a resumable part."""
    target = directory / filename
    if target.is_file() and target.stat().st_size == size:
        return 0
    part = directory / (filename + ".part")
    return max(0, size - (part.stat().st_size if part.is_file() else 0))


def _launch(args):
    _check_port(args.port)
    if not args.dry_run:
        _check_port_available(args.port)
    backend_port = _backend_port(args.port, args.backend_port)
    tier, profile = resolve_tier(args.tier)
    size = knurl_pull.TIERS[tier]["base_size"]
    repo_models_dir = (ROOT / "models").resolve()
    target_models_dir = args.models_dir.expanduser().resolve()
    use_checkout_lock = bool(os.getenv("KNURL_WEIGHT_MANIFEST")) or target_models_dir == repo_models_dir
    weight_lock = router.tier_lock(size, checkout_root=ROOT) if use_checkout_lock else (None, None)
    alias = f"knurl-{tier}"
    binary = shutil.which(str(Path(args.llama_server).expanduser()))
    if not binary:
        message = f"{args.llama_server} not found. Install llama.cpp (brew install llama.cpp on macOS) or use --llama-server PATH."
        if not args.dry_run:
            raise ValueError(message)
        print(message, file=sys.stderr)
    elif not args.dry_run:
        probe = probe_llama_server(binary)
        if not probe["ok"]:
            if probe["error"]:
                raise ValueError(f"Cannot verify {binary}: {probe['error']}. Reinstall llama.cpp.")
            raise ValueError(
                f"{binary} is missing required flags ({', '.join(probe['missing'])}); "
                "upgrade llama.cpp to a recent build."
            )
    use_draft = tier == "nano" and not args.no_draft
    directory = args.models_dir.expanduser().resolve() / tier
    if directory.is_symlink():
        raise ValueError(f"Refusing symlinked tier directory {directory}")
    assets = discover_tier_assets(tier, args.models_dir, use_draft=use_draft)
    if args.base_only:
        assets["manifest"] = None
    for name in assets:
        override = getattr(args, name)
        if override and (name != "draft_model" or use_draft):
            path = override.expanduser().absolute()
            if not path.is_file():
                raise ValueError(f"Missing {name}: {path}")
            assets[name] = path

    need_base = assets["base_model"] is None
    need_draft = use_draft and assets["draft_model"] is None
    need_manifest = (not args.base_only) and assets["manifest"] is None
    if args.pull and not args.dry_run and (need_base or need_draft or need_manifest):
        spec = knurl_pull.TIERS[tier]
        needed_bytes = 0
        for needed, kind in ((need_base, "base"), (need_draft, "draft")):
            if needed and spec.get(f"{kind}_size_bytes"):
                needed_bytes += _missing_bytes(directory, spec[f"{kind}_file"], spec[f"{kind}_size_bytes"])
        if need_manifest:
            needed_bytes += sum(_missing_bytes(directory, a["filename"], a["size_bytes"])
                                for a in spec["adapters"])
        if needed_bytes > 0:
            knurl_pull.check_disk_space(directory, needed_bytes)
    result = None
    if args.pull and (need_base or need_draft or need_manifest):
        result = knurl_pull.pull_tier(
            tier, args.models_dir, include_base=need_base, include_draft=need_draft,
            include_adapters=need_manifest, allow_missing_adapters=False, dry_run=args.dry_run,
        )
        for key in ("base_model", "draft_model"):
            if result.get(key):
                assets[key] = Path(result[key]["dest" if args.dry_run else "path"])
        if result.get("knurl_adapters"):
            assets["manifest"] = Path(result["knurl_adapters"])
    if not assets["base_model"]:
        if not args.dry_run:
            raise ValueError(f"Missing {tier} base model. Run knurl up --tier {tier} --pull or pass --base-model PATH.")
        assets["base_model"] = directory / knurl_pull.TIERS[tier]["base_file"]
        print("Previewing expected base path. Use --pull to download.", file=sys.stderr)
    elif not args.dry_run:
        print("Verifying cached weights...", file=sys.stderr, flush=True)
        # A checkout's own models directory and an explicit weight lock have their own inventory.
        developer = use_checkout_lock or (
            assets["manifest"] is not None and assets["manifest"].parent == repo_models_dir)
        verify_tier_weights(
            tier,
            assets,
            custom_base=args.base_model is not None,
            custom_draft=args.draft_model is not None,
            custom_manifest=args.manifest is not None or developer,
        )
    if use_draft and not assets["draft_model"]:
        print("Nano drafter absent. Using ngram-simple only. Add --pull to download.", file=sys.stderr)
    planned = result and result.get("manifest_url")
    registry = None
    if assets["manifest"] and not args.base_only:
        registry = router.AdapterRegistry.load(assets["manifest"], size, weight_lock=weight_lock)
    elif not planned:
        print("No local adapter manifest found. Using base weights without adapters.", file=sys.stderr)

    cmd = build_up_command(tier, profile, port=backend_port, llama_server=binary or args.llama_server,
                           weight_lock=weight_lock, registry=registry, **assets)
    draft_enabled = assets["draft_model"] is not None
    ctx_size = router.resolve_vram_preset("16gb" if tier == "bolt" else profile)["ctx"]
    banner = format_connect_banner(tier, args.port, alias, draft_enabled=draft_enabled,
                                   ready=not args.dry_run, adapters=registry.ids if registry else (),
                                   ctx_size=ctx_size,
                                   planned=[a["bit_id"] for a in knurl_pull.TIERS[tier]["adapters"]]
                                   if planned else ())
    if args.dry_run:
        if planned:
            result["adapter_plan"] = "Load --lora adapters listed in the remote manifest if available"
        if args.json:
            print(json.dumps(dict(tier=tier, profile=profile, model_id=alias, port=args.port,
                                  backend_port=backend_port, routing=args.routing, pull=result,
                                  draft_enabled=draft_enabled, cmd=cmd, banner=banner, dry_run=True)))
        else:
            if result:
                print(json.dumps(result, indent=2))
            print(shlex.join(cmd))
            print(banner)
        return 0
    return _serve(cmd, args.port, alias, banner, backend_port=backend_port, registry=registry,
                  profile=profile, root=args.root, draft_enabled=draft_enabled, routing=args.routing,
                  allow_edits=args.allow_edits, ready_timeout=args.ready_timeout)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="knurl up", description=__doc__)
    parser.add_argument("--tier", choices=("auto", *PROFILES), default="auto")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--backend-port", type=int, help="Internal llama-server port (default first free above --port)")
    parser.add_argument("--root", type=Path, help="Trusted Sidekick project directory (check-only)")
    parser.add_argument("--allow-edits", action="store_true",
                        help="Let authorized Sidekick clients repair files in the project")
    parser.add_argument("--routing", choices=("auto", "base"), default="auto",
                        help="auto: model knurl-TIER:BIT or header X-Knurl-Bit overrides automatic and tool "
                             "routing. base: always use stock weights, ignoring every adapter choice")
    parser.add_argument("--ready-timeout", type=float, default=90, metavar="SECONDS",
                        help="How long to wait for llama-server to load (default 90)")
    parser.add_argument("--models-dir", type=Path, default=Path.home() / ".knurl" / "models")
    parser.add_argument("--manifest", type=Path, help="Adapter registry JSON")
    parser.add_argument("--base-model", type=Path, help="Override the base GGUF")
    parser.add_argument("--draft-model", type=Path, help="Override the Nano draft GGUF")
    parser.add_argument("--no-draft", action="store_true", help="Disable Nano's 0.8B speed drafter")
    parser.add_argument("--pull", action="store_true", help="Download missing weights before launch")
    parser.add_argument("--base-only", action="store_true",
                        help="Serve stock base weights without fetching or loading specialist adapters")
    parser.add_argument("--print-cmd", "--dry-run", dest="dry_run", action="store_true",
                        help="Preview command and connection settings without downloading or serving")
    parser.add_argument("--json", action="store_true", help="Machine-readable preview")
    parser.add_argument("--llama-server", default="llama-server", metavar="PATH")
    args = parser.parse_args(argv)
    if args.json and not args.dry_run:
        parser.error("--json requires --dry-run or --print-cmd")
    if not 0 < args.ready_timeout < float("inf"):
        parser.error("--ready-timeout must be a positive number of seconds")
    try:
        return _launch(args)
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, AttributeError, http.client.HTTPException) as exc:
        print(f"knurl up: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
