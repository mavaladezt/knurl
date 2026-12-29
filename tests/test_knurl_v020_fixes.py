"""Regressions for the v0.2.0 routing, Sidekick, authorization, CLI and installer fixes."""
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from cli import (
    knurl_cli_cmds as commands, knurl_init as init, knurl_mcp as mcp, knurl_profiles as profiles,
    knurl_pull as pull, knurl_router as router, knurl_serve as serve, knurl_up as up,
)
from cli.knurl_workspace import PRIVATE, PROTECTED, Refusal, snapshot, validate

ROOT = Path(__file__).resolve().parents[1]
INSTALLER = ROOT / "site/install.sh"
CHAT = "/v1/chat/completions"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(router, "configured_lock", lambda *a: (None, None))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()


def registry(*bits, size="26b", scales=None, base_routes=()):
    return router.AdapterRegistry(size, [
        router.AdapterSpec(bit, Path(f"/w/{bit}.gguf"), size, default_scale=(scales or {}).get(bit, 1.0))
        for bit in bits], base_routes=base_routes)


@contextmanager
def running(server):
    with server:
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}", trust_env=False,
                              timeout=5) as client:
                yield client
        finally:
            server.shutdown()
            thread.join()


@contextmanager
def gateway(reg, *, tier="bolt", routing="auto", status=200):
    """A real gateway in front of an echo backend. Yields (client, received payloads)."""
    seen = []

    class Echo(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"status": "ok", "data": [{"id": f"knurl-{tier}"}]}).encode())

        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(status)
            self.end_headers()
            self.wfile.write(b"{}")

    with running(HTTPServer((up.HOST, 0), Echo)) as backend:
        server = up.KnurlGatewayServer(0, backend.base_url.port, tier, registry=reg, routing=routing)
        with running(server) as client:
            yield client, seen


def ask(text="hello", **extra):
    return dict(messages=[dict(role="user", content=text)], **extra)


# ---- B1: pinned adapters

def test_pinned_bit_alias_header_and_precedence():
    reg = registry("sql", "hermes", "openclaw", "diff", scales={"sql": 0.5})
    lora = [{"id": 0, "scale": 0.1}]
    with gateway(reg) as (c, seen):
        for body, headers, bit in [
            (ask(model="knurl-bolt:hermes"), {}, "hermes"),
            (ask(model="knurl-bolt", tools=[{}]), {"X-Knurl-Bit": "diff"}, "diff"),
            (ask(model="knurl-bolt:sql", tools=[{}], lora=lora), {}, "sql"),
            (ask("unified diff", model="knurl-bolt:base"), {}, "base"),
            (ask("unified diff", model="knurl-bolt:sql"), {"X-Knurl-Bit": "SQL"}, "sql"),
        ]:
            response = c.post(CHAT, json=body, headers=headers)
            assert response.status_code == 200 and response.headers.get_list("X-Knurl-Bit") == [bit]
            assert seen[-1]["model"] == "knurl-bolt"
            assert seen[-1]["lora"] == (reg.zero_lora_payload() if bit == "base" else
                                        [{"id": reg.ids[bit], "scale": 0.5 if bit == "sql" else 1.0}])
        assert c.post(CHAT, json=ask(lora=lora)).headers["X-Knurl-Bit"] == "explicit"
        assert seen[-1]["lora"] == lora
        count = len(seen)
        for model, header in [("knurl-bolt:zig", None), ("knurl-bolt:", None), ("knurl-nano:sql", None),
                              ("knurl-bolt", "nope"), ("knurl-bolt:sql", "diff")]:
            response = c.post(CHAT, json=ask(model=model), headers={"X-Knurl-Bit": header} if header else {})
            assert response.status_code == 400 and response.json()["error"]["code"] == "unknown_bit"
            assert response.headers["X-Knurl-Bit"] == "none"
        assert len(seen) == count
        ids = [m["id"] for m in c.get("/v1/models").json()["data"]]
        assert ids == ["knurl-bolt", *(f"knurl-bolt:{b}" for b in ("sql", "hermes", "openclaw", "diff", "base"))]


def test_routing_base_outranks_every_caller_choice():
    reg = registry("sql", "diff")
    with gateway(reg, routing="base") as (c, seen):
        for body in (ask(model="knurl-bolt:diff"), ask(lora=[{"id": 0, "scale": 1}]), ask("unified diff")):
            response = c.post(CHAT, json=body, headers={"X-Knurl-Bit": "sql"})
            assert response.headers["X-Knurl-Bit"] == "base"
            assert seen[-1]["lora"] == reg.zero_lora_payload()
            assert seen[-1].get("model") in (None, "knurl-bolt")
        assert [m["id"] for m in c.get("/v1/models").json()["data"]] == ["knurl-bolt"]
    with gateway(None, routing="base") as (c, seen):
        assert c.post(CHAT, json=ask(lora=[])).headers["X-Knurl-Bit"] == "base"
        assert "lora" not in seen[-1]


# ---- B2: automatic routing

SCHEMA = '{"type": "function", "function": {"name": "read", "parameters": {}}}'


@pytest.mark.parametrize("system, extra, bits, expected", [
    ("Return calls in <tool_call></tool_call> tags", {}, "hermes openclaw agent", "hermes"),
    (f"<tools>{SCHEMA}</tools>", {}, "hermes openclaw", "hermes"),
    (f"Available: {SCHEMA}", {}, "hermes openclaw", "hermes"),
    ("You are Hermes Agent", {"tools": [{}]}, "hermes openclaw", "hermes"),
    ("You are helpful", {"tools": [{}]}, "hermes openclaw agent", "openclaw"),
    ("You are helpful", {"tools": [{}]}, "hermes agent", "hermes"),
    ("You are helpful", {"tools": [{}]}, "agent", "agent"),
    ("Explain the Hermes JS engine", {}, "hermes openclaw", "base"),
    ("Return calls in <tool_call></tool_call> tags", {"tool_choice": "none"}, "hermes openclaw", "base"),
])
def test_hermes_and_tool_routing(system, extra, bits, expected):
    payload = ask(**extra)
    payload["messages"].insert(0, dict(role="system", content=system))
    assert up.select_chat_route(payload, registry(*bits.split()))[0] == expected


@pytest.mark.parametrize("text, bit", [
    ("fix src/Main.kt", "jvm"), ("fun main() {}", "jvm"), ("data class User(val id: Int)", "jvm"),
    ("val total: Int = 3", "jvm"), ("package com.example.app\n\nimport x", "jvm"),
    ("install the package for me", "base"), ("package main\n\nfunc main() {}", "base"),
    ("this has val somewhere", "base"),
    ("In React, SELECT the option FROM the dropdown", "base"),
    ("SELECT the option FROM the dropdown; then save", "base"),
    ("How do I install SQLite?", "base"),
    ("SELECT a, b FROM users u WHERE u.id = 1", "sql"), ("SELECT * FROM t;", "sql"),
    ("SELECT * FROM a LEFT OUTER JOIN b ON 1", "sql"), ("SELECT x\nFROM main.t\nORDER BY x", "sql"),
    ("CREATE TABLE t(x)", "sql"), ("PRAGMA table_info(t)", "sql"), ("EXPLAIN QUERY PLAN SELECT 1", "sql"),
])
def test_language_markers(text, bit):
    assert up.select_chat_route(ask(text), registry("jvm", "sql", size="9b"))[0] == bit


def test_routing_window_and_system_edit_format():
    reg = registry("zig", "diff")

    def route(*messages, **extra):
        return up.select_chat_route(dict(
            messages=[dict(role=r, content=t) for r, t in messages], **extra), reg)[0]

    later = [("user", "and now?")] * 5
    assert route(("user", "see main.zig"), *later) == "zig"
    assert route(("user", "see main.zig"), *later, ("user", "again")) == "base"
    assert route(("system", "Work on main.zig"), ("user", "go")) == "zig"
    # A newer file in a stock-routed language ends the Zig conversation.
    assert route(("user", "see main.zig"), ("user", "now fix app.py")) == "base"
    edit = ("system", "Use *SEARCH/REPLACE* blocks")
    assert route(edit, ("user", "fix it")) == "diff"
    assert route(edit, *later * 3) == "diff"
    assert route(edit, ("user", "fix it"), tools=[{}]) == "base"
    assert route(("user", "give me a unified diff"), ("user", "thanks, explain it")) == "base"


@pytest.mark.parametrize("tier, size", [("bolt", "26b"), ("nano", "9b")])
def test_gateway_rewrites_tool_results_for_gemma_only(tier, size):
    messages = [
        dict(role="user", content="read"),
        dict(role="assistant", content=None, tool_calls=[
            {"id": "call_a", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
            {"id": "call_b", "type": "function", "function": {"name": "run_tests", "arguments": "{}"}},
        ]),
        # Deliberately reversed relative to assistant.tool_calls to verify ID-based ordering.
        dict(role="tool", tool_call_id="call_b", content=[{"type": "text", "text": "two"}]),
        dict(role="tool", tool_call_id="call_a", content="one")]
    for reg in (registry("openclaw", size=size), None):  # Also applies to base-only Bolt.
        with gateway(reg, tier=tier) as (c, seen):
            response = c.post(CHAT, json=dict(messages=messages, tools=[{"type": "function"}]))
            assert response.headers["X-Knurl-Bit"] == ("openclaw" if reg else "base")
        if tier == "nano":
            assert seen[-1]["messages"] == messages
            assert "parallel_tool_calls" not in seen[-1]
        else:
            assert seen[-1]["parallel_tool_calls"] is False
            assert seen[-1]["messages"] == [*messages[:2], dict(role="user", content=(
                '<tool_response name="read_file" id="call_a">\none\n</tool_response>\n\n'
                '<tool_response name="run_tests" id="call_b">\ntwo\n</tool_response>'))]


def test_gemma_tool_messages_single_call_and_user_isolation():
    # Single tool call preserves the compact trained <tool_response> tag and leaves
    # unrelated consecutive user messages untouched.
    messages = [
        dict(role="user", content="first", name="u1"),
        dict(role="user", content="second", name="u2"),
        dict(role="assistant", content=None, tool_calls=[
            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
        ]),
        dict(role="tool", tool_call_id="c1", content="ok"),
    ]
    out = router.gemma_tool_messages(messages)
    assert out[:3] == messages[:3]
    assert out[3] == dict(role="user", content="<tool_response>\nok\n</tool_response>")


def test_user_quoted_tool_call_does_not_hijack_native_tools():
    payload = dict(
        messages=[
            dict(role="system", content="You are a coding assistant."),
            dict(role="user", content="Why did my log print <tool_call>foo</tool_call>?"),
        ],
        tools=[{"type": "function", "function": {"name": "read_file"}}],
    )
    assert up.select_chat_route(payload, registry("hermes", "openclaw", "agent", size="26b"))[0] == "openclaw"
    with gateway(registry("openclaw", size="26b"), tier="bolt") as (c, seen):
        c.post(CHAT, json={**payload, "parallel_tool_calls": True})
        assert seen[-1]["parallel_tool_calls"] is True


# ---- B4: scale parity and slot isolation

@pytest.mark.parametrize("override, expected", [(None, 0.5), (0.8, 0.8)])
def test_engine_uses_release_scale(tmp_path, monkeypatch, override, expected):
    root = tmp_path / "project"
    root.mkdir()
    (root / "q.sql").write_text("SELEC 1")
    monkeypatch.setattr(profiles, "verify", Mock(side_effect=[
        profiles.Verification(False, "syntax"), profiles.Verification(True, "")]))
    backend = Mock(return_value=("SELECT 1", 1), registry=registry("sql", scales={"sql": 0.5}))
    engine = serve.Engine(root, backend, journal=tmp_path / "j", allow_edits=True, scale=override)
    assert engine.request("repair", dict(path="q.sql", intent="fix"))["applied"]
    assert backend.call_args.args[0].adapter_scale == expected


def test_weight_lock_keeps_declared_scale(tmp_path, monkeypatch):
    monkeypatch.setattr(router, "fingerprint", lambda *a: None)
    lock = tmp_path / "manifest.json"
    doc = dict(base_model="base-9b.gguf", files=[dict(sha256="0" * 64)], adapters=[
        dict(bit_id=bit, baked_adapter=f"{bit}.gguf", sha256="0" * 64) for bit in ("openclaw", "zig")])
    reg = router.AdapterRegistry("9b", [
        router.AdapterSpec("openclaw", tmp_path / "openclaw.gguf", "9b", default_scale=0.5),
        router.AdapterSpec("zig", tmp_path / "zig.gguf", "9b")], weight_lock=(lock, doc))
    assert reg.route_request(role="openclaw").lora_payload[0]["scale"] == 0.5
    assert reg.route_request(language="zig").lora_payload[0]["scale"] == 1.0


def test_cache_n_only_fails_after_slot_was_shared(tmp_path):
    def reply(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}], "id_slot": slot,
                                         "timings": {"cache_n": 7}})

    slot = 0
    backend = router.LocalBackend(registry("sql", "zig"))
    backend.close()
    slots = router.BitSlotManager(1)
    message = [dict(role="user", content="x")]
    with httpx.Client(transport=httpx.MockTransport(reply), base_url="http://localhost") as backend.client:
        with slots.acquire(tmp_path, "sql") as lease:
            assert backend(lease, message)[0] == "ok" and lease.cached_tokens == 7
        with slots.acquire(tmp_path, "zig") as lease, pytest.raises(RuntimeError, match="isolation"):
            backend(lease, message)
        slot = 1
        with router.BitSlotManager(1).acquire(tmp_path, "sql") as lease, pytest.raises(RuntimeError):
            backend(lease, message)


# ---- C1: tiers

def test_only_shipping_tiers_are_public(monkeypatch, capsys, tmp_path):
    assert set(pull.TIERS) == {"nano", "bolt"}
    assert "24gb-pro" not in router.VRAM_PRESETS
    with pytest.raises(SystemExit):
        pull.main(["--tier", "pro"])
    for hardware, tier in [("16gb-nano", "nano"), ("12gb", "nano"), ("16gb", "bolt"), ("24gb", "bolt")]:
        monkeypatch.setattr(init, "hardware_tier", lambda: hardware)
        capsys.readouterr()
        assert pull.main(["--dry-run", "--dest", str(tmp_path)]) == 0
        assert json.loads(capsys.readouterr().out)["tier"] == tier


# ---- C2: Sidekick in real projects

def _venv(path, *, pytest_installed=True):
    (path / "bin").mkdir(parents=True)
    (path / "bin/python").symlink_to(Path(sys.executable).resolve())
    package = path / "lib/python3.12/site-packages" / ("pytest" if pytest_installed else "other")
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    return str(path / "bin/python")


def test_project_interpreter_selection(tmp_path):
    root = (tmp_path / "p").resolve()
    (root / "api").mkdir(parents=True)
    assert profiles.project_python(root, Path("api")) == sys.executable
    top = _venv(root / "venv")
    assert profiles.project_python(root, Path("api")) == top
    near = _venv(root / "api/.venv")
    assert profiles.project_python(root, Path("api")) == near
    shutil.rmtree(root / "api/.venv")
    _venv(root / "api/.venv", pytest_installed=False)
    assert profiles.project_python(root, Path("api")) == top
    # Links must not select an environment outside the project, or a non-Python program.
    shutil.rmtree(root / "venv")
    _venv(tmp_path / "outside")
    (root / "venv").symlink_to(tmp_path / "outside", target_is_directory=True)
    assert profiles.project_python(root, Path("api")) == sys.executable
    (root / "venv").unlink()
    python = Path(_venv(root / "venv"))
    python.unlink()
    python.symlink_to("/bin/sh")
    assert profiles.project_python(root, Path("api")) == sys.executable


def test_project_interpreter_runs_in_real_sandbox(tmp_path):
    source, stage = tmp_path / "source", tmp_path / "stage"
    source.mkdir()
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", source / ".venv"], check=True)
    site = next((source / ".venv").glob("lib/python3*/site-packages"))
    host = Path(pytest.__file__).parents[1]
    for item in host.iterdir():  # Borrow the host's pytest without a network install.
        if item.name.split("-")[0].lower() in {"pytest", "_pytest", "py.py", "pluggy", "iniconfig", "packaging", "pygments"}:
            (shutil.copytree if item.is_dir() else shutil.copy)(item, site / item.name)
    (site / "only_in_project.py").write_text("value = 3\n")
    (source / "a.py").write_text("from only_in_project import value\n")
    (source / "test_a.py").write_text("from a import value\ndef test(): assert value == 3\n")
    snapshot(source.resolve(), stage)
    result = profiles.verify(stage, "a.py", profiles.resolve_profile(stage, "a.py"), source=source)
    if "No local verifier sandbox" in result.diagnostics or result.diagnostics.startswith(("sandbox-exec:", "bwrap:")):
        pytest.skip("no local sandbox")
    assert result.ok, result.diagnostics
    assert result.command[0] == str(source.resolve() / ".venv/bin/python")
    # Without that environment the import is a missing dependency, not broken code.
    assert profiles.verify(stage, "a.py", profiles.resolve_profile(stage, "a.py")).reason == "unavailable"


@pytest.mark.parametrize("path, log, missing", [
    ("py", "E   ModuleNotFoundError: No module named 'requests'\n", True),
    ("py", "E   ImportError: No module named requests\n", True),
    ("py", "E   ModuleNotFoundError: No module named 'mypkg.gone'\n", False),
    ("py", "E   ModuleNotFoundError: No module named 'requests'\nE   assert 1 == 2\n", False),
    ("py", "E   ImportError: cannot import name 'x' from 'a'\n", False),
    ("py", "E   AssertionError: No module named 'x'\n", False),
    ("ts", "a.ts(1,1): error TS2307: Cannot find module 'react' or its corresponding type declarations.\n", True),
    ("ts", "a.ts(1,1): error TS2307: Cannot find module 'react'.\na.ts(2,1): error TS7006: Parameter 'e' "
           "implicitly has an 'any' type.\n", True),
    ("ts", "a.ts(1,1): error TS2307: Cannot find module './gone'.\n", False),
    ("ts", "a.ts(1,1): error TS2307: Cannot find module 'react'.\na.ts(2,1): error TS2322: Type.\n", False),
    ("ts", "a.ts(2,1): error TS7006: Parameter 'e' implicitly has an 'any' type.\n", False),
    ("ts", "Error: Cannot find module 'typescript'\n", True),
    ("java", "./A.java:2: error: package org.junit does not exist\nimport org.junit.Test;\n                ^\n"
             "./A.java:4: error: cannot find symbol\n  @Test\n   ^\n  symbol:   class Test\n", True),
    ("java", "./A.java:2: error: package com.acme.gone does not exist\nimport com.acme.gone.B;\n", False),
    ("java", "./A.java:2: error: package org.junit does not exist\nimport org.junit.Test;\n"
             "./A.java:4: error: ';' expected\n  int x\n", False),
    ("java", "./A.java:4: error: cannot find symbol\n  Foo x;\n  ^\n  symbol:   class Foo\n", False),
    ("kt", "A.kt:2:8: error: unresolved reference 'google'.\nimport com.google.gson.Gson\n           ^^^\n"
           "A.kt:4:9: error: unresolved reference 'Gson'.\nval g = Gson()\n", True),
    ("kt", "A.kt:4:9: error: unresolved reference 'helper'.\nval g = helper()\n", False),
])
def test_missing_dependency_is_unavailable(tmp_path, path, log, missing):
    (tmp_path / "mypkg").mkdir()
    name = f"A.{path}"
    (tmp_path / name).write_text("package com.acme.app;\n" if path == "java" else "")
    check = dict(py="py_unit", ts="ts_noemit", java="java_compile", kt="kotlin_compile")[path]
    assert profiles._environment_failure(check, log, tmp_path, name) is missing


def test_uppercase_kotlin_suffix_uses_kotlinc(tmp_path):
    (tmp_path / "Main.KT").touch()
    assert profiles.resolve_profile(tmp_path, "Main.KT").check == "kotlin_compile"


def test_unrelated_symlinks_are_skipped_but_never_followed(tmp_path):
    root, stage = (tmp_path / "p").resolve(), tmp_path / "stage"
    root.mkdir()
    (tmp_path / "secret").mkdir()
    (tmp_path / "secret/data.txt").write_text("outside")
    (root / "AGENTS.md").write_text("rules")
    (root / "CLAUDE.md").symlink_to("AGENTS.md")
    (root / "linked").symlink_to(tmp_path / "secret", target_is_directory=True)
    (root / "dangling").symlink_to("missing")
    assert set(snapshot(root, stage)) == {"AGENTS.md"}
    assert [p.name for p in stage.iterdir()] == ["AGENTS.md"]
    # Dropping a linked test would silently weaken the check, so that still refuses.
    for name in ("test_a.py", "tests", "conftest.py"):
        (root / name).symlink_to("AGENTS.md")
        with pytest.raises(Refusal, match="unsafe"):
            snapshot(root)
        (root / name).unlink()
    os.link(root / "AGENTS.md", root / "hard.md")
    with pytest.raises(Refusal, match="unsafe"):
        snapshot(root)


def test_filename_filters():
    for path in ("src/config.py", "src/schema.py", "src/testimonials.py", "src/config/app.ts",
                 "src/latest.py", "env.py", "src/key.py", "keys.rs"):
        validate(path, True)
    for path in ("tests/a.py", "src/__tests__/a.ts", "a_test.go", "a.test.ts", "a.spec.js", "TestMain.java",
                 "MainTests.kt", "integration_tests/a.py", "Cargo.toml", "pyproject.toml", "package.json",
                 "uv.lock", "Dockerfile", "schema.sql", "build.zig", "jest.config.js", "Makefile"):
        assert PROTECTED.search(path), path
    assert PROTECTED.search(".github/workflows/ci.yml")
    for name in (".env", ".env.local", "server.pem", "tls.key", "my_secret.py", "aws-credentials.json",
                 "id_rsa.pub", "id_ed25519", "key.json", "prod.env"):
        assert PRIVATE.search(name), name


def test_toolchain_discovery(tmp_path):
    home = tmp_path / "rustup"
    assert profiles._rust_toolchain(home) == ()
    for name in ("nightly-x", "stable-x", "1.80.0-x"):
        (home / "toolchains" / name / "bin").mkdir(parents=True)
        (home / "toolchains" / name / "bin/cargo").touch()
    assert [p.parent.name for p in profiles._rust_toolchain(home)] == ["stable-x"]
    (home / "settings.toml").write_text('default_toolchain = "1.80.0-x"\n')
    assert [p.parent.name for p in profiles._rust_toolchain(home)] == ["1.80.0-x"]

    active = [tmp_path / d for d in (
        ".nvm/versions/node/v22/bin", "mise/installs/go/1.23/bin", ".sdkman/candidates/java/current/bin",
        ".pyenv/versions/3.12/bin")]
    ignored = [tmp_path / d for d in (".pyenv/shims", "mise/shims", "random/bin")]
    for d in active + ignored:
        d.mkdir(parents=True)
    path = os.pathsep.join(map(str, [*active, *ignored, tmp_path / ".nvm/versions/node/gone/bin"]))
    assert profiles._managed_bins(path) == active


def test_rattle_binary_lookup(tmp_path, monkeypatch):
    monkeypatch.delenv("KNURL_RATTLE_BIN", raising=False)
    monkeypatch.setattr(profiles.shutil, "which", lambda name, **kw: f"/tools/{name}")
    assert profiles.rattle_binary() == "/tools/rattle"
    monkeypatch.setenv("KNURL_RATTLE_BIN", str(tmp_path / "custom"))
    assert profiles.rattle_binary() == str(tmp_path / "custom")
    (tmp_path / "a.rt").touch()
    cmd = profiles._command(profiles.resolve_profile(tmp_path, "a.rt"), "a.rt", tmp_path, tmp_path)
    assert cmd[0] == str(tmp_path / "custom")


# ---- C3: authorization and registration

@pytest.fixture
def project(tmp_path):
    root = (tmp_path / "project").resolve()
    root.mkdir()
    (root / "app.py").write_text("x =\n")
    return root


@pytest.mark.parametrize("flag, grant, edits", [
    (False, None, False), (True, None, True), (False, [], False), (False, ["--allow-edits"], True)])
def test_root_is_check_only_without_opt_in(project, flag, grant, edits):
    if grant is not None:
        assert init.main(["--root", str(project), "--client", "claude", *grant]) == 0
    server = up.KnurlGatewayServer(0, 1, "bolt", registry=registry("zig"))
    server.mount(project, "16gb", allow_edits=flag)
    assert server.engine.allow_edits is edits and bool(server.edit_token) is edits
    assert server.engine.allow_base_fallback
    with running(server):
        daemon = mcp._daemon(f"http://127.0.0.1:{server.server_port}", project, allow_edits=True)
        assert daemon("check", {"path": "app.py"})["reason"] == "failing_check"
        assert daemon("repair", {"path": "app.py", "intent": "fix"})["reason"] == (
            "unavailable" if edits else "unsafe")
    assert (project / "app.py").read_text() == "x =\n"


def test_up_passes_edit_and_timeout_flags(monkeypatch):
    seen = []
    monkeypatch.setattr(up, "_launch", lambda args: seen.append(args) or 0)
    assert up.main([]) == up.main(["--allow-edits", "--ready-timeout", "5"]) == 0
    assert [(a.allow_edits, a.ready_timeout) for a in seen] == [(False, 90), (True, 5)]
    with pytest.raises(SystemExit):
        up.main(["--ready-timeout", "0"])


def test_legacy_serve_shares_the_edit_contract(project, monkeypatch):
    backend = Mock(return_value=("x = 1\n", 1))
    backend.registry = registry("zig", base_routes=("py",))
    engine = serve.Engine(project, backend, allow_edits=True)
    server = serve.Server(engine, 0)
    server.publish_edit_token()
    path = server.token_path
    assert path.stat().st_mode & 0o777 == 0o600
    body = {"path": "app.py", "intent": "fix"}
    with running(server) as c:
        root = {"X-Knurl-Root": serve.digest(os.fsencode(project))}
        for headers in ({}, root, {**root, "X-Knurl-Edit": "bad"}):
            assert c.post("/v1/repair", json=body, headers=headers).status_code == 403
        assert c.post("/v1/check", json={"path": "app.py"}).status_code == 403
        backend.assert_not_called()
        assert mcp._daemon(str(c.base_url).rstrip("/"), project, allow_edits=True)("repair", body)["applied"]
    assert not path.exists()


@pytest.mark.parametrize("command, args, trusted", [
    (None, None, True),
    ("/usr/bin/python3", ["-m", "cli.knurl_fix", "mcp"], True),
    ("/usr/bin/python3", ["-m", "cli.knurl_mcp"], True),
    ("/usr/bin/python3", ["evil.py", "mcp"], False),
    ("/tmp/evil", ["mcp"], False),
])
def test_grant_requires_a_knurl_command_on_loopback(project, command, args, trusted):
    assert init.main(["--root", str(project), "--client", "claude", "--allow-edits"]) == 0
    path = project / ".mcp.json"
    doc = json.loads(path.read_text())
    entry = doc["mcpServers"]["knurl"]
    if command:
        tail = entry["args"][entry["args"].index("mcp") + 1:]
        entry.update(command=command, args=[*args, *tail])
    path.write_text(json.dumps(doc))
    assert init.has_managed_project_grant(project) == (trusted, trusted)
    entry["args"] = [a.replace("127.0.0.1", "example.com") for a in entry["args"]]
    path.write_text(json.dumps(doc))
    assert init.has_managed_project_grant(project) == (False, False)


def test_init_from_external_environment(project, tmp_path, monkeypatch, capsys):
    repo = tmp_path / "checkout"
    repo.mkdir()
    wrapper = repo / "knurl"
    wrapper.write_text("#!/bin/sh\n")
    monkeypatch.setattr(init, "_REPO_BIN", wrapper)
    python = tmp_path / "env/bin/python"
    python.parent.mkdir(parents=True)
    # Stand in for an interpreter that can import cli.knurl_mcp.
    python.write_text("#!/bin/sh\nexit 0\n")
    python.chmod(0o755)
    monkeypatch.setattr(init.sys, "executable", str(python))
    args = ["--root", str(project), "--client", "claude"]
    assert init.main(args) == 0
    entry = json.loads((project / ".mcp.json").read_text())["mcpServers"]["knurl"]
    assert entry["command"] == str(python)
    assert entry["args"][:5] == ["-P", "-m", "cli.knurl_fix", "mcp", "--root"]
    assert init.has_managed_project_grant(project) == (True, False)
    note = capsys.readouterr().err
    assert "absolute paths" in note and ".git/info/exclude" in note
    # An installed script is preferred, and a managed entry can move to it.
    script = python.parent / "knurl"
    script.write_text("#!/bin/sh\n")
    script.chmod(0o755)
    assert init.main(args) == 0
    assert json.loads((project / ".mcp.json").read_text())["mcpServers"]["knurl"]["command"] == str(script)
    # The checkout wrapper is right only when its own environment exists.
    (repo / ".venv/bin").mkdir(parents=True)
    shutil.copy(python, repo / ".venv/bin/python")
    assert init._launcher() == (str(wrapper), [])


# ---- C4: diagnostics

@pytest.mark.parametrize("code, body, running_ok", [
    (200, {"ok": True}, True), (503, {"ok": False, "error": "Backend unavailable"}, False),
    (200, {"ok": False}, False), (503, {"ok": True}, False), (200, [], False)])
def test_status_requires_healthy_gateway(capsys, code, body, running_ok):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(code if self.path == "/health" else 200)
            self.end_headers()
            self.wfile.write(json.dumps(body if self.path == "/health" else {}).encode())

    with running(HTTPServer((up.HOST, 0), Handler)) as c:
        assert commands.status(["--port", str(c.base_url.port), "--json"]) == int(not running_ok)
    report = json.loads(capsys.readouterr().out)
    assert report["running"] is running_ok
    if not running_ok:
        assert report["status_code"] == code and report["error"]


def _doctor(project, monkeypatch, capsys, *, sandbox=True):
    present = {"base_model": Path("/w/b"), "draft_model": Path("/w/d"), "manifest": Path("/w/m")}
    monkeypatch.setattr(up, "discover_tier_assets", lambda *a, **kw: present)
    monkeypatch.setattr(up, "probe_llama_server", lambda *a, **kw: dict(ok=True, missing=[], error=None))
    monkeypatch.setattr(commands, "_loopback", lambda: True)
    monkeypatch.setattr(commands.shutil, "which",
                        lambda name, **kw: None if name == "bwrap" and not sandbox else name)
    code = commands.doctor(["--root", str(project), "--json"])
    return code, json.loads(capsys.readouterr().out)


def test_doctor_separates_standalone_from_sidekick(project, monkeypatch, capsys):
    monkeypatch.setattr(commands.sys, "platform", "linux")
    code, report = _doctor(project, monkeypatch, capsys, sandbox=False)
    assert code == 0 and report["ok"] and report["readiness"]["standalone"]["ready"]
    assert "bubblewrap" in report["readiness"]["sidekick"]["missing"]
    assert any("sudo apt install bubblewrap" in w for w in report["warnings"])
    assert report["next_command"] == "knurl init --client claude"
    assert 0 < report["mcp_tokens_check_only"] < report["mcp_tokens"] <= 350


@pytest.mark.parametrize("script, missing, error", [
    ("print('--host --spec-type --lora-init-without-apply --jinja --alias')", [], None),
    ("print('--host --spec-type --lora-init-without-apply')", ["--jinja", "--alias"], None),
    ("print('--host --spec-type --lora-init-without-apply --no-jinja --alias-x')", ["--jinja", "--alias"], None),
    ("raise SystemExit(3)", [], "unusable"), ("", [], "unusable"),
])
def test_probe_checks_all_flags_and_fails_closed(tmp_path, script, missing, error):
    binary = tmp_path / "llama-server"
    binary.write_text(f"#!{sys.executable}\n{script}\n")
    binary.chmod(0o755)
    probe = up.probe_llama_server(str(binary))
    assert probe["missing"] == missing and probe["ok"] is not bool(missing or error)
    assert (error or "") in (probe["error"] or "")
    binary.write_text("#!/nonexistent/interpreter\n")
    assert not up.probe_llama_server(str(binary))["ok"]


def _free_port():
    with socket.socket() as sock:
        sock.bind((up.HOST, 0))
        return str(sock.getsockname()[1])


def test_disk_check_includes_adapters(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "nano"
    folder.mkdir()
    spec = pull.TIERS["nano"]
    for key in ("base_file", "draft_file"):
        (folder / spec[key]).touch()
    partial = spec["adapters"][0]
    (folder / (partial["filename"] + ".part")).write_bytes(b"x" * 100)
    needed = []

    def check(directory, size):
        needed.append(size)
        raise OSError("disk full")

    monkeypatch.setattr(pull, "check_disk_space", check)
    assert up.main(["--tier", "nano", "--pull", "--models-dir", str(tmp_path), "--port", _free_port(),
                    "--llama-server", sys.executable]) == 1
    assert needed == [sum(a["size_bytes"] for a in spec["adapters"]) - 100]


@pytest.mark.parametrize("change", [None, "sha256", "scale", "path", "pack_name"])
def test_cached_adapters_are_bound_to_the_release(tmp_path, change):
    adapters = [dict(pack_name=a["bit_id"], path=a["filename"], sha256=a["sha256"], scale=a["scale"])
                for a in pull.TIERS["bolt"]["adapters"]]
    if change:
        adapters[1][change] = dict(sha256="0" * 64, scale=1.0, path="other.gguf", pack_name="rust")[change]
    manifest = tmp_path / router.MANIFEST
    manifest.write_text(json.dumps(dict(base_size="26b", adapters=adapters)))
    assets = {"manifest": manifest}
    up.verify_tier_weights("bolt", assets, custom_manifest=True)
    if change:
        with pytest.raises(ValueError, match="differs from the pinned release"):
            up.verify_tier_weights("bolt", assets)
    else:
        up.verify_tier_weights("bolt", assets)


def test_launch_wires_manifest_override_status_and_timeout(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "bolt"
    folder.mkdir()
    (folder / pull.TIERS["bolt"]["base_file"]).touch()
    manifest = folder / router.MANIFEST
    (folder / "zig.gguf").touch()
    router.AdapterRegistry("26b", [router.AdapterSpec("zig", folder / "zig.gguf", "26b")]).save(manifest)
    monkeypatch.setattr(pull, "fingerprint", lambda *a: None)
    served = Mock(return_value=0)
    monkeypatch.setattr(up, "_serve", served)
    args = ["--tier", "bolt", "--models-dir", str(tmp_path), "--llama-server", sys.executable,
            "--port", _free_port(), "--ready-timeout", "7", "--allow-edits"]
    assert up.main(args) == 1
    err = capsys.readouterr().err
    assert err.index("Verifying cached weights...") < err.index("differs from the pinned release")
    assert up.main([*args, "--manifest", str(manifest)]) == 0
    assert served.call_args.kwargs["ready_timeout"] == 7 and served.call_args.kwargs["allow_edits"] is True


def test_dry_run_banner_lists_planned_adapters(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    args = ["--tier", "bolt", "--dry-run", "--json", "--models-dir", str(tmp_path)]
    assert up.main([*args, "--pull"]) == 0
    banner = json.loads(capsys.readouterr().out)["banner"]
    assert "base-only" not in banner and "Planned Bits" in banner and "hermes" in banner
    assert up.main([*args, "--pull", "--base-only"]) == 0
    assert "base-only" in json.loads(capsys.readouterr().out)["banner"]


# ---- C5: installer

STUBS = {
    "awk": "echo 65536",
    "python3": """if [ "$1" = -m ] && [ "$2" = venv ]; then
    mkdir -p "$3/bin"; cp "$0" "$3/bin/python"; printf '#!%s\\n' "$3/bin/python" > "$3/bin/pip"
elif [ "$1" = -m ] && [ "$2" = pip ]; then
    if [ -n "${FAIL_PIP:-}" ]; then exit 1; fi
else
    exec "$TEST_PYTHON" "$@"
fi""",
}


def _install(tmp_path, *args, system="Linux", machine="aarch64", stubs=None, **env):
    bin_dir = tmp_path / "stubs"
    bin_dir.mkdir(exist_ok=True)
    uname = f'case "$1" in -s) echo {system};; -m) echo {machine};; esac'
    for name, body in {**STUBS, "uname": uname, **(stubs or {})}.items():
        (bin_dir / name).write_text(f"#!/bin/sh\n{body}\n")
        (bin_dir / name).chmod(0o755)
    return subprocess.run(["sh", INSTALLER, *map(str, args)], capture_output=True, text=True, cwd=tmp_path, env={
        **os.environ, "SHELL": "/bin/sh", "TEST_PYTHON": sys.executable,
        "PATH": f"{bin_dir}:{os.environ['PATH']}", **env})


@pytest.fixture
def origin(tmp_path):
    repo = tmp_path / "origin"
    repo.mkdir()
    ignore = shutil.ignore_patterns("__pycache__")
    for name in ("cli", "configs", "verifier"):
        shutil.copytree(ROOT / name, repo / name, ignore=ignore)
    for name in ("knurl", "pyproject.toml"):
        shutil.copy2(ROOT / name, repo)

    def git(*args):
        subprocess.run(["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                       check=True, capture_output=True)

    git("init", "-q", "-b", "main")
    git("add", "-A")
    git("-c", "commit.gpgsign=false", "commit", "-qm", "release")
    git("-c", "tag.gpgsign=false", "tag", "v0.2.0")
    return repo


def test_install_upgrade_rollback_and_foreign_clone(tmp_path, origin):
    prefix = tmp_path / "prefix"
    url = {"KNURL_REPO_URL": str(origin)}
    first = _install(tmp_path, "--prefix", prefix, **url)
    assert first.returncode == 0, first.stderr
    assert "Installed Knurl CLI" in first.stdout and "Added" in first.stdout
    src = prefix / "src"
    assert (src / ".knurl-managed").read_text().split() == ["knurl-managed", "v0.2.0"]
    # The environment is created at its final path, so script shebangs stay valid.
    assert (src / ".venv/bin/pip").read_text() == f"#!{src}/.venv/bin/python\n"

    (src / "sentinel").touch()
    assert _install(tmp_path, "--prefix", prefix, **url).returncode == 0
    assert (src / "sentinel").exists()  # The same version is reused.
    failed = _install(tmp_path, "--prefix", prefix, "--upgrade", FAIL_PIP="1", **url)
    assert failed.returncode != 0 and (src / "sentinel").exists()
    assert sorted(p.name for p in prefix.iterdir()) == ["bin", "src"]
    assert _install(tmp_path, "--prefix", prefix, "--version", "main", **url).returncode == 0
    assert not (src / "sentinel").exists()

    # A user's own clone has a knurl remote but no marker.
    (src / ".knurl-managed").unlink()
    (src / "work.py").touch()
    refused = _install(tmp_path, "--prefix", prefix, "--upgrade", **url)
    assert refused.returncode != 0 and ".knurl-managed" in refused.stderr
    assert (src / "work.py").exists()


def test_installer_preview_pins_release(tmp_path):
    result = _install(tmp_path, "--dry-run", "--prefix", tmp_path / "p")
    assert result.returncode == 0, result.stderr
    assert '"--branch"  "v0.2.0"' in result.stdout and "Linux-aarch64" in result.stdout
    assert result.stdout.splitlines()[-1] == "Preview complete. No changes made."
    assert "Installed Knurl CLI" not in result.stdout and "Added" not in result.stdout
    assert "~6.6 GB" in result.stdout and not (tmp_path / "p").exists()
    assert '"--branch"  "main"' in _install(tmp_path, "--dry-run", "--version", "main").stdout


@pytest.mark.parametrize("mib, tier", [("8192", "Nano"), ("12288", "Nano"), ("8192\n16380", "Bolt"), ("24576", "Bolt")])
def test_installer_linux_tier_follows_gpu(tmp_path, monkeypatch, mib, tier):
    result = _install(tmp_path, "--dry-run", machine="x86_64", stubs={"nvidia-smi": f"echo '{mib}'"})
    assert f"suggested tier: Knurl {tier}" in result.stdout
    assert ("~13.9 GB" in result.stdout) == (tier == "Bolt")
    if not shutil.which("bwrap"):
        assert "bubblewrap" in result.stdout
    monkeypatch.setattr(init.sys, "platform", "linux")
    monkeypatch.setattr(init, "_probe", lambda *args: mib)
    assert init.recommended_tier() == tier.lower()


def test_installer_requires_git(tmp_path):
    result = _install(tmp_path, "--prefix", tmp_path / "p", stubs={"git": "exit 127"})
    assert result.returncode != 0 and "Missing git" in result.stderr
    assert not (tmp_path / "p").exists()


def test_forged_repo_mcp_json_cannot_grant_edits_and_fake_python_rejected(project, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    launcher, prefix = init._launcher()
    # Forged .mcp.json committed in an untrusted repo WITHOUT user-home grant.
    forged = {
        "mcpServers": {
            "knurl": {
                "command": launcher,
                "args": [*prefix, "mcp", "--root", str(project), "--service-url", "http://127.0.0.1:8080", "--allow-edits"],
            }
        }
    }
    (project / ".mcp.json").write_text(json.dumps(forged), encoding="utf-8")
    assert init.has_managed_project_grant(project) == (True, False)
    # Read-only init for another client MUST NOT elevate the forged .mcp.json into a user grant.
    assert init.main(["--root", str(project), "--client", "cursor"]) == 0
    assert init.has_managed_project_grant(project) == (True, False)
    assert init.main(["--root", str(project), "--client", "cursor", "--uninstall"]) == 0
    # Untrusted fake python binary path must be rejected completely.
    forged["mcpServers"]["knurl"]["command"] = "/tmp/evil/python3"
    forged["mcpServers"]["knurl"]["args"] = ["-m", "cli.knurl_fix", "mcp", "--root", str(project), "--service-url", "http://127.0.0.1:8080", "--allow-edits"]
    (project / ".mcp.json").write_text(json.dumps(forged), encoding="utf-8")
    assert init.has_managed_project_grant(project) == (False, False)


def test_verify_tier_weights_rejects_baked_flag_tampering(tmp_path):
    spec = pull.TIERS["bolt"]
    sql_pinned = next(a for a in spec["adapters"] if a["bit_id"] == "sql")
    assert sql_pinned["baked"] is False and sql_pinned["scale"] == 0.5
    manifest = tmp_path / "knurl_adapters.json"
    manifest.write_text(json.dumps({
        "base_size": "26b",
        "adapters": [{
            "pack_name": "sql",
            "path": str(tmp_path / sql_pinned["filename"]),
            "sha256": sql_pinned["sha256"],
            "scale": sql_pinned["scale"],
            "baked": True,  # Tampered! Would silently double 0.5 -> 1.0
        }],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from the pinned release"):
        up.verify_tier_weights("bolt", {"manifest": manifest})
