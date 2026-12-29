import json
import os
import signal
import socket
import time
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import Mock

import httpx
import pytest

from cli import knurl_mcp, knurl_cli_cmds, knurl_init, knurl_pull, knurl_up as up


@pytest.mark.parametrize("ram,gpu,tier,profile", [
    (8, None, "nano", "8gb-nano"), (16, None, "nano", "16gb-nano"),
    (24, None, "bolt", "16gb"), (48, None, "bolt", "24gb"),
    (64, 8, "nano", "8gb-nano"), (64, 12, "nano", "16gb-nano"),
    (64, 16, "bolt", "16gb"), (64, 24, "bolt", "24gb"),
])
def test_auto_selection(monkeypatch, ram, gpu, tier, profile):
    monkeypatch.setattr(knurl_init, "ram_bytes", lambda: ram * 2**30)
    monkeypatch.setattr(sys, "platform", "linux" if gpu else "darwin")
    monkeypatch.setattr(knurl_init, "_probe", lambda *args: str(gpu * 1024))
    assert up.resolve_tier() == (tier, profile)
    assert up.resolve_tier("nano") == ("nano", "8gb-nano" if profile == "8gb-nano" else "16gb-nano")
    assert up.resolve_tier("bolt") == ("bolt", "24gb" if profile == "24gb" else "16gb")


def flags(cmd, expected):
    for flag, value in expected.items():
        assert cmd.count(flag) == 1 and cmd[cmd.index(flag) + 1] == str(value)


@pytest.fixture
def weights(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(knurl_init, "hardware_tier", lambda: "16gb-nano")
    monkeypatch.setattr(up, "verify_tier_weights", lambda *a, **kw: None)
    for tier in ("nano", "bolt"):
        directory = tmp_path / tier
        directory.mkdir()
        (directory / knurl_pull.TIERS[tier]["base_file"].lower()).touch()
        (directory / knurl_pull.TIERS["nano"]["draft_file"].upper()).touch()
    return tmp_path


@pytest.mark.parametrize("tier,disabled", [("nano", False), ("nano", True), ("bolt", False)])
def test_preview(weights, capsys, tier, disabled):
    args = ["up", "--models-dir", str(weights), "--dry-run", "--json", "--port", "9090",
            "--llama-server", sys.executable]
    if tier == "bolt":
        args += ["--tier", tier, "--draft-model", "ignored.gguf"]
    if disabled:
        args.append("--no-draft")
    assert knurl_cli_cmds.main(args) == 0
    plan = json.loads(capsys.readouterr().out)
    cmd = plan["cmd"]
    assert cmd[0] == sys.executable
    assert plan["tier"] == tier
    assert plan["port"] == 9090 < plan["backend_port"]
    assert "--jinja" in cmd and "--service-url http://127.0.0.1:9090" in plan["banner"]
    flags(cmd, {"--alias": f"knurl-{tier}", "--host": "127.0.0.1", "--port": plan["backend_port"],
                "-ctk": "q4_0", "-ctv": "q4_0", "--flash-attn": "on", "-np": 1,
                "--cache-ram": 256, "--ctx-checkpoints": 8})
    assert "--lora" not in cmd
    assert "127.0.0.1:9090/v1" in plan["banner"] and "not probed" in plan["banner"]
    if tier == "nano":
        flags(cmd, {"--ctx-size": 16384, "-b": 1024, "-ub": 256})
    else:
        flags(cmd, {"--ctx-size": 32768, "-b": 2048, "-ub": 512,
                    "--spec-ngram-simple-size-n": 12, "--spec-ngram-simple-size-m": 48})
    if disabled or tier == "bolt":
        flags(cmd, {"--spec-type": "ngram-simple"})
        assert "-md" not in cmd and "drafter OFF" in plan["banner"]
    else:
        flags(cmd, {"--spec-type": "ngram-simple,draft-simple", "--spec-draft-n-max": 4,
                    "--spec-draft-p-min": 0.75, "-ngld": 99, "-ctkd": "q4_0", "-ctvd": "q4_0",
                    "-md": weights / tier / knurl_pull.TIERS["nano"]["draft_file"].upper()})
        assert "ON (Qwen3.5-0.8B)" in plan["banner"]


def test_profiles_and_manifest(weights):
    folder = weights / "nano"
    adapter = folder / "py.gguf"
    adapter.touch()
    manifest = folder / up.router.MANIFEST
    up.router.AdapterRegistry("9b", [up.router.AdapterSpec("py", adapter, "9b")]).save(manifest)
    cmd = up.build_up_command("nano", "8gb-nano", **up.discover_tier_assets("nano", weights))
    flags(cmd, {"--ctx-size": 8192, "--cache-ram": 0, "--lora": adapter})
    assert "--lora-init-without-apply" in cmd
    cmd = up.build_up_command("bolt", "24gb", "base.gguf", draft_model="ignored.gguf")
    flags(cmd, {"--ctx-size": 32768, "-ctk": "q4_0", "--cache-ram": 256})
    assert "-md" not in cmd


@pytest.mark.parametrize("port", [0, 70000])
def test_invalid_port(port):
    with pytest.raises(ValueError, match="65535"):
        up.build_up_command("nano", "16gb-nano", "base.gguf", port=port)


def test_missing_binary(weights, capsys):
    assert up.main(["--llama-server", str(weights / "absent")]) == 1
    assert "brew install llama.cpp" in capsys.readouterr().err


def test_pull_preview_no_network(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(knurl_init, "hardware_tier", lambda: "16gb-nano")
    assert up.main(["--models-dir", str(tmp_path), "--pull", "--print-cmd"]) == 0
    output = capsys.readouterr().out
    assert all(knurl_pull.TIERS["nano"][k] in output for k in ("base_file", "draft_file"))
    assert "manifest.json" in output and "--lora" in output
    assert not list(tmp_path.iterdir())


def test_ready(monkeypatch):
    paths = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            paths.append(self.path)
            self.send_response(503 if len(paths) == 1 else 200)
            self.end_headers()
            body = {"status": "ok"} if self.path == "/health" else {"data": [{"id": "knurl-nano"}]}
            self.wfile.write(json.dumps(body).encode())

    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "")
    with HTTPServer((up.HOST, 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            assert up.wait_for_ready(server.server_port, 3) == ["knurl-nano"]
            assert paths == ["/health", "/health", "/v1/models"]
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_shutdown_during_startup(monkeypatch, sig):
    previous = signal.getsignal(sig)
    killpg = Mock()
    monkeypatch.setattr(os, "killpg", killpg)
    child = Mock(pid=12345, returncode=None)
    child.poll.return_value = None
    child.wait.side_effect = [subprocess.TimeoutExpired("llama-server", 5), 0]
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: child)

    def interrupt(port, timeout_s, check_child, api_key):
        signal.raise_signal(sig)
        check_child()

    monkeypatch.setattr(up, "wait_for_ready", interrupt)
    assert serve_fake() == 128 + sig
    assert [c.args for c in killpg.call_args_list] == [(child.pid, signal.SIGTERM), (child.pid, signal.SIGKILL)]
    assert child.wait.call_count == 2 and signal.getsignal(sig) == previous


def test_pull_only_missing_draft(weights, monkeypatch):
    folder = weights / "nano"
    spec = knurl_pull.TIERS["nano"]
    (folder / spec["draft_file"].upper()).unlink()
    manifest = folder / up.router.MANIFEST
    up.router.AdapterRegistry("9b", []).save(manifest)
    downloads = []

    def download(url, target, expected=None, *, force=False):
        downloads.append(target)
        target.touch()
        return "0" * 64, 0

    monkeypatch.setattr(knurl_pull, "_download_verified", download)
    serve = Mock(return_value=0)
    monkeypatch.setattr(up, "_serve", serve)
    assert up.main(["--models-dir", str(weights), "--pull", "--llama-server", sys.executable]) == 0
    assert downloads == [folder / spec["draft_file"]]
    flags(serve.call_args.args[0], {"-md": downloads[0]})


def test_discovery_order_and_scope(weights, monkeypatch):
    monkeypatch.setattr(up, "ROOT", weights)
    (weights / "knurl_blueprint.md").touch()
    repo = weights / "models"
    repo.mkdir()
    name = knurl_pull.TIERS["nano"]["base_file"]
    (repo / name).touch()
    local = weights / "nano" / name.lower()
    assert up.discover_tier_assets("nano", weights)["base_model"] == local
    local.unlink()
    assert up.discover_tier_assets("nano", weights)["base_model"] == repo / name
    (repo / name).rename(weights / name)
    assert up.discover_tier_assets("nano", weights)["base_model"] is None
    with pytest.raises(ValueError):
        up.discover_tier_assets("../nano", weights)


def test_wrong_alias_stops_child(monkeypatch):
    killpg = Mock()
    monkeypatch.setattr(os, "killpg", killpg)
    child = Mock(pid=12345)
    child.poll.return_value = None
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: child)
    killpg.side_effect = [None, ProcessLookupError]
    monkeypatch.setattr(up, "wait_for_ready", lambda *a, **kw: ["other"])
    with pytest.raises(RuntimeError, match="did not advertise"):
        serve_fake()
    assert [c.args for c in killpg.call_args_list] == [(child.pid, signal.SIGTERM), (child.pid, 0)]
    child.wait.assert_called_once_with(timeout=5)
    child.kill.assert_not_called()


def serve_fake():
    return up._serve(["llama-server"], 0, "knurl-nano", "ready", backend_port=8081, registry=None,
                     profile="16gb-nano", root=None, draft_enabled=False, routing="auto")


def test_checkout_lock_and_discovery(weights, monkeypatch, capsys):
    monkeypatch.setattr(up, "ROOT", weights)
    (weights / "knurl_blueprint.md").touch()
    repo = weights / "models"
    repo.mkdir()
    manifest = repo / up.router.MANIFEST
    manifest.write_text('{"base_size":"9b","adapters":[]}')
    assert up.discover_tier_assets("nano", weights)["manifest"] == manifest
    assert up.discover_tier_assets("bolt", weights)["manifest"] is None
    lock = repo / "manifest.json"
    lock.write_text('{"base_model":"model-9b.gguf"}')
    args = ["--tier", "bolt", "--dry-run", "--models-dir", str(weights)]
    assert up.main(args) == 0
    monkeypatch.setenv("KNURL_WEIGHT_MANIFEST", str(lock))
    assert up.main(args) == 1
    assert "KNURL_WEIGHT_MANIFEST locks 9b" in capsys.readouterr().err
    manifest.rename(weights / "outside")
    manifest.symlink_to(weights / "outside")
    base = weights / "nano" / knurl_pull.TIERS["nano"]["base_file"].lower()
    base.unlink()
    base.symlink_to(weights / "outside")
    assets = up.discover_tier_assets("nano", weights)
    assert assets["base_model"] is assets["manifest"] is None


def test_options(weights, capsys):
    with pytest.raises(SystemExit, match="2"):
        up.main(["--json"])
    assert "--json requires" in capsys.readouterr().err
    assert up.main(["--port", "9000", "--backend-port", "9000"]) == 1
    assert knurl_init.main(["--client", "claude"]) == 0
    assert "http://127.0.0.1:8080" in (weights / ".mcp.json").read_text()
    assert knurl_init.main(["--client", "claude", "--service-url", "http://127.0.0.1:9000"]) == 0
    assert "http://127.0.0.1:9000" in (weights / ".mcp.json").read_text()
    assert knurl_init.main(["--service-url", "http://example.com:9000"]) == 1


@contextmanager
def running(server):
    with server:
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(self.server.status)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}' if self.path == "/health" else
                             b'{"data":[{"id":"knurl-nano","meta":42}]}')

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            self.server.sent = json.loads(body)
            self.send_response(200)
            if self.server.sent.get("stream"):
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b"data: first\n\n")
                self.server.release.wait(3)
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

    with running(HTTPServer((up.HOST, 0), Handler)) as server:
        server.status = 200
        server.release = threading.Event()
        yield server


def client(server):
    return httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}", trust_env=False, timeout=2)


def test_gateway(weights, backend, monkeypatch):
    monkeypatch.setenv("HOME", str(weights / "home"))
    bits = ("zig", "jvm", "sql", "diff", "openclaw", "agent", "rattle")
    registry = up.router.AdapterRegistry("9b", [
        up.router.AdapterSpec(bit, weights / f"{bit}.gguf", "9b", default_scale=.5, baked=bit == "diff") for bit in bits])
    server = up.KnurlGatewayServer(0, backend.server_port, "nano", registry=registry, draft_enabled=True)
    server.mount(weights / "nano", "16gb-nano", allow_edits=True)
    with running(server), client(server) as c:
        assert c.get("/health").json() == dict(ok=True, tier="nano", model="knurl-nano",
            backend_port=backend.server_port, draft_enabled=True, adapters=list(registry.ids))
        # data[0] stays the automatically routed model.
        assert c.get("/v1/models").json()["data"] == [
            dict(id=name, object="model", owned_by="knurl", meta=42)
            for name in ("knurl-nano", *(f"knurl-nano:{bit}" for bit in (*registry.ids, "base")))]
        assert c.get("/v1/status?q=1").json()["loaded_bits"] == list(registry.ids)
        assert c.get("/console").status_code == 200
        assert c.post("/v1/check?q=1", json={}).status_code == 403
        root_hdr = {"X-Knurl-Root": up.knurl_serve.digest(os.fsencode((weights / "nano").resolve()))}
        assert c.post("/v1/check?q=1", headers=root_hdr, json={}).json()["reason"] == "unsafe"
        assert c.post("/v1/repair?q=1", json={}).status_code == 403
        daemon = knurl_mcp._daemon(f"http://localhost:{server.server_port}", weights / "nano", allow_edits=True)
        receipt = daemon("repair", {"path": "missing.py", "intent": "fix"})
        assert c.get("/v1/receipts/" + receipt["id"]).json()["reason"] == "unsafe"
        chat = "/v1/chat/completions"
        for prompt, extra, bit in [
            ("SEARCH/REPLACE", {"tools": [{}]}, "openclaw"), ("SEARCH/REPLACE", {}, "diff"), ("", {"tools": [{}]}, "openclaw"),
            ("read_file", {}, "base"), ("<tool_call>", {}, "agent"), ("main.zig", {}, "zig"), ("public class A", {}, "jvm"),
            ("SELECT x FROM t WHERE x = 1", {}, "sql"), ("rattle proof", {}, "rattle"), ("hello", {}, "base"),
            ("unified diff", {"lora": [{"id": 0, "scale": .3}]}, "explicit"),
        ]:
            payload = dict(messages=[dict(role="user", content=prompt)], stream=False, **extra)
            response = c.post(chat, json=payload)
            assert response.headers["X-Knurl-Bit"] == bit
            expected = extra.get("lora", registry.zero_lora_payload())
            if bit in bits:
                expected = [dict(id=registry.ids[bit], scale=1 if bit == "diff" else .5)]
                budget = {"sql": 256, "diff": 128}.get(bit, 0)
                payload.update(chat_template_kwargs={"enable_thinking": bool(budget)}, reasoning_budget_tokens=budget)
            assert response.json() == backend.sent == dict(payload, lora=expected)
        stream = dict(messages=[dict(role="system", content=[{"text": "surgical diff"}])], stream=True)
        with c.stream("POST", chat, json=stream) as response:
            assert response.headers["X-Knurl-Bit"] == "base"
            lines = response.iter_lines()
            assert next(lines) == "data: first"
            backend.release.set()
            assert "data: [DONE]" in list(lines)
        server.routing = "base"
        assert c.post(chat, json=stream).headers["X-Knurl-Bit"] == "base"
        for headers in ({"Host": "outside"}, {"Origin": "https://outside"}):
            assert c.post(chat, headers=headers, json={}).status_code == 403
        assert c.post(chat, content=b"{", headers={"Content-Type": "application/json"}).status_code == 400
        with socket.create_connection((up.HOST, server.server_port), timeout=2) as conn:
            conn.sendall(f"POST {chat} HTTP/1.1\r\nHost: localhost:{server.server_port}\r\n"
                         "Content-Type: application/json\r\nContent-Length: 8388609\r\n\r\n".encode())
            assert b" 413 " in conn.recv(256)
        backend.status = 302
        assert c.get("/health").status_code == 503
    assert not server.token_path.exists()


def test_base_only_and_restart(backend):
    port = 0
    for _ in range(2):
        with running(up.KnurlGatewayServer(port, backend.server_port, "bolt")) as server, client(server) as c:
            port = server.server_port
            assert c.get("/health").json()["model"] == "knurl-bolt"
            assert c.get("/v1/models").json()["data"][0]["id"] == "knurl-bolt"
            assert c.get("/v1/status?q=1").json()["mode"] == "base-only"
            for op in ("repair", "check"):
                assert c.post("/v1/" + op, json={}).status_code == 503
            assert c.post("/v1/chat/completions", json={"messages": []}).json() == {"messages": []}
            with pytest.raises(OSError, match=str(port)):
                up.KnurlGatewayServer(port, backend.server_port, "bolt")
            with pytest.raises(OSError, match=str(port)):
                up._backend_port(port - 1, port)
            assert up._backend_port(port - 1, None) > port
        assert up._backend_port(port - 1, port) == port


@pytest.mark.parametrize("sig", [signal.SIGHUP, signal.SIGQUIT, None])
def test_live_process_lifecycle(weights, sig):
    script = weights / "fake"
    script.write_text(f"#!{sys.executable}\n" + """
import os, sys
from pathlib import Path
key = Path(sys.argv[sys.argv.index("--api-key-file")+1])
assert key.stat().st_mode & 0o777 == 0o600
secret = key.read_text().strip()
assert len(bytes.fromhex(secret)) == 32 and secret not in sys.argv
Path("keypath").write_text(str(key))
from http.server import HTTPServer, BaseHTTPRequestHandler
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        assert self.headers["Authorization"] == "Bearer " + secret
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok","data":[{"id":"knurl-nano"}]}')
with HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port")+1])), Handler) as server:
    with open("pid", "w") as f:
        print(os.getpid(), file=f)
    server.serve_forever()
""")
    script.chmod(0o700)
    with socket.socket() as sock:
        sock.bind((up.HOST, 0))
        port = sock.getsockname()[1]
    args = [str(up.ROOT / "knurl"), "up", "--tier", "nano", "--llama-server", str(script),
            "--port", str(port), "--models-dir", str(weights),
            "--base-model", str(weights / "nano" / knurl_pull.TIERS["nano"]["base_file"].lower()),
            "--draft-model", str(weights / "nano" / knurl_pull.TIERS["nano"]["draft_file"].upper())]
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
        pid = None
        try:
            deadline = time.monotonic() + 8
            while not (weights / "pid").exists() and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(.03)
            assert proc.poll() is None
            pid = int((weights / "pid").read_text())
            assert httpx.get(f"http://127.0.0.1:{port}/health", trust_env=False, timeout=4).is_success
            assert httpx.get(f"http://127.0.0.1:{port}/v1/models?q=1", trust_env=False).is_success
            if sig:
                proc.send_signal(sig)
            else:
                os.kill(pid, signal.SIGKILL)
            _, err = proc.communicate(timeout=8)
            assert proc.returncode == (128 + sig if sig else 1), err
            assert not Path((weights / "keypath").read_text()).exists()
            if not sig:
                assert "exited after readiness" in err
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
        finally:
            if proc.poll() is None:
                proc.terminate()
            if pid:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def test_tool_fallback_and_prompt_window(weights):
    registry = up.router.AdapterRegistry("9b", [
        up.router.AdapterSpec(bit, weights / f"{bit}.gguf", "9b") for bit in ("diff", "agent", "sql")])
    messages = [dict(role="user", content=text) for text in ("unified diff", "PRAGMA table_info(t)", "ok")]
    assert up.select_chat_route({"messages": messages}, registry)[0] == "sql"
    payload = dict(messages=messages, tools=[{}])
    assert up.select_chat_route(payload, registry)[0] == "agent"
    payload["lora"] = []
    assert up.select_chat_route(payload, registry) == ("explicit", [])
    # The host's --routing base outranks every caller choice.
    assert up.select_chat_route(payload, registry, "base") == ("base", registry.zero_lora_payload())


def test_default_gateway_plan(weights, capsys):
    assert up.main(["--models-dir", str(weights), "--dry-run", "--json", "--routing", "base"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["port"] == 8080 and plan["backend_port"] > 8080 and plan["routing"] == "base"
    assert "knurl init --client claude --allow-edits\n" in plan["banner"]
    assert "--service-url" not in plan["banner"]
    assert "same repo" in plan["banner"] and "--root PATH" in plan["banner"]


@pytest.mark.parametrize("stream", [False, True])
def test_chat_timeout_is_independent_of_repairs(backend, stream):
    server = up.KnurlGatewayServer(0, backend.server_port, "nano")
    requests = []
    server.backend.client.event_hooks["request"].append(requests.append)
    backend.release.set()
    with running(server), client(server) as c:
        response = c.post("/v1/chat/completions", json={"messages": [], "stream": stream})
        assert response.is_success
        assert requests[0].extensions["timeout"] == dict(connect=10, read=None, write=60, pool=10)
        assert server.backend.client.timeout.read == 120


@pytest.mark.parametrize("prompt", [
    "Please select the best approach", "Explain the Pythagorean theorem",
    "Please select the best option from this list", "My car has a rattle, how do I check it?",
    "Explain edit_file, read_file and run_tests", "rattle " + "a" * 61 + " proof",
    "dashboard rattles", "app.javascript", "SELECT x", "rattle", "read_files",
    "SELECT " + "x" * 201 + " FROM t",
])
def test_ordinary_chat_uses_base(weights, prompt):
    registry = up.router.AdapterRegistry("9b", [
        up.router.AdapterSpec(bit, weights / f"{bit}.gguf", "9b")
        for bit in ("zig", "jvm", "sql", "rattle", "agent", "diff")])
    messages = [
        dict(role="system", content="Please select a tool. SQLite, rattle, read_file"),
        dict(role="user", content="unified diff"),
        dict(role="assistant", content="main.zig"),
        dict(role="user", content="hello"),
        dict(role="user", content=[{"text": prompt}]),
    ]
    assert up.select_chat_route({"messages": messages}, registry) == ("base", registry.zero_lora_payload())


@pytest.mark.parametrize("location", ["root", "home", "marker", "explicit"])
def test_gateway_launch_without_trusted_project(weights, backend, monkeypatch, capsys, location):
    adapter = weights / "nano/zig.gguf"
    adapter.touch()
    up.router.AdapterRegistry("9b", [up.router.AdapterSpec("zig", adapter, "9b")]).save(
        adapter.parent / up.router.MANIFEST)
    home = weights / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    if location == "marker":
        (weights / "package.json").symlink_to(adapter)
    else:
        monkeypatch.chdir(home if location == "home" else "/")
        monkeypatch.setattr(up.knurl_serve, "Engine", Mock(side_effect=AssertionError("unsafe scan")))

    child = Mock()
    child.poll.return_value = None
    spawn = Mock(return_value=child)
    monkeypatch.setattr(subprocess, "Popen", spawn)
    monkeypatch.setattr(up, "_stop_group", Mock())
    monkeypatch.setattr(up, "_backend_port", lambda *_: backend.server_port)

    def probe(server):
        assert server.engine is server.edit_token is None
        with client(server) as c:
            thread = threading.Thread(target=server.serve_forever, args=(0.02,))
            thread.start()
            try:
                assert c.get("/v1/models").is_success
                assert c.post("/v1/chat/completions", json={"messages": []}).is_success
                assert c.post("/v1/repair?q=1", json={}).status_code == 503
            finally:
                server.shutdown()
                thread.join()
        signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(up.KnurlGatewayServer, "handle_request", probe)
    with socket.socket() as sock:
        sock.bind((up.HOST, 0))
        port = sock.getsockname()[1]
    args = ["--models-dir", str(weights), "--llama-server", sys.executable, "--port", str(port)]
    if location == "explicit":
        assert up.main(args + ["--root", "/"]) == 1
        spawn.assert_not_called()
        assert "--root" in capsys.readouterr().err
    else:
        assert up.main(args) == 128 + signal.SIGTERM
        assert capsys.readouterr().err.count("Sidekick /v1/repair disabled") == 1


def test_tool_precedence_and_continuation(weights):
    def registry(*bits):
        return up.router.AdapterRegistry("9b", [
            up.router.AdapterSpec(bit, weights / f"{bit}.gguf", "9b") for bit in bits])

    full = registry("diff", "openclaw", "agent")
    system = dict(role="system", content="Reply with care")
    user = dict(role="user", content="read_file")
    payload = dict(messages=[system, user], tools=[{}])
    assert up.select_chat_route(payload, full)[0] == "openclaw"
    assert up.select_chat_route(payload, registry("diff"))[0] == "base"
    assert up.select_chat_route(dict(payload, tool_choice="none"), full)[0] == "base"
    for m in (dict(role="tool"), dict(role="assistant", tool_calls=[{}])):
        messages = [m, system, user, user]
        assert up.select_chat_route(dict(messages=messages), full)[0] == "openclaw"
        assert up.select_chat_route(dict(messages=messages, tool_choice="none"), full)[0] == "base"
        assert up.select_chat_route(dict(messages=messages + [user]), full)[0] == "base"
    old = dict(role="user", content="surgical diff")
    assert up.select_chat_route(dict(messages=[old, user]), full)[0] == "base"


def test_gateway_chunked_proxy_policy_and_auth(weights, backend):
    registry = up.router.AdapterRegistry("26b", [up.router.AdapterSpec("diff", weights / "diff.gguf", "26b")])
    server = up.KnurlGatewayServer(0, backend.server_port, "bolt", registry=registry, api_key="internal")
    sent = []
    server.backend.client.event_hooks["request"].append(sent.append)
    chat = "/v1/chat/completions?a=b"
    body = dict(messages=[dict(role="user", content="unified diff")])
    with running(server), client(server) as c:
        assert c.get("/health?q=1").is_success
        raw = json.dumps(body).encode()
        response = c.post(chat, content=iter([raw[:5], raw[5:]]), headers={"Content-Type": "application/json"})
        assert response.headers["X-Knurl-Bit"] == "diff"
        assert backend.sent["chat_template_kwargs"] == {"enable_thinking": False}
        assert backend.sent["reasoning_budget_tokens"] == 0
        for override in (dict(chat_template_kwargs={}), dict(enable_thinking=True), dict(reasoning_budget=42), dict(reasoning_budget_tokens=42)):
            assert c.post(chat, json=dict(body, **override)).is_success
            assert backend.sent == dict(body, lora=registry.route_request(role="diff").lora_payload, **override)
        for endpoint in ("/v1/responses", "/v1/embeddings", "/v1/completions"):
            assert c.post(endpoint + "?v=1", json=body, headers={"Authorization": "Bearer client"}).is_success
            assert sent[-1].url.path == endpoint and not sent[-1].url.query
            assert backend.sent == dict(body, lora=registry.zero_lora_payload())
            assert c.post(endpoint, json=dict(body, lora=[])).json() == dict(body, lora=[])
        assert all(req.headers["Authorization"] == "Bearer internal" for req in sent)


@pytest.mark.parametrize("extra,body,status", [
    ("", "800001\r\n", 413), ("", "x\r\n", 400), ("", "2\r\n{}xx", 400),
    ("Content-Length: 2\r\n", "", 403), ("Origin: https://outside\r\n", "", 403),
    ("Transfer-Encoding: chunked\r\n", "", 403), ("Transfer-Encoding: gzip\r\n", "", 403),
])
def test_invalid_chunk_framing(backend, extra, body, status):
    with running(up.KnurlGatewayServer(0, backend.server_port, "nano")) as server:
        with socket.create_connection((up.HOST, server.server_port), timeout=2) as conn:
            conn.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost:{server.server_port}\r\n"
                         f"Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n{extra}\r\n{body}".encode())
            assert f" {status} ".encode() in conn.recv(256)


@pytest.mark.parametrize("error", [BrokenPipeError, ConnectionResetError])
def test_disconnect_closes_upstream(error):
    handler = object.__new__(up.GatewayHandler)
    handler.path = "/v1/chat/completions"
    handler.read_json = Mock(return_value={"stream": error is BrokenPipeError})
    handler.send_response = handler.send_header = handler.end_headers = Mock()
    handler.wfile = Mock()
    handler.wfile.write.side_effect = error
    handler.headers = {}
    handler.server = Mock(routing="auto", tier="nano", alias="knurl-nano")
    handler.server.backend.registry = None
    closed = []

    @contextmanager
    def stream(*args, **kwargs):
        try:
            yield httpx.Response(200, content=b"data")
        finally:
            closed.append(True)

    handler.server.backend.client.stream = stream
    handler.handle_post()
    assert closed and handler.wfile.write.call_count == 1


def test_banner_modes():
    args = ("nano", 8080, "knurl-nano")
    assert "Mode: base-only" in up.format_connect_banner(*args, draft_enabled=False)
    assert "Loaded Bits: zig, diff" in up.format_connect_banner(*args, draft_enabled=False, adapters=["zig", "diff"])


def test_up_pull_missing_manifest_fails_without_base_only(weights, monkeypatch, capsys):
    def missing(url, target, expected=None, *, force=False):
        raise knurl_pull.urllib.error.HTTPError(url, 404, "missing", {}, None)

    serve = Mock(return_value=0)
    monkeypatch.setattr(knurl_pull, "_download_verified", missing)
    monkeypatch.setattr(up, "_serve", serve)
    assert up.main(["--pull", "--models-dir", str(weights), "--llama-server", sys.executable]) == 1
    assert "--base-only" in capsys.readouterr().err
    serve.assert_not_called()
    assert up.main(["--pull", "--base-only", "--models-dir", str(weights), "--llama-server", sys.executable]) == 0
    assert "Mode: base-only" in serve.call_args.args[3]


def test_preflight_busy_port_low_disk_and_old_llama_server(weights, monkeypatch, capsys):
    # 1. Busy gateway port fails BEFORE pulling
    pull_spy = Mock(side_effect=AssertionError("pull should not run on busy port"))
    monkeypatch.setattr(knurl_pull, "pull_tier", pull_spy)
    with socket.socket() as busy:
        busy.bind((up.HOST, 0))
        busy.listen()
        busy_port = busy.getsockname()[1]
        assert up.main(["--port", str(busy_port), "--pull", "--models-dir", str(weights),
                        "--llama-server", sys.executable]) == 1
        assert "already in use" in capsys.readouterr().err

    # 2. Old llama-server missing required flags fails BEFORE pulling
    old_llama = weights / "llama-server"
    old_llama.write_text(f"#!{sys.executable}\nprint('usage: llama-server --host --port')\n")
    old_llama.chmod(0o700)
    assert up.main(["--port", "0", "--pull", "--models-dir", str(weights),
                    "--llama-server", str(old_llama)]) == 1
    # Port 0 fails port check; test with a real free port:
    with socket.socket() as free:
        free.bind((up.HOST, 0))
        free_port = free.getsockname()[1]
    assert up.main(["--port", str(free_port), "--pull", "--models-dir", str(weights),
                    "--llama-server", str(old_llama)]) == 1
    err = capsys.readouterr().err
    assert "--spec-type" in err and "--lora-init-without-apply" in err
    pull_spy.assert_not_called()


def test_foreign_repo_manifest_ignored(weights, monkeypatch):
    foreign = weights / "other_ml_repo"
    (foreign / "models").mkdir(parents=True)
    (foreign / "models" / "manifest.json").write_text('{"pytorch_weights": [1, 2, 3]}')
    monkeypatch.chdir(foreign)
    assert up.main(["--dry-run", "--models-dir", str(weights)]) == 0


def test_standalone_default_opt_in_sidekick(weights, backend, monkeypatch):
    monkeypatch.setenv("HOME", str(weights / "home"))
    proj = weights / "user_project"
    proj.mkdir()
    monkeypatch.chdir(proj)
    adapter = weights / "nano" / "zig.gguf"
    adapter.touch()
    registry = up.router.AdapterRegistry("9b", [up.router.AdapterSpec("zig", adapter, "9b")])
    # Without --root and without knurl init: stays standalone (no engine mounted)
    server = up.KnurlGatewayServer(0, backend.server_port, "nano", registry=registry)
    try:
        server.mount(None, "16gb-nano")
        assert server.engine is None
    finally:
        server.server_close()
    # After read-only knurl init --client claude: mounts read-only with NO edit token
    assert knurl_init.main(["--root", str(proj), "--client", "claude"]) == 0
    server2 = up.KnurlGatewayServer(0, backend.server_port, "nano", registry=registry)
    try:
        server2.mount(None, "16gb-nano")
        assert server2.engine is not None and server2.engine.root == proj.resolve()
        assert server2.engine.allow_edits is False and server2.edit_token is None
    finally:
        server2.server_close()
    # After opt-in --allow-edits: mounts edit-capable with session edit token
    assert knurl_init.main(["--root", str(proj), "--client", "claude", "--allow-edits"]) == 0
    server3 = up.KnurlGatewayServer(0, backend.server_port, "nano", registry=registry)
    try:
        server3.mount(None, "16gb-nano")
        assert server3.engine is not None and server3.engine.allow_edits is True
        assert server3.edit_token is not None
    finally:
        server3.server_close()


def test_cached_weight_tamper_rejected(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(knurl_init, "hardware_tier", lambda: "16gb-nano")
    folder = tmp_path / "nano"
    folder.mkdir()
    (folder / knurl_pull.TIERS["nano"]["base_file"]).write_bytes(b"tampered-weights")
    (folder / knurl_pull.TIERS["nano"]["draft_file"]).write_bytes(b"tampered-draft")
    serve = Mock(side_effect=AssertionError("should not serve tampered weights"))
    monkeypatch.setattr(up, "_serve", serve)
    with socket.socket() as free:
        free.bind((up.HOST, 0))
        port = free.getsockname()[1]
    assert up.main(["--port", str(port), "--models-dir", str(tmp_path),
                    "--llama-server", sys.executable]) == 1
    assert "SHA-256 mismatch" in capsys.readouterr().err
    serve.assert_not_called()
