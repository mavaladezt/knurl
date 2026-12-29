"""Exercise the real HTTP handler without requiring a listening socket."""
import io
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cli import knurl_serve as serve
from cli.knurl_profiles import Verification


@pytest.fixture
def engine(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    backend = Mock()
    backend.registry.base_size = "7b"
    backend.registry.ids = dict.fromkeys(("py", "ts", "rust", "go", "sql"))
    backend.registry.default_scale.return_value = 1.0
    return serve.Engine(root, backend, journal=tmp_path / "journal", vram="24gb", allow_edits=True)


def get(engine, path, headers="", host="localhost:8080"):
    server = SimpleNamespace(engine=engine, server_port=8080, stopped=Mock())
    server.stopped.is_set.side_effect = [False, True]
    data = f"GET {path} HTTP/1.1\r\nHost: {host}\r\n{headers}\r\n"
    output = io.BytesIO()
    conn = Mock(sendall=output.write)
    conn.makefile.return_value = io.BytesIO(data.encode())
    serve.Handler(conn, ("127.0.0.1", 1), server)
    return output.getvalue().decode().split("\r\n\r\n", 1)


@pytest.mark.parametrize("path", ["/", "/console", "/console?demo=1"])
def test_offline_console(engine, path):
    headers, body = get(engine, path)
    assert "200 OK" in headers and "text/html; charset=utf-8" in headers
    assert ("Content-Security-Policy: default-src 'self'; script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline'; connect-src 'self'") in headers
    assert "http://" not in body and "https://" not in body
    for marker in ("Simulate Sample Loop (Local Demo)", "SIMULATED PREVIEW",
                   "/v1/status", "EventSource", "/v1/events", "receipt_emitted"):
        assert marker in body


@pytest.mark.parametrize("path", ["/console", "/v1/events", "/v1/status", "/v1/receipts/0123456789abcdef"])
def test_loopback_only(engine, path):
    for host in ("evil.example", "localhost:80", "127.0.0.1:8080\r\nHost: evil.example"):
        assert "403" in get(engine, path, host=host)[0]
    for origin in ("null", "http://evil.example", "http://localhost:8181", "http://127.0.0.1:8080"):
        assert "403" in get(engine, path, f"Origin: {origin}\r\n")[0]


def test_live_lru_and_resume(engine, monkeypatch):
    def verify(root, path, *args, **kwargs):
        fixed = (root / path).read_text() == "value = 1"
        assert sum(s["in_flight"] for s in engine.status()["slots"]) == int(fixed)
        return Verification(fixed, "" if fixed else "syntax", passed=2 if fixed else 0, total=2)

    monkeypatch.setattr(serve.profiles, "verify", verify)
    engine.backend.return_value = ("value = 1", 3)
    assert engine.status()["seq"] == 0
    for ext in ("py", "ts", "rs", "go", "ts", "sql"):
        path = "module." + ext
        (engine.root / path).write_text("value =")
        receipt = engine.request("repair", {"path": path, "intent": "fix syntax"})
        assert receipt["applied"]
    state = json.loads(get(engine, "/v1/status")[1])
    assert state["base_model"] == "7B" and state["vram"] == "24gb"
    assert [s["bit_id"] for s in state["slots"]] == ["sql", "ts", "rust", "go"]
    assert not any(s["in_flight"] or s["warm"] for s in state["slots"])
    stats = state["stats"]
    assert stats["requests"] == stats["slot_assignments"] == stats["PASS"] == 6
    assert stats["swap_ms"] >= 0 and stats["wall_ms"] >= 0 and stats["egress_bytes"] == 0
    cursor = state["seq"] - 14
    headers, body = get(engine, "/v1/events",
                        f"Origin: http://localhost:8080\r\nLast-Event-ID: {cursor}\r\n")
    assert "text/event-stream" in headers
    events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]
    assert [e["seq"] for e in events] == list(range(cursor + 1, state["seq"] + 1))
    for e in events:
        assert e["timestamp_ms"] > 0 and f"id: {e['seq']}\nevent: {e['event']}\n" in body
    hit, eviction = [e for e in events if e["event"] == "slot_assigned"]
    assert hit["cache_hit"] and hit["evicted_bit"] is None
    assert eviction["slot_id"] == 0 and eviction["evicted_bit"] == "py" and not eviction["cache_hit"]
    assert events[-1]["passed"] == events[-1]["total"] == 2


def test_private_journal(engine, monkeypatch):
    (engine.root / "mod.py").write_text("bad")
    monkeypatch.setattr(serve.profiles, "verify", lambda *a, **kw: Verification(False, "PRIVATE_LOG"))
    engine.backend.return_value = ("PRIVATE_CODE", 12)
    receipt = engine.request("repair", {"path": "mod.py", "intent": "fix syntax PRIVATE_INTENT"})
    engine.request("check", {"path": "../PRIVATE_PATH"})
    headers, data = get(engine, "/v1/receipts/" + receipt["id"])
    assert "200 OK" in headers and json.loads(data) == receipt
    assert "PRIVATE_" not in data + get(engine, "/v1/events")[1]
    assert engine.status()["stats"]["tokens_offloaded"] == 24
    for key in ("../mod.py", "0" * 16, receipt["id"] + ".jsonl"):
        assert "404" in get(engine, "/v1/receipts/" + key)[0]


def test_console_command(monkeypatch, capsys):
    launch = Mock()
    monkeypatch.setattr(serve.webbrowser, "open", launch)
    serve.console_main([])
    assert capsys.readouterr().out.strip() == "http://127.0.0.1:8080/console"
    launch.assert_not_called()
    serve.console_main(["--port", "9180", "--open"])
    launch.assert_called_once_with("http://127.0.0.1:9180/console")


def test_offloading_console_chassis():
    from cli.knurl_console import HTML

    # The loopback console ships independently of the Bolt benchmark page.
    shared = HTML.split("/* Shared console chassis */", 1)[1].split("/* End shared console */", 1)[0]
    assert ".chassis" in shared
    assert "innerHTML" not in HTML
    for marker in ("knurl serve · Offloading Console", "Isolated KV slots",
                   "Architect", "Knurl Router", "Local Verifier", "Median swap"):
        assert marker in HTML
