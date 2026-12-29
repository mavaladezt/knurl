"""Tests for `knurl verify --smoke --json` (`cli/knurl_smoke.py`)."""
from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from cli import __version__, knurl_cli_cmds as commands, knurl_smoke as smoke


def test_smoke_mock_passes_all_stages(capsys):
    rc = commands.main(["verify", "--smoke", "--mock", "--json"])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["schema_version"] == 1
    assert report["cli_version"] == __version__
    assert report["status"] == "pass"
    assert "not benchmark quality" in report["proves"]
    assert report["next_command"] is None
    stages = report["stages"]
    assert stages["gateway_health"]["ok"] is True
    assert stages["reproduce_failure"]["ok"] is True and stages["reproduce_failure"]["reason"] == "failing_check"
    assert stages["protected_refusal"]["ok"] is True and stages["protected_refusal"]["reason"] == "protected_path"
    assert stages["repair_and_verify"]["ok"] is True
    assert stages["repair_and_verify"]["bit"] == "base"
    assert stages["repair_and_verify"]["test_hash_preserved"] is True
    assert stages["repair_and_verify"]["post_check"] == "PASS"


def test_smoke_stopped_gateway_returns_incomplete(capsys):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        unused_port = sock.getsockname()[1]
    rc = smoke.main(["--smoke", "--port", str(unused_port), "--json"])
    assert rc == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "incomplete"
    assert report["stages"]["gateway_health"]["ok"] is False
    assert report["next_command"] == "knurl up --pull"


def test_smoke_live_fake_gateway_passes(capsys):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if self.path == "/health":
                body = {"ok": True, "tier": "nano", "model": "knurl-nano", "adapters": ["diff"]}
            else:
                body = {"data": [{"id": "knurl-nano"}]}
            self.wfile.write(json.dumps(body).encode())

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            body = {
                "choices": [{"message": {"content": f"```python\n{smoke.FIXED_APP}```"}}],
                "usage": {"total_tokens": 18},
            }
            self.wfile.write(json.dumps(body).encode())

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        rc = smoke.main(["--smoke", "--port", str(server.server_port), "--json"])
        assert rc == 0
        report = json.loads(capsys.readouterr().out)
        assert report["status"] == "pass"
        assert report["tier"] == "nano" and report["model"] == "knurl-nano"
        assert report["stages"]["repair_and_verify"]["ok"] is True
    finally:
        server.shutdown()
        server.server_close()


def test_smoke_rejects_non_loopback(capsys):
    rc = smoke.main(["--smoke", "--service-url", "http://example.com:8080", "--json"])
    assert rc == 1
    assert "loopback" in capsys.readouterr().err


def test_missing_pytest_classified_as_unavailable():
    from cli.knurl_profiles import _environment_failure

    assert _environment_failure("py_unit", "/usr/bin/python3: No module named pytest") is True
    assert _environment_failure("py_unit", "FAILED test_app.py::test_add") is False
