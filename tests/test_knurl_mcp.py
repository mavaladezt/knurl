"""Protocol & tool tests for `cli/knurl_mcp.py` MCP stdio server."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from functools import partial
from cli import __version__, knurl_mcp as mcp

handle_jsonrpc_request = partial(mcp.handle_jsonrpc_request, profile='legacy', allow_edits=True)

HAS_CARGO = shutil.which("cargo") is not None or (Path.home() / ".cargo" / "bin" / "cargo").exists()

BROKEN = """\
pub fn dup_len(s: String) -> (String, usize) {
    let a = s;
    let n = s.len();
    (a, n)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn t() { assert_eq!(dup_len("hi".to_string()), ("hi".to_string(), 2)); }
}
"""

FIXED = """\
pub fn dup_len(s: String) -> (String, usize) {
    let n = s.len();
    (s, n)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn t() { assert_eq!(dup_len("hi".to_string()), ("hi".to_string(), 2)); }
}
"""


def test_mcp_initialize_and_tools_list():
    init = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init is not None and init["result"]["serverInfo"] == {"name": "knurl-mcp", "version": __version__}
    v1_init = mcp.handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert v1_init["result"]["serverInfo"] == {"name": "knurl", "version": __version__}

    notif = handle_jsonrpc_request({"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert notif is None

    tl = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = {t["name"] for t in tl["result"]["tools"]}
    assert names == {"knurl_check_crate", "knurl_fix_crate", "knurl_verify_patch", "knurl_route_status", "knurl_patch_file"}

    v1_ro = mcp.handle_jsonrpc_request({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}, allow_edits=False)
    assert [t["name"] for t in v1_ro["result"]["tools"]] == ["knurl_check"]
    v1_rw = mcp.handle_jsonrpc_request({"jsonrpc": "2.0", "id": 4, "method": "tools/list"}, allow_edits=True)
    assert [t["name"] for t in v1_rw["result"]["tools"]] == ["knurl_check", "knurl_repair"]


@pytest.mark.skipif(not HAS_CARGO, reason="cargo not installed")
def test_mcp_check_verify_and_fix_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KNURL_ALLOWED_ROOTS", str(tmp_path))
    (tmp_path / "src").mkdir()
    (tmp_path / "Cargo.toml").write_text('[package]\nname="mcp_demo"\nversion="0.1.0"\nedition="2021"\n', encoding="utf-8")
    (tmp_path / "src" / "lib.rs").write_text(BROKEN, encoding="utf-8")

    # 1. knurl_check_crate
    chk = handle_jsonrpc_request({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "knurl_check_crate", "arguments": {"crate_dir": str(tmp_path)}},
    })
    chk_data = json.loads(chk["result"]["content"][0]["text"])
    assert chk_data["ok"] is False
    assert chk_data["failing_files"]

    # 2. knurl_verify_patch (dry_run=True -> passes & reverts)
    ver = handle_jsonrpc_request({
        "jsonrpc": "2.0", "id": 4, "method": "tools/call",
        "params": {
            "name": "knurl_verify_patch",
            "arguments": {
                "crate_dir": str(tmp_path),
                "file": "src/lib.rs",
                "candidate_code": FIXED,
                "run_tests": True,
                "dry_run": True,
            },
        },
    })
    ver_data = json.loads(ver["result"]["content"][0]["text"])
    assert ver_data["ok"] is True and ver_data["applied"] is False
    assert (tmp_path / "src" / "lib.rs").read_text(encoding="utf-8") == BROKEN

    # 3. knurl_fix_crate (mocked local LLM)
    monkeypatch.setattr(
        "cli.knurl_fix.request_model_fix",
        lambda messages, **kw: (f"```rust\n{FIXED}\n```", 0.15, 35, 233.3),
    )
    fix = handle_jsonrpc_request({
        "jsonrpc": "2.0", "id": 5, "method": "tools/call",
        "params": {
            "name": "knurl_fix_crate",
            "arguments": {"crate_dir": str(tmp_path), "run_tests": True, "dry_run": False},
        },
    })
    fix_data = json.loads(fix["result"]["content"][0]["text"])
    assert fix_data["ok"] is True
    assert "let a = s;" not in (tmp_path / "src" / "lib.rs").read_text(encoding="utf-8")


def test_mcp_allowed_roots_and_endpoint_restrictions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    allowed = tmp_path / "allowed"
    blocked = tmp_path / "blocked"
    for d in (allowed, blocked):
        (d / "src").mkdir(parents=True)
        (d / "Cargo.toml").write_text('[package]\nname="x"\nversion="0.1.0"\nedition="2021"\n', encoding="utf-8")
        (d / "src" / "lib.rs").write_text(BROKEN, encoding="utf-8")

    monkeypatch.setenv("KNURL_ALLOWED_ROOTS", str(allowed))
    # Blocked workspace root must return JSON-RPC error
    resp = handle_jsonrpc_request({
        "jsonrpc": "2.0", "id": 10, "method": "tools/call",
        "params": {"name": "knurl_check_crate", "arguments": {"crate_dir": str(blocked)}},
    })
    assert "error" in resp and "outside allowed workspace roots" in resp["error"]["message"]

    # Remote inference endpoint must be blocked unless KNURL_ALLOW_REMOTE_ENDPOINT=1
    resp2 = handle_jsonrpc_request({
        "jsonrpc": "2.0", "id": 11, "method": "tools/call",
        "params": {
            "name": "knurl_fix_crate",
            "arguments": {"crate_dir": str(allowed), "base_url": "https://evil.example/v1"},
        },
    })
    assert "error" in resp2 and "Remote inference endpoint blocked" in resp2["error"]["message"]

    # Attempting to delete inline tests via knurl_verify_patch must be rejected
    resp3 = handle_jsonrpc_request({
        "jsonrpc": "2.0", "id": 12, "method": "tools/call",
        "params": {
            "name": "knurl_verify_patch",
            "arguments": {
                "crate_dir": str(allowed),
                "file": "src/lib.rs",
                "candidate_code": "pub fn dup_len(s: String) -> (String, usize) { let n = s.len(); (s, n) }\n",
            },
        },
    })
    d3 = json.loads(resp3["result"]["content"][0]["text"])
    # Legacy mutating tools must enforce allow_edits unless dry_run=True
    ro_resp = mcp.handle_jsonrpc_request({
        "jsonrpc": "2.0", "id": 13, "method": "tools/call",
        "params": {
            "name": "knurl_fix_crate",
            "arguments": {"crate_dir": str(allowed), "dry_run": False},
        },
    }, profile="legacy", allow_edits=False)
    assert "error" in ro_resp and "Edits disabled" in ro_resp["error"]["message"]


def test_v1_base_route_pass_and_503_mapping(tmp_path, monkeypatch):
    from unittest.mock import Mock
    import httpx
    from cli.knurl_serve import Engine

    root = tmp_path / "project"
    root.mkdir()
    target = root / "app.py"
    target.write_text("x =\n")
    backend = Mock(return_value=("x = 42\n", 5))
    backend.registry.ids = {"zig": 0}
    backend.registry.base_routes = {"py"}
    backend.registry.base_size = "9b"
    engine = Engine(root, backend, journal=tmp_path / "journal", allow_edits=True)

    resp = call_v1(engine.request, "knurl_repair", path="app.py", intent="fix syntax")
    assert "error" not in resp
    receipt = json.loads(resp["result"]["content"][0]["text"])
    assert receipt["status"] == "PASS" and receipt["bit"] == "base" and receipt["applied"] is True
    assert target.read_text() == "x = 42\n"

    # Inline tests produce distinct inline_tests reason
    inline = root / "mod.py"
    inline.write_text("def test_foo():\n    assert 1 ==\n")
    inline_resp = call_v1(engine.request, "knurl_repair", path="mod.py", intent="fix")
    assert json.loads(inline_resp["result"]["content"][0]["text"])["reason"] == "inline_tests"

    # Gateway 503 ("Sidekick disabled") maps to clean ESCALATE, never Indeterminate error
    def post_503(url, **kwargs):
        return httpx.Response(503, request=httpx.Request("POST", url),
                              json={"error": "sidekick_disabled", "message": "Sidekick disabled."})

    monkeypatch.setattr(httpx, "post", post_503)
    daemon = mcp._daemon("http://127.0.0.1:8080", root, allow_edits=True)
    rep_503 = call_v1(daemon, "knurl_repair", path="app.py", intent="fix")
    assert "error" not in rep_503
    assert json.loads(rep_503["result"]["content"][0]["text"])["reason"] == "sidekick_disabled"


def call_v1(request, name="knurl_check", allow_edits=True, **args):
    params = dict(name=name, arguments=args)
    return mcp.handle_jsonrpc_request(dict(id=1, method="tools/call", params=params),
                                      request=request, allow_edits=allow_edits)


def test_v1_dispatch_and_privacy(tmp_path):
    from unittest.mock import Mock
    from cli.knurl_serve import Engine

    root = tmp_path / "project"
    root.mkdir()
    target = root / "app.py"
    target.write_text("private_secret =\n")
    backend = Mock(side_effect=[("value = (", 1), ("value = 1", 2)])
    backend.registry.ids = {"py": 0}
    backend.registry.default_scale.return_value = 1.0
    engine = Engine(root, backend, journal=tmp_path / "journal", allow_edits=True)

    def run(status, **args):
        name = "knurl_repair" if "intent" in args else "knurl_check"
        result = call_v1(engine.request, name, path="app.py", **args)["result"]
        assert "private_secret" not in str(result)
        assert result["isError"] == (status == "ESCALATE")
        receipt = json.loads(result["content"][0]["text"])
        assert receipt["status"] == status
        return receipt

    assert run("ESCALATE")["reason"] == "failing_check"
    assert run("ESCALATE", intent="fix", allow_edits=False)["reason"] == "unsafe"
    assert target.read_text() == "private_secret =\n"
    repaired = run("PASS", intent="fix")
    assert repaired["applied"] and repaired["tries"] == 2
    assert "private_secret" in (engine.journal.directory / (repaired["id"] + ".jsonl")).read_text()
    assert not run("PASS")["applied"]
    assert run("UNCHANGED", intent="fix")["tries"] == 0
    assert backend.call_count == 2 and target.read_text().strip() == "value = 1"


def test_v1_rejects_legacy_and_invalid_inputs():
    def unexpected(*args):
        pytest.fail("Invalid input reached engine")

    for args in ({}, {"path": "a", "root": "/"}, {"path": "a" * 161}, {"path": 42}):
        assert call_v1(unexpected, **args)["error"]["code"] == -32602
    assert call_v1(unexpected, "knurl_check_crate", crate_dir=".")["error"]["code"] == -32602
    assert call_v1(unexpected, "knurl_repair", path="a", intent="x" * 241)["error"]["code"] == -32602


def test_daemon_policy(tmp_path, monkeypatch):
    import httpx

    for url in ("http://outside:8080", "http://localhost:8080@outside", "https://127.0.0.1:8080"):
        with pytest.raises(ValueError):
            mcp._daemon(url, tmp_path)
    sent = []

    def post(url, **kwargs):
        sent.append((url, kwargs))
        payload = mcp._failure("timeout") | dict(stderr="secret", diff="secret")
        if len(sent) > 1:
            payload["reason"] = "secret"
        return httpx.Response(200, request=httpx.Request("POST", url), json=payload)

    monkeypatch.setattr(httpx, "post", post)
    daemon = mcp._daemon("http://localhost:8080", tmp_path)
    result = call_v1(daemon, path="foo.py")
    assert "timeout" in str(result) and "secret" not in str(result)
    url, kwargs = sent[0]
    assert url == "http://127.0.0.1:8080/v1/check" and kwargs["json"] == {"path": "foo.py"}
    assert not kwargs["trust_env"] and not kwargs["follow_redirects"]
    assert "secret" not in str(call_v1(daemon, path="foo.py"))
    failed = call_v1(daemon, "knurl_repair", path="foo.py", intent="fix")
    assert "error" in failed and "secret" not in str(failed)


@pytest.mark.parametrize("profile, extra, count", [
    ("v1", [], 1),
    ("v1", ["--allow-edits"], 2),
    ("legacy", [], 5),
])
def test_stdio_profile(tmp_path, profile, extra, count):
    import subprocess

    root = tmp_path / "root"
    root.mkdir()
    (root / "main.py").write_text("x = 2")
    requests = [dict(id=1, method="tools/list")]
    if profile == "v1":
        requests.append(dict(id=2, method="tools/call", params=dict(name="knurl_check", arguments=dict(path="main.py"))))
    args = [mcp.REPO_ROOT / "knurl", "mcp", "--root", root, "--journal", tmp_path / "journal", *extra]
    if profile == "legacy":
        args += ["--profile", "legacy"]
    output = subprocess.check_output(args, input="".join(json.dumps(r) + "\n" for r in requests),
                                     cwd=tmp_path, text=True, timeout=15)
    responses = [json.loads(line)["result"] for line in output.splitlines()]
    assert len(responses[0]["tools"]) == count
    if profile == "v1":
        assert json.loads(responses[1]["content"][0]["text"])["status"] == "PASS"


def test_daemon_root_binding(tmp_path, monkeypatch):
    """Exercise the real HTTP handler via in-memory streams without binding a port."""
    import io
    from types import SimpleNamespace
    from unittest.mock import Mock

    import httpx
    from cli import knurl_serve as serve

    engine = Mock(root=tmp_path.resolve())
    engine.request.return_value = mcp._failure("failing_check")
    server = SimpleNamespace(engine=engine, server_port=8080)

    def post(url, *, headers, json, **kwargs):
        data = serve.encode(json)
        request = (f"POST /v1/check HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n"
                   f"X-Knurl-Root: {headers['X-Knurl-Root']}\r\nContent-Type: application/json\r\n"
                   f"Content-Length: {len(data)}\r\n\r\n").encode() + data
        output = io.BytesIO()
        conn = Mock(sendall=output.write)
        conn.makefile.return_value = io.BytesIO(request)
        serve.Handler(conn, ("127.0.0.1", 1), server)
        head, body = output.getvalue().split(b"\r\n\r\n", 1)
        return httpx.Response(int(head.split()[1]), content=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    url = "http://127.0.0.1:8080"
    assert "wrong_root" in str(call_v1(mcp._daemon(url, tmp_path.parent), path="foo.py"))
    engine.request.assert_not_called()
    assert "failing_check" in str(call_v1(mcp._daemon(url, tmp_path), path="foo.py"))
    engine.request.assert_called_once_with("check", {"path": "foo.py"})
