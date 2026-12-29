import json
import subprocess
from pathlib import Path

import httpx
import pytest

from cli import knurl_bakeoff as bake
from cli.knurl_bench import parse_args
from cli.knurl_router import AdapterRegistry, AdapterSpec


def test_launcher(tmp_path):
    out = tmp_path / "receipt.json"
    cmd = Path(__file__).resolve().parents[1] / "knurl"
    proc = subprocess.run([cmd, "bench", "--bakeoff", "--dry-run", "--json-out", out],
                          capture_output=True, text=True, cwd=tmp_path, check=True)
    assert "Stock Base" in proc.stdout and "Knurl Bit" in proc.stdout
    data = json.loads(out.read_text())
    assert data["dry_run"] and len(data["tasks"]) == 5
    assert all(row["knurl"]["passed"] for row in data["tasks"])
    assert data["schema_tokens"] == 143


def test_paired_transport(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # Keep synthetic adapters independent of checkout weights.
    registry = AdapterRegistry("9b", [AdapterSpec(bit, tmp_path / (bit + ".gguf"), "9b")
                                      for bit in bake.PROMPTS])
    catalog = tmp_path / "reg.json"
    registry.save(catalog)
    out = tmp_path / "out"
    args = parse_args(["--bakeoff", "--registry", str(catalog), "--json-out", str(out),
                       "--endpoint", "http://localhost:1234"])
    calls = []
    checks = []

    def respond(req):
        assert req.url.path == "/v1/chat/completions"
        payload = json.loads(req.content)
        bit = list(bake.PROMPTS)[len(calls)//2]
        assert payload["messages"][0]["content"] == bake.PROMPTS[bit]
        assert payload["lora"] == ([{"id": registry.ids[bit], "scale": 1}] if len(calls)%2 else [])
        calls.append(payload)
        raw = bake.REFERENCE[bit] if payload["lora"] else ""
        return httpx.Response(200, json=dict(choices=[dict(message=dict(content=raw))]))

    def check(root, cmds, remaining):
        checks.append(cmds[0])
        return any(text in path.read_text() for path in root.iterdir()
                   for text in (bake.REFERENCE["rust"], bake.REFERENCE["ts"]))

    monkeypatch.setattr(bake, "offline_check", check)
    bake.run(args, httpx.MockTransport(respond))
    assert len(calls) == 10 and checks[0][0] == "rustc" and "--strict" in checks[-1]
    rows = json.loads(out.read_text())["tasks"]
    for row in rows:
        assert not row["stock"]["passed"] and row["knurl"]["passed"]
        assert row["net_frontier_tokens"] == (len(bake.REFERENCE[row["bit"]])+3)//4 - 143 - 108


@pytest.mark.parametrize("bit,raw", [
    ("reviewer", '{"A":"buggy","B":"buggy"}'), ("reviewer", '{"A":"clean","B":"clean"}'),
    ("sql", "SELECT 1,12 UNION ALL SELECT 2,0 UNION ALL SELECT 3,4"),
    ("sql", "DROP TABLE customers"), ("diff", bake.REFERENCE["diff"].replace("+ 1", "+ 2")),
    ("ts", "// @ts-nocheck"),
])
def test_reject(bit, raw):
    assert not bake.verify(bit, raw)


def test_remote_refused():
    with pytest.raises(ValueError):
        bake.run(parse_args(["--bakeoff", "--endpoint", "https://example.org", "--dry-run"]))


@pytest.mark.parametrize("status,expected", [(0, True), (1, False), (127, None)])
def test_offline_command_handling(tmp_path, monkeypatch, status, expected):
    from unittest.mock import Mock
    from cli import knurl_eval

    process = Mock(returncode=status, pid=111)
    spawn = Mock(return_value=process)
    monkeypatch.setattr(knurl_eval.subprocess, "Popen", spawn)
    monkeypatch.setattr(knurl_eval.os, "killpg", Mock())
    command = [["/bin/echo", "{out}"]]

    def run():
        return knurl_eval.offline_check(tmp_path, command, lambda: 15)

    if expected is None:
        with pytest.raises(OSError, match="unavailable"):
            run()
    else:
        assert run() is expected
    assert spawn.call_args.kwargs["env"]["GOPROXY"] == "off"
    assert spawn.call_args.kwargs["cwd"] == tmp_path
    process.wait.assert_any_call(timeout=15)


def test_invalid_completion():
    from cli.knurl_eval import complete

    def reply(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": None}}]})

    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        with pytest.raises(ValueError, match="text"):
            complete(client, "http://localhost", "local", "prompt", None, None, 512, 5)
