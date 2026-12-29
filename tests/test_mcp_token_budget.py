"""Gate literal MCP wire payloads, excluding host-added JSON-RPC framing."""
import json
import os
import shutil
import subprocess
from pathlib import Path

from cli import knurl_mcp as mcp
from cli.knurl_init import CURSOR_HEADER, PLAYBOOK


def compact(value):
    return json.dumps(value, separators=(",", ":"))


def budget(label, text, ceiling):
    estimate = mcp.estimate_tokens(text)
    assert estimate <= ceiling, (label, estimate)
    tokenizer = shutil.which("llama-tokenize")
    model = Path(os.getenv("KNURL_TOKENIZER_MODEL", mcp.REPO_ROOT / "models/qwen3.5-9b-q8_0.gguf"))
    measured = None
    if tokenizer and model.is_file():
        ids = subprocess.check_output([tokenizer, "-m", str(model), "--stdin", "--ids", "--no-bos"],
                                      input=text, text=True, timeout=30)
        measured = len(json.loads(ids))
        assert 0 < measured <= ceiling, (label, measured)
    print(label, "estimate", estimate, "llama-tokenize", measured)


def test_schema_and_playbook():
    schema = {"tools": mcp.DEFAULT_TOOLS}
    # The installed instructions must name the tool and the outcomes a client can receive.
    for word in ("knurl_repair", "PASS", "UNCHANGED", "ESCALATE", "py_compile"):
        assert word in PLAYBOOK
    budget("schema", compact(schema), 350)
    budget("body", PLAYBOOK, 200)
    budget("cursor", CURSOR_HEADER + PLAYBOOK, 200)


def test_worst_case_results():
    for status, reason in (("PASS", "ok"), ("UNCHANGED", "already_green"), ("ESCALATE", "failing_check")):
        receipt = dict(v=1, status=status, id="1a" * 8, bit="reviewer", tries=0 if status == "UNCHANGED" else 2,
                       check="kotlin_compile", passed=999999999, total=999999999, applied=status == "PASS",
                       ms=999999999, reason=reason)
        params = dict(name="knurl_repair", arguments=dict(path="file.kt", intent="compile"))
        result = mcp.handle_jsonrpc_request(dict(id=1, method="tools/call", params=params),
                                            request=lambda *_: receipt, allow_edits=True)["result"]
        assert result == dict(content=[dict(type="text", text=compact(receipt))], isError=status == "ESCALATE")
        budget(status, compact(result), 150)


def test_installed_rules(tmp_path, monkeypatch):
    from cli import knurl_init

    monkeypatch.setattr(knurl_init, "hardware_tier", lambda: "16gb")
    assert knurl_init.main(["--root", str(tmp_path), "--client", "all", "--allow-edits"]) == 0
    for _, path in sorted(set(knurl_init.CLIENTS.values())):
        installed = (tmp_path / path).read_text()
        prefix = CURSOR_HEADER if path.endswith(".mdc") else ""
        assert installed == prefix + "<!-- knurl:start -->\n" + PLAYBOOK + "<!-- knurl:end -->\n"
        # The playbook budgets the literal fenced text, excluding installer markers.
        budget(path, prefix + PLAYBOOK, 200)
