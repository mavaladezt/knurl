"""CPU and local I/O microbenchmarks. Run from the checkout to measure its code.

To compare revisions, invoke this script with each checkout as the working
directory. Timings are medians in milliseconds per operation, without a model.
"""
from __future__ import annotations

import inspect
import json
import statistics
import subprocess
import sys
import tempfile
import timeit
from pathlib import Path
from unittest.mock import patch

import httpx

sys.path.insert(0, str(Path.cwd()))
from cli import knurl_bench as bench, knurl_fix as fix, knurl_mcp as mcp, knurl_router as router


def measure(label, count, fn):
    fn()
    samples = timeit.repeat(fn, number=count, repeat=7)
    print(f"{label:24} {1000 * statistics.median(samples) / count:.5f} ms")


def run():
    print(sys.version)
    measure("MCP startup", 1, lambda: subprocess.run(
        [sys.executable, "-c", "import cli.knurl_mcp"], check=True))
    measure("reward config", 20, fix.load_rewards_config)
    messages = [dict(role="user", content="abc" * 300)]
    measure("router budget", 10000, lambda: router.enforce_handoff_budget(messages))
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        path = root / "main.py"
        path.write_text("import lib")
        (root / "lib.py").write_text("def add(x): return x+1")
        errors = "lib.py:1:2 error\n" * 50
        assert "def add" in fix.build_sliced_repo_context(path, errors, root)
        measure("prompt slicing", 10, lambda: fix.build_sliced_repo_context(path, errors, root))
        (root / ".venv").mkdir()
        for i in range(100):
            (root / ".venv" / str(i)).write_bytes(b"x" * 4096)
        with patch.object(fix, "run_cargo_check", return_value=fix.CargoCheckResult(True, "", [])):
            measure("stage and cleanup", 3, lambda: fix.verify_candidate_in_disposable_workspace(
                root, Path("main.py"), "", run_tests=False))

    payload = {"ok": True, "attempts": [dict(diff="x" * 100, iteration=i) for i in range(10)]}
    request = dict(id=1, method="tools/call", params={"name": "knurl_fix_crate"})
    with patch.object(mcp, "_tool_fix_crate", return_value=payload):
        measure("RPC handler", 1000, lambda: mcp.handle_jsonrpc_request(request))

    token = 'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
    end = {"timings": dict(predicted_per_second=1, prompt_per_second=1, prompt_n=1, predicted_n=512)}
    stream = token * 512 + "data: " + json.dumps(end) + "\n\ndata: [DONE]\n"
    transport = httpx.MockTransport(lambda req: httpx.Response(200, text=stream))
    with httpx.Client(transport=transport) as client:
        measure("512 SSE tokens", 30, lambda: bench.measure(client, "http://localhost", "m", "p", 512, 1))

    # Count client setup + request serialization without sockets or model time.
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json={}))
    factory = httpx.Client
    with patch.object(httpx, "Client", lambda **kw: factory(transport=transport, **kw)):
        with httpx.Client(trust_env=False) as client:
            opts = {"client": client} if "client" in inspect.signature(fix._request_chat).parameters else {}
            measure("HTTP retry", 200, lambda: fix._request_chat(
                messages, model="m", base_url="http://127.0.0.1", **opts))

    if Path("cli/knurl_serve.py").exists():
        from cli.knurl_serve import EventBus, encode

        root = Path.cwd()
        slots = router.BitSlotManager()
        bus = EventBus()

        def slot():
            with slots.acquire(root, "rust"):
                pass

        def event():
            bus.emit("abc", "bit_selected", bit="rust")
            encode(bus.since(bus.sequence - 1)[0])

        for _ in range(512):
            event()
        measure("slot lease", 10000, slot)
        measure("ring and JSON", 10000, event)


if __name__ == "__main__":
    run()
