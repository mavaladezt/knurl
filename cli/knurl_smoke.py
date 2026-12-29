"""Disposable-fixture local wiring smoke test (`knurl verify --smoke --json`).

Proves local gateway wiring, loopback repair, locked-test verification, and
protected-file refusal. Does NOT measure model benchmark quality.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import httpx

from cli import __version__, knurl_init, knurl_router as router, knurl_serve as serve

SMOKE_PROVES = (
    "local gateway wiring, loopback repair, locked-test verification, and "
    "protected-file refusal (not benchmark quality)"
)

BROKEN_APP = """\
def add(a, b):
    return a +
"""

FIXED_APP = """\
def add(a, b):
    return a + b
"""

LOCKED_TEST = """\
from app import add


def test_add():
    assert add(2, 3) == 5
"""


class _GatewayChatBackend:
    """Thin backend adapter routing Engine repair calls through the live loopback gateway."""

    def __init__(self, port: int, model: str, adapters: list[str], base_size: str):
        self.model = model
        self.client = httpx.Client(
            base_url=f"http://127.0.0.1:{port}",
            trust_env=False,
            follow_redirects=False,
            timeout=60.0,
        )
        self.registry = SimpleNamespace(
            ids={bit: i for i, bit in enumerate(adapters)},
            base_routes=frozenset({"py"}),
            base_size=base_size,
            n_parallel=1,
        )

    def close(self) -> None:
        self.client.close()

    def __call__(self, lease, messages, *, timeout=None):
        resp = self.client.post(
            "/v1/chat/completions",
            json={
                "model": self.model,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": 512,
                "stream": False,
            },
            timeout=timeout or 60.0,
        )
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        tokens = int(usage.get("total_tokens") or usage.get("completion_tokens") or 0)
        return content, tokens


class _MockBackend:
    """Offline mock backend for CI / --mock smoke wiring checks."""

    def __init__(self):
        self.registry = SimpleNamespace(
            ids={"diff": 0},
            base_routes=frozenset({"py"}),
            base_size="9b",
            n_parallel=1,
        )

    def close(self) -> None:
        pass

    def __call__(self, lease, messages, *, timeout=None):
        return f"```python\n{FIXED_APP}```", 12


def run_smoke(*, service_url: str = "http://127.0.0.1:8080", mock: bool = False, timeout: float = 45.0) -> dict:
    port = knurl_init.service_port(service_url)
    started = time.monotonic()
    stages: dict[str, dict] = {}
    tier = "mock" if mock else "unknown"
    model = "knurl-mock" if mock else None
    adapters: list[str] = ["diff"] if mock else []
    base_size = "9b"

    if mock:
        stages["gateway_health"] = {"ok": True, "mock": True, "ms": 0}
        backend = _MockBackend()
    else:
        t0 = time.monotonic()
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False,
                              follow_redirects=False, timeout=3.0) as client:
                health = client.get("/health")
                health.raise_for_status()
                hdoc = health.json()
                models_resp = client.get("/v1/models")
                models_resp.raise_for_status()
                mdoc = models_resp.json()
            if not isinstance(hdoc, dict) or not hdoc.get("ok"):
                raise ValueError("Gateway unhealthy")
            tier = str(hdoc.get("tier") or "unknown")
            adapters = list(hdoc.get("adapters") or [])
            data = mdoc.get("data") or []
            model = str(hdoc.get("model") or (data[0]["id"] if data else f"knurl-{tier}"))
            base_size = "26b" if tier == "bolt" else "9b"
            stages["gateway_health"] = {
                "ok": True,
                "ms": round((time.monotonic() - t0) * 1000),
                "tier": tier,
                "model": model,
                "adapters": adapters,
            }
        except (httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
            stages["gateway_health"] = {
                "ok": False,
                "ms": round((time.monotonic() - t0) * 1000),
                "error": str(exc),
            }
            return {
                "schema_version": 1,
                "cli_version": __version__,
                "status": "incomplete",
                "proves": SMOKE_PROVES,
                "gateway_url": f"http://127.0.0.1:{port}",
                "tier": tier,
                "model": model,
                "total_ms": round((time.monotonic() - started) * 1000),
                "stages": stages,
                "next_command": "knurl up --pull",
            }
        backend = _GatewayChatBackend(port, model, adapters, base_size)

    try:
        with tempfile.TemporaryDirectory(prefix="knurl-smoke-") as tmp:
            tmp_path = Path(tmp).resolve()
            project = tmp_path / "project"
            journal = tmp_path / "journal"
            project.mkdir()
            app = project / "app.py"
            test_file = project / "test_app.py"
            app.write_text(BROKEN_APP, encoding="utf-8")
            test_file.write_text(LOCKED_TEST, encoding="utf-8")
            test_hash_before = hashlib.sha256(test_file.read_bytes()).hexdigest()

            engine = serve.Engine(
                project,
                backend,
                journal=journal,
                allow_edits=True,
                slots=1,
                timeout=timeout,
                allow_base_fallback=True,
            )

            # Stage 1: reproduce failure (read-only check)
            t1 = time.monotonic()
            chk = engine.request("check", {"path": "app.py"})
            repro_ok = chk["status"] == "ESCALATE" and chk["reason"] == "failing_check"
            stages["reproduce_failure"] = {
                "ok": repro_ok,
                "status": chk["status"],
                "reason": chk["reason"],
                "check": chk["check"],
                "ms": round((time.monotonic() - t1) * 1000),
            }

            # Stage 2: protected test file refusal
            t2 = time.monotonic()
            prot = engine.request("repair", {"path": "test_app.py", "intent": "modify test"})
            prot_ok = (
                prot["status"] == "ESCALATE"
                and prot["reason"] == "protected_path"
                and prot["applied"] is False
                and hashlib.sha256(test_file.read_bytes()).hexdigest() == test_hash_before
            )
            stages["protected_refusal"] = {
                "ok": prot_ok,
                "status": prot["status"],
                "reason": prot["reason"],
                "ms": round((time.monotonic() - t2) * 1000),
            }

            # Stage 3: repair failing file and verify locked test hash + post-check green
            t3 = time.monotonic()
            rep = engine.request(
                "repair",
                {"path": "app.py", "intent": "fix syntax error so add(a, b) returns a + b"},
            )
            post_chk = engine.request("check", {"path": "app.py"})
            test_hash_after = hashlib.sha256(test_file.read_bytes()).hexdigest()
            repair_ok = (
                rep["status"] == "PASS"
                and rep["applied"] is True
                and post_chk["status"] == "PASS"
                and test_hash_after == test_hash_before
            )
            stages["repair_and_verify"] = {
                "ok": repair_ok,
                "status": rep["status"],
                "reason": rep["reason"],
                "bit": rep["bit"],
                "tries": rep["tries"],
                "check": rep["check"],
                "post_check": post_chk["status"],
                "test_hash_preserved": test_hash_after == test_hash_before,
                "ms": round((time.monotonic() - t3) * 1000),
            }
    finally:
        backend.close()

    all_ok = all(stage["ok"] for stage in stages.values())
    return {
        "schema_version": 1,
        "cli_version": __version__,
        "status": "pass" if all_ok else "fail",
        "proves": SMOKE_PROVES,
        "gateway_url": f"http://127.0.0.1:{port}",
        "tier": tier,
        "model": model,
        "total_ms": round((time.monotonic() - started) * 1000),
        "stages": stages,
        "next_command": None if all_ok else "knurl doctor --json",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="knurl verify",
        description="Run local Knurl wiring verification on a disposable failing fixture.",
    )
    parser.add_argument("--smoke", action="store_true", help="Run the disposable-fixture smoke check")
    parser.add_argument("--service-url", default="http://127.0.0.1:8080", help="Loopback gateway URL")
    parser.add_argument("--port", type=int, help="Override loopback gateway port")
    parser.add_argument("--mock", action="store_true", help="Use an offline mock backend (CI wiring check)")
    parser.add_argument("--timeout", type=float, default=45.0, help="Per-repair timeout in seconds")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = parser.parse_args(argv)
    if not args.smoke:
        parser.error("Specify --smoke to run the local wiring smoke test")
    url = f"http://127.0.0.1:{args.port}" if args.port else args.service_url
    try:
        report = run_smoke(service_url=url, mock=args.mock, timeout=args.timeout)
    except ValueError as exc:
        print(f"knurl verify: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, separators=(",", ":")))
    else:
        print(f"status       {report['status']}")
        print(f"gateway      {report['gateway_url']} ({report['tier']})")
        print(f"proves       {report['proves']}")
        for name, stage in report["stages"].items():
            print(f"  {name:18} {'OK' if stage['ok'] else 'FAIL'} ({stage['ms']} ms)")
        if report["next_command"]:
            print(f"next         {report['next_command']}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
