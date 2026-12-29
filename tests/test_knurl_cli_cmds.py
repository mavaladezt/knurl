"""Exercise the actual checkout launcher from outside the repository."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import pytest

from cli import knurl_cli_cmds as commands

KNURL = Path(__file__).resolve().parents[1] / "knurl"


def run(root, *args, **env):
    return subprocess.run([KNURL, *args], cwd=root, capture_output=True, text=True,
                          env={**os.environ, **env}, timeout=5)


def test_offline(tmp_path):
    (tmp_path / "sitecustomize.py").write_text("open('ran', 'w').close()")
    (tmp_path / "build.gradle.kts").touch()
    (tmp_path / "main.kt").touch()
    (tmp_path / "main.go").touch()
    start = time.monotonic()
    proc = run(tmp_path, "doctor", "--offline", "--json", PYTHONPATH=str(tmp_path),
               KNURL_BASE_URL="http://127.0.0.1:8080", KNURL_ALLOW_REMOTE_ENDPOINT="0")
    assert time.monotonic() - start < 5
    assert not (tmp_path / "ran").exists()
    report = json.loads(proc.stdout)
    assert report["offline"] and report["trusted_root"] and report["loopback"]
    assert report["discovery_complete"] and report["tier"] in {"8gb-nano", "12gb", "16gb-nano", "16gb", "24gb"}
    assert report["os"] and report["ram_bytes"] > 0
    assert report["packs"] == ["py", "go", "jvm"]
    assert "kotlinc" in report["toolchains"]["jvm"]
    assert "sandbox" in report and "llama_server" in report
    assert 0 < report["mcp_tokens"] <= 350
    assert proc.returncode == int(not report["ok"])


def test_invalid_root_and_remote(tmp_path):
    proc = run(tmp_path, "doctor", "--offline", "--json", "--root", "missing",
               KNURL_BASE_URL="http://example.invalid:8080")
    report = json.loads(proc.stdout)
    assert proc.returncode == 1
    assert not report["trusted_root"] and not report["loopback"] and not report["ok"]


@pytest.mark.parametrize("format", ["text", "json"])
def test_sha256(tmp_path, format):
    artifact = tmp_path / "receipt.json"
    artifact.write_bytes(b"{}")
    checksum = hashlib.sha256(b"{}").hexdigest()
    manifest = tmp_path / "inventory"
    manifest.write_text(f"{checksum}  receipt.json\n" if format == "text" else json.dumps(
        {"v": 1, "files": [{"path": "receipt.json", "sha256": checksum}]}))
    args = ("doctor", "--offline", "--json", "--manifest", str(manifest))
    assert json.loads(run(tmp_path, *args).stdout)["manifest"] == {"status": "passed", "verified": 1}
    assert commands.verify_manifest(manifest, 0)["status"] == "incomplete"
    artifact.write_bytes(b"changed")
    proc = run(tmp_path, *args)
    assert proc.returncode == 1 and json.loads(proc.stdout)["manifest"]["status"] == "failed"


@pytest.mark.parametrize("text", ["", "bad", '{"version":2}', '{"files":[]}', '{"files":{"bad":"?"}}'])
def test_bad_inventory(tmp_path, text):
    manifest = tmp_path / "inventory"
    manifest.write_text(text)
    assert commands.verify_manifest(manifest, time.monotonic()+1)["status"] == "failed"


@pytest.mark.parametrize("command", ["init", "mcp", "forge"])
def test_dispatch(tmp_path, command):
    proc = run(tmp_path, command, "--help")
    assert proc.returncode == 0 and "--root" in proc.stdout


def test_optional_toolchain_diagnostics(tmp_path, monkeypatch, capsys):
    (tmp_path / "main.go").touch()
    monkeypatch.setattr(commands.shutil, "which", lambda name, **kw: None if name == "go" else name)
    monkeypatch.setattr(commands, "_loopback", lambda: True)
    monkeypatch.setattr(commands, "hardware_tier", lambda: "16gb")
    args = ["--root", str(tmp_path)]
    assert commands.doctor(args + ["--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] and not report["failures"] and "go" in report["warnings"][0]
    monkeypatch.setattr(commands, "_loopback", lambda: False)
    assert commands.doctor(args) == 1
    text = capsys.readouterr().out
    assert "warnings" in text and "Missing optional compiler go" in text
    assert "failures" in text and "requires a loopback" in text


def test_wrapper_dependency_error(tmp_path):
    wrapper = tmp_path / "knurl"
    wrapper.write_bytes(KNURL.read_bytes())
    wrapper.chmod(0o755)
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\nexit 1\n")
    python.chmod(0o755)
    proc = subprocess.run([wrapper, "up"], text=True, capture_output=True)
    assert proc.returncode == 1
    assert proc.stderr.splitlines() == ["Run 'uv sync' or install Python 3.11+ with httpx"]


def test_installed_entry_point():
    import tomllib
    metadata = tomllib.loads((KNURL.parent / "pyproject.toml").read_text())
    assert metadata["build-system"]["build-backend"] == "setuptools.build_meta"
    assert metadata["project"]["scripts"]["knurl"] == "cli.knurl_fix:main"


def test_top_level_help_version_status_and_doctor_v2(tmp_path):
    from cli import __version__

    ver = run(tmp_path, "--version")
    assert ver.returncode == 0 and ver.stdout.strip() == f"knurl {__version__}"

    hlp = run(tmp_path, "--help")
    assert hlp.returncode == 0 and "knurl up --pull" in hlp.stdout and "verify" in hlp.stdout

    # Stopped status should never print a traceback
    st = run(tmp_path, "status", "--port", "1", "--json")
    assert st.returncode == 1 and "Traceback" not in st.stderr
    sdoc = json.loads(st.stdout)
    assert sdoc["running"] is False and sdoc["next_command"] == "knurl up --pull"

    # Doctor schema v2 fields
    doc_proc = run(tmp_path, "doctor", "--offline", "--json")
    report = json.loads(doc_proc.stdout)
    assert report["schema_version"] == 2
    assert report["version"] == __version__
    assert report["recommended_tier"] in {"nano", "bolt"}
    assert set(report["weights"]) == {"nano", "bolt"}
    assert set(report["readiness"]) == {"standalone", "sidekick"}
    assert isinstance(report["disk_free_bytes"], int) and report["disk_free_bytes"] > 0
    assert report["gateway_port_8080"] in {"free", "in_use"}
    assert report["mcp_registered"] == {"registered": False, "allow_edits": False}
    assert isinstance(report["next_command"], str) and report["next_command"]
