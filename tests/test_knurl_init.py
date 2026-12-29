import json
import tomllib
from pathlib import Path

import pytest

from cli import knurl_init as init


def test_roundtrip(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(init, "hardware_tier", lambda: "16gb")
    (tmp_path / "app.py").touch()
    (tmp_path / "Cargo.toml").touch()
    original = {"CLAUDE.md": b"Keep me", "AGENTS.md": b"# Rules\r\n\r\n",
                ".codex/config.toml": b'# keep\n[mcp_servers.other]\ncommand="other"\n',
                ".mcp.json": b'{"mcpServers":{"other":{"command":"other"}}}'}
    for name, value in original.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(value)
    args = ["--root", str(tmp_path), "--client", "all", "--allow-edits"]

    def snapshot():
        return {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    before = snapshot()
    assert init.main(args + ["--dry-run"]) == 0
    assert snapshot() == before
    preview = capsys.readouterr().out
    assert "16gb" in preview and "rust, py, diff" in preview
    assert "+<!-- knurl:start -->" in preview
    assert init.main(args) == 0
    installed = snapshot()
    assert init.main(args) == 0
    assert installed == snapshot()
    for cfg, rule in init.CLIENTS.values():
        config = (tmp_path / cfg).read_text()
        servers = (tomllib.loads(config)["mcp_servers"] if cfg.endswith(".toml")
                   else json.loads(config)["mcpServers"])
        assert servers["knurl"]["args"] == [
            "mcp", "--root", str(tmp_path.resolve()), "--service-url",
            "http://127.0.0.1:8080", "--allow-edits"]
        assert Path(servers["knurl"]["command"]).is_file()
        rules = (tmp_path / rule).read_text()
        assert rules.count("<!-- knurl:start -->\n" + init.PLAYBOOK + "<!-- knurl:end -->") == 1
        if rule.endswith(".mdc"):
            assert rules.startswith(init.CURSOR_HEADER)
    for _ in range(2):
        assert init.main(args[:-1] + ["--uninstall"]) == 0
    after = snapshot()
    cfg = tmp_path / ".mcp.json"
    assert json.loads(after.pop(cfg)) == json.loads(before.pop(cfg))
    assert after == before


def test_read_only_and_single_slot(tmp_path, monkeypatch):
    monkeypatch.setattr(init, "hardware_tier", lambda: "12gb")
    args = ["--root", str(tmp_path), "--client", "claude"]
    assert init.main(args) == 0
    assert [f.name for f in tmp_path.iterdir()] == [".mcp.json"]
    assert "--allow-edits" not in (tmp_path / ".mcp.json").read_text()
    assert init.main(args + ["--allow-edits"]) == 0
    assert "LRU" not in (tmp_path / "CLAUDE.md").read_text()
    assert init.main(args) == 0
    assert not (tmp_path / "CLAUDE.md").exists()


@pytest.mark.parametrize("contents", ["{", '{"mcpServers":{"knurl":{"command":"custom"}}}'])
def test_invalid_config_preserved(tmp_path, contents):
    cfg = tmp_path / ".cursor/mcp.json"
    cfg.parent.mkdir()
    cfg.write_text(contents)
    assert init.main(["--root", str(tmp_path), "--client", "all"]) == 1
    assert not (tmp_path / ".mcp.json").exists()
    assert cfg.read_text() == contents


def test_symlink_refused(tmp_path):
    rules = tmp_path / "user.md"
    rules.write_text("keep")
    (tmp_path / "AGENTS.md").symlink_to(rules)
    assert init.main(["--root", str(tmp_path), "--client", "codex", "--allow-edits"]) == 1
    assert rules.read_text() == "keep"


def test_default_client_requires_explicit_or_detected(tmp_path, capsys):
    assert init.main(["--root", str(tmp_path)]) == 1
    assert "--client" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []
    (tmp_path / ".mcp.json").write_text("{}")
    assert init.main(["--root", str(tmp_path)]) == 0
    assert "knurl" in (tmp_path / ".mcp.json").read_text()
    assert not (tmp_path / ".cursor").exists()


def test_system_ram_tiers(monkeypatch):
    monkeypatch.setattr(init, "_probe", lambda *args: "No devices found")
    monkeypatch.setattr(init, "_amd_vram_gib", lambda: None)
    monkeypatch.setattr(init.sys, "platform", "darwin")
    for ram, tier in [(8, "8gb-nano"), (12, "12gb"), (16, "16gb-nano"), (24, "16gb"), (48, "24gb")]:
        monkeypatch.setattr(init, "ram_bytes", lambda: ram * 2**30)
        assert init.hardware_tier() == tier
    # Linux without a detected discrete GPU defaults conservatively to Nano, never Bolt
    monkeypatch.setattr(init.sys, "platform", "linux")
    for ram, tier in [(8, "8gb-nano"), (16, "16gb-nano"), (32, "16gb-nano"), (64, "16gb-nano")]:
        monkeypatch.setattr(init, "ram_bytes", lambda: ram * 2**30)
        assert init.hardware_tier() == tier
    # Linux with AMD GPU VRAM detected via DRM/rocm-smi selects the right tier
    monkeypatch.setattr(init, "ram_bytes", lambda: 64 * 2**30)
    monkeypatch.setattr(init, "_amd_vram_gib", lambda: 8.0)
    assert init.hardware_tier() == "8gb-nano"
    monkeypatch.setattr(init, "_amd_vram_gib", lambda: 16.0)
    assert init.hardware_tier() == "16gb"


def test_gpu_tiers(monkeypatch):
    monkeypatch.setattr(init.sys, "platform", "linux")
    for mib, tier in [(8192, "8gb-nano"), (10240, "8gb-nano"), (12288, "12gb"),
                      (16380, "16gb"), (24576, "24gb")]:
        monkeypatch.setattr(init, "_probe", lambda *args: str(mib))
        assert init.hardware_tier() == tier


def test_shared_rule_survives_partial_uninstall(tmp_path):
    args = ["--root", str(tmp_path), "--client"]
    assert init.main(args + ["all", "--allow-edits"]) == 0
    rules = tmp_path / "AGENTS.md"
    shared = rules.read_bytes()
    assert init.main(args + ["codex", "--uninstall"]) == 0
    assert rules.read_bytes() == shared
    assert init.main(args + ["antigravity", "--uninstall"]) == 0
    assert not rules.exists()
