"""Tests for Bolt (26b Gemma 4), baked adapter discovery, BASE (scale=0) routing, and knurl pull."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from cli import knurl_fix as fix
from cli import knurl_profiles as profiles
from cli import knurl_pull as pull
from cli import knurl_router as router
from cli import knurl_serve as serve


@pytest.fixture(autouse=True)
def _isolate_weights(monkeypatch):
    monkeypatch.setattr(router, "configured_lock", lambda: (None, None))


def test_gemma4_26b_model_size_and_vram_preset():
    assert router.model_size("gemma-4-26B-A4B-it-UD-IQ4_XS.gguf") == "26b"
    assert router.model_size("Knurl-Diff-Gemma4-26B-A4B-lora.gguf") == "26b"
    assert router.model_size("Qwen3.5-27B-Q4_K_M.gguf") == "27b"
    preset = router.resolve_vram_preset("24gb-bolt")
    assert preset["ctx"] == 65536 and preset["kv"] == "q8_0" and preset["kv_unified"] is True
    pol = profiles.generation_policy("diff", base_size="26b")
    assert pol.reasoning_enabled is False and pol.reasoning_budget == 0


@pytest.mark.parametrize("options, expected", [
    ([], ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "12",
          "--spec-ngram-simple-size-m", "48"]),
    (["--ngram-n", "8", "--ngram-m", "32"],
     ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "8",
      "--spec-ngram-simple-size-m", "32"]),
    (["--spec-type", "ngram-mod"], ["--spec-type", "ngram-mod"]),
    (["--spec-type", "ngram-mod,ngram-simple", "--ngram-n", "1", "--ngram-m", "1024"],
     ["--spec-type", "ngram-mod,ngram-simple", "--spec-ngram-simple-size-n", "1",
      "--spec-ngram-simple-size-m", "1024"]),
    (["--spec-type", "none"], []),
    (["--no-spec"], []),
])
def test_bolt_serve_speculation(tmp_path, monkeypatch, capsys, options, expected):
    (tmp_path / "Knurl-Diff-Gemma4-26B-A4B-lora.gguf").touch()
    monkeypatch.setattr(sys, "argv", [
        "knurl", "serve-multi", "--model", "gemma-4-26B-A4B.gguf",
        "--adapters-dir", str(tmp_path), "--packs", "diff", "--vram", "24gb-bolt",
        "--print-server-cmd", *options,
    ])
    fix.main()
    cmd = capsys.readouterr().out.split()
    flags = [arg for i, flag in enumerate(cmd) if flag.startswith("--spec-")
             for arg in cmd[i:i + 2]]
    assert flags == expected
    assert "--kv-unified" in cmd
    assert cmd[cmd.index("--fit") + 1] == "on"


@pytest.fixture
def serve_adapter(tmp_path):
    return router.AdapterSpec("diff", tmp_path / "diff-14b.gguf", "14b")


@pytest.mark.parametrize("mode", [None, "", "bogus", "ngram-simple,bogus", "ngram-mod,", "none,ngram-simple"])
def test_invalid_spec_type(serve_adapter, mode):
    with pytest.raises(ValueError, match="spec_type"):
        router.build_launch_command("base-14b.gguf", [serve_adapter], spec_type=mode)


@pytest.mark.parametrize("key", ["ngram_n", "ngram_m"])
@pytest.mark.parametrize("value", [True, False, 1.0, 3.5, "8", 0, -1, 1025])
def test_invalid_ngram_size(serve_adapter, key, value):
    with pytest.raises(ValueError, match=key):
        router.build_launch_command("base-14b.gguf", [serve_adapter], **{key: value})


@pytest.mark.parametrize("key", ["ngram_n", "ngram_m"])
@pytest.mark.parametrize("off", [{"spec": False}, {"spec_type": "none"}])
def test_explicit_size_with_speculation_off(serve_adapter, key, off):
    with pytest.raises(ValueError, match=key):
        router.build_launch_command("base-14b.gguf", [serve_adapter], **off, **{key: 8})


@pytest.mark.parametrize("tier", [None, "24gb"])
def test_other_presets_keep_server_ngram_sizes(tier, tmp_path):
    adapter = router.AdapterSpec("diff", tmp_path / "diff-14b.gguf", "14b")
    cmd = router.build_launch_command("base-14b.gguf", [adapter], **router.resolve_vram_preset(tier))
    assert cmd[cmd.index("--spec-type") + 1] == "ngram-simple"
    assert not any(arg.startswith("--spec-ngram-") for arg in cmd)


@pytest.mark.parametrize("tier,expected_cache", [
    ("8gb-nano", "0"),
    ("12gb", "256"),
    ("16gb-nano", "256"),
    ("16gb", "512"),
])
def test_nano_and_low_mem_presets_pin_ngram_and_cache_ram(tier, expected_cache, tmp_path):
    adapter = router.AdapterSpec("diff", tmp_path / "diff-9b.gguf", "9b")
    cmd = router.build_launch_command("base-9b.gguf", [adapter], **router.resolve_vram_preset(tier))
    assert cmd[cmd.index("--spec-type") + 1] == "ngram-simple"
    assert cmd[cmd.index("--spec-ngram-simple-size-n") + 1] == "12"
    assert cmd[cmd.index("--spec-ngram-simple-size-m") + 1] == "48"
    assert cmd[cmd.index("--cache-ram") + 1] == expected_cache
    assert "--ctx-checkpoints" in cmd


def test_discover_baked_release_adapters(tmp_path):
    (tmp_path / "knurl-rust-v1.gguf").touch()
    (tmp_path / "knurl-diff-v1.gguf").touch()
    (tmp_path / "knurl-py-v1.gguf").touch()
    (tmp_path / "gemma-4-26B-A4B-it-UD-IQ4_XS.gguf").touch()
    reg = router.AdapterRegistry.discover(tmp_path, "26b")
    assert reg.ids == {"rust": 0, "py": 1, "diff": 2}
    assert all(a.baked for a in reg.adapters)


def test_base_route_zeroes_all_loaded_loras(tmp_path, monkeypatch):
    for name in ("Knurl-Rust-Gemma4-26B-A4B-lora.gguf", "Knurl-Diff-Gemma4-26B-A4B-lora.gguf"):
        (tmp_path / name).touch()
    reg = router.AdapterRegistry(
        "26b",
        [
            router.AdapterSpec("rust", tmp_path / "Knurl-Rust-Gemma4-26B-A4B-lora.gguf", "26b"),
            router.AdapterSpec("diff", tmp_path / "Knurl-Diff-Gemma4-26B-A4B-lora.gguf", "26b"),
        ],
        n_parallel=2,
        base_routes=("cpp", "go"),
    )
    decision = reg.route_request("main.cpp")
    assert decision.pack_name == "base"
    assert decision.adapter_id is None
    assert decision.lora_payload == [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.0}]
    assert decision.reason == "base_route"

    fallback = reg.route_request("main.py", allow_base_fallback=True)
    assert fallback.pack_name == "base" and fallback.reason == "base_fallback"
    assert fallback.lora_payload == [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.0}]

    # Manifest round-trip preserves base_routes
    mpath = tmp_path / router.MANIFEST
    reg.save(mpath)
    loaded = router.AdapterRegistry.load(mpath)
    assert loaded.base_routes == frozenset({"cpp", "go"})

    # LocalBackend explicitly sends scale=0.0 for all loaded adapters and converts tool role for 26b
    seen = []
    client_cls = httpx.Client

    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "ok"}}],
            "timings": {"cache_n": 0, "prompt_ms": 1},
            "usage": {"total_tokens": 5},
        })

    monkeypatch.setattr(httpx, "Client", lambda **kw: client_cls(transport=httpx.MockTransport(handler), **kw))
    backend = router.LocalBackend(reg)
    slots = router.BitSlotManager(2)
    try:
        with slots.acquire(tmp_path, "base", 0.0) as lease:
            backend(lease, [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "<tool_call>x</tool_call>"},
                {"role": "tool", "name": "read", "content": "file body"},
            ])
        assert seen[-1]["lora"] == [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.0}]
        assert seen[-1]["messages"][-1]["role"] == "user"
        assert "<tool_response>" in seen[-1]["messages"][-1]["content"]
    finally:
        backend.close()


def test_serve_engine_routes_base_fallback(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "mod.py").write_text("x =\n")
    backend = Mock(return_value=("```python\nx = 1\n```", 10))
    backend.registry = router.AdapterRegistry(
        "26b",
        [router.AdapterSpec("rust", tmp_path / "Knurl-Rust-Gemma4-26B-A4B-lora.gguf", "26b")],
        base_routes=("py",),
    )
    engine = serve.Engine(root, backend, journal=tmp_path / "journal", allow_edits=True)
    receipt = engine.request("repair", {"path": "mod.py", "intent": "fix syntax"})
    assert receipt["status"] == "PASS"
    assert receipt["bit"] == "base"
    assert receipt["applied"] is True
    lease = backend.call_args.args[0]
    assert lease.bit_id == "base" and lease.adapter_scale == 0.0


def test_knurl_pull_dry_run_and_local_verified_pull(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["knurl", "pull", "--tier", "bolt", "--base", "--dry-run"])
    with pytest.raises(SystemExit) as exc:
        fix.main()
    assert exc.value.code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["tier"] == "bolt" and out["base_size"] == "26b" and out["dry_run"] is True
    assert "gemma-4-26B-A4B-it-UD-IQ4_XS.gguf" in out["base_url"]

    # Verified download using a local manifest and mocked HTTP bytes
    payload = b"GGUF_FAKE_ADAPTER_BYTES"
    sha = hashlib.sha256(payload).hexdigest()
    manifest = tmp_path / "manifest_bolt_26b.json"
    manifest.write_text(json.dumps({
        "version": 1,
        "base_model": "gemma-4-26B-A4B-it-UD-IQ4_XS.gguf",
        "base_routes": ["cpp"],
        "adapters": [
            {"bit_id": "diff", "baked_adapter": "bolt_26b_release/knurl-diff-v1.gguf", "sha256": sha},
        ],
    }))

    class _Resp:
        def __init__(self, data):
            self._buf = data
            self._pos = 0
        def read(self, n=-1):
            if self._pos >= len(self._buf):
                return b""
            chunk = self._buf[self._pos:] if n < 0 else self._buf[self._pos:self._pos + n]
            self._pos += len(chunk)
            return chunk
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    monkeypatch.setattr(pull.urllib.request, "urlopen", lambda req, timeout=60: _Resp(payload))
    res = pull.pull_tier("bolt", tmp_path / "dl", manifest_override=manifest)
    assert len(res["adapters"]) == 1
    assert res["adapters"][0]["sha256"] == sha
    reg = router.AdapterRegistry.load(Path(res["knurl_adapters"]))
    assert reg.ids == {"diff": 0} and reg.base_routes == frozenset({"cpp"})


def test_bolt_26b_multifile_go_rust_default_t0():
    from cli import knurl_profiles as profiles

    for bit in ("go", "rust"):
        p26 = profiles.generation_policy(bit, mode="multifile", base_size="26b")
        assert p26.reasoning_budget == 0 and p26.reasoning_enabled is False
        p26_deep = profiles.generation_policy(bit, mode="deep", base_size="26b")
        assert p26_deep.reasoning_budget == 128 and p26_deep.reasoning_enabled is True
        p9 = profiles.generation_policy(bit, mode="multifile", base_size="9b")
        assert p9.reasoning_budget == 128 and p9.reasoning_enabled is True



@pytest.mark.parametrize("options,kv,n,p", [
    ([], "q4_0", "4", "0.75"),
    (["--draft-kv", "f16", "--draft-n-max", "8", "--draft-p-min", "0.25"], "f16", "8", "0.25"),
])
def test_serve_multi_draft(tmp_path, monkeypatch, capsys, options, kv, n, p):
    (tmp_path / "Knurl-Diff-9B-lora.gguf").touch()
    monkeypatch.setattr(sys, "argv", [
        "knurl", "serve-multi", "--model", "Qwen3.5-9B-Q4_K_M.gguf", "--vram", "8gb-nano",
        "--adapters-dir", str(tmp_path), "--packs", "diff", "--dry-run",
        "--draft-model", "Qwen3.5-0.8B-Q4_K_M.gguf", *options])
    fix.main()
    cmd = capsys.readouterr().out.split()
    assert cmd[cmd.index("--spec-type"):] == [
        "--spec-type", "ngram-simple,draft-simple", "--spec-ngram-simple-size-n", "12",
        "--spec-ngram-simple-size-m", "48", "-md", "Qwen3.5-0.8B-Q4_K_M.gguf", "-ngld", "99",
        "-ctkd", kv, "-ctvd", kv, "--spec-draft-n-max", n, "--spec-draft-p-min", p]


@pytest.mark.parametrize("options", [["--no-spec"], ["--spec-type", "none"], ["--draft-kv", "bad"],
                                     ["--draft-n-max", "33"], ["--draft-p-min", "-1"]])
def test_serve_multi_rejects_invalid_draft(tmp_path, monkeypatch, capsys, options):
    (tmp_path / "Knurl-Diff-9B-lora.gguf").touch()
    monkeypatch.setattr(sys, "argv", [
        "knurl", "serve-multi", "--model", "base-9b.gguf", "--adapters-dir", str(tmp_path),
        "--packs", "diff", "--dry-run", "--draft-model", "draft.gguf", *options])
    with pytest.raises(SystemExit) as exc:
        fix.main()
    assert exc.value.code == 2
    assert "draft" in capsys.readouterr().err.split("error:")[-1]


def test_legacy_lookup_with_draft():
    cmd = fix.build_llama_server_cmd("base", speculative_lookup=True, draft_model="draft")
    assert cmd[cmd.index("--spec-type"):] == [
        "--spec-type", "ngram-simple,draft-simple", "-md", "draft", "-ngld", "99",
        "-ctkd", "q4_0", "-ctvd", "q4_0", "--spec-draft-n-max", "4", "--spec-draft-p-min", "0.75"]
