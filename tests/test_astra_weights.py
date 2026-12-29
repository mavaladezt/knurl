import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from cli import knurl_router as router, knurl_weights
from cli.knurl_profiles import generation_policy
from cli.knurl_weights import verify_lock
from scripts.freeze_manifest import main


@pytest.fixture
def release(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(knurl_weights, "KNURL_ROOT", tmp_path)
    (tmp_path / "knurl_blueprint.md").touch()
    for name in ("base-9b", "source", "baked"):
        Path(name + ".gguf").write_text(name)
    entry = dict(bit_id="py", source_adapter="source.gguf", baked_adapter="baked.gguf",
                 scale=0.8, checkpoint=12, training_revision="abc", clean_room_verified=False)
    Path("entries.json").write_text(json.dumps([entry]))
    args = ["--build", "--base", "base-9b.gguf", "--entries", "entries.json"]
    main(args + ["--sync-registry", router.MANIFEST])
    return args


def test_freeze_sync_and_cache(release, monkeypatch):
    main(["--verify"])
    doc = verify_lock("models/manifest.json")
    row = doc["adapters"][0]
    assert row["size_bytes"] == 5 and not row["clean_room_verified"]
    assert row["sha256"] == hashlib.sha256(b"baked").hexdigest()
    with pytest.raises(SystemExit):
        main(release)
    registry = router.AdapterRegistry.load()
    assert registry.manifest()["adapters"][0]["sha256"] == row["sha256"]
    spy = Mock(wraps=hashlib.file_digest)
    monkeypatch.setattr(hashlib, "file_digest", spy)
    registry.route_request("x.py")
    registry.route_request("x.py")
    spy.assert_not_called()
    Path("baked.gguf").write_text("other")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        registry.route_request("x.py")
    assert spy.call_count == 1


@pytest.mark.parametrize("file", ["source", "baked", "base-9b"])
def test_weight_tamper(release, file):
    path = Path(file + ".gguf")
    path.write_text("bad")
    with pytest.raises(ValueError, match="SHA-256"):
        router.AdapterRegistry.load()
    path.unlink()
    with pytest.raises(SystemExit):
        main(["--verify"])


def test_lock_without_registry_digest_and_strict(release, monkeypatch):
    spec = router.AdapterSpec("py", Path("baked.gguf"), "9b")
    reg = router.AdapterRegistry("9b", [spec])
    assert reg.adapters[0].sha256
    with pytest.raises(ValueError, match="Base model"):
        router.build_multi_lora_serve_cmd("other-9b.gguf", [spec])
    Path("models/manifest.json").rename("release.json")
    assert router.AdapterRegistry("9b", [spec]).adapters[0].sha256 is None
    monkeypatch.setenv("KNURL_STRICT_WEIGHTS", "1")
    with pytest.raises(ValueError, match="Missing SHA"):
        router.AdapterRegistry("9b", [spec])
    monkeypatch.setenv("KNURL_WEIGHT_MANIFEST", "release.json")
    with pytest.raises(ValueError):
        router.AdapterRegistry("9b", [spec])


def test_registry_only_and_backend(release):
    Path("models/manifest.json").unlink()
    reg = router.AdapterRegistry.load()
    backend = router.LocalBackend(reg)
    calls = []

    def reply(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    backend.close()
    with httpx.Client(transport=httpx.MockTransport(reply), base_url="http://localhost") as client:
        backend.client = client
        with router.BitSlotManager(1).acquire(".", "py") as lease:
            backend(lease, [{"role": "user", "content": "fix"}])
            lease.full_file_chars = 9000
            backend(lease, [{"role": "assistant", "content": "old"}])
            Path("baked.gguf").write_text("bad")
            with pytest.raises(ValueError, match="SHA-256"):
                backend(lease, [])
    assert [(c["max_tokens"], c["temperature"]) for c in calls] == [(2048, 0), (4096, .2)]
    with pytest.raises(ValueError, match="SHA-256"):
        router.AdapterRegistry.load()


@pytest.mark.parametrize("bits,limit", [
    ("rust go cpp jvm", 3072), ("ts py zig rattle diff", 2048), ("testgen", 1536),
    ("sql", 1024), ("reviewer", 768), ("agent", 512),
])
def test_generation(bits, limit):
    for bit in bits.split():
        policy = generation_policy(bit)
        assert policy.max_tokens == limit and policy.turn1_temperature == 0
        assert policy.turn2_temperature == (0 if bit in ("sql", "reviewer") else .2)
        assert ("syntax_only" == policy.verification_strength) == (bit in ("sql", "cpp", "zig"))
        assert policy.max_actions == (8 if bit == "agent" else 2)
        assert "reasoning_heavy" in policy.stock_fallback_classes
    assert generation_policy("diff", check="py_compile").verification_strength == "syntax_only"
    assert generation_policy("py", check="py_unit").verification_strength == "executable"
    # Verify per-Bit selective reasoning policies & explicit profile overrides
    assert generation_policy("diff").reasoning_enabled is True
    assert generation_policy("diff").reasoning_budget == 128
    assert generation_policy("diff", mode="deep").reasoning_budget == 256
    assert generation_policy("diff", mode="fast").reasoning_enabled is False
    assert generation_policy("sql").reasoning_budget == 256
    assert generation_policy("testgen").reasoning_budget == 128
    assert generation_policy("reviewer").reasoning_enabled is False
    assert generation_policy("agent").reasoning_enabled is False
    assert generation_policy("py").reasoning_enabled is False
    assert generation_policy("py", mode="algorithmic").reasoning_budget == 256
    assert generation_policy("go", mode="multifile").reasoning_budget == 128
    assert generation_policy("rust", mode="multifile").reasoning_budget == 128


def test_reasoning_budget_tokens_and_mode_propagation(release, tmp_path):
    reg = router.AdapterRegistry.load()
    calls = []

    def handler(req):
        body = json.loads(req.content)
        calls.append(body)
        return httpx.Response(200, json=dict(
            id_slot=body["id_slot"],
            choices=[dict(message=dict(content="ok"))],
            usage=dict(total_tokens=5),
            timings=dict(cache_n=0, prompt_ms=1, prompt_n=2, predicted_n=3),
        ))

    backend = router.LocalBackend(reg)
    backend.client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1:8081")
    slots = router.BitSlotManager(2)
    with slots.acquire(tmp_path, "py", 1.0, mode="algorithmic") as lease:
        backend(lease, [dict(role="user", content="solve")])
    with slots.acquire(tmp_path, "py", 1.0, mode="default") as lease:
        backend(lease, [dict(role="user", content="fix")])
    assert calls[0]["chat_template_kwargs"] == {"enable_thinking": True}
    assert calls[0]["reasoning_budget_tokens"] == 256
    assert "reasoning_budget" not in calls[0]
    assert calls[0]["max_tokens"] == 2048 + 256
    assert calls[1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_budget_tokens" not in calls[1]
    assert calls[1]["max_tokens"] == 2048


@pytest.mark.parametrize("field", ["scale", "clean_room_verified", "checkpoint", "training_revision"])
def test_invalid_entry(tmp_path, monkeypatch, field):
    monkeypatch.chdir(tmp_path)
    Path("9b.gguf").touch()
    row = dict(bit_id="go", scale=.5, clean_room_verified=True, checkpoint=4, training_revision="a",
               source_adapter="9b.gguf", baked_adapter="9b.gguf")
    row[field] = None
    Path("entries.json").write_text(json.dumps([row]))
    with pytest.raises(SystemExit):
        main(["--build", "--base", "9b.gguf", "--entries", "entries.json"])
    assert not Path("models/manifest.json").exists()


def test_sync_update(release):
    path = Path(router.MANIFEST)
    data = json.loads(path.read_text())
    data["n_parallel"] = 4
    del data["adapters"][0]["sha256"]
    path.write_text(json.dumps(data))
    main(["--sync-registry", str(path)])
    reg = router.AdapterRegistry.load(path)
    assert reg.n_parallel == 4 and reg.adapters[0].sha256
    data["adapters"][0]["pack_name"] = "go"
    path.write_text(json.dumps(data))
    with pytest.raises(SystemExit):
        main(["--sync-registry", str(path)])
    assert json.loads(path.read_text()) == data


def test_metadata_mismatch(release):
    path = Path("models/manifest.json")
    doc = json.loads(path.read_text())
    doc["adapters"][0]["size_bytes"] += 1
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="metadata"):
        verify_lock(path)
    path.write_text("{}")
    with pytest.raises(ValueError, match="Invalid weight manifest"):
        verify_lock(path)
