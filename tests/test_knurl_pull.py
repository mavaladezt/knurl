import hashlib
import json

import pytest

from cli import knurl_cli_cmds, knurl_pull as pull


@pytest.mark.parametrize("flags", [[], ["--no-draft"]])
def test_nano_base_preview(tmp_path, flags, capsys):
    assert knurl_cli_cmds.main(["pull", "--tier", "nano", "--dest", str(tmp_path),
                                "--base", "--dry-run", *flags]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["base_url"] == plan["base_model"]["url"]
    if flags:
        assert plan["draft_model"] is None
    else:
        name = "Qwen3.5-0.8B-Q4_K_M.gguf"
        rev = pull.TIERS["nano"]["draft_revision"]
        assert plan["draft_model"]["url"].endswith(f"/unsloth/Qwen3.5-0.8B-GGUF/resolve/{rev}/{name}")
        assert plan["draft_model"]["dest"] == str(tmp_path / "nano" / name)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("tier", ["bolt"])
def test_no_drafter_for_other_tiers(tmp_path, tier):
    assert pull.pull_tier(tier, tmp_path, include_draft=True, dry_run=True)["draft_model"] is None


def test_local_download_and_explicit_draft_only(tmp_path, monkeypatch):
    spec = pull.TIERS["nano"]
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"adapters":[]}')
    monkeypatch.setenv("KNURL_HF_ENDPOINT", tmp_path.as_uri())
    for kind in ("base", "draft"):
        source = tmp_path / spec[kind + "_repo"] / "resolve/main" / spec[kind + "_file"]
        source.parent.mkdir(parents=True)
        source.write_bytes(kind.encode())
    dest = tmp_path / "output"
    assert pull.pull_tier("nano", dest, manifest_override=manifest)["draft_model"] is None
    for base in (False, True):
        result = pull.pull_tier("nano", dest, manifest_override=manifest, include_base=base,
                                include_draft=None if base else True)
        assert bool(result["base_model"]) == base
        assert result["draft_model"] == {
            "path": str(dest / "nano" / spec["draft_file"]),
            "sha256": hashlib.sha256(b"draft").hexdigest(), "size_bytes": 5,
        }


@pytest.mark.parametrize("entry", [
    {}, {"bit_id": "diff"}, {"bit_id": 3, "path": "x.gguf"},
    {"bit_id": "diff", "path": []}, {"bit_id": "diff", "baked_adapter": 3},
    {"bit_id": "diff", "path": "../x.gguf"}, {"bit_id": "diff", "path": "manifest.json"},
    {"bit_id": "diff", "path": "knurl_adapters.json"},
    {"bit_id": "diff", "path": pull.TIERS["nano"]["base_file"].upper()},
    {"bit_id": "diff", "baked_adapter": "dir/" + pull.TIERS["nano"]["draft_file"]},
])
def test_invalid_entries(tmp_path, entry):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"adapters": [dict(entry, sha256="0" * 64)]}))
    with pytest.raises(ValueError, match="bit_id|path|collision"):
        pull.pull_tier("nano", tmp_path, manifest_override=path)
    assert not (tmp_path / "nano").exists()


@pytest.mark.parametrize("kind", ["base", "draft"])
def test_reuse_and_force(tmp_path, monkeypatch, kind):
    tier = tmp_path / "nano"
    tier.mkdir()
    spec = pull.TIERS["nano"]
    for item in ("base", "draft"):
        (tier / spec[item + "_file"]).write_bytes(b"cached")
    manifest = tmp_path / "source.json"
    args = dict(include_base=True, manifest_override=manifest)
    manifest.write_text(json.dumps({kind + "_sha256": "0" * 64}))
    calls = []

    def fetch(*args, **kwargs):
        import io
        calls.append(args[0].full_url)
        return io.BytesIO(b"fresh")

    monkeypatch.setattr(pull.urllib.request, "urlopen", fetch)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pull.pull_tier("nano", tmp_path, **args)
    manifest.write_text(json.dumps({kind + "_sha256": hashlib.sha256(b"cached").hexdigest()}))
    pull.pull_tier("nano", tmp_path, **args)
    assert not calls
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pull.pull_tier("nano", tmp_path, force=True, **args)
    assert (tier / spec[kind + "_file"]).read_bytes() == b"cached"
    manifest.write_text(json.dumps({kind + "_sha256": hashlib.sha256(b"fresh").hexdigest()}))
    calls.clear()
    pull.pull_tier("nano", tmp_path, force=True, **args)
    assert len(calls) == 2
    assert (tier / spec[kind + "_file"]).read_bytes() == b"fresh"


@pytest.mark.parametrize("code", [401, 404])
def test_missing_adapter_manifest(tmp_path, monkeypatch, code, capsys):
    def fetch(url, target, expected=None, *, force=False):
        if target.suffix == ".json":
            raise pull.urllib.error.HTTPError(url, code, "unavailable", {}, None)
        return "0" * 64, 1

    monkeypatch.setattr(pull, "_download_verified", fetch)
    with pytest.raises(pull.urllib.error.HTTPError):
        pull.pull_tier("nano", tmp_path, include_base=True)
    assert pull.main(["--base", "--tier", "nano", "--dest", str(tmp_path)]) == 1
    assert "--base-only" in capsys.readouterr().err
    result = pull.pull_tier("nano", tmp_path, include_base=True, allow_missing_adapters=True)
    assert result["base_model"] and result["draft_model"] and not result["adapters"]
    assert "WARNING: Adapter manifest unavailable; serving base weights only" in capsys.readouterr().err
    assert pull.main(["--base-only", "--tier", "nano", "--dest", str(tmp_path)]) == 0


@pytest.mark.parametrize("field,override,baked", [
    ("path", {}, False), ("baked_adapter", {}, True),
    ("path", {"baked": True}, True), ("baked_adapter", {"baked": False}, False),
])
def test_adapter_scale_roundtrip(tmp_path, monkeypatch, field, override, baked):
    monkeypatch.chdir(tmp_path)
    sha = hashlib.sha256(b"adapter").hexdigest()
    manifest = tmp_path / "source.json"
    entry = {field: "zig.gguf", "bit_id": "zig", "scale": .4, "sha256": sha, **override}
    manifest.write_text(json.dumps({"adapters": [entry]}))

    def fetch(url, target, expected):
        target.write_bytes(b"adapter")
        return sha, 7

    monkeypatch.setattr(pull, "_download_verified", fetch)
    pull.pull_tier("nano", tmp_path, manifest_override=manifest)
    registry = pull.router.AdapterRegistry.load(tmp_path / "nano" / pull.router.MANIFEST)
    adapter = registry.adapters[0]
    assert adapter.default_scale == .4 and adapter.baked is baked
    assert registry.route_request(language="zig").lora_payload[0]["scale"] == (1 if baked else .4)


def test_progress_and_incomplete_download(tmp_path, monkeypatch, capsys):
    import io
    dest = tmp_path / "base.gguf"
    dest.write_bytes(b"previous")

    def fetch(*args, **kwargs):
        response = io.BytesIO(b"new")
        response.headers = {"Content-Length": length}
        return response

    monkeypatch.setattr(pull.urllib.request, "urlopen", fetch)
    length = "6"
    with pytest.raises(ValueError, match="Incomplete"):
        pull._download_verified("https://example.invalid/base", dest)
    assert dest.read_bytes() == b"previous"
    length = "3"
    pull._download_verified("https://example.invalid/base", dest)
    output = capsys.readouterr()
    assert not output.out and "50%" in output.err and "100%" in output.err
    assert not dest.with_name(dest.name + ".part").exists()


def test_part_range_resume_and_fallbacks(tmp_path, monkeypatch):
    import http.client
    import io

    dest = tmp_path / "model.gguf"
    part = tmp_path / "model.gguf.part"
    payload = b"hello world!!"
    expected_sha = hashlib.sha256(payload).hexdigest()
    seen_ranges = []

    class FakeResp(io.BytesIO):
        def __init__(self, data, status=200, headers=None):
            super().__init__(data)
            self.status = status
            self.headers = headers or {}

    class TruncatedChunkResp:
        status = 200
        headers = {}

        def __init__(self):
            self._calls = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, _n=-1):
            self._calls += 1
            if self._calls == 1:
                return payload[:4]
            raise http.client.IncompleteRead(payload[4:5], len(payload) - 5)

    mode = {"step": "partial_fail"}

    def fetch(req, timeout=60):
        seen_ranges.append(req.headers.get("Range"))
        step = mode["step"]
        if step == "partial_fail":
            return FakeResp(payload[:5], 200, {"Content-Length": str(len(payload))})
        if step == "resume_206":
            assert req.headers.get("Range") == "bytes=5-"
            return FakeResp(
                payload[5:],
                206,
                {"Content-Length": str(len(payload) - 5), "Content-Range": f"bytes 5-{len(payload)-1}/{len(payload)}"},
            )
        if step == "bad_206_then_200":
            if req.headers.get("Range"):
                # Mismatched start (6 instead of 5): must NEVER be accepted as full file.
                return FakeResp(payload[6:], 206, {"Content-Length": str(len(payload) - 6), "Content-Range": f"bytes 6-{len(payload)-1}/{len(payload)}"})
            return FakeResp(payload, 200, {"Content-Length": str(len(payload))})
        if step == "ignore_range_200":
            return FakeResp(payload, 200, {"Content-Length": str(len(payload))})
        if step == "corrupt_resume_then_200":
            if req.headers.get("Range") == "bytes=5-":
                return FakeResp(
                    payload[5:],
                    206,
                    {"Content-Length": str(len(payload) - 5), "Content-Range": f"bytes 5-{len(payload)-1}/{len(payload)}"},
                )
            return FakeResp(payload, 200, {"Content-Length": str(len(payload))})
        if step == "stale_416_then_200":
            if req.headers.get("Range"):
                raise pull.urllib.error.HTTPError(
                    req.full_url, 416, "Range Not Satisfiable",
                    {"Content-Range": f"bytes */{len(payload)}"}, None,
                )
            return FakeResp(payload, 200, {"Content-Length": str(len(payload))})
        if step == "incomplete_read":
            return TruncatedChunkResp()
        raise AssertionError(step)

    monkeypatch.setattr(pull.urllib.request, "urlopen", fetch)

    # 1. Interrupted download keeps .part on disk; next call resumes with Range + 206.
    with pytest.raises(ValueError, match="Incomplete"):
        pull._download_verified("https://example.invalid/model.gguf", dest, expected_sha)
    assert part.read_bytes() == payload[:5] and not dest.exists()
    assert seen_ranges == [None]

    seen_ranges.clear()
    mode["step"] = "resume_206"
    got_sha, got_size = pull._download_verified("https://example.invalid/model.gguf", dest, expected_sha)
    assert got_sha == expected_sha and got_size == len(payload)
    assert dest.read_bytes() == payload and not part.exists()
    assert seen_ranges == ["bytes=5-"]

    # 2. Malformed 206 is rejected and retried from byte 0 (never written as complete file).
    dest.unlink()
    part.write_bytes(payload[:5])
    seen_ranges.clear()
    mode["step"] = "bad_206_then_200"
    got_sha, got_size = pull._download_verified("https://example.invalid/model.gguf", dest, expected_sha)
    assert got_sha == expected_sha and dest.read_bytes() == payload and not part.exists()
    assert seen_ranges == ["bytes=5-", None]

    # 3. Unhashed download NEVER resumes stale .part (prevents mixed-version corruption).
    dest.unlink()
    part.write_bytes(b"OLD!!")
    seen_ranges.clear()
    mode["step"] = "ignore_range_200"
    got_sha, got_size = pull._download_verified("https://example.invalid/model.gguf", dest)
    assert got_sha == expected_sha and dest.read_bytes() == payload and not part.exists()
    assert seen_ranges == [None]

    # 4. Resumed stale prefix fails SHA-256 and auto-retries cleanly from byte 0.
    dest.unlink()
    part.write_bytes(b"WRONG")
    seen_ranges.clear()
    mode["step"] = "corrupt_resume_then_200"
    got_sha, got_size = pull._download_verified("https://example.invalid/model.gguf", dest, expected_sha)
    assert got_sha == expected_sha and dest.read_bytes() == payload and not part.exists()
    assert seen_ranges == ["bytes=5-", None]

    # 5. 416 on exact-complete .part verifies SHA-256 directly without re-downloading.
    dest.unlink()
    part.write_bytes(payload)
    seen_ranges.clear()
    mode["step"] = "stale_416_then_200"
    got_sha, got_size = pull._download_verified("https://example.invalid/model.gguf", dest, expected_sha)
    assert got_sha == expected_sha and dest.read_bytes() == payload and not part.exists()
    assert seen_ranges == [f"bytes={len(payload)}-"]

    # 6. 416 on oversized .part discards stale .part and retries once from byte 0.
    dest.unlink()
    part.write_bytes(payload + b"EXTRA")
    seen_ranges.clear()
    mode["step"] = "stale_416_then_200"
    got_sha, got_size = pull._download_verified("https://example.invalid/model.gguf", dest, expected_sha)
    assert got_sha == expected_sha and dest.read_bytes() == payload and not part.exists()
    assert seen_ranges == [f"bytes={len(payload) + 5}-", None]

    # 7. http.client.IncompleteRead translates cleanly to ValueError and preserves partial bytes.
    dest.unlink()
    seen_ranges.clear()
    mode["step"] = "incomplete_read"
    with pytest.raises(ValueError, match="Incomplete"):
        pull._download_verified("https://example.invalid/model.gguf", dest, expected_sha)
    assert part.read_bytes() == payload[:5] and not dest.exists()
    part.unlink()

    # 8. Symlink .part is refused; unhashed force=True ignores .part; SHA mismatch unlinks .part.
    part.symlink_to(tmp_path / "other")
    with pytest.raises(ValueError, match="symlink"):
        pull._download_verified("https://example.invalid/model.gguf", dest, expected_sha)
    part.unlink()
    mode["step"] = "ignore_range_200"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pull._download_verified("https://example.invalid/model.gguf", dest, "0" * 64)
    assert not part.exists()


def test_redirect_strips_hf_token(tmp_path, monkeypatch):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    seen_auth = {}
    payload = b"redirected-weights"
    expected_sha = hashlib.sha256(payload).hexdigest()

    class TargetHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            seen_auth["target"] = self.headers.get("Authorization")
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    target_srv = HTTPServer(("127.0.0.1", 0), TargetHandler)
    target_port = target_srv.server_port

    class OriginHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            seen_auth["origin"] = self.headers.get("Authorization")
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{target_port}/blob")
            self.end_headers()

    origin_srv = HTTPServer(("127.0.0.1", 0), OriginHandler)
    origin_port = origin_srv.server_port
    t1 = threading.Thread(target=origin_srv.serve_forever, daemon=True)
    t2 = threading.Thread(target=target_srv.serve_forever, daemon=True)
    t1.start()
    t2.start()
    try:
        monkeypatch.setenv("HF_TOKEN", "hf_secret_token")
        monkeypatch.setenv("KNURL_HF_ENDPOINT", f"http://127.0.0.1:{origin_port}")
        dest = tmp_path / "weights.gguf"
        sha, size = pull._download_verified(f"http://127.0.0.1:{origin_port}/file", dest, expected_sha)
        assert sha == expected_sha and size == len(payload)
        assert seen_auth["origin"] == "Bearer hf_secret_token"
        assert seen_auth["target"] is None
    finally:
        origin_srv.shutdown()
        target_srv.shutdown()
        origin_srv.server_close()
        target_srv.server_close()


def test_hardlink_part_not_truncated(tmp_path, monkeypatch):
    import io
    import os

    precious = tmp_path / "precious.bin"
    precious.write_bytes(b"precious-data")
    dest = tmp_path / "model.gguf"
    part = tmp_path / "model.gguf.part"
    os.link(precious, part)

    def fetch(req, timeout=60):
        resp = io.BytesIO(b"new-bytes")
        resp.status = 200
        resp.headers = {"Content-Length": "9"}
        return resp

    monkeypatch.setattr(pull.urllib.request, "urlopen", fetch)
    expected_sha = hashlib.sha256(b"new-bytes").hexdigest()
    # Force fresh write (append=False) against a hard-linked .part -> must refuse WITHOUT truncating.
    with pytest.raises(ValueError, match="unsafe partial file"):
        pull._open_part_nofollow(part, append=False)
    assert precious.read_bytes() == b"precious-data"
    # Unhashed download deletes .part before download, whereas direct _open_part_nofollow refuses hardlinks.
    assert expected_sha


def test_disk_space_check(tmp_path, monkeypatch):
    from collections import namedtuple

    Usage = namedtuple("Usage", ["total", "used", "free"])
    monkeypatch.setattr(pull.shutil, "disk_usage", lambda p: Usage(1000, 900, 100))
    with pytest.raises(OSError, match="Insufficient free disk space"):
        pull.check_disk_space(tmp_path / "nested", 500)


def test_pull_ignores_stale_cwd_manifest(tmp_path, monkeypatch):
    """Pulling into --dest must not crash on an unrelated stale cwd/models/manifest.json."""
    stale_dir = tmp_path / "checkout"
    (stale_dir / "models").mkdir(parents=True)
    (stale_dir / "knurl_blueprint.md").write_text("sentinel", encoding="utf-8")
    (stale_dir / "models" / "manifest.json").write_text(
        json.dumps({"base_model": "missing-9b.gguf", "files": [{"path": "missing-9b.gguf", "sha256": "0" * 64}]}),
        encoding="utf-8",
    )
    monkeypatch.chdir(stale_dir)
    monkeypatch.delenv("KNURL_WEIGHT_MANIFEST", raising=False)

    payload = b"adapter-bytes"
    sha = hashlib.sha256(payload).hexdigest()
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(
        json.dumps({"base_size": "9b", "adapters": [{"bit_id": "diff", "path": "d.gguf", "sha256": sha}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(pull, "_download_verified", lambda url, target, expected=None, force=False: (target.write_bytes(payload) and None) or (sha, len(payload)))
    res = pull.pull_tier("nano", tmp_path / "dest", manifest_override=manifest_file)
    assert res["knurl_adapters"] and (tmp_path / "dest" / "nano" / "knurl_adapters.json").is_file()
