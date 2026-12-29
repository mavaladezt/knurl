"""Launch, routing and verified repair contracts, with no model server required."""
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from cli import knurl_fix as fix
from cli import knurl_mcp as mcp
from cli import knurl_router as router

BASE_URL = "http://localhost:8080/v1"


@pytest.fixture(autouse=True)
def _isolate_synthetic_weights(monkeypatch):
    monkeypatch.setattr(router, "configured_lock", lambda: (None, None))


@pytest.fixture
def registry(tmp_path, monkeypatch):
    for name in ("diff-14B-lora", "rust-14B-lora", "python-14b-lora-fp16",
                 "go-7B-lora", "ts-14b-lora-q4_0", "cpp-14B-f16"):
        (tmp_path / f"Knurl-{name}.gguf").touch()
    reg = router.AdapterRegistry.discover(tmp_path, "14b")
    manifest = tmp_path / router.MANIFEST
    reg.save(manifest)
    monkeypatch.setenv("KNURL_ADAPTER_MANIFEST", str(manifest))
    monkeypatch.setattr(mcp, "_ALLOWED_ROOTS", [tmp_path.resolve()])
    return reg


@pytest.mark.parametrize("size,other", [("7b", "14b"), ("9b", "24b"), ("14b", "7b"), ("24b", "27b")])
def test_size_checks(tmp_path, size, other):
    path = tmp_path / f"rust-{size}-lora.gguf"
    path.touch()
    spec = router.AdapterSpec("rust", path, size)
    with pytest.raises(ValueError):
        router.AdapterSpec("rust", path, other)
    with pytest.raises(ValueError):
        router.AdapterRegistry(other, [spec])
    with pytest.raises(ValueError):
        router.build_multi_lora_serve_cmd(f"model-{other}.gguf", [spec])
    with pytest.raises(ValueError):
        router.AdapterRegistry.discover(tmp_path, other, ["rust"])
    with pytest.raises(ValueError):
        router.build_multi_lora_serve_cmd("unknown.gguf", [spec])


def test_vram_presets_and_reasoning_off(tmp_path, monkeypatch, capsys):
    adapter = tmp_path / "Knurl-rust-9b-lora.gguf"
    adapter.touch()
    (tmp_path / "Cargo.toml").touch()
    monkeypatch.setattr(sys, "argv", [
        "knurl", "serve-multi", "--model", "qwen3.5-9b-q8_0.gguf",
        "--adapters-dir", str(tmp_path), "--project-dir", str(tmp_path),
        "--packs", "rust", "--vram", "24gb", "--ctx", "49152",
        "--reasoning-off", "--print-server-cmd",
    ])
    fix.main()
    out = capsys.readouterr().out
    assert "--ctx-size 49152" in out
    assert "--cache-type-k q8_0" in out
    assert "-np 2" in out
    assert "--reasoning off" in out
    assert router.resolve_vram_preset("12gb")["ctx"] == 16384
    assert router.resolve_vram_preset("16gb")["ubatch"] == 512
    with pytest.raises(ValueError):
        router.resolve_vram_preset("8gb")


def test_manifest_round_trip_and_tampering(tmp_path, registry):
    path = tmp_path / router.MANIFEST
    assert router.AdapterRegistry.load(path).manifest() == registry.manifest()
    assert router.AdapterRegistry.discover(tmp_path, "7b").ids == {"go": 0}
    with pytest.raises(ValueError):
        router.AdapterRegistry.load(path, "7b")
    for key, value in [("path", "rust-7b-lora.gguf"), ("id", 9)]:
        data = registry.manifest()
        data["adapters"][0][key] = value
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            router.AdapterRegistry.load(path)


def test_launch_order(registry):
    assert registry.ids == {"rust": 0, "py": 1, "diff": 2}
    cmd = router.build_multi_lora_serve_cmd("base-14b.gguf", reversed(registry.adapters))
    assert "--lora-init-without-apply" in cmd
    paths = cmd[cmd.index("--lora") + 1].split(",")
    for spec in registry.adapters:
        assert paths[registry.ids[spec.pack_name]] == str(spec.path)
    for flag, value in [("--flash-attn", "on"), ("--cache-type-k", "q4_0"),
                        ("--cache-type-v", "q4_0"), ("--spec-type", "ngram-simple"),
                        ("-np", "1"), ("-b", "2048"), ("-ub", "512")]:
        assert cmd[cmd.index(flag)+1] == value


def test_launch_project_subset(tmp_path, monkeypatch, registry):
    (tmp_path / "pyproject.toml").touch()
    output = tmp_path / "resident.json"
    launch = Mock()
    monkeypatch.setattr(fix.os, "execvp", launch)
    monkeypatch.setattr(sys, "argv", ["knurl", "serve-multi", "--model", "base-14b.gguf",
                                      "--adapters-dir", str(tmp_path), "--project-dir", str(tmp_path),
                                      "--manifest", str(output), "--n-parallel", "2"])
    fix.main()
    resident = router.AdapterRegistry.load(output)
    assert resident.ids == {"py": 0, "diff": 1} and resident.n_parallel == 2
    cmd = launch.call_args.args[1]
    lora_paths = cmd[cmd.index("--lora") + 1].split(",")
    assert len(lora_paths) == 2 and str(registry.adapters[0].path) not in lora_paths
    assert cmd[cmd.index("-np")+1] == "2"


@pytest.mark.parametrize("file,pack", [
    ("Cargo.toml", "rust"), ("package.json", "ts"), ("tsconfig.json", "ts"),
    ("pyproject.toml", "py"), ("go.mod", "go"), ("x.cpp", "cpp"), ("x.hpp", "cpp"),
    ("x.java", "jvm"), ("x.kt", "jvm"), ("x.zig", "zig"), ("x.sql", "sql"), ("x.rt", "rattle"),
])
def test_project_detection(tmp_path, file, pack):
    for directory, name in [("src", file), ("node_modules", "a.ts"), ("target", "b.rs"), (".venv", "c.py")]:
        (tmp_path / directory).mkdir()
        (tmp_path / directory / name).touch()
    assert router.detect_project_packs(tmp_path) == [pack, "diff"]
    assert router.detect_project_packs(tmp_path, ("agent",)) == [pack, "agent"]


def test_route(registry):
    small = registry.route_request("a.rs", language="python", line_count=99)
    assert (small.pack_name, small.mode, small.adapter_id) == ("py", "whole_file", 1)
    large = registry.route_request("a.rs", line_count=100)
    assert (large.pack_name, large.mode, large.language) == ("diff", "diff", "rust")
    assert large.lora_payload == [{"id": 2, "scale": 1.0}]
    assert registry.select(["rust"]).route_request("a.rs", line_count=101).pack_name == "rust"
    with pytest.raises(ValueError):
        registry.route_request("a.rs", role="planner")
    reg = router.AdapterRegistry("7b", [router.AdapterSpec(p, Path(f"{p}.gguf"), "7b")
                                        for p in router.PACKS])
    for role in router.ROLES:
        assert reg.route_request("a.ts", role=role, line_count=300).pack_name == role
    assert registry.route_request("a.rs", role="diff", blend_scale=0.8).lora_payload == [
        {"id": 0, "scale": 0.8}, {"id": 2, "scale": 0.8}]


def test_handoff():
    code = "".join(f"value = {i}\n" for i in range(1000))
    messages = [
        dict(role="system", content="Keep tests intact."),
        dict(role="user", content="### Read-only repository context\n" + "deps" * 1000 +
             "### Repair task\nmain.py:901: error\n```python\n" + code + "```"),
        dict(role="assistant", content="old " * 1000), dict(role="user", content="wrong"),
        dict(role="assistant", content="retry " * 1000), dict(role="user", content="latest diagnostic"),
    ]
    result = router.enforce_handoff_budget(messages, 100)
    assert result[0] == messages[0] and result[-1] == messages[-1]
    assert "value = 900\n" in result[1]["content"] and "deps" not in result[1]["content"]
    assert sum(len(m["content"]) for m in result) <= 350
    assert code in messages[1]["content"]
    with pytest.raises(ValueError):
        router.enforce_handoff_budget(messages, 2)
    with pytest.raises(ValueError):
        router.enforce_handoff_budget(fix.build_fix_messages("", code, "oops"), 300)


def test_timings():
    metrics = router.extract_timing_metrics(
        {"usage": {"prompt_tokens": 100, "completion_tokens": 22},
         "timings": {"cache_n": 75, "prompt_ms": 12, "predicted_ms": 300, "predicted_per_second": 73}},
        2.5, 0.4)
    assert metrics == dict(prompt_tokens=100, predicted_tokens=22, cached_tokens=75, prompt_ms=12,
                           predicted_ms=300, decode_tok_s=73, wall_s=2.5, verify_s=0.4)
    assert router.extract_timing_metrics({}, 1, 0)["cached_tokens"] == 0


SOURCE = "# increment\ndef inc(x):\n    return x +\n"
EDIT = """```diff-edit
<<<<<<< SEARCH main.py
    return x +
=======
    return x + 1
>>>>>>> REPLACE
```"""


def mock_server(monkeypatch, replies):
    requests = []
    client = httpx.Client

    def handler(request):
        assert str(request.url) == BASE_URL + "/chat/completions"
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={
            "choices": [{"message": {"content": replies.pop(0)}}],
            "timings": {"cache_n": 64, "predicted_n": 32, "predicted_per_second": 50},
        })

    monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(handler), **kw))
    return requests


def call(name, **kwargs):
    response = mcp.handle_jsonrpc_request(
        dict(id=1, method="tools/call", params=dict(name=name, arguments=kwargs)),
        profile="legacy",
        allow_edits=True,
    )
    assert "error" not in response, response
    return json.loads(response["result"]["content"][0]["text"])


def test_mcp_repair(tmp_path, monkeypatch, registry):
    status = call("knurl_route_status", file_path="main.py", line_count=101)
    assert status["base_size"] == "14b" and status["decision"]["adapter_id"] == 2
    path = tmp_path / "main.py"
    path.write_text(SOURCE)
    inode = path.stat().st_ino
    requests = mock_server(monkeypatch, ["invalid", EDIT.replace("x + 1", "x + )"), EDIT])
    result = call("knurl_patch_file", project_dir=str(tmp_path), file="main.py", base_url=BASE_URL,
                  max_prompt_tokens=200)
    assert result["ok"] and result["applied"] and path.stat().st_ino != inode
    assert path.read_text() == SOURCE.replace("x +", "x + 1")
    assert result["wall_s"] >= result["verify_s"] > 0
    assert len(requests) == len(result["attempts"]) == 3
    assert result["attempts"][-1]["cached_tokens"] == 64
    assert result["attempts"][-1]["predicted_tokens"] == 32
    assert "unmatched" in requests[-1]["messages"][-1]["content"]
    for request in requests:
        assert request["lora"] == [{"id": 2, "scale": 1.0}] and request["id_slot"] == 0
        assert sum(len(m["content"]) for m in request["messages"]) <= 700


def test_patch_cli(tmp_path, monkeypatch, capsys, registry):
    path = tmp_path / "main.py"
    path.write_text(SOURCE)
    registry.select(["diff"], 2).save(tmp_path / router.MANIFEST)
    requests = mock_server(monkeypatch, [EDIT])
    monkeypatch.setattr(sys, "argv", ["knurl", "patch", str(path), "--dry-run", "--base-url", BASE_URL,
                                      "--manifest", str(tmp_path / router.MANIFEST)])
    fix.main()
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] and not result["applied"] and path.read_text() == SOURCE
    assert requests[0]["lora"] == [{"id": 0, "scale": 1.0}] and "id_slot" not in requests[0]


def test_fail_closed(tmp_path, monkeypatch, registry):
    path = tmp_path / "main.py"
    path.write_text(SOURCE)
    mock_server(monkeypatch, [EDIT.replace("main.py", "other.py"), EDIT])
    args = dict(project_dir=str(tmp_path), file="main.py", base_url=BASE_URL, max_iters=1)
    assert not mcp._tool_patch_file(args)["ok"] and path.read_text() == SOURCE
    monkeypatch.delenv("KNURL_ALLOW_REMOTE_ENDPOINT", raising=False)
    for invalid in [dict(base_url="https://remote.example"), dict(project_dir=str(tmp_path.parent)),
                    dict(file="../main.py"), dict(dry_run="false")]:
        with pytest.raises((PermissionError, ValueError, FileNotFoundError)):
            mcp._tool_patch_file(args | invalid)

    def concurrent(*args):
        path.write_text("manual changes")
        return ""

    monkeypatch.setattr(fix, "_verify_source", concurrent)
    with pytest.raises(RuntimeError, match="concurrently"):
        mcp._tool_patch_file(args | dict(compiler_error="error"))
    assert path.read_text() == "manual changes"


@pytest.mark.parametrize("language,name,tool", [
    ("go", "x.go", "go"), ("typescript", "x.ts", "tsc"), ("cpp", "x.cpp", "c++"),
    ("rust", "x.rs", "rustc"),
])
def test_staged_compile(tmp_path, monkeypatch, language, name, tool):
    (tmp_path / name).write_text("original")

    def run(cmd, cwd, **kwargs):
        assert cmd[0] == tool and cwd != tmp_path
        assert (cwd / name).read_text() == "candidate"
        return Mock(returncode=1, stderr="diagnostic", stdout="")

    monkeypatch.setattr(fix.subprocess, "run", run)
    assert fix._verify_source(tmp_path, Path(name), "candidate", language) == "diagnostic"
    assert (tmp_path / name).read_text() == "original"


def test_fix_scoped_request(tmp_path, monkeypatch):
    (tmp_path / "Cargo.toml").write_text("x" * 5000)
    target = tmp_path / "main.rs"
    target.write_text("fn main() {}")
    monkeypatch.setattr(fix, "run_cargo_check", lambda _: fix.CargoCheckResult(False, "error", [target]))
    requests = mock_server(monkeypatch, ["invalid"])
    fix.fix_crate(tmp_path, base_url=BASE_URL, model="rust", max_iters=1, lora_id=5, max_prompt_tokens=400)
    assert requests[0]["lora"] == [{"id": 5, "scale": 1.0}]
    assert sum(len(m["content"]) for m in requests[0]["messages"]) <= 1400


def test_opt_in_blended_request(tmp_path, registry, monkeypatch):
    assert router.route_request("main.py").adapter_id == registry.ids["py"]
    assert call("knurl_route_status")["adapters"] == registry.manifest()["adapters"]
    (tmp_path / "main.py").write_text(SOURCE)
    requests = mock_server(monkeypatch, [EDIT])
    result = call("knurl_patch_file", project_dir=str(tmp_path), file="main.py", base_url=BASE_URL,
                  dry_run=True, blend_scale=0.8)
    assert result["ok"]
    assert requests[0]["lora"] == [{"id": 1, "scale": 0.8}, {"id": 2, "scale": 0.8}]


def test_context_budget_retries_keep_original_source():
    messages = fix.build_fix_messages("", "fn main() {}", "initial error")
    messages.extend([dict(role="assistant", content="retry" * 5000),
                     dict(role="user", content="last diagnostic")])
    trimmed = router.enforce_handoff_budget(messages, 400)
    assert "fn main() {}" in trimmed[1]["content"]
    assert "initial error" in trimmed[1]["content"]
    assert trimmed[-1] == messages[-1]
    assert sum(len(m["content"]) for m in trimmed) <= 1400


@pytest.mark.parametrize("tier, ctx, batch, ubatch, ram, checkpoints", [
    ("8gb-nano", 8192, 512, 128, 0, 4),
    ("12gb", 16384, 1024, 256, 256, 8),
    ("16gb-nano", 16384, 1024, 256, 256, 8),
    ("16gb", 32768, 2048, 512, 512, 16),
])
def test_cache_presets(registry, tier, ctx, batch, ubatch, ram, checkpoints):
    knobs = router.resolve_vram_preset(tier)
    assert knobs == dict(ctx=ctx, batch=batch, ubatch=ubatch, kv="q4_0", n_parallel=1,
                         cache_ram=ram, ctx_checkpoints=checkpoints,
                         spec_type="ngram-simple", ngram_n=12, ngram_m=48)
    cmd = router.build_multi_lora_serve_cmd("base-14b.gguf", registry.adapters, **knobs)
    for flag, value in [("--cache-ram", ram), ("--ctx-checkpoints", checkpoints),
                        ("--spec-ngram-simple-size-n", 12), ("--spec-ngram-simple-size-m", 48)]:
        assert cmd[cmd.index(flag) + 1] == str(value)


@pytest.mark.parametrize("name", ["cache_ram", "ctx_checkpoints"])
@pytest.mark.parametrize("bad", [-1, True, 1.0, "0"])
def test_invalid_cache_options(registry, name, bad):
    with pytest.raises(ValueError, match=name):
        router.build_multi_lora_serve_cmd("base-14b.gguf", registry.adapters, **{name: bad})


def test_cache_overrides(tmp_path, registry, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [
        "knurl", "serve-multi", "--model", "base-14b.gguf", "--adapters-dir", str(tmp_path),
        "--packs", "rust", "--vram", "16gb-nano", "--cache-ram", "64", "--ctx-checkpoints", "0",
        "--no-spec", "--dry-run",
    ])
    fix.main()
    out = capsys.readouterr().out
    assert "--cache-ram 64" in out and "--ctx-checkpoints 0" in out and "--spec-" not in out


@pytest.mark.parametrize("bit", ["py", "sql", "diff", "testgen"])
def test_base_uses_pack_policy(tmp_path, monkeypatch, bit):
    from cli.knurl_profiles import generation_policy

    reg = router.AdapterRegistry("27b", [router.AdapterSpec("rust", tmp_path / "rust-27b.gguf", "27b")],
                                 base_routes=[bit])
    backend = router.LocalBackend(reg)
    post = Mock(return_value=httpx.Response(200, request=httpx.Request("POST", "http://localhost"),
                                           json={"choices": [{"message": {"content": "ok"}}]}))
    monkeypatch.setattr(backend.client, "post", post)
    try:
        with router.BitSlotManager(1).acquire(tmp_path, "base", 0, policy_bit=bit) as lease:
            backend(lease, [{"role": "user", "content": "fix"}])
    finally:
        backend.close()
    payload = post.call_args.kwargs["json"]
    policy = generation_policy(bit, base_size="27b")
    assert payload["lora"] == [{"id": 0, "scale": 0.0}]
    assert payload["max_tokens"] == policy.max_tokens + policy.reasoning_budget
    assert payload.get("reasoning_budget_tokens", 0) == policy.reasoning_budget
    assert payload["chat_template_kwargs"]["enable_thinking"] == policy.reasoning_enabled


def test_comma_in_adapter_path(tmp_path):
    adapter = router.AdapterSpec("rust", tmp_path / "a,b" / "rust-14b.gguf", "14b")
    with pytest.raises(ValueError, match="comma"):
        router.build_launch_command("base-14b.gguf", [adapter])


@pytest.mark.parametrize("name, limit", [("cache_ram", 65536), ("ctx_checkpoints", 1024)])
def test_cache_limits(tmp_path, registry, monkeypatch, capsys, name, limit):
    router.build_launch_command("base-14b.gguf", registry.adapters, **{name: limit})
    monkeypatch.setattr(sys, "argv", [
        "knurl", "serve-multi", "--model", "base-14b.gguf", "--adapters-dir", str(tmp_path),
        "--packs", "rust", "--" + name.replace("_", "-"), str(limit + 1), "--dry-run",
    ])
    with pytest.raises(SystemExit) as exc:
        fix.main()
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert name in err and str(limit) in err and "Traceback" not in err


def test_launch_without_draft_is_unchanged(registry):
    paths = ",".join(str(a.path) for a in registry.adapters)
    expected = ["llama-server", "-m", "base-14b.gguf", "--host", "127.0.0.1", "--port", "8080",
                "--ctx-size", "32768", "--flash-attn", "on", "--cache-type-k", "q4_0",
                "--cache-type-v", "q4_0", "-np", "1", "-b", "2048", "-ub", "512",
                "--lora-init-without-apply", "--lora", paths]
    for options in ({}, {"draft_model": None, "draft_kv": "f16"}):
        cmd = router.build_launch_command("base-14b.gguf", registry.adapters, **options)
        assert cmd == expected + ["--spec-type", "ngram-simple"]
    for off in ({"spec": False}, {"spec_type": "none"}):
        assert router.build_launch_command("base-14b.gguf", registry.adapters, **off) == expected


@pytest.mark.parametrize("options", [{}, {"spec_type": "ngram-simple,draft-simple"}])
def test_draft_model_defaults(registry, options):
    draft = Path("models/draft model.gguf")
    cmd = router.build_launch_command("base-14b.gguf", registry.adapters, draft_model=draft, **options)
    assert cmd[cmd.index("--spec-type"):] == [
        "--spec-type", "ngram-simple,draft-simple", "-md", str(draft), "-ngld", "99",
        "-ctkd", "q4_0", "-ctvd", "q4_0", "--spec-draft-n-max", "4", "--spec-draft-p-min", "0.75"]


@pytest.mark.parametrize("n,p,kv", [(1, 0, "f16"), (32, 1, "q8_0")])
def test_draft_overrides(registry, n, p, kv):
    cmd = router.build_multi_lora_serve_cmd(
        "base-14b.gguf", registry.adapters, spec_type="draft-simple", draft_model="draft.gguf",
        draft_n_max=n, draft_p_min=p, draft_kv=kv)
    assert cmd[cmd.index("--spec-type"):] == [
        "--spec-type", "draft-simple", "-md", "draft.gguf", "-ngld", "99", "-ctkd", kv, "-ctvd", kv,
        "--spec-draft-n-max", str(n), "--spec-draft-p-min", str(p)]


@pytest.mark.parametrize("key,values", [
    ("draft_model", ["", "  ", True, 1, b"draft"]),
    ("draft_kv", ["q5_0", "", None, []]),
    ("draft_n_max", [True, False, 1.0, "4", 0, 33]),
    ("draft_p_min", [True, False, "0.5", -0.1, 1.01, float("nan"), float("inf")]),
])
def test_invalid_draft_options(registry, key, values):
    for value in values:
        options = {"draft_model": "draft.gguf", key: value}
        with pytest.raises(ValueError, match=key):
            router.build_launch_command("base-14b.gguf", registry.adapters, **options)


@pytest.mark.parametrize("off", [{"spec": False}, {"spec_type": "none"}])
@pytest.mark.parametrize("key,value", [("draft_model", "draft"), ("draft_n_max", 4), ("draft_p_min", 0)])
def test_draft_requires_speculation(registry, off, key, value):
    with pytest.raises(ValueError, match=key):
        router.build_launch_command("base-14b.gguf", registry.adapters, **off, **{key: value})


def test_draft_tuning_without_model(registry):
    args = ("base-14b.gguf", registry.adapters)
    cmd = router.build_launch_command(*args, spec_type="draft-simple", draft_p_min=0.4)
    assert cmd[cmd.index("--spec-type"):] == ["--spec-type", "draft-simple", "--spec-draft-p-min", "0.4"]
    cmd = router.build_launch_command(*args, spec_draft_n_max=16)
    assert cmd[-2:] == ["--spec-draft-n-max", "16"]
    with pytest.raises(ValueError, match="spec_draft_n_max"):
        router.build_launch_command(*args, draft_model="draft", spec_draft_n_max=16, draft_n_max=4)
