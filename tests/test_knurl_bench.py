import json
import subprocess
from unittest.mock import MagicMock, Mock

import httpx
import pytest

from cli import knurl_bench as bench


@pytest.mark.parametrize("fallback", [False, True])
def test_apple(monkeypatch, fallback):
    monkeypatch.setattr(bench.platform, "processor", lambda: "arm")
    monkeypatch.setattr(bench.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(bench.platform, "mac_ver", lambda: ("15.4",))
    monkeypatch.setattr(bench.shutil, "which", lambda binary: binary)

    def run(cmd, **kwargs):
        if fallback and cmd[0] == "sysctl":
            raise subprocess.CalledProcessError(1, cmd)
        return Mock(stdout={"machdep.cpu.brand_string": "Apple M4 Max", "hw.memsize": str(64 << 30),
                            "SPHardwareDataType": "  Chip: Apple M4 Max\n  Memory: 64 GB",
                            "--version": "metal init\nversion: b123"}[cmd[-1]])

    monkeypatch.setattr(subprocess, "run", run)
    assert bench.hardware("llama-server") == dict(os="macOS 15.4", cpu="Apple M4 Max",
        gpu="Apple M4 Max", ram_gb=64, local_server_version="version: b123")


@pytest.mark.parametrize("tool,output,expected", [
    ("nvidia-smi", "NVIDIA RTX 4090", "NVIDIA RTX 4090"),
    ("lspci", "01:00.0 VGA compatible controller: AMD RX 6900 XT", "AMD RX 6900 XT"),
    ("vulkaninfo", " deviceName = Radeon", "Radeon"),
    ("rocm-smi", "GPU[0] : Card series: AMD", "AMD"),
    ("none", "", None),
])
def test_linux(monkeypatch, tool, output, expected):
    monkeypatch.setattr(bench.platform, "system", lambda: "Linux")
    monkeypatch.setattr(bench.shutil, "which", lambda binary: None)
    monkeypatch.setattr(bench.Path, "read_text", lambda self: {
        "cpuinfo": "model name\t: Ryzen 9", "meminfo": "MemTotal: 33554432 kB"}[self.name])

    def run(cmd, **kwargs):
        if cmd[0] != tool:
            raise FileNotFoundError
        return Mock(stdout=output)

    monkeypatch.setattr(subprocess, "run", run)
    info = bench.hardware("llama-server")
    assert (info["cpu"], info["ram_gb"], info["gpu"]) == ("Ryzen 9", 32, expected)


@pytest.fixture
def api(monkeypatch):
    calls = []
    state = dict(calls=calls, mismatch=False, fixes=True, timings=True, cold_tokens=220)

    def respond(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "demo.gguf"}]})
        body = json.loads(request.content)
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1] * 8100})
        assert request.url.path == "/v1/chat/completions"
        calls.append(body)
        prompt = body["messages"][0]["content"]
        rate = [30, 50, 40][len(calls) % 3]
        timings = dict(prompt_n=7990 if "pagination.py" in prompt else 90,
                       predicted_n=state["cold_tokens"] if prompt == bench.COLD else 40,
                       predicted_per_second=rate * (2 if prompt == bench.edit_prompt() else 1),
                       prompt_per_second=1200)
        answer = "changed" if state["mismatch"] and len(calls) == 13 else "same"
        if prompt == bench.edit_prompt() and state["fixes"]:
            answer = "if self.pending.len() >= self.capacity { return false; } self.pending.pop_front()"
        events = [{"choices": [{"delta": {"role": "assistant"}}]},
                  {"choices": [{"delta": {"content": answer}}]},
                  {"choices": [], "timings": timings if state["timings"] else {}}]
        return httpx.Response(200, text="".join(f"data: {json.dumps(e)}\n\n" for e in events)
                              + "data: [DONE]\n\n")

    client = httpx.Client(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client)
    monkeypatch.setattr(bench, "hardware", lambda binary: dict(cpu="Apple M4", gpu="Apple M4",
                                                             ram_gb=24, os="macOS"))
    return state


def test_default_receipt(api, monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    assert bench.main([]) == 0
    path, = tmp_path.glob("knurl_bench_apple_m4_*Z.json")
    report = json.loads(path.read_text())
    assert report["schema_version"] == 1
    assert report["verified"] and report["model"] == "demo.gguf"
    assert report["config"]["mode"] == "connect"
    results = report["benchmarks"]
    assert set(results) == {"cold_decode", "edit_spec_decode", "context_8k_ttft"}
    assert results["cold_decode"]["decode_tok_s"] == dict(median=40, min=30, max=50)
    assert results["edit_spec_decode"]["speedup"] == 2
    assert results["context_8k_ttft"]["ttft_s"]["min"] > 0
    assert "Edit/cold 2.00×" in capsys.readouterr().out
    assert [b["max_tokens"] for b in api["calls"]] == [256] * 6 + [64] * 3
    for body in api["calls"]:
        assert "lora" not in body and "id_slot" not in body
        assert body["temperature"] == 0 and body["seed"] == 42
        assert body["stream"] and not body["cache_prompt"]


@pytest.mark.parametrize("parallel,mismatch", [(1, False), (2, True)])
def test_swap(api, tmp_path, parallel, mismatch):
    path = tmp_path / "receipt.json"
    api["mismatch"] = mismatch
    assert bench.main(["--base-url", bench.DEFAULT_URL + "/", "--num-adapters", "2",
                       "--n-parallel", str(parallel), "--out", str(path)]) == int(mismatch)
    report = json.loads(path.read_text())
    swap = report["benchmarks"]["multi_bit_swap"]
    assert report["verified"] == swap["deterministic"] == (not mismatch)
    assert len(swap["adapter0_sha256"]) == 3
    expected = [(0, 0.0)] * 9 + [(0, 1.0), (1, 1.0), (0, 0.0)] * 3
    assert len(api["calls"]) == len(expected)
    for body, (ident, scale) in zip(api["calls"], expected):
        assert body["lora"] == [{"id": ident, "scale": scale}]
        assert body.get("id_slot") == (0 if parallel == 1 else None)


def test_invalid_measurements(api, tmp_path):
    api["timings"] = False
    with pytest.raises(SystemExit, match="timings"):
        bench.main(["--out", str(tmp_path / "invalid.json")])
    assert not list(tmp_path.iterdir())


def test_short_generation(api, tmp_path):
    api["cold_tokens"] = 50
    path = tmp_path / "short.json"
    assert bench.main(["--out", str(path)]) == 1
    assert not json.loads(path.read_text())["checks"]["cold_180_256_tokens"]


@pytest.mark.parametrize("flags", [
    "--base-model m --base-url http://localhost", "--lora a", "--num-adapters -1",
    "--n-parallel 0", "--ctx 0", "--base-model m --num-adapters 2", "--spec",
])
def test_invalid_args(flags):
    with pytest.raises(SystemExit):
        bench.parse_args(flags.split())


def test_launch_and_cleanup(monkeypatch):
    args = bench.parse_args("--base-model m --server custom --lora a --lora b --spec --reasoning-off".split())
    assert args.num_adapters == 2
    popen = Mock()
    process = popen.return_value
    process.poll.return_value = None
    process.wait.side_effect = [subprocess.TimeoutExpired("custom", 5), 0]
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(bench.socket, "socket", MagicMock())
    client = Mock()
    client.get.return_value.is_success = True
    with pytest.raises(httpx.ReadTimeout):
        with bench.server(args, client) as url:
            assert url.endswith("/v1")
            raise httpx.ReadTimeout("during benchmark")
    cmd = popen.call_args.args[0]
    assert cmd[:3] == ["custom", "-m", "m"]
    assert cmd[7:] == ["--ctx-size", "32768", "--flash-attn", "on", "--cache-type-k", "f16",
                       "--cache-type-v", "f16", "-np", "1", "--lora-init-without-apply",
                       "--lora", "a,b", "--spec-type", "ngram-simple", "--reasoning", "off"]
    process.terminate.assert_called_once()
    process.kill.assert_called_once()
    assert process.wait.call_count == 2


def test_missing_edit_fails_check(api, tmp_path):
    api["fixes"] = False
    path = tmp_path / "edit.json"
    assert bench.main(["--out", str(path)]) == 1
    assert not json.loads(path.read_text())["checks"]["rust_fix_patterns"]
