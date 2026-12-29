"""Benchmark llama-server. Run python cli/knurl_bench.py --help for options."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import shutil
import socket
import statistics
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import httpx

DEFAULT_URL = "http://127.0.0.1:8080/v1"
COLD = """Write only Python code, about 220 tokens. Implement a thread-safe LRU
cache with get, put, eviction and capacity validation using OrderedDict.
Include type hints and a short example. No markdown."""
SWAP = "Write only a Python function that counts vowels in a string."


def edit_prompt():
    source = """use std::collections::VecDeque;

pub struct Inbox {
    pending: VecDeque<String>,
    capacity: usize,
}

impl Inbox {
    pub fn new(capacity: usize) -> Self {
        Self { pending: VecDeque::new(), capacity }
    }

    pub fn push(&mut self, message: String) -> bool {
        if self.pending.len() > self.capacity {
            return false;
        }
        self.pending.push_back(message);
        true
    }

    pub fn receive(&mut self) -> Option<String> {
        self.pending.pop_back()
    }
}
"""
    for capacity in range(14):
        source += f"""
#[test]
fn fifo_capacity_{capacity}() {{
    let mut inbox = Inbox::new({capacity});
    for i in 0..{capacity} {{
        assert!(inbox.push(i.to_string()));
    }}
    assert!(!inbox.push("overflow".into()));
    for i in 0..{capacity} {{ assert_eq!(inbox.receive(), Some(i.to_string())); }}
    assert_eq!(inbox.receive(), None);
}}
"""
    return ("Fix the capacity boundary and FIFO order. Copy the complete Rust source "
            "through the end of the impl verbatim except for those two fixes. "
            "Omit tests and markdown.\n" + source)


def context_prompt(client, root):
    header = """# pagination.py
def page(items, index, size):
    start = index * size
    return items[start:start + size - 1]

# test_pagination.py
from pagination import page
"""
    cases = []
    for size in range(1, 25):
        for index in range(8):
            start = index * size
            cases.append(f"""
def test_page_{index}_size_{size}():
    items = list(range(100))
    actual = page(items, {index}, {size})
    assert actual == items[{start}:{start + size}]
""")
    # Calibrate to the active tokenizer, keeping complete test cases.
    count = 155
    response = client.post(root + "/tokenize", json={"content": header + "".join(cases[:count])})
    if response.is_success:
        tokens = response.json().get("tokens")
        if tokens:
            count = max(1, round(count * 7950 / len(tokens)))
    return header + "".join(cases[:count]) + "\nFix page. Return only the corrected return line."


def probe(*cmd):
    try:
        return subprocess.run(cmd, stdout=subprocess.PIPE, text=True, timeout=5,
                              stderr=subprocess.STDOUT, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def hardware(binary):
    system = platform.system()
    cpu, gpu, ram = platform.processor() or platform.machine(), None, None
    os_version = f"{system} {platform.release()}"
    if system == "Darwin":
        os_version = "macOS " + platform.mac_ver()[0]
        cpu = probe("sysctl", "-n", "machdep.cpu.brand_string") or cpu
        memory = probe("sysctl", "-n", "hw.memsize")
        if memory.isdigit():
            ram = int(memory) / 2**30
        if not cpu.startswith("Apple") or not ram:
            profile = probe("system_profiler", "SPHardwareDataType")
            chip = re.search(r"Chip:\s*(.+)", profile)
            memory_gb = re.search(r"Memory:\s*(\d+) GB", profile)
            if chip:
                cpu = chip[1]
            if memory_gb:
                ram = int(memory_gb[1])
        if cpu.startswith("Apple"):
            gpu = cpu
    elif system == "Linux":
        for filename, field in [("cpuinfo", "model name"), ("meminfo", "MemTotal")]:
            try:
                data = Path("/proc", filename).read_text()
            except OSError:
                continue
            match = re.search(rf"^{field}\s*:\s*(.+)", data, re.M)
            if match and field == "model name":
                cpu = match[1]
            elif match:
                ram = int(match[1].split()[0]) / 2**20
        for command, pattern in [
            ("nvidia-smi --query-gpu=name --format=csv,noheader", r"^(.+)$"),
            ("lspci", r"(?:VGA compatible|3D|Display) controller: (.+)"),
            ("vulkaninfo --summary", r"deviceName\s*=\s*(.+)"),
            ("rocm-smi --showproductname", r"Card (?:series|model):\s*(.+)"),
        ]:
            names = re.findall(pattern, probe(*command.split()), re.M | re.I)
            if names:
                gpu = ", ".join(names)
                break
    version = probe(binary, "--version") if shutil.which(binary) else ""
    return dict(os=os_version, cpu=cpu, gpu=gpu, ram_gb=round(ram, 1) if ram else None,
                local_server_version=next((s for s in version.splitlines() if "version" in s), None))


def launch_command(args, port):
    cmd = [args.server, "-m", args.base_model, "--host", "127.0.0.1", "--port", str(port),
           "--ctx-size", str(args.ctx), "--flash-attn", "on", "--cache-type-k", args.kv,
           "--cache-type-v", args.kv, "-np", str(args.n_parallel)]
    if args.lora:
        cmd.append("--lora-init-without-apply")
        cmd.extend(["--lora", ",".join(str(path) for path in args.lora)])
    if args.spec:
        cmd.extend(["--spec-type", "ngram-simple"])
    if args.reasoning_off:
        cmd.extend(["--reasoning", "off"])
    return cmd


@contextmanager
def server(args, client):
    if not args.base_model:
        yield args.base_url.rstrip("/")
        return
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    root = f"http://127.0.0.1:{port}"
    process = subprocess.Popen(launch_command(args, port), stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"llama-server exited ({process.returncode}), check model and flags")
            try:
                ready = client.get(root + "/health", timeout=2).is_success
            except httpx.TransportError:
                ready = False
            if ready:
                yield root + "/v1"
                return
            time.sleep(0.25)
        raise RuntimeError("llama-server startup timed out")
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def measure(client, url, model, prompt, limit, parallel, adapter=None):
    body = dict(model=model, messages=[dict(role="user", content=prompt)], temperature=0,
                seed=42, max_tokens=limit, stream=True, cache_prompt=False,
                stream_options={"include_usage": True})
    if adapter is not None:
        ident, scale = adapter
        body["lora"] = [dict(id=ident, scale=scale)]
        if parallel == 1:
            body["id_slot"] = 0
    start = time.perf_counter()
    first = None
    output, timings, usage = [], {}, {}
    with client.stream("POST", url + "/chat/completions", json=body) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(str(event["error"]))
            if event.get("timings"):
                timings.update(event["timings"])
            if event.get("usage"):
                usage.update(event["usage"])
            for choice in event.get("choices", ()):
                delta = choice.get("delta", {})
                content = delta.get("content")
                if first is None and (content or delta.get("reasoning_content")):
                    first = time.perf_counter()
                if content:
                    output.append(content)
        else:
            raise RuntimeError("Incomplete completion stream")
    elapsed = time.perf_counter() - start
    answer = "".join(output)
    if first is None or not answer.strip():
        raise RuntimeError("Empty answer, try launching with --reasoning-off")
    metrics = dict(latency_s=elapsed, ttft_s=first - start,
                   decode_tok_s=timings.get("predicted_per_second"),
                   prefill_tok_s=timings.get("prompt_per_second"),
                   prompt_tokens=timings.get("prompt_n") or usage.get("prompt_tokens"),
                   output_tokens=timings.get("predicted_n") or usage.get("completion_tokens"))
    if not all(v and math.isfinite(v) and v > 0 for v in metrics.values()):
        raise RuntimeError("Missing or invalid llama-server timings or token counts")
    return metrics, answer


def summarize(samples):
    result = {}
    for key in samples[0]:
        values = [sample[key] for sample in samples]
        result[key] = dict(median=statistics.median(values), min=min(values), max=max(values))
    return result


def benchmark(args, client, url):
    model = args.model
    if not model:
        models = client.get(url + "/models").raise_for_status().json()["data"]
        if not models:
            raise RuntimeError("No models available")
        model = models[0]["id"]
    context = context_prompt(client, url.removesuffix("/v1"))
    results = {}
    base = (0, 0.0) if args.num_adapters else None
    for name, prompt, limit in [("cold_decode", COLD, 256), ("edit_spec_decode", edit_prompt(), 256),
                                ("context_8k_ttft", context, 64)]:
        runs = [measure(client, url, model, prompt, limit, args.n_parallel, base)
                for _ in range(3)]
        results[name] = summarize([metrics for metrics, _ in runs])
        if name == "edit_spec_decode":
            edits = ["".join(answer.split()) for _, answer in runs]
            results[name]["fixes_present"] = all(
                "self.pending.len()>=self.capacity" in edit and "self.pending.pop_front()" in edit
                for edit in edits
            )
    cold = results["cold_decode"]["decode_tok_s"]["median"]
    results["edit_spec_decode"]["speedup"] = results["edit_spec_decode"]["decode_tok_s"]["median"] / cold
    if args.num_adapters >= 2:
        samples, hashes = [], []
        for _ in range(3):
            for adapter in [(0, 1.0), (1, 1.0), base]:
                metrics, answer = measure(client, url, model, SWAP, 48, args.n_parallel, adapter)
                samples.append(metrics)
                if adapter == (0, 1.0):
                    hashes.append(hashlib.sha256(answer.encode()).hexdigest())
        results["multi_bit_swap"] = dict(**summarize(samples), adapter0_sha256=hashes,
                                         deterministic=len(set(hashes)) == 1)
    return model, results


def receipt(args, info, model, results):
    checks = {"rust_fix_patterns": results["edit_spec_decode"]["fixes_present"]}
    cold = results["cold_decode"]["output_tokens"]
    checks["cold_180_256_tokens"] = 180 <= cold["min"] and cold["max"] <= 256
    context = results["context_8k_ttft"]["prompt_tokens"]
    checks["context_near_8k"] = 7500 <= context["min"] and context["max"] <= 8500
    if "multi_bit_swap" in results:
        checks["adapter0_repeat"] = results["multi_bit_swap"]["deterministic"]
    config = dict(mode="launch" if args.base_model else "connect", num_adapters=args.num_adapters,
                  n_parallel=args.n_parallel, runs=3, temperature=0, seed=42, cache_prompt=False)
    if args.base_model:
        config.update(ctx=args.ctx, kv=args.kv, spec="ngram-simple" if args.spec else "off",
                      reasoning_off=args.reasoning_off, adapters=[Path(p).name for p in args.lora])
    return dict(schema_version=1, timestamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                hardware=info, model=Path(model).name, config=config, benchmarks=results,
                checks=checks, verified=all(checks.values()))


def render(report):
    h, config = report["hardware"], report["config"]
    hardware_label = " · ".join(filter(None, [h["cpu"], h["gpu"] if h["gpu"] != h["cpu"] else "",
                                              f'{h["ram_gb"]} GB' if h["ram_gb"] else "", h["os"]]))
    print(f'Knurl · {report["model"]} · {hardware_label}')
    print(f'3 runs · median [min–max] · spec {config.get("spec", "server setting")}')
    print("| Benchmark | Decode tok/s | Prefill tok/s | Seconds |")
    print("|:---|---:|---:|---:|")
    for name, stats in report["benchmarks"].items():
        def cell(key, digits=1):
            m = stats[key]
            return f'{m["median"]:.{digits}f} [{m["min"]:.{digits}f}–{m["max"]:.{digits}f}]'

        latency = "ttft_s" if name in ("context_8k_ttft", "multi_bit_swap") else "latency_s"
        label = "TTFT" if latency == "ttft_s" else "total"
        print(f'| {name} | {cell("decode_tok_s")} | {cell("prefill_tok_s", 0)} | {label} {cell(latency, 3)} |')
    results = report["benchmarks"]
    print(f'Edit/cold {results["edit_spec_decode"]["speedup"]:.2f}× · '
          f'cold {results["cold_decode"]["output_tokens"]["median"]} tokens · '
          f'context {results["context_8k_ttft"]["prompt_tokens"]["median"]} tokens')
    if "multi_bit_swap" in results:
        print("Swap TTFT includes prefill · 3 cycles of 0 → 1 → base")
    print(("PASS" if report["verified"] else "FAIL") + " · " + " · ".join(f"{k} {'✓' if v else '✗'}" for k, v in report["checks"].items()))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--base-url", default=DEFAULT_URL)
    mode.add_argument("--base-model", help="Launch a local GGUF on a free loopback port")
    parser.add_argument("--model", help="API model ID (default first /v1/models entry)")
    parser.add_argument("--server", "--llama-server", default="llama-server")
    parser.add_argument("--lora", action="append", default=[], help="Launch adapter, repeat in ID order")
    parser.add_argument("--num-adapters", type=int, help="Resident adapter count on an existing server")
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--kv", default="f16")
    parser.add_argument("--n-parallel", type=int, default=1)
    parser.add_argument("--reasoning-off", action="store_true")
    parser.add_argument("--spec", action="store_true", help="Launch with ngram-simple")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--bakeoff", action="store_true", help="Compare stock and five resident Bits")
    parser.add_argument("--endpoint")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--registry", type=Path, default=Path("knurl_adapters.json"))
    args = parser.parse_args(argv)
    if not args.bakeoff and (args.dry_run or args.endpoint or args.json_out):
        parser.error("--endpoint, --dry-run and --json-out require --bakeoff")
    if args.bakeoff and args.base_model:
        parser.error("--bakeoff uses a resident endpoint")
    if not args.base_model and (args.lora or args.spec or args.reasoning_off):
        parser.error("--lora, --spec and --reasoning-off require --base-model")
    if args.num_adapters is None:
        args.num_adapters = len(args.lora)
    if args.base_model and args.num_adapters != len(args.lora):
        parser.error("--num-adapters must match --lora count when launching")
    if args.ctx < 1 or args.n_parallel < 1 or args.num_adapters < 0:
        parser.error("ctx and n-parallel must be positive and num-adapters nonnegative")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        if args.bakeoff:
            if not __package__:
                import sys
                sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from cli.knurl_bakeoff import run
            return run(args)
        info = hardware(args.server)
        with httpx.Client(timeout=180, trust_env=False) as client, server(args, client) as url:
            model, results = benchmark(args, client, url)
        report = receipt(args, info, model, results)
        slug = re.sub("[^a-z0-9]+", "_", (info["gpu"] or info["cpu"]).lower()).strip("_")[:64]
        path = args.out or Path(f'knurl_bench_{slug}_{report["timestamp"]}.json')
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        render(report)
        print(f"Receipt · {path}")
        return 0 if report["verified"] else 1
    except (OSError, httpx.HTTPError, RuntimeError, ValueError, KeyError) as exc:
        raise SystemExit(f"knurl-bench: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
