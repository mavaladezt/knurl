"""Export a Knurl LoRA checkpoint to 4-bit Apple Silicon MLX and benchmark native M4 speed.

Cleans up all temporary 16-bit HF merge artifacts and HF download cache afterward
so Apple Silicon Mac SSD usage stays lean (~4.2 GB for 7B 4-bit MLX).
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def merge_and_convert_mlx(
    base_model: str,
    lora_dir: Path,
    mlx_out: Path,
    bits: int = 4,
    cleanup_hf_cache: bool = True,
) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tmp_merged = Path("/tmp/knurl_mlx_merged_hf")
    if tmp_merged.exists():
        shutil.rmtree(tmp_merged)
    if mlx_out.exists():
        shutil.rmtree(mlx_out)

    t0 = time.perf_counter()
    print(f"[mlx] Merging {base_model} + {lora_dir} on CPU RAM ...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True
    )
    tok = AutoTokenizer.from_pretrained(base_model)
    merged = PeftModel.from_pretrained(base, str(lora_dir)).merge_and_unload()
    merged.save_pretrained(str(tmp_merged), safe_serialization=True, max_shard_size="4GB")
    tok.save_pretrained(str(tmp_merged))
    del merged, base, tok
    gc.collect()
    print(f"[mlx] Merged in {time.perf_counter()-t0:.1f}s -> converting to {bits}-bit MLX at {mlx_out} ...", flush=True)

    t1 = time.perf_counter()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "mlx_lm.convert",
            "--hf-path",
            str(tmp_merged),
            "--mlx-path",
            str(mlx_out),
            "-q",
            "--q-bits",
            str(bits),
        ],
        check=True,
    )
    print(f"[mlx] Converted to {bits}-bit MLX in {time.perf_counter()-t1:.1f}s", flush=True)

    shutil.rmtree(tmp_merged, ignore_errors=True)
    if cleanup_hf_cache:
        cache_name = "models--" + base_model.replace("/", "--")
        hf_dir = Path.home() / ".cache" / "huggingface" / "hub" / cache_name
        if hf_dir.exists():
            shutil.rmtree(hf_dir, ignore_errors=True)
            print(f"[mlx] Cleaned HF cache: {hf_dir}", flush=True)


def benchmark_mlx(
    mlx_dir: Path,
    eval_path: Path,
    limit: int = 12,
) -> dict:
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from training.prepare_sft_data import build_prompt_messages, load_jsonl_tasks, load_prompts_config
    from verifier.rust_sandbox import verify_candidate

    print(f"[mlx] Loading {mlx_dir} on {mx.default_device()} ...", flush=True)
    model, tokenizer = load(str(mlx_dir))
    prompts_cfg = load_prompts_config()
    tasks = load_jsonl_tasks(eval_path)[:limit]

    decode_tps: list[float] = []
    prompt_tps: list[float] = []
    latencies: list[float] = []
    compiles = 0
    passes = 0

    for i, task in enumerate(tasks, 1):
        msgs = build_prompt_messages(task, prompts_cfg)
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        t0 = time.perf_counter()
        chunks: list[str] = []
        last_resp = None
        for resp in stream_generate(model, tokenizer, prompt=prompt, max_tokens=1024):
            chunks.append(resp.text)
            last_resp = resp
        dt = time.perf_counter() - t0
        gen_text = "".join(chunks)
        gtps = float(getattr(last_resp, "generation_tps", 0.0) or 0.0)
        ptps = float(getattr(last_resp, "prompt_tps", 0.0) or 0.0)
        decode_tps.append(gtps)
        prompt_tps.append(ptps)
        latencies.append(dt)

        ver = verify_candidate(task, gen_text, run_clippy=False)
        compiles += int(ver.compile_pass)
        passes += int(ver.tests_pass)
        print(
            f"  [{i:02d}/{len(tasks):02d}] {'PASS' if ver.tests_pass else 'FAIL'} {task.task_id:20s} "
            f"decode={gtps:5.1f} tok/s  prefill={ptps:6.1f} tok/s  lat={dt:.2f}s",
            flush=True,
        )

    peak_gb = round(mx.get_peak_memory() / (1024**3), 2)
    size_gb = round(sum(f.stat().st_size for f in mlx_dir.rglob("*") if f.is_file()) / (1024**3), 2)
    summary = {
        "mlx_path": str(mlx_dir),
        "device": str(mx.default_device()),
        "disk_size_gb": size_gb,
        "peak_memory_gb": peak_gb,
        "tasks_tested": len(tasks),
        "compile@1_pct": round(compiles / len(tasks) * 100, 1),
        "pass@1_pct": round(passes / len(tasks) * 100, 1),
        "median_decode_tok_s": round(statistics.median(decode_tps), 2),
        "median_prefill_tok_s": round(statistics.median(prompt_tps), 2),
        "p50_latency_s": round(statistics.median(latencies), 2),
    }
    print("\n=== Apple Silicon M4 MLX Benchmark Summary ===")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Knurl LoRA -> 4-bit MLX & benchmark on Apple Silicon.")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--lora-dir", type=Path, default=None)
    parser.add_argument("--mlx-dir", type=Path, default=REPO_ROOT / "models" / "mlx" / "Knurl-Rust-7B-sft-4bit")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--eval-path", type=Path, default=REPO_ROOT / "data" / "eval_rust_v1.jsonl")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--skip-convert", action="store_true")
    parser.add_argument("--summary-out", type=Path, default=REPO_ROOT / "eval" / "results" / "mlx_m4_summary.json")
    args = parser.parse_args()

    if not args.skip_convert:
        if args.lora_dir is None:
            raise ValueError("--lora-dir required unless --skip-convert is set")
        merge_and_convert_mlx(args.base_model, args.lora_dir, args.mlx_dir, bits=args.bits)

    summary = benchmark_mlx(args.mlx_dir, args.eval_path, limit=args.limit)
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
