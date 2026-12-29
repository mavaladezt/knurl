"""Merge Knurl LoRA adapters and export GGUF (Ubuntu/Vulkan) and MLX (Mac M4) weights.

Supports three standalone workflows:
  1. Merge one or two sequential LoRAs (e.g., Base -> SFT LoRA -> GRPO LoRA) into a
     16-bit Hugging Face safetensors directory (`--merge-only` or as Stage 1).
  2. Convert a merged HF directory into quantized GGUF (`Q4_K_M`, `Q8_0`, etc.) using
     `llama.cpp`'s `convert_hf_to_gguf.py` + `llama-quantize`.
  3. Convert a merged HF directory into 4-bit MLX weights (`--mlx`) for native Apple
     Silicon inference on the Apple Silicon Mac M4.

Use `--check-env` or `--dry-run` to inspect available local tools without loading weights.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def detect_export_tools(llama_cpp_dir: Path | None = None) -> dict[str, Any]:
    """Detect installed Python packages and native llama.cpp / MLX converters."""
    def _has_module(name: str) -> bool:
        try:
            __import__(name)
            return True
        except ImportError:
            return False

    convert_script: Path | None = None
    quantize_bin: Path | None = None

    search_dirs: list[Path] = []
    if llama_cpp_dir is not None:
        search_dirs.append(llama_cpp_dir)
    search_dirs.extend(
        [
            Path.home() / "localai" / "llama.cpp",
            Path("/content/llama.cpp"),
            Path.cwd() / "llama.cpp",
        ]
    )

    for root in search_dirs:
        cand_convert = root / "convert_hf_to_gguf.py"
        if convert_script is None and cand_convert.exists():
            convert_script = cand_convert
        for sub in ("build-vulkan/bin/llama-quantize", "build/bin/llama-quantize", "llama-quantize"):
            cand_q = root / sub
            if quantize_bin is None and cand_q.exists():
                quantize_bin = cand_q

    if quantize_bin is None:
        found = shutil.which("llama-quantize")
        if found:
            quantize_bin = Path(found)

    return {
        "torch": _has_module("torch"),
        "transformers": _has_module("transformers"),
        "peft": _has_module("peft"),
        "unsloth": _has_module("unsloth"),
        "mlx_lm": _has_module("mlx_lm"),
        "convert_hf_to_gguf": str(convert_script) if convert_script else None,
        "llama_quantize": str(quantize_bin) if quantize_bin else None,
    }


def merge_loras_to_hf(
    base_model: str,
    lora_paths: list[Path],
    merged_out_dir: Path,
    dtype_str: str = "bfloat16",
    dry_run: bool = False,
) -> Path:
    """Sequentially merge one or more PEFT LoRA adapters into `base_model`."""
    if dry_run:
        print(f"[dry-run] merge base={base_model} + loras={[str(p) for p in lora_paths]} -> {merged_out_dir}")
        return merged_out_dir

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[dtype_str]

    print(f"[merge] loading base model: {base_model} ({dtype_str})")
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch_dtype,
        device_map="auto",
        trust_remote_code=True,
    )

    for lora_path in lora_paths:
        if not lora_path.exists():
            raise FileNotFoundError(f"LoRA directory not found: {lora_path}")
        print(f"[merge] applying & merging LoRA: {lora_path}")
        peft_model = PeftModel.from_pretrained(model, str(lora_path))
        model = peft_model.merge_and_unload()

    merged_out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[merge] saving merged 16-bit weights -> {merged_out_dir}")
    model.save_pretrained(merged_out_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_out_dir)
    return merged_out_dir


def export_gguf(
    merged_dir: Path,
    gguf_out_dir: Path,
    model_name: str,
    quants: list[str],
    llama_cpp_dir: Path | None = None,
    keep_f16: bool = False,
    dry_run: bool = False,
) -> list[Path]:
    """Convert merged HF checkpoint -> F16 GGUF -> requested quantizations."""
    tools = detect_export_tools(llama_cpp_dir)
    convert_script = tools["convert_hf_to_gguf"]
    quantize_bin = tools["llama_quantize"]

    gguf_out_dir.mkdir(parents=True, exist_ok=True)
    f16_path = gguf_out_dir / f"{model_name}-F16.gguf"

    if not dry_run:
        if not convert_script:
            raise RuntimeError(
                "Could not find `convert_hf_to_gguf.py`. Pass --llama-cpp-dir pointing to your llama.cpp checkout."
            )
        if any(q.upper() != "F16" for q in quants) and not quantize_bin:
            raise RuntimeError(
                "Could not find `llama-quantize`. Build llama.cpp or pass --llama-cpp-dir."
            )

    cmd_convert = [
        sys.executable,
        str(convert_script or "convert_hf_to_gguf.py"),
        str(merged_dir),
        "--outfile",
        str(f16_path),
        "--outtype",
        "f16",
    ]
    if dry_run:
        print("[dry-run]", " ".join(cmd_convert))
    else:
        print("[gguf] converting HF -> F16 GGUF ...")
        subprocess.run(cmd_convert, check=True)

    outputs: list[Path] = []
    for q in quants:
        q_upper = q.upper()
        if q_upper == "F16":
            outputs.append(f16_path)
            continue
        q_path = gguf_out_dir / f"{model_name}-{q_upper}.gguf"
        cmd_q = [str(quantize_bin or "llama-quantize"), str(f16_path), str(q_path), q_upper]
        if dry_run:
            print("[dry-run]", " ".join(cmd_q))
        else:
            print(f"[gguf] quantizing -> {q_path.name} ...")
            subprocess.run(cmd_q, check=True)
        outputs.append(q_path)

    if not keep_f16 and not dry_run and f16_path.exists() and all(q.upper() != "F16" for q in quants):
        f16_path.unlink()

    return outputs


def export_mlx(
    merged_dir: Path,
    mlx_out_dir: Path,
    bits: int = 4,
    group_size: int = 64,
    dry_run: bool = False,
) -> Path:
    """Convert merged HF checkpoint to quantized MLX weights for Apple Silicon."""
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm.convert",
        "--hf-path",
        str(merged_dir),
        "--mlx-path",
        str(mlx_out_dir),
        "-q",
        "--q-bits",
        str(bits),
        "--q-group-size",
        str(group_size),
    ]
    if dry_run:
        print("[dry-run]", " ".join(cmd))
        return mlx_out_dir

    mlx_out_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"[mlx] exporting {bits}-bit MLX weights -> {mlx_out_dir} ...")
    subprocess.run(cmd, check=True)
    return mlx_out_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge Knurl LoRAs and export GGUF (llama.cpp) and/or MLX (Apple Silicon) models."
    )
    parser.add_argument("--check-env", action="store_true", help="Print detected local export tools and exit.")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-Coder-7B-Instruct", help="Base HF model ID or path.")
    parser.add_argument(
        "--lora",
        type=Path,
        action="append",
        default=[],
        help="LoRA adapter directory to merge (may be passed multiple times in order: SFT then GRPO).",
    )
    parser.add_argument(
        "--merged-dir",
        type=Path,
        default=Path("dist/merged_16bit"),
        help="Merged 16-bit HF safetensors directory (input if --skip-merge, output otherwise).",
    )
    parser.add_argument("--skip-merge", action="store_true", help="Skip merging and use existing --merged-dir.")
    parser.add_argument("--model-name", type=str, default="Knurl-Rust-7B", help="Output filename prefix.")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")

    parser.add_argument("--gguf-dir", type=Path, default=None, help="Output directory for GGUF files.")
    parser.add_argument("--quants", nargs="+", default=["Q4_K_M", "Q8_0"], help="GGUF quantizations to build.")
    parser.add_argument("--llama-cpp-dir", type=Path, default=None, help="Path to llama.cpp repo/build.")
    parser.add_argument("--keep-f16", action="store_true", help="Keep intermediate F16 GGUF file.")

    parser.add_argument("--mlx-dir", type=Path, default=None, help="Output directory for Apple Silicon MLX weights.")
    parser.add_argument("--mlx-bits", type=int, default=4, help="MLX quantization bits (default: 4).")
    parser.add_argument("--mlx-group-size", type=int, default=64, help="MLX quantization group size.")

    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    args = parser.parse_args()

    if args.check_env:
        print(json.dumps(detect_export_tools(args.llama_cpp_dir), indent=2))
        return

    merged_dir = args.merged_dir
    if not args.skip_merge:
        if not args.lora:
            parser.error("Provide at least one --lora path, or pass --skip-merge with an existing --merged-dir.")
        merged_dir = merge_loras_to_hf(
            base_model=args.base_model,
            lora_paths=args.lora,
            merged_out_dir=args.merged_dir,
            dtype_str=args.dtype,
            dry_run=args.dry_run,
        )

    if args.gguf_dir is not None:
        outs = export_gguf(
            merged_dir=merged_dir,
            gguf_out_dir=args.gguf_dir,
            model_name=args.model_name,
            quants=args.quants,
            llama_cpp_dir=args.llama_cpp_dir,
            keep_f16=args.keep_f16,
            dry_run=args.dry_run,
        )
        print("GGUF outputs:", [str(p) for p in outs])

    if args.mlx_dir is not None:
        out_mlx = export_mlx(
            merged_dir=merged_dir,
            mlx_out_dir=args.mlx_dir,
            bits=args.mlx_bits,
            group_size=args.mlx_group_size,
            dry_run=args.dry_run,
        )
        print("MLX output:", str(out_mlx))


if __name__ == "__main__":
    main()
