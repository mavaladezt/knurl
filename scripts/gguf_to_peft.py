#!/usr/bin/env python3
"""Reconstruct a PEFT adapter tarball from a step-specific FP16/BF16/FP32 GGUF LoRA.

Uses a sibling reference PEFT tarball (e.g., final `*-lora.tar.gz`) for
`adapter_config.json`, tokenizer files, and exact PEFT key naming, while
replacing `adapter_model.safetensors` with the exact dequantized FP32 weights
from the target step `.gguf` file. Zero third-party dependencies.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import struct
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bake_lora_scale import parse as parse_gguf  # noqa: E402

GGUF_TO_PEFT_PROJ = {
    "ffn_down": "mlp.down_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
}

GGUF_TENSOR_RE = re.compile(r"^blk\.(\d+)\.([a-z0-9_]+)\.weight\.lora_([ab])$")


def gguf_name_to_peft_key(gguf_name: str, prefix: str) -> str:
    m = GGUF_TENSOR_RE.match(gguf_name)
    if not m:
        raise ValueError(f"Unsupported GGUF LoRA tensor name: {gguf_name}")
    layer_idx, gguf_proj, ab = m.groups()
    if gguf_proj not in GGUF_TO_PEFT_PROJ:
        raise ValueError(f"Unsupported GGUF projection: {gguf_proj} ({gguf_name})")
    peft_proj = GGUF_TO_PEFT_PROJ[gguf_proj]
    return f"{prefix}layers.{layer_idx}.{peft_proj}.lora_{ab.upper()}.weight"


def detect_peft_prefix(st_bytes: bytes) -> tuple[str, dict]:
    hlen = struct.unpack("<Q", st_bytes[:8])[0]
    hdr = json.loads(st_bytes[8 : 8 + hlen])
    sample_key = next(k for k in hdr if k != "__metadata__")
    idx = sample_key.index("layers.")
    return sample_key[:idx], hdr


def gguf_tensor_to_f32_bytes(data: bytes, start: int, end: int, dtype: int) -> bytes:
    raw = data[start:end]
    if dtype == 0:  # F32
        return raw
    if dtype == 1:  # F16
        n = len(raw) // 2
        vals = struct.unpack(f"<{n}e", raw)
        return struct.pack(f"<{n}f", *vals)
    if dtype == 30:  # BF16
        n = len(raw) // 2
        out = bytearray(n * 4)
        for i in range(n):
            out[4 * i + 2 : 4 * i + 4] = raw[2 * i : 2 * i + 2]
        return bytes(out)
    raise ValueError(f"Unsupported GGML dtype {dtype}")


def convert_gguf_to_peft_tar(
    gguf_path: Path,
    ref_tar_path: Path,
    out_tar_path: Path,
    out_dir_name: str | None = None,
) -> dict:
    gdata = gguf_path.read_bytes()
    gtensors = parse_gguf(gdata)

    ref_members: list[tuple[str, bytes]] = []
    ref_st_bytes: bytes | None = None
    ref_root: str | None = None
    with tarfile.open(ref_tar_path, "r:*") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            parts = Path(m.name).parts
            if ref_root is None and len(parts) >= 2:
                ref_root = parts[0]
            rel = "/".join(parts[1:]) if len(parts) >= 2 else m.name
            content = tf.extractfile(m).read()
            if rel == "adapter_model.safetensors":
                ref_st_bytes = content
            else:
                ref_members.append((rel, content))

    if ref_st_bytes is None:
        raise ValueError(f"No adapter_model.safetensors found in {ref_tar_path}")

    prefix, ref_hdr = detect_peft_prefix(ref_st_bytes)
    ref_keys = {k for k in ref_hdr if k != "__metadata__"}

    new_hdr: dict = {}
    if "__metadata__" in ref_hdr:
        new_hdr["__metadata__"] = dict(ref_hdr["__metadata__"])

    chunks: list[bytes] = []
    offset = 0
    converted_keys: set[str] = set()
    # Sort deterministically by PEFT key
    mapped = []
    for t in gtensors:
        pkey = gguf_name_to_peft_key(t.name, prefix)
        mapped.append((pkey, t))
    mapped.sort(key=lambda x: x[0])

    for pkey, t in mapped:
        if pkey not in ref_keys:
            raise ValueError(f"Mapped key {pkey} not present in reference PEFT header!")
        # GGUF shape is (ne0, ne1); PyTorch row-major shape is [ne1, ne0]
        expected_shape = list(reversed(t.shape))
        if ref_hdr[pkey]["shape"] != expected_shape:
            raise ValueError(
                f"Shape mismatch for {pkey}: GGUF->PEFT {expected_shape} vs ref {ref_hdr[pkey]['shape']}"
            )
        f32_bytes = gguf_tensor_to_f32_bytes(gdata, t.start, t.end, t.dtype)
        new_hdr[pkey] = {
            "dtype": "F32",
            "shape": expected_shape,
            "data_offsets": [offset, offset + len(f32_bytes)],
        }
        chunks.append(f32_bytes)
        offset += len(f32_bytes)
        converted_keys.add(pkey)

    if converted_keys != ref_keys:
        missing = ref_keys - converted_keys
        raise ValueError(f"Missing keys compared to reference PEFT: {sorted(missing)[:5]}")

    hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
    new_st_bytes = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks)

    root_name = out_dir_name or gguf_path.stem
    out_tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar_path, "w:gz") as out_tf:
        for rel, content in ref_members:
            ti = tarfile.TarInfo(name=f"{root_name}/{rel}")
            ti.size = len(content)
            out_tf.addfile(ti, io.BytesIO(content))
        ti = tarfile.TarInfo(name=f"{root_name}/adapter_model.safetensors")
        ti.size = len(new_st_bytes)
        out_tf.addfile(ti, io.BytesIO(new_st_bytes))

    return {
        "gguf": str(gguf_path),
        "ref_tar": str(ref_tar_path),
        "out_tar": str(out_tar_path),
        "tensors": len(converted_keys),
        "safetensors_bytes": len(new_st_bytes),
        "out_tar_sha256": hashlib.sha256(out_tar_path.read_bytes()).hexdigest(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert FP16/BF16/FP32 GGUF LoRA to exact PEFT tarball.")
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--ref-tar", type=Path, required=True)
    ap.add_argument("--out-tar", type=Path, required=True)
    ap.add_argument("--dir-name", type=str, default=None)
    args = ap.parse_args()
    info = convert_gguf_to_peft_tar(args.gguf, args.ref_tar, args.out_tar, args.dir_name)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
