#!/usr/bin/env python3
"""Bake a float32 scale into the B matrices of a little-endian GGUF v3 adapter."""

import argparse
import hashlib
import math
import struct
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

# GGML type IDs. BF16 is stored as the upper half of a float32.
FORMATS = {0: struct.Struct("<f"), 1: struct.Struct("<e"), 30: struct.Struct("<H")}
META_WIDTH = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple[int, ...]
    dtype: int
    start: int
    end: int


def parse(data):
    pos = 0

    def take(size):
        nonlocal pos
        pos += size
        if pos > len(data):
            raise ValueError("truncated GGUF")
        return data[pos - size:pos]

    def uint(size=4):
        return int.from_bytes(take(size), "little")

    def string():
        return take(uint(8)).decode("utf-8")

    def skip(kind, count=1):
        if kind == 8:
            for _ in range(count):
                take(uint(8))
        elif kind == 9:
            for _ in range(count):
                skip(uint(), uint(8))
        elif kind in META_WIDTH:
            take(count * META_WIDTH[kind])
        else:
            raise ValueError(f"unknown metadata type {kind}")

    if take(4) != b"GGUF" or uint() != 3:
        raise ValueError("expected little-endian GGUF v3")
    count, keys = uint(8), uint(8)
    alignment = 32
    for _ in range(keys):
        key, kind = string(), uint()
        if key == "general.alignment":
            alignment = uint()
            if kind != 4 or not alignment or alignment & (alignment - 1):
                raise ValueError("invalid GGUF alignment")
        else:
            skip(kind)

    entries = {}
    for _ in range(count):
        name, rank = string(), uint()
        if name in entries or not 1 <= rank <= 4:
            raise ValueError(f"duplicate name or invalid rank for {name}")
        shape = tuple(uint(8) for _ in range(rank))
        dtype, offset = uint(), uint(8)
        if dtype not in FORMATS or not all(shape) or offset % alignment:
            raise ValueError(f"invalid dimensions, alignment or unsupported dtype {dtype} for {name}")
        entries[name] = shape, dtype, offset

    base = (pos + alignment - 1) // alignment * alignment
    tensors = []
    for name, (shape, dtype, offset) in entries.items():
        start = base + offset
        end = start + math.prod(shape) * FORMATS[dtype].size
        if end > len(data):
            raise ValueError(f"truncated tensor {name}")
        tensors.append(Tensor(name, shape, dtype, start, end))
    tensors.sort(key=lambda t: t.start)
    if any(a.end > b.start for a, b in zip(tensors, tensors[1:])):
        raise ValueError("overlapping tensors")
    a_names = {n[:-1] for n in entries if n.endswith(".lora_a")}
    b_names = {n[:-1] for n in entries if n.endswith(".lora_b")}
    if not b_names or a_names != b_names:
        raise ValueError("expected paired .lora_a and .lora_b tensors")
    return tensors


def f32(value):
    return FORMATS[0].unpack(FORMATS[0].pack(value))[0]


def scaler(scale):
    # Cache by raw bytes so +0 and -0 stay distinct.
    @lru_cache(maxsize=131072)
    def convert(dtype, raw):
        fmt = FORMATS[dtype]
        x = FORMATS[0].unpack(b"\0\0" + raw)[0] if dtype == 30 else fmt.unpack(raw)[0]
        y = f32(x * scale)
        if not math.isfinite(y):
            raise ValueError("non-finite scaled weight")
        if dtype == 30:
            bits = int.from_bytes(FORMATS[0].pack(y), "little")
            # Round to nearest BF16, breaking ties toward an even low bit.
            high = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
            if high & 0x7fff == 0x7f80:
                raise ValueError("BF16 overflow")
            return fmt.pack(high)
        return fmt.pack(y)

    def transform(t, data):
        width = FORMATS[t.dtype].size
        return b"".join(convert(t.dtype, data[i:i + width])
                        for i in range(t.start, t.end, width))

    return transform


def verify(src, dst, tensors, scale):
    if len(src) != len(dst) or parse(dst) != tensors:
        raise ValueError("file size or tensor directory changed")
    expected = scaler(scale)
    cursor = pairs = 0
    max_rel = normal_rel = underflows = 0
    for t in tensors:
        if not t.name.endswith(".lora_b"):
            continue
        if src[cursor:t.start] != dst[cursor:t.start]:
            raise ValueError(f"non-B bytes changed before {t.name}")
        actual = dst[t.start:t.end]
        if actual != expected(t, src):
            raise ValueError(f"incorrectly rounded B weights in {t.name}")
        if t.dtype == 1:
            # Relative error is unbounded near zero. Check exact rounding above
            # for subnormals and apply the relative bound to normal products.
            for (x,), (y,) in zip(struct.iter_unpack("<e", src[t.start:t.end]),
                                  struct.iter_unpack("<e", actual)):
                product = x * scale  # F16 times F32 is exact in Python double.
                if product:
                    err = abs(y - product) / abs(product)
                    max_rel = max(max_rel, err)
                    underflows += y == 0
                    if abs(product) >= 2 ** -14:
                        normal_rel = max(normal_rel, err)
        cursor = t.end
        pairs += 1
    if src[cursor:] != dst[cursor:]:
        raise ValueError("non-B bytes changed after last B tensor")
    if normal_rel >= 1e-3:
        raise ValueError(f"FP16 normal relative error {normal_rel} exceeds tolerance")
    print(f"PASS: {len(tensors)} tensors, {len(dst)} bytes, directory and non-B bytes identical")
    print(f"A: {pairs} bit-identical (max_abs_diff=0), B: {pairs} correctly rounded (max_rel_err vs rounded=0)")
    print(f"FP16 max_rel_err vs unrounded: normal={normal_rel:.6g}, all={max_rel:.6g}, rounded to zero={underflows}")
    print(f"SHA-256: {hashlib.sha256(dst).hexdigest()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--verify", action="store_true", help="check output bytes and print SHA-256")
    args = parser.parse_args()
    try:
        scale = f32(args.scale)
        if not math.isfinite(scale) or (args.scale and not scale):
            raise ValueError("scale must be finite and representable in float32")
        if args.out.exists() and args.source.samefile(args.out):
            raise ValueError("input and output must be different files")
        src = args.source.read_bytes()
        tensors = parse(src)
        transform = scaler(scale)
        # Publish only after all writes and optional verification succeed.
        with tempfile.TemporaryDirectory(dir=args.out.parent) as folder:
            tmp = Path(folder) / "adapter.gguf"
            with tmp.open("wb") as out:
                out.write(src)
                for t in tensors:
                    if t.name.endswith(".lora_b"):
                        out.seek(t.start)
                        out.write(transform(t, src))
            if args.verify:
                verify(src, tmp.read_bytes(), tensors, scale)
            tmp.replace(args.out)
        print(f"Wrote {args.out} (scale={args.scale})")
    except (OSError, ValueError, OverflowError, struct.error, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
