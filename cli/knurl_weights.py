"""Release inventory. Paths are relative to the lockfile unless absolute."""
import hashlib
import json
import math
import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=256)
def _digest(path, mtime_ns, size, ctime_ns):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(path, expected=None):
    path = Path(path).resolve()
    try:
        stat = path.stat()
        value = _digest(path, stat.st_mtime_ns, stat.st_size, stat.st_ctime_ns)
        if path.stat().st_ctime_ns != stat.st_ctime_ns:
            raise ValueError(f"Weight changed during verification: {path}")
    except OSError as exc:
        raise ValueError(f"Cannot verify weight {path}: {exc}") from exc
    if expected is not None and (not isinstance(expected, str) or value != expected.lower()):
        raise ValueError(f"SHA-256 mismatch for {path}")
    return dict(sha256=value, size_bytes=stat.st_size)


def inventory(base, entries, directory):
    from cli.knurl_router import PACKS

    def record(name):
        path = directory / name
        if path.suffix.lower() != ".gguf":
            raise ValueError(f"Expected GGUF: {path}")
        return dict(path=str(name), **fingerprint(path))

    files = {str(base): record(base)}
    adapters = {}
    for row in entries:
        bit = row["bit_id"]
        scale = row["scale"]
        if (bit not in PACKS or bit in adapters or type(scale) not in (int, float)
                or not math.isfinite(scale) or type(row["clean_room_verified"]) is not bool
                or not isinstance(row["training_revision"], str) or not row["training_revision"]
                or type(row["checkpoint"]) not in (str, int) or row["checkpoint"] == ""
                or row.get("base_model", str(base)) != str(base)):
            raise ValueError(f"Invalid or duplicate release entry: {bit}")
        for key in ("source_adapter", "baked_adapter"):
            name = row[key]
            files[name] = record(name)
        adapters[bit] = dict(row, base_model=str(base), **fingerprint(directory / row["baked_adapter"]))
    if not adapters:
        raise ValueError("No adapters")
    return dict(version=1, base_model=str(base), files=list(files.values()),
                adapters=list(adapters.values()))


def verify_lock(path):
    path = Path(path)
    try:
        doc = json.loads(path.read_text())
        for file in doc["files"]:
            fingerprint(path.parent / file["path"], file["sha256"])
        expected = inventory(doc["base_model"], doc["adapters"], path.parent)
    except (KeyError, TypeError, OSError, AttributeError) as exc:
        raise ValueError(f"Invalid weight manifest {path}: {exc}") from exc
    if doc != expected:
        raise ValueError(f"Release metadata or SHA-256 mismatch in {path}")
    return doc


KNURL_ROOT = Path(__file__).resolve().parents[1]


def _in_knurl_checkout(checkout_root: Path | None = None) -> bool:
    root = (checkout_root or KNURL_ROOT).resolve()
    try:
        return Path.cwd().resolve().is_relative_to(root) and (
            (root / "cli" / "releases" / "v1.json").is_file() or (root / "knurl_blueprint.md").is_file()
        )
    except OSError:
        return False


def configured_lock(checkout_root: Path | None = None):
    name = os.getenv("KNURL_WEIGHT_MANIFEST")
    if name:
        path = Path(name)
        return path, verify_lock(path)
    if not _in_knurl_checkout(checkout_root):
        return None, None
    path = Path("models/manifest.json")
    if path.is_file():
        return path, verify_lock(path)
    return None, None
