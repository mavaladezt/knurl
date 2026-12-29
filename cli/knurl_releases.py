"""Canonical packaged release inventory loader (`cli/releases/v1.json`)."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

RELEASE_PATH = Path(__file__).resolve().parent / "releases" / "v1.json"


@lru_cache(maxsize=4)
def load_release(path: Path = RELEASE_PATH) -> dict[str, Any]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("schema_version") != 1 or not isinstance(doc.get("tiers"), dict):
        raise ValueError(f"Invalid release inventory: {path}")
    return doc


def shipping_tiers() -> tuple[str, ...]:
    doc = load_release()
    return tuple(
        name for name, spec in doc["tiers"].items()
        if isinstance(spec, dict) and spec.get("status") == "shipping"
    )


def tier_release(tier: str) -> dict[str, Any]:
    doc = load_release()
    if tier not in doc["tiers"]:
        raise ValueError(f"Unknown release tier {tier!r}")
    return doc["tiers"][tier]


def build_pull_tiers() -> dict[str, dict[str, Any]]:
    """Build `knurl_pull.TIERS` specs backed by pinned release metadata."""
    doc = load_release()
    tiers: dict[str, dict[str, Any]] = {}
    env_map = {
        "nano": "KNURL_HF_NANO_REPO",
        "bolt": "KNURL_HF_BOLT_REPO",
    }
    for name, meta in doc["tiers"].items():
        base = meta["base_model"]
        draft = meta.get("draft_model")
        default_repo = meta["hf_repo"]
        env_var = env_map.get(name)
        repo = os.getenv(env_var, default_repo) if env_var else default_repo
        entry: dict[str, Any] = {
            "base_size": meta["base_size"],
            "hf_repo": repo,
            "official_hf_repo": default_repo,
            "hf_revision": meta.get("hf_revision", "main"),
            "manifest": meta["manifest"],
            "manifest_sha256": meta.get("manifest_sha256"),
            "base_repo": base["repo"],
            "base_file": base["filename"],
            "base_revision": base["revision"],
            "base_size_bytes": base["size_bytes"],
            "base_sha256": base["sha256"],
            "adapters": meta["adapters"],
        }
        if isinstance(draft, dict):
            entry.update({
                "draft_repo": draft["repo"],
                "draft_file": draft["filename"],
                "draft_revision": draft["revision"],
                "draft_size_bytes": draft["size_bytes"],
                "draft_sha256": draft["sha256"],
            })
        tiers[name] = entry
    return tiers
