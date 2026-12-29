"""Tests for the canonical release inventory (`cli/releases/v1.json`) and site mirror."""
from __future__ import annotations

import json
import re
from pathlib import Path

from cli import __version__, knurl_pull as pull, knurl_releases as releases, knurl_router as router

REPO_ROOT = Path(__file__).resolve().parents[1]
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")


def test_release_inventory_structure_and_site_mirror():
    doc = releases.load_release()
    assert doc["schema_version"] == 1
    assert doc["cli_version"] == __version__
    assert releases.shipping_tiers() == ("nano", "bolt")

    site_copy = json.loads((REPO_ROOT / "site" / "release.json").read_text(encoding="utf-8"))
    assert site_copy == doc

    for tier in ("nano", "bolt"):
        spec = doc["tiers"][tier]
        assert HEX40.match(spec["hf_revision"])
        assert HEX64.match(spec["manifest_sha256"])
        base = spec["base_model"]
        assert HEX40.match(base["revision"])
        assert HEX64.match(base["sha256"])
        assert base["size_bytes"] > 1_000_000_000
        assert len(spec["adapters"]) == 7
        assert spec["tuned_packs"] == [a["bit_id"] for a in spec["adapters"]]
        assert set(spec["tuned_packs"]).isdisjoint(spec["stock_routed_packs"])
        assert set(spec["tuned_packs"]) | set(spec["stock_routed_packs"]) <= set(router.PACKS)
        for adapter in spec["adapters"]:
            assert HEX64.match(adapter["sha256"])
            assert adapter["size_bytes"] > 1_000_000
            assert adapter["filename"].endswith(".gguf")

    draft = doc["tiers"]["nano"]["draft_model"]
    assert draft is not None and HEX40.match(draft["revision"]) and HEX64.match(draft["sha256"])
    assert doc["tiers"]["bolt"]["draft_model"] is None


def test_pull_tiers_use_pinned_revisions_and_hashes(tmp_path):
    for tier in ("nano", "bolt"):
        plan = pull.pull_tier(tier, tmp_path, include_base=True, dry_run=True)
        rev = pull.TIERS[tier]["base_revision"]
        assert f"/resolve/{rev}/" in plan["base_model"]["url"]
        assert plan["base_model"]["sha256"] == pull.TIERS[tier]["base_sha256"]
        assert plan["base_model"]["size_bytes"] == pull.TIERS[tier]["base_size_bytes"]
        adapter_rev = pull.TIERS[tier]["hf_revision"]
        assert HEX40.match(adapter_rev)
        assert f"/resolve/{adapter_rev}/" in plan["manifest_url"]
    nano_plan = pull.pull_tier("nano", tmp_path, include_base=True, dry_run=True)
    draft_rev = pull.TIERS["nano"]["draft_revision"]
    assert f"/resolve/{draft_rev}/" in nano_plan["draft_model"]["url"]
    assert nano_plan["draft_model"]["sha256"] == pull.TIERS["nano"]["draft_sha256"]
