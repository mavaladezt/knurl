"""Build and strictly validate `site/benchmarks.json` (Schema v2) from tracked receipts.

Usage:
  python scripts/update_site_benchmarks.py --build
  python scripts/update_site_benchmarks.py --validate
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE_PATH = ROOT / "cli/releases/v1.json"
SITE_RELEASE_PATH = ROOT / "site/release.json"
RECEIPTS_DIR = ROOT / "receipts/v1"
SITE_RECEIPTS_DIR = ROOT / "site/receipts/v1"
SITE_BENCHMARKS = ROOT / "site/benchmarks.json"

HEX64 = re.compile(r"^[0-9a-f]{64}$")
EXPECTED_BENCHMARK_IDS = (
    "nano-diff-v2",
    "nano-jvm-v1",
    "nano-zig-v1",
    "nano-openclaw-ood",
    "nano-agent-v1",
    "nano-rattle-v2",
    "bolt-diff-v2",
    "bolt-zig-v1",
    "bolt-rattle-v2",
    "bolt-agent-v1",
    "bolt-hermes-id",
    "bolt-hermes-ood",
    "bolt-openclaw-id",
    "bolt-openclaw-ood",
    "bolt-sql-v1",
    "bolt-bird-sealed",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_receipt(raw: bytes, doc: dict, release: dict) -> dict:
    tier = doc["tier"]
    bit = doc["bit"]
    if tier not in release["tiers"]:
        raise ValueError(f"Unknown tier {tier!r} in receipt {doc.get('id')}")
    tier_spec = release["tiers"][tier]
    adapters = {a["bit_id"]: a["sha256"] for a in tier_spec["adapters"]}
    if bit not in adapters:
        raise ValueError(f"Bit {bit!r} is not a shipping adapter for {tier}")
    if doc["adapter_sha256"] != adapters[bit]:
        raise ValueError(f"Adapter SHA-256 mismatch in receipt {doc['id']}")
    n = doc["n"]
    if type(n) is not int or n <= 0:
        raise ValueError(f"Invalid task count n={n!r} in {doc['id']}")
    for side in ("stock", "knurl"):
        s = doc[side]
        passed = s["passed"]
        if type(passed) is not int or not 0 <= passed <= n:
            raise ValueError(f"Invalid {side}.passed={passed!r} in {doc['id']}")
        expected_pct = round(passed * 100.0 / n, 1)
        if round(float(s["pct"]), 1) != expected_pct:
            raise ValueError(f"Pct mismatch for {doc['id']}.{side}: {s['pct']} != {expected_pct}")
    for side, key in (("knurl", "knurl_outcomes"), ("stock", "stock_outcomes")):
        if key in doc:
            outcomes = doc[key]
            if not isinstance(outcomes, list) or len(outcomes) != n:
                raise ValueError(f"Invalid {key} length in {doc['id']}")
            got_passed = sum(1 for item in outcomes if isinstance(item, dict) and item.get("passed") is True)
            if got_passed != doc[side]["passed"]:
                raise ValueError(
                    f"Outcome sum mismatch for {doc['id']}.{key}: {got_passed} != {doc[side]['passed']}"
                )
    rerun = doc.get("rerun", "")
    parts = rerun.split() if isinstance(rerun, str) else []
    if len(parts) < 2 or parts[0] != "python" or not (ROOT / parts[1]).is_file():
        raise ValueError(f"Rerun script missing or invalid in {doc['id']}: {rerun!r}")
    if doc["split"] not in ("public", "sealed", "heldout_cross_family", "heldout_questions", "selected-on"):
        raise ValueError(f"Invalid split {doc['split']!r} in {doc['id']}")
    if doc["selection"] not in ("none", "best-of-3"):
        raise ValueError(f"Invalid selection {doc['selection']!r} in {doc['id']}")
    if doc["routing"] not in ("direct", "gateway_auto"):
        raise ValueError(f"Invalid routing {doc['routing']!r} in {doc['id']}")

    row = {
        "id": doc["id"],
        "tier": tier,
        "bit": bit,
        "suite": doc["suite"],
        "label": doc["label"],
        "n": n,
        "protocol": doc["protocol"],
        "hardware": doc["hardware"],
        "split": doc["split"],
        "selection": doc["selection"],
        "routing": doc["routing"],
        "stock": doc["stock"],
        "knurl": doc["knurl"],
        "opponents": doc.get("opponents", {}),
        "adapter_sha256": doc["adapter_sha256"],
        "receipt": f"/receipts/v1/{doc['id']}.json",
        "receipt_sha256": sha256_bytes(raw),
        "rerun": doc["rerun"],
    }
    for opt in ("metric", "selection_note", "supersedes"):
        if opt in doc:
            row[opt] = doc[opt]
    return row


def build_document(
    *,
    release_path: Path = RELEASE_PATH,
    receipts_dir: Path = RECEIPTS_DIR,
    updated_utc: str | None = None,
) -> dict:
    release_raw = release_path.read_bytes()
    release = json.loads(release_raw)
    rows = []
    for bid in EXPECTED_BENCHMARK_IDS:
        rpath = receipts_dir / f"{bid}.json"
        raw = rpath.read_bytes()
        doc = json.loads(raw)
        if doc.get("id") != bid:
            raise ValueError(f"Receipt ID mismatch in {rpath}")
        rows.append(_check_receipt(raw, doc, release))

    hw_path = receipts_dir / "hardware-speed.json"
    hw_raw = hw_path.read_bytes()
    hw_doc = json.loads(hw_raw)
    if set(hw_doc.get("platforms", {})) != {"m5", "m4", "rtx5070ti", "rx6900xt"}:
        raise ValueError("hardware-speed.json must define m5, m4, rtx5070ti, rx6900xt")

    gw_path = receipts_dir / "gateway-auto.json"
    gw_section = None
    if gw_path.is_file():
        gw_raw = gw_path.read_bytes()
        gw_doc = json.loads(gw_raw)
        gw_suites = []
        for s in gw_doc.get("suites", []):
            outs = s.get("outcomes", [])
            if len(outs) != s["n"]:
                raise ValueError(f"Invalid outcomes length in gateway-auto {s['id']}")
            got = sum(1 for o in outs if o.get("passed") is True)
            if got != s["auto_passed"]:
                raise ValueError(f"Outcome sum mismatch in gateway-auto {s['id']}: {got} != {s['auto_passed']}")
            if round(got * 100.0 / s["n"], 1) != round(float(s["auto_pct"]), 1):
                raise ValueError(f"Pct mismatch in gateway-auto {s['id']}")
            gw_suites.append({k: v for k, v in s.items() if k != "outcomes"})
        gw_section = {
            "receipt": "/receipts/v1/gateway-auto.json",
            "receipt_sha256": sha256_bytes(gw_raw),
            "date_utc": gw_doc["date_utc"],
            "hardware": gw_doc["hardware"],
            "protocol": gw_doc["protocol"],
            "total_tasks": gw_doc["total_tasks"],
            "suites": gw_suites,
        }

    return {
        "schema_version": 2,
        "release_id": release["release_id"],
        "cli_version": release["cli_version"],
        "release_sha256": sha256_bytes(release_raw),
        "updated_utc": updated_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tiers": {
            tier: {
                "label": spec["label"],
                "base_model": spec["base_model"]["filename"],
                "base_sha256": spec["base_model"]["sha256"],
                "draft_model": spec["draft_model"]["filename"] if spec.get("draft_model") else None,
                "tuned_packs": spec["tuned_packs"],
                "stock_routed_packs": spec["stock_routed_packs"],
                "context_sizes": spec["context_sizes"],
                "manifest_sha256": spec["manifest_sha256"],
            }
            for tier, spec in release["tiers"].items()
        },
        "mcp_token_budget": {
            "schema_tokens": 212,
            "typical_receipt_tokens": 105,
            "estimator": "cli.knurl_mcp.estimate_tokens (conservative char/4 + punctuation; ~143 cl100k_base)",
            "source": "cli/knurl_mcp.py",
        },
        "contamination_audit": {
            "excluded": "Aider Polyglot",
            "reason": "Exercism training overlap",
            "go": "23/39",
            "python": "8/34",
        },
        "benchmarks": rows,
        **({"gateway_auto": gw_section} if gw_section is not None else {}),
        "hardware": {
            "receipt": "/receipts/v1/hardware-speed.json",
            "receipt_sha256": sha256_bytes(hw_raw),
            "platforms": hw_doc["platforms"],
        },
        "demo": {
            "hardware": "Apple M4 (24 GB, 0 MB swap delta)",
            "repos": ["pallets/itsdangerous", "vercel/ms"],
            "note": (
                "Recorded M4 walkthroughs where Knurl finished ahead (Bolt on surgical edits, "
                "Nano on multi-step debugging). On the mirror pairings over the same two repos, "
                "Bolt solved 2 of 2 debugging tasks in two reruns through the default knurl up "
                "gateway using OpenAI tools (36.9 s vs 72.4 s gateway base / 74.6 s stock; an "
                "earlier raw XML run solved 1 of 2), while Nano solved 1 of 2 surgical edits "
                "(missed ms) versus 2 of 2 for stock."
            ),
        },
    }


def validate(
    doc: dict,
    *,
    release_path: Path = RELEASE_PATH,
    receipts_dir: Path = RECEIPTS_DIR,
    check_mirrors: bool = True,
) -> None:
    if doc.get("schema_version") != 2:
        raise ValueError(f"Expected schema_version 2, got {doc.get('schema_version')!r}")
    stamp = doc.get("updated_utc")
    if not isinstance(stamp, str) or not stamp.endswith("Z"):
        raise ValueError("Expected UTC timestamp ending with Z")
    datetime.fromisoformat(stamp[:-1] + "+00:00")

    expected = build_document(
        release_path=release_path,
        receipts_dir=receipts_dir,
        updated_utc=stamp,
    )
    if json.dumps(expected, sort_keys=True) != json.dumps(doc, sort_keys=True):
        raise ValueError("benchmarks.json does not match recomputed receipts and release inventory")

    if check_mirrors:
        if SITE_RELEASE_PATH.read_bytes() != release_path.read_bytes():
            raise ValueError("site/release.json disagrees with cli/releases/v1.json")
        mirror_ids = [*EXPECTED_BENCHMARK_IDS, "hardware-speed"]
        if (receipts_dir / "gateway-auto.json").is_file():
            mirror_ids.append("gateway-auto")
        for bid in mirror_ids:
            src = receipts_dir / f"{bid}.json"
            dst = SITE_RECEIPTS_DIR / f"{bid}.json"
            if not dst.is_file() or dst.read_bytes() != src.read_bytes():
                raise ValueError(f"site/receipts/v1/{bid}.json disagrees with receipts/v1/{bid}.json")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Rebuild benchmarks.json from receipts")
    parser.add_argument("--validate", action="store_true", help="Recompute and validate benchmarks.json")
    parser.add_argument("--release", type=Path, default=RELEASE_PATH)
    parser.add_argument("--receipts", type=Path, default=RECEIPTS_DIR)
    parser.add_argument("--output", type=Path, default=SITE_BENCHMARKS)
    parser.add_argument("--no-mirror-check", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.validate and not args.build:
            doc = json.loads(args.output.read_text(encoding="utf-8"))
            validate(
                doc,
                release_path=args.release,
                receipts_dir=args.receipts,
                check_mirrors=not args.no_mirror_check and args.release == RELEASE_PATH,
            )
            return 0
        if args.build and not args.validate:
            doc = build_document(release_path=args.release, receipts_dir=args.receipts)
            validate(
                doc,
                release_path=args.release,
                receipts_dir=args.receipts,
                check_mirrors=False,
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=args.output.parent, mode="w", delete=False, encoding="utf-8") as f:
                json.dump(doc, f, indent=2, ensure_ascii=False)
                f.write("\n")
                tmp = Path(f.name)
            tmp.chmod(0o644)
            tmp.replace(args.output)
            return 0
        parser.error("Specify exactly one of --build or --validate")
    except (ValueError, OSError, TypeError, KeyError, AttributeError) as exc:
        parser.error(str(exc))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
