"""Freeze release weights. --entries takes a JSON array with paths relative to that file."""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cli.knurl_router import AdapterRegistry, AdapterSpec, model_size
from cli.knurl_weights import inventory, verify_lock


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("models/manifest.json"))
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--base-model", "--base", type=Path)
    parser.add_argument("--base-size")
    parser.add_argument("--entries", "--adapters", type=Path)
    parser.add_argument("--sync-registry", type=Path)
    args = parser.parse_args(argv)
    path = args.manifest.resolve()
    root = path.parent
    if not (args.build or args.verify or args.sync_registry):
        parser.error("Choose --build, --verify or --sync-registry")
    try:
        if args.build:
            if not args.entries or not args.base_model:
                parser.error("--build requires --base-model and --entries")
            rows = json.loads(args.entries.read_text())
            if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
                parser.error("--entries requires a JSON array of adapter objects")
            base = os.path.relpath(args.base_model.resolve(), root)
            for row in rows:
                for key in ("source_adapter", "baked_adapter", "base_model"):
                    if key in row:
                        row[key] = os.path.relpath((args.entries.parent / row[key]).resolve(), root)
            doc = inventory(base, rows, root)
            root.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile("w", dir=root, delete=False) as tmp:
                json.dump(doc, tmp, indent=2)
                tmp.write("\n")
            try:
                os.link(tmp.name, path)  # Never replace an existing release.
            finally:
                Path(tmp.name).unlink()
        doc = verify_lock(path)
        target = args.sync_registry
        if target:
            if target.resolve() == path or target.suffix != ".json":
                parser.error("Use a separate .json registry")
            old = json.loads(target.read_text()) if target.exists() else {}
            size = model_size(root / doc["base_model"], args.base_size or old.get("base_size"))
            if old:
                missing = {a["pack_name"] for a in old["adapters"]} - {a["bit_id"] for a in doc["adapters"]}
                if missing or old["base_size"] != size:
                    parser.error("Registry has weights outside this release. Use a new registry path.")
            specs = [AdapterSpec(a["bit_id"], root / a["baked_adapter"], size, a["sha256"])
                     for a in doc["adapters"]]
            target.parent.mkdir(parents=True, exist_ok=True)
            AdapterRegistry(size, specs, old.get("n_parallel", 1)).save(target)
        print(f"Verified {len(doc['files'])} weights in {path}")
    except (KeyError, ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
