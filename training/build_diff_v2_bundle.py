"""Package audited training and validation chats. Never ship evaluation rows."""

import gzip
import hashlib
import io
import json
import sys
import tarfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))
from data.generate_diff_v2 import POOLS, audit, dataset
from verifier.diff_sandbox import parse_patch


def sha256(body):
    return hashlib.sha256(body).hexdigest()


def manifest(files):
    return "".join(f"{sha256(body)}  {name}\n" for name, body in files.items()).encode()


def main():
    splits = {
        split: [json.loads(line) for line in (DATA / f"{split}_diff_v2.jsonl").read_text().splitlines()]
        for split in POOLS
    }
    summary = {"overlap": audit(splits)}
    if splits != dataset():
        raise ValueError("dataset differs from generator, regenerate before packaging")
    files = {}
    for split, rows in splits.items():
        summary[split] = {
            "count": len(rows),
            "families": len({r["family_id"] for r in rows}),
            "languages": Counter(r["language"] for r in rows),
            "hunks": Counter(len(parse_patch(r["reference_patch"])) for r in rows),
        }
        if split != "eval":
            files[f"data/diff_v2_{split}.jsonl"] = "".join(
                json.dumps({"messages": r["messages"]}) + "\n" for r in rows
            ).encode()
    files["data/diff_v2_summary.json"] = (json.dumps(summary, indent=2) + "\n").encode()
    files["data/SHA256SUMS"] = manifest(files)
    bundle = ROOT / "dist/knurl_diff_v2_bundle.tar.gz"
    bundle.parent.mkdir(exist_ok=True)
    with gzip.GzipFile(bundle, "wb", mtime=0) as stream:
        with tarfile.open(fileobj=stream, mode="w") as archive:
            for name, body in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(body)
                archive.addfile(info, io.BytesIO(body))
    checksum = manifest({bundle.name: bundle.read_bytes()})
    bundle.with_name(bundle.name + ".sha256").write_bytes(checksum)
    print(summary)
    print(checksum.decode().strip())


if __name__ == "__main__":
    main()
