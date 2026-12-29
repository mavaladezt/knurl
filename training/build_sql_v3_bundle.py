"""Build combined Knurl SQL-v3 bundle (Knurl SQL repair/v2 + clean-room wide-schema multi-table text-to-SQL)."""
from __future__ import annotations

import hashlib
import json
import random
import tarfile
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SQL_V2_BUNDLE = REPO_ROOT / "dist/knurl_sql_v2_bundle.tar.gz"
WIDE_JSONL = REPO_ROOT / "data/train_sql_v3_wide.jsonl"
OUT_BUNDLE = REPO_ROOT / "dist/knurl_sql_v3_bundle.tar.gz"
OUT_SUMMARY = REPO_ROOT / "data/sql_v3_summary.json"
FORBIDDEN_BIRD = (
    "california_schools",
    "card_games",
    "codebase_community",
    "debit_card_specializing",
    "european_football_2",
    "financial",
    "formula_1",
    "student_club",
    "superhero",
    "thrombosis_prediction",
    "toxicology",
)


def load_tar_jsonl(tar_path: Path, member: str) -> list[dict]:
    with tarfile.open(tar_path, "r:gz") as tf:
        f = tf.extractfile(member)
        assert f is not None, f"Missing {member} in {tar_path}"
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    rng = random.Random(20261221)
    v2_train = load_tar_jsonl(SQL_V2_BUNDLE, "sql_v2_train.jsonl")
    v2_val = load_tar_jsonl(SQL_V2_BUNDLE, "sql_v2_val.jsonl")
    wide_rows = [json.loads(line) for line in WIDE_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Split wide_rows by db_domain holdout for val (keep 1 domain's 52 queries or 4 queries/domain = 48 val, 576 train)
    by_dom: dict[str, list[dict]] = {}
    for r in wide_rows:
        by_dom.setdefault(r["db_domain"], []).append(r)
    wide_train, wide_val = [], []
    for dom in sorted(by_dom):
        items = list(by_dom[dom])
        rng.shuffle(items)
        wide_val.extend(items[:4])
        wide_train.extend(items[4:])

    # Keep balanced mix: ~900 sql_v2 repair/v2 + 576 wide-schema multi-table text-to-SQL = 1,476 train
    rng.shuffle(v2_train)
    train_rows = v2_train[:900] + wide_train
    val_rows = v2_val[:60] + wide_val
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    # Deduplicate & fail-closed BIRD DB name check
    seen: set[str] = set()
    clean_train, clean_val = [], []
    for split_in, split_out in ((train_rows, clean_train), (val_rows, clean_val)):
        for r in split_in:
            blob = json.dumps(r["messages"], sort_keys=True)
            low = blob.lower()
            for fb in FORBIDDEN_BIRD:
                assert fb not in low, f"Forbidden BIRD domain {fb} found in {r.get('task_id')}"
            h = hashlib.sha256(blob.encode()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            split_out.append(r)

    summary = {
        "bundle": OUT_BUNDLE.name,
        "train_rows": len(clean_train),
        "val_rows": len(clean_val),
        "train_wide_rows": sum(1 for r in clean_train if "db_domain" in r),
        "train_v2_rows": sum(1 for r in clean_train if "db_domain" not in r),
        "val_wide_rows": sum(1 for r in clean_val if "db_domain" in r),
        "val_v2_rows": sum(1 for r in clean_val if "db_domain" not in r),
        "wide_categories": dict(Counter(r["category"] for r in clean_train if "db_domain" in r).most_common()),
        "forbidden_bird_hits": 0,
    }

    tmp_dir = REPO_ROOT / "data/_sql_v3_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tr_p = tmp_dir / "sql_v3_train.jsonl"
    va_p = tmp_dir / "sql_v3_val.jsonl"
    sm_p = tmp_dir / "sql_v3_summary.json"
    tr_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in clean_train) + "\n", encoding="utf-8")
    va_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in clean_val) + "\n", encoding="utf-8")
    sm_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    with tarfile.open(OUT_BUNDLE, "w:gz") as tf:
        tf.add(tr_p, arcname="sql_v3_train.jsonl")
        tf.add(va_p, arcname="sql_v3_val.jsonl")
        tf.add(sm_p, arcname="sql_v3_summary.json")

    for p in (tr_p, va_p, sm_p):
        p.unlink()
    tmp_dir.rmdir()
    print(json.dumps(summary, indent=2))
    print(f"Wrote: {OUT_BUNDLE} ({OUT_BUNDLE.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
