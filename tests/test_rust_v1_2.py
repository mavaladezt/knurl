from collections import Counter

import pytest

from data.generate_train_rust_v1_1 import build as build_previous
from data.generate_train_rust_v1_2_extra import audit, build


def test_rust12_expansion():
    rows = list(build())
    report = audit(rows)
    assert report["overlaps"] == 0
    assert sorted(report["eval_counts"].values()) == [30, 156, 165]
    assert report["categories"] == {
        "serde_error_crates": 120, "hard_rust_patterns": 120,
        "tokio_async": 75, "cross_file_async_tokio": 45,
    }
    families = Counter(r["family_id"] for r in rows)
    assert "" not in families and len(families) == report["families"] == 24
    assert set(families.values()) == {15}
    assert all(r["verified"] is False for r in rows)
    with pytest.raises(ValueError, match="unverified preview"):
        audit(rows, production=True)


def test_rust12_rejects_reused_skeleton():
    rows = list(build())
    rows[0]["broken_code"] = next(build_previous())["reference_solution"]
    with pytest.raises(ValueError, match="structure overlap"):
        audit(rows)
