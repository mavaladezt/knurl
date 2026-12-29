"""TS v3 curriculum and production gates, without requiring Node."""
import json
import sys
import tarfile

import pytest

from data import generate_train_ts_v3_extra as extra
from training import build_ts_v2_dataset as builder


def test_curriculum():
    single, multi = extra.build_single_candidates(), extra.build_multifile_candidates()
    assert (len(single), len(multi)) == (260, 120)
    assert len({r["family_id"] for r in single + multi}) == 19
    assert all(r["verified"] is False for r in single + multi)
    report = extra.audit(single, multi)
    assert report["overlaps"] == 0 and sum(report["eval_counts"].values()) == 155
    with pytest.raises(ValueError, match="Training overlap"):
        extra.audit([dict(single[0], family_id="offsetToken")], multi)
    locked = json.loads((extra.DATA / "eval_ts_exercism_v1.jsonl").read_text().splitlines()[0])
    with pytest.raises(SystemExit, match="evaluation overlap"):
        extra.audit([dict(single[0], test_code=locked["test_code"])], multi)


def test_v3_bundle(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    for path in extra.DATA.glob("eval_ts_*.jsonl"):
        (data / path.name).symlink_to(path)
    (tmp_path / "training").symlink_to(builder.ROOT / "training")
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["build", "--version", "v3", "--long-context-ratio", "0"])

    def write(name, task):
        (data / name).write_text(json.dumps(dict(task, compiler_error="fixture")) + "\n")

    single = extra.build_single_candidates()[0]
    write(extra.OUTPUTS[0], single)
    with pytest.raises(SystemExit, match="skip-verify"):
        builder.main()

    write(extra.OUTPUTS[0], dict(single, verified=True))
    write(extra.OUTPUTS[1], dict(extra.build_multifile_candidates()[0], verified=True))
    for suffix, task in zip(("exercism_v1", "v2_single", "single_v1", "v2_multifile", "multifile_v1"),
                            extra.base.build_single_candidates()[::20][:3]
                            + extra.base.build_multifile_candidates()[::20][:2]):
        write(f"train_ts_{suffix}.jsonl", task)
    builder.main()
    summary = json.loads((data / "ts_v3_summary.json").read_text())
    assert summary["total_rows"] == 7 and summary["leakage_audit"]["overlaps"] == 0
    with tarfile.open(tmp_path / "dist/knurl_ts_v3_bundle.tar.gz") as bundle:
        assert {"ts_v3_train.jsonl", "ts_v3_val.jsonl", "ts_v3_summary.json"} <= set(bundle.getnames())
