import json
from collections import Counter

import pytest

from data.generate_agent_v2 import DATA, ERROR, audit, projects, read_rows, replay
from training.build_agent_v2_bundle import normalized, verify


def test_coverage_and_leakage():
    items = projects()
    held = read_rows(DATA / "eval_agent_v1.jsonl", 30)
    assert Counter(k for _, _, k in items) == {
        "clean": 602, "creation": 428, "failure": 340, "mismatch": 340}
    assert not any(audit(items, held)["eval_overlaps"].values())
    items[0][0].files["test_report.py"] = held[0]["files"]["test_report.py"]
    with pytest.raises(ValueError, match="overlap"):
        audit(items, held)


def test_live_replays_and_rejection():
    examples = {item[2]: item for item in projects()}
    for kind, item in examples.items():
        row = replay(item)
        verify(row, item)
        messages = row["messages"]
        assert messages[-1]["content"] == "Finished"
        assert len(messages[2::2]) <= 8
        assert any(m["content"] == ERROR for m in messages) == (kind == "mismatch")
        assert any("FAILED" in m["content"] for m in messages) == (kind == "failure")
        seen = set()
        for msg in messages[2::2]:
            call = json.loads(msg["content"].removeprefix("<tool_call>").removesuffix("</tool_call>"))
            if call["name"] == "read_file":
                seen.add(call["arguments"]["path"])
            if call["name"] == "edit_file":
                assert call["arguments"]["path"] in seen
        messages[2]["content"] *= 2
        with pytest.raises(ValueError, match="assistant"):
            verify(row, item)


def test_replay_ignores_only_elapsed_time():
    def result(line):
        return normalized({"messages": [dict(role="tool", name="run_tests", content=line)]})

    assert result("Ran 1 test in 0.001s") == result("Ran 1 test in 0.000s")
    assert result("Ran 1 test in 0.001s") != result("Ran 2 tests in 0.001s")
