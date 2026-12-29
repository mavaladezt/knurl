import json

import httpx
import pytest

from cli.knurl_router import AdapterRegistry, AdapterSpec
from eval import run_repo_integration as repo


@pytest.fixture
def task(tmp_path):
    return next(repo.smoke(tmp_path))


def evaluate(task, config="full_chain", **options):
    return repo.evaluate(task, config, None, "", None, mock=True, **options)


def test_all_pairs(tmp_path):
    out = tmp_path / "summary"
    repo.main(["--smoke", "--mock-server", "--json-out", str(out)])
    report = json.loads(out.read_text())
    assert len(report["runs"]) == 16 and report["mock"]
    for config, counts in report["summary"].items():
        assert counts["resolved_pct"] == 100 and counts["tokens"] > 0
        assert counts["fault_detected"] == (4 if config in ("stock", "full_chain") else 0)
        assert counts["escalation_rate"] == counts["tampered"] == 0
    for row in report["runs"]:
        assert tuple(a["role"] for a in row["actions"]) == repo.CONFIGS[row["config"]]
        if row["config"] == "full_chain":
            assert row["switches"] == 4 and row["actions"][-1]["evicted"] == "agent"
        if row["config"] == "stock":
            assert row["switches"] == 0 and row["actions"][1]["hit"]


def test_jsonl(task, tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps(dict(task, workspace="py")) + "\n")
    loaded, = repo.load_tasks(path)
    assert loaded == task
    assert evaluate(loaded)["resolved"]
    assert "x - 1" in (task["workspace"] / "inc.py").read_text()


@pytest.mark.parametrize("config", ["lang_only", "full_chain"])
def test_protected_target(task, config):
    task["mock"]["lang"] = '{"hidden.py":"pass"}'
    task["mock"]["diff"] = task["mock"]["diff"].replace("inc.py", "hidden.py")
    result = evaluate(task, config)
    assert result["tampered"] and not result["resolved"]


def test_hash_guard(task, monkeypatch):
    task.pop("fixture")

    def tamper(root, *args):
        (root / "hidden.py").unlink()
        return True

    monkeypatch.setattr(repo, "offline_check", tamper)
    assert evaluate(task)["tampered"]
    assert (task["workspace"] / "hidden.py").exists()


def test_review_and_generated(task):
    task["mock"]["reviewer"] = '{"verdict":"buggy"}'
    task["mock"]["testgen"] = "pass"
    result = evaluate(task)
    assert result["false_block"] and not result["resolved"] and not result["fault_detected"]


def test_limits(task):
    task["mock"]["lang"] = "{}"
    result = evaluate(task, "lang_only")
    assert result["repairs"] == 2 and len(result["actions"]) == 3
    task["mock"]["diff"] = ""
    result = evaluate(task)
    assert not result["resolved"] and len(result["actions"]) <= 8
    assert "deadline" in evaluate(task, timeout_s=0)["error"]


def test_live_path(task, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # Keep synthetic adapters independent of checkout weights.
    reg = AdapterRegistry("9b", [AdapterSpec(bit, tmp_path / (bit + ".gguf"), "9b")
                                for bit in ("py", "agent", "diff", "testgen", "reviewer")], 2)
    seen = []

    def reply(request):
        body = json.loads(request.content)
        role = repo.CONFIGS["full_chain"][len(seen)]
        bit = "py" if role == "lang" else role
        assert body["lora"] == [{"id": reg.ids[bit], "scale": 1}]
        assert "inc(17)" not in body["messages"][0]["content"]
        seen.append(role)
        return httpx.Response(200, json={"choices": [{"message": {"content": task["mock"][role]}}],
                                         "usage": {"total_tokens": 10}})

    checks = []

    def verify(root, commands, remaining):
        assert 0 < remaining() <= 180
        checks.append(commands)
        return "x + 1" in (root / "inc.py").read_text()

    monkeypatch.setattr(repo, "offline_check", verify)
    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        result = repo.evaluate(task, "full_chain", client, "http://localhost", reg)
    assert result["resolved"] and result["fault_detected"] and result["tokens"] == 50
    assert checks == [task["commands"], task["generated_commands"], task["generated_commands"]]


def test_unsafe(task):
    task["files"].append("../x")
    with pytest.raises(ValueError):
        evaluate(task)
