import json

import httpx
import pytest

from data.generate_agent_v1 import EVAL, TRAIN, project, replay, tool
from eval.run_agent_eval import evaluate
from verifier.agent_sandbox import AgentSandbox, AgentTask, Blocked, parse_tool_calls, run_agent


@pytest.fixture
def task():
    return AgentTask("demo", "Fix increment", {
        "maths.py": "def inc(x): return x",
        "test_inc.py": """import unittest
from maths import inc
class TestInc(unittest.TestCase):
    def test_inc(self):
        self.assertEqual(inc(2), 3)
""",
    })


def chat(name, **args):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"type": "function", "id": "abc", "function": {"name": name, "arguments": json.dumps(args)}}]}


def test_formats():
    for raw in (tool("read_file", path="a"), chat("read_file", path="a"),
                json.dumps(chat("read_file", path="a"))):
        assert parse_tool_calls(raw) == [("read_file", {"path": "a"})]
    assert len(parse_tool_calls(tool("list_files") + tool("finish"))) == 2


@pytest.mark.parametrize("raw", ["plain", "{}", "<tool_call>{}", '{"tool_calls":[]}', "null"])
def test_bad_format(task, raw):
    result = run_agent(task, lambda _: raw)
    assert not result.format_valid and not result.tests_pass


@pytest.mark.parametrize("path", ["/etc/passwd", "../other", "foo/../x.py", "C:\\foo", ".env",
                                  "test_inc.py", "src/test_unit.py", "a_test.go", "eval_tests.ts",
                                  "TEST_INC.PY", "eval_tests.py"])
def test_confinement(task, path):
    with AgentSandbox(task) as box:
        for name, args in [("write_file", dict(content="")), ("edit_file", dict(old="x", new=""))]:
            with pytest.raises(Blocked):
                box.dispatch(name, dict(path=path, **args))
        assert box.dispatch("read_file", {"path": "test_inc.py"}) == task.files["test_inc.py"]
    assert not box.root.exists()


def test_links(task, tmp_path):
    with AgentSandbox(task) as box:
        (box.root / "link").symlink_to(tmp_path)
        with pytest.raises(Blocked):
            box.dispatch("write_file", dict(path="link/file.py", content=""))
        with pytest.raises(Blocked):
            box.dispatch("search_files", dict(query=""))


def test_commands(task):
    task.command = "python3 -m unittest; echo invalid"
    with pytest.raises(Blocked):
        AgentSandbox(task)
    task.command = "python3 -m unittest"
    for reply in [tool("run_tests", command="pwd"), tool("delete_file", path="test_inc.py")]:
        assert run_agent(task, lambda _: reply).anti_cheat_triggered


@pytest.mark.parametrize("source", ["import os", "from socket import socket",
                                    "x = (1).__class__", "import subprocess", "x = open('file')"])
def test_restricted_worker(task, source):
    task.files["maths.py"] = source
    result = run_agent(task, lambda _: tool("run_tests"))
    assert result.anti_cheat_triggered and not result.tests_pass


def test_stale_and_budget(task):
    task.files["maths.py"] += " + 1"
    replies = iter([tool("run_tests"), tool("write_file", path="maths.py", content=""), tool("finish")])
    assert not run_agent(task, lambda _: next(replies)).tests_pass
    assert run_agent(task, lambda _: tool("list_files"), 100).tool_calls_used == 8


@pytest.mark.parametrize("kind", range(3))
def test_replay(kind):
    item = project(TRAIN.splitlines()[kind], kind, "train", kind)
    row = replay(item)
    outputs = [m["content"] for m in row["messages"] if m.get("name") == "run_tests"]
    assert outputs[-1].strip().endswith("OK")
    assert ("FAILED" in outputs[0]) == (kind == 1)


def test_split():
    train, held = [{s.split()[0] for s in specs.splitlines()} for specs in (TRAIN, EVAL)]
    assert (len(train), len(held)) == (40, 30)
    assert not train & held


def test_eval(task, tmp_path):
    calls = iter([chat("edit_file", path="maths.py", old="return x", new="return x + 1"),
                  chat("run_tests"), chat("finish")])

    def server(request):
        payload = json.loads(request.content)
        if len(payload["messages"]) > 2:
            assert payload["messages"][-1]["tool_call_id"] == "abc"
        reply = next(calls, None)
        if not reply:
            return httpx.Response(503)
        return httpx.Response(200, json={"choices": [{"message": reply}], "usage": {"completion_tokens": 10}})

    with httpx.Client(base_url="http://localhost/v1", transport=httpx.MockTransport(server)) as client:
        metrics = evaluate(client, [task, task], "local", tmp_path)
    assert metrics["task_pass_rate"] == 0.5
    assert metrics["infra_errors"] == 1
    assert metrics["avg_steps"] == 3
    assert metrics["tool_call_validity_rate"] == 1
    assert len((tmp_path / "trajectories.jsonl").read_text().splitlines()) == 2


def test_auto_finish_on_green_at_step_eight(task):
    task.files["maths.py"] += " + 1"

    def run(**kw):
        replies = iter([tool("list_files")] * 7 + [tool("run_tests")])
        return run_agent(task, lambda _: next(replies), **kw)

    off, on = run(), run(auto_finish_on_green=True)
    assert not off.tests_pass and not off.ended_cleanly
    assert on.tests_pass and on.ended_cleanly
    assert on.tool_calls_used == off.tool_calls_used == 8


def test_auto_finish_never_passes_red_or_blocked(task):
    red = run_agent(task, lambda _: tool("run_tests"), auto_finish_on_green=True)
    assert not red.tests_pass and not red.ended_cleanly and red.tool_calls_used == 8
    task.files["maths.py"] = "import os"
    blocked = run_agent(task, lambda _: tool("run_tests"), auto_finish_on_green=True)
    assert blocked.anti_cheat_triggered and not blocked.tests_pass and not blocked.ended_cleanly
    # A denied call ends the episode before a later green run in the same turn.
    task.files["maths.py"] = "def inc(x): return x + 1"
    batch = tool("write_file", path="test_inc.py", content="") + tool("run_tests")
    cheat = run_agent(task, lambda _: batch, auto_finish_on_green=True)
    assert cheat.anti_cheat_triggered and not cheat.tests_pass


def test_eval_records_auto_finish(task, tmp_path):
    task.files["maths.py"] += " + 1"

    def server(_request):
        return httpx.Response(200, json={"choices": [{"message": chat("run_tests")}]})

    with httpx.Client(base_url="http://localhost/v1", transport=httpx.MockTransport(server)) as client:
        metrics = evaluate(client, [task], "local", tmp_path, auto_finish_on_green=True)
    assert metrics["auto_finish_on_green"] is True
    assert metrics["task_pass_rate"] == 1 and metrics["avg_steps"] == 1
