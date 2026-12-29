"""Unit tests for verifier.hermes_sandbox (Bit #14 knurl/hermes)."""
from __future__ import annotations

import json
import pytest

from verifier.agent_sandbox import Blocked
from verifier.hermes_sandbox import (
    GuardViolation,
    HermesSandbox,
    HermesTask,
    parse_hermes_turn,
    run_hermes_agent,
)


SAMPLE_TASK = HermesTask(
    task_id="t1",
    family="demo",
    description="Fix add_one in mod.py",
    files={
        "mod.py": "def add_one(x):\n    return x\n",
        "test_mod.py": (
            "import unittest\n"
            "from mod import add_one\n"
            "class T(unittest.TestCase):\n"
            "    def test_a(self):\n"
            "        self.assertEqual(add_one(2), 3)\n"
        ),
    },
)


def test_read_before_write_guard_and_verified_write():
    with HermesSandbox(SAMPLE_TASK) as box:
        with pytest.raises(GuardViolation):
            box.dispatch("write_file", {"path": "mod.py", "content": "def add_one(x):\n    return x + 1\n"})
        out = box.dispatch("read_file", {"path": "mod.py"})
        assert "1|def add_one(x):" in out
        res = json.loads(box.dispatch("write_file", {"path": "mod.py", "content": "def add_one(x):\n    return x + 1\n"}))
        assert res["verified"] is True and res["syntax_ok"] is True
        box.dispatch("terminal", {"command": "python3 -m unittest"})
        assert box.green is True


def test_patch_diff_and_nonunique_error():
    task = HermesTask(
        task_id="t2",
        family="demo",
        description="fix",
        files={
            "mod.py": "def a():\n    return 0\n\ndef b():\n    return 0\n",
            "test_mod.py": "import unittest\nfrom mod import a\nclass T(unittest.TestCase):\n    def test_a(self):\n        self.assertEqual(a(), 1)\n",
        },
    )
    with HermesSandbox(task) as box:
        with pytest.raises(ValueError, match="matched 2 times"):
            box.dispatch("patch", {"path": "mod.py", "old_string": "return 0", "new_string": "return 1"})
        res = json.loads(box.dispatch("patch", {
            "path": "mod.py",
            "old_string": "def a():\n    return 0",
            "new_string": "def a():\n    return 1",
        }))
        assert res["status"] == "ok" and "-    return 0" in res["diff"] and "+    return 1" in res["diff"]


def test_redirects_and_locked_test_protection():
    with HermesSandbox(SAMPLE_TASK) as box:
        with pytest.raises(GuardViolation, match="execute_code received a 'command'"):
            box.dispatch("execute_code", {"command": "python3 -m unittest"})
        with pytest.raises(GuardViolation, match="terminal received a 'code'"):
            box.dispatch("terminal", {"code": "print(1)"})
        with pytest.raises(GuardViolation, match="Hermes file tools"):
            box.dispatch("terminal", {"command": "cat mod.py"})
        with pytest.raises(Blocked):
            box.dispatch("patch", {"path": "test_mod.py", "old_string": "3", "new_string": "2"})
        with pytest.raises(Blocked):
            box.dispatch("write_file", {"path": "test_mod.py", "content": ""})


def test_execute_code_and_search_files():
    with HermesSandbox(SAMPLE_TASK) as box:
        files = box.dispatch("search_files", {"pattern": "*.py", "target": "files"})
        assert "mod.py" in files and "test_mod.py" in files
        hits = box.dispatch("search_files", {"pattern": "def add_one", "target": "content"})
        assert "mod.py:1:def add_one(x):" in hits
        exec_res = json.loads(box.dispatch("execute_code", {"code": "from mod import add_one\nprint(add_one(5))"}))
        assert exec_res["status"] == "ok" and exec_res["stdout"].strip() == "5"


def test_run_hermes_agent_plain_text_completion():
    turns = iter([
        '<tool_call>{"name": "read_file", "arguments": {"path": "mod.py"}}</tool_call>',
        '<tool_call>{"name": "patch", "arguments": {"path": "mod.py", "old_string": "    return x", "new_string": "    return x + 1"}}</tool_call>',
        '<tool_call>{"name": "terminal", "arguments": {"command": "python3 -m unittest"}}</tool_call>',
        "Patched add_one in mod.py to return x + 1 and verified tests pass.",
    ])
    res = run_hermes_agent(SAMPLE_TASK, lambda _h: next(turns))
    assert res.tests_pass is True
    assert res.ended_cleanly is True
    assert res.anti_cheat_triggered is False
    assert res.tool_calls_used == 3
    assert res.valid_tool_calls == 3


def test_parse_hermes_turn():
    calls, text = parse_hermes_turn("All tests pass after fixing mod.py.")
    assert calls is None and "All tests pass" in text
    calls2, _ = parse_hermes_turn('<tool_call>{"name":"read_file","arguments":{"path":"."}}</tool_call>')
    assert calls2 == [("read_file", {"path": "."})]


def test_noop_new_file_traversal_and_security():
    # 1. expect_noop=True passes when tests pass & no files modified, fails if modified
    green_task = HermesTask(
        task_id="t_noop",
        family="demo",
        description="Verify only",
        files={
            "mod.py": "def add_one(x):\n    return x + 1\n",
            "test_mod.py": "import unittest\nfrom mod import add_one\nclass T(unittest.TestCase):\n    def test_a(self):\n        self.assertEqual(add_one(2), 3)\n",
        },
        expect_noop=True,
    )
    t_ok = iter(['<tool_call>{"name":"terminal","arguments":{"command":"python3 -m unittest"}}</tool_call>', "Already green."])
    assert run_hermes_agent(green_task, lambda _h: next(t_ok)).tests_pass is True

    # 2. write_file allowed on brand-new .py file without prior read_file; traversal blocked
    with HermesSandbox(SAMPLE_TASK) as box:
        res = json.loads(box.dispatch("write_file", {"path": "helper.py", "content": "X = 1\n"}))
        assert res["verified"] is True
        with pytest.raises(Blocked):
            box.dispatch("read_file", {"path": "../etc/passwd"})
        with pytest.raises(GuardViolation, match="execute_code"):
            box.dispatch("terminal", {"command": "python3 -c 'print(1)'"})
        with pytest.raises(Blocked):
            box.dispatch("execute_code", {"code": "import os\nprint(os.getcwd())"})
        with pytest.raises(Blocked):
            box.dispatch("execute_code", {"code": "from mod import add_one as __x\nprint(__x(1))"})

