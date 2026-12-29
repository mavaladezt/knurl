"""Regression tests for Astra's forensic audit fixes across sandboxes and eval harnesses."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest

from eval import run_bird_minidev as bird
from eval import run_diff_eval as diff_eval
from eval import run_testgen_eval as tg_eval
from verifier import agent_sandbox as agent
from verifier import diff_sandbox as diff
from verifier import hermes_sandbox as hermes
from verifier import openclaw_sandbox as openclaw


def _sample_agent_task():
    return agent.AgentTask(
        task_id="t1",
        description="fix",
        files={"app.py": "def f(): return 1\n", "test_app.py": "import unittest\nfrom app import f\nclass T(unittest.TestCase):\n def test_ok(self): self.assertEqual(f(), 1)\n"},
        command=agent.COMMAND,
    )


def test_agent_invalid_finish_cannot_false_pass():
    task = _sample_agent_task()
    turns = [
        '<tool_call>{"name": "run_tests", "arguments": {}}</tool_call>',
        # Invalid finish: unexpected argument rejected by dispatch!
        '<tool_call>{"name": "finish", "arguments": {"unexpected": "1"}}</tool_call>',
    ]
    res = agent.run_agent(task, lambda _h: turns.pop(0) if turns else '{"name":"finish","arguments":{}}', max_turns=2)
    assert res.tests_pass is False


def test_agent_tolerant_args_lifts_top_level_and_rejects_conflicts():
    raw = '<tool_call>{"name": "read_file", "path": "app.py"}</tool_call>'
    # Strict rejects missing arguments (empty dict), tolerant lifts "path"
    assert agent.parse_tool_calls(raw, tolerant_args=False) == [("read_file", {})]
    rep = [0]
    assert agent.parse_tool_calls(raw, tolerant_args=True, repaired_out=rep) == [("read_file", {"path": "app.py"})]
    assert rep[0] == 1
    # Conflicting nested vs top-level must raise
    conflict = '<tool_call>{"name": "read_file", "path": "a.py", "arguments": {"path": "b.py"}}</tool_call>'
    with pytest.raises(ValueError, match="conflicting"):
        agent.parse_tool_calls(conflict, tolerant_args=True)
    # Duplicate JSON keys must raise
    dup = '<tool_call>{"name": "read_file", "arguments": {"path": "a.py", "path": "b.py"}}</tool_call>'
    with pytest.raises(ValueError, match="duplicate"):
        agent.parse_tool_calls(dup, tolerant_args=True)


def test_hermes_and_openclaw_reject_malformed_bare_json_and_reset_green_on_timeout():
    broken_bare = '{"name": "read_file", "path": "app.py"'  # missing closing brace? make it start/end {}
    broken_bare2 = '{"name": "read_file", "arguments": {bad}}'
    with pytest.raises(ValueError):
        hermes.parse_hermes_turn(broken_bare2)
    with pytest.raises(ValueError):
        openclaw.parse_turn(broken_bare2)

    # Bare JSON missing arguments in strict mode must raise, not become clean final text
    bare_no_args = '{"name": "read_file", "path": "app.py"}'
    with pytest.raises(ValueError):
        hermes.parse_hermes_turn(bare_no_args, tolerant_args=False)
    rep = [0]
    calls, _ = hermes.parse_hermes_turn(bare_no_args, tolerant_args=True, repaired_out=rep)
    assert calls == [("read_file", {"path": "app.py"})] and rep[0] == 1

    # Timeout must clear previous green state
    htask = hermes.HermesTask(task_id="h1", description="d", files={"a.py": "x=1\n", "test_a.py": "import unittest\nclass T(unittest.TestCase):\n def test_1(self): pass\n"})
    with hermes.HermesSandbox(htask) as box:
        box.green = True
        with patch.object(hermes.subprocess, "run", side_effect=hermes.subprocess.TimeoutExpired("py", 5)):
            ok, msg = box._run_unittest()
        assert ok is False and box.green is False and "timed out" in msg.lower()


def test_diff_tolerant_header_repairs_only_missing_filename():
    missing_hdr = "```diff-edit\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n```"
    with pytest.raises(ValueError):
        diff.parse_patch(missing_hdr, tolerant_header=False)
    assert diff.parse_patch(missing_hdr, tolerant_header=True, default_path="mod.py") == [
        ("mod.py", ["x = 1"], ["x = 2"])
    ]
    # Explicit wrong filename MUST NOT be replaced
    wrong_hdr = "```diff-edit\n<<<<<<< SEARCH test_mod.py\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n```"
    assert diff.parse_patch(wrong_hdr, tolerant_header=True, default_path="mod.py") == [
        ("test_mod.py", ["x = 1"], ["x = 2"])
    ]


def test_diff_and_testgen_keep_infra_errors_in_denominator():
    rows = [
        {"infra_error": "", "attempts": [{"format_valid": True, "patch_applied": True, "compile_pass": True, "tests_pass": True, "anti_cheat_triggered": False, "patch_chars": 10, "original_chars": 20, "tok_per_s": 100.0, "latency_s": 1.0}]},
        {"infra_error": "compiler_missing", "attempts": []},
    ]
    m = diff_eval.metrics(rows, repair=False)
    assert m["tasks"] == 2 and m["scored_tasks"] == 1 and m["infra_errors"] == 1
    assert m["pass@1"] == pytest.approx(0.5)

    tg_rows = [
        {"infra_error": "", "attempts": [{"format_valid": True, "ref_pass": True, "mutation_score": 1.0, "tests_pass": True, "anti_cheat_triggered": False, "tok_per_s": 100.0, "latency_s": 1.0}]},
        {"infra_error": "timeout", "attempts": []},
    ]
    tm = tg_eval.metrics(tg_rows, repair=False)
    assert tm["tasks"] == 2 and tm["scored_tasks"] == 1 and tm["full_kill_pass@1"] == pytest.approx(0.5)


def test_bird_run_sql_timeout_handles_large_result_set(tmp_path):
    db = tmp_path / "big.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE t (id INTEGER, s TEXT)")
    conn.executemany("INSERT INTO t VALUES (?, ?)", [(i, "x" * 200) for i in range(1500)])
    conn.commit()
    conn.close()
    ok, payload = bird.run_sql_timeout(db, "SELECT id, s FROM t", timeout_s=10.0)
    assert ok is True and len(payload) == 1500


def test_agent_and_hermes_api_tools_mode():
    from verifier.agent_sandbox import AgentTask, SYSTEM_API, run_agent
    from verifier.hermes_sandbox import HERMES_SYSTEM_API, HermesTask, run_hermes_agent

    assert "<tool_call>" not in SYSTEM_API
    assert "<tool_call>" not in HERMES_SYSTEM_API

    a_task = AgentTask(
        task_id="api_a",
        description="fix add",
        files={"mod.py": "def add(a, b):\n    return a - b\n", "test_mod.py": "from mod import add\nclass T:\n    def test_x(self): self.assertEqual(add(1, 2), 3)\n"},
    )
    a_turns = [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "edit_file", "arguments": '{"path":"mod.py","old":"a - b","new":"a + b"}'}}]},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "run_tests", "arguments": "{}"}}]},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "finish", "arguments": "{}"}}]},
    ]
    seen_sys = []
    def a_resp(hist):
        seen_sys.append(hist[0]["content"])
        return a_turns.pop(0)
    a_res = run_agent(a_task, a_resp, api_tools=True)
    assert a_res.tests_pass is True and seen_sys[0] == SYSTEM_API

    h_task = HermesTask(
        task_id="api_h",
        description="fix add",
        files={"mod.py": "def add(a, b):\n    return a - b\n", "test_mod.py": "from mod import add\nclass T:\n    def test_x(self): self.assertEqual(add(1, 2), 3)\n"},
    )
    h_turns = [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "h1", "type": "function", "function": {"name": "patch", "arguments": '{"path":"mod.py","old_string":"a - b","new_string":"a + b"}'}}]},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "h2", "type": "function", "function": {"name": "terminal", "arguments": '{"command":"python3 -m unittest"}'}}]},
        {"role": "assistant", "content": "Fixed add and verified tests pass."},
    ]
    h_sys = []
    def h_resp(hist):
        h_sys.append(hist[0]["content"])
        return h_turns.pop(0)
    h_res = run_hermes_agent(h_task, h_resp, api_tools=True)
    assert h_res.tests_pass is True and h_sys[0] == HERMES_SYSTEM_API

