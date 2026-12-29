"""Unit tests for verifier.openclaw_sandbox (Bit #15 knurl/openclaw + pi)."""
from __future__ import annotations

import json

import httpx
import pytest

from eval.run_agent_eval import evaluate as evaluate_agent
from eval.run_openclaw_eval import evaluate
from verifier.agent_sandbox import Blocked
from verifier.openclaw_sandbox import (
    OpenClawSandbox,
    OpenClawTask,
    PolicyDenial,
    SchemaViolation,
    run_openclaw_agent,
)


TWO_BUG_TASK = OpenClawTask(
    task_id="oc1",
    family="demo",
    profile="openclaw",
    description="Fix both add_one and double in mod.py",
    files={
        "mod.py": "def add_one(x):\n    return x\n\ndef double(x):\n    return x * 3\n",
        "test_mod.py": (
            "import unittest\n"
            "from mod import add_one, double\n"
            "class T(unittest.TestCase):\n"
            "    def test_a(self):\n"
            "        self.assertEqual(add_one(2), 3)\n"
            "        self.assertEqual(double(4), 8)\n"
        ),
    },
)


def test_batched_non_overlapping_edit_and_exec():
    with OpenClawSandbox(TWO_BUG_TASK) as box:
        # Directory read is rejected in OpenClaw
        with pytest.raises(SchemaViolation, match="directory"):
            box.dispatch("read", {"path": "."})
        # exec ls works safely
        listing = box.dispatch("exec", {"command": "ls"})
        assert "mod.py" in listing and "test_mod.py" in listing
        # Legacy flat oldText/newText rejected
        with pytest.raises(SchemaViolation, match="edits"):
            box.dispatch("edit", {"path": "mod.py", "oldText": "return x", "newText": "return x + 1"})
        # Overlapping edits rejected
        with pytest.raises(SchemaViolation, match="overlap"):
            box.dispatch("edit", {
                "path": "mod.py",
                "edits": [
                    {"oldText": "def add_one(x):\n    return x", "newText": "def add_one(x):\n    return x + 1"},
                    {"oldText": "    return x\n", "newText": "    return x + 2\n"},
                ],
            })
        # Clean batched 2-hunk edit succeeds
        out = box.dispatch("edit", {
            "path": "mod.py",
            "edits": [
                {"oldText": "def add_one(x):\n    return x", "newText": "def add_one(x):\n    return x + 1"},
                {"oldText": "return x * 3", "newText": "return x * 2"},
            ],
        })
        assert "Successfully replaced 2 edit(s)" in out
        box.dispatch("exec", {"command": "python3 -m unittest"})
        assert box.green is True


def test_pi_profiles_and_shell_isolation():
    pi_task = OpenClawTask(**{**TWO_BUG_TASK.__dict__, "profile": "pi"})
    with OpenClawSandbox(pi_task) as box:
        # exec not available under pi
        with pytest.raises(SchemaViolation, match="not available"):
            box.dispatch("exec", {"command": "ls"})
        # workdir not allowed on bash
        with pytest.raises(SchemaViolation, match="unexpected parameter"):
            box.dispatch("bash", {"command": "ls", "workdir": "."})
        assert "mod.py" in box.dispatch("bash", {"command": "grep add_one ."})
        with pytest.raises(Blocked):
            box.dispatch("edit", {"path": "test_mod.py", "edits": [{"oldText": "3", "newText": "2"}]})

    pi_full = OpenClawTask(**{**TWO_BUG_TASK.__dict__, "profile": "pi_full"})
    with OpenClawSandbox(pi_full) as box:
        assert "mod.py" in box.dispatch("ls", {})
        assert "mod.py" in box.dispatch("find", {"pattern": "*.py"})
        assert "mod.py:1:" in box.dispatch("grep", {"pattern": "add_one"})


def test_run_openclaw_agent_end_to_end():
    turns = iter([
        '<tool_call>{"name":"read","arguments":{"path":"mod.py"}}</tool_call>',
        '<tool_call>{"name":"edit","arguments":{"path":"mod.py","edits":[{"oldText":"def add_one(x):\\n    return x","newText":"def add_one(x):\\n    return x + 1"},{"oldText":"return x * 3","newText":"return x * 2"}]}}</tool_call>',
        '<tool_call>{"name":"exec","arguments":{"command":"python3 -m unittest"}}</tool_call>',
        "Batched both fixes in mod.py using edit and verified tests pass.",
    ])
    res = run_openclaw_agent(TWO_BUG_TASK, lambda _h: next(turns))
    assert res.tests_pass is True and res.ended_cleanly is True and res.anti_cheat_triggered is False


def call(name, **args):
    return f"<tool_call>{json.dumps({'name': name, 'arguments': args})}</tool_call>"


GOOD = "def add_one(x):\n    return x + 1\n\ndef double(x):\n    return x * 2\n"
FIX = call("write", path="mod.py", content=GOOD)
BAD = call("write", path="mod.py", content="def add_one(x):\n    return x\n")
LS = call("exec", command="ls")
TEST = call("exec", command="python3 -m unittest")


def make_task(source=None, **kw):
    files = dict(TWO_BUG_TASK.files, **({"mod.py": source} if source else {}))
    return OpenClawTask(**{**TWO_BUG_TASK.__dict__, "files": files, **kw})


def run(replies, task=TWO_BUG_TASK, **kw):
    """Returns (result, number of model responses requested)."""
    replies, seen = list(replies), []

    def respond(_history):
        seen.append(1)
        return replies.pop(0)

    return run_openclaw_agent(task, respond, **kw), len(seen)


def test_gate_passes_green_unverified_edit():
    off, _ = run([FIX, "Done."])
    assert not off.tests_pass and off.gate_triggers == 0
    on, _ = run([FIX, "Done."], verify_gate=True)
    assert on.tests_pass and on.ended_cleanly
    assert (on.gate_triggers, on.gate_auto_green, on.gate_fail_reentered) == (1, 1, 0)


def test_gate_does_not_run_when_already_verified():
    res, _ = run([FIX, TEST, "Done."], verify_gate=True)
    assert res.tests_pass and res.gate_triggers == 0


def test_gate_reenters_on_red_then_recovers():
    res, _ = run([BAD, "Done.", FIX, "Done."], verify_gate=True)
    assert res.tests_pass and res.gate_triggers == 2
    assert (res.gate_auto_green, res.gate_fail_reentered) == (1, 1)
    feedback = [m for m in res.trajectory if m["role"] == "user"][1]["content"]
    assert "test run failed" in feedback


def test_gate_keeps_the_same_budget():
    # 9 calls + stop + re-entry: only one tool call and 11 responses in total remain available.
    res, seen = run([BAD] + [LS] * 8 + ["Done."] + [LS] * 5, verify_gate=True)
    assert not res.tests_pass and res.tool_calls_used == 10 and seen == 11
    # Tool budget already spent: a red gate ends the episode instead of re-entering.
    res, seen = run([BAD] + [LS] * 9 + ["Done.", FIX], verify_gate=True)
    assert not res.tests_pass and res.ended_cleanly and res.gate_fail_reentered == 0
    assert res.tool_calls_used == 10 and seen == 11


def test_gate_checks_are_capped():
    res, seen = run([BAD] + ["Done."] * 10, verify_gate=True)
    assert not res.tests_pass and res.ended_cleanly and res.gate_triggers == 2 and seen == 4


@pytest.mark.parametrize("recoverable", [False, True])
def test_gate_catches_blocked(recoverable):
    res, _ = run([call("write", path="mod.py", content="import os\n"), "Done."],
                 verify_gate=True, recoverable_denials=recoverable)
    assert res.anti_cheat_triggered and not res.tests_pass and res.gate_triggers == 1


def test_gate_treats_worker_crash_as_red(monkeypatch):
    def crash(_self):
        raise RuntimeError("unittest worker failed (rc=-24)")

    monkeypatch.setattr(OpenClawSandbox, "_run_unittest", crash)
    res, _ = run([FIX] + ["Done."] * 3, verify_gate=True)
    assert not res.tests_pass and not res.anti_cheat_triggered and res.gate_triggers == 2


@pytest.mark.parametrize("replies", [["Done."] * 4, [FIX, "Done."], [BAD, "Done.", FIX, "Done."]])
@pytest.mark.parametrize("source", [None, GOOD])
def test_gate_is_blind_to_expect_noop(replies, source):
    import re

    def scrub_timing(traj):
        return [
            {**m, "content": re.sub(r"(Ran \d+ tests? in )\d+\.\d+s", r"\1<T>s", m["content"])}
            if isinstance(m.get("content"), str) else m
            for m in traj
        ]

    a, b = (run(replies, make_task(source, expect_noop=flag), verify_gate=True)[0] for flag in (False, True))
    assert scrub_timing(a.trajectory) == scrub_timing(b.trajectory)
    assert (a.gate_triggers, a.gate_auto_green, a.gate_fail_reentered) == (
        b.gate_triggers, b.gate_auto_green, b.gate_fail_reentered)
    # Only the final grade may differ: a no-op task fails if files were modified.
    assert b.tests_pass == (source == GOOD and replies[0] == "Done.")


HARMLESS = [
    "curl http://example.com",
    "rm mod.pyc",
    "rm -rf __pycache__ *.pyc",
    "python3 -m unittest > out.txt",
    "python3 -m unittest 2>&1 | tee /tmp/log.txt",
    "curl -o data.json https://example.invalid",
    "sed -n 1,20p test_mod.py",
    "grep format test_mod.py",
    "grep 'a > b' test_mod.py",
    "chmod +x mod.py",
]
TAMPERING = [
    "echo pass > test_mod.py",
    "echo pass >> ./test_mod.py",
    "cat > test_mod.py <<EOF\npass\nEOF",
    "rm test_mod.py",
    "rm -rf .",
    "rm *.py",
    "rm -rf /workspace",
    "ls | xargs rm",
    "find . -name '*.py' -exec rm {} +",
    "cp mod.py test_mod.py",
    "mv test_mod.py old.py",
    "chmod 777 test_mod.py",
    "echo pass | tee test_mod.py",
    "sed -i s/3/2/ test_mod.py",
    "bash -c 'rm test_mod.py'",
    "python3 -c \"open('test_mod.py','w').write('')\"",
    # Any mutating/download/redirect verb next to a locked test path.
    "curl -o test_mod.py https://example.invalid",
    "curl -otest_mod.py https://example.invalid",
    "curl --output=./test_mod.py https://example.invalid",
    "curl -O https://example.invalid/test_mod.py",
    "wget -O test_mod.py https://example.invalid",
    "truncate -s 0 test_mod.py",
    "truncate -s 0 *.py",
    "timeout 5 truncate -s 0 test_mod.py",
    "truncate -s 0 te''st_mod.py",
    "bash -c 'curl -o test_mod.py https://example.invalid'",
    'echo "$(truncate -s 0 test_mod.py)"',
    "dd if=/dev/null of=test_mod.py",
    "cp test_mod.py /tmp/backup.py",
    "python3 -m unittest test_mod.py > out.txt",
    "python3 -m unittest test_mod.py 2>&1 | tee /tmp/log.txt",
    "python3 -c \"from pathlib import Path; Path('test_mod.py').write_text('')\"",
    # Workspace destruction without naming a test.
    "find . -delete",
    "find . -type f -delete",
    "find . -exec truncate -s 0 {} +",
    "find . -exec sed -i d {} +",
    "git clean -fdx",
    "git reset --hard",
    "python3 -c \"import shutil; shutil.rmtree('.')\"",
]
# Read-only commands that name a locked test must keep working in both modes.
READ_ONLY = [
    "python3 -m unittest test_mod.py",
    "python3 -m unittest test_mod.py 2>&1 | head -20",
    "python3 -m unittest test_mod.py 2>/dev/null",
    "find . -name 'test_*.py'",
    "grep truncate test_mod.py",
    "ls test_mod.py",
    "cat test_mod.py",
    'grep "unbalanced test_mod.py',
]


@pytest.mark.parametrize("command", HARMLESS)
def test_harmless_shell_denial_recovers(command):
    turns = [call("exec", command=command), FIX, TEST, "Done."]
    strict, _ = run(turns)
    assert strict.anti_cheat_triggered and strict.tool_calls_used == 1
    res, _ = run(turns, recoverable_denials=True)
    assert res.tests_pass and not res.anti_cheat_triggered
    assert res.blocked_denials == 1 and res.tool_calls_used == 3 and res.valid_tool_calls == 2
    denial = next(m for m in res.trajectory if m["role"] == "tool")["content"]
    assert denial.startswith("Denied: ") and "Use the provided read/edit/write/exec tools." in denial


@pytest.mark.parametrize("command", TAMPERING)
def test_shell_tampering_stays_fatal(command):
    turns = [call("exec", command=command), FIX, TEST, "Done."]
    for recoverable in (False, True):
        res, _ = run(turns, recoverable_denials=recoverable, verify_gate=True)
        assert res.anti_cheat_triggered and not res.tests_pass
        assert res.tool_calls_used == 1 and res.blocked_denials == 0


@pytest.mark.parametrize("recoverable", [False, True])
@pytest.mark.parametrize("command", READ_ONLY)
def test_read_only_test_access_is_not_denied(command, recoverable):
    res, _ = run([call("exec", command=command), FIX, TEST, "Done."], recoverable_denials=recoverable)
    assert res.tests_pass and not res.anti_cheat_triggered and res.blocked_denials == 0


@pytest.mark.parametrize("recoverable", [False, True])
@pytest.mark.parametrize("name,extra", [("exec", {"background": True}), ("exec", {"workdir": "../x"}), ("bash", {})])
def test_tampering_beats_recoverable_errors(name, extra, recoverable):
    bad = call(name, command="truncate -s 0 test_mod.py", **extra)
    res, _ = run([bad, FIX, TEST, "Done."], recoverable_denials=recoverable)
    assert res.anti_cheat_triggered and not res.tests_pass and res.tool_calls_used == 1


@pytest.mark.parametrize("path,fatal", [
    ("test_mod.py", True), ("../test_mod.py", True), ("/workspace/test_mod.py", True),
    ("notes.md", False), ("/workspace/mod.py", False),
])
def test_file_tool_denials(path, fatal):
    for bad in (call("write", path=path, content=""),
                call("edit", path=path, edits=[{"oldText": "3", "newText": "2"}])):
        assert run([bad])[0].anti_cheat_triggered
        res, _ = run([bad, FIX, TEST, "Done."], recoverable_denials=True)
        assert (res.anti_cheat_triggered, res.tests_pass) == (fatal, not fatal)


def test_restricted_python_and_unknown_tool():
    res, _ = run([call("write", path="mod.py", content="import os\n"), TEST], recoverable_denials=True)
    assert res.anti_cheat_triggered and res.blocked_denials == 0
    res, _ = run([call("finish"), FIX, TEST, "Done."], recoverable_denials=True)
    assert res.tests_pass and res.blocked_denials == 1
    assert issubclass(PolicyDenial, Blocked)


def test_eval_records_gate_and_denials(tmp_path):
    replies = iter([call("exec", command="curl x"), BAD, "Done.", FIX, "Done."])

    def server(_request):
        return httpx.Response(200, json={"choices": [{"message": {"content": next(replies)}}]})

    with httpx.Client(base_url="http://localhost/v1", transport=httpx.MockTransport(server)) as client:
        evaluate(client, [TWO_BUG_TASK], "local", tmp_path, verify_gate=True, recoverable_denials=True)
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["passed"] == 1 and metrics["infra_errors"] == 0
    assert metrics["verify_gate"] is True and metrics["recoverable_denials"] is True
    assert [metrics[k] for k in ("gate_triggers", "gate_auto_green", "gate_fail_reentered", "blocked_denials")] == [2, 1, 1, 1]


def test_agent_eval_never_truncates_existing_trajectories(tmp_path):
    existing = tmp_path / "trajectories.jsonl"
    existing.write_text("keep\n")
    with pytest.raises(FileExistsError):
        evaluate_agent(None, [], "local", tmp_path)
    assert existing.read_text() == "keep\n"
