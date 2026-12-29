"""CPU workflow rewards. Execute model submissions only on isolated workers."""
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from verifier.diff_sandbox import DiffTask, verify_diff_candidate
from verifier.testgen_sandbox import TestGenTask, verify_testgen_candidate

ROOT = Path(__file__).resolve().parents[1]
TIMEOUT = 15


def score_diff_completion(task: dict, completion: str) -> dict:
    result = verify_diff_candidate(DiffTask.from_dict(task), completion)
    score = -0.5
    if result.format_valid and not result.anti_cheat_triggered:
        score = 0.15 + 0.25 * result.patch_applied + 0.60 * result.tests_pass
    return dict(asdict(result), reward=score,
                diagnostic=result.patch_error or (result.stderr + result.stdout)[-3000:])


def _testgen(task, completion):
    result = verify_testgen_candidate(TestGenTask.from_dict(task), completion,
                                      timeout=TIMEOUT, reject_load_errors=True)
    load_error = re.search(
        r"SyntaxError|IndentationError|TabError|ImportError|ModuleNotFoundError|"
        r"ERROR collecting|import or syntax error|Reference failed: (?!.*\d+ failed).*"
        r"(?:error\[|build failed|error TS|error:)", result.diagnostic, re.S)
    score = -0.5
    if result.format_valid and not (result.anti_cheat_triggered or result.infra_error or load_error):
        score = 0.15 + 0.30 * result.ref_pass + 0.55 * result.mutation_score
    data = asdict(result)
    if result.survivors:
        data["diagnostic"] = "Surviving bugs: " + ", ".join(result.survivors)
    return dict(data, reward=round(score, 10))


def score_testgen_completion(task: dict, completion: str) -> dict:
    # A per-command timeout alone would reset for each build and mutant.
    with tempfile.TemporaryDirectory() as tmp:
        with subprocess.Popen(
            [sys.executable, "-m", "training.grpo_workflow_reward"],
            cwd=ROOT, start_new_session=True, env=dict(os.environ, TMPDIR=tmp),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        ) as worker:
            try:
                output, _ = worker.communicate(json.dumps([task, completion]), timeout=TIMEOUT)
            except subprocess.TimeoutExpired:
                os.killpg(worker.pid, signal.SIGKILL)
                worker.wait()
                return dict(reward=-0.5, tests_pass=False, ref_pass=False,
                            anti_cheat_triggered=False, diagnostic="TestGen task timed out")
            if worker.returncode:
                raise RuntimeError("TestGen verifier worker failed")
            return json.loads(output)


def evaluate_group_variance(rewards: list[float]) -> bool:
    return bool(rewards) and round(max(rewards) - min(rewards), 12) >= 0.05


if __name__ == "__main__":
    print(json.dumps(_testgen(*json.load(sys.stdin))))
