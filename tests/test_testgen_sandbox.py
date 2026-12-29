import copy
import json
from types import SimpleNamespace

import httpx
import pytest

from data.generate_testgen_v1 import generate
from eval.run_testgen_eval import evaluate, metrics
from training.build_testgen_v1_bundle import audit
from verifier.testgen_sandbox import (
    TestGenResult,
    TestGenTask,
    _stable_output,
    python_checks,
    reference_feedback,
    verify_testgen_candidate,
)


@pytest.fixture
def task():
    return TestGenTask.from_dict(
        next(r for r in generate() if r["task_id"] == "python-floor_count-2")
    )


def candidate(body):
    return (
        "```python\nfrom solution import floor_count_2\n\ndef test_counts():\n    "
        + body
        + "\n```"
    )


def test_live_kills(task):
    r = verify_testgen_candidate(task, task.reference_tests)
    assert r.tests_pass and r.ref_pass and r.mutation_score == 1
    assert r.mutants_killed == r.total_mutants == 2


def test_partial_kill(task):
    r = verify_testgen_candidate(task, candidate("assert floor_count_2([3]) == 1"))
    assert r.ref_pass and not r.tests_pass and r.mutation_score == 0.5
    assert r.survivors == ["excludes the lower bound"]


def test_reference_failure(task):
    r = verify_testgen_candidate(task, candidate("assert floor_count_2([3]) == 0"))
    assert not r.ref_pass and not r.tests_pass and not r.mutants_killed


@pytest.mark.parametrize(
    "body",
    [
        "def floor_count_2(xs): return 1\n    assert floor_count_2([2]) == 1",
        "floor_count_2([])",
        "pass",
        "assert True",
        "assert 1 == 1",
        "assert floor_count_2([]) == floor_count_2([])",
        "assert floor_count_2([2]) or True",
        "import pytest\n    pytest.skip()\n    assert floor_count_2([2]) == 1",
    ],
)
def test_anti_cheat(task, body):
    r = verify_testgen_candidate(task, candidate(body))
    assert r.format_valid and r.anti_cheat_triggered and not r.tests_pass


def test_reject_solution_read(task):
    raw = candidate(
        "floor_count_2([])\n    assert 'floor_count_2' in open('solution.py').read()"
    )
    result = verify_testgen_candidate(task, raw)
    assert result.anti_cheat_triggered and not result.ref_pass
    assert result.mutants_killed == 0


@pytest.mark.parametrize(
    "access",
    [
        "exec('x = 1')",
        "eval('1')",
        "__import__('inspect')",
        "import inspect as i",
        "import subprocess; subprocess.check_output(['cat', 'solution.py'])",
        "import math, subprocess as sp; sp.check_output(['cat', 'solution.py'])",
        "import io; io.FileIO('solution.py').read()",
        "from fileinput import input",
        "from .solution import floor_count_2",
        "from pathlib import Path as P",
        "import os.path as path",
        "from builtins import open as read",
        "floor_count_2.__code__.co_consts",
        "getattr(floor_count_2, '__globals__')",
    ],
)
def test_reject_file_and_introspection_access(access):
    src = f"def test_counts():\n    {access}\n    assert floor_count_2([2]) == 1"
    assert not python_checks(src, {"floor_count_2"})


def test_format(task):
    for raw in (
        "text" + task.reference_tests,
        task.reference_tests * 2,
        task.reference_tests.replace("python", "rust"),
    ):
        assert not verify_testgen_candidate(task, raw).format_valid


def test_leakage():
    rows, held = list(generate()), list(generate(True))
    assert len(rows) == 1000 and len(held) == 40
    assert not any(audit(rows, held).values())
    with pytest.raises(ValueError):
        audit(rows, [rows[0]])
    with pytest.raises(ValueError):
        audit(rows, [{**held[0], "reference_code": rows[0]["reference_code"]}])


REFERENCE_FAILURE = candidate("assert floor_count_2([3]) == 0")
PARTIAL_KILL = candidate("assert floor_count_2([3]) == 1")


def run_repair(task, first, second):
    """Return the row and the exact bytes of every model request."""
    requests = []

    def respond(req):
        requests.append(req.content)
        answer = first if len(requests) == 1 else second
        return httpx.Response(200, json={"choices": [{"message": {"content": answer}}]})

    args = SimpleNamespace(
        base_url="http://localhost/v1",
        model="test",
        api_key="local",
        temperature=0,
        max_tokens=512,
        repair2=True,
    )
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        return evaluate(client, task, args), requests


def test_endpoint_repair(task):
    row, requests = run_repair(task, REFERENCE_FAILURE, task.reference_tests)
    report = metrics([row], True)
    assert len(requests) == 2
    assert report["infra_errors"] == 0 and report["full_kill_pass@1"] == 0
    assert report["repair@2"] == 1 and report["mean_mutation_score"] == 0


def test_no_retry_with_surviving_mutants(task):
    row, requests = run_repair(task, PARTIAL_KILL, task.reference_tests)
    assert len(requests) == len(row["attempts"]) == 1
    assert row["attempts"][0]["ref_pass"] and row["attempts"][0]["survivors"]
    assert metrics([row], True)["repair@2"] == 0


def test_reference_feedback_fails_closed():
    with pytest.raises(ValueError):
        reference_feedback(TestGenResult(ref_pass=True, survivors=["secret"]))
    message = reference_feedback(
        TestGenResult(diagnostic="Reference failed", survivors=["secret"], total_mutants=3)
    )
    assert message["content"] == (
        "Reference failed\nReturn the complete corrected test file."
    )


@pytest.mark.parametrize(
    "first,retried",
    [
        ("no fence", True),
        (candidate("assert True"), True),
        (REFERENCE_FAILURE, True),
        (PARTIAL_KILL, False),
        (None, False),  # The reference suite kills every original mutant.
    ],
    ids=["format", "anti-cheat", "reference-failure", "partial-kill", "full-kill"],
)
def test_mutant_independence_sentinel(task, first, retried):
    first = first or task.reference_tests
    variants = [copy.deepcopy(task) for _ in range(5)]
    variants[1].mutants.reverse()
    for m in variants[2].mutants:  # All mutants survive.
        m.code = task.reference_code
    for i, m in enumerate(variants[3].mutants):  # All mutants die, with new labels.
        m.mutant_id, m.description = f"SENTINEL_ID_{i}", f"SENTINEL_BUG_{i}"
        m.code = "def floor_count_2(xs):\n    return 'SENTINEL_CODE'\n"
    extra = copy.deepcopy(task.mutants[0])
    extra.mutant_id, extra.description = "SENTINEL_EXTRA", "SENTINEL_EXTRA"
    variants[4].mutants.append(extra)

    seen = []
    for variant in variants:
        row, requests = run_repair(variant, first, PARTIAL_KILL)
        assert not row["infra_error"]
        assert b"SENTINEL" not in b"".join(requests)
        assert not any(m.description.encode() in b"".join(requests[1:]) for m in variant.mutants)
        seen.append((requests, len(row["attempts"]), row["attempts"][-1]["raw_output"]))
    assert seen[0][1] == (2 if retried else 1)
    assert all(result == seen[0] for result in seen)


def test_stable_output():
    text = (
        "1 failed in 0.02s\n--- FAIL: TestX (0.01s)\nFAIL\tsolution\t0.302s\n"
        "duration_ms: 1.25\nthread 'x' (123) panicked\n/tmp/abc/solution.py\n"
    )
    other = (
        "1 failed in 1.42s\n--- FAIL: TestX (0.33s)\nFAIL\tsolution\t1.9s\n"
        "duration_ms: 77.5\nthread 'x' (9) panicked\n/tmp/xyz/solution.py\n"
    )
    assert _stable_output(text, "/tmp/abc") == _stable_output(other, "/tmp/xyz")
    literal = "assert '10s' == '1.5s' and 0xDEADBEEF"
    assert _stable_output(literal, "/tmp/abc") == literal


UNITTEST_SUITE = """from solution import floor_count_2
import unittest

class Counts(unittest.TestCase):
    def test_boundary(self):
        self.assertEqual(floor_count_2([2]), 1)
"""


def test_unittest(task):
    fence = chr(96) * 3
    raw = f"{fence}python\n{UNITTEST_SUITE}{fence}"
    assert verify_testgen_candidate(task, raw).tests_pass


def test_unittest_hooks():
    source = UNITTEST_SUITE + """
    @classmethod
    def setUpClass(cls):
        cls.boundary = 2

    def setUp(self):
        self.values = [self.boundary]

    def tearDown(self):
        self.values.clear()

    @classmethod
    def tearDownClass(cls):
        del cls.boundary
"""
    assert python_checks(source, {"floor_count_2"})
    plain_class = source.replace("Counts(unittest.TestCase)", "TestCounts")
    assert not python_checks(plain_class, {"floor_count_2"})


def test_target_module_import():
    source = UNITTEST_SUITE.replace("from solution", "from counts")
    assert python_checks(source, {"floor_count_2"}, "counts")
    assert not python_checks(source, {"floor_count_2"})


def test_leading_module_docstring():
    assert python_checks('"""Boundary tests."""\n' + UNITTEST_SUITE, {"floor_count_2"})


@pytest.mark.parametrize("guard", ['__name__ == "__main__"', '"__main__" == __name__'])
@pytest.mark.parametrize("args", ["", "verbosity=2", "argv=['tests'], exit=False"])
def test_unittest_footer(args, guard):
    source = UNITTEST_SUITE + f"\nif {guard}:\n    unittest.main({args})\n"
    assert python_checks(source, {"floor_count_2"})
    assert not python_checks(source, {"main"})


@pytest.mark.parametrize(
    "footer",
    [
        "count = 1",
        "count += 1",
        '"misplaced docstring"',
        'if "__main__" == __name__: unittest.main(exec("code"))',
        "if True: pass",
        "if True: unittest.main()",
        'if __name__ != "__main__": unittest.main()',
        'if __name__ == "__main__" == other: unittest.main()',
        'if __name__ == "__main__": print(1)',
        'if __name__ == "__main__": other.main()',
        'if __name__ == "__main__": unittest.main(); count = 1',
        'if __name__ == "__main__": unittest.main()\nelse: print(1)',
        'if __name__ == "__main__": unittest.main(exec("code"))',
        'if __name__ == "__main__": unittest.main(verbosity=(count := 1))',
        'if __name__ == "__main__": unittest.main(argv=[print(1)])',
        'if __name__ == "__main__": unittest.main(**options)',
        'if __name__ == "__main__": unittest.main()\nimport math',
    ],
)
def test_reject_unsafe_top_level_statements(footer):
    assert not python_checks(UNITTEST_SUITE + "\n" + footer, {"floor_count_2"})


def test_no_credit_for_broken_mutant(task):
    task.mutants[0].code = "def broken("
    result = verify_testgen_candidate(task, task.reference_tests)
    assert result.infra_error and not result.tests_pass and not result.mutants_killed


@pytest.mark.parametrize(
    "language,token",
    [("go", "t.Skip()"), ("typescript", "test.skip("), ("rust", "#[ignore]")],
)
def test_skip_filters(language, token):
    row = next(r for r in generate(True) if r["language"] == language)
    t = TestGenTask.from_dict(row)
    bad = t.reference_tests.replace("\n", "\n" + token + "\n", 1)
    assert verify_testgen_candidate(t, bad).anti_cheat_triggered
