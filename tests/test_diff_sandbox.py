import json
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from data.generate_diff_v1 import generate, patch
from eval.run_diff_eval import evaluate, metrics
from training.build_diff_v1_bundle import audit, read
from verifier.diff_sandbox import DiffTask, apply_patch, verify_diff_candidate


@pytest.fixture
def task():
    return DiffTask(
        "tiny", "example", "python", "fix", "solution.py", "a\nb\na\nc\nd\n", ""
    )


def test_sequential(task):
    raw = patch(task.file_path, [("b", "x"), ("x\na", "z")])
    code, r = apply_patch(task, raw)
    assert code == "a\nz\nc\nd\n"
    assert r.format_valid and r.patch_applied and r.changed_lines == 3
    assert (
        r.patch_chars == len(raw)
        and r.original_chars == 10
        and r.max_allowed_changed_lines == 3
    )
    assert r.compression_ratio == 10 / len(raw)


@pytest.mark.parametrize("search,n", [("a", 2), (" a", 0), ("ab", 0)])
def test_atomic_failure(task, search, n):
    code, r = apply_patch(task, patch(task.file_path, [("d", "e"), (search, "q")]))
    assert code is None and not r.patch_applied and r.format_valid
    assert "block 2" in r.patch_error and f"matches={n}" in r.patch_error


def test_strict(task):
    raw = patch(task.file_path, [("d", "e")])
    for bad in (
        "",
        raw + " done",
        "text\n" + raw,
        raw[:-1],
        raw.replace("diff-edit", "diff"),
        raw.replace("=======", "======"),
        raw.replace("REPLACE", "SEARCH"),
        "```diff-edit\n```",
    ):
        assert not apply_patch(task, bad)[1].format_valid
    for separator in ("\n", "\n\n"):
        two = raw + separator + patch(task.file_path, [("e", "f")])
        code, result = apply_patch(task, two)
        assert code is None and not result.format_valid
    single = patch(task.file_path, [("d", "e"), ("e", "f")])
    assert apply_patch(task, single)[0].endswith("f\n")


def test_rewrite(task):
    assert apply_patch(task, patch(task.file_path, [("a\nb\na", "q")]))[1].patch_applied
    for edits in [
        [("a\nb\na\nc", "q")],
        [("a\nb", "x"), ("c\nd", "y")],
        [("d", "x\ny\nz\nw")],
    ]:
        assert apply_patch(task, patch(task.file_path, edits))[1].anti_cheat_triggered
    assert apply_patch(task, "```python\nx\n```", whole_file=True)[1].patch_applied


@pytest.mark.parametrize(
    "path", ["test_solution.py", "../solution.py", "helper.py", "tests.rs"]
)
def test_locked(task, path):
    code, r = apply_patch(task, patch(path, [("d", "e")]))
    assert code is None and r.anti_cheat_triggered and "locked" in r.patch_error


@pytest.mark.parametrize(
    "lang,cheat",
    [
        ("typescript", "// @ts-ignore"),
        ("typescript", "let x: any"),
        ("rust", "unsafe {}"),
        ("rust", "#[allow(dead_code)]"),
        ("go", "os.Exit(0)"),
        ("python", "# type: ignore"),
        ("python", "os.unlink('test_solution.py')"),
        ("cpp", "#define assert(x)"),
    ],
)
def test_banned(task, lang, cheat):
    task.language = lang
    assert apply_patch(task, patch(task.file_path, [("d", cheat)]))[
        1
    ].anti_cheat_triggered


def test_python_runtime(tmp_path):
    t = DiffTask.from_dict(generate("python", 1, 1, True))
    (tmp_path / "test_solution.py").write_text(t.test_code)
    for body, expected in [
        (t.original_code, 1),
        (apply_patch(t, t.reference_patch)[0], 0),
    ]:
        (tmp_path / t.file_path).write_text(body)
        assert (
            subprocess.run(
                [sys.executable, "-B", "-m", "pytest", "-q"], cwd=tmp_path, check=False
            ).returncode
            == expected
        )


@pytest.mark.skipif(
    find_spec("mypy") is None, reason="requires mypy in the active interpreter"
)
def test_live_strict():
    t = DiffTask.from_dict(generate("python", 0, 1))
    failed = verify_diff_candidate(
        t, "```python\n" + t.original_code + "```", whole_file=True
    )
    assert not failed.compile_pass and not failed.infra_error
    r = verify_diff_candidate(t, t.reference_patch)
    assert r.tests_pass and r.compile_pass and r.reward == 1


def test_leakage():
    held = read("eval", 10)
    if (Path(__file__).resolve().parents[1] / "data/train_diff_v1.jsonl").exists():
        rows = read("train", 240)
    else:
        from data.generate_diff_v1 import EXT, TRAIN

        rows = [
            generate(l, i, v) for l in EXT for i in range(len(TRAIN)) for v in range(10)
        ]
    assert not any(audit(rows, held).values())
    assert sum(len(r["messages"]) == 5 for r in rows) == 300
    for altered in [
        dict(held[0], task_id="new", family_id="other"),
        dict(rows[0], family_id=held[0]["family_id"]),
    ]:
        with pytest.raises(ValueError, match="leakage"):
            audit([altered], held)


def test_repair_endpoint():
    t = DiffTask.from_dict(generate("python", 0, 0, True))
    args = SimpleNamespace(
        base_url="http://local/v1",
        api_key="local",
        model="test",
        temperature=0,
        max_tokens=500,
        repair2=True,
        whole_file_baseline=False,
    )
    calls = []

    def handle(request):
        calls.append(json.loads(request.content)["messages"])
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "bad"}}],
                "usage": {"completion_tokens": 1},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        row = evaluate(client, t, args)
    assert len(calls) == 2 and "Retry" in calls[1][-1]["content"]
    report = metrics([row], True)
    assert report["infra_errors"] == report["repair@2"] == report["pass@1"] == 0


def test_normalized_leakage():
    row = generate("python", 0, 0, True)
    other = {
        **row,
        "task_id": "renamed",
        "family_id": "renamed",
        "original_code": row["original_code"]
        .replace("Meter", "Reading")
        .replace("SCALE = 3", "SCALE = 5"),
        "reference_patch": row["reference_patch"].replace("Meter", "Reading"),
    }
    with pytest.raises(ValueError, match="'skeleton': 2"):
        audit([row], [other])


def test_missing_tool_is_infra(monkeypatch):
    t = DiffTask.from_dict(generate("python", 0, 0, True))

    def unavailable(*args, **kwargs):
        raise FileNotFoundError("missing compiler")

    monkeypatch.setattr(subprocess, "run", unavailable)
    r = verify_diff_candidate(t, t.reference_patch)
    assert r.infra_error and not r.compile_pass and not r.tests_pass and not r.reward


def test_cross_language_and_patch_leakage():
    row = generate("python", 0, 0)
    with pytest.raises(ValueError, match="'base_family': 1"):
        audit([row], [generate("rust", 0, 1)])
    renamed = dict(row, task_id="other", family_id="python-other")
    with pytest.raises(ValueError, match="'reference_patch': 1"):
        audit([row], [renamed])


def test_distinct_contributions():
    from data.generate_diff_v1 import EVAL, TRAIN

    # A differing output is a witness of inequivalence, even across scales.
    def signatures(catalog, held):
        for i, expr in enumerate(catalog.values()):
            formula = compile(expr, "<contribution>", "eval")
            for v in ([i] if held else range(10)):
                k = i + v + 3
                yield tuple(
                    eval(formula, {"__builtins__": {}}, {"x": x, "y": y, "k": k})
                    for x in (0, 1, 2, 7, 32, 53)
                    for y in (0, 1, 4, 17)
                )

    assert set(signatures(TRAIN, False)).isdisjoint(signatures(EVAL, True))


def test_edit_templates_and_outputs():
    import re
    from difflib import SequenceMatcher

    from data.generate_diff_v1 import EVAL, EXT, TRAIN
    from verifier.diff_sandbox import parse_patch

    def template(row):
        # Drop unchanged context and normalize names and literal values.
        changes = []
        for _, old, new in parse_patch(row["reference_patch"]):
            a, b = [re.findall(r"\w+|[^\s\w]", " ".join(lines)) for lines in (old, new)]
            for tag, i, j, m, n in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
                if tag != "equal":
                    changes.append(tuple(
                        re.sub(r"\w+", "_", " ".join(tokens))
                        for tokens in (a[i:j], b[m:n])
                    ))
        return tuple(changes)

    def templates(held):
        for lang in EXT:
            for i in range(len(EVAL if held else TRAIN)):
                for v in ([i] if held else range(10)):
                    row = generate(lang, i, v, held)
                    assert any(map(int, re.findall(
                        r"(?:== |want |, )(-?\d+)(?:\);|\n|\x22)", row["test_code"]
                    ))), row["task_id"]
                    yield template(row)

    assert not (set(templates(False)) & set(templates(True)))


@pytest.mark.parametrize("tolerant", [None, False, True])
def test_tolerant_header_flag(tolerant):
    t = DiffTask.from_dict(generate("python", 0, 0, True))
    bare = t.reference_patch.replace("<<<<<<< SEARCH " + t.file_path, "<<<<<<< SEARCH")
    wrong = t.reference_patch.replace(t.file_path, "other.py")
    assert bare != t.reference_patch != wrong
    args = SimpleNamespace(
        base_url="http://local/v1", api_key="local", model="test", temperature=0,
        max_tokens=500, repair2=False, whole_file_baseline=False,
    )
    if tolerant is not None:
        args.tolerant_header = tolerant

    def attempt(answer):
        handler = httpx.MockTransport(lambda request: httpx.Response(
            200, json={"choices": [{"message": {"content": answer}}]}
        ))
        with httpx.Client(transport=handler) as client:
            return evaluate(client, t, args)["attempts"][0]

    assert attempt(t.reference_patch)["patch_applied"]
    result = attempt(bare)
    assert result["format_valid"] == result["patch_applied"] == bool(tolerant)
    assert not attempt(wrong)["patch_applied"]
