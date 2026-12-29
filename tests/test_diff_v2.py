"""Cross-split invariants and real sandbox checks for Diff-v2."""

from collections import Counter

import pytest

from data.generate_diff_v2 import audit, dataset, fingerprints, generate, missing, patch
from verifier.diff_sandbox import EXT, DiffTask, apply_patch, parse_patch, verify_diff_candidate


@pytest.fixture(scope="module")
def splits():
    return dataset()


def test_disjoint(splits):
    overlap = audit(splits)
    assert len(overlap) == 3
    assert all(not any(counts.values()) for counts in overlap.values())
    for split, size, families in [("train", 240, 24), ("val", 12, 6), ("eval", 12, 12)]:
        rows = splits[split]
        assert Counter(r["language"] for r in rows) == {lang: size for lang in EXT}
        assert len({r["family_id"] for r in rows}) == families
        assert Counter(len(parse_patch(r["reference_patch"])) for r in rows) == {
            n: len(rows) // 3 for n in (2, 3, 4)
        }
    assert len({r["bug_pattern"] for r in splits["eval"]}) >= 12


def test_detects_leakage(splits):
    contaminated = list(splits["eval"])
    contaminated[0] = dict(contaminated[0], scenario=splits["train"][0]["scenario"])
    with pytest.raises(ValueError, match="leakage"):
        audit(dict(splits, eval=contaminated))


def test_rejects_noop_and_extra_fence():
    row = generate("python", "eval", 0, 0)
    edits = [("\n".join(a), "\n".join(b)) for _, a, b in parse_patch(row["reference_patch"])]
    for bad in [edits[:1], [edits[0], (edits[1][0], edits[1][0])]]:
        with pytest.raises(ValueError):
            fingerprints([dict(row, reference_patch=patch(row["file_path"], bad))], "eval")
    with pytest.raises(ValueError):
        fingerprints([dict(row, reference_patch=row["reference_patch"] + "\n```")], "eval")


@pytest.mark.parametrize("lang", EXT)
def test_context_required(lang):
    task = DiffTask.from_dict(generate(lang, "eval", 2, 0))
    hunks = parse_patch(task.reference_patch)
    assert len(hunks) == 4
    for path, old, new in hunks:
        _, result = apply_patch(task, patch(path, [(old[-1], new[-1])]))
        assert "SEARCH not unique" in result.patch_error
    code, result = apply_patch(task, task.reference_patch)
    assert code and result.patch_applied and result.changed_lines == 4


@pytest.mark.parametrize("lang", EXT)
def test_live(lang):
    if missing(lang):
        pytest.skip(f"missing {missing(lang)}")
    task = DiffTask.from_dict(generate(lang, "eval", 0, 0))
    edits = [("\n".join(a), "\n".join(b)) for _, a, b in parse_patch(task.reference_patch)]
    for edit in edits:
        partial = verify_diff_candidate(task, patch(task.file_path, [edit]))
        assert partial.compile_pass and not partial.infra_error and not partial.tests_pass
    result = verify_diff_candidate(task, task.reference_patch)
    assert result.tests_pass, result


def test_python_runtime_without_typechecker(tmp_path):
    """Exercise generated local samples even when strict mypy is unavailable."""
    import subprocess
    import sys

    for index in (0, 1, 2):
        task = DiffTask.from_dict(generate("python", "eval", index, 0))
        code, result = apply_patch(task, task.reference_patch)
        assert result.patch_applied
        (tmp_path / task.file_path).write_text(code)
        (tmp_path / "check.py").write_text(task.test_code + "\ntest_reports()\n")
        subprocess.run([sys.executable, "-B", "check.py"], cwd=tmp_path, check=True, timeout=10)
