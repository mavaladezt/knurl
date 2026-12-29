"""Clean-room Diff-R2 codebase catalog and task generator."""

from __future__ import annotations

import hashlib
from itertools import combinations

from .catalog_cpp import CPP_SPECS
from .catalog_go import GO_SPECS
from .catalog_py_a import PYTHON_SPECS_A
from .catalog_py_b import PYTHON_SPECS_B
from .catalog_rust import RUST_SPECS
from .catalog_ts_a import TS_SPECS_A
from .catalog_ts_b import TS_SPECS_B
from .prompts import build_messages, build_repair_feedback, format_reference_answer
from .types import (
    EXT_BY_LANG,
    FORBIDDEN_SUBSTRINGS,
    LANGUAGES,
    MAX_CHAT_CHARS,
    PROTOCOLS,
    CodebaseSpec,
    EditDelta,
    EditTask,
    VerifyResult,
)
from .verifier import apply_candidate, detect_toolchains, run_code_tests, verify_candidate

MULTI_INTROS = (
    "Apply the following changes to `{file_path}` while keeping all other behavior intact:",
    "Update `{file_path}` to satisfy all requirements below without modifying unrelated functions:",
    "Make the following surgical edits to `{file_path}`:",
)


def all_specs() -> tuple[CodebaseSpec, ...]:
    """Return all 55 clean-room CodebaseSpecs (45 train + 10 held-out val)."""
    return (
        *PYTHON_SPECS_A,
        *PYTHON_SPECS_B,
        *TS_SPECS_A,
        *TS_SPECS_B,
        *GO_SPECS,
        *RUST_SPECS,
        *CPP_SPECS,
    )


def _locate_unique_span(code: str, block: str, family: str, delta_id: str) -> tuple[int, int]:
    first = code.find(block)
    if first == -1:
        raise ValueError(f"{family}/{delta_id}: old_block not found in base_code")
    second = code.find(block, first + 1)
    if second != -1:
        raise ValueError(f"{family}/{delta_id}: old_block is not unique in base_code")
    return first, first + len(block)


def _wrap_test_block(language: str, snippet: str) -> str:
    body = snippet.strip("\n")
    if not body.strip():
        return ""
    if language in ("typescript", "go", "rust", "cpp"):
        return "{\n" + body + "\n}"
    return body


def _compose_test_code(spec: CodebaseSpec, active_ids: set[str]) -> str:
    parts = [spec.test_header, _wrap_test_block(spec.language, spec.base_tests)]
    for d in spec.deltas:
        if d.delta_id in active_ids:
            parts.append(_wrap_test_block(spec.language, d.test_body))
        elif d.base_behavior_test:
            parts.append(_wrap_test_block(spec.language, d.base_behavior_test))
    parts.append(spec.test_footer)
    return "\n".join(p.rstrip("\n") for p in parts if p) + "\n"


def _apply_deltas_to_base(
    spec: CodebaseSpec,
    selected: tuple[EditDelta, ...],
) -> tuple[str, tuple[tuple[str, str], ...]]:
    located: list[tuple[int, int, EditDelta]] = []
    for d in selected:
        start, end = _locate_unique_span(spec.base_code, d.old_block, spec.family, d.delta_id)
        located.append((start, end, d))
    located.sort(key=lambda x: x[0])
    for i in range(len(located) - 1):
        if located[i][1] > located[i + 1][0]:
            raise ValueError(
                f"{spec.family}: overlapping deltas {located[i][2].delta_id} and {located[i + 1][2].delta_id}"
            )
    pieces: list[str] = []
    cursor = 0
    hunks: list[tuple[str, str]] = []
    for start, end, d in located:
        pieces.append(spec.base_code[cursor:start])
        pieces.append(d.new_block)
        cursor = end
        hunks.append((d.old_block, d.new_block))
    pieces.append(spec.base_code[cursor:])
    return "".join(pieces), tuple(hunks)


def _format_instruction(spec: CodebaseSpec, selected: tuple[EditDelta, ...], task_id: str) -> str:
    if len(selected) == 1:
        return selected[0].instruction.strip()
    h = int.from_bytes(hashlib.sha256(task_id.encode()).digest()[:4], "big")
    intro = MULTI_INTROS[h % len(MULTI_INTROS)].format(file_path=spec.file_path)
    # Deterministic order shuffle for natural phrasing
    ordered = sorted(
        selected,
        key=lambda d: hashlib.sha256(f"{task_id}:{d.delta_id}".encode()).hexdigest(),
    )
    bullets = "\n".join(f"- {d.instruction.strip()}" for d in ordered)
    return f"{intro}\n{bullets}"


def build_tasks_for_spec(spec: CodebaseSpec) -> list[EditTask]:
    """Generate all 1-, 2-, and 3-hunk non-overlapping EditTasks for a CodebaseSpec."""
    # Validate all deltas first
    for d in spec.deltas:
        _locate_unique_span(spec.base_code, d.old_block, spec.family, d.delta_id)

    tasks: list[EditTask] = []
    n = len(spec.deltas)
    for k in (1, 2, 3):
        for idxs in combinations(range(n), k):
            selected = tuple(spec.deltas[i] for i in idxs)
            try:
                target_code, hunks = _apply_deltas_to_base(spec, selected)
            except ValueError:
                continue
            delta_ids = tuple(d.delta_id for d in selected)
            slug = "__".join(delta_ids)
            task_id = f"{spec.family}__h{k}__{slug}"
            touched = tuple(sorted({s for d in selected for s in d.touched_symbols}))
            untouched = tuple(s for s in spec.all_symbols if s not in set(touched))
            test_code = _compose_test_code(spec, set(delta_ids))
            instruction = _format_instruction(spec, selected, task_id)
            tasks.append(
                EditTask(
                    task_id=task_id,
                    family=spec.family,
                    language=spec.language,
                    split=spec.split,
                    file_path=spec.file_path,
                    instruction=instruction,
                    original_code=spec.base_code,
                    target_code=target_code,
                    test_code=test_code,
                    num_hunks=k,
                    delta_ids=delta_ids,
                    touched_symbols=touched,
                    untouched_symbols=untouched,
                    hunks=hunks,
                    hard_candidate=(k >= 2),
                )
            )
    return tasks


def build_all_tasks() -> list[EditTask]:
    """Build all unique verified EditTasks across all 55 codebases."""
    seen_families: set[str] = set()
    all_tasks: list[EditTask] = []
    for spec in all_specs():
        if spec.family in seen_families:
            raise ValueError(f"Duplicate family: {spec.family}")
        seen_families.add(spec.family)
        all_tasks.extend(build_tasks_for_spec(spec))
    return all_tasks


__all__ = [
    "CodebaseSpec",
    "EditDelta",
    "EditTask",
    "VerifyResult",
    "EXT_BY_LANG",
    "FORBIDDEN_SUBSTRINGS",
    "LANGUAGES",
    "MAX_CHAT_CHARS",
    "PROTOCOLS",
    "all_specs",
    "apply_candidate",
    "build_all_tasks",
    "build_messages",
    "build_repair_feedback",
    "build_tasks_for_spec",
    "detect_toolchains",
    "format_reference_answer",
    "run_code_tests",
    "verify_candidate",
]
