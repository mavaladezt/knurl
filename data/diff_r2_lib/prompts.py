"""Prompt templates and reference-answer formatters for all 3 Diff-R2 protocols."""

from __future__ import annotations

import difflib
import hashlib

from .types import EditTask

LANG_DISPLAY = {
    "python": "Python",
    "typescript": "TypeScript",
    "go": "Go",
    "rust": "Rust",
    "cpp": "C++",
}

FENCE_LANG = {
    "python": "python",
    "typescript": "typescript",
    "go": "go",
    "rust": "rust",
    "cpp": "cpp",
}

UNIFIED_DIFF_SYSTEMS = (
    (
        "You are an expert software engineer specializing in precise code edits. "
        "Apply only the requested changes and preserve all unrelated behavior and APIs. "
        "Return only a single valid unified diff inside one ```diff code block."
    ),
    (
        "You are a senior systems and application engineer. Make minimal, surgical edits "
        "to fulfill the specification without modifying untouched functions. "
        "Output only one ```diff fenced unified diff patch with standard --- a/<file> and +++ b/<file> headers."
    ),
    (
        "Produce a clean, exact unified diff patch implementing the requested changes. "
        "Do not alter unrelated code or add suppressions. Respond with only one ```diff block."
    ),
)

SEARCH_REPLACE_SYSTEMS = (
    (
        "Fix the requested code. Preserve public APIs and tests. No suppressions or unsafe shortcuts. "
        "Return only one diff-edit fence containing one or more edits. SEARCH must match unique complete lines exactly. "
        "Keep total searches and changes within 60% of the file.\n"
        "```diff-edit\n"
        "<<<<<<< SEARCH {file_path}\n"
        "old lines\n"
        "=======\n"
        "new lines\n"
        ">>>>>>> REPLACE\n"
        "```"
    ),
    (
        "You are an expert engineer making surgical edits. Keep untouched functions and APIs intact. "
        "Return only a single ```diff-edit block using exact unique complete-line SEARCH/REPLACE hunks:\n"
        "```diff-edit\n"
        "<<<<<<< SEARCH {file_path}\n"
        "existing lines\n"
        "=======\n"
        "updated lines\n"
        ">>>>>>> REPLACE\n"
        "```"
    ),
)

WHOLE_FILE_SYSTEMS_PY = (
    # Matches eval/run_canitedit.py verbatim
    "You are an expert Python engineer. Return only the complete updated Python file in one ```python code block.",
    "You are a senior Python software engineer. Apply the edit cleanly without changing unrelated functions, and return only the complete updated file inside one ```python code block.",
)

WHOLE_FILE_SYSTEMS_OTHER = (
    "You are an expert {lang_name} engineer. Return only the complete updated {lang_name} file in one ```{fence} code block.",
    "You are a senior {lang_name} software engineer. Apply the requested edit surgically while preserving all untouched logic. Output only the complete updated file inside one ```{fence} code block.",
)


def _variant_idx(task_id: str, salt: str, n: int) -> int:
    digest = hashlib.sha256(f"{task_id}:{salt}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % n


def build_messages(task: EditTask, protocol: str) -> list[dict[str, str]]:
    """Build (system, user) chat messages matching the exact target edit protocol."""
    lang_name = LANG_DISPLAY[task.language]
    fence = FENCE_LANG[task.language]
    code = task.original_code.rstrip()
    instr = task.instruction.strip()

    if protocol == "unified_diff":
        sys_prompt = UNIFIED_DIFF_SYSTEMS[_variant_idx(task.task_id, "ud_sys", len(UNIFIED_DIFF_SYSTEMS))]
        v = _variant_idx(task.task_id, "ud_usr", 2)
        if v == 0:
            user = (
                f"### File: `{task.file_path}`\n"
                f"```{fence}\n{code}\n```\n\n"
                f"### Requested Edit\n{instr}\n\n"
                f"Provide a minimal unified diff targeting `{task.file_path}` inside a single ```diff block."
            )
        else:
            user = (
                f"Edit `{task.file_path}` according to the specification below. "
                "Keep all unspecified behavior intact.\n\n"
                f"{instr}\n\n"
                f"{task.file_path}\n```{fence}\n{code}\n```\n\n"
                "Return only one ```diff fenced unified diff patch."
            )
        return [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user}]

    if protocol == "whole_file":
        if task.language == "python":
            sys_prompt = WHOLE_FILE_SYSTEMS_PY[_variant_idx(task.task_id, "wf_sys", len(WHOLE_FILE_SYSTEMS_PY))]
        else:
            tmpl = WHOLE_FILE_SYSTEMS_OTHER[_variant_idx(task.task_id, "wf_sys", len(WHOLE_FILE_SYSTEMS_OTHER))]
            sys_prompt = tmpl.format(lang_name=lang_name, fence=fence)
        v = _variant_idx(task.task_id, "wf_usr", 2)
        if v == 0 or task.language == "python":
            # Closely matches eval/run_canitedit.py prompt style
            user = (
                f"### Current {lang_name} File\n```{fence}\n{code}\n```\n\n"
                f"### Edit Instruction\n{instr}\n\n"
                f"Apply the requested edit cleanly while preserving all existing behavior not changed by the instruction. "
                f"Return only the complete updated {lang_name} file inside one ```{fence} code block."
            )
        else:
            user = (
                f"### File (`{task.file_path}`)\n```{fence}\n{code}\n```\n\n"
                f"### Task\n{instr}\n\n"
                f"Update `{task.file_path}` surgically without modifying unrelated functions. "
                f"Return only the full updated file in a single ```{fence} block."
            )
        return [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user}]

    if protocol == "search_replace":
        tmpl = SEARCH_REPLACE_SYSTEMS[_variant_idx(task.task_id, "sr_sys", len(SEARCH_REPLACE_SYSTEMS))]
        sys_prompt = tmpl.format(file_path=task.file_path)
        user = (
            f"{instr}\n\n"
            f"{task.file_path}\n"
            f"```{fence}\n{code}\n```"
        )
        return [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user}]

    raise ValueError(f"Unsupported protocol: {protocol}")


def format_reference_answer(task: EditTask, protocol: str) -> str:
    """Format the verified reference target code into the requested edit protocol."""
    if protocol == "whole_file":
        fence = FENCE_LANG[task.language]
        return f"```{fence}\n{task.target_code.rstrip()}\n```"

    if protocol == "unified_diff":
        old_lines = task.original_code.splitlines(keepends=True)
        new_lines = task.target_code.splitlines(keepends=True)
        if old_lines and not old_lines[-1].endswith("\n"):
            old_lines[-1] += "\n"
        if new_lines and not new_lines[-1].endswith("\n"):
            new_lines[-1] += "\n"
        diff_lines = list(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"a/{task.file_path}",
                tofile=f"b/{task.file_path}",
                n=3,
            )
        )
        body = "".join(diff_lines).rstrip("\n")
        return f"```diff\n{body}\n```"

    if protocol == "search_replace":
        blocks = []
        for old_block, new_block in task.hunks:
            blocks.append(
                f"<<<<<<< SEARCH {task.file_path}\n"
                f"{old_block}\n"
                f"=======\n"
                f"{new_block}\n"
                f">>>>>>> REPLACE\n"
            )
        return "```diff-edit\n" + "".join(blocks) + "```"

    raise ValueError(f"Unsupported protocol: {protocol}")


def build_repair_feedback(task: EditTask, protocol: str, error_text: str) -> dict[str, str]:
    """Construct concise Turn-2 repair feedback for repair@2 -> pass@1 self-distillation."""
    err = (error_text or "Verification failed.").strip()[-2200:]
    if protocol == "unified_diff":
        hint = f"Return a corrected complete ```diff unified diff against the original `{task.file_path}`."
    elif protocol == "search_replace":
        hint = f"Return a corrected complete ```diff-edit SEARCH/REPLACE patch against the original `{task.file_path}`."
    else:
        fence = FENCE_LANG[task.language]
        hint = f"Return the corrected complete updated file inside one ```{fence} code block."
    return {
        "role": "user",
        "content": f"Your previous edit failed verification:\n```\n{err}\n```\nFix the issue and retry against the original file. {hint}",
    }
