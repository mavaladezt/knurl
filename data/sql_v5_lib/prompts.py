"""Production SQL system prompts and >=10 natural user prompt phrasings."""

from __future__ import annotations

import hashlib

# Read-only / query system prompts (aligned with production Knurl & BIRD-style SQLite evals)
QUERY_SYSTEM_PROMPTS: tuple[str, ...] = (
    "Write one SQLite query in a single ```sql code block. Return only the requested columns in order. Qualify joined columns and quote special identifiers.",
    "You are an expert SQLite 3.46+ assistant. Answer the user's request with one executable SQLite query inside a single ```sql code block. Do not include commentary outside the code block.",
    "Translate the specification into a single read-only SQLite 3.46+ query wrapped in one ```sql fenced block. Return the exact columns in the requested order.",
    "You are a SQLite specialist. Return only the complete executable SQL in one ```sql code block. Qualify ambiguous column names across joins and handle NULLs and zero denominators safely.",
)

# Write / UPSERT / Trigger-capable system prompts (never contradict with 'read-only')
WRITE_SYSTEM_PROMPTS: tuple[str, ...] = (
    "Write valid SQLite 3.46+ SQL in a single ```sql code block. Foreign keys are enabled. Avoid pragmas, extensions, attached databases, and transaction control. Return only the complete SQL in one ```sql code block.",
    "You are a SQLite 3.46+ specialist. Return only the complete executable SQL statement inside a single ```sql code block, with no extra commentary.",
)

# 10 natural user prompt templates
USER_PHRASINGS: tuple[tuple[str, bool], ...] = (
    # (template_string, use_hints)
    (
        "-- SQLite schema ({domain_title}):\n{schema}\n\n"
        "-- Question:\n{question}\n\n"
        "-- Expected output columns (in order): {columns}\n"
        "-- Notes: {notes}",
        True,
    ),
    (
        "Schema (SQLite 3.46+):\n```sql\n{schema}\n```\n\n"
        "Question: {question}\n"
        "Return columns: {columns}.\n"
        "Requirements: {notes}",
        True,
    ),
    (
        "## Database Schema ({domain_title})\n```sql\n{schema}\n```\n\n"
        "## Task\n{question}\n\n"
        "## Output Specification\n"
        "- Columns (exact order): {columns}\n"
        "- Rules: {notes}",
        False,
    ),
    (
        "Given the following SQLite database for {domain_title}:\n\n{schema}\n\n"
        "Write SQL to answer: {question}\n"
        "Columns to return: {columns}\n"
        "Constraints: {notes}",
        True,
    ),
    (
        "Database: {domain_title} (SQLite 3.46+)\n\n{schema}\n\n"
        "Request:\n{question}\n\n"
        "Output columns: {columns}\n"
        "Evidence / edge cases: {notes}",
        True,
    ),
    (
        "### SQLite Tables\n```sql\n{schema}\n```\n\n"
        "### Behavioral Specification\n{question}\n\n"
        "Produce columns `{columns}` in that exact order. {notes}",
        False,
    ),
    (
        "You have access to this SQLite schema ({domain_title}):\n```sql\n{schema}\n```\n\n"
        "Task: {question}\n"
        "Select/output exactly: {columns}.\n"
        "Details: {notes}",
        False,
    ),
    (
        "-- Domain: {domain_title}\n{schema}\n\n"
        "Write a single SQLite 3.46+ statement for the following requirement:\n"
        "{question}\n"
        "Expected columns: {columns}\n"
        "Additional guidance: {notes}",
        True,
    ),
    (
        "SQLite 3.46+ Schema:\n{schema}\n\n"
        "Goal: {question}\n"
        "Target result columns: {columns}.\n"
        "Important: {notes}",
        False,
    ),
    (
        "## {domain_title} — SQLite Schema\n```sql\n{schema}\n```\n\n"
        "## Specification\n{question}\n\n"
        "Return `{columns}` in order. {notes}",
        True,
    ),
)

WRITE_PHRASINGS: tuple[tuple[str, bool], ...] = (
    (
        "Schema (SQLite 3.46+):\n```sql\n{schema}\n```\n\n"
        "Task: {question}\n"
        "Verification details: {notes}",
        True,
    ),
    (
        "## Database Schema ({domain_title})\n```sql\n{schema}\n```\n\n"
        "## Write/DDL Specification\n{question}\n\n"
        "## Requirements\n{notes}",
        False,
    ),
    (
        "-- SQLite 3.46+ schema ({domain_title}):\n{schema}\n\n"
        "-- Specification:\n{question}\n"
        "-- Rules: {notes}",
        True,
    ),
    (
        "Given the SQLite 3.46+ tables for {domain_title}:\n```sql\n{schema}\n```\n\n"
        "{question}\n\n"
        "Constraints: {notes}",
        False,
    ),
)


def _stable_index(key: str, mod: int) -> int:
    h = hashlib.sha256(key.encode()).digest()
    return int.from_bytes(h[:4], "big") % mod


def format_task_prompts(
    task_id: str,
    domain_title: str,
    kind: str,
    schema_sql: str,
    schema_with_hints: str,
    question: str,
    columns: str,
    notes: str,
) -> tuple[str, str]:
    """Deterministically pick a production system prompt and natural user prompt phrasing."""
    if kind in ("upsert", "trigger"):
        sys_prompt = WRITE_SYSTEM_PROMPTS[_stable_index(f"sys:{task_id}", len(WRITE_SYSTEM_PROMPTS))]
        tmpl, use_hints = WRITE_PHRASINGS[_stable_index(f"usr:{task_id}", len(WRITE_PHRASINGS))]
        chosen_schema = schema_with_hints if use_hints else schema_sql
        user_prompt = tmpl.format(
            domain_title=domain_title,
            schema=chosen_schema,
            question=question,
            columns=columns,
            notes=notes,
        )
        return sys_prompt, user_prompt

    sys_prompt = QUERY_SYSTEM_PROMPTS[_stable_index(f"sys:{task_id}", len(QUERY_SYSTEM_PROMPTS))]
    tmpl, use_hints = USER_PHRASINGS[_stable_index(f"usr:{task_id}", len(USER_PHRASINGS))]
    chosen_schema = schema_with_hints if use_hints else schema_sql
    user_prompt = tmpl.format(
        domain_title=domain_title,
        schema=chosen_schema,
        question=question,
        columns=columns,
        notes=notes,
    )
    return sys_prompt, user_prompt
