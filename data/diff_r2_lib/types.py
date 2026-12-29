"""Core dataclasses and constants for Diff-R2 verified self-distillation."""

from __future__ import annotations

from dataclasses import dataclass, field

PROTOCOLS = ("unified_diff", "whole_file", "search_replace")
LANGUAGES = ("python", "typescript", "go", "rust", "cpp")

EXT_BY_LANG = {
    "python": "py",
    "typescript": "ts",
    "go": "go",
    "rust": "rs",
    "cpp": "cpp",
}

FORBIDDEN_SUBSTRINGS = (
    "exercism",
    "california_schools",
    "card_games",
    "codebase_community",
    "debit_card_specializing",
    "european_football_2",
    "student_club",
    "thrombosis_prediction",
    "toxicology",
    "formula_1",
    "humaneval",
    "mbpp",
    "canitedit",
    "livecodebench",
)

MAX_CHAT_CHARS = 12288


@dataclass(frozen=True)
class EditDelta:
    """One atomic, surgical edit to a distinct region of a codebase."""

    delta_id: str
    instruction: str
    old_block: str
    new_block: str
    touched_symbols: tuple[str, ...]
    test_body: str
    base_behavior_test: str = ""
    difficulty: str = "medium"


@dataclass(frozen=True)
class CodebaseSpec:
    """A realistic 80-200 line multi-function file with orthogonal edit deltas."""

    family: str
    language: str
    split: str  # "train" or "val"
    file_path: str
    base_code: str
    all_symbols: tuple[str, ...]
    test_header: str
    base_tests: str
    test_footer: str
    deltas: tuple[EditDelta, ...]


@dataclass(frozen=True)
class EditTask:
    """One concrete 1-3 hunk editing task derived from a CodebaseSpec."""

    task_id: str
    family: str
    language: str
    split: str  # "train" or "val"
    file_path: str
    instruction: str
    original_code: str
    target_code: str
    test_code: str
    num_hunks: int
    delta_ids: tuple[str, ...]
    touched_symbols: tuple[str, ...]
    untouched_symbols: tuple[str, ...]
    hunks: tuple[tuple[str, str], ...]  # (old_block, new_block) in file order
    hard_candidate: bool = False


@dataclass
class VerifyResult:
    """Structured outcome of applying, checking, compiling, and testing a candidate."""

    protocol: str
    format_valid: bool = False
    patch_applied: bool = False
    surgical_ok: bool = False
    compile_pass: bool = False
    tests_pass: bool = False
    anti_cheat_triggered: bool = False
    error: str = ""
    stdout: str = ""
    stderr: str = ""
    changed_lines: int = 0
    infra_error: str = ""
    skipped_toolchain: bool = False
    applied_code: str = ""
    violations: list[str] = field(default_factory=list)
