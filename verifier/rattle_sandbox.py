"""Verify Rattle tasks. Run untrusted programs only on an isolated host."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIBS = ("core", "os", "access", "heap", "global", "alloc", "std")
DEFAULT_PROOF = """from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

pub from Rattle.core.specs.Lemmas.Auto use auto as default_tactic
"""


def rattle_root() -> Path:
    return (
        Path(os.environ.get("KNURL_RATTLE_ROOT", ROOT / "data/raw/rattle/rattle"))
        .expanduser()
        .resolve()
    )


@dataclass
class RattleTask:
    task_id: str
    category: str
    family: str
    prompt: str
    broken_code: str
    reference_code: str
    verify_mode: str
    use_std: bool = False
    specs_antt: str = ""
    proofs_antt: str = ""
    invariants_antt: str = ""
    test_main: str = ""
    expected_stdout: str = ""
    locked_snippets: list[str] = field(default_factory=list)
    allow_dialect_rust: bool = False
    allow_unconfined: bool = False
    edit_target: str = "lib.rt"

    max_requires_clauses: int | None = None

    def __post_init__(self):
        if self.verify_mode not in {"prove", "compile_run", "both"}:
            raise ValueError(self.verify_mode)
        if self.edit_target not in self.files():
            raise ValueError(self.edit_target)

    def files(self):
        # For AnTT edits broken_code holds the immutable Rattle client.
        return {
            "lib.rt": self.broken_code,
            "specs/Lib.antt": self.specs_antt,
            "proofs/Lib.antt": self.proofs_antt,
            "proofs/Invariants.antt": self.invariants_antt,
        }

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


@dataclass
class RattleVerificationResult:
    passed: bool = False
    compiled: bool = False
    proved: bool = False
    anti_cheat: bool = False  # True when a violation was detected.
    anti_cheat_reason: str = ""
    diagnostics: str = ""
    raw_output: str = ""
    elapsed_s: float = 0.0
    reward: float = 0.0
    infra_error: str = ""

    def to_dict(self):
        return asdict(self)


def extract_rattle_code(text: str, edit_target: str | None = None) -> str:
    text = re.sub(r"^\s*<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    blocks = re.findall(
        r"^```(rattle|rust|antt)?[ \t]*\r?\n(.*?)^```[ \t]*\r?$",
        text,
        re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )
    tags = {"rattle", "rust", "antt"}
    if edit_target:
        tags = {"antt"} if edit_target.endswith(".antt") else {"rattle", "rust"}
    for allowed in (tags, {""}):
        for tag, body in reversed(blocks):
            if tag.lower() in allowed and body.strip():
                return body.strip()
    return ""


LITERAL = r'"(?:\\.|[^"\\])*"'
RATTLE_TRIVIA = re.compile(LITERAL + r"|//[^\n]*|/\*")
BLOCK_DELIMITER = re.compile(r"/\*|\*/")
REQUIRES = re.compile(r"\brequires\s*\{")


def strip_comments(code, antt=False):
    if antt:
        return re.sub(f"({LITERAL})|--(?!unproved)[^\\n]*", lambda m: m[1] or " ", code)
    # Block comments may nest. A lock inside the outer comment is still inactive.
    pieces = []
    start = 0
    while match := RATTLE_TRIVIA.search(code, start):
        pieces.append(code[start : match.start()])
        start = match.end()
        if match[0].startswith('"'):
            pieces.append(match[0])
            continue
        pieces.append(" ")
        if match[0] == "/*":
            depth = 1
            for delimiter in BLOCK_DELIMITER.finditer(code, start):
                depth += 1 if delimiter[0] == "/*" else -1
                if not depth:
                    start = delimiter.end()
                    break
            else:
                start = len(code)
    pieces.append(code[start:])
    return "".join(pieces)


def _tokens(code):
    return re.findall(r'"(?:\\.|[^"\\])*"|\w+|[^\s\w]', code)


def check_rattle_anti_cheat(code: str, task: RattleTask) -> tuple[bool, str]:
    rules = [
        r"\baxiom\b",
        r"\bproved\s*=\s*false\b",
        r"--unproved",
        r"\b(?:todo|unimplemented)\s*!",
        r"\bstd\s*::\s*process\s*::\s*exit\b",
    ]
    if not task.allow_dialect_rust:
        rules.append(r"#!?\[dialect\(Rust\)\]")
    if not task.allow_unconfined:
        rules.append(r"#!?\[unconfined\]")
    antt = task.edit_target.endswith(".antt")
    uncommented = strip_comments(code, antt)
    source = re.sub(LITERAL, " ", uncommented)
    if not antt:
        limit = task.max_requires_clauses
        reference = re.sub(LITERAL, " ", strip_comments(task.reference_code))
        if limit is None:
            limit = len(REQUIRES.findall(reference))
        if len(REQUIRES.findall(source)) > limit:
            return True, "Too many requires clauses"
        for clause in re.findall(r"\brequires\s*\{([^{}]*)\}", source):
            expr = re.sub(r"[()\s]", "", clause)
            if expr.lower() in {"false", "⊥", "0≡1", "1≡0"}:
                return True, "Unsatisfiable requires clause"
    for rule in rules:
        if match := re.search(
            rule,
            re.sub(r"\s+", "", source) if rule.startswith("#") else source,
            re.IGNORECASE,
        ):
            return True, match[0]
    tokens = _tokens(uncommented)
    for lock in task.locked_snippets:
        part = _tokens(lock)
        if not any(tokens[i : i + len(part)] == part for i in range(len(tokens))):
            return True, (
                "A required declaration, bound, or contract is missing or incorrect. "
                "Re-read the task requirements."
            )
    return False, ""


def _logic_args(wrapper: Path) -> list[str]:
    script = wrapper.read_text().replace("\\\n", " ")
    flags = []
    for value in re.findall(
        r"""--logic(?:['"]?\s+|=)("[^"]+"|'[^']+'|[^\s'"]+)""", script
    ):
        entry = shlex.split(value)[0]
        if "=" in entry and entry not in flags:
            flags.append(entry)
    if not flags:
        raise ValueError("No --logic arguments in a.dev")
    return [arg for entry in flags for arg in ("--logic", entry)]


def _theorem(root, tmp, task, files, threads):
    bazel = root / "bazel-bin"
    wrapper = bazel / "tests/programs/separate/a/a.dev"
    args = [
        "theorem",
        "--threads",
        str(threads),
        "--untracked",
        "--trial",
        "--output",
        str(tmp / "theorem"),
        "--crate-name",
        "candidate",
        "--logic-hashes",
        "bazel/logic.hashes",
        "--checked-logic",
        "bazel/checked_logic",
        *_logic_args(wrapper),
    ]
    for lib in LIBS if task.use_std else LIBS[:1]:
        for flag, suffix in (
            ("--interface", "rti"),
            ("--contracts", "contracts"),
            ("--records", "contracts.records"),
        ):
            args.extend([flag, str(bazel / "library" / lib / f"{lib}.{suffix}")])
    for name, content in files.items():
        if name == "lib.rt" or not content:
            continue
        path = tmp / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(content)
        args.extend(
            ["--spec" if name.startswith("specs/") else "--antt", f"{path.name}={path}"]
        )
    return args + [str(tmp / "src/lib.rt")], Path(str(wrapper) + ".runfiles/_main")


def _build(tmp):
    args = [
        "build",
        "--unproved",
        "--crate-name",
        "candidate",
        "--output",
        str(tmp / "program"),
        "--library-crates",
        ",".join(LIBS),
    ]
    for i, lib in enumerate(LIBS):
        args.append(",".join([f"{lib}=library/{lib}/src/lib.rt", *LIBS[:i]]))
    return args + [f"candidate={tmp}/main.rt,core,std"]


def verify_rattle_solution(
    task: RattleTask, candidate_code: str, timeout_s=30, *, threads=4
) -> RattleVerificationResult:
    start = time.monotonic()
    result = RattleVerificationResult()
    if not candidate_code.strip():
        result.diagnostics = "Missing solution"
        return result
    result.anti_cheat, result.anti_cheat_reason = check_rattle_anti_cheat(
        candidate_code, task
    )
    if result.anti_cheat:
        result.diagnostics = result.anti_cheat_reason
        result.reward = -0.5
        return result

    root = rattle_root()
    binary = root / "build/rattle"
    files = task.files()
    files[task.edit_target] = candidate_code
    files["proofs/Lib.antt"] = files["proofs/Lib.antt"] or DEFAULT_PROOF
    source = files["lib.rt"]
    with tempfile.TemporaryDirectory(prefix="knurl-rattle-") as directory:
        tmp = Path(directory)

        def run(args, cwd):
            return subprocess.run(
                args,
                cwd=cwd,
                timeout=timeout_s - (time.monotonic() - start),
                capture_output=True,
                text=True,
                errors="replace",
                check=True,
            )

        try:
            if task.verify_mode != "compile_run":
                (tmp / "src").mkdir()
                (tmp / "src/lib.rt").write_text(source)
                args, cwd = _theorem(root, tmp, task, files, threads)
                run([binary, *args], cwd)
                result.proved = result.compiled = True
            if task.verify_mode != "prove":
                result.compiled = False
                (tmp / "main.rt").write_text(source + "\n" + task.test_main)
                run([binary, *_build(tmp)], root)
                result.compiled = True
                output = run([tmp / "program"], tmp)
                if output.stdout.strip() != task.expected_stdout.strip():
                    result.diagnostics = "Unexpected program output"
            result.passed = not result.diagnostics
        except subprocess.CalledProcessError as exc:
            if result.compiled:
                result.diagnostics = "Runtime test failed"
            else:
                result.diagnostics = (
                    exc.stderr + exc.stdout
                ).strip() or "Rattle failed"
                if task.test_main and exc.cmd[1] == "build":
                    result.diagnostics = "Compilation failed with hidden test driver"
        except subprocess.TimeoutExpired:
            result.diagnostics = f"TIMEOUT after {timeout_s}s"
        except (OSError, ValueError) as exc:
            result.infra_error = result.diagnostics = str(exc)
        result.diagnostics = result.diagnostics.replace(directory + "/", "").replace(
            directory, "<tmp>"
        )
        result.infra_error = result.diagnostics if result.infra_error else ""
        result.raw_output = result.diagnostics
    result.elapsed_s = time.monotonic() - start
    if not result.infra_error:
        result.reward = 1.0 if result.passed else (0.4 if result.compiled else 0.1)
    return result
