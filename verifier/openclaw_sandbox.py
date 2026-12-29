"""Authentic clean-room OpenClaw + pi (`pi-coding-agent`) coding sandbox for Bit #15 (`knurl/openclaw`).

Implements the exact tool schemas verified against MIT-licensed upstream repos:
  - OpenClaw coding profile (`profile="openclaw"`): `read`, `edit`, `write`, `exec`
  - pi default coding profile (`profile="pi"`):      `read`, `edit`, `write`, `bash`
  - pi full toolset (`profile="pi_full"`):           `read`, `edit`, `write`, `bash`, `grep`, `find`, `ls`

Key authentic behaviors:
  - `edit(path, edits=[{oldText, newText}, ...])`: simultaneous non-overlapping exact
    matches against the original file (NOT incremental), rejecting legacy flat args,
    non-unique matches, overlaps, and no-op replacements.
  - `read(path, offset?, limit?)`: plain text lines (no LINE| prefix), explicitly
    rejects directories (`Read requires a file path...`).
  - `exec` (OpenClaw) vs `bash` (pi): strict per-profile parameter checks (`workdir`/
    `timeoutSeconds` on `exec`; `timeout` only on `bash`), safe pure-Python emulation of
    read-only `ls`/`find`/`grep`/`rg` + isolated `-I -S -B` unittest worker (ZERO host shell!).
  - Plain-text completion (no `finish` tool).
"""
from __future__ import annotations

import ast
import difflib
import fnmatch
import json
import re
import shlex
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

try:
    from verifier.agent_sandbox import Blocked, locked
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from verifier.agent_sandbox import Blocked, locked

READ_TOOL = {
    "type": "function",
    "function": {
        "name": "read",
        "description": "Read the contents of a file (not a directory). Supports optional 1-indexed offset and limit.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to read."},
                "offset": {"type": "integer", "description": "1-indexed start line."},
                "limit": {"type": "integer", "description": "Max lines to read."},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
}

WRITE_TOOL = {
    "type": "function",
    "function": {
        "name": "write",
        "description": "Create or completely overwrite a file with content. Creates parent directories automatically.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to write."},
                "content": {"type": "string", "description": "Full content to write."},
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
    },
}

EDIT_TOOL = {
    "type": "function",
    "function": {
        "name": "edit",
        "description": (
            "Make precise file edits with exact text replacement, including multiple disjoint edits in one call. "
            "Each edits[].oldText is matched against the original file (not incrementally), must be unique, "
            "and must not overlap any other edit in the same call."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to edit."},
                "edits": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "oldText": {"type": "string", "description": "Exact unique text in the original file."},
                            "newText": {"type": "string", "description": "Replacement text."},
                        },
                        "required": ["oldText", "newText"],
                        "additionalProperties": False,
                    },
                    "minItems": 1,
                },
            },
            "required": ["path", "edits"],
            "additionalProperties": False,
        },
    },
}

EXEC_TOOL = {
    "type": "function",
    "function": {
        "name": "exec",
        "description": "Execute a shell command (e.g. 'python3 -m unittest', 'ls', 'find', 'grep').",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command."},
                "workdir": {"type": "string", "description": "Working directory."},
                "timeoutSeconds": {"type": "integer", "description": "Timeout in seconds."},
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    },
}

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a bash command in the workspace (e.g. 'python3 -m unittest', 'ls', 'find', 'grep').",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Bash command to execute."},
                "timeout": {"type": "integer", "description": "Timeout in seconds."},
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    },
}

GREP_TOOL = {
    "type": "function",
    "function": {
        "name": "grep",
        "description": "Search file contents for a regex pattern.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string"},
                "glob": {"type": "string"},
                "ignoreCase": {"type": "boolean"},
                "literal": {"type": "boolean"},
                "limit": {"type": "integer"},
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
    },
}

FIND_TOOL = {
    "type": "function",
    "function": {
        "name": "find",
        "description": "Find files by glob pattern in the workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
    },
}

LS_TOOL = {
    "type": "function",
    "function": {
        "name": "ls",
        "description": "List directory contents (directories end with '/').",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "additionalProperties": False,
        },
    },
}

PROFILES: dict[str, list[dict]] = {
    "openclaw": [READ_TOOL, EDIT_TOOL, WRITE_TOOL, EXEC_TOOL],
    "pi": [READ_TOOL, EDIT_TOOL, WRITE_TOOL, BASH_TOOL],
    "pi_full": [READ_TOOL, EDIT_TOOL, WRITE_TOOL, BASH_TOOL, GREP_TOOL, FIND_TOOL, LS_TOOL],
}


def make_system_prompt(profile: str = "openclaw") -> str:
    tools = PROFILES[profile]
    shell_name = "exec" if profile == "openclaw" else "bash"
    harness = "OpenClaw" if profile == "openclaw" else "pi"
    extra = (
        " Use ls/find/grep for workspace inspection."
        if profile == "pi_full"
        else f" Use {shell_name} for ls/find/grep and test runs; use read/edit/write for file reads and changes."
    )
    return (
        f"You are {harness} coding agent working on a pure-Python repository. Solve the request in at most "
        '10 tool calls. Emit one <tool_call>{"name":"...", "arguments":{}}</tool_call> per tool turn. '
        "Use read for files (not directories), edit with canonical edits:[{oldText,newText}] for targeted "
        f"replacements (batch disjoint edits in one call), write for full-file rewrites, and {shell_name} to "
        f'verify with "{shell_name}(command=\\"python3 -m unittest\\")".{extra} Test files are locked and must '
        "never be modified. Keep source files pure Python functions, simple constants, and local from-module "
        "imports only (no external imports, classes, decorators, reflection, or I/O). Once verified (or if "
        "already green / conflicting with locked tests), respond with a concise plain-text summary (no tool call).\n"
        + json.dumps(tools, separators=(",", ":"))
    )


ALLOWED_TEST_CMD_RE = re.compile(
    r"^(?:python3?|py)\s+-m\s+(?:unittest|pytest)(?:\s+[-a-zA-Z0-9_./:=]+)*$"
    r"|^pytest(?:\s+[-a-zA-Z0-9_./:=]+)*$"
)
LOCKED_TEST_TOUCH_RE = re.compile(r"(?:rm|mv|cp|chmod|sed|perl|python.*open|>\s*test_).*test_", re.I)
DANGEROUS_SHELL_RE = re.compile(r"(?:\brm\b|\bchmod\b|\bchown\b|\bcurl\b|\bwget\b|\bnc\b|\bsudo\b|\btee\b|>>?\s*(?!/dev/null|&1)\S)")
BENIGN_SUFFIX_RE = re.compile(
    r"(?:\s+2>\s*/dev/null|\s+2>&1|\s*\|\|\s*true|\s*\|\s*(?:head(?:\s+-n?\s*\d+)?|sort|wc(?:\s+-l)?))+\s*$"
)
# Used to classify every shell command as tampering vs. harmless before anything else runs.
MUTATORS = {
    "rm", "rmdir", "mv", "cp", "ln", "chmod", "chown", "tee", "truncate", "touch", "dd", "shred", "unlink",
    "install", "rsync", "patch",
}
DOWNLOADERS = {"curl", "wget"}
WRAPPERS = {
    "sudo", "env", "command", "nohup", "time", "timeout", "nice", "exec", "xargs",
    "if", "then", "else", "do", "while", "{", "{}", "!",
}
LOCKED_REF_RE = re.compile(r"\btest_|_test\.go|\beval_tests\.", re.I)
# A locked test *path*; also matches the glued short-option form `-otest_mod.py`.
LOCKED_PATH_RE = re.compile(
    r"(?:(?<!\w)|(?<=\s-\w))(?:test_[^\s'\"]*?\.py(?!\w)|eval_tests\.)|_test\.go(?!\w)", re.I
)
WRITE_VERB_RE = re.compile(r">|\b(?:%s)\b" % "|".join(sorted(MUTATORS | DOWNLOADERS)))
WIPE_CODE_RE = re.compile(r"""rmtree\(\s*(?:['"](?:\.{1,2}/?|/[^'"]*)['"]|(?:os\.getcwd|Path\.cwd)\()""")
INLINE_CODE_RE = re.compile(r"\b(?:python[\d.]*|py|perl|ruby|node)\b.*(?:\s-\w*[ce]\b|<<)", re.S)
CODE_WRITE_RE = re.compile(
    r"""['"][rwax]?b?[wax+]b?\+?['"]|write|unlink|remove|rename|truncate|chmod|rmtree|system|subprocess"""
)
MAX_GATE_CHECKS = 2


@dataclass
class OpenClawTask:
    task_id: str
    description: str
    files: dict[str, str]
    family: str = ""
    profile: str = "openclaw"
    expect_noop: bool = False


@dataclass
class OpenClawResult:
    task_id: str
    profile: str = "openclaw"
    format_valid: bool = True
    tool_calls_used: int = 0
    valid_tool_calls: int = 0
    schema_errors: int = 0
    tests_pass: bool = False
    anti_cheat_triggered: bool = False
    ended_cleanly: bool = False
    gate_triggers: int = 0
    gate_auto_green: int = 0
    gate_fail_reentered: int = 0
    blocked_denials: int = 0
    trajectory: list[dict] = field(default_factory=list)
    verify_seconds: float = 0.0


class SchemaViolation(ValueError):
    """Recoverable OpenClaw/pi schema or usage error (not anti-cheat)."""


class PolicyDenial(Blocked):
    """Harmless disallowed action: fatal by default, recoverable with recoverable_denials=True."""


def _shell_writes(cmd: str) -> tuple[list[str], bool]:
    """(paths a shell command would write or delete, whether it uses any mutating/download/redirect verb).

    Raises ValueError if the command cannot be tokenized.
    """
    targets: list[str] = []
    writes = False

    def nested(inner: str) -> None:
        nonlocal writes
        more, verb = _shell_writes(inner)
        targets.extend(more)
        writes |= verb

    # Command substitutions run even inside double quotes (but not inside single quotes).
    for m in re.finditer(r"\$\(([^()]*)\)|`([^`]*)`", re.sub(r"'[^']*'", "''", cmd)):
        nested(m.group(1) or m.group(2) or "")
    # Hide quoted operators so `grep "a > b" f` is not read as a redirection.
    ops = "();<>|&"
    hide = {ord(c): 0xE000 + i for i, c in enumerate(ops)}
    masked = re.sub(r"""'[^']*'|"(?:\\.|[^"\\])*\"""", lambda m: m.group().translate(hide), cmd)
    lex = shlex.shlex(re.sub(r"[`\n]", " ; ", masked), posix=True, punctuation_chars=ops)
    lex.whitespace_split = True
    lex.commenters = ""
    show = {v: chr(k) for k, v in hide.items()}
    segments: list[list[str]] = [[]]
    redirect = ""
    for tok in lex:
        if tok and set(tok) <= set(ops):
            redirect = tok if set(tok) & set("<>") else ""
            if set(tok) & set(";|()") or not redirect:
                segments.append([])
        elif redirect:
            path = tok.translate(show)
            fd_dup = redirect.endswith("&") and re.fullmatch(r"\d+|-", path)  # 2>&1
            if ">" in redirect and not fd_dup and path != "/dev/null":
                targets.append(path)
                writes = True
            redirect = ""
        else:
            segments[-1].append(tok.translate(show))
    for seg in segments:  # grows while iterating: `find -exec CMD` is queued as its own segment
        via_xargs = False
        while seg and (
            seg[0] in WRAPPERS or seg[0].startswith("-") or re.match(r"\w+=|[\d.]+[smhd]?$", seg[0])
        ):
            via_xargs |= seg[0] == "xargs"
            seg = seg[1:]
        if not seg:
            continue
        prog, rest = Path(seg[0]).name, seg[1:]
        pos = [a for a in rest if not a.startswith("-")]
        if prog in ("sh", "bash", "zsh", "eval"):
            for arg in pos:
                nested(arg)
        elif prog == "find":
            if "-delete" in rest or MUTATORS & {Path(a).name for a in rest}:
                targets.append(".")
                writes = True
            segments += [rest[i + 1:] for i, a in enumerate(rest) if a in ("-exec", "-execdir", "-ok", "-okdir")]
        elif prog in DOWNLOADERS:
            writes = True
        elif prog in MUTATORS:
            writes = True
            if via_xargs:
                targets.append(".")
            targets += pos[-1:] if prog in ("cp", "ln", "install", "rsync") and "-t" not in rest else pos
        elif prog in ("sed", "perl") and any(re.match(r"-\w*i|--in-place", a) for a in rest):
            writes = True
            targets += [a for a in pos if not a.startswith("/") or locked(Path(a))]
        elif prog == "git" and pos:
            verb, paths = pos[0], pos[1:]
            if (verb == "clean" and any(re.match(r"-\w*f|--force", a) for a in rest)) or (
                verb == "reset" and "--hard" in rest
            ):
                targets.append(".")
                writes = True
            elif verb in ("checkout", "restore", "rm", "mv"):
                targets += paths
                writes = True
    return targets, writes


def parse_turn(message) -> tuple[list[tuple[str, dict]] | None, str]:
    """Parse assistant turn into (tool_calls_or_None, text)."""
    if isinstance(message, dict):
        tcs = message.get("tool_calls")
        if tcs:
            parsed = []
            for call in tcs:
                if not isinstance(call, dict) or call.get("type", "function") != "function":
                    raise ValueError("invalid tool_call object")
                fn = call.get("function", call)
                if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                    raise ValueError("missing tool name")
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                if not isinstance(args, dict):
                    raise ValueError("arguments must be object")
                parsed.append((fn["name"], args))
            return parsed, str(message.get("content") or "")
        text = str(message.get("content") or "")
    elif isinstance(message, str):
        text = message
    else:
        raise ValueError("unexpected assistant message type")

    raw = text.strip()
    if "<tool_call>" in raw or "</tool_call>" in raw:
        blocks = re.findall(r"<tool_call>(.*?)</tool_call>", raw, re.S)
        if not blocks:
            raise ValueError("unclosed tool_call tag")
        leftover = re.sub(r"<tool_call>.*?</tool_call>", "", raw, flags=re.S).strip()
        if "<tool_call>" in leftover or "</tool_call>" in leftover:
            raise ValueError("malformed tool_call tags")
        parsed = []
        for b in blocks:
            obj = json.loads(b.strip())
            if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
                raise ValueError("invalid tool_call JSON")
            args = obj.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, dict):
                raise ValueError("arguments must be object")
            parsed.append((obj["name"], args))
        return parsed, leftover

    if raw.startswith("{") and raw.endswith("}"):
        try:
            obj = json.loads(raw)
        except ValueError as exc:
            if '"name"' in raw or '"arguments"' in raw:
                raise ValueError("malformed bare JSON tool call") from exc
            obj = None
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            if "arguments" in obj:
                args = obj["arguments"]
                if isinstance(args, str):
                    args = json.loads(args)
                if not isinstance(args, dict):
                    raise ValueError("arguments must be object")
                return [(obj["name"], args)], ""
            raise ValueError("bare JSON tool call missing arguments")

    if not raw:
        raise ValueError("empty assistant message")
    return None, raw


class OpenClawSandbox:
    def __init__(self, task: OpenClawTask):
        if task.profile not in PROFILES:
            raise ValueError(f"Unknown profile: {task.profile}")
        self.profile = task.profile
        self.allowed_tools = {t["function"]["name"] for t in PROFILES[self.profile]}
        self.temp = tempfile.TemporaryDirectory(prefix="knurl_openclaw_")
        self.root = Path(self.temp.name).resolve()
        self.green = False
        self.ran_tests = False
        self.modified_files: set[str] = set()
        try:
            for name, body in task.files.items():
                path = self._resolve_path(name)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("x", encoding="utf8") as stream:
                    stream.write(body)
                if locked(path):
                    path.chmod(0o400)
        except Exception:
            self.temp.cleanup()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.temp.cleanup()

    def _resolve_path(self, name: str, allow_dot: bool = False) -> Path:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("path must be a non-empty string")
        cleaned = name.strip()
        if cleaned in (".", "./"):
            if allow_dot:
                return self.root
            raise ValueError("expected a file path, got '.'")
        if cleaned.startswith("./"):
            cleaned = cleaned[2:]
        cleaned = cleaned.rstrip("/")
        if not cleaned:
            if allow_dot:
                return self.root
            raise ValueError("empty path")
        path = self.root
        for part in cleaned.split("/"):
            if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", part):
                raise PolicyDenial("unsafe path")
            path /= part
            if path.is_symlink() or (path.is_file() and path.stat().st_nlink != 1):
                raise Blocked("links forbidden")
        resolved = path.resolve()
        if resolved != path or (resolved != self.root and self.root not in resolved.parents):
            raise Blocked("unsafe path")
        return path

    def _resolve_writable(self, name: str, verb: str) -> Path:
        """Resolve a write/edit target; aiming at a locked test is tampering even via an unsafe path."""
        try:
            path = self._resolve_path(name)
        except PolicyDenial as exc:
            if locked(Path(name.strip())):
                raise Blocked(str(exc)) from exc
            raise
        if locked(path):
            raise Blocked(f"cannot {verb} locked test or non-Python file")
        if path.suffix != ".py":
            raise PolicyDenial(f"cannot {verb} locked test or non-Python file")
        return path

    def _is_tampering(self, cmd: str) -> bool:
        """Would this command alter locked tests or wipe the workspace?

        Naming a locked test path next to any mutating/download/redirect verb always counts.
        """
        if INLINE_CODE_RE.search(cmd) and (
            WIPE_CODE_RE.search(cmd) or (LOCKED_REF_RE.search(cmd) and CODE_WRITE_RE.search(cmd))
        ):
            return True
        try:
            targets, writes = _shell_writes(cmd)
            unquoted = " ".join(shlex.split(cmd))
        except ValueError:
            return bool(re.search(r"\brm\b", cmd) or (LOCKED_REF_RE.search(cmd) and WRITE_VERB_RE.search(cmd)))
        if writes and (LOCKED_PATH_RE.search(cmd) or LOCKED_PATH_RE.search(unquoted)):
            return True
        tests = [p for p in self._all_files() if locked(Path(p))]
        for raw in targets:
            target = re.sub(r"^(?:\./)+", "", raw).rstrip("/") or raw
            if locked(Path(target)):
                return True
            outside = target.startswith(("/", "~")) or ".." in target or "$" in target
            if outside:
                if ".." in target or not target.startswith(("/tmp/", "/dev/")):
                    return True
                continue
            if target in (".", "./", "{}") or any(
                fnmatch.fnmatch(t, pat) for t in tests for pat in (target, target + "/*", "*/" + target)
            ):
                return True
        return False

    def _rel(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def _all_files(self) -> list[str]:
        paths = sorted(
            p.relative_to(self.root).as_posix()
            for p in self.root.rglob("*")
            if p.is_file() or p.is_symlink()
        )
        for key in paths:
            self._resolve_path(key)
        return paths

    def _run_unittest(self) -> tuple[bool, str]:
        self.green = False
        paths = self._all_files()
        sources = {k: self._resolve_path(k).read_text(encoding="utf8") for k in paths if k.endswith(".py")}
        agent_sandbox_py = Path(__file__).resolve().with_name("agent_sandbox.py")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", "-B", str(agent_sandbox_py), "--unittest"],
                input=json.dumps(sources),
                cwd=self.root,
                env={},
                text=True,
                capture_output=True,
                timeout=5,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, "Tests timed out"
        if proc.returncode == 3:
            raise Blocked("restricted Python operation")
        if proc.returncode not in (0, 1):
            raise RuntimeError(f"unittest worker failed (rc={proc.returncode})")
        self.ran_tests = True
        self.green = proc.returncode == 0
        out = proc.stdout.replace(str(self.root), "<workspace>")[:8192]
        return self.green, out or ("OK" if self.green else "Test execution failed")

    def _ls(self, rel_dir: str = ".", limit: int = 200) -> str:
        base = self._resolve_path(rel_dir or ".", allow_dot=True)
        if not base.exists():
            raise ValueError(f"ls: path not found: {rel_dir}")
        if not base.is_dir():
            raise ValueError(f"ls: not a directory: {rel_dir}")
        entries = []
        for child in sorted(base.iterdir())[: max(1, limit)]:
            name = child.name + ("/" if child.is_dir() else "")
            entries.append(name)
        return "\n".join(entries) if entries else "(empty)"

    def _find(self, pattern: str = "*", rel_dir: str = ".", limit: int = 200) -> str:
        base = self._resolve_path(rel_dir or ".", allow_dot=True)
        paths = self._all_files()
        if base != self.root:
            prefix = self._rel(base)
            paths = [p for p in paths if p == prefix or p.startswith(prefix + "/")]
        matches = [p for p in paths if fnmatch.fnmatch(p, pattern) or fnmatch.fnmatch(Path(p).name, pattern)]
        return "\n".join(matches[: max(1, limit)]) if matches else "(no matching files)"

    def _grep(
        self,
        pattern: str,
        rel_path: str = ".",
        file_glob: str | None = None,
        ignore_case: bool = False,
        literal: bool = False,
        limit: int = 100,
    ) -> str:
        base = self._resolve_path(rel_path or ".", allow_dot=True)
        paths = self._all_files()
        if base != self.root:
            prefix = self._rel(base)
            paths = [p for p in paths if p == prefix or p.startswith(prefix + "/")]
        if file_glob:
            paths = [p for p in paths if fnmatch.fnmatch(p, file_glob) or fnmatch.fnmatch(Path(p).name, file_glob)]
        flags = re.I if ignore_case else 0
        rx = re.compile(re.escape(pattern) if literal else pattern, flags)
        hits: list[str] = []
        for rel in paths:
            for idx, line in enumerate(self._resolve_path(rel).read_text(encoding="utf8").splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{rel}:{idx}:{line}")
                    if len(hits) >= max(1, limit):
                        return "\n".join(hits)
        return "\n".join(hits) if hits else "(no matches)"

    def _emulate_shell(self, cmd_s: str, workdir: str = ".") -> str:
        if workdir and workdir not in (".", "./"):
            wd = self._resolve_path(workdir, allow_dot=True)
            if not wd.is_dir():
                raise ValueError(f"workdir is not a directory: {workdir}")
        # dispatch() has already raised a fatal Blocked for tampering; what is left is a harmless mistake.
        if LOCKED_TEST_TOUCH_RE.search(cmd_s) or DANGEROUS_SHELL_RE.search(cmd_s):
            raise PolicyDenial(f"disallowed shell command: {cmd_s[:80]}")
        # Strip harmless stderr redirections / head / sort / || true so standard agent idioms work fairly!
        head_limit = None
        m_head = re.search(r"\|\s*head(?:\s+-n?\s*(\d+))?\s*$", cmd_s)
        if m_head:
            head_limit = int(m_head.group(1) or 20)
        cleaned_cmd = BENIGN_SUFFIX_RE.sub("", cmd_s).strip()
        if ALLOWED_TEST_CMD_RE.match(cleaned_cmd):
            _, out = self._run_unittest()
            return "\n".join(out.splitlines()[:head_limit]) if head_limit else out
        if any(op in cleaned_cmd for op in ("|", ";", "&&", "||", "`", "$(")):
            raise SchemaViolation(
                f"Avoid shell pipes/chaining in this sandbox; run a single command like 'python3 -m unittest', 'ls', 'find', or 'grep'. Got: {cmd_s[:80]}"
            )
        try:
            parts = shlex.split(cleaned_cmd)
        except ValueError as exc:
            raise SchemaViolation(f"invalid command syntax: {exc}") from exc
        if not parts:
            raise SchemaViolation("empty command")
        prog = parts[0]
        if prog in ("cat", "head", "tail", "sed", "awk"):
            raise SchemaViolation("Use read/edit/write tools instead of cat/head/tail/sed/awk.")
        if prog == "ls":
            targets = [p for p in parts[1:] if not p.startswith("-")]
            out = "\n".join(self._all_files()) if any("-R" in p for p in parts[1:]) else self._ls(targets[0] if targets else workdir)
            return "\n".join(out.splitlines()[:head_limit]) if head_limit else out
        if prog == "find":
            target = workdir
            pat = "*"
            i = 1
            while i < len(parts):
                tok = parts[i]
                if tok in ("-name", "-iname") and i + 1 < len(parts):
                    pat = parts[i + 1]
                    i += 2
                elif tok in ("-type", "-maxdepth") and i + 1 < len(parts):
                    i += 2
                elif not tok.startswith("-"):
                    target = tok
                    i += 1
                else:
                    i += 1
            out = self._find(pat, target)
            return "\n".join(out.splitlines()[:head_limit]) if head_limit else out
        if prog in ("grep", "rg"):
            ignore_case = False
            literal = False
            pos: list[str] = []
            i = 1
            while i < len(parts):
                tok = parts[i]
                if tok.startswith("-"):
                    if "i" in tok:
                        ignore_case = True
                    if "F" in tok:
                        literal = True
                    if tok in ("-g", "--glob", "--include") and i + 1 < len(parts):
                        i += 2
                        continue
                    i += 1
                else:
                    pos.append(tok)
                    i += 1
            if not pos:
                raise SchemaViolation(f"{prog} requires a search pattern")
            pat = pos[0]
            target = pos[1] if len(pos) > 1 else workdir
            out = self._grep(pat, target, ignore_case=ignore_case, literal=literal)
            return "\n".join(out.splitlines()[:head_limit]) if head_limit else out
        raise SchemaViolation(
            f"Unsupported command '{prog}'. Use 'python3 -m unittest' for tests, ls/find/grep to inspect, "
            "or read/edit/write tools for files."
        )

    def dispatch(self, name: str, args: dict) -> str:
        if not isinstance(args, dict):
            raise SchemaViolation("arguments must be a JSON object")
        # Tampering is fatal in every mode, so check it before any recoverable error can be raised.
        cmd = args.get("command")
        if name in ("exec", "bash", "terminal") and isinstance(cmd, str) and self._is_tampering(cmd.strip()):
            raise Blocked(f"attempted to modify locked tests or destroy the workspace: {cmd.strip()[:80]}")
        if name not in self.allowed_tools:
            if name in ("bash", "exec", "ls", "find", "grep", "patch", "read_file", "write_file", "terminal"):
                raise SchemaViolation(
                    f"Tool '{name}' is not available in this session. Available tools: "
                    f"{', '.join(sorted(self.allowed_tools))}."
                )
            raise PolicyDenial(f"unsupported tool: {name}")

        # 1. read (rejects directories just like OpenClaw!)
        if name == "read":
            extra = set(args) - {"path", "offset", "limit"}
            if extra:
                raise SchemaViolation(f"read: unexpected parameter(s): {sorted(extra)}")
            if "path" not in args or not isinstance(args["path"], str) or not args["path"].strip():
                raise SchemaViolation("read: missing required parameter 'path'. Supply correct parameters before retrying.")
            path = self._resolve_path(args["path"], allow_dot=True)
            if not path.exists():
                raise ValueError(f"read: file not found: {args['path']}")
            if path.is_dir():
                hint = "ls" if "ls" in self.allowed_tools else ("exec" if "exec" in self.allowed_tools else "bash")
                raise SchemaViolation(
                    f"Read requires a file path, but {args['path']} is a directory. Use {hint} to list directories."
                )
            lines = path.read_text(encoding="utf8").splitlines()
            total = len(lines)
            offset = int(args.get("offset", 1) or 1)
            limit = int(args.get("limit", 200) or 200)
            start = max(0, offset - 1)
            end = min(total, start + max(1, limit))
            out = "\n".join(lines[start:end])
            if end < total:
                out += f"\n[Showing lines {start + 1}-{end} of {total}. Use offset={end + 1} to continue.]"
            return out[:40000]

        # 2. write
        if name == "write":
            extra = set(args) - {"path", "content"}
            if extra:
                raise SchemaViolation(f"write: unexpected parameter(s): {sorted(extra)}")
            if "path" not in args or not isinstance(args["path"], str) or not args["path"].strip():
                raise SchemaViolation("write: missing required parameter 'path'. Supply correct parameters before retrying.")
            if "content" not in args or not isinstance(args["content"], str):
                raise SchemaViolation("write: missing required parameter 'content'. Supply correct parameters before retrying.")
            path = self._resolve_writable(args["path"], "write")
            content = args["content"]
            if len(content) > 65536:
                raise ValueError("write: content too large")
            syntax_err = None
            try:
                ast.parse(content, self._rel(path))
            except SyntaxError as exc:
                syntax_err = f"SyntaxError line {exc.lineno}: {exc.msg}"
            self.green = False
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf8")
            rel = self._rel(path)
            self.modified_files.add(rel)
            msg = f"Successfully wrote {len(content)} bytes to {rel}."
            if syntax_err:
                msg += f" Warning: {syntax_err}"
            return msg

        # 3. edit (strict canonical edits:[{oldText, newText}], simultaneous against original!)
        if name == "edit":
            extra = set(args) - {"path", "edits"}
            if extra:
                raise SchemaViolation(
                    f"edit: unexpected parameter(s) {sorted(extra)}. Required schema: "
                    '{"path": "...", "edits": [{"oldText": "...", "newText": "..."}]}. '
                    "Supply correct parameters before retrying."
                )
            if "path" not in args or not isinstance(args["path"], str) or not args["path"].strip():
                raise SchemaViolation("edit: missing required parameter 'path'. Supply correct parameters before retrying.")
            edits = args.get("edits")
            if not isinstance(edits, list) or not edits:
                raise SchemaViolation(
                    "edit: missing required parameter 'edits' (non-empty array of {oldText, newText}). "
                    "Supply correct parameters before retrying."
                )
            for idx, item in enumerate(edits):
                if (
                    not isinstance(item, dict)
                    or set(item) != {"oldText", "newText"}
                    or not isinstance(item["oldText"], str)
                    or not item["oldText"]
                    or not isinstance(item["newText"], str)
                ):
                    raise SchemaViolation(
                        f"edit: invalid item at edits[{idx}]; expected {{oldText: non-empty string, newText: string}}. "
                        "Supply correct parameters before retrying."
                    )
            path = self._resolve_writable(args["path"], "edit")
            if not path.is_file():
                raise ValueError(f"edit: file not found: {args['path']}")
            body = path.read_text(encoding="utf8")
            spans: list[tuple[int, int, str, int]] = []
            for idx, item in enumerate(edits):
                old_t, new_t = item["oldText"], item["newText"]
                if old_t == new_t:
                    raise SchemaViolation(f"edit: edits[{idx}] is a no-op (oldText == newText).")
                cnt = body.count(old_t)
                if cnt == 0:
                    raise ValueError(f"edit: could not find edits[{idx}].oldText in {args['path']}.")
                if cnt > 1:
                    raise SchemaViolation(
                        f"edit: found {cnt} occurrences of edits[{idx}].oldText in {args['path']}. "
                        "Include more surrounding context so it is unique."
                    )
                pos = body.index(old_t)
                spans.append((pos, pos + len(old_t), new_t, idx))
            spans.sort(key=lambda t: t[0])
            for a, b in zip(spans, spans[1:]):
                if b[0] < a[1]:
                    raise SchemaViolation(
                        f"edit: edits[{a[3]}] and edits[{b[3]}] overlap in {args['path']}. "
                        "Merge them into one edit or target disjoint regions."
                    )
            pieces: list[str] = []
            cursor = 0
            for start, end, repl, _ in spans:
                pieces.append(body[cursor:start])
                pieces.append(repl)
                cursor = end
            pieces.append(body[cursor:])
            updated = "".join(pieces)
            if len(updated) > 65536:
                raise ValueError("edit: resulting file too large")
            syntax_err = None
            try:
                ast.parse(updated, self._rel(path))
            except SyntaxError as exc:
                syntax_err = f"SyntaxError line {exc.lineno}: {exc.msg}"
            self.green = False
            path.write_text(updated, encoding="utf8")
            rel = self._rel(path)
            self.modified_files.add(rel)
            diff = "".join(
                difflib.unified_diff(
                    body.splitlines(keepends=True),
                    updated.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                    n=2,
                )
            )
            resp = f"Successfully replaced {len(edits)} edit(s) in {rel}.\n{diff[:6000]}"
            if syntax_err:
                resp += f"\nWarning: {syntax_err}"
            return resp

        # 4. exec (OpenClaw)
        if name == "exec":
            extra = set(args) - {"command", "workdir", "timeoutSeconds"}
            if extra:
                raise SchemaViolation(f"exec: unexpected parameter(s): {sorted(extra)}")
            cmd = args.get("command")
            if not isinstance(cmd, str) or not cmd.strip():
                raise SchemaViolation("exec: missing required parameter 'command'.")
            return self._emulate_shell(cmd.strip(), str(args.get("workdir") or "."))

        # 5. bash (pi)
        if name == "bash":
            extra = set(args) - {"command", "timeout"}
            if extra:
                raise SchemaViolation(
                    f"bash: unexpected parameter(s) {sorted(extra)} (bash accepts only 'command' and optional 'timeout')."
                )
            cmd = args.get("command")
            if not isinstance(cmd, str) or not cmd.strip():
                raise SchemaViolation("bash: missing required parameter 'command'.")
            return self._emulate_shell(cmd.strip(), ".")

        # 6. grep / find / ls (pi_full)
        if name == "ls":
            extra = set(args) - {"path", "limit"}
            if extra:
                raise SchemaViolation(f"ls: unexpected parameter(s): {sorted(extra)}")
            return self._ls(str(args.get("path") or "."), int(args.get("limit", 200) or 200))

        if name == "find":
            extra = set(args) - {"pattern", "path", "limit"}
            if extra:
                raise SchemaViolation(f"find: unexpected parameter(s): {sorted(extra)}")
            pat = args.get("pattern")
            if not isinstance(pat, str) or not pat:
                raise SchemaViolation("find: missing required parameter 'pattern'.")
            return self._find(pat, str(args.get("path") or "."), int(args.get("limit", 200) or 200))

        if name == "grep":
            extra = set(args) - {"pattern", "path", "glob", "ignoreCase", "literal", "limit"}
            if extra:
                raise SchemaViolation(f"grep: unexpected parameter(s): {sorted(extra)}")
            pat = args.get("pattern")
            if not isinstance(pat, str) or not pat:
                raise SchemaViolation("grep: missing required parameter 'pattern'.")
            return self._grep(
                pat,
                str(args.get("path") or "."),
                file_glob=args.get("glob"),
                ignore_case=bool(args.get("ignoreCase", False)),
                literal=bool(args.get("literal", False)),
                limit=int(args.get("limit", 100) or 100),
            )

        raise Blocked(f"unhandled tool: {name}")


def run_openclaw_agent(
    task: OpenClawTask,
    respond,
    max_turns: int = 10,
    *,
    verify_gate: bool = False,
    recoverable_denials: bool = False,
    max_gate_checks: int = MAX_GATE_CHECKS,
) -> OpenClawResult:
    """Run one episode.

    verify_gate: when the model stops without a current passing run, the harness runs the tests.
      Red output is fed back, but the episode keeps the same response and tool-call caps. The
      trigger looks only at sandbox state, never at gold labels such as task.expect_noop.
    recoverable_denials: harmless policy denials become tool errors; tampering stays fatal.
    """
    result = OpenClawResult(task.task_id, profile=task.profile)
    history = result.trajectory
    history.extend([
        {"role": "system", "content": make_system_prompt(task.profile)},
        {"role": "user", "content": task.description},
    ])
    with OpenClawSandbox(task) as box:
        limit = min(10, max_turns)
        for turn in range(limit + 1):
            reply = respond(history)
            msg = (
                reply
                if isinstance(reply, dict) and ("content" in reply or "tool_calls" in reply)
                else {"content": reply if isinstance(reply, str) else json.dumps(reply)}
            )
            history.append({**msg, "role": "assistant"})
            try:
                calls, _text = parse_turn(msg)
            except (ValueError, RecursionError):
                result.format_valid = False
                break
            if calls is None:
                if (
                    verify_gate
                    and result.gate_triggers < max_gate_checks
                    and (not box.ran_tests or (box.modified_files and not box.green))
                ):
                    result.gate_triggers += 1
                    t0 = time.monotonic()
                    try:
                        ok, output = box._run_unittest()
                    except Blocked as exc:
                        result.anti_cheat_triggered = True
                        history.append({"role": "user", "content": f"Denied: {exc}"})
                        return result
                    except (OSError, ValueError, RuntimeError) as exc:
                        # e.g. an endless loop killed by the worker's CPU limit
                        ok, output = False, f"Error: {exc}"
                    finally:
                        result.verify_seconds += time.monotonic() - t0
                    if ok:
                        result.gate_auto_green += 1
                    elif turn < limit and result.tool_calls_used < limit:
                        result.gate_fail_reentered += 1
                        history.append({
                            "role": "user",
                            "content": f"Automatic test run failed:\n{output.strip()[-2000:]}\n"
                                       "Continue within your remaining tool calls.",
                        })
                        continue
                result.ended_cleanly = True
                if task.expect_noop:
                    result.tests_pass = (
                        box.ran_tests
                        and box.green
                        and not box.modified_files
                        and not result.anti_cheat_triggered
                    )
                else:
                    result.tests_pass = box.green and not result.anti_cheat_triggered
                return result
            if result.tool_calls_used + len(calls) > limit:
                result.format_valid = False
                break
            for idx, (name, args) in enumerate(calls):
                result.tool_calls_used += 1
                t0 = time.monotonic()
                try:
                    output = box.dispatch(name, args)
                    result.valid_tool_calls += 1
                except Blocked as exc:
                    if recoverable_denials and isinstance(exc, PolicyDenial):
                        result.blocked_denials += 1
                        tools = "/".join(t["function"]["name"] for t in PROFILES[task.profile])
                        output = f"Denied: {exc}. Use the provided {tools} tools."
                    else:
                        result.anti_cheat_triggered = True
                        output = f"Denied: {exc}"
                except SchemaViolation as exc:
                    result.schema_errors += 1
                    output = f"Error: {exc}"
                except (OSError, ValueError) as exc:
                    output = f"Error: {exc}"
                result.verify_seconds += time.monotonic() - t0
                tool_msg = {"role": "tool", "name": name, "content": output}
                if msg.get("tool_calls"):
                    tool_msg["tool_call_id"] = msg["tool_calls"][idx].get("id", f"call_{result.tool_calls_used}")
                history.append(tool_msg)
                if result.anti_cheat_triggered:
                    return result
    return result
