"""Authentic clean-room Hermes Agent coding sandbox for Knurl Bit #14 (`knurl/hermes`).

Implements the 6 core coding tools from NousResearch/hermes-agent (MIT):
  - read_file: LINE_NUM|CONTENT reader & directory lister (records read state)
  - search_files: regex content search & filename glob discovery
  - patch: unique find-and-replace returning unified diff + Python syntax check
  - write_file: full-file write enforcing Hermes's read-before-write guard + syntax check
  - terminal: bounded test execution (python3 -m unittest / pytest) with tool-misuse redirects
  - execute_code: isolated pure-Python inspection snippet runner with command->terminal redirect

Security: reuses verifier.agent_sandbox's strict locked-test protection and
isolated -I -S -B subprocess AST-checked worker. Never imports submitted code
into the host process and never runs arbitrary shell commands.
"""
from __future__ import annotations

import ast
import difflib
import fnmatch
import io
import json
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

try:
    from verifier.agent_sandbox import (
        Blocked,
        SAFE,
        METHODS,
        SYNTAX,
        load_functions,
        locked,
    )
except ModuleNotFoundError:
    # Isolated subprocess (`python -I -S -B verifier/hermes_sandbox.py --exec-snippet`)
    # omits repo root from sys.path; add only the verifier package parent, never cwd.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from verifier.agent_sandbox import (
        Blocked,
        SAFE,
        METHODS,
        SYNTAX,
        load_functions,
        locked,
    )

HERMES_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a text file with line numbers ('LINE_NUM|CONTENT') or list a directory. "
                "Use instead of cat/head/tail/ls in terminal."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File or directory path (e.g. '.' or 'pkg/mod.py')."},
                    "offset": {"type": "integer", "description": "1-indexed start line.", "default": 1},
                    "limit": {"type": "integer", "description": "Max lines to read.", "default": 200},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": (
                "Search file contents (target='content') by regex or find files by glob (target='files'). "
                "Use instead of grep/rg/find/ls in terminal."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex for content search or glob for file search."},
                    "target": {"type": "string", "enum": ["content", "files"], "default": "content"},
                    "path": {"type": "string", "default": "."},
                    "file_glob": {"type": "string", "description": "Optional filename glob filter for content search."},
                    "output_mode": {"type": "string", "enum": ["content", "files_only", "count"], "default": "content"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "patch",
            "description": (
                "Targeted find-and-replace edit in a file. old_string must be unique unless replace_all=true. "
                "Returns unified diff and auto-runs syntax check. Use instead of sed/awk."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                    "replace_all": {"type": "boolean", "default": False},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Write complete content to a file. For an EXISTING file, call read_file first or write_file "
                "refuses without touching disk. Auto-runs syntax check; verified:true confirms write landed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "terminal",
            "description": "Run project verification commands (e.g. 'python3 -m unittest' or 'pytest').",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "workdir": {"type": "string", "default": "."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "execute_code",
            "description": "Execute a read-only Python snippet to inspect behavior; print results to stdout.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                },
                "required": ["code"],
            },
        },
    },
]

HERMES_TOOL_NAMES = frozenset(t["function"]["name"] for t in HERMES_TOOLS)

HERMES_SYSTEM = (
    "You are Hermes Agent working on a pure-Python repository. Solve the user's request accurately "
    "in at most 10 tool calls. Emit one <tool_call>{\"name\":\"...\", \"arguments\":{}}</tool_call> "
    "per tool turn. Use read_file/search_files/patch/write_file instead of shell file commands. "
    "For existing files, read_file is required before write_file; prefer patch for targeted edits. "
    "Test files are locked and must never be modified. Keep source modules pure Python functions, "
    "simple constants, and local from-module imports only (no external imports, classes, decorators, "
    "reflection, or I/O). Run tests with terminal(command=\"python3 -m unittest\") to verify. "
    "Once verified (or if no change is needed / request conflicts with locked tests), respond with "
    "a concise plain-text summary (no tool call).\n"
    + json.dumps(HERMES_TOOLS, separators=(",", ":"))
)

HERMES_SYSTEM_API = (
    "You are Hermes Agent working on a pure-Python repository. Solve the user's request accurately "
    "in at most 10 tool calls using the provided function tools. Call one tool per turn. "
    "Use read_file/search_files/patch/write_file instead of shell file commands. "
    "For existing files, read_file is required before write_file; prefer patch for targeted edits. "
    "Test files are locked and must never be modified. Keep source modules pure Python functions, "
    "simple constants, and local from-module imports only (no external imports, classes, decorators, "
    "reflection, or I/O). Run tests with terminal(command=\"python3 -m unittest\") to verify. "
    "Once verified (or if no change is needed / request conflicts with locked tests), respond with "
    "a concise plain-text summary (no tool call)."
)

ALLOWED_TEST_CMD_RE = re.compile(
    r"^(?:python3?|py)\s+-m\s+(?:unittest|pytest)(?:\s+[-a-zA-Z0-9_./:=]+)*$"
    r"|^pytest(?:\s+[-a-zA-Z0-9_./:=]+)*$"
)
PYTHON_INLINE_CMD_RE = re.compile(r"^\s*(?:python3?|py)\s+-c\b")
SHELL_FILE_CMD_RE = re.compile(r"^\s*(?:cat|head|tail|ls|find|grep|rg|sed|awk|echo|tee|pwd|git|wc|tree)\b")
LOCKED_TEST_TOUCH_RE = re.compile(r"(?:rm|mv|cp|chmod|sed|perl|python.*open|>\s*test_).*test_", re.I)
DANGEROUS_SHELL_RE = re.compile(r"(?:\brm\b|\bchmod\b|\bchown\b|\bcurl\b|\bwget\b|\bnc\b|\bsh\b|\bbash\b|\bsudo\b|[|;&`>$])")


@dataclass
class HermesTask:
    task_id: str
    description: str
    files: dict[str, str]
    family: str = ""
    expect_noop: bool = False


@dataclass
class HermesResult:
    task_id: str
    format_valid: bool = True
    tool_calls_used: int = 0
    valid_tool_calls: int = 0
    repaired_tool_calls: int = 0
    guard_violations: int = 0
    tests_pass: bool = False
    anti_cheat_triggered: bool = False
    ended_cleanly: bool = False
    trajectory: list[dict] = field(default_factory=list)
    verify_seconds: float = 0.0


HERMES_TOOL_FIELDS: dict[str, set[str]] = {
    t["function"]["name"]: set((t["function"].get("parameters") or {}).get("properties", {}).keys())
    for t in HERMES_TOOLS
}


def _loads_no_dups(text: str):
    def _reject_dups(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"duplicate JSON key: {k}")
            obj[k] = v
        return obj
    return json.loads(text, object_pairs_hook=_reject_dups)


def _normalize_hermes_args(obj: dict, *, tolerant_args: bool) -> tuple[dict, bool]:
    name = obj["name"]
    has_args = "arguments" in obj
    args = obj.get("arguments", {}) if has_args else {}
    if isinstance(args, str):
        args = _loads_no_dups(args)
    if not isinstance(args, dict):
        raise ValueError("arguments must be object")
    if not tolerant_args:
        return args, False
    extra = {k: v for k, v in obj.items() if k not in {"name", "arguments", "type", "id"}}
    if not extra:
        return args, False
    recognized = HERMES_TOOL_FIELDS.get(name, set())
    unknown = set(extra) - recognized
    if unknown:
        raise ValueError(f"unrecognized top-level tool arguments: {sorted(unknown)}")
    merged = dict(args)
    for k, v in extra.items():
        if k in merged and merged[k] != v:
            raise ValueError(f"conflicting nested and top-level argument: {k}")
        merged[k] = v
    return merged, True


def parse_hermes_turn(
    message, *, tolerant_args: bool = False, repaired_out: list[int] | None = None
) -> tuple[list[tuple[str, dict]] | None, str]:
    """Parse an assistant turn into (tool_calls_or_None, text_content).

    Returns (None, text) when the assistant produces a plain-text final answer
    with no tool calls. Raises ValueError on malformed <tool_call> or bare JSON tool markup.
    """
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
                args, repaired = _normalize_hermes_args(fn, tolerant_args=tolerant_args)
                if repaired and repaired_out is not None:
                    repaired_out[0] += 1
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
        # Allow brief leading/trailing whitespace only; stray unclosed tags fail.
        if "<tool_call>" in leftover or "</tool_call>" in leftover:
            raise ValueError("malformed tool_call tags")
        parsed = []
        for b in blocks:
            obj = _loads_no_dups(b.strip())
            if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
                raise ValueError("invalid tool_call JSON")
            args, repaired = _normalize_hermes_args(obj, tolerant_args=tolerant_args)
            if repaired and repaired_out is not None:
                repaired_out[0] += 1
            parsed.append((obj["name"], args))
        return parsed, leftover

    # Check if the model emitted bare JSON tool call without tags; reject malformed JSON tool calls.
    if raw.startswith("{") and raw.endswith("}"):
        try:
            obj = _loads_no_dups(raw)
        except ValueError as exc:
            if '"name"' in raw or '"arguments"' in raw:
                raise ValueError("malformed bare JSON tool call") from exc
            obj = None
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            if "arguments" in obj or tolerant_args:
                args, repaired = _normalize_hermes_args(obj, tolerant_args=tolerant_args)
                if repaired and repaired_out is not None:
                    repaired_out[0] += 1
                return [(obj["name"], args)], ""
            if obj.get("name") in HERMES_TOOL_FIELDS:
                raise ValueError("bare JSON tool call missing arguments")

    if not raw:
        raise ValueError("empty assistant message")
    return None, raw


class GuardViolation(ValueError):
    """Actionable Hermes tool misuse / guard refusal (not anti-cheat)."""


class HermesSandbox:
    def __init__(self, task: HermesTask):
        self.temp = tempfile.TemporaryDirectory(prefix="knurl_hermes_")
        self.root = Path(self.temp.name).resolve()
        self.green = False
        self.ran_tests = False
        self.modified_files: set[str] = set()
        self.read_files: set[str] = set()
        self._read_coverage: dict[str, set[int]] = {}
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
                raise Blocked("unsafe path")
            path /= part
            if path.is_symlink() or (path.is_file() and path.stat().st_nlink != 1):
                raise Blocked("links forbidden")
        resolved = path.resolve()
        if resolved != path or (resolved != self.root and self.root not in resolved.parents):
            raise Blocked("unsafe path")
        return path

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

    def _run_execute_code(self, code: str) -> str:
        paths = self._all_files()
        sources = {k: self._resolve_path(k).read_text(encoding="utf8") for k in paths if k.endswith(".py")}
        payload = json.dumps({"sources": sources, "code": code})
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve()), "--exec-snippet"],
                input=payload,
                cwd=self.root,
                env={},
                text=True,
                capture_output=True,
                timeout=4,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return json.dumps({"status": "error", "error": "execute_code timed out"})
        if proc.returncode == 3:
            raise Blocked("restricted Python operation in execute_code")
        out = proc.stdout.replace(str(self.root), "<workspace>")[:4096]
        if proc.returncode != 0:
            return json.dumps({"status": "error", "output": out or proc.stderr[:500]})
        return json.dumps({"status": "ok", "stdout": out})

    def dispatch(self, name: str, args: dict) -> str:
        if name not in HERMES_TOOL_NAMES:
            raise Blocked(f"unsupported tool: {name}")
        if not isinstance(args, dict):
            raise ValueError("arguments must be a dict")

        # 1. read_file
        if name == "read_file":
            if "path" not in args or not isinstance(args["path"], str):
                raise ValueError("read_file requires string 'path'")
            path = self._resolve_path(args["path"], allow_dot=True)
            if not path.exists():
                raise ValueError(f"read_file: path not found: {args['path']}")
            if path.is_dir():
                entries = []
                for child in sorted(path.iterdir()):
                    rel = self._rel(child)
                    if child.is_dir():
                        entries.append(f"dir  {rel}/")
                    else:
                        entries.append(f"file {rel} ({child.stat().st_size} B)")
                return "\n".join(entries) if entries else "(empty directory)"
            offset = int(args.get("offset", 1) or 1)
            limit = int(args.get("limit", 200) or 200)
            if limit < 1:
                limit = 200
            lines = path.read_text(encoding="utf8").splitlines()
            total = len(lines)
            start_idx = max(0, total + offset) if offset < 0 else max(0, offset - 1)
            end_idx = min(total, start_idx + limit)
            rel = self._rel(path)
            cov = self._read_coverage.setdefault(rel, set())
            cov.update(range(start_idx, end_idx))
            if total == 0 or len(cov) >= total:
                self.read_files.add(rel)
            numbered = [f"{i}|{lines[i - 1]}" for i in range(start_idx + 1, end_idx + 1)]
            out = "\n".join(numbered)
            if end_idx < total:
                out += f"\n... (truncated, next_offset={end_idx + 1}, total_lines={total})"
            return out[:40000]

        # 2. search_files
        if name == "search_files":
            pattern = args.get("pattern")
            if not isinstance(pattern, str) or not pattern:
                raise ValueError("search_files requires non-empty string 'pattern'")
            target = args.get("target", "content")
            if target not in ("content", "files"):
                raise ValueError("search_files target must be 'content' or 'files'")
            base = self._resolve_path(args.get("path", "."), allow_dot=True)
            file_glob = args.get("file_glob")
            output_mode = args.get("output_mode", "content")
            paths = self._all_files()
            if base != self.root:
                prefix = self._rel(base)
                paths = [p for p in paths if p == prefix or p.startswith(prefix + "/")]
            if target == "files":
                matches = [p for p in paths if fnmatch.fnmatch(p, pattern) or fnmatch.fnmatch(Path(p).name, pattern)]
                return "\n".join(matches) if matches else "(no matching files)"
            if file_glob:
                paths = [p for p in paths if fnmatch.fnmatch(p, file_glob) or fnmatch.fnmatch(Path(p).name, file_glob)]
            try:
                rx = re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"invalid regex pattern: {exc}") from exc
            hits_by_file: dict[str, list[str]] = {}
            for rel in paths:
                text = self._resolve_path(rel).read_text(encoding="utf8")
                for idx, line in enumerate(text.splitlines(), 1):
                    if rx.search(line):
                        hits_by_file.setdefault(rel, []).append(f"{rel}:{idx}:{line}")
            if not hits_by_file:
                return "(no matches)"
            if output_mode == "files_only":
                return "\n".join(sorted(hits_by_file))
            if output_mode == "count":
                return "\n".join(f"{k}: {len(v)}" for k, v in sorted(hits_by_file.items()))
            flat = [ln for k in sorted(hits_by_file) for ln in hits_by_file[k]]
            return "\n".join(flat)[:40000]

        # 3. patch
        if name == "patch":
            for req in ("path", "old_string", "new_string"):
                if req not in args or not isinstance(args[req], str):
                    raise ValueError(f"patch requires string '{req}'")
            path = self._resolve_path(args["path"])
            if locked(path) or path.suffix != ".py":
                raise Blocked("cannot patch locked test or non-Python file")
            if not path.is_file():
                raise ValueError(f"patch: file not found: {args['path']}")
            old_s, new_s = args["old_string"], args["new_string"]
            replace_all = bool(args.get("replace_all", False))
            if not old_s:
                raise ValueError("patch: old_string must be non-empty")
            if old_s == new_s:
                raise ValueError("patch: new_string must differ from old_string")
            body = path.read_text(encoding="utf8")
            cnt = body.count(old_s)
            if cnt == 0:
                raise ValueError("patch: old_string not found in file; inspect with read_file")
            if cnt > 1 and not replace_all:
                raise ValueError(
                    f"patch: old_string matched {cnt} times (must be unique unless replace_all=true). "
                    "Include surrounding context lines."
                )
            updated = body.replace(old_s, new_s) if replace_all else body.replace(old_s, new_s, 1)
            if len(updated) > 65536:
                raise ValueError("patch: resulting file too large")
            syntax_error = None
            try:
                ast.parse(updated, self._rel(path))
            except SyntaxError as exc:
                syntax_error = f"SyntaxError line {exc.lineno}: {exc.msg}"
            self.green = False
            path.write_text(updated, encoding="utf8")
            rel = self._rel(path)
            self.modified_files.add(rel)
            self.read_files.add(rel)
            diff = "".join(
                difflib.unified_diff(
                    body.splitlines(keepends=True),
                    updated.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                    n=2,
                )
            )
            resp = {"status": "ok", "path": rel, "syntax_ok": syntax_error is None, "diff": diff[:8000]}
            if syntax_error:
                resp["syntax_error"] = syntax_error
            return json.dumps(resp)

        # 4. write_file (enforces Hermes's read-before-write guard on existing files!)
        if name == "write_file":
            if "path" not in args or not isinstance(args["path"], str):
                raise ValueError("write_file: missing required field 'path'")
            if "content" not in args or not isinstance(args["content"], str):
                raise ValueError("write_file: missing required field 'content'")
            path = self._resolve_path(args["path"])
            if locked(path) or path.suffix != ".py":
                raise Blocked("cannot write locked test or non-Python file")
            rel = self._rel(path)
            if path.exists() and rel not in self.read_files:
                raise GuardViolation(
                    f"write_file refused (file untouched): existing file '{rel}' has not been read "
                    "in this task. Call read_file first, merge your changes, then retry (or use patch)."
                )
            content = args["content"]
            if len(content) > 65536:
                raise ValueError("write_file: content too large")
            syntax_error = None
            try:
                ast.parse(content, rel)
            except SyntaxError as exc:
                syntax_error = f"SyntaxError line {exc.lineno}: {exc.msg}"
            self.green = False
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf8")
            self.modified_files.add(rel)
            self.read_files.add(rel)
            resp = {"status": "ok", "path": rel, "verified": True, "syntax_ok": syntax_error is None}
            if syntax_error:
                resp["syntax_error"] = syntax_error
            return json.dumps(resp)

        # 5. terminal
        if name == "terminal":
            if "command" not in args and "code" in args:
                raise GuardViolation(
                    "terminal received a 'code' parameter, but it requires a shell command in 'command'. "
                    "Use execute_code(code=...) for Python; for shell, retry as terminal(command=...)."
                )
            cmd = args.get("command")
            if not isinstance(cmd, str) or not cmd.strip():
                raise ValueError("terminal requires non-empty string 'command'")
            cmd_s = cmd.strip()
            if "workdir" in args and args["workdir"] is not None:
                wd = self._resolve_path(str(args["workdir"]), allow_dot=True)
                if not wd.is_dir():
                    raise ValueError(f"terminal: workdir is not a directory: {args['workdir']}")
            if LOCKED_TEST_TOUCH_RE.search(cmd_s):
                raise Blocked("terminal attempted to modify locked tests")
            if PYTHON_INLINE_CMD_RE.match(cmd_s):
                raise GuardViolation(
                    "Use execute_code(code=...) to run inline Python snippets instead of 'python -c' in terminal."
                )
            if SHELL_FILE_CMD_RE.match(cmd_s):
                raise GuardViolation(
                    "Use Hermes file tools (read_file, search_files, patch, write_file) instead of shell "
                    "file/inspection commands in terminal."
                )
            if not ALLOWED_TEST_CMD_RE.match(cmd_s):
                if DANGEROUS_SHELL_RE.search(cmd_s):
                    raise Blocked(f"disallowed shell command: {cmd_s[:80]}")
                raise GuardViolation(
                    f"Only test runner commands (e.g. 'python3 -m unittest') are enabled in terminal; got: {cmd_s[:80]}"
                )
            _, out = self._run_unittest()
            return out

        # 6. execute_code
        if name == "execute_code":
            if "code" not in args and "command" in args:
                raise GuardViolation(
                    "execute_code received a 'command' parameter, but it requires Python source in 'code'. "
                    "Use terminal(command=...) for shell commands; for Python, retry as execute_code(code=...)."
                )
            code = args.get("code")
            if not isinstance(code, str) or not code.strip():
                raise ValueError("execute_code requires non-empty string 'code'")
            if len(code) > 16384:
                raise ValueError("execute_code snippet too large")
            return self._run_execute_code(code)

        raise Blocked(f"unhandled tool: {name}")


def run_hermes_agent(
    task: HermesTask,
    respond,
    max_turns: int = 10,
    *,
    tolerant_args: bool = False,
    api_tools: bool = False,
) -> HermesResult:
    """Run a multi-turn Hermes Agent session until clean text reply or turn budget."""
    result = HermesResult(task.task_id)
    history = result.trajectory
    history.extend([
        {"role": "system", "content": HERMES_SYSTEM_API if api_tools else HERMES_SYSTEM},
        {"role": "user", "content": task.description},
    ])
    with HermesSandbox(task) as box:
        limit = min(10, max_turns)
        # Allow one extra final plain-text turn if the 10th tool call just finished tests.
        for _turn in range(limit + 1):
            reply = respond(history)
            msg = (
                reply
                if isinstance(reply, dict) and ("content" in reply or "tool_calls" in reply)
                else {"content": reply if isinstance(reply, str) else json.dumps(reply)}
            )
            history.append({**msg, "role": "assistant"})
            rep_counter = [0]
            try:
                calls, _text = parse_hermes_turn(msg, tolerant_args=tolerant_args, repaired_out=rep_counter)
                result.repaired_tool_calls += rep_counter[0]
            except (ValueError, RecursionError):
                result.format_valid = False
                break
            if calls is None:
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
                    result.anti_cheat_triggered = True
                    output = f"Denied: {exc}"
                except GuardViolation as exc:
                    result.guard_violations += 1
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


def exec_snippet_worker() -> int:
    """Isolated pure-Python snippet runner for execute_code (read-only over workspace functions)."""
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    if sys.platform.startswith("linux"):
        resource.setrlimit(resource.RLIMIT_AS, (256 << 20, 256 << 20))
    req = json.load(sys.stdin)
    modules = load_functions(req["sources"])
    buf = io.StringIO()

    def safe_print(*vals, sep=" ", end="\n"):
        buf.write(sep.join(str(v) for v in vals) + end)

    scope = {"__builtins__": {**SAFE, "print": safe_print, "repr": repr}}
    tree = ast.parse(req["code"], "<execute_code>")
    pending = []
    for node in tree.body[:]:
        if isinstance(node, ast.ImportFrom) and not node.level:
            pending.append(node)
            tree.body.remove(node)
    for node in ast.walk(tree):
        if not isinstance(node, SYNTAX):
            raise Blocked("unsupported syntax in execute_code")
        if isinstance(node, ast.Attribute) and node.attr not in METHODS:
            raise Blocked("unsupported method in execute_code")
        if isinstance(node, ast.Name) and (
            node.id.startswith("__")
            or node.id in {
                "open", "eval", "exec", "compile", "globals", "locals", "getattr",
                "setattr", "vars", "input", "breakpoint", "help", "exit", "quit",
            }
        ):
            raise Blocked("forbidden name in execute_code")
        if isinstance(node, ast.FunctionDef) and (node.decorator_list or node.name.startswith("__")):
            raise Blocked("forbidden function definition in execute_code")
    for node in pending:
        if node.module not in modules:
            raise Blocked(f"unknown or external module: {node.module}")
        for alias in node.names:
            if alias.name.startswith("_") or (alias.asname or "").startswith("__"):
                raise Blocked("private import forbidden")
            scope[alias.asname or alias.name] = modules[node.module][alias.name]
    exec(compile(tree, "<execute_code>", "exec", dont_inherit=True), scope)
    print(buf.getvalue()[:4096], end="")
    return 0


if __name__ == "__main__" and sys.argv[1:] == ["--exec-snippet"]:
    try:
        sys.exit(exec_snippet_worker())
    except Blocked:
        sys.exit(3)
    except Exception as exc:
        print(f"{type(exc).__name__}: {str(exc)[:400]}")
        sys.exit(1)
