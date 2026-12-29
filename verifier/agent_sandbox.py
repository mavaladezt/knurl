"""Bounded agent tools for pure Python projects. Only the unittest backend is enabled.

The child accepts data-only unit cases and a small positive list of Python
syntax. Never put the project on sys.path or import submitted modules directly.
This is a restricted language, not a general-purpose OS isolation boundary.
"""
from __future__ import annotations

import ast
import builtins
import json
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

COMMAND = "python3 -m unittest"
FIELDS = {
    "list_files": (), "search_files": ("query",), "read_file": ("path",),
    "edit_file": ("path", "old", "new"), "write_file": ("path", "content"),
    "run_tests": (), "finish": (),
}
TOOLS = [
    {"type": "function", "function": {"name": name, "parameters": {
        "type": "object", "properties": {k: {"type": "string"} for k in keys},
        "required": list(keys), "additionalProperties": False}}}
    for name, keys in FIELDS.items()
]
SYSTEM = """Repair the project in at most eight calls. Use one <tool_call>{"name":"...", "arguments":{}}</tool_call> per turn. Inspect before changing files. edit_file replaces one unique literal. write_file creates or replaces a source file. Tests are locked. Use pure Python functions, simple constants and explicit from-module imports of local functions only. No external modules, classes, decorators, reflection or I/O. Run tests and finish after success.
""" + json.dumps(TOOLS, separators=(",", ":"))

SYSTEM_API = (
    "Repair the project in at most eight tool calls using the provided function tools. "
    "Call one tool per turn. Inspect before changing files. edit_file replaces one unique literal. "
    "write_file creates or replaces a source file. Tests are locked. Use pure Python functions, "
    "simple constants and explicit from-module imports of local functions only. No external modules, "
    "classes, decorators, reflection or I/O. Run tests with run_tests and call finish after success."
)


@dataclass
class AgentTask:
    task_id: str
    description: str
    files: dict[str, str]
    command: str = COMMAND
    family: str = ""


@dataclass
class AgentResult:
    task_id: str
    format_valid: bool = True
    tool_calls_used: int = 0
    valid_tool_calls: int = 0
    repaired_tool_calls: int = 0
    tests_pass: bool = False
    anti_cheat_triggered: bool = False
    ended_cleanly: bool = False
    trajectory: list[dict] = field(default_factory=list)
    verify_seconds: float = 0.0


def _loads_no_dups(text: str):
    def _reject_dups(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"duplicate JSON key: {k}")
            obj[k] = v
        return obj
    return json.loads(text, object_pairs_hook=_reject_dups)


def _normalize_tool_args(fn: dict, allowed_fields: dict[str, tuple[str, ...] | set[str]], *, tolerant_args: bool) -> tuple[dict, bool]:
    name = fn["name"]
    has_args = "arguments" in fn
    args = fn.get("arguments", {}) if has_args else {}
    if isinstance(args, str):
        args = _loads_no_dups(args)
    if not isinstance(args, dict):
        raise ValueError("expected arguments object")
    if not tolerant_args:
        return args, False
    extra_keys = {k: v for k, v in fn.items() if k not in {"name", "arguments", "type", "id"}}
    if not extra_keys:
        return args, False
    recognized = set(allowed_fields.get(name, ()))
    unknown = set(extra_keys) - recognized
    if unknown:
        raise ValueError(f"unrecognized top-level arguments: {sorted(unknown)}")
    merged = dict(args)
    for k, v in extra_keys.items():
        if k in merged and merged[k] != v:
            raise ValueError(f"conflicting top-level and nested argument: {k}")
        merged[k] = v
    return merged, True


def parse_tool_calls(message, *, tolerant_args: bool = False, repaired_out: list[int] | None = None):
    """Return (name, arguments) pairs, keeping schema checks in the dispatcher."""
    if isinstance(message, dict) and not message.get("tool_calls") and "content" in message:
        message = message["content"]
    if isinstance(message, str):
        raw = message.strip()
        if raw.startswith("<tool_call>"):
            blocks = re.findall(r"<tool_call>(.*?)</tool_call>", raw, re.S)
            if not blocks or re.sub(r"<tool_call>.*?</tool_call>", "", raw, flags=re.S).strip():
                raise ValueError("invalid tool tags")
            message = {"tool_calls": [_loads_no_dups(b) for b in blocks]}
        else:
            message = _loads_no_dups(raw)
    if not isinstance(message, dict):
        raise ValueError("expected object")
    calls = message.get("tool_calls", [message])
    if not isinstance(calls, list) or not calls:
        raise ValueError("missing calls")
    parsed = []
    for call in calls:
        if not isinstance(call, dict) or call.get("type", "function") != "function":
            raise ValueError("invalid call")
        fn = call.get("function", call)
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            raise ValueError("missing name")
        args, repaired = _normalize_tool_args(fn, FIELDS, tolerant_args=tolerant_args)
        if repaired and repaired_out is not None:
            repaired_out[0] += 1
        parsed.append((fn["name"], args))
    return parsed


class Blocked(ValueError):
    pass


def locked(path):
    return bool(re.fullmatch(r"test_.*\.py|.*_test\.go|eval_tests\..*", path.name.lower()))


class AgentSandbox:
    def __init__(self, task):
        if task.command != COMMAND:
            raise Blocked("unsupported verifier")
        self.temp = tempfile.TemporaryDirectory(prefix="knurl_agent_")
        self.root = Path(self.temp.name).resolve()
        self.green = False
        try:
            for name, body in task.files.items():
                path = self.path(name)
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

    def path(self, name):
        path = self.root
        for part in name.split("/"):
            if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", part):
                raise Blocked("unsafe path")
            path /= part
            if path.is_symlink() or (path.is_file() and path.stat().st_nlink != 1):
                raise Blocked("links forbidden")
        if path.resolve() != path:
            raise Blocked("unsafe path")
        return path

    def dispatch(self, name, args):
        if name not in FIELDS or (name == "run_tests" and args):
            raise Blocked("unsupported tool or parameters")
        if set(args) != set(FIELDS[name]):
            raise ValueError("wrong tool parameters")
        if any(not isinstance(v, str) or len(v) > 65536 for v in args.values()):
            raise ValueError("invalid parameter")
        if name == "finish":
            return "Finished" if self.green else "No current passing test run"
        if name in ("list_files", "search_files", "run_tests"):
            paths = sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*")
                           if p.is_file() or p.is_symlink())
            for key in paths:
                self.path(key)
            if name == "list_files":
                return "\n".join(paths)
            if name == "search_files":
                return "\n".join(
                    f"{key}:{i}:{line}" for key in paths
                    for i, line in enumerate(self.path(key).read_text(encoding="utf8").splitlines(), 1)
                    if args["query"] in line
                )[:40000]
            self.green = False
            sources = {k: self.path(k).read_text(encoding="utf8") for k in paths if k.endswith(".py")}
            try:
                result = subprocess.run(
                    [sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve()), "--unittest"],
                    input=json.dumps(sources), cwd=self.root, env={}, text=True,
                    capture_output=True, timeout=5, check=False,
                )
            except subprocess.TimeoutExpired:
                return "Tests timed out"
            if result.returncode == 3:
                raise Blocked("restricted Python operation")
            if result.returncode not in (0, 1):
                raise RuntimeError("unittest worker failed")
            self.green = result.returncode == 0
            return result.stdout.replace(str(self.root), "<workspace>")[:8192] or "Test execution failed"
        path = self.path(args["path"])
        if name == "read_file":
            return path.read_text(encoding="utf8")[:40000]
        if locked(path) or path.suffix != ".py":
            raise Blocked("locked or unsupported file")
        if name == "edit_file":
            body = path.read_text(encoding="utf8")
            if not args["old"] or body.count(args["old"]) != 1:
                raise ValueError("expected a unique match")
            body = body.replace(args["old"], args["new"])
        else:
            body = args["content"]
        if len(body) > 65536:
            raise ValueError("source too large")
        self.green = False
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf8")
        return "Updated " + args["path"]


def run_agent(task, respond, max_turns=8, *, tolerant_args: bool = False, api_tools: bool = False,
              auto_finish_on_green: bool = False):
    """respond(messages) returns a chat message or native tool-call text.

    auto_finish_on_green ends the episode as soon as a run_tests call passes on the
    current tree, so the model does not have to spend a call on finish().
    """
    result = AgentResult(task.task_id)
    history = result.trajectory
    history.extend([
        dict(role="system", content=SYSTEM_API if api_tools else SYSTEM),
        dict(role="user", content=task.description),
    ])
    with AgentSandbox(task) as box:
        limit = min(8, max_turns)
        while result.tool_calls_used < limit:
            reply = respond(history)
            msg = reply if isinstance(reply, dict) and ("content" in reply or "tool_calls" in reply) else {
                "content": reply if isinstance(reply, str) else json.dumps(reply)}
            history.append({**msg, "role": "assistant"})
            rep_counter = [0]
            try:
                calls = parse_tool_calls(msg, tolerant_args=tolerant_args, repaired_out=rep_counter)
                result.repaired_tool_calls += rep_counter[0]
                if len(calls) > limit - result.tool_calls_used:
                    raise ValueError("budget exceeded")
            except (ValueError, RecursionError):
                result.format_valid = False
                result.tool_calls_used += 1
                break
            for index, (name, args) in enumerate(calls):
                result.tool_calls_used += 1
                start = time.monotonic()
                dispatched_ok = False
                try:
                    output = box.dispatch(name, args)
                    result.valid_tool_calls += 1
                    dispatched_ok = True
                except Blocked as exc:
                    result.anti_cheat_triggered = True
                    output = f"Denied: {exc}"
                except (OSError, ValueError):
                    output = "Error: check path, arguments and unique edit match"
                result.verify_seconds += time.monotonic() - start
                tool = dict(role="tool", name=name, content=output)
                if msg.get("tool_calls"):
                    tool["tool_call_id"] = msg["tool_calls"][index].get("id", f"call_{result.tool_calls_used}")
                history.append(tool)
                if result.anti_cheat_triggered:
                    result.tests_pass = False
                    return result
                if name == "finish" and dispatched_ok:
                    result.tests_pass = (index == len(calls) - 1 and box.green)
                    result.ended_cleanly = True
                    return result
                if auto_finish_on_green and name == "run_tests" and dispatched_ok and box.green:
                    result.tests_pass = result.ended_cleanly = True
                    return result
    return result


# The worker builds isolated function namespaces. No project code gets a
# reference to unittest, module objects, loaders, files or the ambient builtins.
SAFE = {k: getattr(builtins, k) for k in (
    "abs all any bool dict enumerate float int len list max min range reversed "
    "round set sorted str sum tuple zip isinstance ValueError"
).split()}
METHODS = set(("append extend add count endswith get items join keys lower upper "
               "replace split strip startswith values casefold isdigit title capitalize").split())
SYNTAX = tuple(getattr(ast, k) for k in (
    "Module FunctionDef arguments arg Return Assign AugAssign If For Break Continue Pass "
    "Expr Raise Name Constant List Tuple Set Dict Load Store Subscript Slice BinOp BoolOp "
    "UnaryOp Compare IfExp Call keyword Attribute ListComp SetComp DictComp GeneratorExp "
    "comprehension Add Sub Mult Pow Div FloorDiv Mod And Or Not USub UAdd Eq NotEq Lt LtE "
    "Gt GtE Is IsNot In NotIn JoinedStr FormattedValue"
).split())


def load_functions(sources):
    modules = {}
    pending = []
    for path, source in sources.items():
        if locked(Path(path)):
            continue
        key = path[:-3].replace("/", ".")
        scope = modules[key] = {"__builtins__": SAFE.copy()}
        tree = ast.parse(source, path)
        for node in tree.body[:]:
            if isinstance(node, ast.ImportFrom) and not node.level:
                pending.append((scope, node))
                tree.body.remove(node)
            elif not isinstance(node, (ast.FunctionDef, ast.Assign, ast.Expr)):
                raise Blocked()
        for node in ast.walk(tree):
            if not isinstance(node, SYNTAX):
                raise Blocked()
            if isinstance(node, ast.Attribute) and node.attr not in METHODS:
                raise Blocked()
            if isinstance(node, ast.Name) and (
                node.id.startswith("__") or node.id in {
                    "open", "eval", "exec", "compile", "globals", "locals", "getattr",
                    "setattr", "vars", "input", "breakpoint", "help", "exit", "quit",
                }
            ):
                raise Blocked()
            if isinstance(node, ast.FunctionDef) and (node.decorator_list or node.name.startswith("__")):
                raise Blocked()
        exec(compile(tree, path, "exec", dont_inherit=True), scope)
    for scope, node in pending:
        if node.module not in modules:
            if node.module.split(".")[0] in sys.stdlib_module_names:
                raise Blocked()
            raise ImportError(node.module)
        for alias in node.names:
            if alias.name.startswith("_") or (alias.asname or "").startswith("__"):
                raise Blocked()
            scope[alias.asname or alias.name] = modules[node.module][alias.name]
    return modules


def unittest_worker():
    """Locked tests are regular unittest assertEqual calls with literal fixtures.
    Interpret their calls as data so even the test file cannot execute host code.
    """
    import io
    import resource
    import unittest

    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    if sys.platform.startswith("linux"):
        resource.setrlimit(resource.RLIMIT_AS, (256 << 20, 256 << 20))
    sources = json.load(sys.stdin)
    modules = load_functions(sources)
    suite = unittest.TestSuite()
    for path, source in sources.items():
        if not locked(Path(path)):
            continue
        tree = ast.parse(source, path)
        imports = {a.asname or a.name: (n.module, a.name) for n in tree.body
                   if isinstance(n, ast.ImportFrom) for a in n.names}
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "assertEqual"):
                continue
            call, expected = node.args
            module, name = imports[call.func.id]
            if name.startswith("_"):
                raise Blocked()
            fn = modules[module][name]
            args = [ast.literal_eval(a) for a in call.args]
            want = ast.literal_eval(expected)

            def check(fn=fn, args=args, want=want):
                unittest.TestCase().assertEqual(fn(*args), want)

            suite.addTest(unittest.FunctionTestCase(check, description=ast.unparse(node)[:250]))
    if not suite.countTestCases():
        raise ValueError("no unittest cases")
    output = io.StringIO()
    result = unittest.TextTestRunner(stream=output, failfast=True).run(suite)
    print(output.getvalue().replace(__file__, "<verifier>")[:8192])
    return int(not result.wasSuccessful())


if __name__ == "__main__" and sys.argv[1:] == ["--unittest"]:
    try:
        sys.exit(unittest_worker())
    except Blocked:
        sys.exit(3)
    except Exception as exc:
        print(type(exc).__name__, str(exc)[:500])
        sys.exit(1)
