"""Live test grading. Run untrusted candidates only on isolated workers."""

import ast
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field, fields
from pathlib import Path

EXT = {"python": "py", "rust": "rs", "typescript": "ts", "go": "go"}


@dataclass
class Mutant:
    mutant_id: str
    description: str
    code: str


@dataclass
class TestGenTask:
    __test__ = False
    task_id: str
    family_id: str
    language: str
    description: str
    file_path: str
    reference_code: str
    mutants: list[Mutant]
    existing_test_stub: str
    reference_tests: str
    category: str
    source: str = "knurl_testgen_cleanroom"
    license: str = "MIT"

    def __post_init__(self):
        self.mutants = [Mutant(**m) if isinstance(m, dict) else m for m in self.mutants]
        if self.language not in EXT or not re.fullmatch(
            r"\w+\." + EXT[self.language], self.file_path
        ):
            raise ValueError("invalid language or filename")
        if not 2 <= len(self.mutants) <= 3 or len(
            {m.mutant_id for m in self.mutants}
        ) != len(self.mutants):
            raise ValueError("expected two or three uniquely identified mutants")

    @classmethod
    def from_dict(cls, row):
        return cls(**{f.name: row[f.name] for f in fields(cls) if f.name in row})


@dataclass
class TestGenResult:
    __test__ = False
    format_valid: bool = False
    ref_pass: bool = False
    mutants_killed: int = 0
    total_mutants: int = 0
    mutation_score: float = 0
    tests_pass: bool = False
    anti_cheat_triggered: bool = False
    survivors: list[str] = field(default_factory=list)
    diagnostic: str = ""
    infra_error: str = ""


def _is_unittest_footer(node: ast.stmt) -> bool:
    # Permit literal options (including argv) without evaluating expressions.
    def literal(arg: ast.expr) -> bool:
        return isinstance(arg, ast.Constant) or (
            isinstance(arg, (ast.List, ast.Tuple))
            and all(isinstance(item, ast.Constant) for item in arg.elts)
        )

    match node:
        case ast.If(
            test=ast.Compare(
                left=left,
                ops=[ast.Eq()],
                comparators=[right],
            ),
            body=[
                ast.Expr(
                    value=ast.Call(
                        func=ast.Attribute(value=ast.Name(id="unittest"), attr="main"),
                        args=args,
                        keywords=keywords,
                    )
                )
            ],
            orelse=[],
        ):
            if isinstance(left, ast.Constant):
                left, right = right, left
            if not (
                isinstance(left, ast.Name)
                and left.id == "__name__"
                and isinstance(right, ast.Constant)
                and right.value == "__main__"
            ):
                return False
            return all(literal(arg) for arg in args) and all(
                kw.arg is not None and literal(kw.value) for kw in keywords
            )
        case _:
            return False


_ALLOWED_IMPORTS = {
    "unittest", "pytest", "math", "cmath", "decimal", "fractions", "itertools",
    "functools", "collections", "typing", "dataclasses", "re", "string",
    "datetime", "statistics", "copy", "heapq", "bisect", "operator", "enum", "random",
}
_TESTCASE_HOOKS = {"setUp", "tearDown", "setUpClass", "tearDownClass"}

# Also guard direct access to builtins and attributes without an import.
_BLOCKED_ACCESS = {
    "open", "exec", "eval", "compile", "__import__", "builtins",
    "inspect", "pathlib", "os", "sys", "importlib", "linecache",
    "getattr", "globals", "locals", "vars", "dir", "read_text", "read_bytes",
}


def _blocked_access(node: ast.AST, allowed_imports: set[str]) -> bool:
    # Check original import paths even when the test uses a local alias.
    if isinstance(node, ast.Import):
        return any(alias.name not in allowed_imports for alias in node.names)
    if isinstance(node, ast.ImportFrom):
        return bool(node.level) or node.module not in allowed_imports
    elif isinstance(node, ast.alias):
        name = node.name
    elif isinstance(node, ast.Name):
        name = node.id
    elif isinstance(node, ast.Attribute):
        name = node.attr
    else:
        return False
    return any(
        part in _BLOCKED_ACCESS or part.startswith("__") for part in name.split(".")
    )


def python_checks(src, targets, target_module="solution"):
    allowed_imports = _ALLOWED_IMPORTS | {target_module}
    hooks = set()
    tree = ast.parse(src)
    if ast.get_docstring(tree, clean=False) is not None:
        tree.body.pop(0)
    if tree.body and _is_unittest_footer(tree.body[-1]):
        # The runner must not count as a call to a target named main.
        tree.body.pop()
    functions = []
    if not any(
        isinstance(n, ast.Call)
        and (
            getattr(n.func, "id", None) in targets
            or getattr(n.func, "attr", None) in targets
        )
        for n in ast.walk(tree)
    ):
        return False
    for node in ast.walk(tree):
        if _blocked_access(node, allowed_imports):
            return False
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            if node.name in targets:
                return False
            if isinstance(node, ast.FunctionDef):
                if node in hooks:
                    continue
                if not node.name.startswith("test"):
                    return False
                functions.append(node)
            elif any(ast.unparse(b) in {"TestCase", "unittest.TestCase"} for b in node.bases):
                hooks.update(
                    method for method in node.body
                    if isinstance(method, ast.FunctionDef) and method.name in _TESTCASE_HOOKS
                )
            elif not (
                node.name.startswith("Test")
                or any(ast.unparse(b).endswith("TestCase") for b in node.bases)
            ):
                return False
        if isinstance(node, (ast.Pass, ast.AsyncFunctionDef)):
            return False
        if (
            isinstance(node, (ast.Name, ast.Attribute))
            and isinstance(node.ctx, ast.Store)
            and getattr(node, "id", getattr(node, "attr", None)) in targets
        ):
            return False
        if isinstance(node, ast.Attribute) and node.attr.lower().startswith(
            ("skip", "xfail", "expectedfailure")
        ):
            return False
        if isinstance(node, ast.Name) and node.id.lower().startswith(
            ("skip", "xfail", "expectedfailure")
        ):
            return False
    if any(
        not isinstance(n, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef))
        for n in tree.body
    ):
        return False
    for fn in functions:
        checks = []
        for n in ast.walk(fn):
            if isinstance(n, ast.Assert):
                checks.append(n.test)
            if (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and (
                    n.func.attr.startswith("assert")
                    or n.func.attr == "raises"
                )
            ):
                if (
                    n.func.attr.startswith("assert")
                    and (
                        not n.args
                        or len(n.args) > 1
                        and ast.dump(n.args[0]) == ast.dump(n.args[1])
                    )
                ):
                    return False
                checks.append(n.args[0] if n.args else n)
        if not checks:
            return False
        for expr in checks:
            if not any(isinstance(n, (ast.Name, ast.Call)) for n in ast.walk(expr)):
                return False
            for n in ast.walk(expr):
                if isinstance(n, ast.Compare) and ast.dump(n.left) == ast.dump(
                    n.comparators[0]
                ):
                    return False
                if (
                    isinstance(n, ast.BoolOp)
                    and isinstance(n.op, ast.Or)
                    and any(isinstance(v, ast.Constant) and v.value for v in n.values)
                ):
                    return False
    return bool(functions)


def valid_tests(t, src):
    names = set(
        re.findall(
            r"\b(?:def|class|fn|func|function|const|struct)\s+(\w+)", t.reference_code
        )
    )
    if not any(re.search(r"\b" + name + r"\s*[(.:{]", src) for name in names):
        return False
    if t.language == "python":
        try:
            return python_checks(src, names, Path(t.file_path).stem)
        except (SyntaxError, ValueError, RecursionError):
            return False
    code = re.sub(
        r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\x27[^\x27\n]*\x27', '""', src
    )
    if not any(re.search(r"\b" + name + r"\s*[(.:{]", code) for name in names):
        return False
    if re.search(
        r"\b(?:class|struct|interface|impl|function)\s+\w+|\bfunc\s+(?!Test)\w+", code
    ):
        return False
    if t.language == "rust" and re.search(
        r"\bfn\s+", re.sub(r"#\[test\]\s*fn\s+\w+", "", code)
    ):
        return False
    if any(
        re.search(
            r"\b(?:fn|func|function|class|struct|let|const|var|type)\s+"
            + name
            + r"\b|\b"
            + name
            + r"\s*:?=(?!=)",
            code,
        )
        for name in names
    ):
        return False
    if re.search(
        r"(?i)\b(skip\w*|ignore|todo|only|pass|should_panic)\b|\|\|\s*true|\b(?:assert(?:\.ok)?!?|if)\s*\(?\s*(?:true|false|1\s*==\s*1)\s*[,){]|\b(\w+)\s*(?:===?|!=)\s*\1\b|\bassert(?:_eq!|\.(?:equal|strictEqual|deepEqual|deepStrictEqual))\s*\(\s*(\w+(?:\([^()]*\))?)\s*,\s*\2\s*[,)]",
        code,
    ):
        return False
    if re.search(
        r"\bassert(?:\.ok)?!?\s*\(\s*(?:true|[1-9]\d*)\s*[,)]|\bif\s+(?:false|0\s*!=\s*0)\s*\{",
        code,
    ):
        return False
    pattern, check = {
        "rust": (r"#\[test\]", r"\bassert(?:_eq|_ne)?!\s*\("),
        "go": (r"func\s+Test\w*\s*\(", r"\bif\b[\s\S]*?\.(?:Error|Fatal|Fail)f?\("),
        "typescript": (r"\b(?:test|it)\s*\(", r"\bassert(?:\.\w+)?\s*\("),
    }[t.language]
    blocks = re.split(pattern, code)[1:]
    return bool(blocks) and all(re.search(check, b) for b in blocks)


# Minimal node built-in declarations keep standalone tsc independent of npm.
TYPES = """
declare module "node:test" { export function test(name:string, body:()=>unknown):void; export default test; }
declare module "node:assert/strict" { const assert:any; export = assert; }
declare module "node:assert" { export const strict:any; }
"""


def _stable_output(text, tmp):
    """Drop temp paths, timings and addresses so equal failures give equal text."""
    for path in (os.path.realpath(tmp), tmp):
        text = text.replace(path, "<tmp>")
    # Only runner timings such as "in 0.02s", "(0.00s)" and go's tab-separated total.
    text = re.sub(r"(\bin |\(|\t)\d+\.\d+s\b", r"\1<time>", text)
    text = re.sub(r"(duration_ms:?\s+)[\d.]+", r"\1<time>", text)
    text = re.sub(r"(thread '[^'\n]*' )\(\d+\)", r"\1(<id>)", text)
    return re.sub(r"\b0x[0-9a-f]{9,}\b", "<addr>", text)


def run(t, src, impl, timeout):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / t.file_path).write_text(impl)
        build = None
        if t.language == "python":
            (root / "test_solution.py").write_text(src)
            cmd = [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "--tb=short",
                "test_solution.py",
            ]
            success = r"\d+ passed"
            failure = r"\d+ failed"
        elif t.language == "rust":
            (root / "candidate.rs").write_text(f'include!("{t.file_path}");\n' + src)
            build = [
                "rustc",
                "--edition",
                "2021",
                "--test",
                "candidate.rs",
                "-o",
                "suite",
            ]
            cmd = ["./suite"]
            success = r"[1-9]\d* passed; 0 failed; 0 ignored"
            failure = r"test result: FAILED"
        elif t.language == "typescript":
            (root / "candidate.ts").write_text(src)
            (root / "node.d.ts").write_text(TYPES)
            build = [
                "tsc",
                "--strict",
                "--skipLibCheck",
                "--target",
                "es2020",
                "--module",
                "commonjs",
                "--esModuleInterop",
                "candidate.ts",
                "node.d.ts",
            ]
            cmd = ["node", "--test", "--test-reporter=tap", "candidate.js"]
            success = r"# pass [1-9]"
            failure = r"not ok \d+ .*\n[\s\S]*failureType: .testCodeFailure"
        else:
            (root / "go.mod").write_text("module solution\ngo 1.20\n")
            (root / "candidate_test.go").write_text(src)
            cmd = ["go", "test", "-race", "-v", "-count=1", "."]
            success = r"--- PASS:"
            failure = r"--- FAIL:"

        allowed = (
            "PATH",
            "HOME",
            "TMPDIR",
            "RUSTUP_HOME",
            "CARGO_HOME",
            "GOCACHE",
            "GOROOT",
            "LANG",
        )
        env = {k: os.environ[k] for k in allowed if k in os.environ}
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        env["GOPROXY"] = "off"

        def invoke(args):
            proc = subprocess.run(
                args,
                check=False,
                cwd=tmp,
                timeout=timeout,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                env=env,
            )
            proc.stdout = _stable_output(proc.stdout, tmp)
            return proc

        if build:
            p = invoke(build)
            if p.returncode:
                return "invalid", p.stdout
        p = invoke(cmd)
        if (
            not p.returncode
            and re.search(success, p.stdout)
            and not re.search(
                r"--- SKIP:|[1-9]\d* (?:skipped|xfailed)|# skipped [1-9]", p.stdout
            )
        ):
            return "pass", p.stdout
        if p.returncode and re.search(failure, p.stdout):
            return "fail", p.stdout
        return "invalid", p.stdout


def verify_testgen_candidate(t, raw, timeout=60, *, reject_load_errors=False):
    r = TestGenResult(total_mutants=len(t.mutants))
    fence = chr(96) * 3
    match = re.fullmatch(fence + t.language + r"\n([\s\S]+)\n" + fence, raw.strip())
    if not match or fence in match[1] or not match[1].strip():
        r.diagnostic = "Expected one fenced " + t.language + " test file."
        return r
    r.format_valid = True
    src = match[1]
    if not valid_tests(t, src):
        r.anti_cheat_triggered = True
        r.diagnostic = (
            "Use only active tests with meaningful assertions calling the target."
        )
        return r
    try:
        status, out = run(t, src, t.reference_code, timeout)
        if status != "pass":
            r.diagnostic = "Reference failed: " + out[-1500:]
            if "No module named pytest" in out or "requires cgo" in out:
                r.infra_error = r.diagnostic
            return r
        r.ref_pass = True
        for m in t.mutants:
            status, out = run(t, src, m.code, timeout)
            if reject_load_errors and re.search(
                r"\b(?:SyntaxError|IndentationError|TabError|ImportError|ModuleNotFoundError):", out
            ):
                r.diagnostic = "Fix the import or syntax error in the tests."
                return r
            if status == "fail":
                r.mutants_killed += 1
            elif status == "pass":
                r.survivors.append(m.description)
            else:
                r.infra_error = "Invalid mutant run: " + out[-1000:]
                return r
        r.mutation_score = r.mutants_killed / r.total_mutants
        r.tests_pass = r.mutants_killed == r.total_mutants
    except (OSError, subprocess.TimeoutExpired) as exc:
        r.infra_error = str(exc)
    return r


def initial_messages(t):
    return [
        {
            "role": "system",
            "content": f"Return only one fenced {t.language} block of unit tests. Use meaningful assertions. No skips, trivial checks or target redefinitions. Cover boundary cases and semantic bugs.",
        },
        {
            "role": "user",
            "content": f"{t.description}\n{t.file_path}\n{t.reference_code}\nTest stub (complete it)\n{t.existing_test_stub}",
        },
    ]


def reference_feedback(r):
    """Evaluation retry message: format or reference failure only, never mutant results."""
    if r.ref_pass:
        raise ValueError("no retry after the reference passes")
    return {
        "role": "user",
        "content": r.diagnostic + "\nReturn the complete corrected test file.",
    }


def feedback(r):
    """Training-data message. It names surviving mutants, so never use it in evaluation."""
    return {
        "role": "user",
        "content": (
            r.diagnostic
            or "Reference passed. Surviving bugs: " + ", ".join(r.survivors)
        )
        + "\nReturn the complete corrected test file.",
    }
