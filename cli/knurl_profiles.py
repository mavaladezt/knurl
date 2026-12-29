"""Pinned checks for single-file repairs. Only call verify on disposable snapshots."""
from __future__ import annotations

import ast
import difflib
import hashlib
import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

from cli.knurl_router import EXTENSIONS, MARKERS

_MARKERS = {**MARKERS, "pytest.ini": "py", "setup.cfg": "py", "setup.py": "py",
            "CMakeLists.txt": "cpp", "pom.xml": "jvm", "build.gradle": "jvm",
            "build.gradle.kts": "jvm", "build.zig": "zig", "Rattle.toml": "rattle",
            "schema.sql": "sql"}
MARKER_NAMES = frozenset(_MARKERS)
_ROLES = {"diff", "testgen", "reviewer", "agent", "hermes", "openclaw"}
_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
# Homebrew's JDK is keg-only. Put it before /usr/bin, where macOS keeps a javac stub.
_BREW_JDK = Path("/opt/homebrew/opt/openjdk/bin")
if _BREW_JDK.is_dir():
    _PATH = str(_BREW_JDK) + os.pathsep + _PATH
_VERSION_MANAGERS = re.compile(
    r"/\.?nvm/versions/|/\.?fnm(?:_multishells)?/|/mise/installs/|/\.?pyenv/versions/|/\.?sdkman/candidates/")


def _rust_toolchain(home: Path) -> tuple[Path, ...]:
    """The default rustup toolchain's bin directory, or the stable one, or nothing."""
    found = sorted(p for p in (home / "toolchains").glob("*/bin") if (p / "cargo").is_file())
    try:
        default = tomllib.loads((home / "settings.toml").read_text()).get("default_toolchain")
    except (OSError, ValueError):
        default = None

    def rank(path):
        name = path.parent.name
        return (not (default and (name == default or name.startswith(f"{default}-"))),
                not name.startswith("stable"))

    return tuple(sorted(found, key=rank)[:1])


def _managed_bins(path: str) -> list[Path]:
    """Version manager directories active on the caller's PATH. Shims need the manager's own state."""
    return [d for d in map(Path, dict.fromkeys(path.split(os.pathsep)))
            if d.is_absolute() and _VERSION_MANAGERS.search(f"{d}/") and d.name != "shims" and d.is_dir()]


def _install_root(directory: Path) -> Path:
    return directory.parent if directory.name == "bin" else directory


# Use an installed toolchain directly. Do not run rustup or mount the user's Cargo home.
_RUSTUP_HOME = Path(os.environ.get("RUSTUP_HOME") or Path.home() / ".rustup")
_RUST = _rust_toolchain(_RUSTUP_HOME)
_MANAGED = _managed_bins(os.environ.get("PATH", ""))
_USER_BINS = [Path("/usr/local/go/bin"), Path.home() / ".local/bin"]
# rustup's cargo proxies cannot run without its home. Its toolchain, if any, comes first.
if _RUST or not (Path.home() / ".cargo/bin/rustup").exists():
    _USER_BINS.append(Path.home() / ".cargo/bin")
_PATH = os.pathsep.join([
    # SDKMAN's JDK must also precede the macOS javac stub.
    *(str(d) for d in _MANAGED if "sdkman/" in str(d)), _PATH, *map(str, _RUST),
    *(str(d) for d in _MANAGED if "sdkman/" not in str(d)), *(str(d) for d in _USER_BINS if d.is_dir())])


def rattle_binary() -> str:
    """KNURL_RATTLE_BIN, then PATH, then the conventional install. Missing resolves later."""
    legacy = "/opt/rattle/build/rattle"
    if override := os.environ.get("KNURL_RATTLE_BIN"):
        return os.path.abspath(os.path.expanduser(override))
    return (shutil.which("rattle", path=_PATH) or shutil.which("rattle")
            or (legacy if os.path.isfile(legacy) else "rattle"))


def _rattle_root(binary: str) -> Path | None:
    """The Rattle checkout, whose library/ sources every build reads."""
    return next((p for p in Path(binary).resolve().parents if (p / "library").is_dir()), None)


@dataclass(frozen=True)
class Profile:
    bit: str
    check: str
    digest: str
    project: Path


@dataclass(frozen=True)
class Verification:
    ok: bool
    diagnostics: str
    reason: str = "failing_check"
    passed: int | None = None
    total: int | None = None
    command: tuple[str, ...] = ()


def _has_tests(project: Path, lang: str) -> bool:
    for _, dirs, files in os.walk(project):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in {
            "node_modules", "venv", "__pycache__", "target", "dist", "build"}]
        if lang == "py" and any(f.endswith("_test.py") or
                                (f.startswith("test_") and f.endswith(".py")) for f in files):
            return True
        if lang == "go" and any(f.endswith("_test.go") for f in files):
            return True
    return False


def resolve_profile(root: Path, path: str, role: str | None = None) -> Profile:
    """Resolve the nearest matching project. Roles retain the source language check."""
    source = Path(path)
    lang = EXTENSIONS.get(source.suffix.lower()[1:])
    if not lang or (role is not None and role not in _ROLES):
        raise ValueError("unsupported")
    if source.is_absolute() or ".." in source.parts or any(
            (root / p).is_symlink() for p in (source, *source.parents)):
        raise ValueError("unsafe")
    markers = {}
    for directory in source.parents:
        for name, pack in _MARKERS.items():
            marker = root / directory / name
            if pack != lang or (lang == "sql" and marker == root / source):
                continue
            if marker.is_symlink():
                raise ValueError("unsafe")
            if marker.is_file():
                markers[name] = hashlib.sha256(marker.read_bytes()).hexdigest()
        if markers:
            break
    if len(markers.keys() & {"pom.xml", "build.gradle", "build.gradle.kts"}) > 1:
        raise ValueError("unsupported")
    project = root / directory
    check = {
        "py": "py_compile", "go": "go_package" if markers else "go_build", "cpp": "cpp_syntax",
        "rust": "rust_check" if markers else "rust_metadata",
        "ts": "ts_project" if "tsconfig.json" in markers else "ts_noemit",
        "jvm": "kotlin_compile" if source.suffix.lower() == ".kt" else "java_compile",
        "zig": "zig_ast", "sql": "sql_schema" if markers else "sql_explain", "rattle": "rattle_build",
    }[lang]
    if lang in {"py", "go"} and _has_tests(project, lang):
        check = lang + "_unit"
    if lang == "rust" and markers and (project / "tests").is_dir():
        check = "rust_unit"
    key = json.dumps([role or lang, check, str(directory), markers], sort_keys=True)
    return Profile(role or lang, check, hashlib.sha256(key.encode()).hexdigest(), directory)


def _java_sourcepath(root: Path, path: str) -> tuple[str, ...]:
    """Find the source root when the file's directories match its package declaration."""
    try:
        text = (root / path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ()
    text = re.sub(r"/\*.*?\*/|//[^\n]*", " ", text, flags=re.S)
    match = re.match(r"\ufeff?\s*package\s+([\w$]+(?:\s*\.\s*[\w$]+)*)\s*;", text)
    if not match:
        return ()
    package = tuple(re.split(r"\s*\.\s*", match[1]))
    parts = Path(path).parent.parts
    if parts[-len(package):] != package:
        return ()
    source = root.joinpath(*parts[:-len(package)])
    # javac would split a directory containing the path separator into two entries.
    if not source.resolve().is_relative_to(root.resolve()) or os.pathsep in str(source):
        return ()
    return ("-sourcepath", str(source))


@lru_cache(maxsize=8)
def _probe_error_cap(compiler: str, path: str) -> tuple[str, ...]:
    # Exceptions are not cached, so a failed probe is retried by the next check.
    version = subprocess.run([compiler, "--version"], env=dict(PATH=path, LANG="C"), timeout=5,
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, check=True).stdout.decode(errors="replace")
    if re.search(r"\bclang version\b", version):
        return ("-ferror-limit=5",)
    if "Free Software Foundation" in version:
        return ("-fmax-errors=5",)
    return ()


def _cpp_error_cap() -> tuple[str, ...]:
    """Spell the error cap for the installed c++. Omit it if the compiler is unknown."""
    compiler = shutil.which("c++", path=_PATH)
    if not compiler:
        return ()
    try:
        return _probe_error_cap(compiler, _PATH)
    except (OSError, subprocess.SubprocessError):
        return ()


def _cpp_flags(root: Path, path: str, project: Path) -> tuple[str, ...]:
    flags = list(_cpp_error_cap())
    include, parent = root / project / "include", (root / path).parent

    def contained(directory: Path) -> bool:
        return directory.resolve().is_relative_to(root.resolve())

    if include.is_dir() and contained(include):
        flags += ["-I", str(include)]
    if parent not in (root / project, include) and contained(parent):
        flags += ["-I", str(parent)]
    return tuple(flags)


def _python_prefix(executable: Path) -> Path | None:
    """Installation behind a venv's interpreter, if that really is a Python installation."""
    real = executable.resolve()
    if not re.fullmatch(r"python[\d.]*t?", real.name, re.I) or not os.access(real, os.X_OK):
        return None
    # The sandbox may read this directory, so a planted link must not choose an arbitrary one.
    # Framework builds on macOS keep the binary several levels below the prefix.
    return next((p for p in real.parents if any(p.glob("lib/python3*/os.py"))), None)


def project_python(source: Path, project: Path) -> str:
    """The project's own venv interpreter if it is contained and has pytest, else ours."""
    source = source.resolve()
    for base in dict.fromkeys((source / project, source)):
        for name in (".venv", "venv"):
            venv = base / name
            python = venv / "bin/python"
            if (venv.resolve() == venv and python.parent.resolve() == python.parent
                    and python.is_file() and _python_prefix(python)
                    and any(venv.glob("lib/python3*/site-packages/pytest/__init__.py"))):
                return str(python)
    return sys.executable


def _tool_reads(tool: str) -> list[str]:
    """Directories a user-installed tool needs. Never a shared home such as ~/.cargo."""
    exe = shutil.which(tool, path=_PATH)
    if not exe:
        return []
    shared = {Path.home(), Path.home() / ".local", Path.home() / ".cargo"}
    reads = []
    for directory in dict.fromkeys((Path(exe).parent, Path(exe).resolve().parent)):
        if directory.is_relative_to(Path.home()):
            root = _install_root(directory)
            reads.append(str(directory if root in shared else root))
    return reads


def _command(profile: Profile, path: str, tmp: Path, root: Path,
             python: str | None = None) -> tuple[str, ...]:
    # Prefix even simple names to avoid compilers interpreting filenames as flags.
    src = "./" + Path(path).relative_to(profile.project).as_posix()
    out = str(tmp / "out")
    if profile.check == "rattle_build":
        from verifier.rattle_sandbox import _build
        args = _build(tmp)
        return (rattle_binary(), *args[:-1], f"candidate={root / path},core,std")
    if profile.check.startswith("sql_"):
        setup = "db.executescript(open('schema.sql').read()); " if profile.check == "sql_schema" else ""
        return (sys.executable, "-I", "-S", "-c",
                "import sqlite3,sys; db=sqlite3.connect(':memory:'); " + setup +
                "db.execute('EXPLAIN '+open(sys.argv[1]).read())", src)
    return {
        "py_unit": (python or sys.executable, "-I", "-B", "-m", "pytest", "-p", "no:cacheprovider",
                    "--override-ini=pythonpath=.", "--import-mode=prepend",
                    "--junitxml", str(tmp / "results.xml"), "-q", "."),
        "go_unit": ("go", "test", "-json", "-count=1", "-timeout", "20s", "./..."),
        "go_package": ("go", "build", "-o", os.devnull, "./..."),
        "go_build": ("go", "build", "-o", out, src),
        "cpp_syntax": ("c++", "-std=c++20", "-x", "c++", "-fsyntax-only",
                       *_cpp_flags(root, path, profile.project), src),
        "rust_check": ("cargo", "check", "--offline", "--locked"),
        "rust_unit": ("cargo", "test", "--offline", "--locked"),
        "rust_metadata": ("rustc", "--edition=2021", "--crate-type=lib", "--emit=metadata",
                          "-o", out, src),
        "ts_project": ("tsc", "--noEmit", "--project", "tsconfig.json"),
        "ts_noemit": ("tsc", "--noEmit", "--allowJs", "--checkJs", src),
        "java_compile": ("javac", "-proc:none", "-implicit:none", "-Xmaxerrs", "5",
                         "-d", str(tmp), *_java_sourcepath(root, path), src),
        "kotlin_compile": ("kotlinc", src, "-d", out),
        "zig_ast": ("zig", "ast-check", src),
    }[profile.check]


def _sandbox(root: Path, tmp: Path, cmd: tuple[str, ...], cache: Path) -> list[str]:
    # No preexec_fn in the threaded server. The script is constant, argv stays data.
    limits = 'ulimit -t 30 && ulimit -f 131072 && ulimit -n 256 && exec "$@"'
    child = ["/bin/sh", "-c", limits, "knurl", *cmd]
    py_roots = [str(Path(sys.executable).resolve().parent.parent)]
    if os.path.islink(sys.executable):
        link_target = Path(os.path.normpath(os.path.join(os.path.dirname(sys.executable), os.readlink(sys.executable))))
        py_roots.append(str(link_target.parent.parent))
    reads = ["/usr", "/bin", "/lib", "/lib64", "/etc/alternatives", "/opt/homebrew/bin",
             "/opt/homebrew/opt", "/opt/homebrew/Cellar", sys.base_prefix, sys.prefix,
             *py_roots, str(root)]
    writable = list(dict.fromkeys((str(tmp), str(cache))))
    # Bind both a version manager's active link and the installation behind it.
    reads.extend(str(_install_root(p)) for d in _MANAGED for p in (d, d.resolve()))
    if cmd[0] == rattle_binary():
        reads.append(str(_rattle_root(cmd[0])))
    elif os.sep not in cmd[0]:
        reads.extend(_tool_reads(cmd[0]))
    elif cmd[0] != sys.executable and (prefix := _python_prefix(Path(cmd[0]))):
        link = Path(cmd[0])
        reads.extend((str(link.parent.parent), str(prefix)))
        # bwrap also needs each aliased path along the link chain.
        for _ in range(8):
            if not link.is_symlink():
                break
            link = Path(os.path.normpath(link.parent / os.readlink(link)))
            if link.parent.parent.resolve() == prefix:
                reads.append(str(link.parent.parent))
    if sys.platform == "darwin":
        reads.extend(["/System", "/Library", "/private/etc", "/private/var/db",
                      "/Applications/Xcode.app", "/dev/null", "/dev/random", "/dev/urandom"])

        def subpaths(paths):
            # Seatbelt matches canonical names, including /private/var for /var.
            resolved = {Path(p).resolve() for p in paths}
            if resolved.intersection({Path("/"), Path("/Users"), Path.home().resolve()}):
                raise OSError("Unsafe sandbox path")
            return " ".join(f"(subpath {json.dumps(str(p))})" for p in sorted(resolved))

        policy = f"""(version 1)(deny default)
            (allow process* sysctl-read file-read-metadata mach-lookup ipc-posix-shm-read-data)
            (allow file-read* file-map-executable (literal "/") {subpaths(reads)})
            (allow file-read* file-write* file-map-executable {subpaths(writable)})
            (allow file-write* (literal "/dev/null"))
            (deny network*)"""
        return ["/usr/bin/sandbox-exec", "-p", policy, *child]
    if sys.platform == "linux" and shutil.which("bwrap", path=_PATH):
        args = ["bwrap", "--unshare-all", "--die-with-parent",
                "--proc", "/proc", "--dev", "/dev"]
        for path in dict.fromkeys(reads):
            if Path(path).exists():
                args.extend(["--ro-bind", path, path])
        for path in writable:
            args.extend(["--bind", path, path])
        return [*args, "--", *child]
    raise OSError("No local verifier sandbox")


def _test_count(check: str, tmp: Path, log: str) -> int | None:
    """Reject empty or skipped required suites even when the runner exits zero."""
    if check == "py_unit":
        from xml.etree import ElementTree
        try:
            fd = os.open(tmp / "results.xml", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as stream:
                cases = ElementTree.parse(stream).findall(".//testcase")
        except (OSError, ElementTree.ParseError):
            return 0
        return len(cases) if all(case.find(tag) is None for case in cases
                                 for tag in ("failure", "error", "skipped")) else 0
    if check == "rust_unit":
        if re.search(r"\b[1-9]\d* (?:ignored|filtered out)", log):
            return 0
        return sum(map(int, re.findall(r"^test result: ok\. (\d+) passed", log, re.M)))
    if check == "go_unit":
        count = 0
        for line in log.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and event.get("Test"):
                if event.get("Action") == "skip":
                    return 0
                count += event.get("Action") == "pass"
        return count
    return None


_NO_JAVA = re.compile(
    r"^(?:The operation couldn.t be completed\. )?"
    r"(?:Unable to locate a Java Runtime|No Java runtime present)", re.M)
# An unmatched version requirement is not a miss, even with Cargo's generic offline note.
# Neither is a package missing from a path or Git source, which Cargo has already read.
_CARGO_MISS = re.compile(
    r"no matching package named .* found\s+location searched: (?!/|Git )|"
    r"you are in the offline mode|--offline was specified")
# Package loading errors end an import chain or stand alone, without a file position.
_GO_DIAGNOSTIC = re.compile(
    r"go: |.*\.go:\d+(?::\d+)?: |\t\S+@\S+: |\s+imports .+: |package \S+: |"
    r"found packages |.*(?:import cycle not allowed|function main is undeclared)")
_GO_MISS = re.compile(
    r"module lookup disabled by GOPROXY=off|"
    r"cannot find module providing package .*GOPROXY=off|lookup \S+.*: no such host")


_PY_MISS = re.compile(r"^(?:E\s+)?(?:ModuleNotFoundError|ImportError): No module named '?([\w.]+)", re.M)
_PY_ERROR = re.compile(r"^E\s+(?:assert\b|Failed:|[\w.]+(?:Error|Exception|Exit|Interrupt|Warning)\b).*", re.M)
_TS_ERROR = re.compile(r"error TS(\d+): (.*)")
# Missing packages, type definitions, Node globals and the JSX runtime.
_TS_MISS = {"2307", "2580", "2581", "2582", "2591", "2592", "2593", "2688", "2875", "7016"}
# Untyped values, namespaces and JSX elements that only follow from a missing package.
_TS_CASCADE = {"2503", "7006", "7026", "7031"}


def _py_dependency_miss(log: str, project: Path) -> bool:
    missing = _PY_MISS.findall(log)
    if not missing or any(not _PY_MISS.match(e) for e in _PY_ERROR.findall(log)):
        return False
    # A missing submodule of a package that is in the project is the project's own mistake.
    return not any("." in name and (base / name.partition(".")[0]).is_dir()
                   for name in missing for base in (project, project / "src"))


def _ts_dependency_miss(log: str) -> bool:
    errors = _TS_ERROR.findall(log)
    if not errors:
        return "Cannot find module" in log

    def missing(code, text):
        module = re.search(r"(?:module|file for(?: module)?) '([^']+)'", text)
        # Relative paths and the common @/ and ~/ aliases name the project's own files.
        return code in _TS_MISS and not (module and re.match(r"\.|/|@/|~|#", module[1]))

    return (any(missing(*e) for e in errors)
            and all(missing(*e) or e[0] in _TS_CASCADE for e in errors))


def _jvm_dependency_miss(log: str, source: str) -> bool:
    own = re.search(r"^\s*package\s+([\w.]+)", source, re.M)
    own = own[1].split(".")[:2] if own else None

    def external(name):
        parts = name.split(".")
        return parts[0] not in {"java", "kotlin"} and (own is None or parts[:len(own)] != own)

    lines = log.splitlines()
    errors = [(line, lines[i + 1:i + 5]) for i, line in enumerate(lines) if re.search(r"\berror: ", line)]
    names, found = set(), False
    for line, context in errors:
        statement = re.match(r"\s*import\s+(?:static\s+)?([\w.]+?)(\.\*)?\s*(?:as\s+\w+\s*)?;?\s*$",
                             context[0] if context else "")
        package = re.search(r"error: package ([\w.]+) does not exist", line)
        if package or (statement and "unresolved reference" in line.lower()):
            if not external(package[1] if package else statement[1]):
                return False
            found = True
            if statement:
                names.add("*" if statement[2] else statement[1].rpartition(".")[2])
    if not found:
        return False
    for line, context in errors:
        symbol = next((m[1] for c in context if (m := re.search(r"symbol:\s+\w+ (\w+)", c))), None)
        reference = re.search(r"unresolved reference:? '?(\w+)", line, re.I)
        symbol = symbol or (reference and reference[1])
        if not (re.search(r"error: package [\w.]+ does not exist|static import only from", line)
                or (reference and context and context[0].lstrip().startswith("import "))
                or (symbol and names & {symbol, "*"})):
            return False
    return True


def _environment_failure(check: str, log: str, root: Path = Path("."), path: str = "",
                         project: Path = Path(".")) -> bool:
    """Whether a check failed only because this machine lacks a JDK or an installed dependency.

    Any diagnostic about the project's own code makes it an ordinary failing check.
    """
    if check == "py_unit":
        return "No module named pytest" in log or _py_dependency_miss(log, root / project)
    if check in {"java_compile", "kotlin_compile"}:
        if "error:" not in log:
            return bool(_NO_JAVA.search(log))
        source = (root / path).read_text(encoding="utf-8", errors="replace") if path else ""
        return _jvm_dependency_miss(log, source)
    if check.startswith("ts_"):
        return _ts_dependency_miss(log)
    if check in {"rust_check", "rust_unit"}:
        # Resolution precedes compilation, so later matches come from project output.
        return bool(re.search(r"^error: ", log, re.M) and "offline" in log
                    and _CARGO_MISS.search(log)
                    and not re.search(r"^\s*(?:Checking|Compiling) |^error\[E\d+\]", log, re.M))
    if check.startswith("go_"):
        lines = []
        for line in log.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                event = None
            if not isinstance(event, dict):
                lines.append(line)
            elif not event.get("Test"):
                lines.extend(str(event.get("Output", "")).splitlines())
            elif event.get("Action") == "fail":
                return False
        # Skip progress and dependency-chain headers. All other diagnostics must be cache misses.
        errors = [line for line in lines if _GO_DIAGNOSTIC.match(line)
                  and not line.startswith("go: downloading ")
                  and not line.endswith(" requires")]
        return bool(errors) and all(_GO_MISS.search(line) for line in errors)
    return False


def verify(root: Path, path: str, profile: Profile, timeout: float = 30,
           *, cache: Path | None = None, source: Path | None = None) -> Verification:
    """Run a pinned check in a disposable workspace. Diagnostics are local-only.

    source is the real project, whose virtual environment the snapshot leaves out.
    """
    root = root.resolve()
    if timeout <= 0:
        return Verification(False, "", "timeout")
    if profile.check.startswith("py_"):
        try:
            compile((root / path).read_bytes(), path, "exec", dont_inherit=True)
        except (SyntaxError, ValueError) as exc:
            return Verification(False, str(exc), command=("compile", path))
        if profile.check == "py_compile":
            return Verification(True, "", "ok", command=("compile", path))
    with tempfile.TemporaryDirectory(prefix="knurl-check-") as temp:
        tmp = Path(temp).resolve()
        python = project_python(source or root, profile.project) if profile.check == "py_unit" else None
        cmd = _command(profile, path, tmp, root, python)
        # One disposable cache per request, shared only by its verification attempts.
        cache = cache.resolve() if cache and profile.check.startswith(("go_", "rust_", "ts_")) else tmp
        if profile.check == "ts_project":
            cmd += ("--incremental", "--tsBuildInfoFile", str(cache / "build.tsbuildinfo"))
        env = dict(PATH=_PATH, HOME=str(tmp), TMPDIR=str(tmp), LANG="C",
                   PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", GOPROXY="off", GOTOOLCHAIN="local",
                   GOCACHE=str(cache / "go"), CARGO_TARGET_DIR=str(cache / "target"),
                   CARGO_PROFILE_DEV_DEBUG="0", CARGO_PROFILE_TEST_DEBUG="0")
        if not shutil.which(cmd[0], path=_PATH):
            return Verification(False, "Missing verifier", "unavailable", command=cmd)
        cwd = root / profile.project
        if profile.check == "rattle_build":
            cwd = _rattle_root(cmd[0])
            if cwd is None:
                return Verification(False, "Rattle library/ not found", "unavailable", command=cmd)
        try:
            with tempfile.TemporaryFile() as output:
                proc = subprocess.Popen(_sandbox(root, tmp, cmd, cache), cwd=cwd, env=env,
                                        stdin=subprocess.DEVNULL, stdout=output,
                                        stderr=subprocess.STDOUT, start_new_session=True)
                timed_out = False
                try:
                    proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                finally:
                    # Clean up surviving compiler workers on success and timeout.
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
                output.seek(0)
                log = output.read().decode(errors="replace")
        except OSError as exc:
            return Verification(False, str(exc), "unavailable", command=cmd)
        if timed_out:
            return Verification(False, log, "timeout", command=cmd)
        if proc.returncode:
            unavailable = (log.startswith(("sandbox-exec:", "bwrap:"))
                           or _environment_failure(profile.check, log, root, path, profile.project))
            reason = "unavailable" if unavailable else "failing_check"
            return Verification(False, log, reason, command=cmd)
        count = _test_count(profile.check, tmp, log)
        if count == 0:
            return Verification(False, log, "unavailable", command=cmd)
        return Verification(True, log, "ok", count, count, cmd)


@dataclass(frozen=True)
class BitGenerationPolicy:
    max_tokens: int
    turn1_temperature: float = 0.0
    turn2_temperature: float = 0.2
    max_actions: int = 2
    stock_fallback_classes: tuple[str, ...] = ("unconstrained_synthesis", "reasoning_heavy")
    verification_strength: str = "executable"
    reasoning_enabled: bool = False
    reasoning_budget: int = 0


_LIMITS = dict(rust=3072, go=3072, cpp=3072, jvm=3072, ts=2048, py=2048,
               zig=2048, rattle=2048, diff=2048, testgen=1536, sql=1024,
               reviewer=768, agent=512, hermes=1024, openclaw=1024, planner=512,
               base=2048)

# Verified Phase 1/2/3a per-Bit reasoning defaults (0 = --reasoning off).
_DEFAULT_REASONING_BUDGET = dict(
    diff=128, sql=256, testgen=128, base=0,
    rust=0, go=0, cpp=0, jvm=0, ts=0, py=0, zig=0, rattle=0,
    reviewer=0, agent=0, hermes=0, openclaw=0, planner=0,
)
_DEFAULT_REASONING_BUDGET_26B = {
    **_DEFAULT_REASONING_BUDGET,
    "diff": 0,
    "sql": 0,
    "testgen": 0,
    "py": 0,
}
_PROFILE_REASONING_OVERRIDES = {
    ("diff", "deep"): 256,
    ("diff", "fast"): 0,
    ("sql", "fast"): 0,
    ("testgen", "fast"): 0,
    ("py", "algorithmic"): 256,
    ("py", "deep"): 256,
    ("go", "multifile"): 128,
    ("go", "deep"): 128,
    ("rust", "multifile"): 128,
    ("rust", "deep"): 128,
}
_PROFILE_REASONING_OVERRIDES_26B = {
    **_PROFILE_REASONING_OVERRIDES,
    ("go", "multifile"): 0,
    ("rust", "multifile"): 0,
}
# Hard-capped Knurl Pro 27B budgets prevent unbounded <think> truncation (75-88s).
_DEFAULT_REASONING_BUDGET_27B = {
    **_DEFAULT_REASONING_BUDGET,
    "sql": 128,
    "diff": 128,
    "py": 128,
    "hermes": 64,
    "testgen": 0,
}
_PROFILE_REASONING_OVERRIDES_27B = {
    **_PROFILE_REASONING_OVERRIDES,
    ("py", "algorithmic"): 512,
    ("py", "deep"): 512,
    ("sql", "deep"): 256,
    ("diff", "deep"): 256,
}


def generation_policy(bit, *, full_file_chars=0, check=None, mode="default", base_size="9b"):
    limit = _LIMITS[bit]
    if bit not in _ROLES and bit != "planner" and full_file_chars > limit * 3.5:
        limit = 4096
    executable = check.endswith("_unit") if check else bit not in {"cpp", "zig", "sql"}
    sz = str(base_size).lower()
    is_27b = sz.startswith("27")
    is_26b = sz.startswith("26")
    overrides = (_PROFILE_REASONING_OVERRIDES_27B if is_27b else
                 _PROFILE_REASONING_OVERRIDES_26B if is_26b else _PROFILE_REASONING_OVERRIDES)
    defaults = (_DEFAULT_REASONING_BUDGET_27B if is_27b else
                _DEFAULT_REASONING_BUDGET_26B if is_26b else _DEFAULT_REASONING_BUDGET)
    budget = overrides.get((bit, mode), defaults.get(bit, 0))
    return BitGenerationPolicy(limit, turn2_temperature=0.0 if bit in {"reviewer", "sql"} else 0.2,
                               max_actions=8 if bit in {"agent", "hermes", "openclaw"} else 2,
                               verification_strength="executable" if executable else "syntax_only",
                               reasoning_enabled=budget > 0,
                               reasoning_budget=budget)


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _clip_val(val: object, max_chars: int = 48) -> str:
    s = repr(val)
    return s if len(s) <= max_chars else s[: max_chars - 3] + "..."


_SECRET_COLUMN = re.compile(r"password|passwd|secret|token|api_key|apikey|private_key|ssn|hash", re.I)
_SQLITE_TABLES = (
    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' "
    "AND (sql IS NULL OR sql NOT LIKE 'CREATE VIRTUAL%')"
)


# Virtual tables can also store their values in ordinary-looking shadow tables.
if sqlite3.sqlite_version_info >= (3, 37, 0):
    _SQLITE_TABLES += " AND name NOT IN (SELECT name FROM pragma_table_list WHERE type='shadow')"


def _sqlite_reader(p: Path) -> sqlite3.Connection:
    # Read the checkpointed snapshot without creating WAL or shared-memory sidecars.
    uri = f"file:{quote(str(p))}?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True, timeout=0.5)
    try:
        deadline = time.monotonic() + 0.5
        conn.set_progress_handler(lambda: time.monotonic() >= deadline, 1000)
        conn.execute("PRAGMA trusted_schema=OFF")
        return conn
    except Exception:
        conn.close()
        raise


def inspect_sqlite_context(
    db_path: Path | str,
    *,
    max_sample_rows: int = 3,
    max_enum_values: int = 12,
    max_tables: int = 24,
) -> str:
    """0ms read-only SQLite schema, FK, and 3-row value/enum grounding for Text-to-SQL."""
    p = Path(db_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"SQLite database not found: {p}")
    conn = _sqlite_reader(p)
    try:
        cur = conn.cursor()
        tables = [r[0] for r in cur.execute(_SQLITE_TABLES + " ORDER BY name LIMIT ?", (max_tables,))]
        blocks: list[str] = []
        for tbl in tables:
            qt = _quote_ident(tbl)
            cols = cur.execute(f"PRAGMA table_info({qt})").fetchall()
            fks = cur.execute(f"PRAGMA foreign_key_list({qt})").fetchall()
            lines = [f"TABLE {qt}:"]
            for _, col_name, col_type, notnull, _, pk in cols:
                qc = _quote_ident(col_name)
                meta = [col_type or "ANY"]
                if pk:
                    meta.append("PK")
                if notnull:
                    meta.append("NOT NULL")
                if _SECRET_COLUMN.search(col_name):
                    lines.append(f"  - {qc} ({', '.join(meta)})")
                    continue
                samples: list[object] = []
                is_enum = False
                try:
                    # Fetch up to max_enum_values + 1 distinct non-null values from a bounded scan.
                    rows = cur.execute(
                        f"SELECT DISTINCT {qc} FROM (SELECT {qc} FROM {qt} WHERE {qc} IS NOT NULL LIMIT 5000) "
                        f"LIMIT {max_enum_values + 1}"
                    ).fetchall()
                    vals = [r[0] for r in rows]
                    if vals and len(vals) <= max_enum_values and all(isinstance(v, str) for v in vals):
                        samples = vals
                        is_enum = True
                    else:
                        samples = vals[:max_sample_rows]
                except sqlite3.Error as exc:
                    if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
                        raise
                    samples = []
                val_note = ""
                if samples:
                    label = "enum" if is_enum else "samples"
                    val_note = f"  -- {label}: [" + ", ".join(_clip_val(v) for v in samples) + "]"
                lines.append(f"  - {qc} ({', '.join(meta)}){val_note}")
            for fk in fks:
                # fk = (id, seq, ref_table, from_col, to_col, ...); to_col is None when referencing parent PK implicitly
                to_part = f".{_quote_ident(fk[4])}" if fk[4] else ""
                lines.append(f"  * FK {_quote_ident(fk[3])} -> {_quote_ident(fk[2])}{to_part}")
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)
    finally:
        conn.close()


def format_sql_repair_diagnostic(error_msg: str, db_path: Path | str) -> str:
    """Enrich SQLite EXPLAIN/execution errors with fuzzy-matched real table/column names."""
    p = Path(db_path).resolve()
    if not p.is_file():
        return error_msg
    conn = _sqlite_reader(p)
    try:
        cur = conn.cursor()
        tables = [r[0] for r in cur.execute(_SQLITE_TABLES)]
        m_tbl = re.search(r"no such table:\s*([^\s,;]+)", error_msg, re.I)
        if m_tbl:
            bad = m_tbl.group(1).strip('"`[]')
            matches = difflib.get_close_matches(bad, tables, n=5, cutoff=0.4)
            if matches:
                return f"{error_msg}\nClosest valid tables: {', '.join(_quote_ident(t) for t in matches)}"
        m_col = re.search(r"no such column:\s*([^\s,;]+)", error_msg, re.I)
        if m_col:
            bad_raw = m_col.group(1).strip('"`[]')
            bad = bad_raw.split(".")[-1]
            col_map: dict[str, list[str]] = {}
            for tbl in tables:
                for _, cname, *_ in cur.execute(f"PRAGMA table_info({_quote_ident(tbl)})").fetchall():
                    col_map.setdefault(cname, []).append(f"{_quote_ident(tbl)}.{_quote_ident(cname)}")
            matches = difflib.get_close_matches(bad, list(col_map.keys()), n=5, cutoff=0.4)
            if matches:
                expanded = [fq for k in matches for fq in col_map[k]][:6]
                return f"{error_msg}\nClosest valid columns: {', '.join(expanded)}"
        return error_msg
    except sqlite3.Error:
        return error_msg
    finally:
        conn.close()


def check_python_ast_guard(original_code: str, candidate_code: str) -> str | None:
    """0ms Python AST pre-commit guard catching syntax errors and dropped public symbols."""
    try:
        cand_tree = ast.parse(candidate_code)
    except SyntaxError as exc:
        return f"SyntaxError at line {exc.lineno}, col {exc.offset}: {exc.msg}"
    try:
        orig_tree = ast.parse(original_code)
    except SyntaxError:
        return None

    def _public_symbols(tree: ast.AST) -> set[str]:
        syms: set[str] = set()
        for node in getattr(tree, "body", ()):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                syms.add(node.name)
            elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                syms.add(node.name)
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and not item.name.startswith("_"):
                        syms.add(f"{node.name}.{item.name}")
        return syms

    dropped = sorted(_public_symbols(orig_tree) - _public_symbols(cand_tree))
    if dropped:
        return f"AST guard: candidate dropped existing public symbol(s): {', '.join(dropped)}"
    return None
