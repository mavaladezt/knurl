"""Local Forge readiness checks on two disposable copies of the same Git commit."""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

from cli.knurl_profiles import _PATH, _sandbox
from cli.knurl_router import EXTENSIONS
from cli.knurl_workspace import INLINE, PRIVATE

TEST = re.compile(r"(^|/)(__tests__|tests?|specs?)/|(^|/)(test_|conftest\.)|(?:test|spec)s?\.\w+$", re.I)
NETWORK = re.compile(r"\b(?:requests|httpx|axios)\.(?:get|post|request)\(|"
                     r"\b(?:fetch|urlopen|socket\.create_connection|http\.Get)\(|\b(?:curl|wget)\s")
FUNCTION = re.compile(r"(?m)^\s*(?:(?:pub|export|async|public|private|static|inline|const)\s+)*"
                      r"(?:(?:fn|func|fun|function)\s+|\w+[<>\w:*&]*\s+\w+\s*\(|\w+\s*=.*=>)")
LOCKS = {"Dockerfile", "Containerfile", "Cargo.lock", "package-lock.json", "yarn.lock",
         "pnpm-lock.yaml", "bun.lockb", "uv.lock", "poetry.lock", "go.sum", "Pipfile.lock",
         "gradle.lockfile", "Gemfile.lock", "composer.lock", "bun.lock"}


def _kind(name):
    if Path(name).suffix.lower()[1:] in EXTENSIONS:
        return "test" if TEST.search(name) else "source"


def _targets(path, source):
    if path.suffix == ".py":
        try:
            return sum(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                       for node in ast.walk(ast.parse(source)))
        except (SyntaxError, RecursionError):
            return 0
    return len(FUNCTION.findall(source))


def _git(root, *args, stdout=subprocess.PIPE):
    return subprocess.run(["git", *args], cwd=root, check=True, timeout=10, stdout=stdout,
                          stderr=subprocess.PIPE, env={"PATH": _PATH, "GIT_NO_LAZY_FETCH": "1"}).stdout


def _history(root, revision):
    log = _git(root, "log", "-1000", "--format=%x00%H", "--name-only", "-z", revision)
    qualifying = 0
    for commit in os.fsdecode(log).split("\0\0"):
        kinds = {_kind(name.lstrip("\n")) for name in commit.strip("\0").split("\0")[1:]}
        qualifying += {"test", "source"} <= kinds
    return qualifying


def _export(root, revision, dest):
    with tempfile.TemporaryFile() as archive:
        _git(root, "archive", "--format=tar", revision, stdout=archive)
        archive.seek(0)
        with tarfile.open(fileobj=archive) as files:
            for item in files:
                if item.isdir():
                    continue
                if not item.isfile() or Path(item.name).is_absolute() or ".." in Path(item.name).parts:
                    raise ValueError("Use a clean Git tree with regular files only.")
                out = dest / item.name
                out.parent.mkdir(parents=True, exist_ok=True)
                with files.extractfile(item) as src, out.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                out.chmod(item.mode & 0o755)


def _run(snapshot, command, timeout):
    with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryFile() as output:
        # The writable sandbox subtree must never contain the staged checkout.
        base = Path(directory).resolve()
        tmp = base / "tmp"
        tmp.mkdir()
        work = shutil.copytree(snapshot, base / "repo")
        env = dict(PATH=_PATH + os.pathsep + str(Path(sys.executable).parent), HOME=str(tmp),
                   TMPDIR=str(tmp), LANG="C", GOPROXY="off", CARGO_NET_OFFLINE="true",
                   PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
        argv = _sandbox(work, tmp, ("/bin/sh", "-c", command), tmp)
        start = time.monotonic()
        proc = subprocess.Popen(argv, cwd=work, env=env, stdin=subprocess.DEVNULL,
                                stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            proc.wait(timeout=timeout)
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        elapsed = time.monotonic() - start
        output.seek(0)
        log = output.read().decode(errors="replace").replace(str(base), "<tmp>")
        # Ignore common runner timings when comparing the two test reports.
        return proc.returncode, elapsed, re.sub(r"\b\d+(?:\.\d+)?\s*(?:ms|s|seconds?)\b", "<time>", log)


def _speed(snapshot, command, deadline):
    targeted = "Pass a targeted unit test command like pytest -q tests/unit to stay under 15s."
    runs = []
    try:
        for _ in range(2):
            runs.append(_run(snapshot, command, max(0, deadline - time.monotonic())))
    except subprocess.TimeoutExpired:
        return {"status": "FAIL", "hint": "Exceeded the 60s preflight budget. " + targeted}
    except OSError:
        return {"status": "FAIL", "hint": "Install and enable sandbox-exec or bwrap."}
    result = {"seconds": [round(t, 3) for _, t, _ in runs], "exit_codes": [r[0] for r in runs]}
    slowest = max(t for _, t, _ in runs)
    if any(log.startswith(("sandbox-exec:", "bwrap:")) for _, _, log in runs):
        result.update(status="FAIL", hint="Enable sandbox-exec or bwrap for this process.")
    elif runs[0][::2] != runs[1][::2]:
        result.update(status="FAIL", hint="Stabilize flaky results. Pin random seeds and fixture order.")
    elif runs[0][0]:
        result.update(status="FAIL", hint="Fix the failing command on clean HEAD with offline dependencies.")
    elif slowest > 15:
        result.update(status="FAIL" if slowest > 60 else "WARN", hint=targeted)
    else:
        result.update(status="PASS")
    return result


def check(root, command):
    deadline = time.monotonic() + 60
    if not root.is_dir() or _git(root, "rev-parse", "--show-prefix").strip():
        raise ValueError("Select a Git repository root with --root.")
    revision = _git(root, "rev-parse", "--verify", "HEAD").decode().strip()
    names = os.fsdecode(_git(root, "ls-tree", "-rz", "--name-only", revision)).split("\0")
    indexed = os.fsdecode(_git(root, "ls-files", "-z")).split("\0")
    secrets = any(PRIVATE.search(part) and part.lower() not in {".env.example", ".env.sample"}
                  for name in names + indexed for part in Path(name).parts)
    commits = _history(root, revision)
    tests = sources = inline = targets = fit = 0
    network = False
    with tempfile.TemporaryDirectory() as directory:
        snapshot = Path(directory)
        _export(root, revision, snapshot)
        for name in names:
            kind = _kind(name)
            path = snapshot / name
            if not kind or not path.is_file():
                continue
            source = path.read_text(errors="replace")
            if kind == "test":
                tests += 1
                network |= bool(NETWORK.search(source))
            else:
                sources += 1
                inline += bool(INLINE.search(source))
                targets += _targets(path, source)
                fit += len(source.encode()) <= 4096 * 3
        speed = ({"status": "SKIPPED", "hint": "Remove tracked secrets before running tests."}
                 if secrets else _speed(snapshot, command, deadline))

    hints = []
    if secrets:
        hints.append("Untrack .env and private keys, rotate exposed secrets and update .gitignore.")
    if not any(Path(name).name in LOCKS for name in names):
        hints.append("Commit a dependency lockfile or pinned Dockerfile.")
    if network:
        hints.append("Replace network calls in tests with offline fixtures.")
    gates = {
        "speed": speed,
        "isolation": {"tests": tests, "sources": sources, "inline_tests": inline, "status": "PASS"},
        "signal": {"qualifying_commits": commits, "estimated_targets": targets, "status": "PASS"},
        "context": {"fit_percent": round(100 * fit / max(sources, 1), 2), "status": "PASS"},
        "hygiene": {"tracked_secrets": secrets, "network_indicators": network,
                    "status": "FAIL" if secrets else "WARN" if hints else "PASS"},
    }
    if hints:
        gates["hygiene"]["hint"] = " ".join(hints)
    if not tests or not sources or inline:
        gates["isolation"].update(status="WARN", hint="Separate production code and tests into src/ and tests/.")
    if commits < 50 or targets < 150:
        gates["signal"].update(status="WARN", hint="Include at least 50 source+test commits and 150 functions.")
    if not sources or fit < .95 * sources:
        gates["context"].update(status="WARN", hint="Split large source files so 95% fit 4096 tokens (~12 KiB).")
    statuses = {gate["status"] for gate in gates.values()}
    status = "NOT_SUITABLE" if "FAIL" in statuses else "NEEDS_PREP" if "WARN" in statuses else "READY"
    return {"status": status, "revision": revision, "gates": gates,
            "hints": [gate["hint"] for gate in gates.values() if "hint" in gate]}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="knurl forge")
    parser.add_argument("action", choices=["check"])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--cmd", required=True, help="Trusted shell command to run twice on clean HEAD")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if not args.cmd.strip():
        parser.error("--cmd must be nonempty")
    try:
        result = check(args.root.resolve(), args.cmd)
    except (OSError, ValueError, subprocess.SubprocessError, tarfile.TarError) as exc:
        hint = str(exc) if isinstance(exc, ValueError) else "Select a readable Git repository with committed HEAD."
        result = {"status": "NOT_SUITABLE", "hints": [hint]}
    if args.json:
        print(json.dumps(result))
    else:
        print(result["status"])
        for name, gate in result.get("gates", {}).items():
            print(name, gate["status"])
        for hint in result["hints"]:
            print("-", hint)
    return 0 if result["status"] == "READY" else 1
