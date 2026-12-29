"""Trusted workspace snapshots, input locks and single-file publication."""
from __future__ import annotations

import hashlib
import os
import re
import secrets
import stat
from contextlib import contextmanager
from pathlib import Path

SKIP = {"__pycache__", "node_modules", "target", "build", "dist", "venv"}
_SOURCE = r"\.(?:py|rs|go|[cm]?[jt]s|[jt]sx|java|kts?|zig|c|cc|cpp|cxx|h|hh|hpp|hxx|sql|rt)$"
# Ordinary modules such as env.py and key.py are source. Other files with those words are not.
PRIVATE = re.compile(
    r"^\.env(?:\.|$)|\.(?:env|pem|key|p12|pfx)$|secret|credential|^id_(?:rsa|ed25519)"
    rf"|^(?!.*{_SOURCE}).*(?:^|[._-])(?:env|pem|key|p12|pfx)(?:[._-]|$)", re.I)
# Tests decide whether a repair is accepted.
TESTS = re.compile(
    r"(?:^|[/._-])(?:__tests__|tests?|testdata|specs?|fixtures?)/|(?:^|/)tests?[_-][^/]*/"
    r"|(?:^|/)(?:tests?[_.-][^/]*|tests?\d*\.[^/]+|conftest\.py)$"
    r"|[_.-](?:tests?|specs?)\.[^/]+$"
    # CamelCase suites: MainTest.java and TestMain.java, but not latest.py or testimonials.py.
    r"|(?-i:(?:^|/)[Tt]ests?[A-Z0-9][^/]*\.[^/]+$|[a-z0-9](?:Tests?|TestCase|Specs?)\.[^/]+$)", re.I)
# Build and CI inputs decide which checks run.
PROTECTED = re.compile(
    TESTS.pattern +
    r"|\.lockb?$|(?:^|/)(?:(?:package|npm-shrinkwrap|package-lock|composer|[jt]sconfig[^/]*)\.json"
    r"|pnpm-(?:lock|workspace)\.ya?ml|(?:cargo|pyproject|rattle)\.toml|go\.(?:mod|sum|work)"
    r"|pom\.xml|[^/]+\.gradle(?:\.kts)?|gradlew(?:\.bat)?|gradle\.properties|gradle/.*"
    r"|(?:setup|tox|pytest)\.(?:cfg|ini)|requirements[^/]*\.(?:txt|in)|schema\.sql"
    r"|setup\.py|(?:noxfile|fabfile)\.py|build\.(?:rs|zig(?:\.zon)?)"
    r"|(?:gnu)?makefile[^/]*|cmakelists\.txt|[^/]+\.cmake|(?:docker|container)file[^/]*"
    r"|docker-compose[^/]*|gemfile|jenkinsfile|\.gitlab-ci\.yml|\.(?:github|circleci)/.*"
    r"|(?:gulp|grunt)file\.[^/]+|(?:webpack|rollup|vite|vitest|jest)\.[^/]+"
    r"|[^/]+\.(?:config|setup)\.[cm]?[jt]sx?)$", re.I)
INLINE = re.compile(r"#\s*\[\s*(?:cfg\s*\([^)]*\btest\b|(?:\w+::)*test\b)|"
                    r"(?m:^\s*(?:test\s+\"|def test_|class Test|@Test\b|(?:it|describe|test)\s*\())")


RECEIPT_FAILURES = (
    "failing_check",
    "unsupported",
    "unsafe",
    "protected_path",
    "inline_tests",
    "wrong_root",
    "sidekick_disabled",
    "stale",
    "timeout",
    "unavailable",
    "exhausted",
)


class Refusal(Exception):
    """Only constant reason codes may cross the receipt boundary."""


def ignored(name):
    return name.startswith(".") or name.lower() in SKIP or PRIVATE.search(name)


def validate(path, edit):
    if (not isinstance(path, str) or not 1 <= len(path) <= 160
            or not re.fullmatch(r"[\w./+@ -]+", path)
            or any(not part or ignored(part) or part.startswith("-") for part in path.split("/"))):
        raise Refusal("unsafe")
    if edit and PROTECTED.search(path):
        raise Refusal("protected_path")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def snapshot(root: Path, dest: Path | None = None):
    """Copy regular inputs once, never dereference links, fingerprint all dependencies.

    Unrelated symlinks are left out. A linked test is refused, since dropping it would
    weaken the check. Callers must reject a target that is itself a link.
    """
    hashes = {}

    def fail(error):
        raise error

    if root.is_symlink() or root.resolve() != root:
        raise Refusal("unsafe")
    for directory, dirs, files, fd in os.fwalk(root, onerror=fail):
        rel = Path(directory).relative_to(root)
        dirs[:] = [name for name in dirs if not ignored(name)]
        if dest:
            (dest / rel).mkdir(exist_ok=True)
        for name in dirs + files:
            if ignored(name):
                continue
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode):
                continue
            if stat.S_ISLNK(info.st_mode):
                if TESTS.search(name) or TESTS.search(name + "/"):
                    raise Refusal("unsafe")
                continue
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise Refusal("unsafe")
            key = str(rel / name)
            with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd), "rb") as src:
                h = hashlib.sha256()
                if dest:
                    with (dest / key).open("xb") as out:
                        while block := src.read(131072):
                            h.update(block)
                            out.write(block)
                    (dest / key).chmod(info.st_mode & 0o777)
                else:
                    h = hashlib.file_digest(src, "sha256")
                hashes[key] = h.hexdigest()
    return hashes


@contextmanager
def parent_fd(root, path):
    flags = os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW
    fd = os.open(root, flags)
    try:
        for part in Path(path).parts[:-1]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def publish(root, path, expected, candidate):
    """Use a pinned directory for both the final byte comparison and rename."""
    name = Path(path).name
    tmp = ".knurl-" + secrets.token_hex(12)
    with parent_fd(root, path) as directory:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
        try:
            with os.fdopen(fd, "wb") as out:
                out.write(candidate)
                out.flush()
                os.fsync(out.fileno())
            with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory), "rb") as src:
                info = os.fstat(src.fileno())
                if info.st_nlink != 1 or src.read() != expected:
                    raise Refusal("stale")
                os.chmod(tmp, info.st_mode & 0o777, dir_fd=directory)
                os.replace(tmp, name, src_dir_fd=directory, dst_dir_fd=directory)
        except BaseException:
            os.unlink(tmp, dir_fd=directory)
            raise
