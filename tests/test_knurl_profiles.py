"""Check real routing and pinned verifier behavior without requiring a GPU."""
import json
import re
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest

from cli import knurl_profiles as profiles


@pytest.mark.parametrize("path, marker, bit, check", [
    ("src/lib.rs", "Cargo.toml", "rust", "rust_check"),
    ("a.tsx", "tsconfig.json", "ts", "ts_project"),
    ("a.py", "pyproject.toml", "py", "py_compile"),
    ("a.go", "go.mod", "go", "go_package"),
    ("a.hpp", "CMakeLists.txt", "cpp", "cpp_syntax"),
    ("Main.kt", "build.gradle", "jvm", "kotlin_compile"),
    ("Main.java", "pom.xml", "jvm", "java_compile"),
    ("a.zig", "build.zig", "zig", "zig_ast"),
    ("a.sql", "schema.sql", "sql", "sql_schema"),
    ("a.rt", "Rattle.toml", "rattle", "rattle_build"),
])
def test_nearest_project(tmp_path, path, marker, bit, check):
    relative = "nested/" + path
    source = tmp_path / relative
    source.parent.mkdir(parents=True, exist_ok=True)
    source.touch()
    (tmp_path / marker).touch()
    config = tmp_path / "nested" / marker
    config.touch()
    p = profiles.resolve_profile(tmp_path, relative)
    assert (p.project, p.bit, p.check) == (Path("nested"), bit, check)
    if bit != "py":
        assert profiles._command(p, relative, tmp_path, tmp_path)
    config.write_text("changed")
    assert profiles.resolve_profile(tmp_path, relative).digest != p.digest


@pytest.mark.parametrize("role", ["diff", "testgen", "reviewer", "agent"])
def test_role_preserves_check(tmp_path, role):
    source = tmp_path / "a.py"
    source.write_text("def broken(")
    p = profiles.resolve_profile(tmp_path, "a.py", role)
    assert p.bit == role and p.check == "py_compile"
    assert not profiles.verify(tmp_path, "a.py", p).ok
    source.write_text("raise RuntimeError()")
    assert profiles.verify(tmp_path, "a.py", p).ok


def test_refuse_ambiguous_unknown_or_unsafe(tmp_path):
    (tmp_path / "pom.xml").touch()
    (tmp_path / "build.gradle").touch()
    (tmp_path / "link.py").symlink_to(tmp_path / "a.py")
    for path in ("Main.java", "x.xyz", "../a.py", "/a.py", "link.py"):
        with pytest.raises(ValueError):
            profiles.resolve_profile(tmp_path, path)
    with pytest.raises(ValueError):
        profiles.resolve_profile(tmp_path, "a.py", "planner")


def test_real_sandbox_or_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("FIXTURE_CREDENTIAL", "private-marker")
    (tmp_path / "a.py").write_text("value = 1")
    (tmp_path / "test_a.py").write_text("""
import errno, os, socket, sys, pytest
from pathlib import Path
from a import value

def test_confinement():
    assert value == 1
    assert 'FIXTURE_CREDENTIAL' not in os.environ
    with pytest.raises(OSError) as exc:
        socket.create_connection(('127.0.0.1', 1), timeout=1)
    if sys.platform == 'darwin':
        assert exc.value.errno in {errno.EPERM, errno.EACCES}
    else:
        assert not Path('/sys/class/net').exists()
    with pytest.raises(OSError):
        Path('a.py').write_text('mutation')
""")
    p = profiles.resolve_profile(tmp_path, "a.py")
    assert p.check == "py_unit"
    result = profiles.verify(tmp_path, "a.py", p)
    assert "private-marker" not in result.diagnostics
    if result.reason == "unavailable":
        assert (result.diagnostics.startswith(("sandbox-exec: sandbox_apply:", "bwrap:"))
                or "No local verifier sandbox" in result.diagnostics)
        assert not result.ok
    else:
        assert result.ok, result.diagnostics
        assert result.passed == result.total == 1
    assert (tmp_path / "a.py").read_text() == "value = 1"


def test_pytest_rejects_empty_and_skipped(tmp_path):
    xml = tmp_path / "results.xml"
    for content, count in [("", 0), ("<testcase/>", 1),
                           ("<testcase/><testcase><skipped/></testcase>", 0)]:
        xml.write_text(f"<testsuite>{content}</testsuite>")
        assert profiles._test_count("py_unit", tmp_path, "") == count


def test_project_suites(tmp_path):
    (tmp_path / "Cargo.toml").touch()
    (tmp_path / "tests").mkdir()
    (tmp_path / "go.mod").touch()
    (tmp_path / "a_test.go").touch()
    assert profiles.resolve_profile(tmp_path, "lib.rs").check == "rust_unit"
    assert profiles.resolve_profile(tmp_path, "a.go").check == "go_unit"
    assert profiles._test_count("rust_unit", tmp_path, "test result: ok. 3 passed") == 3
    assert profiles._test_count("rust_unit", tmp_path, "test result: ok. 3 passed; 1 ignored") == 0
    log = '{"Test":"A","Action":"pass"}'
    assert profiles._test_count("go_unit", tmp_path, log) == 1
    assert profiles._test_count("go_unit", tmp_path, log + '\n{"Test":"B","Action":"skip"}') == 0


def test_reuse_only_explicit_request_cache(tmp_path, monkeypatch):
    stage, cache = tmp_path / "stage", tmp_path / "cache"
    stage.mkdir()
    cache.mkdir()
    (stage / "tsconfig.json").touch()
    seen = []

    def sandbox(root, tmp, cmd, writable):
        seen.append((root, tmp, cmd, writable))
        raise OSError("No local verifier sandbox")

    monkeypatch.setattr(profiles, "_sandbox", sandbox)
    monkeypatch.setattr(profiles.shutil, "which", lambda *a, **k: "tsc")
    p = profiles.resolve_profile(stage, "a.ts")
    for _ in range(2):
        assert profiles.verify(stage, "a.ts", p, cache=cache).reason == "unavailable"
    assert seen[0][1] != seen[1][1]
    assert seen[0][3] == seen[1][3] == cache
    assert seen[0][2][-1] == seen[1][2][-1] == str(cache / "build.tsbuildinfo")


def test_seatbelt_uses_canonical_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(profiles.sys, "platform", "darwin")
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    argv = profiles._sandbox(alias / "src", alias / "tmp", ("python",), alias / "cache")
    assert argv[:2] == ["/usr/bin/sandbox-exec", "-p"]
    policy = argv[2]
    assert "(deny default)" in policy and "(deny network*)" in policy
    assert "process* sysctl-read file-read-metadata mach-lookup ipc-posix-shm-read-data" in policy
    assert '(literal "/")' in policy
    assert str(alias) not in policy
    for path in ("/Library", "/private/etc", "/private/var/db", tmp_path / "src"):
        assert f'(subpath "{Path(path).resolve()}")' in policy
    writes = next(line for line in policy.splitlines() if "file-read* file-write*" in line)
    assert str(tmp_path.resolve() / "src") not in writes
    for name in ("tmp", "cache"):
        assert f'(subpath "{tmp_path.resolve() / name}")' in writes
    for path in ("/", "/Users", Path.home()):
        assert f'(subpath "{path}")' not in policy


def _verify_log(monkeypatch, root, path, log, *, env_file=None):
    """Run verify() with a stand-in toolchain that prints log and exits nonzero."""
    script = "import os,sys; sys.stdout.write(sys.argv[1]); "
    if env_file:
        script += "import json; json.dump(dict(os.environ), open(sys.argv[2], 'w')); "
    monkeypatch.setattr(profiles, "_sandbox", lambda *a: [
        sys.executable, "-c", script + "sys.exit(1)", log, str(env_file)])
    monkeypatch.setattr(profiles.shutil, "which", lambda *a, **k: "tool")
    result = profiles.verify(root, path, profiles.resolve_profile(root, path))
    assert not result.ok and result.diagnostics == log
    return result.reason


@pytest.mark.parametrize("path, log, reason", [
    ("A.java", "The operation couldn\u2019t be completed. Unable to locate a Java Runtime.\n"
               "Please visit http://www.java.com for information on installing Java.\n",
     "unavailable"),
    ("A.java", "No Java runtime present, requesting install.\n", "unavailable"),
    ("A.kt", "The operation couldn\u2019t be completed. Unable to locate a Java Runtime.\n",
     "unavailable"),
    ("A.java", './A.java:1: error: \';\' expected\nString s = "Unable to locate a Java Runtime"\n',
     "failing_check"),
    ("A.java", "./A.java:3: error: cannot find symbol\nNo Java runtime present\n", "failing_check"),
])
def test_missing_jdk_is_unavailable(tmp_path, monkeypatch, path, log, reason):
    (tmp_path / path).touch()
    assert _verify_log(monkeypatch, tmp_path, path, log) == reason


CARGO_NOTE = "note: offline mode (via `--offline`) can sometimes cause surprising resolution failures\n"


@pytest.mark.parametrize("log, reason", [
    ("error: no matching package named `serde` found\nlocation searched: crates.io index\n"
     + CARGO_NOTE, "unavailable"),
    # The index has the package, but no version satisfies the manifest.
    ("error: failed to select a version for the requirement `serde = \"=999.0.0\"`\n"
     "candidate versions found which didn't match: 1.0.229\n"
     "location searched: crates.io index\n" + CARGO_NOTE, "failing_check"),
    ("error: no matching package named `dep` found\nlocation searched: /work/dep\n" + CARGO_NOTE,
     "failing_check"),
    ("error: failed to download `serde v1.0.0`\n\nCaused by:\n  attempting to make an HTTP "
     "request, but --offline was specified\n", "unavailable"),
    ("error: failed to get `serde` as a dependency\n\nCaused by:\n  can't checkout from 'x': "
     "you are in the offline mode (--offline)\n", "unavailable"),
    ("    Checking a v0.1.0\nerror[E0432]: unresolved import `serde`\n", "failing_check"),
    ("    Checking a v0.1.0\nerror: expected `;`, found `}`\n", "failing_check"),
    ("    Checking a v0.1.0\nerror: unused import: `std::fmt`\n", "failing_check"),
    ("   Compiling a v0.1.0\nerror: no matching package named x found offline\n", "failing_check"),
    ("error: failed to parse manifest at `Cargo.toml`\n", "failing_check"),
])
def test_offline_cargo_miss_is_unavailable(tmp_path, monkeypatch, log, reason):
    (tmp_path / "Cargo.toml").touch()
    (tmp_path / "lib.rs").touch()
    assert _verify_log(monkeypatch, tmp_path, "lib.rs", log) == reason


GO_MISS = "a.go:3:8: github.com/x/y@v1.0.0: module lookup disabled by GOPROXY=off\n"
GO_CYCLE = "package m/a\n\timports m/b\n\timports m/a: import cycle not allowed\n"


@pytest.mark.parametrize("log, reason", [
    (GO_MISS, "unavailable"),
    ("go: downloading github.com/x/y v1.0.0\n" + GO_MISS, "unavailable"),
    ("a.go:3:8: cannot find module providing package github.com/x/y: "
     "module lookup disabled by GOPROXY=off\n", "unavailable"),
    ("go: github.com/x/y@v1.0.0 requires\n\tgithub.com/z/w@v1.0.0: "
     "module lookup disabled by GOPROXY=off\n", "unavailable"),
    ('go: github.com/x/y@v1.0.0: Get "https://proxy.golang.org/x": dial tcp: '
     "lookup proxy.golang.org: no such host\n", "unavailable"),
    (json.dumps({"ImportPath": "a", "Action": "build-output", "Output": GO_MISS}) + "\n",
     "unavailable"),
    # One error in the project's own code is enough to make a repair worthwhile.
    (GO_MISS + "a.go:9:2: undefined: value\n", "failing_check"),
    (GO_MISS + '{"Action":"fail","Package":"a","Test":"TestA"}\n', "failing_check"),
    # Package loading errors carry no file position.
    (GO_MISS + GO_CYCLE, "failing_check"),
    (GO_CYCLE + GO_MISS, "failing_check"),
    (GO_MISS + "package m/a imports m/b imports m/a: import cycle not allowed\n", "failing_check"),
    (GO_MISS + "package m/a\n\timports m/b from a.go\n"
     "\timports m/a from b.go: import cycle not allowed\n", "failing_check"),
    ("".join(json.dumps({"ImportPath": "m/a", "Action": "build-output", "Output": line}) + "\n"
             for line in (GO_MISS + GO_CYCLE).splitlines(True)), "failing_check"),
    (GO_MISS + "package m/a\n\timports m/z/internal/q: use of internal package m/z/internal/q "
     "not allowed\n", "failing_check"),
    (GO_MISS + "found packages d (d.go) and other (e.go) in /work/d\n", "failing_check"),
    (GO_MISS + "vet: ./my dir/a.go:9:2: undefined: value\n", "failing_check"),
    ("package m/c\n\timports github.com/x/y: cannot find module providing package "
     "github.com/x/y: module lookup disabled by GOPROXY=off\n", "unavailable"),
    ('a.go:3:8: "fmt" imported and not used\n', "failing_check"),
    ("a.go:3:1: syntax error: unexpected }\n", "failing_check"),
    ("a.go:3:8: package nosuch is not in std\n", "failing_check"),
    # The candidate imported something go.mod never required.
    ("a.go:3:8: no required module provides package github.com/x/y; to add it:\n", "failing_check"),
    # A test that tries the network is a failing test.
    ('{"Action":"output","Test":"TestA","Output":"a.go:1:1: lookup h: no such host\\n"}\n'
     '{"Action":"fail","Test":"TestA"}\n', "failing_check"),
])
def test_offline_go_miss_is_unavailable(tmp_path, monkeypatch, log, reason):
    (tmp_path / "go.mod").touch()
    (tmp_path / "a.go").touch()
    assert _verify_log(monkeypatch, tmp_path, "a.go", log) == reason


def test_rust_skips_debug_info(tmp_path, monkeypatch):
    (tmp_path / "Cargo.toml").touch()
    (tmp_path / "lib.rs").touch()
    seen = tmp_path / "env.json"
    _verify_log(monkeypatch, tmp_path, "lib.rs", "", env_file=seen)
    env = json.loads(seen.read_text())
    assert env["CARGO_PROFILE_DEV_DEBUG"] == env["CARGO_PROFILE_TEST_DEBUG"] == "0"


def test_go_unit_times_out_before_verifier(tmp_path):
    p = profiles.Profile("go", "go_unit", "", Path("."))
    assert profiles._command(p, "a.go", tmp_path, tmp_path) == (
        "go", "test", "-json", "-count=1", "-timeout", "20s", "./...")


@pytest.mark.parametrize("path, text, source", [
    ("src/main/java/com/example/app/A.java", "package com.example.app;", "src/main/java"),
    ("com/example/A.java", "/* package no; */\n// package no;\npackage com . example ;", "."),
    ("src/com/example/A.java", "package com.other;", None),
    ("example/A.java", "package com.example;", None),
    ("src/A.java", "class A { String s = \"package src;\"; }", None),
    ("src/A.java", "package ...;", None),
    ("src/A.java", None, None),
])
def test_java_sourcepath(tmp_path, path, text, source):
    file = tmp_path / path
    file.parent.mkdir(parents=True)
    if text is not None:
        file.write_text(text)
    cmd = profiles._command(profiles.resolve_profile(tmp_path, path), path, tmp_path, tmp_path)
    assert "-implicit:none" in cmd
    assert cmd[cmd.index("-Xmaxerrs") + 1] == "5"
    if source is None:
        assert "-sourcepath" not in cmd
    else:
        assert cmd[cmd.index("-sourcepath") + 1] == str(tmp_path / source)


def test_java_sourcepath_stays_in_root(tmp_path):
    root, outside = tmp_path / "root", tmp_path / "outside"
    (outside / "com").mkdir(parents=True)
    (outside / "com/A.java").write_text("package com;")
    root.mkdir()
    (root / "src").symlink_to(outside, target_is_directory=True)
    assert profiles._java_sourcepath(root, "src/com/A.java") == ()


CLANG = "Apple clang version 21.0.0 (clang-2100.5.3.3)\nTarget: arm64-apple-darwin27.2.0"
GCC = ("c++ (Ubuntu 13.3.0-6ubuntu2) 13.3.0\n"
       "Copyright (C) 2023 Free Software Foundation, Inc.")


def _fake_cxx(directory, monkeypatch, version, status=0):
    """Install a c++ that logs each run and reports version."""
    directory.mkdir()
    compiler = directory / "c++"
    compiler.write_text(f"#!/bin/sh\necho run >> '{directory}/runs'\n"
                        f"cat <<'EOF'\n{version}\nEOF\nexit {status}\n")
    compiler.chmod(0o755)
    monkeypatch.setattr(profiles, "_PATH", f"{directory}:/usr/bin:/bin")
    return directory / "runs"


@pytest.mark.parametrize("platform", ["darwin", "linux"])
@pytest.mark.parametrize("version, cap", [
    (CLANG, ("-ferror-limit=5",)), ("Ubuntu clang version 18.1.3", ("-ferror-limit=5",)),
    (GCC, ("-fmax-errors=5",)), ("mystery 1.0", ())])
def test_cpp_error_cap_follows_compiler(tmp_path, monkeypatch, platform, version, cap):
    monkeypatch.setattr(profiles.sys, "platform", platform)
    runs = _fake_cxx(tmp_path / "bin", monkeypatch, version)
    assert profiles._cpp_error_cap() == profiles._cpp_error_cap() == cap
    assert runs.read_text().count("run") == 1


def test_cpp_error_cap_retries_failed_probe(tmp_path, monkeypatch):
    runs = _fake_cxx(tmp_path / "bin", monkeypatch, CLANG, status=1)
    assert profiles._cpp_error_cap() == profiles._cpp_error_cap() == ()
    assert runs.read_text().count("run") == 2
    monkeypatch.setattr(profiles, "_PATH", str(tmp_path / "none"))
    assert profiles._cpp_error_cap() == ()


def test_cpp_includes_stay_in_root(tmp_path):
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / "include").symlink_to(outside, target_is_directory=True)
    (root / "src").symlink_to(outside, target_is_directory=True)
    assert "-I" not in profiles._cpp_flags(root, "src/a.cpp", Path("."))
    # A link to another directory in the project is fine.
    (root / "include").unlink()
    (root / "headers").mkdir()
    (root / "include").symlink_to(root / "headers", target_is_directory=True)
    assert profiles._cpp_flags(root, "a.cpp", Path("."))[-2:] == ("-I", str(root / "include"))


def test_cpp_includes_and_error_cap(tmp_path, monkeypatch):
    cap = "-ferror-limit=5"
    monkeypatch.setattr(profiles, "_cpp_error_cap", lambda: (cap,))
    (tmp_path / "CMakeLists.txt").touch()
    (tmp_path / "src").mkdir()

    def command(path):
        (tmp_path / path).touch()
        return profiles._command(
            profiles.resolve_profile(tmp_path, path), path, tmp_path, tmp_path)

    assert cap in command("a.cpp") and "-I" not in command("a.cpp")
    (tmp_path / "include").mkdir()
    include = ("-I", str(tmp_path / "include"))
    assert command("a.cpp")[-3:] == (*include, "./a.cpp")
    assert command("src/a.cpp")[-5:] == (*include, "-I", str(tmp_path / "src"), "./src/a.cpp")
    assert command("include/a.hpp").count("-I") == 1


def _real_verify(root, path, tool):
    if not shutil.which(tool, path=profiles._PATH):
        pytest.skip(f"{tool} not installed")
    result = profiles.verify(root, path, profiles.resolve_profile(root, path))
    if (result.diagnostics.startswith(("sandbox-exec:", "bwrap:"))
            or "No local verifier sandbox" in result.diagnostics):
        pytest.skip("no local sandbox")
    return result


def test_real_cpp_include_layout(tmp_path):
    for name in ("include", "src"):
        (tmp_path / name).mkdir()
    (tmp_path / "CMakeLists.txt").touch()
    (tmp_path / "include/a.hpp").write_text("int value();\n")
    (tmp_path / "src/a.cpp").write_text("#include <a.hpp>\nint value() { return 1; }\n")
    result = _real_verify(tmp_path, "src/a.cpp", "c++")
    assert result.ok, result.diagnostics
    (tmp_path / "src/a.cpp").write_text("".join(f"int a{i} = missing{i};\n" for i in range(20)))
    result = _real_verify(tmp_path, "src/a.cpp", "c++")
    assert result.reason == "failing_check"
    # Clang says "undeclared identifier". GCC says "was not declared".
    assert len(re.findall("undeclared identifier|was not declared", result.diagnostics)) == 5


def test_real_cargo_classification(tmp_path):
    (tmp_path / "src").mkdir()
    source, manifest = tmp_path / "src/lib.rs", tmp_path / "Cargo.toml"
    package = '[package]\nname = "a"\nversion = "0.1.0"\nedition = "2021"\n'
    source.write_text("use serde::Serialize;\n")
    manifest.write_text(package + '[dependencies]\nserde = "1"\n')
    result = _real_verify(tmp_path, "src/lib.rs", "cargo")
    assert result.reason == "unavailable", result.diagnostics
    # A local package at the wrong version is a bad manifest, not a cache miss.
    (tmp_path / "dep/src").mkdir(parents=True)
    (tmp_path / "dep/src/lib.rs").touch()
    (tmp_path / "dep/Cargo.toml").write_text('[package]\nname = "dep"\nversion = "0.1.0"\n')
    manifest.write_text(package + '[dependencies]\ndep = { path = "dep", version = "9" }\n')
    result = _real_verify(tmp_path, "src/lib.rs", "cargo")
    assert "offline" in result.diagnostics and "for the requirement" in result.diagnostics
    assert result.reason == "failing_check", result.diagnostics
    # Without the declared dependency, the same import is a mistake in the source.
    manifest.write_text(package)
    (tmp_path / "Cargo.lock").write_text('version = 3\n\n[[package]]\nname = "a"\nversion = "0.1.0"\n')
    result = _real_verify(tmp_path, "src/lib.rs", "cargo")
    assert result.reason == "failing_check" and "E0432" in result.diagnostics
    source.write_text("pub fn value() -> i32 { 1 }\n")
    result = _real_verify(tmp_path, "src/lib.rs", "cargo")
    assert result.ok, result.diagnostics


def test_real_java_siblings_or_missing_jdk(tmp_path):
    source = tmp_path / "src/main/java/com/example"
    source.mkdir(parents=True)
    (source / "A.java").write_text("package com.example;\nclass A { B b; }\n")
    (source / "B.java").write_text("package com.example;\nclass B {}\n")
    result = _real_verify(tmp_path, "src/main/java/com/example/A.java", "javac")
    assert result.ok or result.reason == "unavailable", result.diagnostics


def test_base_limit_grows_for_whole_file_fallback():
    def limit(bit, chars):
        return profiles.generation_policy(bit, full_file_chars=chars).max_tokens

    assert limit("base", 0) == limit("base", 7168) == 2048
    assert limit("base", 7169) == 4096
    for bit in (*profiles._ROLES, "planner"):
        assert limit(bit, 100_000) == profiles._LIMITS[bit]


def test_sqlite_context_hides_sensitive_samples(tmp_path):
    db = tmp_path / "data #1.db"
    columns = "Password passwd appSecret refresh_token API_KEY ApiKey private_key SSN userHash".split()
    conn = sqlite3.connect(db)
    try:
        conn.execute(f"CREATE TABLE users(name, {', '.join(columns)})")
        conn.execute("INSERT INTO users VALUES ('Elm'" + ", 'hidden'" * len(columns) + ")")
        conn.commit()
    finally:
        conn.close()
    context = profiles.inspect_sqlite_context(db)
    assert "Elm" in context and "hidden" not in context
    assert all(f'"{name}"' in context for name in columns)


def test_sqlite_excludes_virtual_tables(tmp_path):
    db = tmp_path / "search.db"
    conn = sqlite3.connect(db)
    try:
        conn.execute("CREATE VIRTUAL TABLE docs USING fts5(body)")
    finally:
        conn.close()
    assert 'TABLE "docs":' not in profiles.inspect_sqlite_context(db)
    error = "no such column: bod"
    assert profiles.format_sql_repair_diagnostic(error, db) == error
