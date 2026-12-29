import json
import subprocess

import pytest

from cli import knurl_forge as forge


def git(root, *args):
    subprocess.run(["git", "-c", "user.email=test@example.invalid", "-c", "user.name=Test",
                    "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
                   cwd=root, check=True, capture_output=True)


def commit(root):
    git(root, "add", ".")
    git(root, "commit", "-qm", "source and tests")


@pytest.fixture
def project(tmp_path, monkeypatch):
    # Exercise real subprocesses even on hosts without a usable nested OS sandbox.
    monkeypatch.setattr(forge, "_sandbox", lambda root, tmp, cmd, cache: list(cmd))
    git(tmp_path, "init", "-q")
    (tmp_path / "uv.lock").touch()
    (tmp_path / "a.py").write_text("def value(): return 1\n")
    (tmp_path / "test_a.py").write_text("def test_value(): assert True\n")
    commit(tmp_path)
    return tmp_path


def test_ready_clean_head(project, capsys):
    functions = "".join(f"def f{i}(): return {i}\n" for i in range(150))
    for i in range(49):
        (project / "a.py").write_text(functions + f"# {i}")
        (project / "test_a.py").write_text(f"def test_value(): assert {i} >= 0\n")
        commit(project)
    (project / "a.py").write_text("dirty")
    command = "grep -q f149 a.py && test ! -f marker && touch marker"
    assert forge.main(["check", "--root", str(project), "--json", "--cmd", command]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == "READY"
    gates = receipt["gates"]
    assert gates["speed"]["exit_codes"] == [0, 0]
    assert gates["signal"] == {"qualifying_commits": 50, "estimated_targets": 150, "status": "PASS"}
    assert not (project / "marker").exists()


def test_needs_prep(project):
    (project / "uv.lock").unlink()
    (project / "a.py").write_text("def test_inline(): pass\n#" + "a" * 13000)
    (project / "test_a.py").write_text("requests.get(url)")
    commit(project)
    receipt = forge.check(project, "true")
    assert receipt["status"] == "NEEDS_PREP"
    assert receipt["gates"]["context"]["fit_percent"] == 0
    assert receipt["gates"]["isolation"]["inline_tests"] == 1
    assert receipt["gates"]["hygiene"]["network_indicators"]
    assert len(receipt["hints"]) == 4


def test_tracked_secret(project):
    (project / ".env").write_text("secret-marker")
    commit(project)
    receipt = forge.check(project, "true")
    assert receipt["status"] == "NOT_SUITABLE"
    assert receipt["gates"]["speed"]["status"] == "SKIPPED"
    assert receipt["gates"]["hygiene"]["tracked_secrets"]
    assert "secret-marker" not in str(receipt)


@pytest.mark.parametrize("cmd", ["exit 2", "echo $$"])
def test_failing_or_flaky(project, cmd):
    receipt = forge.check(project, cmd)
    assert receipt["status"] == "NOT_SUITABLE"
    assert receipt["gates"]["speed"]["status"] == "FAIL"


@pytest.mark.parametrize("seconds,expected", [(15, "PASS"), (16, "WARN"), (45, "WARN"), (61, "FAIL")])
def test_speed_thresholds(project, monkeypatch, seconds, expected):
    monkeypatch.setattr(forge, "_run", lambda *args: (0, seconds, "passed"))
    receipt = forge.check(project, "true")
    assert receipt["gates"]["speed"]["status"] == expected


def test_no_head(tmp_path, capsys):
    git(tmp_path, "init", "-q")
    assert forge.main(["check", "--root", str(tmp_path), "--json", "--cmd", "true"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "NOT_SUITABLE"


def test_sandbox_required(project, monkeypatch):
    def unavailable(*args):
        raise OSError("no sandbox")

    monkeypatch.setattr(forge, "_sandbox", unavailable)
    receipt = forge.check(project, "true")
    assert receipt["status"] == "NOT_SUITABLE"
    assert "sandbox-exec" in receipt["gates"]["speed"]["hint"]


def test_real_sandbox_or_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME_SECRET", "fixture")
    cmd = ('test -z "$HOME_SECRET" && touch "$TMPDIR/marker" && '
           '! touch marker 2>/dev/null && echo ok')
    try:
        code, _, output = forge._run(tmp_path, cmd, 5)
    except OSError as exc:
        assert "sandbox" in str(exc)
    else:
        if code:
            assert output.startswith(("sandbox-exec:", "bwrap:"))
        else:
            assert output.strip() == "ok"
    assert not (tmp_path / "marker").exists()
