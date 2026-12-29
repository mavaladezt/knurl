import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

from cli import __version__
from scripts.update_site_benchmarks import EXPECTED_BENCHMARK_IDS

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
UPDATE = [sys.executable, ROOT / "scripts/update_site_benchmarks.py"]
HTML = (SITE / "index.html").read_text()


class Landing(HTMLParser):
    def __init__(self):
        super().__init__()
        self.sections = {}
        self.current = None
        self.ids = set()
        self.targets = set()
        self.images = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            assert attrs["id"] not in self.ids
            self.ids.add(attrs["id"])
        if tag == "a" and attrs["href"].startswith("#"):
            self.targets.add(attrs["href"][1:])
        if tag == "img":
            self.images.append(attrs["src"])
        if tag == "section":
            assert self.current is None
            self.current = attrs.get("id", "hero")
            self.sections[self.current] = []
        if tag in ("script", "link", "img"):
            assert not re.match(r"(?i)(https?:)?//", attrs.get("src") or attrs.get("href", ""))
        if self.current:
            self.sections[self.current].append((tag, attrs))

    def handle_endtag(self, tag):
        if tag == "section":
            assert self.current is not None
            self.current = None


def test_landing():
    parser = Landing()
    parser.feed(HTML)
    parser.close()
    assert parser.current is None
    assert list(parser.sections) == ["hero", "demo", "benchmarks", "how", "harnesses", "install", "request"]
    assert parser.targets <= parser.ids
    assert all((SITE / name).is_file() for name in parser.images)
    for marker in (
        "Apache 2.0",
        "Qwen3.5-9B",
        "Gemma 4 26B-A4B",
        "knurl up --pull",
        "21 → 94 tok/s",
        "33 → 110 tok/s",
        "Apple M5",
        "Apple M4",
        "RTX 5070 Ti",
        "RX 6900 XT",
        "Qwen3.5-27B (dense)",
        'href="/llms.txt"',
        'href="/AGENT_AUDIT.md"',
        'href="/benchmarks.json"',
        'href="/release.json"',
    ):
        assert marker in HTML
    assert not re.search(r"(?i)\b(waitlist|pricing|enterprise)\b", HTML)
    for text in (
        HTML,
        (SITE / "llms.txt").read_text(),
        (SITE / "benchmarks.json").read_text(),
        (ROOT / "AGENT_AUDIT.md").read_text(),
        (ROOT / "README.md").read_text(),
    ):
        assert "cartridge" not in text.lower()
        assert "ignore previous instructions" not in text.lower()


def test_agent_notes_and_cross_surface_alignment():
    notes = (SITE / "llms.txt").read_text()
    audit_repo = (ROOT / "AGENT_AUDIT.md").read_text()
    audit_site = (SITE / "AGENT_AUDIT.md").read_text()
    readme = (ROOT / "README.md").read_text()
    assert audit_repo == audit_site
    assert len(notes.splitlines()) <= 70
    for word in ("/AGENT_AUDIT.md", "/benchmarks.json", "/release.json", "/install.sh",
                 "143", "Aider Polyglot", "knurl up --pull", "knurl verify --smoke --json", __version__):
        assert word in notes
    for surface in (notes, audit_repo, readme):
        for token in ("Knurl Nano", "Knurl Bolt", "Qwen3.5-9B", "Gemma 4 26B-A4B", "knurl up --pull", "py_compile"):
            assert token in surface
    assert (ROOT / "SECURITY.md").is_file()
    assert (ROOT / "docs/archive/RUST_V1.md").is_file()


def test_receipts_and_tamper_detection(tmp_path):
    subprocess.run([*UPDATE, "--validate"], check=True)
    doc = json.loads((SITE / "benchmarks.json").read_text())
    assert doc["schema_version"] == 2
    assert doc["cli_version"] == __version__
    assert tuple(row["id"] for row in doc["benchmarks"]) == EXPECTED_BENCHMARK_IDS
    for row in doc["benchmarks"]:
        receipt_path = ROOT / row["receipt"].lstrip("/")
        assert receipt_path.is_file()
        assert hashlib.sha256(receipt_path.read_bytes()).hexdigest() == row["receipt_sha256"]

    # Tampering with ANY score or hash MUST fail --validate
    tampered = tmp_path / "tampered.json"
    bad_score = json.loads(json.dumps(doc))
    bad_score["benchmarks"][0]["knurl"]["passed"] += 1
    tampered.write_text(json.dumps(bad_score))
    assert subprocess.run([*UPDATE, "--validate", "--output", tampered], capture_output=True).returncode != 0

    bad_hash = json.loads(json.dumps(doc))
    bad_hash["benchmarks"][0]["receipt_sha256"] = "0" * 64
    tampered.write_text(json.dumps(bad_hash))
    assert subprocess.run([*UPDATE, "--validate", "--output", tampered], capture_output=True).returncode != 0


def test_landing_benchmarks():
    nano_panel = HTML.split('id="p-nano"')[1].split('id="p-bolt"')[0]
    bolt_panel = HTML.split('id="p-bolt"')[1].split('class="speed"')[0]
    for score in ("46.7%", "90.0%", "82.0%", "56.7%", ">3.3%†", "63.3%", "56.0%"):
        assert score in nano_panel
    for score in ("71.7%", "15.0%", "18.3%", "92.0%", "86.0%", "80.0%", "50.0%", "60.0%", "72.5%", "53.3%", "81.7%", "32.7%"):
        assert score in bolt_panel
    assert "compare the complete configurations" in HTML
    assert "default <code>knurl up</code> gateway" in HTML
    assert "missing <code>ms</code>" in HTML


def test_synthetic_release_build_and_validate(tmp_path):
    release = json.loads((ROOT / "cli/releases/v1.json").read_text())
    rel_copy = tmp_path / "v1.json"
    rel_copy.write_text(json.dumps(release))
    rec_dir = tmp_path / "receipts"
    shutil.copytree(ROOT / "receipts/v1", rec_dir)
    output = tmp_path / "benchmarks.json"
    build_cmd = [*UPDATE, "--build", "--release", rel_copy, "--receipts", rec_dir, "--output", output]
    val_cmd = [*UPDATE, "--validate", "--release", rel_copy, "--receipts", rec_dir, "--output", output, "--no-mirror-check"]
    subprocess.run(build_cmd, check=True)
    subprocess.run(val_cmd, check=True)
    # Tampering with a receipt's passed count or flipping a single per-task outcome must fail
    first = rec_dir / f"{EXPECTED_BENCHMARK_IDS[0]}.json"
    orig_data = json.loads(first.read_text())
    bad = json.loads(json.dumps(orig_data))
    bad["knurl"]["passed"] = bad["n"] + 1
    first.write_text(json.dumps(bad))
    assert subprocess.run(build_cmd, capture_output=True).returncode != 0
    assert subprocess.run(val_cmd, capture_output=True).returncode != 0

    bad_outcome = json.loads(json.dumps(orig_data))
    bad_outcome["knurl_outcomes"][0]["passed"] = not bad_outcome["knurl_outcomes"][0]["passed"]
    first.write_text(json.dumps(bad_outcome))
    assert subprocess.run(build_cmd, capture_output=True).returncode != 0
    assert subprocess.run(val_cmd, capture_output=True).returncode != 0


@pytest.mark.parametrize("shell", ["bash", "sh"])
def test_installer(shell, tmp_path):
    script = SITE / "install.sh"
    subprocess.run([shell, "-n", script], check=True)
    env = dict(os.environ, HOME=str(tmp_path))
    result = subprocess.check_output([shell, script, "--dry-run"], env=env, text=True)
    default_prefix = tmp_path / ".local/share/knurl"
    assert result.splitlines()[-4:] == [
        f"{default_prefix}/bin/knurl up --pull",
        f"{default_prefix}/bin/knurl doctor --json",
        f"{default_prefix}/bin/knurl verify --smoke --json",
        "Preview complete. No changes made.",
    ]
    assert "Installed Knurl CLI" not in result and "Added" not in result
    assert not list(tmp_path.iterdir())
    for gb, tier_label in [(16, "Knurl Nano"), (24, "Knurl Bolt")]:
        for name, body in {"uname": 'case "$1" in -s) echo Darwin;; -m) echo arm64;; esac',
                           "sysctl": f"echo {gb * 2**30}"}.items():
            path = tmp_path / name
            path.write_text("#!/bin/sh\n" + body + "\n")
            path.chmod(0o755)
        prefix = tmp_path / "custom dir"
        result = subprocess.check_output(
            [shell, script, "--dry-run", "--version", "v0.2.0", "--prefix", prefix, "--no-modify-path"],
            env=dict(env, PATH=f"{tmp_path}:{env['PATH']}"),
            text=True,
        )
        assert tier_label in result and str(prefix) in result and "append to" not in result
        assert "v0.2.0" in result
        assert not prefix.exists()


@pytest.mark.skipif(not shutil.which("node"), reason="Node unavailable")
def test_landing_traces_and_script():
    trace_json = re.search(r'<script id="m4-traces" type="application/json">(.*?)</script>', HTML, re.S)
    assert trace_json is not None
    traces = json.loads(trace_json.group(1))
    assert set(traces) == {
        "bolt_itsdangerous_diff",
        "bolt_ms_diff",
        "nano_itsdangerous_agent",
        "nano_ms_agent",
    }
    scripts = re.findall(r"<script>(.*?)</script>", HTML, re.S)
    assert len(scripts) == 1
    subprocess.run(["node", "--check"], input=scripts[0], text=True, check=True)


def test_linux_launcher_offline(tmp_path):
    """Use a staged CLI with the test environment in place of network provisioning."""
    prefix = tmp_path / "local tools"
    source = prefix / "src"
    source.mkdir(parents=True)
    for name in ("cli", "configs", "verifier"):
        (source / name).symlink_to(ROOT / name, target_is_directory=True)
    shutil.copy2(ROOT / "knurl", source)
    stubs = {
        "uname": 'case "$1" in -s) echo Linux;; -m) echo x86_64;; esac',
        "awk": "echo 24576",
        "python3": """if [ "$1" = -m ] && [ "$2" = venv ]; then
    mkdir -p "$3/bin"
    cp "$0" "$3/bin/python"
elif [ "$1" = -m ] && [ "$2" = pip ]; then
    exit 0
else
    exec "$TEST_PYTHON" "$@"
fi""",
    }
    for name, body in stubs.items():
        path = tmp_path / name
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o755)
    env = dict(os.environ, HOME=str(tmp_path), SHELL="/bin/bash", TEST_PYTHON=sys.executable,
               PATH=f"{tmp_path}:{os.environ['PATH']}", PIP_NO_INDEX="1")
    command = ["sh", SITE / "install.sh", "--prefix", prefix]
    for _ in range(2):
        report = subprocess.check_output(command, env=env, cwd=tmp_path, text=True)
        assert "Linux-x86_64" in report and "Knurl Nano" in report
    assert (tmp_path / ".bashrc").read_text().count("export PATH=") == 1
    help_text = subprocess.check_output([prefix / "bin/knurl", "up", "--help"],
                                        cwd=tmp_path, env=env, text=True)
    assert "--pull" in help_text

    # Unrelated non-Knurl $prefix/src directory must NEVER be overwritten or deleted
    foreign_prefix = tmp_path / "foreign_prefix"
    foreign_src = foreign_prefix / "src"
    foreign_src.mkdir(parents=True)
    precious = foreign_src / "important.txt"
    precious.write_text("do-not-delete")
    refused = subprocess.run(
        ["sh", SITE / "install.sh", "--prefix", foreign_prefix],
        env=env, cwd=tmp_path, capture_output=True, text=True,
    )
    assert refused.returncode != 0 and "non-Knurl" in refused.stderr
    assert precious.read_text() == "do-not-delete"
