"""Regressions for retry, staging and policy caching."""
import os
from pathlib import Path

import httpx

from cli import knurl_fix as fix
from verifier.reward_config import load_policy


def test_policies_cannot_leak_state_or_go_stale(tmp_path):
    path = tmp_path / "policy.yaml"
    path.write_text("rules: [a]")
    stat = path.stat()
    load_policy(path)["rules"].append("b")
    assert load_policy(path)["rules"] == ["a"]
    path.write_text("rules: [c]")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert load_policy(path)["rules"] == ["c"]


def test_retry_pool_closed_after_exhaustion(tmp_path, monkeypatch):
    factory = httpx.Client
    clients = []
    requests = []

    def fail(request):
        requests.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "invalid"}}]})

    def create(**kwargs):
        clients.append(factory(transport=httpx.MockTransport(fail), **kwargs))
        return clients[-1]

    monkeypatch.setattr(httpx, "Client", create)
    (tmp_path / "x.py").write_text("x =")
    result = fix.patch_file(tmp_path, Path("x.py"), base_url="http://127.0.0.1", model="m", lora_id=1)
    assert not result["ok"]
    assert len(requests) == 3
    assert len(clients) == 1 and clients[0].is_closed


def test_staging_skips_build_caches_preserves_tests(tmp_path, monkeypatch):
    for directory in ("tests", ".venv", ".pytest_cache", "target"):
        (tmp_path / directory).mkdir()
        (tmp_path / directory / "x.rs").write_text("locked")

    def check(stage, target_dir):
        assert (stage / "tests/x.rs").read_text() == "locked"
        assert set(p.name for p in stage.iterdir()) == {"tests", "main.rs"}
        assert target_dir == fix._verification_target(tmp_path.resolve())
        return fix.CargoCheckResult(True, "", [])

    monkeypatch.setattr(fix, "run_cargo_check", check)
    assert fix.verify_candidate_in_disposable_workspace(
        tmp_path, Path("main.rs"), "fn main() {}", run_tests=False)[0]
