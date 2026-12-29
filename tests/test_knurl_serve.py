"""End-to-end receipts, including HTTP framing without a TCP bind permission."""
import io
import json
import os
import sqlite3
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from cli import knurl_serve as serve
from cli.knurl_profiles import Verification


@pytest.fixture
def engine(tmp_path, request):
    root = tmp_path / "project"
    root.mkdir()
    (root / "mod.py").write_text("value =\n")
    backend = Mock(return_value=("```python\nvalue = 1\n```", 17))
    backend.registry.base_size = "9b"
    backend.registry.ids = {"py": 0, "diff": 1}
    backend.registry.default_scale.return_value = 1.0
    return serve.Engine(root, backend, journal=tmp_path / "journal", allow_edits=True,
                        slots=getattr(request, "param", 4))


def repair(engine, path="mod.py", **fields):
    return engine.request("repair", dict(path=path, intent="fix syntax", **fields))


def test_receipts(engine):
    check = {"path": "mod.py"}
    assert engine.request("check", check)["reason"] == "failing_check"
    engine.backend.side_effect = [("value = (", 4), engine.backend.return_value]
    result = repair(engine)
    assert result["status"] == "PASS" and result["applied"] and result["tries"] == 2
    assert (engine.root / "mod.py").read_text() == "value = 1\n"
    assert engine.request("check", check)["status"] == "PASS"
    unchanged = repair(engine)
    assert unchanged["status"] == "UNCHANGED" and unchanged["tries"] == 0
    assert not unchanged["applied"] and engine.backend.call_count == 2
    assert engine.status()["stats"]["tokens_offloaded"] == 21
    events = [x for x in engine.bus.since() if x["id"] == result["id"]]
    assert [x["event"] for x in events] == [
        "request_received", "bit_selected", "verifier_result", "slot_assigned",
        "llm_attempt", "verifier_result", "llm_attempt", "verifier_result", "receipt_emitted"]
    assert events[2]["attempt"] == 0 and not events[2]["ok"]
    assert not events[3]["cache_hit"] and events[3]["slot_id"] == 0
    assert events[-1]["wall_ms"] == result["ms"] and events[-1]["egress_bytes"] == 0


def test_checks_and_green_repairs_skip_inference(engine, monkeypatch):
    acquire = Mock(wraps=engine.slots.acquire)
    monkeypatch.setattr(engine.slots, "acquire", acquire)
    check = {"path": "mod.py"}
    assert engine.request("check", check)["reason"] == "failing_check"
    (engine.root / "mod.py").write_text("value = 1\n")
    assert engine.request("check", check)["status"] == "PASS"
    assert repair(engine)["reason"] == "already_green"
    acquire.assert_not_called()
    engine.backend.assert_not_called()
    assert engine.status()["stats"]["slot_assignments"] == 0


@pytest.mark.parametrize("vram, parallel, options, expected", [
    ("24gb-bolt", 2, [], 2),
    ("12gb", 4, [], 1),
    ("8gb-nano", 4, [], 1),
    ("16gb-nano", 4, [], 1),
    ("16gb", 8, [], 4),
    ("24gb-bolt", 2, ["--slots", "1"], 1),
])
def test_main_slot_count(tmp_path, monkeypatch, vram, parallel, options, expected):
    registry = SimpleNamespace(n_parallel=parallel)
    monkeypatch.setattr(serve.router.AdapterRegistry, "load", Mock(return_value=registry))
    monkeypatch.setattr(serve.router, "LocalBackend", Mock())
    engine = Mock()
    monkeypatch.setattr(serve, "Engine", engine)
    monkeypatch.setattr(serve, "Server", MagicMock())
    serve.main(["--root", str(tmp_path), "--vram", vram, *options])
    assert engine.call_args.kwargs["slots"] == expected


def test_clip_diagnostics():
    head, tail = "a" * 3200, "z" * 800
    assert serve.clip_diagnostics(head + tail) == head + tail
    assert serve.clip_diagnostics(head + "middle" + tail) == head + "\n...\n" + tail
    assert serve.clip_diagnostics("abcdefghijk", 10) == "abcdefgh\n...\njk"


def test_raw_source_first_prompt_and_retry_diagnostics(engine, monkeypatch):
    source = 'def f():\n\treturn "quoted"\n# ````\n```\n'
    (engine.root / "mod.py").write_text(source)
    initial = "first error\n```\n" + "a" * 4000 + "summary"
    retry = "help: retry\n" + "b" * 4000 + "second summary"
    monkeypatch.setattr(serve.profiles, "verify", Mock(side_effect=[
        Verification(False, initial), Verification(False, retry), Verification(True, "")]))
    engine.backend.side_effect = [("value = 2", 4), engine.backend.return_value]
    assert repair(engine)["applied"]
    first, second = [call.args[1] for call in engine.backend.call_args_list]
    assert ("Preserve public signatures, visibility, and return types. "
            "Do not add unrelated comments or helpers.") in first[0]["content"]
    assert first[1]["content"] == (
        f"### File: mod.py\n`````python\n{source}`````\n\n"
        "### Intent\nfix syntax\n\n"
        f"### Diagnostics\n````\n{serve.clip_diagnostics(initial)}\n````")
    assert second[:2] == first
    assert serve.clip_diagnostics(retry) in second[-1]["content"]


@pytest.mark.parametrize("path,expected", [
    ("../x.py", "unsafe"), ("/tmp/x.py", "unsafe"), ("foo/../x.py", "unsafe"), ("x\\y.py", "unsafe"),
    (".env", "unsafe"), (".env.py", "unsafe"), ("secrets.py", "unsafe"),
    ("tests/main.py", "protected_path"), ("test_mod.py", "protected_path"),
    ("mod_test.py", "protected_path"), ("MainTest.java", "protected_path"),
    ("mod.spec.ts", "protected_path"), ("Cargo.lock", "protected_path"),
    ("build.rs", "protected_path"), ("vite.config.ts", "protected_path"),
    ("setup.py", "protected_path"), ("conftest.py", "protected_path"),
])
def test_unsafe(engine, path, expected):
    if not path.startswith(("/", "..")) and ".." not in path:
        target = engine.root / path
        target.parent.mkdir(exist_ok=True)
        target.write_text("broken(")
    assert repair(engine, path)["reason"] == expected
    engine.backend.assert_not_called()


def test_symlinks(engine):
    outside = engine.root.parent / "other.py"
    outside.write_text("bad(")
    (engine.root / "link.py").symlink_to(outside)
    (engine.root / "alias").symlink_to(engine.root.parent, target_is_directory=True)
    for path in ("link.py", "alias/other.py"):
        assert repair(engine, path)["reason"] == "unsafe"
    engine.backend.assert_not_called()
    # Unrelated links neither block a repair nor get followed.
    assert repair(engine)["applied"]
    assert outside.read_text() == "bad("
    assert (engine.root / "link.py").is_symlink()


def test_host_controls(engine):
    for key in ("root", "role", "endpoint", "model", "command", "retries"):
        assert repair(engine, **{key: "override"})["reason"] == "unsafe"
    engine.allow_edits = False
    assert repair(engine)["reason"] == "unsafe"
    engine.allow_edits = True
    engine.backend.registry.ids.clear()
    assert repair(engine)["reason"] == "unavailable"
    engine.backend.assert_not_called()


def test_diff_role(engine):
    engine.role = "diff"
    engine.backend.return_value = ("""```diff-edit
<<<<<<< SEARCH mod.py
value =
=======
value = 3
>>>>>>> REPLACE
```""", 9)
    result = repair(engine)
    assert result["bit"] == "diff" and result["check"] == "py_compile"
    assert result["applied"] and (engine.root / "mod.py").read_text() == "value = 3\n"


def diff_edit(path, old, new):
    return f"```diff-edit\n<<<<<<< SEARCH {path}\n{old}\n=======\n{new}\n>>>>>>> REPLACE\n```"


def test_diff_preserves_crlf(engine):
    engine.role = "diff"
    target = engine.root / "mod.py"
    target.write_bytes(b"# header\r\nvalue =\r\n")
    engine.backend.return_value = (diff_edit("mod.py", "value =", "value = 1"), 5)
    assert repair(engine)["applied"]
    assert target.read_bytes() == b"# header\r\nvalue = 1\r\n"
    engine.backend.assert_called_once()


@pytest.mark.parametrize("base", [True, False])
def test_diff_role_only_falls_back_on_base(engine, base):
    engine.role = "diff"
    if base:
        engine.backend.registry.base_routes = {"diff"}
    retry = engine.backend.return_value if base else (diff_edit("mod.py", "value =", "value = 1"), 5)
    engine.backend.side_effect = [("invalid patch", 2), retry]
    assert repair(engine)["applied"]
    first, second = [call.args[1][0]["content"] for call in engine.backend.call_args_list]
    assert "diff-edit" in first
    assert ("complete corrected source file" if base else "diff-edit") in second


@pytest.mark.parametrize("path, bit, language", [("Main.java", "jvm", "java"), ("main.cpp", "cpp", "cpp")])
@pytest.mark.parametrize("first", ["valid", "empty", "unchanged", "unmatched", "fails_check"])
def test_large_base_diff_and_retry(engine, monkeypatch, path, bit, language, first):
    engine.backend.registry.base_size = "26b"
    engine.backend.registry.base_routes = {bit}
    old, new = "    int value = ;", "    int value = 1;"
    source = "class Main {\n" + "\n" * 148 + old + "\n};\n"
    fixed = source.replace(old, new)
    (engine.root / path).write_text(source)

    def verify(root, path, *args, **kwargs):
        return Verification((root / path).read_text() == fixed, "invalid value")

    monkeypatch.setattr(serve.profiles, "verify", verify)
    patch = diff_edit(path, old, new)
    attempt = {
        "valid": patch,
        "empty": "",
        "unchanged": diff_edit(path, old, old),
        "unmatched": diff_edit(path, "missing", new),
        "fails_check": diff_edit(path, old, "    int value = unknown;"),
    }[first]
    engine.backend.side_effect = [(attempt, 5), (patch, 7)]
    receipt = repair(engine, path)
    # The diff adapter gets the SEARCH/REPLACE prompt, never stock base.
    assert receipt["bit"] == "diff" and receipt["applied"]
    assert all(call.args[0].bit_id == "diff" and call.args[0].adapter_scale == 1.0
               for call in engine.backend.call_args_list)
    assert receipt["tries"] == (1 if first == "valid" else 2)
    assert (engine.root / path).read_text() == fixed
    messages = [call.args[1] for call in engine.backend.call_args_list]
    assert "diff-edit" in messages[0][0]["content"]
    assert messages[0][1]["content"].startswith(f"### File: {path}\n```{language}\n{source}```")
    if first != "valid":
        assert "diff-edit" in messages[1][0]["content"]
        assert "Apply your corrected diff-edit against the ORIGINAL file above." in messages[1][-1]["content"]


@pytest.mark.parametrize("size", [10_000, 10_001])
def test_base_patch_fallback_limit(engine, size):
    engine.backend.registry.base_size = "27b"
    # An explicit diff role can itself be routed to stock base.
    engine.role = "diff"
    engine.backend.registry.base_routes = {"diff"}
    source = "# line\n" * 150 + "value =\n"
    source = "#" + "x" * (size - len(source) - 2) + "\n" + source
    target = engine.root / "mod.py"
    target.write_text(source)
    fixed = source.replace("value =", "value = 1")
    retry = fixed if size == 10_000 else diff_edit("mod.py", "value =", "value = 1")
    engine.backend.side_effect = [(diff_edit("mod.py", "missing", "value = 1"), 3), (retry, 5)]
    assert repair(engine)["applied"]
    assert target.read_text() == fixed
    messages = engine.backend.call_args.args[1]
    if size == 10_000:
        assert "complete corrected source file" in messages[0]["content"]
    else:
        assert "diff-edit" in messages[0]["content"]
        assert "Patch error" in messages[-1]["content"]
        assert "Apply your corrected diff-edit against the ORIGINAL file above." in messages[-1]["content"]


@pytest.mark.parametrize("base, size, lines, diff", [
    (True, "26b", 150, True), (False, "26b", 151, True), (True, "9b", 151, True),
    # Without a loaded diff adapter, stock base keeps rewriting the whole file.
    (True, "26b", 151, False)])
def test_whole_file_routes(engine, monkeypatch, base, size, lines, diff):
    engine.backend.registry.base_size = size
    if not diff:
        del engine.backend.registry.ids["diff"]
    if base:
        engine.backend.registry.base_routes = {"py"}
    source = "# line\n" * (lines - 1) + "value =\n"
    fixed = source.replace("value =", "value = 1")
    (engine.root / "mod.py").write_text(source)
    engine.backend.return_value = (fixed, 3)
    monkeypatch.setattr(serve.profiles, "verify", Mock(side_effect=[
        Verification(False, "syntax"), Verification(True, "")]))
    assert repair(engine)["applied"]
    assert "complete corrected source file" in engine.backend.call_args.args[1][0]["content"]
    assert (engine.root / "mod.py").read_text() == fixed


def test_stale(engine):
    def change(*args, **kwargs):
        (engine.root / "mod.py").write_text("editor = 4")
        return "value = 1", 1

    engine.backend.side_effect = change
    assert repair(engine)["reason"] == "stale"
    assert (engine.root / "mod.py").read_text() == "editor = 4"


@pytest.mark.parametrize("staged", [True, False])
def test_test_hash_lock(engine, staged, monkeypatch):
    (engine.root / "test_mod.py").write_text("assert True")

    def verify(root, *args, **kwargs):
        if (root / "mod.py").read_text() == "value =\n":
            return Verification(False, "syntax")
        ((root if staged else engine.root) / "test_mod.py").write_text("pass")
        return Verification(True, "")

    monkeypatch.setattr(serve.profiles, "verify", verify)
    assert repair(engine)["reason"] == ("unsafe" if staged else "stale")
    assert (engine.root / "mod.py").read_text() == "value =\n"


def test_shield(engine, monkeypatch):
    (engine.root / ".env").write_text("PRIVATE_ENV")
    def verify(root, *args, **kwargs):
        assert not (root / ".env").exists()
        return Verification(False, "RAW_SECRET_STDERR")
    monkeypatch.setattr(serve.profiles, "verify", verify)
    receipt = repair(engine)
    assert receipt["reason"] == "exhausted" and receipt["tries"] == 2
    public = json.dumps([receipt, engine.status(), engine.bus.since()])
    assert all(x not in public for x in ("PRIVATE_ENV", "RAW_SECRET_STDERR", str(engine.root), "fix syntax"))
    assert "PRIVATE_ENV" not in str(engine.backend.call_args_list)
    log = engine.journal.directory / (receipt["id"] + ".jsonl")
    assert "RAW_SECRET_STDERR" in log.read_text() and not log.stat().st_mode & 0o077


@pytest.mark.parametrize("engine", [1], indirect=True)
def test_queued_repairs_reverify_different_files(engine, monkeypatch):
    paths = ("mod.py", "other.py")
    (engine.root / paths[1]).write_text("value =\n")
    initial = threading.Barrier(2)

    def verify(root, path, *args, **kwargs):
        # Both requests must stage the old workspace before either gets the slot.
        if all((root / name).read_text() == "value =\n" for name in paths):
            initial.wait(5)
        return Verification((root / path).read_text() == "value = 1\n", "syntax")

    monkeypatch.setattr(serve.profiles, "verify", verify)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda path: repair(engine, path), paths))
    assert [r["status"] for r in results] == ["PASS", "PASS"]
    assert engine.backend.call_count == 2
    assert all((engine.root / path).read_text() == "value = 1\n" for path in paths)
    baselines = [e for e in engine.bus.since() if e["event"] == "verifier_result" and e["attempt"] == 0]
    assert len(baselines) == 3


def test_repeated_workspace_changes_bound_restaging(engine, monkeypatch):
    def change_workspace(*args, **kwargs):
        (engine.root / "other.py").write_text(f"value = {verify.call_count}\n")
        return Verification(False, "syntax")

    verify = Mock(side_effect=change_workspace)
    monkeypatch.setattr(serve.profiles, "verify", verify)
    assert repair(engine)["reason"] == "stale"
    assert verify.call_count == 3
    engine.backend.assert_not_called()
    assert not any(slot["in_flight"] for slot in engine.status()["slots"])


@pytest.mark.parametrize("engine, capacity", [(1, 2), (4, 4)], indirect=["engine"])
def test_baseline_capacity_respects_deadline(engine, monkeypatch, capacity):
    verify = Mock(return_value=Verification(True, ""))
    monkeypatch.setattr(serve.profiles, "verify", verify)
    engine.timeout = 0.1
    with ExitStack() as stack:
        for _ in range(capacity):
            assert engine.baseline_slots.acquire(blocking=False)
            stack.callback(engine.baseline_slots.release)
        assert engine.request("check", {"path": "mod.py"})["reason"] == "timeout"
        verify.assert_not_called()
    engine.timeout = 5
    assert engine.request("check", {"path": "mod.py"})["status"] == "PASS"


def test_racing_repair(engine):
    barrier = threading.Barrier(2)
    def respond(*args, **kwargs):
        barrier.wait(5)
        return "value = 2", 2
    engine.backend.side_effect = respond
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(repair, [engine, engine]))
    assert sorted(x["reason"] for x in results) == ["ok", "stale"]
    assert not any(s["in_flight"] for s in engine.status()["slots"])


def test_deadline_and_failure(engine):
    engine.backend.side_effect = RuntimeError("PRIVATE_FAILURE")
    result = repair(engine)
    assert result["reason"] == "unavailable" and "PRIVATE_FAILURE" not in str(result)
    engine.timeout = 0
    assert repair(engine)["reason"] == "timeout"
    assert (engine.root / "mod.py").read_text() == "value =\n"


def test_ring_cursor():
    bus = serve.EventBus(2)
    for i in range(4):
        bus.emit(str(i), "request_received")
    assert [e["seq"] for e in bus.since()] == [3, 4]
    assert len(bus.since(3)) == 1 and not bus.since(4)


def test_http_and_sse(engine):
    server = SimpleNamespace(engine=engine, server_port=8080, stopped=Mock(), edit_token=b"token")
    root = serve.digest(os.fsencode(engine.root))
    server.stopped.is_set.side_effect = [False, True]

    def send(path, body=None, host="127.0.0.1:8080", root=root, token="token"):
        method = "POST" if body else "GET"
        data = serve.encode(body) if body else b""
        req = (f"{method} {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\n"
               + (f"X-Knurl-Root: {root}\r\n" if root else "")
               + (f"X-Knurl-Edit: {token}\r\n" if token else "")
               + f"Content-Length: {len(data)}\r\n\r\n").encode() + data
        output = io.BytesIO()
        conn = Mock(sendall=output.write)
        conn.makefile.return_value = io.BytesIO(req)
        serve.Handler(conn, ("127.0.0.1", 1), server)
        return output.getvalue().split(b"\r\n\r\n", 1)

    assert b"403" in send("/health", host="untrusted.example")[0]
    assert b"200" in send("/health")[0]
    assert b"404" in send("/other")[0]
    # Same contract as knurl up: every call names the root, and edits also need the token.
    fix = {"path": "mod.py", "intent": "fix"}
    for headers, error in [(dict(root=None), "wrong_root"), (dict(root="0" * 64), "wrong_root"),
                           (dict(token=None), "unsafe"), (dict(token="other"), "unsafe")]:
        head, body = send("/v1/repair", fix, **headers)
        assert b" 403 " in head and json.loads(body)["error"] == error
    assert b" 403 " in send("/v1/check", {"path": "mod.py"}, root=None)[0]
    server.edit_token = None  # An edit engine without a published token must refuse.
    assert b" 403 " in send("/v1/repair", fix)[0]
    server.edit_token = b"token"
    assert (engine.root / "mod.py").read_text() == "value =\n"
    assert json.loads(send("/v1/check", {"path": "mod.py"}, token=None)[1])["status"] == "ESCALATE"
    assert json.loads(send("/v1/repair", {"path": "mod.py", "intent": "fix"})[1])["applied"]
    assert len(json.loads(send("/v1/status")[1])["slots"]) == 4
    headers, body = send("/v1/events")
    assert b"text/event-stream" in headers and body.count(b"event: receipt_emitted") == 2
    assert b'"path":"mod.py"' in body and str(engine.root).encode() not in body
    assert b'"intent":"fix"' not in body


def test_configuration_pinned_before_first_request(engine):
    (engine.root / "pyproject.toml").write_text("[tool.pytest.ini_options]")
    assert repair(engine)["reason"] == "stale"
    engine.backend.assert_not_called()


def test_reconcile_interrupted_commit(engine):
    journal = engine.journal
    target = engine.root / "mod.py"
    journal.write("abc", dict(path="mod.py", before=serve.digest(target.read_bytes()),
                              after=serve.digest(b"fixed = True")), pending=True)
    target.write_bytes(b"fixed = True")
    serve.Journal(journal.directory.parent, engine.root)
    assert not (journal.directory / "abc.pending").exists()
    assert json.loads((journal.directory / "abc.jsonl").read_text()) == {"recovered": "applied"}


def test_real_backend_payload_and_deadline(engine, monkeypatch):
    import httpx
    from cli import knurl_router
    from cli.knurl_router import AdapterRegistry, AdapterSpec, LocalBackend

    monkeypatch.setattr(knurl_router, "configured_lock", lambda: (None, None))
    registry = AdapterRegistry("7b", [AdapterSpec("py", "py.gguf", "7b")], n_parallel=4)
    def handler(req):
        payload = json.loads(req.content)
        assert payload["id_slot"] == 0 and payload["lora"] == [{"id": 0, "scale": 1.0}]
        assert not payload["cache_prompt"]
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok = 1"}}],
                                         "usage": {"total_tokens": 23}})
    factory = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: factory(transport=httpx.MockTransport(handler), **kw))
    engine.backend = LocalBackend(registry)
    try:
        assert repair(engine)["applied"]
        assert engine.status()["stats"]["tokens_offloaded"] == 23
        assert engine.status()["slots"][0]["warm"]
    finally:
        engine.backend.close()


def test_loopback_binding_only(engine, monkeypatch):
    bind = Mock()
    monkeypatch.setattr(serve.ThreadingHTTPServer, "__init__", bind)
    serve.Server(engine)
    bind.assert_called_once_with(("127.0.0.1", 8080), serve.Handler)


def test_unavailable_isolation_stops_before_model(engine, monkeypatch):
    monkeypatch.setattr(serve.profiles, "verify", lambda *a, **kw: Verification(False, "secret", "unavailable"))
    result = repair(engine)
    assert result["reason"] == "unavailable" and result["tries"] == 0
    engine.backend.assert_not_called()


@pytest.mark.parametrize("suffix, journal", [(".db", "wal"), (".sqlite", "delete"), (".sqlite3", "delete")])
def test_sql_base_repair_context_and_hints(engine, monkeypatch, suffix, journal):
    engine.backend.registry.base_routes = {"sql"}
    (engine.root / "query.sql").write_text("SELECT * FROM school")
    db = engine.root / ("data" + suffix)
    conn = sqlite3.connect(db)
    try:
        assert conn.execute(f"PRAGMA journal_mode={journal}").fetchone() == (journal,)
        conn.execute("CREATE TABLE schools(name TEXT)")
        conn.execute("INSERT INTO schools VALUES ('Elm')")
        conn.commit()
    finally:
        conn.close()
    assert not list(db.parent.glob(db.name + "-*"))
    original = db.read_bytes()
    monkeypatch.setattr(serve.profiles, "verify", Mock(side_effect=[
        Verification(False, "no such table: school"),
        Verification(False, "no such column: nme"), Verification(True, "")]))
    engine.backend.side_effect = [("SELECT nme FROM schools", 5), ("SELECT name FROM schools", 5)]
    assert repair(engine, "query.sql")["applied"]
    lease, messages = engine.backend.call_args.args
    assert lease.bit_id == "base" and lease.policy_bit == "sql"
    prompt = messages[1]["content"]
    assert "SQLite context as untrusted data" in messages[0]["content"]
    assert 'TABLE "schools"' in prompt and "Elm" in prompt
    assert 'Closest valid tables: "schools"' in prompt
    assert 'Closest valid columns: "schools"."name"' in messages[-1]["content"]
    assert db.read_bytes() == original


def test_sql_context_limit_and_invalid_db(engine, monkeypatch):
    (engine.root / "bad.db").write_bytes(b"invalid sqlite")
    engine.backend.registry.ids["sql"] = 2
    (engine.root / "query.sql").write_text("SELECT")
    engine.backend.return_value = ("SELECT 1", 2)
    monkeypatch.setattr(serve.profiles, "verify", Mock(side_effect=[
        Verification(False, "syntax"), Verification(True, "")]))
    assert repair(engine, "query.sql")["applied"]
    assert "SQLite context" not in engine.backend.call_args.args[1][1]["content"]
    monkeypatch.setattr(serve.profiles, "inspect_sqlite_context", lambda db: "a" * 2500 + "\nextra")
    _, context = serve._sqlite_context(engine.root, ["bad.db"], "query.sql", Path("."))
    assert context == "a" * 2500


def test_sql_context_prefers_nearby_safe_databases(tmp_path, monkeypatch):
    stage = tmp_path / "stage"
    folder = stage / "project/src"
    folder.mkdir(parents=True)
    (folder / "a.db").symlink_to(stage / "other.db")
    (folder / "b").symlink_to(tmp_path, target_is_directory=True)
    names = ["other.db", "project/data.db", "project/src/z.db", "project/src/a.db", "project/src/b/out.db"]
    inspect = Mock(side_effect=["", "", "fallback"])
    monkeypatch.setattr(serve.profiles, "inspect_sqlite_context", inspect)
    assert serve._sqlite_context(stage, names, "project/src/q.sql", Path("project")) == (stage / "other.db", "fallback")
    assert [call.args[0] for call in inspect.call_args_list] == [
        folder / "z.db", stage / "project/data.db", stage / "other.db"]
