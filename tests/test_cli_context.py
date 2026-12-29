import shlex
import sys
from unittest.mock import MagicMock, Mock

import pytest

from cli import knurl_fix as fix
from cli import knurl_mcp as mcp


def write(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("target,source,dependency,signature", [
    ("src/lib.rs", "mod api;", "src/api/mod.rs", "pub trait Api"),
    ("src/main.rs", "use crate::net::api::Item;", "src/net/api.rs", "pub struct Item"),
    ("src/lib.rs", "pub mod api;", "src/api.rs", "pub async fn call(x: i32) -> i32"),
    ("main.ts", "import { Api } from './api';", "api.ts", "export interface Api"),
    ("src/main.tsx", 'import type { Api } from "../api";', "api/index.ts", "export type Api ="),
    ("main.go", "package app", "api.go", "func (a Api) Call() int"),
    ("a/main.py", "from . import api", "a/api.py", "class Api"),
    ("a/main.py", "from .api import call", "a/api.py", "def call(x: int) -> int"),
    ("a/main.py", "import api as a\nbroken(", "api.py", "async def call()"),
    ("main.cpp", '#include "api.hpp"', "include/api.hpp", "struct Api"),
    ("main.zig", 'const a = @import("api.zig");', "api.zig", "pub fn call() void"),
])
def test_direct_dependencies(tmp_path, target, source, dependency, signature):
    write(tmp_path, target, source)
    package = "package app\n" if target.endswith(".go") else ""
    body = ": return implementation" if target.endswith(".py") else " { implementation }"
    dep = write(tmp_path, dependency, package + signature + body)
    write(tmp_path, "other" + dep.suffix, "package foreign\nUNRELATED")
    context = fix.build_sliced_repo_context(target, "", tmp_path)
    assert dependency in context and "implementation" in context
    assert "UNRELATED" not in context and target not in context
    dep.write_text(dep.read_text() + "\n" * 122)
    context = fix.build_sliced_repo_context(target, "", tmp_path)
    assert signature in context and "implementation" not in context


def test_diagnostics_priority_dedup_and_budget(tmp_path):
    target = write(tmp_path, "src/lib.rs", "mod other;\nmod api;")
    api = write(tmp_path, "src/api.rs", "fn private() {}\n" * 121)
    write(tmp_path, "src/other.rs", "pub fn other() {}\n" + "x" * 20000)
    error = f"--> src/lib.rs:1:2\n ::: {api}:5:4\n src/api.rs:7"
    context = fix.build_sliced_repo_context(target, error, tmp_path)
    assert context.count("src/api.rs") == 1 and "src/lib.rs" not in context
    assert context.index("private") < context.index("src/other.rs")
    assert len(context) == 18000
    for budget in (0, 1, 90, 130, 300):
        assert len(fix.build_sliced_repo_context(target, error, tmp_path, budget)) <= budget


def test_skeleton_boundary_and_multiline(tmp_path):
    target = write(tmp_path, "lib.rs", "mod api;")
    dep = write(tmp_path, "api.rs", "pub fn call(\nx: u8,\n) -> u8 { x }\n" + "fn hidden() {}\n" * 117)
    assert "hidden" in fix.build_sliced_repo_context(target, "", tmp_path)
    dep.write_text(dep.read_text() + "fn extra() {}\n")
    context = fix.build_sliced_repo_context(target, "", tmp_path)
    assert "pub fn call( x: u8, ) -> u8" in context
    assert "hidden" not in context and "{ x }" not in context


def test_confinement_and_exclusions(tmp_path):
    root = tmp_path / "project"
    names = ["../outside.h", ".env", ".env.local.h", "sign.key", "credentials_local.h",
             "tests/api.h", "a_test.go", "test_a.py", "a.spec.ts", "__tests__/api.js",
             "a.test.tsx", "src/tests.rs", "conftest.py", "WidgetTest.cpp"]
    for name in names:
        write(root, name, "PRIVATE")
    for alias, dest in [("escape.h", "../outside.h"), ("alias.h", "tests/api.h"),
                        ("key.h", "sign.key"), ("loop.h", "loop.h")]:
        (root / alias).symlink_to(dest)
        names.append(alias)
    target = write(root, "main.cpp", "\n".join(f'#include "{n}"' for n in names))
    diagnostics = "\n".join(f"{n}:1:2" for n in names)
    assert fix.build_sliced_repo_context(target, diagnostics, root) == ""
    assert fix.build_sliced_repo_context("../outside.h", "main.cpp", root) == ""


@pytest.mark.parametrize("enabled", [False, True])
def test_payload(monkeypatch, enabled):
    client = MagicMock()
    monkeypatch.setattr(fix.httpx, "Client", client)
    post = client.return_value.__enter__.return_value.post
    post.return_value.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
    options = {"cache_prompt": True} if enabled else {}
    fix.request_model_fix([], base_url="http://localhost/v1", model="model", **options)
    payload = post.call_args.kwargs["json"]
    if enabled:
        assert payload["cache_prompt"] is True
    else:
        assert "cache_prompt" not in payload


def test_sticky_retry(tmp_path, monkeypatch):
    write(tmp_path, "Cargo.toml", "[package]")
    target = write(tmp_path, "src/lib.rs", "mod api;")
    dep = write(tmp_path, "src/api.rs", "pub struct Api;")
    monkeypatch.setattr(fix, "run_cargo_check", lambda _: fix.CargoCheckResult(False, "first", [target]))
    model = Mock(return_value=("```rust\nmod api;\npub fn f() {}\n```", 1, 2, 2))
    monkeypatch.setattr(fix, "request_model_fix", model)

    def verify(*args, **kwargs):
        dep.write_text("CHANGED")
        return False, False, None, None, "second"

    monkeypatch.setattr(fix, "verify_candidate_in_disposable_workspace", verify)
    ok, attempts = fix.fix_crate(tmp_path, base_url="local", model="test", max_iters=2, cache_prompt=True)
    assert not ok and len(attempts) == 2
    first, second = [call.args[0] for call in model.call_args_list]
    assert len(first) == 2 and second[:2] == first
    assert first[1]["content"].index("pub struct Api") < first[1]["content"].index("### Cargo.toml")
    assert "second" in second[-1]["content"] and second[-2]["role"] == "assistant"
    assert all(call.kwargs["cache_prompt"] for call in model.call_args_list)


@pytest.mark.parametrize("mode", ["serve-cmd", "--print-server-cmd"])
def test_server_command(monkeypatch, capsys, mode):
    monkeypatch.setattr(sys, "argv", ["knurl", mode, "--model", "a b.gguf", "--ctx", "65536",
                                      "--kv", "q4_0", "--speculative-lookup", "--lora", "x y.gguf"])
    fix.main()
    args = shlex.split(capsys.readouterr().out)
    assert args[:5] == ["llama-server", "-m", "a b.gguf", "--ctx-size", "65536"]
    assert args[-2:] == ["--lora", "x y.gguf"]
    for key, value in [("--rope-scaling", "yarn"), ("--rope-scale", "2"), ("--flash-attn", "on"),
                       ("--spec-type", "ngram-simple"), ("--cache-type-k", "q4_0"), ("--cache-type-v", "q4_0")]:
        assert args[args.index(key) + 1] == value


@pytest.mark.parametrize("ctx", [16384, 32768])
def test_draft(ctx):
    cmd = fix.build_llama_server_cmd("model", ctx=ctx, draft_model="draft")
    assert cmd[-4:] == ["-md", "draft", "--spec-draft-n-max", "12"]
    assert "--rope-scaling" not in cmd and cmd.count("q8_0") == 2
    with pytest.raises(ValueError):
        fix.build_llama_server_cmd("model", ctx=8192)


@pytest.mark.parametrize("flag", ["--llama-server", "--cache-prompt"])
def test_cli_forwarding(monkeypatch, flag):
    repair = Mock(return_value=(True, []))
    monkeypatch.setattr(fix, "fix_crate", repair)
    monkeypatch.setattr(sys, "argv", ["knurl", ".", flag, "--context-budget-chars", "0"])
    fix.main()
    assert repair.call_args.kwargs["cache_prompt"] is True
    assert repair.call_args.kwargs["context_budget_chars"] == 0


def test_mcp_options(tmp_path, monkeypatch):
    write(tmp_path, "Cargo.toml", "")
    monkeypatch.setattr(mcp, "_ALLOWED_ROOTS", [tmp_path])
    monkeypatch.delenv("KNURL_ALLOW_REMOTE_ENDPOINT", raising=False)
    repair = Mock(return_value=(True, []))
    monkeypatch.setattr(mcp, "fix_crate", repair)
    args = dict(crate_dir=str(tmp_path), context_budget_chars=321, cache_prompt=True,
                base_url="http://localhost/v1")
    mcp._tool_fix_crate(args)
    assert repair.call_args.kwargs["context_budget_chars"] == 321
    assert repair.call_args.kwargs["cache_prompt"] is True
    for invalid in [dict(context_budget_chars=-1), dict(cache_prompt="false"),
                    dict(base_url="https://remote.example"), dict(file="../outside.rs")]:
        with pytest.raises((ValueError, PermissionError)):
            mcp._tool_fix_crate(args | invalid)
    repair.assert_called_once()


def test_grouped_rust_use_and_comments(tmp_path):
    target = write(tmp_path, "lib.rs", "// use crate::ignored::X;\nuse crate::{one::A, two::B};")
    for name in ("one", "two", "ignored"):
        write(tmp_path, name + ".rs", "pub struct Item;")
    context = fix.build_sliced_repo_context(target, "", tmp_path)
    assert "one.rs" in context and "two.rs" in context and "ignored.rs" not in context


def test_inline_signatures():
    assert fix._public_signatures("export const run = (x: number) => hidden(x)", ".ts") == "export const run = (x: number)"
    assert fix._public_signatures("def run(x: int): return {'hidden': x}", ".py") == "def run(x: int)"
    assert fix._public_signatures("pub const Item = struct { hidden: u8 };", ".zig") == "pub const Item = struct"
