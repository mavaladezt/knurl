"""Unit tests for Phase 0 SQLite value grounding, Turn-2 fuzzy column repair, Python AST guard, and Pro 27B reasoning caps."""
import sqlite3
from pathlib import Path

import pytest

from cli.knurl_profiles import (
    check_python_ast_guard,
    format_sql_repair_diagnostic,
    generation_policy,
    inspect_sqlite_context,
)


def _make_sample_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "schools.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE schools (
            "CDSCode" TEXT PRIMARY KEY,
            "School Name" TEXT NOT NULL,
            "StatusType" TEXT
        );
        CREATE TABLE frpm (
            "CDSCode" TEXT,
            "Percent (%) Eligible Free" REAL,
            FOREIGN KEY ("CDSCode") REFERENCES schools("CDSCode")
        );
        CREATE TABLE notes (
            "CDSCode" TEXT REFERENCES schools,
            "Memo" TEXT
        );
        INSERT INTO schools VALUES ('01100170000000', 'Alameda High', 'Active');
        INSERT INTO schools VALUES ('01100170000001', 'Bayview Charter', 'Closed');
        INSERT INTO frpm VALUES ('01100170000000', 0.42);
        """
    )
    conn.commit()
    conn.close()
    return db_path


def test_inspect_sqlite_context_includes_quoted_cols_fks_and_enums(tmp_path: Path):
    db_path = _make_sample_db(tmp_path)
    ctx = inspect_sqlite_context(db_path)
    assert 'TABLE "schools":' in ctx
    assert '"School Name"' in ctx
    assert "enum: ['Active', 'Closed']" in ctx or "enum: ['Closed', 'Active']" in ctx
    assert 'FK "CDSCode" -> "schools"."CDSCode"' in ctx
    assert "01100170000000" in ctx


def test_format_sql_repair_diagnostic_fuzzy_matches_columns_and_tables(tmp_path: Path):
    db_path = _make_sample_db(tmp_path)
    hint_col = format_sql_repair_diagnostic("no such column: SchoolName", db_path)
    assert '"schools"."School Name"' in hint_col
    hint_tbl = format_sql_repair_diagnostic("no such table: school", db_path)
    assert '"schools"' in hint_tbl


def test_check_python_ast_guard_catches_syntax_and_dropped_methods():
    orig = "class Svc:\n    def keep(self): return 1\n    def helper(self): return 2\ndef top(): return 3\n"
    assert check_python_ast_guard(orig, orig) is None
    err_syn = check_python_ast_guard(orig, "def broken(:\n")
    assert err_syn and "SyntaxError" in err_syn
    err_drop = check_python_ast_guard(orig, "class Svc:\n    def keep(self): return 1\ndef top(): return 3\n")
    assert err_drop and "Svc.helper" in err_drop


def test_generation_policy_pro_27b_caps():
    assert generation_policy("sql", base_size="27b").reasoning_budget == 128
    assert generation_policy("diff", base_size="27b").reasoning_budget == 128
    assert generation_policy("py", base_size="27b").reasoning_budget == 128
    assert generation_policy("hermes", base_size="27b").reasoning_budget == 64
    assert generation_policy("testgen", base_size="27b").reasoning_budget == 0
    assert generation_policy("py", mode="algorithmic", base_size="27b").reasoning_budget == 512
    assert generation_policy("rattle", base_size="27b").reasoning_budget == 0
    # 9B default remains unchanged
    assert generation_policy("py").reasoning_budget == 0


def test_27b_serve_cmd_flags(tmp_path: Path, monkeypatch):
    from cli.knurl_router import AdapterSpec, build_multi_lora_serve_cmd, resolve_vram_preset

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("KNURL_WEIGHT_LOCK", raising=False)
    # The unshipped Pro tier has no public preset.
    with pytest.raises(ValueError, match="Unknown VRAM preset"):
        resolve_vram_preset("24gb-pro")

    base = tmp_path / "Qwen3.5-27B-Q4_K_M.gguf"
    lora = tmp_path / "Knurl-Py-Qwen35-27B-lora.gguf"
    base.write_bytes(b"gguf")
    lora.write_bytes(b"lora")
    cmd = build_multi_lora_serve_cmd(
        base,
        [AdapterSpec("py", lora, "27b")],
        kv_unified=True,
        fit=True,
        spec_type="ngram-mod",
        spec_draft_n_max=16,
    )
    assert "--kv-unified" in cmd
    assert "--fit" in cmd and "on" in cmd
    assert "--spec-type" in cmd and "ngram-mod" in cmd
    assert "--spec-draft-n-max" in cmd and "16" in cmd


def test_local_backend_passes_base_size_27b_to_generation_policy(tmp_path: Path, monkeypatch):
    from cli.knurl_router import AdapterRegistry, AdapterSpec, BitSlotManager, LocalBackend

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("KNURL_WEIGHT_LOCK", raising=False)
    lora = tmp_path / "Knurl-Py-Qwen35-27B-lora.gguf"
    lora.write_bytes(b"lora")
    reg = AdapterRegistry("27b", [AdapterSpec("py", lora, "27b")], n_parallel=1)
    backend = LocalBackend(reg, port=18999)
    captured: dict = {}

    class _FakeResp:
        def raise_for_status(self): ...
        def json(self):
            return {
                "id_slot": 0,
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"total_tokens": 12},
                "timings": {"cache_n": 0, "prompt_ms": 1.0, "prompt_n": 6, "predicted_n": 6},
            }

    def _fake_post(url, json=None, **kwargs):
        captured["payload"] = json
        return _FakeResp()

    monkeypatch.setattr(backend.client, "post", _fake_post)
    mgr = BitSlotManager(1)
    with mgr.acquire(tmp_path, "py", 1.0, 5.0, mode="default") as lease:
        backend(lease, [{"role": "user", "content": "fix"}])
    backend.close()
    assert captured["payload"]["reasoning_budget_tokens"] == 128
    assert captured["payload"]["chat_template_kwargs"] == {"enable_thinking": True}
