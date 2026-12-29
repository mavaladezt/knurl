"""Build and leakage-audit the Knurl Go v1.0 SFT training bundle (`dist/knurl_go_v1_bundle.tar.gz`).

Enforces strict Knurl v1.0 data hygiene (including all Codex P1 checks from TS audit):
  1. Fail-closed check requiring exact locked eval counts (`50` single-file, `12` multi-package).
  2. Fail-closed exact + normalized textual skeleton leakage audit against BOTH locked Go eval suites.
  3. Reuses exact `build_go_initial_messages`, `build_go_feedback_message`, and `build_go_mf_messages`
     from the production eval runners (100% prompt parity).
  4. Family-disjoint train / val split (`0` shared family_id, `0` shared root_task_id, `0` verbatim duplicates).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.run_go_eval import GO_SYSTEM_PROMPT, build_go_feedback_message, build_go_initial_messages
from eval.run_go_multifile_eval import GO_MF_SYSTEM_PROMPT, build_go_mf_messages
from verifier.go_multifile_sandbox import GoMultiFileTask
from verifier.go_sandbox import GoTask, strip_go_tokens

EVAL_SINGLE = REPO_ROOT / "data" / "eval_go_v1.jsonl"
EVAL_MULTI = REPO_ROOT / "data" / "eval_go_multifile_v1.jsonl"
TRAIN_SINGLE = REPO_ROOT / "data" / "train_go_single_v1.jsonl"
TRAIN_MULTI = REPO_ROOT / "data" / "train_go_multifile_v1.jsonl"

OUT_TRAIN = REPO_ROOT / "data" / "sft_go_v1_train.jsonl"
OUT_VAL = REPO_ROOT / "data" / "sft_go_v1_val.jsonl"
OUT_SUMMARY = REPO_ROOT / "data" / "go_v1_summary.json"
OUT_BUNDLE = REPO_ROOT / "dist" / "knurl_go_v1_bundle.tar.gz"

GO_KEYWORDS = {
    "break", "default", "func", "interface", "select", "case", "defer", "go", "map",
    "struct", "chan", "else", "goto", "package", "switch", "const", "fallthrough",
    "if", "range", "type", "continue", "for", "import", "return", "var",
    "any", "comparable", "string", "int", "int32", "int64", "float64", "bool",
    "byte", "error", "nil", "true", "false", "make", "len", "cap", "append", "copy", "close",
}


def _norm_exact(code: str) -> str:
    return re.sub(r"\s+", " ", code.strip())


def _skeleton(code: str) -> str:
    cleaned = strip_go_tokens(code, strip_comments=True, strip_strings=True)
    cleaned = re.sub(r'"[^"]*"|`[^`]*`|\'[^\']*\'', "STR", cleaned)
    cleaned = re.sub(r"\b\d+(?:\.\d+)?\b", "NUM", cleaned)

    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        return tok if tok in GO_KEYWORDS else "ID"

    cleaned = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", _repl, cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _hash(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _format_single_assistant(code: str) -> str:
    return f"```go\n{code.strip()}\n```"


def _format_mf_assistant(ref_files: dict[str, str], broken_files: dict[str, str]) -> str:
    blocks = []
    for path in sorted(ref_files.keys()):
        if ref_files[path].strip() != broken_files.get(path, "").strip():
            blocks.append(f"<<<FILE: {path}>>>\n{ref_files[path].strip()}")
    if not blocks:
        for path in sorted(ref_files.keys()):
            blocks.append(f"<<<FILE: {path}>>>\n{ref_files[path].strip()}")
    return "\n\n".join(blocks)


def _audit_leakage(
    single_train: list[dict[str, Any]],
    multi_train: list[dict[str, Any]],
    eval_single: list[dict[str, Any]],
    eval_multi: list[dict[str, Any]],
) -> dict[str, Any]:
    eval_sf_exact = set()
    eval_sf_skel = set()
    for e in eval_single:
        eval_sf_exact.add(_hash(_norm_exact(e["broken_code"])))
        eval_sf_exact.add(_hash(_norm_exact(e["reference_solution"])))
        eval_sf_skel.add(_hash(_skeleton(e["broken_code"])))
        eval_sf_skel.add(_hash(_skeleton(e["reference_solution"])))

    eval_mf_crate_exact = set()
    eval_mf_crate_skel = set()
    eval_mf_file_skel = set()
    for e in eval_multi:
        jb = "\n".join(e["broken_files"][k] for k in sorted(e["broken_files"]))
        jr = "\n".join(e["reference_files"][k] for k in sorted(e["reference_files"]))
        eval_mf_crate_exact.add(_hash(_norm_exact(jb)))
        eval_mf_crate_exact.add(_hash(_norm_exact(jr)))
        eval_mf_crate_skel.add(_hash(_skeleton(jb)))
        eval_mf_crate_skel.add(_hash(_skeleton(jr)))
        for body in e["reference_files"].values():
            eval_mf_file_skel.add(_hash(_skeleton(body)))

    sf_exact_hits = [
        t["task_id"] for t in single_train
        if _hash(_norm_exact(t["broken_code"])) in eval_sf_exact
        or _hash(_norm_exact(t["reference_solution"])) in eval_sf_exact
    ]
    sf_skel_hits = [
        t["task_id"] for t in single_train
        if _hash(_skeleton(t["broken_code"])) in eval_sf_skel
        or _hash(_skeleton(t["reference_solution"])) in eval_sf_skel
    ]

    mf_exact_hits: list[str] = []
    mf_crate_skel_hits: list[str] = []
    mf_file_skel_hits: list[str] = []
    for t in multi_train:
        jb = "\n".join(t["broken_files"][k] for k in sorted(t["broken_files"]))
        jr = "\n".join(t["reference_files"][k] for k in sorted(t["reference_files"]))
        if _hash(_norm_exact(jb)) in eval_mf_crate_exact or _hash(_norm_exact(jr)) in eval_mf_crate_exact:
            mf_exact_hits.append(t["task_id"])
        if _hash(_skeleton(jb)) in eval_mf_crate_skel or _hash(_skeleton(jr)) in eval_mf_crate_skel:
            mf_crate_skel_hits.append(t["task_id"])
        for path, body in t["reference_files"].items():
            if body.strip() != t["broken_files"].get(path, "").strip():
                if _hash(_skeleton(body)) in eval_mf_file_skel:
                    mf_file_skel_hits.append(f"{t['task_id']}:{path}")

    return {
        "eval_single_count": len(eval_single),
        "eval_multi_count": len(eval_multi),
        "single_exact_overlaps": len(sf_exact_hits),
        "single_skeleton_overlaps": len(sf_skel_hits),
        "single_skeleton_hit_ids": sf_skel_hits[:20],
        "multi_exact_overlaps": len(mf_exact_hits),
        "multi_crate_skeleton_overlaps": len(mf_crate_skel_hits),
        "multi_changed_file_skeleton_overlaps": len(mf_file_skel_hits),
        "multi_file_hit_ids": mf_file_skel_hits[:20],
    }


def main() -> None:
    rng = random.Random(20261220)
    eval_sf = _load_jsonl(EVAL_SINGLE)
    eval_mf = _load_jsonl(EVAL_MULTI)
    train_sf = _load_jsonl(TRAIN_SINGLE)
    train_mf = _load_jsonl(TRAIN_MULTI)

    if len(eval_sf) != 50 or len(eval_mf) != 12:
        print(
            f"FAIL-CLOSED: Expected 50 single-file and 12 multi-package locked Go eval tasks, "
            f"got {len(eval_sf)} and {len(eval_mf)}."
        )
        sys.exit(1)

    if not train_sf or not train_mf:
        print("ERROR: Missing Go training source JSONLs. Run data/generate_train_go_v1.py first.")
        sys.exit(1)

    audit = _audit_leakage(train_sf, train_mf, eval_sf, eval_mf)
    print("=== Go Leakage Audit ===")
    print(json.dumps(audit, indent=2))
    if (
        audit["single_exact_overlaps"] > 0
        or audit["single_skeleton_overlaps"] > 0
        or audit["multi_exact_overlaps"] > 0
        or audit["multi_crate_skeleton_overlaps"] > 0
        or audit["multi_changed_file_skeleton_overlaps"] > 0
    ):
        print("FAIL-CLOSED: Detected Go eval leakage! Aborting bundle creation.")
        sys.exit(1)

    sf_families = sorted({t["family_id"] for t in train_sf})
    mf_families = sorted({t["family_id"] for t in train_mf})
    rng.shuffle(sf_families)
    rng.shuffle(mf_families)

    val_sf_fams = set(sf_families[:2])   # 2 held-out single-file families (32 tasks)
    val_mf_fams = set(mf_families[:1])   # 1 held-out multi-package family (16 projects)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []

    for t in train_sf:
        is_val = t["family_id"] in val_sf_fams
        go_task = GoTask.from_dict(t)
        init_msgs = build_go_initial_messages(go_task)
        assert init_msgs[0]["content"] == GO_SYSTEM_PROMPT
        row1 = {
            "task_id": t["task_id"],
            "root_task_id": t["task_id"],
            "family_id": t["family_id"],
            "category": t["category"],
            "kind": "single_turn",
            "messages": init_msgs + [{"role": "assistant", "content": _format_single_assistant(t["reference_solution"])}],
        }
        if is_val:
            val_rows.append(row1)
            continue

        train_rows.append(row1)
        if t["category"] in ("errors_wrapping", "generics_constraints"):
            train_rows.append(dict(row1, task_id=f"{t['task_id']}_rep"))

        # 2-turn feedback trace reusing exact eval/run_go_eval.py feedback builder & real failing stage
        compiled_ok = bool(t.get("broken_compile_pass", False))
        diag = t["compiler_error"].strip()[:2400]
        fb_dict = {
            "format_valid": True,
            "extract_error": "",
            "anti_cheat_triggered": False,
            "anti_cheat_violations": [],
            "compile_pass": compiled_ok,
            "check_stderr": "" if compiled_ok else diag,
            "test_output": diag if compiled_ok else "",
        }
        mt_msgs = init_msgs + [
            {"role": "assistant", "content": _format_single_assistant(t["broken_code"])},
            {"role": "user", "content": build_go_feedback_message(fb_dict)},
            {"role": "assistant", "content": _format_single_assistant(t["reference_solution"])},
        ]
        train_rows.append({
            "task_id": f"{t['task_id']}_mt",
            "root_task_id": t["task_id"],
            "family_id": t["family_id"],
            "category": t["category"],
            "kind": "two_turn_recovery",
            "messages": mt_msgs,
        })

    for t in train_mf:
        is_val = t["family_id"] in val_mf_fams
        mf_task = GoMultiFileTask.from_dict(t)
        init_msgs = build_go_mf_messages(mf_task)
        assert init_msgs[0]["content"] == GO_MF_SYSTEM_PROMPT
        row = {
            "task_id": t["task_id"],
            "root_task_id": t["task_id"],
            "family_id": t["family_id"],
            "category": t["category"],
            "kind": "multifile",
            "messages": init_msgs + [
                {"role": "assistant", "content": _format_mf_assistant(t["reference_files"], t["broken_files"])}
            ],
        }
        if is_val:
            val_rows.append(row)
        else:
            train_rows.append(row)
            train_rows.append(dict(row, task_id=f"{t['task_id']}_rep1"))
            train_rows.append(dict(row, task_id=f"{t['task_id']}_rep2"))

    tr_fams = {r["family_id"] for r in train_rows}
    va_fams = {r["family_id"] for r in val_rows}
    tr_roots = {r["root_task_id"] for r in train_rows}
    va_roots = {r["root_task_id"] for r in val_rows}
    tr_msgs = {_hash(json.dumps(r["messages"], sort_keys=True)) for r in train_rows}
    va_msgs = {_hash(json.dumps(r["messages"], sort_keys=True)) for r in val_rows}

    assert tr_fams.isdisjoint(va_fams), f"Shared families: {tr_fams & va_fams}"
    assert tr_roots.isdisjoint(va_roots), f"Shared roots: {tr_roots & va_roots}"
    assert tr_msgs.isdisjoint(va_msgs), "Verbatim duplicate found between train and val!"
    assert len(va_msgs) == len(val_rows), "Duplicate row inside val!"

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    OUT_TRAIN.parent.mkdir(parents=True, exist_ok=True)
    OUT_BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_TRAIN, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r) + "\n")
    with open(OUT_VAL, "w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r) + "\n")

    summary = {
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_unique_families": len(tr_fams),
        "val_unique_families": len(va_fams),
        "val_single_families": sorted(val_sf_fams),
        "val_multi_families": sorted(val_mf_fams),
        "train_by_kind": dict(Counter(r["kind"] for r in train_rows)),
        "val_by_kind": dict(Counter(r["kind"] for r in val_rows)),
        "train_by_category": dict(Counter(r["category"] for r in train_rows)),
        "shared_families": 0,
        "shared_root_ids": 0,
        "verbatim_train_val_overlaps": 0,
        "leakage_audit": audit,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    with tarfile.open(OUT_BUNDLE, "w:gz") as tar:
        tar.add(OUT_TRAIN, arcname="sft_go_v1_train.jsonl")
        tar.add(OUT_VAL, arcname="sft_go_v1_val.jsonl")
        tar.add(OUT_SUMMARY, arcname="go_v1_summary.json")

    print("\n=== Knurl-Go v1.0 Dataset Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"Bundle written: {OUT_BUNDLE} ({OUT_BUNDLE.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
