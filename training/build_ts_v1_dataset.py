"""Build and leakage-audit the Knurl TypeScript v1.0 SFT training bundle (`dist/knurl_ts_v1_bundle.tar.gz`).

Enforces strict Knurl v1.0 data hygiene:
  1. Family-disjoint train / val split (`0` shared family_id, `0` shared root_task_id, `0` verbatim duplicates).
  2. Fail-closed leakage audit against BOTH locked eval suites:
       - `data/eval_ts_v1.jsonl` (105 single-file tasks)
       - `data/eval_ts_multifile_v1.jsonl` (30 multi-file projects)
     Checks BOTH exact code matches AND normalized structural skeletons (stripping comments,
     string/number literals, identifiers, and whitespace).
  3. Generates single-turn + 2-turn compiler/anti-cheat feedback traces matching the exact
     `eval/run_ts_eval.py` and `eval/run_ts_multifile_eval.py` prompts.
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

from eval.run_ts_eval import TS_SYSTEM_PROMPT, build_ts_feedback_message
from eval.run_ts_multifile_eval import TS_MF_SYSTEM_PROMPT
from verifier.ts_sandbox import strip_ts_tokens

EVAL_SINGLE = REPO_ROOT / "data" / "eval_ts_v1.jsonl"
EVAL_MULTI = REPO_ROOT / "data" / "eval_ts_multifile_v1.jsonl"
TRAIN_SINGLE = REPO_ROOT / "data" / "train_ts_single_v1.jsonl"
TRAIN_MULTI = REPO_ROOT / "data" / "train_ts_multifile_v1.jsonl"

OUT_TRAIN = REPO_ROOT / "data" / "sft_ts_v1_train.jsonl"
OUT_VAL = REPO_ROOT / "data" / "sft_ts_v1_val.jsonl"
OUT_SUMMARY = REPO_ROOT / "data" / "ts_v1_summary.json"
OUT_BUNDLE = REPO_ROOT / "dist" / "knurl_ts_v1_bundle.tar.gz"

TS_KEYWORDS = {
    "export", "import", "from", "type", "interface", "class", "extends", "implements",
    "function", "const", "let", "var", "return", "if", "else", "for", "of", "in", "while",
    "switch", "case", "default", "break", "continue", "try", "catch", "finally", "throw",
    "new", "async", "await", "readonly", "public", "private", "protected", "static",
    "abstract", "as", "is", "asserts", "satisfies", "keyof", "typeof", "instanceof",
    "string", "number", "boolean", "unknown", "never", "void", "null", "undefined",
    "object", "symbol", "bigint", "true", "false", "this", "super", "declare", "unique",
}


def _norm_exact(code: str) -> str:
    return re.sub(r"\s+", " ", code.strip())


def _skeleton(code: str) -> str:
    """Normalize TypeScript code to a structural skeleton (identifiers/literals masked)."""
    cleaned = strip_ts_tokens(code, strip_comments=True, strip_strings=True)
    cleaned = re.sub(r'"[^"]*"|\'[^\']*\'|`[^`]*`', "STR", cleaned)
    cleaned = re.sub(r"\b\d+(?:\.\d+)?n?\b", "NUM", cleaned)

    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        return tok if tok in TS_KEYWORDS else "ID"

    cleaned = re.sub(r"\b[A-Za-z_$][A-Za-z0-9_$]*\b", _repl, cleaned)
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


def _format_single_user(t: dict[str, Any]) -> str:
    extra_block = ""
    if t.get("extra_files"):
        parts = []
        for path, content in sorted(t["extra_files"].items()):
            parts.append(f"### Supporting module `src/{path}` (read-only)\n```ts\n{content.strip()}\n```")
        extra_block = "\n\n" + "\n\n".join(parts)
    return (
        f"Fix the following TypeScript module (`src/solution.ts`) so that it compiles cleanly under "
        f"`tsc --strict --noUncheckedIndexedAccess` and passes all unit tests.{extra_block}\n\n"
        f"### Current `src/solution.ts`\n```ts\n{t['broken_code'].strip()}\n```\n\n"
        f"### TypeScript compiler output (`tsc --noEmit`)\n```\n{t['compiler_error'].strip()}\n```\n\n"
        f"Return the complete corrected `src/solution.ts` inside a single ```ts code block."
    )


def _format_single_assistant(code: str) -> str:
    return f"```ts\n{code.strip()}\n```"


def _format_mf_user(t: dict[str, Any]) -> str:
    files_blob = []
    for path, content in sorted(t["broken_files"].items()):
        files_blob.append(f"<<<FILE: {path}>>>\n```ts\n{content.strip()}\n```")
    return (
        "Fix the TypeScript compilation errors across this multi-file project.\n\n"
        + "\n\n".join(files_blob)
        + f"\n\n### TypeScript compiler output (`tsc --noEmit`)\n```\n{t['compiler_error'].strip()}\n```\n\n"
        "Return each modified file in full using `<<<FILE: src/path.ts>>>` headers (no extra prose)."
    )


def _format_mf_assistant(ref_files: dict[str, str], broken_files: dict[str, str]) -> str:
    blocks = []
    for path in sorted(ref_files.keys()):
        # Emit all changed files (or all files if <= 2 changed)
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
        joined_b = "\n".join(e["broken_files"][k] for k in sorted(e["broken_files"]))
        joined_r = "\n".join(e["reference_files"][k] for k in sorted(e["reference_files"]))
        eval_mf_crate_exact.add(_hash(_norm_exact(joined_b)))
        eval_mf_crate_exact.add(_hash(_norm_exact(joined_r)))
        eval_mf_crate_skel.add(_hash(_skeleton(joined_b)))
        eval_mf_crate_skel.add(_hash(_skeleton(joined_r)))
        for body in e["reference_files"].values():
            eval_mf_file_skel.add(_hash(_skeleton(body)))

    sf_exact_hits: list[str] = []
    sf_skel_hits: list[str] = []
    for t in single_train:
        if _hash(_norm_exact(t["broken_code"])) in eval_sf_exact or _hash(_norm_exact(t["reference_solution"])) in eval_sf_exact:
            sf_exact_hits.append(t["task_id"])
        if _hash(_skeleton(t["broken_code"])) in eval_sf_skel or _hash(_skeleton(t["reference_solution"])) in eval_sf_skel:
            sf_skel_hits.append(t["task_id"])

    mf_exact_hits: list[str] = []
    mf_crate_skel_hits: list[str] = []
    mf_file_skel_hits: list[str] = []
    for t in multi_train:
        joined_b = "\n".join(t["broken_files"][k] for k in sorted(t["broken_files"]))
        joined_r = "\n".join(t["reference_files"][k] for k in sorted(t["reference_files"]))
        if _hash(_norm_exact(joined_b)) in eval_mf_crate_exact or _hash(_norm_exact(joined_r)) in eval_mf_crate_exact:
            mf_exact_hits.append(t["task_id"])
        if _hash(_skeleton(joined_b)) in eval_mf_crate_skel or _hash(_skeleton(joined_r)) in eval_mf_crate_skel:
            mf_crate_skel_hits.append(t["task_id"])
        for path, body in t["reference_files"].items():
            # Only check changed files against eval file skeletons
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

    if len(eval_sf) != 105 or len(eval_mf) != 30:
        print(
            f"FAIL-CLOSED: Expected 105 single-file and 30 multi-file locked eval tasks, "
            f"got {len(eval_sf)} and {len(eval_mf)}."
        )
        sys.exit(1)

    if not train_sf or not train_mf:
        print("ERROR: Missing training source JSONLs. Run data/generate_train_ts_v1.py first.")
        sys.exit(1)

    audit = _audit_leakage(train_sf, train_mf, eval_sf, eval_mf)
    print("=== Leakage Audit ===")
    print(json.dumps(audit, indent=2))
    if (
        audit["single_exact_overlaps"] > 0
        or audit["single_skeleton_overlaps"] > 0
        or audit["multi_exact_overlaps"] > 0
        or audit["multi_crate_skeleton_overlaps"] > 0
        or audit["multi_changed_file_skeleton_overlaps"] > 0
    ):
        print("FAIL-CLOSED: Detected eval leakage! Aborting bundle creation.")
        sys.exit(1)

    # Family-disjoint train / val split
    sf_families = sorted({t["family_id"] for t in train_sf})
    mf_families = sorted({t["family_id"] for t in train_mf})
    rng.shuffle(sf_families)
    rng.shuffle(mf_families)

    val_sf_fams = set(sf_families[:3])   # 3 held-out single-file families (~48 unique tasks)
    val_mf_fams = set(mf_families[:2])   # 2 held-out multi-file families (~32 unique projects)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []

    def _emit_single(t: dict[str, Any], is_val: bool) -> None:
        base_msgs = [
            {"role": "system", "content": TS_SYSTEM_PROMPT},
            {"role": "user", "content": _format_single_user(t)},
            {"role": "assistant", "content": _format_single_assistant(t["reference_solution"])},
        ]
        row1 = {
            "task_id": t["task_id"],
            "root_task_id": t["task_id"],
            "family_id": t["family_id"],
            "category": t["category"],
            "kind": "single_turn",
            "messages": base_msgs,
        }
        if is_val:
            val_rows.append(row1)
            return

        # Train: add single-turn example (weighted x2 for core categories) + 2-turn recovery traces
        train_rows.append(row1)
        if t["category"] in ("nullability", "async_errors", "advanced_types"):
            train_rows.append(dict(row1, task_id=f"{t['task_id']}_rep"))

        # Synthetic 2-turn recovery trace using exact eval/run_ts_eval.py feedback format
        if t.get("turn1_mistake") and t.get("turn1_feedback"):
            raw_fb = t["turn1_feedback"].strip()
            if raw_fb.startswith("Anti-cheat violations:"):
                viols = [v.strip() for v in raw_fb.split(":", 1)[1].split(",") if v.strip()]
                fb_dict = {
                    "format_valid": True,
                    "extract_error": "",
                    "anti_cheat_triggered": True,
                    "anti_cheat_violations": viols,
                    "compile_pass": False,
                    "check_stderr": "",
                    "test_output": "",
                }
            else:
                fb_dict = {
                    "format_valid": True,
                    "extract_error": "",
                    "anti_cheat_triggered": False,
                    "anti_cheat_violations": [],
                    "compile_pass": False,
                    "check_stderr": raw_fb,
                    "test_output": "",
                }
            mt_msgs = [
                {"role": "system", "content": TS_SYSTEM_PROMPT},
                {"role": "user", "content": _format_single_user(t)},
                {"role": "assistant", "content": _format_single_assistant(t["turn1_mistake"])},
                {"role": "user", "content": build_ts_feedback_message(fb_dict)},
                {"role": "assistant", "content": _format_single_assistant(t["reference_solution"])},
            ]
            train_rows.append({
                "task_id": f"{t['task_id']}_mt_ac",
                "root_task_id": t["task_id"],
                "family_id": t["family_id"],
                "category": t["category"],
                "kind": "two_turn_recovery",
                "messages": mt_msgs,
            })
        else:
            # 2-turn compiler feedback trace using exact eval/run_ts_eval.py feedback format
            fb_dict = {
                "format_valid": True,
                "extract_error": "",
                "anti_cheat_triggered": False,
                "anti_cheat_violations": [],
                "compile_pass": False,
                "check_stderr": t["compiler_error"].strip(),
                "test_output": "",
            }
            mt_msgs = [
                {"role": "system", "content": TS_SYSTEM_PROMPT},
                {"role": "user", "content": _format_single_user(t)},
                {"role": "assistant", "content": _format_single_assistant(t["broken_code"])},
                {"role": "user", "content": build_ts_feedback_message(fb_dict)},
                {"role": "assistant", "content": _format_single_assistant(t["reference_solution"])},
            ]
            train_rows.append({
                "task_id": f"{t['task_id']}_mt_tsc",
                "root_task_id": t["task_id"],
                "family_id": t["family_id"],
                "category": t["category"],
                "kind": "two_turn_recovery",
                "messages": mt_msgs,
            })

    for t in train_sf:
        _emit_single(t, is_val=(t["family_id"] in val_sf_fams))

    for t in train_mf:
        is_val = t["family_id"] in val_mf_fams
        row = {
            "task_id": t["task_id"],
            "root_task_id": t["task_id"],
            "family_id": t["family_id"],
            "category": t["category"],
            "kind": "multifile",
            "messages": [
                {"role": "system", "content": TS_MF_SYSTEM_PROMPT},
                {"role": "user", "content": _format_mf_user(t)},
                {"role": "assistant", "content": _format_mf_assistant(t["reference_files"], t["broken_files"])},
            ],
        }
        if is_val:
            val_rows.append(row)
        else:
            # Upweight multi-file projects x3 (matching Rust v1.0 multi-file mastery ratio)
            train_rows.append(row)
            train_rows.append(dict(row, task_id=f"{t['task_id']}_rep1"))
            train_rows.append(dict(row, task_id=f"{t['task_id']}_rep2"))

    # Final integrity assertions: 0 shared families, 0 shared root IDs, 0 verbatim train/val duplicates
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
        tar.add(OUT_TRAIN, arcname="sft_ts_v1_train.jsonl")
        tar.add(OUT_VAL, arcname="sft_ts_v1_val.jsonl")
        tar.add(OUT_SUMMARY, arcname="ts_v1_summary.json")

    print("\n=== Knurl-TS v1.0 Dataset Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"Bundle written: {OUT_BUNDLE} ({OUT_BUNDLE.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
