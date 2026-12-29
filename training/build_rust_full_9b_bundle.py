"""Build a structurally decontaminated standalone Rust bundle for Qwen3.5-9B (Astra-audited).

Fixes all pre-training audit findings:
1. Fail-closed on missing eval files; reads broken_code, reference_solution, test_code,
   broken_files, reference_files, prompt.
2. Exact hash AND alpha-renamed structural token-shape decontamination across every
   message in every row (0 exact and 0 structural template clones).
3. Drops broken regex greenfield stubs; deduplicates mined real-crate solutions.
4. Balanced ~22-25% multi-file coverage alongside hard patterns, parametric, RLVR, and
   multiturn rows (train WITHOUT --supervise-all-assistant-turns so failed Turn-1
   attempts in multiturn rows remain masked!).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import tarfile
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
V1_BUNDLE = REPO_ROOT / "dist/knurl_v1_unified_bundle.tar.gz"
RUST_V12_BUNDLE = REPO_ROOT / "dist/knurl_rust_v1_2_bundle.tar.gz"
OUT_BUNDLE = REPO_ROOT / "dist/knurl_rust_full_9b_bundle.tar.gz"
OUT_SUMMARY = REPO_ROOT / "data/rust_full_9b_summary.json"
EVAL_FILES = [
    REPO_ROOT / "data/eval_rust_v1.jsonl",
    REPO_ROOT / "data/eval_rust_v2.jsonl",
    REPO_ROOT / "data/eval_rust_multifile_v1.jsonl",
    REPO_ROOT / "data/eval_humaneval_rust.jsonl",
]
FENCE_RE = re.compile(r"```(?:rust|rs)?\s*\n(.*?)```", re.DOTALL)


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def code_hash(text: str) -> str:
    return hashlib.sha256(norm(text).encode("utf-8")).hexdigest()


def structural_shape(code: str) -> str:
    """Alpha-rename identifiers and string literals to catch structural template clones."""
    x = re.sub(r"//[^\n]*", "", code or "")
    x = re.sub(r'"[^"\n]*"', '"S"', x)
    mapping: dict[str, str] = {}
    toks = []
    for w in re.findall(r"\w+|[^\s\w]", x):
        if w.isidentifier():
            toks.append(mapping.setdefault(w, f"I{len(mapping)}"))
        else:
            toks.append(w)
    return " ".join(toks)


def extract_eval_fingerprints() -> tuple[set[str], set[str], set[str]]:
    task_ids: set[str] = set()
    code_hashes: set[str] = set()
    shapes: set[str] = set()
    for p in EVAL_FILES:
        if not p.exists():
            raise FileNotFoundError(f"FAIL-CLOSED: required eval file missing: {p}")
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            for k in ("task_id", "name", "id"):
                if r.get(k):
                    task_ids.add(str(r[k]))
            for k in ("broken_code", "reference_solution", "test_code", "prompt", "tests"):
                val = r.get(k)
                if isinstance(val, str) and len(val.strip()) > 40:
                    code_hashes.add(code_hash(val))
                    sh = structural_shape(val)
                    if len(sh.split()) > 30:
                        shapes.add(sh)
            for fk in ("files", "broken_files", "reference_files"):
                fmap = r.get(fk)
                if isinstance(fmap, dict):
                    for v in fmap.values():
                        if isinstance(v, str) and len(v.strip()) > 40:
                            code_hashes.add(code_hash(v))
                            sh = structural_shape(v)
                            if len(sh.split()) > 30:
                                shapes.add(sh)
    return task_ids, code_hashes, shapes


def load_tar_jsonl(tar_path: Path, member: str) -> list[dict]:
    with tarfile.open(tar_path, "r:gz") as tf:
        f = tf.extractfile(member)
        assert f is not None, f"Missing {member} in {tar_path}"
        return [json.loads(line) for line in f if line.strip()]


def is_clean(row: dict, eval_tids: set[str], eval_hashes: set[str], eval_shapes: set[str]) -> bool:
    if str(row.get("task_id", "")) in eval_tids:
        return False
    full_txt = json.dumps(row.get("messages", []))
    if "exercism" in full_txt.lower():
        return False
    for m in row.get("messages", []):
        content = m.get("content", "")
        for block in FENCE_RE.findall(content):
            if len(block.strip()) > 40:
                if code_hash(block) in eval_hashes:
                    return False
                sh = structural_shape(block)
                if len(sh.split()) > 30 and sh in eval_shapes:
                    return False
    return True


def cap_by_family(rows: list[dict], max_per_family: int, target: int, rng: random.Random) -> list[dict]:
    shuffled = list(rows)
    rng.shuffle(shuffled)
    counts: Counter[str] = Counter()
    out: list[dict] = []
    for r in shuffled:
        fam = str(r.get("family_id") or r.get("source") or r.get("task_id") or "")
        if counts[fam] >= max_per_family:
            continue
        counts[fam] += 1
        out.append(r)
        if len(out) >= target:
            break
    return out


def main() -> None:
    rng = random.Random(20261221)
    eval_tids, eval_hashes, eval_shapes = extract_eval_fingerprints()

    v1_train = load_tar_jsonl(V1_BUNDLE, "knurl/data/sft_train.jsonl")
    v1_val = load_tar_jsonl(V1_BUNDLE, "knurl/data/sft_val.jsonl")
    v12_train = load_tar_jsonl(RUST_V12_BUNDLE, "rust_v1_2_train.jsonl")
    v12_val = load_tar_jsonl(RUST_V12_BUNDLE, "rust_v1_2_val.jsonl")

    # Pre-filter ALL candidate pools for exact + structural cleanliness BEFORE balancing
    def clean_pool(pool: list[dict]) -> tuple[list[dict], int]:
        kept, dropped = [], 0
        for r in pool:
            if is_clean(r, eval_tids, eval_hashes, eval_shapes):
                kept.append(r)
            else:
                dropped += 1
        return kept, dropped

    v1_train_clean, d1 = clean_pool(v1_train)
    v1_val_clean, d2 = clean_pool(v1_val)
    v12_train_clean, d3 = clean_pool(v12_train)
    v12_val_clean, d4 = clean_pool(v12_val)

    # Deduplicate mined real-crate rows by normalized final answer so no solution repeats excessively
    mined_raw = [r for r in v1_train_clean if str(r.get("source", "")).startswith("mined:")]
    rng.shuffle(mined_raw)
    mined_dedup: list[dict] = []
    seen_mined_ans: set[str] = set()
    for r in mined_raw:
        ah = code_hash(r["messages"][-1]["content"])
        if ah in seen_mined_ans:
            continue
        seen_mined_ans.add(ah)
        mined_dedup.append(r)

    mf_disjoint = [r for r in v1_train_clean if r.get("source") == "knurl_multifile_v2_disjoint"]
    mf_p2 = [r for r in v1_train_clean if r.get("source") == "phase2_multifile_train_v1"]
    multiturn = [r for r in v1_train_clean if str(r.get("source", "")).startswith("multiturn_protocol:")]
    rlvr = [r for r in v1_train_clean if r.get("source") == "rlvr_pool_v1"]
    param = [r for r in v1_train_clean if r.get("source") in ("parametric_train", "parametric_train_v2")]
    hard_11 = [r for r in v12_train_clean if r.get("source_file") == "train_rust_v1_1_hard.jsonl"]
    hard_12 = [r for r in v12_train_clean if r.get("source_file") == "train_rust_v1_2_extra.jsonl"]

    # Balanced standalone mix (~1,900 rows, ~24% multifile, 0 broken greenfield stubs)
    selected: list[dict] = []
    selected.extend(cap_by_family(mf_disjoint, 80, 320, rng))
    selected.extend(cap_by_family(mf_p2, 80, 160, rng))
    selected.extend(mined_dedup[:220])
    selected.extend(cap_by_family(multiturn, 12, 180, rng))
    selected.extend(cap_by_family(rlvr, 12, 180, rng))
    selected.extend(cap_by_family(param, 10, 320, rng))
    selected.extend(cap_by_family(hard_11, 10, 260, rng))
    selected.extend(cap_by_family(hard_12, 10, 200, rng))

    seen_msg_hashes: set[str] = set()
    clean_train: list[dict] = []
    for r in selected:
        mh = hashlib.sha256(json.dumps(r["messages"], sort_keys=True).encode()).hexdigest()
        if mh in seen_msg_hashes:
            continue
        seen_msg_hashes.add(mh)
        clean_train.append(r)

    clean_val: list[dict] = []
    for r in (v1_val_clean[:90] + v12_val_clean[:30]):
        mh = hashlib.sha256(json.dumps(r["messages"], sort_keys=True).encode()).hexdigest()
        if mh in seen_msg_hashes:
            continue
        seen_msg_hashes.add(mh)
        clean_val.append(r)

    rng.shuffle(clean_train)
    rng.shuffle(clean_val)

    # Independent post-build verification count (not hardcoded)
    post_hits = sum(
        0 if is_clean(r, eval_tids, eval_hashes, eval_shapes) else 1
        for r in (clean_train + clean_val)
    )
    assert post_hits == 0, f"FAIL-CLOSED: {post_hits} overlaps survived post-build audit"

    def bucket_label(r: dict) -> str:
        s = str(r.get("source") or r.get("source_file") or "unknown")
        if s.startswith("mined:"):
            return "mined_real_crates"
        if s.startswith("multiturn_protocol:"):
            return "multiturn_repair"
        return s

    summary = {
        "bundle": OUT_BUNDLE.name,
        "train_rows": len(clean_train),
        "val_rows": len(clean_val),
        "quarantined_pre_balance": {"v1_train": d1, "v1_val": d2, "v12_train": d3, "v12_val": d4},
        "train_by_bucket": dict(Counter(bucket_label(r) for r in clean_train).most_common()),
        "val_by_bucket": dict(Counter(bucket_label(r) for r in clean_val).most_common()),
        "eval_suites_audited": [p.name for p in EVAL_FILES],
        "post_build_overlap_count": post_hits,
    }

    tmp_dir = REPO_ROOT / "data/_rust_full_9b_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tr_p = tmp_dir / "rust_full_9b_train.jsonl"
    va_p = tmp_dir / "rust_full_9b_val.jsonl"
    sm_p = tmp_dir / "rust_full_9b_summary.json"
    tr_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in clean_train) + "\n", encoding="utf-8")
    va_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in clean_val) + "\n", encoding="utf-8")
    sm_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    with tarfile.open(OUT_BUNDLE, "w:gz") as tf:
        tf.add(tr_p, arcname="rust_full_9b_train.jsonl")
        tf.add(va_p, arcname="rust_full_9b_val.jsonl")
        tf.add(sm_p, arcname="rust_full_9b_summary.json")

    for p in (tr_p, va_p, sm_p):
        p.unlink()
    tmp_dir.rmdir()
    print(json.dumps(summary, indent=2))
    print(f"Wrote: {OUT_BUNDLE} ({OUT_BUNDLE.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
