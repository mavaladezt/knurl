#!/usr/bin/env python3
"""Hard pre-upload anti-overfitting & contamination auditor for Knurl Round 2 bundles.

Enforces Astra's Round 2 gates before any bundle is allowed onto RunPod:
  1. Provenance / Contamination: 0 Exercism / BIRD / HumanEval / MBPP / LCB / CanItEdit leaks across EVERY message.
  2. Exact duplicates: 0 normalized duplicate prompt/answer pairs across train/val.
  3. Structural skeleton repetition: max single normalized skeleton <= 2.0%, top-10 <= 12.0%.
  4. Family balance & train/val disjointness: max single family <= 5.0%, 0 train/val family overlap.
  5. Context survival & supervised-token balance: 100% chats <= 4096 est. tokens (or exact tokenizer),
     top-5% longest answers cannot dominate > 25% of supervised tokens.
  6. Answer length / SQL alias concentration: warns/fails if any 1-letter SQL alias > 25% of queries
     or if answer p50/p90 drifts outside 0.75-1.35x matched stock reference (when --stock-ref is provided).
"""

from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
import math
import re
import sys
import tarfile
from pathlib import Path

FORBIDDEN_SUBSTRINGS = (
    "exercism",
    "california_schools",
    "card_games",
    "codebase_community",
    "debit_card_specializing",
    "european_football_2",
    "student_club",
    "thrombosis_prediction",
    "toxicology",
    "formula_1",
    "humaneval",
    "mbpp",
    "canitedit",
    "livecodebench",
)

SQL_KW = {
    "SELECT", "FROM", "WHERE", "JOIN", "INNER", "LEFT", "RIGHT", "OUTER", "CROSS",
    "ON", "GROUP", "BY", "HAVING", "ORDER", "ASC", "DESC", "LIMIT", "OFFSET",
    "AS", "AND", "OR", "NOT", "IN", "IS", "NULL", "CASE", "WHEN", "THEN", "ELSE",
    "END", "DISTINCT", "UNION", "ALL", "WITH", "RECURSIVE", "OVER", "PARTITION",
    "COUNT", "SUM", "AVG", "MIN", "MAX", "COALESCE", "NULLIF", "CAST", "ROUND",
    "STRFTIME", "SUBSTR", "BETWEEN", "LIKE", "EXISTS", "INSERT", "INTO", "VALUES",
    "UPDATE", "SET", "DELETE", "CREATE", "TABLE", "INDEX", "TRIGGER", "PRAGMA",
    "RETURNING", "CONFLICT", "DO", "NOTHING", "INTEGER", "TEXT", "REAL", "NUMERIC",
}


def load_bundle(path: Path) -> tuple[list[dict], list[dict]]:
    train_rows, val_rows = [], []
    if path.suffix == ".gz" or path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r:gz") as tf:
            for m in tf.getmembers():
                if not m.isfile() or not m.name.endswith(".jsonl"):
                    continue
                rows = [json.loads(line) for line in tf.extractfile(m) if line.strip()]
                if "train" in m.name:
                    train_rows.extend(rows)
                elif "val" in m.name:
                    val_rows.extend(rows)
    else:
        raise ValueError(f"Expected .tar.gz bundle, got {path}")
    return train_rows, val_rows


def strip_fences(text: str) -> str:
    m = re.findall(r"```[a-zA-Z0-9_+-]*\n(.*?)```", text, flags=re.S)
    return "\n".join(m).strip() if m else text.strip()


def normalize_skeleton(ans: str, kind: str) -> str:
    code = strip_fences(ans)
    if kind == "agent":
        # Preserve tool names, argument keys, and normalized code-edit structure
        # (generic string masking collapses every JSON tool call into `{STR: STR}`).
        parts = []
        for blk in re.findall(r"<tool_call>(.*?)</tool_call>", code, flags=re.S):
            try:
                obj = json.loads(blk)
                tname = str(obj.get("name", "?"))
                args = obj.get("arguments") or {}
                if isinstance(args, str):
                    args = json.loads(args)
                akeys = ",".join(sorted(args.keys())) if isinstance(args, dict) else ""
                sig = f"{tname}({akeys})"
                if isinstance(args, dict):
                    edit_txt = args.get("new_string") or args.get("new") or args.get("content") or args.get("code") or ""
                    if not edit_txt and isinstance(args.get("edits"), list):
                        edit_txt = " | ".join(
                            str(e.get("newText", ""))
                            for e in args["edits"]
                            if isinstance(e, dict) and e.get("newText") is not None
                        )
                    if not edit_txt and isinstance(args.get("command"), str):
                        edit_txt = args["command"]
                    if isinstance(edit_txt, str) and edit_txt.strip():
                        enorm = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', "STR", edit_txt)
                        enorm = re.sub(r"\b\d+(?:\.\d+)?\b", "NUM", enorm)
                        enorm = re.sub(r"\b[a-z_][a-zA-Z0-9_]{2,}\b", "id", enorm)
                        enorm = re.sub(r"\s+", " ", enorm).strip()[:80]
                        sig += f":{enorm}"
                parts.append(sig)
            except Exception:
                parts.append("MALFORMED")
        tail = re.sub(r"<tool_call>.*?</tool_call>", "", code, flags=re.S).strip()
        if tail:
            tnorm = re.sub(r"`[^`]+`", "`ID`", tail)
            tnorm = re.sub(r"\s+", " ", tnorm)[:80]
            parts.append("FINAL:" + tnorm)
        if parts:
            return " -> ".join(parts)[:360]
    if kind == "reviewer":
        # The schema is fixed. Generic string masking erases the entire
        # diagnosis, including boundary witnesses and the category.
        try:
            review = json.loads(code)
            reason = " ".join(review["reason"].casefold().split())
            reason = re.sub(r"`[a-z_]\w*`", "ID", reason)
            return json.dumps([review["verdict"], review["category"], review["line"], reason])
        except (ValueError, KeyError, TypeError, AttributeError):
            pass  # Apply generic normalization to malformed answers.
    if kind == "sql":
        # Normalize literals & identifiers while keeping SQL structural keywords + clause shape
        s = re.sub(r"'[^']*'", "'STR'", code)
        s = re.sub(r'"[^"]+"|`[^`]+`', "IDENT", s)
        s = re.sub(r"\b\d+(?:\.\d+)?\b", "NUM", s)
        toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[(),=<>!+\-*/;.]", s)
        norm = [t.upper() if t.upper() in SQL_KW else ("ID" if re.match(r"^[A-Za-z_]", t) else t) for t in toks]
        return " ".join(norm)
    if kind == "python":
        try:
            tree = ast.parse(code)
            return " ".join(type(node).__name__ for node in ast.walk(tree))
        except SyntaxError:
            pass
    if kind == "diff":
        # Distinguish protocol + actual edited code structure (not just SEARCH/REPLACE delimiters)
        proto = "whole"
        if "<<<<<<< SEARCH" in code:
            proto = "sr"
        elif "@@" in code and ("--- " in code or "+++ " in code):
            proto = "udiff"
        # Extract meaningful changed/replacement lines and normalize identifiers/literals
        lines = []
        in_rep = False
        for ln in code.splitlines():
            if proto == "sr":
                if ln.startswith("======="):
                    in_rep = True
                    lines.append("REP")
                    continue
                if ln.startswith(">>>>>>>"):
                    in_rep = False
                    continue
                if in_rep and ln.strip():
                    lines.append(ln.strip())
            elif proto == "udiff":
                if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---")):
                    lines.append(ln[0] + ln[1:].strip())
            else:
                if ln.strip():
                    lines.append(ln.strip())
        body = " ".join(lines[:40])
        body = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', "STR", body)
        body = re.sub(r"\b\d+(?:\.\d+)?\b", "NUM", body)
        body = re.sub(r"\b[a-z_][a-zA-Z0-9_]{2,}\b", "id", body)
        body = re.sub(r"\s+", " ", body)
        return f"{proto}:{body[:260]}"
    # Generic code skeleton (Rust/TS/Go/Zig/Cpp/JVM/Agent): keep structural keywords & punctuation
    s = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', "STR", code)
    s = re.sub(r"\b\d+(?:\.\d+)?\b", "NUM", s)
    s = re.sub(r"\b[a-z_][a-zA-Z0-9_]{2,}\b", "id", s)
    s = re.sub(r"\s+", " ", s)
    return s[:300]


def extract_sql_aliases(ans: str) -> list[str]:
    code = strip_fences(ans)
    aliases = re.findall(r"\b(?:FROM|JOIN)\s+(?:[\"`]?[A-Za-z_][A-Za-z0-9_\s\-]*[\"`]?)\s+(?:AS\s+)?([a-zA-Z][a-zA-Z0-9_]*)\b", code, flags=re.I)
    return [a.lower() for a in aliases if a.upper() not in SQL_KW]


def shannon_entropy(counter: collections.Counter) -> float:
    tot = sum(counter.values())
    if tot == 0:
        return 0.0
    return -sum((c / tot) * math.log2(c / tot) for c in counter.values() if c > 0)


def percentile(sorted_vals: list[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(len(sorted_vals) * q))
    return float(sorted_vals[idx])


def audit_bundle(
    bundle_path: Path,
    kind: str,
    strict: bool = True,
    stock_ref: Path | None = None,
    *,
    max_tool_only_pct: float = 2.0,
    max_tool_only_top10_pct: float = 12.0,
) -> int:
    train, val = load_bundle(bundle_path)
    failures: list[str] = []
    warnings: list[str] = []

    print(f"=== AUDIT: {bundle_path.name} (kind={kind}) | train={len(train)} val={len(val)} ===")
    if not train or not val:
        failures.append(f"Missing train ({len(train)}) or val ({len(val)}) rows")

    # 1. Contamination across EVERY message (train + val)
    contam_hits = collections.Counter()
    for split, rows in (("train", train), ("val", val)):
        for r in rows:
            blob = json.dumps(r.get("messages", [])).lower()
            for tok in FORBIDDEN_SUBSTRINGS:
                if tok in blob:
                    contam_hits[f"{split}:{tok}"] += 1
    if contam_hits:
        failures.append(f"Contamination hits across messages: {dict(contam_hits)}")

    # 2. Exact normalized duplicates (train + cross train/val)
    seen_train = set()
    dup_train = 0
    for r in train:
        h = hashlib.sha256(re.sub(r"\s+", " ", json.dumps(r["messages"])).encode()).hexdigest()
        if h in seen_train:
            dup_train += 1
        seen_train.add(h)
    dup_cross = 0
    for r in val:
        h = hashlib.sha256(re.sub(r"\s+", " ", json.dumps(r["messages"])).encode()).hexdigest()
        if h in seen_train:
            dup_cross += 1
    if dup_train > 0 or dup_cross > 0:
        failures.append(f"Duplicate rows: within_train={dup_train}, train_val_overlap={dup_cross}")

    # 3. Structural skeleton repetition (train)
    skel_c = collections.Counter()
    tool_only_c = collections.Counter()
    unmasked_err_turns = 0
    for r in train:
        msgs = r["messages"]
        if kind == "agent":
            for i, m in enumerate(msgs):
                if m.get("role") == "assistant" and m.get("weight", 1) != 0:
                    if i + 1 < len(msgs) and msgs[i + 1].get("role") == "tool":
                        tout = str(msgs[i + 1].get("content", ""))
                        if tout.startswith(("Error:", "Denied:")):
                            unmasked_err_turns += 1
            ans = "\n".join(m["content"] for m in msgs if m.get("role") == "assistant")
            tool_only = "\n".join(
                f"<tool_call>{b}</tool_call>"
                for m in msgs if m.get("role") == "assistant"
                for b in re.findall(r"<tool_call>(.*?)</tool_call>", m.get("content", ""), flags=re.S)
            )
            if tool_only:
                tool_only_c[normalize_skeleton(tool_only, kind)] += 1
        else:
            ans = msgs[-1]["content"]
        skel_c[normalize_skeleton(ans, kind)] += 1
    if kind == "agent" and unmasked_err_turns > 0:
        failures.append(f"Positively supervised error turns: {unmasked_err_turns} assistant turns with weight!=0 led to Error:/Denied:")
    if kind == "agent" and tool_only_c:
        tc_max = 100.0 * tool_only_c.most_common(1)[0][1] / max(1, len(train))
        tc_top10 = 100.0 * sum(c for _, c in tool_only_c.most_common(10)) / max(1, len(train))
        print(f"  tool-calls-only skeletons: unique={len(tool_only_c)} max={tc_max:.1f}% top10={tc_top10:.1f}%")
        if tc_max > max_tool_only_pct:
            failures.append(f"Tool-only skeleton collapse: largest={tc_max:.1f}% > {max_tool_only_pct:.1f}% gate")
        if tc_top10 > max_tool_only_top10_pct:
            failures.append(f"Tool-only skeleton concentration: top-10={tc_top10:.1f}% > {max_tool_only_top10_pct:.1f}% gate")
    max_skel_cnt = skel_c.most_common(1)[0][1] if skel_c else 0
    top10_skel_cnt = sum(c for _, c in skel_c.most_common(10))
    max_skel_pct = 100.0 * max_skel_cnt / max(1, len(train))
    top10_skel_pct = 100.0 * top10_skel_cnt / max(1, len(train))
    if max_skel_pct > 2.0:
        failures.append(f"Skeleton collapse: largest skeleton = {max_skel_pct:.1f}% ({max_skel_cnt}/{len(train)}) > 2.0% gate")
    if top10_skel_pct > 12.0:
        failures.append(f"Skeleton concentration: top-10 skeletons = {top10_skel_pct:.1f}% > 12.0% gate")

    # 4. Family balance & train/val disjointness
    tr_fam = collections.Counter(str(r.get("family") or r.get("family_id") or r.get("domain") or r.get("problem_family") or "") for r in train)
    va_fam = collections.Counter(str(r.get("family") or r.get("family_id") or r.get("domain") or r.get("problem_family") or "") for r in val)
    tr_fam.pop("", None)
    va_fam.pop("", None)
    fam_overlap = set(tr_fam) & set(va_fam)
    if fam_overlap:
        failures.append(f"Train/val family overlap: {len(fam_overlap)} shared ({sorted(fam_overlap)[:5]})")
    if tr_fam:
        top_fam, top_fam_cnt = tr_fam.most_common(1)[0]
        top_fam_pct = 100.0 * top_fam_cnt / max(1, len(train))
        if top_fam_pct > 5.0:
            failures.append(f"Family imbalance: '{top_fam}' = {top_fam_pct:.1f}% > 5.0% gate")
    else:
        warnings.append("No family/domain metadata field found on train rows")

    # 5. Context survival (conservative 3.0 chars/tok upper bound -> 12,288 chars = 4096 tok) & supervised-token balance
    chat_chars = sorted(sum(len(m.get("content", "")) for m in r["messages"]) for r in train)
    if kind == "agent":
        ans_chars = sorted(
            sum(len(m.get("content", "")) for m in r["messages"] if m.get("role") == "assistant" and m.get("weight", 1) != 0)
            for r in train
        )
    else:
        ans_chars = sorted(len(r["messages"][-1].get("content", "")) for r in train)
    overlong_est = sum(1 for c in chat_chars if c > 12288)
    tot_ans_chars = sum(ans_chars)
    top5_ans_share = 100.0 * sum(ans_chars[int(len(ans_chars) * 0.95):]) / max(1, tot_ans_chars)
    if overlong_est > 0:
        failures.append(f"Context risk: {overlong_est} train rows > 12,288 chars (~4096 tok)")
    if top5_ans_share > 30.0:
        warnings.append(f"Supervised-token skew: top 5% longest answers hold {top5_ans_share:.1f}% of supervised chars")

    # 6. SQL alias concentration check
    alias_info = ""
    if kind == "sql":
        alias_c = collections.Counter()
        for r in train:
            for a in extract_sql_aliases(r["messages"][-1]["content"]):
                alias_c[a] += 1
        ent = shannon_entropy(alias_c)
        top_a = alias_c.most_common(5)
        tot_a = sum(alias_c.values())
        max_a_pct = 100.0 * (top_a[0][1] / tot_a) if top_a and tot_a else 0.0
        alias_info = f" | sql_alias_ent={ent:.2f} top={top_a[:4]} ({max_a_pct:.1f}% max)"
        if max_a_pct > 18.0:
            failures.append(f"SQL alias concentration: '{top_a[0][0]}' = {max_a_pct:.1f}% of all table aliases (>18% gate)")

    # 7. Optional stock-reference answer-length ratio check
    if stock_ref and stock_ref.is_file():
        s_rows = [json.loads(l) for l in stock_ref.read_text().splitlines() if l.strip()]
        s_lens = sorted(len(r["messages"][-1]["content"]) for r in s_rows)
        r50 = percentile(ans_chars, 0.5) / max(1.0, percentile(s_lens, 0.5))
        r90 = percentile(ans_chars, 0.9) / max(1.0, percentile(s_lens, 0.9))
        print(f"  stock-length ratios: p50={r50:.2f}x p90={r90:.2f}x (gate: 0.75-1.35x)")
        if not (0.75 <= r50 <= 1.35) or not (0.75 <= r90 <= 1.35):
            failures.append(f"Answer length drift vs stock: p50={r50:.2f}x, p90={r90:.2f}x outside [0.75, 1.35]")

    sys_cnt = len({r["messages"][0]["content"] for r in train if r["messages"][0]["role"] == "system"})
    print(
        f"  skeletons: unique={len(skel_c)} max={max_skel_pct:.1f}% top10={top10_skel_pct:.1f}% | "
        f"sys_prompts={sys_cnt} | ans_p50={int(percentile(ans_chars, 0.5))} p90={int(percentile(ans_chars, 0.9))} | "
        f"max_chat={chat_chars[-1]} | top5%_ans_share={top5_ans_share:.1f}%{alias_info}"
    )
    for w in warnings:
        print(f"  [WARN] {w}")
    for f in failures:
        print(f"  [FAIL] {f}")
    verdict = "PASS" if not failures else "FAIL"
    print(f"  => VERDICT: {verdict}\n")
    return 0 if (not failures or not strict) else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--kind", choices=("sql", "python", "rust", "ts", "go", "zig", "cpp", "jvm", "diff", "testgen", "reviewer", "agent"), required=True)
    ap.add_argument("--stock-ref", type=Path, default=None)
    ap.add_argument("--warn-only", action="store_true")
    args = ap.parse_args()
    sys.exit(audit_bundle(args.bundle, args.kind, strict=not args.warn_only, stock_ref=args.stock_ref))


if __name__ == "__main__":
    main()
