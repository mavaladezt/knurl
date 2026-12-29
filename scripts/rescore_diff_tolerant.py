#!/usr/bin/env python3
"""Offline strict-vs-tolerant Diff rescorer across all 5 languages (zero GPU time).

Re-verifies saved first-attempt raw outputs under both strict `parse_patch` and
`tolerant_header=True` (repairing ONLY exact `<<<<<<< SEARCH` headers missing the target
filename; never replacing wrong filenames or relaxing anti-cheat/toolchains).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verifier.diff_sandbox import DiffTask, verify_diff_candidate


def rescore_file(result_path: Path, dataset_path: Path) -> dict:
    tasks = {
        row["task_id"]: DiffTask.from_dict(row)
        for row in (json.loads(l) for l in dataset_path.read_text().splitlines() if l.strip())
    }
    doc = json.loads(result_path.read_text())
    rows = doc.get("results") or doc.get("rows") or []
    strict_rows, tol_rows = [], []
    by_lang: dict[str, dict[str, list[dict]]] = {}
    for row in rows:
        tid = row["task_id"]
        task = tasks[tid]
        attempts = row.get("attempts") or []
        raw = attempts[0].get("raw_output", "") if attempts else ""
        s_res = verify_diff_candidate(task, raw, tolerant_header=False)
        t_res = verify_diff_candidate(task, raw, tolerant_header=True)
        assert not (s_res.tests_pass and not t_res.tests_pass), f"Strict pass failed tolerant on {tid}"
        strict_rows.append({"task_id": tid, "language": task.language, **asdict(s_res)})
        tol_rows.append({"task_id": tid, "language": task.language, **asdict(t_res)})
        by_lang.setdefault(task.language, {"strict": [], "tolerant": []})
        by_lang[task.language]["strict"].append(strict_rows[-1])
        by_lang[task.language]["tolerant"].append(tol_rows[-1])

    def agg(items: list[dict]) -> dict:
        n = len(items)
        if not n:
            return {"tasks": 0}
        return {
            "tasks": n,
            "infra_errors": sum(bool(x["infra_error"]) for x in items),
            "format_valid": round(sum(bool(x["format_valid"]) for x in items) / n, 4),
            "patch_applied": round(sum(bool(x["patch_applied"]) for x in items) / n, 4),
            "compile_pass": round(sum(bool(x["compile_pass"]) for x in items) / n, 4),
            "pass@1": round(sum(bool(x["tests_pass"]) for x in items) / n, 4),
            "passed": sum(bool(x["tests_pass"]) for x in items),
        }

    return {
        "source": str(result_path),
        "strict": agg(strict_rows),
        "tolerant_header": agg(tol_rows),
        "by_language": {
            lang: {"strict": agg(v["strict"]), "tolerant_header": agg(v["tolerant"])}
            for lang, v in sorted(by_lang.items())
        },
        "per_task": {
            s["task_id"]: {
                "language": s["language"],
                "strict_pass": bool(s["tests_pass"]),
                "tolerant_pass": bool(t["tests_pass"]),
                "strict_apply": bool(s["patch_applied"]),
                "tolerant_apply": bool(t["patch_applied"]),
            }
            for s, t in zip(strict_rows, tol_rows)
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=ROOT / "data/eval_diff_v2.jsonl")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("files", nargs="+", type=Path)
    args = ap.parse_args()
    reports = [rescore_file(p, args.dataset) for p in args.files]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reports, indent=2) + "\n")
    for rep in reports:
        s, t = rep["strict"], rep["tolerant_header"]
        print(
            f"{Path(rep['source']).name:38s} | "
            f"strict: fmt={s['format_valid']*100:5.1f}% apply={s['patch_applied']*100:5.1f}% pass={s['passed']:2d}/{s['tasks']} ({s['pass@1']*100:5.1f}%) | "
            f"tolerant: fmt={t['format_valid']*100:5.1f}% apply={t['patch_applied']*100:5.1f}% pass={t['passed']:2d}/{t['tasks']} ({t['pass@1']*100:5.1f}%)"
        )


if __name__ == "__main__":
    main()
