"""Mine verified repairs on an isolated worker. --mock substitutes only generation.

Supply native verifier task JSONL, optionally with mock_outputs ordered greedy,
repair, samples. Without a pool use the R3 training generators.
"""
import argparse
import hashlib
import json
import random
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audit_r2_bundle import normalize_skeleton
from training.grpo_workflow_reward import score_diff_completion, score_testgen_completion
from training.workflow_pool import ROOT, clean, digest, exclusions, guard_path, pool
from verifier.go_multifile_sandbox import (
    GoMultiFileTask, extract_go_multifile_candidate, verify_go_multifile_candidate,
)
from verifier.rust_sandbox import RustTask, extract_candidate_code, verify_candidate


def verify(bit, row, answer):
    if bit in ("diff", "testgen"):
        score = score_diff_completion if bit == "diff" else score_testgen_completion
        result = score(row, answer)
        if result.get("infra_error"):
            raise RuntimeError(result["infra_error"])
        return result["tests_pass"] and result["reward"] == 1, result["diagnostic"]
    if bit == "go_mf":
        r = verify_go_multifile_candidate(GoMultiFileTask.from_dict(row), answer)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            r = verify_candidate(RustTask.from_dict(row), answer, target_dir=tmp, run_clippy=False)
    detail = (r.extract_error or ", ".join(r.anti_cheat_violations) or
              r.check_stderr + r.test_output + getattr(r, "vet_stderr", ""))
    if "binary not found in PATH" in detail:
        raise RuntimeError(detail)
    passed = r.format_valid and r.compile_pass and r.tests_pass and getattr(r, "vet_clean", True)
    return passed and not r.anti_cheat_triggered, detail[-3000:]


def solution_text(bit, row, answer):
    """Keep only the code the canonical parser sees, then verify that exact text."""
    if bit == "rust":
        code, valid, _ = extract_candidate_code(answer, row.get("broken_code", ""))
        if valid:
            return "```rust\n" + code.rstrip("\n") + "\n```"
    elif bit == "go_mf":
        files, valid, _ = extract_go_multifile_candidate(answer, set(row["broken_files"]))
        if valid:
            return "\n".join(f"<<<FILE: {name}>>>\n{body}" for name, body in files.items())
    return answer.strip()


def reference(row):
    if "reference_files" in row:
        return "\n".join(f"<<<FILE: {name}>>>\n{body}" for name, body in row["reference_files"].items()
                         if row["broken_files"][name] != body)
    if row.get("reference_solution"):
        return "```rust\n" + row["reference_solution"] + "\n```"
    return row.get("reference_patch") or row.get("reference_tests", "")


def mine(row, messages, args, blocked, client):
    outputs = row.get("mock_outputs", ["", reference(row)]) if args.mock else []

    def generate(history, temp, index):
        if args.mock:
            return outputs[index] if index < len(outputs) else ""
        base = args.base_url.rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        response = client.post(base + "/chat/completions", json=dict(
            model=args.model, messages=history, temperature=temp,
            chat_template_kwargs={"enable_thinking": False}))
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()

    first = generate(messages, 0.0, 0)
    passed, diagnostic = verify(args.bit, row, first)
    if passed:
        return "already_solved", None
    repair = messages + [dict(role="assistant", content=first),
                         dict(role="user", content="Retry the original task.\n" + diagnostic)]
    best = None
    for i in range(args.samples + 1):
        answer = generate(messages if i else repair, 0.7 if i else 0.2, i + 1)
        answer = solution_text(args.bit, row, answer)
        if verify(args.bit, row, answer)[0] and clean({"answer": answer}, blocked):
            if best is None or len(answer) < len(best):
                best = answer
    if best is None:
        return "failed", None
    return "recovered", dict(task_id=row["task_id"], source="verified_recovery",
                             family=row.get("family") or row.get("family_id") or row["task_id"],
                             messages=messages + [dict(role="assistant", content=best)])


def blend(recovered, archive, kind, blocked):
    guard_path(archive)
    with tarfile.open(archive) as tf:
        def read(split):
            exact = f"{split}.jsonl"
            members = [m for m in tf.getmembers() if m.isfile()]
            member = next((m for m in members if m.name == exact or m.name.endswith(f"/{exact}")), None)
            if member is None:
                member = next((m for m in members if m.name.endswith(f"_{split}.jsonl")), None)
            if member is None:
                raise KeyError(f"filename '{exact}' or '*_{split}.jsonl' not found in {archive}")
            return [json.loads(line) for line in tf.extractfile(member) if line.strip()]
        replay, val = read("train"), read("val")

    def keys(row):
        return {digest(row["task_id"]), digest(row["messages"][1]["content"])}

    def family(row):
        return row.get("family") or row.get("family_id") or row.get("task_id")

    def fits_ctx(row):
        return sum(len(str(m.get("content", ""))) for m in row.get("messages", [])) <= 12288

    seen = set()
    families = Counter()
    shape_counts = Counter()
    train = []

    # Cap duplicate normalized skeletons and families among recovered rows so real
    # mining never triggers skeleton/family collapse in audit_r2_bundle.py.
    skel_cap = max(1, int(0.02 * max(100, 2 * len(recovered))))
    rec_fam_cap = max(2, int(0.04 * max(100, 2 * len(recovered))))
    kept_recovered = []
    for row in recovered:
        if not fits_ctx(row) or not keys(row).isdisjoint(seen) or not clean(row, blocked):
            continue
        sk = normalize_skeleton(row["messages"][-1]["content"], kind)
        fam = family(row)
        if shape_counts[sk] >= skel_cap or families[fam] >= rec_fam_cap:
            continue
        seen.update(keys(row))
        families[fam] += 1
        shape_counts[sk] += 1
        train.append(row)
        kept_recovered.append(row)

    # Target at least 1:1 clean replay, expanding replay if needed so the
    # largest skeleton stays <= 2% and top-10 skeletons stay <= 12%.
    min_for_max = int(max(shape_counts.values(), default=1) / 0.02)
    top10_sum = sum(c for _, c in shape_counts.most_common(10))
    min_for_top10 = int((top10_sum / 0.12) + 0.9999)
    min_for_fam = int((max(families.values(), default=1) / 0.045) + 0.9999)
    target_total = max(2 * len(kept_recovered), min_for_max, min_for_top10, min_for_fam)

    def add_replay(row, sk):
        seen.update(keys(row))
        families[family(row)] += 1
        shape_counts[sk] += 1
        train.append(row)

    max_fam = max(1, int(0.045 * target_total))
    for unique in (True, False):
        for row in replay:
            cur_max = max(shape_counts.values(), default=1)
            cur_top10 = sum(c for _, c in shape_counts.most_common(10))
            need_total = max(
                target_total,
                int(cur_max / 0.02),
                int((cur_top10 / 0.12) + 0.9999),
            )
            if len(train) >= need_total:
                break
            if not fits_ctx(row):
                continue
            sk = normalize_skeleton(row["messages"][-1]["content"], kind)
            if unique and shape_counts[sk] > 0:
                continue
            if shape_counts[sk] >= max(1, int(0.02 * need_total)):
                continue
            if (keys(row).isdisjoint(seen) and families[family(row)] < max_fam
                    and clean(row, blocked)):
                add_replay(row, sk)
    if len(train) < 2 * len(kept_recovered):
        raise ValueError("Insufficient disjoint replay")
    random.Random(42).shuffle(train)
    val = [r for r in val if fits_ctx(r) and family(r) not in families and keys(r).isdisjoint(seen) and clean(r, blocked)]
    if not val:
        raise ValueError("No disjoint validation rows")
    return train, val, len(kept_recovered)


def publish(args, records, blocked):
    recovered = [r["row"] for r in records if r["row"]]
    if not recovered:
        raise ValueError("No verified recoveries")
    kind = "go" if args.bit == "go_mf" else args.bit
    archive = args.replay_bundle or ROOT / f"dist/knurl_{kind}_r3_polish_bundle.tar.gz"
    out = args.out_bundle
    if out.resolve() == archive.resolve():
        raise ValueError("Cannot overwrite incumbent")
    train, val, kept = blend(recovered, archive, kind, blocked)
    manifest = dict(bit=args.bit, model=args.model, mock=args.mock,
                    recovered_kept=kept, replay=len(train) - kept,
                    train=len(train), val=len(val), counts=Counter(r["status"] for r in records))
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        bundle = Path(tmp) / "candidate.tar.gz"
        with tarfile.open(bundle, "w:gz") as tf:
            for name, rows in [("train.jsonl", train), ("val.jsonl", val), ("manifest.json", [manifest])]:
                path = Path(tmp) / name
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
                tf.add(path, arcname=name)
        subprocess.run([sys.executable, str(ROOT / "scripts/audit_r2_bundle.py"),
                        str(bundle), "--kind", kind], check=True)
        bundle.replace(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bit", choices=["diff", "testgen", "go_mf", "rust"], required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--model", default="local")
    p.add_argument("--pool-jsonl", type=Path)
    p.add_argument("--target-recoveries", type=int, default=100)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--out-bundle", required=True, type=Path)
    p.add_argument("--replay-bundle", type=Path)
    p.add_argument("--mock", action="store_true")
    args = p.parse_args()
    if args.samples < 0 or args.target_recoveries < 1:
        p.error("Expected positive target and nonnegative samples")
    guard_path(args.out_bundle)
    if args.replay_bundle:
        guard_path(args.replay_bundle)
    if args.pool_jsonl:
        guard_path(args.pool_jsonl)
    args.out_bundle.parent.mkdir(parents=True, exist_ok=True)
    log = args.out_bundle.with_suffix(".progress.json")
    guard_path(log)
    blocked = exclusions()
    state = json.loads(log.read_text()) if log.exists() else {}
    records = []
    count = 0
    import httpx
    with httpx.Client(timeout=300) as client:
        for row, messages in pool(args.bit, args.pool_jsonl, blocked):
            key = hashlib.sha256(json.dumps([args.bit, args.model, args.base_url, args.mock,
                                            args.samples, row, messages], sort_keys=True).encode()).hexdigest()
            if key not in state:
                status, result = mine(row, messages, args, blocked, client)
                state[key] = dict(task_id=row["task_id"], status=status, row=result)
                with tempfile.NamedTemporaryFile("w", dir=log.parent, delete=False) as f:
                    json.dump(state, f)
                Path(f.name).replace(log)
            record = state[key]
            if not clean(record, blocked):
                raise ValueError("Blocked checkpoint")
            records.append(record)
            print(record["task_id"], record["status"], flush=True)
            count += record["status"] == "recovered"
            if count >= args.target_recoveries:
                break
    publish(args, records, blocked)


if __name__ == "__main__":
    main()
