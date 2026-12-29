"""Build the Reviewer R2 correctness corpus. Dry runs never supply Stock data."""
import argparse
import hashlib
import io
import json
import random
import re
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import unified_diff, SequenceMatcher
from pathlib import Path
from functools import partial

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.generate_reviewer_v1 import generate
from data.reviewer_r2_lib.optional import optional
from data.reviewer_r2_lib.races import race
from data.reviewer_r2_lib.rules import rule
from data.reviewer_r2_lib.windows import window, DOMAINS
from scripts.audit_r2_bundle import FORBIDDEN_SUBSTRINGS, load_bundle, normalize_skeleton, strip_fences
from verifier.reviewer_sandbox import EXT, ReviewTask, initial_messages, metrics, verify_reviewer_candidate

MODEL = "Qwen3.5-9B-Q8_0"
TARGET = ROOT / "dist/knurl_reviewer_r2_bundle.tar.gz"
TEST = Path("/tmp/test_reviewer_r2.tar.gz")
LANGS = list(EXT)
NAMES = """freight loyalty cartons vacancies pairings upgrades carousel rounding shrinkage
markers fencing paving digits pallets shifts residues progression
deposits withdrawals growth flags switches rotation keypad
batches rewards bundles capacity matches tiers bearings estimates spoilage tickets
frames expansion registers duos rotations counters sequences""".split()


def catalog():
    pools = dict(stock=[], hard=[], val=[])
    seen = set()
    for split, count in zip(pools, (820, 288, 128)):
        for j in range(count):
            if split == "val":
                name, fn, seed, cat = DOMAINS[j % 10], window, j, "logic_bug"
                lang = LANGS[(j + j // 10) % 5]
            else:
                k = j % 41 if split == "stock" else (17 + j % 7 if j % 2 else (j // 2) % 41)
                name = NAMES[k]
                lang = LANGS[(j + j // 41 * 2) % 5]
                variant = j // 41 if split == "stock" else 21 + j // 2
                if k < 17:
                    fn, seed, cat = rule, k + 17 * variant, "logic_bug"
                elif k < 24:
                    fn, seed, cat = partial(race, optimistic=split == "hard"), k - 17 + 7 * variant, "concurrency_race"
                else:
                    fn, seed, cat = optional, k - 24 + 17 * variant, "null_safety"
            clean = (j * 37 + 13) % 100 < 30
            before, after, line, reason = fn(lang, name, seed, clean)
            path = f"{name}.{EXT[lang]}"
            diff = "".join(unified_diff(before.splitlines(True), after.splitlines(True),
                                        "a/" + path, "b/" + path, n=1))
            if not 2 <= diff.count("\n@@ ") <= 4 or diff in seen:
                raise ValueError((split, j, "duplicate" if diff in seen else "hunks", diff))
            seen.add(diff)
            if line is not None:
                changes = SequenceMatcher(None, before.splitlines(), after.splitlines()).get_opcodes()
                if not any(op != "equal" and a < line <= b for op, _, _, a, b in changes):
                    raise ValueError((name, line, diff))
            task = ReviewTask(f"{split}-{j}", name, lang, path, diff, before,
                              "approve" if clean else "reject", "clean" if clean else cat, line, reason)
            pools[split].append(task)
    return pools


def reference(t):
    return "```json\n" + json.dumps(dict(verdict=t.expected_verdict, category=t.expected_category,
                                        line=t.bug_line_hint, reason=t.explanation)) + "\n```"


def safe(messages):
    blob = json.dumps(messages).lower()
    return (sum(len(m["content"]) for m in messages) <= 12288
            and not any(token in blob for token in FORBIDDEN_SUBSTRINGS))


def passes(t, raw):
    # The benchmark permits +/-2. Require exact post-image localization too.
    return (verify_reviewer_candidate(t, raw).passed
            and json.loads(strip_fences(raw.replace("\r\n", "\n")))["line"] == t.bug_line_hint
            and safe(initial_messages(t) + [dict(role="assistant", content=raw)]))


def row(t, raw, source):
    if not passes(t, raw):
        raise ValueError(t.task_id)
    return dict(messages=initial_messages(t) + [dict(role="assistant", content=raw)],
                source=source, family=t.family_id, task_id=t.task_id, file_path=t.file_path,
                category=t.expected_category, line=t.bug_line_hint)


def skeleton(r):
    return normalize_skeleton(r["messages"][-1]["content"], "reviewer")


def replay(*, balanced=False):
    rows, _ = load_bundle(ROOT / "dist/knurl_reviewer_v1_bundle.tar.gz")
    # Recover missing family and ground truth from the original paired generator.
    lookup = {json.dumps(r["messages"], sort_keys=True): r for r in generate()}
    selected, seen = [], set()
    shapes, families = Counter(), Counter()
    # Two 288-row blocks each contribute 86 clean reviews. Replay
    # supplies the remaining 116 to reach exactly 30% of 960.
    quota = {"approve": 116, "reject": 268} if balanced else None
    shape_cap = 8 if balanced else 6
    for r in rows:
        messages = r["messages"]
        meta = lookup.get(json.dumps(messages, sort_keys=True))
        if not meta or not safe(messages):
            continue
        task = ReviewTask.from_dict(meta)
        if quota and not quota[task.expected_verdict]:
            continue
        family = task.family_id.split("-", 1)[1]
        shape = skeleton(r)
        key = " ".join(messages[1]["content"].split())
        if key in seen or shapes[shape] >= shape_cap or families[family] >= 17:
            continue
        if not passes(task, messages[-1]["content"]):
            continue
        if quota:
            quota[task.expected_verdict] -= 1
        seen.add(key)
        shapes[shape] += 1
        families[family] += 1
        selected.append(dict(messages=messages, family=family, source="replay", task_id=task.task_id))
        if len(selected) == 384:
            return selected
    raise ValueError(f"only {len(selected)} eligible replay rows")


def fingerprint(t):
    return hashlib.sha256(json.dumps(initial_messages(t)).encode()).hexdigest()


def cached(path, tasks):
    result = {}
    if path.exists():
        index = {t.task_id: t for t in tasks}
        for line in path.read_text().splitlines():
            record = json.loads(line)
            t = index[record["task_id"]]
            samples = record["samples"]
            if (record["prompt"] != fingerprint(t) or record["model"] != MODEL
                    or not isinstance(samples, list) or not 1 <= len(samples) <= 8
                    or not all(isinstance(s, str) for s in samples)):
                raise ValueError(f"stale or invalid cache for {t.task_id}")
            result[t.task_id] = samples
    return result


def sample(t, url):
    data = json.dumps(dict(model=MODEL, messages=initial_messages(t), temperature=0.7,
                           top_p=0.95, max_tokens=512, chat_template_kwargs={"enable_thinking": False})).encode()
    samples = []
    for _ in range(2):
        for _ in range(4):
            req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data,
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as response:
                payload = json.load(response)
            if payload["model"] != MODEL:
                raise ValueError("unexpected Stock model alias")
            raw = payload["choices"][0]["message"]["content"]
            if not isinstance(raw, str):
                raise ValueError("missing Stock text")
            samples.append(raw)
        if any(passes(t, s) for s in samples):
            break
    return dict(task_id=t.task_id, prompt=fingerprint(t), model=MODEL, samples=samples)


def generate_stock(tasks, args):
    path = args.out
    cache = cached(path, tasks)
    pending = [t for t in tasks if t.task_id not in cache][:args.limit]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as out, ThreadPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(sample, t, args.base_url): t for t in pending}
        try:
            for job in as_completed(jobs):
                record = job.result()
                out.write(json.dumps(record) + "\n")
                out.flush()
                cache[record["task_id"]] = record["samples"]
        finally:
            for job in jobs:
                job.cancel()
    print("Verified Stock tasks:", sum(any(passes(t, s) for s in cache.get(t.task_id, [])) for t in tasks))


def select(tasks, cache, dry, base=()):
    # Account for replay and hard rows before applying the 4.5% family
    # and 12% top-ten skeleton limits to the 960-row training split.
    shapes = Counter(map(skeleton, base))
    families = Counter(r["family"] for r in base)
    family_cap, shape_cap = (12, 6) if dry else (43, 11)
    counts = Counter()
    selected = []
    failed = []

    def add(t, raw, source):
        clean = t.expected_category == "clean"
        if counts[clean] >= (86 if clean else 202) or families[t.family_id] >= family_cap:
            return False
        r = row(t, raw, source)
        key = skeleton(r)
        if shapes[key] >= shape_cap:
            return False
        selected.append(r)
        shapes[key] += 1
        families[t.family_id] += 1
        counts[clean] += 1
        return True

    for t in tasks:
        if dry:
            add(t, reference(t), "dry_reference")
            continue
        samples = cache.get(t.task_id)
        if not samples:
            continue
        verified = False
        for raw in samples:
            if passes(t, raw):
                verified = True
                if add(t, raw, MODEL):
                    break
        if not verified:
            failed.append(t)

    if not dry:
        if len(selected) < 120:
            raise ValueError(f"need at least 120 verified Stock reviews, have {len(selected)}")
        for t in failed:
            add(t, reference(t), "authored_cleanroom_fallback")
    if len(selected) != 288:
        raise ValueError(f"need 86 clean and 202 buggy reviews, have {counts[True]} and {counts[False]}")
    return selected


def assemble(pools, dest, cache, dry):
    train = replay(balanced=not dry)
    hard = [row(t, reference(t), "hard") for t in pools["hard"]]
    train.extend(select(pools["stock"], cache, dry, () if dry else train + hard))
    train.extend(hard)
    val = [row(t, reference(t), "held_out") for t in pools["val"]]
    random.Random(213).shuffle(train)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        archive = Path(folder) / dest.name
        with tarfile.open(archive, "w:gz") as tf:
            for split, rows in (("train", train), ("val", val)):
                data = "".join(json.dumps(r) + "\n" for r in rows).encode()
                info = tarfile.TarInfo(f"data/reviewer_r2_{split}.jsonl")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        subprocess.run([sys.executable, ROOT / "scripts/audit_r2_bundle.py", archive,
                        "--kind", "reviewer"], check=True)
        archive.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("self-test", "generate-stock", "assemble"):
        modes.add_argument("--" + mode, action="store_true")
    parser.add_argument("--base-url", default="http://127.0.0.1:8090/v1")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    pools = catalog()
    if args.generate_stock:
        if not args.out or args.out.suffix != ".jsonl" or args.dry_run:
            parser.error("generation requires --out cache.jsonl")
        generate_stock(pools["stock"], args)
    elif args.self_test:
        for split, tasks in pools.items():
            report = metrics((t, verify_reviewer_candidate(t, reference(t))) for t in tasks)
            print(split, len(tasks), report, flush=True)
            if (report["full_pass"] != 1 or report["f1"] != 1 or report["false_positive_rate"]
                    or not all(passes(t, reference(t)) for t in tasks)):
                raise ValueError(split)
        if TEST.exists():
            parser.error(f"{TEST} already exists")
        try:
            assemble(pools, TEST, {}, True)
        finally:
            TEST.unlink(missing_ok=True)
    else:
        if not args.dry_run and not args.cache:
            parser.error("--assemble requires --cache or --dry-run")
        dest = args.out or (TEST if args.dry_run else TARGET)
        if args.dry_run and dest.resolve() == TARGET.resolve():
            parser.error("cannot use production path for a dry run")
        assemble(pools, dest, {} if args.dry_run else cached(args.cache, pools["stock"]), args.dry_run)


if __name__ == "__main__":
    main()
