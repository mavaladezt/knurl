"""Build the TypeScript v2 or v3 bundle. Go shares the selection and audit logic."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MAX_CHARS = 28000
RECOVERY = "genuine_recovery"


def ts_prompt(task):
    from training import build_ts_v1_dataset as v1

    if "broken_files" in task:
        system, user = v1.TS_MF_SYSTEM_PROMPT, v1._format_mf_user(task)
    else:
        system, user = v1.TS_SYSTEM_PROMPT, v1._format_single_user(task)
    if task["task_id"].startswith("ts_v3_extra_"):
        user = task["description"] + "\n\n" + user
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def load(path, optional=False):
    if optional and not path.exists():
        print(f"{path.name}: 0 (absent)")
        return []
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    print(f"{path.name}: {len(rows)}")
    if not rows and not optional:
        raise SystemExit(f"FAIL-CLOSED: empty source {path}")
    return rows


def units(task):
    """Include both project snapshots and individual source files."""
    yield "test", task["test_code"]
    for path, body in task.get("extra_files", {}).items():
        yield "test" if path.endswith("_test.go") else "support", body
    if "broken_files" in task:
        for kind, key in (("broken", "broken_files"), ("reference", "reference_files")):
            files = task[key]
            yield kind, "\n".join(files[path] for path in sorted(files))
            for body in files.values():
                yield kind, body
    else:
        yield "broken", task["broken_code"]
        yield "reference", task["reference_solution"]


class Audit:
    def __init__(self, v1, suites):
        self.v1 = v1
        self.index = defaultdict(set)
        self.counts = {}
        self.hits = defaultdict(set)
        self.ids = set()
        self.families = set()
        for path, expected in suites:
            tasks = load(path)
            if len(tasks) != expected or len({t["task_id"] for t in tasks}) != expected:
                raise SystemExit(f"FAIL-CLOSED: expected {expected} distinct tasks in {path}")
            self.counts[path.name] = len(tasks)
            for task in tasks:
                self.ids.add(task["task_id"])
                if task.get("family_id"):
                    self.families.add(task["family_id"])
                for kind, body in units(task):
                    for key in self.keys(body, kind):
                        self.index[key].add(kind)

    def keys(self, body, kind):
        exact = self.v1._norm_exact(body)
        if not exact:
            raise ValueError(f"Empty {kind} in leakage audit")
        yield "exact", self.v1._hash(exact)
        if kind != "test":
            shape = self.v1._skeleton(body)
            if shape:
                yield "skeleton", self.v1._hash(shape)

    def check(self, row, bodies):
        tid = row["task_id"]
        if tid in self.ids or row.get("root_task_id") in self.ids or row["family_id"] in self.families:
            self.hits["identity"].add(tid)
        for kind, body in bodies:
            for key in self.keys(body, kind):
                for locked_kind in self.index.get(key, ()):
                    self.hits[f"{kind}_vs_{locked_kind}_{key[0]}"].add(tid)

    def finish(self):
        report = {"eval_counts": self.counts, "overlaps": sum(map(len, self.hits.values())),
                  "hits": {key: sorted(ids) for key, ids in self.hits.items()}}
        if self.hits:
            print(json.dumps(report, indent=2))
            raise SystemExit("FAIL-CLOSED: locked evaluation overlap")
        return report


def reference_row(task, prompt, v1):
    multi = "broken_files" in task
    answer = (v1._format_mf_assistant(task["reference_files"], task["broken_files"])
              if multi else v1._format_single_assistant(task["reference_solution"]))
    return {
        "task_id": task["task_id"], "root_task_id": task.get("root_task_id", task["task_id"]),
        "family_id": task["family_id"], "category": task["category"],
        "kind": "multifile" if multi else "single_turn", "mode": "reference",
        "messages": prompt(task) + [{"role": "assistant", "content": answer}],
    }


def distilled_row(row, lang, extract, audit):
    """Distillation stores conversations, without separate source and target fields."""
    recovery = row["mode"] == RECOVERY
    roles = ["system", "user", "assistant"] + (["user", "assistant"] if recovery else [])
    messages = row["messages"]
    if (row["lang"] != lang or row["mode"] not in (RECOVERY, "greedy_replay", "rejection_sampled")
            or [m["role"] for m in messages] != roles or any(not m["content"].strip() for m in messages)):
        raise ValueError(f"Invalid distillation row {row['task_id']}")
    user = messages[1]["content"]
    if lang == "go" and re.search(r"### Supporting file `[^`]*_test\.go`", user):
        raise ValueError(f"Hidden test in Go prompt {row['task_id']}")
    support, _, current = user.partition("### Current ")
    block = r"\n```" + lang + r"\n(.*?)\n```"
    match = re.search(block, current, re.S)
    answer, valid, _ = extract(messages[-1]["content"])
    if not match or not valid or not answer:
        raise ValueError(f"Cannot audit distillation row {row['task_id']}")
    broken = match[1]
    bodies = [("broken", broken), ("reference", answer)]
    bodies.extend(("support", code) for code in re.findall(block, support, re.S))
    if "test_code" in row:
        bodies.append(("test", row["test_code"]))
    if recovery:
        failed, _, _ = extract(messages[2]["content"])
        failed = failed or messages[2]["content"]
        if row["greedy_pass"] or "".join(failed.split()) == "".join(broken.split()):
            return None
        bodies.append(("attempt", failed))
    audit.check(row, bodies)
    return dict(row, root_task_id=row.get("root_task_id", row["task_id"]),
                kind="two_turn_recovery" if recovery else "single_turn")


def round_robin(rows, rng):
    groups = defaultdict(list)
    for row in rows:
        groups[row["family_id"]].append(row)
    active = list(groups.values())
    rng.shuffle(active)
    for group in active:
        rng.shuffle(group)
    while active:
        for group in active:
            yield group.pop()
        active = [group for group in active if group]


def select(distilled, fresh, replay, replay_limit, rng):
    # Prefer a verified sampled answer over a duplicate single-turn reference.
    seen, roots, chats = set(), set(), set()
    rows = []
    for pool, limit in ((distilled, None), (fresh, None), (replay, replay_limit)):
        accepted = 0
        for row in round_robin(pool, rng):
            tid, root = row["task_id"], row["root_task_id"]
            if any(re.search(r"_rep\d*$", value) for value in (tid, root)):
                continue
            if row_chars(row) > MAX_CHARS:
                continue
            key = row["family_id"], tid, row["mode"]
            root_key = root, row["mode"] == RECOVERY
            chat = tuple(m["content"] for m in row["messages"])
            if key in seen or root_key in roots or chat in chats:
                continue
            seen.add(key)
            roots.add(root_key)
            chats.add(chat)
            rows.append(row)
            accepted += 1
            if accepted == limit:
                break

    # Each cap can shrink the denominator of the other. Iterate to a fixed point.
    rng.shuffle(rows)
    while True:
        counts = Counter()
        kept = []
        cap = max(25, int(0.025 * len(rows)))
        recoveries = 0
        for row in rows:
            family = row["family_id"]
            recovery = row["mode"] == RECOVERY
            if counts[family] >= cap or (recovery and recoveries >= len(rows) // 10):
                continue
            kept.append(row)
            counts[family] += 1
            recoveries += recovery
        if len(kept) == len(rows):
            return kept
        rows = kept


def split(rows, rng):
    sizes = Counter(r["family_id"] for r in rows)
    if len(sizes) < 2:
        raise SystemExit("Need at least two eligible families")
    families = sorted(sizes)
    rng.shuffle(families)
    # Subset sums find the closest attainable validation size without cutting a family.
    target = len(rows) / 20
    choices = {0: ()}
    for family in families:
        for n, group in list(choices.items()):
            if n < target:
                choices.setdefault(n + sizes[family], group + (family,))
    held = set(choices[min(choices.keys() - {0, len(rows)}, key=lambda n: abs(n - target))])
    train, val = [], []
    for row in rows:
        (val if row["family_id"] in held else train).append(row)
    if {r["root_task_id"] for r in train} & {r["root_task_id"] for r in val}:
        raise SystemExit("FAIL-CLOSED: shared root across splits")
    return train, val


def parse_ratios(description, versions=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--long-context-ratio", type=float, default=0.08,
                        help="Fraction of each training task type to wrap (default 0.08)")
    parser.add_argument("--greenfield-ratio", type=float, default=0.20,
                        help="Fraction of each training task type to implement from scratch (default 0.20)")
    if versions:
        parser.add_argument("--version", choices=versions, default="v2")
    ratios = vars(parser.parse_args())
    for name, value in ratios.items():
        if name != "version" and not 0 <= value <= 1:
            parser.error(f"--{name.replace('_', '-')} must be between 0 and 1")
    return ratios


def row_chars(row):
    return sum(len(m["content"]) for m in row["messages"])


def add_context(train, val, sources, lang, ratio, rng, audit):
    """Group short implementations from a family into one sibling module."""
    held = {r["family_id"] for r in val} | audit.families
    modules = defaultdict(list)
    for donor in train:
        family = donor["family_id"]
        if not family or family in held:
            raise SystemExit("FAIL-CLOSED: invalid training family")
        key = (family, donor["task_id"])
        if (donor["mode"] == "reference" or lang == "py") and key in sources:
            modules[family].append((donor, sources[key]))

    count = 0
    for kind in ("single_turn", "multifile"):
        candidates = [r for r in train if r["kind"] == kind]
        rng.shuffle(candidates)
        remaining = round(len(candidates) * ratio)
        for row in candidates:
            if not remaining:
                break
            families = [f for f in modules if f != row["family_id"]]
            rng.shuffle(families)
            header = "## Read-only sibling modules (do not edit or return)\n"
            footer = "\n## Target repair task\n"
            size = row_chars(row) + len(header) + len(footer)
            target = rng.randint(17000, 21000)
            blocks, used, seen = [], [], set()
            for family in families:
                if len(used) == 12 or (len(used) >= 6 and size >= target):
                    break
                prefix = f"\n### Read-only module `packages/{family}`\n"
                files = []
                donors = modules[family]
                for donor, code in rng.sample(donors, len(donors)):
                    if (code in seen or donor["root_task_id"] == row["root_task_id"]
                            or code.strip() in row["messages"][-1]["content"]):
                        continue
                    path = f'{donor["task_id"]}/solution.{lang}'
                    block = f"\n#### `{path}`\n```{lang}\n{code.strip()}\n```\n"
                    if size + len(prefix) + len(block) > 26000:
                        continue
                    if family in held or family == row["family_id"]:
                        raise SystemExit("FAIL-CLOSED: forbidden sibling family")
                    audit.check(donor, [("sibling", code)])
                    seen.add(code)
                    files.append(block)
                    size += len(block)
                    if sum(map(len, files)) >= 1750:
                        break
                if files:
                    size += len(prefix)
                    blocks.append(prefix + "".join(files))
                    used.append(family)
            if len(used) < 6 or size < 16000:
                continue
            user = row["messages"][1]
            user["content"] = header + "".join(blocks) + footer + user["content"]
            row["sibling_families"] = used
            remaining -= 1
            count += 1
        if remaining:
            raise SystemExit(f"Insufficient eligible train-only context for {remaining} {kind} rows")
    return count


_TOKENS = re.compile(
    r"""//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|"""
    r"\x60(?:\\.|[^\x60\\])*\x60|[{}()\[\]]"
)


def declarations(code):
    """Pair source declarations with a same-width view hiding nested syntax."""
    view = list(code)
    stack = []
    pairs = {"(": ")", "[": "]", "{": "}"}
    for token in _TOKENS.finditer(code):
        value = token[0]
        start, end = token.span()
        if value in pairs:
            if not stack:
                opening = start
            stack.append(pairs[value])
        elif value in pairs.values():
            if not stack or stack.pop() != value:
                raise ValueError("Unbalanced source")
            if not stack:
                view[opening + 1:start] = " " * (start - opening - 1)
        elif not stack:
            view[start:end] = (" " if value.startswith("/") else "_") * len(value)
    if stack:
        raise ValueError("Unbalanced source")
    # Adjacent methods and declarations need no semicolon in TypeScript.
    mask = "".join(view)
    for match in re.finditer(r"[^;\n]+?(?=[;\n]|\Z|(?<=\})[ \t]*[\w$#])", mask):
        shape = match[0].strip()
        if shape:
            start = match.start() + len(match[0]) - len(match[0].lstrip())
            yield code[start:start + len(shape)], shape


def signature(line, shape):
    # Only the final brace group is executable. Parameter and result types
    # may themselves contain object, struct or interface literals.
    body = re.search(r"\{ *\}$", shape)
    head = shape[:body.start()].rstrip() if body else shape
    for group in re.finditer(r"\{ *\}", head):
        if not re.search(r"(:|=>|extends|struct|interface|\||&)\s*$", head[:group.start()]):
            raise ValueError("Ambiguous function body")
    if not re.search(r"\( *\)", head) or head.endswith((":", "=>", ",")):
        raise ValueError("Incomplete signature")
    if re.search(r"(?<![<>=])=(?![=>])", line[:len(head)]):
        raise ValueError("Parameter initializer")
    return line[:len(head)]


def ts_class(line, shape):
    body = re.search(r"\{ *\}$", shape)
    if not body or "(" in shape[:body.start()]:
        raise ValueError("Unsupported class")
    members = []
    for member, form in declarations(line[body.start() + 1:-1]):
        if re.match(r"(?:(?:static|readonly) )*(?:private\b|protected\b|#)", form):
            continue
        if re.match(r"(?:[\w$]+\s+)*[\w$]+\s*(?:<[^>]+>)?\s*\(", form):
            members.append(signature(member, form) + ";")
        elif re.match(r"(?:[\w$]+\s+)*[\w$]+\??\s*:", form):
            members.append(re.split(r"=(?!>)", member, maxsplit=1)[0].rstrip() + ";")
        else:
            raise ValueError("Unsupported class member")
    return line[:body.start()] + "{ " + " ".join(members) + " }"


def public_api(code, lang):
    """Reject uncertain declarations so the original repair chat can be kept."""
    exports = []
    types = {}
    package = ""
    try:
        for line, shape in declarations(code):
            if lang == "go":
                if re.fullmatch(r"package\s+\w+", shape):
                    package = line + "\n"
                elif re.match(r"func\s+(?:\( *\)\s*)?[A-Z]", shape):
                    exports.append(signature(line, shape))
                elif re.match(r"type\s+[A-Z]", shape):
                    exports.append(line)
                elif re.match(r"(?:type|var|const)\s+(?:\(|[A-Z])", shape):
                    return None
            elif local := re.match(r"(?:type|interface)\s+([\w$]+)", shape):
                types[local[1]] = line
            elif re.match(r"export\b", shape):
                form = re.sub(r"^export\s+(?:default\s+)?", "", shape)
                if re.match(r"(?:async\s+)?function\b", form):
                    exports.append(signature(line, shape) + ";")
                elif re.match(r"(?:abstract\s+)?class\b", form):
                    exports.append(ts_class(line, shape))
                elif re.match(r"(?:interface|type)\s+\w+", form):
                    if form.endswith(("=", "|", "&", ",")):
                        return None
                    exports.append(line + ";")
                elif arrow := re.match(r"const\s+[\w$]+\s*=\s*(?:async\s+)?(?:<[^>]+>)?"
                                       r"\s*\( *\)(?:\s*:\s*[^=]+?)?\s*=>", form):
                    end = len(shape) - len(form) + arrow.end() - 2
                    header = line[:end].rstrip()
                    if re.search(r"=(?!>)", header.partition("=")[2]):
                        return None
                    exports.append(header)
                else:
                    return None
    except ValueError:
        return None
    # Include local type definitions needed to interpret exported signatures.
    while types:
        names = set(re.findall(r"[\w$]+", "\n".join(exports)))
        needed = [name for name in types if name in names]
        if not needed:
            break
        for name in needed:
            definition = types.pop(name)
            if definition.endswith(("=", "|", "&", ",")):
                return None
            exports.insert(0, definition)
    return package + "\n".join(exports) if exports else None


def greenfield_messages(task, lang, v1):
    description = (task.get("description") or "").strip()
    source = (task.get("source") or "").strip()
    if (
        not description
        or source.startswith("exercism_")
        or re.match(r"^Fix (?:strict TypeScript|Go) error \(", description)
        or any(not p.endswith("_test.go") for p in task.get("extra_files", {}))
    ):
        return None
    multi = "reference_files" in task
    path = "src/solution.ts" if lang == "ts" else "solution.go"
    files = task["reference_files"] if multi else {path: task["reference_solution"]}
    contracts = []
    for name, code in sorted(files.items()):
        api = public_api(code, lang)
        if not api:
            return None
        contracts.append(f"### {name}\n{api}")
    if multi:
        output = "Return ONLY all listed files in full, each headed by <<<FILE: path>>>. No fences or prose."
        answer = v1._format_mf_assistant(files, {})
    else:
        output = f"Return ONLY the complete {path} in a single {lang} code block. No prose."
        answer = v1._format_single_assistant(files[path])
    rules = "tsc --strict --noUncheckedIndexedAccess" if lang == "ts" else "go test -race and go vet"
    target = "module" if lang == "ts" else "package"
    if multi:
        target = "multi-file " + target
    description = re.sub(r"^(Repair|Fix)\b", "Implement", description)
    user = (f"Implement the complete {target} from scratch. Match the exported API exactly and pass {rules}.\n\n"
            f"## Behavioral specification\n{description}\n\n## Exported API by file\n"
            + "\n\n".join(contracts) + "\n\n" + output)
    return [{"role": "system", "content": "You are a TypeScript specialist." if lang == "ts"
             else "You are a Go specialist."},
            {"role": "user", "content": user}, {"role": "assistant", "content": answer}]


def add_greenfield(train, tasks, lang, v1, ratio, rng):
    """Replace selected chats in place, preserving the split and all quotas."""
    chats = {tuple(m["content"] for m in row["messages"]) for row in train}
    recovery_roots = {r["root_task_id"] for r in train if r["mode"] == RECOVERY}
    count = 0
    for kind in ("single_turn", "multifile"):
        candidates = [r for r in train if r["kind"] == kind and r["mode"] != RECOVERY]
        remaining = round(len(candidates) * ratio)
        rng.shuffle(candidates)
        for row in candidates:
            if not remaining:
                break
            task = tasks.get((row["family_id"], row["task_id"]))
            if not task or "sibling_families" in row or row["root_task_id"] in recovery_roots:
                continue
            messages = greenfield_messages(task, lang, v1)
            if not messages or row_chars({"messages": messages}) > MAX_CHARS:
                continue
            chat = tuple(m["content"] for m in messages)
            if chat in chats:
                continue
            chats.add(chat)
            row.update(mode="greenfield", messages=messages)
            remaining -= 1
            count += 1
    return count


def stats(rows, sources):
    counts = Counter()
    chars = Counter()
    for row in rows:
        source = row["source_file"]
        counts[source] += 1
        chars[source] += len(row["messages"][-1]["content"])
    return {s: {"rows": counts[s], "target_tokens_est": chars[s] / 4} for s in sources}


def build(lang, v1, prompt, extract, eval_sizes, replay_limit, rlvr,
          long_context_ratio=0.08, greenfield_ratio=0.20, version="v2"):
    data = ROOT / "data"
    rng = random.Random(20261220)
    suites = [(data / f"eval_{lang}_{suffix}.jsonl", n)
              for suffix, n in zip(("v1", "multifile_v1", "exercism_v1"), eval_sizes)]
    audit = Audit(v1, suites)
    single = data / f"train_{lang}_v1.jsonl"
    if not single.exists():
        single = data / f"train_{lang}_single_v1.jsonl"
    fresh, replay, distilled = [], [], []
    inputs = {}
    sources = {}
    tasks_by_id = {}
    extras = ()
    if version == "v2_1":
        extras = tuple(data / f"train_{lang}_v2_extra_{kind}.jsonl"
                       for kind in ("single", "multifile"))
    elif version == "v3" and lang == "ts":
        extras = tuple(data / f"train_ts_v3_extra_{kind}.jsonl"
                       for kind in ("single", "multifile"))
    extra_families, extra_ids = set(), set()
    for path, pool in [
        *((path, fresh) for path in extras),
        (data / f"train_{lang}_exercism_v1.jsonl", fresh),
        (data / f"train_{lang}_v2_single.jsonl", fresh),
        (data / f"train_{lang}_v2_multifile.jsonl", fresh),
        (single, replay), (data / f"train_{lang}_multifile_v1.jsonl", replay),
    ]:
        tasks = load(path)
        inputs[path.name] = len(tasks)
        for task in tasks:
            if path in extras and task.get("verified") is not True:
                raise SystemExit(f"FAIL-CLOSED: regenerate {path} without --skip-verify")
            if version == "v3":
                if task["task_id"] in extra_ids or (path not in extras and task["family_id"] in extra_families):
                    raise SystemExit(f"FAIL-CLOSED: v3 training overlap {task['task_id']}")
                if path in extras:
                    extra_ids.add(task["task_id"])
                    extra_families.add(task["family_id"])
            audit.check(task, units(task))
            tasks_by_id.setdefault((task["family_id"], task["task_id"]), task)
            if "broken_files" not in task:
                sources[task["family_id"], task["task_id"]] = task["reference_solution"]
            pool.append(dict(reference_row(task, prompt, v1), source_file=path.name))
    paths = (sorted(data.glob(f"rlvr_{lang}_*.jsonl")) if version == "v2_1" else
             [data / f"rlvr_{lang}_{suffix}_14b.jsonl" for suffix in rlvr])
    for path in paths:
        records = load(path, optional=True)
        inputs[path.name] = len(records)
        for record in records:
            row = distilled_row(record, lang, extract, audit)
            if row:
                distilled.append(dict(row, source_file=path.name))

    audit.finish()
    rows = select(distilled, fresh, replay, replay_limit, rng)
    train, val = split(rows, rng)
    count = add_context(train, val, sources, lang, long_context_ratio, rng, audit)
    greenfield = add_greenfield(train, tasks_by_id, lang, v1, greenfield_ratio, rng)
    report = audit.finish()
    estimates = sorted(math.ceil(row_chars(r) / 4) for r in train)
    summary = {"greenfield_rows": greenfield, "greenfield_ratio": greenfield_ratio,
               "long_context_rows": count, "long_context_ratio": long_context_ratio,
               "max_tokens_est": estimates[-1], "p95_tokens_est": estimates[math.ceil(.95 * len(train)) - 1],
               "input_rows": inputs, "by_source": stats(rows, inputs), "leakage_audit": report,
               "total_rows": len(rows), "family_cap": max(25, int(0.025 * len(rows))),
               "by_mode": Counter(r["mode"] for r in rows)}
    for name, subset in (("train", train), ("val", val)):
        summary[name + "_rows"] = len(subset)
        summary[name + "_by_source"] = stats(subset, inputs)
        summary[name + "_by_family"] = Counter(r["family_id"] for r in subset)
    write_bundle(lang, train, val, summary, version)


def write_bundle(lang, train, val, summary, version="v2"):
    data = ROOT / "data"
    outputs = [ROOT / "training" / "train_specialist_lora.py"]
    for name, subset in (("train", train), ("val", val)):
        path = data / f"{lang}_{version}_{name}.jsonl"
        with path.open("w", encoding="utf-8") as stream:
            for row in subset:
                print(json.dumps(row, ensure_ascii=False), file=stream)
        outputs.append(path)
    summary_path = data / f"{lang}_{version}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    bundle = ROOT / "dist" / f"knurl_{lang}_{version}_bundle.tar.gz"
    bundle.parent.mkdir(exist_ok=True)
    with tarfile.open(bundle, "w:gz") as archive:
        for path in [*outputs, summary_path]:
            archive.add(path, arcname=path.name)
    print(json.dumps(summary, indent=2))
    print(f"Zero eval overlaps. {len(train)} train, {len(val)} val. Wrote {bundle}")


def main():
    from training import build_ts_v1_dataset as v1
    from verifier.ts_sandbox import extract_ts_candidate

    build("ts", v1, ts_prompt, extract_ts_candidate, (105, 30, 20), 400,
          ("natural_null", "exercism", "v2"), **parse_ratios(__doc__, ("v2", "v3")))


if __name__ == "__main__":
    main()
