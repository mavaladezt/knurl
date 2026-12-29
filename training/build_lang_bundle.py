"""Build one audited specialist bundle. Run with .venv/bin/python training/build_lang_bundle.py --lang sql."""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import io
import json
import math
import random
import re
import sys
import tarfile
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training import build_ts_v2_dataset as astra

# Suffixes after train_ and eval_. Counts pin the locked suites against truncation.
TRAIN = {
    "py": ("py_v1_single", "py_v1_multifile", "py_exercism_v1"),
    "cpp": ("cpp_v1_single", "cpp_v1_multifile"),
    "sql": ("sql_v1",),
    "sql_v2": ("sql_v1", "sql_v2_extra"),
    "jvm": ("java_v1", "kotlin_v1"),
    "zig": ("zig_exercism_v1",),
    "rust_v1_1": ("rust_v1_1_hard",),
    "rust_v1_2": ("rust_v1_1_hard", "rust_v1_2_extra"),
}
LOCKED = {
    "py": {"py_v1": 50, "py_multifile_v1": 12, "py_exercism_v1": 25},
    "cpp": {"cpp_v1": 50, "cpp_multifile_v1": 12},
    "sql": {"sql_v1": 60},
    "sql_v2": {"sql_v1": 60},
    "jvm": {"java_v1": 40, "kotlin_v1": 40},
    "zig": {"zig_exercism_v1": 25},
    "rust_v1_1": {"rust_v2": 165, "rust_multifile_v1": 30, "humaneval_rust": 156},
}
LOCKED["rust_v1_2"] = LOCKED["rust_v1_1"].copy()
TRAIN["py_v2"] = TRAIN["py"]
LOCKED["py_v2"] = LOCKED["py"]
FILES = {"py": "solution.py", "cpp": "solution.hpp", "sql": "solution.sql",
         "rust": "src/lib.rs", "zig": "solution.zig", "java": "Solution.java", "kotlin": "Solution.kt"}


def test_path(path, task):
    path = path.replace("\\", "/")
    stem = Path(path).stem.lower()
    return (path == task.get("test_path") or not {"test", "tests"}.isdisjoint(Path(path.lower()).parts)
            or stem.startswith("test_") or stem.endswith(("_test", "_tests", "_spec"))
            or stem in ("test", "tests", "conftest")
            or (path.endswith((".java", ".kt")) and stem.endswith(("test", "tests"))))


def snapshots(kind, files):
    if not files:
        raise ValueError(f"Empty {kind} project")
    yield kind, "\n".join(files[p] for p in sorted(files))
    for code in files.values():
        yield kind, code


def units(task, lang, natural=False):
    if lang == "rust" and "tests" in task and "name" in task:
        yield "broken", task["prompt"]
        yield "test", task["tests"]
        return
    if lang == "sql":
        # Bind result oracles to their fixtures. A scalar expected result alone
        # (e.g. [[1]]) is not a unique test.
        if not task["extra_cases"] or task["expected_rows"] is None:
            raise ValueError(f"Missing SQL test fixture {task['task_id']}")
        for case in [task, *task["extra_cases"]]:
            yield "setup", case["setup_sql"]
            yield "test", json.dumps([case["setup_sql"], case["expected_rows"],
                                      task["verify_sql"], task["assertions"]], sort_keys=True)
        for probe in [task["verify_sql"], task["index_sql"], *task["assertions"]]:
            if probe:
                yield "test", probe["sql"] if isinstance(probe, dict) else probe
    else:
        yield "test", task["test_code"]
    for name, code in task.get("extra_files", {}).items():
        yield "test" if test_path(name, task) else "support", code
    if "broken_files" in task:
        yield from snapshots("broken", task["broken_files"])
        yield from snapshots("reference", task["reference_files"])
    else:
        yield "broken", task["broken_code"]
        if not natural or task["reference_solution"] != "":
            yield "reference", task["reference_solution"]


def skeleton(code, lang):
    if lang == "sql":
        from data.generate_train_sql_v1 import skeleton as sql_shape
        return sql_shape(re.sub(r"--[^\n]*|/\*.*?\*/", "", code, flags=re.S))
    if lang == "rust":
        from data.generate_train_rust_v1_1 import shape
        return shape(code)
    if lang == "cpp":
        from data.generate_train_cpp_v1 import fingerprints
        return fingerprints(re.sub(r"//[^\n]*|/\*.*?\*/", "", code, flags=re.S))[1]
    if lang == "py":
        from data.generate_train_py_v1 import fingerprints
        try:
            return fingerprints(code)[1]
        except SyntaxError:
            code = re.sub(r"#[^\n]*", "", code)
    else:
        code = re.sub(r"//[^\n]*|/\*.*?\*/", "", code, flags=re.S)
    return re.sub(r"\s+", "", re.sub(r'''"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\w+''', "_", code))


class Audit(astra.Audit):
    """Use Astra's cross-kind index and fail-closed reporting for heterogeneous suites."""

    def __init__(self, data, lang):
        self.lang = {"rust_v1_1": "rust", "rust_v1_2": "rust", "py_v2": "py", "sql_v2": "sql"}.get(lang, lang)
        self.index = defaultdict(set)
        self.hits = defaultdict(set)
        self.ids, self.families = set(), set()
        self.counts = {}
        self.natural = 0
        suites = LOCKED[lang].copy()
        if lang == "zig" and (data / "eval_zig_v1.jsonl").exists():
            suites["zig_v1"] = 50
        for suite, size in suites.items():
            path = data / f"eval_{suite}.jsonl"
            tasks = astra.load(path)
            key = "name" if suite == "humaneval_rust" else "task_id"
            ids = {t[key] for t in tasks}
            if len(tasks) != size or len(ids) != size or not all(ids):
                raise SystemExit(f"FAIL-CLOSED: expected {size} distinct tasks in {path}")
            self.counts[path.name] = size
            self.ids.update(ids)
            for task in tasks:
                if lang == "sql_v2":
                    self.families.add(task["error_code"])
                if task.get("family_id"):
                    self.families.add(family(task, suite.split("_")[0]) if lang == "jvm" else task["family_id"])
                natural = suite == "py_exercism_v1" and task["category"] == "natural_strict"
                self.natural += int(natural and task["reference_solution"] == "")
                for kind, body in units(task, self.lang, natural):
                    for fingerprint in self.keys(body, kind):
                        self.index[fingerprint].add(kind)

    def keys(self, body, kind):
        if not body.strip():
            raise ValueError(f"Empty {kind} in leakage audit")
        if self.lang == "sql":
            body = body.lower()
        yield "exact", "".join(body.split())
        if kind != "test":
            shape = skeleton(body, self.lang)
            if shape:
                yield "skeleton", shape


def sanitize_rust_diagnostics(text: str) -> str:
    """Hide integration-test source and panic values while retaining rustc context."""
    result = []
    in_test = False
    for line in text.splitlines(keepends=True):
        test_path_found = re.search(r"\btests[/\\]", line)
        if test_path_found:
            in_test = True
        elif re.match(r"\s*(?:-->|:::|error\b|warning\b|src/)", line):
            in_test = False
        # rustc prints both numbered source lines and suggested replacements.
        if (test_path_found or (in_test and re.match(r"\s*\d+\s*[|~+\-]", line))
                or re.search(r"assert(?:_eq|_ne)?!|assertion `left [!=]= right` failed|left:|right:", line)):
            ending = line[len(line.rstrip("\r\n")):]
            line = "Runtime test assertion failed in integration tests." + ending
        result.append(line)
    return "".join(result)


def rust_user_content(content):
    # Saved chats embed the original source alongside the diagnostics.
    parts = re.split(r"(^```(?:rust|toml)\n.*?^```[ \t]*$)", content, flags=re.M | re.S)
    parts[::2] = [sanitize_rust_diagnostics(part) for part in parts[::2]]
    return "".join(parts)


@cache
def rust_config():
    from eval.run_baseline import load_models_config
    return load_models_config()["prompts"]["rust_repair"]


def prompt(task, lang):
    from importlib import import_module

    if lang == "rust":
        task = dict(task, compiler_error=sanitize_rust_diagnostics(task.get("compiler_error", "")))
        if "broken_files" in task:
            from dataclasses import fields
            from eval.run_multifile_eval import MultiFileRustTask, build_multifile_messages
            return build_multifile_messages(MultiFileRustTask.from_dict(
                {f.name: task[f.name] for f in fields(MultiFileRustTask) if f.name in task}))
        from eval.run_baseline import RustTask, build_messages
        return build_messages(RustTask.from_dict(task), rust_config())
    if lang == "zig":
        # Share eval's sanitize_zig_diagnostics pass before prompt truncation.
        from eval.run_zig_eval import ZigTask, build_zig_initial_messages
        return build_zig_initial_messages(ZigTask.from_dict(task))
    multi = "broken_files" in task
    if lang == "cpp" and multi:
        # Single-file prompts already sanitize in build_cpp_initial_messages.
        from eval.run_cpp_eval import sanitize_cpp_diagnostics
        task = dict(task, compiler_error=sanitize_cpp_diagnostics(task["compiler_error"]))
    runner = "jvm" if lang in ("java", "kotlin") else lang
    suffix = "_multifile" if multi else ""
    module = import_module(f"eval.run_{runner}{suffix}_eval")
    cls = getattr(module, lang.capitalize() + ("MultiFileTask" if multi else "Task"))
    build = getattr(module, f"build_{runner}_" + ("mf_messages" if multi else "initial_messages"))
    return build(cls.from_dict(task))


def fence(lang, code):
    tag = "python" if lang == "py" else lang
    return f"```{tag}\n{code.strip()}\n```"


def answer(task, lang, full=False):
    if "reference_files" not in task:
        return fence(lang, task["reference_solution"])
    if lang == "rust":
        return "\n\n".join(f"<<<FILE {p}>>>\n{code.strip()}\n<<<END>>>"
                           for p, code in sorted(task["reference_files"].items())
                           if full or code.strip() != task["broken_files"].get(p, "").strip())
    return "\n\n".join(f"<<<FILE: {p}>>>\n{code.strip()}"
                       for p, code in sorted(task["reference_files"].items())
                       if full or code.strip() != task["broken_files"].get(p, "").strip())


def family(task, lang=None):
    if lang in ("java", "kotlin") and task["family_id"]:
        return f"{lang}_{task['family_id']}"
    tid = task["task_id"]
    if tid.startswith(("rust11_", "sql_train_")):
        return re.sub(r"_\d+$", "", tid)
    return task["family_id"]


def reference(task, lang, path, audit):
    task = dict(task, family_id=family(task, lang))
    audit.check(task, units(task, lang))
    for key in ("extra_files", "broken_files", "reference_files"):
        if key in task:
            task[key] = {p: v for p, v in task[key].items() if not test_path(p, task)}
    tid = task["task_id"]
    messages = prompt(task, lang)
    target = answer(task, lang)
    if not target or not task["family_id"]:
        raise ValueError(f"Invalid reference {tid}")
    row = dict(task_id=tid, root_task_id=task.get("root_task_id", tid), family_id=task["family_id"],
               category=task["category"], lang=lang, source_file=path.name, mode="reference",
               kind="multifile" if "broken_files" in task else "single_turn",
               messages=messages + [{"role": "assistant", "content": target}])
    return row, task


def conversation(record, lang, path, audit, replay):
    """Audit saved chats, including both attempts and each file of legacy Rust replay."""
    messages = record["messages"]
    mode = "replay" if replay else record["mode"]
    recovery = mode == astra.RECOVERY
    if replay and len(messages) != 3:
        return None  # v1 multiturn protocol used synthetic broken-code echoes
    roles = ["system", "user", "assistant"] + (["user", "assistant"] if recovery else [])
    if (record.get("lang", lang) != lang or [m["role"] for m in messages] != roles
            or any(not m["content"].strip() for m in messages)
            or mode not in ("replay", "greedy_replay", "rejection_sampled", astra.RECOVERY)):
        raise ValueError(f"Invalid chat {record['task_id']}")
    if lang == "rust":
        messages = messages.copy()
        if re.search(r"(?m)^### .*`(?:[^\n`]+/)?tests/", messages[1]["content"]):
            raise ValueError("Test file in Rust prompt")
        messages[1] = dict(messages[1], content=rust_user_content(messages[1]["content"]))
        if recovery:
            messages[3] = dict(messages[3], content=sanitize_rust_diagnostics(messages[3]["content"]))
    user, final = messages[1]["content"], messages[-1]["content"]
    blocks = r"```(?:rust|python|py)\n(.*?)\n```"
    sources = re.findall(blocks, user, re.S)
    if not sources:
        raise ValueError(f"Missing source {record['task_id']}")
    bodies = [("broken", code) for code in sources]
    kind = "single_turn"
    if replay and final.startswith("<<<FILE"):
        kind = "multifile"
        files = dict(re.findall(r"### `([^`]+)`\n```rust\n(.*?)\n```", user, re.S))
        changes = dict(re.findall(r"<<<FILE:? ([^>]+)>>>\s*(.*?)\s*<<<END>>>", final, re.S))
        if not files or not changes or len(changes) != final.count("<<<FILE"):
            raise ValueError("Cannot audit replay project")
        bodies.extend(snapshots("broken", files))
        bodies.extend(snapshots("reference", files | changes))
    else:
        if lang == "py":
            from verifier.py_sandbox import strip_thinking_blocks
            blocks = r"(?im)^```(?:python3?|py)?[ \t]*\r?\n(.*?)^```[ \t]*\r?$"
            targets = re.findall(blocks, strip_thinking_blocks(final), re.S)
        else:
            targets = re.findall(blocks, final, re.S)
        if len(targets) != 1:
            raise ValueError(f"Invalid answer {record['task_id']}")
        bodies.append(("reference", targets[0]))
        if recovery:
            kind = "two_turn_recovery"
            failed = re.findall(blocks, messages[2]["content"], re.S) or [messages[2]["content"]]
            attempt = "".join(messages[2]["content"].split())
            if record["greedy_pass"] is not False or any(
                "".join(code.split()) in attempt for code in sources + targets
            ):
                return None
            bodies.extend(("attempt", code) for code in failed)
    if "test_code" in record:
        bodies.append(("test", record["test_code"]))
    row = dict(record, family_id=family(record), root_task_id=record.get("root_task_id", record["task_id"]),
               mode=mode, kind=kind, source_file=path.name, lang=lang, messages=messages)
    audit.check(row, bodies)
    return row


def load_rust_replay(path):
    if path.exists():
        return astra.load(path)
    # build_phase2_dataset.py writes this split and ships it in the v1 archive.
    split = path.parent / "v1_unified_splits" / "sft_train.jsonl"
    if split.exists():
        return astra.load(split)
    with tarfile.open(ROOT / "dist/knurl_v1_unified_bundle.tar.gz") as archive:
        with archive.extractfile("knurl/data/sft_train.jsonl") as stream:
            return [json.loads(line) for line in stream if line.strip()]


def rust_replay(record, path, screen):
    if "messages" in record:
        if "task_id" not in record:
            digest = hashlib.sha256(record["messages"][1]["content"].encode()).hexdigest()
            record = dict(record, task_id="replay_" + digest)
        if not record.get("family_id"):
            record = dict(record, family_id=record["task_id"])
        return conversation(record, "rust", path, screen, True)

    if not record.get("family_id"):
        if "broken_files" in record:
            group = "_".join(record["task_id"].split("_")[:3])
        else:
            from training.prepare_sft_data import RustTask, extract_family_id
            group = extract_family_id(RustTask.from_dict(record))
        record = dict(record, family_id=group)
    # Screen raw tests and full projects before removing private files.
    row, _ = reference(record, "rust", path, screen)
    row["mode"] = "replay"
    return row


def python_api(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    signatures = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return None
        if node.name.startswith("_"):
            continue
        if (node.decorator_list or node.args.defaults or any(node.args.kw_defaults)
                or any(isinstance(x, (ast.Call, ast.Lambda)) for x in ast.walk(node.args))):
            return None
        node.body = [ast.Pass()]
        signatures.append(ast.unparse(node).rsplit(":", 1)[0])
    return "\n".join(signatures) or None


def contract(code, lang):
    """Accept only simple declaration forms. Never copy an executable block."""
    if lang == "py":
        return python_api(code)
    if lang in ("rust", "zig"):
        if re.search(r"(?m)^pub (?!((async )?fn|struct) )", code):
            return None
        declarations = re.findall(r"(?m)^pub struct \w+[^;{}=]*;", code)
        functions = re.findall(r"(?m)^pub (?:async )?fn \w+[^;{}=]*?\([^{};=]*?\)[^{};=]*?(?=\{)", code)
        if not functions or len(functions) != len(re.findall(r"\bpub (?:async )?fn ", code)):
            return None
        if len(declarations) != code.count("pub struct "):
            return None
        return "\n".join(s.strip() for s in declarations + functions)
    if lang == "cpp":
        code = re.sub(r"(?m)^#(?:pragma once|include .*)$", "", code).strip()
        # A standalone typed function, or a declaration-only project header.
        match = re.match(r"([\w:<>,*& \[\]]+\s+\w+\s*\([\w:<>,*& \[\]]*\))\s*\{", code)
        if match and code.count("}") == 1 and not match[1].startswith("auto "):
            return match[1] + ";"
        aggregate = re.fullmatch(r"((?:class|struct) \w+)\s*\{([^{}]+)\};", code.replace("{}", ""))
        if aggregate:
            members = aggregate[2].split("public:")[-1].strip()
            if re.fullmatch(r"[\w:<>,*& \n\[\]()~;]+", members) and "(" in members:
                return f"{aggregate[1]} public members: {members}"
        if (re.fullmatch(r"[\w:<>,*& \n\[\]()~;]+", code) and "(" in code
                and code.endswith(";") and "return" not in code):
            return code
        return None
    if lang == "java":
        # Nested records and static methods in the generator's Solution class.
        code = code.partition("public class Solution {")[2].strip()
        match = re.fullmatch(r"(record \w+\([\w ,]+\))\s*\{\s*([\w ]+\([\w ,]*\))\s*"
                             r"\{[^{}]+\}\s*\}\s*\}", code)
        if match:
            return f"class Solution {{ {match[1]} {{ {match[2]}; }} }}"
        match = re.fullmatch(r"((?:public )?static [\w<>?, ]+\([\w<>?, ]*\))\s*\{[^{}]+\}\s*\}", code)
        return "class Solution { " + match[1] + "; }" if match else None
    if lang == "kotlin":
        match = re.fullmatch(r"(data class \w+\([\w:, ]+\))\s*\{\s*(fun \w+\([\w:, ]*\)\s*:\s*[\w<>?]+)"
                             r"\s*=\s*[^{}\n]+\s*\}", code.strip())
        if match:
            return f"{match[1]} {{ {match[2]} }}"
        match = re.fullmatch(r"(fun [\w<>?, ]+\([\w<>?:, ]*\)\s*:\s*[\w<>?]+)\s*=\s*[^\n]+",
                             code.strip())
        return match[1] if match else None
    return None


# The v1 task descriptions name a metric and policy but omit their semantics.
# Only synthesize contracts for combinations with both pieces specified.
PY_METRICS = {
    "capacity": "Use x, substituting 6 only for None.",
    "trim_size": "Count characters after stripping surrounding whitespace. None counts as zero.",
    "ceiling": "Use the largest list element or 2 for an empty list.",
    "last_valid": "Use the last non-None element or zero if absent.",
    "priority": "Use the rank entry plus 2, or 1 if the key is absent.",
    "numeric_id": "Read the first run of ASCII digits as a decimal integer, defaulting to zero.",
    "safe_total": "Sum the elements. None counts as an empty list.",
    "transform": "Sum the lengths of the strings.",
    "union_size": "Use string length for strings and absolute value for integers.",
    "recover": "Take the absolute value of the decimal integer parsed from x, or 7 on ValueError.",
    "first_long": "Use the length of the first string longer than two characters, or zero.",
    "adjacent": "Sum absolute differences between consecutive elements.",
    "enumerated": "Sum the one-based positions of nonempty strings.",
    "compose": "Define a bump function adding one to an integer. Apply it twice to x.",
    "factory": "Define and call a zero-argument function returning the square of x.",
    "product": "Multiply the strictly positive elements, using 1 for an empty product.",
    "fault_count": "Count the exceptions in a group of x value errors. Use zero if x is nonpositive.",
    "depth": "Count the parts of x as a pure POSIX path.",
    "extensions": "Count the suffixes of x as a pure POSIX path.",
    "json_metric": "Decode the JSON input. Use the string length for a string and zero otherwise.",
    "json_bytes": "Serialize the string as JSON with non-ASCII characters preserved. Count UTF-8 bytes.",
    "weekday": "Parse the ISO date and use its ISO weekday number (Monday is 1).",
    "elapsed": "Use the hour of day after x hours from midnight, wrapping modulo 24.",
    "warehouse": "The adapter maps zero-based indices to list elements. Sum the values.",
    "archive": "The adapter splits on literal slashes into a tuple. Use the final component length.",
    "routing": "The adapter returns the minimum or None if empty. Use its absolute value or 3 for None.",
    "payload": "The adapter encodes UTF-8. Count lowercase ASCII a bytes.",
    "catalogue": "The adapter freezes the unique strings into a set. Count its members.",
    "pricing": "The adapter returns the floor quotient and remainder on division by ten. Sum the pair.",
    "signal": "The adapter returns x times the imaginary unit. Convert its magnitude to an integer.",
    "schedule": "The adapter returns the range from 1 up to but excluding x in steps of two. Sum it.",
    "lattice": "The adapter groups x and its successor in one list and x plus two in another. Sum all entries.",
    "headers": "The adapter maps 'key' to the stripped input. Use the length of that value.",
    "telemetry": "The adapter averages the list or returns zero when empty. Round to nearest integer, ties to even.",
    "sectors": "The adapter builds a slice from 0 to x with step 2. Count selected items in a length-ten sequence.",
    "packets": "The adapter converts the byte values into a bytearray. Count zero bytes.",
    "channels": "The adapter lists zero-based index and character pairs. Sum indices of lowercase x characters.",
    "status": "The adapter reports whether x is positive. Use 8 for true and 1 otherwise.",
}
PY_POLICIES = {
    "parity": "Return true for even n, false otherwise.",
    "clamp": "Clamp n to the inclusive interval 1 through 4.",
    "pages": "Return the ceiling of n divided by 3.",
    "hex_tag": "Prefix lowercase hexadecimal with #, padding to width two with zeros including any sign.",
    "bands": "Return the floor quotient and remainder on division by 4 as a pair.",
    "ticks": "List even integers starting at zero strictly below n.",
    "squared": "Return the square of n.",
    "flags": "Count set bits in the magnitude of n.",
    "offsets": "Return a tuple of three consecutive integers starting at n.",
    "binary_text": "Format n in binary without prefix, zero padded to minimum width eight including any sign.",
    "cost": "Multiply n by 1.25 and round to two decimal places.",
    "threshold": "Return 'high' for n at least 3, otherwise 'low'.",
    "histogram": "Return a dictionary mapping n to 1 with no other entries.",
    "stripe": "Repeat the equals sign n modulo 7 times.",
    "remainders": "Return the set of remainders of n divided by 2, 3 and 4.",
    "triangle": "Return half the product of n and its successor.",
    "nonzero": "Return None for zero and n otherwise.",
    "digits_sum": "Sum the decimal digits of the magnitude of n.",
    "mask": "Return the integer whose lowest n modulo 8 bits are set and all others clear.",
    "bounds": "Return a dictionary with 'lo' one below n and 'hi' one above n.",
}


def metric_description(task):
    family = task["family_id"]
    prefix = f"py_train_{family}_"
    policy = task["task_id"].removeprefix(prefix)
    if (task.get("source") == "synthetic_train_py_v1" and task["task_id"].startswith(prefix)
            and family in PY_METRICS and policy in PY_POLICIES):
        return f"Use strict Python typing. Compute integer n as follows. {PY_METRICS[family]} {PY_POLICIES[policy]}"
    return ""


def greenfield(task, lang):
    if any(task.get(key, "").startswith(("rust11_", "rust12_")) for key in ("family_id", "task_id")):
        return None
    desc = task.get("description", "").strip()
    if lang == "py" and re.search(r"\bto compute .* from the .* metric\b", " ".join(desc.split()), re.I):
        desc = metric_description(task)
    if (len(desc.split()) < 4 or task.get("extra_files")
            or "exercism" in (task.get("source", "") + task["task_id"] + desc).lower()
            or re.search(r"(?i)mutation|compiler error|strict typing|\b(?:fix|repair)\b(?!.*\bto\b)|```", desc)):
        return None
    desc = re.sub(r"^(Fix|Repair)\b", "Implement", desc)
    base = prompt(task, lang)
    output = base[1]["content"].splitlines()[-1]
    if lang == "sql":
        # Keep the exact public setup and flags. No diagnostics, probes or extra cases.
        spec = base[1]["content"].split("\n\n### Current SQL\n")[0]
    else:
        files = task.get("reference_files") or {
            task.get("solution_filename", FILES[lang]): task["reference_solution"]}
        api = []
        for path, code in sorted(files.items()):
            if lang == "cpp" and path.endswith(".cpp") and len(files) > 1:
                signature = "Implement the declarations in the accompanying header."
            else:
                signature = contract(code, lang)
            if not signature:
                return None
            api.append(f"### {path}\n{signature}")
        spec = desc + "\n\n## Public API by file\n" + "\n\n".join(api)
        if len(files) > 1:
            output = "Return all files in full under <<<FILE: path>>> headers with no prose."
        if lang == "rust":
            spec += "\n\n### Cargo.toml\n" + fence("toml", task["cargo_toml"])
            output = "Return only the complete src/lib.rs in one rust code block."
    if task.get("reference_solution", "").strip() and task["reference_solution"].strip() in spec:
        return None
    return [{"role": "system", "content": f"You are a {lang} specialist. {output}"},
            {"role": "user", "content": f"Implement from scratch.\n\n## Behavioral specification\n{spec}\n\n{output}"},
            {"role": "assistant", "content": answer(task, lang, full=True)}]


def add_specs(train, tasks, ratio, rng):
    chats = {tuple(m["content"] for m in row["messages"]) for row in train}
    recoveries = {r["root_task_id"] for r in train if r["mode"] == astra.RECOVERY}
    python = bool(train) and train[0]["lang"] == "py"
    for kind in ((None,) if python else ("single_turn", "multifile")):
        candidates = [r for r in train if kind is None or r["kind"] == kind]
        remaining = round(len(candidates) * ratio)
        rng.shuffle(candidates)
        if python:
            candidates.sort(key=lambda row: row["mode"] != "reference")
        for row in candidates:
            if not remaining:
                break
            task = tasks.get(row["task_id"])
            if (not task or row["mode"] == "replay" or "sibling_families" in row
                    or row["root_task_id"] in recoveries or "exercism" in row["source_file"]):
                continue
            if python and row["mode"] != "reference" and not metric_description(task):
                continue
            messages = greenfield(task, row["lang"])
            if not messages or astra.row_chars({"messages": messages}) > astra.MAX_CHARS:
                continue
            chat = tuple(m["content"] for m in messages)
            if chat in chats:
                continue
            chats.add(chat)
            if python and row["mode"] != "reference":
                # A sampled single-turn solution can replace every synthetic reference
                # in select(). Restore its audited source for the from-scratch task.
                row["source_file"] = "train_py_v1_single.jsonl"
                for key in ("verifier_reward", "temperature", "greedy_pass", "teacher_model"):
                    row.pop(key, None)
            row.update(mode="greenfield", messages=messages)
            remaining -= 1


def validate(rows, tasks):
    bad = 0
    for row in rows:
        task = tasks.get(row["task_id"], {})
        if row["mode"] == "greenfield":
            bad += int("exercism" in row["source_file"] or greenfield(task, row["lang"]) != row["messages"])
        if astra.row_chars(row) > astra.MAX_CHARS:
            raise ValueError("Oversize conversation")
        for message in row["messages"]:
            if message["role"] != "user":
                continue
            user = message["content"]
            paths = re.findall(r"(?:### (?:File |Supporting file )?`|<<<FILE:? )([^`>\n]+)", user)
            if any(test_path(p, task) for p in paths):
                raise ValueError(f"Test file in prompt {row['task_id']}")
            for source in (task, row):
                test = source.get("test_code", "").strip()
                if test and test in user:
                    raise ValueError(f"Test code in prompt {row['task_id']}")
    if bad:
        raise SystemExit(f"FAIL-CLOSED: {bad} bad greenfield rows")
    return bad


def write_bundle(lang, train, val, summary):
    prefix = lang if lang in ("rust_v1_1", "rust_v1_2", "py_v2", "sql_v2") else lang + "_v1"
    report = json.dumps(summary, indent=2) + "\n"
    bundle = ROOT / "dist" / f"knurl_{prefix}_bundle.tar.gz"
    bundle.parent.mkdir(exist_ok=True)
    with tarfile.open(bundle, "w:gz") as archive:
        def add(name, content):
            info = tarfile.TarInfo(f"{prefix}_{name}")
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))

        archive.add(ROOT / "training/train_specialist_lora.py", arcname="train_specialist_lora.py")
        for split, subset in (("train", train), ("val", val)):
            add(split + ".jsonl", b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode()
                                          for row in subset))
        add("summary.json", report.encode())
    if lang in ("sql_v2", "rust_v1_2"):
        (ROOT / f"data/{prefix}_summary.json").write_text(report, encoding="utf8")
    print(report)
    print(f"Zero eval overlaps. {len(train)} train, {len(val)} val. Wrote {bundle}")


def build(lang, long_context_ratio=0.08, greenfield_ratio=0.20):
    data = ROOT / "data"
    rng = random.Random(20261220)
    audit = Audit(data, lang)
    fresh, distilled, replay = [], [], []
    inputs, tasks, sources = {}, {}, {}
    paths = [data / f"train_{suffix}.jsonl" for suffix in TRAIN[lang]]
    if lang == "zig" and (data / "train_zig_v1.jsonl").exists():
        paths.append(data / "train_zig_v1.jsonl")
    for path in paths:
        records = astra.load(path)
        if lang == "rust_v1_2":
            if any(r.get("verified") is False or not r.get("compiler_error", "").strip()
                   or not r.get("error_code") for r in records):
                raise SystemExit(f"FAIL-CLOSED: missing verification diagnostics in {path}")
            if path.name == "train_rust_v1_2_extra.jsonl":
                from data.generate_train_rust_v1_2_extra import audit as audit_extra
                audit_extra(records, data, production=True)
        if lang == "sql_v2" and path.name == "train_sql_v2_extra.jsonl":
            from data.generate_train_sql_v2_extra import SqlTask, audit as audit_extra
            audit_extra([SqlTask.from_dict(record) for record in records], data)
        inputs[path.name] = len(records)
        language = path.name.split("_")[1]
        for record in records:
            if lang == "sql_v2":
                if not record["error_code"] or record["error_code"] in audit.families:
                    raise SystemExit("FAIL-CLOSED: missing or locked SQL family")
                if record.get("family_id") in audit.families:
                    raise SystemExit("FAIL-CLOSED: locked SQL family")
            row, task = reference(record, language, path, audit)
            tid = row["task_id"]
            if tid in tasks:
                raise ValueError(f"Duplicate source ID {tid}")
            tasks[tid] = task
            if "reference_solution" in task:
                sources[row["family_id"], tid] = task["reference_solution"]
            fresh.append(row)

    optional = []
    if lang == "py_v2":
        path = data / "train_py_exercism_natural_strict_v1.jsonl"
        natural = astra.load(path, optional=True)
        inputs[path.name] = len(natural)
        for task in natural:
            tid = task["task_id"]
            if tid in tasks or task["category"] != "natural_strict" or task["reference_solution"] != "":
                raise ValueError(f"Invalid strict typing source {tid}")
            audit.check(task, units(task, "py", natural=True))
            tasks[tid] = task  # Prompt provenance only. No empty SFT answers.
    if audit.lang == "py":
        optional = [(p, distilled) for p in sorted(data.glob("rlvr_py_*.jsonl"))]
    if lang == "rust_v1_1":
        optional = [(data / "rlvr_rust_v1_1_steven14b.jsonl", distilled),
                    (data / "v1_unified_train.jsonl", replay)]
    # The older v1 sampler predates per-file locks. Screen the optional pool
    # before sampling, then independently audit every selected replay chat.
    screen = copy.copy(audit)
    screen.hits = defaultdict(set)
    excluded = 0
    for path, pool in optional:
        records = load_rust_replay(path) if pool is replay else astra.load(path, optional=True)
        inputs[path.name] = len(records)
        for record in records:
            if pool is replay:
                screen.hits.clear()
                row = rust_replay(record, path, screen)
                if screen.hits:
                    excluded += 1
                    continue
            else:
                row = conversation(record, audit.lang, path, audit, False)
                if row and lang == "py_v2" and row["task_id"] not in tasks:
                    raise ValueError(f"Missing Python RLVR task {row['task_id']}")
                if row and row["task_id"] in tasks:
                    original = tasks[row["task_id"]]
                    row["category"] = original["category"]
                    row["family_id"] = original["family_id"]
                    row["root_task_id"] = original.get("root_task_id", row["task_id"])
                    if row["messages"][:2] != prompt(original, audit.lang):
                        raise ValueError(f"Unexpected RLVR prompt {row['task_id']}")
            if row:
                pool.append(row)
        if pool is replay and not pool:
            raise SystemExit("FAIL-CLOSED: no eligible Rust v1 replay")
    audit.finish()
    rows = astra.select(distilled, fresh, replay, 640, rng)
    if lang == "rust_v1_1" and not any(row["mode"] == "replay" for row in rows):
        raise SystemExit("FAIL-CLOSED: no Rust v1 replay survived selection")
    for row in rows:
        if row["mode"] == "replay":
            conversation(row, audit.lang, data / row["source_file"], audit, True)
    audit.finish()
    train, val = astra.split(rows, rng)
    count = 0
    for language in sorted({r["lang"] for r in train}):
        subset = [r for r in train if r["lang"] == language]
        count += astra.add_context(subset, val, sources, language, long_context_ratio, rng, audit)
    if lang == "py_v2":
        # Weight only after splitting and context construction. Never duplicate validation.
        strict = [r for r in train if r["category"] == "natural_strict"]
        if strict:
            target = round((len(train) - len(strict)) * 3 / 7)
            counts = Counter(r["family_id"] for r in train)
            cap = max(25, int(0.025 * len(rows)))
            for i in range(len(strict), target):
                row = strict[i % len(strict)]
                if counts[row["family_id"]] < cap:
                    train.append(dict(row))
                    counts[row["family_id"]] += 1
            rng.shuffle(train)
        else:
            print("WARNING: no verified natural_strict training chats available", file=sys.stderr)
        rows = train + val
    add_specs(train, tasks, greenfield_ratio, rng)
    bad = validate(rows, tasks)
    report = audit.finish()
    report["natural_upgrades_without_reference"] = audit.natural
    estimates = sorted(math.ceil(astra.row_chars(r) / 4) for r in train)
    modes = Counter(r["mode"] for r in rows)
    summary = {
        "greenfield_rows": modes["greenfield"], "greenfield_ratio": greenfield_ratio,
        "bad_greenfield": bad, "long_context_rows": count, "long_context_ratio": long_context_ratio,
        "max_tokens_est": estimates[-1], "p95_tokens_est": estimates[math.ceil(.95 * len(train)) - 1],
        "input_rows": inputs, "by_source": astra.stats(rows, inputs), "leakage_audit": report,
        "excluded_replay_overlaps": excluded,
        "total_rows": len(rows), "family_cap": max(25, int(0.025 * len(rows))), "by_mode": modes,
    }
    for name, subset in (("train", train), ("val", val)):
        summary[name + "_rows"] = len(subset)
        summary[name + "_by_source"] = astra.stats(subset, inputs)
        summary[name + "_by_family"] = Counter(r["family_id"] for r in subset)
    if lang == "py_v2":
        summary["natural_strict_unique_train"] = len({r["task_id"] for r in strict})
        summary["natural_strict_train_rows"] = sum(r["category"] == "natural_strict" for r in train)
        summary["greenfield_train_fraction"] = modes["greenfield"] / len(train)
    write_bundle(lang, train, val, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", required=True, choices=TRAIN)
    parser.add_argument("--long-context-ratio", type=float, default=.08)
    parser.add_argument("--greenfield-ratio", type=float, default=.20)
    args = parser.parse_args()
    if not (0 <= args.long_context_ratio <= 1 and 0 <= args.greenfield_ratio <= 1):
        parser.error("Ratios must be between 0 and 1")
    build(**vars(args))


if __name__ == "__main__":
    main()
