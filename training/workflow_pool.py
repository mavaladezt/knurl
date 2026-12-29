"""Training-only workflow inputs. Never derive a prompt from hidden tests."""
import json
import re
from dataclasses import asdict
from pathlib import Path

from data.r3_common import digest, exclusions, strip_fences
from scripts.audit_r2_bundle import FORBIDDEN_SUBSTRINGS
from verifier import diff_sandbox, testgen_sandbox

ROOT = Path(__file__).resolve().parents[1]
RESERVED = re.compile(r"sealed|(?:^|[^a-z])eval(?:uation)?(?:[^a-z]|$)", re.I)


def guard_path(path):
    if RESERVED.search(str(path)) or RESERVED.search(str(path.resolve())):
        raise ValueError("Reserved workflow path")


def clean(row, blocked):
    for key in ("task_id", "root_task_id", "source", "family", "family_id", "split",
                "provenance", "source_file", "dataset", "original_source", "id", "origin"):
        value = str(row.get(key, ""))
        if RESERVED.search(value) or digest(value) in blocked:
            return False
    if row.get("split", "train") not in ("train", "training"):
        return False

    def safe(value):
        if isinstance(value, list):
            return all(map(safe, value))
        if isinstance(value, dict):
            return all(map(safe, value.values()))
        if not isinstance(value, str):
            return True
        fields = [value, strip_fences(value), *re.findall(r"```\w*\n(.*?)```", value, re.S)]
        return not any(digest(x) in blocked for x in fields) and not any(
            token in value.lower() for token in FORBIDDEN_SUBSTRINGS)
    return safe(row)


def prompt(bit, row):
    if bit == "diff":
        return diff_sandbox.initial_messages(diff_sandbox.DiffTask.from_dict(row))
    if bit == "testgen":
        return testgen_sandbox.initial_messages(testgen_sandbox.TestGenTask.from_dict(row))
    if bit == "go_mf":
        from eval.run_go_multifile_eval import build_go_mf_messages
        from verifier.go_multifile_sandbox import GoMultiFileTask
        return build_go_mf_messages(GoMultiFileTask.from_dict(row))
    return [{"role": "system", "content": "Return the complete Rust library in one ```rust fence."},
            {"role": "user", "content": "\n".join(row.get(k, "") for k in
             ("description", "cargo_toml", "broken_code", "compiler_error"))}]


def generated(bit):
    """Mirror only the train ranges in data/build_*_r3_polish.py."""
    if bit == "testgen":
        from data.build_testgen_r3_polish import RULES, FOLDS, EXT, task
        for k in range(2, 8):
            for rule in list(RULES)[:10]:
                for fold in FOLDS:
                    for lang in EXT:
                        yield asdict(task(lang, rule, fold, k)[0])
    elif bit == "go_mf":
        from data.build_go_r3_polish import PACKAGES, multifile, package
        for variant in range(18):
            for spec in PACKAGES[:15 if variant == 17 else 25]:
                row = multifile(spec, variant, False)
                fixed, broken, tests = package(spec, variant)
                diag = row.pop("messages")[1]["content"].split("output\n```\n")[-1].split("\n```")[0]
                yield dict(row, category="contract", error_code="contract", description="Fix module",
                           compiler_error=diag, broken_files=broken, test_code=tests, reference_files=fixed)
    elif bit == "rust":
        from data.build_rust_r3_polish import generate
        for j in range(540):
            row, program = generate(j % 36, 2 + j // 36)
            code, checks = program.split("\n#[test]")
            request = row.pop("messages")[1]["content"]
            yield dict(row, category="synthesis", error_code="", description=request,
                       cargo_toml='[package]\nname="workflow"\nversion="0.1.0"\nedition="2021"\n',
                       broken_code="", test_code="use workflow::*;\n#[test]" + checks,
                       reference_solution=code)
    else:
        from data.build_diff_r3_polish import generate, LANGS, EXT
        for j in range(100):
            for lang in LANGS:
                row, _, fn, cases = generate(lang, j // 20 * 24 + j % 20)
                messages = row.pop("messages")
                desc, src = messages[1]["content"].split(f"```{lang}\n")
                path = "pricing." + EXT[lang]
                tests = {
                    "python": ("from pricing import *\ndef test_invoice():\n", "    assert F == Y\n", ""),
                    "rust": ('include!("pricing.rs");\n#[test] fn invoice(){', "assert_eq!(F,Y);", "}"),
                    "go": ('package main\nimport "testing"\nfunc TestInvoice(t *testing.T){\n',
                           'if F != Y { t.Fatal("invoice") }\n', "}"),
                    "typescript": ("const {"+fn+"} = require('./pricing.js');\n",
                                   "if(F !== Y) throw Error('invoice');\n", ""),
                    "cpp": ('#include "pricing.cpp"\nint main(){', "if(F != Y)return 1;", "}"),
                }
                head, check, tail = tests[lang]
                body = "".join(check.replace("F", f"{fn}({x})").replace("Y", str(y))
                               for x, y in cases.items())
                yield dict(row, language=lang, family_id=row["family"], file_path=path,
                           description=desc.split("\n")[0], original_code=src.removesuffix("```"),
                           test_code=head + body + tail, reference_patch=messages[-1]["content"])


def read_rows(path):
    guard_path(path)
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def pool(bit, path, blocked):
    seen = set()
    for row in read_rows(path) if path else generated(bit):
        if not clean(row, blocked):
            if path:
                raise ValueError("Rejected non-training or overlapping task")
            continue
        if bit != "testgen" and not row.get("test_code", "").strip():
            raise ValueError("Behavioral tests required")
        messages = prompt(bit, row)
        keys = {digest(row["task_id"]), digest(messages[-1]["content"])}
        if seen.isdisjoint(keys) and clean({"messages": messages}, blocked):
            seen.update(keys)
            yield row, messages
