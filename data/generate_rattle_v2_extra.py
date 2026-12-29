"""Generate targeted Rattle repairs. Run --verify on a provisioned Linux host."""

import argparse
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

DATA = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA.parent))

from data.generate_eval_rattle_v1 import DROP, SAFE, SPEC, TYPES, chat, function, normalize
from eval.run_rattle_eval import output_format
from verifier.rattle_sandbox import (
    RattleTask, check_rattle_anti_cheat, strip_comments, verify_rattle_solution,
)

EXTRA = DATA / "train_rattle_v2_extra.jsonl"
DIALECT = "#![dialect(Rust)]\n"


def examples(i):
    t, k = TYPES[i % len(TYPES)], i + 2

    def make(category, name, args, post, body, bad, hint, *, prefix="", pre="", ret=t):
        task = function(category, name, i, f"{name}_{k}({args}) -> {ret}",
                        f"result ≡ {post}", body, bad, prefix=prefix, pre=pre,
                        prompt=hint + " Keep the locked contracts in plain Rattle.")
        if prefix:
            task.locked_snippets.append(prefix.strip())
        return task

    for name, decl, args, post, body, ret in [
        ("retire_receipt", f"struct Receipt {{ stamp: {t} }}", f"r: Receipt, fee: {t}",
         f"fee + {k}", f"fee + {k}", t),
        ("expire_ticket", f"enum Ticket {{ Pending, Paid({t}) }}", "item: Ticket",
         f"Some {k}", f"Some({k})", f"Option<{t}>"),
        ("release_batch", f"struct Batch {{ units: {t}, cost: {t} }}",
         f"a: Batch, b: Batch, count: {t}", f"ltb count {k}", f"count < {k}", "bool"),
    ]:
        prefix = f"pub {decl}\n\n"
        task = make(DROP, name, args, post, body, body,
                    "Enable disposal of unused owners. Preserve the type and body.",
                    prefix=prefix, ret=ret, pre="fee ≤ 100" if "fee" in args else "")
        task.locked_snippets.append("{\n    " + body + "\n}")
        yield replace(task, reference_code=task.reference_code.replace(
            prefix, "#[derive(Drop)]\n" + prefix))

    model = f"""use core::marker::Model;

#[derive(Drop)]
pub struct Meter {{ units: {t} }}

impl Model for Meter {{
    ghost Value = {{ ℕ }};
    ghost Meter = {{ λ units. units }};
}}

"""
    yield make(DROP, "pack_units", "m: Meter", "Some m", "Some(m.units)",
               f"Some({k})", "Move the field into the option.", prefix=model, ret=f"Option<{t}>")
    yield make(DROP, "combine_meters", "a: Meter, b: Meter", "a + b",
               "let first = a.units;\n    first + b.units", "a.units + a.units",
               "Take one field from each owner.", prefix=model, pre=f"a + b ≤ {100+k}")
    yield make(DROP, "choose_meter", f"a: Meter, b: Meter, key: {t}", "a",
               f"if key < {k} {{ b.units }} else {{ a.units }}", "b.units",
               "Take the field from the selected owner, dropping the other.",
               prefix=model, pre=f"{k} ≤ key")

    for option in (False, True):
        ret = f"Option<{t}>" if option else t
        expr = "Some(value)" if option else f"value + {k}"
        post = "Some value" if option else f"value + {k}"
        pre = "" if option else "    requires { value ≤ 100 }\n"
        prefix = f"""pub struct Route {{ id: {t} }}
pub trait Channel {{}}
impl Channel for Route as Local{k} {{}}

#[total]
fn send<T: Channel>(value: {t}) -> {ret}
{pre}    ensures {{ result ≡ {post} }}
{{
    {expr}
}}

"""
        value = str(k) if option else "x"
        call = f"send::<Local{k}>({value})"
        task = make(DROP, "route_option" if option else "route_offset",
                    "" if option else f"x: {t}", post.replace("value", value),
                    f"let sent = {call};\n    sent", call.replace(f"Local{k}", "Route"),
                    "Select the named Channel implementation for send.",
                    prefix=prefix, pre="" if option else "x ≤ 100", ret=ret)
        yield task

    guard = "Guard the subtraction against unsigned underflow."
    yield make(SAFE, "debit_fee", f"x: {t}, fee: {t}", "x - fee",
               "if x < fee { 0 } else { x - fee }", f"x - fee - {k}", guard, pre=f"fee ≤ {k}")
    yield make(SAFE, "two_debits", f"x: {t}", f"x - {k} - 1",
               f"if x <= {k} {{ 0 }} else {{ x - {k} - 1 }}",
               f"if x < {k} {{ 0 }} else {{ x - {k} - 1 }}", guard)
    yield make(SAFE, "debit_box", f"x: {t}", f"Some (x - {k})",
               f"if x < {k} {{ Some(0) }} else {{ Some(x - {k}) }}",
               f"Some(x - {k})", guard, ret=f"Option<{t}>")
    yield make(SAFE, "clipped_credit", f"x: {t}", f"(x - {k}) + {k}",
               f"if x < {k} {{ {k} }} else {{ x }}", f"x - {k} + {k}", guard)
    yield make(SAFE, "reserve_test", f"x: {t}, y: {t}", f"leb (y + {k}) x",
               f"if x < y {{ false }} else {{ {k} <= x - y }}",
               f"y + {k} <= x", "Test the reserve without overflowing the threshold.", ret="bool")
    yield make(SAFE, "guarded_refund", f"x: {t}, y: {t}", f"x - y + {k}",
               f"if x < y {{ {k} }} else {{ x - y + {k} }}",
               f"x - y + {k}", guard, pre="x ≤ 100")

    for name, expr, bound, body, bad in [
        ("sum_budget", f"x + y + {k}", f"x + y ≤ {200-k}",
         f"let subtotal = x + y;\n    prove! {{ subtotal ≤ {200-k} }};\n    subtotal + {k}",
         f"let subtotal = x + y;\n    prove! {{ subtotal ≤ 1 }};\n    subtotal + {k}"),
        ("sum_cancel", "x", f"x + y ≤ {150+k}",
         "let total = x + y;\n    prove! { y ≤ total };\n    total - y",
         "let total = x + y;\n    prove! { total ≤ y };\n    total - y"),
        ("sum_step", f"x + y + {k}", "(x ≤ 100) × (y ≤ 100)",
         f"prove! {{ y + {k} ≤ {100+k} }};\n    x + (y + {k})",
         f"prove! {{ y + {k} ≤ 100 }};\n    x + (y + {k})"),
    ]:
        yield make(SPEC, name, f"x: {t}, y: {t}", expr, body, bad,
                   "Repair the intermediate bound in prove! and retain the calculation.", pre=bound)

    helper = f"""#[total]
fn bump(x: {t}) -> {t}
    requires {{ x ≤ 120 }}
    ensures {{ result ≡ x + {k} }}
{{
    x + {k}
}}

"""
    yield make(SPEC, "compose_bound", f"x: {t}", f"x + {k} + {k}",
               "let next = bump(x);\n    prove! { next ≤ 120 };\n    bump(next)",
               "let next = bump(x);\n    prove! { next ≤ 90 };\n    bump(next)",
               "Establish the helper precondition at the second call.",
               pre="x ≤ 90", prefix=helper)

    task = make(SPEC, "sum_lemma", f"x: {t}, y: {t}", f"x + y + {k}",
                f"x + (y + {k})", f"x + (y + {k})", "", pre="x + y ≤ 100")
    imports = """from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

from Prim.Native.Nat use ℕ, ◌+◌
from std.Path use ◌≡◌"""
    lemma = f"pub regroup : (x y : ℕ) → x + (y + {k}) ≡ x + y + {k}"
    tactic = "pub from Rattle.core.specs.Lemmas.Auto use auto as default_tactic"
    proof = f"{imports}\n{tactic}\n\n{lemma}\nregroup x y = grind_qf\n"
    yield replace(task, edit_target="proofs/Lib.antt", reference_code=proof,
                  proofs_antt=proof.replace("grind_qf", "refl").replace(tactic, ""),
                  locked_snippets=[imports, lemma],
                  prompt="Prove regrouping with linear arithmetic and restore core auto as the default tactic.")

    for name, start, update, post, equation in [
        ("count_credit", str(k), "+=", f"{k} + limit", f"now.balance ≡ {k} + now.index"),
        ("count_debit", f"limit + {k}", "-=", str(k),
         f"now.balance + now.index ≡ now.limit + {k}"),
    ]:
        body = f"""let mut index = 0;
    let mut balance: {t} = {start};
    while index < limit {{
        balance {update} 1;
        index += 1;
    }}
    balance"""
        task = make(SPEC, name, f"limit: {t}", post, body, body, "", pre="limit ≤ 100")
        symbol = f"{name}_{k}"
        header = f"""from RattleGenerated.Prelude use ThisTarget
mod invariants ⦃this_target : ThisTarget⦄ where

from Rattle.candidate.crate.given use {symbol}-given
from Prim.Native.Nat use ℕ, ◌+◌, ◌-◌, ◌≤◌
from std.Path use ◌≡◌

abbrev pub {symbol} {{𝓁}} : {symbol}-given {{𝓁, _}}
{symbol} = record {{"""
        measure = "loop-index-measure = λ now. now.limit - now.index;"
        proof = header + f"""
  loop-index = λ now. (now.index ≤ now.limit) × ({equation});
  {measure}
}}
"""
        yield replace(task, edit_target="proofs/Invariants.antt", reference_code=proof,
                      invariants_antt=proof.replace(equation, "now.balance ≡ 0" if update == "+=" else "now.balance + now.index ≡ 0"),
                      locked_snippets=[header, measure],
                      prompt="Prove the total loop by relating balance to index. Keep the decreasing measure.")


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def baseline():
    summary = json.loads((DATA / "rattle_v1_summary.json").read_text())
    train, val = [read(DATA / f"rattle_v1_{s}.jsonl") for s in ("train", "val")]
    held = [RattleTask.from_dict(r) for r in read(DATA / "eval_rattle_v1.jsonl")]
    if len(held) != 50 or Counter(t.family for t in held) != summary["eval_families"]:
        raise ValueError("unexpected eval families")
    for split, rows in (("train", train), ("val", val)):
        if Counter(r["family_id"] for r in rows) != summary[split]["families"]:
            raise ValueError("unexpected v1 " + split)
    return train, val, held


BLOCK = re.compile(r"```(rattle|antt)\n(.*?)\n```", re.S)


def code_keys(code, antt=False):
    clean = strip_comments(code, antt)
    if not clean.strip():
        raise ValueError("empty code")
    skeleton = re.sub(r"\s+", "", re.sub(r"\w+", "_", clean))
    return {("exact", normalize(clean)), ("skeleton", skeleton)}


def fingerprints(rows):
    keys = set()
    for row in rows:
        if isinstance(row, RattleTask):
            family, uid = row.family, row.task_id
            files = [(p.endswith(".antt"), c) for p, c in row.files().items() if c]
            files.append((row.edit_target.endswith(".antt"), row.reference_code))
        else:
            family, uid = row["family_id"], row["task_id"]
            files = [(lang == "antt", c) for msg in row["messages"]
                     for lang, c in BLOCK.findall(msg["content"])]
            if not BLOCK.fullmatch(row["messages"][-1]["content"]):
                raise ValueError("missing reference " + uid)
        keys.update([("family", family), ("id", uid)])
        for antt, code in files:
            keys.update(code_keys(code, antt))
    return keys


def disjoint(left, right):
    overlap = left & right
    if overlap:
        raise ValueError(f"leakage: {sorted(overlap)[0]}")


def tasks():
    result = [task for i in range(20) for task in examples(i)]
    random.Random(42).shuffle(result)
    return result


def row_for(task, verify=False):
    code = task.reference_code
    current = task.files()[task.edit_target]
    if (not task.locked_snippets or normalize(code) == normalize(current)
            or check_rattle_anti_cheat(code, task)[0]):
        raise ValueError(task.task_id)
    diagnostic = "AnTT: proof obligation failed"
    if verify:
        for candidate, expected in ((code, True), (current, False)):
            result = verify_rattle_solution(task, candidate, threads=2)
            if (result.infra_error or result.diagnostics.startswith("TIMEOUT")
                    or result.passed != expected or result.anti_cheat
                    or (expected and not result.proved)):
                raise RuntimeError(f"{task.task_id} expected pass={expected}: {result.diagnostics[:2400]}")

        diagnostic = result.diagnostics[:2400]

    row = chat(task, False)
    row.update(source_file=Path(__file__).name, verified=verify)
    index = int(task.task_id.rsplit("_", 1)[1])
    if index % 4 == 0:
        if task.category == SPEC:
            # Preview diagnostics are synthetic. Live builds use actual theorem output.
            failed = current
        else:
            failed = DIALECT + current if index % 8 == 0 else current.replace("#[total]", "#[unconfined]")
            rejected, diagnostic = check_rattle_anti_cheat(failed, task)
            if not rejected:
                raise ValueError("expected anti-cheat rejection")
        lang = "antt" if task.edit_target.endswith(".antt") else "rattle"
        row["kind"] = "two_turn"
        row["messages"][2:2] = [
            {"role": "assistant", "weight": 0, "content": f"```{lang}\n{failed.strip()}\n```"},
            {"role": "user", "content": f"Verification failed. Try again.\n```\n{diagnostic}\n```\n" + output_format(task)},
        ]
    return row


def audit(extra, base):
    if not extra or type(extra[0]["verified"]) is not bool or any(
        row["verified"] is not extra[0]["verified"] for row in extra
    ):
        raise ValueError("missing or mixed verification status")
    seen = set()
    owners = {}
    for task, row in zip(tasks(), extra, strict=True):
        expected = row_for(task)
        expected["verified"] = row["verified"]
        if row["verified"] and task.category == SPEC and expected["kind"] == "two_turn":
            feedback = row["messages"][3]
            prefix = "Verification failed. Try again.\n```\n"
            suffix = "\n```\n" + output_format(task)
            detail = feedback["content"].removeprefix(prefix).removesuffix(suffix)
            if not detail.strip() or detail == "AnTT: proof obligation failed":
                raise ValueError("missing live diagnostic")
            expected["messages"][3]["content"] = prefix + detail + suffix
        key = normalize(task.reference_code)
        if key in seen or row != expected:
            raise ValueError("duplicate or invalid row " + task.task_id)
        seen.add(key)
        for fingerprint in fingerprints([row]):
            if owners.setdefault(fingerprint, task.family) != task.family:
                raise ValueError("shared template " + task.task_id)
    keys = fingerprints(extra)
    for split in base:
        disjoint(keys, fingerprints(split))
    return dict(count=len(extra), families=len({r["family_id"] for r in extra}),
                categories=Counter(r["category"] for r in extra),
                recovery=sum(r["kind"] == "two_turn" for r in extra),
                verified=extra[0]["verified"], overlap=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    base = baseline()
    rows = list(map(row_for, tasks()))
    summary = audit(rows, base)
    if args.verify:
        with ThreadPoolExecutor(args.workers) as pool:
            rows = list(pool.map(lambda t: row_for(t, True), tasks()))
        summary = audit(rows, base)
    EXTRA.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
