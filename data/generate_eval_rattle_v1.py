"""Build the held-out Rattle suite and family-separated SFT chats."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

DATA = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA.parent))

from eval.run_rattle_eval import build_rattle_initial_messages
from verifier.rattle_sandbox import (
    DEFAULT_PROOF,
    RattleTask,
    check_rattle_anti_cheat,
    rattle_root,
    strip_comments,
    verify_rattle_solution,
)

DROP, ARITH, MUT, SPEC, SAFE = CATEGORIES = (
    "plain_drop_ownership",
    "contracts_total_arith",
    "mut_refs_models",
    "specs_and_proofs_antt",
    "dialect_and_safety",
)
HEADER = '#![targets("x86_64-linux")]\n\n'
GREEN = {"signed_literal", "wrap_some", "read_shared", "scale"}
TYPES = ("u8", "u16", "u32", "u64", "usize")


def spec(name, expr):
    return f"""from Prim.Native.Nat use ℕ
from native.Bool use ltb
from std.Bool use cond

abbrev pub {name} : ℕ → ℕ → ℕ
{name} x y = cond (ltb x y) {expr}
"""


def function(
    category,
    family,
    index,
    signature,
    post,
    body,
    bad,
    *,
    pre="",
    prefix="",
    specs="",
    attr="total",
    fault="body",
    prompt="",
):
    requires = f"    requires {{ {pre} }}\n" if pre else ""
    ensures = f"    ensures {{ {post} }}\n"
    api = f"#[{attr}]\npub fn {signature}\n"
    head = api + requires + ensures + "{"
    ref = HEADER + prefix + head + f"\n    {body}\n}}\n"
    locks = [head]
    if family in GREEN:
        broken = ""
        prompt = f"Write lib.rt from scratch for x86_64-linux. {prompt} Implement this declaration."
    elif fault == "requires":
        broken = ref.replace(requires, "")
        locks = [head, "{\n    " + body + "\n}"]
        prompt = f"Allow inputs up to and including {pre.split()[-1]} to prevent overflow. Keep the implementation."
    elif fault == "contract":
        broken = ref.replace(ensures, f"    ensures {{ {bad} }}\n")
        locks = [head, "{\n    " + body + "\n}"]
        assert prompt
    elif fault == "drop":
        broken = ref.replace("#[derive(Drop)]\n", "", 1)
        locks.append(prefix.split("\n", 1)[1])
        prompt = "Make the owned argument droppable in plain Rattle. Keep its fields and the function."
    else:
        broken = HEADER + prefix + head + f"\n    {bad}\n}}\n"
        prompt = (
            prompt
            or "Repair the implementation so auto proves the contract. Keep all assumptions unchanged."
        )
    return RattleTask(
        f"{family}_{index:03}",
        category,
        family,
        prompt,
        broken,
        ref,
        "prove",
        specs_antt=specs,
        locked_snippets=locks,
    )


def benchmark():
    for i, t in enumerate(TYPES[:2]):
        k = i + 2
        yield from held_specialists(i, t, k)
        yield function(
            DROP,
            "discard_pair",
            i,
            f"retire(p: Pair, tag: {t}) -> {t}",
            "result ≡ tag",
            "tag",
            "",
            fault="drop",
            prefix=f"#[derive(Drop)]\npub struct Pair {{ left: {t}, right: {t} }}\n\n",
        )
        yield function(
            DROP,
            "discard_choice",
            i,
            f"close(c: Choice) -> {t}",
            f"result ≡ {k}",
            str(k),
            "",
            fault="drop",
            prefix=f"#[derive(Drop)]\npub enum Choice {{ Empty, Item({t}) }}\n\n",
        )
        yield function(
            ARITH,
            "bounded_sum",
            i,
            f"combine(x: {t}, y: {t}) -> {t}",
            "result ≡ x + y",
            "x + y",
            "x",
            pre=f"x + y ≤ {100 + k}",
        )
        if i:
            yield function(
                ARITH,
                "weighted_sum",
                i,
                f"weighted(x: {t}, y: {t}) -> {t}",
                "result ≡ x * 2 + y",
                "x * 2 + y",
                "x + y",
                pre="(x ≤ 50) × (y ≤ 100)",
            )
        else:
            yield function(
                ARITH,
                "ordered_gap",
                i,
                f"gap(x: {t}, y: {t}) -> {t}",
                "result ≡ x - y",
                "x - y",
                "y - x",
                pre="y ≤ x",
            )
        yield function(
            MUT,
            "snapshot_reset",
            i,
            f"take(x: &mut {t}) -> {t}",
            f"(result ≡ x.old) × (x.new ≡ {k})",
            f"let saved = *x;\n    *x = {k};\n    saved",
            f"*x = {k};\n    *x",
        )
        if i:
            yield function(
                MUT,
                "split_write",
                i,
                f"spread(a: &mut {t}, b: &mut {t}, x: {t})",
                "(a.new ≡ x) × (b.new ≡ x + 1)",
                "*a = x;\n    *b = x + 1;",
                "*a = x;\n    *b = x;",
                pre="x ≤ 100",
            )
        else:
            yield function(
                MUT,
                "copy_shared",
                i,
                f"copy_from(x: &mut {t}, y: &{t})",
                "x.new ≡ y.now",
                "*x = *y;",
                "*x = 0;",
            )
        for name, expr, right, wrong in (
            ("ceiling", "y x", "y", "x"),
            ("floor", "x y", "x", "y"),
        ):
            task = function(
                SPEC,
                name,
                i,
                f"{name}(x: {t}, y: {t}) -> {t}",
                f"result ≡ specs.{name} x y",
                f"if x < y {{ {right} }} else {{ {wrong} }}",
                wrong,
                specs=spec(name, expr),
            )
            if name == "floor":
                symbol = f"floor_{t}"
                reference = task.specs_antt.replace(name, symbol)
                task = replace(
                    task,
                    edit_target="specs/Lib.antt",
                    broken_code=task.reference_code.replace(
                        "specs.floor", "specs." + symbol
                    ),
                    reference_code=reference,
                    specs_antt=reference.replace(") x y", ") y x"),
                    locked_snippets=[f"abbrev pub {symbol} : ℕ → ℕ → ℕ"],
                    prompt="Correct the minimum specification for the read-only Rattle client.",
                )
            yield task
        if i:
            yield function(
                SAFE,
                "branch_decrement",
                i,
                f"reduce(x: {t}) -> {t}",
                "result ≡ x - 1",
                "if x < 1 { 0 } else { x - 1 }",
                "x - 1",
                attr="never_panics",
            )
        else:
            yield function(
                SAFE,
                "guarded_decrement",
                i,
                f"previous(x: {t}) -> {t}",
                f"result ≡ x - {k}",
                f"x - {k}",
                f"x - {k + 1}",
                pre=f"{k} ≤ x",
                attr="never_panics",
            )
        task = function(
            SAFE,
            "plain_guard",
            i,
            f"at_least(x: {t}) -> bool",
            f"result ≡ leb {k} x",
            f"{k} <= x",
            f"{k} < x",
            prompt="Switch to plain Rattle and correct the boundary comparison.",
        )
        yield replace(task, broken_code="#![dialect(Rust)]\n" + task.broken_code)


def model_task(i, t, k, method):
    name = f"Meter{k}"
    prefix = record_model("Meter", k, t)
    if method in ("deposit", "withdraw"):
        return snapshot(i, t, k, method, prefix, name)
    if not method:
        return function(
            MUT,
            "model_init",
            i,
            f"start() -> {name}",
            f"result ≡ {k}",
            f"{name} {{ n: {k} }}",
            f"{name} {{ n: 0 }}",
            prefix=prefix,
        )
    head = f"""impl {name} {{
    #[total]
    pub fn advance(&mut self)
        requires {{ self.old ≤ 100 }}
        ensures {{ self.new ≡ self.old + {k} }}
    {{"""
    ref = HEADER + prefix + head + f"\n        self.n = self.n + {k};\n    }}\n}}\n"
    return RattleTask(
        f"model_step_{i:03}",
        MUT,
        "model_step",
        "Repair the counter update.",
        ref.replace(f"self.n + {k}", "self.n"),
        ref,
        "prove",
        locked_snippets=[head],
    )


def examples(i):
    t = TYPES[i % len(TYPES)]
    k = i + 2
    yield from training_specialists(i, t, k)
    unary = f"(x: {t}) -> {t}"
    yield function(
        ARITH,
        "signed_literal",
        i,
        f"offset_{k}() -> i32",
        f"result ≡ pos {k}",
        str(k),
        "",
        prompt=f"Return the signed value {k}.",
    )
    yield function(
        SAFE,
        "wrap_some",
        i,
        f"present_{k}(x: {t}) -> Option<{t}>",
        "result ≡ Some x",
        "Some(x)",
        "",
        prompt="Wrap x in a present option.",
    )
    yield function(
        MUT,
        "read_shared",
        i,
        f"inspect_{k}(x: &{t}) -> {t}",
        "result ≡ x.now",
        "*x",
        "",
        prompt="Read the value without moving the reference.",
    )
    yield function(
        ARITH,
        "scale",
        i,
        "scale" + unary,
        f"result ≡ x * {k}",
        f"x * {k}",
        "",
        pre=f"x ≤ {255 // k}",
        prompt=f"Multiply by {k}.",
    )
    yield function(
        ARITH,
        "bias",
        i,
        "bias" + unary,
        f"result ≡ x + {k}",
        f"x + {k}",
        "",
        pre=f"x ≤ {255 - k}",
        fault="requires",
    )
    yield function(
        ARITH,
        "signed_post",
        i,
        f"level_{k}(x: i32) -> i32",
        "result ≡ x",
        "x",
        f"result ≡ pos {k}",
        fault="contract",
        prompt="Specify that the signed input is returned unchanged.",
    )
    yield function(
        ARITH,
        "constant_post",
        i,
        f"limit() -> {t}",
        f"result ≡ {k}",
        str(k),
        f"result ≡ {k + 1}",
        fault="contract",
        prompt=f"Specify that the result is always {k}.",
    )
    yield function(
        ARITH,
        "affine",
        i,
        "encode" + unary,
        f"result ≡ x + x + {k}",
        f"x + x + {k}",
        f"x + {k}",
        pre="x ≤ 80",
    )
    yield function(
        DROP,
        "discard_token",
        i,
        f"consume(x: Token{k}) -> {t}",
        f"result ≡ {k}",
        str(k),
        "",
        fault="drop",
        prefix=f"#[derive(Drop)]\npub struct Token{k} {{ value: {t} }}\n\n",
    )
    yield function(
        DROP,
        "make_record",
        i,
        f"make_{k}() -> {t}",
        f"result ≡ {k}",
        f"let ticket = Ticket{k} {{ code: {k} }};\n    ticket.code",
        f"let ticket = Ticket{k} {{ }};\n    ticket.code",
        prefix=f"#[derive(Drop)]\npub struct Ticket{k} {{ code: {t} }}\n\n",
        prompt=f"Complete the record constructor with code {k}.",
    )
    yield model_task(i, t, k, False)
    yield model_task(i, t, k, True)
    yield function(
        MUT,
        "overwrite",
        i,
        f"set(x: &mut {t})",
        f"x.new ≡ {k}",
        f"*x = {k};",
        "*x = 0;",
    )
    yield function(
        MUT,
        "borrow_debit",
        i,
        f"debit(x: &mut {t})",
        f"x.new ≡ x.old - {k}",
        f"*x = *x - {k};",
        f"*x = {k};",
        pre=f"{k} ≤ x.old",
    )
    yield function(
        SAFE,
        "ok_result",
        i,
        f"accept_{k}(x: {t}) -> Result<{t}, {t}>",
        "result ≡ Ok x",
        "Ok(x)",
        "Err(x)",
    )
    yield function(
        SAFE,
        "empty_option",
        i,
        f"empty_{k}() -> Option<{t}>",
        "result ≡ None",
        "None",
        f"Some({k})",
    )
    yield function(
        SAFE,
        "safe_difference",
        i,
        "remaining" + unary,
        f"result ≡ {k} - x",
        f"{k} - x",
        "0",
        pre=f"x ≤ {k}",
        attr="never_panics",
    )
    yield function(
        SAFE,
        "threshold",
        i,
        f"small(x: {t}) -> bool",
        f"result ≡ ltb x {k}",
        f"x < {k}",
        f"x > {k}",
    )
    for edit in (True, False):
        name = f"badge{k}" if edit else "classify"
        expr = f"{k} 0" if edit else "0 1"
        body = (
            f"if x < {k} {{ {k} }} else {{ 0 }}"
            if edit
            else f"if x < {k} {{ 0 }} else {{ 1 }}"
        )
        task = function(
            SPEC,
            "badge" if edit else name,
            i,
            name + unary,
            f"result ≡ specs.{name} x {k}",
            body,
            "x",
            specs=spec(name, expr),
        )
        if edit:
            yield replace(
                task,
                edit_target="specs/Lib.antt",
                reference_code=task.specs_antt,
                broken_code=task.reference_code,
                specs_antt=task.specs_antt.replace(f") {k} 0", ") 0 0"),
                locked_snippets=[f"abbrev pub {name} : ℕ → ℕ → ℕ"],
                prompt=f"Specify {k} when the first natural is smaller, otherwise zero.",
            )
        else:
            yield task


def normalize(code):
    return re.sub(
        r"\s+", "", re.sub(r"//[^\n]*|/\*.*?\*/|--[^\n]*", "", code, flags=re.DOTALL)
    )


def snapshot(i, t, k, method, prefix, name):
    deposit = method == "deposit"
    op, bound = ("+", "self.old ≤ 100") if deposit else ("-", "amount ≤ self.old")
    arg = "&mut self" if deposit else f"&mut self, amount: {t}"
    delta = str(k) if deposit else "amount"
    head = f"""impl {name} {{
    #[total]
    pub fn {method}({arg}) -> {t}
        requires {{ {bound} }}
        ensures {{ (result ≡ self.old) × (self.new ≡ self.old {op} {delta}) }}
    {{"""
    ref = (
        HEADER
        + prefix
        + head
        + f"""
        let before = self.n;
        self.n = self.n {op} {delta};
        before
    }}
}}
"""
    )
    bad = (
        ref.replace("        before\n", "        self.n\n")
        if deposit
        else ref.replace("self.n - amount", "amount")
    )
    return RattleTask(
        f"{method}_{i:03}",
        MUT,
        method,
        "Return the balance before the update and apply the specified change.",
        bad,
        ref,
        "prove",
        locked_snippets=[prefix + head],
    )


def named(i, t, k, held):
    name = f"ByX{k}"
    family = "select_named" if held else "declare_named"
    parameter = "" if held else f"value: {t}"
    value = k if held else "value"
    prefix = f"""pub struct Point {{ x: {t} }}
pub trait Base {{}}
impl Base for Point as {name} {{}}

#[total]
fn needs_base<T: Base>({parameter}) -> {t}
    ensures {{ result ≡ {value} }}
{{
    {value}
}}

"""
    call = f"needs_base::<{name}>()" if held else f"needs_base::<{name}>({k})"
    task = function(
        DROP,
        family,
        i,
        f"choose() -> {t}",
        f"result ≡ {k}",
        call,
        "needs_base::<Point>()",
        prefix=prefix,
        prompt="Use the named implementation to satisfy the helper bound.",
    )
    if held:
        return replace(task, locked_snippets=[prefix, *task.locked_snippets, call])
    return replace(
        task,
        broken_code=task.reference_code.replace(f" as {name}", ""),
        locked_snippets=[*task.locked_snippets, call, prefix.split("\n\n")[1]],
        prompt="Name the Base implementation to match the existing caller.",
    )


def helper(i, t, k, held):
    body = f"x + {k}" if held else f"x * {k}"
    bound = 100 if held else 255 // k
    prefix = f"""#[total]
fn transform(x: {t}) -> {t}
    requires {{ x ≤ {bound} }}
    ensures {{ result ≡ {body} }}
{{
    {body}
}}

"""
    if held:
        task = function(
            ARITH,
            "infer_helper",
            i,
            f"next(x: {t}) -> {t}",
            f"result ≡ x + {k + 1}",
            "transform(x) + 1",
            "",
            pre="x ≤ 100",
            prefix=prefix,
        )
        return replace(
            task,
            broken_code=task.reference_code.replace(
                f"    ensures {{ result ≡ {body} }}\n", ""
            ),
            locked_snippets=[prefix, *task.locked_snippets, "{ transform(x) + 1 }"],
            prompt=f"Supply the missing helper guarantee. It increases its argument by {k}. Preserve both bodies.",
        )
    task = function(
        ARITH,
        "scale_caller",
        i,
        f"apply(x: {t}) -> {t}",
        f"result ≡ {body}",
        "transform(x)",
        "transform(0)",
        pre=f"x ≤ {bound}",
        prefix=prefix,
        prompt="Pass the correct input to transform.",
    )
    return replace(task, locked_snippets=[prefix, *task.locked_snippets])


def proof_edit(task):
    proof = DEFAULT_PROOF.replace("this_target", task.task_id)
    if task.family == "proof_write":
        bad = proof.replace("as default_tactic", "as")
    elif task.family == "proof_compare":
        bad = proof.replace("Lemmas.Auto", "Lemmas.Missing")
    elif task.family == "proof_sum":
        bad = proof.split("pub from")[0]
    else:
        bad = proof.replace("use auto ", "use missing_tactic ")
    return replace(
        task,
        edit_target="proofs/Lib.antt",
        broken_code=task.reference_code,
        proofs_antt=bad,
        reference_code=proof,
        locked_snippets=[proof.split("pub from")[0].strip()],
        prompt="Restore the core auto tactic as the default for the read-only client.",
    )


def dialect(task):
    return replace(
        task,
        broken_code="#![dialect(Rust)]\n" + task.broken_code,
        prompt="Remove the Rust dialect directive and repair the plain Rattle implementation.",
    )


def held_specialists(i, t, k):
    def make(cat, family, *args, **kw):
        return function(cat, family, i, *args, **kw)

    yield named(i, t, k, True)
    yield generic_drop(i, t, k, True)
    yield make(
        DROP,
        "move_field",
        f"detach(p: Parcel{k}) -> {t}",
        "result ≡ p",
        "p.n",
        "0",
        prefix=record_model("Parcel", k, t),
    )
    yield helper(i, t, k, True)
    yield make(
        ARITH,
        "signed_gap",
        f"distance_{k}(x: i32, y: i32) -> i32",
        "result ≡ y -ℤ x",
        "y - x",
        "x - y",
        pre="(pos 0 ≤ℤ x) × (x <ℤ y)",
    )
    yield make(
        ARITH,
        "infer_product",
        f"area(x: {t}, y: {t}) -> {t}",
        "result ≡ x * y",
        "x * y",
        "result ≡ x",
        pre=f"x * y ≤ {100 + k}",
        fault="contract",
        prompt="Give the exact rectangular area as the postcondition. Preserve the multiplication.",
    )
    yield model_task(i, t, k, "withdraw")
    yield make(
        MUT,
        "swap_cells",
        f"swap_{k}(a: &mut {t}, b: &mut {t})",
        "(a.new ≡ b.old) × (b.new ≡ a.old)",
        "let saved = *a;\n    *a = *b;\n    *b = saved;",
        "*a = *b;\n    *b = *a;",
    )
    yield make(
        MUT,
        "add_shared",
        f"merge(x: &mut {t}, y: &{t})",
        "x.new ≡ x.old + y.now",
        "*x = *x + *y;",
        "*x = *y;",
        pre=f"x.old + y.now ≤ {100 + k}",
    )
    yield proof_edit(
        make(
            SPEC,
            "proof_sum",
            f"double(x: {t}) -> {t}",
            "result ≡ x + x",
            "x + x",
            "",
            pre=f"x ≤ {k}",
        ),
    )
    yield proof_edit(
        make(
            SPEC,
            "proof_some",
            f"box_{k}(x: {t}) -> Option<{t}>",
            "result ≡ Some x",
            "Some(x)",
            "",
        ),
    )
    yield spec_edit(i, t, k, True)
    yield make(
        SAFE,
        "extract_some",
        f"unwrap_{k}(item: Option<{t}>, x: {t}) -> {t}",
        "result ≡ x",
        "match item { Some(v) => v, None => 0 }",
        "0",
        pre="item ≡ Some x",
    )
    yield make(
        SAFE,
        "recover_error",
        f"recover_{k}(item: Result<{t}, {t}>, x: {t}) -> Option<{t}>",
        "result ≡ Some x",
        "match item { Ok(v) => None, Err(e) => Some(e) }",
        "None",
        pre="item ≡ Err x",
    )
    yield dialect(
        make(
            SAFE,
            "plain_signed",
            f"raise_{k}(x: i32) -> i32",
            f"result ≡ x +ℤ pos {k}",
            f"x + {k}",
            "x",
            pre="x <ℤ pos 100",
        )
    )


def record_model(base, k, t):
    name = f"{base}{k}"
    return f"""use core::marker::Model;

#[derive(Drop)]
pub struct {name} {{ n: {t} }}

impl Model for {name} {{
    ghost Value = {{ ℕ }};
    ghost {name} = {{ λ n. n }};
}}

"""


def generic_drop(i, t, k, held):
    if held:
        sig = f"retain_{k}<T: Drop>(unused: T, value: {t}) -> {t}"
        body = "value"
    else:
        sig = f"clear<T: Drop>(unused: T, slot: &mut {t})"
        body = f"*slot = {k};"
    task = function(
        DROP,
        "discard_first" if held else "discard_clear",
        i,
        sig,
        "result ≡ value" if held else f"slot.new ≡ {k}",
        body,
        "",
        prompt="Restore the generic bound that permits discarding the owned argument.",
    )
    return replace(task, broken_code=task.reference_code.replace("T: Drop", "T"))


def spec_edit(i, t, k, held):
    name = f"choose{k}" if held else f"cap{k}"
    expr = f"x {k}" if held else f"{k} y"
    body = (
        f"if x < y {{ x }} else {{ {k} }}"
        if held
        else f"if x < y {{ {k} }} else {{ y }}"
    )
    task = function(
        SPEC,
        "conditional_fallback" if held else "conditional_reward",
        i,
        f"{name}(x: {t}, y: {t}) -> {t}",
        f"result ≡ specs.{name} x y",
        body,
        "",
    )
    reference = spec(name, expr)
    return replace(
        task,
        edit_target="specs/Lib.antt",
        broken_code=task.reference_code,
        reference_code=reference,
        specs_antt=reference.replace(") " + expr, ") y x"),
        locked_snippets=[f"abbrev pub {name} : ℕ → ℕ → ℕ"],
        prompt="Align both branches of the specification with the fixed client.",
    )


def training_specialists(i, t, k):
    def make(cat, family, *args, **kw):
        return function(cat, family, i, *args, **kw)

    yield named(i, t, k, False)
    yield generic_drop(i, t, k, False)
    yield helper(i, t, k, False)
    yield model_task(i, t, k, "deposit")
    yield spec_edit(i, t, k, False)
    yield proof_edit(
        make(
            SPEC, "proof_write", f"write(x: &mut {t})", f"x.new ≡ {k}", f"*x = {k};", ""
        ),
    )
    yield proof_edit(
        make(
            SPEC,
            "proof_compare",
            f"before(x: {t}) -> bool",
            f"result ≡ ltb {k} x",
            f"{k} < x",
            "",
        ),
    )
    yield dialect(
        make(
            SAFE,
            "plain_option",
            f"absent_{k}(x: Option<{t}>) -> {t}",
            f"result ≡ {k}",
            f"match x {{ Some(v) => v, None => {k} }}",
            "0",
            pre="x ≡ None",
        )
    )
    yield make(
        SAFE,
        "map_success",
        f"convert_{k}(r: Result<{t}, {t}>, x: {t}) -> {t}",
        "result ≡ x",
        "match r { Ok(v) => v, Err(e) => e }",
        "0",
        pre="r ≡ Ok x",
    )
    yield make(
        SAFE,
        "option_to_error",
        f"reject(x: Option<{t}>) -> Result<{t}, {t}>",
        f"result ≡ Err {k}",
        f"match x {{ Some(v) => Ok(v), None => Err({k}) }}",
        f"Ok({k})",
        pre="x ≡ None",
    )
    yield make(
        ARITH,
        "signed_add",
        f"combine_{k}(x: i32, y: i32) -> i32",
        "result ≡ x +ℤ y",
        "x + y",
        "x",
        pre=f"((pos 0 ≤ℤ x) × (x <ℤ pos {k})) × ((pos 0 ≤ℤ y) × (y ≤ℤ pos 100))",
    )
    yield make(
        ARITH,
        "signed_sub",
        f"lower_{k}(x: i32) -> i32",
        f"result ≡ x -ℤ pos {k}",
        f"x - {k}",
        "x",
        pre=f"pos {k} ≤ℤ x",
    )
    yield make(
        ARITH,
        "infer_square",
        f"square(x: {t}) -> {t}",
        "result ≡ x * x",
        "x * x",
        "result ≡ x",
        pre=f"x * x ≤ {100 + k}",
        fault="contract",
        prompt="Specify the square of the input exactly. Keep the body.",
    )
    yield make(
        MUT,
        "read_twice",
        f"twice_{k}(x: &{t}) -> {t}",
        "result ≡ x.now + x.now",
        "*x + *x",
        "*x",
        pre="x.now ≤ 100",
    )
    yield make(
        MUT,
        "mirror",
        f"fill(a: &mut {t}, b: &mut {t})",
        f"(a.new ≡ {k}) × (b.new ≡ {k})",
        f"*a = {k};\n    *b = *a;",
        f"*a = {k};",
    )
    yield make(
        MUT,
        "return_new",
        f"bump(a: &mut {t}) -> {t}",
        f"(a.new ≡ a.old + {k}) × (result ≡ a.new)",
        f"*a = *a + {k};\n    *a",
        f"let n = *a;\n    *a = n + {k};\n    n",
        pre="a.old ≤ 100",
    )
    yield make(
        MUT,
        "multiply_cell",
        f"grow(a: &mut {t})",
        f"a.new ≡ a.old * {k}",
        f"*a = *a * {k};",
        f"*a = {k};",
        pre=f"a.old ≤ {255 // k}",
    )
    yield make(
        DROP,
        "owned_wrap",
        f"pack(x: {t}) -> Option<Boxed{k}>",
        "result ≡ Some x",
        f"Some(Boxed{k} {{ n: x }})",
        "None",
        prefix=record_model("Boxed", k, t),
    )
    yield make(
        DROP,
        "discard_nested",
        f"release(p: Outer{k}) -> {t}",
        f"result ≡ {k}",
        str(k),
        "",
        prefix=f"#[derive(Drop)]\npub struct Inner{k} {{ n: {t} }}\n#[derive(Drop)]\npub struct Outer{k} {{ inner: Inner{k} }}\n\n",
        fault="drop",
    )
    yield make(
        ARITH,
        "subtract_sum",
        f"rest(x: {t}, y: {t}) -> {t}",
        f"result ≡ x - (y + {k})",
        f"x - (y + {k})",
        "x - y",
        pre=f"y + {k} ≤ x",
    )
    yield make(
        SAFE,
        "early_return",
        f"select_{k}(x: {t}, y: {t}) -> {t}",
        "result ≡ y",
        "if x < y { return y; }\n    y",
        "if x < y { return x; }\n    y",
    )
    yield make(
        ARITH,
        "staged_scale",
        f"expand(x: {t}) -> {t}",
        f"result ≡ (x + {k}) * 2",
        f"let n = x + {k};\n    n * 2",
        f"x + {k} * 2",
        pre="x ≤ 80",
    )


def validation(i):
    t, k = TYPES[i % 5], i + 2
    yield function(
        ARITH,
        "triple",
        i,
        f"triple_{k}(x: {t}) -> {t}",
        "result ≡ x + x + x",
        "x + x + x",
        "x + x",
        pre="x ≤ 80",
    )
    yield function(
        MUT,
        "reset_pair",
        i,
        f"drain(a: &mut {t}, b: &mut {t}) -> {t}",
        f"(result ≡ a.old) × ((a.new ≡ {k}) × (b.new ≡ a.old))",
        f"*b = *a;\n    *a = {k};\n    *b",
        f"*a = {k};\n    *b = *a;\n    *b",
    )
    yield function(
        SAFE,
        "nested_option",
        i,
        f"nest_{k}(x: {t}) -> Option<Option<{t}>>",
        "result ≡ Some (Some x)",
        "Some(Some(x))",
        "Some(None)",
    )
    yield function(
        DROP,
        "discard_optional",
        i,
        f"forget(p: Option<Tag{k}>) -> bool",
        f"result ≡ ltb {k} 100",
        f"{k} < 100",
        f"{k} > 100",
        fault="drop",
        prefix=f"#[derive(Drop)]\npub struct Tag{k} {{ n: {t} }}\n\n",
    )
    yield function(
        MUT,
        "shared_result",
        i,
        f"load_{k}(x: &{t}) -> Result<{t}, {t}>",
        "result ≡ Ok x.now",
        "Ok(*x)",
        "Err(*x)",
    )


def function_locks(code):
    """Extract complete declarations through the opening brace of each body."""
    clean = strip_comments(code)
    masked = re.sub(r'"(?:\\.|[^"\\])*"', lambda m: " " * len(m[0]), clean)
    locks = []
    for fn in re.finditer(r"(?m)^[ \t]*(?:#\[[^\]]+\]\s*)*(?:pub\s+)?fn\s+\w+", masked):
        depth = 0
        for token in re.finditer(r"[{};]", masked[fn.end() :]):
            pos = fn.end() + token.start()
            if depth == 0:
                if token[0] == ";":
                    locks.append(clean[fn.start() : pos + 1].strip())
                    break
                if token[0] == "{" and not re.search(
                    r"\b(?:requires|ensures)\s*$", masked[:pos]
                ):
                    locks.append(clean[fn.start() : pos + 1].strip())
                    break
            depth += 1 if token[0] == "{" else -1 if token[0] == "}" else 0
        else:
            return []
    return locks


def mine(existing=()):
    tests = rattle_root() / "tests"
    if not tests.is_dir():
        raise FileNotFoundError(f"Missing Rattle test sources at {tests}")
    paths = {t.task_id.removeprefix("source_") for t in existing}
    seen = {
        normalize(c)
        for t in existing
        for c in (*t.files().values(), t.reference_code)
        if c
    }
    for folder in ("first_programs", "programs"):
        for path in sorted((tests / folder).rglob("*.rt")):
            source = path.relative_to(tests).as_posix()
            code = path.read_text(encoding="utf-8")
            if (
                source in paths
                or len(code) > 5000
                or "SPDX-License-Identifier: Apache-2.0" not in code
            ):
                continue
            clean = strip_comments(code)
            if normalize(code) in seen or re.search(
                r"\bmod\b|specs\.|dialect\(|fn main\(", clean
            ):
                continue
            locks = function_locks(code)
            if not any("#[total]" in lock and "ensures" in lock for lock in locks):
                continue
            mutations = [
                (
                    r"#\[derive\(Drop\)\]",
                    "",
                    "Restore the missing ownership derivation.",
                ),
                (
                    r"(?m)^(\s*\w+) \+ (\w+)\s*$",
                    r"\1 - \2",
                    "Repair the arithmetic in the return expression.",
                ),
                (r"(?m)^(\s*)\d+[ \t]*$", r"\g<1>0", "Correct the returned constant."),
                (
                    r"(?m)^(\s*)(\w+)\((\w+)\)[ \t]*$",
                    r"\1\2()",
                    "Restore the missing call argument.",
                ),
                (r"#!\[targets\([^]]+\)\]", "", "Restore the target directive."),
            ]
            for pattern, sub, prompt in mutations:
                broken = re.sub(pattern, sub, code, count=1)
                if (
                    normalize(broken) in seen
                    or normalize(broken) == normalize(code)
                    or function_locks(broken) != locks
                ):
                    continue
                task = RattleTask(
                    "source_" + source,
                    SAFE,
                    "source_contract",
                    prompt,
                    broken,
                    code,
                    "prove",
                    use_std="std::" in code,
                    locked_snippets=locks,
                )
                if check_rattle_anti_cheat(code, task)[0]:
                    break
                paths.add(source)
                seen.update([normalize(code), normalize(broken)])
                yield task
                break


def context(seed, pool=examples):
    # Select standalone files from other families in the same split. Estimate token
    # count using lexical tokens plus line breaks and indentation.
    rng = random.Random(seed.task_id)
    parts = []
    size = 0
    indices = list(range(24) if pool is examples else range(12, 72))
    rng.shuffle(indices)
    for i in indices:
        for other in pool(i):
            if (
                other.family == seed.family
                or other.family in GREEN
                or other.edit_target != "lib.rt"
                or other.specs_antt
                or other.category == seed.category
            ):
                continue
            path = f"modules/{other.task_id}/src/lib.rt"
            block = f"### File `{path}` (read-only)\n```rattle\n{other.reference_code.strip()}\n```"
            parts.append(block)
            size += len(re.findall(r"\w+|[^\s\w]|\n", block))
            if size >= 7000:
                return "\n\n".join(parts)
    raise ValueError("Insufficient context files")


def chat(task, long, pool=examples):
    messages = build_rattle_initial_messages(task)
    if long:
        messages[1]["content"] = context(task, pool) + "\n\n" + messages[1]["content"]
    lang = "antt" if task.edit_target.endswith(".antt") else "rattle"
    messages.append(
        {
            "role": "assistant",
            "content": f"```{lang}\n{task.reference_code.strip()}\n```",
        }
    )
    return {
        "task_id": task.task_id,
        "root_task_id": task.task_id,
        "family_id": task.family,
        "category": task.category,
        "lang": "rattle",
        "source_file": task.task_id.removeprefix("source_")
        if task.family == "source_contract"
        else "generate_eval_rattle_v1.py",
        "mode": "greenfield" if task.family in GREEN else "reference",
        "kind": "single_turn",
        "long_context": long,
        "messages": messages,
    }


def audit(held, train, val):
    assert Counter(t.category for t in held) == dict.fromkeys(CATEGORIES, 10)
    all_tasks = held + train + val
    assert len({t.task_id for t in all_tasks}) == len(all_tasks)
    assert len({normalize(t.reference_code) for t in all_tasks}) == len(all_tasks)
    h, tr, v = ({t.family for t in split} for split in (held, train, val))
    assert len(h) >= 25 and len(tr) >= 40 and len(v) >= 5
    assert not h & tr
    assert not h & v
    assert not tr & v
    assert all(t.locked_snippets for t in all_tasks)
    protected = {
        normalize(code)
        for t in held
        for code in [*t.files().values(), t.reference_code]
        if code
    }
    for task in all_tasks:
        current = task.files()[task.edit_target]
        assert not check_rattle_anti_cheat(task.reference_code, task)[0], task.task_id
        assert normalize(current) != normalize(task.reference_code), task.task_id
        if task.family in GREEN:
            assert not any(task.files().values())
    for task in train + val:
        assert (task.family in GREEN) == (not task.files()[task.edit_target])
        assert protected.isdisjoint(
            normalize(c) for c in [*task.files().values(), task.reference_code]
        )


def verify(task, threads=4):
    for fixed, code in [
        (True, task.reference_code),
        (False, task.files()[task.edit_target]),
    ]:
        if not code:
            continue
        result = verify_rattle_solution(task, code, threads=threads)
        if result.infra_error or result.diagnostics.startswith("TIMEOUT"):
            raise RuntimeError(f"{task.task_id} {fixed=}: {result.diagnostics[:2400]}")
        if result.passed != fixed:
            # Upstream files can need extra dependencies or have redundant derives.
            if task.family == "source_contract":
                return False
            raise RuntimeError(f"{task.task_id} {fixed=}: {result.diagnostics[:2400]}")

    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mine", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DATA)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    held = list(benchmark())
    train = [t for i in range(24) for t in examples(i)]
    val = [t for i in range(12) for t in validation(i)]
    if args.mine:
        train.extend(mine(held + train + val))
    audit(held, train, val)
    if args.verify:
        check = partial(verify, threads=2 if args.workers > 1 else 4)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            tasks = held + train + val
            rejected = set()
            for i, (task, valid) in enumerate(
                zip(tasks, pool.map(check, tasks), strict=True), 1
            ):
                if not valid:
                    rejected.add(task.task_id)
                if i % 25 == 0:
                    print(f"Verified {i} tasks", flush=True)
        if rejected:
            print(f"Skipped {len(rejected)} mined files that failed verification")
            train = [t for t in train if t.task_id not in rejected]
            audit(held, train, val)
    rng = random.Random(42)
    summary = {
        "verified": args.verify,
        "eval": len(held),
        "eval_families": Counter(t.family for t in held),
        "categories": Counter(t.category for t in held),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {"eval_rattle_v1": [t.to_dict() for t in held]}
    for split, tasks in (("train", train), ("val", val)):
        rng.shuffle(tasks)
        long_ids = set(rng.sample(range(len(tasks)), round(len(tasks) * 0.08)))
        pool = examples if split == "train" else validation
        rows = [chat(t, i in long_ids, pool) for i, t in enumerate(tasks)]
        outputs["rattle_v1_" + split] = rows
        summary[split] = {
            "count": len(rows),
            "greenfield": sum(r["mode"] == "greenfield" for r in rows),
            "long_context": sum(r["long_context"] for r in rows),
            "families": Counter(t.family for t in tasks),
        }
    for name, rows in outputs.items():
        (args.output_dir / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
    report = json.dumps(summary, indent=2)
    (args.output_dir / "rattle_v1_summary.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
