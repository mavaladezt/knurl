"""Generate held-out Rattle repairs. Use --verify on a provisioned Linux host."""

import argparse
import ast
import hashlib
import json
from itertools import product
import re
import sys
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA.parent))

from data import generate_eval_rattle_v1 as v1
from data import generate_rattle_v2_extra as extra
from data.generate_eval_rattle_v1 import ARITH, DROP, MUT, SAFE, SPEC, function
from verifier.rattle_sandbox import DEFAULT_PROOF, RattleTask, check_rattle_anti_cheat, rattle_root, strip_comments

OUTPUT = DATA / "eval_rattle_v2.jsonl"

# Natural subtraction truncates at zero. Each row gives a separate theorem,
# optionally followed by its hypothesis. No machine-word bounds in the theorem.
LAWS = """
rotate_sum | x + (y + z) ≡ z + x + y
shuffle_pairs | (x + y) + (z + w) ≡ (w + y) + (x + z)
double_pair | (x + y) + (x + y) ≡ x + x + (y + y)
weighted_split | (x + y) + (y + z) + (z + x) ≡ (x + y + z) + (x + y + z)
cancel_prefix | (z + x) - (z + y) ≡ x - y
nested_debit | (x - y) - z ≡ x - (z + y)
difference_scale | (x + x) - (y + y) ≡ (x - y) + (x - y)
gap_bound | x - (y + z) ≤ x - y
sum_bound | (x + y) - z ≤ x + (y - z)
triangle_gap | x - z ≤ (x - y) + (y - z)
split_gap | (x + y) - (z + w) ≤ (x - z) + (y - w)
cover | x ≤ y + (x - y)
overlap_bound | x - (x - y) ≤ y
balance_gap | x + (y - x) ≡ y + (x - y)
minimum_symmetry | x - (x - y) ≡ y - (y - x)
absorb_minimum | (y + (x - y)) - ((y + (x - y)) - x) ≡ x
absorb_maximum | x + ((y - (y - x)) - x) ≡ x
floor_twice | z + ((z + (x - z)) - z) ≡ z + (x - z)
cap_twice | y - (y - (y - (y - x))) ≡ y - (y - x)
triple_complement | x - (x - (x - y)) ≡ x - y
partition | (x - y) + (x - (x - y)) ≡ x
range_sum | (x - (x - y)) + (y + (x - y)) ≡ x + y
disjoint_gaps | (x - y) - (y - x) ≡ x - y
excess | (x + (y - x)) - y ≡ x - y
monotone_credit | z + x ≤ y + z | x ≤ y
monotone_debit | x - z ≤ y - z | x ≤ y
reverse_cost | (z + w) - y ≤ (z + w) - x | x ≤ y
weighted_order | x + (x + z) ≤ y + (z + y) | x ≤ y
bounded_remainder | x - y ≤ z | x ≤ y + z
recover_total | (x - y) + y ≡ x | y ≤ x
recover_offset | (x + z) - y ≡ z + (x - y) | y ≤ x
high_branch | y - (y - x) ≡ y | y ≤ x
equal_budget | (z - x) - y ≡ 0 | z ≡ x + y
transfer | (x - z) + (y + z) ≡ y + x | z ≤ x
remaining_fuel | (x - (y + z)) + y ≡ x - z | y + z ≤ x
offset_order | x ≤ y + z | x - z ≤ y
cancel_order | y ≤ x | z + y ≤ x + z
step_budget | x + x + y ≤ z + x | y + x ≤ z
split_budget | (z - x) + (z - y) ≡ z | x + y ≡ z
symmetric_distance | (x - y) + (y - x) ≤ x + y
"""


def nat(expr):
    """Evaluate the fixed numeral example with truncated subtraction."""
    node = ast.parse(expr, mode="eval").body

    def visit(n):
        if isinstance(n, ast.Constant):
            return n.value
        a, b = visit(n.left), visit(n.right)
        return a + b if isinstance(n.op, ast.Add) else max(0, a - b)

    return visit(node)


def holds(statement):
    left, op, right = re.split(" ([≡≤]) ", statement)
    return nat(left) == nat(right) if op == "≡" else nat(left) <= nat(right)


def proofs():
    imports = DEFAULT_PROOF + """
from Prim.Native.Nat use ℕ, ◌+◌, ◌-◌, ◌≤◌
from std.Path use ◌≡◌

"""
    for line in LAWS.strip().splitlines():
        label, claim, *condition = map(str.strip, line.split("|"))
        name = "law_" + label
        args = " ".join(c for c in "xyzw" if c in claim + "".join(condition))
        premise = f"({condition[0]}) → " if condition else ""
        binding = args + (" h" if condition else "")
        head = f"{imports}pub {name} : ({args} : ℕ) → {premise}{claim}\n{name} {binding} ="
        # The client checks a concrete instance. The independent AnTT declaration
        # must establish the universal claim, even when the example is trivial.
        choices = ["352147689", "532147689", "725134689", "125346789"]
        for values in product(*choices[:len(args.split())]):
            table = str.maketrans(dict(zip(args.split(), values, strict=True)))
            if not condition or holds(condition[0].translate(table)):
                break
        else:
            raise ValueError(name)
        left, op, right = re.split(" ([≡≤]) ", claim.translate(table))
        client = function(SPEC, name, 0, f"sample_{label}() -> u32",
                          f"(result ≡ {left}) × (result {op} {right})", str(nat(left)), "0")
        # Some repairs need the argument list reconstructed as well.
        lock = head.split("\n" + name + " ")[0] if condition else head
        broken = lock + ("\n" + name + " x = x\n" if condition else " refl\n")
        yield RattleTask(name + "_000", SPEC, name,
                         f"Complete {name} over natural numbers. Subtraction truncates at zero.",
                         client.reference_code, head + " grind_qf\n", "prove",
                         proofs_antt=broken, edit_target="proofs/Lib.antt",
                         locked_snippets=[lock])


    yield from invariants()


def invariants():
    # (initial balance, step, conserved equation, final balance)
    for label, start, step, equation, post in [
        ("double_count", "0", "+= 2", "b ≡ i + i", "limit + limit"),
        ("odd_count", "1", "+= 2", "b ≡ i + i + 1", "limit + limit + 1"),
        ("triple_count", "0", "+= 3", "b ≡ i + i + i", "limit + limit + limit"),
        ("match_fund", "limit", "+= 1", "b - i ≡ n", "limit + limit"),
        ("parallel_fund", "limit", "+= 2", "b ≡ n + (i + i)", "limit + (limit + limit)"),
        ("drain", "limit", "-= 1", "b + i ≡ n", "0"),
        ("drain_pair", "limit + limit", "-= 2", "b + i + i ≡ n + n", "0"),
        ("retain_half", "limit + limit", "-= 1", "n + n ≡ i + b", "limit"),
        ("retain_fee", "limit + limit + 1", "-= 2", "b + (i + i) ≡ n + n + 1", "1"),
        ("reserve_third", "limit + limit + limit", "-= 2", "b + i + i ≡ n + n + n", "limit"),
    ]:
        name = "loop_" + label
        body = f"""let mut index = 0;
    let mut balance: u32 = {start};
    while index < limit {{
        balance {step};
        index += 1;
    }}
    balance"""
        bounds = {
            "double_count": "result ≤ 200",
            "drain_pair": "result ≤ limit",
            "match_fund": "limit + 1 ≤ result + 1",
            "odd_count": "1 ≤ result",
            "triple_count": "limit + limit ≤ result",
            "retain_half": "result + limit ≤ 200",
            "reserve_third": "result + result ≤ 200",
        }
        contract = f"result ≡ {post}"
        if label in bounds:
            contract = f"({contract}) × ({bounds[label]})"
        client = function(SPEC, name, 0, f"{name}(limit: u32) -> u32",
                          contract, body, body, pre="limit ≤ 100")
        head = f"""from RattleGenerated.Prelude use ThisTarget
mod invariants ⦃this_target : ThisTarget⦄ where

from Rattle.candidate.crate.given use {name}-given
from Prim.Native.Nat use ℕ, ◌+◌, ◌-◌, ◌≤◌
from std.Path use ◌≡◌

abbrev pub {name} {{𝓁}} : {name}-given {{𝓁, _}}
{name} = record {{
  loop-index = λ now. (now.index ≤ now.limit) ×"""
        tail = "loop-index-measure = λ now. now.limit - now.index;\n}"
        relation = equation.replace("i", "now.index").replace("b", "now.balance")
        relation = re.sub(r"\bn\b", "now.limit", relation)
        proof = f"{head} ({relation});\n  {tail}\n"
        lhs, rhs = relation.split(" ≡ ")
        broken = proof.replace(relation, f"1 + ({lhs}) ≡ {rhs}")
        yield RattleTask(name + "_000", SPEC, name,
                         f"Find the balance invariant for {name}. Keep the index bound and measure.",
                         client.reference_code, proof, "prove", edit_target="proofs/Invariants.antt",
                         invariants_antt=broken,
                         locked_snippets=[head, tail])


def repairs():
    owners = [
        ("single", "", "a: T"),
        ("twins", "", "a: T, b: T"),
        ("reading", "", "p: Reading1"),
        ("notice", "enum Notice { Closed, Due(u32) }", "n: Notice"),
        ("queue", "enum Queue { Idle, Next(u32), End }", "a: Queue, b: Queue"),
    ]
    for kind, decl, args in owners:
        for action, ret, body, post in [
            ("credit", "u32", "x + y", "x + y"),
            ("compare", "bool", "x < y", "ltb x y"),
            ("refund", "Option<u32>", "Some(y - x)", "Some (y - x)"),
            ("double", "u32", "x + x + y", "x + x + y"),
            ("reserve", "bool", "x + 1 <= y", "leb (x + 1) y"),
        ]:
            name = f"dispose_{kind}_{action}"
            if kind == "reading":
                prefix = v1.record_model("Reading", 1, "u32")
                task = function(DROP, name, 0, f"{name}({args}, y: u32) -> {ret}",
                                "result ≡ " + post.replace("x", "p"),
                                body.replace("x", "p.n"), body.replace("x", "y"),
                                prefix=prefix, pre="(p ≤ y) × (y ≤ 100)",
                                prompt=f"Use the owned reading in {name} to satisfy its model contract.")
                task.locked_snippets.append(prefix)
                yield task
                continue
            if not decl:
                task = function(DROP, name, 0, f"{name}<T: Drop>({args}, x: u32, y: u32) -> {ret}",
                                f"result ≡ {post}", body, body, pre="(x ≤ y) × (y ≤ 100)",
                                prompt=f"Restore the bound needed to discard the generic inputs of {name}.")
                task.broken_code = task.reference_code.replace("T: Drop", "T")
                task.locked_snippets.append("{\n    " + body + "\n}")
                yield task
                continue
            prefix = f"#[derive(Drop)]\npub {decl}\n\n"
            task = function(DROP, name, 0, f"{name}({args}, x: u32, y: u32) -> {ret}",
                            f"result ≡ {post}", body, body, prefix=prefix,
                            pre="(x ≤ y) × (y ≤ 100)", fault="drop")
            task.prompt = f"Allow {name} to discard its owners. Preserve the calculation and type."
            task.locked_snippets.append("{\n    " + body + "\n}")
            yield task

    for label, expr in [
        ("margin", "y - x"), ("subtotal", "x + y"), ("weighted", "x + x + y"),
        ("refund", "y - x + z"), ("remaining", "z - (y - x)"),
    ]:
        for op, formula in [
            ("scale", "v + v"), ("offset", "z + v + 1"), ("combine", "v + x + y"),
            ("rebate", "(v + z) - y"), ("triple", "v + (v + v)"),
        ]:
            name = f"invoice_{label}_{op}"
            body = f"let v = {expr};\n    {formula}"
            yield function(ARITH, name, 0, f"{name}(x: u32, y: u32, z: u32) -> u32",
                           "result ≡ " + formula.replace("v", f"({expr})"),
                           body, body.replace(expr, "x", 1),
                           pre="(x ≤ y) × ((y ≤ z) × (z ≤ 100))",
                           prompt=f"Repair the intermediate value in {name} under the ordered input bounds.")

    for operation, update in [
        ("join", "a + b"), ("gap", "b - a"), ("reset", "0"),
        ("grow", "a + a + 1"), ("adjust", "b - a + 2"),
    ]:
        for output, value in [
            ("prior", "a"), ("delta", "b - a"), ("sum", "a + b"),
            ("after", "*slot"), ("combined", "*slot + a"),
        ]:
            name = f"register_{operation}_{output}"
            body = f"let a = *slot;\n    let b = *source;\n    *slot = {update};\n    {value}"

            def model(s):
                return re.sub(r"\bb\b", "source.now", re.sub(r"\ba\b", "slot.old", s)).replace("*slot", "slot.new")

            yield function(MUT, name, 0, f"{name}(slot: &mut u32, source: &u32) -> u32",
                           f"(slot.new ≡ {model(update)}) × (result ≡ {model(value)})",
                           body, body.replace(f"= {update};", "= b;", 1),
                           pre="(slot.old ≤ source.now) × (source.now ≤ 100)",
                           prompt=f"Repair {name} so both the new slot and return value satisfy the model.")

    for label, cost in [
        ("fee", "y"), ("combined", "y + z"), ("premium", "y + y + z"),
        ("fixed", "y + z + z + 3"), ("scaled", "z + (z + y)"),
    ]:
        for mode, formula in [
            ("change", "v + 1"), ("credit", "v + y + z"), ("double", "v + v"),
            ("receipt", "Some(v + z)"), ("threshold", "v < z"),
        ]:
            name = f"protected_{label}_{mode}"
            ret = {"receipt": "Option<u32>", "threshold": "bool"}.get(mode, "u32")
            diff = f"x - ({cost})"
            post = {"receipt": f"Some (({diff}) + z)", "threshold": f"ltb ({diff}) z"}.get(
                mode, formula.replace("v", f"({diff})"))
            guard = f"if x < {cost} {{ 0 }} else {{ {diff} }}"
            task = function(SAFE, name, 0, f"{name}(x: u32, y: u32, z: u32) -> {ret}",
                            f"result ≡ {post}", f"let v = {guard};\n    {formula}",
                            f"let v = {diff};\n    {formula}",
                            pre="(x ≤ 100) × ((y ≤ 100) × (z ≤ 100))",
                            prompt=f"Guard the unsigned deduction in {name} and use plain Rattle.")
            if mode in ("receipt", "threshold"):
                task.broken_code = extra.DIALECT + task.broken_code
            yield task


def digest(text):
    return hashlib.sha256(text.strip().encode()).hexdigest()


def keys(row):
    if isinstance(row, RattleTask):
        row = row.to_dict()
    family = row.get("family_id") or row.get("family")
    if not family or not row["task_id"]:
        raise ValueError("Missing task or family")
    for field in ("task_id", "root_task_id"):
        if row.get(field):
            yield "task_id", row[field]
    for value in {family, row.get("family"), row.get("base_family")} - {None}:
        yield "family_id", value
        yield "base_family", re.sub(r"_\d+$", "", value)
    if row.get("prompt"):
        yield "prompt_hash", digest(row["prompt"])
    if "messages" in row:
        files = []
        for msg in row["messages"]:
            content = msg["content"]
            if msg["role"] == "user":
                yield "prompt_hash", digest(content)
                yield "prompt_hash", digest(content.split("\n\n### ")[0])
            blocks = extra.BLOCK.findall(content)
            if len(blocks) != len(re.findall(r"```(?:rattle|antt)\b", content)):
                raise ValueError("Malformed code fence " + row["task_id"])
            files.extend((lang == "antt", code) for lang, code in blocks)
        if not extra.BLOCK.fullmatch(row["messages"][-1]["content"]):
            raise ValueError("Missing chat reference " + row["task_id"])
    else:
        if not row["reference_code"] or not row["prompt"]:
            raise ValueError("Missing reference or prompt")
        files = [(row.get("edit_target", "").endswith(".antt"), row["reference_code"])]
        for field in ("broken_code", "specs_antt", "proofs_antt", "invariants_antt", "test_main"):
            if row.get(field):
                files.append((field.endswith("_antt"), row[field]))
    for antt, code in files:
        yield "code_hash", digest(code)
        yield from extra.code_keys(code, antt)
        clean = strip_comments(code, antt)
        pattern = r"(?m)^\s*(?:abbrev\s+)?(?:pub\s+)?([\w'-]+)\s*:" if antt else r"\bfn\s+(\w+)"
        for name in re.findall(pattern, clean):
            yield "symbol", name


def existing():
    # Train generators in this checkout share the v1 eval module and v2 extra module.
    # Refuse unaccounted generator additions until their template ranges are known.
    for path in DATA.glob("generate*rattle*.py"):
        if path.name not in {Path(__file__).name, Path(v1.__file__).name, Path(extra.__file__).name}:
            raise ValueError(f"Unaudited generator {path}")
    yield from v1.benchmark()
    for i in range(24):
        yield from v1.examples(i)
    for i in range(72):
        yield from v1.validation(i)
    yield from extra.tasks()

    summary = json.loads((DATA / "rattle_v2_summary.json").read_text())
    expected = {"eval_rattle_v1.jsonl": 50, "train_rattle_v2_extra.jsonl": summary["extra"]["count"]}
    for split in ("train", "val"):
        expected[f"rattle_v2_{split}.jsonl"] = summary[split]["count"]
        expected[f"rattle_v1_{split}.jsonl"] = json.loads(
            (DATA / "rattle_v1_summary.json").read_text())[split]["count"]
    paths = set(DATA.glob("*rattle*.jsonl")) | {DATA / name for name in expected}
    for path in sorted(paths - {OUTPUT}):
        rows = extra.read(path)
        if not rows or len(rows) != expected.get(path.name, len(rows)):
            raise ValueError(f"Unexpected dataset size {path}")
        yield from rows


def audit(tasks):
    seen = {key for row in existing() for key in keys(row)}
    counts = Counter(t.category for t in tasks)
    if counts != {SPEC: 50, DROP: 25, ARITH: 25, MUT: 25, SAFE: 25}:
        raise ValueError(counts)
    for t in tasks:
        current = t.files()[t.edit_target]
        if (not t.locked_snippets or not current or
                v1.normalize(current) == v1.normalize(t.reference_code) or
                check_rattle_anti_cheat(t.reference_code, t)[0]):
            raise ValueError(f"Invalid repair {t.task_id}")
        fingerprints = set(keys(t))
        extra.disjoint(fingerprints, seen)
        seen.update(fingerprints)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    tasks = [*proofs(), *repairs()]
    counts = audit(tasks)
    if args.verify:
        if (rattle_root() / "build/rattle").is_file():
            for task in tasks:
                v1.verify(task)
            print("Verified references and rejected broken targets")
        else:
            print("Skipping live verification (build/rattle absent)")
    OUTPUT.write_text("".join(json.dumps(t.to_dict(), ensure_ascii=False) + "\n" for t in tasks))
    print(len(tasks), dict(counts), "overlap=0")


if __name__ == "__main__":
    main()
