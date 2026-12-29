import json
import re
from collections import Counter
from itertools import product

import pytest

from data import generate_eval_rattle_v2 as gen
from eval.run_rattle_eval import build_rattle_initial_messages, load_rattle_dataset
from verifier.rattle_sandbox import check_rattle_anti_cheat


@pytest.fixture(scope="module")
def tasks():
    return load_rattle_dataset(gen.OUTPUT)


@pytest.mark.skipif(
    not (gen.DATA / "rattle_v1_train.jsonl").is_file(),
    reason="requires local training corpus data/rattle_v1_train.jsonl",
)
def test_schema_and_leakage(tasks):
    assert tasks == [*gen.proofs(), *gen.repairs()]
    assert gen.audit(tasks) == {
        gen.SPEC: 50, gen.DROP: 25, gen.MUT: 25, gen.ARITH: 25, gen.SAFE: 25,
    }
    schema = json.loads((gen.DATA / "eval_rattle_v1.jsonl").read_text().splitlines()[0])
    for line, task in zip(gen.OUTPUT.read_text().splitlines(), tasks, strict=True):
        assert json.loads(line).keys() == schema.keys()
        assert task.edit_target in build_rattle_initial_messages(task)[1]["content"]


def test_repair_structure(tasks):
    pairs = {"(": ")", "[": "]", "{": "}", "⦃": "⦄"}
    for t in tasks:
        current = t.files()[t.edit_target]
        assert t.verify_mode == "prove"
        assert t.locked_snippets and current
        assert gen.v1.normalize(current) != gen.v1.normalize(t.reference_code)
        assert not check_rattle_anti_cheat(t.reference_code, t)[0]
        assert check_rattle_anti_cheat("", t)[0]
        for code in [t.reference_code, *t.files().values()]:
            stack = []
            for c in code:
                if c in pairs:
                    stack.append(pairs[c])
                elif c in pairs.values():
                    assert stack.pop() == c, t.task_id
            assert not stack
        client = t.reference_code if t.edit_target == "lib.rt" else t.broken_code
        assert client.startswith(gen.v1.HEADER)
        assert "#[total]\npub fn " in client and "ensures {" in client
        assert (t.category == gen.SPEC) == t.edit_target.endswith(".antt")


def test_formal_statements(tasks):
    proofs = [t for t in tasks if t.category == gen.SPEC]
    assert Counter(t.edit_target for t in proofs) == {
        "proofs/Lib.antt": 40, "proofs/Invariants.antt": 10,
    }
    for t in proofs:
        if t.invariants_antt:
            assert f"{t.family}-given" in t.reference_code
            assert "loop-index-measure = λ now. now.limit - now.index" in t.reference_code
            assert "while index < limit" in t.broken_code
            continue
        declaration, binding = t.reference_code.strip().splitlines()[-2:]
        assert declaration in t.proofs_antt
        signature, *conditions, goal = declaration.split(" → ")
        args = re.fullmatch(rf"pub {t.family} : \(([xyzw ]+) : ℕ\)", signature)[1]
        assert binding == f"{t.family} {args}" + (" h" if conditions else "") + " = grind_qf"
        witnesses = 0
        for values in product("01234", repeat=len(args.split())):
            table = str.maketrans(dict(zip(args.split(), values, strict=True)))
            if all(gen.holds(c[1:-1].translate(table)) for c in conditions):
                assert gen.holds(goal.translate(table)), (t.family, values)
                witnesses += 1
        assert witnesses


def test_invariants_on_traces(tasks):
    for t in tasks:
        if not t.invariants_antt:
            continue
        start = re.search(r"balance: u32 = (.*);", t.broken_code)[1]
        sign, step = re.search(r"balance ([+-])= (\d+);", t.broken_code).groups()
        for limit in (0, 1, 4, 100):
            balance = gen.nat(start.replace("limit", str(limit)))
            for index in range(limit + 1):
                for proof in (t.reference_code, t.invariants_antt):
                    equation = re.search(r"× \((.*)\);", proof)[1]
                    for name, value in (("limit", limit), ("balance", balance), ("index", index)):
                        equation = equation.replace("now." + name, str(value))
                    assert gen.holds(equation) == (proof == t.reference_code)
                if index < limit:
                    balance += int(step) if sign == "+" else -int(step)
                    assert 0 <= balance < 2**32
            post = re.search(r"result ≡ (.*?)(?:\) ×| \})", t.broken_code)[1]
            assert balance == gen.nat(post.replace("limit", str(limit)))


@pytest.mark.parametrize("kind", [
    "task_id", "family_id", "base_family", "symbol", "prompt_hash", "code_hash", "skeleton",
])
def test_fail_closed(tasks, monkeypatch, kind):
    prior = tasks[0]
    row = tasks[-1].to_dict()
    # Use a fresh row so only the selected fingerprint can collide.
    row.update(edit_target=prior.edit_target, task_id="alien", family="alien", prompt="alien", broken_code="fn alien() {}",
               reference_code="fn unrelated() {}")
    if kind == "symbol":
        row["reference_code"] = f"pub {prior.family} : ℕ"
    elif kind == "skeleton":
        row["reference_code"] = prior.reference_code.replace(prior.family, "alien")
    elif kind == "code_hash":
        row["reference_code"] = prior.reference_code
    elif kind == "prompt_hash":
        row["prompt"] = prior.prompt
    elif kind == "task_id":
        row["task_id"] = prior.task_id
    else:
        row[kind] = prior.family
    assert kind in {k for k, _ in set(gen.keys(row)) & set(gen.keys(prior))}
    monkeypatch.setattr(gen, "existing", lambda: [row])
    with pytest.raises(ValueError, match="leakage"):
        gen.audit(tasks)


@pytest.mark.skipif(not (gen.rattle_root() / "build/rattle").is_file(), reason="build/rattle absent")
def test_live(tasks):
    for task in tasks:
        assert gen.v1.verify(task)
