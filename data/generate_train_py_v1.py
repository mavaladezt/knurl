"""Generate and audit strict Python training suites (Python 3.12+)."""

import ast
import json
import sys
from collections import Counter
from pathlib import Path
from textwrap import indent

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_eval_py_v1 import DATA, finish, locked, options


# Each policy changes the public contract or algorithm. Expected inputs to
# these oracles are hand-labelled metrics, independent of the generated code.
POLICIES = [
    ("parity", "bool", "n % 2 == 0", lambda x: not x % 2),
    ("clamp", "int", "min(4, max(1, n))", lambda x: sorted([1,x,4])[1]),
    ("pages", "int", "(n + 2) // 3", lambda x: -(-x // 3)),
    ("hex_tag", "str", 'f"#{n:02x}"', lambda x: "#%02x" % x),
    ("bands", "tuple[int, int]", "divmod(n, 4)", lambda x: (x//4,x%4)),
    ("ticks", "list[int]", "list(range(0, n, 2))", lambda x: list(range(x))[::2]),
    ("squared", "int", "n**2", lambda x: x*x),
    ("flags", "int", "n.bit_count()", lambda x: bin(x).count("1")),
    ("offsets", "tuple[int, ...]", "tuple(range(n, n + 3))", lambda x: (x,x+1,x+2)),
    ("binary_text", "str", 'format(n, "08b")', lambda x: format(x,"08b")),
    ("cost", "float", "round(n * 1.25, 2)", lambda x: 5*x/4),
    ("threshold", "str", '"high" if n >= 3 else "low"', lambda x: "low" if x<3 else "high"),
    ("histogram", "dict[int, int]", "{n: 1}", lambda x: dict([(x,1)])),
    ("stripe", "str", '"=" * (n % 7)', lambda x: "".join("=" for _ in range(x%7))),
    ("remainders", "set[int]", "{n % k for k in range(2, 5)}", lambda x: {x%2,x%3,x%4}),
    ("triangle", "int", "n * (n + 1) // 2", lambda x: sum(range(x+1))),
    ("nonzero", "int | None", "n or None", lambda x: x if x else None),
    ("digits_sum", "int", "sum(map(int, str(abs(n))))", lambda x: sum(int(c) for c in str(abs(x)))),
    ("mask", "int", "(1 << (n % 8)) - 1", lambda x: 2**(x%8)-1),
    ("bounds", "dict[str, int]", '{"lo": n - 1, "hi": n + 1}', lambda x: dict(lo=x-1,hi=x+1)),
]


def families():
    specs = []

    def add(name, arg, code, old, bug, cases, pre=""):
        specs.append((category, name, arg, code, old, bug, cases, pre))

    category = "optional"
    add("capacity", "int | None", "n = 6 if x is None else x", "6 if x is None else ", "",
        [(None,6),(0,0),(9,9)])
    add("trim_size", "str | None", 'n = len((x or "").strip())', '(x or "")', "x",
        [(None,0),(" abc ",3)])
    add("ceiling", "list[int]", "v = max(x, default=None)\nn = v if v is not None else 2",
        " if v is not None else 2", "", [([],2),([0],0),([5,3],5)])
    add("last_valid", "list[int | None]", "n = next((v for v in reversed(x) if v is not None), 0)",
        " if v is not None", "", [([],0),([3,None],3),([4,0],0)])
    add("priority", "dict[str, int]", 'v = x.get("rank")\nn = 1 if v is None else v + 2',
        "1 if v is None else ", "", [({},1),({"rank":4},6)])
    add("numeric_id", "str", 'match = re.search(r"[0-9]+", x)\nn = int(match[0]) if match else 0',
        " if match else 0", "", [("a12z",12),("no",0)], "import re")
    add("safe_total", "list[int] | None", "n = sum(x or [])", " or []", "",
        [(None,0),([1,5],6)])

    category = "structural"
    for name, method, arg, expr, cases in [
        ("meter", "scale", "int", "value * 3", [(2,6),(0,0)]),
        ("scanner", "scan", "str", 'value.count(":")', [("::a:",3),("",0)]),
        ("ledger", "balance", "list[int]", "abs(sum(value))", [([-5,1],4),([],0)]),
        ("bit_reader", "width", "int", "value.bit_length()", [(16,5),(0,0)]),
        ("line_counter", "lines", "str", "len(value.splitlines())", [("a\nb",2),("",0)]),
    ]:
        pre = f"""from typing import Protocol


class Metric(Protocol):
    def {method}(self, value: {arg}) -> int: ...


class LocalMetric:
    def {method}(self, value: {arg}) -> int:
        return {expr}"""
        add(name, arg, f"m: Metric = LocalMetric()\nn = m.{method}(x)",
            f"{method}(self, value: {arg}) -> int:\n", f"{method}(self, value: {arg}) -> str:\n",
            cases, pre)
    add("label_length", "str", "r: Label = Tag(x)\nn = len(r.text)", "len(r.text)", "len(r)",
        [("hello",5),("",0)], """from dataclasses import dataclass
from typing import Protocol


class Label(Protocol):
    @property
    def text(self) -> str: ...


@dataclass
class Tag:
    text: str""")

    category = "generic_callbacks"
    call = "from collections.abc import Callable"
    add("box_value", "int", "box = Parcel(x)\nn = box.value", "box.value", "box",
        [(0,0),(7,7)], """class Parcel[T]:
    def __init__(self, value: T) -> None:
        self.value = value""")
    add("pick_tail", "list[int]", "n = choose(x, 3)", "choose(x, 3)", 'choose(x, "3")',
        [([],3),([1,8],8)], """def choose[T](seq: list[T], fallback: T) -> T:
    return seq[-1] if seq else fallback""")
    add("forward_args", "str", 'n = dispatch(str.count, x, "a")', 'x, "a"', "x, 1",
        [("abcaa",3),("",0)], call + """


def dispatch[**P](fn: Callable[P, int], *a: P.args, **kw: P.kwargs) -> int:
    return fn(*a, **kw)""")
    add("compose", "int", "def bump(v: int) -> int:\n    return v + 1\nf: Callable[[int], int] = bump\nn = f(f(x))",
        "f(f(x))", "f(f)", [(1,3),(5,7)], call)
    add("transform", "list[str]", "n = sum(map(len, x))", "map(len, x)", "map(abs, x)",
        [(["a","bc"],3),([],0)])
    add("predicate", "list[int]", "n = len(list(filter(positive, x)))", "positive, x", "positive(), x",
        [([-1,0,2],1),([1,2,3],3)], "def positive(v: int) -> bool:\n    return v > 0")
    add("factory", "int", "def square() -> int:\n    return x * x\nmake: Callable[[], int] = square\nn = make()",
        "make()", "make", [(2,4),(0,0)], call)

    category = "records"
    record = """from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Window:
    start: int
    stop: int"""
    add("span", "int", "w = Window(1, x)\nn = max(0, w.stop - w.start)", "Window(1, x)", "Window(x)",
        [(0,0),(8,7)], record)
    add("shifted", "int", "w = Window(0, x)\nn = replace(w, start=2).start + w.stop",
        "replace(w, start=2).start", "replace(w, start=2).end", [(0,2),(5,7)], record.replace("import dataclass","import dataclass, replace"))
    add("endpoint", "int", "w = Window(x, x + 3)\nn = w.stop", "n = w.stop", "w.stop += 1\nn = w.stop",
        [(0,3),(4,7)], record)
    ticket = """from typing import NotRequired, TypedDict


class Ticket(TypedDict):
    seats: int
    extra: NotRequired[int]"""
    add("seat_count", "int", 't: Ticket = {"seats": x}\nn = t["seats"]', '"seats": x', '"seat": x',
        [(0,0),(5,5)], ticket)
    add("bonus", "int", 't: Ticket = {"seats": x, "extra": 4}\nn = x + t.get("extra", 0)',
        ', 0)', ')', [(0,4),(2,6)], ticket)
    add("reserved", "list[int]", 't: Ticket = {"seats": sum(x)}\nn = t["seats"]',
        "sum(x)", "x", [([],0),([2,5],7)], ticket)

    category = "narrowing"
    for name, typ, operation, cases in [
        ("word_guard", "str", "len(x.split())", [("a b",2),(1,0)]),
        ("byte_guard", "bytes", 'x.count(b"x")', [(b"xx",2),("xx",0)]),
        ("integer_guard", "int", "abs(x)", [(-4,4),("x",0)]),
    ]:
        add(name, "object", f"n = {operation} if qualifies(x) else 0", f"TypeGuard[{typ}]", "bool",
            cases, f"""from typing import TypeGuard


def qualifies(value: object) -> TypeGuard[{typ}]:
    return isinstance(value, {typ})""")
    for name, a, b, u, v in [("mode_cost","fast","slow",8,2),("tier_level","gold","silver",5,3)]:
        add(name, f'Literal["{a}", "{b}"]', f'''if x == "{a}":
    n = {u}
elif x == "{b}":
    n = {v}
else:
    assert_never(x)''', f'elif x == "{b}":\n    n = {v}\n', "", [(a,u),(b,v)],
            "from typing import Literal, assert_never")
    add("union_size", "str | int", "n = len(x) if isinstance(x, str) else abs(x)",
        "isinstance(x, str)", "isinstance(x, int)", [(-8,8),("abc",3)])

    category = "async_errors"
    for name, expr, wrong, cases in [
        ("sleep_result","await asyncio.sleep(0, result=x * 2)", "asyncio.sleep(0, result=x * 2)", [(3,6),(0,0)]),
        ("offload","await asyncio.to_thread(abs, x)", "await asyncio.to_thread(abs, x, x)", [(-3,3),(0,0)]),
        ("task_result","await asyncio.create_task(asyncio.sleep(0, x + 2))","await asyncio.create_task(x)", [(1,3),(5,7)]),
        ("collect","sum(await asyncio.gather(asyncio.sleep(0, x)))","sum(await asyncio.gather(x))", [(3,3),(0,0)]),
    ]:
        add(name, "int", "n = asyncio.run(fetch(x))", expr, wrong, cases,
            f"import asyncio\n\n\nasync def fetch(x: int) -> int:\n    return {expr}")
    add("fault_count", "int", 'errors = [ValueError(str(i)) for i in range(x)]\n'
        'n = len(ExceptionGroup("bad", errors).exceptions) if errors else 0',
        '"bad", errors', '"bad", [x]', [(0,0),(4,4)])
    add("recover", "str", "try:\n    n = abs(int(x))\nexcept ValueError:\n    n = 7",
        "n = 7", "n = None", [("bad",7),("-3",3)])

    category = "generators"
    iterator = "from collections.abc import Iterator"
    add("managed", "int", "with lease(x) as units:\n    n = units + 1", "yield v", "yield str(v)",
        [(2,3),(0,1)], iterator + """
from contextlib import contextmanager


@contextmanager
def lease(v: int) -> Iterator[int]:
    yield v""")
    add("odd_sum", "list[int]", "n = sum(odds(x))", "yield v", "yield [v]", [([],0),([1,2,3],4)],
        iterator + "\n\n\ndef odds(xs: list[int]) -> Iterator[int]:\n    for v in xs:\n        if v % 2:\n            yield v")
    add("first_long", "list[str]", "n = next((len(v) for v in x if len(v) > 2), 0)",
        ", 0)", ", None)", [([],0),(["a","abcd"],4)])
    add("product", "list[int]", "n = prod(v for v in x if v > 0)", "prod(v for", "prod(str(v) for",
        [([],1),([-2,2,4],8)], "from math import prod")
    add("adjacent", "list[int]", "n = sum(abs(a - b) for a, b in pairwise(x))",
        "a - b", "a - str(b)", [([1,5,2],7),([],0)], "from itertools import pairwise")
    add("enumerated", "list[str]", "n = sum(i for i, v in enumerate(x, 1) if v)",
        "sum(i for", "sum(v for", [(["a","","b"],4),([],0)])

    category = "stdlib"
    path = "from pathlib import PurePosixPath"
    add("depth", "str", "n = len(PurePosixPath(x).parts)", ".parts", ".parent",
        [("a/./b",2),(".",0)], path)
    add("extensions", "str", "n = len(PurePosixPath(x).suffixes)", ".suffixes", ".suffixes()",
        [(".env",0),("a.tar.gz",2)], path)
    add("json_metric", "str", "value: object = json.loads(x)\nn = len(value) if isinstance(value, str) else 0",
        " if isinstance(value, str) else 0", "", [('"abc"',3),("null",0)], "import json")
    add("json_bytes", "str", "n = len(json.dumps(x, ensure_ascii=False).encode())",
        ".encode()", ".decode()", [("é",4),("",2)], "import json")
    add("weekday", "str", "n = date.fromisoformat(x).isoweekday()", ".isoweekday()", ".isoweekday",
        [("2024-02-29",4),("2023-01-01",7)], "from datetime import date")
    add("elapsed", "int", "n = timedelta(hours=x).seconds // 3600", "hours=x", "hours=str(x)",
        [(-1,23),(25,1)], "from datetime import timedelta")
    return specs


def packages():
    # Each adapter exposes a different data model to the public module.
    return [
        ("warehouse", "list[int]", "dict[int, int]", "{i: v for i, v in enumerate(x)}",
         "sum(data.values())", "sum(data.items())", [([2,3],5),([],0)]),
        ("archive", "str", "tuple[str, ...]", "tuple(x.split('/'))",
         "len(data[-1])", "len(data.pop())", [("a/bb",2),("a/",0)]),
        ("routing", "list[int]", "int | None", "min(x, default=None)",
         "abs(data) if data is not None else 3", "abs(data)", [([],3),([-4,3],4)]),
        ("payload", "str", "bytes", "x.encode('utf-8')",
         "data.count(b'a')", "data.count('a')", [("aaé",2),("",0)]),
        ("pricing", "int", "tuple[int, int]", "divmod(x, 10)",
         "data[0] + data[1]", "data[0] + data[2]", [(37,10),(10,1)]),
        ("catalogue", "list[str]", "frozenset[str]", "frozenset(x)",
         "len(data)", "len(data[0])", [(["a","a","b"],2),([],0)]),
        ("signal", "int", "complex", "x * 1j",
         "int(abs(data))", "int(data)", [(-3,3),(1,1)]),
        ("schedule", "int", "range", "range(1, x, 2)",
         "sum(data)", "sum(data.start)", [(5,4),(0,0)]),
        ("lattice", "int", "list[list[int]]", "[[x, x + 1], [x + 2]]",
         "sum(sum(row) for row in data)", "sum(data)", [(1,6),(0,3)]),
        ("headers", "str", "dict[str, str]", "{'key': x.strip()}",
         'len(data.get("key", ""))', 'len(data.get("key"))', [(" hi ",2),("",0)]),
        ("telemetry", "list[int]", "float", "sum(x) / max(len(x), 1)",
         "round(data)", "data", [([1,4],2),([],0)]),
        ("sectors", "int", "slice", "slice(0, x, 2)",
         "len(range(*data.indices(10)))", "len(data)", [(7,4),(12,5)]),
        ("packets", "list[int]", "bytearray", "bytearray(x)",
         "data.count(0)", "data.count('0')", [([0,1,0],2),([],0)]),
        ("channels", "str", "list[tuple[int, str]]", "list(enumerate(x))",
         'sum(i for i, c in data if c == "x")', "sum(c for i, c in data)", [("axx",3),("",0)]),
        ("status", "int", "bool", "x > 0",
         "8 if data else 1", "data.lower()", [(1,8),(-1,1)]),
    ]


def build(multi=False):
    rows = []
    for spec in packages() if multi else families():
        if multi:
            family, arg, typ, expr, good, defect, cases = spec
            category = "package_contract"
        else:
            category, family, arg, body, old, new, cases, pre = spec
            if old not in pre + body:
                raise ValueError(family)
        for policy, result, formula, oracle in POLICIES:
            name = f"{family}_{policy}"
            module = name if multi else "solution"
            test = f"from {module} import {name}\n\ndef test_{name}():\n"
            for value, metric in cases:
                test += f"    assert {name}({value!r}) == {oracle(metric)!r}\n"
            row = dict(task_id="py_train_" + name, family_id=family, category=category,
                       description=f"Repair {name} to compute {policy.replace('_',' ')} "
                                   f"from the {family.replace('_',' ')} metric. Preserve the API.",
                       error_code="MYPY", test_code=test, source="synthetic_train_py_v1",
                       license="Apache-2.0")
            header = (f"def _render(n: int) -> {result}:\n    return {formula}\n\n\n"
                      f"def {name}(x: {arg}) -> {result}:\n")
            if multi:
                adapter = f"def load_{family}(x: {arg}) -> {typ}:\n    return {expr}\n"
                api = (f"from .adapter import load_{family}\n\n\n" + header
                       + f"    data = load_{family}(x)\n    return _render(")
                for key, expression in (("reference_files", good), ("broken_files", defect)):
                    row[key] = {f"{name}/adapter.py": adapter,
                                f"{name}/__init__.py": api + expression + ")\n"}
            else:
                for key, broken in (("reference_solution", False), ("broken_code", True)):
                    setup, logic = pre, body
                    if broken:
                        if old in setup:
                            setup = setup.replace(old, new, 1)
                        else:
                            logic = logic.replace(old, new, 1)
                    row[key] = ((setup + "\n\n\n" if setup else "") + header
                                + indent(logic, "    ") + "\n    return _render(n)\n")
            rows.append(row)
    return rows


def fingerprints(code):
    tree = ast.parse(code)
    public = {node.name for node in tree.body
              if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
              and not node.name.startswith("_")}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Name) and not target.id.startswith("_"):
                    public.add(target.id)
    exact = ast.dump(tree)
    # Retain operators and control flow, erase names, imports and literal values.
    for node in ast.walk(tree):
        for field, value in ast.iter_fields(node):
            if isinstance(value, str) or (isinstance(node, ast.Constant) and field == "value"):
                setattr(node, field, "_")
    return exact, ast.dump(tree), public


def units(row):
    for key in ("broken_code", "reference_solution"):
        if key in row:
            yield row[key]
    for key in ("broken_files", "reference_files"):
        yield from row.get(key, {}).values()


def audit(single, multi):
    exact, shapes, names = set(), set(), set()
    for stem, generated in locked().items():
        path = DATA / (stem + ".jsonl")
        rows = generated
        if path.exists():
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            if len(rows) != len(generated):
                raise ValueError(f"Wrong locked suite size in {path}")
        else:
            print(f"{path.name} absent, auditing in-memory locked suite")
        for row in rows:
            for src in units(row):
                key, shape, api = fingerprints(src)
                exact.add(key)
                shapes.add(shape)
                names.update(api)
    seen = set()
    for batch, count in ((single,50), (multi,15)):
        counts = Counter(r["family_id"] for r in batch)
        if len(counts) != count or set(counts.values()) != {20}:
            raise ValueError(counts)
        print(f"{len(batch)} tasks, {count} families x 20")
        for row in batch:
            for src in units(row):
                key, shape, api = fingerprints(src)
                if key in exact or shape in shapes or names & api:
                    raise ValueError(f"Eval overlap {row['task_id']} {names & api}")
                if "broken_code" in row or src not in row["broken_files"].values() or (
                    src not in row["reference_files"].values()
                ):
                    if key in seen:
                        raise ValueError(f"Duplicate repair {row['task_id']}")
                    seen.add(key)
    print("Eval overlap: 0 exact, 0 skeleton, 0 public API names")


if __name__ == "__main__":
    args = options(__doc__)
    single, multi = build(), build(True)
    audit(single, multi)
    finish(args, {"train_py_v1_single": single, "train_py_v1_multifile": multi})
