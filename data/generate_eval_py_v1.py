"""Build locked Python repair suites. Dry runs audit without writing JSONL."""

import argparse
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from textwrap import indent

DATA = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA.parent))


def options(doc):
    parser = argparse.ArgumentParser(description=doc)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--skip-verify", action="store_true", help="audit only")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    return args


def write(name, rows):
    path = DATA / f"{name}.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    print(f"Wrote {len(rows)} to {path}")


def verify(row):
    from verifier.py_multifile_sandbox import PyMultiFileTask, verify_py_multifile_candidate
    from verifier.py_sandbox import PyTask, verify_py_candidate

    def run(ref):
        if "broken_code" in row:
            return verify_py_candidate(
                PyTask.from_dict(row), row["reference_solution" if ref else "broken_code"],
                is_raw_code=True, run_lint=ref)
        return verify_py_multifile_candidate(
            PyMultiFileTask.from_dict(row), "", is_raw_files=True, run_lint=ref,
            raw_files=row["reference_files" if ref else "broken_files"])

    ref = run(True)
    if ref.anti_cheat_triggered or ref.infra_error or not (
        ref.compile_pass and ref.tests_pass and ref.lint_clean
    ):
        raise ValueError(f"{row['task_id']} reference failed {ref.infra_error} "
                         f"{ref.anti_cheat_violations} {ref.check_stderr} "
                         f"{ref.test_output} {ref.lint_stderr}")
    bad = run(False)
    if bad.infra_error or bad.anti_cheat_triggered or bad.compile_pass or not re.search(
        r"\.py:\d+: error:", bad.check_stderr
    ):
        raise ValueError(f"{row['task_id']} expected mypy failure {bad.infra_error} "
                         f"{bad.anti_cheat_violations} {bad.check_stderr}")
    row.update(compiler_error=bad.check_stderr[:2400], broken_compile_pass=False)


def finish(args, batches):
    rows = [row for batch in batches.values() for row in batch]
    if len({r["task_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate task ID")
    for row in rows:
        compile(row["test_code"], "test_eval.py", "exec")
        for key in ("broken_code", "reference_solution", "broken_files", "reference_files"):
            if key in row:
                unit = row[key]
                for src in [unit] if isinstance(unit, str) else unit.values():
                    compile(src, row["task_id"], "exec")
    if args.skip_verify:
        return
    with ThreadPoolExecutor(args.workers) as pool:
        for n, _ in enumerate(pool.map(verify, rows), 1):
            if n % 25 == 0:
                print(f"Verified {n}/{len(rows)}", flush=True)
    for name, batch in batches.items():
        write(name, batch)


def build_single():
    rows = []

    def add(signature, body, old, new, checks, pre="", async_def=False):
        name = signature.split("(")[0].split("[")[0]
        header = ("async " if async_def else "") + "def " + signature + ":\n"
        ref = (pre + "\n\n\n" if pre else "") + header + indent(body, "    ") + "\n"
        if old not in ref:
            raise ValueError(name)
        tests = "import asyncio\nimport io\nimport pytest\nimport solution as s\n\ndef test_contract():\n"
        for check in checks:
            tests += "    assert " + check.replace("@", "s." + name) + "\n"
        rows.append(dict(task_id="py_eval_" + name, category=category, error_code="MYPY",
                         description=f"Repair {name} while preserving its typed contract and edge cases.",
                         broken_code=ref.replace(old, new, 1), reference_solution=ref,
                         test_code=tests, source="curated_eval_py_v1", license="Apache-2.0"))

    category = "nullability_narrowing"
    add("alias(x: str | None) -> str", 'return x.strip() if x is not None else "guest"',
        ' if x is not None else "guest"', "", ["@(None) == 'guest'", "@(' a ') == 'a'"])
    add("quota(d: dict[str, int]) -> int", 'return d.get("cap", 5)', ', 5', '',
        ["@({}) == 5", "@({'cap': 0}) == 0"])
    add("first_id(xs: list[int | None]) -> int",
        "v = next(iter(xs), None)\nreturn v if v is not None else -1",
        " if v is not None else -1", "",
        ["@([]) == -1", "@([None, 3]) == -1", "@([3, 4]) == 3"])
    add("area(w: int | None, h: int | None) -> int",
        "if w is None or h is None:\n    return 0\nreturn w * h", " or ", " and ",
        ["@(2, None) == 0", "@(3, 4) == 12"])
    add("digits(x: object) -> bool", "return isinstance(x, str) and x.isdigit()",
        "isinstance(x, str) and ", "", ["@('123')", "not @(123)"])
    add("capture(x: str) -> str", 'm = re.search(r"[a-z]+", x)\nreturn m.group() if m else ""',
        ' if m else ""', "", ["@('1abc') == 'abc'", "@('2') == ''"], "import re")
    add("present(xs: list[int | None]) -> list[int]", "return [x for x in xs if x is not None]",
        " if x is not None", "", ["@([0, None, 1]) == [0, 1]", "@([]) == []"])
    add("invoke(cb: Callable[[], int] | None) -> int", "return cb() if cb else 0",
        " if cb else 0", "", ["@(None) == 0", "@(lambda: 8) == 8"],
        "from collections.abc import Callable")
    add("root_name(p: Path | None) -> str", 'if p is None:\n    return "."\nreturn p.name',
        'if p is None:\n        return "."\n    ', "", ["@(None) == '.'", "@(s.Path('a/b')) == 'b'"],
        "from pathlib import Path")
    add("decode(x: bytes | str) -> str", "return x.decode() if isinstance(x, bytes) else x",
        "bytes) else", "str) else", ["@(b'hi') == 'hi'", "@('hi') == 'hi'"])

    category = "protocols_generics"
    protocol = "from typing import Protocol\n\n\nclass Reader(Protocol):\n    def read(self) -> str: ..."
    add("read_line(r: Reader) -> str", "return r.read().rstrip()", "r.read()", "r.read",
        ["@(io.StringIO('a ')) == 'a'"], protocol)
    add("measure(x: Sized) -> int", "return len(x)", "len(x)", "x.size",
        ["@([1, 2]) == 2", "@('') == 0"], "from collections.abc import Sized")
    add("rotate[T](xs: list[T]) -> list[T]", "return xs[1:] + xs[:1]", "xs[:1]", "xs[0]",
        ["@([1, 2]) == [2, 1]", "@([]) == []"])
    add("pair[T](x: T) -> tuple[T, T]", "return x, x", "x, x", "x, None",
        ["@('a') == ('a', 'a')", "@(1) == (1, 1)"])
    add("twice(f: Callable[[int], int], x: int) -> int", "return f(f(x))", "f(x)", "f()",
        ["@(lambda x: x+2, 3) == 7"], "from collections.abc import Callable")
    add("index_by(xs: list[str]) -> dict[int, str]", "return {len(x): x for x in xs}",
        "len(x): x", "x: len(x)", ["@(['a','bc']) == {1:'a',2:'bc'}"])
    add("lookup[T](m: Mapping[str, T], k: str) -> T", "return m[k]", "m[k]", "m.get(k)",
        ["@({'a': 1}, 'a') == 1"], "from collections.abc import Mapping")
    add("ordered(xs: Sequence[int]) -> list[int]", "return sorted(xs)", "sorted(xs)", "xs.sort()",
        ["@((3,1)) == [1,3]"], "from collections.abc import Sequence")
    add("combine[T: (str, int)](x: T, y: T) -> T", "return x + y", "x + y", "x + 1",
        ["@('a','b') == 'ab'", "@(2,3) == 5"])
    add("accept(p: Predicate, x: int) -> bool", "return p(x)", "p(x)", "p(str(x))",
        ["@(lambda x: x > 1, 3)"], "from typing import Protocol\n\n\nclass Predicate(Protocol):\n"
        "    def __call__(self, x: int, /) -> bool: ...")

    category = "dataclasses_typeddict"
    point = "from dataclasses import dataclass, replace\n\n\n@dataclass(frozen=True)\nclass Point:\n    x: int\n    y: int"
    add("move(p: Point) -> Point", "return replace(p, x=p.x + 1)", "x=p.x + 1", "x=None",
        ["@(s.Point(1,2)) == s.Point(2,2)"], point)
    point = point.replace(", replace", "")
    add("origin() -> Point", "return Point(0, 0)", "0, 0", "0", ["@() == s.Point(0,0)"], point)
    add("distance(p: Point) -> int", "return abs(p.x) + abs(p.y)", "p.y", "p.z",
        ["@(s.Point(-1,2)) == 3"], point)
    add("flip(p: Point) -> Point", "return Point(p.y, p.x)", "return Point(p.y, p.x)",
        "p.x, p.y = p.y, p.x\n    return p", ["@(s.Point(2,3)) == s.Point(3,2)"], point)
    add("coordinates(p: Point) -> tuple[int, int]", "return p.x, p.y", "p.x, p.y", "p.x",
        ["@(s.Point(1,2)) == (1,2)"], point)
    item = "from typing import TypedDict\n\n\nclass Item(TypedDict):\n    sku: str\n    qty: int"
    add("stock(k: str) -> Item", 'return {"sku": k, "qty": 0}', ', "qty": 0', "",
        ["@('a') == {'sku':'a','qty':0}"], item)
    add("title(i: Item) -> str", 'return i["sku"].upper()', 'i["sku"]', 'i["qty"]',
        ["@({'sku':'k','qty':1}) == 'K'"], item)
    add("restock(i: Item) -> None", 'i["qty"] += 1', 'i["qty"]', 'i["count"]',
        ["(lambda i: (@(i), i['qty']))({'sku':'x','qty':1}) == (None,2)"], item)
    add("available(i: Item) -> bool", 'return i["qty"] > 0', " > 0", "",
        ["@({'sku':'x','qty':2}) is True", "@({'sku':'x','qty':0}) is False"], item)
    add("catalog(xs: list[Item]) -> list[str]", 'return [i["sku"] for i in xs]',
        'i["sku"]', "i", ["@([{'sku':'b','qty':2}]) == ['b']"], item)

    category = "async_exceptions"
    for name, typ, expr, bad, checks in [
        ("delayed", "int", "await asyncio.sleep(0, result=x)", "asyncio.sleep(0, result=x)", [(3,3)]),
        ("batch", "list[int]", "list(await asyncio.gather(asyncio.sleep(0, result=x)))",
         "list(asyncio.gather(asyncio.sleep(0, result=x)))", [(4,[4])]),
        ("worker", "int", "await asyncio.to_thread(abs, x)", "await asyncio.to_thread(abs, x, x)", [(-2,2)]),
        ("deadline", "int", "await asyncio.wait_for(asyncio.sleep(0, x), 1)",
         "await asyncio.wait_for(x, 1)", [(7,7)]),
        ("spawn", "int", "await asyncio.create_task(asyncio.sleep(0, x + 1))",
         "asyncio.create_task(asyncio.sleep(0, x + 1))", [(2,3)]),
    ]:
        add(f"{name}(x: int) -> {typ}", "return " + expr, expr, bad,
            [f"asyncio.run(@({x})) == {y!r}" for x,y in checks], "import asyncio", True)
    add("parse_int(x: str) -> int", "try:\n    return int(x)\nexcept ValueError:\n    return -1",
        "return -1", "return None", ["@('x') == -1", "@('2') == 2"])
    add("ratio(x: int) -> float", "try:\n    return 1 / x\nexcept ZeroDivisionError:\n    return 0.0",
        "ZeroDivisionError", "0", ["@(0) == 0", "@(2) == 0.5"])
    add("reason(e: Exception) -> str", "return str(e)", "str(e)", "e.message",
        ["@(ValueError('bad')) == 'bad'"])
    add("failures(msg: str) -> ExceptionGroup[ValueError]",
        'return ExceptionGroup("errors", [ValueError(msg)])', "[ValueError(msg)]", "[msg]",
        ["str(@('a').exceptions[0]) == 'a'"])
    add("require(x: int) -> int", 'if x < 0:\n    raise ValueError("negative")\nreturn x',
        'ValueError("negative")', '"negative"', ["@(3) == 3", "pytest.raises(ValueError, s.require, -1)"])

    category = "iterators_stdlib"
    iterator = "from collections.abc import Iterator"
    add("countdown(n: int) -> Iterator[int]", "yield from range(n, 0, -1)", "yield from", "yield",
        ["list(@(3)) == [3,2,1]", "list(@(0)) == []"], iterator)
    add("evens(xs: list[int]) -> Iterator[int]", "return (x for x in xs if x % 2 == 0)",
        "(x for x in xs if x % 2 == 0)", "[x for x in xs if x % 2 == 0]",
        ["next(@([1,2])) == 2"], iterator)
    add("flatten(xs: list[list[int]]) -> list[int]", "return list(chain.from_iterable(xs))",
        "chain.from_iterable", "chain", ["@([[1],[],[2]]) == [1,2]"], "from itertools import chain")
    add("prefix(xs: list[str]) -> list[str]", "return list(islice(xs, 2))", "xs, 2", "xs, 2.5",
        ["@(['a','b','c']) == ['a','b']"], "from itertools import islice")
    add("frequency(s: str) -> int", 'return Counter(s)["a"]', '["a"]', "[1]",
        ["@('aba') == 2", "@('') == 0"], "from collections import Counter")
    add("suffix(x: str) -> str", "return Path(x).suffix", ".suffix", ".suffixes",
        ["@('a.tar.gz') == '.gz'"], "from pathlib import Path")
    add("tomorrow(d: date) -> date", "return d + timedelta(days=1)", "timedelta(days=1)", "1",
        ["@(s.date(2024,2,28)) == s.date(2024,2,29)"], "from datetime import date, timedelta")
    add("median_value(xs: list[int]) -> float", "return median(xs)", "median(xs)", "median(42)",
        ["@([2,3]) == 2.5"], "from statistics import median")
    add("encode_json(x: list[int]) -> str", "return json.dumps(x)", "json.dumps(x)", "json.loads(x)",
        ["@([1]) == '[1]'"], "import json")
    add("left(xs: list[int]) -> int", "return deque(xs).popleft()", ".popleft()", ".popleft(0)",
        ["@([4,5]) == 4"], "from collections import deque")
    return rows


def build_multi():
    rows = []
    # Producer and consumer share a contract across a relative import.
    for name, arg, typ, producer, result, consumer, defect, cases in [
        ("postcode", "str", "str | None", "x.strip() or None", "str",
         'v.upper() if v else "NA"', "v.upper()", [(" a ", "A"), ("", "NA")]),
        ("invoice", "int", "tuple[int, int]", "x, x // 5", "int",
         "sum(v)", "v[0] + v[2]", [(10,12),(4,4)]),
        ("tokens", "str", "list[str]", "x.split()", "str",
         '"-".join(v)', 'v.join("-")', [("a b","a-b"), ("","")]),
        ("dedupe", "str", "set[str]", "set(x)", "list[str]",
         "sorted(v)", "v.sort()", [("bab",["a","b"])]),
        ("inventory", "int", "dict[str, int]", '{"units": x}', "bool",
         'v["units"] > 0', 'v["units"] > "0"', [(0,False),(2,True)]),
        ("octets", "str", "bytes", "x.encode()", "str",
         "v.hex()", "v.decode().hex()", [("A","41"),("é","c3a9")]),
        ("interval", "int", "range", "range(1, x)", "int",
         "len(v)", "v.length", [(1,0),(5,4)]),
        ("fraction", "int", "float", "x / 100", "int",
         "round(v)", "v", [(152,2),(50,0)]),
        ("alert", "str", "ValueError", "ValueError(x)", "str",
         "str(v).lower()", "v.lower()", [("BAD","bad")]),
        ("binary", "str", "int", "int(x, 2)", "str",
         'format(v, "x")', "hex(str(v))", [("1111","f"),("0","0")]),
        ("buckets", "str", "dict[str, list[str]]", '{"all": x.split(",")}', "list[str]",
         'v["all"]', 'v.get("all")', [("a,b",["a","b"])]),
        ("mirror", "str", "tuple[str, ...]", "tuple(reversed(x))", "str",
         '"".join(v)', 'b"".join(v)', [("abc","cba")]),
    ]:
        prefix = name + "/"
        source = f"def prepare_{name}(x: {arg}) -> {typ}:\n    return {producer}\n"
        api = (f"from .source import prepare_{name}\n\n\ndef {name}(x: {arg}) -> {result}:\n"
               f"    v = prepare_{name}(x)\n    return ")
        ref = {prefix + "source.py": source, prefix + "__init__.py": api + consumer + "\n"}
        bad = ref | {prefix + "__init__.py": api + defect + "\n"}
        tests = f"from {name} import {name}\n\ndef test_contract():\n" + "".join(
            f"    assert {name}({x!r}) == {y!r}\n" for x,y in cases)
        rows.append(dict(task_id="py_eval_pkg_" + name, category="package_contract",
                         description=f"Repair {name} using the producer's declared return type.",
                         error_code="MYPY", broken_files=bad, reference_files=ref,
                         test_code=tests, source="curated_eval_py_multifile_v1", license="Apache-2.0"))
    return rows


def locked():
    single, multi = build_single(), build_multi()
    counts = Counter(row["category"] for row in single)
    if len(counts) != 5 or set(counts.values()) != {10} or len(multi) != 12:
        raise ValueError((counts, len(multi)))
    print(f"Eval: {len(single)} single {dict(counts)}, {len(multi)} packages")
    return {"eval_py_v1": single, "eval_py_multifile_v1": multi}


if __name__ == "__main__":
    finish(options(__doc__), locked())
