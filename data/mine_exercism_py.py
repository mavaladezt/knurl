"""Mine Exercism Python on an isolated host with mypy, pytest and Ruff.

Keep pytest-passing untyped originals as reference-free RLVR prompts. Hold
out by slug hash, preferring a verified repair within each held-out slug.
"""

import argparse
import ast
import hashlib
import re
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_eval_py_v1 import DATA, write
from verifier.py_sandbox import PyTask, _run_py, verify_py_candidate

RAW = DATA / "raw/exercism-python/exercises/practice"


def mutations(src):
    """Apply one AST edit at a time, retaining the original surrounding text."""
    tree = ast.parse(src)
    lines = src.encode().splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    seen = {src}
    kinds = set()

    def edits(node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.returns:
                yield "return_type", node.returns, "bytes"
                yield "missing_return_hint", node, re.sub(
                    r"\s*->\s*" + re.escape(ast.get_source_segment(src, node.returns)),
                    "", ast.get_source_segment(src, node), count=1)
        elif isinstance(node, ast.arg) and node.annotation:
            yield "untyped_argument", node, node.arg
            hint = ast.unparse(node.annotation)
            yield "optional_argument", node.annotation, f"({hint}) | None"
            yield "argument_type", node.annotation, "str" if hint == "int" else "int"
        elif isinstance(node, ast.Return) and node.value:
            expr = ast.unparse(node.value)
            yield "nullable_result", node.value, "None"
            yield "tuple_result", node.value, f"({expr},)"
            yield "list_result", node.value, f"[{expr}]"
            yield "string_result", node.value, f"str({expr})"
        elif isinstance(node, ast.AnnAssign):
            yield "field_type", node.annotation, "bytes"
        elif isinstance(node, ast.Subscript):
            yield "index_type", node.slice, "None"
        elif isinstance(node, ast.BinOp):
            yield "operand_type", node.right, "None"
            if isinstance(node.op, ast.FloorDiv):
                yield "true_division", node, f"({ast.unparse(node.left)}) / ({ast.unparse(node.right)})"
        elif isinstance(node, ast.Call):
            if node.args:
                yield "argument_none", node.args[0], "None"
            if isinstance(node.func, ast.Attribute):
                yield "missing_call", node, ast.unparse(node.func)
            if isinstance(node.func, ast.Name) and node.func.id in {"int","float","str","list","set"} and node.args:
                yield "remove_conversion", node, ast.unparse(node.args[0])
            yield "extra_argument", node, ast.unparse(ast.Call(
                func=node.func, args=[*node.args, ast.Constant(None)], keywords=node.keywords))
        elif isinstance(node, ast.For):
            yield "non_iterable", node.iter, "0"
        elif isinstance(node, ast.Await):
            yield "missing_await", node, ast.unparse(node.value)
        elif isinstance(node, ast.Raise) and node.exc:
            yield "raise_string", node.exc, '"error"'
        elif isinstance(node, ast.Yield) and node.value:
            yield "yield_none", node.value, "None"
        elif isinstance(node, ast.Compare):
            yield "comparison_type", node.comparators[0], "None"
        elif isinstance(node, ast.Dict) and node.values:
            yield "mapping_value", node.values[0], "None"

    for node in ast.walk(tree):
        for kind, target, text in edits(node):
            if kind in kinds:
                continue
            start = offsets[target.lineno - 1] + target.col_offset
            end = offsets[target.end_lineno - 1] + target.end_col_offset
            bad = (src.encode()[:start] + text.encode() + src.encode()[end:]).decode()
            if bad in seen:
                continue
            try:
                compile(bad, "solution.py", "exec")
            except SyntaxError:
                continue
            kinds.add(kind)
            seen.add(bad)
            yield kind, bad


def adapt_tests(path, module):
    # Keep unittest.TestCase classes and discovery intact. Only redirect
    # imports of the exercise module to the sandbox's editable solution.py.
    body = path.read_text(encoding="utf8")
    name = re.escape(module)
    body = re.sub(rf"(?m)^(\s*from +){name}(?= +import\b)", r"\g<1>solution", body)
    body = re.sub(rf"(?m)^(\s*import +){name}(?= +as\b)", r"\g<1>solution", body)
    return re.sub(rf"(?m)^(\s*import +){name}(?=[ \t]*(?:#|$))",
                  rf"\g<1>solution as {module}", body)


def pytest_only(task):
    with tempfile.TemporaryDirectory(prefix="knurl_natural_") as tmp:
        root = Path(tmp)
        files = {"test_eval.py": task.test_code, **task.extra_files}
        (root / "solution.py").write_text(task.broken_code, encoding="utf8")
        for name, text in files.items():
            (root / name).write_text(text, encoding="utf8")
        ok, output = _run_py(["pytest", "-q", "--tb=short", "-o", "pythonpath=.",
                              "--", *sorted(files)], root, 30)
        return ok and re.search(r"\b[1-9]\d* passed\b", output) is not None


def check(task, src):
    result = verify_py_candidate(task, src, is_raw_code=True)
    if result.infra_error:
        raise RuntimeError(result.infra_error)
    return result


def diagnostic(result):
    return (not result.compile_pass and not result.anti_cheat_triggered
            and re.search(r"solution\.py:\d+: error:", result.check_stderr))


# Some track revisions contain almost exclusively unannotated examples.
# Try small, exercise-specific signature edits without changing the body.
# Never use these as references until the entire sandbox passes.
SIGNATURES = {
    "hello-world": ("hello", (), "str"),
    "two-fer": ("two_fer", ("str",), "str"),
    "leap": ("leap_year", ("int",), "bool"),
    "reverse-string": ("reverse", ("str",), "str"),
    "armstrong-numbers": ("is_armstrong_number", ("int",), "bool"),
    "isogram": ("is_isogram", ("str",), "bool"),
    "pangram": ("is_pangram", ("str",), "bool"),
    "hamming": ("distance", ("str", "str"), "int"),
    "rna-transcription": ("to_rna", ("str",), "str"),
    "raindrops": ("convert", ("int",), "str"),
    "collatz-conjecture": ("steps", ("int",), "int"),
    "acronym": ("abbreviate", ("str",), "str"),
    "bob": ("response", ("str",), "str"),
    "anagram": ("find_anagrams", ("str", "list[str]"), "list[str]"),
    "scrabble-score": ("score", ("str",), "int"),
    "word-count": ("count_words", ("str",), "dict[str, int]"),
    "prime-factors": ("factors", ("int",), "list[int]"),
    "sieve": ("primes", ("int",), "list[int]"),
    "nth-prime": ("prime", ("int",), "int"),
    "resistor-color-duo": ("value", ("list[str]",), "int"),
    "resistor-color-trio": ("label", ("list[str]",), "str"),
    "series": ("slices", ("str", "int"), "list[str]"),
    "perfect-numbers": ("classify", ("int",), "str"),
    "sum-of-multiples": ("sum_of_multiples", ("int", "list[int]"), "int"),
    "isbn-verifier": ("is_valid", ("str",), "bool"),
    "binary-search": ("find", ("list[int]", "int"), "int"),
    "matching-brackets": ("is_paired", ("str",), "bool"),
    "largest-series-product": ("largest_product", ("str", "int"), "int"),
    "rotational-cipher": ("rotate", ("str", "int"), "str"),
    "roman-numerals": ("roman", ("int",), "str"),
    "yacht": ("score", ("list[int]", "int"), "int"),
    "flatten-array": ("flatten", ("list[object]",), "list[object]"),
    "secret-handshake": ("commands", ("str",), "list[str]"),
}


def annotated(slug, src):
    if slug not in SIGNATURES:
        return None
    name, hints, result = SIGNATURES[slug]
    tree = ast.parse(src)
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or fn.name != name:
            continue
        if len(fn.args.args) != len(hints) or fn.returns:
            return None
        for arg, hint in zip(fn.args.args, hints, strict=True):
            arg.annotation = ast.parse(hint, mode="eval").body
        fn.returns = ast.parse(result, mode="eval").body
        return ast.unparse(tree) + "\n"
    return None


def mine(folder):
    example = folder / ".meta/example.py"
    paths = sorted(folder.glob("*_test.py"))
    if not example.is_file() or not paths:
        return []
    slug = folder.name
    src = example.read_text(encoding="utf8")
    module = slug.replace("-", "_")
    if len(paths) == 1:
        module = paths[0].stem.removesuffix("_test")
    tests = {p.name: adapt_tests(p, module) for p in paths}
    task = PyTask(task_id=f"expy_{slug}_natural", category="natural_strict",
                  error_code="MYPY", broken_code=src, test_code=tests.pop(paths[0].name),
                  extra_files=tests, source="exercism_python", license="MIT",
                  description=f"Add strict typing to Exercism {slug} and preserve its behavior.")
    ref = check(task, src)
    base = task.to_dict() | dict(family_id=f"exercism_py_{slug}", broken_compile_pass=False)
    if ref.anti_cheat_triggered:
        return []
    rows = []
    if diagnostic(ref) and re.search(r"\[(no-untyped-def|no-untyped-call|type-arg|var-annotated|"
                                     r"no-any-return|no-any-unimported)\]", ref.check_stderr):
        if not pytest_only(task):
            return []
        rows.append(base | dict(compiler_error=ref.check_stderr[:2400]))
        upgraded = annotated(slug, src)
        if not upgraded:
            return rows
        src = upgraded
        ref = check(task, src)
    if not (ref.compile_pass and ref.tests_pass and ref.lint_clean and
            re.search(r"\b[1-9]\d* passed\b", ref.test_output)):
        return rows
    for kind, broken in mutations(src):
        bad = check(task, broken)
        if not diagnostic(bad):
            continue
        rows.append(base | dict(task_id=f"expy_{slug}_{kind}", category=kind,
                                broken_code=broken, reference_solution=src,
                                description=f"Repair the {kind.replace('_',' ')} defect in Exercism {slug}.",
                                compiler_error=bad.check_stderr[:2400]))
        if len(rows) == 8:
            break
    return sorted(rows, key=lambda r: not r["reference_solution"])


def split(groups):
    def rank(slug):
        return hashlib.sha256(f"knurl_py_holdout_{slug}".encode()).digest()

    ordered = sorted(groups, key=rank)
    if len(ordered) < 25:
        raise ValueError(f"Only {len(ordered)} eligible exercises, need 25 for holdout")
    held = set(ordered[:25])
    evaluation, train, natural = [], [], []
    for slug, rows in sorted(groups.items()):
        if slug in held:
            evaluation.append(rows[0] | dict(task_id=f"knurl_py_holdout_{slug}"))
        else:
            for row in rows:
                (train if row["reference_solution"] else natural).append(row)
    return evaluation, train, natural


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1 or not RAW.is_dir():
        parser.error(f"Need positive workers and an Exercism checkout at {RAW}")
    folders = sorted(p for p in RAW.iterdir() if p.is_dir())
    with ThreadPoolExecutor(args.workers) as pool:
        groups = {p.name: rows for p, rows in zip(folders, pool.map(mine, folders), strict=True) if rows}
    evaluation, train, natural = split(groups)
    print(f"Holdout includes {sum(not r['reference_solution'] for r in evaluation)} natural upgrades")
    write("eval_py_exercism_v1", evaluation)
    write("train_py_exercism_v1", train)
    write("train_py_exercism_natural_strict_v1", natural)


if __name__ == "__main__":
    main()
