"""Mine MIT-licensed Exercism Go exercises into verified compiler/race repair tasks.

Reads `data/raw/exercism-go/exercises/practice/*`:
  - Verifies every `.meta/example.go` compiles & passes its real `*_test.go` with `go test -race` + `go vet`.
  - Holds out 25 deterministic unseen exercises into `data/eval_go_exercism_v1.jsonl` (strictly excluded from training).
  - Applies clean-room Go compiler/type/error/map/slice mutations to the remaining ~124 exercises,
    verifying every broken variant FAILS `go test -c` or `go test -race` and capturing real Go diagnostics.
  - Writes verified real-world training tasks to `data/train_go_exercism_v1.jsonl`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from verifier.go_sandbox import _build_go_env, check_go_anti_cheat, load_go_rewards_config

RAW_DIR = REPO_ROOT / "data" / "raw" / "exercism-go" / "exercises" / "practice"
OUT_TRAIN = REPO_ROOT / "data" / "train_go_exercism_v1.jsonl"
OUT_EVAL = REPO_ROOT / "data" / "eval_go_exercism_v1.jsonl"


def _run_go(args: list[str], cwd: Path, env: dict[str, str], timeout: int = 25) -> tuple[bool, str]:
    try:
        proc = subprocess.run(["go", *args], cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout)
        out = (proc.stdout or "") + ("\n" if proc.stdout and proc.stderr else "") + (proc.stderr or "")
        return proc.returncode == 0, out.strip()
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"


def _generate_mutations(src: str) -> list[tuple[str, str, str]]:
    """Return list of (mut_name, category, mutated_code) for a valid Go source file."""
    muts: list[tuple[str, str, str]] = []

    seen = {src}

    def mutate(name, category, pattern, replacement):
        broken = re.sub(pattern, replacement, src, count=1, flags=re.MULTILINE)
        if broken not in seen:
            seen.add(broken)
            muts.append((name, category, broken))

    data = "slices_maps_nil"
    errors = "errors_wrapping"
    api = "interfaces_receivers"
    signature = r"(\bfunc\s+(?:\([^)]*\)\s+)?\w+\([^)]*\)\s+)"
    operand = r"([\w.]+(?:\[\w+\])?)"

    mutate("nil_map_init", data, r"(\w+)\s*:=\s*make\((map\[\w+\](?:\[\])?\*?\w+)(?:,\s*(?:len\(\w+\)|\w+))?\)", r"var \1 \2")
    mutate("err_wrap_v", errors, r'(\bfmt\.Errorf\("[^"\n]*?)%w', r"\1%v")
    mutate("drop_numeric_cast", data, r"\b(?:float(?:32|64)|u?int(?:8|16|32|64)?|rune|byte)\(" + operand + r"\)", r"\1")
    mutate("val_receiver", api, r"(\bfunc\s+\(\w+\s+)\*(\w+\))", r"\1\2")
    mutate("drop_string_conv", data, r"\bstring\(" + operand + r"\)", r"\1")
    mutate("drop_bytes_conv", data, r"\[\]byte\(" + operand + r"\)", r"\1")
    mutate("drop_import", data,
           r'^[ \t]*(?:import[ \t]+)?"(?:strings|strconv|sort|math|errors|fmt|slices|unicode|bytes|regexp|time|sync|io|os|unicode/utf8)"[ \t]*$', "")
    mutate("assign_undeclared", data, r"^([ \t]+\w+[ \t]*):=", r"\1=")
    mutate("missing_err_ret", errors, r"^([ \t]+return [^\n]+),\s*(?:nil|err)[ \t]*$", r"\1")
    mutate("wrong_ret_slice", api, signature + r"\[\](\w+)(?=\s*\{)",
           lambda m: m[1] + ("[]int" if m[2] == "string" else "[]string"))
    mutate("wrong_ret_map", api, signature + r"map\[(\w+)\](\w+)(?=\s*\{)",
           lambda m: m[1] + "map[" + m[2] + "]" + ("int" if m[3] == "string" else "string"))
    mutate("slice_bounds", data, r"\b(\w+)\[([ \t]*\w*):\s*(\w+)\]", r"\1[\2:\3+1]")
    mutate("drop_defer", errors, r"\bdefer\s+(?=[\w.]+\()", "")
    mutate("switch_tag", api, r"\bswitch\s+([\w.]+)\s*\{", r"switch !\1 {")
    mutate("wrong_assertion", api, r"\.\((string|int|bool|float64|\[\]byte)\)",
           lambda m: ".(int)" if m[1] == "string" else ".(string)")
    mutate("len_cap_type", data, r"\b((?:len|cap)\([\w.]+\))", r"uint(\1)")
    mutate("wrong_field_type", api, r"(\btype\s+\w+\s+struct\s*\{\s*\w+\s+)(int|string|bool|float64)\b",
           lambda m: m[1] + ("int" if m[2] == "string" else "string"))
    mutate("drop_deref", api, r"(\breturn\s+|:=\s*|^[ \t]+)\*(\w+)(?=\s*(?:$|,|=))", r"\1\2")
    # A single-result lookup silently yields the zero value for absent keys.
    mutate("drop_comma_ok", data,
           r"\bif\s+_,\s*ok\s*:=\s*[\w.]+\[[^\]\n]+\];\s*!?ok\s*\{[^{}]*\}(?!\s*else)", "")
    mutate("assume_present", data,
           r"\bif\s+([a-zA-Z]\w*),\s*ok\s*:=\s*([\w.]+\[[^\]\n]+\]);\s*ok\s*\{([^{}]*)\}(?!\s*else)",
           r"{\n\1 := \2\3}")
    mutate("unchecked_lookup", data,
           r"(\b[a-zA-Z]\w*),\s*ok\s*(:=\s*[\w.]+\[[^\]\n]+\])\s*if !ok\s*\{[^{}]*\}",
           r"\1 \2")
    mutate("error_as_string", errors, r'(\breturn\s+(?:[^,\n]+,\s*)?)errors\.New\(("[^"\n]*")\)', r"\1\2")
    mutate("format_instead_of_error", errors, r"(\breturn\s+(?:[^,\n]+,\s*)?)fmt\.Errorf\(", r"\1fmt.Sprintf(")
    mutate("reverse_sort", data, r"(sort\.Slice(?:Stable)?\([^,]+,\s*func\s*\([^)]*\)\s*bool\s*\{\s*return\s+[^<>\n}]+)([<>])",
           lambda m: m[1] + (">" if m[2] == "<" else "<"))
    mutate("range_key_as_value", data, r"\bfor\s+_,\s*(\w+)\s*:=\s*range\b", r"for \1 := range")
    mutate("drop_variadic_expansion", data, r"(\bappend\(\w+,\s*\w+)\.\.\.\)", r"\1)")
    mutate("length_as_capacity", data, r"\bmake\((\[\]\w+),\s*0,\s*([^)]+)\)", r"make(\1, \2)")
    mutate("invert_error_check", errors, r"\bif err != nil\b", "if err == nil")
    mutate("drop_address", api, r"(\breturn\s+|:=\s*)&(\w+)", r"\1\2")
    mutate("loop_bound", data, r"(<)\s*len\((\w+)\)", r"<= len(\2)")
    mutate("wrong_param_type", api, r"(\bfunc\s+\w+\(\w+\s+)(int|string|bool|float64)(?=[,)])",
           lambda m: m[1] + ("int" if m[2] == "string" else "string"))
    return muts


def _mine_exercise(ex_dir: Path) -> list[dict[str, Any]]:
    slug = ex_dir.name
    ex_file = ex_dir / ".meta" / "example.go"
    if not ex_file.exists():
        return []
    go_mod = ex_dir / "go.mod"
    if not go_mod.exists():
        return []
    go_mod_txt = go_mod.read_text(encoding="utf-8")
    if "require " in go_mod_txt:
        return []

    ref_code = ex_file.read_text(encoding="utf-8")
    # Skip exercises with non-standard build tags or huge files
    if "//go:build" in ref_code or len(ref_code) > 6500:
        return []

    cfg = load_go_rewards_config()
    if check_go_anti_cheat(ref_code, cfg):
        return []

    test_files = sorted(ex_dir.glob("*_test.go"))
    if not test_files:
        return []
    # Keep single-file + cases_test.go exercises cleanly self-contained
    extra_tests: dict[str, str] = {}
    for tf in test_files:
        extra_tests[tf.name] = tf.read_text(encoding="utf-8")

    # Skip benchmarks-only or exercises referencing external data files on disk
    all_test_txt = "\n".join(extra_tests.values())
    if "os.Open(" in all_test_txt or "os.ReadFile(" in all_test_txt:
        return []

    env = _build_go_env()

    # Step 1: Verify reference passes go test -race + go vet cleanly!
    with tempfile.TemporaryDirectory(prefix=f"knurl_exgo_{slug}_") as tmp:
        d = Path(tmp)
        (d / "go.mod").write_text("module knurltask\n\ngo 1.24\n", encoding="utf-8")
        (d / "solution.go").write_text(ref_code, encoding="utf-8")
        for name, body in extra_tests.items():
            (d / name).write_text(body, encoding="utf-8")

        ok_test, _ = _run_go(["test", "-race", "-count=1", "./..."], d, env, timeout=20)
        if not ok_test:
            return []
        ok_vet, _ = _run_go(["vet", "./..."], d, env, timeout=15)
        if not ok_vet:
            return []

        # Step 2: Generate & verify real mutations
        results: list[dict[str, Any]] = []
        muts = _generate_mutations(ref_code)
        for mut_name, category, broken_code in muts:
            (d / "solution.go").write_text(broken_code, encoding="utf-8")
            comp_ok, comp_out = _run_go(["test", "-c", "-o", os.devnull, "./..."], d, env, timeout=15)
            if comp_out == "TIMEOUT":
                continue
            if not comp_ok:
                diag = comp_out[:2400]
                broken_compile_pass = False
                err_code = "COMPILE"
            else:
                t_ok, t_out = _run_go(["test", "-race", "-count=1", "./..."], d, env, timeout=20)
                if t_ok or t_out == "TIMEOUT":
                    continue
                diag = t_out[:2400]
                broken_compile_pass = True
                err_code = "RUNTIME_OR_RACE"

            # Pack all test files: primary test_code + any helper *_test.go in extra_files
            main_test_name = next((n for n in sorted(extra_tests) if n != "cases_test.go"), sorted(extra_tests)[0])
            other_files = {k: v for k, v in extra_tests.items() if k != main_test_name}

            results.append({
                "task_id": f"exgo_{slug}_{mut_name}",
                "family_id": f"exercism_go_{slug}",
                "category": category,
                "error_code": err_code,
                "description": f"Fix Go error ({mut_name}) in Exercism '{slug}'.",
                "broken_code": broken_code.strip() + "\n",
                "reference_solution": ref_code.strip() + "\n",
                "test_code": extra_tests[main_test_name].strip() + "\n",
                "extra_files": other_files,
                "broken_compile_pass": broken_compile_pass,
                "compiler_error": diag,
                "source": "exercism_go_mined",
                "license": "MIT",
            })
            if len(results) >= 10:
                break

        return results


def main() -> None:
    if not RAW_DIR.exists():
        print(f"ERROR: {RAW_DIR} not found.")
        sys.exit(1)

    ex_dirs = sorted(p for p in RAW_DIR.iterdir() if p.is_dir())
    print(f"Mining {len(ex_dirs)} MIT Exercism Go exercises with 8 workers...")

    by_ex: dict[str, list[dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_mine_exercise, d): d.name for d in ex_dirs}
        for idx, fut in enumerate(as_completed(futs), 1):
            slug = futs[fut]
            rows = fut.result()
            if rows:
                by_ex[slug] = rows
            if idx % 25 == 0 or idx == len(ex_dirs):
                total_rows = sum(len(v) for v in by_ex.values())
                print(f"  [{idx:3d}/{len(ex_dirs)}] exercises_ok={len(by_ex)} tasks={total_rows}", flush=True)

    # Deterministic 25-exercise holdout for unseen real-world Go evaluation (1 task per held-out exercise)
    slugs = sorted(by_ex.keys(), key=lambda s: hashlib.sha256(f"knurl_go_holdout_{s}".encode()).hexdigest())
    eval_slugs = set(slugs[:25])

    eval_rows: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []
    for slug in sorted(by_ex.keys()):
        if slug in eval_slugs:
            eval_rows.append(by_ex[slug][0])
        else:
            train_rows.extend(by_ex[slug])

    OUT_TRAIN.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_TRAIN, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r) + "\n")
    with open(OUT_EVAL, "w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r) + "\n")

    print(f"\nDONE! Mined {len(by_ex)} unique MIT Exercism Go exercises:")
    print(f"  Train: {len(train_rows)} tasks across {len(by_ex) - len(eval_slugs)} exercises -> {OUT_TRAIN}")
    print(f"  Eval:  {len(eval_rows)} unseen exercises -> {OUT_EVAL}")


if __name__ == "__main__":
    main()
