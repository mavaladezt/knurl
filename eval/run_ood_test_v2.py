"""OOD-Test-v2 (Sy-SU/OOD-Test-v2, June-Nov 2026) clean-room multi-language evaluator.

Supports deterministic 60-problem selection (30 Codeforces + 30 AtCoder) pre-split 50/50
into 30 `dev` + 30 `sealed` BEFORE any inference, across 8 languages:
  python, rust, ts, go, cpp, java, kotlin, zig.

Note: Sy-SU/OOD-Test-v2 is a manually gated Hugging Face dataset (`gated: manual`).
Once access is approved on https://huggingface.co/datasets/Sy-SU/OOD-Test-v2,
export HF_TOKEN and run with `--download` (or `hf download Sy-SU/OOD-Test-v2 ...`)
to populate `--data-dir`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "external" / "ood_test_v2"
DEFAULT_RESULTS_DIR = REPO_ROOT / "eval" / "results" / "ood_test_v2"
HF_DATASET_ID = "Sy-SU/OOD-Test-v2"

SUPPORTED_LANGS = ("python", "rust", "ts", "go", "cpp", "java", "kotlin", "zig")

# Stratified 60-problem selection targets (30 AtCoder + 30 Codeforces, every bucket even for exact 50/50 split)
STRATA_TARGETS: dict[str, int] = {
    "atcoder:abc": 20,  # 10 dev + 10 sealed
    "atcoder:arc": 8,   #  4 dev +  4 sealed
    "atcoder:agc": 2,   #  1 dev +  1 sealed
    "codeforces:AB": 10,  # 5 dev + 5 sealed
    "codeforces:CD": 10,  # 5 dev + 5 sealed
    "codeforces:E+": 10,  # 5 dev + 5 sealed
}

LANG_META: dict[str, dict[str, Any]] = {
    "python": {
        "display": "Python 3",
        "fence": "python",
        "tags": r"python|py|python3",
        "io_hint": "Read from standard input (`sys.stdin.buffer.read()` / `sys.stdin`) and write to standard output (`print` / `sys.stdout.write`).",
    },
    "rust": {
        "display": "Rust (rustc, std only)",
        "fence": "rust",
        "tags": r"rust|rs",
        "io_hint": "Write a standalone `fn main()` using only the Rust standard library (`std::io`), reading from stdin and writing to stdout.",
    },
    "ts": {
        "display": "TypeScript (Node.js)",
        "fence": "ts",
        "tags": r"typescript|ts",
        "io_hint": "Write a standalone TypeScript program for Node.js that reads all of stdin synchronously via `import * as fs from 'fs'; const input = fs.readFileSync(0, 'utf8');` and writes to stdout via `console.log` / `process.stdout.write`.",
    },
    "go": {
        "display": "Go",
        "fence": "go",
        "tags": r"go|golang",
        "io_hint": "Write a standalone `package main` program with `func main()` using only the Go standard library (`bufio`, `fmt`, `os`), reading from `os.Stdin` and writing to `os.Stdout`.",
    },
    "cpp": {
        "display": "C++20",
        "fence": "cpp",
        "tags": r"cpp|c\+\+|cxx|cc",
        "io_hint": "Write a standalone C++20 program (`int main()`) using standard headers, reading from `std::cin` and writing to `std::cout`.",
    },
    "java": {
        "display": "Java 21",
        "fence": "java",
        "tags": r"java",
        "io_hint": "Write a standalone Java program with `public class Main` and `public static void main(String[] args) throws Exception`, reading from `System.in` and writing to `System.out`.",
    },
    "kotlin": {
        "display": "Kotlin (JVM)",
        "fence": "kotlin",
        "tags": r"kotlin|kt",
        "io_hint": "Write a standalone Kotlin JVM program with `fun main()` using standard library / Java I/O (`System.`in``), reading from stdin and writing to stdout.",
    },
    "zig": {
        "display": "Zig 0.14.0",
        "fence": "zig",
        "tags": r"zig",
        "io_hint": "Write a standalone Zig 0.14.0 program (`const std = @import(\"std\"); pub fn main() !void`) reading from `std.io.getStdIn()` and writing to `std.io.getStdOut()`.",
    },
}

GENERIC_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+#-]*\s*\n(.*?)```", re.DOTALL)


def tool_env() -> dict[str, str]:
    """Build subprocess environment with $HOME/.cargo/bin and $HOME/.local/bin prepended to PATH."""
    env = os.environ.copy()
    home = str(Path.home())
    prefix = f"{home}/.cargo/bin:{home}/.local/bin:{home}/.local/node/bin"
    env["PATH"] = f"{prefix}:{env.get('PATH', '')}"
    return env


def folder_to_uid(folder: str) -> str:
    if "_" in folder:
        platform, rest = folder.split("_", 1)
        return f"{platform}:{rest}"
    return folder


def classify_problem(folder: str) -> tuple[str, str]:
    """Return (platform, stratum) from folder name like `atcoder_abc461_a` or `codeforces_2285A`."""
    if folder.startswith("atcoder_"):
        m = re.match(r"atcoder_([a-z]+)\d+_", folder)
        contest_type = m.group(1) if m else "other"
        return "atcoder", f"atcoder:{contest_type}"
    if folder.startswith("codeforces_"):
        m = re.match(r"codeforces_\d+([A-Z])", folder)
        letter = m.group(1) if m else "Z"
        if letter in ("A", "B"):
            tier = "AB"
        elif letter in ("C", "D"):
            tier = "CD"
        else:
            tier = "E+"
        return "codeforces", f"codeforces:{tier}"
    return "other", "other:unknown"


def sha_key(folder: str) -> str:
    return hashlib.sha256(f"ood_test_v2:{folder}".encode("utf-8")).hexdigest()


def build_split_manifest_from_folders(folders: list[str], manifest_path: Path) -> dict[str, Any]:
    """Deterministically select 60 problems (30 Codeforces + 30 AtCoder) and split 30 dev / 30 sealed."""
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    buckets: dict[str, list[str]] = defaultdict(list)
    for folder in sorted(set(folders)):
        _, stratum = classify_problem(folder)
        buckets[stratum].append(folder)

    splits: dict[str, str] = {}
    uid_map: dict[str, str] = {}
    strata_map: dict[str, str] = {}
    by_platform_and_split: dict[str, dict[str, int]] = defaultdict(lambda: {"dev": 0, "sealed": 0})

    # Primary stratified selection when all expected strata are populated.
    if all(len(buckets.get(s, [])) >= n for s, n in STRATA_TARGETS.items()):
        for stratum in sorted(STRATA_TARGETS):
            target = STRATA_TARGETS[stratum]
            ordered = sorted(buckets[stratum], key=sha_key)[:target]
            half = target // 2
            for idx, folder in enumerate(ordered):
                sp = "dev" if idx < half else "sealed"
                plat, _ = classify_problem(folder)
                splits[folder] = sp
                uid_map[folder] = folder_to_uid(folder)
                strata_map[folder] = stratum
                by_platform_and_split[plat][sp] += 1
    else:
        # Fallback: 30 per platform (or all available up to 60) sorted by SHA-256 hash.
        by_plat: dict[str, list[str]] = defaultdict(list)
        for folder in sorted(set(folders)):
            plat, _ = classify_problem(folder)
            by_plat[plat].append(folder)
        for plat in sorted(by_plat):
            cap = min(30, (len(by_plat[plat]) // 2) * 2)
            ordered = sorted(by_plat[plat], key=sha_key)[:cap]
            half = cap // 2
            for idx, folder in enumerate(ordered):
                sp = "dev" if idx < half else "sealed"
                _, stratum = classify_problem(folder)
                splits[folder] = sp
                uid_map[folder] = folder_to_uid(folder)
                strata_map[folder] = stratum
                by_platform_and_split[plat][sp] += 1

    manifest = {
        "created_utc": datetime.now(UTC).isoformat(),
        "dataset": HF_DATASET_ID,
        "hash_scheme": "sha256('ood_test_v2:' + folder)",
        "total_available": len(set(folders)),
        "selected_total": len(splits),
        "dev_count": sum(1 for v in splits.values() if v == "dev"),
        "sealed_count": sum(1 for v in splits.values() if v == "sealed"),
        "by_platform_and_split": dict(sorted(by_platform_and_split.items())),
        "strata_targets": STRATA_TARGETS,
        "splits": dict(sorted(splits.items())),
        "uid_map": dict(sorted(uid_map.items())),
        "strata_map": dict(sorted(strata_map.items())),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def fetch_public_problem_folders() -> list[str]:
    """Fetch the 456 problem directory names from the public HF repo tree API."""
    url = f"https://huggingface.co/api/datasets/{HF_DATASET_ID}/tree/main/problems"
    resp = httpx.get(url, timeout=30.0, follow_redirects=True)
    resp.raise_for_status()
    return sorted(x["path"].split("/")[1] for x in resp.json() if x.get("type") == "directory")


def resolve_hf_token(cli_token: str | None) -> str | None:
    if cli_token:
        return cli_token.strip()
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    for p in (Path.home() / ".cache" / "huggingface" / "token", Path.home() / ".huggingface" / "token"):
        if p.is_file():
            tok = p.read_text(encoding="utf-8").strip()
            if tok:
                return tok
    return None


def download_selected_dataset(data_dir: Path, manifest: dict[str, Any], token: str | None) -> None:
    """Download README.md, Tasks/generation.json, and the 60 selected problem packages."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    selected_folders = sorted(manifest["splits"].keys())
    files_to_fetch = ["README.md", "Tasks/generation.json"]
    for folder in selected_folders:
        for rel in ("description.json", "cases.json", "tasks.json", "checker.cpp"):
            files_to_fetch.append(f"problems/{folder}/{rel}")

    print(
        f"[ood-v2] Downloading {len(files_to_fetch)} files for {len(selected_folders)} selected problems "
        f"into {data_dir}...",
        flush=True,
    )
    with httpx.Client(timeout=120.0, follow_redirects=True, headers=headers) as client:
        for idx, rel_path in enumerate(files_to_fetch, 1):
            dst = data_dir / rel_path
            if dst.exists() and dst.stat().st_size > 0:
                continue
            url = f"https://huggingface.co/datasets/{HF_DATASET_ID}/resolve/main/{rel_path}"
            resp = client.get(url)
            if resp.status_code in (401, 403):
                err_code = resp.headers.get("x-error-code", "AuthRequired")
                err_msg = resp.headers.get("x-error-message", "Access restricted")
                raise SystemExit(
                    f"[ood-v2] BLOCKED ({resp.status_code} {err_code}) fetching {rel_path}: {err_msg}\n"
                    f"Request access at https://huggingface.co/datasets/{HF_DATASET_ID}, then set HF_TOKEN "
                    f"(or pass --hf-token) and re-run with --download."
                )
            resp.raise_for_status()
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(resp.content)
            if idx % 20 == 0 or idx == len(files_to_fetch):
                print(f"  downloaded [{idx}/{len(files_to_fetch)}]", flush=True)
    print("[ood-v2] Download complete.", flush=True)


def extract_code(text: str, lang: str) -> str:
    if not text:
        return ""
    tags = LANG_META[lang]["tags"]
    lang_re = re.compile(rf"```(?:{tags})\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
    m = lang_re.findall(text)
    if m:
        return m[-1].strip()
    m2 = GENERIC_FENCE_RE.findall(text)
    return m2[-1].strip() if m2 else ""


def norm_out(s: str) -> str:
    """Normalize stdout: strip trailing spaces per line and leading/trailing blank lines."""
    lines = [line.rstrip() for line in s.replace("\r\n", "\n").replace("\r", "\n").splitlines()]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def _find_java_class_name(code: str) -> str:
    m = re.search(r"\bpublic\s+(?:final\s+)?class\s+([A-Za-z_][A-Za-z0-9_]*)", code)
    if m:
        return m.group(1)
    m2 = re.search(r"\bclass\s+([A-Za-z_][A-Za-z0-9_]*)", code)
    return m2.group(1) if m2 else "Main"


def compile_solution(
    lang: str,
    code: str,
    workdir: Path,
    env: dict[str, str],
    compile_timeout_s: float = 45.0,
) -> tuple[bool, list[str], str]:
    """Compile (if needed) and return (compile_ok, run_cmd, compile_error)."""
    if lang == "python":
        src = workdir / "sol.py"
        src.write_text(code + "\n", encoding="utf-8")
        try:
            chk = subprocess.run(
                [sys.executable, "-m", "py_compile", str(src)],
                capture_output=True,
                text=True,
                timeout=compile_timeout_s,
                cwd=workdir,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return False, [], "compile_timeout"
        if chk.returncode != 0:
            return False, [], f"compile_err: {(chk.stderr or chk.stdout)[-240:]}"
        return True, [sys.executable, str(src)], ""

    if lang == "rust":
        src = workdir / "sol.rs"
        exe = workdir / "sol"
        src.write_text(code + "\n", encoding="utf-8")
        cmd = ["rustc", "-O", "-o", str(exe), str(src)]
        run_cmd = [str(exe)]
    elif lang == "cpp":
        src = workdir / "sol.cpp"
        exe = workdir / "sol"
        src.write_text(code + "\n", encoding="utf-8")
        cmd = ["g++", "-O2", "-std=c++20", "-o", str(exe), str(src)]
        run_cmd = [str(exe)]
    elif lang == "go":
        src = workdir / "main.go"
        exe = workdir / "sol"
        src.write_text(code + "\n", encoding="utf-8")
        (workdir / "go.mod").write_text("module oodsol\n\ngo 1.22\n", encoding="utf-8")
        cmd = ["go", "build", "-o", str(exe), str(src)]
        run_cmd = [str(exe)]
    elif lang == "java":
        cls_name = _find_java_class_name(code)
        src = workdir / f"{cls_name}.java"
        src.write_text(code + "\n", encoding="utf-8")
        cmd = ["javac", str(src)]
        run_cmd = ["java", "-Xmx512m", "-cp", str(workdir), cls_name]
    elif lang == "kotlin":
        src = workdir / "Main.kt"
        jar = workdir / "sol.jar"
        src.write_text(code + "\n", encoding="utf-8")
        cmd = ["kotlinc", str(src), "-include-runtime", "-d", str(jar)]
        run_cmd = ["java", "-Xmx512m", "-jar", str(jar)]
    elif lang == "zig":
        src = workdir / "sol.zig"
        exe = workdir / "sol"
        src.write_text(code + "\n", encoding="utf-8")
        cmd = ["zig", "build-exe", "-O", "ReleaseFast", f"-femit-bin={exe}", str(src)]
        run_cmd = [str(exe)]
    elif lang == "ts":
        src = workdir / "sol.ts"
        src.write_text(code + "\n", encoding="utf-8")
        ts_cache_nm = REPO_ROOT / "verifier" / "ts_cache" / "node_modules"
        if shutil.which("tsc", path=env.get("PATH")) and ts_cache_nm.is_dir():
            nm_link = workdir / "node_modules"
            if not nm_link.exists():
                os.symlink(ts_cache_nm, nm_link)
            tsconfig = {
                "compilerOptions": {
                    "target": "ES2022",
                    "module": "commonjs",
                    "moduleResolution": "node",
                    "esModuleInterop": True,
                    "skipLibCheck": True,
                    "outDir": "dist",
                    "typeRoots": [str(ts_cache_nm / "@types")],
                },
                "include": ["sol.ts"],
            }
            (workdir / "tsconfig.json").write_text(json.dumps(tsconfig), encoding="utf-8")
            cmd = ["tsc", "--project", "tsconfig.json", "--pretty", "false"]
            run_cmd = ["node", str(workdir / "dist" / "sol.js")]
        else:
            # Fallback to Node 22 native TypeScript type-transform execution.
            return True, ["node", "--no-warnings", "--experimental-transform-types", str(src)], ""
    else:
        return False, [], f"unsupported_lang:{lang}"

    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=compile_timeout_s,
            cwd=workdir,
            env=env,
        )
    except FileNotFoundError as exc:
        return False, [], f"toolchain_missing: {exc}"
    except subprocess.TimeoutExpired:
        return False, [], "compile_timeout"
    if res.returncode != 0:
        diag = (res.stderr or res.stdout or "").strip()
        return False, [], f"compile_err: {diag[-280:]}"
    return True, run_cmd, ""


def verify_stdin_solution(
    lang: str,
    code: str,
    cases: list[dict[str, Any]],
    case_timeout_s: float = 4.0,
    compile_timeout_s: float = 45.0,
    checker_exe: Path | None = None,
) -> tuple[bool, bool, int, int, str]:
    """Compile and run stdin/stdout tests.

    Returns (compile_ok, all_passed, cases_passed, cases_total, error_msg).
    """
    if not code.strip():
        return False, False, 0, len(cases), "empty_code"

    env = tool_env()
    with tempfile.TemporaryDirectory(prefix=f"ood_v2_{lang}_") as td:
        workdir = Path(td)
        compile_ok, run_cmd, cerr = compile_solution(
            lang, code, workdir, env, compile_timeout_s=compile_timeout_s
        )
        if not compile_ok:
            return False, False, 0, len(cases), cerr

        passed = 0
        for idx, tc in enumerate(cases):
            tc_input = str(tc.get("input", ""))
            tc_expected = str(tc.get("expected_output", tc.get("output", "")))
            try:
                res = subprocess.run(
                    run_cmd,
                    input=tc_input,
                    capture_output=True,
                    text=True,
                    timeout=case_timeout_s,
                    cwd=workdir,
                    env=env,
                )
            except subprocess.TimeoutExpired:
                return True, False, passed, len(cases), f"timeout_on_case_{idx}"
            if res.returncode != 0:
                err_tail = (res.stderr or res.stdout or "")[-180:].strip()
                return True, False, passed, len(cases), f"runtime_err_case_{idx}: {err_tail}"

            if checker_exe is not None and checker_exe.is_file():
                in_f = workdir / "_in.txt"
                out_f = workdir / "_out.txt"
                ans_f = workdir / "_ans.txt"
                in_f.write_text(tc_input, encoding="utf-8")
                out_f.write_text(res.stdout, encoding="utf-8")
                ans_f.write_text(tc_expected, encoding="utf-8")
                try:
                    chk = subprocess.run(
                        [str(checker_exe), str(in_f), str(out_f), str(ans_f)],
                        capture_output=True,
                        text=True,
                        timeout=case_timeout_s,
                        cwd=workdir,
                        env=env,
                    )
                except subprocess.TimeoutExpired:
                    return True, False, passed, len(cases), f"checker_timeout_case_{idx}"
                if chk.returncode != 0:
                    return True, False, passed, len(cases), f"checker_wa_case_{idx}"
            else:
                if norm_out(res.stdout) != norm_out(tc_expected):
                    return True, False, passed, len(cases), f"wrong_answer_case_{idx}"
            passed += 1
        return True, True, passed, len(cases), ""


def load_problem_item(
    data_dir: Path,
    folder: str,
    gen_index: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Load statement, samples, and scoring test cases for one OOD-Test-v2 problem."""
    pdir = data_dir / "problems" / folder
    desc_path = pdir / "description.json"
    cases_path = pdir / "cases.json"
    tasks_path = pdir / "tasks.json"

    if not desc_path.is_file() or not cases_path.is_file():
        raise FileNotFoundError(
            f"Missing problem package files under {pdir}. "
            f"Ensure Sy-SU/OOD-Test-v2 is downloaded into {data_dir}."
        )

    desc = json.loads(desc_path.read_text(encoding="utf-8"))
    cases_doc = json.loads(cases_path.read_text(encoding="utf-8"))
    all_cases: list[dict[str, Any]] = list(cases_doc.get("cases", []))
    case_by_id = {str(c.get("case_id", i)): c for i, c in enumerate(all_cases)}

    uid = str(desc.get("uid") or folder_to_uid(folder))
    score_case_ids: list[str] = []
    if tasks_path.is_file():
        tasks_doc = json.loads(tasks_path.read_text(encoding="utf-8"))
        gen_insts = (
            tasks_doc.get("tasks", {}).get("generation", {}).get("instances", [])
            if isinstance(tasks_doc.get("tasks"), dict)
            else []
        )
        if gen_insts and isinstance(gen_insts[0], dict):
            score_case_ids = [str(cid) for cid in gen_insts[0].get("score_case_ids", [])]

    if score_case_ids:
        score_cases = [case_by_id[cid] for cid in score_case_ids if cid in case_by_id]
    else:
        score_cases = all_cases

    # Prefer visibility-projected Tasks/generation.json entry when available.
    gen_item = gen_index.get(f"{uid}:generation") or gen_index.get(uid)
    vis_desc = (gen_item.get("description") if isinstance(gen_item, dict) else None) or desc

    stmt_obj = vis_desc.get("statement", "")
    statement_text = stmt_obj.get("text", "") if isinstance(stmt_obj, dict) else str(stmt_obj or "")

    constraints = vis_desc.get("constraints")
    if isinstance(constraints, dict):
        constraints_text = constraints.get("text") or json.dumps(constraints, ensure_ascii=False)
    elif isinstance(constraints, list):
        constraints_text = "\n".join(str(x) for x in constraints)
    else:
        constraints_text = str(constraints or "")

    io_spec = vis_desc.get("io")
    if isinstance(io_spec, dict):
        io_parts = []
        for k in ("input", "output", "format", "notes", "text"):
            if io_spec.get(k):
                io_parts.append(f"{k.capitalize()}: {io_spec[k]}")
        io_text = "\n".join(io_parts)
    else:
        io_text = str(io_spec or "")

    # Public sample cases only (never include hidden/generated cases in the prompt).
    samples = []
    if isinstance(gen_item, dict) and isinstance(gen_item.get("cases"), list):
        samples = gen_item["cases"]
    else:
        samples = [c for c in all_cases if c.get("kind") == "sample"]

    return {
        "folder": folder,
        "uid": uid,
        "title": str(vis_desc.get("title") or desc.get("title") or uid),
        "platform": str(desc.get("platform") or classify_problem(folder)[0]),
        "release_date": str(desc.get("release_date") or ""),
        "rating": desc.get("rating"),
        "statement": statement_text,
        "constraints": constraints_text,
        "io_text": io_text,
        "samples": samples,
        "score_cases": score_cases,
        "checker_cpp": pdir / "checker.cpp",
    }


def build_messages(item: dict[str, Any], lang: str, disable_thinking: bool = False) -> list[dict[str, str]]:
    meta = LANG_META[lang]
    sections = [f"### Problem: {item['title']} ({item['uid']})", item["statement"].strip()]
    if item["io_text"].strip():
        sections.append(f"### Input / Output Format\n{item['io_text'].strip()}")
    if item["constraints"].strip():
        sections.append(f"### Constraints\n{item['constraints'].strip()}")
    if item["samples"]:
        sample_blocks = []
        for idx, s in enumerate(item["samples"][:4], 1):
            sin = str(s.get("input", "")).rstrip("\n")
            sout = str(
                s.get("expected_output")
                or s.get("output")
                or (s.get("source", {}) or {}).get("published_sample_output", "")
            ).rstrip("\n")
            sample_blocks.append(
                f"Sample {idx} Input:\n```\n{sin}\n```\nSample {idx} Output:\n```\n{sout}\n```"
            )
        sections.append("### Sample Cases\n" + "\n\n".join(sample_blocks))

    sections.append(
        f"### Instructions\n"
        f"Write a complete, standalone {meta['display']} program solving the problem above. "
        f"{meta['io_hint']} "
        f"Return ONLY the complete source code inside one ```{meta['fence']} code block."
    )
    user_content = "\n\n".join(s for s in sections if s)
    if disable_thinking:
        user_content = "/no_think\n" + user_content

    return [
        {
            "role": "system",
            "content": (
                f"You are an expert competitive programmer in {meta['display']}. "
                f"Return only clean, fast, standalone {meta['display']} code inside one "
                f"```{meta['fence']} code block."
            ),
        },
        {"role": "user", "content": user_content},
    ]


def run_toolchain_self_test(langs: list[str]) -> bool:
    """Compile and run a tiny A+B stdin/stdout program for each requested language."""
    samples: dict[str, str] = {
        "python": "import sys\na, b = map(int, sys.stdin.read().split())\nprint(a + b)\n",
        "rust": (
            "use std::io::{self, Read};\n"
            "fn main() {\n"
            "    let mut s = String::new();\n"
            "    io::stdin().read_to_string(&mut s).unwrap();\n"
            "    let mut it = s.split_whitespace().map(|x| x.parse::<i64>().unwrap());\n"
            "    let a = it.next().unwrap(); let b = it.next().unwrap();\n"
            "    println!(\"{}\", a + b);\n"
            "}\n"
        ),
        "ts": (
            "import * as fs from 'fs';\n"
            "const [a, b] = fs.readFileSync(0, 'utf8').trim().split(/\\s+/).map(Number);\n"
            "console.log(a + b);\n"
        ),
        "go": (
            "package main\nimport \"fmt\"\n"
            "func main() { var a, b int64; fmt.Scan(&a, &b); fmt.Println(a + b) }\n"
        ),
        "cpp": (
            "#include <iostream>\n"
            "int main() { long long a, b; if (std::cin >> a >> b) std::cout << (a + b) << '\\n'; }\n"
        ),
        "java": (
            "import java.util.*;\n"
            "public class Main {\n"
            "  public static void main(String[] args) {\n"
            "    Scanner sc = new Scanner(System.in);\n"
            "    System.out.println(sc.nextLong() + sc.nextLong());\n"
            "  }\n"
            "}\n"
        ),
        "kotlin": (
            "import java.util.Scanner\n"
            "fun main() { val sc = Scanner(System.`in`); println(sc.nextLong() + sc.nextLong()) }\n"
        ),
        "zig": (
            "const std = @import(\"std\");\n"
            "pub fn main() !void {\n"
            "    var gpa = std.heap.GeneralPurposeAllocator(.{}){};\n"
            "    defer _ = gpa.deinit();\n"
            "    const data = try std.io.getStdIn().readToEndAlloc(gpa.allocator(), 1024);\n"
            "    defer gpa.allocator().free(data);\n"
            "    var it = std.mem.tokenizeAny(u8, data, \" \\n\\r\\t\");\n"
            "    const a = try std.fmt.parseInt(i64, it.next().?, 10);\n"
            "    const b = try std.fmt.parseInt(i64, it.next().?, 10);\n"
            "    try std.io.getStdOut().writer().print(\"{d}\\n\", .{a + b});\n"
            "}\n"
        ),
    }
    cases = [
        {"input": "2 3\n", "expected_output": "5\n"},
        {"input": "1000000000 2000000000\n", "expected_output": "3000000000  \n"},
    ]
    all_ok = True
    for lang in langs:
        t0 = time.perf_counter()
        cok, pok, n_ok, n_tot, err = verify_stdin_solution(lang, samples[lang], cases)
        dt = time.perf_counter() - t0
        status = "PASS" if (cok and pok) else f"FAIL ({err})"
        print(f"  self-test [{lang:6s}]: {status} ({n_ok}/{n_tot}, {dt:.2f}s)", flush=True)
        if not (cok and pok):
            all_ok = False
    return all_ok


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Evaluate a model on Sy-SU/OOD-Test-v2 (June-Nov 2026) across 8 languages."
    )
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--split", choices=["dev", "sealed", "all"], default="dev")
    ap.add_argument("--lang", choices=list(SUPPORTED_LANGS), default="python")
    ap.add_argument("--base-url", type=str, default="")
    ap.add_argument("--model", type=str, default="")
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--case-timeout", type=float, default=4.0)
    ap.add_argument("--compile-timeout", type=float, default=45.0)
    ap.add_argument("--max-cases", type=int, default=0, help="Optional cap on cases per problem (0 = all).")
    ap.add_argument("--use-checker", action="store_true", help="Compile and use checker.cpp when testlib.h is provided.")
    ap.add_argument("--testlib-dir", type=Path, default=None, help="Directory containing testlib.h for --use-checker.")
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--prepare-manifest", action="store_true", help="Create/verify split_manifest.json and exit.")
    ap.add_argument("--download", action="store_true", help="Download selected OOD-Test-v2 files (requires HF_TOKEN).")
    ap.add_argument("--hf-token", type=str, default=None, help="Optional HF token (defaults to HF_TOKEN env var).")
    ap.add_argument("--self-test", choices=["none", "lang", "all"], default="none", help="Run compiler/runtime self-test and exit.")
    args = ap.parse_args()

    if args.self_test != "none":
        target_langs = list(SUPPORTED_LANGS) if args.self_test == "all" else [args.lang]
        ok = run_toolchain_self_test(target_langs)
        raise SystemExit(0 if ok else 1)

    manifest_path = args.data_dir / "split_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        problems_dir = args.data_dir / "problems"
        if problems_dir.is_dir() and any(problems_dir.iterdir()):
            folders = sorted(p.name for p in problems_dir.iterdir() if p.is_dir())
        else:
            folders = fetch_public_problem_folders()
        manifest = build_split_manifest_from_folders(folders, manifest_path)

    if args.prepare_manifest:
        summary = {k: v for k, v in manifest.items() if k not in ("splits", "uid_map", "strata_map")}
        print(json.dumps(summary, indent=2), flush=True)
        return

    if args.download:
        tok = resolve_hf_token(args.hf_token)
        download_selected_dataset(args.data_dir, manifest, tok)
        if not args.base_url:
            return

    if not args.base_url or not args.model or not args.tag:
        ap.error("--base-url, --model, and --tag are required for evaluation mode.")

    splits: dict[str, str] = manifest["splits"]
    selected = sorted(
        folder for folder, sp in splits.items() if args.split == "all" or sp == args.split
    )

    gen_index: dict[str, dict[str, Any]] = {}
    gen_json = args.data_dir / "Tasks" / "generation.json"
    if gen_json.is_file():
        raw_gen = json.loads(gen_json.read_text(encoding="utf-8"))
        if isinstance(raw_gen, list):
            for entry in raw_gen:
                if isinstance(entry, dict) and entry.get("task_id"):
                    gen_index[str(entry["task_id"])] = entry

    items = [load_problem_item(args.data_dir, folder, gen_index) for folder in selected]
    args.results_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[ood-v2] tag={args.tag} lang={args.lang} split={args.split} tasks={len(items)}",
        flush=True,
    )

    records: list[dict[str, Any]] = []
    latencies: list[float] = []
    speeds: list[float] = []
    by_platform: dict[str, list[bool]] = defaultdict(list)
    by_stratum: dict[str, list[bool]] = defaultdict(list)
    infra_errors = 0

    with tempfile.TemporaryDirectory(prefix="ood_v2_checkers_") as checker_td:
        checker_dir = Path(checker_td)
        env = tool_env()

        with httpx.Client(timeout=args.timeout) as client:
            for idx, item in enumerate(items, 1):
                msgs = build_messages(item, args.lang, disable_thinking=args.disable_thinking)
                t0 = time.perf_counter()
                raw, tps, err = "", 0.0, ""
                try:
                    resp = client.post(
                        f"{args.base_url.rstrip('/')}/chat/completions",
                        json={
                            "model": args.model,
                            "messages": msgs,
                            "temperature": 0.0,
                            "seed": 42,
                            "max_tokens": args.max_tokens,
                        },
                    )
                    resp.raise_for_status()
                    body = resp.json()
                    raw = body["choices"][0]["message"]["content"] or ""
                    tps = float(body.get("timings", {}).get("predicted_per_second", 0.0) or 0.0)
                except Exception as exc:
                    infra_errors += 1
                    err = str(exc)[:200]
                dt = time.perf_counter() - t0
                latencies.append(dt)
                if tps > 0:
                    speeds.append(tps)

                code = extract_code(raw, args.lang)
                fmt_ok = bool(code.strip())
                cases = item["score_cases"]
                if args.max_cases > 0:
                    cases = cases[: args.max_cases]

                checker_exe: Path | None = None
                if (
                    args.use_checker
                    and args.testlib_dir is not None
                    and Path(item["checker_cpp"]).is_file()
                ):
                    cand_exe = checker_dir / f"checker_{item['folder']}"
                    chk_build = subprocess.run(
                        [
                            "g++",
                            "-O2",
                            "-std=c++17",
                            f"-I{args.testlib_dir}",
                            str(item["checker_cpp"]),
                            "-o",
                            str(cand_exe),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=30.0,
                        env=env,
                    )
                    if chk_build.returncode == 0:
                        checker_exe = cand_exe

                if not fmt_ok:
                    compile_ok, passed, n_ok, n_tot, verr = False, False, 0, len(cases), "no_code_block"
                else:
                    compile_ok, passed, n_ok, n_tot, verr = verify_stdin_solution(
                        args.lang,
                        code,
                        cases,
                        case_timeout_s=args.case_timeout,
                        compile_timeout_s=args.compile_timeout,
                        checker_exe=checker_exe,
                    )

                plat, stratum = classify_problem(item["folder"])
                by_platform[plat].append(passed)
                by_stratum[stratum].append(passed)
                records.append(
                    {
                        "folder": item["folder"],
                        "problem_uid": item["uid"],
                        "platform": plat,
                        "stratum": stratum,
                        "release_date": item["release_date"],
                        "rating": item["rating"],
                        "lang": args.lang,
                        "format_valid": fmt_ok,
                        "compile_ok": compile_ok,
                        "passed": passed,
                        "cases_passed": n_ok,
                        "cases_total": n_tot,
                        "verify_error": verr,
                        "infra_error": err,
                        "latency_s": round(dt, 3),
                        "tok_s": round(tps, 2),
                    }
                )
                if idx % 10 == 0 or idx == len(items):
                    pr = sum(r["passed"] for r in records) / len(records)
                    cr = sum(r["compile_ok"] for r in records) / len(records)
                    print(
                        f"  [{idx:2d}/{len(items)}] compile@1={cr*100:5.1f}% pass@1={pr*100:5.1f}% "
                        f"p50={statistics.median(latencies):.2f}s "
                        f"tok/s={statistics.median(speeds) if speeds else 0:.1f}",
                        flush=True,
                    )

    summary = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "dataset": HF_DATASET_ID,
        "tag": args.tag,
        "model": args.model,
        "lang": args.lang,
        "split": args.split,
        "num_tasks": len(records),
        "pass@1": round(sum(r["passed"] for r in records) / len(records), 4) if records else 0.0,
        "compile@1": round(sum(r["compile_ok"] for r in records) / len(records), 4) if records else 0.0,
        "format_valid_rate": round(sum(r["format_valid"] for r in records) / len(records), 4) if records else 0.0,
        "infra_errors": infra_errors,
        "p50_latency_s": round(statistics.median(latencies), 3) if latencies else 0.0,
        "median_tok_s": round(statistics.median(speeds), 2) if speeds else 0.0,
        "by_platform": {
            k: {"count": len(v), "pass@1": round(sum(v) / len(v), 4)}
            for k, v in sorted(by_platform.items())
        },
        "by_stratum": {
            k: {"count": len(v), "pass@1": round(sum(v) / len(v), 4)}
            for k, v in sorted(by_stratum.items())
        },
        "records": records,
    }
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_p = args.results_dir / f"{args.tag}_{args.lang}_{args.split}_{ts}.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2), flush=True)
    print(f"Saved: {out_p}", flush=True)


if __name__ == "__main__":
    main()
