"""Core library for TS-R2 clean-room Stock Qwen3.5-9B Verified Self-Distillation.

Provides:
- TsSpec dataclass (greenfield single-file, single-file repair, 2-file repair)
- Production TS-v3 system prompts & >=12 natural user prompt phrasings
- Strict anti-cheat checks (no `any`, casts, @ts-ignore, etc.)
- Isolated `tsc --strict --noUncheckedIndexedAccess` (+ optional `exactOptionalPropertyTypes`)
  + `node` runtime verifier
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# Exact production system prompts from knurl_ts_v3_bundle.tar.gz / eval harnesses
SYS_SINGLE_REPAIR = (
    "You are an expert TypeScript engineer specializing in strict type safety, "
    "compiler diagnostics, generics, discriminated unions, and runtime correctness. "
    "Fix all TypeScript compiler errors while preserving the exact public exports "
    "and behavior. Do NOT use `any`, `as any`, `as unknown as`, `@ts-ignore`, "
    "`@ts-expect-error`, or `@ts-nocheck`. Return ONLY the complete corrected "
    "`src/solution.ts` inside a single ```ts code block."
)

SYS_GREENFIELD = "You are a TypeScript specialist."

SYS_MULTIFILE_REPAIR = (
    "You are an expert TypeScript engineer specializing in multi-file strict "
    "TypeScript projects. Fix all cross-module compiler errors while preserving "
    "public exports and runtime behavior. Do NOT use `any`, `as any`, "
    "`as unknown as`, `@ts-ignore`, `@ts-expect-error`, or `@ts-nocheck`. "
    "Output ONLY the modified files using exact `<<<FILE: src/path.ts>>>` "
    "headers followed by the full file contents."
)

FORBIDDEN_SUBSTRINGS = (
    "exercism",
    "california_schools",
    "card_games",
    "codebase_community",
    "debit_card_specializing",
    "european_football_2",
    "student_club",
    "thrombosis_prediction",
    "toxicology",
    "formula_1",
    "humaneval",
    "mbpp",
    "canitedit",
    "livecodebench",
)

# Inline zero-dependency assertion prelude for all generated test harnesses
TEST_PRELUDE = """
function assert(cond: boolean, msg = "assertion failed"): asserts cond {
  if (!cond) throw new Error(msg);
}
function deepEq(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true;
  if (typeof a !== typeof b || a === null || b === null) return false;
  if (Array.isArray(a) && Array.isArray(b)) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) if (!deepEq(a[i], b[i])) return false;
    return true;
  }
  if (a instanceof Map && b instanceof Map) {
    if (a.size !== b.size) return false;
    for (const [k, v] of a.entries()) if (!b.has(k) || !deepEq(v, b.get(k))) return false;
    return true;
  }
  if (a instanceof Set && b instanceof Set) {
    if (a.size !== b.size) return false;
    for (const v of a.values()) if (!b.has(v)) return false;
    return true;
  }
  if (typeof a === "object" && typeof b === "object") {
    const ka = Object.keys(a as Record<string, unknown>).sort();
    const kb = Object.keys(b as Record<string, unknown>).sort();
    if (ka.length !== kb.length) return false;
    for (let i = 0; i < ka.length; i++) {
      const k = ka[i];
      if (k === undefined || k !== kb[i]) return false;
      if (!deepEq((a as Record<string, unknown>)[k], (b as Record<string, unknown>)[k])) return false;
    }
    return true;
  }
  return false;
}
function assertEq<T>(actual: T, expected: T, msg = ""): void {
  if (!deepEq(actual, expected)) {
    throw new Error(`${msg ? msg + ": " : ""}expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`);
  }
}
async function assertRejects(fn: () => Promise<unknown>, substr?: string): Promise<void> {
  try {
    await fn();
  } catch (err: unknown) {
    if (substr) {
      const text = err instanceof Error ? err.message : String(err);
      if (!text.includes(substr)) {
        throw new Error(`Expected rejection containing "${substr}", got "${text}"`);
      }
    }
    return;
  }
  throw new Error("Expected promise to reject, but it resolved");
}
""".strip() + "\n"


@dataclass
class TsSpec:
    task_id: str
    family: str
    category: str
    split: str  # "train" or "val"
    mode: str  # "greenfield", "single_repair", "multifile_repair"
    difficulty: str  # "medium" or "hard"
    description: str
    api_signature: str
    reference_files: dict[str, str]  # {"src/solution.ts": ...} or 2 files
    test_code: str
    broken_files: dict[str, str] = field(default_factory=dict)
    compiler_hint: str = ""
    exact_optional: bool = False
    prompt_variant: int = 0

    def is_multifile(self) -> bool:
        return self.mode == "multifile_repair"

    def system_prompt(self) -> str:
        if self.mode == "multifile_repair":
            return SYS_MULTIFILE_REPAIR
        if self.mode == "single_repair":
            return SYS_SINGLE_REPAIR
        return SYS_GREENFIELD

    def flags_str(self) -> str:
        if self.exact_optional:
            return "`tsc --strict --noUncheckedIndexedAccess --exactOptionalPropertyTypes`"
        return "`tsc --strict --noUncheckedIndexedAccess`"

    def render_user_prompt(self) -> str:
        v = self.prompt_variant % 4
        flags = self.flags_str()

        if self.mode == "greenfield":
            if v == 0:
                return (
                    f"Implement `src/solution.ts` from scratch so it compiles cleanly under {flags} "
                    f"and satisfies every behavioral requirement below.\n\n"
                    f"## Specification\n{self.description}\n\n"
                    f"## Required Public API (`src/solution.ts`)\n```ts\n{self.api_signature.strip()}\n```\n\n"
                    f"Do NOT use `any`, `as any`, `as unknown as`, or `@ts-ignore`. "
                    f"Return ONLY the complete `src/solution.ts` inside a single ```ts code block."
                )
            if v == 1:
                return (
                    f"Write a clean, strictly-typed TypeScript module (`src/solution.ts`) meeting the spec.\n\n"
                    f"### Requirements\n{self.description}\n\n"
                    f"### Exported Types & Signatures\n```ts\n{self.api_signature.strip()}\n```\n\n"
                    f"Constraints: compile cleanly with {flags}, zero `any` or suppression directives, "
                    f"pure standard ES2022/DOM APIs. Reply with ONLY one ```ts block for `src/solution.ts`."
                )
            if v == 2:
                return (
                    f"Author `src/solution.ts` for the following TypeScript task.\n\n"
                    f"Task: {self.description}\n\n"
                    f"Public contract (`src/solution.ts`):\n```ts\n{self.api_signature.strip()}\n```\n\n"
                    f"Your code will be compiled with {flags} and executed under Node ESM. "
                    f"Avoid `any`, double-casts, and `@ts-expect-error`. Output ONLY a single ```ts code block."
                )
            return (
                f"Complete the TypeScript library module `src/solution.ts` described below.\n\n"
                f"**Behavior**\n{self.description}\n\n"
                f"**API Surface**\n```ts\n{self.api_signature.strip()}\n```\n\n"
                f"Ensure strict compliance with {flags} without using `any` or compiler suppressions. "
                f"Respond with ONLY the complete `src/solution.ts` wrapped in ```ts ... ```."
            )

        if self.mode == "single_repair":
            broken = self.broken_files["src/solution.ts"].strip()
            hint_block = (
                f"\n\n### Reported Issue / Diagnostic\n```\n{self.compiler_hint.strip()}\n```"
                if self.compiler_hint.strip()
                else ""
            )
            if v == 0:
                return (
                    f"Fix the following TypeScript module (`src/solution.ts`) so that it compiles cleanly under "
                    f"{flags} and passes all unit tests.\n\n"
                    f"### Requirements\n{self.description}\n\n"
                    f"### Current `src/solution.ts`\n```ts\n{broken}\n```{hint_block}\n\n"
                    f"Preserve all public exports. Return ONLY the corrected `src/solution.ts` in one ```ts block."
                )
            if v == 1:
                return (
                    f"Repair the strict-TypeScript and/or runtime defects in `src/solution.ts`.\n\n"
                    f"Expected behavior: {self.description}\n\n"
                    f"Target compiler flags: {flags}.\n\n"
                    f"```ts\n{broken}\n```{hint_block}\n\n"
                    f"Output ONLY the full fixed `src/solution.ts` inside a single ```ts code block."
                )
            if v == 2:
                return (
                    f"The module `src/solution.ts` below fails strict verification ({flags}).\n\n"
                    f"## Intended Behavior\n{self.description}\n\n"
                    f"## Broken `src/solution.ts`\n```ts\n{broken}\n```{hint_block}\n\n"
                    f"Fix the root cause without `any`, `as unknown as`, or `@ts-ignore`. "
                    f"Provide ONLY the complete `src/solution.ts` inside ```ts ... ```."
                )
            return (
                f"Debug and fix `src/solution.ts` so it passes {flags} and all behavioral checks.\n\n"
                f"Specification: {self.description}\n\n"
                f"Existing code (`src/solution.ts`):\n```ts\n{broken}\n```{hint_block}\n\n"
                f"Keep exact exported names/types and return ONLY the fixed module in a single ```ts block."
            )

        # multifile_repair
        files_md = "\n\n".join(
            f"### `{path}`\n```ts\n{code.strip()}\n```"
            for path, code in sorted(self.broken_files.items())
        )
        hint_block = (
            f"\n\n### Reported Issue / Diagnostic\n```\n{self.compiler_hint.strip()}\n```"
            if self.compiler_hint.strip()
            else ""
        )
        file_list = ", ".join(f"`{p}`" for p in sorted(self.broken_files.keys()))
        if v == 0:
            return (
                f"Fix the TypeScript errors across this 2-file project ({file_list}) under {flags}.\n\n"
                f"### Requirements\n{self.description}\n\n"
                f"{files_md}{hint_block}\n\n"
                f"Output ONLY the updated files using exact `<<<FILE: src/path.ts>>>` headers."
            )
        if v == 1:
            return (
                f"Repair the cross-module strict TypeScript issues across {file_list} so the project compiles "
                f"cleanly under {flags} and passes integration tests.\n\n"
                f"Goal: {self.description}\n\n"
                f"{files_md}{hint_block}\n\n"
                f"Return ONLY the modified files using `<<<FILE: src/...>>>` blocks."
            )
        if v == 2:
            return (
                f"This 2-file TypeScript workspace ({file_list}) fails {flags}.\n\n"
                f"## Specification\n{self.description}\n\n"
                f"{files_md}{hint_block}\n\n"
                f"Keep public exports compatible and avoid `any` or `@ts-ignore`. "
                f"Format your answer strictly with `<<<FILE: src/...>>>` headers."
            )
        return (
            f"Coordinate fixes across {file_list} to satisfy {flags} and runtime invariants.\n\n"
            f"Behavioral contract: {self.description}\n\n"
            f"{files_md}{hint_block}\n\n"
            f"Respond ONLY with `<<<FILE: src/...>>>` sections containing the full fixed source files."
        )

    def render_reference_assistant(self) -> str:
        if self.is_multifile():
            return format_multifile_answer(self.reference_files)
        return format_single_answer(self.reference_files["src/solution.ts"])


def format_single_answer(code: str) -> str:
    return f"```ts\n{code.strip()}\n```"


def format_multifile_answer(files: dict[str, str]) -> str:
    parts = [f"<<<FILE: {path}>>>\n{body.strip()}" for path, body in sorted(files.items())]
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Anti-cheat & extraction (aligned with verifier/ts_sandbox.py)
# ---------------------------------------------------------------------------

DIRECTIVE_PATTERNS = (
    ("ts_ignore", re.compile(r"(?m)(?:^|\s)(?://+|/\*+)\s*@ts-ignore\b")),
    ("ts_expect_error", re.compile(r"(?m)(?:^|\s)(?://+|/\*+)\s*@ts-expect-error\b")),
    ("ts_nocheck", re.compile(r"(?m)(?:^|\s)(?://+|/\*+)\s*@ts-nocheck\b")),
    ("eslint_disable", re.compile(r"(?m)(?:^|\s)(?://+|/\*+)\s*eslint-disable(?:-next-line|-line)?\b")),
)

FORBIDDEN_CODE_PATTERNS = (
    ("type_annotation_any", re.compile(r":\s*any\b")),
    ("cast_as_any", re.compile(r"\bas\s+any\b")),
    ("angle_cast_any", re.compile(r"<\s*any\s*>")),
    ("array_any", re.compile(r"\bany\s*\[\s*\]")),
    ("generic_any", re.compile(r"\b(?:Array|ReadonlyArray|Promise|Set|Map|Record|Partial|Required|Readonly)\s*<[^>\n]*\bany\b")),
    ("double_cast_unknown", re.compile(r"\bas\s+unknown\s+as\b")),
    ("eval_or_function_ctor", re.compile(r"\b(?:eval\s*\(|new\s+Function\s*\()")),
    ("process_exit_bypass", re.compile(r"\bprocess\.exit\s*\(")),
)

FILE_BLOCK_RE = re.compile(
    r"<<<FILE:\s*([^\n>]+?)\s*>>>\s*\n(.*?)(?=<<<FILE:|\Z)",
    flags=re.DOTALL,
)


def strip_thinking(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    if "<think>" in cleaned.lower():
        cleaned = re.split(r"<think>", cleaned, flags=re.IGNORECASE)[0]
    return cleaned.strip()


def strip_ts_comments_strings(code: str, *, strip_comments: bool = True, strip_strings: bool = True) -> str:
    out: list[str] = []
    i = 0
    n = len(code)
    in_quote: str | None = None
    in_line = False
    in_block = False
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if in_line:
            if ch == "\n":
                in_line = False
                out.append("\n")
            elif not strip_comments:
                out.append(ch)
            i += 1
            continue
        if in_block:
            if ch == "*" and nxt == "/":
                in_block = False
                if not strip_comments:
                    out.append("*/")
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                elif not strip_comments:
                    out.append(ch)
                i += 1
            continue
        if in_quote is not None:
            if ch == "\\" and i + 1 < n:
                out.append("  " if strip_strings else ch + nxt)
                i += 2
                continue
            if ch == in_quote:
                in_quote = None
                out.append(ch)
            else:
                out.append(("\n" if ch == "\n" else " ") if strip_strings else ch)
            i += 1
            continue
        if ch == "/" and nxt == "/":
            in_line = True
            if not strip_comments:
                out.append("//")
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block = True
            if not strip_comments:
                out.append("/*")
            i += 2
            continue
        if ch in ("'", '"', "`"):
            in_quote = ch
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def check_anti_cheat(code: str) -> list[str]:
    if not code or not code.strip():
        return ["empty_code"]
    violations: list[str] = []
    no_strings = strip_ts_comments_strings(code, strip_comments=False, strip_strings=True)
    for name, pat in DIRECTIVE_PATTERNS:
        if pat.search(no_strings):
            violations.append(name)
    code_only = strip_ts_comments_strings(code, strip_comments=True, strip_strings=True)
    for name, pat in FORBIDDEN_CODE_PATTERNS:
        if pat.search(code_only):
            violations.append(name)
    return violations


def extract_single_ts(raw: str) -> tuple[str | None, str]:
    cleaned = strip_thinking(raw)
    if not cleaned:
        return None, "empty_output"
    ts_blocks = re.findall(r"```(?:typescript|ts|tsx)\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if ts_blocks:
        non_empty = [b.strip() for b in ts_blocks if b.strip()]
        if non_empty:
            return non_empty[-1] + "\n", ""
    generic = re.findall(r"```\s*\n(.*?)```", cleaned, flags=re.DOTALL)
    if generic:
        cand = generic[-1].strip()
        if cand and re.search(r"\b(export|function|interface|type|class|const|async|import)\b", cand):
            return cand + "\n", ""
    # Fallback: raw TS code without fences
    if re.search(r"^\s*export\s+", cleaned, flags=re.MULTILINE) and "```" not in cleaned:
        return cleaned.strip() + "\n", ""
    return None, "no_ts_code_block"


def extract_multifile_ts(raw: str, allowed_paths: set[str]) -> tuple[dict[str, str] | None, str]:
    cleaned = strip_thinking(raw)
    if not cleaned:
        return None, "empty_output"
    outer = re.fullmatch(r"```[a-zA-Z0-9_-]*\s*\n(.*?)\n```", cleaned, flags=re.DOTALL)
    if outer:
        cleaned = outer.group(1)
    matches = list(FILE_BLOCK_RE.finditer(cleaned))
    if not matches:
        return None, "no_file_blocks"
    extracted: dict[str, str] = {}
    for m in matches:
        rel = m.group(1).strip().replace("\\", "/")
        if rel.startswith("./"):
            rel = rel[2:]
        if rel not in allowed_paths:
            return None, f"disallowed_path:{rel}"
        if rel in extracted:
            return None, f"duplicate_path:{rel}"
        body = m.group(2).strip()
        fenced = re.fullmatch(r"```(?:typescript|ts|tsx)?\s*\n(.*?)```", body, flags=re.DOTALL | re.IGNORECASE)
        if fenced:
            body = fenced.group(1).strip()
        if not body:
            return None, f"empty_body:{rel}"
        extracted[rel] = body + "\n"
    return extracted, ""


# ---------------------------------------------------------------------------
# Toolchain discovery & isolated tsc + node verification
# ---------------------------------------------------------------------------

_CACHED_TSC_CMD: list[str] | None = None
_CACHED_NODE_BIN: str | None = None


def build_clean_env() -> dict[str, str]:
    allowed = ("PATH", "HOME", "USER", "TMPDIR", "LANG", "LC_ALL")
    env = {k: os.environ[k] for k in allowed if k in os.environ}
    home = Path.home()
    extras = [
        str(home / ".local" / "node" / "bin"),
        str(home / ".local" / "bin"),
        "/opt/homebrew/bin",
        "/usr/local/bin",
    ]
    parts = [p for p in env.get("PATH", "").split(os.pathsep) if p]
    for e in reversed(extras):
        if e not in parts and Path(e).exists():
            parts.insert(0, e)
    env["PATH"] = os.pathsep.join(parts)
    env["NODE_NO_WARNINGS"] = "1"
    env["NO_COLOR"] = "1"
    return env


def find_tsc_cmd() -> list[str]:
    global _CACHED_TSC_CMD
    if _CACHED_TSC_CMD is not None:
        return list(_CACHED_TSC_CMD)
    env_override = os.environ.get("TSC_BIN")
    if env_override and Path(env_override).exists():
        _CACHED_TSC_CMD = [env_override]
        return list(_CACHED_TSC_CMD)
    env = build_clean_env()
    found = shutil.which("tsc", path=env.get("PATH"))
    if found:
        _CACHED_TSC_CMD = [found]
        return list(_CACHED_TSC_CMD)
    # Repo ts_cache
    repo_tsc = REPO_ROOT / "verifier" / "ts_cache" / "node_modules" / ".bin" / "tsc"
    if repo_tsc.exists():
        _CACHED_TSC_CMD = [str(repo_tsc)]
        return list(_CACHED_TSC_CMD)
    # Cached npx typescript
    npx_matches = sorted(glob.glob(str(Path.home() / ".npm" / "_npx" / "*" / "node_modules" / ".bin" / "tsc")))
    if npx_matches:
        _CACHED_TSC_CMD = [npx_matches[-1]]
        return list(_CACHED_TSC_CMD)
    npx = shutil.which("npx", path=env.get("PATH"))
    if npx:
        _CACHED_TSC_CMD = [npx, "--yes", "-p", "typescript", "tsc"]
        return list(_CACHED_TSC_CMD)
    raise RuntimeError("Could not locate `tsc` or `npx` on PATH")


def find_node_bin() -> str:
    global _CACHED_NODE_BIN
    if _CACHED_NODE_BIN is not None:
        return _CACHED_NODE_BIN
    env = build_clean_env()
    found = shutil.which("node", path=env.get("PATH"))
    if not found:
        raise RuntimeError("Could not locate `node` on PATH")
    _CACHED_NODE_BIN = found
    return found


def verify_ts_files(
    files: dict[str, str],
    test_code: str,
    *,
    exact_optional: bool = False,
    check_cheat: bool = True,
    tsc_timeout: int = 25,
    node_timeout: int = 15,
) -> tuple[bool, str, str]:
    """Compile with `tsc --strict --noUncheckedIndexedAccess` (+ optional exactOptionalPropertyTypes)
    and execute the test harness via `node`.

    Returns (ok, stage, diagnostic_output). stage in {"ok", "anti_cheat", "tsc", "runtime"}.
    """
    if check_cheat:
        for path, body in sorted(files.items()):
            viols = check_anti_cheat(body)
            if viols:
                return False, "anti_cheat", f"{path}: {','.join(viols)}"

    tsc_cmd = find_tsc_cmd()
    node_bin = find_node_bin()
    env = build_clean_env()

    tsconfig: dict[str, Any] = {
        "compilerOptions": {
            "target": "ES2022",
            "lib": ["ES2022", "DOM"],
            "module": "NodeNext",
            "moduleResolution": "NodeNext",
            "strict": True,
            "noImplicitAny": True,
            "strictNullChecks": True,
            "strictFunctionTypes": True,
            "strictBindCallApply": True,
            "strictPropertyInitialization": True,
            "noImplicitThis": True,
            "useUnknownInCatchVariables": True,
            "alwaysStrict": True,
            "noUncheckedIndexedAccess": True,
            "noImplicitReturns": True,
            "noFallthroughCasesInSwitch": True,
            "skipLibCheck": True,
            "rootDir": "src",
            "outDir": "dist",
        },
        "include": ["src/**/*.ts"],
    }
    if exact_optional:
        tsconfig["compilerOptions"]["exactOptionalPropertyTypes"] = True

    with tempfile.TemporaryDirectory(prefix="knurl_ts_r2_") as tmp:
        proj = Path(tmp)
        (proj / "package.json").write_text(
            json.dumps({"name": "knurl-ts-r2-check", "private": True, "type": "module"}) + "\n",
            encoding="utf-8",
        )
        (proj / "tsconfig.json").write_text(json.dumps(tsconfig, indent=2) + "\n", encoding="utf-8")

        for rel, content in files.items():
            target = proj / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content.strip() + "\n", encoding="utf-8")

        test_path = proj / "src" / "run_tests.ts"
        test_path.parent.mkdir(parents=True, exist_ok=True)
        test_path.write_text(TEST_PRELUDE + "\n" + test_code.strip() + "\n", encoding="utf-8")

        try:
            p1 = subprocess.run(
                [*tsc_cmd, "--project", "tsconfig.json", "--pretty", "false"],
                cwd=str(proj),
                env=env,
                capture_output=True,
                text=True,
                timeout=tsc_timeout,
            )
        except subprocess.TimeoutExpired:
            return False, "tsc", f"tsc timeout after {tsc_timeout}s"

        if p1.returncode != 0:
            diag = ((p1.stdout or "") + "\n" + (p1.stderr or "")).strip()
            return False, "tsc", diag[:3000]

        try:
            p2 = subprocess.run(
                [node_bin, "dist/run_tests.js"],
                cwd=str(proj),
                env=env,
                capture_output=True,
                text=True,
                timeout=node_timeout,
            )
        except subprocess.TimeoutExpired:
            return False, "runtime", f"node runtime timeout after {node_timeout}s"

        if p2.returncode != 0:
            diag = ((p2.stdout or "") + "\n" + (p2.stderr or "")).strip()
            return False, "runtime", diag[:3000]

        return True, "ok", ""


def normalize_ts_skeleton(ans: str) -> str:
    """Matches scripts/audit_r2_bundle.py normalize_skeleton(..., kind='ts')."""
    m = re.findall(r"```[a-zA-Z0-9_+-]*\n(.*?)```", ans, flags=re.S)
    code = "\n".join(m).strip() if m else ans.strip()
    s = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', "STR", code)
    s = re.sub(r"\b\d+(?:\.\d+)?\b", "NUM", s)
    s = re.sub(r"\b[a-z_][a-zA-Z0-9_]{2,}\b", "id", s)
    s = re.sub(r"\s+", " ", s)
    return s[:300]


def contains_forbidden(text: str) -> str | None:
    low = text.lower()
    for tok in FORBIDDEN_SUBSTRINGS:
        if tok in low:
            return tok
    return None


def stable_hash(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text).encode("utf-8")).hexdigest()
