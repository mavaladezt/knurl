"""Independent External Benchmark Runner: MultiPL-E `humaneval-rs` (156 Rust tasks).

Fetches the official `nuprl/MultiPL-E` (`humaneval-rs`, test split, 156 tasks) from
Hugging Face Datasets Server (cached locally to `data/eval_humaneval_rust.jsonl`),
prompts any OpenAI-compatible local model server to complete each Rust function,
compiles with `rustc --edition 2021`, executes the test `main()`, and reports
`pass@1`, `compile@1`, `median_tok_s`, and `p50_latency_s`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from verifier.rust_sandbox import strip_thinking_blocks

DEFAULT_CACHE = REPO_ROOT / "data" / "eval_humaneval_rust.jsonl"
FENCE_RE = re.compile(r"```(?:rust|rs)?\s*\n(.*?)```", re.DOTALL)


def fetch_humaneval_rs(cache_path: Path = DEFAULT_CACHE) -> list[dict[str, Any]]:
    if cache_path.exists():
        rows = [json.loads(l) for l in cache_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(rows) >= 150:
            return rows

    all_rows: list[dict[str, Any]] = []
    offset = 0
    page = 100
    with httpx.Client(timeout=60.0) as client:
        while True:
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset=nuprl/MultiPL-E&config=humaneval-rs&split=test&offset={offset}&length={page}"
            )
            resp = client.get(url)
            resp.raise_for_status()
            data = resp.json()
            batch = [item["row"] for item in data.get("rows", [])]
            if not batch:
                break
            all_rows.extend(batch)
            offset += len(batch)
            if offset >= int(data.get("num_rows_total", 0)):
                break

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[humaneval-rs] Cached {len(all_rows)} official MultiPL-E Rust tasks -> {cache_path}", flush=True)
    return all_rows


def _assemble_program(prompt: str, raw_reply: str, tests: str) -> str:
    """Combine model reply with MultiPL-E `tests` cleanly whether model outputs full fn or body."""
    cleaned = strip_thinking_blocks(raw_reply).strip()
    m = FENCE_RE.search(cleaned)
    code = m.group(1).strip() if m else cleaned

    # Strip any fn main() if the model added its own example main
    main_idx = code.find("fn main(")
    if main_idx != -1:
        code = code[:main_idx].rstrip()

    # MultiPL-E `tests` starts with `}\n\nfn main() { ... }` (closing the function body).
    # Extract the fn signature name from prompt to detect whether model returned full fn vs body only.
    fn_match = re.search(r"\bfn\s+([a-zA-Z_]\w*)\s*\(", prompt)
    fn_name = fn_match.group(1) if fn_match else ""
    has_full_fn = bool(fn_name and re.search(rf"\bfn\s+{re.escape(fn_name)}\b", code))

    tests_stripped = tests.lstrip()
    if has_full_fn:
        # Drop the leading `}` from MultiPL-E `tests` since full function already closes itself
        if tests_stripped.startswith("}"):
            tests_stripped = tests_stripped[1:].lstrip()
        # Preserve any `use ...;` imports from prompt that model might have omitted
        prompt_uses = [ln for ln in prompt.splitlines() if ln.strip().startswith("use ")]
        prefix_uses = "\n".join(u for u in prompt_uses if u.strip() not in code)
        header = (prefix_uses + "\n") if prefix_uses else ""
        return f"{header}{code}\n\n{tests_stripped}\n"

    # Body-only completion: strip trailing `}` if present because `tests` starts with `}`
    body = code
    if tests_stripped.startswith("}") and body.endswith("}"):
        body = body[:-1].rstrip()
    return f"{prompt}\n{body}\n{tests}\n"


def compile_and_run_rust(source: str, timeout_s: int = 10) -> tuple[bool, bool, str]:
    allowed_keys = ("PATH", "HOME", "USER", "TMPDIR", "CARGO_HOME", "RUSTUP_HOME", "LANG", "LC_ALL")
    env = {k: os.environ[k] for k in allowed_keys if k in os.environ}
    cargo_bin = str(Path.home() / ".cargo" / "bin")
    if cargo_bin not in env.get("PATH", ""):
        env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}" if env.get("PATH") else cargo_bin

    with tempfile.TemporaryDirectory(prefix="knurl_he_rs_") as tmp:
        src_path = Path(tmp) / "main.rs"
        bin_path = Path(tmp) / "main_bin"
        src_path.write_text(source, encoding="utf-8")
        try:
            c = subprocess.run(
                ["rustc", "--edition", "2021", str(src_path), "-o", str(bin_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return False, False, "compile_timeout"
        if c.returncode != 0:
            return False, False, c.stderr.strip()[:600]
        try:
            r = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=timeout_s, env=env)
        except subprocess.TimeoutExpired:
            return True, False, "run_timeout"
        return True, (r.returncode == 0), (r.stderr or r.stdout).strip()[:400]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate local LLM on official MultiPL-E humaneval-rs (156 tasks).")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--endpoint", type=str, default="http://127.0.0.1:18089/v1")
    parser.add_argument("--api-key", type=str, default="local")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "eval" / "results" / "humaneval_rs")
    args = parser.parse_args()

    rows = fetch_humaneval_rs(args.cache)
    if args.limit > 0:
        rows = rows[: args.limit]

    sys_msg = (
        "You are an expert Rust programmer. Complete the given Rust function accurately and idiomatically. "
        "Return ONLY the complete Rust function (including any needed `use` statements) inside a single ```rust code block, without `fn main()` or explanations."
    )
    if args.disable_thinking:
        sys_msg += " /no_think"

    records: list[dict[str, Any]] = []
    tps_list: list[float] = []
    lat_list: list[float] = []

    print(f"[humaneval-rs] Evaluating {args.model} on {len(rows)} official MultiPL-E Rust tasks ...", flush=True)
    url = f"{args.endpoint.rstrip('/')}/chat/completions"
    with httpx.Client(timeout=120.0) as client:
        for idx, row in enumerate(rows, 1):
            t0 = time.perf_counter()
            resp = client.post(
                url,
                headers={"Authorization": f"Bearer {args.api_key}", "Content-Type": "application/json"},
                json={
                    "model": args.model,
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": f"Complete this Rust function:\n```rust\n{row['prompt']}\n```"},
                    ],
                    "temperature": 0.0,
                    "max_tokens": args.max_tokens,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            dt = max(1e-6, time.perf_counter() - t0)
            content = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            ctok = int(usage.get("completion_tokens") or max(1, len(content) // 4))
            timings = data.get("timings", {})
            tps = float(timings.get("predicted_per_second") or (ctok / dt))

            program = _assemble_program(row["prompt"], content, row["tests"])
            compiled, passed, err = compile_and_run_rust(program)
            tps_list.append(tps)
            lat_list.append(dt)
            records.append({
                "name": row["name"],
                "compiled": compiled,
                "passed": passed,
                "latency_s": round(dt, 3),
                "tok_s": round(tps, 2),
                "error": "" if passed else err,
            })
            if idx % 25 == 0 or idx == len(rows):
                cur_pass = sum(r["passed"] for r in records) / len(records) * 100
                print(f"  [{idx:03d}/{len(rows):03d}] running pass@1={cur_pass:5.1f}%  lat={dt:.2f}s  {tps:.1f} tok/s", flush=True)

    n = len(records)
    summary = {
        "model": args.model,
        "benchmark": "nuprl/MultiPL-E humaneval-rs",
        "num_tasks": n,
        "compile@1": round(sum(r["compiled"] for r in records) / n * 100, 2),
        "pass@1": round(sum(r["passed"] for r in records) / n * 100, 2),
        "median_tok_s": round(statistics.median(tps_list), 2),
        "p50_latency_s": round(statistics.median(lat_list), 3),
    }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", args.model).strip("_")
    out_path = args.results_dir / f"{ts}_{slug}.json"
    out_path.write_text(json.dumps({"model": args.model, "summary": summary, "records": records}, indent=2) + "\n", encoding="utf-8")
    print("\n=== MultiPL-E HumanEval-Rust Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
