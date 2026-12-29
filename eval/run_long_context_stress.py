"""Measure repair degradation as read-only repository context grows."""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "eval/results/long_context"


def prepare(row, lang):
    """Use exactly the repair prompt and sandbox for this task's schema."""
    multi = "broken_files" in row
    if lang == "rust" and multi:
        from eval.run_multifile_eval import build_multifile_messages as prompt
        from verifier.multifile_sandbox import MultiFileRustTask as Task, verify_multifile_candidate as verify
    elif lang == "rust":
        from eval.run_baseline import build_messages, load_models_config
        from verifier.rust_sandbox import RustTask as Task, verify_candidate as verify

        def prompt(task):
            return build_messages(task, load_models_config()["prompts"]["rust_repair"])
    elif lang == "go" and multi:
        from eval.run_go_multifile_eval import build_go_mf_messages as prompt
        from verifier.go_multifile_sandbox import GoMultiFileTask as Task, verify_go_multifile_candidate as verify
    elif lang == "go":
        from eval.run_go_eval import build_go_initial_messages as prompt
        from verifier.go_sandbox import GoTask as Task, verify_go_candidate as verify
    elif lang == "ts" and multi:
        from eval.run_ts_multifile_eval import build_ts_mf_messages as prompt
        from verifier.ts_multifile_sandbox import TsMultiFileTask as Task, verify_ts_multifile_candidate as verify
    else:
        from eval.run_ts_eval import build_ts_initial_messages as prompt
        from verifier.ts_sandbox import TsTask as Task, verify_ts_candidate as verify

    task = Task.from_dict(row)
    return task, prompt(task), verify


def sibling(lang, index):
    """Synthetic service routing code, independent of all benchmark and training data."""
    domains = ("billing", "catalog", "warehouse", "delivery", "support", "audit", "search", "metrics")
    name = f"{domains[index % len(domains)]}_{index // len(domains) + 1}"
    routes = [(f"/{name}/{action}", 100 + (index * 31 + i * 73) % 900)
              for i, action in enumerate(("list", "create", "export", "archive", "sync", "status", "history"))]
    if lang == "rust":
        entries = "".join(f'    ("{path}", {ms}),\n' for path, ms in routes)
        code = f"""const ROUTES: &[(&str, u64)] = &[
{entries}];

pub fn deadline(path: &str) -> Option<std::time::Duration> {{
    ROUTES.iter().find(|(key, _)| *key == path)
        .map(|(_, ms)| std::time::Duration::from_millis(*ms))
}}"""
        ext = "rs"
    elif lang == "go":
        entries = "".join(f'    "{path}": {ms} * time.Millisecond,\n' for path, ms in routes)
        code = f"""package routes

import "time"

var deadlines = map[string]time.Duration{{
{entries}}}

func Deadline(path string) (time.Duration, bool) {{
    delay, ok := deadlines[path]
    return delay, ok
}}"""
        ext = "go"
    else:
        entries = "".join(f'  ["{path}", {ms}],\n' for path, ms in routes)
        code = f"""const deadlines = new Map<string, number>([
{entries}]);

export function deadlineMs(path: string): number | undefined {{
  return deadlines.get(path);
}}"""
        ext = "ts"
    return f"### `services/{name}/routes.{ext}` (read-only)\n```{lang}\n{code}\n```\n\n"


def token_counter(base_url):
    """Prefer llama.cpp tokenization. Other servers may only report usage after inference."""
    import httpx

    url = base_url.rstrip("/").removesuffix("/v1") + "/tokenize"

    def count(text):
        response = httpx.post(url, json={"content": text}, timeout=10)
        response.raise_for_status()
        return len(response.json()["tokens"])

    try:
        if count("hello"):
            return count, "server tokenizer"
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        pass
    return lambda text: round(len(text) / 3.5), "estimated (3.5 chars/token)"


def pad(messages, lang, target, count):
    header = "## Read-only sibling modules (do not edit or return)\n"
    footer = "\n## Target repair task\n"
    base = messages[0]["content"] + header + footer + messages[1]["content"]
    budget = target - count(base) - 16  # Approximate chat template overhead.
    blocks = []
    size = 0
    while True:
        block = sibling(lang, len(blocks))
        tokens = count(block)
        if tokens <= 0:
            raise ValueError("Invalid tokenizer response")
        if size + tokens > budget:
            break
        blocks.append(block)
        size += tokens
    if not blocks:
        raise ValueError(f"Target {target} too small for task plus one sibling")
    user = header + "".join(blocks) + footer + messages[1]["content"]
    return [messages[0], dict(messages[1], content=user)], target - budget + size


def summarize(target, records):
    valid = [r for r in records if "error" not in r]

    def median(key):
        values = [r[key] for r in valid if r.get(key)]
        return round(statistics.median(values), 2) if values else None

    def percent(key):
        return round(100 * sum(r[key] for r in valid) / len(valid), 2) if valid else None

    return dict(target_tokens=target, n=len(records), errors=len(records) - len(valid),
                median_prompt_tokens=median("prompt_tokens"), format_valid=percent("format_valid"),
                median_tok_s=median("tok_s"), p50_latency_s=median("latency_s"),
                **{"pass@1": percent("passed")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/eval_rust_multifile_v1.jsonl")
    parser.add_argument("--lang", choices=("rust", "ts", "go"), help="Override dataset language detection")
    parser.add_argument("--base-url", default="http://127.0.0.1:18088/v1")
    parser.add_argument("--api-key-env", help="Environment variable containing the server API key")
    parser.add_argument("--model", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--target-tokens", default="8000,16000,24000")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=2048, help="Additional completion budget")
    args = parser.parse_args()
    api_key = os.environ[args.api_key_env] if args.api_key_env else "local"
    try:
        targets = [int(t) for t in args.target_tokens.split(",")]
    except ValueError:
        parser.error("Expected comma-separated integer token targets")
    if min(*targets, args.limit, args.max_tokens) <= 0:
        parser.error("Targets, limit and completion budget must be positive")
    rows = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()][:args.limit]
    if not rows:
        parser.error("Empty dataset")
    row = rows[0]
    hint = f"{args.dataset.stem}_{row.get('source', '')}_{row.get('task_id', '')}".lower()
    match = re.search(r"(?:^|_)(go|ts|rust)(?:_|$)", hint)
    lang = args.lang or ("rust" if "cargo_toml" in row else match and match[1])
    if not lang:
        parser.error("Cannot infer language, specify --lang")
    from eval.run_multifile_eval import call_server

    tasks = [prepare(row, lang) for row in rows]
    count, method = token_counter(args.base_url)
    count = lru_cache(maxsize=1024)(count)
    report = dict(model=args.model, tag=args.tag, dataset=str(args.dataset), language=lang,
                  token_counting=method, max_tokens=args.max_tokens, summary=[], records=[])
    print(f"Prompt sizing via {method}. Rates exclude errors. Actual tokens from server usage.")
    print(" Target   Actual  Pass@1%  Format%    tok/s    p50(s)  Errors")
    for target in targets:
        records = []
        for task, messages, verify in tasks:
            record = dict(task_id=task.task_id, target_tokens=target)
            records.append(record)
            try:
                padded, record["estimated_prompt_tokens"] = pad(messages, lang, target, count)
                result = call_server(padded, args.base_url, args.model, api_key,
                                     0.0, args.max_tokens, 300)
                content = result.pop("content")
                record.update(result)
                verdict = verify(task, content)
                record.update(passed=verdict.tests_pass and not verdict.anti_cheat_triggered,
                              format_valid=verdict.format_valid)
            except Exception as exc:
                record["error"] = str(exc)
                print(f"{target} {task.task_id}: {exc}", file=sys.stderr)
        summary = summarize(target, records)
        report["summary"].append(summary)
        report["records"].extend(records)
        print(" ".join(f"{v if v is not None else '-':>8}" for v in (
            target, summary["median_prompt_tokens"], summary["pass@1"], summary["format_valid"],
            summary["median_tok_s"], summary["p50_latency_s"], summary["errors"])), flush=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", args.tag)
    path = RESULTS / f"{stamp}_{slug}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {path}")
    if all("error" in r for r in report["records"]):
        raise SystemExit("No successful evaluations")


if __name__ == "__main__":
    main()
