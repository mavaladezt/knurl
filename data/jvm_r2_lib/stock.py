"""Stock sampling on an isolated worker. Only the final passing answer enters training."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import re
import time
from urllib.request import Request, urlopen

from scripts.audit_r2_bundle import FORBIDDEN_SUBSTRINGS

PER_LANG = 224


def clean(row):
    blob = json.dumps(row, ensure_ascii=False).lower()
    return (not any(token in blob for token in FORBIDDEN_SUBSTRINGS)
            and sum(len(m["content"]) for m in row["messages"]) <= 12288)


def is_stock(name):
    return bool(re.fullmatch(r"qwen3[.]5[-_]9b[-_]q8_0(?:[.]gguf)?", name.split("/")[-1], re.I))


def request(url, body=None):
    data = None if body is None else json.dumps(body).encode()
    for attempt in range(3):
        try:
            req = Request(url, data, {"Content-Type": "application/json"})
            with urlopen(req, timeout=240) as response:
                return json.load(response)
        except OSError:
            if body is not None or attempt == 2:
                raise
            time.sleep(2**attempt)


def passed(result):
    return (result.format_valid and not result.anti_cheat_triggered and result.compile_pass
            and result.tests_pass and result.strict_clean)


def sample(task, model, complete):
    checked = {}
    winner = None
    repaired = False
    for attempt in (1, 2):
        raw = complete(task.messages)
        for turn in range(2):
            if raw not in checked:
                checked[raw] = task.verify(raw)
            result = checked[raw]
            if passed(result):
                answer = f"```{task.lang}\n{result.extracted_code.rstrip()}\n```"
                if clean(task.row("stock", answer)):
                    winner, repaired = answer, bool(turn)
                break
            if attempt != 1 or turn or not result.format_valid or result.anti_cheat_triggered:
                break
            diag = (result.check_stderr if not result.compile_pass else
                    result.test_output if not result.tests_pass else result.strict_stderr)
            feedback = ("Verification failed. Fix the implementation and return the complete file "
                        f"in one {task.lang} code block.\n```\n{diag[:2400]}\n```")
            raw = complete(task.messages + [dict(role="assistant", content=raw),
                                            dict(role="user", content=feedback)])
        if winner:
            break
    return dict(task_id=task.key, digest=task.digest, model=model, answer=winner,
                samples=attempt, repaired=repaired)


def cached(path, tasks, resume=False):
    by_id = {t.key: t for t in tasks}
    records = {}
    if not path.exists():
        return records
    with path.open("rb+" if resume else "rb") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            try:
                record = json.loads(line)
            except (ValueError, UnicodeError):
                if not line.endswith(b"\n") and offset:
                    if resume:
                        stream.truncate(offset)
                    break
                raise
            key = record["task_id"]
            if (key in by_id and record["digest"] == by_id[key].digest
                    and is_stock(record["model"]) and type(record["samples"]) is int
                    and 1 <= record["samples"] <= 8
                    and (record["answer"] is None or
                         isinstance(record["answer"], str) and record["answer"].strip())
                    and (key not in records or record["answer"])):
                records[key] = record
            if resume and not line.endswith(b"\n"):
                stream.write(b"\n")
    return records


def generate(tasks, args):
    path = args.out or args.cache
    done = cached(path, tasks, resume=True)
    # Split the 30-row margin equally so neither language can crowd out the other.
    wins = {lang: 0 for lang in ("java", "kotlin")}
    for t in tasks:
        if t.key in done and done[t.key]["answer"]:
            wins[t.lang] += 1

    inflight = dict.fromkeys(wins, 0)

    def needed(t):
        return not getattr(args, "early_stop", False) or wins[t.lang] + inflight[t.lang] < PER_LANG + 15

    pending = [t for t in tasks if t.key not in done and needed(t)][:args.limit]
    if not pending:
        print("All tasks cached")
        return
    base = args.base_url.rstrip("/")
    models = [m["id"] for m in request(base+"/models")["data"] if is_stock(m["id"])]
    if len(models) != 1:
        raise ValueError("Serve Stock with alias Qwen3.5-9B-Q8_0")
    model = models[0]

    def complete(messages):
        body = dict(model=model, messages=messages, temperature=0.7, top_p=0.95,
                    max_tokens=3072, chat_template_kwargs={"enable_thinking": False})
        return request(base+"/chat/completions", body)["choices"][0]["message"]["content"]

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf8") as output, ThreadPoolExecutor(args.workers) as pool:
        # Schedule in catalog order, bounding in-flight work at the stop.
        jobs = {}
        while True:
            while len(jobs) < args.workers:
                task = next((t for t in pending if needed(t)), None)
                if task is None:
                    break
                pending.remove(task)
                inflight[task.lang] += 1
                jobs[pool.submit(sample, task, model, complete)] = task
            if not jobs:
                break
            for job in wait(jobs, return_when=FIRST_COMPLETED).done:
                task = jobs.pop(job)
                inflight[task.lang] -= 1
                record = job.result()
                print(json.dumps(record), file=output, flush=True)
                wins[task.lang] += bool(record["answer"])
                print(task.key, "passed" if record["answer"] else "failed", wins)
