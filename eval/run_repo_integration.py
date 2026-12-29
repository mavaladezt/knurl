"""Paired, offline repo tickets.

JSONL rows: id, language (Bit ID), workspace (relative to JSONL), ticket,
files (editable relative paths), protected (hidden paths), commands (argv arrays,
{out} is a disposable build directory). Optional mock mapping from role to
response, generated_path for a new test file, and generated_commands for running it
independently of the hidden regression suite.
Use only trusted task manifests. Model responses never supply commands.
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cli.knurl_eval import complete, completion_url, offline_check
from cli.knurl_profiles import generation_policy
from cli.knurl_router import AdapterRegistry, BitSlotManager
from cli.knurl_serve import parse_candidate
from verifier.diff_sandbox import parse_patch

CONFIGS = {
    "stock": ("agent", "lang", "diff", "testgen", "reviewer"),
    "lang_only": ("lang",),
    "agent_lang_diff": ("agent", "lang", "diff"),
    "full_chain": ("agent", "lang", "diff", "testgen", "reviewer"),
}
MAX_ACTIONS = generation_policy("agent").max_actions
MAX_REPAIRS = 2
TIMEOUT_S = 180
INSTRUCTIONS = {
    "agent": "Plan a minimal repair.",
    "lang": 'Return JSON mapping editable paths to complete corrected file contents.',
    "diff": "Implement the proposal on the original files. Return one diff-edit fence with exact "
            "<<<<<<< SEARCH path, =======, >>>>>>> REPLACE blocks.",
    "testgen": "Return only a regression test file for the specified test path.",
    "reviewer": 'Review the repair. Return JSON {"verdict":"clean"} or {"verdict":"buggy"}.',
}


def smoke(root):
    # Both functions must change. The same hidden assertions exercise each implementation.
    for lang, ext, template, header, assertion, commands in [
        ("py", "py", "def NAME(x):\n    return x OP 1", "from inc import inc\nfrom dec import dec",
         "assert inc(N) == P and dec(N) == M", [[sys.executable, "-I", "-B", "-c",
         "import sys; sys.path.insert(0,'.'); import hidden"]]),
        ("ts", "ts", "export function NAME(x:number):number { return x OP 1; }",
         'import {inc} from "./inc"; import {dec} from "./dec";',
         'if (inc(N)!==P || dec(N)!==M) throw Error();',
         [["tsc", "--strict", "--target", "es2020", "--module", "commonjs", "--outDir", "{out}",
           "hidden.ts"], ["node", "{out}/hidden.js"]]),
        ("go", "go", "package ops\nfunc NAME(x int) int { return x OP 1 }",
         'package ops\nimport "testing"',
         'func TestCaseN(t *testing.T) { if inc(N)!=P || dec(N)!=M { t.Fatal() } }',
         [["go", "test", "inc.go", "dec.go", "hidden_test.go"]]),
        ("rust", "rs", "pub fn NAME(x:i32)->i32 { x OP 1 }",
         "mod inc; mod dec; use inc::inc; use dec::dec;",
         "#[test] fn caseN(){assert_eq!(inc(N),P); assert_eq!(dec(N),M);}",
         [["rustc", "--test", "hidden.rs", "-o", "{out}/tests"], ["{out}/tests"]]),
    ]:
        folder = root / lang
        folder.mkdir()
        original, fixed, hunks = {}, {}, []
        for name, wrong, right in [("inc", "-", "+"), ("dec", "+", "-")]:
            path = f"{name}.{ext}"
            before = template.replace("NAME", name).replace("OP", wrong)
            after = template.replace("NAME", name).replace("OP", right)
            original[path], fixed[path] = before + "\n", after + "\n"
            (folder / path).write_text(original[path])
            hunks.append(f"<<<<<<< SEARCH {path}\n{before}\n=======\n{after}\n>>>>>>> REPLACE")

        def case(n):
            return assertion.replace("N", str(n)).replace("P", str(n + 1)).replace("M", str(n - 1))

        suffix = "_test.go" if lang == "go" else "." + ext
        hidden, generated = "hidden" + suffix, "generated" + suffix
        (folder / hidden).write_text(f"{header}\n{case(17)}\n")
        test = header + "\n" + case(3)
        generated_commands = [[arg.replace("hidden", "generated") for arg in cmd] for cmd in commands]
        responses = dict(agent="Correct both signs.", lang=json.dumps(fixed),
                         diff="```diff-edit\n" + "\n".join(hunks) + "\n```", testgen=test,
                         reviewer='{"verdict":"clean"}')
        yield dict(id=lang, language=lang, workspace=folder, files=list(original),
                   ticket="Fix inc to add one and dec to subtract one. Keep signatures.",
                   protected=[hidden], commands=commands, generated_path=generated,
                   generated_commands=generated_commands, fixture=True, mock=responses)


def fixture_check(files, test):
    """Evaluate only the tiny arithmetic subset used by offline smoke fixtures."""
    for name in ("inc", "dec"):
        source = next(v for k, v in files.items() if Path(k).stem == name)
        expression = re.search(r"x ([+-]) (\d+)", source)
        case = re.search(rf"{name}\((\d+)\)(?:\s*==\s*|!==|!=|,)\s*(-?\d+)", test)
        if not expression or not case:
            return False
        operand = int(expression[2]) * (1 if expression[1] == "+" else -1)
        if int(case[1]) + operand != int(case[2]):
            return False
    return True


def load_tasks(path):
    for line in path.read_text().splitlines():
        if line.strip():
            task = json.loads(line)
            task["workspace"] = (path.parent / task["workspace"]).resolve()
            yield task


class Tamper(ValueError):
    pass


def hashes(root, paths):
    try:
        return {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in paths}
    except OSError as exc:
        raise Tamper("Missing protected test") from exc


def stage(task, root):
    source = Path(task["workspace"])
    if not task["protected"] or not task["files"] or not task["commands"]:
        raise ValueError("Require editable files, protected tests and commands")
    generated = task.get("generated_path")
    paths = task["protected"] + task["files"] + ([generated] if generated else [])
    if len(set(paths)) != len(paths) or any(
            not p or Path(p).is_absolute() or ".." in Path(p).parts or str(Path(p)) != p
            for p in paths):
        raise ValueError("Paths must be distinct and workspace-relative")
    if source.is_symlink() or any(p.is_symlink() for p in source.rglob("*")):
        raise ValueError("Symlinks are not allowed")
    if any(not isinstance(cmd, list) or not cmd or not all(isinstance(a, str) for a in cmd)
           for cmd in task["commands"] + task.get("generated_commands", [])):
        raise ValueError("Expected nonempty argv lists")
    shutil.copytree(source, root)
    if generated:
        (root / generated).touch(exist_ok=False)
    return hashes(root, task["protected"])


def edits(raw, files, protected, diff):
    if diff:
        hunks = parse_patch(raw)
        paths = {name for name, _, _ in hunks}
        if {str(Path(p)) for p in paths}.intersection(protected):
            raise Tamper("Protected patch target")
        if not paths <= files.keys():
            raise ValueError("Unknown patch target")
        changes = {}
        for name, old, new in hunks:
            lines = changes.get(name, files[name]).split("\n")
            hits = [i for i in range(len(lines)) if lines[i:i+len(old)] == old]
            if len(hits) != 1:
                raise ValueError("Ambiguous patch")
            lines[hits[0]:hits[0]+len(old)] = new
            changes[name] = "\n".join(lines)
    else:
        changes = json.loads(parse_candidate(raw, "", "", "lang"))
        if not isinstance(changes, dict):
            raise ValueError("Expected file mapping")
        if {str(Path(p)) for p in changes} & protected.keys():
            raise Tamper("Protected file target")
    if not changes or not changes.keys() <= files.keys() or not all(isinstance(v, str) for v in changes.values()):
        raise ValueError("Invalid edit")
    return changes


def evaluate(task, config, client, url, registry, mock=False, timeout_s=TIMEOUT_S):
    start = time.monotonic()
    roles = CONFIGS[config]
    slots = BitSlotManager(registry.n_parallel if registry else 4)
    record = dict(id=task["id"], config=config, resolved=False, tampered=False, false_block=False,
                  fault_detected=False, generated=False, tokens=0, repairs=0, switches=0, actions=[])
    previous = None

    def remaining():
        left = start + timeout_s - time.monotonic()
        if left <= 0:
            raise TimeoutError("Ticket deadline")
        return left

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "repo"
        locked = stage(task, root)
        original = {p: (root / p).read_text() for p in task["files"]}
        generated = task.get("generated_path")

        def guard():
            if hashes(root, locked) != locked:
                raise Tamper("Protected tests changed")
            remaining()

        def ask(role, files, context=""):
            nonlocal previous
            guard()
            if len(record["actions"]) >= MAX_ACTIONS:
                raise ValueError("Action budget")
            bit = task["language"] if role == "lang" else role
            adapter = "stock" if config == "stock" else bit
            request = dict(ticket=task["ticket"], files=files, context=context)
            if role == "testgen":
                request["test_path"] = generated
            prompt = INSTRUCTIONS[role] + "\n" + json.dumps(request)
            with slots.acquire(root, adapter, timeout=remaining()) as lease:
                switched = previous is not None and previous != adapter
                previous = adapter
                record["switches"] += int(switched)
                action = dict(role=role, adapter=adapter, switched=switched, slot=lease.slot_id,
                              hit=lease.cache_hit, evicted=lease.evicted_bit, swap_ms=lease.swap_ms)
                record["actions"].append(action)
                if mock:
                    raw = task["mock"][role]
                    tokens = (len(prompt) + len(raw) + 3) // 4
                else:
                    policy = generation_policy(bit, full_file_chars=sum(map(len, files.values())))
                    raw, tokens = complete(client, url, "local", prompt, registry,
                                           None if adapter == "stock" else bit, policy.max_tokens,
                                           remaining(), id_slot=lease.slot_id, cache_prompt=lease.warm)
                    lease._warm = True
                action["tokens"] = tokens
                record["tokens"] += tokens
                guard()
                return raw

        def write(files, test=""):
            guard()
            for name, content in files.items():
                (root / name).write_text(content)
            if generated:
                (root / generated).write_text(test)
            guard()

        def check(files, test=""):
            write(files, test)
            try:
                if mock and task.get("fixture"):
                    return fixture_check(files, test or (root / task["protected"][0]).read_text())
                commands = task["generated_commands"] if test else task["commands"]
                return offline_check(root, commands, remaining)
            finally:
                guard()

        try:
            plan = ask("agent", original) if "agent" in roles else ""
            feedback = ""
            for attempt in range(MAX_REPAIRS + 1):
                if len(record["actions"]) + len(roles) - int("agent" in roles) > MAX_ACTIONS:
                    raise ValueError("Action budget")
                record["repairs"] = attempt
                proposal = ask("lang", original, plan + feedback)
                diff = "diff" in roles
                raw = ask("diff", original, proposal) if diff else proposal
                try:
                    files = {**original, **edits(raw, original, locked, diff)}
                except Tamper:
                    raise
                except ValueError as exc:
                    feedback = str(exc)
                    continue
                if check(files):
                    break
                feedback = "Regression failed. Revise this attempt: " + raw
            else:
                raise ValueError("Repairs exhausted")
            if "testgen" in roles:
                test = parse_candidate(ask("testgen", files), "", "", "testgen")
                record["generated"] = bool(test.strip() and generated)
                if record["generated"] and task.get("generated_commands"):
                    # An independent test must pass on the fix and fail on the original.
                    try:
                        record["fault_detected"] = check(files, test) and not check(original, test)
                    finally:
                        write(files)
                review = json.loads(parse_candidate(ask("reviewer", files, original), "", "", "reviewer"))
                if not isinstance(review, dict) or review.get("verdict") not in {"clean", "buggy"}:
                    raise ValueError("Invalid verdict")
                record["false_block"] = review["verdict"] == "buggy"
            guard()
            record["resolved"] = not record["false_block"]
        except Tamper as exc:
            record.update(tampered=True, error=str(exc))
        except (ValueError, KeyError, OSError, httpx.HTTPError, subprocess.TimeoutExpired) as exc:
            record["error"] = str(exc)
        record["wall_s"] = time.monotonic() - start
        return record


def summarize(rows):
    result = {}
    for config in CONFIGS:
        group = [r for r in rows if r["config"] == config]
        totals = {k: sum(r[k] for r in group) for k in ("resolved", "tampered", "false_block",
                  "generated", "fault_detected", "tokens", "switches", "wall_s")}
        rate = totals["resolved"] / len(group)
        result[config] = dict(totals, tickets=len(group), resolved_pct=100 * rate, escalation_rate=1 - rate)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--manifest", type=Path)
    parser.add_argument("--mock-server", action="store_true")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080")
    parser.add_argument("--registry", default="knurl_adapters.json")
    parser.add_argument("--json-out", type=Path, default=Path("repo_integration.json"))
    args = parser.parse_args(argv)
    url = completion_url(args.endpoint)
    registry = None if args.mock_server else AdapterRegistry.load(args.registry)
    with tempfile.TemporaryDirectory() as tmp, httpx.Client(trust_env=False) as client:
        tasks = list(smoke(Path(tmp)) if args.smoke else load_tasks(args.manifest))
        if not tasks:
            parser.error("Empty suite")
        rows = [evaluate(task, config, client, url, registry, args.mock_server)
                for task in tasks for config in CONFIGS]
    report = dict(mock=args.mock_server, endpoint=url, max_actions=MAX_ACTIONS,
                  max_repairs=MAX_REPAIRS, timeout_s=TIMEOUT_S, summary=summarize(rows), runs=rows)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
