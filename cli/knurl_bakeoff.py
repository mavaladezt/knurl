"""Five paired local checks. Dry runs simulate compiler results with fixtures."""
import hashlib
import json
import re
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path

import httpx

from cli.knurl_eval import complete, completion_url, offline_check
from cli.knurl_profiles import generation_policy
from cli.knurl_router import AdapterRegistry
from cli.knurl_serve import parse_candidate
from verifier.diff_sandbox import parse_patch

SOURCE = "def inc(x):\n    return x - 1\n\ndef double(x):\n    return x + 2\n"
FIXED = SOURCE.replace("- 1", "+ 1").replace("+ 2", "* 2")
RUST = "fn keep(s: String) -> (String, usize) { (s, s.len()) }"
TS = """type Result<T> = {ok:true,value:T}|{ok:false,error:string};
function unwrap<T>(r:Result<T>, fallback:T):T { return r.value; }"""
PROMPTS = {
    "rust": "Fix ownership. Return only the function preserving signature and semantics.\n" + RUST,
    "ts": "Fix strict typing. Use fallback on error. Return both declarations only.\n" + TS,
    "sql": "SQLite customers(id), orders(customer_id,amount). Select each customer id and total "
           "amount, including zero for no orders, sorted by id. Return only a SELECT.",
    "diff": "Fix inc (+1) and double (*2) in ops.py. Return one diff-edit fence with two exact "
            "<<<<<<< SEARCH ops.py, =======, >>>>>>> REPLACE blocks.\n" + SOURCE,
    "reviewer": 'Review two independent Python changes implementing even(x). A returns x % 2 == 0. '
                'B returns x % 2 == 1. Return JSON mapping A and B to "clean" or "buggy".',
}
REFERENCE = {
    "rust": RUST.replace("(s, s.len())", "let n = s.len(); (s, n)"),
    "ts": TS.replace("return r.value", "return r.ok ? r.value : fallback"),
    "sql": "SELECT c.id,coalesce(sum(amount),0) FROM customers c LEFT JOIN orders o "
           "ON c.id=o.customer_id GROUP BY c.id ORDER BY c.id",
    "diff": """```diff-edit
<<<<<<< SEARCH ops.py
    return x - 1
=======
    return x + 1
>>>>>>> REPLACE
<<<<<<< SEARCH ops.py
    return x + 2
=======
    return x * 2
>>>>>>> REPLACE
```""",
    "reviewer": '{"A":"clean","B":"buggy"}',
}


def check_sql(query):
    if not re.match(r"select\b", query.strip(), re.I):
        return False
    db = sqlite3.connect(":memory:")
    try:
        db.executescript("CREATE TABLE customers(id); CREATE TABLE orders(customer_id,amount);"
                         "INSERT INTO customers VALUES(3),(1),(2); INSERT INTO orders VALUES(1,5),(1,7),(3,4);")
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 65536)
        db.set_progress_handler(lambda: 1, 100000)

        def authorize(op, *_):
            allowed = (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION)
            return sqlite3.SQLITE_OK if op in allowed else sqlite3.SQLITE_DENY

        db.set_authorizer(authorize)
        if db.execute(query).fetchmany(4) != [(1, 12), (2, 0), (3, 4)]:
            return False
        db.set_authorizer(None)
        db.execute("INSERT INTO orders VALUES(2,9)")
        db.set_authorizer(authorize)
        return db.execute(query).fetchmany(4) == [(1, 12), (2, 9), (3, 4)]
    finally:
        db.close()


def verify(bit, raw):
    try:
        return _verify(bit, raw)
    except (ValueError, sqlite3.Error):
        return False


def _verify(bit, raw):
    if bit == "diff":
        if len(parse_patch(raw)) != 2 or parse_candidate(raw, "ops.py", SOURCE, bit) != FIXED:
            return False
        scope = {}
        exec(FIXED, scope)
        return scope["inc"](4) == 5 and scope["double"](-3) == -6
    answer = parse_candidate(raw, "", "", bit).strip()
    if bit == "reviewer":
        return json.loads(answer) == {"A": "clean", "B": "buggy"}
    if bit == "sql":
        return check_sql(answer)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        if bit == "rust":
            (root / "main.rs").write_text(answer + '\nfn main(){assert_eq!(keep("abc".into()),("abc".into(),3));}')
            cmds = [["rustc", "main.rs", "-o", "{out}/check"], ["{out}/check"]]
        else:
            if re.search(r"@ts-|\bany\b", answer):
                return False
            (root / "main.ts").write_text(answer + """
const a:number = unwrap<number>({ok:true,value:4}, 2);
const b:string = unwrap<string>({ok:false,error:"x"}, "y");
if(a!==4 || b!=="y") throw Error();""")
            cmds = [["tsc", "--strict", "--outDir", "{out}", "main.ts"], ["node", "{out}/main.js"]]
        return offline_check(root, cmds, lambda: 30)


def run(args, transport=None):
    url = completion_url(args.endpoint or args.base_url)
    registry = None if args.dry_run else AdapterRegistry.load(args.registry)
    model = args.model or "local"
    # Qwen wire measurements from tests/test_mcp_token_budget.py (largest receipt).
    report = dict(endpoint=url, model=model, seed=42, dry_run=args.dry_run, schema_tokens=143,
                  receipt_tokens=108, estimate="ceil(answer chars / 4) on pass less schema and receipt per task",
                  adapters=registry.ids if registry else {}, temperature=0,
                  weights={a.pack_name: a.sha256 for a in registry.adapters} if registry else {}, tasks=[])
    if args.dry_run:
        print("DRY RUN · fixture responses and simulated compiler checks")
    print("Bit        Stock Base       Knurl Bit        Net frontier tokens (est.)")
    with httpx.Client(transport=transport, trust_env=False) as client:
        for bit, prompt in PROMPTS.items():
            limit = generation_policy(bit).max_tokens
            row = dict(bit=bit, max_tokens=limit, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
            cells = []
            for arm in ("stock", "knurl"):
                start = time.monotonic()
                result = dict(passed=False, tokens=0)
                raw = ""
                try:
                    if args.dry_run:
                        raw = REFERENCE[bit]
                    else:
                        raw, result["tokens"] = complete(client, url, model, prompt,
                                                         registry if arm == "knurl" else None, bit, limit, 180)
                    if args.dry_run and bit in {"rust", "ts"}:
                        result.update(passed=True, simulated=True)
                    else:
                        result["passed"] = verify(bit, raw)
                except (ValueError, OSError, httpx.HTTPError, KeyError, IndexError,
                        subprocess.TimeoutExpired) as exc:
                    result["error"] = str(exc)
                result["response_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
                result["latency_ms"] = round((time.monotonic() - start) * 1000)
                row[arm] = result
                label = "PASS" if result["passed"] else "FAIL"
                if "error" in result:
                    label = "ERROR"
                cells.append(f"{label} {result['latency_ms']}ms")
            saved = (len(raw) + 3) // 4 if row["knurl"]["passed"] else 0
            row["net_frontier_tokens"] = saved - report["schema_tokens"] - report["receipt_tokens"]
            report["tasks"].append(row)
            print(f"{bit:<10} {cells[0]:<16} {cells[1]:<16} {row['net_frontier_tokens']:+d}")
    report["net_frontier_tokens"] = sum(row["net_frontier_tokens"] for row in report["tasks"])
    print(f"Estimated total · {report['net_frontier_tokens']:+d} tokens")
    path = args.json_out or args.out or Path("knurl_bakeoff.json")
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Receipt · {path}")
    return int(any("error" in row[arm] for row in report["tasks"] for arm in ("stock", "knurl")))
