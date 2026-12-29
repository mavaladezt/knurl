"""Generate compact, sandbox-verified agent conversations without writing eval data."""
from __future__ import annotations

import ast
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))

from data.generate_agent_v1 import EVAL, HELD_REPORTS, REPORTS, TRAIN, project as v1_project, tool
from training.build_agent_v1_bundle import fingerprints, read_rows
from verifier.agent_sandbox import AgentTask, SAFE, run_agent

SPECS = TRAIN.splitlines() + """windmill speed hours|estimate output as hours times speed squared|hours * speed ** 2
reservoir inflow days|cap accumulated water at 900|min(900, inflow * days)
cycling meters seconds|return whole kilometers per hour|meters * 18 // (5 * seconds)
embroidery stitches rows|allow three extra stitches per row|(stitches + 3) * rows
sawmill length boards|return whole length per board after trimming both ends by two|max(0, length - 4) // boards
arcade tokens plays|each play uses three tokens, report unpaid tokens|max(0, plays * 3 - tokens)
camping tents nights|charge 15 per tent per night plus a flat 20|15 * tents * nights + 20
library late books|charge two per late day per book capped at 30 per book|min(30, late * 2) * books
brewing liters bottles|return leftover milliliters after filling bottles of 330 ml each, floored at zero|max(0, liters * 1000 - bottles * 330)
masonry bricks width|count full wall courses after reserving six bricks for the base|max(0, bricks - 6) // width
rowing strokes seconds|compute whole strokes per minute|60 * strokes // seconds
textiles rolls meters|each roll provides 50 meters, return signed surplus|50 * rolls - meters
workshop parts machines|allow four minutes per parallel batch of at most one part per machine|4 * ((parts + machines - 1) // machines)
pottery clay pots|allow two clay units per pot and return number of possible pots up to demand|min(pots, clay // 2)
mining ore grade|return whole recovered units given ore quantity and grade in parts per thousand|ore * grade // 1000
snowfall inches days|estimate depth after melting two inches daily, floored at zero|max(0, inches - days * 2)
beehive frames bees|return bees left after distributing equally among frames|bees % frames
kiln degrees target|return heating minutes at five degrees per minute rounded up, zero if hot enough|max(0, target - degrees + 4) // 5
concert tickets refunds|each ticket earns 25 and each refund costs 27|tickets * 25 - refunds * 27
cable span poles|allow one unit of slack per pole plus ten percent of span rounded up in addition to span|span + poles + (span + 9) // 10
windchill degrees gust|reduce degrees by one per full four gust units|degrees - gust // 4
packaging items capacity|count sealed full boxes and charge two per full box|2 * (items // capacity)
kitchen diners portions|return full portions per diner capped at three|min(3, portions // diners)
refinery crude waste|return half usable crude rounded down, floored at zero|max(0, crude - waste) // 2
election ballots invalid|count valid ballots in excess of 100, floored at zero|max(0, ballots - invalid - 100)
skiing runs minutes|charge the cheaper of 8 per run or 2 per minute|min(8 * runs, 2 * minutes)
ferry cars bikes|allow four spaces per car and one per bike|4 * cars + bikes
recycling cans jars|pay five per can and ten per jar up to 1200 total|min(1200, 5 * cans + 10 * jars)
weaving bands strands|count crossings of horizontal bands with vertical strands|bands * strands
irrigation acres rain|supply the shortfall below 30 rain units per acre|acres * max(0, 30 - rain)
climbing height rests|allow one minute per started three height units plus five per rest|(height + 2) // 3 + 5 * rests
music bars beats|count complete groups of eight beats given beats per bar|bars * beats // 8
pension salary years|award two percent of salary per year up to 35 years rounded down|salary * min(years, 35) // 50
grocer crates loose|return full dozens given 18 items per crate|(18 * crates + loose) // 12
toll axles trips|charge each trip 4 plus 3 per axle over two|trips * (4 + 3 * max(0, axles - 2))
scouting badges camps|award one rank per five badges plus one per three camps|badges // 5 + camps // 3
archery hits misses|award ten per hit minus two per miss, minimum zero|max(0, hits * 10 - misses * 2)
painting area coats|estimate cans covering 12 area units each with leftovers shared between coats|(area * coats + 11) // 12
bouldering attempts tops|award 100 per top minus one per unsuccessful attempt, assuming at least as many attempts as tops or zero failures|100 * tops - max(0, attempts - tops)
waterfall height flow|estimate power as nine times height times flow|9 * height * flow
salon cuts washes|charge 18 per cut and 6 per wash with a 3 discount per paired service|18 * cuts + 6 * washes - 3 * min(cuts, washes)
datacenter servers load|return spare capacity at 80 per server, allowing negative results|servers * 80 - load
sailing knots hours|return whole kilometers using 1852 meters per nautical mile|knots * hours * 1852 // 1000
woodshop planks nails|count completed assemblies needing three planks and eight nails|min(planks // 3, nails // 8)
callcenter calls agents|return how many agents take one extra call after equal allocation|calls % agents
quarry tons trucks|charge 45 per truck plus 12 per ton|45 * trucks + 12 * tons
ceramics plates chips|return whole percentage of intact plates assuming one chip per damaged plate and capping damage at plate count|100 - (100 * min(plates, chips) + plates - 1) // plates
vineyard vines grapes|return grapes needed to reach 50 per vine, minimum zero|max(0, 50 * vines - grapes)
delivery parcels miles|charge 9 per mile plus one for each parcel after the first|9 * miles + parcels - 1
carwash cars waxes|charge 11 per car plus 4 per wax, at most one wax per car|11 * cars + 4 * min(cars, waxes)
geometry base height|return triangle area rounded up|(base * height + 1) // 2
bakerybox cookies boxes|return how many cookies fit given a dozen per box|min(cookies, boxes * 12)
retail cost markup|apply percentage markup and round to nearest integer with halves up|(cost * (100 + markup) + 50) // 100
chess wins losses|adjust a starting rating of 1000 by plus 12 per win and minus 9 per loss|1000 + 12 * wins - 9 * losses
fishing caught limit|charge 20 per fish over the limit, otherwise zero|20 * max(0, caught - limit)""".splitlines()

OPERATIONS = REPORTS + [
    ("one-based index to score mapping", "{i: v for i, v in enumerate(values, 1)}",
     lambda x: dict(zip(range(1, len(x)+1), x))),
    ("scores occurring exactly once in input order", "[v for v in values if values.count(v) == 1]",
     lambda x: [v for v in x if x.count(v) == 1]),
    ("map each score to its last one-based position", "{v: i for i, v in enumerate(values, 1)}",
     lambda x: dict(zip(x, range(1, len(x)+1)))),
    ("counts by remainder modulo three including absent buckets",
     "{r: sum(v % 3 == r for v in values) for r in range(3)}",
     lambda x: {r: [v % 3 for v in x].count(r) for r in range(3)}),
    ("sum of all scores except the first", "sum(values[1:])", lambda x: sum(x)-sum(x[:1])),
    ("every other score starting at the first", "values[::2]", lambda x: x[::2]),
    ("adjacent pair sums in input order", "[a + b for a, b in zip(values, values[1:])]",
     lambda x: [sum(x[i:i+2]) for i in range(len(x)-1)]),
    ("positive scores in descending order", "sorted([v for v in values if v > 0], reverse=True)",
     lambda x: sorted((v for v in x if v > 0), reverse=True)),
]
ERROR = "Error: check path, arguments and unique edit match"
SOURCE = DATA / "train_agent_v2.jsonl"


def project(spec, variant, kind, reverse):
    fields, contract, formula = spec.split("|")
    family, a, b = fields.split()
    label, expr, oracle = OPERATIONS[variant]
    ident = f"train_v2_{family}_{variant}"
    rng = random.Random(ident)
    rules, report = family + "_rules", family + "_report"
    rp, sp = rules + ".py", report + ".py"
    create = kind == "creation"
    action = "Implement" if create else "Repair"
    description = (f"{action} the {family} batch report. In {rp} score({a}, {b}) must {contract}. "
                   f"In {sp} summarize(rows) must call score on active records only and return "
                   f"the following result: {label}. Inputs are positive integers. See test_report.py for examples.")
    # Only module-owned formulas are evaluated here.
    score = eval(f"lambda {a}, {b}: {formula}", {"__builtins__": SAFE})
    tests = ["import unittest", f"from {rules} import score", f"from {report} import summarize",
             "", "class ReportTests(unittest.TestCase):", "    def test_batch(self):"]
    pairs = [(1, 1), (40, 10), (200, 3), (15, 25), (2, 100), (99, 50)]
    for x, y in pairs:
        tests.append(f"        self.assertEqual(score({x}, {y}), {score(x, y)})")
    for n in [0, 1, 3, 5, 8]:
        rows = [{a: rng.randint(1, 220), b: rng.randint(1, 120), "active": j % 4 != 1}
                for j in range(n)]
        if n >= 5:
            rows[-1] = rows[0].copy()
        values = [score(r[a], r[b]) for r in rows if r["active"]]
        tests.append(f"        self.assertEqual(summarize({rows!r}), {oracle(values)!r})")
    files = {"test_report.py": "\n".join(tests) + "\n"}
    signatures = {rp: f"def score({a}, {b}):\n    return ",
                  sp: (f"from {rules} import score\n\ndef summarize(rows):\n"
                       f"    values = [score(row['{a}'], row['{b}']) for row in rows if row['active']]\n    return ")}
    old = {rp: a, sp: "len(values)"}
    new = {rp: formula, sp: expr}
    plan = [tool("list_files")]
    if create:
        plan.append(tool("read_file", path="test_report.py"))
        for path in (rp, sp):
            plan.append(tool("write_file", path=path, content=signatures[path] + new[path] + "\n"))
    else:
        paths = [sp, rp] if reverse else [rp, sp]
        if kind == "failure":
            # Paths are explicit in the request. Reserve two calls for a test and correction.
            plan = []
        for path in paths:
            files[path] = signatures[path] + old[path] + "\n"
            plan.append(tool("read_file", path=path))
        for path in paths:
            match = "return " + old[path]
            replacement = "return " + new[path]
            if kind == "mismatch" and path == paths[-1]:
                stale = "return len(rows)" if path == sp else f"return {a} + {b}"
                plan.append(tool("edit_file", path=path, old=stale, new=replacement))
                plan.append(tool("write_file", path=path, content=signatures[path] + new[path] + "\n"))
            elif kind == "failure" and path == rp:
                # A mistaken minimum or cap on a signed/unbounded result.
                scores = [score(x, y) for x, y in pairs]
                bug = f"min(100, {formula})" if max(scores) > 100 else f"max(1, {formula})"
                if max(scores) <= 100 and min(scores) >= 1:
                    bug = f"({formula}) // 10 * 10" if any(v % 10 for v in scores) else f"min(10, {formula})"
                plan.append(tool("edit_file", path=rp, old=match, new="return " + bug))
            else:
                plan.append(tool("edit_file", path=path, old=match, new=replacement))
        if kind == "failure":
            plan.extend([tool("run_tests"), tool("edit_file", path=rp, old="return " + bug,
                                                 new="return " + formula)])
    plan.extend([tool("run_tests"), tool("finish")])
    return AgentTask(ident, description, files, family=family), plan, kind


def projects():
    rng = random.Random(42)
    kinds = ["clean"] * 7 + ["creation"] * 5 + ["failure"] * 4 + ["mismatch"] * 4
    size = len(SPECS) * len(OPERATIONS)
    schedule = [kinds[i % len(kinds)] for i in range(size)]
    rng.shuffle(schedule)
    return [project(spec, i, schedule.pop(), rng.choice([True, False]))
            for spec in SPECS for i in range(len(OPERATIONS))]


def audit(items, held):
    expected = [asdict(v1_project(spec, i % 10, "eval", i % 3)[0])
                for i, spec in enumerate(EVAL.splitlines())]
    if len(held) != 30 or sorted(held, key=lambda r: r["task_id"]) != sorted(expected, key=lambda r: r["task_id"]):
        raise ValueError("Missing or inconsistent eval projects")
    tasks = [t for t, _, _ in items]
    families = {t.family for t in tasks}
    ids = {t.task_id for t in tasks}
    def expressions(ops):
        return {ast.dump(ast.parse(expr, mode="eval")) for _, expr, _ in ops}
    reports = expressions(OPERATIONS)
    files = set().union(*(fingerprints(t.files) for t in tasks))
    eval_files = set().union(*(fingerprints(r["files"]) for r in held))
    def formula_sigs(spec_lines):
        grid = [(1, 1), (1, 7), (2, 5), (7, 3), (15, 25), (40, 10), (99, 50), (200, 3)]
        sigs = set()
        for line in spec_lines:
            fields, _, expr = line.split("|")
            _, a, b = fields.split()
            fn = eval(f"lambda {a}, {b}: {expr}", {"__builtins__": SAFE})
            sigs.add(tuple(fn(x, y) for x, y in grid))
        return sigs
    overlap = dict(families=len(families & {r["family"] for r in held}),
                   task_ids=len(ids & {r["task_id"] for r in held}),
                   file_fingerprints=len(files & eval_files),
                   report_expressions=len(reports & expressions(HELD_REPORTS)),
                   formula_semantics=len(formula_sigs(SPECS) & formula_sigs(EVAL.splitlines())))
    if (any(overlap.values()) or len(families) < 90 or len(reports) < 18
            or len(ids) != len(tasks) or len(ids) != len(families) * len(reports)):
        raise ValueError(f"Invalid training coverage or eval overlap: {overlap}")
    return dict(eval_overlaps=overlap, source_file_fingerprints=len(files),
                eval_file_fingerprints=len(eval_files), report_operations=len(reports))


def replay(item):
    task, plan, kind = item
    for call in plan:
        block = re.fullmatch(r"<tool_call>(.*?)</tool_call>", call)
        if not block or tool(json.loads(block[1])["name"], **json.loads(block[1])["arguments"]) != call:
            raise ValueError(f"Invalid tool format for {task.task_id}")
    responses = iter(plan)
    result = run_agent(task, lambda _: next(responses))
    messages = result.trajectory
    runs = [m["content"].strip() for m in messages if m.get("name") == "run_tests"]
    errors = [m["name"] for m in messages if m["content"] == ERROR]
    if (not result.tests_pass or result.anti_cheat_triggered or not result.format_valid
            or not result.tool_calls_used == len(plan) <= 8
            or result.valid_tool_calls != len(plan) - (kind == "mismatch")
            or errors != (["edit_file"] if kind == "mismatch" else [])
            or len(runs) != 1 + (kind == "failure") or not runs[-1].endswith("OK")
            or (kind == "failure" and "FAILED (failures=1)" not in runs[0])):
        raise ValueError((task.task_id, kind, runs))
    return dict(task_id=task.task_id, family=task.family, archetype=kind, messages=messages)


def main():
    items = projects()
    print(audit(items, read_rows(DATA / "eval_agent_v1.jsonl", 30)), flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(replay, items))
    SOURCE.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    print(f"Verified {len(rows)} trajectories across {len(SPECS)} families")


if __name__ == "__main__":
    main()
