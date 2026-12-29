"""Build both splits from original project specs. No model or network required."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from verifier.agent_sandbox import AgentSandbox, AgentTask, run_agent

# Each row defines the domain, input fields, contract and reference expression.
TRAIN = """freight grams zone|charge 6 per started kilogram plus twice the zone|6 * ((grams + 999) // 1000) + 2 * zone
payroll hours rate|pay double after 40 hours|(hours + max(0, hours - 40)) * rate
parking minutes fee|bill started hours after 15 free minutes|max(0, minutes - 15 + 59) // 60 * fee
battery capacity used|return remaining charge floored at zero|max(0, capacity - used)
bakery loaves tray|count full trays|loaves // tray
cinema adults children|price adult tickets at 12 and children at 7|12 * adults + 7 * children
loyalty spend tier|award tier points for every full 10 spent|spend // 10 * tier
rental days daily|every seventh day is free|(days - days // 7) * daily
orchard bins spoiled|each bin holds 24 apples, discard spoiled apples without going negative|max(0, bins * 24 - spoiled)
warehouse stock target|order enough packs of 8 to reach target|max(0, target - stock + 7) // 8
sensor reading offset|subtract calibration offset and clamp to 0 through 100|min(100, max(0, reading - offset))
courier distance stops|base 5 plus 3 per stop plus half distance rounded down|5 + 3 * stops + distance // 2
classroom correct wrong|score four per correct minus one per wrong|4 * correct - wrong
garden length width|fence all sides except a two unit gate|2 * (length + width) - 2
stadium rows seats|reserve two seats per row for staff|rows * max(0, seats - 2)
transit rides fare|cap total fare at 90|min(90, rides * fare)
hosting requests storage|first 100 requests free then 1 each plus 4 per storage unit|max(0, requests - 100) + 4 * storage
tailor fabric cut|return leftover fabric after equal cuts|fabric % cut
marathon minutes seconds|convert to total seconds|minutes * 60 + seconds
bookshop copies price|third copy in every triple is half off rounded up|copies * price - copies // 3 * (price // 2)
voting yes no|return floor of yes percentage|100 * yes // (yes + no)
printing pages sets|duplex each set separately|(pages + 1) // 2 * sets
aquarium liters fish|report whole liters per fish|liters // fish
shipping boxes weight|add tare of two units per box|weight + 2 * boxes
solar watts hours|report whole kilowatt hours|watts * hours // 1000
inventory received sold|return signed stock movement|received - sold
temperature low high|return midpoint rounded down|(low + high) // 2
mortgage balance percent|round annual interest up to whole units|(balance * percent + 99) // 100
festival guests tables|return seats needed per table rounded up|(guests + tables - 1) // tables
streaming seconds bitrate|convert bits delivered to whole bytes|seconds * bitrate // 8
fitness steps stride|convert total centimeters to whole meters|steps * stride // 100
factory units defects|return floor yield percentage with defects capped at units|100 * max(0, units - defects) // units
museum groups visitors|one guide per group plus one per full 20 visitors|groups + visitors // 20
hotel nights rooms|charge 85 per room night plus cleaning of 12 per room|rooms * (85 * nights + 12)
telecom messages minutes|bundle includes 50 texts and 30 minutes then charge 2 and 5 respectively|2 * max(0, messages - 50) + 5 * max(0, minutes - 30)
elevator floor destination|compute absolute floors traveled|abs(destination - floor)
coffee cups shots|charge 4 per cup and 2 for each shot beyond one per cup|4 * cups + 2 * max(0, shots - cups)
railway miles passengers|charge per passenger for each started block of 25 miles|passengers * ((miles + 24) // 25)
plumbing flow duration|report overflow beyond a 500 unit tank|max(0, flow * duration - 500)
insurance damage deductible|pay excess over deductible up to 500|min(500, max(0, damage - deductible))"""

EVAL = """calendar hour shift|wrap shifted hour on a 24 hour clock|(hour + shift) % 24
robot heading turns|apply clockwise quarter turns and wrap degrees|(heading + turns * 90) % 360
codec red green|pack red as high byte and green as low byte|red * 256 + green
game wins draws|award three per win and one per draw|wins * 3 + draws
clinic pulse age|report beats above age adjusted limit of 220 minus age|max(0, pulse + age - 220)
navigation east north|compute squared distance from origin|east ** 2 + north ** 2
broadband download upload|compute floor harmonic mean|2 * download * upload // (download + upload)
pizzeria pies people|return unallocated slices after sharing eight per pie equally|pies * 8 % people
vending amount price|return number of whole quarters in nonnegative change|max(0, amount - price) // 25
geology depth layer|return one based layer index starting at depth zero|depth // layer + 1
theater row column|number seats from one in rows of 250|(row - 1) * 250 + column
greenhouse humidity target|return signed correction limited to plus or minus ten|max(-10, min(10, target - humidity))
auction bid reserve|accept full bid only if reserve met|bid if bid >= reserve else 0
drones altitude speed|drop three units per speed unit with a minimum altitude of 10|max(10, altitude - speed * 3)
catering meals servers|provide five percent spare meals rounded up plus one per server|(105 * meals + 99) // 100 + servers
bandwidth packets payload|add a 28 byte header per packet|packets * (payload + 28)
hiking miles ascent|budget 20 minutes per mile plus one per ten started ascent units|20 * miles + (ascent + 9) // 10
bidding current increment|find next strictly greater multiple of increment|(current // increment + 1) * increment
pool lanes swimmers|report unused positions in the last wave|(-swimmers) % lanes
laundry loads towels|each load costs 7 plus 1 per pair of towels rounded up|loads * 7 + (towels + 1) // 2
carpentry boards length|deduct a cut loss of one between adjacent boards|boards * length - (boards - 1)
dispatch priority age|rank by priority then age capped at 99|priority * 100 + min(age, 99)
seating benches guests|return overflow after seating six per bench|max(0, guests - 6 * benches)
finance principal years|apply simple interest at 3 percent and floor final amount|principal * (100 + 3 * years) // 100
storage blocks replicas|include one metadata block per group of 16 before replication|(blocks + (blocks + 15) // 16) * replicas
lighting bulbs minutes|return energy units rounding total bulb minutes up to tens|(bulbs * minutes + 9) // 10
tournament players rounds|count all pairs each round|players * (players - 1) // 2 * rounds
farm hens days|estimate five eggs per hen per week rounded down in aggregate|hens * days * 5 // 7
taxi meters waiting|charge 8 plus one per started 100 meters plus two per waiting minute|8 + (meters + 99) // 100 + 2 * waiting
checkin adults bags|charge 30 per bag above two free per adult|30 * max(0, bags - 2 * adults)"""

REPORTS = [
    ("total", "sum(values)", sum),
    ("largest first", "sorted(values, reverse=True)", lambda x: sorted(x, reverse=True)),
    ("peak or zero if empty", "max(values, default=0)", lambda x: max(x or [0])),
    ("ordered unique scores ascending", "sorted(set(values))", lambda x: sorted(set(x))),
    ("floor average or zero if empty", "sum(values) // len(values) if values else 0",
     lambda x: sum(x) // len(x) if x else 0),
    ("top three descending including ties up to three", "sorted(values, reverse=True)[:3]",
     lambda x: sorted(x, reverse=True)[:3]),
    ("count strictly above 50", "sum(v > 50 for v in values)", lambda x: len([v for v in x if v > 50])),
    ("range or zero if empty", "max(values) - min(values) if values else 0",
     lambda x: max(x) - min(x) if x else 0),
    ("scores in input order excluding zeros", "[v for v in values if v]", lambda x: list(filter(bool, x))),
    ("lower median or zero if empty", "sorted(values)[(len(values)-1)//2] if values else 0",
     lambda x: sorted(x)[(len(x)-1)//2] if x else 0),
]


# Evaluation combines new scoring rules with reductions absent from training.
HELD_REPORTS = [
    ("first two active scores in input order", "values[:2]", lambda x: x[:2]),
    ("cumulative totals in input order", "[sum(values[:i+1]) for i in range(len(values))]",
     lambda x: [sum(x[:i]) for i in range(1, len(x)+1)]),
    ("sum of squares", "sum(v*v for v in values)", lambda x: sum(v**2 for v in x)),
    ("count of distinct scores", "len(set(values))", lambda x: len(set(x))),
    ("even scores in reverse input order", "[v for v in reversed(values) if v % 2 == 0]",
     lambda x: [v for v in x if not v % 2][::-1]),
    ("last score minus first or zero if empty", "values[-1] - values[0] if values else 0",
     lambda x: x[-1] - x[0] if x else 0),
    ("frequency map keyed by score", "{v: values.count(v) for v in values}",
     lambda x: {v: x.count(v) for v in set(x)}),
    ("differences between consecutive scores, later minus earlier", "[b-a for a,b in zip(values, values[1:])]",
     lambda x: [x[i] - x[i-1] for i in range(1, len(x))]),
    ("sum excluding a single highest score or zero if empty", "sum(values) - max(values, default=0)",
     lambda x: sum(sorted(x)[:-1])),
    ("one-based position weighted total", "sum(i*v for i,v in enumerate(values, 1))",
     lambda x: sum((i+1)*v for i, v in enumerate(x))),
]


def tool(name, **arguments):
    return "<tool_call>" + json.dumps(dict(name=name, arguments=arguments)) + "</tool_call>"


def project(spec, variant, split, kind):
    fields, contract, formula = spec.split("|")
    family, a, b = fields.split()
    label, aggregate, oracle = (HELD_REPORTS if split == "eval" else REPORTS)[variant]
    ident = f"{split}_{family}_{variant}"
    rng = random.Random(ident)
    module = family + "_rules"
    service = family + "_report"
    rules = f"def score({a}, {b}):\n    return "
    report = (f"from {module} import score\n\ndef summarize(rows):\n"
              f"    values = [score(row['{a}'], row['{b}']) for row in rows if row['active']]\n    return ")
    feature = kind == 2
    recovery = kind == 1
    action = "Implement" if feature else "Repair"
    description = (f"{action} the {family} batch report. In {module}.py score({a}, {b}) must {contract}. "
                   f"In {service}.py summarize(rows) must call score on active records only and return "
                   f"the following result: {label}. Inputs are positive integers. See test_report.py for examples.")
    tests = ["import unittest", f"from {module} import score", f"from {service} import summarize",
             "", "class ReportTests(unittest.TestCase):"]
    # Expressions are constants from this file only, never task/model input.
    reference = eval(f"lambda {a}, {b}: {formula}", {"__builtins__": {}, "max": max, "min": min, "abs": abs})
    sizes = [0, 1, 2, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17]
    sizes += [20] * (variant + 1)
    for i, size in enumerate(sizes):
        x, y = [(1, 1), (40, 10), (200, 3), (15, 25)][i % 4]
        rows = [{a: rng.randint(1, 220), b: rng.randint(1, 120), "active": j % 4 != 1}
                for j in range(size)]
        if size > 3:
            rows[-1] = rows[0].copy()
        values = [reference(r[a], r[b]) for r in rows if r["active"]]
        tests.extend([f"    def test_batch_{i}(self):",
                      f"        self.assertEqual(score({x}, {y}), {reference(x, y)!r})",
                      f"        self.assertEqual(summarize({rows!r}), {oracle(values)!r})"])
    files = {"test_report.py": "\n".join(tests) + "\n"}
    plan = [tool("list_files"), tool("search_files", query="") if recovery else tool("read_file", path="test_report.py")]
    if feature:
        plan.extend([tool("write_file", path=module + ".py", content=rules + formula + "\n"),
                     tool("write_file", path=service + ".py", content=report + aggregate + "\n")])
    else:
        files[module + ".py"] = rules + a + "\n"
        files[service + ".py"] = report + "len(values)\n"
        if not recovery:
            plan.append(tool("search_files", query="score"))
        plan.extend([tool("edit_file", path=service + ".py", old="return len(values)", new="return " + aggregate),
                     tool("edit_file", path=module + ".py", old="return " + a,
                          new="return " + (f"({formula}) + 1" if recovery else formula))])
        if recovery:
            plan.extend([tool("run_tests"), tool("edit_file", path=module + ".py",
                         old=f"({formula}) + 1", new=formula)])
    plan.extend([tool("run_tests"), tool("finish")])
    return AgentTask(ident, description, files, family=family), plan, recovery


def replay(item):
    task, plan, recovery = item
    with AgentSandbox(task) as baseline:
        output = baseline.dispatch("run_tests", {})
        if baseline.green or not ("FAILED" in output or "KeyError" in output):
            raise RuntimeError((task.task_id, "unexpected baseline", output[:300]))
    responses = iter(plan)
    result = run_agent(task, lambda _: next(responses))
    runs = [m["content"] for m in result.trajectory if m.get("name") == "run_tests"]
    if (not result.tests_pass or result.valid_tool_calls != len(plan)
            or not runs[-1].strip().endswith("OK")
            or (recovery and "FAILED" not in runs[0])):
        raise RuntimeError((task.task_id, result.trajectory[-3:]))
    return dict(task_id=task.task_id, family=task.family, messages=result.trajectory)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path(os.getenv("KNURL_AGENT_DATA_DIR", ROOT / "data")))
    args = parser.parse_args()
    train = [project(s, v, "train", v % 3) for s in TRAIN.splitlines() for v in range(10)]
    held = [project(s, i % 10, "eval", i % 3) for i, s in enumerate(EVAL.splitlines())]
    families = {t.family for t, *_ in train}
    unseen = {t.family for t, *_ in held}
    if (len(families), len(unseen), len(train), len(held)) != (40, 30, 400, 30) or families & unseen:
        raise ValueError("incorrect split")
    if {r[1] for r in REPORTS} & {r[1] for r in HELD_REPORTS}:
        raise ValueError("overlapping report operations")
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(replay, train + held))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, records in [("eval", [asdict(t) for t, *_ in held]), ("train", rows[:400])]:
        path = args.output_dir / f"{split}_agent_v1.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf8")
    print("Verified 400 training trajectories (40 families), 30 held-out tasks, 0 family overlap")


if __name__ == "__main__":
    main()
