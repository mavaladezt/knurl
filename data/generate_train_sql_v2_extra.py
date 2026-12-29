"""Targeted SQLite repairs. Locked corpora are inputs only to the isolation audit."""

import json
import sqlite3
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.generate_eval_sql_v1 import CTE, DATA, JOIN, JSON, UPSERT, WIN, table, task
from data.generate_train_sql_v1 import fingerprints
from verifier.sql_sandbox import SqlTask, load_sql_rewards_config, verify_sql_candidate


def documents(n):
    fixtures = []
    for k in (1, 8):
        rows = []
        for i, day in enumerate(("2024-02-28", "2025-12-31", "2023-01-31", "2020-02-29")):
            samples = [{"v": 1 + (j * 7 + k) % 11, "lag": j + k}
                       for j in range((n + k + 3, n, 0, n + 2)[i])]
            doc = {"samples": samples}
            if i != 0:
                doc["offset"] = (None, None, 0, k)[i]
            rows.append((k+i, day, json.dumps(doc)))
        fixtures.append(table("cores", "batch INTEGER PRIMARY KEY,drilled TEXT,doc TEXT CHECK(json_valid(doc))", rows))

    each = " FROM cores CROSS JOIN json_each(doc,'$.samples') AS s"
    val = "json_extract(s.value,'$.v')"
    lag = "json_extract(s.value,'$.lag')"
    path = f"'$.samples[{n-1}].v'"
    offset = "json_extract(doc,'$.offset')"
    for family, goal, sql, fault in [
        ("core_position", f"drilling date and value v of sample number {n} (one-based), NULL if absent",
         f"SELECT batch,drilled,json_extract(doc,{path}) FROM cores",
         (path, f"'$.samples[{n}].v'")),
        ("core_suffix", f"sum of v after skipping the first {n} samples, omitting empty suffixes",
         f"SELECT batch,sum({val}){each} WHERE s.key>={n} GROUP BY batch",
         (">=", ">")),
        ("core_rank", f"JSON array of one-based sample positions sorted by v descending then position ascending, limited to the first {n} input samples. Omit empty batches",
         f"SELECT batch,json_group_array(s.key+1 ORDER BY {val} DESC,s.key){each} WHERE s.key<{n} GROUP BY batch",
         ("s.key+1", "s.key")),
        ("core_sort", f"JSON array of v sorted numerically ascending with duplicates, for samples with lag at most {n+12}. Omit batches without qualifying samples",
         f"SELECT batch,json_group_array({val} ORDER BY {val}){each} WHERE {lag}<={n+12} GROUP BY batch",
         (f"ORDER BY {val}", "ORDER BY s.key")),
        ("core_default", f"offset with missing keys replaced by {n}, preserving explicit JSON null as SQL NULL",
         f"SELECT batch,CASE WHEN json_type(doc,'$.offset') IS NULL THEN {n} ELSE {offset} END FROM cores",
         ("json_type", "json_extract")),
        ("core_calendar", f"ISO date {n} days plus offset after drilling, treating missing or null offsets as zero",
         f"SELECT batch,date(drilled,printf('+%d days',{n}+coalesce({offset},0))) FROM cores",
         (f"coalesce({offset},0)", offset)),
        ("core_leap", f"drilling date and ISO anniversary {4*n+1} years later, clamping invalid days to month end",
         f"SELECT batch,drilled,date(drilled,'+{4*n+1} years','floor') FROM cores",
         ("'floor'", "'ceiling'")),
        ("core_release", f"earliest ISO date obtained by adding sample lag days to drilling among samples with lag >= {n}. Omit batches without matches",
         f"SELECT batch,min(date(drilled,printf('+%d days',{lag}))){each} WHERE {lag}>={n} GROUP BY batch",
         ("min(", "max(")),
    ]:
        yield task(JSON, family, fixtures, f"Return batch and {goal}. Order by batch.",
                   sql+" ORDER BY batch", fault, variant=n)


def windows(n):
    fixtures = [table("pulses", "seq INTEGER PRIMARY KEY,band TEXT,tick INTEGER,amp INTEGER CHECK(amp>0)",
                      [(k+10*b+i, band, tick, k+i*(b+1)+1)
                       for b, band in enumerate(("uv", "ir"))
                       for i, tick in enumerate((1, 1, n+2, n+3, n+3, 2*n+5))])
                for k in (2, 17)]
    order = "PARTITION BY band ORDER BY tick"
    rows = order+",seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW"
    peers = order+" RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW"
    full = rows.replace("CURRENT ROW", "UNBOUNDED FOLLOWING")
    for family, goal, expr, fault in [
        ("pulse_integral", f"{n} times cumulative amplitude through this row in tick,seq order",
         f"{n}*sum(amp) OVER ({rows})", (rows, peers)),
        ("pulse_delta", f"{n} times the change in amplitude from the previous row in tick,seq order, zero for the first row",
         f"{n}*(amp-lag(amp,1,amp) OVER ({order},seq))", ("lag(amp,1,amp)", "lag(amp,1,0)")),
        ("pulse_tiles", f"the 1-based NTILE bucket among three equal-sized groups ordered by distance from tick {n}, then seq",
         f"ntile(3) OVER (PARTITION BY band ORDER BY abs(tick-{n}),seq)", ("PARTITION BY band ", "")),
        ("pulse_marker", f"final seq in tick,seq order plus {n}",
         f"last_value(seq) OVER ({full})+{n}", (full, order)),
        ("pulse_interval", f"sum of amplitudes at ticks from tick-{n} through tick inclusive, including peers",
         f"sum(amp) OVER ({order} RANGE BETWEEN {n} PRECEDING AND CURRENT ROW)",
         ("RANGE", "ROWS")),
        ("pulse_prior", f"{n} plus the sum of amplitudes at strictly earlier ticks (empty sum zero)",
         f"{n}+coalesce(sum(amp) OVER ({peers} EXCLUDE GROUP),0)",
         ("EXCLUDE GROUP", "EXCLUDE CURRENT ROW")),
    ]:
        yield task(WIN, family, fixtures, f"Within each band compute {goal}. Return seq and result ordered by seq.",
                   f"SELECT seq,{expr} FROM pulses ORDER BY seq", fault, variant=n)


def graphs(n):
    fixtures = []
    for k in (20, 40):
        a, b, c, d = k+n, k+n+1, k+n+2, k+n+3
        edges = [(n,a,2), (n,b,3), (a,c,4), (b,c,3), (c,a,1), (c,d,2), (d,n,1)]
        if k == 40:
            edges.append((b,d,8))
        fixtures.append(table("splices", "pin INTEGER,socket INTEGER,loss INTEGER,PRIMARY KEY(pin,socket)", edges))
    walk = f"""WITH RECURSIVE wiring(p,hops,total,trail) AS (
 VALUES({n},0,0,',{n},')
 UNION ALL
 SELECT socket,hops+1,total+loss,trail||socket||',' FROM wiring JOIN splices ON pin=p
 WHERE instr(trail,','||socket||',')=0
)
"""
    start = f"From pin {n}, follow directed pin to socket links without repeating a vertex within a path."
    yield task(CTE, "splice_loss", fixtures,
               f"{start} Return each nonempty path as its comma-delimited trail (including outer commas) and cumulative loss across all links. Sort by trail.",
               walk+"SELECT trail,total FROM wiring WHERE hops>0 ORDER BY trail",
               ("total+loss", "loss"), variant=n)
    yield task(CTE, "splice_ascent", fixtures,
               f"{start} Follow only links whose socket ID exceeds their pin ID. Return each nonempty path's endpoint and comma-delimited trail (including outer commas). Sort by endpoint then trail.",
               walk.replace("=0", "=0 AND socket>pin")+
               "SELECT p,trail FROM wiring WHERE hops>0 ORDER BY p,trail",
               ("socket>pin", f"socket>{n}"), variant=n)
    for family, goal, expr, fault in [
        ("splice_load", "sum of path losses across all paths, counting equal losses separately",
         "sum(total)", ("sum(total)", "sum(DISTINCT total)")),
        ("splice_trails", "all path strings (comma before and after each vertex list and between IDs), joined by | in binary ascending order",
         "group_concat(trail,'|' ORDER BY trail)", ("instr(trail,','||socket||',')=0", "hops<4")),
    ]:
        yield task(CTE, family, fixtures,
                   f"{start} Return each reachable vertex except the start and its {goal}. Sort by vertex.",
                   walk+f"SELECT p,{expr} FROM wiring WHERE hops>0 GROUP BY p ORDER BY p",
                   fault, variant=n)
    sql = f"""WITH RECURSIVE signal(p) AS (
 VALUES({n}) UNION SELECT socket FROM signal JOIN splices ON pin=p
)
SELECT count(*),sum(p) FROM signal"""
    yield task(CTE, "splice_checksum", fixtures,
               f"Starting at {n}, follow pin to socket transitively. Return count and sum of distinct reachable vertex IDs including the start once.",
               sql, ("ON pin=p", "ON pin=p WHERE loss<3"), variant=n)
    sql = f"""WITH RECURSIVE waves(p,step) AS (
 VALUES({n},0) UNION ALL SELECT socket,step+1 FROM waves JOIN splices ON pin=p WHERE step<3
)
SELECT step,count(*),sum(p) FROM waves GROUP BY step ORDER BY step"""
    yield task(CTE, "splice_waves", fixtures,
               f"Send one pulse from {n} at step zero. Each pulse propagates along every outgoing link at each step, even on revisits. Return step, pulse count and sum of destination IDs with multiplicity for steps 0 through 3 in order.",
               sql, ("UNION ALL", "UNION"), variant=n)


def groups(n):
    fixtures = [
        table("nests", "site INTEGER PRIMARY KEY,zone TEXT NOT NULL CHECK(length(zone)=1)", [(k,'a'),(k+1,'b'),(k+2,'b')])
        + table("clutches", "site INTEGER,week INTEGER,eggs INTEGER CHECK(eggs>=0)",
                [(k,n,3),(k,n+1,None),(k+1,n-1,2),(k+1,n,None)])
        for k in (3, 7)]
    for family, goal, expr, fault in [
        ("nest_visits", "visit count including unrecorded egg counts", "count(c.site)",
         ("count(c.site)", "count(c.eggs)" if n % 2 else "count(*)")),
        ("nest_blank", "number of visits with NULL eggs", "count(c.site)-count(c.eggs)",
         ("count(c.site)", "count(*)")),
    ]:
        yield task(JOIN, family, fixtures,
                   f"Return every site and its {goal} from week {n} onward (inclusive), ordered by site. Each clutch row is one visit.",
                   f"SELECT a.site,{expr} FROM nests a LEFT JOIN clutches c ON a.site=c.site AND c.week>={n} GROUP BY a.site ORDER BY a.site",
                   fault, variant=n)


def upserts(n):
    # Exercise both branches per fixture. The sandbox checks persisted state;
    # task() separately checks the returned projection against that state.
    fixtures = [table("kilns", "rack INTEGER PRIMARY KEY,heat INTEGER,cycles INTEGER",
                      [(n,k,4),(n+2,k+1,7)]) for k in (31, 54)]
    verify = "SELECT rack,heat,cycles FROM kilns"
    sql = f"""INSERT INTO kilns(rack,heat,cycles) VALUES ({n},{n+2},5),({n+1},5,1),({n+2},8,6)
ON CONFLICT(rack) DO UPDATE SET heat=excluded.heat,cycles=excluded.cycles
WHERE excluded.cycles>kilns.cycles
RETURNING rack,heat,cycles"""
    yield task(UPSERT, "kiln_refresh", fixtures,
               f"Upsert (rack,heat,cycles) tuples ({n},{n+2},5), ({n+1},5,1) and ({n+2},8,6). Replace heat and cycles on conflict only if incoming cycles exceed stored cycles. Return rack,heat,cycles for inserted or updated rows via RETURNING.",
               sql, ("WHERE excluded.cycles>kilns.cycles", ""),
               verify=verify+" ORDER BY rack",
               returning=verify+f" WHERE rack IN ({n},{n+1})", variant=n)
    for family, goal, change, fault in [
        ("kiln_cool", "subtract incoming heat from existing heat",
         "heat-excluded.heat", ("excluded.heat", "heat")),
        ("kiln_weight", "add incoming heat times incoming cycles to existing heat",
         "heat+excluded.heat*excluded.cycles", ("excluded.cycles", "cycles")),
    ]:
        sql = f"""INSERT INTO kilns(rack,heat,cycles) VALUES ({n},{n+2},2),({n+1},5,1)
ON CONFLICT(rack) DO UPDATE SET heat={change},cycles=cycles+excluded.cycles
RETURNING rack,heat,cycles"""
        yield task(UPSERT, family, fixtures,
                   f"Upsert (rack,heat,cycles) tuples ({n},{n+2},2) and ({n+1},5,1). On rack conflict {goal} and increment cycles by incoming cycles. Return rack,heat,cycles for affected rows via RETURNING.",
                   sql, fault, verify=verify+" ORDER BY rack",
                   returning=verify+f" WHERE rack IN ({n},{n+1})", variant=n)


def baseline():
    # Generated JSONL is ignored by git. Reconstruct v1 on a fresh checkout.
    from data import generate_train_sql_v1 as v1

    makers = (v1.sequences, v1.windows, v1.aggregates, v1.logs, v1.sync, v1.changes)
    return [t for make in makers for n in range(1, 21) for t in make(n)]


def audit(tasks, data=DATA):
    def keys(rows):
        return ({t.task_id for t in rows}, {t.error_code for t in rows}, *fingerprints(rows))

    if not 360 <= len(tasks) <= 400 or len({t.error_code for t in tasks}) < 18:
        raise ValueError("Incomplete SQL expansion")
    new = keys(tasks)
    for filename, size in [("eval_sql_v1.jsonl", 60), ("train_sql_v1.jsonl", 1200)]:
        path = data / filename
        if filename == "train_sql_v1.jsonl" and not path.exists():
            prior = baseline()
        else:
            prior = [SqlTask.from_dict(json.loads(line)) for line in path.read_text().splitlines()]
        if len(prior) != size or len({t.task_id for t in prior}) != size or any(not t.error_code for t in prior):
            raise ValueError(f"Invalid locked input {filename}")
        labels = ("id", "family", "exact", "skeleton", "table", "schema")
        for label, left, right in zip(labels, new, keys(prior), strict=True):
            if left & right:
                raise ValueError((filename, label, len(left & right)))
        print(filename, "zero overlaps:", *labels)


def verify(t, config):
    def check(case, code, correct):
        r = verify_sql_candidate(case, code, rewards_config=config, is_raw_code=True)
        if (r.infra_error or r.anti_cheat_triggered or not r.format_valid or not r.compile_pass
                or r.tests_pass != correct or (correct and not r.strict_clean)):
            raise ValueError(t.task_id, r)
        return r.test_output

    check(t, t.reference_solution, True)
    t.compiler_error = check(t, t.broken_code, False)
    for case in t.extra_cases:
        check(replace(t, extra_cases=[], **case), t.broken_code, False)


def generate():
    return [t for make in (documents, windows, graphs, groups, upserts)
            for n in range(1, 17) for t in make(n)]


def main():
    tasks = generate()
    for field in ("task_id", "description", "broken_code", "reference_solution"):
        if len({getattr(t, field) for t in tasks}) != len(tasks):
            raise ValueError(f"Duplicate {field}")
    audit(tasks)
    config = load_sql_rewards_config()
    for t in tasks:
        verify(t, config)
    path = DATA / "train_sql_v2_extra.jsonl"
    path.write_text("".join(json.dumps(t.to_dict())+"\n" for t in tasks))
    print(sqlite3.sqlite_version, len(tasks), Counter(t.category for t in tasks))


if __name__ == "__main__":
    main()
