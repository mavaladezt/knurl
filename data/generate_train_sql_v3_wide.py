"""Generate clean-room SQLite chat examples. Run with python data/generate_train_sql_v3_wide.py."""

import json
import random
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

DATA = Path(__file__).resolve().parent
OUTPUT = DATA / "train_sql_v3_wide.jsonl"
SEED = 31871
FORBIDDEN = set("""
california_schools card_games codebase_community debit_card_specializing
european_football_2 financial formula_1 student_club superhero
thrombosis_prediction toxicology
""".split())
SYSTEM = "Write one SQLite query in a single ```sql code block. Return only the requested columns in order. Qualify joined columns and quote special identifiers."


@dataclass(frozen=True)
class Domain:
    name: str
    site: str
    asset: str
    person: str
    event: str
    issue: str
    good: str
    total: str
    kinds: str
    capacity: int


DOMAINS = (
    Domain("freight_logistics", "terminal", "trailer", "dispatcher", "haul", "haul_claim", "Intact pallets", "Loaded pallets", "Flatbed Reefer Dry-van", 26),
    Domain("solar_microgrid", "array", "inverter", "technician", "power_log", "grid_fault", "Exported kWh", "Generated kWh", "String Central Hybrid", 900),
    Domain("library_circulation", "branch", "kiosk", "librarian", "checkout_shift", "kiosk_ticket", "Self-service loans", "Loan requests", "Lobby Mobile Desktop", 180),
    Domain("warehouse_robotics", "warehouse", "robot", "supervisor", "pick_run", "pick_error", "Correct picks", "Attempted picks", "Picker Sorter Stacker", 600),
    Domain("municipal_transit", "garage", "bus", "driver", "service_day", "bus_incident", "On-time stops", "Scheduled stops", "Electric Diesel Hybrid", 120),
    Domain("semiconductor_fab", "cleanroom", "stepper", "engineer", "wafer_run", "fab_defect", "Passing dies", "Tested dies", "DUV EUV Immersion", 1500),
    Domain("hotel_bookings", "hotel", "wing", "concierge", "night_audit", "guest_complaint", "Occupied rooms", "Available rooms", "Suite Standard Deluxe", 80),
    Domain("maritime_ports", "harbor", "crane", "operator", "lift_shift", "lift_delay", "Completed lifts", "Planned lifts", "Gantry Mobile Floating", 240),
    Domain("podcast_analytics", "studio", "podcast", "producer", "episode", "audio_report", "Full plays", "Started plays", "Comedy Science Culture", 9000),
    Domain("agricultural_sensors", "orchard", "probe", "agronomist", "sensor_log", "sensor_alert", "Valid readings", "Expected readings", "Moisture Light Temperature", 288),
    Domain("textile_weaving", "mill", "loom", "weaver", "weave_run", "fabric_flaw", "Usable metres", "Woven metres", "Jacquard Shuttle Rapier", 350),
    Domain("ski_resorts", "resort", "chairlift", "attendant", "lift_day", "lift_stop", "Operating minutes", "Scheduled minutes", "Quad Double Triple", 480),
)

REGIONS = ("North", "West", "East", "South")
PLACES = "Aspen Beacon Cedar Delta Elm Flint Grove Haven Indigo Juniper".split()
FIRST = "Ana Sam Luis Mei Zara Owen Jo Kira".split()
LAST = "Shah Kim Diaz Chen".split()


def quote(name, mark='"'):
    return mark + name.replace(mark, mark * 2) + mark


def build_db(db, d):
    """Populate a fresh connection and return executable, annotated DDL."""
    rng = random.Random(f"{SEED}/{d.name}")
    db.execute("PRAGMA foreign_keys = ON")
    ddl = []

    def key(table):
        return (table + " ID", "INTEGER PRIMARY KEY", "unique identifier")

    def ref(table):
        return (table + " ID", f"INTEGER NOT NULL REFERENCES {table}({quote(table+' ID')})", f"linked {table}")

    def table(name, columns, rows):
        lines = []
        for i, (field, spec, note) in enumerate(columns):
            value = next(row[i] for row in rows if row[i] is not None)
            comma = "," if i + 1 < len(columns) else ""
            lines.append(f"  {quote(field)} {spec}{comma} -- {note}, e.g. {value!r}")
        sql = f"CREATE TABLE {name} (\n" + "\n".join(lines) + "\n);"
        db.execute(sql)
        db.executemany(f"INSERT INTO {name} VALUES ({','.join('?' for _ in columns)})", rows)
        ddl.append(sql)

    s, a, p, e, i = d.site, d.asset, d.person, d.event, d.issue
    table(s, [
        key(s), (s+" Name", "TEXT UNIQUE", "public name"),
        ("Region-Code", "TEXT", "service region"), ("Opened (year)", "INTEGER", "first year"),
        ("Support ext.", "TEXT", "optional phone extension"),
    ], [(n, f"{PLACES[(n-1)%10]} {s.title()} {(n-1)//10+1}", REGIONS[n%4],
         rng.randint(1985, 2022), str(230+n) if n%5 else None) for n in range(1, 25)])
    table(a, [
        key(a), ref(s), (a+" Tag", "TEXT UNIQUE", "inventory tag"),
        ("Type/Class", "TEXT", "classification"), ("In-Service", "TEXT", "commission date"),
        ("Target (%)", "INTEGER", "minimum desired percentage"),
    ], [(n, (n-1)%21+1, f"{a[:3].upper()}-{100+n}", rng.choice(d.kinds.split()),
         f"202{n%5}-04-10", rng.choice([65, 75, 85, 95])) for n in range(1, 37)])
    table(p, [
        key(p), ("Full Name", "TEXT", "staff name"), ("Team-Code", "TEXT", "mobile team"),
        ("Start year", "INTEGER", "hiring year"), ("Lead?", "INTEGER", "1 for team leads"),
    ], [(n, FIRST[(n-1)%8]+" "+LAST[(n-1)//8], "ABC"[n%3], rng.randint(2005, 2024),
         int(n%4 == 0)) for n in range(1, 25)])
    events = []
    for n in range(1, 61):
        total = rng.randint(d.capacity//2, d.capacity) if n%17 else 0
        good = int(total * rng.uniform(.35, 1))
        events.append((n, (n-1)%27+1, rng.randint(1, 21),
                       str(date(2025, 1, 1)+timedelta(days=n-1)), good, total,
                       round(100*good/total, 1) if total else None,
                       rng.choice([None, "Reviewed", "Pending"])))
    table(e, [
        key(e), ref(a), ref(p), ("Log Date", "TEXT", "ISO calendar date"),
        (d.good, "INTEGER", "observed subset"), (d.total, "INTEGER", "base count"),
        ("Recorded (%)", "REAL", "rounded percentage, NULL for zero base"),
        ("Review Note", "TEXT", "optional status"),
    ], events)
    table(i, [
        key(i), ref(e), ("Severity (1-3)", "INTEGER", "3 is highest"),
        ("Resolution-min", "INTEGER", "minutes to resolve, NULL if open"),
        ("Follow-up?", "INTEGER", "1 if required"),
    ], [(n, rng.randint(1, 60), rng.randint(1, 3), rng.randint(5, 180) if n%3 else None,
         n%2) for n in range(1, 31)])
    db.commit()
    return "\n\n".join(ddl)


def queries(d, variant):
    """Yield family, category, question and query. All orderings break ties."""
    s, a, p, e, i = d.site, d.asset, d.person, d.event, d.issue
    sid, aid, pid, eid = [quote(t+" ID") for t in (s, a, p, e)]
    name, tag = quote(s+" Name"), quote(a+" Tag")
    good, total = quote(d.good), quote(d.total)
    rate = f"1.0 * e.{good} / NULLIF(e.{total}, 0)"
    ea = f"FROM {e} e INNER JOIN {a} a ON a.{aid} = e.{aid}"
    eas = f"{ea} INNER JOIN {s} s ON s.{sid} = a.{sid}"
    staff = f"INNER JOIN {p} p ON p.{pid} = e.{pid}"
    sites = f"FROM {s} s LEFT JOIN {a} a ON a.{sid} = s.{sid}"
    history = f"{sites} LEFT JOIN {e} e ON e.{aid} = a.{aid}"
    issues = f'LEFT JOIN {i} i ON i.{eid} = e.{eid}'
    k, threshold, region = (7, 60, "North") if variant else (4, 45, "West")
    field = total if variant else good
    measure = d.total if variant else d.good
    label, col = ("team code", 'p."Team-Code"') if variant else (f"{p} name", 'p."Full Name"')
    order = f"ORDER BY e.{eid}"
    ratio = f"{d.good} divided by {d.total}"
    per_asset = f'PARTITION BY e.{aid} ORDER BY e."Log Date", e.{eid}'

    kind = d.kinds.split()[variant]
    yield "class_count", "conditional", (
        f"For every {s}, return its name and number of {a} records classified as {kind}. "
        "Include sites with zero matches and sort by name."
    ), (
        f"""SELECT s.{name}, COUNT(a.{aid}) {sites} AND a."Type/Class" = '{kind}' """
        f"GROUP BY s.{name} ORDER BY s.{name}"
    )
    yield "staff_lookup", "join", f"List each {e} ID and its {label} in ID order.", (
        f"SELECT e.{eid}, {col} FROM {e} e {staff} {order}")
    yield "regional", "join", f"For {region} sites show {a} tag and {measure} per {e}, sorted by {e} ID.", (
        f"""SELECT a.{tag}, e.{field} {eas} WHERE s."Region-Code" = '{region}' {order}""")
    yield "roster", "join", f"Give {s} name, {label} and log date for each {region} {e} by {e} ID.", (
        f"""SELECT s.{name}, {col}, e."Log Date" {eas} {staff} WHERE s."Region-Code" = '{region}' {order}""")
    yield "inventory", "left_join", f"Show all {region} {s} names with their {a} tags, including sites with none. Sort by name then tag.", (
        f"""SELECT s.{name}, a.{tag} {sites} WHERE s."Region-Code" = '{region}' ORDER BY s.{name}, a.{tag}""")
    yield "coverage", "left_join", f"Return every {s} name and summed {measure}, using zero for missing activity. Sort by name.", (
        f"SELECT s.{name}, COALESCE(SUM(e.{field}), 0) {history} GROUP BY s.{name} ORDER BY s.{name}")
    yield "severity", "left_join", f"By {s} name, list each name and number of {i} records of severity at least {variant+2}, including zeros.", (
        f'SELECT s.{name}, COUNT(i."{i} ID") {history} {issues} AND i."Severity (1-3)" >= {variant+2} GROUP BY s.{name} ORDER BY s.{name}')
    yield "fraction", "ratio", f"For each {region} {e}, give ID and decimal ratio of {ratio}, NULL for zero base. Sort by ID.", (
        f"""SELECT e.{eid}, {rate} {eas} WHERE s."Region-Code" = '{region}' {order}""")
    yield "above_threshold", "ratio", f"List only {e} IDs where {ratio} exceeds {threshold}% before rounding, ascending.", (
        f"SELECT e.{eid} FROM {e} e WHERE {rate} > {threshold/100} {order}")
    yield "weighted", "ratio", f"Return {s} name and percentage of summed {d.good} over summed {d.total} for {region} sites with activity. Use NULL for zero base. Sort by name.", (
        f"""SELECT s.{name}, 100.0 * SUM(e.{good}) / NULLIF(SUM(e.{total}), 0) {eas} WHERE s."Region-Code" = '{region}' GROUP BY s.{name} ORDER BY s.{name}""")
    yield "target", "ratio", f"Show {a} tag and {label} for each {e} below its target percentage using unrounded {ratio}. Sort by {e} ID.", (
        f'SELECT a.{tag}, {col} {ea} {staff} WHERE 100.0 * e.{good} / NULLIF(e.{total}, 0) < a."Target (%)" {order}')
    yield "repeat", "group", f"For each {a} with at least {variant+2} logs show tag and total {measure}, ordered by tag.", (
        f"SELECT a.{tag}, SUM(e.{field}) {ea} GROUP BY a.{tag} HAVING COUNT(*) >= {variant+2} ORDER BY a.{tag}")
    yield "heavy", "group", f"List team codes and average {measure} for teams averaging above {d.capacity//5}. Sort by code.", (
        f'SELECT p."Team-Code", AVG(e.{field}) FROM {e} e {staff} GROUP BY p."Team-Code" HAVING AVG(e.{field}) > {d.capacity//5} ORDER BY p."Team-Code"')
    yield "global_mean", "subquery", f"Which {e} IDs have above-average {measure} across all records? Give just IDs ascending.", (
        f"SELECT e.{eid} FROM {e} e WHERE e.{field} > (SELECT AVG(x.{field}) FROM {e} x) {order}")
    yield "local_mean", "subquery", f"List {e} ID and {measure} when strictly above the mean for the same {a}. Sort by ID.", (
        f"SELECT e.{eid}, e.{field} FROM {e} e WHERE e.{field} > (SELECT AVG(x.{field}) FROM {e} x WHERE x.{aid} = e.{aid}) {order}")
    yield "missing", "subquery", f"Give only {region} {a} tags with no {e} records in alphabetical order.", (
        f"""SELECT a.{tag} FROM {a} a INNER JOIN {s} s ON s.{sid} = a.{sid} WHERE s."Region-Code" = '{region}' AND NOT EXISTS (SELECT 1 FROM {e} e WHERE e.{aid} = a.{aid}) ORDER BY a.{tag}""")
    yield "leaders", "cte", f"Using a CTE, show the top {k} {a} tags and their summed {measure}, largest first then tag ascending.", (
        f"WITH totals AS (SELECT a.{tag}, SUM(e.{field}) AS amount {ea} GROUP BY a.{tag}) SELECT {tag}, amount FROM totals ORDER BY amount DESC, {tag} LIMIT {k}")
    yield "latest", "window", f"For each logged {a} give tag and {measure} from its latest date (highest {e} ID breaks ties). Sort by tag.", (
        f'WITH recent AS (SELECT a.{tag}, e.{field}, ROW_NUMBER() OVER (PARTITION BY e.{aid} ORDER BY e."Log Date" DESC, e.{eid} DESC) AS rn {ea}) SELECT {tag}, {field} FROM recent WHERE rn = 1 ORDER BY {tag}')
    yield "ranking", "window", f"Show {e} ID and rank by decreasing {measure} within each region. Ties share rank with gaps. Sort by ID.", (
        f'SELECT e.{eid}, RANK() OVER (PARTITION BY s."Region-Code" ORDER BY e.{field} DESC) {eas} {order}')
    yield "prior", "window", f"Return {e} ID and previous {measure} for that {a} in date then ID sequence, NULL on first entry. Display by ID.", (
        f"SELECT e.{eid}, LAG(e.{field}) OVER ({per_asset}) FROM {e} e {order}")
    yield "conditional", "conditional", f"For each {a} with logs show tag and count of logs with recorded percentage at least {threshold}, including zero counts. Sort by tag.", (
        f'SELECT a.{tag}, SUM(CASE WHEN e."Recorded (%)" >= {threshold} THEN 1 ELSE 0 END) {ea} GROUP BY a.{tag} ORDER BY a.{tag}')
    yield "status", "nulls", f"List {region} {e} IDs and review notes in ID order. Substitute 'Unmarked' for absent notes.", (
        f"""SELECT e.{eid}, COALESCE(e."Review Note", 'Unmarked') {eas} WHERE s."Region-Code" = '{region}' {order}""")
    yield "zero_base", "nulls", f"Give {label} and {a} tag per {e} with missing recorded percentage, sorted by {e} ID.", (
        f'SELECT {col}, a.{tag} {ea} {staff} WHERE e."Recorded (%)" IS NULL {order}')
    yield "open", "nulls", f"For each unresolved {i}, list its ID and the related {label} by {i} ID.", (
        f'SELECT i."{i} ID", {col} FROM {i} i INNER JOIN {e} e ON e.{eid} = i.{eid} {staff} WHERE i."Resolution-min" IS NULL ORDER BY i."{i} ID"')
    yield "best", "top_k", f"Show only the {label} for the {k} highest {measure} records. Keep duplicates, highest first then {e} ID ascending.", (
        f"SELECT {col} FROM {e} e {staff} ORDER BY e.{field} DESC, e.{eid} LIMIT {k}")
    yield "top_rate", "top_k", f"Give {s} name and {a} tag for the top {k} logs by unrounded {ratio}. Skip zero bases, sort descending then {e} ID ascending.", (
        f"SELECT s.{name}, a.{tag} {eas} WHERE e.{total} > 0 ORDER BY {rate} DESC, e.{eid} LIMIT {k}")


def normalize(text):
    return " ".join(text.casefold().translate(str.maketrans("", "", '"`[];')).split())


TABLE = re.compile(r'CREATE\s+(?:(?:TEMP(?:ORARY)?|VIRTUAL)\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?["`\[]?(\w+)', re.I)


def exclusions():
    blocked = set(FORBIDDEN)
    for version in (1, 2):
        with (DATA / f"eval_sql_v{version}.jsonl").open() as source:
            for line in source:
                row = json.loads(line)
                for case in [row, *row.get("extra_cases", [])]:
                    blocked.update(t.casefold() for t in TABLE.findall(case["setup_sql"]))
                    for key in ("task_id", "description", "broken_code", "reference_solution", "db_domain"):
                        if case.get(key):
                            blocked.add(normalize(case[key]))
    return blocked


def check(row, blocked):
    _, user, assistant = row["messages"]
    _, question = user["content"].split("\n\nQuestion: ")
    sql = assistant["content"].removeprefix("```sql\n").removesuffix("\n```")
    values = [row["task_id"], row["db_domain"], question, sql, *TABLE.findall(user["content"])]
    overlap = blocked.intersection(map(normalize, values))
    if overlap or any(word in json.dumps(row).casefold() for word in FORBIDDEN):
        raise ValueError(f"Contamination in {row['task_id']}: {overlap}")


def generate():
    blocked = exclusions()
    rows = []
    seen = set()
    for d in DOMAINS:
        with closing(sqlite3.connect(":memory:")) as db:
            ddl = build_db(db, d)
            for variant in range(2):
                for family, category, question, sql in queries(d, variant):
                    task = f"wide_{d.name}_{family}_{variant}"
                    sql = sql.replace('"', '`') if variant else sql
                    if normalize(sql) in seen:
                        raise ValueError(f"Duplicate SQL for {task}")
                    seen.add(normalize(sql))
                    difficulty = "hard" if category in ("window", "cte", "subquery", "ratio") else "medium"
                    row = dict(task_id=task, family_id=family, db_domain=d.name,
                               category=category, difficulty=difficulty, messages=[
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": f"-- SQLite schema:\n{ddl}\n\nQuestion: {question}"},
                        {"role": "assistant", "content": f"```sql\n{sql};\n```"},
                    ])
                    check(row, blocked)
                    db.execute("PRAGMA reverse_unordered_selects = OFF")
                    results = db.execute(sql).fetchall()
                    db.execute("PRAGMA reverse_unordered_selects = ON")
                    if not results or results != db.execute(sql).fetchall():
                        raise ValueError(f"Empty or unstable results for {task}")
                    rows.append(row)
    random.Random(SEED).shuffle(rows)
    return rows


if __name__ == "__main__":
    examples = generate()
    with OUTPUT.open("w", encoding="utf-8") as out:
        for example in examples:
            print(json.dumps(example, ensure_ascii=False), file=out)
    print(f"Verified {len(examples)} queries across {len(DOMAINS)} databases. Wrote {OUTPUT}")
