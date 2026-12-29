"""Three-table reporting tasks with cross-instance execution."""

import json
import random
import shutil
import sqlite3
import subprocess
from contextlib import closing

if __package__:
    from .tier_b import common, row, sample
else:
    from tier_b import common, row, sample
from eval.run_bird_minidev import build_messages

DOMAINS = """banks accounts transfers cents
wards patients doses milligrams
depots routes departures riders
leagues teams matches points
vendors tenants invoices dollars
warehouses shipments parcels grams
faculties courses examinations minutes
sites sensors observations volts
branches books loans days
agencies listings bids price
cinemas screenings bookings seats
divisions employees payslips wages
reefs transects sightings specimens
airports flights bags kilos
publishers journals papers citations
farms fields harvests tonnes
studios albums tracks streams
ports vessels voyages miles
parks trails hikes meters
galleries exhibits tours visitors
plants machines outages seconds
networks shows episodes downloads
clubs swimmers races laps
orchards trees pickings crates
mines shafts extractions ounces
labs cultures assays colonies
regions turbines readings watts
schools classes lessons attendance
shelters animals checkups weight
guilds artists commissions fees
resorts lifts rides passengers
districts wells samples salinity
crews engines callouts duration
archives boxes scans pages""".splitlines()


def hierarchy(domain):
    """Optional intermediate ownership levels, ordered from parent to child."""
    return {
        "banks": ["districts", "branches", "portfolios"],
        "wards": ["rooms"],
        "depots": ["operators", "fleets"],
        "leagues": ["divisions"],
        "vendors": ["regions", "resellers", "plans"],
        "warehouses": ["zones", "docks"],
        "faculties": ["departments", "programs"],
        "sites": ["buildings", "floors", "rooms"],
        "branches": ["shelves"],
        "agencies": ["offices", "agents"],
        "cinemas": ["auditoriums"],
        "divisions": ["departments", "teams", "positions"],
        "reefs": ["stations"],
        "publishers": ["imprints"],
        "farms": ["parcels", "plots"],
        "studios": ["labels", "artists"],
        "parks": ["districts", "sectors", "trailheads"],
        "plants": ["buildings", "workshops", "lines"],
        "networks": ["channels"],
        "regions": ["districts", "wind_farms"],
        "schools": ["grades"],
        "resorts": ["zones"],
        "archives": ["buildings", "rooms", "shelves"],
    }.get(domain.split()[0], [])


def task(domain, i):
    a, b, c, x = domain.split()
    levels = [a, *hierarchy(domain), b, c]
    fk = a + "_id"
    ddl = f"CREATE TABLE {a}(id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL);"
    joined = a
    for parent, child in zip(levels, levels[1:]):
        attrs = {
            b: ", active INTEGER NOT NULL CHECK(active IN (0,1))",
            c: f", recorded TEXT NOT NULL, {x} INTEGER",
        }.get(child, ", label TEXT NOT NULL")
        ddl += f"\nCREATE TABLE {child}(id INTEGER PRIMARY KEY, {parent}_id INTEGER NOT NULL REFERENCES {parent}(id){attrs});"
        joined += f" JOIN {child} ON {parent}.id={parent}_id"
    descendants = levels[1] + joined.split(f"={fk}", 1)[1]
    outer = joined.replace("JOIN", "LEFT JOIN")
    cid = c + ".id"
    scope, cond = [
        ("all records", "1"),
        (f"active {b}", "active=1"),
        ("records from 2025", "strftime('%Y',recorded)='2025'"),
        (f"{x} above 9", f"{x}>9"),
    ][i // 8]
    base = f"FROM {joined}" + (f" WHERE {cond}" if cond != "1" else "")
    q = f"Consider {scope}. "
    if i % 8 == 0:
        q += f"List each {a} name with at least two known {x} values and their sum, sorted by name."
        sql = f"SELECT name,SUM({x}) {base} GROUP BY name HAVING COUNT({x})>=2 ORDER BY name"
    elif i % 8 == 1:
        q += f"By represented {a} name, return name and fraction of {c} with known {x}, sorted by name."
        sql = f"SELECT name,CAST(COUNT({x}) AS REAL)/COUNT(*) {base} GROUP BY name ORDER BY name"
    elif i % 8 == 2:
        q += f"Give the two {a} names with highest non-null total {x} and the totals, descending then alphabetical."
        sql = f"SELECT name,SUM({x}) {base} GROUP BY name HAVING SUM({x}) IS NOT NULL ORDER BY 2 DESC,name LIMIT 2"
    elif i % 8 == 3:
        q += f"For every {a} return name, matching {c} count and total {x} (zero if missing), alphabetically."
        sql = f"SELECT name,COUNT({cid}),COALESCE(SUM({x}),0) FROM {outer} AND {cond} GROUP BY name ORDER BY name"
    elif i % 8 == 4:
        q += f"List name and latest {c} id per represented {a}, breaking date ties by smaller id. Sort by name."
        sql = f"WITH recent AS (SELECT name,{cid},ROW_NUMBER() OVER(PARTITION BY name ORDER BY recorded DESC,{cid}) AS pos {base}) SELECT name,id FROM recent WHERE pos=1 ORDER BY name"
    elif i % 8 == 5:
        q += f"List {c} ids and running total {x} within each {a} by date then id, treating missing as zero. Display by id."
        sql = f"SELECT {cid},SUM(COALESCE({x},0)) OVER(PARTITION BY name ORDER BY recorded,{cid}) {base} ORDER BY {cid}"
    elif i % 8 == 6:
        q += f"List {c} ids and competition ranks for descending {x} within each {a}, nulls last. Order by id."
        sql = f"SELECT {cid},RANK() OVER(PARTITION BY name ORDER BY {x} DESC) {base} ORDER BY {cid}"
    else:
        neg = "NOT " if i // 8 % 2 else ""
        q += f"List {a} names with {'no' if neg else 'at least one'} matching entry in {c}, alphabetically."
        sql = f"SELECT name FROM {a} WHERE {neg}EXISTS (SELECT 1 FROM {descendants} WHERE {fk}={a}.id AND {cond}) ORDER BY name"
    variant = DOMAINS.index(domain) % 3
    if variant == 1:
        q += " Include the first output column again as a text export key at the end."
        # Project a formatted key in the outermost SELECT.
        key_expr = cid if i % 8 in (5, 6) else "name"
        pos = sql.rindex("SELECT ") if i % 8 == 4 else 0
        end = sql.index(" FROM ", pos)
        sql = sql[:end] + f",printf('key-%s',{key_expr})" + sql[end:]
        q = q.replace(
            "again as a text export key", "prefixed with 'key-' as a text export key"
        )
    elif variant == 2:
        q += " Append the number of result rows before any limit to each row."
        pos = sql.rindex("SELECT ") if i % 8 == 4 else 0
        end = sql.index(" FROM ", pos)
        sql = sql[:end] + ",COUNT(*) OVER()" + sql[end:]
    return ddl, q, sql


def instance(domain, seed):
    a, b, c, _ = domain.split()
    rng = random.Random(seed + DOMAINS.index(domain) * 113)
    offset = seed * 100

    def insert(table, values):
        return (
            f"INSERT INTO {table} VALUES "
            + ",".join(map(str, values)).replace("None", "NULL")
            + ";\n"
        )

    return (
        insert(a, [(j, f"{rng.choice('ABCDEFG')}{j}-{seed}") for j in range(6)])
        + "".join(
            insert(level, [(j, (j + 1) % 5, f"{level}-{j}") for j in range(5)])
            for level in hierarchy(domain)
        )
        + insert(b, [(j, j // 2, j % 2) for j in range(10)])
        + insert(
            c,
            [
                (
                    offset + j,
                    j % 10,
                    f"{2024 + rng.randrange(2)}-07-{1 + j % 18:02}",
                    rng.choice([None, 5, 10, 10, 17, 23]),
                )
                for j in range(80)
            ],
        )
    )


def execute(script, query):
    cli = shutil.which("sqlite3", path="/opt/homebrew/opt/sqlite/bin") or shutil.which(
        "sqlite3"
    )
    if cli:
        return json.loads(
            subprocess.check_output(
                [cli, "-batch", "-bail", "-json", ":memory:"],
                input=script + query + ";\n",
                text=True,
            )
            or "[]"
        )
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(script)
        return db.execute(query).fetchall()


def verify(domain, ddl, query):
    left, right = [
        execute("PRAGMA foreign_keys=ON;\n" + ddl + "\n" + instance(domain, s), query)
        for s in (31, 87)
    ]
    assert left and right and left != right
    assert all(
        any(
            v is not None
            for r in rows
            for v in (r.values() if isinstance(r, dict) else r)
        )
        for rows in (left, right)
    )


def build(strict=False):
    splits = []
    for domains, n, old in zip(
        (DOMAINS[:30], DOMAINS[30:]), (720, 77), common.replay("sql_v5_r2")
    ):
        rows = sample(old, 480 if n == 720 else 51)
        for j in range(n):
            domain = domains[j % len(domains)]
            i = j // len(domains)
            ddl, q, sql = task(domain, i)
            verify(domain, ddl, sql)
            prompt = build_messages(
                ddl, q, "recorded is an ISO calendar date." if i >= 16 else ""
            )
            rows.append(
                row("reporting", domain.split()[0], i, prompt, f"```sql\n{sql}\n```")
            )
        splits.append(rows)
    return splits


if __name__ == "__main__":
    common.main("sql", build)
