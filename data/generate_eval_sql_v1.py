"""Build the SQLite evaluation split and live-check both sides of each repair."""

import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

DATA = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA.parent))
from verifier.sql_sandbox import SqlTask, load_sql_rewards_config, verify_sql_candidate

CTE, WIN, JOIN, JSON, UPSERT, MIG = CATEGORIES = (
    "ctes_recursion",
    "window_functions",
    "joins_nulls_agg",
    "json_text_dates",
    "upsert_returning",
    "migrations_indexes",
)


def table(name, columns, rows):
    def literal(v):
        if v is None:
            return "NULL"
        if isinstance(v, str):
            return "'" + v.replace("'", "''") + "'"
        return str(v)

    values = ", ".join("(" + ",".join(map(literal, row)) + ")" for row in rows)
    return (
        f"CREATE TABLE {name}({columns}) STRICT;\nINSERT INTO {name} VALUES {values};\n"
    )


def task(
    category,
    family,
    setups,
    prompt,
    sql,
    fault,
    *,
    verify="",
    probes=(),
    index="",
    variant=None,
    returning=None,
):
    """Materialize typed rows on fresh fixtures before replay through the sandbox."""
    split = "eval" if variant is None else "train"
    suffix = "" if variant is None else f"_{variant:02}"
    name = f"sql_{split}_{family}{suffix}"
    good, bad = fault
    if good not in sql:
        raise ValueError((name, fault))
    cases = []
    for setup in setups:
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("PRAGMA foreign_keys=ON")
            db.executescript(setup)
            if returning:
                result = db.execute(sql).fetchall()
                if (
                    sorted(result) != sorted(db.execute(returning).fetchall())
                    or not result
                ):
                    raise ValueError(f"{name}: incorrect RETURNING rows")
            elif verify:
                db.executescript(sql)
            cur = db.execute(verify or sql)
            width = len(cur.description)
            cases.append({"setup_sql": setup, "expected_rows": list(map(list, cur))})
    if len(cases) < 2 or any(
        c["setup_sql"] == cases[0]["setup_sql"]
        or c["expected_rows"] == cases[0]["expected_rows"]
        for c in cases[1:]
    ):
        raise ValueError(f"{name}: ineffective extra case")
    return SqlTask(
        task_id=name,
        category=category,
        error_code=family,
        description=prompt,
        kind="migration" if verify else "query",
        reference_solution=sql,
        broken_code=sql.replace(good, bad, 1),
        verify_sql=verify,
        assertions=list(probes),
        require_index=bool(index),
        index_sql=index,
        require_strict_tables=True,
        forbid_select_star=True,
        expected_columns=width,
        extra_cases=cases[1:],
        **cases[0],
    )


def save(tasks, split, variants):
    counts = Counter(t.category for t in tasks)
    families = Counter((t.category, t.error_code) for t in tasks)
    if counts != {c: 10 * variants for c in CATEGORIES} or set(families.values()) != {
        variants
    }:
        raise ValueError((counts, families))
    for field in ("task_id", "broken_code", "reference_solution", "description"):
        if len({getattr(t, field) for t in tasks}) != len(tasks):
            raise ValueError(f"Duplicate {field}")
    config = load_sql_rewards_config()
    for t in tasks:
        for correct, code in [(True, t.reference_solution), (False, t.broken_code)]:
            r = verify_sql_candidate(t, code, rewards_config=config, is_raw_code=True)
            if (
                r.infra_error
                or r.anti_cheat_triggered
                or not r.format_valid
                or (r.compile_pass and r.tests_pass) != correct
                or (correct and not r.strict_clean)
            ):
                raise ValueError(r)
            if not correct:
                t.compiler_error = r.check_stderr or r.test_output
    path = DATA / f"{split}_sql_v1.jsonl"
    path.write_text(
        "".join(json.dumps(t.to_dict()) + "\n" for t in tasks), encoding="utf8"
    )
    print(
        path.name,
        len(families),
        "families,",
        len(tasks),
        "clean references and rejected broken candidates",
        dict(counts),
    )


def queries():
    routes = [
        table("routes", "src INTEGER,dst INTEGER,cost INTEGER", rows)
        for rows in [
            [
                (1, 2, 3),
                (1, 3, 7),
                (2, 3, 1),
                (3, 1, 2),
                (3, 4, 2),
                (4, 4, 1),
                (9, 8, 8),
            ],
            [
                (1, 5, 8),
                (5, 6, 2),
                (6, 5, 3),
                (1, 6, 1),
                (6, 7, 4),
                (7, 8, 2),
                (8, 1, 1),
                (9, 10, 4),
            ],
        ]
    ]
    walk = """WITH RECURSIVE paths(node,trail,hops,fare) AS (
 VALUES(1,',1,',0,0)
 UNION ALL
 SELECT dst,trail||dst||',',hops+1,fare+cost FROM paths JOIN routes ON src=node
 WHERE instr(trail,','||dst||',')=0
)
"""
    for family, goal, projection, tail, fault in [
        ("reach", "each reachable node once", "DISTINCT node", "", ("DISTINCT ", "")),
        (
            "fares",
            "node and minimum fare",
            "node,min(fare)",
            "GROUP BY node",
            ("min(", "max("),
        ),
        (
            "longest",
            "node and maximum hops",
            "node,max(hops)",
            "GROUP BY node",
            ("max(", "min("),
        ),
        (
            "multiplicity",
            "node and path count",
            "node,count(*)",
            "GROUP BY node",
            ("count(*)", "count(DISTINCT node)"),
        ),
        (
            "itineraries",
            "node and comma-delimited trail including outer commas",
            "node,trail",
            "",
            ("trail||dst", "trail||src"),
        ),
        (
            "budget",
            "node and fare for every path costing at most 6",
            "node,fare",
            "WHERE fare<=6",
            ("<=6", "<6"),
        ),
        (
            "via",
            "node and hops for paths of at least two edges",
            "node,hops",
            "WHERE hops>=2",
            (">=2", ">2"),
        ),
        (
            "terminals",
            "node and fare for paths with no unvisited outgoing neighbor",
            "node,fare",
            "WHERE NOT EXISTS(SELECT 1 FROM routes WHERE src=node AND instr(trail,','||dst||',')=0)",
            ("NOT EXISTS", "EXISTS"),
        ),
        (
            "layers",
            "hop count and number of distinct endpoints per depth",
            "hops,count(DISTINCT node)",
            "GROUP BY hops",
            ("count(DISTINCT node)", "sum(node)"),
        ),
        (
            "spend",
            "hop count and sum of fares per depth",
            "hops,sum(fare)",
            "GROUP BY hops",
            ("sum(fare)", "max(fare)"),
        ),
    ]:
        order = "1,2" if "," in projection else "1"
        yield task(
            CTE,
            family,
            routes,
            f"Follow directed simple paths from 1 including the zero-edge path. Never revisit a node. Return {goal}, sorted by all output columns ascending.",
            walk + f"SELECT {projection} FROM paths {tail} ORDER BY {order}",
            fault,
        )

    scores = [
        table("rounds", "id INTEGER PRIMARY KEY,team TEXT,points INTEGER", rows)
        for rows in [
            [(1, "A", 5), (2, "B", 2), (3, "A", 5), (4, "A", 1), (5, "B", 8)],
            [
                (7, "B", -2),
                (8, "B", 4),
                (9, "C", 3),
                (10, "B", 4),
                (11, "C", 1),
                (12, "B", 9),
            ],
        ]
    ]
    for family, goal, fn, order, fault in [
        (
            "places",
            "sequential position by descending points then id",
            "row_number()",
            "points DESC,id",
            ("DESC", "ASC"),
        ),
        (
            "podium",
            "dense rank by descending points",
            "dense_rank()",
            "points DESC",
            ("dense_rank", "rank"),
        ),
        (
            "running",
            "cumulative points through this row",
            "sum(points)",
            "id",
            ("sum", "avg"),
        ),
        ("prev", "previous points or NULL", "lag(points)", "id", ("lag", "lead")),
        ("next", "next points or zero", "lead(points,1,0)", "id", (",1,0", ",2,0")),
        (
            "smooth",
            "mean of this and preceding row",
            "avg(points)",
            "id ROWS 1 PRECEDING",
            ("1 PRECEDING", "2 PRECEDING"),
        ),
        (
            "finish",
            "final points",
            "last_value(points)",
            "id ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING",
            ("UNBOUNDED FOLLOWING", "CURRENT ROW"),
        ),
        (
            "peer_sum",
            "sum of all points at or below current score",
            "sum(points)",
            "points RANGE UNBOUNDED PRECEDING",
            ("RANGE", "ROWS"),
        ),
        (
            "remaining",
            "number of later rounds",
            "count(*)",
            "id ROWS BETWEEN 1 FOLLOWING AND UNBOUNDED FOLLOWING",
            ("1 FOLLOWING", "CURRENT ROW"),
        ),
        (
            "first_gap",
            "difference from first points",
            "points-first_value(points)",
            "id",
            ("first_value", "last_value"),
        ),
    ]:
        yield task(
            WIN,
            family,
            scores,
            f"Return id and {goal} within each team (chronological by id unless specified). Output by id.",
            f"SELECT id,{fn} OVER(PARTITION BY team ORDER BY {order}) FROM rounds ORDER BY id",
            fault,
        )

    bills = [
        table("clients", "id INTEGER PRIMARY KEY", [(k,), (k + 1,), (k + 2,), (k + 3,)])
        + table(
            "bills",
            "cid INTEGER,amount INTEGER,paid INTEGER",
            [
                (k, 5, 1),
                (k, 5, 0),
                (k, -2, 1),
                (k + 1, None, 1),
                (k + 2, k, 0),
                (None, 3, 1),
            ],
        )
        for k in (1, 17)
    ]
    for family, goal, expr, tail, fault in [
        (
            "absent",
            "only clients without bills",
            "",
            "HAVING count(cid)=0",
            ("count(cid)=0", "id NOT IN (SELECT cid FROM bills)"),
        ),
        (
            "paid",
            "paid bill count",
            ",count(cid) FILTER(WHERE paid=1)",
            "",
            ("paid=1", "paid=0"),
        ),
        (
            "balance",
            "total amount defaulting to zero",
            ",coalesce(sum(amount),0)",
            "",
            (",0)", ",NULL)"),
        ),
        (
            "unknown",
            "count of bills with missing amounts",
            ",count(cid) FILTER(WHERE amount IS NULL)",
            "",
            ("count(cid)", "count(*)"),
        ),
        (
            "repeat",
            "only clients with multiple bills",
            "",
            "HAVING count(cid)>1",
            (">1", ">0"),
        ),
        (
            "distinct_cost",
            "distinct non-null amount count",
            ",count(DISTINCT amount)",
            "",
            ("DISTINCT ", ""),
        ),
        (
            "open_sum",
            "unpaid sum default zero",
            ",coalesce(sum(amount) FILTER(WHERE paid=0),0)",
            "",
            ("paid=0", "paid=1"),
        ),
        (
            "floor_bill",
            "minimum amount ignoring NULLs",
            ",min(amount)",
            "",
            ("min", "max"),
        ),
        (
            "paid_only",
            "only clients with bills and all paid",
            "",
            "HAVING min(paid)=1",
            ("min", "max"),
        ),
        (
            "missing_bill",
            "only clients with no known amounts",
            "",
            "HAVING count(amount)=0",
            ("count(amount)", "count(cid)"),
        ),
    ]:
        yield task(
            JOIN,
            family,
            bills,
            f"List client id in ascending order. Report {goal}."
            + (" Include all clients." if expr else ""),
            f"SELECT id{expr} FROM clients LEFT JOIN bills ON cid=id GROUP BY id {tail} ORDER BY id",
            fault,
        )

    docs = [
        table(
            "parcels",
            "id INTEGER PRIMARY KEY,stamp TEXT,doc TEXT",
            [
                (
                    k,
                    date,
                    json.dumps({"items": [3, k, 3], "city": " Lima ", "days": k}),
                ),
                (k + 1, "2023-12-31", '{"items":[],"days":2}'),
                (k + 2, "2024-03-01", '{"items":[-1,4],"city":null,"days":0}'),
            ],
        )
        for k, date in [(1, "2024-02-28"), (12, "2025-01-31")]
    ]
    for family, goal, expr, fault in [
        (
            "city",
            "trimmed uppercase city or ?",
            "coalesce(upper(trim(json_extract(doc,'$.city'))),'?')",
            ("upper", "lower"),
        ),
        (
            "tail_item",
            "last item or NULL",
            "json_extract(doc,'$.items[#-1]')",
            ("#-1", "1"),
        ),
        ("packing", "item count", "json_array_length(doc,'$.items')", ("$.items", "$")),
        (
            "contents",
            "sum of item values or zero",
            "(SELECT coalesce(sum(value),0) FROM json_each(doc,'$.items'))",
            ("sum", "count"),
        ),
        (
            "sorted_items",
            "ascending JSON array of items retaining duplicates",
            "(SELECT json_group_array(value ORDER BY value) FROM json_each(doc,'$.items'))",
            ("ORDER BY value", "ORDER BY key"),
        ),
        (
            "eta",
            "date after adding doc.days calendar days",
            "date(stamp,'+'||json_extract(doc,'$.days')||' days')",
            (" days", " months"),
        ),
        (
            "month_end",
            "last date of stamp month",
            "date(stamp,'start of month','+1 month','-1 day')",
            ("'-1 day'", "'+1 day'"),
        ),
        (
            "ordinal",
            "integer day of year",
            "CAST(strftime('%j',stamp) AS INTEGER)",
            ("%j", "%d"),
        ),
        (
            "iso_week",
            "ISO week-year and week as YYYY-Www",
            "strftime('%G-W%V',stamp)",
            ("%V", "%W"),
        ),
        (
            "missing_city",
            "1 if city key absent else 0",
            "json_type(doc,'$.city') IS NULL",
            ("json_type", "json_extract"),
        ),
    ]:
        yield task(
            JSON,
            family,
            docs,
            f"Return parcel id and {goal} ordered by id.",
            f"SELECT id,{expr} FROM parcels ORDER BY id",
            fault,
        )


def writes():
    for family, goal, expr in [
        ("stock", "add the delivery", "qty+excluded.qty"),
        ("peak", "keep the larger quantity", "max(qty,excluded.qty)"),
        ("low", "keep the smaller quantity", "min(qty,excluded.qty)"),
        ("reserve", "subtract delivery with floor zero", "max(0,qty-excluded.qty)"),
        ("double", "double existing stock then add delivery", "2*qty+excluded.qty"),
        ("mean", "take integer mean", "(qty+excluded.qty)/2"),
        ("limit_stock", "add with cap 10", "min(10,qty+excluded.qty)"),
        ("distance", "store absolute difference", "abs(qty-excluded.qty)"),
        ("scale", "multiply quantities", "qty*excluded.qty"),
        ("remainder", "take existing modulo incoming", "qty%excluded.qty"),
    ]:
        cols = "sku TEXT PRIMARY KEY,qty INTEGER NOT NULL"
        fixtures = [
            table("stock", cols, [("x", n), ("y", 2), ("z", 8)])
            + table("delivery", cols, [("x", 4), ("y", 7), ("w", n + 2)])
            for n in (9, 3)
        ]
        yield task(
            UPSERT,
            family,
            fixtures,
            f"Upsert delivery into stock by sku. Insert new rows unchanged. On conflict {goal}. Use RETURNING sku,qty for affected rows.",
            f"""INSERT INTO stock(sku,qty) SELECT sku,qty FROM delivery WHERE true
ON CONFLICT(sku) DO UPDATE SET qty={expr} RETURNING sku,qty""",
            ("excluded.qty", "qty"),
            verify="SELECT sku,qty FROM stock ORDER BY sku",
            returning="SELECT sku,qty FROM stock WHERE sku IN (SELECT sku FROM delivery)",
        )

    cols = "id INTEGER PRIMARY KEY,tag TEXT,units INTEGER,depot INTEGER"
    fixtures = [
        table("depots", "id INTEGER PRIMARY KEY", [(1,), (2,)])
        + table("lots", cols, [(1, "Ax", 5, 1), (2, "By", n, 2), (3, "Cz", 6, 1)])
        for n in (7, 9)
    ]
    for family, clause, values, error in [
        (
            "owner_fk",
            "FOREIGN KEY(depot) REFERENCES depots(id)",
            "'Dx',5,99",
            "FOREIGN KEY",
        ),
        ("positive", "CHECK(units>0)", "'Dx',0,1", "CHECK"),
        ("bounded", "CHECK(units BETWEEN 1 AND 10)", "'Dx',11,1", "CHECK"),
        ("unique_tag", "UNIQUE(tag)", "'Ax',6,2", "UNIQUE"),
        ("pair", "UNIQUE(depot,units)", "'Dx',5,1", "UNIQUE"),
        ("tag_length", "CHECK(length(tag)=2)", "'D',7,1", "CHECK"),
    ]:
        sql = f"""CREATE TABLE revised({cols},{clause}) STRICT;
INSERT INTO revised SELECT id,tag,units,depot FROM lots;
DROP TABLE lots;
ALTER TABLE revised RENAME TO lots;"""
        yield task(
            MIG,
            family,
            fixtures,
            f"Preserve all data and columns. Rebuild lots adding {clause}.",
            sql,
            (
                clause,
                {
                    "owner_fk": "CHECK(depot>0)",
                    "positive": "CHECK(units>=0)",
                    "bounded": "CHECK(units>=1)",
                    "unique_tag": "UNIQUE(tag,depot)",
                    "pair": "UNIQUE(depot,units,tag)",
                    "tag_length": "CHECK(length(tag)<=2)",
                }[family],
            ),
            verify="SELECT id,tag,units,depot FROM lots ORDER BY id",
            probes=[
                {"sql": f"INSERT INTO lots VALUES(4,{values})", "expect_error": error},
                {
                    "sql": "SELECT id FROM depots ORDER BY id",
                    "expected_rows": [[1], [2]],
                },
            ],
        )
    for family, keys, wrong, where in [
        ("lookup", "units", "tag", "units=5"),
        ("folded", "lower(tag)", "units", "lower(tag)='ax'"),
        ("range_scan", "depot,units", "tag,units", "depot=1 AND units>=5"),
        ("partial", "tag", "tag", "units>0 AND tag='Ax'"),
    ]:
        plan = "SELECT id FROM lots WHERE " + where
        partial = family == "partial"
        predicate = " WHERE units>0" if partial else ""
        fault = ("units>0", "units<0") if partial else (f"({keys})", f"({wrong})")
        yield task(
            MIG,
            family,
            fixtures,
            f"Keep all rows and add an index on lots for {plan}. Use index definition ({keys}){predicate}.",
            f"CREATE INDEX lot_search ON lots({keys}){predicate}",
            fault,
            verify="SELECT id,tag,units,depot FROM lots ORDER BY id",
            index=plan,
            probes=["SELECT count(*)=1 FROM pragma_index_list('lots') WHERE partial=1"]
            if partial
            else [],
        )


if __name__ == "__main__":
    save([*queries(), *writes()], "eval", 1)
