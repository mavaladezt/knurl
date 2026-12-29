"""Generate 20 parameterized fixtures per repair family and audit split isolation."""

import json
import re

if __package__:
    from .generate_eval_sql_v1 import (
        CTE,
        DATA,
        JOIN,
        JSON,
        MIG,
        UPSERT,
        WIN,
        SqlTask,
        save,
        table,
        task,
    )
else:
    from generate_eval_sql_v1 import (
        CTE,
        DATA,
        JOIN,
        JSON,
        MIG,
        UPSERT,
        WIN,
        SqlTask,
        save,
        table,
        task,
    )


def sequences(n):
    n += 2
    fixtures = [
        table(
            "contracts",
            "ref INTEGER PRIMARY KEY,term INTEGER,rate INTEGER,step INTEGER",
            [
                (k, n + 2, 3 + k, 2),
                (k + 1, n - 1, 4, 1),
                (k + 2, 0, 9, 3),
                (k + 3, n + 4 + k, 2, 4),
            ],
        )
        for k in (1, 6)
    ]
    cte = f"""WITH RECURSIVE schedule(ref,m,term,charge,step) AS (
 SELECT ref,1,term,rate,step FROM contracts WHERE term>0
 UNION ALL
 SELECT ref,m+1,term,charge+step,step FROM schedule WHERE m<term AND m<{n}
)
"""
    for name, goal, expr, tail, fault in [
        (
            "invoice",
            "month and charge for every month",
            "m,charge",
            "",
            ("charge+step", "charge"),
        ),
        (
            "lifetime",
            "sum of charges",
            "sum(charge)",
            "GROUP BY ref",
            ("m<term", "m<=term"),
        ),
        (
            "odd_month",
            "odd month numbers and charges",
            "m,charge",
            "WHERE m%2=1",
            ("%2=1", "%2=0"),
        ),
        (
            "closing",
            "last included month and its charge",
            "max(m),max(charge)",
            "GROUP BY ref",
            ("max(charge)", "min(charge)"),
        ),
        (
            "weighted",
            "sum of month times charge",
            "sum(m*charge)",
            "GROUP BY ref",
            ("m*charge", "m+charge"),
        ),
        (
            "discount",
            "months with charge above 4 and their charges",
            "m,charge",
            "WHERE charge>4",
            ("charge>4", "charge>=4"),
        ),
        (
            "average_fee",
            "number of months and mean monthly charge",
            "count(*),avg(charge)",
            "GROUP BY ref",
            ("avg(charge)", "sum(charge)/count(*)"),
        ),
        (
            "span",
            "last minus first charge",
            "max(charge)-min(charge)",
            "GROUP BY ref",
            ("-min(charge)", "+min(charge)"),
        ),
        (
            "first_high",
            "first month whose charge exceeds 5, omitting contracts without one",
            "min(m)",
            "WHERE charge>5 GROUP BY ref",
            ("min(m)", "max(m)"),
        ),
        (
            "even_total",
            "sum of charges in even months, omitting contracts without one",
            "sum(charge)",
            "WHERE m%2=0 GROUP BY ref",
            ("m%2=0", "m%2=1"),
        ),
    ]:
        yield task(
            CTE,
            name,
            fixtures,
            f"Expand each contract recursively for months 1 through min(term,{n}). Month 1 costs rate and each next charge increases by step. Return ref and {goal}, sorted by ref then second column.",
            cte + f"SELECT ref,{expr} FROM schedule {tail} ORDER BY ref,2",
            fault,
            variant=n - 2,
        )


def windows(n):
    fixtures = [
        table(
            "samples",
            "seq INTEGER PRIMARY KEY,channel INTEGER,reading INTEGER,epoch INTEGER",
            [
                (i + k + n, i % 2, (v * k + n) % 13, n + i - 2 - n % 2)
                for i, v in enumerate(
                    [99, 90, 6, 5, 6, 2, 1, 5, 9, 8, 1, 3]
                    + [(n + j * k) % 11 for j in range((n + k) % 6)]
                )
            ],
        )
        for k in (1, 15)
    ]
    for name, goal, fn, order, fault in [
        (
            "tiles",
            "tercile number by reading then seq",
            "ntile(3)",
            "reading,seq",
            ("ntile(3)", "ntile(2)"),
        ),
        (
            "percent",
            "percent_rank by reading",
            "percent_rank()",
            "reading",
            ("percent_rank", "cume_dist"),
        ),
        (
            "cdf",
            "cumulative distribution by descending reading",
            "cume_dist()",
            "reading DESC NULLS LAST",
            ("reading DESC NULLS LAST)", "reading DESC NULLS LAST,seq)"),
        ),
        (
            "runner",
            "second chronological reading so far or NULL",
            "nth_value(reading,2)",
            "seq",
            ("reading,2", "reading,1"),
        ),
        (
            "lag_delta",
            "change from two samples back or NULL",
            "reading-lag(reading,2)",
            "seq",
            ("lag(reading,2)", "lag(reading,1)"),
        ),
        (
            "future_delta",
            "this reading minus next or NULL",
            "reading-lead(reading)",
            "seq",
            ("lead(reading)", "lag(reading)"),
        ),
        (
            "local_peak",
            "maximum across previous, current and next",
            "max(reading)",
            "seq ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING",
            ("1 FOLLOWING", "CURRENT ROW"),
        ),
        (
            "other_sum",
            "sum over all other samples",
            "sum(reading)",
            "seq ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING EXCLUDE CURRENT ROW",
            (" EXCLUDE CURRENT ROW", ""),
        ),
        (
            "peer_count",
            "size of current reading peer group",
            "count(*)",
            "reading GROUPS CURRENT ROW",
            ("GROUPS", "ROWS"),
        ),
        (
            "serial",
            "row number newest first",
            "row_number()",
            "seq DESC",
            ("seq DESC", "seq ASC"),
        ),
    ]:
        yield task(
            WIN,
            name,
            fixtures,
            f"Filter to epoch >= {n} before windowing. Return channel, seq and {goal} within channel. Chronology follows seq. Sort by channel then seq.",
            f"SELECT channel,seq,{fn} OVER(PARTITION BY channel ORDER BY {order}) FROM samples WHERE epoch>={n} ORDER BY channel,seq",
            fault,
            variant=n,
        )


def aggregates(n):
    fixtures = [
        table(
            "hubs",
            "code INTEGER PRIMARY KEY,zone INTEGER",
            [(k + i, n + i - 1) for i in range(5 + k % 3)],
        )
        + table(
            "loads",
            "hub INTEGER,kg INTEGER,fragile INTEGER,fee INTEGER",
            [
                (k, 50, 1, 3),
                (k + 1, 4, 1, 7),
                (k + 1, 8 + n, 0, k),
                (k + 1, 4, 1, None),
                (k + 2, None, 0, 2),
                (k + 3, k, None, n),
                (None, 6, 1, 2),
            ],
        )
        for k in (1 + n, 14 + n)
    ]
    for name, goal, expr, tail, fault in [
        (
            "freight",
            "sum of kg times fee, treating missing fees as 1 and empty sums as 0",
            "coalesce(sum(kg*coalesce(fee,1)),0)",
            "",
            ("fee,1", "fee,0"),
        ),
        (
            "unpriced",
            "count of actual loads missing a fee",
            "count(hub) FILTER(WHERE fee IS NULL)",
            "",
            ("count(hub)", "count(*)"),
        ),
        (
            "heavy",
            "total kg only for hubs totaling at least 10 kg",
            "sum(kg)",
            "HAVING sum(kg)>=10",
            (">=10", "<10"),
        ),
        (
            "fallback",
            "mean kg counting missing weights as zero",
            "avg(coalesce(kg,0))",
            "",
            ("avg(coalesce(kg,0))", "avg(kg)"),
        ),
        (
            "fragile",
            "maximum fee on fragile=1 loads or -1",
            "coalesce(max(fee) FILTER(WHERE fragile=1),-1)",
            "",
            ("fragile=1", "fragile=0"),
        ),
        (
            "mix",
            "distinct kg count only where both fragile flags 0 and 1 occur",
            "count(DISTINCT kg)",
            "HAVING count(DISTINCT fragile)=2",
            ("DISTINCT kg", "kg"),
        ),
        (
            "spread",
            "range of known fees or NULL",
            "max(fee)-min(fee)",
            "",
            ("max(fee)-", "max(fee)+"),
        ),
        (
            "no_fragile",
            "load count only for hubs without fragile=1 loads",
            "count(hub)",
            "HAVING count(*) FILTER(WHERE fragile=1)=0",
            ("=0", ">0"),
        ),
        (
            "unknown_flag",
            "sum of fees for unknown fragile flags or zero",
            "coalesce(sum(fee) FILTER(WHERE fragile IS NULL),0)",
            "",
            ("IS NULL", "=NULL"),
        ),
        (
            "no_load",
            "zone only for hubs without loads",
            "zone",
            "HAVING count(hub)=0",
            ("count(hub)=0", "code NOT IN (SELECT hub FROM loads)"),
        ),
    ]:
        yield task(
            JOIN,
            name,
            fixtures,
            f"For hubs in zone >= {n}, including empty hubs unless filtered, list code and {goal}. Sort by code.",
            f"SELECT code,{expr} FROM hubs LEFT JOIN loads ON hub=code WHERE zone>={n} GROUP BY code,zone {tail} ORDER BY code",
            fault,
            variant=n,
        )


def logs(n):
    fixtures = [
        table(
            "logs",
            "event INTEGER PRIMARY KEY,revision INTEGER,ts TEXT,payload TEXT,agent TEXT",
            [
                (k, n - 1, "2024-04-01", "{}", "Old"),
                (
                    k + 1,
                    n,
                    date,
                    '{"meta":{"ok":true},"tags":["B","a","B"]}',
                    " Max:US ",
                ),
                (
                    k + 2,
                    n + 1,
                    "2024-12-31 23:10:00",
                    '{"meta":{"ok":false},"tags":[]}',
                    "Z:CA",
                ),
                (
                    k + 3,
                    n + 2,
                    f"2023-01-{n:02} 12:00:00",
                    json.dumps({"tags": ["c"] * (1 + k % 4) + ["a"] * (k % 2)}),
                    " Lea:MX" if k == n else " Jo:IE",
                ),
                (
                    k + 4,
                    n + k,
                    date,
                    json.dumps({"meta": {"ok": k % 3 == 0}, "tags": ["D", str(n)]}),
                    "Ana:JP",
                ),
            ],
        )
        for k, date in [(n, "2024-02-29 01:10:00"), (n + 10, "2025-03-01 08:00:00")]
    ]
    for name, goal, expr, fault in [
        (
            "status",
            "nested meta.ok as integer or -1 if missing",
            "coalesce(json_extract(payload,'$.meta.ok'),-1)",
            ("$.meta.ok", "$.ok"),
        ),
        (
            "tag_list",
            "one row per tag with zero-based position and tag",
            "j.key,j.value",
            ("j.key,", "j.key+1,"),
        ),
        (
            "unique_tags",
            "distinct tag count",
            "(SELECT count(DISTINCT value) FROM json_each(payload,'$.tags'))",
            ("DISTINCT ", ""),
        ),
        (
            "canonical",
            "JSON array of lowercase tags in original order",
            "(SELECT json_group_array(lower(value) ORDER BY key) FROM json_each(payload,'$.tags'))",
            ("lower", "upper"),
        ),
        (
            "has_a",
            "1 if tags include a, else 0",
            "EXISTS(SELECT 1 FROM json_each(payload,'$.tags') WHERE value='a')",
            ("value='a'", "key='a'"),
        ),
        (
            "agent_name",
            "trimmed lower-case part of agent before colon",
            "lower(trim(substr(agent,1,instr(agent,':')-1)))",
            ("-1", "+1"),
        ),
        (
            "region",
            "last two characters of trimmed agent",
            "substr(trim(agent),-2)",
            ("-2", "2"),
        ),
        (
            "expiry",
            "timestamp exactly 90 minutes later",
            "datetime(ts,'+90 minutes')",
            ("minutes", "seconds"),
        ),
        (
            "sunday",
            "date of first Sunday on or after ts",
            "date(ts,'start of day','weekday 0')",
            ("weekday 0", "weekday 1"),
        ),
        (
            "midnight",
            "integer seconds elapsed since midnight",
            "unixepoch(ts)-unixepoch(date(ts))",
            ("date(ts)", "ts"),
        ),
    ]:
        expand = ",json_each(payload,'$.tags') j" if name == "tag_list" else ""
        yield task(
            JSON,
            name,
            fixtures,
            f"For revision >= {n} return event and {goal}. Order by event then second column.",
            f"SELECT event,{expr} FROM logs{expand} WHERE revision>={n} ORDER BY event,2",
            fault,
            variant=n,
        )


def sync(n):
    cols = (
        "region TEXT,item INTEGER,balance INTEGER,rev INTEGER,PRIMARY KEY(region,item)"
    )
    fixtures = [
        table(
            "ledger",
            cols,
            [("N", 1, 12 + k + n, 2), ("N", 2, 3, 5), ("S", 1, 8, 1), ("E", 1, 7, 2)],
        )
        + table(
            "patches",
            cols,
            [("N", 1, 4, 4), ("N", 2, 8, 3), ("S", 1, k + 1, 1), ("W", 2, k + n, 1)],
        )
        for k in (2, 9)
    ]
    for name, goal, expr, wrong in [
        (
            "credit",
            "add incoming balance plus bonus",
            "balance+excluded.balance+B",
            "balance+excluded.balance-B",
        ),
        (
            "debit",
            "subtract incoming balance and bonus",
            "balance-excluded.balance-B",
            "balance+excluded.balance+B",
        ),
        (
            "delta",
            "multiply signed incoming minus existing difference by bonus",
            "(excluded.balance-balance)*B",
            "balance-excluded.balance*B",
        ),
        (
            "guard",
            "add bonus only if incoming revision is newer, else keep balance",
            "balance+CASE WHEN excluded.rev>rev THEN B ELSE 0 END",
            "balance+CASE WHEN excluded.rev>=rev THEN B ELSE 0 END",
        ),
        (
            "cap",
            "cap incoming balance at bonus",
            "min(excluded.balance,B)",
            "max(excluded.balance,B)",
        ),
        (
            "floor",
            "floor combined balance at bonus",
            "max(balance+excluded.balance,B)",
            "min(balance+excluded.balance,B)",
        ),
        (
            "rollover",
            "combined balance modulo bonus",
            "(balance+excluded.balance)%B",
            "(balance+excluded.balance)/B",
        ),
        (
            "compound",
            "multiply old balance by bonus then add incoming",
            "balance*B+excluded.balance",
            "(balance-excluded.balance)*B",
        ),
        (
            "revision_fee",
            "add bonus times incoming revision to old balance",
            "balance+B*excluded.rev",
            "balance+B*rev",
        ),
        (
            "threshold",
            "use incoming balance when it reaches bonus, else keep existing",
            "CASE WHEN excluded.balance>=B THEN excluded.balance ELSE balance END",
            "CASE WHEN excluded.balance<B THEN excluded.balance ELSE balance END",
        ),
    ]:
        expr, wrong = [s.replace("B", str(n)) for s in (expr, wrong)]
        sql = f"""INSERT INTO ledger SELECT region,item,balance,rev FROM patches WHERE 1
ON CONFLICT(region,item) DO UPDATE SET balance={expr},rev=max(rev,excluded.rev)
RETURNING region,item,balance,rev"""
        yield task(
            UPSERT,
            name,
            fixtures,
            f"Merge patches into ledger by region and item with UPSERT. Insert new rows unchanged. On conflict keep the higher revision and for balance {goal} (bonus = {n}). Return all four affected columns in schema order using RETURNING.",
            sql,
            (expr, wrong),
            variant=n,
            verify="SELECT region,item,balance,rev FROM ledger ORDER BY region,item",
            returning="SELECT region,item,balance,rev FROM ledger WHERE (region,item) IN (SELECT region,item FROM patches)",
        )


def changes(n):
    cols = "ticket INTEGER PRIMARY KEY,group_id INTEGER,label TEXT,priority INTEGER,active INTEGER"
    fixtures = [
        table(
            "teams",
            "num INTEGER PRIMARY KEY,title TEXT",
            [(n, "East"), (n + 1, "West")],
        )
        + table(
            "queue",
            cols,
            [
                (1, n, "alpha", n, 1),
                (2, n + 1, "beta", n + k, 0),
                (3, n, "gamma", n + 2, 1),
            ],
        )
        for k in (3, 7)
    ]
    verify = "SELECT ticket,group_id,label,priority,active FROM queue ORDER BY ticket"
    for name, clause, wrong, values, error in [
        (
            "minimum",
            f"CHECK(priority>={n})",
            f"CHECK(priority>={n - 1})",
            f"{n},'z',{n - 1},1",
            "CHECK",
        ),
        (
            "maximum",
            f"CHECK(priority<={n + 7})",
            f"CHECK(priority<={n + 8})",
            f"{n},'z',{n + 8},1",
            "CHECK",
        ),
        (
            "active_limit",
            f"CHECK(active<>1 OR priority<={n + 2})",
            f"CHECK(active=1 OR priority<={n + 9})",
            f"{n},'z',{n + 3},1",
            "CHECK",
        ),
        (
            "team_ref",
            f"FOREIGN KEY(group_id) REFERENCES teams(num) ON UPDATE CASCADE, CHECK(group_id>={n})",
            f"CHECK(group_id>={n})",
            f"{n + 2},'z',5,1",
            "FOREIGN KEY",
        ),
        (
            "label_key",
            f"UNIQUE(group_id,label), CHECK(priority>={n})",
            f"UNIQUE(group_id,label,priority), CHECK(priority>={n})",
            f"{n},'alpha',{n + 1},0",
            "UNIQUE",
        ),
    ]:
        sql = f"""CREATE TABLE staging({cols},{clause}) STRICT;
INSERT INTO staging(ticket,group_id,label,priority,active)
 SELECT ticket,group_id,label,priority,active FROM queue;
DROP TABLE queue;
ALTER TABLE staging RENAME TO queue;"""
        probes = [
            {
                "sql": "SELECT num,title FROM teams ORDER BY num",
                "expected_rows": [[n, "East"], [n + 1, "West"]],
            },
            {"sql": f"INSERT INTO queue VALUES(4,{values})", "expect_error": error},
        ]
        if name == "team_ref":
            probes.append(
                "SELECT count(*)=1 FROM pragma_foreign_key_list('queue') WHERE on_update='CASCADE'"
            )
            probes.append(
                {
                    "sql": f"INSERT INTO queue VALUES(4,{n - 1},'z',5,1)",
                    "expect_error": "CHECK",
                }
            )
        if name == "label_key":
            probes.append(
                {
                    "sql": f"INSERT INTO queue VALUES(4,{n},'z',{n - 1},1)",
                    "expect_error": "CHECK",
                }
            )
        yield task(
            MIG,
            name,
            fixtures,
            f"Rebuild queue preserving both tables' contents, types and keys. Add {clause}.",
            sql,
            (clause, wrong),
            verify=verify,
            probes=probes,
            variant=n,
        )

    for name, keys, predicate, match in [
        (
            "active_queue",
            "group_id,priority DESC",
            f"active=1 AND priority>={n}",
            f"group_id={n}",
        ),
        ("fold_label", "upper(label)", f"group_id={n}", "upper(label)='ALPHA'"),
        ("priority_bucket", f"priority%{n + 1}", "active=1", f"priority%{n + 1}=0"),
        (
            "inactive",
            "label COLLATE NOCASE",
            f"priority>{n} AND active=0",
            "label='BETA' COLLATE NOCASE",
        ),
        (
            "queue_prefix",
            "substr(label,1,2),active",
            f"group_id<={n + 1}",
            "substr(label,1,2)='al'",
        ),
    ]:
        plan = f"SELECT ticket,label FROM queue WHERE {predicate} AND {match}"
        yield task(
            MIG,
            name,
            fixtures,
            f"Keep existing data. Add a partial index on queue for {plan}. Restrict the index to {predicate}.",
            f"CREATE INDEX queue_search ON queue({keys}) WHERE {predicate}",
            (f"WHERE {predicate}", f"WHERE NOT ({predicate})"),
            verify=verify,
            index=plan,
            variant=n,
            probes=[
                "SELECT count(*)>=1 FROM pragma_index_list('queue') WHERE partial=1"
            ],
        )


def skeleton(sql):
    """Retain SQL keywords and punctuation, erase names, functions and literals."""
    keywords = {
        "select",
        "from",
        "where",
        "order",
        "by",
        "group",
        "having",
        "as",
        "with",
        "recursive",
        "union",
        "all",
        "distinct",
        "join",
        "left",
        "on",
        "and",
        "or",
        "not",
        "null",
        "is",
        "exists",
        "in",
        "between",
        "case",
        "when",
        "then",
        "else",
        "end",
        "asc",
        "desc",
        "over",
        "partition",
        "rows",
        "range",
        "groups",
        "current",
        "row",
        "preceding",
        "following",
        "unbounded",
        "filter",
        "insert",
        "into",
        "values",
        "conflict",
        "do",
        "update",
        "set",
        "returning",
        "create",
        "table",
        "index",
        "unique",
        "check",
        "primary",
        "key",
        "foreign",
        "references",
        "strict",
        "drop",
        "alter",
        "rename",
        "to",
        "integer",
        "text",
        "real",
    }
    tokens = re.findall(r"'(?:''|[^'])*'|\w+|[^\s]", sql.lower())
    return tuple(
        t if t in keywords or not re.match(r"['\w]", t) else "?" for t in tokens
    )


def fingerprints(tasks):
    exact, shapes, tables, schemas = set(), set(), set(), set()
    for t in tasks:
        for sql in (t.reference_solution, t.broken_code):
            exact.add(" ".join(sql.lower().split()))
            shapes.add(skeleton(sql))
        for setup in [t.setup_sql, *(c["setup_sql"] for c in t.extra_cases)]:
            for ddl, name in re.findall(
                r"(CREATE TABLE (\w+)[^;]*);", setup, re.IGNORECASE
            ):
                tables.add(name.lower())
                schemas.add(skeleton(ddl))
    return exact, shapes, tables, schemas


def main():
    evaluation = [
        SqlTask.from_dict(json.loads(line))
        for line in (DATA / "eval_sql_v1.jsonl").read_text(encoding="utf8").splitlines()
    ]
    if len(evaluation) != 60:
        raise ValueError("Regenerate evaluation split first")
    tasks = [
        t
        for make in (sequences, windows, aggregates, logs, sync, changes)
        for n in range(1, 21)
        for t in make(n)
    ]
    for label, train, held_out in zip(
        ("exact", "skeleton", "table names", "schema"),
        fingerprints(tasks),
        fingerprints(evaluation),
    ):
        if train & held_out:
            raise ValueError((label, train & held_out))
        print(label, "overlap: 0")
    save(tasks, "train", 20)


if __name__ == "__main__":
    main()
