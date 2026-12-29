"""Build held-out SQLite repairs. Audit and replay before publishing any rows."""

import hashlib
import json
import re
import sqlite3
import sys
import tarfile
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import generate_train_sql_v2_extra as train
from data.generate_eval_sql_v1 import (
    CATEGORIES,
    CTE,
    DATA,
    JOIN,
    JSON,
    MIG,
    UPSERT,
    WIN,
    table,
    task,
)
from data.generate_train_sql_v1 import fingerprints, skeleton
from eval.run_sql_eval import build_sql_initial_messages
from verifier.sql_sandbox import SqlTask, load_sql_rewards_config, verify_sql_candidate

OUTPUT = DATA / "eval_sql_v2.jsonl"


def queries(n):
    # Three different output contracts per repair, each with two independent fixtures.
    def emit(category, domain, setups, specs, prefix, suffix, projections):
        label, columns = projections[n - 1]
        for name, goal, expr, fault in specs:
            sql = prefix + "SELECT " + columns + "," + expr + suffix
            yield task(
                category,
                f"{domain}_{name}_{n}",
                setups,
                f"Return {label}, then {goal}. Sort by the first column ascending.",
                sql,
                fault,
            )

    setups = [
        table(
            "loomcards",
            "card INTEGER PRIMARY KEY,pattern TEXT NOT NULL,dye INTEGER",
            [
                (k, ("ab|c|ab|def", "red|x|red|blue", "long|a|long|bc")[n - 1], k),
                (k + 2, "x|yz|q", 4),
                (k + 5, "solo", 2),
            ],
        )
        for k in (3, 17)
    ]
    split = """WITH RECURSIVE strips(card,pos,piece,rest) AS (
 SELECT card,0,'',pattern||'|' FROM loomcards
 UNION ALL
 SELECT card,pos+1,substr(rest,1,instr(rest,'|')-1),substr(rest,instr(rest,'|')+1)
 FROM strips WHERE rest<>''
)
"""
    yield from emit(
        CTE,
        "loom",
        setups,
        [
            (
                "width",
                "total character count of all pipe-separated pieces excluding delimiters",
                "sum(length(piece))",
                ("sum(", "max("),
            ),
            (
                "initial",
                "first pipe-separated piece",
                "max(piece) FILTER(WHERE pos=1)",
                ("pos=1", "pos=2"),
            ),
            (
                "reverse",
                "pipe-separated pieces in reverse order joined with /",
                "group_concat(piece,'/' ORDER BY pos DESC)",
                (" DESC", " ASC"),
            ),
            (
                "variety",
                "number of distinct pipe-separated pieces",
                "count(DISTINCT piece)",
                ("DISTINCT ", ""),
            ),
            (
                "even",
                "number of even-positioned pieces (one-based)",
                "sum(pos%2=0)",
                ("%2=0", "%2=1"),
            ),
            (
                "tail",
                "last pipe-separated piece",
                "max(CASE WHEN rest='' THEN piece END)",
                ("rest=''", "rest<>''"),
            ),
            (
                "weight",
                "sum of each piece length times its one-based position",
                "sum(pos*length(piece))",
                ("pos*", "(pos-1)*"),
            ),
            (
                "single",
                "first one-based position of a single-character piece or zero",
                "coalesce(min(pos) FILTER(WHERE length(piece)=1),0)",
                ("min(pos)", "max(pos)"),
            ),
            (
                "wide",
                "one-based positions of multi-character pieces joined by commas in position order",
                "group_concat(pos ORDER BY pos) FILTER(WHERE length(piece)>1)",
                (">1", ">=1"),
            ),
            (
                "middle",
                "number of pieces excluding the first and last, minimum zero",
                "max(0,count(*)-2)",
                ("-2", "-1"),
            ),
        ],
        split,
        " FROM strips JOIN loomcards USING(card) WHERE pos>0 GROUP BY card ORDER BY card",
        [
            ("card", "card"),
            ("card and uppercase pattern", "card,upper(pattern)"),
            ("card and dye multiplied by piece count", "card,dye*count(*)"),
        ],
    )

    setups = [
        table(
            "glides",
            "flight INTEGER PRIMARY KEY,wing TEXT NOT NULL,alt INTEGER NOT NULL,wind INTEGER",
            [
                (k + i, "LR"[i % 2], h + k, (i - 3) * n)
                for i, h in enumerate((7, 4, 3, 6, 7, 9, 2, 6, 8, 1))
            ],
        )
        for k in (2, 13)
    ]
    order = "PARTITION BY wing ORDER BY flight"
    yield from emit(
        WIN,
        "glide",
        setups,
        [
            (
                "span",
                "altitude range within the wing",
                "max(alt) OVER w-min(alt) OVER w",
                ("-min", "+min"),
            ),
            (
                "future",
                "next altitude within wing by flight, defaulting to current",
                f"lead(alt,1,alt) OVER ({order})",
                ("lead(", "lag("),
            ),
            (
                "origin",
                "altitude minus first altitude within wing by flight",
                f"alt-first_value(alt) OVER ({order})",
                ("first_value", "last_value"),
            ),
            (
                "neighbors",
                "sum of adjacent altitudes in wing flight order excluding self",
                f"sum(alt) OVER ({order} ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE CURRENT ROW)",
                (" EXCLUDE CURRENT ROW", ""),
            ),
            (
                "fraction",
                "fraction of wing flights at or below this altitude",
                "cume_dist() OVER (PARTITION BY wing ORDER BY alt)",
                ("cume_dist", "percent_rank"),
            ),
            (
                "ties",
                "count of wing flights at the same altitude",
                "count(*) OVER (PARTITION BY wing,alt)",
                (",alt)", ")"),
            ),
            (
                "rank",
                "dense rank within wing by descending altitude",
                "dense_rank() OVER (PARTITION BY wing ORDER BY alt DESC)",
                ("dense_rank", "rank"),
            ),
            (
                "positive",
                "count of positive winds so far within wing by flight including self",
                f"count(*) FILTER(WHERE wind>0) OVER ({order})",
                ("wind>0", "wind>=0"),
            ),
            (
                "second",
                "second highest altitude within wing counting duplicates",
                "nth_value(alt,2) OVER (PARTITION BY wing ORDER BY alt DESC ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)",
                ("alt,2", "alt,1"),
            ),
            (
                "remaining",
                "sum of altitudes from here to end in wing flight order",
                f"sum(alt) OVER ({order} ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING)",
                (
                    "CURRENT ROW AND UNBOUNDED FOLLOWING",
                    "UNBOUNDED PRECEDING AND CURRENT ROW",
                ),
            ),
        ],
        "",
        " FROM glides WINDOW w AS (PARTITION BY wing) ORDER BY flight",
        [
            ("flight", "flight"),
            ("flight and absolute wind", "flight,abs(wind)"),
            (
                "flight and wing mean altitude rounded to one decimal",
                "flight,round(avg(alt) OVER w,1)",
            ),
        ],
    )

    setups = [
        table(
            "furnaces",
            "oven INTEGER PRIMARY KEY,capacity INTEGER NOT NULL",
            [(k, 4 + n), (k + 1, 3 + n), (k + 2, 9), (k + 3, 3)],
        )
        + table(
            "firings",
            "batch INTEGER PRIMARY KEY,oven INTEGER,heat INTEGER,cracked INTEGER CHECK(cracked IN (0,1))",
            [
                (1, k, 8, 0),
                (2, k, 8, 1),
                (3, k, None, 0),
                (4, k + 1, 2, 1),
                (5, k + 2, None, 1),
                (6, None, 9, 0),
            ],
        )
        for k in (4, 21)
    ]
    yield from emit(
        JOIN,
        "kiln",
        setups,
        [
            (
                "missing",
                "count of actual batches with NULL heat",
                "count(batch)-count(heat)",
                ("count(batch)", "count(*)"),
            ),
            (
                "sound",
                "maximum heat among uncracked batches or -1",
                "coalesce(max(heat) FILTER(WHERE cracked=0),-1)",
                ("cracked=0", "cracked=1"),
            ),
            (
                "over",
                "sum of heat above capacity (whole readings), default zero",
                "coalesce(sum(heat) FILTER(WHERE heat>capacity),0)",
                (">capacity", "<capacity"),
            ),
            (
                "ratio",
                "fraction of batches cracked as REAL or NULL if empty",
                "avg(cracked*1.0)",
                ("cracked*1.0", "ifnull(cracked,0)"),
            ),
            (
                "list",
                "comma-separated batch ids in descending order or NULL",
                "group_concat(batch ORDER BY batch DESC)",
                (" DESC", " ASC"),
            ),
            (
                "charged",
                "sum of heat using capacity for missing readings and zero for empty ovens",
                "coalesce(sum(ifnull(heat,capacity)) FILTER(WHERE batch IS NOT NULL),0)",
                ("ifnull(heat,capacity)", "heat"),
            ),
            (
                "distinct",
                "count of distinct heat readings treating NULL as -1 for actual batches",
                "count(DISTINCT ifnull(heat,-1)) FILTER(WHERE batch IS NOT NULL)",
                ("DISTINCT ", ""),
            ),
            (
                "short",
                "capacity minus batch count",
                "capacity-count(batch)",
                ("count(batch)", "count(heat)"),
            ),
            (
                "last",
                "highest batch id with known heat or NULL",
                "max(batch) FILTER(WHERE heat IS NOT NULL)",
                (" IS NOT NULL", " IS NULL"),
            ),
            (
                "flag",
                "one if any batch cracked, otherwise zero",
                "ifnull(max(cracked),0)",
                ("max(cracked)", "min(cracked)"),
            ),
        ],
        "",
        " FROM furnaces LEFT JOIN firings USING(oven) GROUP BY oven ORDER BY oven",
        [
            ("every oven", "oven"),
            ("every oven and twice its capacity", "oven,2*capacity"),
            (
                "every oven and number of known heats plus capacity",
                "oven,count(heat)+capacity",
            ),
        ],
    )

    setups = [
        table(
            "herbaria",
            "leaf INTEGER PRIMARY KEY,collected TEXT,meta TEXT CHECK(json_valid(meta)),label TEXT",
            [
                (k + i, d, json.dumps({"tags": tags, "age": i + 1 + n}), s)
                for i, (d, tags, s) in enumerate(
                    [
                        ("2024-01-31", ["oak", "oak", "ivy"], " Oak "),
                        ("2023-12-30", ["ash"], "ASH "),
                        ("2024-02-29", [], " elm"),
                    ]
                )
            ],
        )
        for k in (5, 33)
    ]
    yield from emit(
        JSON,
        "herb",
        setups,
        [
            ("end", "last tag or NULL", "meta->>'$.tags[#-1]'", ("#-1", "0")),
            (
                "append",
                "tags as compact JSON with trimmed label appended",
                "json_insert(meta->'$.tags','$[#]',trim(label))",
                ("trim(label)", "label"),
            ),
            (
                "age",
                "ISO date age days before collection using meta.age",
                "date(collected,printf('-%d days',meta->>'$.age'))",
                ("-%d", "+%d"),
            ),
            (
                "month",
                "ISO last day of collection month",
                "date(collected,'start of month','+1 month','-1 day')",
                ("-1 day", "+1 day"),
            ),
            (
                "week",
                "ISO Monday starting the collection week",
                "date(collected,'-6 days','weekday 1')",
                ("weekday 1", "weekday 0"),
            ),
            (
                "normalized",
                "lowercase trimmed label followed by colon and tag count",
                "lower(trim(label))||':'||json_array_length(meta,'$.tags')",
                ("lower", "upper"),
            ),
            (
                "match",
                "number of tags equal to the lowercased trimmed label",
                "(SELECT count(*) FROM json_each(meta,'$.tags') WHERE value=lower(trim(label)))",
                ("trim(label)", "label"),
            ),
            (
                "strip",
                "compact metadata JSON without tags",
                "json_remove(meta,'$.tags')",
                ("$.tags", "$.age"),
            ),
            (
                "ordinal",
                "integer day of year for collection",
                "cast(strftime('%j',collected) AS INTEGER)",
                ("%j", "%d"),
            ),
            (
                "sorted",
                "ascending distinct tags as a compact JSON array",
                "(SELECT json_group_array(DISTINCT value ORDER BY value) FROM json_each(meta,'$.tags'))",
                ("DISTINCT ", ""),
            ),
        ],
        "",
        " FROM herbaria ORDER BY leaf",
        [
            ("leaf and hexadecimal label bytes", "leaf,hex(label)"),
            ("leaf and collection year as text", "leaf,substr(collected,1,4)"),
            (
                "leaf and trimmed label length plus age",
                "leaf,length(trim(label))+(meta->>'$.age')",
            ),
        ],
    )


def writes(n):
    setups = [
        table(
            "carillons",
            "bell TEXT PRIMARY KEY,tone INTEGER NOT NULL,strikes INTEGER NOT NULL",
            [("a", k, 3), ("b", 12, 4 + n), ("c", 7, k), ("z", 6, 9)],
        )
        + table(
            "chimes",
            "bell TEXT PRIMARY KEY,tone INTEGER NOT NULL,strikes INTEGER NOT NULL",
            [("a", 9, 4), ("b", 2, 8), ("c", 8, 1), ("d", 5, k)],
        )
        for k in (2, 6)
    ]
    rule, update = [
        ("add incoming strikes", "strikes+excluded.strikes"),
        ("keep the greater strikes", "max(strikes,excluded.strikes)"),
        ("double old strikes and add incoming strikes", "2*strikes+excluded.strikes"),
    ][n - 1]
    for name, goal, expr, bad in [
        ("rise", "greater tone", "max(tone,excluded.tone)", "min(tone,excluded.tone)"),
        (
            "gap",
            "absolute tone difference",
            "abs(tone-excluded.tone)",
            "tone-excluded.tone",
        ),
        (
            "mean",
            "floor of mean tone (positive inputs)",
            "(tone+excluded.tone)/2",
            "(tone+excluded.tone+1)/2",
        ),
        (
            "bias",
            "old tone plus incoming strikes",
            "tone+excluded.strikes",
            "tone+strikes",
        ),
        (
            "weighted",
            "incoming tone times old strikes",
            "excluded.tone*strikes",
            "excluded.tone*excluded.strikes",
        ),
        (
            "guard",
            "incoming tone only if incoming strikes exceed old, else old tone",
            "iif(excluded.strikes>strikes,excluded.tone,tone)",
            "excluded.tone",
        ),
        (
            "limit",
            "combined tone capped at 13",
            "min(13,tone+excluded.tone)",
            "tone+excluded.tone",
        ),
        (
            "blend",
            "twice old tone minus incoming tone",
            "2*tone-excluded.tone",
            "2*excluded.tone-tone",
        ),
        (
            "parity",
            "old tone if incoming tone is even, otherwise incoming tone",
            "CASE WHEN excluded.tone%2=0 THEN tone ELSE excluded.tone END",
            "tone",
        ),
        (
            "cycle",
            "combined tone modulo 12",
            "(tone+excluded.tone)%12",
            "tone+excluded.tone%12",
        ),
    ]:
        sql = f"""INSERT INTO carillons(bell,tone,strikes)
SELECT bell,tone,strikes FROM chimes WHERE true
ON CONFLICT(bell) DO UPDATE SET tone={expr},strikes={update}
RETURNING bell,tone,strikes"""
        yield task(
            UPSERT,
            f"chime_{name}_{n}",
            setups,
            f"Merge chimes into carillons by bell, inserting new rows unchanged. "
            f"On conflict set tone to {goal} and {rule}, using pre-update values. "
            "Return bell, tone and strikes for each merged row via RETURNING.",
            sql,
            (f"tone={expr}", f"tone={bad}"),
            verify="SELECT bell,tone,strikes FROM carillons ORDER BY bell COLLATE BINARY ASC",
            returning="SELECT bell,tone,strikes FROM carillons WHERE bell IN (SELECT bell FROM chimes)",
        )

    setups = [
        table(
            "sundials",
            "dial INTEGER PRIMARY KEY,arc INTEGER NOT NULL,tilt INTEGER NOT NULL,sector TEXT NOT NULL",
            [
                (k, 3, -4, "N"),
                (k + 1, 8, 2, "S"),
                (k + 3, 6 + n, 0, "N"),
                (k + 4, 1, -1, "W"),
            ],
        )
        for k in (3, 19)
    ]
    keys, lookup = [
        ("sector,mark", "sector='N' AND mark>=0"),
        ("mark DESC,arc", "mark>1"),
        ("tilt,sector,mark", "tilt=2 AND sector='S'"),
    ][n - 1]
    for name, goal, expr, bad in [
        ("offset", "arc plus tilt", "arc+tilt", "arc-tilt"),
        ("radius", "absolute tilt times arc", "abs(tilt)*arc", "tilt*arc"),
        (
            "floor",
            "arc plus tilt floored at zero",
            "max(0,arc+tilt)",
            "min(0,arc+tilt)",
        ),
        (
            "square",
            "sum of squares of arc and tilt",
            "arc*arc+tilt*tilt",
            "(arc+tilt)*(arc+tilt)",
        ),
        (
            "quadrant",
            "arc negated for sector N, unchanged otherwise",
            "iif(sector='N',-arc,arc)",
            "-arc",
        ),
        ("wrap", "arc modulo 5", "arc%5", "arc/5"),
        (
            "slope",
            "sign of tilt as an integer",
            "CASE WHEN tilt<0 THEN -1 WHEN tilt>0 THEN 1 ELSE 0 END",
            "iif(tilt<0,-1,1)",
        ),
        ("round", "half arc rounded up for positive arcs", "(arc+1)/2", "arc/2"),
        (
            "margin",
            "larger of arc and absolute tilt",
            "max(arc,abs(tilt))",
            "max(arc,tilt)",
        ),
        (
            "scale",
            "arc times one plus tilt (arc * (1 + tilt))",
            "arc*(1+tilt)",
            "arc*1+tilt",
        ),
    ]:
        sql = f"""CREATE TABLE refitted(dial INTEGER PRIMARY KEY,arc INTEGER NOT NULL,tilt INTEGER NOT NULL,
 sector TEXT NOT NULL,mark INTEGER GENERATED ALWAYS AS ({expr}) VIRTUAL) STRICT;
INSERT INTO refitted(dial,arc,tilt,sector) SELECT dial,arc,tilt,sector FROM sundials;
DROP TABLE sundials;
ALTER TABLE refitted RENAME TO sundials;
CREATE INDEX shadow_lookup ON sundials({keys});"""
        yield task(
            MIG,
            f"shadow_{name}_{n}",
            setups,
            f"Preserve sundials and add a virtual generated INTEGER column mark equal to {goal}. "
            f"Create index shadow_lookup on ({keys}) for lookups where {lookup}.",
            sql,
            (expr, bad),
            verify="SELECT dial,arc,tilt,sector,mark FROM sundials ORDER BY dial ASC",
            index=f"SELECT dial,mark FROM sundials WHERE ({lookup}) ORDER BY mark DESC,dial",
            probes=[
                "SELECT count(*)=1 FROM pragma_table_xinfo('sundials') WHERE name='mark' AND hidden=2 AND type='INTEGER'",
                "SELECT count(*)=1 FROM pragma_index_list('sundials') WHERE name='shadow_lookup' AND partial=0 AND origin='c'",
                {
                    "sql": "SELECT name,desc FROM pragma_index_xinfo('shadow_lookup') WHERE key=1 ORDER BY seqno",
                    "expected_rows": [
                        [key.split()[0], int(key.endswith(" DESC"))]
                        for key in keys.split(",")
                    ],
                },
            ],
        )


def generate():
    return [t for n in range(1, 4) for make in (queries, writes) for t in make(n)]


def verify(tasks):
    config = load_sql_rewards_config()
    for t in tasks:
        for good, candidate in [(True, t.reference_solution), (False, t.broken_code)]:
            cases = (
                [t]
                if good
                else [
                    replace(t, extra_cases=[]),
                    *(replace(t, extra_cases=[], **case) for case in t.extra_cases),
                ]
            )
            for case in cases:
                result = verify_sql_candidate(
                    case, candidate, is_raw_code=True, rewards_config=config
                )
                if (
                    result.infra_error
                    or result.anti_cheat_triggered
                    or not result.compile_pass
                    or result.tests_pass != good
                    or (good and not result.strict_clean)
                    or "TIMEOUT" in result.test_output
                ):
                    raise ValueError(t.task_id, result)
                if not good and case.setup_sql == t.setup_sql:
                    t.compiler_error = result.test_output


def digest(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Missing audit input")
    return hashlib.sha256("".join(value.lower().split()).encode()).hexdigest()


def family_name(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Missing family")
    return re.sub(r"^sql_(train|eval)_", "", value.strip().lower())


def add_family(keys, value):
    name = family_name(value)
    keys["family_id"].add(name)
    keys["base_family"].add(re.sub(r"_\d+$", "", name))


def add_sql(keys, sql):
    keys["sql_hash"].add(digest(sql))
    clean = re.sub(r"--[^\n]*|/\*.*?\*/", "", sql, flags=re.DOTALL)
    keys["skeleton"].add(skeleton(clean))
    for name in re.findall(
        r'\bCREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?["`\[]?(\w+)',
        clean,
        re.IGNORECASE,
    ):
        keys["table"].add(name.lower())


def index(rows):
    keys = defaultdict(set)
    for row in rows:
        t = SqlTask.from_dict(row)
        if not t.task_id or not t.error_code or not t.extra_cases:
            raise ValueError("Incomplete SQL task")
        keys["task_id"].add(t.task_id.lower())
        for field in ("error_code", "family_id", "base_family"):
            if field in row:
                add_family(keys, row[field])
        for prompt in (t.description, build_sql_initial_messages(t)[-1]["content"]):
            keys["prompt_hash"].add(digest(prompt))
        for sql in (
            t.reference_solution,
            t.broken_code,
            t.setup_sql,
            *(case["setup_sql"] for case in t.extra_cases),
        ):
            add_sql(keys, sql)
        for probe in (t.verify_sql, t.index_sql, *t.assertions):
            if probe:
                add_sql(keys, probe if isinstance(probe, str) else probe["sql"])
        _, shapes, names, schemas = fingerprints([t])
        if not names:
            raise ValueError(f"Missing tables for {t.task_id}")
        keys["skeleton"].update(shapes)
        keys["table"].update(names)
        keys["schema"].update(schemas)
    return keys


def chat_index(rows):
    """Index prior chat-format training sets using the bundled SQL contract."""
    keys = defaultdict(set)
    for row in rows:
        keys["task_id"].add(row["task_id"].lower())
        if "root_task_id" in row:
            keys["task_id"].add(row["root_task_id"].lower())
        add_family(keys, row["family_id"])
        if not row["messages"] or row["messages"][-1]["role"] != "assistant":
            raise ValueError("Incomplete SQL chat")
        for message in row["messages"]:
            body = message["content"]
            if message["role"] == "user":
                keys["prompt_hash"].add(digest(body))
            blocks = re.findall(r"```sql\s*\n(.*?)\n```", body, re.DOTALL)
            if message["role"] == "assistant" and not blocks:
                raise ValueError("Missing bundled SQL")
            for sql in blocks:
                add_sql(keys, sql)
    return keys


def reject_overlap(new, prior, source):
    for label, values in prior.items():
        hits = new[label] & values
        if hits:
            raise ValueError((source, label, len(hits)))


def audit(tasks, data=DATA):
    if Counter(t.category for t in tasks) != {c: 30 for c in CATEGORIES}:
        raise ValueError("Incomplete eval suite")
    for field in (
        "task_id",
        "error_code",
        "description",
        "reference_solution",
        "broken_code",
    ):
        if len({getattr(t, field) for t in tasks}) != len(tasks):
            raise ValueError(f"Duplicate {field}")
    candidates = [sql for t in tasks for sql in (t.reference_solution, t.broken_code)]
    if len(set(map(digest, candidates))) != len(candidates):
        raise ValueError("Duplicate candidate across repairs")
    new = index(t.to_dict() for t in tasks)

    def check(source, rows, size=None):
        if (
            not rows
            or (size is not None and len(rows) != size)
            or len({r["task_id"] for r in rows}) != len(rows)
        ):
            raise ValueError(f"Invalid row count or IDs in {source}")
        prior = chat_index(rows) if "messages" in rows[0] and "error_code" not in rows[0] else index(rows)
        reject_overlap(new, prior, source)
        print(source, len(rows), "rows, zero overlaps")

    # Regenerate every training family even if the JSONL files were omitted.
    generated = {
        "train_sql_v1.jsonl": train.baseline(),
        "train_sql_v2_extra.jsonl": train.generate(),
    }
    for name, expected in zip(generated, (1200, 400), strict=True):
        check("generator " + name, [t.to_dict() for t in generated[name]], expected)
    if (data / "generate_train_sql_v2.py").exists():
        from data import generate_train_sql_v2

        check(
            "generate_train_sql_v2",
            [t.to_dict() for t in generate_train_sql_v2.generate()],
        )
    summary = json.loads((data / "sql_v2_summary.json").read_text())
    sizes = summary["input_rows"]
    if sizes != {name: len(rows) for name, rows in generated.items()}:
        raise ValueError("Unrecognized summary inputs")
    families = Counter()
    for split in ("train", "val"):
        counts = summary[split + "_by_family"]
        if sum(counts.values()) != summary[split + "_rows"]:
            raise ValueError("Incomplete family summary")
        families.update(counts)
        for name in counts:
            keys = defaultdict(set)
            add_family(keys, name)
            reject_overlap(new, keys, "summary")
    expected = Counter(
        re.sub(r"_\d+$", "", t.task_id) for rows in generated.values() for t in rows
    )
    if families != expected or sum(families.values()) != summary["total_rows"]:
        raise ValueError("Training generators disagree with summary")
    print("summary", len(families), "families, zero overlaps")
    paths = {data / "eval_sql_v1.jsonl", *data.glob("*sql*.jsonl")} - {
        data / OUTPUT.name
    }
    for path in sorted(paths):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        check(
            path.name,
            rows,
            60 if path.name == "eval_sql_v1.jsonl" else sizes.get(path.name),
        )

    bundle = data.parent / "dist/knurl_sql_v2_bundle.tar.gz"
    if bundle.exists():
        with tarfile.open(bundle) as archive:
            for split in ("train", "val"):
                name = f"sql_v2_{split}.jsonl"
                rows = list(map(json.loads, archive.extractfile(name)))
                if len(rows) != summary[split + "_rows"]:
                    raise ValueError(name)
                if any(not row.get("root_task_id") for row in rows):
                    raise ValueError("Missing bundled SQL root ID")
                keys = chat_index(rows)
                reject_overlap(new, keys, name)
                print(name, len(rows), "rows, zero overlaps")
    print("zero overlaps:", *new)


def main():
    tasks = generate()
    verify(tasks)
    audit(tasks)
    output = "".join(json.dumps(t.to_dict()) + "\n" for t in tasks)
    OUTPUT.write_text(output, encoding="utf8")
    print("SQLite", sqlite3.sqlite_version, Counter(t.category for t in tasks))
    print(
        len(tasks),
        "clean references, all baselines rejected, zero anti-cheat violations",
    )


if __name__ == "__main__":
    main()
