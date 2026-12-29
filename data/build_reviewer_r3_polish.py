"""Paired changes with deterministic single-line fault injection."""

import difflib
import json
import random

if __package__:
    from .build_diff_r3_polish import EXT, LANGS, RATES, common, function, row, sample
else:
    from build_diff_r3_polish import EXT, LANGS, RATES, common, function, row, sample
from verifier.reviewer_sandbox import (
    ReviewTask,
    initial_messages,
    verify_reviewer_candidate,
)


def review(
    lang,
    family,
    index,
    before,
    after,
    correct,
    fault,
    category,
    positive,
    negative,
    reject,
):
    path = "service." + EXT[lang]
    assert after.splitlines().count(correct) == 1
    line = after.splitlines().index(correct) + 1
    lines = after.splitlines()
    if reject:
        lines[line - 1] = fault
    changes = list(
        difflib.unified_diff(
            before.splitlines(), lines, "a/" + path, "b/" + path, n=1, lineterm=""
        )
    )
    assert sum(x.startswith("@@") for x in changes) >= 2
    assert "+" + lines[line - 1] in changes
    label = dict(
        verdict="reject" if reject else "approve",
        category=category if reject else "clean",
        line=line if reject else None,
        reason=negative if reject else positive,
    )
    task = ReviewTask(
        str(index), family, lang, path, "\n".join(changes), before, *label.values()
    )
    answer = "```json\n" + json.dumps(label) + "\n```"
    assert verify_reviewer_candidate(task, answer).passed
    return row(
        "paired",
        family,
        index * 2 + int(reject),
        initial_messages(task),
        answer,
        lang=lang,
    )


def tariff(lang, i, j, reject):
    rng = random.Random(4000 * i + 200 * j + LANGS.index(lang))
    k = rng.randrange(4, 27) + 30 * j
    good, bad, _ = RATES[i]
    op = [">=", "<=", "!="][j]
    wrong = [">", "<", "=="][j]
    contract = (
        ("#" if lang == "python" else "//")
        + f" New schedule: for integer x in 0..100, qualify iff x {op} {k}. Score must be {good} for every input."
    )

    def render(active, score):
        return "\n\n".join(
            [
                contract,
                function(lang, "qualifies", active, True),
                function(lang, "baseline", "x + 1"),
                function(lang, "score", score),
            ]
        )

    before = render("x == 0", "x")
    after = render(f"x {op} {k}", good)
    if rng.choice([True, False]):
        right, left = f"x {op} {k}", f"x {wrong} {k}"
        reason = f"At x = {k}, {left} gives the opposite qualification from the required {right}."
    else:
        right, left = good, bad
        reason = f"The score computes {bad} instead of {good}, changing the scheduled amount."
    correct = next(
        l
        for l in after.splitlines()
        if l.strip().removeprefix("return ").rstrip(";") == right
    )
    return review(
        lang,
        f"schedule-{i}",
        j * 5 + LANGS.index(lang),
        before,
        after,
        correct,
        correct.replace(right, left),
        "logic_bug",
        f"The qualification test matches x {op} {k} and the score implements {good} with no change to baseline.",
        reason,
        reject,
    )


# Each feature replaces a stub under a documented API contract.
FEATURES = [
    (
        "lock",
        "concurrency_race",
        "serialize increments with the caller lock",
        "lock, counts, key",
        "    with lock:\n        counts[key] += STEP",
        "    with lock:",
        "    if lock is not None:",
        "The read and increment share the caller lock",
        "Checking lock presence leaves the increment unprotected and concurrent increments can be lost",
    ),
    (
        "nullable",
        "null_safety",
        "fallback only for a missing string",
        "text",
        "    if text is None:\n        return STEP\n    return len(text)",
        "    if text is None:",
        "    if text is not None:",
        "None takes the fallback and empty strings retain length zero",
        "None reaches len and raises TypeError",
    ),
    (
        "handle",
        "logic_bug",
        "read bytes and close the stream even on failure",
        "path",
        '    with open(path, "rb") as stream:\n        return stream.read(STEP)',
        '    with open(path, "rb") as stream:',
        '    if (stream := open(path, "rb")):',
        "The context manager closes the file even if reading fails",
        "The conditional opens the stream without guaranteeing close on error",
    ),
    (
        "lookup",
        "security_injection",
        "look up an arbitrary user supplied tag in SQLite",
        "db, tag",
        '    return db.execute("SELECT id FROM tags WHERE name = ? LIMIT STEP", (tag,)).fetchall()',
        '    return db.execute("SELECT id FROM tags WHERE name = ? LIMIT STEP", (tag,)).fetchall()',
        "    return db.execute(f\"SELECT id FROM tags WHERE name = '{tag}' LIMIT STEP\").fetchall()",
        "Binding the tag keeps arbitrary text separate from SQL",
        "Interpolating the tag directly can change SQL syntax",
    ),
    (
        "invalidate",
        "logic_bug",
        "update storage then evict the matching integer cache key",
        "store, cache, key",
        "    store[key] = STEP\n    cache.pop(key, None)",
        "    cache.pop(key, None)",
        "    cache.pop(key + 1, None)",
        "Eviction targets the updated key and tolerates a miss",
        "Evicting the next key leaves the updated entry stale",
    ),
    (
        "precision",
        "logic_bug",
        "floor-divide arbitrary positive integer counters exactly",
        "count",
        "    return count // STEP",
        "    return count // STEP",
        "    return int(count / STEP)",
        "Integer division preserves precision for large counters",
        "The intermediate float loses precision on large counters",
    ),
    (
        "error",
        "logic_bug",
        "return the original write failure or None",
        "write",
        "    try:\n        write(STEP)\n    except OSError as error:\n        return error\n    return None",
        "        return error",
        "        return None",
        "The exception handler returns the original write error",
        "The exception path now reports the same None as success",
    ),
    (
        "copy",
        "logic_bug",
        "append a marker without mutating the input list",
        "events",
        "    result = events.copy()\n    result.append(STEP)\n    return result",
        "    result = events.copy()",
        "    result = events",
        "Copying isolates the append from the caller",
        "Aliasing events mutates the caller list on append",
    ),
    (
        "expiry",
        "logic_bug",
        "keep timestamps strictly younger than the limit",
        "now, stamps",
        "    return [t for t in stamps if now - t < STEP]",
        "    return [t for t in stamps if now - t < STEP]",
        "    return [t for t in stamps if now - t <= STEP]",
        "The strict comparison excludes exactly expired timestamps",
        "The inclusive test retains timestamps at the expiration boundary",
    ),
    (
        "offset",
        "logic_bug",
        "select one page from a zero-based page number",
        "items, page",
        "    start = page * STEP\n    return items[start:start + STEP]",
        "    start = page * STEP",
        "    start = (page + 1) * STEP",
        "The offset starts at zero for page zero",
        "Adding one skips the first page entirely",
    ),
]


def feature(i, j, reject):
    name, cat, spec, args, body, correct, fault, yes, no = FEATURES[i]
    k = 3 + j
    before = f"""# Enable {name} at revision {k} and {spec}. Use {k} as the feature parameter.
REVISION = 0


def revision():
    return REVISION


def {name}({args}):
    raise NotImplementedError"""
    after = before.replace("REVISION = 0", f"REVISION = {k}").replace(
        "    raise NotImplementedError", body
    )
    return review(
        "python",
        name,
        j,
        before,
        after.replace("STEP", str(k)),
        correct.replace("STEP", str(k)),
        fault.replace("STEP", str(k)),
        cat,
        f"{yes} at revision {k}.",
        f"{no}.",
        reject,
    )


def go_feature(i, j, reject):
    k = j + 2
    if i == 10:
        name = "scale"
        contract = (
            f"Multiply the unsigned 32-bit reading by {k} without losing high bits."
        )
        signature = "scale(x uint32) uint64"
        correct = f"    return uint64(x) * {k}"
        fault = f"    return uint64(x * {k})"
        body = correct
        yes = f"Widening before multiplication by {k} preserves all bits."
        no = f"Multiplication by {k} wraps in uint32 before the conversion for large readings."
    else:
        name = "flush"
        contract = f"Call write with {k}, log any failure and propagate it."
        signature = "flush(write func(int) error, logFailure func(error)) error"
        correct = f"    if err = write({k}); err != nil {{"
        fault = correct.replace(" = ", " := ")
        body = "\n".join(
            [
                "    var err error",
                correct,
                "        logFailure(err)",
                "    }",
                "    return err",
            ]
        )
        yes = (
            f"Assignment retains the error from write({k}) for both logging and return."
        )
        no = f"The initializer shadows err so failure of write({k}) is logged but the outer nil is returned."
    before = f"""package service

// Enable revision {k}. {contract}
const Revision = 0

func Current() int {{
    return Revision
}}

func {signature} {{
    panic("pending")
}}"""
    after = before.replace("Revision = 0", f"Revision = {k}").replace(
        '    panic("pending")', body
    )
    return review(
        "go", name, j, before, after, correct, fault, "logic_bug", yes, no, reject
    )


def build(strict=False):
    splits = []
    for train, old in zip((True, False), common.replay("reviewer_r2")):
        rows = []
        for reject in (False, True):
            verdict = "reject" if reject else "approve"
            rows += sample(
                (
                    r
                    for r in old
                    if json.loads(common.strip_fences(r["messages"][-1]["content"]))[
                        "verdict"
                    ]
                    == verdict
                ),
                100 if train else 14,
            )
            for n in range(300 if train else 50):
                rows.append(
                    tariff(
                        LANGS[n % 5], n // 15 + (0 if train else 20), n // 5 % 3, reject
                    )
                )
            if train:
                rows.extend(
                    feature(i, j, reject)
                    for i in range(len(FEATURES))
                    for j in range(8)
                )
                rows.extend(
                    go_feature(i, j, reject) for i in (10, 11) for j in range(10)
                )
        splits.append(rows)
    return splits


if __name__ == "__main__":
    common.main("reviewer", build)
