"""Adapters for the R2 archive and R3 publication contracts."""

import random

if __package__:
    from . import r3_common as common
else:
    import r3_common as common


def row(source, family, index, prompt, answer, **metadata):
    return dict(
        task_id=f"{source}-{family}-{index}",
        family=family,
        source=source,
        messages=[*prompt, dict(role="assistant", content=answer)],
        **metadata,
    )


def sample(rows, n, priority=lambda r: 0):
    blocked = common.exclusions()

    def eligible(r):
        for m in r["messages"][1:]:
            content = m["content"]
            fields = [
                content,
                common.strip_fences(content),
                *common.re.findall(r"```\w*\n(.*?)```", content, common.re.S),
            ]
            if any(common.digest(f) in blocked for f in fields):
                return False
        return common.digest(r["task_id"]) not in blocked

    pool = [r for r in rows if eligible(r)]
    random.Random(661).shuffle(pool)
    pool.sort(key=priority)
    # Prefer one trajectory per initial request, including multi-turn repairs.
    unique = {}
    for candidate in pool:
        unique.setdefault(common.digest(candidate["messages"][1]["content"]), candidate)
    pool = list(unique.values())
    assert len(pool) >= n
    return [dict(r, source="r2", original_source=r.get("source")) for r in pool[:n]]
