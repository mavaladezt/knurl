"""Held-out spatial queries on integer grids."""

# Name, membership rule in local coordinates, boundary bug, metric bug, aggregation.
REGIONS = [
    ("disk", "u*u + v*v <= r*r", "<", "max(abs(u), abs(v)) <= r", "sum(x for x,y in hits)"),
    ("diamond", "abs(u) + abs(v) < r", "<=", "abs(u + v) < r", "len(hits)"),
    ("square_frame", "max(abs(u), abs(v)) == r", "<=", "min(abs(u), abs(v)) == r", "sorted(hits)"),
    ("east_wedge", "abs(v) <= u <= r", "<", "abs(u) <= v <= r", "hits[:2]"),
    ("crosshair", "(u == 0 or v == 0) and abs(u+v) <= r", "<", "u == 0 and abs(v) <= r", "hits[-3:]"),
    ("diagonal_strip", "abs(u-v) <= r", "<", "abs(u+v) <= r", "sum(y for x,y in hits)"),
    ("parabolic_cap", "u*u <= v <= r", "<", "abs(u) <= v <= r", "sorted(set(hits))"),
    ("checker_tiles", "(u//r + v//r) % 2 == 0", "!=", "(int(u/r) + int(v/r)) % 2 == 0", "hits[::2]"),
    ("annulus", "r*r <= u*u + v*v < 4*r*r", "<", "r*r <= u*u + v*v < 2*r*r", "hits[::-1]"),
    ("north_triangle", "0 <= v <= r - abs(u)", "<", "0 <= v <= r - u", "max(hits, default=None)"),
]


def tasks():
    import random

    for index, (name, rule, boundary, wrong, result) in enumerate(REGIONS):
        for i in range(12 if index >= 8 else 13):
            cx, cy, radius = i % 5 + 1, i // 5 - 3, 4 + i % 4
            code = f"""def {name}(points):
    hits = []
    r = {radius}
    for x, y in points:
        u, v = x - {cx}, y - ({cy})
        if {rule}:
            hits.append((x, y))
    return {result}
"""
            operator = next(t for t in ("<=", "==", "<") if t in rule)
            edits = [(rule, rule.replace(operator, boundary, 1), "incorrect boundary"),
                     (rule, wrong, "wrong spatial predicate"),
                     (f"x - {cx}", f"x - {cx+1}", "shifted horizontal origin")]
            functions = []
            for source in [code] + [code.replace(a, b, 1) for a,b,_ in edits]:
                scope = {}
                exec(source, scope)
                functions.append(scope[name])
            rng = random.Random(i)
            grid = [(cx+x, cy+y) for x in range(-radius-2, radius+3)
                    for y in range(-radius-2, radius+3)]
            tests = f"from solution import {name}\n\ndef test_empty():\n    assert {name}([]) == {functions[0]([])!r}\n"
            for j, mutant in enumerate(functions[1:]):
                for _ in range(500):
                    points = rng.choices(grid, k=7)
                    if mutant(points) != functions[0](points):
                        break
                else:
                    raise ValueError((name, i, j))
                tests += f"\ndef test_region_{j}():\n    assert {name}({points!r}) == {functions[0](points)!r}\n"
            yield name, i, f"Test {name} on ordered lists of integer coordinate pairs including duplicates.", code, edits, tests
