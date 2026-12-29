"""Held-out discrete mathematics problems with independent Python test oracles."""

import itertools
from functools import reduce
from math import comb, factorial, gcd
from operator import xor

# Each mapping is defined on the closed domain [1, 100].
MAPS = {
    "gray_code": (
        "the reflected binary Gray code of i",
        "return i ^ (i >> 1);",
        lambda i: i ^ (i // 2),
    ),
    "gregorian": (
        "the day of month on day i of leap year 2024 (Jan 1 is day 1)",
        "for (int days : {31, 29, 31}) { if (i <= days) break; i -= days; }\n    return i;",
        lambda i: i - max(d for d in (0, 31, 60, 91) if d < i),
    ),
    "lattice_disk": (
        "the number of integer points in the closed disk x*x+y*y <= i",
        """int count = 0;
    for (int x = -10; x <= 10; ++x)
        for (int y = -10; y <= 10; ++y)
            if (x*x + y*y <= i) ++count;
    return count;""",
        lambda i: sum(
            x * x + y * y <= i for x in range(-10, 11) for y in range(-10, 11)
        ),
    ),
    "pascal_triangle": (
        "the number of odd entries in row i of Pascal's triangle (apex row 0)",
        "int n = 1;\n    while (i) { n *= 1 + (i & 1); i >>= 1; }\n    return n;",
        lambda i: sum(comb(i, k) % 2 for k in range(i + 1)),
    ),
    "totient": (
        "the count of integers from 1 through i coprime to i",
        """int n = 0;
    for (int k = 1; k <= i; ++k)
        if (std::gcd(k, i) == 1) ++n;
    return n;""",
        lambda i: sum(gcd(k, i) == 1 for k in range(1, i + 1)),
    ),
    "seven_segment": (
        (
            "the lit segment count displaying i in decimal without leading zeros "
            "(digits 0..9 cost 6,2,5,5,4,5,6,3,7,6)"
        ),
        """constexpr int cost[]{6,2,5,5,4,5,6,3,7,6};
    int n = 0;
    while (i) { n += cost[i % 10]; i /= 10; }
    return n;""",
        lambda i: sum(int("6255456376"[int(c)]) for c in str(i)),
    ),
    "knight_mobility": (
        (
            "the number of legal knight jumps (absolute offsets 1 and 2 in either order) "
            "from square i on an empty 10 by 10 board numbered 1..100 in row order"
        ),
        """int n = 0;
    for (int dx : {-2,-1,1,2}) {
        for (int dy : {-2,-1,1,2}) {
            int x = (i-1)%10 + dx, y = (i-1)/10 + dy;
            if (dx*dx + dy*dy == 5 && x >= 0 && x < 10 && y >= 0 && y < 10) ++n;
        }
    }
    return n;""",
        lambda i: sum(
            sorted([abs(j % 10 - (i - 1) % 10), abs(j // 10 - (i - 1) // 10)]) == [1, 2]
            for j in range(100)
        ),
    ),
    "factorial_zeros": (
        "the number of trailing decimal zeros of i factorial",
        "return i/5 + i/25;",
        lambda i: len(str(factorial(i))) - len(str(factorial(i)).rstrip("0")),
    ),
    "josephus": (
        (
            "the last surviving label in a circle 1..i, repeatedly skipping one then removing "
            "one clockwise, beginning by skipping label 1"
        ),
        "int winner = 0;\n    for (int k = 2; k <= i; ++k) winner = (winner + 2) % k;\n    return winner + 1;",
        lambda i: 2 * (i - 2 ** (i.bit_length() - 1)) + 1,
    ),
    "clock_angle": (
        "the smaller angle in half-degree units between continuous clock hands i minutes after noon",
        "int d = (11*i)%720;\n    return std::min(d, 720-d);",
        lambda i: round(2 * min(abs(i * 5.5 - 360 * k) for k in range(3))),
    ),
}

QUERIES = [
    ("sum all values", "s += v;", sum),
    ("sum their squares", "s += v*v;", lambda a: sum(x * x for x in a)),
    ("count odd values", "s += v%2;", lambda a: sum(x % 2 for x in a)),
    ("sum each value times its original i", "s += i*v;", None),
    ("compute their bitwise XOR", "s ^= v;", lambda a: reduce(xor, a)),
    (
        "count strict increases between successive values",
        "s += i > lo && v > value(i-1);",
        lambda a: sum(x < y for x, y in itertools.pairwise(a)),
    ),
    (
        "count adjacent equal pairs",
        "s += i > lo && v == value(i-1);",
        lambda a: sum(x == y for x, y in itertools.pairwise(a)),
    ),
    (
        "sum absolute changes between neighbors",
        "if (i > lo) s += std::abs(v-value(i-1));",
        lambda a: sum(abs(x - y) for x, y in itertools.pairwise(a)),
    ),
    ("return the largest value", "s = std::max(s,v);", max),
    (
        "count distinct values",
        "bool fresh = true;\n        for (int j = lo; j < i; ++j) fresh &= value(j) != v;\n        s += fresh;",
        lambda a: len(set(a)),
    ),
    (
        "compute the alternating sum starting positive",
        "s += (i-lo)%2 ? -v : v;",
        lambda a: sum(a[::2]) - sum(a[1::2]),
    ),
    (
        "count values equal to the first",
        "s += v == value(lo);",
        lambda a: a.count(a[0]),
    ),
    (
        "compute the gcd of all values (zero for all zeros)",
        "s = std::gcd(s,v);",
        lambda a: gcd(*a),
    ),
]


def tasks():
    for index, (family, (definition, code, oracle)) in enumerate(MAPS.items()):
        for query, step, aggregate in QUERIES[: 13 if index < 8 else 12]:
            prompt = (
                f"Implement int measure(int lo, int hi). For each i from lo through hi "
                f"(1 <= lo <= hi <= 100), compute {definition}. In increasing i order, "
                f"{query}. Return the result."
            )
            header = f"""#pragma once
#include <algorithm>
#include <cstdlib>
#include <numeric>

inline int value(int i) {{
    {code}
}}

inline int measure(int lo, int hi) {{
    int s = 0;
    for (int i = lo; i <= hi; ++i) {{
        int v = value(i);
        {step}
    }}
    return s;
}}"""
            checks = []
            for lo, hi in [
                (1, 1),
                (2, 8),
                (9, 31),
                (29, 60),
                (38, 43),
                (80, 98),
                (100, 100),
                (1, 100),
            ]:
                a = list(map(oracle, range(lo, hi + 1)))
                result = (
                    aggregate(a)
                    if aggregate
                    else sum(i * v for i, v in enumerate(a, lo))
                )
                checks.append(f"assert(measure({lo},{hi}) == {result});")
            yield family, prompt, header, "\n".join(checks)
