"""Integer stream policies for the Stock pool. Only local templates are executed here."""

from random import Random
from textwrap import indent


# name, contract, implementation, independent single-site changes
POLICIES = [
    ("peak_gaps", "Indices of strict interior peaks at least {k} above both neighbors, spaced at least {n} indices apart. Keep the earliest eligible peak.",
     """peaks = []
for i in range(1, len(xs) - 1):
    if xs[i] - max(xs[i-1], xs[i+1]) >= {k}:
        if not peaks or i - peaks[-1] >= {n}:
            peaks.append(i)
return peaks""",
     [("max(", "min(", "checks only the lower neighbor"),
      ("]) >= {k}", "]) > {k}", "excludes exact prominence"),
      ("append(i)", "append(xs[i])", "returns heights")]),

    ("window_dips", "Starting indices of complete length-{n} windows whose sum is at most -{k}.",
     """return [i for i in range(len(xs) - {n} + 1)
        if sum(xs[i:i+{n}]) <= -{k}]""",
     [(" + 1)", ")", "omits last window"),
      ("<= -", "< -", "excludes threshold ties"),
      ("sum(", "min(", "uses minimum instead of total")]),

    ("block_energy", "Sum of squares per nonoverlapping block of {n}, including a final partial block. Ignore magnitudes below {k}.",
     """return [sum(x*x for x in xs[i:i+{n}] if abs(x) >= {k})
        for i in range(0, len(xs), {n})]""",
     [("x*x", "abs(x)", "sums magnitudes"),
      ("abs(x)", "x", "drops negative contributions"),
      ("len(xs), {n}", "len(xs), 1", "overlaps blocks")]),

    ("credit_floor", "Starting at {n}, apply signed deltas, flooring the balance at zero after each. Count transitions from at least {k} to below {k}.",
     """amount = {n}
falls = 0
for x in xs:
    updated = max(0, amount + x)
    if amount >= {k} > updated:
        falls += 1
    amount = updated
return falls""",
     [("amount >=", "amount >", "misses descents from equality"),
      ("> updated", ">= updated", "counts landing on threshold"),
      ("amount + x", "amount - x", "inverts cash flow")]),

    ("delayed_changes", "Signed differences from {n} steps earlier in chronological order. Retain magnitudes of at least {k}.",
     """result = []
for i in range({n}, len(xs)):
    delta = xs[i] - xs[i-{n}]
    if abs(delta) >= {k}:
        result.append(delta)
return result""",
     [("i-{n}", "i-1", "uses previous sample"),
      ("abs(delta)", "delta", "only accepts rises"),
      (">=", ">", "drops threshold ties")]),

    ("capped_runs", "Lengths of contiguous runs of readings >= {k}, reporting at most {n} per run without splitting it.",
     """runs = []
size = 0
for x in xs:
    if x >= {k}:
        size = min(size + 1, {n})
    elif size:
        runs.append(size)
        size = 0
if size:
    runs.append(size)
return runs""",
     [(">=", ">", "breaks on equality"),
      ("min(size + 1, {n})", "size + 1", "ignores cap"),
      ("\n    if size:", "\n    if not size:", "inverts trailing flush")]),

    ("pulse_train", "Report each {n}th positive sample since the last pulse or reset. Values <= -{k} reset the counter. Return zero-based positions.",
     """hits = []
count = 0
for i, x in enumerate(xs):
    if x <= -{k}:
        count = 0
    elif x > 0:
        count += 1
        if count == {n}:
            hits.append(i)
            count = 0
return hits""",
     [("x > 0", "x >= 0", "counts zero"),
      ("== {n}", "== {n} - 1", "fires early"),
      ("<= -{k}", "< -{k}", "misses boundary reset")]),

    ("bucket_modes", "Bucket by floor division by {n}. Return bucket numbers appearing at least {k} times, sorted by descending count then ascending number.",
     """from collections import Counter
counts = Counter(x // {n} for x in xs)
return sorted((b for b in counts if counts[b] >= {k}),
              key=lambda b: (-counts[b], b))""",
     [("x // {n}", "int(x / {n})", "rounds toward zero"),
      (">=", ">", "drops minimum support"),
      (", b)", ", -b)", "reverses tie order")]),

    ("cyclic_charge", "Start at {k} modulo {cycle}. For each signed advance return the number of full turns, including negative turns. Carry the nonnegative remainder.",
     """phase = {k} % {cycle}
turns = []
for x in xs:
    full, phase = divmod(phase + x, {cycle})
    turns.append(full)
return turns""",
     [("phase + x", "phase - x", "reverses rotation"),
      ("append(full)", "append(phase)", "reports remainder"),
      ("x, {cycle}", "x, {cycle} + 1", "uses oversized cycle")]),

    ("rolling_rank", "For every sample, count how many of the previous {n} values exceed it by at least {k}.",
     """return [sum(y >= x + {k} for y in xs[max(0, i-{n}):i])
        for i, x in enumerate(xs)]""",
     [(">=", ">", "drops exact margin"),
      ("i-{n}", "i-1", "forgets older history"),
      ("x +", "x -", "reverses margin")]),

    ("rebate_total", "Ignore nonpositive prices. Sort descending and discount each {n}th item by {discount} down to zero. Return total payable.",
     """prices = sorted((x for x in xs if x > 0), reverse=True)
return sum(max(0, p - {discount}) if i % {n} == 0 else p
           for i, p in enumerate(prices, 1))""",
     [("reverse=True", "reverse=False", "cheapest items first"),
      ("prices, 1", "prices, 0", "discounts first item"),
      ("p -", "p +", "adds fee")]),

    ("hold_last", "A value >= {k} is valid. Replace invalid readings with the last valid reading for up to {n} consecutive misses, then None. No initial reading.",
     """last = None
age = 0
out = []
for x in xs:
    if x >= {k}:
        last = x
        age = 0
    else:
        age += 1
    out.append(last if age <= {n} else None)
return out""",
     [(">=", ">", "excludes minimum valid reading"),
      ("<= {n}", "< {n}", "expires early"),
      ("last = None", "last = 0", "assumes an initial zero")]),

    ("alternating_fold", "Sum consecutive blocks of {n} values with alternating signs starting positive. Include partial blocks. Return the total modulo {k} + 2.",
     """total = 0
for i, x in enumerate(xs):
    if (i // {n}) % 2:
        total -= x
    else:
        total += x
return total % ({k} + 2)""",
     [("i // {n}", "i", "alternates per item"),
      ("-=", "+=", "ignores odd blocks"),
      ("+ 2", "+ 1", "wrong modulus")]),

    ("water_release", "Start empty. Add each signed input, clamp to [0, {capacity}], then drain up to {k} units. Return drained volumes.",
     """level = 0
flow = []
for x in xs:
    level = max(0, min({capacity}, level + x))
    sent = min(level, {k})
    flow.append(sent)
    level -= sent
return flow""",
     [("level + x", "level - x", "reverses inflow"),
      ("min(level, {k})", "min(level, {k} - 1)", "underestimates drain rate"),
      ("max(0,", "max(1,", "forces minimum water")]),

    ("interleaved_debt", "Assign signed transactions round robin to {n} accounts each initially at {k}. Return the largest debt ever seen per account as nonnegative magnitudes.",
     """balances = [{k}] * {n}
debts = [0] * {n}
for i, x in enumerate(xs):
    j = i % {n}
    balances[j] += x
    debts[j] = max(debts[j], -balances[j])
return debts""",
     [("i %", "(i+1) %", "shifts account assignment"),
      ("+=", "-=", "reverses sign"),
      ("[{k}]", "[0]", "omits starting balance")]),

    ("band_entries", "Return indices where values enter the inclusive band [-{n}, {k}] from outside, beginning outside.",
     """inside = False
entries = []
for i, x in enumerate(xs):
    now = -{n} <= x <= {k}
    if now and not inside:
        entries.append(i)
    inside = now
return entries""",
     [("<= x", "< x", "open lower limit"),
      ("x <=", "x <", "open upper limit"),
      ("and not inside", "and inside", "detects continuation")]),

    ("median_spikes", "From each complete trailing window of {n} including the current value, flag the end index if the current value exceeds the lower median by at least {k}.",
     """flags = []
for stop in range({n}, len(xs)+1):
    window = sorted(xs[stop-{n}:stop])
    if xs[stop-1] - window[({n}-1)//2] >= {k}:
        flags.append(stop-1)
return flags""",
     [(">= {k}", "> {k}", "rejects ties"),
      ("stop-1)", "stop)", "one-based output"),
      ("({n}-1)//2", "-1", "uses maximum as baseline")]),

    ("trailing_balance", "Return the sum of the last {n} nonzero samples, each clipped to [-{k}, {k}].",
     """values = [max(-{k}, min(x, {k})) for x in xs if x]
return sum(values[-{n}:])""",
     [("if x]", "if x > 0]", "excludes negatives"),
      ("-{n}:", ":{n}", "takes prefix"),
      ("min(x, {k})", "x", "omits upper clip")]),

    ("pair_budget", "Count index pairs i < j at most {n} apart with absolute difference at most {k}.",
     """count = 0
for i, x in enumerate(xs):
    for y in xs[i+1:i+1+{n}]:
        if abs(x-y) <= {k}:
            count += 1
return count""",
     [("<= {k}", "< {k}", "strict tolerance"),
      ("i+1:", "i:", "includes self"),
      ("abs(x-y)", "x-y", "one-sided comparison")]),

    ("weighted_echo", "Return each sample plus {k} times the sample {n} positions back, using zero before the stream starts.",
     """return [x + ({k} * xs[i-{n}] if i >= {n} else 0)
        for i, x in enumerate(xs)]""",
     [("x +", "x -", "negative echo"),
      (">=", ">", "misses first echo"),
      ("i-{n}", "i-1", "uses immediate neighbor")]),
]


def _examples(name, code, edits, n, k, rng):
    """Choose short witnesses and freeze concrete oracle results in the suite."""
    functions = []
    for impl in [code] + [code.replace(a, b, 1) for a, b, _ in edits]:
        scope = {}
        exec(impl, scope)
        functions.append(scope[name])
    examples = [[], [k], [-n, k, 0, -k], [k] * (n+1) + [0] * (n+1)]
    probes = [[1]+[9]*(n-1), [1]*(n-1) + [-k, 1], [k]*n + [-k]*n,
              [-k] + [0]*(n-1), [0]*(n-1) + [k], [k+1]*k + [-1]*k]
    probes += [[rng.randint(-9, 9) for _ in range(rng.randint(3, 12))]
               for _ in range(100)]
    for mutant in functions[1:]:
        if not any(functions[0](xs) != mutant(xs) for xs in examples):
            witness = next((xs for xs in probes if functions[0](xs) != mutant(xs)), None)
            if witness is None:
                raise ValueError((name, n, k, edits))
            examples.append(witness)
    examples += probes[-2:]
    return [(xs, functions[0](xs)) for xs in examples]


def _suite(name, cases, variant):
    sections = [f"from solution import {name}"]
    groups = [("empty", cases[:1]), ("boundary", cases[1:4]), ("mixed", cases[4:])]
    for i, (label, group) in enumerate(groups):
        body = []
        if variant & (1 << i) and len(group) > 1:
            body = ["for samples, expected in ["]
            body.extend(f"    ({xs}, {expected})," for xs, expected in group)
            body += ["]:", f"    assert {name}(samples) == expected"]
        else:
            for xs, expected in group:
                if variant & 1:
                    body.extend([f"actual = {name}({xs})", f"assert actual == {expected}"])
                else:
                    body.append(f"assert {name}({xs}) == {expected}")
        sections.append(f"def test_{label}():\n" + indent("\n".join(body), "    "))
    if variant & 8:
        sections[1], sections[2] = sections[2], sections[1]
    return "\n\n\n".join(sections) + "\n"


def tasks():
    for name, contract, body, changes in POLICIES:
        for variant in range(16):
            n, k = 2 + variant // 4, 1 + variant % 4
            params = dict(n=n, k=k, capacity=n+k, cycle=n+3, discount=k+1)
            code = f"def {name}(xs: list[int]):\n" + indent(body.format(**params), "    ") + "\n"
            edits = [(a.format(**params), b.format(**params), bug) for a, b, bug in changes]
            cases = _examples(name, code, edits, n, k, Random(f"{name}{variant}"))
            description = f"Test {name} on integer lists. " + contract.format(**params)
            yield name, variant, description, code, edits, _suite(name, cases, variant)
