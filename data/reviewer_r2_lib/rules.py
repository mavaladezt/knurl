"""Small integer policies with exhaustive differential checks on the contract range."""

import ast
import operator
from functools import lru_cache

# All divisions below have nonnegative operands. Each row supplies the original
# policy, an equivalent rewrite and a near miss. Expressions run on integers.
POLICIES = (
    ("Charge for each started group of {n}.",
     "(x + {n} - 1) / {n}", "(x + {m}) / {n}", "(x + {n}) / {n}",
     "round up only partial groups", "it charges another group at exact multiples"),
    ("Give one bonus unit per {n} complete items, in addition to the items.",
     "x + x / {n}", "(x * {p}) / {n}", "x * ({p} / {n})",
     "keep the bonus until after multiplication", "integer division drops the bonus factor"),
    ("Only count items in full packs of {n}.",
     "x - x % {n}", "x / {n} * {n}", "x * {n} / {n}",
     "truncate to whole packs", "multiplying first includes unpacked items"),
    ("Return the number of unused slots in the last pack of {n}, zero for full packs.",
     "(x + {m}) / {n} * {n} - x", "({n} - x % {n}) % {n}", "{n} - x % {n}",
     "wrap zero slack to zero", "a full pack is counted as entirely empty"),
    ("Each pair of distinct items contributes {n}, regardless of order.",
     "x * (x - 1) / 2 * {n}", "{n} * (x * x - x) / 2", "{n} * (x * x + x) / 2",
     "exclude self pairs before halving", "it includes pairs of an item with itself"),
    ("Level one costs 1 and each subsequent level adds {n} to its price. Sum x levels.",
     "x + {n} * (x * (x - 1) / 2)", "x * (2 + (x - 1) * {n}) / 2", "x * (2 + x * {n}) / 2",
     "use the last price at offset x minus one", "the last price advances one step too far"),
    ("Return the zero-based slot after advancing {m} from x on a ring of {n}.",
     "(x + {m}) % {n}", "(x % {n} + {m}) % {n}", "x % {n} + {m}",
     "wrap again after advancing", "the advance can run past the last slot"),
    ("Round x divided by {n} to nearest, ties upward.",
     "(2 * x + {n}) / (2 * {n})", "(x + {half}) / {n}", "(x + {low}) / {n}",
     "round at the first remainder worth half a unit", "the rounding threshold is too high"),
    ("Remove one item from every complete group of {n}.",
     "x - x / {n}", "(x * {m} + {m}) / {n}", "x * {m} / {n}",
     "retain the incomplete group", "rounding down removes an extra item"),
    ("Count groups of {n} including one marker appended to x items.",
     "(x + 1 + {m}) / {n}", "1 + x / {n}", "(1 + x) / {n}",
     "reserve space for the marker", "it counts only full groups after appending"),
    ("Return the perimeter of a square of side x with an outer margin of {n} on all sides.",
     "4 * (x + 2 * {n})", "4 * x + 8 * {n}", "4 * x + 4 * {n}",
     "include two margins in each side", "it counts only one margin per side"),
    ("Compute the extra square area when a side grows from x to x plus {n}.",
     "(x + {n}) * (x + {n}) - x * x", "{n} * (2 * x + {n})", "2 * x * {n}",
     "account for both strips and the corner", "the new corner is missing"),
    ("Return the third digit in base {n}, counting units as the first digit.",
     "x / {n} / {n} % {n}", "(x / {square}) % {n}", "(x % {square}) / {n}",
     "shift away two digits before taking the remainder", "it selects the second digit"),
    ("Count completed blocks of {n} pairs. Ignore singletons.",
     "x / 2 / {n}", "x / {double}", "(x + 1) / {double}",
     "require two items in every pair", "the last singleton can complete a block"),
    ("Return the number of odd positions in 1 through x times {n}.",
     "(x - x / 2) * {n}", "((x + 1) / 2) * {n}", "x / 2 * {n}",
     "include the final odd position", "it loses the last position for odd lengths"),
    ("Keep only the last two base-{n} digits of x as an integer.",
     "x - x / {square} * {square}", "x % {square}", "x % {n} % {n}",
     "reduce modulo the square of the base", "repeating the same remainder keeps just one digit"),
    ("Return the sum of x consecutive integers starting at {n}.",
     "x * {n} + x * (x - 1) / 2", "(x * ({double} + x - 1)) / 2", "(({double} + x - 1) / 2) * x",
     "divide after summing both endpoints across all terms", "truncating the mean loses half units"),
)

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.floordiv, ast.Mod: operator.mod}


def expression(node, x, lang):
    if isinstance(node, ast.Name) and node.id == "x":
        return x, "x"
    if isinstance(node, ast.Constant):
        return node.value, str(node.value)
    a, left = expression(node.left, x, lang)
    b, right = expression(node.right, x, lang)
    op = type(node.op)
    symbol = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Mod: "%", ast.Div: "/"}[op]
    if op in (ast.Div, ast.Mod):
        if a < 0 or b <= 0:
            raise ValueError("nonportable division")
        if lang == "python" and op is ast.Div:
            symbol = "//"
    code = f"({left} {symbol} {right})"
    if lang == "typescript" and op is ast.Div:
        code = "Math.floor" + code
    return OPS[op](a, b), code


@lru_cache(None)
def check(source, lang):
    tree = ast.parse(source, mode="eval").body
    return [expression(tree, x, lang)[0] for x in range(101)], expression(tree, 0, lang)[1]


def rule(lang, name, i, clean):
    n = 3 + (i // len(POLICIES)) % 7
    policy, original, good, bad, proof, cause = POLICIES[i % len(POLICIES)]
    params = dict(n=n, m=n-1, p=n+1, square=n*n, double=2*n, half=n//2, low=n//2-1)
    expected, old = check(original.format(**params), lang)
    actual, new = check((good if clean else bad).format(**params), lang)
    if (expected == actual) != clean:
        raise ValueError(policy)

    # The change moves the fixed fee
    # into the caller. Existing callers only use the total.
    fee = 1 + (i // 3) % 19
    suffix = f"{name}_{n}"
    helper = f"units_{suffix}"
    total = f"total_{suffix}"
    header, start, end, term = {
        "python": ("", "def %s(x: int) -> int:", "", ""),
        "typescript": ("", "function %s(x: number): number {", "}", ";"),
        "go": ("package pricing\n\n", "func %s(x int) int {", "}", ""),
        "rust": ("", "fn %s(x: i32) -> i32 {", "}", ";"),
        "cpp": ("", "int %s(int x) {", "}", ";"),
    }[lang]
    prefix = "#" if lang == "python" else "//"
    contract = (f"{prefix} {name.replace('_', ' ')}: integer x in 0..100 inclusive. "
                + policy.format(**params) + f"\n{prefix} Only {total} has callers outside this file. Add a flat fee of {fee} once.\n")

    def render(formula, moved):
        add = f" + {fee}"
        units_body = (start % helper + "\n"
                      + f"    return {formula}{'' if moved else add}{term}\n{end}\n")
        total_body = (start % total + "\n"
                      + f"    return {helper}(x){add if moved else ''}{term}\n{end}\n")
        bodies = [units_body, total_body]
        if i % 2 and lang != "cpp":
            bodies.reverse()
        return header + contract + "\n".join(bodies)

    before, after = render(old, False), render(new, True)
    if clean:
        return before, after, None, f"The rewritten units {proof}. {total} still adds {fee} exactly once."
    witness = next(x for x in range(101) if expected[x] != actual[x])
    reason = (f"At x = {witness}, {total} returns {actual[witness] + fee} instead of "
              f"{expected[witness] + fee} because {cause}.")
    line = next(j for j, s in enumerate(after.splitlines(), 1) if s.strip().startswith("return " + new))
    return before, after, line, reason
