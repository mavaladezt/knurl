"""Paired clean-room changes. Contracts live in the original source."""
import json
import random
import sys
from dataclasses import asdict
from difflib import unified_diff
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verifier.reviewer_sandbox import EXT, RETRY, ReviewTask, initial_messages

# Each filter has a boundary witness where the two predicates disagree.
FILTERS = [
    ("large", "x >= 20", "x > 20", 20),
    ("small", "x < 12", "x <= 12", 12),
    ("regular", "x % 5 == 0", "x % 5 != 0", 5),
    ("premium", "x * x > 81", "x * x >= 81", 9),
    ("tier", "x / 10 == 3", "x / 10 == 2", 31),
    ("odd", "x % 2 != 0", "x % 2 == 0", 3),
    ("discount", "x + 7 <= 40", "x + 7 < 40", 33),
    ("overflow", "2 * x >= 90", "2 * x > 90", 45),
    ("tail", "x % 10 > 6", "x % 10 >= 6", 6),
    ("special", "x == 42", "x != 42", 42),
]
MATCH = {"large": 20, "small": 11, "regular": 5, "premium": 10, "tier": 31,
         "odd": 3, "discount": 33, "overflow": 45, "tail": 7, "special": 42}

# name, initial value, update, contract
FOLDS = [
    ("count", 0, "total + 1", "count matching readings"),
    ("sum", 0, "total + x", "sum matching readings"),
    ("energy", 0, "total + x * x", "sum squares of matches"),
    ("last", 0, "x", "return the last match or zero"),
    ("rolling", 0, "(total * 31 + x) % 997", "fold matches from zero as (31 * total + x) modulo 997"),
    ("charge", 0, "total + x + 2", "sum each match with a fee of two per match"),
    ("parity", 0, "1 - total", "return one for an odd match count, zero otherwise"),
    ("budget", 10000, "total - x", "subtract every match from a budget of 10000"),
    ("pairs", 0, "total + x * (x - 1) / 2", "sum the number of unordered pairs within each matching group"),
]

# Emit simple structured statements from indentation. @ marks the reviewed line.
def render(lang, name, contract, body, optional=False):
    args = {
        "python": ("xs: list[int]", "item: int | None"),
        "rust": ("xs: &[i32]", "item: Option<i32>"),
        "typescript": ("xs: number[]", "item: number | null"),
        "go": ("xs []int", "item *int"),
        "cpp": ("const std::vector<int>& xs", "std::optional<int> item"),
    }[lang][optional]
    header, loop, decl = {
        "python": (f"def {name}({args}) -> int", "for x in xs", ""),
        "rust": (f"pub fn {name}({args}) -> i32", "for &x in xs", "let mut "),
        "typescript": (f"export function {name}({args}): number", "for (const x of xs)", "let "),
        "go": (f"func {name}({args}) int", "for _, x := range xs", ""),
        "cpp": (f"int {name}({args})", "for (int x : xs)", "int "),
    }[lang]
    py = lang == "python"
    lines = {"go": ["package meter", ""], "cpp": ["#include <optional>" if optional else "#include <vector>", ""]}.get(lang, [])
    lines += [("# " if py else "// ") + contract, header + (":" if py else " {")]
    depth = 1
    hint = None
    for raw in body + [""]:
        level = len(raw) - len(raw.lstrip()) + 1 if raw else 0
        while depth > level:
            depth -= 1
            if not py:
                lines.append("    " * depth + "}")
        if not raw:
            break
        s = raw.strip()
        if s.startswith("@"):
            hint = len(lines) + 1
            s = s[1:]
        if s.startswith("var "):
            s = decl + s[4:]
            if lang == "go":
                s = s.replace(" = ", " := ", 1)
        if s == "loop" or s.startswith("if "):
            if s == "loop":
                s = loop
            elif lang in ("cpp", "typescript"):
                s = "if (" + s[3:] + ")"
            s += ":" if py else " {"
            depth += 1
        elif lang not in ("go", "python"):
            s += ";"
        if py:
            s = s.replace(" / ", " // ")
        elif lang == "typescript":
            if s.startswith("return ") and " / " in s:
                s = "return " + s[7:].replace("(units / 10)", "Math.floor(units / 10)")
                if "Math.floor" not in s:
                    s = "return Math.floor(" + s[7:] + ")"
            s = s.replace("x / 10", "Math.floor(x / 10)").replace(" == ", " === ").replace(" != ", " !== ")
        lines.append("    " * level + s)
    return "\n".join(lines) + "\n", hint


def examples(lang, held):
    domain = "Up to 100 integer readings in 1..100. "
    if held:
        yield from eval_examples(lang)
        return
    for key, test, wrong, x in FILTERS:
        for op, seed, update, goal in FOLDS:
            name = op + "_" + key
            spec = domain + f"For {test} (integer arithmetic), {goal}."
            # Replace an inverted guard with a positive branch.
            old = [f"var total = {seed}", "loop", f" if !({test})", "  continue",
                   f" total = {update}", "return total"]
            if lang == "python":
                old[2] = old[2].replace("!", "not ", 1)
            before = render(lang, name, spec, old)[0]
            if op in {"energy", "budget", "pairs", "charge"}:
                # Keep the filter correct and vary the accounting instead.
                broken = {"energy": "total + x", "budget": "total + x",
                          "pairs": "total + x * (x + 1) / 2",
                          "charge": "total + x + 1"}[op]
                variants = [render(lang, name, spec, [old[0], "loop", " if " + test,
                            "  @total = " + expr, "return total"]) for expr in (update, broken)]
                yield (name, before, variants, "logic_bug",
                       f"The positive guard selects the same readings and retains {update}.",
                       f"For [{MATCH[key]}] the update uses {broken} instead of {update}, changing the result.",
                       {"energy": "missing_square", "budget": "wrong_sign",
                        "pairs": "wrong_pair_formula", "charge": "wrong_fee"}[op])
                continue
            variants = [render(lang, name, spec, [old[0], "loop", " @if " + cond,
                        "  " + old[4].strip(), "return total"]) for cond in (test, wrong)]
            yield (name, before, variants, "logic_bug",
                   f"The positive guard selects exactly {test} and preserves the update order.",
                   f"The new guard disagrees with {test} at x = {x}, changing the result for [{x}].", filter_pattern(key))
    missing, read = {
        "python": ("item is None", "item"), "rust": ("item.is_none()", "item.unwrap()"),
        "typescript": ("item == null", "item!.valueOf()"), "go": ("item == nil", "*item"),
        "cpp": ("!item.has_value()", "item.value()"),
    }[lang]
    transforms = ["x + 1", "2 * x", "x * x", "100 - x", "x % 7", "x * (x + 1)",
                  "x / 10", "x + x % 2", "x * x * x"]
    for i, expr in enumerate(transforms):
        if lang == "typescript" and expr == "x / 10":
            expr = "Math.floor(x * 0.1)"
        name = "normalize_" + str(i)
        spec = f"For integers x in 1..100 return {expr} (integer arithmetic), or zero when absent."
        guard = ["if " + missing, " return 0"]
        result = "return " + expr.replace("x", "(" + read + ")")
        baseline = guard + [result]
        compute = "@var value = " + expr.replace("x", "(" + read + ")")
        good = guard + [compute, "return value"]
        bad = [compute] + guard + ["return value"]
        before = render(lang, name, spec, baseline, True)[0]
        variants = [render(lang, name, spec, body, True) for body in (good, bad)]
        yield (name, before, variants, "null_safety",
               "The absence check returns zero before evaluating the transformation.",
               "The transformation uses an absent item before checking it, violating the zero fallback.", "unchecked_absence")
    yield counter(lang)


def filter_pattern(key):
    if key in {"regular", "odd", "special"}:
        return "inverted_filter"
    return "wrong_tier" if key == "tier" else "filter_boundary"


# Each scenario is translated twice. The two patches share a refactor and
# differ only at the marked edit. Witnesses exercise the semantic difference.
# name, bug class, contract, original, refactor, faulty line, witness, reason
CASES = [
    ("first_drop", "stale_predecessor", "Return the first value below its predecessor or zero.",
     "var prev = 0;loop; if x < prev;  return x; prev = x;return 0",
     "var prev = 0;loop; var prior = prev; @prev = x; if prior > x;  return x;return 0",
     "prev = prior", [4, 2], "The saved predecessor never advances."),
    ("longest_run", "missing_reset", "Return the longest consecutive run above 10.",
     "var best = 0;var streak = 0;loop; streak = streak + 1; if x <= 10;  streak = 0; if streak > best;  best = streak;return best",
     "var best = 0;var run = 0;loop; if x <= 10;  @run = 0;  continue; run = run + 1; if best < run;  best = run;return best",
     "run = best", [11, 1, 12], "Carrying the peak across a separator joins separate runs."),
    ("quota", "skip_instead_of_stop", "Return the length of the longest prefix with sum at most 50.",
     "var cost = 0;var used = 0;loop; cost = cost + x; if cost > 50;  return used; used = used + 1;return used",
     "var left = 50;var used = 0;loop; if left < x;  @break; left = left - x; used = used + 1;return used",
     "continue", [40, 20, 5], "Skipping an oversized entry allows a non-prefix selection."),
    ("bid_winner", "wrong_tiebreak", "Two bids in seat order. Return the winning seat (1 or 2), earliest wins ties.",
     "if xs[1] > xs[0]; return 2;return 1",
     "var lead = xs[0] - xs[1];if lead == 0; @return 1;if lead < 0; return 2;return 1",
     "return 2", [7, 7], "The tie branch awards the later seat."),
    ("pack_cost", "premature_truncation", "Two values, units and price per ten. Return the total rounded down.",
     "var cost = xs[0] * xs[1];return cost / 10",
     "var units = xs[0];var rate = xs[1];@return (units * rate) / 10",
     "return (units / 10) * rate", [15, 4], "Dividing before multiplication discards partial packs."),
    ("volume", "saturation_overshoot", "Return the final volume after applying boosts from zero, capped at 80.",
     "var level = 0;loop; level = level + x; if level > 80;  level = 80;return level",
     "var level = 0;loop; level = level + x; if level >= 80;  @return 80;return level",
     "return level", [70, 20], "Early exit exposes the overshoot instead of the limit."),
    ("wire_word", "byte_order", "Pack two bytes in network order, first byte most significant.",
     "return xs[0] * 256 + xs[1]",
     "var high = xs[0];var low = xs[1];@return (high << 8) | low",
     "return (low << 8) | high", [2, 3], "The shift puts the second byte in the high position."),
    ("parse_status", "swallowed_error", "Return -1 if any status is 99, otherwise return the final status or zero.",
     "var last = 0;var failed = 0;loop; if x == 99;  failed = 1; last = x;if failed == 1; return -1;return last",
     "var last = 0;loop; if x == 99;  @return -1; last = x;return last",
     "return last", [3, 99], "A parse failure returns a previous success."),
    ("prefix_cost", "destructive_update", "Return the sum before the final entry, or zero if empty.",
     "var total = 0;var last = 0;loop; total = total + x; last = x;return total - last",
     "var prefix = 0;var total = 0;loop; var next = total + x; @prefix = total; total = next;return prefix",
     "prefix = next", [5, 8], "The snapshot includes the current entry instead of the previous total."),
    ("combinations", "wrong_identity", "Return the product modulo 1000, including the empty product of one.",
     "var result = 1;loop; result = (result * x) % 1000;return result",
     "@var product = 1;loop; var next = product * x; product = next % 1000; if product == 0;  break;return product",
     "var product = 0", [3], "Zero annihilates every factor."),
    ("dedup", "duplicate_counting", "Sorted input. Return the number of distinct values.",
     "var last = 0;var size = 0;loop; if last != x;  size = size + 1; last = x;return size",
     "var last = 0;var count = 0;loop; if last == x;  @continue; last = x; count = count + 1;return count",
     "count = count + 1", [3, 3], "The duplicate branch counts a repeated key and falls through."),
    ("permissions", "mask_any_vs_all", "One flags word. Return one if both low bits are set, otherwise zero.",
     "if xs[0] % 4 == 3; return 1;return 0",
     "var bits = xs[0] & 3;@if bits == 3; return 1;return 0",
     "if bits != 0", [2], "Testing for any bit accepts partial access."),
    ("clock_face", "wrong_modulus_origin", "One hour. Convert to a 1 through 12 dial.",
     "var hour = xs[0] % 12;if hour == 0; return 12;return hour",
     "var hour = xs[0];@var offset = hour - 1;return offset % 12 + 1",
     "var offset = hour", [12], "The modulo calculation requires a zero-based offset."),
    ("invoice", "fee_order", "Two amounts, subtotal and fee. Double the subtotal only, then add the fee.",
     "return xs[0] + xs[0] + xs[1]",
     "var subtotal = xs[0];var fee = xs[1];@return subtotal * 2 + fee",
     "return (subtotal + fee) * 2", [8, 2], "The multiplier also applies to the fixed fee."),
    ("batch_count", "missing_final_flush", "Return the number of batches of three entries, including a partial final batch.",
     "var size = 0;loop; if x > 0;  size = size + 1;return (size + 2) / 3",
     "var batches = 0;var pending = 0;loop; if x > 0;  pending = pending + 1; if pending == 3;  batches = batches + 1;  pending = 0;if pending > 0; @return batches + 1;return batches",
     "return batches", [2, 4], "The final partial batch is never counted."),
]


def eval_examples(lang, all_cases=False):
    for i, (name, pattern, spec, old, new, fault, witness, reason) in enumerate(CASES):
        if not all_cases and (i - list(EXT).index(lang)) % 5 not in (0, 2):
            continue
        contract = "Up to 100 integers in 1..100. " + spec

        def build(body):
            return render(lang, name, contract, body.split(";"))

        before = build(old)[0]
        broken = [s.split("@")[0] + "@" + fault if "@" in s else s for s in new.split(";")]
        variants = [build(new), build(";".join(broken))]
        yield name, before, variants, "logic_bug", spec, f"For {witness}, {reason[0].lower() + reason[1:]}", pattern


def validation_examples(lang):
    for key, test, wrong, x in FILTERS[:6]:
        name = "weighted_" + key
        spec = f"Up to 100 integers in 1..100. Sum twice each x satisfying {test} (integer arithmetic)."
        old = ["var score = 0", "loop", " if " + test, "  score = score + x", "return score * 2"]
        variants = [render(lang, name, spec, [
            "var score = 0", "loop", " var points = 2 * x", " @if " + cond,
            "  score = score + points", "return score"]) for cond in (test, wrong)]
        yield (name, render(lang, name, spec, old)[0], variants, "logic_bug",
               "Factoring out the doubled weight preserves the predicate and score.",
               f"The predicate changes the score at x = {x}.", filter_pattern(key))


def counter(lang):
    header, good, bad = {
        "python": ("import threading\nlock = threading.Lock()\ntotal = 0\n\ndef tick():\n    global total",
                   "with lock:\n        total += 1", "with lock:\n        old = total\n    with lock:\n        total = old + 1"),
        "go": ('package meter\n\nimport "sync/atomic"\n\nfunc tick(total *atomic.Int64) {',
               "total.Add(1)", "total.Store(total.Load() + 1)"),
        "rust": ("use std::sync::atomic::{AtomicI32, Ordering::Relaxed};\npub fn tick(total: &AtomicI32) {",
                 "total.fetch_add(1, Relaxed);", "total.store(total.load(Relaxed) + 1, Relaxed);"),
        "cpp": ("#include <atomic>\nvoid tick(std::atomic<int>& total) {",
                "total.fetch_add(1);", "total.store(total.load() + 1);"),
        "typescript": ("export function tick(total: Int32Array) {",
                       "Atomics.add(total, 0, 1);", "Atomics.store(total, 0, Atomics.load(total, 0) + 1);"),
    }[lang]
    prefix = ("# " if lang == "python" else "// ") + "Concurrent callers each increment the shared counter once (slot zero for arrays).\n" + header + "\n    "
    end = "\n" if lang == "python" else "\n}\n"
    original = "raise NotImplementedError" if lang == "python" else "return" if lang == "go" else "return;"
    return ("tick", prefix + original + end,
            [(prefix + s + end, prefix.count("\n") + 1) for s in (good, bad)],
            "concurrency_race", "The entire increment is atomic with respect to other callers.",
            "Two callers can read the same value and overwrite one increment.", "lost_increment")


def answer(reject, category, line, reason):
    obj = dict(verdict="reject" if reject else "approve", category=category if reject else "clean",
               line=line if reject else None, reason=reason)
    return {"role": "assistant", "content": "```json\n" + json.dumps(obj) + "\n```"}


def generate(held=False, *, validation=False):
    rows = []
    rng = random.Random(143)
    for lang, ext in EXT.items():
        recover = [set(rng.sample(range(100), 20)) for _ in range(2)]
        catalog = validation_examples(lang) if validation else examples(lang, held)
        for i, (name, before, variants, category, ok, bad, pattern) in enumerate(catalog):
            path = "meter." + ext
            for reject, (after, line) in enumerate(variants):
                patch = "".join(unified_diff(before.splitlines(True), after.splitlines(True),
                                             "a/" + path, "b/" + path, n=100))
                family = lang + "-" + name
                task = ReviewTask(f"{family}-{reject}", family, lang, path, patch, before,
                                  "reject" if reject else "approve", category if reject else "clean",
                                  line if reject else None, bad if reject else ok)
                row = asdict(task)
                row["bug_class"] = pattern
                if not held:
                    messages = initial_messages(task)
                    if not validation and i in recover[reject]:
                        messages += [dict(answer(not reject, category, line, ok if reject else bad), weight=0),
                                     {"role": "user", "content": RETRY}]
                    row["messages"] = messages + [answer(reject, category, line, task.explanation)]
                rows.append(row)
    rng.shuffle(rows)
    return rows


if __name__ == "__main__":
    for split in ("train", "val", "eval"):
        path = ROOT / "data" / f"{split}_reviewer_v1.jsonl"
        rows = generate(split == "eval", validation=split == "val")
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
