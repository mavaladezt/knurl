"""Linearizability cases. All individual accesses are synchronized."""

from difflib import unified_diff

# Each transition is a pure function on a bounded integer state. A pair
# of overlapping calls must still compose in one of the two serial orders.
_RULES = (
    ("credit", "add x", "{s} + x", lambda s, x: s + x),
    ("debit", "subtract x", "{s} - x", lambda s, x: s - x),
    ("scale", "multiply by x", "{s} * x", lambda s, x: s * x),
    ("enable", "set the bits in x", "{s} | x", lambda s, x: s | x),
    ("toggle", "flip the bits in x", "{s} ^ x", lambda s, x: s ^ x),
    ("advance", "advance by x modulo 100", "({s} + x) % 100", lambda s, x: (s + x) % 100),
    ("append", "append decimal digit x", "{s} * 10 + x", lambda s, x: s * 10 + x),
)


def _body(lang, key, start, spec, guard, rhs):
    # The preflight read allows a no-op to linearize at that read.
    if lang == "python":
        return f"""import threading

# {spec}
lock = threading.Lock()
value = {start}

def {key}(x: int) -> None:
    global value
{guard}    with lock:
        # Serialize changes to the shared register.
        current = value
        value = {rhs}
"""
    if lang == "typescript":
        return f"""// {spec}
let value = {start};

export async function {key}(x: number): Promise<void> {{
{guard}    await Promise.resolve();
    // This block runs synchronously on the event loop.
    const current = value;
    value = {rhs};
}}
"""
    if lang == "go":
        return f"""package register

import "sync"

// {spec}
var mu sync.Mutex
var value = {start}

func {key}(x int) {{
{guard}    mu.Lock()
    defer mu.Unlock()
    current := value
    value = {rhs}
}}
"""
    if lang == "rust":
        return f"""use std::sync::Mutex;

// {spec}
static VALUE: Mutex<i32> = Mutex::new({start});

pub fn {key}(x: i32) {{
{guard}    let mut slot = VALUE.lock().unwrap();
    // Keep the guard until commit.
    let current = *slot;
    *slot = {rhs};
}}
"""
    if lang == "cpp":
        return f"""#include <mutex>

// {spec}
static std::mutex mu;
static int value = {start};

void {key}(int x) {{
{guard}    std::lock_guard<std::mutex> hold(mu);
    // Serialize changes to the shared register.
    const int current = value;
    value = {rhs};
}}
"""
    raise ValueError(lang)


def race(lang, name, i, clean, optimistic=False):
    operation, description, expr, apply = _RULES[i % len(_RULES)]
    # Different registers measure their inputs in different units.
    # Bound the input conversion to a digit for every transition.
    shift = i // 7
    if shift:
        description = description.replace(" x", f" ((x + {shift}) % 10)")
        expr = expr.replace("x", f"((x + {shift}) % 10)")
    start = 16 + 8 * (i // len(_RULES) % 9)
    a, b = ((2, 5), (3, 4), (4, 2), (5, 3))[i // 7 % 4]
    first, stale = apply(start, a), apply(start, b)
    forward, reverse = apply(first, b), apply(stale, a)
    assert first != start and stale != start and stale not in (forward, reverse)

    key = f"{operation}_{name}"
    spec = (f"Atomically {description} on each call. Inputs are digits 0..9; "
            "all serial intermediate results fit in 0..10000.")
    preview = expr.format(s="snapshot")
    guard = {
        "python": f"""    # Avoid committing a no-op.
    with lock:
        snapshot = value
    if ({preview}) == snapshot:
        return
""",
        "typescript": f"""    const snapshot = value;
    if (({preview}) === snapshot) return;
""",
        "go": f"""    // Skip the commit for a no-op.
    mu.Lock()
    snapshot := value
    mu.Unlock()
    if ({preview}) == snapshot {{ return }}
""",
        "rust": f"""    let snapshot = *VALUE.lock().unwrap();
    if ({preview}) == snapshot {{ return; }}
""",
        "cpp": f"""    int snapshot;
    {{
        std::lock_guard<std::mutex> read(mu);
        snapshot = value;
    }}
    if (({preview}) == snapshot) return;
""",
    }[lang]
    before = _body(lang, key, start, spec, "", expr.format(s="current"))
    # Keep current live even in Go. The extra check is safe under the
    # lock, but does not fix a commit computed from an outdated value.
    live = expr.format(s="current")
    rhs = live if clean else preview
    condition = {
        "python": f"        if ({live}) != current:\n            value = {rhs}",
        "go": f"    if ({live}) != current {{ value = {rhs} }}",
        "rust": f"    if ({live}) != current {{ *slot = {rhs}; }}",
        "cpp": f"    if (({live}) != current) value = {rhs};",
        "typescript": f"    if (({live}) !== current) value = {rhs};",
    }[lang]
    if optimistic:
        # Optimistic fast path. A failed comparison must fall back to
        # applying the operation to the live register, even for two writers.
        fallback = live if clean else "current"
        condition = {
            "python": f"        value = ({preview}) if current == snapshot else ({fallback})",
            "go": f"    if current == snapshot {{ value = {preview} }} else {{ value = {fallback} }}",
            "rust": f"    *slot = if current == snapshot {{ {preview} }} else {{ {fallback} }};",
            "cpp": f"    value = current == snapshot ? ({preview}) : ({fallback});",
            "typescript": f"    value = current === snapshot ? ({preview}) : ({fallback});",
        }[lang]
        if first in (forward, reverse):
            raise ValueError("lost operation is not observable")
    assert forward != first
    lines = _body(lang, key, start, spec, guard, rhs).splitlines()
    target = next(j for j, line in enumerate(lines)
                  if line.strip().startswith(("value = " + rhs, "*slot = " + rhs)))
    lines[target] = condition
    after = "\n".join(lines) + "\n"
    hunks = sum(line.startswith("@@") for line in unified_diff(
        before.splitlines(), after.splitlines(), n=1))
    assert 2 <= hunks <= 4
    if clean:
        scope = "after await without another yield" if lang == "typescript" else "under the write lock"
        return before, after, None, (
            f"The early return in {key} is valid at the snapshot because {preview} leaves it unchanged. "
            f"The commit computes {live} {scope}.")
    a, b = (a - shift) % 10, (b - shift) % 10
    expected = str(forward) if forward == reverse else f"{forward} or {reverse}"
    reason = (f"Two calls to {key} with {a} and {b} can both read {start} before either commits. "
              f"The second writes {stale} from the stale snapshot over {first}, "
              f"although serial execution gives {expected}.")
    if optimistic:
        reason = (f"Both calls can read {start} before the call with {a} commits {first}. "
                  f"The mismatch branch drops the call with {b}, leaving {first} instead of {expected}.")
    return before, after, target + len(condition.splitlines()), reason
