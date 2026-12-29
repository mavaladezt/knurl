"""Held-out interval policies. Compare selected sets over the entire input domain."""

DOMAINS = "eclipse tide bloom incubation frost migration solstice dormancy rainfall pollen".split()


def window(lang, name, i, clean):
    lo = 2 + i % 9
    hi = lo + 3 + i % 7
    mode = DOMAINS.index(name)
    # The contract specifies a discrete set independently of predicate syntax.
    sets = [
        range(lo, hi), range(lo+1, hi+1), range(lo, hi+1), range(lo+1, hi),
        (lo, hi), range(0, lo), range(hi, 32), range(lo, hi+1, 2),
        range(lo, hi), range(lo+1, hi+1),
    ]
    allowed = set(sets[mode])
    if mode >= 8:
        allowed = set(range(32)) - allowed
    labels = [
        "x >= L && x < H", "x > L && x <= H", "x >= L && x <= H",
        "x > L && x < H", "x == L || x == H", "x < L", "x >= H",
        "x >= L && x <= H && x % 2 == P", "x < L || x >= H", "x <= L || x > H",
    ]
    def predicate(a, b):
        return labels[mode].replace("L", str(a)).replace("H", str(b)).replace("P", str(lo % 2))

    a, b = lo, hi
    if not clean:
        if mode == 6 or (i % 2 and mode not in (5, 7)):
            b += 1
        else:
            a += 1
    def py(expr):
        return expr.replace("&&", "and").replace("||", "or")
    def selected(expr, start=0):
        # Only locally authored arithmetic expressions, never candidate text.
        return {x for x in range(start, start+32) if eval(py(expr), {"__builtins__": {}}, {"x": x})}
    old = predicate(lo, hi)
    new = predicate(a, b)
    actual = selected(new)
    if selected(old) != allowed or (actual == allowed) != clean:
        raise ValueError("window witness mismatch")
    comment = "#" if lang == "python" else "//"
    contract = f"{comment} For day 0..31, {name} is active exactly on days {sorted(allowed)}."
    signature = {
        "python": f"def {name}(day: int) -> bool:",
        "go": f"func {name}(day int) bool {{",
        "cpp": f"bool {name}(int day) {{",
        "typescript": f"function {name}(day: number): boolean {{",
        "rust": f"fn {name}(day: i32) -> bool {{",
    }[lang]
    def source(expr, offset):
        end = "" if lang in ("go", "python") else ";"
        bind = {"python":"", "go":"", "cpp":"int ", "typescript":"const ", "rust":"let "}[lang]
        op = ":=" if lang == "go" else "="
        code = [contract, signature, f"    {bind}x {op} day {offset}{end}", "",
                f"    {comment} Evaluate the seasonal calendar.", "",
                f"    return {py(expr) if lang == 'python' else expr}{end}"]
        if lang != "python":
            code.append("}")
        return ("package season\n\n" if lang == "go" else "") + "\n".join(code) + "\n"
    # Move to one-based days while preserving parity for alternating schedules.
    shifted = predicate(a+1, b+1)
    if mode == 7:
        shifted = shifted.rsplit(" ", 1)[0] + " " + str((lo+1) % 2)
    if {x-1 for x in selected(shifted, 1)} != actual:
        raise ValueError("shift mismatch")
    before, after = source(old, "+ 0"), source(shifted, "+ 1")
    reason = f"The one-based test maps back to exactly the required days {sorted(allowed)}."
    if not clean:
        day = min(actual ^ allowed)
        reason = f"Day {day} becomes {day+1}, so the new predicate returns {str(day in actual).lower()} instead of {str(day in allowed).lower()}."
    return before, after, None if clean else (9 if lang == "go" else 7), reason
