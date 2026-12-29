"""Optional readings. Move the default across an arithmetic transformation."""
from .rules import POLICIES, check


def optional(lang, name, i, clean):
    policy, formula, *_ = POLICIES[i % 17]
    n = 3 + i // 17 % 7
    params = dict(n=n, m=n-1, square=n*n)
    _, code = check(formula.format(**params), lang)
    default = 1 + i % 37
    # The public wrapper owns the missing-value contract.
    header, signature, wrapper, test, unwrap, end, term = {
        "python": ("", "def calculate(x: int) -> int:", f"def {name}(v: int | None) -> int:", "v is None", "int(v)", "", ""),
        "typescript": ("", "function calculate(x: number): number {", f"function {name}(v: number | null): number {{", "v === null", "v!.valueOf()", "}", ";"),
        "go": ("package readings\n\n", "func calculate(x int) int {", f"func {name}(v *int) int {{", "v == nil", "*v", "}", ""),
        "rust": ("", "fn calculate(x: i32) -> i32 {", f"fn {name}(v: Option<i32>) -> i32 {{", "v.is_none()", "v.unwrap()", "}", ";"),
        "cpp": ("", "int calculate(int x) {", f"int {name}(const int* v) {{", "v == nullptr", "*v", "}", ";"),
    }[lang]
    comment = "#" if lang == "python" else "//"
    contract = (f"{comment} {name}: x in 0..100. {policy.format(**params)}\n"
                f"{comment} An absent reading must return {default}. Only {name} is public.\n")
    def render(moved):
        # Move the surcharge from the helper to the wrapper.
        fee = 1 + i % 8
        guard = f"if {test}: return {default}" if lang == "python" else (
            f"if {test} {{ return {default}{term} }}" if lang in ("go", "rust")
            else f"if ({test}) return {default};")
        helper = f"{signature}\n    return {code}{'' if moved else f' + {fee}'}{term}\n{end}\n"
        body = [wrapper]
        if clean or not moved:
            body.append("    " + guard)
        body.append(f"    return calculate({unwrap}){f' + {fee}' if moved else ''}{term}")
        return header + contract + f"{comment} Add {fee} only for present readings.\n" + helper + "\n\n" + "\n".join(body) + "\n" + end + "\n"
    before, after = render(False), render(True)
    target = next(j for j, s in enumerate(after.splitlines(), 1) if "return calculate(" in s)
    if clean:
        reason = f"{name} still returns {default} for missing data. The surcharge of {1+i%8} applies once to each present reading."
    else:
        reason = f"Without the {test} branch, {name} evaluates {unwrap} for a missing reading and fails instead of returning {default}."
    return before, after, None if clean else target, reason
