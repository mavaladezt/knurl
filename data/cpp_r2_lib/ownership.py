"""Compositional C++20 specifications with independent Python test oracles."""

from itertools import product


def vector(xs):
    return "{" + ", ".join(map(str, xs)) + "}"


def header(includes, code):
    return (
        "#pragma once\n"
        + "".join(f"#include <{h}>\n" for h in includes.split())
        + "\n"
        + code
    )


SAMPLES = [[], [0], [-9], [4, -3, 0, 4, 5, -8, 1, 2, -1], list(range(-11, 12))]


def routes():
    """Vary the lifetime and identity contract independently of selection."""
    owner = "std::unique_ptr<int>"
    shared = "std::shared_ptr<int>"
    opt = "std::optional<int>"
    var = "std::variant<int, std::string>"
    # family, element, headers, setup expression, guard, value, action, contract, check
    cases = [
        (
            "unique_transfer",
            owner,
            "memory",
            "std::make_unique<int>(n)",
            "item",
            "*item",
            "out.push_back(std::move(item));",
            "Transfer the original owners into the result, leaving nulls at their old positions.",
            "assert(!src[i] && result[j++].get() == raw);",
        ),
        (
            "unique_clone",
            owner,
            "memory",
            "std::make_unique<int>(n)",
            "item",
            "*item",
            "out.push_back(std::make_unique<int>(x));",
            "Deep-copy those pointees into new owners without changing the input.",
            "assert(src[i].get() == raw && result[j] && result[j].get() != raw && *result[j] == n); ++j;",
        ),
        (
            "shared_alias",
            shared,
            "memory",
            "std::make_shared<int>(n)",
            "item",
            "*item",
            "out.push_back(item);",
            "Share ownership with the source, leaving it intact.",
            "assert(src[i].get() == raw && result[j++].get() == raw && src[i].use_count() == 2);",
        ),
        (
            "weak_observers",
            shared,
            "memory",
            "std::make_shared<int>(n)",
            "item",
            "*item",
            "out.emplace_back(item);",
            "Return non-owning weak observers. Do not mutate the input.",
            "assert(src[i].get() == raw && src[i].use_count() == 1 && result[j++].lock().get() == raw);",
        ),
        (
            "optional_drain",
            opt,
            "optional",
            "n",
            "item.has_value()",
            "*item",
            "out.push_back(x);\n            item.reset();",
            "Extract integers and disengage just those slots.",
            "assert(!src[i] && result[j++] == n);",
        ),
        (
            "variant_tagging",
            var,
            "variant string",
            "n",
            "std::holds_alternative<int>(item)",
            "std::get<int>(item)",
            'out.push_back(x);\n            item = std::string("taken");',
            'Extract integers and replace those entries with the string "taken".',
            'assert(std::get<std::string>(src[i]) == "taken" && result[j++] == n);',
        ),
        (
            "borrowed_span",
            "int",
            "span functional",
            "n",
            "",
            "item",
            "out.emplace_back(item);",
            "Return mutable references to the actual elements, without changing them.",
            "assert(&result[j++].get() == &src[i] && src[i] == n);",
        ),
        (
            "integral_projection",
            "T",
            "concepts",
            "n",
            "",
            "item",
            "out.push_back(x);",
            "Copy these elements without changing the input. Constrain T to signed integral types.",
            "assert(src[i] == n && result[j++] == n);",
        ),
        (
            "view_tokens",
            "std::string_view",
            "string_view string",
            "std::to_string(n)",
            "",
            "std::stoi(std::string(item))",
            "out.push_back(item);",
            "Return the same views, preserving their backing addresses. Each view is a decimal integer.",
            "assert(result[j].data() == src[i].data() && result[j] == src[i]); ++j;",
        ),
        (
            "move_partition",
            owner,
            "memory",
            "std::make_unique<int>(n)",
            "item",
            "*item",
            "out.push_back(std::move(item));",
            "Move their owners to the result, then erase all nulls from the input, preserving order.",
            "assert(result[j++].get() == raw);",
        ),
    ]
    for family, elem, inc, init, guard, read, action, contract, check in cases:
        pointer = "memory" in inc
        moving = family in (
            "move_partition",
            "unique_transfer",
            "optional_drain",
            "variant_tagging",
            "borrowed_span",
        )
        src_type = f"std::vector<{elem}>"
        arg = (" " if moving else " const ") + "& src"
        if family == "borrowed_span":
            src_type, arg = "std::span<int>", " src"
        dst = {
            "weak_observers": "std::weak_ptr<int>",
            "optional_drain": "int",
            "variant_tagging": "int",
            "borrowed_span": "std::reference_wrapper<int>",
        }.get(family, elem)
        template = "template<std::signed_integral T>\n" if elem == "T" else ""
        sig = template + f"std::vector<{dst}> collect({src_type}{arg})"
        cleanup = (
            "    std::erase(src, nullptr);\n" if family == "move_partition" else ""
        )
        skip = f"        if (!({guard})) continue;\n" if guard else ""
        for (desc, cond, pred), (detail, extra, accept) in product(
            [
                ("positive", "x > 0", lambda x: x > 0),
                ("negative", "x < 0", lambda x: x < 0),
                ("even", "x % 2 == 0", lambda x: x % 2 == 0),
                ("not divisible by three", "x % 3 != 0", lambda x: x % 3 != 0),
            ],
            [
                ("at even zero-based indices", "i % 2 == 0", lambda i, n: i % 2 == 0),
                (
                    "outside the first and last slots",
                    "i > 0 && i + 1 < src.size()",
                    lambda i, n: 0 < i < n - 1,
                ),
                (
                    "in the last ceil(size/2) slots",
                    "i >= src.size() / 2",
                    lambda i, n: i >= n // 2,
                ),
                (
                    "at indices congruent to 1 modulo 3",
                    "i % 3 == 1",
                    lambda i, n: i % 3 == 1,
                ),
            ],
        ):
            prompt = (
                f"Implement {sig}. Select values that are {desc} and {detail}, in input order. "
                "Count every slot for indexing. Ignore missing or non-integer entries and leave unselected slots unchanged "
                f"unless explicitly removed. Values are between -10000 and 10000. {contract}"
            )
            code = f"""{sig} {{
    std::vector<{dst}> out;
    for (std::size_t i = 0; i < src.size(); ++i) {{
        auto& item = src[i];
{skip}        auto x = {read};
        if ({cond} && {extra}) {{
            {action}
        }}
    }}
{cleanup}    return out;
}}"""
            tests = []
            for values in SAMPLES:
                data = list(values)
                if guard and len(data) > 2:
                    data.insert(2, None)
                chosen = [
                    i
                    for i, x in enumerate(data)
                    if x is not None and pred(x) and accept(i, len(data))
                ]
                concrete = "short" if elem == "T" else elem
                t = ["{", f"std::vector<{concrete}> src;"]
                if pointer:
                    t.append("std::vector<int*> addresses;")
                if family == "view_tokens":
                    t.append("std::vector<std::string> backing;")
                for x in data:
                    expr = init.replace("(n)", f"({x})") if init != "n" else str(x)
                    if x is None:
                        expr = (
                            'std::string("stay")'
                            if elem == var
                            else "nullptr"
                            if pointer
                            else "std::nullopt"
                        )
                    if family == "view_tokens":
                        t.append(f"backing.push_back({expr});")
                    else:
                        t.append(f"src.emplace_back({expr});")
                if pointer:
                    t.append("for (auto& p : src) addresses.push_back(p.get());")
                if family == "view_tokens":
                    t.append("for (auto& s : backing) src.emplace_back(s);")
                t += [
                    "auto result = collect(src);",
                    f"assert(result.size() == {len(chosen)});",
                ]
                if family != "move_partition":
                    t.append(f"assert(src.size() == {len(data)});")
                k = 0
                for i, x in enumerate(data):
                    if i in chosen:
                        j = chosen.index(i)
                        stmt = (
                            check.replace("j++", "j")
                            .replace(" ++j;", "")
                            .replace("[j]", f"[{j}]")
                            .replace("[i]", f"[{i}]")
                        )
                        t.append(
                            stmt.replace("raw", f"addresses[{i}]").replace(
                                "== n", f"== {x}"
                            )
                        )
                    elif family == "move_partition":
                        if x is not None:
                            t.append(
                                f"assert(src.size() > {k} && src[{k}].get() == addresses[{i}]);"
                            )
                            k += 1
                    elif pointer:
                        t.append(f"assert(src[{i}].get() == addresses[{i}]);")
                    elif elem == var:
                        expected = 'std::string("stay")' if x is None else str(x)
                        t.append(f"assert((src[{i}] == {var}({expected})));")
                    elif family == "view_tokens":
                        t.append(f"assert(src[{i}] == backing[{i}]);")
                    else:
                        expected = "std::nullopt" if x is None else str(x)
                        t.append(f"assert(src[{i}] == {expected});")
                if family == "move_partition":
                    t.append(f"assert(src.size() == {k});")
                if family == "weak_observers":
                    t.append("src.clear(); for (auto& w : result) assert(w.expired());")
                t.append("}")
                tests.extend(t)
            if elem == "T":
                tests.append("assert(collect(std::vector<long>{}).empty());")
            yield (
                family,
                prompt,
                header("vector utility cstddef " + inc, code),
                "\n".join(tests),
            )


def repairs():
    """Unsafe range preparation followed by a reduction whose semantics must survive."""
    setups = [
        (
            "span_end",
            "span",
            "Use all readings in order.",
            "std::span<const int> data(src.data(), src.size() + 1);",
            "std::span<const int> data(src);",
            lambda a: a,
        ),
        (
            "dangling_view",
            "span",
            "Process the readings in reverse order.",
            "std::span<const int> data{std::vector<int>(src.rbegin(), src.rend())};",
            "std::vector<int> data(src.rbegin(), src.rend());",
            lambda a: a[::-1],
        ),
        (
            "iterator_growth",
            "",
            "Append a single extra zero reading before processing.",
            "auto data = src;\n    auto pos = data.end();\n    data.reserve(data.capacity() + 1);\n    data.insert(pos, 0);",
            "auto data = src;\n    data.push_back(0);",
            lambda a: a + [0],
        ),
        (
            "empty_pop",
            "",
            "Skip the last reading if present.",
            "auto data = src;\n    data.pop_back();",
            "auto data = src;\n    if (!data.empty()) data.pop_back();",
            lambda a: a[:-1],
        ),
        (
            "freed_owner",
            "memory span",
            "Process two consecutive copies of the sequence.",
            "auto p = std::make_unique<std::vector<int>>(src);\n    p->insert(p->end(), src.begin(), src.end());\n    std::span<const int> data(*p);\n    p.reset();",
            "auto data = src;\n    data.insert(data.end(), src.begin(), src.end());",
            lambda a: a + a,
        ),
        (
            "negative_shift",
            "",
            "Double each reading before processing.",
            "auto data = src;\n    for (int& x : data) x = x < 0 ? x << -1 : x << 1;",
            "auto data = src;\n    for (int& x : data) x *= 2;",
            lambda a: [x * 2 for x in a],
        ),
    ]
    for family, includes, transform, bad, good, prepare in setups:
        for (label, term, project), (op, start, step, reduce) in product(
            [
                ("absolute value", "std::abs(x)", abs),
                ("square", "x * x", lambda x: x * x),
                (
                    "positive part (max with zero)",
                    "std::max(x, 0)",
                    lambda x: max(x, 0),
                ),
                (
                    "signed remainder modulo 3 as in C++",
                    "x % 3",
                    lambda x: (abs(x) % 3) * (-1 if x < 0 else 1),
                ),
            ],
            [
                ("sum", 0, "total += value;", sum),
                (
                    "alternating sum starting with plus",
                    0,
                    "total += plus ? value : -value;\n        plus = !plus;",
                    lambda a: sum(a[::2]) - sum(a[1::2]),
                ),
                (
                    "maximum, including zero as an extra candidate",
                    0,
                    "total = std::max(total, value);",
                    lambda a: max([0] + a),
                ),
                (
                    "sum of all nonempty prefix sums",
                    0,
                    "prefix += value;\n        total += prefix;",
                    lambda a: sum(sum(a[: i + 1]) for i in range(len(a))),
                ),
            ],
        ):
            state = (
                "bool plus = true;"
                if "plus" in step
                else "int prefix = 0;"
                if "prefix" in step
                else ""
            )
            code = header(
                ("vector algorithm cstdlib " + includes),
                f"""inline int score(const std::vector<int>& src) {{
    SETUP
    int total = {start};
    {state}
    for (int x : data) {{
        int value = {term};
        {step}
    }}
    return total;
}}""",
            )
            prompt = (
                f"Fix the undefined behavior in this header, preserving the signature and computation. "
                f"Input has at most 100 readings in [-50, 50]. {transform} Map each to its {label}. "
                f"Return the {op} of mapped values (0 on empty).\n```cpp\n{code.replace('SETUP', bad)}\n```"
            )
            tests = [
                f"assert(score({vector(a)}) == {reduce(list(map(project, prepare(a))))});"
                for a in SAMPLES + [[-50, 50, -17, 0, 2], [1, 2], [7]]
            ]
            yield family, prompt, code.replace("SETUP", good), "\n".join(tests)


def arithmetic():
    for family, desc, body, oracle in [
        (
            "checked_optional",
            "return std::nullopt on overflow, otherwise return the exact result",
            "if (wide < lo || wide > hi) return std::nullopt;\n    return static_cast<R>(wide);",
            lambda v, l, h: "std::nullopt" if v < l or v > h else v,
        ),
        (
            "saturating_cast",
            "clamp to the representable range of R",
            "return static_cast<R>(std::clamp(wide, lo, hi));",
            lambda v, l, h: min(h, max(l, v)),
        ),
        (
            "boundary_distance",
            "return the absolute distance to the nearest representable value (zero if in range)",
            "if (wide < lo) return lo - wide;\n    return wide > hi ? wide - hi : 0;",
            lambda v, l, h: max(l - v, v - h, 0),
        ),
        (
            "range_order",
            "return -1 below range, 1 above range and 0 inside the inclusive range",
            "if (wide < lo) return -1;\n    return wide > hi ? 1 : 0;",
            lambda v, l, h: (v > h) - (v < l),
        ),
    ]:
        for (target, lo, hi), (expr, calc) in product(
            [
                ("std::int8_t", -128, 127),
                ("std::uint8_t", 0, 255),
                ("std::int16_t", -32768, 32767),
                ("std::uint16_t", 0, 65535),
            ],
            [
                ("a + b", lambda a, b: a + b),
                ("a - b", lambda a, b: a - b),
                ("a * b", lambda a, b: a * b),
                ("2*a - b", lambda a, b: 2 * a - b),
            ],
        ):
            ret = {
                "checked_optional": f"std::optional<{target}>",
                "saturating_cast": target,
                "boundary_distance": "long long",
                "range_order": "int",
            }[family]
            sig = f"constexpr {ret} measure(std::int32_t a, std::uint32_t b)"
            prompt = (
                f"Write {sig}. Evaluate {expr} mathematically, avoiding mixed-sign conversion errors "
                f"and intermediate overflow. For target R = {target}, {desc}. Support the full argument range."
            )
            code = header(
                "cstdint limits optional algorithm",
                f"""{sig} {{
    using R = {target};
    constexpr long long lo = std::numeric_limits<R>::lowest();
    constexpr long long hi = std::numeric_limits<R>::max();
    const long long wide = {expr.replace("a", "static_cast<long long>(a)")};
    {body}
}}""",
            )
            tests = []
            for a, b in product(
                [-2147483648, lo - 1, lo, -1, 0, 1, hi, hi + 1, 2147483647],
                [0, 1, 2, 4294967295],
            ):
                want = oracle(calc(a, b), lo, hi)
                tests.append(f"assert(measure({a}, {b}u) == {want});")
            tests.append("static_assert(measure(0, 0) == 0);")
            yield family, prompt, code, "\n".join(tests)


def tasks():
    yield from routes()
    yield from repairs()
    yield from arithmetic()
