"""Clean-room C++20 Diff-R2 codebases (7 train + 1 held-out val families)."""

from __future__ import annotations

from .types import CodebaseSpec, EditDelta

CPP_SPECS: tuple[CodebaseSpec, ...] = (
    # =========================================================================
    # 1. cpp_sparse_vec — Compressed sparse vector algebra
    # =========================================================================
    CodebaseSpec(
        family="cpp_sparse_vec",
        language="cpp",
        split="train",
        file_path="sparse_vec.cpp",
        all_symbols=(
            "SparseEntry",
            "SparseVec",
            "canonicalize",
            "dot_product",
            "add_vectors",
            "l2_norm",
            "prune_below",
        ),
        base_code='''#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

struct SparseEntry {
    std::size_t index;
    double value;
};

using SparseVec = std::vector<SparseEntry>;

SparseVec canonicalize(SparseVec raw) {
    std::sort(raw.begin(), raw.end(), [](const SparseEntry& a, const SparseEntry& b) {
        return a.index < b.index;
    });
    SparseVec out;
    for (const auto& e : raw) {
        if (!out.empty() && out.back().index == e.index) {
            out.back().value += e.value;
        } else {
            out.push_back(e);
        }
    }
    SparseVec filtered;
    for (const auto& e : out) {
        if (e.value != 0.0) {
            filtered.push_back(e);
        }
    }
    return filtered;
}

double dot_product(const SparseVec& a, const SparseVec& b) {
    std::size_t i = 0;
    std::size_t j = 0;
    double sum = 0.0;
    while (i < a.size() && j < b.size()) {
        if (a[i].index == b[j].index) {
            sum += a[i].value * b[j].value;
            ++i;
            ++j;
        } else if (a[i].index < b[j].index) {
            ++i;
        } else {
            ++j;
        }
    }
    return sum;
}

SparseVec add_vectors(const SparseVec& a, const SparseVec& b, double beta = 1.0) {
    SparseVec out;
    std::size_t i = 0;
    std::size_t j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i].index == b[j].index) {
            double v = a[i].value + beta * b[j].value;
            if (v != 0.0) {
                out.push_back({a[i].index, v});
            }
            ++i;
            ++j;
        } else if (a[i].index < b[j].index) {
            out.push_back(a[i++]);
        } else {
            double v = beta * b[j].value;
            if (v != 0.0) {
                out.push_back({b[j].index, v});
            }
            ++j;
        }
    }
    while (i < a.size()) {
        out.push_back(a[i++]);
    }
    while (j < b.size()) {
        double v = beta * b[j].value;
        if (v != 0.0) {
            out.push_back({b[j].index, v});
        }
        ++j;
    }
    return out;
}

double l2_norm(const SparseVec& v) {
    double acc = 0.0;
    for (const auto& e : v) {
        acc += e.value * e.value;
    }
    return std::sqrt(acc);
}

SparseVec prune_below(const SparseVec& v, double min_abs) {
    SparseVec out;
    for (const auto& e : v) {
        if (std::fabs(e.value) >= min_abs) {
            out.push_back(e);
        }
    }
    return out;
}
''',
        test_header='#include "sparse_vec.cpp"\n#include <cassert>\n\nint main() {\n',
        base_tests='''    SparseVec a = canonicalize({{3, 2.0}, {1, 4.0}, {3, -2.0}});
    assert(a.size() == 1 && a[0].index == 1 && a[0].value == 4.0);
    SparseVec b = {{1, 3.0}, {2, 5.0}};
    assert(std::fabs(dot_product(a, b) - 12.0) < 1e-9);
''',
        test_footer="    return 0;\n}\n",
        deltas=(
            EditDelta(
                delta_id="canonicalize_eps_param",
                instruction="Add an optional `double eps = 0.0` parameter to `canonicalize` so entries with `std::fabs(e.value) <= eps` are dropped.",
                old_block='''SparseVec canonicalize(SparseVec raw) {
    std::sort(raw.begin(), raw.end(), [](const SparseEntry& a, const SparseEntry& b) {
        return a.index < b.index;
    });
    SparseVec out;
    for (const auto& e : raw) {
        if (!out.empty() && out.back().index == e.index) {
            out.back().value += e.value;
        } else {
            out.push_back(e);
        }
    }
    SparseVec filtered;
    for (const auto& e : out) {
        if (e.value != 0.0) {
            filtered.push_back(e);
        }
    }
    return filtered;
}''',
                new_block='''SparseVec canonicalize(SparseVec raw, double eps = 0.0) {
    std::sort(raw.begin(), raw.end(), [](const SparseEntry& a, const SparseEntry& b) {
        return a.index < b.index;
    });
    SparseVec out;
    for (const auto& e : raw) {
        if (!out.empty() && out.back().index == e.index) {
            out.back().value += e.value;
        } else {
            out.push_back(e);
        }
    }
    SparseVec filtered;
    for (const auto& e : out) {
        if (std::fabs(e.value) > eps) {
            filtered.push_back(e);
        }
    }
    return filtered;
}''',
                touched_symbols=("canonicalize",),
                test_body='''    auto c = canonicalize({{0, 0.001}, {1, 2.0}}, 0.01);
    assert(c.size() == 1 && c[0].index == 1);
''',
                base_behavior_test='''    auto c = canonicalize({{0, 0.001}, {1, 2.0}});
    assert(c.size() == 2);
''',
            ),
            EditDelta(
                delta_id="l2_norm_skip_nan",
                instruction="Update `l2_norm` to skip any non-finite entry (`!std::isfinite(e.value)`) instead of returning NaN.",
                old_block='''double l2_norm(const SparseVec& v) {
    double acc = 0.0;
    for (const auto& e : v) {
        acc += e.value * e.value;
    }
    return std::sqrt(acc);
}''',
                new_block='''double l2_norm(const SparseVec& v) {
    double acc = 0.0;
    for (const auto& e : v) {
        if (!std::isfinite(e.value)) {
            continue;
        }
        acc += e.value * e.value;
    }
    return std::sqrt(acc);
}''',
                touched_symbols=("l2_norm",),
                test_body='''    assert(std::fabs(l2_norm({{0, 3.0}, {1, 4.0}, {2, NAN}}) - 5.0) < 1e-9);
''',
                base_behavior_test='''    assert(std::isnan(l2_norm({{0, 3.0}, {2, NAN}})));
''',
            ),
            EditDelta(
                delta_id="prune_strictly_greater",
                instruction="Change `prune_below` to keep only entries with `std::fabs(e.value) > min_abs` (strictly greater than `min_abs`, dropping exact ties).",
                old_block='''SparseVec prune_below(const SparseVec& v, double min_abs) {
    SparseVec out;
    for (const auto& e : v) {
        if (std::fabs(e.value) >= min_abs) {
            out.push_back(e);
        }
    }
    return out;
}''',
                new_block='''SparseVec prune_below(const SparseVec& v, double min_abs) {
    SparseVec out;
    for (const auto& e : v) {
        if (std::fabs(e.value) > min_abs) {
            out.push_back(e);
        }
    }
    return out;
}''',
                touched_symbols=("prune_below",),
                test_body='''    assert(prune_below({{0, 1.0}, {1, 2.0}}, 1.0).size() == 1);
''',
                base_behavior_test='''    assert(prune_below({{0, 1.0}, {1, 2.0}}, 1.0).size() == 2);
''',
            ),
            EditDelta(
                delta_id="add_vectors_alpha_param",
                instruction="Add an optional `double alpha = 1.0` parameter to `add_vectors` (defaulting to `1.0`) to compute `alpha * a + beta * b`, omitting zero results.",
                old_block='''SparseVec add_vectors(const SparseVec& a, const SparseVec& b, double beta = 1.0) {
    SparseVec out;
    std::size_t i = 0;
    std::size_t j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i].index == b[j].index) {
            double v = a[i].value + beta * b[j].value;
            if (v != 0.0) {
                out.push_back({a[i].index, v});
            }
            ++i;
            ++j;
        } else if (a[i].index < b[j].index) {
            out.push_back(a[i++]);
        } else {
            double v = beta * b[j].value;
            if (v != 0.0) {
                out.push_back({b[j].index, v});
            }
            ++j;
        }
    }
    while (i < a.size()) {
        out.push_back(a[i++]);
    }''',
                new_block='''SparseVec add_vectors(const SparseVec& a, const SparseVec& b, double beta = 1.0, double alpha = 1.0) {
    SparseVec out;
    std::size_t i = 0;
    std::size_t j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i].index == b[j].index) {
            double v = alpha * a[i].value + beta * b[j].value;
            if (v != 0.0) {
                out.push_back({a[i].index, v});
            }
            ++i;
            ++j;
        } else if (a[i].index < b[j].index) {
            double v = alpha * a[i].value;
            if (v != 0.0) {
                out.push_back({a[i].index, v});
            }
            ++i;
        } else {
            double v = beta * b[j].value;
            if (v != 0.0) {
                out.push_back({b[j].index, v});
            }
            ++j;
        }
    }
    while (i < a.size()) {
        double v = alpha * a[i].value;
        if (v != 0.0) {
            out.push_back({a[i].index, v});
        }
        ++i;
    }''',
                touched_symbols=("add_vectors",),
                test_body='''    auto res = add_vectors({{0, 2.0}}, {{0, 3.0}}, 1.0, 2.0);
    assert(res.size() == 1 && std::fabs(res[0].value - 7.0) < 1e-9);
''',
                base_behavior_test='''    auto res = add_vectors({{0, 2.0}}, {{0, 3.0}}, 2.0);
    assert(res.size() == 1 && std::fabs(res[0].value - 8.0) < 1e-9);
''',
            ),
            EditDelta(
                delta_id="dot_product_cosine_helper",
                instruction="Add `double cosine_similarity(const SparseVec& a, const SparseVec& b)` right after `dot_product`, returning `dot_product(a, b) / (l2_norm(a) * l2_norm(b))` or `0.0` if either norm is `0.0`.",
                old_block='''        } else {
            ++j;
        }
    }
    return sum;
}''',
                new_block='''        } else {
            ++j;
        }
    }
    return sum;
}

double cosine_similarity(const SparseVec& a, const SparseVec& b) {
    double na = 0.0;
    for (const auto& e : a) na += e.value * e.value;
    double nb = 0.0;
    for (const auto& e : b) nb += e.value * e.value;
    if (na == 0.0 || nb == 0.0) {
        return 0.0;
    }
    return dot_product(a, b) / (std::sqrt(na) * std::sqrt(nb));
}''',
                touched_symbols=("dot_product", "cosine_similarity"),
                test_body='''    assert(std::fabs(cosine_similarity({{0, 1.0}, {1, 0.0}}, {{0, 5.0}}) - 1.0) < 1e-9);
    assert(cosine_similarity({}, {{0, 1.0}}) == 0.0);
''',
                base_behavior_test='''    assert(std::fabs(dot_product({{0, 2.0}}, {{0, 3.0}}) - 6.0) < 1e-9);
''',
            ),
        ),
    ),
    # =========================================================================
    # 2. cpp_fixed_decimal — Scaled fixed-point decimal money arithmetic
    # =========================================================================
    CodebaseSpec(
        family="cpp_fixed_decimal",
        language="cpp",
        split="train",
        file_path="fixed_decimal.cpp",
        all_symbols=(
            "Money",
            "money_add",
            "money_mul_bps",
            "split_evenly",
            "format_money",
            "parse_money",
        ),
        base_code='''#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

struct Money {
    std::int64_t cents;
};

Money money_add(Money a, Money b) {
    return Money{a.cents + b.cents};
}

Money money_mul_bps(Money amount, std::int64_t bps) {
    return Money{(amount.cents * bps) / 10000};
}

std::vector<Money> split_evenly(Money total, int parts) {
    if (parts <= 0) {
        throw std::invalid_argument("parts must be positive");
    }
    std::int64_t base = total.cents / parts;
    std::int64_t rem = total.cents % parts;
    std::vector<Money> out(static_cast<std::size_t>(parts), Money{base});
    for (int i = 0; i < std::abs(rem); ++i) {
        out[static_cast<std::size_t>(i)].cents += (rem > 0 ? 1 : -1);
    }
    return out;
}

std::string format_money(Money m) {
    bool neg = m.cents < 0;
    std::uint64_t mag = neg ? static_cast<std::uint64_t>(-(m.cents + 1)) + 1ULL
                            : static_cast<std::uint64_t>(m.cents);
    std::uint64_t dollars = mag / 100;
    std::uint64_t rem = mag % 100;
    std::string s = (neg ? "-$" : "$") + std::to_string(dollars) + ".";
    if (rem < 10) {
        s.push_back('0');
    }
    s += std::to_string(rem);
    return s;
}

Money parse_money(const std::string& text) {
    if (text.empty()) {
        throw std::invalid_argument("empty money string");
    }
    std::size_t pos = 0;
    bool neg = false;
    if (text[pos] == '-') {
        neg = true;
        ++pos;
    }
    if (pos < text.size() && text[pos] == '$') {
        ++pos;
    }
    std::int64_t dollars = 0;
    std::int64_t cents = 0;
    auto dot = text.find('.', pos);
    if (dot == std::string::npos) {
        dollars = std::stoll(text.substr(pos));
    } else {
        dollars = std::stoll(text.substr(pos, dot - pos));
        std::string frac = text.substr(dot + 1);
        if (frac.size() != 2) {
            throw std::invalid_argument("expected 2 decimal digits");
        }
        cents = std::stoll(frac);
    }
    std::int64_t total = dollars * 100 + cents;
    return Money{neg ? -total : total};
}
''',
        test_header='#include "fixed_decimal.cpp"\n#include <cassert>\n\nint main() {\n',
        base_tests='''    assert(format_money(Money{1205}) == "$12.05");
    assert(format_money(Money{-50}) == "-$0.50");
    assert(parse_money("$12.05").cents == 1205);
    auto sp = split_evenly(Money{100}, 3);
    assert(sp.size() == 3 && sp[0].cents + sp[1].cents + sp[2].cents == 100);
''',
        test_footer="    return 0;\n}\n",
        deltas=(
            EditDelta(
                delta_id="money_add_overflow_check",
                instruction="In `money_add`, detect signed 64-bit integer overflow (`__builtin_add_overflow`) and throw `std::overflow_error(\"money overflow\")` instead of overflowing.",
                old_block='''Money money_add(Money a, Money b) {
    return Money{a.cents + b.cents};
}''',
                new_block='''Money money_add(Money a, Money b) {
    std::int64_t out = 0;
    if (__builtin_add_overflow(a.cents, b.cents, &out)) {
        throw std::overflow_error("money overflow");
    }
    return Money{out};
}''',
                touched_symbols=("money_add",),
                test_body='''    bool threw = false;
    try { (void)money_add(Money{INT64_MAX}, Money{1}); } catch (const std::overflow_error&) { threw = true; }
    assert(threw);
''',
                base_behavior_test='''    assert(money_add(Money{100}, Money{250}).cents == 350);
''',
            ),
            EditDelta(
                delta_id="money_mul_bps_round_half_up",
                instruction="Update `money_mul_bps` to round half-away-from-zero to the nearest cent instead of truncating toward zero.",
                old_block='''Money money_mul_bps(Money amount, std::int64_t bps) {
    return Money{(amount.cents * bps) / 10000};
}''',
                new_block='''Money money_mul_bps(Money amount, std::int64_t bps) {
    std::int64_t prod = amount.cents * bps;
    std::int64_t adj = prod >= 0 ? (prod + 5000) / 10000 : (prod - 5000) / 10000;
    return Money{adj};
}''',
                touched_symbols=("money_mul_bps",),
                test_body='''    assert(money_mul_bps(Money{105}, 1000).cents == 11);
    assert(money_mul_bps(Money{-105}, 1000).cents == -11);
''',
                base_behavior_test='''    assert(money_mul_bps(Money{105}, 1000).cents == 10);
''',
            ),
            EditDelta(
                delta_id="split_evenly_remainder_last",
                instruction="Update `split_evenly` to distribute remainder cents starting from the LAST shares (`parts - 1` downwards) instead of the first shares.",
                old_block='''    for (int i = 0; i < std::abs(rem); ++i) {
        out[static_cast<std::size_t>(i)].cents += (rem > 0 ? 1 : -1);
    }''',
                new_block='''    for (int i = 0; i < std::abs(rem); ++i) {
        out[static_cast<std::size_t>(parts - 1 - i)].cents += (rem > 0 ? 1 : -1);
    }''',
                touched_symbols=("split_evenly",),
                test_body='''    auto s = split_evenly(Money{10}, 3);
    assert(s[0].cents == 3 && s[1].cents == 3 && s[2].cents == 4);
''',
                base_behavior_test='''    auto s = split_evenly(Money{10}, 3);
    assert(s[0].cents == 4 && s[1].cents == 3 && s[2].cents == 3);
''',
            ),
            EditDelta(
                delta_id="format_money_currency_symbol",
                instruction="Add an optional `const std::string& symbol = \"$\"` parameter to `format_money` so callers can format other currency prefixes (e.g., `\"EUR \"`).",
                old_block='''std::string format_money(Money m) {
    bool neg = m.cents < 0;
    std::uint64_t mag = neg ? static_cast<std::uint64_t>(-(m.cents + 1)) + 1ULL
                            : static_cast<std::uint64_t>(m.cents);
    std::uint64_t dollars = mag / 100;
    std::uint64_t rem = mag % 100;
    std::string s = (neg ? "-$" : "$") + std::to_string(dollars) + ".";''',
                new_block='''std::string format_money(Money m, const std::string& symbol = "$") {
    bool neg = m.cents < 0;
    std::uint64_t mag = neg ? static_cast<std::uint64_t>(-(m.cents + 1)) + 1ULL
                            : static_cast<std::uint64_t>(m.cents);
    std::uint64_t dollars = mag / 100;
    std::uint64_t rem = mag % 100;
    std::string s = (neg ? "-" : "") + symbol + std::to_string(dollars) + ".";''',
                touched_symbols=("format_money",),
                test_body='''    assert(format_money(Money{-250}, "EUR ") == "-EUR 2.50");
''',
                base_behavior_test='''    assert(format_money(Money{-250}) == "-$2.50");
''',
            ),
            EditDelta(
                delta_id="parse_money_single_decimal_digit",
                instruction="Update `parse_money` so a single fractional digit like `\"$12.5\"` is parsed as `1250` cents (multiplying by 10) while still rejecting > 2 fractional digits.",
                old_block='''        std::string frac = text.substr(dot + 1);
        if (frac.size() != 2) {
            throw std::invalid_argument("expected 2 decimal digits");
        }
        cents = std::stoll(frac);''',
                new_block='''        std::string frac = text.substr(dot + 1);
        if (frac.empty() || frac.size() > 2) {
            throw std::invalid_argument("expected 1 or 2 decimal digits");
        }
        cents = std::stoll(frac) * (frac.size() == 1 ? 10 : 1);''',
                touched_symbols=("parse_money",),
                test_body='''    assert(parse_money("$12.5").cents == 1250);
''',
                base_behavior_test='''    bool bad = false;
    try { (void)parse_money("$12.5"); } catch (const std::invalid_argument&) { bad = true; }
    assert(bad);
''',
            ),
        ),
    ),
    # =========================================================================
    # 3. cpp_bvh_grid — 2D AABB geometry & spatial overlap index
    # =========================================================================
    CodebaseSpec(
        family="cpp_bvh_grid",
        language="cpp",
        split="train",
        file_path="aabb_index.cpp",
        all_symbols=(
            "AABB",
            "aabb_area",
            "aabb_overlaps",
            "aabb_union",
            "query_overlaps",
            "nearest_box",
        ),
        base_code='''#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

struct AABB {
    int id;
    double min_x;
    double min_y;
    double max_x;
    double max_y;
};

double aabb_area(const AABB& b) {
    double w = b.max_x - b.min_x;
    double h = b.max_y - b.min_y;
    if (w <= 0.0 || h <= 0.0) {
        return 0.0;
    }
    return w * h;
}

bool aabb_overlaps(const AABB& a, const AABB& b) {
    return a.min_x < b.max_x && b.min_x < a.max_x &&
           a.min_y < b.max_y && b.min_y < a.max_y;
}

AABB aabb_union(const AABB& a, const AABB& b) {
    return AABB{
        0,
        std::min(a.min_x, b.min_x),
        std::min(a.min_y, b.min_y),
        std::max(a.max_x, b.max_x),
        std::max(a.max_y, b.max_y),
    };
}

std::vector<int> query_overlaps(const std::vector<AABB>& boxes, const AABB& region) {
    std::vector<int> hits;
    for (const auto& b : boxes) {
        if (aabb_overlaps(b, region)) {
            hits.push_back(b.id);
        }
    }
    std::sort(hits.begin(), hits.end());
    return hits;
}

int nearest_box(const std::vector<AABB>& boxes, double px, double py) {
    int best_id = -1;
    double best_d2 = std::numeric_limits<double>::infinity();
    for (const auto& b : boxes) {
        double cx = 0.5 * (b.min_x + b.max_x);
        double cy = 0.5 * (b.min_y + b.max_y);
        double dx = cx - px;
        double dy = cy - py;
        double d2 = dx * dx + dy * dy;
        if (d2 < best_d2) {
            best_d2 = d2;
            best_id = b.id;
        }
    }
    return best_id;
}

AABB total_bounds(const std::vector<AABB>& boxes) {
    if (boxes.empty()) {
        return AABB{0, 0.0, 0.0, 0.0, 0.0};
    }
    AABB acc = boxes[0];
    acc.id = 0;
    for (std::size_t i = 1; i < boxes.size(); ++i) {
        acc = aabb_union(acc, boxes[i]);
    }
    return acc;
}
''',
        test_header='#include "aabb_index.cpp"\n#include <cassert>\n\nint main() {\n',
        base_tests='''    std::vector<AABB> bs = {{1, 0, 0, 4, 4}, {2, 3, 3, 8, 8}, {3, 20, 20, 22, 22}};
    assert(query_overlaps(bs, {0, 2, 2, 5, 5}) == (std::vector<int>{1, 2}));
    assert(nearest_box(bs, 21.0, 21.0) == 3);
''',
        test_footer="    return 0;\n}\n",
        deltas=(
            EditDelta(
                delta_id="overlaps_touching_inclusive",
                instruction="Add an optional `bool include_touching = false` flag to `aabb_overlaps` so touching edges/corners count as overlapping (`<=`) when `include_touching` is `true`.",
                old_block='''bool aabb_overlaps(const AABB& a, const AABB& b) {
    return a.min_x < b.max_x && b.min_x < a.max_x &&
           a.min_y < b.max_y && b.min_y < a.max_y;
}''',
                new_block='''bool aabb_overlaps(const AABB& a, const AABB& b, bool include_touching = false) {
    if (include_touching) {
        return a.min_x <= b.max_x && b.min_x <= a.max_x &&
               a.min_y <= b.max_y && b.min_y <= a.max_y;
    }
    return a.min_x < b.max_x && b.min_x < a.max_x &&
           a.min_y < b.max_y && b.min_y < a.max_y;
}''',
                touched_symbols=("aabb_overlaps",),
                test_body='''    assert(aabb_overlaps({1, 0, 0, 2, 2}, {2, 2, 0, 4, 2}, true));
    assert(!aabb_overlaps({1, 0, 0, 2, 2}, {2, 2, 0, 4, 2}, false));
''',
                base_behavior_test='''    assert(!aabb_overlaps({1, 0, 0, 2, 2}, {2, 2, 0, 4, 2}));
''',
            ),
            EditDelta(
                delta_id="query_exclude_self_id",
                instruction="Update `query_overlaps` to accept an optional `int exclude_id = -1` parameter that skips any box with `b.id == exclude_id` (when `exclude_id >= 0`).",
                old_block='''std::vector<int> query_overlaps(const std::vector<AABB>& boxes, const AABB& region) {
    std::vector<int> hits;
    for (const auto& b : boxes) {
        if (aabb_overlaps(b, region)) {
            hits.push_back(b.id);
        }
    }
    std::sort(hits.begin(), hits.end());
    return hits;
}''',
                new_block='''std::vector<int> query_overlaps(const std::vector<AABB>& boxes, const AABB& region, int exclude_id = -1) {
    std::vector<int> hits;
    for (const auto& b : boxes) {
        if (exclude_id >= 0 && b.id == exclude_id) {
            continue;
        }
        if (aabb_overlaps(b, region)) {
            hits.push_back(b.id);
        }
    }
    std::sort(hits.begin(), hits.end());
    return hits;
}''',
                touched_symbols=("query_overlaps",),
                test_body='''    std::vector<AABB> bs = {{1, 0, 0, 4, 4}, {2, 1, 1, 3, 3}};
    assert(query_overlaps(bs, bs[0], 1) == (std::vector<int>{2}));
''',
                base_behavior_test='''    std::vector<AABB> bs = {{1, 0, 0, 4, 4}, {2, 1, 1, 3, 3}};
    assert(query_overlaps(bs, bs[0]) == (std::vector<int>{1, 2}));
''',
            ),
            EditDelta(
                delta_id="nearest_box_tiebreak_smallest_id",
                instruction="Update `nearest_box` to break exact equal-distance ties in favor of the box with the smaller `b.id`.",
                old_block='''        if (d2 < best_d2) {
            best_d2 = d2;
            best_id = b.id;
        }''',
                new_block='''        if (d2 < best_d2 || (d2 == best_d2 && (best_id == -1 || b.id < best_id))) {
            best_d2 = d2;
            best_id = b.id;
        }''',
                touched_symbols=("nearest_box",),
                test_body='''    std::vector<AABB> bs = {{9, 0, 0, 2, 2}, {3, 0, 0, 2, 2}};
    assert(nearest_box(bs, 1.0, 1.0) == 3);
''',
                base_behavior_test='''    std::vector<AABB> bs = {{9, 0, 0, 2, 2}, {3, 0, 0, 2, 2}};
    assert(nearest_box(bs, 1.0, 1.0) == 9);
''',
            ),
            EditDelta(
                delta_id="total_bounds_skip_degenerate",
                instruction="Update `total_bounds` to ignore degenerate boxes (`aabb_area(b) == 0.0`), returning `{0, 0, 0, 0, 0}` if no box has positive area.",
                old_block='''AABB total_bounds(const std::vector<AABB>& boxes) {
    if (boxes.empty()) {
        return AABB{0, 0.0, 0.0, 0.0, 0.0};
    }
    AABB acc = boxes[0];
    acc.id = 0;
    for (std::size_t i = 1; i < boxes.size(); ++i) {
        acc = aabb_union(acc, boxes[i]);
    }
    return acc;
}''',
                new_block='''AABB total_bounds(const std::vector<AABB>& boxes) {
    bool found = false;
    AABB acc{0, 0.0, 0.0, 0.0, 0.0};
    for (const auto& b : boxes) {
        if (aabb_area(b) <= 0.0) {
            continue;
        }
        if (!found) {
            acc = b;
            acc.id = 0;
            found = true;
        } else {
            acc = aabb_union(acc, b);
        }
    }
    return acc;
}''',
                touched_symbols=("total_bounds",),
                test_body='''    auto tb = total_bounds({{1, -100, -100, -100, -100}, {2, 1, 2, 5, 6}});
    assert(tb.min_x == 1.0 && tb.max_x == 5.0);
''',
                base_behavior_test='''    auto tb = total_bounds({{1, -100, -100, -100, -100}, {2, 1, 2, 5, 6}});
    assert(tb.min_x == -100.0);
''',
            ),
            EditDelta(
                delta_id="aabb_union_padding",
                instruction="Add an optional `double pad = 0.0` parameter to `aabb_union` that expands the merged box outward by `pad` on all four sides (clamping negative `pad` to `0.0`).",
                old_block='''AABB aabb_union(const AABB& a, const AABB& b) {
    return AABB{
        0,
        std::min(a.min_x, b.min_x),
        std::min(a.min_y, b.min_y),
        std::max(a.max_x, b.max_x),
        std::max(a.max_y, b.max_y),
    };
}''',
                new_block='''AABB aabb_union(const AABB& a, const AABB& b, double pad = 0.0) {
    double p = pad > 0.0 ? pad : 0.0;
    return AABB{
        0,
        std::min(a.min_x, b.min_x) - p,
        std::min(a.min_y, b.min_y) - p,
        std::max(a.max_x, b.max_x) + p,
        std::max(a.max_y, b.max_y) + p,
    };
}''',
                touched_symbols=("aabb_union",),
                test_body='''    auto u = aabb_union({1, 0, 0, 2, 2}, {2, 1, 1, 3, 3}, 0.5);
    assert(u.min_x == -0.5 && u.max_x == 3.5);
''',
                base_behavior_test='''    auto u = aabb_union({1, 0, 0, 2, 2}, {2, 1, 1, 3, 3});
    assert(u.min_x == 0.0 && u.max_x == 3.0);
''',
            ),
        ),
    ),
    # =========================================================================
    # 4. cpp_json_scanner — Zero-dependency JSON lexer & nesting validator
    # =========================================================================
    CodebaseSpec(
        family="cpp_json_scanner",
        language="cpp",
        split="train",
        file_path="json_scanner.cpp",
        all_symbols=(
            "JTokKind",
            "JToken",
            "unescape_json_string",
            "scan_json_tokens",
            "max_nesting_depth",
            "count_keys",
        ),
        base_code=r'''#include <cctype>
#include <stdexcept>
#include <string>
#include <vector>

enum class JTokKind { LBrace, RBrace, LBracket, RBracket, Colon, Comma, String, Number, Bool, Null };

struct JToken {
    JTokKind kind;
    std::string text;
};

std::string unescape_json_string(const std::string& raw) {
    std::string out;
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '\\' && i + 1 < raw.size()) {
            char nxt = raw[++i];
            if (nxt == 'n') out.push_back('\n');
            else if (nxt == 't') out.push_back('\t');
            else if (nxt == '"' || nxt == '\\') out.push_back(nxt);
            else out.push_back(nxt);
        } else {
            out.push_back(raw[i]);
        }
    }
    return out;
}

std::vector<JToken> scan_json_tokens(const std::string& input) {
    std::vector<JToken> out;
    std::size_t i = 0;
    const std::size_t n = input.size();
    while (i < n) {
        unsigned char uc = static_cast<unsigned char>(input[i]);
        if (std::isspace(uc)) {
            ++i;
            continue;
        }
        char ch = input[i];
        if (ch == '{') { out.push_back({JTokKind::LBrace, "{"}); ++i; }
        else if (ch == '}') { out.push_back({JTokKind::RBrace, "}"}); ++i; }
        else if (ch == '[') { out.push_back({JTokKind::LBracket, "["}); ++i; }
        else if (ch == ']') { out.push_back({JTokKind::RBracket, "]"}); ++i; }
        else if (ch == ':') { out.push_back({JTokKind::Colon, ":"}); ++i; }
        else if (ch == ',') { out.push_back({JTokKind::Comma, ","}); ++i; }
        else if (ch == '"') {
            ++i;
            std::string raw;
            while (i < n && input[i] != '"') {
                if (input[i] == '\\' && i + 1 < n) {
                    raw.push_back(input[i++]);
                }
                raw.push_back(input[i++]);
            }
            if (i >= n) {
                throw std::runtime_error("unterminated string");
            }
            ++i;
            out.push_back({JTokKind::String, unescape_json_string(raw)});
        } else if (ch == '-' || std::isdigit(uc)) {
            std::size_t start = i++;
            while (i < n && (std::isdigit(static_cast<unsigned char>(input[i])) || input[i] == '.')) {
                ++i;
            }
            out.push_back({JTokKind::Number, input.substr(start, i - start)});
        } else if (input.compare(i, 4, "true") == 0) {
            out.push_back({JTokKind::Bool, "true"});
            i += 4;
        } else if (input.compare(i, 5, "false") == 0) {
            out.push_back({JTokKind::Bool, "false"});
            i += 5;
        } else if (input.compare(i, 4, "null") == 0) {
            out.push_back({JTokKind::Null, "null"});
            i += 4;
        } else {
            throw std::runtime_error("unexpected token");
        }
    }
    return out;
}

int max_nesting_depth(const std::vector<JToken>& toks) {
    int depth = 0;
    int peak = 0;
    for (const auto& t : toks) {
        if (t.kind == JTokKind::LBrace || t.kind == JTokKind::LBracket) {
            ++depth;
            if (depth > peak) peak = depth;
        } else if (t.kind == JTokKind::RBrace || t.kind == JTokKind::RBracket) {
            --depth;
            if (depth < 0) {
                return -1;
            }
        }
    }
    return depth == 0 ? peak : -1;
}

int count_keys(const std::vector<JToken>& toks) {
    int count = 0;
    for (std::size_t i = 0; i + 1 < toks.size(); ++i) {
        if (toks[i].kind == JTokKind::String && toks[i + 1].kind == JTokKind::Colon) {
            ++count;
        }
    }
    return count;
}
''',
        test_header='#include "json_scanner.cpp"\n#include <cassert>\n\nint main() {\n',
        base_tests=r'''    auto toks = scan_json_tokens(R"({"a": [1, true, null], "b": "hi\n"})");
    assert(max_nesting_depth(toks) == 2);
    assert(count_keys(toks) == 2);
''',
        test_footer="    return 0;\n}\n",
        deltas=(
            EditDelta(
                delta_id="unescape_carriage_return_and_slash",
                instruction="Update `unescape_json_string` to decode `\\r` as carriage return (`'\\r'`) and throw `std::runtime_error(\"invalid escape\")` for unknown escape letters (allowing only `n`, `t`, `r`, `\"`, `\\`, `/`).",
                old_block=r'''            if (nxt == 'n') out.push_back('\n');
            else if (nxt == 't') out.push_back('\t');
            else if (nxt == '"' || nxt == '\\') out.push_back(nxt);
            else out.push_back(nxt);''',
                new_block=r'''            if (nxt == 'n') out.push_back('\n');
            else if (nxt == 't') out.push_back('\t');
            else if (nxt == 'r') out.push_back('\r');
            else if (nxt == '"' || nxt == '\\' || nxt == '/') out.push_back(nxt);
            else throw std::runtime_error("invalid escape");''',
                touched_symbols=("unescape_json_string",),
                test_body=r'''    assert(unescape_json_string(R"(a\rb)") == std::string("a\rb"));
    bool bad = false;
    try { (void)unescape_json_string(R"(\q)"); } catch (const std::runtime_error&) { bad = true; }
    assert(bad);
''',
                base_behavior_test=r'''    assert(unescape_json_string(R"(\q)") == "q");
''',
            ),
            EditDelta(
                delta_id="scan_scientific_notation",
                instruction="Extend number scanning in `scan_json_tokens` to also include scientific notation exponents (`e`/`E` with optional `+`/`-` sign and digits, e.g., `1.5e-3`).",
                old_block='''        } else if (ch == '-' || std::isdigit(uc)) {
            std::size_t start = i++;
            while (i < n && (std::isdigit(static_cast<unsigned char>(input[i])) || input[i] == '.')) {
                ++i;
            }
            out.push_back({JTokKind::Number, input.substr(start, i - start)});''',
                new_block='''        } else if (ch == '-' || std::isdigit(uc)) {
            std::size_t start = i++;
            while (i < n && (std::isdigit(static_cast<unsigned char>(input[i])) || input[i] == '.')) {
                ++i;
            }
            if (i < n && (input[i] == 'e' || input[i] == 'E')) {
                ++i;
                if (i < n && (input[i] == '+' || input[i] == '-')) {
                    ++i;
                }
                while (i < n && std::isdigit(static_cast<unsigned char>(input[i]))) {
                    ++i;
                }
            }
            out.push_back({JTokKind::Number, input.substr(start, i - start)});''',
                touched_symbols=("scan_json_tokens",),
                test_body='''    auto ts = scan_json_tokens("[1.5e-3]");
    assert(ts.size() == 3 && ts[1].text == "1.5e-3");
''',
                base_behavior_test='''    auto ts = scan_json_tokens("[1.5]");
    assert(ts.size() == 3 && ts[1].text == "1.5");
''',
            ),
            EditDelta(
                delta_id="max_depth_match_bracket_types",
                instruction="Fix `max_nesting_depth` to use a stack of open delimiter types so mismatched brackets like `{]` return `-1` instead of a valid depth.",
                old_block='''int max_nesting_depth(const std::vector<JToken>& toks) {
    int depth = 0;
    int peak = 0;
    for (const auto& t : toks) {
        if (t.kind == JTokKind::LBrace || t.kind == JTokKind::LBracket) {
            ++depth;
            if (depth > peak) peak = depth;
        } else if (t.kind == JTokKind::RBrace || t.kind == JTokKind::RBracket) {
            --depth;
            if (depth < 0) {
                return -1;
            }
        }
    }
    return depth == 0 ? peak : -1;
}''',
                new_block='''int max_nesting_depth(const std::vector<JToken>& toks) {
    std::vector<JTokKind> stack;
    int peak = 0;
    for (const auto& t : toks) {
        if (t.kind == JTokKind::LBrace || t.kind == JTokKind::LBracket) {
            stack.push_back(t.kind);
            if (static_cast<int>(stack.size()) > peak) {
                peak = static_cast<int>(stack.size());
            }
        } else if (t.kind == JTokKind::RBrace || t.kind == JTokKind::RBracket) {
            JTokKind want = (t.kind == JTokKind::RBrace) ? JTokKind::LBrace : JTokKind::LBracket;
            if (stack.empty() || stack.back() != want) {
                return -1;
            }
            stack.pop_back();
        }
    }
    return stack.empty() ? peak : -1;
}''',
                touched_symbols=("max_nesting_depth",),
                test_body='''    assert(max_nesting_depth(scan_json_tokens("{]")) == -1);
''',
                base_behavior_test='''    assert(max_nesting_depth(scan_json_tokens("{]")) == 1);
''',
            ),
            EditDelta(
                delta_id="count_keys_top_level_only_flag",
                instruction="Add an optional `bool top_level_only = false` parameter to `count_keys` that only counts object keys at nesting depth `1` when `true`.",
                old_block='''int count_keys(const std::vector<JToken>& toks) {
    int count = 0;
    for (std::size_t i = 0; i + 1 < toks.size(); ++i) {
        if (toks[i].kind == JTokKind::String && toks[i + 1].kind == JTokKind::Colon) {
            ++count;
        }
    }
    return count;
}''',
                new_block='''int count_keys(const std::vector<JToken>& toks, bool top_level_only = false) {
    int count = 0;
    int depth = 0;
    for (std::size_t i = 0; i < toks.size(); ++i) {
        if (toks[i].kind == JTokKind::LBrace || toks[i].kind == JTokKind::LBracket) {
            ++depth;
        } else if (toks[i].kind == JTokKind::RBrace || toks[i].kind == JTokKind::RBracket) {
            --depth;
        } else if (
            i + 1 < toks.size() &&
            toks[i].kind == JTokKind::String &&
            toks[i + 1].kind == JTokKind::Colon &&
            (!top_level_only || depth == 1)
        ) {
            ++count;
        }
    }
    return count;
}''',
                touched_symbols=("count_keys",),
                test_body='''    auto ts = scan_json_tokens(R"({"a": {"inner": 1}, "b": 2})");
    assert(count_keys(ts, true) == 2 && count_keys(ts, false) == 3);
''',
                base_behavior_test='''    auto ts = scan_json_tokens(R"({"a": {"inner": 1}, "b": 2})");
    assert(count_keys(ts) == 3);
''',
            ),
            EditDelta(
                delta_id="scan_validate_keyword_boundary",
                instruction="Fix `scan_json_tokens` so `true`, `false`, and `null` literals are rejected if immediately followed by an alphanumeric or `_` character (e.g., `trueish` throws `std::runtime_error`).",
                old_block='''        } else if (input.compare(i, 4, "true") == 0) {
            out.push_back({JTokKind::Bool, "true"});
            i += 4;
        } else if (input.compare(i, 5, "false") == 0) {
            out.push_back({JTokKind::Bool, "false"});
            i += 5;
        } else if (input.compare(i, 4, "null") == 0) {
            out.push_back({JTokKind::Null, "null"});
            i += 4;''',
                new_block='''        } else if (input.compare(i, 4, "true") == 0 && (i + 4 >= n || (!std::isalnum(static_cast<unsigned char>(input[i + 4])) && input[i + 4] != '_'))) {
            out.push_back({JTokKind::Bool, "true"});
            i += 4;
        } else if (input.compare(i, 5, "false") == 0 && (i + 5 >= n || (!std::isalnum(static_cast<unsigned char>(input[i + 5])) && input[i + 5] != '_'))) {
            out.push_back({JTokKind::Bool, "false"});
            i += 5;
        } else if (input.compare(i, 4, "null") == 0 && (i + 4 >= n || (!std::isalnum(static_cast<unsigned char>(input[i + 4])) && input[i + 4] != '_'))) {
            out.push_back({JTokKind::Null, "null"});
            i += 4;''',
                touched_symbols=("scan_json_tokens",),
                test_body='''    bool bad = false;
    try { (void)scan_json_tokens("true1"); } catch (const std::runtime_error&) { bad = true; }
    assert(bad);
''',
                base_behavior_test='''    assert(scan_json_tokens("true1").size() == 2);
''',
            ),
        ),
    ),
    # =========================================================================
    # 5. cpp_audio_mixer — PCM audio buffer gain, clip, fade & metering
    # =========================================================================
    CodebaseSpec(
        family="cpp_audio_mixer",
        language="cpp",
        split="train",
        file_path="audio_mixer.cpp",
        all_symbols=(
            "apply_gain",
            "mix_tracks",
            "fade_in",
            "rms_level",
            "trim_silence",
        ),
        base_code='''#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

std::vector<float> apply_gain(const std::vector<float>& samples, float gain) {
    std::vector<float> out(samples.size());
    for (std::size_t i = 0; i < samples.size(); ++i) {
        out[i] = std::clamp(samples[i] * gain, -1.0f, 1.0f);
    }
    return out;
}

std::vector<float> mix_tracks(const std::vector<float>& a, const std::vector<float>& b) {
    std::size_t n = std::max(a.size(), b.size());
    std::vector<float> out(n, 0.0f);
    for (std::size_t i = 0; i < n; ++i) {
        float va = i < a.size() ? a[i] : 0.0f;
        float vb = i < b.size() ? b[i] : 0.0f;
        out[i] = std::clamp(va + vb, -1.0f, 1.0f);
    }
    return out;
}

std::vector<float> fade_in(const std::vector<float>& samples, std::size_t fade_len) {
    std::vector<float> out = samples;
    if (fade_len == 0) {
        return out;
    }
    std::size_t limit = std::min(fade_len, out.size());
    for (std::size_t i = 0; i < limit; ++i) {
        float w = static_cast<float>(i) / static_cast<float>(fade_len);
        out[i] *= w;
    }
    return out;
}

float rms_level(const std::vector<float>& samples) {
    if (samples.empty()) {
        return 0.0f;
    }
    double sum_sq = 0.0;
    for (float s : samples) {
        sum_sq += static_cast<double>(s) * static_cast<double>(s);
    }
    return static_cast<float>(std::sqrt(sum_sq / static_cast<double>(samples.size())));
}

std::vector<float> trim_silence(const std::vector<float>& samples, float threshold) {
    std::size_t start = 0;
    while (start < samples.size() && std::fabs(samples[start]) <= threshold) {
        ++start;
    }
    if (start == samples.size()) {
        return {};
    }
    std::size_t end = samples.size();
    while (end > start && std::fabs(samples[end - 1]) <= threshold) {
        --end;
    }
    return std::vector<float>(samples.begin() + static_cast<std::ptrdiff_t>(start),
                              samples.begin() + static_cast<std::ptrdiff_t>(end));
}

float peak_level(const std::vector<float>& samples) {
    float peak = 0.0f;
    for (float s : samples) {
        float a = std::fabs(s);
        if (a > peak) {
            peak = a;
        }
    }
    return peak;
}
''',
        test_header='#include "audio_mixer.cpp"\n#include <cassert>\n\nint main() {\n',
        base_tests='''    auto g = apply_gain({0.5f, 0.8f}, 2.0f);
    assert(g[0] == 1.0f && g[1] == 1.0f);
    auto m = mix_tracks({0.4f, 0.5f}, {0.3f});
    assert(m.size() == 2 && std::fabs(m[0] - 0.7f) < 1e-6f);
    auto tr = trim_silence({0.0f, 0.01f, 0.5f, 0.0f}, 0.02f);
    assert(tr.size() == 1 && tr[0] == 0.5f);
''',
        test_footer="    return 0;\n}\n",
        deltas=(
            EditDelta(
                delta_id="apply_gain_soft_clip",
                instruction="Add an optional `bool soft_clip = false` parameter to `apply_gain` that uses `std::tanh(samples[i] * gain)` instead of hard clamping when `soft_clip` is `true`.",
                old_block='''std::vector<float> apply_gain(const std::vector<float>& samples, float gain) {
    std::vector<float> out(samples.size());
    for (std::size_t i = 0; i < samples.size(); ++i) {
        out[i] = std::clamp(samples[i] * gain, -1.0f, 1.0f);
    }
    return out;
}''',
                new_block='''std::vector<float> apply_gain(const std::vector<float>& samples, float gain, bool soft_clip = false) {
    std::vector<float> out(samples.size());
    for (std::size_t i = 0; i < samples.size(); ++i) {
        float scaled = samples[i] * gain;
        out[i] = soft_clip ? std::tanh(scaled) : std::clamp(scaled, -1.0f, 1.0f);
    }
    return out;
}''',
                touched_symbols=("apply_gain",),
                test_body='''    auto sc = apply_gain({1.0f}, 2.0f, true);
    assert(sc[0] < 1.0f && std::fabs(sc[0] - std::tanh(2.0f)) < 1e-6f);
''',
                base_behavior_test='''    assert(apply_gain({1.0f}, 2.0f)[0] == 1.0f);
''',
            ),
            EditDelta(
                delta_id="mix_tracks_normalize_flag",
                instruction="Add an optional `bool average = false` parameter to `mix_tracks` that multiplies `(va + vb)` by `0.5f` before clamping when `average` is `true`.",
                old_block='''std::vector<float> mix_tracks(const std::vector<float>& a, const std::vector<float>& b) {
    std::size_t n = std::max(a.size(), b.size());
    std::vector<float> out(n, 0.0f);
    for (std::size_t i = 0; i < n; ++i) {
        float va = i < a.size() ? a[i] : 0.0f;
        float vb = i < b.size() ? b[i] : 0.0f;
        out[i] = std::clamp(va + vb, -1.0f, 1.0f);
    }
    return out;
}''',
                new_block='''std::vector<float> mix_tracks(const std::vector<float>& a, const std::vector<float>& b, bool average = false) {
    std::size_t n = std::max(a.size(), b.size());
    std::vector<float> out(n, 0.0f);
    for (std::size_t i = 0; i < n; ++i) {
        float va = i < a.size() ? a[i] : 0.0f;
        float vb = i < b.size() ? b[i] : 0.0f;
        float sum = average ? 0.5f * (va + vb) : (va + vb);
        out[i] = std::clamp(sum, -1.0f, 1.0f);
    }
    return out;
}''',
                touched_symbols=("mix_tracks",),
                test_body='''    auto av = mix_tracks({0.8f}, {0.6f}, true);
    assert(std::fabs(av[0] - 0.7f) < 1e-6f);
''',
                base_behavior_test='''    assert(mix_tracks({0.8f}, {0.6f})[0] == 1.0f);
''',
            ),
            EditDelta(
                delta_id="fade_in_symmetric_fade_out",
                instruction="Add an optional `std::size_t fade_out_len = 0` parameter to `fade_in` that also applies a linear fade-out over the last `min(fade_out_len, out.size())` samples (`w = (limit_out - 1 - k) / fade_out_len` for `k = 0..limit_out-1`).",
                old_block='''std::vector<float> fade_in(const std::vector<float>& samples, std::size_t fade_len) {
    std::vector<float> out = samples;
    if (fade_len == 0) {
        return out;
    }
    std::size_t limit = std::min(fade_len, out.size());
    for (std::size_t i = 0; i < limit; ++i) {
        float w = static_cast<float>(i) / static_cast<float>(fade_len);
        out[i] *= w;
    }
    return out;
}''',
                new_block='''std::vector<float> fade_in(const std::vector<float>& samples, std::size_t fade_len, std::size_t fade_out_len = 0) {
    std::vector<float> out = samples;
    if (fade_len > 0) {
        std::size_t limit = std::min(fade_len, out.size());
        for (std::size_t i = 0; i < limit; ++i) {
            float w = static_cast<float>(i) / static_cast<float>(fade_len);
            out[i] *= w;
        }
    }
    if (fade_out_len > 0) {
        std::size_t limit_out = std::min(fade_out_len, out.size());
        std::size_t start = out.size() - limit_out;
        for (std::size_t k = 0; k < limit_out; ++k) {
            float w = static_cast<float>(limit_out - 1 - k) / static_cast<float>(fade_out_len);
            out[start + k] *= w;
        }
    }
    return out;
}''',
                touched_symbols=("fade_in",),
                test_body='''    auto f = fade_in({1.0f, 1.0f, 1.0f, 1.0f}, 0, 2);
    assert(f[0] == 1.0f && std::fabs(f[2] - 0.5f) < 1e-6f && f[3] == 0.0f);
''',
                base_behavior_test='''    auto f = fade_in({1.0f, 1.0f}, 2);
    assert(f[0] == 0.0f && std::fabs(f[1] - 0.5f) < 1e-6f);
''',
            ),
            EditDelta(
                delta_id="trim_silence_keep_padding",
                instruction="Add an optional `std::size_t pad = 0` parameter to `trim_silence` that keeps up to `pad` samples on each side of the detected non-silent range.",
                old_block='''std::vector<float> trim_silence(const std::vector<float>& samples, float threshold) {
    std::size_t start = 0;
    while (start < samples.size() && std::fabs(samples[start]) <= threshold) {
        ++start;
    }
    if (start == samples.size()) {
        return {};
    }
    std::size_t end = samples.size();
    while (end > start && std::fabs(samples[end - 1]) <= threshold) {
        --end;
    }
    return std::vector<float>(samples.begin() + static_cast<std::ptrdiff_t>(start),
                              samples.begin() + static_cast<std::ptrdiff_t>(end));
}''',
                new_block='''std::vector<float> trim_silence(const std::vector<float>& samples, float threshold, std::size_t pad = 0) {
    std::size_t start = 0;
    while (start < samples.size() && std::fabs(samples[start]) <= threshold) {
        ++start;
    }
    if (start == samples.size()) {
        return {};
    }
    std::size_t end = samples.size();
    while (end > start && std::fabs(samples[end - 1]) <= threshold) {
        --end;
    }
    start = start > pad ? start - pad : 0;
    end = std::min(samples.size(), end + pad);
    return std::vector<float>(samples.begin() + static_cast<std::ptrdiff_t>(start),
                              samples.begin() + static_cast<std::ptrdiff_t>(end));
}''',
                touched_symbols=("trim_silence",),
                test_body='''    auto t = trim_silence({0.0f, 0.0f, 0.5f, 0.0f, 0.0f}, 0.01f, 1);
    assert(t.size() == 3 && t[1] == 0.5f);
''',
                base_behavior_test='''    auto t = trim_silence({0.0f, 0.0f, 0.5f, 0.0f, 0.0f}, 0.01f);
    assert(t.size() == 1 && t[0] == 0.5f);
''',
            ),
            EditDelta(
                delta_id="peak_level_ignore_nan",
                instruction="Update `peak_level` to skip NaN/Inf samples (`!std::isfinite(s)`) when computing the maximum absolute sample amplitude.",
                old_block='''float peak_level(const std::vector<float>& samples) {
    float peak = 0.0f;
    for (float s : samples) {
        float a = std::fabs(s);
        if (a > peak) {
            peak = a;
        }
    }
    return peak;
}''',
                new_block='''float peak_level(const std::vector<float>& samples) {
    float peak = 0.0f;
    for (float s : samples) {
        if (!std::isfinite(s)) {
            continue;
        }
        float a = std::fabs(s);
        if (a > peak) {
            peak = a;
        }
    }
    return peak;
}''',
                touched_symbols=("peak_level",),
                test_body='''    assert(peak_level({0.25f, INFINITY, -0.75f}) == 0.75f);
''',
                base_behavior_test='''    assert(std::isinf(peak_level({0.25f, INFINITY, -0.75f})));
''',
            ),
        ),
    ),
    # =========================================================================
    # 6. cpp_packet_sched — Deficit round-robin network packet scheduler
    # =========================================================================
    CodebaseSpec(
        family="cpp_packet_sched",
        language="cpp",
        split="train",
        file_path="packet_sched.cpp",
        all_symbols=(
            "Packet",
            "FlowQueue",
            "DRRScheduler",
        ),
        base_code='''#include <cstddef>
#include <deque>
#include <optional>
#include <vector>

struct Packet {
    int id;
    int bytes;
};

struct FlowQueue {
    int quantum;
    int deficit = 0;
    std::size_t max_packets;
    std::deque<Packet> queue;
    std::size_t dropped = 0;
    std::size_t sent_bytes = 0;
};

class DRRScheduler {
public:
    explicit DRRScheduler(std::vector<FlowQueue> flows)
        : flows_(std::move(flows)), cursor_(0) {}

    bool enqueue(std::size_t flow_idx, Packet pkt) {
        if (flow_idx >= flows_.size() || pkt.bytes <= 0) {
            return false;
        }
        auto& fq = flows_[flow_idx];
        if (fq.queue.size() >= fq.max_packets) {
            ++fq.dropped;
            return false;
        }
        fq.queue.push_back(pkt);
        return true;
    }

    std::optional<Packet> dequeue_next() {
        if (flows_.empty()) {
            return std::nullopt;
        }
        bool any_non_empty = false;
        for (const auto& fq : flows_) {
            if (!fq.queue.empty()) {
                any_non_empty = true;
                break;
            }
        }
        if (!any_non_empty) {
            return std::nullopt;
        }
        for (std::size_t guard = 0; guard < flows_.size() * 64; ++guard) {
            auto& fq = flows_[cursor_];
            if (fq.queue.empty()) {
                fq.deficit = 0;
                cursor_ = (cursor_ + 1) % flows_.size();
                continue;
            }
            if (fq.deficit < fq.queue.front().bytes) {
                fq.deficit += fq.quantum;
            }
            if (fq.deficit >= fq.queue.front().bytes) {
                Packet p = fq.queue.front();
                fq.queue.pop_front();
                fq.deficit -= p.bytes;
                fq.sent_bytes += static_cast<std::size_t>(p.bytes);
                if (fq.queue.empty()) {
                    fq.deficit = 0;
                    cursor_ = (cursor_ + 1) % flows_.size();
                } else if (fq.deficit < fq.queue.front().bytes) {
                    cursor_ = (cursor_ + 1) % flows_.size();
                }
                return p;
            }
            cursor_ = (cursor_ + 1) % flows_.size();
        }
        return std::nullopt;
    }

    std::size_t pending_count() const {
        std::size_t total = 0;
        for (const auto& fq : flows_) {
            total += fq.queue.size();
        }
        return total;
    }

    std::size_t total_dropped() const {
        std::size_t total = 0;
        for (const auto& fq : flows_) {
            total += fq.dropped;
        }
        return total;
    }

    std::size_t sent_bytes(std::size_t flow_idx) const {
        if (flow_idx >= flows_.size()) {
            return 0;
        }
        return flows_[flow_idx].sent_bytes;
    }

private:
    std::vector<FlowQueue> flows_;
    std::size_t cursor_;
};
''',
        test_header='#include "packet_sched.cpp"\n#include <cassert>\n\nint main() {\n',
        base_tests='''    DRRScheduler sched({FlowQueue{100, 0, 2, {}, 0, 0}, FlowQueue{100, 0, 2, {}, 0, 0}});
    assert(sched.enqueue(0, {1, 60}));
    assert(sched.enqueue(1, {2, 80}));
    auto p1 = sched.dequeue_next();
    auto p2 = sched.dequeue_next();
    assert(p1 && p1->id == 1 && p2 && p2->id == 2);
''',
        test_footer="    return 0;\n}\n",
        deltas=(
            EditDelta(
                delta_id="enqueue_drop_head_option",
                instruction="Add an optional `bool drop_head = false` parameter to `DRRScheduler::enqueue`. When `drop_head` is `true` and the flow queue is full (with `max_packets > 0`), pop the oldest packet from the front, increment `fq.dropped`, push the new packet, and return `true`.",
                old_block='''    bool enqueue(std::size_t flow_idx, Packet pkt) {
        if (flow_idx >= flows_.size() || pkt.bytes <= 0) {
            return false;
        }
        auto& fq = flows_[flow_idx];
        if (fq.queue.size() >= fq.max_packets) {
            ++fq.dropped;
            return false;
        }
        fq.queue.push_back(pkt);
        return true;
    }''',
                new_block='''    bool enqueue(std::size_t flow_idx, Packet pkt, bool drop_head = false) {
        if (flow_idx >= flows_.size() || pkt.bytes <= 0) {
            return false;
        }
        auto& fq = flows_[flow_idx];
        if (fq.queue.size() >= fq.max_packets) {
            ++fq.dropped;
            if (!drop_head || fq.max_packets == 0) {
                return false;
            }
            fq.queue.pop_front();
        }
        fq.queue.push_back(pkt);
        return true;
    }''',
                touched_symbols=("DRRScheduler",),
                test_body='''    DRRScheduler s({FlowQueue{100, 0, 1, {}, 0, 0}});
    assert(s.enqueue(0, {1, 50}));
    assert(s.enqueue(0, {2, 50}, true));
    assert(s.total_dropped() == 1 && s.dequeue_next()->id == 2);
''',
                base_behavior_test='''    DRRScheduler s({FlowQueue{100, 0, 1, {}, 0, 0}});
    assert(s.enqueue(0, {1, 50}));
    assert(!s.enqueue(0, {2, 50}));
    assert(s.dequeue_next()->id == 1);
''',
            ),
            EditDelta(
                delta_id="dequeue_drop_zero_quantum_flow",
                instruction="In `DRRScheduler::dequeue_next`, if a non-empty flow has `fq.quantum <= 0`, drop its front packet (`fq.queue.pop_front(); ++fq.dropped; fq.deficit = 0;`) and advance `cursor_` instead of stalling indefinitely.",
                old_block='''            if (fq.queue.empty()) {
                fq.deficit = 0;
                cursor_ = (cursor_ + 1) % flows_.size();
                continue;
            }''',
                new_block='''            if (fq.queue.empty()) {
                fq.deficit = 0;
                cursor_ = (cursor_ + 1) % flows_.size();
                continue;
            }
            if (fq.quantum <= 0) {
                fq.queue.pop_front();
                ++fq.dropped;
                fq.deficit = 0;
                cursor_ = (cursor_ + 1) % flows_.size();
                continue;
            }''',
                touched_symbols=("DRRScheduler",),
                test_body='''    DRRScheduler s({FlowQueue{0, 0, 2, {}, 0, 0}, FlowQueue{100, 0, 2, {}, 0, 0}});
    s.enqueue(0, {1, 50});
    s.enqueue(1, {2, 50});
    assert(s.dequeue_next()->id == 2 && s.total_dropped() == 1);
''',
                base_behavior_test='''    DRRScheduler s({FlowQueue{0, 0, 2, {}, 0, 0}, FlowQueue{100, 0, 2, {}, 0, 0}});
    s.enqueue(0, {1, 50});
    s.enqueue(1, {2, 50});
    assert(s.dequeue_next()->id == 2 && s.total_dropped() == 0);
''',
            ),
            EditDelta(
                delta_id="pending_count_single_flow_overload",
                instruction="Add a `pending_bytes()` const method right after `pending_count()` returning the total bytes across all queued packets in all flows.",
                old_block='''    std::size_t pending_count() const {
        std::size_t total = 0;
        for (const auto& fq : flows_) {
            total += fq.queue.size();
        }
        return total;
    }''',
                new_block='''    std::size_t pending_count() const {
        std::size_t total = 0;
        for (const auto& fq : flows_) {
            total += fq.queue.size();
        }
        return total;
    }

    std::size_t pending_bytes() const {
        std::size_t total = 0;
        for (const auto& fq : flows_) {
            for (const auto& p : fq.queue) {
                total += static_cast<std::size_t>(p.bytes);
            }
        }
        return total;
    }''',
                touched_symbols=("DRRScheduler",),
                test_body='''    DRRScheduler s({FlowQueue{100, 0, 4, {}, 0, 0}});
    s.enqueue(0, {1, 40});
    s.enqueue(0, {2, 75});
    assert(s.pending_bytes() == 115);
''',
                base_behavior_test='''    DRRScheduler s({FlowQueue{100, 0, 4, {}, 0, 0}});
    s.enqueue(0, {1, 40});
    assert(s.pending_count() == 1);
''',
            ),
            EditDelta(
                delta_id="total_sent_bytes_method",
                instruction="Add `std::size_t total_sent_bytes() const` right after `sent_bytes(std::size_t flow_idx)` returning the sum of `sent_bytes` across all flows.",
                old_block='''    std::size_t sent_bytes(std::size_t flow_idx) const {
        if (flow_idx >= flows_.size()) {
            return 0;
        }
        return flows_[flow_idx].sent_bytes;
    }''',
                new_block='''    std::size_t sent_bytes(std::size_t flow_idx) const {
        if (flow_idx >= flows_.size()) {
            return 0;
        }
        return flows_[flow_idx].sent_bytes;
    }

    std::size_t total_sent_bytes() const {
        std::size_t total = 0;
        for (const auto& fq : flows_) {
            total += fq.sent_bytes;
        }
        return total;
    }''',
                touched_symbols=("DRRScheduler",),
                test_body='''    DRRScheduler s({FlowQueue{100, 0, 2, {}, 0, 0}, FlowQueue{100, 0, 2, {}, 0, 0}});
    s.enqueue(0, {1, 30});
    s.enqueue(1, {2, 45});
    (void)s.dequeue_next();
    (void)s.dequeue_next();
    assert(s.total_sent_bytes() == 75);
''',
                base_behavior_test='''    DRRScheduler s({FlowQueue{100, 0, 2, {}, 0, 0}});
    s.enqueue(0, {1, 30});
    (void)s.dequeue_next();
    assert(s.sent_bytes(0) == 30);
''',
            ),
            EditDelta(
                delta_id="total_dropped_flow_filter",
                instruction="Add an optional `int flow_idx = -1` parameter to `DRRScheduler::total_dropped` so when `flow_idx >= 0` it returns only that flow's dropped count (or `0` if out of range).",
                old_block='''    std::size_t total_dropped() const {
        std::size_t total = 0;
        for (const auto& fq : flows_) {
            total += fq.dropped;
        }
        return total;
    }''',
                new_block='''    std::size_t total_dropped(int flow_idx = -1) const {
        if (flow_idx >= 0) {
            std::size_t idx = static_cast<std::size_t>(flow_idx);
            return idx < flows_.size() ? flows_[idx].dropped : 0;
        }
        std::size_t total = 0;
        for (const auto& fq : flows_) {
            total += fq.dropped;
        }
        return total;
    }''',
                touched_symbols=("DRRScheduler",),
                test_body='''    DRRScheduler s({FlowQueue{100, 0, 1, {}, 0, 0}, FlowQueue{100, 0, 1, {}, 0, 0}});
    s.enqueue(0, {1, 10});
    s.enqueue(0, {2, 10});
    assert(s.total_dropped(0) == 1 && s.total_dropped(1) == 0);
''',
                base_behavior_test='''    DRRScheduler s({FlowQueue{100, 0, 1, {}, 0, 0}});
    s.enqueue(0, {1, 10});
    s.enqueue(0, {2, 10});
    assert(s.total_dropped() == 1);
''',
            ),
        ),
    ),
    # =========================================================================
    # 7. cpp_rle_codec — Run-length & delta byte compressor/decompressor
    # =========================================================================
    CodebaseSpec(
        family="cpp_rle_codec",
        language="cpp",
        split="train",
        file_path="rle_codec.cpp",
        all_symbols=(
            "rle_encode",
            "rle_decode",
            "delta_encode",
            "delta_decode",
            "compression_ratio",
        ),
        base_code='''#include <cstdint>
#include <stdexcept>
#include <vector>

std::vector<std::uint8_t> rle_encode(const std::vector<std::uint8_t>& input) {
    std::vector<std::uint8_t> out;
    std::size_t i = 0;
    while (i < input.size()) {
        std::uint8_t val = input[i];
        std::size_t run = 1;
        while (i + run < input.size() && input[i + run] == val && run < 255) {
            ++run;
        }
        out.push_back(static_cast<std::uint8_t>(run));
        out.push_back(val);
        i += run;
    }
    return out;
}

std::vector<std::uint8_t> rle_decode(const std::vector<std::uint8_t>& encoded) {
    if (encoded.size() % 2 != 0) {
        throw std::invalid_argument("odd rle buffer length");
    }
    std::vector<std::uint8_t> out;
    for (std::size_t i = 0; i < encoded.size(); i += 2) {
        std::uint8_t count = encoded[i];
        std::uint8_t val = encoded[i + 1];
        if (count == 0) {
            throw std::invalid_argument("zero run length");
        }
        out.insert(out.end(), count, val);
    }
    return out;
}

std::vector<std::int16_t> delta_encode(const std::vector<std::int16_t>& vals) {
    if (vals.empty()) {
        return {};
    }
    std::vector<std::int16_t> out;
    out.reserve(vals.size());
    out.push_back(vals[0]);
    for (std::size_t i = 1; i < vals.size(); ++i) {
        out.push_back(static_cast<std::int16_t>(vals[i] - vals[i - 1]));
    }
    return out;
}

std::vector<std::int16_t> delta_decode(const std::vector<std::int16_t>& deltas) {
    if (deltas.empty()) {
        return {};
    }
    std::vector<std::int16_t> out;
    out.reserve(deltas.size());
    out.push_back(deltas[0]);
    for (std::size_t i = 1; i < deltas.size(); ++i) {
        out.push_back(static_cast<std::int16_t>(out.back() + deltas[i]));
    }
    return out;
}

double compression_ratio(std::size_t raw_bytes, std::size_t encoded_bytes) {
    if (raw_bytes == 0) {
        return 1.0;
    }
    return static_cast<double>(encoded_bytes) / static_cast<double>(raw_bytes);
}
''',
        test_header='#include "rle_codec.cpp"\n#include <cassert>\n#include <cmath>\n\nint main() {\n',
        base_tests='''    std::vector<std::uint8_t> raw = {5, 5, 5, 9, 9};
    auto enc = rle_encode(raw);
    assert(enc == (std::vector<std::uint8_t>{3, 5, 2, 9}));
    assert(rle_decode(enc) == raw);
    std::vector<std::int16_t> seq = {10, 12, 15, 11};
    assert(delta_decode(delta_encode(seq)) == seq);
''',
        test_footer="    return 0;\n}\n",
        deltas=(
            EditDelta(
                delta_id="rle_encode_max_run_param",
                instruction="Add an optional `std::uint8_t max_run = 255` parameter to `rle_encode` (clamping `0` to `1`) so callers can chunk runs at smaller boundaries.",
                old_block='''std::vector<std::uint8_t> rle_encode(const std::vector<std::uint8_t>& input) {
    std::vector<std::uint8_t> out;
    std::size_t i = 0;
    while (i < input.size()) {
        std::uint8_t val = input[i];
        std::size_t run = 1;
        while (i + run < input.size() && input[i + run] == val && run < 255) {
            ++run;
        }''',
                new_block='''std::vector<std::uint8_t> rle_encode(const std::vector<std::uint8_t>& input, std::uint8_t max_run = 255) {
    std::size_t cap = max_run == 0 ? 1 : max_run;
    std::vector<std::uint8_t> out;
    std::size_t i = 0;
    while (i < input.size()) {
        std::uint8_t val = input[i];
        std::size_t run = 1;
        while (i + run < input.size() && input[i + run] == val && run < cap) {
            ++run;
        }''',
                touched_symbols=("rle_encode",),
                test_body='''    auto e = rle_encode({7, 7, 7, 7, 7}, 2);
    assert(e == (std::vector<std::uint8_t>{2, 7, 2, 7, 1, 7}));
''',
                base_behavior_test='''    auto e = rle_encode({7, 7, 7, 7, 7});
    assert(e == (std::vector<std::uint8_t>{5, 7}));
''',
            ),
            EditDelta(
                delta_id="rle_decode_max_output_guard",
                instruction="Add an optional `std::size_t max_output = 0` parameter to `rle_decode` so when `max_output > 0` and decoding would exceed `max_output` bytes, it throws `std::length_error(\"decoded size exceeds limit\")` before allocating.",
                old_block='''std::vector<std::uint8_t> rle_decode(const std::vector<std::uint8_t>& encoded) {
    if (encoded.size() % 2 != 0) {
        throw std::invalid_argument("odd rle buffer length");
    }
    std::vector<std::uint8_t> out;
    for (std::size_t i = 0; i < encoded.size(); i += 2) {
        std::uint8_t count = encoded[i];
        std::uint8_t val = encoded[i + 1];
        if (count == 0) {
            throw std::invalid_argument("zero run length");
        }
        out.insert(out.end(), count, val);
    }
    return out;
}''',
                new_block='''std::vector<std::uint8_t> rle_decode(const std::vector<std::uint8_t>& encoded, std::size_t max_output = 0) {
    if (encoded.size() % 2 != 0) {
        throw std::invalid_argument("odd rle buffer length");
    }
    std::vector<std::uint8_t> out;
    for (std::size_t i = 0; i < encoded.size(); i += 2) {
        std::uint8_t count = encoded[i];
        std::uint8_t val = encoded[i + 1];
        if (count == 0) {
            throw std::invalid_argument("zero run length");
        }
        if (max_output > 0 && out.size() + count > max_output) {
            throw std::length_error("decoded size exceeds limit");
        }
        out.insert(out.end(), count, val);
    }
    return out;
}''',
                touched_symbols=("rle_decode",),
                test_body='''    bool threw = false;
    try { (void)rle_decode({10, 1}, 5); } catch (const std::length_error&) { threw = true; }
    assert(threw);
''',
                base_behavior_test='''    assert(rle_decode({10, 1}).size() == 10);
''',
            ),
            EditDelta(
                delta_id="delta_encode_base_offset",
                instruction="Add an optional `std::int16_t initial = 0` parameter to `delta_encode` so the first output element is `vals[0] - initial` instead of `vals[0]`.",
                old_block='''std::vector<std::int16_t> delta_encode(const std::vector<std::int16_t>& vals) {
    if (vals.empty()) {
        return {};
    }
    std::vector<std::int16_t> out;
    out.reserve(vals.size());
    out.push_back(vals[0]);''',
                new_block='''std::vector<std::int16_t> delta_encode(const std::vector<std::int16_t>& vals, std::int16_t initial = 0) {
    if (vals.empty()) {
        return {};
    }
    std::vector<std::int16_t> out;
    out.reserve(vals.size());
    out.push_back(static_cast<std::int16_t>(vals[0] - initial));''',
                touched_symbols=("delta_encode",),
                test_body='''    auto d = delta_encode({100, 105}, 90);
    assert(d[0] == 10 && d[1] == 5);
''',
                base_behavior_test='''    auto d = delta_encode({100, 105});
    assert(d[0] == 100 && d[1] == 5);
''',
            ),
            EditDelta(
                delta_id="delta_decode_base_offset",
                instruction="Add an optional `std::int16_t initial = 0` parameter to `delta_decode` so the first decoded value is `initial + deltas[0]`.",
                old_block='''std::vector<std::int16_t> delta_decode(const std::vector<std::int16_t>& deltas) {
    if (deltas.empty()) {
        return {};
    }
    std::vector<std::int16_t> out;
    out.reserve(deltas.size());
    out.push_back(deltas[0]);''',
                new_block='''std::vector<std::int16_t> delta_decode(const std::vector<std::int16_t>& deltas, std::int16_t initial = 0) {
    if (deltas.empty()) {
        return {};
    }
    std::vector<std::int16_t> out;
    out.reserve(deltas.size());
    out.push_back(static_cast<std::int16_t>(initial + deltas[0]));''',
                touched_symbols=("delta_decode",),
                test_body='''    auto v = delta_decode({10, 5}, 90);
    assert(v[0] == 100 && v[1] == 105);
''',
                base_behavior_test='''    auto v = delta_decode({10, 5});
    assert(v[0] == 10 && v[1] == 15);
''',
            ),
            EditDelta(
                delta_id="compression_ratio_savings_mode",
                instruction="Add an optional `bool as_savings = false` flag to `compression_ratio` that returns `1.0 - (encoded_bytes / raw_bytes)` (or `0.0` when `raw_bytes == 0`) when `true`.",
                old_block='''double compression_ratio(std::size_t raw_bytes, std::size_t encoded_bytes) {
    if (raw_bytes == 0) {
        return 1.0;
    }
    return static_cast<double>(encoded_bytes) / static_cast<double>(raw_bytes);
}''',
                new_block='''double compression_ratio(std::size_t raw_bytes, std::size_t encoded_bytes, bool as_savings = false) {
    if (raw_bytes == 0) {
        return as_savings ? 0.0 : 1.0;
    }
    double r = static_cast<double>(encoded_bytes) / static_cast<double>(raw_bytes);
    return as_savings ? (1.0 - r) : r;
}''',
                touched_symbols=("compression_ratio",),
                test_body='''    assert(std::fabs(compression_ratio(100, 40, true) - 0.6) < 1e-9);
    assert(compression_ratio(0, 0, true) == 0.0);
''',
                base_behavior_test='''    assert(std::fabs(compression_ratio(100, 40) - 0.4) < 1e-9);
''',
            ),
        ),
    ),
    # =========================================================================
    # 8. [VAL] cpp_val_bitset_ops — Dynamic word-backed bitset (HELD-OUT VAL)
    # =========================================================================
    CodebaseSpec(
        family="cpp_val_bitset_ops",
        language="cpp",
        split="val",
        file_path="dyn_bitset.cpp",
        all_symbols=(
            "DynBitset",
        ),
        base_code='''#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

class DynBitset {
public:
    explicit DynBitset(std::size_t num_bits)
        : num_bits_(num_bits), words_((num_bits + 63) / 64, 0ULL) {}

    std::size_t size() const { return num_bits_; }

    bool test(std::size_t pos) const {
        if (pos >= num_bits_) {
            return false;
        }
        return (words_[pos / 64] & (1ULL << (pos % 64))) != 0ULL;
    }

    void set(std::size_t pos) {
        if (pos < num_bits_) {
            words_[pos / 64] |= (1ULL << (pos % 64));
        }
    }

    void reset(std::size_t pos) {
        if (pos < num_bits_) {
            words_[pos / 64] &= ~(1ULL << (pos % 64));
        }
    }

    void flip(std::size_t pos) {
        if (pos < num_bits_) {
            words_[pos / 64] ^= (1ULL << (pos % 64));
        }
    }

    std::size_t count() const {
        std::size_t total = 0;
        for (std::uint64_t w : words_) {
            total += static_cast<std::size_t>(std::popcount(w));
        }
        return total;
    }

    int find_first_set() const {
        for (std::size_t wi = 0; wi < words_.size(); ++wi) {
            if (words_[wi] != 0ULL) {
                std::size_t bit = wi * 64 + static_cast<std::size_t>(std::countr_zero(words_[wi]));
                if (bit < num_bits_) {
                    return static_cast<int>(bit);
                }
            }
        }
        return -1;
    }

    DynBitset bit_and(const DynBitset& other) const {
        std::size_t n = num_bits_ < other.num_bits_ ? num_bits_ : other.num_bits_;
        DynBitset res(n);
        for (std::size_t i = 0; i < res.words_.size(); ++i) {
            res.words_[i] = words_[i] & other.words_[i];
        }
        return res;
    }

    DynBitset bit_or(const DynBitset& other) const {
        std::size_t n = num_bits_ > other.num_bits_ ? num_bits_ : other.num_bits_;
        DynBitset res(n);
        for (std::size_t i = 0; i < words_.size(); ++i) {
            res.words_[i] |= words_[i];
        }
        for (std::size_t i = 0; i < other.words_.size(); ++i) {
            res.words_[i] |= other.words_[i];
        }
        return res;
    }

    std::vector<std::size_t> set_indices() const {
        std::vector<std::size_t> out;
        for (std::size_t i = 0; i < num_bits_; ++i) {
            if (test(i)) {
                out.push_back(i);
            }
        }
        return out;
    }

private:
    std::size_t num_bits_;
    std::vector<std::uint64_t> words_;
};
''',
        test_header='#include "dyn_bitset.cpp"\n#include <cassert>\n\nint main() {\n',
        base_tests='''    DynBitset a(100);
    a.set(3);
    a.set(70);
    assert(a.count() == 2 && a.find_first_set() == 3);
    a.flip(3);
    assert(!a.test(3) && a.find_first_set() == 70);
''',
        test_footer="    return 0;\n}\n",
        deltas=(
            EditDelta(
                delta_id="set_all_method",
                instruction="Add a `void set_all()` method right after `reset(std::size_t pos)` that sets every bit in `[0, num_bits_)` to `1` while keeping unused tail bits in the final word cleared to `0`.",
                old_block='''    void reset(std::size_t pos) {
        if (pos < num_bits_) {
            words_[pos / 64] &= ~(1ULL << (pos % 64));
        }
    }''',
                new_block='''    void reset(std::size_t pos) {
        if (pos < num_bits_) {
            words_[pos / 64] &= ~(1ULL << (pos % 64));
        }
    }

    void set_all() {
        for (auto& w : words_) {
            w = ~0ULL;
        }
        if (num_bits_ % 64 != 0 && !words_.empty()) {
            words_.back() = (1ULL << (num_bits_ % 64)) - 1ULL;
        }
    }''',
                touched_symbols=("DynBitset",),
                test_body='''    DynBitset x(70);
    x.set_all();
    assert(x.count() == 70 && x.test(69) && !x.test(70));
''',
                base_behavior_test='''    DynBitset x(10), y(10);
    x.set(2); y.set(2);
    assert(x.bit_and(y).count() == 1);
''',
            ),
            EditDelta(
                delta_id="find_first_set_from_pos",
                instruction="Add an optional `std::size_t start_pos = 0` parameter to `DynBitset::find_first_set` to search for the first set bit at index `>= start_pos`.",
                old_block='''    int find_first_set() const {
        for (std::size_t wi = 0; wi < words_.size(); ++wi) {
            if (words_[wi] != 0ULL) {
                std::size_t bit = wi * 64 + static_cast<std::size_t>(std::countr_zero(words_[wi]));
                if (bit < num_bits_) {
                    return static_cast<int>(bit);
                }
            }
        }
        return -1;
    }''',
                new_block='''    int find_first_set(std::size_t start_pos = 0) const {
        if (start_pos >= num_bits_) {
            return -1;
        }
        std::size_t start_word = start_pos / 64;
        for (std::size_t wi = start_word; wi < words_.size(); ++wi) {
            std::uint64_t w = words_[wi];
            if (wi == start_word && (start_pos % 64) != 0) {
                w &= (~0ULL << (start_pos % 64));
            }
            if (w != 0ULL) {
                std::size_t bit = wi * 64 + static_cast<std::size_t>(std::countr_zero(w));
                if (bit < num_bits_) {
                    return static_cast<int>(bit);
                }
            }
        }
        return -1;
    }''',
                touched_symbols=("DynBitset",),
                test_body='''    DynBitset b(128);
    b.set(5); b.set(12); b.set(70);
    assert(b.find_first_set(6) == 12);
    assert(b.find_first_set(13) == 70);
''',
                base_behavior_test='''    DynBitset b(128);
    b.set(5); b.set(70);
    assert(b.find_first_set() == 5);
''',
            ),
            EditDelta(
                delta_id="set_range_method",
                instruction="Add a `void set_range(std::size_t lo, std::size_t hi)` method right after `set(std::size_t pos)` that sets all bits in half-open `[lo, min(hi, num_bits_))`.",
                old_block='''    void set(std::size_t pos) {
        if (pos < num_bits_) {
            words_[pos / 64] |= (1ULL << (pos % 64));
        }
    }''',
                new_block='''    void set(std::size_t pos) {
        if (pos < num_bits_) {
            words_[pos / 64] |= (1ULL << (pos % 64));
        }
    }

    void set_range(std::size_t lo, std::size_t hi) {
        std::size_t end = hi < num_bits_ ? hi : num_bits_;
        for (std::size_t i = lo; i < end; ++i) {
            set(i);
        }
    }''',
                touched_symbols=("DynBitset",),
                test_body='''    DynBitset b(20);
    b.set_range(3, 7);
    assert(b.count() == 4 && b.test(3) && b.test(6) && !b.test(7));
''',
                base_behavior_test='''    DynBitset b(20);
    b.set(3);
    assert(b.count() == 1);
''',
            ),
            EditDelta(
                delta_id="bit_xor_method",
                instruction="Add `DynBitset bit_xor(const DynBitset& other) const` right after `bit_or`, sized to `max(num_bits_, other.num_bits_)` with word-wise XOR.",
                old_block='''        for (std::size_t i = 0; i < other.words_.size(); ++i) {
            res.words_[i] |= other.words_[i];
        }
        return res;
    }''',
                new_block='''        for (std::size_t i = 0; i < other.words_.size(); ++i) {
            res.words_[i] |= other.words_[i];
        }
        return res;
    }

    DynBitset bit_xor(const DynBitset& other) const {
        std::size_t n = num_bits_ > other.num_bits_ ? num_bits_ : other.num_bits_;
        DynBitset res(n);
        for (std::size_t i = 0; i < words_.size(); ++i) {
            res.words_[i] ^= words_[i];
        }
        for (std::size_t i = 0; i < other.words_.size(); ++i) {
            res.words_[i] ^= other.words_[i];
        }
        return res;
    }''',
                touched_symbols=("DynBitset",),
                test_body='''    DynBitset a(16), b(16);
    a.set(1); a.set(2);
    b.set(2); b.set(3);
    auto x = a.bit_xor(b);
    assert(x.test(1) && !x.test(2) && x.test(3));
''',
                base_behavior_test='''    DynBitset a(16), b(16);
    a.set(1); b.set(2);
    assert(a.bit_or(b).count() == 2);
''',
            ),
            EditDelta(
                delta_id="set_indices_limit_param",
                instruction="Add an optional `std::size_t limit = 0` parameter to `DynBitset::set_indices` so when `limit > 0`, it returns at most the first `limit` set bit indices.",
                old_block='''    std::vector<std::size_t> set_indices() const {
        std::vector<std::size_t> out;
        for (std::size_t i = 0; i < num_bits_; ++i) {
            if (test(i)) {
                out.push_back(i);
            }
        }
        return out;
    }''',
                new_block='''    std::vector<std::size_t> set_indices(std::size_t limit = 0) const {
        std::vector<std::size_t> out;
        for (std::size_t i = 0; i < num_bits_; ++i) {
            if (test(i)) {
                out.push_back(i);
                if (limit > 0 && out.size() >= limit) {
                    break;
                }
            }
        }
        return out;
    }''',
                touched_symbols=("DynBitset",),
                test_body='''    DynBitset b(32);
    b.set(2); b.set(5); b.set(9);
    assert(b.set_indices(2) == (std::vector<std::size_t>{2, 5}));
''',
                base_behavior_test='''    DynBitset b(32);
    b.set(2); b.set(5); b.set(9);
    assert(b.set_indices().size() == 3);
''',
            ),
        ),
    ),
)
