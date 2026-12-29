"""Shared types, prompts, and static exclusion checks for Rust-v3 Round 2."""

from dataclasses import dataclass
from typing import Optional

SYNTH_SYSTEM_PROMPTS = [
    (
        "You are an expert Rust software engineer.\n"
        "Implement the requested Rust function(s) from the specification and signature below "
        "using clean, idiomatic, safe Rust (edition 2021).\n\n"
        "Rules:\n"
        "- Match the exact function signature, types, and edge-case semantics described in the specification.\n"
        "- Use only the Rust standard library (`std`). Do not use `unsafe`, `todo!()`, `unimplemented!()`, or `#[allow(...)]`.\n"
        "- Do not include `#[cfg(test)]` or a `main` function.\n"
        "- Return ONLY the complete Rust implementation inside a single fenced ```rust ... ``` code block."
    ),
    (
        "You are a senior Rust developer writing production-quality library code.\n"
        "Given a docstring specification and Rust function signature, write a correct, panic-free, "
        "idiomatic implementation.\n\n"
        "Requirements:\n"
        "1. Handle all boundary conditions (empty inputs, single elements, overflow, and multi-byte UTF-8) strictly per the specification.\n"
        "2. Stick to safe standard-library Rust with no external crates, no `unsafe`, and no placeholder macros.\n"
        "3. Omit test modules and commentary—output ONLY a single ```rust ... ``` code block containing the complete solution."
    ),
    (
        "You are a Rust programming specialist.\n"
        "Complete the specified Rust library module so that it satisfies every functional and edge-case requirement in the prompt.\n\n"
        "Guidelines:\n"
        "- Keep the exact public signatures and return types.\n"
        "- Prefer checked/saturating arithmetic, character-safe UTF-8 handling, and clear ownership.\n"
        "- Output ONLY the final Rust code wrapped in one ```rust ... ``` block, with no explanations or unit tests."
    ),
]

REPAIR_SYSTEM_PROMPTS = [
    (
        "You are an expert Rust debugging and compiler-repair engineer.\n"
        "Given a Rust specification, buggy or non-compiling Rust code, and the observed compiler error "
        "or failing test behavior, provide the corrected implementation.\n\n"
        "Rules:\n"
        "1. Preserve the required public signature and exact runtime behavior across all edge cases.\n"
        "2. Do not use `unsafe`, `todo!()`, `unimplemented!()`, or `#[allow(...)]`.\n"
        "3. Output ONLY the complete, fixed Rust code in a single fenced ```rust ... ``` code block "
        "with no extra prose or `#[cfg(test)]` module."
    ),
    (
        "You are a Rust correctness and borrow-checker specialist.\n"
        "Fix the provided Rust implementation so that it compiles cleanly and passes all behavioral "
        "requirements without workarounds or dropped edge cases.\n\n"
        "Constraints:\n"
        "- Keep public types and signatures compatible with the specification.\n"
        "- Use safe, idiomatic standard-library Rust only.\n"
        "- Respond ONLY with the repaired Rust code inside a single ```rust ... ``` block (no commentary, no tests)."
    ),
    (
        "You are a senior Rust systems programmer.\n"
        "Analyze the specification and the failure report (compiler diagnostic or edge-case test failure), "
        "then rewrite the Rust code to eliminate the root cause while preserving exact intended semantics.\n\n"
        "Output format:\n"
        "- Return ONLY a single ```rust ... ``` fenced code block containing the complete fixed module.\n"
        "- Exclude `#[cfg(test)]`, `main`, `unsafe`, and explanatory text."
    ),
]

# Static exclusion list of well-known HumanEval & Exercism Rust function/task identifiers.
# Built purely from public knowledge — never reading any local eval benchmark files.
STATIC_EXCLUSION_NAMES = frozenset({
    # HumanEval function names
    "has_close_elements", "separate_paren_groups", "truncate_number", "below_zero",
    "mean_absolute_deviation", "intersperse", "parse_nested_parens", "filter_by_substring",
    "sum_product", "rolling_max", "make_palindrome", "string_xor", "longest",
    "greatest_common_divisor", "all_prefixes", "string_sequence", "count_distinct_characters",
    "parse_music", "how_many_times", "sort_numbers", "find_closest_elements",
    "rescale_to_unit", "filter_integers", "strlen", "largest_divisor", "factorize",
    "remove_duplicates", "flip_case", "concatenate", "filter_by_prefix", "get_positive",
    "is_prime", "find_zero", "sort_third", "unique", "max_element", "fizz_buzz",
    "sort_even", "prime_fib", "triples_sum_to_zero", "car_race_collision", "incr_list",
    "pairs_sum_to_zero", "change_base", "triangle_area", "fib4", "median", "is_palindrome",
    "modp", "remove_vowels", "below_threshold", "add", "same_chars", "fib",
    "correct_bracketing", "monotonic", "common", "largest_prime_factor", "sum_to_n",
    "derivative", "fibfib", "vowels_count", "circular_shift", "digit_sum",
    "fruit_distribution", "pluck", "search", "strange_sort_list", "will_it_fly",
    "smallest_change", "total_match", "is_multiply_prime", "is_simple_power", "iscube",
    "hex_key", "decimal_to_binary", "is_happy", "numerical_letter_grade", "prime_length",
    "starts_one_ends", "solve", "anti_shuffle", "get_row", "sort_array", "encrypt",
    "next_smallest", "is_bored", "any_int", "encode", "skjkasdkd", "check_dict_case",
    "count_up_to", "multiply", "count_upper", "closest_integer", "make_a_pile",
    "words_string", "choose_num", "rounded_avg", "unique_digits", "by_length",
    "even_odd_palindrome", "count_nums", "move_one_ball", "exchange", "histogram",
    "reverse_delete", "odd_count", "min_sub_array_sum", "max_fill", "select_words",
    "get_closest_vowel", "match_parens", "maximum", "solution", "add_elements",
    "get_odd_collatz", "valid_date", "split_words", "is_sorted", "intersection",
    "prod_signs", "min_path", "tri", "digits", "is_nested", "sum_squares",
    "check_if_last_char_is_a_letter", "can_arrange", "largest_smallest_integers",
    "compare_one", "is_equal_to_sum_even", "special_factorial", "fix_spaces",
    "file_name_check", "words_in_sentence", "simplify", "order_by_points",
    "special_filter", "get_max_triples", "bf", "sorted_list_sum", "x_or_y",
    "double_the_difference", "compare", "strongest_extension", "cycpattern_check",
    "even_odd_count", "int_to_mini_roman", "right_angle_triangle", "find_max", "eat",
    "do_algebra", "string_to_md5", "generate_integers",
    # Exercism Rust track names
    "gigasecond", "clock", "anagram", "space_age", "sublist", "minesweeper", "luhn",
    "armstrong_numbers", "beer_song", "difference_of_squares", "nth_prime", "proverb",
    "raindrops", "grains", "bob", "matching_brackets", "prime_factors", "sum_of_multiples",
    "collatz_conjecture", "series", "diffie_hellman", "high_scores", "leap",
    "reverse_string", "acronym", "allergies", "all_your_base", "alphametics",
    "binary_search", "bowling", "decimal", "dot_dsl", "eliuds_eggs", "etl",
    "grade_school", "hamming", "isbn_verifier", "isogram", "kindergarten_garden",
    "nucleotide_count", "paasio", "palindrome_products", "pangram", "pascals_triangle",
    "perfect_numbers", "phone_number", "pig_latin", "protein_translation", "queen_attack",
    "rail_fence_cipher", "rna_transcription", "robot_name", "robot_simulator",
    "rotational_cipher", "run_length_encoding", "saddle_points", "say", "scrabble_score",
    "sieve", "simple_cipher", "simple_linked_list", "spiral_matrix", "tournament",
    "triangle", "two_bucket", "variable_length_quantity", "word_count", "wordy", "yacht",
    "dominoes", "forth", "grep", "macros", "ocr_numbers", "parallel_letter_frequency",
    "poker", "react", "rectangles", "roman_numerals", "scale_generator",
    "secret_handshake", "xorcism", "circular_buffer", "crypto_square", "custom_set",
    "diamond", "fizzy", "knapsack", "largest_series_product", "list_ops", "matrix",
    "pythagorean_triplet", "two_fer",
})


@dataclass
class ProblemCase:
    task_id: str
    family_id: str
    split: str           # "train" or "val"
    category: str        # "r2_synthesis", "r2_semantic_repair", "r2_ownership_behavior"
    topic: str           # sub-domain tag
    fn_name: str
    spec: str            # clear specification + signature (for user prompt)
    solution_code: str   # compiling + passing Rust solution (assistant target)
    test_code: str       # body of #[test] fn run_tests() { ... }
    buggy_code: Optional[str] = None          # for semantic_repair (compiles, fails tests) or ownership_behavior (fails compile)
    failure_hint: Optional[str] = None        # semantic failure description (augmented with real failure)
    compiler_error: Optional[str] = None      # filled dynamically from real rustc on remote-host
