"""Clean-room token stream policies. Compute snapshot oracles only for dry runs."""
from textwrap import indent


# Each operation has two local faults in addition to an input policy fault.
OPERATIONS = {
    "suffix_index": (
        "Map each final character to the list of tokens ending with it in encounter order.",
        """out = {}
for word in words:
    out.setdefault(word[-1], []).append(word)
return out""",
        ("word[-1]", "word[0]", "Groups by initial"),
        ("append(word)", "insert(0, word)", "Reverses bucket order"),
    ),
    "prefix_tree": (
        "Build a nested dictionary trie with True under the empty key at each terminal.",
        """tree = {}
for word in words:
    node = tree
    for ch in word:
        node = node.setdefault(ch, {})
    node[''] = True
return tree""",
        ("ch in word:", "ch in word[:-1]:", "Drops last edge"),
        ("node['']", "tree['']", "Marks root as terminal"),
    ),
    "letter_pairs": (
        "Count overlapping two-character substrings, never crossing token boundaries.",
        """counts = {}
for word in words:
    for i in range(len(word) - 1):
        pair = word[i:i+2]
        counts[pair] = counts.get(pair, 0) + 1
return counts""",
        (" - 1):", " - 2):", "Omits final substring"),
        ("counts.get(pair, 0)", "0", "Counts only presence"),
    ),
    "common_stem": (
        "Return the longest common prefix, or an empty string for no tokens.",
        """stem = words[0] if words else ''
for word in words[1:]:
    while stem and not word.startswith(stem):
        stem = stem[:-1]
return stem""",
        ("startswith", "endswith", "Uses suffix match"),
        ("words[1:]", "words[2:]", "Ignores second token"),
    ),
    "mirror_words": (
        "Return palindromes sorted by increasing length, breaking ties by original order.",
        """hits = [w for w in words if w == w[::-1]]
return sorted(hits, key=len)""",
        ("==", "!=", "Keeps non-palindromes"),
        ("key=len", "key=len, reverse=True", "Longest first"),
    ),
    "shared_letters": (
        "Return the sorted distinct characters present in every token, joined as a string.",
        """shared = set(words[0]) if words else set()
for w in words[1:]:
    shared &= set(w)
return ''.join(sorted(shared))""",
        ("&=", "|=", "Computes union"),
        ("sorted(shared)", "sorted(shared, reverse=True)", "Descending letters"),
    ),
    "zip_columns": (
        "Read vertically. Return one string per column, skipping missing positions.",
        """width = max(map(len, words), default=0)
return [''.join(w[i] for w in words if len(w) > i) for i in range(width)]""",
        ("max(", "min(", "Truncates to shortest token"),
        ("for w in words if len(w) > i", "for w in reversed(words) if len(w) > i", "Reads bottom up"),
    ),
    "path_stack": (
        "Resolve a rooted path from components. Ignore '.', and let '..' pop at most one level without escaping root. Other components are literal.",
        """stack = []
for part in words:
    if part == '..':
        if stack:
            stack.pop()
    elif part != '.':
        stack.append(part)
return '/' + '/'.join(stack)""",
        ("stack.pop()", "stack.clear()", "Clears all ancestors"),
        ("return '/' + ", "return ", "Omits root slash"),
    ),
    "anagram_sets": (
        "Return only anagram groups with multiple tokens. Preserve group discovery order and token order within each group.",
        """groups = {}
for w in words:
    key = ''.join(sorted(w))
    groups.setdefault(key, []).append(w)
return [g for g in groups.values() if len(g) > 1]""",
        ("sorted(w)", "sorted(set(w))", "Ignores repeated characters"),
        ("> 1", ">= 1", "Includes singleton groups"),
    ),
    "last_offsets": (
        "Map each character to the last zero-based token index containing it.",
        """positions = {}
for i, w in enumerate(words):
    for ch in w:
        positions[ch] = i
return positions""",
        ("positions[ch] = i", "positions.setdefault(ch, i)", "Uses earliest occurrence"),
        ("enumerate(words)", "enumerate(words, 1)", "One-based indexing"),
    ),
    "chain_breaks": (
        "List indices of tokens whose initial differs from the previous token's final character. Use zero-based indices.",
        """return [i for i in range(1, len(words)) if words[i][0] != words[i-1][-1]]""",
        ("!=", "==", "Reports matches"),
        ("i-1][-1]", "i-1][0]", "Compares two initials"),
    ),
    "length_runs": (
        "Encode each consecutive run of equal token lengths as a pair (length, count).",
        """runs = []
for w in words:
    size = len(w)
    if runs and runs[-1][0] == size:
        runs[-1] = (size, runs[-1][1] + 1)
    else:
        runs.append((size, 1))
return runs""",
        ("== size", "!= size", "Merges different lengths"),
        ("[1] + 1", "[1] + 2", "Overcounts repeated widths"),
    ),
    "slug_escape": (
        "Join tokens with hyphens, doubling literal hyphens within tokens.",
        """return '-'.join(w.replace('-', '--') for w in words)""",
        ("'--'", "''", "Removes literal hyphens"),
        ("'-'.join", "'_'.join", "Wrong separator"),
    ),
    "assignment_log": (
        "Read key=value tokens, ignoring missing separators and empty keys. Last value wins. Further '=' signs belong to the value.",
        """out = {}
for w in words:
    key, sep, value = w.partition('=')
    if sep and key:
        out[key] = value
return out""",
        ("partition", "rpartition", "Splits on last separator"),
        ("out[key] = value", "out.setdefault(key, value)", "First value wins"),
    ),
    "token_delta": (
        "Encode each token as (common prefix length with previous, remaining text). Begin with an empty predecessor.",
        """previous = ''
out = []
for token in words:
    n = 0
    for left, right in zip(previous, token):
        if left != right:
            break
        n += 1
    out.append((n, token[n:]))
    previous = token
return out""",
        ("break", "continue", "Counts scattered matches"),
        ("token[n:]", "token[n+1:]", "Drops first differing letter"),
    ),
    "initial_transitions": (
        "Map each initial to sorted distinct initials immediately following it. Omit initials without successors.",
        """edges = {}
for a, b in zip(words, words[1:]):
    edges.setdefault(a[0], set()).add(b[0])
return {k: sorted(v) for k, v in edges.items()}""",
        ("words[1:]", "words[2:]", "Skips immediate neighbor"),
        ("add(b[0])", "add(b[-1])", "Uses destination final"),
    ),
    "vowel_skeleton": (
        "Collapse each run of lowercase ASCII vowels to one asterisk inside each token. Preserve other characters.",
        """result = []
for word in words:
    active = False
    text = ''
    for ch in word:
        vowel = ch in 'aeiou'
        if not vowel:
            text += ch
        elif not active:
            text += '*'
        active = vowel
    result.append(text)
return result""",
        ("aeiou", "aeio", "Treats u as consonant"),
        ("elif not active:", "else:", "Expands vowel runs"),
    ),
    "unique_badges": (
        "Allocate unique labels in encounter order using the first two characters as the base. On collision append the smallest positive decimal suffix available, starting at 1.",
        """labels = []
for w in words:
    base = w[:2]
    candidate = base
    suffix = 1
    while candidate in labels:
        candidate = base + str(suffix)
        suffix += 1
    labels.append(candidate)
return labels""",
        ("suffix = 1", "suffix = 2", "Skips first suffix"),
        ("w[:2]", "w[:3]", "Uses oversized base"),
    ),
    "rotate_tokens": (
        "Rotate each token left by its zero-based token index, wrapping modulo its length.",
        """result = []
for i, w in enumerate(words):
    start = i % len(w)
    result.append(w[start:] + w[:start])
return result""",
        ("i %", "-i %", "Rotates right"),
        ("enumerate(words)", "enumerate(words, 1)", "Starts one position late"),
    ),
    "masked_tail": (
        "Replace all characters except the final two of each token with '#', preserving lengths.",
        """return ['#' * (len(w) - 2) + w[-2:] for w in words]""",
        ("w[-2:]", "w[:2]", "Keeps leading characters"),
        ("len(w) - 2", "len(w) - 1", "Adds excess masking"),
    ),
}

EXAMPLES = [
    ["a"], ["a=", "b=3"], ["home", "tmp", ".."], ["ab", "ba"], ["xxy", "xyx", "xxyy"],
    [], ["", " ", "x", "X", "  "], [" Tile ", "tile", "TILE", "tile"],
    ["abba", "aa", "civic", "kook", "noon", "xx", "end"],
    ["boat", "boar"], ["tab", "bat", "batt", "tap", "pat", "abc"],
    ["..", "home", "tmp", ".", "..", "web"], ["a-b", "c-d-e"],
    ["=bad", "key=1", "key=2=3", "ok=", "bare"],
    ["cat", "cot", "town", "near", "rain", "art"],
    ["queen", "soup", "blue", "up", "aunt"], ["aba", "baa", "ab"],
    ["a", "ß", "B", "cat", "CAT", "cat", "cat ", "  x "],
]


def snapshots(name, code, edits, variant):
    """Choose distinct examples exposing each fault before adding general cases."""
    targets = []
    for source in [code, *(code.replace(a, b, 1) for a, b, _ in edits)]:
        scope = {}
        exec(source, scope)
        targets.append(scope[name])
    reference, *mutants = targets
    examples = EXAMPLES[variant % len(EXAMPLES):] + EXAMPLES[:variant % len(EXAMPLES)]
    chosen = []
    for mutant in mutants:
        sample = next(x for x in examples if reference(x) != mutant(x))
        if sample not in chosen:
            chosen.append(sample)
    for sample in [[], *examples]:
        if sample not in chosen:
            chosen.append(sample)
        if len(chosen) >= 5:
            break

    lines = [f"from solution import {name}"]
    for i, sample in enumerate(chosen):
        if i == 0 or i == 1 + variant % 4:
            lines.extend(["", "", f"def test_{name}_{i}():"])
        call = f"{name}({sample!r})"
        expected = repr(reference(sample))
        style = (i + variant // 4) % 4
        if style == 0:
            lines.append(f"    assert {call} == {expected}")
        elif style == 1:
            lines.extend([f"    actual = {call}", f"    assert actual == {expected}"])
        elif style == 2:
            lines.extend([f"    expected = {expected}", f"    assert {call} == expected"])
        else:
            lines.append(f"    assert {expected} == {call}")
    return "\n".join(lines) + "\n"


def tasks():
    for name, (goal, body, fault, other) in OPERATIONS.items():
        for variant in range(16):
            transform = "s"
            policies = []
            if variant & 1:
                transform += ".strip()"
                policies.append("trim whitespace")
            if variant & 2:
                transform += ".casefold()"
                policies.append("apply Unicode case folding")
            minimum = (2 if name in {"assignment_log", "letter_pairs", "anagram_sets"} else 1) + bool(variant & 4)
            policies.append(f"keep strings of length >= {minimum}")
            code = (f"def {name}(tokens: list[str]):\n"
                    f"    words = [{transform} for s in tokens]\n"
                    f"    words = [w for w in words if len(w) >= {minimum}]\n")
            if variant & 8:
                policies.append("remove duplicates keeping the first occurrence")
                code += "    words = list(dict.fromkeys(words))\n"
            code += indent(body, "    ") + "\n"
            description = f"Test {name}. Apply only these preprocessing rules in order, preserving token order. First " + ", then ".join(policies) + ". " + goal
            edits = [fault, other, (f">= {minimum}", f"> {minimum}", "Excludes shortest allowed tokens")]
            yield name, variant, description, code, edits, snapshots(name, code, edits, variant)
