"""Rust library synthesis, independent Python expectations and batched native tests."""

import functools
import itertools
import json
import subprocess
import tempfile
from pathlib import Path

if __package__:
    from .tier_b import common, row, sample
else:
    from tier_b import common, row, sample

SYSTEM = (
    "You are an expert Rust programmer. Complete the given Rust function accurately and idiomatically. "
    "Return ONLY the complete Rust function (including any needed `use` statements) inside a single ```rust code block, without `fn main()` or explanations."
)


def patterns(k):
    # Name, specification, Rust result expression and independent Python oracle.
    return [
        (
            "cooldown",
            "count samples above K",
            "s.iter().filter(|&&v| v > K).count()",
            lambda s: sum(v > k for v in s),
        ),
        (
            "lead",
            "length of initial run below K",
            "s.iter().take_while(|&&v| v < K).count()",
            lambda s: next((i for i, v in enumerate(s) if v >= k), len(s)),
        ),
        (
            "tail",
            "length of final run of K",
            "s.iter().rev().take_while(|&&v| v == K).count()",
            lambda s: next((i for i, v in enumerate(s[::-1]) if v != k), len(s)),
        ),
        (
            "breakpoint",
            "first index divisible in value by K or length",
            "s.iter().position(|v| v % K == 0).unwrap_or(s.len())",
            lambda s: next((i for i, v in enumerate(s) if v % k == 0), len(s)),
        ),
        (
            "recovery",
            "last index below K or length",
            "s.iter().rposition(|&v| v < K).unwrap_or(s.len())",
            lambda s: max((i for i, v in enumerate(s) if v < k), default=len(s)),
        ),
        (
            "buckets",
            "number of groups of up to K consecutive items packed left",
            "s.chunks(K).count()",
            lambda s: (len(s) + k - 1) // k,
        ),
        (
            "spills",
            "leftovers after packing groups of K",
            "s.chunks_exact(K).remainder().len()",
            lambda s: len(s) % k,
        ),
        (
            "frames",
            "number of overlapping windows of length K",
            "s.windows(K).count()",
            lambda s: max(0, len(s) - k + 1),
        ),
        (
            "flips",
            "count adjacent pairs crossing from below K to at least K",
            "s.windows(2).filter(|p| p[0]<K && p[1]>=K).count()",
            lambda s: sum(a < k <= b for a, b in zip(s, s[1:])),
        ),
        (
            "jump",
            "count adjacent absolute changes exceeding K",
            "s.windows(2).filter(|p| p[0].abs_diff(p[1])>K).count()",
            lambda s: sum(abs(a - b) > k for a, b in zip(s, s[1:])),
        ),
        (
            "crests",
            "count strict interior local peaks above K",
            "s.windows(3).filter(|p| p[1]>K && p[1]>p[0].max(p[2])).count()",
            lambda s: sum(b > max(k, a, c) for a, b, c in zip(s, s[1:], s[2:])),
        ),
        (
            "segments",
            "count nonempty spans separated by K",
            "s.split(|&v| v==K).filter(|p| !p.is_empty()).count()",
            lambda s: sum(
                v != k and (i == 0 or s[i - 1] == k) for i, v in enumerate(s)
            ),
        ),
        (
            "wide",
            "longest segment between K delimiters including ends",
            "s.split(|&v| v==K).map(|p| p.len()).max().unwrap_or(0)",
            lambda s: max(
                map(len, "".join(" " if v == k else "." for v in s).split(" "))
            ),
        ),
        (
            "classes",
            "distinct residues modulo K",
            "s.iter().map(|v| v%K).collect::<std::collections::BTreeSet<_>>().len()",
            lambda s: len(set(v % k for v in s)),
        ),
        (
            "stride",
            "maximum among indices divisible by K, default zero",
            "s.iter().step_by(K).copied().max().unwrap_or_default()",
            lambda s: max(s[::k], default=0),
        ),
        (
            "mirror",
            "count mirrored pairs differing by K, each pair once",
            "s.iter().zip(s.iter().rev()).take(s.len()/2).filter(|(a,b)| a.abs_diff(**b)==K).count()",
            lambda s: sum(abs(a - b) == k for a, b in zip(s, s[::-1])) // 2,
        ),
        (
            "checksum",
            "bitwise XOR seeded with K",
            "s.iter().fold(K, |a,v| a ^ v)",
            lambda s: functools.reduce(int.__xor__, s, k),
        ),
        (
            "flooring",
            "smallest sample at least K or K if none",
            "s.iter().copied().filter(|&v| v>=K).min().unwrap_or(K)",
            lambda s: min([v for v in s if v >= k] or [k]),
        ),
        (
            "median_slot",
            "Kth smallest including duplicates, default zero",
            "let mut v=s.to_vec(); v.sort_unstable(); v.get(K-1).copied().unwrap_or(0)",
            lambda s: sorted(s)[k - 1] if len(s) >= k else 0,
        ),
        (
            "chain",
            "count runs after capping samples at K",
            "let mut v: Vec<_>=s.iter().map(|&x| x.min(K)).collect(); v.dedup(); v.len()",
            lambda s: len(list(itertools.groupby(min(v, k) for v in s))),
        ),
        (
            "alarms",
            "count completed cycles starting at >= K and ending at zero, ignoring nested starts",
            "enum Phase { Idle, High } let mut p=Phase::Idle; let mut n=0; for &v in s { p=match (p,v) { (Phase::High,0)=>{n+=1; Phase::Idle}, (_,K..)=>Phase::High, (old,_)=>old }; } n",
            lambda s: sum(max(g, default=0) >= k for g in chunks(s)),
        ),
        (
            "ledger",
            "count K samples at even indices via a local counter struct",
            "#[derive(Default)] struct Hits { even: usize } let mut h=Hits::default(); for (i,&v) in s.iter().enumerate() { if i%2==0 && v==K {h.even+=1;} } h.even",
            lambda s: s[::2].count(k),
        ),
        (
            "prefix_max",
            "largest of first K values using a generic helper, default zero",
            "fn best<T: Ord+Copy+Default>(v:&[T])->T {v.iter().max().copied().unwrap_or_default()} best(&s[..K.min(s.len())])",
            lambda s: max(s[:k], default=0),
        ),
        (
            "bitmask",
            "number with all bits of K set",
            "s.iter().filter(|&&v| v & K == K).count()",
            lambda s: sum(v & k == k for v in s),
        ),
        (
            "blocks",
            "count full K-blocks in nondecreasing order",
            "s.chunks_exact(K).filter(|g| g.is_sorted()).count()",
            lambda s: sum(
                sorted(s[i : i + k]) == s[i : i + k]
                for i in range(0, len(s) - k + 1, k)
            ),
        ),
        (
            "lag",
            "count equal values K positions apart",
            "s.iter().zip(s.iter().skip(K)).filter(|(a,b)| a==b).count()",
            lambda s: sum(a == b for a, b in zip(s, s[k:])),
        ),
        (
            "words",
            "count whitespace-separated words with K Unicode scalar values",
            "s.split_whitespace().filter(|w| w.chars().count()==K).count()",
            lambda s: sum(len(w) == k for w in s.split()),
        ),
        (
            "fields",
            "count comma fields of at least K bytes after trimming",
            "s.split(',').filter(|w| w.trim().len()>=K).count()",
            lambda s: sum(len(w.strip().encode()) >= k for w in s.split(",")),
        ),
        (
            "digits",
            "sum first K ASCII decimal digits ignoring other characters",
            "s.bytes().filter(u8::is_ascii_digit).take(K).map(|b| (b-b'0') as usize).sum()",
            lambda s: sum([int(v) for v in s if v in "0123456789"][:k]),
        ),
        (
            "parse",
            "count whitespace tokens parsing as usize above K",
            "s.split_whitespace().filter_map(|w| w.parse::<usize>().ok()).filter(|&v| v>K).count()",
            lambda s: sum(int(w) > k for w in s.split() if w.isdecimal()),
        ),
        (
            "lines",
            "byte length of line K (one-based) or zero",
            "s.lines().nth(K-1).map_or(0,str::len)",
            lambda s: (
                len(s.splitlines()[k - 1].encode()) if len(s.splitlines()) >= k else 0
            ),
        ),
        (
            "suffix_bytes",
            "byte length of last K Unicode scalar values",
            "s.chars().rev().take(K).map(char::len_utf8).sum()",
            lambda s: len(s[-k:].encode()),
        ),
        (
            "offset",
            "byte offset of scalar at index K or byte length",
            "s.char_indices().nth(K).map_or(s.len(),|(i,_)| i)",
            lambda s: len(s[:k].encode()),
        ),
        (
            "tokens",
            "number of distinct nonempty colon fields longer than K bytes",
            "s.split(':').filter(|w| w.len()>K).collect::<std::collections::HashSet<_>>().len()",
            lambda s: len(set(w for w in s.split(":") if len(w.encode()) > k)),
        ),
        (
            "weight",
            "count uppercase ASCII bytes among first K bytes",
            "s.bytes().take(K).filter(u8::is_ascii_uppercase).count()",
            lambda s: sum(65 <= v <= 90 for v in s.encode()[:k]),
        ),
        (
            "spaces",
            "count spaces after skipping K Unicode scalars",
            "s.chars().skip(K).filter(|&c| c==' ').count()",
            lambda s: s[k:].count(" "),
        ),
        (
            "rows",
            "count lines beginning with K or more hashes",
            's.lines().filter(|l| l.starts_with(&"#".repeat(K))).count()',
            lambda s: sum(w.startswith("#" * k) for w in s.splitlines()),
        ),
        (
            "slashes",
            "return number of slash-separated pieces capped at K, including empty pieces",
            "s.splitn(K,'/').count()",
            lambda s: min(k, len(s.split("/"))),
        ),
        (
            "ascii",
            "count ASCII letters after the first K bytes",
            "s.bytes().skip(K).filter(u8::is_ascii_alphabetic).count()",
            lambda s: sum(chr(v).isalpha() and v < 128 for v in s.encode()[k:]),
        ),
        (
            "width",
            "maximum byte width among first K lines or zero",
            "s.lines().take(K).map(str::len).max().unwrap_or_default()",
            lambda s: max([len(w.encode()) for w in s.splitlines()[:k]] or [0]),
        ),
    ]


def chunks(s):
    part = []
    for x in s:
        if x == 0:
            yield part
            part = []
        else:
            part.append(x)


def generate(i, k):
    name, spec, expr, oracle = patterns(k)[i]
    text = i >= 26
    trim = k % 2 == 0 and not text
    if trim:
        spec += ". First discard the leading sample if present"
        expr = "let s = s.get(1..).unwrap_or_default(); " + expr
    fn = f"{name}_{k}"
    sig = f"pub fn {fn}(s: &{'str' if text else '[usize]'}) -> usize {{"
    prompt = [
        dict(role="system", content=SYSTEM),
        dict(
            role="user",
            content=f"Complete this Rust function:\n```rust\n/// Return the following metric: {spec.replace('K', str(k))}.\n{sig}\n```",
        ),
    ]
    code = sig + "\n    " + expr.replace("K", str(k) + "usize") + "\n}"
    cases = (
        [
            "",
            "Å X,88: /a",
            "a" * k + " " + str(k + 1),
            "#" * k + "x\n" * 22,
            "A/ B: Å, Z9 " * k,
        ]
        if text
        else [[], [0], [k], [k, 0, k, 1, k + 1, 0, k - 1], list(range(40)), [k, 1] * k]
    )
    checks = []
    for case in cases:
        expected = oracle(case[1:] if trim else case)
        assert type(expected) == int and expected >= 0
        arg = ("" if text else "&") + json.dumps(case, ensure_ascii=False)
        checks.append(f"assert_eq!({fn}({arg}),{expected});")
    return row(
        "synthesis", name, k, prompt, f"```rust\n{code}\n```"
    ), code + f"\n#[test] fn check_{fn}() {{" + "".join(checks) + "}"


def native(program):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "lib.rs").write_text(program)
        (root / "Cargo.toml").write_text(
            '[package]\nname="polish"\nversion="0.1.0"\nedition="2021"\n[lib]\npath="lib.rs"\n'
        )
        for cmd in [
            ["rustc", "--edition=2021", "--test", "lib.rs", "-o", "checks"],
            ["./checks", "--quiet"],
            ["cargo", "test", "--offline", "--quiet"],
        ]:
            subprocess.run(cmd, cwd=root, check=True)


def build(strict=False):
    splits = []
    tests = []
    for start, width, n, old in zip(
        (0, 36), (36, 4), (540, 58), common.replay("rust_v3_r2")
    ):
        rows = sample(
            (
                r
                for r in old
                if "synthesis" not in r["category"]
                and "mined_" not in r["task_id"]
                and len(r["messages"][-1]["content"]) < 950
            ),
            660 if start == 0 else 70,
            lambda r: r["kind"] == "single_turn",
        )
        for j in range(n):
            item, test = generate(start + j % width, 2 + j // width)
            rows.append(item)
            tests.append(test)
        splits.append(rows)
    # Format all functions in one process, preserving each test's pairing.
    if common.shutil.which("rustfmt"):
        code = [t.split("\n#[test]")[0] for t in tests]
        formatted = subprocess.run(
            ["rustfmt", "--edition", "2021"],
            input="\n".join(code),
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        functions = common.re.split(r"(?m)(?=^pub fn )", formatted)[1:]
        items = [r for split in splits for r in split if r["source"] == "synthesis"]
        for n, (item, fn) in enumerate(zip(items, functions, strict=True)):
            item["messages"][-1]["content"] = f"```rust\n{fn.strip()}\n```"
            tests[n] = tests[n].replace(code[n], fn.strip())
    if strict:
        native("\n".join(tests))
    return splits


if __name__ == "__main__":
    common.main("rust", build, ("rustc", "cargo"))
