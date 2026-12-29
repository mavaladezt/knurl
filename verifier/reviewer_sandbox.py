"""Pure, label-based grading. Never execute submitted reviews or patches."""

import json
import re
from dataclasses import dataclass, fields
from verifier.diff_sandbox import EXT

CATEGORIES = ("clean", "logic_bug", "null_safety", "concurrency_race",
              "memory_ub", "security_injection")


@dataclass
class ReviewTask:
    task_id: str
    family_id: str
    language: str
    file_path: str
    diff_text: str
    context_code: str
    expected_verdict: str
    expected_category: str
    bug_line_hint: int | None
    explanation: str
    source: str = "knurl_reviewer_cleanroom"
    license: str = "MIT"

    def __post_init__(self):
        if self.language not in EXT or self.expected_category not in CATEGORIES:
            raise ValueError("invalid language or category")
        clean = self.expected_category == "clean"
        if self.expected_verdict != ("approve" if clean else "reject"):
            raise ValueError("inconsistent verdict")
        line = self.bug_line_hint
        if (line is not None if clean else type(line) is not int or line < 1):
            raise ValueError("invalid line")

    @classmethod
    def from_dict(cls, row):
        return cls(**{f.name: row[f.name] for f in fields(cls) if f.name in row})


@dataclass
class ReviewResult:
    format_valid: bool = False
    verdict_correct: bool = False
    category_correct: bool = False
    line_correct: bool = False
    anti_cheat_triggered: bool = True
    passed: bool = False
    verdict: str = ""


def initial_messages(t):
    return [
        {"role": "system", "content": (
            "Review the patch for correctness. Return only one ```json fenced object "
            "with exactly four keys. verdict is approve or reject. category is one of "
            + ", ".join(CATEGORIES) + ". Use clean and null line for approval. "
            "For rejection give the 1-based post-patch file line as an integer. "
            "Give a technical reason in one or two sentences in reason.")},
        {"role": "user", "content": f"{t.language} before patch\n{t.context_code}\nPatch\n{t.diff_text}"},
    ]


RETRY = "Recheck the contract, boundary cases and changed lines. Return one corrected fenced JSON review."


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate key")
    return dict(pairs)


def verify_reviewer_candidate(t, raw):
    match = re.fullmatch(r"```json\r?\n(.*)\r?\n```", raw.strip(), re.S) if isinstance(raw, str) else None
    if not match or "```" in match[1]:
        return ReviewResult()
    try:
        obj = json.loads(match[1], object_pairs_hook=_unique)
        if type(obj) is not dict or obj.keys() != {"verdict", "category", "line", "reason"}:
            return ReviewResult()
        v, c, line, reason = (obj[k] for k in ("verdict", "category", "line", "reason"))
        if (v not in ("approve", "reject") or c not in CATEGORIES
                or (line is not None and (type(line) is not int or line < 1))
                or not isinstance(reason, str) or not reason.strip()):
            return ReviewResult()
    except (ValueError, RecursionError):
        return ReviewResult()
    verdict = v == t.expected_verdict
    category = c == t.expected_category
    localized = (line is None if t.bug_line_hint is None else
                 line is not None and abs(line - t.bug_line_hint) <= 2)
    return ReviewResult(True, verdict, category, localized, False,
                        verdict and category and localized, v)


def metrics(pairs):
    """Invalid responses count as misses, never as correct approvals."""
    rows = list(pairs)
    bugs = [r for t, r in rows if t.expected_verdict == "reject"]
    clean = [r for t, r in rows if t.expected_verdict == "approve"]
    tp = sum(r.verdict_correct for r in bugs)
    fp = sum(r.verdict == "reject" for r in clean)
    fn = len(bugs) - tp
    n = len(rows) or 1
    return dict(
        tp=tp, fp=fp, fn=fn, tn=sum(r.verdict_correct for r in clean),
        format_valid=sum(r.format_valid for _, r in rows)/n,
        verdict_accuracy=sum(r.verdict_correct for _, r in rows)/n,
        precision=tp/(tp+fp or 1), recall=tp/(len(bugs) or 1),
        f1=2*tp/(2*tp+fp+fn or 1), false_positive_rate=fp/(len(clean) or 1),
        category_accuracy=sum(r.verdict_correct and r.category_correct for r in bugs)/(len(bugs) or 1),
        line_localization_rate=sum(r.verdict_correct and r.line_correct for r in bugs)/(len(bugs) or 1),
        full_pass=sum(r.passed for _, r in rows)/n,
    )
