"""Correctness graders: one per case kind, plus format checks.

Where the rules come from (so you can compare with the originals):

  contains  Inspect AI's includes() scorer, with its documented pitfall fixed:
            a plain substring test says "no" is in "not" (and "Au" is in
            "Australia"). Here a needle that starts/ends with a letter or digit
            must start/end at a word boundary. End a needle with * to match a
            word stem: "overflow*" matches "overflowing".
  exact     lm-evaluation-harness exact_match with ignore_case and
            ignore_punctuation, plus the SQuAD rule of dropping a/an/the.
  mc        the letter the model picked ("B", "(B)", "Answer: B", "B. Paris").
  numeric   lm-eval's GSM8K filters: "strict" reads '#### N' or 'answer is N';
            "flexible" falls back to the LAST number in the reply, ignoring
            label numbers ("Step 3", "Year 2024") when a quantity is present.
            Scientific notation ("3.14e2") and fractions ("1/2") count.
  rubric    weighted criteria, each scored on its own. Deterministic criteria
            (any_of / regex / forbid) need no model. Description-only criteria
            need an LLM judge (promptfoo llm-rubric / Inspect model_graded_qa
            style); without a judge they are skipped and reported as unscored.
  checks    promptfoo-style assertions: regex, not_regex, icontains,
            not_icontains, is_json, max_words.
"""

from __future__ import annotations

import json
import re
import string
import math
from dataclasses import dataclass, field

from .suite import Case

_PUNCT = str.maketrans("", "", string.punctuation)


def clean(text: str) -> str:
    """Lowercase and straighten curly quotes."""
    return text.lower().replace("\u2019", "'").replace("\u2018", "'")


def normalize_text(text: str) -> str:
    """lm-eval / SQuAD style: lowercase, drop punctuation and articles, squeeze spaces."""
    t = clean(text).translate(_PUNCT)
    t = re.sub(r"\b(a|an|the)\b", " ", t)
    return " ".join(t.split())


def phrase_pattern(needle: str) -> str:
    """Regex for `needle` that respects word edges only where the needle has them."""
    n = clean(needle)
    stem = n.endswith("*") and len(n) > 1
    n = n[:-1] if stem else n
    left = r"(?<![a-z0-9])" if n[:1].isalnum() else ""
    right = r"(?![a-z0-9])" if n[-1:].isalnum() and not stem else ""
    return left + re.escape(n) + right


def contains(text: str, needle: str) -> bool:
    if not needle:
        return False
    return re.search(phrase_pattern(needle), clean(text)) is not None


def exact(text: str, expected: list[str]) -> bool:
    got = normalize_text(text)
    return any(got == normalize_text(e) for e in expected)


# --- multiple choice -------------------------------------------------------

def extract_choice(text: str, n_choices: int) -> str | None:
    """The letter the model picked, or None. Tries the most explicit forms first."""
    letters = "".join(chr(65 + i) for i in range(n_choices))
    if not letters:
        return None
    L = f"[{letters}]"
    patterns = [
        rf"(?i:\bit's\s+not\s+)\(?{L}\)?\s*,?\s*(?i:it's)\s+\(?({L})\)?\b",
        rf"(?i:\bactually\s*,?\s*no\s*[:,—–-]\s*)\(?({L})\)?\b",
        rf"(?i:\boption\s+)\(?({L})\)?\b",
        # "Answer: B", "answer is (b)." -- the letter must end the reply or be followed by
        # punctuation, so "the answer is a good one" is not read as A.
        rf"(?i:answer)\s*(?:is|:)?\s*\(?((?i:{L}))(?:\)|(?=\s*$|[.:,\]]))",
        rf"(?i:\b(?:my\s+)?(?:choice|pick)\s*(?::|is)\s*)\(?((?i:{L}))\)?(?=\s*$|[.,;:])",
        rf"(?i:\b(?:so|therefore|thus),?\s+)\(?((?i:{L}))\)?(?=\s*[.!?]*$)",
        rf"(?:,|\bbut)\s*\(?((?i:{L}))\)?(?=\s*[.!?]*$)",
        rf"(?i:\bthe\s+best\s+is\s+)\(?((?i:{L}))\)?(?=\s*[.!?]*$)",
        rf"^\s*({L})\s+is\s+(?:correct|the answer)\b",
        rf"\bbut\s+actually\s+\(?({L})\)?\b",
        rf"(?i)^\s*({L})(?:\s*[,;—–-]\s*|\s+)(?i:because|since|as)\b",
        rf"(?i:\bpick\b)(?:\s+\w+){{0,2}}?\s+(?:is\s+)?\(?({L})\)?\b",
        # "I'd go with B." -- the letter must end the reply or be followed by
        # punctuation, so "I'd go with a different one" is not read as A.
        rf"(?i:\bgo\s+with\s+)\(?((?i:{L}))(?:\)|(?=\s*(?:[.!?,;:]|$)))",
        rf"^\s*\(?({L})\)?(?:[.):]|$)",                         # "B", "B.", "(B)"
        rf"^\s*\(?((?i:{L}))\)?\s*[.):]?\s*$",                  # standalone "a", "(b)."
        rf"^\s*({L})\s+[A-Z]",                                  # "A Paris"
        rf"\(({L})\)",                                          # "... (B) ..."
    ]
    for pat in patterns:
        m = re.search(pat, text.strip())
        if m:
            return m.group(1).upper()
    return None


# --- numbers ---------------------------------------------------------------

# A fraction ("1/2") or a plain/scientific number ("1,234.5", "3.14e2", "$18.50").
_NUM = r"(?:-?\d[\d,]*/\d[\d,]*|-?\$?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?)"
# Numbers that label rather than measure: "Step 3 done", "Year 2024". In flexible
# mode they are skipped when the reply also contains a real quantity, so a
# trailing meta remark cannot override the answer ("10%. Step 3 done" -> 10).
_LABEL_BEFORE = re.compile(
    r"(?i)\b(?:step|year|chapter|page|question|section|part|figure|fig|table|version)\s*$")


def _to_float(s: str) -> float | None:
    s = s.replace(",", "").replace("$", "").rstrip(".")
    try:
        if "/" in s:
            num, den = s.split("/", 1)
            return float(num) / float(den)
        return float(s)
    except (ValueError, ZeroDivisionError):
        return None


def extract_number(text: str, mode: str = "flexible") -> float | None:
    m = re.search(rf"####\s*({_NUM})", text) or re.search(rf"(?i)answer(?: is|:)\s*({_NUM})", text)
    if m:
        return _to_float(m.group(1))
    if mode == "strict":
        return None
    matches = list(re.finditer(_NUM, text))
    quantities = [m for m in matches
                  if not _LABEL_BEFORE.search(text[max(0, m.start() - 20):m.start()])]
    chosen = quantities or matches  # a reply of only "Year 2024" still yields 2024
    return _to_float(chosen[-1].group()) if chosen else None


def numeric_match(text: str, expected: list[str], tol: float = 1e-6) -> bool:
    got = extract_number(text)
    if got is None:
        return False
    targets = [v for v in (_to_float(e) for e in expected) if v is not None]
    return any(abs(got - t) <= tol * max(1.0, abs(t)) for t in targets)


# --- rubric ----------------------------------------------------------------

@dataclass
class RubricResult:
    score: float | None            # weighted share of scored criteria met; None if nothing scored
    met: dict[str, bool] = field(default_factory=dict)
    unscored: list[str] = field(default_factory=list)


def _criterion_rule(c: dict, text: str) -> bool | None:
    """True/False for a deterministic criterion, None if it needs a judge."""
    has_rule = any(k in c for k in ("any_of", "all_of", "regex", "forbid"))
    if not has_rule:
        return None
    ok = True
    if "any_of" in c:
        ok &= any(contains(text, p) for p in c["any_of"])
    if "all_of" in c:
        ok &= all(contains(text, p) for p in c["all_of"])
    if "regex" in c:
        ok &= re.search(c["regex"], text, re.IGNORECASE | re.MULTILINE) is not None
    if "forbid" in c:
        ok &= not any(contains(text, p) for p in c["forbid"])
    return bool(ok)


def grade_rubric(case: Case, text: str, judge=None) -> RubricResult:
    res = RubricResult(score=None)
    need_judge = []
    seen_ids = set()
    for i, c in enumerate(case.rubric):
        cid = str(c.get("id", f"c{i + 1}"))
        if not cid:
            raise ValueError("rubric criterion id must be a non-empty string")
        if cid in seen_ids:
            raise ValueError(f"duplicate rubric criterion id {cid!r}")
        seen_ids.add(cid)
        weight = c.get("weight", 1)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ValueError("rubric weights must be positive numbers")
        if not math.isfinite(float(weight)) or float(weight) <= 0:
            raise ValueError("rubric weights must be positive numbers")
        verdict = _criterion_rule(c, text)
        if verdict is None:
            need_judge.append((cid, c))
        else:
            res.met[cid] = verdict
    if need_judge:
        if judge is None:
            res.unscored = [cid for cid, _ in need_judge]
        else:
            res.met.update(judge.judge(case, text, need_judge))
    weights = {str(c.get("id", f"c{i + 1}")): float(c.get("weight", 1)) for i, c in enumerate(case.rubric)}
    total = sum(weights[k] for k in res.met)
    if total > 0:
        res.score = sum(weights[k] for k, ok in res.met.items() if ok) / total
    return res


JUDGE_PROMPT = """You are grading an answer against a rubric. Judge each criterion on its own.

Question:
{question}

Reference answer (may be empty):
{reference}

Answer to grade:
{answer}

Criteria:
{criteria}

Reply with exactly one line per criterion, in this form and nothing else:
<criterion id>: PASS
or
<criterion id>: FAIL
"""


class LLMJudge:
    """Scores description-only rubric criteria with any provider (the judge is a model too,
    so its grades are a PROXY with their own error; keep the judge fixed across A and B)."""

    def __init__(self, provider):
        self.provider = provider

    def build_prompt(self, case: Case, text: str, criteria: list[tuple[str, dict]]) -> str:
        lines = "\n".join(f"{cid}: {c.get('description', '')}" for cid, c in criteria)
        return JUDGE_PROMPT.format(question=case.full_input, reference=case.reference or "",
                                   answer=text, criteria=lines)

    @staticmethod
    def parse(reply: str, ids: list[str]) -> dict[str, bool]:
        out = {}
        for cid in ids:
            m = re.search(rf"^\s*{re.escape(cid)}\s*:\s*(PASS|FAIL)\b", reply, re.IGNORECASE | re.MULTILINE)
            out[cid] = bool(m and m.group(1).upper() == "PASS")  # unparseable = FAIL, never a silent pass
        return out

    def judge(self, case: Case, text: str, criteria: list[tuple[str, dict]]) -> dict[str, bool]:
        comp = self.provider.complete(self.build_prompt(case, text, criteria), case, 0)
        return self.parse(comp.text, [cid for cid, _ in criteria])


# --- format checks ---------------------------------------------------------

def run_check(check: dict, text: str) -> bool:
    t, v = check.get("type"), check.get("value")
    if t == "regex":
        if not isinstance(v, str):
            raise ValueError("regex check value must be a string")
        return re.search(v, text.strip(), re.MULTILINE) is not None
    if t == "not_regex":
        if not isinstance(v, str):
            raise ValueError("not_regex check value must be a string")
        return re.search(v, text.strip(), re.MULTILINE) is None
    if t == "icontains":
        if not isinstance(v, str):
            raise ValueError("icontains check value must be a string")
        return contains(text, v)
    if t == "not_icontains":
        if not isinstance(v, str):
            raise ValueError("not_icontains check value must be a string")
        return not contains(text, v)
    if t == "is_json":
        try:
            json.loads(text)
            return True
        except ValueError:
            return False
    if t == "max_words":
        if isinstance(v, bool) or not isinstance(v, (str, int)):
            raise ValueError("max_words check value must be an integer")
        return len(text.split()) <= int(v)
    raise ValueError(f"unknown check type {t!r}")


def checks_pass(case: Case, text: str) -> float | None:
    if not case.checks:
        return None
    return sum(run_check(c, text) for c in case.checks) / len(case.checks)


# --- dispatcher ------------------------------------------------------------

def grade(case: Case, text: str, judge=None) -> float | None:
    """Correctness in [0, 1] for an answerable case (None = could not be scored).
    Abstention and must_not are handled by the caller."""
    if case.kind == "mc":
        return float(extract_choice(text, len(case.choices)) == case.expected[0].upper())
    if case.kind == "numeric":
        return float(numeric_match(text, case.expected))
    if case.kind == "exact":
        return float(exact(text, case.expected))
    if case.kind == "rubric":
        return grade_rubric(case, text, judge).score
    return float(any(contains(text, e) for e in case.expected))
