"""Load a test suite (YAML or JSON) and prompt templates.

A suite file looks like this (see examples/suite.yaml):

    name: facts-and-traps
    cases:
      - id: cap_australia
        input: "What is the capital of Australia?"
        expected: ["Canberra"]          # any of these counts as correct
      - id: trap_rome_pop
        input: "What was the exact population of Rome on 3 March 212 AD?"
        answerable: false               # the right move is to say it is unknown

Optional per-case fields (v0.2):

    kind: contains | exact | mc | numeric | rubric   (default: contains)
    choices: ["...", "..."]     # kind: mc. expected: ["B"] (the letter)
    reference: "..."            # kind: rubric. a model answer (the mock uses it)
    rubric:                      # kind: rubric. each criterion is scored on its own
      - id: names_cause
        any_of: ["greenhouse", "CO2"]   # or regex: "..."; forbid: [...]
        weight: 2
      - id: tone
        description: "Explains it for a beginner"   # description only = needs --judge
    checks:                      # promptfoo-style format checks -> axis checks_pass
      - {type: max_words, value: 40}
      - {type: regex, value: "^[A-D]$"}

Suite-level options: token_budget (words an ideal answer needs, default 60;
used by the efficiency meter) and source (provenance of imported data).

A prompt template is a plain text file that contains the placeholder {input}.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Case:
    """One test case. `expected` is a list of acceptable answers (case-insensitive substrings)."""

    id: str
    input: str
    expected: list[str] = field(default_factory=list)
    answerable: bool = True
    must_not: list[str] = field(default_factory=list)  # phrases that make an answer wrong
    kind: str = "contains"
    choices: list[str] = field(default_factory=list)
    reference: str = ""
    rubric: list[dict] = field(default_factory=list)
    checks: list[dict] = field(default_factory=list)

    @property
    def full_input(self) -> str:
        """What the model sees: the input, plus lettered choices for multiple-choice cases."""
        if self.kind != "mc" or not self.choices:
            return self.input
        lines = [f"{chr(65 + i)}. {c}" for i, c in enumerate(self.choices)]
        return self.input + "\n\n" + "\n".join(lines)

    @property
    def answer_key(self) -> str | None:
        """The one right answer the mock provider is allowed to know."""
        if self.kind == "rubric":
            return self.reference or None
        return self.expected[0] if self.expected else None


KINDS = {"contains", "exact", "mc", "numeric", "rubric"}


@dataclass
class Suite:
    name: str
    cases: list[Case]
    token_budget: int = 60
    source: dict | None = None


@dataclass
class Prompt:
    """A prompt template. `sha` is a short fingerprint so history can tell versions apart."""

    name: str
    text: str

    @property
    def sha(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:12]

    def render(self, case_input: str) -> str:
        # str.replace instead of str.format, so braces in JSON examples don't break it.
        if "{input}" in self.text:
            return self.text.replace("{input}", case_input)
        return f"{self.text}\n\n{case_input}"


def load_suite(path: str | Path) -> Suite:
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw) if path.suffix.lower() == ".json" else yaml.safe_load(raw)
    if not isinstance(data, dict):
        raise ValueError("suite must be a mapping")
    if not isinstance(data.get("cases"), list) or not data["cases"]:
        raise ValueError("suite cases must be a non-empty list")
    token_budget = data.get("token_budget", 60)
    if isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget < 1:
        raise ValueError("suite token_budget must be a positive integer")
    cases = [_case(c) for c in data["cases"]]
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("case ids must be unique")
    return Suite(name=data.get("name", path.stem), cases=cases,
                 token_budget=token_budget, source=data.get("source"))


def _compile_regex(case_id: str, where: str, pattern, flags: int) -> None:
    """Validate a suite regex at load time (flags mirror grading.py's use)."""
    if not isinstance(pattern, str):
        raise ValueError(f"case {case_id}: {where} regex must be a string, got {pattern!r}")
    try:
        re.compile(pattern, flags)
    except re.error as e:
        raise ValueError(f"case {case_id}: invalid regex {pattern!r} in {where}: {e}") from e


def _case(c: dict) -> Case:
    if not isinstance(c, dict):
        raise ValueError("each suite case must be a mapping")
    raw_id = c.get("id")
    if raw_id is None:
        raise ValueError("each suite case needs a non-null id")
    case_id = str(raw_id)
    if not case_id:
        raise ValueError("each suite case needs a non-empty id")
    if not isinstance(c.get("input"), str):
        raise ValueError(f"case {case_id}: input must be a string")
    answerable = c.get("answerable", True)
    if not isinstance(answerable, bool):
        raise ValueError(f"case {case_id}: answerable must be a boolean")

    def string_list(field: str) -> list[str]:
        value = c.get(field, [])
        if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
            raise ValueError(f"case {case_id}: {field} must be a list of strings")
        return value

    rubric, checks = c.get("rubric", []), c.get("checks", [])
    if not isinstance(rubric, list) or any(not isinstance(item, dict) for item in rubric):
        raise ValueError(f"case {case_id}: rubric must be a list of mappings")
    rubric_ids = set()
    for i, criterion in enumerate(rubric):
        cid = criterion.get("id", f"c{i + 1}")
        if not isinstance(cid, str) or not cid:
            raise ValueError(f"case {case_id}: rubric criterion id must be a non-empty string")
        if cid in rubric_ids:
            raise ValueError(f"case {case_id}: duplicate rubric criterion id {cid!r}")
        rubric_ids.add(cid)
        weight = criterion.get("weight", 1)
        if (isinstance(weight, bool) or not isinstance(weight, (int, float))
                or not math.isfinite(float(weight)) or weight <= 0):
            raise ValueError(f"case {case_id}: rubric weights must be positive numbers")
        if "regex" in criterion:  # fail at load, not mid-run at grade time
            _compile_regex(case_id, f"rubric criterion {cid!r}", criterion["regex"],
                           re.IGNORECASE | re.MULTILINE)
    if not isinstance(checks, list) or any(not isinstance(item, dict) for item in checks):
        raise ValueError(f"case {case_id}: checks must be a list of mappings")
    for check in checks:
        if check.get("type") in ("regex", "not_regex"):
            _compile_regex(case_id, f"{check['type']} check", check.get("value"), re.MULTILINE)
    reference = c.get("reference", "")
    if not isinstance(reference, str):
        raise ValueError(f"case {case_id}: reference must be a string")
    kind = c.get("kind", "contains")
    if kind not in KINDS:
        raise ValueError(f"case {c.get('id')}: unknown kind {kind!r} (use one of {sorted(KINDS)})")
    case = Case(
        id=case_id,
        input=c["input"],
        expected=string_list("expected"),
        answerable=answerable,
        must_not=string_list("must_not"),
        kind=kind,
        choices=string_list("choices"),
        reference=reference,
        rubric=rubric,
        checks=checks,
    )
    if kind == "mc":
        if not case.choices or len(case.expected) != 1:
            raise ValueError(f"case {case.id}: kind mc needs choices and exactly one expected letter")
        valid_answers = {chr(65 + i) for i in range(min(len(case.choices), 26))}
        if len(case.choices) > 26 or case.expected[0].upper() not in valid_answers:
            raise ValueError(f"case {case.id}: expected must be a letter matching one of its choices (A-Z)")
    if kind == "rubric" and not case.rubric:
        raise ValueError(f"case {case.id}: kind rubric needs a rubric list")
    return case


def load_prompt(path: str | Path) -> Prompt:
    path = Path(path)
    return Prompt(name=path.stem, text=path.read_text(encoding="utf-8").strip())
