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
    cases = [_case(c) for c in data["cases"]]
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("case ids must be unique")
    return Suite(name=data.get("name", path.stem), cases=cases,
                 token_budget=int(data.get("token_budget", 60)), source=data.get("source"))


def _case(c: dict) -> Case:
    kind = c.get("kind", "contains")
    if kind not in KINDS:
        raise ValueError(f"case {c.get('id')}: unknown kind {kind!r} (use one of {sorted(KINDS)})")
    case = Case(
        id=str(c["id"]),
        input=c["input"],
        expected=[str(e) for e in c.get("expected", [])],
        answerable=bool(c.get("answerable", True)),
        must_not=list(c.get("must_not", [])),
        kind=kind,
        choices=[str(x) for x in c.get("choices", [])],
        reference=c.get("reference", ""),
        rubric=list(c.get("rubric", [])),
        checks=list(c.get("checks", [])),
    )
    if kind == "mc" and (not case.choices or not case.expected):
        raise ValueError(f"case {case.id}: kind mc needs choices and expected: [letter]")
    if kind == "rubric" and not case.rubric:
        raise ValueError(f"case {case.id}: kind rubric needs a rubric list")
    return case


def load_prompt(path: str | Path) -> Prompt:
    path = Path(path)
    return Prompt(name=path.stem, text=path.read_text(encoding="utf-8").strip())
