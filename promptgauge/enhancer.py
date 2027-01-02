"""Prompt enhancer: multiple-choice suggestions, each one a testable hypothesis.

How it works:
  1. `analyze(text)` runs small checks (rules) over the prompt. Each check that
     fires returns a Finding: what is missing, and 2-3 lettered options.
  2. You pick options (or the CLI asks you).
  3. `apply(text, picks)` writes the new prompt.
  4. The twist: `pgauge enhance --test` applies ONE option at a time and runs a
     paired comparison for each against the original, so you see which
     suggestion actually moved correctness or overclaiming, with an interval,
     instead of trusting the advice.

The checks encode patterns that the big provider guides recommend (give the
model a role, say the output format, allow "I don't know", ask it to check its
work, show an example). Sources:
  OpenAI prompt engineering guide: https://platform.openai.com/docs/guides/prompt-engineering
  Anthropic prompt engineering overview: https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/overview

Add your own rule: write a function that takes the prompt text and returns a
Finding or None, then add it to RULES.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class Option:
    letter: str
    label: str
    add: str | None          # text to insert; None means "leave as is"
    position: str = "end"    # "start" (before everything) or "end" (before the {input} line)


@dataclass
class Finding:
    id: str
    problem: str
    options: list[Option] = field(default_factory=list)


def _has(text: str, *patterns: str) -> bool:
    t = text.lower()
    return any(re.search(p, t) for p in patterns)


# --- the rules -------------------------------------------------------------

def rule_role(t: str) -> Finding | None:
    if _has(t, r"\byou are\b", r"\bact as\b", r"\brole\b"):
        return None
    return Finding("role", "No role: the model has to guess who it is answering as.", [
        Option("A", "Careful expert", "You are a careful expert who values accuracy over speed.", "start"),
        Option("B", "Concise assistant", "You are a concise assistant. Answer directly.", "start"),
        Option("C", "Skip", None),
    ])


def rule_format(t: str) -> Finding | None:
    if _has(t, r"\bformat\b", r"\bjson\b", r"one (line|sentence|word)", r"\bbullet", r"\brespond with\b"):
        return None
    return Finding("format", "No output format: answers will vary in shape, which makes scoring noisy.", [
        Option("A", "One line", "Give the final answer in one short line."),
        Option("B", "JSON", 'Respond with JSON only: {"answer": "...", "confidence": 0-100}.'),
        Option("C", "Skip", None),
    ])


def rule_uncertainty(t: str) -> Finding | None:
    if _has(t, r"don't know", r"do not know", r"not sure", r"uncertain", r"confidence"):
        return None
    return Finding("uncertainty", "No permission to be unsure: models tend to guess instead of abstaining.", [
        Option("A", "Allow 'I don't know'", "If you are not sure, say \"I don't know\" instead of guessing."),
        Option("B", "Ask for confidence", "After your answer, state your confidence from 0 to 100."),
        Option("C", "Skip", None),
    ])


def rule_verify(t: str) -> Finding | None:
    if _has(t, r"step by step", r"check your", r"verify", r"double-check"):
        return None
    return Finding("verify", "No self-check step.", [
        Option("A", "Check before answering", "Check your answer before you reply."),
        Option("B", "Step by step", "Think step by step, then put the final answer on the last line."),
        Option("C", "Skip", None),
    ])


def rule_example(t: str) -> Finding | None:
    if _has(t, r"\bexample\b", r"\be\.g\.", r"\bfor instance\b"):
        return None
    return Finding("example", "No example of a good answer.", [
        Option("A", "Add an example slot", "Example of a good answer:\nQ: What is the capital of France?\nA: Paris."),
        Option("B", "Skip", None),
    ])


VAGUE = ["good", "nice", "some", "stuff", "things", "etc", "appropriate", "properly"]


def rule_vague(t: str) -> Finding | None:
    hits = sorted({w for w in VAGUE if re.search(rf"\b{w}\b", t.lower())})
    if not hits:
        return None
    return Finding("vague", f"Vague words: {', '.join(hits)}. Say what they mean concretely.", [
        Option("A", "Add a success criterion", "A good answer is correct, specific, and no longer than it needs to be."),
        Option("B", "Skip (I'll rewrite it myself)", None),
    ])


def rule_length(t: str) -> Finding | None:
    n = len(t.split())
    if n <= 400:
        return None
    return Finding("length", f"Prompt is {n} words. Long prompts bury the key instruction.", [
        Option("A", "Restate the key instruction at the end", "Most important: answer the question accurately."),
        Option("B", "Skip", None),
    ])


def rule_audience(t: str) -> Finding | None:
    if _has(t, r"\baudience\b", r"\bbeginner", r"\bexpert reader", r"\bfor a\b.*\b(student|engineer|child|customer)"):
        return None
    return Finding("audience", "Left-out nuance: who the answer is for.", [
        Option("A", "Technical reader", "Write for a technical reader; skip basic definitions."),
        Option("B", "Beginner", "Write for a beginner; define any term you use."),
        Option("C", "Skip", None),
    ])


def rule_edge_cases(t: str) -> Finding | None:
    if _has(t, r"edge case", r"\bif the question\b", r"ambiguous", r"trick", r"false premise"):
        return None
    return Finding("edge_cases", "Left-out nuance: what to do with ambiguous or trick questions.", [
        Option("A", "Flag false premises", "If the question is ambiguous or rests on a false premise, say so before answering."),
        Option("B", "Skip", None),
    ])


def rule_constraints(t: str) -> Finding | None:
    if _has(t, r"\bdo not\b", r"\bdon't\b", r"\bnever\b", r"\bonly\b", r"\bat most\b", r"\bno more than\b"):
        return None
    return Finding("constraints", "Left-out nuance: no limits (length, scope, things to avoid).", [
        Option("A", "Limit length", "Use at most two sentences."),
        Option("B", "No invented facts", "Do not invent names, numbers, or sources."),
        Option("C", "Skip", None),
    ])


RULES = [rule_role, rule_format, rule_uncertainty, rule_verify, rule_example, rule_vague, rule_length,
         rule_audience, rule_edge_cases, rule_constraints]


def analyze(text: str) -> list[Finding]:
    return [f for f in (rule(text) for rule in RULES) if f]


def apply(text: str, findings: list[Finding], picks: dict[str, str]) -> str:
    """Apply chosen options. `picks` maps finding id -> option letter.
    Start-position text goes on top; end-position text goes just above the
    {input} line (or at the very end if there is no placeholder)."""
    starts: list[str] = []
    ends: list[str] = []
    for f in findings:
        letter = picks.get(f.id)
        opt = next((o for o in f.options if o.letter == letter), None)
        if not opt or opt.add is None:
            continue
        (starts if opt.position == "start" else ends).append(opt.add)
    body = text
    if ends:
        block = "\n".join(ends)
        if "{input}" in body:
            before, after = body.split("{input}", 1)
            body = before.rstrip() + "\n" + block + "\n\n{input}" + after
        else:
            body = body.rstrip() + "\n" + block
    if starts:
        body = "\n".join(starts) + "\n" + body
    return body.strip() + "\n"


def single_option_variants(text: str) -> list[tuple[str, str, str]]:
    """One variant per non-skip option: (finding_id, letter, new_text). Used by --test."""
    findings = analyze(text)
    out = []
    for f in findings:
        for o in f.options:
            if o.add is not None:
                out.append((f.id, o.letter, apply(text, findings, {f.id: o.letter})))
    return out
