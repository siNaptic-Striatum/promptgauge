"""History-aware enhancer: learn from your own past prompts.

The rule-based enhancer (enhancer.py) knows general advice. This module knows
YOUR results. It reads every prompt you have run on a suite from SQLite and
asks, for each instruction line those prompts used:

    "Runs whose prompt contained this line scored how much better (or worse)
     than runs whose prompt did not?"

That gap is the line's LIFT. Lines with positive lift that your new prompt
leaves out come back as multiple-choice suggestions, tagged by the nuance they
cover (format, audience, edge cases, examples, constraints, uncertainty, ...).

Honest limits, printed with every suggestion:
  * Lift is correlational. Two lines that always appear together share credit.
  * It needs several stored runs with different prompts on the same suite.
  * Confirm any suggestion with `pgauge compare` (or `enhance --test`) before
    trusting it; that is a controlled, paired test.
"""

from __future__ import annotations

import re
import sqlite3
import statistics
from dataclasses import dataclass

from .enhancer import Finding, Option

# keyword -> nuance tag. First match wins. Extend freely.
NUANCE_TAGS = [
    ("uncertainty", r"don't know|not sure|confidence|uncertain"),
    ("role", r"\byou are\b|act as"),
    ("format", r"format|json|one (short )?line|final answer|bullet|last line|respond with"),
    ("verification", r"step by step|check|verify"),
    ("audience", r"audience|beginner|reader"),
    ("edge cases", r"ambiguous|false premise|edge case|trick"),
    ("examples", r"example|e\.g\."),
    ("constraints", r"\bdo not\b|\bnever\b|\bonly\b|at most|no more than"),
]


def tag_line(line: str) -> str:
    low = line.lower()
    for tag, pat in NUANCE_TAGS:
        if re.search(pat, low):
            return tag
    return "other"


def split_lines(text: str) -> list[str]:
    """Instruction lines of a prompt, without the {input} placeholder line."""
    return [ln.strip() for ln in text.splitlines() if ln.strip() and "{input}" not in ln]


@dataclass
class LineStat:
    line: str
    tag: str
    lift: float          # mean axis score with the line minus without it
    runs_with: int
    runs_without: int


def _run_means(conn: sqlite3.Connection, suite: str, axis: str) -> list[tuple[str, float]]:
    """(prompt text, mean axis score) for every stored run on the suite."""
    rows = conn.execute(
        "SELECT r.id, p.text, AVG(s.value) AS m FROM runs r"
        " JOIN prompts p ON p.id = r.prompt_id JOIN responses x ON x.run_id = r.id"
        " JOIN scores s ON s.response_id = x.id"
        " WHERE r.suite = ? AND s.axis = ? GROUP BY r.id",
        (suite, axis),
    ).fetchall()
    return [(row["text"], row["m"]) for row in rows]


def line_lifts(conn: sqlite3.Connection, suite: str, axis: str = "correctness") -> list[LineStat]:
    runs = [(set(split_lines(text)), score) for text, score in _run_means(conn, suite, axis)]
    all_lines = sorted({line for lines, _ in runs for line in lines})
    stats = []
    for line in all_lines:
        with_ = [score for lines, score in runs if line in lines]
        without = [score for lines, score in runs if line not in lines]
        if not with_ or not without:
            continue  # no contrast -> no evidence either way
        stats.append(LineStat(line, tag_line(line), statistics.fmean(with_) - statistics.fmean(without),
                              len(with_), len(without)))
    return sorted(stats, key=lambda s: s.lift, reverse=True)


def suggest_from_history(conn: sqlite3.Connection, suite: str, new_prompt: str,
                         axis: str = "correctness", min_lift: float = 0.02, top: int = 5) -> list[Finding]:
    """Findings for lines that helped before and are missing from `new_prompt`."""
    present = set(split_lines(new_prompt))
    present_tags = {tag_line(ln) for ln in present}
    findings: list[Finding] = []
    for s in line_lifts(conn, suite, axis):
        if s.lift < min_lift or s.line in present:
            continue
        note = "new nuance for this prompt" if s.tag not in present_tags else "this prompt already covers the nuance differently"
        findings.append(Finding(
            id=f"hist{len(findings) + 1}",
            problem=(f"[{s.tag}] Past prompts with this line scored {s.lift:+.3f} {axis} "
                     f"({s.runs_with} runs with, {s.runs_without} without; correlational, {note}):\n    \"{s.line}\""),
            options=[Option("A", "Add this line", s.line), Option("B", "Skip", None)],
        ))
        if len(findings) >= top:
            break
    return findings
