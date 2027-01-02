"""Regression checks for a model change: rerun your best prompts on the new model.

    pgauge regress --suite examples/suite.yaml --provider openai --model new-model --top 3

Steps:
  1. For every prompt text ever run on this suite, find its best stored run
     (highest mean correctness over per-case means).
  2. Take the top N prompts by that score.
  3. Run each one again with the new provider/model (same cases, same repeats).
  4. Paired comparison: best old run (A) vs new run (B), axis by axis.
  5. A regression is an axis with a 'good' direction where the new model is
     worse (verdict 'A better') AND the p-value survives a Holm correction over
     every (prompt, directional axis) pair tested. Measured on the mock with
     15 cases and the top 2 prompts, 40 simulated reruns on an UNCHANGED model:
     6/40 flagged a false regression without the correction, 1/40 with it.
     The price is power: a much weaker model (70% -> 45% base accuracy) was
     caught in only 15/40 reruns with 15 cases. Use more cases (pgauge plan).
     `--fail-on-regression` exits with code 1 so CI can block the switch.

Caveat printed with the result: picking the best of several old runs favors
the old side a little (winner's curse), so a small drop can be partly luck.
The paired interval still tells you whether the drop is bigger than noise.
"""

from __future__ import annotations

import sqlite3
import statistics
from dataclasses import dataclass, field

from . import runner
from .scoring import AXES
from .stats import holm_adjust, per_case_means
from .suite import Prompt, Suite


@dataclass
class BestPrompt:
    prompt: Prompt
    run_id: int
    model: str
    score: float


@dataclass
class RegressionCheck:
    best: BestPrompt
    new_run: int
    comparisons: list[runner.AxisComparison]
    holm_p: dict[str, float] = field(default_factory=dict)  # axis -> Holm-adjusted p

    @property
    def regressions(self) -> list[runner.AxisComparison]:
        return [c for c in self.comparisons
                if c.verdict == "A better" and self.holm_p.get(c.axis, 1.0) < 0.05]


def best_prompts(conn: sqlite3.Connection, suite_name: str, top: int = 3, axis: str = "correctness",
                 exclude_labels: tuple[str, ...] = ("regress",)) -> list[BestPrompt]:
    rows = conn.execute(
        "SELECT r.id, r.label, p.name, p.text, m.provider || '/' || m.name AS model FROM runs r"
        " JOIN prompts p ON p.id = r.prompt_id JOIN models m ON m.id = r.model_id WHERE r.suite = ?",
        (suite_name,),
    ).fetchall()
    best: dict[str, BestPrompt] = {}  # keyed by text sha: the same text under two names is one prompt
    for r in rows:
        if r["label"] in exclude_labels:
            continue
        vals = list(per_case_means(runner.load_scores(conn, r["id"]).get(axis, {})).values())
        if not vals:
            continue
        score = statistics.fmean(vals)
        p = Prompt(r["name"], r["text"])
        key = p.sha
        if key not in best or score > best[key].score:
            best[key] = BestPrompt(p, r["id"], r["model"], score)
    return sorted(best.values(), key=lambda b: (-b.score, b.run_id))[:top]


def rerun_best(conn: sqlite3.Connection, suite: Suite, provider, top: int = 3, repeats: int = 3,
               judge=None) -> list[RegressionCheck]:
    checks = []
    for b in best_prompts(conn, suite.name, top):
        new = runner.run_prompt(conn, suite, b.prompt, provider, repeats, "regress", judge)
        checks.append(RegressionCheck(b, new, runner.compare_runs(conn, b.run_id, new)))
    family = [(ch, c) for ch in checks for c in ch.comparisons
              if AXES[c.axis].direction != 0 and c.result.p_value is not None]
    p_values = [c.result.p_value for _, c in family]
    for (ch, c), p in zip(family, holm_adjust([p for p in p_values if p is not None])):
        ch.holm_p[c.axis] = p
    return checks
