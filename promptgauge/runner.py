"""Run prompts against a suite, store everything, compare runs, raise regression alerts."""

from __future__ import annotations

import json
import sqlite3
import warnings
from collections import defaultdict
from dataclasses import dataclass

from . import db, versions
from .scoring import AXES, METERS, consistency, score_response
from .stats import (Interval, PairedBinary, PairedResult, holm_adjust, mean_ci_t, paired_binary, paired_compare,
                    per_case_means)
from .suite import Prompt, Suite


def run_prompt(conn: sqlite3.Connection, suite: Suite, prompt: Prompt, provider,
               repeats: int = 3, label: str | None = None, judge=None) -> int:
    """Execute every case `repeats` times with one prompt. Returns the new run id.
    `judge` (grading.LLMJudge) scores description-only rubric criteria; keep it the
    same for every run you intend to compare."""
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    _warn_if_cases_changed(conn, suite)
    versions.record(conn, prompt.name, prompt.text, note="auto-recorded on first run")
    prompt_id = db.get_or_create(conn, "prompts", {"name": prompt.name, "sha": prompt.sha}, {"text": prompt.text})
    model_id = db.get_or_create(conn, "models", {"provider": provider.name, "name": provider.model})
    run_id = conn.execute(
        "INSERT INTO runs (created_at, suite, prompt_id, model_id, repeats, label) VALUES (?, ?, ?, ?, ?, ?)",
        (db.now(), suite.name, prompt_id, model_id, repeats, label),
    ).lastrowid
    if run_id is None:
        raise RuntimeError("SQLite did not return an id for the inserted run")
    conn.commit()  # the run row is durable before the first provider call

    try:
        for case in suite.cases:
            case_id = db.upsert_case(conn, suite.name, case)
            rendered = prompt.render(case.full_input)
            response_ids, texts = [], []
            for r in range(repeats):
                comp = provider.complete(rendered, case, r)
                rid = conn.execute(
                    "INSERT INTO responses (run_id, case_id, repeat_idx, output, latency_ms, prompt_tokens, completion_tokens)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (run_id, case_id, r, comp.text, comp.latency_ms, comp.prompt_tokens, comp.completion_tokens),
                ).lastrowid
                if rid is None:
                    raise RuntimeError("SQLite did not return an id for the inserted response")
                for axis, value in score_response(case, comp.text, comp.latency_ms, comp.completion_tokens,
                                                  suite.token_budget, judge,
                                                  logprobs=getattr(comp, "logprobs", None)).items():
                    _store_score(conn, rid, axis, value)
                response_ids.append(rid)
                texts.append(comp.text)
                # Save progress as we go: a provider failure mid-run must not
                # lose the responses already paid for. There is no run-status
                # column, so a partial run is recognizable by its missing
                # responses (and compare_runs warns about the case mismatch).
                conn.commit()
            # consistency is a property of the case (all repeats together); store the
            # same value on each response so every axis loads the same way.
            c = consistency(case, texts)
            for rid in response_ids:
                _store_score(conn, rid, "consistency", c)
            conn.commit()
    except BaseException:
        conn.rollback()  # drop only the in-flight response; finished work is committed
        raise
    return run_id


def _warn_if_cases_changed(conn: sqlite3.Connection, suite: Suite) -> None:
    """db.upsert_case overwrites the shared case row in place, so a case edited
    between runs leaves no trace for compare_runs to find later. Detect the
    change here, before the run starts and while the old input/spec is still
    stored, and warn once. Spec fields mirror db.upsert_case."""
    changed = []
    for case in suite.cases:
        row = conn.execute("SELECT input, spec_json FROM cases WHERE suite = ? AND case_key = ?",
                           (suite.name, case.id)).fetchone()
        if row is None:
            continue
        try:
            spec = json.loads(row["spec_json"])
        except ValueError:
            spec = None
        current = {"expected": list(case.expected), "answerable": case.answerable,
                   "must_not": list(case.must_not), "kind": case.kind,
                   "choices": list(case.choices), "rubric": case.rubric, "checks": case.checks}
        if row["input"] != case.input or not isinstance(spec, dict) or \
                any(spec.get(k) != v for k, v in current.items()):
            changed.append(case.id)
    if changed:
        shown = ", ".join(changed[:5]) + (f", … (+{len(changed) - 5} more)" if len(changed) > 5 else "")
        warnings.warn(
            f"{len(changed)} case(s) in suite {suite.name!r} changed since they were last run "
            f"({shown}: input or expected/grading spec); earlier runs were scored against the "
            "old version, so comparisons with them may not be like-for-like",
            UserWarning, stacklevel=3)


def _store_score(conn, response_id: int, axis: str, value: float) -> None:
    conn.execute("INSERT INTO scores (response_id, axis, value, provenance) VALUES (?, ?, ?, ?)",
                 (response_id, axis, value, AXES[axis].provenance))


def load_scores(conn: sqlite3.Connection, run_id: int) -> dict[str, dict[str, list[float]]]:
    """{axis: {case_key: [value per repeat]}} for one run."""
    rows = conn.execute(
        "SELECT s.axis, c.case_key, s.value FROM scores s"
        " JOIN responses r ON r.id = s.response_id JOIN cases c ON c.id = r.case_id"
        " WHERE r.run_id = ? ORDER BY c.case_key, r.repeat_idx",
        (run_id,),
    ).fetchall()
    out: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        out[row["axis"]][row["case_key"]].append(row["value"])
    return {a: dict(v) for a, v in out.items()}


@dataclass
class AxisComparison:
    axis: str
    provenance: str
    result: PairedResult
    verdict: str


def verdict_for(axis: str, direction: str) -> str:
    """Translate 'B higher' into 'B better' only when the axis has a good direction."""
    if direction == "can't tell":
        return "can't tell"
    good = AXES[axis].direction
    if good == 0:
        return f"{direction} (neutral axis)"
    b_higher = direction == "B higher"
    return "B better" if (b_higher == (good > 0)) else "A better"


def _check_same_suite(conn: sqlite3.Connection, run_a: int, run_b: int) -> None:
    """Paired comparison is only meaningful within one suite. runs.suite is the
    suite identity the schema stores, so it is what we can check."""
    suites = {}
    for run_id in (run_a, run_b):
        row = conn.execute("SELECT suite FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise ValueError(f"no such run: {run_id}")
        suites[run_id] = row["suite"]
    if suites[run_a] != suites[run_b]:
        raise ValueError(
            f"cannot compare runs from different suites: run {run_a} is from suite "
            f"{suites[run_a]!r}, run {run_b} is from suite {suites[run_b]!r}")


def _warn_if_case_sets_differ(conn: sqlite3.Connection, run_a: int, run_b: int) -> None:
    """Same suite name, but the runs cover different cases: cases were added,
    removed or renamed between runs (or a run stopped partway). Content edits
    to a case that kept its id are warned about in run_prompt, because the
    shared case row is overwritten in place and cannot be diffed afterwards."""
    keys = {}
    for run_id in (run_a, run_b):
        keys[run_id] = {r[0] for r in conn.execute(
            "SELECT DISTINCT c.case_key FROM responses r JOIN cases c ON c.id = r.case_id"
            " WHERE r.run_id = ?", (run_id,))}
    if keys[run_a] != keys[run_b]:
        warnings.warn(
            f"runs {run_a} and {run_b} cover different cases "
            f"(only in run {run_a}: {sorted(keys[run_a] - keys[run_b])}; "
            f"only in run {run_b}: {sorted(keys[run_b] - keys[run_a])}); "
            "the comparison pairs the shared cases only — the suite may have "
            "changed between runs, or a run stopped partway",
            UserWarning, stacklevel=3)


def compare_runs(conn: sqlite3.Connection, run_a: int, run_b: int, store: bool = True,
                 seed: int = 0) -> list[AxisComparison]:
    _check_same_suite(conn, run_a, run_b)
    _warn_if_case_sets_differ(conn, run_a, run_b)
    sa, sb = load_scores(conn, run_a), load_scores(conn, run_b)
    results = []
    for axis in AXES:  # fixed order: observed first, then proxies, then provider
        if axis not in sa or axis not in sb:
            continue
        try:
            res = paired_compare(sa[axis], sb[axis], seed=seed)
        except ValueError:  # e.g. only A ever stated a confidence: nothing to pair
            continue
        v = verdict_for(axis, res.direction)
        results.append(AxisComparison(axis, AXES[axis].provenance, res, v))
    tested = [(i, c.result.p_value) for i, c in enumerate(results) if c.result.p_value is not None]
    adjusted = holm_adjust([p for _, p in tested])
    for (i, _), p_holm in zip(tested, adjusted):
        if p_holm >= 0.05:
            results[i].verdict = "can't tell"
    if store:
        # Replace any rows stored by an earlier comparison of this pair (the
        # schema has no unique constraint to lean on), so repeated calls —
        # e.g. regression_alerts — are idempotent instead of duplicating rows.
        conn.execute("DELETE FROM comparisons WHERE run_a = ? AND run_b = ?", (run_a, run_b))
        for c in results:
            conn.execute(
                "INSERT INTO comparisons (created_at, run_a, run_b, axis, n_cases, mean_a, mean_b, diff, lo, hi,"
                " p_value, verdict) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (db.now(), run_a, run_b, c.axis, c.result.n_cases, c.result.mean_a, c.result.mean_b,
                 c.result.diff, c.result.ci_lo, c.result.ci_hi, c.result.p_value, c.verdict),
            )
    conn.commit()
    return results


def previous_run(conn: sqlite3.Connection, run_id: int) -> int | None:
    """The latest earlier run with the same suite, prompt NAME and model.
    Same name but a new sha means the prompt text was edited: exactly the
    change a regression check should look at. Same sha means model drift."""
    cur = conn.execute(
        "SELECT r.suite, p.name, r.model_id FROM runs r JOIN prompts p ON p.id = r.prompt_id WHERE r.id = ?",
        (run_id,),
    ).fetchone()
    if cur is None:
        raise ValueError(f"no such run: {run_id}")
    row = conn.execute(
        "SELECT r.id FROM runs r JOIN prompts p ON p.id = r.prompt_id"
        " WHERE r.suite = ? AND p.name = ? AND r.model_id = ? AND r.id < ? ORDER BY r.id DESC LIMIT 1",
        (cur["suite"], cur["name"], cur["model_id"], run_id),
    ).fetchone()
    return row["id"] if row else None


def regression_alerts(conn: sqlite3.Connection, run_id: int) -> tuple[int | None, list[AxisComparison]]:
    """Compare a run with its previous run. Alert only on axes with a 'good'
    direction whose interval says the new run is worse (not merely lower)."""
    prev = previous_run(conn, run_id)
    if prev is None:
        return None, []
    comps = compare_runs(conn, prev, run_id, store=True)
    return prev, [c for c in comps if c.verdict == "A better"]  # A = previous, B = new


def list_runs(conn: sqlite3.Connection, suite: str | None = None) -> list[sqlite3.Row]:
    q = ("SELECT r.id, r.created_at, r.suite, p.name AS prompt, p.sha, m.provider, m.name AS model, r.repeats, r.label"
         " FROM runs r JOIN prompts p ON p.id = r.prompt_id JOIN models m ON m.id = r.model_id")
    args: tuple = ()
    if suite:
        q += " WHERE r.suite = ?"
        args = (suite,)
    return conn.execute(q + " ORDER BY r.id", args).fetchall()


def meter_summary(scores: dict[str, dict[str, list[float]]]) -> dict[str, Interval | None]:
    """Mean and 95% t-interval for each of the four meters, over per-case means.
    Each meter stands alone: there is deliberately no combined score."""
    out: dict[str, Interval | None] = {}
    for m in METERS:
        per_case = list(per_case_means(scores.get(m, {})).values())
        out[m] = mean_ci_t(per_case) if per_case else None
    return out


def binary_comparison(conn: sqlite3.Connection, run_a: int, run_b: int,
                      axis: str = "correctness") -> PairedBinary | None:
    """McNemar exact test + Newcombe interval on pass/fail per case (majority of repeats).
    None if either run has no scores on this axis."""
    _check_same_suite(conn, run_a, run_b)
    sa, sb = load_scores(conn, run_a), load_scores(conn, run_b)
    if axis not in sa or axis not in sb:
        return None
    try:
        return paired_binary(sa[axis], sb[axis])
    except ValueError:
        return None
