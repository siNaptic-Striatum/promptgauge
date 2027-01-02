"""Plain-text reports and the JSON shape the dashboard and MCP server read.

The report always groups axes by provenance, so an estimate never sits in the
same block as a measurement:

    OBSERVED   checked against your answer key, or counted
    PROXY      behavioral estimates from the text, not model internals
    PROVIDER   numbers the API returned
"""

from __future__ import annotations

import json
import statistics

from .runner import AxisComparison
from .scoring import AXES, METERS, OBSERVED, PROVIDER, PROXY
from .stats import (PairedBinary, holm_adjust, min_detectable_effect, per_case_means, required_cases,
                    variance_split, wilson_ci)

HEADINGS = {
    OBSERVED: "OBSERVED  (measured against your answer key, or counted)",
    PROXY: "PROXY     (behavioral estimates from the text; NOT model internals)",
    PROVIDER: "PROVIDER  (reported by the API, passed through)",
}


def _fmt(x: float) -> str:
    return f"{x:8.3f}" if abs(x) < 1000 else f"{x:8.0f}"


def comparison_table(comps: list[AxisComparison], label_a: str, label_b: str, repeats: int) -> str:
    if not comps:
        return "(nothing to compare)"
    n = comps[0].result.n_cases
    adjusted = _holm_values(comps)
    lines = [f"A = {label_a}    B = {label_b}",
             f"{n} paired cases x {repeats} repeats (repeats averaged inside each case first)", ""]
    head = (f"  {'axis':<18}{'A':>8}{'B':>9}{'B-A':>9}   {'95% CI':<31}"
            f"{'bootstrap':<21}{'p':>6}{'paired dz (95% CI)':>27}{'p (Holm)':>10}  verdict")
    for prov in (OBSERVED, PROXY, PROVIDER):
        block = [c for c in comps if c.provenance == prov]
        if not block:
            continue
        lines += [HEADINGS[prov], head]
        for c in block:
            r = c.result
            ci = (f"[{r.ci_lo:7.3f}, {r.ci_hi:7.3f}] ({r.ci_method})"
                  if r.ci_lo is not None and r.ci_hi is not None else "not estimable")
            bootstrap = (f"[{r.boot_lo:7.3f}, {r.boot_hi:7.3f}]"
                         if r.boot_lo is not None and r.boot_hi is not None else "not estimable")
            p_value = f"{r.p_value:5.3f}" if r.p_value is not None else "  n/a"
            effect_ci = (f"[{r.effect_size_lo:.3f}, {r.effect_size_hi:.3f}]"
                         if r.effect_size_lo is not None and r.effect_size_hi is not None else "n/a")
            effect_size = (f"{r.effect_size:7.3f} {effect_ci}" if r.effect_size is not None else "n/a")
            p_holm = f"{adjusted[id(c)]:.3f}" if c.result.p_value is not None else "  n/a"
            verdict = f"{c.verdict} (no spread; sign test)" if r.no_spread and r.diff != 0 else \
                f"{c.verdict} (no spread)" if r.no_spread else c.verdict
            lines.append(
                f"  {c.axis:<18}{_fmt(r.mean_a)}{_fmt(r.mean_b)} {_fmt(r.diff)}   "
                f"{ci:<31}   {bootstrap:<21}   {p_value}{effect_size:>27}{p_holm:>10}  {verdict}"
            )
        lines.append("")
    return "\n".join(lines)


def planning_notes(comps: list[AxisComparison], scores_a: dict, scores_b: dict, axis: str = "correctness") -> str:
    """What the data says about the experiment itself: is it big enough?"""
    c = next((x for x in comps if x.axis == axis), None)
    if c is None:
        return ""
    r = c.result
    out = [f"Planning ({axis}):"]
    if r.no_spread and r.diff != 0:
        out.append(f"  Observed difference: {r.diff:+.3f} on every case (no spread), so no interval or "
                   f"effect size is estimable; the p-value is the exact sign test on the case signs.")
    elif r.no_spread:
        out.append(f"  Observed difference: {r.diff:+.3f}; no spread across paired case differences, "
                   "so uncertainty cannot be estimated from this sample.")
    elif r.n_cases < 2:
        out.append("  At least 2 paired cases are needed to estimate uncertainty.")
    else:
        mde = min_detectable_effect(r.sd_diff, r.n_cases)
        out.append(f"  With {r.n_cases} cases, the smallest difference you can reliably detect is about {mde:.3f} "
                   f"(80% power, 95% level).")
    if c.verdict == "can't tell" and abs(r.diff) > 0 and r.sd_diff > 0:
        need = required_cases(r.sd_diff, abs(r.diff))
        out.append(f"  If the true difference is really {r.diff:+.3f}, you would need about {need} cases to see it.")
    split = variance_split(scores_a[axis])
    out.append(f"  Variance: between cases {split.between_case:.3f}, within repeats {split.within_case:.3f} -> {split.advice}.")
    # Wilson intervals for each prompt alone, on the per-case pass rate.
    for name, s in (("A", scores_a), ("B", scores_b)):
        vals = [v for vs in s[axis].values() for v in vs]
        w = wilson_ci(sum(vals), len(vals))
        out.append(f"  {name} pass rate over all {len(vals)} answers: {w.estimate:.3f} (Wilson 95% [{w.lo:.3f}, {w.hi:.3f}])"
                   " - per-answer, so narrower than the paired interval above; use it for scale, not the verdict")
    return "\n".join(out)


def binary_note(pb: PairedBinary | None) -> str:
    """One block for the pass/fail view of correctness: McNemar exact + Newcombe 95%."""
    if pb is None:
        return ""
    verdict = {"B higher": "B better", "A higher": "A better"}.get(pb.direction, "can't tell")
    return (f"Pass/fail per case (majority of repeats), {pb.n} cases:\n"
            f"  both right {pb.both}, only A right {pb.a_only}, only B right {pb.b_only}, both wrong {pb.neither}\n"
            f"  A {pb.p_a:.3f}  B {pb.p_b:.3f}  B-A {pb.diff:+.3f}  Newcombe 95% [{pb.lo:.3f}, {pb.hi:.3f}]  "
            f"McNemar exact p={pb.p_value:.3f}  -> {verdict}\n"
            f"  Only the {pb.a_only + pb.b_only} flipped cases carry evidence here.")


def run_summary(scores: dict[str, dict[str, list[float]]]) -> str:
    lines = []
    for prov in (OBSERVED, PROXY, PROVIDER):
        block = [a for a in AXES if AXES[a].provenance == prov and a in scores]
        if not block:
            continue
        lines.append(HEADINGS[prov])
        for a in block:
            m = statistics.fmean(per_case_means(scores[a]).values())
            lines.append(f"  {a:<18}{_fmt(m)}   {AXES[a].description}")
        lines.append("")
    return "\n".join(lines)


def meters_table(summaries: list[tuple[str, dict]]) -> str:
    """The four meters, one row each, one column per run. Each cell is that meter's own
    mean [95% CI] (n cases). There is no total row, on purpose."""
    lines = ["METERS  (each with its own 95% interval; never added into one score)"]
    head = f"  {'meter':<20}" + "".join(f"{lbl[:30]:<32}" for lbl, _ in summaries)
    lines.append(head)
    for m in METERS:
        row = f"  {m:<20}"
        for _, summ in summaries:
            iv = summ.get(m)
            # every meter lives in [0, 1]; a t-interval can spill past the ends, so clip it for display
            if iv is None:
                cell = "not stated"
            elif iv.lo is None or iv.hi is None:
                cell = f"{iv.estimate:.3f} (CI not estimable) n={iv.n}"
            else:
                cell = f"{iv.estimate:.3f} [{max(0.0, iv.lo):.3f}, {min(1.0, iv.hi):.3f}] n={iv.n}"
            row += f"{cell:<32}"
        lines.append(row + f"  {AXES[m].provenance}")
    lines.append("  confidence shows only when the prompt asks the model to state one "
                 "(enhancer: uncertainty option B).")
    return "\n".join(lines)


def to_json(comps: list[AxisComparison], run_a: int, run_b: int, binary: PairedBinary | None = None) -> str:
    """Machine-readable result (the dashboard and the MCP server read this shape)."""
    return json.dumps(to_dict(comps, run_a, run_b, binary), indent=2)


def to_dict(comps: list[AxisComparison], run_a: int, run_b: int, binary: PairedBinary | None = None) -> dict:
    adjusted = _holm_values(comps)
    d = {
        "run_a": run_a, "run_b": run_b,
        "axes": [{
            "axis": c.axis, "provenance": c.provenance, "good_direction": AXES[c.axis].direction,
            "n_cases": c.result.n_cases, "mean_a": c.result.mean_a, "mean_b": c.result.mean_b,
            "diff": c.result.diff, "sd_diff": c.result.sd_diff,
            "ci": [c.result.ci_lo, c.result.ci_hi], "ci_method": c.result.ci_method,
            "ci_bootstrap": [c.result.boot_lo, c.result.boot_hi], "p_value": c.result.p_value,
            "p_value_holm": adjusted.get(id(c)), "effect_size": c.result.effect_size,
            "effect_size_ci": [c.result.effect_size_lo, c.result.effect_size_hi],
            "verdict": c.verdict, "no_spread": c.result.no_spread,
        } for c in comps],
    }
    if binary is not None:
        d["correctness_pass_fail"] = {
            "n_cases": binary.n, "both": binary.both, "a_only": binary.a_only, "b_only": binary.b_only,
            "neither": binary.neither, "p_a": binary.p_a, "p_b": binary.p_b, "diff": binary.diff,
            "newcombe_95": [binary.lo, binary.hi], "mcnemar_exact_p": binary.p_value,
            "direction": binary.direction,
        }
    return d


def _holm_values(comps: list[AxisComparison]) -> dict[int, float]:
    tested = []
    for c in comps:
        p_value = c.result.p_value
        if p_value is not None:
            tested.append((c, p_value))
    adjusted = holm_adjust([p for _, p in tested])
    return {id(c): p for (c, _), p in zip(tested, adjusted)}
