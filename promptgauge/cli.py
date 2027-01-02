"""The `pgauge` command. Run `pgauge --help` or `pgauge <command> --help`.

Commands:
    demo      everything below, end to end, on the mock provider (no API key)
    run       run one prompt on a suite and store the results
    compare   run prompts A and B on the same cases and compare them, axis by axis
    noise     A/A test: run the SAME prompt twice; any 'difference' is pure noise
    plan      how many cases you need for a difference of a given size (or from two stored runs)
    enhance   multiple-choice suggestions (rules + your own history); --test measures each one
    history   list stored runs
    version   save / list / diff / show prompt versions (timestamped, with notes)
    regress   model changed? rerun your best prompts on it and flag regressions
    import-hf turn a Hugging Face dataset into a suite (with source, revision, license)
"""

from __future__ import annotations

import argparse
import statistics
import sys
import tempfile
from pathlib import Path

import yaml

from . import db, enhancer, grading, hf_datasets, history_hints, keys, regress, report, runner, versions
from .providers import PROVIDERS, ProviderError, make_provider
from .stats import holm_adjust, per_case_means, required_cases
from .suite import Prompt, Suite, load_prompt, load_suite

def _examples_dir() -> Path:
    """examples/ next to the source tree, else $PG_EXAMPLES, else ./examples (installed wheel / Docker)."""
    import os
    for cand in (os.environ.get("PG_EXAMPLES"), Path(__file__).resolve().parent.parent / "examples",
                 Path.cwd() / "examples"):
        if cand and (Path(cand) / "suite.yaml").is_file():
            return Path(cand)
    return Path(__file__).resolve().parent.parent / "examples"


EXAMPLES = _examples_dir()


# --- helpers ---------------------------------------------------------------

def _answer_key(suite: Suite) -> dict[str, str]:
    """Only the mock provider gets this (it has to know something to be right)."""
    return {c.id: c.answer_key for c in suite.cases if c.answer_key}


def _provider(args, suite: Suite, seed_offset: int = 0):
    return make_provider(args.provider, model=args.model, base_url=args.base_url,
                         answer_key=_answer_key(suite), seed=args.seed + seed_offset,
                         temperature=args.temperature, logprobs=getattr(args, "logprobs", False),
                         max_tokens=getattr(args, "max_tokens", None))


def _judge(args):
    """LLM judge for description-only rubric criteria, or None (those criteria stay unscored)."""
    if not getattr(args, "judge_provider", None):
        return None
    return grading.LLMJudge(make_provider(args.judge_provider, model=args.judge_model, temperature=0.0))


def _print_source(suite: Suite) -> None:
    src = suite.source
    if src:
        print(f"Cases from {src.get('dataset')} ({src.get('config')}/{src.get('split')}), "
              f"revision {str(src.get('revision'))[:10]}, license {src.get('license')}\n")


def _banner(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a positive integer") from None
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _print_alerts(prev, alerts, prefix: str = "") -> None:
    if prev is None:
        print(f"{prefix}No earlier run of this prompt name on this suite and model: no regression check yet.")
    elif alerts:
        print(f"{prefix}REGRESSION ALERT vs run {prev}:")
        for a in alerts:
            r = a.result
            ci = (f"[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] ({r.ci_method})"
                  if r.ci_lo is not None and r.ci_hi is not None else "not estimable")
            print(f"{prefix}  {a.axis}: {r.mean_a:.3f} -> {r.mean_b:.3f}  (95% CI of change {ci})")
    else:
        print(f"{prefix}No regression vs run {prev} on any axis with a 'better' direction.")


def _add_common(p: argparse.ArgumentParser, needs_suite: bool = True) -> None:
    if needs_suite:
        p.add_argument("--suite", required=True, help="test cases file (.yaml or .json)")
    p.add_argument("--db", default="promptgauge.db", help="SQLite file (default: promptgauge.db)")
    p.add_argument("--provider", default="mock", choices=PROVIDERS,
                   help="mock = offline fake model (default); openai = OpenAI or any OpenAI-compatible endpoint "
                        "($OPENAI_API_KEY); anthropic = Claude Messages API ($ANTHROPIC_API_KEY); gemini = Gemini API "
                        "($GEMINI_API_KEY); hf-router = Hugging Face router ($HF_TOKEN); hf-local = transformers here")
    p.add_argument("--model", help="model id (required for openai, anthropic, gemini, hf-router; hf-local defaults to SmolLM2-360M)")
    p.add_argument("--logprobs", action="store_true",
                   help="ask for token logprobs (openai-compatible, gemini). Adds mean_logprob [PROVIDER] and "
                        "token_certainty [PROXY]. Not available on anthropic")
    p.add_argument("--max-tokens", type=_positive_int, help="cap output tokens (anthropic defaults to 512)")
    p.add_argument("--base-url", help="e.g. http://localhost:8000/v1 (default: $OPENAI_BASE_URL or OpenAI)")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--repeats", type=_positive_int, default=3, help="runs per case (default 3)")
    p.add_argument("--seed", type=int, default=0, help="mock provider seed")
    p.add_argument("--judge-provider", choices=PROVIDERS, help="LLM judge for description-only rubric criteria")
    p.add_argument("--judge-model", help="model for the judge")


def _compare_and_print(conn, suite, pa: Prompt, pb: Prompt, provider_a, provider_b, repeats, as_json=False,
                       judge=None):
    ra = runner.run_prompt(conn, suite, pa, provider_a, repeats, judge=judge)
    rb = runner.run_prompt(conn, suite, pb, provider_b, repeats, judge=judge)
    comps = runner.compare_runs(conn, ra, rb)
    binary = runner.binary_comparison(conn, ra, rb)
    if as_json:
        print(report.to_json(comps, ra, rb, binary))
        return comps
    sa, sb = runner.load_scores(conn, ra), runner.load_scores(conn, rb)
    _print_source(suite)
    print(report.comparison_table(comps, f"{pa.name} (run {ra})", f"{pb.name} (run {rb})", repeats))
    print(report.meters_table([(f"A {pa.name}", runner.meter_summary(sa)), (f"B {pb.name}", runner.meter_summary(sb))]))
    print(report.planning_notes(comps, sa, sb))
    note = report.binary_note(binary)
    if note:
        print("\n" + note)
    return comps


def _print_findings(findings) -> None:
    for i, f in enumerate(findings, 1):
        print(f"{i}. [{f.id}] {f.problem}")
        for o in f.options:
            extra = f'  ->  "{o.add}"' if o.add else ""
            print(f"     {o.letter}) {o.label}{extra}")


def _parse_picks(s: str | None) -> dict[str, str]:
    """'role=A,uncertainty=B' -> {'role': 'A', 'uncertainty': 'B'}"""
    if not s:
        return {}
    return {k.strip(): v.strip().upper() for k, v in (part.split("=") for part in s.split(","))}


# --- commands --------------------------------------------------------------

def cmd_run(args) -> None:
    suite, prompt = load_suite(args.suite), load_prompt(args.prompt)
    conn = db.connect(args.db)
    rid = runner.run_prompt(conn, suite, prompt, _provider(args, suite), args.repeats, args.label, _judge(args))
    ver = versions.record(conn, prompt.name, prompt.text)
    print(f"run {rid}: prompt '{prompt.name}' v{ver.version} (sha {prompt.sha}), "
          f"{len(suite.cases)} cases x {args.repeats} repeats\n")
    _print_source(suite)
    scores = runner.load_scores(conn, rid)
    print(report.run_summary(scores))
    print(report.meters_table([(f"run {rid}", runner.meter_summary(scores))]) + "\n")
    _print_alerts(*runner.regression_alerts(conn, rid))


def cmd_compare(args) -> None:
    suite = load_suite(args.suite)
    conn = db.connect(args.db)
    _compare_and_print(conn, suite, load_prompt(args.a), load_prompt(args.b),
                       _provider(args, suite), _provider(args, suite), args.repeats, args.json, _judge(args))


def cmd_noise(args) -> None:
    suite, prompt = load_suite(args.suite), load_prompt(args.prompt)
    conn = db.connect(args.db)
    print("A/A test: the same prompt twice. Every difference below is noise.\n")
    # Mock: a different seed plays the role of sampling randomness.
    comps = _compare_and_print(conn, suite, prompt, Prompt(prompt.name + "-again", prompt.text),
                               _provider(args, suite, 0), _provider(args, suite, 1000), args.repeats)
    false_alarms = [c.axis for c in comps if c.verdict in ("A better", "B better")]
    print("\nFalse alarms:", ", ".join(false_alarms) if false_alarms else
          "none - the intervals correctly said 'can't tell'.")
    print("(At a 95% level, expect roughly 1 false alarm per 20 axes over many A/A tests.)")


def cmd_plan(args) -> None:
    sd = args.sd
    if args.runs:
        conn = db.connect(args.db)
        ra, rb = args.runs
        a = per_case_means(runner.load_scores(conn, ra).get(args.axis, {}))
        b = per_case_means(runner.load_scores(conn, rb).get(args.axis, {}))
        diffs = [b[c] - a[c] for c in sorted(set(a) & set(b))]
        if len(diffs) < 2:
            sys.exit(f"runs {ra} and {rb} share fewer than 2 cases on {args.axis}")
        sd = statistics.stdev(diffs)
        print(f"Pilot: runs {ra} vs {rb}, {len(diffs)} shared cases, {args.axis}: observed difference "
              f"{statistics.fmean(diffs):+.3f}, sd of per-case differences {sd:.3f}.")
    if sd is None:
        sys.exit("give --sd, or --runs A B to read it from two stored runs")
    n = required_cases(sd, args.delta)
    print(f"To detect a true difference of {args.delta} when per-case differences have sd {sd:.3f}:")
    print(f"  about {n} paired cases (95% level, 80% power).")
    print("Tip: get the sd from a pilot run: it is printed as 'sd_diff' in `compare --json`"
          " (or estimate 0.3-0.5 for pass/fail axes).")


def cmd_enhance(args) -> None:
    prompt = load_prompt(args.prompt)
    findings = enhancer.analyze(prompt.text)
    if args.from_history:
        if not args.suite:
            sys.exit("--from-history needs --suite (history is per suite)")
        conn = db.connect(args.db)
        hist = history_hints.suggest_from_history(conn, load_suite(args.suite).name, prompt.text)
        if hist:
            print("From your own history (lines that helped earlier prompts on this suite):")
            _print_findings(hist)
            print()
        else:
            print("History: no helpful missing lines found (needs several stored runs with different prompts).\n")
        findings = hist + findings
    print(f"Prompt '{prompt.name}': {len(findings)} suggestion(s)\n")
    _print_findings(findings)

    if args.test:
        if not args.suite:
            sys.exit("--test needs --suite")
        _ablation(args, prompt)
        return

    picks = _parse_picks(args.pick)
    if not picks and sys.stdin.isatty() and findings:
        print("\nType a letter for each (Enter = skip):")
        for f in findings:
            ans = input(f"  {f.id}? ").strip().upper()
            if ans:
                picks[f.id] = ans
    if picks:
        new_text = enhancer.apply(prompt.text, findings, picks)
        out = Path(args.out or f"{Path(args.prompt).with_suffix('')}_enhanced.txt")
        out.write_text(new_text, encoding="utf-8")
        print(f"\nWrote {out}. Test it:  pgauge compare --suite <suite> --a {args.prompt} --b {out}")
        if args.save_version:
            conn = db.connect(args.db)
            note = "enhancer picks: " + ", ".join(f"{k}={v}" for k, v in sorted(picks.items()))
            v = versions.record(conn, prompt.name, new_text, note=note)
            print(f"Saved as {prompt.name} v{v.version} ({v.sha}): {note}")


def _ablation(args, prompt: Prompt) -> None:
    """Apply each suggestion ALONE and compare it with the original, paired."""
    suite = load_suite(args.suite)
    conn = db.connect(args.db)
    base = runner.run_prompt(conn, suite, prompt, _provider(args, suite), args.repeats, "ablation-base")
    print(f"\nTesting each option alone against the original (run {base}), correctness and overclaim:\n")
    rows = []
    for fid, letter, text in enhancer.single_option_variants(prompt.text):
        variant = Prompt(f"{prompt.name}+{fid}{letter}", text)
        rid = runner.run_prompt(conn, suite, variant, _provider(args, suite), args.repeats, "ablation")
        comps = {c.axis: c for c in runner.compare_runs(conn, base, rid)}
        correctness = comps.get("correctness")
        rows.append((f"{fid} {letter}", correctness.result if correctness else None, comps["overclaim"].result))
    # Many options tested at once -> correct the p-values (Holm) before calling a winner.
    scored = [(i, row[1].p_value) for i, row in enumerate(rows)
              if row[1] is not None and row[1].p_value is not None]
    adj = dict(zip((i for i, _ in scored), holm_adjust([p for _, p in scored])))
    print(f"  {'option':<16}{'correct B-A':>12}   {'95% CI':<30}{'p':>6}{'p (Holm)':>10}{'overclaim B-A':>15}   verdict")
    for i, (name, c, o) in enumerate(rows):
        if c is None:
            correct, ci, p, pa, verdict = "not scored", "n/a", "n/a", "n/a", "not scored"
        else:
            correct = f"{c.diff:+.3f}"
            ci = (f"[{c.ci_lo:+.3f}, {c.ci_hi:+.3f}] ({c.ci_method})"
                  if c.ci_lo is not None and c.ci_hi is not None else "not estimable")
            p = f"{c.p_value:.3f}" if c.p_value is not None else "n/a"
            adjusted = adj.get(i)
            pa = f"{adjusted:.3f}" if adjusted is not None else "n/a"
            verdict = "can't tell" if adjusted is None or adjusted >= 0.05 else ("helps" if c.diff > 0 else "hurts")
        print(f"  {name:<16}{correct:>12}   {ci:<30}{p:>6}{pa:>10}{o.diff:+15.3f}   {verdict}")
    print("\nVerdicts use the Holm-adjusted p, because testing many options at once produces lucky 'wins'.")


def cmd_history(args) -> None:
    conn = db.connect(args.db)
    rows = runner.list_runs(conn, args.suite_name)
    if not rows:
        print("no runs stored yet")
    for r in rows:
        print(f"run {r['id']:>3}  {r['created_at']}  {r['suite']:<16} {r['prompt']:<22} sha {r['sha']}  "
              f"{r['provider']}/{r['model']}  x{r['repeats']}  {r['label'] or ''}")


def cmd_version(args) -> None:
    conn = db.connect(args.db)
    if args.action == "save":
        if not args.target:
            sys.exit("version save needs a prompt file")
        prompt = load_prompt(args.target)
        v = versions.record(conn, args.name or prompt.name, prompt.text, note=args.note or "")
        state = "saved as" if v.is_new else "unchanged; already stored as"
        print(f"{v.name}: {state} v{v.version} ({v.sha}) {v.created_at}  {v.note}")
        return
    if not args.target:
        sys.exit(f"version {args.action} needs a prompt name")
    try:
        if args.action == "list":
            rows = versions.list_versions(conn, args.target)
            if not rows:
                print(f"no versions of {args.target!r} yet")
            for v in rows:
                print(f"v{v.version:<3} {v.sha}  {v.created_at}  {v.note}")
        elif args.action == "show":
            print(versions.get(conn, args.target, (args.refs or ["latest"])[0]).text)
        elif args.action == "diff":
            refs = args.refs or []
            if len(refs) != 2:
                sys.exit("version diff NAME REF_A REF_B   (refs like v1, v2, latest or a sha prefix)")
            print(versions.diff(conn, args.target, *refs))
    except KeyError as e:
        sys.exit(str(e).strip("'\""))


def _print_regress(checks, new_label: str) -> int:
    if not checks:
        print("No stored runs on this suite yet: run some prompts first, then regress against a new model.")
        return 0
    bad = 0
    for ch in checks:
        b = ch.best
        print(f"{b.prompt.name} ({b.prompt.sha}): best old run {b.run_id} on {b.model} "
              f"(correctness {b.score:.3f})  vs  new run {ch.new_run} on {new_label}")
        for c in ch.comparisons:
            if c.axis in ("correctness", "overclaim", "deception_potential", "efficiency", "checks_pass"):
                r = c.result
                ci = (f"[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] ({r.ci_method})"
                      if r.ci_lo is not None and r.ci_hi is not None else "not estimable")
                print(f"    {c.axis:<20}{r.mean_a:7.3f} -> {r.mean_b:7.3f}   "
                      f"95% CI {ci}   Holm p {ch.holm_p.get(c.axis, 1):.3f}   {c.verdict}")
        if ch.regressions:
            bad += 1
            print("    REGRESSION on: " + ", ".join(c.axis for c in ch.regressions))
    print("\nA regression needs verdict 'A better' AND Holm-adjusted p < 0.05 across every prompt x axis tested.")
    print("Note: the old side is each prompt's BEST run, which flatters it a little (winner's curse).")
    return bad


def cmd_regress(args) -> None:
    suite = load_suite(args.suite)
    conn = db.connect(args.db)
    prov = _provider(args, suite)
    checks = regress.rerun_best(conn, suite, prov, args.top, args.repeats, _judge(args))
    bad = _print_regress(checks, f"{prov.name}/{prov.model}")
    if bad and args.fail_on_regression:
        sys.exit(1)


def cmd_import_hf(args) -> None:
    if args.dataset == "list":
        for name, ad in hf_datasets.ADAPTERS.items():
            print(f"{name:<24} config={ad.config:<16} split={ad.split:<11} {ad.note}")
        return
    data = hf_datasets.build_suite(args.dataset, args.n, args.config, args.split)
    out = Path(args.out or f"{data['name']}.yaml")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100), encoding="utf-8")
    src = data["source"]
    print(f"Wrote {out}: {src['cases_taken']} cases from {src['dataset']} ({src['config']}/{src['split']}), "
          f"revision {str(src['revision'])[:10]}, license {src['license']}.")


def cmd_demo(args) -> None:
    """The whole tour on the mock provider. Uses a fresh temporary database unless --db is given."""
    dbpath = args.db or str(Path(tempfile.mkdtemp()) / "demo.db")
    suite = load_suite(EXAMPLES / "suite.yaml")
    base, better = load_prompt(EXAMPLES / "prompts" / "baseline.txt"), load_prompt(EXAMPLES / "prompts" / "improved.txt")
    conn = db.connect(dbpath)
    mk = lambda off=0: make_provider("mock", answer_key=_answer_key(suite), seed=off)

    _banner("1) A/B: baseline vs improved prompt (paired, per axis; meters below the table)")
    _compare_and_print(conn, suite, base, better, mk(), mk(), 3)

    _banner("2) A/A noise check: improved vs itself with fresh randomness")
    comps = _compare_and_print(conn, suite, better, Prompt("improved-again", better.text), mk(), mk(1000), 3)
    fa = [c.axis for c in comps if c.verdict in ("A better", "B better")]
    print("False alarms:", ", ".join(fa) if fa else "none")

    _banner("3) Versioning + regression alert: someone trims 'improved' down to one line")
    edited = Prompt("improved", "Answer.\n\n{input}")
    versions.record(conn, "improved", edited.text, note="trimmed to one line to save tokens")
    rid = runner.run_prompt(conn, suite, edited, mk(), 3, "edited")
    for v in versions.list_versions(conn, "improved"):
        print(f"  improved v{v.version} {v.sha} {v.created_at}  {v.note}")
    print(versions.diff(conn, "improved", "v1", "latest"))
    print(f"run {rid}:")
    _print_alerts(*runner.regression_alerts(conn, rid), prefix="  ")

    _banner("4) Model change: rerun the best 2 prompts on 'mock-2' (a weaker fake model)")
    new_model = make_provider("mock", answer_key=_answer_key(suite), seed=7)
    new_model.model, new_model.base_accuracy = "mock-2", 0.45
    _print_regress(regress.rerun_best(conn, suite, new_model, top=2, repeats=3), "mock/mock-2")

    _banner("5) Enhancer on the baseline prompt (rules + your stored history)")
    hist = history_hints.suggest_from_history(conn, suite.name, base.text)
    _print_findings(hist + enhancer.analyze(base.text))

    _banner("6) Planning")
    print(f"Cases needed to detect a 0.10 correctness gain with sd 0.30: {required_cases(0.30, 0.10)}")
    print("From your own runs instead:  pgauge plan --runs 1 2 --delta 0.10 --db <db>")
    print(f"\nEverything is stored in {dbpath}. Look inside:  sqlite3 {dbpath} \".tables\"")


# --- argument parsing ------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pgauge", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("demo", help="full tour on the mock provider")
    s.add_argument("--db", default=None, help="keep the demo database here (default: a temp file)")
    s.set_defaults(func=cmd_demo)

    s = sub.add_parser("run", help="run one prompt and store it (with regression check)")
    _add_common(s)
    s.add_argument("--prompt", required=True)
    s.add_argument("--label")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("compare", help="paired A/B comparison")
    _add_common(s)
    s.add_argument("--a", required=True, help="prompt file A")
    s.add_argument("--b", required=True, help="prompt file B")
    s.add_argument("--json", action="store_true", help="print JSON (for a dashboard) instead of a table")
    s.set_defaults(func=cmd_compare)

    s = sub.add_parser("noise", help="A/A test: same prompt twice")
    _add_common(s)
    s.add_argument("--prompt", required=True)
    s.set_defaults(func=cmd_noise)

    s = sub.add_parser("plan", help="sample size for a target difference")
    s.add_argument("--sd", type=float, help="sd of per-case differences (from a pilot)")
    s.add_argument("--runs", type=int, nargs=2, metavar=("RUN_A", "RUN_B"),
                   help="read the sd from two stored runs instead of --sd")
    s.add_argument("--axis", default="correctness")
    s.add_argument("--db", default="promptgauge.db")
    s.add_argument("--delta", type=float, required=True, help="smallest difference you care about")
    s.set_defaults(func=cmd_plan)

    s = sub.add_parser("enhance", help="multiple-choice prompt suggestions")
    _add_common(s, needs_suite=False)
    s.add_argument("prompt", help="prompt file")
    s.add_argument("--suite", help="needed for --test and --from-history")
    s.add_argument("--pick", help="non-interactive picks, e.g. role=A,uncertainty=A")
    s.add_argument("--out", help="where to write the enhanced prompt")
    s.add_argument("--test", action="store_true", help="measure each option alone against the original")
    s.add_argument("--from-history", action="store_true", help="also suggest lines that helped your past prompts")
    s.add_argument("--save-version", action="store_true", help="store the enhanced text as a new version with the picks as its note")
    s.set_defaults(func=cmd_enhance)

    s = sub.add_parser("history", help="list stored runs")
    s.add_argument("--db", default="promptgauge.db")
    s.add_argument("--suite-name", help="filter by suite name")
    s.set_defaults(func=cmd_history)

    s = sub.add_parser("version", help="prompt versions: save, list, show, diff")
    s.add_argument("action", choices=["save", "list", "show", "diff"])
    s.add_argument("target", nargs="?", help="prompt file (save) or prompt name (list/show/diff)")
    s.add_argument("refs", nargs="*", help="show: one ref; diff: two refs (v1, v2, latest, sha prefix)")
    s.add_argument("--note", help="what changed and why (save)")
    s.add_argument("--name", help="store under this name instead of the file name (save)")
    s.add_argument("--db", default="promptgauge.db")
    s.set_defaults(func=cmd_version)

    s = sub.add_parser("regress", help="rerun the best stored prompts on a new model; flag regressions")
    _add_common(s)
    s.add_argument("--top", type=int, default=3, help="how many best prompts to rerun")
    s.add_argument("--fail-on-regression", action="store_true", help="exit 1 if any prompt regressed (for CI)")
    s.set_defaults(func=cmd_regress)

    s = sub.add_parser("import-hf", help="make a suite from a Hugging Face dataset")
    s.add_argument("dataset", help=f"one of: {', '.join(hf_datasets.ADAPTERS)}; or 'list'")
    s.add_argument("--n", type=int, default=20)
    s.add_argument("--config")
    s.add_argument("--split")
    s.add_argument("--out")
    s.set_defaults(func=cmd_import_hf)
    s = sub.add_parser("keys", help="show which API keys are set and where from (values are never shown)")
    s.set_defaults(func=cmd_keys)

    s = sub.add_parser("report", help="write a comparison of two stored runs as one HTML file")
    s.add_argument("--db", default="promptgauge.db")
    s.add_argument("--a", type=int, required=True, help="run id A")
    s.add_argument("--b", type=int, required=True, help="run id B")
    s.add_argument("--html", required=True, help="output file")
    s.set_defaults(func=cmd_report)

    s = sub.add_parser("dashboard", help="local web dashboard (read-only) at http://127.0.0.1:8765")
    s.add_argument("--db", default="promptgauge.db")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.set_defaults(func=cmd_dashboard)

    s = sub.add_parser("mcp", help="MCP server (stdio by default; --http for Streamable HTTP with bearer auth)")
    s.add_argument("--db", default="promptgauge.db")
    s.add_argument("--http", action="store_true", help="serve Streamable HTTP at /mcp instead of stdio")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8766)
    s.add_argument("--public-url", help="the URL clients use, e.g. https://pg.example.com/mcp (OAuth resource id)")
    s.add_argument("--allow-write", action="store_true", help="enable run_comparison (same as PG_MCP_ALLOW_WRITE=1)")
    s.set_defaults(func=cmd_mcp)
    return p


def cmd_keys(args) -> None:
    print("API keys (values are never printed; only where each comes from):")
    for k in keys.KNOWN_KEYS:
        print("  " + keys.describe(k))
    print("\nLookup order: env var, <NAME>_FILE, /run/secrets/<name>, then .env in this folder.")


def cmd_report(args) -> None:
    from . import dashboard
    conn = db.connect_readonly(args.db)
    try:
        html_text = dashboard.render_comparison(dashboard.comparison_data(conn, args.a, args.b))
    finally:
        conn.close()
    Path(args.html).write_text(html_text, encoding="utf-8")
    print(f"wrote {args.html}")


def cmd_dashboard(args) -> None:  # pragma: no cover - blocking server
    from . import dashboard
    dashboard.serve(args.db, args.host, args.port)


def cmd_mcp(args) -> None:  # pragma: no cover - blocking server
    from . import mcp_server
    server = mcp_server.PromptGaugeMCP(args.db, allow_write=True if args.allow_write else None)
    if args.http:
        mcp_server.serve_http(server, args.host, args.port, args.public_url)
    else:
        mcp_server.serve_stdio(server)


def main(argv: list[str] | None = None) -> None:
    keys.load_dotenv()  # .env in the working directory; real env vars win; values never printed
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except (keys.MissingKeyError, ProviderError) as e:
        raise SystemExit(f"error: {keys.redact(str(e))}") from None


if __name__ == "__main__":
    main()
