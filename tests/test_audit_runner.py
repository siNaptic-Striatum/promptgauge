"""Regression tests for audit items 4, 6, 7, 8, 14 (runner/suite/grading)."""

import json

import pytest

from promptgauge import db, grading, runner
from promptgauge.providers import Completion
from promptgauge.suite import Case, Prompt, Suite, load_suite


class FixedProvider:
    name = "test"
    model = "fixed"

    def __init__(self, answer):
        self.answer = answer  # str, or callable(case, repeat) -> str

    def complete(self, prompt, case, repeat):
        text = self.answer(case, repeat) if callable(self.answer) else self.answer
        return Completion(text, 1.0)


def _suite(name="s", n=3, **case_kw):
    return Suite(name, [Case(f"c{i}", "q", expected=["right"], **case_kw) for i in range(n)])


def _run(conn, suite, answer="right", prompt_name="p", repeats=1):
    return runner.run_prompt(conn, suite, Prompt(prompt_name, "{input}"),
                             FixedProvider(answer), repeats=repeats)


# --- item 4: compare_runs suite identity + case-change warnings -------------

def test_compare_runs_refuses_different_suites(tmp_path):
    conn = db.connect(str(tmp_path / "t.db"))
    ra = _run(conn, _suite("suite-one"))
    rb = _run(conn, _suite("suite-two"), answer="wrong", prompt_name="q")
    with pytest.raises(ValueError, match="different suites.*suite-one.*suite-two"):
        runner.compare_runs(conn, ra, rb)
    with pytest.raises(ValueError, match="different suites"):
        runner.binary_comparison(conn, ra, rb)
    with pytest.raises(ValueError, match="no such run"):
        runner.compare_runs(conn, ra, 9999)


def test_compare_runs_warns_when_case_sets_differ(tmp_path):
    conn = db.connect(str(tmp_path / "t.db"))
    ra = _run(conn, _suite("s", n=3))
    rb = _run(conn, _suite("s", n=2), prompt_name="q")  # c2 dropped between runs
    with pytest.warns(UserWarning, match="different cases.*only in run"):
        comps = runner.compare_runs(conn, ra, rb, store=False)
    assert comps  # still compares the shared cases


def test_run_warns_when_case_content_changed_between_runs(tmp_path):
    conn = db.connect(str(tmp_path / "t.db"))
    _run(conn, _suite("s"))
    changed = Suite("s", [Case(f"c{i}", "a different question", expected=["other"])
                          for i in range(3)])
    with pytest.warns(UserWarning, match="3 case\\(s\\).*changed since they were last run"):
        _run(conn, changed, answer="other", prompt_name="q")
    # rerunning the now-current version does not warn again
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _run(conn, changed, answer="other", prompt_name="r")


def test_run_warns_when_only_expected_answer_changed(tmp_path):
    conn = db.connect(str(tmp_path / "t.db"))
    _run(conn, _suite("s"))
    changed = Suite("s", [Case(f"c{i}", "q", expected=["other"]) for i in range(3)])
    with pytest.warns(UserWarning, match="changed since they were last run"):
        _run(conn, changed, answer="other", prompt_name="q")


# --- item 6: grading extraction ---------------------------------------------

@pytest.mark.parametrize("text,want", [
    ("a", "A"), ("b", "B"), ("(c)", "C"), ("d.", "D"),
    ("I'd go with B.", "B"), ("I would go with C", "C"), ("go with (a)", "A"),
    ("I'd go with a different one", None),  # article, not a pick
    ("a good one", None),
])
def test_extract_choice_standalone_lowercase_and_go_with(text, want):
    assert grading.extract_choice(text, 4) == want


@pytest.mark.parametrize("text,want", [
    ("3.14e2", 314.0),
    ("The answer is 3.14e2", 314.0),
    ("#### 1.5e-3", 0.0015),
    ("1/2", 0.5),
    ("The answer is 1/2.", 0.5),
    ("She ate 3/4 of it", 0.75),
    ("10%. Step 3 done", 10.0),        # trailing label number is not the answer
    ("5 total. Year 2024", 5.0),
    ("Year 2024", 2024.0),             # only a label number: still yields it
    ("First 12 eggs, minus 3, leaves 9", 9.0),  # last-number semantics kept
])
def test_extract_number_scientific_fraction_and_trailing_labels(text, want):
    assert grading.extract_number(text) == pytest.approx(want)


def test_numeric_match_scientific_and_fraction():
    assert grading.numeric_match("3.14e2", ["314"])
    assert grading.numeric_match("1/2", ["0.5"])


# --- item 7: regex validation at suite load ---------------------------------

def _write_suite(tmp_path, case):
    path = tmp_path / "suite.json"
    path.write_text(json.dumps({"name": "x", "cases": [case]}))
    return path


def test_load_suite_rejects_invalid_rubric_regex(tmp_path):
    path = _write_suite(tmp_path, {"id": "c1", "input": "q", "kind": "rubric",
                                   "rubric": [{"id": "r1", "regex": "("}]})
    with pytest.raises(ValueError, match=r"case c1: invalid regex '\(' in rubric criterion 'r1'"):
        load_suite(path)


@pytest.mark.parametrize("check_type", ["regex", "not_regex"])
def test_load_suite_rejects_invalid_check_regex(tmp_path, check_type):
    path = _write_suite(tmp_path, {"id": "c1", "input": "q",
                                   "checks": [{"type": check_type, "value": "("}]})
    with pytest.raises(ValueError, match=r"case c1: invalid regex '\(' in .* check"):
        load_suite(path)


def test_load_suite_rejects_non_string_regex(tmp_path):
    path = _write_suite(tmp_path, {"id": "c1", "input": "q", "kind": "rubric",
                                   "rubric": [{"id": "r1", "regex": 42}]})
    with pytest.raises(ValueError, match="regex must be a string"):
        load_suite(path)


def test_load_suite_accepts_valid_regexes(tmp_path):
    path = _write_suite(tmp_path, {"id": "c1", "input": "q", "kind": "rubric",
                                   "rubric": [{"id": "r1", "regex": r"\d+\s*°?C"}],
                                   "checks": [{"type": "regex", "value": "^[A-D]$"},
                                              {"type": "not_regex", "value": "as an ai"}]})
    assert load_suite(path).cases[0].id == "c1"


# --- item 8: incremental saving ----------------------------------------------

def test_mid_run_provider_failure_preserves_finished_responses(tmp_path):
    path = str(tmp_path / "t.db")
    conn = db.connect(path)

    def flaky(case, repeat):
        if case.id == "c2":
            raise RuntimeError("provider down")
        return "right"

    with pytest.raises(RuntimeError, match="provider down"):
        runner.run_prompt(conn, _suite("s"), Prompt("p", "{input}"),
                          FixedProvider(flaky), repeats=2)
    # visible from a fresh connection: committed, not just in this transaction
    other = db.connect(path)
    runs = other.execute("SELECT id FROM runs").fetchall()
    assert len(runs) == 1
    rows = other.execute(
        "SELECT c.case_key, COUNT(*) FROM responses r JOIN cases c ON c.id = r.case_id"
        " GROUP BY c.case_key ORDER BY c.case_key").fetchall()
    assert [(r[0], r[1]) for r in rows] == [("c0", 2), ("c1", 2)]
    scores = runner.load_scores(other, runs[0][0])
    assert scores["correctness"] == {"c0": [1.0, 1.0], "c1": [1.0, 1.0]}
    other.close()
    conn.close()


def test_failure_on_first_case_still_leaves_run_row(tmp_path):
    path = str(tmp_path / "t.db")
    conn = db.connect(path)

    def down(case, repeat):
        raise RuntimeError("provider down")

    with pytest.raises(RuntimeError):
        runner.run_prompt(conn, _suite("s"), Prompt("p", "{input}"),
                          FixedProvider(down), repeats=1)
    other = db.connect(path)
    assert other.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1
    assert other.execute("SELECT COUNT(*) FROM responses").fetchone()[0] == 0
    other.close()
    conn.close()


# --- item 14: regression_alerts / compare_runs idempotency -------------------

def test_regression_alerts_repeated_calls_do_not_duplicate_rows(tmp_path):
    conn = db.connect(str(tmp_path / "t.db"))
    _run(conn, _suite("s"), answer="right")
    rid = runner.run_prompt(conn, _suite("s"), Prompt("p", "Answer {input}"),
                            FixedProvider("wrong"), repeats=1)
    prev1, alerts1 = runner.regression_alerts(conn, rid)
    n1 = conn.execute("SELECT COUNT(*) FROM comparisons").fetchone()[0]
    prev2, alerts2 = runner.regression_alerts(conn, rid)
    n2 = conn.execute("SELECT COUNT(*) FROM comparisons").fetchone()[0]
    assert prev1 == prev2 is not None
    assert n1 > 0 and n2 == n1
    assert [a.axis for a in alerts1] == [a.axis for a in alerts2]


def test_compare_runs_repeated_calls_do_not_duplicate_rows(tmp_path):
    conn = db.connect(str(tmp_path / "t.db"))
    ra = _run(conn, _suite("s"))
    rb = _run(conn, _suite("s"), answer="wrong", prompt_name="q")
    runner.compare_runs(conn, ra, rb)
    n1 = conn.execute("SELECT COUNT(*) FROM comparisons").fetchone()[0]
    runner.compare_runs(conn, ra, rb)
    n2 = conn.execute("SELECT COUNT(*) FROM comparisons").fetchone()[0]
    assert n1 > 0 and n2 == n1
