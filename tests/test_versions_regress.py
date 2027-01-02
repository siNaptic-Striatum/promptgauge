"""Prompt versioning and model-change regression checks."""

import pytest

from promptgauge import db, regress, runner, versions
from promptgauge.providers import MockProvider
from promptgauge.suite import Prompt, load_suite

from .conftest import EXAMPLES


@pytest.fixture()
def conn(tmp_path):
    connection = db.connect(str(tmp_path / "t.db"))
    try:
        yield connection
    finally:
        connection.close()


def test_versions_number_dedupe_and_notes(conn):
    v1 = versions.record(conn, "p", "Answer.\n\n{input}", "first")
    same = versions.record(conn, "p", "Answer.\n\n{input}", "again")
    v2 = versions.record(conn, "p", "Answer briefly.\n\n{input}", "shorter")
    assert (v1.version, v1.is_new) == (1, True)
    assert (same.version, same.is_new, same.note) == (1, False, "first")  # a human note is never overwritten
    assert v2.version == 2 and v2.created_at
    assert [v.version for v in versions.list_versions(conn, "p")] == [1, 2]
    assert versions.get(conn, "p", "latest").version == 2
    assert versions.get(conn, "p", "v1").text == "Answer.\n\n{input}"
    assert versions.get(conn, "p", v2.sha[:6]).version == 2
    d = versions.diff(conn, "p", "v1", "v2")
    assert "-Answer." in d and "+Answer briefly." in d
    with pytest.raises(KeyError):
        versions.get(conn, "p", "v9")


def test_human_note_replaces_auto_note(conn):
    versions.record(conn, "p", "x {input}", "auto-recorded on first run")
    v = versions.record(conn, "p", "x {input}", "why I wrote it")
    assert v.note == "why I wrote it"


def test_run_records_a_version(conn):
    suite = load_suite(EXAMPLES / "suite.yaml")
    key = {c.id: c.answer_key for c in suite.cases if c.answer_key}
    runner.run_prompt(conn, suite, Prompt("q", "Hi\n{input}"), MockProvider(key), 1)
    assert versions.get(conn, "q", "latest").text == "Hi\n{input}"


def _setup_runs(conn):
    suite = load_suite(EXAMPLES / "suite.yaml")
    key = {c.id: c.answer_key for c in suite.cases if c.answer_key}
    good = Prompt("good", (EXAMPLES / "prompts" / "improved.txt").read_text())
    weak = Prompt("weak", "Answer.\n\n{input}")
    for p in (good, weak):
        runner.run_prompt(conn, suite, p, MockProvider(key), 3)
    runner.run_prompt(conn, suite, Prompt("good-copy", good.text), MockProvider(key, seed=5), 3)
    return suite, key, good


def test_best_prompts_ranks_and_dedupes_by_text(conn):
    _setup_runs(conn)
    best = regress.best_prompts(conn, "facts-and-traps", top=5)
    shas = [b.prompt.sha for b in best]
    assert len(shas) == len(set(shas)) == 2            # good and good-copy are one prompt text
    assert best[0].score >= best[1].score
    assert best[0].prompt.text.startswith("You are a careful expert")


def test_regression_flagged_on_weaker_model_and_not_on_same_model(conn):
    suite, key, _ = _setup_runs(conn)
    weaker = MockProvider(key, seed=9, model="mock-2", base_accuracy=0.30)
    checks = regress.rerun_best(conn, suite, weaker, top=1, repeats=3)
    assert checks and "correctness" in [c.axis for c in checks[0].regressions]
    same = regress.rerun_best(conn, suite, MockProvider(key, seed=11), top=1, repeats=3)
    assert "correctness" not in [c.axis for c in same[0].regressions]


def test_regress_runs_are_not_used_as_the_next_baseline(conn):
    suite, key, _ = _setup_runs(conn)
    regress.rerun_best(conn, suite, MockProvider(key, seed=9, model="mock-2", base_accuracy=0.99), top=1)
    assert all(b.model == "mock/mock-1" for b in regress.best_prompts(conn, suite.name))


def test_regress_with_no_history_returns_nothing(conn):
    suite = load_suite(EXAMPLES / "suite.yaml")
    assert regress.rerun_best(conn, suite, MockProvider({}), top=3) == []
