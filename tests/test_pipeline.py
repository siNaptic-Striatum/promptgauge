"""End-to-end: mock provider -> SQLite -> compare -> alerts -> enhancer -> CLI."""

import json
import urllib.request
from pathlib import Path

import pytest

from promptgauge import cli, db, enhancer, history_hints, runner
from promptgauge.providers import MockProvider, OpenAICompatibleProvider
from promptgauge.suite import Prompt, load_prompt, load_suite

EX = Path(__file__).resolve().parent.parent / "examples"


def _setup(tmp_path):
    suite = load_suite(EX / "suite.yaml")
    key = {c.id: c.expected[0] for c in suite.cases if c.expected}
    return suite, key, db.connect(str(tmp_path / "t.db"))


@pytest.fixture(autouse=True)
def close_test_connections(monkeypatch):
    opened = []
    connect = db.connect

    def tracking_connect(path):
        conn = connect(path)
        opened.append(conn)
        return conn

    monkeypatch.setattr(db, "connect", tracking_connect)
    yield
    for conn in opened:
        conn.close()


def test_suite_loading():
    s = load_suite(EX / "suite.yaml")
    assert len(s.cases) == 15 and sum(not c.answerable for c in s.cases) == 3
    assert len(load_suite(EX / "suite_small.json").cases) == 3


def test_suite_rejects_malformed_case_fields(tmp_path):
    suite_path = tmp_path / "bad.json"
    suite_path.write_text(json.dumps({"cases": [{"id": "bad", "input": "q", "expected": "answer"}]}))
    with pytest.raises(ValueError, match="expected must be a list of strings"):
        load_suite(suite_path)

    suite_path.write_text(json.dumps({"cases": [{"id": "bad", "input": "q", "answerable": "false"}]}))
    with pytest.raises(ValueError, match="answerable must be a boolean"):
        load_suite(suite_path)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ({"id": None, "input": "q"}, "non-null id"),
        ({"id": "bad-reference", "input": "q", "reference": 42}, "reference must be a string"),
        ({"id": "bad-choice", "input": "q", "kind": "mc", "choices": ["A", "B"], "expected": ["E"]},
         "expected must be a letter matching one of its choices"),
    ],
)
def test_suite_rejects_invalid_id_reference_and_mc_answer(tmp_path, case, message):
    suite_path = tmp_path / "bad.json"
    suite_path.write_text(json.dumps({"cases": [case]}))
    with pytest.raises(ValueError, match=message):
        load_suite(suite_path)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"cases": []}, "cases must be a non-empty list"),
        ({"cases": [{"id": "ok", "input": "q"}], "token_budget": 0}, "token_budget must be a positive integer"),
    ],
)
def test_suite_rejects_invalid_evaluation_configuration(tmp_path, data, message):
    suite_path = tmp_path / "bad.json"
    suite_path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=message):
        load_suite(suite_path)


def test_repeats_must_be_positive_before_writing_a_run(tmp_path):
    suite, _, conn = _setup(tmp_path)
    with pytest.raises(ValueError, match="repeats must be a positive integer"):
        runner.run_prompt(conn, suite, load_prompt(EX / "prompts" / "baseline.txt"), None, repeats=0)
    assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 0


def test_mock_is_deterministic():
    suite = load_suite(EX / "suite.yaml")
    m = MockProvider({"cap_australia": "Canberra"})
    c = suite.cases[0]
    assert m.complete("p", c, 0).text == m.complete("p", c, 0).text


def test_run_stores_everything(tmp_path):
    suite, key, conn = _setup(tmp_path)
    rid = runner.run_prompt(conn, suite, load_prompt(EX / "prompts" / "baseline.txt"), MockProvider(key), repeats=3)
    n = conn.execute("SELECT COUNT(*) FROM responses WHERE run_id = ?", (rid,)).fetchone()[0]
    assert n == 45
    provs = {r[0] for r in conn.execute("SELECT DISTINCT provenance FROM scores")}
    assert provs == {"observed", "proxy", "provider"}


def test_improved_prompt_wins_on_mock(tmp_path):
    suite, key, conn = _setup(tmp_path)
    ra = runner.run_prompt(conn, suite, load_prompt(EX / "prompts" / "baseline.txt"), MockProvider(key), 3)
    rb = runner.run_prompt(conn, suite, load_prompt(EX / "prompts" / "improved.txt"), MockProvider(key), 3)
    comps = {c.axis: c for c in runner.compare_runs(conn, ra, rb)}
    assert comps["correctness"].result.diff > 0
    assert comps["overclaim"].result.diff < 0
    assert conn.execute("SELECT COUNT(*) FROM comparisons").fetchone()[0] == len(comps)


def test_comparison_verdict_uses_holm_adjusted_p_values(tmp_path):
    from promptgauge.providers import Completion
    from promptgauge.suite import Case, Suite

    class FixedProvider:
        name = "test"

        def __init__(self, answer):
            self.model = "right" if answer.startswith("right") else "wrong"
            self.answer = answer

        def complete(self, prompt, case, repeat):
            answer = "wrong, confidence: 100%" if self.model == "right" and case.id == "c6" else self.answer
            return Completion(answer, 1.0)

    suite = Suite("holm", [Case(f"c{i}", "q", expected=["right"]) for i in range(7)])
    conn = db.connect(str(tmp_path / "holm.db"))
    a = runner.run_prompt(conn, suite, Prompt("a", "{input}"),
                          FixedProvider("wrong, confidence: 100%"), repeats=1)
    b = runner.run_prompt(conn, suite, Prompt("b", "{input}"),
                          FixedProvider("right, confidence: 100%"), repeats=1)
    comps = {c.axis: c for c in runner.compare_runs(conn, a, b)}
    assert comps["correctness"].result.p_value == pytest.approx(0.03125)
    assert comps["correctness"].verdict == "can't tell"


def test_regression_alert_fires_on_worse_edit(tmp_path):
    suite, key, conn = _setup(tmp_path)
    good = load_prompt(EX / "prompts" / "improved.txt")
    runner.run_prompt(conn, suite, good, MockProvider(key), 3)
    worse = Prompt(good.name, "Answer.\n\n{input}")  # same name, new text
    rid = runner.run_prompt(conn, suite, worse, MockProvider(key), 3)
    prev, alerts = runner.regression_alerts(conn, rid)
    assert prev is not None
    assert "correctness" in {a.axis for a in alerts}


def test_enhancer_finds_and_applies():
    base = "Answer the question.\n\n{input}"
    f = enhancer.analyze(base)
    ids = {x.id for x in f}
    assert {"role", "format", "uncertainty", "verify", "audience", "edge_cases"} <= ids
    new = enhancer.apply(base, f, {"role": "A", "uncertainty": "A"})
    assert new.startswith("You are a careful expert")
    assert new.index("I don't know") < new.index("{input}")
    assert "uncertainty" not in {x.id for x in enhancer.analyze(new)}


def test_history_hints_suggest_missing_helpful_line(tmp_path):
    suite, key, conn = _setup(tmp_path)
    runner.run_prompt(conn, suite, load_prompt(EX / "prompts" / "baseline.txt"), MockProvider(key), 3)
    runner.run_prompt(conn, suite, load_prompt(EX / "prompts" / "improved.txt"), MockProvider(key), 3)
    hints = history_hints.suggest_from_history(conn, suite.name, "Answer the question.\n\n{input}")
    lines = [h.options[0].add for h in hints]
    assert any("I don't know" in ln for ln in lines)
    assert all("correlational" in h.problem for h in hints)


def test_openai_request_shape(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    p = OpenAICompatibleProvider(model="m", base_url="http://localhost:8000/v1/")
    req = p.build_request("hi")
    assert req.full_url == "http://localhost:8000/v1/chat/completions"
    assert req.get_header("Authorization") == "Bearer sk-test"
    assert json.loads(req.data)["messages"][0]["content"] == "hi"


def test_openai_parses_response(monkeypatch):
    class FakeResp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self):
            return json.dumps({"choices": [{"message": {"content": "Canberra"}}],
                               "usage": {"prompt_tokens": 7, "completion_tokens": 1}}).encode()
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout: FakeResp())
    suite = load_suite(EX / "suite.yaml")
    c = OpenAICompatibleProvider(model="m", base_url="http://x/v1").complete("q", suite.cases[0], 0)
    assert c.text == "Canberra" and c.completion_tokens == 1


def test_cli_demo_runs(tmp_path, capsys):
    cli.main(["demo", "--db", str(tmp_path / "demo.db")])
    out = capsys.readouterr().out
    assert "OBSERVED" in out and "PROXY" in out and "NOT model internals" in out
    assert "REGRESSION" in out


def test_cli_keys_never_prints_values(monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "value-never-display-123")
    cli.main(["keys"])
    output = capsys.readouterr().out
    assert "OPENAI_API_KEY" in output
    assert "value-never-display-123" not in output


def test_cli_plan_requires_a_sd_or_two_runs(tmp_path):
    with pytest.raises(SystemExit, match="give --sd"):
        cli.main(["plan", "--delta", "0.1", "--db", str(tmp_path / "missing.db")])


def test_cli_compare_json(tmp_path, capsys):
    cli.main(["compare", "--suite", str(EX / "suite.yaml"), "--a", str(EX / "prompts" / "baseline.txt"),
              "--b", str(EX / "prompts" / "improved.txt"), "--db", str(tmp_path / "c.db"), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert {a["provenance"] for a in data["axes"]} == {"observed", "proxy", "provider"}
