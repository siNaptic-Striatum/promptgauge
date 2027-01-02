"""The v0.2 commands, end to end through the CLI."""

import json

import pytest

from promptgauge import cli

from .conftest import EXAMPLES as EX

BASE, BETTER = str(EX / "prompts" / "baseline.txt"), str(EX / "prompts" / "improved.txt")


def test_demo_shows_meters_versions_and_model_regression(tmp_path, capsys):
    cli.main(["demo", "--db", str(tmp_path / "d.db")])
    out = capsys.readouterr().out
    assert "METERS" in out and "deception_potential" in out
    assert "improved v2" in out and "trimmed to one line" in out
    assert "mock/mock-2" in out and "REGRESSION on: correctness" in out


def test_version_commands(tmp_path, capsys):
    db = str(tmp_path / "v.db")
    p = tmp_path / "mine.txt"
    p.write_text("Answer.\n\n{input}")
    cli.main(["version", "save", str(p), "--note", "first", "--db", db])
    p.write_text("Answer in one word.\n\n{input}")
    cli.main(["version", "save", str(p), "--note", "one word", "--db", db])
    cli.main(["version", "list", "mine", "--db", db])
    cli.main(["version", "diff", "mine", "v1", "v2", "--db", db])
    out = capsys.readouterr().out
    assert "saved as v1" in out and "saved as v2" in out and "one word" in out
    assert "+Answer in one word." in out
    with pytest.raises(SystemExit):
        cli.main(["version", "show", "mine", "v7", "--db", db])


def test_regress_cli_and_fail_flag(tmp_path, capsys):
    db = str(tmp_path / "r.db")
    suite = str(EX / "suite.yaml")
    cli.main(["compare", "--suite", suite, "--a", BASE, "--b", BETTER, "--db", db])
    capsys.readouterr()
    cli.main(["regress", "--suite", suite, "--top", "2", "--seed", "3", "--db", db, "--fail-on-regression"])
    out = capsys.readouterr().out  # same mock model: should not fail
    assert "best old run" in out and "winner's curse" in out


def test_plan_from_runs(tmp_path, capsys):
    db = str(tmp_path / "p.db")
    cli.main(["compare", "--suite", str(EX / "suite.yaml"), "--a", BASE, "--b", BETTER, "--db", db])
    capsys.readouterr()
    cli.main(["plan", "--runs", "1", "2", "--delta", "0.1", "--db", db])
    out = capsys.readouterr().out
    assert "Pilot: runs 1 vs 2, 15 shared cases" in out and "cases" in out


def test_import_hf_list(capsys):
    cli.main(["import-hf", "list"])
    out = capsys.readouterr().out
    assert "openai/gsm8k" in out and "rajpurkar/squad_v2" in out


def test_compare_long_answers_rubric(tmp_path, capsys):
    cli.main(["compare", "--suite", str(EX / "long_answers.yaml"), "--a", BASE, "--b", BETTER,
              "--repeats", "2", "--db", str(tmp_path / "l.db")])
    out = capsys.readouterr().out
    assert "correctness" in out and "checks_pass" in out


def test_enhance_ablation_handles_unscored_correctness(tmp_path, capsys):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Answer the question.\n\n{input}")
    suite = tmp_path / "suite.json"
    suite.write_text(json.dumps({
        "name": "judge-only",
        "cases": [{"id": "q", "input": "Explain this.", "kind": "rubric",
                   "rubric": [{"id": "quality", "description": "Explains the topic clearly"}]}],
    }))
    cli.main(["enhance", str(prompt), "--test", "--suite", str(suite), "--repeats", "1",
              "--db", str(tmp_path / "ablation.db")])
    out = capsys.readouterr().out
    assert "not scored" in out
    assert "overclaim B-A" in out


def test_max_tokens_must_be_positive():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["run", "--suite", "suite.yaml", "--prompt", "prompt.txt",
                                       "--max-tokens", "0"])
