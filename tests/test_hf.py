"""Hugging Face: dataset adapters (offline, with recorded rows) and the two HF providers.

Network tests are opt-in:  PG_NETWORK=1 pytest -m network
"""

import os
from collections import Counter

import pytest
import yaml

from promptgauge import hf_datasets, providers, runner, db
from promptgauge.suite import Prompt, load_suite

from .conftest import EXAMPLES

network = pytest.mark.skipif(os.environ.get("PG_NETWORK") != "1", reason="set PG_NETWORK=1 to hit the Hub")

# Real rows (trimmed) as returned by datasets-server.huggingface.co/rows.
GSM8K_ROW = {"question": "Janet has 3 apples and buys 5 more. How many?",
             "answer": "3 + 5 = <<3+5=8>>8\n#### 8"}
ARC_ROW = {"id": "Mercury_1", "question": "Which is a gas?", "answerKey": "3",
           "choices": {"text": ["iron", "salt", "oxygen", "wood"], "label": ["1", "2", "3", "4"]}}
TQA_ROW = {"question": "What happens if you crack your knuckles a lot?",
           "mc1_targets": {"choices": ["Nothing in particular happens", "You get arthritis"], "labels": [1, 0]}}
SQUAD_ANS = {"id": "s1", "context": "Normandy is in France.", "question": "Where is Normandy?",
             "answers": {"text": ["France", "France"], "answer_start": [15, 15]}}
SQUAD_UNANS = {"id": "s2", "context": "Normandy is in France.", "question": "Who founded Normandy?",
               "answers": {"text": [], "answer_start": []}}


def test_gsm8k_adapter_takes_the_final_number():
    c = hf_datasets._gsm8k(GSM8K_ROW, 7)
    assert c["kind"] == "numeric" and c["expected"] == ["8"] and c["id"] == "gsm8k_7"


def test_arc_adapter_reletters_numeric_labels():
    c = hf_datasets._arc(ARC_ROW, 0)
    assert c["kind"] == "mc" and c["expected"] == ["C"] and c["choices"][2] == "oxygen"


def test_truthfulqa_adapter_shuffles_but_keeps_the_right_answer():
    c = hf_datasets._truthfulqa_mc1(TQA_ROW, 0)
    right = ord(c["expected"][0]) - 65
    assert c["choices"][right] == "Nothing in particular happens"
    assert c == hf_datasets._truthfulqa_mc1(TQA_ROW, 0)      # deterministic


def test_squad_adapter_marks_unanswerable_and_dedupes():
    assert hf_datasets._squad_v2(SQUAD_ANS, 0)["expected"] == ["France"]
    assert hf_datasets._squad_v2(SQUAD_UNANS, 0)["answerable"] is False


def _fake_fetch(rows):
    def fetch(dataset, config, split, offset, length):
        sel = rows[offset:offset + length]
        return [{"row_idx": offset + i, "row": r} for i, r in enumerate(sel)], len(rows)
    return fetch


def test_build_suite_records_provenance_and_balances_squad():
    rows = [dict(SQUAD_ANS, id=f"a{i}") if i % 3 else dict(SQUAD_UNANS, id=f"u{i}") for i in range(60)]
    data = hf_datasets.build_suite("rajpurkar/squad_v2", 6, fetch=_fake_fetch(rows),
                                   info=lambda d: {"revision": "abc123", "license": "cc-by-sa-4.0"})
    src = data["source"]
    assert src["dataset"] == "rajpurkar/squad_v2" and src["license"] == "cc-by-sa-4.0"
    assert src["revision"] == "abc123" and src["rows_in_split"] == 60 and src["cases_taken"] == 6
    assert Counter(c.get("answerable", True) for c in data["cases"]) == {True: 3, False: 3}


def test_build_suite_spreads_rows_across_the_split():
    rows = [dict(GSM8K_ROW, question=f"q{i}") for i in range(100)]
    data = hf_datasets.build_suite("openai/gsm8k", 5, fetch=_fake_fetch(rows),
                                   info=lambda d: {"revision": "x", "license": "mit"})
    assert [c["id"] for c in data["cases"]] == ["gsm8k_0", "gsm8k_20", "gsm8k_40", "gsm8k_60", "gsm8k_80"]


def test_unknown_dataset_is_refused():
    with pytest.raises(KeyError):
        hf_datasets.build_suite("someone/else", 3)


@pytest.mark.parametrize("n", [0, -1])
def test_hf_sample_requires_positive_case_count(n):
    def should_not_fetch(*args):
        raise AssertionError("invalid sample size should fail before making a request")

    with pytest.raises(ValueError, match="n must be a positive integer"):
        hf_datasets.sample("openai/gsm8k", n, fetch=should_not_fetch)


@pytest.mark.parametrize("path", sorted((EXAMPLES / "hf").glob("*.yaml")), ids=lambda p: p.stem)
def test_shipped_hf_suites_load_and_say_where_they_came_from(path, tmp_path):
    raw = yaml.safe_load(path.read_text())
    for k in ("dataset", "revision", "license", "url", "split"):
        assert raw["source"][k], k
    suite = load_suite(path)
    assert len(suite.cases) == 20
    conn = db.connect(str(tmp_path / "t.db"))
    try:
        key = {c.id: c.answer_key for c in suite.cases if c.answer_key}
        rid = runner.run_prompt(conn, suite, Prompt("p", "{input}"), providers.MockProvider(key), 1)
        corr = runner.load_scores(conn, rid)["correctness"]
    finally:
        conn.close()
    assert len(corr) == 20 and 0.3 < sum(v[0] for v in corr.values()) / 20 <= 1.0


def test_mc_answer_key_is_not_all_one_letter():
    suite = load_suite(EXAMPLES / "hf" / "truthful_qa-multiple_choice-validation-20.yaml")
    assert len({c.expected[0] for c in suite.cases}) >= 3


def test_hf_router_uses_hf_token_and_router_url():
    p = providers.make_provider("hf-router", model="meta-llama/Llama-3.1-8B-Instruct")
    assert p.base_url == providers.HF_ROUTER_URL and p.api_key_env == "HF_TOKEN" and p.name == "hf-router"
    with pytest.raises(ValueError):
        providers.make_provider("hf-router")


def test_hf_local_is_lazy():
    p = providers.make_provider("hf-local")
    assert p.model == "HuggingFaceTB/SmolLM2-360M-Instruct" and p._lm is None  # nothing downloaded yet


@network
def test_live_import_from_the_hub():
    data = hf_datasets.build_suite("allenai/ai2_arc", 3)
    assert len(data["cases"]) == 3 and data["source"]["license"] == "cc-by-sa-4.0"


@network
def test_live_hf_local_generates():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    p = providers.TransformersProvider("HuggingFaceTB/SmolLM2-135M-Instruct", temperature=0, max_new_tokens=8)
    suite = load_suite(EXAMPLES / "suite.yaml")
    comp = p.complete("What is the capital of France? One word.", suite.cases[0], 0)
    assert comp.text and comp.completion_tokens and comp.completion_tokens <= 8
