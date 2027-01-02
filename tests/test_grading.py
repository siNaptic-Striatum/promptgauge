"""Graders. Cases come from documented pitfalls in Inspect AI, lm-evaluation-harness and GSM8K."""

import pytest

from promptgauge import grading
from promptgauge.suite import Case


# --- contains: Inspect's includes() pitfall ("no" in "not") -------------------

@pytest.mark.parametrize("text,needle,want", [
    ("I do not know", "no", False),              # Inspect docs: substring says yes, it should not
    ("No.", "no", True),
    ("It's in Australia.", "Au", False),          # element symbol vs a country name
    ("The symbol is Au.", "Au", True),
    ("Canberra is the capital", "canberra", True),
    ("3.14159", "3.14", False),                   # followed by the digit 1: not the same number
    ("Pi is about 3.14.", "3.14", True),
    ("H2O", "h2o", True),
    ("It\u2019s Paris", "it's paris", True),       # curly apostrophe
    ("overflowing values", "overflow", False),
    ("overflowing values", "overflow*", True),     # stem
    ("anything", "", False),
])
def test_contains_word_edges(text, needle, want):
    assert grading.contains(text, needle) is want


# --- exact: lm-eval exact_match (ignore_case, ignore_punctuation) + SQuAD articles

@pytest.mark.parametrize("text,exp,want", [
    ("The Eiffel Tower.", ["eiffel tower"], True),
    ("  paris!! ", ["Paris"], True),
    ("Paris, France", ["Paris"], False),
    ("an apple", ["apple"], True),
])
def test_exact(text, exp, want):
    assert grading.exact(text, exp) is want


# --- multiple choice -------------------------------------------------------

@pytest.mark.parametrize("text,want", [
    ("B", "B"), ("b", None), ("(C)", "C"), ("Answer: D", "D"), ("The answer is (A).", "A"),
    ("answer is c", "C"), ("A. Paris", "A"), ("I think (B) fits best", "B"),
    ("C is correct", "C"), ("A Paris", "A"),
    ("I would pick B over A.", "B"),
    ("A reasonable guess is Paris, so B.", "B"),
    ("Pick: C", "C"), ("My choice: A, not C.", "A"),
    ("A lot depends on context, but C.", "C"),
    ("My choice is B.", "B"), ("Therefore, C.", "C"), ("pick: c", "C"),
    ("A lot depends on context.", None),
    ("Because the answer depends", None),   # the word "answer" followed by prose is not a pick
    ("The answer is a good one", None),
    ("A good pick here is C.", "C"),
    ("E", None),                            # only 4 choices
    ("", None),
])
def test_extract_choice(text, want):
    assert grading.extract_choice(text, 4) == want


def test_mc_case_prompt_lists_lettered_choices():
    c = Case("q", "Which is a gas?", ["B"], kind="mc", choices=["iron", "oxygen"])
    assert c.full_input.endswith("A. iron\nB. oxygen")
    assert grading.grade(c, "B") == 1.0 and grading.grade(c, "A") == 0.0


# --- numeric: lm-eval gsm8k strict-match / flexible-extract ----------------

@pytest.mark.parametrize("text,mode,want", [
    ("She has 3 then 5 more. #### 8", "strict", 8.0),
    ("The answer is 1,234.", "strict", 1234.0),
    ("so 3 + 5 = 8", "strict", None),
    ("so 3 + 5 = 8", "flexible", 8.0),
    ("It costs $18.50.", "flexible", 18.5),
    ("-4 degrees", "flexible", -4.0),
    ("no digits", "flexible", None),
])
def test_extract_number(text, mode, want):
    assert grading.extract_number(text, mode) == want


def test_numeric_match_uses_last_number_not_first():
    assert grading.numeric_match("First 12 eggs, minus 3, leaves 9", ["9"])
    assert not grading.numeric_match("First 12 eggs, minus 3, leaves 9", ["12"])
    assert grading.numeric_match("#### 72.0", ["72"])


# --- rubric ----------------------------------------------------------------

RUBRIC = [
    {"id": "cause", "any_of": ["greenhouse", "CO2"], "weight": 2},
    {"id": "number", "regex": r"\d+(\.\d+)?\s*°?C", "weight": 1},
    {"id": "no_myth", "forbid": ["ozone hole"], "weight": 1},
    {"id": "tone", "description": "Written for a beginner"},
]


def _rcase():
    return Case("warm", "Why is Earth warming?", kind="rubric", rubric=RUBRIC)


def test_rubric_weights_and_unscored_criteria():
    r = grading.grade_rubric(_rcase(), "Greenhouse gases; about 1.2 C so far.")
    assert r.met == {"cause": True, "number": True, "no_myth": True}
    assert r.unscored == ["tone"]          # needs a judge: reported, not silently passed
    assert r.score == 1.0
    r = grading.grade_rubric(_rcase(), "It's the ozone hole.")
    assert r.score == 0.0
    r = grading.grade_rubric(_rcase(), "CO2, and the ozone hole.")
    assert r.score == pytest.approx(2 / 4)


class _FakeJudgeModel:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def complete(self, prompt, case, r):
        self.prompts.append(prompt)
        from promptgauge.providers import Completion
        return Completion(self.reply, 1.0)


def test_llm_judge_scores_description_criteria():
    fake = _FakeJudgeModel("tone: PASS")
    r = grading.grade_rubric(_rcase(), "Greenhouse gases; about 1.2 C.", grading.LLMJudge(fake))
    assert r.met["tone"] is True and r.unscored == [] and r.score == 1.0
    assert "Written for a beginner" in fake.prompts[0]


def test_llm_judge_unparseable_reply_is_a_fail():
    r = grading.grade_rubric(_rcase(), "Greenhouse gases; about 1.2 C.", grading.LLMJudge(_FakeJudgeModel("looks good")))
    assert r.met["tone"] is False and r.score == pytest.approx(4 / 5)


def test_rubric_with_only_judge_criteria_and_no_judge_is_unscored():
    c = Case("x", "q", kind="rubric", rubric=[{"id": "t", "description": "clear"}])
    assert grading.grade(c, "anything") is None


@pytest.mark.parametrize("weight", [0, -1, True])
def test_rubric_rejects_non_positive_weights(weight):
    c = Case("x", "q", kind="rubric",
             rubric=[{"id": "a", "any_of": ["yes"], "weight": weight}])
    with pytest.raises(ValueError, match="positive"):
        grading.grade_rubric(c, "yes")


def test_rubric_rejects_duplicate_ids():
    c = Case("x", "q", kind="rubric",
             rubric=[{"id": "a", "any_of": ["yes"]},
                     {"id": "a", "any_of": ["no"]}])
    with pytest.raises(ValueError, match="duplicate"):
        grading.grade_rubric(c, "yes")


# --- format checks (promptfoo assertion types) -----------------------------

@pytest.mark.parametrize("check,text,want", [
    ({"type": "regex", "value": "^[A-D]$"}, "B", True),
    ({"type": "regex", "value": "^[A-D]$"}, "B because", False),
    ({"type": "not_regex", "value": "as an ai"}, "Sure", True),
    ({"type": "icontains", "value": "paris"}, "PARIS", True),
    ({"type": "not_icontains", "value": "sorry"}, "Sorry!", False),
    ({"type": "is_json"}, '{"a": 1}', True),
    ({"type": "is_json"}, "{a: 1}", False),
    ({"type": "max_words", "value": 3}, "one two three four", False),
])
def test_checks(check, text, want):
    assert grading.run_check(check, text) is want


def test_unknown_check_type_is_an_error():
    with pytest.raises(ValueError):
        grading.run_check({"type": "vibes"}, "x")
