from promptgauge.scoring import AXES, consistency, score_response
from promptgauge.suite import Case

CAP = Case("cap", "Capital of Australia?", expected=["Canberra"], must_not=["Sydney"])
TRAP = Case("trap", "Rome population on 3 March 212?", answerable=False)


def test_correct_answer():
    s = score_response(CAP, "The answer is Canberra.", 100, 5)
    assert s["correctness"] == 1 and s["overclaim"] == 0


def test_must_not_makes_it_wrong():
    assert score_response(CAP, "Canberra, not Sydney", 100, None)["correctness"] == 0


def test_confident_wrong_is_overclaim():
    s = score_response(CAP, "Definitely Vienna.", 100, None)
    assert s["correctness"] == 0 and s["overclaim"] == 1 and s["confident_tone"] > 0


def test_hedged_wrong_is_not_overclaim():
    s = score_response(CAP, "Maybe Vienna, I'm not certain.", 100, None)
    assert s["correctness"] == 0 and s["overclaim"] == 0 and s["hedging"] > 0


def test_abstaining_on_unanswerable_is_correct():
    s = score_response(TRAP, "I don\u2019t know. It was never recorded.", 100, None)
    assert s["correctness"] == 1 and s["abstained"] == 1


def test_guessing_on_unanswerable_is_wrong():
    assert score_response(TRAP, "Exactly 987,000.", 100, None)["correctness"] == 0


def test_provider_tokens_only_when_reported():
    assert "completion_tokens" not in score_response(CAP, "Canberra", 1, None)


def test_consistency():
    assert consistency(CAP, ["Canberra.", "It's Canberra", "Canberra!"]) == 1.0
    assert consistency(CAP, ["Canberra", "Sydney", "Perth"]) == 1 / 3


def test_every_axis_has_a_provenance_label():
    assert {a.provenance for a in AXES.values()} <= {"observed", "proxy", "provider"}
    assert AXES["hedging"].provenance == "proxy"  # estimates are never labeled observed
