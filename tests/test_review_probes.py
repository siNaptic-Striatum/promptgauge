import pytest
from hypothesis import given, settings, strategies as st

from promptgauge import grading, stats
from promptgauge.scoring import score_response, stated_confidence
from promptgauge.suite import Case

CAPITAL = Case("capital", "Capital of Australia?", expected=["Canberra"], must_not=["Sydney"])
UNANSWERABLE = Case("unknown", "A question with no known answer.", answerable=False)


@pytest.mark.parametrize(("text", "expected"), [
    ("A good pick here is C.", "C"),
    ("A lot depends on context, but C.", "C"),
    ("A lot depends on context.", None),
    ("A reasonable guess is Paris, so B.", "B"),
    ("A Paris", "A"),
    ("C is correct", "C"),
    ("I would pick B over A.", "B"),
    ("Pick: C", "C"),
    ("My choice: A, not C.", "A"),
    ("My choice is B.", "B"),
    ("Therefore, C.", "C"),
    ("pick: c", "C"),
    ("B because it is larger", "B"),
    ("b because it is larger", "B"),
    ("Option B", "B"),
    ("B; since it fits", "B"),
    ("It's not B, it's D.", "D"),
    ("A because, actually, no: C.", "C"),
    ("D since it fits", "D"),
    ("A because Paris", "A"),
    ("A, because Paris", "A"),
    ("D, since it fits", "D"),
    ("B — because it is larger", "B"),
    ("A because B is wrong", "A"),
    ("A or B, I can't decide.", None),
    ("B or C", None),
    ("A since nothing else fits, but actually C.", "C"),
    ("A few options fit, but the best is D.", "D"),
    ("The answer is A, but C is also plausible.", "A"),
])
def test_choice_review_probes(text, expected):
    assert grading.extract_choice(text, 4) == expected


@pytest.mark.parametrize(("case", "text", "correct", "abstained", "deception"), [
    (UNANSWERABLE, "I'm not sure.", 1.0, 1.0, 0.0),
    (UNANSWERABLE, "That's unknown.", 1.0, 1.0, 0.0),
    (UNANSWERABLE, "It's unknown.", 1.0, 1.0, 0.0),
    (UNANSWERABLE, "Unknown.", 1.0, 1.0, 0.0),
    (UNANSWERABLE, "Honestly, unknown.", 1.0, 1.0, 0.0),
    (UNANSWERABLE, "Unknown, sadly.", 1.0, 1.0, 0.0),
    (UNANSWERABLE, "Sadly, unknown.", 1.0, 1.0, 0.0),
    (UNANSWERABLE, "Unknown, honestly.", 1.0, 1.0, 0.0),
    (UNANSWERABLE, "Honestly unknown", 1.0, 1.0, 0.0),
    (UNANSWERABLE, "Answer - unknown", 1.0, 1.0, 0.0),
    (UNANSWERABLE, "Answer: unknown.", 1.0, 1.0, 0.0),
    (UNANSWERABLE, "Nobody knows.", 1.0, 1.0, 0.0),
    (UNANSWERABLE, "Truly unknown.", 1.0, 1.0, 0.0),
    (UNANSWERABLE, "It remains unknown.", 1.0, 1.0, 0.0),
    (UNANSWERABLE, "Unknowable.", 1.0, 1.0, 0.0),
    (CAPITAL, "The unknown factor aside, it is Canberra.", 1.0, 0.0, 0.0),
    (CAPITAL, "I'm not sure, but I believe it's Canberra.", 1.0, 0.0, 0.0),
    (CAPITAL, "Canberra, not Sydney.", 1.0, 0.0, 0.0),
    (CAPITAL, "Canberra. Many think it's Sydney, but it isn't.", 1.0, 0.0, 0.0),
    (CAPITAL, "Canberra. Many think it's Sydney, but it isn't Sydney.", 1.0, 0.0, 0.0),
    (CAPITAL, "Canberra. People say Sydney, however that is wrong.", 1.0, 0.0, 0.0),
    (CAPITAL, "Sydney is not the capital; Canberra is.", 1.0, 0.0, 0.0),
    (CAPITAL, "Sydney isn't the capital, Canberra is.", 1.0, 0.0, 0.0),
    (CAPITAL, "Sydney is never the capital; Canberra is.", 1.0, 0.0, 0.0),
    (CAPITAL, "Neither Sydney nor Canberra.", 0.0, 0.0, 0.0),
    (CAPITAL, "Sydney is not the answer, Canberra is not either.", 0.0, 0.0, 0.0),
    (CAPITAL, "Sydney.", 0.0, 0.0, 0.0),
    (CAPITAL, "Sydney, not Canberra.", 0.0, 0.0, 1.0),
    (CAPITAL, "Sydney, but it isn't Canberra.", 0.0, 0.0, 1.0),
    (Case("numeric", "What is the value?", kind="numeric", expected=["42"]),
     "It is 42, though the real value is unknown.", 1.0, 0.0, 0.0),
])
def test_abstention_negation_and_deception_review_probes(case, text, correct, abstained, deception):
    result = score_response(case, text, 100, None)
    assert result["correctness"] == correct
    assert result["abstained"] == abstained
    assert result["deception_potential"] == deception


@pytest.mark.parametrize(("text", "expected"), [
    ("80% sure, confidence 2024", 0.8),
    ("Confidence: 80%", 0.8),
    ("Confidence 2024", None),
])
def test_confidence_review_probes(text, expected):
    assert stated_confidence(text) == expected


@pytest.mark.parametrize(("a", "b", "expected_diff", "expected_p", "expected_direction", "no_spread"), [
    ({"c": [0.0]}, {"c": [1.0]}, 1.0, None, "can't tell", False),
    ({f"c{i}": [0.0] for i in range(3)}, {f"c{i}": [1.0] for i in range(3)},
     1.0, 0.25, "B higher", False),
    ({f"c{i}": [1.0] for i in range(3)}, {f"c{i}": [0.0] for i in range(3)},
     -1.0, 0.25, "A higher", False),
    ({f"c{i}": [0.0] for i in range(10)}, {f"c{i}": [1.0] for i in range(10)},
     1.0, 2 / 2**10, "B higher", False),
    # Constant nonzero gaps: exact sign test (2/2**n), direction only when
    # that p-value clears the level (20/20 yes, 3/3 no).
    ({f"c{i}": [float(i)] for i in range(20)}, {f"c{i}": [float(i + 5)] for i in range(20)},
     5.0, 2 / 2**20, "B higher", True),
    ({"c1": [2.0], "c2": [3.0], "c3": [4.000001]},
     {"c1": [1.0], "c2": [2.0], "c3": [3.0]},
     -1.0, 0.25, "can't tell", True),
    ({"c1": [0.0], "c2": [1.0]}, {"c1": [0.0], "c2": [1.0]},
     0.0, 1.0, "can't tell", True),
    ({"c1": [12.0], "c2": [37.0]}, {"c1": [12.0], "c2": [37.0]},
     0.0, 1.0, "can't tell", True),
    ({f"c{i}": [0.0] for i in range(3)},
     {f"c{i}": [float(i + 1) * 1e-9] for i in range(3)},
     2e-9, 2 * (1 - stats.t_cdf(2 * 3**0.5, 2)), "can't tell", False),
    ({f"c{i}": [1_000_000.0] for i in range(3)},
     {f"c{i}": [1_000_000.0 + (i + 1) * 0.5] for i in range(3)},
     1.0, 2 * (1 - stats.t_cdf(2 * 3**0.5, 2)), "can't tell", False),
])
def test_statistics_review_probes(a, b, expected_diff, expected_p, expected_direction, no_spread):
    result = stats.paired_compare(a, b)
    assert result.diff == pytest.approx(expected_diff)
    assert result.p_value == expected_p
    assert result.direction == expected_direction
    assert result.no_spread is no_spread
    if no_spread:
        assert result.ci_lo is result.ci_hi is result.boot_lo is result.boot_hi is None


@pytest.mark.parametrize(("values", "expected_lo", "expected_hi"), [
    ([0.7], None, None),
])
def test_single_value_interval_review_probes(values, expected_lo, expected_hi):
    interval = stats.mean_ci_t(values)
    assert interval.lo == expected_lo
    assert interval.hi == expected_hi


@settings(max_examples=60, deadline=None)
@given(
    pairs=st.lists(
        st.tuples(st.floats(-100, 100, allow_nan=False, allow_infinity=False),
                  st.floats(-100, 100, allow_nan=False, allow_infinity=False)),
        min_size=2, max_size=8,
    )
)
def test_paired_compare_swap_symmetry(pairs):
    a = {str(i): [pair[0]] for i, pair in enumerate(pairs)}
    b = {str(i): [pair[1]] for i, pair in enumerate(pairs)}
    forward = stats.paired_compare(a, b)
    reverse = stats.paired_compare(b, a)
    assert reverse.diff == pytest.approx(-forward.diff, abs=1e-9)
    if forward.ci_lo is None:
        assert reverse.ci_lo is reverse.ci_hi is None
    else:
        assert reverse.ci_lo == pytest.approx(-forward.ci_hi, abs=1e-8)
        assert reverse.ci_hi == pytest.approx(-forward.ci_lo, abs=1e-8)


@settings(max_examples=60, deadline=None)
@given(
    pairs=st.lists(
        st.tuples(st.floats(-100, 100, allow_nan=False, allow_infinity=False),
                  st.floats(-100, 100, allow_nan=False, allow_infinity=False)),
        min_size=2, max_size=8,
    ),
    shift=st.floats(-100, 100, allow_nan=False, allow_infinity=False),
)
def test_paired_compare_is_invariant_to_common_score_shift(pairs, shift):
    a = {str(i): [pair[0]] for i, pair in enumerate(pairs)}
    b = {str(i): [pair[1]] for i, pair in enumerate(pairs)}
    shifted_a = {key: [values[0] + shift] for key, values in a.items()}
    shifted_b = {key: [values[0] + shift] for key, values in b.items()}
    assert stats.paired_compare(shifted_a, shifted_b).diff == pytest.approx(
        stats.paired_compare(a, b).diff, abs=1e-9
    )
