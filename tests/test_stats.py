"""Check the hand-written statistics against known textbook values."""

import math
from fractions import Fraction

import pytest

from promptgauge import stats


def test_t_ppf_matches_tables():
    # Standard t-table values.
    assert stats.t_ppf(0.975, 9) == pytest.approx(2.262, abs=1e-3)
    assert stats.t_ppf(0.975, 14) == pytest.approx(2.145, abs=1e-3)
    assert stats.t_ppf(0.975, 1000) == pytest.approx(1.962, abs=1e-3)


def test_t_cdf_symmetry():
    assert stats.t_cdf(0.0, 5) == pytest.approx(0.5)
    assert stats.t_cdf(1.3, 7) + stats.t_cdf(-1.3, 7) == pytest.approx(1.0)


def test_wilson_known_value():
    # 8 of 10: Wilson 95% interval is about [0.490, 0.943].
    w = stats.wilson_ci(8, 10)
    assert w.lo == pytest.approx(0.490, abs=2e-3)
    assert w.hi == pytest.approx(0.943, abs=2e-3)


def test_wilson_stays_in_bounds_at_extremes():
    assert stats.wilson_ci(0, 5).lo == pytest.approx(0.0, abs=1e-12)
    assert stats.wilson_ci(5, 5).hi == pytest.approx(1.0, abs=1e-12)
    assert stats.wilson_ci(5, 5).lo > 0.4


def test_bootstrap_contains_mean():
    vals = [0.1, 0.4, 0.35, 0.8, 0.5, 0.45, 0.6]
    b = stats.bootstrap_ci(vals, seed=1)
    assert b.lo < sum(vals) / len(vals) < b.hi


def test_paired_detects_clear_improvement():
    a = {f"c{i}": [0.0, 0.0, 0.0] for i in range(12)}
    b = {f"c{i}": [1.0, 1.0, 0.0] if i % 4 else [1.0, 1.0, 1.0] for i in range(12)}
    r = stats.paired_compare(a, b)
    assert r.direction == "B higher"
    assert r.ci_lo > 0 and r.p_value < 0.001


def test_paired_identical_is_cant_tell():
    a = {f"c{i}": [float(i % 2)] * 3 for i in range(10)}
    r = stats.paired_compare(a, dict(a))
    assert r.diff == 0 and r.direction == "can't tell"


def test_paired_uses_only_shared_cases():
    a = {"x": [1.0], "y": [0.0], "only_a": [1.0]}
    b = {"x": [1.0], "y": [1.0], "only_b": [0.0]}
    assert stats.paired_compare(a, b).n_cases == 2


def test_single_case_comparison_cannot_estimate_uncertainty():
    r = stats.paired_compare({"only": [0.0]}, {"only": [1.0]})
    assert r.n_cases == 1 and r.diff == 1.0
    assert r.direction == "can't tell"
    assert r.ci_lo is r.ci_hi is r.boot_lo is r.boot_hi is None
    assert r.p_value is None


def test_binary_flips_with_nonzero_spread_use_exact_mcnemar():
    a = {f"c{i}": [0.0] for i in range(4)}
    b = {f"c{i}": [float(i < 3)] for i in range(4)}
    r = stats.paired_compare(a, b)
    assert r.p_value == pytest.approx(0.25)
    assert r.no_spread is False
    assert r.ci_lo is not None and r.ci_lo > 0
    assert r.ci_hi == pytest.approx(0.9544, abs=1e-3)


def test_downward_binary_flips_with_nonzero_spread_use_exact_mcnemar():
    a = {f"c{i}": [1.0] for i in range(4)}
    b = {f"c{i}": [float(i == 3)] for i in range(4)}
    r = stats.paired_compare(a, b)
    assert r.p_value == pytest.approx(0.25)
    assert r.no_spread is False
    assert r.direction == "A higher"
    assert r.ci_lo == pytest.approx(-0.9544, abs=1e-3)
    assert r.ci_hi is not None and -1.0 < r.ci_hi < 0


@pytest.mark.parametrize(("n", "expected_p"), [(3, 0.25), (10, 2 / 2**10)])
def test_all_flip_binary_pairs_use_exact_mcnemar(n, expected_p):
    a = {f"c{i}": [0.0] for i in range(n)}
    b = {f"c{i}": [1.0] for i in range(n)}
    r = stats.paired_compare(a, b)
    assert r.direction == "B higher"
    assert r.p_value == pytest.approx(expected_p)
    assert r.no_spread is False
    if n == 3:
        assert r.ci_lo == pytest.approx(0.21, abs=0.02)
        assert r.ci_hi == pytest.approx(1.0)


def test_two_case_single_binary_flip_has_no_degenerate_dz_interval():
    r = stats.paired_compare({"a": [0.0], "b": [0.0]}, {"a": [1.0], "b": [0.0]})
    assert r.effect_size == pytest.approx(1 / math.sqrt(2))
    assert r.effect_size_lo is None and r.effect_size_hi is None


@pytest.mark.parametrize("gap", [1e-300, 5e-324])
def test_tiny_numeric_gaps_that_underflow_sd_do_not_divide_by_zero(gap):
    a = {"c0": [0.0], "c1": [0.0]}
    b = {"c0": [0.0], "c1": [gap]}
    r = stats.paired_compare(a, b)
    assert math.isfinite(r.diff)
    assert r.p_value is None or math.isfinite(r.p_value)


@pytest.mark.parametrize("tiny_sd", [5e-324, 6e-309])
def test_nonfinite_effect_size_or_t_stat_is_not_estimable(monkeypatch, tiny_sd):
    # A subnormal/tiny sd relative to the estimate makes effect_size overflow
    # to inf (5e-324) or leaves it finite (~1.67e308) while t_stat, scaled by
    # sqrt(n), overflows (6e-309).
    # Either way the result must be an explicit can't-tell, not inf/nan.
    monkeypatch.setattr(stats.statistics, "stdev", lambda values: tiny_sd)
    a = {"c0": [0.0], "c1": [0.0], "c2": [0.0]}
    b = {"c0": [1.0], "c1": [1.2], "c2": [0.8]}
    r = stats.paired_compare(a, b)
    assert r.diff == pytest.approx(1.0)
    assert r.direction == "can't tell"
    assert r.no_spread is True
    assert r.p_value is None
    assert r.ci_lo is r.ci_hi is r.boot_lo is r.boot_hi is None
    assert r.ci_method is None
    assert r.effect_size is None
    assert r.effect_size_lo is None and r.effect_size_hi is None


def test_unchanged_binary_pairs_keep_p_one_and_no_spread():
    a = {f"c{i}": [float(i % 2)] for i in range(10)}
    r = stats.paired_compare(a, dict(a))
    assert r.p_value == 1.0
    assert r.no_spread is True
    assert r.direction == "can't tell"


def test_large_raw_scores_use_the_paired_gap_scale():
    a = {f"c{i}": [1_000_000.0] for i in range(3)}
    b = {f"c{i}": [1_000_000.0 + (i + 1) * 0.5] for i in range(3)}
    r = stats.paired_compare(a, b)
    assert r.no_spread is False
    assert r.ci_lo is not None and r.ci_hi is not None
    assert r.p_value == pytest.approx(0.074, abs=0.001)


def test_binary_shortcut_requires_binary_scores_not_unit_differences():
    a = {"c1": [100.0], "c2": [200.0], "c3": [300.0]}
    b = {"c1": [101.0], "c2": [201.0], "c3": [301.0]}
    r = stats.paired_compare(a, b)
    assert r.mean_a == pytest.approx(200.0)
    assert r.mean_b == pytest.approx(201.0)
    assert r.diff == pytest.approx(1.0)
    # Not binary, so no McNemar/Newcombe; the constant gap gets a sign test
    # (3/3 same sign -> p = 2/2**3, not significant at 95%).
    assert r.p_value == pytest.approx(2 / 2**3)
    assert r.ci_lo is r.ci_hi is r.boot_lo is r.boot_hi is None
    assert r.ci_method is None
    assert r.direction == "can't tell"


def test_constant_nonbinary_differences_do_not_claim_zero_uncertainty():
    a = {"c1": [0.1], "c2": [0.2], "c3": [0.3]}
    b = {"c1": [0.2], "c2": [0.3], "c3": [0.4]}
    r = stats.paired_compare(a, b)
    assert r.diff == pytest.approx(0.1)
    assert r.p_value == pytest.approx(2 / 2**3)  # exact sign test, not a t-test
    assert r.ci_lo is r.ci_hi is r.boot_lo is r.boot_hi is None
    assert r.effect_size is None  # dz is undefined at zero spread, not infinite
    assert r.direction == "can't tell"
    assert r.no_spread is True


def test_pairing_beats_unpaired_when_cases_differ_in_difficulty():
    # Case difficulty varies a lot, but B is consistently about +0.1 on every case.
    a = {f"c{i}": [i / 20] for i in range(15)}
    b = {f"c{i}": [i / 20 + 0.1 + (i % 4) * 0.005] for i in range(15)}
    r = stats.paired_compare(a, b)
    assert r.direction == "B higher"  # unpaired intervals would overlap heavily


def test_identical_numeric_scores_match_binary_no_change_p_value():
    binary = stats.paired_compare({"a": [0.0], "b": [1.0]}, {"a": [0.0], "b": [1.0]})
    numeric = stats.paired_compare({"a": [12.0], "b": [37.0]}, {"a": [12.0], "b": [37.0]})
    assert binary.p_value == numeric.p_value == 1.0
    assert numeric.diff == 0
    assert numeric.no_spread is True


def test_required_cases_formula():
    # ((1.96 + 0.8416) * 0.3 / 0.1)^2 = 70.6 -> at least 71, t-correction adds a little
    n = stats.required_cases(0.3, 0.1)
    assert 71 <= n <= 75
    assert stats.required_cases(0.3, 0.2) < n  # bigger effect -> fewer cases


def test_mde_shrinks_with_n():
    assert stats.min_detectable_effect(0.3, 100) < stats.min_detectable_effect(0.3, 10)
    assert math.isinf(stats.min_detectable_effect(0.3, 1))


def test_holm_adjust():
    # p = [0.01, 0.04, 0.03], m = 3. Sorted: 0.01*3 = 0.03, 0.03*2 = 0.06, 0.04*1 = 0.04
    # -> made non-decreasing -> [0.03, 0.06, 0.06] in the original order.
    assert stats.holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm_adjust([0.9, 0.8]) == pytest.approx([1.0, 1.0])


def test_variance_split_advice():
    # Repeats agree perfectly, cases differ -> add cases.
    s = {"a": [1.0, 1.0, 1.0], "b": [0.0, 0.0, 0.0], "c": [1.0, 1.0, 1.0]}
    assert "add more cases" in stats.variance_split(s).advice
    # Repeats disagree, case means equal -> more repeats.
    s2 = {"a": [1.0, 0.0], "b": [0.0, 1.0]}
    assert "more repeats" in stats.variance_split(s2).advice


# --- audit regressions -------------------------------------------------------

def _exact_mcnemar_reference(a_only, b_only):
    """Exact rational reference: 2 * sum_{i<=min} C(m, i) / 2**m, capped at 1."""
    m, k = a_only + b_only, min(a_only, b_only)
    return min(1.0, float(Fraction(2 * sum(math.comb(m, i) for i in range(k + 1)), 2**m)))


@pytest.mark.parametrize(("a_only", "b_only"), [(400, 630), (0, 1030), (515, 515),
                                                (900, 1100), (850, 1150), (0, 2000), (1000, 1000)])
def test_mcnemar_exact_does_not_overflow_at_large_discordant_counts(a_only, b_only):
    # >= 1030 discordant pairs used to raise OverflowError converting
    # comb(m, m/2) to float. Compare against exact rational arithmetic.
    p = stats.mcnemar_exact(a_only, b_only)
    assert p == pytest.approx(_exact_mcnemar_reference(a_only, b_only), rel=1e-9)
    assert 0.0 <= p <= 1.0


def test_mcnemar_exact_small_counts_stay_exact():
    assert stats.mcnemar_exact(2, 12) == 2 * 106 / 16384
    assert stats.mcnemar_exact(0, 10) == 2 / 2**10


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("side", ["a", "b"])
def test_paired_compare_rejects_non_finite_scores(bad, side):
    good = {"c1": [0.0], "c2": [1.0]}
    poisoned = {"c1": [bad], "c2": [1.0]}
    a, b = (poisoned, good) if side == "a" else (good, poisoned)
    with pytest.raises(ValueError, match="non-finite score"):
        stats.paired_compare(a, b)


@pytest.mark.parametrize(("gap", "direction"), [(0.2, "B higher"), (-0.2, "A higher")])
def test_constant_nonzero_differences_use_exact_sign_test(gap, direction):
    a = {f"c{i}": [0.1 * i] for i in range(10)}
    b = {f"c{i}": [0.1 * i + gap] for i in range(10)}
    r = stats.paired_compare(a, b)
    assert r.diff == pytest.approx(gap)
    assert r.p_value == pytest.approx(2 / 2**10)
    assert r.direction == direction
    assert r.no_spread is True
    # Honest bounds/effect: no zero-width interval, dz undefined -> None.
    assert r.ci_lo is r.ci_hi is r.boot_lo is r.boot_hi is None
    assert r.ci_method is None
    assert r.effect_size is None and r.effect_size_lo is None and r.effect_size_hi is None
    assert r.sd_diff == 0.0


def test_t_ppf_extreme_quantile_df1_is_not_capped():
    # df=1 is Cauchy: t_ppf(p, 1) = tan(pi * (p - 1/2)); p=0.99995 -> ~6366.2,
    # far beyond the old +/-1000 bisection cap.
    expected = math.tan(math.pi * (0.99995 - 0.5))
    assert expected == pytest.approx(6366.2, abs=0.1)
    assert stats.t_ppf(0.99995, 1) == pytest.approx(expected, rel=1e-9)
    assert stats.t_ppf(0.00005, 1) == pytest.approx(-expected, rel=1e-9)


@pytest.mark.parametrize("level", [1.5, 0.0, 1.0, float("nan"), float("inf"), -0.5])
def test_confidence_level_is_validated_everywhere(level):
    a = {"c1": [0.0], "c2": [1.0]}
    b = {"c1": [1.0], "c2": [1.0]}
    calls = [
        lambda: stats.mean_ci_t([1.0, 2.0, 3.0], level),
        lambda: stats.wilson_ci(5, 10, level),
        lambda: stats.bootstrap_ci([1.0, 2.0, 3.0], level),
        lambda: stats.paired_compare(a, b, level=level),
        lambda: stats.paired_binary(a, b, level=level),
        lambda: stats.newcombe_paired(5, 2, 3, 0, level),
        lambda: stats.required_cases(0.3, 0.1, level=level),
        lambda: stats.min_detectable_effect(0.3, 10, level=level),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="confidence level"):
            call()


@pytest.mark.parametrize(("successes", "n"), [(5, 3), (-1, 10), (5, -3), (float("nan"), 10)])
def test_wilson_ci_rejects_out_of_range_counts(successes, n):
    with pytest.raises(ValueError, match="0 <= successes <= n"):
        stats.wilson_ci(successes, n)


def test_binary_interval_is_labeled_newcombe_not_t():
    a = {f"c{i}": [0.0] for i in range(10)}
    b = {f"c{i}": [1.0] for i in range(10)}
    r = stats.paired_compare(a, b)
    assert r.ci_method == "newcombe"
    assert (r.ci_lo, r.ci_hi) == stats.newcombe_paired(0, 0, 10, 0)
    # Deprecated aliases still read the same bounds for old callers.
    assert r.t_lo == r.ci_lo and r.t_hi == r.ci_hi


def test_numeric_interval_is_labeled_t():
    a = {f"c{i}": [0.0] for i in range(6)}
    b = {f"c{i}": [v] for i, v in enumerate([1, 1, 1, 1, 1, 2])}
    r = stats.paired_compare(a, b)
    assert r.ci_method == "t"
    assert r.ci_lo is not None and r.ci_hi is not None


def test_mcnemar_exact_large_discordant_counts_do_not_overflow():
    # The direct math.comb sum overflowed float conversion around 1000+
    # discordant pairs; the incomplete-beta form must stay finite and sane.
    p = stats.mcnemar_exact(900, 1100)
    assert 0.0 < p < 0.001
    assert stats.mcnemar_exact(5000, 5200) == pytest.approx(0.0488, abs=0.001)
    # Symmetry and agreement with the small-n exact values.
    assert stats.mcnemar_exact(1100, 900) == pytest.approx(p)
    assert stats.mcnemar_exact(0, 3) == pytest.approx(0.25)
    assert stats.mcnemar_exact(2, 8) == pytest.approx(0.109375)


def test_required_cases_rejects_unplannable_ratio():
    with pytest.raises(ValueError, match="too large"):
        stats.required_cases(1e308, 1e-308)
    with pytest.raises(ValueError, match="sd_diff"):
        stats.required_cases(-1.0, 0.1)
    with pytest.raises(ValueError, match="delta"):
        stats.required_cases(1.0, float("inf"))


def test_mcnemar_exact_huge_discordant_counts_stay_accurate():
    # The incomplete-beta continued fraction needs O(sqrt(n)) iterations
    # near the center; a fixed 300 cap gave p=0.98 here instead of ~0.9998.
    assert stats.mcnemar_exact(10**7, 10**7 + 2) == pytest.approx(0.99982, abs=1e-4)
    assert stats._binom_cdf(10**7, 2 * 10**7) == pytest.approx(0.5000892, abs=1e-6)


def test_required_cases_huge_ratio_returns_instead_of_hanging():
    # Regression: at sd/delta ~1e8 the t-corrected target used garbage
    # t_ppf values (df/(df+t^2) rounds to 1) and the increment-by-1 loop
    # never finished -- reachable from report/dashboard planning notes
    # with a tiny nonzero diff. The normal-approx answer must come back.
    n = stats.required_cases(1.0, 1e-8)
    assert n == pytest.approx(7.848879734349085e16, rel=1e-9)
    assert stats.required_cases(1e9, 1.0) == pytest.approx(7.84887973434915e18, rel=1e-9)
    # t quantiles at huge df approach the normal quantile, not garbage.
    assert stats.t_ppf(0.975, 10**18) == pytest.approx(1.959963984540054, abs=1e-9)


@pytest.mark.parametrize("scale", [3e154, 1e200, 1e-160, 1e-200])
def test_effect_size_bootstrap_is_scale_invariant(scale):
    # Regression: the two-pass fsum variance overflowed (crash) or
    # underflowed (silently None CI) at extreme scales, even though dz
    # is scale-invariant. Endpoints must match the unscaled run.
    base = [0.1, -0.2, 0.4, 0.3, -0.1, 0.2]
    a = {f"c{i}": [0.0] for i in range(6)}
    plain = stats.paired_compare(a, {f"c{i}": [v] for i, v in enumerate(base)}, seed=7)
    scaled = stats.paired_compare(a, {f"c{i}": [v * scale] for i, v in enumerate(base)}, seed=7)
    assert scaled.effect_size == pytest.approx(plain.effect_size, rel=1e-12)
    assert scaled.effect_size_lo == pytest.approx(plain.effect_size_lo, rel=1e-9)
    assert scaled.effect_size_hi == pytest.approx(plain.effect_size_hi, rel=1e-9)
    assert scaled.boot_lo == pytest.approx(plain.boot_lo * scale, rel=1e-9)
    assert scaled.boot_hi == pytest.approx(plain.boot_hi * scale, rel=1e-9)


def test_fused_bootstrap_matches_separate_calls_bit_exactly():
    # paired_compare fuses the mean and effect-size bootstraps over one
    # resample stream; endpoints must equal the separate public calls.
    for values in ([0.1, -0.2, 0.4, 0.3, -0.1, 0.2], [1.0, 0.0, 1.0, -1.0, 0.0]):
        boot = stats.bootstrap_ci(values, seed=7)
        eff = stats._bootstrap_effect_size_ci(values, 0.95, 2000, 7)
        fused = stats._bootstrap_mean_and_effect_ci(values, 0.95, 2000, 7)
        assert fused == (boot.lo, boot.hi, eff[0], eff[1])
