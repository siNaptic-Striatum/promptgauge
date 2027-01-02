"""Statistics, written with the standard library only so every step is readable.

The key idea (from Evan Miller, "Adding Error Bars to Evals", 2024,
https://arxiv.org/abs/2411.00640): when two prompts answer the SAME cases,
compare them case by case (a paired difference), not by checking whether two
separate error bars overlap. Pairing removes the noise that comes from some
cases simply being harder than others, so you need far fewer cases.

Pipeline for one axis (say, correctness):

    raw scores      case -> [repeat1, repeat2, repeat3]       for A and for B
    per-case means  case -> mean over repeats                 (repeats are NOT independent samples)
    differences     d_i = meanB_i - meanA_i                  one number per case
    interval        mean(d) +/- t * sd(d)/sqrt(n)             and a bootstrap over cases as a check
    verdict         interval above 0 -> B higher; below 0 -> A higher; else can't tell
"""

from __future__ import annotations

import math
import random
import statistics
from functools import lru_cache
from dataclasses import dataclass
from statistics import NormalDist

_N = NormalDist()


# ---------------------------------------------------------------------------
# Student-t distribution (needed for small samples like n = 15 cases)
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Numerical Recipes, Lentz's method)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    # Convergence near x=0.5 needs O(sqrt(a+b)) iterations; a fixed cap
    # of 300 silently truncated the fraction for very large discordant
    # counts (McNemar p at 2e7 pairs was 0.98 instead of ~0.9998).
    maxit = max(300, int(2 * math.sqrt(a + b)) + 100)
    for m in range(1, maxit):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    ln_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    front = math.exp(ln_front)
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1 - x) / b


def t_cdf(t: float, df: float) -> float:
    """P(T <= t) for Student's t with df degrees of freedom."""
    x = df / (df + t * t)
    tail = 0.5 * _betainc(df / 2, 0.5, x)
    return 1 - tail if t > 0 else tail


def _validate_level(level: float) -> None:
    """A confidence level is a probability strictly between 0 and 1.

    Rejecting anything else up front (instead of letting each formula fail
    differently, or silently return a reversed/degenerate interval) keeps
    every public entry point honest about what it computed."""
    if not math.isfinite(level) or not 0.0 < level < 1.0:
        raise ValueError(f"confidence level must be finite and satisfy 0 < level < 1, got {level!r}")


@lru_cache(maxsize=None)
def t_ppf(p: float, df: float) -> float:
    """Inverse of t_cdf, found by bisection. t_ppf(0.975, 9) ~= 2.262.

    The bracket is expanded by doubling rather than capped: with df = 1 the
    0.99995 quantile is about 6366, far outside any fixed +/-1000 window."""
    if not math.isfinite(p) or not 0.0 < p < 1.0:
        raise ValueError(f"p must be finite and satisfy 0 < p < 1, got {p!r}")
    if not math.isfinite(df) or df <= 0:
        raise ValueError(f"df must be finite and > 0, got {df!r}")
    if df > 1e7:
        # t -> normal as df grows; beyond ~1e7 the difference is < 1e-6,
        # while df/(df + t*t) in t_cdf rounds to 1 and the bisection
        # returns garbage (t_ppf(0.975, 1e18) gave 8.0, not 1.96).
        return _N.inv_cdf(p)
    if p == 0.5:
        return 0.0
    lo, hi = (0.0, 1.0) if p > 0.5 else (-1.0, 0.0)
    # Double the outer end until it brackets p (t_cdf saturates to 0/1 in
    # floating point, so this terminates even for p extremely close to 0/1).
    while (t_cdf(hi, df) < p) if p > 0.5 else (t_cdf(lo, df) > p):
        if p > 0.5:
            hi *= 2
        else:
            lo *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------------------------------------------------------------------------
# Intervals for one group
# ---------------------------------------------------------------------------

@dataclass
class Interval:
    estimate: float
    lo: float | None
    hi: float | None
    n: int
    method: str


def _sample_mean_and_dz(sample: list[float], want_dz: bool = True) -> tuple[float, float | None]:
    """Mean and standardized mean (mean / sample sd) of one resample.

    dz is scale-invariant, but squaring deviations is not: at scales beyond
    ~1e154 the two-pass variance overflows (fsum raises), and below ~1e-154
    it underflows to 0, silently dropping the effect-size interval. The
    plain fsum path is used at ordinary scales (bit-identical to the
    statistics-based original); outside them the sample is normalized by
    its largest magnitude first, which leaves dz unchanged.
    """
    n = len(sample)
    scale = max(abs(x) for x in sample)
    if scale == 0:
        return 0.0, None
    if 1e-100 <= scale <= 1e100:
        mean = math.fsum(sample) / n
        if n < 3 or not want_dz:
            return mean, None
        var = math.fsum((x - mean) * (x - mean) for x in sample) / (n - 1)
        if var > 0 and math.isfinite(var):
            dz = mean / math.sqrt(var)
            return mean, dz if math.isfinite(dz) else None
        return mean, None
    scaled = [x / scale for x in sample]
    mean_scaled = math.fsum(scaled) / n
    mean = mean_scaled * scale
    if n < 3 or not want_dz:
        return mean, None
    var_scaled = math.fsum((x - mean_scaled) * (x - mean_scaled) for x in scaled) / (n - 1)
    if var_scaled > 0 and math.isfinite(var_scaled):
        dz = mean_scaled / math.sqrt(var_scaled)
        return mean, dz if math.isfinite(dz) else None
    return mean, None


def _safe_sd(values: list[float]) -> float:
    """Sample sd that survives extreme scales on every supported Python.

    statistics.stdev on 3.10 squares deviations in float and underflows
    to 0 below ~1e-154 (overflows above ~1e154), which silently zeroed
    or skewed effect sizes; 3.11+ handles it. Ordinary scales keep the
    exact statistics.stdev result; outside them, normalize first.
    """
    scale = max(abs(x) for x in values)
    if scale == 0 or 1e-100 <= scale <= 1e100:
        return statistics.stdev(values)
    scaled = [x / scale for x in values]
    mean = math.fsum(scaled) / len(scaled)
    var = math.fsum((x - mean) * (x - mean) for x in scaled) / (len(scaled) - 1)
    return scale * math.sqrt(var)


def mean_ci_t(values: list[float], level: float = 0.95) -> Interval:
    """Classic t interval for a mean: mean +/- t * sd / sqrt(n)."""
    _validate_level(level)
    n = len(values)
    m = _sample_mean_and_dz(values, want_dz=False)[0] if values else statistics.fmean(values)
    if n == 1:
        return Interval(m, None, None, n, "t")
    se = _safe_sd(values) / math.sqrt(n)
    t = t_ppf(1 - (1 - level) / 2, n - 1)
    return Interval(m, m - t * se, m + t * se, n, "t")


def wilson_ci(successes: float, n: int, level: float = 0.95) -> Interval:
    """Wilson score interval for a pass rate. Stays inside [0, 1] and behaves
    well for small n or rates near 0% / 100%, unlike mean +/- 1.96*se."""
    _validate_level(level)
    if not math.isfinite(successes) or not math.isfinite(n) or n < 0 or not 0 <= successes <= n:
        raise ValueError(f"wilson_ci requires 0 <= successes <= n, got successes={successes!r}, n={n!r}")
    if n == 0:
        return Interval(0.0, 0.0, 1.0, 0, "wilson")
    z = _N.inv_cdf(1 - (1 - level) / 2)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return Interval(p, max(0.0, centre - half), min(1.0, centre + half), n, "wilson")


def bootstrap_ci(values: list[float], level: float = 0.95, n_boot: int = 2000, seed: int = 0) -> Interval:
    """Percentile bootstrap for the mean: resample the values with replacement many
    times and read off the middle 95% of the resampled means."""
    _validate_level(level)
    n = len(values)
    m = _sample_mean_and_dz(values, want_dz=False)[0] if values else statistics.fmean(values)
    if n == 1:
        return Interval(m, None, None, n, "bootstrap")
    rng = random.Random(seed)
    # Same resamples rng.choices would draw (int(random()*n) indexing), but
    # fsum/n instead of statistics.fmean's exact-fraction arithmetic, which
    # dominated the runtime. Results agree to float rounding (~1e-16).
    means = sorted(_sample_mean_and_dz([values[int(rng.random() * n)] for _ in range(n)], want_dz=False)[0]
                   for _ in range(n_boot))
    a = (1 - level) / 2
    return Interval(m, means[int(a * n_boot)], means[min(n_boot - 1, int((1 - a) * n_boot))], n, "bootstrap")


# ---------------------------------------------------------------------------
# Paired comparison: the heart of the tool
# ---------------------------------------------------------------------------

@dataclass
class PairedResult:
    n_cases: int
    mean_a: float
    mean_b: float
    diff: float          # mean of (B - A) over cases
    sd_diff: float
    # The headline interval for diff. Its method depends on the data: a
    # paired t interval for numeric scores, a Newcombe interval for binary
    # pass/fail scores, or None when no interval is estimable (e.g. a
    # constant nonzero difference, where only a sign-test p-value is).
    # ci_method names which one ci_lo/ci_hi actually are.
    ci_lo: float | None
    ci_hi: float | None
    boot_lo: float | None
    boot_hi: float | None
    # Two-sided p-value: paired t-test (numeric), exact McNemar (binary), or
    # exact sign test (constant nonzero differences); None when fewer than
    # 2 cases or the spread underflows to zero without a constant gap.
    p_value: float | None
    direction: str       # "B higher", "A higher", or "can't tell"
    no_spread: bool = False
    effect_size: float | None = None
    effect_size_lo: float | None = None
    effect_size_hi: float | None = None
    ci_method: str | None = None  # "t", "newcombe", or None (no interval)

    # Deprecated aliases: these bounds were once stored as t_lo/t_hi even
    # when they held a Newcombe interval. Read/write access is kept so old
    # callers keep working, but new code should use ci_lo/ci_hi/ci_method.
    @property
    def t_lo(self) -> float | None:
        return self.ci_lo

    @t_lo.setter
    def t_lo(self, value: float | None) -> None:
        self.ci_lo = value

    @property
    def t_hi(self) -> float | None:
        return self.ci_hi

    @t_hi.setter
    def t_hi(self, value: float | None) -> None:
        self.ci_hi = value


def _difference_spread_is_negligible(differences: list[float], scale: float) -> bool:
    """Use a relative tolerance based on paired gaps, not the scores' absolute level."""
    return max(differences) - min(differences) <= 1e-6 * scale


def _bootstrap_effect_size_ci(values: list[float], level: float, n_boot: int, seed: int
                              ) -> tuple[float | None, float | None]:
    if len(values) < 3:
        return None, None
    rng = random.Random(seed)
    sizes = []
    n = len(values)
    for _ in range(n_boot):
        # Same resamples rng.choices would draw; two-pass fsum variance
        # instead of statistics.stdev's exact-fraction arithmetic (~90% of
        # paired_compare's runtime). Endpoints agree to float rounding.
        sample = [values[int(rng.random() * n)] for _ in range(n)]
        _, effect_size = _sample_mean_and_dz(sample)
        if effect_size is not None:
            sizes.append(effect_size)
    if len(set(sizes)) < 2:
        return None, None
    sizes.sort()
    alpha = (1 - level) / 2
    return sizes[int(alpha * len(sizes))], sizes[min(len(sizes) - 1, int((1 - alpha) * len(sizes)))]


def _bootstrap_mean_and_effect_ci(values: list[float], level: float, n_boot: int, seed: int
                                  ) -> tuple[float, float, float | None, float | None]:
    """Fused bootstrap_ci + _bootstrap_effect_size_ci over one resample stream.

    paired_compare needs both intervals from the same seed, so the two calls
    drew identical resamples and recomputed each resample mean. Drawing once
    and collecting both the mean and dz per resample gives bit-identical
    endpoints with half the RNG draws. Requires len(values) >= 2.
    """
    rng = random.Random(seed)
    n = len(values)
    means = []
    sizes = []
    for _ in range(n_boot):
        sample = [values[int(rng.random() * n)] for _ in range(n)]
        mean, effect_size = _sample_mean_and_dz(sample)
        means.append(mean)
        if effect_size is not None:
            sizes.append(effect_size)
    means.sort()
    a = (1 - level) / 2
    boot_lo = means[int(a * n_boot)]
    boot_hi = means[min(n_boot - 1, int((1 - a) * n_boot))]
    if len(set(sizes)) < 2:
        return boot_lo, boot_hi, None, None
    sizes.sort()
    return (boot_lo, boot_hi,
            sizes[int(a * len(sizes))], sizes[min(len(sizes) - 1, int((1 - a) * len(sizes)))])


def per_case_means(scores: dict[str, list[float]]) -> dict[str, float]:
    """Average the repeats inside each case. Repeats of one case are correlated,
    so treating them as extra cases would make intervals falsely narrow."""
    return {cid: _sample_mean_and_dz(vals, want_dz=False)[0] for cid, vals in scores.items() if vals}


def _validate_scores(name: str, scores: dict[str, list[float]]) -> None:
    """Reject NaN/inf scores up front with a clear error, instead of letting
    them poison means/intervals or crash deep inside statistics."""
    for cid, vals in scores.items():
        for value in vals:
            if not math.isfinite(value):
                raise ValueError(f"non-finite score in {name}[{cid!r}]: {value!r}")


def paired_compare(a: dict[str, list[float]], b: dict[str, list[float]],
                   level: float = 0.95, seed: int = 0) -> PairedResult:
    _validate_level(level)
    _validate_scores("a", a)
    _validate_scores("b", b)
    ma, mb = per_case_means(a), per_case_means(b)
    shared = sorted(set(ma) & set(mb))  # only cases both prompts answered
    if not shared:
        raise ValueError("no shared cases to compare")
    d = [mb[c] - ma[c] for c in shared]
    n = len(d)
    if n == 1:
        return PairedResult(1, ma[shared[0]], mb[shared[0]], d[0], 0.0,
                            None, None, None, None, None, "can't tell")
    is_binary = all(ma[c] in (0.0, 1.0) and mb[c] in (0.0, 1.0) for c in shared)
    if is_binary:
        binary = paired_binary(a, b, level=level)
        if binary.a_only + binary.b_only == 0:
            return PairedResult(n, binary.p_a, binary.p_b, binary.diff, 0.0,
                                None, None, None, None, binary.p_value, binary.direction, True)
        sd = statistics.stdev(d)
        effect_size = binary.diff / sd if sd > 0 and math.isfinite(sd) else None
        if effect_size is not None and not math.isfinite(effect_size):
            effect_size = None
        boot_lo, boot_hi, effect_lo, effect_hi = _bootstrap_mean_and_effect_ci(d, level, 2000, seed)
        if effect_size is None:
            effect_lo = effect_hi = None
        return PairedResult(n, binary.p_a, binary.p_b, binary.diff, sd,
                            binary.lo, binary.hi, boot_lo, boot_hi,
                            binary.p_value, binary.direction,
                            effect_size=effect_size, effect_size_lo=effect_lo, effect_size_hi=effect_hi,
                            ci_method="newcombe")
    gap_scale = max(abs(value) for value in d)
    no_spread = _difference_spread_is_negligible(d, gap_scale)
    if no_spread:
        diff = _sample_mean_and_dz(d, want_dz=False)[0]
        if diff == 0:
            p_value, direction = 1.0, "can't tell"
        else:
            # Every case moved the same way by (essentially) the same amount.
            # The t interval / dz are undefined (zero spread would claim zero
            # uncertainty), but the signs alone are exact evidence: under no
            # effect each case is a fair coin, so the two-sided sign-test
            # p-value is 2 / 2**n (e.g. +0.2 on all 10 cases -> p = 2/1024).
            # No magnitude interval is claimed: ci/boot/effect stay None.
            p_value = mcnemar_exact(sum(1 for v in d if v < 0), sum(1 for v in d if v > 0))
            direction = ("B higher" if diff > 0 else "A higher") if p_value <= 1 - level else "can't tell"
        return PairedResult(n, _sample_mean_and_dz([ma[c] for c in shared], want_dz=False)[0],
                            _sample_mean_and_dz([mb[c] for c in shared], want_dz=False)[0], diff, 0.0,
                            None, None, None, None, p_value,
                            direction, True)
    sd = _safe_sd(d)
    if not math.isfinite(sd) or sd <= 0:
        diff = _sample_mean_and_dz(d, want_dz=False)[0]
        return PairedResult(n, _sample_mean_and_dz([ma[c] for c in shared], want_dz=False)[0],
                            _sample_mean_and_dz([mb[c] for c in shared], want_dz=False)[0], diff, sd,
                            None, None, None, None, None, "can't tell", True)
    tint = mean_ci_t(d, level)
    effect_size = tint.estimate / sd
    t_stat = effect_size * math.sqrt(n)
    if not math.isfinite(effect_size) or not math.isfinite(t_stat):
        # sd is tiny/subnormal relative to the estimate, so the standardized
        # effect overflowed; the spread is not estimable at float precision.
        return PairedResult(n, _sample_mean_and_dz([ma[c] for c in shared], want_dz=False)[0],
                            _sample_mean_and_dz([mb[c] for c in shared], want_dz=False)[0], tint.estimate, sd,
                            None, None, None, None, None, "can't tell", True)
    boot_lo, boot_hi, effect_lo, effect_hi = _bootstrap_mean_and_effect_ci(d, level, 2000, seed)
    p = 2 * (1 - t_cdf(abs(t_stat), n - 1))
    if tint.lo is not None and tint.lo > 0:
        direction = "B higher"
    elif tint.hi is not None and tint.hi < 0:
        direction = "A higher"
    else:
        direction = "can't tell"
    return PairedResult(n, _sample_mean_and_dz([ma[c] for c in shared], want_dz=False)[0], _sample_mean_and_dz([mb[c] for c in shared], want_dz=False)[0],
                        tint.estimate, sd, tint.lo, tint.hi, boot_lo, boot_hi, p, direction,
                        effect_size=effect_size, effect_size_lo=effect_lo, effect_size_hi=effect_hi,
                        ci_method="t")


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the original order.

    Testing many variants at once (like every enhancer option) makes some look
    significant by luck: 14 tests at 5% give about a 50% chance of at least one
    false win. Holm keeps that family-wide chance at 5%.
    Steps: sort p ascending; multiply the k-th smallest (k from 0) by (m - k);
    make the sequence non-decreasing; cap at 1.
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * p_values[i]))
        adjusted[i] = running
    return adjusted


# ---------------------------------------------------------------------------
# Planning: how many cases do I need? Should I add cases or repeats?
# ---------------------------------------------------------------------------

def required_cases(sd_diff: float, delta: float, level: float = 0.95, power: float = 0.80) -> int:
    """Cases needed so a true difference of `delta` is detected with the given power.

    Normal-approximation formula  n = ((z_(1-alpha/2) + z_power) * sd / delta)^2,
    then nudged up until the t-based version also holds (matters for small n).
    """
    _validate_level(level)
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be finite and > 0")
    if not math.isfinite(sd_diff) or sd_diff < 0:
        raise ValueError("sd_diff must be finite and >= 0")
    if sd_diff == 0:
        return 2
    za = _N.inv_cdf(1 - (1 - level) / 2)
    zb = _N.inv_cdf(power)
    ratio = (za + zb) * sd_diff / delta
    if not math.isfinite(ratio) or ratio > 1e150:
        raise ValueError("sd_diff/delta ratio is too large to plan for")
    n = max(2, math.ceil(ratio ** 2))
    if n > 10_000_000:
        # The t correction is negligible at this size (t quantiles match z
        # to <1e-6); entering the increment loop below with df in the
        # billions once hung forever on garbage t_ppf values.
        return n
    while True:
        ta = t_ppf(1 - (1 - level) / 2, n - 1)
        tb = t_ppf(power, n - 1)
        needed = ((ta + tb) * sd_diff / delta) ** 2
        if n >= needed:
            return n
        n = max(n + 1, math.ceil(needed))


def min_detectable_effect(sd_diff: float, n: int, level: float = 0.95, power: float = 0.80) -> float:
    """The smallest true difference this many cases would reliably detect."""
    _validate_level(level)
    if n < 2:
        return float("inf")
    ta = t_ppf(1 - (1 - level) / 2, n - 1)
    tb = t_ppf(power, n - 1)
    return (ta + tb) * sd_diff / math.sqrt(n)


@dataclass
class VarianceSplit:
    between_case: float   # how much cases differ from each other
    within_case: float    # how much repeats of the same case differ (sampling noise)
    advice: str


def variance_split(scores: dict[str, list[float]]) -> VarianceSplit:
    """Split score variance into 'cases differ' vs 'repeats differ'.

    If within-case noise is small next to between-case spread, more repeats
    buy almost nothing: add cases instead. If repeats disagree a lot, a few
    more repeats per case do help (Miller 2024, section on resampling).
    """
    groups = [v for v in scores.values() if len(v) >= 1]
    means = [statistics.fmean(v) for v in groups]
    between = statistics.pvariance(means) if len(means) > 1 else 0.0
    within_parts = [statistics.pvariance(v) for v in groups if len(v) > 1]
    within = statistics.fmean(within_parts) if within_parts else 0.0
    k = max((len(v) for v in groups), default=1)
    # Noise left in a per-case mean after k repeats is within / k.
    if within == 0 and between == 0:
        advice = "no variation at all: this axis cannot separate the prompts on these cases"
    elif within / max(k, 1) < 0.25 * between or within == 0:
        advice = "add more cases, not more repeats"
    else:
        advice = "repeats disagree a lot: more repeats per case (or lower temperature) will help"
    return VarianceSplit(between, within, advice)


# --- paired binary outcomes: McNemar exact test + Newcombe interval -----------

@dataclass
class PairedBinary:
    """A/B on a pass/fail outcome, one pass/fail per case for each prompt.

    both = both right, a_only = A right & B wrong, b_only = A wrong & B right,
    neither = both wrong. Only the flipped cases (a_only, b_only) carry evidence."""
    n: int
    both: int
    a_only: int
    b_only: int
    neither: int
    p_a: float
    p_b: float
    diff: float          # p_b - p_a
    lo: float            # Newcombe (1998) method 10, 95%
    hi: float
    p_value: float       # exact two-sided McNemar (binomial on the flipped cases)
    direction: str       # "B higher", "A higher", or "can't tell"


def _binom_cdf(k: int, n: int, p: float = 0.5) -> float:
    """P(X <= k) for X ~ Bin(n, p), without overflowing for large n.

    At p = 1/2 (McNemar / sign test) and n <= 1000: exact integer
    arithmetic (sum of binomial coefficients over 2**n; Python's int/int
    division rounds correctly at any size). Otherwise the identity
    P(X <= k) = I_{1-p}(n - k, k + 1) with the regularized incomplete
    beta above (Numerical Recipes betacf), which stays in [0, 1] where
    converting comb(1030, 515) to float overflows."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p == 0.5:
        if n <= 1000:
            return sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
        return _betainc(n - k, k + 1, 0.5)
    if n <= 500:
        # Exact sum: keeps small-n values bit-exact (0.25, 2/2**10, ...).
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
    return _betainc(n - k, k + 1, 1 - p)


def mcnemar_exact(a_only: int, b_only: int) -> float:
    """Two-sided exact McNemar p-value: 2 * P(X <= min(b, c)), X ~ Bin(b + c, 1/2), capped at 1.

    Also the exact two-sided sign-test p-value for (negative, positive)
    counts, which is how paired_compare uses it for constant differences."""
    if a_only < 0 or b_only < 0:
        raise ValueError(f"discordant counts must be >= 0, got a_only={a_only!r}, b_only={b_only!r}")
    m = a_only + b_only
    if m == 0:
        return 1.0
    return min(1.0, 2 * _binom_cdf(min(a_only, b_only), m))


def newcombe_paired(both: int, a_only: int, b_only: int, neither: int,
                    level: float = 0.95) -> tuple[float, float]:
    """95% interval for p_B - p_A from paired pass/fail data (Newcombe 1998, method 10:
    Wilson score limits for each proportion, combined with a continuity-corrected phi)."""
    _validate_level(level)
    n = both + a_only + b_only + neither
    if n == 0:
        raise ValueError("no cases")
    # theta = p1 - p2 with p1 = B's pass rate, p2 = A's pass rate.
    x1, x2 = both + b_only, both + a_only
    p1, p2 = x1 / n, x2 / n
    w1, w2 = wilson_ci(x1, n, level), wilson_ci(x2, n, level)
    if w1.lo is None or w1.hi is None or w2.lo is None or w2.hi is None:
        raise ArithmeticError("Wilson interval limits were not estimable")
    l1, u1, l2, u2 = w1.lo, w1.hi, w2.lo, w2.hi
    # 2x2 table in (B, A) orientation: e = both, f = B only, g = A only, h = neither
    e, f, g, h = both, b_only, a_only, neither
    den = math.sqrt((e + f) * (g + h) * (e + g) * (f + h))
    ad_bc = e * h - f * g
    num = max(ad_bc - n / 2, 0.0) if ad_bc > 0 else ad_bc
    phi = num / den if den else 0.0
    theta = p1 - p2
    d1, e1, d2, e2 = p1 - l1, u1 - p1, p2 - l2, u2 - p2
    lo = theta - math.sqrt(max(0.0, d1 ** 2 - 2 * phi * d1 * e2 + e2 ** 2))
    hi = theta + math.sqrt(max(0.0, e1 ** 2 - 2 * phi * e1 * d2 + d2 ** 2))
    return max(-1.0, lo), min(1.0, hi)


def paired_binary(a: dict[str, list[float]], b: dict[str, list[float]], threshold: float = 0.5,
                  level: float = 0.95) -> PairedBinary:
    """Reduce each case to pass/fail (mean over repeats >= threshold, i.e. majority of
    repeats right), pair A with B by case, then McNemar + Newcombe."""
    _validate_level(level)
    _validate_scores("a", a)
    _validate_scores("b", b)
    ma, mb = per_case_means(a), per_case_means(b)
    keys = sorted(set(ma) & set(mb))
    if not keys:
        raise ValueError("no paired cases")
    both = a_only = b_only = neither = 0
    for k in keys:
        pa, pb = ma[k] >= threshold, mb[k] >= threshold
        if pa and pb:
            both += 1
        elif pa:
            a_only += 1
        elif pb:
            b_only += 1
        else:
            neither += 1
    n = len(keys)
    lo, hi = newcombe_paired(both, a_only, b_only, neither, level)
    p = mcnemar_exact(a_only, b_only)
    direction = "B higher" if lo > 0 else "A higher" if hi < 0 else "can't tell"
    return PairedBinary(n, both, a_only, b_only, neither, (both + a_only) / n, (both + b_only) / n,
                        (b_only - a_only) / n, lo, hi, p, direction)
