"""Pure-stdlib paired statistics, Student-t inference, and power diagnostics.

Mirrors the native Rust implementations in:
- ``crates/hive-analytics/src/stats/special.rs``
- ``crates/hive-analytics/src/stats/hypothesis.rs``
- ``crates/hive-analytics/src/sweep.rs``
- ``crates/hive-analytics/src/paired_report.rs``
"""

from __future__ import annotations

import math
import re
import statistics
from typing import Any

MIN_SEEDS_FOR_SIGN_TEST_POWER = 6

_T_CRIT_95_TABLE: tuple[float, ...] = (
    12.706_204_736_432_095,
    4.302_652_729_911_275,
    3.182_446_305_284_263,
    2.776_445_105_197_799,
    2.570_581_836_614_739_5,
    2.446_911_848_791_680_6,
    2.364_624_251_010_299_3,
    2.306_004_135_033_370_4,
    2.262_157_162_740_991_5,
    2.228_138_851_964_938_5,
    2.200_985_160_082_949,
    2.178_812_829_663_417_7,
    2.160_368_656_461_012_7,
    2.144_786_687_916_927_3,
    2.131_449_545_559_323,
    2.119_905_299_221_011_2,
    2.109_815_577_833_180_6,
    2.100_922_040_240_96,
    2.093_024_054_408_263,
    2.085_963_447_265_836_4,
    2.079_613_844_727_662,
    2.073_873_067_904_014_7,
    2.068_657_610_419_040_6,
    2.063_898_561_628_020_5,
    2.059_538_552_753_294,
    2.055_529_438_642_871,
    2.051_830_516_480_283_3,
    2.048_407_141_795_244,
    2.045_229_642_132_703,
    2.042_272_456_301_237_3,
)

_POWER_REQUIRED_KEYS = (
    "seed_count",
    "min_sign_test_p",
    "low_seed_power",
    "comparisons_tested",
    "multiple_testing",
    "warnings",
)


def sign_test(positive: int, negative: int) -> float | None:
    """Two-sided binomial test of equal sign probabilities, excluding ties."""
    n = positive + negative
    if not n:
        return None
    term = tail = 1
    for i in range(1, min(positive, negative) + 1):
        term = term * (n - i + 1) // i
        tail += term
    return min(1.0, (2 * tail) / (1 << n))


def holm_bonferroni(p_values: list[float | None]) -> list[float | None]:
    """Step-down Holm-Bonferroni adjustment matching hive_analytics::holm_bonferroni."""
    out: list[float | None] = [None] * len(p_values)
    valid = [(i, p) for i, p in enumerate(p_values) if p is not None and math.isfinite(p) and 0.0 <= p <= 1.0]
    m = len(valid)
    if m == 0:
        return out
    valid.sort(key=lambda item: item[1])
    running_max = 0.0
    for rank, (idx, p) in enumerate(valid):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        out[idx] = running_max
    return out


def benjamini_hochberg_fdr(p_values: list[float | None]) -> list[float | None]:
    """Step-up Benjamini-Hochberg FDR adjustment matching hive_analytics::benjamini_hochberg_fdr."""
    out: list[float | None] = [None] * len(p_values)
    valid = [(i, p) for i, p in enumerate(p_values) if p is not None and math.isfinite(p) and 0.0 <= p <= 1.0]
    m = len(valid)
    if m == 0:
        return out
    valid.sort(key=lambda item: (item[1], item[0]))
    running_min = 1.0
    for pos in range(m - 1, -1, -1):
        idx, p = valid[pos]
        rank = pos + 1
        q = min(1.0, p * m / rank)
        running_min = min(running_min, q)
        out[idx] = running_min
    return out


def _beta_cf_step(aa: float, c: float, d: float, fpmin: float) -> tuple[float, float]:
    d = 1.0 + aa * d
    if abs(d) < fpmin:
        d = fpmin
    c = 1.0 + aa / c
    if abs(c) < fpmin:
        c = fpmin
    return c, 1.0 / d


def _beta_cf(a: float, b: float, x: float) -> float:
    """Continued fraction evaluation for regularized incomplete beta (modified Lentz)."""
    max_iter = 200
    eps = 3.0e-15
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        mf = float(m)
        m2 = 2.0 * mf
        aa_even = mf * (b - mf) * x / ((qam + m2) * (a + m2))
        c, d = _beta_cf_step(aa_even, c, d, fpmin)
        h *= d * c
        aa_odd = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2))
        c, d = _beta_cf_step(aa_odd, c, d, fpmin)
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta function I_x(a, b) for 0 <= x <= 1, a > 0, b > 0."""
    if not (math.isfinite(x) and math.isfinite(a) and math.isfinite(b)) or a <= 0.0 or b <= 0.0:
        return math.nan
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_bt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    try:
        bt = math.exp(ln_bt)
    except OverflowError:
        return math.nan
    if x < (a + 1.0) / (a + b + 2.0):
        val = bt * _beta_cf(a, b, x) / a
    else:
        val = 1.0 - bt * _beta_cf(b, a, 1.0 - x) / b
    if not math.isfinite(val):
        return math.nan
    return min(1.0, max(0.0, val))


def student_t_two_sided_p_value(t_stat: float, df: float) -> float | None:
    """Two-sided Student-t p-value P(|T_df| >= |t_stat|) via regularized incomplete beta."""
    if not (math.isfinite(t_stat) and math.isfinite(df)) or df <= 0.0:
        return None
    t2 = t_stat * t_stat
    if not math.isfinite(t2):
        return 0.0
    x = df / (df + t2)
    p = regularized_incomplete_beta(x, 0.5 * df, 0.5)
    if not math.isfinite(p):
        return None
    return min(1.0, max(0.0, p))


def t_critical_95(df: int) -> float | None:
    """Two-sided 95% Student-t critical value t_{0.975, df} for df >= 1."""
    if df <= 0:
        return None
    if df <= len(_T_CRIT_95_TABLE):
        return _T_CRIT_95_TABLE[df - 1]
    v = float(df)
    z = 1.959_963_984_540_054
    z2 = z * z
    z3 = z2 * z
    z5 = z3 * z2
    z7 = z5 * z2
    return (
        z
        + (z3 + z) / (4.0 * v)
        + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * v * v)
        + (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / (384.0 * v * v * v)
    )


def paired_t_ci95(mean: float, sem: float, n: int) -> list[float] | None:
    """Two-sided 95% Student-t confidence interval [low, high] for n paired observations."""
    if n < 2 or not (math.isfinite(mean) and math.isfinite(sem)) or sem < 0.0:
        return None
    t_crit = t_critical_95(n - 1)
    if t_crit is None:
        return None
    half = t_crit * sem
    lo = mean - half
    hi = mean + half
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return None
    return [lo, hi]


def paired_summary(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize paired within-seed differences matching hive_analytics::sweep::paired_summary."""
    # Preserve excluded seeds in the response but calculate only on complete pairs.
    deltas = [float(row["delta"]) for row in pairs if row["delta"] is not None]
    n = len(deltas)
    if n < 2:
        return dict(
            n=n,
            ci95=None,
            t_stat=None,
            t_df=None,
            t_test_p=None,
            mean_delta=None,
            median_delta=None,
            sd_delta=None,
            sem_delta=None,
            positive=0,
            negative=0,
            ties=0,
            sign_test_p=None,
            p_underflow=False,
        )
    positive = sum(d > 0.0 for d in deltas)
    negative = sum(d < 0.0 for d in deltas)
    mean = statistics.mean(deltas)
    median = statistics.median(deltas)
    deviation = statistics.stdev(deltas)
    if not math.isfinite(deviation):
        raise ValueError("invalid or incomplete research bundle")
    sem = deviation / math.sqrt(n)
    t_df = n - 1
    ci95 = paired_t_ci95(mean, sem, n)
    t_stat: float | None = None
    if sem > 0.0:
        t_val = mean / sem
        if math.isfinite(t_val):
            t_stat = t_val
    t_test_p = student_t_two_sided_p_value(t_stat, float(t_df)) if t_stat is not None else None
    p = sign_test(positive, negative)
    return dict(
        n=n,
        mean_delta=mean,
        median_delta=median,
        sd_delta=deviation,
        sem_delta=sem,
        ci95=ci95,
        t_stat=t_stat,
        t_df=t_df,
        t_test_p=t_test_p,
        positive=positive,
        negative=negative,
        ties=n - positive - negative,
        sign_test_p=None if p == 0.0 else p,
        p_underflow=p == 0.0,
    )


def power_diagnostics(seed_count: int, comparisons_tested: int) -> dict[str, Any]:
    """Build PowerDiagnostics matching hive_analytics::paired_report::PowerDiagnostics::from_counts."""
    low_seed_power = seed_count < MIN_SEEDS_FOR_SIGN_TEST_POWER
    multiple_testing = comparisons_tested > 1
    warnings: list[str] = []
    if low_seed_power:
        warnings.append("low_seed_power")
    if multiple_testing:
        warnings.append("multiple_testing")
    return dict(
        seed_count=seed_count,
        min_sign_test_p=sign_test(seed_count, 0),
        low_seed_power=low_seed_power,
        comparisons_tested=comparisons_tested,
        multiple_testing=multiple_testing,
        warnings=warnings,
    )


def project_power_diagnostics(raw: Any, warning_re: re.Pattern[str], max_seeds: int) -> dict[str, Any]:
    """Strictly validate and project an allowlisted PowerDiagnostics object from study.json."""
    if not isinstance(raw, dict) or not all(k in raw for k in _POWER_REQUIRED_KEYS):
        raise ValueError("invalid or incomplete research bundle")
    seed_count = raw["seed_count"]
    min_p = raw["min_sign_test_p"]
    low_seed_power = raw["low_seed_power"]
    comparisons_tested = raw["comparisons_tested"]
    multiple_testing = raw["multiple_testing"]
    warnings = raw["warnings"]
    if type(seed_count) is not int or not 0 <= seed_count <= max_seeds:
        raise ValueError("invalid or incomplete research bundle")
    if min_p is not None:
        if type(min_p) not in (int, float) or not math.isfinite(min_p) or not 0.0 <= float(min_p) <= 1.0:
            raise ValueError("invalid or incomplete research bundle")
        min_p = float(min_p)
    if type(low_seed_power) is not bool or type(multiple_testing) is not bool:
        raise ValueError("invalid or incomplete research bundle")
    if type(comparisons_tested) is not int or not 0 <= comparisons_tested <= 1_000_000:
        raise ValueError("invalid or incomplete research bundle")
    if (
        not isinstance(warnings, list)
        or len(warnings) > 32
        or not all(isinstance(w, str) and warning_re.fullmatch(w) for w in warnings)
    ):
        raise ValueError("invalid or incomplete research bundle")
    return dict(
        seed_count=seed_count,
        min_sign_test_p=min_p,
        low_seed_power=low_seed_power,
        comparisons_tested=comparisons_tested,
        multiple_testing=multiple_testing,
        warnings=list(warnings),
    )
