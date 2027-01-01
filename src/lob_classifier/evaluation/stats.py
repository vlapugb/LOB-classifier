"""Pure-NumPy statistical primitives for LOB hypothesis evaluation."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

_EPS = 1e-12


def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for regularized incomplete beta via modified Lentz."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30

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
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break

    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function ``I_x(a, b)``."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return float(bt * _betacf(a, b, x) / a)
    return float(1.0 - bt * _betacf(b, a, 1.0 - x) / b)


def _student_t_two_sided_pvalue(t_stat: float, df: int) -> float:
    if df <= 0:
        return 1.0
    if not math.isfinite(t_stat):
        return 0.0
    x = df / (df + t_stat * t_stat)
    return float(min(1.0, max(0.0, _betainc(0.5 * df, 0.5, x))))


def rankdata_average(values: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks handling ties identically to SciPy."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = arr.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)

    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _tie_sum(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    _, counts = np.unique(values, return_counts=True)
    return float(np.sum(counts.astype(np.float64) ** 3 - counts.astype(np.float64)))


def _confidence_from_p(p_value: float) -> float:
    return float(min(1.0, max(0.0, 1.0 - p_value)))


@dataclass
class MannWhitneyResult:
    """Tie-corrected Mann-Whitney U test comparing ``Flat`` versus ``{Up, Down}``."""

    n_flat: int
    n_non_flat: int
    flat_median: float
    non_flat_median: float
    flat_mean: float
    non_flat_mean: float
    u_stat_flat: float
    z_score: float
    p_value_less: float
    p_value_two_sided: float
    roc_auc_non_flat: float
    confidence: float = 0.0


def mann_whitney_u(flat_values: np.ndarray, non_flat_values: np.ndarray) -> MannWhitneyResult:
    """Run tie-corrected Mann-Whitney U test for H1: ``flat_values < non_flat_values``."""
    a = np.asarray(flat_values, dtype=np.float64).ravel()
    b = np.asarray(non_flat_values, dtype=np.float64).ravel()
    n1 = int(a.size)
    n2 = int(b.size)
    if n1 == 0 or n2 == 0:
        return MannWhitneyResult(
            n_flat=n1,
            n_non_flat=n2,
            flat_median=float(np.median(a)) if n1 else 0.0,
            non_flat_median=float(np.median(b)) if n2 else 0.0,
            flat_mean=float(np.mean(a)) if n1 else 0.0,
            non_flat_mean=float(np.mean(b)) if n2 else 0.0,
            u_stat_flat=0.0,
            z_score=0.0,
            p_value_less=1.0,
            p_value_two_sided=1.0,
            roc_auc_non_flat=0.5,
            confidence=0.0,
        )

    combined = np.concatenate([a, b])
    ranks = rankdata_average(combined)
    r1 = float(ranks[:n1].sum())
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u2 = float(n1 * n2) - u1
    roc_auc = u2 / float(n1 * n2)

    mu = 0.5 * n1 * n2
    n_total = float(n1 + n2)
    tie_corr = _tie_sum(combined)
    denom = n_total * (n_total - 1.0)
    var = (n1 * n2 / 12.0) * (n_total + 1.0 - (tie_corr / denom if denom > 0.0 else 0.0))

    if var <= _EPS:
        z = 0.0
        p_less = 0.5
        p_two = 1.0
    else:
        z = (u1 - mu) / math.sqrt(var)
        p_less = _norm_cdf(z)
        p_two = min(1.0, 2.0 * min(p_less, 1.0 - p_less))

    return MannWhitneyResult(
        n_flat=n1,
        n_non_flat=n2,
        flat_median=float(np.median(a)),
        non_flat_median=float(np.median(b)),
        flat_mean=float(np.mean(a)),
        non_flat_mean=float(np.mean(b)),
        u_stat_flat=float(u1),
        z_score=float(z),
        p_value_less=float(p_less),
        p_value_two_sided=float(p_two),
        roc_auc_non_flat=float(roc_auc),
        confidence=_confidence_from_p(p_less),
    )


@dataclass
class SpearmanResult:
    """Spearman rank correlation and Student-t two-sided p-value."""

    n: int
    rho: float
    t_stat: float
    p_value_two_sided: float
    confidence: float = 0.0


def spearman_correlation(x: np.ndarray, y: np.ndarray) -> SpearmanResult:
    """Compute Spearman rank correlation with average ties."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    if xa.size != ya.size:
        raise ValueError(f"Input arrays must have equal length, got {xa.size} and {ya.size}")
    n = int(xa.size)
    if n < 3:
        return SpearmanResult(n=n, rho=0.0, t_stat=0.0, p_value_two_sided=1.0, confidence=0.0)

    rx = rankdata_average(xa)
    ry = rankdata_average(ya)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom <= _EPS:
        return SpearmanResult(n=n, rho=0.0, t_stat=0.0, p_value_two_sided=1.0, confidence=0.0)

    rho = float(np.clip(np.sum(rx * ry) / denom, -1.0, 1.0))
    one_minus = max(0.0, 1.0 - rho * rho)
    if one_minus <= _EPS:
        t_stat = math.copysign(math.inf, rho)
        p_val = 0.0
    else:
        t_stat = rho * math.sqrt((n - 2) / one_minus)
        p_val = _student_t_two_sided_pvalue(t_stat, n - 2)

    return SpearmanResult(
        n=n,
        rho=rho,
        t_stat=float(t_stat),
        p_value_two_sided=float(p_val),
        confidence=_confidence_from_p(p_val),
    )


def chi_square_2x2(a: int, b: int, c: int, d: int) -> tuple[float, float]:
    """Compute Pearson 2x2 chi-square statistic and exact ``df=1`` p-value."""
    total = float(a + b + c + d)
    row1 = float(a + b)
    row2 = float(c + d)
    col1 = float(a + c)
    col2 = float(b + d)
    if total <= 0.0 or row1 <= 0.0 or row2 <= 0.0 or col1 <= 0.0 or col2 <= 0.0:
        return (0.0, 1.0)
    det = float(a * d - b * c)
    chi2 = (total * det * det) / (row1 * row2 * col1 * col2)
    p_val = math.erfc(math.sqrt(max(0.0, chi2) / 2.0))
    return (float(chi2), float(min(1.0, max(0.0, p_val))))


@dataclass
class QuartileChiSquareResult:
    """Comparison of ``Flat`` class share between bottom (Q1) and top (Q4) quartiles."""

    feature_name: str
    q1_threshold: float
    q4_threshold: float
    q1_total: int
    q1_flat: int
    q1_flat_rate: float
    q4_total: int
    q4_flat: int
    q4_flat_rate: float
    rate_diff: float
    rate_ratio: float | None
    chi2_stat: float
    p_value: float
    confidence: float = 0.0


def quartile_flat_chi_square(
    values: np.ndarray,
    is_flat: np.ndarray,
    *,
    feature_name: str = "sobel_x_mean",
) -> QuartileChiSquareResult:
    """Compare ``Flat`` share in bottom quartile (<= Q25) vs top quartile (>= Q75)."""
    vals = np.asarray(values, dtype=np.float64).ravel()
    labels = np.asarray(is_flat, dtype=np.int64).ravel()
    if vals.size != labels.size or vals.size == 0:
        return QuartileChiSquareResult(
            feature_name=feature_name,
            q1_threshold=0.0,
            q4_threshold=0.0,
            q1_total=0,
            q1_flat=0,
            q1_flat_rate=0.0,
            q4_total=0,
            q4_flat=0,
            q4_flat_rate=0.0,
            rate_diff=0.0,
            rate_ratio=None,
            chi2_stat=0.0,
            p_value=1.0,
            confidence=0.0,
        )

    q25 = float(np.quantile(vals, 0.25))
    q75 = float(np.quantile(vals, 0.75))
    q1_mask = vals <= q25
    q4_mask = vals >= q75

    q1_flat = int(labels[q1_mask].sum())
    q1_total = int(q1_mask.sum())
    q1_non_flat = q1_total - q1_flat

    q4_flat = int(labels[q4_mask].sum())
    q4_total = int(q4_mask.sum())
    q4_non_flat = q4_total - q4_flat

    q1_rate = q1_flat / q1_total if q1_total > 0 else 0.0
    q4_rate = q4_flat / q4_total if q4_total > 0 else 0.0
    ratio = (q1_rate / q4_rate) if q4_rate > 0.0 else None

    chi2, p_val = chi_square_2x2(q1_flat, q1_non_flat, q4_flat, q4_non_flat)
    return QuartileChiSquareResult(
        feature_name=feature_name,
        q1_threshold=q25,
        q4_threshold=q75,
        q1_total=q1_total,
        q1_flat=q1_flat,
        q1_flat_rate=q1_rate,
        q4_total=q4_total,
        q4_flat=q4_flat,
        q4_flat_rate=q4_rate,
        rate_diff=q1_rate - q4_rate,
        rate_ratio=ratio,
        chi2_stat=chi2,
        p_value=p_val,
        confidence=_confidence_from_p(p_val),
    )


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _fmt_confidence(p_value: float) -> str:
    return f"{_confidence_from_p(p_value) * 100.0:.4f}%"


def _chi2_sf(chi2: float, df: int) -> float:
    """Exact survival function ``P(X >= chi2)`` for integer ``df >= 1`` (pure math)."""
    if df <= 0:
        return 1.0
    if chi2 <= 0.0:
        return 1.0
    x = 0.5 * chi2
    if df % 2 == 0:
        # Even df = 2m: exact finite sum exp(-x) * sum_{k=0}^{m-1} x^k / k!
        m = df // 2
        term = 1.0
        total = term
        for k in range(1, m):
            term *= x / float(k)
            total += term
        return float(min(1.0, max(0.0, math.exp(-x) * total)))

    # Odd df = 2m + 1: exact erfc(sqrt(x)) + exp(-x) * sum_{k=0}^{m-1} x^(k+0.5) / Gamma(k+1.5)
    m = (df - 1) // 2
    base = math.erfc(math.sqrt(x))
    if m == 0:
        return float(min(1.0, max(0.0, base)))
    term = math.sqrt(x) / math.gamma(1.5)
    total = term
    for k in range(1, m):
        term *= x / (float(k) + 0.5)
        total += term
    return float(min(1.0, max(0.0, base + math.exp(-x) * total)))


@dataclass
class ContingencyChiSquareResult:
    """Pearson chi-square test result for an ``R x C`` contingency table."""

    name: str
    row_labels: tuple[str, ...]
    col_labels: tuple[str, ...]
    counts: list[list[int]]
    chi2_stat: float
    df: int
    p_value: float
    confidence: float


def chi_square_contingency(
    table: np.ndarray,
    *,
    name: str = "contingency",
    row_labels: Sequence[str] | None = None,
    col_labels: Sequence[str] | None = None,
) -> ContingencyChiSquareResult:
    """Compute Pearson chi-square test on an ``R x C`` contingency table."""
    obs = np.asarray(table, dtype=np.float64)
    if obs.ndim != 2 or obs.shape[0] < 2 or obs.shape[1] < 2:
        raise ValueError(f"Expected 2D table with shape >= (2, 2), got {obs.shape}")
    r_cnt, c_cnt = obs.shape
    r_lbls = tuple(row_labels) if row_labels is not None else tuple(f"r{i}" for i in range(r_cnt))
    c_lbls = tuple(col_labels) if col_labels is not None else tuple(f"c{j}" for j in range(c_cnt))
    counts_int = [[int(obs[i, j]) for j in range(c_cnt)] for i in range(r_cnt)]
    df = (r_cnt - 1) * (c_cnt - 1)

    total = float(obs.sum())
    row_sums = obs.sum(axis=1, keepdims=True)
    col_sums = obs.sum(axis=0, keepdims=True)
    if total <= 0.0 or np.any(row_sums <= 0.0) or np.any(col_sums <= 0.0):
        return ContingencyChiSquareResult(
            name=name,
            row_labels=r_lbls,
            col_labels=c_lbls,
            counts=counts_int,
            chi2_stat=0.0,
            df=df,
            p_value=1.0,
            confidence=0.0,
        )

    expected = (row_sums @ col_sums) / total
    chi2 = float(np.sum(((obs - expected) ** 2) / expected))
    p_val = _chi2_sf(chi2, df)
    return ContingencyChiSquareResult(
        name=name,
        row_labels=r_lbls,
        col_labels=c_lbls,
        counts=counts_int,
        chi2_stat=chi2,
        df=df,
        p_value=p_val,
        confidence=_confidence_from_p(p_val),
    )


@dataclass
class ConditionalProbabilityResult:
    """Comparison of ``P(target | wall)`` versus ``P(target | no wall)``."""

    wall_name: str
    target_class: str
    with_wall_total: int
    with_wall_target: int
    p_target_given_wall: float
    without_wall_total: int
    without_wall_target: int
    p_target_given_no_wall: float
    diff: float
    ratio: float | None
    chi2_stat: float
    p_value: float
    confidence: float
    observed_direction: str


def conditional_probability_comparison(
    has_wall: np.ndarray,
    is_target: np.ndarray,
    *,
    wall_name: str,
    target_class: str,
) -> ConditionalProbabilityResult:
    """Compare ``P(target_class | has_wall)`` vs ``P(target_class | not has_wall)``."""
    w = np.asarray(has_wall, dtype=np.int64).ravel() != 0
    t = np.asarray(is_target, dtype=np.int64).ravel() != 0
    if w.size != t.size:
        raise ValueError(f"Mismatched lengths: {w.size} and {t.size}")

    with_total = int(w.sum())
    with_target = int((w & t).sum())
    with_other = with_total - with_target

    without_total = int((~w).sum())
    without_target = int(((~w) & t).sum())
    without_other = without_total - without_target

    p_with = with_target / with_total if with_total > 0 else 0.0
    p_without = without_target / without_total if without_total > 0 else 0.0
    diff = p_with - p_without
    ratio = (p_with / p_without) if p_without > 0.0 else None

    chi2, p_val = chi_square_2x2(with_target, with_other, without_target, without_other)
    if p_val >= 0.05 or abs(diff) < 1e-12:
        direction = "inconclusive"
    elif diff < 0.0:
        direction = "support_resistance"
    else:
        direction = "spoofing_or_magnet"

    return ConditionalProbabilityResult(
        wall_name=wall_name,
        target_class=target_class,
        with_wall_total=with_total,
        with_wall_target=with_target,
        p_target_given_wall=p_with,
        without_wall_total=without_total,
        without_wall_target=without_target,
        p_target_given_no_wall=p_without,
        diff=diff,
        ratio=ratio,
        chi2_stat=chi2,
        p_value=p_val,
        confidence=_confidence_from_p(p_val),
        observed_direction=direction,
    )


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down adjustment preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        factor = float(m - rank)
        adj = min(1.0, max(running_max, float(p_val) * factor))
        running_max = adj
        adjusted[orig_idx] = adj
    return adjusted


@dataclass
class KruskalWallisResult:
    """Tie-corrected Kruskal-Wallis H test across multiple independent groups."""

    feature_name: str
    group_labels: tuple[str, ...]
    group_counts: dict[str, int]
    group_medians: dict[str, float]
    group_means: dict[str, float]
    h_stat: float
    df: int
    p_value: float
    confidence: float


def kruskal_wallis(
    groups: Mapping[str, np.ndarray],
    *,
    feature_name: str = "feature",
) -> KruskalWallisResult:
    """Compute tie-corrected Kruskal-Wallis H test and exact chi-square p-value."""
    labels = tuple(groups.keys())
    arrays = [np.asarray(groups[lbl], dtype=np.float64).ravel() for lbl in labels]
    counts = {lbl: int(arr.size) for lbl, arr in zip(labels, arrays, strict=True)}
    medians = {
        lbl: (float(np.median(arr)) if arr.size > 0 else 0.0)
        for lbl, arr in zip(labels, arrays, strict=True)
    }
    means = {
        lbl: (float(np.mean(arr)) if arr.size > 0 else 0.0)
        for lbl, arr in zip(labels, arrays, strict=True)
    }
    df = max(0, len(labels) - 1)
    non_empty = [arr for arr in arrays if arr.size > 0]
    if len(non_empty) < 2:
        return KruskalWallisResult(
            feature_name=feature_name,
            group_labels=labels,
            group_counts=counts,
            group_medians=medians,
            group_means=means,
            h_stat=0.0,
            df=df,
            p_value=1.0,
            confidence=0.0,
        )

    combined = np.concatenate(non_empty)
    n_total = float(combined.size)
    ranks = rankdata_average(combined)

    offset = 0
    rank_term = 0.0
    for arr in non_empty:
        ni = int(arr.size)
        ri = float(ranks[offset : offset + ni].sum())
        rank_term += (ri * ri) / float(ni)
        offset += ni

    tie_sum = _tie_sum(combined)
    denom = n_total**3 - n_total
    tie_factor = 1.0 - (tie_sum / denom) if denom > 0.0 else 0.0
    if tie_factor <= _EPS or n_total <= 1.0:
        return KruskalWallisResult(
            feature_name=feature_name,
            group_labels=labels,
            group_counts=counts,
            group_medians=medians,
            group_means=means,
            h_stat=0.0,
            df=df,
            p_value=1.0,
            confidence=0.0,
        )

    h_raw = (12.0 / (n_total * (n_total + 1.0))) * rank_term - 3.0 * (n_total + 1.0)
    h_stat = max(0.0, h_raw / tie_factor)
    p_val = _chi2_sf(h_stat, df)
    return KruskalWallisResult(
        feature_name=feature_name,
        group_labels=labels,
        group_counts=counts,
        group_medians=medians,
        group_means=means,
        h_stat=float(h_stat),
        df=df,
        p_value=float(p_val),
        confidence=_confidence_from_p(p_val),
    )
