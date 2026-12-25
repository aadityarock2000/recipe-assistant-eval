"""Every statistic the study reports, as small pure functions."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats as sps
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint


def wilson(passes: int, n: int, alpha: float = 0.05) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    lo, hi = proportion_confint(passes, n, alpha=alpha, method="wilson")
    return passes / n, float(lo), float(hi)


@dataclass(frozen=True)
class Paired:
    n: int
    diff: float  # P(a passes) - P(b passes)
    lo: float
    hi: float
    a_only: int
    b_only: int
    p_value: float


def paired_binary(a, b, alpha: float = 0.05) -> Paired:
    """Exact McNemar test, and Agresti-Min (2005) adjusted Wald interval for the paired difference."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("paired samples must be non-empty and the same length")
    n = a.size
    n11, n10 = int((a & b).sum()), int((a & ~b).sum())
    n01, n00 = int((~a & b).sum()), int((~a & ~b).sum())
    p = float(mcnemar([[n11, n10], [n01, n00]], exact=True).pvalue)
    m, c10, c01 = n + 2, n10 + 0.5, n01 + 0.5
    d = (c10 - c01) / m
    se = np.sqrt((c10 + c01) - (c10 - c01) ** 2 / m) / m
    z = sps.norm.ppf(1 - alpha / 2)
    return Paired(n, (n10 - n01) / n, max(-1.0, d - z * se), min(1.0, d + z * se), n10, n01, p)


def holm(p_values: list[float]) -> list[float]:
    return [float(x) for x in multipletests(p_values, method="holm")[1]] if p_values else []


def bootstrap_mean(x, n_boot: int = 5000, seed: int = 0, stat=np.mean) -> tuple[float, float, float]:
    """Percentile bootstrap over questions."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    idx = np.random.default_rng(seed).integers(0, x.size, (n_boot, x.size))
    draws = stat(x[idx], axis=1)
    return float(stat(x)), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def cohen_kappa(a, b) -> float:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float("nan") if pe == 1 else float((po - pe) / (1 - pe))


def kappa_ci(a, b, n_boot: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    idx = np.random.default_rng(seed).integers(0, a.size, (n_boot, a.size))
    with np.errstate(all="ignore"):
        draws = np.array([cohen_kappa(a[i], b[i]) for i in idx])
    return cohen_kappa(a, b), float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5))


@dataclass(frozen=True)
class JudgeQuality:
    n_pos: int
    n_neg: int
    tpr: float
    tpr_lo: float
    tpr_hi: float
    tnr: float
    tnr_lo: float
    tnr_hi: float
    kappa: float
    kappa_lo: float
    kappa_hi: float


def judge_quality(human, judge) -> JudgeQuality:
    """Agreement of the judge with human labels, where True means "pass"."""
    h, j = np.asarray(human, bool), np.asarray(judge, bool)
    return JudgeQuality(int(h.sum()), int((~h).sum()), *wilson(int((h & j).sum()), int(h.sum())),
                        *wilson(int((~h & ~j).sum()), int((~h).sum())), *kappa_ci(h, j))


def corrected_pass_rate(judge_all, human_cal, judge_cal, n_boot: int = 10000,
                        seed: int = 0) -> tuple[float, float, float]:
    """Rogan-Gladen correction of a judged pass rate, with uncertainty from both samples.

    theta = (p_judge + TNR - 1) / (TPR + TNR - 1). The bootstrap resamples the judged set and, within
    each human class, the calibration set. Returns NaNs if the judge is no better than chance.
    """
    j, h, c = (np.asarray(x, bool) for x in (judge_all, human_cal, judge_cal))
    pos, neg = c[h], ~c[~h]
    if pos.size == 0 or neg.size == 0 or pos.mean() + neg.mean() - 1 <= 0:
        return float("nan"), float("nan"), float("nan")

    def theta(p, tpr, tnr):
        return np.clip((p + tnr - 1) / (tpr + tnr - 1), 0, 1)

    rng = np.random.default_rng(seed)
    p = rng.binomial(j.size, j.mean(), n_boot) / j.size
    # Jeffreys-smoothed draws, so a perfect calibration sample does not claim zero uncertainty.
    tpr = rng.beta(pos.sum() + 0.5, pos.size - pos.sum() + 0.5, n_boot)
    tnr = rng.beta(neg.sum() + 0.5, neg.size - neg.sum() + 0.5, n_boot)
    ok = tpr + tnr - 1 > 0.05
    draws = theta(p[ok], tpr[ok], tnr[ok])
    return (float(theta(j.mean(), pos.mean(), neg.mean())),
            float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)))


def mcnemar_power(n: int, diff: float, discordant: float, alpha: float = 0.05) -> float:
    """Exact unconditional power of the exact McNemar test.

    diff is the true difference in pass rate, discordant the share of questions where arms disagree.
    """
    if not 0 < abs(diff) <= discordant <= 1:
        raise ValueError("need 0 < |diff| <= discordant <= 1")
    p10 = (discordant + abs(diff)) / 2 / discordant
    k = np.arange(n + 1)
    weight = sps.binom.pmf(k, n, discordant)
    power = 0.0
    for m, w in zip(k, weight, strict=True):
        if w < 1e-12 or m == 0:
            continue
        crit = int(sps.binom.ppf(alpha / 2, m, 0.5))  # largest c with P(X <= c) <= alpha/2
        while crit >= 0 and sps.binom.cdf(crit, m, 0.5) > alpha / 2:
            crit -= 1
        if crit >= 0:
            power += w * (sps.binom.cdf(crit, m, p10) + sps.binom.sf(m - crit - 1, m, p10))
    return float(power)


def required_n(diff: float, discordant: float, power: float = 0.8, alpha: float = 0.05) -> int:
    lo, hi = 10, 20
    while mcnemar_power(hi, diff, discordant, alpha) < power:
        lo, hi = hi, hi * 2
        if hi > 20000:
            raise ValueError("effect too small")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if mcnemar_power(mid, diff, discordant, alpha) >= power else (mid, hi)
    return hi


def cheapest_tied(costs: dict[str, float], outcomes: dict[str, np.ndarray], alpha: float = 0.05) -> dict:
    """Cheapest setup not shown to be worse than the best one (paired exact McNemar, Holm-adjusted)."""
    best = max(outcomes, key=lambda k: (np.mean(outcomes[k]), -costs[k]))
    others = [k for k in outcomes if k != best]
    tests = {k: paired_binary(outcomes[best], outcomes[k]) for k in others}
    adj = dict(zip(others, holm([tests[k].p_value for k in others]), strict=True))
    tied = [best] + [k for k in others if adj[k] >= alpha]
    return {"best": best, "tied": sorted(tied, key=costs.get), "pick": min(tied, key=costs.get), "p_adjusted": adj}
