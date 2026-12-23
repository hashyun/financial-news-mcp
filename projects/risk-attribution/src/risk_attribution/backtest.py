"""VaR and ES backtests: Kupiec POF, Christoffersen independence / conditional coverage, Acerbi-Szekely Z2."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.special import xlogy


@dataclass
class TestResult:
    __test__ = False  # not a pytest class
    name: str
    stat: float
    pvalue: float
    detail: dict

    def reject(self, alpha: float = 0.05) -> bool:
        return bool(self.pvalue < alpha)


def kupiec_pof(violations, level: float) -> TestResult:
    """Proportion-of-failures (unconditional coverage) test, Kupiec (1995).

    LR_uc = -2 ln[(1-p)^(T-x) p^x] + 2 ln[(1-x/T)^(T-x) (x/T)^x] ~ chi2(1),  p = 1 - level.
    """
    v = np.asarray(violations, bool)
    T, x = len(v), int(v.sum())
    p = 1.0 - level
    phat = x / T
    ll0 = xlogy(T - x, 1 - p) + xlogy(x, p)
    ll1 = xlogy(T - x, 1 - phat) + xlogy(x, phat)
    lr = max(-2.0 * (ll0 - ll1), 0.0)
    return TestResult("kupiec_pof", float(lr), float(stats.chi2.sf(lr, 1)),
                      {"n": T, "violations": x, "expected": T * p, "rate": phat})


def christoffersen_independence(violations) -> TestResult:
    """First-order Markov independence test, Christoffersen (1998).

    With transition counts n_ij (i -> j), pi_01 = n01/(n00+n01), pi_11 = n11/(n10+n11),
    pi = (n01+n11)/sum n_ij:
    LR_ind = -2 ln[(1-pi)^(n00+n10) pi^(n01+n11)]
             + 2 ln[(1-pi01)^n00 pi01^n01 (1-pi11)^n10 pi11^n11] ~ chi2(1).
    """
    v = np.asarray(violations, bool).astype(int)
    a, b = v[:-1], v[1:]
    n00 = int(np.sum((a == 0) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n11 = int(np.sum((a == 1) & (b == 1)))
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    ll0 = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    ll1 = xlogy(n00, 1 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1 - pi11) + xlogy(n11, pi11)
    lr = max(-2.0 * (ll0 - ll1), 0.0)
    return TestResult("christoffersen_ind", float(lr), float(stats.chi2.sf(lr, 1)),
                      {"n00": n00, "n01": n01, "n10": n10, "n11": n11, "pi01": pi01, "pi11": pi11})


def christoffersen_cc(violations, level: float) -> TestResult:
    """Conditional coverage: LR_cc = LR_uc + LR_ind ~ chi2(2) (Christoffersen 1998).

    As usual in practice LR_uc uses all T observations and LR_ind the T-1 transitions.
    """
    uc, ind = kupiec_pof(violations, level), christoffersen_independence(violations)
    lr = uc.stat + ind.stat
    return TestResult("christoffersen_cc", float(lr), float(stats.chi2.sf(lr, 2)),
                      {"lr_uc": uc.stat, "lr_ind": ind.stat})


def z2_statistic(losses, var, es, level: float) -> float:
    """Acerbi & Szekely (2014), "Backtesting expected shortfall", Test 2.

    In their notation (X = P&L, alpha = tail probability)
      Z2 = sum_t X_t I_t / (T alpha ES_t) + 1,  I_t = 1{X_t + VaR_t < 0}.
    With losses L = -X and p = 1 - level:  Z2 = 1 - sum_t L_t I_t / (T p ES_t).
    E[Z2] = 0 if VaR and ES are correct; Z2 < 0 when tail risk is understated.
    """
    L, v, e = (np.asarray(a, float) for a in (losses, var, es))
    hit = L > v
    return float(1.0 - np.sum(L * hit / e) / (len(L) * (1.0 - level)))


def acerbi_szekely_z2(losses, var, es, level: float, n_sim: int = 2000, dist: str = "normal",
                      df: float = 5.0, seed: int = 0) -> TestResult:
    """Z2 with a Monte Carlo p-value (one-sided: H1 = ES understated).

    The paper simulates from the model's predictive distributions. Non-parametric
    forecasters (historical, FHS) do not hand one over, so H0 is taken to be a
    location-scale family calibrated day by day to the forecast pair:
      L_t = m_t + s_t eps,  s_t = (ES_t - VaR_t)/(e - q),  m_t = VaR_t - s_t q,
    where q, e are the VaR and ES of eps (standard normal or Student-t). The
    paper reports that Z2 critical values are stable across tail shapes
    (about -0.70 at 5% and -1.8 at 0.01% for the 2.5% tail), which is also returned
    as ``fixed_5pct_reject``.
    """
    L, v, e = (np.asarray(a, float) for a in (losses, var, es))
    T, p = len(L), 1.0 - level
    z2 = z2_statistic(L, v, e, level)
    if dist == "normal":
        q = stats.norm.ppf(level)
        es_eps = stats.norm.pdf(q) / p
        draw = lambda rng, size: rng.standard_normal(size)  # noqa: E731
    elif dist == "t":
        q = stats.t.ppf(level, df)
        es_eps = stats.t.pdf(q, df) / p * (df + q ** 2) / (df - 1.0)   # McNeil, Frey & Embrechts (2015), ex. 2.15
        draw = lambda rng, size: rng.standard_t(df, size)  # noqa: E731
    else:
        raise ValueError(f"unknown dist: {dist!r}")
    s = np.maximum(e - v, 1e-12) / (es_eps - q)
    m = v - s * q
    rng = np.random.default_rng(seed)
    sims = np.empty(n_sim)
    chunk = max(1, min(n_sim, 2_000_000 // max(T, 1)))
    for i in range(0, n_sim, chunk):
        eps = draw(rng, (min(chunk, n_sim - i), T))
        Ls = m + s * eps
        sims[i:i + eps.shape[0]] = 1.0 - np.sum(Ls * (eps > q) / e, axis=1) / (T * p)
    pval = float((np.sum(sims <= z2) + 1.0) / (n_sim + 1.0))
    return TestResult("acerbi_szekely_z2", z2, pval,
                      {"n": T, "violations": int(np.sum(L > v)), "expected": T * p,
                       "fixed_5pct_reject": bool(z2 < -0.70), "h0_dist": dist})


def basel_traffic_light(violations_250: int) -> str:
    """Basel (1996) supervisory zones for 99% VaR over 250 days: green <= 4, yellow 5-9, red >= 10."""
    return "green" if violations_250 <= 4 else ("yellow" if violations_250 <= 9 else "red")
