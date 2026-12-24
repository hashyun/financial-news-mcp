"""Partial pooling of regime tails: shrink each regime toward the pooled fit.

Why: with a common threshold a regime holds a few dozen exceedances, so its own
GPD shape is very noisy (se(xi) is about (1 + xi) / sqrt(N)), and a hard split
into regimes can forecast worse than no split at all.  The two extremes are
"every regime on its own" and "one tail for all"; the estimators here move
continuously between them with one number each for the GPD and for the
exceedance rate.

GPD parameters - weighted likelihood.  Regime r maximises

    sum_{i in r} log g(y_i; xi, beta)  +  (lam / N) * sum_{all i} log g(y_i; xi, beta),

N = number of pooled exceedances.  The second term is the pooled likelihood
raised to the power lam / N, i.e. a power prior (Ibrahim & Chen 2000, Statist.
Sci. 15) built from the pooled sample and worth ``lam`` exceedances; the same
estimator is a relevance-weighted likelihood (Hu & Zidek 2002, Canad. J.
Statist. 30).  lam = 0 is the regime's own MLE, lam -> infinity the pooled MLE,
and the effective sample size is N_r + lam.  (The regime's own exceedances are
also part of the pooled sample, so they carry weight 1 + lam / N.)

Exceedance rate - beta-binomial.  With N_r exceedances in n_r days and pooled
rate zeta_0,

    zeta_r = (N_r + lam_rate) / (n_r + lam_rate / zeta_0),

the posterior mean under a Beta(lam_rate, lam_rate (1 - zeta_0) / zeta_0) prior,
again worth ``lam_rate`` pseudo-exceedances at the pooled rate.

Neither lam is estimated in sample.  They are chosen out of sample by the
walk-forward in ``backtest.py`` ("follow the leader" on the predictive log
score), and that choice is what the report uses.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .gpd import GPDFit, fit_gpd_mle_batch, gpd_information_logscale, gpd_loglik
from .pot import TailFit, fit_pot, gpd_es, gpd_var

LAMBDA_GRID: tuple[float, ...] = (0.0, 10.0, 25.0, 50.0, 100.0, 200.0, 400.0, np.inf)


def shrunk_gpd_params(
    excess: np.ndarray, codes: np.ndarray, n_regimes: int, lams: tuple[float, ...] = LAMBDA_GRID,
    xi_bounds: tuple[float, float] = (-0.5, 2.0), min_own: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted-likelihood GPD estimates for every (lam, regime) pair.

    ``excess`` are the pooled excesses, ``codes`` the regime (0..n_regimes-1,
    or -1 for unlabelled days) of each.  Returns (xi, beta) of shape
    (len(lams), n_regimes).  A regime with fewer than ``min_own`` exceedances
    cannot be fitted at lam = 0 and gets the pooled estimate there.
    """
    y = np.asarray(excess, dtype=float)
    codes = np.asarray(codes)
    n = y.size
    own = np.stack([(codes == r).astype(float) for r in range(n_regimes)])  # (R, N)
    rows = []
    for lam in lams:
        if np.isinf(lam):
            w = np.ones((n_regimes, n))
        else:
            w = own + lam / n
            short = own.sum(axis=1) < min_own
            if lam == 0.0 and short.any():
                w[short] = 1.0
        rows.append(w)
    w_all = np.concatenate(rows, axis=0)
    xi, beta = fit_gpd_mle_batch(np.broadcast_to(y, w_all.shape), xi_bounds, weights=w_all)
    return xi.reshape(len(lams), n_regimes), beta.reshape(len(lams), n_regimes)


def shrunk_rates(n_exc: np.ndarray, n_days: np.ndarray, zeta0: float,
                 lams: tuple[float, ...] = LAMBDA_GRID) -> np.ndarray:
    """Beta-binomial shrunk exceedance rates, shape (len(lams), n_regimes)."""
    n_exc = np.asarray(n_exc, dtype=float)
    n_days = np.asarray(n_days, dtype=float)
    out = np.empty((len(lams), n_exc.size))
    for k, lam in enumerate(lams):
        if np.isinf(lam):
            out[k] = zeta0
        else:
            with np.errstate(invalid="ignore", divide="ignore"):
                z = (n_exc + lam) / (n_days + lam / zeta0)
            out[k] = np.where(np.isfinite(z), z, zeta0)  # empty regime and lam = 0
    return out


@dataclass
class ShrinkageChoice:
    """Shrinkage picked out of sample (see ``backtest.walk_forward_var``)."""

    lam_gpd: float
    lam_rate: float
    source: str = "default"  # "walk-forward" when chosen from forecast scores
    scores_gpd: dict | None = None  # cumulative out-of-sample log score by lam
    scores_rate: dict | None = None


def fit_regime_tails_shrunk(
    losses: np.ndarray,
    labels: np.ndarray,
    threshold: float,
    names: list[str],
    lam_gpd: float,
    lam_rate: float,
    xi_bounds: tuple[float, float] = (-0.5, 2.0),
) -> dict[str, TailFit]:
    """Partially pooled POT fit per regime (module docstring).

    Each returned ``TailFit`` carries the shrunk (xi, beta), the shrunk
    exceedance rate in ``rate`` and the ingredients of its approximate
    interval in ``shrink``.  ``excesses`` are the regime's own excesses.
    """
    x = np.asarray(losses, dtype=float)
    lab = np.asarray(labels, dtype=object)
    ok = np.isfinite(x) & np.array([isinstance(v, str) for v in lab])
    x, lab = x[ok], lab[ok]
    pooled = fit_pot(x, threshold=threshold, xi_bounds=xi_bounds)
    exceed = x > threshold
    code_all = np.full(x.size, -1)
    for r, name in enumerate(names):
        code_all[lab == name] = r
    y = x[exceed] - threshold
    xi, beta = shrunk_gpd_params(y, code_all[exceed], len(names), (lam_gpd,), xi_bounds)
    n_r = np.array([np.sum(code_all == r) for r in range(len(names))])
    k_r = np.array([np.sum((code_all == r) & exceed) for r in range(len(names))])
    zeta = shrunk_rates(k_r, n_r, pooled.zeta, (lam_rate,))[0]
    out: dict[str, TailFit] = {}
    for r, name in enumerate(names):
        if n_r[r] == 0:
            continue
        own = y[code_all[exceed] == r]
        eff = float(pooled.n_exc) if np.isinf(lam_gpd) else float(k_r[r] + lam_gpd)
        info = gpd_information_logscale(max(float(xi[0, r]), -0.45)) * max(eff, 1.0)
        cov_log = np.linalg.inv(info)
        b = float(beta[0, r])
        jac = np.diag([1.0, b])  # (xi, log beta) -> (xi, beta)
        gpd = GPDFit(xi=float(xi[0, r]), beta=b,
                     loglik=gpd_loglik(own, float(xi[0, r]), b) if own.size else float("nan"),
                     n=int(k_r[r]), cov=jac @ cov_log @ jac, method="weighted-likelihood")
        if np.isinf(lam_rate):
            prior = (float(pooled.n_exc), float(pooled.n - pooled.n_exc))
        else:
            prior = (float(k_r[r] + lam_rate),
                     float(n_r[r] - k_r[r] + lam_rate * (1.0 - pooled.zeta) / pooled.zeta))
        out[name] = TailFit(
            threshold=float(threshold), n=int(n_r[r]), n_exc=int(k_r[r]), gpd=gpd, excesses=own,
            n_clusters=int(k_r[r]), rate=float(zeta[r]),
            shrink={"lam_gpd": float(lam_gpd), "lam_rate": float(lam_rate), "eff_n": eff,
                    "cov_log": cov_log, "rate_beta": prior},
        )
    return out


def shrunk_interval(fit: TailFit, q: float, level: float = 0.95, n_draws: int = 4000,
                    seed: int | None = 0) -> dict[str, tuple[float, float]]:
    """Approximate posterior intervals for xi, VaR_q and ES_q of a partially pooled fit.

    (xi, log beta) is drawn from a normal centred at the estimate with covariance
    [(N_r + lam) I(xi)]^{-1}, I the expected information of one exceedance, and
    the exceedance rate from its Beta posterior; VaR and ES are recomputed for
    each draw and the equal-tailed quantiles reported.  This conditions on lam
    and on the pooled fit as if they were known, so the intervals are narrower
    than a full treatment would give.  They are an indication, not a guarantee;
    the plain-MLE row of the same table has the profile-likelihood interval.
    """
    if fit.shrink is None:
        raise ValueError("not a partially pooled fit")
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal([fit.xi, np.log(fit.beta)], fit.shrink["cov_log"], size=n_draws)
    xi = np.clip(draws[:, 0], -0.5, 2.0)
    beta = np.exp(draws[:, 1])
    a, b = fit.shrink["rate_beta"]
    zeta = stats.beta.rvs(max(a, 1e-6), max(b, 1e-6), size=n_draws, random_state=rng)
    zeta = np.maximum(zeta, 1e-12)
    var = np.array([gpd_var(q, fit.threshold, x, bb, z) for x, bb, z in zip(xi, beta, zeta)])
    es = np.array([gpd_es(q, fit.threshold, x, bb, z) for x, bb, z in zip(xi, beta, zeta)])
    alo, ahi = (1.0 - level) / 2.0, 1.0 - (1.0 - level) / 2.0
    return {"xi": (float(np.quantile(xi, alo)), float(np.quantile(xi, ahi))),
            "var": (float(np.quantile(var, alo)), float(np.quantile(var, ahi))),
            "es": (float(np.quantile(es, alo)), float(np.quantile(es, ahi)))}
