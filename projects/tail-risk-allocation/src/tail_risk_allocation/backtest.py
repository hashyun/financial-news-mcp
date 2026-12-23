"""Walk-forward VaR validation without lookahead.

At each refit date the models see only the previous ``window`` returns; the
forecasts for the following ``step`` days use parameters from that fit and, for
the volatility-filtered and regime methods, only data dated before the forecast
day.  Violations are then counted out of sample and tested:

* Kupiec (1995) proportion-of-failures test of unconditional coverage,
* Christoffersen (1998, Int. Econ. Rev. 39) test of independence of violations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy

from .pot import fit_pot
from .regimes import fit_regime_tails
from .volfilter import ewma_filter

METHODS = ("normal", "historical", "evt", "cond_normal", "cond_evt", "regime_evt")


def kupiec_pof(n: int, x: int, p: float) -> tuple[float, float]:
    """Kupiec proportion-of-failures LR statistic and p-value (chi-square, 1 df).

    LR = -2 log[ (1-p)^(n-x) p^x / ((1-x/n)^(n-x) (x/n)^x) ].
    """
    if n <= 0:
        return float("nan"), float("nan")
    phat = x / n
    ll0 = xlogy(n - x, 1.0 - p) + xlogy(x, p)
    ll1 = xlogy(n - x, 1.0 - phat) + xlogy(x, phat)
    lr = max(-2.0 * float(ll0 - ll1), 0.0)
    return lr, float(stats.chi2.sf(lr, 1))


def christoffersen_independence(hits: np.ndarray) -> tuple[float, float]:
    """Christoffersen (1998) LR test that a violation today does not predict one tomorrow."""
    h = np.asarray(hits, dtype=int)
    if h.size < 2:
        return float("nan"), float("nan")
    a, b = h[:-1], h[1:]
    n00 = int(np.sum((a == 0) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n11 = int(np.sum((a == 1) & (b == 1)))
    if n01 + n11 == 0:
        return 0.0, 1.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    ll0 = xlogy(n00 + n10, 1.0 - pi) + xlogy(n01 + n11, pi)
    ll1 = xlogy(n00, 1.0 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1.0 - pi11) + xlogy(n11, pi11)
    lr = max(-2.0 * float(ll0 - ll1), 0.0)
    return lr, float(stats.chi2.sf(lr, 1))


@dataclass
class WalkForward:
    var: dict[tuple[str, float], pd.Series]  # (method, level) -> VaR forecasts
    es: dict[tuple[str, float], pd.Series]
    losses: pd.Series
    summary: pd.DataFrame


def walk_forward_var(
    returns: pd.Series,
    levels: tuple[float, ...] = (0.99, 0.995),
    window: int = 1000,
    step: int = 21,
    methods: tuple[str, ...] = METHODS,
    covariate: pd.Series | None = None,
    regime_quantiles: tuple[float, ...] = (0.5, 0.8),
    threshold_quantile: float = 0.90,
    lam: float = 0.94,
    min_exceedances: int = 25,
) -> WalkForward:
    """Out-of-sample one-day VaR forecasts and violation counts.

    Methods:
      normal        mean and standard deviation of the window, normal quantile
      historical    empirical quantile of the window
      evt           POT on the window's losses (unconditional)
      cond_normal   EWMA volatility times the normal quantile
      cond_evt      EWMA volatility times the POT quantile of the filtered
                    residuals (McNeil & Frey 2000 with EWMA instead of GARCH)
      regime_evt    POT by uncertainty regime; cut points are quantiles of the
                    covariate inside the window, the forecast day's regime uses
                    the covariate value attached to that day (which must already
                    be lagged, see ``regimes.prepare_uncertainty``)

    The threshold is a fixed quantile of each window, so no threshold is tuned
    on data the forecast is later tested against.
    """
    r = returns.dropna()
    x = r.to_numpy(dtype=float)
    loss = -x
    n = x.size
    if n <= window + 1:
        raise ValueError(f"need more than window + 1 = {window + 1} observations, got {n}")
    methods = tuple(m for m in methods if m != "regime_evt" or covariate is not None)
    cov = covariate.reindex(r.index).to_numpy(dtype=float) if covariate is not None else None
    var = {(m, q): np.full(n, np.nan) for m in methods for q in levels}
    es = {(m, q): np.full(n, np.nan) for m in methods for q in levels}
    burn = 20

    for t0 in range(window, n, step):
        t1 = min(t0 + step, n)
        fwd = slice(t0, t1)
        tr = x[t0 - window:t0]
        ltr = -tr
        if "normal" in methods:
            mu, sd = tr.mean(), tr.std(ddof=1)
            for q in levels:
                z = stats.norm.ppf(q)
                var[("normal", q)][fwd] = -mu + sd * z
                es[("normal", q)][fwd] = -mu + sd * stats.norm.pdf(z) / (1.0 - q)
        if "historical" in methods:
            for q in levels:
                v = float(np.quantile(ltr, q))
                var[("historical", q)][fwd] = v
                es[("historical", q)][fwd] = float(ltr[ltr >= v].mean())
        pooled = None
        if "evt" in methods or "regime_evt" in methods:
            pooled = fit_pot(ltr, quantile=threshold_quantile)
        if "evt" in methods:
            for q in levels:
                var[("evt", q)][fwd] = pooled.var(q)
                es[("evt", q)][fwd] = pooled.es(q)
        if "cond_normal" in methods or "cond_evt" in methods:
            filt = ewma_filter(x[t0 - window:t1], lam=lam)  # sigma[t] uses data before t only
            sig_fwd = filt.sigma[window:]
            if "cond_normal" in methods:
                for q in levels:
                    z = stats.norm.ppf(q)
                    var[("cond_normal", q)][fwd] = sig_fwd * z
                    es[("cond_normal", q)][fwd] = sig_fwd * stats.norm.pdf(z) / (1.0 - q)
            if "cond_evt" in methods:
                tail = fit_pot(-filt.resid[burn:window], quantile=threshold_quantile)
                for q in levels:
                    var[("cond_evt", q)][fwd] = sig_fwd * tail.var(q)
                    es[("cond_evt", q)][fwd] = sig_fwd * tail.es(q)
        if "regime_evt" in methods:
            ctr = cov[t0 - window:t0]
            ok = np.isfinite(ctr)
            for q in levels:
                var[("regime_evt", q)][fwd] = pooled.var(q)
                es[("regime_evt", q)][fwd] = pooled.es(q)
            if ok.sum() >= window // 2:
                cuts = np.quantile(ctr[ok], regime_quantiles)
                code = np.where(ok, np.searchsorted(cuts, np.where(ok, ctr, 0.0), side="right"), -1)
                labels = np.array([f"r{c}" if c >= 0 else None for c in code], dtype=object)
                tails = fit_regime_tails(ltr, labels, pooled.threshold, min_exceedances=min_exceedances)
                cf = cov[fwd]
                code_f = np.where(np.isfinite(cf), np.searchsorted(cuts, np.nan_to_num(cf), side="right"), -1)
                for c in np.unique(code_f[code_f >= 0]):
                    fit = tails.by_regime.get(f"r{c}")
                    if fit is None:
                        continue
                    sel = np.arange(t0, t1)[code_f == c]
                    for q in levels:
                        if q >= 1.0 - fit.zeta:
                            var[("regime_evt", q)][sel] = fit.var(q)
                            es[("regime_evt", q)][sel] = fit.es(q)

    rows = []
    test = slice(window, n)
    lt = loss[test]
    for m in methods:
        for q in levels:
            v = var[(m, q)][test]
            e = es[(m, q)][test]
            hits = lt > v
            x_hit = int(hits.sum())
            _, p_uc = kupiec_pof(lt.size, x_hit, 1.0 - q)
            _, p_ind = christoffersen_independence(hits)
            es_ratio = float(lt[hits].mean() / e[hits].mean()) if x_hit and np.isfinite(e[hits]).all() else np.nan
            rows.append({
                "method": m, "level": q, "days": lt.size, "expected": lt.size * (1.0 - q),
                "violations": x_hit, "ratio": x_hit / (lt.size * (1.0 - q)),
                "kupiec_p": p_uc, "indep_p": p_ind, "loss_over_es": es_ratio,
            })
    idx = r.index
    return WalkForward(
        var={k: pd.Series(v, index=idx) for k, v in var.items()},
        es={k: pd.Series(v, index=idx) for k, v in es.items()},
        losses=pd.Series(loss, index=idx),
        summary=pd.DataFrame(rows),
    )
