"""Time-varying view: rolling beta, rolling risk contributions, EWMA covariance and an
EWMA-correlation ("DCC-lite") covariance to set against the static Ledoit-Wolf window."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import TRADING_DAYS
from .covariance import ledoit_wolf
from .decomposition import vol_contributions
from .var import ewma_vol


def rolling_beta(port: pd.Series, bench: pd.Series, window: int) -> pd.Series:
    """Beta over a trailing window, Cov/Var with ddof=1; the first window-1 values are NaN."""
    cov = port.rolling(window).cov(bench)
    return (cov / bench.rolling(window).var()).rename("beta")


def ewma_cov(returns, lam: float = 0.94, init_window: int = 20) -> np.ndarray:
    """One-day-ahead EWMA covariance forecast (RiskMetrics Technical Document 1996, sec. 5.2):
    S_(t+1) = lam S_t + (1 - lam) r_t r_t', zero mean, seeded with the second-moment matrix of the
    first ``init_window`` rows. Effective sample is about 1/(1-lam) days (17 for 0.94)."""
    X = np.asarray(returns, float)
    S = X[:init_window].T @ X[:init_window] / min(init_window, len(X))
    for x in X:
        S = lam * S + (1.0 - lam) * np.outer(x, x)
    return S


def ewma_corr_cov(returns, lam_vol: float = 0.94, lam_corr: float = 0.97, init_window: int = 20) -> np.ndarray:
    """"DCC-lite": EWMA volatilities with ``lam_vol`` and an EWMA correlation of the devolatilised
    returns with a slower ``lam_corr``.

    eps_t = r_t / sigma_t (sigma_t uses data up to t-1), Q_(t+1) = lam_corr Q_t + (1 - lam_corr) eps_t eps_t',
    R = diag(Q)^(-1/2) Q diag(Q)^(-1/2), Sigma = D R D with D the next-day EWMA volatilities.
    This is the exponential-smoother form of the correlation recursion in Engle (2002), "Dynamic
    conditional correlation", JBES 20(3), i.e. DCC with a = 1 - lam_corr, b = lam_corr and no mean
    reversion; nothing is estimated by maximum likelihood, the two decay factors are fixed.
    """
    X = np.asarray(returns, float)
    sig = np.column_stack([ewma_vol(X[:, j], lam_vol, init_window) for j in range(X.shape[1])])   # (T+1) x N
    eps = X / np.maximum(sig[:-1], 1e-12)
    Q = eps[:init_window].T @ eps[:init_window] / min(init_window, len(eps))
    for e in eps:
        Q = lam_corr * Q + (1.0 - lam_corr) * np.outer(e, e)
    d = np.sqrt(np.maximum(np.diag(Q), 1e-18))
    R = Q / np.outer(d, d)
    return R * np.outer(sig[-1], sig[-1])


def _shares(weights: pd.Series, cov: np.ndarray) -> tuple[float, np.ndarray]:
    w = weights.to_numpy(float)
    sw = cov @ w
    var = float(w @ sw)
    return float(np.sqrt(var * TRADING_DAYS)), w * sw / var


def compare_cov_models(asset_returns: pd.DataFrame, weights: pd.Series, lw_cov: pd.DataFrame, lam: float,
                       lam_corr: float, vol_gap: float = 0.25, share_gap: float = 0.10) -> dict[str, Any]:
    """Portfolio volatility and risk shares under three covariance estimates and whether they disagree.

    ``material`` is set when the EWMA or EWMA-correlation portfolio volatility is more than ``vol_gap``
    (relative) away from the static one, or when a holding's share moves by more than ``share_gap``.
    A change of the largest contributor is mentioned only together with such a gap: among holdings
    with similar shares the ranking flips from noise alone. EWMA with lambda 0.94 has an effective
    sample of about 17 days, so these flags do fire on stationary data now and then (see the tests).
    """
    X = asset_returns[weights.index].to_numpy(float)
    covs = {"lw": lw_cov.loc[weights.index, weights.index].to_numpy(float),
            "ewma": ewma_cov(X, lam), "ewma_corr": ewma_corr_cov(X, lam, lam_corr)}
    vols, shares = {}, {}
    for name, c in covs.items():
        vols[name], shares[name] = _shares(weights, c)
    sh = pd.DataFrame(shares, index=weights.index)
    reasons = []
    for alt, label in (("ewma", "EWMA"), ("ewma_corr", "EWMA 상관")):
        gap = vols[alt] / vols["lw"] - 1.0
        if abs(gap) > vol_gap:
            reasons.append(f"{label} 기준 연 변동성 {vols[alt]:.1%} 가 정적 추정 {vols['lw']:.1%} 보다 "
                           f"{abs(gap):.0%} {'높다' if gap > 0 else '낮다'}")
        diff = (sh[alt] - sh["lw"])
        t = diff.abs().idxmax()
        if abs(diff[t]) > share_gap:
            reasons.append(f"{label} 기준 위험 기여 비율이 가장 크게 달라지는 종목은 {{{t}}} ({sh.loc[t, 'lw']:.1%} → {sh.loc[t, alt]:.1%})")
            if sh[alt].idxmax() != sh["lw"].idxmax():
                reasons.append(f"{label} 기준으로는 최대 위험 기여 종목이 {{{sh['lw'].idxmax()}}} 에서 {{{sh[alt].idxmax()}}} 로 바뀐다")
    return {"vols": vols, "shares": sh, "material": bool(reasons), "reasons": reasons,
            "lambda": lam, "lambda_corr": lam_corr}


def rolling_contributions(asset_returns: pd.DataFrame, bench: pd.Series, weights: pd.Series, window: int,
                          lookbacks: list[int], target: str = "constant_correlation") -> dict[str, Any]:
    """Risk shares, model volatility and beta recomputed on trailing windows ending today and
    ``lookbacks`` trading days ago, always with today's weights (so changes come from the market,
    not from trading). Lookbacks without a full window of data are skipped."""
    T = len(asset_returns)
    shares, vols, betas, dates = {}, {}, {}, {}
    for lb in [0, *sorted(set(int(x) for x in lookbacks if x > 0))]:
        end = T - lb
        if end - window < 0:
            continue
        A = asset_returns.iloc[end - window:end]
        b = bench.iloc[end - window:end].to_numpy(float)
        cov, _ = ledoit_wolf(A, target)
        vc = vol_contributions(weights, cov)
        port = A[weights.index].to_numpy(float) @ weights.to_numpy(float)
        shares[lb], vols[lb] = vc["pct"], float(vc["component"].sum())
        betas[lb] = float(np.cov(port, b, ddof=1)[0, 1] / np.var(b, ddof=1))
        dates[lb] = asset_returns.index[end - 1]
    return {"shares": pd.DataFrame(shares), "vols": vols, "betas": betas, "dates": dates, "window": window}
