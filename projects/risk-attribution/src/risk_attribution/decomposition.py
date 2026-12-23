"""Euler (marginal / component) risk contributions to volatility and Expected Shortfall.

Volatility and ES are positively homogeneous of degree one in the weights, so
by Euler's theorem  R(w) = sum_i w_i dR/dw_i  and the component contributions
add up to the total (Litterman 1996, "Hot spots and hedges"; Tasche 1999,
"Risk contributions and performance measurement").
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import TRADING_DAYS


def vol_contributions(weights: pd.Series, cov: pd.DataFrame, periods: int = TRADING_DAYS) -> pd.DataFrame:
    """sigma_p = sqrt(w'Sw); MCR_i = (Sw)_i / sigma_p; CCR_i = w_i MCR_i; sum_i CCR_i = sigma_p."""
    w = weights.reindex(cov.index).to_numpy(float)
    S = cov.to_numpy(float)
    sw = S @ w
    sigma = float(np.sqrt(w @ sw))
    mcr = sw / sigma * np.sqrt(periods)
    ccr = w * mcr
    return pd.DataFrame(
        {"weight": w, "marginal": mcr, "component": ccr, "pct": ccr / ccr.sum()}, index=cov.index
    )


def tail_weights(losses: np.ndarray, level: float) -> np.ndarray:
    """Observation weights of the empirical ES estimator; they sum to one.

    ES_alpha = (1/(1-alpha)) * integral_alpha^1 q_u du evaluated on the
    empirical distribution (Acerbi & Tasche 2002, "On the coherence of expected
    shortfall", eq. 3.3 / Rockafellar & Uryasev 2002): the floor(k) worst
    losses get weight 1/k and the next one the fractional remainder, k = T(1-alpha).
    """
    losses = np.asarray(losses, float)
    T = len(losses)
    k = T * (1.0 - level)
    order = np.argsort(-losses, kind="stable")
    w = np.zeros(T)
    if k <= 1.0:
        w[order[0]] = 1.0
        return w
    full = int(np.floor(k + 1e-12))
    w[order[:full]] = 1.0 / k
    if full < T and k - full > 1e-12:
        w[order[full]] = (k - full) / k
    return w


def es_contributions_historical(asset_returns: pd.DataFrame, weights: pd.Series, level: float) -> pd.DataFrame:
    """Euler ES contributions: w_i * E[-r_i | portfolio loss in the tail] (Tasche 2002, "Expected
    shortfall and beyond"). Uses the same tail weights as the portfolio ES, so the sum is exact."""
    w = weights.reindex(asset_returns.columns).to_numpy(float)
    R = asset_returns.to_numpy(float)
    tw = tail_weights(-(R @ w), level)
    marginal = -(tw @ R)
    comp = w * marginal
    return pd.DataFrame({"weight": w, "marginal": marginal, "component": comp, "pct": comp / comp.sum()},
                        index=asset_returns.columns)


def es_contributions_normal(weights: pd.Series, mean: pd.Series, cov: pd.DataFrame, level: float) -> pd.DataFrame:
    """Under joint normality ES = -w'mu + sigma_p phi(z)/(1-alpha), so
    dES/dw_i = -mu_i + (Sw)_i / sigma_p * phi(z)/(1-alpha) (McNeil, Frey & Embrechts 2015, sec. 8.5)."""
    w = weights.reindex(cov.index).to_numpy(float)
    mu = mean.reindex(cov.index).to_numpy(float)
    sw = cov.to_numpy(float) @ w
    sigma = np.sqrt(w @ sw)
    k = stats.norm.pdf(stats.norm.ppf(level)) / (1.0 - level)
    marginal = -mu + sw / sigma * k
    comp = w * marginal
    return pd.DataFrame({"weight": w, "marginal": marginal, "component": comp, "pct": comp / comp.sum()},
                        index=cov.index)
