"""Drawdown risk: maximum drawdown, Conditional Drawdown at Risk and a bootstrap of the 1-year maximum drawdown."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .decomposition import tail_weights


def drawdown_series(returns, compounded: bool = True) -> np.ndarray:
    """Drawdown after each return, as a non-negative number.

    compounded=True : 1 - W_t / max_{s<=t} W_s with W = cumprod(1 + r), W_0 = 1 (fraction of the peak).
    compounded=False: max_{s<=t} C_s - C_t with C = cumsum(r), C_0 = 0, the uncompounded definition of
    Chekhlov, Uryasev & Zabarankin (2005), which is linear in the portfolio weights along a fixed path.
    """
    r = np.asarray(returns, float)
    if compounded:
        wealth = np.cumprod(1.0 + r)
        peak = np.maximum(np.maximum.accumulate(wealth), 1.0)
        return 1.0 - wealth / peak
    cum = np.cumsum(r)
    peak = np.maximum(np.maximum.accumulate(cum), 0.0)
    return peak - cum


def max_drawdown_info(returns: pd.Series) -> dict[str, Any]:
    """Largest peak-to-trough loss on compounded wealth, with its dates, and the drawdown at the last date."""
    dd = drawdown_series(returns.to_numpy(float))
    wealth = np.concatenate([[1.0], np.cumprod(1.0 + returns.to_numpy(float))])
    trough = int(np.argmax(dd))
    peak = int(np.argmax(wealth[: trough + 2]))          # index into wealth (0 = before the first return)
    idx = returns.index
    return {
        "max_drawdown": float(dd[trough]),
        "peak_date": idx[peak - 1] if peak > 0 else idx[0],
        "trough_date": idx[trough],
        "days_to_trough": trough + 1 - peak,
        "current_drawdown": float(dd[-1]),
    }


def cdar(returns, level: float, compounded: bool = False) -> float:
    """Conditional Drawdown at Risk: the mean of the worst (1 - level) share of the drawdowns along the
    sample path (Chekhlov, Uryasev & Zabarankin 2005, "Drawdown measure in portfolio optimization",
    IJTAF 8(1)). A fractional number of observations is handled as in the empirical ES (the last
    one gets the remainder). level -> 1 gives the maximum drawdown, level = 0 the average drawdown."""
    dd = drawdown_series(returns, compounded)
    return float(tail_weights(dd, level) @ dd)


def cdar_contributions(asset_returns: pd.DataFrame, weights: pd.Series, level: float) -> pd.DataFrame:
    """Euler split of the uncompounded CDaR by holding.

    With C_i the cumulative (uncompounded) return of asset i and tau(t) the date of the portfolio's
    running peak, the drawdown at t is sum_i w_i (C_i,tau(t) - C_i,t), linear in w for a fixed path, so
    CDaR = sum_i w_i sum_t q_t (C_i,tau(t) - C_i,t) with q the tail weights. The components add up exactly.
    """
    w = weights.reindex(asset_returns.columns).to_numpy(float)
    R = asset_returns.to_numpy(float)
    C = np.vstack([np.zeros(R.shape[1]), np.cumsum(R, axis=0)])        # row 0 = start
    cp = C @ w
    peak_idx = np.zeros(len(cp), dtype=int)
    best = 0
    for t in range(1, len(cp)):
        if cp[t] > cp[best]:
            best = t
        peak_idx[t] = best
    dd_assets = (C[peak_idx] - C)[1:]                                    # T x N
    dd = dd_assets @ w
    q = tail_weights(dd, level)
    marginal = q @ dd_assets
    comp = w * marginal
    total = comp.sum()
    return pd.DataFrame({"weight": w, "marginal": marginal, "component": comp,
                         "pct": comp / total if total > 0 else np.zeros_like(comp)}, index=asset_returns.columns)


def stationary_bootstrap_indices(n_obs: int, horizon: int, n_sim: int, block: float,
                                 rng: np.random.Generator) -> np.ndarray:
    """Index matrix (n_sim x horizon) of the stationary bootstrap (Politis & Romano 1994): each path
    starts at a random date and, at every step, restarts at a new random date with probability 1/block,
    otherwise moves on to the next date (wrapping around). Mean block length = ``block``."""
    restart = rng.random((n_sim, horizon)) < 1.0 / max(block, 1.0)
    restart[:, 0] = True
    starts = rng.integers(0, n_obs, (n_sim, horizon))
    pos = np.arange(horizon)
    last = np.maximum.accumulate(np.where(restart, pos, 0), axis=1)
    return (np.take_along_axis(starts, last, axis=1) + pos - last) % n_obs


def bootstrap_max_drawdown(returns, horizon: int = 252, n_sim: int = 2000, block: float = 20.0,
                           seed: int = 0) -> dict[str, Any]:
    """Distribution of the maximum drawdown over ``horizon`` days from stationary-bootstrap paths of the
    sample returns. Blocks keep short-range dependence (volatility clustering) that an i.i.d. resample
    would destroy. The future is assumed to look like the sample; weights are held constant."""
    r = np.asarray(returns, float)
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(len(r), horizon, n_sim, block, rng)
    paths = r[idx]
    wealth = np.cumprod(1.0 + paths, axis=1)
    peak = np.maximum(np.maximum.accumulate(wealth, axis=1), 1.0)
    mdd = np.max(1.0 - wealth / peak, axis=1)
    q = np.quantile(mdd, [0.5, 0.75, 0.95, 0.99])
    return {
        "horizon": horizon, "n_sim": n_sim, "block": block, "mean": float(mdd.mean()),
        "median": float(q[0]), "q75": float(q[1]), "q95": float(q[2]), "q99": float(q[3]),
        "prob_over_10": float(np.mean(mdd > 0.10)), "prob_over_20": float(np.mean(mdd > 0.20)),
        "prob_over_30": float(np.mean(mdd > 0.30)),
        "terminal_return_q05": float(np.quantile(wealth[:, -1] - 1.0, 0.05)),
    }
