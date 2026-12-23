"""Hedge sizing: minimum-variance hedge ratio, in- and out-of-sample effectiveness, and the
compounding drift of daily-reset (inverse / leveraged) ETFs over a holding period."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import TRADING_DAYS
from .drawdown import stationary_bootstrap_indices
from .regression import factor_regression


def min_variance_hedge(port: pd.Series, inst: pd.Series, lags: int | None = None) -> dict[str, Any]:
    """Minimum-variance hedge of the portfolio with one instrument.

    Holding h units of the instrument per unit of portfolio value gives r_p + h r_h, whose variance is
    minimised at h* = -Cov(r_p, r_h)/Var(r_h) (Johnson 1960; Ederington 1979, "The hedging performance of
    the new futures markets", J. Finance 34(1)). h* is minus the OLS slope of r_p on r_h, so its
    standard error is the slope's (Newey-West here), and the in-sample hedge effectiveness
    1 - Var(hedged)/Var(unhedged) equals the regression R^2.
    """
    df = pd.concat([port.rename("p"), inst.rename("h")], axis=1).dropna()
    reg = factor_regression(df["p"], df[["h"]], lags)
    slope, se = float(reg.betas["h"]), float(reg.se["h"])
    hedged = df["p"] - slope * df["h"]
    return {
        "position": -slope,                       # > 0: buy the instrument, < 0: sell it short
        "se": se, "ci95": (-slope - 1.96 * se, -slope + 1.96 * se),
        "effectiveness": float(1.0 - hedged.var(ddof=1) / df["p"].var(ddof=1)),
        "correlation": float(np.corrcoef(df["p"], df["h"])[0, 1]),
        "unhedged_vol": float(df["p"].std(ddof=1) * np.sqrt(TRADING_DAYS)),
        "residual_vol": float(hedged.std(ddof=1) * np.sqrt(TRADING_DAYS)),
        "nobs": int(len(df)), "lags": reg.lags,
    }


def partial_hedge_table(port: pd.Series, inst: pd.Series, position: float,
                        fractions=(0.25, 0.5, 0.75, 1.0)) -> pd.DataFrame:
    """Variance reduction and volatility when only a fraction x of h* is put on. In sample the reduction
    is R^2 (2x - x^2): half the hedge already buys three quarters of the full effect."""
    df = pd.concat([port.rename("p"), inst.rename("h")], axis=1).dropna()
    rows = []
    for x in fractions:
        hedged = df["p"] + x * position * df["h"]
        rows.append({"fraction": x, "position": x * position,
                     "variance_reduction": float(1.0 - hedged.var(ddof=1) / df["p"].var(ddof=1)),
                     "vol": float(hedged.std(ddof=1) * np.sqrt(TRADING_DAYS))})
    return pd.DataFrame(rows)


def oos_hedge_effectiveness(port: pd.Series, inst: pd.Series, est_window: int = 250,
                            rebalance: int = 20) -> dict[str, Any] | None:
    """Out-of-sample variance reduction: the hedge ratio is re-estimated every ``rebalance`` days on the
    previous ``est_window`` days only and applied to the following days. Returns None when fewer than
    60 out-of-sample days are available."""
    df = pd.concat([port.rename("p"), inst.rename("h")], axis=1).dropna()
    p, h = df["p"].to_numpy(float), df["h"].to_numpy(float)
    T = len(p)
    if T < est_window + 60:
        return None
    hedged = np.empty(T - est_window)
    ratios = []
    for t0 in range(est_window, T, rebalance):
        ps, hs = p[t0 - est_window:t0], h[t0 - est_window:t0]
        slope = float(np.cov(ps, hs, ddof=1)[0, 1] / np.var(hs, ddof=1))
        t1 = min(t0 + rebalance, T)
        hedged[t0 - est_window:t1 - est_window] = p[t0:t1] - slope * h[t0:t1]
        ratios.append(-slope)
    raw = p[est_window:]
    return {
        "effectiveness": float(1.0 - np.var(hedged, ddof=1) / np.var(raw, ddof=1)),
        "n_oos": int(len(raw)), "est_window": est_window, "rebalance": rebalance,
        "positions": ratios, "position_min": float(np.min(ratios)), "position_max": float(np.max(ratios)),
        "position_std": float(np.std(ratios, ddof=1)) if len(ratios) > 1 else 0.0,
        "hedged_vol": float(np.std(hedged, ddof=1) * np.sqrt(TRADING_DAYS)),
        "unhedged_vol": float(np.std(raw, ddof=1) * np.sqrt(TRADING_DAYS)),
    }


def daily_reset_theory(leverage: float, annual_vol: float, days: int, annual_fee: float = 0.0) -> float:
    """Continuous-time value of a daily-reset product relative to the static multiple of the index:
    ETF_T/ETF_0 = (S_T/S_0)^L exp(-(L^2 - L) sigma^2 T / 2 - fee T), financing ignored
    (Cheng & Madhavan 2009; Avellaneda & Zhang 2010, "Path-dependence of leveraged ETF returns",
    SIAM J. Financial Math. 1). Returns the exponential factor minus one: the "volatility decay"
    against (S_T/S_0)^L, which is zero for L = 1 and -sigma^2 T for L = -1."""
    t = days / TRADING_DAYS
    return float(np.exp(-(leverage ** 2 - leverage) * annual_vol ** 2 * t / 2.0 - annual_fee * t) - 1.0)


def daily_reset_drift(index_returns, leverage: float = -1.0, horizons=(20, 60, 120, 250), n_sim: int = 2000,
                      block: float = 20.0, annual_fee: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """Simulated gap between holding a daily-reset product for H days and the static target.

    Paths of index returns come from a stationary bootstrap of the sample. For each path
      product = prod_t (1 + L r_t - fee/252) - 1,   target = L (prod_t (1 + r_t) - 1),
    and drift = product - target. A negative drift means the product did worse than "L times the
    index move over the period", which is what a hedge sized on day one silently assumes.
    Columns: horizon, mean, q05, median, q95, prob_negative, drift when the index ends within
    +-2% (range-bound paths), and the theoretical volatility decay at the sample volatility.
    """
    r = np.asarray(index_returns, float)
    rng = np.random.default_rng(seed)
    vol = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))
    rows = []
    for H in horizons:
        idx = stationary_bootstrap_indices(len(r), int(H), n_sim, block, rng)
        paths = r[idx]
        index_ret = np.prod(1.0 + paths, axis=1) - 1.0
        product = np.prod(1.0 + leverage * paths - annual_fee / TRADING_DAYS, axis=1) - 1.0
        drift = product - leverage * index_ret
        flat = np.abs(index_ret) < 0.02
        q = np.quantile(drift, [0.05, 0.5, 0.95])
        rows.append({"horizon": int(H), "mean": float(drift.mean()), "q05": float(q[0]), "median": float(q[1]),
                     "q95": float(q[2]), "prob_negative": float(np.mean(drift < 0)),
                     "flat_mean": float(drift[flat].mean()) if flat.sum() >= 20 else float("nan"),
                     "theory_decay": daily_reset_theory(leverage, vol, int(H), annual_fee)})
    return pd.DataFrame(rows)
