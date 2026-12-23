"""Benchmark exposure and concentration measures."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import TRADING_DAYS


def beta(r: pd.Series | np.ndarray, bench: pd.Series | np.ndarray) -> float:
    """CAPM beta = Cov(r, r_b) / Var(r_b) (Sharpe 1964)."""
    r, bench = np.asarray(r, float), np.asarray(bench, float)
    return float(np.cov(r, bench, ddof=1)[0, 1] / np.var(bench, ddof=1))


def tracking_error(r: pd.Series, bench: pd.Series, periods: int = TRADING_DAYS) -> float:
    """Annualised ex-post tracking error = std(r_p - r_b) * sqrt(periods) (Grinold & Kahn 2000, ch. 4)."""
    return float(np.std(np.asarray(r) - np.asarray(bench), ddof=1) * np.sqrt(periods))


def hhi(weights: pd.Series | np.ndarray) -> float:
    """Herfindahl-Hirschman index of weights rescaled to sum to one."""
    w = np.asarray(weights, float)
    w = w / w.sum()
    return float(np.sum(w ** 2))


def effective_n(weights: pd.Series | np.ndarray) -> float:
    """Effective number of holdings = 1 / HHI (equal-weight equivalent count)."""
    return 1.0 / hhi(weights)


def exposure_summary(port: pd.Series, bench: pd.Series, weights: pd.Series, periods: int = TRADING_DAYS) -> dict[str, float]:
    """Headline numbers vs. the benchmark over the estimation window."""
    b = beta(port, bench)
    active = port - bench
    w_sorted = weights.sort_values(ascending=False)
    return {
        "beta": b,
        "correlation": float(np.corrcoef(port, bench)[0, 1]),
        "vol_portfolio": float(port.std(ddof=1) * np.sqrt(periods)),
        "vol_benchmark": float(bench.std(ddof=1) * np.sqrt(periods)),
        "tracking_error": tracking_error(port, bench, periods),
        # residual risk after removing beta * benchmark (Grinold & Kahn: omega)
        "residual_vol": float((port - b * bench).std(ddof=1) * np.sqrt(periods)),
        "active_return_ann": float(active.mean() * periods),
        "hhi": hhi(weights),
        "effective_n": effective_n(weights),
        "top1_weight": float(w_sorted.iloc[0]),
        "top3_weight": float(w_sorted.iloc[:3].sum()),
        "n_holdings": int(len(weights)),
    }


def holding_betas(asset_returns: pd.DataFrame, bench: pd.Series, weights: pd.Series) -> pd.DataFrame:
    """Per-holding beta and its weighted contribution; contributions sum to the portfolio beta."""
    betas = pd.Series({c: beta(asset_returns[c], bench) for c in asset_returns.columns})
    w = weights.reindex(betas.index)
    return pd.DataFrame({"weight": w, "beta": betas, "beta_contribution": w * betas})


def sector_weights(weights: pd.Series, sectors: dict[str, str | None], cash: float = 0.0,
                   benchmark: dict[str, float] | None = None) -> pd.DataFrame:
    """Sector weights vs. benchmark sector weights (active = portfolio - benchmark)."""
    lab = pd.Series({t: (sectors.get(t) or "미분류") for t in weights.index})
    port = weights.groupby(lab).sum()
    if cash > 0:
        port.loc["현금"] = cash
    df = pd.DataFrame({"portfolio": port})
    if benchmark:
        b = pd.Series(benchmark, dtype=float)
        b = b / b.sum()
        df = df.join(b.rename("benchmark"), how="outer").fillna(0.0)
        df["active"] = df["portfolio"] - df["benchmark"]
    return df.sort_values("portfolio", ascending=False)
