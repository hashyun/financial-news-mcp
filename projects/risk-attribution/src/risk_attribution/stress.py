"""Stress tests: historical-window replays and factor shocks."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _max_drawdown(r: np.ndarray) -> float:
    wealth = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    return float(np.max(1.0 - wealth / np.maximum.accumulate(wealth)))


def worst_window(bench: pd.Series, days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Start/end dates of the worst ``days``-day compounded benchmark return in the sample."""
    lr = np.log1p(bench.to_numpy(float))
    cs = np.concatenate([[0.0], np.cumsum(lr)])
    roll = cs[days:] - cs[:-days]
    i = int(np.argmin(roll))
    return bench.index[i], bench.index[i + days - 1]


def replay_window(asset_returns: pd.DataFrame, bench: pd.Series, weights: pd.Series, betas: pd.Series,
                  start, end, name: str = "") -> dict[str, Any]:
    """Apply today's weights to the returns realised between ``start`` and ``end``.

    Holdings with no data on a day (e.g. not yet listed) are proxied by beta_i * benchmark
    return; ``coverage`` is the weight share that had real data. Weights are held constant
    (rebalanced daily), cash earns zero.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    R = asset_returns.loc[start:end, weights.index]
    b = bench.reindex(R.index)
    ok = b.notna()
    R, b = R[ok], b[ok]
    if len(R) < 2:
        return {"name": name, "start": start, "end": end, "status": "데이터 없음"}
    proxy = np.outer(b.to_numpy(), betas.reindex(weights.index).to_numpy())
    have = R.notna().to_numpy()
    filled = np.where(have, R.to_numpy(), proxy)
    w = weights.to_numpy(float)
    rp = filled @ w
    by_asset = pd.Series(np.prod(1.0 + filled, axis=0) - 1.0, index=weights.index)
    return {
        "name": name, "start": R.index[0], "end": R.index[-1], "status": "ok", "days": int(len(R)),
        "portfolio_return": float(np.prod(1.0 + rp) - 1.0),
        "benchmark_return": float(np.prod(1.0 + b.to_numpy()) - 1.0),
        "max_drawdown": _max_drawdown(rp),
        "coverage": float((have @ w).mean() / w.sum()),
        "worst_holding": str(by_asset.idxmin()),
        "worst_holding_return": float(by_asset.min()),
    }


def run_windows(windows: list[dict[str, Any]], asset_returns: pd.DataFrame, bench: pd.Series,
                weights: pd.Series, betas: pd.Series) -> list[dict[str, Any]]:
    """Config entries: {name, start, end} or {name, kind: worst_benchmark_window, days}."""
    out = []
    for spec in windows:
        name = spec.get("name", "")
        if spec.get("kind") == "worst_benchmark_window":
            days = int(spec.get("days", 20))
            b = bench.dropna()
            if len(b) <= days:
                out.append({"name": name, "status": "데이터 없음"})
                continue
            s, e = worst_window(b, days)
        else:
            s, e = spec["start"], spec["end"]
        out.append(replay_window(asset_returns, bench, weights, betas, s, e, name))
    return out


def factor_shock(betas: pd.Series, shocks: dict[str, float], factor_cov: pd.DataFrame | None = None,
                 propagate: bool = False) -> dict[str, Any]:
    """Portfolio return under a factor shock: dP = sum_k beta_k * shock_k (linear factor model).

    With ``propagate=True`` the unshocked factors move by their conditional expectation
    given the shocked ones, E[f_u | f_s] = S_us S_ss^-1 shock (Kupiec 1998, "Stress testing
    in a value at risk framework"), instead of staying at zero. Idiosyncratic returns are
    set to zero either way, which understates the loss for a concentrated portfolio.
    """
    unknown = [k for k in shocks if k not in betas.index]
    used = {k: float(v) for k, v in shocks.items() if k in betas.index}
    full = pd.Series(0.0, index=betas.index)
    for k, v in used.items():
        full[k] = v
    if propagate and factor_cov is not None and used and len(used) < len(betas):
        s = list(used)
        u = [k for k in betas.index if k not in used]
        S_ss = factor_cov.loc[s, s].to_numpy(float)
        S_us = factor_cov.loc[u, s].to_numpy(float)
        full[u] = S_us @ np.linalg.solve(S_ss, np.array([used[k] for k in s]))
    contrib = betas * full
    return {"factor_moves": full, "contributions": contrib, "portfolio_return": float(contrib.sum()),
            "unknown_factors": unknown}


def run_factor_shocks(scenarios: list[dict[str, Any]], betas: pd.Series, factor_cov: pd.DataFrame) -> list[dict[str, Any]]:
    out = []
    for sc in scenarios:
        res = factor_shock(betas, sc.get("shocks", {}), factor_cov, bool(sc.get("propagate", False)))
        res["name"] = sc.get("name", "")
        res["propagate"] = bool(sc.get("propagate", False))
        out.append(res)
    return out
