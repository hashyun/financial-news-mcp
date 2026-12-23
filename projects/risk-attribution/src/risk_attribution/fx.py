"""Multi-currency holdings: convert to the base currency and split risk into local-asset and FX parts."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from . import TRADING_DAYS
from .decomposition import tail_weights


def to_base_returns(local: pd.DataFrame, fx: pd.DataFrame, currency_of: Mapping[str, str], base: str) -> pd.DataFrame:
    """Base-currency simple returns: (1 + r_local)(1 + r_fx) - 1, with r_fx the return of the price of
    one unit of the asset's currency in the base currency. Base-currency assets pass through."""
    out = local.copy()
    for t in local.columns:
        cur = currency_of.get(t, base)
        if cur != base:
            out[t] = (1.0 + local[t]) * (1.0 + fx[cur]) - 1.0
    return out


def fx_decomposition(local: pd.DataFrame, fx: pd.DataFrame, weights: pd.Series, currency_of: Mapping[str, str],
                     base: str, level: float, periods: int = TRADING_DAYS) -> dict[str, Any]:
    """Split portfolio risk into local-asset risk, FX risk and the cross term.

    With w_i the base-currency weights, the portfolio return is exactly
      r_p = sum_i w_i r_local,i  +  sum_c W_c r_fx,c  +  sum_i w_i r_local,i r_fx,c(i),
    W_c = total weight held in currency c. Each of the three sums is a return stream, so the Euler
    allocation applies to them as it does to assets (Tasche 1999): volatility contribution
    Cov(stream, r_p)/sigma_p and ES contribution E[-stream | tail]. Both add up to the total.
    Sample covariance (ddof=1) is used so that the total equals the plain sample volatility.
    """
    tickers = list(weights.index)
    w = weights.to_numpy(float)
    L = local[tickers].to_numpy(float)
    cur = [currency_of.get(t, base) for t in tickers]
    currencies = sorted({c for c in cur if c != base})
    F = np.column_stack([fx[c].to_numpy(float) if c != base else np.zeros(len(L)) for c in cur])
    local_i = L * w                                   # per holding, local-currency part
    fx_i = F * w                                      # per holding, currency part
    cross_i = L * F * w
    port = local_i.sum(axis=1) + fx_i.sum(axis=1) + cross_i.sum(axis=1)
    sigma = float(port.std(ddof=1))
    tw = tail_weights(-port, level)
    es = float(tw @ -port)

    def alloc(stream: np.ndarray) -> tuple[float, float]:
        cov = float(np.cov(stream, port, ddof=1)[0, 1])
        return cov / sigma * np.sqrt(periods), float(tw @ -stream)

    rows = {}
    v, e = alloc(local_i.sum(axis=1))
    rows["자산 (현지통화 기준)"] = {"exposure": float(w.sum()), "standalone_vol": float(local_i.sum(axis=1).std(ddof=1) * np.sqrt(periods)),
                              "vol_contribution": v, "es_contribution": e}
    for c in currencies:
        mask = np.array([x == c for x in cur])
        stream = fx_i[:, mask].sum(axis=1)
        v, e = alloc(stream)
        rows[f"환율 ({c}/{base})"] = {"exposure": float(w[mask].sum()), "standalone_vol": float(stream.std(ddof=1) * np.sqrt(periods)),
                                    "vol_contribution": v, "es_contribution": e}
    v, e = alloc(cross_i.sum(axis=1))
    rows["교차항 (자산×환율)"] = {"exposure": float(w[[c != base for c in cur]].sum()),
                             "standalone_vol": float(cross_i.sum(axis=1).std(ddof=1) * np.sqrt(periods)),
                             "vol_contribution": v, "es_contribution": e}
    table = pd.DataFrame(rows).T
    table["vol_pct"] = table["vol_contribution"] / table["vol_contribution"].sum()
    table["es_pct"] = table["es_contribution"] / table["es_contribution"].sum()

    per = {}
    for j, t in enumerate(tickers):
        if cur[j] == base:
            continue
        lv, le = alloc(local_i[:, j])
        fv, fe = alloc(fx_i[:, j] + cross_i[:, j])
        per[t] = {"currency": cur[j], "weight": float(w[j]), "local_vol_contribution": lv, "fx_vol_contribution": fv,
                  "local_es_contribution": le, "fx_es_contribution": fe}
    local_sum, fx_sum = local_i.sum(axis=1), fx_i.sum(axis=1)
    corr = float(np.corrcoef(local_sum, fx_sum)[0, 1]) if fx_sum.std() > 0 and local_sum.std() > 0 else float("nan")
    fx_rows = [r for r in table.index if r.startswith("환율")]
    return {
        "table": table,
        "holdings": pd.DataFrame(per).T if per else pd.DataFrame(),
        "currencies": currencies,
        "foreign_weight": float(w[[c != base for c in cur]].sum()),
        "total_vol": sigma * np.sqrt(periods),
        "total_es": es,
        # volatility if every foreign position were FX-hedged at no cost (local returns only)
        "hedged_vol": float(local_sum.std(ddof=1) * np.sqrt(periods)),
        "corr_local_fx": corr,
        "fx_vol_pct": float(table.loc[fx_rows, "vol_pct"].sum()),
        "fx_es_pct": float(table.loc[fx_rows, "es_pct"].sum()),
        "level": level,
    }
