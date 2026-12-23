"""What-if trades, the risk-reduction ranking and the risk-contribution cap. Nothing here places or
suggests orders: it recomputes the same risk numbers for a hypothetical set of weights."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from . import TRADING_DAYS
from .config import CASH
from .decomposition import tail_weights

_NUM = r"[+-]?\d+(?:\.\d+)?"
_SPEC = re.compile(rf"^(?P<eq>=)?(?P<num>{_NUM})\s*(?P<unit>%p|%|주|sh|shares)?$", re.IGNORECASE)


@dataclass
class Trade:
    ticker: str
    kind: str                 # "delta" (weight change), "target" (new weight), "shares" (quantity change)
    value: float
    currency: str | None = None
    text: str = ""


def parse_trade(text: str) -> Trade:
    """``TICKER[@CUR]:SPEC``. SPEC: ``-0.05`` or ``-5%`` weight change in points of total portfolio value,
    ``=0.10`` / ``=10%`` target weight, ``-10주`` / ``+10sh`` change in number of shares."""
    if ":" not in text:
        raise ValueError(f"거래 형식 오류 '{text}': '티커:변화' 형식이어야 한다 (예: 005930.KS:-0.05)")
    left, spec = text.rsplit(":", 1)
    ticker, _, cur = left.strip().partition("@")
    m = _SPEC.match(spec.strip())
    if not ticker or not m:
        raise ValueError(f"거래 형식 오류 '{text}': 변화는 -0.05, -5%, =0.10, -10주 중 하나로 쓴다")
    num, unit = float(m["num"]), (m["unit"] or "").lower()
    if unit in ("주", "sh", "shares"):
        if m["eq"]:
            raise ValueError(f"거래 형식 오류 '{text}': 목표 수량(=N주)은 지원하지 않는다")
        kind, value = "shares", num
    else:
        value = num / 100.0 if unit in ("%", "%p") else num
        kind = "target" if m["eq"] else "delta"
        if abs(value) > 1.0:
            raise ValueError(f"거래 형식 오류 '{text}': 비중 변화는 -1 ~ 1 (또는 -100% ~ 100%) 범위")
    return Trade(ticker.strip(), kind, value, cur.strip().upper() or None, text)


def apply_trades(weights: pd.Series, cash: float, trades: list[Trade], last_prices: pd.Series | None = None,
                 value: float | None = None, tol: float = 1e-6) -> tuple[pd.Series, float, list[dict[str, Any]]]:
    """New (risky weights, cash weight, per-trade log). Weights are fractions of the *current* total value,
    so a sale adds the same amount to cash; costs and taxes are ignored. Cash is the balancing item: an
    explicit ``CASH`` trade must agree with what the other trades imply. No shorts, no leverage."""
    w = weights.astype(float).copy()
    log = []
    cash_stated = None
    for tr in trades:
        if tr.ticker == CASH:
            if tr.kind == "shares":
                raise ValueError("CASH 에는 수량 단위를 쓸 수 없다")
            cash_stated = tr.value - cash if tr.kind == "target" else tr.value
            continue
        before = float(w.get(tr.ticker, 0.0))
        if tr.kind == "delta":
            after = before + tr.value
        elif tr.kind == "target":
            after = tr.value
        else:
            if value is None or last_prices is None or tr.ticker not in last_prices.index:
                raise ValueError(f"{tr.ticker}: 수량 단위 거래는 평가액이 필요하다 (보유를 quantity 로 적거나 portfolio_value 를 준다)")
            after = before + tr.value * float(last_prices[tr.ticker]) / value
        if after < -tol:
            raise ValueError(f"{tr.ticker}: 거래 후 비중이 {after:.4f} 로 음수가 된다 (공매도는 다루지 않는다)")
        after = max(after, 0.0)
        w[tr.ticker] = after
        log.append({"ticker": tr.ticker, "before": before, "after": after, "change": after - before})
    new_cash = 1.0 - float(w.sum())
    implied = new_cash - cash
    if cash_stated is not None and abs(cash_stated - implied) > 1e-4:
        raise ValueError(f"CASH 변화 {cash_stated:+.4f} 가 나머지 거래가 뜻하는 현금 변화 {implied:+.4f} 와 다르다 "
                         "(CASH 거래를 빼면 차액이 자동으로 현금에 반영된다)")
    if new_cash < -tol:
        raise ValueError(f"거래 후 현금이 {new_cash:.4f} 로 음수가 된다 (차입 매수는 다루지 않는다)")
    new_cash = max(new_cash, 0.0)
    log.append({"ticker": CASH, "before": cash, "after": new_cash, "change": new_cash - cash})
    return w, new_cash, log


def trim_ranking(asset_returns: pd.DataFrame, weights: pd.Series, cov: pd.DataFrame, level: float,
                 step: float = 0.01, periods: int = TRADING_DAYS) -> pd.DataFrame:
    """Exact change in portfolio volatility (model covariance, annualised) and historical ES (one day)
    when ``step`` of weight is moved from one holding into cash, for every holding.

    To first order the change is -step * (marginal contribution) by Euler's theorem (Litterman 1996),
    which is reported next to the exact recomputation. A holding smaller than ``step`` is sold entirely.
    Negative numbers are reductions; a diversifier or hedge shows a positive number (risk goes up).
    """
    tickers = list(weights.index)
    w = weights.to_numpy(float)
    S = cov.loc[tickers, tickers].to_numpy(float)
    R = asset_returns[tickers].to_numpy(float)
    port = R @ w
    sw = S @ w
    var0 = float(w @ sw)
    vol0 = np.sqrt(var0 * periods)
    tw0 = tail_weights(-port, level)
    es0 = float(tw0 @ -port)
    rows = {}
    for j, t in enumerate(tickers):
        d = min(step, w[j])
        var1 = var0 - 2.0 * d * sw[j] + d * d * S[j, j]
        p1 = port - d * R[:, j]
        es1 = float(tail_weights(-p1, level) @ -p1)
        rows[t] = {
            "step": d,
            "d_vol": float(np.sqrt(max(var1, 0.0) * periods) - vol0),
            "d_es": es1 - es0,
            "d_vol_euler": float(-d * sw[j] / np.sqrt(var0) * np.sqrt(periods)),
            "d_es_euler": float(-d * (tw0 @ -R[:, j])),
        }
    out = pd.DataFrame(rows).T
    out["vol"], out["es"] = vol0, es0
    return out


def cap_trim(weights: pd.Series, cov: pd.DataFrame, cap: float, max_iter: int = 2000, tol: float = 1e-6,
             damping: float = 0.5) -> dict[str, Any]:
    """Trim holdings into cash until no holding's share of portfolio variance exceeds ``cap``.

    Share_i = w_i (S w)_i / w'Sw (the Euler volatility share). Any holding above the cap is scaled by
    (cap/share_i)^damping and the shares are recomputed; weights only go down, so the loop converges.
    This is one trim-only path to the cap, not the smallest possible change, and nothing is bought.
    With n holdings the shares sum to one, so a cap below 1/n cannot be met: ``feasible`` is False.
    """
    tickers = list(weights.index)
    S = cov.loc[tickers, tickers].to_numpy(float)
    w0 = weights.to_numpy(float)

    def shares(w: np.ndarray) -> np.ndarray:
        sw = S @ w
        return w * sw / float(w @ sw)

    held = int(np.sum(w0 > 0))
    s0 = shares(w0)
    result = {"cap": cap, "shares_before": pd.Series(s0, index=tickers), "feasible": cap * held >= 1.0 - 1e-9,
              "needed": bool(s0.max() > cap + tol), "iterations": 0}
    w = w0.copy()
    if result["feasible"] and result["needed"]:
        for it in range(1, max_iter + 1):
            s = shares(w)
            over = s > cap + tol
            if not over.any():
                break
            w[over] *= (cap / s[over]) ** damping
            result["iterations"] = it
        result["converged"] = bool(shares(w).max() <= cap + 10 * tol)
    else:
        result["converged"] = not result["needed"]
    result.update(weights=pd.Series(w, index=tickers), change=pd.Series(w - w0, index=tickers),
                  shares_after=pd.Series(shares(w), index=tickers), cash_added=float(w0.sum() - w.sum()),
                  vol_before=float(np.sqrt(w0 @ S @ w0 * TRADING_DAYS)), vol_after=float(np.sqrt(w @ S @ w * TRADING_DAYS)))
    return result
