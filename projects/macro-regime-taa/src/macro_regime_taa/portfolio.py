"""보유 내역 파일과 벤치마크 대비 포트폴리오 베타.

파일 형식은 ``examples/portfolio.example.yaml`` 을 본다. 금액(``value``)으로 적어도 비중으로만
바꿔 쓰고, 금액 자체는 리포트나 JSON 어디에도 내보내지 않는다.

베타
----
종목 i 의 월간 수익률(기준통화)을 벤치마크 월간 수익률에 회귀한 기울기:

    beta_i = Cov(r_i, r_B) / Var(r_B),   최근 ``beta_window`` 개월 (기준일까지의 자료만)

포트폴리오 베타는 비중 가중합 sum_i w_i beta_i (현금은 0). 가격을 받지 못했거나 이력이
``beta_min_obs`` 개월보다 짧은 종목은 파일의 ``beta`` 값을 쓰고, 그것도 없으면 주식은 1,
그 밖의 자산군은 0 으로 가정하고 리포트에 가정이라고 적는다.

권고 헤지 명목 (포트폴리오 평가액 대비) = 헤지 비율 x max(포트폴리오 베타, 0).
벤치마크 선물·인버스 ETF 를 그만큼 매도(매수)하면 베타의 "헤지 비율"만큼을 상쇄한다는 뜻이다
(최소분산 헤지 비율 = 베타: Ederington 1979, Journal of Finance 34(1)).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml

from .config import ConfigError

CASH_TICKERS = ("CASH", "KRW", "현금")


@dataclass(frozen=True)
class Holding:
    ticker: str
    name: str
    weight: float
    asset_class: str = "equity"
    currency: str = "KRW"
    beta: float | None = None  # 사용자가 준 베타 (가격이 없을 때만 쓴다)

    @property
    def is_cash(self) -> bool:
        return self.ticker.upper() in CASH_TICKERS


@dataclass(frozen=True)
class Portfolio:
    holdings: tuple[Holding, ...]
    path: str | None = None

    def tickers(self) -> list[str]:
        """가격이 필요한 티커 (현금 제외)."""
        return [h.ticker for h in self.holdings if not h.is_cash]


@dataclass(frozen=True)
class BetaResult:
    table: pd.DataFrame  # 색인 티커. 열: name, weight, beta, n_obs, source
    portfolio_beta: float
    assumed_weight: float  # 베타를 추정하지 못해 가정값을 쓴 비중의 합
    window: int


def _guess_currency(ticker: str) -> str:
    return "KRW" if ticker.upper().endswith((".KS", ".KQ")) or ticker.upper() in CASH_TICKERS else "USD"


def parse_portfolio(raw: Mapping[str, Any], path: str | None = None) -> Portfolio:
    """딕셔너리를 :class:`Portfolio` 로. ``weight`` 또는 ``value`` 중 하나로 통일해서 적는다."""
    if not isinstance(raw, Mapping) or not isinstance(raw.get("holdings"), list) or not raw["holdings"]:
        raise ConfigError("[portfolio] holdings 목록이 필요합니다")
    rows = raw["holdings"]
    keys = {"weight" if "weight" in r else "value" if "value" in r else None for r in rows}
    if None in keys or len(keys) != 1:
        raise ConfigError("[portfolio] 모든 종목을 weight 또는 value 중 하나로 통일해서 적어야 합니다")
    key = keys.pop()
    amounts = [float(r[key]) for r in rows]
    if any(a < 0 for a in amounts) or sum(amounts) <= 0:
        raise ConfigError("[portfolio] 비중(금액)은 0 이상이고 합이 양수여야 합니다")
    cash_extra = float(raw.get("cash", 0.0) or 0.0) if key == "value" else 0.0
    total = sum(amounts) + cash_extra
    seen: set[str] = set()
    holdings = []
    for r, amount in zip(rows, amounts):
        ticker = str(r.get("ticker", "")).strip()
        if not ticker:
            raise ConfigError("[portfolio] ticker 가 빠진 종목이 있습니다")
        if ticker in seen:
            raise ConfigError(f"[portfolio] 티커가 중복됩니다: {ticker}")
        seen.add(ticker)
        beta = r.get("beta")
        holdings.append(Holding(
            ticker=ticker, name=str(r.get("name", ticker)), weight=amount / total,
            asset_class=str(r.get("asset_class", "equity")), currency=str(r.get("currency", _guess_currency(ticker))),
            beta=None if beta is None else float(beta),
        ))
    if cash_extra > 0:
        holdings.append(Holding("CASH", "현금", cash_extra / total, "cash", "KRW"))
    return Portfolio(tuple(holdings), path)


def load_portfolio(path: str | Path) -> Portfolio:
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return parse_portfolio(raw, str(path))


def rolling_beta(asset: pd.Series, benchmark: pd.Series, window: int, min_obs: int) -> tuple[float, int]:
    """최근 ``window`` 개월 수익률로 구한 베타와 쓴 관측 수. 부족하면 (NaN, 관측 수)."""
    pair = pd.DataFrame({"a": asset, "b": benchmark}).dropna().iloc[-window:]
    n = len(pair)
    if n < min_obs:
        return float("nan"), n
    var = float(pair["b"].var(ddof=1))
    if var <= 0:
        return float("nan"), n
    return float(pair["a"].cov(pair["b"]) / var), n


def portfolio_beta(
    portfolio: Portfolio,
    prices_base: pd.DataFrame,
    benchmark: pd.Series,
    as_of: pd.Timestamp,
    window: int,
    min_obs: int,
) -> BetaResult:
    """보유 종목별 베타와 포트폴리오 베타. ``as_of`` 까지의 월말 가격만 쓴다."""
    bench_ret = benchmark.loc[:as_of].pct_change()
    rows = []
    for h in portfolio.holdings:
        if h.is_cash:
            rows.append((h.ticker, h.name, h.weight, 0.0, 0, "현금"))
            continue
        beta, n = float("nan"), 0
        if h.ticker in prices_base.columns:
            beta, n = rolling_beta(prices_base[h.ticker].loc[:as_of].pct_change(), bench_ret, window, min_obs)
        if not np.isnan(beta):
            source = "추정"
        elif h.beta is not None:
            beta, source = h.beta, "파일 값"
        else:
            beta, source = (1.0 if h.asset_class == "equity" else 0.0), "가정"
        rows.append((h.ticker, h.name, h.weight, beta, n, source))
    table = pd.DataFrame(rows, columns=["ticker", "name", "weight", "beta", "n_obs", "source"]).set_index("ticker")
    total = float((table["weight"] * table["beta"]).sum())
    assumed = float(table.loc[table["source"] == "가정", "weight"].sum())
    return BetaResult(table, total, assumed, window)


def hedge_notional(ratio: float, beta: float, cap: float) -> float:
    """권고 헤지 명목 (포트폴리오 평가액 대비) = 비율 x max(베타, 0), 상한 ``cap``."""
    if np.isnan(beta):
        return float("nan")
    return float(min(max(ratio, 0.0) * max(beta, 0.0), cap))
