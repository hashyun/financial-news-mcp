"""전술적 자산배분(TAA) 목표 비중.

매월 말 t에 그 시점까지의 정보만으로 다음 순서로 비중을 만든다.

1. 전략 비중 w^S (설정값).
2. 국면 틸트: 배수 M_c = 1 + strength * (sum_r P_t(r) * tilt[r][c] - 1) 을 곱하고 합이 1이 되게 맞춘다.
   하드 라벨이 아니라 확률로 가중하므로 국면 경계에서 비중이 튀지 않는다.
3. 추세 필터: 점수 = (12-1 모멘텀이 현금 자산보다 높은가 + 가격이 10개월 이동평균 위인가) / 2.
   현금 외 자산의 비중에 점수(0, 0.5, 1)를 곱한다.
4. 카나리아: 카나리아 자산 중 13612W 모멘텀이 음수인 비율 b 만큼 위험자산(role=risky)을 줄인다.
5. 3·4에서 빠진 비중은 전부 현금 자산으로 간다.
6. 자산별 하한·상한을 적용한다. 합은 항상 1.
7. 회전율 밴드: 보유 비중과의 편도 회전율이 밴드보다 작으면 거래하지 않는다.

출처
- 10개월 이동평균: Faber (2007), "A Quantitative Approach to Tactical Asset Allocation", JWM.
- 시계열(절대) 모멘텀: Moskowitz, Ooi & Pedersen (2012), "Time Series Momentum", JFE;
  Antonacci (2014), Dual Momentum Investing.
- 카나리아와 13612W: Keller & Keuning (2018), "Breadth Momentum and the Canary Universe: Defensive Asset Allocation (DAA)".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .config import QUADRANTS, Config, TrendParams


@dataclass(frozen=True)
class TargetResult:
    """월별 목표 비중과 단계별 중간값 (모두 월말 색인, 열은 유니버스 티커)."""

    strategic: pd.Series
    multiplier: pd.DataFrame  # 국면 틸트 배수
    tilted: pd.DataFrame  # 2단계 뒤 비중
    trend_score: pd.DataFrame  # 0 / 0.5 / 1
    after_trend: pd.DataFrame  # 3단계 뒤 비중 (빠진 몫은 현금)
    momentum: pd.DataFrame  # 12-1 모멘텀 (현지통화)
    above_sma: pd.DataFrame
    canary_momentum: pd.DataFrame  # 카나리아 자산의 13612W
    canary_bad: pd.Series  # 나쁜 카나리아 비율 b
    target: pd.DataFrame  # 최종 목표 비중
    valid: pd.Series  # 신호가 모두 계산된 달


@dataclass(frozen=True)
class HoldingResult:
    """회전율 밴드를 적용한 보유 비중 경로."""

    held: pd.DataFrame  # 그 달 말 거래 후 비중
    drifted: pd.DataFrame  # 거래 직전(전월 비중이 수익률만큼 움직인) 비중
    turnover: pd.Series  # 목표와 드리프트 비중 사이의 편도 회전율
    traded: pd.Series  # 그 달에 리밸런싱했는가


# --------------------------------------------------------------------------- signals


def momentum_12_1(prices: pd.DataFrame, lookback: int = 12, skip: int = 1) -> pd.DataFrame:
    """P[t-skip] / P[t-lookback] - 1. 기본값은 최근 1개월을 뺀 12개월 수익률."""
    return prices.shift(skip) / prices.shift(lookback) - 1.0


def above_sma(prices: pd.DataFrame, months: int = 10) -> pd.DataFrame:
    """가격이 ``months`` 개월 단순이동평균보다 높은가. 이력이 모자라면 NaN."""
    sma = prices.rolling(months, min_periods=months).mean()
    return (prices > sma).astype(float).where(sma.notna())


def momentum_13612w(prices: pd.DataFrame) -> pd.DataFrame:
    """13612W = (12 r1 + 4 r3 + 2 r6 + 1 r12) / 4, r_k = P[t]/P[t-k] - 1 (Keller & Keuning 2018)."""
    r = {k: prices / prices.shift(k) - 1.0 for k in (1, 3, 6, 12)}
    return (12 * r[1] + 4 * r[3] + 2 * r[6] + r[12]) / 4.0


def trend_scores(prices: pd.DataFrame, cash: str, params: TrendParams) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """자산별 추세 점수 (0, 0.5, 1), 12-1 모멘텀, 이동평균 상회 여부.

    모멘텀 기준선은 현금 자산의 같은 기간 수익률이다. 현금 자산 자체의 점수는 1.
    """
    mom = momentum_12_1(prices, params.momentum_lookback, params.momentum_skip)
    sma_flag = above_sma(prices, params.sma_months)
    hurdle = mom[cash] if cash in mom.columns else pd.Series(0.0, index=mom.index)
    known = mom.notna().to_numpy() & hurdle.notna().to_numpy()[:, None]
    mom_flag = mom.gt(hurdle, axis=0).astype(float).where(known)
    score = (mom_flag + sma_flag) / 2.0
    if cash in score.columns:
        score[cash] = 1.0
    return score, mom, sma_flag


def regime_multipliers(
    quadrant_probs: pd.DataFrame,
    asset_classes: Mapping[str, str],
    tilts: Mapping[str, Mapping[str, float]],
    strength: float,
) -> pd.DataFrame:
    """국면 확률로 가중한 틸트 배수. 확률이 없는 달이나 표에 없는 자산군은 1."""
    out = {}
    for ticker, cls in asset_classes.items():
        expected = sum(quadrant_probs[q] * float(tilts.get(q, {}).get(cls, 1.0)) for q in QUADRANTS)
        out[ticker] = (1.0 + strength * (expected - 1.0)).fillna(1.0)
    return pd.DataFrame(out, index=quadrant_probs.index)


def project_weights(raw: np.ndarray, lo: np.ndarray, hi: np.ndarray, cash: int) -> np.ndarray:
    """하한·상한을 지키면서 합이 1인 비중으로 옮긴다.

    현금 외 자산은 [lo, hi]로 자르고 남는 몫을 현금에 준다. 자른 뒤 현금 하한을 못 맞추면
    현금 외 자산을 공통 배율 theta 로 줄인다 (sum clip(theta * raw) 는 theta 에 대해 단조라서 이분법으로 찾는다).
    전제: sum(lo) <= 1, 현금 상한 = 1 (설정 검증에서 보장).
    """
    raw = np.where(np.isfinite(raw), np.maximum(raw, 0.0), 0.0)
    other = np.ones(len(raw), dtype=bool)
    other[cash] = False
    budget = 1.0 - lo[cash]

    def clipped(theta: float) -> np.ndarray:
        return np.clip(theta * raw[other], lo[other], hi[other])

    w_other = clipped(1.0)
    if w_other.sum() > budget + 1e-12:
        a, b = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (a + b)
            if clipped(mid).sum() > budget:
                b = mid
            else:
                a = mid
        w_other = clipped(a)
    out = np.empty(len(raw))
    out[other] = w_other
    out[cash] = 1.0 - w_other.sum()
    return out


def target_weights(prices_local: pd.DataFrame, quadrant_probs: pd.DataFrame, cfg: Config) -> TargetResult:
    """월별 목표 비중 (회전율 밴드 적용 전).

    Parameters
    ----------
    prices_local : 월말 가격(현지통화). 유니버스와 카나리아 티커를 포함해야 한다.
    quadrant_probs : :func:`regime.classify` 의 ``probs`` (같은 월말 색인으로 맞춰 쓴다).
    """
    tickers = cfg.tickers
    index = prices_local.index
    probs = quadrant_probs.reindex(index)
    strategic = pd.Series({a.ticker: a.strategic_weight for a in cfg.assets})
    classes = {a.ticker: a.asset_class for a in cfg.assets}
    roles = pd.Series({a.ticker: a.role for a in cfg.assets})

    mult = regime_multipliers(probs, classes, cfg.taa.tilts, cfg.taa.tilt_strength)
    tilted = mult.mul(strategic, axis=1)
    tilted = tilted.div(tilted.sum(axis=1), axis=0)

    score, mom, sma_flag = trend_scores(prices_local[tickers], cfg.cash, cfg.taa.trend)

    canary = [t for t in cfg.canary]
    canary_mom = momentum_13612w(prices_local[canary]) if canary else pd.DataFrame(index=index)
    if canary:
        bad = (canary_mom < 0).sum(axis=1) / len(canary)
        bad = bad.where(canary_mom.notna().all(axis=1))
    else:
        bad = pd.Series(0.0, index=index)

    valid = score.notna().all(axis=1) & bad.notna() & probs[list(QUADRANTS)].notna().all(axis=1)

    after_trend = tilted * score
    after_trend[cfg.cash] = 0.0
    after_trend[cfg.cash] = 1.0 - after_trend.sum(axis=1, min_count=len(tickers))
    risky = (roles == "risky").to_numpy()
    cut = 1.0 - cfg.taa.canary_strength * bad.fillna(0.0)
    after_canary = after_trend.copy()
    after_canary.loc[:, risky] = after_trend.loc[:, risky].mul(cut, axis=0)

    lo, hi = (np.array(x, dtype=float) for x in cfg.bounds())
    cash_pos = tickers.index(cfg.cash)
    raw = after_canary.to_numpy(dtype=float)
    out = np.full_like(raw, np.nan)
    for t in np.flatnonzero(valid.to_numpy()):
        row = raw[t].copy()
        row[cash_pos] = 0.0  # 현금은 나머지로 다시 정한다
        out[t] = project_weights(row, lo, hi, cash_pos)
    target = pd.DataFrame(out, index=index, columns=tickers)
    return TargetResult(strategic, mult, tilted, score, after_trend, mom, sma_flag, canary_mom, bad, target, valid)


# --------------------------------------------------------------------------- turnover band


def one_way_turnover(a: np.ndarray, b: np.ndarray) -> float:
    """편도 회전율 = 0.5 * sum |a - b|."""
    return 0.5 * float(np.abs(a - b).sum())


def apply_turnover_band(
    target: pd.DataFrame,
    returns: pd.DataFrame,
    band: float,
    lo: Sequence[float],
    hi: Sequence[float],
) -> HoldingResult:
    """목표 비중 경로에 회전율 밴드를 적용해 실제 보유 비중 경로를 만든다.

    t월 말에 전월 보유 비중이 t월 수익률만큼 움직인 비중(드리프트)과 목표를 비교한다.
    편도 회전율이 ``band`` 이상이거나 드리프트 비중이 하한·상한을 벗어났으면 목표로 옮기고,
    아니면 그대로 둔다. ``returns`` 는 t-1 -> t 수익률(기준통화)이며 t행에 있어야 한다.
    """
    tickers = list(target.columns)
    tgt = target.to_numpy(dtype=float)
    ret = returns.reindex(index=target.index, columns=tickers).fillna(0.0).to_numpy(dtype=float)
    lo_a, hi_a = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    n, k = tgt.shape
    held = np.full((n, k), np.nan)
    drifted = np.full((n, k), np.nan)
    turnover = np.full(n, np.nan)
    traded = np.zeros(n, dtype=bool)
    prev: np.ndarray | None = None
    for t in range(n):
        if np.isnan(tgt[t]).any():
            prev = None
            continue
        if prev is None:
            held[t], traded[t] = tgt[t], True
        else:
            grown = prev * (1.0 + ret[t])
            drifted[t] = grown / grown.sum()
            turnover[t] = one_way_turnover(tgt[t], drifted[t])
            out_of_bounds = ((drifted[t] < lo_a - 1e-9) | (drifted[t] > hi_a + 1e-9)).any()
            if turnover[t] >= band or out_of_bounds:
                held[t], traded[t] = tgt[t], True
            else:
                held[t] = drifted[t]
        prev = held[t]
    idx = target.index
    return HoldingResult(
        pd.DataFrame(held, index=idx, columns=tickers),
        pd.DataFrame(drifted, index=idx, columns=tickers),
        pd.Series(turnover, index=idx, name="turnover"),
        pd.Series(traded, index=idx, name="traded"),
    )
