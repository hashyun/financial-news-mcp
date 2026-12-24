"""전술적 자산배분(TAA) 목표 비중.

매월 말 t에 그 시점까지의 정보만으로 비중을 만든다. 방법은 두 가지다 (``taa.method``).

공통
1. 전략 비중 w^S (설정값).
2. 국면 틸트: 배수 M_c = 1 + strength_t * (sum_r P_t(r) * tilt[r][c] - 1) 을 곱하고 합이 1이 되게 맞춘다.
   하드 라벨이 아니라 확률로 가중하므로 국면 경계에서 비중이 튀지 않는다. strength_t 는 설정값에
   모형 일치도(:mod:`hmm`)를 곱한 값이다. 규칙 기반과 HMM 이 어긋나면 틸트가 줄어든다.

risk_budget (v2, 기본)
   v1 은 추세 필터와 카나리아를 차례로 곱했고 빠진 비중이 전부 현금으로 갔다. 그래서 방어가 겹쳐
   평균 현금 비중이 절반을 넘었다. v2 는 "무엇을 들고 있을까"와 "얼마나 들고 있을까"를 나눈다.
3. 추세 점수 tau_i (0~1, 연속): 변동성으로 표준화한 12-1 초과 모멘텀 x 와 이동평균 이격 y 에 대해
       tau_i = [ ramp(x_i) + ramp(y_i) ] / 2,   ramp(v) = clip(1 + v / R, 0, 1)
   추세가 0 이상이면 1, -R 표준편차 이하면 0, 그 사이는 직선. 0/1 스위치가 아니라서 경계에서 뒤집히지 않는다.
4. 구성(상대 비중): u_i = w^틸트_i * (1 - asset_cut * (1 - tau_i)). 현금 외 자산끼리 다시 나눈다.
   추세가 나쁜 자산에서 뺀 몫은 현금이 아니라 추세가 나은 자산으로 간다.
5. 위험 예산(총량): 방어 점수 D = 가중평균(추세 결손, 카나리아), 추세 결손 = sum w^틸트_i (1 - tau_i) / sum w^틸트_i.
       s = 1 - max_cut * clip( (D - deadband) / (1 - deadband), 0, 1 )
   현금 외 자산 합계 = (1 - 틸트 후 현금 비중) * s. 추세와 카나리아는 이 한 숫자를 통해서만 현금 비중을 움직이고,
   현금은 틸트 후 현금 + (1 - 틸트 후 현금) * max_cut 을 넘지 않는다.
6. 자산별 하한·상한. 합은 항상 1.
7. 거래: 편도 회전율이 밴드보다 작으면 거래하지 않고, 넘으면 목표까지 거리의 ``trade_fraction`` 만 거래한다
   (거래비용이 있을 때 목표로 한 번에 가지 않고 일부만 다가가는 규칙: Garleanu & Pedersen 2013, JF 68(6)).

stacked (v1, 비교용으로 남김)
3. 추세 필터: 점수 = (12-1 모멘텀이 현금 자산보다 높은가 + 가격이 10개월 이동평균 위인가) / 2 (0, 0.5, 1).
4. 카나리아: 13612W 모멘텀이 음수인 카나리아 비율 b 만큼 위험자산(role=risky)을 줄인다.
5. 3·4에서 빠진 비중은 전부 현금 자산으로 간다. 6. 상·하한. 7. 회전율 밴드.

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

from .config import QUADRANTS, Config, RiskBudgetParams, TrendParams

# 무작위 보행 가정에서 13612W 의 표준편차를 월간 변동성 sigma_m 의 배수로 나타낸 값 (표준화에 쓴다).
# 13612W = (12 r1 + 4 r3 + 2 r6 + r12) / 4 에서 최근 달 수익률의 계수는 19/4, 2~3번째 달 7/4, 4~6번째 달 3/4, 7~12번째 달 1/4.
_SD_13612W = np.sqrt(19.0**2 + 2 * 7.0**2 + 3 * 3.0**2 + 6 * 1.0**2) / 4.0  # 약 5.55 sigma_m
_VOL_FLOOR_MONTHLY = 0.002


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
    canary_bad: pd.Series  # 나쁜 카나리아 비율 b (risk_budget 에서는 0~1 연속값)
    target: pd.DataFrame  # 최종 목표 비중
    valid: pd.Series  # 신호가 모두 계산된 달
    method: str = "stacked"
    tilt_scale: pd.Series | None = None  # 국면 틸트에 곱한 모형 일치도 (1 = 줄이지 않음)
    trend_deficit: pd.Series | None = None  # 틸트 비중으로 가중한 (1 - 추세 점수)
    defensiveness: pd.Series | None = None  # 방어 점수 D
    risk_scale: pd.Series | None = None  # 현금 외 자산 합계에 곱한 값 s
    composed: pd.DataFrame | None = None  # 구성 조정 뒤, 위험 예산 적용 전 비중 (risk_budget 전용)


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


def _ramp(v: pd.DataFrame | pd.Series, width: float):
    """0 이상이면 1, -width 이하면 0, 그 사이는 직선. NaN 은 그대로 둔다."""
    return (1.0 + v / width).clip(0.0, 1.0)


def trend_strength(prices: pd.DataFrame, cash: str, params: TrendParams, rb: RiskBudgetParams):
    """연속 추세 점수 (0~1), 12-1 모멘텀, 이동평균 상회 여부.

    x = (12-1 모멘텀 - 현금 자산의 12-1 모멘텀) / (sigma_m * sqrt(lookback - skip))
    y = (P / SMA_n - 1) / (sigma_m * c_n),  c_n = sqrt(sum_{j=1}^{n-1} (j/n)^2)   (n = 10 이면 약 1.69)
    분모는 수익률이 무작위 보행일 때 분자의 표준편차다. 그래서 x, y 는 "추세가 잡음의 몇 배인가"로 읽힌다.
    sigma_m 은 최근 ``vol_window`` 개월 월간 수익률의 표준편차. 현금 자산의 점수는 1.
    """
    mom = momentum_12_1(prices, params.momentum_lookback, params.momentum_skip)
    sma = prices.rolling(params.sma_months, min_periods=params.sma_months).mean()
    sma_flag = (prices > sma).astype(float).where(sma.notna())
    sigma = prices.pct_change().rolling(rb.vol_window, min_periods=rb.vol_window).std(ddof=1).clip(lower=_VOL_FLOOR_MONTHLY)
    hurdle = mom[cash] if cash in mom.columns else pd.Series(0.0, index=mom.index)
    span = np.sqrt(float(params.momentum_lookback - params.momentum_skip))
    x = mom.sub(hurdle, axis=0) / (sigma * span)
    sd_sma = np.sqrt(sum((j / params.sma_months) ** 2 for j in range(1, params.sma_months)))
    y = (prices / sma - 1.0) / (sigma * sd_sma)
    score = (_ramp(x, rb.ramp) + _ramp(y, rb.ramp)) / 2.0
    if cash in score.columns:
        score[cash] = 1.0
    return score, mom, sma_flag


def canary_stress(prices: pd.DataFrame, rb: RiskBudgetParams) -> tuple[pd.DataFrame, pd.Series]:
    """카나리아 자산의 13612W 와 연속 스트레스 점수 (0~1).

    자산별로 1 - ramp( 13612W / (sigma_m * 5.55) ) 를 구해 평균한다. 13612W 가 0 이상이면 0,
    -ramp 표준편차 이하면 1.
    """
    mom = momentum_13612w(prices)
    sigma = prices.pct_change().rolling(rb.vol_window, min_periods=rb.vol_window).std(ddof=1).clip(lower=_VOL_FLOOR_MONTHLY)
    stress = 1.0 - _ramp(mom / (sigma * _SD_13612W), rb.ramp)
    return mom, stress.mean(axis=1, skipna=False)


def regime_multipliers(
    quadrant_probs: pd.DataFrame,
    asset_classes: Mapping[str, str],
    tilts: Mapping[str, Mapping[str, float]],
    strength: float | pd.Series,
) -> pd.DataFrame:
    """국면 확률로 가중한 틸트 배수. 확률이 없는 달이나 표에 없는 자산군은 1.

    ``strength`` 는 숫자이거나 월별 Series (모형 일치도를 곱한 값)."""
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


def target_weights(
    prices_local: pd.DataFrame,
    quadrant_probs: pd.DataFrame,
    cfg: Config,
    tilt_scale: pd.Series | None = None,
) -> TargetResult:
    """월별 목표 비중 (회전율 밴드 적용 전).

    Parameters
    ----------
    prices_local : 월말 가격 (현지통화). 유니버스와 카나리아 티커를 포함해야 한다.
    quadrant_probs : 열에 QUADRANTS 가 있는 국면 확률.
    tilt_scale : 국면 틸트 강도에 곱할 월별 값 (0~1). 없으면 1.
    """
    tickers = cfg.tickers
    index = prices_local.index
    probs = quadrant_probs.reindex(index)
    strategic = pd.Series({a.ticker: a.strategic_weight for a in cfg.assets})
    classes = {a.ticker: a.asset_class for a in cfg.assets}
    roles = pd.Series({a.ticker: a.role for a in cfg.assets})

    scale = pd.Series(1.0, index=index) if tilt_scale is None else tilt_scale.reindex(index).fillna(1.0)
    mult = regime_multipliers(probs, classes, cfg.taa.tilts, cfg.taa.tilt_strength * scale)
    tilted = mult.mul(strategic, axis=1)
    tilted = tilted.div(tilted.sum(axis=1), axis=0)

    canary = list(cfg.canary)
    lo, hi = (np.array(x, dtype=float) for x in cfg.bounds())
    cash_pos = tickers.index(cfg.cash)
    probs_ok = probs[list(QUADRANTS)].notna().all(axis=1)

    if cfg.taa.method == "stacked":
        score, mom, sma_flag = trend_scores(prices_local[tickers], cfg.cash, cfg.taa.trend)
        canary_mom = momentum_13612w(prices_local[canary]) if canary else pd.DataFrame(index=index)
        if canary:
            bad = (canary_mom < 0).sum(axis=1) / len(canary)
            bad = bad.where(canary_mom.notna().all(axis=1))
        else:
            bad = pd.Series(0.0, index=index)
        valid = score.notna().all(axis=1) & bad.notna() & probs_ok
        after_trend = tilted * score
        after_trend[cfg.cash] = 0.0
        after_trend[cfg.cash] = 1.0 - after_trend.sum(axis=1, min_count=len(tickers))
        risky = (roles == "risky").to_numpy()
        cut = 1.0 - cfg.taa.canary_strength * bad.fillna(0.0)
        raw_frame = after_trend.copy()
        raw_frame.loc[:, risky] = after_trend.loc[:, risky].mul(cut, axis=0)
        extra: dict = {"method": "stacked", "tilt_scale": scale}
    else:
        rb = cfg.taa.risk_budget
        assert rb is not None  # 설정 검증에서 보장
        score, mom, sma_flag = trend_strength(prices_local[tickers], cfg.cash, cfg.taa.trend, rb)
        if canary:
            canary_mom, bad = canary_stress(prices_local[canary], rb)
        else:
            canary_mom, bad = pd.DataFrame(index=index), pd.Series(0.0, index=index)
        valid = score.notna().all(axis=1) & bad.notna() & probs_ok
        other = [t for t in tickers if t != cfg.cash]
        # 구성: 추세가 나쁜 자산의 상대 비중을 줄이고 현금 외 자산끼리 다시 나눈다
        u = tilted[other] * (1.0 - rb.asset_cut * (1.0 - score[other]))
        exposure = 1.0 - tilted[cfg.cash]
        u_sum = u.sum(axis=1, min_count=len(other))
        composed = u.div(u_sum.where(u_sum > 0), axis=0).mul(exposure, axis=0)
        composed[cfg.cash] = tilted[cfg.cash]
        composed = composed[tickers]
        # 총량: 하나의 위험 예산
        deficit = (tilted[other] * (1.0 - score[other])).sum(axis=1, min_count=len(other)) / exposure.where(exposure > 0)
        total_w = rb.trend_weight + (rb.canary_weight if canary else 0.0)
        d = (rb.trend_weight * deficit + (rb.canary_weight * bad if canary else 0.0)) / total_w
        d_eff = ((d - rb.deadband) / (1.0 - rb.deadband)).clip(0.0, 1.0)
        risk_scale = 1.0 - rb.max_cut * d_eff
        raw_frame = composed.mul(risk_scale, axis=0)
        after_trend = composed
        extra = {"method": "risk_budget", "tilt_scale": scale, "trend_deficit": deficit, "defensiveness": d,
                 "risk_scale": risk_scale, "composed": composed}

    raw = raw_frame.to_numpy(dtype=float)
    out = np.full_like(raw, np.nan)
    for t in np.flatnonzero(valid.to_numpy()):
        row = raw[t].copy()
        row[cash_pos] = 0.0  # 현금은 나머지로 다시 정한다
        out[t] = project_weights(row, lo, hi, cash_pos)
    target = pd.DataFrame(out, index=index, columns=tickers)
    return TargetResult(strategic, mult, tilted, score, after_trend, mom, sma_flag, canary_mom, bad, target, valid, **extra)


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
    trade_fraction: float = 1.0,
) -> HoldingResult:
    """목표 비중 경로에 회전율 밴드를 적용해 실제 보유 비중 경로를 만든다.

    t월 말에 전월 보유 비중이 t월 수익률만큼 움직인 비중(드리프트)과 목표를 비교한다.
    편도 회전율이 ``band`` 이상이면 목표 쪽으로 거리의 ``trade_fraction`` 만큼 옮기고
    (1이면 목표까지), 아니면 그대로 둔다. 드리프트 비중이 하한·상한을 벗어났으면 밴드와 무관하게
    목표로 옮긴다. ``returns`` 는 t-1 -> t 수익률(기준통화)이며 t행에 있어야 한다.
    ``turnover`` 는 목표와 드리프트 사이의 거리이고, 실제 거래량은 ``held - drifted`` 로 구한다.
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
            if out_of_bounds:
                held[t], traded[t] = tgt[t], True
            elif turnover[t] >= band:
                # 목표와 드리프트가 모두 상·하한 안이므로 그 사이의 점도 안에 있다
                held[t], traded[t] = drifted[t] + trade_fraction * (tgt[t] - drifted[t]), True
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
