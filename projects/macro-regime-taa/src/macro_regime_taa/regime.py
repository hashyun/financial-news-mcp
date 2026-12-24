"""성장 x 물가 사분면 국면 분류.

규칙 기반이고 모든 계산은 과거 값만 쓴다(뒤로 도는 이동창, 지연 이동).

지표 i, 기준월 t에 대해
    y_{i,t} = 변환(x_{i,t})                              전년비 / 12개월 차분 / 수준
    m_{i,t} = MA_s(y_i)_t - MA_l(y_i)_t                  모멘텀 (기본 s=3, l=12)
    z_{i,t} = clip( sign_i * m_{i,t} / RMS_W(m_i)_t, +-c )  0을 중심으로 한 표준화
    z^a_{i,t} = z_{i,t - lag_i}                          발표 시차만큼 뒤로 민 값 (t에 쓸 수 있는 값)

``signal: level`` 지표(장단기 금리차처럼 변화가 아니라 수준이 신호인 지표)는 모멘텀 대신
    m_{i,t} = y_{i,t} - mean_W(y_i)_t,   z_{i,t} = clip( sign_i * m_{i,t} / std_W(y_i)_t, +-c )
를 쓴다. 금리차는 평소에 양수라서 0을 중립으로 두면 거의 항상 '성장 상승'으로 읽힌다. 그래서
과거 창의 평균을 중립으로 둔다 (금리차의 경기 선행성: Estrella & Mishkin 1998, REStat).

차원 d (성장, 물가)에 대해
    C_{d,t} = sum_i w_i z^a_{i,t} / sum_i w_i            그 달에 값이 있는 지표만
    S_{d,t} = EWMA_h(C_d)_t                              반감기 h 개월
    p_{d,t} = Phi(S_{d,t} / kappa)                       P(상승)

사분면 확률은 두 차원이 독립이라고 보고 곱한다:
    P(goldilocks) = p_g (1 - p_pi),  P(reflation)   = p_g p_pi,
    P(stagflation) = (1 - p_g) p_pi, P(deflation)   = (1 - p_g)(1 - p_pi)

표준화에서 평균을 빼지 않는 이유: 모멘텀의 중립점은 0이다. 과거 평균을 빼면 둔화가 오래
이어질 때 그 둔화가 '평균'이 되어 중립으로 읽힌다.

p는 보정(calibration)된 사후확률이 아니라 합성지수를 0~1로 옮긴 점수다. kappa가 작을수록
확률이 0과 1 쪽으로 쏠린다.

사분면 틀은 Greetham & Hartnett (2004, Merrill Lynch "The Investment Clock")와
Ilmanen, Maloney & Ross (2014, "Exploring Macroeconomic Sensitivities", JPM)를 따랐다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.special import ndtr

from .config import DIMENSIONS, QUADRANTS, IndicatorSpec, RegimeParams
from .data.macro import apply_publication_lag

QUADRANT_KO = {
    "goldilocks": "골디락스 (성장↑ 물가↓)",
    "reflation": "리플레이션 (성장↑ 물가↑)",
    "stagflation": "스태그플레이션 (성장↓ 물가↑)",
    "deflation": "디플레이션 (성장↓ 물가↓)",
}


QUADRANT_SHORT = {"goldilocks": "골디락스", "reflation": "리플레이션", "stagflation": "스태그플레이션", "deflation": "디플레이션"}


@dataclass(frozen=True)
class RegimeResult:
    """국면 분류 결과. ``*_ref`` 는 기준월 색인, 나머지는 '쓸 수 있게 된 달' 색인."""

    transformed_ref: pd.DataFrame  # y
    momentum_ref: pd.DataFrame  # m
    z_ref: pd.DataFrame  # 부호 반영 z
    z: pd.DataFrame  # 발표 시차 반영 z^a
    ref_month: pd.DataFrame  # 각 달에 쓰인 값의 기준월
    composite: pd.DataFrame  # 열: growth, inflation (평활 전)
    smoothed: pd.DataFrame  # 열: growth, inflation (평활 후)
    probs: pd.DataFrame  # 열: p_growth_up, p_inflation_up, QUADRANTS...
    label: pd.Series
    leading: pd.DataFrame | None = None  # 선행지표만의 평활 합성지수 (열: growth, inflation)
    coincident: pd.DataFrame | None = None  # 동행·후행 지표만의 평활 합성지수


def transform(x: pd.Series, kind: str) -> pd.Series:
    """수준 계열을 국면 판단용 값으로 바꾼다."""
    if kind == "yoy":
        return x / x.shift(12) - 1.0
    if kind == "diff12":
        return x - x.shift(12)
    if kind == "level":
        return x.astype(float)
    raise ValueError(f"알 수 없는 변환: {kind}")


def momentum(y: pd.Series, short: int, long: int) -> pd.Series:
    """단기 이동평균 - 장기 이동평균. 양수면 '올라가는 중'."""
    return y.rolling(short, min_periods=short).mean() - y.rolling(long, min_periods=long).mean()


def zero_anchored_z(m: pd.Series, window: int, min_periods: int, clip: float) -> pd.Series:
    """0을 중심으로 한 표준화: m / sqrt(뒤로 도는 창의 mean(m^2))."""
    rms = np.sqrt((m**2).rolling(window, min_periods=min_periods).mean())
    return (m / rms.where(rms > 0)).clip(-clip, clip)


def level_z(y: pd.Series, window: int, min_periods: int, clip: float) -> tuple[pd.Series, pd.Series]:
    """수준 신호: (과거 창 평균과의 차이, 그 차이를 과거 창 표준편차로 나눈 z). 뒤로만 보는 창이다."""
    roll = y.rolling(window, min_periods=min_periods)
    dev = y - roll.mean()
    sd = roll.std(ddof=0)
    return dev, (dev / sd.where(sd > 0)).clip(-clip, clip)


def indicator_panel(macro: pd.DataFrame, specs: Sequence[IndicatorSpec], params: RegimeParams):
    """지표별 변환값, 모멘텀(수준 신호 지표는 평균과의 차이), z (모두 기준월 색인)."""
    y, m, z = {}, {}, {}
    for spec in specs:
        y[spec.id] = transform(macro[spec.id], spec.transform)
        if spec.signal == "level":
            m[spec.id], raw_z = level_z(y[spec.id], params.z_window, params.z_min_periods, params.z_clip)
        else:
            m[spec.id] = momentum(y[spec.id], params.momentum_short, params.momentum_long)
            raw_z = zero_anchored_z(m[spec.id], params.z_window, params.z_min_periods, params.z_clip)
        z[spec.id] = spec.sign * raw_z
    return pd.DataFrame(y), pd.DataFrame(m), pd.DataFrame(z)


def composite(z: pd.DataFrame, specs: Sequence[IndicatorSpec], dimension: str, region: str | None = None,
              timing: Sequence[str] | None = None) -> pd.Series:
    """가중평균 합성지수. 그 달에 값이 없는 지표는 빼고 가중치를 다시 맞춘다.

    ``timing`` 을 주면 그 분류(leading / coincident / lagging)의 지표만 쓴다. 해당 지표가 없으면 전부 NaN.
    """
    chosen = [s for s in specs if s.dimension == dimension and (region in (None, "all") or s.region == region)]
    if not chosen:
        raise ValueError(f"{dimension}/{region} 에 해당하는 지표가 없습니다")
    if timing is not None:
        chosen = [s for s in chosen if s.timing in timing]
        if not chosen:
            return pd.Series(np.nan, index=z.index, name=dimension)
    w = pd.Series({s.id: s.weight for s in chosen})
    block = z[w.index]
    num = block.mul(w, axis=1).sum(axis=1, min_count=1)
    den = block.notna().mul(w, axis=1).sum(axis=1)
    return (num / den.where(den > 0)).rename(dimension)


def smooth(series: pd.Series, halflife: float) -> pd.Series:
    """지수가중평균. 과거 값만 쓰고, 원래 값이 없는 달은 비워 둔다."""
    return series.ewm(halflife=halflife, adjust=True, ignore_na=True).mean().where(series.notna())


def up_probability(smoothed: pd.Series, scale: float) -> pd.Series:
    """P(상승) = Phi(S / kappa)."""
    return pd.Series(ndtr(smoothed.to_numpy(dtype=float) / scale), index=smoothed.index).where(smoothed.notna())


def quadrant_probabilities(p_growth: pd.Series, p_inflation: pd.Series) -> pd.DataFrame:
    """두 차원이 독립이라고 보고 사분면 확률을 만든다. 행의 합은 1."""
    out = pd.DataFrame(
        {
            "p_growth_up": p_growth,
            "p_inflation_up": p_inflation,
            "goldilocks": p_growth * (1 - p_inflation),
            "reflation": p_growth * p_inflation,
            "stagflation": (1 - p_growth) * p_inflation,
            "deflation": (1 - p_growth) * (1 - p_inflation),
        }
    )
    return out


def hard_labels(quadrant_probs: pd.DataFrame, switch_margin: float) -> pd.Series:
    """확률이 가장 높은 국면. 단, 현재 라벨보다 ``switch_margin`` 넘게 높아야 바꾼다."""
    values = quadrant_probs[list(QUADRANTS)].to_numpy(dtype=float)
    labels = np.full(len(values), None, dtype=object)
    current: int | None = None
    for t, row in enumerate(values):
        if np.isnan(row).any():
            current = None
            continue
        best = int(np.argmax(row))
        if current is None or row[best] > row[current] + switch_margin:
            current = best
        labels[t] = QUADRANTS[current]
    return pd.Series(labels, index=quadrant_probs.index, name="regime")


def classify(
    macro: pd.DataFrame,
    specs: Sequence[IndicatorSpec],
    params: RegimeParams,
    index: pd.DatetimeIndex | None = None,
) -> RegimeResult:
    """거시지표 수준 계열(기준월 색인)에서 월별 국면 확률과 라벨을 만든다.

    ``index`` 는 결과를 맞출 월말 색인(보통 가격의 월말 색인). 주지 않으면 자료 범위를 쓴다.
    """
    y, m, z_ref = indicator_panel(macro, specs, params)
    lags = {s.id: s.lag_months for s in specs}
    z = apply_publication_lag(z_ref, lags, index, params.max_stale_months)
    # 각 달에 실제로 쓰인 값의 기준월 (리포트에서 "몇 월 자료인지" 보여주는 용도)
    ref_dates = pd.DataFrame({c: z_ref.index.where(z_ref[c].notna()) for c in z_ref.columns}, index=z_ref.index)
    ref_month = apply_publication_lag(ref_dates, lags, z.index, params.max_stale_months)

    comp = pd.DataFrame({d: composite(z, specs, d) for d in DIMENSIONS})
    smoothed = comp.apply(smooth, halflife=params.smooth_halflife)
    probs = quadrant_probabilities(
        up_probability(smoothed["growth"], params.prob_scale),
        up_probability(smoothed["inflation"], params.prob_scale),
    )
    label = hard_labels(probs, params.label_switch_margin)
    lead = pd.DataFrame({d: smooth(composite(z, specs, d, timing=("leading",)), params.smooth_halflife) for d in DIMENSIONS})
    coin = pd.DataFrame(
        {d: smooth(composite(z, specs, d, timing=("coincident", "lagging")), params.smooth_halflife) for d in DIMENSIONS}
    )
    return RegimeResult(y, m, z_ref, z, ref_month, comp, smoothed, probs, label, lead, coin)


def region_growth_probability(result: RegimeResult, specs: Sequence[IndicatorSpec], params: RegimeParams,
                              region: str) -> pd.Series:
    """특정 지역 지표만으로 계산한 P(성장 상승). ``region="all"`` 이면 전체 지표."""
    if region == "all":
        return result.probs["p_growth_up"]
    comp = composite(result.z, specs, "growth", region)
    return up_probability(smooth(comp, params.smooth_halflife), params.prob_scale)


def drivers(result: RegimeResult, specs: Sequence[IndicatorSpec], date: pd.Timestamp) -> pd.DataFrame:
    """``date`` 의 합성지수를 지표별 기여도로 나눈다.

    기여도 = w_i z_i / (그 달에 값이 있는 같은 차원 지표의 가중치 합). 차원별로 더하면 평활 전 합성지수다.
    """
    rows = []
    z_row = result.z.loc[date]
    for spec in specs:
        z = z_row[spec.id]
        peers = [s for s in specs if s.dimension == spec.dimension and pd.notna(z_row[s.id])]
        den = sum(s.weight for s in peers)
        ref = result.ref_month.loc[date, spec.id]
        has = pd.notna(z) and pd.notna(ref)
        rows.append(
            {
                "id": spec.id,
                "name": spec.name,
                "region": spec.region,
                "dimension": spec.dimension,
                "ref_month": ref if has else pd.NaT,
                "value": result.transformed_ref.loc[ref, spec.id] if has else np.nan,
                "momentum": result.momentum_ref.loc[ref, spec.id] if has else np.nan,
                "z": z,
                "contribution": spec.weight * z / den if has and den > 0 else np.nan,
                "transform": spec.transform,
                "sign": spec.sign,
                "timing": spec.timing,
                "signal": spec.signal,
            }
        )
    return pd.DataFrame(rows).set_index("id")


# --------------------------------------------------------------------------- direction

DIRECTION_KO = {"up": "상승", "down": "하강", "flat": "횡보", "turning_up": "반등 조짐", "turning_down": "꺾이는 조짐"}
# 휴대폰에서 그림 문자로 바뀌지 않는 화살표만 쓴다. '?' 는 아직 확인되지 않은 조짐이라는 뜻.
DIRECTION_ARROW = {"up": "↑", "down": "↓", "flat": "→", "turning_up": "↑?", "turning_down": "↓?"}


def _direction_label(change: float, gap: float, threshold: float) -> str:
    """합성지수의 최근 변화와 선행-동행 격차로 방향을 정한다.

    - 둘 다 위(아래): up (down)
    - 변화는 아래(또는 횡보)인데 선행지표가 동행지표보다 뚜렷이 위: turning_up (반대는 turning_down)
    - 그 밖: 변화의 부호. 변화가 문턱보다 작으면 flat
    격차를 알 수 없으면(선행지표 없음) 변화만으로 정한다.
    """
    c = 0 if pd.isna(change) or abs(change) < threshold else int(np.sign(change))
    g = 0 if pd.isna(gap) or abs(gap) < threshold else int(np.sign(gap))
    if c > 0 and g >= 0:
        return "up"
    if c < 0 and g <= 0:
        return "down"
    if c <= 0 and g > 0:
        return "turning_up"
    if c >= 0 and g < 0:
        return "turning_down"
    return "flat"


def direction(result: RegimeResult, specs: Sequence[IndicatorSpec], params: RegimeParams, date: pd.Timestamp) -> dict:
    """``date`` 시점의 '방향' 요약: 수준, 최근 변화, 선행-동행 격차, 선행지표별 움직임.

    전부 ``date`` 까지의 값만 쓴다. 예측이 아니라 "지금 지표가 어느 쪽으로 움직이고 있는가"의 요약이다.
    """
    k = params.direction_window
    pos = result.smoothed.index.get_loc(date)
    prev = result.smoothed.index[pos - k] if pos >= k else None
    out: dict = {"window": k, "dimensions": {}, "leaders": []}
    lead_p = {}
    for dim in DIMENSIONS:
        level = float(result.smoothed.loc[date, dim])
        before = float(result.smoothed.loc[prev, dim]) if prev is not None else float("nan")
        change = level - before
        lead = float(result.leading.loc[date, dim]) if result.leading is not None else float("nan")
        coin = float(result.coincident.loc[date, dim]) if result.coincident is not None else float("nan")
        gap = lead - coin
        label = _direction_label(change, gap, params.direction_threshold)
        col = "p_growth_up" if dim == "growth" else "p_inflation_up"
        lead_p[dim] = float(ndtr(lead / params.prob_scale)) if not np.isnan(lead) else float("nan")
        out["dimensions"][dim] = {
            "level": level, "prob_up": float(result.probs.loc[date, col]), "change": change,
            "leading": lead, "coincident": coin, "gap": gap, "label": label,
        }
    # 선행지표만으로 본 국면: 지금 국면과 다르면 '그쪽으로 향하는 중'으로 읽는다
    if not any(np.isnan(v) for v in lead_p.values()):
        g, i = lead_p["growth"], lead_p["inflation"]
        quad = {"goldilocks": g * (1 - i), "reflation": g * i, "stagflation": (1 - g) * i, "deflation": (1 - g) * (1 - i)}
        out["leading_regime"] = max(quad, key=quad.get)
        out["leading_probs"] = quad
    else:
        out["leading_regime"], out["leading_probs"] = None, {}
    for spec in specs:
        if spec.timing != "leading":
            continue
        z_now = result.z.loc[date, spec.id]
        z_before = result.z.loc[prev, spec.id] if prev is not None else np.nan
        out["leaders"].append({
            "id": spec.id, "name": spec.name, "dimension": spec.dimension, "region": spec.region,
            "z": float(z_now), "change": float(z_now - z_before),
        })
    return out
