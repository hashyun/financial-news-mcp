"""변동성 타게팅: 노출 = 목표 변동성 / 예측 변동성."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import TRADING_DAYS


def target_exposure(forecast_vol: float, target_vol: float, max_leverage: float = 1.0) -> float:
    """한 시점의 제안 노출. 예측이 0 이하이거나 결측이면 0."""
    if not np.isfinite(forecast_vol) or forecast_vol <= 0:
        return 0.0
    return float(min(max_leverage, target_vol / forecast_vol))


def exposure_path(
    forecast_vol: pd.Series,
    target_vol: float,
    max_leverage: float = 1.0,
    band: float = 0.0,
    smooth: float = 0.0,
) -> pd.Series:
    """예측 변동성 시계열에서 노출 경로를 만든다.

    raw_t   = min(max_leverage, target / forecast_t)
    smooth  : 0 이면 끔. 0 < smooth < 1 이면 s_t = smooth * s_{t-1} + (1 - smooth) * raw_t (지수평활).
    band    : 무거래 구간. |s_t / 현재노출 - 1| <= band 이면 현재 노출을 유지.

    변동성으로 노출을 조절하는 전략 자체는 Moreira & Muir (2017), J. Finance 72(4),
    자산군별 효과와 한계는 Harvey et al. (2018), J. Portfolio Management 45(1) 참고.
    t 시점 값은 t까지의 정보로 정한 것이므로 t+1 수익률에 적용해야 한다 (managed_returns 가 처리).
    """
    if not 0.0 <= smooth < 1.0:
        raise ValueError("smooth는 [0, 1) 안이어야 합니다")
    f = forecast_vol.to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.where(np.isfinite(f) & (f > 0), np.minimum(max_leverage, target_vol / f), 0.0)
    out = np.empty(len(raw))
    s = cur = raw[0] if len(raw) else 0.0
    for i, x in enumerate(raw):
        s = smooth * s + (1.0 - smooth) * x
        if i == 0 or cur <= 0 or abs(s / cur - 1.0) > band:
            cur = s
        out[i] = cur
    return pd.Series(out, index=forecast_vol.index, name="exposure")


def managed_returns(returns: pd.Series, exposure: pd.Series) -> pd.Series:
    """노출을 하루 늦춰 수익률에 곱한다 (단순수익률 기준 근사, 조달비용·거래비용 없음)."""
    lagged = exposure.shift(1).reindex(returns.index)
    return (lagged * returns).dropna().rename("managed")


def realized_vol(returns: pd.Series) -> float:
    """연율화 실현 변동성."""
    return float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))


def targeting_summary(returns: pd.Series, exposure: pd.Series, target_vol: float, window: int = 63) -> dict:
    """타게팅 전후 비교: 실현 변동성, 구간별 변동성의 흩어짐, 회전율."""
    man = managed_returns(returns, exposure)
    raw = returns.reindex(man.index)

    def roll(x: pd.Series) -> pd.Series:
        return (x.rolling(window).std() * np.sqrt(TRADING_DAYS)).dropna()

    return {
        "target_vol": target_vol,
        "unmanaged_vol": realized_vol(raw),
        "managed_vol": realized_vol(man),
        # 구간(window)별 실현 변동성이 목표에서 떨어진 정도의 RMSE
        "unmanaged_rolling_rmse": float(np.sqrt(((roll(raw) - target_vol) ** 2).mean())),
        "managed_rolling_rmse": float(np.sqrt(((roll(man) - target_vol) ** 2).mean())),
        "avg_exposure": float(exposure.mean()),
        "annual_turnover": float(exposure.diff().abs().sum() / max(len(exposure), 1) * TRADING_DAYS),
        "n": len(man),
    }
