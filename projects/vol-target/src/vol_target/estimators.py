"""범위(고가·저가) 기반 일간 분산 추정량."""
from __future__ import annotations

import numpy as np
import pandas as pd

_LN2 = np.log(2.0)


def parkinson(ohlc: pd.DataFrame) -> pd.Series:
    """Parkinson (1980), J. Business 53(1): sigma2 = (ln H/L)^2 / (4 ln 2).

    표류가 없는 브라운 운동에서 불편. 장중 구간만 본다.
    """
    hl = np.log(ohlc["high"] / ohlc["low"])
    return (hl**2 / (4.0 * _LN2)).rename("parkinson")


def garman_klass(ohlc: pd.DataFrame) -> pd.Series:
    """Garman & Klass (1980), J. Business 53(1), 실용형 추정량:

    sigma2 = 0.5 (ln H/L)^2 - (2 ln 2 - 1) (ln C/O)^2.
    표류 0 가정. Parkinson보다 분산이 작다.
    """
    hl = np.log(ohlc["high"] / ohlc["low"])
    co = np.log(ohlc["close"] / ohlc["open"])
    return (0.5 * hl**2 - (2.0 * _LN2 - 1.0) * co**2).rename("garman_klass")


def rogers_satchell(ohlc: pd.DataFrame) -> pd.Series:
    """Rogers & Satchell (1991), Ann. Appl. Probab. 1(4): 표류가 있어도 불편.

    sigma2 = ln(H/C) ln(H/O) + ln(L/C) ln(L/O).
    """
    h, l, o, c = (np.log(ohlc[k]) for k in ("high", "low", "open", "close"))
    return ((h - c) * (h - o) + (l - c) * (l - o)).rename("rogers_satchell")


_KINDS = {"parkinson": parkinson, "gk": garman_klass, "garman_klass": garman_klass, "rs": rogers_satchell}


def daily_variance_proxy(ohlc: pd.DataFrame, kind: str = "gk", overnight: bool = True) -> pd.Series:
    """하루 전체(종가-종가)의 분산 대용치.

    kind = "sq" 이면 종가 로그수익률 제곱 (첫 날은 NaN).
    그 외에는 장중 범위 추정량에, overnight=True 면 전일 종가-당일 시가 수익률 제곱을 더한다.
    범위 추정량은 장중만 재므로 갭을 더해야 종가-종가 분산과 같은 대상을 잰다.
    """
    if kind == "sq":
        return (np.log(ohlc["close"]).diff() ** 2).rename("sq")
    if kind not in _KINDS:
        raise ValueError(f"알 수 없는 추정량: {kind!r}")
    v = _KINDS[kind](ohlc)
    if overnight:
        gap = np.log(ohlc["open"] / ohlc["close"].shift(1)).fillna(0.0)
        v = v + gap**2
    return v.clip(lower=0.0).rename(kind)
