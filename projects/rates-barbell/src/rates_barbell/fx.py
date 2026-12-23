"""환율 층: 환헤지 비용(커버드 금리평가 근사), 환노출 자산의 원화 환산, 환율 통계.

커버드 금리평가(CIP): F / S = (1 + r_d t) / (1 + r_f t)   (S, F: 1달러당 원, r_d 원화 금리, r_f 달러 금리).
달러 자산을 들고 달러를 선물환으로 파는 원화 투자자는 기간 t 동안 F/S - 1 을 얻는다.
그 부호를 뒤집은 것이 헤지 비용이다:

    연 헤지 비용 = (r_f - r_d) / (1 + r_f t) + basis

달러 금리가 원화 금리보다 높으면 양수(비용), 낮으면 음수(이익). basis 는 통화스왑 베이시스 등 CIP 이탈분으로,
이 저장소는 그 자료를 받지 않으므로 설정값(기본 0)을 그대로 더한다.
출처: Hull, *Options, Futures, and Other Derivatives*, ch. 5 (forward exchange rates);
      Du, Tepper & Verdelhan (2018), "Deviations from Covered Interest Rate Parity", J. of Finance 73(3) — basis.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


def cip_hedge_cost(r_foreign: float, r_domestic: float, tenor: float = 1.0, basis: float = 0.0) -> float:
    """연 헤지 비용(소수). r_foreign, r_domestic 은 만기 tenor(년)의 단리 금리(소수)."""
    return (r_foreign - r_domestic) / (1.0 + r_foreign * tenor) + basis


def hedge_cost_from_curves(
    curve_foreign: Callable[[float], float], curve_domestic: Callable[[float], float], tenor: float = 1.0,
    basis: float = 0.0,
) -> float:
    """두 곡선의 같은 만기 금리로 계산한 연 헤지 비용. 국채 금리를 단기 자금 금리 대신 쓴 근사다."""
    return cip_hedge_cost(float(curve_foreign(tenor)), float(curve_domestic(tenor)), tenor, basis)


def krw_return(local: pd.Series | np.ndarray | float, fx: pd.Series | np.ndarray | float):
    """환노출 자산의 원화 수익률 = (1 + 현지 수익률)(1 + 환율 변화) - 1."""
    return (1.0 + local) * (1.0 + fx) - 1.0


def fx_stats(fx_ret: pd.Series, equity_ret: pd.Series, window: int = 252) -> dict[str, float]:
    """환율 일간 수익률의 연 변동성과 주식 묶음과의 상관 (최근 window 일, 전체)."""
    df = pd.concat([fx_ret.rename("fx"), equity_ret.rename("eq")], axis=1, sort=True).dropna()
    if len(df) < 20:
        return {"vol": np.nan, "corr_equity": np.nan, "corr_equity_full": np.nan, "n": float(len(df))}
    rec = df.iloc[-window:]
    return {
        "vol": float(rec["fx"].std() * np.sqrt(252)),
        "corr_equity": float(rec["fx"].corr(rec["eq"])),
        "corr_equity_full": float(df["fx"].corr(df["eq"])),
        "n": float(len(df)),
    }
