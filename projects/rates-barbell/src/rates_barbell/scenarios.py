"""보유기간 금리 시나리오 손익과 손익분기 금리 상승폭.

근사식 (보유기간 h 년, 기간 말에 금리가 dy 만큼 움직였다고 본다):

    수익률 ~= carry + roll-down - D dy + 0.5 C dy^2
    carry     = (y - 보수) h
    roll-down = D (y(tau) - y(tau - h))      # 곡선이 그대로일 때 만기가 h 만큼 줄며 생기는 이익

출처
- Ilmanen, A. (1995), "Understanding the Yield Curve, Part 1: Overview of Forward Rate Analysis",
  Salomon Brothers — carry / rolling yield / 듀레이션·컨벡시티 효과 분해.
- Tuckman & Serrat, *Fixed Income Securities*, 3rd ed., ch. 3 (carry, roll-down), ch. 4.
- Fabozzi, *Bond Markets, Analysis, and Strategies*, ch. 4 (2차 근사).

ETF 는 만기를 일정하게 유지하므로 D, C 는 보유기간 동안 그대로라고 본다.
개별 채권에 쓸 때는 보유기간 말(만기 tau - h)의 D, C 를 넣어야 완전 재평가와 맞는다.
"""
from __future__ import annotations

from typing import Callable, Mapping

import numpy as np
import pandas as pd

from .curve import scenario_shift
from .etf import Instrument

Curve = Callable[[float], float]


def carry(inst: Instrument, horizon: float) -> float:
    return inst.net_yield * horizon


def roll_down(inst: Instrument, curve: Curve | None, horizon: float) -> float:
    """D x (y(tau) - y(tau - h)). 우상향 곡선이면 양수. 곡선이 없으면 0."""
    if curve is None:
        return 0.0
    t1 = max(inst.tenor - horizon, 1.0 / 12.0)
    return inst.duration * (float(curve(inst.tenor)) - float(curve(t1)))


def horizon_pnl(inst: Instrument, dy: float, horizon: float, curve: Curve | None = None) -> dict[str, float]:
    """한 종목의 보유기간 수익률 분해. dy 는 그 종목 대표 만기의 금리 변화(소수)."""
    c = carry(inst, horizon)
    r = roll_down(inst, curve, horizon)
    dur = -inst.duration * dy
    cvx = 0.5 * inst.convexity * dy * dy
    return {"carry": c, "roll": r, "duration": dur, "convexity": cvx, "total": c + r + dur + cvx}


def scenario_pnl(
    inst: Instrument, nodes_bp: Mapping[float, float], horizon: float, curve: Curve | None = None
) -> dict[str, float]:
    """곡선 시나리오(만기별 bp 충격)에서의 보유기간 수익률."""
    return horizon_pnl(inst, float(scenario_shift(nodes_bp, inst.tenor)), horizon, curve)


def scenario_grid(
    instruments: list[Instrument],
    scenarios: Mapping[str, Mapping[float, float]],
    horizon: float,
    curves: Mapping[str, Curve] | None = None,
) -> pd.DataFrame:
    """종목 x 시나리오 보유기간 수익률 표 (소수). '금리 불변' 열을 맨 앞에 넣는다."""
    curves = curves or {}
    rows = {}
    for inst in instruments:
        cv = curves.get(inst.market)
        row = {"금리 불변": horizon_pnl(inst, 0.0, horizon, cv)["total"]}
        for name, nodes in scenarios.items():
            row[name] = scenario_pnl(inst, nodes, horizon, cv)["total"]
        rows[inst.ticker] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def breakeven_yield_rise(inst: Instrument, horizon: float, curve: Curve | None = None) -> dict[str, float]:
    """보유기간 수익률이 0 이 되는 금리 상승폭(소수).

    선형: dy* = (carry + roll) / D.
    2차:  0.5 C dy^2 - D dy + (carry + roll) = 0 의 작은 근
          dy* = (D - sqrt(D^2 - 2 C (carry + roll))) / C.
    판별식이 음수면 컨벡시티 덕에 손실 구간이 없다는 뜻이라 inf 를 돌려준다.
    """
    k = carry(inst, horizon) + roll_down(inst, curve, horizon)
    D, C = inst.duration, inst.convexity
    linear = k / D if D > 0 else np.inf
    if C <= 0:
        quad = linear
    else:
        disc = D * D - 2.0 * C * k
        quad = (D - np.sqrt(disc)) / C if disc >= 0 else np.inf
    return {"cushion": k, "linear": linear, "quadratic": quad}


def breakeven_table(
    instruments: list[Instrument], horizon: float, curves: Mapping[str, Curve] | None = None
) -> pd.DataFrame:
    """종목별 carry, roll-down, 손익분기 금리 상승폭(bp)."""
    curves = curves or {}
    rows = {}
    for inst in instruments:
        cv = curves.get(inst.market)
        be = breakeven_yield_rise(inst, horizon, cv)
        rows[inst.ticker] = {
            "carry": carry(inst, horizon),
            "roll": roll_down(inst, cv, horizon),
            "breakeven_bp": be["quadratic"] * 1e4,
            "breakeven_linear_bp": be["linear"] * 1e4,
        }
    return pd.DataFrame.from_dict(rows, orient="index")
