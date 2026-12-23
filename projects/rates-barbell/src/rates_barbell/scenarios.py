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

ETF 가 사다리(rungs: 만기 m_i, 비중 w_i, D_i, C_i)로 표현돼 있으면 만기마다 따로 계산해 더한다:

    수익률 ~= carry + sum w_i D_i (y(m_i) - y(m_i - h)) - sum w_i D_i dy(m_i) + 0.5 sum w_i C_i dy(m_i)^2

곡선 기울기가 바뀌는 충격에서 dy(m_i) 가 만기마다 달라지는 것이 반영된다.
원화 기준 손익: 환노출이면 (1 + 현지 수익률)(1 + 환율 변화) - 1, 환헤지면 현지 수익률 - 헤지비용 x h.

시나리오 충격은 {만기: bp} (모든 곡선에 같은 충격) 또는 {"KR": {...}, "US": {...}} (곡선별 충격) 로 적는다.

ETF 는 만기를 일정하게 유지하므로 D, C 는 보유기간 동안 그대로라고 본다.
개별 채권에 쓸 때는 보유기간 말(만기 tau - h)의 D, C 를 넣어야 완전 재평가와 맞는다.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from .curve import scenario_shift
from .etf import Instrument

Curve = Callable[[float], float]


def carry(inst: Instrument, horizon: float) -> float:
    return inst.net_yield * horizon


def roll_down(inst: Instrument, curve: Curve | None, horizon: float) -> float:
    """sum w_i D_i (y(m_i) - y(m_i - h)). 우상향 곡선이면 양수. 곡선이 없으면 0."""
    if curve is None:
        return 0.0
    m, wd, _ = inst.rung_arrays()
    return float(sum(d * (float(curve(float(t))) - float(curve(max(float(t) - horizon, 1.0 / 12.0)))) for t, d in zip(m, wd)))


def horizon_pnl(inst: Instrument, dy: float, horizon: float, curve: Curve | None = None) -> dict[str, float]:
    """한 종목의 보유기간 수익률 분해. dy 는 모든 만기에 같은 금리 변화(소수)."""
    c = carry(inst, horizon)
    r = roll_down(inst, curve, horizon)
    dur = -inst.duration * dy
    cvx = 0.5 * inst.convexity * dy * dy
    return {"carry": c, "roll": r, "duration": dur, "convexity": cvx, "total": c + r + dur + cvx}


def market_shifts(spec: Mapping[Any, Any], market: str) -> Mapping[float, float]:
    """시나리오 충격에서 해당 곡선의 {만기: bp} 를 꺼낸다.

    키가 시장 이름(KR, US ...)이면 곡선별 충격이고, 그 시장이 없으면 충격 0 으로 본다.
    키가 만기(숫자)면 모든 곡선에 같은 충격이다.
    """
    if spec and all(isinstance(k, str) and not _is_number(k) for k in spec):
        up = {str(k).upper(): v for k, v in spec.items()}
        return up.get(market.upper()) or {0.0: 0.0}
    return spec or {0.0: 0.0}


def _is_number(x: str) -> bool:
    try:
        float(x)
        return True
    except ValueError:
        return False


def is_per_market(spec: Mapping[Any, Any]) -> bool:
    return bool(spec) and all(isinstance(k, str) and not _is_number(k) for k in spec)


def rung_pnl(inst: Instrument, dy_rungs: np.ndarray, horizon: float, curve: Curve | None = None) -> np.ndarray:
    """사다리 만기별 금리 변화 dy_rungs (..., 구간 수) 에 대한 현지통화 보유기간 수익률 (...)."""
    _, wd, wc = inst.rung_arrays()
    dy = np.asarray(dy_rungs, dtype=float)
    return carry(inst, horizon) + roll_down(inst, curve, horizon) - dy @ wd + 0.5 * (dy * dy) @ wc


def to_krw(inst: Instrument, local: np.ndarray | float, fx: np.ndarray | float = 0.0, hedge_cost: float = 0.0,
           horizon: float = 1.0) -> np.ndarray | float:
    """현지통화 수익률을 원화 기준으로 바꾼다.

    환노출: (1 + r)(1 + fx) - 1.  환헤지: r - hedge_cost x horizon (환율 변화는 지워진다고 본다).
    hedge_cost 는 연율(소수), 양수면 비용. 원화 자산이면 그대로.
    """
    if inst.currency.upper() == "KRW":
        return local
    if inst.hedged:
        return local - hedge_cost * horizon
    return (1.0 + local) * (1.0 + fx) - 1.0


def scenario_pnl(
    inst: Instrument, nodes_bp: Mapping[Any, Any], horizon: float, curve: Curve | None = None,
    fx: float = 0.0, hedge_cost: float = 0.0,
) -> dict[str, float]:
    """곡선 시나리오(만기별 bp 충격)에서의 보유기간 수익률. 'total' 은 원화 기준, 'local' 은 현지통화 기준."""
    nodes = market_shifts(nodes_bp, inst.market)
    m, wd, wc = inst.rung_arrays()
    dy = np.atleast_1d(scenario_shift(nodes, m))
    c, r = carry(inst, horizon), roll_down(inst, curve, horizon)
    dur, cvx = float(-(dy @ wd)), float(0.5 * (dy * dy) @ wc)
    local = c + r + dur + cvx
    total = float(to_krw(inst, local, fx, hedge_cost, horizon))
    return {"carry": c, "roll": r, "duration": dur, "convexity": cvx, "local": local, "currency": total - local, "total": total}


def scenario_grid(
    instruments: list[Instrument],
    scenarios: Mapping[str, Mapping[Any, Any]],
    horizon: float,
    curves: Mapping[str, Curve] | None = None,
) -> pd.DataFrame:
    """종목 x 시나리오 보유기간 수익률 표 (소수, 현지통화 기준). '금리 불변' 열을 맨 앞에 넣는다."""
    curves = curves or {}
    rows = {}
    for inst in instruments:
        cv = curves.get(inst.market)
        row = {"금리 불변": horizon_pnl(inst, 0.0, horizon, cv)["total"]}
        for name, nodes in scenarios.items():
            row[name] = scenario_pnl(inst, nodes, horizon, cv)["local"]
        rows[inst.ticker] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def breakeven_yield_rise(inst: Instrument, horizon: float, curve: Curve | None = None, cost: float = 0.0) -> dict[str, float]:
    """보유기간 수익률이 0 이 되는 평행 금리 상승폭(소수).

    선형: dy* = (carry + roll - cost) / D.
    2차:  0.5 C dy^2 - D dy + (carry + roll - cost) = 0 의 작은 근
          dy* = (D - sqrt(D^2 - 2 C k)) / C.
    판별식이 음수면 컨벡시티 덕에 손실 구간이 없다는 뜻이라 inf 를 돌려준다.
    cost: 보유기간 동안 따로 드는 비용(소수, 예: 환헤지 비용 x h).
    """
    k = carry(inst, horizon) + roll_down(inst, curve, horizon) - cost
    D, C = inst.duration, inst.convexity
    linear = k / D if D > 0 else np.inf
    if C <= 0:
        quad = linear
    else:
        disc = D * D - 2.0 * C * k
        quad = (D - np.sqrt(disc)) / C if disc >= 0 else np.inf
    return {"cushion": k, "linear": linear, "quadratic": quad}


def breakeven_table(
    instruments: list[Instrument], horizon: float, curves: Mapping[str, Curve] | None = None,
    hedge_costs: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """종목별 carry, roll-down, 손익분기 금리 상승폭(bp), 곡선이 이미 반영한 상승폭(bp).

    implied_bp: 보유기간 뒤 대표 만기의 선도금리 - 현재 금리. 금리가 이만큼 오르면 수익이 현금 수준이 된다.
    margin_bp : breakeven_bp - implied_bp. 곡선이 반영한 것보다 이만큼 더 올라야 수익이 0 이 된다.
    hedge_costs: {티커: 연 헤지 비용}. 환헤지 종목은 그만큼을 뺀 뒤 손익분기를 구한다.
    """
    from .curve import implied_rise

    curves = curves or {}
    rows = {}
    for inst in instruments:
        cv = curves.get(inst.market)
        cost = float((hedge_costs or {}).get(inst.ticker, 0.0)) * horizon
        be = breakeven_yield_rise(inst, horizon, cv, cost)
        imp = implied_rise(cv, horizon, inst.tenor) * 1e4 if cv is not None else np.nan
        rows[inst.ticker] = {
            "carry": carry(inst, horizon),
            "roll": roll_down(inst, cv, horizon),
            "hedge_cost": cost,
            "breakeven_bp": be["quadratic"] * 1e4,
            "breakeven_linear_bp": be["linear"] * 1e4,
            "implied_bp": imp,
            "margin_bp": be["quadratic"] * 1e4 - imp,
        }
    return pd.DataFrame.from_dict(rows, orient="index")
