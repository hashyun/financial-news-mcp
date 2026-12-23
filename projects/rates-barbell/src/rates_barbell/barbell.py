"""채권 안에서의 바벨 대 불릿.

바벨: 단기 + 장기 두 종목. 불릿: 중기 한 종목. 듀레이션을 같게 맞추면
바벨은 컨벡시티가 더 크고(곡선이 크게 움직일 때 유리) 보통 금리(carry)는 더 낮다.

출처
- Fabozzi, *Bond Markets, Analysis, and Strategies*, ch. 4 및 포트폴리오 전략 장 (barbell vs bullet).
- Tuckman & Serrat, *Fixed Income Securities*, 3rd ed., ch. 4 (barbell vs bullet, 컨벡시티의 값).

포트폴리오 듀레이션·컨벡시티는 시가 비중 가중평균이다. 포트폴리오 금리는 엄밀히는
DV01 가중평균에 가깝지만 (Tuckman ch. 4) 여기서는 carry 계산에 맞춰 시가 비중 가중평균을 쓴다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import pandas as pd

from .etf import Instrument
from .scenarios import carry, horizon_pnl, roll_down, scenario_pnl

Curve = Callable[[float], float]


def duration_matched_weights(d_short: float, d_long: float, d_target: float) -> tuple[float, float]:
    """w_s D_s + w_l D_l = D_target, w_s + w_l = 1 의 해 (w_short, w_long)."""
    if not d_short < d_long:
        raise ValueError("d_short must be smaller than d_long")
    if not d_short <= d_target <= d_long:
        raise ValueError("목표 듀레이션이 두 종목 듀레이션 사이에 있어야 한다 (공매도 없음)")
    w_long = (d_target - d_short) / (d_long - d_short)
    return 1.0 - w_long, w_long


@dataclass(frozen=True)
class BarbellComparison:
    w_short: float
    w_long: float
    duration: float
    barbell_convexity: float
    bullet_convexity: float
    barbell_yield: float
    bullet_yield: float
    table: pd.DataFrame  # 시나리오별 수익률: barbell, bullet, diff

    @property
    def convexity_pickup(self) -> float:
        return self.barbell_convexity - self.bullet_convexity

    @property
    def yield_giveup(self) -> float:
        """불릿 대비 포기하는 순금리(연, 소수). 음수면 바벨 금리가 더 높다."""
        return self.bullet_yield - self.barbell_yield


def compare_barbell_bullet(
    short: Instrument,
    long: Instrument,
    bullet: Instrument,
    scenarios: Mapping[str, Mapping[float, float]],
    horizon: float,
    curves: Mapping[str, Curve] | None = None,
) -> BarbellComparison:
    """불릿과 듀레이션을 맞춘 바벨을 만들고 시나리오별 보유기간 수익률을 비교한다."""
    curves = curves or {}
    ws, wl = duration_matched_weights(short.duration, long.duration, bullet.duration)

    def cv(i: Instrument) -> Curve | None:
        return curves.get(i.market)

    rows = {}
    base_bar = ws * horizon_pnl(short, 0.0, horizon, cv(short))["total"] + wl * horizon_pnl(long, 0.0, horizon, cv(long))["total"]
    base_bul = horizon_pnl(bullet, 0.0, horizon, cv(bullet))["total"]
    rows["금리 불변"] = {"barbell": base_bar, "bullet": base_bul}
    for name, nodes in scenarios.items():
        bar = ws * scenario_pnl(short, nodes, horizon, cv(short))["total"] + wl * scenario_pnl(long, nodes, horizon, cv(long))["total"]
        rows[name] = {"barbell": bar, "bullet": scenario_pnl(bullet, nodes, horizon, cv(bullet))["total"]}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table["diff"] = table["barbell"] - table["bullet"]
    return BarbellComparison(
        w_short=ws, w_long=wl, duration=bullet.duration,
        barbell_convexity=ws * short.convexity + wl * long.convexity, bullet_convexity=bullet.convexity,
        barbell_yield=ws * short.net_yield + wl * long.net_yield, bullet_yield=bullet.net_yield, table=table,
    )


def carry_roll_giveup(short: Instrument, long: Instrument, bullet: Instrument, horizon: float,
                      curves: Mapping[str, Curve] | None = None) -> float:
    """금리가 안 움직일 때 바벨이 불릿보다 덜 버는 보유기간 수익률 (carry + roll-down 차이)."""
    curves = curves or {}
    ws, wl = duration_matched_weights(short.duration, long.duration, bullet.duration)
    f = lambda i: carry(i, horizon) + roll_down(i, curves.get(i.market), horizon)
    return f(bullet) - (ws * f(short) + wl * f(long))
