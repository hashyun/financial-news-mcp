"""KOSPI 기준 주식 포트폴리오의 조건부 헤지 신호.

평소에는 헤지하지 않는다. 하락이 여러 근거로 확인될 때만 켠다.

조건 (모두 월말 값, 각 조건에 켜짐/꺼짐 기준이 따로 있다)
    추세    켜짐: P_t < SMA_n(P)_t              꺼짐: P_t > SMA_n(P)_t * (1 + buffer)
    낙폭    켜짐: DD_t <= -dd_on                꺼짐: DD_t > -dd_off,   DD_t = P_t / max(P_{t-w+1..t}) - 1
    성장    켜짐: P(성장 상승)_t < g_on          꺼짐: P(성장 상승)_t > g_off

상태 (기본값: on_votes=3, off_votes=1)
    OFF -> ON : 켜진 조건 수 >= on_votes
    ON -> OFF : 켜진 조건 수 <= off_votes 이고 ON이 된 지 min_on_months 개월 이상

조건마다 켜짐/꺼짐 기준이 다르고(슈미트 트리거), 표결에도 간격이 있고, 최소 유지 기간이 있어서
지수가 이동평균 근처에서 오르내려도 신호가 매달 뒤집히지 않는다.

권고 헤지 비율(ON일 때) = ratio_min + (ratio_max - ratio_min) * (max(votes, 1) - 1) / 2

추세 조건은 Faber (2007)의 10개월 이동평균 규칙을 그대로 가져왔다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import HedgeParams

CONDITIONS: tuple[str, ...] = ("trend", "drawdown", "growth")


def _latch(active: bool, turn_on: bool, turn_off: bool) -> bool:
    """켜짐/꺼짐 기준이 다른 스위치. 값이 없으면(NaN 비교는 모두 False) 상태를 유지한다."""
    if active:
        return not turn_off
    return turn_on


def hedge_signal(benchmark: pd.Series, p_growth_up: pd.Series, params: HedgeParams) -> pd.DataFrame:
    """월별 헤지 상태와 근거.

    Parameters
    ----------
    benchmark : 벤치마크 지수의 월말 종가 (KOSPI).
    p_growth_up : 같은 색인의 P(성장 상승). 값이 없는 달은 성장 조건을 판단하지 않는다.

    Returns
    -------
    열: price, sma, sma_gap, drawdown, p_growth_up, c_trend, c_drawdown, c_growth,
        votes, on, ratio, months_on
    """
    price = benchmark.astype(float)
    sma = price.rolling(params.sma_months, min_periods=params.sma_months).mean()
    peak = price.rolling(params.drawdown_window, min_periods=1).max()
    drawdown = price / peak - 1.0
    p_growth = p_growth_up.reindex(price.index).astype(float)

    p, s, dd, g = (x.to_numpy() for x in (price, sma, drawdown, p_growth))
    n = len(price)
    c = np.zeros((n, 3), dtype=bool)
    votes = np.zeros(n, dtype=int)
    on = np.zeros(n, dtype=bool)
    ratio = np.zeros(n)
    months_on = np.zeros(n, dtype=int)

    trend = dd_latch = growth = False
    state, age = False, 0
    for t in range(n):
        if np.isnan(p[t]):  # 지수 값이 없으면 직전 상태를 유지
            c[t], votes[t], on[t], months_on[t] = (trend, dd_latch, growth), int(trend) + int(dd_latch) + int(growth), state, age
            ratio[t] = ratio[t - 1] if t else 0.0
            continue
        trend = _latch(trend, p[t] < s[t], p[t] > s[t] * (1.0 + params.sma_exit_buffer))
        dd_latch = _latch(dd_latch, dd[t] <= -params.drawdown_on, dd[t] > -params.drawdown_off)
        growth = _latch(growth, g[t] < params.growth_prob_on, g[t] > params.growth_prob_off)
        v = int(trend) + int(dd_latch) + int(growth)
        if not state:
            if v >= params.on_votes:
                state, age = True, 0
        else:
            age += 1
            if v <= params.off_votes and age >= params.min_on_months:
                state, age = False, 0
        c[t], votes[t], on[t], months_on[t] = (trend, dd_latch, growth), v, state, age
        if state:
            step = (max(v, 1) - 1) / (len(CONDITIONS) - 1)
            ratio[t] = params.ratio_min + (params.ratio_max - params.ratio_min) * step

    return pd.DataFrame(
        {
            "price": price,
            "sma": sma,
            "sma_gap": price / sma - 1.0,
            "drawdown": drawdown,
            "p_growth_up": p_growth,
            "c_trend": c[:, 0],
            "c_drawdown": c[:, 1],
            "c_growth": c[:, 2],
            "votes": votes,
            "on": on,
            "ratio": ratio,
            "months_on": months_on,
        },
        index=price.index,
    )


def explain(row: pd.Series, prev_on: bool, params: HedgeParams) -> list[str]:
    """한 달치 헤지 판단을 사람이 읽을 문장으로 푼다."""
    mark = {True: "충족", False: "미충족"}
    lines = [
        f"추세: 지수 {row['price']:,.0f} vs {params.sma_months}개월 이동평균 {row['sma']:,.0f} "
        f"({row['sma_gap']:+.1%}) -> {mark[bool(row['c_trend'])]}",
        f"낙폭: 최근 {params.drawdown_window}개월 고점 대비 {row['drawdown']:+.1%} "
        f"(켜짐 -{params.drawdown_on:.0%}, 꺼짐 -{params.drawdown_off:.0%}) -> {mark[bool(row['c_drawdown'])]}",
        f"성장: P(성장 상승) {row['p_growth_up']:.0%} "
        f"(켜짐 < {params.growth_prob_on:.0%}, 꺼짐 > {params.growth_prob_off:.0%}) -> {mark[bool(row['c_growth'])]}",
    ]
    votes, on = int(row["votes"]), bool(row["on"])
    if on and not prev_on:
        lines.append(f"판정: 충족 {votes}개 >= {params.on_votes}개 -> 이번 달부터 헤지 ON")
    elif on:
        held = f"(ON {int(row['months_on'])}개월째)"
        if votes <= params.off_votes:
            lines.append(f"판정: 충족 {votes}개지만 최소 유지 {params.min_on_months}개월이 안 지나 ON 유지 {held}")
        else:
            lines.append(f"판정: 충족 {votes}개 > 해제 기준 {params.off_votes}개 -> ON 유지 {held}")
    elif prev_on:
        lines.append(f"판정: 충족 {votes}개 <= {params.off_votes}개 -> 이번 달부터 헤지 OFF")
    else:
        lines.append(f"판정: 충족 {votes}개 < {params.on_votes}개 -> 헤지 OFF")
    return lines
