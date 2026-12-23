"""집중 포트폴리오의 포지션 크기: 포트폴리오 변동성 목표 또는 최대손실 한도 → 종목별 제안 비중."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from . import TRADING_DAYS
from .risk_budget import constrained_risk_budget, portfolio_vol, risk_budget_weights, risk_contributions


def es_multiplier(confidence: float = 0.975, dist: str = "t", df: float = 5.0) -> float:
    """분산 1, 평균 0 인 분포의 기대손실(ES) 배수: ES = 배수 * sigma.

    정규:      phi(z_a) / (1 - a)
    Student-t: [f_v(t_a) / (1 - a)] * (v + t_a^2) / (v - 1) * sqrt((v - 2) / v)
               (마지막 항은 분산을 1로 맞추는 척도)
    McNeil, Frey & Embrechts (2015), Quantitative Risk Management, rev. ed., 2.3.4절.
    """
    a = confidence
    if not 0.5 < a < 1.0:
        raise ValueError("confidence는 (0.5, 1) 안이어야 합니다")
    if dist == "normal":
        return float(stats.norm.pdf(stats.norm.ppf(a)) / (1.0 - a))
    if dist == "t":
        if df <= 2:
            raise ValueError("df는 2보다 커야 합니다")
        q = stats.t.ppf(a, df)
        return float(stats.t.pdf(q, df) / (1.0 - a) * (df + q * q) / (df - 1.0) * np.sqrt((df - 2.0) / df))
    raise ValueError("dist는 normal 또는 t")


def var_multiplier(confidence: float = 0.99, dist: str = "t", df: float = 5.0) -> float:
    """분산 1 인 분포의 VaR 배수."""
    if dist == "normal":
        return float(stats.norm.ppf(confidence))
    if dist == "t":
        return float(stats.t.ppf(confidence, df) * np.sqrt((df - 2.0) / df))
    raise ValueError("dist는 normal 또는 t")


def loss_budget_to_vol(
    max_loss: float,
    horizon_days: int = 21,
    confidence: float = 0.975,
    dist: str = "t",
    df: float = 5.0,
    measure: str = "es",
) -> float:
    """손실 한도(포트폴리오 대비 비율)를 연율 변동성 한도로 바꾼다.

    한도: 배수 * sigma_ann * sqrt(h / 252) <= max_loss.  평균수익률은 0 으로 둔다 (보수적, 단기에는 영향 작음).
    h일 분포가 일간과 같은 꼴이라는 가정이 들어간다 (제곱근 시간 규칙).
    """
    mult = loss_multiplier(confidence, dist, df, measure)
    return float(max_loss / (mult * np.sqrt(horizon_days / TRADING_DAYS)))


def loss_multiplier(confidence: float = 0.975, dist: str = "t", df: float = 5.0, measure: str = "es") -> float:
    """손실지표 = 배수 * sigma 의 배수 (measure = es | var)."""
    return es_multiplier(confidence, dist, df) if measure == "es" else var_multiplier(confidence, dist, df)


@dataclass
class SizingResult:
    table: pd.DataFrame  # 종목별 현재·제안 비중과 차이
    summary: dict


def size_portfolio(
    current: pd.Series,
    cov: pd.DataFrame,
    target_vol: float,
    budgets: pd.Series | None = None,
    max_leverage: float = 1.0,
    max_weight: float | None = None,
    rebalance_threshold: float = 0.02,
) -> SizingResult:
    """포트폴리오 변동성 목표에 맞춘 제안 비중 두 가지.

    (A) scale : 현재 종목 구성비는 그대로 두고 전체 위험자산 비중만 s = target / sigma_p(현재) 로 조절.
    (B) budget: 위험예산 비중(기본 동일위험기여). 종목별 상한과 위험자산 합 상한을 제약으로 넣고 푼다
                (risk_budget.constrained_risk_budget). 상한에 걸린 종목이 못 채운 위험은 나머지가 예산 비율대로 맡고,
                그래도 목표에 못 미치면 못 미친 채로 둔다. 목표 예산과 실제 위험기여를 둘 다 돌려준다.
    (A) 는 위험자산 합이 max_leverage 를 넘지 않게 하고, max_weight 를 넘는 부분은 잘라 현금으로 돌린다
    (이때는 구성비가 유지되지 않는다. summary["scale_clipped"] 에 해당 종목이 들어간다).
    비교용으로 예전 방식(위험예산 비중을 늘린 뒤 상한에서 자르기)의 결과도 `budget_naive` 열에 남긴다.
    current 는 전체 자산 대비 비중 (합 <= 1, 나머지 현금).
    """
    tick = list(cov.index)
    w_cur = current.reindex(tick).fillna(0.0).to_numpy(dtype=float)
    S = cov.to_numpy(dtype=float)
    sig_cur = portfolio_vol(w_cur, S)
    gross = w_cur.sum()

    def cap(w: np.ndarray) -> np.ndarray:
        return np.minimum(w, max_weight) if max_weight is not None else w

    # (A) 현재 구성 유지
    if sig_cur > 0 and gross > 0:
        s_a = min(target_vol / sig_cur, max_leverage / gross)
    else:
        s_a = 0.0
    w_a = cap(w_cur * s_a)

    # (B) 위험예산
    b = None if budgets is None else budgets.reindex(tick).to_numpy(dtype=float)
    w_rb = risk_budget_weights(S, b)
    sig_rb = portfolio_vol(w_rb, S)
    s_b = min(target_vol / sig_rb, max_leverage)
    w_naive = cap(w_rb * s_b)
    cb = constrained_risk_budget(S, b, target_vol, max_weight, max_leverage)
    w_b = cb.weights

    def action(gap: float) -> str:
        if abs(gap) < rebalance_threshold:
            return "유지"
        return "확대" if gap > 0 else "축소"

    table = pd.DataFrame(
        {
            "current": w_cur,
            "rc_current": risk_contributions(w_cur, S),
            "scale": w_a,
            "gap_scale": w_a - w_cur,
            "budget": w_b,
            "rc_budget": risk_contributions(w_b, S),
            "gap_budget": w_b - w_cur,
            "budget_target": cb.budgets,
            "budget_at_cap": cb.at_cap,
            "budget_naive": w_naive,
            "rc_budget_naive": risk_contributions(w_naive, S),
        },
        index=tick,
    )
    table["action_scale"] = [action(g) for g in table["gap_scale"]]
    table["action_budget"] = [action(g) for g in table["gap_budget"]]
    summary = {
        "target_vol": target_vol,
        "current_vol": sig_cur,
        "current_gross": float(gross),
        "scale_factor": float(s_a),
        "scale_vol": portfolio_vol(w_a, S),
        "scale_gross": float(w_a.sum()),
        "budget_vol": portfolio_vol(w_b, S),
        "budget_gross": float(w_b.sum()),
        "budget_unlevered_vol": sig_rb,
        "budget_reached": cb.reached,
        "budget_gross_binding": cb.gross_binding,
        "budget_max_gap": cb.max_budget_gap,
        "budget_naive_vol": portfolio_vol(w_naive, S),
        "budget_naive_gross": float(w_naive.sum()),
        "budget_naive_max_gap": float(np.max(np.abs(risk_contributions(w_naive, S) - cb.budgets))),
        "scale_clipped": [t for t, a, c in zip(tick, w_cur * s_a, w_a) if a > c + 1e-12],
    }
    return SizingResult(table, summary)
