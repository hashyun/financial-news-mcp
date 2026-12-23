"""주식 + 채권 바벨: 주식-채권 상관 국면과 손실 한도 안에 드는 채권 비중·듀레이션.

구성: 전체 = 주식 묶음 (1 - w) + 채권 묶음 w. 채권 묶음은 단기 종목 (1 - x) + 장기 종목 x.
결합 시나리오(주식 충격 + 금리 곡선 충격)마다 보유기간 손익을 계산해
가장 나쁜 손익이 -손실한도 이상이 되는 (w, x) 를 찾는다.

상관 민감도는 이변량 정규 가정의 조건부 기댓값을 쓴다:
    E[r_b | r_e = s] = mu_b + rho (sigma_b / sigma_e) (s - mu_e)
(예: Johnson & Wichern, *Applied Multivariate Statistical Analysis*, 조건부 정규분포).
꼬리에서는 정규 가정이 손실을 작게 잡는다는 점에 주의.

주식-채권 상관의 부호가 물가·금리 국면에 따라 바뀐다는 점은
Campbell, Sunderam & Viceira (2017), "Inflation Bets or Deflation Hedges? The Changing Risks of
Nominal Bonds", Critical Finance Review 6(2) 참고.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np
import pandas as pd

from .etf import Instrument
from .scenarios import scenario_pnl

Curve = Callable[[float], float]


# ---------------------------------------------------------------- 상관 국면
def rolling_correlation(a: pd.Series, b: pd.Series, window: int = 63) -> pd.Series:
    """두 수익률의 이동 상관계수."""
    df = pd.concat([a.rename("a"), b.rename("b")], axis=1, sort=True).dropna()
    return df["a"].rolling(window).corr(df["b"]).dropna()


def correlation_regime(roll: pd.Series, threshold: float = 0.1) -> dict[str, float | str]:
    """현재 이동 상관과 국면. 양(+)이면 주식이 빠질 때 채권도 같이 빠지는 경향이라 헤지가 약하다."""
    if roll.empty:
        return {"current": np.nan, "regime": "자료 부족", "percentile": np.nan, "mean": np.nan}
    cur = float(roll.iloc[-1])
    regime = "양(+): 채권 헤지 약함" if cur > threshold else "음(-): 채권이 헤지 역할" if cur < -threshold else "중립"
    return {
        "current": cur,
        "regime": regime,
        "percentile": float((roll <= cur).mean()),
        "mean": float(roll.mean()),
    }


# ---------------------------------------------------------------- 손실 한도 배분
@dataclass(frozen=True)
class JointScenario:
    name: str
    equity: float  # 주식 묶음 보유기간 수익률(소수, 음수면 손실)
    shifts_bp: Mapping[float, float]  # 금리 곡선 충격


@dataclass(frozen=True)
class BarbellMix:
    bond_weight: float  # w: 전체 중 채권 비중
    long_share: float  # x: 채권 묶음 안에서 장기 종목 비중
    duration: float  # 채권 묶음 듀레이션
    convexity: float
    worst_loss: float  # 가장 나쁜 시나리오 손익(소수, 음수면 손실)
    worst_scenario: str
    feasible: bool  # 손실 한도를 지켰는지
    scenario_table: pd.DataFrame  # 시나리오별 주식, 채권 묶음, 전체 손익

    @property
    def weights(self) -> dict[str, float]:
        return {
            "equity": 1.0 - self.bond_weight,
            "short": self.bond_weight * (1.0 - self.long_share),
            "long": self.bond_weight * self.long_share,
        }


def leg_pnl_matrix(
    short: Instrument, long: Instrument, scenarios: list[JointScenario], horizon: float,
    curves: Mapping[str, Curve] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """시나리오별 (주식, 단기 종목, 장기 종목) 보유기간 수익률 벡터."""
    curves = curves or {}
    eq = np.array([s.equity for s in scenarios])
    ps = np.array([scenario_pnl(short, s.shifts_bp, horizon, curves.get(short.market))["total"] for s in scenarios])
    pl = np.array([scenario_pnl(long, s.shifts_bp, horizon, curves.get(long.market))["total"] for s in scenarios])
    return eq, ps, pl


def portfolio_pnl(w: float, x: float, eq: np.ndarray, ps: np.ndarray, pl: np.ndarray) -> np.ndarray:
    """시나리오별 전체 손익 = (1 - w) 주식 + w ((1 - x) 단기 + x 장기)."""
    return (1.0 - w) * eq + w * ((1.0 - x) * ps + x * pl)


def solve_barbell_mix(
    short: Instrument,
    long: Instrument,
    scenarios: list[JointScenario],
    loss_limit: float,
    horizon: float,
    curves: Mapping[str, Curve] | None = None,
    max_bond_weight: float = 1.0,
    step: float = 0.01,
) -> BarbellMix:
    """손실 한도를 지키는 가장 작은 채권 비중과, 그 비중에서 최악 손익이 가장 좋은 장단기 배합.

    격자 탐색: w 는 0 ~ max_bond_weight, x 는 0 ~ 1 (간격 step).
    주식을 최대한 남기는 것이 목적이라 w 가 작은 해를 먼저 고른다.
    어떤 (w, x) 도 한도를 못 지키면 최악 손익이 가장 좋은 조합을 돌려주고 feasible=False 로 표시한다.
    """
    if not scenarios:
        raise ValueError("결합 시나리오가 하나 이상 필요하다")
    if loss_limit <= 0:
        raise ValueError("loss_limit 는 양수(예: 0.15)")
    eq, ps, pl = leg_pnl_matrix(short, long, scenarios, horizon, curves)
    ws = np.round(np.arange(0.0, max_bond_weight + 1e-9, step), 10)
    xs = np.round(np.arange(0.0, 1.0 + 1e-9, step), 10)
    W, X = np.meshgrid(ws, xs, indexing="ij")
    # pnl[i, j, k]: 비중 w_i, 장기 비중 x_j, 시나리오 k
    pnl = (1.0 - W)[..., None] * eq + W[..., None] * ((1.0 - X)[..., None] * ps + X[..., None] * pl)
    worst = pnl.min(axis=2)
    best_j = worst.argmax(axis=1)  # 각 w 에서 최악 손익이 가장 좋은 x
    best_worst = worst[np.arange(len(ws)), best_j]
    ok = np.where(best_worst >= -loss_limit - 1e-12)[0]
    feasible = len(ok) > 0
    i = int(ok[0]) if feasible else int(best_worst.argmax())
    j = int(best_j[i])
    w, x = float(ws[i]), float(xs[j])
    total = portfolio_pnl(w, x, eq, ps, pl)
    table = pd.DataFrame(
        {"equity": eq, "bond_sleeve": (1.0 - x) * ps + x * pl, "total": total},
        index=[s.name for s in scenarios],
    )
    k = int(total.argmin())
    return BarbellMix(
        bond_weight=w, long_share=x,
        duration=(1.0 - x) * short.duration + x * long.duration,
        convexity=(1.0 - x) * short.convexity + x * long.convexity,
        worst_loss=float(total[k]), worst_scenario=scenarios[k].name, feasible=feasible, scenario_table=table,
    )


def mix_alternatives(
    short: Instrument, long: Instrument, scenarios: list[JointScenario], horizon: float, bond_weight: float,
    long_shares: Mapping[str, float], curves: Mapping[str, Curve] | None = None,
) -> pd.DataFrame:
    """같은 채권 비중에서 장단기 배합만 바꿨을 때의 시나리오별 전체 손익 (비교용)."""
    eq, ps, pl = leg_pnl_matrix(short, long, scenarios, horizon, curves)
    cols = {label: portfolio_pnl(bond_weight, x, eq, ps, pl) for label, x in long_shares.items()}
    df = pd.DataFrame(cols, index=[s.name for s in scenarios])
    df.loc["최악"] = df.min(axis=0)
    return df


def min_weight_frontier(
    short: Instrument, long: Instrument, scenarios: list[JointScenario], loss_limit: float, horizon: float,
    long_shares: list[float], curves: Mapping[str, Curve] | None = None, max_bond_weight: float = 1.0,
    step: float = 0.01,
) -> pd.DataFrame:
    """장기 비중 x 별로 손실 한도를 지키는 최소 채권 비중. 못 지키면 min_bond_weight 는 NaN.

    worst 는 그 최소 비중(못 지키면 max_bond_weight)에서의 최악 손익.
    """
    eq, ps, pl = leg_pnl_matrix(short, long, scenarios, horizon, curves)
    ws = np.round(np.arange(0.0, max_bond_weight + 1e-9, step), 10)
    rows = {}
    for x in long_shares:
        worst = np.array([portfolio_pnl(w, x, eq, ps, pl).min() for w in ws])
        ok = np.where(worst >= -loss_limit - 1e-12)[0]
        i = int(ok[0]) if len(ok) else len(ws) - 1
        tot = portfolio_pnl(float(ws[i]), x, eq, ps, pl)
        rows[x] = {
            "duration": (1.0 - x) * short.duration + x * long.duration,
            "min_bond_weight": float(ws[i]) if len(ok) else np.nan,
            "worst": float(tot.min()),
            "worst_scenario": scenarios[int(tot.argmin())].name,
        }
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "long_share"
    return out


# ---------------------------------------------------------------- 상관 민감도
def correlation_sensitivity(
    equity_shock: float,
    bond_weight: float,
    sigma_equity: float,
    sigma_bond: float,
    bond_carry: float,
    loss_limit: float,
    horizon: float,
    rhos: list[float],
) -> pd.DataFrame:
    """주식-채권 상관 rho 별로, 주식이 equity_shock 만큼 빠졌을 때의 조건부 손익.

    채권 묶음 조건부 기대수익 = bond_carry + rho (sigma_b / sigma_e) equity_shock   (mu_e = 0 가정)
    전체 손익 = (1 - w) equity_shock + w x 위 값.
    required_weight: 이 조건부 손익이 -loss_limit 이 되는 채권 비중 (0~1 밖이면 NaN = 불가능).
    var99: 정규 가정 99% 보유기간 VaR (양수 = 손실), 평균은 w x bond_carry.
    sigma 는 연율, bond_carry 는 보유기간 값.
    """
    rows = {}
    k = sigma_bond / sigma_equity if sigma_equity > 0 else 0.0
    w = bond_weight
    for rho in rhos:
        b = bond_carry + rho * k * equity_shock
        total = (1.0 - w) * equity_shock + w * b
        denom = b - equity_shock
        req = (-loss_limit - equity_shock) / denom if denom > 0 else np.nan
        req = 0.0 if req < 0 else req
        var_p = (1 - w) ** 2 * sigma_equity**2 + w**2 * sigma_bond**2 + 2 * rho * w * (1 - w) * sigma_equity * sigma_bond
        var99 = 2.3263 * np.sqrt(max(var_p, 0.0) * horizon) - w * bond_carry
        rows[rho] = {
            "bond_cond_return": b,
            "total": total,
            "within_limit": bool(total >= -loss_limit),
            "required_weight": req if (req == req and req <= 1.0) else np.nan,
            "var99": var99,
        }
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "rho"
    return out
