"""주식 + 채권 바벨: 주식-채권 상관 국면과 손실 한도 안에 드는 채권 비중·듀레이션.

구성: 전체 = 주식 묶음 (1 - w) + 채권 묶음 w. 채권 묶음은 단기 종목 (1 - x) + 장기 종목 x.
결합 시나리오(주식 충격 + 금리 곡선 충격)마다 보유기간 손익을 계산해
가장 나쁜 손익이 -손실한도 이상이 되는 (w, x) 를 찾는다.

v2: 손으로 적은 시나리오의 최악 손익과, 결합 시뮬레이션(simulate.py)의 ES 를 한 가지 기준
(한도 사용률 = 손실 / 한도, 둘 중 큰 값)으로 묶어 배합을 고른다 — MixEvaluator.
리포트에 나오는 손실 숫자는 모두 이 두 가지(시나리오 손익, 시뮬레이션 VaR/ES) 중 하나다.

아래 correlation_sensitivity (이변량 정규 조건부 기댓값) 는 v1 의 것이고 리포트에서는 더 쓰지 않는다:
    E[r_b | r_e = s] = mu_b + rho (sigma_b / sigma_e) (s - mu_e)
(예: Johnson & Wichern, *Applied Multivariate Statistical Analysis*, 조건부 정규분포).
꼬리에서는 정규 가정이 손실을 작게 잡는다는 점에 주의.

주식-채권 상관의 부호가 물가·금리 국면에 따라 바뀐다는 점은
Campbell, Sunderam & Viceira (2017), "Inflation Bets or Deflation Hedges? The Changing Risks of
Nominal Bonds", Critical Finance Review 6(2) 참고.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from .etf import Instrument
from .scenarios import rung_pnl, scenario_pnl, to_krw
from .simulate import SimResult, es_lastaxis, rank_pairing, var_es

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
    equity: float  # 주식 묶음 보유기간 수익률(소수, 음수면 손실, 원화 기준)
    shifts_bp: Mapping[Any, Any]  # 금리 곡선 충격: {만기: bp} 또는 {"KR": {...}, "US": {...}}
    fx: float = 0.0  # 원/달러 환율 변화(소수, 양수 = 원화 약세). 환노출 채권 ETF 에만 쓴다


def joint_scenario_from_config(j: Mapping[str, Any]) -> JointScenario:
    """설정 한 줄을 JointScenario 로. shifts_bp 는 양쪽 곡선 공통, shifts_bp_kr / shifts_bp_us 가 있으면 그 곡선만 덮어쓴다."""
    both = dict(j.get("shifts_bp") or {})
    kr, us = j.get("shifts_bp_kr"), j.get("shifts_bp_us")
    if kr is None and us is None:
        shifts: Mapping[Any, Any] = both
    else:
        shifts = {"KR": dict(kr if kr is not None else both), "US": dict(us if us is not None else both)}
    return JointScenario(str(j["name"]), float(j["equity"]), shifts, float(j.get("fx") or 0.0))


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
    # v2 (MixEvaluator 가 채운다)
    risk: Mapping[str, Mapping[str, float]] = field(default_factory=dict)  # 국면 → {var95, es95, var99, es99}
    usage: float = float("nan")  # 한도 사용률 (1 이하면 한도 안)
    binding: str = ""  # 한도에 가장 가까운 제약
    carry: float = float("nan")  # 채권 묶음의 금리 불변 보유기간 수익률 (원화 기준)

    @property
    def weights(self) -> dict[str, float]:
        return {
            "equity": 1.0 - self.bond_weight,
            "short": self.bond_weight * (1.0 - self.long_share),
            "long": self.bond_weight * self.long_share,
        }


def leg_pnl_matrix(
    short: Instrument, long: Instrument, scenarios: list[JointScenario], horizon: float,
    curves: Mapping[str, Curve] | None = None, hedge_cost: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """시나리오별 (주식, 단기 종목, 장기 종목) 보유기간 수익률 벡터 (원화 기준). hedge_cost 는 연 헤지 비용."""
    curves = curves or {}
    eq = np.array([s.equity for s in scenarios])
    f = lambda i, s: scenario_pnl(i, s.shifts_bp, horizon, curves.get(i.market), s.fx, hedge_cost)["total"]  # noqa: E731
    ps = np.array([f(short, s) for s in scenarios])
    pl = np.array([f(long, s) for s in scenarios])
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


# ---------------------------------------------------------------- v2: 시나리오 + ES 한 가지 기준
def sim_instrument_returns(
    inst: Instrument, sim: SimResult, horizon: float, curve: Curve | None = None, hedge_cost: float = 0.0,
) -> np.ndarray:
    """시뮬레이션 경로별 종목의 보유기간 수익률 (원화 기준).

    경로의 만기별 금리 변화를 사다리 만기로 선형보간해 scenarios.rung_pnl 에 넣는다 —
    손으로 적은 시나리오와 똑같은 손익 식을 쓴다.
    """
    tenors, dy = sim.tenors[inst.market], sim.dy[inst.market]
    m, _, _ = inst.rung_arrays()
    W = np.column_stack([np.interp(m, tenors, np.eye(len(tenors))[j]) for j in range(len(tenors))])  # (구간, 만기)
    local = rung_pnl(inst, dy @ W.T, horizon, curve)
    return np.asarray(to_krw(inst, local, sim.fx, hedge_cost, horizon))


class MixEvaluator:
    """(채권 비중 w, 채권 안 장기 비중 x) 의 손실을 한 가지 기준으로 잰다.

    한도 사용률 u(w, x) = max( 시나리오 최악 손실 / loss_limit,  max_국면 ES_level / es_limit ).
    u <= 1 이면 두 한도를 다 지킨다. 배합 선택, 장기 비중별 최소 채권 비중, 상관 민감도 모두 이 u 로 판단한다.

    scen: (주식, 단기, 장기) 시나리오 손익 벡터와 이름. sims: 국면 → (주식, 단기, 장기) 경로별 손익.
    constraint: 한도를 걸 국면 이름들 (예: ['hedge', 'comove']).
    """

    def __init__(
        self,
        short: Instrument,
        long: Instrument,
        scen: tuple[np.ndarray, np.ndarray, np.ndarray],
        scen_names: list[str],
        sims: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
        loss_limit: float,
        es_limit: float | None = None,
        es_level: float = 0.95,
        constraint: list[str] | None = None,
        max_bond_weight: float = 1.0,
        step_w: float = 0.01,
        step_x: float = 0.05,
        base: tuple[float, float] | None = None,
    ) -> None:
        if loss_limit <= 0:
            raise ValueError("loss_limit 는 양수(예: 0.15)")
        self.short, self.long = short, long
        self.eq, self.ps, self.pl = (np.asarray(a, dtype=float) for a in scen)
        self.scen_names = list(scen_names)
        self.sims = {k: tuple(np.asarray(a, dtype=float) for a in v) for k, v in sims.items()}
        self.loss_limit = float(loss_limit)
        self.es_limit = float(es_limit if es_limit is not None else loss_limit)
        self.es_level = float(es_level)
        self.constraint = [c for c in (constraint if constraint is not None else list(self.sims)) if c in self.sims]
        self.ws = np.round(np.arange(0.0, max_bond_weight + 1e-9, step_w), 10)
        self.xs = np.round(np.arange(0.0, 1.0 + 1e-9, step_x), 10)
        self.base = base  # (단기, 장기) 금리 불변 보유기간 수익률
        self._usage: np.ndarray | None = None

    # -- 한 점
    def pnl(self, w: float, x: float, legs: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
        return portfolio_pnl(w, x, *legs)

    def scenario_worst(self, w: float, x: float) -> tuple[float, str]:
        if len(self.eq) == 0:
            return float("nan"), ""
        tot = portfolio_pnl(w, x, self.eq, self.ps, self.pl)
        k = int(tot.argmin())
        return float(tot[k]), self.scen_names[k]

    def risk(self, w: float, x: float) -> dict[str, dict[str, float]]:
        out = {}
        for name, legs in self.sims.items():
            p = self.pnl(w, x, legs)
            v95, e95 = var_es(p, 0.95)
            v99, e99 = var_es(p, 0.99)
            _, e = var_es(p, self.es_level)
            out[name] = {"var95": v95, "es95": e95, "var99": v99, "es99": e99, "es": e, "mean": float(p.mean())}
        return out

    def usage(self, w: float, x: float) -> tuple[float, str]:
        """(한도 사용률, 가장 빡빡한 제약 이름)."""
        cands: list[tuple[float, str]] = []
        worst, name = self.scenario_worst(w, x)
        if name:
            cands.append((-worst / self.loss_limit, f"시나리오: {name}"))
        for r in self.constraint:
            _, e = var_es(self.pnl(w, x, self.sims[r]), self.es_level)
            cands.append((e / self.es_limit, f"ES{self.es_level * 100:.0f} ({r})"))
        if not cands:
            raise ValueError("시나리오도 시뮬레이션도 없다")
        return max(cands, key=lambda c: c[0])

    # -- 격자
    def usage_grid(self) -> np.ndarray:
        """u[i, j]: 채권 비중 ws[i], 장기 비중 xs[j] 의 한도 사용률."""
        if self._usage is not None:
            return self._usage
        W = self.ws[:, None]
        u = np.full((len(self.ws), len(self.xs)), -np.inf)
        for j, x in enumerate(self.xs):
            if len(self.eq):
                sleeve = (1.0 - x) * self.ps + x * self.pl
                u[:, j] = np.maximum(u[:, j], -((1.0 - W) * self.eq + W * sleeve).min(axis=1) / self.loss_limit)
            for r in self.constraint:
                E, S, L = self.sims[r]
                _, es = es_lastaxis((1.0 - W) * E + W * ((1.0 - x) * S + x * L), self.es_level)
                u[:, j] = np.maximum(u[:, j], es / self.es_limit)
        self._usage = u
        return u

    def describe(self, w: float, x: float, feasible: bool) -> BarbellMix:
        tot = portfolio_pnl(w, x, self.eq, self.ps, self.pl)
        table = pd.DataFrame({"equity": self.eq, "bond_sleeve": (1.0 - x) * self.ps + x * self.pl, "total": tot},
                             index=self.scen_names)
        worst, name = self.scenario_worst(w, x)
        u, binding = self.usage(w, x)
        carry = float("nan") if self.base is None else (1.0 - x) * self.base[0] + x * self.base[1]
        return BarbellMix(
            bond_weight=float(w), long_share=float(x),
            duration=(1.0 - x) * self.short.duration + x * self.long.duration,
            convexity=(1.0 - x) * self.short.convexity + x * self.long.convexity,
            worst_loss=worst, worst_scenario=name, feasible=feasible, scenario_table=table,
            risk=self.risk(w, x), usage=float(u), binding=binding, carry=carry,
        )

    def solve(self) -> BarbellMix:
        """한도를 지키는 가장 작은 채권 비중, 그 비중에서 한도 사용률이 가장 낮은 장단기 배합.

        어떤 (w, x) 도 한도를 못 지키면 사용률이 가장 낮은 조합을 feasible=False 로 돌려준다.
        """
        u = self.usage_grid()
        best_j = u.argmin(axis=1)
        best = u[np.arange(len(self.ws)), best_j]
        ok = np.flatnonzero(best <= 1.0 + 1e-12)
        feasible = len(ok) > 0
        i = int(ok[0]) if feasible else int(best.argmin())
        return self.describe(float(self.ws[i]), float(self.xs[int(best_j[i])]), feasible)

    def min_weight_for(self, x: float) -> float:
        """장기 비중 x 에서 한도를 지키는 최소 채권 비중. 없으면 NaN."""
        j = int(np.argmin(np.abs(self.xs - x)))
        if abs(self.xs[j] - x) > 1e-9:
            raise ValueError("x 가 격자에 없다")
        ok = np.flatnonzero(self.usage_grid()[:, j] <= 1.0 + 1e-12)
        return float(self.ws[ok[0]]) if len(ok) else float("nan")

    def frontier(self, long_shares: list[float], fixed_weight: float, tradeoff: Mapping[str, tuple[float, float]] | None = None,
                 tail: float = 0.05) -> pd.DataFrame:
        """장기 비중별 '금리(carry) 대 꼬리 손실' 표.

        열
          duration        채권 묶음 듀레이션
          carry           채권 묶음의 금리 불변 보유기간 수익률 (carry + roll-down, 원화 기준)
          <tradeoff 이름>  기준 충격에서 채권 묶음 수익률 (tradeoff: 이름 → (단기, 장기) 수익률)
          hedge_<국면>     주식이 가장 나쁜 tail 비율일 때 채권 묶음의 평균 수익률 (시뮬레이션)
          min_bond_weight 한도를 지키는 최소 채권 비중 (없으면 NaN)
          es_<국면>        fixed_weight 에서 전체 포트폴리오 ES
          scenario_worst  fixed_weight 에서 시나리오 최악 손익
          usage, binding  fixed_weight 에서 한도 사용률과 가장 빡빡한 제약
          port_carry      fixed_weight x carry: 전체 기준 채권 금리 기여
        """
        rows = {}
        for x in long_shares:
            row: dict[str, Any] = {"duration": (1.0 - x) * self.short.duration + x * self.long.duration}
            c = float("nan") if self.base is None else (1.0 - x) * self.base[0] + x * self.base[1]
            row["carry"] = c
            for name, (a, b) in (tradeoff or {}).items():
                row[name] = (1.0 - x) * a + x * b
            for r, (E, S, L) in self.sims.items():
                k = max(1, int(np.ceil(tail * len(E))))
                worst = np.argsort(E)[:k]
                row[f"hedge_{r}"] = float(((1.0 - x) * S[worst] + x * L[worst]).mean())
            row["min_bond_weight"] = self.min_weight_for(x)
            for r, v in self.risk(fixed_weight, x).items():
                row[f"es_{r}"] = v["es"]
                row[f"es99_{r}"] = v["es99"]
            row["scenario_worst"] = self.scenario_worst(fixed_weight, x)[0]
            row["usage"], row["binding"] = self.usage(fixed_weight, x)
            row["port_carry"] = fixed_weight * c
            rows[x] = row
        out = pd.DataFrame.from_dict(rows, orient="index")
        out.index.name = "long_share"
        return out


def correlation_sweep(
    ev: MixEvaluator, base_regime: str, rhos: list[float], w: float, x: float, seed: int = 11,
) -> pd.DataFrame:
    """주식-장기채 수익률의 순위 상관을 rho 로 바꿔 가며 같은 기준(ES, 한도 사용률)으로 다시 잰다.

    base_regime 분포에서 주식 경로와 채권 경로(단기·장기 한 묶음)의 주변분포는 그대로 두고 짝만 다시 짓는다
    (simulate.rank_pairing). 정규 가정이 아니라 시뮬레이션 표본 그대로라 꼬리 모양이 유지된다.
    열: es (제안 배합의 ES), within_limit, min_bond_weight (그 상관에서 필요한 최소 채권 비중, 장단기 배합은 자유),
        long_share (그때 장기 비중), realized (실제로 만들어진 순위 상관).
    """
    E, S, L = ev.sims[base_regime]
    rows = {}
    for rho in rhos:
        rng = np.random.default_rng([seed, int(round((rho + 2.0) * 1000))])
        ia, ib = rank_pairing(E, L, rho, rng)
        legs = (E[ia], S[ib], L[ib])
        sub = MixEvaluator(ev.short, ev.long, (ev.eq, ev.ps, ev.pl), ev.scen_names, {"rho": legs}, ev.loss_limit,
                           ev.es_limit, ev.es_level, ["rho"], float(ev.ws[-1]), float(ev.ws[1] - ev.ws[0]) if len(ev.ws) > 1 else 0.01,
                           float(ev.xs[1] - ev.xs[0]) if len(ev.xs) > 1 else 0.05, ev.base)
        _, es = var_es(portfolio_pnl(w, x, *legs), ev.es_level)
        best = sub.solve()
        ra, rb = np.argsort(np.argsort(legs[0])), np.argsort(np.argsort(legs[2]))
        rows[rho] = {
            "es": es, "within_limit": bool(es <= ev.es_limit + 1e-12),
            "min_bond_weight": best.bond_weight if best.feasible else np.nan,
            "long_share": best.long_share if best.feasible else np.nan,
            "realized": float(np.corrcoef(ra, rb)[0, 1]),
        }
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "rho"
    return out
