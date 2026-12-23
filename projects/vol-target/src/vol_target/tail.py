"""꼬리 두께 추정과 h일 손실 배수.

- Student-t 자유도 최우도 추정 (분산 1 로 맞춘 t)
- Hill 꼬리지수 (교차 확인용)
- 필터드 히스토리컬 시뮬레이션(FHS)으로 구한 h일 손실 배수: GARCH 동학과 표준화 잔차의 경험분포를 쓴다
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

from .models import GARCH


def _t_negll(nu: float, z: np.ndarray) -> float:
    c = gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0) - 0.5 * np.log(np.pi * (nu - 2.0))
    return -float(np.sum(c - 0.5 * (nu + 1.0) * np.log1p(z**2 / (nu - 2.0))))


def fit_t_dof(z: np.ndarray, bounds: tuple[float, float] = (2.05, 200.0)) -> tuple[float, float]:
    """평균 0, 분산 1 로 표준화한 자료에 분산 1 인 Student-t(nu) 를 최우도로 맞춘다. (nu, 표준오차).

    표준오차는 로그우도 2차 도함수(수치미분)의 역수에서 구한다. nu 가 경계에 붙으면 nan.
    자료가 정규에 가까우면 nu 는 상한 쪽으로 가고 표준오차는 의미가 없다.
    """
    z = np.asarray(z, dtype=float)
    z = z[np.isfinite(z)]
    z = (z - z.mean()) / z.std()
    res = minimize_scalar(_t_negll, bounds=bounds, args=(z,), method="bounded", options={"xatol": 1e-6})
    nu = float(res.x)
    step = 1e-3 * nu
    if nu - step <= bounds[0] or nu + step >= bounds[1]:
        return nu, np.nan
    d2 = (_t_negll(nu + step, z) - 2.0 * _t_negll(nu, z) + _t_negll(nu - step, z)) / step**2
    return nu, float(1.0 / np.sqrt(d2)) if d2 > 0 else np.nan


def hill_tail_index(x: np.ndarray, frac: float = 0.05, side: str = "left") -> tuple[float, float, int]:
    """Hill (1975, Ann. Statist. 3(5)) 꼬리지수 추정. (alpha, 표준오차 alpha/sqrt(k), k).

    side="left" 는 손실 쪽(음수) 꼬리. 가장 큰 k = frac * n 개 관측을 쓴다:
        1/alpha = mean_{i<=k} [log X_(i) - log X_(k+1)].
    Student-t(nu) 의 꼬리지수는 nu 다. k 선택에 민감하고 유한표본 치우침이 있어서 교차 확인용으로만 쓴다.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    y = np.sort(-x if side == "left" else x)[::-1]
    k = int(max(10, round(frac * len(y))))
    if len(y) <= k + 1 or y[k] <= 0:
        return np.nan, np.nan, k
    alpha = 1.0 / float(np.mean(np.log(y[:k] / y[k])))
    return alpha, alpha / np.sqrt(k), k


def choose_dof(nu_hat: float, floor: float = 3.0, cap: float = 30.0) -> float:
    """손실 한도에 쓸 자유도: 추정값을 [floor, cap] 안으로 막는다.

    바닥을 두는 이유: 분산 1 로 맞춘 t 의 ES 배수는 nu 가 2 에 가까워지면 오히려 작아진다 (척도 sqrt((nu-2)/nu) 가
    0 으로 간다). 그 구간에서는 "변동성 x 배수" 라는 틀 자체가 표본분산의 불안정 때문에 맞지 않는다.
    상한은 정규에 가까울 때 nu 추정이 발산하는 것을 막는다 (nu = 30 이면 정규와 배수 차이가 1% 남짓).
    """
    if not np.isfinite(nu_hat):
        return float(floor)
    return float(min(max(nu_hat, floor), cap))


def fhs_loss_multiplier(model: GARCH, h: int = 21, confidence: float = 0.975, measure: str = "es",
                        n_sims: int = 20_000, seed: int = 0) -> dict:
    """필터드 히스토리컬 시뮬레이션으로 h일 손실 분포를 만들고 (손실지표 / h일 표준편차) 배수를 돌려준다.

    Barone-Adesi, Giannopoulos & Vosper (1999, J. Futures Markets 19(5)): 추정한 GARCH 로 수익률을 표준화하고,
    그 표준화 잔차를 복원추출해 분산 재귀를 앞으로 h일 굴린다. 일간 분포를 sqrt(h) 로 늘리는 대신
    (1) 변동성이 h일 사이에 움직이는 것과 (2) 잔차의 실제 꼴(비대칭 포함)을 반영한다.
    평균수익률은 0 으로 둔다 (잔차의 평균을 뺀다). 추출은 i.i.d. 다: 잔차에 남은 의존성은 반영되지 않는다.
    돌려주는 dict: multiplier, sim_vol_ann(모의 h일 변동성 연율), forecast_vol_ann(닫힌 꼴 예측), n_sims.
    """
    if model.params is None or model._s2 is None:
        raise RuntimeError("fit을 먼저 호출하세요")
    p = model.params
    s2_hist = model.conditional_variance()
    resid = model._resid  # 평균을 뺀 수익률
    z = (resid / np.sqrt(s2_hist.to_numpy()))
    z = z[np.isfinite(z)]
    z = (z - z.mean()) / z.std()
    rng = np.random.default_rng(seed)
    draws = z[rng.integers(0, len(z), size=(n_sims, h))]
    s2 = np.full(n_sims, float(model._s2.iloc[-1]))
    total = np.zeros(n_sims)
    for k in range(h):
        e = np.sqrt(s2) * draws[:, k]
        total += e
        s2 = p.omega + (p.alpha + p.gamma * (e < 0)) * e**2 + p.beta * s2
    loss = -total
    sd = float(total.std())
    q = float(np.quantile(loss, confidence))
    val = q if measure == "var" else float(loss[loss >= q].mean())
    return {
        "multiplier": val / sd,
        "sim_vol_ann": sd * np.sqrt(252.0 / h),
        "forecast_vol_ann": model.forecast(h),
        "n_sims": n_sims,
    }
