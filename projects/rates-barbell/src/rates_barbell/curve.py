"""수익률 곡선: Nelson-Siegel 적합, 시나리오 충격, key-rate 충격.

출처
- Nelson, C. R. & Siegel, A. F. (1987), "Parsimonious Modeling of Yield Curves", J. of Business 60(4).
- Diebold, F. X. & Li, C. (2006), "Forecasting the term structure of government bond yields",
  J. of Econometrics 130 — lambda 를 고정하고 beta 를 OLS 로 구하는 방식.
- Ho, T. S. Y. (1992), "Key Rate Durations: Measures of Interest Rate Risks", J. of Fixed Income 2(2).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from scipy.optimize import minimize_scalar

DEFAULT_LAMBDA = 1.8  # 년. 곡률 요인이 3~4년 근처에서 최대가 되는 값.


def ns_loadings(tau: np.ndarray | float, lam: float) -> np.ndarray:
    """Nelson-Siegel 요인 적재값 [1, (1-e^-x)/x, (1-e^-x)/x - e^-x], x = tau/lam."""
    tau = np.atleast_1d(np.asarray(tau, dtype=float))
    x = np.maximum(tau, 1e-8) / lam
    slope = (1.0 - np.exp(-x)) / x
    return np.column_stack([np.ones_like(x), slope, slope - np.exp(-x)])


@dataclass(frozen=True)
class NelsonSiegel:
    """y(tau) = b0 + b1 (1-e^-x)/x + b2 ((1-e^-x)/x - e^-x), x = tau/lam. (Nelson & Siegel 1987)

    b0: 장기 수준, b1: 기울기(단기-장기), b2: 곡률, lam: 감쇠 시간(년).
    """

    beta0: float
    beta1: float
    beta2: float
    lam: float = DEFAULT_LAMBDA

    def __call__(self, tau: np.ndarray | float) -> np.ndarray | float:
        y = ns_loadings(tau, self.lam) @ np.array([self.beta0, self.beta1, self.beta2])
        return float(y[0]) if np.isscalar(tau) else y


def _sse_for_lambda(lam: float, tau: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    X = ns_loadings(tau, lam)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(np.sum((X @ beta - y) ** 2)), beta


def fit_nelson_siegel(tenors: np.ndarray, yields: np.ndarray, lam: float | None = None) -> NelsonSiegel:
    """관측 금리에 Nelson-Siegel 곡선을 맞춘다.

    lam 을 주면 beta 만 OLS 로 구한다 (Diebold-Li). 주지 않으면 lam 을 격자 탐색한 뒤
    1차원 최적화로 다듬는다. 관측 만기가 4개 미만이면 lam 은 기본값으로 고정한다.
    """
    tau = np.asarray(tenors, dtype=float)
    y = np.asarray(yields, dtype=float)
    ok = np.isfinite(tau) & np.isfinite(y)
    tau, y = tau[ok], y[ok]
    if len(tau) < 2:
        raise ValueError("need at least two tenors")
    if lam is None and len(tau) < 4:
        lam = DEFAULT_LAMBDA
    if lam is None:
        grid = np.geomspace(0.25, 15.0, 60)
        sse = [_sse_for_lambda(l, tau, y)[0] for l in grid]
        i = int(np.argmin(sse))
        lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
        res = minimize_scalar(lambda l: _sse_for_lambda(l, tau, y)[0], bounds=(lo, hi), method="bounded",
                              options={"xatol": 1e-10})
        lam = float(res.x) if res.fun <= sse[i] else float(grid[i])
    _, beta = _sse_for_lambda(lam, tau, y)
    return NelsonSiegel(float(beta[0]), float(beta[1]), float(beta[2]), float(lam))


def scenario_shift(nodes_bp: Mapping[float, float], tau: np.ndarray | float) -> np.ndarray | float:
    """만기별 충격(bp)을 소수 금리 변화로 바꾼다. 노드 사이는 선형보간, 바깥은 끝값 유지."""
    items = sorted((float(k), float(v)) for k, v in nodes_bp.items())
    ks, vs = [k for k, _ in items], [v for _, v in items]
    out = np.interp(np.atleast_1d(np.asarray(tau, dtype=float)), ks, vs) * 1e-4
    return float(out[0]) if np.isscalar(tau) else out


def key_rate_shock(tau: np.ndarray | float, key: float, keys: list[float], bp: float = 1.0) -> np.ndarray | float:
    """한 key 만기만 bp 만큼 올리는 삼각형 충격 (Ho 1992).

    key 에서 bp, 이웃 key 에서 0 으로 선형 감소. 첫 key 왼쪽과 마지막 key 오른쪽은 평평하게 둔다.
    모든 key 충격을 더하면 평행 이동이 된다.
    """
    keys = sorted(float(k) for k in keys)
    if float(key) not in keys:
        raise ValueError("key must be one of keys")
    vals = [bp if k == float(key) else 0.0 for k in keys]
    out = np.interp(np.atleast_1d(np.asarray(tau, dtype=float)), keys, vals) * 1e-4
    return float(out[0]) if np.isscalar(tau) else out


def key_rate_durations(tenor: float, duration: float, keys: list[float]) -> dict[float, float]:
    """단일 만기에 몰린 듀레이션을 이웃 key 만기에 선형 배분한 key-rate duration. 합은 duration."""
    keys = sorted(float(k) for k in keys)
    return {k: duration * key_rate_shock(tenor, k, keys, bp=1e4) for k in keys}


# 표준 시나리오 (bp). 2년·10년·30년 노드.
# steepener/flattener 는 장단기 금리차 방향, bull/bear 는 금리 수준 방향.
STANDARD_SCENARIOS: dict[str, dict[float, float]] = {
    "평행 +100bp": {2: 100, 10: 100, 30: 100},
    "평행 +50bp": {2: 50, 10: 50, 30: 50},
    "평행 -50bp": {2: -50, 10: -50, 30: -50},
    "평행 -100bp": {2: -100, 10: -100, 30: -100},
    "베어 스티프닝": {2: 25, 10: 75, 30: 100},
    "베어 플래트닝": {2: 100, 10: 50, 30: 25},
    "불 스티프닝": {2: -100, 10: -50, 30: -25},
    "불 플래트닝": {2: -25, 10: -75, 30: -100},
}


# ---------------------------------------------------------------- 선도금리
def key_rate_weights(maturities, keys: list[float]) -> np.ndarray:
    """만기별로 각 key 만기에 배분되는 몫 (행: 만기, 열: key). 각 행의 합은 1 (Ho 1992 삼각형)."""
    ks = sorted(float(k) for k in keys)
    m = np.atleast_1d(np.asarray(maturities, dtype=float))
    return np.column_stack([np.interp(m, ks, [1.0 if k == kk else 0.0 for k in ks]) for kk in ks])


def ladder_key_rate_durations(maturities, weights, durations, keys: list[float]) -> dict[float, float]:
    """사다리 ETF 의 key-rate duration: KRD_k = sum_i w_i D_i tri_k(m_i). 합은 포트폴리오 듀레이션."""
    ks = sorted(float(k) for k in keys)
    wd = np.asarray(weights, dtype=float) * np.asarray(durations, dtype=float)
    return dict(zip(ks, (wd @ key_rate_weights(maturities, ks)).tolist()))


def forward_zero_rate(z_start: float, start: float, z_end: float, end: float) -> float:
    """무이표 금리(연복리)에서 선도금리: (1+f)^(e-s) = (1+z_e)^e / (1+z_s)^s. (Tuckman ch. 2)"""
    if not end > start >= 0:
        raise ValueError("0 <= start < end 이어야 한다")
    return float(((1.0 + z_end) ** end / (1.0 + z_start) ** start) ** (1.0 / (end - start)) - 1.0)


def par_discount_factors(curve, max_maturity: float, freq: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """액면가(par) 금리 곡선에서 할인계수를 차례로 푼다 (bootstrapping, Tuckman ch. 2).

    만기 t_n = n/freq 의 par 금리 c_n 에 대해 1 = (c_n/m) sum_{i<=n} d_i + d_n 이므로
        d_n = (1 - (c_n/m) sum_{i<n} d_i) / (1 + c_n/m).
    국고채 지표금리와 미국 CMT 를 par 금리로 본다는 가정이 들어 있다.
    """
    n = int(np.ceil(max_maturity * freq - 1e-9))
    t = np.arange(1, n + 1) / freq
    d = np.empty(n)
    acc = 0.0
    for i in range(n):
        c = float(curve(float(t[i]))) / freq
        d[i] = (1.0 - c * acc) / (1.0 + c)
        acc += d[i]
    return t, d


def _df_at(t: np.ndarray, d: np.ndarray, x: np.ndarray | float) -> np.ndarray:
    """할인계수를 log 선형보간 (d(0) = 1)."""
    return np.exp(np.interp(np.asarray(x, dtype=float), np.concatenate([[0.0], t]), np.concatenate([[0.0], np.log(d)])))


def forward_par_rate(curve, start: float, tenor: float, freq: int = 2) -> float:
    """start 년 뒤에 시작하는 tenor 년 만기 채권의 선도 par 금리.

        c_f = m (d(s) - d(s+T)) / sum_{i=1..mT} d(s + i/m)
    start = 0 이면 현재 par 금리와 같다. '1y1y' = forward_par_rate(curve, 1, 1).
    """
    if start < 0 or tenor <= 0:
        raise ValueError("start >= 0, tenor > 0")
    t, d = par_discount_factors(curve, start + tenor, freq)
    n = int(round(tenor * freq))
    if n < 1:
        raise ValueError("tenor 가 한 이자 기간보다 짧다")
    pay = start + np.arange(1, n + 1) / freq
    return float(freq * (_df_at(t, d, start) - _df_at(t, d, pay[-1])) / np.sum(_df_at(t, d, pay)))


def forward_table(curve, pairs: list[tuple[float, float]], max_tenor: float) -> list[dict[str, float | str]]:
    """(시작, 만기) 쌍마다 선도금리와 같은 만기의 현재 금리. 관측 만기 범위를 넘는 쌍은 뺀다."""
    out: list[dict[str, float | str]] = []
    for s, T in pairs:
        if s + T > max_tenor + 1e-9:
            continue
        f = forward_par_rate(curve, s, T)
        spot = float(curve(T))
        out.append({"label": f"{s:g}y{T:g}y", "start": float(s), "tenor": float(T), "forward": f, "spot": spot,
                    "diff_bp": (f - spot) * 1e4})
    return out


def implied_rise(curve, horizon: float, tenor: float) -> float:
    """곡선이 이미 반영한 금리 상승폭: 보유기간 뒤 같은 만기의 선도금리 - 현재 금리 (소수).

    금리가 딱 이만큼 오르면 그 채권의 보유기간 수익률은 보유기간 만기 무위험 금리와 같아진다
    (Ilmanen 1995, forward rate = break-even rate).
    """
    return forward_par_rate(curve, horizon, tenor) - float(curve(tenor))
