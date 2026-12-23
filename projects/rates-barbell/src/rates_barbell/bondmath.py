"""만기일시상환(bullet) 이표채의 가격·듀레이션·컨벡시티.

단위: 금리·쿠폰은 소수(0.035 = 3.5%), 만기는 연, 가격은 액면 100 기준.
이자 지급일 사이에서는 경과이자를 포함한 가격(dirty price)을 돌려준다.

출처
- Fabozzi, F. J., *Bond Markets, Analysis, and Strategies*, ch. 2 (가격), ch. 4 (듀레이션·컨벡시티).
- Tuckman, B. & Serrat, A., *Fixed Income Securities*, 3rd ed., ch. 4 (DV01, duration, convexity).
- Macaulay, F. R. (1938), *Some Theoretical Problems Suggested by the Movements of Interest Rates...*
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def cash_flows(coupon: float, maturity: float, freq: int = 2, face: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    """(지급 시점[년], 현금흐름) 배열. 지급 시점은 만기에서 1/freq 씩 거꾸로 센다."""
    if maturity <= 0:
        raise ValueError("maturity must be positive")
    n = int(np.ceil(maturity * freq - 1e-9))
    times = maturity - np.arange(n - 1, -1, -1) / freq
    cfs = np.full(n, face * coupon / freq)
    cfs[-1] += face
    return times, cfs


def price(coupon: float, maturity: float, ytm: float, freq: int = 2, face: float = 100.0) -> float:
    """P = sum_k CF_k / (1 + y/m)^(m t_k).  (Fabozzi ch. 2)"""
    t, cf = cash_flows(coupon, maturity, freq, face)
    return float(np.sum(cf / (1.0 + ytm / freq) ** (freq * t)))


def ytm_from_price(coupon: float, maturity: float, px: float, freq: int = 2, face: float = 100.0) -> float:
    """가격에서 만기수익률을 역산 (Brent)."""
    return float(brentq(lambda y: price(coupon, maturity, y, freq, face) - px, -0.9 * freq, 5.0))


def macaulay_duration(coupon: float, maturity: float, ytm: float, freq: int = 2) -> float:
    """D_mac = sum_k t_k PV(CF_k) / P.  (Macaulay 1938; Fabozzi ch. 4)"""
    t, cf = cash_flows(coupon, maturity, freq)
    pv = cf / (1.0 + ytm / freq) ** (freq * t)
    return float(np.sum(t * pv) / np.sum(pv))


def modified_duration(coupon: float, maturity: float, ytm: float, freq: int = 2) -> float:
    """D_mod = D_mac / (1 + y/m) = -(1/P) dP/dy.  (Fabozzi ch. 4)"""
    return macaulay_duration(coupon, maturity, ytm, freq) / (1.0 + ytm / freq)


def convexity(coupon: float, maturity: float, ytm: float, freq: int = 2) -> float:
    """C = (1/P) d2P/dy2 = (1/P) sum_k CF_k t_k (t_k + 1/m) / (1 + y/m)^(m t_k + 2).

    연 단위 제곱. 가격 변화 근사식 dP/P = -D dy + 0.5 C dy^2 에 그대로 쓴다. (Fabozzi ch. 4; Tuckman ch. 4)
    """
    t, cf = cash_flows(coupon, maturity, freq)
    p = np.sum(cf / (1.0 + ytm / freq) ** (freq * t))
    return float(np.sum(cf * t * (t + 1.0 / freq) / (1.0 + ytm / freq) ** (freq * t + 2)) / p)


def dv01(coupon: float, maturity: float, ytm: float, freq: int = 2, face: float = 100.0) -> float:
    """금리 1bp 하락 시 가격 상승폭 = D_mod * P * 0.0001 (액면 face 기준, 양수). (Tuckman ch. 4)"""
    return modified_duration(coupon, maturity, ytm, freq) * price(coupon, maturity, ytm, freq, face) * 1e-4


def price_change_approx(duration: float, convex: float, dy: float) -> float:
    """2차 테일러 근사: dP/P = -D dy + 0.5 C dy^2."""
    return -duration * dy + 0.5 * convex * dy * dy


def par_maturity_for_duration(duration: float, ytm: float, freq: int = 2) -> float | None:
    """수정듀레이션이 duration 인 액면가 채권(쿠폰 = 금리)의 만기. 그런 만기가 없으면 None."""
    f = lambda T: modified_duration(ytm, T, ytm, freq) - duration
    lo, hi = 1.0 / freq, 100.0
    if ytm <= 0 or f(lo) > 0 or f(hi) < 0:
        return None
    return float(brentq(f, lo, hi))


def convexity_from_duration(duration: float, ytm: float, freq: int = 2) -> float:
    """컨벡시티를 모를 때의 추정값.

    같은 금리에서 수정듀레이션이 같은 액면가 채권의 컨벡시티를 쓴다. 액면가 채권으로
    그 듀레이션을 만들 수 없으면(초장기) 무이표채 식 C = D^2 + D / (m (1 + y/m)) 를 쓴다.
    실제 ETF 는 여러 만기를 섞어 들고 있어 같은 듀레이션의 단일 채권보다 컨벡시티가 조금 크다.
    """
    T = par_maturity_for_duration(duration, ytm, freq)
    if T is None:
        return duration**2 + duration / (freq * (1.0 + ytm / freq))
    return convexity(ytm, T, ytm, freq)


def horizon_return_full(
    coupon: float, maturity: float, y0: float, y1: float, horizon: float, freq: int = 2
) -> float:
    """완전 재평가 보유기간 수익률.

    지금 금리 y0 에 사서 horizon 년 뒤 금리 y1 에 재평가한다. 그 사이 받은 쿠폰은
    재투자 없이 더한다. 근사식 검증용.
    """
    if horizon >= maturity:
        raise ValueError("horizon must be shorter than maturity")
    p0 = price(coupon, maturity, y0, freq)
    t, cf = cash_flows(coupon, maturity, freq)
    received = float(np.sum(cf[t <= horizon + 1e-9]))
    p1 = price(coupon, maturity - horizon, y1, freq)
    return (p1 + received) / p0 - 1.0


def ladder_rungs(
    maturities,
    weights,
    yield_fn,
    duration: float | None = None,
    convex: float | None = None,
    freq: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """ETF 를 액면가 채권 사다리(만기 m_i, 시가 비중 w_i)로 나타낸다.

    돌려주는 값: (만기, 비중, 구간별 수정듀레이션 D_i, 구간별 컨벡시티 C_i).
    포트폴리오 듀레이션 = sum w_i D_i, 컨벡시티 = sum w_i C_i (시가 가중, Fabozzi ch. 4).
    같은 듀레이션의 단일 채권보다 컨벡시티가 큰 것은 만기가 흩어져 있기 때문이다 (Tuckman ch. 4,
    barbell vs bullet). 그래서 컨벡시티 공시값이 없을 때 단일 채권 추정보다 이 값이 덜 과소하다.

    duration 을 주면 sum w_i D_i 가 그 값이 되도록 D_i 를 k 배, C_i 를 k^2 배 한다
    (무이표채에서 C ~ D^2 인 관계를 따른 근사). convex 를 주면 sum w_i C_i 를 그 값에 맞춘다.
    """
    m = np.asarray(maturities, dtype=float)
    w = np.asarray(weights, dtype=float)
    if m.ndim != 1 or m.shape != w.shape or len(m) == 0:
        raise ValueError("maturities 와 weights 는 길이가 같은 1차원이어야 한다")
    if np.any(w < 0) or w.sum() <= 0 or np.any(m <= 0):
        raise ValueError("비중은 0 이상(합 > 0), 만기는 양수")
    w = w / w.sum()
    ys = [float(yield_fn(float(t))) for t in m]
    D = np.array([modified_duration(y, float(t), y, freq) for t, y in zip(m, ys)])
    C = np.array([convexity(y, float(t), y, freq) for t, y in zip(m, ys)])
    if duration is not None:
        k = float(duration) / float(w @ D)
        D, C = D * k, C * k * k
    if convex is not None:
        C = C * (float(convex) / float(w @ C))
    return m, w, D, C
