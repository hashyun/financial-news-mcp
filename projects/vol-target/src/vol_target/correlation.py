"""상관행렬 추정: 고정(표본) 상관, EWMA 상관, DCC(1,1).

세 방법 모두 `block` 거래일씩 겹치지 않게 더한 표준화 수익률에서 계산한다. 한국·미국처럼 거래 시간이 다른
시장은 일간 수익률 상관이 낮게 나오기 때문이다 (비동시 거래).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter


def block_sum(returns: pd.DataFrame, block: int = 5) -> pd.DataFrame:
    """공통 거래일의 수익률을 `block` 일씩 겹치지 않게 더한다. 끝(최근)을 기준으로 맞추고 앞쪽 자투리는 버린다."""
    r = returns.dropna()
    if block <= 1:
        return r
    k = len(r) // block
    r = r.iloc[len(r) - k * block :]
    out = r.groupby(np.repeat(np.arange(k), block)).sum()
    out.index = r.index[block - 1 :: block]
    return out


def _to_corr(q: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.diagonal(q, axis1=-2, axis2=-1))
    return q / (d[..., :, None] * d[..., None, :])


def shrink_to_identity(corr: np.ndarray, shrink: float) -> np.ndarray:
    """(1 - shrink) C + shrink I."""
    return (1.0 - shrink) * corr + shrink * np.eye(len(corr))


def ewma_correlation(z: pd.DataFrame, lam: float = 0.95, init: int = 26) -> pd.DataFrame:
    """EWMA 상관 (RiskMetrics 1996 의 공분산 갱신을 표준화 수익률에 적용).

    Q_t = lam Q_{t-1} + (1 - lam) z_t z_t',  R_t = diag(Q_t)^{-1/2} Q_t diag(Q_t)^{-1/2}.
    초기값은 앞쪽 `init` 개 관측의 표본 2차 적률. 마지막 시점의 R 을 돌려준다.
    lam 은 z 의 주기 기준이다 (5일 블록이면 일간 0.99 는 0.99^5 ≈ 0.95).
    """
    x = z.to_numpy(dtype=float)
    n, m = x.shape
    if n < init + 5:
        raise ValueError("EWMA 상관에 쓸 표본이 부족합니다")
    q0 = x[:init].T @ x[:init] / init
    outer = x[:, :, None] * x[:, None, :]
    q = lfilter([1.0 - lam], [1.0, -lam], outer, axis=0, zi=(lam * q0)[None, :, :])[0]
    return pd.DataFrame(_to_corr(q[-1]), index=z.columns, columns=z.columns)


@dataclass
class DCCResult:
    a: float
    b: float
    qbar: np.ndarray       # 장기 상관 (correlation targeting)
    q_next: np.ndarray     # 표본 다음 기의 Q
    loglik: float
    loglik_static: float   # a = b = 0 (고정 상관) 일 때의 값
    converged: bool
    nobs: int

    @property
    def persistence(self) -> float:
        return self.a + self.b

    def forecast(self, steps: int = 1) -> np.ndarray:
        """앞으로 `steps` 기 평균 상관행렬.

        E_t[Q_{t+k}] ≈ Qbar + (a+b)^{k-1} (Q_{t+1} - Qbar) 로 Q 를 먼저 예측하고 정규화한다
        (Engle & Sheppard 2001 이 쓴 근사. R 이 Q 의 비선형 함수라 정확한 기댓값은 아니다).
        """
        p = self.persistence
        rs = [_to_corr(self.qbar + p ** (k - 1) * (self.q_next - self.qbar)) for k in range(1, max(steps, 1) + 1)]
        return np.mean(rs, axis=0)


def _dcc_q(x: np.ndarray, a: float, b: float, qbar: np.ndarray) -> np.ndarray:
    """Q_1..Q_{n+1}. Q_1 = Qbar, Q_{t+1} = (1-a-b) Qbar + a z_t z_t' + b Q_t. 1차 IIR 필터라 lfilter 로 계산."""
    outer = x[:, :, None] * x[:, None, :]
    inp = (1.0 - a - b) * qbar[None, :, :] + a * outer
    tail = lfilter([1.0], [1.0, -b], inp, axis=0, zi=(b * qbar)[None, :, :])[0]
    return np.concatenate([qbar[None, :, :], tail], axis=0)


def _dcc_negll(theta: np.ndarray, x: np.ndarray, qbar: np.ndarray) -> float:
    a, b = theta
    if a < 0 or b < 0 or a + b >= 1:
        return 1e12
    r = _to_corr(_dcc_q(x, a, b, qbar)[:-1])
    sign, logdet = np.linalg.slogdet(r)
    if np.any(sign <= 0):
        return 1e12
    sol = np.linalg.solve(r, x[:, :, None])[:, :, 0]
    quad = np.einsum("ti,ti->t", x, sol)
    # 상관 부분의 우도 (2단계): -0.5 sum [log|R_t| + z_t' R_t^{-1} z_t - z_t' z_t]
    return 0.5 * float(np.sum(logdet + quad - np.einsum("ti,ti->t", x, x)))


def dcc_fit(z: pd.DataFrame, max_persistence: float = 0.999) -> DCCResult:
    """DCC(1,1) 2단계 추정, correlation targeting (Engle 2002, JBES 20(3); Engle & Sheppard 2001).

    1단계(단변량 변동성)는 밖에서 끝났다고 보고 표준화 잔차 z 를 받는다. 여기서는
        Q_t = (1 - a - b) Qbar + a z_{t-1} z_{t-1}' + b Q_{t-1},  R_t = diag(Q_t)^{-1/2} Q_t diag(Q_t)^{-1/2}
    의 (a, b) 만 상관 부분 준우도로 추정한다. Qbar 는 z 의 표본 상관으로 고정한다.
    이 Qbar 추정량이 일치하지 않는다는 지적(Aielli 2013, cDCC)에 대한 보정은 넣지 않았다.
    """
    x = z.to_numpy(dtype=float)
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    n, m = x.shape
    if n < 60 or m < 2:
        raise ValueError("DCC 추정에 쓸 표본이 부족합니다")
    qbar = np.corrcoef(x, rowvar=False)
    cons = [{"type": "ineq", "fun": lambda th: max_persistence - th[0] - th[1], "jac": lambda th: np.array([-1.0, -1.0])}]
    best = None
    for th0 in ((0.03, 0.94), (0.05, 0.85), (0.02, 0.50)):
        res = minimize(_dcc_negll, np.array(th0), args=(x, qbar), method="SLSQP",
                       bounds=[(0.0, 0.5), (0.0, 0.9999)], constraints=cons, options={"maxiter": 200, "ftol": 1e-10})
        if best is None or res.fun < best.fun:
            best = res
    a, b = (float(max(v, 0.0)) for v in best.x)
    if a + b > max_persistence:
        a, b = a * max_persistence / (a + b), b * max_persistence / (a + b)
    q = _dcc_q(x, a, b, qbar)
    return DCCResult(a, b, qbar, q[-1], -_dcc_negll(np.array([a, b]), x, qbar),
                     -_dcc_negll(np.array([0.0, 0.0]), x, qbar), bool(best.success), n)


def correlation_set(std_returns: pd.DataFrame, block: int = 5, lookback: int = 756, shrink: float = 0.1,
                    ewma_lambda_daily: float = 0.99, horizon_days: int = 21) -> dict:
    """세 가지 상관행렬을 한꺼번에 구한다.

    std_returns: 단변량 조건부 변동성으로 나눈 일간 표준화 수익률.
    돌려주는 값: {"ewma": DataFrame, "dcc": DataFrame, "dcc_fit": DCCResult} (계산이 안 된 것은 빠진다).
    고정 상관은 risk_budget.correlation_from_returns 가 원래 수익률로 계산하므로 여기에는 없다.
    EWMA·DCC 는 표준화 수익률의 블록 합 전체 기간을 쓴다 (lookback 은 고정 상관에만 적용).
    세 행렬 모두 같은 강도로 단위행렬 쪽으로 축소한다.
    """
    z = block_sum(std_returns, block)
    z = (z - z.mean()) / z.std()
    cols = std_returns.columns
    out: dict = {}
    try:
        e = ewma_correlation(z, ewma_lambda_daily ** max(block, 1))
        out["ewma"] = pd.DataFrame(shrink_to_identity(e.to_numpy(), shrink), index=cols, columns=cols)
    except ValueError:
        pass
    try:
        fit = dcc_fit(z)
        steps = int(np.ceil(horizon_days / max(block, 1)))
        out["dcc"] = pd.DataFrame(shrink_to_identity(fit.forecast(steps), shrink), index=cols, columns=cols)
        out["dcc_fit"] = fit
    except ValueError:
        pass
    return out
