"""위험예산(risk budgeting) 비중: 동일위험기여(ERC)와 사용자 지정 예산. 롱온리."""
from __future__ import annotations

import numpy as np
import pandas as pd


def portfolio_vol(weights: np.ndarray, cov: np.ndarray) -> float:
    """sigma_p = sqrt(w' S w)."""
    w = np.asarray(weights, dtype=float)
    return float(np.sqrt(max(w @ np.asarray(cov) @ w, 0.0)))


def risk_contributions(weights: np.ndarray, cov: np.ndarray, normalize: bool = True) -> np.ndarray:
    """위험기여 RC_i = w_i (S w)_i / sigma_p. 합은 sigma_p (오일러 분해).

    normalize=True 면 합이 1이 되게 나눈다.
    """
    w = np.asarray(weights, dtype=float)
    cov = np.asarray(cov, dtype=float)
    sig = portfolio_vol(w, cov)
    if sig == 0:
        return np.zeros_like(w)
    rc = w * (cov @ w) / sig
    return rc / sig if normalize else rc


def risk_budget_weights(
    cov: np.ndarray | pd.DataFrame,
    budgets: np.ndarray | None = None,
    tol: float = 1e-10,
    max_iter: int = 10_000,
) -> np.ndarray:
    """위험기여 비율이 budgets 와 같아지는 롱온리 비중 (합 1).

    Spinu (2013), "An algorithm for computing risk parity weights" 의 볼록 문제
        min_y  0.5 y' S y - sum_i b_i ln y_i,   y > 0
    를 좌표별로 푼다. y_i 에 대한 1계 조건 S_ii y_i^2 + c_i y_i - b_i = 0 (c_i = sum_{j != i} S_ij y_j) 의 양근
        y_i = (-c_i + sqrt(c_i^2 + 4 S_ii b_i)) / (2 S_ii)
    을 순환 갱신한다 (Griveau-Billion, Richard & Roncalli 2013, cyclical coordinate descent).
    해에서 y_i (S y)_i = b_i 이므로 w = y / sum(y) 의 위험기여 비율이 b 가 된다.
    목적함수가 강볼록이라 S 가 양의 정부호이면 해는 유일하다. budgets=None 이면 동일위험기여
    (Maillard, Roncalli & Teiletche 2010, J. Portfolio Management 36(4)).
    """
    S = np.asarray(cov, dtype=float)
    n = S.shape[0]
    if S.shape != (n, n):
        raise ValueError("cov는 정방행렬이어야 합니다")
    b = np.full(n, 1.0 / n) if budgets is None else np.asarray(budgets, dtype=float)
    if len(b) != n or np.any(b <= 0):
        raise ValueError("budgets는 자산 수와 길이가 같고 모두 양수여야 합니다")
    b = b / b.sum()
    d = np.sqrt(np.diag(S))
    if np.any(d <= 0):
        raise ValueError("분산이 0 이하인 자산이 있습니다")
    C = S / np.outer(d, d)  # 상관행렬에서 풀고 변동성으로 되돌린다 (척도 무관)
    y = np.sqrt(b)
    for _ in range(max_iter):
        y_old = y.copy()
        for i in range(n):
            c = C[i] @ y - C[i, i] * y[i]
            y[i] = (-c + np.sqrt(c * c + 4.0 * C[i, i] * b[i])) / (2.0 * C[i, i])
        if np.max(np.abs(y - y_old)) < tol:
            break
    w = y / d
    return w / w.sum()


def correlation_from_returns(
    returns: pd.DataFrame, horizon: int = 5, lookback: int = 756, shrink: float = 0.1
) -> pd.DataFrame:
    """상관행렬 추정.

    서로 다른 시장(한국·미국)은 거래 시간이 달라 일간 수익률 상관이 낮게 나온다. 그래서 공통 거래일의
    로그수익률을 `horizon`일씩 겹치지 않게 더한 뒤 표본상관을 구한다. 표본오차를 줄이려고
    단위행렬 쪽으로 `shrink` 만큼 줄인다 (선형 축소의 가장 단순한 형태; Ledoit & Wolf 2004 의 최적 강도는 쓰지 않음).
    """
    r = returns.dropna().iloc[-lookback:]
    if horizon > 1:
        k = len(r) // horizon
        r = r.iloc[len(r) - k * horizon :]
        grp = np.repeat(np.arange(k), horizon)
        r = r.groupby(grp).sum()
    if len(r) < 20:
        raise ValueError("상관 추정에 쓸 공통 표본이 부족합니다")
    c = r.corr().to_numpy()
    c = (1.0 - shrink) * c + shrink * np.eye(len(c))
    return pd.DataFrame(c, index=returns.columns, columns=returns.columns)


def covariance_from_vols(vols: pd.Series, corr: pd.DataFrame) -> pd.DataFrame:
    """S = D C D, D = diag(예측 변동성)."""
    v = vols.reindex(corr.index).to_numpy(dtype=float)
    return pd.DataFrame(np.outer(v, v) * corr.to_numpy(), index=corr.index, columns=corr.columns)
