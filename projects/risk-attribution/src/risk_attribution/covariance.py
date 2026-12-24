"""Covariance estimation with Ledoit-Wolf linear shrinkage (own implementation, no sklearn)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _center(X) -> np.ndarray:
    X = np.asarray(X, float)
    return X - X.mean(axis=0, keepdims=True)


def lw_identity(X) -> tuple[np.ndarray, float]:
    """Shrink towards mu*I, mu = average variance.

    Ledoit & Wolf (2004), "A well-conditioned estimator for large-dimensional
    covariance matrices", J. Multivariate Analysis 88, Lemmas 3.2-3.4:
      d^2 = ||S - mu I||^2 / N,   b^2 = min(d^2, (1/T^2) sum_t ||x_t x_t' - S||^2 / N),
      Sigma* = (b^2/d^2) mu I + (1 - b^2/d^2) S,   S = X'X / T.
    """
    x = _center(X)
    T, N = x.shape
    S = x.T @ x / T
    mu = np.trace(S) / N
    d2 = np.sum((S - mu * np.eye(N)) ** 2) / N
    # sum_t ||x_t x_t' - S||_F^2 = sum_t (x_t'x_t)^2 - T ||S||_F^2
    b2 = (np.sum(np.sum(x ** 2, axis=1) ** 2) / T ** 2 - np.sum(S ** 2) / T) / N
    shrink = 0.0 if d2 <= 0 else float(min(max(b2, 0.0), d2) / d2)
    return shrink * mu * np.eye(N) + (1.0 - shrink) * S, shrink


def lw_constant_correlation(X) -> tuple[np.ndarray, float]:
    """Shrink towards the constant-correlation matrix.

    Ledoit & Wolf (2004), "Honey, I shrunk the sample covariance matrix",
    J. Portfolio Management 30(4), Appendix B. Target F: f_ii = s_ii,
    f_ij = rbar sqrt(s_ii s_jj). Intensity delta* = max(0, min(1, kappa/T)),
    kappa = (pi - rho) / gamma with
      pi    = sum_ij AsyVar(sqrt(T) s_ij),
      rho   = sum_i AsyVar(sqrt(T) s_ii) + sum_{i!=j} AsyCov(sqrt(T) f_ij, sqrt(T) s_ij),
      gamma = ||F - S||_F^2.
    """
    x = _center(X)
    T, N = x.shape
    S = x.T @ x / T
    if N < 2:
        return S, 0.0
    var = np.diag(S)
    sd = np.sqrt(var)
    corr = S / np.outer(sd, sd)
    rbar = (corr.sum() - N) / (N * (N - 1))
    F = rbar * np.outer(sd, sd)
    np.fill_diagonal(F, var)

    x2 = x ** 2
    pi_mat = x2.T @ x2 / T - S ** 2                     # pi_ij = mean_t (x_ti x_tj - s_ij)^2
    pi_hat = pi_mat.sum()
    # theta_{ii,ij} = mean_t (x_ti^2 - s_ii)(x_ti x_tj - s_ij) = mean_t x_ti^3 x_tj - s_ii s_ij
    theta = (x ** 3).T @ x / T - var[:, None] * S
    np.fill_diagonal(theta, 0.0)
    # rho_offdiag = sum_{i!=j} (rbar/2) [ sqrt(s_jj/s_ii) theta_{ii,ij} + sqrt(s_ii/s_jj) theta_{jj,ij} ];
    # by symmetry of the double sum both halves are equal.
    rho_hat = np.trace(pi_mat) + rbar * np.sum(np.outer(1.0 / sd, sd) * theta)
    gamma = np.sum((F - S) ** 2)
    shrink = 0.0 if gamma <= 0 else float(np.clip((pi_hat - rho_hat) / gamma / T, 0.0, 1.0))
    return shrink * F + (1.0 - shrink) * S, shrink


def ledoit_wolf(returns: pd.DataFrame, target: str = "constant_correlation") -> tuple[pd.DataFrame, float]:
    """Shrunk covariance as a labelled DataFrame plus the shrinkage intensity.

    Both estimators use the 1/T sample covariance, as in the papers.
    """
    flat = [str(c) for c in returns.columns if not float(returns[c].std(ddof=0)) > 0.0]
    if flat and target == "constant_correlation":
        # 분산이 0 인 열이 있으면 상관이 정의되지 않아 목표 행렬 전체가 NaN 이 된다.
        raise ValueError("추정 창에서 수익률 분산이 0 인 종목이 있어 상관 목표 축소를 쓸 수 없다: "
                         + ", ".join(flat) + ". 시세가 멈춘 종목을 빼거나 risk.shrinkage 를 identity 로 바꾼다")
    if target == "constant_correlation":
        cov, s = lw_constant_correlation(returns.to_numpy())
    elif target == "identity":
        cov, s = lw_identity(returns.to_numpy())
    elif target == "none":
        cov, s = np.atleast_2d(np.cov(returns.to_numpy(), rowvar=False, ddof=0)), 0.0
    else:
        raise ValueError(f"unknown shrinkage target: {target!r}")
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns), s
