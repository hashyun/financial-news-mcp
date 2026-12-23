"""Time-series factor regression with Newey-West (HAC) standard errors."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


def newey_west_lags(nobs: int) -> int:
    """Rule-of-thumb truncation lag floor(4 (T/100)^(2/9)) (Newey & West 1994)."""
    return int(np.floor(4.0 * (nobs / 100.0) ** (2.0 / 9.0)))


def newey_west_cov(X: np.ndarray, resid: np.ndarray, lags: int) -> np.ndarray:
    """HAC covariance of OLS coefficients, Bartlett kernel (Newey & West 1987).

    V = (X'X)^-1 S (X'X)^-1,  S = G_0 + sum_{l=1}^{L} (1 - l/(L+1)) (G_l + G_l'),
    G_l = sum_t u_t u_{t-l} x_t x_{t-l}'.  No small-sample correction.
    """
    xu = X * resid[:, None]
    S = xu.T @ xu
    for lag in range(1, lags + 1):
        G = xu[lag:].T @ xu[:-lag]
        S += (1.0 - lag / (lags + 1.0)) * (G + G.T)
    bread = np.linalg.inv(X.T @ X)
    return bread @ S @ bread


@dataclass
class FactorRegression:
    alpha: float                 # per-period intercept
    betas: pd.Series
    se: pd.Series                # Newey-West s.e. (index: alpha + factors)
    tstats: pd.Series
    pvalues: pd.Series           # two-sided, asymptotic normal
    r2: float
    adj_r2: float
    nobs: int
    lags: int
    total_var: float
    systematic_var: float        # b' Cov(F) b
    idio_var: float              # Var(residual)
    factor_var_contrib: pd.Series  # Euler split of systematic variance by factor; sums to systematic_var

    @property
    def systematic_share(self) -> float:
        return self.systematic_var / self.total_var


def factor_regression(y: pd.Series, factors: pd.DataFrame, lags: int | None = None) -> FactorRegression:
    """OLS of (excess) returns on factor returns: y_t = a + b'f_t + e_t.

    Variance split: Var(y) = b'Cov(f)b + Var(e), exact in sample because OLS
    residuals are orthogonal to the regressors. Factor k's share of the
    systematic part is b_k * (Cov(f) b)_k (Euler allocation of a quadratic form).
    """
    df = pd.concat([y.rename("y"), factors], axis=1).dropna()
    yv = df["y"].to_numpy(float)
    F = df[factors.columns].to_numpy(float)
    n, k = F.shape
    X = np.column_stack([np.ones(n), F])
    coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ coef
    lags = newey_west_lags(n) if lags is None else int(lags)
    V = newey_west_cov(X, resid, lags)
    names = ["alpha", *factors.columns]
    se = pd.Series(np.sqrt(np.diag(V)), index=names)
    coef_s = pd.Series(coef, index=names)
    t = coef_s / se
    total = float(np.var(yv, ddof=1))
    idio = float(np.var(resid, ddof=1))
    cov_f = np.atleast_2d(np.cov(F, rowvar=False, ddof=1))
    b = coef[1:]
    contrib = b * (cov_f @ b)
    r2 = 1.0 - idio / total
    return FactorRegression(
        alpha=float(coef[0]), betas=coef_s.iloc[1:], se=se, tstats=t,
        pvalues=pd.Series(2.0 * stats.norm.sf(np.abs(t)), index=names),
        r2=r2, adj_r2=1.0 - (1.0 - r2) * (n - 1) / (n - k - 1), nobs=n, lags=lags,
        total_var=total, systematic_var=float(contrib.sum()), idio_var=idio,
        factor_var_contrib=pd.Series(contrib, index=factors.columns),
    )


def holdings_regression_table(excess_returns: pd.DataFrame, factors: pd.DataFrame, lags: int | None = None) -> pd.DataFrame:
    """One row per holding: betas, t-stat of the first factor, R2, idiosyncratic share."""
    rows = {}
    for col in excess_returns.columns:
        res = factor_regression(excess_returns[col], factors, lags)
        row = {f"b_{k}": v for k, v in res.betas.items()}
        row.update({f"t_{k}": res.tstats[k] for k in res.betas.index})
        row.update(r2=res.r2, idio_share=1.0 - res.systematic_share)
        rows[col] = row
    return pd.DataFrame(rows).T
