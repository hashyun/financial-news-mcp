"""Volatility filters used to pre-whiten returns before EVT.

``sigma[t]`` is always the one-step-ahead forecast for day t made with data up
to t-1, so ``resid[t] = (r[t] - mu) / sigma[t]`` uses no information from day t
onwards in its scale, and ``sigma_next`` is the forecast for the day after the
sample.

* EWMA: sigma2[t] = lam * sigma2[t-1] + (1 - lam) * (r[t-1] - mu)^2,
  lam = 0.94 for daily data (RiskMetrics Technical Document, 1996).
* GARCH(1,1): sigma2[t] = omega + alpha * e[t-1]^2 + beta * sigma2[t-1]
  (Bollerslev 1986), fitted by Gaussian quasi-maximum likelihood, which is
  consistent under heavy-tailed innovations (the reason McNeil & Frey 2000
  use it as step one).  The mean is a constant; McNeil & Frey use AR(1).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import optimize
from scipy.signal import lfilter


@dataclass
class VolFilterResult:
    model: str
    mu: float
    sigma: np.ndarray = field(repr=False)  # forecast for each in-sample day
    resid: np.ndarray = field(repr=False)  # standardised residuals
    sigma_next: float = float("nan")
    params: dict = field(default_factory=dict)


def _recursion(e2: np.ndarray, omega: float, alpha: float, beta: float, s0: float) -> np.ndarray:
    """sigma2[0] = s0, sigma2[t] = omega + alpha e2[t-1] + beta sigma2[t-1], one step past the end.

    Returns an array of length len(e2) + 1 (the last entry is the out-of-sample forecast).
    """
    drive = np.empty(e2.size + 1)
    drive[0] = s0
    drive[1:] = omega + alpha * e2
    return lfilter([1.0], [1.0, -beta], drive)


def ewma_filter(
    returns: np.ndarray, lam: float = 0.94, init_obs: int = 50, demean: bool = False
) -> VolFilterResult:
    """EWMA volatility filter. The start value is the variance of the first ``init_obs`` returns."""
    r = np.asarray(returns, dtype=float)
    mu = float(r.mean()) if demean else 0.0
    e = r - mu
    s0 = float(np.mean(e[: min(init_obs, e.size)] ** 2))
    s2 = _recursion(e * e, 0.0, 1.0 - lam, lam, max(s0, 1e-18))
    sigma = np.sqrt(s2[:-1])
    return VolFilterResult("ewma", mu, sigma, e / sigma, float(np.sqrt(s2[-1])), {"lambda": lam})


def _garch_nll(e2: np.ndarray, omega: float, alpha: float, beta: float, s0: float) -> float:
    s2 = _recursion(e2, omega, alpha, beta, s0)[:-1]
    if np.any(s2 <= 0) or not np.all(np.isfinite(s2)):
        return 1e300
    return 0.5 * float(np.sum(np.log(s2) + e2 / s2))


def fit_garch11(returns: np.ndarray) -> dict:
    """Gaussian QML estimates of a constant-mean GARCH(1,1).

    Parameters are searched in an unconstrained space: persistence
    p = alpha + beta = logistic(a) (capped at 0.9995), alpha = p * logistic(b),
    omega = s2 * (1 - p) * exp(c) where s2 is the sample variance.  Nelder-Mead
    from two starting points; the better optimum is kept.
    """
    r = np.asarray(returns, dtype=float)
    mu = float(r.mean())
    e2 = (r - mu) ** 2
    s2 = float(e2.mean())

    def unpack(x: np.ndarray) -> tuple[float, float, float]:
        p = 0.9995 / (1.0 + np.exp(-x[0]))
        alpha = p / (1.0 + np.exp(-x[1]))
        omega = s2 * (1.0 - p) * float(np.exp(np.clip(x[2], -5.0, 5.0)))
        return omega, alpha, p - alpha

    def nll(x: np.ndarray) -> float:
        omega, alpha, beta = unpack(x)
        return _garch_nll(e2, omega, alpha, beta, s2)

    best = None
    for p0, share in ((0.97, 0.08), (0.90, 0.20)):
        x0 = np.array([np.log(p0 / (0.9995 - p0)), np.log(share / (1 - share)), 0.0])
        res = optimize.minimize(nll, x0, method="Nelder-Mead",
                                options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 600})
        if best is None or res.fun < best.fun:
            best = res
    omega, alpha, beta = unpack(best.x)
    return {"mu": mu, "omega": float(omega), "alpha": float(alpha), "beta": float(beta),
            "loglik": float(-best.fun - 0.5 * r.size * np.log(2 * np.pi)), "init_var": s2}


def garch_filter(returns: np.ndarray, params: dict | None = None) -> VolFilterResult:
    """Run (and, if ``params`` is None, first fit) a GARCH(1,1) filter."""
    r = np.asarray(returns, dtype=float)
    if params is None:
        params = fit_garch11(r)
    e = r - params["mu"]
    s2 = _recursion(e * e, params["omega"], params["alpha"], params["beta"], params["init_var"])
    sigma = np.sqrt(s2[:-1])
    return VolFilterResult("garch", params["mu"], sigma, e / sigma, float(np.sqrt(s2[-1])), dict(params))


def constant_filter(returns: np.ndarray) -> VolFilterResult:
    """No filtering: sigma = 1, residuals are the raw returns."""
    r = np.asarray(returns, dtype=float)
    return VolFilterResult("none", 0.0, np.ones(r.size), r.copy(), 1.0, {})


def vol_filter(returns: np.ndarray, model: str = "ewma", **kwargs) -> VolFilterResult:
    """Dispatch on ``model``: 'ewma', 'garch' or 'none'."""
    if model == "ewma":
        return ewma_filter(returns, **kwargs)
    if model == "garch":
        return garch_filter(returns, **kwargs)
    if model == "none":
        return constant_filter(returns)
    raise ValueError(f"unknown volatility model: {model}")
