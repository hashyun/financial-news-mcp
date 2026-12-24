"""Volatility filters used to pre-whiten returns before EVT.

``sigma[t]`` is always the one-step-ahead forecast for day t made with data up
to t-1, and ``mean[t]`` the conditional mean forecast for day t, so
``resid[t] = (r[t] - mean[t]) / sigma[t]`` uses no information from day t
onwards in its location or scale; ``mu_next`` and ``sigma_next`` are the
forecasts for the day after the sample.

* AR(1)-GARCH(1,1) (``ar1_garch``): r[t] = phi0 + phi1 r[t-1] + e[t],
  sigma2[t] = omega + alpha e[t-1]^2 + beta sigma2[t-1] (Bollerslev 1986),
  fitted jointly by Gaussian quasi-maximum likelihood.  This is the filter of
  McNeil & Frey (2000): the Gaussian likelihood is used only as
  an estimating equation, which stays consistent under heavy-tailed
  innovations, and the innovation tail is then modelled with the GPD.
  ``ar1_garch_t`` maximises a Student-t likelihood instead (one more parameter;
  more efficient if the innovations really are t, not robust if they are skewed).
* GARCH(1,1) with a constant mean (``garch``) - the version-1 filter.
* EWMA: sigma2[t] = lam * sigma2[t-1] + (1 - lam) * (r[t-1] - mu)^2,
  lam = 0.94 for daily data (RiskMetrics Technical Document, 1996).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import optimize
from scipy.special import expit, gammaln
from scipy.signal import lfilter


@dataclass
class VolFilterResult:
    model: str
    mu: float
    sigma: np.ndarray = field(repr=False)  # forecast for each in-sample day
    resid: np.ndarray = field(repr=False)  # standardised residuals
    sigma_next: float = float("nan")
    params: dict = field(default_factory=dict)
    mean: np.ndarray | None = field(default=None, repr=False)  # conditional mean per day (None = constant mu)
    mu_next: float = float("nan")  # conditional mean forecast for the next day

    def __post_init__(self) -> None:
        if np.isnan(self.mu_next):
            self.mu_next = float(self.mu)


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
        p = 0.9995 * float(expit(x[0]))
        alpha = p * float(expit(x[1]))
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


# --------------------------------------------------------------------------- #
# AR(1)-GARCH(1,1)
# --------------------------------------------------------------------------- #
def _ar1_resid(r: np.ndarray, phi0: float, phi1: float) -> tuple[np.ndarray, np.ndarray]:
    """Conditional mean and innovation; day 0 uses the unconditional mean phi0 / (1 - phi1)."""
    mean = np.empty(r.size)
    mean[0] = phi0 / (1.0 - phi1)
    mean[1:] = phi0 + phi1 * r[:-1]
    return mean, r - mean


def _t_nll(e2: np.ndarray, s2: np.ndarray, nu: float) -> float:
    """Minus the log-likelihood of unit-variance Student-t innovations."""
    n = e2.size
    const = gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0) - 0.5 * np.log(np.pi * (nu - 2.0))
    return -float(n * const - 0.5 * np.sum(np.log(s2)) - 0.5 * (nu + 1.0) * np.sum(np.log1p(e2 / (s2 * (nu - 2.0)))))


def fit_ar1_garch11(returns: np.ndarray, dist: str = "normal") -> dict:
    """Joint (quasi-)maximum likelihood for AR(1)-GARCH(1,1).

    ``dist="normal"`` is the Gaussian QML of McNeil & Frey (2000); ``"t"``
    adds the degrees of freedom nu > 2.05 of a unit-variance Student-t.
    Start values: OLS for the AR(1) part and the constant-mean GARCH fit of its
    residuals; then Nelder-Mead on all parameters.  |phi1| is kept below 0.95
    and the persistence alpha + beta below 0.9995.
    """
    if dist not in ("normal", "t"):
        raise ValueError(f"unknown innovation distribution: {dist}")
    r = np.asarray(returns, dtype=float)
    if r.size < 50:
        raise ValueError("need at least 50 returns to fit AR(1)-GARCH(1,1)")
    x, y = r[:-1], r[1:]
    xc = x - x.mean()
    phi1_0 = float(np.clip((xc @ (y - y.mean())) / max(xc @ xc, 1e-300), -0.9, 0.9))
    phi0_0 = float(y.mean() - phi1_0 * x.mean())
    _, e0 = _ar1_resid(r, phi0_0, phi1_0)
    g0 = fit_garch11(e0)
    s2 = float(np.mean(e0 * e0))
    p0 = min(max(g0["alpha"] + g0["beta"], 0.5), 0.999)
    share0 = min(max(g0["alpha"] / p0, 1e-3), 0.999)
    scale = float(np.std(r)) or 1.0

    def unpack(z: np.ndarray):
        phi0 = phi0_0 + scale * z[0]
        phi1 = 0.95 * np.tanh(z[1])
        p = 0.9995 * float(expit(z[2]))
        alpha = p * float(expit(z[3]))
        omega = s2 * (1.0 - p) * float(np.exp(np.clip(z[4], -5.0, 5.0)))
        nu = 2.05 + float(np.exp(np.clip(z[5], -5.0, 6.0))) if dist == "t" else float("inf")
        return phi0, phi1, omega, alpha, p - alpha, nu

    def nll(z: np.ndarray) -> float:
        phi0, phi1, omega, alpha, beta, nu = unpack(z)
        _, e = _ar1_resid(r, phi0, phi1)
        e2 = e * e
        sig2 = _recursion(e2, omega, alpha, beta, s2)[:-1]
        if np.any(sig2 <= 0) or not np.all(np.isfinite(sig2)):
            return 1e300
        if dist == "t":
            return _t_nll(e2, sig2, nu)
        return 0.5 * float(np.sum(np.log(sig2) + e2 / sig2))

    z0 = [0.0, np.arctanh(phi1_0 / 0.95), np.log(p0 / (0.9995 - p0)), np.log(share0 / (1.0 - share0)),
          float(np.clip(np.log(g0["omega"] / (s2 * (1.0 - p0))), -4.0, 4.0))]
    if dist == "t":
        z0.append(np.log(8.0 - 2.05))
    res = optimize.minimize(nll, np.array(z0), method="Nelder-Mead",
                            options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 1500, "adaptive": True})
    phi0, phi1, omega, alpha, beta, nu = unpack(res.x)
    ll = float(-float(res.fun) - (0.5 * r.size * np.log(2 * np.pi) if dist == "normal" else 0.0))
    out = {"phi0": float(phi0), "phi1": float(phi1), "omega": float(omega), "alpha": float(alpha),
           "beta": float(beta), "loglik": ll, "init_var": s2, "dist": dist,
           "mu": float(phi0 / (1.0 - phi1))}
    if dist == "t":
        out["nu"] = float(nu)
    return out


def ar1_garch_filter(returns: np.ndarray, params: dict | None = None, dist: str = "normal") -> VolFilterResult:
    """Run (and, if ``params`` is None, first fit) the AR(1)-GARCH(1,1) filter."""
    r = np.asarray(returns, dtype=float)
    if params is None:
        params = fit_ar1_garch11(r, dist=dist)
    mean, e = _ar1_resid(r, params["phi0"], params["phi1"])
    s2 = _recursion(e * e, params["omega"], params["alpha"], params["beta"], params["init_var"])
    sigma = np.sqrt(s2[:-1])
    name = "ar1_garch_t" if params.get("dist") == "t" else "ar1_garch"
    return VolFilterResult(name, float(params["mu"]), sigma, e / sigma, float(np.sqrt(s2[-1])), dict(params),
                           mean=mean, mu_next=float(params["phi0"] + params["phi1"] * r[-1]))


def constant_filter(returns: np.ndarray) -> VolFilterResult:
    """No filtering: sigma = 1, residuals are the raw returns."""
    r = np.asarray(returns, dtype=float)
    return VolFilterResult("none", 0.0, np.ones(r.size), r.copy(), 1.0, {})


def vol_filter(returns: np.ndarray, model: str = "ewma", **kwargs) -> VolFilterResult:
    """Dispatch on ``model``: 'ar1_garch', 'ar1_garch_t', 'garch', 'ewma' or 'none'."""
    if model == "ewma":
        return ewma_filter(returns, **kwargs)
    if model == "garch":
        return garch_filter(returns, **kwargs)
    if model == "ar1_garch":
        return ar1_garch_filter(returns, dist="normal", **kwargs)
    if model == "ar1_garch_t":
        return ar1_garch_filter(returns, dist="t", **kwargs)
    if model == "none":
        return constant_filter(returns)
    raise ValueError(f"unknown volatility model: {model}")
