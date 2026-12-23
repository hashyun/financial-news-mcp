"""Generalised Pareto distribution (GPD): density, simulation, estimation.

Parametrisation (Coles 2001, Section 4.2; McNeil, Frey & Embrechts 2005, Section 7.2.1):

    G(y; xi, beta) = 1 - (1 + xi * y / beta) ** (-1 / xi),   y >= 0, beta > 0,

with support y <= -beta / xi when xi < 0 and the exponential limit at xi = 0.
``xi`` is the shape (tail index), ``beta`` the scale.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize

_XI_ZERO = 1e-9


# --------------------------------------------------------------------------- #
# distribution functions
# --------------------------------------------------------------------------- #
def gpd_logpdf(y: np.ndarray, xi: float, beta: float) -> np.ndarray:
    """Log density of the GPD at ``y`` (``-inf`` outside the support)."""
    y = np.asarray(y, dtype=float)
    if not beta > 0:
        return np.full(y.shape, -np.inf)
    z = y / beta
    if abs(xi) < _XI_ZERO:
        out = -np.log(beta) - z
    else:
        t = 1.0 + xi * z
        ok = t > 0
        out = np.full(y.shape, -np.inf)
        out[ok] = -np.log(beta) - (1.0 + 1.0 / xi) * np.log(t[ok])
    return np.where(y >= 0, out, -np.inf)


def gpd_loglik(y: np.ndarray, xi: float, beta: float) -> float:
    """Sum of GPD log densities; ``-inf`` if any point is outside the support."""
    return float(np.sum(gpd_logpdf(y, xi, beta)))


def gpd_sf(y: np.ndarray, xi: float, beta: float) -> np.ndarray:
    """Survival function 1 - G(y)."""
    y = np.maximum(np.asarray(y, dtype=float), 0.0)
    if abs(xi) < _XI_ZERO:
        return np.exp(-y / beta)
    t = np.maximum(1.0 + xi * y / beta, 0.0)
    with np.errstate(divide="ignore"):
        return t ** (-1.0 / xi)


def gpd_cdf(y: np.ndarray, xi: float, beta: float) -> np.ndarray:
    """Distribution function G(y)."""
    return 1.0 - gpd_sf(y, xi, beta)


def gpd_ppf(p: np.ndarray, xi: float, beta: float) -> np.ndarray:
    """Quantile function G^{-1}(p)."""
    p = np.asarray(p, dtype=float)
    if abs(xi) < _XI_ZERO:
        return -beta * np.log1p(-p)
    return beta / xi * ((1.0 - p) ** (-xi) - 1.0)


def gpd_rvs(
    xi: float, beta: float, size: int, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Draw GPD variates by inversion."""
    rng = np.random.default_rng() if rng is None else rng
    return gpd_ppf(rng.uniform(size=size), xi, beta)


# --------------------------------------------------------------------------- #
# estimation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GPDFit:
    """Fitted GPD. ``cov`` is the asymptotic covariance of (xi, beta)."""

    xi: float
    beta: float
    loglik: float
    n: int
    cov: np.ndarray
    method: str = "mle"
    at_bound: bool = False

    @property
    def xi_se(self) -> float:
        return float(np.sqrt(self.cov[0, 0]))

    @property
    def beta_se(self) -> float:
        return float(np.sqrt(self.cov[1, 1]))


def gpd_asymptotic_cov(xi: float, beta: float, n: int) -> np.ndarray:
    """Inverse expected information of the GPD MLE, valid for xi > -1/2.

    Var(xi) = (1+xi)^2 / n, Var(beta) = 2 (1+xi) beta^2 / n,
    Cov(xi, beta) = -(1+xi) beta / n.
    Source: Smith (1987), Ann. Statist. 15; Embrechts, Klueppelberg & Mikosch
    (1997), Section 6.5.
    """
    a = 1.0 + xi
    return np.array([[a * a, -a * beta], [-a * beta, 2.0 * a * beta * beta]]) / n


def fit_gpd_pwm(y: np.ndarray) -> tuple[float, float]:
    """Probability-weighted-moments estimator of (xi, beta).

    Hosking & Wallis (1987), Technometrics 29(3), with plotting positions
    p_i = (i - 0.35) / n.  In their notation k = -xi:
        xi = 2 - a0 / (a0 - 2 a1),   beta = 2 a0 a1 / (a0 - 2 a1),
    where a0 = E[Y], a1 = E[Y (1 - G(Y))].  Requires xi < 1.
    """
    y = np.sort(np.asarray(y, dtype=float))
    n = y.size
    if n < 3:
        raise ValueError("need at least 3 excesses for PWM")
    p = (np.arange(1, n + 1) - 0.35) / n
    a0 = y.mean()
    a1 = np.mean(y * (1.0 - p))
    denom = a0 - 2.0 * a1
    if denom <= 0:
        return 0.0, float(a0)
    return float(2.0 - a0 / denom), float(2.0 * a0 * a1 / denom)


def fit_gpd_fixed_xi(y: np.ndarray, xi: float) -> tuple[float, float]:
    """Maximise the GPD likelihood over beta for a fixed shape. Returns (beta, loglik)."""
    y = np.asarray(y, dtype=float)
    m = float(y.mean())
    if abs(xi) < _XI_ZERO:
        return m, gpd_loglik(y, 0.0, m)
    lo = max(-xi * float(y.max()), 0.0) * (1.0 + 1e-9) + m * 1e-8
    hi = max(m * 1e4, lo * 10.0)

    def neg(log_beta: float) -> float:
        val = gpd_loglik(y, xi, float(np.exp(log_beta)))
        return -val if np.isfinite(val) else 1e300

    res = optimize.minimize_scalar(
        neg, bounds=(np.log(lo), np.log(hi)), method="bounded", options={"xatol": 1e-10}
    )
    beta = float(np.exp(res.x))
    return beta, -float(res.fun)


def fit_gpd_mle(
    y: np.ndarray, xi_bounds: tuple[float, float] = (-0.5, 2.0)
) -> GPDFit:
    """Maximum-likelihood GPD fit to excesses ``y`` (all >= 0).

    Uses the one-dimensional profile likelihood in theta = xi / beta
    (Davison 1984; Grimshaw 1993, Technometrics 35(2)): for fixed theta the
    maximising shape is xi(theta) = mean(log(1 + theta y)), so

        l_p(theta) = -n [ log(xi(theta) / theta) + xi(theta) + 1 ].

    The profile is evaluated on a grid and refined with Brent's method, which is
    slower than Newton steps but does not depend on a starting value.  The shape
    is restricted to ``xi_bounds``; the lower default -1/2 is where the usual
    asymptotic theory stops holding (Smith 1985).  If the optimum sits on a
    bound, the scale is re-maximised with the shape fixed there and
    ``at_bound`` is set.
    """
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    n = y.size
    if n < 5:
        raise ValueError(f"need at least 5 excesses for a GPD fit, got {n}")
    if np.any(y < 0):
        raise ValueError("excesses must be non-negative")
    m = float(y.mean())
    if not m > 0:
        raise ValueError("excesses are all zero")
    ys = y / m
    ymax = float(ys.max())
    xi_lo, xi_hi = xi_bounds

    # grid over theta; xi(theta) is increasing, so the shape bounds cut out an interval
    th_min = -(1.0 - 1e-9) / ymax
    grid = np.concatenate([np.linspace(th_min, 0.0, 31)[:-1], np.logspace(-4, 6, 100)])
    xi_g = np.log1p(np.outer(grid, ys)).sum(axis=1) / n
    with np.errstate(invalid="ignore", divide="ignore"):
        obj = np.log(xi_g / grid) + xi_g + 1.0  # minus profile loglik per observation
    feasible = (xi_g >= xi_lo) & (xi_g <= xi_hi) & np.isfinite(obj)
    obj = np.where(feasible, obj, np.inf)
    # exponential case theta = 0: xi = 0, beta = mean -> objective 1 in scaled units
    grid = np.insert(grid, 30, 0.0)
    obj = np.insert(obj, 30, 1.0 if xi_lo <= 0.0 <= xi_hi else np.inf)
    xi_g = np.insert(xi_g, 30, 0.0)

    def neg(theta: float) -> float:
        if abs(theta) < 1e-10:
            return 1.0
        xi_t = float(np.log1p(theta * ys).sum()) / n
        if not (xi_lo <= xi_t <= xi_hi):
            return 1e300
        ratio = xi_t / theta
        if not ratio > 0:
            return 1e300
        return float(np.log(ratio) + xi_t + 1.0)

    k = int(np.argmin(obj))
    theta, val = float(grid[k]), float(obj[k])
    if np.isfinite(val):
        a, b = grid[max(k - 1, 0)], grid[min(k + 1, grid.size - 1)]
        res = optimize.minimize_scalar(
            neg, bounds=(a, b), method="bounded", options={"xatol": 1e-10 * max(1.0, abs(b))}
        )
        if res.fun < val:
            theta, val = float(res.x), float(res.fun)
        xi = 0.0 if abs(theta) < 1e-10 else float(np.log1p(theta * ys).sum()) / n
        beta_s = 1.0 if abs(theta) < 1e-10 else xi / theta
    else:  # no grid point inside the bounds
        xi, beta_s = xi_lo, 1.0

    # an optimum next to an excluded grid point may really sit on the bound
    at_bound = False
    lo_edge = k == 0 or not np.isfinite(obj[k - 1])
    hi_edge = k == grid.size - 1 or not np.isfinite(obj[k + 1])
    for edge, bound, reachable in (
        (lo_edge, xi_lo, xi_g[0] < xi_lo),
        (hi_edge, xi_hi, xi_g[-1] > xi_hi),
    ):
        if (edge and reachable) or not np.isfinite(val):
            b_fix, ll_fix = fit_gpd_fixed_xi(ys, bound)
            if not np.isfinite(val) or -ll_fix / n < val:
                xi, beta_s, val, at_bound = bound, b_fix, -ll_fix / n, True
    beta = beta_s * m
    ll = gpd_loglik(y, xi, beta)
    return GPDFit(
        xi=float(xi),
        beta=float(beta),
        loglik=ll,
        n=n,
        cov=gpd_asymptotic_cov(max(xi, -0.49), beta, n),
        method="mle",
        at_bound=at_bound,
    )
