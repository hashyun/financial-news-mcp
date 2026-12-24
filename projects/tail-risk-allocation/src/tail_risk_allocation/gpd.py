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
    med = float(np.median(y))
    small = min(m, med) if med > 0 else m  # the mean alone is a poor scale guide under very heavy tails
    lo = max(-xi * float(y.max()), 0.0) * (1.0 + 1e-9) + small * 1e-8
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

    One-dimensional profile likelihood in theta = xi / beta (Davison 1984;
    Grimshaw 1993, Technometrics 35(2)): for fixed theta the maximising shape
    is xi(theta) = mean(log(1 + theta y)), so

        l_p(theta) = -n [ log(xi(theta) / theta) + xi(theta) + 1 ].

    The search itself is ``fit_gpd_mle_batch`` with one row (grid, then
    golden-section), so single fits and bootstrap fits share one code path; no
    starting value is needed.  The shape is restricted to ``xi_bounds``; the
    lower default -1/2 is where the usual asymptotic theory stops holding
    (Smith 1985).  If the optimum sits on a bound, ``at_bound`` is set.
    ``fit_gpd_mle_reference`` is an independent implementation (grid, then
    Brent) that the test suite compares against.
    """
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    n = y.size
    if n < 5:
        raise ValueError(f"need at least 5 excesses for a GPD fit, got {n}")
    if np.any(y < 0):
        raise ValueError("excesses must be non-negative")
    if not float(y.mean()) > 0:
        raise ValueError("excesses are all zero")
    xi_b, beta_b = fit_gpd_mle_batch(y[None, :], xi_bounds)
    xi, beta = float(xi_b[0]), float(beta_b[0])
    at_bound = bool(min(abs(xi - xi_bounds[0]), abs(xi - xi_bounds[1])) < 1e-9)
    return GPDFit(xi=xi, beta=beta, loglik=gpd_loglik(y, xi, beta), n=n,
                  cov=gpd_asymptotic_cov(max(xi, -0.49), beta, n), method="mle", at_bound=at_bound)


def fit_gpd_mle_reference(
    y: np.ndarray, xi_bounds: tuple[float, float] = (-0.5, 2.0)
) -> GPDFit:
    """Independent maximum-likelihood GPD fit used to cross-check ``fit_gpd_mle``.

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
    if not float(y.mean()) > 0:
        raise ValueError("excesses are all zero")
    # Scale by a robust location (the exponential median is beta log 2) rather than the mean:
    # with a very heavy tail one observation can dominate the mean and push theta off the grid.
    m = float(np.median(y)) / np.log(2.0)
    if not m > 0:
        m = float(y.mean())
    ys = y / m
    ymax = float(ys.max())
    exp_obj = float(np.log(ys.mean())) + 1.0  # objective of the exponential fit (theta = 0)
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
    obj = np.insert(obj, 30, exp_obj if xi_lo <= 0.0 <= xi_hi else np.inf)
    xi_g = np.insert(xi_g, 30, 0.0)

    def neg(theta: float) -> float:
        if abs(theta) < 1e-10:
            return exp_obj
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
        beta_s = float(ys.mean()) if abs(theta) < 1e-10 else xi / theta
    else:  # no grid point inside the bounds
        xi, beta_s = xi_lo, 1.0

    # The constrained optimum may sit on a shape bound (and need not be next to the best interior
    # grid point), so whenever the unconstrained profile leaves the bounds the fixed-shape fit at
    # that bound is compared too.
    at_bound = False
    for bound, reachable in ((xi_lo, xi_g[0] < xi_lo), (xi_hi, xi_g[-1] > xi_hi)):
        if reachable or not np.isfinite(val):
            b_fix, ll_fix = fit_gpd_fixed_xi(ys, bound)
            if not np.isfinite(val) or -ll_fix / n < val - 1e-12:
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


# --------------------------------------------------------------------------- #
# scores and information
# --------------------------------------------------------------------------- #
def gpd_scores(y: np.ndarray, xi: float, beta: float) -> np.ndarray:
    """Per-observation score vector (d/dxi, d/dbeta) of the GPD log density, shape (n, 2).

    With z = y / beta and t = 1 + xi z:
        dl/dxi   = log(t) / xi^2 - (1 + 1/xi) z / t,
        dl/dbeta = (-1 + (1 + xi) z / t) / beta,
    and the xi -> 0 limits z^2/2 - z and (z - 1) / beta.
    """
    y = np.asarray(y, dtype=float)
    z = y / beta
    if abs(xi) < 1e-6:
        return np.column_stack([0.5 * z * z - z, (z - 1.0) / beta])
    t = 1.0 + xi * z
    return np.column_stack([np.log(t) / xi**2 - (1.0 + 1.0 / xi) * z / t,
                            (-1.0 + (1.0 + xi) * z / t) / beta])


def gpd_information(xi: float, beta: float) -> np.ndarray:
    """Expected Fisher information of one GPD observation for (xi, beta), xi > -1/2.

    I = [[2 / ((1+xi)(1+2xi)),      1 / (beta (1+xi)(1+2xi))],
         [1 / (beta (1+xi)(1+2xi)), 1 / (beta^2 (1+2xi))]],
    the inverse of the covariance in ``gpd_asymptotic_cov`` with n = 1 (Smith 1987).
    """
    a, b = 1.0 + xi, 1.0 + 2.0 * xi
    return np.array([[2.0 / (a * b), 1.0 / (beta * a * b)], [1.0 / (beta * a * b), 1.0 / (beta * beta * b)]])


def gpd_information_logscale(xi: float) -> np.ndarray:
    """Expected information of one observation for (xi, log beta); free of beta."""
    a, b = 1.0 + xi, 1.0 + 2.0 * xi
    return np.array([[2.0 / (a * b), 1.0 / (a * b)], [1.0 / (a * b), 1.0 / b]])


# --------------------------------------------------------------------------- #
# batched maximum likelihood (for bootstrap loops)
# --------------------------------------------------------------------------- #
_NEG_FRAC = np.array([1.0, 0.97, 0.9, 0.8, 0.65, 0.5, 0.36, 0.24, 0.14, 0.07, 0.02])
_POS_GRID = np.logspace(-3.0, 5.0, 40)


def _profile_objective(ys: np.ndarray, theta: np.ndarray, xi_lo: float, xi_hi: float,
                       log_mean: np.ndarray, wn: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Minus the profile log-likelihood per observation at theta = xi / beta, row-wise.

    ``ys`` is (B, n), ``theta`` is (B,) or (B, G), ``log_mean`` (B,) the log of
    each row mean (the exponential fit at theta = 0 has value log(mean) + 1).  For a
    given theta the likelihood is maximised over xi at xi(theta) = mean log(1 +
    theta y) (Grimshaw 1993); if that falls outside [xi_lo, xi_hi] the
    constrained maximiser is the nearer bound because the likelihood is
    unimodal in xi for fixed theta.  ``wn`` (B, n), if given, are observation
    weights normalised to sum to one in each row (weighted likelihood).
    Returns (objective, xi).
    """
    if theta.ndim == 1:
        lg = np.log1p(theta[:, None] * ys)
        s = lg.mean(axis=1) if wn is None else np.sum(lg * wn, axis=1)
    else:
        lg = np.log1p(theta[:, :, None] * ys[:, None, :])
        s = lg.mean(axis=2) if wn is None else np.sum(lg * wn[:, None, :], axis=2)
    zero = np.abs(theta) < 1e-9
    xi = np.clip(s, xi_lo, xi_hi)
    xi = np.where(zero | (np.abs(xi) < 1e-12), 1.0, xi)
    th = np.where(zero, 1.0, theta)
    with np.errstate(invalid="ignore", divide="ignore"):
        obj = np.log(xi / th) + (1.0 + 1.0 / xi) * np.where(zero, 0.0, s)
    obj = np.where(zero, (log_mean[:, None] if theta.ndim == 2 else log_mean) + 1.0, obj)
    obj = np.where(np.isfinite(obj), obj, np.inf)
    return obj, np.where(zero, 0.0, xi)


def fit_gpd_mle_batch(
    samples: np.ndarray, xi_bounds: tuple[float, float] = (-0.5, 2.0), max_cells: int = 3_000_000,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """GPD maximum likelihood for every row of ``samples`` (B, n) at once.

    With ``weights`` (B, n; non-negative, not all zero in a row) each row
    maximises the weighted log-likelihood sum_i w_i log g(y_i; xi, beta); the
    profile argument is unchanged with means replaced by weighted means.

    Same profile likelihood as ``fit_gpd_mle`` (theta = xi / beta), searched on
    a per-row grid and refined by a vectorised golden-section search.  Meant
    for bootstrap loops where thousands of fits are needed; ``fit_gpd_mle`` is
    the reference implementation and the tests check the two agree.  Returns
    (xi, beta), each of shape (B,).
    """
    y = np.asarray(samples, dtype=float)
    if y.ndim != 2:
        raise ValueError("samples must be a 2-D array (replicates x observations)")
    n_rep, n = y.shape
    wn_all = None
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        if w.shape != y.shape or np.any(w < 0) or np.any(w.sum(axis=1) <= 0):
            raise ValueError("weights must be non-negative, match samples, and not vanish in any row")
        wn_all = w / w.sum(axis=1, keepdims=True)
    xi_lo, xi_hi = xi_bounds
    xi_out = np.empty(n_rep)
    beta_out = np.empty(n_rep)
    n_grid = _NEG_FRAC.size + 1 + _POS_GRID.size
    rows_per_chunk = max(1, int(max_cells // (n_grid * n)))
    gr = (np.sqrt(5.0) - 1.0) / 2.0
    for start in range(0, n_rep, rows_per_chunk):
        sl = slice(start, min(start + rows_per_chunk, n_rep))
        # scale by a robust location so that beta is O(1) even when the mean is dominated by one point
        wn = None if wn_all is None else wn_all[sl]
        m = np.median(y[sl], axis=1) / np.log(2.0)
        m = np.where(m > 0, m, y[sl].mean(axis=1))
        ys = y[sl] / m[:, None]
        b = ys.shape[0]
        lm = np.log(ys.mean(axis=1) if wn is None else np.sum(ys * wn, axis=1))
        if wn is not None:
            ys = np.where(wn > 0, ys, 0.0)  # points without weight must not restrict the support
        th_min = -(1.0 - 1e-9) / ys.max(axis=1)
        grid = np.concatenate([th_min[:, None] * _NEG_FRAC[None, :], np.zeros((b, 1)),
                               np.broadcast_to(_POS_GRID, (b, _POS_GRID.size))], axis=1)
        obj, _ = _profile_objective(ys, grid, xi_lo, xi_hi, lm, wn)
        k = np.argmin(obj, axis=1)
        rows = np.arange(b)
        best_th, best_obj = grid[rows, k], obj[rows, k]
        lo = grid[rows, np.maximum(k - 1, 0)]
        hi = grid[rows, np.minimum(k + 1, n_grid - 1)]
        c = hi - gr * (hi - lo)
        d = lo + gr * (hi - lo)
        fc, _ = _profile_objective(ys, c, xi_lo, xi_hi, lm, wn)
        fd, _ = _profile_objective(ys, d, xi_lo, xi_hi, lm, wn)
        for _ in range(26):
            left = fc < fd
            hi = np.where(left, d, hi)
            lo = np.where(left, lo, c)
            c_new = np.where(left, hi - gr * (hi - lo), d)
            d_new = np.where(left, c, lo + gr * (hi - lo))
            x_new = np.where(left, c_new, d_new)
            f_new, _ = _profile_objective(ys, x_new, xi_lo, xi_hi, lm, wn)
            fc, fd = np.where(left, f_new, fd), np.where(left, fc, f_new)
            c, d = c_new, d_new
        th_ref = np.where(fc < fd, c, d)
        f_ref = np.minimum(fc, fd)
        theta = np.where(f_ref < best_obj, th_ref, best_th)
        _, xi = _profile_objective(ys, theta, xi_lo, xi_hi, lm, wn)
        zero = np.abs(theta) < 1e-9
        beta_s = np.where(zero, np.exp(lm), xi / np.where(zero, 1.0, theta))
        xi_out[sl] = xi
        beta_out[sl] = beta_s * m
    return xi_out, beta_out


def gpd_loglik_rows(samples: np.ndarray, xi: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Log-likelihood of each row of ``samples`` (B, n) under its own (xi[b], beta[b])."""
    y = np.atleast_2d(np.asarray(samples, dtype=float))
    xi = np.atleast_1d(np.asarray(xi, dtype=float))[:, None]
    beta = np.atleast_1d(np.asarray(beta, dtype=float))[:, None]
    small = np.abs(xi) < 1e-9
    xs = np.where(small, 1.0, xi)
    t = 1.0 + xs * y / beta
    with np.errstate(invalid="ignore", divide="ignore"):
        ll = np.where(small, -np.log(beta) - y / beta,
                      np.where(t > 0, -np.log(beta) - (1.0 + 1.0 / xs) * np.log(np.where(t > 0, t, 1.0)), -np.inf))
    return ll.sum(axis=1)


# --------------------------------------------------------------------------- #
# goodness of fit: Anderson-Darling and Cramer-von Mises
# --------------------------------------------------------------------------- #
def gpd_ad_cvm(samples: np.ndarray, xi: np.ndarray, beta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Anderson-Darling A^2 and Cramer-von Mises W^2 of each row against GPD(xi, beta).

    With z_(1) <= ... <= z_(n) the fitted distribution function at the order
    statistics (D'Agostino & Stephens 1986, ch. 4; used for the GPD by
    Choulakian & Stephens 2001, Technometrics 43):

        A^2 = -n - (1/n) sum_i (2i - 1) [log z_(i) + log(1 - z_(n+1-i))],
        W^2 = sum_i (z_(i) - (2i - 1) / (2n))^2 + 1 / (12 n).
    """
    y = np.sort(np.atleast_2d(np.asarray(samples, dtype=float)), axis=1)
    xi = np.atleast_1d(np.asarray(xi, dtype=float))[:, None]
    beta = np.atleast_1d(np.asarray(beta, dtype=float))[:, None]
    n = y.shape[1]
    small = np.abs(xi) < 1e-9
    xs = np.where(small, 1.0, xi)
    t = np.maximum(1.0 + xs * y / beta, 1e-300)
    log_sf = np.where(small, -y / beta, -np.log(t) / xs)
    log_sf = np.minimum(log_sf, -1e-300)
    z = -np.expm1(log_sf)
    log_z = np.log(np.maximum(z, 1e-300))
    log_sf = np.maximum(log_sf, np.log(1e-300))
    i = np.arange(1, n + 1)
    a2 = -n - np.sum((2 * i - 1) * (log_z + log_sf[:, ::-1]), axis=1) / n
    w2 = np.sum((z - (2 * i - 1) / (2.0 * n)) ** 2, axis=1) + 1.0 / (12.0 * n)
    return a2, w2


@dataclass(frozen=True)
class GPDGof:
    """Goodness-of-fit test of a GPD with estimated parameters."""

    xi: float
    beta: float
    n: int
    ad: float
    cvm: float
    p_ad: float
    p_cvm: float
    n_boot: int


def gpd_gof_test(
    excesses: np.ndarray,
    n_boot: int = 200,
    rng: np.random.Generator | None = None,
    xi_bounds: tuple[float, float] = (-0.5, 2.0),
) -> GPDGof:
    """Anderson-Darling / Cramer-von Mises test that ``excesses`` follow a GPD.

    Both parameters are estimated, so the statistics do not have their
    known-parameter distributions.  The p-values come from a parametric
    bootstrap (Stute, Gonzalez Manteiga & Presedo Quindimil 1993, Metrika 40):
    simulate ``n_boot`` samples of the same size from the fitted GPD, refit,
    recompute the statistic, and report (1 + #{T* >= T}) / (n_boot + 1).  The
    GPD is a scale family and the MLE is scale-equivariant, so the bootstrap
    distribution depends on the data only through (xi_hat, n); Choulakian &
    Stephens (2001) tabulate its large-sample limit as a function of xi.  The
    bootstrap is used instead of their table to avoid interpolation and to
    get the finite-n distribution.
    """
    y = np.asarray(excesses, dtype=float)
    y = y[np.isfinite(y)]
    n = y.size
    if n < 5:
        raise ValueError(f"need at least 5 excesses, got {n}")
    rng = np.random.default_rng() if rng is None else rng
    xi_hat, beta_hat = fit_gpd_mle_batch(y[None, :], xi_bounds)
    a2, w2 = gpd_ad_cvm(y[None, :], xi_hat, beta_hat)
    sims = gpd_ppf(rng.uniform(size=(n_boot, n)), float(xi_hat[0]), 1.0)
    xi_b, beta_b = fit_gpd_mle_batch(sims, xi_bounds)
    a2_b, w2_b = gpd_ad_cvm(sims, xi_b, beta_b)
    return GPDGof(
        xi=float(xi_hat[0]), beta=float(beta_hat[0]), n=n, ad=float(a2[0]), cvm=float(w2[0]),
        p_ad=float((1 + np.sum(a2_b >= a2[0])) / (n_boot + 1)),
        p_cvm=float((1 + np.sum(w2_b >= w2[0])) / (n_boot + 1)),
        n_boot=n_boot,
    )
