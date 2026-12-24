"""Smooth covariate model for the tail: POT with parameters that vary with an index.

Instead of cutting the uncertainty index into regimes, let the three POT
ingredients move with the standardised index x (Davison & Smith 1990, JRSS-B 52,
"Models for exceedances over high thresholds"; Coles 2001, ch. 6; smooth
versions in Chavez-Demoulin & Davison 2005, Appl. Statist. 54):

    P(L > u | x)        = expit(c0 + c1 x)                       (logistic regression)
    excess | L > u, x  ~  GPD(xi(x), beta(x)),
    xi(x)   = a0 + a1 x,        log beta(x) = b0 + b1 x.

Both parts are fitted by penalised maximum likelihood.  The penalties act on
the slopes only and are scaled as "pseudo-exceedances" so that they are
comparable with the regime shrinkage in ``pooling.py``:

    GPD:   (lam / 2) * (a1, b1) I(xi_0) (a1, b1)',     I = information of one
           exceedance for (xi, log beta) at the pooled estimate xi_0;
    rate:  (lam_rate / 2) * (1 - zeta_0) * c1^2.

lam = 0 is plain maximum likelihood, lam -> infinity removes the covariate
(the pooled POT model).  A linear index in three parameters is a strong
assumption; it is one parametric alternative to hard regimes, not a claim
about how tails depend on uncertainty.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import optimize
from scipy.special import expit

from .gpd import fit_gpd_mle, gpd_information_logscale
from .pot import gpd_es, gpd_var

_XI_RANGE = (-0.45, 0.95)


def _gpd_reg_nll(theta: np.ndarray, y: np.ndarray, x: np.ndarray, pen: np.ndarray
                 ) -> tuple[float, np.ndarray]:
    """Penalised negative log-likelihood of the GPD regression and its gradient."""
    a0, a1, b0, b1 = theta
    xi = a0 + a1 * x
    if np.any(xi < _XI_RANGE[0]) or np.any(xi > _XI_RANGE[1]):
        return 1e300, np.zeros(4)
    beta = np.exp(b0 + b1 * x)
    z = y / beta
    t = 1.0 + xi * z
    if np.any(t <= 0):
        return 1e300, np.zeros(4)
    small = np.abs(xi) < 1e-6
    xs = np.where(small, 1.0, xi)
    lt = np.log(t)
    # first-order expansion around xi = 0 keeps the value consistent with the gradient there
    ll = np.where(small, -np.log(beta) - z + xi * (0.5 * z * z - z), -np.log(beta) - (1.0 + 1.0 / xs) * lt)
    s_xi = np.where(small, 0.5 * z * z - z, lt / xs**2 - (1.0 + 1.0 / xs) * z / t)
    s_lb = -1.0 + (1.0 + xi) * z / t
    slope = np.array([a1, b1])
    val = -float(ll.sum()) + 0.5 * float(slope @ pen @ slope)
    grad = -np.array([s_xi.sum(), (s_xi * x).sum(), s_lb.sum(), (s_lb * x).sum()])
    g_pen = pen @ slope
    grad[1] += g_pen[0]
    grad[3] += g_pen[1]
    return val, grad


def _gpd_reg_hessian(theta: np.ndarray, y: np.ndarray, x: np.ndarray, pen: np.ndarray) -> np.ndarray:
    """Hessian of the penalised negative log-likelihood (analytic).

    Per observation, with z = y / beta, t = 1 + xi z and b = log beta:
        l_xixi = -2 log(t) / xi^3 + 2 z / (xi^2 t) + (1 + 1/xi) z^2 / t^2,
        l_xib  = z / t - (1 + xi) z^2 / t^2,
        l_bb   = -(1 + xi) z / t^2,
    with the xi -> 0 limits z^2 - 2 z^3 / 3, z - z^2 and -z.
    """
    a0, a1, b0, b1 = theta
    xi = a0 + a1 * x
    beta = np.exp(b0 + b1 * x)
    z = y / beta
    t = 1.0 + xi * z
    small = np.abs(xi) < 1e-4
    xs = np.where(small, 1.0, xi)
    l_xx = np.where(small, z * z - 2.0 * z**3 / 3.0,
                    -2.0 * np.log(t) / xs**3 + 2.0 * z / (xs**2 * t) + (1.0 + 1.0 / xs) * z * z / (t * t))
    l_xb = z / t - (1.0 + xi) * z * z / (t * t)
    l_bb = -(1.0 + xi) * z / (t * t)
    h = np.empty((4, 4))
    for (i, j), d2 in (((0, 0), l_xx), ((0, 2), l_xb), ((2, 2), l_bb)):
        blk = np.array([[d2.sum(), (d2 * x).sum()], [(d2 * x).sum(), (d2 * x * x).sum()]])
        h[i:i + 2, j:j + 2] = -blk
        h[j:j + 2, i:i + 2] = -blk.T
    h[np.ix_([1, 3], [1, 3])] += pen
    return h


def _newton(theta0: np.ndarray, y: np.ndarray, x: np.ndarray, pen: np.ndarray, max_iter: int = 60
            ) -> tuple[np.ndarray, float, bool]:
    """Damped Newton iterations; returns (theta, objective, converged)."""
    theta = np.asarray(theta0, dtype=float).copy()
    f, g = _gpd_reg_nll(theta, y, x, pen)
    if f >= 1e299:
        return theta, f, False
    for _ in range(max_iter):
        h = _gpd_reg_hessian(theta, y, x, pen)
        vals, vecs = np.linalg.eigh(h)
        vals = np.maximum(vals, 1e-6 * max(float(vals.max()), 1e-8))  # keep the step a descent direction
        step = -(vecs / vals) @ (vecs.T @ g)
        scale = 1.0
        for _ in range(30):
            cand = theta + scale * step
            f_new, g_new = _gpd_reg_nll(cand, y, x, pen)
            if f_new <= f + 1e-4 * scale * float(g @ step):
                break
            scale *= 0.5
        else:
            return theta, f, False
        done = abs(f - f_new) < 1e-10 * (1.0 + abs(f)) and float(np.max(np.abs(scale * step))) < 1e-7
        theta, f, g = cand, f_new, g_new
        if done or float(np.max(np.abs(g))) < 1e-7 * (1.0 + abs(f)):
            return theta, f, True
    return theta, f, False


def fit_gpd_regression(
    excess: np.ndarray, x: np.ndarray, lam: float = 0.0, start: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Penalised ML for xi(x) = a0 + a1 x, log beta(x) = b0 + b1 x.

    ``x`` should be standardised.  Returns (a0, a1, b0, b1) and the unpenalised
    log-likelihood.  ``lam = inf`` returns the constant-parameter (pooled) fit.
    """
    y = np.asarray(excess, dtype=float)
    x = np.asarray(x, dtype=float)
    base = fit_gpd_mle(y, xi_bounds=_XI_RANGE)
    theta0 = np.array([base.xi, 0.0, np.log(base.beta), 0.0])
    if np.isinf(lam):
        return theta0, base.loglik
    pen = lam * gpd_information_logscale(float(np.clip(base.xi, -0.4, 0.9)))
    best_x, best_f = theta0, _gpd_reg_nll(theta0, y, x, pen)[0]
    starts = [theta0] if start is None else [np.asarray(start, dtype=float), theta0]
    for k, x0 in enumerate(starts):
        if _gpd_reg_nll(x0, y, x, pen)[0] >= 1e299:
            continue
        th, f, ok = _newton(x0, y, x, pen)
        if not ok:  # Newton stalled (e.g. at the edge of the shape range): quasi-Newton from where it stopped
            res = optimize.minimize(_gpd_reg_nll, th, args=(y, x, pen), jac=True, method="BFGS",
                                    options={"gtol": 1e-6, "maxiter": 200})
            if res.fun < f:
                th, f = res.x, float(res.fun)
        if f < best_f - 1e-10:
            best_x, best_f = th, f
        if ok and k == 0 and start is not None:
            break  # the warm start converged; no need to try the cold start
    slope = best_x[[1, 3]]
    return best_x, -(best_f - 0.5 * float(slope @ pen @ slope))


def fit_rate_logit(exceed: np.ndarray, x: np.ndarray, lam: float = 0.0) -> np.ndarray:
    """Ridge-penalised logistic regression of the exceedance indicator on x: (c0, c1).

    Newton-Raphson; the penalty (lam / 2)(1 - zeta_0) c1^2 is worth ``lam``
    pseudo-exceedances saying "the slope is zero".  ``lam = inf`` gives the
    constant rate.
    """
    e = np.asarray(exceed, dtype=float)
    x = np.asarray(x, dtype=float)
    zeta0 = float(np.clip(e.mean(), 1e-6, 1.0 - 1e-6))
    c = np.array([np.log(zeta0 / (1.0 - zeta0)), 0.0])
    if np.isinf(lam):
        return c
    k = lam * (1.0 - zeta0)
    X = np.column_stack([np.ones_like(x), x])
    for _ in range(50):
        p = expit(X @ c)
        grad = X.T @ (e - p) - np.array([0.0, k * c[1]])
        hess = (X * (p * (1.0 - p))[:, None]).T @ X + np.diag([0.0, k])
        step = np.linalg.solve(hess, grad)
        c = c + step
        if np.max(np.abs(step)) < 1e-9:
            break
    return c


@dataclass
class SmoothTail:
    """Fitted covariate POT model; ``x`` arguments are on the raw covariate scale."""

    threshold: float
    coef_gpd: np.ndarray  # (a0, a1, b0, b1)
    coef_rate: np.ndarray  # (c0, c1)
    x_mean: float
    x_sd: float
    x_range: tuple[float, float]  # standardised range seen in training; predictions clip to it
    n: int
    n_exc: int
    lam_gpd: float
    lam_rate: float
    loglik: float
    cov_gpd: np.ndarray | None = field(default=None, repr=False)
    cov_rate: np.ndarray | None = field(default=None, repr=False)

    def standardise(self, x) -> np.ndarray:
        xs = (np.asarray(x, dtype=float) - self.x_mean) / self.x_sd
        return np.clip(xs, self.x_range[0], self.x_range[1])

    def params(self, x) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(zeta, xi, beta) at covariate value(s) ``x``."""
        xs = self.standardise(x)
        return _params(self.coef_gpd, self.coef_rate, xs)

    def var(self, q: float, x):
        zeta, xi, beta = self.params(x)
        return _vec(gpd_var, q, self.threshold, xi, beta, zeta)

    def es(self, q: float, x):
        zeta, xi, beta = self.params(x)
        return _vec(gpd_es, q, self.threshold, xi, beta, zeta)

    def interval(self, q: float, x: float, level: float = 0.95, n_draws: int = 4000,
                 seed: int | None = 0) -> dict[str, tuple[float, float]]:
        """Approximate intervals for xi(x), VaR_q(x), ES_q(x) by sampling the coefficients.

        Coefficients are drawn from normals centred at the estimates with the
        inverse (penalised) observed information as covariance.  Conditional on
        the penalty weights and the threshold; the model form is not in doubt
        here, which it should be.
        """
        if self.cov_gpd is None or self.cov_rate is None:
            raise ValueError("fit with compute_cov=True to get intervals")
        rng = np.random.default_rng(seed)
        g = rng.multivariate_normal(self.coef_gpd, self.cov_gpd, size=n_draws)
        c = rng.multivariate_normal(self.coef_rate, self.cov_rate, size=n_draws)
        xs = float(self.standardise(x))
        xi = np.clip(g[:, 0] + g[:, 1] * xs, -0.5, 2.0)
        beta = np.exp(g[:, 2] + g[:, 3] * xs)
        zeta = expit(c[:, 0] + c[:, 1] * xs)
        var = _vec(gpd_var, q, self.threshold, xi, beta, zeta)
        es = _vec(gpd_es, q, self.threshold, xi, beta, zeta)
        lo, hi = (1.0 - level) / 2.0, 1.0 - (1.0 - level) / 2.0
        return {"xi": (float(np.quantile(xi, lo)), float(np.quantile(xi, hi))),
                "var": (float(np.quantile(var, lo)), float(np.quantile(var, hi))),
                "es": (float(np.quantile(es, lo)), float(np.quantile(es, hi)))}


def _params(coef_gpd: np.ndarray, coef_rate: np.ndarray, xs: np.ndarray):
    xi = np.clip(coef_gpd[0] + coef_gpd[1] * xs, _XI_RANGE[0], _XI_RANGE[1])
    beta = np.exp(coef_gpd[2] + coef_gpd[3] * xs)
    zeta = expit(coef_rate[0] + coef_rate[1] * xs)
    return zeta, xi, beta


def _vec(fn, q: float, u: float, xi, beta, zeta):
    """Apply a scalar-parameter POT formula element-wise over parameter arrays."""
    xi, beta, zeta = np.broadcast_arrays(np.asarray(xi, float), np.asarray(beta, float), np.asarray(zeta, float))
    out = np.array([fn(q, u, float(a), float(b), float(c)) for a, b, c in zip(xi.ravel(), beta.ravel(), zeta.ravel())])
    out = out.reshape(xi.shape)
    return float(out) if out.ndim == 0 else out


def _num_hessian(f, x: np.ndarray, rel: float = 1e-4) -> np.ndarray:
    """Hessian from central differences of an analytic gradient."""
    n = x.size
    h = np.empty((n, n))
    for i in range(n):
        step = rel * max(1.0, abs(x[i]))
        up, dn = x.copy(), x.copy()
        up[i] += step
        dn[i] -= step
        h[i] = (f(up) - f(dn)) / (2.0 * step)
    return 0.5 * (h + h.T)


def fit_smooth_tail(
    losses: np.ndarray, covariate: np.ndarray, threshold: float, lam_gpd: float = 0.0,
    lam_rate: float = 0.0, compute_cov: bool = False,
) -> SmoothTail:
    """Fit the covariate POT model above a fixed threshold (module docstring)."""
    loss = np.asarray(losses, dtype=float)
    cov = np.asarray(covariate, dtype=float)
    ok = np.isfinite(loss) & np.isfinite(cov)
    loss, cov = loss[ok], cov[ok]
    mean, sd = float(cov.mean()), float(cov.std())
    if not sd > 0:
        raise ValueError("the covariate does not vary")
    xs = (cov - mean) / sd
    exceed = loss > threshold
    if exceed.sum() < 10:
        raise ValueError(f"only {int(exceed.sum())} exceedances above the threshold")
    y, xe = loss[exceed] - threshold, xs[exceed]
    coef, ll = fit_gpd_regression(y, xe, lam_gpd)
    c = fit_rate_logit(exceed, xs, lam_rate)
    out = SmoothTail(threshold=float(threshold), coef_gpd=coef, coef_rate=c, x_mean=mean, x_sd=sd,
                     x_range=(float(xs.min()), float(xs.max())), n=int(loss.size), n_exc=int(exceed.sum()),
                     lam_gpd=float(lam_gpd), lam_rate=float(lam_rate), loglik=float(ll))
    if compute_cov:
        base_xi = float(np.clip(fit_gpd_mle(y, xi_bounds=_XI_RANGE).xi, -0.4, 0.9))
        if np.isinf(lam_gpd):
            cov4 = np.zeros((4, 4))
            cov4[np.ix_([0, 2], [0, 2])] = np.linalg.inv(gpd_information_logscale(base_xi) * y.size)
        else:
            pen = lam_gpd * gpd_information_logscale(base_xi)
            hess = _num_hessian(lambda th: _gpd_reg_nll(th, y, xe, pen)[1], coef)
            cov4 = _safe_inverse(hess)
        zeta0 = float(exceed.mean())
        p = expit(c[0] + c[1] * xs)
        X = np.column_stack([np.ones_like(xs), xs])
        k = 1e12 if np.isinf(lam_rate) else lam_rate * (1.0 - zeta0)
        out.cov_gpd = cov4
        out.cov_rate = _safe_inverse((X * (p * (1.0 - p))[:, None]).T @ X + np.diag([0.0, k]))
    return out


def _safe_inverse(h: np.ndarray) -> np.ndarray:
    """Inverse of a symmetric matrix with eigenvalues floored at a small positive value."""
    vals, vecs = np.linalg.eigh(0.5 * (h + h.T))
    vals = np.maximum(vals, 1e-8 * max(float(vals.max()), 1e-12))
    return (vecs / vals) @ vecs.T
