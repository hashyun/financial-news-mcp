"""Peaks-over-threshold tail estimator: VaR, ES and their confidence intervals.

Convention: inputs are *losses* (positive = bad), so the tail of interest is the
upper tail.  For returns pass ``-returns``.

Tail estimator (McNeil, Frey & Embrechts 2005, Section 7.2.3; Smith 1987).  With threshold u, N_u exceedances among n observations and
zeta = N_u / n:

    P(X > x) = zeta * (1 + xi (x - u) / beta) ** (-1 / xi),            x >= u
    VaR_q    = u + (beta / xi) * (((1 - q) / zeta) ** (-xi) - 1),      q >= 1 - zeta
    ES_q     = VaR_q / (1 - xi) + (beta - xi u) / (1 - xi),            xi < 1
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy import optimize, stats

from .decluster import cluster_ids, runs_decluster
from .gpd import GPDFit, _XI_ZERO, fit_gpd_mle


# --------------------------------------------------------------------------- #
# closed forms
# --------------------------------------------------------------------------- #
def gpd_var(q, u: float, xi: float, beta: float, zeta: float):
    """Tail quantile from the POT estimator. ``q`` may be an array."""
    q = np.asarray(q, dtype=float)
    c = (1.0 - q) / zeta
    if abs(xi) < _XI_ZERO:
        out = u - beta * np.log(c)
    else:
        out = u + beta / xi * (c ** (-xi) - 1.0)
    # POT 추정량은 임계값 위에서만 성립한다. 초과확률 zeta 가 1-q 보다 작으면(수준 q 가 임계값 아래)
    # 식이 임계값 아래로 외삽돼 틀린 값이 조용히 나온다 (독립 검수 2026-12). 그 경우 NaN 을 돌려준다.
    out = np.where(c > 1.0, np.nan, out)
    return float(out) if out.ndim == 0 else out


def gpd_es(q, u: float, xi: float, beta: float, zeta: float):
    """Expected shortfall from the POT estimator; ``inf`` when xi >= 1."""
    v = np.asarray(gpd_var(q, u, xi, beta, zeta), dtype=float)
    if xi >= 1.0:
        out = np.full(v.shape, np.inf)
    else:
        out = v / (1.0 - xi) + (beta - xi * u) / (1.0 - xi)
    return float(out) if out.ndim == 0 else out


# --------------------------------------------------------------------------- #
# fitted tail
# --------------------------------------------------------------------------- #
@dataclass
class TailFit:
    """POT fit of one loss series.

    ``n`` and ``n_exc`` count *all* observations and exceedances, so
    ``zeta = n_exc / n`` is the marginal exceedance probability even when the
    GPD was fitted to cluster maxima only.  ``excesses`` is the sample the GPD
    was fitted to (cluster maxima if declustered, the pooled sample if
    ``pooled_params``); the profile intervals are computed from it.
    """

    threshold: float
    n: int
    n_exc: int
    gpd: GPDFit
    excesses: np.ndarray = field(repr=False)
    n_clusters: int = 0
    decluster_runs: int = 0
    pooled_params: bool = False  # True if (xi, beta) were borrowed from a pooled fit
    rate: float | None = None  # exceedance probability if it is not n_exc / n (shrunk or modelled)
    shrink: dict | None = None  # partial-pooling details (pooling.py); None for a plain fit

    @property
    def zeta(self) -> float:
        return self.n_exc / self.n if self.rate is None else float(self.rate)

    @property
    def xi(self) -> float:
        return self.gpd.xi

    @property
    def beta(self) -> float:
        return self.gpd.beta

    @property
    def extremal_index(self) -> float:
        return self.n_clusters / self.n_exc if self.n_exc else float("nan")

    def _check(self, q) -> None:
        if np.any(np.asarray(q) < 1.0 - self.zeta - 1e-12):
            raise ValueError(
                f"q must be at least 1 - zeta = {1 - self.zeta:.4f}; "
                "the GPD tail does not cover lower quantiles"
            )

    def var(self, q):
        """Value-at-Risk at level q (e.g. 0.99)."""
        self._check(q)
        return gpd_var(q, self.threshold, self.xi, self.beta, self.zeta)

    def es(self, q):
        """Expected shortfall at level q."""
        self._check(q)
        return gpd_es(q, self.threshold, self.xi, self.beta, self.zeta)

    def sf(self, x):
        """P(X > x) for x >= threshold."""
        x = np.asarray(x, dtype=float)
        y = np.maximum(x - self.threshold, 0.0)
        if abs(self.xi) < _XI_ZERO:
            return self.zeta * np.exp(-y / self.beta)
        t = np.maximum(1.0 + self.xi * y / self.beta, 0.0)
        with np.errstate(divide="ignore"):
            return self.zeta * t ** (-1.0 / self.xi)


def fit_pot(
    losses: np.ndarray,
    threshold: float | None = None,
    quantile: float = 0.95,
    decluster_runs: int = 0,
    xi_bounds: tuple[float, float] = (-0.5, 2.0),
) -> TailFit:
    """Fit the POT model to a loss series.

    ``threshold`` is used if given, otherwise the empirical ``quantile``.
    ``decluster_runs > 0`` fits the GPD to runs-declustered cluster maxima
    while the exceedance probability still counts every exceedance.

    Warning - do not use the declustered fit for marginal VaR / ES.  A cluster
    maximum is the largest of several exceedances, so its excess is
    stochastically larger than a typical exceedance unless the threshold is
    high enough for clusters to be genuine and well separated.  Combined with
    the all-exceedance rate the quantile is biased upward: in the coverage
    study (README) the nominal 95% interval for VaR 99% built this way covered
    the truth 4% of the time on iid data.  The option is kept for return-level
    style questions about cluster maxima and for the extremal-index
    diagnostic, not for the risk figures in the report.
    """
    x = np.asarray(losses, dtype=float)
    x = x[np.isfinite(x)]
    if threshold is None:
        threshold = float(np.quantile(x, quantile))
    idx = np.flatnonzero(x > threshold)
    n_exc = int(idx.size)
    if n_exc < 5:
        raise ValueError(f"only {n_exc} exceedances above threshold {threshold:.5g}")
    n_clusters = int(cluster_ids(idx, max(decluster_runs, 1))[-1] + 1)
    if decluster_runs > 0:
        _, peaks = runs_decluster(x, threshold, decluster_runs)
        excess = peaks - threshold
    else:
        excess = x[idx] - threshold
    gpd = fit_gpd_mle(excess, xi_bounds=xi_bounds)
    return TailFit(
        threshold=float(threshold),
        n=int(x.size),
        n_exc=n_exc,
        gpd=gpd,
        excesses=excess,
        n_clusters=n_clusters,
        decluster_runs=decluster_runs,
    )


# --------------------------------------------------------------------------- #
# profile-likelihood intervals
# --------------------------------------------------------------------------- #
def _loglik_rows(y: np.ndarray, xi: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """GPD log-likelihood for several (xi, beta) pairs at once; -inf if infeasible."""
    xi = np.atleast_1d(np.asarray(xi, dtype=float))
    beta = np.atleast_1d(np.asarray(beta, dtype=float))
    out = np.full(xi.shape, -np.inf)
    good = np.isfinite(beta) & (beta > 0)
    if not good.any():
        return out
    xg, bg = xi[good], beta[good]
    t = 1.0 + (xg / bg)[:, None] * y[None, :]
    feas = np.all(t > 0, axis=1)
    safe = np.where(t > 0, t, 1.0)
    small = np.abs(xg) < 1e-7
    xs = np.where(small, 1.0, xg)
    ll = -y.size * np.log(bg) - (1.0 + 1.0 / xs) * np.sum(np.log(safe), axis=1)
    ll_exp = -y.size * np.log(bg) - y.sum() / bg
    ll = np.where(small, ll_exp, ll)
    out[good] = np.where(feas, ll, -np.inf)
    return out


def _profile_over_xi(
    y: np.ndarray,
    beta_of_xi: Callable[[np.ndarray], np.ndarray],
    xi_lo: float,
    xi_hi: float,
    n_grid: int = 81,
) -> float:
    """max over xi of loglik(xi, beta_of_xi(xi)): grid search, then Brent."""
    grid = np.linspace(xi_lo, xi_hi, n_grid)
    grid = np.where(np.abs(grid) < 1e-6, 1e-6, grid)
    ll = _loglik_rows(y, grid, beta_of_xi(grid))
    k = int(np.argmax(ll))
    if not np.isfinite(ll[k]):
        return -np.inf
    a, b = grid[max(k - 1, 0)], grid[min(k + 1, n_grid - 1)]

    def neg(x: float) -> float:
        v = _loglik_rows(y, np.array([x]), beta_of_xi(np.array([x])))[0]
        return -v if np.isfinite(v) else 1e300

    res = optimize.minimize_scalar(neg, bounds=(a, b), method="bounded", options={"xatol": 1e-8})
    return float(max(ll[k], -res.fun))


def _a_of_xi(xi: np.ndarray, c: float) -> np.ndarray:
    """a(xi) = (c^{-xi} - 1) / xi with the limit -log c at xi = 0, so VaR = u + beta a(xi)."""
    xi = np.asarray(xi, dtype=float)
    small = np.abs(xi) < 1e-7
    xs = np.where(small, 1.0, xi)
    return np.where(small, -np.log(c), np.expm1(-xs * np.log(c)) / xs)


def _profile_interval(
    prof: Callable[[float], float], est: float, lower_limit: float, cut: float
) -> tuple[float, float]:
    """Solve prof(v) = cut on each side of ``est``."""
    f = lambda v: prof(v) - cut  # noqa: E731
    span = est - lower_limit
    lo_start = lower_limit + 1e-6 * span
    if f(lo_start) >= 0:
        lo = lower_limit  # interval reaches the threshold: cannot be resolved below it
    else:
        lo = optimize.brentq(f, lo_start, est, xtol=1e-10 * max(abs(est), 1.0))
    hi = np.inf
    step = span
    upper = est
    for _ in range(60):
        prev = upper
        upper = upper + step
        if f(upper) < 0:
            hi = optimize.brentq(f, prev, upper, xtol=1e-10 * max(abs(est), 1.0))
            break
        step *= 2.0
    return float(lo), float(hi)


def _profile_ci(fit: TailFit, q: float, level: float, kind: str,
                xi_bounds: tuple[float, float]) -> tuple[float, float]:
    y = fit.excesses
    u = fit.threshold
    c = (1.0 - q) / fit.zeta
    if c >= 1.0:
        raise ValueError("q is below the threshold level")
    xi_lo, xi_hi = xi_bounds
    if kind == "es":
        xi_hi = min(xi_hi, 0.999)
        if fit.xi >= 1.0:
            return float("nan"), float("inf")
        est = fit.es(q)

        def prof(v: float) -> float:
            return _profile_over_xi(
                y, lambda xi: (1.0 - xi) * (v - u) / (_a_of_xi(xi, c) + 1.0), xi_lo, xi_hi
            )
    else:
        est = fit.var(q)

        def prof(v: float) -> float:
            return _profile_over_xi(y, lambda xi: (v - u) / _a_of_xi(xi, c), xi_lo, xi_hi)

    top = max(fit.gpd.loglik, prof(est))
    cut = top - 0.5 * stats.chi2.ppf(level, 1)
    return _profile_interval(prof, est, u, cut)


def var_ci_profile(fit: TailFit, q: float, level: float = 0.95,
                   xi_bounds: tuple[float, float] = (-0.5, 2.0)) -> tuple[float, float]:
    """Profile-likelihood interval for VaR_q.

    The GPD likelihood is reparametrised by (VaR_q, xi) using
    beta = xi (VaR_q - u) / (((1-q)/zeta)^{-xi} - 1) and xi is profiled out
    (McNeil, Frey & Embrechts 2005, Section 7.2.3; Coles 2001, Section 4.3).
    zeta = N_u / n is held fixed, so the interval ignores the (usually small)
    sampling error in the exceedance rate.
    """
    return _profile_ci(fit, q, level, "var", xi_bounds)


def es_ci_profile(fit: TailFit, q: float, level: float = 0.95,
                  xi_bounds: tuple[float, float] = (-0.5, 2.0)) -> tuple[float, float]:
    """Profile-likelihood interval for ES_q.

    Reparametrisation: beta = (1 - xi)(ES_q - u) / (a(xi) + 1) with
    a(xi) = (((1-q)/zeta)^{-xi} - 1) / xi; needs xi < 1.  Upper end is ``inf``
    when the data cannot rule out xi close to 1.
    """
    return _profile_ci(fit, q, level, "es", xi_bounds)


def xi_ci_profile(fit: TailFit, level: float = 0.95,
                  xi_bounds: tuple[float, float] = (-0.5, 2.0)) -> tuple[float, float]:
    """Profile-likelihood interval for the shape xi (beta profiled out)."""
    from .gpd import fit_gpd_fixed_xi

    y = fit.excesses
    xi_hat = fit.xi
    top = max(fit.gpd.loglik, fit_gpd_fixed_xi(y, xi_hat)[1])
    cut = top - 0.5 * stats.chi2.ppf(level, 1)
    f = lambda xi: fit_gpd_fixed_xi(y, xi)[1] - cut  # noqa: E731
    lo, hi = xi_bounds
    lower = lo if f(lo) >= 0 or xi_hat <= lo + 1e-6 else optimize.brentq(f, lo, xi_hat, xtol=1e-7)
    upper = hi if f(hi) >= 0 or xi_hat >= hi - 1e-6 else optimize.brentq(f, xi_hat, hi, xtol=1e-7)
    return float(lower), float(upper)


# --------------------------------------------------------------------------- #
# bootstrap intervals
# --------------------------------------------------------------------------- #
def _block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Circular block bootstrap indices (Politis & Romano 1992); block=1 is the iid bootstrap."""
    if block <= 1:
        return rng.integers(0, n, size=n)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=n_blocks)
    idx = (starts[:, None] + np.arange(block)[None, :]) % n
    return idx.ravel()[:n]


def bootstrap_tail_ci(
    losses: np.ndarray,
    levels: tuple[float, ...] = (0.99,),
    threshold: float | None = None,
    quantile: float = 0.95,
    n_boot: int = 500,
    block: int = 1,
    level: float = 0.95,
    seed: int | None = 0,
) -> dict[str, tuple[float, float, float]]:
    """Percentile bootstrap intervals for xi, VaR and ES.

    The whole loss series is resampled, so the number of exceedances varies
    between replicates (unlike the profile interval).  With ``threshold=None``
    the threshold is re-set to the same empirical quantile in every replicate.
    ``block > 1`` uses a circular block bootstrap to keep volatility clusters
    together.  Returns ``{name: (estimate, lower, upper)}`` with names
    ``xi``, ``var_<q>``, ``es_<q>``.
    """
    x = np.asarray(losses, dtype=float)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    base = fit_pot(x, threshold=threshold, quantile=quantile)
    names = ["xi"] + [f"var_{q}" for q in levels] + [f"es_{q}" for q in levels]

    def stats_of(fit: TailFit) -> list[float]:
        ok = [q for q in levels]
        return [fit.xi] + [fit.var(q) for q in ok] + [fit.es(q) for q in ok]

    est = stats_of(base)
    reps = []
    for _ in range(n_boot):
        xb = x[_block_indices(x.size, block, rng)]
        try:
            fb = fit_pot(xb, threshold=threshold, quantile=quantile)
            reps.append(stats_of(fb))
        except ValueError:
            continue
    arr = np.asarray(reps, dtype=float)
    a = (1.0 - level) / 2.0
    out: dict[str, tuple[float, float, float]] = {}
    for j, name in enumerate(names):
        col = arr[:, j]
        lo, hi = np.quantile(col, [a, 1.0 - a]) if col.size else (np.nan, np.nan)
        out[name] = (float(est[j]), float(lo), float(hi))
    return out
