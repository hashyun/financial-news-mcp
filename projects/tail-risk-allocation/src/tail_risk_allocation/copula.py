"""Student-t copula: estimation, tail dependence with intervals, simulation.

The t copula of a d-vector is the dependence structure of a multivariate
Student-t with correlation matrix P and nu degrees of freedom (Demarta &
McNeil 2005, Int. Statist. Rev. 73; McNeil, Frey & Embrechts 2005, ch. 5).
Its density at u, with z_i = t_nu^{-1}(u_i), is

    c(u) = f_{nu,P}(z) / prod_i f_nu(z_i),

and the tail-dependence coefficient of any pair, equal in both tails, is

    lambda = 2 t_{nu+1}( - sqrt((nu + 1)(1 - rho) / (1 + rho)) ).

Estimation here is the two-step method described in those references:
P from Kendall's tau, rho = sin(pi tau / 2) (valid for every elliptical
copula; Lindskog, McNeil & Schmock 2003), then nu by maximising the copula
likelihood of the rank-based pseudo-observations with P held fixed.  Fitted
per regime this gives regime-dependent correlation and degrees of freedom.

Limits that matter when reading the output: one nu serves every pair, and the
two tails are forced to be equally dependent.  If losses co-move more than
gains (they do in the "skewed" synthetic world, and usually in equity data),
the t copula averages the two and understates joint crashes; the report puts
its portfolio ES next to the filtered-historical-simulation figure so the gap
can be seen.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, stats
from scipy.special import gammaln

NU_GRID = np.array([2.5, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0, 13.0, 17.0, 23.0, 32.0, 50.0, 100.0])


def pseudo_observations(x: np.ndarray) -> np.ndarray:
    """Rank transform of each column to (0, 1): rank / (n + 1)."""
    x = np.asarray(x, dtype=float)
    return np.apply_along_axis(stats.rankdata, 0, x) / (x.shape[0] + 1.0)


def _psd_corr(c: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh((c + c.T) / 2.0)
    c = (vecs * np.clip(vals, 1e-6, None)) @ vecs.T
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d)


def kendall_correlation(x: np.ndarray) -> np.ndarray:
    """Correlation matrix implied by Kendall's tau: rho = sin(pi tau / 2), projected to be positive definite."""
    x = np.asarray(x, dtype=float)
    d = x.shape[1]
    c = np.eye(d)
    for i in range(d):
        for j in range(i + 1, d):
            tau = stats.kendalltau(x[:, i], x[:, j]).statistic
            c[i, j] = c[j, i] = np.sin(0.5 * np.pi * tau)
    return _psd_corr(c)


def t_copula_tail_dependence(rho, nu):
    """lambda = 2 t_{nu+1}(-sqrt((nu+1)(1-rho)/(1+rho))); zero in the Gaussian limit nu -> infinity."""
    rho = np.clip(np.asarray(rho, dtype=float), -1.0 + 1e-12, 1.0 - 1e-12)
    return 2.0 * stats.t.cdf(-np.sqrt((nu + 1.0) * (1.0 - rho) / (1.0 + rho)), nu + 1.0)


def _row_loglik(z: np.ndarray, corr_inv: np.ndarray, logdet: float, nu: float) -> np.ndarray:
    """Log t-copula density of each row of z = t_nu^{-1}(u)."""
    d = z.shape[1]
    quad = np.einsum("ij,jk,ik->i", z, corr_inv, z)
    joint = (gammaln((nu + d) / 2.0) - gammaln(nu / 2.0) - 0.5 * d * np.log(nu * np.pi) - 0.5 * logdet
             - 0.5 * (nu + d) * np.log1p(quad / nu))
    marg = (gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0) - 0.5 * np.log(nu * np.pi)
            - 0.5 * (nu + 1.0) * np.log1p(z * z / nu)).sum(axis=1)
    return joint - marg


def t_copula_loglik(u: np.ndarray, corr: np.ndarray, nu: float) -> float:
    """Log-likelihood of pseudo-observations ``u`` (n, d) under the t copula (corr, nu)."""
    z = stats.t.ppf(np.asarray(u, dtype=float), nu)
    sign, logdet = np.linalg.slogdet(corr)
    return float(_row_loglik(z, np.linalg.inv(corr), logdet, nu).sum())


@dataclass
class TCopula:
    corr: np.ndarray
    nu: float
    loglik: float
    n: int
    names: list[str] = field(default_factory=list)
    nu_ci: tuple[float, float] = (float("nan"), float("nan"))  # bootstrap interval, if computed
    lambda_lo: np.ndarray | None = field(default=None, repr=False)
    lambda_hi: np.ndarray | None = field(default=None, repr=False)

    @property
    def tail_dependence(self) -> np.ndarray:
        lam = t_copula_tail_dependence(self.corr, self.nu)
        np.fill_diagonal(lam, 1.0)
        return lam

    def simulate(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw (n, d) uniforms: z = L g / sqrt(w / nu), u = t_nu(z)."""
        d = self.corr.shape[0]
        g = rng.standard_normal((n, d)) @ np.linalg.cholesky(self.corr).T
        w = rng.chisquare(self.nu, size=n) / self.nu
        return stats.t.cdf(g / np.sqrt(w)[:, None], self.nu)


def fit_t_copula(x: np.ndarray, names: list[str] | None = None, nu_grid: np.ndarray = NU_GRID,
                 refine: bool = True) -> TCopula:
    """Two-step t-copula fit (module docstring) to the columns of ``x``.

    nu is searched on ``nu_grid`` and, if ``refine``, polished by a bounded
    scalar search around the best grid point.  The largest grid value (100) is
    a t copula that is practically Gaussian.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.all(np.isfinite(x), axis=1)]
    n, d = x.shape
    if n < 30 or d < 2:
        raise ValueError("need at least 30 complete rows and 2 columns for a copula fit")
    u = pseudo_observations(x)
    corr = kendall_correlation(x)
    ll = np.array([t_copula_loglik(u, corr, nu) for nu in nu_grid])
    k = int(np.argmax(ll))
    nu, best = float(nu_grid[k]), float(ll[k])
    if refine and 0 < k < nu_grid.size - 1:
        res = optimize.minimize_scalar(lambda v: -t_copula_loglik(u, corr, v), method="bounded",
                                       bounds=(float(nu_grid[k - 1]), float(nu_grid[k + 1])),
                                       options={"xatol": 0.05})
        if -res.fun > best:
            nu, best = float(res.x), float(-res.fun)
    return TCopula(corr=corr, nu=nu, loglik=best, n=n, names=list(names or []))


def _block_rows(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    if block <= 1:
        return rng.integers(0, n, size=n)
    starts = rng.integers(0, n, size=int(np.ceil(n / block)))
    return ((starts[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]


def bootstrap_t_copula(x: np.ndarray, fit: TCopula | None = None, n_boot: int = 100, block: int = 10,
                       level: float = 0.95, seed: int | None = 0, nu_grid: np.ndarray = NU_GRID) -> TCopula:
    """Bootstrap intervals for nu and for every pair's tail-dependence coefficient.

    Rows (days) are resampled in circular blocks of ``block`` days so that
    volatility clusters stay together; ``block=1`` is the iid bootstrap.  In
    each replicate Kendall's tau is recomputed and nu re-estimated on
    ``nu_grid`` (no polishing; the grid is fine relative to the sampling error
    of nu).  For speed the replicate reuses the original pseudo-observations of
    the resampled rows instead of re-ranking.  Returns a copy of ``fit`` with
    ``nu_ci``, ``lambda_lo`` and ``lambda_hi`` filled in (percentile intervals).
    """
    x = np.asarray(x, dtype=float)
    x = x[np.all(np.isfinite(x), axis=1)]
    fit = fit_t_copula(x, nu_grid=nu_grid) if fit is None else fit
    n, d = x.shape
    u = pseudo_observations(x)
    z_grid = [stats.t.ppf(u, nu) for nu in nu_grid]
    rng = np.random.default_rng(seed)
    nus = np.empty(n_boot)
    lams = np.empty((n_boot, d, d))
    for b in range(n_boot):
        rows = _block_rows(n, block, rng)
        corr = kendall_correlation(x[rows])
        inv = np.linalg.inv(corr)
        logdet = np.linalg.slogdet(corr)[1]
        ll = [float(_row_loglik(z[rows], inv, logdet, nu).sum()) for z, nu in zip(z_grid, nu_grid)]
        nus[b] = nu_grid[int(np.argmax(ll))]
        lams[b] = t_copula_tail_dependence(corr, nus[b])
    a = (1.0 - level) / 2.0
    out = TCopula(corr=fit.corr, nu=fit.nu, loglik=fit.loglik, n=fit.n, names=fit.names)
    out.nu_ci = (float(np.quantile(nus, a)), float(np.quantile(nus, 1.0 - a)))
    out.lambda_lo = np.quantile(lams, a, axis=0)
    out.lambda_hi = np.quantile(lams, 1.0 - a, axis=0)
    return out
