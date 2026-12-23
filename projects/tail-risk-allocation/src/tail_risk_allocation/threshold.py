"""Threshold selection tools for the POT model.

* ``mean_residual_life`` - mean excess function with pointwise intervals
  (Davison & Smith 1990; Coles 2001, Section 4.3).  Above a valid threshold
  the mean excess is linear in u with slope xi / (1 - xi).
* ``parameter_stability`` - GPD shape and modified scale beta - xi u over a
  range of thresholds (Coles 2001, Section 4.3).  Both are constant in u
  above a valid threshold.
* ``select_threshold`` - one automated rule, described in its docstring.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .gpd import fit_gpd_mle


def mean_residual_life(
    losses: np.ndarray,
    thresholds: np.ndarray | None = None,
    n_grid: int = 40,
    level: float = 0.95,
    min_exceedances: int = 10,
) -> pd.DataFrame:
    """Mean excess e(u) = E[X - u | X > u] on a grid of thresholds."""
    x = np.asarray(losses, dtype=float)
    x = x[np.isfinite(x)]
    if thresholds is None:
        thresholds = np.quantile(x, np.linspace(0.5, 0.995, n_grid))
    z = stats.norm.ppf(0.5 + level / 2.0)
    rows = []
    for u in np.asarray(thresholds, dtype=float):
        exc = x[x > u] - u
        if exc.size < min_exceedances:
            continue
        se = exc.std(ddof=1) / np.sqrt(exc.size)
        rows.append((u, exc.size, exc.mean(), exc.mean() - z * se, exc.mean() + z * se))
    return pd.DataFrame(rows, columns=["threshold", "n_exc", "mean_excess", "lower", "upper"])


def parameter_stability(
    losses: np.ndarray,
    quantiles: np.ndarray | None = None,
    min_exceedances: int = 20,
) -> pd.DataFrame:
    """GPD shape and modified scale (beta - xi u) across thresholds, with standard errors.

    Var(beta*) follows from the delta method with the asymptotic covariance of
    (xi, beta):  Var(beta) - 2 u Cov(xi, beta) + u^2 Var(xi).
    """
    x = np.asarray(losses, dtype=float)
    x = x[np.isfinite(x)]
    if quantiles is None:
        quantiles = np.linspace(0.80, 0.975, 15)
    rows = []
    for p in np.asarray(quantiles, dtype=float):
        u = float(np.quantile(x, p))
        exc = x[x > u] - u
        if exc.size < min_exceedances:
            continue
        g = fit_gpd_mle(exc)
        var_mod = g.cov[1, 1] - 2.0 * u * g.cov[0, 1] + u * u * g.cov[0, 0]
        rows.append(
            (p, u, exc.size, g.xi, g.xi_se, g.beta, g.beta - g.xi * u, np.sqrt(max(var_mod, 0.0)))
        )
    return pd.DataFrame(
        rows,
        columns=["quantile", "threshold", "n_exc", "xi", "xi_se", "beta", "mod_scale", "mod_scale_se"],
    )


@dataclass
class ThresholdChoice:
    threshold: float
    quantile: float
    n_exc: int
    method: str
    table: pd.DataFrame  # parameter-stability table with the test column


def select_threshold(
    losses: np.ndarray,
    method: str = "stability",
    quantiles: np.ndarray | None = None,
    quantile: float = 0.90,
    min_exceedances: int = 40,
    z_crit: float = 2.5,
) -> ThresholdChoice:
    """Pick a POT threshold.

    ``method="quantile"``: the empirical ``quantile``.  No tuning, no data
    snooping; this is what the walk-forward test uses.

    ``method="stability"``: an automated reading of the parameter-stability
    plot.  For candidate thresholds u_1 < ... < u_K (empirical ``quantiles``)
    with shape estimates xi_k from N_k exceedances, threshold u_k is accepted
    if no higher candidate disagrees with it:

        z_jk = (xi_j - xi_k) / sqrt((1 + xi_k)^2 (1/N_j - 1/N_k)),   j > k,
        accept u_k  if  max_j |z_jk| <= z_crit.

    The lowest accepted threshold is returned.  Candidates leaving fewer than
    ``min_exceedances`` exceedances are not considered.  Rationale: if the GPD holds
    above u_k, xi_k is the efficient estimator and xi_j, which uses a subset
    of the same exceedances, is consistent but less efficient, so
    Var(xi_j - xi_k) = Var(xi_j) - Var(xi_k) (the argument of Hausman 1978)
    with Var(xi) = (1 + xi)^2 / N (Smith 1987).  The z_jk are strongly
    correlated across j and no multiplicity correction is applied; ``z_crit``
    = 2.5 rejected a valid lowest threshold in 17% of 200 simulated exact-GPD
    samples (n = 3000, 15 candidates); 3.0 brought that to 4%.  This is a screening heuristic, not a formal test, and the
    highest candidate is always accepted because nothing lies above it.
    Related, more formal procedures: Northrop & Coleman (2014, Extremes),
    Bader, Yan & Zhang (2018, Ann. Appl. Stat.).
    """
    x = np.asarray(losses, dtype=float)
    x = x[np.isfinite(x)]
    if method == "quantile":
        u = float(np.quantile(x, quantile))
        tab = parameter_stability(x, np.array([quantile]), min_exceedances=5)
        return ThresholdChoice(u, float(quantile), int(np.sum(x > u)), "quantile", tab)
    if method != "stability":
        raise ValueError(f"unknown threshold method: {method}")
    tab = parameter_stability(x, quantiles, min_exceedances=min_exceedances)
    if tab.empty:
        u = float(np.quantile(x, quantile))
        return ThresholdChoice(u, float(quantile), int(np.sum(x > u)), "quantile-fallback", tab)
    xi = tab["xi"].to_numpy()
    n_exc = tab["n_exc"].to_numpy(dtype=float)
    max_z = np.zeros(len(tab))
    for k in range(len(tab)):
        j = np.arange(k + 1, len(tab))
        j = j[n_exc[j] < n_exc[k]]
        if j.size:
            sd = (1.0 + xi[k]) * np.sqrt(1.0 / n_exc[j] - 1.0 / n_exc[k])
            max_z[k] = float(np.max(np.abs(xi[j] - xi[k]) / sd))
    tab = tab.assign(max_z=max_z, accepted=max_z <= z_crit)
    k = int(np.flatnonzero(tab["accepted"].to_numpy())[0])
    row = tab.iloc[k]
    return ThresholdChoice(
        float(row["threshold"]), float(row["quantile"]), int(row["n_exc"]), "stability", tab
    )
