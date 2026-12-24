"""Threshold selection for the POT model.

Default (``select_threshold(method="forward_stop")``): sequential goodness-of-fit
testing over an ordered set of candidate thresholds u_1 < ... < u_m, as in

    Bader, B., Yan, J., Zhang, X. (2018). Automated threshold selection for
    extreme value analysis via ordered goodness-of-fit tests with adjustment
    for false discovery rate. Annals of Applied Statistics 12(1).

H_k: "the excesses over u_k follow a GPD".  Each H_k is tested with the
Anderson-Darling statistic (``gpd.gpd_gof_test``), and the ordered p-values go
through the ForwardStop rule of

    G'Sell, M., Wager, S., Chouldechova, A., Tibshirani, R. (2016). Sequential
    selection procedures and false discovery rate control. JRSS-B 78(2).

which rejects H_1, ..., H_k for the largest k whose running mean of
-log(1 - p_i) is at most alpha; the selected threshold is u_{k+1}.  Differences
from the paper, stated so nobody has to guess: p-values here come from a
parametric bootstrap instead of the interpolated Choulakian-Stephens (2001)
table, and the candidate set is a grid of empirical quantiles.  ForwardStop
controls the false discovery rate when the null p-values are independent; the
p-values here come from nested samples and are positively dependent, so the
error rates are checked by simulation (``studies/threshold_study.py``, table in
the README) rather than claimed from the theorem.

Second opinion (``multiple_threshold_test``): the multiple-threshold model of

    Northrop, P., Coleman, C. (2014). Improved threshold diagnostic plots for
    extreme value analyses. Extremes 17(2).

in which the GPD shape is allowed to change at every candidate threshold;
"the shape is constant above u_k" is then a nested hypothesis with a score-test
p-value at every candidate.

Diagnostics kept alongside:

* ``mean_residual_life`` - mean excess function with pointwise intervals
  (Davison & Smith 1990; Coles 2001, Section 4.3).  Above a valid threshold
  the mean excess is linear in u with slope xi / (1 - xi).
* ``parameter_stability`` - GPD shape and modified scale beta - xi u over a
  range of thresholds (Coles 2001, Section 4.3).
* ``stability_screen`` - the version-1 heuristic reading of the stability
  plot.  Not a published procedure and not error-controlled; diagnostic only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .gpd import fit_gpd_mle, gpd_gof_test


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


# --------------------------------------------------------------------------- #
# ordered goodness-of-fit tests and stopping rules
# --------------------------------------------------------------------------- #
DEFAULT_QUANTILES = np.linspace(0.80, 0.975, 15)


def gof_threshold_table(
    losses: np.ndarray,
    quantiles: np.ndarray | None = None,
    min_exceedances: int = 40,
    n_boot: int = 200,
    seed: int | None = 0,
    with_nc: bool = False,
) -> pd.DataFrame:
    """GPD goodness-of-fit p-values at each candidate threshold (empirical ``quantiles``).

    Columns: quantile, threshold, n_exc, xi, xi_se, beta, mod_scale, mod_scale_se,
    ad, cvm, p_ad, p_cvm.  Candidates leaving fewer than ``min_exceedances``
    exceedances are dropped.  ``with_nc`` adds ``p_nc``, the multiple-threshold
    score test (``multiple_threshold_test``); the highest candidate has nothing
    above it to be compared with and gets p_nc = 1.
    """
    x = np.asarray(losses, dtype=float)
    x = x[np.isfinite(x)]
    tab = parameter_stability(x, DEFAULT_QUANTILES if quantiles is None else quantiles,
                              min_exceedances=min_exceedances)
    rng = np.random.default_rng(seed)
    cols: dict[str, list[float]] = {"ad": [], "cvm": [], "p_ad": [], "p_cvm": []}
    for u in tab["threshold"].to_numpy():
        g = gpd_gof_test(x[x > u] - u, n_boot=n_boot, rng=rng)
        cols["ad"].append(g.ad)
        cols["cvm"].append(g.cvm)
        cols["p_ad"].append(g.p_ad)
        cols["p_cvm"].append(g.p_cvm)
    tab = tab.assign(**cols)
    if with_nc and len(tab) > 1:
        nc = multiple_threshold_test(x, tab["quantile"].to_numpy(), min_exceedances=min_exceedances, seed=seed)
        p_nc = np.ones(len(tab))
        p_nc[: len(nc)] = nc["p_nc"].fillna(1.0).to_numpy()
        tab = tab.assign(p_nc=p_nc)
    return tab


def forward_stop(pvalues: np.ndarray, alpha: float = 0.05) -> int:
    """Number of leading hypotheses rejected by ForwardStop (G'Sell et al. 2016).

        k_F = max{ k : -(1/k) sum_{i<=k} log(1 - p_i) <= alpha },   0 if the set is empty.

    Under independent uniform null p-values the false discovery rate among
    H_1..H_k is at most alpha.  Note the "max": a small early p-value is not
    needed, a run of small later ones can pull the running mean down.
    """
    p = np.clip(np.asarray(pvalues, dtype=float), 0.0, 1.0 - 1e-12)
    if p.size == 0:
        return 0
    running = np.cumsum(-np.log1p(-p)) / np.arange(1, p.size + 1)
    ok = np.flatnonzero(running <= alpha)
    return int(ok[-1] + 1) if ok.size else 0


def strong_stop(pvalues: np.ndarray, alpha: float = 0.05) -> int:
    """Number of leading hypotheses rejected by StrongStop (G'Sell et al. 2016).

        k_S = max{ k : exp( sum_{j=k}^{m} log(p_j) / j ) <= alpha k / m },   0 if the set is empty.

    Controls the family-wise error rate under independence of the null
    p-values; more conservative than ForwardStop.  The formula is written from
    the paper as remembered and is verified by simulation in the test suite
    (FWER at most alpha under independent uniform nulls).
    """
    p = np.clip(np.asarray(pvalues, dtype=float), 1e-300, 1.0)
    m = p.size
    if m == 0:
        return 0
    j = np.arange(1, m + 1)
    tail = np.cumsum((np.log(p) / j)[::-1])[::-1]
    ok = np.flatnonzero(np.exp(tail) <= alpha * j / m)
    return int(ok[-1] + 1) if ok.size else 0


# --------------------------------------------------------------------------- #
# multiple-threshold model (Northrop & Coleman 2014)
# --------------------------------------------------------------------------- #
def _piecewise_logpdf(log_sigma: float, xis: np.ndarray, y: np.ndarray, cuts: np.ndarray, seg: np.ndarray
                      ) -> np.ndarray:
    """Log density of each excess in ``y`` under a GPD whose shape is xis[j] on (cuts[j], cuts[j+1]].

    The scale follows from continuity: sigma_{j+1} = sigma_j + xi_j (cuts[j+1] - cuts[j]), which is
    the threshold-stability relation of the GPD applied segment by segment.  An observation in
    segment j contributes the probability of surviving the earlier segments,
    prod_{k<j} (sigma_{k+1} / sigma_k)^(-1/xi_k), times the GPD(xi_j, sigma_j) density at its excess
    over cuts[j].  With all xis equal this is the ordinary GPD density.  -inf where infeasible.
    """
    m = xis.size
    sigma = np.empty(m)
    sigma[0] = np.exp(log_sigma)
    w = np.diff(cuts)
    for j in range(m - 1):
        sigma[j + 1] = sigma[j] + xis[j] * w[j]
    if np.any(sigma <= 0) or not np.all(np.isfinite(sigma)):
        return np.full(y.shape, -np.inf)
    small = np.abs(xis) < 1e-8
    safe = np.where(small, 1.0, xis)
    step = np.where(small[:-1], -w / sigma[:-1], -np.log(sigma[1:] / sigma[:-1]) / safe[:-1])
    surv = np.concatenate([[0.0], np.cumsum(step)])
    z = (y - cuts[seg]) / sigma[seg]
    t = 1.0 + xis[seg] * z
    ok = t > 0
    dens = np.where(small[seg], -z, -(1.0 + 1.0 / safe[seg]) * np.log(np.where(ok, t, 1.0)))
    return np.where(ok, surv[seg] - np.log(sigma[seg]) + dens, -np.inf)


def _piecewise_scores(log_sigma: float, xi: float, y: np.ndarray, cuts: np.ndarray, rel: float = 1e-5
                      ) -> np.ndarray:
    """Per-observation scores of the piecewise model at the null point (all shapes equal ``xi``).

    Central differences of ``_piecewise_logpdf`` in (log sigma_1, xi_1, ..., xi_m); shape (n, m + 1).
    """
    m = cuts.size
    seg = np.searchsorted(cuts, y, side="left") - 1
    theta = np.concatenate([[log_sigma], np.full(m, xi)])
    out = np.empty((y.size, m + 1))
    for i in range(m + 1):
        h = rel * max(1.0, abs(theta[i]))
        up, dn = theta.copy(), theta.copy()
        up[i] += h
        dn[i] -= h
        out[:, i] = (_piecewise_logpdf(up[0], up[1:], y, cuts, seg)
                     - _piecewise_logpdf(dn[0], dn[1:], y, cuts, seg)) / (2.0 * h)
    return out


def multiple_threshold_test(
    losses: np.ndarray,
    quantiles: np.ndarray | None = None,
    min_exceedances: int = 40,
    n_info: int = 20000,
    seed: int | None = 0,
    xi_bounds: tuple[float, float] = (-0.45, 2.0),
) -> pd.DataFrame:
    """Score test of "the GPD shape is constant above u_k" at every candidate threshold.

    Model of Northrop & Coleman (2014): above u_k the shape is piecewise
    constant with a change allowed at every higher candidate
    (``_piecewise_logpdf``).  The null "xi_k = ... = xi_m" is the ordinary GPD
    above u_k, so only that fit is needed: with U the score of the piecewise
    model at the null estimate and I its expected information there,

        S = U' I^{-1} U   ~   chi-square(number of higher candidates).

    Departures from their paper, so nobody has to guess: the scores are
    numerical derivatives of the piecewise log density, and the expected
    information is a Monte Carlo average of score outer products over ``n_info``
    draws from the fitted null GPD, instead of the closed form in their
    appendix (not reproduced here from memory).  The tests at different
    candidates share data and are strongly dependent; read the p-values next
    to the ordered goodness-of-fit sequence, as a second opinion.  Their size
    under an exact GPD is in the simulation study (README).

    Returns one row per candidate except the highest: quantile, threshold,
    n_exc, score_stat, df, p_nc.
    """
    x = np.asarray(losses, dtype=float)
    x = x[np.isfinite(x)]
    qs = np.asarray(DEFAULT_QUANTILES if quantiles is None else quantiles, dtype=float)
    us = np.array([float(np.quantile(x, p)) for p in qs])
    counts = np.array([int(np.sum(x > u)) for u in us])
    keep = counts >= min_exceedances
    qs, us, counts = qs[keep], us[keep], counts[keep]
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(len(us) - 1):
        y = x[x > us[k]] - us[k]
        cuts = us[k:] - us[k]
        null = fit_gpd_mle(y, xi_bounds)
        df = cuts.size - 1
        if null.at_bound:
            rows.append((qs[k], us[k], counts[k], np.nan, df, np.nan))
            continue
        u_obs = _piecewise_scores(np.log(null.beta), null.xi, y, cuts).sum(axis=0)
        sim = null.beta / null.xi * np.expm1(-null.xi * np.log(rng.uniform(size=n_info))) if abs(null.xi) > 1e-8 \
            else -null.beta * np.log(rng.uniform(size=n_info))
        sc = _piecewise_scores(np.log(null.beta), null.xi, sim, cuts)
        sc = sc[np.all(np.isfinite(sc), axis=1)]
        info = (sc.T @ sc) / sc.shape[0] * y.size
        vals, vecs = np.linalg.eigh(info)
        good = vals > 1e-10 * vals.max()
        proj = vecs[:, good].T @ u_obs
        stat = float(np.sum(proj * proj / vals[good]))
        rows.append((qs[k], us[k], counts[k], stat, df, float(stats.chi2.sf(stat, df))))
    return pd.DataFrame(rows, columns=["quantile", "threshold", "n_exc", "score_stat", "df", "p_nc"])


# --------------------------------------------------------------------------- #
# version-1 heuristic, kept as a diagnostic
# --------------------------------------------------------------------------- #
def stability_screen(tab: pd.DataFrame, z_crit: float = 2.5) -> pd.DataFrame:
    """Version-1 screening rule on a parameter-stability table (diagnostic only).

    Threshold u_k is flagged "accepted" if no higher candidate disagrees with it:

        z_jk = (xi_j - xi_k) / sqrt((1 + xi_k)^2 (1/N_j - 1/N_k)),   j > k,
        accepted_k  <=>  max_j |z_jk| <= z_crit,

    borrowing the variance-of-a-difference argument of Hausman (1978).  This is
    this project's own heuristic, not a published procedure: the z_jk are
    strongly correlated, there is no multiplicity correction, the highest
    candidate is accepted by construction, and in simulation it rejected a
    valid lowest threshold far more often than its nominal reading suggests
    (README, threshold study).  Use ``select_threshold(method="forward_stop")``
    for the selection itself.
    """
    xi = tab["xi"].to_numpy()
    n_exc = tab["n_exc"].to_numpy(dtype=float)
    max_z = np.zeros(len(tab))
    for k in range(len(tab)):
        j = np.arange(k + 1, len(tab))
        j = j[n_exc[j] < n_exc[k]]
        if j.size:
            sd = (1.0 + xi[k]) * np.sqrt(1.0 / n_exc[j] - 1.0 / n_exc[k])
            max_z[k] = float(np.max(np.abs(xi[j] - xi[k]) / sd))
    return tab.assign(max_z=max_z, accepted=max_z <= z_crit)


# --------------------------------------------------------------------------- #
# selection
# --------------------------------------------------------------------------- #
@dataclass
class ThresholdChoice:
    threshold: float
    quantile: float
    n_exc: int
    method: str
    table: pd.DataFrame  # candidate table (stability columns, plus p-values or the screen)
    alpha: float = float("nan")
    n_rejected: int = 0  # candidates rejected before the chosen one
    all_rejected: bool = False  # every candidate failed the goodness-of-fit sequence
    note: str = ""


_GOF_METHODS = {"forward_stop": "forward_stop", "gof": "forward_stop", "ad": "forward_stop",
                "strong_stop": "strong_stop"}


def select_threshold(
    losses: np.ndarray,
    method: str = "forward_stop",
    quantiles: np.ndarray | None = None,
    quantile: float = 0.90,
    min_exceedances: int = 40,
    alpha: float = 0.10,
    n_boot: int = 200,
    statistic: str = "ad",
    seed: int | None = 0,
    z_crit: float = 2.5,
) -> ThresholdChoice:
    """Pick a POT threshold.

    ``method="forward_stop"`` (default; aliases ``"gof"``, ``"ad"``): ordered
    Anderson-Darling tests with the ForwardStop rule at level ``alpha`` (module
    docstring).  ``statistic="cvm"`` uses Cramer-von Mises p-values instead and
    ``statistic="nc"`` the multiple-threshold score test of Northrop & Coleman.
    If every candidate is rejected the sequence gives no guidance (either the
    GPD is not acceptable at any candidate, or the sample is one of the few
    that fail everywhere by chance - the nested p-values move together).  The
    rule then does *not* climb to the highest candidate, which would leave the
    fewest exceedances and the noisiest fit; it falls back to the fixed
    ``quantile`` and returns ``all_rejected=True`` with a note.

    ``method="strong_stop"``: same tests, StrongStop rule (family-wise error).

    ``method="quantile"``: the empirical ``quantile``.  No tuning, no data
    snooping; this is what the walk-forward test uses.

    ``method="stability"``: the version-1 heuristic (``stability_screen``),
    lowest "accepted" candidate.  Kept so that old configuration files keep
    running; the result is labelled ``stability-heuristic``.
    """
    x = np.asarray(losses, dtype=float)
    x = x[np.isfinite(x)]
    if method == "quantile":
        u = float(np.quantile(x, quantile))
        tab = parameter_stability(x, np.array([quantile]), min_exceedances=5)
        return ThresholdChoice(u, float(quantile), int(np.sum(x > u)), "quantile", tab)

    def fallback(tab: pd.DataFrame) -> ThresholdChoice:
        u = float(np.quantile(x, quantile))
        return ThresholdChoice(u, float(quantile), int(np.sum(x > u)), "quantile-fallback", tab,
                               note="no candidate threshold left enough exceedances")

    if method == "stability":
        tab = parameter_stability(x, quantiles, min_exceedances=min_exceedances)
        if tab.empty:
            return fallback(tab)
        tab = stability_screen(tab, z_crit)
        k = int(np.flatnonzero(tab["accepted"].to_numpy())[0])
        row = tab.iloc[k]
        return ThresholdChoice(float(row["threshold"]), float(row["quantile"]), int(row["n_exc"]),
                               "stability-heuristic", tab, n_rejected=k,
                               all_rejected=bool(k == len(tab) - 1 and len(tab) > 1),
                               note="version-1 heuristic, not error-controlled")
    if method not in _GOF_METHODS:
        raise ValueError(f"unknown threshold method: {method}")
    if statistic not in ("ad", "cvm", "nc"):
        raise ValueError(f"unknown goodness-of-fit statistic: {statistic}")
    rule = _GOF_METHODS[method]
    tab = gof_threshold_table(x, quantiles, min_exceedances=min_exceedances, n_boot=n_boot, seed=seed,
                              with_nc=True)
    if "p_nc" not in tab.columns:
        tab = tab.assign(p_nc=np.ones(len(tab)))
    if tab.empty:
        return fallback(tab)
    p = tab[f"p_{statistic}"].to_numpy()
    k = forward_stop(p, alpha) if rule == "forward_stop" else strong_stop(p, alpha)
    tab = tab.assign(rejected=np.arange(len(tab)) < k)
    if k >= len(tab):
        u = float(np.quantile(x, quantile))
        return ThresholdChoice(u, float(quantile), int(np.sum(x > u)), rule, tab, alpha=float(alpha),
                               n_rejected=len(tab), all_rejected=True,
                               note=("every candidate threshold was rejected by the goodness-of-fit sequence; "
                                     f"the fixed {100 * quantile:g}% quantile is used instead and the GPD fit "
                                     "should be checked by eye"))
    row = tab.iloc[k]
    return ThresholdChoice(float(row["threshold"]), float(row["quantile"]), int(row["n_exc"]), rule, tab,
                           alpha=float(alpha), n_rejected=int(k))
