"""Uncertainty regimes and regime-dependent GPD tails.

Regimes come from a covariate (an economic policy uncertainty index, EPU:
Baker, Bloom & Davis 2016, QJE 131(4)) cut at quantile thresholds, or from the
tree in ``tree.py``.  Within each regime the POT model has its own exceedance
rate and GPD parameters above a *common* threshold, so that regimes are
compared on the same loss scale and the stressed regime contributes more
exceedances rather than fewer.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, stats

from .gpd import fit_gpd_fixed_xi, fit_gpd_mle, fit_gpd_mle_batch, gpd_loglik_rows, gpd_ppf, gpd_scores
from .pot import TailFit, fit_pot


# --------------------------------------------------------------------------- #
# regime labels from a covariate
# --------------------------------------------------------------------------- #
def prepare_uncertainty(
    epu: pd.Series,
    index: pd.DatetimeIndex,
    smooth_days: int = 21,
    lag_days: int = 1,
    monthly_publication_lag: int = 1,
    log: bool = True,
) -> pd.Series:
    """Align an uncertainty index to trading days using only past information.

    A monthly series dated at month start is first shifted by
    ``monthly_publication_lag`` months (the value for month M is known only
    after M ends), then forward-filled to days.  A daily series is averaged
    over the trailing ``smooth_days`` calendar observations (daily EPU is a
    noisy newspaper count).  Finally the series is lagged by ``lag_days``
    trading days, so the value attached to day t was observable before t.
    """
    s = epu.dropna().astype(float).sort_index()
    s.index = pd.DatetimeIndex(s.index)
    if log:
        s = np.log(s.clip(lower=1e-6))
    gaps = np.diff(s.index.values).astype("timedelta64[D]").astype(int)
    monthly = gaps.size > 0 and float(np.median(gaps)) > 20
    if monthly:
        s.index = s.index + pd.offsets.MonthBegin(monthly_publication_lag)
    elif smooth_days > 1:
        s = s.rolling(smooth_days, min_periods=max(1, smooth_days // 2)).mean().dropna()
    aligned = s.reindex(s.index.union(index)).ffill().reindex(index)
    out = aligned.shift(lag_days)
    out.name = "uncertainty"
    return out


@dataclass
class RegimeLabels:
    labels: pd.Series  # str label per date (NaN where the covariate is missing)
    names: list[str]  # ordered from calm to stressed
    cuts: np.ndarray  # covariate cut points
    quantiles: tuple[float, ...]

    @property
    def current(self) -> str:
        return str(self.labels.dropna().iloc[-1])

    def assign(self, values: np.ndarray) -> np.ndarray:
        """Label new covariate values with the stored cut points."""
        return np.asarray(self.names, dtype=object)[np.searchsorted(self.cuts, values, side="right")]


def default_regime_names(k: int) -> list[str]:
    presets = {2: ["calm", "stress"], 3: ["calm", "elevated", "stress"]}
    return presets.get(k, [f"regime{i + 1}" for i in range(k)])


def quantile_regimes(
    covariate: pd.Series,
    quantiles: tuple[float, ...] = (0.5, 0.8),
    names: list[str] | None = None,
    cuts: np.ndarray | None = None,
) -> RegimeLabels:
    """Cut a covariate into regimes at its empirical quantiles.

    The cut points are computed from the whole series passed in.  That is an
    in-sample choice; for an out-of-sample exercise pass only the training
    part and then call ``RegimeLabels.assign`` on later values, or pass fixed
    ``cuts``.
    """
    cov = covariate.astype(float)
    valid = cov.dropna()
    if cuts is None:
        cuts = np.quantile(valid.to_numpy(), quantiles)
    cuts = np.asarray(cuts, dtype=float)
    names = names or default_regime_names(len(cuts) + 1)
    if len(names) != len(cuts) + 1:
        raise ValueError("need one more regime name than cut points")
    lab = pd.Series(np.nan, index=cov.index, dtype=object)
    code = np.searchsorted(cuts, valid.to_numpy(), side="right")
    lab.loc[valid.index] = np.asarray(names, dtype=object)[code]
    return RegimeLabels(labels=lab, names=list(names), cuts=cuts, quantiles=tuple(quantiles))


def current_run_length(labels: pd.Series) -> int:
    """Number of consecutive most-recent days spent in the current regime."""
    lab = labels.dropna().to_numpy()
    if lab.size == 0:
        return 0
    n = 1
    while n < lab.size and lab[-n - 1] == lab[-1]:
        n += 1
    return n


# --------------------------------------------------------------------------- #
# regime-dependent tails
# --------------------------------------------------------------------------- #
@dataclass
class RegimeTails:
    threshold: float
    pooled: TailFit
    by_regime: dict[str, TailFit] = field(default_factory=dict)

    def excesses(self, only_own_fit: bool = True) -> dict[str, np.ndarray]:
        """Excess arrays by regime (regimes that borrowed pooled parameters are skipped)."""
        return {
            k: f.excesses
            for k, f in self.by_regime.items()
            if not (only_own_fit and f.pooled_params)
        }


def fit_regime_tails(
    losses: np.ndarray,
    labels: np.ndarray,
    threshold: float,
    names: list[str] | None = None,
    min_exceedances: int = 25,
    xi_bounds: tuple[float, float] = (-0.5, 2.0),
) -> RegimeTails:
    """POT fit per regime above a common threshold.

    A regime with fewer than ``min_exceedances`` exceedances keeps its own
    exceedance rate but borrows (xi, beta) from the pooled fit and is flagged
    ``pooled_params``; its intervals then reflect the pooled GPD uncertainty
    only, which understates the uncertainty for that regime.
    """
    x = np.asarray(losses, dtype=float)
    lab = np.asarray(labels, dtype=object)
    ok = np.isfinite(x) & np.array([isinstance(v, str) for v in lab])
    x, lab = x[ok], lab[ok]
    pooled = fit_pot(x, threshold=threshold, xi_bounds=xi_bounds)
    out = RegimeTails(threshold=float(threshold), pooled=pooled)
    for name in names or sorted(set(lab)):
        xr = x[lab == name]
        if xr.size == 0:
            continue
        exc = xr[xr > threshold] - threshold
        if exc.size >= min_exceedances:
            out.by_regime[name] = fit_pot(xr, threshold=threshold, xi_bounds=xi_bounds)
        else:
            # excesses must be the sample behind ``gpd`` so that profile intervals stay valid
            out.by_regime[name] = TailFit(
                threshold=float(threshold), n=int(xr.size), n_exc=int(exc.size),
                gpd=pooled.gpd, excesses=pooled.excesses, n_clusters=int(exc.size), pooled_params=True,
            )
    return out


# --------------------------------------------------------------------------- #
# tests of equal tails across regimes
# --------------------------------------------------------------------------- #
@dataclass
class LRTest:
    name: str
    stat: float
    df: int
    pvalue: float  # chi-square approximation
    pvalue_boot: float = float("nan")  # parametric bootstrap, if requested
    detail: dict = field(default_factory=dict)


def _common_shape_grid(groups: list[np.ndarray], xi_bounds: tuple[float, float]) -> tuple[float, float]:
    """Common-xi MLE by a grid over xi with the scale profiled out per group (slow, robust)."""
    def total(xi: float) -> float:
        return sum(fit_gpd_fixed_xi(g, xi)[1] for g in groups)

    grid = np.linspace(xi_bounds[0], min(xi_bounds[1], 1.5), 21)
    vals = np.array([total(x) for x in grid])
    k = int(np.argmax(vals))
    a, b = grid[max(k - 1, 0)], grid[min(k + 1, grid.size - 1)]
    res = optimize.minimize_scalar(lambda x: -total(x), bounds=(a, b), method="bounded",
                                   options={"xatol": 1e-6})
    if -res.fun > vals[k]:
        return float(res.x), float(-res.fun)
    return float(grid[k]), float(vals[k])


def _common_shape_fit(groups: list[np.ndarray], xi_bounds: tuple[float, float]) -> tuple[float, float]:
    """MLE with one shared xi and a separate beta per group. Returns (xi, loglik).

    Quasi-Newton on (xi, log beta_1, ..., log beta_R) with analytic scores,
    started at the pooled shape; falls back to the grid search if the
    optimiser ends on a shape bound or fails.
    """
    xi0 = float(np.clip(fit_gpd_mle(np.concatenate(groups), xi_bounds).xi, xi_bounds[0] + 0.02,
                        min(xi_bounds[1], 1.5) - 0.02))
    x0 = np.array([xi0] + [np.log(fit_gpd_fixed_xi(g, xi0)[0]) for g in groups])
    lo, hi = xi_bounds[0], min(xi_bounds[1], 1.5)

    def nll(theta: np.ndarray) -> tuple[float, np.ndarray]:
        xi = float(theta[0])
        if not lo <= xi <= hi:
            return 1e300, np.zeros_like(theta)
        val, grad = 0.0, np.zeros_like(theta)
        for r, g in enumerate(groups):
            beta = float(np.exp(theta[1 + r]))
            t = 1.0 + xi * g / beta
            if np.any(t <= 0):
                return 1e300, np.zeros_like(theta)
            if abs(xi) < 1e-6:
                val += g.size * np.log(beta) + float(g.sum()) / beta
            else:
                val += g.size * np.log(beta) + (1.0 + 1.0 / xi) * float(np.log(t).sum())
            sc = gpd_scores(g, xi, beta)
            grad[0] -= sc[:, 0].sum()
            grad[1 + r] -= beta * sc[:, 1].sum()
        return val, grad

    res = optimize.minimize(nll, x0, jac=True, method="BFGS", options={"gtol": 1e-6, "maxiter": 200})
    xi = float(res.x[0])
    if not np.isfinite(res.fun) or res.fun >= 1e299 or xi <= lo + 1e-3 or xi >= hi - 1e-3:
        return _common_shape_grid(groups, xi_bounds)
    return xi, float(-res.fun)


def _lr_stat(groups: list[np.ndarray], kind: str, xi_bounds: tuple[float, float]) -> tuple[float, dict]:
    full = [fit_gpd_mle(g, xi_bounds=xi_bounds) for g in groups]
    ll_full = sum(f.loglik for f in full)
    if kind == "joint":
        pooled = fit_gpd_mle(np.concatenate(groups), xi_bounds=xi_bounds)
        ll_null = pooled.loglik
        detail = {"xi_null": pooled.xi, "beta_null": pooled.beta}
    else:
        xi0, ll_null = _common_shape_fit(groups, xi_bounds)
        detail = {"xi_null": xi0}
    return max(2.0 * (ll_full - ll_null), 0.0), detail


def lr_test_equal_tails(
    excess_by_regime: dict[str, np.ndarray],
    kind: str = "joint",
    n_boot: int = 0,
    seed: int | None = 0,
    xi_bounds: tuple[float, float] = (-0.5, 2.0),
) -> LRTest:
    """Likelihood-ratio test that regimes share GPD parameters.

    ``kind="joint"``: H0 (xi, beta) equal in all regimes, df = 2 (R - 1).
    ``kind="shape"``: H0 xi equal, beta free per regime, df = R - 1.

    The chi-square reference distribution is the usual large-sample result for
    nested regular models (valid for xi > -1/2; Smith 1985).  With a few dozen
    exceedances per regime it is rough, so ``n_boot > 0`` adds a parametric
    bootstrap p-value: excess samples of the same sizes are simulated from the
    fitted null model and the statistic recomputed (Davison & Hinkley 1997,
    ch. 4).  For ``kind="shape"`` the bootstrap simulates from the common xi
    with each regime's own beta.
    """
    groups = [np.asarray(v, dtype=float) for v in excess_by_regime.values() if len(v) >= 5]
    r = len(groups)
    name = "equal (xi, beta)" if kind == "joint" else "equal xi"
    if r < 2:
        return LRTest(name, float("nan"), 0, float("nan"))
    stat, detail = _lr_stat(groups, kind, xi_bounds)
    df = 2 * (r - 1) if kind == "joint" else r - 1
    out = LRTest(name, float(stat), df, float(stats.chi2.sf(stat, df)), detail=detail)
    if n_boot > 0:
        rng = np.random.default_rng(seed)
        xi0 = detail["xi_null"]
        if kind == "joint":
            betas = [detail["beta_null"]] * r
        else:
            betas = [fit_gpd_fixed_xi(g, xi0)[0] for g in groups]
        # all replicates of a group at once; the unrestricted fits are batched
        sims = [gpd_ppf(rng.uniform(size=(n_boot, g.size)), xi0, b) for g, b in zip(groups, betas)]
        ll_full = np.zeros(n_boot)
        for sim in sims:
            xi_b, beta_b = fit_gpd_mle_batch(sim, xi_bounds)
            ll_full += gpd_loglik_rows(sim, xi_b, beta_b)
        if kind == "joint":
            allsim = np.concatenate(sims, axis=1)
            xi_p, beta_p = fit_gpd_mle_batch(allsim, xi_bounds)
            ll_null = gpd_loglik_rows(allsim, xi_p, beta_p)
        else:
            ll_null = np.array([_common_shape_fit([sim[b] for sim in sims], xi_bounds)[1] for b in range(n_boot)])
        boot = np.maximum(2.0 * (ll_full - ll_null), 0.0)
        ok = np.isfinite(boot)
        out.pvalue_boot = float((np.sum(boot[ok] >= stat) + 1) / (ok.sum() + 1))
    return out


def exceedance_rate_test(tails: RegimeTails) -> LRTest:
    """Chi-square test of equal threshold-exceedance probability across regimes.

    Pearson test on the R x 2 table (exceed / not exceed).  It treats days as
    independent, which volatility clustering violates, so the p-value is too
    small when exceedances cluster.
    """
    fits = list(tails.by_regime.values())
    if len(fits) < 2:
        return LRTest("equal exceedance rate", float("nan"), 0, float("nan"))
    table = np.array([[f.n_exc, f.n - f.n_exc] for f in fits], dtype=float)
    stat, p, df, _ = stats.chi2_contingency(table, correction=False)
    return LRTest("equal exceedance rate", float(stat), int(df), float(p))


def shift_calibrated_tests(
    losses: np.ndarray,
    labels: np.ndarray,
    threshold: float,
    names: list[str],
    n_shift: int = 199,
    min_shift: int | None = None,
    min_exceedances: int = 5,
    seed: int | None = 0,
    xi_bounds: tuple[float, float] = (-0.5, 2.0),
) -> dict[str, float]:
    """Dependence-robust p-values for "the regimes have the same tail".

    The chi-square and parametric-bootstrap p-values treat exceedances as
    independent.  Daily losses cluster and regime labels come in long runs, so
    those p-values are too small.  Here the label sequence is rotated against
    the loss sequence by a random lag (a circular shift): each series keeps
    its own serial dependence, and if the labels are unrelated to the losses
    the rotated pair has the same distribution as the original one (both
    series stationary; the wrap-around point is the only artefact).  The two
    statistics are recomputed for ``n_shift`` rotations:

    * ``joint``: likelihood ratio of regime-specific (xi, beta) against pooled;
    * ``rate``:  Pearson chi-square of equal exceedance probability.

    p = (1 + #{T* >= T}) / (n_shift + 1).  Shifts shorter than ``min_shift``
    (default a tenth of the sample, at most 250 days) are not used because the
    rotated labels would still overlap the original runs.  The resolution is
    limited by how many effectively different rotations a persistent label
    series allows, so read small p-values as "small", not to three decimals.
    Inputs must be in time order with one label per loss.
    """
    x = np.asarray(losses, dtype=float)
    lab = np.asarray(labels, dtype=object)
    ok = np.isfinite(x) & np.array([isinstance(v, str) for v in lab])
    x, lab = x[ok], lab[ok]
    n = x.size
    code = np.full(n, -1)
    for r, name in enumerate(names):
        code[lab == name] = r
    n_reg = len(names)
    exceed = np.flatnonzero(x > threshold)
    y = x[exceed] - threshold
    days_r = np.array([np.sum(code == r) for r in range(n_reg)], dtype=float)
    use = days_r > 0
    if exceed.size < 2 * min_exceedances or use.sum() < 2:
        return {"joint": float("nan"), "rate": float("nan"), "n_shift": 0}
    min_shift = min(max(n // 10, 1), 250) if min_shift is None else min_shift
    rng = np.random.default_rng(seed)
    cand = np.arange(min_shift, n - min_shift + 1)
    shifts = rng.choice(cand, size=min(n_shift, cand.size), replace=False) if cand.size else np.array([], dtype=int)
    lags = np.concatenate([[0], shifts])
    # regime of each exceedance under every rotation: (lags, exceedances)
    code_x = code[(exceed[None, :] + lags[:, None]) % n]
    own = np.stack([(code_x == r) for r in range(n_reg) if use[r]], axis=1).astype(float)  # (lags, R, N)
    counts = own.sum(axis=2)
    # rate statistic
    dr = days_r[use]
    expected = dr[None, :] * exceed.size / dr.sum()
    rate = (np.sum((counts - expected) ** 2 / expected, axis=1)
            + np.sum(((dr[None, :] - counts) - (dr[None, :] - expected)) ** 2 / (dr[None, :] - expected), axis=1))
    # joint LR statistic: regime fits by weighted batch MLE, pooled fit is the same for every rotation
    valid = counts >= min_exceedances
    w = own.reshape(-1, y.size)
    fit_rows = valid.reshape(-1)
    xi = np.zeros(w.shape[0])
    beta = np.ones(w.shape[0])
    if fit_rows.any():
        xi[fit_rows], beta[fit_rows] = fit_gpd_mle_batch(np.broadcast_to(y, (int(fit_rows.sum()), y.size)),
                                                         xi_bounds, weights=w[fit_rows])
    small = np.abs(xi) < 1e-9
    xs = np.where(small, 1.0, xi)[:, None]
    t = np.maximum(1.0 + xs * y[None, :] / beta[:, None], 1e-300)
    dens = np.where(small[:, None], -np.log(beta)[:, None] - y[None, :] / beta[:, None],
                    -np.log(beta)[:, None] - (1.0 + 1.0 / xs) * np.log(t))
    ll_rows = np.sum(dens * w, axis=1).reshape(counts.shape)
    pooled = fit_gpd_mle(y, xi_bounds)
    # regimes too small to fit keep the pooled parameters, so they add nothing to the statistic
    pz = 1.0 + pooled.xi * y / pooled.beta
    pooled_dens = (-np.log(pooled.beta) - y / pooled.beta if abs(pooled.xi) < 1e-9
                   else -np.log(pooled.beta) - (1.0 + 1.0 / pooled.xi) * np.log(pz))
    ll_pool_rows = (own * pooled_dens[None, None, :]).sum(axis=2)
    lr = 2.0 * np.sum(np.where(valid, ll_rows - ll_pool_rows, 0.0), axis=1)
    lr = np.maximum(lr, 0.0)
    m = shifts.size
    if m == 0:
        return {"joint": float("nan"), "rate": float("nan"), "n_shift": 0}
    return {"joint": float((1 + np.sum(lr[1:] >= lr[0] - 1e-10)) / (m + 1)),
            "rate": float((1 + np.sum(rate[1:] >= rate[0] - 1e-10)) / (m + 1)),
            "n_shift": int(m), "lr_stat": float(lr[0]), "rate_stat": float(rate[0])}
