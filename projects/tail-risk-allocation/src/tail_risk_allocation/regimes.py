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

from .gpd import fit_gpd_fixed_xi, fit_gpd_mle, gpd_rvs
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


def _common_shape_fit(groups: list[np.ndarray], xi_bounds: tuple[float, float]) -> tuple[float, float]:
    """MLE with one shared xi and a separate beta per group. Returns (xi, loglik)."""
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
        hits = 0
        done = 0
        for _ in range(n_boot):
            sim = [gpd_rvs(xi0, b, g.size, rng) for g, b in zip(groups, betas)]
            try:
                s, _ = _lr_stat(sim, kind, xi_bounds)
            except ValueError:
                continue
            done += 1
            hits += s >= stat
        out.pvalue_boot = (hits + 1) / (done + 1)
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
