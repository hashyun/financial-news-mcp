"""Joint return scenarios by regime: two engines over the same margins.

Common steps
------------
1. Each asset's returns are standardised by a volatility filter
   (``volfilter.py``), giving residual vectors Z_t.
2. Margins are semi-parametric: empirical in the middle, GPD in both tails
   (as McNeil & Frey 2000 do for the residual distribution).
3. Residuals are scaled by a volatility level: the regime's typical level
   (root mean square of the filtered variance on regime days) or the current
   one-day forecast.

``engine="fhs"`` (default) - filtered historical simulation.  Whole residual
*vectors* are resampled from the days in the regime (Barone-Adesi,
Giannopoulos & Vosper 1999, J. Futures Markets 19).  A sampled day's rank in
each margin is jittered uniformly inside its rank cell and mapped through the
semi-parametric quantile function, so the most extreme historical day can
produce residuals beyond the historical extreme while the empirical copula is
preserved - including asymmetric and pair-specific tail dependence.  No
dependence parameter is estimated.  The cost: joint tail events are only those
combinations of ranks that occurred in the regime's history.

``engine="t_copula"`` - a Student-t copula fitted to the regime's residual
vectors (``copula.py``): correlation from Kendall's tau and degrees of freedom
by maximum likelihood, both regime-specific.  It can produce joint extremes
that never occurred, at the price of one tail-dependence parameter for all
pairs and symmetric tails.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .copula import TCopula, fit_t_copula
from .pot import TailFit, fit_pot
from .volfilter import vol_filter


# --------------------------------------------------------------------------- #
# volatility-filtered panel
# --------------------------------------------------------------------------- #
@dataclass
class FilteredPanel:
    resid: pd.DataFrame
    sigma: pd.DataFrame
    sigma_next: pd.Series
    mu: pd.Series
    model: str


def filter_panel(returns: pd.DataFrame, model: str = "ewma", burn_in: int = 20, **kwargs) -> FilteredPanel:
    """Apply the volatility filter to every column; the first ``burn_in`` rows are dropped."""
    resid, sigma, nxt, mu = {}, {}, {}, {}
    for col in returns.columns:
        f = vol_filter(returns[col].to_numpy(dtype=float), model, **kwargs)
        resid[col], sigma[col], nxt[col], mu[col] = f.resid, f.sigma, f.sigma_next, f.mu_next
    idx = returns.index
    return FilteredPanel(
        resid=pd.DataFrame(resid, index=idx).iloc[burn_in:],
        sigma=pd.DataFrame(sigma, index=idx).iloc[burn_in:],
        sigma_next=pd.Series(nxt),
        mu=pd.Series(mu),
        model=model,
    )


# --------------------------------------------------------------------------- #
# semi-parametric margin
# --------------------------------------------------------------------------- #
@dataclass
class Margin:
    """Empirical body with GPD tails; ``ppf`` maps uniforms to residuals."""

    sorted_z: np.ndarray = field(repr=False)
    lower: TailFit | None  # tail of -z (losses)
    upper: TailFit | None  # tail of z (gains)

    def ppf(self, u: np.ndarray) -> np.ndarray:
        u = np.clip(np.asarray(u, dtype=float), 1e-12, 1.0 - 1e-12)
        n = self.sorted_z.size
        out = np.interp(u, (np.arange(n) + 0.5) / n, self.sorted_z)
        if self.lower is not None:
            m = u < self.lower.zeta
            if m.any():
                out[m] = -np.asarray(self.lower.var(1.0 - u[m]))
        if self.upper is not None:
            m = u > 1.0 - self.upper.zeta
            if m.any():
                out[m] = np.asarray(self.upper.var(u[m]))
        return out


def fit_margin(z: np.ndarray, tail_frac: float = 0.10, min_exceedances: int = 20,
               xi_bounds: tuple[float, float] = (-0.5, 0.9)) -> Margin:
    """Fit GPD tails to both ends of a residual sample.

    The shape is capped below 1 (default 0.9) so simulated scenarios have a
    finite mean; a tail with too few exceedances stays empirical.
    """
    z = np.asarray(z, dtype=float)
    z = z[np.isfinite(z)]
    lower = upper = None
    if z.size * tail_frac >= min_exceedances:
        try:
            lower = fit_pot(-z, quantile=1.0 - tail_frac, xi_bounds=xi_bounds)
            upper = fit_pot(z, quantile=1.0 - tail_frac, xi_bounds=xi_bounds)
        except ValueError:
            lower = upper = None
    return Margin(np.sort(z), lower, upper)


# --------------------------------------------------------------------------- #
# scenario generation
# --------------------------------------------------------------------------- #
@dataclass
class ScenarioSet:
    returns: np.ndarray = field(repr=False)  # (n_sims, n_assets) simple one-day returns
    assets: list[str]
    regime: str
    vol_mode: str
    sigma: pd.Series
    n_pool: int  # historical days the residual vectors were drawn from
    pooled_fallback: bool = False
    engine: str = "fhs"
    copula: TCopula | None = None  # the fitted copula when engine="t_copula"

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.returns, columns=self.assets)


def simulate_scenarios(
    panel: FilteredPanel,
    labels: pd.Series | None = None,
    regime: str | None = None,
    n_sims: int = 10000,
    vol_mode: str = "regime",
    tail_frac: float = 0.10,
    mean: str = "zero",
    min_pool: int = 250,
    seed: int | None = 0,
    engine: str = "fhs",
    copula: TCopula | None = None,
    dependence_days: int = 1,
    pool_rows: np.ndarray | None = None,
) -> ScenarioSet:
    """Draw joint one-day return scenarios for one regime (see module docstring).

    ``vol_mode="regime"`` scales by the regime's root-mean-square filtered
    volatility; ``"current"`` by the one-day-ahead forecast.  ``mean="zero"``
    adds no drift (sample means of daily returns are mostly noise);
    ``"sample"`` adds each asset's filter mean.  If the regime has fewer than
    ``min_pool`` days, all days are used and ``pooled_fallback`` is set.

    ``engine`` picks the dependence model (module docstring).  For the t
    copula, ``copula`` passes a fit made elsewhere, and ``dependence_days=2``
    estimates the copula from two-day residual sums (margins stay one-day):
    a crude remedy when markets close at different times, see
    ``data.align_closes``.  ``pool_rows`` (indices into the regime's days)
    replaces the pool by a resample of itself; the weight-stability bootstrap
    uses it.
    """
    rng = np.random.default_rng(seed)
    resid, sigma = panel.resid, panel.sigma
    fallback = False
    if labels is not None and regime is not None:
        mask = (labels.reindex(resid.index) == regime).to_numpy()
        if mask.sum() < min_pool:
            mask = np.ones(len(resid), dtype=bool)
            fallback = True
    else:
        mask = np.ones(len(resid), dtype=bool)
    z = resid.to_numpy()[mask]
    sig_pool = sigma.to_numpy()[mask]
    if pool_rows is not None:
        z, sig_pool = z[pool_rows], sig_pool[pool_rows]
    n_pool, d = z.shape
    if vol_mode == "current":
        scale = panel.sigma_next.reindex(resid.columns).to_numpy(dtype=float)
    elif vol_mode == "regime":
        scale = np.sqrt(np.mean(sig_pool ** 2, axis=0))
    else:
        raise ValueError(f"unknown vol_mode: {vol_mode}")
    drift = panel.mu.reindex(resid.columns).to_numpy(dtype=float) if mean == "sample" else np.zeros(d)

    sims = np.empty((n_sims, d))
    if engine == "fhs":
        days = rng.integers(0, n_pool, size=n_sims)
        for j in range(d):
            margin = fit_margin(z[:, j], tail_frac=tail_frac)
            ranks = stats.rankdata(z[:, j], method="ordinal")  # 1..n_pool
            u = (ranks[days] - rng.uniform(size=n_sims)) / n_pool
            sims[:, j] = drift[j] + scale[j] * margin.ppf(u)
    elif engine == "t_copula":
        if copula is None:
            dep = z
            if dependence_days > 1:
                full = resid.rolling(dependence_days).sum().to_numpy()[mask]
                if pool_rows is not None:
                    full = full[pool_rows]
                dep = full[np.all(np.isfinite(full), axis=1)]
            copula = fit_t_copula(dep, names=[str(c) for c in resid.columns])
        u_sim = copula.simulate(n_sims, rng)
        for j in range(d):
            sims[:, j] = drift[j] + scale[j] * fit_margin(z[:, j], tail_frac=tail_frac).ppf(u_sim[:, j])
    else:
        raise ValueError(f"unknown scenario engine: {engine}")
    return ScenarioSet(
        returns=np.expm1(sims),  # filtered series are log returns
        assets=[str(c) for c in resid.columns],
        regime=str(regime) if regime is not None else "all",
        vol_mode=vol_mode,
        sigma=pd.Series(scale, index=resid.columns),
        n_pool=int(n_pool),
        pooled_fallback=fallback,
        engine=engine,
        copula=copula,
    )
