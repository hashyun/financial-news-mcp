"""Joint return scenarios by regime: filtered historical simulation with GPD tails.

Method
------
1. Each asset's returns are standardised by a volatility filter
   (``volfilter.py``), giving residual vectors Z_t.
2. Scenarios for regime r resample whole residual *vectors* from the days in
   regime r (filtered historical simulation: Barone-Adesi, Giannopoulos &
   Vosper 1999, J. Futures Markets 19).  Resampling vectors keeps the
   cross-asset dependence seen on those days, including asymmetric and
   pair-specific tail dependence.
3. Margins are semi-parametric: empirical in the middle, GPD in both tails
   (as McNeil & Frey 2000 do for the residual distribution).  A sampled
   day's rank in each margin is jittered uniformly inside its rank cell and
   mapped through the semi-parametric quantile function, so the most extreme
   historical day can produce residuals beyond the historical extreme while
   ranks, and therefore the empirical copula, are preserved.
4. Residuals are scaled by a volatility level: the regime's typical level
   (root mean square of the filtered variance on regime days) or the current
   one-day forecast.

No copula parameters are estimated.  The cost: joint tail events are only
those combinations of ranks that occurred in the regime's history.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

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
        resid[col], sigma[col], nxt[col], mu[col] = f.resid, f.sigma, f.sigma_next, f.mu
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
) -> ScenarioSet:
    """Draw joint one-day return scenarios for one regime (see module docstring).

    ``vol_mode="regime"`` scales by the regime's root-mean-square filtered
    volatility; ``"current"`` by the one-day-ahead forecast.  ``mean="zero"``
    adds no drift (sample means of daily returns are mostly noise);
    ``"sample"`` adds each asset's filter mean.  If the regime has fewer than
    ``min_pool`` days, all days are used and ``pooled_fallback`` is set.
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
    n_pool, d = z.shape
    if vol_mode == "current":
        scale = panel.sigma_next.reindex(resid.columns).to_numpy(dtype=float)
    elif vol_mode == "regime":
        scale = np.sqrt(np.mean(sigma.to_numpy()[mask] ** 2, axis=0))
    else:
        raise ValueError(f"unknown vol_mode: {vol_mode}")
    drift = panel.mu.reindex(resid.columns).to_numpy(dtype=float) if mean == "sample" else np.zeros(d)

    days = rng.integers(0, n_pool, size=n_sims)
    sims = np.empty((n_sims, d))
    for j in range(d):
        margin = fit_margin(z[:, j], tail_frac=tail_frac)
        ranks = stats.rankdata(z[:, j], method="ordinal")  # 1..n_pool
        u = (ranks[days] - rng.uniform(size=n_sims)) / n_pool
        sims[:, j] = drift[j] + scale[j] * margin.ppf(u)
    return ScenarioSet(
        returns=np.expm1(sims),  # filtered series are log returns
        assets=[str(c) for c in resid.columns],
        regime=str(regime) if regime is not None else "all",
        vol_mode=vol_mode,
        sigma=pd.Series(scale, index=resid.columns),
        n_pool=int(n_pool),
        pooled_fallback=fallback,
    )
