"""Conditional EVT: POT on volatility-filtered residuals.

McNeil & Frey (2000), "Estimation of tail-related risk measures for
heteroscedastic financial time series: an extreme value approach",
J. Empirical Finance 7, 271-300.  Two steps:

1. filter returns r_t = mu_t + sigma_t Z_t with AR(1)-GARCH(1,1) fitted by
   Gaussian quasi-maximum likelihood (the default here, ``ar1_garch``, as in
   the paper; ``garch`` with a constant mean and ``ewma`` remain available);
2. fit the GPD tail to the losses -Z_t, giving quantile z_q and shortfall
   ES_q(Z) of the residual distribution.

One-day-ahead risk measures for the loss L = -r:

    VaR_q = -mu_{t+1} + sigma_{t+1} z_q,      ES_q = -mu_{t+1} + sigma_{t+1} ES_q(Z).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pot import TailFit, fit_pot
from .volfilter import VolFilterResult, vol_filter


@dataclass
class ConditionalEVT:
    filt: VolFilterResult
    tail: TailFit  # tail of -residuals

    def var(self, q: float, sigma: float | None = None) -> float:
        s = self.filt.sigma_next if sigma is None else sigma
        return float(-self.filt.mu_next + s * self.tail.var(q))

    def es(self, q: float, sigma: float | None = None) -> float:
        s = self.filt.sigma_next if sigma is None else sigma
        return float(-self.filt.mu_next + s * self.tail.es(q))


def fit_conditional_evt(
    returns: np.ndarray,
    vol_model: str = "ar1_garch",
    threshold_quantile: float = 0.90,
    burn_in: int = 20,
    **filter_kwargs,
) -> ConditionalEVT:
    """Fit the two-step McNeil-Frey estimator to a return series.

    ``threshold_quantile`` = 0.90 matches their choice of the 100 largest
    residual losses in a window of 1000.  The first ``burn_in`` residuals are
    dropped from the tail fit because they depend on the filter's start value.
    """
    filt = vol_filter(np.asarray(returns, dtype=float), vol_model, **filter_kwargs)
    z_loss = -filt.resid[burn_in:]
    tail = fit_pot(z_loss, quantile=threshold_quantile)
    return ConditionalEVT(filt=filt, tail=tail)
