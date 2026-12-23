"""'My portfolio' mode: tail risk of actual holdings, current regime against the calm one.

Holdings are read from a YAML file that stays out of version control
(``portfolio.local.yaml``).  The portfolio's loss history is a pseudo-history:
today's weights applied to past returns.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .allocation import es_contributions, portfolio_var_es
from .conditional import fit_conditional_evt
from .pot import es_ci_profile, var_ci_profile
from .regimes import RegimeLabels, RegimeTails, fit_regime_tails, lr_test_equal_tails
from .scenarios import filter_panel, simulate_scenarios
from .threshold import select_threshold

CASH = "CASH"


@dataclass
class Holding:
    name: str
    ticker: str
    value: float
    demo_asset: str | None = None

    @property
    def is_cash(self) -> bool:
        return self.ticker.upper() == CASH


@dataclass
class Portfolio:
    holdings: list[Holding]
    base_currency: str = "KRW"

    @property
    def total(self) -> float:
        return float(sum(h.value for h in self.holdings))

    @property
    def weights(self) -> pd.Series:
        return pd.Series({h.name: h.value / self.total for h in self.holdings})

    def tickers(self, demo: bool = False) -> dict[str, str]:
        """name -> data key for the risky holdings (synthetic asset name in demo mode)."""
        out = {}
        for h in self.holdings:
            if h.is_cash:
                continue
            if demo and not h.demo_asset:
                raise ValueError(f"holding '{h.name}' needs demo_asset to run with --demo")
            out[h.name] = h.demo_asset if demo else h.ticker
        return out


def load_portfolio(path: str | Path) -> Portfolio:
    """Read holdings from YAML (see ``examples/portfolio.example.yaml``)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    items = raw.get("holdings") or []
    if not items:
        raise ValueError(f"no holdings in {path}")
    holdings = []
    for it in items:
        value = float(it.get("value", it.get("weight", 0.0)))
        if value <= 0:
            raise ValueError(f"holding {it.get('name')} needs a positive value (or weight)")
        ticker = str(it.get("ticker", CASH))
        holdings.append(Holding(str(it.get("name", ticker)), ticker, value, it.get("demo_asset")))
    return Portfolio(holdings, str(raw.get("base_currency", "KRW")))


@dataclass
class PortfolioReport:
    weights: pd.Series
    total: float
    currency: str
    threshold_quantile: float
    tails: RegimeTails
    risk: pd.DataFrame  # index (regime, level): VaR, ES with interval ends, as fractions
    conditional: pd.DataFrame  # index level: one-day-ahead VaR, ES given current volatility
    contributions: pd.DataFrame  # per holding: weight, ES share now, ES share in calm regime
    test: object
    current: str
    calm: str
    sample: tuple[pd.Timestamp, pd.Timestamp, int]
    notes: list[str] = field(default_factory=list)


def portfolio_returns(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Simple daily return of fixed weights applied to log-return columns (cash earns zero)."""
    w = weights.reindex(returns.columns).to_numpy(dtype=float)
    return pd.Series(np.expm1(returns.to_numpy()) @ w, index=returns.index, name="portfolio")


def analyse_portfolio(
    portfolio: Portfolio,
    returns: pd.DataFrame,
    regimes: RegimeLabels,
    levels: tuple[float, ...] = (0.99, 0.995),
    ci_level: float = 0.95,
    threshold_method: str = "stability",
    threshold_quantile: float = 0.90,
    threshold_min_exceedances: int = 100,
    min_exceedances: int = 25,
    vol_model: str = "ewma",
    cond_vol_model: str = "ewma",
    n_sims: int = 20000,
    contribution_level: float = 0.99,
    seed: int = 0,
) -> PortfolioReport:
    """EVT VaR/ES of the portfolio by regime and each holding's share of tail risk.

    * VaR and ES by regime: POT on the pseudo-history of portfolio losses with
      a common threshold and regime-specific GPD, profile-likelihood intervals.
    * One-day-ahead figures: conditional EVT on the same series (``cond_vol_model``).
    * ``vol_model`` is the filter behind the contribution scenarios.
    * Contributions: Euler ES contributions on regime scenarios
      (``scenarios.simulate_scenarios``).  They are shares of the scenario ES,
      which is close to but not identical to the univariate EVT figure.
    """
    weights = portfolio.weights
    risky = [c for c in returns.columns if c in weights.index]
    w_risky = weights.reindex(risky)
    pr = portfolio_returns(returns[risky], w_risky)
    labels = regimes.labels.reindex(pr.index)
    keep = labels.notna().to_numpy()
    pr, labels = pr[keep], labels[keep]
    loss = -pr.to_numpy()

    choice = select_threshold(loss, method=threshold_method, quantile=threshold_quantile,
                              min_exceedances=threshold_min_exceedances)
    tails = fit_regime_tails(loss, labels.to_numpy(), choice.threshold, regimes.names,
                             min_exceedances=min_exceedances)
    current = str(labels.iloc[-1])
    calm = regimes.names[0]
    rows = {}
    for name, fit in tails.by_regime.items():
        for q in levels:
            if q < 1.0 - fit.zeta:
                continue
            v_lo, v_hi = var_ci_profile(fit, q, ci_level)
            e_lo, e_hi = es_ci_profile(fit, q, ci_level)
            rows[(name, q)] = {"VaR": fit.var(q), "VaR_lo": v_lo, "VaR_hi": v_hi,
                               "ES": fit.es(q), "ES_lo": e_lo, "ES_hi": e_hi,
                               "n": fit.n, "n_exc": fit.n_exc, "xi": fit.xi,
                               "pooled_params": fit.pooled_params}
    risk = pd.DataFrame(rows).T
    risk.index.names = ["regime", "level"]

    cond = fit_conditional_evt(np.log1p(pr.to_numpy()), vol_model=cond_vol_model)
    conditional = pd.DataFrame(
        {q: {"VaR": cond.var(q), "ES": cond.es(q)} for q in levels}).T
    conditional.attrs["sigma_next"] = cond.filt.sigma_next

    panel = filter_panel(returns[risky].loc[pr.index], model=vol_model)
    w_vec = w_risky.to_numpy(dtype=float)
    shares = {}
    notes = []
    for tag, regime, mode in (("current", current, "current"), ("calm", calm, "regime")):
        sc = simulate_scenarios(panel, labels, regime, n_sims=n_sims, vol_mode=mode, seed=seed)
        if sc.pooled_fallback:
            notes.append(f"{regime}: too few days for a regime scenario pool, all days used")
        rc = es_contributions(sc.returns, w_vec, contribution_level)
        _, es_p = portfolio_var_es(sc.returns, w_vec, contribution_level)
        stand = np.array([portfolio_var_es(sc.returns[:, [j]], np.ones(1), contribution_level)[1]
                          for j in range(len(risky))])
        shares[f"ES_contrib_{tag}"] = pd.Series(rc, index=risky)
        shares[f"ES_share_{tag}"] = pd.Series(rc / es_p, index=risky)
        shares[f"standalone_ES_{tag}"] = pd.Series(stand, index=risky)
    contributions = pd.DataFrame({"weight": weights, **shares}).reindex(weights.index).fillna(
        {c: 0.0 for c in shares})
    test = lr_test_equal_tails(tails.excesses(), "joint", n_boot=0)
    return PortfolioReport(
        weights=weights, total=portfolio.total, currency=portfolio.base_currency,
        threshold_quantile=choice.quantile, tails=tails, risk=risk, conditional=conditional,
        contributions=contributions, test=test, current=current, calm=calm,
        sample=(pr.index[0], pr.index[-1], len(pr)), notes=notes,
    )
