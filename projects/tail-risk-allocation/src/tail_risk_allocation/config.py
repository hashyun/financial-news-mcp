"""Configuration: defaults merged with an optional YAML file."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULT_CONFIG: dict = {
    "data": {
        "source": "yahoo",  # yahoo | fdr | csv | synthetic
        "start": "2005-01-01",
        "end": None,
        "path": None,  # wide CSV for source=csv
        "cache_dir": "data",
        # "close": "us" marks a market that closes after Seoul; with async_method "lag" those columns
        # are paired with the previous date (data.align_closes).  No tag = no alignment.
        "async_method": "lag",  # lag | none
        "assets": [
            {"name": "KOSPI", "ticker": "^KS11", "class": "equity", "close": "kr"},
            {"name": "SP500", "ticker": "^GSPC", "class": "equity", "close": "us"},
            {"name": "UST_7_10Y", "ticker": "IEF", "class": "bond", "close": "us"},
            {"name": "UST_20Y", "ticker": "TLT", "class": "bond", "close": "us"},
            {"name": "GOLD", "ticker": "GLD", "class": "alt", "close": "us"},
        ],
    },
    "epu": {
        "source": "fred",  # fred | csv | synthetic
        "series": "USEPUINDXD",
        "path": None,
        "smooth_days": 21,
        "lag_days": 1,
    },
    "regimes": {"quantiles": [0.5, 0.8], "names": ["calm", "elevated", "stress"]},
    "evt": {
        "levels": [0.99, 0.995],
        # forward_stop: ordered Anderson-Darling tests + ForwardStop (default)
        # strong_stop | quantile | stability (version-1 heuristic, kept so old configs still run)
        "threshold_method": "forward_stop",
        "threshold_alpha": 0.10,
        "threshold_bootstrap": 200,  # parametric bootstrap replicates per candidate threshold
        "threshold_quantile": 0.90,
        "threshold_min_exceedances": 100,  # pooled exceedances a candidate threshold must leave
        "min_exceedances": 25,  # per regime; below this the hard-regime fit borrows the pooled GPD
        "ci_level": 0.95,
        "lr_bootstrap": 200,  # parametric bootstrap for the (xi, beta) test
        "shape_bootstrap": 100,  # and for the xi-only test (slower per replicate)
        "shift_tests": 199,  # circular shifts for the dependence-robust p-values (0 = off)
        "vol_model": "ar1_garch",  # one-day-ahead conditional EVT: ar1_garch | ar1_garch_t | garch | ewma
    },
    # partial pooling of regime tails; None = chosen out of sample by the walk-forward
    "pooling": {"lam_gpd": None, "lam_rate": None, "smooth_lam_gpd": None, "smooth_lam_rate": None},
    "tree": {"criterion": "permutation", "max_depth": 2, "min_exceedances": 30, "change_days": 63,
             "n_perm": 199, "permutation": "shift", "alpha": 0.05, "honest": False},
    "dependence": {"level": 0.95, "block": 10, "copula_bootstrap": 60},
    "scenarios": {"n_sims": 20000, "vol_model": "ewma", "tail_frac": 0.10, "seed": 11,
                  "engine": "fhs"},  # fhs | t_copula (the report shows both side by side)
    "allocation": {
        "level": 0.975,
        "lower": 0.0,
        "upper": 0.40,  # per-asset cap for the capped min-CVaR weights
        "budgets": None,  # e.g. {KOSPI: 0.3, ...}; default equal
        "lp_max_scenarios": None,  # None = every scenario (cutting-plane solver); a number = random subset
        "min_effective_fraction": 0.8,  # diversified min-CVaR: effective holdings >= this share of the asset count
        "stability_bootstrap": 40,  # block-bootstrap resamples for the weight noise bands (0 = off)
        "stability_block": 10,
        "previous_weights": None,  # {asset: weight}; else last --json output; else recomputed as of lookback_days ago
        "lookback_days": 21,
        "turnover_band": 0.02,  # do not trade if the whole move is smaller than this
        "max_turnover": 0.20,  # two-sided cap per update
    },
    "backtest": {"window": 1000, "step": 21, "levels": [0.99, 0.995], "methods": None,  # None = all
                 "selection_step": 63,  # refit spacing of the per-asset runs that choose the shrinkage
                 "n_sim": 2000},
    "synthetic": {"n_days": 5040, "end": "2025-12-31", "seed": 7, "world": "skewed"},
}

DEMO_ASSETS = [
    {"name": "KR_EQ", "ticker": "KR_EQ", "class": "equity"},
    {"name": "US_EQ", "ticker": "US_EQ", "class": "equity"},
    {"name": "KR_BOND", "ticker": "KR_BOND", "class": "bond"},
    {"name": "US_BOND", "ticker": "US_BOND", "class": "bond"},
    {"name": "CREDIT", "ticker": "CREDIT", "class": "credit"},
    {"name": "GOLD", "ticker": "GOLD", "class": "alt"},
]


def _merge(base: dict, extra: dict) -> dict:
    for key, val in extra.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            _merge(base[key], val)
        else:
            base[key] = val
    return base


def load_config(path: str | Path | None = None, demo: bool = False) -> dict:
    """Defaults, overridden by the YAML file if given; ``demo`` switches every source to synthetic."""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path is not None:
        extra = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        _merge(cfg, extra)
    if demo:
        cfg["data"]["source"] = "synthetic"
        cfg["data"]["assets"] = copy.deepcopy(DEMO_ASSETS)
        cfg["data"]["start"] = None
        cfg["data"]["end"] = None
        cfg["epu"]["source"] = "synthetic"
    return cfg
