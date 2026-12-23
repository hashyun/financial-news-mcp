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
        "assets": [
            {"name": "KOSPI", "ticker": "^KS11", "class": "equity"},
            {"name": "SP500", "ticker": "^GSPC", "class": "equity"},
            {"name": "UST_7_10Y", "ticker": "IEF", "class": "bond"},
            {"name": "UST_20Y", "ticker": "TLT", "class": "bond"},
            {"name": "GOLD", "ticker": "GLD", "class": "alt"},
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
        "threshold_method": "stability",  # stability | quantile
        "threshold_quantile": 0.90,
        "threshold_min_exceedances": 100,  # pooled exceedances a candidate threshold must leave
        "min_exceedances": 25,  # per regime; below this the regime borrows the pooled GPD
        "ci_level": 0.95,
        "lr_bootstrap": 200,
        "vol_model": "garch",  # for the one-day-ahead conditional EVT table
    },
    "tree": {"criterion": "bic", "max_depth": 2, "min_exceedances": 30, "change_days": 63},
    "dependence": {"level": 0.95},
    "scenarios": {"n_sims": 20000, "vol_model": "ewma", "tail_frac": 0.10, "seed": 11},
    "allocation": {
        "level": 0.975,
        "lower": 0.0,
        "upper": 0.40,  # per-asset cap for the min-CVaR weights
        "budgets": None,  # e.g. {KOSPI: 0.3, ...}; default equal
        "lp_max_scenarios": 8000,
    },
    "backtest": {"window": 1000, "step": 21, "levels": [0.99, 0.995]},
    "synthetic": {"n_days": 5040, "end": "2025-12-31", "seed": 7},
}

DEMO_ASSETS = [
    {"name": "KR_EQ", "ticker": "KR_EQ", "class": "equity"},
    {"name": "US_EQ", "ticker": "US_EQ", "class": "equity"},
    {"name": "KR_BOND", "ticker": "KR_BOND", "class": "bond"},
    {"name": "US_BOND", "ticker": "US_BOND", "class": "bond"},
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
