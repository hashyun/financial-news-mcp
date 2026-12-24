"""How much of a weight difference is sampling noise?

The weights in the report come from one scenario set built on one history.
``weight_stability`` rebuilds the scenario set from block-bootstrap resamples
of the regime's days (circular blocks, to keep volatility clusters together;
Politis & Romano 1992) and recomputes every allocation rule on each resample.
The spread of the recomputed weights is the noise band; a difference between
two rules, or between this month and last month, that sits inside the band is
not something to trade on.

What the band does not include: uncertainty about the regime label itself,
about the volatility forecast, and about the model (filter, margins).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .scenarios import FilteredPanel, simulate_scenarios


@dataclass
class WeightStability:
    bands: pd.DataFrame  # index (method, asset): mean, lo, hi over resamples
    diffs: pd.DataFrame  # index (pair, asset): mean, lo, hi of the weight difference, and "noise" flag
    n_boot: int
    block: int
    level: float


def weight_stability(
    panel: FilteredPanel,
    labels: pd.Series | None,
    regime: str | None,
    weight_fn: Callable[[np.ndarray], dict[str, np.ndarray]],
    assets: list[str],
    pairs: tuple[tuple[str, str], ...] = (("tail_risk_budget", "erc_vol"),),
    n_boot: int = 40,
    block: int = 10,
    n_sims: int = 4000,
    level: float = 0.90,
    vol_mode: str = "current",
    tail_frac: float = 0.10,
    seed: int | None = 0,
) -> WeightStability:
    """Bootstrap bands for allocation weights (module docstring).

    ``weight_fn`` maps a scenario matrix to ``{method: weights}``.  ``pairs``
    lists (a, b) method pairs whose difference a - b gets its own band; the
    difference is flagged as noise when its band contains zero.
    """
    rng = np.random.default_rng(seed)
    resid = panel.resid
    if labels is not None and regime is not None:
        n_pool = int((labels.reindex(resid.index) == regime).sum())
        if n_pool < 250:
            n_pool = len(resid)
    else:
        n_pool = len(resid)
    reps: dict[str, list[np.ndarray]] = {}
    for b in range(n_boot):
        starts = rng.integers(0, n_pool, size=int(np.ceil(n_pool / block)))
        rows = ((starts[:, None] + np.arange(block)[None, :]) % n_pool).ravel()[:n_pool]
        sc = simulate_scenarios(panel, labels, regime, n_sims=n_sims, vol_mode=vol_mode, tail_frac=tail_frac,
                                seed=int(rng.integers(1 << 31)), pool_rows=rows)
        try:
            w = weight_fn(sc.returns)
        except (ValueError, RuntimeError):
            continue
        for name, vec in w.items():
            reps.setdefault(name, []).append(np.asarray(vec, dtype=float))
    lo_q, hi_q = (1.0 - level) / 2.0, 1.0 - (1.0 - level) / 2.0
    band_rows, diff_rows = {}, {}
    arr = {name: np.asarray(v) for name, v in reps.items()}
    for name, a in arr.items():
        for j, asset in enumerate(assets):
            band_rows[(name, asset)] = {"mean": float(a[:, j].mean()), "lo": float(np.quantile(a[:, j], lo_q)),
                                        "hi": float(np.quantile(a[:, j], hi_q))}
    for x, y in pairs:
        if x not in arr or y not in arr:
            continue
        m = min(len(arr[x]), len(arr[y]))
        d = arr[x][:m] - arr[y][:m]
        for j, asset in enumerate(assets):
            lo, hi = float(np.quantile(d[:, j], lo_q)), float(np.quantile(d[:, j], hi_q))
            diff_rows[(f"{x} - {y}", asset)] = {"mean": float(d[:, j].mean()), "lo": lo, "hi": hi,
                                                "noise": bool(lo <= 0.0 <= hi)}
    return WeightStability(pd.DataFrame(band_rows).T, pd.DataFrame(diff_rows).T, n_boot, block, level)
