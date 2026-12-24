"""Error rates of the automated threshold rules.

Part 1 - exact GPD sample: every candidate threshold is valid, so any rejection
of the lowest candidate is a false rejection.
Part 2 - spliced sample: standard normal below its ``p0`` quantile, GPD(xi, beta)
above it with beta chosen so the density is continuous.  The GPD holds exactly
above the p0 quantile and not below, so the "true" lowest valid threshold is known.

Usage:  python studies/threshold_study.py [--reps 500] [--seed 20261224]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy import stats

from _util import md_table, save

from tail_risk_allocation.gpd import gpd_ppf, gpd_rvs
from tail_risk_allocation.pot import fit_pot, gpd_es, gpd_var
from tail_risk_allocation.threshold import (DEFAULT_QUANTILES, forward_stop, gof_threshold_table,
                                            stability_screen, strong_stop)

RULES = {
    "ForwardStop a=0.05": lambda t: forward_stop(t["p_ad"].to_numpy(), 0.05),
    "ForwardStop a=0.10": lambda t: forward_stop(t["p_ad"].to_numpy(), 0.10),
    "ForwardStop a=0.20": lambda t: forward_stop(t["p_ad"].to_numpy(), 0.20),
    "ForwardStop a=0.10 (CvM)": lambda t: forward_stop(t["p_cvm"].to_numpy(), 0.10),
    "ForwardStop a=0.10 (NC score test)": lambda t: forward_stop(t["p_nc"].to_numpy(), 0.10),
    "StrongStop a=0.10": lambda t: strong_stop(t["p_ad"].to_numpy(), 0.10),
    "v1 heuristic z=2.5": lambda t: int(np.flatnonzero(stability_screen(t, 2.5)["accepted"].to_numpy())[0]),
}


FALLBACK = 0.90  # select_threshold falls back to this fixed quantile when every candidate is rejected


def chosen_quantile(k) -> np.ndarray:
    """Quantile actually used after k leading rejections (the v1 heuristic never rejects all)."""
    k = np.asarray(k)
    m = len(DEFAULT_QUANTILES)
    return np.where(k >= m, FALLBACK, DEFAULT_QUANTILES[np.minimum(k, m - 1)])


def spliced_sample(n: int, p0: float, xi: float, rng: np.random.Generator) -> tuple[np.ndarray, float, float]:
    """Normal body below the p0 quantile, GPD tail above, continuous density at the join."""
    u0 = float(stats.norm.ppf(p0))
    beta = (1.0 - p0) / float(stats.norm.pdf(u0))
    u = rng.uniform(size=n)
    body = stats.norm.ppf(np.minimum(u, p0 - 1e-12))
    tail = u0 + gpd_ppf(np.clip((u - p0) / (1.0 - p0), 0.0, 1.0 - 1e-15), xi, beta)
    return np.where(u < p0, body, tail), u0, beta


def part1(reps: int, n: int, xi: float, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    picks = {name: [] for name in RULES}
    pvals = {"p_ad": [], "p_cvm": [], "p_nc": []}
    for _ in range(reps):
        tab = gof_threshold_table(gpd_rvs(xi, 1.0, n, rng), n_boot=200, seed=int(rng.integers(1 << 31)), with_nc=True)
        for key in pvals:
            pvals[key].append(tab[key].to_numpy())
        for name, rule in RULES.items():
            picks[name].append(rule(tab))
    m = len(DEFAULT_QUANTILES)
    rows = []
    for name, k in picks.items():
        k = np.asarray(k)
        rows.append({"rule": name, "lowest rejected": float(np.mean(k >= 1)),
                     "3+ candidates rejected": float(np.mean(k >= 3)),
                     "all rejected": float(np.mean(k >= m)),
                     "mean chosen quantile": float(np.mean(chosen_quantile(k)))})
    size = []
    label = {"p_ad": "Anderson-Darling (bootstrap p)", "p_cvm": "Cramer-von Mises (bootstrap p)",
             "p_nc": "Northrop-Coleman score test"}
    for key, arr in pvals.items():
        a = np.asarray(arr)[:, :-1]  # the highest candidate has no NC test
        size.append({"single test": label[key], "rejects at 5%, lowest candidate": float(np.mean(a[:, 0] <= 0.05)),
                     "rejects at 5%, average over candidates": float(np.mean(a <= 0.05)),
                     "rejects at 10%, average over candidates": float(np.mean(a <= 0.10))})
    return pd.DataFrame(rows), pd.DataFrame(size)


def part2(reps: int, n: int, p0: float, xi: float, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    q = 0.995
    m = len(DEFAULT_QUANTILES)
    picks = {name: [] for name in RULES}
    est: dict[str, list[tuple[float, float]]] = {name: [] for name in
                                                 ["ForwardStop a=0.10", "ForwardStop a=0.10 (NC score test)",
                                                  "v1 heuristic z=2.5", "fixed 80%", "fixed 90% (truth)",
                                                  "fixed 95%"]}
    truth = None
    for _ in range(reps):
        x, u0, beta = spliced_sample(n, p0, xi, rng)
        truth = (gpd_var(q, u0, xi, beta, 1.0 - p0), gpd_es(q, u0, xi, beta, 1.0 - p0))
        tab = gof_threshold_table(x, n_boot=200, seed=int(rng.integers(1 << 31)), with_nc=True)
        for name, rule in RULES.items():
            k = rule(tab)
            picks[name].append(k)
            if name in est:
                f = (fit_pot(x, quantile=FALLBACK) if k >= m
                     else fit_pot(x, threshold=float(tab["threshold"].iloc[k])))
                est[name].append((f.var(q), f.es(q)))
        for name, lev in (("fixed 80%", 0.80), ("fixed 90% (truth)", 0.90), ("fixed 95%", 0.95)):
            f = fit_pot(x, quantile=lev)
            est[name].append((f.var(q), f.es(q)))
    rows = []
    for name, k in picks.items():
        chosen = chosen_quantile(k)
        rows.append({"rule": name,
                     "too low (< p0 - 2 steps)": float(np.mean(chosen < p0 - 0.025 - 1e-9)),
                     "within 2 steps of p0": float(np.mean(np.abs(chosen - p0) <= 0.025 + 1e-9)),
                     "too high (> p0 + 2 steps)": float(np.mean(chosen > p0 + 0.025 + 1e-9)),
                     "all rejected": float(np.mean(np.asarray(k) >= m)),
                     "median chosen": float(np.median(chosen))})
    acc = []
    for name, vals in est.items():
        a = np.asarray(vals)
        rel = a / np.asarray(truth) - 1.0
        es_ok = np.isfinite(rel[:, 1])
        acc.append({"threshold": name,
                    "VaR 99.5% bias": float(rel[:, 0].mean()), "VaR 99.5% RMSE": float(np.sqrt(np.mean(rel[:, 0] ** 2))),
                    "ES 99.5% median error": float(np.median(rel[es_ok, 1])),
                    "ES 99.5% RMSE": float(np.sqrt(np.mean(rel[es_ok, 1] ** 2)))})
    return pd.DataFrame(rows), pd.DataFrame(acc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    t1, size = part1(args.reps, 3000, 0.2, rng)
    save(t1, "threshold_exact_gpd")
    save(size, "threshold_test_size")
    print(f"\nPart 1: exact GPD(xi=0.2), n=3000, 15 candidates (80%..97.5%), {args.reps} reps, seed {args.seed}\n")
    print(md_table(t1))
    print("\nSize of the individual tests on the same samples (every null is true)\n")
    print(md_table(size))
    t2, acc = part2(args.reps, 5000, 0.90, 0.3, rng)
    save(t2, "threshold_spliced_choice")
    save(acc, "threshold_spliced_accuracy")
    print(f"\nPart 2: normal body + GPD(xi=0.3) tail above the 90% quantile, n=5000, {args.reps} reps\n")
    print(md_table(t2))
    print("\nRelative error of the 99.5% estimates against the known truth\n")
    print(md_table(acc))
    print(f"\n[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
