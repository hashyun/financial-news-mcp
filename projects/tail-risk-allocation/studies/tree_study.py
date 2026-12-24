"""False-split rate, power and speed of the GPD tree before and after the changes.

A  homogeneous GPD(0.2, 1) excesses, two independent uniform covariates: any split is false.
B  clustered excesses with a persistent covariate, independent of each other, rows in time
   order: shuffling the rows ignores the serial dependence, rotating them does not.
C  planted split (xi 0.05 -> 0.45, beta 1 -> 2 at x0 <= 0.6) and a weaker scale-only split.
D  planted first split, nothing below it: how often a second, false split appears (depth 2).

Usage:  python studies/tree_study.py [--reps 400] [--seed 20261224]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy import stats

from _util import md_table, save

from tail_risk_allocation.gpd import gpd_rvs
from tail_risk_allocation.tree import GPDTree

VARIANTS = {
    "v1: bic, likelihood search": dict(criterion="bic", split_search="likelihood"),
    "v1: lrt, likelihood search": dict(criterion="lrt", split_search="likelihood"),
    "bic, score search": dict(criterion="bic"),
    "permutation + FWER (default)": dict(criterion="permutation"),
    "permutation + FWER, honest": dict(criterion="permutation", honest=True),
}


def clustered_case(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Excesses of a GARCH(1,1)-t path over its 85% quantile and an independent AR(1) covariate."""
    m = int(n / 0.15) + 200
    z = stats.t.rvs(6, size=m, random_state=rng)
    x = np.empty(m)
    s2 = 1.0
    for t in range(m):
        x[t] = np.sqrt(s2) * z[t]
        s2 = 0.02 + 0.08 * x[t] ** 2 + 0.90 * s2
    cov = np.empty(m)
    cov[0] = 0.0
    e = rng.standard_normal(m)
    for t in range(1, m):
        cov[t] = 0.98 * cov[t - 1] + e[t]
    u = np.quantile(x, 0.85)
    idx = np.flatnonzero(x > u)
    return x[idx] - u, np.column_stack([cov[idx], np.r_[np.zeros(63), cov[63:] - cov[:-63]][idx]])


def planted(n: int, rng: np.random.Generator, strong: bool = True) -> tuple[np.ndarray, np.ndarray]:
    X = rng.uniform(size=(n, 2))
    left = X[:, 0] <= 0.6
    if strong:
        y = np.where(left, gpd_rvs(0.05, 1.0, n, rng), gpd_rvs(0.45, 2.0, n, rng))
    else:
        y = np.where(left, gpd_rvs(0.2, 1.0, n, rng), gpd_rvs(0.2, 1.5, n, rng))
    return y, X


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()
    reps = args.reps
    t0 = time.time()

    rows = []
    for name, kw in VARIANTS.items():
        false_a = strong = weak = extra = 0
        located = 0
        secs = 0.0
        sub = np.random.default_rng(args.seed + 1)  # same data for every variant
        for i in range(reps):
            y0, x0 = gpd_rvs(0.2, 1.0, 300, sub), sub.uniform(size=(300, 2))
            t = time.time()
            false_a += GPDTree(seed=i, **kw).fit(y0, x0).n_leaves > 1
            secs += time.time() - t
            ys, xs = planted(400, sub, True)
            tr = GPDTree(max_depth=1, seed=i, **kw).fit(ys, xs)
            sp = tr.splits()
            ok = len(sp) == 1 and sp.variable.iloc[0] == "x0"
            strong += ok
            located += ok and abs(sp.split.iloc[0] - 0.6) <= 0.1
            yw, xw = planted(400, sub, False)
            trw = GPDTree(max_depth=1, seed=i, **kw).fit(yw, xw)
            weak += trw.n_leaves > 1 and trw.splits().variable.iloc[0] == "x0"
            yd, xd = planted(600, sub, True)
            extra += GPDTree(max_depth=2, seed=i, **kw).fit(yd, xd).n_leaves > 2
        rows.append({"variant": name, "A: false split (homogeneous)": false_a / reps,
                     "C: finds strong split": strong / reps, "C: within 0.1 of true cut": located / reps,
                     "C: finds scale-only split": weak / reps, "D: false second split": extra / reps,
                     "ms per tree (A)": 1000.0 * secs / reps})
    tab = pd.DataFrame(rows)
    save(tab, "tree_error_rates")
    print(f"\nTree study: {reps} reps, seed {args.seed}. A: n=300, C: n=400, D: n=600 excesses, 2 covariates\n")
    print(md_table(tab))

    rows = []
    for name, kw in (("v1: bic, likelihood search", dict(criterion="bic", split_search="likelihood")),
                     ("v1: lrt, likelihood search", dict(criterion="lrt", split_search="likelihood")),
                     ("permutation, shuffled rows", dict(permutation="shuffle")),
                     ("permutation, rotated rows (shift)", dict(permutation="shift"))):
        cnt = 0
        sub = np.random.default_rng(args.seed + 2)
        for i in range(reps):
            y, x = clustered_case(400, sub)
            cnt += GPDTree(seed=i, **kw).fit(y, x).n_leaves > 1
        rows.append({"variant": name, "B: false split (clustered, persistent covariate)": cnt / reps})
    tab_b = pd.DataFrame(rows)
    save(tab_b, "tree_dependence")
    print("\nB: serially dependent excesses and covariate, independent of each other (about 400 excesses)\n")
    print(md_table(tab_b))
    print(f"\n[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
