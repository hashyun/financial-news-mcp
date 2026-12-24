"""Interval coverage and test size when exceedances cluster.

Two data-generating processes, both with unit unconditional variance:
  iid      Student-t(6) draws
  garch    GARCH(1,1), alpha = 0.08, beta = 0.90, Student-t(6) innovations
The "truth" (unconditional 99% VaR and ES) comes from one long simulated path.

Part 1 - coverage of nominal 95% intervals for VaR 99% and ES 99% (threshold = 90%
quantile, n = 3000): profile likelihood, iid bootstrap, block bootstrap, and
profile likelihood on runs-declustered cluster maxima.  The last row is the
conditional-EVT interval for the 99% quantile and ES of the AR(1)-GARCH
residuals, whose target (the Student-t innovation quantile) is known exactly.

Part 2 - size of the "regimes have equal tails" tests when the regime labels are
a persistent Markov chain independent of the losses (so the null is true):
chi-square, parametric bootstrap, circular shift.

Usage:  python studies/coverage_garch.py [--reps 300] [--seed 20261224]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy import stats

from _util import md_table, save

from tail_risk_allocation.conditional import fit_conditional_evt
from tail_risk_allocation.pot import bootstrap_tail_ci, es_ci_profile, fit_pot, var_ci_profile
from tail_risk_allocation.regimes import (exceedance_rate_test, fit_regime_tails, lr_test_equal_tails,
                                          shift_calibrated_tests)

NU, ALPHA, BETA = 6.0, 0.08, 0.90
# 99% quantile and expected shortfall of the unit-variance Student-t innovation (closed form)
_T = stats.t.ppf(0.99, NU)
Z_VAR = float(_T * np.sqrt((NU - 2.0) / NU))
Z_ES = float(stats.t.pdf(_T, NU) / 0.01 * (NU + _T * _T) / (NU - 1.0) * np.sqrt((NU - 2.0) / NU))


def simulate(kind: str, n: int, rng: np.random.Generator, burn: int = 500) -> np.ndarray:
    z = stats.t.rvs(NU, size=n + burn, random_state=rng) * np.sqrt((NU - 2.0) / NU)
    if kind == "iid":
        return z[burn:]
    omega = 1.0 - ALPHA - BETA
    x = np.empty(n + burn)
    s2 = 1.0
    for t in range(n + burn):
        x[t] = np.sqrt(s2) * z[t]
        s2 = omega + ALPHA * x[t] ** 2 + BETA * s2
    return x[burn:]


def truth(kind: str, rng: np.random.Generator, n: int = 4_000_000) -> tuple[float, float]:
    x = simulate(kind, n, rng)
    v = float(np.quantile(x, 0.99))
    return v, float(x[x > v].mean())


def markov_labels(n: int, rng: np.random.Generator) -> np.ndarray:
    trans = np.array([[0.985, 0.015, 0.0], [0.02, 0.96, 0.02], [0.0, 0.04, 0.96]])
    cum = np.cumsum(trans, axis=1)
    s = np.empty(n, dtype=int)
    s[0] = 0
    u = rng.uniform(size=n)
    for t in range(1, n):
        s[t] = int(np.searchsorted(cum[s[t - 1]], u[t]))
    return np.array(["calm", "elevated", "stress"], dtype=object)[s]


def part1(reps: int, n: int, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for kind in ("iid", "garch"):
        v_true, e_true = truth(kind, rng)
        hits = {m: [0, 0] for m in ("profile", "iid bootstrap", "block bootstrap (20)", "block bootstrap (50)",
                                    "profile, declustered (runs 5)")}
        width = {m: [] for m in hits}
        res_hits, res_width = [0, 0], []

        def record(m, v_ci, e_ci):
            hits[m][0] += v_ci[0] <= v_true <= v_ci[1]
            hits[m][1] += e_ci[0] <= e_true <= e_ci[1]
            width[m].append((e_ci[1] - e_ci[0]) / e_true if np.isfinite(e_ci[1]) else np.nan)

        for _ in range(reps):
            x = simulate(kind, n, rng)
            fit = fit_pot(x, quantile=0.90)
            record("profile", var_ci_profile(fit, 0.99), es_ci_profile(fit, 0.99))
            for m, block in (("iid bootstrap", 1), ("block bootstrap (20)", 20), ("block bootstrap (50)", 50)):
                b = bootstrap_tail_ci(x, levels=(0.99,), quantile=0.90, n_boot=200, block=block,
                                      seed=int(rng.integers(1 << 31)))
                record(m, b["var_0.99"][1:], b["es_0.99"][1:])
            dec = fit_pot(x, quantile=0.90, decluster_runs=5)
            record("profile, declustered (runs 5)", var_ci_profile(dec, 0.99), es_ci_profile(dec, 0.99))
            # conditional EVT: the target is the innovation quantile, which is known exactly
            cond = fit_conditional_evt(x, vol_model="ar1_garch")
            v_ci, e_ci = var_ci_profile(cond.tail, 0.99), es_ci_profile(cond.tail, 0.99)
            res_hits[0] += v_ci[0] <= Z_VAR <= v_ci[1]
            res_hits[1] += e_ci[0] <= Z_ES <= e_ci[1]
            res_width.append((e_ci[1] - e_ci[0]) / Z_ES if np.isfinite(e_ci[1]) else np.nan)
        for m in hits:
            rows.append({"process": kind, "interval": m, "VaR 99% coverage": hits[m][0] / reps,
                         "ES 99% coverage": hits[m][1] / reps,
                         "median ES interval width / truth": float(np.nanmedian(width[m]))})
        rows.append({"process": kind, "interval": "profile on AR(1)-GARCH residuals (innovation quantile)",
                     "VaR 99% coverage": res_hits[0] / reps, "ES 99% coverage": res_hits[1] / reps,
                     "median ES interval width / truth": float(np.nanmedian(res_width))})
    return pd.DataFrame(rows)


def part2(reps: int, n: int, rng: np.random.Generator) -> pd.DataFrame:
    names = ["calm", "elevated", "stress"]
    rows = []
    for kind in ("iid", "garch"):
        rej = {k: 0 for k in ("LR chi-square", "LR parametric bootstrap", "LR circular shift",
                              "rate chi-square", "rate circular shift")}
        for _ in range(reps):
            x = simulate(kind, n, rng)
            lab = markov_labels(n, rng)
            u = float(np.quantile(x, 0.90))
            tails = fit_regime_tails(x, lab, u, names)
            lr = lr_test_equal_tails(tails.excesses(), "joint", n_boot=199, seed=int(rng.integers(1 << 31)))
            sh = shift_calibrated_tests(x, lab, u, names, n_shift=199, seed=int(rng.integers(1 << 31)))
            rej["LR chi-square"] += lr.pvalue <= 0.05
            rej["LR parametric bootstrap"] += lr.pvalue_boot <= 0.05
            rej["LR circular shift"] += sh["joint"] <= 0.05
            rej["rate chi-square"] += exceedance_rate_test(tails).pvalue <= 0.05
            rej["rate circular shift"] += sh["rate"] <= 0.05
        for k, v in rej.items():
            rows.append({"process": kind, "test": k, "rejection rate at 5%": v / reps})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    t1 = part1(args.reps, 3000, rng)
    save(t1, "coverage_intervals")
    print(f"\nPart 1: coverage of nominal 95% intervals, n=3000, threshold 90%, {args.reps} reps, seed {args.seed}\n")
    print(md_table(t1))
    t2 = part2(args.reps, 5000, rng)
    save(t2, "coverage_test_size")
    print(f"\nPart 2: size of regime tests under a true null, n=5000, {args.reps} reps\n")
    print(md_table(t2))
    print(f"\n[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
