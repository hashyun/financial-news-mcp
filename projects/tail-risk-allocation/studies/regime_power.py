"""At what planted effect size does regime conditioning pay off out of sample?

The synthetic world's state differences (volatility level, correlation, tail
weight, skewness) are scaled by ``state_effect``: 0 = the uncertainty index is
pure noise, 1 = the demo world, 2 = twice the planted differences.  For each
effect size and seed the walk-forward (window 1000, step 21, equal-weight
universe) compares plain POT with the regime methods, once with regimes read
from the noisy index and once from the latent state itself.

Usage:  python studies/regime_power.py [--seeds 16] [--world skewed]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from _util import md_table, save

from tail_risk_allocation.backtest import walk_forward_var
from tail_risk_allocation.data import make_synthetic
from tail_risk_allocation.regimes import prepare_uncertainty

ASSETS = ["KR_EQ", "US_EQ", "KR_BOND", "US_BOND", "CREDIT", "GOLD"]
METHODS = ("evt", "regime_evt", "regime_shrunk", "regime_smooth")
LABEL = {"regime_evt": "hard", "regime_shrunk": "shrunk", "regime_smooth": "smooth"}


def one(seed: int, effect: float, world: str) -> list[dict]:
    m = make_synthetic(seed=seed, world=world, state_effect=effect)
    unc = prepare_uncertainty(m.epu, m.returns.index)
    keep = unc.dropna().index
    ew = pd.Series(np.log1p(np.expm1(m.returns[ASSETS].to_numpy()) @ np.full(len(ASSETS), 1.0 / len(ASSETS))), index=m.returns.index).loc[keep]
    runs = {"index": walk_forward_var(ew, covariate=unc, methods=METHODS, tests=False),
            "true state": walk_forward_var(ew, covariate=m.state.astype(float).loc[keep], regime_cuts=(0.5, 1.5),
                                           methods=METHODS[:3], tests=False)}
    rows = []
    for source, wf in runs.items():
        s = wf.summary.set_index(["method", "level"])
        ls = wf.log_scores.set_index("method")
        for method in METHODS[1:]:
            if (method, 0.99) not in s.index:
                continue
            ch = wf.shrinkage.get(method)
            for q in (0.99, 0.995):
                r = s.loc[(method, q)]
                rows.append({"seed": seed, "effect": effect, "regimes from": source, "method": LABEL[method],
                             "level": q, "tick_vs_evt": r["tick_vs_evt"], "ratio": r["ratio"],
                             "wins_dm10": float(r["tick_vs_evt"] < 1.0 and r["dm_p"] < 0.10),
                             "log_score_diff": ls.loc[method, "diff_vs_evt_per_1000d"],
                             "lam_gpd": ch.lam_gpd if ch else np.nan, "lam_rate": ch.lam_rate if ch else np.nan})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--world", default="skewed")
    ap.add_argument("--effects", default="0,0.5,1,1.5,2")
    args = ap.parse_args()
    t0 = time.time()
    rows = []
    for effect in [float(v) for v in args.effects.split(",")]:
        for seed in range(201, 201 + args.seeds):
            rows += one(seed, effect, args.world)
    df = pd.DataFrame(rows)
    save(df, f"regime_power_{args.world}_raw")
    g = df.groupby(["regimes from", "method", "level", "effect"], sort=False)
    res = pd.DataFrame({
        "tick loss / plain": g["tick_vs_evt"].mean(),
        "seeds better": g["tick_vs_evt"].apply(lambda v: float(np.mean(v < 1.0))),
        "better and DM p<0.10": g["wins_dm10"].mean(),
        "violations / expected": g["ratio"].mean(),
        "log score - plain (per 1000 d)": g["log_score_diff"].mean(),
        "median lam GPD": g["lam_gpd"].median(),
        "median lam rate": g["lam_rate"].median(),
    }).reset_index()
    save(res, f"regime_power_{args.world}")
    print(f"\nPower study: world={args.world}, seeds 201..{200 + args.seeds}, about 4030 forecast days each\n")
    for q in (0.99, 0.995):
        print(f"level {q}\n")
        print(md_table(res[res.level == q].drop(columns="level")))
        print()
    print(f"[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
