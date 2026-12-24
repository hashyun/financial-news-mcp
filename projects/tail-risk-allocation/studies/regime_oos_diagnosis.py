"""Why did hard-regime EVT forecast worse than plain EVT out of sample?

Each variant changes one thing in the walk-forward (window 1000, step 21, 90%
threshold, equal-weight universe of the synthetic market) and is compared with
plain POT over the same forecast days:

  hard, index           version-1 method: regimes from the index, each regime on its own
  hard, true state      same, but regimes from the latent state (no misclassification)
  rate only             regime exceedance rate, pooled (xi, beta)
  GPD only              regime (xi, beta), pooled exceedance rate
  hard, window 2000     twice the estimation sample (its baseline is plain POT with window 2000)
  shrunk                partial pooling, shrinkage chosen online from past forecast scores
  shrunk, true state    partial pooling with the latent state
  smooth                covariate model

Usage:  python studies/regime_oos_diagnosis.py [--seeds 20] [--world skewed]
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
INF = float("inf")


def one_seed(seed: int, world: str) -> list[dict]:
    m = make_synthetic(seed=seed, world=world)
    unc = prepare_uncertainty(m.epu, m.returns.index)
    keep = unc.dropna().index
    ew = pd.Series(np.log1p(np.expm1(m.returns[ASSETS].to_numpy()) @ np.full(len(ASSETS), 1.0 / len(ASSETS))), index=m.returns.index).loc[keep]
    state = m.state.astype(float).loc[keep]
    kw = dict(levels=(0.99, 0.995), n_sim=500, seed=seed)
    runs = {
        "base": walk_forward_var(ew, covariate=unc, methods=("evt", "regime_evt", "regime_shrunk", "regime_smooth"), **kw),
        "oracle": walk_forward_var(ew, covariate=state, regime_cuts=(0.5, 1.5),
                                   methods=("evt", "regime_evt", "regime_shrunk"), **kw),
        "rate": walk_forward_var(ew, covariate=unc, methods=("evt", "regime_shrunk"), fixed_shrinkage=(INF, 0.0), **kw),
        "gpd": walk_forward_var(ew, covariate=unc, methods=("evt", "regime_shrunk"), fixed_shrinkage=(0.0, INF), **kw),
        "w2000": walk_forward_var(ew, covariate=unc, methods=("evt", "regime_evt"), window=2000, **kw),
    }
    pick = [("plain POT", "base", "evt"), ("hard, index", "base", "regime_evt"),
            ("hard, true state", "oracle", "regime_evt"), ("rate only", "rate", "regime_shrunk"),
            ("GPD only", "gpd", "regime_shrunk"), ("hard, window 2000", "w2000", "regime_evt"),
            ("shrunk", "base", "regime_shrunk"), ("shrunk, true state", "oracle", "regime_shrunk"),
            ("smooth", "base", "regime_smooth")]
    rows = []
    for label, run, method in pick:
        s = runs[run].summary.set_index(["method", "level"])
        ls = runs[run].log_scores.set_index("method")
        for q in (0.99, 0.995):
            r = s.loc[(method, q)]
            rows.append({"seed": seed, "variant": label, "level": q, "ratio": r["ratio"],
                         "tick_vs_evt": r["tick_vs_evt"], "loss_over_es": r["loss_over_es"],
                         "z2_reject": float(r["z2_p"] <= 0.05), "kupiec_reject": float(r["kupiec_p_exact"] <= 0.05),
                         "log_score_diff": ls.loc[method, "diff_vs_evt_per_1000d"]})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--world", default="skewed")
    args = ap.parse_args()
    t0 = time.time()
    rows = []
    for seed in range(101, 101 + args.seeds):
        rows += one_seed(seed, args.world)
    df = pd.DataFrame(rows)
    save(df, f"regime_oos_diagnosis_{args.world}_raw")
    order = list(dict.fromkeys(df["variant"]))
    out = []
    for q in (0.99, 0.995):
        sub = df[df.level == q]
        g = sub.groupby("variant")
        tab = pd.DataFrame({
            "violations / expected": g["ratio"].mean(),
            "tick loss / plain": g["tick_vs_evt"].mean(),
            "seeds better than plain": g["tick_vs_evt"].apply(lambda v: float(np.mean(v < 1.0))),
            "loss / ES on violation days": g["loss_over_es"].mean(),
            "Z2 rejects (5%)": g["z2_reject"].mean(),
            "Kupiec rejects (5%)": g["kupiec_reject"].mean(),
            "log score - plain (per 1000 d)": g["log_score_diff"].mean(),
        }).reindex(order).reset_index().rename(columns={"index": "variant"})
        tab.insert(1, "level", q)
        out.append(tab)
    res = pd.concat(out, ignore_index=True)
    save(res, f"regime_oos_diagnosis_{args.world}")
    print(f"\nRegime EVT diagnosis: world={args.world}, seeds 101..{100 + args.seeds}, about 4030 forecast days each\n")
    print(md_table(res))
    print(f"\n[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
