"""Where tail-risk budgeting and volatility ERC part ways, and where they must not.

For each world and each latent state, a long sample (so that sampling noise is small)
of the six demo assets is used directly as the scenario set:
  loss/gain 0.5%    size of the 0.5% loss quantile over the 99.5% gain quantile (1 = symmetric tails;
                    used instead of sample skewness, which does not exist for the heaviest-tailed states)
  es_over_vol       stand-alone ES 97.5% / volatility (2.34 for a normal)
  es_share_at_erc   share of portfolio ES carried at volatility-ERC weights (1/6 = 16.7% if balanced)
  w_erc, w_trb      the two weight vectors and their difference
In the elliptical world the difference should be noise; in the skewed world it should not.

Also: portfolio ES under the two scenario engines by state, and how much a random
8000-scenario subsample (the version-1 shortcut) moves the min-CVaR weights.

Usage:  python studies/trb_vs_erc.py [--days 60000] [--seed 1]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from _util import md_table, save

from tail_risk_allocation import allocation as al
from tail_risk_allocation.data import make_synthetic
from tail_risk_allocation.scenarios import filter_panel, simulate_scenarios

ASSETS = ["KR_EQ", "US_EQ", "KR_BOND", "US_BOND", "CREDIT", "GOLD"]
STATE = ["calm", "elevated", "stress"]
Q = 0.975


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    t0 = time.time()
    rows, eng_rows = [], []
    for world in ("skewed", "elliptical"):
        m = make_synthetic(n_days=args.days, seed=args.seed, world=world)
        lab = pd.Series(np.array(STATE, dtype=object)[m.state.to_numpy()], index=m.returns.index)
        panel = filter_panel(m.returns[ASSETS], "ewma")
        for s, name in enumerate(STATE):
            sub = m.returns[ASSETS][(m.state == s).to_numpy()]
            R = np.expm1(sub.to_numpy())
            R = R - R.mean(axis=0)
            t = al.tail_vs_vol(R, ASSETS, Q, seed=args.seed)
            for a in ASSETS:
                lo, hi = np.quantile(sub[a].to_numpy(), [0.005, 0.995])
                rows.append({"world": world, "state": name, "asset": a, "loss/gain 0.5% quantile": float(-lo / hi),
                             "ES/vol": t.loc[a, "es_over_vol"], "ES share at ERC": t.loc[a, "es_share_at_erc"],
                             "w ERC": t.loc[a, "w_erc"], "w TRB": t.loc[a, "w_trb"], "TRB - ERC": t.loc[a, "diff"]})
            ew = np.full(len(ASSETS), 1.0 / len(ASSETS))
            fhs = simulate_scenarios(panel, lab, name, n_sims=40000, seed=args.seed)
            cop = simulate_scenarios(panel, lab, name, n_sims=40000, seed=args.seed, engine="t_copula")
            for q in (0.975, 0.995):
                e1, e2 = al.portfolio_var_es(fhs.returns, ew, q)[1], al.portfolio_var_es(cop.returns, ew, q)[1]
                eng_rows.append({"world": world, "state": name, "ES level": q, "FHS": 100 * e1, "t copula": 100 * e2,
                                 "t copula / FHS": e2 / e1, "copula nu": cop.copula.nu})
    tab = pd.DataFrame(rows)
    save(tab, "trb_vs_erc")
    for world in ("skewed", "elliptical"):
        print(f"\nworld={world}, {args.days} days, seed {args.seed}, ES level {Q}\n")
        print(md_table(tab[tab.world == world].drop(columns="world")))
        d = tab[tab.world == world]
        print(f"\nlargest |TRB - ERC| in this world: {100 * d['TRB - ERC'].abs().max():.1f} percentage points")
    eng = pd.DataFrame(eng_rows)
    save(eng, "engine_comparison")
    print("\nEqual-weight portfolio ES (% per day) by engine, regime-average volatility\n")
    print(md_table(eng))

    # subsample stability of the min-CVaR LP
    m = make_synthetic(seed=7)
    lab = pd.Series(np.array(STATE, dtype=object)[m.state.to_numpy()], index=m.returns.index)
    sc = simulate_scenarios(filter_panel(m.returns[ASSETS], "ewma"), lab, "elevated", n_sims=20000, seed=11)
    w_all, es_all = al.min_cvar(sc.returns, Q, 0.0, 0.4)
    dev, loss = [], []
    for seed in range(20):
        w_sub, _ = al.min_cvar(sc.returns, Q, 0.0, 0.4, max_scenarios=8000, seed=seed)
        dev.append(np.abs(w_sub - w_all).max())
        loss.append(al.portfolio_var_es(sc.returns, w_sub, Q)[1] / es_all - 1.0)
    sub = pd.DataFrame([{"scenarios used": "all 20000 (cutting plane)", "max weight deviation (pp)": 0.0,
                         "ES above optimum": 0.0},
                        {"scenarios used": "random 8000, mean over 20 subsamples",
                         "max weight deviation (pp)": 100 * float(np.mean(dev)), "ES above optimum": float(np.mean(loss))},
                        {"scenarios used": "random 8000, worst of 20 subsamples",
                         "max weight deviation (pp)": 100 * float(np.max(dev)), "ES above optimum": float(np.max(loss))}])
    save(sub, "min_cvar_subsample")
    print("\nmin-CVaR (caps 0-40%) on 20000 scenarios: all scenarios against the version-1 subsample\n")
    print(md_table(sub, "{:.4f}"))
    print(f"\n[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
