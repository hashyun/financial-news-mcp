"""Portfolio weights from tail risk, and baselines.

All functions work on a scenario matrix R (n_scenarios x n_assets) of simple
returns; the portfolio loss in scenario k is L_k = -R_k . w.

Expected shortfall of a discrete scenario set (Acerbi & Tasche 2002, J. Banking
& Finance 26; Rockafellar & Uryasev 2000, J. Risk 2):

    ES_q(L) = min_a { a + E[(L - a)^+] / (1 - q) }
            = ( sum of the m-1 largest losses + frac * m-th largest ) / (N (1 - q)),
    m = ceil(N (1 - q)),  frac = N (1 - q) - (m - 1).

Euler contributions (Tasche 1999; McNeil, Frey & Embrechts 2005, Section 6.3):
because ES is positively homogeneous, ES(w) = sum_i w_i dES/dw_i with
w_i dES/dw_i = w_i E[-R_i | L >= VaR_q]; the same tail weights as above make
the contributions add up exactly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, sparse


# --------------------------------------------------------------------------- #
# risk measures and contributions
# --------------------------------------------------------------------------- #
def _tail_weights(losses: np.ndarray, q: float) -> tuple[np.ndarray, float]:
    """Scenario weights that average to ES_q, and the VaR (m-th largest loss)."""
    n = losses.size
    mass = n * (1.0 - q)
    m = int(np.ceil(mass - 1e-9))
    m = min(max(m, 1), n)
    order = np.argpartition(-losses, m - 1)[:m]
    order = order[np.argsort(-losses[order])]
    w = np.zeros(n)
    w[order[: m - 1]] = 1.0
    w[order[m - 1]] = mass - (m - 1)
    return w / mass, float(losses[order[m - 1]])


def portfolio_var_es(scenarios: np.ndarray, weights: np.ndarray, q: float) -> tuple[float, float]:
    """(VaR_q, ES_q) of the portfolio loss over the scenario set."""
    losses = -np.asarray(scenarios) @ np.asarray(weights, dtype=float)
    tw, var = _tail_weights(losses, q)
    return var, float(tw @ losses)


def es_contributions(scenarios: np.ndarray, weights: np.ndarray, q: float) -> np.ndarray:
    """Euler ES contributions w_i * E[-R_i | tail]; they sum to the portfolio ES."""
    scenarios = np.asarray(scenarios)
    w = np.asarray(weights, dtype=float)
    tw, _ = _tail_weights(-scenarios @ w, q)
    return w * (-(tw @ scenarios))


def vol_contributions(cov: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Euler volatility contributions w_i (Cov w)_i / sigma_p; they sum to sigma_p."""
    w = np.asarray(weights, dtype=float)
    cw = cov @ w
    return w * cw / np.sqrt(w @ cw)


# --------------------------------------------------------------------------- #
# baselines
# --------------------------------------------------------------------------- #
def equal_weight(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)


def sixty_forty(classes: list[str], equity: float = 0.6) -> np.ndarray:
    """60/40: ``equity`` spread equally over 'equity' assets, the rest over 'bond' assets."""
    cls = np.asarray(classes)
    n_eq, n_bd = int(np.sum(cls == "equity")), int(np.sum(cls == "bond"))
    if n_eq == 0 or n_bd == 0:
        raise ValueError("60/40 needs at least one 'equity' and one 'bond' asset")
    return np.where(cls == "equity", equity / n_eq, np.where(cls == "bond", (1 - equity) / n_bd, 0.0))


def _normalise_budgets(budgets: np.ndarray | None, n: int) -> np.ndarray:
    b = np.full(n, 1.0 / n) if budgets is None else np.asarray(budgets, dtype=float)
    if b.size != n or np.any(b <= 0):
        raise ValueError("budgets must be positive, one per asset")
    return b / b.sum()


def erc_vol(cov: np.ndarray, budgets: np.ndarray | None = None) -> np.ndarray:
    """Equal (or budgeted) risk contribution on volatility.

    Maillard, Roncalli & Teiletche (2010), J. Portfolio Management 36(4).
    Solved as the convex problem  min 0.5 y'Cy - sum b_i log y_i  (Spinu 2013),
    whose first-order condition y_i (Cy)_i = b_i is the risk-budget condition;
    weights are y / sum(y).
    """
    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0]
    b = _normalise_budgets(budgets, n)
    sd = np.sqrt(np.diag(cov))
    c = cov / np.outer(sd, sd)  # work on the correlation scale for conditioning

    def f(y: np.ndarray) -> tuple[float, np.ndarray]:
        cy = c @ y
        return 0.5 * y @ cy - b @ np.log(y), cy - b / y

    res = optimize.minimize(f, np.full(n, 1.0 / np.sqrt(n)), jac=True, method="L-BFGS-B",
                            bounds=[(1e-10, None)] * n, options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 2000})
    w = res.x / sd
    return w / w.sum()


# --------------------------------------------------------------------------- #
# tail-risk budgeting
# --------------------------------------------------------------------------- #
def tail_risk_budget(
    scenarios: np.ndarray, q: float = 0.975, budgets: np.ndarray | None = None,
    tol: float = 1e-3, max_iter: int = 200,
) -> np.ndarray:
    """Long-only weights whose Euler ES contributions match ``budgets`` (default equal).

    ES is convex and positively homogeneous, so the risk-budget portfolio
    solves  min ES_q(y) - sum b_i log y_i  over y > 0 (Roncalli 2013,
    "Introduction to Risk Parity and Budgeting", ch. 2; Bruder & Roncalli
    2012): the first-order condition is y_i dES/dy_i = b_i.  The scenario ES
    is piecewise linear, so after a quasi-Newton solve the solution is
    polished by the damped fixed-point update  w_i <- w_i * (b_i / share_i)^(1/2)
    until the contribution shares are within ``tol`` of the budgets.
    Assumes ES > 0 for every long-only portfolio, which holds for daily
    returns at the usual levels.
    """
    R = np.asarray(scenarios, dtype=float)
    n = R.shape[1]
    b = _normalise_budgets(budgets, n)
    scale = np.array([portfolio_var_es(R, np.eye(n)[i], q)[1] for i in range(n)])
    if np.any(scale <= 0):
        raise ValueError("stand-alone ES must be positive for every asset")
    Rs = R * (1.0 / scale)  # unit stand-alone ES per asset

    def f(y: np.ndarray) -> tuple[float, np.ndarray]:
        tw, _ = _tail_weights(-Rs @ y, q)
        marg = -(tw @ Rs)
        return float(y @ marg - b @ np.log(y)), marg - b / y

    res = optimize.minimize(f, b.copy(), jac=True, method="L-BFGS-B",
                            bounds=[(1e-8, None)] * n, options={"maxiter": 500})
    y = res.x / res.x.sum()
    best, best_err = y, np.inf
    for _ in range(max_iter):
        rc = es_contributions(Rs, y, q)
        share = rc / rc.sum()
        err = float(np.max(np.abs(share - b)))
        if err < best_err:
            best, best_err = y, err
        if err < tol:
            break
        ratio = np.clip(b / np.maximum(share, 1e-12), 0.25, 4.0)
        y = y * np.sqrt(ratio)
        y = y / y.sum()
    w = best / scale
    return w / w.sum()


# --------------------------------------------------------------------------- #
# minimum CVaR
# --------------------------------------------------------------------------- #
def min_cvar(
    scenarios: np.ndarray,
    q: float = 0.975,
    lower: np.ndarray | float = 0.0,
    upper: np.ndarray | float = 1.0,
    target_return: float | None = None,
    max_scenarios: int | None = 8000,
    seed: int | None = 0,
) -> tuple[np.ndarray, float]:
    """Minimum-CVaR long-only weights by the Rockafellar-Uryasev linear program.

    Rockafellar & Uryasev (2000), "Optimization of conditional value-at-risk",
    J. Risk 2(3), Section 3 (discretised problem):

        min_{w, a, u}  a + 1 / ((1 - q) N) * sum_k u_k
        s.t.  u_k >= -R_k . w - a,  u_k >= 0,  sum w = 1,  lower <= w <= upper,
              (optional)  mean(R) . w >= target_return.

    Solved with ``scipy.optimize.linprog`` (HiGHS).  If there are more than
    ``max_scenarios`` scenarios a random subset is used for the LP.  Returns
    (weights, optimal CVaR on the scenarios actually used).
    """
    R = np.asarray(scenarios, dtype=float)
    if max_scenarios is not None and R.shape[0] > max_scenarios:
        rng = np.random.default_rng(seed)
        R = R[rng.choice(R.shape[0], size=max_scenarios, replace=False)]
    N, n = R.shape
    lo = np.broadcast_to(np.asarray(lower, dtype=float), (n,))
    hi = np.broadcast_to(np.asarray(upper, dtype=float), (n,))
    if lo.sum() > 1 + 1e-12 or hi.sum() < 1 - 1e-12:
        raise ValueError("bounds are incompatible with weights summing to one")
    c = np.concatenate([np.zeros(n), [1.0], np.full(N, 1.0 / ((1.0 - q) * N))])
    a_ub = sparse.hstack([sparse.csr_matrix(-R), sparse.csr_matrix(-np.ones((N, 1))),
                          -sparse.identity(N, format="csr")], format="csr")
    b_ub = np.zeros(N)
    if target_return is not None:
        row = sparse.csr_matrix(np.concatenate([-R.mean(axis=0), [0.0], np.zeros(N)])[None, :])
        a_ub = sparse.vstack([a_ub, row], format="csr")
        b_ub = np.append(b_ub, -target_return)
    a_eq = sparse.csr_matrix(np.concatenate([np.ones(n), [0.0], np.zeros(N)])[None, :])
    bounds = [(lo[i], hi[i]) for i in range(n)] + [(None, None)] + [(0.0, None)] * N
    res = optimize.linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=[1.0], bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"min-CVaR LP failed: {res.message}")
    w = np.clip(res.x[:n], lo, hi)
    return w / w.sum(), float(res.fun)


# --------------------------------------------------------------------------- #
# comparison table
# --------------------------------------------------------------------------- #
def weights_table(scenarios: np.ndarray, weights: dict[str, np.ndarray], assets: list[str],
                  q: float) -> pd.DataFrame:
    """Weights by method with portfolio volatility, VaR, ES and the largest ES-contribution share."""
    R = np.asarray(scenarios)
    rows = {}
    for name, w in weights.items():
        var, es = portfolio_var_es(R, w, q)
        rc = es_contributions(R, w, q)
        rows[name] = {**{a: w[i] for i, a in enumerate(assets)},
                      "vol": float(np.std(R @ w)), "VaR": var, "ES": es,
                      "max_ES_share": float(np.max(rc) / es) if es > 0 else np.nan}
    return pd.DataFrame(rows).T
