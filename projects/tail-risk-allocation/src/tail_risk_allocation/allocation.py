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
def _cvar_cutting_plane(
    R: np.ndarray, q: float, lo: np.ndarray, hi: np.ndarray, target_return: float | None,
    w_prev: np.ndarray | None, turnover_penalty: float, max_turnover: float | None,
    min_entropy: float | None, tol: float = 1e-7, max_iter: int = 500,
) -> tuple[np.ndarray, float]:
    """Minimise CVaR over all scenarios by aggregated cuts (Kuenzi-Bay & Mayer 2006).

    F(w, a) = a + sum_k (L_k(w) - a)^+ / ((1 - q) N) is convex and piecewise
    linear.  For any scenario subset K, F(w, a) >= a + sum_{k in K} (L_k(w) - a)
    / ((1 - q) N), with equality when K = {k : L_k(w) > a}.  The master LP has
    the weights, a and eta (plus turnover variables) and one row per cut; each
    round adds the cut of the current tail set.  The optimum is the same as
    the full Rockafellar-Uryasev LP, but the LP solved has a few dozen rows
    instead of one per scenario, so every scenario can be used.

    ``min_entropy`` adds the convex constraint -sum w_i log w_i >= min_entropy
    by outer approximation: when the master solution violates it, the
    constraint is linearised there (Kelley 1960) and the LP is solved again.

    Stops when the true CVaR at the master solution exceeds the master value
    by less than ``tol`` (relative); 1e-7 is about the feasibility tolerance of
    the LP solver, and a tighter gap only makes it loop.
    """
    N, n = R.shape
    denom = (1.0 - q) * N
    use_turn = w_prev is not None and (turnover_penalty > 0 or max_turnover is not None)
    nv = n + 2 + (n if use_turn else 0)  # w, a, eta, d
    c = np.zeros(nv)
    c[n] = c[n + 1] = 1.0
    a_lo, a_hi = float(-R.max()), float(-R.min())
    bounds = [(lo[i], hi[i]) for i in range(n)] + [(a_lo, a_hi), (0.0, None)]
    rows: list[np.ndarray] = []
    rhs: list[float] = []
    if use_turn:
        c[n + 2:] = turnover_penalty
        bounds += [(0.0, None)] * n
        for i in range(n):
            up = np.zeros(nv)
            up[i], up[n + 2 + i] = 1.0, -1.0
            dn = np.zeros(nv)
            dn[i], dn[n + 2 + i] = -1.0, -1.0
            rows += [up, dn]
            rhs += [float(w_prev[i]), -float(w_prev[i])]
        if max_turnover is not None:
            cap = np.zeros(nv)
            cap[n + 2:] = 1.0
            rows.append(cap)
            rhs.append(float(max_turnover))
    if target_return is not None:
        tr = np.zeros(nv)
        tr[:n] = -R.mean(axis=0)
        rows.append(tr)
        rhs.append(-float(target_return))
    a_eq = np.zeros((1, nv))
    a_eq[0, :n] = 1.0
    w = np.full(n, 1.0 / n)
    best = (w, np.inf)
    last_tail = None
    for _ in range(max_iter):
        res = optimize.linprog(c, A_ub=np.array(rows) if rows else None, b_ub=np.array(rhs) if rows else None,
                               A_eq=a_eq, b_eq=[1.0], bounds=bounds, method="highs")
        if not res.success:
            raise RuntimeError(f"min-CVaR master LP failed: {res.message}")
        w, a, eta = res.x[:n], float(res.x[n]), float(res.x[n + 1])
        added = False
        if min_entropy is not None:
            ws = np.maximum(w, 1e-9)
            g = float(np.sum(ws * np.log(ws))) + min_entropy  # must be <= 0
            if g > 1e-7:
                row = np.zeros(nv)
                row[:n] = np.log(ws) + 1.0
                rows.append(row)
                rhs.append(float(row[:n] @ ws - g))
                added = True
        losses = -R @ w
        tail = losses > a
        f_true = a + float(np.sum(losses[tail] - a)) / denom
        if not added and f_true < best[1]:
            best = (w.copy(), f_true)
        same_cut = last_tail is not None and np.array_equal(tail, last_tail)
        last_tail = tail
        if f_true - (a + eta) > tol * max(1.0, abs(f_true)) and not (same_cut and not added):
            row = np.zeros(nv)
            row[:n] = -R[tail].sum(axis=0) / denom
            row[n] = -tail.sum() / denom
            row[n + 1] = -1.0
            rows.append(row)
            rhs.append(0.0)
            added = True
        if not added:
            break
    w = np.clip(best[0] if np.isfinite(best[1]) else w, lo, hi)
    w = w / w.sum()
    return w, portfolio_var_es(R, w, q)[1]


def min_cvar(
    scenarios: np.ndarray,
    q: float = 0.975,
    lower: np.ndarray | float = 0.0,
    upper: np.ndarray | float = 1.0,
    target_return: float | None = None,
    max_scenarios: int | None = None,
    seed: int | None = 0,
    method: str = "cutting_plane",
    w_prev: np.ndarray | None = None,
    turnover_penalty: float = 0.0,
    max_turnover: float | None = None,
    min_effective_assets: float | None = None,
) -> tuple[np.ndarray, float]:
    """Minimum-CVaR long-only weights.

    Rockafellar & Uryasev (2000), "Optimization of conditional value-at-risk",
    J. Risk 2(3), Section 3 (discretised problem):

        min_{w, a, u}  a + 1 / ((1 - q) N) * sum_k u_k
        s.t.  u_k >= -R_k . w - a,  u_k >= 0,  sum w = 1,  lower <= w <= upper,
              (optional)  mean(R) . w >= target_return.

    ``method="cutting_plane"`` (default) solves this exactly on *all*
    scenarios (``_cvar_cutting_plane``).  ``method="lp"`` builds the full LP
    with ``scipy.optimize.linprog`` (HiGHS), the version-1 route; with
    ``max_scenarios`` it uses a random subset, which changes the answer by
    sampling noise and is kept only for comparison.

    Turnover (cutting-plane method only): with previous weights ``w_prev`` the
    objective gains ``turnover_penalty * sum |w - w_prev|`` (a proportional
    cost, in the same units as CVaR) and/or the constraint
    sum |w - w_prev| <= ``max_turnover``; both keep the problem linear
    (Krokhmal, Palmquist & Uryasev 2002, J. Risk 4, treat CVaR problems with
    transaction costs this way).

    ``min_effective_assets`` = m adds exp(-sum w log w) >= m, a floor on the
    entropy-based effective number of holdings.  Without expected returns a
    minimum-CVaR portfolio is decided by its constraints; this one constraint
    replaces per-asset caps and gives an interior solution.

    Returns (weights, CVaR of those weights on the scenarios used); the
    turnover penalty is not included in the returned CVaR.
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
    min_entropy = None
    if min_effective_assets is not None:
        if not 1.0 <= min_effective_assets <= n:
            raise ValueError("min_effective_assets must lie between 1 and the number of assets")
        min_entropy = float(np.log(min_effective_assets))
    if method == "cutting_plane":
        prev = None if w_prev is None else np.asarray(w_prev, dtype=float)
        return _cvar_cutting_plane(R, q, lo, hi, target_return, prev, float(turnover_penalty),
                                   max_turnover, min_entropy)
    if method != "lp":
        raise ValueError(f"unknown min-CVaR method: {method}")
    if w_prev is not None or min_entropy is not None:
        raise ValueError("turnover and diversification constraints need method='cutting_plane'")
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


def effective_assets(weights: np.ndarray) -> float:
    """Entropy-based effective number of holdings, exp(-sum w log w); n for equal weights, 1 for one asset."""
    w = np.asarray(weights, dtype=float)
    w = w[w > 0]
    return float(np.exp(-np.sum(w * np.log(w))))


# --------------------------------------------------------------------------- #
# turnover-aware update
# --------------------------------------------------------------------------- #
def turnover(w_new: np.ndarray, w_old: np.ndarray) -> float:
    """Two-sided turnover sum |w_new - w_old| (a full switch between two assets is 2)."""
    return float(np.sum(np.abs(np.asarray(w_new, dtype=float) - np.asarray(w_old, dtype=float))))


def turnover_update(w_prev: np.ndarray, w_target: np.ndarray, band: float = 0.02,
                    max_turnover: float | None = 0.20) -> tuple[np.ndarray, dict]:
    """Move from last month's weights toward the new target without chasing noise.

    * If the whole move is smaller than ``band`` (two-sided turnover), do not trade.
    * Otherwise move a fraction eta = min(1, max_turnover / turnover) of the way:
      w = w_prev + eta (w_target - w_prev).  Weights stay non-negative and sum to one
      because both end points do.

    A partial-adjustment rule, not an optimiser: it does not know costs or
    taxes.  Returns the new weights and {"turnover_full", "turnover_used", "eta", "traded"}.
    """
    prev = np.asarray(w_prev, dtype=float)
    target = np.asarray(w_target, dtype=float)
    full = turnover(target, prev)
    if full < band:
        return prev.copy(), {"turnover_full": full, "turnover_used": 0.0, "eta": 0.0, "traded": False}
    eta = 1.0 if max_turnover is None else min(1.0, max_turnover / full)
    w = prev + eta * (target - prev)
    return w, {"turnover_full": full, "turnover_used": eta * full, "eta": eta, "traded": True}


# --------------------------------------------------------------------------- #
# why tail-risk budgeting and volatility ERC differ
# --------------------------------------------------------------------------- #
def elliptical_twin(scenarios: np.ndarray, nu: float = 8.0, seed: int | None = 0,
                    n_sims: int | None = None) -> np.ndarray:
    """Scenarios with the same covariance as ``scenarios`` but an elliptical (multivariate t) shape.

    For an elliptical distribution with mean zero every portfolio's ES is the
    same multiple of its volatility (McNeil, Frey & Embrechts 2005, ch. 3 and
    the Euler-allocation discussion in ch. 6), so ES contributions are
    proportional to volatility contributions and tail-risk budgeting must
    reproduce volatility ERC.  Running the same optimiser on this twin
    separates "the distribution is not elliptical" from optimiser or sampling
    noise.
    """
    R = np.asarray(scenarios, dtype=float)
    d = R.shape[1]
    n_sims = max(R.shape[0], 100_000) if n_sims is None else n_sims  # large, so the twin itself adds little noise
    rng = np.random.default_rng(seed)
    chol = np.linalg.cholesky(np.cov(R.T) + 1e-14 * np.eye(d))
    z = rng.standard_normal((n_sims, d)) @ chol.T
    w = rng.chisquare(nu, size=n_sims) / nu
    return z / np.sqrt(w)[:, None] * np.sqrt((nu - 2.0) / nu)


def tail_vs_vol(scenarios: np.ndarray, assets: list[str], q: float, budgets: np.ndarray | None = None,
                twin_nu: float = 8.0, seed: int | None = 0) -> pd.DataFrame:
    """Per-asset decomposition of the gap between tail-risk budgeting and volatility ERC.

    Columns
      es_over_vol       stand-alone ES_q divided by volatility (2.34 for a normal at 97.5%):
                        how heavy the asset's own loss tail is;
      es_share_at_erc   the asset's share of portfolio ES when weights are the
                        volatility ERC weights (1/n each would mean ERC is also
                        balanced in the tail);
      tail_beta         es_share_at_erc divided by the volatility share: above 1
                        when the asset loses more than its volatility suggests on
                        the portfolio's worst days (own tail and co-movement together);
      w_erc, w_trb      the two weight vectors, and their difference;
      w_trb_twin        tail-risk budgeting on the elliptical twin (same covariance);
                        it should match w_erc up to simulation noise.
    """
    R = np.asarray(scenarios, dtype=float)
    cov = np.cov(R.T)
    w_erc = erc_vol(cov, budgets)
    w_trb = tail_risk_budget(R, q, budgets)
    w_twin = tail_risk_budget(elliptical_twin(R, twin_nu, seed), q, budgets)
    sd = np.sqrt(np.diag(cov))
    stand = np.array([portfolio_var_es(R[:, [j]], np.ones(1), q)[1] for j in range(R.shape[1])])
    es_share = es_contributions(R, w_erc, q)
    es_share = es_share / es_share.sum()
    vol_share = vol_contributions(cov, w_erc)
    vol_share = vol_share / vol_share.sum()
    return pd.DataFrame({"es_over_vol": stand / sd, "es_share_at_erc": es_share,
                         "tail_beta": es_share / vol_share, "w_erc": w_erc, "w_trb": w_trb,
                         "diff": w_trb - w_erc, "w_trb_twin": w_twin}, index=assets)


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
