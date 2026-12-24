"""Tail dependence between assets.

The (upper) tail-dependence coefficient of two losses X, Y is
lambda = lim_{q -> 1} P(F_Y(Y) > q | F_X(X) > q)  (Joe 1997;
McNeil, Frey & Embrechts 2005, Section 5.2.3).  It cannot be observed at the
limit, so the estimate here is the finite-level version at level q,

    lambda_hat(q) = (1 / k) * #{ i : R_i > n - k and S_i > n - k },   k = floor(n (1 - q)),

with R, S the ranks (Schmidt & Stadtmueller 2006, Scand. J. Statist. 33).
Under independence lambda_hat(q) is about 1 - q, not 0, so compare against that.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def tail_dependence(x: np.ndarray, y: np.ndarray, q: float = 0.95) -> float:
    """Empirical upper tail-dependence coefficient at level ``q``."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = x.size
    k = int(np.floor(n * (1.0 - q)))
    if k < 1:
        return float("nan")
    rx = stats.rankdata(x, method="ordinal")
    ry = stats.rankdata(y, method="ordinal")
    return float(np.sum((rx > n - k) & (ry > n - k)) / k)


def tail_dependence_ci(
    x: np.ndarray, y: np.ndarray, q: float = 0.95, n_boot: int = 300,
    level: float = 0.95, seed: int | None = 0, block: int = 1,
) -> tuple[float, float, float]:
    """Estimate with a percentile bootstrap interval.

    Pairs (days) are resampled iid, or in circular blocks of ``block`` days to
    respect the clustering of extremes; the block version gives wider and more
    honest intervals for daily returns.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    est = tail_dependence(x, y, q)
    reps = np.empty(n_boot)
    n = x.size
    for b in range(n_boot):
        if block <= 1:
            idx = rng.integers(0, n, size=n)
        else:
            starts = rng.integers(0, n, size=int(np.ceil(n / block)))
            idx = ((starts[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]
        reps[b] = tail_dependence(x[idx], y[idx], q)
    a = (1.0 - level) / 2.0
    lo, hi = np.nanquantile(reps, [a, 1.0 - a])
    return est, float(lo), float(hi)


def tail_dependence_matrix(losses: pd.DataFrame, q: float = 0.95) -> pd.DataFrame:
    """Pairwise tail-dependence estimates for the columns of a loss DataFrame."""
    cols = list(losses.columns)
    out = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            lam = tail_dependence(losses[a].to_numpy(), losses[b].to_numpy(), q)
            out.loc[a, b] = out.loc[b, a] = lam
    return out


def tail_dependence_by_regime(
    losses: pd.DataFrame, labels: pd.Series, q: float = 0.95, names: list[str] | None = None
) -> dict[str, pd.DataFrame]:
    """Tail-dependence matrix within each regime (ranks are taken inside the regime)."""
    lab = labels.reindex(losses.index)
    out: dict[str, pd.DataFrame] = {}
    for name in names or sorted(lab.dropna().unique()):
        sub = losses[(lab == name).to_numpy()]
        if len(sub) * (1.0 - q) >= 5:
            out[name] = tail_dependence_matrix(sub, q)
    return out


def mean_offdiag(m: pd.DataFrame) -> float:
    """Average of the off-diagonal entries."""
    a = m.to_numpy()
    mask = ~np.eye(a.shape[0], dtype=bool)
    return float(np.nanmean(a[mask]))


def tail_asymmetry(x: np.ndarray, y: np.ndarray, q: float = 0.95) -> tuple[float, float]:
    """(joint-loss, joint-gain) tail dependence of two *loss* series at level ``q``.

    For an elliptical distribution, and for the t copula, the two are equal.
    A joint-loss figure clearly above the joint-gain figure is direct evidence
    that the dependence is not elliptical.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return tail_dependence(x, y, q), tail_dependence(-x, -y, q)


def sync_correlation(early: np.ndarray, late: np.ndarray) -> tuple[float, float]:
    """Correlation of two markets with non-synchronous closes: (same-day, lead-lag adjusted).

    ``early[t]`` and ``late[t]`` are returns dated t of the market that closes
    first and the one that closes later.  If the common shock arriving between
    the two closes is independent of the one arriving before the early close,
    then Cov(early_t, late_t) captures only the part before the early close of
    date t and Cov(early_t, late_{t-1}) captures the rest, so

        rho_sync = [Cov(early_t, late_t) + Cov(early_t, late_{t-1})] / (sd_early sd_late)

    (the lead-lag sum used for betas by Scholes & Williams 1977, J. Financial
    Economics 5, and for covariances of asynchronous markets by Burns, Engle &
    Mezrich 1998).  It assumes no genuine lead-lag predictability; with
    autocorrelated returns it is biased.  There is no equally simple fix for
    tail dependence.
    """
    x = np.asarray(early, dtype=float)
    y = np.asarray(late, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    xc, yc = x - x.mean(), y - y.mean()
    sd = np.sqrt(np.mean(xc * xc) * np.mean(yc * yc))
    same = float(np.mean(xc * yc) / sd)
    lead = float(np.mean(xc[1:] * yc[:-1]) / sd)
    return same, same + lead
