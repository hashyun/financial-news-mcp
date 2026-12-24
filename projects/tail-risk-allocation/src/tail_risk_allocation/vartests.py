"""Formal backtests for VaR and expected-shortfall forecasts, and forecast scores.

VaR
* ``kupiec_pof`` - Kupiec (1995) proportion-of-failures likelihood ratio, with
  the exact binomial p-value next to the chi-square one.
* ``christoffersen_independence`` - Christoffersen (1998) Markov test, with an
  exact permutation p-value (conditional on the number of violations).

ES
* ``acerbi_szekely_z2`` - the second test of Acerbi & Szekely (2014),
  "Backtesting expected shortfall", Risk 27(11); significance by simulating
  from the forecast tails.
* ``mcneil_frey_test`` - the bootstrap test on standardised exceedance
  residuals from the backtesting section of McNeil & Frey (2000), J. Empirical
  Finance 7.

Scores
* ``quantile_score`` - the tick (pinball) loss, consistent for the quantile.
* ``fz0_score`` - a joint VaR/ES score.
* ``diebold_mariano`` - Diebold & Mariano (1995) test of equal mean score.

Convention: losses are positive when money is lost; ``var`` and ``es`` are
forecasts of the loss quantile and the mean loss beyond it; ``alpha`` = 1 - q
is the tail probability.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats
from scipy.special import xlogy


# --------------------------------------------------------------------------- #
# VaR: unconditional coverage
# --------------------------------------------------------------------------- #
def _pof_lr(n: int, x: np.ndarray, p: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    phat = x / n
    ll0 = xlogy(n - x, 1.0 - p) + xlogy(x, p)
    ll1 = xlogy(n - x, 1.0 - phat) + xlogy(x, phat)
    return np.maximum(-2.0 * (ll0 - ll1), 0.0)


def kupiec_pof(n: int, x: int, p: float) -> tuple[float, float]:
    """Kupiec proportion-of-failures LR statistic and p-value (chi-square, 1 df).

    LR = -2 log[ (1-p)^(n-x) p^x / ((1-x/n)^(n-x) (x/n)^x) ].
    """
    if n <= 0:
        return float("nan"), float("nan")
    lr = float(_pof_lr(n, np.array(x), p))
    return lr, float(stats.chi2.sf(lr, 1))


def kupiec_exact_p(n: int, x: int, p: float) -> float:
    """Exact p-value of the Kupiec statistic: P(LR(X) >= LR(x)) for X ~ Binomial(n, p).

    No large-sample approximation; with about 20 expected violations the
    chi-square p-value is off in the second decimal.
    """
    if n <= 0:
        return float("nan")
    grid = np.arange(0, n + 1)
    lr = _pof_lr(n, grid, p)
    return float(np.sum(stats.binom.pmf(grid, n, p)[lr >= lr[x] - 1e-10]))


# --------------------------------------------------------------------------- #
# VaR: independence
# --------------------------------------------------------------------------- #
def _markov_lr(n00, n01, n10, n11) -> np.ndarray:
    n00, n01, n10, n11 = (np.asarray(v, dtype=float) for v in (n00, n01, n10, n11))
    tot = n00 + n01 + n10 + n11
    with np.errstate(invalid="ignore", divide="ignore"):
        pi = (n01 + n11) / tot
        pi01 = np.where(n00 + n01 > 0, n01 / (n00 + n01), 0.0)
        pi11 = np.where(n10 + n11 > 0, n11 / (n10 + n11), 0.0)
    ll0 = xlogy(n00 + n10, 1.0 - pi) + xlogy(n01 + n11, pi)
    ll1 = xlogy(n00, 1.0 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1.0 - pi11) + xlogy(n11, pi11)
    return np.maximum(-2.0 * (ll0 - ll1), 0.0)


def _transitions(h: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    a, b = h[..., :-1], h[..., 1:]
    return (np.sum(~a & ~b, axis=-1), np.sum(~a & b, axis=-1), np.sum(a & ~b, axis=-1), np.sum(a & b, axis=-1))


def christoffersen_independence(hits: np.ndarray) -> tuple[float, float]:
    """Christoffersen (1998) LR test that a violation today does not predict one tomorrow."""
    h = np.asarray(hits).astype(bool)
    if h.size < 2:
        return float("nan"), float("nan")
    n00, n01, n10, n11 = _transitions(h)
    if n01 + n11 == 0:
        return 0.0, 1.0
    lr = float(_markov_lr(n00, n01, n10, n11))
    return lr, float(stats.chi2.sf(lr, 1))


def christoffersen_exact_p(hits: np.ndarray, n_sim: int = 2000, seed: int | None = 0) -> float:
    """Permutation p-value of the Christoffersen statistic.

    Under independence (exchangeable violation indicators) every placement of
    the observed number of violations is equally likely, so the statistic is
    recomputed on ``n_sim`` random placements; p = (1 + #{LR* >= LR}) / (n_sim + 1).
    This is exact up to simulation error given the violation count and needs
    no chi-square approximation, which is poor when violations are rare.
    """
    h = np.asarray(hits).astype(bool)
    n, x = h.size, int(h.sum())
    if n < 2 or x == 0 or x == n:
        return 1.0
    lr = christoffersen_independence(h)[0]
    rng = np.random.default_rng(seed)
    if x > n // 8:  # many violations: permute full sequences
        sims = np.zeros((n_sim, n), dtype=bool)
        pos = np.argsort(rng.random((n_sim, n)), axis=1)[:, :x]
        np.put_along_axis(sims, pos, True, axis=1)
        lr_sim = _markov_lr(*_transitions(sims))
    else:  # few violations: draw their positions and count transitions from the gaps
        pos = np.sort(rng.integers(0, n, size=(n_sim, x)), axis=1)
        for _ in range(200):  # redraw rows with repeated positions (sampling without replacement)
            dup = np.any(np.diff(pos, axis=1) == 0, axis=1)
            if not dup.any():
                break
            pos[dup] = np.sort(rng.integers(0, n, size=(int(dup.sum()), x)), axis=1)
        n11 = np.sum(np.diff(pos, axis=1) == 1, axis=1)
        n01 = x - n11 - (pos[:, 0] == 0)
        n10 = x - n11 - (pos[:, -1] == n - 1)
        lr_sim = _markov_lr((n - 1) - n01 - n10 - n11, n01, n10, n11)
    return float((1 + np.sum(lr_sim >= lr - 1e-10)) / (n_sim + 1))


# --------------------------------------------------------------------------- #
# forecast tails (what a simulation under the null needs)
# --------------------------------------------------------------------------- #
@dataclass
class TailSampler:
    """Distribution of the loss beyond VaR on each forecast day, for simulation under H0.

    ``kind="gpd"``: loss = var + GPD(xi, scale).  ``"normal"``: loss is
    N(mu, sd) truncated below at its q-quantile.  ``"empirical"``: loss is
    drawn from ``pools[pool_id[t]]``, the tail sample the forecast was made from.
    """

    kind: str
    var: np.ndarray = field(repr=False)
    xi: np.ndarray | None = field(default=None, repr=False)
    scale: np.ndarray | None = field(default=None, repr=False)
    mu: np.ndarray | None = field(default=None, repr=False)
    sd: np.ndarray | None = field(default=None, repr=False)
    q: float = float("nan")
    pools: list | None = field(default=None, repr=False)
    pool_id: np.ndarray | None = field(default=None, repr=False)

    def draw(self, days: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """One loss beyond VaR for each entry of ``days`` (indices into the forecast arrays)."""
        u = rng.uniform(size=days.size)
        if self.kind == "gpd":
            xi, sc = self.xi[days], self.scale[days]
            small = np.abs(xi) < 1e-9
            xs = np.where(small, 1.0, xi)
            exc = np.where(small, -sc * np.log1p(-u), sc / xs * np.expm1(-xs * np.log1p(-u)))
            return self.var[days] + exc
        if self.kind == "normal":
            return self.mu[days] + self.sd[days] * stats.norm.ppf(self.q + u * (1.0 - self.q))
        if self.kind == "empirical":
            out = np.empty(days.size)
            ids = self.pool_id[days]
            for k in np.unique(ids):
                sel = ids == k
                pool = self.pools[int(k)]
                out[sel] = pool[(u[sel] * pool.size).astype(int)]
            return out
        raise ValueError(f"unknown tail kind: {self.kind}")


# --------------------------------------------------------------------------- #
# ES tests
# --------------------------------------------------------------------------- #
def acerbi_szekely_z2(
    losses: np.ndarray, var: np.ndarray, es: np.ndarray, alpha: float,
    sampler: TailSampler | None = None, n_sim: int = 2000, seed: int | None = 0,
) -> tuple[float, float]:
    """Acerbi-Szekely (2014) Z2 statistic and its simulated p-value.

    In loss notation, with I_t = 1{L_t > VaR_t} and T forecast days,

        Z2 = 1 - (1 / (T alpha)) * sum_t L_t I_t / ES_t.

    E[Z2] = 0 when both VaR and ES are right; Z2 < 0 means the realised tail
    losses were larger and/or more frequent than forecast, so the test is
    one-sided and joint in VaR and ES.  The p-value is P(Z2* <= Z2) with Z2*
    simulated under H0: violations are independent Bernoulli(alpha) and the
    loss on a violation day is drawn from that day's forecast tail
    (``sampler``).  Without a sampler only the statistic is returned (p = nan).
    """
    loss = np.asarray(losses, dtype=float)
    var = np.asarray(var, dtype=float)
    es = np.asarray(es, dtype=float)
    ok = np.isfinite(var) & np.isfinite(es) & (es > 0)
    t_days = int(ok.sum())
    if t_days == 0:
        return float("nan"), float("nan")
    hit = ok & (loss > var)
    z2 = 1.0 - float(np.sum(loss[hit] / es[hit])) / (t_days * alpha)
    if sampler is None:
        return z2, float("nan")
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(ok)
    counts = rng.binomial(t_days, alpha, size=n_sim)
    total = int(counts.sum())
    days = idx[rng.integers(0, t_days, size=total)]  # which day each simulated violation falls on
    ratio = sampler.draw(days, rng) / es[days]
    owner = np.repeat(np.arange(n_sim), counts)
    z_sim = 1.0 - np.bincount(owner, weights=ratio, minlength=n_sim) / (t_days * alpha)
    return z2, float((1 + np.sum(z_sim <= z2)) / (n_sim + 1))


def mcneil_frey_test(
    losses: np.ndarray, var: np.ndarray, es: np.ndarray, scale: np.ndarray | None = None,
    n_boot: int = 2000, seed: int | None = 0,
) -> tuple[float, float, int]:
    """McNeil-Frey (2000) bootstrap test that ES is not underestimated.

    On violation days the residual r_t = (L_t - ES_t) / s_t should have mean
    zero.  McNeil & Frey divide by the forecast volatility; here the default
    scale is s_t = ES_t - VaR_t, which is proportional to the forecast
    volatility for the conditional methods and constant within a window for
    the unconditional ones, so one definition serves every method.  H0: mean
    zero against H1: mean > 0 (losses beyond VaR are larger than forecast),
    tested with the one-sample bootstrap t-test of Efron & Tibshirani (1993,
    ch. 16): resample the centred residuals and compare t-statistics.  Returns
    (mean residual, p-value, number of violations); p is nan with fewer than
    5 violations.
    """
    loss = np.asarray(losses, dtype=float)
    var = np.asarray(var, dtype=float)
    es = np.asarray(es, dtype=float)
    s = (es - var) if scale is None else np.asarray(scale, dtype=float)
    hit = np.isfinite(var) & np.isfinite(es) & (loss > var) & (s > 0)
    r = (loss[hit] - es[hit]) / s[hit]
    n = r.size
    if n < 5 or r.std(ddof=1) == 0:
        return (float(r.mean()) if n else float("nan")), float("nan"), int(n)
    t_obs = r.mean() / (r.std(ddof=1) / np.sqrt(n))
    rng = np.random.default_rng(seed)
    centred = r - r.mean()
    boot = centred[rng.integers(0, n, size=(n_boot, n))]
    sd = boot.std(axis=1, ddof=1)
    t_boot = np.where(sd > 0, boot.mean(axis=1) / (np.where(sd > 0, sd, 1.0) / np.sqrt(n)), 0.0)
    return float(r.mean()), float((1 + np.sum(t_boot >= t_obs)) / (n_boot + 1)), int(n)


# --------------------------------------------------------------------------- #
# scores
# --------------------------------------------------------------------------- #
def quantile_score(losses: np.ndarray, var: np.ndarray, q: float) -> np.ndarray:
    """Tick loss of a q-quantile forecast, per day: (1{L > v} - (1 - q)) (L - v) >= 0.

    The expected score is minimised by the true conditional quantile (Koenker &
    Bassett 1978; Gneiting 2011, JASA 106), so a lower average means a better
    VaR forecast in the conditional sense that violation counts cannot see.
    """
    loss = np.asarray(losses, dtype=float)
    v = np.asarray(var, dtype=float)
    return ((loss > v).astype(float) - (1.0 - q)) * (loss - v)


def fz0_score(losses: np.ndarray, var: np.ndarray, es: np.ndarray, q: float) -> np.ndarray:
    """Joint VaR/ES score FZ0 of Patton, Ziegel & Chen (2019, J. Econometrics 211), per day.

    In loss notation with alpha = 1 - q and ES > 0:

        S = 1{L > v} (L - v) / (alpha e) + v / e + log(e) - 1.

    It belongs to the Fissler-Ziegel (2016) class of scores that are jointly
    consistent for (VaR, ES).  The formula is written from memory of the
    paper; the test suite checks numerically that its expectation is minimised
    at the true (VaR, ES) of a known distribution.
    """
    loss = np.asarray(losses, dtype=float)
    v = np.asarray(var, dtype=float)
    e = np.asarray(es, dtype=float)
    alpha = 1.0 - q
    with np.errstate(invalid="ignore", divide="ignore"):
        return (loss > v) * (loss - v) / (alpha * e) + v / e + np.log(e) - 1.0


def diebold_mariano(score_a: np.ndarray, score_b: np.ndarray, lags: int | None = None) -> tuple[float, float]:
    """Diebold-Mariano (1995, JBES 13) test of equal mean score; returns (statistic, two-sided p).

    d_t = score_a - score_b; the long-run variance uses a Bartlett kernel with
    ``lags`` (default floor(T^(1/3))).  Negative statistic: forecast a scores lower (better).
    """
    d = np.asarray(score_a, dtype=float) - np.asarray(score_b, dtype=float)
    d = d[np.isfinite(d)]
    t = d.size
    if t < 10 or np.allclose(d, d[0]):
        return float("nan"), float("nan")
    lags = int(np.floor(t ** (1.0 / 3.0))) if lags is None else lags
    dc = d - d.mean()
    lrv = float(dc @ dc) / t
    for k in range(1, lags + 1):
        lrv += 2.0 * (1.0 - k / (lags + 1.0)) * float(dc[k:] @ dc[:-k]) / t
    if lrv <= 0:
        return float("nan"), float("nan")
    stat = float(d.mean() / np.sqrt(lrv / t))
    return stat, float(2.0 * stats.norm.sf(abs(stat)))
