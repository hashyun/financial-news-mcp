"""Walk-forward VaR / ES validation without lookahead.

At each refit date the models see only the previous ``window`` returns; the
forecasts for the following ``step`` days use parameters from that fit and, for
the volatility-filtered and covariate methods, only data dated before the
forecast day.  The shrinkage of the partially pooled methods is itself chosen
from forecast scores of *earlier* blocks, so nothing in a forecast depends on
data from its own day or later (a test changes the future and checks this).

Forecasts are then compared with what happened:

* violation counts - Kupiec (1995) and Christoffersen (1998), with exact /
  permutation p-values (``vartests.py``);
* expected shortfall - Acerbi & Szekely (2014) Z2 and the McNeil & Frey (2000)
  bootstrap test;
* scores - tick loss and the censored log score, with Diebold-Mariano tests
  against the plain POT forecast.  Counts only test *unconditional* coverage,
  which an unconditional model has almost by construction; whether conditioning
  on the uncertainty index helps shows up in the scores and in coverage split
  by the forecast day's regime.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .covariate import _params as _smooth_params
from .covariate import fit_gpd_regression, fit_rate_logit
from .gpd import fit_gpd_mle
from .pooling import LAMBDA_GRID, ShrinkageChoice, shrunk_gpd_params, shrunk_rates
from .pot import fit_pot
from .vartests import (TailSampler, acerbi_szekely_z2, christoffersen_exact_p,  # noqa: F401  (re-exported)
                       christoffersen_independence, diebold_mariano, fz0_score, kupiec_exact_p, kupiec_pof,
                       mcneil_frey_test, quantile_score)
from .volfilter import ar1_garch_filter, ewma_filter, fit_ar1_garch11

METHODS = ("normal", "historical", "evt", "cond_normal", "cond_evt", "garch_evt",
           "regime_evt", "regime_shrunk", "regime_smooth", "garch_regime")
REGIME_METHODS = ("regime_evt", "regime_shrunk", "regime_smooth")  # regimes on the raw losses
COVARIATE_METHODS = REGIME_METHODS + ("garch_regime",)
POT_FAMILY = ("evt",) + REGIME_METHODS  # share threshold and scale, so their log scores are comparable
SMOOTH_GRID: tuple[float, ...] = (0.0, 30.0, 100.0, 300.0, np.inf)
_LOG_FLOOR = float(np.log(1e-8))  # floor for one day's log density (a loss beyond a fitted finite endpoint)


@dataclass
class _PotParams:
    """Per-day POT forecast: loss = loc + scale * Z, P(Z > z) = zeta (1 + xi (z - u) / beta)^(-1/xi)."""

    zeta: np.ndarray
    xi: np.ndarray
    beta: np.ndarray
    u: np.ndarray
    loc: np.ndarray
    scale: np.ndarray

    @classmethod
    def empty(cls, n: int) -> "_PotParams":
        nan = lambda: np.full(n, np.nan)  # noqa: E731
        return cls(nan(), nan(), nan(), nan(), np.zeros(n), np.ones(n))

    def set(self, sel, zeta, xi, beta, u, loc=0.0, scale=1.0) -> None:
        self.zeta[sel], self.xi[sel], self.beta[sel], self.u[sel] = zeta, xi, beta, u
        self.loc[sel], self.scale[sel] = loc, scale


def _pot_quantile(q: float, zeta: np.ndarray, xi: np.ndarray, beta: np.ndarray, u: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised POT quantile and expected shortfall of Z (see ``pot.gpd_var`` / ``gpd_es``)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        c = (1.0 - q) / zeta
        small = np.abs(xi) < 1e-9
        xs = np.where(small, 1.0, xi)
        zq = np.where(small, u - beta * np.log(c), u + beta / xs * np.expm1(-xs * np.log(c)))
        es = np.where(xi < 1.0, zq / (1.0 - xi) + (beta - xi * u) / (1.0 - xi), np.inf)
    return zq, es


def _gpd_logpdf_each(y: np.ndarray, xi: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Log GPD density of y[i] under (xi[i], beta[i]), floored at ``_LOG_FLOOR``."""
    y, xi, beta = (np.asarray(v, dtype=float) for v in (y, xi, beta))
    small = np.abs(xi) < 1e-9
    xs = np.where(small, 1.0, xi)
    t = 1.0 + xs * y / beta
    with np.errstate(invalid="ignore", divide="ignore"):
        lp = np.where(small, -np.log(beta) - y / beta,
                      np.where(t > 0, -np.log(beta) - (1.0 + 1.0 / xs) * np.log(np.where(t > 0, t, 1.0)), -np.inf))
    return np.maximum(lp, _LOG_FLOOR)


class _RegimeEngine:
    """Regime / covariate tails on one "base" loss series, with online choice of the shrinkage.

    The base series is either the raw losses or the losses of volatility-filtered
    residuals.  ``roles`` maps "hard", "shrunk", "smooth" to the method names
    whose per-day POT parameters this engine fills in.
    """

    def __init__(self, roles: dict[str, str], n_reg: int, lam_grid, rate_grid, smooth_grid,
                 min_exceedances: int, fixed_shrinkage) -> None:
        self.roles, self.n_reg = roles, n_reg
        self.lam_grid, self.rate_grid, self.smooth_grid = tuple(lam_grid), tuple(rate_grid), tuple(smooth_grid)
        self.min_exceedances, self.fixed = min_exceedances, fixed_shrinkage
        self.score_gpd = np.zeros(len(self.lam_grid))
        self.score_rate = np.zeros(len(self.rate_grid))
        self.sm_gpd = np.zeros(len(self.smooth_grid))
        self.sm_rate = np.zeros(len(self.smooth_grid))
        self.sm_start: dict[int, np.ndarray] = {}
        self.path: list[dict] = []

    def step(self, pot: dict, base_tr: np.ndarray, cov_tr: np.ndarray, base_fwd: np.ndarray,
             cov_fwd: np.ndarray, pooled, cuts: np.ndarray, days: np.ndarray, loc, scale, date) -> np.ndarray:
        """Fit on the window, fill the forecast days, then score the block.  Returns forecast-day regimes."""
        u = pooled.threshold
        ok = np.isfinite(cov_tr)
        code_tr = np.where(ok, np.searchsorted(cuts, np.where(ok, cov_tr, 0.0), side="right"), -1)
        have = np.isfinite(cov_fwd)
        code_f = np.where(have, np.searchsorted(cuts, np.nan_to_num(cov_fwd), side="right"), -1)
        cf_safe = np.where(have, code_f, 0)
        exc_f = have & (base_fwd > u)
        exceed = base_tr > u
        y, code_y = base_tr[exceed] - u, code_tr[exceed]
        n_r = np.array([np.sum(code_tr == c) for c in range(self.n_reg)])
        k_r = np.array([np.sum(code_y == c) for c in range(self.n_reg)])
        sel = days[have]
        loc_h = loc[have] if isinstance(loc, np.ndarray) else loc
        scale_h = scale[have] if isinstance(scale, np.ndarray) else scale

        if "hard" in self.roles:
            p = pot[self.roles["hard"]]
            for c in range(self.n_reg):
                pick = code_f == c
                if not pick.any() or n_r[c] == 0:
                    continue
                if k_r[c] >= self.min_exceedances:
                    g = fit_gpd_mle(y[code_y == c])
                    xi_c, beta_c = g.xi, g.beta
                else:
                    xi_c, beta_c = pooled.xi, pooled.beta
                p.set(days[pick], k_r[c] / n_r[c], xi_c, beta_c, u,
                      loc[pick] if isinstance(loc, np.ndarray) else loc,
                      scale[pick] if isinstance(scale, np.ndarray) else scale)

        if "shrunk" in self.roles:
            xi_g, beta_g = shrunk_gpd_params(y, code_y, self.n_reg, self.lam_grid)
            zeta_g = shrunk_rates(k_r, n_r, pooled.zeta, self.rate_grid)
            if self.fixed is not None:
                xi_u = shrunk_gpd_params(y, code_y, self.n_reg, (self.fixed[0],))
                use = (xi_u[0][0], xi_u[1][0], shrunk_rates(k_r, n_r, pooled.zeta, (self.fixed[1],))[0],
                       self.fixed[0], self.fixed[1])
            else:
                i_g, i_z = _leader(self.score_gpd), _leader(self.score_rate)
                use = (xi_g[i_g], beta_g[i_g], zeta_g[i_z], self.lam_grid[i_g], self.rate_grid[i_z])
            pot[self.roles["shrunk"]].set(sel, use[2][code_f[have]], use[0][code_f[have]],
                                          use[1][code_f[have]], u, loc_h, scale_h)
            self.path.append({"date": date, "method": self.roles["shrunk"], "lam_gpd": use[3], "lam_rate": use[4]})
            # score every grid value on this block; the scores are only read from the next refit on
            z_day = np.clip(zeta_g[:, cf_safe], 1e-12, 1.0 - 1e-12)
            self.score_rate += np.sum(np.where(exc_f, np.log(z_day), np.log1p(-z_day)) * have, axis=1)
            if exc_f.any():
                ye, ce = base_fwd[exc_f] - u, code_f[exc_f]
                for i in range(len(self.lam_grid)):
                    self.score_gpd[i] += float(np.sum(_gpd_logpdf_each(ye, xi_g[i, ce], beta_g[i, ce])))

        if "smooth" in self.roles and ok.sum() > 10:
            mean_c, sd_c = float(cov_tr[ok].mean()), float(cov_tr[ok].std())
            if sd_c > 0 and exceed[ok].sum() >= 10:
                xs_tr = (cov_tr[ok] - mean_c) / sd_c
                xs_y = xs_tr[exceed[ok]]
                y_ok = base_tr[ok][exceed[ok]] - u
                xs_f = np.clip((np.where(have, cov_fwd, mean_c) - mean_c) / sd_c, xs_tr.min(), xs_tr.max())
                fits = []
                for i, lam_s in enumerate(self.smooth_grid):
                    coef, _ = fit_gpd_regression(y_ok, xs_y, lam_s, start=self.sm_start.get(i))
                    self.sm_start[i] = coef
                    fits.append((coef, fit_rate_logit(exceed[ok], xs_tr, lam_s)))
                i_g, i_z = _leader(self.sm_gpd), _leader(self.sm_rate)
                zeta_s, xi_s, beta_s = _smooth_params(fits[i_g][0], fits[i_z][1], xs_f)
                pot[self.roles["smooth"]].set(sel, zeta_s[have], xi_s[have], beta_s[have], u, loc_h, scale_h)
                self.path.append({"date": date, "method": self.roles["smooth"],
                                  "lam_gpd": self.smooth_grid[i_g], "lam_rate": self.smooth_grid[i_z]})
                for i in range(len(self.smooth_grid)):
                    z_i, xi_i, beta_i = _smooth_params(fits[i][0], fits[i][1], xs_f)
                    z_i = np.clip(z_i, 1e-12, 1.0 - 1e-12)
                    self.sm_rate[i] += float(np.sum(np.where(exc_f, np.log(z_i), np.log1p(-z_i))[have]))
                    if exc_f.any():
                        self.sm_gpd[i] += float(np.sum(_gpd_logpdf_each(base_fwd[exc_f] - u, xi_i[exc_f],
                                                                        beta_i[exc_f])))
        return code_f

    def choices(self) -> dict:
        out = {}
        if "shrunk" in self.roles:
            i_g, i_z = _leader(self.score_gpd), _leader(self.score_rate)
            out[self.roles["shrunk"]] = ShrinkageChoice(
                float(self.lam_grid[i_g]), float(self.rate_grid[i_z]), "walk-forward",
                dict(zip(map(float, self.lam_grid), map(float, self.score_gpd))),
                dict(zip(map(float, self.rate_grid), map(float, self.score_rate))))
        if "smooth" in self.roles:
            i_g, i_z = _leader(self.sm_gpd), _leader(self.sm_rate)
            out[self.roles["smooth"]] = ShrinkageChoice(
                float(self.smooth_grid[i_g]), float(self.smooth_grid[i_z]), "walk-forward",
                dict(zip(map(float, self.smooth_grid), map(float, self.sm_gpd))),
                dict(zip(map(float, self.smooth_grid), map(float, self.sm_rate))))
        return out


@dataclass
class WalkForward:
    var: dict[tuple[str, float], pd.Series]  # (method, level) -> VaR forecasts
    es: dict[tuple[str, float], pd.Series]
    losses: pd.Series
    summary: pd.DataFrame
    by_regime: pd.DataFrame = field(default_factory=pd.DataFrame)  # coverage split by forecast-day regime
    log_scores: pd.DataFrame = field(default_factory=pd.DataFrame)  # censored log score, POT family
    shrinkage: dict = field(default_factory=dict)  # method -> ShrinkageChoice (leader after the last block)
    shrinkage_path: pd.DataFrame = field(default_factory=pd.DataFrame)  # what each block actually used
    samplers: dict = field(default_factory=dict, repr=False)


def _leader(scores: np.ndarray) -> int:
    """Index of the best cumulative score; ties go to the largest lam (most pooling)."""
    return int(scores.size - 1 - np.argmax(scores[::-1]))


def walk_forward_var(
    returns: pd.Series,
    levels: tuple[float, ...] = (0.99, 0.995),
    window: int = 1000,
    step: int = 21,
    methods: tuple[str, ...] = METHODS,
    covariate: pd.Series | None = None,
    regime_quantiles: tuple[float, ...] = (0.5, 0.8),
    threshold_quantile: float = 0.90,
    lam: float = 0.94,
    min_exceedances: int = 25,
    lam_grid: tuple[float, ...] = LAMBDA_GRID,
    rate_grid: tuple[float, ...] = LAMBDA_GRID,
    smooth_grid: tuple[float, ...] = SMOOTH_GRID,
    fixed_shrinkage: tuple[float, float] | None = None,
    regime_cuts: tuple[float, ...] | None = None,
    garch_refit_every: int = 12,
    tests: bool = True,
    n_sim: int = 2000,
    seed: int = 0,
) -> WalkForward:
    """Out-of-sample one-day VaR / ES forecasts, violation counts, ES tests and scores.

    Methods:
      normal         mean and standard deviation of the window, normal quantile
      historical     empirical quantile of the window
      evt            POT on the window's losses (unconditional)
      cond_normal    EWMA volatility times the normal quantile
      cond_evt       EWMA volatility times the POT quantile of the filtered residuals
      garch_evt      AR(1)-GARCH(1,1) by Gaussian QML, POT on its residuals
                     (McNeil & Frey 2000); GARCH parameters are re-estimated
                     every ``garch_refit_every`` refits, the tail every refit
      regime_evt     POT by uncertainty regime, each regime on its own (a regime
                     with fewer than ``min_exceedances`` exceedances borrows the
                     pooled GPD); cut points are quantiles of the covariate
                     inside the window, or ``regime_cuts`` if given
      regime_shrunk  the same regimes, partially pooled (``pooling.py``)
      regime_smooth  POT parameters as smooth functions of the covariate
                     (``covariate.py``)

    The regime methods use the covariate value attached to the forecast day,
    which must already be lagged (``regimes.prepare_uncertainty``).

    Shrinkage for ``regime_shrunk`` / ``regime_smooth``: every value on the
    grid is fitted at every refit and scored on the following block with the
    censored log score (log(1 - zeta) on a day below the threshold,
    log zeta + log g(excess) on a day above it; the rate part and the GPD part
    are scored separately and each picks its own lam).  A block is forecast
    with the lam whose cumulative score over *previous* blocks is best, ties
    going to more pooling, so the first block uses the pooled model.
    ``fixed_shrinkage=(lam_gpd, lam_rate)`` switches the selection off for
    ``regime_shrunk`` (used by the diagnostic studies).

    The threshold is a fixed quantile of each window, so no threshold is tuned
    on data the forecast is later tested against.
    """
    r = returns.dropna()
    x = r.to_numpy(dtype=float)
    loss = -x
    n = x.size
    if n <= window + 1:
        raise ValueError(f"need more than window + 1 = {window + 1} observations, got {n}")
    methods = tuple(m for m in methods if m not in COVARIATE_METHODS or covariate is not None)
    # 국면별 초과확률이 1-q 보다 작은 날에는 국면 꼬리가 그 수준에 닿지 않아 풀링 꼬리로 대신한다.
    # 그 대체는 기준 방법이 같이 돌 때만 가능하므로, 빠져 있으면 조용히 틀린 VaR 을 내지 않고 멈춘다.
    if any(m in REGIME_METHODS for m in methods) and "evt" not in methods:
        raise ValueError("국면 방법(regime_evt, regime_shrunk, regime_smooth)은 'evt' 와 함께 지정해야 한다")
    if "garch_regime" in methods and "garch_evt" not in methods:
        raise ValueError("'garch_regime' 은 'garch_evt' 와 함께 지정해야 한다")
    need_regimes = any(m in REGIME_METHODS for m in methods)
    cov = covariate.reindex(r.index).to_numpy(dtype=float) if covariate is not None else None
    var = {(m, q): np.full(n, np.nan) for m in methods for q in levels}
    es = {(m, q): np.full(n, np.nan) for m in methods for q in levels}
    pot = {m: _PotParams.empty(n) for m in methods if m not in ("normal", "historical", "cond_normal")}
    norm_mu = {m: np.full(n, np.nan) for m in ("normal", "cond_normal")}
    norm_sd = {m: np.full(n, np.nan) for m in ("normal", "cond_normal")}
    hist_pools: dict[float, list[np.ndarray]] = {q: [] for q in levels}
    hist_id = np.full(n, -1)
    regime_code = np.full(n, -1)
    burn = 20
    n_reg = (len(regime_cuts) if regime_cuts is not None else len(regime_quantiles)) + 1
    roles = {role: m for role, m in (("hard", "regime_evt"), ("shrunk", "regime_shrunk"),
                                     ("smooth", "regime_smooth")) if m in methods}
    raw_engine = _RegimeEngine(roles, n_reg, lam_grid, rate_grid, smooth_grid, min_exceedances, fixed_shrinkage)
    res_engine = _RegimeEngine({"shrunk": "garch_regime"}, n_reg, lam_grid, rate_grid, smooth_grid,
                               min_exceedances, None)
    garch_params: dict | None = None

    def cut_points(ctr: np.ndarray) -> np.ndarray | None:
        ok = np.isfinite(ctr)
        if ok.sum() < ctr.size // 2:
            return None
        return (np.asarray(regime_cuts, dtype=float) if regime_cuts is not None
                else np.quantile(ctr[ok], regime_quantiles))

    for k, t0 in enumerate(range(window, n, step)):
        t1 = min(t0 + step, n)
        fwd = slice(t0, t1)
        days = np.arange(t0, t1)
        tr = x[t0 - window:t0]
        ltr = -tr
        if "normal" in methods:
            norm_mu["normal"][fwd] = -tr.mean()
            norm_sd["normal"][fwd] = tr.std(ddof=1)
        if "historical" in methods:
            for q in levels:
                v = float(np.quantile(ltr, q))
                var[("historical", q)][fwd] = v
                es[("historical", q)][fwd] = float(ltr[ltr >= v].mean())
                hist_pools[q].append(ltr[ltr >= v])
            hist_id[fwd] = k
        pooled = None
        if "evt" in methods or need_regimes:
            pooled = fit_pot(ltr, quantile=threshold_quantile)
        if "evt" in methods:
            pot["evt"].set(fwd, pooled.zeta, pooled.xi, pooled.beta, pooled.threshold)
        if "cond_normal" in methods or "cond_evt" in methods:
            filt = ewma_filter(x[t0 - window:t1], lam=lam)  # sigma[t] uses data before t only
            sig_fwd = filt.sigma[window:]
            if "cond_normal" in methods:
                norm_mu["cond_normal"][fwd] = 0.0
                norm_sd["cond_normal"][fwd] = sig_fwd
            if "cond_evt" in methods:
                tail = fit_pot(-filt.resid[burn:window], quantile=threshold_quantile)
                pot["cond_evt"].set(fwd, tail.zeta, tail.xi, tail.beta, tail.threshold, 0.0, sig_fwd)
        if "garch_evt" in methods or "garch_regime" in methods:
            if garch_params is None or k % max(garch_refit_every, 1) == 0:
                garch_params = fit_ar1_garch11(tr)
            gf = ar1_garch_filter(x[t0 - window:t1], garch_params)  # mean[t], sigma[t] use data before t
            tail = fit_pot(-gf.resid[burn:window], quantile=threshold_quantile)
            g_loc, g_scale = -gf.mean[window:], gf.sigma[window:]
            if "garch_evt" in methods:
                pot["garch_evt"].set(fwd, tail.zeta, tail.xi, tail.beta, tail.threshold, g_loc, g_scale)
            if "garch_regime" in methods:
                pot["garch_regime"].set(fwd, tail.zeta, tail.xi, tail.beta, tail.threshold, g_loc, g_scale)
                cuts = cut_points(cov[t0 - window + burn:t0])
                if cuts is not None:
                    res_engine.step(pot, -gf.resid[burn:window], cov[t0 - window + burn:t0], -gf.resid[window:],
                                    cov[fwd], tail, cuts, days, g_loc, g_scale, r.index[t0])
        if need_regimes:
            for m in roles.values():
                pot[m].set(fwd, pooled.zeta, pooled.xi, pooled.beta, pooled.threshold)
            cuts = cut_points(cov[t0 - window:t0])
            if cuts is not None:
                regime_code[fwd] = raw_engine.step(pot, ltr, cov[t0 - window:t0], loss[fwd], cov[fwd], pooled,
                                                   cuts, days, 0.0, 1.0, r.index[t0])

    # ---- risk measures and the forecast tails beyond VaR ------------------------------------- #
    samplers: dict[tuple[str, float], TailSampler] = {}
    for m in methods:
        for q in levels:
            if m in ("normal", "cond_normal"):
                z = stats.norm.ppf(q)
                var[(m, q)] = norm_mu[m] + norm_sd[m] * z
                es[(m, q)] = norm_mu[m] + norm_sd[m] * stats.norm.pdf(z) / (1.0 - q)
                samplers[(m, q)] = TailSampler("normal", var=var[(m, q)], mu=norm_mu[m], sd=norm_sd[m], q=q)
            elif m == "historical":
                samplers[(m, q)] = TailSampler("empirical", var=var[(m, q)], pools=hist_pools[q], pool_id=hist_id)
            else:
                p = pot[m]
                zeta, xi, beta = p.zeta, p.xi, p.beta
                ref_name = "evt" if m in REGIME_METHODS else ("garch_evt" if m == "garch_regime" else None)
                if ref_name in pot:
                    # a regime whose exceedance rate is below 1 - q does not reach the level: use the pooled tail
                    low = (1.0 - q) > zeta
                    ref = pot[ref_name]
                    zeta, xi, beta = (np.where(low, ref.zeta, zeta), np.where(low, ref.xi, xi),
                                      np.where(low, ref.beta, beta))
                zq, esz = _pot_quantile(q, zeta, xi, beta, p.u)
                var[(m, q)] = p.loc + p.scale * zq
                es[(m, q)] = p.loc + p.scale * esz
                samplers[(m, q)] = TailSampler("gpd", var=var[(m, q)], xi=xi, scale=p.scale * (beta + xi * (zq - p.u)))

    test = slice(window, n)
    lt = loss[test]
    base_tick = {q: quantile_score(lt, var[("evt", q)][test], q) for q in levels} if "evt" in methods else {}
    rows = []
    for m in methods:
        for q in levels:
            v, e = var[(m, q)][test], es[(m, q)][test]
            hits = lt > v
            x_hit = int(hits.sum())
            _, p_uc = kupiec_pof(lt.size, x_hit, 1.0 - q)
            _, p_ind = christoffersen_independence(hits)
            es_ratio = float(lt[hits].mean() / e[hits].mean()) if x_hit and np.isfinite(e[hits]).all() else np.nan
            tick = quantile_score(lt, v, q)
            row = {"method": m, "level": q, "days": lt.size, "expected": lt.size * (1.0 - q),
                   "violations": x_hit, "ratio": x_hit / (lt.size * (1.0 - q)),
                   "kupiec_p": p_uc, "indep_p": p_ind, "loss_over_es": es_ratio,
                   "tick": float(tick.mean()), "fz0": float(np.nanmean(fz0_score(lt, v, e, q)))}
            if q in base_tick:
                row["tick_vs_evt"] = float(tick.mean() / base_tick[q].mean())
                row["dm_p"] = diebold_mariano(tick, base_tick[q])[1] if m != "evt" else np.nan
            if tests:
                sub = samplers[(m, q)]
                sampler = TailSampler(sub.kind, var=v, q=q,
                                      xi=None if sub.xi is None else sub.xi[test],
                                      scale=None if sub.scale is None else sub.scale[test],
                                      mu=None if sub.mu is None else sub.mu[test],
                                      sd=None if sub.sd is None else sub.sd[test],
                                      pools=sub.pools, pool_id=None if sub.pool_id is None else sub.pool_id[test])
                row["kupiec_p_exact"] = kupiec_exact_p(lt.size, x_hit, 1.0 - q)
                row["indep_p_exact"] = christoffersen_exact_p(hits, n_sim=n_sim, seed=seed)
                row["z2"], row["z2_p"] = acerbi_szekely_z2(lt, v, e, 1.0 - q, sampler, n_sim=n_sim, seed=seed)
                row["mf_resid"], row["mf_p"], _ = mcneil_frey_test(lt, v, e, n_boot=n_sim, seed=seed)
            rows.append(row)

    by_regime = pd.DataFrame()
    log_scores = pd.DataFrame()
    shrinkage: dict = {}
    if need_regimes:
        code_t = regime_code[test]
        reg_rows = []
        for m in (mm for mm in POT_FAMILY if mm in methods):
            for q in levels:
                hits = lt > var[(m, q)][test]
                for c in range(n_reg):
                    sel = code_t == c
                    d = int(sel.sum())
                    if d == 0:
                        continue
                    reg_rows.append({"method": m, "level": q, "regime": c, "days": d,
                                     "violations": int(hits[sel].sum()), "expected": d * (1.0 - q),
                                     "ratio": float(hits[sel].sum() / (d * (1.0 - q))),
                                     "kupiec_p_exact": kupiec_exact_p(d, int(hits[sel].sum()), 1.0 - q)})
        by_regime = pd.DataFrame(reg_rows)
        ls = {}
        for m in (mm for mm in POT_FAMILY if mm in methods):
            p = pot[m]
            z = np.clip(p.zeta[test], 1e-12, 1.0 - 1e-12)
            above = lt > p.u[test]
            dens = np.zeros(lt.size)
            dens[above] = _gpd_logpdf_each(lt[above] - p.u[test][above], p.xi[test][above], p.beta[test][above])
            ls[m] = np.where(above, np.log(z) + dens, np.log1p(-z))
        if "evt" in ls:
            log_scores = pd.DataFrame([
                {"method": m, "mean_log_score": float(sc.mean()),
                 "diff_vs_evt_per_1000d": float(1000.0 * (sc - ls["evt"]).mean()),
                 "dm_p": diebold_mariano(sc, ls["evt"])[1] if m != "evt" else np.nan}
                for m, sc in ls.items()])
        shrinkage.update(raw_engine.choices())
    if "garch_regime" in methods:
        shrinkage.update(res_engine.choices())
    path_rows = raw_engine.path + res_engine.path
    idx = r.index
    return WalkForward(
        var={key: pd.Series(v, index=idx) for key, v in var.items()},
        es={key: pd.Series(v, index=idx) for key, v in es.items()},
        losses=pd.Series(loss, index=idx),
        summary=pd.DataFrame(rows),
        by_regime=by_regime,
        log_scores=log_scores,
        shrinkage=shrinkage,
        shrinkage_path=pd.DataFrame(path_rows),
        samplers=samplers,
    )
