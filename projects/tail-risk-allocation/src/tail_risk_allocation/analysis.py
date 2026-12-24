"""End-to-end pipeline behind the report: data -> regimes -> tails -> weights."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import allocation as alloc
from .backtest import WalkForward, walk_forward_var
from .conditional import fit_conditional_evt
from .copula import TCopula, bootstrap_t_copula, fit_t_copula
from .covariate import SmoothTail, fit_smooth_tail
from .data import align_closes, load_epu, load_prices, to_returns
from .dependence import tail_asymmetry, tail_dependence_by_regime, tail_dependence_ci
from .pooling import ShrinkageChoice, fit_regime_tails_shrunk, shrunk_interval
from .portfolio import PortfolioReport, analyse_portfolio, load_portfolio, portfolio_returns
from .pot import TailFit, es_ci_profile, var_ci_profile, xi_ci_profile
from .regimes import (LRTest, RegimeLabels, RegimeTails, current_run_length, exceedance_rate_test,
                      fit_regime_tails, lr_test_equal_tails, prepare_uncertainty, quantile_regimes,
                      shift_calibrated_tests)
from .scenarios import FilteredPanel, filter_panel, simulate_scenarios
from .stability import WeightStability, weight_stability
from .threshold import ThresholdChoice, select_threshold
from .tree import GPDTree


@dataclass
class AssetTail:
    name: str
    choice: ThresholdChoice
    tails: RegimeTails
    table: pd.DataFrame  # one row per regime plus "all"; hard fit, with the shrunk columns (*_s) alongside
    tests: list[LRTest]
    conditional: pd.DataFrame  # index level: VaR, ES one day ahead
    sigma_next: float
    cond_xi: float = float("nan")  # shape of the filtered-residual loss tail
    shrunk: dict[str, TailFit] = field(default_factory=dict)
    smooth: SmoothTail | None = None
    smooth_now: dict = field(default_factory=dict)  # smooth-model estimates at the current index value
    shift: dict = field(default_factory=dict)  # dependence-robust p-values


@dataclass
class Analysis:
    asof: pd.Timestamp
    config: dict
    demo: bool
    returns: pd.DataFrame
    classes: dict[str, str]
    epu: pd.Series
    uncertainty: pd.Series
    regimes: RegimeLabels
    regime_info: dict
    assets: dict[str, AssetTail]
    tree: pd.DataFrame
    dependence: dict[str, pd.DataFrame]
    weights_current: pd.DataFrame
    weights_by_regime: dict[str, pd.DataFrame]
    backtests: dict[str, pd.DataFrame]
    portfolio: PortfolioReport | None = None
    portfolio_source: str | None = None
    notes: list[str] = field(default_factory=list)
    shrinkage: dict[str, ShrinkageChoice] = field(default_factory=dict)  # regime_shrunk / regime_smooth
    asymmetry: pd.DataFrame = field(default_factory=pd.DataFrame)  # joint-loss vs joint-gain dependence by regime
    dependence_ci: pd.DataFrame = field(default_factory=pd.DataFrame)  # current regime, block bootstrap
    copulas: dict[str, TCopula] = field(default_factory=dict)
    engines: pd.DataFrame = field(default_factory=pd.DataFrame)  # portfolio ES under FHS and t copula
    why: pd.DataFrame = field(default_factory=pd.DataFrame)  # tail-risk budget vs vol ERC decomposition
    stability: WeightStability | None = None
    update: dict = field(default_factory=dict)  # turnover-aware monthly update
    walkforward: dict[str, WalkForward] = field(default_factory=dict, repr=False)
    data_source: str = ""
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
def _fit_row(fit: TailFit, levels: tuple[float, ...], ci_level: float) -> dict:
    row: dict = {"n": fit.n, "n_exc": fit.n_exc, "zeta": fit.zeta, "xi": fit.xi,
                 "beta": fit.beta, "pooled_params": fit.pooled_params}
    row["xi_lo"], row["xi_hi"] = xi_ci_profile(fit, ci_level)
    for q in levels:
        if q < 1.0 - fit.zeta:
            continue
        row[f"VaR_{q}"] = fit.var(q)
        row[f"VaR_{q}_lo"], row[f"VaR_{q}_hi"] = var_ci_profile(fit, q, ci_level)
        row[f"ES_{q}"] = fit.es(q)
        row[f"ES_{q}_lo"], row[f"ES_{q}_hi"] = es_ci_profile(fit, q, ci_level)
    return row


def _shrunk_row(fit: TailFit, levels: tuple[float, ...], ci_level: float, seed: int) -> dict:
    row: dict = {"xi_s": fit.xi, "beta_s": fit.beta, "zeta_s": fit.zeta}
    for q in levels:
        if q < 1.0 - fit.zeta:
            continue
        iv = shrunk_interval(fit, q, ci_level, seed=seed)
        row["xi_s_lo"], row["xi_s_hi"] = iv["xi"]
        row[f"VaR_{q}_s"], row[f"ES_{q}_s"] = fit.var(q), fit.es(q)
        row[f"VaR_{q}_s_lo"], row[f"VaR_{q}_s_hi"] = iv["var"]
        row[f"ES_{q}_s_lo"], row[f"ES_{q}_s_hi"] = iv["es"]
    return row


def analyse_asset(name: str, returns: pd.Series, regimes: RegimeLabels, cfg: dict, seed: int = 0,
                  shrinkage: dict[str, ShrinkageChoice] | None = None,
                  uncertainty: pd.Series | None = None) -> AssetTail:
    """Threshold choice, regime tails (own, partially pooled, smooth) and tests for one asset."""
    evt = cfg["evt"]
    levels = tuple(evt["levels"])
    labels = regimes.labels.reindex(returns.index)
    keep = labels.notna().to_numpy()
    loss = -returns.to_numpy(dtype=float)[keep]
    lab = labels.to_numpy()[keep]
    choice = select_threshold(loss, method=evt["threshold_method"], quantile=evt["threshold_quantile"],
                              min_exceedances=int(evt["threshold_min_exceedances"]),
                              alpha=float(evt.get("threshold_alpha", 0.10)),
                              n_boot=int(evt.get("threshold_bootstrap", 200)), seed=seed)
    tails = fit_regime_tails(loss, lab, choice.threshold, regimes.names,
                             min_exceedances=evt["min_exceedances"])
    rows = {reg: _fit_row(fit, levels, evt["ci_level"]) for reg, fit in tails.by_regime.items()}
    rows["all"] = _fit_row(tails.pooled, levels, evt["ci_level"])
    sh = (shrinkage or {}).get("regime_shrunk") or ShrinkageChoice(50.0, 50.0, "default")
    shrunk = fit_regime_tails_shrunk(loss, lab, choice.threshold, regimes.names, sh.lam_gpd, sh.lam_rate)
    for reg, fit in shrunk.items():
        rows[reg].update(_shrunk_row(fit, levels, evt["ci_level"], seed))
    exc = tails.excesses()
    tests = [
        lr_test_equal_tails(exc, "joint", n_boot=int(evt["lr_bootstrap"]), seed=seed),
        lr_test_equal_tails(exc, "shape", n_boot=int(evt.get("shape_bootstrap", 0)), seed=seed),
        exceedance_rate_test(tails),
    ]
    shift: dict = {}
    if int(evt.get("shift_tests", 0)) > 0:
        shift = shift_calibrated_tests(loss, lab, choice.threshold, regimes.names,
                                       n_shift=int(evt["shift_tests"]), seed=seed)
    smooth, smooth_now = None, {}
    if uncertainty is not None:
        sm = (shrinkage or {}).get("regime_smooth") or ShrinkageChoice(100.0, 30.0, "default")
        cov = uncertainty.reindex(returns.index).to_numpy(dtype=float)[keep]
        try:
            smooth = fit_smooth_tail(loss, cov, choice.threshold, sm.lam_gpd, sm.lam_rate, compute_cov=True)
            x_now = float(cov[-1])
            x_calm = float(np.median(cov[lab == regimes.names[0]]))
            zeta, xi, beta = smooth.params(x_now)
            smooth_now = {"x": x_now, "zeta": float(zeta), "xi": float(xi), "beta": float(beta),
                          "slope_xi": float(smooth.coef_gpd[1]), "slope_logbeta": float(smooth.coef_gpd[3]),
                          "slope_rate": float(smooth.coef_rate[1])}
            for q in levels:
                if q < 1.0 - float(zeta):
                    continue
                iv = smooth.interval(q, x_now, evt["ci_level"], seed=seed)
                smooth_now[f"VaR_{q}"], smooth_now[f"ES_{q}"] = float(smooth.var(q, x_now)), float(smooth.es(q, x_now))
                smooth_now[f"VaR_{q}_lo"], smooth_now[f"VaR_{q}_hi"] = iv["var"]
                smooth_now[f"ES_{q}_lo"], smooth_now[f"ES_{q}_hi"] = iv["es"]
                smooth_now["xi_lo"], smooth_now["xi_hi"] = iv["xi"]
                smooth_now[f"ES_{q}_calm"] = float(smooth.es(q, x_calm))
        except ValueError:
            smooth = None
    cond = fit_conditional_evt(returns.to_numpy(dtype=float), vol_model=evt["vol_model"])
    conditional = pd.DataFrame({q: {"VaR": cond.var(q), "ES": cond.es(q)} for q in levels}).T
    return AssetTail(name, choice, tails, pd.DataFrame(rows).T, tests, conditional,
                     cond.filt.sigma_next, cond.tail.xi, shrunk, smooth, smooth_now, shift)


def tree_regimes(returns: pd.DataFrame, uncertainty: pd.Series, assets: dict[str, AssetTail],
                 cfg: dict) -> pd.DataFrame:
    """Tree splits of each asset's excesses on the uncertainty level and its change."""
    tc = cfg["tree"]
    change = uncertainty - uncertainty.shift(int(tc["change_days"]))
    X = pd.DataFrame({"log_epu": uncertainty, "d_log_epu": change}).reindex(returns.index).dropna()
    level_sorted = np.sort(uncertainty.dropna().to_numpy())
    rows = []
    for i, (name, at) in enumerate(assets.items()):
        loss = -returns[name].reindex(X.index).to_numpy(dtype=float)
        exceed = loss > at.choice.threshold
        tree = GPDTree(max_depth=int(tc["max_depth"]), min_exceedances=int(tc["min_exceedances"]),
                       criterion=tc["criterion"], n_perm=int(tc.get("n_perm", 199)),
                       permutation=tc.get("permutation", "shift"), alpha=float(tc.get("alpha", 0.05)),
                       honest=bool(tc.get("honest", False)), seed=int(cfg["scenarios"]["seed"]) + i)
        try:
            tree.fit(loss[exceed] - at.choice.threshold, X[exceed])
        except ValueError:
            continue
        leaves = tree.summary()
        splits = tree.splits()
        base = {"asset": name, "global_p": tree.global_pvalue(), "n_exc": int(exceed.sum()),
                "score_stat": tree.root.stat}
        if splits.empty:
            rows.append({**base, "variable": None, "split": np.nan, "epu_level": np.nan,
                         "quantile": np.nan, "lr_stat": 2.0 * tree.root.gain, "n_leaves": 1,
                         "leaves": f"xi={leaves.xi.iloc[0]:.2f} (n={leaves.n_exc.iloc[0]})"})
            continue
        top = splits.iloc[0]
        is_level = top["variable"] == "log_epu"
        rows.append({
            **base, "variable": top["variable"], "split": top["split"],
            "epu_level": float(np.exp(top["split"])) if is_level else np.nan,
            "quantile": float(np.searchsorted(level_sorted, top["split"]) / level_sorted.size)
            if is_level else np.nan,
            "lr_stat": top["lr_stat"], "n_leaves": tree.n_leaves,
            "leaves": "; ".join(f"[{r.rule}] xi={r.xi:.2f}, beta={100 * r.beta:.2f}% (n={r.n_exc})"
                                for r in leaves.itertuples()),
        })
    return pd.DataFrame(rows)


def _budgets(assets: list[str], cfg: dict) -> np.ndarray | None:
    ac = cfg["allocation"]
    if ac.get("budgets"):
        return np.array([float(ac["budgets"][a]) for a in assets])
    return None


def _weight_vectors(scen: np.ndarray, assets: list[str], classes: dict[str, str], cfg: dict,
                    core_only: bool = False) -> dict[str, np.ndarray]:
    ac = cfg["allocation"]
    q = float(ac["level"])
    n = len(assets)
    budgets = _budgets(assets, cfg)
    n_eff = max(1.0, min(float(n), float(ac.get("min_effective_fraction", 0.8)) * n))
    w: dict[str, np.ndarray] = {}
    w["tail_risk_budget"] = alloc.tail_risk_budget(scen, q, budgets)
    if not core_only:
        w["min_cvar"], _ = alloc.min_cvar(scen, q, ac["lower"], ac["upper"],
                                          max_scenarios=ac.get("lp_max_scenarios"))
        w["min_cvar_div"], _ = alloc.min_cvar(scen, q, min_effective_assets=n_eff,
                                              max_scenarios=ac.get("lp_max_scenarios"))
        w["equal_weight"] = alloc.equal_weight(n)
        try:
            w["60_40"] = alloc.sixty_forty([classes.get(a, "") for a in assets])
        except ValueError:
            pass
    w["erc_vol"] = alloc.erc_vol(np.cov(scen.T), budgets)
    return w


def _weights(scen: np.ndarray, assets: list[str], classes: dict[str, str], cfg: dict) -> pd.DataFrame:
    tab = alloc.weights_table(scen, _weight_vectors(scen, assets, classes, cfg), assets,
                              float(cfg["allocation"]["level"]))
    tab["n_eff"] = [alloc.effective_assets(tab.loc[m, assets].to_numpy(dtype=float)) for m in tab.index]
    return tab


def select_shrinkage(returns: pd.DataFrame, uncertainty: pd.Series, cfg: dict, notes: list[str]
                     ) -> dict[str, ShrinkageChoice]:
    """Shrinkage for the partially pooled and smooth tails, chosen out of sample.

    One walk-forward per asset (plain POT, shrunk regimes, smooth model) scores
    every value on the grid on forecast days it has not seen; the cumulative
    scores are added over assets and the best value is used for all of them.
    Values set in ``cfg["pooling"]`` override the choice.
    """
    bc, pc = cfg["backtest"], cfg.get("pooling", {})
    out: dict[str, ShrinkageChoice] = {}
    totals: dict[str, list[dict]] = {}
    for name in returns.columns:
        try:
            wf = walk_forward_var(returns[name], levels=tuple(bc["levels"]), window=int(bc["window"]),
                                  step=int(bc.get("selection_step", 63)), covariate=uncertainty,
                                  regime_quantiles=tuple(cfg["regimes"]["quantiles"]),
                                  methods=("evt", "regime_shrunk", "regime_smooth"), tests=False)
        except ValueError as exc:
            notes.append(f"축소 강도 선택용 워크포워드({name}) 생략: {exc}")
            continue
        for method, ch in wf.shrinkage.items():
            totals.setdefault(method, []).append({"gpd": ch.scores_gpd, "rate": ch.scores_rate})
    for method, default in (("regime_shrunk", (50.0, 50.0)), ("regime_smooth", (100.0, 30.0))):
        runs = totals.get(method)
        if not runs:
            out[method] = ShrinkageChoice(default[0], default[1], "default")
            notes.append(f"{method}: 표본이 짧아 축소 강도를 표본 외에서 고르지 못해 기본값 사용")
            continue
        best = {}
        summed = {}
        for part in ("gpd", "rate"):
            keys = list(runs[0][part])
            tot = np.array([sum(r[part][k] for r in runs) for k in keys])
            best[part] = keys[int(tot.size - 1 - np.argmax(tot[::-1]))]  # ties -> more pooling
            summed[part] = dict(zip(keys, map(float, tot)))
        out[method] = ShrinkageChoice(float(best["gpd"]), float(best["rate"]), "walk-forward",
                                      summed["gpd"], summed["rate"])
    for method, k_g, k_r in (("regime_shrunk", "lam_gpd", "lam_rate"),
                             ("regime_smooth", "smooth_lam_gpd", "smooth_lam_rate")):
        if pc.get(k_g) is not None or pc.get(k_r) is not None:
            cur = out[method]
            out[method] = ShrinkageChoice(float(pc[k_g]) if pc.get(k_g) is not None else cur.lam_gpd,
                                          float(pc[k_r]) if pc.get(k_r) is not None else cur.lam_rate,
                                          "config", cur.scores_gpd, cur.scores_rate)
    return out


def _dependence_extras(returns: pd.DataFrame, panel: FilteredPanel, regimes: RegimeLabels, cfg: dict,
                       seed: int, notes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, TCopula]]:
    """Loss/gain asymmetry by regime, block-bootstrap intervals for the current regime, t copulas."""
    dc = cfg["dependence"]
    q, block = float(dc["level"]), int(dc.get("block", 10))
    names = list(returns.columns)
    lab = regimes.labels.reindex(returns.index)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    asym_rows, ci_rows = [], []
    for reg in regimes.names:
        sub = -returns[(lab == reg).to_numpy()]
        if len(sub) * (1.0 - q) < 5:
            continue
        both = np.array([tail_asymmetry(sub[a].to_numpy(), sub[b].to_numpy(), q) for a, b in pairs])
        asym_rows.append({"regime": reg, "joint_loss": float(both[:, 0].mean()),
                          "joint_gain": float(both[:, 1].mean())})
        if reg == regimes.current:
            for a, b in pairs:
                est, lo, hi = tail_dependence_ci(sub[a].to_numpy(), sub[b].to_numpy(), q, n_boot=200,
                                                 block=block, seed=seed)
                ci_rows.append({"pair": f"{a} - {b}", "lambda": est, "lo": lo, "hi": hi})
    copulas: dict[str, TCopula] = {}
    lab_p = regimes.labels.reindex(panel.resid.index)
    for i, reg in enumerate(regimes.names):
        z = panel.resid[(lab_p == reg).to_numpy()].to_numpy()
        if len(z) < 250:
            continue
        try:
            fit = fit_t_copula(z, names=names)
            n_boot = int(dc.get("copula_bootstrap", 0))
            copulas[reg] = bootstrap_t_copula(z, fit, n_boot=n_boot, block=block, seed=seed + i) if n_boot else fit
        except (ValueError, np.linalg.LinAlgError) as exc:
            notes.append(f"t-코퓰라({reg}) 생략: {exc}")
    return pd.DataFrame(asym_rows), pd.DataFrame(ci_rows), copulas


def _previous_target(returns: pd.DataFrame, regimes: RegimeLabels, cfg: dict, seed: int) -> tuple[np.ndarray, str]:
    """Tail-risk-budget target as it would have been computed ``lookback_days`` ago."""
    back = int(cfg["allocation"].get("lookback_days", 21))
    sc = cfg["scenarios"]
    past = returns.iloc[:-back]
    panel = filter_panel(past, model=sc["vol_model"])
    lab = regimes.labels.reindex(past.index)
    regime = str(lab.dropna().iloc[-1])
    scen = simulate_scenarios(panel, lab, regime, n_sims=int(sc["n_sims"]), vol_mode="current",
                              tail_frac=float(sc["tail_frac"]), seed=seed)
    w = alloc.tail_risk_budget(scen.returns, float(cfg["allocation"]["level"]), _budgets(list(returns.columns), cfg))
    return w, f"{past.index[-1]:%Y-%m-%d} 기준으로 다시 계산한 목표"


# --------------------------------------------------------------------------- #
def _find_example_portfolio() -> Path | None:
    for base in (Path.cwd(), Path(__file__).resolve().parents[2]):
        p = base / "examples" / "portfolio.example.yaml"
        if p.exists():
            return p
    return None


def resolve_portfolio_path(explicit: str | None, demo: bool) -> Path | None:
    """--portfolio if given; else portfolio.local.yaml (real mode) or the shipped example (demo)."""
    if explicit:
        return Path(explicit)
    if demo:
        return _find_example_portfolio()
    local = Path("portfolio.local.yaml")
    return local if local.exists() else None


def run_analysis(cfg: dict, demo: bool = False, portfolio_path: str | Path | None = None,
                 previous: dict | None = None) -> Analysis:
    """Run every step and collect the results for the report.

    ``previous`` is the JSON written by an earlier run (``--json``), if any;
    its weights are the starting point of the turnover-aware update when its
    date is earlier than this run's and the asset names match.
    """
    notes: list[str] = []
    warnings: list[str] = []
    dc, ec = cfg["data"], cfg["epu"]
    syn = dict(cfg["synthetic"]) if dc["source"] == "synthetic" or ec["source"] == "synthetic" else None
    tick = {a["name"]: a["ticker"] for a in dc["assets"]}
    classes = {a["name"]: a.get("class", "") for a in dc["assets"]}
    prices = load_prices(tick, source=dc["source"], start=dc["start"], end=dc["end"],
                         path=dc["path"], cache_dir=dc["cache_dir"], synthetic_kwargs=syn)
    returns = to_returns(prices)
    late = [a["name"] for a in dc["assets"] if str(a.get("close", "")).lower() == "us"]
    tagged = [a["name"] for a in dc["assets"] if a.get("close")]
    if dc.get("async_method", "lag") == "lag" and late and len(late) < len(tagged) and not demo:
        returns = align_closes(returns, late, "lag")
        notes.append("장 마감 시각 보정: " + ", ".join(late) + " 수익률을 하루 늦춰 한국 장 마감 시점에 맞춤")
    epu = load_epu(source=ec["source"], series=ec["series"], path=ec["path"],
                   cache_dir=dc["cache_dir"], synthetic_kwargs=syn)
    unc = prepare_uncertainty(epu, returns.index, smooth_days=int(ec["smooth_days"]),
                              lag_days=int(ec["lag_days"]))
    rc = cfg["regimes"]
    regimes = quantile_regimes(unc, tuple(rc["quantiles"]), rc.get("names"))
    valid = unc.dropna()
    returns = returns.loc[valid.index]
    asof = returns.index[-1]
    counts = regimes.labels.value_counts().reindex(regimes.names).fillna(0).astype(int)
    epu_used = epu[epu.index <= asof]
    back = min(int(cfg["allocation"].get("lookback_days", 21)), len(valid) - 1)
    lab_valid = regimes.labels.dropna()
    regime_info = {
        "current": regimes.current,
        "run_length": current_run_length(regimes.labels),
        "epu_last": float(epu_used.iloc[-1]),
        "epu_last_date": epu_used.index[-1],
        "smoothed": float(np.exp(valid.iloc[-1])),
        "percentile": float((valid <= valid.iloc[-1]).mean()),
        "cuts": [float(np.exp(c)) for c in regimes.cuts],
        "counts": counts,
        "series": ec["series"] if ec["source"] == "fred"
        else (Path(ec["path"]).name if ec["source"] == "csv" and ec.get("path") else ec["source"]),
        "previous": str(lab_valid.iloc[-1 - back]),
        "previous_date": lab_valid.index[-1 - back],
        "previous_percentile": float((valid <= valid.iloc[-1 - back]).mean()),
        "previous_smoothed": float(np.exp(valid.iloc[-1 - back])),
        "lookback_days": back,
    }

    seed = int(cfg["scenarios"]["seed"])
    shrinkage = select_shrinkage(returns, unc, cfg, notes)
    assets = {name: analyse_asset(name, returns[name], regimes, cfg, seed=seed + i, shrinkage=shrinkage,
                                  uncertainty=unc)
              for i, name in enumerate(returns.columns)}
    for name, at in assets.items():
        for reg, fit in at.tails.by_regime.items():
            if fit.pooled_params:
                notes.append(f"{name}/{reg}: 초과 관측 {fit.n_exc}개로 부족해 국면 단독 추정은 전체 표본의 GPD 모수를 사용")
        if at.choice.all_rejected:
            warnings.append(f"{name}: 임계값 후보가 모두 GPD 적합도 검정에서 기각됐다. 고정 분위수로 대신했다.")
    tree = tree_regimes(returns, unc, assets, cfg)
    dep = tail_dependence_by_regime(-returns, regimes.labels, float(cfg["dependence"]["level"]),
                                    regimes.names)

    sc = cfg["scenarios"]
    ac = cfg["allocation"]
    panel = filter_panel(returns, model=sc["vol_model"])
    names = list(returns.columns)
    asymmetry, dep_ci, copulas = _dependence_extras(returns, panel, regimes, cfg, seed, notes)
    engine = sc.get("engine", "fhs")
    scen_now = simulate_scenarios(panel, regimes.labels, regimes.current, n_sims=int(sc["n_sims"]),
                                  vol_mode="current", tail_frac=float(sc["tail_frac"]), seed=seed,
                                  engine=engine, copula=copulas.get(regimes.current) if engine == "t_copula" else None)
    weights_current = _weights(scen_now.returns, names, classes, cfg)
    q_alloc = float(ac["level"])
    why = alloc.tail_vs_vol(scen_now.returns, names, q_alloc, _budgets(names, cfg), seed=seed)
    weights_by_regime = {}
    for i, reg in enumerate(regimes.names):
        s = simulate_scenarios(panel, regimes.labels, reg, n_sims=int(sc["n_sims"]), vol_mode="regime",
                               tail_frac=float(sc["tail_frac"]), seed=seed + 1 + i, engine=engine,
                               copula=copulas.get(reg) if engine == "t_copula" else None)
        if s.pooled_fallback:
            notes.append(f"{reg}: 국면 일수가 부족해 시나리오를 전체 표본에서 추출")
        weights_by_regime[reg] = _weights(s.returns, names, classes, cfg)

    # the two dependence engines side by side, same margins and volatility
    other = "t_copula" if engine == "fhs" else "fhs"
    eng_rows = []
    try:
        scen_other = simulate_scenarios(panel, regimes.labels, regimes.current, n_sims=int(sc["n_sims"]),
                                        vol_mode="current", tail_frac=float(sc["tail_frac"]), seed=seed,
                                        engine=other, copula=copulas.get(regimes.current) if other == "t_copula" else None)
        sets = {engine: scen_now.returns, other: scen_other.returns}
        for label, w in (("동일가중", alloc.equal_weight(len(names))),
                         ("꼬리위험 예산", weights_current.loc["tail_risk_budget", names].to_numpy(dtype=float))):
            for q in (q_alloc, 0.99):
                eng_rows.append({"portfolio": label, "level": q,
                                 **{e: alloc.portfolio_var_es(sets[e], w, q)[1] for e in ("fhs", "t_copula")}})
    except (ValueError, np.linalg.LinAlgError) as exc:
        notes.append(f"시나리오 엔진 비교 생략: {exc}")
    engines = pd.DataFrame(eng_rows)

    stability = None
    n_stab = int(ac.get("stability_bootstrap", 0))
    if n_stab > 0:
        stability = weight_stability(
            panel, regimes.labels, regimes.current,
            lambda scen: _weight_vectors(scen, names, classes, cfg, core_only=True), names,
            pairs=(("tail_risk_budget", "erc_vol"),), n_boot=n_stab, block=int(ac.get("stability_block", 10)),
            n_sims=int(sc["n_sims"]), tail_frac=float(sc["tail_frac"]), seed=seed + 7)

    if stability is not None and not stability.diffs.empty:
        # a difference counts as real only if the bootstrap band excludes zero on the side of the point estimate
        for x in names:
            key = ("tail_risk_budget - erc_vol", x)
            d, point = stability.diffs.loc[key], float(why.loc[x, "diff"])
            real = (d["lo"] > 0 and point > 0) or (d["hi"] < 0 and point < 0)
            stability.diffs.loc[key, "noise"] = not real

    # turnover-aware update of the tail-risk-budget weights
    target = weights_current.loc["tail_risk_budget", names].to_numpy(dtype=float)
    prev_w, prev_src = None, ""
    if ac.get("previous_weights"):
        pw = ac["previous_weights"]
        if all(a in pw for a in names):
            prev_w = np.array([float(pw[a]) for a in names])
            prev_w = prev_w / prev_w.sum()
            prev_src = "설정 파일의 previous_weights"
    if prev_w is None and previous and all(a in (previous.get("weights") or {}) for a in names):
        try:
            if pd.Timestamp(previous.get("as_of")) < asof:
                prev_w = np.array([float(previous["weights"][a]) for a in names])
                prev_w = prev_w / prev_w.sum()
                prev_src = f"이전 실행 결과({previous.get('as_of')})"
        except (TypeError, ValueError):
            prev_w = None
    if prev_w is None and len(returns) > int(ac.get("lookback_days", 21)) + 300:
        try:
            prev_w, prev_src = _previous_target(returns, regimes, cfg, seed)
        except ValueError as exc:
            notes.append(f"직전 목표 비중 재계산 생략: {exc}")
    update: dict = {"target": pd.Series(target, index=names)}
    if prev_w is not None:
        new_w, info = alloc.turnover_update(prev_w, target, float(ac.get("turnover_band", 0.02)),
                                            ac.get("max_turnover", 0.20))
        update.update({"previous": pd.Series(prev_w, index=names), "proposal": pd.Series(new_w, index=names),
                       "source": prev_src, **info})
        if stability is not None and not stability.bands.empty:
            half = pd.Series({a: 0.5 * (stability.bands.loc[("tail_risk_budget", a), "hi"]
                                        - stability.bands.loc[("tail_risk_budget", a), "lo"]) for a in names})
            update["noise_halfwidth"] = half
            update["within_noise"] = (update["target"] - update["previous"]).abs() <= half
    else:
        update.update({"proposal": pd.Series(target, index=names), "source": "", "traded": False})

    bc = cfg["backtest"]
    backtests: dict[str, pd.DataFrame] = {}
    walkforward: dict[str, WalkForward] = {}
    bt_methods = tuple(bc["methods"]) if bc.get("methods") else None

    def run_bt(label: str, series: pd.Series) -> None:
        try:
            kw = {} if bt_methods is None else {"methods": bt_methods}
            wf = walk_forward_var(series, levels=tuple(bc["levels"]), window=int(bc["window"]),
                                  step=int(bc["step"]), covariate=unc,
                                  regime_quantiles=tuple(rc["quantiles"]), n_sim=int(bc.get("n_sim", 2000)),
                                  seed=seed, **kw)
            backtests[label] = wf.summary
            walkforward[label] = wf
        except ValueError as exc:
            notes.append(f"워크포워드({label}) 생략: {exc}")

    ew = np.log1p(portfolio_returns(returns, pd.Series(1.0 / len(names), index=names)))
    run_bt("동일가중 유니버스", ew)
    run_bt(names[0], returns[names[0]])

    pf_report = None
    pf_source = None
    if portfolio_path is not None:
        pf = load_portfolio(portfolio_path)
        pf_source = str(portfolio_path)
        pf_tick = pf.tickers(demo=demo)
        pf_prices = load_prices(pf_tick, source=dc["source"], start=dc["start"], end=dc["end"],
                                path=dc["path"], cache_dir=dc["cache_dir"], synthetic_kwargs=syn)
        pf_ret = to_returns(pf_prices)
        pf_unc = prepare_uncertainty(epu, pf_ret.index, smooth_days=int(ec["smooth_days"]),
                                     lag_days=int(ec["lag_days"]))
        pf_reg = quantile_regimes(pf_unc, tuple(rc["quantiles"]), regimes.names, cuts=regimes.cuts)
        evt = cfg["evt"]
        w_risky = pf.weights.reindex(pf_ret.columns)
        pf_series = np.log1p(portfolio_returns(pf_ret.loc[pf_unc.dropna().index], w_risky))
        run_bt("내 포트폴리오", pf_series)
        pf_shrink = shrinkage.get("regime_shrunk")
        wf_pf = walkforward.get("내 포트폴리오")
        if wf_pf is not None and "regime_shrunk" in wf_pf.shrinkage and cfg.get("pooling", {}).get("lam_gpd") is None:
            pf_shrink = wf_pf.shrinkage["regime_shrunk"]  # the portfolio's own out-of-sample choice
        pf_report = analyse_portfolio(
            pf, pf_ret, pf_reg, levels=tuple(evt["levels"]), ci_level=evt["ci_level"],
            threshold_method=evt["threshold_method"], threshold_quantile=evt["threshold_quantile"],
            threshold_min_exceedances=int(evt["threshold_min_exceedances"]),
            min_exceedances=evt["min_exceedances"], vol_model=sc["vol_model"],
            cond_vol_model=evt["vol_model"], n_sims=int(sc["n_sims"]), seed=seed + 50,
            threshold_alpha=float(evt.get("threshold_alpha", 0.10)),
            threshold_bootstrap=int(evt.get("threshold_bootstrap", 200)),
            shrinkage=pf_shrink, shift_tests=int(evt.get("shift_tests", 0)))
        notes.extend(f"내 포트폴리오 - {n}" for n in pf_report.notes)

    source = "synthetic" if dc["source"] == "synthetic" else str(dc["source"])
    return Analysis(
        asof=asof, config=cfg, demo=demo, returns=returns, classes=classes, epu=epu, uncertainty=unc,
        regimes=regimes, regime_info=regime_info, assets=assets, tree=tree, dependence=dep,
        weights_current=weights_current, weights_by_regime=weights_by_regime, backtests=backtests,
        portfolio=pf_report, portfolio_source=pf_source, notes=notes, shrinkage=shrinkage,
        asymmetry=asymmetry, dependence_ci=dep_ci, copulas=copulas, engines=engines, why=why,
        stability=stability, update=update, walkforward=walkforward, data_source=source, warnings=warnings,
    )
