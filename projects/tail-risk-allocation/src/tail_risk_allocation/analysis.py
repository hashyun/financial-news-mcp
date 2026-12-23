"""End-to-end pipeline behind the report: data -> regimes -> tails -> weights."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import allocation as alloc
from .backtest import walk_forward_var
from .conditional import fit_conditional_evt
from .data import load_epu, load_prices, to_returns
from .dependence import tail_dependence_by_regime
from .portfolio import PortfolioReport, analyse_portfolio, load_portfolio, portfolio_returns
from .pot import TailFit, es_ci_profile, var_ci_profile, xi_ci_profile
from .regimes import (LRTest, RegimeLabels, RegimeTails, current_run_length, exceedance_rate_test,
                      fit_regime_tails, lr_test_equal_tails, prepare_uncertainty, quantile_regimes)
from .scenarios import filter_panel, simulate_scenarios
from .threshold import ThresholdChoice, select_threshold
from .tree import GPDTree


@dataclass
class AssetTail:
    name: str
    choice: ThresholdChoice
    tails: RegimeTails
    table: pd.DataFrame  # one row per regime plus "all"
    tests: list[LRTest]
    conditional: pd.DataFrame  # index level: VaR, ES one day ahead
    sigma_next: float
    cond_xi: float = float("nan")  # shape of the filtered-residual loss tail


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


def analyse_asset(name: str, returns: pd.Series, regimes: RegimeLabels, cfg: dict, seed: int = 0) -> AssetTail:
    """Regime-dependent POT fit, intervals and tests for one asset."""
    evt = cfg["evt"]
    levels = tuple(evt["levels"])
    labels = regimes.labels.reindex(returns.index)
    keep = labels.notna().to_numpy()
    loss = -returns.to_numpy(dtype=float)[keep]
    lab = labels.to_numpy()[keep]
    choice = select_threshold(loss, method=evt["threshold_method"], quantile=evt["threshold_quantile"],
                              min_exceedances=int(evt["threshold_min_exceedances"]))
    tails = fit_regime_tails(loss, lab, choice.threshold, regimes.names,
                             min_exceedances=evt["min_exceedances"])
    rows = {reg: _fit_row(fit, levels, evt["ci_level"]) for reg, fit in tails.by_regime.items()}
    rows["all"] = _fit_row(tails.pooled, levels, evt["ci_level"])
    exc = tails.excesses()
    tests = [
        lr_test_equal_tails(exc, "joint", n_boot=int(evt["lr_bootstrap"]), seed=seed),
        lr_test_equal_tails(exc, "shape"),
        exceedance_rate_test(tails),
    ]
    cond = fit_conditional_evt(returns.to_numpy(dtype=float), vol_model=evt["vol_model"])
    conditional = pd.DataFrame({q: {"VaR": cond.var(q), "ES": cond.es(q)} for q in levels}).T
    return AssetTail(name, choice, tails, pd.DataFrame(rows).T, tests, conditional,
                     cond.filt.sigma_next, cond.tail.xi)


def tree_regimes(returns: pd.DataFrame, uncertainty: pd.Series, assets: dict[str, AssetTail],
                 cfg: dict) -> pd.DataFrame:
    """Tree splits of each asset's excesses on the uncertainty level and its change."""
    tc = cfg["tree"]
    change = uncertainty - uncertainty.shift(int(tc["change_days"]))
    X = pd.DataFrame({"log_epu": uncertainty, "d_log_epu": change}).reindex(returns.index).dropna()
    level_sorted = np.sort(uncertainty.dropna().to_numpy())
    rows = []
    for name, at in assets.items():
        loss = -returns[name].reindex(X.index).to_numpy(dtype=float)
        exceed = loss > at.choice.threshold
        tree = GPDTree(max_depth=int(tc["max_depth"]), min_exceedances=int(tc["min_exceedances"]),
                       criterion=tc["criterion"])
        tree.fit(loss[exceed] - at.choice.threshold, X[exceed])
        leaves = tree.summary()
        splits = tree.splits()
        if splits.empty:
            rows.append({"asset": name, "variable": None, "split": np.nan, "epu_level": np.nan,
                         "quantile": np.nan, "lr_stat": 2.0 * tree.root.gain, "n_leaves": 1,
                         "leaves": f"xi={leaves.xi.iloc[0]:.2f} (n={leaves.n_exc.iloc[0]})"})
            continue
        top = splits.iloc[0]
        is_level = top["variable"] == "log_epu"
        rows.append({
            "asset": name, "variable": top["variable"], "split": top["split"],
            "epu_level": float(np.exp(top["split"])) if is_level else np.nan,
            "quantile": float(np.searchsorted(level_sorted, top["split"]) / level_sorted.size)
            if is_level else np.nan,
            "lr_stat": top["lr_stat"], "n_leaves": tree.n_leaves,
            "leaves": "; ".join(f"[{r.rule}] xi={r.xi:.2f}, beta={100 * r.beta:.2f}% (n={r.n_exc})"
                                for r in leaves.itertuples()),
        })
    return pd.DataFrame(rows)


def _weights(scen: np.ndarray, assets: list[str], classes: dict[str, str], cfg: dict) -> pd.DataFrame:
    ac = cfg["allocation"]
    q = float(ac["level"])
    n = len(assets)
    budgets = None
    if ac.get("budgets"):
        budgets = np.array([float(ac["budgets"][a]) for a in assets])
    w: dict[str, np.ndarray] = {}
    w["tail_risk_budget"] = alloc.tail_risk_budget(scen, q, budgets)
    w["min_cvar"], _ = alloc.min_cvar(scen, q, ac["lower"], ac["upper"],
                                      max_scenarios=ac["lp_max_scenarios"])
    w["equal_weight"] = alloc.equal_weight(n)
    try:
        w["60_40"] = alloc.sixty_forty([classes.get(a, "") for a in assets])
    except ValueError:
        pass
    w["erc_vol"] = alloc.erc_vol(np.cov(scen.T))
    return alloc.weights_table(scen, w, assets, q)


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


def run_analysis(cfg: dict, demo: bool = False, portfolio_path: str | Path | None = None) -> Analysis:
    """Run every step and collect the results for the report."""
    notes: list[str] = []
    dc, ec = cfg["data"], cfg["epu"]
    syn = dict(cfg["synthetic"]) if dc["source"] == "synthetic" or ec["source"] == "synthetic" else None
    tick = {a["name"]: a["ticker"] for a in dc["assets"]}
    classes = {a["name"]: a.get("class", "") for a in dc["assets"]}
    prices = load_prices(tick, source=dc["source"], start=dc["start"], end=dc["end"],
                         path=dc["path"], cache_dir=dc["cache_dir"], synthetic_kwargs=syn)
    returns = to_returns(prices)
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
    }

    seed = int(cfg["scenarios"]["seed"])
    assets = {name: analyse_asset(name, returns[name], regimes, cfg, seed=seed + i)
              for i, name in enumerate(returns.columns)}
    for name, at in assets.items():
        for reg, fit in at.tails.by_regime.items():
            if fit.pooled_params:
                notes.append(f"{name}/{reg}: 초과 관측 {fit.n_exc}개로 부족해 전체 표본의 GPD 모수를 사용")
    tree = tree_regimes(returns, unc, assets, cfg)
    dep = tail_dependence_by_regime(-returns, regimes.labels, float(cfg["dependence"]["level"]),
                                    regimes.names)

    sc = cfg["scenarios"]
    panel = filter_panel(returns, model=sc["vol_model"])
    names = list(returns.columns)
    scen_now = simulate_scenarios(panel, regimes.labels, regimes.current, n_sims=int(sc["n_sims"]),
                                  vol_mode="current", tail_frac=float(sc["tail_frac"]), seed=seed)
    weights_current = _weights(scen_now.returns, names, classes, cfg)
    weights_by_regime = {}
    for i, reg in enumerate(regimes.names):
        s = simulate_scenarios(panel, regimes.labels, reg, n_sims=int(sc["n_sims"]), vol_mode="regime",
                               tail_frac=float(sc["tail_frac"]), seed=seed + 1 + i)
        if s.pooled_fallback:
            notes.append(f"{reg}: 국면 일수가 부족해 시나리오를 전체 표본에서 추출")
        weights_by_regime[reg] = _weights(s.returns, names, classes, cfg)

    bc = cfg["backtest"]
    backtests: dict[str, pd.DataFrame] = {}

    def run_bt(label: str, series: pd.Series) -> None:
        try:
            wf = walk_forward_var(series, levels=tuple(bc["levels"]), window=int(bc["window"]),
                                  step=int(bc["step"]), covariate=unc,
                                  regime_quantiles=tuple(rc["quantiles"]))
            backtests[label] = wf.summary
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
        pf_report = analyse_portfolio(
            pf, pf_ret, pf_reg, levels=tuple(evt["levels"]), ci_level=evt["ci_level"],
            threshold_method=evt["threshold_method"], threshold_quantile=evt["threshold_quantile"],
            threshold_min_exceedances=int(evt["threshold_min_exceedances"]),
            min_exceedances=evt["min_exceedances"], vol_model=sc["vol_model"],
            cond_vol_model=evt["vol_model"],
            n_sims=int(sc["n_sims"]), seed=seed + 50)
        notes.extend(f"내 포트폴리오 - {n}" for n in pf_report.notes)
        w_risky = pf.weights.reindex(pf_ret.columns)
        run_bt("내 포트폴리오", np.log1p(portfolio_returns(pf_ret.loc[pf_unc.dropna().index], w_risky)))

    return Analysis(
        asof=asof, config=cfg, demo=demo, returns=returns, classes=classes, epu=epu, uncertainty=unc,
        regimes=regimes, regime_info=regime_info, assets=assets, tree=tree, dependence=dep,
        weights_current=weights_current, weights_by_regime=weights_by_regime, backtests=backtests,
        portfolio=pf_report, portfolio_source=pf_source, notes=notes,
    )
