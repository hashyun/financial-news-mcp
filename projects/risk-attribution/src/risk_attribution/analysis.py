"""End-to-end pipeline: config -> data -> all risk blocks -> one result object."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from . import TRADING_DAYS, backtest as bt, stress as st
from .config import PortfolioConfig, resolve_weights
from .covariance import ledoit_wolf
from .data import SYNTHETIC_DEFAULT_END, SYNTHETIC_FACTORS, load_prices, to_returns
from .decomposition import es_contributions_historical, vol_contributions
from .exposure import exposure_summary, holding_betas, sector_weights
from .factors import load_factors
from .regression import FactorRegression, factor_regression, holdings_regression_table
from scipy import stats

from .var import METHODS, cornish_fisher_valid, rolling_forecasts, var_es_table

MIN_OBS = 120


@dataclass
class Analysis:
    cfg: PortfolioConfig
    as_of: pd.Timestamp
    sample_start: pd.Timestamp
    n_obs: int
    window: int
    weights: pd.Series
    cash: float
    value: float | None
    exposure: dict[str, float]
    holdings: pd.DataFrame            # weight, beta, beta_contribution, vol/ES contributions
    sectors: pd.DataFrame
    regression: FactorRegression | None
    holdings_regression: pd.DataFrame | None
    shrinkage: float
    model_vol: float                  # annualised, from the shrunk covariance
    es_total: float                   # historical ES at contribution_level (1 day)
    var_table: pd.DataFrame
    backtests: list[dict[str, Any]]
    backtest_window: int | None
    stress_windows: list[dict[str, Any]]
    stress_shocks: list[dict[str, Any]]
    notes: list[str] = field(default_factory=list)


def _synthetic_overrides(cfg: PortfolioConfig) -> dict[str, dict[str, float]]:
    """In synthetic mode make the benchmark and proxy ETFs behave like what they stand for."""
    flat = {f: 0.0 for f in SYNTHETIC_FACTORS}
    over = {cfg.benchmark: {**flat, "MKT": 1.0, "idio_vol": 0.02}}
    if cfg.factors.source == "proxy":
        for name, spec in cfg.factors.proxies.items():
            tilt = {name: 1.0} if spec.get("short") and name in SYNTHETIC_FACTORS else {}
            over.setdefault(spec["long"], {**flat, "MKT": 1.0, "idio_vol": 0.02, **tilt})
            if spec.get("short"):
                over.setdefault(spec["short"], {**flat, "MKT": 1.0, "idio_vol": 0.02})
    return over


def _run_backtests(port: pd.Series, cfg: PortfolioConfig, window: int) -> list[dict[str, Any]]:
    r = cfg.risk
    out = []
    for i, m in enumerate(METHODS):
        fv = rolling_forecasts(port, r.backtest_var_level, window, m, r.ewma_lambda)
        fe = rolling_forecasts(port, r.backtest_es_level, window, m, r.ewma_lambda)
        hits = (fv["loss"] > fv["var"]).to_numpy()
        pof = bt.kupiec_pof(hits, r.backtest_var_level)
        ind = bt.christoffersen_independence(hits)
        cc = bt.christoffersen_cc(hits, r.backtest_var_level)
        z2 = bt.acerbi_szekely_z2(fe["loss"], fe["var"], fe["es"], r.backtest_es_level,
                                  n_sim=r.z2_simulations, seed=i)
        failed = [lab for lab, t in (("POF", pof), ("독립성", ind), ("CC", cc), ("ES Z2", z2)) if t.reject(r.backtest_alpha)]
        out.append({
            "method": m, "n": len(fv), "violations": int(hits.sum()), "expected": pof.detail["expected"],
            "pof_p": pof.pvalue, "ind_p": ind.pvalue, "cc_p": cc.pvalue, "z2": z2.stat, "z2_p": z2.pvalue,
            "traffic_light": bt.basel_traffic_light(int(hits[-250:].sum())) if len(hits) >= 250 else None,
            "failed": failed,
        })
    return out


def run_analysis(cfg: PortfolioConfig) -> Analysis:
    notes: list[str] = []
    d = cfg.data
    synthetic = d.source == "synthetic"
    if synthetic:
        notes.append("합성 데이터 실행: 종목명·시나리오 이름은 표시만 빌린 것이고 모든 수치는 난수로 만든 시계열에서 나왔다")
    end = d.end or (SYNTHETIC_DEFAULT_END if synthetic else date.today().isoformat())
    start = d.start or (pd.Timestamp(end) - pd.DateOffset(days=int(d.years * 365.25))).date().isoformat()
    tickers, bench = cfg.tickers, cfg.benchmark
    if bench in tickers:
        raise ValueError("the benchmark ticker cannot also be a holding")
    universe = list(dict.fromkeys([*tickers, bench, *cfg.proxy_tickers()]))
    prices = load_prices(universe, start, end, d.source, d.csv_path, d.cache_dir, d.seed,
                         _synthetic_overrides(cfg) if synthetic else None)
    rets = to_returns(prices)
    weights, cash, value = resolve_weights(cfg, prices.ffill().iloc[-1])
    weights = weights.reindex(tickers)

    core = rets[[*tickers, bench]].dropna()
    if len(core) < MIN_OBS:
        raise ValueError(f"only {len(core)} common return observations; need at least {MIN_OBS}")
    first_valid = rets[tickers].apply(lambda s: s.first_valid_index())
    late = first_valid[first_valid > rets.index[0] + pd.Timedelta(days=30)]
    if len(late):
        notes.append("상장·데이터 시작이 늦어 공통 표본을 줄인 종목: " + ", ".join(f"{t}({d0:%Y-%m-%d})" for t, d0 in late.items()))

    rf_daily: Any = cfg.risk_free_annual / TRADING_DAYS
    factors = None
    try:
        factors = load_factors(cfg.factors.source, returns=rets, proxies=cfg.factors.proxies, rf_daily=rf_daily,
                               orthogonalize=cfg.factors.orthogonalize, datasets=cfg.factors.datasets,
                               csv_path=cfg.factors.csv_path, cache_dir=d.cache_dir, start=start, end=end, seed=d.seed)
    except Exception as err:  # the rest of the report is still useful without factors
        notes.append(f"팩터 데이터를 불러오지 못해 팩터 회귀·팩터 충격을 건너뜀: {err}")

    W = min(cfg.risk.window, len(core))
    est = core.iloc[-W:]
    A, b = est[tickers], est[bench]
    port = A @ weights
    expo = exposure_summary(port, b, weights)
    hold = holding_betas(A, b, weights)

    cov, shrink = ledoit_wolf(A, cfg.risk.shrinkage_target)
    vc = vol_contributions(weights, cov)
    ec = es_contributions_historical(A, weights, cfg.risk.contribution_level)
    hold["vol_contribution"] = vc["component"]
    hold["vol_pct"] = vc["pct"]
    hold["es_contribution"] = ec["component"]
    hold["es_pct"] = ec["pct"]

    reg = hold_reg = None
    fac_est = None
    if factors is not None:
        if "RF" in factors.columns:
            rf_daily = factors.pop("RF").reindex(est.index).fillna(0.0)
        fac_est = factors.reindex(est.index).dropna()
        if len(fac_est) < MIN_OBS:
            notes.append(f"팩터와 겹치는 표본이 {len(fac_est)}일뿐이라 팩터 회귀를 건너뜀")
            fac_est = None
        else:
            if len(fac_est) < 0.8 * len(est):
                notes.append(f"팩터와 날짜가 겹치는 표본은 {len(fac_est)}일 (추정 창 {len(est)}일 중)")
            reg = factor_regression(port - rf_daily, fac_est)
            hold_reg = holdings_regression_table(A.sub(rf_daily, axis=0), fac_est)

    port_full = core[tickers] @ weights
    bw = W if len(port_full) >= W + 250 else (250 if len(port_full) >= 250 + MIN_OBS else None)
    backtests = _run_backtests(port_full, cfg, bw) if bw else []
    if bw is None:
        notes.append("표본이 짧아 VaR/ES 백테스트를 건너뜀 (롤링 창 250일 + 검증 120일 이상 필요)")

    windows = st.run_windows(cfg.stress.windows, rets[tickers], rets[bench], weights, hold["beta"])
    shocks = st.run_factor_shocks(cfg.stress.factor_shocks, reg.betas, fac_est.cov()) if reg is not None else []
    for sc in shocks:
        if sc["unknown_factors"]:
            notes.append(f"시나리오 '{sc['name']}': 팩터 {sc['unknown_factors']} 는 회귀에 없어 무시")

    sk, ku = float(stats.skew(-port)), float(stats.kurtosis(-port))
    if not cornish_fisher_valid(sk, ku):
        notes.append(f"Cornish-Fisher: 손실 왜도 {sk:.2f}, 초과첨도 {ku:.2f} 가 전개식이 단조인 영역 밖이라 "
                     "CF 수치는 참고용으로도 믿기 어렵다 (Maillard 2012)")
    if cash > 0:
        notes.append(f"현금 비중 {cash:.1%} 는 수익률 0, 위험 0 으로 처리")
    return Analysis(
        cfg=cfg, as_of=core.index[-1], sample_start=core.index[0], n_obs=len(core), window=W,
        weights=weights, cash=cash, value=value, exposure=expo, holdings=hold,
        sectors=sector_weights(weights, {h.ticker: h.sector for h in cfg.risky}, cash, cfg.benchmark_sector_weights),
        regression=reg, holdings_regression=hold_reg, shrinkage=shrink,
        model_vol=float(vc["component"].sum()), es_total=float(ec["component"].sum()),
        var_table=var_es_table(port, cfg.risk.levels, cfg.risk.ewma_lambda),
        backtests=backtests, backtest_window=bw, stress_windows=windows, stress_shocks=shocks, notes=notes,
    )
