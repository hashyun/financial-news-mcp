"""End-to-end pipeline: config -> market data -> all risk blocks -> one result object.

``load_market`` reads everything once; ``analyze`` computes every block for a given set of weights.
The report calls it with the current weights, the what-if command calls it twice (before / after)
on the same market data, so a what-if is by construction the same calculation as a fresh report.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from . import TRADING_DAYS, backtest as bt, stress as st
from .config import CASH, PortfolioConfig, resolve_weights
from .covariance import ledoit_wolf
from .data import SYNTHETIC_DEFAULT_END, SYNTHETIC_FACTORS, load_prices, long_gaps, to_returns
from .decomposition import es_contributions_historical, vol_contributions
from .drawdown import bootstrap_max_drawdown, cdar, cdar_contributions, max_drawdown_info
from .dynamic import compare_cov_models, rolling_beta, rolling_contributions
from .exposure import beta as beta_of, exposure_summary, holding_betas, sector_weights
from .factors import load_factors
from .fx import fx_decomposition, to_base_returns
from .hedge import daily_reset_drift, min_variance_hedge, oos_hedge_effectiveness, partial_hedge_table
from .regression import FactorRegression, factor_regression, holdings_regression_table
from .var import METHODS, cornish_fisher_domain_note, historical_var_es, rolling_forecasts, var_es_table
from .whatif import Trade, apply_trades, cap_trim, trim_ranking

MIN_OBS = 120
FAKE_PREFIX = "가상"       # names that already say they are made up are shown as they are in synthetic mode


@dataclass
class Market:
    cfg: PortfolioConfig
    synthetic: bool
    tickers: list[str]                 # risky holdings, plus tickers added by a what-if
    currency_of: dict[str, str]
    prices: pd.DataFrame               # raw prices in each instrument's own currency
    rets: pd.DataFrame                 # daily returns; holdings converted to the base currency
    local_rets: pd.DataFrame           # holdings in their own currency
    fx_rets: pd.DataFrame              # one column per foreign currency
    last_base_price: pd.Series         # last price of each holding in the base currency
    factors: pd.DataFrame | None
    start: str
    end: str
    labels: dict[str, str]
    bench_label: str
    hedge_ticker: str
    hedge_label: str
    hedge_kind: str
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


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
    holdings: pd.DataFrame            # weight, beta, beta_contribution, vol/ES contributions, trim effects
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
    warnings: list[str] = field(default_factory=list)     # the subset of notes that goes into --json
    labels: dict[str, str] = field(default_factory=dict)
    bench_label: str = ""
    synthetic: bool = False
    trim: pd.DataFrame | None = None
    cap: dict[str, Any] | None = None
    fx: dict[str, Any] | None = None
    hedge: dict[str, Any] | None = None
    dynamic: dict[str, Any] | None = None
    drawdown: dict[str, Any] | None = None

    def label(self, ticker: str) -> str:
        return self.labels.get(ticker, ticker)


@dataclass
class WhatIf:
    before: Analysis
    after: Analysis
    trades: list[dict[str, Any]]       # ticker, before, after, change (weights)
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- market data
def _letters(i: int) -> str:
    return "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[i % 26] + (str(i // 26 + 1) if i >= 26 else "")


def _labels(cfg: PortfolioConfig, tickers: list[str], synthetic: bool, hedge_ticker: str) -> dict[str, str]:
    """Display name per holding. With synthetic data real names would suggest real results, so every
    name that is not already marked as made up is replaced by '가상종목 A', 'B', ... in file order."""
    names = {h.ticker: h.name for h in cfg.risky}
    out = {}
    for i, t in enumerate(tickers):
        name = names.get(t) or (cfg.hedge.name if t == hedge_ticker else "")
        if not synthetic:
            out[t] = f"{name} ({t})" if name else t
        elif name.startswith(FAKE_PREFIX):
            out[t] = f"{name} ({t})"
        else:
            out[t] = f"가상종목 {_letters(i)}"
    return out


def _synthetic_overrides(cfg: PortfolioConfig, fx_tickers: list[str]) -> dict[str, dict[str, float]]:
    """In synthetic mode make the benchmark, proxy ETFs and FX series behave like what they stand for."""
    flat = {f: 0.0 for f in SYNTHETIC_FACTORS}
    over = {cfg.benchmark: {**flat, "MKT": 1.0, "idio_vol": 0.02}}
    if cfg.factors.source == "proxy":
        for name, spec in cfg.factors.proxies.items():
            tilt = {name: 1.0} if spec.get("short") and name in SYNTHETIC_FACTORS else {}
            over.setdefault(spec["long"], {**flat, "MKT": 1.0, "idio_vol": 0.02, **tilt})
            if spec.get("short"):
                over.setdefault(spec["short"], {**flat, "MKT": 1.0, "idio_vol": 0.02})
    for tk in fx_tickers:
        # the base currency tends to weaken when the market falls: foreign-currency price up
        over.setdefault(tk, {**flat, "MKT": -0.25, "idio_vol": 0.07, "price0": 1350.0})
    for tk, load in cfg.data.synthetic_loadings.items():
        over[tk] = {**over.get(tk, {}), **{k: float(v) for k, v in load.items()}}
    return over


def load_market(cfg: PortfolioConfig, extra: dict[str, str | None] | None = None) -> Market:
    """Load prices, FX and factors once. ``extra`` maps tickers that are not holdings yet (what-if buys)
    to their currency (None = infer / base currency)."""
    notes: list[str] = []
    warnings: list[str] = []

    def warn(msg: str) -> None:
        notes.append(msg)
        warnings.append(msg)

    d = cfg.data
    synthetic = d.source == "synthetic"
    if synthetic:
        warn("합성 데이터 실행: 모든 수치는 난수로 만든 시계열에서 나왔다. 실제 종목·시장과 무관하다")
    end = d.end or (SYNTHETIC_DEFAULT_END if synthetic else date.today().isoformat())
    start = d.start or (pd.Timestamp(end) - pd.DateOffset(days=int(d.years * 365.25))).date().isoformat()
    bench = cfg.benchmark
    extra = {t: c for t, c in (extra or {}).items() if t not in cfg.tickers and t != CASH}
    tickers = [*cfg.tickers, *extra]
    if bench in tickers:
        raise ValueError("the benchmark ticker cannot also be a holding")

    currency_of, inferred = {}, []
    for t in tickers:
        cur, guessed = cfg.currency_of(t, extra.get(t))
        currency_of[t] = cur
        if guessed:
            inferred.append(f"{t}→{cur}")
    foreign = sorted({c for c in currency_of.values() if c != cfg.currency})
    fx_ticker = {c: cfg.fx_ticker(c) for c in foreign}
    if inferred:
        warn("통화를 티커 모양으로 추정한 종목: " + ", ".join(inferred) + ". 틀리면 holdings 에 currency 를 직접 적는다")
    for c in foreign:
        if not (cfg.fx.get(c) or {}).get("ticker"):
            warn(f"{c} 환율 티커를 기본값 {fx_ticker[c]} 로 썼다 (미확인 — 직접 확인 필요). fx.{c}.ticker 로 바꿀 수 있다")

    hedge_ticker = cfg.hedge.instrument or bench
    hedge_kind = cfg.hedge.kind if cfg.hedge.instrument else "index"
    overrides = _synthetic_overrides(cfg, list(fx_ticker.values())) if synthetic else None

    def fetch(names: list[str]) -> pd.DataFrame:
        return load_prices(names, start, end, d.source, d.csv_path, d.cache_dir, d.seed, overrides)

    # holdings, benchmark and FX are required; factor proxies and the hedge instrument are optional
    synth_hedge = synthetic and hedge_ticker != bench      # also when a what-if makes it a holding
    try:
        prices = fetch([t for t in dict.fromkeys([*tickers, bench, *fx_ticker.values()])
                        if not (synth_hedge and t == hedge_ticker)])
    except ValueError as err:
        hint = " (환율 티커는 fx.<통화>.ticker 로 바꿀 수 있다)" if any(t in str(err) for t in fx_ticker.values()) else ""
        raise ValueError(f"{err}{hint}") from err
    proxies = [t for t in cfg.proxy_tickers() if t not in prices.columns]
    if proxies:
        try:
            prices = prices.join(fetch(proxies).reindex(prices.index))
        except Exception as err:
            warn(f"대용 팩터 ETF 시세를 받지 못했다 ({err}). 코드가 맞는지 확인이 필요하다")
    if synth_hedge:
        # a daily-reset product on the benchmark: L x benchmark return, fee, a little tracking noise
        rb = prices[bench].pct_change().fillna(0.0).to_numpy()
        noise = np.random.default_rng([d.seed, 99]).normal(0.0, 0.005 / np.sqrt(TRADING_DAYS), len(rb))
        prices[hedge_ticker] = 10_000.0 * np.cumprod(
            1.0 + cfg.hedge.leverage * rb - cfg.hedge.annual_fee / TRADING_DAYS + noise)
    elif hedge_ticker not in prices.columns:
        try:
            prices = prices.join(fetch([hedge_ticker]).reindex(prices.index))
        except Exception as err:
            warn(f"헤지 수단 {hedge_ticker} 시세를 받지 못해 벤치마크를 지수 대용으로 썼다 ({err})")
            hedge_ticker, hedge_kind = bench, "index"

    # 벤치마크(기준 시장) 휴장일의 행은 뺀다. 남겨 두면 그날 국내 종목이 직전 가격으로 채워져 0% 수익률이
    # 끼어들고 변동성이 낮게 잡힌다. 그날의 해외 종목·환율 움직임은 다음 거래일 수익률에 합쳐진다.
    open_days = prices[bench].notna()
    if not open_days.all():
        dropped = int((~open_days).sum())
        prices = prices.loc[open_days]
        notes.append(f"벤치마크 휴장일 {dropped}일은 표본에서 뺐다 (해외 자산의 그날 수익률은 다음 거래일에 합산)")
    gaps = long_gaps(prices)
    if gaps:
        warn("시세가 6거래일 이상 비어 있던 구간이 있다 (거래정지 등). 공백은 직전 가격으로 채우고 재개일 수익률은 "
             "공백 전 가격 대비로 계산했다: " + ", ".join(f"{t}({n}일)" for t, n in gaps.items()))
    raw = to_returns(prices)
    fx_rets = pd.DataFrame({c: raw[tk] for c, tk in fx_ticker.items()}, index=raw.index)
    local = raw[tickers]
    rets = raw.copy()
    rets[tickers] = to_base_returns(local, fx_rets, currency_of, cfg.currency)
    last = prices.ffill().iloc[-1]
    last_base = pd.Series({t: float(last[t]) * (float(last[fx_ticker[currency_of[t]]]) if currency_of[t] != cfg.currency else 1.0)
                           for t in tickers})

    rf_daily = cfg.risk_free_annual / TRADING_DAYS
    factors = None
    factor_proxies = cfg.factors.proxies
    if cfg.factors.source == "proxy" and not factor_proxies:
        factor_proxies = {"MKT": {"long": bench}}
        notes.append("factors.proxies 가 없어 벤치마크 초과수익률 하나를 시장 팩터(MKT)로 썼다")
    try:
        factors = load_factors(cfg.factors.source, returns=rets, proxies=factor_proxies, rf_daily=rf_daily,
                               orthogonalize=cfg.factors.orthogonalize, datasets=cfg.factors.datasets,
                               csv_path=cfg.factors.csv_path, cache_dir=d.cache_dir, start=start, end=end, seed=d.seed)
    except Exception as err:  # the rest of the report is still useful without factors
        warn(f"팩터 데이터를 불러오지 못해 팩터 회귀·팩터 충격을 건너뜀: {err}")

    labels = _labels(cfg, tickers, synthetic, hedge_ticker)
    if synthetic and any(not (h.name or "").startswith(FAKE_PREFIX) for h in cfg.risky):
        notes.append("합성 데이터라 종목명·티커를 '가상종목 A, B, …' 로 바꿔 표시했다 (입력 파일의 보유 순서)")
    fake = lambda name, fallback: name if not synthetic or name.startswith(FAKE_PREFIX) else fallback  # noqa: E731
    bench_label = fake(f"{cfg.benchmark_name} ({bench})" if cfg.benchmark_name else bench, "가상 벤치마크")
    if hedge_ticker == bench:
        hedge_label = f"{bench_label} (지수 대용)"
    else:
        hedge_label = fake(f"{cfg.hedge.name} ({hedge_ticker})" if cfg.hedge.name else hedge_ticker, "가상 헤지 수단")
    return Market(cfg=cfg, synthetic=synthetic, tickers=tickers, currency_of=currency_of, prices=prices, rets=rets,
                  local_rets=local, fx_rets=fx_rets, last_base_price=last_base, factors=factors, start=start, end=end,
                  labels=labels, bench_label=bench_label, hedge_ticker=hedge_ticker, hedge_label=hedge_label,
                  hedge_kind=hedge_kind, notes=notes, warnings=warnings)


def initial_weights(market: Market) -> tuple[pd.Series, float, float | None]:
    """Current weights from the config, on the market's ticker list (what-if additions get zero)."""
    import warnings as _warnings
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        weights, cash, value = resolve_weights(market.cfg, market.last_base_price)
    for w in caught:
        msg = str(w.message)
        if msg not in market.warnings:
            market.notes.append(msg)
            market.warnings.append(msg)
    return weights.reindex(market.tickers).fillna(0.0), cash, value


# --------------------------------------------------------------------------- blocks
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


def _hedge_block(m: Market, port: pd.Series, port_full: pd.Series, bench: pd.Series, bench_full: pd.Series,
                 cash: float, notes: list[str], warnings: list[str]) -> dict[str, Any] | None:
    cfg, hc = m.cfg, m.cfg.hedge
    W = min(hc.window or len(port), len(port))
    p = port.iloc[-W:]
    inst = m.rets[m.hedge_ticker].reindex(p.index)
    if inst.notna().sum() < MIN_OBS:
        notes.append(f"헤지 수단 {m.hedge_label} 의 데이터가 추정 창에서 {int(inst.notna().sum())}일뿐이라 헤지 블록을 건너뜀")
        return None
    mv = min_variance_hedge(p, inst)
    pos = mv["position"]
    level = cfg.risk.contribution_level
    both = pd.concat([p, inst], axis=1).dropna()
    hedged = both.iloc[:, 0] + pos * both.iloc[:, 1]
    b_al = bench.reindex(both.index)
    out: dict[str, Any] = {
        **mv, "ticker": m.hedge_ticker, "label": m.hedge_label, "kind": m.hedge_kind, "leverage": hc.leverage,
        "window": int(len(both)),
        "partial": partial_hedge_table(p, inst, pos),
        "oos": oos_hedge_effectiveness(port_full, m.rets[m.hedge_ticker].reindex(port_full.index),
                                       hc.oos_estimation_window, hc.oos_rebalance_days),
        "beta_before": beta_of(both.iloc[:, 0], b_al), "beta_after": beta_of(hedged, b_al),
        "es_before": historical_var_es(both.iloc[:, 0], level)[1], "es_after": historical_var_es(hedged, level)[1],
        "level": level, "cash": cash,
    }
    if m.hedge_ticker != cfg.benchmark:
        out["tracking_beta"] = beta_of(both.iloc[:, 1], b_al)       # the instrument's own beta to the benchmark
    if pos > 0:
        frac = min(1.0, cash / pos) if pos > 0 else 0.0
        part = both.iloc[:, 0] + frac * pos * both.iloc[:, 1]
        out["cash_limited"] = {"fraction": frac, "position": frac * pos,
                               "variance_reduction": float(1.0 - part.var(ddof=1) / both.iloc[:, 0].var(ddof=1)),
                               "vol": float(part.std(ddof=1) * np.sqrt(TRADING_DAYS))}
    lev = hc.leverage if m.hedge_kind == "inverse_etf" else -1.0
    out["drift_leverage"] = lev
    out["drift"] = daily_reset_drift(bench_full.to_numpy(float), lev, hc.drift_horizons, hc.drift_simulations,
                                     hc.drift_block, hc.annual_fee, seed=cfg.data.seed)
    out["index_vol"] = float(bench_full.std(ddof=1) * np.sqrt(TRADING_DAYS))
    out["drift_simulations"] = hc.drift_simulations
    if m.hedge_kind == "inverse_etf":
        if "tracking_beta" in out and abs(out["tracking_beta"] - hc.leverage) > 0.15 * abs(hc.leverage):
            warnings.append(f"헤지 수단의 벤치마크 베타가 {out['tracking_beta']:.2f} 로 설정한 배수 {hc.leverage:g} 와 다르다. "
                            "기초지수가 벤치마크와 다르거나 배수 설정이 틀렸을 수 있다")
            notes.append(warnings[-1])
        longest = out["drift"].iloc[-1]
        msg = (f"인버스 ETF 는 하루 단위로 배수를 맞춘다. {int(longest['horizon'])}일 들고 있으면 '지수 변동 × {lev:g}' 와의 차이가 "
               f"5%~95% 구간에서 {longest['q05'] * 100:+.1f}%p ~ {longest['q95'] * 100:+.1f}%p 벌어진다 (모의실험). "
               "헤지 비율은 기간이 길수록 처음 계산과 달라진다")
        warnings.append(msg)
        notes.append(msg)
    return out


def _dynamic_block(m: Market, core: pd.DataFrame, A: pd.DataFrame, port: pd.Series, port_full: pd.Series,
                   weights: pd.Series, cov: pd.DataFrame, notes: list[str], warnings: list[str]) -> dict[str, Any]:
    cfg, r = m.cfg, m.cfg.risk
    bench_full = core[cfg.benchmark]
    held = weights[weights > 0]
    out: dict[str, Any] = {}
    rb = rolling_beta(port_full, bench_full, r.rolling_beta_window).dropna()
    if len(rb):
        last_year = rb.iloc[-TRADING_DAYS:]
        out["beta"] = {"window": r.rolling_beta_window, "now": float(rb.iloc[-1]),
                       "past": {lb: float(rb.iloc[-1 - lb]) for lb in r.dynamic_lookbacks if len(rb) > lb},
                       "min_1y": float(last_year.min()), "max_1y": float(last_year.max())}
    rc = rolling_contributions(core[list(held.index)], bench_full, held, min(r.rolling_contribution_window, len(core)),
                               r.dynamic_lookbacks, r.shrinkage_target)
    out["rolling"] = rc
    sh = rc["shares"]
    past = [c for c in sh.columns if c != 0]
    if 0 in sh.columns and past:
        ref = past[0]
        diff = (sh[0] - sh[ref]).sort_values(ascending=False)
        out["change"] = {"lookback": ref, "diff": diff, "riser": diff.index[0], "riser_change": float(diff.iloc[0]),
                         "faller": diff.index[-1], "faller_change": float(diff.iloc[-1]),
                         "vol_change": rc["vols"][0] - rc["vols"][ref], "beta_change": rc["betas"][0] - rc["betas"][ref]}
    else:
        notes.append("표본이 짧아 과거 시점의 위험 기여와 비교하지 못했다")
    cmp = compare_cov_models(A[list(held.index)], held, cov, r.ewma_lambda, r.ewma_corr_lambda,
                             r.model_disagreement_vol, r.model_disagreement_share)
    for t, lab in m.labels.items():
        cmp["reasons"] = [s.replace("{" + t + "}", lab) for s in cmp["reasons"]]
    out["models"] = cmp
    if cmp["material"]:
        msg = "공분산 추정 방식에 따라 결과가 크게 다르다: " + "; ".join(cmp["reasons"])
        notes.append(msg)
        warnings.append(msg)
    # non-overlapping 5-day returns: asynchronous closes (Korea vs US) and autocorrelation show up here
    n5 = len(port) // 5
    if n5 >= 40:
        blocks = (1.0 + port.to_numpy(float)[-n5 * 5:]).reshape(n5, 5).prod(axis=1) - 1.0
        weekly = float(blocks.std(ddof=1) * np.sqrt(TRADING_DAYS / 5))
        daily = float(port.std(ddof=1) * np.sqrt(TRADING_DAYS))
        out["weekly_vol"], out["weekly_ratio"] = weekly, weekly / daily
        if weekly / daily > 1.2:
            msg = (f"주간 수익률로 잰 연 변동성 {weekly:.1%} 가 일간 기준 {daily:.1%} 보다 {weekly / daily - 1:.0%} 높다. "
                   "마감 시간이 다른 시장이 섞였거나 수익률이 이어지는 성질이 있으면 일간 기준 위험은 낮게 잡힌다")
            notes.append(msg)
            warnings.append(msg)
    return out


def _drawdown_block(m: Market, core: pd.DataFrame, port_full: pd.Series, weights: pd.Series) -> dict[str, Any]:
    cfg, r = m.cfg, m.cfg.risk
    held = weights[weights > 0]
    info = max_drawdown_info(port_full)
    bench_info = max_drawdown_info(core[cfg.benchmark])
    contrib = cdar_contributions(core[list(held.index)], held, r.cdar_level)
    return {
        **info, "benchmark_max_drawdown": bench_info["max_drawdown"],
        # headline CDaR on compounded wealth (comparable with the maximum drawdown); the Euler split by
        # holding needs the uncompounded definition, whose total is kept next to it
        "cdar_level": r.cdar_level, "cdar": cdar(port_full, r.cdar_level, compounded=True),
        "cdar_benchmark": cdar(core[cfg.benchmark], r.cdar_level, compounded=True),
        "average_drawdown": cdar(port_full, 0.0, compounded=True),
        "cdar_uncompounded": float(contrib["component"].sum()), "contributions": contrib,
        "bootstrap": bootstrap_max_drawdown(port_full, r.drawdown_horizon_days, r.drawdown_simulations,
                                            r.drawdown_block, seed=cfg.data.seed),
        "n_obs": int(len(port_full)),
    }


# --------------------------------------------------------------------------- main
def analyze(m: Market, weights: pd.Series, cash: float, value: float | None, *, backtests: bool = True) -> Analysis:
    """Every risk block for one set of weights (fractions of total value, cash separate)."""
    cfg = m.cfg
    notes, warnings = list(m.notes), list(m.warnings)

    def warn(msg: str) -> None:
        notes.append(msg)
        warnings.append(msg)

    tickers, bench = m.tickers, cfg.benchmark
    weights = weights.reindex(tickers).fillna(0.0).astype(float)
    if not weights.sum() > 1e-9:
        raise ValueError("위험자산 비중이 0 이다. 계산할 포트폴리오가 없다")
    rets = m.rets
    core = rets[[*tickers, bench]].dropna()
    if len(core) < MIN_OBS:
        raise ValueError(f"only {len(core)} common return observations; need at least {MIN_OBS}")
    first_valid = rets[tickers].apply(lambda s: s.first_valid_index())
    late = first_valid[first_valid > rets.index[0] + pd.Timedelta(days=30)]
    if len(late):
        warn("상장·데이터 시작이 늦어 공통 표본을 줄인 종목: " + ", ".join(f"{m.labels[t]}({d0:%Y-%m-%d})" for t, d0 in late.items()))

    last_valid = rets[tickers].apply(lambda s: s.last_valid_index())
    stale = last_valid[last_valid < rets.index[-1]]
    if len(stale):
        warn("마지막 시세가 표본 끝보다 이른 종목이 있어 기준일이 앞당겨졌다 (거래정지·상장폐지·시세 누락 확인): "
             + ", ".join(f"{m.labels[t]}({d1:%Y-%m-%d})" for t, d1 in stale.items()))

    W = min(cfg.risk.window, len(core))
    est = core.iloc[-W:]
    A, b = est[tickers], est[bench]
    port = A @ weights
    expo = exposure_summary(port, b, weights[weights > 0])
    hold = holding_betas(A, b, weights)

    cov, shrink = ledoit_wolf(A, cfg.risk.shrinkage_target)
    vc = vol_contributions(weights, cov)
    ec = es_contributions_historical(A, weights, cfg.risk.contribution_level)
    hold["vol_contribution"] = vc["component"]
    hold["vol_pct"] = vc["pct"]
    hold["es_contribution"] = ec["component"]
    hold["es_pct"] = ec["pct"]

    trim = trim_ranking(A, weights, cov, cfg.risk.contribution_level, cfg.risk.trim_step)
    hold["trim_d_vol"], hold["trim_d_es"] = trim["d_vol"], trim["d_es"]
    cap = cap_trim(weights, cov, cfg.risk.contribution_cap)
    cap["es_before"] = float(ec["component"].sum())
    cap["es_after"] = historical_var_es(A @ cap["weights"], cfg.risk.contribution_level)[1]

    rf_daily: Any = cfg.risk_free_annual / TRADING_DAYS
    reg = hold_reg = None
    fac_est = None
    if m.factors is not None:
        factors = m.factors.copy()
        if "RF" in factors.columns:
            rf_daily = factors.pop("RF").reindex(est.index).fillna(0.0)
        fac_est = factors.reindex(est.index).dropna()
        if len(fac_est) < MIN_OBS:
            warn(f"팩터와 겹치는 표본이 {len(fac_est)}일뿐이라 팩터 회귀를 건너뜀")
            fac_est = None
        else:
            if len(fac_est) < 0.8 * len(est):
                notes.append(f"팩터와 날짜가 겹치는 표본은 {len(fac_est)}일 (추정 창 {len(est)}일 중)")
            reg = factor_regression(port - rf_daily, fac_est)
            hold_reg = holdings_regression_table(A.sub(rf_daily, axis=0), fac_est)

    port_full = core[tickers] @ weights
    bw = None
    bts: list[dict[str, Any]] = []
    if backtests:
        bw = W if len(port_full) >= W + 250 else (250 if len(port_full) >= 250 + MIN_OBS else None)
        bts = _run_backtests(port_full, cfg, bw) if bw else []
        if bw is None:
            notes.append("표본이 짧아 VaR/ES 백테스트를 건너뜀 (롤링 창 250일 + 검증 120일 이상 필요)")

    suffix = " (합성)" if m.synthetic else ""
    windows = st.run_windows(cfg.stress.windows, rets[tickers], rets[bench], weights, hold["beta"])
    for w_ in windows:
        if suffix and not str(w_.get("name", "")).startswith((FAKE_PREFIX, "표본", "합성")):
            w_["name"] = f"{w_.get('name', '')}{suffix}"
    shocks = st.run_factor_shocks(cfg.stress.factor_shocks, reg.betas, fac_est.cov()) if reg is not None else []
    for sc in shocks:
        if sc["unknown_factors"]:
            notes.append(f"시나리오 '{sc['name']}': 팩터 {sc['unknown_factors']} 는 회귀에 없어 무시")

    cf_note = cornish_fisher_domain_note(port)
    if cf_note:
        warn(cf_note)
    if cash > 0:
        notes.append(f"현금 비중 {cash:.1%} 는 수익률 0, 위험 0 으로 처리")

    fx = None
    foreign = [t for t in tickers if m.currency_of[t] != cfg.currency and weights[t] > 0]
    if foreign:
        fx = fx_decomposition(m.local_rets.reindex(est.index), m.fx_rets.reindex(est.index), weights,
                              m.currency_of, cfg.currency, cfg.risk.contribution_level)
        notes.append("해외 상장 종목은 현지 종가와 환율을 같은 날짜로 묶었다. 한국 장과 마감 시간이 달라 "
                     "일간 상관은 실제보다 낮게 나오는 경향이 있다")
    hedge = _hedge_block(m, port, port_full, b, core[bench], cash, notes, warnings)
    dynamic = _dynamic_block(m, core, A, port, port_full, weights, cov, notes, warnings)
    drawdown = _drawdown_block(m, core, port_full, weights)

    return Analysis(
        cfg=cfg, as_of=core.index[-1], sample_start=core.index[0], n_obs=len(core), window=W,
        weights=weights, cash=cash, value=value, exposure=expo, holdings=hold,
        sectors=sector_weights(weights[weights > 0], {h.ticker: h.sector for h in cfg.risky}, cash,
                               cfg.benchmark_sector_weights),
        regression=reg, holdings_regression=hold_reg, shrinkage=shrink,
        model_vol=float(vc["component"].sum()), es_total=float(ec["component"].sum()),
        var_table=var_es_table(port, cfg.risk.levels, cfg.risk.ewma_lambda),
        backtests=bts, backtest_window=bw, stress_windows=windows, stress_shocks=shocks,
        notes=notes, warnings=warnings, labels=dict(m.labels), bench_label=m.bench_label, synthetic=m.synthetic,
        trim=trim, cap=cap, fx=fx, hedge=hedge, dynamic=dynamic, drawdown=drawdown,
    )


def run_analysis(cfg: PortfolioConfig) -> Analysis:
    market = load_market(cfg)
    return analyze(market, *initial_weights(market))


def run_whatif(cfg: PortfolioConfig, trades: list[Trade]) -> WhatIf:
    """Before / after comparison on one set of market data. Tickers that are not held yet are loaded too
    and enter the 'before' side with zero weight, so both sides use the same dates and the same universe."""
    if not trades:
        raise ValueError("거래가 없다. --trade '티커:변화' 를 하나 이상 준다")
    extra = {tr.ticker: tr.currency for tr in trades if tr.ticker != CASH and tr.ticker not in cfg.tickers}
    market = load_market(cfg, extra)
    w0, cash0, value = initial_weights(market)
    w1, cash1, log = apply_trades(w0, cash0, trades, market.last_base_price, value)
    before = analyze(market, w0, cash0, value, backtests=False)
    after = analyze(market, w1.reindex(market.tickers).fillna(0.0), cash1, value, backtests=False)
    notes = ["거래 비용·세금·호가 단위는 반영하지 않았다. 비중은 현재 평가액 대비이고 차액은 현금으로 들어가거나 현금에서 나온다."]
    if extra:
        notes.append("새로 넣는 종목(" + ", ".join(market.labels[t] for t in extra) + ")까지 포함한 공통 표본으로 거래 전·후를 "
                     "모두 계산했다. 그래서 '거래 전' 수치가 일반 리포트와 조금 다를 수 있다.")
    return WhatIf(before=before, after=after, trades=log, notes=notes)
