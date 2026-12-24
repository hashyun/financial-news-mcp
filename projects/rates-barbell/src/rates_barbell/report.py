"""as-of 리포트 조립: 데이터 → 계산 → 마크다운 / JSON."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml

from . import allocation as alloc
from . import simulate as sim
from .barbell import BarbellComparison, carry_roll_giveup, compare_barbell_bullet
from .curve import STANDARD_SCENARIOS, NelsonSiegel, fit_nelson_siegel, forward_par_rate, forward_table
from .data import ECOS_CODES_VERIFIED, load_fx, load_prices, load_yields
from .etf import Instrument, check_meta, effective_yield, empirical_duration, instrument_from_meta, load_etf_meta
from .fx import fx_stats, hedge_cost_from_curves, krw_return
from .scenarios import breakeven_table, horizon_pnl, is_per_market, scenario_grid, scenario_pnl

DEFAULT_CONFIG_PATH = Path(__file__).with_name("default_config.yaml")
DISCLAIMER = "이 리포트는 투자 권유가 아니라 입력값에 대한 계산 결과다."
EQUITY_LABEL = "주식 묶음"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """기본 설정 위에 사용자 설정을 덮어쓴다 (최상위 키 단위, dict 는 한 단계 병합)."""
    with open(DEFAULT_CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if path is not None:
        with open(path, encoding="utf-8") as f:
            user = yaml.safe_load(f) or {}
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k] = {**cfg[k], **v}
            else:
                cfg[k] = v
    return cfg


@dataclass
class ReportData:
    as_of: pd.Timestamp
    demo: bool
    data_source: str
    horizon: float
    loss_limit: float
    es_limit: float
    es_level: float
    yields: dict[str, pd.DataFrame]
    curves: dict[str, NelsonSiegel]
    curve_rmse_bp: dict[str, float]
    instruments: dict[str, Instrument]
    duration_table: pd.DataFrame
    meta_check: pd.DataFrame
    krd: pd.DataFrame
    forwards: dict[str, list[dict[str, Any]]]
    slopes: dict[str, dict[str, float]]
    grid: pd.DataFrame
    scenarios_per_market: bool
    breakevens: pd.DataFrame
    barbell: BarbellComparison
    barbell_giveup: float
    legs: dict[str, str]
    corr: dict[str, float | str]
    corr_window: int
    corr_reference: str
    fx: dict[str, Any]
    hedge_costs: dict[str, float]
    sim_info: dict[str, Any]
    sim_etf: pd.DataFrame
    mix: alloc.BarbellMix
    alternatives: pd.DataFrame
    frontier: pd.DataFrame
    tradeoff_names: dict[str, str]
    corr_sweep: pd.DataFrame
    sigma_equity: float
    equity_weights: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _equity_weights(cfg: Mapping[str, Any]) -> dict[str, float]:
    hs = cfg["equity"]["holdings"]
    tot = float(sum(float(h["amount"]) for h in hs))
    if tot <= 0:
        raise ValueError("equity.holdings 의 amount 합이 0 이하다")
    out: dict[str, float] = {}
    for h in hs:
        out[str(h["ticker"])] = out.get(str(h["ticker"]), 0.0) + float(h["amount"]) / tot
    return out


def _slopes(curve: NelsonSiegel, max_tenor: float) -> dict[str, float]:
    pairs = [(10.0, 2.0), (10.0, 3.0), (30.0, 10.0)]
    return {f"{a:g}y-{b:g}y": (float(curve(a)) - float(curve(b))) * 1e4 for a, b in pairs if a <= max_tenor + 1e-9}


def build_report(cfg: Mapping[str, Any], demo: bool = False, today: Any = None) -> ReportData:
    """설정을 받아 리포트에 들어갈 모든 숫자를 계산한다. today 는 메타데이터 나이 계산용 (기본 오늘)."""
    src = dict(cfg["sources"])
    src.setdefault("fx", "yahoo")
    if demo:
        src = {k: "synthetic" for k in src}
    csv = cfg.get("csv") or {}
    meta = load_etf_meta(cfg.get("etf_meta"))
    legs = {k: str(v) for k, v in cfg["bond_barbell"].items()}
    etfs = list(dict.fromkeys([str(t) for t in cfg["etfs"]] + list(legs.values())))
    unknown = [t for t in etfs if t not in meta]
    if unknown:
        raise KeyError(f"etf 메타데이터에 없는 티커: {unknown}")
    eq_w = _equity_weights(cfg)
    usd_equity = {str(h["ticker"]) for h in cfg["equity"]["holdings"] if str(h.get("currency", "KRW")).upper() == "USD"}
    horizon = float(cfg["horizon_years"])
    warnings: list[str] = []

    # ---- 자료
    ecos = cfg.get("ecos") or {}
    ecos_items = {float(k): str(v) for k, v in ecos["items"].items()} if ecos.get("items") else None
    markets = sorted({str(meta[t]["market"]).upper() for t in etfs})
    yields = {
        m: load_yields(m, source=src[f"yields_{m.lower()}"], start=str(cfg["start"]), csv_path=csv.get(f"yields_{m.lower()}"),
                       ecos_items=ecos_items, ecos_stat_code=ecos.get("stat_code"))
        for m in markets
    }
    if src.get("yields_kr") == "ecos" and "KR" in yields:
        if not ECOS_CODES_VERIFIED and ecos_items is None:
            warnings.append("ECOS 국고채 항목 코드는 확인되지 않은 값이다. `check-ecos` 로 확인하고, 금리 수준이 이상하면 설정 ecos.items 를 고칠 것.")
        miss = yields["KR"].attrs.get("missing_tenors") or []
        if miss:
            warnings.append(f"ECOS 에서 자료가 오지 않은 만기: {', '.join(f'{t:g}Y' for t in miss)}. 항목 코드가 틀렸을 수 있다.")
    prices = load_prices(etfs + list(eq_w), source=src["prices"], start=str(cfg["start"]),
                         csv_path=csv.get("prices"), etf_meta=meta).ffill(limit=5)

    fxc = cfg.get("fx") or {}
    need_fx = bool(usd_equity) or any(str(meta[t]["currency"]) != "KRW" for t in etfs)
    fx_level: pd.Series | None = None
    if need_fx:
        try:
            fx_level = load_fx(src["fx"], start=str(cfg["start"]), csv_path=csv.get("fx"), ticker=str(fxc.get("ticker", "KRW=X")))
        except Exception as e:  # noqa: BLE001 - 환율이 없어도 나머지는 계산한다
            warnings.append(f"환율 자료를 받지 못했다 ({type(e).__name__}: {e}). 달러 자산을 현지통화 기준으로만 계산했다.")
    fx_ret = fx_level.reindex(prices.index).ffill().pct_change() if fx_level is not None else None

    # ---- 곡선 적합 (각 시장의 마지막 관측일)
    curves: dict[str, NelsonSiegel] = {}
    rmse: dict[str, float] = {}
    max_tenor: dict[str, float] = {}
    for m, y in yields.items():
        last = y.dropna(how="all").iloc[-1].dropna()
        tau = np.array([float(c) for c in last.index])
        curves[m] = fit_nelson_siegel(tau, last.to_numpy())
        max_tenor[m] = float(tau.max())
        rmse[m] = float(np.sqrt(np.mean((curves[m](tau) - last.to_numpy()) ** 2)) * 1e4)
        if rmse[m] > 10:
            warnings.append(f"{m} 곡선 적합 오차가 크다 (RMSE {rmse[m]:.1f}bp). roll-down 과 선도금리를 믿기 어렵다.")
    primary = str(meta[legs["short"]]["market"]).upper()
    as_of = yields[primary].index[-1]

    # ---- 메타데이터 점검, 종목 구성
    mc = check_meta(meta, etfs, today=today, max_age_days=int(cfg.get("meta_max_age_days", 45)))
    n_missing = int((mc["status"] == "없음").sum())
    n_stale = int(mc["status"].isin(["오래됨", "기준일 없음"]).sum())
    if n_missing:
        warnings.append(f"ETF 메타데이터 {n_missing}개 항목이 비어 있어 대체값으로 계산했다 (`check-meta` 로 목록 확인). "
                        "보수가 비어 있으면 carry 가 보수만큼 크게 나온다.")
    if n_stale:
        warnings.append(f"ETF 메타데이터 {n_stale}개 항목이 오래됐거나 기준일이 없다.")

    ytm_source = str(cfg.get("ytm_source", "curve"))
    ed = cfg.get("empirical_duration") or {}
    inst: dict[str, Instrument] = {}
    rows = {}
    for t in etfs:
        m = meta[t]
        cv = curves[m["market"]]
        probe = instrument_from_meta(t, {t: {**m, "duration": None, "convexity": None}}, cv, ytm_source) if m.get("ladder") \
            else None
        if probe is not None:
            rm, rwd, _ = probe.rung_arrays()
            model_d = probe.duration
        else:
            rm, rwd, model_d = np.array([float(m["tenor"])]), np.array([1.0]), np.nan
        strip_fx = fx_level if (m["currency"] != "KRW" and not m["hedged"] and m["price_currency"] == "KRW") else None
        e = empirical_duration(prices[t].dropna(), yields[m["market"]], float(m["tenor"]), freq=ed.get("freq", "W-FRI"),
                               lookback=ed.get("lookback", 156), maturities=rm, dweights=rwd, fx=strip_fx)
        usable = (np.isfinite(e["duration"]) and e["n"] >= float(ed.get("min_obs", 52))
                  and e["r2"] >= float(ed.get("min_r2", 0.5)) and e["duration"] > 0)
        i = instrument_from_meta(t, meta, cv, ytm_source, empirical=e["duration"] if usable else None)
        inst[t] = i
        stated = m.get("duration")
        ref = stated if stated is not None else model_d
        rows[t] = {
            "name": i.name, "market": i.market, "tenor": i.tenor, "ytm": i.ytm,
            "stated": np.nan if stated is None else float(stated), "empirical": e["duration"], "se": e["se"], "r2": e["r2"],
            "n": e["n"], "model": model_d, "used": i.duration, "used_source": i.duration_source,
            "gap": e["duration"] - ref if ref is not None else np.nan, "convexity": i.convexity,
            "convexity_source": i.convexity_source, "currency": i.currency, "hedged": i.hedged,
        }
        if stated is not None and np.isfinite(e["duration"]) and abs(e["duration"] - stated) > max(1.0, 0.2 * stated):
            warnings.append(f"{t}: 실증 듀레이션({e['duration']:.1f})과 공시값({stated:.1f}) 차이가 크다. 메타데이터를 갱신할 것.")
        if stated is None and not usable:
            warnings.append(f"{t}: 공시 듀레이션이 없고 실증 추정도 쓸 수 없어(관측 {e['n']:.0f}개) 사다리 가정으로 계산했다.")
    duration_table = pd.DataFrame.from_dict(rows, orient="index")

    keys = [float(k) for k in cfg.get("key_rates", [2, 5, 10, 20, 30])]
    krd = pd.DataFrame.from_dict({t: inst[t].key_rate_durations(keys) for t in etfs}, orient="index")

    # ---- 환헤지 비용
    hedge_annual = np.nan
    if "US" in curves and "KR" in curves:
        if fxc.get("hedge_cost_annual") is not None:
            hedge_annual = float(fxc["hedge_cost_annual"])
        else:
            hedge_annual = hedge_cost_from_curves(curves["US"], curves["KR"], float(fxc.get("hedge_tenor", 1.0)),
                                                  float(fxc.get("hedge_basis_bp", 0.0)) * 1e-4)
    elif fxc.get("hedge_cost_annual") is not None:
        hedge_annual = float(fxc["hedge_cost_annual"])
    hc = float(hedge_annual) if np.isfinite(hedge_annual) else 0.0
    hedge_costs = {t: hc for t in etfs if inst[t].currency != "KRW" and inst[t].hedged}
    if hedge_costs and not np.isfinite(hedge_annual):
        warnings.append("환헤지 종목이 있는데 헤지 비용을 계산하지 못해 0 으로 두었다 (한국 곡선 없음). fx.hedge_cost_annual 을 적을 것.")

    # ---- 시나리오, 손익분기, 선도금리
    scen = cfg.get("rate_scenarios") or STANDARD_SCENARIOS
    ilist = [inst[t] for t in etfs]
    grid = scenario_grid(ilist, scen, horizon, curves)
    be = breakeven_table(ilist, horizon, curves, hedge_costs)
    pairs = [(float(a), float(b)) for a, b in cfg.get("forward_pairs", [[1, 1], [2, 1], [5, 5], [10, 10]])]
    forwards = {m: forward_table(curves[m], pairs, max_tenor[m]) for m in curves}
    slopes = {m: _slopes(curves[m], max_tenor[m]) for m in curves}

    s, l, b = inst[legs["short"]], inst[legs["long"]], inst[legs["bullet"]]
    bb = compare_barbell_bullet(s, l, b, scen, horizon, curves)
    giveup = carry_roll_giveup(s, l, b, horizon, curves)

    # ---- 주식 묶음 (달러 종목은 원화 환산), 주식-채권 상관, 환율
    rets = prices.pct_change()
    eq_parts = []
    for t, w in eq_w.items():
        r = rets[t]
        if t in usd_equity and fx_ret is not None:
            r = krw_return(r, fx_ret)
        eq_parts.append(w * r)
    eq_ret = sum(eq_parts).dropna()
    if usd_equity and fx_ret is None:
        warnings.append("달러 주식의 환율 손익을 넣지 못했다.")
    cc = cfg.get("correlation") or {}
    ref = str(cc.get("reference") or legs["long"])
    window = int(cc.get("window", 63))
    roll = alloc.rolling_correlation(eq_ret, rets[ref], window)
    corr = alloc.correlation_regime(roll, float(cc.get("threshold", 0.1)))
    tail = slice(-252, None)
    sig_e = float(eq_ret.iloc[tail].std() * np.sqrt(252))
    fxs: dict[str, Any] = {"available": fx_ret is not None, "hedge_cost_annual": hedge_annual,
                           "hedge_tenor": float(fxc.get("hedge_tenor", 1.0)), "hedge_basis_bp": float(fxc.get("hedge_basis_bp", 0.0)),
                           "hedge_cost_overridden": fxc.get("hedge_cost_annual") is not None}
    if fx_ret is not None:
        fxs.update(fx_stats(fx_ret.dropna(), eq_ret))
        fxs["level"] = float(fx_level.dropna().iloc[-1])  # type: ignore[union-attr]

    # ---- 결합 시뮬레이션
    sc = cfg.get("simulation") or {}
    h_days = max(1, int(round(horizon * 252)))
    pcas = {m: sim.pca_yield_factors(y.diff().dropna(how="all").dropna(), int(sc.get("n_factors", 3))) for m, y in yields.items()}
    daily = sim.build_daily_frame(eq_ret, fx_ret.dropna() if fx_ret is not None else None, pcas)
    lm, lwd, _ = l.rung_arrays()
    bond_proxy = -effective_yield(yields[l.market], lm, lwd).diff()
    rwin = int(sc.get("regime_window", 63))
    labels = sim.regime_labels(daily["eq"], bond_proxy, rwin, float(sc.get("regime_threshold", 0.1)))
    proxy_roll = alloc.rolling_correlation(daily["eq"], bond_proxy, rwin)
    regime_now = str(labels.dropna().iloc[-1]) if labels.notna().any() else sim.POOLED
    if len(daily) < 2 * h_days:
        warnings.append(f"시뮬레이션 표본이 {len(daily)}일로 짧다 (보유기간 {h_days}일). ES 를 믿기 어렵다.")
    sims = sim.simulate_regimes(
        daily, pcas, labels, h_days, min_regime_days=int(sc.get("min_regime_days", 250)),
        n_paths=int(sc.get("n_paths", 20000)), block=float(sc.get("block_days", 5)), seed=int(sc.get("seed", 7)),
        vol_mode=str(sc.get("vol_mode", "blend")), lam=float(sc.get("ewma_lambda", 0.94)),
        equity_drift=float(sc.get("equity_expected_return", 0.0)) * horizon,
    )
    drift_mode = str(sc.get("rate_drift", "none"))
    if drift_mode == "forwards":
        for name, r in list(sims.items()):
            dy = {m: v + np.array([forward_par_rate(curves[m], horizon, max(float(t), 0.5)) - float(curves[m](max(float(t), 0.5)))
                                   for t in r.tenors[m]]) for m, v in r.dy.items()}
            sims[name] = sim.SimResult(r.regime, r.equity, r.fx, dy, r.tenors, r.n_days_used, r.mirrored)
    elif drift_mode != "none":
        raise ValueError("simulation.rate_drift must be none | forwards")
    for name in (sim.HEDGE, sim.COMOVE):
        if sims[name].mirrored:
            warnings.append(f"'{sim.REGIME_LABEL[name]}' 표본이 부족해 반대 국면의 금리 변화 부호를 뒤집어 만들었다. 실제로 겪은 분포가 아니다.")

    def legs_of(r: sim.SimResult) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        f = lambda i: alloc.sim_instrument_returns(i, r, horizon, curves.get(i.market), hedge_costs.get(i.ticker, 0.0))  # noqa: E731
        return r.equity, f(s), f(l)

    sim_legs = {name: legs_of(r) for name, r in sims.items()}
    pooled = sims[sim.POOLED]
    rows = {}
    for t in etfs:
        i = inst[t]
        loc = alloc.sim_instrument_returns(i, sim.SimResult(pooled.regime, pooled.equity, np.zeros_like(pooled.fx), pooled.dy,
                                                            pooled.tenors, pooled.n_days_used), horizon, curves.get(i.market), 0.0)
        tot = alloc.sim_instrument_returns(i, pooled, horizon, curves.get(i.market), hedge_costs.get(t, 0.0))
        v95, e95 = sim.var_es(tot, 0.95)
        rows[t] = {"mean": float(tot.mean()), "std_local": float(loc.std()), "std_fx": float(pooled.fx.std()) if i.fx_exposed else 0.0,
                   "corr_local_fx": float(np.corrcoef(loc, pooled.fx)[0, 1]) if i.fx_exposed and pooled.fx.std() > 0 else np.nan,
                   "std_total": float(tot.std()), "var95": v95, "es95": e95,
                   "corr_equity": float(np.corrcoef(tot, pooled.equity)[0, 1]),
                   "fx": "환노출" if i.fx_exposed else "환헤지" if i.currency != "KRW" else "원화",
                   "hedge_cost": hedge_costs.get(t, 0.0) * horizon}
    sim_etf = pd.DataFrame.from_dict(rows, orient="index")

    # ---- 배합: 시나리오 한도 + ES 한도, 한 가지 기준
    joint = [alloc.joint_scenario_from_config(j) for j in cfg["joint_scenarios"]]
    limit = float(cfg["loss_limit"])
    es_limit = float(cfg["es_limit"]) if cfg.get("es_limit") is not None else limit
    es_level = float(cfg.get("es_level", 0.95))
    cmode = str(sc.get("constraint", "worst"))
    constraint = {"worst": [sim.HEDGE, sim.COMOVE, sim.POOLED], "current": [regime_now if regime_now in (sim.HEDGE, sim.COMOVE) else sim.POOLED], "pooled": [sim.POOLED],
                  sim.HEDGE: [sim.HEDGE], sim.COMOVE: [sim.COMOVE]}.get(cmode)
    if constraint is None:
        raise ValueError("simulation.constraint must be worst | current | pooled | hedge | comove")
    base = tuple(float(alloc.to_krw(i, horizon_pnl(i, 0.0, horizon, curves.get(i.market))["total"], 0.0,
                                    hedge_costs.get(i.ticker, 0.0), horizon)) for i in (s, l))
    hc_leg = max([hedge_costs.get(i.ticker, 0.0) for i in (s, l)] or [0.0])
    scen_legs = alloc.leg_pnl_matrix(s, l, joint, horizon, curves, hc_leg)
    ev = alloc.MixEvaluator(s, l, scen_legs, [j.name for j in joint], sim_legs, limit, es_limit, es_level, constraint,
                            max_bond_weight=float(cfg.get("max_bond_weight", 1.0)), base=base)  # type: ignore[arg-type]
    mix = ev.solve()
    if not mix.feasible:
        warnings.append("어떤 채권 비중으로도 손실 한도를 지키지 못한다. 한도, 시나리오, max_bond_weight 를 다시 볼 것.")
    alts = alloc.mix_alternatives(s, l, joint, horizon, mix.bond_weight,
                                  {"제안 배합": mix.long_share, "전부 단기": 0.0, "전부 장기": 1.0}, curves)
    if hc_leg:  # mix_alternatives 는 헤지 비용을 모른다. 같은 기준으로 다시 채운다
        for label, x in {"제안 배합": mix.long_share, "전부 단기": 0.0, "전부 장기": 1.0}.items():
            col = alloc.portfolio_pnl(mix.bond_weight, x, *scen_legs)
            alts[label] = list(col) + [col.min()]

    tcfg = cfg.get("tradeoff") or {}
    tradeoff, tnames = {}, {}
    for key in ("rate_up", "flight"):
        if key in tcfg:
            j = alloc.joint_scenario_from_config({"equity": 0.0, "name": key, **tcfg[key]})
            _, a, c = alloc.leg_pnl_matrix(s, l, [j], horizon, curves, hc_leg)
            tradeoff[key] = (float(a[0]), float(c[0]))
            tnames[key] = str(tcfg[key].get("name", key))
    frontier = ev.frontier([0.0, 0.25, 0.5, 0.75, 1.0], mix.bond_weight, tradeoff)
    sweep = alloc.correlation_sweep(ev, sim.POOLED, [-0.5, -0.25, 0.0, 0.25, 0.5], mix.bond_weight, mix.long_share,
                                    seed=int(sc.get("seed", 7)))

    def _corr(r: sim.SimResult, legs3: tuple[np.ndarray, np.ndarray, np.ndarray]) -> float:
        return float(np.corrcoef(legs3[0], legs3[2])[0, 1])

    sim_info = {
        "n_paths": int(sc.get("n_paths", 20000)), "horizon_days": h_days, "block_days": float(sc.get("block_days", 5)),
        "vol_mode": str(sc.get("vol_mode", "blend")), "n_days": int(len(daily)),
        "start": daily.index[0], "end": daily.index[-1], "regime_now": regime_now, "regime_window": rwin,
        "regime_corr_now": float(proxy_roll.iloc[-1]) if len(proxy_roll) else np.nan,
        "constraint": constraint, "constraint_mode": cmode, "rate_drift": drift_mode,
        "explained": {m: [float(x) for x in p.explained] for m, p in pcas.items()},
        "loadings": {m: {"tenors": [float(x) for x in p.tenors], "rows": [[float(v) for v in row] for row in p.loadings]}
                     for m, p in pcas.items()},
        "regimes": {name: {"days": r.n_days_used, "mirrored": r.mirrored, "corr_equity_long": _corr(r, sim_legs[name]),
                           "equity_es95": sim.var_es(r.equity, 0.95)[1]} for name, r in sims.items()},
        "level_corr": (float(np.corrcoef(daily["KR_pc1"], daily["US_pc1"])[0, 1]) if {"KR", "US"} <= set(pcas) else np.nan),
        "level_corr_horizon": (float(np.corrcoef(pooled.level("KR"), pooled.level("US"))[0, 1]) if {"KR", "US"} <= set(pcas) else np.nan),
        "equity_expected_return": float(sc.get("equity_expected_return", 0.0)),
    }
    srcs = [src[f"yields_{m.lower()}"] for m in markets] + [src["prices"]] + ([src["fx"]] if fx_level is not None else [])
    data_source = "synthetic" if all(v == "synthetic" for v in srcs) else "+".join(dict.fromkeys(srcs))

    return ReportData(
        as_of=as_of, demo=demo or data_source == "synthetic", data_source=data_source, horizon=horizon, loss_limit=limit,
        es_limit=es_limit, es_level=es_level, yields=yields, curves=curves, curve_rmse_bp=rmse, instruments=inst,
        duration_table=duration_table, meta_check=mc, krd=krd, forwards=forwards, slopes=slopes, grid=grid,
        scenarios_per_market=any(is_per_market(v) for v in scen.values()), breakevens=be, barbell=bb, barbell_giveup=giveup,
        legs=legs, corr=corr, corr_window=window, corr_reference=ref, fx=fxs, hedge_costs=hedge_costs, sim_info=sim_info,
        sim_etf=sim_etf, mix=mix, alternatives=alts, frontier=frontier, tradeoff_names=tnames, corr_sweep=sweep,
        sigma_equity=sig_e, equity_weights=eq_w, warnings=warnings,
    )


# ---------------------------------------------------------------- 마크다운
def _pct(x: float, d: int = 2) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:+.{d}f}%"


def _lvl(x: float, d: int = 2) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:.{d}f}%"


def _num(x: float, d: int = 2) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def _bp(x: float) -> str:
    return "없음" if x == np.inf else "-" if not np.isfinite(x) else f"{round(x) + 0.0:+.0f}bp"


def md_table(header: list[str], rows: list[list[str]]) -> str:
    """마크다운 표 (첫 열 왼쪽, 나머지 오른쪽 정렬)."""
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join([":--"] + ["--:"] * (len(header) - 1)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _tenor_label(t: float) -> str:
    return f"{t * 12:g}M" if t < 1 else f"{t:g}Y"


def _regime_name(key: str) -> str:
    return {"hedge": "헤지", "comove": "동반 하락", "pooled": "전체", "neutral": "중립", "rho": "상관 지정"}.get(key, key)


def _binding(b: str) -> str:
    for k in ("hedge", "comove", "pooled", "rho"):
        b = b.replace(f"({k})", f"({_regime_name(k)} 국면)" if k != "pooled" else "(전체 기간)")
    return b


def bonds_hedge_now(r: ReportData) -> tuple[bool | None, str]:
    """지금 채권이 주식을 헤지하는지 (True / False / None=중립·자료 부족) 와 한 줄 설명."""
    cur = r.corr["current"]
    if not isinstance(cur, float) or not np.isfinite(cur):
        return None, "주식-채권 상관을 계산할 자료가 부족하다"
    txt = f"최근 {r.corr_window}일 주식-{r.corr_reference} 상관 {cur:+.2f}"
    if str(r.corr["regime"]).startswith("음"):
        return True, f"지금 채권은 주식을 헤지하는 쪽 ({txt})"
    if str(r.corr["regime"]).startswith("양"):
        return False, f"지금 채권은 주식과 같이 움직여 헤지가 약하다 ({txt})"
    return None, f"지금 주식-채권 상관은 중립 ({txt})"


def headline(r: ReportData) -> list[str]:
    """휴대폰에서 읽는 세 줄: 제안 배합과 ES, 손익분기 대 선도금리, 채권이 지금 헤지가 되는지."""
    m, w = r.mix, r.mix.weights
    worst_es = max((v["es"] for k, v in m.risk.items() if k in r.sim_info["constraint"]), default=float("nan"))
    tag = "" if m.feasible else " (한도 초과: 지키는 배합 없음)"
    h1 = (f"제안: 주식 {w['equity'] * 100:.0f}% / 단기채 {r.legs['short']} {w['short'] * 100:.0f}% / 장기채 {r.legs['long']} "
          f"{w['long'] * 100:.0f}%. {r.horizon:g}년 ES{r.es_level * 100:.0f} {worst_es * 100:.1f}% (한도 {r.es_limit * 100:.0f}%){tag}")
    b = r.breakevens.loc[r.legs["long"]]
    h2 = (f"장기채 {r.legs['long']}: 금리 {_bp(b['breakeven_bp'])} 까지 수익 0 이상, 곡선이 이미 반영한 상승폭 {_bp(b['implied_bp'])} "
          f"(여유 {_bp(b['margin_bp'])})")
    return [h1, h2, bonds_hedge_now(r)[1]]


def render_markdown(r: ReportData) -> str:
    """ReportData 를 마크다운 문자열로."""
    o: list[str] = []
    o.append(f"# 금리 바벨 리포트 — 기준일 {r.as_of:%Y-%m-%d}")
    o.append("")
    o.append(f"> {DISCLAIMER}")
    if r.demo:
        o.append("> 합성(synthetic) 데이터로 만든 예시다. 금리·가격·환율·보유 종목 모두 실제가 아니다.")
    o.append(f"> 보유기간 {r.horizon:g}년, 시나리오 손실 한도 -{r.loss_limit * 100:.0f}%, ES{r.es_level * 100:.0f} 한도 {r.es_limit * 100:.0f}%.")
    o.append("")
    o.append("## 요약")
    o.append("")
    o += [f"- {x}" for x in headline(r)]
    o.append("")

    o.append("## 1. 현재 금리와 곡선이 반영한 방향")
    for m, y in r.yields.items():
        y = y.dropna(how="all")
        last = y.iloc[-1]
        d1m = (last - y.iloc[-22]) * 1e4 if len(y) > 22 else last * np.nan
        d1y = (last - y.iloc[-253]) * 1e4 if len(y) > 253 else last * np.nan
        cv = r.curves[m]
        rows = [[_tenor_label(float(c)), _lvl(last[c], 3), _bp(d1m[c]), _bp(d1y[c]), _lvl(cv(float(c)), 3)] for c in y.columns]
        o.append("")
        o.append(f"**{m}** (기준일 {y.index[-1]:%Y-%m-%d})")
        o.append("")
        o.append(md_table(["만기", "금리", "1개월 변화", "1년 변화", "NS 적합값"], rows))
        o.append("")
        o.append(f"Nelson-Siegel: b0={cv.beta0 * 100:.2f}%, b1={cv.beta1 * 100:.2f}%, b2={cv.beta2 * 100:.2f}%, "
                 f"lambda={cv.lam:.2f}년, RMSE {r.curve_rmse_bp[m]:.1f}bp")
        o.append("")
        o.append("기울기: " + ", ".join(f"{k} {_bp(v)}" for k, v in r.slopes[m].items()))
        if r.forwards[m]:
            o.append("")
            o.append(md_table(["선도금리", "값", "같은 만기 현재 금리", "차이"],
                              [[str(f["label"]), _lvl(f["forward"], 3), _lvl(f["spot"], 3), _bp(f["diff_bp"])] for f in r.forwards[m]]))
    o.append("")
    o.append("선도금리 'AyBy' 는 A년 뒤에 시작하는 B년 만기 금리로, 적합한 곡선에서 계산했다 (지표금리를 par 금리로 보고 할인계수를 차례로 풀었다). "
             "현재 금리보다 높으면 곡선이 그만큼의 금리 상승을 이미 값에 넣고 있다는 뜻이다. 예측이 아니라 지금 가격에 들어 있는 값이다.")
    o.append("")

    o.append("## 2. ETF 메타데이터와 듀레이션")
    o.append("")
    mc = r.meta_check
    cnt = mc["status"].value_counts()
    o.append("메타데이터 상태: " + ", ".join(f"{k} {int(v)}개" for k, v in cnt.items())
             + ". 비어 있는 항목은 대체값으로 계산했다. 목록은 `python -m rates_barbell check-meta`.")
    o.append("")
    dt = r.duration_table
    rows = [[f"{t} {x['name']}", x["market"], "원화" if x["currency"] == "KRW" else ("환헤지" if x["hedged"] else "환노출"),
             _lvl(x["ytm"]), "없음" if not np.isfinite(x["stated"]) else _num(x["stated"]), _num(x["empirical"]),
             _num(x["se"]), _num(x["r2"]), _num(x["model"]), f"{_num(x['used'])} ({x['used_source']})",
             f"{_num(x['convexity'], 0)} ({x['convexity_source']})"] for t, x in dt.iterrows()]
    o.append(md_table(["ETF", "곡선", "통화", "금리", "공시 D", "실증 D", "표준오차", "R2", "사다리 D", "계산에 쓴 D", "컨벡시티"], rows))
    o.append("")
    o.append("실증 D 는 ETF 주간 수익률을 금리 변화(사다리 만기별 금리의 민감도 가중평균)에 회귀한 기울기다. "
             "공시 D 가 없으면 실증 D 를 쓰고, 표본이 모자라면 사다리 D 를 쓴다. 사다리 D 는 메타데이터의 만기 구간 가정에서 계산한 값이다.")
    o.append("")
    o.append("key-rate duration (해당 만기 금리만 1%p 오를 때 가격 하락률, 합계 = 계산에 쓴 D):")
    o.append("")
    keys = list(r.krd.columns)
    o.append(md_table(["ETF"] + [_tenor_label(float(k)) for k in keys] + ["합계"],
                      [[t] + [_num(v) for v in row] + [_num(float(np.sum(row)))] for t, row in zip(r.krd.index, r.krd.to_numpy())]))
    o.append("")

    o.append(f"## 3. 금리 시나리오별 {r.horizon:g}년 보유 수익률")
    o.append("")
    o.append("carry + roll-down - sum(KRD x 만기별 금리 변화) + 컨벡시티 항. 현지통화 기준 (환율·헤지 비용 제외). "
             + ("시나리오에 곡선별 충격이 적혀 있다." if r.scenarios_per_market
                else "각 종목이 따라가는 곡선에 적힌 충격이 왔다고 본 값이다. 한국과 미국 금리가 같은 폭으로 움직인다는 뜻은 아니다."))
    o.append("")
    g = r.grid
    o.append(md_table(["ETF"] + list(g.columns), [[t] + [_pct(v, 1) for v in row] for t, row in zip(g.index, g.to_numpy())]))
    o.append("")

    o.append("## 4. 손익분기 금리 상승폭과 곡선이 반영한 상승폭")
    o.append("")
    o.append(f"- 손익분기: {r.horizon:g}년 동안 금리가 이만큼(평행) 오르기 전까지는 보유 수익률이 0 이상이다.")
    o.append("- 곡선 반영분: 보유기간 뒤 대표 만기의 선도금리 - 현재 금리. 금리가 딱 이만큼 오르면 수익이 현금(보유기간 만기 금리) 수준이 된다.")
    o.append("- 여유 = 손익분기 - 곡선 반영분. 곡선이 이미 넣어 둔 것보다 이만큼 더 올라야 손실이 난다.")
    o.append("")
    rows = [[t, _pct(x["carry"]), _pct(x["roll"]), "-" if x["hedge_cost"] == 0 else _pct(-x["hedge_cost"]), _bp(x["breakeven_bp"]),
             _bp(x["implied_bp"]), _bp(x["margin_bp"])] for t, x in r.breakevens.iterrows()]
    o.append(md_table(["ETF", "carry", "roll-down", "헤지 비용", "손익분기", "곡선 반영분", "여유"], rows))
    o.append("")

    bb = r.barbell
    o.append("## 5. 채권 바벨 대 불릿")
    o.append("")
    o.append(f"- 바벨: {r.legs['short']} {bb.w_short * 100:.1f}% + {r.legs['long']} {bb.w_long * 100:.1f}%, 불릿: {r.legs['bullet']} 100%")
    o.append(f"- 듀레이션 {bb.duration:.2f} 로 같게 맞춤")
    o.append(f"- 컨벡시티: 바벨 {bb.barbell_convexity:.1f}, 불릿 {bb.bullet_convexity:.1f} → 바벨이 {bb.convexity_pickup:+.1f}")
    o.append(f"- 순금리: 바벨 {_lvl(bb.barbell_yield)}, 불릿 {_lvl(bb.bullet_yield)} → 바벨이 포기하는 금리 연 {bb.yield_giveup * 1e4:+.0f}bp")
    o.append(f"- 금리 불변 시 바벨이 덜 버는 {r.horizon:g}년 수익률 (carry + roll-down): {r.barbell_giveup * 1e4:+.0f}bp")
    o.append("")
    t = bb.table
    o.append(md_table(["시나리오", "바벨", "불릿", "바벨 - 불릿"],
                      [[n, _pct(x["barbell"]), _pct(x["bullet"]), _pct(x["diff"])] for n, x in t.iterrows()]))
    o.append("")

    c, si, fx = r.corr, r.sim_info, r.fx
    o.append("## 6. 주식-채권 상관과 환율")
    o.append("")
    o.append(f"- 주식 묶음 대 {r.corr_reference} 일간 수익률, 최근 {r.corr_window}영업일 상관: **{_num(c['current'])}** ({c['regime']})")
    o.append(f"- 전체 기간 이동 상관 평균 {_num(c['mean'])}, 현재 값의 과거 대비 백분위 {_num(c['percentile'] * 100 if isinstance(c['percentile'], float) else np.nan, 0)}%")
    o.append(f"- 금리 자료로 본 같은 상관 (주식 대 장기채 금리 변화의 반대 부호, {si['regime_window']}일): {_num(si['regime_corr_now'])} → 시뮬레이션 국면 분류는 '{_regime_name(si['regime_now'])}'")
    o.append("- 상관이 양(+)이면 주식이 빠질 때 장기채도 같이 빠지는 경향이라, 장기채를 늘려도 꼬리 손실이 줄지 않는다.")
    if fx.get("available"):
        o.append(f"- 원/달러: 최근 1년 연 변동성 {_lvl(fx['vol'], 1)}, 주식 묶음과의 상관 {_num(fx['corr_equity'])} (전체 기간 {_num(fx['corr_equity_full'])}). "
                 "상관이 음수면 주식이 빠질 때 환율이 올라 환노출 달러 자산이 원화 기준으로 덜 빠진다.")
    if np.isfinite(fx.get("hedge_cost_annual", np.nan)):
        how = "설정에 적은 값" if fx["hedge_cost_overridden"] else f"한미 {fx['hedge_tenor']:g}년 금리차로 근사 (베이시스 {fx['hedge_basis_bp']:g}bp)"
        o.append(f"- 환헤지 비용: 연 {_pct(fx['hedge_cost_annual'])} ({how}). 양수면 헤지하는 쪽이 내는 비용이다. 실제 선물환·스왑 가격은 확인하지 않았다.")
    if np.isfinite(si["level_corr"]):
        o.append(f"- 한국·미국 금리 수준 요인의 일간 상관 {_num(si['level_corr'])}, {r.horizon:g}년 누적 변화의 상관 {_num(si['level_corr_horizon'])} (시뮬레이션). 두 곡선은 따로 움직이게 두었다.")
    o.append("")

    o.append("## 7. 결합 시뮬레이션: 주식 + 금리 곡선 + 환율")
    o.append("")
    o.append(f"- 표본 {si['start']:%Y-%m-%d} ~ {si['end']:%Y-%m-%d} ({si['n_days']}영업일), 경로 {si['n_paths']}개, 보유기간 {si['horizon_days']}영업일")
    o.append(f"- 같은 날의 [주식, 환율, 시장별 금리 요인] 을 한 묶음으로, 평균 {si['block_days']:g}일 길이 구간 단위로 다시 뽑는다 (stationary bootstrap). "
             + {"none": "변동성 보정 없음.", "current": "EWMA 표준화 잔차에 현재 변동성을 곱한다 (FHS).",
                "longrun": "EWMA 표준화 잔차에 전체 기간 변동성을 곱한다.",
                "blend": "EWMA 표준화 잔차에 현재와 전체 기간 변동성의 중간값을 곱한다 (FHS)."}[si["vol_mode"]])
    o.append(f"- 분포의 중심: 주식 기대수익률 연 {si['equity_expected_return'] * 100:.1f}%, 금리는 "
             + ("불변" if si["rate_drift"] == "none" else "선도금리로 수렴") + ". 과거 평균 수익률은 쓰지 않는다.")
    for m, ex in si["explained"].items():
        o.append(f"- {m} 금리 변화 PCA 설명 비율: " + ", ".join(f"{n} {v * 100:.1f}%" for n, v in zip(["수준", "기울기", "곡률", "4번", "5번"], ex)))
    o.append("")
    rows = []
    for name in ("hedge", "comove", "pooled"):
        g_ = si["regimes"][name]
        k = r.mix.risk[name]
        rows.append([_regime_name(name) + (" (뒤집어 만든 표본)" if g_["mirrored"] else "") + (" ← 지금" if name == si["regime_now"] else ""),
                     str(g_["days"]), _num(g_["corr_equity_long"]), _lvl(g_["equity_es95"], 1),
                     _lvl(k["var95"], 1), _lvl(k["es95"], 1), _lvl(k["var99"], 1), _lvl(k["es99"], 1)])
    o.append("제안 배합의 손실 분포 (양수 = 손실):")
    o.append("")
    o.append(md_table(["국면", "표본 일수", "주식-장기채 상관", "주식만 ES95", "VaR95", "ES95", "VaR99", "ES99"], rows))
    o.append("")
    o.append("국면은 주식과 장기채(금리 변화의 반대 부호)의 이동 상관 부호로 날짜를 나눈 것이다. 변동성은 국면과 무관하게 같은 목표값으로 맞췄으므로 "
             "국면 간 차이는 주로 동조성에서 온다. '주식만 ES95' 가 국면마다 다른 것은 표본 차이다.")
    o.append("")
    se = r.sim_etf
    rows = [[t, x["fx"], _pct(x["mean"], 1), _lvl(x["std_local"], 1), "-" if x["std_fx"] == 0 else _lvl(x["std_fx"], 1),
             _num(x["corr_local_fx"]), _lvl(x["std_total"], 1), _lvl(x["es95"], 1), _num(x["corr_equity"])] for t, x in se.iterrows()]
    o.append(f"ETF 별 {r.horizon:g}년 원화 기준 수익률 분포 (전체 기간 표본):")
    o.append("")
    o.append(md_table(["ETF", "통화", "평균", "금리 요인 표준편차", "환율 표준편차", "금리-환율 상관", "합계 표준편차", "ES95", "주식과의 상관"], rows))
    o.append("")
    o.append("환노출 종목은 (1 + 현지 수익률)(1 + 환율 변화) - 1, 환헤지 종목은 현지 수익률 - 헤지 비용으로 원화 환산했다.")
    o.append("")

    m = r.mix
    w = m.weights
    o.append("## 8. 손실 한도 안에 드는 바벨 배합")
    o.append("")
    if not m.feasible:
        o.append("**손실 한도를 지키는 배합이 없다.** 아래는 한도 사용률이 가장 낮은 배합이다.")
        o.append("")
    o.append(md_table(["구분", "비중"], [
        [EQUITY_LABEL, f"{w['equity'] * 100:.0f}%"],
        [f"단기채 {r.legs['short']}", f"{w['short'] * 100:.0f}%"],
        [f"장기채 {r.legs['long']}", f"{w['long'] * 100:.0f}%"],
    ]))
    o.append("")
    cons = ", ".join(_regime_name(x) for x in si["constraint"])
    o.append(f"- 기준 (하나): 한도 사용률 = max(시나리오 최악 손실 / {r.loss_limit * 100:.0f}%, ES{r.es_level * 100:.0f} / {r.es_limit * 100:.0f}%). "
             f"ES 는 [{cons}] 분포에서 가장 큰 값. 사용률이 1 이하인 가장 작은 채권 비중을 찾고, 그 비중에서 사용률이 가장 낮은 장단기 배합을 고른다.")
    o.append(f"- 이 배합의 한도 사용률 {m.usage:.2f}, 가장 빡빡한 제약: {_binding(m.binding)}")
    o.append(f"- 채권 묶음 듀레이션 {m.duration:.1f}, 컨벡시티 {m.convexity:.0f} (채권 안에서 장기 비중 {m.long_share * 100:.0f}%), "
             f"금리 불변 시 채권 묶음 {r.horizon:g}년 수익률 {_pct(m.carry)}")
    o.append(f"- 시나리오 최악: {m.worst_scenario} → 전체 {_pct(m.worst_loss, 1)} (한도 -{r.loss_limit * 100:.0f}%)")
    o.append("- 제안 비중에는 시뮬레이션 표본오차가 있다. 난수 seed 만 바꿔도 최소 채권 비중이 1~2%p, 채권 안 장기 비중이 "
             "5~10%p 달라질 수 있다 (경로 4천 개 기준 측정, 2만 개로 늘리면 줄어든다). 한도 사용률이 1.00 에 붙어 있으면 "
             "한도와 통계적으로 구분되지 않으니 1~2%p 여유를 두고 읽는다.")
    o.append("")
    o.append("손으로 적은 결합 시나리오 (대조용, 확률 없음):")
    o.append("")
    st = m.scenario_table
    o.append(md_table(["결합 시나리오", "주식", "채권 묶음", "전체"],
                      [[n, _pct(x["equity"], 1), _pct(x["bond_sleeve"], 1), _pct(x["total"], 1)] for n, x in st.iterrows()]))
    o.append("")
    o.append(f"같은 채권 비중({m.bond_weight * 100:.0f}%)에서 장단기 배합만 바꾼 경우의 전체 손익:")
    o.append("")
    a = r.alternatives
    o.append(md_table(["결합 시나리오"] + list(a.columns), [[n] + [_pct(v, 1) for v in row] for n, row in zip(a.index, a.to_numpy())]))
    o.append("")

    f = r.frontier
    o.append("## 9. 장기채를 섞는 값: 금리(carry) 대 헤지")
    o.append("")
    o.append("채권 묶음만 놓고 본 값 (원화 기준):")
    o.append("")
    tn = r.tradeoff_names
    head = ["채권 안 장기 비중", "듀레이션", "carry + roll-down"] + [tn[k] for k in tn] + \
           ["주식 최악 5% 때 (헤지 국면)", "주식 최악 5% 때 (동반 하락 국면)"]
    rows = [[f"{x * 100:.0f}%", _num(v["duration"], 1), _pct(v["carry"])] + [_pct(v[k], 1) for k in tn]
            + [_pct(v["hedge_hedge"], 1), _pct(v["hedge_comove"], 1)] for x, v in f.iterrows()]
    o.append(md_table(head, rows))
    o.append("")
    o.append(f"전체 포트폴리오 (채권 비중 {m.bond_weight * 100:.0f}% 고정) — ES 대 carry:")
    o.append("")
    rows = [[f"{x * 100:.0f}%" + (" ← 제안" if abs(x - m.long_share) < 1e-9 else ""), _pct(v["port_carry"]),
             _lvl(v["es_hedge"], 1), _lvl(v["es_comove"], 1), _lvl(max(v["es99_hedge"], v["es99_comove"]), 1),
             _pct(v["scenario_worst"], 1), _num(v["usage"]),
             "불가능" if not np.isfinite(v["min_bond_weight"]) else f"{v['min_bond_weight'] * 100:.0f}%"] for x, v in f.iterrows()]
    o.append(md_table(["채권 안 장기 비중", "채권 carry 기여", f"ES{r.es_level * 100:.0f} 헤지 국면", f"ES{r.es_level * 100:.0f} 동반 하락",
                       "ES99 (나쁜 쪽)", "시나리오 최악", "한도 사용률", "한도를 지키는 최소 채권 비중"], rows))
    o.append("")
    o.append("읽는 법: 장기 비중을 늘리면 carry 와 헤지 국면의 방어력이 늘고, 금리 상승과 동반 하락 국면의 손실이 커진다. "
             "제안 배합이 단기 쪽이면 그것은 금리 상승 시나리오와 동반 하락 국면에 한도를 걸었기 때문이다. "
             "설정의 `simulation.constraint` (worst / current / hedge) 와 시나리오를 바꾸면 답이 달라진다.")
    o.append("")

    o.append("## 10. 상관 민감도 (같은 기준)")
    o.append("")
    o.append("전체 기간 분포에서 주식 경로와 채권 경로의 짝만 다시 지어 주식-장기채 순위 상관을 바꿨다. "
             "분포 모양은 시뮬레이션 그대로이고 정규 가정은 쓰지 않는다. ES 와 최소 채권 비중은 8번과 같은 기준이다.")
    o.append("")
    rows = [[f"{rho:+.2f}", _num(x["realized"]), _lvl(x["es"], 1), "안" if x["within_limit"] else "밖",
             "불가능" if not np.isfinite(x["min_bond_weight"]) else f"{x['min_bond_weight'] * 100:.0f}%",
             "-" if not np.isfinite(x["long_share"]) else f"{x['long_share'] * 100:.0f}%"] for rho, x in r.corr_sweep.iterrows()]
    o.append(md_table(["지정한 상관", "만들어진 순위 상관", f"제안 배합 ES{r.es_level * 100:.0f}", "ES 한도", "필요한 최소 채권 비중", "그때 장기 비중"], rows))
    o.append("")

    if r.warnings:
        o.append("## 확인할 것")
        o.append("")
        o += [f"- {x}" for x in r.warnings]
        o.append("")
    o.append("---")
    o.append(DISCLAIMER)
    return "\n".join(o) + "\n"


def report_filename(r: ReportData) -> str:
    return f"rates_barbell_{r.as_of:%Y%m%d}{'_demo' if r.demo else ''}.md"


def write_report(r: ReportData, out_dir: str | Path = "out") -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / report_filename(r)
    path.write_text(render_markdown(r), encoding="utf-8")
    return path


# ---------------------------------------------------------------- JSON (CONVENTIONS: 기계가 읽는 출력)
def _clean(x: Any) -> Any:
    """JSON 에 넣을 수 있게: NaN/inf → None, numpy·pandas 값 → 파이썬 값, 소수 6자리."""
    if isinstance(x, Mapping):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return round(float(x), 6) if math.isfinite(float(x)) else None
    if isinstance(x, (pd.Timestamp,)):
        return x.strftime("%Y-%m-%d")
    return x


def to_json_dict(r: ReportData, report_path: str | Path | None = None) -> dict[str, Any]:
    """portfolio-hub 가 읽는 요약. 금액은 넣지 않는다 (비중과 비율만)."""
    m, w = r.mix, r.mix.weights
    hedge, _ = bonds_hedge_now(r)
    mc = r.meta_check["status"].value_counts()
    signals = {
        "horizon_years": r.horizon,
        "suggested_mix": {"bond_weight": m.bond_weight, "long_share": m.long_share, "sleeve_duration": m.duration,
                          "feasible": m.feasible, "limit_usage": m.usage, "binding": _binding(m.binding),
                          "bond_sleeve_carry": m.carry},
        "limits": {"scenario_loss_limit": r.loss_limit, "es_limit": r.es_limit, "es_level": r.es_level,
                   "es_constraint": r.sim_info["constraint"]},
        "risk": {k: {a: v[a] for a in ("var95", "es95", "var99", "es99")} for k, v in m.risk.items()},
        "scenario_worst": {"name": m.worst_scenario, "pnl": m.worst_loss},
        "breakeven_bp": {t: {"breakeven": x["breakeven_bp"], "curve_implied": x["implied_bp"], "margin": x["margin_bp"]}
                         for t, x in r.breakevens.iterrows()},
        "forwards": {mk: {str(f["label"]): {"forward": f["forward"], "spot": f["spot"], "diff_bp": f["diff_bp"]} for f in fs}
                     for mk, fs in r.forwards.items()},
        "slope_bp": r.slopes,
        "equity_bond_corr": {"current": r.corr["current"], "window": r.corr_window, "reference": r.corr_reference,
                             "regime": r.corr["regime"], "bonds_hedge_equity": hedge, "sim_regime": r.sim_info["regime_now"]},
        "fx": {"usdkrw_vol": r.fx.get("vol"), "corr_equity": r.fx.get("corr_equity"),
               "hedge_cost_annual": r.fx.get("hedge_cost_annual")},
        "frontier": [{"long_share": float(x), "carry": v["carry"], "port_carry": v["port_carry"], "es_hedge": v["es_hedge"],
                      "es_comove": v["es_comove"], "scenario_worst": v["scenario_worst"], "limit_usage": v["usage"],
                      "min_bond_weight": v["min_bond_weight"]} for x, v in r.frontier.iterrows()],
        "durations": {t: {"used": x["used"], "source": x["used_source"], "stated": x["stated"], "empirical": x["empirical"]}
                      for t, x in r.duration_table.iterrows()},
        "key_rate_durations": {t: {f"{float(k):g}Y": v for k, v in row.items()} for t, row in r.krd.iterrows()},
        "metadata": {str(k): int(v) for k, v in mc.items()},
    }
    weights = {EQUITY_LABEL: w["equity"]}
    for key in ("short", "long"):
        weights[r.legs[key]] = weights.get(r.legs[key], 0.0) + w[key]
    warnings = list(r.warnings)
    if r.demo:
        warnings.insert(0, "합성 데이터로 만든 예시다. 숫자에 의미가 없다.")
    return _clean({
        "schema": 1,
        "project": "rates-barbell",
        "as_of": r.as_of.strftime("%Y-%m-%d"),
        "data_source": r.data_source,
        "headline": headline(r)[:3],
        "signals": signals,
        "weights": weights,
        "warnings": warnings,
        "report_path": str(report_path) if report_path is not None else None,
    })


def write_json(r: ReportData, path: str | Path, report_path: str | Path | None = None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(to_json_dict(r, report_path), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return p
