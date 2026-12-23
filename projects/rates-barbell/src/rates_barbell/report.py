"""as-of 리포트 조립: 데이터 → 계산 → 마크다운."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml

from . import allocation as alloc
from .barbell import BarbellComparison, carry_roll_giveup, compare_barbell_bullet
from .curve import STANDARD_SCENARIOS, NelsonSiegel, fit_nelson_siegel
from .data import load_prices, load_yields
from .etf import Instrument, empirical_duration, instrument_from_meta, load_etf_meta
from .scenarios import breakeven_table, scenario_grid

DEFAULT_CONFIG_PATH = Path(__file__).with_name("default_config.yaml")
DISCLAIMER = "이 리포트는 투자 권유가 아니라 입력값에 대한 계산 결과다."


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
    horizon: float
    loss_limit: float
    yields: dict[str, pd.DataFrame]
    curves: dict[str, NelsonSiegel]
    curve_rmse_bp: dict[str, float]
    instruments: dict[str, Instrument]
    duration_table: pd.DataFrame
    grid: pd.DataFrame
    breakevens: pd.DataFrame
    barbell: BarbellComparison
    barbell_giveup: float
    legs: dict[str, str]
    corr: dict[str, float | str]
    corr_window: int
    corr_reference: str
    mix: alloc.BarbellMix
    alternatives: pd.DataFrame
    sensitivity: pd.DataFrame
    sensitivity_long: pd.DataFrame
    frontier: pd.DataFrame
    sigma_equity: float
    sigma_bond: float
    equity_shock: float
    equity_weights: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _equity_weights(cfg: Mapping[str, Any]) -> dict[str, float]:
    hs = cfg["equity"]["holdings"]
    tot = float(sum(float(h["amount"]) for h in hs))
    if tot <= 0:
        raise ValueError("equity.holdings 의 amount 합이 0 이하다")
    return {str(h["ticker"]): float(h["amount"]) / tot for h in hs}


def build_report(cfg: Mapping[str, Any], demo: bool = False) -> ReportData:
    """설정을 받아 리포트에 들어갈 모든 숫자를 계산한다."""
    src = dict(cfg["sources"])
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
    horizon = float(cfg["horizon_years"])
    warnings: list[str] = []

    markets = sorted({str(meta[t]["market"]).upper() for t in etfs})
    yields = {
        m: load_yields(m, source=src[f"yields_{m.lower()}"], start=str(cfg["start"]), csv_path=csv.get(f"yields_{m.lower()}"))
        for m in markets
    }
    prices = load_prices(etfs + list(eq_w), source=src["prices"], start=str(cfg["start"]),
                         csv_path=csv.get("prices"), etf_meta=meta).ffill(limit=5)

    # 곡선 적합 (각 시장의 마지막 관측일)
    curves: dict[str, NelsonSiegel] = {}
    rmse: dict[str, float] = {}
    for m, y in yields.items():
        last = y.dropna(how="all").iloc[-1].dropna()
        tau = np.array([float(c) for c in last.index])
        curves[m] = fit_nelson_siegel(tau, last.to_numpy())
        rmse[m] = float(np.sqrt(np.mean((curves[m](tau) - last.to_numpy()) ** 2)) * 1e4)
        if rmse[m] > 10:
            warnings.append(f"{m} 곡선 적합 오차가 크다 (RMSE {rmse[m]:.1f}bp). roll-down 값을 믿기 어렵다.")
    primary = str(meta[legs["short"]]["market"]).upper()
    as_of = yields[primary].index[-1]

    ytm_source = str(cfg.get("ytm_source", "curve"))
    inst = {t: instrument_from_meta(t, meta, curves[str(meta[t]["market"]).upper()], ytm_source) for t in etfs}

    # 공시 대 실증 듀레이션
    ed = cfg.get("empirical_duration") or {}
    rows = {}
    for t in etfs:
        i = inst[t]
        e = empirical_duration(prices[t].dropna(), yields[i.market], i.tenor, freq=ed.get("freq", "W-FRI"),
                               lookback=ed.get("lookback", 156))
        rows[t] = {
            "name": i.name, "market": i.market, "tenor": i.tenor, "ytm": i.ytm, "stated": i.duration,
            "empirical": e["duration"], "se": e["se"], "r2": e["r2"], "n": e["n"],
            "gap": e["duration"] - i.duration, "convexity": i.convexity,
        }
        if np.isfinite(e["duration"]) and abs(e["duration"] - i.duration) > max(1.0, 0.2 * i.duration):
            warnings.append(f"{t}: 실증 듀레이션({e['duration']:.1f})과 공시값({i.duration:.1f}) 차이가 크다. 메타데이터를 갱신할 것.")
    duration_table = pd.DataFrame.from_dict(rows, orient="index")

    scen = cfg.get("rate_scenarios") or STANDARD_SCENARIOS
    ilist = [inst[t] for t in etfs]
    grid = scenario_grid(ilist, scen, horizon, curves)
    be = breakeven_table(ilist, horizon, curves)

    s, l, b = inst[legs["short"]], inst[legs["long"]], inst[legs["bullet"]]
    bb = compare_barbell_bullet(s, l, b, scen, horizon, curves)
    giveup = carry_roll_giveup(s, l, b, horizon, curves)

    # 주식-채권 상관
    rets = prices.pct_change()
    eq_ret = sum(w * rets[t] for t, w in eq_w.items()).dropna()
    cc = cfg.get("correlation") or {}
    ref = str(cc.get("reference") or legs["long"])
    window = int(cc.get("window", 63))
    roll = alloc.rolling_correlation(eq_ret, rets[ref], window)
    corr = alloc.correlation_regime(roll, float(cc.get("threshold", 0.1)))

    # 손실 한도 배분
    joint = [alloc.JointScenario(str(j["name"]), float(j["equity"]), dict(j["shifts_bp"])) for j in cfg["joint_scenarios"]]
    limit = float(cfg["loss_limit"])
    mix = alloc.solve_barbell_mix(s, l, joint, limit, horizon, curves, max_bond_weight=float(cfg.get("max_bond_weight", 1.0)))
    if not mix.feasible:
        warnings.append("어떤 채권 비중으로도 손실 한도를 지키지 못한다. 한도, 시나리오, max_bond_weight 를 다시 볼 것.")
    alts = alloc.mix_alternatives(
        s, l, joint, horizon, mix.bond_weight,
        {"제안 배합": mix.long_share, "전부 단기": 0.0, "전부 장기": 1.0}, curves,
    )

    frontier = alloc.min_weight_frontier(s, l, joint, limit, horizon, [0.0, 0.25, 0.5, 0.75, 1.0], curves,
                                         max_bond_weight=float(cfg.get("max_bond_weight", 1.0)))

    tail = slice(-252, None)
    sig_e = float(eq_ret.iloc[tail].std() * np.sqrt(252))
    base = scenario_grid([s, l], {}, horizon, curves)["금리 불변"]

    def sleeve_stats(x: float) -> tuple[float, float]:
        """장기 비중 x 인 채권 묶음의 (연 변동성, 금리 불변 보유기간 수익)."""
        sl = ((1 - x) * rets[s.ticker] + x * rets[l.ticker]).dropna()
        return float(sl.iloc[tail].std() * np.sqrt(252)), float((1 - x) * base[s.ticker] + x * base[l.ticker])

    sig_b, bond_carry = sleeve_stats(mix.long_share)
    sig_l, carry_l = sleeve_stats(1.0)
    eq_shock = min(j.equity for j in joint)
    rhos = [-0.5, -0.25, 0.0, 0.25, 0.5]
    cur = corr["current"]
    if isinstance(cur, float) and np.isfinite(cur):
        rhos = sorted(set(rhos + [round(cur, 2)]))
    sens = alloc.correlation_sensitivity(eq_shock, mix.bond_weight, sig_e, sig_b, bond_carry, limit, horizon, rhos)
    sens_long = alloc.correlation_sensitivity(eq_shock, mix.bond_weight, sig_e, sig_l, carry_l, limit, horizon, rhos)

    return ReportData(
        as_of=as_of, demo=demo or all(v == "synthetic" for v in src.values()), horizon=horizon, loss_limit=limit,
        yields=yields, curves=curves, curve_rmse_bp=rmse, instruments=inst, duration_table=duration_table, grid=grid,
        breakevens=be, barbell=bb, barbell_giveup=giveup, legs=legs, corr=corr, corr_window=window, corr_reference=ref,
        mix=mix, alternatives=alts, sensitivity=sens, sensitivity_long=sens_long, frontier=frontier, sigma_equity=sig_e, sigma_bond=sig_b, equity_shock=eq_shock,
        equity_weights=eq_w, warnings=warnings,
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


def render_markdown(r: ReportData) -> str:
    """ReportData 를 마크다운 문자열로."""
    o: list[str] = []
    o.append(f"# 금리 바벨 리포트 — 기준일 {r.as_of:%Y-%m-%d}")
    o.append("")
    o.append(f"> {DISCLAIMER}")
    if r.demo:
        o.append("> 합성(synthetic) 데이터로 만든 예시다. 금리·가격·보유 종목 모두 실제가 아니다.")
    o.append(f"> 보유기간 {r.horizon:g}년, 손실 한도 -{r.loss_limit * 100:.0f}%. ETF 듀레이션·보수는 메타데이터 값(직접 갱신 필요).")
    o.append("")

    o.append("## 1. 현재 금리")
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

    o.append("## 2. ETF 듀레이션: 공시 대 실증")
    o.append("")
    dt = r.duration_table
    rows = [[f"{t} {x['name']}", x["market"], _tenor_label(x["tenor"]), _lvl(x["ytm"]), _num(x["stated"]),
             _num(x["empirical"]), _num(x["se"]), _num(x["gap"]), _num(x["r2"]), _num(x["convexity"], 0)]
            for t, x in dt.iterrows()]
    o.append(md_table(["ETF", "곡선", "만기", "금리", "공시 D", "실증 D", "표준오차", "차이", "R2", "컨벡시티"], rows))
    o.append("")
    o.append("실증 D 는 ETF 수익률을 대표 만기 금리 변화에 회귀한 기울기(부호 반대). 공시값과 크게 다르면 메타데이터가 낡았거나 대표 만기가 안 맞는 것이다.")
    o.append("")

    o.append(f"## 3. 금리 시나리오별 {r.horizon:g}년 보유 수익률")
    o.append("")
    o.append("carry + roll-down - D·dy + 0.5·C·dy². 달러 자산은 환율 손익을 뺀 현지통화 기준.")
    o.append("")
    g = r.grid
    o.append(md_table(["ETF"] + list(g.columns), [[t] + [_pct(v, 1) for v in row] for t, row in zip(g.index, g.to_numpy())]))
    o.append("")

    o.append("## 4. 손익분기 금리 상승폭")
    o.append("")
    o.append(f"{r.horizon:g}년 동안 금리가 이만큼 오르기 전까지는 보유 수익률이 0 이상이다.")
    o.append("")
    rows = [[t, _pct(x["carry"]), _pct(x["roll"]), _bp(x["breakeven_bp"]), _bp(x["breakeven_linear_bp"])]
            for t, x in r.breakevens.iterrows()]
    o.append(md_table(["ETF", "carry", "roll-down", "손익분기 (2차)", "손익분기 (선형)"], rows))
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

    c = r.corr
    o.append("## 6. 주식-채권 상관")
    o.append("")
    o.append(f"- 주식 묶음 대 {r.corr_reference} 일간 수익률, 최근 {r.corr_window}영업일 상관: **{_num(c['current'])}** ({c['regime']})")
    o.append(f"- 전체 기간 이동 상관 평균 {_num(c['mean'])}, 현재 값의 과거 대비 백분위 {_num(c['percentile'] * 100 if isinstance(c['percentile'], float) else np.nan, 0)}%")
    o.append("- 상관이 양(+)이면 주식이 빠질 때 장기채도 같이 빠지는 경향이라, 장기채를 늘려도 최악 손실이 줄지 않는다.")
    o.append("")

    m = r.mix
    w = m.weights
    o.append("## 7. 손실 한도 안에 드는 바벨 배합")
    o.append("")
    if not m.feasible:
        o.append("**손실 한도를 지키는 배합이 없다.** 아래는 최악 손실이 가장 작은 배합이다.")
        o.append("")
    o.append(md_table(["구분", "비중"], [
        ["주식 묶음", f"{w['equity'] * 100:.0f}%"],
        [f"단기채 {r.legs['short']}", f"{w['short'] * 100:.0f}%"],
        [f"장기채 {r.legs['long']}", f"{w['long'] * 100:.0f}%"],
    ]))
    o.append("")
    o.append(f"- 채권 묶음 듀레이션 {m.duration:.1f}, 컨벡시티 {m.convexity:.0f} (채권 안에서 장기 비중 {m.long_share * 100:.0f}%)")
    o.append(f"- 최악 시나리오: {m.worst_scenario} → 전체 {_pct(m.worst_loss, 1)} (한도 -{r.loss_limit * 100:.0f}%)")
    o.append("- 고른 기준: 한도를 지키는 가장 작은 채권 비중, 그 비중에서 최악 손익이 가장 좋은 장단기 배합.")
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
    o.append("장기 비중별로 한도를 지키는 최소 채권 비중:")
    o.append("")
    rows = [[f"{x * 100:.0f}%", _num(v["duration"], 1),
             "불가능" if not np.isfinite(v["min_bond_weight"]) else f"{v['min_bond_weight'] * 100:.0f}%",
             _pct(v["worst"], 1), str(v["worst_scenario"])] for x, v in r.frontier.iterrows()]
    o.append(md_table(["채권 안 장기 비중", "채권 듀레이션", "최소 채권 비중", "그때 최악 손익", "최악 시나리오"], rows))
    o.append("")
    o.append(f"### 상관 민감도 (주식 {_pct(r.equity_shock, 0)}, 채권 비중 {m.bond_weight * 100:.0f}% 일 때)")
    o.append("")
    o.append(f"최근 1년 연 변동성: 주식 {_lvl(r.sigma_equity, 1)}, 제안 채권 묶음 {_lvl(r.sigma_bond, 1)}. "
             "채권 수익 = carry + 상관 x (채권 변동성 / 주식 변동성) x 주식 충격. "
             "이변량 정규 가정의 조건부 기댓값이라 꼬리에서는 손실을 작게 잡는다.")
    o.append("")
    rows = []
    for rho, x in r.sensitivity.iterrows():
        xl = r.sensitivity_long.loc[rho]
        tag = " (현재)" if isinstance(c["current"], float) and abs(rho - round(c["current"], 2)) < 1e-9 else ""
        req = lambda v: "불가능" if not np.isfinite(v) else f"{v * 100:.0f}%"
        rows.append([f"{rho:+.2f}{tag}", _pct(x["total"], 1), req(x["required_weight"]), _lvl(x["var99"], 1),
                     _pct(xl["bond_cond_return"], 1), _pct(xl["total"], 1), req(xl["required_weight"]), _lvl(xl["var99"], 1)])
    o.append(md_table(["상관", "제안: 전체 손익", "제안: 필요 채권 비중", "제안: 99% VaR",
                       "전부 장기: 채권 수익", "전부 장기: 전체 손익", "전부 장기: 필요 채권 비중", "전부 장기: 99% VaR"], rows))
    o.append("")
    o.append("필요 채권 비중은 주식 충격 하나만 놓고 조건부 손익이 한도와 같아지는 비중이다. 위 결합 시나리오 해와 기준이 달라 값이 다를 수 있다.")
    o.append("")

    if r.warnings:
        o.append("## 확인할 것")
        o.append("")
        o += [f"- {x}" for x in r.warnings]
        o.append("")
    o.append("---")
    o.append(DISCLAIMER)
    return "\n".join(o) + "\n"


def write_report(r: ReportData, out_dir: str | Path = "out") -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = f"rates_barbell_{r.as_of:%Y%m%d}{'_demo' if r.demo else ''}.md"
    path = out / name
    path.write_text(render_markdown(r), encoding="utf-8")
    return path
