"""Render an Analysis (or a what-if comparison) as a terminal summary and a markdown report (Korean)."""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import TRADING_DAYS
from .analysis import Analysis, WhatIf
from .config import CASH
from .var import METHOD_LABELS

DISCLAIMER = "이 리포트는 투자 권유가 아니라 계산 결과입니다."


@dataclass
class Section:
    title: str
    headers: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)   # free text shown under the table
    terminal: bool = True                            # include in the terminal summary
    terminal_rows: int | None = None                 # row cap in the terminal
    terminal_table: bool = True                      # False: only the lines go to the terminal


def pct(x: float, d: int = 1) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:.{d}f}%"


def num(x: float, d: int = 2) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{round(x, d) + 0.0:.{d}f}"   # + 0.0 turns -0.0 into 0.0


def pp(x: float, d: int = 2) -> str:
    """Signed change in percentage points."""
    if x is None or not np.isfinite(x):
        return "-"
    v = round(x * 100, d)
    return f"{0.0:.{d}f}%p" if v == 0 else f"{v:+.{d}f}%p"


def _lv(level: float) -> str:
    return f"{level * 100:g}%"


def _ago(days: int) -> str:
    months = round(days / 21)
    return f"{months}개월 전" if months >= 1 and abs(days - months * 21) <= 3 else f"{days}거래일 전"


# --------------------------------------------------------------------------- headline
def top_driver(a: Analysis) -> dict:
    h = a.holdings.sort_values("vol_pct", ascending=False)
    t = h.index[0]
    return {"ticker": t, "label": a.label(t), "weight": float(h.loc[t, "weight"]),
            "vol_pct": float(h.loc[t, "vol_pct"]), "es_pct": float(h.loc[t, "es_pct"])}


def best_trim(a: Analysis) -> dict | None:
    """The single 'move one step of this holding into cash' that lowers ES the most."""
    held = a.trim[a.weights > 0]
    if held.empty or held["d_es"].min() >= 0:
        return None
    t = held["d_es"].idxmin()
    row = held.loc[t]
    return {"ticker": t, "label": a.label(t), "step": float(row["step"]), "d_es": float(row["d_es"]),
            "d_vol": float(row["d_vol"]), "es": float(row["es"]), "vol": float(row["vol"])}


def _hist(a: Analysis, level: float) -> tuple[float, float]:
    row = a.var_table[(a.var_table.method == "historical") & (a.var_table.level == level)].iloc[0]
    return float(row["var"]), float(row["es"])


def headline(a: Analysis) -> list[str]:
    """Three lines for a phone screen: the top risk driver, VaR/ES in percent, the best single trim."""
    r = a.cfg.risk
    d = top_driver(a)
    top = max(r.levels)
    var_top, _ = _hist(a, top)
    out = [
        f"위험을 가장 많이 끄는 종목: {d['label']}. 비중 {pct(d['weight'])} 인데 변동성의 {pct(d['vol_pct'])}, "
        f"ES 의 {pct(d['es_pct'])} 를 차지",
        f"1일 VaR {_lv(top)} {pct(var_top, 2)}, ES {_lv(r.contribution_level)} {pct(a.es_total, 2)} (역사적, 손실률). "
        f"연 변동성 {pct(a.exposure['vol_portfolio'])}, 베타 {num(a.exposure['beta'])}",
    ]
    b = best_trim(a)
    if b:
        out.append(f"위험이 가장 많이 줄어드는 가정: {b['label']} {pct(b['step'], 0)}p 를 현금으로 옮기면 "
                   f"ES {pct(b['es'], 2)} → {pct(b['es'] + b['d_es'], 2)}, 연 변동성 {pp(b['d_vol'])}")
    else:
        out.append("어느 한 종목을 줄여도 ES 가 줄지 않는다 (계산상)")
    return out


# --------------------------------------------------------------------------- report sections
def build_sections(a: Analysis) -> list[Section]:
    cfg, r, e = a.cfg, a.cfg.risk, a.exposure
    out: list[Section] = []
    held = a.weights[a.weights > 0].index

    summary = headline(a)
    ch = (a.dynamic or {}).get("change")
    if ch and ch["riser_change"] > 0.005:
        summary.append(f"{_ago(ch['lookback'])}보다 위험 기여 비율이 가장 많이 오른 종목: {a.label(ch['riser'])} "
                       f"({pp(ch['riser_change'], 1)}). 비중은 그대로 두고 시장 움직임만 반영한 변화")
    out.append(Section("요약", lines=summary))

    out.append(Section("벤치마크 대비 노출과 집중도", ["지표", "값"], [
        ["베타", num(e["beta"])],
        ["상관계수", num(e["correlation"])],
        ["연 변동성 (포트폴리오 / 벤치마크)", f"{pct(e['vol_portfolio'])} / {pct(e['vol_benchmark'])}"],
        ["추적오차 (연)", pct(e["tracking_error"])],
        ["잔차 변동성 (베타 제거 후, 연)", pct(e["residual_vol"])],
        ["HHI / 유효 종목 수", f"{num(e['hhi'], 3)} / {num(e['effective_n'], 1)} (보유 {e['n_holdings']}종목)"],
        ["최대 1종목 / 상위 3종목 비중", f"{pct(e['top1_weight'])} / {pct(e['top3_weight'])}"],
    ]))

    h = a.holdings.loc[held].sort_values("vol_pct", ascending=False)
    step = pct(r.trim_step, 0) + "p"
    out.append(Section(
        "위험 기여도 (Euler 분해, 변동성 기여 큰 순)",
        ["종목", "비중", "베타", "변동성 기여", "변동성 기여 비율", f"ES {_lv(r.contribution_level)} 기여 비율",
         f"{step} 축소 시 ES", f"{step} 축소 시 변동성"],
        [[a.label(t), pct(x.weight), num(x.beta), pct(x.vol_contribution, 2), pct(x.vol_pct), pct(x.es_pct),
          pp(x.trim_d_es, 3), pp(x.trim_d_vol)] for t, x in h.iterrows()],
        lines=[f"합계: 연 변동성 {pct(a.model_vol, 2)} (Ledoit-Wolf 축소 공분산, 축소 강도 {num(a.shrinkage, 3)}), "
               f"1일 ES {_lv(r.contribution_level)} {pct(a.es_total, 2)}. 기여 비율의 합은 100%.",
               "비중보다 위험 기여 비율이 큰 종목이 위험을 실제로 끌고 가는 종목.",
               f"'축소 시' 열은 그 종목 {step} 를 팔아 현금으로 둘 때 포트폴리오 ES(1일)와 연 변동성이 얼마나 달라지는지 "
               "다시 계산한 값. 양수면 그 종목이 분산 효과를 내고 있다는 뜻."],
        terminal_rows=5,
    ))

    out.append(_cap_section(a))
    dyn = _dynamic_section(a)
    if dyn:
        out.append(dyn)
    if a.fx:
        out.append(_fx_section(a))
    if a.hedge:
        out += _hedge_sections(a)
    if a.drawdown:
        out += _drawdown_sections(a)

    if len(a.sectors) > 1 or "benchmark" in a.sectors:
        has_b = "benchmark" in a.sectors
        out.append(Section("섹터 비중", ["섹터", "포트폴리오"] + (["벤치마크", "차이"] if has_b else []),
                           [[s, pct(x.portfolio)] + ([pct(x.benchmark), f"{x.active * 100:+.1f}%p"] if has_b else [])
                            for s, x in a.sectors.iterrows()], terminal=False))

    reg = a.regression
    if reg is not None:
        rows = [[k, num(reg.betas[k]), num(reg.tstats[k]), num(reg.pvalues[k], 3),
                 pct(reg.factor_var_contrib[k] / reg.total_var)] for k in reg.betas.index]
        out.append(Section(
            "팩터 회귀 (포트폴리오 초과수익률)", ["팩터", "베타", "t (Newey-West)", "p", "분산 기여 비율"], rows,
            lines=[f"R² {num(reg.r2, 3)} · 체계적 분산 {pct(reg.systematic_share)} / 고유 분산 {pct(1 - reg.systematic_share)} "
                   f"· 알파 연 {pct(reg.alpha * TRADING_DAYS)} (t {num(reg.tstats['alpha'])}) · 관측 {reg.nobs}일, NW 시차 {reg.lags}"],
            terminal=False,
        ))
        hr = a.holdings_regression
        facs = list(reg.betas.index)
        out.append(Section("팩터 회귀 (종목별)", ["종목"] + [f"b_{k}" for k in facs] + ["R²", "고유 분산 비율"],
                           [[a.label(t)] + [num(x[f"b_{k}"]) for k in facs] + [num(x.r2, 2), pct(x.idio_share)]
                            for t, x in hr.loc[held].iterrows()], terminal=False))

    vt = a.var_table
    headers = ["방법"] + [f"{k} {_lv(lv)}" for lv in r.levels for k in ("VaR", "ES")]
    rows = []
    for m, g in vt.groupby("method", sort=False):
        g = g.set_index("level")
        rows.append([METHOD_LABELS[m]] + [pct(g.loc[lv, k], 2) for lv in r.levels for k in ("var", "es")])
    top = max(r.levels)
    hv = vt[(vt.method == "historical") & (vt.level == top)].iloc[0]
    lines = [f"1일 기준, 추정 창 {a.window}거래일. 역사적 VaR {_lv(top)} 의 {r.horizon_days}일 환산(√t, 독립·동일분포 가정): "
             f"{pct(hv['var'] * np.sqrt(r.horizon_days), 1)}",
             "수정 (CF·BPC): VaR 은 Cornish-Fisher 분위수, ES 는 Boudt-Peterson-Croux (2008) 수정 ES."]
    if a.value:
        lines.append(f"금액 환산 (평가액 {a.value:,.0f} {cfg.currency}): 역사적 1일 VaR {_lv(top)} {hv['var'] * a.value:,.0f}, "
                     f"ES {_lv(top)} {hv['es'] * a.value:,.0f}")
    out.append(Section("VaR / ES (손실률, 양수가 손실)", headers, rows, lines))

    if a.backtests:
        rows = []
        for b in a.backtests:
            verdict = "통과" if not b["failed"] else "기각: " + ", ".join(b["failed"])
            rows.append([METHOD_LABELS[b["method"]], f"{b['violations']} / {b['expected']:.1f}", num(b["pof_p"], 3),
                         num(b["ind_p"], 3), num(b["cc_p"], 3), num(b["z2"]), num(b["z2_p"], 3), verdict])
        n = a.backtests[0]["n"]
        out.append(Section(
            "백테스트 (표본 밖 1일 예측)",
            ["방법", "위반 실제/기대", "Kupiec p", "독립성 p", "조건부 p", "Z2", "Z2 p", f"판정 ({_lv(r.backtest_alpha)} 유의수준)"],
            rows,
            lines=[f"VaR {_lv(r.backtest_var_level)} 위반 검정과 ES {_lv(r.backtest_es_level)} Acerbi-Szekely Z2. "
                   f"롤링 창 {a.backtest_window}일, 검증 {n}일. 현재 비중을 과거에 그대로 적용한 가상 수익률 기준.",
                   "Z2 가 음수로 클수록 꼬리 손실을 과소 추정. 기각이 없다는 것은 틀렸다는 증거가 없다는 뜻이지 모형이 맞다는 뜻이 아님."],
        ))

    out += _stress_sections(a)

    out.append(Section("주의", lines=list(a.notes) + [
        "모든 수치는 현재 비중을 고정(매일 재조정)했다고 가정한 가상 포트폴리오 기준.",
        "과거 표본에서 추정한 값이며 앞으로의 손실 한도를 보장하지 않는다.",
        "'축소 시', '상한 맞추기', '헤지 규모' 는 가정을 넣어 다시 계산한 결과일 뿐 매수·매도 권유가 아니다.",
    ]))
    return out


def _cap_section(a: Analysis) -> Section:
    c, r = a.cap, a.cfg.risk
    title = f"위험 줄이기: 변동성 기여 비율 상한 {pct(c['cap'], 0)} 맞추기"
    lines = []
    b = best_trim(a)
    if b:
        lines.append(f"한 종목만 {pct(b['step'], 0)}p 줄인다면 ES 가 가장 많이 줄어드는 종목은 {b['label']} "
                     f"(ES {pp(b['d_es'], 3)}, 연 변동성 {pp(b['d_vol'])}).")
    if not c["feasible"]:
        n = int((a.weights > 0).sum())
        lines.append(f"보유 {n}종목으로는 상한 {pct(c['cap'], 0)} 를 맞출 수 없다 (기여 비율의 합이 100% 이므로 상한은 "
                     f"{pct(1 / n)} 이상이어야 한다).")
        return Section(title, lines=lines)
    if not c["needed"]:
        lines.append(f"모든 종목의 변동성 기여 비율이 이미 상한 {pct(c['cap'], 0)} 이하다 (최대 {pct(c['shares_before'].max())}).")
        return Section(title, lines=lines)
    changed = c["change"][c["change"] < -1e-9].sort_values()
    rows = [[a.label(t), pct(a.weights[t]), pct(c["weights"][t]), pp(c["change"][t], 1),
             f"{pct(c['shares_before'][t])} → {pct(c['shares_after'][t])}"] for t in changed.index]
    lines += [f"상한을 넘는 종목만 줄여 현금으로 두는 경로: 현금 {pp(c['cash_added'], 1)}, 연 변동성 {pct(c['vol_before'], 2)} → "
              f"{pct(c['vol_after'], 2)}, 1일 ES {_lv(r.contribution_level)} {pct(c['es_before'], 2)} → {pct(c['es_after'], 2)}.",
              "줄이기만 하는 한 가지 경로이고 변화가 가장 작은 해는 아니다. 다른 종목을 사서 맞추는 방법은 계산하지 않았다."]
    if not c["converged"]:
        lines.append("반복 계산이 상한에 닿지 못했다. 표의 비중은 참고용.")
    return Section(title, ["종목", "현재 비중", "조정 후", "변화", "변동성 기여 비율"], rows, lines)


def _dynamic_section(a: Analysis) -> Section | None:
    d = a.dynamic
    if not d:
        return None
    lines, headers, rows = [], [], []
    rc = d.get("rolling")
    if rc is not None and not rc["shares"].empty:
        sh = rc["shares"]
        cols = list(sh.columns)
        headers = ["종목"] + ["지금" if c == 0 else _ago(c) for c in cols] + (["변화"] if len(cols) > 1 else [])
        order = sh[cols[0]].sort_values(ascending=False).index
        for t in order:
            row = [a.label(t)] + [pct(sh.loc[t, c]) for c in cols]
            if len(cols) > 1:
                row.append(pp(sh.loc[t, cols[0]] - sh.loc[t, cols[1]], 1))
            rows.append(row)
        rows.append(["(연 변동성)"] + [pct(rc["vols"][c]) for c in cols] + ([pp(rc["vols"][cols[0]] - rc["vols"][cols[1]], 1)] if len(cols) > 1 else []))
        rows.append(["(베타)"] + [num(rc["betas"][c]) for c in cols] + ([f"{rc['betas'][cols[0]] - rc['betas'][cols[1]]:+.2f}"] if len(cols) > 1 else []))
        lines.append(f"변동성 기여 비율을 각 시점까지의 {rc['window']}거래일로 다시 계산. 비중은 모두 현재 비중이라 "
                     "차이는 시장(변동성·상관)이 바뀐 몫이다. '변화' 는 지금 − 가장 가까운 과거 시점.")
    ch = d.get("change")
    if ch:
        lines.append(f"{_ago(ch['lookback'])} 대비 가장 많이 오른 종목 {a.label(ch['riser'])} {pp(ch['riser_change'], 1)}, "
                     f"가장 많이 내린 종목 {a.label(ch['faller'])} {pp(ch['faller_change'], 1)}.")
    b = d.get("beta")
    if b:
        past = ", ".join(f"{_ago(lb)} {num(v)}" for lb, v in b["past"].items())
        lines.append(f"롤링 베타 ({b['window']}거래일): 지금 {num(b['now'])}" + (f" · {past}" if past else "")
                     + f" · 최근 1년 범위 {num(b['min_1y'])} ~ {num(b['max_1y'])}.")
    mdl = d.get("models")
    if mdl:
        v = mdl["vols"]
        lines.append(f"공분산 추정별 연 변동성: 정적 Ledoit-Wolf {pct(v['lw'])} · EWMA(λ={mdl['lambda']:g}) {pct(v['ewma'])} · "
                     f"EWMA 변동성 + EWMA 상관(λ={mdl['lambda_corr']:g}) {pct(v['ewma_corr'])}.")
        if mdl["material"]:
            lines += [f"추정 방식 간 차이가 크다: {s}." for s in mdl["reasons"]]
            lines.append("EWMA 는 최근 한두 달에 무게를 둔다. 정적 추정과 다르면 최근 시장이 추정 창 평균과 다르다는 뜻이고, "
                         "어느 쪽이 맞다고 단정할 수 없다.")
        else:
            lines.append("세 추정이 설정한 기준 안에서 일치한다.")
    if "weekly_ratio" in d:
        lines.append(f"주간(5거래일) 수익률로 잰 연 변동성 {pct(d['weekly_vol'])} (일간 기준의 {num(d['weekly_ratio'])}배).")
    return Section("최근 변화: 롤링 베타와 위험 기여", headers, rows, lines, terminal_table=False)


def _fx_section(a: Analysis) -> Section:
    f, cfg = a.fx, a.cfg
    tab = f["table"]
    rows = [[name, pct(x.exposure), pct(x.standalone_vol), pct(x.vol_contribution, 2), pct(x.vol_pct), pct(x.es_pct)]
            for name, x in tab.iterrows()]
    lines = [f"{cfg.currency} 가 아닌 통화로 가격이 매겨진 종목 비중 {pct(f['foreign_weight'])} ({', '.join(f['currencies'])}). "
             "수익률을 현지통화 수익률 + 환율 수익률 + 둘의 곱으로 나눠 Euler 분해했다. 합은 표본 변동성·ES 와 일치.",
             f"연 변동성: 환노출 그대로 {pct(f['total_vol'], 2)} · 환율 변동을 0 으로 둔 경우(완전 환헤지, 비용 무시) {pct(f['hedged_vol'], 2)}. "
             f"현지통화 자산 수익률과 환율 수익률의 상관 {num(f['corr_local_fx'])}."]
    if f["fx_vol_pct"] < 0:
        lines.append("환율 기여가 음수다: 이 표본에서는 환노출이 포트폴리오 변동성을 줄이는 쪽으로 움직였다. "
                     "과거 상관에 기댄 결과이고 상관이 바뀌면 부호도 바뀐다.")
    hold = f["holdings"]
    if len(hold):
        lines.append("종목별 (현지통화 몫 / 환율 몫, 연 변동성 기여): " + "; ".join(
            f"{a.label(t)} {pct(x.local_vol_contribution, 2)} / {pct(x.fx_vol_contribution, 2)}" for t, x in hold.iterrows()))
    return Section("환위험 분해", ["원천", "노출 비중", "단독 연 변동성", "변동성 기여", "변동성 기여 비율",
                             f"ES {_lv(f['level'])} 기여 비율"], rows, lines)


def _hedge_sections(a: Analysis) -> list[Section]:
    h = a.hedge
    pos = h["position"]
    action = "매수" if pos > 0 else "매도(공매도·선물 매도에 해당)"
    lines = [
        f"헤지 수단: {h['label']}. 최소분산 헤지 비율 {num(abs(pos), 3)} (표준오차 {num(h['se'], 3)}, 95% 구간 "
        f"{num(min(abs(h['ci95'][0]), abs(h['ci95'][1])), 3)} ~ {num(max(abs(h['ci95'][0]), abs(h['ci95'][1])), 3)}): "
        f"포트폴리오 평가액 100 당 {num(abs(pos) * 100, 1)} 만큼 {action}. 추정 {h['nobs']}거래일, Newey-West 시차 {h['lags']}.",
        f"헤지 효과(분산 감소율): 표본 내 {pct(h['effectiveness'])}"
        + (f", 표본 밖 {pct(h['oos']['effectiveness'])} (직전 {h['oos']['est_window']}일로 추정해 {h['oos']['rebalance']}일마다 갱신, "
           f"{h['oos']['n_oos']}일 검증, 비율 범위 {num(min(abs(h['oos']['position_min']), abs(h['oos']['position_max'])), 2)} ~ "
           f"{num(max(abs(h['oos']['position_min']), abs(h['oos']['position_max'])), 2)})"
           if h["oos"] else ", 표본 밖 검증은 표본이 짧아 생략") + ".",
        f"헤지 후 남는 위험: 연 변동성 {pct(h['unhedged_vol'])} → {pct(h['residual_vol'])}, 베타 {num(h['beta_before'])} → "
        f"{num(h['beta_after'])}, 1일 ES {_lv(h['level'])} {pct(h['es_before'], 2)} → {pct(h['es_after'], 2)}. "
        "남는 몫은 종목 고유 위험이라 지수 헤지로는 없어지지 않는다.",
    ]
    cl = h.get("cash_limited")
    if cl is not None and cl["fraction"] < 0.999:
        lines.append(f"지금 현금 {pct(h['cash'])} 만으로 살 수 있는 규모는 전체 헤지의 {pct(cl['fraction'], 0)}: "
                     f"분산 감소 {pct(cl['variance_reduction'])}, 연 변동성 {pct(cl['vol'])}. 그 이상은 보유 종목을 팔아야 한다 "
                     "(whatif 명령으로 계산).")
    if "tracking_beta" in h:
        lines.append(f"헤지 수단 자체의 벤치마크 베타 {num(h['tracking_beta'])}.")
    if h["kind"] == "index":
        lines.append("지수 자체는 살 수도 팔 수도 없다. -1배 인버스 ETF 로 대신한다면 같은 크기만큼 매수하는 것이 출발점이고, "
                     "거기에 일일 재설정 오차가 더해진다 (마크다운 리포트의 보유기간 오차 표). 설정 파일의 hedge 블록에 실제 수단을 적으면 그 시세로 계산한다.")
    part = h["partial"]
    rows = [[pct(x.fraction, 0), num(abs(x.position) * 100, 1), pct(x.variance_reduction), pct(x.vol)] for _, x in part.iterrows()]
    lines.append("부분 헤지: 절반만 걸어도 분산 감소의 3/4 을 얻는다 (감소율 = R²·(2x − x²)).")
    out = [Section("헤지 규모 (최소분산 헤지)", ["헤지 비율 (전체 대비)", "평가액 100 당 규모", "분산 감소", "연 변동성"],
                   rows, lines, terminal_table=False)]
    d = h["drift"]
    lev = h["drift_leverage"]
    kind = "설정한 인버스 ETF" if h["kind"] == "inverse_etf" else "같은 지수를 따르는 가상의 -1배 일일 재설정 ETF"
    out.append(Section(
        f"일일 재설정 ETF 의 보유기간 오차 ({lev:g}배)",
        ["보유 거래일", "평균", "5%", "중앙값", "95%", "음수일 확률", "지수 ±2% 이내일 때 평균", "이론 변동성 감쇠"],
        [[str(int(x.horizon)), pp(x["mean"]), pp(x.q05), pp(x["median"]), pp(x.q95), pct(x.prob_negative, 0),
          pp(x.flat_mean), pp(x.theory_decay)] for _, x in d.iterrows()],
        lines=[f"{kind}를 H 일 들고 있을 때 수익률에서 '지수 H 일 수익률 × {lev:g}' 를 뺀 값. 벤치마크 일간 수익률의 "
               f"정상 부트스트랩 {int(h['drift_simulations'])}경로.",
               "지수가 제자리로 돌아오는 구간에서는 손해(변동성 감쇠), 한 방향으로 크게 가면 이득이 난다. 어느 쪽이든 "
               "처음 맞춘 헤지 비율이 그대로 유지되지 않는다는 뜻이다. 지수가 내리면 인버스 평가액이 불어 과잉 헤지, 오르면 과소 헤지가 된다.",
               f"이론 감쇠는 exp(-(L²-L)σ²T/2) - 1, 벤치마크 표본 연 변동성 {pct(h['index_vol'])} 기준 (Avellaneda & Zhang 2010). "
               "보수, 선물 롤오버 비용, 괴리율은 넣지 않았다."],
        terminal=False,
    ))
    return out


def _drawdown_sections(a: Analysis) -> list[Section]:
    d = a.drawdown
    bs = d["bootstrap"]
    rows = [
        ["표본 최대낙폭 (포트폴리오 / 벤치마크)", f"{pct(d['max_drawdown'])} / {pct(d['benchmark_max_drawdown'])}"],
        ["최대낙폭 구간", f"{d['peak_date']:%Y-%m-%d} ~ {d['trough_date']:%Y-%m-%d} ({d['days_to_trough']}거래일)"],
        ["현재 낙폭 (표본 내 고점 대비)", pct(d["current_drawdown"])],
        [f"CDaR {_lv(d['cdar_level'])} (포트폴리오 / 벤치마크)", f"{pct(d['cdar'])} / {pct(d['cdar_benchmark'])}"],
        ["평균 낙폭", pct(d["average_drawdown"])],
        [f"{bs['horizon']}일 최대낙폭 중앙값 (부트스트랩)", pct(bs["median"])],
        [f"{bs['horizon']}일 최대낙폭 75% / 95% / 99%", f"{pct(bs['q75'])} / {pct(bs['q95'])} / {pct(bs['q99'])}"],
        ["최대낙폭이 10% / 20% / 30% 를 넘을 확률", f"{pct(bs['prob_over_10'], 0)} / {pct(bs['prob_over_20'], 0)} / {pct(bs['prob_over_30'], 0)}"],
    ]
    lines = [f"현재 비중을 전체 표본 {d['n_obs']}거래일에 적용한 가상 경로 기준. CDaR 은 낙폭이 가장 깊었던 날 "
             f"{pct(1 - d['cdar_level'], 0)} 의 평균 낙폭 (Chekhlov, Uryasev & Zabarankin 2005).",
             f"부트스트랩: 평균 블록 {bs['block']:g}일 정상 부트스트랩 {bs['n_sim']}경로. 앞으로도 표본과 같은 분포라고 가정한 값이다. "
             "표본에 큰 하락장이 없으면 낮게 나온다."]
    out = [Section("낙폭 위험", ["지표", "값"], rows, lines)]
    c = d["contributions"].sort_values("pct", ascending=False)
    out.append(Section(
        f"CDaR {_lv(d['cdar_level'])} 기여도", ["종목", "비중", "CDaR 기여", "기여 비율"],
        [[a.label(t), pct(x.weight), pct(x.component, 2), pct(x.pct)] for t, x in c.iterrows()],
        lines=[f"복리를 쓰지 않은 누적수익률 기준 CDaR {pct(d['cdar_uncompounded'])} 을 종목별로 나눈 값 (이 정의에서만 합이 정확히 맞는다). "
               "깊은 낙폭 구간에서 어느 종목이 포트폴리오를 끌어내렸는지를 본다."],
        terminal=False,
    ))
    return out


def _stress_sections(a: Analysis) -> list[Section]:
    out = []
    wrows = []
    for w in a.stress_windows:
        if w.get("status") != "ok":
            wrows.append([w["name"], "-", "표본에 없음", "-", "-", "-"])
            continue
        wrows.append([w["name"], f"{w['start']:%Y-%m-%d} ~ {w['end']:%Y-%m-%d}", pct(w["portfolio_return"]),
                      pct(w["benchmark_return"]), pct(-w["max_drawdown"]),
                      f"{a.label(w['worst_holding'])} {pct(w['worst_holding_return'])}"
                      + ("" if w["coverage"] > 0.999 else f" (실데이터 비중 {pct(w['coverage'], 0)})")])
    if wrows:
        out.append(Section("스트레스: 과거 구간 재현 (현재 비중 적용)",
                           ["시나리오", "구간", "포트폴리오", "벤치마크", "구간 내 최대 낙폭", "최악 종목"], wrows))
    if a.stress_shocks:
        out.append(Section(
            "스트레스: 팩터 충격", ["시나리오", "충격", "포트폴리오 손익"],
            [[s["name"] + (" (전파)" if s["propagate"] else ""),
              ", ".join(f"{k} {v * 100:+.1f}%" for k, v in s["factor_moves"].items() if abs(v) > 1e-12),
              pct(s["portfolio_return"])] for s in a.stress_shocks],
            lines=["팩터 베타 × 충격의 합. 종목 고유 충격은 0 으로 두므로 집중 포트폴리오에서는 실제 손실을 낮게 잡는다."],
        ))
    return out


# --------------------------------------------------------------------------- what-if sections
def whatif_metrics(a: Analysis) -> list[tuple[str, float, str]]:
    """(label, value, kind) rows compared before/after; kind picks the formatting."""
    r, e = a.cfg.risk, a.exposure
    rows: list[tuple[str, float, str]] = [
        ("연 변동성 (표본)", e["vol_portfolio"], "pct"),
        ("연 변동성 (축소 공분산)", a.model_vol, "pct"),
        ("베타", e["beta"], "num"),
        ("추적오차 (연)", e["tracking_error"], "pct"),
    ]
    for lv in r.levels:
        v, es = _hist(a, lv)
        rows += [(f"1일 VaR {_lv(lv)} (역사적)", v, "pct2"), (f"1일 ES {_lv(lv)} (역사적)", es, "pct2")]
    fhs = a.var_table[(a.var_table.method == "fhs") & (a.var_table.level == max(r.levels))].iloc[0]
    rows += [
        (f"1일 VaR {_lv(max(r.levels))} (FHS)", float(fhs["var"]), "pct2"),
        ("HHI", e["hhi"], "num3"), ("유효 종목 수", e["effective_n"], "num1"),
        ("최대 1종목 비중", e["top1_weight"], "pct"),
        ("최대 변동성 기여 비율", float(a.holdings["vol_pct"].max()), "pct"),
        ("현금 비중", a.cash, "pct"),
    ]
    if a.drawdown:
        d = a.drawdown
        rows += [("표본 최대낙폭", d["max_drawdown"], "pct"), (f"CDaR {_lv(d['cdar_level'])}", d["cdar"], "pct"),
                 (f"{d['bootstrap']['horizon']}일 최대낙폭 중앙값", d["bootstrap"]["median"], "pct"),
                 (f"{d['bootstrap']['horizon']}일 최대낙폭 95%", d["bootstrap"]["q95"], "pct")]
    if a.fx:
        rows.append(("환율의 변동성 기여 비율", a.fx["fx_vol_pct"], "pct"))
    return rows


def _fmt(value: float, kind: str) -> tuple[str, str]:
    """(value text, formatter name for the change)."""
    return {"pct": (pct(value), "pp"), "pct2": (pct(value, 2), "pp"), "num": (num(value), "n2"),
            "num3": (num(value, 3), "n3"), "num1": (num(value, 1), "n1")}[kind]


def _chg(delta: float, how: str) -> str:
    if how == "pp":
        return pp(delta)
    return f"{delta:+.{int(how[1])}f}"


def whatif_headline(w: WhatIf) -> list[str]:
    b, a = w.before, w.after
    r = b.cfg.risk
    trades = ", ".join(f"{a.label(t['ticker']) if t['ticker'] != CASH else '현금'} {pp(t['change'], 1)}"
                       for t in w.trades if abs(t["change"]) > 1e-9)
    d0, d1 = top_driver(b), top_driver(a)
    return [
        f"가정: {trades}",
        f"연 변동성 {pct(b.exposure['vol_portfolio'])} → {pct(a.exposure['vol_portfolio'])}, 1일 ES {_lv(r.contribution_level)} "
        f"{pct(b.es_total, 2)} → {pct(a.es_total, 2)}, 베타 {num(b.exposure['beta'])} → {num(a.exposure['beta'])}",
        f"최대 위험 종목: {d0['label']} {pct(d0['vol_pct'])} → {d1['label']} {pct(d1['vol_pct'])} (변동성 기여 비율)",
    ]


def build_whatif_sections(w: WhatIf) -> list[Section]:
    b, a = w.before, w.after
    r = b.cfg.risk
    out = [Section("요약", lines=whatif_headline(w))]
    out.append(Section("가정한 거래 (비중은 현재 평가액 대비)", ["종목", "거래 전", "거래 후", "변화"],
                       [[a.label(t["ticker"]) if t["ticker"] != CASH else "현금", pct(t["before"]), pct(t["after"]),
                         pp(t["change"], 1)] for t in w.trades]))
    rows = []
    for (name, v0, kind), (_, v1, _) in zip(whatif_metrics(b), whatif_metrics(a)):
        s0, how = _fmt(v0, kind)
        rows.append([name, s0, _fmt(v1, kind)[0], _chg(v1 - v0, how)])
    out.append(Section("포트폴리오 지표", ["지표", "거래 전", "거래 후", "변화"], rows))

    tickers = [t for t in a.weights.index if a.weights[t] > 0 or b.weights[t] > 0]
    tickers.sort(key=lambda t: -max(a.holdings.loc[t, "vol_pct"], b.holdings.loc[t, "vol_pct"]))
    out.append(Section(
        "종목별 위험 기여 (거래 전 → 거래 후)", ["종목", "비중", "변동성 기여 비율", f"ES {_lv(r.contribution_level)} 기여 비율"],
        [[a.label(t), f"{pct(b.weights[t])} → {pct(a.weights[t])}",
          f"{pct(b.holdings.loc[t, 'vol_pct'])} → {pct(a.holdings.loc[t, 'vol_pct'])}",
          f"{pct(b.holdings.loc[t, 'es_pct'])} → {pct(a.holdings.loc[t, 'es_pct'])}"] for t in tickers],
        terminal_rows=8,
    ))
    srows = []
    for s0, s1 in zip(b.stress_windows, a.stress_windows):
        if s0.get("status") != "ok" or s1.get("status") != "ok":
            srows.append([s0["name"], "표본에 없음", "-", "-"])
            continue
        srows.append([s0["name"], pct(s0["portfolio_return"]), pct(s1["portfolio_return"]),
                      pp(s1["portfolio_return"] - s0["portfolio_return"], 1)])
    for s0, s1 in zip(b.stress_shocks, a.stress_shocks):
        srows.append([s0["name"] + (" (전파)" if s0["propagate"] else ""), pct(s0["portfolio_return"]),
                      pct(s1["portfolio_return"]), pp(s1["portfolio_return"] - s0["portfolio_return"], 1)])
    if srows:
        out.append(Section("스트레스 손익", ["시나리오", "거래 전", "거래 후", "변화"], srows))
    if a.hedge and b.hedge:
        out.append(Section("헤지 규모", lines=[
            f"{a.hedge['label']} 최소분산 헤지 비율 {num(abs(b.hedge['position']), 3)} → {num(abs(a.hedge['position']), 3)}, "
            f"헤지 후 연 변동성 {pct(b.hedge['residual_vol'])} → {pct(a.hedge['residual_vol'])}."]))
    out.append(Section("주의", lines=w.notes + list(a.notes) + [
        "위 주의 문구에 든 수치는 거래 후 포트폴리오 기준이다.",
        "가정을 넣어 다시 계산한 결과일 뿐 매수·매도 권유가 아니다.",
    ]))
    return out


# --------------------------------------------------------------------------- rendering
def _width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def _pad(s: str, w: int) -> str:
    return s + " " * (w - _width(s))


def header_lines(a: Analysis) -> list[str]:
    cfg = a.cfg
    src = {"synthetic": "합성 데이터 (실제 시세 아님)", "yahoo": "Yahoo Finance", "fdr": "FinanceDataReader", "csv": "CSV"}
    n = int((a.weights > 0).sum())
    return [
        f"기준일: {a.as_of:%Y-%m-%d} · 데이터: {src.get(cfg.data.source, cfg.data.source)}",
        f"표본: {a.sample_start:%Y-%m-%d} ~ {a.as_of:%Y-%m-%d} ({a.n_obs}거래일), 추정 창: 최근 {a.window}거래일",
        f"벤치마크: {a.bench_label or cfg.benchmark} · 보유 {n}종목" + (f" + 현금 {pct(a.cash)}" if a.cash > 0 else ""),
    ]


def _markdown(title: str, head: list[str], sections: list[Section]) -> str:
    out = [f"# {title}", "", f"> {DISCLAIMER}", ""]
    out += [f"- {ln}" for ln in head] + [""]
    for s in sections:
        out += [f"## {s.title}", ""]
        if s.rows:
            out.append("| " + " | ".join(s.headers) + " |")
            out.append("|" + "|".join(["---"] + ["---:"] * (len(s.headers) - 1)) + "|")
            out += ["| " + " | ".join(row) + " |" for row in s.rows]
            out.append("")
        out += [f"- {ln}" for ln in s.lines]
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def _terminal(title: str, head: list[str], sections: list[Section]) -> str:
    out = ["=" * 72, title, "=" * 72, *head]
    for s in sections:
        if not s.terminal:
            continue
        out += ["", f"[{s.title}]"]
        rows = (s.rows[: s.terminal_rows] if s.terminal_rows else s.rows) if s.terminal_table else []
        if rows:
            table = [s.headers, *rows]
            widths = [max(_width(r[i]) for r in table) for i in range(len(s.headers))]
            for j, row in enumerate(table):
                out.append("  " + "  ".join(_pad(c, w) for c, w in zip(row, widths)).rstrip())
                if j == 0:
                    out.append("  " + "  ".join("-" * w for w in widths))
            if len(rows) < len(s.rows):
                out.append(f"  ... 외 {len(s.rows) - len(rows)}행 (전체는 마크다운 리포트)")
        elif s.rows:
            out.append("  (표는 마크다운 리포트에 있다)")
        out += [f"  * {ln}" for ln in s.lines]
    out += ["", DISCLAIMER]
    return "\n".join(out)


REPORT_TITLE = "포트폴리오 위험 귀속 리포트"
WHATIF_TITLE = "가정 거래 전·후 위험 비교 (what-if)"


def render_markdown(a: Analysis) -> str:
    return _markdown(REPORT_TITLE, header_lines(a), build_sections(a))


def render_terminal(a: Analysis) -> str:
    return _terminal(REPORT_TITLE, header_lines(a), build_sections(a))


def render_whatif_markdown(w: WhatIf) -> str:
    return _markdown(WHATIF_TITLE, header_lines(w.before), build_whatif_sections(w))


def render_whatif_terminal(w: WhatIf) -> str:
    return _terminal(WHATIF_TITLE, header_lines(w.before), build_whatif_sections(w))


def _write(text: str, out_dir: str | Path, name: str) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    path.write_text(text, encoding="utf-8")
    return path


def write_markdown(a: Analysis, out_dir: str | Path = "out") -> Path:
    return _write(render_markdown(a), out_dir, f"risk_report_{a.as_of:%Y%m%d}.md")


def write_whatif_markdown(w: WhatIf, out_dir: str | Path = "out") -> Path:
    return _write(render_whatif_markdown(w), out_dir, f"whatif_{w.before.as_of:%Y%m%d}.md")
