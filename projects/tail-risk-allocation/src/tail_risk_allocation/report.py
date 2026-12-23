"""Markdown report and terminal summary (Korean)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import Analysis
from .dependence import mean_offdiag

DISCLAIMER = "이 리포트는 투자 권유가 아니라 계산 결과다."

REGIME_KO = {"calm": "평온", "elevated": "상승", "stress": "스트레스", "all": "전체"}
METHOD_KO = {
    "tail_risk_budget": "꼬리위험 예산 (ES 기여도)",
    "min_cvar": "최소 CVaR (LP)",
    "equal_weight": "동일가중",
    "60_40": "60/40",
    "erc_vol": "변동성 ERC",
}
BT_KO = {
    "normal": "정규분포",
    "historical": "역사적 시뮬레이션",
    "evt": "EVT (비조건부)",
    "cond_normal": "EWMA + 정규",
    "cond_evt": "EWMA + EVT (조건부)",
    "regime_evt": "국면별 EVT",
}


# --------------------------------------------------------------------------- #
# formatting helpers
# --------------------------------------------------------------------------- #
def pct(x: float, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    if np.isinf(x):
        return "∞"
    return f"{100.0 * x:.{digits}f}%"


def pct_ci(x: float, lo: float, hi: float, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{pct(x, digits)} [{pct(lo, digits)}, {pct(hi, digits)}]"


def num_ci(x: float, lo: float, hi: float, digits: int = 2) -> str:
    return f"{x:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def pval(p: float) -> str:
    if p is None or np.isnan(p):
        return "-"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def regime_ko(name: str) -> str:
    return f"{REGIME_KO[name]}({name})" if name in REGIME_KO else name


def md_table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _level_label(q: float) -> str:
    return f"{100 * q:g}%"


# --------------------------------------------------------------------------- #
# sections
# --------------------------------------------------------------------------- #
def _header(a: Analysis) -> list[str]:
    dc = a.config["data"]
    src = "합성 데이터(--demo, 실제 시장 데이터 아님)" if a.demo else f"{dc['source']}"
    r = a.returns
    return [
        f"# 꼬리위험 배분 리포트 ({a.asof:%Y-%m-%d} 기준)",
        "",
        f"> {DISCLAIMER}",
        "",
        f"- 데이터: {src}",
        f"- 표본: {r.index[0]:%Y-%m-%d} ~ {r.index[-1]:%Y-%m-%d}, {len(r)}영업일, 자산 {len(r.columns)}개 "
        f"({', '.join(r.columns)})",
        "- 수익률은 일별 로그수익률, VaR·ES는 1일 손실률(양수 = 손실)이다.",
        "",
    ]


def _regime_section(a: Analysis) -> list[str]:
    info = a.regime_info
    names = a.regimes.names
    cuts = info["cuts"]
    qs = a.regimes.quantiles
    bands = []
    for i, name in enumerate(names):
        lo = "-" if i == 0 else f"{cuts[i - 1]:.1f}"
        hi = "-" if i == len(names) - 1 else f"{cuts[i]:.1f}"
        share = info["counts"][name] / max(info["counts"].sum(), 1)
        mark = " (현재)" if name == info["current"] else ""
        bands.append([regime_ko(name) + mark, lo, hi, str(int(info["counts"][name])), pct(share, 1)])
    return [
        "## 1. 현재 불확실성 국면",
        "",
        f"- 현재 국면: **{regime_ko(info['current'])}**, 이 국면이 {info['run_length']}영업일째 이어지는 중",
        f"- 불확실성 지수({info['series']}): 최근 원자료 {info['epu_last']:.1f} ({info['epu_last_date']:%Y-%m-%d}), "
        f"국면 판정에 쓴 값 {info['smoothed']:.1f} (평활·시차 적용), 표본 내 백분위 {pct(info['percentile'], 0)}",
        f"- 국면 경계: 판정값의 표본 분위수 {', '.join(_level_label(q) for q in qs)} "
        "(전체 표본으로 정한 경계다. 한계 절 참고)",
        "",
        md_table(["국면", "하한", "상한", "일수", "비중"], bands),
        "",
    ]


def _asset_section(a: Analysis) -> list[str]:
    levels = [float(q) for q in a.config["evt"]["levels"]]
    ci = a.config["evt"]["ci_level"]
    out = [
        "## 2. 자산별 꼬리 추정 (국면별)",
        "",
        f"임계값은 전체 표본에서 하나를 정하고, 국면마다 초과확률과 GPD 모수(ξ, β)를 따로 추정했다. "
        f"대괄호는 {_level_label(ci)} 프로파일 가능도 구간이다. "
        "ξ가 클수록 꼬리가 두껍다. `*`는 초과 관측이 부족해 전체 표본 모수를 빌려 쓴 국면이다.",
        "",
    ]
    for name, at in a.assets.items():
        fit = at.tails.pooled
        out += [
            f"### {name}",
            "",
            f"임계값: 손실률 {pct(at.choice.threshold)} (분위수 {_level_label(at.choice.quantile)}, "
            f"선택 방식 {at.choice.method}), 초과 {fit.n_exc}개, "
            f"극단지수(runs, r=1) {fit.extremal_index:.2f}",
            "",
        ]
        header = ["국면", "일수", "초과수", "ξ"]
        for q in levels:
            header += [f"VaR {_level_label(q)}", f"ES {_level_label(q)}"]
        rows = []
        for reg, row in at.table.iterrows():
            star = "*" if row.get("pooled_params") else ""
            cur = " (현재)" if reg == a.regime_info["current"] else ""
            cells = [regime_ko(str(reg)) + star + cur, str(int(row["n"])), str(int(row["n_exc"])),
                     num_ci(row["xi"], row["xi_lo"], row["xi_hi"])]
            for q in levels:
                if f"VaR_{q}" in row and not pd.isna(row[f"VaR_{q}"]):
                    cells.append(pct_ci(row[f"VaR_{q}"], row[f"VaR_{q}_lo"], row[f"VaR_{q}_hi"]))
                    cells.append(pct_ci(row[f"ES_{q}"], row[f"ES_{q}_lo"], row[f"ES_{q}_hi"]))
                else:
                    cells += ["-", "-"]
            rows.append(cells)
        out += [md_table(header, rows), ""]
    return out


def _stat(t) -> str:
    """LR statistic with its degrees of freedom, or a note when fewer than two regimes had their own fit."""
    if t.df == 0 or np.isnan(t.stat):
        return "검정 불가"
    return f"{t.stat:.1f} (df {t.df})"


def _test_section(a: Analysis) -> list[str]:
    out = [
        "## 3. 국면 간 차이 검정",
        "",
        "귀무가설은 '국면이 달라도 꼬리가 같다'이다. LR(ξ, β)는 두 모수가 모두 같다는 가설, "
        "LR(ξ)는 형상모수만 같다는 가설, 초과확률은 임계값을 넘는 빈도가 같다는 가설이다. "
        "p(부트)는 모수적 부트스트랩 p값이다. 자체 추정이 가능한 국면이 둘 미만이면 '검정 불가'로 표시한다.",
        "",
    ]
    rows = []
    for name, at in a.assets.items():
        joint, shape, rate = at.tests
        rows.append([name, _stat(joint), pval(joint.pvalue), pval(joint.pvalue_boot),
                     _stat(shape), pval(shape.pvalue), _stat(rate), pval(rate.pvalue)])
    out += [md_table(["자산", "LR(ξ, β)", "p(χ²)", "p(부트)", "LR(ξ)", "p(χ²)", "초과확률 χ²", "p"], rows), ""]
    return out


def _conditional_section(a: Analysis) -> list[str]:
    levels = [float(q) for q in a.config["evt"]["levels"]]
    model = a.config["evt"]["vol_model"].upper()
    out = [
        "## 4. 오늘 변동성 기준 1일 VaR·ES (조건부 EVT)",
        "",
        f"{model} 변동성 필터로 표준화한 잔차에 GPD를 맞추고, 다음 영업일 변동성 예측치를 곱했다 "
        "(McNeil & Frey 2000 방식). 2절은 '이런 국면의 평균적인 하루', 이 표는 '지금 변동성에서의 내일'이다.",
        "",
    ]
    header = ["자산", "다음 날 변동성(연율)", "잔차 ξ"]
    for q in levels:
        header += [f"VaR {_level_label(q)}", f"ES {_level_label(q)}"]
    rows = []
    for name, at in a.assets.items():
        cells = [name, pct(at.sigma_next * np.sqrt(252.0), 1), f"{at.cond_xi:.2f}"]
        for q in levels:
            cells += [pct(at.conditional.loc[q, "VaR"]), pct(at.conditional.loc[q, "ES"])]
        rows.append(cells)
    out += [md_table(header, rows), ""]
    return out


def _tree_section(a: Analysis) -> list[str]:
    tc = a.config["tree"]
    out = [
        "## 5. 트리가 찾은 분할 (국면 경계를 데이터에 맡겼을 때)",
        "",
        f"임계값 초과분의 GPD 가능도 증가가 가장 큰 공변량 분할점을 찾는다. 공변량은 평활 로그 불확실성 지수"
        f"(log_epu)와 그 {tc['change_days']}일 변화(d_log_epu), 정지 기준은 {tc['criterion']}, "
        f"자식 노드 최소 초과수 {tc['min_exceedances']}개다. LR은 가장 좋은 분할의 가능도비 통계량이고, "
        "분할점을 탐색해서 얻은 값이라 χ² 분포로 읽으면 안 된다. 1절의 분위수 경계와 비교해서 본다.",
        "",
    ]
    rows = []
    for r in a.tree.itertuples():
        if r.variable is None or (isinstance(r.variable, float) and np.isnan(r.variable)):
            rows.append([r.asset, "분할 없음", "-", "-", f"{r.lr_stat:.1f}", r.leaves])
        else:
            level = f"{r.epu_level:.1f} (분위수 {pct(r.quantile, 0)})" if not np.isnan(r.epu_level) else "-"
            rows.append([r.asset, r.variable, f"{r.split:.3f}", level, f"{r.lr_stat:.1f}", r.leaves])
    out += [md_table(["자산", "첫 분할 변수", "분할점", "지수 수준 환산", "최대 LR", "잎 노드"], rows), ""]
    return out


def _dependence_section(a: Analysis) -> list[str]:
    q = float(a.config["dependence"]["level"])
    out = [
        "## 6. 꼬리 의존성 (국면별)",
        "",
        f"손실 상위 {pct(1 - q, 0)} 구간에서 두 자산이 함께 들어갈 조건부 확률의 추정치다. "
        f"독립이면 약 {1 - q:.2f}가 나온다.",
        "",
    ]
    names = [n for n in a.regimes.names if n in a.dependence]
    if not names:
        return out + ["국면별 표본이 부족해 계산하지 않았다.", ""]
    out += [md_table(["국면", "쌍 평균"], [[regime_ko(n), f"{mean_offdiag(a.dependence[n]):.2f}"] for n in names]), ""]
    assets = list(a.returns.columns)
    pairs = [(x, y) for i, x in enumerate(assets) for y in assets[i + 1:]]
    rows = [[f"{x} - {y}"] + [f"{a.dependence[n].loc[x, y]:.2f}" for n in names] for x, y in pairs]
    out += [md_table(["자산 쌍"] + [regime_ko(n) for n in names], rows), ""]
    return out


def _weights_rows(tab: pd.DataFrame, assets: list[str]) -> list[list[str]]:
    rows = []
    for method, r in tab.iterrows():
        rows.append([METHOD_KO.get(str(method), str(method))] + [pct(r[x], 1) for x in assets]
                    + [pct(r["vol"] * np.sqrt(252.0), 1), pct(r["VaR"]), pct(r["ES"]), pct(r["max_ES_share"], 0)])
    return rows


def _weights_section(a: Analysis) -> list[str]:
    ac = a.config["allocation"]
    q = float(ac["level"])
    assets = list(a.returns.columns)
    header = ["방법"] + assets + ["변동성(연율)", f"VaR {_level_label(q)}", f"ES {_level_label(q)}", "최대 ES 기여 비중"]
    out = [
        "## 7. 비중",
        "",
        f"시나리오: 변동성 필터({a.config['scenarios']['vol_model']}) 잔차 벡터를 해당 국면의 날짜에서 복원추출하고 "
        f"주변분포 양쪽 꼬리를 GPD로 바꾼 필터드 역사적 시뮬레이션 {a.config['scenarios']['n_sims']}개. "
        f"위험 척도는 ES {_level_label(q)}. 꼬리위험 예산은 자산별 ES 기여도를 "
        f"{'설정한 예산 비율' if ac.get('budgets') else '균등'}에 맞춘 비중이다. "
        f"최소 CVaR은 자산별 {pct(ac['lower'], 0)}~{pct(ac['upper'], 0)} 제약, "
        "기대수익률은 0으로 둔다(위험만 본다).",
        "",
        f"### 7.1 현재 국면 {regime_ko(a.regime_info['current'])}, 오늘 변동성 기준",
        "",
        md_table(header, _weights_rows(a.weights_current, assets)),
        "",
        "### 7.2 국면별 비중 (그 국면의 평균 변동성 기준)",
        "",
    ]
    for reg, tab in a.weights_by_regime.items():
        cur = " (현재)" if reg == a.regime_info["current"] else ""
        out += [f"**{regime_ko(reg)}{cur}**", "", md_table(header, _weights_rows(tab, assets)), ""]
    return out


def _portfolio_section(a: Analysis) -> list[str]:
    p = a.portfolio
    if p is None:
        return ["## 8. 내 포트폴리오", "",
                "포트폴리오 파일이 없어 생략했다. `portfolio.local.yaml`을 만들거나 `--portfolio`로 지정한다.", ""]
    levels = [float(q) for q in a.config["evt"]["levels"]]
    example = " (예시 파일의 가상 보유 내역)" if a.portfolio_source and "example" in a.portfolio_source else ""
    shown = Path(a.portfolio_source).name if a.portfolio_source else "-"
    out = [
        "## 8. 내 포트폴리오",
        "",
        f"- 파일: `{shown}`{example}",
        f"- 평가금액 합계: {p.total:,.0f} {p.currency}, 표본 {p.sample[0]:%Y-%m-%d} ~ {p.sample[1]:%Y-%m-%d} "
        f"({p.sample[2]}영업일). 현재 비중을 과거 수익률에 그대로 적용한 가상 이력이다.",
        f"- 임계값 분위수 {_level_label(p.threshold_quantile)}, 국면 차이 LR(ξ, β) = {_stat(p.test)}, "
        f"p = {pval(p.test.pvalue)}",
        "",
        f"### 8.1 국면별 1일 VaR·ES (현재 국면: {regime_ko(p.current)})",
        "",
    ]
    header = ["국면", "수준", "VaR", "VaR 금액", "ES", "ES 금액", "ξ", "초과수"]
    rows = []
    for (reg, q), r in p.risk.iterrows():
        star = "*" if r["pooled_params"] else ""
        cur = " (현재)" if reg == p.current else ""
        rows.append([regime_ko(reg) + star + cur, _level_label(q),
                     pct_ci(r["VaR"], r["VaR_lo"], r["VaR_hi"]), f"{r['VaR'] * p.total:,.0f}",
                     pct_ci(r["ES"], r["ES_lo"], r["ES_hi"]), f"{r['ES'] * p.total:,.0f}",
                     f"{r['xi']:.2f}", str(int(r["n_exc"]))])
    out += [md_table(header, rows), ""]
    if p.current != p.calm:
        comp = []
        for q in levels:
            if (p.current, q) in p.risk.index and (p.calm, q) in p.risk.index:
                ratio = p.risk.loc[(p.current, q), "ES"] / p.risk.loc[(p.calm, q), "ES"]
                comp.append(f"ES {_level_label(q)} {ratio:.2f}배")
        if comp:
            out += [f"현재 국면의 ES는 평온 국면 대비 {', '.join(comp)}.", ""]
    else:
        out += ["현재 국면이 평온 국면이다. 다른 국면 행은 국면이 바뀌면 어디까지 커지는지 보는 용도다.", ""]
    sig = p.conditional.attrs.get("sigma_next", float("nan"))
    out += [
        f"오늘 변동성 기준(조건부 EVT, 다음 날 변동성 연율 {pct(sig * np.sqrt(252.0), 1)}): "
        + ", ".join(f"VaR {_level_label(q)} {pct(p.conditional.loc[q, 'VaR'])} / "
                    f"ES {_level_label(q)} {pct(p.conditional.loc[q, 'ES'])}" for q in levels),
        "",
        "### 8.2 종목별 꼬리 기여도 (ES 99%, Euler 분해)",
        "",
        "기여 비중의 합은 100%다. 비중보다 기여 비중이 크면 그 종목이 꼬리위험을 끌어올리고 있다는 뜻이다.",
        "",
    ]
    rows = []
    for name, r in p.contributions.iterrows():
        rows.append([str(name), pct(r["weight"], 1), pct(r["ES_share_current"], 1),
                     pct(r["ES_share_calm"], 1), pct(r["standalone_ES_current"])])
    out += [md_table(["종목", "비중", "ES 기여 비중(현재 국면)", "ES 기여 비중(평온 국면)",
                      "단독 ES(현재 국면)"], rows), ""]
    return out


def _backtest_section(a: Analysis) -> list[str]:
    bc = a.config["backtest"]
    out = [
        "## 9. 워크포워드 검증 (표본 외)",
        "",
        f"직전 {bc['window']}일로 추정하고 이후 {bc['step']}일의 1일 VaR을 예측한 뒤 초과 횟수를 센다. "
        "미래 정보는 쓰지 않는다. 초과/기대가 1에 가까울수록, Kupiec p가 클수록 좋다. "
        "'손실/ES'는 초과한 날의 평균 손실을 그날 ES 예측 평균으로 나눈 값이다(1 근처가 좋다).",
        "",
    ]
    if not a.backtests:
        return out + ["표본이 짧아 생략했다.", ""]
    for label, tab in a.backtests.items():
        rows = []
        for r in tab.itertuples():
            rows.append([BT_KO.get(r.method, r.method), _level_label(r.level), f"{r.expected:.1f}",
                         str(r.violations), f"{r.ratio:.2f}", pval(r.kupiec_p), pval(r.indep_p),
                         "-" if np.isnan(r.loss_over_es) else f"{r.loss_over_es:.2f}"])
        out += [f"**{label}** (검증 {int(tab['days'].iloc[0])}일)", "",
                md_table(["방법", "수준", "기대 초과", "실제 초과", "초과/기대", "Kupiec p", "독립성 p", "손실/ES"], rows), ""]
    return out


def _limits_section(a: Analysis) -> list[str]:
    out = [
        "## 10. 읽을 때 주의",
        "",
        "- 국면별 초과 관측이 수십~수백 개라 ξ 구간이 넓다. 구간이 겹치면 차이를 단정하지 않는다.",
        "- 임계값을 바꾸면 추정치가 움직인다. `--plots`로 임계값 진단 그림을 확인한다.",
        "- 국면 경계는 전체 표본 분위수로 정했다. 9절의 워크포워드만 표본 외 결과다.",
        "- 2절의 구간은 관측이 독립이라고 보고 계산했다. 변동성 군집이 있으면 실제 불확실성은 더 크다.",
    ]
    if a.notes:
        out += ["", "실행 중 기록:"] + [f"- {n}" for n in a.notes]
    out += ["", f"{DISCLAIMER}", ""]
    return out


def render_markdown(a: Analysis) -> str:
    parts: list[str] = []
    for section in (_header, _regime_section, _asset_section, _test_section, _conditional_section,
                    _tree_section, _dependence_section, _weights_section, _portfolio_section,
                    _backtest_section, _limits_section):
        parts += section(a)
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# terminal summary
# --------------------------------------------------------------------------- #
def render_summary(a: Analysis) -> str:
    info = a.regime_info
    q0 = float(a.config["evt"]["levels"][0])
    calm = a.regimes.names[0]
    cur = info["current"]
    lines = [
        f"[tail-risk-allocation] {a.asof:%Y-%m-%d} 기준" + ("  (합성 데이터 demo)" if a.demo else ""),
        f"현재 국면: {regime_ko(cur)}, {info['run_length']}영업일째 | 국면 판정값 {info['smoothed']:.1f} "
        f"(백분위 {pct(info['percentile'], 0)})",
        "",
        f"자산별 꼬리 (ES {_level_label(q0)}, 1일): 현재 국면 vs 평온 국면",
    ]
    for name, at in a.assets.items():
        t = at.table
        c, k = t.loc[cur], t.loc[calm]
        joint = at.tests[0]
        p = joint.pvalue_boot if not np.isnan(joint.pvalue_boot) else joint.pvalue
        lines.append(
            f"  {name:<10} xi {c['xi']:+.2f} [{c['xi_lo']:+.2f}, {c['xi_hi']:+.2f}]  "
            f"ES {pct(c.get(f'ES_{q0}', np.nan))} vs {pct(k.get(f'ES_{q0}', np.nan))}  "
            f"국면차 p={pval(p)}")
    assets = list(a.returns.columns)
    lines += ["", f"현재 국면 비중 (ES {_level_label(float(a.config['allocation']['level']))} 기준)",
              "  " + " " * 30 + "".join(f"{x:>10}" for x in assets) + f"{'ES':>9}"]
    for method, r in a.weights_current.iterrows():
        label = METHOD_KO.get(str(method), str(method))
        pad = max(30 - sum(2 if ord(ch) > 0x1100 else 1 for ch in label), 1)
        lines.append("  " + label + " " * pad + "".join(f"{pct(r[x], 1):>10}" for x in assets) + f"{pct(r['ES']):>9}")
    if a.portfolio is not None:
        p = a.portfolio
        lines += ["", f"내 포트폴리오 ({p.total:,.0f} {p.currency})"]
        for reg in dict.fromkeys([p.current, p.calm]):
            for q in [float(x) for x in a.config["evt"]["levels"]]:
                if (reg, q) in p.risk.index:
                    r = p.risk.loc[(reg, q)]
                    lines.append(f"  {regime_ko(reg):<16} {_level_label(q):>6}  VaR {pct(r['VaR'])}  "
                                 f"ES {pct(r['ES'])} [{pct(r['ES_lo'])}, {pct(r['ES_hi'])}]")
        top = p.contributions["ES_share_current"].sort_values(ascending=False).head(3)
        lines.append("  꼬리 기여 상위: " + ", ".join(f"{n} {pct(v, 0)}" for n, v in top.items()))
    lines += ["", DISCLAIMER]
    return "\n".join(lines)


def write_report(a: Analysis, out_dir: str | Path = "out") -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_demo" if a.demo else ""
    path = out_dir / f"tail_risk_report_{a.asof:%Y%m%d}{suffix}.md"
    path.write_text(render_markdown(a), encoding="utf-8")
    return path
