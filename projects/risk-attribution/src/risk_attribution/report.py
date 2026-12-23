"""Render an Analysis as a terminal summary and a markdown report (Korean)."""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import TRADING_DAYS
from .analysis import Analysis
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


def pct(x: float, d: int = 1) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:.{d}f}%"


def num(x: float, d: int = 2) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def _lv(level: float) -> str:
    return f"{level * 100:g}%"


def build_sections(a: Analysis) -> list[Section]:
    cfg, r, e = a.cfg, a.cfg.risk, a.exposure
    names = {h.ticker: h.name or h.ticker for h in cfg.risky}
    out: list[Section] = []

    out.append(Section("벤치마크 대비 노출과 집중도", ["지표", "값"], [
        ["베타", num(e["beta"])],
        ["상관계수", num(e["correlation"])],
        ["연 변동성 (포트폴리오 / 벤치마크)", f"{pct(e['vol_portfolio'])} / {pct(e['vol_benchmark'])}"],
        ["추적오차 (연)", pct(e["tracking_error"])],
        ["잔차 변동성 (베타 제거 후, 연)", pct(e["residual_vol"])],
        ["HHI / 유효 종목 수", f"{num(e['hhi'], 3)} / {num(e['effective_n'], 1)} (보유 {e['n_holdings']}종목)"],
        ["최대 1종목 / 상위 3종목 비중", f"{pct(e['top1_weight'])} / {pct(e['top3_weight'])}"],
    ]))

    h = a.holdings.sort_values("vol_pct", ascending=False)
    out.append(Section(
        "위험 기여도 (Euler 분해, 변동성 기여 큰 순)",
        ["종목", "비중", "베타", "베타 기여", "변동성 기여", "변동성 기여 비율", f"ES {_lv(r.contribution_level)} 기여 비율"],
        [[f"{names[t]} ({t})", pct(x.weight), num(x.beta), num(x.beta_contribution), pct(x.vol_contribution, 2),
          pct(x.vol_pct), pct(x.es_pct)] for t, x in h.iterrows()],
        lines=[f"합계: 연 변동성 {pct(a.model_vol, 2)} (Ledoit-Wolf 축소 공분산, 축소 강도 {num(a.shrinkage, 3)}), "
               f"1일 ES {_lv(r.contribution_level)} {pct(a.es_total, 2)}. 기여 비율의 합은 100%.",
               "비중보다 위험 기여 비율이 큰 종목이 위험을 실제로 끌고 가는 종목."],
        terminal_rows=5,
    ))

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
        ))
        hr = a.holdings_regression
        facs = list(reg.betas.index)
        out.append(Section("팩터 회귀 (종목별)", ["종목"] + [f"b_{k}" for k in facs] + ["R²", "고유 분산 비율"],
                           [[f"{names[t]} ({t})"] + [num(x[f"b_{k}"]) for k in facs] + [num(x.r2, 2), pct(x.idio_share)]
                            for t, x in hr.iterrows()], terminal=False))

    vt = a.var_table
    headers = ["방법"] + [f"{k} {_lv(lv)}" for lv in r.levels for k in ("VaR", "ES")]
    rows = []
    for m, g in vt.groupby("method", sort=False):
        g = g.set_index("level")
        rows.append([METHOD_LABELS[m]] + [pct(g.loc[lv, k], 2) for lv in r.levels for k in ("var", "es")])
    top = max(r.levels)
    hv = vt[(vt.method == "historical") & (vt.level == top)].iloc[0]
    lines = [f"1일 기준, 추정 창 {a.window}거래일. 역사적 VaR {_lv(top)} 의 {r.horizon_days}일 환산(√t, 독립·동일분포 가정): "
             f"{pct(hv['var'] * np.sqrt(r.horizon_days), 1)}"]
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

    wrows = []
    for w in a.stress_windows:
        if w.get("status") != "ok":
            wrows.append([w["name"], "-", "표본에 없음", "-", "-", "-"])
            continue
        wrows.append([w["name"], f"{w['start']:%Y-%m-%d} ~ {w['end']:%Y-%m-%d}", pct(w["portfolio_return"]),
                      pct(w["benchmark_return"]), pct(-w["max_drawdown"]),
                      f"{names.get(w['worst_holding'], w['worst_holding'])} {pct(w['worst_holding_return'])}"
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

    notes = list(a.notes)
    out.append(Section("주의", lines=notes + [
        "모든 수치는 현재 비중을 고정(매일 재조정)했다고 가정한 가상 포트폴리오 기준.",
        "과거 표본에서 추정한 값이며 앞으로의 손실 한도를 보장하지 않는다.",
    ]))
    return out


def _width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def _pad(s: str, w: int) -> str:
    return s + " " * (w - _width(s))


def header_lines(a: Analysis) -> list[str]:
    cfg = a.cfg
    src = {"synthetic": "합성 데이터 (실제 시세 아님)", "yahoo": "Yahoo Finance", "fdr": "FinanceDataReader", "csv": "CSV"}
    bench = f"{cfg.benchmark_name} ({cfg.benchmark})" if cfg.benchmark_name else cfg.benchmark
    return [
        f"기준일: {a.as_of:%Y-%m-%d} · 데이터: {src.get(cfg.data.source, cfg.data.source)}",
        f"표본: {a.sample_start:%Y-%m-%d} ~ {a.as_of:%Y-%m-%d} ({a.n_obs}거래일), 추정 창: 최근 {a.window}거래일",
        f"벤치마크: {bench} · 보유 {len(a.weights)}종목" + (f" + 현금 {pct(a.cash)}" if a.cash > 0 else ""),
    ]


def render_markdown(a: Analysis) -> str:
    out = ["# 포트폴리오 위험 귀속 리포트", "", f"> {DISCLAIMER}", ""]
    out += [f"- {ln}" for ln in header_lines(a)] + [""]
    for s in build_sections(a):
        out += [f"## {s.title}", ""]
        if s.rows:
            out.append("| " + " | ".join(s.headers) + " |")
            out.append("|" + "|".join(["---"] + ["---:"] * (len(s.headers) - 1)) + "|")
            out += ["| " + " | ".join(row) + " |" for row in s.rows]
            out.append("")
        out += [f"- {ln}" for ln in s.lines]
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def render_terminal(a: Analysis) -> str:
    out = ["=" * 72, "포트폴리오 위험 귀속 리포트", "=" * 72, *header_lines(a)]
    for s in build_sections(a):
        if not s.terminal:
            continue
        out += ["", f"[{s.title}]"]
        rows = s.rows[: s.terminal_rows] if s.terminal_rows else s.rows
        if rows:
            table = [s.headers, *rows]
            widths = [max(_width(r[i]) for r in table) for i in range(len(s.headers))]
            for j, row in enumerate(table):
                out.append("  " + "  ".join(_pad(c, w) for c, w in zip(row, widths)).rstrip())
                if j == 0:
                    out.append("  " + "  ".join("-" * w for w in widths))
            if len(rows) < len(s.rows):
                out.append(f"  ... 외 {len(s.rows) - len(rows)}종목 (전체는 마크다운 리포트)")
        out += [f"  * {ln}" for ln in s.lines]
    out += ["", DISCLAIMER]
    return "\n".join(out)


def write_markdown(a: Analysis, out_dir: str | Path = "out") -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"risk_report_{a.as_of:%Y%m%d}.md"
    path.write_text(render_markdown(a), encoding="utf-8")
    return path
