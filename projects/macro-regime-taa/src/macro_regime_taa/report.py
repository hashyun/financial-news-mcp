"""기준일 스냅샷과 리포트(터미널 요약, 마크다운).

주 출력은 '지금' 신호다: 국면과 확률, 지표가 향하는 방향, 통계 모형과의 교차 확인, 그 근거 지표,
목표 비중과 전월 대비 변화, 헤지 신호. 검증 결과는 맨 뒤에 보조 자료로만 붙인다.

:func:`to_json` 은 저장소 공통 형식(CONVENTIONS.md "기계가 읽는 출력")의 딕셔너리를 만든다.
금액·계좌 같은 개인 정보는 넣지 않는다 (비중과 비율만).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import DIMENSIONS, QUADRANTS, Config
from .hedge import explain
from .pipeline import MarketData, Signals
from .portfolio import BetaResult, hedge_notional, portfolio_beta
from .regime import DIRECTION_ARROW, DIRECTION_KO, QUADRANT_KO, QUADRANT_SHORT, direction, drivers
from .taa import one_way_turnover
from .validation import Validation

PROJECT = "macro-regime-taa"
JSON_SCHEMA = 1

DISCLAIMER = "이 리포트는 투자 권유가 아니라 계산 결과입니다."
_DIM_KO = {"growth": "성장", "inflation": "물가"}
_STEP_KO = {
    "stacked": {"strategic": "1. 전략 비중", "tilt": "2. + 국면 틸트", "trend": "3. + 추세 필터",
                "canary_bounds": "4. + 카나리아, 상·하한 (목표 비중)",
                "band_costs": "5. + 회전율 밴드, 거래비용 (보유 비중)"},
    "risk_budget": {"strategic": "1. 전략 비중", "tilt": "2. + 국면 틸트", "trend": "3. + 추세로 구성 조정 (현금 비중은 그대로)",
                    "canary_bounds": "4. + 위험 예산, 상·하한 (목표 비중)",
                    "band_costs": "5. + 회전율 밴드, 부분 거래, 거래비용 (보유 비중)"},
}
_TIMING_KO = {"leading": "선행", "coincident": "동행", "lagging": "후행"}
_STRATEGY_KO = {"taa": "TAA (보유 비중)", "strategic": "전략 비중 (매월 리밸런싱)",
                "benchmark": "벤치마크", "benchmark_hedged": "벤치마크 + 조건부 헤지"}


@dataclass(frozen=True)
class Snapshot:
    """기준일 한 시점의 결과."""

    as_of: pd.Timestamp
    synthetic: bool
    sources: str
    benchmark_name: str
    regime: str
    prev_regime: str | None
    months_in_regime: int
    probs: pd.Series
    prev_probs: pd.Series
    composite: pd.Series  # growth, inflation (평활 후)
    drivers: pd.DataFrame
    weights: pd.DataFrame  # 색인 티커. 열: name, strategic, multiplier, trend_score, prev_target, target, compare, diff
    compare_label: str
    turnover: float
    band: float
    rebalance: bool
    rebalance_reason: str
    canary: pd.Series  # 카나리아 자산별 13612W
    canary_bad: float
    canary_scale: float  # 위험자산 비중에 곱해진 값 = 1 - canary_strength * canary_bad
    hedge: pd.Series
    prev_hedge_on: bool
    hedge_reasons: list[str]
    warnings: tuple[str, ...]
    validation: Validation | None
    # v2
    method: str = "stacked"
    data_source: str = ""
    cash: str = ""
    trade_fraction: float = 1.0
    after_trade: pd.Series | None = None  # 이번 달 거래 뒤 비중 (부분 거래 반영)
    direction: dict = field(default_factory=dict)
    model: dict = field(default_factory=dict)  # HMM 교차 확인
    risk: dict = field(default_factory=dict)  # 위험 예산 (risk_budget 일 때)
    beta: BetaResult | None = None
    hedge_notional: float = float("nan")  # 권고 헤지 명목 (포트폴리오 평가액 대비)
    hedge_params: Any = None


def build_snapshot(data: MarketData, signals: Signals, cfg: Config, validation: Validation | None = None) -> Snapshot:
    """신호 경로의 마지막 달(기준일)을 리포트용으로 정리한다."""
    as_of = data.as_of
    if signals.start is None or not bool(signals.target.valid.loc[as_of]):
        raise ValueError(
            f"{as_of:%Y-%m-%d} 기준으로 신호를 계산할 이력이 부족합니다. data.start / data.macro_start 를 앞당기세요."
        )
    index = signals.target.target.index
    pos = index.get_loc(as_of)
    prev = index[pos - 1] if pos > 0 and bool(signals.target.valid.iloc[pos - 1]) else None

    label = signals.regime.label
    regime = str(label.loc[as_of])
    months = 1
    while pos - months >= 0 and label.iloc[pos - months] == regime:
        months += 1
    prev_regime = None if prev is None or pd.isna(label.loc[prev]) else str(label.loc[prev])
    probs = signals.regime.probs.loc[as_of]
    prev_probs = signals.regime.probs.loc[prev] if prev is not None else probs * np.nan

    tickers = cfg.tickers
    target = signals.target.target.loc[as_of]
    lo, hi = (np.array(x) for x in cfg.bounds())
    if cfg.current_weights is not None:
        compare = pd.Series({t: cfg.current_weights.get(t, 0.0) for t in tickers})
        compare_label = "현재 보유 (설정 파일)"
    elif prev is not None:
        compare = signals.holding.drifted.loc[as_of]
        compare_label = "전월 보유 (수익률 반영)"
    else:
        compare = target * np.nan
        compare_label = "전월 보유 (없음)"
    if compare.notna().all():
        turnover = one_way_turnover(target.to_numpy(), compare.to_numpy())
        outside = bool(((compare.to_numpy() < lo - 1e-9) | (compare.to_numpy() > hi + 1e-9)).any())
        rebalance = turnover >= cfg.taa.turnover_band or outside
        frac = cfg.taa.trade_fraction
        if outside:
            reason = (f"보유 비중이 상·하한을 벗어남 (편도 회전율 {turnover:.1%}, 밴드 {cfg.taa.turnover_band:.1%}) "
                      "-> 목표 비중으로 리밸런싱")
            after_trade = target.copy()
        elif turnover >= cfg.taa.turnover_band:
            how = "목표 비중으로 리밸런싱" if frac >= 1 else f"목표 쪽으로 {frac:.0%}만 리밸런싱 (거래 {turnover * frac:.1%})"
            reason = f"편도 회전율 {turnover:.1%} >= 밴드 {cfg.taa.turnover_band:.1%} -> {how}"
            after_trade = compare + frac * (target - compare)
        else:
            reason = f"편도 회전율 {turnover:.1%} < 밴드 {cfg.taa.turnover_band:.1%} -> 이번 달은 유지"
            after_trade = compare.copy()
    else:
        turnover, rebalance, reason = float("nan"), True, "비교할 전월 비중이 없음 -> 목표 비중으로 시작"
        after_trade = target.copy()

    weights = pd.DataFrame(
        {
            "name": [cfg.asset(t).name for t in tickers],
            "strategic": signals.target.strategic.reindex(tickers).to_numpy(),
            "multiplier": signals.target.multiplier.loc[as_of, tickers].to_numpy(),
            "trend_score": signals.target.trend_score.loc[as_of, tickers].to_numpy(),
            "prev_target": (signals.target.target.loc[prev] if prev is not None else target * np.nan).to_numpy(),
            "target": target.to_numpy(),
            "compare": compare.to_numpy(),
        },
        index=tickers,
    )
    weights["diff"] = weights["target"] - weights["compare"]

    hedge_row = signals.hedge.loc[as_of]
    prev_on = bool(signals.hedge["on"].iloc[pos - 1]) if pos > 0 else False
    d = cfg.data
    sources = f"가격 {d.price_source}, 거시 {d.macro_source}, 기준통화 {d.base_currency}"
    synthetic = "synthetic" in (d.price_source, d.macro_source)

    beta, notional = None, float("nan")
    if data.portfolio is not None and data.portfolio_prices_base is not None:
        beta = portfolio_beta(data.portfolio, data.portfolio_prices_base, data.prices_local[cfg.benchmark.ticker],
                              as_of, cfg.hedge.beta_window, cfg.hedge.beta_min_obs)
        notional = hedge_notional(float(hedge_row["ratio"]), beta.portfolio_beta, cfg.hedge.max_notional)

    return Snapshot(
        method=cfg.taa.method,
        data_source="synthetic" if synthetic else f"{d.price_source}+{d.macro_source}",
        cash=cfg.cash,
        trade_fraction=cfg.taa.trade_fraction,
        after_trade=after_trade,
        direction=direction(signals.regime, cfg.indicators, cfg.regime, as_of),
        model=_model_summary(signals, as_of, probs),
        risk=_risk_summary(signals, cfg, as_of),
        beta=beta,
        hedge_notional=notional,
        hedge_params=cfg.hedge,
        as_of=as_of,
        synthetic=synthetic,
        sources=sources,
        benchmark_name=cfg.benchmark.name,
        regime=regime,
        prev_regime=prev_regime,
        months_in_regime=months,
        probs=probs,
        prev_probs=prev_probs,
        composite=signals.regime.smoothed.loc[as_of],
        drivers=drivers(signals.regime, cfg.indicators, as_of),
        weights=weights,
        compare_label=compare_label,
        turnover=turnover,
        band=cfg.taa.turnover_band,
        rebalance=rebalance,
        rebalance_reason=reason,
        canary=signals.target.canary_momentum.loc[as_of] if cfg.canary else pd.Series(dtype=float),
        canary_bad=float(signals.target.canary_bad.loc[as_of]),
        canary_scale=1.0 - cfg.taa.canary_strength * float(signals.target.canary_bad.loc[as_of]),
        hedge=hedge_row,
        prev_hedge_on=prev_on,
        hedge_reasons=explain(hedge_row, prev_on, cfg.hedge),
        warnings=data.warnings,
        validation=validation,
    )


def _model_summary(signals: Signals, as_of: pd.Timestamp, rule: pd.Series) -> dict:
    """기준일의 HMM 필터 확률과 규칙 기반과의 일치 여부."""
    m = signals.model
    if m is None or m.params is None or pd.isna(m.probs.loc[as_of, "p_growth_up"]):
        return {"available": False}
    row, fc = m.probs.loc[as_of], m.forecast.loc[as_of]
    same = {
        "growth": bool((rule["p_growth_up"] > 0.5) == (row["p_growth_up"] > 0.5)),
        "inflation": bool((rule["p_inflation_up"] > 0.5) == (row["p_inflation_up"] > 0.5)),
    }
    dis = signals.disagreement.loc[as_of]
    scale = float(signals.target.tilt_scale.loc[as_of]) if signals.target.tilt_scale is not None else 1.0
    if same["growth"] and same["inflation"]:
        verdict = "일치"
    elif same["growth"] or same["inflation"]:
        verdict = "부분 일치 (" + ("물가" if same["growth"] else "성장") + " 방향이 다름)"
    else:
        verdict = "불일치 (성장·물가 방향이 모두 다름)"
    return {
        "available": True,
        "regime": str(row[list(QUADRANTS)].astype(float).idxmax()),
        "probs": row,
        "forecast": fc,
        "forecast_regime": str(fc[list(QUADRANTS)].astype(float).idxmax()),
        "horizon": m.horizon,
        "same": same,
        "verdict": verdict,
        "disagreement": float(dis["overall"]),
        "tilt_scale": scale,
        "durations": m.expected_durations(),
        "n_fits": m.n_fits,
        "last_fit": m.last_fit,
    }


def _risk_summary(signals: Signals, cfg: Config, as_of: pd.Timestamp) -> dict:
    """기준일의 위험 예산 (risk_budget 방식일 때만)."""
    t = signals.target
    if t.method != "risk_budget" or t.risk_scale is None:
        return {}
    rb = cfg.taa.risk_budget
    cash_tilted = float(t.tilted.loc[as_of, cfg.cash])
    return {
        "trend_deficit": float(t.trend_deficit.loc[as_of]),
        "canary_stress": float(t.canary_bad.loc[as_of]),
        "defensiveness": float(t.defensiveness.loc[as_of]),
        "deadband": rb.deadband,
        "risk_scale": float(t.risk_scale.loc[as_of]),
        "max_cut": rb.max_cut,
        "cash_tilted": cash_tilted,
        "cash_cap": cash_tilted + (1.0 - cash_tilted) * rb.max_cut,
        "asset_cut": rb.asset_cut,
    }


# --------------------------------------------------------------------------- formatting


def _pct(x: float, digits: int = 1, signed: bool = False) -> str:
    if x is None or pd.isna(x):
        return "-"
    return f"{x:+.{digits}%}" if signed else f"{x:.{digits}%}"


def _pp(x: float) -> str:
    return "-" if pd.isna(x) else f"{x * 100:+.1f}%p"


def _num(x: float, digits: int = 2, signed: bool = True) -> str:
    if pd.isna(x):
        return "-"
    return f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"


def _value(row: pd.Series) -> str:
    """지표 변환값. 전년비는 %, 차분은 %p, 수준은 그대로."""
    if pd.isna(row["value"]):
        return "-"
    if row["transform"] == "yoy":
        return f"{row['value']:+.1%}"
    if row["transform"] == "diff12":
        return f"{row['value']:+.2f}p"
    return f"{row['value']:.2f}" if abs(row["value"]) < 20 else f"{row['value']:.1f}"


def _table(header: list[str], rows: list[list[str]], align: str | None = None) -> list[str]:
    align = align or "l" + "r" * (len(header) - 1)
    sep = ["---" if a == "l" else "---:" for a in align]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return lines


def _regime_change(s: Snapshot) -> str:
    if s.prev_regime is None:
        return "전월 값 없음"
    if s.prev_regime == s.regime:
        return f"{s.months_in_regime}개월째 유지"
    return f"전월 {QUADRANT_KO[s.prev_regime]} 에서 바뀜"


def _sorted_drivers(s: Snapshot) -> pd.DataFrame:
    d = s.drivers.copy()
    d["_abs"] = d["contribution"].abs().fillna(-1.0)
    return d.sort_values(["dimension", "_abs"], ascending=[True, False])


# --------------------------------------------------------------------------- sentence builders (공통)


def _direction_lines(s: Snapshot, max_leaders: int | None = None) -> list[str]:
    """'방향' 블록의 줄들 (터미널·마크다운 공통). ``max_leaders`` 를 주면 선행지표를 그 개수까지만 적는다."""
    d = s.direction
    if not d:
        return []
    k = d["window"]
    lines = []
    for dim in DIMENSIONS:
        x = d["dimensions"][dim]
        gap = "선행지표 없음" if pd.isna(x["gap"]) else (
            f"선행 {_num(x['leading'])} vs 동행 {_num(x['coincident'])} (격차 {_num(x['gap'])})")
        lines.append(
            f"{_DIM_KO[dim]}: 수준 {_num(x['level'])} (P {_pct(x['prob_up'], 0)}) | {k}개월 변화 {_num(x['change'])} | "
            f"{gap} -> {DIRECTION_KO[x['label']]} {DIRECTION_ARROW[x['label']]}"
        )
    lead = d.get("leading_regime")
    if lead is not None:
        if lead == s.regime:
            lines.append(f"선행지표만으로 본 국면: {QUADRANT_SHORT[lead]} (현재 국면과 같음)")
        else:
            lines.append(f"선행지표만으로 본 국면: {QUADRANT_SHORT[lead]} (현재 {QUADRANT_SHORT[s.regime]}) -> 그쪽으로 향하는 신호")
    m = s.model
    if m.get("available"):
        fc = m["forecast"]
        lines.append(f"HMM {m['horizon']}개월 뒤 확률: " + " | ".join(f"{QUADRANT_SHORT[q]} {_pct(fc[q], 0)}" for q in QUADRANTS))
    leaders = sorted(d["leaders"], key=lambda r: -abs(r["change"]) if not pd.isna(r["change"]) else 0.0)
    if leaders:
        parts = [f"{r['name']} z {_num(r['z'])} ({k}개월 전보다 {_num(r['change'])})" for r in leaders if not pd.isna(r["z"])]
        if max_leaders is not None and len(parts) > max_leaders:
            parts = parts[:max_leaders] + [f"그 밖 {len(parts) - max_leaders}개는 리포트 참고"]
        if parts:
            lines.append("선행지표 (변화 큰 순): " + "; ".join(parts))
    return lines


def _model_lines(s: Snapshot) -> list[str]:
    m = s.model
    if not m.get("available"):
        return ["HMM 미산출 (이력 부족 또는 꺼짐). 국면 틸트는 줄이지 않았습니다."]
    row = m["probs"]
    lines = [
        f"규칙 기반: {QUADRANT_SHORT[s.regime]} | HMM (필터 확률): {QUADRANT_SHORT[m['regime']]} -> {m['verdict']}",
        "HMM 확률: " + " | ".join(f"{QUADRANT_SHORT[q]} {_pct(row[q], 0)}" for q in QUADRANTS)
        + f"  (P(성장 상승) {_pct(row['p_growth_up'], 0)}, P(물가 상승) {_pct(row['p_inflation_up'], 0)})",
    ]
    if m["tilt_scale"] < 0.995:
        lines.append(f"두 방법이 어긋나서 국면 틸트 강도를 x {m['tilt_scale']:.2f} 로 줄였습니다 (불일치 점수 {m['disagreement']:.2f}).")
    else:
        lines.append("국면 틸트 강도는 줄이지 않았습니다 (x 1.00).")
    return lines


def _risk_lines(s: Snapshot) -> list[str]:
    r = s.risk
    if not r:
        return []
    state = "줄이지 않음" if r["risk_scale"] >= 0.999 else f"현금 외 자산 합계 x {r['risk_scale']:.2f}"
    return [
        f"위험 예산: 추세 결손 {_pct(r['trend_deficit'], 0)}, 카나리아 스트레스 {_pct(r['canary_stress'], 0)} "
        f"-> 방어 점수 {r['defensiveness']:.2f} (문턱 {r['deadband']:.2f}) -> {state}",
        f"현금 {s.cash}: 틸트 후 {_pct(r['cash_tilted'])}, 이번 달 목표 {_pct(s.weights.loc[s.cash, 'target'])}, "
        f"이 설정에서 가능한 최대 {_pct(r['cash_cap'])}",
    ]


def _hedge_headline(s: Snapshot) -> str:
    h = s.hedge
    state = "ON" if bool(h["on"]) else "OFF"
    if s.beta is None:
        return f"헤지 {state} | 권고 헤지 비율 {_pct(h['ratio'], 0)} (한국 주식 익스포저 대비)"
    return (f"헤지 {state} | 권고 헤지 비율 {_pct(h['ratio'], 0)} x 포트폴리오 베타 {s.beta.portfolio_beta:.2f} "
            f"= 권고 헤지 명목 {_pct(s.hedge_notional, 0)} (포트폴리오 평가액 대비)")


def _biggest_changes(s: Snapshot, n: int = 3, floor: float = 0.005) -> list[tuple[str, float]]:
    diff = s.weights["diff"].dropna()
    order = diff.abs().sort_values(ascending=False)
    return [(t, float(diff[t])) for t in order.index[:n] if abs(diff[t]) >= floor]


def headline(s: Snapshot) -> list[str]:
    """휴대폰에서 읽는 3줄 요약: 국면과 방향, 가장 큰 비중 변화, 헤지 상태."""
    d = s.direction.get("dimensions", {})
    parts = [f"{QUADRANT_SHORT[s.regime]} ({_regime_change(s)})"]
    if d:
        parts.append(", ".join(f"{_DIM_KO[dim]} {DIRECTION_KO[d[dim]['label']]} {DIRECTION_ARROW[d[dim]['label']]}" for dim in DIMENSIONS))
    lead = s.direction.get("leading_regime")
    if lead and lead != s.regime:
        parts.append(f"선행지표는 {QUADRANT_SHORT[lead]} 쪽")
    if s.model.get("available"):
        parts.append("HMM " + s.model["verdict"].split(" (")[0])
    line1 = "국면 " + " · ".join(parts)

    changes = _biggest_changes(s)
    if not s.rebalance:
        line2 = f"비중: 이번 달 유지 (목표와의 거리 {_pct(s.turnover)} < 밴드 {_pct(s.band)})"
    elif changes:
        how = "" if s.trade_fraction >= 1 else f" · 이번 달은 {s.trade_fraction:.0%}만 이동"
        line2 = "비중 변화(목표-보유): " + ", ".join(f"{t} {_pp(v)}" for t, v in changes) + how
    else:
        line2 = "비중: 목표 비중으로 시작"
    if s.risk:
        line2 += f" · 현금 목표 {_pct(s.weights.loc[s.cash, 'target'], 0)}"

    h = s.hedge
    votes = f"조건 {int(h['votes'])}/3 충족"
    if bool(h["on"]):
        size = f"비율 {_pct(h['ratio'], 0)}" if s.beta is None else f"명목 {_pct(s.hedge_notional, 0)} (비율 {_pct(h['ratio'], 0)} x 베타 {s.beta.portfolio_beta:.2f})"
        line3 = f"{s.benchmark_name} 헤지 ON · {size} · {votes}"
    else:
        line3 = f"{s.benchmark_name} 헤지 OFF · {votes}"
    return [line1, line2, line3]


# --------------------------------------------------------------------------- markdown


def render_markdown(s: Snapshot) -> str:
    """마크다운 리포트 전문."""
    L: list[str] = [f"# 매크로 국면 TAA 리포트 ({s.as_of:%Y-%m-%d} 기준)", ""]
    L.append(f"> {DISCLAIMER}")
    if s.synthetic:
        L.append("> 합성 데이터(시드 고정 난수)로 만든 데모입니다. 실제 시장 상황과 무관합니다.")
    L += ["", "**요약**", ""]
    L += [f"- {line}" for line in headline(s)]
    L += ["", f"- 기준일: {s.as_of:%Y-%m-%d} (마지막으로 끝난 달의 말일)", f"- 데이터: {s.sources}"]
    L += [f"- 경고: {w}" for w in s.warnings]

    L += ["", "## 1. 현재 국면", ""]
    L.append(f"**{QUADRANT_KO[s.regime]}** ({_regime_change(s)})")
    L.append("")
    rows = [
        ["P(성장 상승)", _pct(s.probs["p_growth_up"], 0), _pct(s.prev_probs["p_growth_up"], 0),
         _num(s.composite["growth"])],
        ["P(물가 상승)", _pct(s.probs["p_inflation_up"], 0), _pct(s.prev_probs["p_inflation_up"], 0),
         _num(s.composite["inflation"])],
    ]
    L += _table(["차원", "이번 달", "전월", "평활 합성지수"], rows)
    L.append("")
    rows = [[QUADRANT_KO[q], _pct(s.probs[q], 0), _pct(s.prev_probs[q], 0)] for q in QUADRANTS]
    L += _table(["국면", "이번 달 확률", "전월"], rows)

    L += ["", "## 2. 방향: 지표가 어디로 가고 있는가", ""]
    L.append("과거 성과가 아니라 지금 지표의 움직임을 요약한 것입니다. 수준은 평활 합성지수, 변화는 그 값의 최근 변화, "
             "격차는 선행지표 합성지수에서 동행·후행지표 합성지수를 뺀 값입니다. 격차가 양수면 선행지표가 앞서 올라가 있다는 뜻입니다.")
    L.append("")
    L += [f"- {line}" for line in _direction_lines(s)]

    L += ["", "## 3. 통계 모형 교차 확인 (HMM)", ""]
    L += [f"- {line}" for line in _model_lines(s)]
    m = s.model
    if m.get("available"):
        dur = ", ".join(f"{QUADRANT_SHORT[q]} {v:.0f}개월" for q, v in m["durations"].items())
        L.append(f"- 모수는 {m['last_fit']:%Y-%m} 까지의 자료로 추정 ({m['n_fits']}번째 추정). 추정된 기대 지속 기간: {dur}")
        L.append("- HMM 확률은 과신하는 경향이 있습니다 (검증 절의 보정 점검 참고). 교차 확인용으로만 씁니다.")

    L += ["", "## 4. 국면을 만든 지표", ""]
    L.append("z는 모멘텀(수준 신호 지표는 과거 평균과의 차이)을 과거 변동 폭으로 나눈 값(부호 반영, 양수면 그 차원이 올라가는 쪽)이고, "
             "기여도를 차원별로 더하면 평활 전 합성지수가 됩니다.")
    L.append("")
    rows = []
    for _, r in _sorted_drivers(s).iterrows():
        ref = "-" if pd.isna(r["ref_month"]) else f"{r['ref_month']:%Y-%m}"
        rows.append([_DIM_KO[r["dimension"]], f"{r['name']} ({r['region']})", _TIMING_KO[r["timing"]], ref, _value(r),
                     _num(r["z"]), _num(r["contribution"])])
    L += _table(["차원", "지표", "구분", "쓰인 기준월", "변환값", "z", "기여도"], rows, "lllrrrr")

    L += ["", "## 5. 목표 비중", ""]
    L.append(f"**{s.rebalance_reason}**")
    L.append("")
    rows = []
    for t, r in s.weights.iterrows():
        rows.append([f"{t} ({r['name']})", _pct(r["strategic"]), _num(r["multiplier"], 2, False),
                     _num(r["trend_score"], 2, False), _pct(r["prev_target"]), _pct(r["target"]),
                     _pct(r["compare"]), _pp(r["diff"]), _pct(s.after_trade[t]) if s.after_trade is not None else "-"])
    L += _table(["자산", "전략", "국면 배수", "추세 점수", "전월 목표", "이번 달 목표", s.compare_label, "목표 - 보유",
                 "거래 후"], rows)
    L.append("")
    if s.risk:
        L += [f"- {line}" for line in _risk_lines(s)]
        if len(s.canary):
            L.append("- 카나리아(13612W 모멘텀): " + ", ".join(f"{t} {_pct(v, 1, True)}" for t, v in s.canary.items()))
        weak = [t for t, v in s.weights["trend_score"].items() if v < 0.5]
        L.append(f"- 추세 점수 0.5 미만: {', '.join(weak) if weak else '없음'}. 추세가 나쁜 자산에서 줄인 몫은 추세가 나은 자산으로 가고, "
                 "현금 비중은 위험 예산으로만 움직입니다.")
    else:
        if len(s.canary):
            parts = ", ".join(f"{t} {_pct(v, 1, True)}" for t, v in s.canary.items())
            L.append(f"- 카나리아(13612W 모멘텀): {parts} -> 나쁜 자산 비율 {s.canary_bad:.0%}, "
                     f"위험자산 비중 x {s.canary_scale:.2f}")
        off = [t for t, v in s.weights["trend_score"].items() if v == 0]
        half = [t for t, v in s.weights["trend_score"].items() if v == 0.5]
        L.append(f"- 추세 점수 0 (비중 0): {', '.join(off) if off else '없음'} / 0.5 (절반): {', '.join(half) if half else '없음'}")
        L.append("- 추세·카나리아로 빠진 비중은 현금 자산으로 갑니다.")

    L += ["", f"## 6. 헤지 신호 ({s.benchmark_name})", ""]
    L.append(f"**{_hedge_headline(s)}**")
    L.append("")
    L += [f"- {line}" for line in s.hedge_reasons]
    if s.beta is not None:
        b = s.beta
        L += ["", f"보유 내역 기준 베타 (최근 {b.window}개월 월간 수익률, {s.benchmark_name} 대비, 기준통화):", ""]
        rows = [[f"{t} ({r['name']})", _pct(r["weight"]), _num(r["beta"], 2, False), str(int(r["n_obs"])), r["source"]]
                for t, r in b.table.iterrows()]
        rows.append(["**포트폴리오**", "100.0%", f"**{b.portfolio_beta:.2f}**", "", ""])
        L += _table(["종목", "비중", "베타", "관측 수", "베타 출처"], rows, "lrrrl")
        if b.assumed_weight > 0:
            L += ["", f"- 비중 {_pct(b.assumed_weight)} 은 베타를 추정하지 못해 가정값(주식 1, 그 밖 0)을 썼습니다."]
        L += ["", "- 권고 헤지 명목 = 헤지 비율 x 포트폴리오 베타. 헤지가 OFF 면 0 입니다. 어떤 수단을 쓸지는 이 도구가 정하지 않습니다."]

    if s.validation is not None:
        L += _validation_markdown(s.validation, s)

    L += ["", "---", DISCLAIMER, ""]
    return "\n".join(L)


def _validation_markdown(v: Validation, s: Snapshot) -> list[str]:
    L = ["", "## 7. 검증 (보조 자료)", ""]
    if v.returns.empty:
        return L + ["검증할 기간이 없습니다."]
    L.append(f"워크포워드: {v.returns.index[0]:%Y-%m} ~ {v.returns.index[-1]:%Y-%m} ({len(v.returns)}개월). "
             "매월 말 그 시점까지의 정보로 정한 비중을 다음 달 수익률에 적용했습니다.")
    if s.synthetic:
        L.append("합성 데이터 결과라서 실제 성과에 대해서는 아무것도 말해주지 않습니다. 계산이 의도대로 도는지만 봅니다.")
    L.append("")
    rows = [[_STRATEGY_KO[k], _pct(r["cagr"]), _pct(r["vol"]), _num(r["ret_vol"], 2, False), _pct(r["mdd"]),
             _pct(r["worst_month"])] for k, r in v.stats.iterrows()]
    L += _table(["", "연환산 수익률", "변동성", "수익/위험", "최대 낙폭", "최악의 달"], rows)
    L += [
        "",
        f"- TAA - 전략 비중: 연 {_pct(v.active_mean_annual, 2, True)}, Newey-West t = {_num(v.active_tstat, 2, False)}",
        f"- 연간 편도 회전율 {_pct(v.turnover_annual, 0)}, 리밸런싱한 달의 비율 {_pct(v.traded_share, 0)}",
        f"- 평균 현금 비중 {_pct(v.cash_mean)} (평상시 {_pct(v.cash_calm)}, 스트레스 {_pct(v.cash_stress)}, 최대 {_pct(v.cash_max)}). "
        f"스트레스 = {s.benchmark_name}가 이동평균 아래인 달 (전체의 {_pct(v.stress_share, 0)})",
        f"- 헤지가 켜져 있던 달의 비율 {_pct(v.hedge_on_share, 0)}",
    ]
    if v.hit_rate is not None:
        L.append(f"- 합성 데이터의 실제 국면과 일치율: 사분면 {_pct(v.hit_rate['quadrant'], 0)} (무작위 25%), "
                 f"성장 {_pct(v.hit_rate['growth'], 0)}, 물가 {_pct(v.hit_rate['inflation'], 0)} (무작위 50%)")
    a = v.model_agreement
    if a:
        L.append(f"- 규칙 기반과 HMM 의 방향이 같았던 달: 성장 {_pct(a['growth'], 0)}, 물가 {_pct(a['inflation'], 0)}, 둘 다 {_pct(a['both'], 0)} "
                 f"(평균 틸트 축소 배수 {a['mean_tilt_scale']:.2f})")
        if "hmm_hit_growth" in a:
            L.append(f"- 합성 정답 대비 HMM 일치율: 성장 {_pct(a['hmm_hit_growth'], 0)}, 물가 {_pct(a['hmm_hit_inflation'], 0)}")
    L += ["", "단계를 하나씩 더했을 때 (2~4단계는 거래비용 제외):", ""]
    names = _STEP_KO[s.method]
    rows = [[names[k], _pct(r["cagr"]), _pct(r["vol"]), _pct(r["mdd"])] for k, r in v.steps.iterrows()]
    L += _table(["단계", "연환산 수익률", "변동성", "최대 낙폭"], rows)

    if v.calibration:
        L += ["", "### 국면 확률 보정 점검", ""]
        if v.calibration_outcome == "truth":
            L.append("실현값: 합성 데이터의 숨은 국면 (정답). 예측 확률을 구간으로 나눠 구간별 평균 예측과 실제 빈도를 비교합니다.")
        else:
            L.append("실현값: 사후 판정 (동행·후행 지표의 기준월 z 를 앞뒤로 평균한 값이 양수인가). 정답이 아니라 "
                     "'나중에 자료가 다 나온 뒤의 판독'입니다. 같은 지표로 만든 판정이라 독립된 검증은 아닙니다.")
        L.append("")
        rows = [[c.name, str(c.n), f"{c.brier:.3f}", f"{c.brier_ref:.3f}", _num(c.skill, 2), f"{c.reliability:.3f}",
                 _pct(c.base_rate, 0)] for c in v.calibration]
        L += _table(["예측", "개월 수", "Brier", "기준선 Brier", "기술 점수", "신뢰도 항", "실현 빈도"], rows)
        L += ["", "기술 점수 = 1 - Brier / 기준선 (기준선은 항상 실현 빈도를 내는 예측). 0 보다 크면 기준선보다 낫다. "
              "신뢰도 항은 0 에 가까울수록 확률이 실제 빈도와 맞는다.", ""]
        head = ["예측 확률 구간"] + [c.name for c in v.calibration]
        first = v.calibration[0].table
        rows = []
        for i in range(len(first)):
            cells = [f"{first.loc[i, 'lo']:.0%}~{first.loc[i, 'hi']:.0%}"]
            for c in v.calibration:
                r = c.table.loc[i]
                cells.append("-" if r["n"] == 0 else f"{r['mean_pred']:.0%} -> {r['freq']:.0%} ({int(r['n'])})")
            rows.append(cells)
        L += _table(head, rows)
        L += ["", "칸의 뜻: 평균 예측 -> 실제 빈도 (개월 수). 두 값이 가까울수록 보정이 잘 된 것입니다."]

    if v.lead_lag is not None and len(v.lead_lag):
        L += ["", "### 어떤 지표가 앞서는가 (시차 상관)", ""]
        L.append("지표 z(그 달에 쓸 수 있던 값)와 k개월 뒤 동행 합성지수의 상관입니다. 상관이 가장 큰 k 가 그 지표가 앞서는 개월 수의 추정입니다. "
                 "전체 표본으로 계산한 사후 진단이고 신호에는 쓰지 않습니다.")
        if s.synthetic:
            L.append("합성 데이터에서는 선행 시차를 생성기에 직접 넣었으므로 이 표는 그 설정을 되찾는지만 보여줍니다.")
        L.append("")
        hs = [c for c in v.lead_lag.columns if c.startswith("h")]
        rows = [[_DIM_KO[r["dimension"]], r["name"], _TIMING_KO[r["timing"]]] + [_num(r[h]) for h in hs]
                + ["-" if pd.isna(r["best"]) else f"{int(r['best'])}개월"] for _, r in v.lead_lag.iterrows()]
        L += _table(["차원", "지표", "설정 구분"] + [f"k={h[1:]}" for h in hs] + ["상관 최대"], rows, "lll" + "r" * (len(hs) + 1))

    L += ["", "국면 라벨(그 달 말 기준)별 다음 달 자산군 평균 수익률 (연율, 기준통화):", ""]
    classes = list(v.regime_class_returns.columns)
    rows = [[QUADRANT_KO[q], str(int(v.regime_counts[q]))] + [_pct(v.regime_class_returns.loc[q, c], 0, True) for c in classes]
            for q in QUADRANTS]
    L += _table(["국면", "개월 수"] + classes, rows)
    return L


# --------------------------------------------------------------------------- terminal


def render_terminal(s: Snapshot, report_path: Path | None = None, json_path: Path | None = None) -> str:
    """터미널 요약. 표 대신 줄 단위로 적는다."""
    L = [f"macro-regime-taa | 기준일 {s.as_of:%Y-%m-%d} | {s.sources}"]
    if s.synthetic:
        L.append("(합성 데이터 데모: 실제 시장 상황과 무관)")
    L += [f"경고: {w}" for w in s.warnings]

    L += ["", "[요약]"]
    L += [f"  {line}" for line in headline(s)]

    L += ["", f"[국면] {QUADRANT_KO[s.regime]} | {_regime_change(s)}"]
    L.append(f"  P(성장 상승) {_pct(s.probs['p_growth_up'], 0)} (전월 {_pct(s.prev_probs['p_growth_up'], 0)})   "
             f"P(물가 상승) {_pct(s.probs['p_inflation_up'], 0)} (전월 {_pct(s.prev_probs['p_inflation_up'], 0)})")
    L.append("  " + " | ".join(f"{QUADRANT_SHORT[q]} {_pct(s.probs[q], 0)}" for q in QUADRANTS))

    L += ["", f"[방향] 지표가 향하는 곳 (최근 {s.direction.get('window', '-')}개월)"]
    L += [f"  {line}" for line in _direction_lines(s, max_leaders=3)]

    L += ["", "[모형 교차 확인] 규칙 기반 vs HMM"]
    L += [f"  {line}" for line in _model_lines(s)]

    L += ["", "[지표] 차원별 기여도 순"]
    for _, r in _sorted_drivers(s).iterrows():
        ref = "-" if pd.isna(r["ref_month"]) else f"{r['ref_month']:%Y-%m}"
        L.append(f"  {_DIM_KO[r['dimension']]} | {_TIMING_KO[r['timing']]} | {r['name']} | 기준월 {ref} | 변환값 {_value(r)} "
                 f"| z {_num(r['z'])} | 기여 {_num(r['contribution'])}")

    L += ["", f"[비중] 이번 달 목표 vs {s.compare_label}"]
    for t, r in s.weights.iterrows():
        L.append(f"  {t:<10} 전략 {_pct(r['strategic']):>6}  목표 {_pct(r['target']):>6}  보유 {_pct(r['compare']):>6}  "
                 f"차이 {_pp(r['diff']):>8}  추세 {_num(r['trend_score'], 2, False)}  {r['name']}")
    if s.risk:
        L += [f"  {line}" for line in _risk_lines(s)]
    elif len(s.canary):
        L.append("  카나리아: " + ", ".join(f"{t} {_pct(v, 1, True)}" for t, v in s.canary.items())
                 + f" -> 나쁜 자산 비율 {s.canary_bad:.0%}, 위험자산 비중 x {s.canary_scale:.2f}")
    L.append(f"  {s.rebalance_reason}")

    L += ["", f"[헤지] {s.benchmark_name}: {_hedge_headline(s)}"]
    L += [f"  - {line}" for line in s.hedge_reasons]
    if s.beta is not None and s.beta.assumed_weight > 0:
        L.append(f"  - 베타: 비중 {_pct(s.beta.assumed_weight)} 은 추정하지 못해 가정값을 썼습니다")

    v = s.validation
    if v is not None and not v.returns.empty:
        L += ["", f"[검증] 워크포워드 {v.returns.index[0]:%Y-%m} ~ {v.returns.index[-1]:%Y-%m} ({len(v.returns)}개월, 보조 자료)"]
        for k, r in v.stats.iterrows():
            L.append(f"  {_STRATEGY_KO[k]}: 연 {_pct(r['cagr'])}, 변동성 {_pct(r['vol'])}, 최대 낙폭 {_pct(r['mdd'])}")
        L.append(f"  TAA - 전략 비중: 연 {_pct(v.active_mean_annual, 2, True)} (Newey-West t = {_num(v.active_tstat, 2, False)})")
        L.append(f"  평균 현금 비중 {_pct(v.cash_mean)} (평상시 {_pct(v.cash_calm)}, 스트레스 {_pct(v.cash_stress)}), "
                 f"연간 편도 회전율 {_pct(v.turnover_annual, 0)}")
        if v.hit_rate is not None:
            L.append(f"  합성 국면 일치율: 사분면 {_pct(v.hit_rate['quadrant'], 0)}, 성장 {_pct(v.hit_rate['growth'], 0)}, "
                     f"물가 {_pct(v.hit_rate['inflation'], 0)}")
        if v.calibration:
            L.append("  보정 (Brier 기술 점수): " + ", ".join(f"{c.name} {_num(c.skill, 2)}" for c in v.calibration))

    L.append("")
    if report_path is not None:
        L.append(f"리포트: {report_path}")
    if json_path is not None:
        L.append(f"JSON: {json_path}")
    L.append(DISCLAIMER)
    return "\n".join(L)


def write_report(s: Snapshot, out_dir: str | Path) -> Path:
    """마크다운 리포트를 ``out_dir`` 에 쓴다. 파일명에 기준일이 들어간다."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    suffix = "_demo" if s.synthetic else ""
    path = out / f"macro_regime_taa_{s.as_of:%Y-%m-%d}{suffix}.md"
    path.write_text(render_markdown(s), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- JSON


def _clean(x: Any) -> Any:
    """JSON 으로 쓸 수 있는 값으로 바꾼다 (NaN -> null, numpy/pandas 형 -> 파이썬 기본형)."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, pd.Series):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (pd.Timestamp,)):
        return x.strftime("%Y-%m-%d")
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else round(float(x), 6)
    return x


def to_json(s: Snapshot, report_path: Path | str | None = None) -> dict:
    """저장소 공통 형식의 딕셔너리 (CONVENTIONS.md "기계가 읽는 출력"). 금액은 들어가지 않는다."""
    d = s.direction
    h = s.hedge
    signals: dict[str, Any] = {
        "regime": {
            "label": s.regime,
            "label_ko": QUADRANT_SHORT[s.regime],
            "months_in_regime": s.months_in_regime,
            "prev_label": s.prev_regime,
            "p_growth_up": s.probs["p_growth_up"],
            "p_inflation_up": s.probs["p_inflation_up"],
            "quadrant_probs": {q: s.probs[q] for q in QUADRANTS},
        },
        "direction": {
            "window_months": d.get("window"),
            **{dim: {k: d["dimensions"][dim][k] for k in ("level", "change", "leading", "coincident", "gap", "label")}
               for dim in DIMENSIONS if d},
            "leading_regime": d.get("leading_regime"),
            "leaders": d.get("leaders", []),
        },
        "model_check": (
            {"available": False} if not s.model.get("available") else {
                "available": True,
                "hmm_regime": s.model["regime"],
                "hmm_quadrant_probs": {q: s.model["probs"][q] for q in QUADRANTS},
                "hmm_forecast_horizon_months": s.model["horizon"],
                "hmm_forecast_probs": {q: s.model["forecast"][q] for q in QUADRANTS},
                "agreement": s.model["verdict"],
                "same_direction": s.model["same"],
                "disagreement": s.model["disagreement"],
                "tilt_scale": s.model["tilt_scale"],
            }
        ),
        "risk_budget": {"method": s.method, **s.risk},
        "rebalance": {
            "action": "rebalance" if s.rebalance else "hold",
            "one_way_distance": s.turnover,
            "band": s.band,
            "trade_fraction": s.trade_fraction,
            "reason": s.rebalance_reason,
            "compare_with": s.compare_label,
            "biggest_changes": {t: v for t, v in _biggest_changes(s, 5)},
            "weights_after_trade": s.after_trade if s.after_trade is not None else {},
        },
        "hedge": {
            "benchmark": s.benchmark_name,
            "on": bool(h["on"]),
            "ratio": float(h["ratio"]),
            "votes": int(h["votes"]),
            "conditions": {"trend": bool(h["c_trend"]), "drawdown": bool(h["c_drawdown"]), "growth": bool(h["c_growth"])},
            "months_on": int(h["months_on"]),
            "portfolio_beta": None if s.beta is None else s.beta.portfolio_beta,
            "hedge_notional": None if s.beta is None else s.hedge_notional,
            "sizing": "ratio x portfolio beta (평가액 대비)" if s.beta is not None else "ratio (한국 주식 익스포저 대비)",
        },
    }
    v = s.validation
    if v is not None and not v.returns.empty:
        signals["validation"] = {
            "months": len(v.returns),
            "active_annual": v.active_mean_annual,
            "active_tstat": v.active_tstat,
            "turnover_annual": v.turnover_annual,
            "cash_mean": v.cash_mean,
            "cash_calm": v.cash_calm,
            "cash_stress": v.cash_stress,
            "calibration_outcome": v.calibration_outcome,
            "calibration": {c.name: {"brier": c.brier, "skill": c.skill, "n": c.n} for c in v.calibration},
        }
    warnings = list(s.warnings)
    if s.synthetic:
        warnings.insert(0, "합성 데이터 데모입니다. 실제 시장 상황과 무관합니다.")
    warnings.append(DISCLAIMER)
    payload = {
        "schema": JSON_SCHEMA,
        "project": PROJECT,
        "as_of": s.as_of.strftime("%Y-%m-%d"),
        "data_source": s.data_source,
        "headline": headline(s),
        "signals": signals,
        "weights": {t: float(w) for t, w in s.weights["target"].items()},
        "warnings": warnings,
        "report_path": None if report_path is None else str(report_path),
    }
    return _clean(payload)


def write_json(s: Snapshot, path: str | Path, report_path: Path | str | None = None) -> Path:
    """:func:`to_json` 결과를 파일로 쓴다."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(to_json(s, report_path), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out
