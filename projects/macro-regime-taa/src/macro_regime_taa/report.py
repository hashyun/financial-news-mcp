"""기준일 스냅샷과 리포트(터미널 요약, 마크다운).

주 출력은 '지금' 신호다: 국면과 확률, 그 근거 지표, 목표 비중과 전월 대비 변화, 헤지 신호.
검증 결과는 맨 뒤에 보조 자료로만 붙인다.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import QUADRANTS, Config
from .hedge import explain
from .pipeline import MarketData, Signals
from .regime import QUADRANT_KO, QUADRANT_SHORT, drivers
from .taa import one_way_turnover
from .validation import Validation

DISCLAIMER = "이 리포트는 투자 권유가 아니라 계산 결과입니다."
_DIM_KO = {"growth": "성장", "inflation": "물가"}
_STEP_KO = {"strategic": "1. 전략 비중", "tilt": "2. + 국면 틸트", "trend": "3. + 추세 필터",
            "canary_bounds": "4. + 카나리아, 상·하한 (목표 비중)", "band_costs": "5. + 회전율 밴드, 거래비용 (보유 비중)"}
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
        if turnover >= cfg.taa.turnover_band:
            reason = f"편도 회전율 {turnover:.1%} >= 밴드 {cfg.taa.turnover_band:.1%} -> 목표 비중으로 리밸런싱"
        elif outside:
            reason = f"편도 회전율 {turnover:.1%} < 밴드지만 보유 비중이 상·하한을 벗어남 -> 리밸런싱"
        else:
            reason = f"편도 회전율 {turnover:.1%} < 밴드 {cfg.taa.turnover_band:.1%} -> 이번 달은 유지"
    else:
        turnover, rebalance, reason = float("nan"), True, "비교할 전월 비중이 없음 -> 목표 비중으로 시작"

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
    return Snapshot(
        as_of=as_of,
        synthetic="synthetic" in (d.price_source, d.macro_source),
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
    return f"{row['value']:.1f}"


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


def render_markdown(s: Snapshot) -> str:
    """마크다운 리포트 전문."""
    L: list[str] = [f"# 매크로 국면 TAA 리포트 ({s.as_of:%Y-%m-%d} 기준)", ""]
    L.append(f"> {DISCLAIMER}")
    if s.synthetic:
        L.append("> 합성 데이터(시드 고정 난수)로 만든 데모입니다. 실제 시장 상황과 무관합니다.")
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

    L += ["", "## 2. 국면을 만든 지표", ""]
    L.append("z는 모멘텀을 과거 변동 폭으로 나눈 값(부호 반영, 양수면 그 차원이 올라가는 쪽)이고, "
             "기여도를 차원별로 더하면 평활 전 합성지수가 됩니다.")
    L.append("")
    rows = []
    for _, r in _sorted_drivers(s).iterrows():
        ref = "-" if pd.isna(r["ref_month"]) else f"{r['ref_month']:%Y-%m}"
        rows.append([_DIM_KO[r["dimension"]], f"{r['name']} ({r['region']})", ref, _value(r), _num(r["z"]),
                     _num(r["contribution"])])
    L += _table(["차원", "지표", "쓰인 기준월", "변환값", "z", "기여도"], rows, "llrrrr")

    L += ["", "## 3. 목표 비중", ""]
    L.append(f"**{s.rebalance_reason}**")
    L.append("")
    rows = []
    for t, r in s.weights.iterrows():
        rows.append([f"{t} ({r['name']})", _pct(r["strategic"]), _num(r["multiplier"], 2, False),
                     _num(r["trend_score"], 1, False), _pct(r["prev_target"]), _pct(r["target"]),
                     _pct(r["compare"]), _pp(r["diff"])])
    L += _table(["자산", "전략", "국면 배수", "추세 점수", "전월 목표", "이번 달 목표", s.compare_label, "목표 - 보유"], rows)
    L.append("")
    if len(s.canary):
        parts = ", ".join(f"{t} {_pct(v, 1, True)}" for t, v in s.canary.items())
        L.append(f"- 카나리아(13612W 모멘텀): {parts} -> 나쁜 자산 비율 {s.canary_bad:.0%}, "
                 f"위험자산 비중 x {s.canary_scale:.2f}")
    off = [t for t, v in s.weights["trend_score"].items() if v == 0]
    half = [t for t, v in s.weights["trend_score"].items() if v == 0.5]
    L.append(f"- 추세 점수 0 (비중 0): {', '.join(off) if off else '없음'} / 0.5 (절반): {', '.join(half) if half else '없음'}")
    L.append("- 추세·카나리아로 빠진 비중은 현금 자산으로 갑니다.")

    h = s.hedge
    L += ["", f"## 4. 헤지 신호 ({s.benchmark_name})", ""]
    state = "ON" if bool(h["on"]) else "OFF"
    L.append(f"**헤지 {state}**, 권고 헤지 비율 {_pct(h['ratio'], 0)} (한국 주식 익스포저 대비)")
    L.append("")
    L += [f"- {line}" for line in s.hedge_reasons]

    if s.validation is not None:
        L += _validation_markdown(s.validation, s)

    L += ["", "---", DISCLAIMER, ""]
    return "\n".join(L)


def _validation_markdown(v: Validation, s: Snapshot) -> list[str]:
    L = ["", "## 5. 검증 (보조 자료)", ""]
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
        f"- 헤지가 켜져 있던 달의 비율 {_pct(v.hedge_on_share, 0)}",
    ]
    if v.hit_rate is not None:
        L.append(f"- 합성 데이터의 실제 국면과 일치율: 사분면 {_pct(v.hit_rate['quadrant'], 0)} (무작위 25%), "
                 f"성장 {_pct(v.hit_rate['growth'], 0)}, 물가 {_pct(v.hit_rate['inflation'], 0)} (무작위 50%)")
    L += ["", "단계를 하나씩 더했을 때 (2~4단계는 거래비용 제외):", ""]
    rows = [[_STEP_KO[k], _pct(r["cagr"]), _pct(r["vol"]), _pct(r["mdd"])] for k, r in v.steps.iterrows()]
    L += _table(["단계", "연환산 수익률", "변동성", "최대 낙폭"], rows)
    L += ["", "국면 라벨(그 달 말 기준)별 다음 달 자산군 평균 수익률 (연율, 기준통화):", ""]
    classes = list(v.regime_class_returns.columns)
    rows = [[QUADRANT_KO[q], str(int(v.regime_counts[q]))] + [_pct(v.regime_class_returns.loc[q, c], 0, True) for c in classes]
            for q in QUADRANTS]
    L += _table(["국면", "개월 수"] + classes, rows)
    return L


def render_terminal(s: Snapshot, report_path: Path | None = None) -> str:
    """터미널 요약. 표 대신 줄 단위로 적는다."""
    L = [f"macro-regime-taa | 기준일 {s.as_of:%Y-%m-%d} | {s.sources}"]
    if s.synthetic:
        L.append("(합성 데이터 데모: 실제 시장 상황과 무관)")
    L += [f"경고: {w}" for w in s.warnings]

    L += ["", f"[국면] {QUADRANT_KO[s.regime]} | {_regime_change(s)}"]
    L.append(f"  P(성장 상승) {_pct(s.probs['p_growth_up'], 0)} (전월 {_pct(s.prev_probs['p_growth_up'], 0)})   "
             f"P(물가 상승) {_pct(s.probs['p_inflation_up'], 0)} (전월 {_pct(s.prev_probs['p_inflation_up'], 0)})")
    L.append("  " + " | ".join(f"{QUADRANT_SHORT[q]} {_pct(s.probs[q], 0)}" for q in QUADRANTS))

    L += ["", "[지표] 차원별 기여도 순"]
    for _, r in _sorted_drivers(s).iterrows():
        ref = "-" if pd.isna(r["ref_month"]) else f"{r['ref_month']:%Y-%m}"
        L.append(f"  {_DIM_KO[r['dimension']]} | {r['name']} | 기준월 {ref} | 변환값 {_value(r)} | z {_num(r['z'])} "
                 f"| 기여 {_num(r['contribution'])}")

    L += ["", f"[비중] 이번 달 목표 vs {s.compare_label}"]
    for t, r in s.weights.iterrows():
        L.append(f"  {t:<10} 전략 {_pct(r['strategic']):>6}  목표 {_pct(r['target']):>6}  보유 {_pct(r['compare']):>6}  "
                 f"차이 {_pp(r['diff']):>8}  추세 {_num(r['trend_score'], 1, False)}  {r['name']}")
    if len(s.canary):
        L.append("  카나리아: " + ", ".join(f"{t} {_pct(v, 1, True)}" for t, v in s.canary.items())
                 + f" -> 나쁜 자산 비율 {s.canary_bad:.0%}, 위험자산 비중 x {s.canary_scale:.2f}")
    L.append(f"  {s.rebalance_reason}")

    h = s.hedge
    L += ["", f"[헤지] {s.benchmark_name}: {'ON' if bool(h['on']) else 'OFF'} | 권고 헤지 비율 {_pct(h['ratio'], 0)}"]
    L += [f"  - {line}" for line in s.hedge_reasons]

    v = s.validation
    if v is not None and not v.returns.empty:
        L += ["", f"[검증] 워크포워드 {v.returns.index[0]:%Y-%m} ~ {v.returns.index[-1]:%Y-%m} ({len(v.returns)}개월, 보조 자료)"]
        for k, r in v.stats.iterrows():
            L.append(f"  {_STRATEGY_KO[k]}: 연 {_pct(r['cagr'])}, 변동성 {_pct(r['vol'])}, 최대 낙폭 {_pct(r['mdd'])}")
        L.append(f"  TAA - 전략 비중: 연 {_pct(v.active_mean_annual, 2, True)} (Newey-West t = {_num(v.active_tstat, 2, False)})")
        if v.hit_rate is not None:
            L.append(f"  합성 국면 일치율: 사분면 {_pct(v.hit_rate['quadrant'], 0)}, 성장 {_pct(v.hit_rate['growth'], 0)}, "
                     f"물가 {_pct(v.hit_rate['inflation'], 0)}")

    L.append("")
    if report_path is not None:
        L.append(f"리포트: {report_path}")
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
