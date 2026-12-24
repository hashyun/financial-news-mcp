"""여러 시드의 합성 세계에서 워크포워드를 돌려 요약한다 (설계 검증용).

합성 데이터의 수익률은 실제 성과에 대해 아무것도 말해주지 않는다. 이 모듈이 답하려는 질문은 둘이다.
- 층을 하나 더할 때마다 수익률·현금 비중·회전율이 어떻게 바뀌는가 (어느 층이 값을 깎는가).
- 한 시드에 맞춘 결과가 아닌가. 파라미터를 고를 때 본 시드와 보고할 때 쓰는 시드를 나눈다.

``python -m macro_regime_taa seeds`` 로 README 의 표를 다시 만들 수 있다.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from .config import DEMO_OVERRIDES, deep_merge, load_config
from .pipeline import build_signals, load_market_data
from .validation import walk_forward

#: 파라미터를 고를 때 본 시드와 결과를 보고하는 시드. 겹치지 않는다.
TUNING_SEEDS: tuple[int, ...] = tuple(range(1, 13))
REPORT_SEEDS: tuple[int, ...] = tuple(range(101, 125))


def run_seed(seed: int, overrides: Mapping[str, Any] | None = None) -> dict[str, float]:
    """시드 하나의 워크포워드 요약."""
    over = deep_merge(DEMO_OVERRIDES, {"data": {"synthetic_seed": int(seed)}})
    if overrides:
        over = deep_merge(over, overrides)
    cfg = load_config(None, over)
    data = load_market_data(cfg)
    signals = build_signals(data, cfg)
    v = walk_forward(signals, data, cfg)
    steps = v.steps["cagr"]
    row = {
        "seed": float(seed),
        "strategic": float(v.stats.loc["strategic", "cagr"]),
        "taa": float(v.stats.loc["taa", "cagr"]),
        "active": v.active_mean_annual,
        "tstat": v.active_tstat,
        "d_tilt": float(steps["tilt"] - steps["strategic"]),
        "d_trend": float(steps["trend"] - steps["tilt"]),
        "d_budget": float(steps["canary_bounds"] - steps["trend"]),
        "d_trading": float(steps["band_costs"] - steps["canary_bounds"]),
        "vol_taa": float(v.stats.loc["taa", "vol"]),
        "vol_strategic": float(v.stats.loc["strategic", "vol"]),
        "mdd_taa": float(v.stats.loc["taa", "mdd"]),
        "mdd_strategic": float(v.stats.loc["strategic", "mdd"]),
        "retvol_taa": float(v.stats.loc["taa", "ret_vol"]),
        "retvol_strategic": float(v.stats.loc["strategic", "ret_vol"]),
        "cash": v.cash_mean,
        "cash_calm": v.cash_calm,
        "cash_stress": v.cash_stress,
        "cash_max": v.cash_max,
        "turnover": v.turnover_annual,
        "hedge_on": v.hedge_on_share,
        "hit_quadrant": v.hit_rate["quadrant"] if v.hit_rate else float("nan"),
        "hit_growth": v.hit_rate["growth"] if v.hit_rate else float("nan"),
        "hit_inflation": v.hit_rate["inflation"] if v.hit_rate else float("nan"),
    }
    for c in v.calibration:
        key = ("rule" if c.name.startswith("규칙") else "hmm") + ("_g" if "성장" in c.name else "_i")
        row[f"brier_{key}"] = c.brier
        row[f"skill_{key}"] = c.skill
    if v.model_agreement:
        for k in ("both", "hmm_hit_growth", "hmm_hit_inflation", "rule_right_when_differ_growth", "mean_tilt_scale"):
            row[f"model_{k}"] = v.model_agreement.get(k, float("nan"))
    return row


def run_seeds(seeds: Iterable[int], overrides: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """시드별 요약표 (색인: seed)."""
    frame = pd.DataFrame([run_seed(s, overrides) for s in seeds])
    frame["seed"] = frame["seed"].astype(int)
    return frame.set_index("seed")


def summarise(frame: pd.DataFrame) -> dict[str, float]:
    """시드 평균과 "전략 비중보다 나았던 시드 수"."""
    n = len(frame)
    active = frame["active"]
    se = float(active.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return {
        "n_seeds": float(n),
        "active_mean": float(active.mean()),
        "active_se": se,
        "active_t_across_seeds": float(active.mean() / se) if se and se > 0 else float("nan"),
        "wins": float((active > 0).sum()),
        "tilt_helped": float((frame["d_tilt"] > 0).sum()),
        "trend_helped": float((frame["d_trend"] > 0).sum()),
        "budget_helped": float((frame["d_budget"] > 0).sum()),
        "d_tilt": float(frame["d_tilt"].mean()),
        "d_trend": float(frame["d_trend"].mean()),
        "d_budget": float(frame["d_budget"].mean()),
        "d_trading": float(frame["d_trading"].mean()),
        "cash": float(frame["cash"].mean()),
        "cash_calm": float(frame["cash_calm"].mean()),
        "cash_stress": float(frame["cash_stress"].mean()),
        "cash_max": float(frame["cash_max"].max()),
        "turnover": float(frame["turnover"].mean()),
        "turnover_max": float(frame["turnover"].max()),
        "vol_taa": float(frame["vol_taa"].mean()),
        "vol_strategic": float(frame["vol_strategic"].mean()),
        "mdd_taa": float(frame["mdd_taa"].mean()),
        "mdd_strategic": float(frame["mdd_strategic"].mean()),
        "retvol_taa": float(frame["retvol_taa"].mean()),
        "retvol_strategic": float(frame["retvol_strategic"].mean()),
        "mdd_better": float((frame["mdd_taa"] > frame["mdd_strategic"]).sum()),
    }


def render(summary: Mapping[str, float], title: str) -> str:
    """요약 한 덩어리를 터미널용 글로."""
    n = int(summary["n_seeds"])
    lines = [
        f"[{title}] 시드 {n}개",
        f"  TAA - 전략 비중: 평균 연 {summary['active_mean']:+.2%} (시드 간 표준오차 {summary['active_se']:.2%}, "
        f"t = {summary['active_t_across_seeds']:.2f}), 전략 비중보다 높은 시드 {int(summary['wins'])}/{n}",
        f"  층별 연환산 수익률 변화: 틸트 {summary['d_tilt']:+.2%} ({int(summary['tilt_helped'])}/{n} 에서 +), "
        f"추세 {summary['d_trend']:+.2%} ({int(summary['trend_helped'])}/{n}), "
        f"위험 예산·카나리아·한도 {summary['d_budget']:+.2%} ({int(summary['budget_helped'])}/{n}), "
        f"밴드·거래비용 {summary['d_trading']:+.2%}",
        f"  현금 비중: 평균 {summary['cash']:.1%} (평상시 {summary['cash_calm']:.1%}, 스트레스 {summary['cash_stress']:.1%}, "
        f"최대 {summary['cash_max']:.1%})",
        f"  연간 편도 회전율: 평균 {summary['turnover']:.0%}, 시드 최대 {summary['turnover_max']:.0%}",
        f"  변동성 TAA {summary['vol_taa']:.1%} / 전략 {summary['vol_strategic']:.1%}, "
        f"최대 낙폭 TAA {summary['mdd_taa']:.1%} / 전략 {summary['mdd_strategic']:.1%} "
        f"(낙폭이 더 얕은 시드 {int(summary['mdd_better'])}/{n}), "
        f"수익/위험 TAA {summary['retvol_taa']:.2f} / 전략 {summary['retvol_strategic']:.2f}",
    ]
    return "\n".join(lines)
