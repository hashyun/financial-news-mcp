"""Machine-readable output for ``report --json <path>`` (format in CONVENTIONS.md).

Only ratios and weights go in; no money amounts and nothing that identifies
an account.  ``portfolio-hub`` reads this file and nothing else from this
project.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import Analysis
from .report import REGIME_KO, _get, _level_label, pct, regime_verdict

SCHEMA = 1
PROJECT = "tail-risk-allocation"


def _clean(obj):
    """JSON-safe copy: numpy scalars to Python, NaN to null, infinity to the string "inf"."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, pd.Series):
        return _clean(obj.to_dict())
    if isinstance(obj, (pd.Timestamp,)):
        return f"{obj:%Y-%m-%d}"
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if math.isnan(v):
            return None
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return round(v, 6)
    return obj


def _ko(regime: str) -> str:
    return REGIME_KO.get(regime, regime)


def _weights_by_method(tab: pd.DataFrame, method: str, assets: list[str]) -> dict[str, float]:
    return {x: float(tab.loc[method, x]) for x in assets} if method in tab.index else {}


def _tail_line(a: Analysis) -> tuple[str, dict]:
    """Second headline line: portfolio (or benchmark asset) tail loss now against the calm regime."""
    q = float(a.config["evt"]["levels"][0])
    calm = a.regimes.names[0]
    cur = a.regime_info["current"]
    if a.portfolio is not None:
        p = a.portfolio
        tab = p.risk_shrunk if not p.risk_shrunk.empty else p.risk
        who = "내 포트폴리오"
        now = float(tab.loc[(p.current, q), "ES"]) if (p.current, q) in tab.index else float("nan")
        base = float(tab.loc[(p.calm, q), "ES"]) if (p.calm, q) in tab.index else float("nan")
        cur = p.current
    else:
        name = list(a.assets)[0]
        t = a.assets[name].table
        who = name
        now = float(_get(t.loc[cur], f"ES_{q}_s", _get(t.loc[cur], f"ES_{q}")))
        base = float(_get(t.loc[calm], f"ES_{q}_s", _get(t.loc[calm], f"ES_{q}")))
    ratio = now / base if base and not math.isnan(base) and not math.isnan(now) else float("nan")
    if cur == calm:
        line = f"{who} 1일 ES {_level_label(q)}: {pct(now)} (지금이 평온 국면)"
    else:
        line = f"{who} 1일 ES {_level_label(q)}: 지금 국면 평균 {pct(now)} vs 평온 국면 {pct(base)} ({ratio:.2f}배)"
    return line, {"who": who, "level": q, "es_now": now, "es_calm": base, "ratio_now_over_calm": ratio}


def _shift_line(a: Analysis, assets: list[str]) -> tuple[str, dict]:
    """Third headline line: how tail-risk-budget weights differ from the calm regime's."""
    calm = a.regimes.names[0]
    cur = a.regime_info["current"]
    other = cur if cur != calm else a.regimes.names[-1]
    w_calm = _weights_by_method(a.weights_by_regime.get(calm, pd.DataFrame()), "tail_risk_budget", assets)
    w_other = _weights_by_method(a.weights_by_regime.get(other, pd.DataFrame()), "tail_risk_budget", assets)
    if not w_calm or not w_other:
        return "꼬리위험 예산 비중: 국면별 비교를 계산하지 못함", {}
    shift = {x: w_other[x] - w_calm[x] for x in assets}
    order = sorted(assets, key=lambda x: -abs(shift[x]))
    top = [x for x in order if abs(shift[x]) >= 0.005][:3]
    moves = ", ".join(f"{x} {100 * shift[x]:+.1f}%p" for x in top) if top else "0.5%p 넘는 이동 없음"
    prefix = ("꼬리위험 예산 비중, 평온 국면 대비" if cur != calm
              else f"지금은 평온 국면. {_ko(other)} 국면이 되면 꼬리위험 예산 비중")
    return f"{prefix}: {moves}", {"compared_regime": other, "calm_regime": calm, "shift": shift}


def build_json(a: Analysis, report_path: str | Path | None = None) -> dict:
    """Assemble the JSON document (see CONVENTIONS.md, "기계가 읽는 출력")."""
    info = a.regime_info
    assets = list(a.returns.columns)
    q = float(a.config["evt"]["levels"][0])
    cur, calm = info["current"], a.regimes.names[0]
    changed = info["previous"] != cur
    line1 = (f"불확실성 국면: {_ko(cur)} "
             f"({info['lookback_days']}영업일 전 {_ko(info['previous'])}"
             f"{'에서 바뀜' if changed else ', 변화 없음'}, 백분위 {pct(info['previous_percentile'], 0)}→"
             f"{pct(info['percentile'], 0)}, {info['run_length']}영업일째)")
    line2, tail_sig = _tail_line(a)
    line3, shift_sig = _shift_line(a, assets)

    lv = f"{100 * q:g}".replace(".", "_")  # 0.99 -> "99", 0.995 -> "99_5"
    tails = {}
    for name, at in a.assets.items():
        t = at.table
        c, k = t.loc[cur], t.loc[calm]
        tails[name] = {
            "threshold_quantile": at.choice.quantile, "threshold_method": at.choice.method,
            "threshold_all_rejected": at.choice.all_rejected,
            "xi_now": _get(c, "xi_s", c["xi"]), "xi_now_own_fit": c["xi"],
            f"var{lv}_now": _get(c, f"VaR_{q}_s", _get(c, f"VaR_{q}")),
            f"es{lv}_now": _get(c, f"ES_{q}_s", _get(c, f"ES_{q}")),
            f"es{lv}_calm": _get(k, f"ES_{q}_s", _get(k, f"ES_{q}")),
            f"es{lv}_smooth_model_now": at.smooth_now.get(f"ES_{q}", float("nan")),
            f"es{lv}_next_day_conditional": float(at.conditional.loc[q, "ES"]),
            "regime_difference_p_shift": (at.shift or {}).get("joint", float("nan")),
            "regime_difference_p_bootstrap": at.tests[0].pvalue_boot,
        }

    up = a.update
    proposal = up.get("proposal", up.get("target"))
    weights = {x: float(proposal[x]) for x in assets} if proposal is not None else {}
    w_sig = {
        "method": "tail_risk_budget", "level": float(a.config["allocation"]["level"]),
        "target": up.get("target"), "previous": up.get("previous"), "proposal": proposal,
        "previous_source": up.get("source", ""), "turnover_to_target": up.get("turnover_full"),
        "turnover_used": up.get("turnover_used"),
        "change_within_bootstrap_noise": up.get("within_noise"),
        "erc_vol": _weights_by_method(a.weights_current, "erc_vol", assets),
        "min_cvar_diversified": _weights_by_method(a.weights_current, "min_cvar_div", assets),
        "tail_risk_budget_minus_erc": a.why["diff"] if not a.why.empty else None,
        "difference_is_noise": ({x: bool(a.stability.diffs.loc[("tail_risk_budget - erc_vol", x), "noise"])
                                 for x in assets} if a.stability is not None and not a.stability.diffs.empty else None),
        "es_share_at_erc_weights": a.why["es_share_at_erc"] if not a.why.empty else None,
        "regime_shift": shift_sig,
    }

    portfolio = None
    if a.portfolio is not None:
        p = a.portfolio
        top = p.contributions["ES_share_current"].sort_values(ascending=False).head(3)
        portfolio = {**tail_sig, "regime_difference_p_shift": p.shift_p,
                     f"es{lv}_next_day_conditional": float(p.conditional.loc[q, "ES"]),
                     "top_tail_contributors": [{"name": str(n), "es_share": float(v),
                                                "weight": float(p.contributions.loc[n, "weight"])}
                                               for n, v in top.items()],
                     "es_by_engine": {e: float(p.engines.loc[e, f"ES_{q}"]) for e in p.engines.index}
                     if not p.engines.empty else None}

    backtest = {}
    for label, wf in a.walkforward.items():
        s = wf.summary
        keep = s[s["method"].isin(["evt", "garch_evt", "regime_evt", "regime_shrunk", "regime_smooth"])]
        backtest[label] = [{"method": r.method, "level": r.level, "expected": r.expected,
                            "violations": int(r.violations), "kupiec_p": getattr(r, "kupiec_p_exact", float("nan")),
                            "z2_p": getattr(r, "z2_p", float("nan")), "mcneil_frey_p": getattr(r, "mf_p", float("nan")),
                            "tick_loss_vs_plain_evt": getattr(r, "tick_vs_evt", float("nan")),
                            "dm_p": getattr(r, "dm_p", float("nan"))} for r in keep.itertuples()]

    warnings = []
    if a.demo or a.data_source == "synthetic":
        warnings.append("합성 데이터로 계산한 결과다. 실제 시장 데이터가 아니다.")
    warnings += list(a.warnings)
    weak = [n for n, at in a.assets.items() if not (at.shift or {}).get("joint", 1.0) <= 0.05]
    if weak:
        warnings.append("국면 간 꼬리 차이가 시계열 의존을 반영한 검정에서 유의하지 않은 자산: " + ", ".join(weak))
    sh = a.shrinkage.get("regime_shrunk")
    if sh is not None and math.isinf(sh.lam_gpd) and math.isinf(sh.lam_rate):
        warnings.append("표본 외 점수로는 국면을 나누지 않는 편이 나았다. 국면별 수치는 전체 표본 수치와 같다.")
    warnings += [f"표본 외 검증 - {v}" for v in regime_verdict(a)]
    if a.stability is not None and not a.stability.diffs.empty and bool(a.stability.diffs["noise"].all()):
        warnings.append("꼬리위험 예산과 변동성 ERC의 비중 차이가 모든 자산에서 부트스트랩 잡음 범위 안이다.")
    warnings.append("국면 경계와 국면별 수치는 표본 내 추정이다. 1일 손실 기준이고 거래비용·세금은 없다.")

    doc = {
        "schema": SCHEMA,
        "project": PROJECT,
        "as_of": f"{a.asof:%Y-%m-%d}",
        "data_source": a.data_source,
        "headline": [line1, line2, line3],
        "signals": {
            "regime": {"current": cur, "current_ko": _ko(cur), "previous": info["previous"],
                       "previous_date": info["previous_date"], "changed": changed,
                       "run_length_days": info["run_length"], "percentile": info["percentile"],
                       "previous_percentile": info["previous_percentile"], "index_series": info["series"],
                       "index_smoothed": info["smoothed"], "cut_points": info["cuts"]},
            "shrinkage": {k: {"lam_gpd": v.lam_gpd, "lam_rate": v.lam_rate, "source": v.source}
                          for k, v in a.shrinkage.items()},
            "tail": tail_sig,
            "tails_by_asset": tails,
            "portfolio": portfolio,
            "weights": w_sig,
            "dependence": {
                "t_copula_nu": {k: {"nu": v.nu, "ci": list(v.nu_ci)} for k, v in a.copulas.items()},
                "joint_loss_vs_gain": a.asymmetry.set_index("regime").to_dict("index") if not a.asymmetry.empty else {},
                "es_by_engine": a.engines.to_dict("records") if not a.engines.empty else [],
            },
            "backtest": backtest,
        },
        "weights": weights,
        "warnings": warnings,
        "report_path": str(report_path) if report_path is not None else None,
    }
    return _clean(doc)


def write_json(a: Analysis, path: str | Path, report_path: str | Path | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_json(a, report_path), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    return path


def read_previous(path: str | Path) -> dict | None:
    """The JSON of an earlier run at ``path`` (for the turnover-aware update), or None."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) and doc.get("project") == PROJECT else None
