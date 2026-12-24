"""Machine-readable output (CONVENTIONS.md, "기계가 읽는 출력"). Ratios and weights only: no money amounts."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .analysis import Analysis, WhatIf
from .config import CASH
from .report import _hist, _lv, best_trim, headline, top_driver, whatif_headline, whatif_metrics

SCHEMA = 1
PROJECT = "risk-attribution"


def _clean(obj: Any) -> Any:
    """Plain JSON types; NaN/inf become null; floats are rounded to 6 decimals."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (pd.Series,)):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m-%d")
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), 6) if math.isfinite(float(obj)) else None
    return obj


def _key(a: Analysis, ticker: str) -> str:
    """Tickers as keys with real data; the made-up display names when the data is synthetic."""
    return a.label(ticker) if a.synthetic else ticker


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def _detail(a: Analysis) -> dict[str, Any]:
    e = a.exposure
    held = [t for t in a.weights.index if a.weights[t] > 0]
    h = a.holdings
    out: dict[str, Any] = {
        "cash_weight": a.cash,
        "holdings": {_key(a, t): {**({} if a.synthetic else {"name": a.label(t)}),
                                  "weight": round(float(h.loc[t, "weight"]), 3), "beta": h.loc[t, "beta"],
                                  "vol_share": h.loc[t, "vol_pct"], "es_share": h.loc[t, "es_pct"],
                                  "trim_step": a.trim.loc[t, "step"], "trim_d_es": h.loc[t, "trim_d_es"],
                                  "trim_d_vol": h.loc[t, "trim_d_vol"]} for t in held},
        "concentration": {k: e[k] for k in ("hhi", "effective_n", "top1_weight", "top3_weight", "n_holdings")},
        "exposure": {k: e[k] for k in ("beta", "correlation", "vol_portfolio", "vol_benchmark", "tracking_error", "residual_vol")},
        "model_vol": a.model_vol, "shrinkage": a.shrinkage, "window_days": a.window, "sample_days": a.n_obs,
        "var_es_1d": {m: {_lv(float(x.level)): {"var": x["var"], "es": x["es"]} for _, x in g.iterrows()}
                      for m, g in a.var_table.groupby("method", sort=False)},
    }
    c = a.cap
    out["contribution_cap"] = {
        "cap": c["cap"], "needed": c["needed"], "feasible": c["feasible"], "converged": c["converged"],
        "cash_added": c["cash_added"], "vol_before": c["vol_before"], "vol_after": c["vol_after"],
        "es_before": c["es_before"], "es_after": c["es_after"],
        "weight_change": {_key(a, t): v for t, v in c["change"].items() if v < -1e-9},
    }
    d = a.dynamic or {}
    dyn: dict[str, Any] = {}
    if "beta" in d:
        dyn["rolling_beta"] = {"window": d["beta"]["window"], "now": d["beta"]["now"],
                               "past": {f"{lb}d": v for lb, v in d["beta"]["past"].items()},
                               "min_1y": d["beta"]["min_1y"], "max_1y": d["beta"]["max_1y"]}
    if "change" in d:
        ch = d["change"]
        dyn["share_change"] = {"lookback_days": ch["lookback"], "riser": a.label(ch["riser"]), "riser_change": ch["riser_change"],
                               "faller": a.label(ch["faller"]), "faller_change": ch["faller_change"],
                               "by_holding": {_key(a, t): v for t, v in ch["diff"].items()}}
    if "models" in d:
        dyn["cov_models"] = {"vol": d["models"]["vols"], "material_disagreement": d["models"]["material"],
                             "top_driver": {k: a.label(v) for k, v in d["models"]["shares"].idxmax().items()}}
    if "weekly_ratio" in d:
        dyn["weekly_to_daily_vol_ratio"] = d["weekly_ratio"]
    out["dynamic"] = dyn
    if a.fx:
        f = a.fx
        out["fx"] = {"foreign_weight": f["foreign_weight"], "currencies": f["currencies"], "fx_vol_share": f["fx_vol_pct"],
                     "fx_es_share": f["fx_es_pct"], "vol_unhedged": f["total_vol"], "vol_fx_hedged": f["hedged_vol"],
                     "corr_local_fx": f["corr_local_fx"]}
    if a.hedge:
        hd = a.hedge
        out["hedge"] = {
            "instrument": hd["label"], "kind": hd["kind"], "position_per_unit": hd["position"], "se": hd["se"],
            "ci95": list(hd["ci95"]), "effectiveness_in_sample": hd["effectiveness"],
            "effectiveness_out_of_sample": hd["oos"]["effectiveness"] if hd["oos"] else None,
            "vol_unhedged": hd["unhedged_vol"], "vol_hedged": hd["residual_vol"], "beta_hedged": hd["beta_after"],
            "es_hedged": hd["es_after"],
            "daily_reset_drift": {f"{int(x.horizon)}d": {"mean": x["mean"], "q05": x.q05, "q95": x.q95, "theory_decay": x.theory_decay}
                                  for _, x in hd["drift"].iterrows()},
        }
    if a.drawdown:
        dd = a.drawdown
        out["drawdown"] = {"max_drawdown": dd["max_drawdown"], "current_drawdown": dd["current_drawdown"],
                           "cdar_level": dd["cdar_level"], "cdar": dd["cdar"], "average_drawdown": dd["average_drawdown"],
                           "bootstrap_1y": {k: dd["bootstrap"][k] for k in ("horizon", "median", "q75", "q95", "q99",
                                                                            "prob_over_10", "prob_over_20", "prob_over_30")},
                           "cdar_share": {_key(a, t): v for t, v in dd["contributions"]["pct"].items()}}
    if a.backtests:
        out["backtest"] = [{"method": b["method"], "violations": b["violations"], "expected": b["expected"],
                            "kupiec_p": b["pof_p"], "independence_p": b["ind_p"], "z2": b["z2"], "z2_p": b["z2_p"],
                            "failed": b["failed"]} for b in a.backtests]
    out["stress"] = ([{"name": w["name"], "portfolio_return": w["portfolio_return"], "benchmark_return": w["benchmark_return"]}
                      for w in a.stress_windows if w.get("status") == "ok"]
                     + [{"name": s["name"], "portfolio_return": s["portfolio_return"]} for s in a.stress_shocks])
    return out


def report_json(a: Analysis, report_path: str | Path | None = None) -> dict[str, Any]:
    r, e = a.cfg.risk, a.exposure
    top = max(r.levels)
    d = top_driver(a)
    var_top, _ = _hist(a, top)
    # the leading entries are flat on purpose: portfolio-hub prints the first 14 flattened lines as they come
    # (tracking error and the rest are under detail)
    signals: dict[str, Any] = {
        "최대 위험 종목": d["label"],
        "최대 위험 종목 비중": round(float(d["weight"]), 3),
        "최대 위험 종목 변동성 기여 비율": d["vol_pct"],
        "연 변동성": e["vol_portfolio"],
        "베타": e["beta"],
        f"1일 VaR {_lv(top)} (역사적)": var_top,
        f"1일 ES {_lv(r.contribution_level)} (역사적)": a.es_total,
        "유효 종목 수": e["effective_n"],
    }
    b = best_trim(a)
    if b:
        signals[f"{_lv(b['step'])}p 축소 효과가 가장 큰 종목"] = b["label"]
        signals["그 경우 ES 변화"] = b["d_es"]
    if a.hedge:
        signals["최소분산 헤지 비율"] = abs(a.hedge["position"])
        signals["헤지 효과 (표본 밖 분산 감소)"] = a.hedge["oos"]["effectiveness"] if a.hedge["oos"] else None
    if a.fx:
        signals["환율의 변동성 기여 비율"] = a.fx["fx_vol_pct"]
    if a.drawdown:
        signals[f"{a.drawdown['bootstrap']['horizon']}일 최대낙폭 중앙값 (부트스트랩)"] = a.drawdown["bootstrap"]["median"]
    signals["detail"] = _detail(a)
    return _clean({
        "schema": SCHEMA, "project": PROJECT, "as_of": a.as_of, "data_source": a.cfg.data.source,
        "headline": headline(a)[:3], "signals": signals, "weights": {},
        "warnings": _unique(a.warnings), "report_path": str(report_path) if report_path else None,
    })


def _w3(x: Any) -> float:
    """비중은 소수 셋째 자리까지만 내보낸다. 수량 단위 거래나 수량으로 적은 보유에서 정밀한 비중과
    공개 가격을 나누면 평가액을 되짚을 수 있기 때문이다."""
    return round(float(x), 3)


def whatif_json(w: WhatIf, report_path: str | Path | None = None) -> dict[str, Any]:
    b, a = w.before, w.after
    metrics = {name: {"before": v0, "after": v1, "change": v1 - v0}
               for (name, v0, _), (_, v1, _) in zip(whatif_metrics(b), whatif_metrics(a))}
    tickers = [t for t in a.weights.index if a.weights[t] > 0 or b.weights[t] > 0]
    signals = {
        "trades": [{"holding": "현금" if t["ticker"] == CASH else _key(a, t["ticker"]), "weight_before": _w3(t["before"]),
                    "weight_after": _w3(t["after"]), "change": _w3(t["change"])} for t in w.trades],
        "metrics": metrics,
        "holdings": {_key(a, t): {"weight": [_w3(b.weights[t]), _w3(a.weights[t])],
                                  "vol_share": [b.holdings.loc[t, "vol_pct"], a.holdings.loc[t, "vol_pct"]],
                                  "es_share": [b.holdings.loc[t, "es_pct"], a.holdings.loc[t, "es_pct"]]} for t in tickers},
        "stress": ([{"name": s0["name"], "before": s0["portfolio_return"], "after": s1["portfolio_return"]}
                    for s0, s1 in zip(b.stress_windows, a.stress_windows) if s0.get("status") == "ok" and s1.get("status") == "ok"]
                   + [{"name": s0["name"], "before": s0["portfolio_return"], "after": s1["portfolio_return"]}
                      for s0, s1 in zip(b.stress_shocks, a.stress_shocks)]),
    }
    return _clean({
        "schema": SCHEMA, "project": PROJECT, "kind": "whatif", "as_of": a.as_of, "data_source": a.cfg.data.source,
        "headline": whatif_headline(w)[:3], "signals": signals, "weights": {},
        "warnings": _unique(w.notes + a.warnings), "report_path": str(report_path) if report_path else None,
    })


def write_json(payload: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path
