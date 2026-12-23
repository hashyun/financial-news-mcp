"""as-of 리포트 계산과 마크다운 출력."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import TRADING_DAYS
from .data import load_many, log_returns
from .evaluation import dm_table, evaluate, realized_target, walk_forward
from .models import Combined, VolModel, default_models
from .portfolio import Portfolio
from .risk_budget import correlation_from_returns, covariance_from_vols
from .sizing import SizingResult, es_multiplier, loss_budget_to_vol, size_portfolio, var_multiplier
from .targeting import exposure_path, target_exposure, targeting_summary

DISCLAIMER = "이 리포트는 투자 권유가 아니라 계산 결과다. 매매 판단과 책임은 본인에게 있다."
MODEL_LABELS = {"ewma": "EWMA", "garch": "GARCH", "gjr": "GJR", "har": "HAR", "mean": "평균", "max": "최대"}


@dataclass
class Report:
    as_of: pd.Timestamp
    settings: dict
    assets: pd.DataFrame
    params: pd.DataFrame
    corr: pd.DataFrame
    sizing: SizingResult
    targets: dict
    cash_weight: float
    evaluation: pd.DataFrame | None = None
    notes: list[str] = field(default_factory=list)


def _select(models: dict[str, VolModel], which: str) -> VolModel:
    if which in models:
        return models[which]
    if which in ("mean", "max"):
        return Combined(list(models.values()), how=which)
    raise ValueError(f"알 수 없는 model: {which!r}")


def _evaluate_asset(ohlc: pd.DataFrame, which: str, s: dict) -> dict | None:
    """표본외 1일 예측 검증. 표본이 짧으면 None."""
    min_train, refit = int(s["eval_min_train"]), int(s["eval_refit_every"])
    if len(ohlc) < min_train + 250:
        return None
    fresh = default_models()
    fc = {k: walk_forward(m, ohlc, h=1, min_train=min_train, refit_every=refit) for k, m in fresh.items()}
    if which in ("mean", "max"):
        df = pd.concat(fc, axis=1).dropna()
        fc[which] = (df.mean(axis=1) if which == "mean" else df.max(axis=1)).rename(which)
    y = realized_target(ohlc, 1, "sq")
    ev = evaluate(fc, y, h=1)
    dm = dm_table(fc, y, "qlike", h=1, benchmark="ewma")
    out = {f"qlike_{k}": ev.loc[k, "qlike"] for k in fc}
    out["mz_b"] = ev.loc[which, "mz_b"]
    out["mz_p"] = ev.loc[which, "mz_p"]
    out["dm_p_vs_ewma"] = dm.loc[which, "p_value"] if which in dm.index else np.nan
    out["dm_stat_vs_ewma"] = dm.loc[which, "dm_stat"] if which in dm.index else np.nan
    out["n_oos"] = int(ev.loc[which, "n"])
    # 변동성 타게팅 검증: 표본외 예측으로 노출을 정했을 때 실현 변동성
    fvol = np.sqrt(fc[which] * TRADING_DAYS)
    exp = exposure_path(fvol, s["asset_target_vol"], max_leverage=2.0)  # 검증에서는 상한을 느슨하게
    ts = targeting_summary(log_returns(ohlc), exp, s["asset_target_vol"])
    out["vt_unmanaged"] = ts["unmanaged_vol"]
    out["vt_managed"] = ts["managed_vol"]
    return out


def build_report(pf: Portfolio, prices: dict[str, pd.DataFrame] | None = None, run_eval: bool = True) -> Report:
    """포트폴리오 설정에서 리포트에 들어갈 숫자를 모두 계산한다."""
    s = pf.settings
    h = int(s["horizon_days"])
    which = s["model"]
    notes: list[str] = []
    if prices is None:
        prices = load_many(pf.tickers, source=s["source"], asset_classes=pf.asset_classes,
                           start=s.get("start"), csv_dir=s.get("csv_dir", "data"))

    rows, prm, evals, rets = {}, {}, {}, {}
    for t in pf.tickers:
        ohlc = prices[t]
        if len(ohlc) < 300:
            raise ValueError(f"{t}: 가격 자료가 300일보다 짧습니다 ({len(ohlc)}일)")
        models = default_models()
        for m in models.values():
            m.fit(ohlc)
        sel = _select(models, which)
        hist = sel.forecast_history(h)
        cur = float(hist.iloc[-1])
        row = {"name": pf.holdings.loc[t, "name"], "last_date": ohlc.index[-1], "n_days": len(ohlc)}
        row.update({k: m.forecast(h) for k, m in models.items()})
        row["selected"] = cur
        row["pctile"] = float((hist <= cur).mean())
        row["chg_1m"] = cur - float(hist.iloc[-1 - h]) if len(hist) > h else np.nan
        row["exposure"] = target_exposure(cur, s["asset_target_vol"], s["max_leverage"])
        rows[t] = row
        g = models["gjr"].params
        prm[t] = {"alpha": g.alpha, "gamma": g.gamma, "beta": g.beta, "persistence": g.persistence,
                  "uncond_vol": float(np.sqrt(g.unconditional_variance * TRADING_DAYS)), "converged": g.converged,
                  "har_scale": models["har"]._scale}
        if not g.converged:
            notes.append(f"{t}: GJR-GARCH 최적화가 수렴 표시 없이 끝났다. 모수를 확인할 것.")
        if g.persistence > 0.995:
            notes.append(f"{t}: GJR 지속성 {g.persistence:.4f} — 정상성 경계에 가깝다. 장기 평균 변동성 값은 믿기 어렵다.")
        rets[t] = log_returns(ohlc)
        if run_eval:
            ev = _evaluate_asset(ohlc, which, s)
            if ev is None:
                notes.append(f"{t}: 표본이 짧아 표본외 검증을 건너뛰었다.")
            else:
                evals[t] = ev
    assets = pd.DataFrame(rows).T
    as_of = max(assets["last_date"])
    stale = assets.index[assets["last_date"] < as_of - pd.Timedelta(days=5)]
    for t in stale:
        notes.append(f"{t}: 마지막 가격 날짜({assets.loc[t, 'last_date'].date()})가 기준일보다 5일 넘게 이르다.")

    ret_df = pd.concat(rets, axis=1)
    corr = correlation_from_returns(ret_df, int(s["corr_horizon_days"]), int(s["corr_lookback_days"]), float(s["corr_shrink"]))
    cov = covariance_from_vols(assets["selected"].astype(float), corr)

    # 목표 변동성: 직접 준 값과 손실 한도 환산값 중 낮은 쪽
    targets: dict = {"target_vol": s.get("target_vol"), "loss_vol": None, "loss_budget": s.get("loss_budget")}
    cands = []
    if s.get("target_vol"):
        cands.append(float(s["target_vol"]))
    lb = s.get("loss_budget")
    if lb:
        lb = {"horizon_days": h, "confidence": 0.975, "dist": "t", "df": 5.0, "measure": "es", **lb}
        targets["loss_budget"] = lb
        targets["loss_vol"] = loss_budget_to_vol(lb["max_loss"], lb["horizon_days"], lb["confidence"], lb["dist"], lb["df"], lb["measure"])
        cands.append(targets["loss_vol"])
    if not cands:
        raise ValueError("target_vol 또는 loss_budget 중 하나는 있어야 합니다")
    targets["applied"] = min(cands)

    sizing = size_portfolio(pf.holdings["weight"], cov, targets["applied"], pf.budgets(),
                            max_leverage=float(s["max_leverage"]), max_weight=s.get("max_weight"),
                            rebalance_threshold=float(s["rebalance_threshold"]))
    if lb:
        fn = es_multiplier if lb["measure"] == "es" else var_multiplier
        mult = fn(lb["confidence"], lb["dist"], lb["df"]) * np.sqrt(lb["horizon_days"] / TRADING_DAYS)
        targets["loss_current"] = mult * sizing.summary["current_vol"]
        targets["loss_scale"] = mult * sizing.summary["scale_vol"]
        targets["loss_budgeted"] = mult * sizing.summary["budget_vol"]
    return Report(as_of, s, assets, pd.DataFrame(prm).T, corr, sizing, targets, pf.cash_weight,
                  pd.DataFrame(evals).T if evals else None, notes)


# --------------------------------------------------------------------------
# 출력
# --------------------------------------------------------------------------
def _pct(x: float, d: int = 1) -> str:
    if x is None or not np.isfinite(x):
        return "-"
    txt = f"{100 * x:.{d}f}%"
    return txt[1:] if txt.startswith("-") and float(txt[:-1]) == 0 else txt


def _pp(x: float, d: int = 1) -> str:
    return "-" if not np.isfinite(x) else f"{100 * x:+.{d}f}%p"


def _md_table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def render_markdown(rep: Report) -> str:
    s, h = rep.settings, int(rep.settings["horizon_days"])
    sel = MODEL_LABELS.get(s["model"], s["model"])
    L: list[str] = []
    L.append(f"# 변동성 예측과 포지션 크기 ({rep.as_of.date()} 기준)")
    L.append("")
    L.append(f"> {DISCLAIMER}")
    L.append("")
    L.append(f"- 데이터: `{s['source']}`" + (" (합성 데이터, 실제 시장과 무관)" if s["source"] == "synthetic" else ""))
    L.append(f"- 예측 기간: 앞으로 {h}거래일 평균, 연율화(252일). 비중 계산에 쓰는 모형: {sel}")
    L.append("")

    L.append("## 1. 자산별 현재 변동성 예측")
    L.append("")
    hdr = ["티커", "이름", "기준일", "EWMA", "GARCH", "GJR", "HAR", f"사용({sel})", "자기 과거 대비 백분위", f"{h}일 전 대비",
           f"제안 노출 (목표 {_pct(s['asset_target_vol'], 0)})"]
    rows = []
    for t, r in rep.assets.iterrows():
        rows.append([t, r["name"], str(r["last_date"].date()), _pct(r["ewma"]), _pct(r["garch"]), _pct(r["gjr"]), _pct(r["har"]),
                     _pct(r["selected"]), f"{100 * r['pctile']:.0f}", _pp(r["chg_1m"]), f"{r['exposure']:.2f}"])
    L.append(_md_table(hdr, rows))
    L.append("")
    L.append("- 백분위: 같은 모형·같은 모수로 과거 각 시점에 냈을 예측값 분포에서 지금 값의 위치. 50 이면 평소 수준, 90 이상이면 드물게 높은 구간.")
    L.append(f"- 제안 노출 = min(상한 {s['max_leverage']:.1f}, 목표 변동성 / 예측 변동성). 그 자산 하나만 놓고 본 값이다.")
    L.append("")

    sm, tg = rep.sizing.summary, rep.targets
    L.append("## 2. 포트폴리오 제안 비중")
    L.append("")
    L.append(f"- 현재 비중의 예측 변동성: **{_pct(sm['current_vol'])}** (위험자산 합 {_pct(sm['current_gross'], 0)}, 현금 {_pct(rep.cash_weight, 0)})")
    if tg.get("target_vol"):
        L.append(f"- 변동성 목표: {_pct(tg['target_vol'])}")
    if tg.get("loss_vol") is not None:
        lb = tg["loss_budget"]
        dist = "정규" if lb["dist"] == "normal" else f"t(df={lb['df']:g})"
        L.append(f"- 손실 한도: {lb['horizon_days']}일 {lb['measure'].upper()} {100 * lb['confidence']:g}% ({dist}) ≤ {_pct(lb['max_loss'])}"
                 f" → 변동성 한도 {_pct(tg['loss_vol'])}. 현재 비중의 같은 지표: **{_pct(tg['loss_current'])}**")
    L.append(f"- 적용한 목표 변동성: **{_pct(tg['applied'])}** (위 값 중 낮은 쪽)")
    L.append("")
    hdr = ["티커", "현재", "위험기여", "A 제안", "A 차이", "A 조치", "B 제안", "B 위험기여", "B 차이", "B 조치"]
    rows = []
    for t, r in rep.sizing.table.iterrows():
        rows.append([t, _pct(r["current"]), _pct(r["rc_current"], 0), _pct(r["scale"]), _pp(r["gap_scale"]), r["action_scale"],
                     _pct(r["budget"]), _pct(r["rc_budget"], 0), _pp(r["gap_budget"]), r["action_budget"]])
    rows.append(["현금", _pct(rep.cash_weight), "-", _pct(1 - sm["scale_gross"]), _pp(1 - sm["scale_gross"] - rep.cash_weight), "",
                 _pct(1 - sm["budget_gross"]), "-", _pp(1 - sm["budget_gross"] - rep.cash_weight), ""])
    L.append(_md_table(hdr, rows))
    L.append("")
    L.append(f"- A (구성 유지): 종목 간 비율은 그대로, 위험자산 전체를 {sm['scale_factor']:.2f}배. 예측 변동성 {_pct(sm['scale_vol'])}.")
    budget_desc = "동일위험기여" if (s.get("class_budgets") is None) else "자산군 위험예산 " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in s["class_budgets"].items())
    L.append(f"- B (위험예산): {budget_desc} 기준 비중을 목표에 맞게 조절. 예측 변동성 {_pct(sm['budget_vol'])}"
             f" (현금 없이 전부 투자하면 {_pct(sm['budget_unlevered_vol'])}).")
    if s.get("max_weight"):
        L.append(f"- 종목별 상한 {_pct(s['max_weight'], 0)}, 위험자산 합 상한 {_pct(s['max_leverage'], 0)}. 상한에 걸리면 목표 변동성보다 낮게 나오고, B 의 위험기여도 예산과 어긋난다.")
    L.append(f"- 차이가 {_pct(s['rebalance_threshold'], 0)}p 미만이면 '유지'로 표시한다.")
    L.append("")
    L.append(f"상관행렬 ({s['corr_horizon_days']}일 수익률, 최근 {s['corr_lookback_days']}거래일, 단위행렬 쪽 {s['corr_shrink']:.0%} 축소):")
    L.append("")
    c = rep.corr
    L.append(_md_table([""] + list(c.columns), [[i] + [f"{v:.2f}" for v in c.loc[i]] for i in c.index]))
    L.append("")

    L.append("## 3. 모형 모수 (GJR-GARCH)")
    L.append("")
    rows = [[t, f"{r['alpha']:.3f}", f"{r['gamma']:.3f}", f"{r['beta']:.3f}", f"{r['persistence']:.4f}", _pct(r["uncond_vol"]),
             f"{r['har_scale']:.2f}"] for t, r in rep.params.iterrows()]
    L.append(_md_table(["티커", "alpha", "gamma", "beta", "지속성", "장기 변동성", "HAR 척도"], rows))
    L.append("")
    L.append("- 지속성 = alpha + beta + gamma/2. 1 에 가까울수록 충격이 오래 간다. HAR 척도 = mean(r²)/mean(범위 분산).")
    L.append("")

    L.append("## 4. 검증 (보조)")
    L.append("")
    if rep.evaluation is None or rep.evaluation.empty:
        L.append("표본외 검증을 실행하지 않았다.")
    else:
        ev = rep.evaluation
        L.append(f"워크포워드 표본외 1일 예측. 모수는 {s['eval_refit_every']}거래일마다 그때까지의 자료로만 다시 추정. 실현값은 일간 수익률 제곱.")
        L.append("")
        qcols = [c for c in ev.columns if c.startswith("qlike_")]
        hdr = ["티커", "표본외 일수"] + ["QLIKE " + MODEL_LABELS.get(c[6:], c[6:]) for c in qcols] + [
            f"DM p ({sel} vs EWMA)", "MZ 기울기", "MZ p", "실현 변동성(원래)", "실현 변동성(타게팅)"]
        rows = []
        for t, r in ev.iterrows():
            rows.append([t, f"{int(r['n_oos'])}"] + [f"{r[c]:.3f}" for c in qcols] + [
                "-" if not np.isfinite(r["dm_p_vs_ewma"]) else f"{r['dm_p_vs_ewma']:.3f}",
                f"{r['mz_b']:.2f}", f"{r['mz_p']:.3f}", _pct(r["vt_unmanaged"]), _pct(r["vt_managed"])])
        L.append(_md_table(hdr, rows))
        L.append("")
        L.append("- QLIKE 는 평가 구간 평균 분산을 상수 예측으로 썼을 때 대비 값이다. 낮을수록 좋고, 0 보다 작으면 상수 예측보다 낫다.")
        L.append("- DM p: 사용 모형과 EWMA 의 QLIKE 차이에 대한 Diebold-Mariano 양측 p값. 크면 둘을 구분할 근거가 없다는 뜻.")
        L.append("- MZ: 실현값 = a + b·예측 회귀. b 가 1 에 가깝고 p 가 크면 예측이 치우치지 않았다고 본다. 수익률 제곱은 잡음이 커서 기각이 잦다.")
        L.append(f"- 타게팅: 표본외 예측으로 목표 {_pct(s['asset_target_vol'], 0)} 에 맞춰 매일 노출을 바꿨을 때의 실현 변동성 (상한 2배, 비용 무시).")
    L.append("")

    L.append("## 5. 읽을 때 주의")
    L.append("")
    for n in rep.notes:
        L.append(f"- {n}")
    L.append("- 예측은 과거 가격에서만 나온다. 실적 발표, 정책 결정 같은 예정된 사건은 반영되지 않는다.")
    L.append("- 포트폴리오 변동성은 종목별 예측 변동성과 과거 상관으로 계산했다. 급락기에는 상관이 올라가므로 실제 위험은 더 클 수 있다.")
    L.append("- 손실 한도 환산은 평균 0, 고정된 분포 꼴, 제곱근 시간 규칙을 가정한다. 꼬리 두께(df)는 추정하지 않고 설정값을 쓴다.")
    L.append(f"- {DISCLAIMER}")
    L.append("")
    return "\n".join(L)


def render_terminal(rep: Report) -> str:
    """터미널용 짧은 요약."""
    s, h = rep.settings, int(rep.settings["horizon_days"])
    sm, tg = rep.sizing.summary, rep.targets
    L = [f"[vol_target] 기준일 {rep.as_of.date()} | 데이터 {s['source']} | {h}일 예측, 모형 {s['model']}", ""]
    a = rep.assets
    tab = pd.DataFrame({
        "EWMA": a["ewma"].map(_pct), "GARCH": a["garch"].map(_pct), "GJR": a["gjr"].map(_pct), "HAR": a["har"].map(_pct),
        "사용": a["selected"].map(_pct), "백분위": a["pctile"].map(lambda x: f"{100 * x:.0f}"),
        "노출": a["exposure"].map(lambda x: f"{x:.2f}"),
    })
    L.append(tab.to_string())
    L.append("")
    L.append(f"포트폴리오 예측 변동성 {_pct(sm['current_vol'])} / 적용 목표 {_pct(tg['applied'])}"
             + (f" / 손실지표 현재 {_pct(tg['loss_current'])} (한도 {_pct(tg['loss_budget']['max_loss'])})" if tg.get("loss_vol") is not None else ""))
    t = rep.sizing.table
    tab2 = pd.DataFrame({
        "현재": t["current"].map(_pct), "A 제안": t["scale"].map(_pct), "A 차이": t["gap_scale"].map(_pp),
        "B 제안": t["budget"].map(_pct), "B 차이": t["gap_budget"].map(_pp), "B 조치": t["action_budget"],
    })
    L.append(tab2.to_string())
    L.append(f"현금: 현재 {_pct(rep.cash_weight)} → A {_pct(1 - sm['scale_gross'])} / B {_pct(1 - sm['budget_gross'])}")
    L.append("A = 현재 구성 유지하고 전체 크기만 조절, B = 위험예산 비중")
    for n in rep.notes:
        L.append(f"주의: {n}")
    L.append("")
    L.append(DISCLAIMER)
    return "\n".join(L)


def write_report(rep: Report, out_dir: str | Path = "out") -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"vol_target_{rep.as_of.date()}.md"
    path.write_text(render_markdown(rep), encoding="utf-8")
    return path
