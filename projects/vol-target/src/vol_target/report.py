"""as-of 리포트 계산과 출력 (터미널, 마크다운, JSON)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import TRADING_DAYS
from .correlation import correlation_set
from .data import convert_currency, load_fx, load_many, log_returns, resolve_world
from .evaluation import (add_combinations, combination_weights, diebold_mariano, dm_nonoverlap, evaluate_horizon,
                         mincer_zarnowitz, oos_forecasts, qlike_norm, realized_target)
from .models import Combined, GJRGARCH, VolModel, default_models
from .portfolio import Portfolio
from .risk_budget import correlation_from_returns, covariance_from_vols, portfolio_vol
from .sizing import SizingResult, loss_multiplier, size_portfolio
from .tail import choose_dof, fhs_loss_multiplier, hill_tail_index
from .targeting import exposure_path, target_exposure, targeting_summary

DISCLAIMER = "이 리포트는 투자 권유가 아니라 계산 결과다. 매매 판단과 책임은 본인에게 있다."
MODEL_LABELS = {"ewma": "EWMA", "garch": "GARCH", "gjr": "GJR", "har": "HAR", "lhar": "LHAR", "mean": "평균", "max": "최대",
                "combo": "학습가중", "combo_inv": "역QLIKE", "combo_opt": "최적가중"}
BASE_MODELS = ["ewma", "garch", "gjr", "har", "lhar"]
CORR_LABELS = {"static": "고정", "ewma": "EWMA", "dcc": "DCC"}
WORLD_LABELS = {"gjr": "GJR-GARCH", "sv": "확률변동성+점프", "ms": "국면전환"}
TERM_HORIZONS = (1, 5, 21, 63)
JSON_SCHEMA = 1
PROJECT = "vol-target"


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
    # ---- v2 ----
    eval_detail: dict = field(default_factory=dict)   # {티커: {"by_h": {h: {...}}, "combo_w": {...}}}
    corr_alt: dict = field(default_factory=dict)      # {"vols": {방법: 포트폴리오 변동성}, "used": 방법, "dcc": {...}}
    tail: dict = field(default_factory=dict)          # 포트폴리오 꼬리 추정과 손실 배수 민감도
    term: pd.DataFrame | None = None                  # GJR 기간구조
    fx: pd.DataFrame | None = None                    # 환산 전후 변동성


def _select(models: dict[str, VolModel], which: str, weights: dict[str, float] | None = None) -> VolModel:
    if which in models:
        return models[which]
    if which in ("mean", "max"):
        return Combined(list(models.values()), how=which)
    if which == "combo":
        if weights:
            return Combined(list(models.values()), how="weights", weights=weights)
        return Combined(list(models.values()), how="mean")
    raise ValueError(f"알 수 없는 model: {which!r}")


def _sel_column(which: str, combo_method: str) -> str:
    """표본외 예측 표에서 '사용 모형'에 해당하는 열 이름."""
    if which == "combo":
        return "combo_opt" if combo_method == "optimal" else "combo_inv"
    return which


def _evaluate_asset(ohlc: pd.DataFrame, which: str, s: dict) -> dict | None:
    """표본외 검증. 예측 기간(horizon_days)과 같은 기간에서의 검증이 중심이고, 다른 기간은 요약만 남긴다.

    표본이 짧으면 None.
    """
    h = int(s["horizon_days"])
    min_train, refit = int(s["eval_min_train"]), int(s["eval_refit_every"])
    if len(ohlc) < min_train + 250 + h:
        return None
    hs = sorted({int(x) for x in (s.get("eval_horizons") or [])} | {h})
    fcs = oos_forecasts(default_models(s["garch_dist"]), ohlc, hs, min_train, refit)
    sel = _sel_column(which, s["combo_method"])
    out: dict = {"by_h": {}}
    for k in hs:
        y = realized_target(ohlc, k, "sq")
        ext = add_combinations(fcs[k], y, k)
        if which == "max":
            ext["max"] = fcs[k].max(axis=1)
        ev = evaluate_horizon(ext, y, k, alpha=float(s["eval_mcs_alpha"]), n_boot=int(s["eval_mcs_boot"]))
        out["by_h"][k] = {
            "n": ev.nobs, "n_blocks": ev.n_blocks, "best": ev.best, "qlike": {m: float(v) for m, v in ev.qlike.items()},
            "mcs_p": {m: float(v) for m, v in ev.mcs.pvalues.items()}, "mcs_in": list(ev.mcs.included),
            "sel_in_mcs": sel in ev.mcs.included, "mcs_block": ev.mcs.block,
        }
        if k != h:
            continue
        df = ext.join(y.rename("_y"), how="inner").dropna()
        mz = mincer_zarnowitz(df["_y"], df[sel], h=k)
        la, lb = qlike_norm(df["_y"], df[sel]), qlike_norm(df["_y"], df["ewma"])
        dm = diebold_mariano(la, lb, h=k) if sel != "ewma" else None
        dmn = dm_nonoverlap(la, lb, k) if sel != "ewma" and k > 1 else None
        for m in ext.columns:
            out[f"qlike_{m}"] = float(ev.qlike[m])
        out.update({
            "mz_b": mz.slope, "mz_p": mz.wald_p,
            "dm_stat_vs_ewma": dm.stat if dm else np.nan, "dm_p_vs_ewma": dm.p_value if dm else np.nan,
            "dm_p_nonoverlap": dmn.p_value if dmn else np.nan, "n_oos": ev.nobs, "n_blocks": ev.n_blocks,
            "best": ev.best, "sel_in_mcs": sel in ev.mcs.included, "mcs_in": ",".join(ev.mcs.included),
        })
        # 지금 쓸 결합 가중치: 결과가 나온 표본외 예측 전부로 배운다
        base = fcs[k]
        out["combo_w"] = {
            "inv_qlike": combination_weights(base, y, h=k, method="inv_qlike", final=True).to_dict(),
            "optimal": combination_weights(base, y, h=k, method="optimal", final=True).to_dict(),
        }
        # 실시간(재귀) 예측 경로: 각 시점에 그때까지의 자료로 추정한 모수로 낸 예측
        out["rt_path"] = np.sqrt(ext[sel] * TRADING_DAYS)
        # 변동성 타게팅 검증: 표본외 예측으로 노출을 정했을 때 실현 변동성
        exp = exposure_path(out["rt_path"], s["asset_target_vol"], max_leverage=2.0)  # 검증에서는 상한을 느슨하게
        ts = targeting_summary(log_returns(ohlc), exp, s["asset_target_vol"])
        out["vt_unmanaged"], out["vt_managed"] = ts["unmanaged_vol"], ts["managed_vol"]
    return out


def _load_prices(pf: Portfolio) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """(현지 통화 가격, 통화별 환율)."""
    s = pf.settings
    kw = {"start": s.get("start"), "csv_dir": s.get("csv_dir", "data")}
    if s["source"] == "synthetic":
        kw["world"] = s.get("synthetic_world", "gjr")
    prices = load_many(pf.tickers, source=s["source"], asset_classes=pf.asset_classes, **kw)
    fx = {}
    for ccy in pf.foreign_currencies:
        try:
            fx[ccy] = load_fx(ccy, s["base_currency"], s.get("fx_source") or s["source"],
                              ticker=(s.get("fx_tickers") or {}).get(ccy), **kw)
        except Exception as exc:  # 환율을 못 받으면 조용히 현지 통화로 계산하지 않고 멈춘다
            raise ValueError(
                f"{ccy}/{s['base_currency']} 환율을 읽지 못했습니다 ({type(exc).__name__}: {exc}). "
                "settings.fx_tickers 로 티커를 지정하거나, 종목의 currency 를 지우면 현지 통화 기준으로 계산합니다."
            ) from exc
    return prices, fx


def _tail_block(port_ret: pd.Series, lb: dict | None, h: int, notes: list[str]) -> tuple[dict, GJRGARCH | None]:
    """현재 비중 포트폴리오 수익률에 GJR-t 를 맞춰 꼬리 두께와 h일 손실 배수를 구한다."""
    if port_ret.abs().sum() == 0 or len(port_ret) < 500:
        notes.append("포트폴리오 수익률 표본이 짧아 꼬리 두께를 추정하지 못했다. 자유도는 설정값(없으면 5)을 쓴다.")
        return {}, None
    m = GJRGARCH(dist="t").fit_series(port_ret)
    p = m.params
    se = m.standard_errors()
    z = m._resid / np.sqrt(m.conditional_variance().to_numpy())
    hill, hill_se, k = hill_tail_index(z)
    conf = float(lb["confidence"]) if lb else 0.975
    measure = lb["measure"] if lb else "es"
    hl = int(lb["horizon_days"]) if lb else h
    fhs = fhs_loss_multiplier(m, hl, conf, measure)
    return {
        "nu": p.nu, "nu_se": se.get("nu", np.nan), "hill": hill, "hill_se": hill_se, "hill_k": k,
        "fhs_multiplier": fhs["multiplier"], "fhs_vol": fhs["sim_vol_ann"], "topdown_vol": m.forecast(h),
        "persistence": p.persistence, "boundary": p.boundary, "nobs": len(port_ret),
    }, m


def build_report(pf: Portfolio, prices: dict[str, pd.DataFrame] | None = None, run_eval: bool = True,
                 fx: dict[str, pd.DataFrame] | None = None) -> Report:
    """포트폴리오 설정에서 리포트에 들어갈 숫자를 모두 계산한다.

    prices 를 직접 주면 현지 통화 가격으로 본다. 외화 종목이 있으면 fx({통화: 환율 OHLC})도 같이 줘야 한다.
    """
    s = pf.settings
    h = int(s["horizon_days"])
    which = s["model"]
    base_ccy = s["base_currency"]
    notes: list[str] = []
    if prices is None:
        prices, fx = _load_prices(pf)
    fx = fx or {}

    rows, prm, evals, rets, cond_var, detail, term_rows, fx_rows = {}, {}, {}, {}, {}, {}, {}, {}
    fitted: dict[str, dict[str, VolModel]] = {}
    for t in pf.tickers:
        local = prices[t]
        ccy = pf.holdings.loc[t, "currency"]
        if ccy != base_ccy:
            if ccy not in fx:
                raise ValueError(f"{t}: 통화 {ccy} 의 환율 자료가 없습니다")
            ohlc = convert_currency(local, fx[ccy])
        else:
            ohlc = local
        if len(ohlc) < 300:
            raise ValueError(f"{t}: 가격 자료가 300일보다 짧습니다 ({len(ohlc)}일)")
        models = default_models(s["garch_dist"])
        for m in models.values():
            m.fit(ohlc)
        fitted[t] = models
        ev = None
        if run_eval:
            ev = _evaluate_asset(ohlc, which, s)
            if ev is None:
                notes.append(f"{t}: 표본이 짧아 표본외 검증을 건너뛰었다.")
        weights = ev["combo_w"]["optimal" if s["combo_method"] == "optimal" else "inv_qlike"] if ev else None
        if which == "combo" and weights is None:
            notes.append(f"{t}: 표본외 검증이 없어 결합 가중치를 배우지 못했다. 동일가중 평균을 썼다.")
        sel = _select(models, which, weights)
        hist = sel.forecast_history(h)
        cur = float(hist.iloc[-1])
        row = {"name": pf.holdings.loc[t, "name"], "last_date": ohlc.index[-1], "n_days": len(ohlc), "currency": ccy}
        if s["source"] == "synthetic":
            row["world"] = resolve_world(t, s.get("synthetic_world", "gjr"))
        row.update({k: m.forecast(h) for k, m in models.items()})
        row["selected"] = cur
        row["pctile_insample"] = float((hist <= cur).mean())
        if ev is not None:
            path = ev.pop("rt_path")
            row["pctile"] = float((path <= cur).mean())
            row["pctile_kind"] = "realtime"
            row["pctile_n"] = len(path)
            detail[t] = {"by_h": ev.pop("by_h"), "combo_w": ev.pop("combo_w")}
            evals[t] = ev
        else:
            row["pctile"] = row["pctile_insample"]
            row["pctile_kind"] = "insample"
            row["pctile_n"] = len(hist)
        row["chg_1m"] = cur - float(hist.iloc[-1 - h]) if len(hist) > h else np.nan
        row["exposure"] = target_exposure(cur, s["asset_target_vol"], s["max_leverage"])
        rows[t] = row

        g = models["gjr"]
        gp = g.params
        se = g.standard_errors()
        prm[t] = {"alpha": gp.alpha, "gamma": gp.gamma, "beta": gp.beta, "persistence": gp.persistence,
                  "alpha_se": se.get("alpha", np.nan), "gamma_se": se.get("gamma", np.nan), "beta_se": se.get("beta", np.nan),
                  "nu": gp.nu, "nu_se": se.get("nu", np.nan), "half_life": gp.half_life,
                  "uncond_vol": float(np.sqrt(gp.unconditional_variance * TRADING_DAYS)), "converged": gp.converged,
                  "boundary": gp.boundary, "targeted": gp.targeted, "har_scale": models["har"]._scale}
        if not gp.converged:
            notes.append(f"{t}: GJR-GARCH 최적화가 수렴 표시 없이 끝났다. 모수를 확인할 것.")
        if gp.boundary:
            notes.append(f"{t}: GJR 첫 추정이 정상성 경계에 붙어 분산 타게팅으로 다시 추정했다 (지속성 {gp.persistence:.4f}). "
                         "장기 변동성은 표본 변동성으로 고정된 값이고 표준오차는 믿기 어렵다.")
        elif gp.persistence > 0.995:
            notes.append(f"{t}: GJR 지속성 {gp.persistence:.4f} — 정상성 경계에 가깝다. 장기 평균 변동성 값은 믿기 어렵다.")
        ts = g.term_structure(TERM_HORIZONS)
        term_rows[t] = {**{f"h{k}": v for k, v in ts.items()}, "long_run": prm[t]["uncond_vol"]}
        rets[t] = log_returns(ohlc)
        cond_var[t] = g.conditional_variance()
        if ccy != base_ccy:
            lm = default_models(s["garch_dist"])
            for m in lm.values():
                m.fit(local)
            fxm = default_models(s["garch_dist"])
            for m in fxm.values():
                m.fit(fx[ccy])
            fx_rows[t] = {"currency": ccy, "local_vol": _select(lm, which, weights).forecast(h),
                          "fx_vol": _select(fxm, "mean").forecast(h), "base_vol": cur,
                          "corr_local_fx": float(log_returns(local).corr(log_returns(fx[ccy])))}
    assets = pd.DataFrame(rows).T
    as_of = max(assets["last_date"])
    stale = assets.index[assets["last_date"] < as_of - pd.Timedelta(days=5)]
    for t in stale:
        notes.append(f"{t}: 마지막 가격 날짜({assets.loc[t, 'last_date'].date()})가 기준일보다 5일 넘게 이르다.")
    if s["source"] != "synthetic":
        plain = [t for t in pf.tickers if pf.holdings.loc[t, "currency"] == base_ccy
                 and not str(t).upper().endswith((".KS", ".KQ")) and not str(t).isdigit()]
        if plain:
            notes.append(f"{', '.join(plain)}: currency 가 없어 환산하지 않았다. 해외 종목이면 변동성이 현지 통화 기준이다 "
                         f"(종목에 `currency: USD` 를 적으면 {base_ccy} 로 환산한다).")

    # ---- 상관: 고정 / EWMA / DCC ------------------------------------------
    ret_df = pd.concat(rets, axis=1)
    block, shrink = int(s["corr_horizon_days"]), float(s["corr_shrink"])
    corrs = {"static": correlation_from_returns(ret_df, block, int(s["corr_lookback_days"]), shrink)}
    std = (ret_df / np.sqrt(pd.concat(cond_var, axis=1))).dropna()
    alt = correlation_set(std, block, int(s["corr_lookback_days"]), shrink, float(s["corr_ewma_lambda"]), h)
    corrs.update({k: v for k, v in alt.items() if k in ("ewma", "dcc")})
    method = s["corr_method"]
    if method not in CORR_LABELS:
        raise ValueError(f"알 수 없는 corr_method: {method!r} (static | ewma | dcc)")
    if method not in corrs:
        notes.append(f"상관 방법 {method} 를 계산하지 못해 고정 상관을 썼다.")
        method = "static"
    corr = corrs[method]
    sel_vols = assets["selected"].astype(float)
    cov = covariance_from_vols(sel_vols, corr)
    w_cur = pf.holdings["weight"].reindex(corr.index).to_numpy(dtype=float)
    corr_vols = {k: portfolio_vol(w_cur, covariance_from_vols(sel_vols, c).to_numpy()) for k, c in corrs.items()}
    corr_alt: dict = {"vols": corr_vols, "used": method, "matrices": corrs}
    if "dcc_fit" in alt:
        f = alt["dcc_fit"]
        corr_alt["dcc"] = {"a": f.a, "b": f.b, "lr_stat": 2.0 * (f.loglik - f.loglik_static), "converged": f.converged, "nobs": f.nobs}
    lo, hi = min(corr_vols.values()), max(corr_vols.values())
    if hi > 0 and (hi - lo) / corr_vols[method] > 0.10:
        notes.append(f"상관 추정 방법에 따라 포트폴리오 변동성이 {100 * lo:.1f}%~{100 * hi:.1f}% 로 10% 넘게 달라진다. 낮은 값만 믿지 말 것.")

    # ---- 포트폴리오 수익률의 꼬리 ------------------------------------------
    lb = s.get("loss_budget")
    if lb:
        lb = {"horizon_days": h, "confidence": 0.975, "dist": "t", "df": 5.0, "measure": "es", "scaling": "sqrt",
              "df_floor": 3.0, **lb}
    port_ret = (ret_df.dropna() * w_cur).sum(axis=1)
    tail, port_model = _tail_block(port_ret, lb, h, notes)
    if tail:
        tail["bottomup_vol"] = corr_vols[method]

    # ---- 목표 변동성: 직접 준 값과 손실 한도 환산값 중 낮은 쪽 --------------
    targets: dict = {"target_vol": s.get("target_vol"), "loss_vol": None, "loss_budget": lb}
    cands = []
    if s.get("target_vol"):
        cands.append(float(s["target_vol"]))
    if lb:
        df_set = lb["df"]
        auto = isinstance(df_set, str) and df_set.lower() == "auto"
        nu_hat = tail.get("nu", np.nan)
        if auto:
            df_used = choose_dof(nu_hat, float(lb["df_floor"])) if tail else 5.0
        else:
            df_used = float(df_set)
            if tail and lb["dist"] == "t" and np.isfinite(nu_hat) and nu_hat < df_used - 0.5 and nu_hat >= lb["df_floor"]:
                notes.append(f"손실 한도의 자유도 설정값 {df_used:g} 보다 자료에서 추정한 값 {nu_hat:.1f} 이 작다 (꼬리가 더 두껍다). "
                             "`df: auto` 를 쓰면 추정값이 적용된다.")
        hl = int(lb["horizon_days"])
        sq = float(np.sqrt(hl / TRADING_DAYS))
        mult_param = loss_multiplier(lb["confidence"], lb["dist"], df_used, lb["measure"])
        # 손실 기간의 포트폴리오 변동성 / 예측 기간의 포트폴리오 변동성 (모형이 주는 기간구조). 기간이 같으면 1.
        ratio = 1.0
        if hl != h:
            v_hl = pd.Series({t: _select(fitted[t], which, (detail.get(t) or {}).get("combo_w", {}).get(
                "optimal" if s["combo_method"] == "optimal" else "inv_qlike")).forecast(hl) for t in pf.tickers})
            ratio = portfolio_vol(w_cur, covariance_from_vols(v_hl, corr).to_numpy()) / max(corr_vols[method], 1e-12)
        scaling = lb["scaling"]
        if scaling not in ("sqrt", "garch"):
            raise ValueError("loss_budget.scaling 은 sqrt 또는 garch")
        if scaling == "garch" and not tail:
            notes.append("손실 한도 scaling: garch 를 계산하지 못해 제곱근 시간 규칙을 썼다.")
            scaling = "sqrt"
        if scaling == "garch":
            mult, k_ratio = tail["fhs_multiplier"], ratio
        else:
            mult, k_ratio = mult_param, 1.0
        factor = mult * k_ratio * sq  # 손실지표 = factor * (예측 기간 연율 변동성)
        targets.update({"loss_vol": float(lb["max_loss"] / factor), "loss_factor": factor, "loss_multiplier": mult,
                        "loss_scaling": scaling, "df_used": df_used, "df_auto": auto, "term_ratio": ratio})
        cands.append(targets["loss_vol"])
        # 민감도: 꼬리 가정을 바꾸면 변동성 한도가 얼마나 달라지나
        sens = [("정규", loss_multiplier(lb["confidence"], "normal", 5.0, lb["measure"]), 1.0)]
        sens += [(f"t(df={d:g})", loss_multiplier(lb["confidence"], "t", d, lb["measure"]), 1.0) for d in (3.0, 4.0, 5.0, 8.0)]
        if tail and np.isfinite(nu_hat):
            d = choose_dof(nu_hat, float(lb["df_floor"]))
            sens.append((f"t(추정 df={d:.1f})", loss_multiplier(lb["confidence"], "t", d, lb["measure"]), 1.0))
        if tail:
            sens.append(("FHS (GARCH 동학 + 잔차 경험분포)", tail["fhs_multiplier"], ratio))
        targets["sensitivity"] = [{"label": lab, "multiplier": m_, "vol_limit": float(lb["max_loss"] / (m_ * r_ * sq)),
                                   "current_loss": float(m_ * r_ * sq * corr_vols[method])} for lab, m_, r_ in sens]
        if tail and scaling == "sqrt" and tail["fhs_multiplier"] * ratio > 1.10 * mult_param:
            notes.append(f"FHS 로 구한 {hl}일 손실 배수({tail['fhs_multiplier'] * ratio:.2f})가 적용한 배수({mult_param:.2f})보다 10% 넘게 크다. "
                         "제곱근 시간 규칙이 손실을 작게 볼 수 있다.")
    if not cands:
        raise ValueError("target_vol 또는 loss_budget 중 하나는 있어야 합니다")
    targets["applied"] = min(cands)

    sizing = size_portfolio(pf.holdings["weight"], cov, targets["applied"], pf.budgets(),
                            max_leverage=float(s["max_leverage"]), max_weight=s.get("max_weight"),
                            rebalance_threshold=float(s["rebalance_threshold"]))
    sm = sizing.summary
    if lb:
        targets["loss_current"] = targets["loss_factor"] * sm["current_vol"]
        targets["loss_scale"] = targets["loss_factor"] * sm["scale_vol"]
        targets["loss_budgeted"] = targets["loss_factor"] * sm["budget_vol"]
    if not sm["budget_reached"]:
        notes.append(f"B 제안: 상한 때문에 목표 변동성 {100 * targets['applied']:.1f}% 에 못 미친다 (도달 {100 * sm['budget_vol']:.1f}%). "
                     "위험예산 비율을 지키는 범위에서의 한계다. 위험자산 합 상한이 걸리면 풀이가 '자본 비중 = 위험예산' 점에서 멈추고 "
                     "실제 위험기여도 예산에서 벗어난다 (위 표의 'B 위험기여' 열). 예산을 포기하고 변동성 큰 자산을 늘리면 목표에 닿을 수 있다.")
    if sm["budget_max_gap"] > 0.02:
        capped = [t for t, c in sizing.table["budget_at_cap"].items() if c]
        notes.append(f"B 제안: 종목 상한에 걸린 종목({', '.join(capped) or '없음'}) 때문에 실제 위험기여가 목표 예산과 최대 {100 * sm['budget_max_gap']:.0f}%p 다르다.")
    if sm["scale_clipped"]:
        notes.append(f"A 제안: {', '.join(sm['scale_clipped'])} 가 종목 상한에서 잘렸다. 구성비가 그대로 유지되지 않는다.")

    ev_df = pd.DataFrame(evals).T if evals else None
    if ev_df is not None:
        out_mcs = [t for t in ev_df.index if not bool(ev_df.loc[t, "sel_in_mcs"])]
        if out_mcs:
            notes.append(f"{h}일 표본외 검증에서 사용 모형이 Model Confidence Set 밖이다: {', '.join(out_mcs)}. 이 종목은 다른 모형이 뚜렷이 낫다.")
        biased = [f"{t}(기울기 {ev_df.loc[t, 'mz_b']:.2f})" for t in ev_df.index
                  if np.isfinite(ev_df.loc[t, "mz_p"]) and ev_df.loc[t, "mz_p"] < 0.01]
        if biased:
            notes.append(f"{h}일 표본외 예측이 치우쳐 있다 (Mincer-Zarnowitz 1% 기각): {', '.join(biased)}. "
                         "기울기가 1 보다 작으면 예측이 높을 때 실현값은 그만큼 높지 않았다는 뜻이다.")
    return Report(as_of, s, assets, pd.DataFrame(prm).T, corr, sizing, targets, pf.cash_weight, ev_df, notes,
                  eval_detail=detail, corr_alt=corr_alt, tail=tail, term=pd.DataFrame(term_rows).T,
                  fx=pd.DataFrame(fx_rows).T if fx_rows else None)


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


def _num(x: float, fmt: str = ".3f") -> str:
    return "-" if x is None or not np.isfinite(x) else format(x, fmt)


def _est(x: float, se: float, d: int = 3) -> str:
    """추정값 (표준오차)."""
    return f"{x:.{d}f} ({_num(se, f'.{d}f')})"


def _md_table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def vol_levels(rep: Report) -> dict[str, str]:
    """종목별 변동성 수준: high | low | normal (자기 과거 대비 백분위 기준)."""
    hi, lo = float(rep.settings["pctile_high"]), float(rep.settings["pctile_low"])
    return {t: ("high" if r["pctile"] >= hi else "low" if r["pctile"] <= lo else "normal") for t, r in rep.assets.iterrows()}


def primary_weights(rep: Report) -> tuple[str, pd.Series, pd.Series]:
    """(제안 이름, 제안 비중, 현재 비중과의 차이)."""
    key = "scale" if rep.settings.get("primary_proposal") == "scale" else "budget"
    t = rep.sizing.table
    return key, t[key].astype(float), t[f"gap_{key}"].astype(float)


def headline(rep: Report) -> list[str]:
    """휴대폰에서 읽는 세 줄 요약: 변동성 수준, 포트폴리오 변동성 대 목표, 가장 큰 비중 조정."""
    lv = vol_levels(rep)
    a = rep.assets
    high = [f"{t}({100 * a.loc[t, 'pctile']:.0f})" for t, v in lv.items() if v == "high"]
    low = [f"{t}({100 * a.loc[t, 'pctile']:.0f})" for t, v in lv.items() if v == "low"]
    lo, hi = 100 * float(rep.settings["pctile_low"]), 100 * float(rep.settings["pctile_high"])
    if high or low:
        parts = ([f"높음 {', '.join(high)}"] if high else []) + ([f"낮음 {', '.join(low)}"] if low else [])
        l1 = "변동성 백분위: " + " / ".join(parts) + (". 나머지는 평소 범위" if len(high) + len(low) < len(lv) else "")
    else:
        l1 = f"변동성: 전 종목 평소 범위 (백분위 {lo:.0f}~{hi:.0f})"
    sm, tg = rep.sizing.summary, rep.targets
    ratio = sm["current_vol"] / tg["applied"] if tg["applied"] > 0 else np.nan
    verdict = "목표 근처" if abs(ratio - 1.0) <= 0.10 else ("목표 초과" if ratio > 1 else "목표 미달")
    l2 = f"포트폴리오 예측 변동성 {_pct(sm['current_vol'])}, 목표 {_pct(tg['applied'])}의 {ratio:.1f}배 ({verdict})"
    key, w, gap = primary_weights(rep)
    cur = rep.sizing.table["current"].astype(float)
    name = "B 위험예산" if key == "budget" else "A 구성유지"
    if gap.abs().max() < float(rep.settings["rebalance_threshold"]):
        l3 = f"비중 조정: 모든 종목이 {_pct(rep.settings['rebalance_threshold'], 0)}p 이내 ({name} 기준)"
    else:
        t = gap.abs().idxmax()
        l3 = f"가장 큰 조정: {t} {_pct(cur[t], 0)} → {_pct(w[t], 0)} ({_pp(gap[t], 0)}, {name})"
    return [l1, l2, l3]


def render_markdown(rep: Report) -> str:
    s, h = rep.settings, int(rep.settings["horizon_days"])
    sel = MODEL_LABELS.get(s["model"], s["model"])
    a = rep.assets
    L: list[str] = []
    L.append(f"# 변동성 예측과 포지션 크기 ({rep.as_of.date()} 기준)")
    L.append("")
    L.append(f"> {DISCLAIMER}")
    L.append("")
    for line in headline(rep):
        L.append(f"- **{line}**")
    L.append("")
    L.append(f"- 데이터: `{s['source']}`" + (" (합성 데이터, 실제 시장과 무관)" if s["source"] == "synthetic" else ""))
    L.append(f"- 예측 기간: 앞으로 {h}거래일 평균, 연율화(252일). 비중 계산에 쓰는 모형: {sel}. GARCH 우도: {s['garch_dist']}. 기준통화: {s['base_currency']}")
    L.append("")

    # ---- 1 ---------------------------------------------------------------
    L.append("## 1. 자산별 현재 변동성 예측")
    L.append("")
    rt = (a["pctile_kind"] == "realtime").all()
    hdr = ["티커", "이름", "통화", "EWMA", "GARCH", "GJR", "HAR", "LHAR", f"사용({sel})",
           "실시간 백분위" if rt else "백분위", f"{h}일 전 대비", f"제안 노출 (목표 {_pct(s['asset_target_vol'], 0)})"]
    rows = []
    for t, r in a.iterrows():
        mark = "" if r["pctile_kind"] == "realtime" else "*"
        rows.append([t, r["name"], r["currency"]] + [_pct(r[m]) for m in BASE_MODELS] + [
            f"**{_pct(r['selected'])}**", f"{100 * r['pctile']:.0f}{mark}", _pp(r["chg_1m"]), f"{r['exposure']:.2f}"])
    L.append(_md_table(hdr, rows))
    L.append("")
    if rt:
        L.append(f"- 실시간 백분위: 과거 각 시점에 **그때까지의 자료로 추정한 모수**로 냈을 {h}일 예측(표본외 경로)의 분포에서 지금 값의 위치. "
                 f"모수는 {s['eval_refit_every']}거래일마다 다시 추정했다. 50 이면 평소 수준, {100 * s['pctile_high']:.0f} 이상이면 높은 구간, {100 * s['pctile_low']:.0f} 이하면 낮은 구간.")
        cmp_ = ", ".join(f"{t} {100 * r['pctile_insample']:.0f}" for t, r in a.iterrows())
        L.append(f"- 참고: 지금 모수로 과거를 다시 필터링한 (표본내) 백분위는 {cmp_}. 둘이 크게 다르면 모수가 시간에 따라 변했다는 뜻이다.")
    else:
        L.append("- 백분위(*): 표본내 기준. 표본외 검증을 돌리지 않아 **지금 추정한 모수**로 과거를 다시 필터링한 값과 비교했다. 과거 시점에 실제로 냈을 예측과는 다르다.")
    L.append(f"- 제안 노출 = min(상한 {s['max_leverage']:.1f}, 목표 변동성 / 예측 변동성). 그 자산 하나만 놓고 본 값이다.")
    if "world" in a.columns:
        L.append("- 합성 데이터의 변동성 과정: " + ", ".join(f"{t} = {WORLD_LABELS.get(w, w)}" for t, w in a["world"].items()) + ".")
    L.append("")
    if rep.term is not None and not rep.term.empty:
        L.append("GJR-GARCH 가 주는 변동성 기간구조 (각 기간 평균, 연율):")
        L.append("")
        rows = [[t] + [_pct(r[f"h{k}"]) for k in TERM_HORIZONS] + [_pct(r["long_run"])] for t, r in rep.term.iterrows()]
        L.append(_md_table(["티커"] + [f"{k}일" for k in TERM_HORIZONS] + ["장기"], rows))
        L.append("")
    if rep.fx is not None and not rep.fx.empty:
        L.append(f"외화 종목의 환산 효과 ({h}일 예측, 연율):")
        L.append("")
        rows = [[t, r["currency"], _pct(r["local_vol"]), _pct(r["fx_vol"]), f"{r['corr_local_fx']:+.2f}", _pct(r["base_vol"])]
                for t, r in rep.fx.iterrows()]
        L.append(_md_table(["티커", "통화", "현지 통화 변동성", "환율 변동성", "현지 수익률·환율 상관(일간)", f"{s['base_currency']} 기준 변동성"], rows))
        L.append("")
        L.append("- 환율과 현지 수익률의 상관이 음수면 환산 후 변동성이 현지 통화 변동성보다 낮아질 수 있다. 위 표와 이하 모든 숫자는 기준통화 기준이다.")
        L.append("")

    # ---- 2 ---------------------------------------------------------------
    sm, tg = rep.sizing.summary, rep.targets
    L.append("## 2. 포트폴리오 제안 비중")
    L.append("")
    L.append(f"- 현재 비중의 예측 변동성: **{_pct(sm['current_vol'])}** (위험자산 합 {_pct(sm['current_gross'], 0)}, 현금 {_pct(rep.cash_weight, 0)})")
    if tg.get("target_vol"):
        L.append(f"- 변동성 목표: {_pct(tg['target_vol'])}")
    if tg.get("loss_vol") is not None:
        lb = tg["loss_budget"]
        if tg["loss_scaling"] == "garch":
            dist = "FHS 배수"
        else:
            dist = "정규" if lb["dist"] == "normal" else f"t(df={tg['df_used']:.1f}{', 자료에서 추정' if tg['df_auto'] else ''})"
        L.append(f"- 손실 한도: {lb['horizon_days']}일 {lb['measure'].upper()} {100 * lb['confidence']:g}% ({dist}) ≤ {_pct(lb['max_loss'])}"
                 f" → 변동성 한도 {_pct(tg['loss_vol'])}. 현재 비중의 같은 지표: **{_pct(tg['loss_current'])}**")
    L.append(f"- 적용한 목표 변동성: **{_pct(tg['applied'])}** (위 값 중 낮은 쪽)")
    L.append("")
    tb = rep.sizing.table
    hdr = ["티커", "현재", "위험기여", "A 제안", "A 차이", "A 조치", "B 제안", "B 차이", "B 조치"]
    rows = []
    for t, r in tb.iterrows():
        rows.append([t, _pct(r["current"]), _pct(r["rc_current"], 0), _pct(r["scale"]), _pp(r["gap_scale"]), r["action_scale"],
                     _pct(r["budget"]), _pp(r["gap_budget"]), r["action_budget"]])
    rows.append(["현금", _pct(rep.cash_weight), "-", _pct(1 - sm["scale_gross"]), _pp(1 - sm["scale_gross"] - rep.cash_weight), "",
                 _pct(1 - sm["budget_gross"]), _pp(1 - sm["budget_gross"] - rep.cash_weight), ""])
    L.append(_md_table(hdr, rows))
    L.append("")
    L.append(f"- A (구성 유지): 종목 간 비율은 그대로, 위험자산 전체를 {sm['scale_factor']:.2f}배. 예측 변동성 {_pct(sm['scale_vol'])}.")
    budget_desc = "동일위험기여" if (s.get("class_budgets") is None) else "자산군 위험예산 " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in s["class_budgets"].items())
    L.append(f"- B (위험예산): {budget_desc}. 종목 상한과 위험자산 합 상한을 제약으로 넣고 풀었다. 예측 변동성 {_pct(sm['budget_vol'])}"
             f" ({'목표 도달' if sm['budget_reached'] else '상한 때문에 목표 미달'}), 현금 {_pct(1 - sm['budget_gross'])}.")
    L.append(f"- 차이가 {_pct(s['rebalance_threshold'], 0)}p 미만이면 '유지'로 표시한다.")
    L.append("")
    L.append("B 제안의 목표 위험예산과 실제 위험기여:")
    L.append("")
    rows = [[t, _pct(r["budget_target"], 0), _pct(r["rc_budget"], 0), _pp(r["rc_budget"] - r["budget_target"], 0),
             "상한" if r["budget_at_cap"] else "", _pct(r["budget_naive"]), _pct(r["rc_budget_naive"], 0)] for t, r in tb.iterrows()]
    L.append(_md_table(["티커", "목표 예산", "실제 위험기여", "차이", "제약", "참고: 자르기 방식 비중", "그때 위험기여"], rows))
    L.append("")
    cap_txt = f"종목별 상한 {_pct(s['max_weight'], 0)}, " if s.get("max_weight") else ""
    L.append(f"- {cap_txt}위험자산 합 상한 {_pct(s['max_leverage'], 0)}. 상한에 걸린 종목은 예산보다 적게 기여하고, 그 몫은 나머지 종목이 예산 비율대로 나눠 맡는다.")
    L.append(f"- 자르기 방식(v1): 위험예산 비중을 목표에 맞춰 늘린 뒤 상한을 넘는 부분을 현금으로 보낸다. 그 경우 변동성 {_pct(sm['budget_naive_vol'])}, "
             f"현금 {_pct(1 - sm['budget_naive_gross'])}, 예산과의 최대 차이 {_pct(sm['budget_naive_max_gap'], 0)}p. "
             f"제약을 넣고 푼 B 는 변동성 {_pct(sm['budget_vol'])}, 최대 차이 {_pct(sm['budget_max_gap'], 0)}p.")
    L.append("")
    ca = rep.corr_alt
    L.append("상관 추정 방법별 포트폴리오 변동성 (현재 비중, 종목별 변동성 예측은 같음):")
    L.append("")
    base_v = ca["vols"]["static"]
    rows = [[CORR_LABELS[k] + (" (적용)" if k == ca["used"] else ""), _pct(v), _pp(v - base_v, 2)] for k, v in ca["vols"].items()]
    L.append(_md_table(["상관", "포트폴리오 변동성", "고정 대비"], rows))
    L.append("")
    L.append(f"- 고정: {s['corr_horizon_days']}일 수익률, 최근 {s['corr_lookback_days']}거래일 표본상관. EWMA: 표준화 수익률의 {s['corr_horizon_days']}일 블록, 일간 감쇠 {s['corr_ewma_lambda']}. "
             f"DCC(1,1): 같은 블록에 2단계 추정, {h}일 평균 예측. 셋 다 단위행렬 쪽으로 {float(s['corr_shrink']):.0%} 축소.")
    if "dcc" in ca:
        d = ca["dcc"]
        L.append(f"- DCC 모수 a = {d['a']:.3f}, b = {d['b']:.3f} (블록 {d['nobs']}개). 고정 상관 대비 우도비 통계량 {d['lr_stat']:.1f}"
                 " (a 가 경계 0 에 있을 수 있어 카이제곱 임계값을 그대로 쓰면 안 된다. 크기만 참고).")
    L.append("")
    c = rep.corr
    L.append(f"적용한 상관행렬 ({CORR_LABELS[ca['used']]}):")
    L.append("")
    L.append(_md_table([""] + list(c.columns), [[i] + [f"{v:.2f}" for v in c.loc[i]] for i in c.index]))
    L.append("")

    # ---- 3 ---------------------------------------------------------------
    L.append("## 3. 손실 한도와 꼬리 두께")
    L.append("")
    tl = rep.tail
    if tl:
        L.append(f"현재 비중 포트폴리오의 일간 수익률({tl['nobs']}일)에 GJR-GARCH-t 를 맞춘 결과:")
        L.append("")
        L.append(f"- Student-t 자유도 최우도 추정: **{tl['nu']:.1f}** (표준오차 {_num(tl['nu_se'], '.1f')}). "
                 f"표준화 잔차 손실 쪽 Hill 꼬리지수: {_num(tl['hill'], '.1f')} (표준오차 {_num(tl['hill_se'], '.1f')}, 상위 {tl['hill_k']}개).")
        L.append("- Hill 값은 참고용이다. 상위 5% 를 쓰는 Hill 은 t 분포에서 낮게 치우친다 (t(8) 에서 뽑은 2500개 표본의 모의실험 평균이 3.7). 손실 한도에는 최우도 추정값을 쓴다.")
        L.append(f"- 포트폴리오 수익률에 직접 맞춘 모형의 {h}일 변동성 예측: {_pct(tl['topdown_vol'])} (종목별 예측 + 상관으로 쌓은 값은 {_pct(tl['bottomup_vol'])}).")
    if tg.get("sensitivity"):
        lb = tg["loss_budget"]
        L.append("")
        L.append(f"꼬리 가정에 따른 {lb['horizon_days']}일 {lb['measure'].upper()} {100 * lb['confidence']:g}% 배수와 변동성 한도 (한도 {_pct(lb['max_loss'])}):")
        L.append("")
        rows = [[x["label"], f"{x['multiplier']:.2f}", _pct(x["vol_limit"]), _pct(x["current_loss"])] for x in tg["sensitivity"]]
        L.append(_md_table(["가정", "배수 (손실지표 / 기간 표준편차)", "변동성 한도 (연율)", "현재 비중의 손실지표"], rows))
        L.append("")
        used = "FHS" if tg["loss_scaling"] == "garch" else ("정규" if lb["dist"] == "normal" else f"t(df={tg['df_used']:.1f})")
        L.append(f"- 적용: {used}, 배수 {tg['loss_multiplier']:.2f}, 변동성 한도 {_pct(tg['loss_vol'])}.")
        L.append("- t 행은 일간 분포 꼴이 기간이 늘어도 그대로라고 본다 (제곱근 시간 규칙). 자유도 바닥은 "
                 f"{lb['df_floor']:g}: 분산 1 로 맞춘 t 의 ES 배수는 자유도 3 근처에서 가장 크고 그 아래로는 오히려 줄어든다.")
        L.append("- FHS 행은 GARCH 분산 재귀를 앞으로 굴리면서 표준화 잔차를 복원추출한 2만 경로의 결과다. 기간 중 변동성이 움직이는 것과 잔차의 비대칭이 들어간다.")
        if lb["horizon_days"] != h:
            L.append(f"- 손실 기간({lb['horizon_days']}일)과 예측 기간({h}일)이 다르다. 모형 기간구조로 본 변동성 비는 {tg['term_ratio']:.2f} 이고 FHS 행에만 반영했다.")
    elif not tl:
        L.append("손실 한도 설정이 없고 꼬리 추정도 하지 못했다.")
    L.append("- 모든 행이 평균수익률 0 을 가정한다.")
    L.append("")

    # ---- 4 ---------------------------------------------------------------
    L.append("## 4. 모형 모수 (GJR-GARCH)")
    L.append("")
    rows = []
    for t, r in rep.params.iterrows():
        flag = "경계→타게팅" if r["boundary"] else ("타게팅" if r["targeted"] else "")
        rows.append([t, _est(r["alpha"], r["alpha_se"]), _est(r["gamma"], r["gamma_se"]), _est(r["beta"], r["beta_se"]),
                     "-" if not np.isfinite(r["nu"]) else _est(r["nu"], r["nu_se"], 1), f"{r['persistence']:.4f}",
                     "-" if not np.isfinite(r["half_life"]) else f"{r['half_life']:.0f}일", _pct(r["uncond_vol"]), f"{r['har_scale']:.2f}", flag])
    L.append(_md_table(["티커", "alpha", "gamma", "beta", "자유도", "지속성", "반감기", "장기 변동성", "HAR 척도", "비고"], rows))
    L.append("")
    L.append("- 괄호 안은 Bollerslev-Wooldridge 샌드위치 표준오차 (수치미분). 모수가 경계에 있으면 믿을 수 없다.")
    L.append("- 지속성 = alpha + beta + gamma/2. 1 에 가까울수록 충격이 오래 간다. HAR 척도 = mean(r²)/mean(범위 분산).")
    L.append("- '경계→타게팅': 첫 추정이 정상성 상한에 붙어서 장기 분산을 표본 분산에 고정하고 다시 추정했다.")
    L.append("")

    # ---- 5 ---------------------------------------------------------------
    L.append(f"## 5. 검증 (보조) — {h}일 예측을 {h}일 실현분산으로")
    L.append("")
    if rep.evaluation is None or rep.evaluation.empty:
        L.append("표본외 검증을 실행하지 않았다.")
    else:
        ev = rep.evaluation
        L.append(f"워크포워드 표본외 예측. 모수는 {s['eval_refit_every']}거래일마다 그때까지의 자료로만 다시 추정. "
                 f"실현값은 예측 시점 다음 {h}일의 일간 수익률 제곱 평균. 위 표의 예측과 **같은 기간**에서 평가한다.")
        L.append("")
        cols = BASE_MODELS + ["mean", "combo_inv", "combo_opt"] + (["max"] if "qlike_max" in ev.columns else [])
        hdr = ["티커", "예측 수 (겹치지 않는 구간)"] + [MODEL_LABELS[c] for c in cols] + ["MCS 90% 에 남은 모형"]
        rows = []
        for t, r in ev.iterrows():
            best = r["best"]
            cells = [(f"**{r[f'qlike_{c}']:.3f}**" if c == best else f"{r[f'qlike_{c}']:.3f}") for c in cols]
            rows.append([t, f"{int(r['n_oos'])} ({int(r['n_blocks'])})"] + cells +
                        [", ".join(MODEL_LABELS.get(m, m) for m in str(r["mcs_in"]).split(",") if m)])
        L.append(_md_table(hdr, rows))
        L.append("")
        L.append("- 값은 표준형 QLIKE (y/f - log(y/f) - 1) 의 평균. 낮을수록 좋고 굵은 값이 그 종목의 최저.")
        L.append("- 평균 = 다섯 모형 동일가중. 역QLIKE·최적가중 = 그 시점까지 결과가 나온 표본외 예측으로 배운 가중 결합 (미래 자료 없음).")
        L.append(f"- MCS: Model Confidence Set (Hansen-Lunde-Nason 2011), 블록 붓스트랩 {s['eval_mcs_boot']}회. 여기 남은 모형끼리는 통계적으로 구분되지 않는다. "
                 f"{h}일 목표값은 서로 겹치므로 독립에 가까운 관측은 괄호 안 숫자 정도다. 남는 모형이 많은 것은 대개 검정력이 낮아서다.")
        L.append("")
        hdr = ["티커", f"사용 모형({sel}) MCS", "DM p (vs EWMA, HLN)", "DM p (겹치지 않는 구간)", "MZ 기울기", "MZ p", "실현 변동성(원래)", "실현 변동성(타게팅)"]
        rows = []
        for t, r in ev.iterrows():
            rows.append([t, "안" if r["sel_in_mcs"] else "**밖**", _num(r["dm_p_vs_ewma"]), _num(r["dm_p_nonoverlap"]),
                         _num(r["mz_b"], ".2f"), _num(r["mz_p"]), _pct(r["vt_unmanaged"]), _pct(r["vt_managed"])])
        L.append(_md_table(hdr, rows))
        L.append("")
        L.append(f"- DM: 사용 모형과 EWMA 의 QLIKE 차이에 대한 Diebold-Mariano 양측 p값. 장기분산은 {h - 1}차까지의 자기공분산 + Harvey-Leybourne-Newbold 보정. "
                 "옆 열은 겹치지 않는 구간만 쓴 값 (관측이 적어 검정력이 낮다).")
        L.append(f"- MZ: 실현값 = a + b·예측 회귀, HAC 표준오차(시차 {h - 1} 이상). b 가 1 에 가깝고 p 가 크면 예측이 치우치지 않았다고 본다.")
        L.append(f"- 타게팅: 표본외 {h}일 예측으로 목표 {_pct(s['asset_target_vol'], 0)} 에 맞춰 매일 노출을 바꿨을 때의 실현 변동성 (상한 2배, 비용 무시).")
        L.append("")
        hs = sorted({k for d in rep.eval_detail.values() for k in d["by_h"]})
        if len(hs) > 1:
            L.append("기간별 요약 (가장 낮은 QLIKE 의 모형 / 사용 모형이 MCS 안인지):")
            L.append("")
            rows = []
            for t, d in rep.eval_detail.items():
                cells = []
                for k in hs:
                    b = d["by_h"].get(k)
                    cells.append("-" if b is None else f"{MODEL_LABELS.get(b['best'], b['best'])} / {'안' if b['sel_in_mcs'] else '밖'}")
                rows.append([t] + cells)
            L.append(_md_table(["티커"] + [f"{k}일" for k in hs], rows))
            L.append("")
        L.append(f"지금 쓸 결합 가중치 ({h}일, 결과가 나온 표본외 예측 전부로 추정):")
        L.append("")
        rows = []
        for t, d in rep.eval_detail.items():
            for lab, key in (("역QLIKE", "inv_qlike"), ("최적가중", "optimal")):
                rows.append([t, lab] + [f"{d['combo_w'][key][m]:.2f}" for m in BASE_MODELS])
        L.append(_md_table(["티커", "방법"] + [MODEL_LABELS[m] for m in BASE_MODELS], rows))
        L.append("")
        L.append("- 역QLIKE 가중은 모형 간 손실 차이가 작으면 동일가중과 거의 같다. 최적가중은 표본에 민감해서 한두 모형에 몰리기 쉽다.")
        L.append("- `model: combo` 로 두면 이 가중치(`combo_method`)로 비중을 계산한다. 기본값 `mean` 은 동일가중이다.")
    L.append("")

    # ---- 6 ---------------------------------------------------------------
    L.append("## 6. 읽을 때 주의")
    L.append("")
    for n in rep.notes:
        L.append(f"- {n}")
    L.append("- 예측은 과거 가격에서만 나온다. 실적 발표, 정책 결정 같은 예정된 사건은 반영되지 않는다.")
    L.append("- 상관은 급락기에 올라간다. 세 가지 상관 가운데 높은 쪽 변동성을 같이 볼 것.")
    L.append("- 손실 한도 환산은 평균 0 과 꼬리 가정에 의존한다. 3절의 민감도 표로 가정을 바꿨을 때의 차이를 확인할 것.")
    L.append(f"- {DISCLAIMER}")
    L.append("")
    return "\n".join(L)


def render_terminal(rep: Report) -> str:
    """터미널용 짧은 요약."""
    s, h = rep.settings, int(rep.settings["horizon_days"])
    sm, tg = rep.sizing.summary, rep.targets
    L = [f"[vol_target] 기준일 {rep.as_of.date()} | 데이터 {s['source']} | {h}일 예측, 모형 {s['model']}", ""]
    L += [f"  {x}" for x in headline(rep)]
    L.append("")
    a = rep.assets
    rt = (a["pctile_kind"] == "realtime").all()
    tab = pd.DataFrame({
        "EWMA": a["ewma"].map(_pct), "GARCH": a["garch"].map(_pct), "GJR": a["gjr"].map(_pct), "HAR": a["har"].map(_pct),
        "LHAR": a["lhar"].map(_pct), "사용": a["selected"].map(_pct), "백분위": a["pctile"].map(lambda x: f"{100 * x:.0f}"),
        "노출": a["exposure"].map(lambda x: f"{x:.2f}"),
    })
    L.append(tab.to_string())
    L.append("백분위: " + ("실시간(재귀) 예측 경로 기준" if rt else "표본내 기준 (표본외 검증을 돌리지 않음)"))
    L.append("")
    L.append(f"포트폴리오 예측 변동성 {_pct(sm['current_vol'])} / 적용 목표 {_pct(tg['applied'])}"
             + (f" / 손실지표 현재 {_pct(tg['loss_current'])} (한도 {_pct(tg['loss_budget']['max_loss'])})" if tg.get("loss_vol") is not None else ""))
    L.append("상관 방법별 포트폴리오 변동성: " + ", ".join(
        f"{CORR_LABELS[k]} {_pct(v)}" + ("*" if k == rep.corr_alt["used"] else "") for k, v in rep.corr_alt["vols"].items()) + " (* 적용)")
    if rep.tail:
        L.append(f"포트폴리오 꼬리: t 자유도 추정 {rep.tail['nu']:.1f}"
                 + (f", 적용 {tg['df_used']:.1f}" if tg.get("df_used") is not None and tg.get("loss_scaling") == "sqrt" else "")
                 + f", FHS 배수 {rep.tail['fhs_multiplier']:.2f}"
                 + (f" (적용 배수 {tg['loss_multiplier']:.2f})" if tg.get("loss_multiplier") else ""))
    t = rep.sizing.table
    tab2 = pd.DataFrame({
        "현재": t["current"].map(_pct), "A 제안": t["scale"].map(_pct), "A 차이": t["gap_scale"].map(_pp),
        "B 제안": t["budget"].map(_pct), "B 차이": t["gap_budget"].map(_pp), "B 조치": t["action_budget"],
        "예산": t["budget_target"].map(lambda x: _pct(x, 0)), "B 위험기여": t["rc_budget"].map(lambda x: _pct(x, 0)),
    })
    L.append(tab2.to_string())
    L.append(f"현금: 현재 {_pct(rep.cash_weight)} → A {_pct(1 - sm['scale_gross'])} / B {_pct(1 - sm['budget_gross'])}")
    L.append("A = 현재 구성 유지하고 전체 크기만 조절, B = 위험예산 비중 (상한을 제약으로 넣고 풂)")
    if rep.evaluation is not None and not rep.evaluation.empty:
        ev = rep.evaluation
        L.append("")
        L.append(f"{h}일 표본외 검증: " + ", ".join(
            f"{t} 최저 {MODEL_LABELS.get(r['best'], r['best'])}{'' if r['sel_in_mcs'] else ' (사용 모형 MCS 밖)'}" for t, r in ev.iterrows()))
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


# --------------------------------------------------------------------------
# 기계가 읽는 출력 (CONVENTIONS.md "기계가 읽는 출력")
# --------------------------------------------------------------------------
def _r(x, d: int = 4):
    """JSON 용 반올림. nan/inf 는 None."""
    if x is None:
        return None
    x = float(x)
    return round(x, d) if np.isfinite(x) else None


def to_json(rep: Report, report_path: str | Path | None = None) -> dict:
    """portfolio-hub 가 읽는 요약. 비중과 비율만 들어가고 금액은 없다."""
    s, h = rep.settings, int(rep.settings["horizon_days"])
    sm, tg = rep.sizing.summary, rep.targets
    lv = vol_levels(rep)
    key, w, gap = primary_weights(rep)
    tb = rep.sizing.table
    assets = {}
    for t, r in rep.assets.iterrows():
        assets[t] = {
            "vol_forecast": _r(r["selected"]), "pctile": _r(r["pctile"], 3), "pctile_kind": r["pctile_kind"],
            "level": lv[t], "change_vs_horizon_ago": _r(r["chg_1m"]), "standalone_exposure": _r(r["exposure"], 3),
            "currency": r["currency"], "by_model": {m: _r(r[m]) for m in BASE_MODELS},
        }
    big = gap.abs().idxmax()
    signals: dict = {
        "horizon_days": h,
        "model": s["model"],
        "assets": assets,
        "portfolio": {
            "vol_forecast": _r(sm["current_vol"]), "target_vol_applied": _r(tg["applied"]),
            "vol_to_target": _r(sm["current_vol"] / tg["applied"], 3) if tg["applied"] else None,
            "corr_method": rep.corr_alt["used"], "vol_by_corr_method": {k: _r(v) for k, v in rep.corr_alt["vols"].items()},
            "vol_topdown_gjr": _r(rep.tail.get("topdown_vol")) if rep.tail else None,
        },
        "proposal": {
            "primary": key,
            "largest_change": {"ticker": big, "from": _r(tb.loc[big, "current"]), "to": _r(w[big]), "change": _r(gap[big])},
            "scale": {"weights": {t: _r(v) for t, v in tb["scale"].items()}, "cash": _r(1 - sm["scale_gross"]), "vol": _r(sm["scale_vol"])},
            "budget": {"weights": {t: _r(v) for t, v in tb["budget"].items()}, "cash": _r(1 - sm["budget_gross"]), "vol": _r(sm["budget_vol"]),
                       "target_reached": bool(sm["budget_reached"]),
                       "risk_budget_target": {t: _r(v, 3) for t, v in tb["budget_target"].items()},
                       "risk_contribution": {t: _r(v, 3) for t, v in tb["rc_budget"].items()},
                       "at_cap": [t for t, c in tb["budget_at_cap"].items() if c]},
            "actions": {t: tb.loc[t, f"action_{key}"] for t in tb.index},
        },
    }
    if tg.get("loss_vol") is not None:
        lb = tg["loss_budget"]
        signals["loss_budget"] = {
            "max_loss": _r(lb["max_loss"]), "measure": lb["measure"], "confidence": lb["confidence"], "horizon_days": lb["horizon_days"],
            "current": _r(tg["loss_current"]), "vol_limit": _r(tg["loss_vol"]), "scaling": tg["loss_scaling"],
            "multiplier": _r(tg["loss_multiplier"], 3), "df_used": _r(tg["df_used"], 2),
            "df_estimated": _r(rep.tail.get("nu"), 2) if rep.tail else None,
            "fhs_multiplier": _r(rep.tail.get("fhs_multiplier"), 3) if rep.tail else None,
        }
    if rep.evaluation is not None and not rep.evaluation.empty:
        signals["validation"] = {
            "horizon_days": h,
            "assets": {t: {"n_forecasts": int(r["n_oos"]), "n_nonoverlapping": int(r["n_blocks"]), "best_model": r["best"],
                           "selected_in_mcs": bool(r["sel_in_mcs"]), "mcs_models": [m for m in str(r["mcs_in"]).split(",") if m],
                           "mz_slope": _r(r["mz_b"], 3), "mz_p": _r(r["mz_p"], 3)} for t, r in rep.evaluation.iterrows()},
        }
    weights = {t: _r(v) for t, v in w.items()}
    weights["CASH"] = _r(1.0 - float(w.sum()))
    warnings = list(rep.notes)
    if s["source"] == "synthetic":
        warnings.insert(0, "합성 데이터로 만든 결과다. 실제 시장과 무관하다.")
    if not (rep.assets["pctile_kind"] == "realtime").all():
        warnings.append("백분위가 표본내 기준이다 (표본외 검증을 돌리지 않음).")
    warnings.append("투자 권유가 아니라 계산 결과다.")
    return {
        "schema": JSON_SCHEMA,
        "project": PROJECT,
        "as_of": str(rep.as_of.date()),
        "data_source": s["source"],
        "headline": headline(rep)[:3],
        "signals": signals,
        "weights": weights,
        "warnings": warnings,
        "report_path": str(report_path) if report_path is not None else None,
    }


def write_json(rep: Report, path: str | Path, report_path: str | Path | None = None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(to_json(rep, report_path), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p
