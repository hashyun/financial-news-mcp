"""워크포워드 검증 (보조 자료).

t월 말에 정한 비중을 t -> t+1 수익률에 적용한다. 비중은 t까지의 정보로만 만들어지므로
(:mod:`pipeline` 참고) 이 계산에는 미래 정보가 들어가지 않는다.

단순화한 가정
- 월말 종가에 신호를 보고 같은 종가에 거래한다 (실제로는 다음 거래일에 체결된다).
- 거래비용은 거래 금액(매도 + 매수)에 ``cost_bps`` 를 곱한다. 세금, 환전 비용, 호가 차이는 없다.
- 헤지한 부분의 수익률은 0으로 둔다 (선물 베이시스, 인버스 ETF의 추적 오차와 보수는 없다).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .calibration import CalibrationResult, evaluate, hindsight_outcome, lead_lag_table
from .config import QUADRANTS, Config
from .pipeline import MarketData, Signals


@dataclass(frozen=True)
class Validation:
    returns: pd.DataFrame  # 열: taa, strategic, benchmark, benchmark_hedged (실현 월 색인)
    stats: pd.DataFrame
    active_mean_annual: float  # TAA - 전략 비중, 연율
    active_tstat: float  # Newey-West t 통계량
    turnover_annual: float
    traded_share: float
    hedge_on_share: float
    steps: pd.DataFrame  # 단계를 하나씩 더했을 때의 연환산 수익률, 변동성, 최대 낙폭
    regime_class_returns: pd.DataFrame  # 국면 라벨(t)별 다음 달 자산군 평균 수익률 (연율)
    regime_counts: pd.Series
    hit_rate: dict[str, float] | None  # 합성 데이터일 때만: 실제 국면과의 일치율
    cash_mean: float = float("nan")  # 보유 비중 기준 평균 현금 비중
    cash_calm: float = float("nan")  # 평상시 (벤치마크가 이동평균 위)
    cash_stress: float = float("nan")  # 스트레스 (벤치마크가 이동평균 아래)
    cash_max: float = float("nan")
    stress_share: float = float("nan")
    calibration: tuple[CalibrationResult, ...] = ()
    calibration_outcome: str = ""  # "truth" (합성 데이터의 숨은 국면) | "hindsight" (사후 판정)
    lead_lag: pd.DataFrame | None = None
    model_agreement: dict[str, float] | None = None


def performance_stats(returns: pd.Series) -> dict[str, float]:
    """월간 수익률의 요약 통계. 수익/위험 비율은 무위험수익률을 빼지 않은 값이다."""
    r = returns.dropna()
    if len(r) < 2:
        return dict.fromkeys(("cagr", "vol", "ret_vol", "mdd", "worst_month"), np.nan)
    wealth = (1.0 + r).cumprod()
    cagr = wealth.iloc[-1] ** (12.0 / len(r)) - 1.0
    vol = r.std(ddof=1) * np.sqrt(12.0)
    path = np.concatenate([[1.0], wealth.to_numpy()])  # 시작 시점의 1도 고점 후보로 둔다
    mdd = float((path / np.maximum.accumulate(path) - 1.0).min())
    return {"cagr": cagr, "vol": vol, "ret_vol": r.mean() * 12.0 / vol if vol > 0 else np.nan,
            "mdd": mdd, "worst_month": r.min()}


def newey_west_tstat(x: pd.Series | np.ndarray, lags: int | None = None) -> float:
    """평균이 0이라는 가설의 t 통계량 (HAC 표준오차, Bartlett 커널).

    Newey & West (1987), "A Simple, Positive Semi-Definite, Heteroskedasticity and
    Autocorrelation Consistent Covariance Matrix", Econometrica 55(3).
    시차를 주지 않으면 floor(4 (n/100)^(2/9)) 를 쓴다 (Newey & West 1994의 경험칙).
    """
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(x)
    if n < 8:
        return float("nan")
    if lags is None:
        lags = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    e = x - x.mean()
    lrv = float(e @ e) / n
    for k in range(1, min(lags, n - 1) + 1):
        lrv += 2.0 * (1.0 - k / (lags + 1.0)) * float(e[k:] @ e[:-k]) / n
    if lrv <= 0:
        return float("nan")
    return float(x.mean() / np.sqrt(lrv / n))


def walk_forward(signals: Signals, data: MarketData, cfg: Config) -> Validation:
    """보유 비중 경로의 표본외 성과와 비교 대상."""
    tickers = cfg.tickers
    r_next = signals.returns_base.shift(-1)  # t행 = t -> t+1 수익률
    held = signals.holding.held
    live = held.notna().all(axis=1) & r_next.notna().all(axis=1)

    traded_amount = (held - signals.holding.drifted).abs().sum(axis=1).where(signals.holding.traded, 0.0)
    traded_amount = traded_amount.fillna(0.0)  # 첫 달(초기 매수)은 비용에서 뺀다
    cost = traded_amount * cfg.taa.cost_bps / 1e4

    taa = (held * r_next[tickers]).sum(axis=1) - cost
    strategic = (r_next[tickers] * signals.target.strategic).sum(axis=1)
    bench = data.prices_local[cfg.benchmark.ticker].pct_change().shift(-1)
    hedged = (1.0 - signals.hedge["ratio"]) * bench

    frame = pd.DataFrame({"taa": taa, "strategic": strategic, "benchmark": bench, "benchmark_hedged": hedged})
    frame = frame[live & bench.notna()]
    frame.index = frame.index + pd.offsets.MonthEnd(1)  # 수익률이 실현된 달로 옮긴다
    stats = pd.DataFrame({c: performance_stats(frame[c]) for c in frame.columns}).T

    active = frame["taa"] - frame["strategic"]
    in_sample = live[live].index

    # 단계별 분해: 전략 비중에서 시작해 틸트, 추세(stacked: 추세 필터 / risk_budget: 구성 조정),
    # 카나리아·한도(risk_budget: 위험 예산·한도), 밴드·비용을 차례로 더한다.
    # 앞의 세 단계는 매월 그 비중으로 맞춘다고 보고 비용을 빼지 않는다.
    stages = {
        "strategic": frame["strategic"],
        "tilt": (signals.target.tilted * r_next[tickers]).sum(axis=1),
        "trend": (signals.target.after_trend * r_next[tickers]).sum(axis=1),
        "canary_bounds": (signals.target.target * r_next[tickers]).sum(axis=1),
        "band_costs": frame["taa"],
    }
    rows = {}
    for name, series in stages.items():
        if name not in ("strategic", "band_costs"):
            series = series.reindex(in_sample)
            series.index = series.index + pd.offsets.MonthEnd(1)
            series = series.reindex(frame.index)
        s = performance_stats(series)
        rows[name] = {"cagr": s["cagr"], "vol": s["vol"], "mdd": s["mdd"]}
    steps = pd.DataFrame(rows).T
    # 실제 거래량(편도) = 0.5 * sum |거래 후 - 거래 전|. 부분 거래(trade_fraction < 1)에서는 목표까지의 거리보다 작다.
    turnover = (0.5 * traded_amount).reindex(in_sample).fillna(0.0)

    classes: dict[str, list[str]] = {}
    for a in cfg.assets:
        classes.setdefault(a.asset_class, []).append(a.ticker)
    class_ret = pd.DataFrame({c: r_next[ts].mean(axis=1) for c, ts in classes.items()}).reindex(in_sample)
    label = signals.regime.label.reindex(in_sample)
    by_regime = (class_ret.groupby(label).mean() * 12.0).reindex(list(QUADRANTS))
    counts = label.value_counts().reindex(list(QUADRANTS)).fillna(0).astype(int)

    hit = None
    if data.true_regime is not None and len(in_sample):
        truth = data.true_regime.reindex(in_sample)
        probs = signals.regime.probs.reindex(in_sample)
        true_growth = truth.isin(["goldilocks", "reflation"])
        true_infl = truth.isin(["reflation", "stagflation"])
        hit = {
            "quadrant": float((label == truth).mean()),
            "growth": float(((probs["p_growth_up"] > 0.5) == true_growth).mean()),
            "inflation": float(((probs["p_inflation_up"] > 0.5) == true_infl).mean()),
        }

    held_live = held.reindex(in_sample)
    cash_w = held_live[cfg.cash] if len(in_sample) else pd.Series(dtype=float)
    stress = signals.hedge["c_trend"].reindex(in_sample).astype(bool)
    calib, outcome_kind = _calibration(signals, data, cfg, in_sample)
    lead_lag = None
    if signals.regime.coincident is not None:
        lead_lag = lead_lag_table(signals.regime.z, signals.regime.coincident, cfg.indicators)

    return Validation(
        cash_mean=float(cash_w.mean()) if len(cash_w) else float("nan"),
        cash_calm=float(cash_w[~stress].mean()) if (~stress).any() else float("nan"),
        cash_stress=float(cash_w[stress].mean()) if stress.any() else float("nan"),
        cash_max=float(cash_w.max()) if len(cash_w) else float("nan"),
        stress_share=float(stress.mean()) if len(stress) else float("nan"),
        calibration=calib,
        calibration_outcome=outcome_kind,
        lead_lag=lead_lag,
        model_agreement=_model_agreement(signals, data, in_sample),
        returns=frame,
        stats=stats,
        active_mean_annual=float(active.mean() * 12.0) if len(active) else float("nan"),
        active_tstat=newey_west_tstat(active),
        turnover_annual=float(turnover.mean() * 12.0) if len(turnover) else float("nan"),
        traded_share=float(signals.holding.traded.reindex(in_sample).mean()) if len(in_sample) else float("nan"),
        hedge_on_share=float(signals.hedge["on"].reindex(in_sample).mean()) if len(in_sample) else float("nan"),
        steps=steps,
        regime_class_returns=by_regime,
        regime_counts=counts,
        hit_rate=hit,
    )


def _outcomes(signals: Signals, data: MarketData, cfg: Config) -> tuple[dict[str, pd.Series], str]:
    """보정 점검에 쓰는 실현값 (차원별 True/False). 합성 데이터는 숨은 국면, 실제 데이터는 사후 판정."""
    if data.true_regime is not None:
        truth = data.true_regime
        return {
            "growth": truth.isin(["goldilocks", "reflation"]),
            "inflation": truth.isin(["reflation", "stagflation"]),
        }, "truth"
    half = cfg.calibration.proxy_halfwindow if cfg.calibration is not None else 3
    out = {}
    for dim in ("growth", "inflation"):
        o = hindsight_outcome(signals.regime.z_ref, cfg.indicators, dim, half)
        o.index = pd.DatetimeIndex(o.index)
        out[dim] = o
    return out, "hindsight"


def _calibration(signals: Signals, data: MarketData, cfg: Config, sample: pd.DatetimeIndex):
    if cfg.calibration is None:
        return (), ""
    outcomes, kind = _outcomes(signals, data, cfg)
    names = {"growth": "성장 상승", "inflation": "물가 상승"}
    sources = [("규칙 기반", signals.regime.probs)]
    if signals.model is not None and signals.model.params is not None:
        sources.append(("HMM", signals.model.probs))
    results = []
    for label, probs in sources:
        for dim, col in (("growth", "p_growth_up"), ("inflation", "p_inflation_up")):
            p = probs[col].reindex(sample)
            o = outcomes[dim].reindex(sample)
            res = evaluate(f"{label} P({names[dim]})", p, o, cfg.calibration.bins, cfg.calibration.min_obs)
            if res is not None:
                results.append(res)
    return tuple(results), kind


def _model_agreement(signals: Signals, data: MarketData, sample: pd.DatetimeIndex) -> dict[str, float] | None:
    """규칙 기반과 HMM 이 같은 방향을 가리킨 달의 비율. 합성 데이터면 어긋난 달에 누가 맞았는지도 본다."""
    if signals.model is None or signals.model.params is None or signals.disagreement is None:
        return None
    rule, hmm = signals.regime.probs.reindex(sample), signals.model.probs.reindex(sample)
    ok = hmm["p_growth_up"].notna() & rule["p_growth_up"].notna()
    if not ok.any():
        return None
    rule, hmm = rule[ok], hmm[ok]
    same_g = (rule["p_growth_up"] > 0.5) == (hmm["p_growth_up"] > 0.5)
    same_i = (rule["p_inflation_up"] > 0.5) == (hmm["p_inflation_up"] > 0.5)
    out = {
        "n": float(ok.sum()),
        "growth": float(same_g.mean()),
        "inflation": float(same_i.mean()),
        "both": float((same_g & same_i).mean()),
        "mean_tilt_scale": float(signals.target.tilt_scale.reindex(rule.index).mean())
        if signals.target.tilt_scale is not None else float("nan"),
    }
    if data.true_regime is not None:
        truth = data.true_regime.reindex(rule.index)
        tg = truth.isin(["goldilocks", "reflation"])
        ti = truth.isin(["reflation", "stagflation"])
        out["hmm_hit_growth"] = float(((hmm["p_growth_up"] > 0.5) == tg).mean())
        out["hmm_hit_inflation"] = float(((hmm["p_inflation_up"] > 0.5) == ti).mean())
        out["rule_hit_growth"] = float(((rule["p_growth_up"] > 0.5) == tg).mean())
        out["rule_hit_inflation"] = float(((rule["p_inflation_up"] > 0.5) == ti).mean())
        diff = ~same_g
        if diff.any():  # 성장 방향이 어긋난 달에 규칙 기반이 맞은 비율
            out["rule_right_when_differ_growth"] = float(((rule["p_growth_up"] > 0.5) == tg)[diff].mean())
    return out
