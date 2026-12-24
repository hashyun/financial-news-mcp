"""v2 방식 (taa.method = risk_budget): 방어 층이 겹치지 않는지, 스위치가 연속인지, 부분 거래."""

import numpy as np
import pandas as pd
import pytest

from macro_regime_taa.config import DEMO_OVERRIDES, QUADRANTS, deep_merge, load_config
from macro_regime_taa.seeds import REPORT_SEEDS, TUNING_SEEDS, run_seeds, summarise
from macro_regime_taa.taa import apply_turnover_band, canary_stress, target_weights, trend_strength

IDX = pd.date_range("2020-01-31", periods=30, freq="ME")
NEUTRAL = {q: 0.25 for q in QUADRANTS}


def _prices(cfg, trends=None, default=0.01, noise=0.0, seed=0) -> pd.DataFrame:
    """티커마다 일정한 월 수익률(+ 선택적 잡음)로 움직이는 가격. 현금은 월 0.2%."""
    trends = trends or {}
    rng = np.random.default_rng(seed)
    out = {}
    for ticker in dict.fromkeys([*cfg.tickers, *cfg.canary]):
        rate = trends.get(ticker, 0.002 if ticker == cfg.cash else default)
        r = np.full(len(IDX), rate)
        if noise and ticker != cfg.cash:
            r = r + rng.normal(0, noise, len(IDX))
        out[ticker] = 100.0 * np.cumprod(1.0 + r)
    return pd.DataFrame(out, index=IDX)


def _probs(**kwargs) -> pd.DataFrame:
    return pd.DataFrame([{q: kwargs.get(q, 0.0) for q in QUADRANTS}] * len(IDX), index=IDX)


def test_default_method_is_risk_budget(cfg):
    assert cfg.taa.method == "risk_budget" and cfg.taa.risk_budget is not None
    assert 0 < cfg.taa.trade_fraction <= 1


def test_all_trends_up_means_no_cut(cfg):
    res = target_weights(_prices(cfg), _probs(**NEUTRAL), cfg)
    assert res.method == "risk_budget"
    assert res.risk_scale.iloc[-1] == 1.0
    assert res.target.iloc[-1].to_numpy() == pytest.approx(res.tilted.iloc[-1].to_numpy())


def test_weak_asset_loses_weight_to_other_assets_not_to_cash(cfg):
    """층이 겹치지 않는다: 자산 하나의 추세가 나빠도 방어 점수가 문턱 아래면 현금 비중은 그대로다."""
    up = target_weights(_prices(cfg, noise=0.01), _probs(**NEUTRAL), cfg)
    down = target_weights(_prices(cfg, {"TLT": -0.02}, noise=0.01), _probs(**NEUTRAL), cfg)
    assert down.trend_score["TLT"].iloc[-1] == 0.0
    assert down.defensiveness.iloc[-1] < cfg.taa.risk_budget.deadband
    assert down.risk_scale.iloc[-1] == 1.0
    a, b = up.target.iloc[-1], down.target.iloc[-1]
    assert b[cfg.cash] == pytest.approx(a[cfg.cash])  # v1 에서는 TLT 몫이 전부 현금으로 갔다
    assert 0 < b["TLT"] < a["TLT"]  # 부분 축소: 0 이 되지 않는다
    assert b["TLT"] / (1 - b[cfg.cash]) == pytest.approx(
        a["TLT"] * (1 - cfg.taa.risk_budget.asset_cut) / (1 - a[cfg.cash] - a["TLT"] * cfg.taa.risk_budget.asset_cut))
    others = [t for t in cfg.tickers if t not in ("TLT", cfg.cash)]
    assert (b[others] > a[others]).all()


def test_cash_is_capped_even_when_everything_falls(cfg):
    """모든 자산과 카나리아가 하락해도 현금은 '틸트 후 현금 + (1 - 틸트 후 현금) x max_cut' 을 넘지 않는다."""
    falling = {t: -0.02 for t in [*cfg.tickers, *cfg.canary] if t != cfg.cash}
    res = target_weights(_prices(cfg, falling, noise=0.005), _probs(**NEUTRAL), cfg)
    rb = cfg.taa.risk_budget
    assert res.defensiveness.iloc[-1] == pytest.approx(1.0)
    assert res.risk_scale.iloc[-1] == pytest.approx(1 - rb.max_cut)
    cash_tilted = res.tilted[cfg.cash].iloc[-1]
    assert res.target[cfg.cash].iloc[-1] == pytest.approx(cash_tilted + (1 - cash_tilted) * rb.max_cut)
    assert res.target[cfg.cash].iloc[-1] < 0.5
    stacked = load_config(None, deep_merge(DEMO_OVERRIDES, {"taa": {"method": "stacked"}}))
    assert target_weights(_prices(stacked, falling, noise=0.005), _probs(**NEUTRAL), stacked).target[cfg.cash].iloc[-1] == pytest.approx(1.0)


def test_canary_acts_only_through_the_single_budget(cfg):
    """카나리아만 나쁘면 방어 점수 = canary_weight 비중만큼이고, 모든 현금 외 자산이 같은 비율로 줄어든다."""
    bad = target_weights(_prices(cfg, {"BND": -0.02}, noise=0.01), _probs(**NEUTRAL), cfg)
    rb = cfg.taa.risk_budget
    stress = bad.canary_bad.iloc[-1]
    assert 0.4 < stress <= 0.5  # 카나리아 둘 중 BND 만 나쁨 (EEM 은 잡음 때문에 0 근처일 수 있다)
    d = (rb.trend_weight * bad.trend_deficit.iloc[-1] + rb.canary_weight * stress) / (rb.trend_weight + rb.canary_weight)
    expected = 1 - rb.max_cut * max(0.0, (d - rb.deadband) / (1 - rb.deadband))
    assert bad.risk_scale.iloc[-1] == pytest.approx(expected)
    other = [t for t in cfg.tickers if t != cfg.cash]
    ratio = bad.target[other].iloc[-1] / bad.composed[other].iloc[-1]
    assert np.allclose(ratio, expected)


def test_trend_score_is_continuous_not_a_switch(cfg):
    """모멘텀이 0 을 살짝 넘나들어도 점수와 비중이 조금만 변한다 (v1 은 0/0.5/1 로 뛰었다)."""
    rb, tp = cfg.taa.risk_budget, cfg.taa.trend
    rates = np.linspace(-0.015, 0.025, 81)  # 월 수익률. 잡음(월 2%)에 비해 작은 간격으로 0 근처를 지나간다
    scores, weights = [], []
    for r in rates:
        prices = _prices(cfg, {"GLD": r}, noise=0.02, seed=3)
        score, _, _ = trend_strength(prices[cfg.tickers], cfg.cash, tp, rb)
        scores.append(score["GLD"].iloc[-1])
        weights.append(target_weights(prices, _probs(**NEUTRAL), cfg).target["GLD"].iloc[-1])
    scores, weights = np.array(scores), np.array(weights)
    assert scores[0] == 0.0 and scores[-1] == 1.0
    assert (np.diff(scores) >= -1e-12).all() and (np.diff(weights) >= -1e-12).all()  # 단조
    assert len(np.unique(np.round(scores, 6))) > 6  # 중간값이 여러 개 있다
    assert np.abs(np.diff(scores)).max() < 0.2 and np.abs(np.diff(weights)).max() < 0.01  # 절벽이 없다


def test_canary_stress_is_between_zero_and_one(cfg):
    prices = _prices(cfg, {"EEM": -0.03, "BND": 0.004}, noise=0.01)
    mom, stress = canary_stress(prices[list(cfg.canary)], cfg.taa.risk_budget)
    assert mom["EEM"].iloc[-1] < 0 < mom["BND"].iloc[-1]
    assert stress.iloc[-1] == pytest.approx(0.5)  # EEM 은 1, BND 는 0
    assert stress.dropna().between(0, 1).all() and stress.iloc[:12].isna().all()


def test_tilt_scale_shrinks_the_regime_tilt(cfg):
    prices = _prices(cfg)
    full = target_weights(prices, _probs(goldilocks=1.0), cfg)
    half = target_weights(prices, _probs(goldilocks=1.0), cfg, pd.Series(0.5, index=IDX))
    none = target_weights(prices, _probs(goldilocks=1.0), cfg, pd.Series(0.0, index=IDX))
    equity = [a.ticker for a in cfg.assets if a.asset_class == "equity"]
    assert full.target[equity].iloc[-1].sum() > half.target[equity].iloc[-1].sum() > none.target[equity].iloc[-1].sum()
    assert none.target.iloc[-1].to_numpy() == pytest.approx(none.strategic.reindex(cfg.tickers).to_numpy())


def test_partial_trading_moves_only_part_of_the_way():
    idx = pd.date_range("2025-01-31", periods=4, freq="ME")
    cols = ["A", "B", "CASH"]
    target = pd.DataFrame([[0.5, 0.3, 0.2], [0.3, 0.3, 0.4], [0.3, 0.3, 0.4], [0.3, 0.3, 0.4]], index=idx, columns=cols)
    returns = pd.DataFrame(0.0, index=idx, columns=cols)
    res = apply_turnover_band(target, returns, 0.04, [0, 0, 0], [0.6, 0.6, 1.0], trade_fraction=0.5)
    assert res.held.iloc[1].to_numpy() == pytest.approx([0.4, 0.3, 0.3])  # 0.2 차이의 절반
    assert res.held.iloc[2].to_numpy() == pytest.approx([0.35, 0.3, 0.35])  # 남은 0.1 의 절반
    assert res.held.iloc[3].to_numpy() == pytest.approx([0.325, 0.3, 0.375])  # 남은 거리 0.05 >= 밴드 0.04
    assert list(res.traded) == [True, True, True, True]
    wide = apply_turnover_band(target, returns, 0.08, [0, 0, 0], [0.6, 0.6, 1.0], trade_fraction=0.5)
    assert list(wide.traded) == [True, True, True, False]  # 남은 거리 0.05 < 밴드 0.08 이면 멈춘다
    assert np.allclose(res.held.sum(axis=1), 1.0)
    full = apply_turnover_band(target, returns, 0.05, [0, 0, 0], [0.6, 0.6, 1.0], trade_fraction=1.0)
    assert full.held.iloc[1].to_numpy() == pytest.approx([0.3, 0.3, 0.4])


def test_out_of_bounds_drift_is_fully_corrected_even_with_partial_trading():
    idx = pd.date_range("2025-01-31", periods=2, freq="ME")
    cols = ["A", "B", "CASH"]
    target = pd.DataFrame([[0.58, 0.22, 0.20]] * 2, index=idx, columns=cols)
    returns = pd.DataFrame([[0, 0, 0], [0.10, 0, 0]], index=idx, columns=cols)
    res = apply_turnover_band(target, returns, 0.05, [0, 0, 0], [0.6, 0.6, 1.0], trade_fraction=0.5)
    assert res.drifted.iloc[1, 0] > 0.6
    assert res.held.iloc[1].to_numpy() == pytest.approx([0.58, 0.22, 0.20])


def test_config_rejects_bad_risk_budget():
    from macro_regime_taa.config import ConfigError

    for over in ({"taa": {"method": "magic"}}, {"taa": {"trade_fraction": 0.0}},
                 {"taa": {"risk_budget": {"max_cut": 1.5}}}, {"taa": {"risk_budget": {"deadband": 1.0}}}):
        with pytest.raises(ConfigError):
            load_config(None, over)


# --------------------------------------------------------------------------- 합성 세계 여러 개


@pytest.fixture(scope="module")
def multi_seed():
    """보고용 시드 일부 (조정에 쓰지 않은 시드). 전체 표는 ``python -m macro_regime_taa seeds`` 로 만든다."""
    seeds = REPORT_SEEDS[:6]
    v1 = run_seeds(seeds, {"taa": {"method": "stacked", "trade_fraction": 1.0}, "model": {"disagreement_shrink": 0.0}})
    v2 = run_seeds(seeds)
    return v1, v2


def test_tuning_and_report_seeds_do_not_overlap():
    assert not set(TUNING_SEEDS) & set(REPORT_SEEDS)
    assert len(REPORT_SEEDS) >= 20


def test_v2_is_not_stacked_defensive(multi_seed):
    v1, v2 = multi_seed
    s1, s2 = summarise(v1), summarise(v2)
    assert s1["cash"] > 0.40  # v1: 평균 현금이 절반 가까이
    assert 0.05 < s2["cash_calm"] < 0.25  # v2: 평상시 현금 5~25%
    assert (v2["cash_calm"] < 0.25).all() and (v2["cash_max"] < 0.50).all()
    assert s2["cash_stress"] > s2["cash_calm"]  # 스트레스 구간에서는 더 방어적이다
    assert (v2["turnover"] < 0.6).all() and s2["turnover"] < 0.5 * s1["turnover"]


def test_v2_is_not_systematically_worse_than_strategic(multi_seed):
    """합성 세계의 수익률 자체는 의미가 없다. '체계적으로 지지 않는다'와 '낙폭을 키우지 않는다'만 확인한다."""
    _, v2 = multi_seed
    s = summarise(v2)
    assert s["active_mean"] > -0.002
    assert s["wins"] >= len(v2) / 2
    assert s["mdd_taa"] >= s["mdd_strategic"] - 0.01
    assert set(v2.columns) >= {"d_tilt", "d_trend", "d_budget", "d_trading", "brier_rule_g", "model_both"}
