import numpy as np
import pandas as pd
import pytest

from macro_regime_taa.config import DEMO_OVERRIDES, QUADRANTS, deep_merge, load_config
from macro_regime_taa.taa import (
    above_sma,
    apply_turnover_band,
    momentum_12_1,
    momentum_13612w,
    one_way_turnover,
    project_weights,
    regime_multipliers,
    target_weights,
)

IDX = pd.date_range("2020-01-31", periods=30, freq="ME")
TOL = 1e-9


def _prices(cfg, trends: dict[str, float] | None = None, default: float = 0.01) -> pd.DataFrame:
    """티커마다 일정한 월 수익률로 움직이는 가격. 현금은 월 0.2%."""
    trends = trends or {}
    tickers = dict.fromkeys([*cfg.tickers, *cfg.canary])
    t = np.arange(len(IDX))
    out = {}
    for ticker in tickers:
        rate = trends.get(ticker, 0.002 if ticker == cfg.cash else default)
        out[ticker] = 100.0 * (1.0 + rate) ** t
    return pd.DataFrame(out, index=IDX)


def _probs(**kwargs: float) -> pd.DataFrame:
    row = {q: kwargs.get(q, 0.0) for q in QUADRANTS}
    assert abs(sum(row.values()) - 1.0) < 1e-12
    return pd.DataFrame([row] * len(IDX), index=IDX)


NEUTRAL = dict(goldilocks=0.25, reflation=0.25, stagflation=0.25, deflation=0.25)


# --------------------------------------------------------------------------- signals


def test_momentum_definitions():
    p = pd.DataFrame({"A": 100.0 * 1.01 ** np.arange(14)})
    assert momentum_12_1(p)["A"].iloc[13] == pytest.approx(1.01**11 - 1)  # P[t-1] / P[t-12] - 1
    assert momentum_12_1(p)["A"].iloc[:12].isna().all()
    r = {k: 1.01**k - 1 for k in (1, 3, 6, 12)}
    expected = (12 * r[1] + 4 * r[3] + 2 * r[6] + r[12]) / 4
    assert momentum_13612w(p)["A"].iloc[13] == pytest.approx(expected)
    flags = above_sma(p, 10)["A"]
    assert flags.iloc[:9].isna().all() and (flags.iloc[9:] == 1.0).all()


def test_regime_multiplier_is_probability_weighted():
    tilts = {"goldilocks": {"equity": 1.3}, "deflation": {"equity": 0.7, "bond": 1.5}}
    probs = pd.DataFrame({"goldilocks": [1.0, 0.5, np.nan], "reflation": [0.0, 0.0, np.nan],
                          "stagflation": [0.0, 0.0, np.nan], "deflation": [0.0, 0.5, np.nan]})
    m = regime_multipliers(probs, {"SPY": "equity", "IEF": "bond", "XYZ": "unknown"}, tilts, 1.0)
    assert list(m["SPY"]) == pytest.approx([1.3, 1.0, 1.0])
    assert list(m["IEF"]) == pytest.approx([1.0, 1.25, 1.0])
    assert (m["XYZ"] == 1.0).all()  # 표에 없는 자산군, 확률이 없는 달은 배수 1
    half = regime_multipliers(probs, {"SPY": "equity"}, tilts, 0.5)
    assert half["SPY"].iloc[0] == pytest.approx(1.15)


# --------------------------------------------------------------------------- projection


def test_project_weights_always_feasible():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(3, 12))
        cash = int(rng.integers(0, n))
        lo = rng.uniform(0, 0.08, n)
        hi = np.maximum(rng.uniform(0.1, 0.5, n), lo)
        hi[cash] = 1.0
        raw = rng.uniform(0, 1, n) * rng.integers(0, 2, n) * rng.uniform(0.1, 3.0)
        w = project_weights(raw, lo, hi, cash)
        assert w.sum() == pytest.approx(1.0)
        assert (w >= lo - TOL).all() and (w <= hi + TOL).all()


def test_project_weights_leaves_feasible_weights_alone():
    raw = np.array([0.3, 0.2, 0.1, 0.0])
    w = project_weights(raw, np.zeros(4), np.array([0.35, 0.35, 0.35, 1.0]), cash=3)
    assert w == pytest.approx([0.3, 0.2, 0.1, 0.4])


def test_project_weights_caps_and_sends_excess_to_cash():
    w = project_weights(np.array([0.6, 0.3, 0.1]), np.zeros(3), np.array([0.35, 0.35, 1.0]), cash=2)
    assert w == pytest.approx([0.35, 0.30, 0.35])


def test_project_weights_respects_cash_floor():
    lo, hi = np.array([0.0, 0.0, 0.2]), np.array([0.6, 0.6, 1.0])
    w = project_weights(np.array([0.5, 0.5, 0.0]), lo, hi, cash=2)
    assert w == pytest.approx([0.4, 0.4, 0.2])


# --------------------------------------------------------------------------- target weights


def test_no_tilt_all_trends_up_gives_strategic_weights(cfg):
    flat = load_config(None, deep_merge(DEMO_OVERRIDES, {"taa": {"tilt_strength": 0.0}}))
    res = target_weights(_prices(flat), _probs(**NEUTRAL), flat)
    last = res.target.iloc[-1]
    assert last.to_numpy() == pytest.approx(res.strategic.reindex(flat.tickers).to_numpy())
    assert not res.valid.iloc[:12].any() and res.valid.iloc[12:].all()  # 12개월 이력이 쌓여야 신호가 나온다


def test_regime_tilt_direction(cfg):
    prices = _prices(cfg)
    base = target_weights(prices, _probs(**NEUTRAL), cfg).target.iloc[-1]
    gold = target_weights(prices, _probs(goldilocks=1.0), cfg).target.iloc[-1]
    defl = target_weights(prices, _probs(deflation=1.0), cfg).target.iloc[-1]
    stag = target_weights(prices, _probs(stagflation=1.0), cfg).target.iloc[-1]
    equity = [a.ticker for a in cfg.assets if a.asset_class == "equity"]
    bonds = [a.ticker for a in cfg.assets if a.asset_class == "bond"]
    assert gold[equity].sum() > base[equity].sum() > defl[equity].sum()
    assert defl[bonds].sum() > base[bonds].sum() > gold[bonds].sum() - 1e-12
    assert stag["GLD"] > base["GLD"] and stag[equity].sum() < base[equity].sum()
    for w in (base, gold, defl, stag):
        assert w.sum() == pytest.approx(1.0)


def test_trend_filter_moves_weight_to_cash(cfg_stacked):
    cfg = cfg_stacked
    up = target_weights(_prices(cfg), _probs(**NEUTRAL), cfg)
    down = target_weights(_prices(cfg, {"TLT": -0.01}), _probs(**NEUTRAL), cfg)
    assert down.trend_score["TLT"].iloc[-1] == 0.0
    assert down.target["TLT"].iloc[-1] == 0.0
    moved = up.target["TLT"].iloc[-1]
    assert down.target[cfg.cash].iloc[-1] == pytest.approx(up.target[cfg.cash].iloc[-1] + moved)
    others = [t for t in cfg.tickers if t not in ("TLT", cfg.cash)]
    assert down.target[others].iloc[-1].to_numpy() == pytest.approx(up.target[others].iloc[-1].to_numpy())


def test_trend_score_is_half_when_signals_disagree(cfg_stacked):
    cfg = cfg_stacked
    # 오래 오르다가 마지막 달에 급락: 12-1 모멘텀(최근 1개월 제외)은 아직 양수, 가격은 10개월 이동평균 아래
    prices = _prices(cfg)
    prices.loc[IDX[-1], "GLD"] *= 0.80
    res = target_weights(prices, _probs(**NEUTRAL), cfg)
    assert res.momentum["GLD"].iloc[-1] > res.momentum[cfg.cash].iloc[-1]
    assert res.above_sma["GLD"].iloc[-1] == 0.0
    assert res.trend_score["GLD"].iloc[-1] == 0.5


def test_canary_scales_down_risky_assets_only(cfg_stacked):
    cfg = cfg_stacked
    good = target_weights(_prices(cfg), _probs(**NEUTRAL), cfg)
    # BND만 하락 추세: 카나리아 2개 중 1개가 나쁨 -> b = 0.5
    bad = target_weights(_prices(cfg, {"BND": -0.01}), _probs(**NEUTRAL), cfg)
    assert bad.canary_bad.iloc[-1] == 0.5 and good.canary_bad.iloc[-1] == 0.0
    cut = 1.0 - cfg.taa.canary_strength * 0.5
    for a in cfg.assets:
        g, b = good.target[a.ticker].iloc[-1], bad.target[a.ticker].iloc[-1]
        if a.role == "risky":
            assert b == pytest.approx(g * cut)
        elif a.role == "defensive":
            assert b == pytest.approx(g)
        else:
            assert b > g
    assert bad.target.iloc[-1].sum() == pytest.approx(1.0)


def test_everything_falling_ends_in_cash(cfg_stacked):
    cfg = cfg_stacked
    falling = {t: -0.02 for t in [*cfg.tickers, *cfg.canary] if t != cfg.cash}
    res = target_weights(_prices(cfg, falling), _probs(**NEUTRAL), cfg)
    assert res.target[cfg.cash].iloc[-1] == pytest.approx(1.0)


def test_pipeline_weights_respect_constraints(cfg, signals, signals_stacked):
    lo, hi = (np.array(x) for x in cfg.bounds())
    for sig in (signals, signals_stacked):
        for frame in (sig.target.target, sig.holding.held):
            rows = frame.dropna()
            assert len(rows) > 200
            assert np.allclose(rows.sum(axis=1), 1.0)
            assert (rows.to_numpy() >= lo - TOL).all() and (rows.to_numpy() <= hi + TOL).all()
    assert set(np.unique(signals_stacked.target.trend_score.dropna().to_numpy())) <= {0.0, 0.5, 1.0}
    scores = signals.target.trend_score.dropna().to_numpy()
    assert scores.min() >= 0.0 and scores.max() <= 1.0 and len(np.unique(scores)) > 10  # v2 는 연속 점수


def test_custom_bounds_are_enforced():
    raw_over = {"taa": {"max_weight": 0.15, "min_weight": 0.02, "method": "stacked"}}
    tight = load_config(None, deep_merge(DEMO_OVERRIDES, raw_over))
    res = target_weights(_prices(tight, {"TLT": -0.01}), _probs(goldilocks=1.0), tight)
    last = res.target.iloc[-1]
    assert last.sum() == pytest.approx(1.0)
    assert last["TLT"] == pytest.approx(0.02)  # 추세로 빠져도 하한은 남는다
    assert last.drop(tight.cash).max() <= 0.15 + TOL


# --------------------------------------------------------------------------- turnover band


def _band_inputs(targets, returns):
    idx = pd.date_range("2025-01-31", periods=len(targets), freq="ME")
    cols = ["A", "B", "CASH"]
    return pd.DataFrame(targets, index=idx, columns=cols), pd.DataFrame(returns, index=idx, columns=cols)


def test_small_changes_do_not_trigger_rebalancing():
    target, returns = _band_inputs(
        [[0.50, 0.30, 0.20], [0.52, 0.29, 0.19], [0.51, 0.30, 0.19], [0.30, 0.30, 0.40]],
        [[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0]],
    )
    res = apply_turnover_band(target, returns, 0.05, [0, 0, 0], [0.6, 0.6, 1.0])
    assert list(res.traded) == [True, False, False, True]
    # 거래하지 않은 달의 보유 비중은 전월 비중이 수익률만큼 움직인 값이다
    grown = np.array([0.50 * 1.01, 0.30, 0.20])
    assert res.held.iloc[1].to_numpy() == pytest.approx(grown / grown.sum())
    assert res.held.iloc[3].to_numpy() == pytest.approx([0.30, 0.30, 0.40])
    assert res.turnover.iloc[3] >= 0.05 > res.turnover.iloc[2]
    assert np.allclose(res.held.sum(axis=1), 1.0)


def test_zero_band_always_trades_and_matches_target():
    target, returns = _band_inputs([[0.5, 0.3, 0.2], [0.52, 0.29, 0.19]], [[0, 0, 0], [0.01, 0, 0]])
    res = apply_turnover_band(target, returns, 0.0, [0, 0, 0], [1, 1, 1])
    pd.testing.assert_frame_equal(res.held, target)


def test_drift_outside_bounds_forces_rebalancing():
    target, returns = _band_inputs([[0.58, 0.22, 0.20], [0.58, 0.22, 0.20]], [[0, 0, 0], [0.10, 0, 0]])
    res = apply_turnover_band(target, returns, 0.05, [0, 0, 0], [0.6, 0.6, 1.0])
    assert res.drifted.iloc[1, 0] > 0.6 and res.turnover.iloc[1] < 0.05
    assert bool(res.traded.iloc[1])
    assert res.held.iloc[1].to_numpy() == pytest.approx([0.58, 0.22, 0.20])


def test_one_way_turnover():
    assert one_way_turnover(np.array([0.6, 0.4]), np.array([0.5, 0.5])) == pytest.approx(0.1)
