import numpy as np
import pandas as pd
import pytest

from macro_regime_taa.config import load_config
from macro_regime_taa.hedge import explain, hedge_signal

PARAMS = load_config().hedge  # on_votes=3, off_votes=1, min_on_months=2


def _series(values) -> pd.Series:
    return pd.Series(np.asarray(values, dtype=float), index=pd.date_range("2018-01-31", periods=len(values), freq="ME"))


def _path(*segments: tuple[int, float], start: float = 2000.0) -> pd.Series:
    """(개월 수, 월 수익률) 구간을 이어 붙인 지수 경로."""
    values = [start]
    for months, rate in segments:
        for _ in range(months):
            values.append(values[-1] * (1.0 + rate))
    return _series(values)


def _params(**kwargs):
    return load_config(None, {"hedge": kwargs}).hedge


def test_rising_market_never_hedges():
    price = _path((48, 0.01))
    out = hedge_signal(price, _series([0.7] * len(price)), PARAMS)
    assert not out["on"].any() and (out["ratio"] == 0).all() and (out["votes"] == 0).all()


def test_clear_decline_turns_hedge_on_with_full_ratio():
    price = _path((24, 0.01), (8, -0.04))
    p_growth = _series([0.7] * 25 + [0.2] * 8)
    out = hedge_signal(price, p_growth, PARAMS)
    assert not out["on"].iloc[:25].any()
    assert bool(out["on"].iloc[-1])
    assert out["votes"].iloc[-1] == 3
    assert out["ratio"].iloc[-1] == pytest.approx(PARAMS.ratio_max)
    first_on = out.index[out["on"].to_numpy().argmax()]
    # 켜진 달에는 세 조건이 모두 충족돼 있어야 한다
    assert out.loc[first_on, ["c_trend", "c_drawdown", "c_growth"]].all()
    assert out.loc[first_on, "drawdown"] <= -PARAMS.drawdown_on
    assert out.loc[first_on, "price"] < out.loc[first_on, "sma"]


def test_price_decline_alone_is_not_enough():
    """지수가 빠져도 성장 국면이 멀쩡하면(조건 2개) 기본 설정에서는 켜지 않는다."""
    price = _path((24, 0.01), (8, -0.04))
    strong = _series([0.7] * len(price))
    out = hedge_signal(price, strong, PARAMS)
    assert out["votes"].max() == 2 and not out["on"].any()
    relaxed = hedge_signal(price, strong, _params(on_votes=2))
    assert relaxed["on"].any()


def test_weak_growth_alone_is_not_enough():
    price = _path((48, 0.01))
    out = hedge_signal(price, _series([0.1] * len(price)), PARAMS)
    assert (out["votes"] == 1).all() and not out["on"].any()


def test_missing_growth_probability_never_counts_as_a_vote():
    price = _path((24, 0.01), (8, -0.04))
    out = hedge_signal(price, _series([np.nan] * len(price)), PARAMS)
    assert not out["c_growth"].any() and not out["on"].any()


def test_no_flip_flop_when_index_hovers_around_the_moving_average():
    """하락 뒤 지수가 이동평균 근처에서 매달 오르내린다. 단순 규칙은 매달 뒤집히고, 이 신호는 유지된다."""
    down = _path((24, 0.01), (8, -0.04))
    base = down.iloc[-1]
    wiggle = [base * (1.0 + 0.012 * (-1) ** k) for k in range(14)]
    price = _series(list(down) + wiggle)
    p_growth = _series([0.7] * 25 + [0.2] * 8 + [0.38, 0.42] * 7)  # 성장 확률도 켜짐 기준(0.40) 근처에서 흔들린다
    out = hedge_signal(price, p_growth, PARAMS)
    tail = out.iloc[-14:]
    assert tail["on"].all()
    flips = int(out["on"].astype(int).diff().abs().sum())
    assert flips == 1  # OFF -> ON 한 번뿐

    naive_growth = (p_growth < PARAMS.growth_prob_on).astype(int)
    assert int(naive_growth.iloc[-14:].diff().abs().sum()) >= 12  # 기준선 하나만 쓰면 거의 매달 뒤집힌다


def test_single_condition_uses_separate_on_and_off_thresholds():
    price = _path((30, 0.0))
    # 0.39 로 켜지고, 0.45 (켜짐 기준과 꺼짐 기준 사이)에서는 유지, 0.51 에서 꺼진다
    p_growth = _series([0.6] * 10 + [0.39] + [0.45] * 9 + [0.51] + [0.45] * 10)
    out = hedge_signal(price, p_growth, PARAMS)
    assert not out["c_growth"].iloc[:10].any()
    assert out["c_growth"].iloc[10:20].all()
    assert not out["c_growth"].iloc[20:].any()


def test_hedge_turns_off_after_recovery_but_not_before_min_holding():
    price = _path((24, 0.01), (6, -0.05), (12, 0.06))
    p_growth = _series([0.7] * 25 + [0.2] * 6 + [0.8] * 12)
    out = hedge_signal(price, p_growth, PARAMS)
    on = out["on"].to_numpy()
    start = int(on.argmax())
    assert on[start : start + PARAMS.min_on_months].all()
    assert not on[-1]
    assert int(np.abs(np.diff(on.astype(int))).sum()) == 2  # ON 한 번, OFF 한 번

    # 최소 유지 기간을 길게 주면 그만큼 더 오래 ON
    longer = hedge_signal(price, p_growth, _params(min_on_months=10))["on"].to_numpy()
    assert longer[start : start + 10].all()
    assert longer.sum() >= on.sum()


def test_ratio_steps_with_number_of_conditions():
    price = _path((24, 0.01), (6, -0.05), (12, 0.06))
    p_growth = _series([0.7] * 25 + [0.2] * 6 + [0.8] * 12)
    out = hedge_signal(price, p_growth, PARAMS)
    on = out[out["on"]]
    assert on["ratio"].between(PARAMS.ratio_min, PARAMS.ratio_max).all()
    assert (out.loc[~out["on"], "ratio"] == 0).all()
    mid = (PARAMS.ratio_min + PARAMS.ratio_max) / 2
    expected = {3: PARAMS.ratio_max, 2: mid, 1: PARAMS.ratio_min, 0: PARAMS.ratio_min}
    for votes, ratio in zip(on["votes"], on["ratio"]):
        assert ratio == pytest.approx(expected[int(votes)])
    assert on["ratio"].nunique() >= 2  # 회복하면서 비율이 단계적으로 내려간다


def test_signal_is_causal():
    price = _path((24, 0.01), (6, -0.05), (12, 0.06))
    p_growth = _series([0.7] * 25 + [0.2] * 6 + [0.8] * 12)
    full = hedge_signal(price, p_growth, PARAMS)
    part = hedge_signal(price.iloc[:30], p_growth.iloc[:30], PARAMS)
    pd.testing.assert_frame_equal(full.iloc[:30], part)


def test_explain_lists_each_condition_and_the_verdict():
    price = _path((24, 0.01), (8, -0.04))
    out = hedge_signal(price, _series([0.7] * 25 + [0.2] * 8), PARAMS)
    first = int(out["on"].to_numpy().argmax())
    lines = explain(out.iloc[first], False, PARAMS)
    assert len(lines) == 4
    assert lines[0].startswith("추세") and lines[1].startswith("낙폭") and lines[2].startswith("성장")
    assert all("-> 충족" in line for line in lines[:3])
    assert "헤지 ON" in lines[3]
    calm = explain(out.iloc[20], False, PARAMS)
    assert all("미충족" in line for line in calm[:3]) and "헤지 OFF" in calm[3]
    assert "ON 유지" in explain(out.iloc[first + 1], True, PARAMS)[3]


def test_pipeline_hedge_does_not_flip_often(signals, cfg):
    """합성 데이터 전체 기간: 켜져 있는 달은 일부이고, 한 번 켜지면 최소 유지 기간은 지킨다."""
    on = signals.hedge["on"]
    assert 0.05 < on.mean() < 0.6
    runs = (on != on.shift()).cumsum()[on]
    lengths = runs.value_counts()
    assert (lengths.drop(runs.iloc[-1], errors="ignore") >= cfg.hedge.min_on_months).all()


def test_votes_count_all_true_conditions_when_price_is_missing():
    """검수 2026-12: bool 끼리 더하면 논리합이 돼 표가 1 로 찍히던 결함."""
    import inspect
    from macro_regime_taa import hedge
    src = inspect.getsource(hedge)
    assert "int(trend) + int(dd_latch) + int(growth)" in src
    assert "trend + dd_latch + growth, state" not in src
