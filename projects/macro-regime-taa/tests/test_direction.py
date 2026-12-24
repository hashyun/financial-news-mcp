"""앞을 보는 지표(금리차, 신용스프레드, 기대인플레이션)와 '방향' 블록."""

import numpy as np
import pandas as pd
import pytest

from macro_regime_taa.config import IndicatorSpec, load_config
from macro_regime_taa.data.synthetic import indicator_lead, simulate_world, synthetic_macro
from macro_regime_taa.pipeline import signals_as_of
from macro_regime_taa.regime import _direction_label, classify, composite, direction, level_z
from macro_regime_taa.report import build_snapshot

PARAMS = load_config().regime
IDX = pd.date_range("2000-01-31", periods=240, freq="ME")
NEW = ("us_slope", "kr_slope", "us_credit", "us_breakeven")


def _spec(id_, dimension="growth", signal="momentum", timing="coincident", sign=1, lag=0, weight=1.0):
    return IndicatorSpec(id=id_, name=id_, provider="fred", series=id_, region="US", dimension=dimension,
                         transform="level", sign=sign, lag_months=lag, weight=weight, timing=timing, signal=signal)


def test_default_config_has_forward_looking_indicators(cfg):
    by = {s.id: s for s in cfg.indicators}
    assert set(NEW) <= set(by)
    for name in NEW:
        assert by[name].timing == "leading" and by[name].lag_months == 0  # 시장 가격: 월말에 바로 안다
        assert by[name].optional  # 코드를 확인하지 못한 계열은 실패해도 멈추지 않는다
    assert by["us_slope"].signal == "level" and by["kr_slope"].signal == "level"
    assert by["us_credit"].sign == -1 and by["us_credit"].dimension == "growth"  # 스프레드 확대 = 성장 악화
    assert by["us_breakeven"].dimension == "inflation"
    assert by["kr_slope"].minus_series and by["kr_slope"].minus_items  # 10년 - 3년
    assert by["kr_exports"].timing == "leading" and by["us_unrate"].timing == "lagging"


def test_level_z_is_backward_looking_and_centred_on_the_past_mean():
    rng = np.random.default_rng(0)
    y = pd.Series(1.5 + rng.normal(0, 0.5, 200), index=IDX[:200])  # 평소 양수인 금리차
    dev, z = level_z(y, 120, 36, 3.0)
    assert z.iloc[:35].isna().all() and z.iloc[35:].notna().all()
    assert abs(z.dropna().mean()) < 0.3  # 평균이 0 근처: '평소 수준'이 중립이다 (0 이 중립이 아니다)
    pd.testing.assert_series_equal(z.iloc[:150], level_z(y.iloc[:150], 120, 36, 3.0)[1])
    t = 180
    assert dev.iloc[t] == pytest.approx(y.iloc[t] - y.iloc[t - 119: t + 1].mean())
    spike = y.copy()
    spike.iloc[-1] = -100.0
    assert level_z(spike, 120, 36, 3.0)[1].iloc[-1] == -3.0


def test_level_signal_reads_a_flat_curve_as_weak_growth():
    """금리차가 평소보다 낮으면(역전이 아니어도) 성장 점수가 내려간다. 모멘텀 신호였다면 변화가 없어 0 이다."""
    slope = pd.Series(np.r_[np.full(180, 2.0), np.full(60, 0.2)], index=IDX) + np.random.default_rng(1).normal(0, 0.05, 240)
    macro = pd.DataFrame({"slope": slope, "cpi": 100 + 0.1 * np.arange(240)})
    specs = [_spec("slope", signal="level", timing="leading"), _spec("cpi", "inflation")]
    res = classify(macro, specs, PARAMS)
    assert res.probs["p_growth_up"].iloc[-1] < 0.2
    assert 0.3 < res.probs["p_growth_up"].iloc[170] < 0.7
    mom = classify(macro, [_spec("slope", signal="momentum"), _spec("cpi", "inflation")], PARAMS)
    assert 0.3 < mom.probs["p_growth_up"].iloc[-1] < 0.7  # 낮은 수준에 머무는 동안 모멘텀은 0 근처


def test_timing_composites_split_the_indicators():
    z = pd.DataFrame({"lead": [1.0, 1.0], "coin": [-1.0, -1.0], "lag": [-3.0, np.nan]}, index=IDX[:2])
    specs = [_spec("lead", timing="leading"), _spec("coin"), _spec("lag", timing="lagging")]
    assert composite(z, specs, "growth", timing=("leading",)).iloc[0] == 1.0
    assert composite(z, specs, "growth", timing=("coincident", "lagging")).tolist() == [-2.0, -1.0]
    assert composite(z, specs, "growth").iloc[0] == pytest.approx(-1.0)
    only_coin = [_spec("coin")]
    assert composite(z, only_coin, "growth", timing=("leading",)).isna().all()  # 선행지표가 없으면 NaN


@pytest.mark.parametrize("change, gap, expected", [
    (0.3, 0.3, "up"), (0.3, 0.0, "up"), (-0.3, -0.3, "down"), (-0.3, 0.05, "down"),
    (-0.3, 0.4, "turning_up"), (0.0, 0.4, "turning_up"), (0.3, -0.4, "turning_down"), (0.05, -0.4, "turning_down"),
    (0.05, 0.05, "flat"), (0.3, float("nan"), "up"), (float("nan"), float("nan"), "flat"),
])
def test_direction_label(change, gap, expected):
    assert _direction_label(change, gap, 0.15) == expected


def test_direction_block_matches_the_signal_frames(cfg, signals, data):
    d = direction(signals.regime, cfg.indicators, cfg.regime, data.as_of)
    k = cfg.regime.direction_window
    assert d["window"] == k
    before = signals.regime.smoothed.index[signals.regime.smoothed.index.get_loc(data.as_of) - k]
    for dim in ("growth", "inflation"):
        x = d["dimensions"][dim]
        assert x["level"] == pytest.approx(signals.regime.smoothed.loc[data.as_of, dim])
        assert x["change"] == pytest.approx(x["level"] - signals.regime.smoothed.loc[before, dim])
        assert x["gap"] == pytest.approx(signals.regime.leading.loc[data.as_of, dim] - signals.regime.coincident.loc[data.as_of, dim])
        assert x["label"] in ("up", "down", "flat", "turning_up", "turning_down")
    leaders = {r["id"] for r in d["leaders"]}
    assert leaders == {s.id for s in cfg.indicators if s.timing == "leading"}
    assert d["leading_regime"] in ("goldilocks", "reflation", "stagflation", "deflation")
    assert sum(d["leading_probs"].values()) == pytest.approx(1.0)


@pytest.mark.parametrize("date", ["2014-08-31", "2021-01-31"])
def test_direction_and_new_indicators_have_no_lookahead(raw, cfg, signals, date):
    """그 날짜에 알 수 있던 자료만으로 다시 계산한 방향 블록·지표 z·선행 합성지수가 전체 계산과 같다."""
    daily, macro = raw
    date = pd.Timestamp(date)
    then = signals_as_of(daily, macro, cfg, date)
    a = direction(then.regime, cfg.indicators, cfg.regime, date)
    b = direction(signals.regime, cfg.indicators, cfg.regime, date)
    for dim in ("growth", "inflation"):
        for key in ("level", "change", "leading", "coincident", "gap"):
            assert a["dimensions"][dim][key] == pytest.approx(b["dimensions"][dim][key])
        assert a["dimensions"][dim]["label"] == b["dimensions"][dim]["label"]
    assert a["leading_regime"] == b["leading_regime"]
    for name in NEW:
        assert then.regime.z.loc[date, name] == pytest.approx(signals.regime.z.loc[date, name])


def test_new_indicators_enter_exactly_at_their_release_month(cfg, raw):
    """시차 0 인 시장 지표: 기준월 T 의 값은 T 의 신호부터 들어가고 그 전에는 들어가지 않는다."""
    _, macro = raw
    base = classify(macro, cfg.indicators, cfg.regime)
    ref = pd.Timestamp("2018-09-30")
    for name in NEW:
        spec = next(s for s in cfg.indicators if s.id == name)
        bumped = macro.copy()
        bumped.loc[ref, name] += 0.5
        changed = classify(bumped, cfg.indicators, cfg.regime)
        diff = (changed.z[name] - base.z[name]).abs()
        assert diff[diff > 1e-12].index[0] == ref + pd.offsets.MonthEnd(spec.lag_months)
        lead = changed.leading[spec.dimension] - base.leading[spec.dimension]
        assert lead.loc[: ref - pd.offsets.MonthEnd(1)].abs().max() == 0.0 and abs(lead.loc[ref]) > 0
        coin = changed.coincident[spec.dimension] - base.coincident[spec.dimension]
        assert coin.abs().max() == 0.0  # 선행지표는 동행 합성지수에 들어가지 않는다


def test_future_macro_values_do_not_change_todays_direction(raw, cfg, rebuild, signals):
    daily, macro = raw
    T = pd.Timestamp("2019-06-30")
    macro2 = macro.copy()
    rng = np.random.default_rng(5)
    for spec in cfg.indicators:
        later = macro2.index > T - pd.offsets.MonthEnd(spec.lag_months)
        macro2.loc[later, spec.id] = macro2.loc[later, spec.id] + rng.normal(0, 1.0, int(later.sum()))
    changed = rebuild(daily, macro2)
    a = direction(changed.regime, cfg.indicators, cfg.regime, T)
    b = direction(signals.regime, cfg.indicators, cfg.regime, T)
    assert a["dimensions"] == b["dimensions"] and a["leaders"] == b["leaders"]


def test_synthetic_leading_indicators_really_lead(cfg):
    """생성기에 넣은 선행 시차: 금리차 z 는 지금 상태보다 몇 달 뒤 상태와 더 닮았다."""
    world = simulate_world("2026-11-30", 11)
    macro = synthetic_macro(cfg.indicators, world, 11)
    res = classify(macro, cfg.indicators, cfg.regime)
    state = world.growth_state
    z = res.z_ref["us_slope"].dropna()
    now = z.corr(state.reindex(z.index))
    ahead = z.corr(state.shift(-9).reindex(z.index))
    assert ahead > now + 0.1
    by = {s.id: s for s in cfg.indicators}
    assert indicator_lead(by["us_slope"]) == 9 and indicator_lead(by["us_unrate"]) == -3
    assert indicator_lead(by["us_indpro"]) == 0 and indicator_lead(by["kr_leading"]) == 3


def test_snapshot_carries_direction_and_model_check(data, signals, cfg):
    snap = build_snapshot(data, signals, cfg)
    assert set(snap.direction["dimensions"]) == {"growth", "inflation"}
    assert snap.model["available"] and snap.model["regime"] in ("goldilocks", "reflation", "stagflation", "deflation")
    assert snap.model["verdict"].startswith(("일치", "부분 일치", "불일치"))
    assert 0.5 <= snap.model["tilt_scale"] <= 1.0
    assert snap.risk["cash_cap"] < 0.5 and 0 <= snap.risk["defensiveness"] <= 1
    assert snap.after_trade.sum() == pytest.approx(1.0)
