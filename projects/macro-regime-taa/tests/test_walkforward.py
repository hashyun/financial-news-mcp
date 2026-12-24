"""미래 참조가 없다는 것과 워크포워드 계산을 확인한다."""

import numpy as np
import pandas as pd
import pytest

from macro_regime_taa.pipeline import signals_as_of
from macro_regime_taa.validation import newey_west_tstat, performance_stats, walk_forward

T = pd.Timestamp("2019-06-30")


def _frames(sig):
    """비교 대상: 국면 확률, 라벨, 목표 비중, 보유 비중, 헤지 신호."""
    return {
        "probs": sig.regime.probs,
        "label": sig.regime.label.to_frame(),
        "z": sig.regime.z,
        "target": sig.target.target,
        "held": sig.holding.held,
        "hedge": sig.hedge,
        # v2 에서 더한 것: 선행·동행 합성지수, HMM 필터 확률과 전망, 모형 불일치, 틸트 축소, 위험 예산
        "leading": sig.regime.leading,
        "coincident": sig.regime.coincident,
        "hmm": sig.model.probs,
        "hmm_forecast": sig.model.forecast,
        "disagreement": sig.disagreement,
        "tilt_scale": sig.target.tilt_scale.to_frame(),
        "risk_scale": sig.target.risk_scale.to_frame(),
        "trend_score": sig.target.trend_score,
    }


def _perturb_future(raw, cfg, after: pd.Timestamp, seed: int = 0):
    """``after`` 뒤의 가격 전부와, 그 시점에 아직 발표되지 않은 지표 값을 무작위로 바꾼다."""
    daily, macro = raw
    rng = np.random.default_rng(seed)
    daily2 = daily.copy()
    future = daily2.index > after
    daily2.loc[future] = daily2.loc[future] * rng.uniform(0.3, 3.0, size=(int(future.sum()), daily2.shape[1]))
    macro2 = macro.copy()
    for spec in cfg.indicators:
        unpublished = macro2.index > after - pd.offsets.MonthEnd(spec.lag_months)
        macro2.loc[unpublished, spec.id] = macro2.loc[unpublished, spec.id] * rng.uniform(0.5, 1.5, int(unpublished.sum()))
    return daily2, macro2


def test_perturbing_the_future_does_not_change_past_signals(raw, cfg, rebuild, signals):
    daily2, macro2 = _perturb_future(raw, cfg, T)
    changed = rebuild(daily2, macro2)
    for name, frame in _frames(signals).items():
        pd.testing.assert_frame_equal(frame.loc[:T], _frames(changed)[name].loc[:T], obj=name)
    # 검정력 확인: 미래 구간에서는 실제로 값이 달라진다
    after = signals.target.target.loc[T + pd.offsets.MonthEnd(3):]
    assert not np.allclose(after.to_numpy(), changed.target.target.loc[after.index].to_numpy())
    assert not np.allclose(signals.regime.probs.loc[after.index].to_numpy(),
                           changed.regime.probs.loc[after.index].to_numpy())
    assert not np.allclose(signals.model.probs.loc[after.index].to_numpy(),
                           changed.model.probs.loc[after.index].to_numpy())


def test_perturbing_the_latest_known_data_does_change_the_signal(raw, cfg, rebuild, signals):
    """위 테스트가 '아무것도 안 바뀌어서' 통과한 게 아님을 확인한다: T 시점에 알려진 값을 바꾸면 T의 신호가 달라진다."""
    daily, macro = raw
    macro2 = macro.copy()
    for spec in cfg.indicators:
        ref = T - pd.offsets.MonthEnd(spec.lag_months)  # T에 쓸 수 있는 가장 최근 기준월
        macro2.loc[ref, spec.id] *= 1.03
    changed = rebuild(daily, macro2)
    assert abs(changed.regime.probs.loc[T, "p_growth_up"] - signals.regime.probs.loc[T, "p_growth_up"]) > 1e-6
    before = T - pd.offsets.MonthEnd(1)
    pd.testing.assert_frame_equal(changed.regime.probs.loc[:before], signals.regime.probs.loc[:before])

    # T월 가격을 반 토막 내면 추세 점수 1이던 자산의 T 시점 점수와 비중이 줄어든다 (이동평균 아래로 내려가므로)
    score = signals.target.trend_score.loc[T]
    ticker = next(t for t in cfg.tickers if t != cfg.cash and score[t] == 1.0 and signals.target.target.loc[T, t] > 0)
    daily2 = daily.copy()
    month = (daily2.index > before) & (daily2.index <= T)
    daily2.loc[month, ticker] = daily2.loc[month, ticker] * 0.5
    crashed = rebuild(daily2, macro)
    assert crashed.target.trend_score.loc[T, ticker] <= 0.5
    assert crashed.target.target.loc[T, ticker] < signals.target.target.loc[T, ticker]
    pd.testing.assert_frame_equal(crashed.target.target.loc[:before], signals.target.target.loc[:before])


@pytest.mark.parametrize("date", ["2012-03-31", "2019-06-30", "2024-02-29"])
def test_recomputing_with_only_knowable_data_gives_the_same_row(raw, cfg, signals, date):
    """그 날짜에 알 수 있던 데이터(가격 <= 날짜, 지표는 발표 시차 반영)만으로 다시 계산해도 같은 값이 나온다."""
    daily, macro = raw
    date = pd.Timestamp(date)
    then = signals_as_of(daily, macro, cfg, date)
    assert then.target.target.index[-1] == date
    for name, frame in _frames(then).items():
        pd.testing.assert_frame_equal(frame, _frames(signals)[name].loc[:date], obj=name)


def test_walk_forward_applies_weights_to_next_month_returns(signals, data, cfg):
    v = walk_forward(signals, data, cfg)
    assert list(v.returns.columns) == ["taa", "strategic", "benchmark", "benchmark_hedged"]
    assert v.returns.index[0] == signals.start + pd.offsets.MonthEnd(1)
    assert v.returns.index[-1] == data.as_of
    assert v.returns.notna().all().all()

    # 임의의 달을 골라 손으로 계산한 값과 맞춘다
    month = v.returns.index[100]
    decided = month - pd.offsets.MonthEnd(1)
    asset_ret = data.prices_base.loc[month, cfg.tickers] / data.prices_base.loc[decided, cfg.tickers] - 1.0
    held = signals.holding.held.loc[decided]
    cost = 0.0
    if signals.holding.traded.loc[decided]:
        cost = (held - signals.holding.drifted.loc[decided]).abs().sum() * cfg.taa.cost_bps / 1e4
    assert v.returns.loc[month, "taa"] == pytest.approx(float((held * asset_ret).sum()) - cost)
    assert v.returns.loc[month, "strategic"] == pytest.approx(float((signals.target.strategic * asset_ret).sum()))

    bench = data.prices_local[cfg.benchmark.ticker]
    bench_ret = bench.loc[month] / bench.loc[decided] - 1.0
    assert v.returns.loc[month, "benchmark"] == pytest.approx(bench_ret)
    assert v.returns.loc[month, "benchmark_hedged"] == pytest.approx((1 - signals.hedge.loc[decided, "ratio"]) * bench_ret)


def test_walk_forward_summary_is_consistent(signals, data, cfg):
    v = walk_forward(signals, data, cfg)
    assert np.isfinite(v.stats.to_numpy()).all()
    assert (v.stats["mdd"] <= 0).all() and (v.stats["vol"] > 0).all()
    # 헤지는 벤치마크 노출을 줄이기만 하므로 변동성이 더 클 수 없다
    assert v.stats.loc["benchmark_hedged", "vol"] <= v.stats.loc["benchmark", "vol"]
    assert 0 < v.hedge_on_share < 1 and 0 < v.traded_share <= 1
    assert v.regime_counts.sum() == len(v.returns)
    assert set(v.hit_rate) == {"quadrant", "growth", "inflation"}
    assert np.isfinite(v.active_tstat)


def test_base_currency_changes_returns_but_not_signals(cfg, raw):
    from macro_regime_taa.config import DEMO_OVERRIDES, deep_merge, load_config
    from macro_regime_taa.pipeline import assemble, build_signals

    local_cfg = load_config(None, deep_merge(DEMO_OVERRIDES, {"data": {"base_currency": "local"}}))
    daily, macro = raw
    krw = build_signals(assemble(daily, macro, cfg, cfg.data.synthetic_end), cfg)
    local = build_signals(assemble(daily, macro, local_cfg, cfg.data.synthetic_end), local_cfg)
    # 추세·카나리아 신호와 목표 비중은 현지통화 가격으로 만든다
    pd.testing.assert_frame_equal(krw.target.target, local.target.target)
    # 수익률은 달러 자산만 달라진다
    assert not np.allclose(krw.returns_base["SPY"].dropna(), local.returns_base["SPY"].dropna())
    assert np.allclose(krw.returns_base["069500.KS"].dropna(), local.returns_base["069500.KS"].dropna())


def test_performance_stats_on_a_known_path():
    r = pd.Series([0.10, -0.50, 0.20])
    s = performance_stats(r)
    assert s["mdd"] == pytest.approx(-0.50)
    assert s["worst_month"] == -0.50
    assert s["cagr"] == pytest.approx((1.1 * 0.5 * 1.2) ** 4 - 1)
    assert performance_stats(pd.Series([-0.1, 0.0]))["mdd"] == pytest.approx(-0.1)  # 시작점도 고점으로 본다
    assert np.isnan(performance_stats(pd.Series([0.01]))["vol"])


def test_newey_west_tstat():
    rng = np.random.default_rng(0)
    x = rng.normal(0.02, 1.0, 400)
    plain = x.mean() / (x.std(ddof=0) / np.sqrt(len(x)))
    assert newey_west_tstat(x, lags=0) == pytest.approx(plain)
    # 양의 자기상관이 있으면 HAC 표준오차가 커져서 t 값이 줄어든다
    ar = np.zeros(400)
    for t in range(1, 400):
        ar[t] = 0.7 * ar[t - 1] + rng.normal()
    ar += 0.5
    assert abs(newey_west_tstat(ar, lags=8)) < abs(newey_west_tstat(ar, lags=0))
    assert np.isnan(newey_west_tstat([0.1, 0.2]))
