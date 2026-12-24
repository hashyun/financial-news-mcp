import numpy as np
import pandas as pd
import pytest

from macro_regime_taa.config import QUADRANTS, IndicatorSpec, load_config
from macro_regime_taa.regime import (
    classify,
    composite,
    drivers,
    hard_labels,
    momentum,
    quadrant_probabilities,
    smooth,
    transform,
    up_probability,
    zero_anchored_z,
)

PARAMS = load_config().regime
IDX = pd.date_range("2000-01-31", periods=240, freq="ME")


def _spec(id_, dimension, transform_="level", sign=1, lag=0, weight=1.0):
    return IndicatorSpec(id=id_, name=id_, provider="fred", series=id_, region="US", dimension=dimension,
                         transform=transform_, sign=sign, lag_months=lag, weight=weight)


def _wave(phase_months: float, period: int = 48) -> pd.Series:
    t = np.arange(len(IDX))
    return pd.Series(100 + 5 * np.sin(2 * np.pi * (t - phase_months) / period), index=IDX)


# --------------------------------------------------------------------------- building blocks


def test_transforms():
    x = pd.Series(np.arange(1.0, 26.0), index=IDX[:25])
    assert transform(x, "yoy").iloc[12] == pytest.approx(13.0 / 1.0 - 1.0)
    assert transform(x, "diff12").iloc[24] == 12.0
    assert transform(x, "level").equals(x)
    assert transform(x, "yoy").iloc[:12].isna().all()
    with pytest.raises(ValueError):
        transform(x, "log")


def test_momentum_is_short_minus_long_average():
    y = pd.Series(np.arange(24.0), index=IDX[:24])  # 매달 1씩 오르는 계열
    m = momentum(y, 3, 12)
    assert m.iloc[:11].isna().all()
    assert m.iloc[-1] == pytest.approx(np.mean([21, 22, 23]) - np.mean(np.arange(12, 24)))
    assert (m.dropna() > 0).all()


def test_zero_anchored_z_keeps_the_sign_and_is_clipped():
    rng = np.random.default_rng(0)
    m = pd.Series(rng.normal(0.5, 1.0, 200), index=IDX[:200])  # 평균이 0이 아닌 모멘텀
    z = zero_anchored_z(m, 120, 36, 3.0)
    valid = z.dropna()
    assert z.iloc[:35].isna().all() and len(valid) == 165
    assert (np.sign(valid) == np.sign(m.loc[valid.index])).all()  # 평균을 빼지 않으므로 부호가 유지된다
    assert valid.abs().max() <= 3.0
    spike = m.copy()
    spike.iloc[-1] = 1e6
    assert zero_anchored_z(spike, 120, 36, 3.0).iloc[-1] == 3.0


def test_rolling_statistics_use_only_past_data():
    rng = np.random.default_rng(1)
    m = pd.Series(rng.normal(size=200), index=IDX[:200])
    full = zero_anchored_z(m, 120, 36, 3.0)
    part = zero_anchored_z(m.iloc[:150], 120, 36, 3.0)
    pd.testing.assert_series_equal(full.iloc[:150], part)
    pd.testing.assert_series_equal(smooth(m, 1.0).iloc[:150], smooth(m.iloc[:150], 1.0))


def test_composite_reweights_when_an_indicator_is_missing():
    specs = [_spec("a", "growth", weight=1.0), _spec("b", "growth", weight=3.0), _spec("c", "inflation")]
    z = pd.DataFrame({"a": [1.0, 1.0, np.nan], "b": [-1.0, np.nan, np.nan], "c": [0.5, 0.5, 0.5]}, index=IDX[:3])
    g = composite(z, specs, "growth")
    assert g.iloc[0] == pytest.approx((1.0 - 3.0) / 4.0)
    assert g.iloc[1] == pytest.approx(1.0)  # b가 없으면 a만으로
    assert np.isnan(g.iloc[2])
    with pytest.raises(ValueError):
        composite(z, specs, "growth", region="KR")


def test_probabilities_are_proper():
    s = pd.Series([-5.0, -1.0, 0.0, 1.0, 5.0, np.nan])
    p = up_probability(s, 1.0)
    assert p.iloc[2] == 0.5 and p.iloc[3] == pytest.approx(0.8413, abs=1e-4)
    assert p.dropna().between(0, 1).all() and p.dropna().is_monotonic_increasing
    assert np.isnan(p.iloc[5])
    quad = quadrant_probabilities(p, p.iloc[::-1].reset_index(drop=True))
    rows = quad[list(QUADRANTS)].dropna()
    assert np.allclose(rows.sum(axis=1), 1.0)
    assert ((rows >= 0) & (rows <= 1)).all().all()


def test_smaller_prob_scale_pushes_probabilities_to_the_extremes():
    s = pd.Series([0.5])
    assert up_probability(s, 0.5).iloc[0] > up_probability(s, 1.0).iloc[0] > 0.5


# --------------------------------------------------------------------------- labels


def test_hard_label_needs_a_margin_to_switch():
    """두 국면의 확률이 엎치락뒤치락해도 차이가 margin 이내면 라벨이 바뀌지 않는다."""
    a = np.array([0.40, 0.36, 0.38, 0.36, 0.38, 0.30])
    b = np.array([0.30, 0.38, 0.36, 0.38, 0.36, 0.45])
    rest = (1 - a - b) / 2
    probs = pd.DataFrame({"goldilocks": a, "reflation": b, "stagflation": rest, "deflation": rest})
    sticky = hard_labels(probs, 0.05)
    assert list(sticky) == ["goldilocks"] * 5 + ["reflation"]
    naive = hard_labels(probs, 0.0)
    assert list(naive) == ["goldilocks", "reflation", "goldilocks", "reflation", "goldilocks", "reflation"]


def test_label_is_empty_while_probabilities_are_missing():
    probs = pd.DataFrame({q: [np.nan, 0.25] for q in QUADRANTS})
    labels = hard_labels(probs, 0.05)
    assert pd.isna(labels.iloc[0]) and labels.iloc[1] in QUADRANTS


# --------------------------------------------------------------------------- end to end on a toy cycle


@pytest.mark.parametrize(
    "growth_phase, inflation_phase, expected",
    [(0, 24, "goldilocks"), (0, 0, "reflation"), (24, 0, "stagflation"), (24, 24, "deflation")],
)
def test_quadrant_from_direction_of_growth_and_inflation(growth_phase, inflation_phase, expected):
    """사인파의 오르는 구간/내리는 구간으로 네 국면을 각각 만든다."""
    specs = [_spec("g", "growth"), _spec("u", "growth", sign=-1), _spec("p", "inflation")]
    macro = pd.DataFrame({
        "g": _wave(growth_phase),
        "u": 200 - _wave(growth_phase),  # 실업률처럼 반대로 움직이는 지표 (sign=-1)
        "p": _wave(inflation_phase),
    })
    result = classify(macro, specs, PARAMS)
    date = IDX[198]  # 198 mod 48 = 6: phase 0 계열은 오른 지 18개월째, phase 24 계열은 내린 지 18개월째
    assert result.label.loc[date] == expected
    up_g, up_i = expected in ("goldilocks", "reflation"), expected in ("reflation", "stagflation")
    assert (result.probs.loc[date, "p_growth_up"] > 0.5) == up_g
    assert (result.probs.loc[date, "p_inflation_up"] > 0.5) == up_i
    assert result.probs.loc[date, expected] == result.probs.loc[date, list(QUADRANTS)].max()


def test_drivers_add_up_to_the_composite(cfg, signals, data):
    table = drivers(signals.regime, cfg.indicators, data.as_of)
    for dim in ("growth", "inflation"):
        total = table.loc[table["dimension"] == dim, "contribution"].sum()
        assert total == pytest.approx(signals.regime.composite.loc[data.as_of, dim])
    assert table["ref_month"].notna().all()
    lag = pd.Series({s.id: s.lag_months for s in cfg.indicators})
    # 발표 시차가 있는 지표의 기준월은 기준일보다 앞서고, 시장 가격 지표(시차 0)는 기준일과 같다
    assert (table.loc[lag[lag > 0].index, "ref_month"] < data.as_of).all()
    assert (table.loc[lag[lag == 0].index, "ref_month"] == data.as_of).all()


def test_classifier_recovers_the_hidden_synthetic_regime(signals, data):
    """합성 데이터에서는 정답을 안다. 무작위(사분면 25%, 차원 50%)보다 확실히 나아야 한다."""
    probs = signals.regime.probs.dropna()
    truth = data.true_regime.reindex(probs.index)
    growth = truth.isin(["goldilocks", "reflation"])
    inflation = truth.isin(["reflation", "stagflation"])
    assert ((probs["p_growth_up"] > 0.5) == growth).mean() > 0.60
    assert ((probs["p_inflation_up"] > 0.5) == inflation).mean() > 0.65
    assert (signals.regime.label.reindex(probs.index) == truth).mean() > 0.40
    # 확률이 높을수록 실제로 상승 국면인 비율도 높아야 한다 (단조성만 확인, 보정까지는 요구하지 않는다)
    low = growth[probs["p_growth_up"] < 0.3].mean()
    high = growth[probs["p_growth_up"] > 0.7].mean()
    assert high > low + 0.3
