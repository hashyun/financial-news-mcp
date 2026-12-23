"""발표 시차: 기준월 t의 값은 t + lag 월말 전에는 어떤 신호에도 들어가면 안 된다."""

import numpy as np
import pandas as pd

from macro_regime_taa.data.macro import apply_publication_lag, knowable_at
from macro_regime_taa.regime import classify


def _frame():
    idx = pd.date_range("2025-01-31", periods=6, freq="ME")
    return pd.DataFrame({"a": [1.0, 2, 3, 4, 5, 6], "b": [10.0, 20, 30, 40, 50, 60]}, index=idx)


def test_value_first_appears_lag_months_after_reference_month():
    out = apply_publication_lag(_frame(), {"a": 1, "b": 2})
    assert out.index[-1] == pd.Timestamp("2025-08-31")  # 마지막 기준월(6월) + 가장 긴 시차
    assert np.isnan(out.loc["2025-01-31", "a"])
    assert out.loc["2025-02-28", "a"] == 1.0  # 1월 값은 2월 말부터
    assert out.loc["2025-03-31", "b"] == 10.0  # 1월 값은 3월 말부터
    assert np.isnan(out.loc["2025-02-28", "b"])
    assert out.loc["2025-07-31", "a"] == 6.0 and np.isnan(out.loc["2025-08-31", "a"])


def test_stale_values_are_carried_forward_only_up_to_the_limit():
    idx = pd.date_range("2025-01-31", "2025-12-31", freq="ME")
    out = apply_publication_lag(_frame(), {"a": 1, "b": 2}, idx, max_stale_months=2)
    assert out.loc["2025-08-31", "a"] == 6.0 and out.loc["2025-09-30", "a"] == 6.0
    assert np.isnan(out.loc["2025-10-31", "a"])


def test_knowable_at_masks_unpublished_reference_months():
    known = knowable_at(_frame(), {"a": 1, "b": 2}, "2025-05-31")
    assert known.index[-1] == pd.Timestamp("2025-05-31")
    assert known["a"].last_valid_index() == pd.Timestamp("2025-04-30")
    assert known["b"].last_valid_index() == pd.Timestamp("2025-03-31")


def test_regime_reacts_to_a_data_change_exactly_at_the_release_month(cfg, raw):
    """기준월 T의 값을 바꾸면 국면 확률은 T + lag 부터만 달라진다."""
    _, macro = raw
    base = classify(macro, cfg.indicators, cfg.regime)
    ref = pd.Timestamp("2020-06-30")
    for spec in cfg.indicators:
        bumped = macro.copy()
        bumped.loc[ref, spec.id] *= 1.05
        changed = classify(bumped, cfg.indicators, cfg.regime)
        col = "p_growth_up" if spec.dimension == "growth" else "p_inflation_up"
        diff = (changed.probs[col] - base.probs[col]).abs()
        first = diff[diff > 1e-12].index[0]
        assert first == ref + pd.offsets.MonthEnd(spec.lag_months), spec.id
        # 다른 차원은 건드리지 않는다
        other = "p_inflation_up" if spec.dimension == "growth" else "p_growth_up"
        assert (changed.probs[other] - base.probs[other]).abs().max() == 0.0


def test_report_shows_the_reference_month_actually_used(cfg, signals, data):
    ref = signals.regime.ref_month.loc[data.as_of]
    for spec in cfg.indicators:
        assert ref[spec.id] == data.as_of - pd.offsets.MonthEnd(spec.lag_months)
