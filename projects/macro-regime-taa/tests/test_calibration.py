"""보정 점검: 신뢰도 표, Brier 점수, 사후 판정, 시차 상관표."""

import numpy as np
import pandas as pd
import pytest

from macro_regime_taa.calibration import (
    brier_score,
    evaluate,
    hindsight_outcome,
    lead_lag_table,
    reliability_table,
)
from macro_regime_taa.config import IndicatorSpec
from macro_regime_taa.validation import walk_forward


def _spec(id_, dimension="growth", timing="coincident", weight=1.0):
    return IndicatorSpec(id=id_, name=id_, provider="fred", series=id_, region="US", dimension=dimension,
                         transform="level", timing=timing, weight=weight)


def test_reliability_table_on_known_data():
    p = pd.Series([0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9, 0.5, np.nan])
    o = pd.Series([0, 0, 0, 1, 1, 1, 1, 0, 1, 1])
    table = reliability_table(p, o, 5)
    assert list(table["n"]) == [4, 0, 1, 0, 4]  # NaN 은 빠진다
    assert table.loc[0, "mean_pred"] == pytest.approx(0.1) and table.loc[0, "freq"] == pytest.approx(0.25)
    assert table.loc[4, "freq"] == pytest.approx(0.75)
    assert np.isnan(table.loc[1, "freq"])
    assert list(table["lo"]) == pytest.approx([0, 0.2, 0.4, 0.6, 0.8])
    assert reliability_table(pd.Series([1.0, 0.0]), pd.Series([1, 0]), 5)["n"].tolist() == [1, 0, 0, 0, 1]  # 끝점


def test_brier_score_reference_cases():
    o = pd.Series([1, 0, 1, 1, 0, 0, 1, 0])
    assert brier_score(o.astype(float), o) == 0.0  # 완벽한 예측
    assert brier_score(1.0 - o, o) == 1.0  # 완전히 틀린 예측
    assert brier_score(pd.Series(0.5, index=o.index), o) == pytest.approx(0.25)
    base = evaluate("base", pd.Series(o.mean(), index=o.index), o, 5)
    assert base.skill == pytest.approx(0.0)  # 늘 평균 빈도만 말하면 기술 점수 0
    assert base.brier == pytest.approx(base.brier_ref) and base.base_rate == 0.5
    assert evaluate("perfect", o.astype(float), o, 5).skill == pytest.approx(1.0)
    assert evaluate("few", o.astype(float), o, 5, min_obs=100) is None


def test_murphy_decomposition_identity():
    """구간 안에서 예측값이 하나뿐이면 Brier = 신뢰도 - 분해능 + 불확실성 이 정확히 성립한다."""
    rng = np.random.default_rng(0)
    p = pd.Series(rng.choice([0.1, 0.3, 0.5, 0.7, 0.9], 2000))
    o = pd.Series(rng.random(2000) < (0.2 + 0.6 * p))  # 일부러 보정이 어긋난 예측
    r = evaluate("x", p, o, 5)
    assert r.brier == pytest.approx(r.reliability - r.resolution + r.brier_ref, abs=1e-12)
    assert r.reliability > 0.005  # 어긋난 만큼 신뢰도 항이 크다
    calibrated = pd.Series(rng.random(20000) < p.sample(20000, replace=True, random_state=1).reset_index(drop=True))
    p2 = p.sample(20000, replace=True, random_state=1).reset_index(drop=True)
    assert evaluate("y", p2, calibrated, 5).reliability < 0.001


def test_overconfident_forecast_scores_worse():
    rng = np.random.default_rng(1)
    truth_p = pd.Series(rng.uniform(0.2, 0.8, 5000))
    o = pd.Series(rng.random(5000) < truth_p)
    sharp = (truth_p > 0.5).astype(float) * 0.98 + 0.01  # 같은 방향인데 0/1 로 쏠린 예측
    assert brier_score(sharp, o) > brier_score(truth_p, o)
    assert evaluate("sharp", sharp, o, 5).reliability > evaluate("honest", truth_p, o, 5).reliability


def test_hindsight_outcome_is_centred_and_skips_leading_indicators():
    idx = pd.date_range("2020-01-31", periods=12, freq="ME")
    z = pd.DataFrame({"coin": [-1.0] * 6 + [1.0] * 6, "lead": [5.0] * 12}, index=idx)
    specs = [_spec("coin"), _spec("lead", timing="leading")]
    o = hindsight_outcome(z, specs, "growth", halfwindow=1)
    assert pd.isna(o.iloc[0]) and pd.isna(o.iloc[-1])  # 앞뒤 값이 없는 달은 판정하지 않는다
    # 5번째 달(색인 5): (-1, -1, +1) 평균 < 0 -> False, 6번째: (-1, +1, +1) > 0 -> True. 선행지표는 쓰지 않는다
    assert o.iloc[5] is False or o.iloc[5] == False  # noqa: E712
    assert bool(o.iloc[6]) is True
    assert list(o.iloc[1:5]) == [False] * 4
    # 미래 값을 쓰는 계산이다: 뒤쪽 값을 바꾸면 앞 달의 판정이 달라진다
    z2 = z.copy()
    z2.loc[idx[6], "coin"] = -5.0
    assert bool(hindsight_outcome(z2, specs, "growth", 1).iloc[5]) is False
    assert bool(hindsight_outcome(z2, specs, "growth", 1).iloc[6]) is False


def test_lead_lag_table_finds_the_lead():
    n = 240
    idx = pd.date_range("2000-01-31", periods=n, freq="ME")
    t = np.arange(n)
    target = pd.DataFrame({"growth": np.sin(2 * np.pi * t / 48)}, index=idx)
    z = pd.DataFrame({
        "now": np.sin(2 * np.pi * t / 48),
        "early": np.sin(2 * np.pi * (t + 6) / 48),  # 6개월 앞선다
    }, index=idx)
    table = lead_lag_table(z, target, [_spec("now"), _spec("early", timing="leading")])
    assert table.loc["now", "best"] == 0 and table.loc["early", "best"] == 6
    assert table.loc["early", "h6"] == pytest.approx(1.0, abs=1e-6)
    assert table.loc["early", "h0"] < table.loc["early", "h6"]
    short = lead_lag_table(z.iloc[:20], target.iloc[:20], [_spec("now")])
    assert pd.isna(short.loc["now", "best"])


def test_walk_forward_reports_calibration_and_lead_lag(signals, data, cfg):
    v = walk_forward(signals, data, cfg)
    assert v.calibration_outcome == "truth"  # 합성 데이터는 숨은 국면이 정답
    names = [c.name for c in v.calibration]
    assert names == ["규칙 기반 P(성장 상승)", "규칙 기반 P(물가 상승)", "HMM P(성장 상승)", "HMM P(물가 상승)"]
    for c in v.calibration:
        assert 0 <= c.brier <= 1 and c.n >= cfg.calibration.min_obs
        assert c.table["n"].sum() == c.n and len(c.table) == cfg.calibration.bins
        assert c.brier == pytest.approx(brier_score_from_table(c), abs=0.02)
    assert set(v.lead_lag.index) == {s.id for s in cfg.indicators}
    # 합성 세계에서 금리차는 앞서고(상관 최대가 0개월보다 뒤), 실업률은 앞서지 않는다
    assert v.lead_lag.loc["us_slope", "best"] > 0
    assert v.lead_lag.loc["us_unrate", "best"] == 0
    assert 0 < v.cash_calm < 0.25 and v.cash_stress >= v.cash_calm and v.cash_max < 0.5
    a = v.model_agreement
    assert 0.5 < a["both"] <= 1 and 0.5 < a["hmm_hit_growth"] <= 1


def brier_score_from_table(c) -> float:
    """구간 평균으로 다시 계산한 근사 Brier (표와 점수가 서로 맞는지 보는 용도)."""
    t = c.table[c.table["n"] > 0]
    within = (t["n"] * t["freq"] * (1 - t["freq"])).sum() / c.n
    return float(c.reliability + within)


def test_real_data_uses_hindsight_proxy(signals, data, cfg):
    """정답이 없는 경우(실제 데이터)에는 사후 판정으로 보정을 본다."""
    from dataclasses import replace

    v = walk_forward(signals, replace(data, true_regime=None), cfg)
    assert v.calibration_outcome == "hindsight"
    assert len(v.calibration) == 4 and v.hit_rate is None
    assert all(c.n > 100 for c in v.calibration)
    assert v.calibration[0].skill > 0  # 실시간 추정이 사후 판독과 같은 방향을 가리킨다
