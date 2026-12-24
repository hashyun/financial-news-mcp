import numpy as np
import pandas as pd
import pytest

from macro_regime_taa.data.prices import load_prices, to_month_end
from macro_regime_taa.data.synthetic import simulate_world, synthetic_macro, synthetic_prices

END, SEED = "2026-11-30", 7


def test_same_seed_gives_same_data_and_other_seed_differs(cfg):
    a = load_prices(["SPY", "TLT"], "2004-01-01", END, "synthetic", seed=SEED)
    b = load_prices(["SPY", "TLT"], "2004-01-01", END, "synthetic", seed=SEED)
    c = load_prices(["SPY", "TLT"], "2004-01-01", END, "synthetic", seed=SEED + 1)
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a["SPY"], c["SPY"])


def test_series_does_not_depend_on_requested_tickers_or_start():
    alone = load_prices(["SPY"], "2010-01-01", END, "synthetic", seed=SEED)["SPY"]
    together = load_prices(["TLT", "GLD", "SPY"], "2004-01-01", END, "synthetic", seed=SEED)["SPY"]
    pd.testing.assert_series_equal(alone, together.loc["2010-01-01":])


def test_macro_levels_are_complete_and_positive(cfg):
    world = simulate_world(END, SEED)
    macro = synthetic_macro(cfg.indicators, world, SEED)
    assert list(macro.columns) == [s.id for s in cfg.indicators]
    assert macro.notna().all().all()
    spreads = [s.id for s in cfg.indicators if s.signal == "level"]  # 금리차는 음수가 될 수 있다
    assert (macro.drop(columns=spreads) > 0).all().all()
    assert macro.index.equals(world.months)


def test_asset_returns_differ_by_regime():
    """생성기의 핵심 성질: 국면에 따라 자산 수익률이 다르다."""
    world = simulate_world(END, SEED)
    daily = synthetic_prices(["SPY", "TLT", "DBC", "KRW=X"], world, SEED)
    monthly = to_month_end(daily).pct_change().dropna()
    truth = world.labels().reindex(monthly.index)
    growth_up = truth.isin(["goldilocks", "reflation"])
    assert monthly.loc[growth_up, "SPY"].mean() > monthly.loc[~growth_up, "SPY"].mean() + 0.01
    assert monthly.loc[truth == "deflation", "TLT"].mean() > monthly.loc[truth == "reflation", "TLT"].mean()
    assert monthly.loc[truth == "reflation", "DBC"].mean() > monthly.loc[truth == "deflation", "DBC"].mean()
    # 성장 하강기에 원화 약세 (달러/원 상승)
    assert monthly.loc[~growth_up, "KRW=X"].mean() > monthly.loc[growth_up, "KRW=X"].mean()
    # 성장 하강기에 주식 변동성이 더 크다
    assert monthly.loc[~growth_up, "SPY"].std() > monthly.loc[growth_up, "SPY"].std()


def test_index_tracker_follows_benchmark():
    world = simulate_world(END, SEED)
    daily = synthetic_prices(["^KS11", "069500.KS"], world, SEED)
    r = daily.pct_change().dropna()
    assert np.allclose(r["^KS11"], r["069500.KS"])


def test_all_four_regimes_occur():
    labels = simulate_world(END, SEED).labels()
    assert set(labels.unique()) == {"goldilocks", "reflation", "stagflation", "deflation"}


# --------------------------------------------------------------------------- 세계 v2 의 정형화된 사실


def test_world_does_not_depend_on_the_end_date(cfg):
    """종료일을 늘려도 앞부분은 그대로다 (난수 흐름을 용도별로 나눴다)."""
    short, long = simulate_world("2020-12-31", SEED), simulate_world(END, SEED)
    n = len(short.months)
    pd.testing.assert_series_equal(short.growth_state, long.growth_state.iloc[:n])
    pd.testing.assert_series_equal(short.inflation_factor, long.inflation_factor.iloc[:n])
    a = synthetic_macro(cfg.indicators, short, SEED)
    b = synthetic_macro(cfg.indicators, long, SEED)
    pd.testing.assert_frame_equal(a, b.iloc[:n])
    pa = synthetic_prices(["SPY", "TLT", "KRW=X"], short, SEED)
    pb = synthetic_prices(["SPY", "TLT", "KRW=X"], long, SEED)
    pd.testing.assert_frame_equal(pa, pb.loc[: pa.index[-1]])


def test_risk_premia_over_cash_are_positive_on_average():
    """모든 위험자산의 무조건부 프리미엄이 양수다 (주식 > 중기국채 > 0). v1 세계는 중기국채가 현금보다 낮았다."""
    excess = []
    for seed in range(1, 13):
        world = simulate_world(END, seed)
        monthly = to_month_end(synthetic_prices(["SPY", "IEF", "TLT", "TIP", "GLD", "DBC", "BIL"], world, seed)).pct_change().dropna()
        excess.append(monthly.drop(columns="BIL").sub(monthly["BIL"], axis=0).mean() * 12)
    mean = pd.DataFrame(excess).mean()
    assert (mean > 0).all()
    assert mean["SPY"] > mean["IEF"] > 0.005 and mean["TLT"] > mean["IEF"]
    assert 0.02 < mean["SPY"] < 0.09


def test_volatility_clusters_and_tails_are_fat():
    world = simulate_world(END, SEED)
    daily = synthetic_prices(["SPY"], world, SEED)["SPY"].pct_change().dropna()
    assert daily.kurt() > 1.0  # 정규분포면 0
    assert daily.abs().autocorr(1) > 0.05  # 변동성 군집
    assert np.mean(world.vol_mult**2) == pytest.approx(1.0, abs=0.35)
