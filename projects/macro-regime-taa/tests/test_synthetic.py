import numpy as np
import pandas as pd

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
    assert (macro > 0).all().all()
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
