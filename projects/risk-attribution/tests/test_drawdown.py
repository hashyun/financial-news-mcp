import numpy as np
import pandas as pd
import pytest

from risk_attribution import drawdown as dd
from risk_attribution.stress import _max_drawdown

R = np.array([0.10, -0.05, -0.05, 0.02, 0.10, -0.20])


def test_cdar_hand_computed_uncompounded():
    # cumulative: 0.10 0.05 0.00 0.02 0.12 -0.08 ; running peak (starting at 0): 0.10 0.10 0.10 0.10 0.12 0.12
    want = np.array([0.0, 0.05, 0.10, 0.08, 0.0, 0.20])
    np.testing.assert_allclose(dd.drawdown_series(R, compounded=False), want, atol=1e-15)
    assert dd.cdar(R, 0.5) == pytest.approx((0.20 + 0.10 + 0.08) / 3)          # worst half: three days
    assert dd.cdar(R, 2 / 3) == pytest.approx(0.15)                            # worst two days
    assert dd.cdar(R, 0.6) == pytest.approx((0.20 + 0.10 + 0.4 * 0.08) / 2.4)  # 2.4 days: third one gets weight 0.4
    assert dd.cdar(R, 0.999) == pytest.approx(0.20)                            # -> maximum drawdown
    assert dd.cdar(R, 0.0) == pytest.approx(want.mean())                       # -> average drawdown


def test_drawdown_compounded_hand_computed_and_starts_from_initial_wealth():
    w = np.cumprod(1 + R)                      # 1.1 1.045 0.99275 1.012605 1.1138655 0.8910924
    want = np.array([0.0, 1 - w[1] / 1.1, 1 - w[2] / 1.1, 1 - w[3] / 1.1, 0.0, 1 - w[5] / w[4]])
    np.testing.assert_allclose(dd.drawdown_series(R), want, atol=1e-15)
    assert dd.cdar(R, 0.5, compounded=True) == pytest.approx(np.sort(want)[-3:].mean())
    # a loss on the very first day is a drawdown from the starting wealth, not zero
    np.testing.assert_allclose(dd.drawdown_series([-0.1, 0.05]), [0.1, 1 - 0.9 * 1.05])
    np.testing.assert_allclose(dd.drawdown_series([-0.1, 0.05], compounded=False), [0.1, 0.05])


def test_max_drawdown_info_dates():
    s = pd.Series(R, index=pd.bdate_range("2024-01-01", periods=6))
    info = dd.max_drawdown_info(s)
    assert info["max_drawdown"] == pytest.approx(0.2) == pytest.approx(_max_drawdown(R))
    assert info["peak_date"] == s.index[4] and info["trough_date"] == s.index[5] and info["days_to_trough"] == 1
    assert info["current_drawdown"] == pytest.approx(0.2)
    up = pd.Series([0.01] * 5, index=pd.bdate_range("2024-01-01", periods=5))
    assert dd.max_drawdown_info(up)["max_drawdown"] == 0.0


def test_cdar_contributions_add_up(market):
    A, w = market["returns"], market["weights"]
    tab = dd.cdar_contributions(A, w, 0.95)
    port = A @ w
    assert tab["component"].sum() == pytest.approx(dd.cdar(port, 0.95), rel=1e-10)
    assert tab["pct"].sum() == pytest.approx(1.0)
    # a single-asset portfolio: everything belongs to that asset
    one = dd.cdar_contributions(A[["AAA"]], pd.Series({"AAA": 1.0}), 0.9)
    assert one["component"].iloc[0] == pytest.approx(dd.cdar(A["AAA"], 0.9))
    # hand case, two assets: the one that fell during the drawdown carries it
    R2 = pd.DataFrame({"X": [0.10, -0.20, 0.0], "Y": [0.0, 0.0, 0.0]})
    t2 = dd.cdar_contributions(R2, pd.Series({"X": 0.5, "Y": 0.5}), 0.5)      # dd = 0, .10, .10 -> worst 1.5 days
    assert t2.loc["X", "component"] == pytest.approx(0.10) and t2.loc["Y", "component"] == 0.0


def test_stationary_bootstrap_indices_structure():
    rng = np.random.default_rng(1)
    idx = dd.stationary_bootstrap_indices(500, 252, 400, 20.0, rng)
    assert idx.shape == (400, 252) and idx.min() >= 0 and idx.max() < 500
    step = (idx[:, 1:] - idx[:, :-1]) % 500
    cont = np.mean(step == 1)
    assert cont == pytest.approx(1 - 1 / 20, abs=0.01)         # restarts with probability 1/block
    one = dd.stationary_bootstrap_indices(500, 50, 200, 1.0, rng)   # block 1 = i.i.d. resampling
    assert np.mean((one[:, 1:] - one[:, :-1]) % 500 == 1) < 0.02


def test_bootstrap_max_drawdown_matches_direct_simulation_for_iid_returns():
    rng = np.random.default_rng(2)
    r = rng.normal(0.0003, 0.012, 4000)
    a = dd.bootstrap_max_drawdown(r, horizon=252, n_sim=2000, block=20, seed=5)
    b = dd.bootstrap_max_drawdown(r, horizon=252, n_sim=2000, block=20, seed=5)
    assert a == b                                              # seeded
    paths = rng.normal(0.0003, 0.012, (4000, 252))
    wealth = np.cumprod(1 + paths, axis=1)
    mdd = np.max(1 - wealth / np.maximum(np.maximum.accumulate(wealth, axis=1), 1.0), axis=1)
    assert a["median"] == pytest.approx(np.median(mdd), rel=0.12)
    assert a["q95"] == pytest.approx(np.quantile(mdd, 0.95), rel=0.15)
    assert a["median"] < a["q75"] < a["q95"] < a["q99"]
    assert a["prob_over_10"] >= a["prob_over_20"] >= a["prob_over_30"]
    flat = dd.bootstrap_max_drawdown(np.full(300, 0.001), horizon=60, n_sim=50)
    assert flat["q99"] == 0.0 and flat["prob_over_10"] == 0.0


def test_bootstrap_blocks_keep_volatility_clustering():
    # alternate calm and wild 50-day regimes: long blocks keep bad days together -> deeper drawdown tail than i.i.d. draws
    rng = np.random.default_rng(3)
    vol = np.where((np.arange(4000) // 50) % 4 == 0, 0.03, 0.006)
    r = rng.normal(0, 1, 4000) * vol
    blocky = dd.bootstrap_max_drawdown(r, 126, 3000, block=40, seed=1)
    iid = dd.bootstrap_max_drawdown(r, 126, 3000, block=1, seed=1)
    assert blocky["q95"] > iid["q95"]
