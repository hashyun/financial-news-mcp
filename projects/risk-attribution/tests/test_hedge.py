import numpy as np
import pandas as pd
import pytest

from risk_attribution import TRADING_DAYS
from risk_attribution import hedge as hg


def _pair(n=1500, slope=-0.8, noise=0.006, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    h = pd.Series(rng.normal(0, 0.011, n), index=idx)
    p = pd.Series(0.0002 + slope * h.to_numpy() + rng.normal(0, noise, n), index=idx)
    return p, h


def test_hedge_ratio_recovers_planted_beta():
    p, h = _pair()
    res = hg.min_variance_hedge(p, h)
    assert res["position"] == pytest.approx(0.8, abs=3 * res["se"])        # buy 0.8 of the inverse-like instrument
    assert res["position"] == pytest.approx(0.8, abs=0.03)
    assert res["ci95"][0] < 0.8 < res["ci95"][1]
    assert 0.005 < res["se"] < 0.03                                        # ~ noise / (sd_h sqrt(n)) = 0.014
    # effectiveness is R^2 = corr^2, and the hedged series is the regression residual
    assert res["effectiveness"] == pytest.approx(res["correlation"] ** 2, rel=1e-9)
    hedged = p + res["position"] * h
    assert res["residual_vol"] == pytest.approx(hedged.std(ddof=1) * np.sqrt(TRADING_DAYS))
    assert abs(np.corrcoef(hedged, h)[0, 1]) < 1e-10
    assert res["residual_vol"] == pytest.approx(0.006 * np.sqrt(TRADING_DAYS), rel=0.06)
    # a positively related instrument (an index proxy) has to be sold
    assert hg.min_variance_hedge(p, -h)["position"] == pytest.approx(-res["position"])


def test_hedge_standard_error_gives_honest_coverage():
    hits = 0
    for seed in range(200):
        p, h = _pair(n=400, seed=seed + 10)
        lo, hi = hg.min_variance_hedge(p, h)["ci95"]
        hits += lo < 0.8 < hi
    assert 0.88 <= hits / 200 <= 0.99


def test_partial_hedge_follows_closed_form():
    p, h = _pair()
    res = hg.min_variance_hedge(p, h)
    tab = hg.partial_hedge_table(p, h, res["position"])
    for _, row in tab.iterrows():
        x = row["fraction"]
        assert row["variance_reduction"] == pytest.approx(res["effectiveness"] * (2 * x - x * x), rel=1e-9)
    assert tab["vol"].is_monotonic_decreasing and tab["vol"].iloc[-1] == pytest.approx(res["residual_vol"])
    half = tab.set_index("fraction").loc[0.5, "variance_reduction"]
    assert half == pytest.approx(0.75 * res["effectiveness"])


def test_out_of_sample_effectiveness_and_structural_break():
    p, h = _pair(n=1500)
    oos = hg.oos_hedge_effectiveness(p, h, est_window=250, rebalance=20)
    ins = hg.min_variance_hedge(p, h)["effectiveness"]
    assert oos["n_oos"] == 1250 and oos["effectiveness"] == pytest.approx(ins, abs=0.03)
    assert oos["effectiveness"] < ins + 0.01                               # estimation error costs a little
    assert oos["position_min"] < 0.8 < oos["position_max"]
    assert hg.oos_hedge_effectiveness(p.iloc[:280], h.iloc[:280], 250, 20) is None
    # the relation flips sign half way: a ratio estimated on the past hedges the wrong way for a while
    rng = np.random.default_rng(4)
    h2 = pd.Series(rng.normal(0, 0.011, 1000), index=pd.bdate_range("2020-01-01", periods=1000))
    slope = np.where(np.arange(1000) < 500, -0.8, 0.8)
    p2 = pd.Series(slope * h2.to_numpy() + rng.normal(0, 0.004, 1000), index=h2.index)
    stable = hg.oos_hedge_effectiveness(p2.iloc[:500], h2.iloc[:500], 250, 20)["effectiveness"]
    broken = hg.oos_hedge_effectiveness(p2, h2, 250, 20)["effectiveness"]
    assert broken < stable - 0.2
    # no look-ahead: tampering with the last 100 days leaves the earlier hedge ratios unchanged
    p3 = p.copy()
    p3.iloc[-100:] = 0.05
    a, b = hg.oos_hedge_effectiveness(p, h, 250, 20), hg.oos_hedge_effectiveness(p3, h, 250, 20)
    assert a["positions"][:-5] == b["positions"][:-5] and a["positions"][-1] != b["positions"][-1]


@pytest.mark.parametrize("lev", [-1.0, -2.0, 2.0])
def test_daily_reset_drift_matches_volatility_decay_theory(lev):
    rng = np.random.default_rng(7)
    sigma = 0.20
    r = rng.normal(0.0, sigma / np.sqrt(TRADING_DAYS), 5000)
    # path identity behind the formula: log(product) - L log(index) = -(L^2 - L)/2 * realised variance (to 2nd order)
    path = r[:250]
    lhs = np.sum(np.log1p(lev * path)) - lev * np.sum(np.log1p(path))
    assert lhs == pytest.approx(-(lev ** 2 - lev) / 2 * np.sum(path ** 2), rel=0.05)
    tab = hg.daily_reset_drift(r, lev, horizons=(60, 250), n_sim=6000, block=1, seed=1).set_index("horizon")
    vol = r.std(ddof=1) * np.sqrt(TRADING_DAYS)
    for H in (60, 250):
        theory = hg.daily_reset_theory(lev, vol, H)
        assert tab.loc[H, "theory_decay"] == pytest.approx(theory)
        assert theory == pytest.approx(np.exp(-(lev ** 2 - lev) * vol ** 2 * H / TRADING_DAYS / 2) - 1)
        # when the index ends where it started the product is behind by about the decay
        assert tab.loc[H, "flat_mean"] == pytest.approx(theory, rel=0.25, abs=0.002)
        assert tab.loc[H, "q05"] < tab.loc[H, "median"] < tab.loc[H, "q95"]
    assert abs(tab.loc[250, "flat_mean"]) > abs(tab.loc[60, "flat_mean"])  # grows with the holding period


def test_daily_reset_drift_edge_cases():
    r = np.random.default_rng(8).normal(0, 0.01, 1000)
    plain = hg.daily_reset_drift(r, 1.0, horizons=(120,), n_sim=500)       # 1x product = the index: no drift
    assert plain["q05"].iloc[0] == pytest.approx(0.0, abs=1e-12) and plain["q95"].iloc[0] == pytest.approx(0.0, abs=1e-12)
    assert hg.daily_reset_theory(1.0, 0.3, 250) == 0.0
    fee = hg.daily_reset_drift(r, -1.0, horizons=(250,), n_sim=500, annual_fee=0.01, seed=3)
    free = hg.daily_reset_drift(r, -1.0, horizons=(250,), n_sim=500, annual_fee=0.0, seed=3)
    assert fee["mean"].iloc[0] < free["mean"].iloc[0]                      # the fee only ever hurts
    assert hg.daily_reset_theory(-1.0, 0.2, 252) == pytest.approx(np.exp(-0.04) - 1)
