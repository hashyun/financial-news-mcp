import numpy as np
import pandas as pd
import pytest

from risk_attribution import stress as st


@pytest.fixture
def toy():
    idx = pd.bdate_range("2024-01-01", periods=10)
    R = pd.DataFrame({"A": [0.01, -0.02, -0.03, 0.0, 0.01, 0.02, -0.01, 0.0, 0.01, 0.0],
                      "B": [np.nan] * 4 + [0.0, 0.01, 0.0, 0.0, 0.0, 0.0]}, index=idx)
    bench = pd.Series([0.0, -0.01, -0.02, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0], index=idx)
    return R, bench, pd.Series({"A": 0.6, "B": 0.4}), pd.Series({"A": 1.0, "B": 2.0})


def test_replay_window_with_beta_proxy_for_missing_history(toy):
    R, bench, w, betas = toy
    res = st.replay_window(R, bench, w, betas, "2024-01-02", "2024-01-03", "x")
    # B has no data: proxied by 2 * benchmark -> day1 0.6*-0.02 + 0.4*-0.02, day2 0.6*-0.03 + 0.4*-0.04
    want = (1 - 0.020) * (1 - 0.034) - 1
    assert res["portfolio_return"] == pytest.approx(want)
    assert res["benchmark_return"] == pytest.approx(0.99 * 0.98 - 1)
    assert res["coverage"] == pytest.approx(0.6) and res["days"] == 2
    assert res["max_drawdown"] == pytest.approx(-want)
    full = st.replay_window(R, bench, w, betas, "2024-01-05", "2024-01-12")
    assert full["coverage"] == pytest.approx(1.0)


def test_windows_outside_sample_and_worst_window(toy):
    R, bench, w, betas = toy
    out = st.run_windows([{"name": "old", "start": "2008-09-01", "end": "2008-11-28"},
                          {"name": "worst", "kind": "worst_benchmark_window", "days": 2}], R, bench, w, betas)
    assert out[0]["status"] != "ok"
    assert out[1]["status"] == "ok"
    assert (out[1]["start"], out[1]["end"]) == (pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03"))
    assert out[1]["worst_holding"] == "B"


def test_factor_shock_linear_and_propagated():
    betas = pd.Series({"MKT": 1.2, "HML": 0.5})
    cov = pd.DataFrame([[4e-4, 1e-4], [1e-4, 1e-4]], index=betas.index, columns=betas.index)
    plain = st.factor_shock(betas, {"MKT": -0.10})
    assert plain["portfolio_return"] == pytest.approx(-0.12)
    prop = st.factor_shock(betas, {"MKT": -0.10}, cov, propagate=True)
    assert prop["factor_moves"]["HML"] == pytest.approx(-0.10 * 1e-4 / 4e-4)      # E[HML | MKT]
    assert prop["portfolio_return"] == pytest.approx(-0.12 + 0.5 * -0.025)
    both = st.run_factor_shocks([{"name": "s", "shocks": {"MKT": -0.1, "HML": -0.05, "XYZ": 1.0}}], betas, cov)[0]
    assert both["portfolio_return"] == pytest.approx(-0.145) and both["unknown_factors"] == ["XYZ"]
