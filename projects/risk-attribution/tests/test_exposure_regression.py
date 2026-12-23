import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from risk_attribution import exposure as ex
from risk_attribution.regression import factor_regression, holdings_regression_table, newey_west_lags


def test_beta_and_tracking_error_on_constructed_series(rng):
    b = pd.Series(rng.normal(0, 0.01, 4000))
    e = pd.Series(rng.normal(0, 0.005, 4000))
    p = 1.3 * b + e
    assert ex.beta(p, b) == pytest.approx(1.3, abs=0.03)
    assert ex.tracking_error(b, b) == 0.0
    # TE^2 = (beta-1)^2 var_b + var_e
    expected = np.sqrt((0.3 * 0.01) ** 2 + 0.005 ** 2) * np.sqrt(252)
    assert ex.tracking_error(p, b) == pytest.approx(expected, rel=0.05)


def test_concentration():
    assert ex.hhi(np.full(10, 0.1)) == pytest.approx(0.1)
    assert ex.effective_n(np.full(10, 0.1)) == pytest.approx(10)
    assert ex.effective_n([1.0]) == 1.0
    assert ex.effective_n([0.5, 0.25, 0.25]) == pytest.approx(1 / 0.375)
    assert ex.effective_n([5, 2.5, 2.5]) == pytest.approx(1 / 0.375)     # scale free


def test_holding_betas_sum_to_portfolio_beta(market):
    R, b, w = market["returns"], market["bench"], market["weights"]
    tab = ex.holding_betas(R, b, w)
    assert tab["beta_contribution"].sum() == pytest.approx(ex.beta(R @ w, b))
    s = ex.exposure_summary(R @ w, b, w)
    assert s["beta"] == pytest.approx(tab["beta_contribution"].sum())
    assert 0 < s["tracking_error"] < s["vol_portfolio"] + s["vol_benchmark"]
    assert s["residual_vol"] <= s["tracking_error"] + 1e-12      # beta minimises the std of p - c*b over c
    assert s["effective_n"] < len(w)


def test_sector_weights_vs_benchmark():
    w = pd.Series({"A": 0.5, "B": 0.3, "C": 0.1})
    tab = ex.sector_weights(w, {"A": "IT", "B": "IT", "C": None}, cash=0.1, benchmark={"IT": 0.4, "금융": 0.6})
    assert tab.loc["IT", "portfolio"] == pytest.approx(0.8) and tab.loc["IT", "active"] == pytest.approx(0.4)
    assert tab.loc["금융", "active"] == pytest.approx(-0.6)
    assert tab["portfolio"].sum() == pytest.approx(1.0) and tab["active"].sum() == pytest.approx(0.0)


def test_newey_west_matches_statsmodels(market):
    y = market["returns"] @ market["weights"]
    F = market["factors"]
    for lags in (0, 4, 9):
        res = factor_regression(y, F, lags=lags)
        ref = sm.OLS(y.to_numpy(), sm.add_constant(F.to_numpy())).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
        np.testing.assert_allclose(np.r_[res.alpha, res.betas], ref.params, rtol=1e-8, atol=1e-12)
        np.testing.assert_allclose(res.se, ref.bse, rtol=1e-7)
        np.testing.assert_allclose(res.pvalues, ref.pvalues, rtol=1e-6, atol=1e-12)
        assert res.r2 == pytest.approx(ref.rsquared)
    assert newey_west_lags(500) == 5 and factor_regression(y, F).lags == newey_west_lags(len(y))


def test_regression_recovers_betas_and_variance_adds_up(rng):
    n = 3000
    F = pd.DataFrame(rng.normal(0, 0.01, (n, 3)), columns=["MKT", "SMB", "HML"])
    y = 0.0002 + F @ np.array([1.2, -0.4, 0.3]) + rng.normal(0, 0.008, n)
    res = factor_regression(y, F)
    np.testing.assert_allclose(res.betas, [1.2, -0.4, 0.3], atol=0.05)
    assert res.systematic_var + res.idio_var == pytest.approx(res.total_var, rel=1e-10)
    assert res.factor_var_contrib.sum() == pytest.approx(res.systematic_var)
    assert res.systematic_share == pytest.approx(res.r2, rel=1e-10)
    true_share = (1.2 ** 2 + 0.4 ** 2 + 0.3 ** 2) * 1e-4 / ((1.2 ** 2 + 0.4 ** 2 + 0.3 ** 2) * 1e-4 + 0.008 ** 2)
    assert res.r2 == pytest.approx(true_share, abs=0.03)
    assert abs(res.tstats["MKT"]) > 20 and res.pvalues["MKT"] < 1e-6


def test_portfolio_betas_are_weighted_holding_betas(market):
    R, F, w = market["returns"], market["factors"], market["weights"]
    tab = holdings_regression_table(R, F)
    port = factor_regression(R @ w, F)
    for k in F.columns:
        assert (tab[f"b_{k}"] * w).sum() == pytest.approx(port.betas[k], abs=1e-10)
    assert ((tab["idio_share"] > 0) & (tab["idio_share"] < 1)).all()
