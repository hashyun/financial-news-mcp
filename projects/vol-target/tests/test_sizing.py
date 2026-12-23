import numpy as np
import pandas as pd
import pytest
from scipy import stats

from vol_target.risk_budget import portfolio_vol, risk_contributions
from vol_target.sizing import es_multiplier, loss_budget_to_vol, size_portfolio, var_multiplier


@pytest.fixture
def cov():
    vol = np.array([0.35, 0.30, 0.25, 0.10, 0.05])
    c = np.full((5, 5), 0.5)
    c[3:, :3] = c[:3, 3:] = -0.1
    c[3, 4] = c[4, 3] = 0.6
    np.fill_diagonal(c, 1.0)
    idx = ["S1", "S2", "S3", "B1", "B2"]
    return pd.DataFrame(np.outer(vol, vol) * c, index=idx, columns=idx)


def test_es_multiplier_against_numerical_integration():
    assert es_multiplier(0.975, "normal") == pytest.approx(2.3378, abs=1e-3)
    for a, df in ((0.975, 5.0), (0.99, 4.0), (0.95, 8.0)):
        scale = np.sqrt((df - 2) / df)
        qs = stats.t.ppf(np.linspace(a, 1, 200_001)[:-1] + (1 - a) / 400_000, df) * scale
        assert es_multiplier(a, "t", df) == pytest.approx(qs.mean(), rel=2e-3)
        assert es_multiplier(a, "t", df) > var_multiplier(a, "t", df)
    assert es_multiplier(0.975, "t", 200.0) == pytest.approx(es_multiplier(0.975, "normal"), rel=0.01)
    with pytest.raises(ValueError):
        es_multiplier(0.975, "t", 2.0)


def test_loss_budget_to_vol_roundtrip():
    v = loss_budget_to_vol(0.06, 21, 0.975, "t", 5.0)
    assert es_multiplier(0.975, "t", 5.0) * v * np.sqrt(21 / 252) == pytest.approx(0.06)
    assert loss_budget_to_vol(0.06, 21, 0.975, "normal") > v  # 두꺼운 꼬리일수록 한도가 빡빡
    assert loss_budget_to_vol(0.03, 21) == pytest.approx(v / 2)


def test_scale_option_hits_target(cov):
    cur = pd.Series({"S1": 0.35, "S2": 0.25, "S3": 0.10, "B1": 0.15, "B2": 0.10})
    res = size_portfolio(cur, cov, target_vol=0.08)
    t, s = res.table, res.summary
    assert s["scale_vol"] == pytest.approx(0.08)
    np.testing.assert_allclose(t["scale"] / t["current"], s["scale_factor"])  # 구성비 유지
    np.testing.assert_allclose(t["gap_scale"], t["scale"] - t["current"])
    assert (t["action_scale"] == "축소").all()
    assert s["current_vol"] == pytest.approx(portfolio_vol(cur.to_numpy(), cov.to_numpy()))


def test_budget_option_matches_budgets_and_target(cov):
    cur = pd.Series({"S1": 0.35, "S2": 0.25, "S3": 0.10, "B1": 0.15, "B2": 0.10})
    b = pd.Series({"S1": 0.3, "S2": 0.3, "S3": 0.2, "B1": 0.1, "B2": 0.1})
    res = size_portfolio(cur, cov, target_vol=0.05, budgets=b)
    t, s = res.table, res.summary
    np.testing.assert_allclose(t["rc_budget"], b.to_numpy(), atol=1e-6)
    assert s["budget_vol"] == pytest.approx(0.05)
    assert s["budget_gross"] <= 1.0 + 1e-12


def test_caps(cov):
    cur = pd.Series({"S1": 0.2, "S2": 0.1, "S3": 0.1, "B1": 0.1, "B2": 0.1})
    # 목표가 높아도 위험자산 합은 max_leverage 를 넘지 않는다
    res = size_portfolio(cur, cov, target_vol=0.50, max_leverage=1.0)
    assert res.summary["scale_gross"] == pytest.approx(1.0)
    assert res.summary["budget_gross"] == pytest.approx(1.0)
    assert res.summary["scale_vol"] < 0.50
    res = size_portfolio(cur, cov, target_vol=0.50, max_leverage=1.0, max_weight=0.25)
    assert res.table["scale"].max() <= 0.25 + 1e-12 and res.table["budget"].max() <= 0.25 + 1e-12


def test_actions_and_missing_holdings(cov):
    cur = pd.Series({"S1": 0.30, "B1": 0.30})  # 나머지 종목은 0
    res = size_portfolio(cur, cov, target_vol=0.06, rebalance_threshold=0.02)
    t = res.table
    assert t.loc["S2", "current"] == 0.0
    assert t.loc["S2", "action_budget"] in ("확대", "유지")
    assert set(t["action_budget"]) <= {"유지", "확대", "축소"}
    assert np.isclose(risk_contributions(t["current"].to_numpy(), cov.to_numpy()).sum(), 1.0)
    empty = size_portfolio(pd.Series(dtype=float), cov, target_vol=0.06)
    assert empty.summary["scale_factor"] == 0.0
