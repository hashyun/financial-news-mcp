import numpy as np
import pandas as pd
import pytest

from vol_target.risk_budget import (correlation_from_returns, covariance_from_vols, portfolio_vol,
                                    risk_budget_weights, risk_contributions)


def random_cov(n, seed):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n + 3))
    c = a @ a.T
    d = np.sqrt(np.diag(c))
    vol = rng.uniform(0.05, 0.5, n)
    return c / np.outer(d, d) * np.outer(vol, vol)


def test_risk_contributions_sum_to_vol():
    S = random_cov(5, 0)
    w = np.array([0.3, 0.2, 0.2, 0.2, 0.1])
    assert risk_contributions(w, S, normalize=False).sum() == pytest.approx(portfolio_vol(w, S))
    assert risk_contributions(w, S).sum() == pytest.approx(1.0)


@pytest.mark.parametrize("seed", range(5))
def test_erc_equalises_contributions(seed):
    S = random_cov(6, seed)
    w = risk_budget_weights(S)
    assert w.sum() == pytest.approx(1.0) and (w > 0).all()
    np.testing.assert_allclose(risk_contributions(w, S), 1 / 6, atol=1e-7)


@pytest.mark.parametrize("seed", range(5))
def test_custom_budgets_are_matched(seed):
    S = random_cov(5, 10 + seed)
    b = np.array([0.4, 0.25, 0.2, 0.1, 0.05])
    w = risk_budget_weights(S, b)
    assert (w > 0).all()
    np.testing.assert_allclose(risk_contributions(w, S), b, atol=1e-7)
    # 정규화되지 않은 예산을 줘도 같은 답
    np.testing.assert_allclose(risk_budget_weights(S, 20 * b), w, atol=1e-9)


def test_known_solutions():
    # 무상관: 비중이 1/변동성 에 비례 (ERC)
    vol = np.array([0.1, 0.2, 0.4])
    w = risk_budget_weights(np.diag(vol**2))
    np.testing.assert_allclose(w, (1 / vol) / (1 / vol).sum(), atol=1e-9)
    # 무상관 + 예산 b: w_i ∝ sqrt(b_i) / vol_i
    b = np.array([0.5, 0.3, 0.2])
    w = risk_budget_weights(np.diag(vol**2), b)
    ref = np.sqrt(b) / vol
    np.testing.assert_allclose(w, ref / ref.sum(), atol=1e-9)
    # 두 자산: 상관과 무관하게 1/변동성 비례
    S = np.array([[0.04, 0.012], [0.012, 0.01]])
    np.testing.assert_allclose(risk_budget_weights(S), [1 / 3, 2 / 3], atol=1e-9)


def test_negative_correlation_and_bad_input():
    S = np.array([[0.09, -0.02, 0.0], [-0.02, 0.01, 0.001], [0.0, 0.001, 0.0025]])
    w = risk_budget_weights(S, [0.6, 0.2, 0.2])
    np.testing.assert_allclose(risk_contributions(w, S), [0.6, 0.2, 0.2], atol=1e-7)
    with pytest.raises(ValueError):
        risk_budget_weights(S, [0.5, 0.5, 0.0])
    with pytest.raises(ValueError):
        risk_budget_weights(S, [0.5, 0.5])


def test_correlation_and_covariance():
    rng = np.random.default_rng(1)
    f = rng.standard_normal(1500)
    r = pd.DataFrame({"a": f + rng.standard_normal(1500), "b": f + rng.standard_normal(1500),
                      "c": rng.standard_normal(1500)}) * 0.01
    c = correlation_from_returns(r, horizon=5, lookback=1500, shrink=0.0)
    assert c.loc["a", "b"] == pytest.approx(0.5, abs=0.12) and abs(c.loc["a", "c"]) < 0.2
    c2 = correlation_from_returns(r, horizon=5, lookback=1500, shrink=0.5)
    assert c2.loc["a", "b"] == pytest.approx(0.5 * c.loc["a", "b"])
    np.testing.assert_allclose(np.diag(c2), 1.0)
    assert np.linalg.eigvalsh(c2.to_numpy()).min() > 0
    vols = pd.Series({"a": 0.2, "b": 0.3, "c": 0.1})
    S = covariance_from_vols(vols, c)
    np.testing.assert_allclose(np.sqrt(np.diag(S)), [0.2, 0.3, 0.1])
    with pytest.raises(ValueError):
        correlation_from_returns(r.iloc[:30], horizon=5)
