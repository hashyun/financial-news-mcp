import numpy as np
import pandas as pd
import pytest

from risk_attribution import TRADING_DAYS
from risk_attribution.covariance import ledoit_wolf, lw_constant_correlation, lw_identity
from risk_attribution.decomposition import (es_contributions_historical, es_contributions_normal, tail_weights,
                                            vol_contributions)
from risk_attribution.var import historical_var_es


def test_lw_identity_matches_sklearn(rng):
    sk = pytest.importorskip("sklearn.covariance")
    for T, N in ((60, 20), (250, 8), (30, 40)):
        X = rng.standard_t(5, (T, N)) @ rng.normal(size=(N, N)) * 0.01
        cov, s = lw_identity(X)
        ref = sk.LedoitWolf().fit(X)
        assert s == pytest.approx(ref.shrinkage_, rel=1e-8)
        np.testing.assert_allclose(cov, ref.covariance_, rtol=1e-8, atol=1e-14)


def _const_corr_cov(N, rho, rng):
    sd = rng.uniform(0.01, 0.03, N)
    C = np.full((N, N), rho)
    np.fill_diagonal(C, 1.0)
    return C * np.outer(sd, sd)


def test_constant_correlation_shrinkage_beats_sample_cov(rng):
    N, T = 20, 60
    true = _const_corr_cov(N, 0.4, rng)
    L = np.linalg.cholesky(true)
    loss_s = loss_lw = 0.0
    shr = []
    for _ in range(40):
        X = rng.standard_normal((T, N)) @ L.T
        S = np.cov(X, rowvar=False, ddof=0)
        cov, s = lw_constant_correlation(X)
        shr.append(s)
        loss_s += np.sum((S - true) ** 2)
        loss_lw += np.sum((cov - true) ** 2)
        assert 0.0 <= s <= 1.0
        assert np.linalg.eigvalsh(cov).min() > 0
        np.testing.assert_allclose(np.diag(cov), np.diag(S))      # the target keeps sample variances
    assert loss_lw < 0.8 * loss_s
    assert np.mean(shr) > 0.5                                     # the target is the truth here


def test_shrinkage_vanishes_with_long_samples_of_structured_data(rng):
    N = 6
    A = rng.normal(size=(N, N))
    true = A @ A.T * 1e-4                                         # far from constant correlation
    X = rng.standard_normal((20000, N)) @ np.linalg.cholesky(true).T
    for target in ("constant_correlation", "identity"):
        cov, s = ledoit_wolf(pd.DataFrame(X), target)
        assert s < 0.02
        np.testing.assert_allclose(cov.to_numpy(), true, atol=0.05 * np.abs(true).max())
    with pytest.raises(ValueError):
        ledoit_wolf(pd.DataFrame(X), "bogus")


def test_vol_contributions_add_up_and_match_gradient(market):
    R, w = market["returns"], market["weights"]
    cov, _ = ledoit_wolf(R)
    tab = vol_contributions(w, cov)
    sigma = np.sqrt(w.to_numpy() @ cov.to_numpy() @ w.to_numpy()) * np.sqrt(TRADING_DAYS)
    assert tab["component"].sum() == pytest.approx(sigma, rel=1e-12)
    assert tab["pct"].sum() == pytest.approx(1.0)
    # marginal contribution is the partial derivative of portfolio vol w.r.t. the weight
    f = lambda v: np.sqrt(v @ cov.to_numpy() @ v) * np.sqrt(TRADING_DAYS)
    h = 1e-6
    for i in range(len(w)):
        up = w.to_numpy().copy()
        up[i] += h
        assert (f(up) - sigma) / h == pytest.approx(tab["marginal"].iloc[i], rel=1e-4)


def test_vol_contributions_with_cash_still_add_up(market):
    R = market["returns"]
    w = market["weights"] * 0.7                                   # 30% cash: weights do not sum to one
    cov, _ = ledoit_wolf(R, "identity")
    tab = vol_contributions(w, cov)
    assert tab["component"].sum() == pytest.approx((R @ w).std(ddof=0) * np.sqrt(TRADING_DAYS), rel=0.05)
    assert tab["pct"].sum() == pytest.approx(1.0)


@pytest.mark.parametrize("level", [0.95, 0.975, 0.99, 0.9999])
def test_es_contributions_add_up_to_portfolio_es(market, level):
    R, w = market["returns"], market["weights"]
    tab = es_contributions_historical(R, w, level)
    _, es = historical_var_es(R @ w, level)
    assert tab["component"].sum() == pytest.approx(es, rel=1e-12)
    assert tab["pct"].sum() == pytest.approx(1.0)


def test_tail_weights():
    losses = np.array([1.0, 5.0, 3.0, 4.0, 2.0, 0.0, -1.0, -2.0, -3.0, -4.0])
    w = tail_weights(losses, 0.75)                                # k = 2.5 -> 5, 4 and half of 3
    assert w.sum() == pytest.approx(1.0)
    assert w @ losses == pytest.approx((5 + 4 + 0.5 * 3) / 2.5)
    assert tail_weights(losses, 0.999) @ losses == 5.0            # fewer than one observation in the tail
    assert tail_weights(losses, 0.8) @ losses == pytest.approx(4.5)


def test_es_euler_is_homogeneous_and_normal_version_adds_up(market):
    R, w = market["returns"], market["weights"]
    a = es_contributions_historical(R, w, 0.975)
    b = es_contributions_historical(R, 2 * w, 0.975)
    np.testing.assert_allclose(b["component"], 2 * a["component"])            # degree-one homogeneity
    cov, _ = ledoit_wolf(R, "none")
    mu = R.mean()
    n = es_contributions_normal(w, mu, cov, 0.975)
    from scipy import stats
    sigma = np.sqrt(w @ cov @ w)
    total = -(w @ mu) + sigma * stats.norm.pdf(stats.norm.ppf(0.975)) / 0.025
    assert n["component"].sum() == pytest.approx(total, rel=1e-12)
    # historical and normal contributions should rank the big risk drivers similarly
    assert a["pct"].corr(n["pct"]) > 0.8
