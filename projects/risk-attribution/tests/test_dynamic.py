import numpy as np
import pandas as pd
import pytest

from risk_attribution import TRADING_DAYS
from risk_attribution import dynamic as dy
from risk_attribution.covariance import ledoit_wolf
from risk_attribution.decomposition import vol_contributions
from risk_attribution.exposure import beta
from risk_attribution.var import ewma_vol


def test_rolling_beta_matches_direct_window(market):
    port = market["returns"] @ market["weights"]
    rb = dy.rolling_beta(port, market["bench"], 120)
    assert rb.isna().sum() == 119
    assert rb.iloc[-1] == pytest.approx(beta(port.iloc[-120:], market["bench"].iloc[-120:]), rel=1e-9)
    assert rb.iloc[400] == pytest.approx(beta(port.iloc[281:401], market["bench"].iloc[281:401]), rel=1e-9)


def test_ewma_cov_is_the_riskmetrics_recursion(market):
    X = market["returns"].to_numpy()[-300:]
    S = dy.ewma_cov(X, 0.94)
    for j in range(X.shape[1]):                                # diagonal = univariate EWMA variance forecast
        assert S[j, j] == pytest.approx(ewma_vol(X[:, j], 0.94)[-1] ** 2, rel=1e-10)
    assert np.allclose(S, S.T) and np.linalg.eigvalsh(S).min() > -1e-18
    # one step by hand
    S_prev = dy.ewma_cov(X[:-1], 0.94)
    np.testing.assert_allclose(S, 0.94 * S_prev + 0.06 * np.outer(X[-1], X[-1]), rtol=1e-12)


def test_ewma_corr_cov_keeps_ewma_vols_and_recovers_correlation():
    rng = np.random.default_rng(0)
    rho = 0.6
    L = np.linalg.cholesky(np.array([[1.0, rho], [rho, 1.0]]))
    X = rng.standard_normal((6000, 2)) @ L.T * np.array([0.01, 0.02])
    S = dy.ewma_corr_cov(X, 0.94, 0.995)
    assert np.sqrt(S[0, 0]) == pytest.approx(ewma_vol(X[:, 0], 0.94)[-1], rel=1e-10)
    assert np.sqrt(S[1, 1]) == pytest.approx(ewma_vol(X[:, 1], 0.94)[-1], rel=1e-10)
    corr = S[0, 1] / np.sqrt(S[0, 0] * S[1, 1])
    assert corr == pytest.approx(rho, abs=0.08)                # slow decay: about 200 effective days
    # the correlation estimate is smoother than the one implied by the plain EWMA covariance
    def path(fn):
        return np.array([(lambda C: C[0, 1] / np.sqrt(C[0, 0] * C[1, 1]))(fn(X[:t])) for t in range(500, 1500, 25)])
    assert path(lambda x: dy.ewma_corr_cov(x, 0.94, 0.995)).std() < path(lambda x: dy.ewma_cov(x, 0.94)).std()


def _panel(n=750, seed=1, spike=None):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2022-01-03", periods=n)
    mkt = rng.normal(0, 0.01, n)
    cols = {}
    for i, name in enumerate("ABCD"):
        vol = np.full(n, 0.012)
        if spike == name:
            vol[-40:] = 0.05                                   # the last two months get wild for one stock
        cols[name] = 0.8 * mkt + rng.normal(0, 1, n) * vol
    return pd.DataFrame(cols, index=idx), pd.Series(mkt, index=idx)


def test_compare_cov_models_quiet_when_stationary_and_flags_a_recent_spike():
    w = pd.Series([0.25] * 4, index=list("ABCD"))
    A, _ = _panel()
    lw, _ = ledoit_wolf(A.iloc[-500:])
    calm = dy.compare_cov_models(A.iloc[-500:], w, lw, 0.94, 0.97)
    assert not calm["material"] and calm["reasons"] == []
    # false-alarm rate with the default thresholds on stationary i.i.d. data: low, but not zero
    alarms = 0
    for seed in range(40):
        S, _ = _panel(n=500, seed=100 + seed)
        alarms += dy.compare_cov_models(S, w, ledoit_wolf(S)[0], 0.94, 0.97)["material"]
    assert alarms / 40 < 0.25
    assert calm["shares"].sum().round(10).eq(1.0).all()
    assert calm["vols"]["lw"] == pytest.approx(np.sqrt(w @ lw @ w * TRADING_DAYS))
    B, _ = _panel(spike="C")
    lw_b, _ = ledoit_wolf(B.iloc[-500:])
    hot = dy.compare_cov_models(B.iloc[-500:], w, lw_b, 0.94, 0.97)
    assert hot["material"] and hot["vols"]["ewma"] > 1.25 * hot["vols"]["lw"]
    assert hot["shares"]["ewma"].idxmax() == "C" and hot["shares"].loc["C", "ewma"] > hot["shares"].loc["C", "lw"] + 0.2
    assert any("{C}" in r for r in hot["reasons"]) and any("높다" in r for r in hot["reasons"])


def test_rolling_contributions_show_what_is_rising():
    B, bench = _panel(spike="C")
    w = pd.Series([0.4, 0.3, 0.2, 0.1], index=list("ABCD"))
    rc = dy.rolling_contributions(B, bench, w, window=250, lookbacks=[63, 126, 252, 9999])
    sh = rc["shares"]
    assert list(sh.columns) == [0, 63, 126, 252]               # 9999 days ago does not exist: skipped
    # the 'now' column is the plain Euler split on the last 250 days
    cov, _ = ledoit_wolf(B.iloc[-250:])
    np.testing.assert_allclose(sh[0], vol_contributions(w, cov)["pct"], rtol=1e-12)
    assert rc["dates"][0] == B.index[-1] and rc["dates"][63] == B.index[-64]
    assert rc["betas"][0] == pytest.approx(beta((B @ w).iloc[-250:], bench.iloc[-250:]))
    diff = sh[0] - sh[63]
    assert diff.idxmax() == "C" and diff["C"] > 0.1            # C's share went up, with unchanged weights
    assert rc["vols"][0] > rc["vols"][63]
    short = dy.rolling_contributions(B.iloc[:200], bench.iloc[:200], w, window=250, lookbacks=[63])
    assert short["shares"].empty
