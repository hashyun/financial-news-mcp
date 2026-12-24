import numpy as np
import pandas as pd
import pytest

from tail_risk_allocation.data import align_closes
from tail_risk_allocation.dependence import (mean_offdiag, sync_correlation, tail_asymmetry, tail_dependence,
                                             tail_dependence_by_regime, tail_dependence_ci,
                                             tail_dependence_matrix)

ASSETS = ["KR_EQ", "US_EQ", "KR_BOND", "US_BOND", "CREDIT", "GOLD"]


def t_copula_pair(rng, n, rho, nu):
    z = rng.standard_normal((n, 2)) @ np.linalg.cholesky(np.array([[1, rho], [rho, 1]])).T
    return z * np.sqrt(nu / rng.chisquare(nu, size=n))[:, None]


def test_extreme_cases(rng):
    x = rng.standard_normal(20000)
    assert tail_dependence(x, x, 0.95) == 1.0
    assert tail_dependence(x, 2 * x + 1, 0.95) == 1.0
    y = rng.standard_normal(20000)
    assert tail_dependence(x, y, 0.95) == pytest.approx(0.05, abs=0.03)
    assert tail_dependence(x, -x, 0.95) == 0.0


def test_heavier_tails_give_more_tail_dependence(rng):
    heavy = t_copula_pair(rng, 40000, 0.5, 3)
    light = t_copula_pair(rng, 40000, 0.5, 200)
    lam_heavy = tail_dependence(heavy[:, 0], heavy[:, 1], 0.99)
    lam_light = tail_dependence(light[:, 0], light[:, 1], 0.99)
    assert lam_heavy > lam_light + 0.1
    # limit for a t copula: 2 t_{nu+1}(-sqrt((nu+1)(1-rho)/(1+rho))) = 0.31 for nu=3, rho=0.5
    assert lam_heavy == pytest.approx(0.31, abs=0.1)


def test_bootstrap_intervals_iid_and_block(rng):
    xy = t_copula_pair(rng, 3000, 0.6, 4)
    est, lo, hi = tail_dependence_ci(xy[:, 0], xy[:, 1], 0.95, n_boot=60)
    assert lo <= est <= hi and hi - lo < 0.4
    est_b, lo_b, hi_b = tail_dependence_ci(xy[:, 0], xy[:, 1], 0.95, n_boot=60, block=10)
    assert est_b == est and lo_b <= est <= hi_b


def test_loss_gain_asymmetry_separates_elliptical_from_skewed(rng, market, market_elliptical):
    sym = t_copula_pair(rng, 60000, 0.6, 4)
    loss, gain = tail_asymmetry(sym[:, 0], sym[:, 1], 0.95)
    assert loss == pytest.approx(gain, abs=0.04)  # elliptical: both tails equally dependent
    for mkt, expect_gap in ((market, True), (market_elliptical, False)):
        r = mkt.returns[(mkt.state == 2).to_numpy()]  # stress state
        loss, gain = tail_asymmetry(-r["KR_EQ"].to_numpy(), -r["CREDIT"].to_numpy(), 0.90)
        assert (loss - gain > 0.12) if expect_gap else (abs(loss - gain) < 0.12)


def test_asynchronous_closes(rng):
    # global factor split into the part before the early close (60%) and after it (40%)
    n = 200000
    f1, f2 = rng.standard_normal(n), rng.standard_normal(n)
    early = 0.7 * (np.sqrt(0.6) * f1 + np.sqrt(0.4) * f2) + np.sqrt(0.51) * rng.standard_normal(n)
    late = 0.7 * (np.sqrt(0.4) * f2 + np.sqrt(0.6) * np.roll(f1, -1)) + np.sqrt(0.51) * rng.standard_normal(n)
    same, adjusted = sync_correlation(early, late)
    assert same == pytest.approx(0.49 * 0.4, abs=0.01)   # same-date pairs see only the overlap
    assert adjusted == pytest.approx(0.49, abs=0.015)     # the lead-lag sum recovers the full correlation
    df = pd.DataFrame({"kr": early, "us": late})
    lagged = align_closes(df, ["us"])
    assert len(lagged) == n - 1 and lagged["us"].iloc[0] == df["us"].iloc[0]
    assert lagged.corr().iloc[0, 1] == pytest.approx(0.49 * 0.6, abs=0.01)  # pairing with the earlier US close
    assert align_closes(df, ["us"], "none") is df and align_closes(df, []) is df
    with pytest.raises(KeyError):
        align_closes(df, ["jp"])
    with pytest.raises(ValueError):
        align_closes(df, ["us"], "interpolate")


def test_by_regime_on_synthetic_market(market, regimes):
    losses = -market.returns[ASSETS]
    dep = tail_dependence_by_regime(losses, regimes.labels, 0.95, regimes.names)
    m = tail_dependence_matrix(losses, 0.95)
    assert np.allclose(m.to_numpy(), m.to_numpy().T) and np.allclose(np.diag(m), 1.0)
    assert dep["stress"].loc["KR_EQ", "US_EQ"] > dep["calm"].loc["KR_EQ", "US_EQ"]
    assert mean_offdiag(dep["stress"]) > mean_offdiag(dep["calm"])
