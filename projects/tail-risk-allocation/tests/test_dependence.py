import numpy as np
import pytest

from tail_risk_allocation.dependence import (mean_offdiag, tail_dependence, tail_dependence_by_regime,
                                             tail_dependence_ci, tail_dependence_matrix)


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


def test_bootstrap_interval_contains_estimate(rng):
    xy = t_copula_pair(rng, 3000, 0.6, 4)
    est, lo, hi = tail_dependence_ci(xy[:, 0], xy[:, 1], 0.95, n_boot=60)
    assert lo <= est <= hi and hi - lo < 0.4


def test_by_regime_on_synthetic_market(market, regimes):
    losses = -market.returns[["KR_EQ", "US_EQ", "KR_BOND", "US_BOND", "GOLD"]]
    dep = tail_dependence_by_regime(losses, regimes.labels, 0.95, regimes.names)
    m = tail_dependence_matrix(losses, 0.95)
    assert np.allclose(m.to_numpy(), m.to_numpy().T) and np.allclose(np.diag(m), 1.0)
    assert dep["stress"].loc["KR_EQ", "US_EQ"] > dep["calm"].loc["KR_EQ", "US_EQ"]
    assert mean_offdiag(dep["stress"]) > mean_offdiag(dep["calm"])
