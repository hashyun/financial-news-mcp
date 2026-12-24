import numpy as np
import pytest

from tail_risk_allocation.gpd import fit_gpd_mle, gpd_rvs
from tail_risk_allocation.pooling import (LAMBDA_GRID, fit_regime_tails_shrunk, shrunk_gpd_params,
                                          shrunk_interval, shrunk_rates)
from tail_risk_allocation.regimes import fit_regime_tails


@pytest.fixture(scope="module")
def two_regimes():
    rng = np.random.default_rng(0)
    n = 3000
    lab = np.where(np.arange(n) < 2000, "calm", "stress").astype(object)
    x = np.where(lab == "calm", gpd_rvs(0.05, 1.0, n, rng), gpd_rvs(0.35, 2.0, n, rng))
    return x, lab, float(np.quantile(x, 0.9))


def test_limits_are_own_fit_and_pooled_fit(two_regimes):
    x, lab, u = two_regimes
    names = ["calm", "stress"]
    hard = fit_regime_tails(x, lab, u, names)
    own = fit_regime_tails_shrunk(x, lab, u, names, 0.0, 0.0)
    pooled = fit_regime_tails_shrunk(x, lab, u, names, np.inf, np.inf)
    for r in names:
        assert own[r].xi == pytest.approx(hard.by_regime[r].xi, abs=1e-5)
        assert own[r].beta == pytest.approx(hard.by_regime[r].beta, rel=1e-5)
        assert own[r].zeta == pytest.approx(hard.by_regime[r].zeta)
        assert pooled[r].xi == pytest.approx(hard.pooled.xi, abs=1e-5)
        assert pooled[r].zeta == pytest.approx(hard.pooled.zeta)
        assert pooled[r].var(0.99) == pytest.approx(hard.pooled.var(0.99), rel=1e-5)
        assert own[r].n_exc == hard.by_regime[r].n_exc and own[r].shrink["lam_gpd"] == 0.0
    # a very large finite lam is the pooled fit too
    big = fit_regime_tails_shrunk(x, lab, u, names, 1e9, 1e9)
    assert big["calm"].xi == pytest.approx(pooled["calm"].xi, abs=1e-4)


def test_quantiles_move_monotonically_toward_the_pooled_fit(two_regimes):
    x, lab, u = two_regimes
    names = ["calm", "stress"]
    path = [fit_regime_tails_shrunk(x, lab, u, names, lam, lam) for lam in (0.0, 10.0, 50.0, 200.0, 1000.0, np.inf)]
    calm = [f["calm"].var(0.99) for f in path]
    stress = [f["stress"].var(0.99) for f in path]
    rate = [f["stress"].zeta for f in path]
    assert all(np.diff(calm) > -1e-9) and all(np.diff(stress) < 1e-9)  # calm rises, stress falls
    assert all(np.diff(rate) < 1e-12)
    eff = [f["calm"].shrink["eff_n"] for f in path]
    assert eff[1] - eff[0] == pytest.approx(10.0)  # lam is a number of pseudo-exceedances


def test_weighted_likelihood_matches_explicit_weights(two_regimes):
    x, lab, u = two_regimes
    exceed = x > u
    y = x[exceed] - u
    code = (lab[exceed] == "stress").astype(int)
    xi, beta = shrunk_gpd_params(y, code, 2, (40.0,))
    assert xi.shape == (1, 2)
    # replicate by hand with integer-valued weights: own points weight 1 + 40/N, others 40/N
    n = y.size
    w = (code == 1).astype(float) + 40.0 / n
    grid = np.linspace(xi[0, 1] - 0.05, xi[0, 1] + 0.05, 21)

    def wll(a, b):
        t = 1 + a * y / b
        return np.sum(w * (-np.log(b) - (1 + 1 / a) * np.log(t)))

    assert all(wll(xi[0, 1], beta[0, 1]) >= wll(a, beta[0, 1]) - 1e-8 for a in grid)
    assert all(wll(xi[0, 1], beta[0, 1]) >= wll(xi[0, 1], b) - 1e-8 for b in beta[0, 1] * np.linspace(0.9, 1.1, 21))


def test_rates_and_small_regimes():
    z = shrunk_rates(np.array([30.0, 5.0, 0.0]), np.array([200.0, 100.0, 0.0]), 0.1, (0.0, 20.0, np.inf))
    assert z[0, 0] == pytest.approx(0.15) and z[1, 0] == pytest.approx(50.0 / 400.0)
    assert np.allclose(z[2], 0.1) and z[0, 2] == pytest.approx(0.1)  # empty regime falls back to pooled
    rng = np.random.default_rng(1)
    y = gpd_rvs(0.2, 1.0, 120, rng)
    code = np.r_[np.zeros(117, dtype=int), np.ones(3, dtype=int)]  # regime 1 has 3 exceedances
    xi, beta = shrunk_gpd_params(y, code, 2, LAMBDA_GRID)
    assert xi[0, 1] == pytest.approx(fit_gpd_mle(y).xi, abs=1e-5)  # cannot stand alone at lam = 0
    assert np.all(np.isfinite(xi)) and np.all(beta > 0)


def test_interval_brackets_estimate_and_narrows_with_shrinkage(two_regimes):
    x, lab, u = two_regimes
    names = ["calm", "stress"]
    light = fit_regime_tails_shrunk(x, lab, u, names, 10.0, 10.0)["stress"]
    heavy = fit_regime_tails_shrunk(x, lab, u, names, 400.0, 400.0)["stress"]
    a, b = shrunk_interval(light, 0.99), shrunk_interval(heavy, 0.99)
    for iv, fit in ((a, light), (b, heavy)):
        assert iv["var"][0] < fit.var(0.99) < iv["var"][1]
        assert iv["es"][0] < fit.es(0.99) < iv["es"][1]
        assert iv["xi"][0] < fit.xi < iv["xi"][1]
    assert (b["xi"][1] - b["xi"][0]) < (a["xi"][1] - a["xi"][0])
    with pytest.raises(ValueError):
        shrunk_interval(fit_regime_tails(x, lab, u, names).pooled, 0.99)
