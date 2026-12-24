import numpy as np
import pytest
from scipy import stats

from tail_risk_allocation.copula import (TCopula, bootstrap_t_copula, fit_t_copula, kendall_correlation,
                                         pseudo_observations, t_copula_loglik, t_copula_tail_dependence)

CORR = np.array([[1.0, 0.6, -0.2], [0.6, 1.0, 0.1], [-0.2, 0.1, 1.0]])


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(0)
    u = TCopula(CORR, 5.0, 0.0, 0).simulate(4000, rng)
    return stats.expon.ppf(u)  # arbitrary margins: only ranks matter


def test_tail_dependence_formula():
    # McNeil, Frey & Embrechts: lambda = 2 t_{nu+1}(-sqrt((nu+1)(1-rho)/(1+rho)))
    assert t_copula_tail_dependence(0.5, 3.0) == pytest.approx(2 * stats.t.cdf(-np.sqrt(4 * 0.5 / 1.5), 4))
    assert t_copula_tail_dependence(0.5, 3.0) == pytest.approx(0.3125, abs=5e-4)
    assert t_copula_tail_dependence(0.5, 1e6) < 1e-6          # Gaussian limit: no tail dependence
    assert t_copula_tail_dependence(1.0, 5.0) == pytest.approx(1.0, abs=1e-4)
    lam = t_copula_tail_dependence(np.array([-0.5, 0.0, 0.5, 0.9]), 4.0)
    assert np.all(np.diff(lam) > 0)


def test_loglik_matches_multivariate_t_density(sample):
    u = pseudo_observations(sample)[:200]
    nu = 6.0
    z = stats.t.ppf(u, nu)
    direct = (stats.multivariate_t.logpdf(z, shape=CORR, df=nu) - stats.t.logpdf(z, nu).sum(axis=1)).sum()
    assert t_copula_loglik(u, CORR, nu) == pytest.approx(direct, rel=1e-9)


def test_fit_recovers_correlation_and_degrees_of_freedom(sample):
    fit = fit_t_copula(sample, names=["a", "b", "c"])
    assert np.allclose(fit.corr, CORR, atol=0.04) and np.allclose(np.diag(fit.corr), 1.0)
    assert fit.nu == pytest.approx(5.0, abs=1.2) and fit.n == 4000
    assert fit.tail_dependence[0, 1] == pytest.approx(t_copula_tail_dependence(0.6, 5.0), abs=0.05)
    assert np.allclose(kendall_correlation(sample), fit.corr)
    assert pseudo_observations(sample).min() > 0 and pseudo_observations(sample).max() < 1
    rng = np.random.default_rng(1)
    gauss = stats.norm.ppf(TCopula(CORR, 500.0, 0.0, 0).simulate(3000, rng))
    assert fit_t_copula(gauss).nu >= 32.0  # practically Gaussian
    with pytest.raises(ValueError):
        fit_t_copula(sample[:10])


def test_simulation_has_uniform_margins_and_the_right_dependence():
    rng = np.random.default_rng(2)
    u = TCopula(CORR, 4.0, 0.0, 0).simulate(60000, rng)
    assert stats.kstest(u[:, 0], "uniform").pvalue > 0.001
    assert np.corrcoef(stats.t.ppf(u, 4.0).T)[0, 1] == pytest.approx(0.6, abs=0.03)
    q = 0.99
    joint = np.mean((u[:, 0] > q) & (u[:, 1] > q)) / (1 - q)
    assert joint == pytest.approx(t_copula_tail_dependence(0.6, 4.0), abs=0.08)


def test_bootstrap_intervals(sample):
    fit = fit_t_copula(sample)
    boot = bootstrap_t_copula(sample, fit, n_boot=40, block=5, seed=1)
    assert boot.nu == fit.nu and boot.nu_ci[0] <= 5.0 <= boot.nu_ci[1] + 1.5
    assert boot.nu_ci[0] <= boot.nu_ci[1]
    lam = fit.tail_dependence
    assert boot.lambda_lo[0, 1] - 0.03 <= lam[0, 1] <= boot.lambda_hi[0, 1] + 0.03
    assert np.all(boot.lambda_lo <= boot.lambda_hi + 1e-12)
    assert bootstrap_t_copula(sample, n_boot=5, block=1, seed=1).nu == pytest.approx(fit.nu)
