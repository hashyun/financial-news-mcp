import numpy as np
import pytest
from scipy import stats

from tail_risk_allocation.gpd import (fit_gpd_fixed_xi, fit_gpd_mle, fit_gpd_pwm, gpd_cdf, gpd_loglik,
                                      gpd_ppf, gpd_rvs)


@pytest.mark.parametrize("xi,beta", [(-0.2, 1.0), (0.0, 2.0), (0.3, 0.02), (0.6, 5.0)])
def test_mle_recovers_parameters(rng, xi, beta):
    y = gpd_rvs(xi, beta, 4000, rng)
    fit = fit_gpd_mle(y)
    assert abs(fit.xi - xi) < 4 * fit.xi_se
    assert abs(fit.beta - beta) < 4 * fit.beta_se
    assert not fit.at_bound


def test_mle_matches_scipy_loglik(rng):
    y = gpd_rvs(0.25, 1.5, 500, rng)
    fit = fit_gpd_mle(y)
    c, _, scale = stats.genpareto.fit(y, floc=0)
    ll_scipy = stats.genpareto.logpdf(y, c, 0, scale).sum()
    assert fit.loglik >= ll_scipy - 1e-4
    assert abs(fit.xi - c) < 5e-3


def test_mle_is_a_maximum(rng):
    y = gpd_rvs(0.2, 1.0, 300, rng)
    fit = fit_gpd_mle(y)
    for dxi, dbeta in [(0.02, 0), (-0.02, 0), (0, 0.03), (0, -0.03), (0.02, -0.03)]:
        assert gpd_loglik(y, fit.xi + dxi, fit.beta + dbeta) <= fit.loglik + 1e-8


def test_asymptotic_se_matches_sampling_sd():
    rng = np.random.default_rng(1)
    est = np.array([fit_gpd_mle(gpd_rvs(0.2, 1.0, 400, rng)).xi for _ in range(200)])
    assert est.std() == pytest.approx(1.2 / np.sqrt(400), rel=0.25)


def test_pwm_close_to_truth_and_mle(rng):
    y = gpd_rvs(0.2, 1.0, 5000, rng)
    xi, beta = fit_gpd_pwm(y)
    fit = fit_gpd_mle(y)
    assert abs(xi - 0.2) < 0.06 and abs(beta - 1.0) < 0.06
    assert abs(xi - fit.xi) < 0.06


def test_student_t_tail_index(rng):
    # tail index of Student-t with nu degrees of freedom is 1/nu
    x = stats.t.rvs(4, size=80000, random_state=rng)
    u = np.quantile(x, 0.98)
    fit = fit_gpd_mle(x[x > u] - u)
    assert abs(fit.xi - 0.25) < 0.1


def test_shape_bounds_are_enforced_and_flagged(rng):
    y = gpd_rvs(1.4, 1.0, 300, rng)
    fit = fit_gpd_mle(y, xi_bounds=(-0.5, 0.9))
    assert fit.at_bound and fit.xi == pytest.approx(0.9)
    beta, ll = fit_gpd_fixed_xi(y, 0.9)
    assert fit.loglik == pytest.approx(ll, abs=1e-6) and fit.beta == pytest.approx(beta, rel=1e-4)


def test_distribution_functions_are_consistent():
    p = np.array([0.1, 0.5, 0.9, 0.999])
    for xi in (-0.3, 0.0, 0.4):
        assert np.allclose(gpd_cdf(gpd_ppf(p, xi, 2.0), xi, 2.0), p)
        assert np.allclose(gpd_ppf(p, xi, 2.0), stats.genpareto.ppf(p, xi, scale=2.0))


def test_too_few_points_raises():
    with pytest.raises(ValueError):
        fit_gpd_mle(np.array([1.0, 2.0]))
