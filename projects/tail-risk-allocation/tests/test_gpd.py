import numpy as np
import pytest
from scipy import stats

from tail_risk_allocation.gpd import (fit_gpd_fixed_xi, fit_gpd_mle, fit_gpd_mle_batch, fit_gpd_mle_reference,
                                      fit_gpd_pwm, gpd_ad_cvm, gpd_cdf, gpd_gof_test, gpd_information,
                                      gpd_loglik, gpd_loglik_rows, gpd_ppf, gpd_rvs, gpd_scores)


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


@pytest.mark.parametrize("xi", [-0.45, 0.0, 0.3, 1.2, 1.9])
def test_production_fit_agrees_with_independent_reference(xi):
    # two code paths (golden section in a batch; grid + Brent) must find the same optimum,
    # including samples whose optimum sits on a shape bound
    rng = np.random.default_rng(int(100 * (xi + 1)))
    samples = gpd_ppf(rng.uniform(size=(40, 120)), xi, 0.004)
    for s in samples:
        a, b = fit_gpd_mle(s), fit_gpd_mle_reference(s)
        assert a.loglik == pytest.approx(b.loglik, abs=1e-6)
        assert a.xi == pytest.approx(b.xi, abs=1e-4)
        assert a.at_bound == b.at_bound


def test_very_heavy_tail_reaches_the_upper_bound():
    # regression: with one observation dominating the mean, the version-1 search grid missed the
    # optimum on the bound and returned an interior local maximum with a much lower likelihood
    rng = np.random.default_rng(0)
    y = gpd_ppf(rng.uniform(size=150), 2.6, 1.0)
    fit = fit_gpd_mle(y)
    beta, ll = fit_gpd_fixed_xi(y, 2.0)
    assert fit.at_bound and fit.xi == pytest.approx(2.0)
    assert fit.loglik == pytest.approx(ll, abs=1e-5)
    c, _, scale = stats.genpareto.fit(y, floc=0)
    if c <= 2.0:  # scipy's unconstrained optimum, when it is admissible, cannot beat ours
        assert fit.loglik >= stats.genpareto.logpdf(y, c, 0, scale).sum() - 1e-4


def test_batch_fit_and_weights(rng):
    samples = gpd_ppf(rng.uniform(size=(60, 200)), 0.2, 1.5)
    xi, beta = fit_gpd_mle_batch(samples)
    single = [fit_gpd_mle(s) for s in samples]
    assert np.allclose(xi, [f.xi for f in single], atol=1e-5)
    assert np.allclose(beta, [f.beta for f in single], rtol=1e-5)
    assert np.allclose(gpd_loglik_rows(samples, xi, beta), [f.loglik for f in single], atol=1e-6)
    # integer weights are the same as repeating observations
    y = samples[0]
    w = rng.integers(0, 4, size=y.size).astype(float)
    xi_w, beta_w = fit_gpd_mle_batch(y[None, :], weights=w[None, :])
    rep = fit_gpd_mle(np.repeat(y, w.astype(int)))
    assert xi_w[0] == pytest.approx(rep.xi, abs=1e-5) and beta_w[0] == pytest.approx(rep.beta, rel=1e-5)
    # points with zero weight must not constrain the support of a short-tailed fit
    short = gpd_rvs(-0.3, 1.0, 300, rng)
    keep = (short < np.quantile(short, 0.8)).astype(float)
    xi_s, _ = fit_gpd_mle_batch(short[None, :], weights=keep[None, :])
    assert xi_s[0] == pytest.approx(fit_gpd_mle(short[keep > 0]).xi, abs=1e-5)
    with pytest.raises(ValueError):
        fit_gpd_mle_batch(y[None, :], weights=np.zeros((1, y.size)))


def test_asymptotic_se_matches_sampling_sd():
    rng = np.random.default_rng(1)
    xi, _ = fit_gpd_mle_batch(gpd_ppf(rng.uniform(size=(400, 400)), 0.2, 1.0))
    assert xi.std() == pytest.approx(1.2 / np.sqrt(400), rel=0.15)


def test_scores_and_information(rng):
    xi, beta = 0.25, 1.7
    y = gpd_rvs(xi, beta, 200000, rng)
    s = gpd_scores(y, xi, beta)
    assert np.allclose(s.mean(axis=0), 0.0, atol=0.01)  # scores have mean zero at the truth
    assert np.allclose(s.T @ s / y.size, gpd_information(xi, beta), rtol=0.05)  # information identity
    # scores are the derivatives of the log density
    h = 1e-6
    yy = y[:50]
    num_xi = (np.array([gpd_loglik(np.array([v]), xi + h, beta) - gpd_loglik(np.array([v]), xi - h, beta)
                        for v in yy]) / (2 * h))
    assert np.allclose(gpd_scores(yy, xi, beta)[:, 0], num_xi, atol=1e-5)
    assert np.allclose(gpd_scores(yy, 0.0, beta), gpd_scores(yy, 1e-5, beta), atol=1e-3)  # xi -> 0 limit
    fit = fit_gpd_mle(y[:2000])
    assert np.allclose(gpd_scores(y[:2000], fit.xi, fit.beta).sum(axis=0) * [1.0, fit.beta], 0.0, atol=1e-2)


def test_anderson_darling_and_cramer_von_mises_known_parameter_means(rng):
    # with known parameters E[A^2] = 1 and E[W^2] = 1/6 (probability integral transform is uniform)
    x = rng.exponential(size=(3000, 150))
    a2, w2 = gpd_ad_cvm(x, np.zeros(3000), np.ones(3000))
    assert a2.mean() == pytest.approx(1.0, abs=0.05)
    assert w2.mean() == pytest.approx(1.0 / 6.0, abs=0.01)
    u = np.sort(stats.genpareto.cdf(x[0], 0.0))
    i = np.arange(1, 151)
    manual = -150 - np.sum((2 * i - 1) * (np.log(u) + np.log(1 - u[::-1]))) / 150
    assert a2[0] == pytest.approx(manual, rel=1e-9)


def test_gof_pvalues_are_uniform_under_the_null_and_small_otherwise():
    rng = np.random.default_rng(3)
    p = np.array([gpd_gof_test(gpd_rvs(0.2, 1.0, 120, rng), 99, rng).p_ad for _ in range(150)])
    assert stats.kstest(p, "uniform").pvalue > 0.01
    assert 0.02 <= np.mean(p <= 0.10) <= 0.20
    # a two-point mixture of scales is not a GPD
    bad = np.concatenate([rng.uniform(0.9, 1.1, 150), gpd_rvs(0.1, 5.0, 150, rng)])
    g = gpd_gof_test(bad, 199, rng)
    assert g.p_ad <= 0.01 and g.p_cvm <= 0.02 and g.n == 300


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
    with pytest.raises(ValueError):
        fit_gpd_mle(np.array([1.0, 2.0, -1.0, 3.0, 4.0]))
    with pytest.raises(ValueError):
        gpd_gof_test(np.array([1.0, 2.0]))
