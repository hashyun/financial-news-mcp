import numpy as np
import pytest
from scipy.special import expit

from tail_risk_allocation.covariate import (_gpd_reg_hessian, _gpd_reg_nll, fit_gpd_regression, fit_rate_logit,
                                            fit_smooth_tail)
from tail_risk_allocation.gpd import fit_gpd_mle, gpd_ppf, gpd_rvs
from tail_risk_allocation.pot import fit_pot


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(0)
    n = 30000
    x = rng.standard_normal(n)
    zeta = expit(-2.2 + 0.5 * x)
    xi = 0.15 + 0.08 * np.clip(x, -2.5, 2.5)
    beta = np.exp(0.3 * x)
    exceed = rng.uniform(size=n) < zeta
    y = gpd_ppf(rng.uniform(size=n), 1.0, 1.0)  # placeholder, replaced row-wise below
    u = rng.uniform(size=n)
    y = beta / xi * ((1 - u) ** (-xi) - 1)
    loss = np.where(exceed, 1.0 + y, rng.uniform(0, 1, size=n))
    return loss, x


def test_recovers_planted_coefficients(sample):
    loss, x = sample
    fit = fit_smooth_tail(loss, x, 1.0, compute_cov=True)
    se = np.sqrt(np.diag(fit.cov_gpd))
    truth = np.array([0.15, 0.08, 0.0, 0.3])
    assert np.all(np.abs(fit.coef_gpd - truth) < 4 * se)  # x is already standardised
    assert fit.coef_rate == pytest.approx([-2.2, 0.5], abs=0.08)
    zeta, xi, beta = fit.params(np.array([-1.0, 0.0, 1.0]))
    assert np.all(np.diff(zeta) > 0) and np.all(np.diff(beta) > 0) and np.all(np.diff(xi) > 0)
    assert fit.var(0.99, 1.0) > fit.var(0.99, 0.0) > fit.var(0.99, -1.0)
    assert fit.es(0.99, 1.0) > fit.var(0.99, 1.0)
    iv = fit.interval(0.99, 1.0)
    assert iv["var"][0] < fit.var(0.99, 1.0) < iv["var"][1] and iv["es"][0] < fit.es(0.99, 1.0) < iv["es"][1]
    # predictions do not extrapolate beyond the covariate range seen in training
    assert fit.var(0.99, 50.0) == pytest.approx(fit.var(0.99, x.max()))


def test_infinite_penalty_is_the_pooled_pot_model(sample):
    loss, x = sample
    sub = slice(0, 6000)
    pooled = fit_pot(loss[sub], threshold=1.0)
    flat = fit_smooth_tail(loss[sub], x[sub], 1.0, np.inf, np.inf, compute_cov=True)
    assert flat.coef_gpd[1] == 0.0 and flat.coef_gpd[3] == 0.0 and flat.coef_rate[1] == 0.0
    assert float(flat.var(0.99, 1.3)) == pytest.approx(pooled.var(0.99), rel=1e-3)
    assert float(flat.es(0.995, -0.7)) == pytest.approx(pooled.es(0.995), rel=1e-3)
    # slopes shrink monotonically as the penalty grows
    slopes = [abs(fit_smooth_tail(loss[sub], x[sub], 1.0, lam, lam).coef_gpd[3]) for lam in (0.0, 50.0, 500.0, 5000.0)]
    rates = [abs(fit_smooth_tail(loss[sub], x[sub], 1.0, lam, lam).coef_rate[1]) for lam in (0.0, 50.0, 500.0, 5000.0)]
    assert all(np.diff(slopes) < 0) and all(np.diff(rates) < 0)
    assert flat.interval(0.99, 0.0)["es"][0] < float(flat.es(0.99, 0.0))


def test_gradient_and_hessian_are_the_derivatives(rng):
    y = gpd_rvs(0.2, 1.0, 300, rng)
    x = rng.standard_normal(300)
    pen = 30.0 * np.array([[1.0, 0.3], [0.3, 0.8]])
    theta = np.array([0.2, 0.03, 0.1, -0.05])
    f0, g0 = _gpd_reg_nll(theta, y, x, pen)
    h0 = _gpd_reg_hessian(theta, y, x, pen)
    for i in range(4):
        e = np.zeros(4)
        e[i] = 1e-5
        fp, gp = _gpd_reg_nll(theta + e, y, x, pen)
        fm, gm = _gpd_reg_nll(theta - e, y, x, pen)
        assert g0[i] == pytest.approx((fp - fm) / 2e-5, rel=1e-5, abs=1e-5)
        assert np.allclose(h0[i], (gp - gm) / 2e-5, rtol=1e-4, atol=1e-3)
    assert _gpd_reg_nll(np.array([0.2, 0.0, np.log(1e-9), 0.0]), y, x, pen)[0] < 1e299
    assert _gpd_reg_nll(np.array([2.0, 0.0, 0.0, 0.0]), y, x, pen)[0] >= 1e299  # shape outside the range


def test_unpenalised_fits_match_reference_implementations(rng):
    # constant-covariate regression is the plain MLE; the logit matches statsmodels
    y = gpd_rvs(0.25, 2.0, 400, rng)
    coef, ll = fit_gpd_regression(y, np.zeros(400) + rng.standard_normal(400) * 1e-9, lam=1e9)
    base = fit_gpd_mle(y)
    assert coef[0] == pytest.approx(base.xi, abs=1e-3) and np.exp(coef[2]) == pytest.approx(base.beta, rel=1e-3)
    assert ll == pytest.approx(base.loglik, abs=1e-3)
    import statsmodels.api as sm

    x = rng.standard_normal(3000)
    e = (rng.uniform(size=3000) < expit(-2.0 + 0.6 * x)).astype(float)
    ref = sm.Logit(e, sm.add_constant(x)).fit(disp=0).params
    assert fit_rate_logit(e, x) == pytest.approx(ref, abs=1e-6)
    assert fit_rate_logit(e, x, np.inf)[1] == 0.0


def test_bad_inputs(rng):
    with pytest.raises(ValueError):
        fit_smooth_tail(rng.standard_normal(500), np.ones(500), 0.5)  # covariate does not vary
    with pytest.raises(ValueError):
        fit_smooth_tail(rng.standard_normal(500), rng.standard_normal(500), 10.0)  # no exceedances
    with pytest.raises(ValueError):
        fit_smooth_tail(rng.standard_normal(500), rng.standard_normal(500), 1.0).interval(0.99, 0.0)
