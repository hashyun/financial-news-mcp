import numpy as np
import pytest
from scipy import stats

from tail_risk_allocation.conditional import fit_conditional_evt
from tail_risk_allocation.volfilter import (ar1_garch_filter, ewma_filter, fit_ar1_garch11, fit_garch11,
                                            garch_filter, vol_filter)


def simulate_garch(n, omega, alpha, beta, nu, rng, phi0=0.0, phi1=0.0):
    z = stats.t.rvs(nu, size=n, random_state=rng) * np.sqrt((nu - 2) / nu)
    r = np.empty(n)
    sig = np.empty(n + 1)
    sig[0] = np.sqrt(omega / (1 - alpha - beta))
    prev = phi0 / (1 - phi1)
    for t in range(n):
        e = sig[t] * z[t]
        r[t] = phi0 + phi1 * prev + e
        prev = r[t]
        sig[t + 1] = np.sqrt(omega + alpha * e**2 + beta * sig[t] ** 2)
    return r, sig, z


def test_garch_recovers_parameters():
    rng = np.random.default_rng(4)
    r, sig, _ = simulate_garch(6000, 2e-6, 0.08, 0.90, 8, rng)
    p = fit_garch11(r)
    assert p["alpha"] == pytest.approx(0.08, abs=0.035)
    assert p["alpha"] + p["beta"] == pytest.approx(0.98, abs=0.02)
    filt = garch_filter(r, p)
    assert np.corrcoef(filt.sigma[200:], sig[200:-1])[0, 1] > 0.95
    assert filt.resid[200:].std() == pytest.approx(1.0, abs=0.05)
    assert filt.sigma_next == pytest.approx(sig[-1], rel=0.2)
    assert filt.mu_next == filt.mu and filt.mean is None  # constant mean


def test_ar1_garch_recovers_mean_and_variance_dynamics():
    rng = np.random.default_rng(5)
    r, sig, z = simulate_garch(5000, 2e-6, 0.08, 0.90, 6, rng, phi0=2e-4, phi1=0.15)
    p = fit_ar1_garch11(r)
    assert p["phi1"] == pytest.approx(0.15, abs=0.05)
    assert p["alpha"] == pytest.approx(0.08, abs=0.04) and p["alpha"] + p["beta"] == pytest.approx(0.98, abs=0.02)
    assert p["mu"] == pytest.approx(p["phi0"] / (1 - p["phi1"]))
    f = ar1_garch_filter(r, p)
    assert f.model == "ar1_garch" and np.corrcoef(f.sigma[200:], sig[200:-1])[0, 1] > 0.97
    assert np.corrcoef(f.resid[200:], z[200:])[0, 1] > 0.99  # residuals recover the innovations
    # the joint QML fit is at least as good as the two-step start (OLS mean, then GARCH)
    two_step = fit_garch11(r - r.mean())
    assert p["loglik"] >= two_step["loglik"] - 1e-6
    # conditional mean and next-day forecasts
    assert f.mean[10] == pytest.approx(p["phi0"] + p["phi1"] * r[9])
    assert f.mu_next == pytest.approx(p["phi0"] + p["phi1"] * r[-1])
    assert f.sigma_next**2 == pytest.approx(p["omega"] + p["alpha"] * (r[-1] - f.mean[-1]) ** 2
                                           + p["beta"] * f.sigma[-1] ** 2)


def test_ar1_garch_student_t_likelihood_and_no_lookahead():
    rng = np.random.default_rng(6)
    r, _, _ = simulate_garch(3000, 2e-6, 0.08, 0.90, 5, rng, phi1=0.1)
    pt = fit_ar1_garch11(r, dist="t")
    assert 3.0 < pt["nu"] < 9.0 and pt["dist"] == "t"
    assert vol_filter(r, "ar1_garch_t", params=pt).model == "ar1_garch_t"
    p = fit_ar1_garch11(r[:2000])
    f = ar1_garch_filter(r, p)
    r2 = r.copy()
    r2[1500:] *= 4.0  # change the future, keep the parameters
    f2 = ar1_garch_filter(r2, p)
    assert np.allclose(f.sigma[:1501], f2.sigma[:1501]) and np.allclose(f.mean[:1501], f2.mean[:1501])
    assert not np.isclose(f.sigma[1502], f2.sigma[1502])
    with pytest.raises(ValueError):
        fit_ar1_garch11(r[:30])
    with pytest.raises(ValueError):
        fit_ar1_garch11(r, dist="cauchy")


def test_ewma_recursion_and_no_lookahead(rng):
    r = rng.standard_normal(400) * 0.01
    f = ewma_filter(r, lam=0.94)
    k = 200
    assert f.sigma[k + 1] ** 2 == pytest.approx(0.94 * f.sigma[k] ** 2 + 0.06 * r[k] ** 2)
    r2 = r.copy()
    r2[k:] *= 5.0  # change the future
    f2 = ewma_filter(r2, lam=0.94)
    assert np.allclose(f.sigma[: k + 1], f2.sigma[: k + 1])
    assert f.sigma_next ** 2 == pytest.approx(0.94 * f.sigma[-1] ** 2 + 0.06 * r[-1] ** 2)


def test_filter_dispatch(rng):
    r = rng.standard_normal(300) * 0.01
    assert vol_filter(r, "none").resid == pytest.approx(r)
    assert vol_filter(r, "garch").model == "garch" and vol_filter(r, "ar1_garch").model == "ar1_garch"
    with pytest.raises(ValueError):
        vol_filter(r, "sv")


def test_conditional_evt_scales_with_volatility_and_uses_the_mean_forecast():
    rng = np.random.default_rng(9)
    nu = 5
    r, sig, _ = simulate_garch(5000, 2e-6, 0.08, 0.90, nu, rng, phi1=0.2)
    cond = fit_conditional_evt(r)  # default: AR(1)-GARCH(1,1), Gaussian QML, as in McNeil & Frey
    assert cond.filt.model == "ar1_garch"
    q = 0.99
    assert cond.var(q) == pytest.approx(-cond.filt.mu_next + cond.filt.sigma_next * cond.tail.var(q))
    assert cond.es(q) > cond.var(q)
    # residual quantile should be close to the standardised t quantile
    z_q = stats.t.ppf(q, nu) * np.sqrt((nu - 2) / nu)
    assert cond.tail.var(q) == pytest.approx(z_q, rel=0.12)
    assert cond.var(q, sigma=2 * cond.filt.sigma_next) > 1.9 * cond.var(q)
    old = fit_conditional_evt(r, vol_model="garch")  # the version-1 filter still runs
    assert old.filt.model == "garch" and old.var(q) > 0
