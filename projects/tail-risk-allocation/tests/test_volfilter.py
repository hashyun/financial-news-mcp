import numpy as np
import pytest
from scipy import stats

from tail_risk_allocation.conditional import fit_conditional_evt
from tail_risk_allocation.volfilter import ewma_filter, fit_garch11, garch_filter, vol_filter


def simulate_garch(n, omega, alpha, beta, nu, rng):
    z = stats.t.rvs(nu, size=n, random_state=rng) * np.sqrt((nu - 2) / nu)
    r = np.empty(n)
    sig = np.empty(n + 1)
    sig[0] = np.sqrt(omega / (1 - alpha - beta))
    for t in range(n):
        r[t] = sig[t] * z[t]
        sig[t + 1] = np.sqrt(omega + alpha * r[t] ** 2 + beta * sig[t] ** 2)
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
    with pytest.raises(ValueError):
        vol_filter(r, "sv")


def test_conditional_evt_scales_with_volatility():
    rng = np.random.default_rng(9)
    nu = 5
    r, sig, _ = simulate_garch(5000, 2e-6, 0.08, 0.90, nu, rng)
    cond = fit_conditional_evt(r, vol_model="garch")
    q = 0.99
    assert cond.var(q) == pytest.approx(-cond.filt.mu + cond.filt.sigma_next * cond.tail.var(q))
    assert cond.es(q) > cond.var(q)
    # residual quantile should be close to the standardised t quantile
    z_q = stats.t.ppf(q, nu) * np.sqrt((nu - 2) / nu)
    assert cond.tail.var(q) == pytest.approx(z_q, rel=0.12)
    assert cond.var(q, sigma=2 * cond.filt.sigma_next) > 1.9 * cond.var(q)
