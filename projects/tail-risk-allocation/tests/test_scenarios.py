import numpy as np
import pytest

from tail_risk_allocation.scenarios import filter_panel, fit_margin, simulate_scenarios

ASSETS = ["KR_EQ", "US_EQ", "KR_BOND", "US_BOND", "GOLD"]


@pytest.fixture(scope="module")
def panel(market):
    return filter_panel(market.returns[ASSETS], model="ewma")


def test_margin_quantile_function(rng):
    z = rng.standard_t(4, size=3000)
    m = fit_margin(z)
    u = np.linspace(0.001, 0.999, 500)
    q = m.ppf(u)
    assert np.all(np.diff(q) >= -1e-9)
    assert np.quantile(z, 0.5) == pytest.approx(m.ppf(np.array([0.5]))[0], abs=0.05)
    assert np.quantile(z, 0.99) == pytest.approx(m.ppf(np.array([0.99]))[0], rel=0.15)
    # the GPD tail extrapolates beyond the sample
    assert m.ppf(np.array([1 - 1e-7]))[0] > z.max()
    assert m.ppf(np.array([1e-7]))[0] < z.min()
    assert fit_margin(z[:100]).lower is None  # too few exceedances: stays empirical


def test_scenarios_shape_and_seed(panel, regimes):
    a = simulate_scenarios(panel, regimes.labels, "stress", n_sims=2000, seed=5)
    b = simulate_scenarios(panel, regimes.labels, "stress", n_sims=2000, seed=5)
    c = simulate_scenarios(panel, regimes.labels, "stress", n_sims=2000, seed=6)
    assert a.returns.shape == (2000, len(ASSETS)) and a.assets == ASSETS
    assert np.array_equal(a.returns, b.returns) and not np.array_equal(a.returns, c.returns)
    assert np.all(a.returns > -1.0)
    assert not a.pooled_fallback


def test_scenarios_keep_dependence_and_scale(panel, regimes):
    sc = simulate_scenarios(panel, regimes.labels, "calm", n_sims=20000, seed=1)
    mask = (regimes.labels.reindex(panel.resid.index) == "calm").to_numpy()
    hist = panel.resid.to_numpy()[mask]
    rho_hist = np.corrcoef(hist.T)
    rho_sim = np.corrcoef(sc.returns.T)
    assert np.max(np.abs(rho_hist - rho_sim)) < 0.08
    # standard deviation is about (regime volatility level) x (residual sd)
    expected = sc.sigma.to_numpy() * hist.std(axis=0)
    assert np.allclose(sc.returns.std(axis=0), expected, rtol=0.15)


def test_stress_scenarios_are_riskier_than_calm(panel, regimes):
    w = np.full(len(ASSETS), 0.2)
    calm = simulate_scenarios(panel, regimes.labels, "calm", n_sims=8000, seed=1)
    stress = simulate_scenarios(panel, regimes.labels, "stress", n_sims=8000, seed=1)
    q = lambda sc: np.quantile(-(sc.returns @ w), 0.99)  # noqa: E731
    assert q(stress) > q(calm)


def test_current_vol_mode_and_fallback(panel, regimes):
    cur = simulate_scenarios(panel, regimes.labels, regimes.current, n_sims=500, vol_mode="current", seed=1)
    assert np.allclose(cur.sigma.to_numpy(), panel.sigma_next.to_numpy())
    tiny = simulate_scenarios(panel, regimes.labels, "stress", n_sims=500, min_pool=10**6, seed=1)
    assert tiny.pooled_fallback and tiny.n_pool == len(panel.resid)
    with pytest.raises(ValueError):
        simulate_scenarios(panel, regimes.labels, "calm", n_sims=10, vol_mode="x")
