import numpy as np
import pytest

from tail_risk_allocation.scenarios import filter_panel, fit_margin, simulate_scenarios

ASSETS = ["KR_EQ", "US_EQ", "KR_BOND", "US_BOND", "CREDIT", "GOLD"]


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
    w = np.full(len(ASSETS), 1.0 / len(ASSETS))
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


def test_t_copula_engine(panel, regimes):
    a = simulate_scenarios(panel, regimes.labels, "stress", n_sims=6000, seed=5, engine="t_copula")
    b = simulate_scenarios(panel, regimes.labels, "stress", n_sims=6000, seed=5, engine="t_copula")
    assert a.engine == "t_copula" and a.copula is not None and np.array_equal(a.returns, b.returns)
    assert a.returns.shape == (6000, len(ASSETS)) and np.all(a.returns > -1.0)
    mask = (regimes.labels.reindex(panel.resid.index) == "stress").to_numpy()
    hist = panel.resid.to_numpy()[mask]
    assert np.max(np.abs(np.corrcoef(hist.T) - np.corrcoef(a.returns.T))) < 0.15
    # same margins as the historical engine: stand-alone quantiles agree, joint behaviour may not
    fhs = simulate_scenarios(panel, regimes.labels, "stress", n_sims=6000, seed=5)
    for j in range(len(ASSETS)):
        assert np.quantile(a.returns[:, j], 0.02) == pytest.approx(np.quantile(fhs.returns[:, j], 0.02), rel=0.2)
    assert fhs.engine == "fhs" and fhs.copula is None
    # degrees of freedom are regime-specific: heavier joint tails in stress than in calm
    calm = simulate_scenarios(panel, regimes.labels, "calm", n_sims=500, seed=5, engine="t_copula")
    assert a.copula.nu < calm.copula.nu
    # a copula fitted elsewhere can be passed in, and two-day dependence estimation runs
    reuse = simulate_scenarios(panel, regimes.labels, "stress", n_sims=500, seed=1, engine="t_copula", copula=a.copula)
    assert reuse.copula is a.copula
    two = simulate_scenarios(panel, regimes.labels, "stress", n_sims=500, seed=1, engine="t_copula", dependence_days=2)
    assert two.copula.nu > 2.0
    with pytest.raises(ValueError):
        simulate_scenarios(panel, regimes.labels, "calm", n_sims=10, engine="vine")


def test_pool_rows_resample_the_regime_days(panel, regimes):
    mask = (regimes.labels.reindex(panel.resid.index) == "calm").to_numpy()
    n_pool = int(mask.sum())
    rows = np.zeros(n_pool, dtype=int)  # degenerate resample: one day repeated
    sc = simulate_scenarios(panel, regimes.labels, "calm", n_sims=300, seed=2, pool_rows=rows)
    assert sc.n_pool == n_pool
    spread = sc.returns.std(axis=0) / simulate_scenarios(panel, regimes.labels, "calm", n_sims=300, seed=2).returns.std(axis=0)
    assert np.all(spread < 0.5)  # a single day cannot reproduce the regime's dispersion
