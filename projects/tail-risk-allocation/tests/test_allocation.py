import numpy as np
import pytest

from tail_risk_allocation import allocation as al


@pytest.fixture(scope="module")
def scen():
    rng = np.random.default_rng(8)
    n, d = 4000, 4
    corr = np.array([[1, 0.7, -0.2, 0.1], [0.7, 1, -0.1, 0.1], [-0.2, -0.1, 1, 0.2], [0.1, 0.1, 0.2, 1.0]])
    z = rng.standard_normal((n, d)) @ np.linalg.cholesky(corr).T
    z *= np.sqrt(4 / rng.chisquare(4, size=n))[:, None]
    return z * np.array([0.012, 0.010, 0.003, 0.008])


def test_es_matches_manual_tail_average(scen):
    w = np.array([0.4, 0.3, 0.2, 0.1])
    q = 0.975  # 4000 * 0.025 = 100 scenarios exactly
    losses = np.sort(-(scen @ w))[::-1]
    var, es = al.portfolio_var_es(scen, w, q)
    assert es == pytest.approx(losses[:100].mean())
    assert var == pytest.approx(losses[99])
    # non-integer tail mass: Acerbi-Tasche weighting of the boundary scenario
    q2 = 1 - 100.5 / 4000
    _, es2 = al.portfolio_var_es(scen, w, q2)
    assert es2 == pytest.approx((losses[:100].sum() + 0.5 * losses[100]) / 100.5)
    # equals the Rockafellar-Uryasev minimum
    a = losses[100]
    assert es2 == pytest.approx(a + np.mean(np.maximum(losses - a, 0)) / (1 - q2))


@pytest.mark.parametrize("q", [0.95, 0.975, 0.99, 0.9913])
def test_es_contributions_add_up(scen, q):
    w = np.array([0.1, 0.5, 0.15, 0.25])
    rc = al.es_contributions(scen, w, q)
    assert rc.sum() == pytest.approx(al.portfolio_var_es(scen, w, q)[1], rel=1e-12)


def test_es_contribution_is_the_derivative(scen):
    w = np.array([0.25, 0.25, 0.25, 0.25])
    q = 0.95
    rc = al.es_contributions(scen, w, q)
    h = 1e-4
    for i in range(4):
        up = w.copy()
        up[i] += h
        d = (al.portfolio_var_es(scen, up, q)[1] - al.portfolio_var_es(scen, w, q)[1]) / h
        assert w[i] * d == pytest.approx(rc[i], rel=0.05, abs=1e-6)


def test_vol_contributions_and_erc(scen):
    cov = np.cov(scen.T)
    w = al.erc_vol(cov)
    assert w.sum() == pytest.approx(1.0) and (w > 0).all()
    rc = al.vol_contributions(cov, w)
    assert rc.sum() == pytest.approx(np.sqrt(w @ cov @ w))
    assert np.allclose(rc / rc.sum(), 0.25, atol=1e-4)
    b = np.array([0.4, 0.3, 0.2, 0.1])
    wb = al.erc_vol(cov, b)
    rcb = al.vol_contributions(cov, wb)
    assert np.allclose(rcb / rcb.sum(), b, atol=1e-4)


def test_tail_risk_budget_equalises_es_contributions(scen):
    q = 0.975
    w = al.tail_risk_budget(scen, q)
    assert w.sum() == pytest.approx(1.0) and (w > 0).all()
    rc = al.es_contributions(scen, w, q)
    assert np.allclose(rc / rc.sum(), 0.25, atol=0.01)
    # the low-risk asset gets the largest weight
    assert np.argmax(w) == 2
    b = np.array([0.5, 0.2, 0.2, 0.1])
    wb = al.tail_risk_budget(scen, q, b)
    rcb = al.es_contributions(scen, wb, q)
    assert np.allclose(rcb / rcb.sum(), b, atol=0.01)
    with pytest.raises(ValueError):
        al.tail_risk_budget(scen, q, np.array([1.0, 0.0, 0.0, 0.0]))


def test_min_cvar_constraints_and_optimality(scen):
    q = 0.975
    w, cvar = al.min_cvar(scen, q, lower=0.05, upper=0.5, max_scenarios=None)
    assert w.sum() == pytest.approx(1.0)
    assert (w >= 0.05 - 1e-9).all() and (w <= 0.5 + 1e-9).all()
    es = al.portfolio_var_es(scen, w, q)[1]
    assert es == pytest.approx(cvar, rel=1e-6)
    cov = np.cov(scen.T)
    baselines = {
        "equal": al.equal_weight(4),
        "60_40": al.sixty_forty(["equity", "equity", "bond", "alt"]),
        "erc": al.erc_vol(cov),
        "trb": al.tail_risk_budget(scen, q),
    }
    for name, wb in baselines.items():
        if (wb >= 0.05 - 1e-9).all() and (wb <= 0.5 + 1e-9).all():
            assert es <= al.portfolio_var_es(scen, wb, q)[1] + 1e-10, name
    # also against random feasible portfolios
    rng = np.random.default_rng(0)
    for _ in range(200):
        x = np.clip(rng.dirichlet(np.ones(4)), 0.05, 0.5)
        x /= x.sum()
        if (x >= 0.05).all() and (x <= 0.5).all():
            assert es <= al.portfolio_var_es(scen, x, q)[1] + 1e-10


def test_min_cvar_unbounded_beats_every_baseline(scen):
    q = 0.95
    w, _ = al.min_cvar(scen, q, max_scenarios=None)
    es = al.portfolio_var_es(scen, w, q)[1]
    for wb in (al.equal_weight(4), al.erc_vol(np.cov(scen.T)), al.tail_risk_budget(scen, q), np.eye(4)[2]):
        assert es <= al.portfolio_var_es(scen, wb, q)[1] + 1e-10


def test_min_cvar_target_return_and_bad_bounds(scen):
    mu = scen.mean(axis=0)
    target = float(np.sort(mu)[-2])
    w, _ = al.min_cvar(scen, 0.95, target_return=target, max_scenarios=None)
    assert mu @ w >= target - 1e-9
    with pytest.raises(ValueError):
        al.min_cvar(scen, 0.95, upper=0.2)  # 4 assets x 20% < 100%


def test_baselines_and_table(scen):
    w6040 = al.sixty_forty(["equity", "equity", "bond", "bond", "alt"])
    assert np.allclose(w6040, [0.3, 0.3, 0.2, 0.2, 0.0])
    with pytest.raises(ValueError):
        al.sixty_forty(["equity", "alt"])
    tab = al.weights_table(scen, {"equal": al.equal_weight(4)}, ["a", "b", "c", "d"], 0.975)
    assert tab.loc["equal", ["a", "b", "c", "d"]].sum() == pytest.approx(1.0)
    assert tab.loc["equal", "ES"] > tab.loc["equal", "VaR"] > 0
