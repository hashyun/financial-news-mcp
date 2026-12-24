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


@pytest.fixture(scope="module")
def big():
    rng = np.random.default_rng(18)
    n, d = 12000, 5
    corr = np.array([[1, 0.7, -0.2, 0.1, 0.0], [0.7, 1, -0.1, 0.1, 0.1], [-0.2, -0.1, 1, 0.2, 0.3],
                     [0.1, 0.1, 0.2, 1.0, 0.0], [0.0, 0.1, 0.3, 0.0, 1.0]])
    z = rng.standard_normal((n, d)) @ np.linalg.cholesky(corr).T
    z *= np.sqrt(4 / rng.chisquare(4, size=n))[:, None]
    return z * np.array([0.012, 0.010, 0.003, 0.008, 0.004])


def test_cutting_plane_uses_every_scenario_and_matches_the_full_lp(big):
    q = 0.975
    w_cut, es_cut = al.min_cvar(big, q, 0.0, 0.4)  # default method
    w_lp, es_lp = al.min_cvar(big, q, 0.0, 0.4, method="lp")
    assert es_cut == pytest.approx(es_lp, rel=1e-5) and np.allclose(w_cut, w_lp, atol=3e-3)
    assert es_cut == pytest.approx(al.portfolio_var_es(big, w_cut, q)[1])
    # the version-1 shortcut (random subsample) is not optimal on the full set
    w_sub, _ = al.min_cvar(big, q, 0.0, 0.4, max_scenarios=3000, seed=1)
    assert al.portfolio_var_es(big, w_sub, q)[1] >= es_cut - 1e-12
    with pytest.raises(ValueError):
        al.min_cvar(big, q, method="simplex")
    with pytest.raises(ValueError):
        al.min_cvar(big, q, method="lp", min_effective_assets=3.0)


def test_diversified_min_cvar_is_interior_feasible_and_optimal(big):
    q = 0.975
    w_free, es_free = al.min_cvar(big, q)
    w, es = al.min_cvar(big, q, min_effective_assets=4.0)
    assert al.effective_assets(w) >= 4.0 - 1e-4 and al.effective_assets(w_free) < 4.0
    assert w.sum() == pytest.approx(1.0) and (w > 0.01).all()  # interior: no weight pinned at a bound
    assert es >= es_free - 1e-12
    rng = np.random.default_rng(0)
    for _ in range(1500):
        x = rng.dirichlet(np.full(5, 3.0))
        if al.effective_assets(x) >= 4.0:
            assert es <= al.portfolio_var_es(big, x, q)[1] + 1e-9
    assert al.effective_assets(np.full(5, 0.2)) == pytest.approx(5.0)
    assert al.effective_assets(np.array([1.0, 0, 0, 0, 0])) == pytest.approx(1.0)
    w_eq, _ = al.min_cvar(big, q, min_effective_assets=5.0)
    assert np.allclose(w_eq, 0.2, atol=2e-3)  # the tightest constraint leaves only equal weights
    with pytest.raises(ValueError):
        al.min_cvar(big, q, min_effective_assets=6.0)


def test_turnover_constraint_penalty_and_update_rule(big):
    q = 0.975
    prev = np.full(5, 0.2)
    w_free, es_free = al.min_cvar(big, q)
    full = al.turnover(w_free, prev)
    w_cap, es_cap = al.min_cvar(big, q, w_prev=prev, max_turnover=0.3)
    assert al.turnover(w_cap, prev) <= 0.3 + 1e-6 and es_free <= es_cap <= al.portfolio_var_es(big, prev, q)[1]
    w_pen, es_pen = al.min_cvar(big, q, w_prev=prev, turnover_penalty=0.002)
    assert al.turnover(w_pen, prev) < full and es_pen >= es_free - 1e-12
    w_huge, _ = al.min_cvar(big, q, w_prev=prev, turnover_penalty=10.0)
    assert np.allclose(w_huge, prev, atol=1e-6)  # trading never pays
    # partial-adjustment rule
    new, info = al.turnover_update(prev, w_free, band=0.02, max_turnover=0.20)
    assert info["traded"] and info["turnover_used"] == pytest.approx(0.20) and al.turnover(new, prev) == pytest.approx(0.20)
    assert new.sum() == pytest.approx(1.0) and np.all(new >= 0)
    assert np.allclose((new - prev) / (w_free - prev), info["eta"])  # moves along the straight line
    stay, info0 = al.turnover_update(prev, prev + np.array([0.004, -0.004, 0, 0, 0]), band=0.02)
    assert not info0["traded"] and np.array_equal(stay, prev)
    allway, info1 = al.turnover_update(prev, w_free, band=0.0, max_turnover=None)
    assert np.allclose(allway, w_free) and info1["eta"] == 1.0


def test_tail_budget_equals_vol_erc_for_elliptical_scenarios_only(big):
    q = 0.975
    names = list("abcde")
    ell = al.tail_vs_vol(big, names, q)  # multivariate t: elliptical
    assert np.abs(ell["diff"]).max() < 0.012
    assert np.allclose(ell["tail_beta"], 1.0, atol=0.12) and np.allclose(ell["es_share_at_erc"], 0.2, atol=0.03)
    assert ell["w_trb"].sum() == pytest.approx(1.0) and ell["w_erc"].sum() == pytest.approx(1.0)
    # give one low-volatility asset a crash component shared with the first asset
    rng = np.random.default_rng(3)
    skew = big.copy()
    crash = rng.uniform(size=len(skew)) < 0.02
    hit = rng.exponential(1.0, size=len(skew)) * crash
    skew[:, 4] -= 0.012 * hit
    skew[:, 0] -= 0.020 * hit
    tab = al.tail_vs_vol(skew, names, q)
    assert tab.loc["e", "diff"] < -0.03 and tab.loc["e", "tail_beta"] > 1.2      # ERC over-holds it
    assert tab.loc["e", "es_over_vol"] > ell.loc["e", "es_over_vol"] + 0.3
    assert abs(tab.loc["e", "w_trb_twin"] - tab.loc["e", "w_erc"]) < 0.012        # the elliptical twin agrees with ERC
    twin = al.elliptical_twin(skew, n_sims=50000)
    assert twin.shape == (50000, 5) and np.allclose(twin.std(axis=0), skew.std(axis=0), rtol=0.05)
    assert np.allclose(np.corrcoef(twin.T), np.corrcoef(skew.T), atol=0.03)
