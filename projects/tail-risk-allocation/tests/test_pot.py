import numpy as np
import pytest
from scipy import integrate, stats

from tail_risk_allocation.decluster import extremal_index_runs, runs_decluster
from tail_risk_allocation.gpd import gpd_ppf, gpd_rvs
from tail_risk_allocation.pot import (bootstrap_tail_ci, es_ci_profile, fit_pot, gpd_es, gpd_var,
                                      var_ci_profile, xi_ci_profile)


@pytest.mark.parametrize("xi", [-0.2, 0.0, 0.3])
def test_var_es_formulas_reproduce_exact_gpd(xi):
    # If X ~ GPD(xi, beta), excesses over u are GPD(xi, beta + xi u) and P(X > u) = zeta.
    beta, zeta, q = 1.5, 0.1, 0.99
    u = float(gpd_ppf(1 - zeta, xi, beta))
    beta_u = beta + xi * u
    var_true = float(gpd_ppf(q, xi, beta))
    es_true = integrate.quad(lambda p: gpd_ppf(p, xi, beta), q, 1)[0] / (1 - q)
    assert gpd_var(q, u, xi, beta_u, zeta) == pytest.approx(var_true, rel=1e-10)
    assert gpd_es(q, u, xi, beta_u, zeta) == pytest.approx(es_true, rel=1e-6)
    assert gpd_es(q, u, xi, beta_u, zeta) == pytest.approx((var_true + beta) / (1 - xi), rel=1e-10)


def test_es_infinite_when_shape_at_least_one():
    assert np.isinf(gpd_es(0.99, 1.0, 1.0, 1.0, 0.1))


def test_student_t_var_es_against_closed_form(rng):
    nu, q = 4, 0.99
    x = stats.t.rvs(nu, size=120000, random_state=rng)
    fit = fit_pot(x, quantile=0.97)
    t_q = stats.t.ppf(q, nu)
    es_true = stats.t.pdf(t_q, nu) / (1 - q) * (nu + t_q**2) / (nu - 1)  # ES of Student-t: McNeil et al. 2005, Section 2.2.4
    assert fit.var(q) == pytest.approx(t_q, rel=0.04)
    assert fit.es(q) == pytest.approx(es_true, rel=0.07)


def test_var_below_threshold_level_raises(rng):
    fit = fit_pot(gpd_rvs(0.1, 1.0, 1000, rng), quantile=0.9)
    with pytest.raises(ValueError):
        fit.var(0.8)
    assert fit.sf(fit.var(0.99)) == pytest.approx(0.01, rel=1e-8)


def test_profile_intervals_bracket_estimate_and_cover_loosely():
    rng = np.random.default_rng(7)
    xi, beta, q = 0.2, 1.0, 0.99
    var_true = float(gpd_ppf(q, xi, beta))
    es_true = (var_true + beta) / (1 - xi)
    hit_var = hit_es = hit_xi = 0
    reps = 50
    for _ in range(reps):
        fit = fit_pot(gpd_rvs(xi, beta, 1500, rng), quantile=0.9)
        lo, hi = var_ci_profile(fit, q)
        assert lo < fit.var(q) < hi
        hit_var += lo <= var_true <= hi
        lo, hi = es_ci_profile(fit, q)
        assert lo < fit.es(q) < hi
        hit_es += lo <= es_true <= hi
        lo, hi = xi_ci_profile(fit)
        hit_xi += lo <= xi <= hi
    # nominal 95%; loose lower bounds allow for 50 replications and the fixed exceedance rate
    assert hit_var / reps >= 0.80
    assert hit_es / reps >= 0.80
    assert hit_xi / reps >= 0.84


def test_profile_interval_is_asymmetric_for_heavy_tail(rng):
    fit = fit_pot(gpd_rvs(0.4, 1.0, 2000, rng), quantile=0.9)
    lo, hi = es_ci_profile(fit, 0.995)
    assert hi - fit.es(0.995) > fit.es(0.995) - lo


def test_bootstrap_interval(rng):
    x = gpd_rvs(0.2, 1.0, 2000, rng)
    out = bootstrap_tail_ci(x, levels=(0.99,), quantile=0.9, n_boot=120, seed=1)
    est, lo, hi = out["var_0.99"]
    assert lo < est < hi
    fit = fit_pot(x, quantile=0.9)
    p_lo, p_hi = var_ci_profile(fit, 0.99)
    assert (hi - lo) == pytest.approx(p_hi - p_lo, rel=0.6)
    blocked = bootstrap_tail_ci(x, levels=(0.99,), quantile=0.9, n_boot=40, block=10, seed=1)
    assert blocked["xi"][1] < blocked["xi"][0] < blocked["xi"][2]


def test_runs_declustering():
    x = np.zeros(30)
    x[[3, 4, 5]] = [2.0, 5.0, 3.0]   # one cluster
    x[[10, 12]] = [4.0, 6.0]          # one cluster with runs=2, two with runs=1
    x[20] = 7.0
    idx, peaks = runs_decluster(x, 1.0, runs=2)
    assert list(idx) == [4, 12, 20] and list(peaks) == [5.0, 6.0, 7.0]
    idx1, _ = runs_decluster(x, 1.0, runs=1)
    assert list(idx1) == [4, 10, 12, 20]
    assert extremal_index_runs(x, 1.0, runs=2) == pytest.approx(3 / 6)
    assert len(runs_decluster(x, 1.0, runs=0)[0]) == 6


def test_declustered_fit_keeps_marginal_exceedance_rate(rng):
    x = stats.t.rvs(4, size=5000, random_state=rng)
    x = np.maximum(x, np.roll(x, 1))  # moving maximum -> clustered extremes
    plain = fit_pot(x, quantile=0.95)
    decl = fit_pot(x, quantile=0.95, decluster_runs=2)
    assert decl.zeta == plain.zeta
    assert decl.gpd.n < plain.gpd.n
    assert decl.extremal_index < 0.8


def test_gpd_var_below_threshold_is_nan_not_extrapolated():
    """검수 2026-12: zeta < 1-q 이면 임계값 아래로 외삽한 값이 조용히 나오던 결함."""
    import numpy as np
    from tail_risk_allocation.pot import gpd_es, gpd_var
    assert np.isnan(gpd_var(0.99, u=1.0, xi=0.2, beta=0.5, zeta=0.004))
    assert np.isnan(gpd_es(0.99, u=1.0, xi=0.2, beta=0.5, zeta=0.004))
    assert gpd_var(0.99, u=1.0, xi=0.2, beta=0.5, zeta=0.05) > 1.0
