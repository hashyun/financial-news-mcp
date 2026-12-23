import numpy as np

from tail_risk_allocation.gpd import gpd_rvs
from tail_risk_allocation.threshold import mean_residual_life, parameter_stability, select_threshold


def test_mean_residual_life_of_exponential_is_flat(rng):
    x = rng.exponential(2.0, size=40000)
    mrl = mean_residual_life(x, thresholds=np.array([0.5, 1.0, 2.0, 4.0]))
    assert np.allclose(mrl["mean_excess"], 2.0, rtol=0.08)
    assert (mrl["lower"] < mrl["mean_excess"]).all() and (mrl["mean_excess"] < mrl["upper"]).all()


def test_mean_residual_life_slope_for_gpd(rng):
    # e(u) = (beta + xi u) / (1 - xi) for a GPD
    xi, beta = 0.25, 1.0
    x = gpd_rvs(xi, beta, 200000, rng)
    mrl = mean_residual_life(x, thresholds=np.array([0.0, 1.0, 2.0]))
    expected = (beta + xi * mrl["threshold"]) / (1 - xi)
    assert np.allclose(mrl["mean_excess"], expected, rtol=0.05)


def test_parameter_stability_is_flat_for_gpd(rng):
    x = gpd_rvs(0.2, 1.0, 20000, rng)
    tab = parameter_stability(x)
    assert (np.abs(tab["xi"] - 0.2) < 4 * tab["xi_se"]).all()
    assert (np.abs(tab["mod_scale"] - 1.0) < 4 * tab["mod_scale_se"]).all()
    assert tab["n_exc"].is_monotonic_decreasing


def test_stability_rule_keeps_lowest_threshold_for_exact_gpd():
    rng = np.random.default_rng(2)
    picks = [select_threshold(gpd_rvs(0.2, 1.0, 3000, rng)).quantile for _ in range(40)]
    assert np.mean(np.array(picks) <= 0.80 + 1e-9) >= 0.65


def test_stability_rule_moves_above_planted_change_point():
    # uniform body below 1, GPD tail above the 88% point: lower thresholds mix the two
    rng = np.random.default_rng(5)
    picks = []
    for _ in range(10):
        n = 6000
        x = np.where(rng.uniform(size=n) < 0.88, rng.uniform(0, 1, size=n), 1 + gpd_rvs(0.4, 0.5, n, rng))
        picks.append(select_threshold(x).quantile)
    assert min(picks) >= 0.86


def test_quantile_method(rng):
    x = rng.standard_normal(2000)
    choice = select_threshold(x, method="quantile", quantile=0.9)
    assert choice.n_exc == 200 and choice.method == "quantile"
