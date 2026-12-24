import numpy as np
import pytest

from tail_risk_allocation.gpd import gpd_logpdf, gpd_rvs, gpd_scores
from tail_risk_allocation.threshold import (_piecewise_logpdf, _piecewise_scores, forward_stop,
                                            gof_threshold_table, mean_residual_life, multiple_threshold_test,
                                            parameter_stability, select_threshold, stability_screen,
                                            strong_stop)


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


def test_forward_stop_arithmetic():
    # running mean of -log(1 - p): 0.0101, 0.0152, 0.25 -> the largest k with mean <= 0.05 is 2
    p = np.array([0.01, 0.02, 0.5, 0.9])
    assert forward_stop(p, 0.05) == 2
    assert forward_stop(np.array([0.9, 0.8]), 0.05) == 0
    assert forward_stop(np.array([]), 0.05) == 0
    # a large early p-value does not protect it if later ones pull the running mean down
    late = np.array([0.5] + [1e-6] * 30)
    assert forward_stop(late, 0.05) == 31
    assert forward_stop(np.array([1.0, 1.0]), 0.05) == 0  # p = 1 must not overflow
    assert strong_stop(np.array([1e-12, 0.9, 0.9]), 0.05) == 1
    assert strong_stop(np.array([0.9, 0.9, 0.9]), 0.05) == 0 and strong_stop(np.array([]), 0.05) == 0


def test_stopping_rules_control_their_error_rates_for_independent_pvalues():
    # 6 false nulls (tiny p) followed by 14 true nulls (uniform p), independent
    rng = np.random.default_rng(0)
    reps, k0, m, alpha = 4000, 6, 20, 0.10
    p = np.concatenate([rng.uniform(0.0, 1e-4, size=(reps, k0)), rng.uniform(size=(reps, m - k0))], axis=1)
    k_f = np.array([forward_stop(row, alpha) for row in p])
    k_s = np.array([strong_stop(row, alpha) for row in p])
    fdp = np.maximum(k_f - k0, 0) / np.maximum(k_f, 1)
    assert fdp.mean() <= alpha + 0.01            # ForwardStop: false discovery rate
    assert np.mean(k_s > k0) <= alpha + 0.01     # StrongStop: family-wise error rate
    assert np.mean(k_f >= k0) > 0.99             # and the false nulls are found
    # global null: any rejection is false
    p0 = rng.uniform(size=(reps, m))
    assert np.mean([forward_stop(row, alpha) > 0 for row in p0]) <= alpha + 0.02
    assert np.mean([strong_stop(row, alpha) > 0 for row in p0]) <= alpha + 0.02


def test_gof_table_and_default_selection_keep_a_valid_lowest_threshold():
    rng = np.random.default_rng(2)
    tab = gof_threshold_table(gpd_rvs(0.2, 1.0, 1500, rng), n_boot=99, seed=1)
    assert {"quantile", "threshold", "n_exc", "xi", "ad", "cvm", "p_ad", "p_cvm"} <= set(tab.columns)
    assert tab["p_ad"].between(0.0, 1.0).all() and len(tab) == 14  # the 97.5% candidate leaves < 40
    picks = [select_threshold(gpd_rvs(0.2, 1.0, 1500, rng), n_boot=99, seed=i) for i in range(12)]
    assert all(c.method == "forward_stop" for c in picks)
    assert np.mean([c.n_rejected == 0 for c in picks]) >= 0.7  # nominal miss rate is alpha = 0.10
    # nested p-values move together, so an unlucky sample can fail everywhere; it must be rare
    assert sum(c.all_rejected for c in picks) <= 1
    assert picks[0].alpha == 0.10 and "rejected" in picks[0].table.columns


def test_selection_moves_above_planted_change_point():
    # uniform body below 1, GPD tail above the 88% point: lower thresholds mix the two
    rng = np.random.default_rng(5)
    for i in range(3):
        n = 5000
        x = np.where(rng.uniform(size=n) < 0.88, rng.uniform(0, 1, size=n), 1 + gpd_rvs(0.4, 0.5, n, rng))
        choice = select_threshold(x, n_boot=99, seed=i)
        assert 0.86 <= choice.quantile <= 0.95 and choice.n_rejected >= 5
        assert choice.table["rejected"].sum() == choice.n_rejected


def test_all_candidates_rejected_is_reported_not_hidden(rng):
    x = np.round(rng.exponential(1.0, size=4000), 1)  # heavy rounding: no GPD fits the ties
    choice = select_threshold(x, n_boot=99)
    assert choice.all_rejected and choice.note and choice.n_rejected == len(choice.table)
    assert choice.quantile == pytest.approx(0.90)  # falls back to the fixed quantile, does not climb
    strong = select_threshold(x, method="strong_stop", n_boot=99)
    assert strong.method == "strong_stop" and strong.n_rejected >= 1


def test_version1_heuristic_is_kept_as_a_named_diagnostic(rng):
    x = gpd_rvs(0.2, 1.0, 3000, rng)
    old = select_threshold(x, method="stability")  # the old config value still runs
    assert old.method == "stability-heuristic" and "not error-controlled" in old.note
    screen = stability_screen(parameter_stability(x))
    assert {"max_z", "accepted"} <= set(screen.columns) and bool(screen["accepted"].iloc[-1])
    assert select_threshold(x, method="gof", n_boot=49).method == "forward_stop"  # alias


def test_quantile_method_and_bad_arguments(rng):
    x = rng.standard_normal(2000)
    choice = select_threshold(x, method="quantile", quantile=0.9)
    assert choice.n_exc == 200 and choice.method == "quantile"
    with pytest.raises(ValueError):
        select_threshold(x, method="eyeball")
    with pytest.raises(ValueError):
        select_threshold(x, statistic="ks")
    short = select_threshold(x[:150], min_exceedances=100, n_boot=49)
    assert short.method == "quantile-fallback"


def test_piecewise_shape_model_is_a_proper_density_that_nests_the_gpd(rng):
    y = gpd_rvs(0.2, 1.3, 400, rng)
    cuts = np.array([0.0, 0.5, 1.2, 3.0])
    seg = np.searchsorted(cuts, y, side="left") - 1
    # equal shapes: exactly the GPD
    assert np.allclose(_piecewise_logpdf(np.log(1.3), np.full(4, 0.2), y, cuts, seg), gpd_logpdf(y, 0.2, 1.3))
    # unequal shapes: still integrates to one, and is continuous at the cut points
    xi = np.array([0.4, -0.1, 0.3, 0.1])
    grid = np.linspace(1e-9, 3000.0, 3_000_001)
    dens = np.exp(_piecewise_logpdf(np.log(1.3), xi, grid, cuts, np.searchsorted(cuts, grid, side="left") - 1))
    assert np.trapezoid(dens, grid) == pytest.approx(1.0, abs=2e-3)
    for c in cuts[1:]:
        pts = np.array([c - 1e-7, c + 1e-7])
        vals = _piecewise_logpdf(np.log(1.3), xi, pts, cuts, np.searchsorted(cuts, pts, side="left") - 1)
        assert vals[0] == pytest.approx(vals[1], abs=1e-5)
    # scores at the null: the scale score and the summed shape scores are those of the GPD
    sc = _piecewise_scores(np.log(1.3), 0.2, y, cuts)
    g = gpd_scores(y, 0.2, 1.3)
    assert np.allclose(sc[:, 0], 1.3 * g[:, 1], atol=1e-6) and np.allclose(sc[:, 1:].sum(axis=1), g[:, 0], atol=1e-6)
    assert np.all(np.isinf(_piecewise_logpdf(np.log(1.3), np.array([-0.5, -0.5, -0.5, -0.5]), np.array([50.0]),
                                             cuts, np.array([3]))))


def test_multiple_threshold_score_test_size_and_power():
    rng = np.random.default_rng(4)
    p = np.array([multiple_threshold_test(gpd_rvs(0.2, 1.0, 2500, rng), n_info=4000, seed=i)["p_nc"].to_numpy()
                  for i in range(30)])
    assert np.nanmean(p <= 0.05) <= 0.10           # nominal 5% under an exact GPD
    assert 0.3 < np.nanmean(p) < 0.7
    # spliced sample: uniform body below 1, GPD above the 88% point
    n = 6000
    x = np.where(rng.uniform(size=n) < 0.88, rng.uniform(0, 1, size=n), 1 + gpd_rvs(0.4, 0.5, n, rng))
    tab = multiple_threshold_test(x)
    assert list(tab.columns) == ["quantile", "threshold", "n_exc", "score_stat", "df", "p_nc"]
    assert len(tab) == 14 and tab["df"].iloc[0] == 14 and tab["df"].iloc[-1] == 1
    assert tab["p_nc"].iloc[0] < 1e-4 and tab.loc[tab["quantile"] >= 0.90, "p_nc"].min() > 0.005
    choice = select_threshold(x, statistic="nc", n_boot=49)
    assert 0.86 <= choice.quantile <= 0.95 and "p_nc" in choice.table.columns
    assert select_threshold(x, n_boot=49).table["p_nc"].iloc[-1] == 1.0  # nothing above the top candidate
