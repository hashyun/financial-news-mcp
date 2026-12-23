import numpy as np
import pandas as pd
import pytest

from tail_risk_allocation.gpd import gpd_rvs
from tail_risk_allocation.regimes import (current_run_length, exceedance_rate_test, fit_regime_tails,
                                          lr_test_equal_tails, prepare_uncertainty, quantile_regimes)


def test_quantile_regimes_shares_and_assign():
    idx = pd.bdate_range("2020-01-01", periods=1000)
    cov = pd.Series(np.random.default_rng(0).standard_normal(1000), index=idx)
    reg = quantile_regimes(cov, (0.5, 0.8))
    share = reg.labels.value_counts(normalize=True)
    assert share["calm"] == pytest.approx(0.5, abs=0.01)
    assert share["stress"] == pytest.approx(0.2, abs=0.01)
    assert list(reg.assign(np.array([-10.0, reg.cuts[0] + 1e-9, 10.0]))) == ["calm", "elevated", "stress"]
    fixed = quantile_regimes(cov, names=reg.names, cuts=reg.cuts)
    assert (fixed.labels == reg.labels).all()
    assert reg.current == reg.labels.iloc[-1]


def test_run_length():
    lab = pd.Series(["calm", "stress", "stress", "stress"])
    assert current_run_length(lab) == 3


def test_prepare_uncertainty_uses_only_past_values():
    idx = pd.bdate_range("2021-01-01", periods=300)
    rng = np.random.default_rng(1)
    epu = pd.Series(np.exp(rng.normal(4.6, 0.3, 300)), index=idx)
    base = prepare_uncertainty(epu, idx, smooth_days=21, lag_days=1)
    changed = epu.copy()
    changed.iloc[150:] *= 10.0
    alt = prepare_uncertainty(changed, idx, smooth_days=21, lag_days=1)
    assert np.allclose(base.iloc[:151].dropna(), alt.iloc[:151].dropna())  # day 150 does not see day 150
    assert not np.isclose(base.iloc[151], alt.iloc[151])


def test_prepare_uncertainty_monthly_publication_lag():
    months = pd.date_range("2022-01-01", periods=12, freq="MS")
    epu = pd.Series(np.arange(100.0, 112.0), index=months)
    days = pd.bdate_range("2022-01-03", "2022-12-30")
    out = prepare_uncertainty(epu, days, lag_days=0, log=False)
    assert np.isnan(out.loc["2022-01-14"])           # January's value is not known in January
    assert out.loc["2022-02-15"] == 100.0             # February uses January's value
    assert out.loc["2022-12-15"] == 110.0


def test_lr_test_detects_planted_difference(rng):
    groups = {"calm": gpd_rvs(0.05, 1.0, 250, rng), "stress": gpd_rvs(0.45, 1.6, 150, rng)}
    joint = lr_test_equal_tails(groups, "joint", n_boot=60, seed=1)
    assert joint.df == 2 and joint.pvalue < 0.01 and joint.pvalue_boot < 0.05
    shape = lr_test_equal_tails(groups, "shape")
    assert shape.df == 1 and shape.pvalue < 0.05
    assert shape.stat <= joint.stat + 1e-6  # nested hypotheses


def test_lr_test_size_under_null():
    rng = np.random.default_rng(11)
    rej = 0
    reps = 120
    for _ in range(reps):
        g = {"a": gpd_rvs(0.2, 1.0, 120, rng), "b": gpd_rvs(0.2, 1.0, 80, rng), "c": gpd_rvs(0.2, 1.0, 60, rng)}
        rej += lr_test_equal_tails(g, "joint").pvalue < 0.05
    assert rej / reps < 0.13  # nominal 5%


def test_shape_test_ignores_scale_difference(rng):
    groups = {"a": gpd_rvs(0.2, 1.0, 400, rng), "b": gpd_rvs(0.2, 3.0, 400, rng)}
    assert lr_test_equal_tails(groups, "joint").pvalue < 1e-6
    assert lr_test_equal_tails(groups, "shape").pvalue > 0.01


def test_fit_regime_tails_and_fallback(rng):
    n = 3000
    lab = np.where(np.arange(n) < 2000, "calm", "stress").astype(object)
    x = np.where(lab == "calm", gpd_rvs(0.05, 1.0, n, rng), gpd_rvs(0.35, 2.0, n, rng))
    u = float(np.quantile(x, 0.9))
    tails = fit_regime_tails(x, lab, u, ["calm", "stress"])
    assert tails.by_regime["stress"].zeta > tails.by_regime["calm"].zeta
    assert tails.by_regime["stress"].var(0.99) > tails.by_regime["calm"].var(0.99)
    assert tails.by_regime["calm"].n + tails.by_regime["stress"].n == n
    assert exceedance_rate_test(tails).pvalue < 1e-6
    # a regime with too few exceedances borrows the pooled parameters
    lab2 = lab.copy()
    lab2[:40] = "tiny"
    t2 = fit_regime_tails(x, lab2, u, ["tiny", "calm", "stress"], min_exceedances=25)
    assert t2.by_regime["tiny"].pooled_params
    assert t2.by_regime["tiny"].xi == t2.pooled.xi
    assert "tiny" not in t2.excesses()
    # intervals for the borrowed fit are still well defined
    from tail_risk_allocation.pot import es_ci_profile, var_ci_profile, xi_ci_profile
    tiny = t2.by_regime["tiny"]
    lo, hi = xi_ci_profile(tiny)
    assert lo < tiny.xi < hi
    if 0.99 >= 1 - tiny.zeta:
        lo, hi = var_ci_profile(tiny, 0.99)
        assert lo < tiny.var(0.99) < hi
        lo, hi = es_ci_profile(tiny, 0.99)
        assert lo < tiny.es(0.99) < hi


def test_synthetic_market_regimes_differ(market, regimes):
    x = -market.returns["US_BOND"].to_numpy()
    u = float(np.quantile(x, 0.9))
    # with the true latent state the planted difference is detected ...
    names = ["calm", "elevated", "stress"]
    true_lab = np.array(names, dtype=object)[market.state.to_numpy()]
    true_tails = fit_regime_tails(x, true_lab, u, names)
    assert lr_test_equal_tails(true_tails.excesses(), "joint").pvalue < 0.02
    assert true_tails.by_regime["stress"].xi > true_tails.by_regime["calm"].xi
    # ... with regimes read off the noisy index the ordering survives, with less power
    keep = regimes.labels.notna().to_numpy()
    tails = fit_regime_tails(x[keep], regimes.labels.to_numpy()[keep], u, regimes.names)
    assert tails.by_regime["stress"].es(0.99) > tails.by_regime["calm"].es(0.99)
    assert tails.by_regime["stress"].zeta > tails.by_regime["calm"].zeta
