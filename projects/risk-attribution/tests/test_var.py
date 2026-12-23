import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from risk_attribution import var as v


@pytest.fixture(scope="module")
def normal_returns():
    return np.random.default_rng(1).normal(0.0005, 0.012, 200_000)


@pytest.mark.parametrize("level", [0.95, 0.975, 0.99])
def test_all_methods_agree_on_large_iid_normal_sample(normal_returns, level):
    z = stats.norm.ppf(level)
    true_var = -0.0005 + 0.012 * z
    true_es = -0.0005 + 0.012 * stats.norm.pdf(z) / (1 - level)
    for method in ("historical", "normal", "cornish_fisher"):
        var, es = v.var_es(normal_returns, level, method)
        assert var == pytest.approx(true_var, rel=0.02), method
        assert es == pytest.approx(true_es, rel=0.02), method
        assert es > var
    # FHS is conditional: it scales with the current EWMA vol forecast (noisy, ~33 effective days),
    # so compare per unit of forecast vol. Dividing by an estimated vol fattens the tails a little.
    sig_next = v.ewma_vol(normal_returns)[-1]
    var, es = v.fhs_var_es(normal_returns, level)
    assert var / sig_next == pytest.approx(z, rel=0.06)
    assert es / sig_next == pytest.approx(stats.norm.pdf(z) / (1 - level), rel=0.08)


def test_cornish_fisher_reduces_to_normal_and_es_matches_numeric_integral():
    z = stats.norm.ppf(0.99)
    assert v.cornish_fisher_quantile(z, 0.0, 0.0) == z
    assert v.cornish_fisher_es_multiplier(z, 0.99, 0.0, 0.0) == pytest.approx(stats.norm.pdf(z) / 0.01)
    for level, s, k in ((0.99, 0.5, 2.0), (0.975, -0.3, 1.0), (0.95, 0.8, 3.0)):
        a = stats.norm.ppf(level)
        num, _ = integrate.quad(lambda x: v.cornish_fisher_quantile(x, s, k) * stats.norm.pdf(x), a, np.inf)
        assert v.cornish_fisher_es_multiplier(a, level, s, k) == pytest.approx(num / (1 - level), rel=1e-7)


def test_cornish_fisher_fatter_left_tail_raises_var():
    rng = np.random.default_rng(3)
    r = -(rng.gamma(2.0, 1.0, 100_000) - 2.0) * 0.01          # losses are right-skewed
    cf, _ = v.cornish_fisher_var_es(r, 0.99)
    nm, _ = v.normal_var_es(r, 0.99)
    hs, _ = v.historical_var_es(r, 0.99)
    assert cf > nm
    assert abs(cf - hs) < abs(nm - hs)                         # CF is closer to the truth than normal
    assert v.cornish_fisher_valid(0.0, 0.0) and v.cornish_fisher_valid(0.5, 2.0)
    assert not v.cornish_fisher_valid(3.0, 1.0) and not v.cornish_fisher_valid(0.0, 20.0)


def test_historical_es_is_tail_mean():
    r = -np.arange(1.0, 101.0) / 100                           # losses 0.01 .. 1.00
    var, es = v.historical_var_es(r, 0.95)
    assert es == pytest.approx(np.mean([0.96, 0.97, 0.98, 0.99, 1.00]))
    assert var <= 0.96 and es >= var


def test_ewma_recursion_and_fhs_reacts_to_recent_volatility():
    rng = np.random.default_rng(5)
    r = rng.normal(0, 0.01, 600)
    sig = v.ewma_vol(r, 0.94)
    assert len(sig) == 601
    assert sig[101] ** 2 == pytest.approx(0.94 * sig[100] ** 2 + 0.06 * r[100] ** 2)
    calm = np.r_[r, rng.normal(0, 0.01, 60)]
    wild = np.r_[r, rng.normal(0, 0.03, 60)]
    f_calm, _ = v.fhs_var_es(calm, 0.99)
    f_wild, _ = v.fhs_var_es(wild, 0.99)
    h_calm, _ = v.historical_var_es(calm, 0.99)
    h_wild, _ = v.historical_var_es(wild, 0.99)
    assert f_wild > 2.0 * f_calm                               # FHS scales up with current vol
    assert f_wild / f_calm > h_wild / h_calm                   # more than plain historical does


@pytest.mark.parametrize("method", v.METHODS)
def test_rolling_forecasts_match_pointwise_and_do_not_look_ahead(method):
    rng = np.random.default_rng(8)
    r = pd.Series(rng.standard_t(5, 420) * 0.01, index=pd.bdate_range("2022-01-03", periods=420))
    fc = v.rolling_forecasts(r, 0.975, 250, method)
    assert len(fc) == 170 and fc.index[0] == r.index[250]
    for t in (250, 300, 419):
        if method == "fhs":                                    # full-history EWMA vs window-only: same filter
            sig = v.ewma_vol(r.to_numpy()[:t])
            win = r.to_numpy()[t - 250:t] / sig[t - 250:t] * sig[t]
            want = v.historical_var_es(win, 0.975)
        else:
            want = v.var_es(r.to_numpy()[t - 250:t], 0.975, method)
        assert fc["var"].iloc[t - 250] == pytest.approx(want[0], rel=1e-9)
        assert fc["es"].iloc[t - 250] == pytest.approx(want[1], rel=1e-9)
    changed = r.copy()
    changed.iloc[350:] = 0.5                                   # tamper with the future
    fc2 = v.rolling_forecasts(changed, 0.975, 250, method)
    pd.testing.assert_frame_equal(fc.iloc[:100][["var", "es"]], fc2.iloc[:100][["var", "es"]])
    np.testing.assert_allclose(fc["loss"], -r.iloc[250:])


def test_var_table_shape(market):
    tab = v.var_es_table(market["returns"] @ market["weights"], [0.95, 0.99])
    assert len(tab) == 8 and (tab["es"] > tab["var"]).all() and (tab["var"] > 0).all()
    for _, g in tab.groupby("method"):
        assert g.set_index("level")["var"].is_monotonic_increasing
