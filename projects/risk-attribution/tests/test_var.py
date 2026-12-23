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


def test_old_cf_tail_average_reduces_to_normal_and_matches_numeric_integral():
    """The pre-v2 ES (tail average of the CF quantile function), kept as ``cf_tail_average``."""
    z = stats.norm.ppf(0.99)
    assert v.cornish_fisher_quantile(z, 0.0, 0.0) == z
    assert v.cf_quantile_tail_average_multiplier(z, 0.99, 0.0, 0.0) == pytest.approx(stats.norm.pdf(z) / 0.01)
    for level, s, k in ((0.99, 0.5, 2.0), (0.975, -0.3, 1.0), (0.95, 0.8, 3.0)):
        a = stats.norm.ppf(level)
        num, _ = integrate.quad(lambda x: v.cornish_fisher_quantile(x, s, k) * stats.norm.pdf(x), a, np.inf)
        assert v.cf_quantile_tail_average_multiplier(a, level, s, k) == pytest.approx(num / (1 - level), rel=1e-7)


def _bpc_ipower(power: int, h: float) -> float:
    """I^q of Boudt, Peterson & Croux (2008), transcribed term by term from the paper's definition
    (even q: sum over i of prod(2j)/prod(2j) h^(2i) phi(h) + prod(2j) phi(h); odd q: the analogue with
    odd numbers and -prod(2j+1) Phi(h)). Written independently of the package code."""
    full = 1.0
    if power % 2 == 0:
        half = power // 2
        for j in range(1, half + 1):
            full *= 2 * j
        total = full * stats.norm.pdf(h)
        for i in range(1, half + 1):
            prod = 1.0
            for j in range(1, i + 1):
                prod *= 2 * j
            total += full / prod * h ** (2 * i) * stats.norm.pdf(h)
        return total
    half = (power - 1) // 2
    for j in range(half + 1):
        full *= 2 * j + 1
    total = -full * stats.norm.cdf(h)
    for i in range(half + 1):
        prod = 1.0
        for j in range(i + 1):
            prod *= 2 * j + 1
        total += full / prod * h ** (2 * i + 1) * stats.norm.pdf(h)
    return total


def _bpc_mes_returns(alpha: float, skew: float, exkurt: float) -> float:
    """-E_G[z | z <= g_alpha] in the paper's own convention: returns, left tail, alpha = tail probability."""
    z = stats.norm.ppf(alpha)
    h = z + (z ** 2 - 1) * skew / 6 + (z ** 3 - 3 * z) * exkurt / 24 - (2 * z ** 3 - 5 * z) * skew ** 2 / 36
    phi = stats.norm.pdf(h)
    e = phi
    e += exkurt / 24 * (_bpc_ipower(4, h) - 6 * _bpc_ipower(2, h) + 3 * phi)
    e += skew / 6 * (_bpc_ipower(3, h) - 3 * _bpc_ipower(1, h))
    e += skew ** 2 / 72 * (_bpc_ipower(6, h) - 15 * _bpc_ipower(4, h) + 45 * _bpc_ipower(2, h) - 15 * phi)
    return e / alpha


@pytest.mark.parametrize("level,s,k", [(0.99, 0.5, 2.0), (0.975, -0.3, 1.0), (0.95, 0.8, 3.0), (0.99, 0.0, 0.0),
                                       (0.975, 1.2, 6.0)])
def test_modified_es_is_boudt_peterson_croux(level, s, k):
    z = stats.norm.ppf(level)
    got = float(v.modified_es_multiplier(z, level, s, k, operational=False))
    # (1) the paper's formula in returns convention: loss skewness s <-> return skewness -s
    assert got == pytest.approx(_bpc_mes_returns(1 - level, -s, k), rel=1e-10)
    # (2) what the formula means: mean of the Edgeworth density beyond the CF quantile over the tail probability
    g = v.cornish_fisher_quantile(z, s, k)
    dens = lambda x: stats.norm.pdf(x) * (1 + s / 6 * (x ** 3 - 3 * x) + k / 24 * (x ** 4 - 6 * x ** 2 + 3)  # noqa: E731
                                          + s ** 2 / 72 * (x ** 6 - 15 * x ** 4 + 45 * x ** 2 - 15))
    num, _ = integrate.quad(lambda x: x * dens(x), g, np.inf)
    assert got == pytest.approx(num / (1 - level), rel=1e-8)


def test_modified_es_reduces_to_normal_is_floored_and_differs_from_old():
    z = stats.norm.ppf(0.975)
    assert float(v.modified_es_multiplier(z, 0.975, 0.0, 0.0)) == pytest.approx(stats.norm.pdf(z) / 0.025)
    # the Edgeworth tail mean is not guaranteed to exceed the CF quantile (here: thin-tailed losses at 99%);
    # the operational floor keeps ES >= VaR
    z99, s, k = stats.norm.ppf(0.99), -0.5, 0.5
    g = v.cornish_fisher_quantile(z99, s, k)
    raw = float(v.modified_es_multiplier(z99, 0.99, s, k, operational=False))
    assert raw < g and float(v.modified_es_multiplier(z99, 0.99, s, k)) == pytest.approx(g)
    # vectorised over skewness / kurtosis, as the rolling backtest needs
    arr = v.modified_es_multiplier(z, 0.975, np.array([0.0, 0.5]), np.array([0.0, 2.0]))
    assert arr.shape == (2,) and arr[0] == pytest.approx(stats.norm.pdf(z) / 0.025)
    # same VaR, different ES between the two definitions on a skewed, fat-tailed sample
    r = -(np.random.default_rng(3).gamma(2.0, 1.0, 50_000) - 2.0) * 0.01
    new, old = v.var_es(r, 0.99, "cornish_fisher"), v.var_es(r, 0.99, "cf_tail_average")
    assert new[0] == pytest.approx(old[0]) and new[1] != pytest.approx(old[1], rel=1e-3)
    assert new[1] > new[0] and "cf_tail_average" not in v.METHODS and "cf_tail_average" in v.METHOD_LABELS


def test_cornish_fisher_domain_note_branch():
    rng = np.random.default_rng(0)
    calm = rng.normal(0.0, 0.01, 500)
    assert v.cornish_fisher_domain_note(calm) is None
    crash = calm.copy()
    crash[250] = -0.25                                         # one 25-sigma day: kurtosis far outside the domain
    note = v.cornish_fisher_domain_note(crash)
    assert note is not None and "단조" in note and "Maillard" in note
    sk, ku = stats.skew(-crash), stats.kurtosis(-crash)
    assert not v.cornish_fisher_valid(sk, ku)
    assert f"{sk:.2f}" in note and f"{ku:.2f}" in note         # the numbers that triggered it are shown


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
