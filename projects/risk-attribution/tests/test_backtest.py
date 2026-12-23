"""Size on correctly specified simulated data, power on misspecified data (loose bounds)."""
import numpy as np
import pytest
from scipy import stats

from risk_attribution import backtest as bt

LEVEL, T, REPS = 0.99, 500, 400
Z = stats.norm.ppf(LEVEL)


def _reject_rate(test, make_hits, reps=REPS, seed=0):
    rng = np.random.default_rng(seed)
    return np.mean([test(make_hits(rng)).reject(0.05) for _ in range(reps)])


def test_kupiec_known_value():
    hits = np.zeros(250, bool)
    hits[:7] = True
    res = bt.kupiec_pof(hits, 0.99)
    p, ph = 0.01, 7 / 250
    lr = -2 * ((243 * np.log(1 - p) + 7 * np.log(p)) - (243 * np.log(1 - ph) + 7 * np.log(ph)))
    assert res.stat == pytest.approx(lr) and res.pvalue == pytest.approx(stats.chi2.sf(lr, 1))
    assert res.detail["expected"] == pytest.approx(2.5)
    zero = bt.kupiec_pof(np.zeros(250, bool), 0.99)             # no violations: finite statistic
    assert zero.stat == pytest.approx(-2 * 250 * np.log(0.99))


def test_kupiec_size_and_power():
    iid = lambda rng: rng.standard_normal(T) > Z
    size = _reject_rate(lambda h: bt.kupiec_pof(h, LEVEL), iid)
    assert 0.01 <= size <= 0.11                                 # nominal 5%; the count is discrete
    # VaR quoted at 99% but actually a 97% quantile -> 3x too many violations
    under = lambda rng: rng.standard_normal(T) > stats.norm.ppf(0.97)
    assert _reject_rate(lambda h: bt.kupiec_pof(h, LEVEL), under) > 0.85


def _clustered(rng, p01=0.006, p11=0.40):
    """Markov violations with unconditional rate p01/(1+p01-p11) = 1%."""
    u = rng.random(T)
    h = np.zeros(T, bool)
    for t in range(1, T):
        h[t] = u[t] < (p11 if h[t - 1] else p01)
    return h


def test_christoffersen_independence_size_and_power():
    iid = lambda rng: rng.random(T) < 0.01
    size = _reject_rate(bt.christoffersen_independence, iid, seed=1)
    assert size <= 0.10
    power = _reject_rate(bt.christoffersen_independence, _clustered, seed=2)
    assert power > 0.5 and power > 4 * size
    # correct unconditional rate, so POF alone is much weaker against clustering than the independence test
    pof = _reject_rate(lambda h: bt.kupiec_pof(h, LEVEL), _clustered, seed=2)
    assert pof < power


def test_conditional_coverage_combines_both():
    hits = _clustered(np.random.default_rng(4))
    cc = bt.christoffersen_cc(hits, LEVEL)
    assert cc.stat == pytest.approx(bt.kupiec_pof(hits, LEVEL).stat + bt.christoffersen_independence(hits).stat)
    assert cc.pvalue == pytest.approx(stats.chi2.sf(cc.stat, 2))
    iid = lambda rng: rng.random(T) < 0.01
    assert _reject_rate(lambda h: bt.christoffersen_cc(h, LEVEL), iid, seed=5) <= 0.10
    assert _reject_rate(lambda h: bt.christoffersen_cc(h, LEVEL), _clustered, seed=6) > 0.5
    under = lambda rng: rng.random(T) < 0.03
    assert _reject_rate(lambda h: bt.christoffersen_cc(h, LEVEL), under, seed=7) > 0.8


def test_independence_handles_degenerate_series():
    assert bt.christoffersen_independence(np.zeros(100, bool)).pvalue == pytest.approx(1.0)
    one = np.zeros(100, bool)
    one[50] = True
    assert np.isfinite(bt.christoffersen_independence(one).stat)


ES_LEVEL, TZ = 0.975, 250
Q = stats.norm.ppf(ES_LEVEL)
E = stats.norm.pdf(Q) / (1 - ES_LEVEL)


def test_z2_expectation_is_zero_under_h0_and_critical_value_matches_paper():
    rng = np.random.default_rng(9)
    L = rng.standard_normal((5000, TZ)) * 0.01
    z2 = [bt.z2_statistic(row, np.full(TZ, 0.01 * Q), np.full(TZ, 0.01 * E), ES_LEVEL) for row in L]
    assert np.mean(z2) == pytest.approx(0.0, abs=0.03)
    # Acerbi & Szekely (2014) report a 5% critical value of about -0.70 for T = 250 at the 2.5% tail
    assert np.quantile(z2, 0.05) == pytest.approx(-0.70, abs=0.06)


def _z2_reject_rate(make_losses, reps=200, seed=0, dist="normal"):
    rng = np.random.default_rng(seed)
    var, es = np.full(TZ, 0.01 * Q), np.full(TZ, 0.01 * E)
    rej = [bt.acerbi_szekely_z2(make_losses(rng), var, es, ES_LEVEL, n_sim=400, seed=i, dist=dist).reject(0.05)
           for i in range(reps)]
    return np.mean(rej)


def test_z2_size_and_power():
    size = _z2_reject_rate(lambda rng: rng.standard_normal(TZ) * 0.01, seed=10)
    assert 0.01 <= size <= 0.11                                 # nominal 5%
    # model says N(0, 1%) but volatility is really 1.5x
    assert _z2_reject_rate(lambda rng: rng.standard_normal(TZ) * 0.015, seed=11) > 0.9
    # milder understatement (1.2x) still gets caught most of the time
    assert _z2_reject_rate(lambda rng: rng.standard_normal(TZ) * 0.012, seed=12) > 0.5
    # overstated risk must not be flagged (one-sided test)
    assert _z2_reject_rate(lambda rng: rng.standard_normal(TZ) * 0.006, seed=13) < 0.02


def test_z2_h0_calibration_reproduces_forecasts_with_time_varying_vol():
    rng = np.random.default_rng(14)
    sig = 0.01 * np.exp(0.5 * np.sin(np.arange(TZ) / 20))
    res = bt.acerbi_szekely_z2(rng.standard_normal(TZ) * sig, sig * Q, sig * E, ES_LEVEL, n_sim=500)
    assert res.pvalue > 0.01 and abs(res.stat) < 0.7
    # Student-t H0 calibrated to the same (VaR, ES) pair gives a similar answer
    res_t = bt.acerbi_szekely_z2(rng.standard_normal(TZ) * sig, sig * Q, sig * E, ES_LEVEL, n_sim=500, dist="t")
    assert res_t.pvalue > 0.01 and res_t.detail["h0_dist"] == "t"
    with pytest.raises(ValueError):
        bt.acerbi_szekely_z2(sig, sig, sig * 1.2, ES_LEVEL, dist="cauchy")


def test_traffic_light():
    assert [bt.basel_traffic_light(k) for k in (0, 4, 5, 9, 10)] == ["green", "green", "yellow", "yellow", "red"]
