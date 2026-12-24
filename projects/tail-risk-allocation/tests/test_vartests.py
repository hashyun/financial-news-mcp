import numpy as np
import pytest
from scipy import stats

from tail_risk_allocation.vartests import (TailSampler, acerbi_szekely_z2, christoffersen_exact_p,
                                           christoffersen_independence, diebold_mariano, fz0_score,
                                           kupiec_exact_p, kupiec_pof, mcneil_frey_test, quantile_score)

Q = 0.975
VN = stats.norm.ppf(Q)
EN = stats.norm.pdf(VN) / (1 - Q)


def test_kupiec_statistic_and_exact_pvalue():
    lr, p = kupiec_pof(1000, 10, 0.01)
    assert lr == pytest.approx(0.0, abs=1e-12) and p == pytest.approx(1.0)
    lr, p = kupiec_pof(1000, 25, 0.01)
    expected = -2 * (975 * np.log(0.99) + 25 * np.log(0.01) - 975 * np.log(0.975) - 25 * np.log(0.025))
    assert lr == pytest.approx(expected) and p < 0.001
    assert kupiec_pof(500, 0, 0.01)[0] == pytest.approx(-2 * 500 * np.log(0.99))
    # exact p-value: sum of binomial probabilities of outcomes at least as extreme in LR
    n, x, pr = 250, 6, 0.01
    lrs = np.array([kupiec_pof(n, k, pr)[0] for k in range(n + 1)])
    manual = stats.binom.pmf(np.arange(n + 1), n, pr)[lrs >= lrs[x] - 1e-10].sum()
    assert kupiec_exact_p(n, x, pr) == pytest.approx(manual)
    assert kupiec_exact_p(1000, 10, 0.01) == pytest.approx(1.0)
    assert kupiec_exact_p(4030, 27, 0.005) > kupiec_exact_p(4030, 35, 0.005)
    # the exact test has size at most alpha: total probability of the outcomes it rejects
    ks = np.arange(0, 60)
    reject = np.array([kupiec_exact_p(1000, int(k), 0.01) <= 0.05 for k in ks])
    assert stats.binom.pmf(ks[reject], 1000, 0.01).sum() <= 0.05
    assert stats.binom.pmf(ks[reject], 1000, 0.01).sum() > 0.02  # and it is not vacuous


def test_christoffersen_statistic_and_permutation_pvalue():
    clustered = np.zeros(1000, dtype=int)
    clustered[100:110] = 1
    clustered[500:510] = 1
    spread = np.zeros(1000, dtype=int)
    spread[::50] = 1
    assert christoffersen_independence(clustered)[1] < 0.001
    assert christoffersen_independence(spread)[1] > 0.3
    assert christoffersen_independence(np.zeros(100, dtype=int)) == (0.0, 1.0)
    assert christoffersen_exact_p(clustered) < 0.005
    assert christoffersen_exact_p(spread) > 0.3
    assert christoffersen_exact_p(np.zeros(100, dtype=int)) == 1.0
    # both code paths (positions of few violations; full permutations of many) against a
    # brute-force permutation of the sequence
    rng = np.random.default_rng(0)
    for n_hit in (24, 60):  # 24 of 200 is below n // 8 = 25: sparse path; 60 uses the dense path
        h = np.zeros(200, dtype=bool)
        h[rng.choice(200, n_hit, replace=False)] = True
        h[10:13] = True  # a small cluster so the statistic is not at its minimum
        lr_obs = christoffersen_independence(h)[0]
        brute = np.mean([christoffersen_independence(rng.permutation(h))[0] >= lr_obs - 1e-10 for _ in range(3000)])
        assert christoffersen_exact_p(h, 20000, 1) == pytest.approx(brute, abs=0.03)
    # size: conservative because the statistic is discrete when violations are rare
    hits = rng.uniform(size=(200, 2000)) < 0.01
    assert np.mean([christoffersen_exact_p(x, 500, i) <= 0.05 for i, x in enumerate(hits)]) <= 0.07


def test_tail_sampler_draws_from_the_forecast_tail(rng):
    n = 50
    gpd = TailSampler("gpd", var=np.full(n, 2.0), xi=np.full(n, 0.2), scale=np.full(n, 1.5))
    days = rng.integers(0, n, size=200000)
    d = gpd.draw(days, rng)
    assert d.min() >= 2.0 and d.mean() == pytest.approx(2.0 + 1.5 / 0.8, rel=0.02)  # GPD mean = scale / (1 - xi)
    exp = TailSampler("gpd", var=np.zeros(n), xi=np.zeros(n), scale=np.full(n, 2.0))
    assert exp.draw(days, rng).mean() == pytest.approx(2.0, rel=0.02)
    norm = TailSampler("normal", var=np.full(n, VN), mu=np.zeros(n), sd=np.ones(n), q=Q)
    dn = norm.draw(days, rng)
    assert dn.min() >= VN - 1e-12 and dn.mean() == pytest.approx(EN, rel=0.01)
    emp = TailSampler("empirical", var=np.zeros(n), pools=[np.array([1.0, 2.0]), np.array([5.0])],
                      pool_id=np.r_[np.zeros(25, dtype=int), np.ones(25, dtype=int)])
    de = emp.draw(np.array([0, 1, 30, 40]), rng)
    assert set(de[:2]) <= {1.0, 2.0} and list(de[2:]) == [5.0, 5.0]
    with pytest.raises(ValueError):
        TailSampler("weird", var=np.zeros(3)).draw(np.array([0]), rng)


def test_z2_is_centred_under_the_null_and_rejects_understated_risk():
    rng = np.random.default_rng(1)
    t = 1000
    var, es = np.full(t, VN), np.full(t, EN)
    sampler = TailSampler("normal", var=var, mu=np.zeros(t), sd=np.ones(t), q=Q)
    z, p = [], []
    for i in range(200):
        zi, pi = acerbi_szekely_z2(rng.standard_normal(t), var, es, 1 - Q, sampler, 500, i)
        z.append(zi)
        p.append(pi)
    assert np.mean(z) == pytest.approx(0.0, abs=0.04)
    assert 0.01 <= np.mean(np.array(p) <= 0.05) <= 0.10
    # losses twice as volatile as forecast: Z2 strongly negative, p small
    z_bad, p_bad = acerbi_szekely_z2(2.0 * rng.standard_normal(t), var, es, 1 - Q, sampler, 500, 0)
    assert z_bad < -1.0 and p_bad <= 0.01
    # statistic by hand
    loss = rng.standard_normal(t)
    hit = loss > VN
    assert acerbi_szekely_z2(loss, var, es, 1 - Q)[0] == pytest.approx(1 - np.sum(loss[hit] / EN) / (t * (1 - Q)))
    assert np.isnan(acerbi_szekely_z2(loss, var, es, 1 - Q)[1])
    assert np.isnan(acerbi_szekely_z2(loss, np.full(t, np.nan), es, 1 - Q)[0])


def test_mcneil_frey_bootstrap_test():
    rng = np.random.default_rng(2)
    t = 6000
    var, es = np.full(t, VN), np.full(t, EN)
    p_null = [mcneil_frey_test(rng.standard_normal(t), var, es, n_boot=500, seed=i)[1] for i in range(120)]
    assert 0.01 <= np.mean(np.array(p_null) <= 0.05) <= 0.12
    # heavy-tailed losses with the same VaR: exceedances overshoot the (normal) ES forecast
    heavy = stats.t.rvs(3, size=t, random_state=rng) * VN / stats.t.ppf(Q, 3)
    mean_resid, p, n_hit = mcneil_frey_test(heavy, var, es, n_boot=1000)
    assert mean_resid > 0 and p <= 0.01 and n_hit == int(np.sum(heavy > VN))
    assert np.isnan(mcneil_frey_test(np.zeros(100), var[:100], es[:100])[1])  # no violations


def test_scores_are_minimised_by_the_truth(rng):
    x = rng.standard_normal(400000)
    grid = VN + np.linspace(-0.3, 0.3, 13)
    tick = [quantile_score(x, v, Q).mean() for v in grid]
    assert int(np.argmin(tick)) == 6 and np.all(quantile_score(x[:100], VN, Q) >= 0)
    best = min(((fz0_score(x, v, e, Q).mean(), v, e) for v in grid for e in EN + np.linspace(-0.3, 0.3, 13)))
    assert best[1] == pytest.approx(VN, abs=0.051) and best[2] == pytest.approx(EN, abs=0.051)


def test_diebold_mariano(rng):
    a = rng.standard_normal(2000) ** 2
    b = a + 0.3 + 0.1 * rng.standard_normal(2000)
    stat, p = diebold_mariano(a, b)
    assert stat < -5 and p < 1e-6
    stat0, p0 = diebold_mariano(a, a + 0.5 * rng.standard_normal(2000))
    assert abs(stat0) < 3 and p0 > 0.003
    assert np.isnan(diebold_mariano(a, a)[0]) and np.isnan(diebold_mariano(a[:5], b[:5])[0])
