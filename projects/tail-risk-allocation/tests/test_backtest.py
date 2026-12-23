import numpy as np
import pandas as pd
import pytest
from scipy import stats

from tail_risk_allocation.backtest import christoffersen_independence, kupiec_pof, walk_forward_var


def test_kupiec():
    lr, p = kupiec_pof(1000, 10, 0.01)
    assert lr == pytest.approx(0.0, abs=1e-12) and p == pytest.approx(1.0)
    lr, p = kupiec_pof(1000, 25, 0.01)
    expected = -2 * (975 * np.log(0.99) + 25 * np.log(0.01) - 975 * np.log(0.975) - 25 * np.log(0.025))
    assert lr == pytest.approx(expected) and p < 0.001
    assert kupiec_pof(500, 0, 0.01)[0] == pytest.approx(-2 * 500 * np.log(0.99))


def test_christoffersen():
    clustered = np.zeros(1000, dtype=int)
    clustered[100:110] = 1
    clustered[500:510] = 1
    spread = np.zeros(1000, dtype=int)
    spread[::50] = 1
    assert christoffersen_independence(clustered)[1] < 0.001
    assert christoffersen_independence(spread)[1] > 0.3
    assert christoffersen_independence(np.zeros(100, dtype=int)) == (0.0, 1.0)


@pytest.fixture(scope="module")
def series():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2015-01-01", periods=2600)
    r = pd.Series(stats.t.rvs(3.5, size=2600, random_state=rng) * 0.008, index=idx)
    cov = pd.Series(rng.standard_normal(2600), index=idx)
    return r, cov


def test_walk_forward_has_no_lookahead(series):
    r, cov = series
    kw = dict(levels=(0.99,), window=500, step=50, covariate=cov)
    base = walk_forward_var(r, **kw)
    cut = 1500
    r2, cov2 = r.copy(), cov.copy()
    r2.iloc[cut:] = r2.iloc[cut:] * 7.0 + 0.01
    cov2.iloc[cut:] = cov2.iloc[cut:] + 5.0
    alt = walk_forward_var(r2, **{**kw, "covariate": cov2})
    for key, v in base.var.items():
        a, b = v.iloc[:cut + 1], alt.var[key].iloc[:cut + 1]
        # the forecast for day `cut` is made before day `cut` is seen
        assert np.allclose(a.dropna(), b.dropna()), key
        assert not np.allclose(v.iloc[cut + 60:], alt.var[key].iloc[cut + 60:]), key
    assert base.var[("evt", 0.99)].iloc[:500].isna().all()


def test_evt_beats_normal_on_heavy_tails(series):
    r, cov = series
    wf = walk_forward_var(r, levels=(0.99, 0.995), window=500, step=50, covariate=cov)
    s = wf.summary.set_index(["method", "level"])
    assert set(s.index.get_level_values(0)) == {"normal", "historical", "evt", "cond_normal",
                                                "cond_evt", "regime_evt"}
    assert (s["days"] == 2100).all()
    assert abs(s.loc[("evt", 0.995), "ratio"] - 1) < abs(s.loc[("normal", 0.995), "ratio"] - 1)
    assert s.loc[("normal", 0.995), "ratio"] > 1.4          # normal VaR is breached too often
    assert s.loc[("evt", 0.99), "kupiec_p"] > 0.01
    assert s.loc[("evt", 0.99), "violations"] == int((wf.losses > wf.var[("evt", 0.99)]).sum())
    assert 0.7 < s.loc[("evt", 0.99), "loss_over_es"] < 1.4


def test_regime_method_needs_covariate_and_short_sample_raises(series):
    r, _ = series
    wf = walk_forward_var(r.iloc[:900], levels=(0.99,), window=500, step=100)
    assert "regime_evt" not in set(wf.summary["method"])
    with pytest.raises(ValueError):
        walk_forward_var(r.iloc[:400], window=500)
