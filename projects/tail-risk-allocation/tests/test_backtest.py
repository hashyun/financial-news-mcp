import numpy as np
import pandas as pd
import pytest
from scipy import stats

from tail_risk_allocation.backtest import (METHODS, christoffersen_independence, kupiec_pof, walk_forward_var)
from tail_risk_allocation.gpd import gpd_ppf

INF = float("inf")


def test_kupiec_and_christoffersen_are_importable_from_backtest():
    assert kupiec_pof(1000, 10, 0.01)[0] == pytest.approx(0.0, abs=1e-12)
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
    kw = dict(levels=(0.99,), window=500, step=50, covariate=cov, tests=False, garch_refit_every=4)
    base = walk_forward_var(r, **kw)
    cut = 1500
    r2, cov2 = r.copy(), cov.copy()
    r2.iloc[cut:] = r2.iloc[cut:] * 7.0 + 0.01
    # the covariate value attached to day t is, by contract, observable before t (it is lagged
    # upstream), so the first value that must not matter for the forecast of day `cut` is cut + 1
    cov2.iloc[cut + 1:] = cov2.iloc[cut + 1:] + 5.0
    alt = walk_forward_var(r2, **{**kw, "covariate": cov2})
    assert {m for m, _ in base.var} == set(METHODS)
    for key, v in base.var.items():
        a, b = v.iloc[:cut + 1], alt.var[key].iloc[:cut + 1]
        # the forecast for day `cut` is made before day `cut` is seen - including the choice of
        # shrinkage for the partially pooled methods, which only uses scores of earlier blocks
        assert np.allclose(a.dropna(), b.dropna()), key
        assert np.allclose(base.es[key].iloc[:cut + 1].dropna(), alt.es[key].iloc[:cut + 1].dropna()), key
        assert not np.allclose(v.iloc[cut + 60:], alt.var[key].iloc[cut + 60:]), key
    assert base.var[("evt", 0.99)].iloc[:500].isna().all()
    path = base.shrinkage_path
    assert set(path["method"]) == {"regime_shrunk", "regime_smooth", "garch_regime"}
    first = path[path["method"] == "regime_shrunk"].iloc[0]
    assert np.isinf(first["lam_gpd"]) and np.isinf(first["lam_rate"])  # no history yet: start pooled


def test_evt_beats_normal_on_heavy_tails_and_tests_are_reported(series):
    r, cov = series
    wf = walk_forward_var(r, levels=(0.99, 0.995), window=500, step=50, covariate=cov, n_sim=400)
    s = wf.summary.set_index(["method", "level"])
    assert set(s.index.get_level_values(0)) == set(METHODS)
    assert (s["days"] == 2100).all()
    assert abs(s.loc[("evt", 0.995), "ratio"] - 1) < abs(s.loc[("normal", 0.995), "ratio"] - 1)
    assert s.loc[("normal", 0.995), "ratio"] > 1.4          # normal VaR is breached too often
    assert s.loc[("evt", 0.99), "kupiec_p"] > 0.01 and s.loc[("evt", 0.99), "kupiec_p_exact"] > 0.01
    assert s.loc[("evt", 0.99), "violations"] == int((wf.losses > wf.var[("evt", 0.99)]).sum())
    assert 0.7 < s.loc[("evt", 0.99), "loss_over_es"] < 1.4
    # ES tests: the normal model understates the tail, plain EVT does not
    assert s.loc[("normal", 0.995), "z2_p"] <= 0.01 and s.loc[("normal", 0.995), "mf_p"] <= 0.05
    assert s.loc[("evt", 0.99), "z2_p"] > 0.05 and s.loc[("evt", 0.99), "mf_p"] > 0.01
    assert s.loc[("normal", 0.995), "z2"] < s.loc[("evt", 0.995), "z2"]
    # scores: EVT has the lower tick loss at the far level; the reference method's ratio is one
    assert s.loc[("evt", 0.995), "tick_vs_evt"] == pytest.approx(1.0)
    assert s.loc[("normal", 0.995), "tick_vs_evt"] > 1.0 and np.isnan(s.loc[("evt", 0.99), "dm_p"])
    assert s["indep_p_exact"].between(0, 1).all() and s["fz0"].notna().all()
    # coverage by regime adds up to the totals
    by = wf.by_regime[(wf.by_regime["method"] == "evt") & (wf.by_regime["level"] == 0.99)]
    assert by["violations"].sum() == s.loc[("evt", 0.99), "violations"] and by["days"].sum() == 2100
    assert set(wf.log_scores["method"]) == {"evt", "regime_evt", "regime_shrunk", "regime_smooth"}


def test_fully_pooled_shrinkage_reproduces_plain_evt(series):
    r, cov = series
    wf = walk_forward_var(r, levels=(0.99, 0.995), window=500, step=100, covariate=cov,
                          methods=("evt", "regime_shrunk"), fixed_shrinkage=(INF, INF), tests=False)
    for q in (0.99, 0.995):
        assert np.allclose(wf.var[("regime_shrunk", q)].dropna(), wf.var[("evt", q)].dropna(), rtol=1e-6)
        assert np.allclose(wf.es[("regime_shrunk", q)].dropna(), wf.es[("evt", q)].dropna(), rtol=1e-6)
    assert wf.log_scores.set_index("method").loc["regime_shrunk", "diff_vs_evt_per_1000d"] == pytest.approx(0, abs=1e-6)
    assert "kupiec_p_exact" not in wf.summary.columns  # tests=False skips the simulation-based tests


def test_online_shrinkage_follows_the_evidence():
    rng = np.random.default_rng(11)
    n = 3600
    idx = pd.bdate_range("2012-01-02", periods=n)
    state = (np.sin(np.arange(n) / 90.0) > 0.3).astype(float)  # persistent, observable
    scale = np.where(state > 0, 2.2, 1.0)
    loss = scale * gpd_ppf(rng.uniform(size=n), 0.1, 0.004) * rng.choice([-1.0, 1.0], size=n)
    r = pd.Series(-loss, index=idx)
    kw = dict(levels=(0.99,), window=750, step=50, methods=("evt", "regime_evt", "regime_shrunk", "regime_smooth"),
              regime_quantiles=(0.6,), tests=False)
    informative = walk_forward_var(r, covariate=pd.Series(state + 0.01 * rng.standard_normal(n), index=idx), **kw)
    noise = walk_forward_var(r, covariate=pd.Series(rng.standard_normal(n), index=idx), **kw)
    s_inf = informative.summary.set_index("method")
    s_noise = noise.summary.set_index("method")
    # a real regime effect: little shrinkage is chosen and the forecast improves
    ch = informative.shrinkage["regime_shrunk"]
    assert ch.lam_rate <= 50 and ch.source == "walk-forward"
    assert s_inf.loc["regime_shrunk", "tick_vs_evt"] < 0.97
    assert informative.log_scores.set_index("method").loc["regime_shrunk", "diff_vs_evt_per_1000d"] > 0
    # an uninformative covariate: heavy pooling is chosen and nothing is lost
    ch0 = noise.shrinkage["regime_shrunk"]
    assert ch0.lam_gpd >= 100 and ch0.lam_rate >= 100
    assert s_noise.loc["regime_shrunk", "tick_vs_evt"] == pytest.approx(1.0, abs=0.03)
    assert abs(s_noise.loc["regime_shrunk", "tick_vs_evt"] - 1) <= abs(s_noise.loc["regime_evt", "tick_vs_evt"] - 1) + 0.01
    assert set(ch.scores_gpd) == set(ch0.scores_gpd) and len(ch.scores_rate) == 8


def test_regime_method_needs_covariate_and_short_sample_raises(series):
    r, _ = series
    wf = walk_forward_var(r.iloc[:900], levels=(0.99,), window=500, step=100, tests=False)
    assert not {"regime_evt", "regime_shrunk", "regime_smooth", "garch_regime"} & set(wf.summary["method"])
    assert wf.by_regime.empty and wf.shrinkage == {}
    with pytest.raises(ValueError):
        walk_forward_var(r.iloc[:400], window=500)


def test_fixed_regime_cuts(series):
    r, cov = series
    state = (cov > 0).astype(float)
    wf = walk_forward_var(r, levels=(0.99,), window=500, step=100, covariate=state, regime_cuts=(0.5,),
                          methods=("evt", "regime_evt"), tests=False)
    by = wf.by_regime[wf.by_regime["method"] == "evt"]
    assert set(by["regime"]) == {0, 1} and by["days"].sum() == 2100
