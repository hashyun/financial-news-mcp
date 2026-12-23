import numpy as np
import pandas as pd
import pytest

from vol_target.data import simulate_garch
from vol_target.evaluation import (diebold_mariano, dm_table, evaluate, mincer_zarnowitz, mse, qlike,
                                   realized_target, walk_forward)
from vol_target.models import EWMA, GARCH, HAR


@pytest.fixture(scope="module")
def truth():
    e, s2 = simulate_garch(6000, 2e-6, 0.08, 0.90, seed=21)
    idx = pd.RangeIndex(len(e))
    return pd.Series(e**2, idx), pd.Series(s2, idx)


def test_losses_minimised_at_truth(truth):
    y, s2 = truth
    for fn in (qlike, mse):
        base = fn(y, s2).mean()
        for k in (0.6, 0.8, 1.25, 1.6):
            assert fn(y, k * s2).mean() > base
    assert np.isfinite(qlike(np.array([0.0]), np.array([1e-4]))).all()  # 수익률 0 인 날도 유한


def test_mincer_zarnowitz(truth):
    y, s2 = truth
    good = mincer_zarnowitz(y, s2)
    assert good.slope == pytest.approx(1.0, abs=0.2)
    assert good.wald_p > 0.01
    bad = mincer_zarnowitz(y, 2.0 * s2)  # 두 배로 부풀린 예측: 기울기 0.5
    assert bad.slope == pytest.approx(0.5, abs=0.1)
    assert bad.wald_p < 0.001


def test_diebold_mariano(truth):
    y, s2 = truth
    const = pd.Series(y.mean(), y.index)
    r = diebold_mariano(qlike(y, s2), qlike(y, const))
    assert r.stat < -3 and r.p_value < 0.01  # 진짜 분산이 상수 예측을 이긴다
    rev = diebold_mariano(qlike(y, const), qlike(y, s2))
    assert rev.stat == pytest.approx(-r.stat)
    same = diebold_mariano(qlike(y, s2), qlike(y, s2))
    assert same.stat == 0.0 and same.p_value == 1.0


def test_diebold_mariano_size_under_null():
    # 두 예측이 똑같이 나쁠 때 5% 수준 기각률이 5% 근처인지
    rng = np.random.default_rng(0)
    rej = 0
    n_sim = 400
    for _ in range(n_sim):
        y = rng.standard_normal(300) ** 2
        a = np.exp(rng.standard_normal(300) * 0.2)
        b = np.exp(rng.standard_normal(300) * 0.2)
        rej += diebold_mariano(qlike(y, a), qlike(y, b)).p_value < 0.05
    assert 0.02 < rej / n_sim < 0.09


def test_dm_statistic_formula():
    d = np.array([0.3, -0.1, 0.2, 0.5, -0.2, 0.1, 0.4, 0.0])
    r = diebold_mariano(d, np.zeros_like(d), h=1)
    n = len(d)
    ref = d.mean() / np.sqrt(d.var() / n) * np.sqrt((n - 1) / n)  # HLN 보정, h=1
    assert r.stat == pytest.approx(ref)


def test_walk_forward_is_out_of_sample(stock):
    kw = dict(h=1, min_train=600, refit_every=250)
    for model in (EWMA(), GARCH(), HAR()):
        full = walk_forward(model, stock, **kw)
        assert full.index[0] == stock.index[599] and full.index[-1] == stock.index[-2]
        # 1100 번째 행 이후의 가격을 바꿔도 그 전 시점의 예측은 변하지 않아야 한다
        alt = stock.copy()
        alt.iloc[1100:] = alt.iloc[1100:] * np.linspace(1.0, 3.0, len(alt) - 1100)[:, None]
        changed = walk_forward(model, alt, **kw)
        keep = stock.index[599:1099]
        pd.testing.assert_series_equal(full.loc[keep], changed.loc[keep])
        assert not np.allclose(full.iloc[-50:], changed.iloc[-50:])
    with pytest.raises(ValueError):
        walk_forward(EWMA(), stock.iloc[:100], min_train=600)


def test_realized_target_alignment(stock):
    y1 = realized_target(stock, 1, "sq")
    r2 = np.log(stock["close"]).diff() ** 2
    assert y1.iloc[10] == pytest.approx(r2.iloc[11])
    y5 = realized_target(stock, 5, "sq")
    assert y5.iloc[10] == pytest.approx(r2.iloc[11:16].mean())


def test_evaluate_ranks_models_on_synthetic(stock):
    fc = {"ewma": walk_forward(EWMA(), stock, min_train=600, refit_every=300),
          "garch": walk_forward(GARCH(), stock, min_train=600, refit_every=300)}
    y = realized_target(stock, 1, "sq")
    fc["const"] = pd.Series(float(y.iloc[:600].mean()), index=fc["ewma"].index)
    ev = evaluate(fc, y)
    assert set(ev.index) == {"ewma", "garch", "const"}
    assert ev.loc["garch", "qlike"] < ev.loc["const", "qlike"]  # 조건부 모형이 상수 예측보다 낫다
    assert ev.loc["garch", "n"] == len(fc["ewma"])
    dm = dm_table(fc, y, benchmark="const")
    assert dm.loc["garch", "dm_stat"] < 0
