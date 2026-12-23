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


# ---------------------------------------------------------------- v2
from scipy.signal import lfilter  # noqa: E402

from vol_target.evaluation import (add_combinations, combination_weights, combine, dm_nonoverlap,  # noqa: E402
                                   evaluate_horizon, long_run_variance, model_confidence_set, oos_forecasts, qlike_norm)
from vol_target.models import default_models  # noqa: E402


def _overlap_world(rng, n, h):
    """지속적인 분산, h일 겹침 목표값, 똑같이 나쁜 두 예측."""
    lv = lfilter([0.2], [1.0, -0.97], rng.standard_normal(n + h))
    r2 = np.exp(lv) * rng.standard_normal(n + h) ** 2
    c = np.concatenate([[0.0], np.cumsum(r2)])
    y = (c[np.arange(n) + 1 + h] - c[np.arange(n) + 1]) / h
    na = lfilter([0.1], [1.0, -0.9], rng.standard_normal(n))
    nb = lfilter([0.1], [1.0, -0.9], rng.standard_normal(n))
    return y, np.exp(lv[:n]), na, nb


def test_walk_forward_multi_horizon_matches_single(stock):
    kw = dict(min_train=600, refit_every=300)
    multi = walk_forward(HAR(), stock, h=[1, 5, 21], **kw)
    assert list(multi.columns) == [1, 5, 21]
    for h in (1, 21):
        single = walk_forward(HAR(), stock, h=h, **kw)
        pd.testing.assert_series_equal(multi[h].loc[single.index], single, check_names=False)
    g = walk_forward(GARCH(), stock, h=[1, 21], **kw)
    assert not np.allclose(g[1], g[21])  # 기간구조가 있다
    e = walk_forward(EWMA(), stock, h=[1, 21], **kw)
    np.testing.assert_allclose(e[1], e[21])  # EWMA 는 평평


def test_h_day_target_uses_only_future_h_days(stock):
    h = 21
    y = realized_target(stock, h, "sq")
    r2 = np.log(stock["close"]).diff() ** 2
    assert y.iloc[100] == pytest.approx(r2.iloc[101 : 101 + h].mean())
    assert y.index[-1] == stock.index[-1 - h]  # 마지막 h일은 실현값이 아직 없다


def test_dm_size_with_overlapping_targets():
    # h=21 겹침 목표값: 겹침을 무시한 검정(h=1 취급)은 과하게 기각하고, h-1 차 장기분산과 비겹침 검정은 명목 수준 근처
    rng = np.random.default_rng(0)
    h, n, n_sim = 21, 800, 300
    rej = {"naive": 0, "rect": 0, "nonoverlap": 0}
    for _ in range(n_sim):
        y, f, na, nb = _overlap_world(rng, n, h)
        la, lb = qlike(y, f * np.exp(na)), qlike(y, f * np.exp(nb))
        rej["naive"] += diebold_mariano(la, lb, h=1).p_value < 0.05
        rej["rect"] += diebold_mariano(la, lb, h=h).p_value < 0.05
        rej["nonoverlap"] += dm_nonoverlap(la, lb, h).p_value < 0.05
    assert rej["naive"] / n_sim > 0.25
    assert 0.01 < rej["rect"] / n_sim < 0.12
    assert 0.01 < rej["nonoverlap"] / n_sim < 0.11


def test_dm_nonoverlap_and_long_run_variance():
    d = np.arange(1.0, 51.0)
    r = dm_nonoverlap(d, np.zeros(50), 21)
    assert r.nobs == 3 and r.mean_diff == pytest.approx(np.mean([8.0, 29.0, 50.0]))  # 끝에서부터 21 간격
    assert np.isnan(dm_nonoverlap(d[:30], np.zeros(30), 21).stat)  # 구간이 3개 미만이면 검정하지 않는다
    rng = np.random.default_rng(1)
    x = lfilter([1.0, 0.8], [1.0], rng.standard_normal(20_000))  # MA(1): 장기분산 = (1 + 0.8)^2
    assert long_run_variance(x, 1, "rect") == pytest.approx(3.24, rel=0.08)
    assert long_run_variance(x, 30, "bartlett") == pytest.approx(3.24, rel=0.12)
    assert long_run_variance(x, 0) == pytest.approx(x.var())
    xc = x - x.mean()
    g1 = float(xc[1:] @ xc[:-1]) / len(x)
    assert long_run_variance(x, 1, "bartlett") == pytest.approx(x.var() + 2 * 0.5 * g1)
    # 사각 커널이 음수가 되는 경우(강한 음의 자기상관)에도 0 이상
    alt = np.tile([1.0, -1.0], 50)
    assert long_run_variance(alt, 1, "rect") >= 0
    with pytest.raises(ValueError):
        long_run_variance(x, 1, "parzen")
    b = diebold_mariano(x + 0.01, np.zeros_like(x), h=5, kernel="bartlett")
    assert np.isfinite(b.stat)


def test_model_confidence_set():
    rng = np.random.default_rng(3)
    h, n = 21, 1200
    y, f, na, nb = _overlap_world(rng, n, h)
    losses = pd.DataFrame({
        "a": qlike_norm(y, f * np.exp(na)), "b": qlike_norm(y, f * np.exp(nb)),
        "truth": qlike_norm(y, f), "bad": qlike_norm(y, f * 3.0),
    })
    r = model_confidence_set(losses, alpha=0.10, h=h, n_boot=400, seed=1)
    assert "bad" not in r.included and "truth" in r.included
    assert r.eliminated[0] == "bad" and r.eliminated[-1] == "truth"
    assert r.pvalues["truth"] == 1.0 and r.pvalues["bad"] < 0.05
    assert ((r.pvalues >= 0) & (r.pvalues <= 1)).all()
    assert r.block == 2 * h and r.nobs == n
    # p값은 탈락 순서대로 커진다
    assert list(r.pvalues[r.eliminated]) == sorted(r.pvalues[r.eliminated])
    # 시드가 같으면 결과가 같다
    again = model_confidence_set(losses, alpha=0.10, h=h, n_boot=400, seed=1)
    pd.testing.assert_series_equal(r.pvalues, again.pvalues)
    # 똑같은 모형 둘이면 둘 다 남는다
    same = model_confidence_set(losses[["a"]].assign(c=losses["a"]), h=h, n_boot=100)
    assert same.included == ["a", "c"]


def test_mcs_coverage_under_equal_models():
    # 성능이 같은 모형 셋: 90% 집합이 셋을 모두 담는 비율이 명목 수준에서 크게 벗어나지 않는지
    rng = np.random.default_rng(5)
    h, n, n_sim, keep = 5, 600, 120, 0
    for s in range(n_sim):
        y, f, na, nb = _overlap_world(rng, n, h)
        nc = lfilter([0.1], [1.0, -0.9], rng.standard_normal(n))
        losses = pd.DataFrame({k: qlike_norm(y, f * np.exp(x)) for k, x in (("a", na), ("b", nb), ("c", nc))})
        keep += len(model_confidence_set(losses, alpha=0.10, h=h, n_boot=200, seed=s).included) == 3
    assert keep / n_sim > 0.78


def test_combination_weights_are_learned_out_of_sample():
    rng = np.random.default_rng(7)
    h, n = 5, 1500
    y, f, na, nb = _overlap_world(rng, n, h)
    idx = pd.RangeIndex(n)
    fc = pd.DataFrame({"good": f * np.exp(0.3 * na), "bad": f * np.exp(3.0 * nb), "biased": f * 2.5}, index=idx)
    ys = pd.Series(y, idx)
    for method in ("inv_qlike", "optimal"):
        w = combination_weights(fc, ys, h=h, method=method, min_obs=200, refit_every=50)
        np.testing.assert_allclose(w.sum(axis=1), 1.0)
        assert (w >= -1e-12).all().all()
        np.testing.assert_allclose(w.iloc[:200], 1 / 3)  # 자료가 모이기 전에는 동일가중
        assert w["good"].iloc[-1] > w["bad"].iloc[-1] and w["good"].iloc[-1] > 0.4
        # 뒤쪽 자료를 바꿔도 앞쪽 가중치는 그대로: 위치 p 의 가중치는 p-h 이하의 쌍만 본다
        cut = 900
        fc2, y2 = fc.copy(), ys.copy()
        fc2.iloc[cut:] *= 7.0
        y2.iloc[cut - h + 1 :] *= 0.01  # cut 시점에 아직 결과가 안 나온 실현값
        w2 = combination_weights(fc2, y2, h=h, method=method, min_obs=200, refit_every=50)
        pd.testing.assert_frame_equal(w.iloc[: cut + 1], w2.iloc[: cut + 1])
        final = combination_weights(fc, ys, h=h, method=method, final=True)
        assert final.sum() == pytest.approx(1.0) and final.idxmax() == "good"
        c = combine(fc, w)
        assert c.iloc[10] == pytest.approx(fc.iloc[10].mean())
        np.testing.assert_allclose(combine(fc, final), fc.to_numpy() @ final.to_numpy())
    # 최적가중은 진짜 분산이 있으면 거기에 거의 전부를 준다
    fc["truth"] = f
    opt = combination_weights(fc, ys, h=h, method="optimal", final=True)
    assert opt["truth"] > 0.8
    with pytest.raises(ValueError):
        combination_weights(fc, ys, method="ols")


def test_final_weights_ignore_unrealised_targets():
    rng = np.random.default_rng(8)
    h, n = 21, 700
    y, f, na, nb = _overlap_world(rng, n, h)
    idx = pd.RangeIndex(n)
    fc = pd.DataFrame({"a": f * np.exp(na), "b": f * np.exp(2 * nb)}, index=idx)
    ys = pd.Series(y, idx)
    ys.iloc[-h:] = np.nan  # 실제로는 마지막 h개 실현값이 없다
    w = combination_weights(fc, ys, h=h, final=True)
    ys2 = pd.Series(y, idx)
    ys2.iloc[-h + 1 :] = 1e9  # 아직 모르는 값이 무엇이든 결과에 영향이 없어야 한다
    w2 = combination_weights(fc, ys2, h=h, final=True)
    assert w["a"] == pytest.approx(w2["a"], rel=1e-12) or abs(w["a"] - w2["a"]) < 0.02


def test_same_horizon_evaluation_on_synthetic(stock):
    h = 21
    fcs = oos_forecasts(default_models(), stock, [1, h], min_train=600, refit_every=300)
    assert set(fcs) == {1, h} and list(fcs[h].columns) == ["ewma", "garch", "gjr", "har", "lhar"]
    y = realized_target(stock, h, "sq")
    ext = add_combinations(fcs[h], y, h)
    assert list(ext.columns)[-3:] == ["mean", "combo_inv", "combo_opt"]
    np.testing.assert_allclose(ext["mean"], fcs[h].mean(axis=1))
    ev = evaluate_horizon(ext, y, h, n_boot=200)
    assert ev.h == h and ev.nobs == len(ext) - (h - 1) and ev.n_blocks == ev.nobs // h
    assert (ev.qlike >= 0).all() and ev.best == ev.qlike.idxmin() and ev.best in ev.mcs.included
    # 평균 결합은 가장 나쁜 개별 모형보다 낫다
    assert ev.qlike["mean"] < ev.qlike[["ewma", "garch", "gjr", "har", "lhar"]].max()
    # 표준형 QLIKE: f = y 에서 0, 그 밖에서는 양수
    assert qlike_norm(np.array([2.0]), np.array([2.0]))[0] == pytest.approx(0.0)
    assert qlike_norm(np.array([2.0]), np.array([1.0]))[0] > 0
    assert np.isfinite(qlike_norm(np.array([0.0, 1.0]), np.array([1.0, 1.0]))).all()
