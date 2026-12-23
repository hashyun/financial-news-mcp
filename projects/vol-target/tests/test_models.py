import numpy as np
import pandas as pd
import pytest

from vol_target.data import log_returns, simulate_garch
from vol_target.models import EWMA, GARCH, GJRGARCH, HAR, Combined, _neg_loglik, default_models, garch_variance


def test_ewma_matches_manual_recursion(stock):
    m = EWMA(lam=0.94).fit(stock)
    r = log_returns(stock).to_numpy()
    s2 = np.mean(r[:20] ** 2)
    for x in r:
        s2 = 0.94 * s2 + 0.06 * x * x
    assert m.forecast_variance(1) == pytest.approx(s2, rel=1e-10)
    assert m.forecast(21) == pytest.approx(np.sqrt(s2 * 252), rel=1e-10)
    assert m.forecast(1) == m.forecast(21)  # 기간구조 평평
    with pytest.raises(ValueError):
        EWMA(lam=1.0)


def test_garch_filter_matches_loop():
    rng = np.random.default_rng(1)
    e = rng.standard_normal(300) * 0.01
    om, a, b, g, s0 = 1e-6, 0.05, 0.9, 0.06, 1e-4
    ref = np.empty(301)
    ref[0] = s0
    for t in range(1, 301):
        ref[t] = om + (a + g * (e[t - 1] < 0)) * e[t - 1] ** 2 + b * ref[t - 1]
    np.testing.assert_allclose(garch_variance(e, om, a, b, g, s0), ref, rtol=1e-12)


def test_garch_parameter_recovery():
    e, _ = simulate_garch(8000, 2e-6, 0.08, 0.90, seed=5)
    p = GARCH().fit_returns(e)
    assert p.converged
    assert p.alpha == pytest.approx(0.08, abs=0.02)
    assert p.beta == pytest.approx(0.90, abs=0.03)
    assert p.omega == pytest.approx(2e-6, rel=0.5)
    assert p.gamma == 0.0
    assert p.persistence < 1.0


def test_gjr_parameter_recovery_and_nesting():
    e, _ = simulate_garch(8000, 2e-6, 0.03, 0.90, 0.10, seed=6)
    g = GJRGARCH().fit_returns(e)
    assert g.alpha == pytest.approx(0.03, abs=0.02)
    assert g.gamma == pytest.approx(0.10, abs=0.03)
    assert g.beta == pytest.approx(0.90, abs=0.03)
    assert g.alpha + g.beta + g.gamma / 2 < 1.0 and g.alpha + g.gamma >= 0
    # GJR 은 GARCH 를 포함하므로 우도가 작을 수 없고, 비대칭 자료에서는 뚜렷이 커야 한다
    p = GARCH().fit_returns(e)
    assert g.loglik >= p.loglik - 1e-3
    assert 2 * (g.loglik - p.loglik) > 3.84  # LR 검정 5%


def test_mle_is_local_optimum():
    e, _ = simulate_garch(3000, 2e-6, 0.07, 0.90, seed=8)
    m = GARCH()
    p = m.fit_returns(e)
    x = (e - p.mu) * 100
    th = np.array([p.omega * 1e4, p.alpha, p.beta])
    f0 = _neg_loglik(th, x, np.var(x), False)
    assert -f0 + len(x) * np.log(100) == pytest.approx(p.loglik, rel=1e-9)
    for i in range(3):
        for sign in (-1, 1):
            th2 = th.copy()
            th2[i] *= 1 + sign * 0.03
            assert _neg_loglik(th2, x, np.var(x), False) >= f0 - 1e-6


def test_stationarity_constraint_binds_on_integrated_data():
    # 수준 이동이 있는 자료: 제약 없이 풀면 지속성이 1 을 넘기 쉽다
    rng = np.random.default_rng(2)
    e = np.concatenate([rng.standard_normal(700) * 0.005, rng.standard_normal(700) * 0.03])
    for M in (GARCH, GJRGARCH):
        p = M().fit_returns(e)
        assert p.persistence <= M.max_persistence + 1e-8
        assert p.omega > 0 and p.alpha >= 0 and p.beta >= 0
        assert np.isfinite(p.unconditional_variance) and p.unconditional_variance > 0


def test_garch_term_structure(stock):
    m = GARCH().fit(stock)
    p = m.params
    v = p.unconditional_variance
    f1, f21, f5000 = (m.forecast_variance(h) for h in (1, 21, 5000))
    assert min(f1, v) - 1e-15 <= f21 <= max(f1, v) + 1e-15  # 장기 평균 쪽으로 회귀
    assert f5000 == pytest.approx(v, rel=0.05)
    # 닫힌 꼴과 직접 합이 같다
    path = [v + p.persistence**k * (f1 - v) for k in range(21)]
    assert f21 == pytest.approx(np.mean(path), rel=1e-10)


def test_arch_package_crosscheck():
    arch = pytest.importorskip("arch")
    e, _ = simulate_garch(3000, 2e-6, 0.07, 0.90, 0.05, seed=9)
    ref = arch.arch_model(e * 100, mean="Constant", vol="GARCH", p=1, o=1, q=1).fit(disp="off")
    g = GJRGARCH().fit_returns(e)
    assert g.alpha == pytest.approx(ref.params["alpha[1]"], abs=0.01)
    assert g.gamma == pytest.approx(ref.params["gamma[1]"], abs=0.015)
    assert g.beta == pytest.approx(ref.params["beta[1]"], abs=0.02)


def test_har_fit_and_forecast(stock):
    m = HAR().fit(stock)
    b1 = m.coefficients(1)
    assert b1.shape == (4,)
    assert 0.3 < b1[1:].sum() < 1.05  # 지속성은 높지만 1 미만
    hist = m.variance_history(21)
    assert (hist > 0).all()
    assert 0.5 < m.forecast(21) / (log_returns(stock).std() * np.sqrt(252)) < 2.0
    # 직접 OLS 재현 (h=1)
    rv = m._rv.to_numpy()
    X = np.column_stack([np.ones(len(rv))] + [pd.Series(rv).rolling(k).mean() for k in (1, 5, 22)])
    t = np.arange(21, len(rv) - 1)
    ref, *_ = np.linalg.lstsq(X[t], rv[t + 1], rcond=None)
    np.testing.assert_allclose(b1, ref, rtol=1e-8)
    # 척도 조정: 표본 안 예측 평균이 수익률 제곱 평균과 비슷한 수준
    r2 = log_returns(stock) ** 2
    assert m.variance_history(1).mean() / r2.mean() == pytest.approx(1.0, abs=0.1)
    with pytest.raises(ValueError):
        HAR().fit(stock.iloc[:40])


def test_update_keeps_parameters_and_is_causal(stock):
    cut = 1000
    for name, m in default_models().items():
        m.fit(stock.iloc[:cut])
        before = m.variance_history(1).copy()
        m.update(stock)
        after = m.variance_history(1)
        assert len(after) > len(before)
        # 새 자료를 붙여도 과거 시점 예측은 그대로 (미래 자료가 새지 않는다)
        pd.testing.assert_series_equal(after.loc[before.index], before, check_names=False)


def test_models_track_true_variance():
    # 진짜 조건부 분산을 아는 모의자료에서 필터 결과가 그것을 따라간다
    e, s2 = simulate_garch(4000, 2e-6, 0.06, 0.92, seed=12)
    close = 100 * np.exp(np.cumsum(e))
    idx = pd.bdate_range("2010-01-01", periods=len(e))
    ohlc = pd.DataFrame({"open": close, "high": close, "low": close, "close": close}, index=idx)
    m = GARCH().fit(ohlc)
    est = m.variance_history(1).to_numpy()[200:-1]
    true_next = s2[2:][200:]  # variance_history[t] 는 t+1 의 분산
    assert np.corrcoef(est, true_next)[0, 1] > 0.97
    assert np.mean(est) / np.mean(true_next) == pytest.approx(1.0, abs=0.1)


def test_combined(stock):
    ms = default_models()
    c = Combined(list(ms.values()), "mean").fit(stock)
    v = [m.forecast_variance(21) for m in ms.values()]
    assert c.forecast_variance(21) == pytest.approx(np.mean(v))
    assert Combined(list(ms.values()), "max").forecast_variance(21) == pytest.approx(max(v))
    with pytest.raises(ValueError):
        Combined([], "median")
