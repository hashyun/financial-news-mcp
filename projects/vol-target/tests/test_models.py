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


# ---------------------------------------------------------------- v2: GARCH
def test_student_t_likelihood_recovers_dof():
    e, _ = simulate_garch(6000, 2e-6, 0.05, 0.90, 0.06, seed=31, nu=6.0)
    t = GJRGARCH(dist="t")
    p = t.fit_returns(e)
    assert p.dist == "t" and p.nu == pytest.approx(6.0, abs=1.2)
    assert p.alpha == pytest.approx(0.05, abs=0.025) and p.gamma == pytest.approx(0.06, abs=0.035)
    assert p.beta == pytest.approx(0.90, abs=0.03)
    n = GJRGARCH(dist="normal").fit_returns(e)
    assert np.isinf(n.nu)
    assert p.loglik > n.loglik + 50  # 두꺼운 꼬리 자료에서는 t 우도가 뚜렷이 크다
    # 정규 자료에서는 자유도가 크게 나온다
    e2, _ = simulate_garch(4000, 2e-6, 0.06, 0.90, seed=32)
    assert GARCH(dist="t").fit_returns(e2).nu > 20
    with pytest.raises(ValueError):
        GARCH(dist="cauchy")
    with pytest.raises(ValueError):
        simulate_garch(10, 1e-6, 0.05, 0.9, nu=2.0)


def test_loglik_obs_matches_scipy_t_density():
    from scipy import stats
    from vol_target.models import _loglik_obs

    rng = np.random.default_rng(0)
    e = rng.standard_normal(50)
    nu, s2 = 5.0, 1.7
    # alpha = beta = 0 이면 분산이 상수 omega
    ll = _loglik_obs(np.array([s2, 0.0, 0.0, nu]), e, s2, False, "t")
    scale = np.sqrt(s2 * (nu - 2) / nu)
    np.testing.assert_allclose(ll, stats.t.logpdf(e, nu, scale=scale), rtol=1e-10)
    lln = _loglik_obs(np.array([s2, 0.0, 0.0]), e, s2, False, "normal")
    np.testing.assert_allclose(lln, stats.norm.logpdf(e, scale=np.sqrt(s2)), rtol=1e-10)


def test_robust_standard_errors_match_sampling_spread():
    # 같은 과정에서 여러 번 뽑아 추정했을 때 추정값의 흩어짐과 샌드위치 표준오차가 비슷한지
    est, ses = [], []
    for seed in range(40):
        e, _ = simulate_garch(1500, 2e-6, 0.08, 0.88, seed=100 + seed)
        m = GARCH()
        p = m.fit_returns(e)
        se = m.standard_errors()
        if p.boundary or not np.isfinite(se["alpha"]):
            continue
        est.append((p.alpha, p.beta))
        ses.append((se["alpha"], se["beta"]))
    est, ses = np.array(est), np.array(ses)
    assert len(est) >= 30
    for j in range(2):
        ratio = np.median(ses[:, j]) / est[:, j].std()
        assert 0.6 < ratio < 1.6, ratio


def test_robust_vs_hessian_standard_errors():
    # 정규 자료: 샌드위치와 헤시안 표준오차가 비슷하다. 두꺼운 꼬리 자료의 가우시안 QMLE: 샌드위치가 더 크다.
    e, _ = simulate_garch(5000, 2e-6, 0.07, 0.90, seed=41)
    m = GARCH()
    m.fit_returns(e)
    rob, hes = m.standard_errors(), m.standard_errors("hessian")
    assert set(rob) == {"omega", "alpha", "beta"}
    for k in rob:
        assert rob[k] > 0 and 0.7 < rob[k] / hes[k] < 1.4
    et, _ = simulate_garch(5000, 2e-6, 0.07, 0.90, seed=42, nu=5.0)
    m = GARCH()
    m.fit_returns(et)
    assert m.standard_errors()["alpha"] > 1.2 * m.standard_errors("hessian")["alpha"]
    # t 우도면 nu 의 표준오차도 나온다
    mt = GJRGARCH(dist="t")
    mt.fit_returns(et)
    se = mt.standard_errors()
    assert set(se) == {"omega", "alpha", "beta", "gamma", "nu"} and 0.2 < se["nu"] < 2.0
    with pytest.raises(RuntimeError):
        GARCH().standard_errors()


def test_arch_package_standard_errors_and_t():
    arch = pytest.importorskip("arch")
    e, _ = simulate_garch(3000, 2e-6, 0.05, 0.90, 0.06, seed=9, nu=6.0)
    for dist in ("normal", "t"):
        ref = arch.arch_model(e * 100, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist=dist).fit(disp="off")
        g = GJRGARCH(dist=dist)
        p = g.fit_returns(e)
        se = g.standard_errors()  # arch 의 기본 cov_type="robust" 가 Bollerslev-Wooldridge
        assert p.loglik - len(e) * np.log(100) == pytest.approx(ref.loglikelihood, abs=1.0)
        for mine, theirs in (("alpha", "alpha[1]"), ("gamma", "gamma[1]"), ("beta", "beta[1]")):
            assert se[mine] == pytest.approx(ref.std_err[theirs], rel=0.15)
        if dist == "t":
            assert p.nu == pytest.approx(ref.params["nu"], rel=0.05)
            assert se["nu"] == pytest.approx(ref.std_err["nu"], rel=0.15)


def test_variance_targeting():
    e, _ = simulate_garch(6000, 2e-6, 0.07, 0.90, seed=51)
    m = GARCH(targeting=True)
    p = m.fit_returns(e)
    assert p.targeted and not p.boundary
    assert p.unconditional_variance == pytest.approx(np.var(e), rel=1e-9)  # 장기 분산 = 표본 분산
    assert p.alpha == pytest.approx(0.07, abs=0.02) and p.beta == pytest.approx(0.90, abs=0.03)
    assert set(m.standard_errors()) == {"alpha", "beta"}  # omega 는 추정하지 않는다
    free = GARCH().fit_returns(e)
    assert free.loglik >= p.loglik - 1e-6  # 제약이 하나 더 있으니 우도는 같거나 작다
    assert not free.targeted


def test_boundary_fit_is_refit_with_targeting_and_flagged():
    rng = np.random.default_rng(2)
    e = np.concatenate([rng.standard_normal(700) * 0.005, rng.standard_normal(700) * 0.03])
    for M in (GARCH, GJRGARCH):
        for dist in ("normal", "t"):
            p = M(dist=dist).fit_returns(e)
            assert p.boundary and p.targeted
            assert p.unconditional_variance == pytest.approx(np.var(e), rel=1e-6)
            assert p.persistence <= M.max_persistence + 1e-8
        raw = M(refit_on_boundary=False).fit_returns(e)
        assert not raw.boundary and not raw.targeted
    # 평범한 자료에서는 표시가 붙지 않는다
    ok, _ = simulate_garch(3000, 2e-6, 0.07, 0.90, seed=52)
    assert not GARCH().fit_returns(ok).boundary


def test_gjr_multi_step_forecast_matches_simulation(stock):
    # 닫힌 꼴 h일 평균 분산 예측을, 같은 모수로 앞으로 굴린 모의실험 평균과 비교
    m = GJRGARCH().fit(stock)
    p = m.params
    assert p.gamma > 0.01  # 비대칭이 실제로 있는 경우를 본다
    rng = np.random.default_rng(0)
    n_sim, h = 200_000, 21
    s2 = np.full(n_sim, m.forecast_variance(1))
    acc = np.zeros(n_sim)
    tot = np.zeros(n_sim)
    for _ in range(h):
        acc += s2
        e = np.sqrt(s2) * rng.standard_normal(n_sim)
        tot += e
        s2 = p.omega + (p.alpha + p.gamma * (e < 0)) * e**2 + p.beta * s2
    assert m.forecast_variance(h) == pytest.approx(acc.mean() / h, rel=0.01)
    assert m.forecast_variance(h) == pytest.approx(tot.var() / h, rel=0.03)  # h일 수익률의 분산 / h
    ts = m.term_structure((1, 5, 21))
    assert ts[1] == pytest.approx(m.forecast(1)) and set(ts) == {1, 5, 21}
    # 지속성에 gamma/2 를 빼먹으면 위와 달라진다
    wrong_p = p.alpha + p.beta
    v = p.omega / (1 - p.persistence)
    wrong = v + (m.forecast_variance(1) - v) * (1 - wrong_p**h) / (h * (1 - wrong_p))
    assert abs(wrong / (acc.mean() / h) - 1) > 0.01
    cv = m.conditional_variance()
    assert cv.iloc[1] == pytest.approx(m.variance_history(1).iloc[0])


def test_fit_series_on_returns(stock):
    r = log_returns(stock)
    a = GJRGARCH().fit(stock)
    b = GJRGARCH().fit_series(r)
    assert b.params.alpha == pytest.approx(a.params.alpha) and b.forecast(21) == pytest.approx(a.forecast(21))


# ---------------------------------------------------------------- v2: HAR
def test_log_har_bias_correction(stock):
    m = HAR(log=True).fit(stock)
    for h in (1, 21):
        b = m.coefficients(h)
        assert b.shape == (4,) and m._smear[h] > 1.0  # exp(잔차)의 평균은 1 보다 크다 (젠센)
        hist = m.variance_history(h)
        assert (hist > 0).all()
        rv = m._rv
        target = rv.rolling(h).mean().shift(-h)
        df = (hist / m._scale).to_frame("f").join(target.rename("y"), how="inner").dropna()
        ratio = df.iloc[:, 0].mean() / df.iloc[:, 1].mean()
        assert ratio == pytest.approx(1.0, abs=0.08)  # 보정 후 수준이 맞는다
        assert ratio / m._smear[h] < 0.97  # 보정이 없으면 아래로 치우친다
    with pytest.raises(ValueError):
        HAR(log=True, wls=True)


def test_har_leverage_and_wls(stock):
    # 합성 주식은 GJR 과정이라 음의 수익률 뒤에 분산이 더 커진다
    lev = HAR(log=True, leverage=True, name="lhar").fit(stock)
    b = lev.coefficients(1)
    assert b.shape == (6,) and lev.name == "lhar"
    assert b[4] < 0  # r^- = min(r, 0) 의 계수: 더 큰 하락일수록 다음 날 분산이 크다
    lvl = HAR(leverage=True).fit(stock)
    assert lvl.coefficients(1).shape == (5,) and lvl.coefficients(1)[4] > 0
    # WLS 직접 재현
    w = HAR(wls=True).fit(stock)
    bw = w.coefficients(1)
    rv = w._rv.to_numpy()
    X = w._X
    t = np.arange(21, len(rv) - 1)
    y = rv[t + 1]
    b0, *_ = np.linalg.lstsq(X[t], y, rcond=None)
    wt = 1.0 / np.maximum(X[t] @ b0, np.quantile(y, 0.10))
    ref, *_ = np.linalg.lstsq(X[t] * wt[:, None], y * wt, rcond=None)
    np.testing.assert_allclose(bw, ref, rtol=1e-8)
    assert not np.allclose(bw, b0)
    # 예측은 추정 표본에서 본 범위 안으로 막힌다
    for m in (lev, w):
        v = m.variance_history(1) / m._scale
        assert v.min() >= m._floor - 1e-18 and v.max() <= m._cap + 1e-18


def test_default_models_and_weighted_combination(stock):
    ms = default_models()
    assert list(ms) == ["ewma", "garch", "gjr", "har", "lhar"]
    assert ms["gjr"].dist == "t" and default_models("normal")["garch"].dist == "normal"
    assert ms["lhar"].log and ms["lhar"].leverage and ms["har"].wls
    for m in ms.values():
        m.fit(stock)
    w = {"ewma": 0.1, "garch": 0.2, "gjr": 0.3, "har": 0.0, "lhar": 0.4}
    c = Combined(list(ms.values()), "weights", w)
    ref = sum(w[k] * m.forecast_variance(21) for k, m in ms.items())
    assert c.name == "combo" and c.forecast_variance(21) == pytest.approx(ref)
    # 정규화되지 않은 가중치도 같은 답
    c2 = Combined(list(ms.values()), "weights", {k: 5 * v for k, v in w.items()})
    assert c2.forecast_variance(21) == pytest.approx(ref)
    with pytest.raises(ValueError):
        Combined(list(ms.values()), "weights")
    with pytest.raises(ValueError):
        Combined(list(ms.values()), "weights", {"ewma": 1.0})
