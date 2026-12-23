"""PCA 요인 복원, 결합 시뮬레이션이 심어 둔 상관을 되살리는지, 국면, 위험 척도."""
import numpy as np
import pandas as pd
import pytest

from rates_barbell import simulate as sim

TENORS = [1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0]
LEVEL = np.ones(7) / np.sqrt(7)
_s = np.array(TENORS) - np.mean(TENORS)
_s = _s - (_s @ LEVEL) * LEVEL
SLOPE = _s / np.linalg.norm(_s)


def _planted(n=3000, rho=-0.5, seed=0, sig_level=6e-4, sig_slope=2e-4, sig_eq=0.012, rho2=None):
    """주식 수익률과 금리 수준 요인의 일간 상관이 rho 인 자료. rho2 를 주면 뒤 절반은 rho2."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 4))
    r = np.full(n, rho) if rho2 is None else np.where(np.arange(n) < n // 2, rho, rho2)
    lvl = sig_level * z[:, 0]
    eq = sig_eq * (r * z[:, 0] + np.sqrt(1 - r**2) * z[:, 1])
    slp = sig_slope * z[:, 2]
    idx = pd.bdate_range("2012-01-02", periods=n)
    dy = pd.DataFrame(np.outer(lvl, LEVEL) + np.outer(slp, SLOPE) + 1e-6 * rng.standard_normal((n, 7)), index=idx, columns=TENORS)
    fx = pd.Series(0.004 * (-0.4 * (eq / sig_eq) + np.sqrt(1 - 0.16) * z[:, 3]), index=idx)
    return pd.Series(eq, index=idx), dy, fx


def test_pca_recovers_planted_level_and_slope():
    _, dy, _ = _planted()
    p = sim.pca_yield_factors(dy, 3)
    assert abs(p.loadings[0] @ LEVEL) > 0.999 and abs(p.loadings[1] @ SLOPE) > 0.999
    assert p.loadings[0].sum() > 0 and p.loadings[1][-1] > p.loadings[1][0]  # 부호 규약
    np.testing.assert_allclose(p.loadings @ p.loadings.T, np.eye(3), atol=1e-10)
    share = 6e-4**2 / (6e-4**2 + 2e-4**2)
    assert p.explained[0] == pytest.approx(share, abs=0.01) and p.explained[:2].sum() > 0.999
    # 요인 점수 → 금리 변화 복원
    centered = dy.to_numpy() - dy.to_numpy().mean(axis=0)
    np.testing.assert_allclose(p.reconstruct(p.scores.to_numpy()[:, :2] @ np.eye(2, 3)), centered, atol=2e-5)
    assert sim.pca_yield_factors(dy[[2.0, 10.0]], 3).loadings.shape == (2, 2)  # 요인 수는 만기 수를 넘지 않는다


@pytest.mark.parametrize("vol_mode", ["none", "longrun", "blend"])
def test_simulation_reproduces_planted_correlation_and_scale(vol_mode):
    eq, dy, fx = _planted(rho=-0.5)
    pcas = {"KR": sim.pca_yield_factors(dy, 2)}
    daily = sim.build_daily_frame(eq, fx, pcas)
    H = 60
    r = sim.simulate_joint(daily, pcas, H, n_paths=6000, block=5, seed=3, vol_mode=vol_mode)
    assert np.corrcoef(r.equity, r.level("KR"))[0, 1] == pytest.approx(-0.5, abs=0.05)
    assert np.corrcoef(r.equity, r.fx)[0, 1] == pytest.approx(-0.4, abs=0.05)
    tol = 0.08 if vol_mode != "blend" else 0.2  # blend 는 현재 변동성이 섞여 조금 다를 수 있다
    assert r.equity.std() == pytest.approx(0.012 * np.sqrt(H), rel=tol)
    assert r.level("KR").std() == pytest.approx(6e-4 * np.sqrt(H) / np.sqrt(7), rel=tol)
    assert abs(r.equity.mean()) < 0.01 and abs(r.dy["KR"].mean()) < 2e-4  # 중심 0
    assert r.dy["KR"].shape == (6000, 7) and list(r.tenors["KR"]) == TENORS
    # 기울기 요인도 살아 있다: 30년 - 1년 변화의 표준편차
    twist = r.dy["KR"][:, -1] - r.dy["KR"][:, 0]
    assert twist.std() == pytest.approx(2e-4 * np.sqrt(H) * (SLOPE[-1] - SLOPE[0]), rel=tol)
    again = sim.simulate_joint(daily, pcas, H, n_paths=6000, block=5, seed=3, vol_mode=vol_mode)
    np.testing.assert_array_equal(r.equity, again.equity)  # 시드 고정
    drift = sim.simulate_joint(daily, pcas, H, n_paths=6000, block=5, seed=3, vol_mode=vol_mode, equity_drift=0.03)
    np.testing.assert_allclose(drift.equity, (1 + r.equity) * 1.03 - 1)


def test_regimes_separate_hedge_from_comove_and_mirror_when_missing():
    eq, dy, fx = _planted(n=3000, rho=0.5, rho2=-0.5)  # 앞: 금리와 +상관(채권이 헤지), 뒤: 동반 하락
    pcas = {"KR": sim.pca_yield_factors(dy, 2)}
    daily = sim.build_daily_frame(eq, fx, pcas)
    labels = sim.regime_labels(daily["eq"], -dy[10.0], 63, 0.1)
    assert (labels.iloc[100:1400] == sim.HEDGE).mean() > 0.95 and (labels.iloc[1600:] == sim.COMOVE).mean() > 0.95
    assert labels.iloc[:62].isna().all()
    out = sim.simulate_regimes(daily, pcas, labels, 60, n_paths=4000, block=5, seed=1, vol_mode="longrun")
    c = {k: np.corrcoef(v.equity, -v.level("KR"))[0, 1] for k, v in out.items()}  # 주식 대 채권 수익률
    assert c[sim.HEDGE] == pytest.approx(-0.5, abs=0.07) and c[sim.COMOVE] == pytest.approx(0.5, abs=0.07)
    assert abs(c[sim.POOLED]) < 0.12 and not out[sim.HEDGE].mirrored and not out[sim.COMOVE].mirrored
    # 일간 변동성은 국면과 무관하게 같은 목표값. 누적 변동성은 표본의 며칠짜리 자기상관을 물려받아 조금 다를 수 있다
    assert out[sim.HEDGE].equity.std() == pytest.approx(out[sim.COMOVE].equity.std(), rel=0.15)
    one = {k: sim.simulate_joint(daily, pcas, 60, n_paths=4000, block=1, seed=1, vol_mode="longrun",
                                 in_pool=(labels.reindex(daily.index) == k).to_numpy()).equity.std() for k in (sim.HEDGE, sim.COMOVE)}
    assert one[sim.HEDGE] == pytest.approx(one[sim.COMOVE], rel=0.05)  # 구간 길이 1 이면 자기상관이 빠져 같아진다
    # 동반 하락 표본이 없으면 헤지 표본의 금리 부호를 뒤집어 만든다
    eq2, dy2, fx2 = _planted(n=1500, rho=0.5, seed=5)
    p2 = {"KR": sim.pca_yield_factors(dy2, 2)}
    d2 = sim.build_daily_frame(eq2, fx2, p2)
    l2 = sim.regime_labels(d2["eq"], -dy2[10.0], 63, 0.1)
    o2 = sim.simulate_regimes(d2, p2, l2, 60, n_paths=4000, block=5, seed=1, vol_mode="none")
    assert o2[sim.COMOVE].mirrored and not o2[sim.HEDGE].mirrored
    assert np.corrcoef(o2[sim.COMOVE].equity, -o2[sim.COMOVE].level("KR"))[0, 1] == pytest.approx(0.5, abs=0.07)
    # 국면 표본이 둘 다 모자라도 방향은 맞춘다
    o3 = sim.simulate_regimes(d2.iloc[:150], p2, l2, 20, min_regime_days=10_000, n_paths=3000, seed=1, vol_mode="none")
    assert o3[sim.COMOVE].mirrored and np.corrcoef(o3[sim.COMOVE].equity, -o3[sim.COMOVE].level("KR"))[0, 1] > 0.2
    assert np.corrcoef(o3[sim.HEDGE].equity, -o3[sim.HEDGE].level("KR"))[0, 1] < -0.2


def test_bootstrap_indices_stay_in_pool_and_are_uniform():
    rng = np.random.default_rng(0)
    pool = np.zeros(500, dtype=bool)
    pool[50:120] = pool[300:330] = True  # 떨어진 두 구간
    pos = sim.stationary_bootstrap_indices(pool, 5000, 40, 8, rng)
    assert pos.shape == (5000, 40) and pool[pos].all()
    counts = np.bincount(pos.ravel(), minlength=500)[pool]
    assert counts.min() > 0.85 * counts.mean() and counts.max() < 1.15 * counts.mean()  # 구간 끝 쏠림 없음
    step = np.diff(pos, axis=1)
    assert 0.8 < (step == 1).mean() < 0.9  # 평균 구간 길이 8 → 이어갈 확률 7/8 (이음매 제외)
    with pytest.raises(ValueError):
        sim.stationary_bootstrap_indices(np.zeros(10, dtype=bool), 5, 5, 3, rng)


def test_var_es_definitions():
    pnl = -np.arange(1, 101) / 100.0  # 손실 1% ... 100%
    assert sim.var_es(pnl, 0.95) == (pytest.approx(0.96), pytest.approx(0.98))
    assert sim.var_es(pnl, 0.99) == (pytest.approx(1.0), pytest.approx(1.0))
    rng = np.random.default_rng(2)
    x = rng.standard_normal((4, 3, 20000))
    v, e = sim.es_lastaxis(x, 0.95)
    assert v[1, 2] == pytest.approx(sim.var_es(x[1, 2], 0.95)[0]) and e[1, 2] == pytest.approx(sim.var_es(x[1, 2], 0.95)[1])
    assert e.mean() == pytest.approx(2.0627, abs=0.03) and v.mean() == pytest.approx(1.6449, abs=0.03)  # 정규분포 값
    assert (e >= v).all()


def test_ewma_and_rank_pairing():
    rng = np.random.default_rng(4)
    x = np.concatenate([0.01 * rng.standard_normal((500, 1)), 0.03 * rng.standard_normal((500, 1))])
    sig, nxt = sim.ewma_vol(x, 0.94)
    assert sig[400, 0] == pytest.approx(0.01, rel=0.3) and nxt[0] == pytest.approx(0.03, rel=0.3)
    s2 = 0.94 * sig[10, 0] ** 2 + 0.06 * x[10, 0] ** 2
    assert sig[11, 0] ** 2 == pytest.approx(s2)  # 점화식
    a, b = rng.standard_t(4, 5000), rng.exponential(1.0, 5000)
    for rho in (-0.6, 0.0, 0.6):
        ia, ib = sim.rank_pairing(a, b, rho, np.random.default_rng(9))
        np.testing.assert_array_equal(np.sort(a[ia]), np.sort(a))  # 주변분포 그대로
        np.testing.assert_array_equal(np.sort(b[ib]), np.sort(b))
        ra, rb = np.argsort(np.argsort(a[ia])), np.argsort(np.argsort(b[ib]))
        assert np.corrcoef(ra, rb)[0, 1] == pytest.approx(6 / np.pi * np.arcsin(rho / 2), abs=0.03)  # Spearman
