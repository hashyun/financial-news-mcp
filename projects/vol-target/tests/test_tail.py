import numpy as np
import pandas as pd
import pytest
from scipy import stats

from vol_target.data import simulate_garch
from vol_target.models import GARCH, GJRGARCH
from vol_target.sizing import es_multiplier, loss_multiplier, var_multiplier
from vol_target.tail import choose_dof, fhs_loss_multiplier, fit_t_dof, hill_tail_index


def test_fit_t_dof_recovers_degrees_of_freedom():
    rng = np.random.default_rng(0)
    for nu in (4.0, 8.0):
        est, se = fit_t_dof(rng.standard_t(nu, 20_000) * 3.0 + 1.0)  # 위치·척도는 표준화로 사라진다
        assert est == pytest.approx(nu, rel=0.15)
        assert 0 < se < 0.2 * nu
    est, se = fit_t_dof(rng.standard_normal(5000))
    assert est > 30  # 정규 자료: 자유도가 크게 나온다


def test_hill_estimator():
    rng = np.random.default_rng(1)
    pareto = -(rng.pareto(3.0, 50_000) + 1.0)  # 손실 쪽 꼬리지수 3 인 정확한 파레토
    a, se, k = hill_tail_index(pareto, frac=0.05)
    assert a == pytest.approx(3.0, rel=0.06) and k == 2500 and se == pytest.approx(a / np.sqrt(k))
    right, _, _ = hill_tail_index(-pareto, side="right")
    assert right == pytest.approx(a)
    # t 분포에서는 낮게 치우친다 (리포트에 적은 주의의 근거)
    hs = [hill_tail_index(rng.standard_t(8.0, 2500))[0] for _ in range(60)]
    assert 2.8 < np.mean(hs) < 5.0
    assert np.isnan(hill_tail_index(np.ones(5))[0])


def test_choose_dof_floor_and_cap():
    assert choose_dof(2.3) == 3.0 and choose_dof(7.5) == 7.5 and choose_dof(400.0) == 30.0
    assert choose_dof(float("nan")) == 3.0 and choose_dof(2.3, floor=4.0) == 4.0
    # 바닥을 두는 이유: 분산 1 로 맞춘 t 의 ES 배수는 자유도가 2 에 가까워지면 다시 작아진다
    m = [es_multiplier(0.975, "t", d) for d in (2.2, 3.0, 5.0, 30.0)]
    assert m[1] > m[0] and m[1] > m[2] > m[3] > es_multiplier(0.975, "normal")
    assert loss_multiplier(0.99, "t", 5.0, "var") == var_multiplier(0.99, "t", 5.0)
    assert loss_multiplier(0.975, "normal", 5.0, "es") == es_multiplier(0.975, "normal")


def test_fhs_multiplier_iid_normal_matches_closed_form():
    # 변동성이 일정하고 충격이 정규면 h일 손실 배수는 정규 ES 배수와 같아야 한다
    rng = np.random.default_rng(2)
    r = pd.Series(rng.standard_normal(4000) * 0.01)
    m = GARCH(targeting=True).fit_series(r)
    out = fhs_loss_multiplier(m, h=21, confidence=0.975, measure="es", n_sims=40_000, seed=1)
    assert out["multiplier"] == pytest.approx(es_multiplier(0.975, "normal"), rel=0.04)
    assert out["sim_vol_ann"] == pytest.approx(out["forecast_vol_ann"], rel=0.03)
    v = fhs_loss_multiplier(m, h=21, confidence=0.99, measure="var", n_sims=40_000, seed=1)
    assert v["multiplier"] == pytest.approx(stats.norm.ppf(0.99), rel=0.04)


def test_fhs_multiplier_reflects_garch_dynamics_and_fat_tails():
    e, _ = simulate_garch(5000, 2e-6, 0.10, 0.85, 0.08, seed=3, nu=5.0)
    m = GJRGARCH(dist="t").fit_series(pd.Series(e))
    es = fhs_loss_multiplier(m, h=21, confidence=0.975, measure="es", seed=0)
    var = fhs_loss_multiplier(m, h=21, confidence=0.975, measure="var", seed=0)
    assert es["multiplier"] > var["multiplier"] > 1.5
    assert es["multiplier"] > es_multiplier(0.975, "normal")  # 변동성이 움직이면 h일 분포의 꼬리가 정규보다 두껍다
    # 모의 변동성은 닫힌 꼴 h일 예측과 맞는다 (다기간 예측식의 또 다른 확인)
    assert es["sim_vol_ann"] == pytest.approx(es["forecast_vol_ann"], rel=0.05)
    again = fhs_loss_multiplier(m, h=21, confidence=0.975, measure="es", seed=0)
    assert again["multiplier"] == es["multiplier"]
    with pytest.raises(RuntimeError):
        fhs_loss_multiplier(GARCH(), h=5)
