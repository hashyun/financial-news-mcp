import numpy as np
import pytest

from rates_barbell.curve import (NelsonSiegel, fit_nelson_siegel, key_rate_durations, key_rate_shock,
                                 scenario_shift)


def test_nelson_siegel_limits():
    ns = NelsonSiegel(0.04, -0.01, 0.005, 2.0)
    assert ns(1e-9) == pytest.approx(0.03, abs=1e-6)  # 단기 끝 = b0 + b1
    assert ns(1e4) == pytest.approx(0.04, abs=1e-5)  # 장기 끝 = b0


def test_nelson_siegel_recovery_exact():
    true = NelsonSiegel(0.035, -0.012, 0.008, 2.4)
    tau = np.array([0.25, 1, 2, 3, 5, 7, 10, 20, 30])
    fit = fit_nelson_siegel(tau, true(tau))
    assert fit.lam == pytest.approx(2.4, abs=1e-3)
    assert [fit.beta0, fit.beta1, fit.beta2] == pytest.approx([0.035, -0.012, 0.008], abs=1e-5)


def test_nelson_siegel_recovery_with_noise_and_fixed_lambda():
    true = NelsonSiegel(0.03, -0.01, -0.004, 1.8)
    tau = np.array([1, 2, 3, 5, 10, 20, 30.0])
    y = true(tau) + np.random.default_rng(0).normal(0, 2e-5, len(tau))
    fit = fit_nelson_siegel(tau, y)
    assert np.max(np.abs(fit(tau) - true(tau))) < 5e-5
    fixed = fit_nelson_siegel(tau, true(tau), lam=1.8)
    assert fixed.beta0 == pytest.approx(0.03, abs=1e-10)
    # 만기 3개면 lambda 는 기본값으로 고정되고 관측점을 정확히 지난다
    few = fit_nelson_siegel(tau[[2, 4, 6]], true(tau[[2, 4, 6]]))
    assert few(10.0) == pytest.approx(true(10.0), abs=1e-10)


def test_scenario_shift_interpolates_and_extrapolates_flat():
    nodes = {2: 100, 10: 50, 30: 25}
    assert scenario_shift(nodes, 2) == pytest.approx(0.01)
    assert scenario_shift(nodes, 6) == pytest.approx(0.0075)
    assert scenario_shift(nodes, 0.5) == pytest.approx(0.01)
    assert scenario_shift(nodes, 40) == pytest.approx(0.0025)


def test_key_rate_shocks_sum_to_parallel():
    keys = [2, 5, 10, 30]
    tau = np.array([0.5, 2, 3, 7, 10, 18, 30, 40])
    total = sum(key_rate_shock(tau, k, keys, bp=1.0) for k in keys)
    assert total == pytest.approx(np.full(len(tau), 1e-4))
    krd = key_rate_durations(7.0, 6.2, keys)
    assert sum(krd.values()) == pytest.approx(6.2)
    assert krd[5.0] == pytest.approx(6.2 * 0.6) and krd[2.0] == 0.0
