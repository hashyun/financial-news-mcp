import numpy as np
import pytest

from rates_barbell import bondmath as bm
from rates_barbell.barbell import carry_roll_giveup, compare_barbell_bullet, duration_matched_weights
from rates_barbell.curve import STANDARD_SCENARIOS, NelsonSiegel
from rates_barbell.etf import Instrument, par_bond_instrument
from rates_barbell.scenarios import breakeven_yield_rise, horizon_pnl, scenario_grid

FLAT = lambda t: 0.04  # noqa: E731
STEEP = NelsonSiegel(0.045, -0.02, 0.0, 2.0)


def _bond_at_horizon_end(T, h, y, curve_y_end=None):
    """만기 T 액면가 채권을 h 년 뒤 시점의 D, C 로 표현 (완전 재평가 비교용)."""
    return Instrument("B", "bond", "KR", T, bm.modified_duration(y, T - h, y), bm.convexity(y, T - h, y), y)


@pytest.mark.parametrize("dy,tol", [(0.0, 1e-9), (0.001, 2e-5), (-0.001, 2e-5), (0.01, 3e-4), (-0.01, 3e-4), (0.02, 2e-3)])
def test_scenario_pnl_matches_full_repricing_flat_curve(dy, tol):
    T, h, y = 10.0, 0.5, 0.04
    inst = _bond_at_horizon_end(T, h, y)
    approx = horizon_pnl(inst, dy, h, FLAT)["total"]
    full = bm.horizon_return_full(y, T, y, y + dy, h)
    assert approx == pytest.approx(full, abs=tol)


def test_roll_down_matches_full_repricing_on_steep_curve():
    T, h = 10.0, 1.0
    y0 = STEEP(T)
    inst = _bond_at_horizon_end(T, h, y0)
    parts = horizon_pnl(inst, 0.0, h, STEEP)
    assert parts["roll"] > 0  # 우상향 곡선
    full = bm.horizon_return_full(y0, T, y0, STEEP(T - h), h)  # 곡선 불변: 금리가 곡선을 타고 내려옴
    assert parts["total"] == pytest.approx(full, abs=1.5e-4)
    # 충격까지 더한 경우
    full_up = bm.horizon_return_full(y0, T, y0, STEEP(T - h) + 0.01, h)
    assert horizon_pnl(inst, 0.01, h, STEEP)["total"] == pytest.approx(full_up, abs=6e-4)


def test_breakeven_makes_pnl_zero():
    inst = par_bond_instrument(10.0, STEEP)
    be = breakeven_yield_rise(inst, 0.5, STEEP)
    assert 0 < be["quadratic"] and be["linear"] < be["quadratic"]  # 컨벡시티만큼 여유가 더 있다
    assert horizon_pnl(inst, be["quadratic"], 0.5, STEEP)["total"] == pytest.approx(0.0, abs=1e-12)
    # carry 가 아주 크면 손실 구간이 없다
    rich = Instrument("X", "x", "KR", 30, 20.0, 600.0, 0.5)
    assert breakeven_yield_rise(rich, 1.0)["quadratic"] == np.inf


def test_scenario_grid_signs():
    insts = [par_bond_instrument(m, STEEP) for m in (2.0, 10.0, 30.0)]
    g = scenario_grid(insts, STANDARD_SCENARIOS, 0.5, {"KR": STEEP})
    assert (g["평행 +100bp"] < g["금리 불변"]).all() and (g["평행 -100bp"] > g["금리 불변"]).all()
    assert g["평행 +100bp"].is_monotonic_decreasing  # 듀레이션이 길수록 더 잃는다
    # 베어 스티프닝은 장기물이, 베어 플래트닝은 단기물이 평행 이동 대비 불리
    assert g.loc["PAR30Y", "베어 스티프닝"] < g.loc["PAR30Y", "베어 플래트닝"]


def test_duration_matched_weights():
    ws, wl = duration_matched_weights(2.0, 18.0, 8.0)
    assert ws + wl == pytest.approx(1.0)
    assert ws * 2.0 + wl * 18.0 == pytest.approx(8.0)
    with pytest.raises(ValueError):
        duration_matched_weights(2.0, 18.0, 20.0)


def test_barbell_has_same_duration_more_convexity():
    s, l, b = (par_bond_instrument(m, STEEP) for m in (2.0, 30.0, 10.0))
    cmp_ = compare_barbell_bullet(s, l, b, STANDARD_SCENARIOS, 0.5, {"KR": STEEP})
    assert cmp_.w_short * s.duration + cmp_.w_long * l.duration == pytest.approx(b.duration)
    assert cmp_.convexity_pickup > 0
    t = cmp_.table
    # 듀레이션이 같으니 평행 이동에서 차이는 컨벡시티 항과 carry 차이뿐: 양쪽 큰 이동에서 바벨이 상대적으로 유리
    base = t.loc["금리 불변", "diff"]
    assert t.loc["평행 +100bp", "diff"] > base and t.loc["평행 -100bp", "diff"] > base
    assert t.loc["평행 +100bp", "diff"] - base == pytest.approx(0.5 * cmp_.convexity_pickup * 1e-4)
    assert -base == pytest.approx(carry_roll_giveup(s, l, b, 0.5, {"KR": STEEP}))
    # 플래트닝은 바벨, 스티프닝은 불릿 편
    assert t.loc["불 플래트닝", "diff"] > t.loc["불 스티프닝", "diff"]
