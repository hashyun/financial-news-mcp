import numpy as np
import pytest

from rates_barbell import bondmath as bm


def test_par_bond_prices_at_100():
    assert bm.price(0.05, 10, 0.05) == pytest.approx(100.0, abs=1e-10)


def test_price_known_value():
    # 8% 반기 이표, 10년, 금리 10%: 4 x a(20, 5%) + 100 / 1.05^20 = 49.8488 + 37.6889
    assert bm.price(0.08, 10, 0.10) == pytest.approx(87.5378, abs=1e-4)


def test_zero_coupon_closed_forms():
    T, y = 7.0, 0.04
    assert bm.price(0.0, T, y) == pytest.approx(100 / 1.02**14)
    assert bm.macaulay_duration(0.0, T, y) == pytest.approx(T)
    assert bm.modified_duration(0.0, T, y) == pytest.approx(T / 1.02)
    assert bm.convexity(0.0, T, y) == pytest.approx(T * (T + 0.5) / 1.02**2)


def test_par_bond_duration_closed_form():
    # 액면가 채권: D_mod = (1 - (1 + y/2)^(-2T)) / y
    y, T = 0.06, 10
    assert bm.modified_duration(y, T, y) == pytest.approx((1 - (1 + y / 2) ** (-2 * T)) / y, rel=1e-12)


@pytest.mark.parametrize("c,T,y", [(0.03, 5, 0.04), (0.05, 30, 0.035), (0.02, 2.25, 0.03)])
def test_duration_convexity_dv01_match_numerical_derivatives(c, T, y):
    h = 1e-5
    p0, pu, pd_ = bm.price(c, T, y), bm.price(c, T, y + h), bm.price(c, T, y - h)
    assert bm.modified_duration(c, T, y) == pytest.approx(-(pu - pd_) / (2 * h) / p0, rel=1e-6)
    assert bm.convexity(c, T, y) == pytest.approx((pu - 2 * p0 + pd_) / h**2 / p0, rel=1e-4)
    bump = (bm.price(c, T, y - 5e-5) - bm.price(c, T, y + 5e-5))
    assert bm.dv01(c, T, y) == pytest.approx(bump, rel=1e-5)


def test_ytm_roundtrip_and_annual_freq():
    px = bm.price(0.045, 12, 0.0375, freq=1)
    assert bm.ytm_from_price(0.045, 12, px, freq=1) == pytest.approx(0.0375, abs=1e-10)


def test_second_order_approx_close_to_full_reprice():
    c, T, y, dy = 0.03, 10, 0.03, 0.01
    full = bm.price(c, T, y + dy) / bm.price(c, T, y) - 1
    approx = bm.price_change_approx(bm.modified_duration(c, T, y), bm.convexity(c, T, y), dy)
    first = -bm.modified_duration(c, T, y) * dy
    assert abs(approx - full) < 2e-4
    assert abs(approx - full) < abs(first - full) / 10


def test_convexity_from_duration():
    y = 0.03
    T = bm.par_maturity_for_duration(8.0, y)
    assert bm.modified_duration(y, T, y) == pytest.approx(8.0, abs=1e-8)
    assert bm.convexity_from_duration(8.0, y) == pytest.approx(bm.convexity(y, T, y))
    # 액면가 채권으로 못 만드는 긴 듀레이션은 무이표채 식
    assert bm.par_maturity_for_duration(40.0, 0.05) is None
    assert bm.convexity_from_duration(40.0, 0.05) == pytest.approx(40.0**2 + 40.0 / (2 * 1.025))
    assert np.isfinite(bm.convexity_from_duration(1.0, 0.0))
