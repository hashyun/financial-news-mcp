"""선도금리(닫힌 식 대조), 환율 층, 곡선별 충격."""
import numpy as np
import pytest

from rates_barbell import bondmath as bm
from rates_barbell.curve import (NelsonSiegel, forward_par_rate, forward_table, forward_zero_rate, implied_rise,
                                 par_discount_factors)
from rates_barbell.etf import Instrument
from rates_barbell.fx import cip_hedge_cost, fx_stats, hedge_cost_from_curves
from rates_barbell.scenarios import breakeven_table, market_shifts, scenario_grid, scenario_pnl, to_krw

STEEP = NelsonSiegel(0.045, -0.02, 0.01, 2.0)


@pytest.mark.parametrize("start,tenor", [(0.0, 5.0), (0.5, 10.0), (1.0, 1.0), (5.0, 5.0), (10.0, 20.0), (0.3, 2.0)])
def test_flat_par_curve_gives_flat_forwards(start, tenor):
    c = 0.04
    t, d = par_discount_factors(lambda x: c, 30.0)
    np.testing.assert_allclose(d, (1 + c / 2) ** (-2 * t), rtol=1e-12)  # 닫힌 식
    assert forward_par_rate(lambda x: c, start, tenor) == pytest.approx(c, abs=1e-12)


def test_forward_zero_rate_closed_form():
    assert forward_zero_rate(0.02, 1.0, 0.03, 2.0) == pytest.approx(1.03**2 / 1.02 - 1)
    assert forward_zero_rate(0.0, 0.0, 0.03, 5.0) == pytest.approx(0.03)
    f = forward_zero_rate(0.03, 5.0, 0.04, 10.0)  # 5y5y
    assert (1.03**5) * (1 + f) ** 5 == pytest.approx(1.04**10)
    with pytest.raises(ValueError):
        forward_zero_rate(0.02, 2.0, 0.03, 1.0)


def test_bootstrap_reprices_par_bonds_and_spot_is_zero_start_forward():
    t, d = par_discount_factors(STEEP, 30.0)
    for n in (1, 2, 7, 20, 60):
        c = STEEP(float(t[n - 1]))
        assert c / 2 * d[:n].sum() + d[n - 1] == pytest.approx(1.0, abs=1e-12)
        assert forward_par_rate(STEEP, 0.0, float(t[n - 1])) == pytest.approx(c, abs=1e-12)
    assert np.all(np.diff(d) < 0)


def test_forward_is_the_breakeven_against_cash():
    """금리가 선도금리대로 되면 보유 수익률은 보유기간 무위험 수익률과 같다 (Ilmanen 1995)."""
    T, h = 10.0, 0.5
    c = STEEP(T)
    t, d = par_discount_factors(STEEP, T)
    # h 시점: 방금 받은 쿠폰 + 남은 현금흐름을 선도 할인계수 d(t)/d(h) 로 평가
    value_h = 100 * c / 2 + (100 * c / 2 * d[1:].sum() + 100 * d[-1]) / d[0]
    assert value_h / 100 == pytest.approx(1 / d[0], abs=1e-12)
    # 같은 것을 금리로: 남은 9.5년 채권의 금리가 forward_par_rate(h, T - h) 가 되면 가격이 위와 같다
    f = forward_par_rate(STEEP, h, T - h)
    assert bm.price(c, T - h, f) == pytest.approx(value_h - 100 * c / 2, abs=0.02)
    # 우상향 곡선이면 선도금리가 현재 금리보다 높고 implied_rise 가 양수
    assert implied_rise(STEEP, h, T) > 0 and implied_rise(lambda x: 0.03, h, T) == pytest.approx(0.0, abs=1e-12)
    tab = forward_table(STEEP, [(1, 1), (5, 5), (10, 10), (20, 20)], max_tenor=30.0)
    assert [r["label"] for r in tab] == ["1y1y", "5y5y", "10y10y"]  # 20y20y 는 관측 범위 밖
    assert all(r["diff_bp"] == pytest.approx((r["forward"] - r["spot"]) * 1e4) for r in tab)


def test_breakeven_table_reports_curve_implied_rise():
    inst = Instrument("B", "b", "KR", 10.0, bm.modified_duration(STEEP(10.0), 10.0, STEEP(10.0)),
                      bm.convexity(STEEP(10.0), 10.0, STEEP(10.0)), STEEP(10.0))
    be = breakeven_table([inst], 0.5, {"KR": STEEP}).loc["B"]
    assert be["implied_bp"] == pytest.approx(implied_rise(STEEP, 0.5, 10.0) * 1e4)
    assert be["margin_bp"] == pytest.approx(be["breakeven_bp"] - be["implied_bp"]) and be["margin_bp"] > 0
    hedged = Instrument("H", "h", "KR", 10.0, inst.duration, inst.convexity, inst.ytm, currency="USD", hedged=True)
    be2 = breakeven_table([hedged], 0.5, {"KR": STEEP}, {"H": 0.01}).loc["H"]
    assert be2["hedge_cost"] == pytest.approx(0.005) and be2["breakeven_bp"] < be["breakeven_bp"]


def test_cip_hedge_cost_closed_form():
    # F/S = (1 + r_d t)/(1 + r_f t). 헤지 비용 = -(F/S - 1)/t
    r_f, r_d, t = 0.045, 0.03, 1.0
    fwd_premium = (1 + r_d * t) / (1 + r_f * t) - 1
    assert cip_hedge_cost(r_f, r_d, t) == pytest.approx(-fwd_premium / t)
    assert cip_hedge_cost(0.03, 0.03) == 0.0 and cip_hedge_cost(0.02, 0.03) < 0
    assert cip_hedge_cost(r_f, r_d, t, basis=0.002) == pytest.approx(-fwd_premium + 0.002)
    assert hedge_cost_from_curves(lambda x: 0.045, lambda x: 0.03) == pytest.approx(cip_hedge_cost(0.045, 0.03))


def test_fx_layer_adds_up():
    rng = np.random.default_rng(0)
    local, fx = 0.02 * rng.standard_normal(500), 0.05 * rng.standard_normal(500)
    krw = Instrument("K", "k", "KR", 3.0, 2.5, 8.0, 0.03)
    usd = Instrument("U", "u", "US", 3.0, 2.5, 8.0, 0.04, currency="USD")
    usd_h = Instrument("H", "h", "US", 3.0, 2.5, 8.0, 0.04, currency="USD", hedged=True)
    assert not krw.fx_exposed and usd.fx_exposed and not usd_h.fx_exposed
    np.testing.assert_allclose(to_krw(krw, local, fx, 0.01, 0.5), local)
    tot = to_krw(usd, local, fx, 0.01, 0.5)
    np.testing.assert_allclose(tot - local - fx - local * fx, 0.0, atol=1e-15)  # 현지 + 환율 + 교차항
    np.testing.assert_allclose(to_krw(usd_h, local, fx, 0.01, 0.5), local - 0.005)
    # 분산도 맞는다: var(합) = var(현지) + var(환율) + 2 cov (교차항은 작다)
    assert tot.var() == pytest.approx(local.var() + fx.var() + 2 * np.cov(local, fx, ddof=0)[0, 1], rel=0.01)
    # 시나리오 손익의 통화 성분
    p = scenario_pnl(usd, {2: 0}, 0.5, None, fx=0.10)
    assert p["total"] == pytest.approx((1 + p["local"]) * 1.10 - 1) and p["currency"] == pytest.approx(p["total"] - p["local"])
    assert scenario_pnl(usd_h, {2: 0}, 0.5, None, fx=0.10, hedge_cost=0.004)["currency"] == pytest.approx(-0.002)
    assert scenario_pnl(krw, {2: 0}, 0.5, None, fx=0.10)["currency"] == 0.0


def test_fx_stats():
    import pandas as pd
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2022-01-03", periods=600)
    e = pd.Series(0.01 * rng.standard_normal(600), index=idx)
    f = pd.Series(-0.5 * e.to_numpy() * 0.5 + 0.005 * np.sqrt(0.75) * rng.standard_normal(600), index=idx)
    s = fx_stats(f, e)
    assert s["vol"] == pytest.approx(0.005 * np.sqrt(252), rel=0.15) and -0.65 < s["corr_equity_full"] < -0.35
    assert np.isnan(fx_stats(f.iloc[:5], e)["vol"])


def test_per_market_shocks():
    kr = Instrument("K", "k", "KR", 10.0, 8.0, 70.0, 0.03)
    us = Instrument("U", "u", "US", 10.0, 8.0, 70.0, 0.04, currency="USD", hedged=True)
    spec = {"KR": {2: 50, 30: 50}, "US": {2: 150, 30: 150}}
    assert market_shifts(spec, "us") == {2: 150, 30: 150} and market_shifts({2: 10}, "KR") == {2: 10}
    assert scenario_pnl(kr, spec, 0.5)["duration"] == pytest.approx(-8.0 * 0.005)
    assert scenario_pnl(us, spec, 0.5)["duration"] == pytest.approx(-8.0 * 0.015)
    assert scenario_pnl(us, {"KR": {2: 50}}, 0.5)["duration"] == 0.0  # 그 곡선에 충격이 없으면 0
    both = scenario_pnl(us, {2: 50, 30: 50}, 0.5)["duration"]  # v1 형식: 모든 곡선에 같은 충격
    assert both == pytest.approx(scenario_pnl(kr, {2: 50, 30: 50}, 0.5)["duration"])
    g = scenario_grid([kr, us], {"따로": spec, "같이": {2: 50, 30: 50}}, 0.5)
    assert g.loc["U", "따로"] < g.loc["K", "따로"] - 0.06
