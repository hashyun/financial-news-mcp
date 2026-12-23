"""시나리오 한도 + ES 한도를 한 가지 기준으로 푸는 배합, carry 대 헤지 표, 상관 민감도."""
import numpy as np
import pytest

from rates_barbell import allocation as alloc
from rates_barbell import simulate as sim
from rates_barbell.curve import NelsonSiegel
from rates_barbell.etf import Instrument, par_bond_instrument
from rates_barbell.scenarios import scenario_pnl

CURVE = NelsonSiegel(0.035, -0.005, 0.0, 2.0)
SHORT, LONG = par_bond_instrument(3.0, CURVE), par_bond_instrument(30.0, CURVE)
SCEN = [
    alloc.JointScenario("침체", -0.30, {2: -150, 10: -100, 30: -75}),
    alloc.JointScenario("인플레", -0.25, {2: 150, 10: 150, 30: 125}),
]
H = 0.5
TENORS = np.array([1.0, 3.0, 10.0, 30.0])


def _sim(rho, n=4000, seed=0, sig_e=0.18, sig_y=0.006):
    """주식과 금리 수준의 상관이 rho 인 보유기간 말 표본 (평행 이동만)."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 2))
    e = sig_e * z[:, 0]
    lvl = sig_y * (rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1])
    return sim.SimResult("x", e, np.zeros(n), {"KR": np.outer(lvl, np.ones(4))}, {"KR": TENORS}, n)


def _legs(r):
    return r.equity, alloc.sim_instrument_returns(SHORT, r, H, CURVE), alloc.sim_instrument_returns(LONG, r, H, CURVE)


def _evaluator(sims, scen=SCEN, **kw):
    legs = alloc.leg_pnl_matrix(SHORT, LONG, scen, H, {"KR": CURVE}) if scen else (np.array([]),) * 3
    return alloc.MixEvaluator(SHORT, LONG, legs, [s.name for s in scen], sims, 0.15, **kw)


SIMS = {sim.HEDGE: _legs(_sim(+0.5, seed=1)), sim.COMOVE: _legs(_sim(-0.5, seed=2))}  # 금리와 +상관 = 채권이 헤지


def test_sim_and_scenario_use_the_same_pnl_formula():
    shift = {2: 80, 10: 120, 30: 160}
    dy = np.interp(TENORS, [2, 10, 30], [0.008, 0.012, 0.016])[None, :]
    one = sim.SimResult("x", np.array([0.0]), np.array([0.07]), {"KR": dy, "US": dy}, {"KR": TENORS, "US": TENORS}, 1)
    lad = Instrument("L", "l", "KR", 10.0, 8.0, 80.0, 0.03, rungs=((3.0, 0.5, 2.8, 9.0), (30.0, 0.5, 13.2, 151.0)))
    usd = Instrument("U", "u", "US", 10.0, 8.0, 80.0, 0.04, currency="USD")
    hed = Instrument("H", "h", "US", 10.0, 8.0, 80.0, 0.04, currency="USD", hedged=True)
    for inst, cost in ((SHORT, 0.0), (LONG, 0.0), (lad, 0.0), (usd, 0.0), (hed, 0.006)):
        a = alloc.sim_instrument_returns(inst, one, H, CURVE, cost)[0]
        assert a == pytest.approx(scenario_pnl(inst, shift, H, CURVE, fx=0.07, hedge_cost=cost)["total"], abs=1e-12)


def test_solver_satisfies_es_and_scenario_limits_with_minimal_bond_weight():
    ev = _evaluator(SIMS, es_limit=0.12, es_level=0.95)
    mix = ev.solve()
    assert mix.feasible and mix.usage <= 1.0 + 1e-12
    w, x = mix.bond_weight, mix.long_share
    # 손으로 다시 계산: 두 국면의 ES 와 시나리오 최악이 모두 한도 안
    for name, (E, S, L) in SIMS.items():
        p = (1 - w) * E + w * ((1 - x) * S + x * L)
        k = int(np.ceil(0.05 * len(p)))
        es = -np.sort(p)[:k].mean()
        assert es <= 0.12 + 1e-12 and es == pytest.approx(mix.risk[name]["es95"])
        assert mix.risk[name]["es99"] >= mix.risk[name]["es95"] >= mix.risk[name]["var95"]
    assert mix.worst_loss >= -0.15 and mix.scenario_table["total"].min() == pytest.approx(mix.worst_loss)
    assert sum(mix.weights.values()) == pytest.approx(1.0)
    # 한도 사용률은 두 비율 중 큰 값
    ratios = [-mix.worst_loss / 0.15] + [mix.risk[n]["es95"] / 0.12 for n in SIMS]
    assert mix.usage == pytest.approx(max(ratios))
    # 채권 비중을 한 칸 줄이면 어떤 장단기 배합으로도 한도를 못 지킨다
    assert all(ev.usage(w - 0.01, float(xx))[0] > 1.0 for xx in ev.xs)
    # 여기서는 ES 가 시나리오보다 빡빡하다 → 묶인 제약이 ES 로 표시된다
    assert mix.binding.startswith("ES95")


def test_one_criterion_everywhere():
    ev = _evaluator(SIMS, es_limit=0.12, base=(0.014, 0.016))
    mix = ev.solve()
    xs = [0.0, 0.25, 0.5, 0.75, 1.0]
    fr = ev.frontier(xs, mix.bond_weight, {"rate_up": (-0.01, -0.15)})
    # 장기 비중별 최소 채권 비중의 최솟값은 제안 비중보다 작을 수 없다 (같은 기준이므로)
    assert np.nanmin(fr["min_bond_weight"]) >= mix.bond_weight - 1e-9
    for x, row in fr.iterrows():
        if np.isfinite(row["min_bond_weight"]):
            assert ev.usage(row["min_bond_weight"], x)[0] <= 1 + 1e-12
            assert row["min_bond_weight"] == 0 or ev.usage(row["min_bond_weight"] - 0.01, x)[0] > 1
        assert row["usage"] == pytest.approx(ev.usage(mix.bond_weight, x)[0])
        assert row["es_hedge"] == pytest.approx(ev.risk(mix.bond_weight, x)["hedge"]["es"])
    # carry 는 장기 비중에 따라 늘고, 금리 상승 손실도 는다: 맞바꿈이 표에 보인다
    assert fr["carry"].is_monotonic_increasing and fr["rate_up"].is_monotonic_decreasing
    assert fr.loc[1.0, "port_carry"] == pytest.approx(mix.bond_weight * 0.016)
    # 헤지 국면에서는 장기채가 주식 급락 때 벌고, 동반 하락 국면에서는 잃는다
    assert fr["hedge_hedge"].is_monotonic_increasing and fr["hedge_comove"].is_monotonic_decreasing
    assert fr.loc[1.0, "hedge_hedge"] > 0.05 and fr.loc[1.0, "hedge_comove"] < 0


def test_constraint_choice_changes_the_answer():
    hedge_only = _evaluator(SIMS, scen=[], es_limit=0.12, constraint=[sim.HEDGE]).solve()
    comove_only = _evaluator(SIMS, scen=[], es_limit=0.12, constraint=[sim.COMOVE]).solve()
    both = _evaluator(SIMS, scen=[], es_limit=0.12).solve()
    assert hedge_only.long_share > 0.3 > comove_only.long_share  # 헤지 국면이면 장기채를 섞는 것이 답
    assert hedge_only.bond_weight < comove_only.bond_weight <= both.bond_weight
    assert not _evaluator(SIMS, es_limit=0.01).solve().feasible
    with pytest.raises(ValueError):
        alloc.MixEvaluator(SHORT, LONG, (np.array([]),) * 3, [], {}, 0.15).usage(0.5, 0.5)


def test_scenario_only_matches_v1_solver():
    v1 = alloc.solve_barbell_mix(SHORT, LONG, SCEN, 0.15, H, {"KR": CURVE}, step=0.01)
    v2 = _evaluator({}, step_x=0.01).solve()
    assert v2.bond_weight == pytest.approx(v1.bond_weight) and v2.long_share == pytest.approx(v1.long_share)
    assert v2.worst_loss == pytest.approx(v1.worst_loss) and v2.binding.startswith("시나리오")


def test_correlation_sweep_uses_same_criterion_and_is_monotone():
    pooled = _legs(_sim(0.0, seed=3))
    ev = _evaluator({sim.POOLED: pooled}, es_limit=0.12, constraint=[sim.POOLED])
    mix = ev.solve()
    sw = alloc.correlation_sweep(ev, sim.POOLED, [-0.6, -0.3, 0.0, 0.3, 0.6], mix.bond_weight, 0.5)
    # 주식-장기채 상관이 높을수록 (같이 빠질수록) ES 가 크다
    assert sw["es"].is_monotonic_increasing
    assert np.allclose(sw["realized"], [6 / np.pi * np.arcsin(r / 2) for r in sw.index], atol=0.04)
    assert sw.loc[0.6, "min_bond_weight"] >= sw.loc[-0.6, "min_bond_weight"]
    assert sw.loc[-0.6, "long_share"] > sw.loc[0.6, "long_share"]
    assert list(sw["within_limit"]) == [bool(e <= 0.12) for e in sw["es"]]


def test_joint_scenario_config_formats():
    a = alloc.joint_scenario_from_config({"name": "a", "equity": -0.2, "shifts_bp": {2: 50}})
    assert a.shifts_bp == {2: 50} and a.fx == 0.0
    b = alloc.joint_scenario_from_config({"name": "b", "equity": -0.2, "shifts_bp": {2: 50}, "shifts_bp_us": {2: 90}, "fx": 0.1})
    assert b.shifts_bp == {"KR": {2: 50}, "US": {2: 90}} and b.fx == 0.1
    us = Instrument("U", "u", "US", 5.0, 4.0, 20.0, 0.04, currency="USD")
    eq, ps, pl = alloc.leg_pnl_matrix(SHORT, us, [b], H, {"KR": CURVE})
    assert pl[0] == pytest.approx(scenario_pnl(us, {2: 90}, H, None, fx=0.1)["total"])
    assert ps[0] == pytest.approx(scenario_pnl(SHORT, {2: 50}, H, CURVE)["total"])
