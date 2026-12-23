import numpy as np
import pandas as pd
import pytest

from rates_barbell import allocation as alloc
from rates_barbell.cli import main
from rates_barbell.curve import NelsonSiegel
from rates_barbell.etf import par_bond_instrument
from rates_barbell.report import DISCLAIMER, build_report, load_config, render_markdown

CURVE = NelsonSiegel(0.035, -0.005, 0.0, 2.0)
SHORT, LONG = par_bond_instrument(3.0, CURVE), par_bond_instrument(30.0, CURVE)
SCEN = [
    alloc.JointScenario("침체", -0.30, {2: -150, 10: -100, 30: -75}),
    alloc.JointScenario("인플레", -0.25, {2: 150, 10: 150, 30: 125}),
]


def test_loss_limit_constraint_is_satisfied_and_weight_is_minimal():
    limit, h = 0.15, 0.5
    mix = alloc.solve_barbell_mix(SHORT, LONG, SCEN, limit, h, {"KR": CURVE})
    assert mix.feasible and mix.worst_loss >= -limit
    assert mix.scenario_table["total"].min() == pytest.approx(mix.worst_loss)
    w = mix.weights
    assert sum(w.values()) == pytest.approx(1.0) and min(w.values()) >= 0
    # 손으로 다시 계산
    eq, ps, pl = alloc.leg_pnl_matrix(SHORT, LONG, SCEN, h, {"KR": CURVE})
    total = w["equity"] * eq + w["short"] * ps + w["long"] * pl
    assert total.min() == pytest.approx(mix.worst_loss)
    # 채권 비중을 1%p 줄이면 어떤 장단기 배합으로도 한도를 못 지킨다
    worst_less = max(alloc.portfolio_pnl(mix.bond_weight - 0.01, x, eq, ps, pl).min() for x in np.linspace(0, 1, 101))
    assert worst_less < -limit


def test_tighter_limit_needs_more_bonds_and_infeasible_is_flagged():
    a = alloc.solve_barbell_mix(SHORT, LONG, SCEN, 0.20, 0.5, {"KR": CURVE})
    b = alloc.solve_barbell_mix(SHORT, LONG, SCEN, 0.10, 0.5, {"KR": CURVE})
    assert b.bond_weight > a.bond_weight
    c = alloc.solve_barbell_mix(SHORT, LONG, SCEN, 0.05, 0.5, {"KR": CURVE}, max_bond_weight=0.3)
    assert not c.feasible and c.worst_loss < -0.05 and c.bond_weight <= 0.3
    # 침체 시나리오만 있으면 장기채가 답
    d = alloc.solve_barbell_mix(SHORT, LONG, SCEN[:1], 0.15, 0.5, {"KR": CURVE})
    assert d.long_share == 1.0 and d.bond_weight < a.bond_weight + 0.2
    fr = alloc.min_weight_frontier(SHORT, LONG, SCEN, 0.15, 0.5, [0.0, 0.5, 1.0], {"KR": CURVE})
    mix = alloc.solve_barbell_mix(SHORT, LONG, SCEN, 0.15, 0.5, {"KR": CURVE})
    assert np.nanmin(fr["min_bond_weight"]) >= mix.bond_weight - 1e-9


def test_rolling_correlation_and_regime():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2024-01-01", periods=300)
    a = pd.Series(rng.standard_normal(300), index=idx)
    b = 0.8 * a + 0.6 * pd.Series(rng.standard_normal(300), index=idx)
    roll = alloc.rolling_correlation(a, b, 63)
    reg = alloc.correlation_regime(roll)
    assert 0.6 < reg["current"] < 0.95 and str(reg["regime"]).startswith("양")
    assert str(alloc.correlation_regime(alloc.rolling_correlation(a, -b, 63))["regime"]).startswith("음")
    assert alloc.correlation_regime(pd.Series(dtype=float))["regime"] == "자료 부족"


def test_positive_correlation_makes_things_worse():
    s = alloc.correlation_sensitivity(-0.30, 0.4, 0.25, 0.12, 0.015, 0.15, 0.5, [-0.5, 0.0, 0.5])
    assert s["total"].is_monotonic_decreasing and s["var99"].is_monotonic_increasing
    assert s.loc[0.0, "bond_cond_return"] == pytest.approx(0.015)
    assert s.loc[0.5, "bond_cond_return"] == pytest.approx(0.015 + 0.5 * 0.12 / 0.25 * -0.30)
    # 필요한 비중으로 다시 계산하면 손익이 정확히 한도
    w = s.loc[-0.5, "required_weight"]
    assert (1 - w) * -0.30 + w * s.loc[-0.5, "bond_cond_return"] == pytest.approx(-0.15)
    assert s["required_weight"].is_monotonic_increasing


def test_build_report_demo_numbers():
    r = build_report(load_config(), demo=True)
    assert r.demo and r.mix.feasible and r.mix.worst_loss >= -r.loss_limit
    assert set(r.grid.index) == set(r.duration_table.index) and len(r.grid) == 7
    assert ((r.duration_table["empirical"] / r.duration_table["model"] - 1).abs() < 0.06).all()
    assert all(v < 1.0 for v in r.curve_rmse_bp.values())
    # 합성 데이터는 끝 구간에서 주식-채권 상관이 양수가 되도록 만들었다
    assert r.corr["current"] > 0.1
    md = render_markdown(r)
    assert DISCLAIMER in md and "nan" not in md.lower()


def test_cli_demo_writes_report(tmp_path, capsys):
    assert main(["report", "--demo", "--out", str(tmp_path)]) == 0
    files = list(tmp_path.glob("rates_barbell_*_demo.md"))
    assert len(files) == 1
    text = files[0].read_text(encoding="utf-8")
    assert DISCLAIMER in text and "손익분기" in text and "합성" in text
    assert "리포트 저장" in capsys.readouterr().out


def test_cli_without_config_explains(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["report"]) == 2
    assert "portfolio.local.yaml" in capsys.readouterr().err


def test_user_config_overrides(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("loss_limit: 0.25\nbond_barbell: {long: '148070'}\nrate_scenarios: {'내 시나리오': {2: 30, 10: 60}}\n", encoding="utf-8")
    cfg = load_config(p)
    assert cfg["loss_limit"] == 0.25 and cfg["bond_barbell"] == {"short": "114260", "long": "148070", "bullet": "148070"}
    cfg["bond_barbell"]["bullet"] = "439870"
    with pytest.raises(ValueError):
        build_report(cfg, demo=True)  # 불릿 듀레이션이 두 종목 사이에 있어야 한다
    cfg["bond_barbell"] = {"short": "114260", "long": "439870", "bullet": "148070"}
    r = build_report(cfg, demo=True)
    assert list(r.grid.columns) == ["금리 불변", "내 시나리오"]
    assert r.mix.bond_weight < build_report(load_config(), demo=True).mix.bond_weight
