from pathlib import Path

import numpy as np
import pytest
import yaml

from risk_attribution import cli
from risk_attribution.analysis import run_analysis
from risk_attribution.report import DISCLAIMER, render_markdown


@pytest.fixture(scope="module")
def demo():
    return run_analysis(cli._demo_config())


def test_demo_analysis_is_internally_consistent(demo):
    a = demo
    assert a.weights.sum() + a.cash == pytest.approx(1.0)
    assert a.holdings["vol_pct"].sum() == pytest.approx(1.0) and a.holdings["es_pct"].sum() == pytest.approx(1.0)
    assert a.holdings["vol_contribution"].sum() == pytest.approx(a.model_vol)
    assert a.holdings["es_contribution"].sum() == pytest.approx(a.es_total)
    hist = a.var_table[(a.var_table.method == "historical") & (a.var_table.level == a.cfg.risk.contribution_level)]
    assert hist["es"].iloc[0] == pytest.approx(a.es_total)
    assert a.holdings["beta_contribution"].sum() == pytest.approx(a.exposure["beta"])
    assert a.model_vol == pytest.approx(a.exposure["vol_portfolio"], rel=0.1)       # shrunk vs sample
    assert a.regression is not None and a.regression.r2 > 0.5
    assert a.regression.betas["MKT"] == pytest.approx(a.exposure["beta"], abs=0.15)
    assert len(a.backtests) == 4 and all(0 <= b["pof_p"] <= 1 for b in a.backtests)
    assert any(w.get("status") == "ok" for w in a.stress_windows)
    shock = next(s for s in a.stress_shocks if s["name"] == "시장 -20%")
    assert shock["portfolio_return"] == pytest.approx(-0.2 * a.regression.betas["MKT"])


def test_demo_is_deterministic(demo):
    again = run_analysis(cli._demo_config())
    assert render_markdown(again) == render_markdown(demo)


def test_cli_demo_writes_report(tmp_path, capsys):
    assert cli.main(["report", "--demo", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert DISCLAIMER in out and "합성 데이터" in out and "VaR" in out and "백테스트" in out
    files = list(tmp_path.glob("risk_report_*.md"))
    assert len(files) == 1
    md = files[0].read_text(encoding="utf-8")
    assert DISCLAIMER in md and "## 위험 기여도" in md and "## 스트레스: 팩터 충격" in md and "nan" not in md.lower()


def test_cli_missing_portfolio_file(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["report"]) == 2
    assert "--demo" in capsys.readouterr().err


def test_cli_with_quantity_portfolio_and_synthetic_factors(tmp_path, capsys):
    raw = {
        "benchmark": "^KS11",
        "holdings": [{"ticker": "T1", "quantity": 10, "sector": "IT"}, {"ticker": "T2", "quantity": 30},
                     {"ticker": "T3", "quantity": 5}, {"ticker": "CASH", "quantity": 100000}],
        "data": {"source": "synthetic", "start": "2024-06-03", "end": "2026-06-30"},
        "factors": {"source": "synthetic"},
        "risk": {"window": 250, "z2_simulations": 200},
        "stress": {"factor_shocks": [{"name": "s", "shocks": {"MKT": -0.1, "NOPE": 0.1}}]},
    }
    path = tmp_path / "portfolio.local.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    assert cli.main(["report", "--portfolio", str(path), "--out", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "금액 환산" in out and "NOPE" in out


def test_short_sample_fails_cleanly(tmp_path, capsys):
    raw = {"holdings": [{"ticker": "T1", "weight": 1}],
           "data": {"source": "synthetic", "start": "2026-05-01", "end": "2026-06-30"}, "factors": {"source": "synthetic"}}
    path = tmp_path / "p.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert cli.main(["report", "--portfolio", str(path), "--out", str(tmp_path)]) == 1
    assert "실행 실패" in capsys.readouterr().err
