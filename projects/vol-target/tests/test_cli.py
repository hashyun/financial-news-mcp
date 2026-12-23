import copy

import pytest
import yaml

from vol_target.cli import main
from vol_target.portfolio import DEMO_PORTFOLIO, load_portfolio, parse_portfolio
from vol_target.report import DISCLAIMER, build_report, render_markdown

from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "portfolio.example.yaml"


def test_parse_weights_and_values():
    pf = parse_portfolio(copy.deepcopy(DEMO_PORTFOLIO))
    assert pf.cash_weight == pytest.approx(0.05)
    b = pf.budgets()
    assert b[pf.holdings["asset_class"] == "equity"].sum() == pytest.approx(0.8)
    pf2 = parse_portfolio({"cash": 100, "holdings": [{"ticker": "A", "value": 300}, {"ticker": "B", "value": 600}]})
    assert pf2.holdings["weight"].tolist() == pytest.approx([0.3, 0.6]) and pf2.cash_weight == pytest.approx(0.1)
    assert pf2.budgets() is None
    with pytest.raises(ValueError):
        parse_portfolio({"holdings": [{"ticker": "A", "weight": 0.7}, {"ticker": "B", "weight": 0.6}]})
    with pytest.raises(ValueError):
        parse_portfolio({"holdings": [{"ticker": "A", "weight": 0.5}, {"ticker": "B", "value": 10}]})
    with pytest.raises(ValueError):
        parse_portfolio({"holdings": []})


def test_example_yaml_parses():
    pf = load_portfolio(EXAMPLE)
    assert len(pf.tickers) == 5 and pf.settings["source"] == "yahoo"
    assert pf.holdings["weight"].sum() + pf.cash_weight == pytest.approx(1.0)


def test_report_numbers_are_consistent():
    raw = copy.deepcopy(DEMO_PORTFOLIO)
    raw["holdings"] = raw["holdings"][:2] + raw["holdings"][3:4]
    pf = parse_portfolio(raw)
    rep = build_report(pf, run_eval=False)
    a = rep.assets
    assert (a[["ewma", "garch", "gjr", "har", "selected"]] > 0).all().all()
    assert ((a["pctile"] >= 0) & (a["pctile"] <= 1)).all()
    # 사용 모형(mean)은 네 모형 분산의 평균
    v = (a[["ewma", "garch", "gjr", "har"]].astype(float) ** 2).mean(axis=1) ** 0.5
    assert (v - a["selected"].astype(float)).abs().max() < 1e-10
    assert ((a["exposure"] > 0) & (a["exposure"] <= 1.0)).all()
    tg = rep.targets
    assert tg["applied"] == pytest.approx(min(tg["target_vol"], tg["loss_vol"]))
    assert rep.sizing.summary["scale_vol"] <= tg["applied"] + 1e-9
    assert tg["loss_scale"] <= tg["loss_budget"]["max_loss"] + 1e-9
    md = render_markdown(rep)
    assert DISCLAIMER in md and "표본외 검증을 실행하지 않았다" in md


def test_cli_demo_writes_report(tmp_path, capsys):
    cfg = copy.deepcopy(DEMO_PORTFOLIO)
    cfg["holdings"] = cfg["holdings"][:1] + cfg["holdings"][3:4]
    cfg["settings"]["eval_refit_every"] = 500
    path = tmp_path / "pf.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    rc = main(["report", "--demo", "--portfolio", str(path), "--out", str(tmp_path / "out")])
    assert rc == 0
    out = capsys.readouterr().out
    assert "DEMO_STOCK_A" in out and DISCLAIMER in out
    files = list((tmp_path / "out").glob("*.md"))
    assert len(files) == 1
    text = files[0].read_text(encoding="utf-8")
    assert "## 4. 검증 (보조)" in text and "QLIKE" in text and DISCLAIMER in text


def test_cli_requires_portfolio_or_demo(capsys):
    assert main(["report"]) == 2
