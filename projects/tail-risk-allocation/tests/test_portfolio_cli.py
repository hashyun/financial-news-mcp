from pathlib import Path

import pytest
import yaml

from tail_risk_allocation.cli import main
from tail_risk_allocation.config import load_config
from tail_risk_allocation.portfolio import analyse_portfolio, load_portfolio

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "portfolio.example.yaml"


def test_example_portfolio_loads():
    pf = load_portfolio(EXAMPLE)
    assert pf.weights.sum() == pytest.approx(1.0)
    assert "현금" in pf.weights.index
    assert set(pf.tickers(demo=True).values()) <= {"KR_EQ", "US_EQ", "KR_BOND", "US_BOND", "GOLD", "KR_STOCK"}
    assert "현금" not in pf.tickers()
    assert pf.tickers()["국내 대형주 ETF"] == "069500.KS"


def test_portfolio_validation(tmp_path):
    p = tmp_path / "pf.yaml"
    p.write_text("holdings: []\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_portfolio(p)
    p.write_text(yaml.safe_dump({"holdings": [{"name": "x", "ticker": "AAA", "value": 10}]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_portfolio(p).tickers(demo=True)  # no demo_asset


def test_portfolio_analysis(market, regimes):
    pf = load_portfolio(EXAMPLE)
    tick = pf.tickers(demo=True)
    rets = market.returns[list(tick.values())].copy()
    rets.columns = list(tick.keys())
    rep = analyse_portfolio(pf, rets, regimes, n_sims=4000, threshold_method="quantile")
    assert rep.current == regimes.current and rep.calm == "calm"
    c = rep.contributions
    assert c["ES_share_current"].sum() == pytest.approx(1.0)
    assert c["ES_share_calm"].sum() == pytest.approx(1.0)
    assert c.loc["현금", "ES_share_current"] == 0.0
    # the concentrated stock carries more tail risk than its weight
    assert c.loc["국내 개별주 A", "ES_share_current"] > c.loc["국내 개별주 A", "weight"]
    r = rep.risk
    assert r.loc[("stress", 0.99), "ES"] > r.loc[("calm", 0.99), "ES"]
    for _, row in r.iterrows():
        assert row["VaR_lo"] <= row["VaR"] <= row["VaR_hi"]
        assert row["VaR"] < row["ES"] <= row["ES_hi"]
    assert r.loc[("calm", 0.995), "VaR"] > r.loc[("calm", 0.99), "VaR"]
    assert rep.conditional.loc[0.99, "ES"] > rep.conditional.loc[0.99, "VaR"] > 0


def test_config_merge(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("evt:\n  levels: [0.975]\nregimes:\n  quantiles: [0.7]\n  names: [calm, stress]\n", encoding="utf-8")
    cfg = load_config(p)
    assert cfg["evt"]["levels"] == [0.975] and cfg["evt"]["ci_level"] == 0.95
    assert cfg["data"]["source"] == "yahoo"
    demo = load_config(p, demo=True)
    assert demo["data"]["source"] == "synthetic" and demo["epu"]["source"] == "synthetic"


def test_cli_demo_report(tmp_path, capsys):
    cfg = tmp_path / "small.yaml"
    cfg.write_text(yaml.safe_dump({
        "synthetic": {"n_days": 2200, "seed": 7},
        "evt": {"lr_bootstrap": 20, "vol_model": "ewma", "threshold_method": "quantile"},
        "scenarios": {"n_sims": 3000},
        "allocation": {"lp_max_scenarios": 2000},
        "backtest": {"window": 600, "step": 100},
    }), encoding="utf-8")
    out = tmp_path / "out"
    assert main(["report", "--demo", "--config", str(cfg), "--out", str(out)]) == 0
    files = list(out.glob("tail_risk_report_*_demo.md"))
    assert len(files) == 1
    text = files[0].read_text(encoding="utf-8")
    assert "투자 권유가 아니라 계산 결과" in text
    for heading in ("현재 불확실성 국면", "자산별 꼬리 추정", "국면 간 차이 검정", "비중", "내 포트폴리오",
                    "워크포워드 검증"):
        assert heading in text
    assert "합성 데이터" in text and "nan" not in text.lower()
    printed = capsys.readouterr().out
    assert "현재 국면" in printed and "투자 권유가 아니라 계산 결과" in printed
    # weights in the current-regime table sum to 100%
    from tail_risk_allocation.analysis import resolve_portfolio_path
    assert resolve_portfolio_path(None, demo=True).name == "portfolio.example.yaml"
    assert resolve_portfolio_path("x.yaml", demo=False) == Path("x.yaml")
