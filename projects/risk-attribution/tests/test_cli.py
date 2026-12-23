import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from risk_attribution import cli
from risk_attribution.analysis import run_analysis
from risk_attribution.config import load_portfolio
from risk_attribution.data import synthetic_prices
from risk_attribution.jsonout import report_json
from risk_attribution.report import DISCLAIMER, headline, render_markdown, render_terminal

ROOT = Path(__file__).resolve().parents[1]
REAL_NAMES = ["삼성전자", "SK하이닉스", "NAVER", "현대차", "KB금융", "한화에어로스페이스", "삼성바이오로직스", "LG화학",
              "KODEX", "005930", "000660", "069500", "114800"]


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


def test_new_blocks_are_internally_consistent(demo):
    a = demo
    h = a.holdings
    # risk-reduction ranking: the reported best trim is the minimum of the column, and it is a reduction
    best = h.loc[a.weights > 0, "trim_d_es"].idxmin()
    assert h.loc[best, "trim_d_es"] < 0 and a.label(best) in headline(a)[2]
    # cap: after trimming, no share above the cap, and the reported ES is the ES of those weights
    c = a.cap
    assert c["needed"] and c["converged"] and c["shares_after"].max() <= a.cfg.risk.contribution_cap + 1e-5
    assert c["es_after"] < c["es_before"] == pytest.approx(a.es_total)
    # hedge with a -1x product on the benchmark: ratio = portfolio beta, nothing left of the beta afterwards
    hd = a.hedge
    assert hd["position"] == pytest.approx(a.exposure["beta"], abs=0.02) and abs(hd["beta_after"]) < 0.02
    assert hd["tracking_beta"] == pytest.approx(-1.0, abs=0.01)
    assert hd["effectiveness"] == pytest.approx(a.exposure["correlation"] ** 2, abs=0.02)
    assert hd["residual_vol"] == pytest.approx(a.exposure["residual_vol"], rel=0.02)
    assert hd["cash_limited"]["position"] == pytest.approx(a.cash) and hd["cash_limited"]["fraction"] < 1
    assert list(hd["drift"]["horizon"]) == [20, 60, 120, 250] and (hd["drift"]["theory_decay"] < 0).all()
    # FX: USD names are 15% of the portfolio and the split explains the sample volatility exactly
    assert a.fx["foreign_weight"] == pytest.approx(0.15)
    assert a.fx["table"]["vol_contribution"].sum() == pytest.approx(a.exposure["vol_portfolio"], rel=1e-9)
    # dynamic: shares at each date sum to one; rolling beta "now" is a recent-window beta, near the main one
    sh = a.dynamic["rolling"]["shares"]
    assert list(sh.columns) == [0, 63, 126, 252] and np.allclose(sh.sum(), 1.0)
    assert a.dynamic["beta"]["now"] == pytest.approx(a.exposure["beta"], abs=0.25)
    assert a.dynamic["change"]["riser_change"] >= 0 >= a.dynamic["change"]["faller_change"]
    # drawdown: CDaR sits between the average and the maximum drawdown; contributions add up
    d = a.drawdown
    assert d["average_drawdown"] <= d["cdar"] <= d["max_drawdown"]
    assert d["contributions"]["component"].sum() == pytest.approx(d["cdar_uncompounded"])
    assert d["bootstrap"]["median"] < d["bootstrap"]["q95"]


def test_cli_report_json_follows_conventions(tmp_path, capsys):
    out_json = tmp_path / "sub" / "latest.json"
    assert cli.main(["report", "--demo", "--out", str(tmp_path), "--json", str(out_json)]) == 0
    assert "JSON:" in capsys.readouterr().out
    text = out_json.read_text(encoding="utf-8")
    p = json.loads(text)                                       # strict JSON: NaN would have failed in the writer
    assert set(p) == {"schema", "project", "as_of", "data_source", "headline", "signals", "weights", "warnings", "report_path"}
    assert (p["schema"], p["project"], p["as_of"], p["data_source"]) == (1, "risk-attribution", "2026-11-30", "synthetic")
    assert p["weights"] == {} and Path(p["report_path"]).exists()
    hl = p["headline"]
    assert 1 <= len(hl) <= 3 and all(isinstance(x, str) and len(x) < 140 for x in hl)
    assert "가상종목" in hl[0] and "변동성의" in hl[0]            # top driver and its share
    assert "VaR" in hl[1] and "ES" in hl[1] and "%" in hl[1]   # in percent terms
    assert "현금으로" in hl[2]                                   # the single trim that helps most
    sig = p["signals"]
    flat = [k for k, v in sig.items() if not isinstance(v, (dict, list))]
    assert len(flat) >= 12 and list(sig)[-1] == "detail"       # leading entries are flat for the monthly brief
    assert sig["최대 위험 종목"] in hl[0]
    det = sig["detail"]
    assert sum(x["vol_share"] for x in det["holdings"].values()) == pytest.approx(1.0, abs=1e-4)
    assert sum(x["weight"] for x in det["holdings"].values()) + det["cash_weight"] == pytest.approx(1.0, abs=1e-5)
    for block in ("contribution_cap", "dynamic", "fx", "hedge", "drawdown", "backtest", "stress", "var_es_1d"):
        assert block in det
    assert any("합성 데이터" in w for w in p["warnings"]) and any("인버스" in w for w in p["warnings"])
    # no money: the demo's made-up portfolio value and anything derived from it stay out
    assert "50000000" not in text and "50,000,000" not in text and "portfolio_value" not in text

    def numbers(o):
        if isinstance(o, dict):
            for v in o.values():
                yield from numbers(v)
        elif isinstance(o, list):
            for v in o:
                yield from numbers(v)
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            yield o
    assert max(abs(x) for x in numbers(p)) < 5000              # ratios, counts and day counts only


def test_json_never_carries_amounts_even_with_quantity_portfolios():
    raw = {"benchmark": "B", "holdings": [{"ticker": "T1", "quantity": 100}, {"ticker": "T2", "quantity": 250},
                                          {"ticker": "CASH", "quantity": 3_000_000}],
           "data": {"source": "synthetic", "start": "2024-01-02", "end": "2026-06-30"}, "factors": {"source": "synthetic"},
           "risk": {"window": 250, "z2_simulations": 50, "drawdown_simulations": 200}}
    from risk_attribution.config import parse_portfolio
    a = run_analysis(parse_portfolio(raw))
    assert a.value > 3_000_000 and "금액 환산" in render_terminal(a)       # the terminal may show money
    text = json.dumps(report_json(a, "out/x.md"), ensure_ascii=False)
    assert f"{a.value:.0f}"[:6] not in text and "3000000" not in text


def test_synthetic_runs_never_print_real_names(tmp_path, capsys):
    # the demo itself
    assert cli.main(["report", "--demo", "--out", str(tmp_path)]) == 0
    demo_out = capsys.readouterr().out + next(tmp_path.glob("risk_report_*.md")).read_text(encoding="utf-8")
    assert "가상종목 A" in demo_out and "가상 지수" in demo_out and "가상 인버스 ETF" in demo_out
    assert not [n for n in REAL_NAMES if n in demo_out]
    # the real-data example file switched to synthetic data: names and tickers are masked
    cfg = load_portfolio(ROOT / "examples" / "portfolio.example.yaml")
    cfg.data.source, cfg.data.start, cfg.data.end = "synthetic", "2023-01-02", None
    cfg.risk.z2_simulations = 50
    a = run_analysis(cfg)
    text = render_terminal(a) + render_markdown(a) + json.dumps(report_json(a), ensure_ascii=False)
    assert not [n for n in REAL_NAMES if n in text]
    assert "가상종목 A" in text and "가상종목 H" in text and "가상 벤치마크" in text and "가상 헤지 수단" in text
    assert any("가상종목 A, B" in n for n in a.notes)
    assert a.regression is not None and set(a.regression.betas.index) == {"MKT", "SMB", "HML", "MOM"}


def test_example_yaml_marks_unverified_codes():
    text = (ROOT / "examples" / "portfolio.example.yaml").read_text(encoding="utf-8")
    block = text[text.index("factors:"):text.index("risk:")]
    assert block.count("미확인") >= 5                           # every proxy ETF line plus the header
    assert "미확인" in text[text.index("fx:"):text.index("hedge:")] and "미확인" in text[text.index("hedge:"):text.index("factors:")]


def test_cornish_fisher_domain_warning_reaches_report_and_json(tmp_path):
    """A single crash day pushes skewness/kurtosis outside the monotone domain: the note must show up."""
    prices = synthetic_prices(["P1", "P2", "BM"], "2024-01-02", "2026-06-30", seed=3,
                              loadings={"BM": {"MKT": 1.0, "SMB": 0, "HML": 0, "MOM": 0, "idio_vol": 0.02}})
    prices.iloc[-60:, :2] *= 0.72                              # both holdings gap down 28% on one day
    path = tmp_path / "prices.csv"
    prices.to_csv(path)
    raw = {"benchmark": "BM", "holdings": [{"ticker": "P1", "weight": 0.6}, {"ticker": "P2", "weight": 0.4}],
           "data": {"source": "csv", "csv_path": str(path), "start": "2024-01-02", "end": "2026-06-30"},
           "factors": {"source": "csv", "csv_path": str(tmp_path / "nope.csv")},
           "risk": {"window": 400, "z2_simulations": 50, "drawdown_simulations": 200}}
    cfg_path = tmp_path / "p.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    a = run_analysis(load_portfolio(cfg_path))
    cf = [n for n in a.notes if "Cornish-Fisher" in n]
    assert len(cf) == 1 and "단조" in cf[0] and cf[0] in a.warnings
    assert cf[0] in report_json(a)["warnings"] and cf[0] in render_markdown(a)
    assert a.regression is None and any("팩터 데이터를 불러오지 못해" in n for n in a.notes)   # missing factor file: degraded, not dead
    calm = run_analysis(cli._demo_config())
    assert not [n for n in calm.notes if "Cornish-Fisher" in n]
