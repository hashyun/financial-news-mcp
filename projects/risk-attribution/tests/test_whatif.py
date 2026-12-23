import copy
import json

import numpy as np
import pandas as pd
import pytest

from risk_attribution import TRADING_DAYS, cli
from risk_attribution import whatif as wi
from risk_attribution.analysis import run_analysis, run_whatif
from risk_attribution.config import parse_portfolio
from risk_attribution.covariance import ledoit_wolf
from risk_attribution.decomposition import vol_contributions
from risk_attribution.report import DISCLAIMER
from risk_attribution.var import historical_var_es


def test_parse_trade_forms():
    t = wi.parse_trade("005930.KS:-0.05")
    assert (t.ticker, t.kind, t.value, t.currency) == ("005930.KS", "delta", -0.05, None)
    assert wi.parse_trade("AAPL@usd:+3%").__dict__ | {"text": ""} == {"ticker": "AAPL", "kind": "delta", "value": 0.03,
                                                                      "currency": "USD", "text": ""}
    assert wi.parse_trade("X:-5%p").value == pytest.approx(-0.05)
    assert (wi.parse_trade("X:=0.10").kind, wi.parse_trade("X:=10%").value) == ("target", 0.10)
    assert (wi.parse_trade("X:-10주").kind, wi.parse_trade("X:-10주").value) == ("shares", -10.0)
    assert wi.parse_trade("X:+3sh").kind == "shares" and wi.parse_trade("CASH:+0.05").ticker == "CASH"
    for bad in ("X", "X:", ":0.1", "X:abc", "X:5", "X:=10주", "X:0.1.2", "X:-150%"):
        with pytest.raises(ValueError):
            wi.parse_trade(bad)


def test_apply_trades_cash_is_the_balancing_item():
    w = pd.Series({"A": 0.5, "B": 0.3})
    new, cash, log = wi.apply_trades(w, 0.2, [wi.parse_trade("A:-0.1")])
    assert new.to_dict() == pytest.approx({"A": 0.4, "B": 0.3}) and cash == pytest.approx(0.3)
    assert log[-1] == {"ticker": "CASH", "before": 0.2, "after": pytest.approx(0.3), "change": pytest.approx(0.1)}
    # an explicit CASH leg is accepted when it agrees and rejected when it does not
    new2, cash2, _ = wi.apply_trades(w, 0.2, [wi.parse_trade("A:-0.1"), wi.parse_trade("CASH:+0.1")])
    assert cash2 == pytest.approx(0.3) and new2["A"] == pytest.approx(0.4)
    with pytest.raises(ValueError, match="CASH"):
        wi.apply_trades(w, 0.2, [wi.parse_trade("A:-0.1"), wi.parse_trade("CASH:+0.05")])
    # target weight, a new ticker, and share counts valued at the last price
    new3, cash3, _ = wi.apply_trades(w, 0.2, [wi.parse_trade("A:=0.25"), wi.parse_trade("N:+0.1"), wi.parse_trade("B:-20주")],
                                     last_prices=pd.Series({"A": 100.0, "B": 50.0}), value=10_000.0)
    assert new3.to_dict() == pytest.approx({"A": 0.25, "B": 0.2, "N": 0.1}) and cash3 == pytest.approx(0.45)
    assert new3.sum() + cash3 == pytest.approx(1.0)
    with pytest.raises(ValueError, match="평가액"):
        wi.apply_trades(w, 0.2, [wi.parse_trade("B:-20주")])
    with pytest.raises(ValueError, match="음수"):
        wi.apply_trades(w, 0.2, [wi.parse_trade("A:-0.6")])                   # no shorts
    with pytest.raises(ValueError, match="현금"):
        wi.apply_trades(w, 0.2, [wi.parse_trade("A:+0.3")])                   # no leverage
    sold, cash4, _ = wi.apply_trades(w, 0.2, [wi.parse_trade("B:=0")])
    assert sold["B"] == 0.0 and cash4 == pytest.approx(0.5)


def test_trim_ranking_is_an_exact_recomputation(market):
    A, w = market["returns"].iloc[-500:], market["weights"] * 0.9             # 10% cash
    cov, _ = ledoit_wolf(A)
    tab = wi.trim_ranking(A, w, cov, 0.975, step=0.01)
    S = cov.to_numpy()
    for t in w.index:
        w1 = w.copy()
        w1[t] -= 0.01
        vol0 = np.sqrt(w.to_numpy() @ S @ w.to_numpy() * TRADING_DAYS)
        vol1 = np.sqrt(w1.to_numpy() @ S @ w1.to_numpy() * TRADING_DAYS)
        assert tab.loc[t, "d_vol"] == pytest.approx(vol1 - vol0, rel=1e-9)
        es0, es1 = historical_var_es(A @ w, 0.975)[1], historical_var_es(A @ w1, 0.975)[1]
        assert tab.loc[t, "d_es"] == pytest.approx(es1 - es0, rel=1e-9, abs=1e-15)
        # Euler: to first order the change is -step x marginal contribution
        assert tab.loc[t, "d_vol_euler"] == pytest.approx(-0.01 * vol_contributions(w, cov).loc[t, "marginal"], rel=1e-9)
        assert tab.loc[t, "d_vol"] == pytest.approx(tab.loc[t, "d_vol_euler"], rel=0.05)
        assert tab.loc[t, "d_es"] == pytest.approx(tab.loc[t, "d_es_euler"], rel=0.25, abs=2e-5)
    assert (tab["d_vol"] < 0).all()                                           # all holdings load on the market here
    # a holding smaller than the step is sold completely, and a hedge shows a positive number
    small = w.copy()
    small["FFF"] = 0.004
    assert wi.trim_ranking(A, small, cov, 0.975, 0.01).loc["FFF", "step"] == pytest.approx(0.004)
    H = A.copy()
    H["FFF"] = -(A[["AAA", "BBB"]].mean(axis=1))                              # behaves like an inverse position
    cov_h, _ = ledoit_wolf(H)
    assert wi.trim_ranking(H, w, cov_h, 0.975, 0.01).loc["FFF", "d_vol"] > 0


def test_cap_trim_meets_the_cap_by_trimming_only(market):
    A, w = market["returns"].iloc[-500:], market["weights"]
    cov, _ = ledoit_wolf(A)
    before = vol_contributions(w, cov)["pct"]
    assert before.max() > 0.30
    res = wi.cap_trim(w, cov, 0.25)
    assert res["feasible"] and res["needed"] and res["converged"]
    assert res["shares_after"].max() <= 0.25 + 1e-5
    np.testing.assert_allclose(res["shares_after"], vol_contributions(res["weights"], cov)["pct"], rtol=1e-9)
    assert (res["change"] <= 1e-12).all() and res["change"].min() < 0                  # nothing is bought
    assert res["cash_added"] == pytest.approx(-res["change"].sum()) and res["vol_after"] < res["vol_before"]
    untouched = before[before < 0.15].index                                           # small contributors keep their weight
    assert (res["change"][untouched] == 0).all()
    np.testing.assert_allclose(res["shares_before"], before, rtol=1e-12)
    # a cap nobody exceeds changes nothing; a cap below 1/n cannot be met with n holdings
    loose = wi.cap_trim(w, cov, 0.60)
    assert not loose["needed"] and loose["converged"] and loose["cash_added"] == 0.0
    tight = wi.cap_trim(w, cov, 0.10)
    assert not tight["feasible"] and not tight["converged"] and tight["cash_added"] == 0.0
    edge = wi.cap_trim(w, cov, 1 / 6 + 1e-3)                                           # just feasible: close to risk parity
    assert edge["converged"] and edge["shares_after"].max() <= 1 / 6 + 1e-3 + 1e-5


BASE = {
    "benchmark": "BENCH",
    "holdings": [{"ticker": "S1", "weight": 0.30}, {"ticker": "S2", "weight": 0.25}, {"ticker": "S3", "weight": 0.20},
                 {"ticker": "U1", "weight": 0.15, "currency": "USD"}, {"ticker": "CASH", "weight": 0.10}],
    "fx": {"USD": {"ticker": "USDKRW"}},
    "hedge": {"instrument": "INV", "kind": "inverse_etf"},
    "portfolio_value": 10_000_000,
    "data": {"source": "synthetic", "start": "2022-01-03", "end": "2026-06-30"},
    "factors": {"source": "synthetic"},
    "risk": {"window": 400, "z2_simulations": 50, "drawdown_simulations": 300},
    "stress": {"windows": [{"name": "w", "kind": "worst_benchmark_window", "days": 20}],
               "factor_shocks": [{"name": "m", "shocks": {"MKT": -0.1}}]},
}


def _assert_same(x, y):
    """Two Analysis objects agree on every number the report shows."""
    assert x.exposure == pytest.approx(y.exposure)
    pd.testing.assert_frame_equal(x.holdings, y.holdings, rtol=1e-10, atol=1e-13)
    pd.testing.assert_frame_equal(x.var_table, y.var_table, rtol=1e-10)
    assert (x.model_vol, x.es_total, x.shrinkage, x.cash) == pytest.approx((y.model_vol, y.es_total, y.shrinkage, y.cash))
    for a, b in zip(x.stress_windows + x.stress_shocks, y.stress_windows + y.stress_shocks):
        assert a["portfolio_return"] == pytest.approx(b["portfolio_return"])
    assert x.regression.betas.to_dict() == pytest.approx(y.regression.betas.to_dict())
    for k in ("max_drawdown", "cdar", "current_drawdown"):
        assert x.drawdown[k] == pytest.approx(y.drawdown[k])
    assert x.drawdown["bootstrap"] == pytest.approx(y.drawdown["bootstrap"])
    pd.testing.assert_frame_equal(x.fx["table"], y.fx["table"], rtol=1e-10, atol=1e-13)
    for k in ("position", "se", "effectiveness", "residual_vol", "beta_after"):
        assert x.hedge[k] == pytest.approx(y.hedge[k], rel=1e-9, abs=1e-12)
    pd.testing.assert_frame_equal(x.cap["weights"].to_frame(), y.cap["weights"].to_frame(), rtol=1e-9)
    assert x.dynamic["models"]["vols"] == pytest.approx(y.dynamic["models"]["vols"])
    pd.testing.assert_frame_equal(x.dynamic["rolling"]["shares"], y.dynamic["rolling"]["shares"], rtol=1e-9)


def test_whatif_equals_recomputing_from_scratch():
    cfg = parse_portfolio(copy.deepcopy(BASE))
    trades = ["S1:-0.08", "S3:=0", "U1:+2%", "N1:+0.05", "INV:+0.04"]       # trim, full exit, add, two new names
    res = run_whatif(cfg, [wi.parse_trade(t) for t in trades])
    assert res.after.weights.to_dict() == pytest.approx(
        {"S1": 0.22, "S2": 0.25, "S3": 0.0, "U1": 0.17, "N1": 0.05, "INV": 0.04})
    assert res.after.cash == pytest.approx(0.27)

    def scratch(weights, cash):
        raw = copy.deepcopy(BASE)
        raw["holdings"] = [{"ticker": t, "weight": float(w), **({"currency": "USD"} if t == "U1" else {})}
                           for t, w in weights.items()] + [{"ticker": "CASH", "weight": float(cash)}]
        return run_analysis(parse_portfolio(raw))

    _assert_same(res.after, scratch(res.after.weights, res.after.cash))      # the hypothetical portfolio, built directly
    _assert_same(res.before, scratch(res.before.weights, res.before.cash))   # same universe, old weights
    # with no new names the 'before' side is exactly the ordinary report
    plain = run_whatif(cfg, [wi.parse_trade("S1:-0.08")])
    _assert_same(plain.before, run_analysis(parse_portfolio(copy.deepcopy(BASE))))
    assert plain.before.backtests == [] and plain.after.backtests == []     # skipped for speed, nothing else is


def test_whatif_one_step_trim_equals_the_ranking_column():
    cfg = parse_portfolio(copy.deepcopy(BASE))
    base = run_analysis(cfg)
    for t in ("S1", "U1"):
        res = run_whatif(cfg, [wi.parse_trade(f"{t}:-0.01")])
        assert res.after.es_total - res.before.es_total == pytest.approx(base.holdings.loc[t, "trim_d_es"], rel=1e-6, abs=1e-12)
        # the ranking keeps the covariance fixed; a fresh run re-estimates nothing here either (same data)
        assert res.after.model_vol - res.before.model_vol == pytest.approx(base.holdings.loc[t, "trim_d_vol"], rel=1e-6)


def test_whatif_buying_the_inverse_etf_lowers_beta_and_errors_are_clean():
    cfg = parse_portfolio(copy.deepcopy(BASE))
    res = run_whatif(cfg, [wi.parse_trade("INV:+0.10")])
    assert res.after.exposure["beta"] == pytest.approx(res.before.exposure["beta"] - 0.10, abs=0.01)
    assert res.after.exposure["vol_portfolio"] < res.before.exposure["vol_portfolio"]
    assert res.after.hedge["position"] == pytest.approx(res.before.hedge["position"] - 0.10, abs=0.01)
    assert res.trades[-1]["ticker"] == "CASH" and res.trades[-1]["after"] == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError, match="현금"):
        run_whatif(cfg, [wi.parse_trade("INV:+0.20")])
    with pytest.raises(ValueError, match="거래가 없다"):
        run_whatif(cfg, [])
    with pytest.raises(ValueError, match="위험자산"):
        run_whatif(cfg, [wi.parse_trade(f"{t}:=0") for t in ("S1", "S2", "S3", "U1")])


def test_cli_whatif_demo_and_json(tmp_path, capsys):
    out_json = tmp_path / "w.json"
    assert cli.main(["whatif", "--demo", "--out", str(tmp_path), "--json", str(out_json)]) == 0
    out = capsys.readouterr().out
    assert DISCLAIMER in out and "거래 전" in out and "스트레스 손익" in out and "가상종목 A" in out
    md = next(tmp_path.glob("whatif_*.md")).read_text(encoding="utf-8")
    assert DISCLAIMER in md and "## 포트폴리오 지표" in md and "nan" not in md.lower()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["schema"] == 1 and payload["project"] == "risk-attribution" and payload["kind"] == "whatif"
    assert len(payload["headline"]) == 3 and payload["weights"] == {}
    m = payload["signals"]["metrics"]["연 변동성 (표본)"]
    assert m["after"] < m["before"] and m["change"] == pytest.approx(m["after"] - m["before"], abs=1e-6)
    assert "50000000" not in out_json.read_text(encoding="utf-8").replace(",", "")
    # explicit trades, including share counts (the demo has a made-up portfolio value)
    assert cli.main(["whatif", "--demo", "--out", str(tmp_path), "--trade", "FAKE_A:-10주", "--trade", "FAKE_INVERSE:+3%"]) == 0
    assert "가상 인버스 ETF" in capsys.readouterr().out
    assert cli.main(["whatif", "--demo", "--out", str(tmp_path), "--trade", "FAKE_A:oops"]) == 1
    assert "실행 실패" in capsys.readouterr().err
    assert cli.main(["whatif", "--portfolio", str(tmp_path / "missing.yaml"), "--trade", "X:-0.1"]) == 2
