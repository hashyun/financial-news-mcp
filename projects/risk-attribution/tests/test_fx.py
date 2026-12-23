import numpy as np
import pandas as pd
import pytest

from risk_attribution import TRADING_DAYS, data
from risk_attribution import fx as fxm
from risk_attribution.analysis import initial_weights, load_market, run_analysis
from risk_attribution.config import infer_currency, parse_portfolio
from risk_attribution.var import historical_var_es


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(0)
    n = 600
    idx = pd.bdate_range("2023-01-02", periods=n)
    mkt = rng.normal(0, 0.01, n)
    local = pd.DataFrame({"KR1": 0.9 * mkt + rng.normal(0, 0.012, n), "KR2": 1.1 * mkt + rng.normal(0, 0.015, n),
                          "US1": 0.5 * mkt + rng.normal(0, 0.014, n), "US2": 0.4 * mkt + rng.normal(0, 0.010, n),
                          "JP1": 0.3 * mkt + rng.normal(0, 0.011, n)}, index=idx)
    fx = pd.DataFrame({"USD": -0.3 * mkt + rng.normal(0, 0.005, n), "JPY": rng.normal(0, 0.006, n)}, index=idx)
    cur = {"KR1": "KRW", "KR2": "KRW", "US1": "USD", "US2": "USD", "JP1": "JPY"}
    w = pd.Series({"KR1": 0.35, "KR2": 0.25, "US1": 0.15, "US2": 0.10, "JP1": 0.10})
    return local, fx, cur, w


def test_to_base_returns_compounds_asset_and_currency(panel):
    local, fx, cur, _ = panel
    base = fxm.to_base_returns(local, fx, cur, "KRW")
    pd.testing.assert_series_equal(base["KR1"], local["KR1"])
    np.testing.assert_allclose(base["US1"], (1 + local["US1"]) * (1 + fx["USD"]) - 1)
    np.testing.assert_allclose(base["JP1"], (1 + local["JP1"]) * (1 + fx["JPY"]) - 1)
    # price identity: KRW price = USD price x KRW per USD
    p_usd, rate = 100 * np.cumprod(1 + local["US1"]), 1300 * np.cumprod(1 + fx["USD"])
    np.testing.assert_allclose((p_usd * rate).pct_change().iloc[1:], base["US1"].iloc[1:], rtol=1e-9)


def test_fx_decomposition_adds_up(panel):
    local, fx, cur, w = panel
    port = fxm.to_base_returns(local, fx, cur, "KRW") @ w
    res = fxm.fx_decomposition(local, fx, w, cur, "KRW", 0.975)
    tab = res["table"]
    assert list(tab.index) == ["자산 (현지통화 기준)", "환율 (JPY/KRW)", "환율 (USD/KRW)", "교차항 (자산×환율)"]
    # volatility and ES contributions of the three sources sum to the portfolio's own numbers
    assert tab["vol_contribution"].sum() == pytest.approx(port.std(ddof=1) * np.sqrt(TRADING_DAYS), rel=1e-10)
    assert tab["es_contribution"].sum() == pytest.approx(historical_var_es(port, 0.975)[1], rel=1e-10)
    assert tab["vol_pct"].sum() == pytest.approx(1.0) and tab["es_pct"].sum() == pytest.approx(1.0)
    assert res["total_vol"] == pytest.approx(port.std(ddof=1) * np.sqrt(TRADING_DAYS))
    assert tab.loc["환율 (USD/KRW)", "exposure"] == pytest.approx(0.25) and res["foreign_weight"] == pytest.approx(0.35)
    # the per-holding split of the foreign names adds up to the currency + cross rows
    h = res["holdings"]
    assert set(h.index) == {"US1", "US2", "JP1"}
    fx_rows = tab.loc[["환율 (JPY/KRW)", "환율 (USD/KRW)", "교차항 (자산×환율)"], "vol_contribution"].sum()
    assert h["fx_vol_contribution"].sum() == pytest.approx(fx_rows, rel=1e-9)
    assert res["fx_vol_pct"] == pytest.approx(tab.loc[["환율 (JPY/KRW)", "환율 (USD/KRW)"], "vol_pct"].sum())
    # the dollar was built to rise when the market falls: its contribution to risk is negative, hedging it away adds risk
    assert tab.loc["환율 (USD/KRW)", "vol_contribution"] < 0 and res["corr_local_fx"] < 0
    assert res["hedged_vol"] == pytest.approx((local @ w).std(ddof=1) * np.sqrt(TRADING_DAYS))
    assert res["hedged_vol"] > res["total_vol"]


def test_fx_decomposition_with_a_fixed_exchange_rate(panel):
    local, fx, cur, w = panel
    res = fxm.fx_decomposition(local, fx * 0.0, w, cur, "KRW", 0.975)
    tab = res["table"]
    assert tab.loc["환율 (USD/KRW)", "vol_contribution"] == 0.0 and tab.loc["교차항 (자산×환율)", "es_contribution"] == 0.0
    assert tab.loc["자산 (현지통화 기준)", "vol_pct"] == pytest.approx(1.0)
    assert res["hedged_vol"] == pytest.approx(res["total_vol"])


def test_currency_inference_is_a_convention_only_for_yahoo_style_sources():
    assert infer_currency("005930.KS") == "KRW" and infer_currency("035720.KQ") == "KRW"
    assert infer_currency("AAPL") == "USD" and infer_currency("BRK-B") == "USD" and infer_currency("BRK.B") == "USD"
    assert infer_currency("7203.T") is None and infer_currency("^KS11") is None and infer_currency("CASH") is None
    raw = {"holdings": [{"ticker": "005930.KS", "weight": 0.6}, {"ticker": "AAPL", "weight": 0.3},
                        {"ticker": "MSFT", "weight": 0.1, "currency": "krw"}]}
    cfg = parse_portfolio(raw)                                  # data.source defaults to yahoo
    assert cfg.currency_of("AAPL") == ("USD", True) and cfg.currency_of("005930.KS") == ("KRW", False)
    assert cfg.currency_of("MSFT") == ("KRW", False)            # stated beats inferred
    assert cfg.fx_ticker("USD") == "KRW=X"                      # default, unverified: flagged in the report notes
    off = parse_portfolio({**raw, "infer_currency": False})
    assert off.currency_of("AAPL") == ("KRW", False)
    syn = parse_portfolio({**raw, "data": {"source": "synthetic"}})
    assert syn.currency_of("AAPL") == ("KRW", False)            # made-up tickers are not guessed
    with pytest.raises(ValueError, match="fx.EUR.ticker"):
        parse_portfolio({"holdings": [{"ticker": "X", "weight": 1, "currency": "EUR"}]}).fx_ticker("EUR")
    with pytest.raises(ValueError):
        parse_portfolio({**raw, "fx": {"USD": {"tikcer": "KRW=X"}}})
    assert parse_portfolio({**raw, "fx": {"usd": "MYFX"}}).fx_ticker("USD") == "MYFX"


SYN = {
    "benchmark": "BENCH",
    "holdings": [{"ticker": "K1", "weight": 0.5}, {"ticker": "U1", "weight": 0.3, "currency": "USD"},
                 {"ticker": "U2", "weight": 0.2, "currency": "USD"}],
    "fx": {"USD": {"ticker": "USDKRW"}},
    "data": {"source": "synthetic", "start": "2023-01-02", "end": "2026-06-30"},
    "factors": {"source": "synthetic"},
    "risk": {"window": 400, "z2_simulations": 100},
}


def test_analysis_runs_in_base_currency_and_reports_the_split():
    a = run_analysis(parse_portfolio(SYN))
    f = a.fx
    assert f is not None and f["currencies"] == ["USD"] and f["foreign_weight"] == pytest.approx(0.5)
    # the FX table explains exactly the portfolio volatility and ES shown elsewhere in the report
    assert f["table"]["vol_contribution"].sum() == pytest.approx(a.exposure["vol_portfolio"], rel=1e-9)
    assert f["table"]["es_contribution"].sum() == pytest.approx(a.es_total, rel=1e-9)
    m = load_market(parse_portfolio(SYN))
    np.testing.assert_allclose(m.rets["U1"], (1 + m.local_rets["U1"]) * (1 + m.fx_rets["USD"]) - 1)
    pd.testing.assert_series_equal(m.rets["K1"], m.local_rets["K1"])
    none = run_analysis(parse_portfolio({**SYN, "holdings": [{"ticker": "K1", "weight": 0.5}, {"ticker": "K2", "weight": 0.5}]}))
    assert none.fx is None


def test_quantities_of_foreign_holdings_are_valued_through_the_fx_rate():
    raw = {**SYN, "holdings": [{"ticker": "K1", "quantity": 100}, {"ticker": "U1", "quantity": 10, "currency": "USD"},
                               {"ticker": "CASH", "quantity": 1_000_000}]}
    m = load_market(parse_portfolio(raw))
    last = m.prices.iloc[-1]
    w, cash, value = initial_weights(m)
    k, u = 100 * last["K1"], 10 * last["U1"] * last["USDKRW"]
    assert value == pytest.approx(k + u + 1_000_000)
    assert w["U1"] == pytest.approx(u / value) and cash == pytest.approx(1_000_000 / value)


def test_hub_style_file_infers_usd_and_warns(tmp_path, monkeypatch):
    """A file as portfolio-hub writes it: no currency, no data/benchmark/hedge blocks."""
    def fake_yahoo(tickers, start, end):
        return data.synthetic_prices(tickers, "2023-01-02", "2026-06-30", seed=5,
                                     loadings={"^KS11": {"MKT": 1.0, "SMB": 0, "HML": 0, "MOM": 0, "idio_vol": 0.02},
                                               "KRW=X": {"MKT": -0.25, "SMB": 0, "HML": 0, "MOM": 0, "idio_vol": 0.07}})
    monkeypatch.setattr(data, "_load_yahoo", fake_yahoo)
    raw = {"currency": "KRW", "portfolio_value": 12_345_678,
           "holdings": [{"ticker": "005930.KS", "name": "가", "weight": 0.5, "sector": "IT"},
                        {"ticker": "AAPL", "name": "나", "weight": 0.3}, {"ticker": "CASH", "name": "현금", "weight": 0.2}]}
    cfg = parse_portfolio(raw)
    cfg.data.cache_dir, cfg.data.end = str(tmp_path), "2026-06-30"
    a = run_analysis(cfg)
    assert a.fx is not None and a.fx["foreign_weight"] == pytest.approx(0.3)
    assert any("AAPL→USD" in w for w in a.warnings)
    assert any("KRW=X" in w and "미확인" in w for w in a.warnings)
    assert a.regression is not None and list(a.regression.betas.index) == ["MKT"]     # benchmark as the one factor
    assert len(a.stress_windows) == 1 and len(a.stress_shocks) == 2                     # default stress set
    assert a.hedge["kind"] == "index" and a.hedge["position"] < 0                       # benchmark proxy: sell


def test_bad_optional_tickers_degrade_instead_of_killing_the_report(tmp_path, monkeypatch):
    """The example's proxy-factor and inverse-ETF codes are unverified. If they return nothing, only
    those blocks drop out; a missing FX series, on the other hand, is a hard error with a hint."""
    known = {"005930.KS", "AAPL", "^KS11", "KRW=X"}

    def fake_yahoo(tickers, start, end):
        return data.synthetic_prices([t for t in tickers if t in known], "2023-01-02", "2026-06-30", seed=5,
                                     loadings={"^KS11": {"MKT": 1.0, "SMB": 0, "HML": 0, "MOM": 0, "idio_vol": 0.02}})
    monkeypatch.setattr(data, "_load_yahoo", fake_yahoo)
    raw = {"holdings": [{"ticker": "005930.KS", "weight": 0.7}, {"ticker": "AAPL", "weight": 0.3}],
           "hedge": {"instrument": "999999.KS", "kind": "inverse_etf"},
           "factors": {"source": "proxy", "proxies": {"MKT": {"long": "^KS11"}, "SMB": {"long": "888888.KS", "short": "^KS11"}}},
           "risk": {"z2_simulations": 50, "drawdown_simulations": 200}}
    cfg = parse_portfolio(raw)
    cfg.data.cache_dir, cfg.data.end = str(tmp_path), "2026-06-30"
    a = run_analysis(cfg)
    assert a.hedge["kind"] == "index" and a.hedge["ticker"] == "^KS11"
    assert any("999999.KS" in w and "벤치마크" in w for w in a.warnings)
    assert a.regression is None and any("888888.KS" in w for w in a.warnings)
    assert a.fx is not None and a.exposure["beta"] > 0                         # the rest of the report is there
    known.discard("KRW=X")
    cfg2 = parse_portfolio(raw)
    cfg2.data.cache_dir, cfg2.data.end = str(tmp_path / "c2"), "2026-06-30"
    with pytest.raises(ValueError, match="fx.<통화>.ticker"):
        run_analysis(cfg2)
