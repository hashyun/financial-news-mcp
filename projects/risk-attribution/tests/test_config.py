from pathlib import Path

import pandas as pd
import pytest

from risk_attribution.config import load_portfolio, parse_portfolio, resolve_weights

ROOT = Path(__file__).resolve().parents[1]


def test_example_yaml_loads():
    cfg = load_portfolio(ROOT / "examples" / "portfolio.example.yaml")
    assert cfg.benchmark == "069500.KS"
    assert "CASH" not in cfg.tickers and len(cfg.tickers) == 8
    assert set(cfg.proxy_tickers()) >= {"069500.KS", "229200.KS"}
    w, cash, value = resolve_weights(cfg, pd.Series(dtype=float))
    assert w.sum() + cash == pytest.approx(1.0)
    assert cash == pytest.approx(0.05)
    assert value == 50_000_000


def test_weights_are_rescaled():
    cfg = parse_portfolio({"holdings": [{"ticker": "A", "weight": 2}, {"ticker": "B", "weight": 6}]})
    w, cash, _ = resolve_weights(cfg, pd.Series(dtype=float))
    assert w.to_dict() == pytest.approx({"A": 0.25, "B": 0.75}) and cash == 0


def test_quantities_valued_at_last_price():
    cfg = parse_portfolio({"holdings": [{"ticker": "A", "quantity": 10}, {"ticker": "B", "quantity": 5},
                                        {"ticker": "CASH", "quantity": 500}]})
    w, cash, value = resolve_weights(cfg, pd.Series({"A": 100.0, "B": 100.0}))
    assert value == 2000 and cash == pytest.approx(0.25)
    assert w.to_dict() == pytest.approx({"A": 0.5, "B": 0.25})


@pytest.mark.parametrize("raw", [
    {"holdings": []},
    {"holdings": [{"ticker": "A"}]},
    {"holdings": [{"ticker": "A", "weight": 0.5, "quantity": 3}]},
    {"holdings": [{"ticker": "A", "weight": 0.5}, {"ticker": "B", "quantity": 3}]},
    {"holdings": [{"ticker": "A", "weight": 0.5}, {"ticker": "A", "weight": 0.5}]},
    {"holdings": [{"ticker": "A", "weight": -0.5}]},
    {"holdings": [{"ticker": "CASH", "weight": 1.0}]},
    {"holdings": [{"ticker": "A", "weight": 1.0}], "risk": {"levels": [1.5]}},
    {"holdings": [{"ticker": "A", "weight": 1.0}], "rsik": {}},
    {"holdings": [{"ticker": "A", "weight": 1.0}], "data": {"sorce": "yahoo"}},
    {"holdings": [{"ticker": "A", "weight": 1.0}], "hedge": {"instrment": "X"}},
    {"holdings": [{"ticker": "A", "weight": 1.0}], "hedge": {"kind": "future"}},
    {"holdings": [{"ticker": "A", "weight": 1.0}], "hedge": {"leverage": 0}},
    {"holdings": [{"ticker": "A", "weight": 1.0}], "risk": {"contribution_cap": 0}},
    {"holdings": [{"ticker": "A", "weight": 1.0}], "risk": {"trim_step": 1.5}},
    {"holdings": [{"ticker": "A", "weight": 1.0}], "risk": {"cdar_level": 0.2}},
    {"holdings": [{"ticker": "A", "weight": 1.0, "curency": "USD"}]},
])
def test_invalid_configs_rejected(raw):
    with pytest.raises(ValueError):
        parse_portfolio(raw)


def test_local_files_are_gitignored():
    assert "*.local.yaml" in (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert not list(ROOT.glob("**/*.local.yaml"))


def test_v1_files_and_hub_files_still_parse():
    """Additive-only: a file with just the original keys, and one as portfolio-hub writes it."""
    v1 = {"benchmark": {"ticker": "069500.KS", "name": "KODEX 200"}, "currency": "KRW", "risk_free_annual": 0.03,
          "holdings": [{"ticker": "005930.KS", "name": "x", "weight": 0.6, "sector": "IT"}, {"ticker": "CASH", "weight": 0.4}],
          "portfolio_value": 1000, "benchmark_sector_weights": {"IT": 1.0}, "data": {"source": "yahoo", "years": 6},
          "factors": {"source": "proxy", "proxies": {"MKT": {"long": "069500.KS"}}, "orthogonalize": False},
          "risk": {"window": 500, "levels": [0.95, 0.99], "ewma_lambda": 0.94, "shrinkage_target": "identity",
                   "contribution_level": 0.975, "horizon_days": 20, "backtest_var_level": 0.99, "backtest_es_level": 0.975},
          "stress": {"windows": [], "factor_shocks": []}}
    cfg = parse_portfolio(v1)
    assert cfg.hedge.instrument is None and cfg.fx == {} and cfg.risk.contribution_cap == 0.25
    assert cfg.stress.windows == [] and cfg.stress.factor_shocks == []          # an explicit empty block stays empty
    hub = parse_portfolio({"currency": "KRW", "portfolio_value": 123,
                           "holdings": [{"ticker": "005930.KS", "name": "x", "weight": 1.0, "sector": "IT"}]})
    assert hub.benchmark == "^KS11" and len(hub.stress.windows) == 1 and len(hub.stress.factor_shocks) == 2
