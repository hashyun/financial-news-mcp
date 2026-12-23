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
])
def test_invalid_configs_rejected(raw):
    with pytest.raises(ValueError):
        parse_portfolio(raw)


def test_local_files_are_gitignored():
    assert "*.local.yaml" in (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert not list(ROOT.glob("**/*.local.yaml"))
