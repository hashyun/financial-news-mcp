"""보유 내역 파일, 포트폴리오 베타, 베타로 정한 헤지 명목."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from macro_regime_taa.cli import main
from macro_regime_taa.config import ConfigError
from macro_regime_taa.pipeline import build_signals, load_market_data
from macro_regime_taa.portfolio import (
    hedge_notional,
    load_portfolio,
    parse_portfolio,
    portfolio_beta,
    rolling_beta,
)
from macro_regime_taa.report import build_snapshot, to_json

from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "portfolio.example.yaml"
IDX = pd.date_range("2018-01-31", periods=72, freq="ME")


def _bench(seed=0) -> pd.Series:
    r = np.random.default_rng(seed).normal(0.005, 0.05, len(IDX))
    return pd.Series(1000 * np.cumprod(1 + r), index=IDX)


def _asset(bench: pd.Series, beta: float, noise: float = 0.0, seed=1) -> pd.Series:
    r = beta * bench.pct_change().fillna(0.0) + np.random.default_rng(seed).normal(0, noise, len(bench))
    return 100 * (1 + r).cumprod()


def test_example_file_parses_and_weights_sum_to_one():
    p = load_portfolio(EXAMPLE)
    assert sum(h.weight for h in p.holdings) == pytest.approx(1.0)
    assert "CASH" not in p.tickers() and "069500.KS" in p.tickers()
    by = {h.ticker: h for h in p.holdings}
    assert by["069500.KS"].currency == "KRW" and by["SPY"].currency == "USD"  # 티커 접미사로 추정
    assert by["000660.KS"].beta == 1.3 and by["CASH"].is_cash


def test_values_are_converted_to_weights_only():
    p = parse_portfolio({"cash": 2_000_000, "holdings": [
        {"ticker": "A.KS", "value": 6_000_000}, {"ticker": "B", "value": 2_000_000, "asset_class": "bond"}]})
    w = {h.ticker: h.weight for h in p.holdings}
    assert w == pytest.approx({"A.KS": 0.6, "B": 0.2, "CASH": 0.2})
    assert all(not hasattr(h, "value") for h in p.holdings)  # 금액은 남기지 않는다


@pytest.mark.parametrize("raw", [
    {}, {"holdings": []},
    {"holdings": [{"ticker": "A", "weight": 0.5}, {"ticker": "B", "value": 100}]},  # 섞어 쓰기
    {"holdings": [{"ticker": "A", "weight": 0.5}, {"ticker": "A", "weight": 0.5}]},  # 중복
    {"holdings": [{"ticker": "A", "weight": -0.5}, {"ticker": "B", "weight": 1.5}]},
    {"holdings": [{"name": "이름만", "weight": 1.0}]},
])
def test_bad_portfolio_files_are_rejected(raw):
    with pytest.raises(ConfigError):
        parse_portfolio(raw)


def test_rolling_beta_recovers_the_slope():
    bench = _bench()
    beta, n = rolling_beta(_asset(bench, 1.5).pct_change(), bench.pct_change(), 36, 12)
    assert beta == pytest.approx(1.5) and n == 36
    noisy, _ = rolling_beta(_asset(bench, 0.7, noise=0.02).pct_change(), bench.pct_change(), 60, 12)
    assert noisy == pytest.approx(0.7, abs=0.2)
    short, n = rolling_beta(_asset(bench, 1.0).pct_change().iloc[-8:], bench.pct_change(), 36, 12)
    assert np.isnan(short) and n == 8


def test_portfolio_beta_is_the_weighted_sum_with_fallbacks():
    bench = _bench()
    prices = pd.DataFrame({"A.KS": _asset(bench, 1.2), "B.KS": _asset(bench, 0.4), "NEW.KS": _asset(bench, 2.0)})
    prices.loc[prices.index[:-6], "NEW.KS"] = np.nan  # 상장 6개월: 추정 불가
    p = parse_portfolio({"holdings": [
        {"ticker": "A.KS", "weight": 0.4}, {"ticker": "B.KS", "weight": 0.2},
        {"ticker": "NEW.KS", "weight": 0.1, "beta": 1.8},  # 파일 값
        {"ticker": "NOPRICE.KS", "weight": 0.1},  # 주식 가정 1.0
        {"ticker": "BOND.KS", "weight": 0.1, "asset_class": "bond"},  # 채권 가정 0.0
        {"ticker": "CASH", "weight": 0.1}]})
    res = portfolio_beta(p, prices, bench, IDX[-1], 36, 12)
    t = res.table
    assert t.loc["A.KS", "beta"] == pytest.approx(1.2) and t.loc["A.KS", "source"] == "추정"
    assert t.loc["NEW.KS", "beta"] == 1.8 and t.loc["NEW.KS", "source"] == "파일 값"
    assert t.loc["NOPRICE.KS", "beta"] == 1.0 and t.loc["BOND.KS", "beta"] == 0.0
    assert t.loc["CASH", "beta"] == 0.0
    assert res.portfolio_beta == pytest.approx(0.4 * 1.2 + 0.2 * 0.4 + 0.1 * 1.8 + 0.1 * 1.0)
    assert res.assumed_weight == pytest.approx(0.2)


def test_beta_uses_only_data_up_to_as_of():
    bench = _bench()
    prices = pd.DataFrame({"A.KS": _asset(bench, 1.0)})
    p = parse_portfolio({"holdings": [{"ticker": "A.KS", "weight": 1.0}]})
    cut = IDX[47]
    base = portfolio_beta(p, prices, bench, cut, 36, 12).portfolio_beta
    changed = prices.copy()
    changed.loc[changed.index > cut] *= 3.0
    wild = bench.copy()
    wild.loc[wild.index > cut] *= np.linspace(1, 5, int((wild.index > cut).sum()))
    assert portfolio_beta(p, changed, wild, cut, 36, 12).portfolio_beta == pytest.approx(base)


def test_hedge_notional_is_ratio_times_beta():
    assert hedge_notional(0.75, 0.8, 1.0) == pytest.approx(0.6)
    assert hedge_notional(0.0, 1.2, 1.0) == 0.0  # 헤지 OFF 면 0
    assert hedge_notional(0.5, -0.3, 1.0) == 0.0  # 음의 베타는 헤지할 것이 없다
    assert hedge_notional(0.75, 2.0, 1.0) == 1.0  # 상한
    assert np.isnan(hedge_notional(0.5, float("nan"), 1.0))


def test_snapshot_sizes_the_hedge_by_portfolio_beta(cfg):
    """헤지가 켜진 달: 권고 명목 = 비율 x 베타. 규칙(히스테리시스)은 그대로이고 크기만 바뀐다."""
    from macro_regime_taa.config import DEMO_OVERRIDES, deep_merge, load_config

    full = build_signals(load_market_data(cfg), cfg)
    on = full.hedge["on"]
    date = on[on].index[len(on[on]) // 2]
    cfg_then = load_config(None, deep_merge(DEMO_OVERRIDES, {"as_of": f"{date:%Y-%m-%d}"}))
    portfolio = load_portfolio(EXAMPLE)
    data = load_market_data(cfg_then, portfolio=portfolio)
    signals = build_signals(data, cfg_then)
    snap = build_snapshot(data, signals, cfg_then)
    assert bool(snap.hedge["on"]) and snap.hedge["ratio"] > 0
    assert snap.hedge["ratio"] == full.hedge.loc[date, "ratio"]  # 보유 내역은 신호 자체를 바꾸지 않는다
    assert 0.2 < snap.beta.portfolio_beta < 1.2
    assert snap.hedge_notional == pytest.approx(snap.hedge["ratio"] * snap.beta.portfolio_beta)
    assert snap.beta.table.loc["CASH", "beta"] == 0.0
    # 같은 지수를 따라가는 ETF 의 베타는 1 근처 (KOSPI 대비 KODEX 200)
    assert snap.beta.table.loc["069500.KS", "beta"] == pytest.approx(1.0, abs=0.05)
    payload = to_json(snap)
    assert payload["signals"]["hedge"]["hedge_notional"] == pytest.approx(snap.hedge_notional, abs=1e-6)
    assert payload["signals"]["hedge"]["on"] is True

    without = build_snapshot(load_market_data(cfg_then), signals, cfg_then)
    assert without.beta is None and np.isnan(without.hedge_notional)
    assert to_json(without)["signals"]["hedge"]["hedge_notional"] is None


def test_hedge_off_means_zero_notional(cfg, data, signals):
    portfolio = load_portfolio(EXAMPLE)
    with_port = load_market_data(cfg, portfolio=portfolio)
    snap = build_snapshot(with_port, signals, cfg)
    if not bool(snap.hedge["on"]):
        assert snap.hedge_notional == 0.0
    assert snap.beta is not None


def test_amounts_never_reach_the_outputs(tmp_path, capsys):
    """금액으로 적은 보유 내역: 리포트와 JSON 에 금액이 한 글자도 나오지 않는다."""
    port = tmp_path / "portfolio.local.yaml"
    port.write_text(yaml.safe_dump({"cash": 3_141_592, "holdings": [
        {"ticker": "069500.KS", "name": "K200", "value": 27_182_818},
        {"ticker": "SPY", "name": "US", "value": 16_180_339},
        {"ticker": "IEF", "name": "UST", "value": 14_142_135, "asset_class": "bond"}]}, allow_unicode=True), encoding="utf-8")
    out_json = tmp_path / "latest.json"
    assert main(["report", "--demo", "--portfolio", str(port), "--json", str(out_json), "--out-dir", str(tmp_path)]) == 0
    printed = capsys.readouterr().out
    text = (tmp_path / "macro_regime_taa_2026-11-30_demo.md").read_text(encoding="utf-8") + printed + out_json.read_text(encoding="utf-8")
    for secret in ("3141592", "27182818", "16180339", "14142135", "3,141,592", "27,182,818"):
        assert secret not in text
    assert "포트폴리오 베타" in printed and "보유 내역 기준 베타" in text
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["signals"]["hedge"]["portfolio_beta"] is not None


def test_missing_price_for_a_holding_is_a_warning_not_a_crash(cfg, monkeypatch):
    import macro_regime_taa.pipeline as pipeline

    real = pipeline.load_prices

    def flaky(tickers, *args, **kwargs):
        if "DELISTED.KS" in tickers:
            raise pipeline.DataError("가격을 받지 못한 티커: ['DELISTED.KS']")
        return real(tickers, *args, **kwargs)

    monkeypatch.setattr(pipeline, "load_prices", flaky)
    portfolio = parse_portfolio({"holdings": [
        {"ticker": "005930.KS", "weight": 0.5}, {"ticker": "DELISTED.KS", "weight": 0.3}, {"ticker": "CASH", "weight": 0.2}]})
    data = load_market_data(cfg, portfolio=portfolio)
    assert any("DELISTED.KS" in w for w in data.warnings)
    snap = build_snapshot(data, build_signals(data, cfg), cfg)
    assert snap.beta.table.loc["DELISTED.KS", "source"] == "가정"
    assert snap.beta.table.loc["005930.KS", "source"] == "추정"
