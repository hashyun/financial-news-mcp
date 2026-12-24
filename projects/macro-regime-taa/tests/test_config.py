from pathlib import Path

import pytest
import yaml

from macro_regime_taa.config import (
    DEFAULT_CONFIG_PATH,
    ConfigError,
    config_from_dict,
    deep_merge,
    load_config,
    load_raw,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "config.example.yaml"


def test_default_config_is_valid():
    cfg = load_config()
    assert abs(sum(a.strategic_weight for a in cfg.assets) - 1.0) < 1e-9
    assert cfg.cash in cfg.tickers
    assert cfg.benchmark.ticker == "^KS11"
    # 유니버스, 카나리아, 벤치마크, 환율이 모두 내려받기 목록에 들어간다
    assert {"SPY", "069500.KS", "BND", "^KS11", "KRW=X"} <= set(cfg.all_tickers())


def test_example_matches_packaged_default():
    """examples/ 의 예시 파일이 패키지 기본값과 어긋나지 않게 한다."""
    assert yaml.safe_load(EXAMPLE.read_text(encoding="utf-8")) == yaml.safe_load(
        DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    )
    assert load_config(EXAMPLE) == load_config()


def test_deep_merge_merges_dicts_and_replaces_lists():
    merged = deep_merge({"a": {"x": 1, "y": [1, 2]}, "b": 1}, {"a": {"y": [3]}, "c": 2})
    assert merged == {"a": {"x": 1, "y": [3]}, "b": 1, "c": 2}


def test_user_file_overrides_default(tmp_path):
    path = tmp_path / "my.local.yaml"
    path.write_text("taa:\n  turnover_band: 0.1\nhedge:\n  on_votes: 2\n", encoding="utf-8")
    cfg = load_config(path)
    assert cfg.taa.turnover_band == 0.1
    assert cfg.hedge.on_votes == 2
    assert cfg.taa.max_weight == load_config().taa.max_weight


@pytest.mark.parametrize(
    "override, message",
    [
        ({"taa": {"turnover_bnad": 0.1}}, "알 수 없는 키"),
        ({"regime": {"momentum_short": 12}}, "momentum_short"),
        ({"hedge": {"on_votes": 1, "off_votes": 1}}, "off_votes"),
        ({"hedge": {"growth_region": "JP"}}, "growth_region"),
        ({"data": {"price_source": "bloomberg"}}, "price_source"),
        ({"universe": {"cash": "SPY"}}, "role=cash"),
        ({"portfolio": {"current_weights": {"SPY": 0.5, "BIL": 0.4}}}, "합이 1"),
        ({"portfolio": {"current_weights": {"QQQ": 1.0}}}, "유니버스에 없는"),
    ],
)
def test_invalid_config_is_rejected(override, message):
    with pytest.raises(ConfigError, match=message):
        load_config(None, override)


def test_strategic_weights_must_sum_to_one():
    raw = load_raw()
    raw["universe"]["assets"][0]["strategic_weight"] = 0.5
    with pytest.raises(ConfigError, match="합이 1"):
        config_from_dict(raw)


def test_cash_asset_has_no_upper_bound():
    cfg = load_config()
    lo, hi = cfg.bounds()
    assert hi[cfg.tickers.index(cfg.cash)] == 1.0
    assert max(h for t, h in zip(cfg.tickers, hi) if t != cfg.cash) == cfg.taa.max_weight


# --------------------------------------------------------------------------- v2 에서 더한 키


def test_cash_asset_can_be_swapped_with_one_key():
    """universe.cash 에 cash_options 의 티커를 적으면 role=cash 자산이 그 티커로 바뀐다 (전략 비중은 그대로)."""
    base = load_config()
    assert base.cash == "BIL" and base.cash_has_fx_risk  # 달러 현금: 원화 기준으로는 환위험
    assert {o.ticker for o in base.cash_options} >= {"BIL", "153130.KS"}
    krw = load_config(None, {"universe": {"cash": "153130.KS"}})
    assert krw.cash == "153130.KS" and "BIL" not in krw.tickers
    spec = krw.asset("153130.KS")
    assert spec.role == "cash" and spec.currency == "KRW" and spec.asset_class == "cash"
    assert spec.strategic_weight == base.asset("BIL").strategic_weight
    assert krw.tickers.index("153130.KS") == base.tickers.index("BIL")  # 자리도 그대로
    assert not krw.cash_has_fx_risk
    assert "153130.KS" in krw.all_tickers() and "BIL" not in krw.all_tickers()
    lo, hi = krw.bounds()
    assert hi[krw.tickers.index("153130.KS")] == 1.0
    assert load_config(None, {"universe": {"cash": "BIL"}}) == base  # BIL 도 선택지로 남아 있다


def test_old_style_user_config_still_loads(tmp_path):
    """v1 때 쓰던 설정 파일(새 키가 하나도 없는 것)이 그대로 읽힌다."""
    path = tmp_path / "old.local.yaml"
    path.write_text(
        "universe:\n  cash: BIL\n  canary: [EEM, BND]\n"
        "taa:\n  tilt_strength: 0.5\n  canary_strength: 0.3\n  turnover_band: 0.04\n  trend: {sma_months: 8}\n"
        "regime:\n  prob_scale: 0.8\n"
        "macro:\n  indicators:\n"
        "    - {id: g, name: g, provider: fred, series: INDPRO, region: US, dimension: growth, transform: yoy, sign: 1, lag_months: 1, weight: 1.0}\n"
        "    - {id: p, name: p, provider: fred, series: CPIAUCSL, region: US, dimension: inflation, transform: yoy}\n",
        encoding="utf-8",
    )
    cfg = load_config(path)
    assert cfg.taa.canary_strength == 0.3 and cfg.taa.trend.sma_months == 8 and cfg.regime.prob_scale == 0.8
    assert [s.timing for s in cfg.indicators] == ["coincident", "coincident"]  # 새 필드는 기본값
    assert [s.signal for s in cfg.indicators] == ["momentum", "momentum"] and not cfg.indicators[0].optional
    assert cfg.taa.method == "risk_budget" and cfg.model.enabled


@pytest.mark.parametrize(
    "override, message",
    [
        ({"model": {"refit_every": 0}}, "refit_every"),
        ({"model": {"disagreement_shrink": 2.0}}, "disagreement_shrink"),
        ({"calibration": {"bins": 1}}, "bins"),
        ({"hedge": {"beta_min_obs": 2}}, "beta_min_obs"),
        ({"regime": {"direction_window": 0}}, "direction_window"),
        ({"portfolio": {"files": "x"}}, "알 수 없는 키"),
        ({"universe": {"cash_options": [{"ticker": "X", "name": "x", "color": "red"}]}}, "알 수 없는 키"),
    ],
)
def test_invalid_new_keys_are_rejected(override, message):
    with pytest.raises(ConfigError, match=message):
        load_config(None, override)


def test_indicator_timing_and_signal_are_validated():
    raw = load_raw()
    raw["macro"]["indicators"][0]["timing"] = "early"
    with pytest.raises(ConfigError, match="timing"):
        config_from_dict(raw)
    raw = load_raw()
    raw["macro"]["indicators"][0]["signal"] = "slope"
    with pytest.raises(ConfigError, match="signal"):
        config_from_dict(raw)


def test_unverified_codes_are_labelled_in_the_shipped_files():
    """확인하지 못한 코드(ECOS, 국내 ETF)는 설정 파일에 '미확인'으로 적혀 있어야 한다."""
    for path in (DEFAULT_CONFIG_PATH, EXAMPLE, EXAMPLE.with_name("portfolio.example.yaml")):
        assert "미확인" in path.read_text(encoding="utf-8"), path
    text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    assert "ecos-items" in text
    assert "코드 미확인" in load_config(None, {"universe": {"cash": "153130.KS"}}).asset("153130.KS").name
