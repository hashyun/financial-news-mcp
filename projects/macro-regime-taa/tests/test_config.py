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
