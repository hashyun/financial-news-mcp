"""공통 픽스처. 전부 합성 데이터라 네트워크가 필요 없다."""

from __future__ import annotations

import pytest

from macro_regime_taa.config import DEMO_OVERRIDES, load_config
from macro_regime_taa.data.macro import load_macro
from macro_regime_taa.data.prices import load_prices
from macro_regime_taa.pipeline import assemble, build_signals, load_market_data


@pytest.fixture(scope="session")
def cfg():
    return load_config(None, DEMO_OVERRIDES)


@pytest.fixture(scope="session")
def data(cfg):
    return load_market_data(cfg)


@pytest.fixture(scope="session")
def signals(data, cfg):
    return build_signals(data, cfg)


@pytest.fixture(scope="session")
def raw(cfg):
    """(일간 가격, 기준월 색인 지표) 원자료."""
    d = cfg.data
    classes = {a.ticker: a.asset_class for a in cfg.assets}
    daily = load_prices(cfg.all_tickers(), d.start, d.synthetic_end, "synthetic",
                        seed=d.synthetic_seed, asset_classes=classes)
    macro = load_macro(cfg.indicators, d.macro_start, d.synthetic_end, "synthetic", seed=d.synthetic_seed)
    return daily, macro


@pytest.fixture(scope="session")
def rebuild(cfg):
    """원자료에서 신호를 다시 만드는 함수."""

    def _run(daily, macro, cutoff=None):
        cutoff = cutoff or cfg.data.synthetic_end
        return build_signals(assemble(daily, macro, cfg, cutoff), cfg)

    return _run
