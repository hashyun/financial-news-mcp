import pytest

from vol_target.data import synthetic_ohlc


@pytest.fixture(scope="session")
def stock():
    return synthetic_ohlc("TEST_STOCK", n=1500, seed=11, asset_class="equity")


@pytest.fixture(scope="session")
def bond():
    return synthetic_ohlc("TEST_BOND", n=1500, seed=11, asset_class="bond")
