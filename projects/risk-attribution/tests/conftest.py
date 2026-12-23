import numpy as np
import pandas as pd
import pytest

from risk_attribution.data import synthetic_factor_returns, synthetic_prices, to_returns

TICKERS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
BENCH = "BENCH"
FLAT = {"MKT": 1.0, "SMB": 0.0, "HML": 0.0, "MOM": 0.0, "idio_vol": 0.02}


@pytest.fixture(scope="session")
def market():
    """Synthetic returns for six stocks and a benchmark, plus the factors that generated them."""
    prices = synthetic_prices([*TICKERS, BENCH], "2021-01-04", "2024-12-31", seed=11, loadings={BENCH: FLAT})
    rets = to_returns(prices)
    factors = synthetic_factor_returns("2021-01-04", "2024-12-31", seed=11).reindex(rets.index)
    weights = pd.Series([0.3, 0.25, 0.15, 0.12, 0.1, 0.08], index=TICKERS)
    return {"prices": prices, "returns": rets[TICKERS], "bench": rets[BENCH], "factors": factors, "weights": weights}


@pytest.fixture
def rng():
    return np.random.default_rng(12345)
