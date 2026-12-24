import numpy as np
import pytest

from tail_risk_allocation.data import make_synthetic
from tail_risk_allocation.regimes import prepare_uncertainty, quantile_regimes


@pytest.fixture(scope="session")
def market():
    """Small seeded synthetic market shared by the tests (default world: skewed)."""
    return make_synthetic(n_days=3000, seed=3)


@pytest.fixture(scope="session")
def market_elliptical():
    """The version-1 (multivariate t) world with the same seed and length."""
    return make_synthetic(n_days=3000, seed=3, world="elliptical")


@pytest.fixture(scope="session")
def regimes(market):
    unc = prepare_uncertainty(market.epu, market.returns.index)
    return quantile_regimes(unc)


@pytest.fixture()
def rng():
    return np.random.default_rng(12345)
