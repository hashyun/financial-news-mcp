import numpy as np
import pytest

from tail_risk_allocation import allocation as al
from tail_risk_allocation.scenarios import filter_panel
from tail_risk_allocation.stability import weight_stability

ASSETS = ["KR_EQ", "US_EQ", "KR_BOND", "US_BOND", "CREDIT", "GOLD"]


def weights(scen):
    return {"tail_risk_budget": al.tail_risk_budget(scen, 0.975), "erc_vol": al.erc_vol(np.cov(scen.T))}


def test_bands_and_noise_flags(market, regimes):
    panel = filter_panel(market.returns[ASSETS], model="ewma")
    st = weight_stability(panel, regimes.labels, "stress", weights, ASSETS, n_boot=12, block=10, n_sims=3000, seed=1)
    assert st.n_boot == 12 and st.block == 10 and st.level == 0.90
    b = st.bands
    assert set(b.index.get_level_values(0)) == {"tail_risk_budget", "erc_vol"}
    assert (b["lo"] <= b["mean"]).all() and (b["mean"] <= b["hi"]).all()
    assert b.loc["tail_risk_budget", "mean"].sum() == pytest.approx(1.0, abs=1e-6)
    # ERC depends only on the covariance, so it is steadier than the tail-based weights
    width = (b["hi"] - b["lo"]).groupby(level=0).mean()
    assert width["erc_vol"] < width["tail_risk_budget"]
    d = st.diffs
    assert set(d.index.get_level_values(1)) == set(ASSETS)
    assert all(bool(r["noise"]) == (r["lo"] <= 0.0 <= r["hi"]) for _, r in d.iterrows())
    assert d["mean"].astype(float).sum() == pytest.approx(0.0, abs=1e-6)  # both weight vectors sum to one
    # in the stressed regime of the skewed world the credit asset is over-held by ERC
    assert d.loc[("tail_risk_budget - erc_vol", "CREDIT"), "mean"] < 0
    again = weight_stability(panel, regimes.labels, "stress", weights, ASSETS, n_boot=12, block=10, n_sims=3000, seed=1)
    assert again.bands.equals(st.bands)
