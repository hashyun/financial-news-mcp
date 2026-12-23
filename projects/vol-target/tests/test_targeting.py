import numpy as np
import pandas as pd
import pytest

from vol_target.data import log_returns
from vol_target.evaluation import walk_forward
from vol_target.models import GJRGARCH
from vol_target.targeting import exposure_path, managed_returns, target_exposure, targeting_summary


def test_target_exposure():
    assert target_exposure(0.30, 0.15, 1.0) == pytest.approx(0.5)
    assert target_exposure(0.05, 0.15, 1.0) == 1.0  # 상한
    assert target_exposure(0.05, 0.15, 2.0) == 2.0
    assert target_exposure(0.0, 0.15) == 0.0 and target_exposure(float("nan"), 0.15) == 0.0


def test_band_and_smoothing():
    f = pd.Series([0.20, 0.21, 0.19, 0.205, 0.40, 0.41, 0.20])
    raw = exposure_path(f, 0.10, max_leverage=1.0)
    np.testing.assert_allclose(raw, 0.10 / f)
    banded = exposure_path(f, 0.10, band=0.10)
    assert banded.iloc[:4].nunique() == 1  # 작은 변화는 무시
    assert banded.iloc[4] == pytest.approx(0.25)  # 큰 변화는 따라감
    assert banded.diff().abs().sum() < raw.diff().abs().sum()
    sm = exposure_path(f, 0.10, smooth=0.5)
    assert sm.iloc[4] == pytest.approx(0.5 * sm.iloc[3] + 0.5 * 0.25)
    with pytest.raises(ValueError):
        exposure_path(f, 0.10, smooth=1.0)


def test_exposure_is_lagged():
    r = pd.Series([0.01, 0.02, -0.01, 0.03])
    e = pd.Series([0.5, 1.0, 0.2, 0.7])
    m = managed_returns(r, e)
    np.testing.assert_allclose(m.to_numpy(), [0.5 * 0.02, 1.0 * -0.01, 0.2 * 0.03])


def test_targeting_brings_realised_vol_to_target(stock):
    target = 0.15
    fvar = walk_forward(GJRGARCH(), stock, h=1, min_train=500, refit_every=250)
    exp = exposure_path(np.sqrt(fvar * 252), target, max_leverage=3.0)
    s = targeting_summary(log_returns(stock), exp, target)
    assert abs(s["managed_vol"] - target) < abs(s["unmanaged_vol"] - target)
    assert abs(s["managed_vol"] - target) < 0.02
    # 구간별 변동성도 목표 근처에 더 모인다
    assert s["managed_rolling_rmse"] < 0.5 * s["unmanaged_rolling_rmse"]
    # 무거래 구간을 주면 회전율이 준다
    banded = exposure_path(np.sqrt(fvar * 252), target, max_leverage=3.0, band=0.15)
    s2 = targeting_summary(log_returns(stock), banded, target)
    assert s2["annual_turnover"] < s["annual_turnover"]
    assert abs(s2["managed_vol"] - target) < 0.03
