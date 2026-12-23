import io
import zipfile

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from risk_attribution import data, factors
from risk_attribution.data import load_prices, synthetic_factor_returns, synthetic_prices, to_returns

KF_SAMPLE = """This file was created by CMPT_ME_BEME_RETS using the 202501 CRSP database.
The Tbill return is the simple daily rate.

,Mkt-RF,SMB,HML,RF
19260701,    0.10,   -0.25,   -0.27,    0.009
19260702,    0.45,   -0.33,   -0.06,    0.009
19260706,   -99.99,    0.30,   -0.39,    0.009

Copyright 2025 Kenneth R. French
"""


def test_synthetic_is_seeded_and_order_independent():
    a = synthetic_prices(["X", "Y", "Z"], "2022-01-03", "2023-12-29", seed=3)
    b = synthetic_prices(["Z", "X"], "2022-01-03", "2023-12-29", seed=3)
    pd.testing.assert_series_equal(a["X"], b["X"])
    pd.testing.assert_series_equal(a["Z"], b["Z"])
    c = synthetic_prices(["X"], "2022-01-03", "2023-12-29", seed=4)
    assert not np.allclose(a["X"], c["X"])
    assert (a > 0).all().all()


def test_synthetic_has_fat_tails_and_factor_structure():
    f = synthetic_factor_returns("2010-01-04", "2024-12-31", seed=5)
    assert stats.kurtosis(f["MKT"]) > 1.0                      # excess kurtosis: fatter than normal
    assert 0.10 < f["MKT"].std() * np.sqrt(252) < 0.30
    r = to_returns(synthetic_prices(["P", "Q"], "2010-01-04", "2024-12-31", seed=5))
    assert stats.kurtosis(r["P"]) > 1.0
    assert r["P"].corr(f["MKT"].reindex(r.index)) > 0.3        # common market factor
    # volatility clustering: squared market returns are autocorrelated
    sq = f["MKT"] ** 2
    assert sq.autocorr(1) > 0.03


def test_csv_source_roundtrip(tmp_path):
    p = synthetic_prices(["A", "B"], "2023-01-02", "2023-06-30", seed=1)
    path = tmp_path / "prices.csv"
    p.to_csv(path)
    got = load_prices(["B", "A"], "2023-02-01", "2023-05-31", source="csv", csv_path=path)
    assert list(got.columns) == ["B", "A"]
    assert got.index.min() >= pd.Timestamp("2023-02-01") and got.index.max() <= pd.Timestamp("2023-05-31")
    np.testing.assert_allclose(got["A"], p.loc[got.index, "A"])
    with pytest.raises(ValueError):
        load_prices(["A", "NOPE"], "2023-02-01", source="csv", csv_path=path)


def test_yahoo_source_uses_cache_without_network(tmp_path, monkeypatch):
    fake = synthetic_prices(["A", "B"], "2023-01-02", "2023-06-30", seed=1)
    calls = []

    def fake_yahoo(tickers, start, end):
        calls.append(tickers)
        return fake[tickers]

    monkeypatch.setattr(data, "_load_yahoo", fake_yahoo)
    one = load_prices(["A", "B"], "2023-01-02", "2023-06-30", source="yahoo", cache_dir=tmp_path)
    two = load_prices(["A", "B"], "2023-01-02", "2023-06-30", source="yahoo", cache_dir=tmp_path)
    assert len(calls) == 1 and len(list(tmp_path.glob("prices_yahoo_*.csv"))) == 1
    pd.testing.assert_frame_equal(one, two, check_freq=False)


def test_unknown_source():
    with pytest.raises(ValueError):
        load_prices(["A"], "2023-01-02", source="bloomberg")


def test_returns_are_simple_and_gap_filled():
    p = pd.DataFrame({"A": [100.0, 110.0, np.nan, 121.0]}, index=pd.bdate_range("2024-01-01", periods=4))
    r = to_returns(p)
    np.testing.assert_allclose(r["A"], [0.10, 0.0, 0.10])


def test_ken_french_parser():
    df = factors.parse_ken_french_csv(KF_SAMPLE)
    assert list(df.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert df.index[0] == pd.Timestamp("1926-07-01") and len(df) == 3
    assert df.iloc[0]["Mkt-RF"] == pytest.approx(0.0010) and df.iloc[1]["RF"] == pytest.approx(0.00009)
    assert np.isnan(df.iloc[2]["Mkt-RF"])                      # -99.99 is the missing-value code


def test_ken_french_loader_with_fake_download(tmp_path, monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("F-F_Research_Data_Factors_daily.CSV", KF_SAMPLE)

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=0: Resp(buf.getvalue()))
    df = factors.load_factors("ken_french", cache_dir=tmp_path)
    assert list(df.columns) == ["MKT", "SMB", "HML", "RF"] and len(df) == 2
    assert (tmp_path / "ken_french_F-F_Research_Data_Factors_daily.csv").exists()


def test_proxy_factors_recover_synthetic_factors():
    flat = {"MKT": 1.0, "SMB": 0.0, "HML": 0.0, "MOM": 0.0, "idio_vol": 0.01}
    load = {"M": flat, "S": {**flat, "SMB": 1.0}, "V": {**flat, "HML": 1.0}}
    r = to_returns(synthetic_prices(["M", "S", "V"], "2020-01-02", "2023-12-29", seed=2, loadings=load))
    true = synthetic_factor_returns("2020-01-02", "2023-12-29", seed=2).reindex(r.index)
    spec = {"MKT": {"long": "M"}, "SMB": {"long": "S", "short": "M"}, "HML": {"long": "V", "short": "M"}}
    f = factors.build_proxy_factors(r, spec, rf_daily=0.0)
    for name in spec:
        assert f[name].corr(true[name]) > 0.9
    orth = factors.build_proxy_factors(r, spec, orthogonalize=True)
    assert abs(orth["SMB"].corr(orth["MKT"])) < 1e-8 and abs(orth["HML"].corr(orth["MKT"])) < 1e-8
