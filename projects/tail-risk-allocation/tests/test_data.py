import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from tail_risk_allocation.data import load_epu, load_epu_csv, load_prices, make_synthetic, to_returns


def test_synthetic_is_seeded():
    a = make_synthetic(n_days=600, seed=1)
    b = make_synthetic(n_days=600, seed=1)
    c = make_synthetic(n_days=600, seed=2)
    assert a.prices.equals(b.prices) and a.epu.equals(b.epu)
    assert not a.prices.equals(c.prices)
    assert a.prices.index[-1] == pd.Timestamp("2025-12-31")
    assert (a.prices > 0).all().all() and a.epu.gt(0).all()


def test_synthetic_tails_depend_on_state(market):
    r = market.returns["KR_EQ"]
    calm, stress = r[market.state == 0], r[market.state == 2]
    assert stress.std() > calm.std()
    assert stats.kurtosis(stress) > stats.kurtosis(calm)
    # the index is informative about the state but not a perfect label
    by_state = np.log(market.epu).groupby(market.state).mean()
    assert by_state.is_monotonic_increasing
    eq = market.returns[["KR_EQ", "US_EQ"]]
    assert eq[market.state == 2].corr().iloc[0, 1] > eq[market.state == 0].corr().iloc[0, 1]


def test_load_prices_synthetic_and_csv_round_trip(tmp_path):
    kw = {"n_days": 300, "seed": 1}
    px = load_prices({"KOSPI": "KR_EQ", "GOLD": "GOLD"}, source="synthetic", synthetic_kwargs=kw)
    assert list(px.columns) == ["KOSPI", "GOLD"] and len(px) == 300
    path = tmp_path / "prices.csv"
    px.to_csv(path)
    back = load_prices(["KOSPI", "GOLD"], source="csv", path=path, start="2025-06-01")
    assert back.index.min() >= pd.Timestamp("2025-06-01")
    assert np.allclose(back.to_numpy(), px.loc[back.index].to_numpy())
    with pytest.raises(KeyError):
        load_prices(["NOPE"], source="csv", path=path)
    with pytest.raises(KeyError):
        load_prices(["NOPE"], source="synthetic", synthetic_kwargs=kw)
    with pytest.raises(ValueError):
        load_prices(["KOSPI"], source="bloomberg")


def test_to_returns_aligns_calendars():
    idx = pd.bdate_range("2024-01-01", periods=6)
    px = pd.DataFrame({"a": [100, 101, np.nan, 103, 104, 105.0], "b": [50, 50, 51, 52, np.nan, 53.0]}, index=idx)
    r = to_returns(px)
    assert len(r) == 5 and not r.isna().any().any()
    assert r["a"].iloc[1] == 0.0  # holiday in market a carried forward


def test_epu_csv_layouts(tmp_path):
    # policyuncertainty.com style: Year, Month, value, plus a footnote row
    p1 = tmp_path / "korea.csv"
    p1.write_text("Year,Month,Korea_EPU\n2023,11,150.5\n2023,12,170.25\n2024,1,160\nSource: note,,\n", encoding="utf-8")
    s = load_epu_csv(p1)
    assert list(s.index) == list(pd.to_datetime(["2023-11-01", "2023-12-01", "2024-01-01"]))
    assert s.iloc[1] == 170.25
    # FRED export style: date, value with '.' for missing
    p2 = tmp_path / "fred.csv"
    p2.write_text("observation_date,USEPUINDXD\n2024-01-01,100.5\n2024-01-02,.\n2024-01-03,90\n", encoding="utf-8")
    s2 = load_epu(source="csv", path=p2)
    assert len(s2) == 2 and s2.name == "USEPUINDXD"
    with pytest.raises(ValueError):
        load_epu(source="csv")


def test_network_packages_are_not_imported():
    for mod in ("yfinance", "FinanceDataReader", "pandas_datareader"):
        assert mod not in sys.modules


def test_yahoo_loader_code_path_with_fake_module(tmp_path, monkeypatch):
    """Exercises the Yahoo branch and the CSV cache against a stand-in for yfinance (no network)."""
    import types

    calls = []

    def fake_download(ticker, start=None, end=None, auto_adjust=True, progress=False):
        calls.append(ticker)
        idx = pd.bdate_range("2024-01-01", periods=30, tz="America/New_York")
        close = pd.Series(np.linspace(100, 110, 30), index=idx)
        # recent yfinance versions return a column MultiIndex (field, ticker)
        return pd.DataFrame({("Close", ticker): close, ("Volume", ticker): 1.0})

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=fake_download))
    px = load_prices({"KOSPI": "^KS11", "GOLD": "GLD"}, source="yahoo", start="2024-01-01",
                     cache_dir=tmp_path)
    assert list(px.columns) == ["KOSPI", "GOLD"] and px.index.tz is None and len(px) == 30
    assert calls == ["^KS11", "GLD"]
    again = load_prices({"KOSPI": "^KS11", "GOLD": "GLD"}, source="yahoo", start="2024-01-01",
                        cache_dir=tmp_path)
    assert calls == ["^KS11", "GLD"]  # second call is served from the cache
    assert np.allclose(again.to_numpy(), px.to_numpy())


def test_fred_loader_code_path_with_fake_csv(tmp_path, monkeypatch):
    """Exercises the FRED CSV fallback and cache with a patched reader (no network)."""
    import tail_risk_allocation.data as data

    real_read_csv = pd.read_csv
    seen = []

    def fake_read_csv(src, *args, **kwargs):
        if isinstance(src, str) and src.startswith("https://fred.stlouisfed.org/"):
            seen.append(src)
            return pd.DataFrame({"observation_date": ["2024-01-01", "2024-01-02", "2024-01-03"],
                                 "USEPUINDXD": ["120.5", ".", "98.0"]})
        return real_read_csv(src, *args, **kwargs)

    monkeypatch.setitem(sys.modules, "pandas_datareader", None)  # force the fallback
    monkeypatch.setattr(data.pd, "read_csv", fake_read_csv)
    s = load_epu(source="fred", series="USEPUINDXD", cache_dir=tmp_path)
    assert len(seen) == 1 and seen[0].endswith("id=USEPUINDXD")
    assert list(s.to_numpy()) == [120.5, 98.0]
    s2 = load_epu(source="fred", series="USEPUINDXD", cache_dir=tmp_path)
    assert len(seen) == 1 and np.allclose(s2.to_numpy(), s.to_numpy())


def test_threshold_plot(tmp_path, rng):
    pytest.importorskip("matplotlib")
    from tail_risk_allocation.plots import threshold_diagnostics

    path = threshold_diagnostics(rng.standard_t(4, size=1500), tmp_path / "t.png", chosen=1.5)
    assert path.exists() and path.stat().st_size > 5000
