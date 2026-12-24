import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from tail_risk_allocation.data import (SYNTHETIC_ASSETS, load_epu, load_epu_csv, load_prices, make_synthetic,
                                       skewed_t_innovations, to_returns)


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


def test_elliptical_world_is_the_version1_generator():
    # pinned so that results quoted for version 1 stay reproducible: the first six columns of the
    # default elliptical world must not change when the generator is extended
    m = make_synthetic(world="elliptical")
    assert list(m.returns.columns) == list(SYNTHETIC_ASSETS) and m.params["world"] == "elliptical"
    assert m.returns.iloc[:, :6].to_numpy().sum() == pytest.approx(5.398739675141986, abs=1e-9)
    assert float(np.quantile(-m.returns["KR_EQ"].to_numpy()[10:], 0.85)) == pytest.approx(0.009213271752, abs=1e-9)
    # adding the credit asset left the other series of the skewed world untouched as well
    a, b = make_synthetic(n_days=500, seed=4), make_synthetic(n_days=500, seed=4, skew=None, state_effect=1.0)
    assert a.returns.equals(b.returns)
    with pytest.raises(ValueError):
        make_synthetic(n_days=100, world="lognormal")


def test_skewed_world_is_not_elliptical_in_the_documented_way():
    big = make_synthetic(n_days=40000, seed=5)
    ell = make_synthetic(n_days=40000, seed=5, world="elliptical")
    stress, stress_e = big.returns[(big.state == 2).to_numpy()], ell.returns[(ell.state == 2).to_numpy()]
    calm = big.returns[(big.state == 0).to_numpy()]
    # equities and credit: heavier left tails, more so in stress; US bond skews the other way
    for name in ("KR_EQ", "US_EQ", "CREDIT"):
        assert stress[name].skew() < -0.8 and stress[name].skew() < calm[name].skew() - 0.5
        lo, hi = np.quantile(stress[name], [0.005, 0.995])
        assert -lo > 1.25 * hi
    assert stress["US_BOND"].skew() > 0.2
    assert abs(stats.skew(stress_e["KR_BOND"][np.abs(stress_e["KR_BOND"]) < 0.02])) < 0.3
    # credit looks safe by volatility but not by tail: ES / volatility well above the bond's
    def es_over_vol(x):
        loss = -x.to_numpy()
        v = np.quantile(loss, 0.975)
        return loss[loss >= v].mean() / loss.std()
    assert stress["CREDIT"].std() < 0.5 * stress["KR_EQ"].std()
    assert es_over_vol(stress["CREDIT"]) > es_over_vol(stress["KR_BOND"]) + 0.5
    assert abs(es_over_vol(stress_e["CREDIT"]) - es_over_vol(stress_e["KR_BOND"])) < 0.5
    # volatility by state is set by the same multipliers in both worlds
    assert stress["KR_EQ"].std() / calm["KR_EQ"].std() == pytest.approx(1.35 / 0.85, rel=0.2)


def test_skewed_t_innovations_have_unit_variance_and_reduce_to_t(rng):
    n, nu = 400000, 9.0
    normals = rng.standard_normal((n, 2))
    w = nu / rng.chisquare(nu, size=n)
    chol = np.linalg.cholesky(np.array([[1.0, 0.5], [0.5, 1.0]]))
    x = skewed_t_innovations(normals, w, chol, np.array([-0.6, 0.0]), nu)
    assert x.std(axis=0) == pytest.approx([1.0, 1.0], abs=0.03) and abs(x.mean(axis=0)).max() < 0.01
    assert stats.skew(x[:, 0]) < -0.5 and abs(stats.skew(x[:, 1])) < 0.1
    # gamma = 0 is the standardised multivariate t
    t = skewed_t_innovations(normals, w, chol, np.zeros(2), nu)
    assert np.allclose(t, (normals @ chol.T) * np.sqrt(w)[:, None] * np.sqrt((nu - 2) / nu))
    with pytest.raises(ValueError):
        skewed_t_innovations(normals, w, chol, np.zeros(2), 3.5)


def test_state_effect_scales_the_planted_differences():
    null = make_synthetic(n_days=30000, seed=6, state_effect=0.0)
    sd = null.returns["KR_EQ"].groupby(null.state).std()
    assert sd.max() / sd.min() < 1.1                       # no state effect left
    base = make_synthetic(n_days=30000, seed=6)
    sd1 = base.returns["KR_EQ"].groupby(base.state).std()
    assert sd1[2] / sd1[0] > 1.4
    assert null.params["state_effect"] == 0.0 and make_synthetic(n_days=200, epu_noise=0.0).epu.gt(0).all()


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
