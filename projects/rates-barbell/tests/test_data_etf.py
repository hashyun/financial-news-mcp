import numpy as np
import pandas as pd
import pytest

from pathlib import Path

from rates_barbell import data
from rates_barbell.etf import empirical_duration, instrument_from_meta, load_etf_meta

LEGACY = Path(__file__).with_name("legacy_meta.yaml")  # v1 형식 (숫자만), 지어낸 값


def test_synthetic_is_seeded_and_shaped():
    a, b = data.load_yields("KR", "synthetic"), data.load_yields("KR", "synthetic")
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(data.load_yields("KR", "synthetic", seed=8))
    assert list(a.columns) == data.SYN_TENORS["KR"] and len(a) == data.SYN_DAYS
    assert a.to_numpy().min() > 0 and a.to_numpy().max() < 0.12
    us = data.load_yields("US", "synthetic")
    assert a.index.equals(us.index)


def test_yield_at_interpolates():
    y = pd.DataFrame({2.0: [0.02, 0.03], 10.0: [0.04, 0.05]}, index=pd.to_datetime(["2024-01-01", "2024-01-02"]))
    assert data.yield_at(y, 6.0).tolist() == pytest.approx([0.03, 0.04])
    assert data.yield_at(y, 30.0).tolist() == pytest.approx([0.04, 0.05])


def test_empirical_duration_recovers_stated_on_synthetic():
    meta = load_etf_meta(LEGACY)
    prices = data.load_prices(list(meta), "synthetic", etf_meta=meta)
    for tk, m in meta.items():
        y = data.load_yields(m["market"], "synthetic")
        for freq in ("W-FRI", None):
            e = empirical_duration(prices[tk], y, m["tenor"], freq=freq, lookback=None)
            assert e["duration"] == pytest.approx(m["duration"], rel=0.05, abs=0.15), (tk, freq)
            assert e["r2"] > 0.8


def test_instrument_from_meta_sources():
    meta = load_etf_meta(LEGACY)
    cur = instrument_from_meta("148070", meta, curve=lambda t: 0.035, ytm_source="curve")
    assert cur.ytm == pytest.approx(0.035) and cur.convexity > cur.duration**2 * 0.8
    st = instrument_from_meta("148070", meta, ytm_source="stated")
    assert st.ytm == meta["148070"]["ytm"]
    with pytest.raises(ValueError):
        instrument_from_meta("148070", meta, ytm_source="curve")


def test_csv_loaders_roundtrip(tmp_path):
    y = data.load_yields("KR", "synthetic").iloc[-30:]
    yc = (y * 100).set_axis([f"{c:g}Y" for c in y.columns], axis=1)
    yc.to_csv(tmp_path / "y.csv")
    back = data.load_yields("KR", "csv", csv_path=tmp_path / "y.csv")
    np.testing.assert_allclose(back.to_numpy(), y.to_numpy(), atol=1e-12)
    assert list(back.columns) == list(y.columns)
    p = data.load_prices(["AAA", "BBB"], "synthetic").iloc[-30:]
    p.to_csv(tmp_path / "p.csv")
    np.testing.assert_allclose(data.load_prices(["BBB"], "csv", csv_path=tmp_path / "p.csv")["BBB"], p["BBB"])
    with pytest.raises(KeyError):
        data.load_prices(["ZZZ"], "csv", csv_path=tmp_path / "p.csv")


def test_real_loaders_parse_mocked_responses(monkeypatch):
    """네트워크 없이 응답 꼴만 흉내 낸 검사. 실제 API 응답과 같은지는 확인하지 못했다."""
    def fake(url, timeout=30.0):
        if "ecos.bok.or.kr" in url:
            assert "/817Y002/D/20240101/20240105/" in url and "/KEY/" in url
            return {"StatisticSearch": {"row": [{"TIME": "20240102", "DATA_VALUE": "3.25"},
                                                {"TIME": "20240103", "DATA_VALUE": "3.30"}]}}
        assert "series_id=DGS" in url and "api_key=FK" in url
        return {"observations": [{"date": "2024-01-01", "value": "."}, {"date": "2024-01-02", "value": "4.10"}]}

    monkeypatch.setattr(data, "_http_json", fake)
    kr = data.fetch_ecos_yields("2024-01-01", "2024-01-05", api_key="KEY")
    assert list(kr.columns) == sorted(data.ECOS_KTB_ITEMS) and kr.iloc[0, 0] == pytest.approx(0.0325)
    assert kr.attrs["missing_tenors"] == []
    us = data.fetch_fred_yields("2024-01-01", api_key="FK")
    assert len(us) == 1 and us[10.0].iloc[0] == pytest.approx(0.041)
    monkeypatch.delenv("ECOS_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        data.fetch_ecos_yields("2024-01-01")
    with pytest.raises(ValueError):
        data.load_yields("KR", "fred")
