"""실제 로더는 네트워크 없이 검증할 수 있는 부분(응답 해석, 열 구조 처리, 캐시)만 확인한다."""

import io
import os
import sys
import types
import urllib.error

import numpy as np
import pandas as pd
import pytest

from macro_regime_taa.data import macro as macro_mod
from macro_regime_taa.data.macro import (
    fetch_ecos,
    fetch_fred,
    load_macro,
    parse_ecos_rows,
    parse_fred_observations,
    to_reference_month,
)
from macro_regime_taa.data.prices import (
    DataError,
    extract_close,
    fdr_symbol,
    last_complete_month_end,
    load_prices,
    to_base_currency,
    to_month_end,
)

# --------------------------------------------------------------------------- month-end handling


@pytest.mark.parametrize(
    "date, expected",
    [("2026-12-24", "2026-11-30"), ("2026-11-30", "2026-11-30"), ("2026-12-01", "2026-11-30"),
     ("2024-02-29", "2024-02-29"), ("2024-03-30", "2024-02-29")],
)
def test_last_complete_month_end(date, expected):
    assert last_complete_month_end(date) == pd.Timestamp(expected)


def test_to_month_end_drops_the_month_in_progress():
    days = pd.bdate_range("2026-09-01", "2026-12-24")
    daily = pd.DataFrame({"A": np.arange(len(days), dtype=float)}, index=days)
    monthly = to_month_end(daily, last_complete_month_end("2026-12-24"))
    assert list(monthly.index) == list(pd.to_datetime(["2026-09-30", "2026-10-31", "2026-11-30"]))
    assert monthly["A"].iloc[-1] == daily.loc[:"2026-11-30", "A"].iloc[-1]


def test_to_base_currency_converts_only_usd_assets():
    idx = pd.date_range("2026-01-31", periods=3, freq="ME")
    monthly = pd.DataFrame({"SPY": [100.0, 110.0, 120.0], "069500.KS": [30000.0, 31000.0, 32000.0]}, index=idx)
    fx = pd.Series([1300.0, 1400.0, 1350.0], index=idx)
    out = to_base_currency(monthly, {"SPY": "USD", "069500.KS": "KRW"}, fx, "KRW")
    assert list(out["SPY"]) == [130000.0, 154000.0, 162000.0]
    assert list(out["069500.KS"]) == [30000.0, 31000.0, 32000.0]
    pd.testing.assert_frame_equal(to_base_currency(monthly, {}, None, "local"), monthly)
    with pytest.raises(DataError):
        to_base_currency(monthly, {"SPY": "USD"}, None, "KRW")


# --------------------------------------------------------------------------- price loaders


def _frame():
    idx = pd.bdate_range("2026-01-01", periods=5)
    return pd.DataFrame({"SPY": np.linspace(100, 104, 5), "TLT": np.linspace(90, 86, 5)}, index=idx)


def test_csv_source_wide_and_per_ticker(tmp_path):
    frame = _frame()
    frame.to_csv(tmp_path / "prices.csv")
    wide = load_prices(["TLT", "SPY"], "2026-01-01", source="csv", csv_dir=tmp_path)
    assert list(wide.columns) == ["TLT", "SPY"]
    assert np.allclose(wide["SPY"], frame["SPY"])

    per = tmp_path / "per"
    per.mkdir()
    frame[["SPY"]].rename(columns={"SPY": "Adj Close"}).to_csv(per / "SPY.csv")
    frame[["TLT"]].rename(columns={"TLT": "Close"}).to_csv(per / "TLT.csv")
    single = load_prices(["SPY", "TLT"], "2026-01-01", source="csv", csv_dir=per)
    assert np.allclose(single.to_numpy(), frame.to_numpy())

    with pytest.raises(DataError, match="CSV가 없습니다"):
        load_prices(["GLD"], "2026-01-01", source="csv", csv_dir=per)


def test_missing_ticker_is_an_error(tmp_path):
    _frame().to_csv(tmp_path / "prices.csv")
    with pytest.raises(DataError, match="GLD"):
        load_prices(["SPY", "GLD"], "2026-01-01", source="csv", csv_dir=tmp_path)


@pytest.mark.parametrize("layout", ["price_first", "ticker_first", "flat"])
def test_extract_close_handles_yfinance_layouts(layout):
    frame = _frame()
    if layout == "flat":
        raw = pd.DataFrame({"Open": frame["SPY"] - 1, "Close": frame["SPY"]})
        out = extract_close(raw, ["SPY"])
        assert list(out.columns) == ["SPY"]
    else:
        parts = {("Close", t): frame[t] for t in frame} | {("Open", t): frame[t] - 1 for t in frame}
        raw = pd.DataFrame(parts)
        if layout == "ticker_first":
            raw.columns = raw.columns.swaplevel(0, 1)
        out = extract_close(raw, ["SPY", "TLT"])
        assert np.allclose(out[["SPY", "TLT"]].to_numpy(), frame.to_numpy())
    with pytest.raises(DataError):
        extract_close(pd.DataFrame(), ["SPY"])


def test_yahoo_source_uses_adjusted_close_and_inclusive_end(monkeypatch, tmp_path):
    calls = {}

    def download(tickers, start=None, end=None, auto_adjust=None, **kwargs):
        calls.update(tickers=tickers, start=start, end=end, auto_adjust=auto_adjust)
        frame = _frame()
        return pd.DataFrame({("Close", t): frame[t] for t in tickers})

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=download))
    out = load_prices(["SPY", "TLT"], "2026-01-01", "2026-01-07", "yahoo", cache_dir=tmp_path)
    assert calls["auto_adjust"] is True
    assert calls["end"] == "2026-01-08"  # yfinance 의 end 는 그날을 빼므로 하루 뒤로 넘긴다
    assert list(out.columns) == ["SPY", "TLT"] and len(out) == 5

    # 두 번째 호출은 캐시에서 읽는다 (내려받기가 실패해도 된다)
    def boom(*args, **kwargs):
        raise RuntimeError("network down")

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=boom))
    again = load_prices(["SPY", "TLT"], "2026-01-01", "2026-01-07", "yahoo", cache_dir=tmp_path)
    assert np.allclose(again.to_numpy(), out.to_numpy())

    # 캐시가 오래됐고 내려받기도 실패하면 경고와 함께 오래된 캐시를 쓴다
    cache_file = next(tmp_path.glob("prices_yahoo_*.csv"))
    os.utime(cache_file, (0, 0))
    with pytest.warns(UserWarning, match="오래된 캐시"):
        stale = load_prices(["SPY", "TLT"], "2026-01-01", "2026-01-07", "yahoo", cache_dir=tmp_path)
    assert len(stale) == 5


def test_yahoo_source_without_yfinance_gives_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "yfinance", None)
    with pytest.raises(ImportError, match=r"macro-regime-taa\[data\]"):
        load_prices(["SPY"], "2026-01-01", source="yahoo", use_cache=False)


def test_fdr_symbol_mapping():
    assert fdr_symbol("069500.KS") == "069500"
    assert fdr_symbol("^KS11") == "KS11"
    assert fdr_symbol("KRW=X") == "USD/KRW"
    assert fdr_symbol("SPY") == "SPY"


def test_unknown_source_is_rejected():
    with pytest.raises(ValueError):
        load_prices(["SPY"], "2026-01-01", source="bloomberg")


# --------------------------------------------------------------------------- macro loaders


def test_parse_fred_observations():
    payload = {"observations": [{"date": "2026-01-01", "value": "101.5"}, {"date": "2026-02-01", "value": "."},
                                {"date": "2026-03-01", "value": "102.25"}]}
    series = parse_fred_observations(payload, "INDPRO")
    assert series.iloc[0] == 101.5 and np.isnan(series.iloc[1]) and series.iloc[2] == 102.25
    frame = to_reference_month(series.to_frame("x"))
    assert list(frame.index) == list(pd.to_datetime(["2026-01-31", "2026-02-28", "2026-03-31"]))
    with pytest.raises(DataError, match="Bad Request"):
        parse_fred_observations({"error_code": 400, "error_message": "Bad Request"}, "INDPRO")


def test_parse_ecos_rows():
    payload = {"StatisticSearch": {"list_total_count": 2, "row": [
        {"TIME": "202601", "DATA_VALUE": "99.8"}, {"TIME": "202602", "DATA_VALUE": "100.1"}]}}
    series = parse_ecos_rows(payload, "901Y067")
    assert list(series.index) == list(pd.to_datetime(["2026-01-01", "2026-02-01"]))
    assert list(series) == [99.8, 100.1]
    with pytest.raises(DataError, match="INFO-200"):
        parse_ecos_rows({"RESULT": {"CODE": "INFO-200", "MESSAGE": "해당하는 데이터가 없습니다."}}, "901Y067")
    duplicated = {"StatisticSearch": {"row": [{"TIME": "202601", "DATA_VALUE": "1"}, {"TIME": "202601", "DATA_VALUE": "2"}]}}
    with pytest.raises(DataError, match="items"):
        parse_ecos_rows(duplicated, "901Y067")


def test_api_keys_come_from_environment(monkeypatch):
    monkeypatch.delenv("ECOS_API_KEY", raising=False)
    with pytest.raises(DataError, match="ECOS_API_KEY"):
        fetch_ecos("901Y067", ["I16E"], "2020-01-01")

    seen = {}

    def fake_get(url, what):
        seen["url"] = url
        if "ecos" in url:
            return {"StatisticSearch": {"row": [{"TIME": "202001", "DATA_VALUE": "100"}]}}
        return {"observations": [{"date": "2020-01-01", "value": "1.0"}]}

    monkeypatch.setattr(macro_mod, "_get_json", fake_get)
    monkeypatch.setenv("ECOS_API_KEY", "ecos-test-key")
    fetch_ecos("901Y067", ["I16E"], "2020-01-01", "2020-12-31")
    assert seen["url"].endswith("/StatisticSearch/ecos-test-key/json/kr/1/10000/901Y067/M/202001/202012/I16E")

    monkeypatch.setenv("FRED_API_KEY", "fred-test-key")
    series = fetch_fred("INDPRO", "2020-01-01")
    assert "series_id=INDPRO" in seen["url"] and "api_key=fred-test-key" in seen["url"]
    assert series.iloc[0] == 1.0


def test_http_errors_do_not_leak_the_api_key(monkeypatch):
    def fail(url, timeout=None):
        raise urllib.error.HTTPError(url, 400, "Bad Request", None, io.BytesIO(b""))

    monkeypatch.setattr(macro_mod.urllib.request, "urlopen", fail)
    with pytest.raises(DataError) as info:
        fetch_fred("INDPRO", "2020-01-01", api_key="super-secret")
    assert "super-secret" not in str(info.value)
    assert "HTTP 400" in str(info.value)
    assert info.value.__cause__ is None  # 원래 예외(URL 포함)를 물고 가지 않는다


def test_macro_csv_source(cfg, tmp_path):
    idx = pd.date_range("2020-01-01", periods=6, freq="MS")  # 월초 날짜로 저장돼 있어도 기준월 말일로 맞춘다
    frame = pd.DataFrame({s.id: np.arange(6, dtype=float) + i for i, s in enumerate(cfg.indicators)}, index=idx)
    frame.to_csv(tmp_path / "macro.csv")
    out = load_macro(cfg.indicators, "2020-01-01", source="csv", csv_dir=tmp_path)
    assert out.index[0] == pd.Timestamp("2020-01-31") and len(out) == 6
    assert list(out.columns) == [s.id for s in cfg.indicators]
    frame.drop(columns="kr_cpi").to_csv(tmp_path / "macro.csv")
    with pytest.raises(DataError, match="kr_cpi"):
        load_macro(cfg.indicators, "2020-01-01", source="csv", csv_dir=tmp_path)
    # 선택 지표(v2 에서 더한 것)의 열이 없으면 경고만 하고 빈 열로 둔다: v1 때 만든 CSV 가 그대로 읽힌다
    optional = [s.id for s in cfg.indicators if s.optional]
    frame.drop(columns=optional).to_csv(tmp_path / "macro.csv")
    with pytest.warns(UserWarning, match="us_slope"):
        old = load_macro(cfg.indicators, "2020-01-01", source="csv", csv_dir=tmp_path)
    assert old[optional].isna().all().all() and old["us_indpro"].notna().all()


# --------------------------------------------------------------------------- v2: 일간 계열, 금리차, 선택 지표


def test_to_reference_month_takes_last_valid_value_per_column():
    """일간 계열과 월간 계열을 한 표에 합쳐도 열마다 그 달의 마지막 유효 값을 쓴다."""
    daily = pd.Series([1.0, 1.1, np.nan, 2.0, 2.2], index=pd.to_datetime(
        ["2026-01-29", "2026-01-30", "2026-01-31", "2026-02-26", "2026-02-27"]))  # 1/31 은 휴일('.' -> NaN)
    monthly = pd.Series([100.0, 101.0], index=pd.to_datetime(["2026-01-01", "2026-02-01"]))
    out = to_reference_month(pd.DataFrame({"spread": daily, "index": monthly}))
    assert list(out.index) == list(pd.to_datetime(["2026-01-31", "2026-02-28"]))
    assert out["spread"].tolist() == [1.1, 2.2]  # NaN 이 아니라 1/30 의 값
    assert out["index"].tolist() == [100.0, 101.0]  # 월초 날짜의 월간 값이 일간 행에 밀려 사라지지 않는다
    gap = to_reference_month(pd.Series([1.0, 3.0], index=pd.to_datetime(["2026-01-15", "2026-03-15"])).to_frame("x"))
    assert len(gap) == 3 and np.isnan(gap["x"].iloc[1])  # 빠진 달은 NaN 으로 채운 연속 색인


def _ind(cfg, name):
    return next(s for s in cfg.indicators if s.id == name)


def test_spread_indicator_is_the_difference_of_two_series(cfg, monkeypatch):
    calls = []

    def fake_ecos(stat_code, items, start, end=None, api_key=None):
        calls.append((stat_code, tuple(items)))
        idx = pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-01"])
        level = {"5050000": [3.0, 3.2, 3.1], "5020000": [2.6, 2.5, 2.9]}[items[0]]
        return pd.Series(level, index=idx)

    monkeypatch.setattr(macro_mod, "fetch_ecos", fake_ecos)
    spec = _ind(cfg, "kr_slope")
    series = macro_mod._fetch_spec(spec, "2026-01-01", None)
    assert calls == [(spec.series, spec.items), (spec.minus_series, spec.minus_items)]
    assert series.tolist() == pytest.approx([0.4, 0.7, 0.2])  # 10년 - 3년
    assert series.index[0] == pd.Timestamp("2026-01-31")


def test_optional_indicator_failure_is_a_warning_and_core_failure_is_an_error(cfg, monkeypatch):
    def fake_fred(series_id, start, end=None, api_key=None):
        if series_id in ("T10Y3M", "INDPRO"):
            raise DataError(f"FRED {series_id}: HTTP 400")
        return pd.Series([1.0, 2.0], index=pd.to_datetime(["2026-01-01", "2026-02-01"]))

    monkeypatch.setattr(macro_mod, "fetch_fred", fake_fred)
    slope = _ind(cfg, "us_slope")
    assert slope.optional
    with pytest.warns(UserWarning, match="us_slope"):
        frame = load_macro([slope, _ind(cfg, "us_credit")], "2026-01-01", source="api", use_cache=False)
    assert frame["us_slope"].isna().all() and frame["us_credit"].notna().all()  # 빈 열로 남고 나머지는 받는다
    core = _ind(cfg, "us_indpro")
    assert not core.optional
    with pytest.raises(DataError, match="INDPRO"):  # 핵심 지표는 조용히 넘기지 않는다
        load_macro([core], "2026-01-01", source="api", use_cache=False)


def test_missing_optional_indicator_drops_out_of_the_regime_with_a_warning(cfg, raw):
    from macro_regime_taa.pipeline import assemble, build_signals

    daily, macro = raw
    broken = macro.copy()
    broken["kr_slope"] = np.nan  # 코드가 틀려 못 받은 경우
    data = assemble(daily, broken, cfg, cfg.data.synthetic_end)
    assert any("한국 국고채 금리차" in w and "빠집니다" in w for w in data.warnings)
    signals = build_signals(data, cfg)
    assert signals.regime.probs.loc[data.as_of].notna().all()  # 나머지 지표로 계산은 된다
    assert signals.target.target.loc[data.as_of].sum() == pytest.approx(1.0)
