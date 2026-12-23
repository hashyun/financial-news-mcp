import numpy as np
import pandas as pd
import pytest

from vol_target.data import clean_ohlc, load_many, load_ohlc, log_returns, simulate_garch, synthetic_ohlc
from vol_target.estimators import daily_variance_proxy, garman_klass, parkinson, rogers_satchell


def test_synthetic_is_deterministic_and_consistent(stock):
    again = synthetic_ohlc("TEST_STOCK", n=1500, seed=11, asset_class="equity")
    pd.testing.assert_frame_equal(stock, again)
    other = synthetic_ohlc("TEST_STOCK", n=1500, seed=12, asset_class="equity")
    assert not np.allclose(stock["close"], other["close"])
    assert (stock["high"] >= stock[["open", "close"]].max(axis=1) - 1e-12).all()
    assert (stock["low"] <= stock[["open", "close"]].min(axis=1) + 1e-12).all()
    assert (stock > 0).all().all()
    assert stock.index.is_monotonic_increasing and stock.index.is_unique


def test_synthetic_has_volatility_clustering(stock):
    r2 = log_returns(stock) ** 2
    acf = [r2.autocorr(k) for k in range(1, 11)]
    assert np.mean(acf) > 0.05  # 제곱수익률 자기상관이 양수
    r = log_returns(stock)
    assert abs(r.autocorr(1)) < 0.08  # 수익률 자체는 거의 무상관


def test_synthetic_levels_and_correlation(stock, bond):
    vs = log_returns(stock).std() * np.sqrt(252)
    vb = log_returns(bond).std() * np.sqrt(252)
    assert 0.12 < vs < 0.70 and 0.02 < vb < 0.20 and vb < vs
    other = synthetic_ohlc("TEST_STOCK_2", n=1500, seed=11)
    c = np.corrcoef(log_returns(stock), log_returns(other))[0, 1]
    assert 0.3 < c < 0.7  # 공통 시장 요인


def test_range_matches_conditional_variance(stock):
    # 범위 추정량과 수익률 제곱이 같은 분산 과정에서 나왔는지: 수준 비율과 시간에 따른 동행
    r2 = (log_returns(stock) ** 2)
    gk = daily_variance_proxy(stock, "gk").iloc[1:]
    assert 0.8 < gk.mean() / r2.mean() < 1.1
    a = r2.rolling(60).mean().dropna()
    b = gk.rolling(60).mean().dropna()
    assert np.corrcoef(a, b)[0, 1] > 0.8


def test_range_estimators_unbiased_on_brownian_motion():
    # 변동성이 일정한 브라운 운동(잘게 쪼갠 경로)에서 세 추정량 모두 sigma^2 에 가깝다
    rng = np.random.default_rng(0)
    n, steps, sig = 1500, 1000, 0.02
    path = np.cumsum(rng.standard_normal((n, steps)) * sig / np.sqrt(steps), axis=1)
    o = np.zeros(n)
    df = pd.DataFrame({"open": np.exp(o), "high": np.exp(np.maximum(path.max(1), 0)),
                       "low": np.exp(np.minimum(path.min(1), 0)), "close": np.exp(path[:, -1])})
    for est in (parkinson, garman_klass, rogers_satchell):
        ratio = est(df).mean() / sig**2
        assert 0.90 < ratio < 1.03, (est.__name__, ratio)  # 이산 관측이라 약간 아래로 치우침
    # Garman-Klass 가 Parkinson 보다 분산이 작다
    assert garman_klass(df).std() < parkinson(df).std()


def test_simulate_garch_unconditional_variance():
    e, s2 = simulate_garch(40_000, 2e-6, 0.05, 0.90, 0.04, seed=3)
    uncond = 2e-6 / (1 - 0.05 - 0.90 - 0.02)
    assert abs(e.var() / uncond - 1) < 0.15
    with pytest.raises(ValueError):
        simulate_garch(10, 1e-6, 0.2, 0.9)


def test_csv_roundtrip_and_cleaning(tmp_path, stock):
    raw = stock.iloc[:50].copy()
    raw.columns = [c.upper() for c in raw.columns]
    raw.iloc[3, 1] = raw.iloc[3, 3] * 0.9  # 고가가 종가보다 낮은 잘못된 행
    raw.iloc[5, 0] = np.nan
    raw.to_csv(tmp_path / "ABC.csv")
    df = load_ohlc("ABC", source="csv", csv_dir=tmp_path)
    assert list(df.columns) == ["open", "high", "low", "close"]
    assert len(df) == 49
    assert (df["high"] >= df["close"]).all()
    with pytest.raises(FileNotFoundError):
        load_ohlc("NOPE", source="csv", csv_dir=tmp_path)


def test_clean_handles_yfinance_multiindex(stock):
    df = stock.iloc[:5].copy()
    df.columns = pd.MultiIndex.from_product([["Open", "High", "Low", "Close"], ["XYZ"]])
    assert list(clean_ohlc(df).columns) == ["open", "high", "low", "close"]


def test_loader_dispatch(tmp_path):
    with pytest.raises(ValueError):
        load_ohlc("X", source="bloomberg")
    out = load_many(["A", "B"], source="synthetic", asset_classes={"B": "bond"}, n=300)
    assert set(out) == {"A", "B"} and len(out["A"]) == 300


def test_cache_is_used_without_network(tmp_path, stock):
    # 캐시 파일이 있으면 yahoo 소스라도 네트워크 없이 읽는다
    stock.iloc[:100].to_csv(tmp_path / "yahoo_FAKE.csv")
    df = load_ohlc("FAKE", source="yahoo", cache_dir=tmp_path, cache_hours=1e6)
    assert len(df) == 100
