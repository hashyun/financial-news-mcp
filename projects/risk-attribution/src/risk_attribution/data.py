"""Price loaders: yahoo | fdr | csv | synthetic. External libraries are imported lazily."""
from __future__ import annotations

import hashlib
import zlib
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from . import TRADING_DAYS

SYNTHETIC_FACTORS = ["MKT", "SMB", "HML", "MOM"]
SYNTHETIC_DEFAULT_END = "2026-11-30"
# A market-wide stress episode is injected on these dates so that window replays have something to show.
SYNTHETIC_STRESS = ("2020-02-20", "2020-03-19")


# --------------------------------------------------------------------------- synthetic
def _std_t(rng: np.random.Generator, df: float, size) -> np.ndarray:
    """Student-t draws rescaled to unit variance (fat tails, df > 2)."""
    return rng.standard_t(df, size=size) * np.sqrt((df - 2.0) / df)


@lru_cache(maxsize=8)
def _synthetic_market(start: str, end: str, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Daily factor returns and the common variance multiplier h_t.

    Market: GARCH(1,1) variance multiplier (omega=0.05, alpha=0.06, beta=0.89, mean 1;
    Bollerslev 1986) with unit-variance t(5) innovations. Other factors: t(6)
    innovations sharing part of the volatility regime.
    """
    idx = pd.bdate_range(start, end)
    n = len(idx)
    if n < 2:
        raise ValueError("synthetic date range is empty")
    rng = np.random.default_rng([seed, 1])
    z = _std_t(rng, 5.0, n)
    h = np.ones(n)
    for t in range(1, n):
        h[t] = 0.05 + 0.06 * h[t - 1] * min(z[t - 1] ** 2, 9.0) + 0.89 * h[t - 1]
    stress = np.asarray((idx >= SYNTHETIC_STRESS[0]) & (idx <= SYNTHETIC_STRESS[1]))
    h = np.where(stress, h * 4.0, h)
    drift = np.where(stress, -0.012, 0.07 / TRADING_DAYS)
    out = {"MKT": drift + 0.17 / np.sqrt(TRADING_DAYS) * np.sqrt(h) * z}
    for name, vol, prem in (("SMB", 0.07, 0.01), ("HML", 0.07, 0.02), ("MOM", 0.09, 0.03)):
        out[name] = prem / TRADING_DAYS + vol / np.sqrt(TRADING_DAYS) * h ** 0.25 * _std_t(rng, 6.0, n)
    return pd.DataFrame(out, index=idx), h


def synthetic_factor_returns(start: str, end: str | None = None, seed: int = 7) -> pd.DataFrame:
    """Seeded synthetic factor returns (MKT, SMB, HML, MOM), business-day index."""
    return _synthetic_market(str(start), str(end or SYNTHETIC_DEFAULT_END), int(seed))[0].copy()


def synthetic_loadings(ticker: str, seed: int = 7) -> dict[str, float]:
    """Deterministic per-ticker loadings; depends only on (seed, ticker), not on call order."""
    rng = np.random.default_rng([seed, zlib.crc32(ticker.encode()), 2])
    load = {"MKT": float(rng.uniform(0.6, 1.5))}
    for name in SYNTHETIC_FACTORS[1:]:
        load[name] = float(rng.normal(0.0, 0.4))
    load["idio_vol"] = float(rng.uniform(0.15, 0.35))   # annualised
    load["price0"] = float(np.round(rng.uniform(5_000, 300_000), -2))
    return load


def synthetic_prices(
    tickers: Iterable[str],
    start: str,
    end: str | None = None,
    seed: int = 7,
    loadings: Mapping[str, Mapping[str, float]] | None = None,
) -> pd.DataFrame:
    """Prices from r_i = b_i'f + e_i with fat-tailed (t4) idiosyncratic noise.

    ``loadings`` overrides the hashed defaults per ticker, e.g.
    ``{"069500.KS": {"MKT": 1.0, "SMB": 0, "HML": 0, "MOM": 0, "idio_vol": 0.02}}``.
    """
    end = str(end or SYNTHETIC_DEFAULT_END)
    factors, h = _synthetic_market(str(start), end, int(seed))
    cols = {}
    for tk in tickers:
        load = synthetic_loadings(tk, seed)
        load.update((loadings or {}).get(tk, {}))
        rng = np.random.default_rng([seed, zlib.crc32(tk.encode()), 3])
        eps = load["idio_vol"] / np.sqrt(TRADING_DAYS) * h ** 0.25 * _std_t(rng, 4.0, len(factors))
        r = sum(load.get(f, 0.0) * factors[f].to_numpy() for f in SYNTHETIC_FACTORS) + eps
        r = np.clip(r, -0.3, 0.3)   # KRX daily price limit
        cols[tk] = load["price0"] * np.cumprod(1.0 + r)
    return pd.DataFrame(cols, index=factors.index)


# --------------------------------------------------------------------------- real sources
def _cache_path(cache_dir: str | Path, source: str, tickers: list[str], start: str, end: str | None) -> Path:
    key = hashlib.sha1("|".join([*sorted(tickers), start, str(end)]).encode()).hexdigest()[:12]
    return Path(cache_dir) / f"prices_{source}_{key}_{date.today():%Y%m%d}.csv"


def _load_yahoo(tickers: list[str], start: str, end: str | None) -> pd.DataFrame:
    import yfinance as yf  # lazy: optional dependency

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    close = raw["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    return close


def _load_fdr(tickers: list[str], start: str, end: str | None) -> pd.DataFrame:
    import FinanceDataReader as fdr  # lazy: optional dependency

    index_map = {"^KS11": "KS11", "^KQ11": "KQ11", "^KS200": "KS200"}
    cols = {}
    for tk in tickers:
        code = index_map.get(tk, tk.split(".")[0])
        cols[tk] = fdr.DataReader(code, start, end)["Close"]
    return pd.DataFrame(cols)


def read_price_csv(path: str | Path) -> pd.DataFrame:
    """Wide CSV: first column dates, one column per ticker (adjusted close)."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.columns = [str(c).strip() for c in df.columns]
    return df.sort_index()


def load_prices(
    tickers: Iterable[str],
    start: str,
    end: str | None = None,
    source: str = "yahoo",
    csv_path: str | Path | None = None,
    cache_dir: str | Path | None = "data",
    seed: int = 7,
    synthetic_loadings_override: Mapping[str, Mapping[str, float]] | None = None,
) -> pd.DataFrame:
    """Adjusted close prices, columns in the order of ``tickers``, DatetimeIndex."""
    tickers = list(dict.fromkeys(tickers))
    if source == "synthetic":
        return synthetic_prices(tickers, start, end, seed, synthetic_loadings_override)
    if source == "csv":
        if not csv_path:
            raise ValueError("source='csv' needs data.csv_path")
        df = read_price_csv(csv_path)
    elif source in ("yahoo", "fdr"):
        cache = _cache_path(cache_dir, source, tickers, start, end) if cache_dir else None
        if cache is not None and cache.exists():
            df = read_price_csv(cache)
        else:
            df = (_load_yahoo if source == "yahoo" else _load_fdr)(tickers, start, end)
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(cache)
    else:
        raise ValueError(f"unknown price source: {source!r}")
    missing = [t for t in tickers if t not in df.columns or df[t].notna().sum() == 0]
    if missing:
        raise ValueError(f"no price data for: {missing}")
    df.index = pd.DatetimeIndex(pd.to_datetime(df.index)).tz_localize(None)
    df = df.loc[df.index >= pd.Timestamp(start), tickers].sort_index()
    if end:
        df = df.loc[df.index <= pd.Timestamp(end)]
    return df.astype(float)


def to_returns(prices: pd.DataFrame, ffill_limit: int = 5) -> pd.DataFrame:
    """Simple daily returns. Short gaps (halts, holidays of one market) are forward-filled first.

    Simple (not log) returns are used so that portfolio return = sum_i w_i r_i holds exactly.
    """
    # 중간 공백(거래정지·휴장)은 길이와 상관없이 직전 가격으로 채운다. 그래야 재개일 수익률이
    # 공백 전 가격 대비로 계산돼 급락·급등이 표본에서 사라지지 않는다. 시작 전과 마지막 가격
    # 이후는 채우지 않는다 (상장 전·거래 종료를 0% 수익률로 위장하지 않기 위해).
    # ffill_limit 은 이전 버전과의 호환을 위해 남겨 둔 인자이며 더는 쓰지 않는다.
    filled = prices.ffill().where(prices.bfill().notna())
    return filled.pct_change(fill_method=None).iloc[1:]


def long_gaps(prices: pd.DataFrame, min_rows: int = 6) -> dict[str, int]:
    """Longest interior run of missing prices per column, for columns where it is >= min_rows."""
    out: dict[str, int] = {}
    for col in prices.columns:
        s = prices[col]
        inside = s.ffill().notna() & s.bfill().notna()
        miss = (s.isna() & inside).astype(int)
        if not miss.any():
            continue
        run = miss.groupby((miss == 0).cumsum()).cumsum().max()
        if run >= min_rows:
            out[str(col)] = int(run)
    return out
