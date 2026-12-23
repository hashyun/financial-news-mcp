"""Factor returns: Ken French library, ETF proxy factors (Korea), CSV, synthetic."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from .data import synthetic_factor_returns

KEN_FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{name}_CSV.zip"


def parse_ken_french_csv(text: str) -> pd.DataFrame:
    """Parse the first table of a Ken French CSV (values in percent -> decimals).

    File layout: free-text preamble, a header line starting with a comma, rows
    keyed by YYYYMMDD (daily) or YYYYMM (monthly), then a blank line and
    possibly further tables (annual) which are ignored.
    """
    lines = text.replace("\r", "").split("\n")
    start = next((i for i, ln in enumerate(lines) if ln.startswith(",")), None)
    if start is None:
        raise ValueError("Ken French CSV: header line not found")
    cols = [c.strip() for c in lines[start].split(",")[1:]]
    rows, idx = [], []
    for ln in lines[start + 1:]:
        parts = [p.strip() for p in ln.split(",")]
        if not parts[0].isdigit():
            break
        idx.append(parts[0])
        rows.append([float(p) for p in parts[1:1 + len(cols)]])
    if not rows:
        raise ValueError("Ken French CSV: no data rows")
    fmt = "%Y%m%d" if len(idx[0]) == 8 else "%Y%m"
    df = pd.DataFrame(rows, columns=cols, index=pd.to_datetime(idx, format=fmt))
    df = df.where(df > -99.0)   # -99.99 / -999 mark missing values
    return df / 100.0


def load_ken_french(
    name: str = "F-F_Research_Data_Factors_daily",
    cache_dir: str | Path | None = "data",
    timeout: float = 30.0,
) -> pd.DataFrame:
    """Download one dataset from the Ken French data library (cached as CSV).

    Tries a direct zip download first, then pandas-datareader as a fallback.
    Columns for the default dataset: Mkt-RF, SMB, HML, RF (daily, decimals).
    Note these are USD factors for US stocks; see README for the caveat.
    """
    cache = Path(cache_dir) / f"ken_french_{name}.csv" if cache_dir else None
    if cache is not None and cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    try:
        from urllib.request import urlopen

        with urlopen(KEN_FRENCH_URL.format(name=name), timeout=timeout) as resp:  # noqa: S310
            payload = resp.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            text = zf.read(zf.namelist()[0]).decode("latin-1")
        df = parse_ken_french_csv(text)
    except Exception as direct_err:  # fallback path
        try:
            from pandas_datareader import data as pdr  # lazy: optional dependency

            df = pdr.DataReader(name, "famafrench", start="1990-01-01")[0] / 100.0
            if isinstance(df.index, pd.PeriodIndex):
                df.index = df.index.to_timestamp()
        except Exception as err:
            raise RuntimeError(f"Ken French download failed ({direct_err}); fallback failed ({err})") from err
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache)
    return df


def build_proxy_factors(
    returns: pd.DataFrame,
    proxies: Mapping[str, Mapping[str, str]],
    rf_daily: float | pd.Series = 0.0,
    orthogonalize: bool = False,
) -> pd.DataFrame:
    """Factor-mimicking returns from traded ETFs.

    Each factor is ``long - short`` (a zero-investment spread, in the spirit of
    Fama-French 1993 long-short portfolios) or, with no short leg, ``long - rf``.
    ETF spreads are crude: they carry fees, are long-only tilts rather than
    pure factor portfolios, and are usually still correlated with the market.
    ``orthogonalize=True`` removes the market component b*MKT from every other
    factor (the first factor without a short leg is treated as the market).
    """
    out = {}
    market = None
    for name, spec in proxies.items():
        long = returns[spec["long"]]
        if spec.get("short"):
            out[name] = long - returns[spec["short"]]
        else:
            out[name] = long - rf_daily
            market = market or name
    f = pd.DataFrame(out).dropna()
    if orthogonalize and market is not None:
        m = f[market]
        for name in f.columns:
            if name != market:
                beta = np.cov(f[name], m)[0, 1] / m.var()
                f[name] = f[name] - beta * m
    return f


def load_factors(source: str, *, returns: pd.DataFrame | None = None, proxies=None, rf_daily=0.0,
                 orthogonalize: bool = False, datasets=None, csv_path=None, cache_dir="data",
                 start: str | None = None, end: str | None = None, seed: int = 7) -> pd.DataFrame:
    """Dispatch on factor source. Returns daily factor returns (an ``RF`` column, if present, is the risk-free rate)."""
    if source == "synthetic":
        return synthetic_factor_returns(start, end, seed)
    if source == "proxy":
        if not proxies:
            raise ValueError("factors.source='proxy' needs factors.proxies")
        return build_proxy_factors(returns, proxies, rf_daily, orthogonalize)
    if source == "ken_french":
        frames = [load_ken_french(name, cache_dir) for name in (datasets or ["F-F_Research_Data_Factors_daily"])]
        df = pd.concat(frames, axis=1).dropna()
        df = df.loc[:, ~df.columns.duplicated()]
        return df.rename(columns={"Mkt-RF": "MKT", "Mom": "MOM"})
    if source == "csv":
        return pd.read_csv(csv_path, index_col=0, parse_dates=True).sort_index()
    raise ValueError(f"unknown factor source: {source!r}")
