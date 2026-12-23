"""OHLC 가격 로더. source = "yahoo" | "fdr" | "csv" | "synthetic".

외부 라이브러리(yfinance, FinanceDataReader)는 함수 안에서 늦게 import 한다.
모든 로더는 날짜 인덱스와 open/high/low/close 열을 가진 DataFrame을 돌려준다.
"""
from __future__ import annotations

import time
import zlib
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from . import TRADING_DAYS

OHLC_COLS = ["open", "high", "low", "close"]
SYNTHETIC_END = "2026-11-30"


# --------------------------------------------------------------------------
# 공통 정리
# --------------------------------------------------------------------------
def clean_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """열 이름을 소문자로 맞추고, 결측·0 이하 값을 버리고, 고가/저가를 시가·종가와 일관되게 고친다."""
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):  # yfinance가 (필드, 티커) 2단 열을 줄 때
        out.columns = out.columns.get_level_values(0)
    out.columns = [str(c).strip().lower() for c in out.columns]
    missing = [c for c in OHLC_COLS if c not in out.columns]
    if missing:
        raise ValueError(f"OHLC 열이 없습니다: {missing}")
    out = out[OHLC_COLS].astype(float)
    out.index = pd.DatetimeIndex(pd.to_datetime(out.index)).tz_localize(None).normalize()
    out.index.name = "date"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.dropna()
    out = out[(out > 0).all(axis=1)]
    out["high"] = out[["open", "high", "close"]].max(axis=1)
    out["low"] = out[["open", "low", "close"]].min(axis=1)
    return out


def log_returns(ohlc: pd.DataFrame) -> pd.Series:
    """종가 기준 일간 로그수익률. 첫 행은 버린다."""
    return np.log(ohlc["close"]).diff().dropna().rename("ret")


# --------------------------------------------------------------------------
# 합성 데이터
# --------------------------------------------------------------------------
def _ticker_seed(ticker: str) -> int:
    return zlib.crc32(ticker.encode("utf-8"))


def synthetic_params(ticker: str, asset_class: str = "equity") -> dict:
    """티커 이름에서 결정적으로 뽑은 GJR-GARCH 모수 (같은 티커는 항상 같은 값)."""
    rng = np.random.default_rng(_ticker_seed(ticker))
    if asset_class == "bond":
        ann_vol = rng.uniform(0.04, 0.12)
        alpha, gamma = rng.uniform(0.03, 0.06), 0.0
        mu = rng.uniform(0.01, 0.04)
    else:
        ann_vol = rng.uniform(0.22, 0.45)
        alpha, gamma = rng.uniform(0.02, 0.05), rng.uniform(0.05, 0.10)
        mu = rng.uniform(0.03, 0.10)
    persistence = rng.uniform(0.97, 0.99)
    beta = persistence - alpha - gamma / 2.0
    uncond = ann_vol**2 / TRADING_DAYS
    return {
        "omega": uncond * (1.0 - persistence),
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "mu": mu / TRADING_DAYS,
        "ann_vol": ann_vol,
    }


def simulate_garch(
    n: int,
    omega: float,
    alpha: float,
    beta: float,
    gamma: float = 0.0,
    seed: int = 0,
    burn: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """GJR-GARCH(1,1) 수익률과 조건부 분산을 모의생성한다 (gamma=0이면 GARCH(1,1)).

    sigma2_t = omega + (alpha + gamma * 1[e_{t-1} < 0]) e_{t-1}^2 + beta sigma2_{t-1}
    Glosten, Jagannathan, Runkle (1993), J. Finance 48(5).
    """
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n + burn)
    pers = alpha + beta + gamma / 2.0
    if pers >= 1:
        raise ValueError("비정상 모수: alpha + beta + gamma/2 < 1 이어야 합니다")
    s2 = np.empty(n + burn)
    e = np.empty(n + burn)
    s2[0] = omega / (1.0 - pers)
    e[0] = np.sqrt(s2[0]) * z[0]
    for t in range(1, n + burn):
        s2[t] = omega + (alpha + gamma * (e[t - 1] < 0)) * e[t - 1] ** 2 + beta * s2[t - 1]
        e[t] = np.sqrt(s2[t]) * z[t]
    return e[burn:], s2[burn:]


def synthetic_ohlc(
    ticker: str,
    n: int = 2500,
    seed: int = 7,
    asset_class: str = "equity",
    end: str = SYNTHETIC_END,
    steps: int = 390,
    overnight_frac: float = 0.15,
    start_price: float = 100.0,
) -> pd.DataFrame:
    """변동성 군집이 있는 합성 OHLC.

    하루를 `steps`개 구간의 브라운 운동으로 쪼갠다. 그 합이 일간 표준화 충격 z_t가 되고,
    z_t는 GJR-GARCH 분산 재귀에 다시 들어간다. 따라서 고가·저가 범위와 종가 수익률이
    같은 조건부 분산 sigma2_t에서 나온다. 앞쪽 `overnight_frac` 비율은 장 마감 후 구간으로
    보고 시가 갭만 만들며 고가·저가에는 넣지 않는다.

    자산 간 상관은 공통 요인으로 만든다: 주식은 시장 요인, 채권은 채권 요인(시장 요인과 약한 음의 관계).
    한 티커의 경로는 (seed, ticker, asset_class, n, end)에만 의존한다.
    """
    p = synthetic_params(ticker, asset_class)
    m_on = int(round(overnight_frac * steps))
    shape = (n, steps)
    sd = 1.0 / np.sqrt(steps)
    f_mkt = np.random.default_rng([seed, 1]).standard_normal(shape) * sd
    f_bond = np.random.default_rng([seed, 2]).standard_normal(shape) * sd
    idio = np.random.default_rng([seed, 3, _ticker_seed(ticker)]).standard_normal(shape) * sd
    if asset_class == "bond":
        b_mkt, b_bond = -0.15, 0.80
    else:
        b_mkt, b_bond = 0.70, 0.0
    inc = b_mkt * f_mkt + b_bond * f_bond + np.sqrt(1.0 - b_mkt**2 - b_bond**2) * idio
    path = np.cumsum(inc, axis=1)  # 표준화된 일중 경로, 마지막 값이 z_t
    z = path[:, -1]
    drift = p["mu"] * np.arange(1, steps + 1) / steps

    pers = p["alpha"] + p["beta"] + p["gamma"] / 2.0
    s2 = p["omega"] / (1.0 - pers)
    e_prev = 0.0
    prev_close = np.log(start_price)
    rows = np.empty((n, 4))
    for t in range(n):
        if t > 0:
            s2 = p["omega"] + (p["alpha"] + p["gamma"] * (e_prev < 0)) * e_prev**2 + p["beta"] * s2
        sig = np.sqrt(s2)
        lp = prev_close + sig * path[t] + drift
        o = lp[m_on - 1] if m_on > 0 else prev_close
        intraday = lp[m_on:]
        c = lp[-1]
        rows[t] = (o, max(o, intraday.max()), min(o, intraday.min()), c)
        e_prev = sig * z[t]
        prev_close = c
    idx = pd.bdate_range(end=end, periods=n, name="date")
    return pd.DataFrame(np.exp(rows), index=idx, columns=OHLC_COLS)


# --------------------------------------------------------------------------
# 실제 데이터 로더
# --------------------------------------------------------------------------
def _cache_path(cache_dir: str | Path, source: str, ticker: str) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in ticker)
    return Path(cache_dir) / f"{source}_{safe}.csv"


def _read_cache(path: Path, max_age_hours: float) -> pd.DataFrame | None:
    if not path.exists() or (time.time() - path.stat().st_mtime) > max_age_hours * 3600:
        return None
    return clean_ohlc(pd.read_csv(path, index_col=0, parse_dates=True))


def load_yahoo(ticker: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Yahoo Finance 수정주가 OHLC (yfinance). 배당·분할 조정된 값을 쓴다."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - 설치 환경에 따라 다름
        raise ImportError("yfinance가 필요합니다: pip install 'vol-target[data]'") from exc
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df is None or len(df) == 0:
        raise ValueError(f"Yahoo에서 {ticker} 데이터를 받지 못했습니다")
    return clean_ohlc(df)


def load_fdr(ticker: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """FinanceDataReader OHLC (한국 종목코드 6자리 등). 수정주가 여부는 데이터 원천에 따른다."""
    try:
        import FinanceDataReader as fdr
    except ImportError as exc:  # pragma: no cover
        raise ImportError("FinanceDataReader가 필요합니다: pip install 'vol-target[data]'") from exc
    df = fdr.DataReader(ticker, start, end)
    if df is None or len(df) == 0:
        raise ValueError(f"FinanceDataReader에서 {ticker} 데이터를 받지 못했습니다")
    return clean_ohlc(df)


def load_csv(ticker: str, csv_dir: str | Path) -> pd.DataFrame:
    """`<csv_dir>/<ticker>.csv` 를 읽는다. 첫 열이 날짜, open/high/low/close 열이 있어야 한다."""
    path = Path(csv_dir) / f"{ticker}.csv"
    if not path.exists():
        raise FileNotFoundError(f"CSV가 없습니다: {path}")
    return clean_ohlc(pd.read_csv(path, index_col=0, parse_dates=True))


def load_ohlc(
    ticker: str,
    source: str = "yahoo",
    start: str | None = None,
    end: str | None = None,
    *,
    csv_dir: str | Path = "data",
    cache_dir: str | Path | None = "data",
    cache_hours: float = 12.0,
    asset_class: str = "equity",
    seed: int = 7,
    n: int = 2500,
) -> pd.DataFrame:
    """한 종목의 OHLC를 읽는다."""
    if source == "synthetic":
        df = synthetic_ohlc(ticker, n=n, seed=seed, asset_class=asset_class, end=end or SYNTHETIC_END)
    elif source == "csv":
        df = load_csv(ticker, csv_dir)
    elif source in ("yahoo", "fdr"):
        cached = _read_cache(_cache_path(cache_dir, source, ticker), cache_hours) if cache_dir else None
        if cached is not None:
            df = cached
        else:
            df = load_yahoo(ticker) if source == "yahoo" else load_fdr(ticker)
            if cache_dir:
                path = _cache_path(cache_dir, source, ticker)
                path.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(path)
    else:
        raise ValueError(f"알 수 없는 source: {source!r} (yahoo | fdr | csv | synthetic)")
    if source != "synthetic":
        if start:
            df = df[df.index >= pd.Timestamp(start)]
        if end:
            df = df[df.index <= pd.Timestamp(end)]
    return df


def load_many(
    tickers: Iterable[str],
    source: str = "yahoo",
    asset_classes: Mapping[str, str] | None = None,
    **kwargs,
) -> dict[str, pd.DataFrame]:
    """여러 종목을 읽어 {티커: OHLC} 로 돌려준다."""
    asset_classes = asset_classes or {}
    return {
        t: load_ohlc(t, source=source, asset_class=asset_classes.get(t, "equity"), **kwargs)
        for t in tickers
    }
