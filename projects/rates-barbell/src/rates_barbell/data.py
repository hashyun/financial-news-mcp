"""데이터 로더: 금리(ECOS, FRED), 가격(Yahoo, CSV), 합성 데이터.

금리는 소수 단위(0.035 = 3.5%) DataFrame 으로 돌려준다. 열은 만기(년, float), 행은 날짜.
가격은 날짜 x 티커 DataFrame (수정종가).

외부 라이브러리(yfinance, pandas_datareader)는 함수 안에서 import 한다.
API 키는 환경변수 ECOS_API_KEY, FRED_API_KEY 에서 읽는다.

주의: ECOS / FRED / Yahoo 로더는 개발 환경에서 네트워크가 막혀 있어 실제 호출로 검증하지 못했다.
"""
from __future__ import annotations

import functools
import json
import os
import zlib
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from .curve import ns_loadings

CACHE_DIR = Path("data")

# 한국은행 ECOS: 통계표 817Y002 (시장금리, 일별) 의 국고채 항목 코드.
# !! 미확인 — 직접 확인 필요. 아래 코드는 기억에 의존해 적었고 실제 호출로 검증하지 못했다. !!
# 확인 방법: `python -m rates_barbell check-ecos` (ECOS_API_KEY 필요) 가 통계표의 항목 목록을 받아
# 이름에 '국고채' 가 든 항목과 아래 코드를 나란히 보여 준다. 다르면 설정의 `ecos.items` 로 덮어쓴다.
ECOS_CODES_VERIFIED = False
ECOS_STAT_CODE = "817Y002"
ECOS_KTB_ITEMS: dict[float, str] = {
    1.0: "010190000",
    2.0: "010195000",
    3.0: "010200000",
    5.0: "010200001",
    10.0: "010210000",
    20.0: "010220000",
    30.0: "010230000",
}

# FRED: 미국 국채 고정만기(CMT) 금리.
FRED_SERIES: dict[float, str] = {
    0.25: "DGS3MO",
    1.0: "DGS1",
    2.0: "DGS2",
    5.0: "DGS5",
    10.0: "DGS10",
    30.0: "DGS30",
}

SYN_TENORS = {"KR": [1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0], "US": [0.25, 1.0, 2.0, 5.0, 10.0, 30.0]}
SYN_END = "2025-12-31"
SYN_DAYS = 1260
SYN_LAMBDA = 1.8


# ---------------------------------------------------------------- 공통 도구
def yield_at(yields: pd.DataFrame, tenor: float) -> pd.Series:
    """관측 만기 사이를 선형보간해 특정 만기의 금리 시계열을 만든다 (바깥은 끝값)."""
    cols = np.array([float(c) for c in yields.columns])
    order = np.argsort(cols)
    vals = yields.to_numpy(dtype=float)[:, order]
    out = np.array([np.interp(tenor, cols[order], row) for row in vals])
    return pd.Series(out, index=yields.index, name=f"{tenor:g}Y")


def _cache_path(name: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{name}.csv"


def _read_cache(name: str, max_age_days: float) -> pd.DataFrame | None:
    p = CACHE_DIR / f"{name}.csv"
    if not p.exists():
        return None
    age = (pd.Timestamp.now() - pd.Timestamp(p.stat().st_mtime, unit="s")).total_seconds() / 86400
    if age > max_age_days:
        return None
    return pd.read_csv(p, index_col=0, parse_dates=True)


def _parse_tenor(col: object) -> float:
    """'3Y', '6M', '10', 10.0 같은 열 이름을 연 단위 만기로 바꾼다."""
    s = str(col).strip().upper()
    if s.endswith("M"):
        return float(s[:-1]) / 12.0
    if s.endswith("Y"):
        return float(s[:-1])
    return float(s)


def read_yields_csv(path: str | Path) -> pd.DataFrame:
    """금리 CSV: 첫 열 날짜, 나머지 열 이름은 만기('3Y', '10Y' ...), 값은 퍼센트."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.columns = [_parse_tenor(c) for c in df.columns]
    return (df.sort_index() / 100.0).dropna(how="all")


def read_prices_csv(path: str | Path) -> pd.DataFrame:
    """가격 CSV: 첫 열 날짜, 나머지 열은 티커별 수정종가."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.columns = [str(c) for c in df.columns]
    return df.sort_index()


# ---------------------------------------------------------------- 합성 데이터
@functools.lru_cache(maxsize=4)
def _synthetic_core(seed: int, n_days: int, end: str) -> dict[str, pd.DataFrame | pd.Series]:
    """합성 시장의 공통 뼈대: 한국·미국 Nelson-Siegel 요인 경로와 주식 시장 요인.

    - 수준(b0), 기울기(b1), 곡률(b2) 모두 평균으로 천천히 돌아가는 AR(1).
    - 주식 시장 수익률과 금리 수준 변화의 상관은 앞 70% 구간에서 +0.30
      (주식-채권 수익률 상관이 음수: 채권이 헤지 역할), 뒤 30% 구간에서 -0.35
      (주식-채권 수익률 상관이 양수: 2022년형) 로 바꿔 국면 전환을 넣었다.
    """
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=end, periods=n_days)
    z = rng.standard_normal((n_days, 7))
    # 한국·미국 수준 충격 상관 0.6
    lvl_us = z[:, 0]
    lvl_kr = 0.6 * z[:, 0] + 0.8 * z[:, 1]
    rho = np.where(np.arange(n_days) < int(0.7 * n_days), 0.30, -0.35)
    eq = 0.012 * (rho * (lvl_us + lvl_kr) / np.sqrt(3.2) + np.sqrt(1 - rho**2) * z[:, 6]) + 0.0003
    out: dict[str, pd.DataFrame | pd.Series] = {"equity_factor": pd.Series(eq, index=idx)}
    spec = {
        # 시작값(b0, b1, b2), 평균, 일 변동성(수준, 기울기, 곡률)
        "KR": dict(start=(0.034, -0.006, -0.004), mean=(0.033, -0.006, -0.003), vol=(4.0e-4, 2.5e-4, 3.5e-4),
                   lvl=lvl_kr, zs=z[:, 2], zc=z[:, 3]),
        "US": dict(start=(0.045, -0.004, -0.006), mean=(0.043, -0.006, -0.004), vol=(5.5e-4, 3.5e-4, 4.5e-4),
                   lvl=lvl_us, zs=z[:, 4], zc=z[:, 5]),
    }
    for mkt, s in spec.items():
        shocks = np.column_stack([s["lvl"], s["zs"], s["zc"]]) * np.array(s["vol"])
        phi = np.array([0.997, 0.995, 0.99])
        mean = np.array(s["mean"])
        f = np.empty((n_days, 3))
        f[0] = s["start"]
        for t in range(1, n_days):
            f[t] = mean + phi * (f[t - 1] - mean) + shocks[t]
        tenors = SYN_TENORS[mkt]
        y = f @ ns_loadings(np.array(tenors), SYN_LAMBDA).T
        out[f"yields_{mkt}"] = pd.DataFrame(np.maximum(y, 0.001), index=idx, columns=tenors)
    return out


def synthetic_yields(market: str, seed: int = 7, n_days: int = SYN_DAYS, end: str = SYN_END) -> pd.DataFrame:
    """시드 고정 합성 금리 곡선 (Nelson-Siegel 요인 모형에서 생성)."""
    return _synthetic_core(seed, n_days, end)[f"yields_{market.upper()}"].copy()


def synthetic_fx(seed: int = 7, n_days: int = SYN_DAYS, end: str = SYN_END, vol: float = 0.005,
                 rho_equity: float = -0.4) -> pd.Series:
    """합성 원/달러 환율(USDKRW). 일 변동성 vol, 주식 시장 요인과의 상관 rho_equity.

    상관을 음수로 둔 것은 주식이 빠질 때 원화가 약해지는(환율이 오르는) 경우를 흉내 낸 가정이다.
    """
    core = _synthetic_core(seed, n_days, end)
    eq = core["equity_factor"]
    z_eq = ((eq - eq.mean()) / eq.std()).to_numpy()
    z = np.random.default_rng([seed, 4242]).standard_normal(n_days)
    r = vol * (rho_equity * z_eq + np.sqrt(1.0 - rho_equity**2) * z)
    r[0] = 0.0
    return pd.Series(1300.0 * np.cumprod(1.0 + r), index=eq.index, name="USDKRW")


def synthetic_prices(
    tickers: Iterable[str],
    etf_meta: Mapping[str, Mapping] | None = None,
    seed: int = 7,
    n_days: int = SYN_DAYS,
    end: str = SYN_END,
) -> pd.DataFrame:
    """합성 가격. etf_meta 에 있는 티커는 채권 ETF, 나머지는 주식으로 만든다.

    채권 ETF 는 사다리(만기 m_i, 비중 w_i)로 만든다:
        일수익률 = (y - 보수)/252 - sum w_i D_i dy_i + 0.5 sum w_i C_i dy_i^2 + 추적오차(2bp)
    y_i, dy_i 는 같은 시드의 합성 곡선에서 만기 m_i 로 보간한 금리와 그 변화라서 금리 시계열과
    ETF 가격이 서로 맞는다. 메타데이터에 duration 이 있으면 sum w_i D_i 를 그 값에 맞추고,
    없으면 평균 금리 수준에서 계산한 액면가 채권의 값을 쓴다.
    환헤지 ETF 는 한미 1년 금리차만큼 매일 헤지 비용을 빼고, 원화로 거래되는 환노출 ETF 는 합성 환율을 곱한다.
    주식 일수익률 = 베타 x 시장요인 + 고유요인.
    """
    from .bondmath import ladder_rungs

    core = _synthetic_core(seed, n_days, end)
    etf_meta = etf_meta or {}
    idx = core["equity_factor"].index
    cols: dict[str, np.ndarray] = {}
    for tk in tickers:
        tk = str(tk)
        rng = np.random.default_rng([seed, zlib.crc32(tk.encode())])
        if tk in etf_meta:
            m = etf_meta[tk]
            mkt = str(m["market"]).upper()
            yld = core[f"yields_{mkt}"]
            lad = m.get("ladder") or {"maturities": [float(m["tenor"])], "weights": [1.0]}
            tau = np.array([float(c) for c in yld.columns])
            ybar = yld.mean().to_numpy()
            mats, w, D, C = ladder_rungs(lad["maturities"], lad["weights"], lambda t: float(np.interp(t, tau, ybar)),
                                         duration=m.get("duration"), convex=m.get("convexity"))
            Y = np.column_stack([yield_at(yld, float(t)).to_numpy() for t in mats])
            dY = np.diff(Y, axis=0, prepend=Y[:1])
            y = Y @ w
            y_prev = np.concatenate([[y[0]], y[:-1]])
            r = (y_prev - float(m.get("expense") or 0.0)) / 252 - dY @ (w * D) + 0.5 * (dY**2) @ (w * C)
            r = r + 2e-4 * rng.standard_normal(n_days)
            cur = str(m.get("currency") or ("KRW" if mkt == "KR" else "USD")).upper()
            if cur != "KRW" and m.get("hedged"):
                gap = yield_at(core["yields_US"], 1.0).to_numpy() - yield_at(core["yields_KR"], 1.0).to_numpy()
                r = r - np.concatenate([[gap[0]], gap[:-1]]) / 252
            elif cur != "KRW" and str(m.get("price_currency") or cur).upper() == "KRW":
                fx = synthetic_fx(seed, n_days, end).pct_change().fillna(0.0).to_numpy()
                r = (1.0 + r) * (1.0 + fx) - 1.0
        else:
            beta = 0.8 + 0.5 * rng.random()
            r = beta * core["equity_factor"].to_numpy() + 0.015 * rng.standard_normal(n_days)
        r[0] = 0.0
        cols[tk] = 100.0 * np.cumprod(1.0 + r)
    return pd.DataFrame(cols, index=idx)


# ---------------------------------------------------------------- 실제 금리
def _http_json(url: str, timeout: float = 30.0) -> dict:
    import urllib.request

    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def fetch_ecos_yields(
    start: str, end: str | None = None, api_key: str | None = None,
    items: Mapping[float, str] | None = None, stat_code: str | None = None,
) -> pd.DataFrame:
    """한국은행 ECOS OpenAPI 에서 국고채 금리(일별)를 받는다. 키: 환경변수 ECOS_API_KEY.

    요청 형식: /api/StatisticSearch/{key}/json/kr/{시작행}/{끝행}/{통계표}/D/{시작일}/{종료일}/{항목}
    items: {만기(년): 항목 코드}. 없으면 ECOS_KTB_ITEMS (미확인 값).
    자료가 안 온 만기는 건너뛰되 결과의 attrs['missing_tenors'] 에 적는다 (코드가 틀렸을 때 알아채도록).
    """
    key = api_key or os.environ.get("ECOS_API_KEY")
    if not key:
        raise RuntimeError("ECOS_API_KEY 환경변수가 없다. https://ecos.bok.or.kr/api/ 에서 발급받아 설정할 것.")
    s = pd.Timestamp(start).strftime("%Y%m%d")
    e = (pd.Timestamp(end) if end else pd.Timestamp.today()).strftime("%Y%m%d")
    code = stat_code or ECOS_STAT_CODE
    out: dict[float, pd.Series] = {}
    missing: list[float] = []
    for tenor, item in (items or ECOS_KTB_ITEMS).items():
        url = f"https://ecos.bok.or.kr/api/StatisticSearch/{key}/json/kr/1/100000/{code}/D/{s}/{e}/{item}"
        body = _http_json(url)
        rows = body.get("StatisticSearch", {}).get("row", [])
        if not rows:
            missing.append(float(tenor))  # 해당 만기 자료 없음 (RESULT 에 사유가 온다)
            continue
        ser = pd.Series(
            {pd.Timestamp(r["TIME"]): float(r["DATA_VALUE"]) for r in rows if r.get("DATA_VALUE") not in (None, "")}
        )
        out[float(tenor)] = ser / 100.0
    if not out:
        raise RuntimeError("ECOS 에서 받은 자료가 없다. 키, 통계표·항목 코드를 확인할 것 (python -m rates_barbell check-ecos).")
    df = pd.DataFrame(out).sort_index()
    df.attrs["missing_tenors"] = missing
    return df


def fetch_ecos_item_list(stat_code: str | None = None, api_key: str | None = None) -> pd.DataFrame:
    """ECOS 통계표의 항목 목록 (항목 코드, 이름, 주기). 항목 코드 확인용.

    요청 형식: /api/StatisticItemList/{key}/json/kr/1/1000/{통계표}
    이 요청 형식과 응답 필드명(ITEM_CODE, ITEM_NAME, CYCLE)도 실제 호출로 확인하지 못했다.
    """
    key = api_key or os.environ.get("ECOS_API_KEY")
    if not key:
        raise RuntimeError("ECOS_API_KEY 환경변수가 없다.")
    body = _http_json(f"https://ecos.bok.or.kr/api/StatisticItemList/{key}/json/kr/1/1000/{stat_code or ECOS_STAT_CODE}")
    rows = body.get("StatisticItemList", {}).get("row", [])
    if not rows:
        raise RuntimeError(f"ECOS 항목 목록이 비어 있다. 응답: {str(body)[:200]}")
    return pd.DataFrame([{"code": str(r.get("ITEM_CODE")), "name": str(r.get("ITEM_NAME")), "cycle": str(r.get("CYCLE"))}
                         for r in rows])


def compare_ecos_items(item_list: pd.DataFrame, items: Mapping[float, str] | None = None) -> pd.DataFrame:
    """설정된 국고채 항목 코드가 목록에 있는지, 이름이 무엇인지 나란히 보여 준다."""
    names = dict(zip(item_list["code"], item_list["name"]))
    rows = [{"tenor": float(t), "code": str(c), "found": str(c) in names, "name": names.get(str(c), "")}
            for t, c in (items or ECOS_KTB_ITEMS).items()]
    return pd.DataFrame(rows)


def fetch_fred_yields(start: str, end: str | None = None, api_key: str | None = None) -> pd.DataFrame:
    """FRED 에서 미국 국채 CMT 금리를 받는다.

    FRED_API_KEY 가 있으면 공식 API, 없으면 pandas_datareader 를 쓴다.
    """
    key = api_key or os.environ.get("FRED_API_KEY")
    out: dict[float, pd.Series] = {}
    if key:
        for tenor, sid in FRED_SERIES.items():
            url = (
                "https://api.stlouisfed.org/fred/series/observations"
                f"?series_id={sid}&api_key={key}&file_type=json&observation_start={pd.Timestamp(start):%Y-%m-%d}"
            )
            if end:
                url += f"&observation_end={pd.Timestamp(end):%Y-%m-%d}"
            obs = _http_json(url).get("observations", [])
            ser = pd.Series({pd.Timestamp(o["date"]): o["value"] for o in obs})
            out[tenor] = pd.to_numeric(ser, errors="coerce") / 100.0  # 휴일은 "." 로 온다
        df = pd.DataFrame(out)
    else:
        from pandas_datareader import data as pdr  # lazy import

        raw = pdr.DataReader(list(FRED_SERIES.values()), "fred", start, end)
        df = raw.rename(columns={v: k for k, v in FRED_SERIES.items()}) / 100.0
    return df.sort_index().dropna(how="all")


def load_yields(
    market: str,
    source: str = "synthetic",
    start: str = "2019-01-01",
    end: str | None = None,
    csv_path: str | Path | None = None,
    seed: int = 7,
    use_cache: bool = True,
    ecos_items: Mapping[float, str] | None = None,
    ecos_stat_code: str | None = None,
) -> pd.DataFrame:
    """금리 곡선 시계열. market: 'KR' | 'US'. source: 'ecos' | 'fred' | 'csv' | 'synthetic'."""
    market = market.upper()
    if source == "synthetic":
        return synthetic_yields(market, seed=seed)
    if source == "csv":
        if csv_path is None:
            raise ValueError("source='csv' 에는 csv_path 가 필요하다")
        return read_yields_csv(csv_path)
    if (source, market) not in {("ecos", "KR"), ("fred", "US")}:
        raise ValueError(f"지원하지 않는 조합: market={market}, source={source}")
    name = f"yields_{market}_{source}"
    if use_cache:
        cached = _read_cache(name, max_age_days=1.0)
        if cached is not None:
            cached.columns = [float(c) for c in cached.columns]
            return cached
    df = fetch_ecos_yields(start, end, items=ecos_items, stat_code=ecos_stat_code) if source == "ecos" \
        else fetch_fred_yields(start, end)
    missing = df.attrs.get("missing_tenors", [])
    df = df.ffill(limit=3).dropna(how="all")
    df.to_csv(_cache_path(name))
    df.attrs["missing_tenors"] = missing
    return df


# ---------------------------------------------------------------- 가격
def load_prices(
    tickers: Iterable[str],
    source: str = "synthetic",
    start: str = "2019-01-01",
    end: str | None = None,
    csv_path: str | Path | None = None,
    etf_meta: Mapping[str, Mapping] | None = None,
    seed: int = 7,
    use_cache: bool = True,
) -> pd.DataFrame:
    """수정종가. source: 'yahoo' | 'csv' | 'synthetic'.

    yahoo 일 때 etf_meta 에 'yahoo' 항목이 있으면 그 티커로 조회하고 열 이름은 원래 티커로 돌려놓는다.
    """
    tickers = [str(t) for t in tickers]
    if source == "synthetic":
        return synthetic_prices(tickers, etf_meta, seed=seed)
    if source == "csv":
        if csv_path is None:
            raise ValueError("source='csv' 에는 csv_path 가 필요하다")
        df = read_prices_csv(csv_path)
        missing = [t for t in tickers if t not in df.columns]
        if missing:
            raise KeyError(f"CSV 에 없는 티커: {missing}")
        return df[tickers]
    if source != "yahoo":
        raise ValueError(f"unknown source: {source}")
    name = "prices_yahoo_" + format(zlib.crc32(",".join(sorted(tickers)).encode()), "08x")
    if use_cache:
        cached = _read_cache(name, max_age_days=1.0)
        if cached is not None:
            cached.columns = [str(c) for c in cached.columns]
            return cached[tickers]
    import yfinance as yf  # lazy import

    ymap = {t: str((etf_meta or {}).get(t, {}).get("yahoo", t)) for t in tickers}
    raw = yf.download(list(ymap.values()), start=start, end=end, auto_adjust=True, progress=False)
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].set_axis(list(ymap.values()), axis=1)
    df = close.rename(columns={v: k for k, v in ymap.items()})[tickers].dropna(how="all")
    df.to_csv(_cache_path(name))
    return df


# ---------------------------------------------------------------- 환율
FX_YAHOO_TICKER = "KRW=X"  # Yahoo 의 원/달러. 미확인 — 직접 확인 필요 (설정 fx.ticker 로 바꿀 수 있다)


def load_fx(
    source: str = "synthetic",
    start: str = "2019-01-01",
    end: str | None = None,
    csv_path: str | Path | None = None,
    ticker: str = FX_YAHOO_TICKER,
    seed: int = 7,
    use_cache: bool = True,
) -> pd.Series:
    """원/달러 환율(1달러당 원) 시계열. source: 'yahoo' | 'csv' | 'synthetic'.

    csv 는 첫 열 날짜, 값은 'USDKRW' 열(없으면 첫 번째 열).
    """
    if source == "synthetic":
        return synthetic_fx(seed=seed)
    if source == "csv":
        if csv_path is None:
            raise ValueError("source='csv' 에는 csv_path 가 필요하다")
        df = pd.read_csv(csv_path, index_col=0, parse_dates=True).sort_index()
        col = "USDKRW" if "USDKRW" in df.columns else df.columns[0]
        return df[col].astype(float).dropna().rename("USDKRW")
    if source != "yahoo":
        raise ValueError(f"unknown fx source: {source}")
    name = "fx_yahoo_" + format(zlib.crc32(ticker.encode()), "08x")
    if use_cache:
        cached = _read_cache(name, max_age_days=1.0)
        if cached is not None:
            return cached.iloc[:, 0].rename("USDKRW")
    import yfinance as yf  # lazy import

    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    close = raw["Close"]
    ser = (close.iloc[:, 0] if isinstance(close, pd.DataFrame) else close).dropna().rename("USDKRW")
    ser.to_frame().to_csv(_cache_path(name))
    return ser
