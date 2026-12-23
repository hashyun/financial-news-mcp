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


WORLDS = ("gjr", "sv", "ms")


def resolve_world(ticker: str, world: str = "gjr") -> str:
    """world="mixed" 이면 티커 이름에서 결정적으로 세 세계 중 하나를 고른다."""
    if world == "mixed":
        return WORLDS[_ticker_seed(ticker) % len(WORLDS)]
    if world not in WORLDS:
        raise ValueError(f"알 수 없는 합성 세계: {world!r} (gjr | sv | ms | mixed)")
    return world


def synthetic_params(ticker: str, asset_class: str = "equity") -> dict:
    """티커 이름에서 결정적으로 뽑은 모수 (같은 티커는 항상 같은 값).

    GJR-GARCH 세계의 모수(omega, alpha, beta, gamma)와, 다른 두 세계가 같이 쓰는 수준(ann_vol, mu)과
    비대칭 정도(leverage)를 담는다.
    """
    rng = np.random.default_rng(_ticker_seed(ticker))
    if asset_class == "bond":
        ann_vol = rng.uniform(0.04, 0.12)
        alpha, gamma = rng.uniform(0.03, 0.06), 0.0
        mu = rng.uniform(0.01, 0.04)
        leverage = 0.0
    elif asset_class == "fx":
        ann_vol = rng.uniform(0.07, 0.11)
        alpha, gamma = rng.uniform(0.03, 0.06), 0.0
        mu = 0.0
        leverage = 0.0
    else:
        ann_vol = rng.uniform(0.22, 0.45)
        alpha, gamma = rng.uniform(0.02, 0.05), rng.uniform(0.05, 0.10)
        mu = rng.uniform(0.03, 0.10)
        leverage = -0.5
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
        "leverage": leverage,
        # 확률변동성 세계: 로그분산 AR(1) + 점프 (Taylor 1986; 점프는 Bates 1996 식의 단순화)
        "sv_phi": 0.98,
        "sv_eta": 0.18,
        "jump_prob": 0.01,
        "jump_share": 0.15,      # 전체 분산 중 점프가 차지하는 몫
        "jump_vol_kick": 0.5,    # 점프가 난 날 로그분산이 뛰는 크기
        # 국면전환 세계: 2상태 마르코프 (Hamilton 1989), 변동성 비 2.5배
        "ms_p00": 0.992,
        "ms_p11": 0.975,
        "ms_ratio": 2.5,
    }


def simulate_garch(
    n: int,
    omega: float,
    alpha: float,
    beta: float,
    gamma: float = 0.0,
    seed: int = 0,
    burn: int = 500,
    nu: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """GJR-GARCH(1,1) 수익률과 조건부 분산을 모의생성한다 (gamma=0이면 GARCH(1,1)).

    sigma2_t = omega + (alpha + gamma * 1[e_{t-1} < 0]) e_{t-1}^2 + beta sigma2_{t-1}
    Glosten, Jagannathan, Runkle (1993), J. Finance 48(5).
    nu 를 주면 충격이 분산 1 로 맞춘 Student-t(nu) 다 (Bollerslev 1987).
    """
    rng = np.random.default_rng(seed)
    if nu is None:
        z = rng.standard_normal(n + burn)
    else:
        if nu <= 2:
            raise ValueError("nu는 2보다 커야 합니다")
        z = rng.standard_t(nu, n + burn) * np.sqrt((nu - 2.0) / nu)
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


def synthetic_world(
    ticker: str,
    n: int = 2500,
    seed: int = 7,
    asset_class: str = "equity",
    end: str = SYNTHETIC_END,
    steps: int = 390,
    overnight_frac: float = 0.15,
    start_price: float = 100.0,
    world: str = "gjr",
) -> tuple[pd.DataFrame, pd.Series]:
    """변동성 군집이 있는 합성 OHLC 와, 그것을 만든 일간 분산(잠재값) 시계열.

    하루를 `steps`개 구간의 브라운 운동으로 쪼갠다. 그 합이 일간 표준화 충격 z_t 이고 일간 수익률은
    sigma_t z_t (+ 점프) 다. 고가·저가 범위와 종가 수익률이 같은 sigma_t 에서 나온다.
    앞쪽 `overnight_frac` 비율은 장 마감 후 구간으로 보고 시가 갭만 만들며 고가·저가에는 넣지 않는다.

    sigma2_t 를 만드는 과정(world)은 세 가지다. 한 모형으로만 만든 자료에서 모형을 비교하면 그 모형이
    유리하므로 서로 다른 꼴을 둔다.
      gjr : GJR-GARCH(1,1). sigma2_t 는 전일까지의 수익률로 정해진다 (Glosten-Jagannathan-Runkle 1993).
      sv  : 로그분산 AR(1) 확률변동성 + 레버리지(전일 충격과 음의 상관) + 수익률 점프(야간 갭으로 들어감).
            점프가 난 날은 로그분산도 뛴다. sigma2_t 는 수익률의 함수가 아니다 (Taylor 1986).
      ms  : 2상태 마르코프 국면전환. 변동성이 두 수준 사이를 계단처럼 오간다 (Hamilton 1989).
    돌려주는 분산 시계열은 그날 수익률의 (잠재 상태가 주어졌을 때) 분산이다. sv 는 점프의 기대 분산을 포함한다.

    자산 간 상관은 공통 요인으로 만든다: 주식은 시장 요인, 채권은 채권 요인(시장 요인과 약한 음의 관계),
    환율(asset_class="fx", 외화/원화)은 시장 요인과 음의 관계.
    한 티커의 경로는 (seed, ticker, asset_class, n, end, world)에만 의존한다.
    """
    world = resolve_world(ticker, world)
    p = synthetic_params(ticker, asset_class)
    m_on = int(round(overnight_frac * steps))
    shape = (n, steps)
    sd = 1.0 / np.sqrt(steps)
    f_mkt = np.random.default_rng([seed, 1]).standard_normal(shape) * sd
    f_bond = np.random.default_rng([seed, 2]).standard_normal(shape) * sd
    idio = np.random.default_rng([seed, 3, _ticker_seed(ticker)]).standard_normal(shape) * sd
    if asset_class == "bond":
        b_mkt, b_bond = -0.15, 0.80
    elif asset_class == "fx":
        b_mkt, b_bond = -0.35, 0.0
    else:
        b_mkt, b_bond = 0.70, 0.0
    inc = b_mkt * f_mkt + b_bond * f_bond + np.sqrt(1.0 - b_mkt**2 - b_bond**2) * idio
    path = np.cumsum(inc, axis=1)  # 표준화된 일중 경로, 마지막 값이 z_t
    z = path[:, -1]
    drift = p["mu"] * np.arange(1, steps + 1) / steps

    pers = p["alpha"] + p["beta"] + p["gamma"] / 2.0
    uncond = p["omega"] / (1.0 - pers)
    s2_path = np.empty(n)
    jumps = np.zeros(n)
    if world == "gjr":
        s2 = uncond
        e_prev = 0.0
        for t in range(n):
            if t > 0:
                s2 = p["omega"] + (p["alpha"] + p["gamma"] * (e_prev < 0)) * e_prev**2 + p["beta"] * s2
            s2_path[t] = s2
            e_prev = np.sqrt(s2) * z[t]
        true_s2 = s2_path.copy()
    elif world == "sv":
        rng = np.random.default_rng([seed, 4, _ticker_seed(ticker)])
        u = rng.standard_normal(n)
        is_jump = rng.random(n) < p["jump_prob"]
        jump_var = p["jump_share"] * uncond / p["jump_prob"]  # 점프 한 번의 분산
        jumps = np.where(is_jump, rng.standard_normal(n) * np.sqrt(jump_var), 0.0)
        phi, eta, rho, kick = p["sv_phi"], p["sv_eta"], p["leverage"], p["jump_vol_kick"]
        # 정상분포에서 E[exp(h)] 가 확산 부분의 목표 분산이 되도록 평균을 잡는다 (점프로 인한 수준 이동 포함)
        var_h = eta**2 / (1.0 - phi**2)
        mean_shift = kick * p["jump_prob"] / (1.0 - phi)
        m = np.log(uncond * (1.0 - p["jump_share"])) - 0.5 * var_h - mean_shift
        h = m + mean_shift
        for t in range(n):
            if t > 0:
                shock = rho * z[t - 1] + np.sqrt(1.0 - rho**2) * u[t]
                h = m + phi * (h - m) + eta * shock + kick * is_jump[t - 1]
            s2_path[t] = np.exp(h)
        true_s2 = s2_path + p["jump_share"] * uncond
    else:  # ms
        rng = np.random.default_rng([seed, 5, _ticker_seed(ticker)])
        u = rng.random(n)
        p00, p11, ratio = p["ms_p00"], p["ms_p11"], p["ms_ratio"]
        pi1 = (1.0 - p00) / (2.0 - p00 - p11)
        v0 = uncond / (1.0 - pi1 + pi1 * ratio**2)
        state = int(u[0] < pi1)
        for t in range(n):
            if t > 0:
                stay = p11 if state else p00
                if u[t] > stay:
                    state = 1 - state
            s2_path[t] = v0 * (ratio**2 if state else 1.0)
        true_s2 = s2_path.copy()

    prev_close = np.log(start_price)
    rows = np.empty((n, 4))
    for t in range(n):
        sig = np.sqrt(s2_path[t])
        lp = prev_close + jumps[t] + sig * path[t] + drift
        o = lp[m_on - 1] if m_on > 0 else prev_close + jumps[t]
        intraday = lp[m_on:]
        c = lp[-1]
        rows[t] = (o, max(o, intraday.max()), min(o, intraday.min()), c)
        prev_close = c
    idx = pd.bdate_range(end=end, periods=n, name="date")
    return pd.DataFrame(np.exp(rows), index=idx, columns=OHLC_COLS), pd.Series(true_s2, index=idx, name="sigma2")


def synthetic_ohlc(
    ticker: str,
    n: int = 2500,
    seed: int = 7,
    asset_class: str = "equity",
    end: str = SYNTHETIC_END,
    steps: int = 390,
    overnight_frac: float = 0.15,
    start_price: float = 100.0,
    world: str = "gjr",
) -> pd.DataFrame:
    """합성 OHLC 만 돌려준다. 내용은 `synthetic_world` 참고."""
    return synthetic_world(ticker, n, seed, asset_class, end, steps, overnight_frac, start_price, world)[0]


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
    world: str = "gjr",
) -> pd.DataFrame:
    """한 종목의 OHLC를 읽는다. world 는 synthetic 소스에서만 쓴다 (gjr | sv | ms | mixed)."""
    if source == "synthetic":
        df = synthetic_ohlc(ticker, n=n, seed=seed, asset_class=asset_class, end=end or SYNTHETIC_END, world=world)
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


# --------------------------------------------------------------------------
# 환율
# --------------------------------------------------------------------------
def fx_ticker(currency: str, base: str = "KRW", source: str = "yahoo") -> str:
    """통화쌍(외화 1단위의 기준통화 가격)의 기본 티커.

    yahoo: USD/KRW 는 "KRW=X", 그 외는 "<외화><기준>=X". fdr: "<외화>/<기준>".
    이 표기는 빌드 환경에서 실제로 받아 확인하지 못했다 (미확인). 다르면 settings.fx_tickers 로 지정한다.
    """
    if source == "yahoo":
        return f"{base}=X" if currency == "USD" else f"{currency}{base}=X"
    if source == "fdr":
        return f"{currency}/{base}"
    return f"{currency}{base}"


def load_fx(currency: str, base: str = "KRW", source: str = "yahoo", ticker: str | None = None, **kwargs) -> pd.DataFrame:
    """환율 OHLC (외화 1단위 = 기준통화 얼마). synthetic 이면 시장 요인과 음의 상관을 가진 가짜 환율."""
    name = ticker or fx_ticker(currency, base, source)
    if source == "synthetic":
        kwargs = {k: v for k, v in kwargs.items() if k in ("seed", "n", "end", "world")}
        return synthetic_ohlc(name, asset_class="fx", start_price=1300.0, **{"world": "gjr", **kwargs})
    kwargs.pop("world", None)
    return load_ohlc(name, source=source, **kwargs)


def convert_currency(ohlc: pd.DataFrame, fx: pd.DataFrame, max_gap_days: int = 7) -> pd.DataFrame:
    """현지 통화 OHLC 를 기준통화로 바꾼다: 네 값 모두 그날 환율 종가를 곱한다.

    종가 수익률은 r_기준 = r_현지 + r_환율 로 정확하다. 고가·저가는 그날 환율 하나로 환산하므로
    환율 변동은 전부 야간 갭에 들어간다 (장중 범위에는 안 들어감). 범위 추정량의 수준 차이는 HAR 의 척도 조정이 맡는다.
    환율이 없는 날은 직전 값을 쓰되, 달력 기준 `max_gap_days` 일보다 오래된 값은 쓰지 않고 그 날을 버린다.
    """
    left = pd.DataFrame({"date": ohlc.index})
    right = pd.DataFrame({"date": fx.index, "rate": fx["close"].to_numpy()}).sort_values("date")
    merged = pd.merge_asof(left, right, on="date", direction="backward", tolerance=pd.Timedelta(days=max_gap_days))
    out = ohlc.mul(merged["rate"].to_numpy(), axis=0).dropna()
    if out.empty:
        raise ValueError("환율과 겹치는 날짜가 없습니다")
    return out
