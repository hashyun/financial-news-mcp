"""채권 ETF 메타데이터(출처·기준일 포함), 사다리 표현, 실증 듀레이션.

메타데이터 형식 (schema 2): 숫자 항목마다 {value, source, as_of}.
예전 형식(숫자만 적은 것)도 그대로 읽는다. 그때는 source 가 '출처 미기재', as_of 가 없음으로 잡힌다.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd
import yaml

from .bondmath import convexity, convexity_from_duration, ladder_rungs, modified_duration
from .curve import ladder_key_rate_durations
from .data import yield_at

DEFAULT_META_PATH = Path(__file__).with_name("etf_meta.yaml")
NUMERIC_FIELDS = ("tenor", "duration", "convexity", "ytm", "spread", "expense")
# check-meta 가 값이 꼭 있어야 한다고 보는 항목과, 비어 있을 때 쓰는 대체값 설명
FALLBACK_NOTE = {
    "duration": "실증 듀레이션(회귀), 표본이 부족하면 사다리 계산값",
    "convexity": "사다리(만기별 액면가 채권)의 시가 가중 컨벡시티",
    "ytm": "현재 곡선 금리 + spread",
    "expense": "0 으로 본다 (carry 가 보수만큼 크게 나온다)",
    "tenor": "대체값 없음",
    "spread": "0",
}
LEGACY_SOURCE = "출처 미기재"
UNVERIFIED = "직접 확인 필요"


@dataclass(frozen=True)
class Instrument:
    """시나리오 계산에 필요한 최소 정보. 채권 ETF 든 개별 채권이든 같은 꼴로 다룬다.

    rungs 가 있으면 (만기, 비중, 듀레이션, 컨벡시티) 묶음으로 곡선 위 여러 점에 걸쳐 있다고 보고,
    없으면 대표 만기 한 점으로 본다. duration, convexity 는 항상 전체 합계다.
    """

    ticker: str
    name: str
    market: str
    tenor: float  # 대표 만기(년)
    duration: float  # 수정듀레이션
    convexity: float
    ytm: float  # 소수
    expense: float = 0.0
    note: str = ""
    rungs: tuple[tuple[float, float, float, float], ...] = ()
    currency: str = "KRW"
    hedged: bool = False
    duration_source: str = "입력값"
    convexity_source: str = "입력값"
    ytm_source: str = "입력값"

    @property
    def net_yield(self) -> float:
        return self.ytm - self.expense

    @property
    def fx_exposed(self) -> bool:
        """원화 투자자 기준으로 환율 손익이 붙는지."""
        return self.currency.upper() != "KRW" and not self.hedged

    def rung_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(만기, 비중 x 듀레이션, 비중 x 컨벡시티). rungs 가 없으면 대표 만기 한 점."""
        if not self.rungs:
            return np.array([self.tenor]), np.array([self.duration]), np.array([self.convexity])
        a = np.array(self.rungs, dtype=float)
        return a[:, 0], a[:, 1] * a[:, 2], a[:, 1] * a[:, 3]

    def key_rate_durations(self, keys: list[float]) -> dict[float, float]:
        m, wd, _ = self.rung_arrays()
        return ladder_key_rate_durations(m, np.ones_like(wd), wd, keys)


# ---------------------------------------------------------------- 메타데이터
def _as_date(x: Any) -> dt.date | None:
    if x is None or x == "":
        return None
    if isinstance(x, dt.datetime):
        return x.date()
    if isinstance(x, dt.date):
        return x
    return pd.Timestamp(str(x)).date()


def _field(raw: Any) -> dict[str, Any]:
    """{value, source, as_of} 로 정규화. 숫자만 적힌 예전 형식도 받는다."""
    if isinstance(raw, Mapping):
        v = raw.get("value")
        return {"value": None if v is None else float(v), "source": str(raw.get("source") or LEGACY_SOURCE),
                "as_of": _as_date(raw.get("as_of"))}
    return {"value": None if raw is None else float(raw), "source": LEGACY_SOURCE, "as_of": None}


def load_etf_meta(path: str | Path | None = None) -> dict[str, dict]:
    """ETF 메타데이터 YAML 을 {티커: 항목} 으로 읽는다.

    돌려주는 항목에서 숫자 필드(tenor, duration, ...)는 값만 들어 있고(없으면 None),
    출처와 기준일은 항목의 '_fields'[필드] = {value, source, as_of} 에 있다.
    """
    with open(path or DEFAULT_META_PATH, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    out: dict[str, dict] = {}
    for k, v in raw["etfs"].items():
        e = dict(v)
        fields = {name: _field(e.get(name)) for name in NUMERIC_FIELDS}
        for name, fd in fields.items():
            e[name] = fd["value"]
        if e["tenor"] is None:
            raise ValueError(f"{k}: tenor 는 비워 둘 수 없다")
        e["spread"] = e["spread"] or 0.0
        e["market"] = str(e["market"]).upper()
        e["currency"] = str(e.get("currency") or ("KRW" if e["market"] == "KR" else "USD")).upper()
        e["price_currency"] = str(e.get("price_currency") or e["currency"]).upper()
        e["hedged"] = bool(e.get("hedged", False))
        lad = e.get("ladder")
        if lad:
            m, w = [float(x) for x in lad["maturities"]], [float(x) for x in lad["weights"]]
            if len(m) != len(w) or not m or min(w) < 0 or sum(w) <= 0:
                raise ValueError(f"{k}: ladder 의 maturities 와 weights 가 맞지 않는다")
            e["ladder"] = {"maturities": m, "weights": [x / sum(w) for x in w], "source": str(lad.get("source") or LEGACY_SOURCE)}
        else:
            e["ladder"] = None
        e["_fields"] = fields
        out[str(k)] = e
    return out


def check_meta(
    meta: Mapping[str, Mapping], tickers: list[str] | None = None, today: dt.date | str | None = None,
    max_age_days: int = 45,
) -> pd.DataFrame:
    """메타데이터 점검표. 상태: 없음 / 기준일 없음 / 오래됨 / 가정 / 정상.

    - 없음       : value 가 null. 대체값(fallback 열)으로 계산된다.
    - 기준일 없음 : 값은 있지만 as_of 가 없어 언제 본 값인지 모른다.
    - 오래됨     : as_of 가 max_age_days 보다 오래됐다.
    - 가정       : source 가 '모형 가정' 으로 시작하는 구조 항목 (공시값이 아님).
    """
    today_d = _as_date(today) or dt.date.today()
    rows = []
    for tk in tickers or list(meta):
        fields = meta[tk].get("_fields") or {n: _field(meta[tk].get(n)) for n in NUMERIC_FIELDS}
        for name in NUMERIC_FIELDS:
            fd = fields[name]
            age = (today_d - fd["as_of"]).days if fd["as_of"] else None
            if fd["value"] is None:
                status = "없음"
            elif str(fd["source"]).startswith("모형 가정"):
                status = "가정"
            elif age is None:
                status = "기준일 없음"
            elif age > max_age_days:
                status = "오래됨"
            else:
                status = "정상"
            rows.append({"ticker": tk, "field": name, "status": status, "value": fd["value"], "source": fd["source"],
                         "as_of": fd["as_of"].isoformat() if fd["as_of"] else None, "age_days": age,
                         "fallback": FALLBACK_NOTE[name]})
    return pd.DataFrame(rows, columns=["ticker", "field", "status", "value", "source", "as_of", "age_days", "fallback"])


def ladder_from_meta(m: Mapping[str, Any]) -> tuple[list[float], list[float]]:
    """항목의 사다리(만기, 비중). 없으면 대표 만기 한 점."""
    lad = m.get("ladder")
    if lad:
        return list(lad["maturities"]), list(lad["weights"])
    return [float(m["tenor"])], [1.0]


def instrument_from_meta(
    ticker: str,
    meta: Mapping[str, Mapping],
    curve: Callable[[float], float] | None = None,
    ytm_source: str = "curve",
    empirical: float | None = None,
) -> Instrument:
    """메타데이터에서 Instrument 를 만든다.

    금리: ytm_source='curve' 면 현재 곡선에서 사다리 만기별 금리의 가중평균 + spread,
          'stated' 면 공시 ytm (없으면 곡선 값으로 대신하고 ytm_source 에 적는다).
    듀레이션: 공시값 → 없으면 empirical(실증 회귀값) → 그것도 없으면 사다리 계산값.
    컨벡시티: 공시값 → 없으면 사다리의 시가 가중 컨벡시티 (사다리도 없으면 같은 듀레이션의 액면가 채권).
    어느 것을 썼는지는 Instrument.duration_source / convexity_source / ytm_source 에 남긴다.
    """
    m = meta[ticker]
    if ytm_source not in ("curve", "stated"):
        raise ValueError("ytm_source must be 'curve' or 'stated'")
    mats, ws = ladder_from_meta(m)
    spread = float(m.get("spread") or 0.0)
    stated_ytm = m.get("ytm")
    if ytm_source == "stated" and stated_ytm is not None:
        ytm, ysrc = float(stated_ytm), "공시값"
    else:
        if curve is None:
            raise ValueError("곡선이 필요하다 (ytm_source='curve' 이거나 공시 ytm 이 비어 있다)")
        ytm = float(np.dot(ws, [float(curve(t)) for t in mats])) + spread
        ysrc = "곡선" if ytm_source == "curve" else "곡선 (공시 ytm 없음)"
    yfn = curve if curve is not None else (lambda t: ytm)

    stated_d, stated_c = m.get("duration"), m.get("convexity")
    has_ladder = bool(m.get("ladder"))
    if stated_d is not None:
        D_target, dsrc = float(stated_d), "공시값"
    elif empirical is not None and np.isfinite(empirical) and empirical > 0:
        D_target, dsrc = float(empirical), "실증 추정 (공시값 없음)"
    elif has_ladder:
        D_target, dsrc = None, "사다리 계산값 (공시값·실증값 없음)"
    else:
        raise ValueError(f"{ticker}: duration 이 비어 있고 실증값도 사다리도 없다")
    if has_ladder:
        rm, rw, rD, rC = ladder_rungs(mats, ws, yfn, duration=D_target, convex=None if stated_c is None else float(stated_c))
        rungs = tuple((float(a), float(b), float(c), float(d)) for a, b, c, d in zip(rm, rw, rD, rC))
        D, C = float(rw @ rD), float(rw @ rC)
        csrc = "공시값" if stated_c is not None else "사다리 계산값"
    else:
        D = float(D_target)  # type: ignore[arg-type]
        C = float(stated_c) if stated_c is not None else convexity_from_duration(D, ytm)
        csrc = "공시값" if stated_c is not None else "같은 듀레이션의 액면가 채권"
        rungs = ()
    exp = m.get("expense")
    return Instrument(
        ticker=str(ticker), name=str(m.get("name", ticker)), market=str(m["market"]).upper(), tenor=float(m["tenor"]),
        duration=D, convexity=C, ytm=ytm, expense=float(exp or 0.0), note=str(m.get("note", "")), rungs=rungs,
        currency=str(m.get("currency") or ("KRW" if str(m["market"]).upper() == "KR" else "USD")).upper(),
        hedged=bool(m.get("hedged", False)), duration_source=dsrc, convexity_source=csrc, ytm_source=ysrc,
    )


def par_bond_instrument(maturity: float, curve: Callable[[float], float], market: str = "KR", freq: int = 2) -> Instrument:
    """곡선 위의 액면가 채권(쿠폰 = 해당 만기 금리)을 Instrument 로 만든다."""
    y = float(curve(maturity))
    return Instrument(
        ticker=f"PAR{maturity:g}Y", name=f"액면가 {maturity:g}년 채권", market=market, tenor=maturity,
        duration=modified_duration(y, maturity, y, freq), convexity=convexity(y, maturity, y, freq), ytm=y,
    )


def with_duration(inst: Instrument, duration: float) -> Instrument:
    """듀레이션만 바꾼 사본 (컨벡시티는 새 듀레이션에 맞춰 다시 추정, 사다리는 버린다)."""
    return replace(inst, duration=duration, convexity=convexity_from_duration(duration, inst.ytm), rungs=())


# ---------------------------------------------------------------- 실증 듀레이션
def effective_yield(yields: pd.DataFrame, maturities, dweights) -> pd.Series:
    """사다리의 금리 민감도 가중(w_i D_i) 평균 금리. 이 값의 변화에 회귀하면 기울기가 전체 듀레이션이다."""
    w = np.asarray(dweights, dtype=float)
    w = w / w.sum()
    out = sum(wi * yield_at(yields, float(mi)) for mi, wi in zip(maturities, w))
    return out.rename("y_eff")  # type: ignore[union-attr]


def empirical_duration(
    prices: pd.Series,
    yields: pd.DataFrame,
    tenor: float,
    freq: str | None = "W-FRI",
    lookback: int | None = 156,
    with_convexity: bool = False,
    maturities=None,
    dweights=None,
    fx: pd.Series | None = None,
) -> dict[str, float]:
    """ETF 수익률을 금리 변화에 회귀해 듀레이션을 추정한다.

    r_t = a + b dy_t (+ c dy_t^2) + e_t,  실증 듀레이션 = -b,  실증 컨벡시티 = 2c.
    dy 는 곡선에서 ETF 대표 만기로 보간한 금리의 변화. maturities, dweights 를 주면
    사다리 만기별 금리를 민감도(w_i D_i)로 가중평균한 금리의 변화를 쓴다.
    fx (원/달러 환율) 를 주면 가격을 환율로 나눠 현지통화 수익률로 바꾼 뒤 회귀한다
    (환노출 상태로 한국에 상장된 해외채권 ETF 용).
    표준오차는 Newey-West(HAC). 기본은 주간 자료: 한국 상장 해외채권 ETF 는 거래 시간대가 달라
    일간 자료로는 기울기가 작게 나온다 (비동시 거래 편의).

    freq: pandas resample 규칙. None 이면 원래 주기 그대로.
    lookback: 최근 몇 개 관측만 쓸지. None 이면 전부.
    """
    import statsmodels.api as sm  # 무거워서 늦게 import

    y = effective_yield(yields, maturities, dweights) if maturities is not None else yield_at(yields, tenor)
    p = prices
    if fx is not None:
        p = (prices / fx.reindex(prices.index).ffill()).dropna()
    df = pd.concat([p.rename("p"), y.rename("y")], axis=1, sort=True).ffill().dropna()
    if freq:
        df = df.resample(freq).last().dropna()
    d = pd.DataFrame({"r": df["p"].pct_change(), "dy": df["y"].diff()}).dropna()
    if lookback:
        d = d.iloc[-lookback:]
    if len(d) < 20:
        return {"duration": np.nan, "se": np.nan, "r2": np.nan, "n": float(len(d)), "convexity": np.nan}
    X = d[["dy"]].copy()
    if with_convexity:
        X["dy2"] = d["dy"] ** 2
    res = sm.OLS(d["r"], sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    return {
        "duration": float(-res.params["dy"]),
        "se": float(res.bse["dy"]),
        "r2": float(res.rsquared),
        "n": float(len(d)),
        "convexity": float(2.0 * res.params["dy2"]) if with_convexity else np.nan,
    }
