"""채권 ETF 메타데이터와 실증 듀레이션."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd
import yaml

from .bondmath import convexity, convexity_from_duration, modified_duration
from .data import yield_at

DEFAULT_META_PATH = Path(__file__).with_name("etf_meta.yaml")


@dataclass(frozen=True)
class Instrument:
    """시나리오 계산에 필요한 최소 정보. 채권 ETF 든 개별 채권이든 같은 꼴로 다룬다."""

    ticker: str
    name: str
    market: str
    tenor: float  # 대표 만기(년)
    duration: float  # 수정듀레이션
    convexity: float
    ytm: float  # 소수
    expense: float = 0.0
    note: str = ""

    @property
    def net_yield(self) -> float:
        return self.ytm - self.expense


def load_etf_meta(path: str | Path | None = None) -> dict[str, dict]:
    """ETF 메타데이터 YAML 을 {티커: 항목} 으로 읽는다."""
    with open(path or DEFAULT_META_PATH, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return {str(k): dict(v) for k, v in raw["etfs"].items()}


def instrument_from_meta(
    ticker: str,
    meta: Mapping[str, Mapping],
    curve: Callable[[float], float] | None = None,
    ytm_source: str = "curve",
) -> Instrument:
    """메타데이터에서 Instrument 를 만든다.

    ytm_source='curve' 면 현재 곡선의 대표 만기 금리 + spread 를, 'stated' 면 공시 ytm 을 쓴다.
    공시 ytm 은 금방 낡으므로 기본은 'curve'.
    """
    m = meta[ticker]
    if ytm_source == "curve":
        if curve is None:
            raise ValueError("ytm_source='curve' 에는 곡선이 필요하다")
        ytm = float(curve(float(m["tenor"]))) + float(m.get("spread") or 0.0)
    elif ytm_source == "stated":
        ytm = float(m["ytm"])
    else:
        raise ValueError("ytm_source must be 'curve' or 'stated'")
    D = float(m["duration"])
    C = m.get("convexity")
    C = float(C) if C is not None else convexity_from_duration(D, ytm)
    return Instrument(
        ticker=str(ticker), name=str(m.get("name", ticker)), market=str(m["market"]).upper(), tenor=float(m["tenor"]),
        duration=D, convexity=C, ytm=ytm, expense=float(m.get("expense") or 0.0), note=str(m.get("note", "")),
    )


def par_bond_instrument(maturity: float, curve: Callable[[float], float], market: str = "KR", freq: int = 2) -> Instrument:
    """곡선 위의 액면가 채권(쿠폰 = 해당 만기 금리)을 Instrument 로 만든다."""
    y = float(curve(maturity))
    return Instrument(
        ticker=f"PAR{maturity:g}Y", name=f"액면가 {maturity:g}년 채권", market=market, tenor=maturity,
        duration=modified_duration(y, maturity, y, freq), convexity=convexity(y, maturity, y, freq), ytm=y,
    )


def with_duration(inst: Instrument, duration: float) -> Instrument:
    """듀레이션만 바꾼 사본 (컨벡시티는 새 듀레이션에 맞춰 다시 추정)."""
    return replace(inst, duration=duration, convexity=convexity_from_duration(duration, inst.ytm))


def empirical_duration(
    prices: pd.Series,
    yields: pd.DataFrame,
    tenor: float,
    freq: str | None = "W-FRI",
    lookback: int | None = 156,
    with_convexity: bool = False,
) -> dict[str, float]:
    """ETF 수익률을 금리 변화에 회귀해 듀레이션을 추정한다.

    r_t = a + b dy_t (+ c dy_t^2) + e_t,  실증 듀레이션 = -b,  실증 컨벡시티 = 2c.
    dy 는 곡선에서 ETF 대표 만기로 보간한 금리의 변화. 표준오차는 Newey-West(HAC).
    기본은 주간 자료: 한국 상장 해외채권 ETF 는 거래 시간대가 달라 일간 자료로는
    기울기가 작게 나온다 (비동시 거래 편의).

    freq: pandas resample 규칙. None 이면 원래 주기 그대로.
    lookback: 최근 몇 개 관측만 쓸지. None 이면 전부.
    """
    import statsmodels.api as sm  # 무거워서 늦게 import

    y = yield_at(yields, tenor)
    df = pd.concat([prices.rename("p"), y.rename("y")], axis=1, sort=True).ffill().dropna()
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
