"""데이터 -> 국면 -> 비중 -> 헤지 신호를 잇는 파이프라인.

신호는 전체 기간에 대해 한 번에 계산하지만, 쓰는 연산이 모두 뒤로만 보는 연산(이동창,
지연 이동, 앞에서 뒤로 도는 반복문)이라 t행의 값은 t까지의 정보에만 의존한다.
:func:`signals_as_of` 는 같은 계산을 "그 날짜에 알 수 있었던 데이터"만으로 다시 돌린다.
테스트에서 두 결과가 같은지 비교해 미래 참조가 없음을 확인한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .config import Config
from .data.macro import knowable_at, load_macro
from .data.prices import DataError, last_complete_month_end, load_prices, to_base_currency, to_month_end
from .data.synthetic import simulate_world
from .hedge import hedge_signal
from .regime import RegimeResult, classify, region_growth_probability
from .taa import HoldingResult, TargetResult, apply_turnover_band, target_weights


@dataclass(frozen=True)
class MarketData:
    """신호 계산에 쓰는 월말 기준 데이터."""

    prices_local: pd.DataFrame  # 현지통화 월말 가격 (유니버스, 카나리아, 벤치마크, 환율)
    prices_base: pd.DataFrame  # 기준통화 월말 가격 (유니버스)
    macro: pd.DataFrame  # 기준월 색인의 지표 수준
    as_of: pd.Timestamp
    last_price_date: pd.Timestamp
    warnings: tuple[str, ...] = ()
    true_regime: pd.Series | None = None  # 합성 데이터일 때만


@dataclass(frozen=True)
class Signals:
    """월별 신호 전체."""

    regime: RegimeResult
    target: TargetResult
    holding: HoldingResult
    hedge: pd.DataFrame
    returns_base: pd.DataFrame  # 유니버스의 월간 수익률 (기준통화), t행 = t-1 -> t
    start: pd.Timestamp | None  # 모든 신호가 계산되는 첫 달
    meta: dict = field(default_factory=dict)


def assemble(
    daily: pd.DataFrame,
    macro: pd.DataFrame,
    cfg: Config,
    cutoff: str | pd.Timestamp,
    true_regime: pd.Series | None = None,
) -> MarketData:
    """일간 가격과 지표 원자료를 월말 기준 :class:`MarketData` 로 묶는다. ``cutoff`` 뒤의 달은 버린다."""
    cutoff = pd.Timestamp(cutoff)
    daily = daily.loc[:cutoff]
    monthly = to_month_end(daily, cutoff)
    if monthly.empty:
        raise DataError("기준일 이전 가격이 없습니다")
    as_of = monthly.index[-1]
    last_date = daily.dropna(how="all").index[-1]
    warnings: list[str] = []
    if (as_of - last_date).days > 7:
        warnings.append(
            f"마지막 가격 날짜가 {last_date:%Y-%m-%d} 입니다. {as_of:%Y-%m} 월말 값이 아니라 그 날짜의 값으로 계산했습니다."
        )
    need = cfg.all_tickers()
    stale = [t for t in need if t not in monthly.columns or pd.isna(monthly[t].iloc[-1])]
    if stale:
        raise DataError(f"기준월({as_of:%Y-%m})에 가격이 없는 티커: {stale}")

    currencies = {a.ticker: a.currency for a in cfg.assets}
    fx = monthly[cfg.data.fx_ticker] if cfg.needs_fx else None
    prices_base = to_base_currency(monthly[cfg.tickers], currencies, fx, cfg.data.base_currency)
    macro = macro.loc[:as_of]
    for spec in cfg.indicators:
        last = macro[spec.id].last_valid_index()
        months_old = None if last is None else (as_of.to_period("M") - last.to_period("M")).n
        if last is None or months_old > spec.lag_months + cfg.regime.max_stale_months:
            when = "없음" if last is None else f"{last:%Y-%m}"
            warnings.append(f"{spec.name}: 마지막 기준월 {when}. 너무 오래돼 이번 달 국면 계산에서 빠집니다.")
    return MarketData(monthly, prices_base, macro, as_of, last_date, tuple(warnings), true_regime)


def load_market_data(cfg: Config, today: str | pd.Timestamp | None = None) -> MarketData:
    """설정에 따라 데이터를 읽고 기준일을 정한다.

    기준일은 ``cfg.as_of`` (없으면 실행일) 시점에 이미 끝난 마지막 달의 말일이다.
    합성 데이터는 ``data.synthetic_end`` 를 실행일로 본다.
    """
    d = cfg.data
    synthetic = d.price_source == "synthetic" or d.macro_source == "synthetic"
    if cfg.as_of is not None:
        anchor = pd.Timestamp(cfg.as_of)
    elif synthetic:
        anchor = pd.Timestamp(d.synthetic_end)
    else:
        anchor = pd.Timestamp(today) if today is not None else pd.Timestamp.today()
    cutoff = last_complete_month_end(anchor)
    end = max(pd.Timestamp(d.synthetic_end), cutoff).strftime("%Y-%m-%d") if synthetic else None

    classes = {a.ticker: a.asset_class for a in cfg.assets}
    daily = load_prices(
        cfg.all_tickers(), d.start, end, d.price_source,
        csv_dir=d.csv_dir, cache_dir=d.cache_dir, use_cache=d.use_cache,
        seed=d.synthetic_seed, asset_classes=classes,
    )
    macro = load_macro(
        cfg.indicators, d.macro_start, end, d.macro_source,
        csv_dir=d.csv_dir, cache_dir=d.cache_dir, use_cache=d.use_cache, seed=d.synthetic_seed,
    )
    truth = simulate_world(end, d.synthetic_seed).labels() if synthetic and end is not None else None
    return assemble(daily, macro, cfg, cutoff, truth)


def build_signals(data: MarketData, cfg: Config) -> Signals:
    """국면, 목표 비중, 보유 비중 경로, 헤지 신호를 한 번에 계산한다."""
    index = data.prices_local.index
    regime = classify(data.macro, cfg.indicators, cfg.regime, index)
    target = target_weights(data.prices_local, regime.probs, cfg)
    returns_base = data.prices_base[cfg.tickers].pct_change()
    lo, hi = cfg.bounds()
    holding = apply_turnover_band(target.target, returns_base, cfg.taa.turnover_band, lo, hi)
    p_growth = region_growth_probability(regime, cfg.indicators, cfg.regime, cfg.hedge.growth_region)
    hedge = hedge_signal(data.prices_local[cfg.benchmark.ticker], p_growth, cfg.hedge)
    valid = target.valid
    start = valid.index[valid.to_numpy().argmax()] if valid.any() else None
    return Signals(regime, target, holding, hedge, returns_base, start)


def signals_as_of(daily: pd.DataFrame, macro: pd.DataFrame, cfg: Config, date: str | pd.Timestamp) -> Signals:
    """``date`` (월말)에 알 수 있었던 데이터만으로 신호를 다시 계산한다.

    가격은 ``date`` 까지, 지표는 기준월 + 발표 시차 <= ``date`` 인 값까지만 쓴다.
    """
    date = pd.Timestamp(date)
    lags = {s.id: s.lag_months for s in cfg.indicators}
    data = assemble(daily.loc[:date], knowable_at(macro, lags, date), cfg, date)
    return build_signals(data, cfg)
