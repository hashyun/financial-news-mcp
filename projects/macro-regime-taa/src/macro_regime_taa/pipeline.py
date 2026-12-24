"""데이터 -> 국면 -> 비중 -> 헤지 신호를 잇는 파이프라인.

신호는 전체 기간에 대해 한 번에 계산하지만, 쓰는 연산이 모두 뒤로만 보는 연산(이동창,
지연 이동, 앞에서 뒤로 도는 반복문)이라 t행의 값은 t까지의 정보에만 의존한다.
:func:`signals_as_of` 는 같은 계산을 "그 날짜에 알 수 있었던 데이터"만으로 다시 돌린다.
테스트에서 두 결과가 같은지 비교해 미래 참조가 없음을 확인한다.
"""

from __future__ import annotations

import warnings as _warnings
from dataclasses import dataclass, field

import pandas as pd

from .config import Config
from .data.macro import knowable_at, load_macro
from .data.prices import DataError, last_complete_month_end, load_prices, to_base_currency, to_month_end
from .data.synthetic import simulate_world
from .hedge import hedge_signal
from .hmm import HMMResult, disagreement, recursive_hmm, tilt_scale
from .portfolio import Portfolio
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
    portfolio: Portfolio | None = None  # 보유 내역 파일을 줬을 때만
    portfolio_prices_base: pd.DataFrame | None = None  # 보유 종목의 기준통화 월말 가격 (받은 것만)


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
    model: HMMResult | None = None  # 교차 확인용 HMM (필터 확률)
    disagreement: pd.DataFrame | None = None  # 규칙 기반과 HMM 의 방향 불일치 (열: growth, inflation, overall)


def assemble(
    daily: pd.DataFrame,
    macro: pd.DataFrame,
    cfg: Config,
    cutoff: str | pd.Timestamp,
    true_regime: pd.Series | None = None,
    portfolio: Portfolio | None = None,
    extra_daily: pd.DataFrame | None = None,
    extra_warnings: tuple[str, ...] = (),
) -> MarketData:
    """일간 가격과 지표 원자료를 월말 기준 :class:`MarketData` 로 묶는다. ``cutoff`` 뒤의 달은 버린다.

    ``extra_daily`` 는 보유 내역 파일에만 있는 종목의 일간 가격 (베타 추정용). 신호에는 쓰지 않는다.
    """
    cutoff = pd.Timestamp(cutoff)
    daily = daily.loc[:cutoff]
    monthly = to_month_end(daily, cutoff)
    if monthly.empty:
        raise DataError("기준일 이전 가격이 없습니다")
    as_of = monthly.index[-1]
    last_date = daily.dropna(how="all").index[-1]
    warnings: list[str] = list(extra_warnings)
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
    if cfg.cash_has_fx_risk:
        warnings.append(
            f"현금 자산 {cfg.cash} 는 달러 자산이라 원화 기준으로는 환율만큼 움직입니다. "
            "원화 현금으로 두려면 universe.cash (또는 --cash) 를 국내 단기채 ETF 로 바꾸세요."
        )

    port_prices = None
    if portfolio is not None:
        frames = [monthly[[t for t in portfolio.tickers() if t in monthly.columns]]]
        if extra_daily is not None and len(extra_daily.columns):
            frames.append(to_month_end(extra_daily.loc[:cutoff], cutoff).reindex(monthly.index))
        local = pd.concat(frames, axis=1)
        local = local.loc[:, ~local.columns.duplicated()]
        if cfg.data.base_currency == "KRW":
            ccy = {h.ticker: h.currency for h in portfolio.holdings}
            usd = [c for c in local.columns if ccy.get(c, "USD") == "USD"]
            if usd and cfg.data.fx_ticker in monthly.columns:
                local[usd] = local[usd].mul(monthly[cfg.data.fx_ticker].ffill(), axis=0)
            elif usd:
                warnings.append(f"환율 계열이 없어 달러 보유 종목 {usd} 의 베타를 달러 수익률로 계산했습니다.")
        port_prices = local
        missing = [t for t in portfolio.tickers() if t not in local.columns or local[t].dropna().empty]
        if missing:
            warnings.append(f"보유 종목 {missing} 의 가격을 받지 못했습니다. 베타는 파일 값 또는 가정값을 씁니다.")
    return MarketData(monthly, prices_base, macro, as_of, last_date, tuple(warnings), true_regime, portfolio, port_prices)


def _load_extra_prices(tickers: list[str], cfg: Config, end: str | None, classes: dict[str, str]):
    """보유 내역에만 있는 종목의 가격. 한 종목이 실패해도 나머지는 받는다."""
    d = cfg.data
    kwargs = dict(csv_dir=d.csv_dir, cache_dir=d.cache_dir, use_cache=d.use_cache, seed=d.synthetic_seed,
                  asset_classes=classes)
    if not tickers:
        return None, []
    try:
        return load_prices(tickers, d.start, end, d.price_source, **kwargs), []
    except (DataError, FileNotFoundError, ImportError, ValueError):
        pass
    got, failed = {}, []
    for t in tickers:
        try:
            got[t] = load_prices([t], d.start, end, d.price_source, **kwargs)[t]
        except Exception:  # 종목 하나의 실패로 리포트 전체를 멈추지 않는다
            failed.append(t)
    return (pd.DataFrame(got) if got else None), failed


def load_market_data(cfg: Config, today: str | pd.Timestamp | None = None,
                     portfolio: Portfolio | None = None) -> MarketData:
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
    need = cfg.all_tickers()
    extra: list[str] = []
    if portfolio is not None:
        classes.update({h.ticker: h.asset_class for h in portfolio.holdings if h.ticker not in classes})
        extra = [t for t in portfolio.tickers() if t not in need]
        if d.base_currency == "KRW" and d.fx_ticker not in need and any(
            h.currency == "USD" and not h.is_cash for h in portfolio.holdings
        ):
            need = [*need, d.fx_ticker]
    daily = load_prices(
        need, d.start, end, d.price_source,
        csv_dir=d.csv_dir, cache_dir=d.cache_dir, use_cache=d.use_cache,
        seed=d.synthetic_seed, asset_classes=classes,
    )
    extra_daily, _ = _load_extra_prices(extra, cfg, end, classes)
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        macro = load_macro(
            cfg.indicators, d.macro_start, end, d.macro_source,
            csv_dir=d.csv_dir, cache_dir=d.cache_dir, use_cache=d.use_cache, seed=d.synthetic_seed,
        )
    notes = tuple(str(w.message) for w in caught)
    truth = simulate_world(end, d.synthetic_seed).labels() if synthetic and end is not None else None
    return assemble(daily, macro, cfg, cutoff, truth, portfolio, extra_daily, notes)


def build_signals(data: MarketData, cfg: Config) -> Signals:
    """국면, 목표 비중, 보유 비중 경로, 헤지 신호를 한 번에 계산한다."""
    index = data.prices_local.index
    regime = classify(data.macro, cfg.indicators, cfg.regime, index)
    model, tv, scale = None, None, None
    if cfg.model is not None and cfg.model.enabled:
        model = recursive_hmm(regime.composite, cfg.model)
        tv = disagreement(regime.probs, model.probs)
        scale = tilt_scale(tv["overall"], cfg.model.disagreement_shrink)
    target = target_weights(data.prices_local, regime.probs, cfg, scale)
    returns_base = data.prices_base[cfg.tickers].pct_change()
    lo, hi = cfg.bounds()
    holding = apply_turnover_band(target.target, returns_base, cfg.taa.turnover_band, lo, hi, cfg.taa.trade_fraction)
    p_growth = region_growth_probability(regime, cfg.indicators, cfg.regime, cfg.hedge.growth_region)
    hedge = hedge_signal(data.prices_local[cfg.benchmark.ticker], p_growth, cfg.hedge)
    valid = target.valid
    start = valid.index[valid.to_numpy().argmax()] if valid.any() else None
    return Signals(regime, target, holding, hedge, returns_base, start, model=model, disagreement=tv)


def signals_as_of(daily: pd.DataFrame, macro: pd.DataFrame, cfg: Config, date: str | pd.Timestamp) -> Signals:
    """``date`` (월말)에 알 수 있었던 데이터만으로 신호를 다시 계산한다.

    가격은 ``date`` 까지, 지표는 기준월 + 발표 시차 <= ``date`` 인 값까지만 쓴다.
    """
    date = pd.Timestamp(date)
    lags = {s.id: s.lag_months for s in cfg.indicators}
    data = assemble(daily.loc[:date], knowable_at(macro, lags, date), cfg, date)
    return build_signals(data, cfg)
