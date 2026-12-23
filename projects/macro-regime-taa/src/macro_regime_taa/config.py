"""설정 로딩과 검증.

기본값은 패키지 안의 ``default_config.yaml`` 한 곳에만 있다. 사용자 YAML은 그 위에
덮어쓴다(딕셔너리는 병합, 리스트는 교체). 오타를 조용히 넘기지 않도록 모르는 키는 오류로 처리한다.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Mapping

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).with_name("default_config.yaml")

#: 성장 x 물가 사분면. 순서는 리포트 표기 순서로도 쓴다.
QUADRANTS: tuple[str, ...] = ("goldilocks", "reflation", "stagflation", "deflation")
DIMENSIONS: tuple[str, ...] = ("growth", "inflation")
ROLES: tuple[str, ...] = ("risky", "defensive", "cash")
TRANSFORMS: tuple[str, ...] = ("yoy", "diff12", "level")
PROVIDERS: tuple[str, ...] = ("fred", "ecos")
PRICE_SOURCES: tuple[str, ...] = ("yahoo", "fdr", "csv", "synthetic")
MACRO_SOURCES: tuple[str, ...] = ("api", "csv", "synthetic")


class ConfigError(ValueError):
    """설정 파일이 잘못됐을 때."""


@dataclass(frozen=True)
class AssetSpec:
    ticker: str
    name: str
    asset_class: str
    role: str
    strategic_weight: float
    currency: str = "USD"
    min_weight: float | None = None
    max_weight: float | None = None


@dataclass(frozen=True)
class IndicatorSpec:
    id: str
    name: str
    provider: str
    series: str
    region: str
    dimension: str
    transform: str
    sign: int = 1
    lag_months: int = 1
    weight: float = 1.0
    items: tuple[str, ...] = ()


@dataclass(frozen=True)
class DataParams:
    price_source: str
    macro_source: str
    start: str
    macro_start: str
    cache_dir: str
    csv_dir: str
    use_cache: bool
    base_currency: str
    fx_ticker: str
    synthetic_seed: int
    synthetic_end: str


@dataclass(frozen=True)
class BenchmarkSpec:
    ticker: str
    name: str


@dataclass(frozen=True)
class RegimeParams:
    momentum_short: int
    momentum_long: int
    z_window: int
    z_min_periods: int
    z_clip: float
    smooth_halflife: float
    prob_scale: float
    label_switch_margin: float
    max_stale_months: int


@dataclass(frozen=True)
class TrendParams:
    momentum_lookback: int
    momentum_skip: int
    sma_months: int


@dataclass(frozen=True)
class TAAParams:
    tilt_strength: float
    tilts: Mapping[str, Mapping[str, float]]
    trend: TrendParams
    canary_strength: float
    min_weight: float
    max_weight: float
    turnover_band: float
    cost_bps: float


@dataclass(frozen=True)
class HedgeParams:
    sma_months: int
    sma_exit_buffer: float
    drawdown_window: int
    drawdown_on: float
    drawdown_off: float
    growth_prob_on: float
    growth_prob_off: float
    growth_region: str
    on_votes: int
    off_votes: int
    min_on_months: int
    ratio_min: float
    ratio_max: float


@dataclass(frozen=True)
class Config:
    as_of: str | None
    data: DataParams
    benchmark: BenchmarkSpec
    assets: tuple[AssetSpec, ...]
    cash: str
    canary: tuple[str, ...]
    indicators: tuple[IndicatorSpec, ...]
    regime: RegimeParams
    taa: TAAParams
    hedge: HedgeParams
    current_weights: Mapping[str, float] | None = None

    @property
    def tickers(self) -> list[str]:
        """유니버스 티커 (설정 순서)."""
        return [a.ticker for a in self.assets]

    def asset(self, ticker: str) -> AssetSpec:
        for a in self.assets:
            if a.ticker == ticker:
                return a
        raise KeyError(ticker)

    def all_tickers(self) -> list[str]:
        """내려받아야 하는 전체 티커: 유니버스, 카나리아, 벤치마크, (필요하면) 환율."""
        out = list(self.tickers)
        for t in (*self.canary, self.benchmark.ticker):
            if t not in out:
                out.append(t)
        if self.needs_fx and self.data.fx_ticker not in out:
            out.append(self.data.fx_ticker)
        return out

    @property
    def needs_fx(self) -> bool:
        return self.data.base_currency == "KRW" and any(a.currency == "USD" for a in self.assets)

    def bounds(self) -> tuple[list[float], list[float]]:
        """자산별 (하한, 상한). 현금 자산의 상한은 항상 1."""
        lo, hi = [], []
        for a in self.assets:
            lo.append(self.taa.min_weight if a.min_weight is None else a.min_weight)
            if a.ticker == self.cash:
                hi.append(1.0)
            else:
                hi.append(self.taa.max_weight if a.max_weight is None else a.max_weight)
        return lo, hi


# --------------------------------------------------------------------------- helpers


def _build(cls: type, raw: Any, ctx: str, **extra: Any) -> Any:
    """딕셔너리를 dataclass로. 모르는 키와 빠진 키를 잡는다."""
    if not isinstance(raw, Mapping):
        raise ConfigError(f"[{ctx}] 딕셔너리가 와야 하는데 {type(raw).__name__} 입니다")
    data = {**raw, **extra}
    names = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise ConfigError(f"[{ctx}] 알 수 없는 키: {unknown}")
    try:
        return cls(**data)
    except TypeError as exc:
        raise ConfigError(f"[{ctx}] {exc}") from exc


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """딕셔너리는 재귀 병합, 그 밖의 값(리스트 포함)은 교체."""
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def _one_of(value: str, allowed: tuple[str, ...], ctx: str) -> None:
    _require(value in allowed, f"[{ctx}] '{value}' 는 {list(allowed)} 중 하나여야 합니다")


def config_from_dict(raw: Mapping[str, Any]) -> Config:
    """병합이 끝난 딕셔너리를 검증해서 :class:`Config` 로 만든다."""
    top = {"as_of", "data", "benchmark", "universe", "macro", "regime", "taa", "hedge", "portfolio"}
    unknown = sorted(set(raw) - top)
    _require(not unknown, f"[최상위] 알 수 없는 키: {unknown}")
    missing = sorted(top - {"as_of", "portfolio"} - set(raw))
    _require(not missing, f"[최상위] 빠진 키: {missing}")

    data = _build(DataParams, raw["data"], "data")
    _one_of(data.price_source, PRICE_SOURCES, "data.price_source")
    _one_of(data.macro_source, MACRO_SOURCES, "data.macro_source")
    _one_of(data.base_currency, ("KRW", "local"), "data.base_currency")

    benchmark = _build(BenchmarkSpec, raw["benchmark"], "benchmark")

    uni = raw["universe"]
    _require(isinstance(uni, Mapping), "[universe] 딕셔너리가 와야 합니다")
    unknown = sorted(set(uni) - {"cash", "canary", "assets"})
    _require(not unknown, f"[universe] 알 수 없는 키: {unknown}")
    assets = tuple(
        _build(AssetSpec, a, f"universe.assets[{i}]") for i, a in enumerate(uni.get("assets") or [])
    )
    _require(len(assets) >= 2, "[universe.assets] 자산이 2개 이상 필요합니다")
    tickers = [a.ticker for a in assets]
    _require(len(set(tickers)) == len(tickers), "[universe.assets] 티커가 중복됩니다")
    for a in assets:
        _one_of(a.role, ROLES, f"universe.assets.{a.ticker}.role")
        _one_of(a.currency, ("USD", "KRW"), f"universe.assets.{a.ticker}.currency")
        _require(a.strategic_weight >= 0, f"[{a.ticker}] strategic_weight 는 0 이상이어야 합니다")
    total = sum(a.strategic_weight for a in assets)
    _require(abs(total - 1.0) < 1e-6, f"[universe.assets] strategic_weight 합이 1이 아닙니다: {total:.6f}")
    cash = str(uni.get("cash"))
    cash_assets = [a.ticker for a in assets if a.role == "cash"]
    _require(cash_assets == [cash], f"[universe] role=cash 자산은 universe.cash({cash}) 하나여야 합니다: {cash_assets}")
    canary = tuple(str(t) for t in (uni.get("canary") or []))

    macro = raw["macro"]
    _require(isinstance(macro, Mapping) and set(macro) == {"indicators"}, "[macro] indicators 키만 허용됩니다")
    indicators = []
    for i, spec in enumerate(macro["indicators"] or []):
        spec = dict(spec)
        spec["items"] = tuple(str(x) for x in spec.get("items", ()))
        spec["series"] = str(spec.get("series", ""))
        ind = _build(IndicatorSpec, spec, f"macro.indicators[{i}]")
        _one_of(ind.provider, PROVIDERS, f"macro.{ind.id}.provider")
        _one_of(ind.dimension, DIMENSIONS, f"macro.{ind.id}.dimension")
        _one_of(ind.transform, TRANSFORMS, f"macro.{ind.id}.transform")
        _require(ind.sign in (1, -1), f"[macro.{ind.id}] sign 은 1 또는 -1")
        _require(isinstance(ind.lag_months, int) and ind.lag_months >= 0, f"[macro.{ind.id}] lag_months 는 0 이상의 정수")
        _require(ind.weight > 0, f"[macro.{ind.id}] weight 는 양수")
        indicators.append(ind)
    ids = [s.id for s in indicators]
    _require(len(set(ids)) == len(ids), "[macro.indicators] id가 중복됩니다")
    for dim in DIMENSIONS:
        _require(any(s.dimension == dim for s in indicators), f"[macro.indicators] {dim} 지표가 하나도 없습니다")

    regime = _build(RegimeParams, raw["regime"], "regime")
    _require(0 < regime.momentum_short < regime.momentum_long, "[regime] momentum_short < momentum_long 이어야 합니다")
    _require(2 <= regime.z_min_periods <= regime.z_window, "[regime] 2 <= z_min_periods <= z_window")
    _require(regime.prob_scale > 0 and regime.smooth_halflife > 0, "[regime] prob_scale, smooth_halflife 는 양수")

    taa_raw = dict(raw["taa"])
    trend = _build(TrendParams, taa_raw.pop("trend", None), "taa.trend")
    _require(0 <= trend.momentum_skip < trend.momentum_lookback, "[taa.trend] 0 <= momentum_skip < momentum_lookback")
    taa = _build(TAAParams, taa_raw, "taa", trend=trend)
    unknown = sorted(set(taa.tilts) - set(QUADRANTS))
    _require(not unknown, f"[taa.tilts] 알 수 없는 국면: {unknown}")
    for quad, row in taa.tilts.items():
        _require(all(v >= 0 for v in row.values()), f"[taa.tilts.{quad}] 배수는 0 이상")
    _require(0 <= taa.canary_strength <= 1, "[taa] canary_strength 는 0~1")
    _require(0 <= taa.turnover_band < 1, "[taa] turnover_band 는 0~1")
    _require(0 <= taa.min_weight <= taa.max_weight <= 1, "[taa] 0 <= min_weight <= max_weight <= 1")

    hedge = _build(HedgeParams, raw["hedge"], "hedge")
    _require(0 <= hedge.off_votes < hedge.on_votes <= 3, "[hedge] 0 <= off_votes < on_votes <= 3")
    _require(0 <= hedge.drawdown_off < hedge.drawdown_on < 1, "[hedge] 0 <= drawdown_off < drawdown_on < 1")
    _require(0 < hedge.growth_prob_on <= hedge.growth_prob_off < 1, "[hedge] growth_prob_on <= growth_prob_off")
    _require(0 <= hedge.ratio_min <= hedge.ratio_max <= 1, "[hedge] 0 <= ratio_min <= ratio_max <= 1")
    _require(hedge.sma_exit_buffer >= 0 and hedge.min_on_months >= 0, "[hedge] 음수 값이 있습니다")
    regions = {"all"} | {s.region for s in indicators if s.dimension == "growth"}
    _require(hedge.growth_region in regions, f"[hedge.growth_region] {sorted(regions)} 중 하나여야 합니다")

    portfolio = raw.get("portfolio") or {}
    unknown = sorted(set(portfolio) - {"current_weights"})
    _require(not unknown, f"[portfolio] 알 수 없는 키: {unknown}")
    current = portfolio.get("current_weights")
    if current is not None:
        current = {str(k): float(v) for k, v in current.items()}
        unknown = sorted(set(current) - set(tickers))
        _require(not unknown, f"[portfolio.current_weights] 유니버스에 없는 티커: {unknown}")
        _require(abs(sum(current.values()) - 1.0) < 1e-4, "[portfolio.current_weights] 합이 1이 아닙니다")
        _require(all(v >= 0 for v in current.values()), "[portfolio.current_weights] 음수 비중")

    cfg = Config(
        as_of=None if raw.get("as_of") is None else str(raw["as_of"]),
        data=data,
        benchmark=benchmark,
        assets=assets,
        cash=cash,
        canary=canary,
        indicators=tuple(indicators),
        regime=regime,
        taa=taa,
        hedge=hedge,
        current_weights=current,
    )
    lo, hi = cfg.bounds()
    _require(all(0 <= l <= h <= 1 for l, h in zip(lo, hi)), "[universe.assets] 0 <= min_weight <= max_weight <= 1")
    _require(sum(lo) <= 1.0 + 1e-9, "[universe.assets] 하한의 합이 1을 넘습니다")
    return cfg


def load_raw(path: str | Path | None = None, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """기본값 <- 사용자 파일 <- overrides 순서로 병합한 딕셔너리."""
    with open(DEFAULT_CONFIG_PATH, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if path is not None:
        with open(path, encoding="utf-8") as fh:
            user = yaml.safe_load(fh) or {}
        if not isinstance(user, Mapping):
            raise ConfigError(f"{path}: 최상위가 딕셔너리가 아닙니다")
        raw = deep_merge(raw, user)
    if overrides:
        raw = deep_merge(raw, overrides)
    return raw


def load_config(path: str | Path | None = None, overrides: Mapping[str, Any] | None = None) -> Config:
    """설정을 읽어 검증된 :class:`Config` 를 돌려준다."""
    return config_from_dict(load_raw(path, overrides))


#: ``--demo`` 가 적용하는 덮어쓰기. 네트워크 없이 합성 데이터만 쓴다.
DEMO_OVERRIDES: dict[str, Any] = {
    "as_of": None,
    "data": {"price_source": "synthetic", "macro_source": "synthetic", "use_cache": False},
}
