"""Portfolio YAML -> validated config objects.

Real holdings live only in ``portfolio.local.yaml`` (gitignored). The repo
ships ``examples/portfolio.example.yaml`` with made-up holdings.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import re

import pandas as pd
import yaml

CASH = "CASH"
DEFAULT_BENCHMARK = "^KS11"  # KOSPI price index on Yahoo. A KOSPI200 ETF (069500.KS) also works.
# Default FX tickers (price of 1 unit of foreign currency in KRW) per data source.
# Written from memory and never downloaded in the build environment: 미확인 — 직접 확인 필요.
DEFAULT_FX_TICKERS = {"yahoo": {"USD": "KRW=X"}, "fdr": {"USD": "USD/KRW"}}
_KR_SUFFIX = (".KS", ".KQ")
_US_LIKE = re.compile(r"^[A-Z]{1,5}([.-][A-Z])?$")


@dataclass
class Holding:
    ticker: str
    name: str = ""
    weight: float | None = None
    quantity: float | None = None
    sector: str | None = None
    currency: str | None = None    # price currency; None = inferred (see infer_currency) or the base currency


@dataclass
class DataConfig:
    source: str = "yahoo"          # yahoo | fdr | csv | synthetic
    start: str | None = None       # default: end - years
    end: str | None = None         # default: today
    years: float = 6.0
    csv_path: str | None = None
    cache_dir: str = "data"
    seed: int = 7
    # synthetic source only: per-ticker loading overrides, e.g. {"X": {"MKT": 0.1, "idio_vol": 0.04}}
    synthetic_loadings: dict[str, dict[str, float]] = field(default_factory=dict)


@dataclass
class FactorConfig:
    source: str = "proxy"          # proxy | ken_french | csv | synthetic
    proxies: dict[str, dict[str, str]] = field(default_factory=dict)
    orthogonalize: bool = False    # strip the MKT component out of non-market proxy factors
    datasets: list[str] = field(default_factory=lambda: ["F-F_Research_Data_Factors_daily"])
    csv_path: str | None = None


@dataclass
class RiskConfig:
    window: int = 500              # estimation window (trading days) for cov, betas, VaR
    levels: list[float] = field(default_factory=lambda: [0.95, 0.975, 0.99])
    ewma_lambda: float = 0.94      # RiskMetrics (1996) daily decay
    shrinkage_target: str = "constant_correlation"   # or "identity"
    contribution_level: float = 0.975               # ES level used for Euler ES contributions
    horizon_days: int = 20         # extra sqrt-of-time column in the report
    backtest_var_level: float = 0.99
    backtest_es_level: float = 0.975
    backtest_alpha: float = 0.05   # test size
    z2_simulations: int = 2000
    # --- what-if / risk reduction
    trim_step: float = 0.01        # weight moved into cash per holding in the risk-reduction ranking
    contribution_cap: float = 0.25  # cap on each holding's share of portfolio volatility
    # --- dynamic view
    rolling_beta_window: int = 120
    rolling_contribution_window: int = 250
    dynamic_lookbacks: list[int] = field(default_factory=lambda: [63, 126, 252])   # trading days ago
    ewma_corr_lambda: float = 0.97            # slower decay for correlations (DCC-lite)
    model_disagreement_vol: float = 0.25      # relative gap in portfolio vol that triggers a note
    model_disagreement_share: float = 0.10    # gap in a holding's risk share (absolute) that triggers a note
    # --- drawdown
    cdar_level: float = 0.95
    drawdown_horizon_days: int = 252
    drawdown_block: int = 20
    drawdown_simulations: int = 2000


@dataclass
class HedgeConfig:
    instrument: str | None = None  # hedge instrument ticker; None = the benchmark itself as an index proxy
    name: str = ""
    kind: str = "inverse_etf"      # inverse_etf (daily-reset product, bought) | index (index proxy, sold short)
    leverage: float = -1.0         # daily multiple of the underlying index (-1 inverse, -2 double inverse)
    window: int | None = None      # estimation window; default risk.window
    oos_estimation_window: int = 250
    oos_rebalance_days: int = 20
    annual_fee: float = 0.0        # used only in the daily-reset drift simulation
    drift_horizons: list[int] = field(default_factory=lambda: [20, 60, 120, 250])
    drift_simulations: int = 2000
    drift_block: int = 20


@dataclass
class StressConfig:
    windows: list[dict[str, Any]] = field(default_factory=list)
    factor_shocks: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class PortfolioConfig:
    holdings: list[Holding]
    benchmark: str = DEFAULT_BENCHMARK
    benchmark_name: str = ""
    benchmark_sector_weights: dict[str, float] = field(default_factory=dict)
    portfolio_value: float | None = None
    currency: str = "KRW"
    risk_free_annual: float = 0.03
    data: DataConfig = field(default_factory=DataConfig)
    factors: FactorConfig = field(default_factory=FactorConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    stress: StressConfig = field(default_factory=StressConfig)
    hedge: HedgeConfig = field(default_factory=HedgeConfig)
    fx: dict[str, dict[str, str]] = field(default_factory=dict)   # {"USD": {"ticker": "KRW=X", "name": "원/달러"}}
    infer_currency: bool = True    # guess USD for US-looking tickers when data.source is yahoo/fdr

    @property
    def risky(self) -> list[Holding]:
        return [h for h in self.holdings if h.ticker != CASH]

    def currency_of(self, ticker: str, explicit: str | None = None) -> tuple[str, bool]:
        """(price currency of a ticker, whether it was inferred rather than stated)."""
        if explicit is None:
            explicit = next((h.currency for h in self.holdings if h.ticker == ticker), None)
        if explicit:
            return str(explicit).upper(), False
        if self.infer_currency and self.data.source in DEFAULT_FX_TICKERS:
            guess = infer_currency(ticker)
            if guess and guess != self.currency:
                return guess, True
        return self.currency, False

    def fx_ticker(self, currency: str) -> str:
        spec = self.fx.get(currency) or {}
        ticker = spec.get("ticker") or DEFAULT_FX_TICKERS.get(self.data.source, {}).get(currency)
        if not ticker:
            raise ValueError(f"holdings priced in {currency} need an FX series: add fx.{currency}.ticker "
                             f"(price of 1 {currency} in {self.currency})")
        return str(ticker)

    @property
    def tickers(self) -> list[str]:
        return [h.ticker for h in self.risky]

    def proxy_tickers(self) -> list[str]:
        if self.factors.source != "proxy":
            return []
        out: list[str] = []
        for spec in self.factors.proxies.values():
            for side in ("long", "short"):
                if spec.get(side) and spec[side] not in out:
                    out.append(spec[side])
        return out


def default_stress() -> StressConfig:
    """Used when the file has no ``stress`` block at all (e.g. a file written by portfolio-hub)."""
    return StressConfig(
        windows=[{"name": "표본 내 벤치마크 최악 20일", "kind": "worst_benchmark_window", "days": 20}],
        factor_shocks=[{"name": "시장 -10%", "shocks": {"MKT": -0.10}}, {"name": "시장 -20%", "shocks": {"MKT": -0.20}}],
    )


def infer_currency(ticker: str) -> str | None:
    """Guess the price currency from a Yahoo-style ticker: ``.KS``/``.KQ`` -> KRW, a bare
    1-5 letter symbol (AAPL, BRK-B) -> USD, anything else -> None (unknown). A convention, not a lookup."""
    t = ticker.strip().upper()
    if t.endswith(_KR_SUFFIX):
        return "KRW"
    if _US_LIKE.match(t) and t != CASH:
        return "USD"
    return None


def _sub(cls, raw: dict[str, Any] | None, where: str):
    raw = dict(raw or {})
    known = set(cls.__dataclass_fields__)
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown key(s) in '{where}': {sorted(unknown)}")
    return cls(**raw)


def parse_portfolio(raw: dict[str, Any]) -> PortfolioConfig:
    """Validate a raw dict (as read from YAML) and build the config."""
    if not isinstance(raw, dict) or not raw.get("holdings"):
        raise ValueError("portfolio file needs a non-empty 'holdings' list")
    holdings: list[Holding] = []
    for item in raw["holdings"]:
        item = dict(item)
        item["ticker"] = str(item["ticker"]).strip()
        h = _sub(Holding, item, "holdings[]")
        if (h.weight is None) == (h.quantity is None):
            raise ValueError(f"{h.ticker}: give exactly one of 'weight' or 'quantity'")
        value = h.weight if h.weight is not None else h.quantity
        if value < 0:
            raise ValueError(f"{h.ticker}: short positions are not supported")
        holdings.append(h)
    tickers = [h.ticker for h in holdings]
    if len(set(tickers)) != len(tickers):
        raise ValueError("duplicate tickers in holdings")
    by_weight = [h.weight is not None for h in holdings]
    if any(by_weight) and not all(by_weight):
        raise ValueError("mixing 'weight' and 'quantity' is not supported; use one for all holdings")
    if not any(h.ticker != CASH for h in holdings):
        raise ValueError("no risky holdings")

    bench = raw.get("benchmark", DEFAULT_BENCHMARK)
    bench_name = ""
    if isinstance(bench, dict):
        bench_name = str(bench.get("name", ""))
        bench = bench.get("ticker", DEFAULT_BENCHMARK)
    cfg = PortfolioConfig(
        holdings=holdings,
        benchmark=str(bench),
        benchmark_name=bench_name,
        benchmark_sector_weights={str(k): float(v) for k, v in (raw.get("benchmark_sector_weights") or {}).items()},
        portfolio_value=raw.get("portfolio_value"),
        currency=str(raw.get("currency", "KRW")),
        risk_free_annual=float(raw.get("risk_free_annual", 0.03)),
        data=_sub(DataConfig, raw.get("data"), "data"),
        factors=_sub(FactorConfig, raw.get("factors"), "factors"),
        risk=_sub(RiskConfig, raw.get("risk"), "risk"),
        stress=_sub(StressConfig, raw.get("stress"), "stress") if "stress" in raw else default_stress(),
        hedge=_sub(HedgeConfig, raw.get("hedge"), "hedge"),
        fx=_parse_fx(raw.get("fx")),
        infer_currency=bool(raw.get("infer_currency", True)),
    )
    cfg.currency = cfg.currency.upper()
    for h in cfg.holdings:
        if h.currency is not None:
            h.currency = str(h.currency).upper()
    for lv in cfg.risk.levels + [cfg.risk.contribution_level, cfg.risk.backtest_var_level, cfg.risk.backtest_es_level,
                                 cfg.risk.cdar_level]:
        if not 0.5 < lv < 1:
            raise ValueError(f"confidence level must be in (0.5, 1): {lv}")
    if not 0 < cfg.risk.contribution_cap <= 1:
        raise ValueError(f"risk.contribution_cap must be in (0, 1]: {cfg.risk.contribution_cap}")
    if not 0 < cfg.risk.trim_step < 1:
        raise ValueError(f"risk.trim_step must be in (0, 1): {cfg.risk.trim_step}")
    if cfg.hedge.kind not in ("inverse_etf", "index"):
        raise ValueError(f"hedge.kind must be 'inverse_etf' or 'index': {cfg.hedge.kind!r}")
    if cfg.hedge.leverage == 0:
        raise ValueError("hedge.leverage cannot be 0")
    known_top = {"holdings", "benchmark", "benchmark_sector_weights", "portfolio_value", "currency",
                 "risk_free_annual", "data", "factors", "risk", "stress", "hedge", "fx", "infer_currency"}
    unknown = set(raw) - known_top
    if unknown:
        raise ValueError(f"unknown top-level key(s): {sorted(unknown)}")
    return cfg


def _parse_fx(raw: Any) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for cur, spec in (raw or {}).items():
        if isinstance(spec, str):
            spec = {"ticker": spec}
        unknown = set(spec) - {"ticker", "name"}
        if unknown:
            raise ValueError(f"unknown key(s) in 'fx.{cur}': {sorted(unknown)}")
        if not spec.get("ticker"):
            raise ValueError(f"fx.{cur} needs a 'ticker'")
        out[str(cur).upper()] = {k: str(v) for k, v in spec.items()}
    return out


def load_portfolio(path: str | Path) -> PortfolioConfig:
    with open(path, encoding="utf-8") as fh:
        return parse_portfolio(yaml.safe_load(fh))


def resolve_weights(cfg: PortfolioConfig, last_prices: pd.Series) -> tuple[pd.Series, float, float | None]:
    """Return (risky weights, cash weight, portfolio value or None).

    Weights are fractions of total portfolio value including cash, so risky
    weights sum to ``1 - cash``. Given weights are rescaled to sum to one.
    Quantities are valued at the last available price; a CASH row's quantity
    is an amount in portfolio currency. ``last_prices`` must already be in the
    base currency (foreign prices times the last FX rate).
    """
    if cfg.holdings[0].weight is not None:
        raw = pd.Series({h.ticker: float(h.weight) for h in cfg.holdings})
        value = cfg.portfolio_value
    else:
        raw = pd.Series({
            h.ticker: float(h.quantity) * (1.0 if h.ticker == CASH else float(last_prices[h.ticker]))
            for h in cfg.holdings
        })
        value = float(raw.sum())
    total = float(raw.sum())
    if not total > 0:
        raise ValueError("total portfolio weight/value must be positive")
    if cfg.holdings[0].weight is not None and abs(total - 1.0) > 0.01:
        import warnings as _warnings
        _warnings.warn(f"보유 비중의 합이 {total:.3f} 이라 1 이 되게 다시 나눴다. 남는 부분이 현금이면 CASH 행을 적어야 "
                       "위험 수치가 부풀지 않는다", UserWarning, stacklevel=2)
    w = raw / total
    cash = float(w.get(CASH, 0.0))
    return w.drop(CASH, errors="ignore"), cash, value
