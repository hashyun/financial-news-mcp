"""Portfolio YAML -> validated config objects.

Real holdings live only in ``portfolio.local.yaml`` (gitignored). The repo
ships ``examples/portfolio.example.yaml`` with made-up holdings.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

CASH = "CASH"
DEFAULT_BENCHMARK = "^KS11"  # KOSPI price index on Yahoo. A KOSPI200 ETF (069500.KS) also works.


@dataclass
class Holding:
    ticker: str
    name: str = ""
    weight: float | None = None
    quantity: float | None = None
    sector: str | None = None


@dataclass
class DataConfig:
    source: str = "yahoo"          # yahoo | fdr | csv | synthetic
    start: str | None = None       # default: end - years
    end: str | None = None         # default: today
    years: float = 6.0
    csv_path: str | None = None
    cache_dir: str = "data"
    seed: int = 7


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

    @property
    def risky(self) -> list[Holding]:
        return [h for h in self.holdings if h.ticker != CASH]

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
        stress=_sub(StressConfig, raw.get("stress"), "stress"),
    )
    for lv in cfg.risk.levels + [cfg.risk.contribution_level, cfg.risk.backtest_var_level, cfg.risk.backtest_es_level]:
        if not 0.5 < lv < 1:
            raise ValueError(f"confidence level must be in (0.5, 1): {lv}")
    known_top = {"holdings", "benchmark", "benchmark_sector_weights", "portfolio_value", "currency",
                 "risk_free_annual", "data", "factors", "risk", "stress"}
    unknown = set(raw) - known_top
    if unknown:
        raise ValueError(f"unknown top-level key(s): {sorted(unknown)}")
    return cfg


def load_portfolio(path: str | Path) -> PortfolioConfig:
    with open(path, encoding="utf-8") as fh:
        return parse_portfolio(yaml.safe_load(fh))


def resolve_weights(cfg: PortfolioConfig, last_prices: pd.Series) -> tuple[pd.Series, float, float | None]:
    """Return (risky weights, cash weight, portfolio value or None).

    Weights are fractions of total portfolio value including cash, so risky
    weights sum to ``1 - cash``. Given weights are rescaled to sum to one.
    Quantities are valued at the last available price; a CASH row's quantity
    is an amount in portfolio currency.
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
    w = raw / total
    cash = float(w.get(CASH, 0.0))
    return w.drop(CASH, errors="ignore"), cash, value
