"""Built-in demo portfolio. Every name and ticker is made up on purpose: the demo runs on seeded
random series, and real company names next to those numbers would read like real results."""
from __future__ import annotations

from typing import Any

_FLAT = {"SMB": 0.0, "HML": 0.0, "MOM": 0.0}

DEMO_PORTFOLIO: dict[str, Any] = {
    "benchmark": {"ticker": "FAKE_INDEX", "name": "가상 지수"},
    "currency": "KRW",
    "risk_free_annual": 0.03,
    "portfolio_value": 50_000_000,     # made-up amount, only so that the money line and share trades can be shown
    "holdings": [
        {"ticker": "FAKE_A", "name": "가상종목 A", "weight": 0.20, "sector": "가상섹터 1"},
        {"ticker": "FAKE_B", "name": "가상종목 B", "weight": 0.16, "sector": "가상섹터 1"},
        {"ticker": "FAKE_C", "name": "가상종목 C", "weight": 0.10, "sector": "가상섹터 2"},
        {"ticker": "FAKE_D", "name": "가상종목 D", "weight": 0.09, "sector": "가상섹터 3"},
        {"ticker": "FAKE_E", "name": "가상종목 E", "weight": 0.08, "sector": "가상섹터 4"},
        {"ticker": "FAKE_F", "name": "가상종목 F", "weight": 0.07, "sector": "가상섹터 5"},
        {"ticker": "FAKE_US1", "name": "가상미국주 G", "weight": 0.10, "sector": "가상섹터 1", "currency": "USD"},
        {"ticker": "FAKE_US2", "name": "가상미국주 H", "weight": 0.05, "sector": "가상섹터 6", "currency": "USD"},
        {"ticker": "FAKE_BOND", "name": "가상채권ETF I", "weight": 0.10, "sector": "채권"},
        {"ticker": "CASH", "name": "현금", "weight": 0.05},
    ],
    "fx": {"USD": {"ticker": "FAKE_USDKRW", "name": "가상 원/달러 환율"}},
    "hedge": {"instrument": "FAKE_INVERSE", "name": "가상 인버스 ETF", "kind": "inverse_etf", "leverage": -1.0},
    "data": {
        "source": "synthetic",
        "start": "2019-01-02",         # covers the stress episode the synthetic generator injects in early 2020
        "synthetic_loadings": {
            "FAKE_US1": {"MKT": 0.60},
            "FAKE_US2": {"MKT": 0.45},
            "FAKE_BOND": {"MKT": 0.03, **_FLAT, "idio_vol": 0.035},
        },
    },
    "factors": {"source": "synthetic"},
    "stress": {
        "windows": [
            {"name": "표본 내 벤치마크 최악 20일", "kind": "worst_benchmark_window", "days": 20},
            {"name": "합성 급락 구간", "start": "2020-02-20", "end": "2020-03-19"},
            {"name": "표본 밖 구간 (형식 예시)", "start": "2008-09-01", "end": "2008-11-28"},
        ],
        "factor_shocks": [
            {"name": "시장 -10%", "shocks": {"MKT": -0.10}},
            {"name": "시장 -20%", "shocks": {"MKT": -0.20}},
            {"name": "시장 -20%, 다른 팩터 동반", "shocks": {"MKT": -0.20}, "propagate": True},
            {"name": "시장 -10%, 가치 -5%", "shocks": {"MKT": -0.10, "HML": -0.05}},
        ],
    },
}

# what `whatif --demo` runs when no --trade is given
DEMO_TRADES = ["FAKE_A:-0.05", "FAKE_BOND:+0.05"]
