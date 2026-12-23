"""포트폴리오 설정 파일(yaml) 읽기."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_SETTINGS: dict[str, Any] = {
    "source": "yahoo",          # yahoo | fdr | csv | synthetic
    "csv_dir": "data",
    "start": None,
    "horizon_days": 21,         # 예측 기간 (거래일)
    "model": "mean",            # ewma | garch | gjr | har | mean | max
    "asset_target_vol": 0.15,   # 자산별 표의 단독 목표 변동성
    "target_vol": 0.10,         # 포트폴리오 목표 변동성 (연율). null 이면 손실 한도만 사용
    "loss_budget": None,        # {max_loss, horizon_days, confidence, dist, df, measure}
    "max_leverage": 1.0,        # 위험자산 합의 상한
    "max_weight": None,         # 종목별 상한
    "rebalance_threshold": 0.02,
    "class_budgets": None,      # {equity: 0.8, bond: 0.2} 처럼 자산군별 위험예산
    "corr_horizon_days": 5,
    "corr_lookback_days": 756,
    "corr_shrink": 0.1,
    "eval_min_train": 750,
    "eval_refit_every": 126,
    # ---- v2 에서 추가 (없으면 아래 기본값) ----
    "garch_dist": "t",          # normal(가우시안 QMLE) | t(자유도 추정)
    "eval_horizons": [1, 5],    # 예측 기간(horizon_days) 외에 같이 검증할 기간
    "eval_mcs_boot": 500,       # Model Confidence Set 붓스트랩 횟수
    "eval_mcs_alpha": 0.10,
    "combo_method": "inv_qlike",  # model: combo 일 때 가중치: inv_qlike | optimal
    "corr_method": "static",    # 비중 계산에 쓰는 상관: static | ewma | dcc (세 값은 항상 리포트에 같이 나온다)
    "corr_ewma_lambda": 0.99,   # 일간 기준 감쇠계수
    "base_currency": "KRW",     # 종목에 currency 가 있고 이 값과 다르면 환율을 곱해 환산한다
    "fx_tickers": {},           # {USD: "KRW=X"} 처럼 통화별 환율 티커를 직접 지정
    "fx_source": None,          # 환율 소스. null 이면 source 와 같다
    "synthetic_world": "gjr",   # synthetic 소스의 변동성 과정: gjr | sv | ms | mixed
    "pctile_high": 0.80,        # 백분위가 이 값 이상이면 "평소보다 높음"
    "pctile_low": 0.20,
    "primary_proposal": "budget",  # --json 의 weights 와 요약에 쓰는 제안: budget(B) | scale(A)
}

# --demo 에서 쓰는 가짜 포트폴리오 (티커도 가짜)
DEMO_PORTFOLIO: dict[str, Any] = {
    "settings": {
        "source": "synthetic",
        "synthetic_world": "mixed",  # 종목마다 변동성 과정이 다르다 (GARCH 계열만 유리하지 않게)
        "target_vol": 0.10,
        "loss_budget": {"max_loss": 0.06, "horizon_days": 21, "confidence": 0.975, "dist": "t", "df": "auto"},
        "max_weight": 0.25,
        "class_budgets": {"equity": 0.8, "bond": 0.2},
    },
    "cash": 0.05,
    "holdings": [
        {"ticker": "DEMO_STOCK_A", "name": "가상주식 A", "asset_class": "equity", "weight": 0.30},
        {"ticker": "DEMO_STOCK_B", "name": "가상주식 B", "asset_class": "equity", "weight": 0.20},
        {"ticker": "DEMO_STOCK_C", "name": "가상 미국주식 C", "asset_class": "equity", "weight": 0.15, "currency": "USD"},
        {"ticker": "DEMO_BOND_10Y", "name": "가상 미국채10년 ETF", "asset_class": "bond", "weight": 0.20, "currency": "USD"},
        {"ticker": "DEMO_BOND_3Y", "name": "가상 국채3년 ETF", "asset_class": "bond", "weight": 0.10},
    ],
}


@dataclass
class Portfolio:
    holdings: pd.DataFrame  # index=ticker; name, asset_class, weight, risk_budget, currency
    cash_weight: float
    settings: dict[str, Any] = field(default_factory=dict)

    @property
    def tickers(self) -> list[str]:
        return list(self.holdings.index)

    @property
    def asset_classes(self) -> dict[str, str]:
        return self.holdings["asset_class"].to_dict()

    @property
    def foreign_currencies(self) -> list[str]:
        """기준통화가 아닌 통화 목록."""
        base = self.settings.get("base_currency", "KRW")
        return sorted({c for c in self.holdings["currency"] if c != base})

    def budgets(self) -> pd.Series | None:
        """종목별 위험예산. 종목에 risk_budget 이 있으면 그것, 없으면 class_budgets 를 자산군 안에서 균등 분배, 둘 다 없으면 None(동일위험기여)."""
        h = self.holdings
        if h["risk_budget"].notna().all():
            return h["risk_budget"] / h["risk_budget"].sum()
        if h["risk_budget"].notna().any():
            raise ValueError("risk_budget 은 모든 종목에 주거나 모두 비워야 합니다")
        cb = self.settings.get("class_budgets")
        if not cb:
            return None
        counts = h["asset_class"].value_counts()
        missing = set(counts.index) - set(cb)
        if missing:
            raise ValueError(f"class_budgets 에 없는 자산군: {sorted(missing)}")
        b = h["asset_class"].map(lambda c: cb[c] / counts[c]).astype(float)
        return b / b.sum()


def parse_portfolio(raw: dict[str, Any]) -> Portfolio:
    """dict → Portfolio. 종목마다 weight(비중) 또는 value(금액) 중 하나를 준다."""
    settings = {**DEFAULT_SETTINGS, **(raw.get("settings") or {})}
    items = raw.get("holdings") or []
    if not items:
        raise ValueError("holdings 가 비어 있습니다")
    rows = []
    for it in items:
        if "ticker" not in it:
            raise ValueError("holdings 항목에 ticker 가 없습니다")
        rows.append(
            {
                "ticker": str(it["ticker"]),
                "name": str(it.get("name", it["ticker"])),
                "asset_class": str(it.get("asset_class", "equity")),
                "weight": it.get("weight"),
                "value": it.get("value"),
                "risk_budget": it.get("risk_budget"),
                # 없으면 기준통화로 본다 (환산하지 않음: v1 과 같은 동작)
                "currency": str(it["currency"]).upper() if it.get("currency") else settings["base_currency"],
            }
        )
    df = pd.DataFrame(rows).set_index("ticker")
    if df.index.duplicated().any():
        raise ValueError("ticker 가 중복됩니다")
    cash = float(raw.get("cash") or 0.0)
    has_value = df["value"].notna()
    has_weight = df["weight"].notna()
    if has_value.all() and not has_weight.any():
        total = float(df["value"].sum()) + cash
        df["weight"] = df["value"].astype(float) / total
        cash_w = cash / total
    elif has_weight.all() and not has_value.any():
        df["weight"] = df["weight"].astype(float)
        s = float(df["weight"].sum())
        if s > 1.0 + 1e-9:
            raise ValueError(f"비중 합이 1을 넘습니다: {s:.4f}")
        cash_w = 1.0 - s  # cash 항목이 따로 있어도 비중 방식에서는 1 - 합을 현금으로 본다
    else:
        raise ValueError("모든 종목에 weight 만 주거나 value 만 주세요 (섞어 쓰지 않음)")
    if (df["weight"] < 0).any():
        raise ValueError("음수 비중(공매도)은 지원하지 않습니다")
    df["risk_budget"] = pd.to_numeric(df["risk_budget"], errors="coerce")
    return Portfolio(df[["name", "asset_class", "weight", "risk_budget", "currency"]], cash_w, settings)


def load_portfolio(path: str | Path) -> Portfolio:
    import yaml

    with open(path, encoding="utf-8") as fh:
        return parse_portfolio(yaml.safe_load(fh))
