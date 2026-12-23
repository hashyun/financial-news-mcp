"""중립 보유 내역 → 프로젝트별 portfolio.local.yaml.

각 프로젝트 examples/ 의 키를 그대로 쓴다. 분석 설정(벤치마크, 창 길이 등)은 적지 않는다:
적지 않은 키는 각 프로젝트의 기본값을 쓴다. 필요한 설정은 내보낸 파일에 직접 더한다
(다시 내보내면 --force 로 덮어쓰고 이전 파일은 백업으로 남는다).
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Callable

import yaml

from .mapping import Mapping
from .model import Holdings, HoldingsError

CASH = "CASH"
_W = Decimal("0.000001")


@dataclass(frozen=True)
class Export:
    project: str
    data: dict[str, Any]
    notes: tuple[str, ...] = ()   # 사용자가 알아야 할 것 (파일 머리 주석과 터미널에 같이 나온다)

    def text(self, holdings: Holdings) -> str:
        head = [
            f"# portfolio-hub 가 만든 파일이다 ({self.project} 형식). 기준일 {holdings.as_of}, 출처 {holdings.source}.",
            "# 실제 보유 내역이 들어 있다. 커밋하지 않는다 (*.local.yaml 은 gitignore 대상).",
        ]
        head += [f"# 주의: {n}" for n in self.notes]
        body = yaml.safe_dump(self.data, allow_unicode=True, sort_keys=False, default_flow_style=False)
        return "\n".join(head) + "\n" + body


def _money(value: Decimal) -> int | float:
    """YAML 에 적을 금액. 정수면 int, 아니면 소수 둘째 자리 float."""
    q = value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return int(q) if q == q.to_integral_value() else float(q)


def _weights(values: dict[str, Decimal]) -> dict[str, float]:
    """금액 → 합이 정확히 1 인 비중 (소수 6자리, 반올림 오차는 가장 큰 항목에 몰아 준다)."""
    total = sum(values.values(), Decimal(0))
    if total <= 0:
        raise HoldingsError("평가금액 합이 0 이하라 비중을 만들 수 없다")
    w = {k: (v / total).quantize(_W, rounding=ROUND_HALF_UP) for k, v in values.items()}
    biggest = max(w, key=lambda k: w[k])
    w[biggest] += Decimal(1) - sum(w.values(), Decimal(0))
    return {k: float(v) for k, v in w.items()}


def _require_positions(h: Holdings) -> None:
    if not h.positions:
        raise HoldingsError("보유 종목이 없다 (현금만 있는 내역은 내보낼 것이 없다)")


def _unique_tickers(h: Holdings, m: Mapping) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for p in h.positions:
        t = m.yahoo(p)
        if t in out or t == CASH:
            raise HoldingsError(f"티커가 겹친다: {t}. 매핑 파일의 tickers 를 확인할 것")
        out[t] = p
    return out


def export_risk_attribution(h: Holdings, m: Mapping) -> Export:
    """holdings[{ticker, name, weight, sector?}] + CASH 줄, currency, portfolio_value."""
    _require_positions(h)
    by_ticker = _unique_tickers(h, m)
    values = {t: p.value_base for t, p in by_ticker.items()}
    cash = h.cash_base()
    if cash > 0:
        values[CASH] = cash
    weights = _weights(values)
    rows: list[dict[str, Any]] = []
    missing_sector = []
    for t, p in by_ticker.items():
        row: dict[str, Any] = {"ticker": t, "name": p.name, "weight": weights[t]}
        sector = m.get(p, "sector")
        if sector:
            row["sector"] = sector
        else:
            missing_sector.append(p.code)
        rows.append(row)
    if cash > 0:
        rows.append({"ticker": CASH, "name": "현금", "weight": weights[CASH]})
    notes = []
    if missing_sector:
        notes.append(f"sector 가 없는 종목: {', '.join(missing_sector)} (매핑 파일 meta 에 적으면 채워진다)")
    data = {"currency": h.base_currency, "holdings": rows, "portfolio_value": _money(h.total_base())}
    return Export("risk-attribution", data, tuple(notes))


def export_vol_target(h: Holdings, m: Mapping) -> Export:
    """cash(금액) + holdings[{ticker, name, asset_class, value}]."""
    _require_positions(h)
    by_ticker = _unique_tickers(h, m)
    rows = [
        {"ticker": t, "name": p.name, "asset_class": m.asset_class(p), "value": _money(p.value_base)}
        for t, p in by_ticker.items()
    ]
    defaulted = [p.code for p in h.positions if m.get(p, "asset_class") is None]
    notes = []
    if defaulted:
        notes.append(f"asset_class 를 기본값({m.default_asset_class})으로 둔 종목: {', '.join(defaulted)}")
    return Export("vol-target", {"cash": _money(h.cash_base()), "holdings": rows}, tuple(notes))


def export_rates_barbell(h: Holdings, m: Mapping) -> Export:
    """equity.holdings[{ticker, name, amount}]. asset_class 가 equity 인 종목만 주식 묶음에 넣는다."""
    _require_positions(h)
    by_ticker = _unique_tickers(h, m)
    rows, excluded = [], []
    for t, p in by_ticker.items():
        if m.asset_class(p) == "equity":
            rows.append({"ticker": t, "name": p.name, "amount": _money(p.value_base)})
        else:
            excluded.append(f"{p.code}({m.asset_class(p)})")
    if not rows:
        raise HoldingsError("rates-barbell: asset_class 가 equity 인 종목이 없어 주식 묶음을 만들 수 없다")
    notes = []
    if excluded:
        notes.append(
            "주식 묶음에서 뺀 종목: " + ", ".join(excluded)
            + ". 이 프로젝트 형식에는 보유 채권을 적는 자리가 없다 (etfs / bond_barbell 은 직접 적는다)"
        )
    return Export("rates-barbell", {"equity": {"holdings": rows}}, tuple(notes))


def export_tail_risk(h: Holdings, m: Mapping) -> Export:
    """base_currency + holdings[{name, ticker, value, demo_asset?}] + CASH 줄. name 은 겹치면 안 된다."""
    _require_positions(h)
    by_ticker = _unique_tickers(h, m)
    rows: list[dict[str, Any]] = []
    names: set[str] = set()
    no_demo = []
    for t, p in by_ticker.items():
        if p.value_base <= 0:
            continue  # 이 프로젝트는 0 이하 금액을 거부한다
        name = p.name if p.name not in names else f"{p.name} ({p.code})"
        names.add(name)
        row: dict[str, Any] = {"name": name, "ticker": t, "value": _money(p.value_base)}
        demo = m.get(p, "demo_asset")
        if demo:
            row["demo_asset"] = demo
        else:
            no_demo.append(p.code)
        rows.append(row)
    cash = h.cash_base()
    if cash > 0:
        rows.append({"name": "현금", "ticker": CASH, "value": _money(cash)})
    notes = []
    if no_demo:
        notes.append(f"demo_asset 이 없는 종목: {', '.join(no_demo)} (--demo 실행에만 필요하다)")
    return Export("tail-risk-allocation", {"base_currency": h.base_currency, "holdings": rows}, tuple(notes))


def export_macro_regime_taa(h: Holdings, m: Mapping) -> Export:
    """portfolio.current_weights{유니버스 티커: 비중}. 합은 1.

    이 프로젝트는 유니버스에 있는 티커만 받는다. 종목마다 매핑 파일의 taa_ticker 로 어느 유니버스
    자산에 해당하는지 적어야 하고, 현금은 taa.cash_ticker 로 간다. taa_ticker 가 없는 종목은 뺀 뒤
    나머지를 합 1 로 다시 맞추고, 빠진 비율을 주석으로 남긴다.
    """
    buckets: dict[str, Decimal] = {}
    unmapped = Decimal(0)
    unmapped_codes = []
    for p in h.positions:
        target = m.get(p, "taa_ticker")
        if target:
            buckets[target] = buckets.get(target, Decimal(0)) + p.value_base
        else:
            unmapped += p.value_base
            unmapped_codes.append(p.code)
    cash = h.cash_base()
    if cash > 0:
        buckets[m.taa_cash_ticker] = buckets.get(m.taa_cash_ticker, Decimal(0)) + cash
    if not any(m.get(p, "taa_ticker") for p in h.positions):
        raise HoldingsError(
            "macro-regime-taa: taa_ticker 가 적힌 종목이 하나도 없다. "
            "매핑 파일 meta 에 종목별 taa_ticker(유니버스 티커)를 적을 것"
        )
    notes = []
    total = h.total_base()
    if unmapped > 0:
        share = (unmapped / total * 100).quantize(Decimal("0.1"))
        notes.append(
            f"taa_ticker 가 없어 뺀 종목: {', '.join(unmapped_codes)} (전체의 {share}%). "
            "나머지만으로 합 1 을 맞췄으므로 실제 비중과 다르다"
        )
    return Export("macro-regime-taa", {"portfolio": {"current_weights": _weights(buckets)}}, tuple(notes))


EXPORTERS: dict[str, Callable[[Holdings, Mapping], Export]] = {
    "macro-regime-taa": export_macro_regime_taa,
    "risk-attribution": export_risk_attribution,
    "vol-target": export_vol_target,
    "rates-barbell": export_rates_barbell,
    "tail-risk-allocation": export_tail_risk,
}
