"""중립 보유 내역 형식 (holdings.local.json).

허용한 키만 읽고 쓴다. 입력에 계좌번호 같은 다른 필드가 있어도 여기로 넘어오지 못한다
(dataclass 에 자리가 없다). 금액과 수량은 Decimal 로 다루고 JSON 에는 문자열로 적는다.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

SCHEMA = 1
MARKETS = ("KRX", "KOSDAQ", "US", "OTHER")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CCY = re.compile(r"^[A-Z]{3}$")
# source 는 정해진 낱말만 받는다. 자유 문자열을 받으면 식별자가 섞여 들어올 수 있다.
SOURCES = ("nhops-sqlite", "csv", "yaml", "manual")


class HoldingsError(ValueError):
    """보유 내역 파일이 형식에 맞지 않을 때."""


# 계좌번호처럼 보이는 문자열: 숫자 8자리 이상이 이어지거나, 하이픈으로 나뉜 숫자 묶음의 합이 8자리 이상.
_ACCOUNT_LIKE = re.compile(r"\d{8,}|\d{2,}(?:-\d{2,}){1,}")


def looks_like_account(text: str) -> bool:
    """종목 코드·이름 칸에 계좌번호 같은 것이 들어왔는지 본다 (잘못 붙은 열을 막는 마지막 그물)."""
    for match in _ACCOUNT_LIKE.finditer(text):
        if sum(ch.isdigit() for ch in match.group()) >= 8:
            return True
    return False


def to_decimal(value: Any, what: str) -> Decimal:
    """숫자 또는 숫자 문자열을 Decimal 로. 쉼표는 허용, 그 밖의 것은 거부."""
    if isinstance(value, bool) or value is None:
        raise HoldingsError(f"{what}: 숫자가 아니다 ({value!r})")
    text = str(value).replace(",", "").strip()
    try:
        number = Decimal(text)
    except InvalidOperation as exc:
        raise HoldingsError(f"{what}: 숫자가 아니다 ({value!r})") from exc
    if not number.is_finite():
        raise HoldingsError(f"{what}: 유한한 숫자가 아니다 ({value!r})")
    return number


def _dec_text(value: Decimal) -> str:
    return format(value.normalize(), "f") if value != 0 else "0"


@dataclass(frozen=True)
class Position:
    code: str
    name: str
    market: str
    currency: str
    quantity: Decimal
    price: Decimal          # 현지 통화 단가
    value_base: Decimal     # 기준 통화 평가금액

    def to_json(self) -> dict[str, str]:
        return {
            "code": self.code,
            "name": self.name,
            "market": self.market,
            "currency": self.currency,
            "quantity": _dec_text(self.quantity),
            "price": _dec_text(self.price),
            "value_base": _dec_text(self.value_base),
        }


@dataclass(frozen=True)
class Holdings:
    as_of: str
    base_currency: str
    cash: dict[str, Decimal]                      # 통화별 현금 (그 통화 금액)
    positions: tuple[Position, ...]
    source: str
    fx: dict[str, Decimal] = field(default_factory=dict)  # 통화 1단위당 기준 통화

    def __post_init__(self) -> None:
        if not _DATE.match(self.as_of):
            raise HoldingsError(f"as_of 는 YYYY-MM-DD 여야 한다 ({self.as_of!r})")
        if not _CCY.match(self.base_currency):
            raise HoldingsError(f"base_currency 가 통화 코드가 아니다 ({self.base_currency!r})")
        if self.source not in SOURCES:
            raise HoldingsError(f"source 는 {SOURCES} 중 하나여야 한다")
        seen: set[str] = set()
        for p in self.positions:
            if not p.code or p.code in seen:
                raise HoldingsError(f"종목 코드가 비었거나 겹친다 ({p.code!r})")
            seen.add(p.code)
            if looks_like_account(p.code) or looks_like_account(p.name):
                raise HoldingsError(
                    f"positions 의 code/name 에 계좌번호처럼 보이는 숫자열이 있다 ({len(seen)}번째 줄). "
                    "열이 밀리지 않았는지 확인할 것"
                )
            if p.market not in MARKETS:
                raise HoldingsError(f"{p.code}: market 은 {MARKETS} 중 하나여야 한다")
            if not _CCY.match(p.currency):
                raise HoldingsError(f"{p.code}: currency 가 통화 코드가 아니다")
            if p.quantity < 0 or p.price < 0 or p.value_base < 0:
                raise HoldingsError(f"{p.code}: 음수 값은 받지 않는다 (공매도·신용 미지원)")
        for ccy, amount in self.cash.items():
            if not _CCY.match(ccy):
                raise HoldingsError(f"cash 의 통화 코드가 이상하다 ({ccy!r})")
            if amount < 0:
                raise HoldingsError(f"cash[{ccy}] 가 음수다")
        for ccy, rate in self.fx.items():
            if not _CCY.match(ccy) or rate <= 0:
                raise HoldingsError(f"fx[{ccy!r}] 가 이상하다")

    # ---- 계산 ----
    def cash_base(self) -> Decimal:
        """기준 통화로 환산한 현금 합. 환율이 없는 외화 현금이 있으면 거부한다 (추측하지 않는다)."""
        total = Decimal(0)
        for ccy, amount in self.cash.items():
            if ccy == self.base_currency:
                total += amount
            elif amount == 0:
                continue
            elif ccy in self.fx:
                total += amount * self.fx[ccy]
            else:
                raise HoldingsError(f"{ccy} 현금이 있는데 fx[{ccy}] 환율이 없다. holdings 파일에 fx 를 적을 것")
        return total

    def positions_base(self) -> Decimal:
        return sum((p.value_base for p in self.positions), Decimal(0))

    def total_base(self) -> Decimal:
        return self.positions_base() + self.cash_base()

    # ---- 입출력 ----
    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema": SCHEMA,
            "as_of": self.as_of,
            "base_currency": self.base_currency,
            "cash": {c: _dec_text(a) for c, a in sorted(self.cash.items())},
            "positions": [p.to_json() for p in self.positions],
            "source": self.source,
        }
        if self.fx:
            out["fx"] = {c: _dec_text(r) for c, r in sorted(self.fx.items())}
        return out


def holdings_from_json(raw: Any) -> Holdings:
    """dict → Holdings. 아는 키만 꺼내 쓴다. 모르는 키는 버린다."""
    if not isinstance(raw, dict):
        raise HoldingsError("holdings 파일 최상위는 객체여야 한다")
    if raw.get("schema", SCHEMA) != SCHEMA:
        raise HoldingsError(f"holdings schema {raw.get('schema')!r} 는 지원하지 않는다 (지원: {SCHEMA})")
    for key in ("as_of", "base_currency", "positions"):
        if key not in raw:
            raise HoldingsError(f"holdings 파일에 {key} 가 없다")
    if not isinstance(raw["positions"], list):
        raise HoldingsError("positions 는 목록이어야 한다")
    base = str(raw["base_currency"]).upper()
    fx_raw = raw.get("fx") or {}
    cash_raw = raw.get("cash") or {}
    if not isinstance(fx_raw, dict) or not isinstance(cash_raw, dict):
        raise HoldingsError("cash 와 fx 는 {통화: 숫자} 여야 한다")
    fx = {str(c).upper(): to_decimal(v, f"fx[{c}]") for c, v in fx_raw.items()}
    cash = {str(c).upper(): to_decimal(v, f"cash[{c}]") for c, v in cash_raw.items()}
    positions = []
    for i, item in enumerate(raw["positions"]):
        if not isinstance(item, dict) or not item.get("code"):
            raise HoldingsError(f"positions[{i}] 에 code 가 없다")
        code = str(item["code"]).strip()
        currency = str(item.get("currency") or base).upper()
        quantity = to_decimal(item.get("quantity"), f"{code}.quantity")
        price = to_decimal(item.get("price"), f"{code}.price")
        if item.get("value_base") not in (None, ""):
            value = to_decimal(item["value_base"], f"{code}.value_base")
        elif currency == base:
            value = quantity * price
        elif currency in fx:
            value = quantity * price * fx[currency]
        else:
            raise HoldingsError(f"{code}: value_base 도 없고 fx[{currency}] 도 없어 평가금액을 알 수 없다")
        positions.append(
            Position(
                code=code,
                name=str(item.get("name") or code),
                market=str(item.get("market") or guess_market(code, currency)).upper(),
                currency=currency,
                quantity=quantity,
                price=price,
                value_base=value,
            )
        )
    return Holdings(
        as_of=str(raw["as_of"]),
        base_currency=base,
        cash=cash,
        positions=tuple(positions),
        source=str(raw.get("source") or "manual"),
        fx=fx,
    )


def guess_market(code: str, currency: str) -> str:
    """통화로 시장을 정한다. KRW 는 KRX (코스닥 여부는 매핑 파일로 덮어쓴다), USD 는 US."""
    if currency == "KRW":
        return "KRX"
    if currency == "USD":
        return "US"
    return "OTHER"


def load_holdings(path: str | Path) -> Holdings:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise HoldingsError(f"보유 내역 파일이 없다: {path}") from exc
    except json.JSONDecodeError as exc:
        raise HoldingsError(f"보유 내역 파일이 JSON 이 아니다: {path} ({exc})") from exc
    return holdings_from_json(raw)


def dump_holdings(holdings: Holdings) -> str:
    return json.dumps(holdings.to_json(), ensure_ascii=False, indent=2) + "\n"
