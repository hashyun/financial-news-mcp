"""다른 형식 → 중립 보유 내역.

- nhops SQLite: 읽기 전용으로만 연다. 아는 스키마 버전과 열 구성이 아니면 멈춘다.
- CSV: code, name, quantity, price, currency 다섯 열.
- YAML: 이 저장소 프로젝트들의 portfolio 예시 형식 (holdings / equity.holdings).

계좌번호·마스킹된 계좌·환경 이름 같은 것은 어떤 경로로도 읽지 않는다. SQL 은 필요한 열만 고른다.
"""
from __future__ import annotations

import csv
import sqlite3
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

from .model import Holdings, HoldingsError, Position, guess_market, to_decimal

# ---------------------------------------------------------------------------
# nhops
# ---------------------------------------------------------------------------
NHOPS_SCHEMA_VERSION = "12"

# nhops 스키마 12 의 두 표가 가진 열 전체. 하나라도 다르면 읽지 않는다.
NHOPS_SNAPSHOT_COLUMNS = frozenset({
    "id", "captured_at", "env", "account_masked", "cash", "nav", "total_assets", "total_purchase",
    "total_evaluation", "total_unrealized_pnl", "usd_cash", "fx_usd_krw", "fx_source",
    "fx_observed_at", "usd_spendable",
})
NHOPS_POSITION_COLUMNS = frozenset({
    "snapshot_id", "code", "name", "quantity", "available_quantity", "average_price", "current_price",
    "cost_value", "market_value", "unrealized_pnl", "weight", "currency", "local_price", "local_value",
})
# 실제로 SELECT 하는 열. account_masked 는 여기에 없다.
NHOPS_SNAPSHOT_READ = ("id", "captured_at", "cash", "usd_cash", "fx_usd_krw")
NHOPS_POSITION_READ = ("code", "name", "quantity", "current_price", "market_value", "currency", "local_price")

KST = timezone(timedelta(hours=9))


class ImportError_(HoldingsError):
    """가져오기 실패 (사용자에게 그대로 보여 줄 한국어 메시지)."""


def readonly_uri(path: str | Path) -> str:
    """SQLite 읽기 전용 URI. 'file:' 로 시작하는 URI 를 직접 주면 mode=ro 인 것만 받는다."""
    text = str(path)
    if text.startswith("file:"):
        query = text.partition("?")[2]
        params = dict(p.partition("=")[::2] for p in query.split("&") if p)
        if params.get("mode") != "ro":
            raise ImportError_("nhops DB 는 읽기 전용(mode=ro)으로만 연다. URI 에 mode=ro 가 없다")
        return text
    resolved = Path(text).resolve()
    if not resolved.is_file():
        raise ImportError_(f"nhops DB 파일이 없다: {text}")
    return resolved.as_uri() + "?mode=ro"


def _columns(con: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in con.execute(f"PRAGMA table_info({table})")}


def _check_table(con: sqlite3.Connection, table: str, expected: frozenset[str]) -> None:
    found = _columns(con, table)
    if not found:
        raise ImportError_(f"nhops DB 에 {table} 표가 없다. nhops 원장 파일이 맞는지 확인할 것")
    if found != expected:
        extra, missing = sorted(found - expected), sorted(expected - found)
        raise ImportError_(
            f"nhops DB 의 {table} 열 구성이 스키마 {NHOPS_SCHEMA_VERSION} 과 다르다 "
            f"(모르는 열: {extra or '없음'}, 없는 열: {missing or '없음'}). 추측해서 읽지 않는다. "
            "portfolio-hub 의 importers.py 를 새 스키마에 맞춰 고친 뒤 다시 실행할 것"
        )


def _opt_decimal(value: Any, what: str) -> Decimal | None:
    return None if value in (None, "") else to_decimal(value, what)


def import_nhops(db: str | Path, *, env: str = "live") -> Holdings:
    """nhops 원장에서 env 의 가장 최근 스냅샷을 읽는다. 원장에는 아무것도 쓰지 않는다."""
    if env not in ("live", "mock"):
        raise ImportError_("env 는 live 또는 mock 이어야 한다")
    uri = readonly_uri(db)
    try:
        con = sqlite3.connect(uri, uri=True, timeout=5)
    except sqlite3.Error as exc:
        raise ImportError_(f"nhops DB 를 읽기 전용으로 열지 못했다: {exc}") from exc
    try:
        con.execute("PRAGMA query_only = ON")
        try:
            row = con.execute("SELECT value FROM metadata WHERE key = 'schema_version'").fetchone()
        except sqlite3.Error as exc:
            raise ImportError_(f"nhops DB 에서 스키마 버전을 읽지 못했다 ({exc}). nhops 원장 파일이 맞는지 확인할 것") from exc
        version = None if row is None else str(row[0])
        if version != NHOPS_SCHEMA_VERSION:
            raise ImportError_(
                f"nhops 스키마 버전 {version!r} 은 지원하지 않는다 (지원: {NHOPS_SCHEMA_VERSION}). "
                "버전이 다르면 열의 뜻이 바뀌었을 수 있어 읽지 않는다"
            )
        _check_table(con, "position_snapshots", NHOPS_SNAPSHOT_COLUMNS)
        _check_table(con, "positions", NHOPS_POSITION_COLUMNS)
        snap = con.execute(
            f"SELECT {', '.join(NHOPS_SNAPSHOT_READ)} FROM position_snapshots "
            "WHERE env = ? ORDER BY captured_at DESC, id DESC LIMIT 1",
            (env,),
        ).fetchone()
        if snap is None:
            raise ImportError_(f"nhops DB 에 env={env} 스냅샷이 없다. nhops 에서 잔고 스냅샷을 먼저 저장할 것")
        snap_id, captured_at, cash, usd_cash, fx_usd_krw = snap
        rows = con.execute(
            f"SELECT {', '.join(NHOPS_POSITION_READ)} FROM positions WHERE snapshot_id = ? ORDER BY code",
            (snap_id,),
        ).fetchall()
    finally:
        con.close()

    try:
        captured = datetime.fromisoformat(str(captured_at))
    except ValueError as exc:
        raise ImportError_("nhops 스냅샷의 captured_at 을 날짜로 읽지 못했다") from exc
    if captured.tzinfo is None:
        raise ImportError_("nhops 스냅샷의 captured_at 에 시간대가 없다. 날짜를 추측하지 않는다")
    as_of = captured.astimezone(KST).date().isoformat()

    cash_map = {"KRW": to_decimal(cash, "snapshot.cash")}
    fx: dict[str, Decimal] = {}
    usd = _opt_decimal(usd_cash, "snapshot.usd_cash")
    rate = _opt_decimal(fx_usd_krw, "snapshot.fx_usd_krw")
    if usd is not None:
        cash_map["USD"] = usd
    if rate is not None:
        fx["USD"] = rate

    positions: list[Position] = []
    for code, name, quantity, current_price, market_value, currency, local_price in rows:
        if currency in (None, ""):
            raise ImportError_(f"{code}: currency 가 비어 있다 (스키마 9 이전에 저장된 줄). 새 스냅샷을 저장한 뒤 다시 실행할 것")
        currency = str(currency).upper()
        value = _opt_decimal(market_value, f"{code}.market_value")
        if value is None:
            raise ImportError_(f"{code}: market_value 가 비어 있다. 평가금액을 만들어 내지 않는다")
        if currency == "KRW":
            price = _opt_decimal(current_price, f"{code}.current_price")
        else:
            price = _opt_decimal(local_price, f"{code}.local_price")
        if price is None:
            raise ImportError_(f"{code}: 현재가가 비어 있다. 가격을 만들어 내지 않는다")
        if currency != "KRW" and currency not in fx:
            raise ImportError_(f"{code}: {currency} 종목이 있는데 스냅샷에 환율이 없다")
        positions.append(
            Position(
                code=str(code), name=str(name), market=guess_market(str(code), currency), currency=currency,
                quantity=to_decimal(quantity, f"{code}.quantity"), price=price, value_base=value,
            )
        )
    return Holdings(as_of=as_of, base_currency="KRW", cash=cash_map, positions=tuple(positions),
                    source="nhops-sqlite", fx=fx)


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------
CSV_COLUMNS = ("code", "name", "quantity", "price", "currency")


def import_csv(
    path: str | Path,
    *,
    as_of: str | None = None,
    base_currency: str = "KRW",
    cash: dict[str, Any] | None = None,
    fx: dict[str, Any] | None = None,
) -> Holdings:
    """CSV (code, name, quantity, price, currency) → Holdings. 다른 열은 읽지 않는다.

    code 가 CASH 인 줄은 현금으로 본다 (quantity x price 가 그 통화 금액).
    """
    base = base_currency.upper()
    fx_map = {str(c).upper(): to_decimal(v, f"fx[{c}]") for c, v in (fx or {}).items()}
    cash_map = {str(c).upper(): to_decimal(v, f"cash[{c}]") for c, v in (cash or {}).items()}
    try:
        handle = open(path, encoding="utf-8-sig", newline="")
    except FileNotFoundError as exc:
        raise ImportError_(f"CSV 파일이 없다: {path}") from exc
    with handle:
        reader = csv.DictReader(handle)
        header = [h.strip().lower() for h in (reader.fieldnames or [])]
        missing = [c for c in CSV_COLUMNS if c not in header and c != "currency"]
        if missing:
            raise ImportError_(f"CSV 에 필요한 열이 없다: {missing}. 필요한 열: {list(CSV_COLUMNS)} (UTF-8)")
        positions: list[Position] = []
        for line, raw_row in enumerate(reader, start=2):
            row = {str(k).strip().lower(): (v or "").strip() for k, v in raw_row.items() if k is not None}
            code = row.get("code", "")
            if not code:
                continue
            currency = (row.get("currency") or base).upper()
            quantity = to_decimal(row.get("quantity"), f"{line}번째 줄 quantity")
            price = to_decimal(row.get("price"), f"{line}번째 줄 price")
            if code.upper() == "CASH":
                cash_map[currency] = cash_map.get(currency, Decimal(0)) + quantity * price
                continue
            if currency == base:
                value = quantity * price
            elif currency in fx_map:
                value = quantity * price * fx_map[currency]
            else:
                raise ImportError_(f"{line}번째 줄: {currency} 종목인데 환율이 없다. --fx {currency}=환율 을 줄 것")
            positions.append(
                Position(code=code, name=row.get("name") or code, market=guess_market(code, currency),
                         currency=currency, quantity=quantity, price=price, value_base=value)
            )
    if not positions and not cash_map:
        raise ImportError_("CSV 에 읽을 줄이 없다")
    return Holdings(as_of=as_of or date.today().isoformat(), base_currency=base, cash=cash_map,
                    positions=tuple(positions), source="csv", fx=fx_map)


# ---------------------------------------------------------------------------
# YAML (프로젝트 형식)
# ---------------------------------------------------------------------------
_YAHOO_SUFFIX = {".KS": "KRX", ".KQ": "KOSDAQ"}


def split_ticker(ticker: str) -> tuple[str, str, str]:
    """Yahoo 식 티커 → (code, market, currency). 접미사가 없고 숫자 6자리면 KRX 로 본다."""
    t = ticker.strip()
    for suffix, market in _YAHOO_SUFFIX.items():
        if t.upper().endswith(suffix):
            return t[: -len(suffix)], market, "KRW"
    if len(t) == 6 and t[:5].isdigit():
        return t, "KRX", "KRW"
    return t, "US", "USD"


def import_yaml(path: str | Path, *, as_of: str | None = None, total: Any = None) -> Holdings:
    """프로젝트 형식 portfolio YAML → Holdings.

    읽는 키: holdings[] 또는 equity.holdings[] 의 ticker, name, 그리고 value / amount / weight / quantity
    중 하나. 그리고 cash, base_currency(또는 currency), portfolio_value.
    비중(weight)만 있는 파일은 총액을 알아야 금액이 된다: portfolio_value 키나 --total 을 쓴다.
    수량과 가격은 YAML 에 없으므로 quantity=0, price=0 으로 두고 value_base 만 채운다.
    """
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ImportError_(f"YAML 파일이 없다: {path}") from exc
    except yaml.YAMLError as exc:
        raise ImportError_(f"YAML 을 읽지 못했다: {exc}") from exc
    if not isinstance(raw, dict):
        raise ImportError_("YAML 최상위는 맵이어야 한다")
    items = raw.get("holdings")
    if items is None and isinstance(raw.get("equity"), dict):
        items = raw["equity"].get("holdings")
    if not isinstance(items, list) or not items:
        raise ImportError_("YAML 에 holdings (또는 equity.holdings) 목록이 없다")
    base = str(raw.get("base_currency") or raw.get("currency") or "KRW").upper()

    kinds = set()
    for it in items:
        if not isinstance(it, dict) or not it.get("ticker"):
            raise ImportError_("holdings 항목에 ticker 가 없다")
        present = [k for k in ("value", "amount", "weight", "quantity") if it.get(k) is not None]
        if len(present) != 1:
            raise ImportError_(f"{it['ticker']}: value / amount / weight / quantity 중 하나만 있어야 한다")
        kinds.add("money" if present[0] in ("value", "amount") else present[0])
    if len(kinds) != 1:
        raise ImportError_("holdings 가 금액·비중·수량을 섞어 쓰고 있다. 하나로 통일할 것")
    kind = kinds.pop()
    if kind == "quantity":
        raise ImportError_("수량만 적힌 YAML 은 가격이 없어 금액으로 바꿀 수 없다. import-csv 를 쓸 것")

    scale = Decimal(1)
    cash_value = _opt_decimal(raw.get("cash"), "cash") or Decimal(0)
    if kind == "weight":
        total_value = total if total is not None else raw.get("portfolio_value")
        if total_value is None:
            raise ImportError_("비중만 적힌 YAML 이다. 총액을 --total 로 주거나 portfolio_value 키를 적을 것")
        weights = [to_decimal(it["weight"], f"{it['ticker']}.weight") for it in items]
        weight_sum = sum(weights, Decimal(0))
        if weight_sum <= 0:
            raise ImportError_("비중 합이 0 이하다")
        # 비중 방식에서 cash 키는 참고용이다 (vol-target 과 같은 해석): 현금 = 1 - 비중 합.
        if weight_sum > Decimal("1.0001"):
            raise ImportError_(f"비중 합이 1 을 넘는다 ({weight_sum})")
        scale = to_decimal(total_value, "총액")
        cash_value = max(Decimal(0), (Decimal(1) - weight_sum) * scale)

    positions: list[Position] = []
    for it in items:
        ticker = str(it["ticker"]).strip()
        amount = to_decimal(it.get("value", it.get("amount", it.get("weight"))), f"{ticker} 금액") * scale
        if ticker.upper() == "CASH":
            cash_value += amount
            continue
        code, market, currency = split_ticker(ticker)
        positions.append(
            Position(code=code, name=str(it.get("name") or code), market=market, currency=currency,
                     quantity=Decimal(0), price=Decimal(0), value_base=amount)
        )
    return Holdings(as_of=as_of or date.today().isoformat(), base_currency=base,
                    cash={base: cash_value} if cash_value else {}, positions=tuple(positions), source="yaml")
