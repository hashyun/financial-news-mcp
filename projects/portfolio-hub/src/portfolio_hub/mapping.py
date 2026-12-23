"""종목 코드 → 각 프로젝트의 티커 표기, 그리고 사용자가 적는 종목 메타데이터.

매핑 파일(선택, YAML):
    kosdaq: ["247540"]                 # .KQ 를 붙일 코드
    tickers: {"BRK.B": "BRK-B"}        # 코드 → Yahoo 티커 직접 지정 (가장 우선)
    defaults: {asset_class: equity}
    taa: {cash_ticker: BIL}
    meta:
      "005930": {sector: IT, asset_class: equity, demo_asset: KR_STOCK, taa_ticker: "069500.KS"}
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .model import HoldingsError, Position

ASSET_CLASSES = ("equity", "bond", "tips", "gold", "commodity", "cash", "alt")
META_KEYS = ("sector", "asset_class", "demo_asset", "taa_ticker")


@dataclass(frozen=True)
class Mapping:
    kosdaq: frozenset[str] = frozenset()
    tickers: dict[str, str] = field(default_factory=dict)
    meta: dict[str, dict[str, str]] = field(default_factory=dict)
    default_asset_class: str = "equity"
    taa_cash_ticker: str = "BIL"

    def yahoo(self, p: Position) -> str:
        """Yahoo 표기 티커. 한국 종목은 .KS, 코스닥(매핑 또는 market=KOSDAQ)은 .KQ, 미국은 그대로."""
        if p.code in self.tickers:
            return self.tickers[p.code]
        if p.market == "KOSDAQ" or p.code in self.kosdaq:
            return f"{p.code}.KQ"
        if p.market == "KRX":
            return f"{p.code}.KS"
        return p.code

    def get(self, p: Position, key: str) -> str | None:
        return self.meta.get(p.code, {}).get(key)

    def asset_class(self, p: Position) -> str:
        return self.get(p, "asset_class") or self.default_asset_class


def load_mapping(path: str | Path | None) -> Mapping:
    if path is None:
        return Mapping()
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except FileNotFoundError as exc:
        raise HoldingsError(f"매핑 파일이 없다: {path}") from exc
    except yaml.YAMLError as exc:
        raise HoldingsError(f"매핑 파일을 읽지 못했다: {exc}") from exc
    if not isinstance(raw, dict):
        raise HoldingsError("매핑 파일 최상위는 맵이어야 한다")
    unknown = sorted(set(raw) - {"kosdaq", "tickers", "meta", "defaults", "taa"})
    if unknown:
        raise HoldingsError(f"매핑 파일에 모르는 키가 있다: {unknown}")
    meta: dict[str, dict[str, str]] = {}
    for code, item in (raw.get("meta") or {}).items():
        if not isinstance(item, dict):
            raise HoldingsError(f"meta[{code}] 는 맵이어야 한다")
        bad = sorted(set(item) - set(META_KEYS))
        if bad:
            raise HoldingsError(f"meta[{code}] 에 모르는 키가 있다: {bad} (가능: {list(META_KEYS)})")
        meta[str(code)] = {str(k): str(v) for k, v in item.items()}
        _check_class(meta[str(code)].get("asset_class"), f"meta[{code}].asset_class")
    defaults: dict[str, Any] = raw.get("defaults") or {}
    default_class = str(defaults.get("asset_class", "equity"))
    _check_class(default_class, "defaults.asset_class")
    return Mapping(
        kosdaq=frozenset(str(c) for c in (raw.get("kosdaq") or [])),
        tickers={str(k): str(v) for k, v in (raw.get("tickers") or {}).items()},
        meta=meta,
        default_asset_class=default_class,
        taa_cash_ticker=str((raw.get("taa") or {}).get("cash_ticker", "BIL")),
    )


def _check_class(value: str | None, what: str) -> None:
    if value is not None and value not in ASSET_CLASSES:
        raise HoldingsError(f"{what} 는 {ASSET_CLASSES} 중 하나여야 한다 ({value!r})")
