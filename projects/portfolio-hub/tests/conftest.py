"""테스트 공통 준비물. 여기서 만드는 데이터는 전부 합성(지어낸 값)이다."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"

# 합성 fixture: nhops 스키마 12 의 metadata / position_snapshots / positions 세 표의 열 구성을
# 옮겨 적은 것이다. 실제 원장에서 가져온 행은 없다.
NHOPS_V12_SCHEMA = """
CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE position_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    captured_at TEXT NOT NULL,
    env TEXT NOT NULL,
    account_masked TEXT NOT NULL,
    cash TEXT NOT NULL,
    nav TEXT NOT NULL,
    total_assets TEXT,
    total_purchase TEXT,
    total_evaluation TEXT,
    total_unrealized_pnl TEXT,
    usd_cash TEXT,
    fx_usd_krw TEXT,
    fx_source TEXT,
    fx_observed_at TEXT,
    usd_spendable TEXT
);
CREATE TABLE positions (
    snapshot_id INTEGER NOT NULL REFERENCES position_snapshots(id) ON DELETE CASCADE,
    code TEXT NOT NULL,
    name TEXT NOT NULL,
    quantity TEXT NOT NULL,
    available_quantity TEXT,
    average_price TEXT,
    current_price TEXT,
    cost_value TEXT,
    market_value TEXT,
    unrealized_pnl TEXT,
    weight TEXT,
    currency TEXT,
    local_price TEXT,
    local_value TEXT,
    PRIMARY KEY (snapshot_id, code)
);
"""

# 계좌번호처럼 보이게 지어낸 값. 어떤 출력에도 나오면 안 된다.
FAKE_ACCOUNT = "999-88-7776665"
FAKE_MASKED = "999-88-***6665"


def make_nhops_db(path: Path, *, version: str | None = "12", extra_sql: str = "") -> Path:
    """합성 nhops 원장. live 스냅샷 2개(옛것·새것)와 mock 스냅샷 1개(가장 최근)를 넣는다."""
    con = sqlite3.connect(path)
    con.executescript(NHOPS_V12_SCHEMA)
    if version is not None:
        con.execute("INSERT INTO metadata VALUES ('schema_version', ?)", (version,))
    snap = ("INSERT INTO position_snapshots(captured_at, env, account_masked, cash, nav, usd_cash, fx_usd_krw, "
            "fx_source, fx_observed_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)")
    con.execute(snap, ("2026-10-30T06:40:00+00:00", "live", FAKE_MASKED, "1000000", "5000000", None, None, None, None))
    con.execute(snap, ("2026-11-30T15:30:00+00:00", "live", FAKE_MASKED, "2500000.50", "21350000.50", "120.25",
                       "1400", "synthetic", "2026-11-30T15:00:00+00:00"))
    con.execute(snap, ("2026-12-05T01:00:00+00:00", "mock", FAKE_MASKED, "777", "777", None, None, None, None))
    pos = ("INSERT INTO positions(snapshot_id, code, name, quantity, current_price, market_value, currency, "
           "local_price, local_value) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)")
    con.execute(pos, (1, "000660", "옛 스냅샷 종목", "5", "100000", "500000", "KRW", None, None))
    con.execute(pos, (2, "005930", "합성종목A", "100", "70000", "7000000", "KRW", None, None))
    con.execute(pos, (2, "069500", "합성 ETF", "150", "40000", "6000000", "KRW", None, None))
    con.execute(pos, (2, "SPY", "합성 미국 ETF", "7", "840000", "5880000", "USD", "600", "4200"))
    con.execute(pos, (3, "111111", "모의 종목", "1", "1", "1", "KRW", None, None))
    if extra_sql:
        con.executescript(extra_sql)
    con.commit()
    con.close()
    return path


@pytest.fixture
def nhops_db(tmp_path: Path) -> Path:
    return make_nhops_db(tmp_path / "synthetic_nhops.sqlite3")


@pytest.fixture
def example_holdings():
    from portfolio_hub.model import load_holdings

    return load_holdings(EXAMPLES / "holdings.example.json")


@pytest.fixture
def example_mapping():
    from portfolio_hub.mapping import load_mapping

    return load_mapping(EXAMPLES / "tickers.example.yaml")


def project_json(project: str, **over) -> dict:
    base = {
        "schema": 1, "project": project, "as_of": "2026-11-30", "data_source": "yahoo",
        "headline": [f"{project} 첫 줄", f"{project} 둘째 줄"],
        "signals": {"국면": "goldilocks", "확률": {"성장": 0.62, "물가": 0.41}},
        "weights": {}, "warnings": [f"{project} 경고"], "report_path": "out/report.md",
    }
    base.update(over)
    return base


def write_json(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return path
