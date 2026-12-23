from __future__ import annotations

import hashlib
import json
import sqlite3
from decimal import Decimal
from pathlib import Path

import pytest

from conftest import EXAMPLES, FAKE_ACCOUNT, FAKE_MASKED, make_nhops_db
from portfolio_hub import importers
from portfolio_hub.cli import main
from portfolio_hub.model import HoldingsError, dump_holdings, holdings_from_json, load_holdings, looks_like_account


def test_nhops_reads_latest_live_snapshot(nhops_db: Path):
    h = importers.import_nhops(nhops_db)
    assert h.source == "nhops-sqlite" and h.base_currency == "KRW"
    assert h.as_of == "2026-12-01"          # 2026-11-30 15:30 UTC = 12-01 00:30 KST
    assert [p.code for p in h.positions] == ["005930", "069500", "SPY"]
    assert h.cash == {"KRW": Decimal("2500000.50"), "USD": Decimal("120.25")}
    assert h.fx == {"USD": Decimal("1400")}
    spy = h.positions[2]
    assert (spy.market, spy.currency, spy.price, spy.value_base) == ("US", "USD", Decimal("600"), Decimal("5880000"))
    assert h.positions[0].price == Decimal("70000")
    assert h.total_base() == Decimal("7000000") + 6000000 + 5880000 + Decimal("2500000.50") + Decimal("120.25") * 1400


def test_nhops_mock_env_is_separate(nhops_db: Path):
    assert [p.code for p in importers.import_nhops(nhops_db, env="mock").positions] == ["111111"]


def test_nhops_does_not_modify_database(nhops_db: Path):
    before = hashlib.sha256(nhops_db.read_bytes()).hexdigest()
    importers.import_nhops(nhops_db)
    assert hashlib.sha256(nhops_db.read_bytes()).hexdigest() == before
    assert not list(nhops_db.parent.glob("*-journal")) and not list(nhops_db.parent.glob("*-wal"))


def test_readonly_uri_refuses_writable_uri(nhops_db: Path):
    assert importers.readonly_uri(nhops_db).endswith("?mode=ro")
    with pytest.raises(HoldingsError, match="mode=ro"):
        importers.import_nhops(f"file:{nhops_db}?mode=rwc")
    with pytest.raises(HoldingsError, match="mode=ro"):
        importers.import_nhops(f"file:{nhops_db}")
    con = sqlite3.connect(importers.readonly_uri(nhops_db), uri=True)
    with pytest.raises(sqlite3.OperationalError):
        con.execute("DELETE FROM positions")
    con.close()


def test_nhops_missing_file_is_not_created(tmp_path: Path):
    with pytest.raises(HoldingsError, match="없다"):
        importers.import_nhops(tmp_path / "nope.sqlite3")
    assert not (tmp_path / "nope.sqlite3").exists()


@pytest.mark.parametrize("version", ["11", "13", None])
def test_nhops_other_schema_version_fails(tmp_path: Path, version):
    db = make_nhops_db(tmp_path / "v.sqlite3", version=version)
    with pytest.raises(HoldingsError, match="지원하지 않는다"):
        importers.import_nhops(db)


@pytest.mark.parametrize("sql,word", [
    ("ALTER TABLE positions ADD COLUMN surprise TEXT;", "surprise"),
    ("ALTER TABLE position_snapshots ADD COLUMN new_thing TEXT;", "new_thing"),
    ("ALTER TABLE positions DROP COLUMN local_value;", "local_value"),
])
def test_nhops_unexpected_columns_fail(tmp_path: Path, sql, word):
    db = make_nhops_db(tmp_path / "c.sqlite3", extra_sql=sql)
    with pytest.raises(HoldingsError, match=word):
        importers.import_nhops(db)


def test_nhops_missing_value_is_not_invented(tmp_path: Path):
    db = make_nhops_db(tmp_path / "m.sqlite3", extra_sql="UPDATE positions SET market_value = NULL WHERE code = '005930';")
    with pytest.raises(HoldingsError, match="market_value"):
        importers.import_nhops(db)
    db = make_nhops_db(tmp_path / "f.sqlite3", extra_sql="UPDATE position_snapshots SET fx_usd_krw = NULL;")
    with pytest.raises(HoldingsError, match="환율"):
        importers.import_nhops(db)


def test_nhops_not_a_ledger(tmp_path: Path):
    other = tmp_path / "other.sqlite3"
    sqlite3.connect(other).execute("CREATE TABLE t(x)").connection.close()
    with pytest.raises(HoldingsError, match="스키마 버전"):
        importers.import_nhops(other)


# ---- 계좌 식별자 ----

def test_account_identifiers_never_reach_output(nhops_db: Path, tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["import-nhops", "--db", str(nhops_db)]) == 0
    text = (tmp_path / "holdings.local.json").read_text(encoding="utf-8")
    printed = capsys.readouterr()
    for blob in (text, printed.out, printed.err):
        assert FAKE_MASKED not in blob and "6665" not in blob and "account" not in blob.lower()
    assert set(json.loads(text)) == {"schema", "as_of", "base_currency", "cash", "positions", "source", "fx"}


def test_csv_account_column_is_dropped(tmp_path: Path):
    src = tmp_path / "broker.csv"
    src.write_text(
        "계좌번호,account_no,code,name,quantity,price,currency,memo\n"
        f"{FAKE_ACCOUNT},{FAKE_ACCOUNT},005930,합성종목A,10,70000,KRW,{FAKE_ACCOUNT}\n",
        encoding="utf-8",
    )
    out = dump_holdings(importers.import_csv(src, as_of="2026-11-30"))
    assert FAKE_ACCOUNT not in out and "7776665" not in out and "account" not in out and "계좌" not in out
    assert set(json.loads(out)["positions"][0]) == {"code", "name", "market", "currency", "quantity", "price", "value_base"}


def test_json_unknown_account_field_is_dropped():
    raw = json.loads((EXAMPLES / "holdings.example.json").read_text(encoding="utf-8"))
    raw["account_no"] = FAKE_ACCOUNT
    raw["positions"][0]["act_no"] = FAKE_ACCOUNT
    out = dump_holdings(holdings_from_json(raw))
    assert FAKE_ACCOUNT not in out and "act_no" not in out and "account" not in out


def test_account_like_value_in_name_or_source_is_refused(tmp_path: Path):
    raw = json.loads((EXAMPLES / "holdings.example.json").read_text(encoding="utf-8"))
    raw["positions"][0]["name"] = f"종목 {FAKE_ACCOUNT}"
    with pytest.raises(HoldingsError, match="계좌번호처럼") as err:
        holdings_from_json(raw)
    assert FAKE_ACCOUNT not in str(err.value)
    raw = json.loads((EXAMPLES / "holdings.example.json").read_text(encoding="utf-8"))
    raw["source"] = f"nh {FAKE_ACCOUNT}"
    with pytest.raises(HoldingsError, match="source") as err:
        holdings_from_json(raw)
    assert FAKE_ACCOUNT not in str(err.value)
    assert looks_like_account("12345678") and looks_like_account("123-45-678901")
    assert not looks_like_account("005930") and not looks_like_account("KODEX 200") and not looks_like_account("3-5년")


# ---- CSV / YAML ----

def test_csv_example(tmp_path: Path):
    h = importers.import_csv(EXAMPLES / "holdings.example.csv", as_of="2026-11-30", fx={"USD": "1400"}, cash={"USD": "50"})
    assert [p.code for p in h.positions] == ["069500", "005930", "247540", "SPY"]
    assert h.cash == {"KRW": Decimal("3000000"), "USD": Decimal("50")}
    assert h.positions[3].value_base == Decimal("8400000") and h.positions[3].market == "US"
    assert h.source == "csv"


def test_csv_errors(tmp_path: Path):
    with pytest.raises(HoldingsError, match="환율"):
        importers.import_csv(EXAMPLES / "holdings.example.csv")
    bad = tmp_path / "bad.csv"
    bad.write_text("code,name\n005930,x\n", encoding="utf-8")
    with pytest.raises(HoldingsError, match="필요한 열"):
        importers.import_csv(bad)
    bad.write_text("code,name,quantity,price\n005930,x,열개,70000\n", encoding="utf-8")
    with pytest.raises(HoldingsError, match="숫자가 아니다"):
        importers.import_csv(bad)
    bad.write_text("code,name,quantity,price\n005930,x,-3,70000\n", encoding="utf-8")
    with pytest.raises(HoldingsError, match="음수"):
        importers.import_csv(bad)


def test_csv_bom_and_thousands(tmp_path: Path):
    src = tmp_path / "b.csv"
    src.write_text('\ufeffCode,Name,Quantity,Price\n005930,가,"1,000","70,000"\n', encoding="utf-8")
    h = importers.import_csv(src, as_of="2026-11-30")
    assert h.positions[0].value_base == Decimal("70000000")


def test_yaml_value_style(tmp_path: Path):
    src = tmp_path / "p.yaml"
    src.write_text(
        "base_currency: KRW\nholdings:\n"
        "  - {name: A, ticker: 069500.KS, value: 14000000}\n"
        "  - {name: B, ticker: 247540.KQ, value: 1000000}\n"
        "  - {name: C, ticker: NVDA, value: 2000000}\n"
        "  - {name: 현금, ticker: CASH, value: 3000000}\n", encoding="utf-8")
    h = importers.import_yaml(src, as_of="2026-11-30")
    assert [(p.code, p.market, p.currency) for p in h.positions] == [
        ("069500", "KRX", "KRW"), ("247540", "KOSDAQ", "KRW"), ("NVDA", "US", "USD")]
    assert h.cash == {"KRW": Decimal("3000000")} and h.total_base() == Decimal("20000000")


def test_yaml_weight_style_needs_total(tmp_path: Path):
    src = tmp_path / "w.yaml"
    src.write_text("holdings:\n  - {ticker: 005930.KS, weight: 0.6}\n  - {ticker: TLT, weight: 0.3}\n", encoding="utf-8")
    with pytest.raises(HoldingsError, match="총액"):
        importers.import_yaml(src)
    h = importers.import_yaml(src, as_of="2026-11-30", total="10000000")
    assert h.positions[0].value_base == Decimal("6000000") and h.cash == {"KRW": Decimal("1000000.0")}


def test_yaml_equity_holdings_amount_and_quantity_refusal(tmp_path: Path):
    src = tmp_path / "r.yaml"
    src.write_text("equity:\n  holdings:\n    - {ticker: 005930.KS, name: A, amount: 30000000}\n", encoding="utf-8")
    assert importers.import_yaml(src, as_of="2026-11-30").positions[0].value_base == Decimal("30000000")
    src.write_text("holdings:\n  - {ticker: 005930.KS, quantity: 3}\n", encoding="utf-8")
    with pytest.raises(HoldingsError, match="수량만"):
        importers.import_yaml(src)


# ---- 중립 형식 / CLI ----

def test_roundtrip_and_fx_required(example_holdings, tmp_path: Path):
    again = holdings_from_json(json.loads(dump_holdings(example_holdings)))
    assert again == example_holdings
    assert example_holdings.cash_base() == Decimal("3700000")
    raw = example_holdings.to_json()
    del raw["fx"]
    with pytest.raises(HoldingsError, match="환율"):
        holdings_from_json(raw).cash_base()


def test_cli_refuses_overwrite_then_backs_up(nhops_db: Path, tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["import-nhops", "--db", str(nhops_db)]) == 0
    first = (tmp_path / "holdings.local.json").read_text(encoding="utf-8")
    assert main(["import-csv", str(EXAMPLES / "holdings.example.csv"), "--fx", "USD=1400", "--as-of", "2026-11-30"]) == 2
    assert "이미 있는 파일" in capsys.readouterr().err
    assert (tmp_path / "holdings.local.json").read_text(encoding="utf-8") == first
    assert main(["import-csv", str(EXAMPLES / "holdings.example.csv"), "--fx", "USD=1400", "--as-of", "2026-11-30", "--force"]) == 0
    backups = list(tmp_path.glob("holdings.local.json.bak.*"))
    assert len(backups) == 1 and backups[0].read_text(encoding="utf-8") == first
    assert load_holdings(tmp_path / "holdings.local.json").source == "csv"


def test_cli_schema_error_message_is_korean(tmp_path: Path, capsys):
    db = make_nhops_db(tmp_path / "old.sqlite3", version="9")
    assert main(["import-nhops", "--db", str(db), "--out", str(tmp_path / "h.json")]) == 2
    err = capsys.readouterr().err
    assert "nhops 스키마 버전 '9' 은 지원하지 않는다" in err and not (tmp_path / "h.json").exists()
