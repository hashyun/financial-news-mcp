from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest
import yaml

from conftest import EXAMPLES
from portfolio_hub.cli import main
from portfolio_hub.exporters import EXPORTERS
from portfolio_hub.mapping import Mapping, load_mapping
from portfolio_hub.model import HoldingsError, Position
from portfolio_hub.projects import PROJECTS


def _load(export, holdings) -> dict:
    text = export.text(holdings)
    assert text.startswith("# portfolio-hub")
    return yaml.safe_load(text)


def test_ticker_convention(example_mapping):
    def pos(code, market, ccy="KRW"):
        return Position(code, code, market, ccy, Decimal(1), Decimal(1), Decimal(1))

    assert example_mapping.yahoo(pos("005930", "KRX")) == "005930.KS"
    assert example_mapping.yahoo(pos("247540", "KRX")) == "247540.KQ"      # 매핑의 kosdaq 목록
    assert Mapping().yahoo(pos("091990", "KOSDAQ")) == "091990.KQ"         # market 값
    assert example_mapping.yahoo(pos("SPY", "US", "USD")) == "SPY"
    assert example_mapping.yahoo(pos("BRK.B", "US", "USD")) == "BRK-B"     # 직접 지정


def test_risk_attribution(example_holdings, example_mapping):
    data = _load(EXPORTERS["risk-attribution"](example_holdings, example_mapping), example_holdings)
    assert set(data) == {"currency", "holdings", "portfolio_value"}
    rows = data["holdings"]
    assert [r["ticker"] for r in rows] == ["069500.KS", "005930.KS", "247540.KQ", "148070.KS", "SPY", "GLD", "CASH"]
    assert all({"ticker", "name", "weight"} <= set(r) for r in rows)
    assert all("quantity" not in r for r in rows)          # weight 와 quantity 를 섞지 않는다
    assert rows[1]["sector"] == "IT" and "sector" not in rows[-1]
    assert sum(r["weight"] for r in rows) == pytest.approx(1.0, abs=1e-9)
    assert data["portfolio_value"] == 42400000 and data["currency"] == "KRW"
    assert rows[0]["weight"] == pytest.approx(12000000 / 42400000, abs=1e-6)


def test_vol_target(example_holdings, example_mapping):
    data = _load(EXPORTERS["vol-target"](example_holdings, example_mapping), example_holdings)
    assert set(data) == {"cash", "holdings"} and data["cash"] == 3700000
    assert all(set(r) == {"ticker", "name", "asset_class", "value"} for r in data["holdings"])
    assert {r["ticker"]: r["asset_class"] for r in data["holdings"]}["148070.KS"] == "bond"
    assert sum(r["value"] for r in data["holdings"]) + data["cash"] == 42400000


def test_rates_barbell(example_holdings, example_mapping):
    export = EXPORTERS["rates-barbell"](example_holdings, example_mapping)
    data = _load(export, example_holdings)
    assert set(data) == {"equity"} and set(data["equity"]) == {"holdings"}
    rows = data["equity"]["holdings"]
    assert all(set(r) == {"ticker", "name", "amount"} for r in rows)
    assert [r["ticker"] for r in rows] == ["069500.KS", "005930.KS", "247540.KQ", "SPY"]   # 채권·금은 뺀다
    assert any("148070(bond)" in n for n in export.notes)


def test_tail_risk(example_holdings, example_mapping):
    data = _load(EXPORTERS["tail-risk-allocation"](example_holdings, example_mapping), example_holdings)
    assert set(data) == {"base_currency", "holdings"} and data["base_currency"] == "KRW"
    rows = data["holdings"]
    assert all({"name", "ticker", "value"} <= set(r) <= {"name", "ticker", "value", "demo_asset"} for r in rows)
    assert rows[-1] == {"name": "현금", "ticker": "CASH", "value": 3700000}
    assert rows[0]["demo_asset"] == "KR_EQ" and all(r["value"] > 0 for r in rows)
    assert len({r["name"] for r in rows}) == len(rows)


def test_macro_regime_taa(example_holdings, example_mapping):
    export = EXPORTERS["macro-regime-taa"](example_holdings, example_mapping)
    data = _load(export, example_holdings)
    assert set(data) == {"portfolio"} and set(data["portfolio"]) == {"current_weights"}
    w = data["portfolio"]["current_weights"]
    assert set(w) == {"069500.KS", "IEF", "SPY", "GLD", "BIL"}
    assert abs(sum(w.values()) - 1.0) < 1e-9            # 그 프로젝트는 합 1 을 1e-4 안에서 요구한다
    assert w["069500.KS"] == pytest.approx(22000000 / 42400000, abs=1e-6)
    assert w["BIL"] == pytest.approx(3700000 / 42400000, abs=1e-6)
    assert not export.notes


def test_macro_regime_taa_unmapped_is_reported(example_holdings):
    partial = Mapping(meta={"SPY": {"taa_ticker": "SPY"}})
    export = EXPORTERS["macro-regime-taa"](example_holdings, partial)
    w = export.data["portfolio"]["current_weights"]
    assert set(w) == {"SPY", "BIL"} and abs(sum(w.values()) - 1.0) < 1e-9
    assert "71.5%" in export.notes[0] and "005930" in export.notes[0]
    assert "# 주의:" in export.text(example_holdings)
    with pytest.raises(HoldingsError, match="taa_ticker"):
        EXPORTERS["macro-regime-taa"](example_holdings, Mapping())


def test_without_mapping_defaults(example_holdings):
    for name in ("risk-attribution", "vol-target", "rates-barbell", "tail-risk-allocation"):
        export = EXPORTERS[name](example_holdings, Mapping())
        assert yaml.safe_load(export.text(example_holdings))
        assert bool(export.notes) == (name != "rates-barbell")   # 빠진 메타데이터는 주석으로 알린다


def test_mapping_rejects_unknown_keys(tmp_path: Path):
    f = tmp_path / "m.yaml"
    f.write_text("meta:\n  '005930': {sektor: IT}\n", encoding="utf-8")
    with pytest.raises(HoldingsError, match="sektor"):
        load_mapping(f)
    f.write_text("meta:\n  '005930': {asset_class: stonk}\n", encoding="utf-8")
    with pytest.raises(HoldingsError, match="asset_class"):
        load_mapping(f)


def _root(tmp_path: Path) -> Path:
    root = tmp_path / "projects"
    for spec in PROJECTS:
        (root / spec.name).mkdir(parents=True)
    return root


def test_cli_export_writes_all_five_and_never_overwrites_silently(tmp_path: Path, capsys):
    root = _root(tmp_path)
    args = ["export", "--holdings", str(EXAMPLES / "holdings.example.json"),
            "--mapping", str(EXAMPLES / "tickers.example.yaml"), "--projects-root", str(root)]
    assert main(args) == 0
    files = {s.name: root / s.name / "portfolio.local.yaml" for s in PROJECTS}
    assert all(f.is_file() for f in files.values())
    assert "holdings" in yaml.safe_load(files["vol-target"].read_text(encoding="utf-8"))

    files["vol-target"].write_text("settings: {target_vol: 0.08}\n", encoding="utf-8")   # 사용자가 손댄 파일
    assert main(args) == 1
    assert "이미 있는 파일" in capsys.readouterr().err
    assert files["vol-target"].read_text(encoding="utf-8") == "settings: {target_vol: 0.08}\n"

    assert main(args + ["--force"]) == 0
    backups = list((root / "vol-target").glob("portfolio.local.yaml.bak.*"))
    assert len(backups) == 1 and backups[0].read_text(encoding="utf-8") == "settings: {target_vol: 0.08}\n"
    assert "holdings" in yaml.safe_load(files["vol-target"].read_text(encoding="utf-8"))


def test_cli_export_only_and_partial_failure(tmp_path: Path, capsys):
    root = _root(tmp_path)
    base = ["export", "--holdings", str(EXAMPLES / "holdings.example.json"), "--projects-root", str(root)]
    assert main(base + ["--only", "vol-target"]) == 0
    assert [p.parent.name for p in root.glob("*/portfolio.local.yaml")] == ["vol-target"]
    assert main(base + ["--force"]) == 1          # 매핑이 없으면 macro-regime-taa 만 건너뛴다
    assert "[macro-regime-taa] 건너뜀" in capsys.readouterr().err
    assert len(list(root.glob("*/portfolio.local.yaml"))) == 4
    assert main(base + ["--only", "nope"]) == 2
