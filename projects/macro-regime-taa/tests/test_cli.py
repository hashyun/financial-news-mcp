import os
import subprocess
import sys
from pathlib import Path

import pytest

from macro_regime_taa.cli import main
from macro_regime_taa.report import DISCLAIMER, build_snapshot, render_markdown

ROOT = Path(__file__).resolve().parents[1]


def test_report_demo_prints_summary_and_writes_markdown(tmp_path, capsys):
    assert main(["report", "--demo", "--out-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    for token in ("기준일 2026-11-30", "[국면]", "[지표]", "[비중]", "[헤지]", "[검증]", "합성 데이터", DISCLAIMER):
        assert token in out
    assert "P(성장 상승)" in out and ("헤지 ON" in out or "헤지 OFF" in out)

    files = list(tmp_path.glob("*.md"))
    assert [f.name for f in files] == ["macro_regime_taa_2026-11-30_demo.md"]
    text = files[0].read_text(encoding="utf-8")
    for heading in ("## 1. 현재 국면", "## 2. 방향", "## 3. 통계 모형 교차 확인", "## 4. 국면을 만든 지표",
                    "## 5. 목표 비중", "## 6. 헤지 신호", "## 7. 검증", "### 국면 확률 보정 점검",
                    "### 어떤 지표가 앞서는가"):
        assert heading in text
    for token in ("[요약]", "[방향]", "[모형 교차 확인]", "위험 예산"):
        assert token in out
    assert text.count(DISCLAIMER) == 2
    assert "SPY" in text and "069500.KS" in text and "이번 달 목표" in text and "전월 목표" in text


def test_report_is_deterministic(tmp_path, capsys):
    main(["report", "--demo", "--out-dir", str(tmp_path / "a")])
    main(["report", "--demo", "--out-dir", str(tmp_path / "b")])
    capsys.readouterr()
    name = "macro_regime_taa_2026-11-30_demo.md"
    assert (tmp_path / "a" / name).read_text(encoding="utf-8") == (tmp_path / "b" / name).read_text(encoding="utf-8")


def test_as_of_and_no_validation_options(tmp_path, capsys):
    assert main(["report", "--demo", "--as-of", "2020-03-15", "--no-validation", "--out-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "기준일 2020-02-29" in out  # 3월 15일 시점에 끝난 마지막 달
    assert "[검증]" not in out
    assert (tmp_path / "macro_regime_taa_2020-02-29_demo.md").exists()


def test_local_config_with_current_weights(tmp_path, capsys):
    cfg = tmp_path / "mine.local.yaml"
    cfg.write_text(
        "portfolio:\n  current_weights: {SPY: 0.5, 069500.KS: 0.3, BIL: 0.2}\ntaa:\n  turnover_band: 0.03\n",
        encoding="utf-8",
    )
    assert main(["report", "--demo", "--config", str(cfg), "--out-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "현재 보유 (설정 파일)" in out
    assert "밴드 3.0%" in out and "리밸런싱" in out


def test_snapshot_weights_and_probabilities_are_coherent(data, signals, cfg):
    snap = build_snapshot(data, signals, cfg)
    assert snap.weights["target"].sum() == pytest.approx(1.0)
    assert snap.weights["compare"].sum() == pytest.approx(1.0)
    assert snap.probs[["goldilocks", "reflation", "stagflation", "deflation"]].sum() == pytest.approx(1.0)
    assert snap.regime == signals.regime.label.loc[data.as_of]
    assert snap.rebalance == (snap.turnover >= cfg.taa.turnover_band) or snap.rebalance
    assert len(snap.hedge_reasons) == 4
    assert DISCLAIMER in render_markdown(snap)


def test_bad_config_returns_error_code(tmp_path, capsys):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("taa:\n  no_such_key: 1\n", encoding="utf-8")
    assert main(["report", "--demo", "--config", str(cfg), "--out-dir", str(tmp_path)]) == 1
    assert "알 수 없는 키" in capsys.readouterr().err


def test_too_little_history_is_reported_not_crashed(tmp_path, capsys):
    assert main(["report", "--demo", "--as-of", "2004-06-30", "--out-dir", str(tmp_path)]) == 1
    assert "이력이 부족" in capsys.readouterr().err


def test_module_entry_point(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, "-m", "macro_regime_taa", "report", "--demo", "--out-dir", str(tmp_path)],
        capture_output=True, text=True, env=env, cwd=tmp_path, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert DISCLAIMER in proc.stdout
    assert (tmp_path / "macro_regime_taa_2026-11-30_demo.md").exists()


# --------------------------------------------------------------------------- v2: --json, --cash, seeds


def _demo_json(tmp_path, *extra):
    import json

    path = tmp_path / "latest.json"
    assert main(["report", "--demo", "--out-dir", str(tmp_path), "--json", str(path), *extra]) == 0
    return json.loads(path.read_text(encoding="utf-8")), path


def test_json_follows_the_repo_convention(tmp_path, capsys):
    payload, path = _demo_json(tmp_path)
    out = capsys.readouterr().out
    assert f"JSON: {path}" in out
    assert list(payload) == ["schema", "project", "as_of", "data_source", "headline", "signals", "weights", "warnings",
                             "report_path"]
    assert payload["schema"] == 1 and payload["project"] == "macro-regime-taa"
    assert payload["as_of"] == "2026-11-30" and payload["data_source"] == "synthetic"
    assert payload["report_path"].endswith("macro_regime_taa_2026-11-30_demo.md")
    assert sum(payload["weights"].values()) == pytest.approx(1.0, abs=1e-5)
    assert set(payload["weights"]) == {"SPY", "EFA", "EEM", "069500.KS", "IEF", "TLT", "TIP", "GLD", "DBC", "BIL"}
    assert any("합성 데이터" in w for w in payload["warnings"]) and DISCLAIMER in payload["warnings"]
    assert "NaN" not in path.read_text(encoding="utf-8")


def test_json_headline_is_three_phone_lines(tmp_path, capsys):
    payload, _ = _demo_json(tmp_path)
    capsys.readouterr()
    head = payload["headline"]
    assert len(head) == 3 and all(isinstance(line, str) and "\n" not in line for line in head)
    assert head[0].startswith("국면") and ("성장" in head[0] and "물가" in head[0])  # 국면 + 방향
    assert head[1].startswith("비중")  # 가장 큰 비중 변화
    assert "헤지" in head[2] and ("ON" in head[2] or "OFF" in head[2])  # 헤지 상태
    assert max(len(line) for line in head) < 110


def test_json_signals_cover_every_block(tmp_path, capsys):
    payload, _ = _demo_json(tmp_path)
    capsys.readouterr()
    s = payload["signals"]
    assert set(s) >= {"regime", "direction", "model_check", "risk_budget", "rebalance", "hedge", "validation"}
    assert sum(s["regime"]["quadrant_probs"].values()) == pytest.approx(1.0, abs=1e-5)
    assert s["direction"]["growth"]["label"] in ("up", "down", "flat", "turning_up", "turning_down")
    assert len(s["direction"]["leaders"]) >= 4
    assert s["model_check"]["available"] and sum(s["model_check"]["hmm_forecast_probs"].values()) == pytest.approx(1.0, abs=1e-5)
    assert 0.5 <= s["model_check"]["tilt_scale"] <= 1.0
    assert s["risk_budget"]["method"] == "risk_budget" and 0.6 <= s["risk_budget"]["risk_scale"] <= 1.0
    assert s["rebalance"]["action"] in ("rebalance", "hold")
    assert sum(s["rebalance"]["weights_after_trade"].values()) == pytest.approx(1.0, abs=1e-5)
    assert s["hedge"]["on"] in (True, False) and s["hedge"]["portfolio_beta"] is None  # 보유 내역 없이 실행
    assert set(s["hedge"]["conditions"]) == {"trend", "drawdown", "growth"}
    assert len(s["validation"]["calibration"]) == 4


def test_json_without_validation_and_is_deterministic(tmp_path, capsys):
    a, _ = _demo_json(tmp_path / "a", "--no-validation")
    b, _ = _demo_json(tmp_path / "b", "--no-validation")
    capsys.readouterr()
    assert "validation" not in a["signals"]
    a.pop("report_path"), b.pop("report_path")
    assert a == b


def test_cash_option_switches_the_cash_asset(tmp_path, capsys):
    payload, _ = _demo_json(tmp_path, "--cash", "153130.KS", "--no-validation")
    out = capsys.readouterr().out
    assert "153130.KS" in payload["weights"] and "BIL" not in payload["weights"]
    assert "현금 153130.KS" in out
    assert not any("달러 자산" in w for w in payload["warnings"])  # 원화 현금이면 환위험 경고가 없다
    usd, _ = _demo_json(tmp_path / "usd", "--no-validation")
    capsys.readouterr()
    assert any("달러 자산" in w for w in usd["warnings"])
    assert main(["report", "--demo", "--cash", "QQQ", "--out-dir", str(tmp_path)]) == 1
    assert "role=cash" in capsys.readouterr().err


def test_stacked_method_still_reports(tmp_path, capsys):
    cfg = tmp_path / "v1.local.yaml"
    cfg.write_text("taa:\n  method: stacked\n  trade_fraction: 1.0\n", encoding="utf-8")
    assert main(["report", "--demo", "--config", str(cfg), "--out-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "카나리아:" in out and "위험 예산:" not in out
    assert "3. + 추세 필터" in (tmp_path / "macro_regime_taa_2026-11-30_demo.md").read_text(encoding="utf-8")


def test_seeds_command_prints_both_methods(monkeypatch, capsys):
    import macro_regime_taa.seeds as seeds

    monkeypatch.setattr(seeds, "REPORT_SEEDS", (101, 102))
    assert main(["seeds", "--set", "report"]) == 0
    out = capsys.readouterr().out
    assert "v1 방식 (stacked)" in out and "v2 방식 (risk_budget)" in out
    assert out.count("시드 2개") == 2 and "현금 비중" in out and "회전율" in out


def test_ecos_items_without_key_is_a_clean_error(monkeypatch, capsys):
    monkeypatch.delenv("ECOS_API_KEY", raising=False)
    assert main(["ecos-items", "721Y001"]) == 1
    assert "ECOS_API_KEY" in capsys.readouterr().err


def test_report_works_with_the_model_switched_off(tmp_path, capsys):
    cfg = tmp_path / "nomodel.local.yaml"
    cfg.write_text("model:\n  enabled: false\n", encoding="utf-8")
    payload, _ = _demo_json(tmp_path, "--config", str(cfg))
    out = capsys.readouterr().out
    assert "HMM 미산출" in out
    assert payload["signals"]["model_check"] == {"available": False}
    assert "HMM" not in payload["headline"][0] and len(payload["headline"]) == 3
    assert len(payload["signals"]["validation"]["calibration"]) == 2  # 규칙 기반만
