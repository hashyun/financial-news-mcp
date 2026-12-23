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
    for heading in ("## 1. 현재 국면", "## 2. 국면을 만든 지표", "## 3. 목표 비중", "## 4. 헤지 신호", "## 5. 검증"):
        assert heading in text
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
