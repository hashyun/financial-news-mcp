"""메타데이터(출처·기준일), 사다리 표현, key-rate duration."""
import datetime as dt
from pathlib import Path

import numpy as np
import pytest
import yaml

from rates_barbell import bondmath as bm
from rates_barbell.cli import main
from rates_barbell.curve import NelsonSiegel, ladder_key_rate_durations
from rates_barbell.etf import NUMERIC_FIELDS, check_meta, instrument_from_meta, load_etf_meta
from rates_barbell.scenarios import scenario_pnl

LEGACY = Path(__file__).with_name("legacy_meta.yaml")
CURVE = NelsonSiegel(0.04, -0.01, 0.0, 2.0)


def _v2(tmp_path, **fields):
    entry = {"name": "T", "market": "KR", "tenor": {"value": 10.0, "source": "모형 가정: 테스트", "as_of": None},
             "ladder": {"maturities": [5.0, 10.0, 20.0], "weights": [1, 1, 1], "source": "모형 가정"},
             "duration": {"value": None, "source": "직접 확인 필요", "as_of": None},
             "expense": {"value": 0.001, "source": "운용사 상품 페이지", "as_of": "2026-01-10"}}
    entry.update(fields)
    p = tmp_path / "m.yaml"
    p.write_text(yaml.safe_dump({"schema": 2, "etfs": {"X": entry}}, allow_unicode=True), encoding="utf-8")
    return load_etf_meta(p)


def test_shipped_meta_has_no_invented_numbers():
    meta = load_etf_meta()
    assert len(meta) >= 7
    for tk, m in meta.items():
        for f in ("duration", "convexity", "ytm", "expense"):
            assert m[f] is None, (tk, f)
            assert "직접 확인 필요" in m["_fields"][f]["source"] and m["_fields"][f]["as_of"] is None
        assert m["tenor"] > 0 and m["ladder"] and sum(m["ladder"]["weights"]) == pytest.approx(1.0)
        assert "가정" in m["ladder"]["source"]
    chk = check_meta(meta)
    assert set(chk["field"]) == set(NUMERIC_FIELDS)
    assert (chk[chk["field"].isin(["duration", "convexity", "ytm", "expense"])]["status"] == "없음").all()
    assert (chk[chk["field"].isin(["tenor", "spread"])]["status"] == "가정").all()


def test_check_meta_statuses_and_legacy_format(tmp_path):
    meta = _v2(tmp_path)
    today = dt.date(2026, 2, 1)
    st = check_meta(meta, today=today, max_age_days=45).set_index("field")["status"]
    assert st["duration"] == "없음" and st["expense"] == "정상" and st["tenor"] == "가정"
    assert check_meta(meta, today=dt.date(2026, 6, 1), max_age_days=45).set_index("field").loc["expense", "status"] == "오래됨"
    assert check_meta(meta, today=today, max_age_days=10).set_index("field").loc["expense", "age_days"] == 22
    # v1 형식: 값은 읽히지만 출처·기준일이 없다
    legacy = load_etf_meta(LEGACY)
    assert legacy["148070"]["duration"] == 7.8 and legacy["148070"]["ladder"] is None
    st = check_meta(legacy, ["148070"]).set_index("field")["status"]
    assert st["duration"] == "기준일 없음" and st["convexity"] == "없음"


def test_duration_resolution_order(tmp_path):
    meta = _v2(tmp_path)
    lad = instrument_from_meta("X", meta, CURVE)
    assert "사다리" in lad.duration_source and lad.duration == pytest.approx(sum(w * d for _, w, d, _ in lad.rungs))
    emp = instrument_from_meta("X", meta, CURVE, empirical=9.0)
    assert emp.duration == pytest.approx(9.0) and "실증" in emp.duration_source
    assert instrument_from_meta("X", meta, CURVE, empirical=float("nan")).duration == pytest.approx(lad.duration)
    stated = _v2(tmp_path, duration={"value": 8.0, "source": "운용사", "as_of": "2026-01-10"},
                 convexity={"value": 120.0, "source": "운용사", "as_of": "2026-01-10"})
    i = instrument_from_meta("X", stated, CURVE, empirical=9.0)
    assert i.duration == pytest.approx(8.0) and i.duration_source == "공시값"
    assert i.convexity == pytest.approx(120.0) and i.convexity_source == "공시값"
    # 금리: 공시 ytm 이 없으면 stated 를 골라도 곡선 값을 쓰고 그렇게 적는다. 보수 없음 → 0
    j = instrument_from_meta("X", meta, CURVE, ytm_source="stated")
    assert "공시 ytm 없음" in j.ytm_source and j.ytm == pytest.approx(np.mean([CURVE(5.0), CURVE(10.0), CURVE(20.0)]))
    assert j.expense == pytest.approx(0.001)
    with pytest.raises(ValueError):
        instrument_from_meta("X", meta, None, ytm_source="stated")


def test_ladder_convexity_exceeds_single_bond_and_krd_sums(tmp_path):
    inst = instrument_from_meta("X", _v2(tmp_path), CURVE)
    single = bm.convexity_from_duration(inst.duration, inst.ytm)
    assert inst.convexity > single * 1.1  # 만기가 흩어진 만큼 컨벡시티가 크다
    keys = [2.0, 5.0, 10.0, 20.0, 30.0]
    krd = inst.key_rate_durations(keys)
    assert sum(krd.values()) == pytest.approx(inst.duration) and krd[2.0] == 0 and krd[30.0] == 0
    assert all(krd[k] > 0 for k in (5.0, 10.0, 20.0))
    # 구간 사이 만기는 이웃 key 에 선형 배분
    assert ladder_key_rate_durations([7.5], [1.0], [6.0], keys) == pytest.approx({2: 0, 5: 3.0, 10: 3.0, 20: 0, 30: 0})
    # 듀레이션을 지정하면 D 는 k 배, C 는 k^2 배
    m, w, D, C = bm.ladder_rungs([5, 10], [0.5, 0.5], CURVE)
    _, _, D2, C2 = bm.ladder_rungs([5, 10], [0.5, 0.5], CURVE, duration=2 * float(w @ D))
    np.testing.assert_allclose(D2, 2 * D)
    np.testing.assert_allclose(C2, 4 * C)


def test_curve_twist_matters_for_ladder_but_not_for_single_point(tmp_path):
    meta = _v2(tmp_path)
    lad = instrument_from_meta("X", meta, CURVE)
    twist = {5: -50, 10: 0, 20: 50}  # 대표 만기(10년)는 그대로, 양옆만 반대로
    p = scenario_pnl(lad, twist, 0.5, CURVE)
    base = scenario_pnl(lad, {10: 0}, 0.5, CURVE)["total"]
    by_hand = sum(-w * d * dy + 0.5 * w * c * dy * dy for (_, w, d, c), dy in zip(lad.rungs, (-0.005, 0.0, 0.005)))
    assert p["total"] - base == pytest.approx(by_hand) and abs(by_hand) > 0.005
    point = instrument_from_meta("X", {"X": {**meta["X"], "ladder": None, "duration": lad.duration}}, CURVE)
    assert scenario_pnl(point, twist, 0.5, CURVE)["duration"] == pytest.approx(0.0, abs=1e-12)
    # 평행 이동에서는 사다리와 한 점이 1차 항에서 같다
    par = {2: 100, 30: 100}
    assert scenario_pnl(lad, par, 0.5, CURVE)["duration"] == pytest.approx(scenario_pnl(point, par, 0.5, CURVE)["duration"])


def test_cli_check_meta(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["check-meta"]) == 0
    out = capsys.readouterr().out
    assert "없음 28" in out and "duration" in out and "직접 확인 필요" in out and "메타데이터 채우기" in out
    assert main(["check-meta", "--strict"]) == 1
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"etf_meta: '{LEGACY}'\n", encoding="utf-8")
    assert main(["check-meta", "--config", str(cfg), "--strict"]) == 1  # 기준일 없음
    assert "기준일 없음" in capsys.readouterr().out
