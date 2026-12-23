"""리포트 조립(v2), --json 출력, v1 형식 설정·메타데이터 호환, ECOS 코드 점검."""
import json
from pathlib import Path

import numpy as np
import pytest

from rates_barbell import data
from rates_barbell import simulate as sim
from rates_barbell.cli import main
from rates_barbell.report import DISCLAIMER, build_report, headline, load_config, render_markdown, to_json_dict

LEGACY = Path(__file__).with_name("legacy_meta.yaml")
FAST = {"n_paths": 1500}


@pytest.fixture(scope="module")
def demo():
    cfg = load_config()
    cfg["simulation"] = {**cfg["simulation"], **FAST}
    return build_report(cfg, demo=True)


def test_demo_mix_respects_both_limits_and_numbers_agree(demo):
    r, m = demo, demo.mix
    assert m.feasible and m.usage <= 1.0
    assert m.worst_loss >= -r.loss_limit
    for name in r.sim_info["constraint"]:
        assert m.risk[name]["es"] <= r.es_limit + 1e-12
    assert set(m.risk) == {sim.POOLED, sim.HEDGE, sim.COMOVE}
    # 9번 표의 제안 행과 8번 숫자가 같은 값이다 (기준이 하나)
    row = r.frontier.loc[r.frontier.index[np.argmin(np.abs(r.frontier.index - m.long_share))]]
    if abs(row.name - m.long_share) < 1e-9:
        assert row["es_hedge"] == pytest.approx(m.risk["hedge"]["es"]) and row["usage"] == pytest.approx(m.usage)
    assert np.nanmin(r.frontier["min_bond_weight"]) >= m.bond_weight - 1e-9
    assert r.corr_sweep["es"].is_monotonic_increasing
    # 합성 자료에 심어 둔 국면: 앞 구간은 헤지, 끝 구간은 동반 하락
    reg = r.sim_info["regimes"]
    assert reg["hedge"]["corr_equity_long"] < -0.1 < 0.05 < reg["comove"]["corr_equity_long"]
    assert r.sim_info["regime_now"] == sim.COMOVE and not reg["comove"]["mirrored"]
    assert r.frontier["hedge_hedge"].is_monotonic_increasing and r.frontier["carry"].is_monotonic_increasing


def test_demo_metadata_honesty_and_durations(demo):
    r = demo
    dt = r.duration_table
    assert dt["stated"].isna().all() and dt["used_source"].str.contains("실증").all()
    np.testing.assert_allclose(dt["used"], dt["empirical"])
    assert (r.meta_check["status"] == "없음").sum() == 28
    assert any("비어 있어" in w for w in r.warnings)
    np.testing.assert_allclose(r.krd.sum(axis=1), dt["used"])
    assert r.krd.loc["114260", 30.0] == 0 and r.krd.loc["439870", 2.0] == 0


def test_demo_forwards_fx_blocks(demo):
    r = demo
    assert [f["label"] for f in r.forwards["KR"]] == ["1y1y", "2y1y", "5y5y", "10y10y"]
    assert {"10y-2y", "30y-10y"} <= set(r.slopes["US"])
    be = r.breakevens
    assert np.allclose(be["margin_bp"], be["breakeven_bp"] - be["implied_bp"])
    # 환헤지 종목만 헤지 비용이 붙고, 같은 사다리의 환노출 종목(TLT)보다 손익분기가 낮다
    assert list(r.hedge_costs) == ["453850"] and be.loc["453850", "hedge_cost"] == pytest.approx(r.fx["hedge_cost_annual"] * r.horizon)
    assert (be.drop(index="453850")["hedge_cost"] == 0).all()
    us1, kr1 = r.curves["US"](1.0), r.curves["KR"](1.0)
    assert r.fx["hedge_cost_annual"] == pytest.approx((us1 - kr1) / (1 + us1))
    # 환노출 종목만 환율 변동이 더해진다
    se = r.sim_etf
    assert (se.loc[["SHY", "IEF", "TLT"], "std_fx"] > 0.02).all() and (se.loc[["114260", "453850"], "std_fx"] == 0).all()
    assert se.loc["SHY", "std_total"] > 2 * se.loc["SHY", "std_local"]
    assert 0.05 < r.fx["vol"] < 0.12 and r.fx["corr_equity"] < 0  # 합성 환율: 일 0.5%, 주식과 음의 상관
    assert 0.3 < r.sim_info["level_corr"] < 0.8  # 한국·미국 곡선은 따로 움직이되 상관이 있다
    md = render_markdown(r)
    for word in ("선도금리", "key-rate duration", "곡선 반영분", "ES95", "stationary bootstrap", "carry) 대 헤지", "공시값 없음", DISCLAIMER):
        assert word in md, word
    assert "nan" not in md.lower()


def test_json_output_follows_conventions(tmp_path, demo):
    js = tmp_path / "sub" / "latest.json"
    assert main(["report", "--demo", "--quiet", "--out", str(tmp_path / "out"), "--json", str(js)]) == 0
    raw = js.read_text(encoding="utf-8")
    d = json.loads(raw, parse_constant=lambda c: pytest.fail(f"JSON 에 {c} 가 있다"))
    assert set(d) == {"schema", "project", "as_of", "data_source", "headline", "signals", "weights", "warnings", "report_path"}
    assert d["schema"] == 1 and d["project"] == "rates-barbell" and d["data_source"] == "synthetic" and d["as_of"] == "2025-12-31"
    assert 1 <= len(d["headline"]) <= 3 and all(isinstance(h, str) and "\n" not in h for h in d["headline"])
    assert "ES95" in d["headline"][0] and "곡선" in d["headline"][1] and "헤지" in d["headline"][2]
    assert sum(d["weights"].values()) == pytest.approx(1.0) and set(d["weights"]) == {"주식 묶음", "114260", "439870"}
    assert Path(d["report_path"]).exists() and d["warnings"][0].startswith("합성")
    s = d["signals"]
    assert s["suggested_mix"]["limit_usage"] <= 1 and s["equity_bond_corr"]["bonds_hedge_equity"] is False
    assert set(s["risk"]["hedge"]) == {"var95", "es95", "var99", "es99"}
    assert s["breakeven_bp"]["439870"]["margin"] == pytest.approx(
        s["breakeven_bp"]["439870"]["breakeven"] - s["breakeven_bp"]["439870"]["curve_implied"], abs=1e-4)
    assert s["durations"]["TLT"]["stated"] is None and "실증" in s["durations"]["TLT"]["source"]
    assert "amount" not in raw and "30000000" not in raw  # 금액은 넣지 않는다

    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                yield from walk(v)
        elif isinstance(x, list):
            for v in x:
                yield from walk(v)
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            yield x

    assert max(abs(v) for v in walk(d)) < 1e5  # 비율·bp·일수뿐
    assert to_json_dict(demo)["headline"] == headline(demo)


def test_v1_config_and_v1_meta_still_work(tmp_path, monkeypatch):
    """v1 때의 설정 키만 있는 파일 + 숫자만 적은 메타데이터로도 돌아간다. 환율을 못 받아도 멈추지 않는다."""
    from rates_barbell import report as rep

    def no_fx(*a, **k):
        assert a[0] == "yahoo"  # v1 설정에는 sources.fx 가 없어 기본값으로 온다
        raise RuntimeError("네트워크 없음")

    monkeypatch.setattr(rep, "load_fx", no_fx)
    p = tmp_path / "old.yaml"
    p.write_text(f"""
sources: {{yields_kr: synthetic, yields_us: synthetic, prices: synthetic}}
horizon_years: 0.5
ytm_source: stated
etf_meta: '{LEGACY}'
etfs: ["114260", "148070", "439870", "TLT"]
bond_barbell: {{short: "114260", long: "439870", bullet: "148070"}}
equity:
  holdings:
    - {{ticker: "005930.KS", name: "A", amount: 100}}
    - {{ticker: "000660.KS", name: "B", amount: 100}}
loss_limit: 0.15
max_bond_weight: 0.8
joint_scenarios:
  - {{name: "침체", equity: -0.30, shifts_bp: {{2: -150, 10: -100, 30: -75}}}}
  - {{name: "인플레", equity: -0.25, shifts_bp: {{2: 150, 10: 150, 30: 125}}}}
rate_scenarios: null
simulation: {{n_paths: 1000}}
""", encoding="utf-8")
    r = build_report(load_config(p), demo=False)
    assert r.data_source == "synthetic" and any("환율 자료를 받지 못했다" in w for w in r.warnings)
    assert not r.fx["available"] and np.isfinite(r.sim_etf.drop(columns=["corr_local_fx", "fx"]).to_numpy(dtype=float)).all()
    assert r.sim_etf.loc["TLT", "std_total"] == pytest.approx(r.sim_etf.loc["TLT", "std_local"])  # 현지통화 기준으로만
    dt = r.duration_table
    assert (dt["used_source"] == "공시값").all() and dt.loc["439870", "used"] == 18.5
    assert r.instruments["114260"].ytm == pytest.approx(0.028) and r.instruments["114260"].rungs == ()
    assert r.mix.feasible and r.es_limit == r.loss_limit
    assert (r.meta_check["status"] == "기준일 없음").sum() > 0
    assert DISCLAIMER in render_markdown(r)


def test_per_market_rate_scenarios_and_constraint_modes():
    cfg = load_config()
    cfg["simulation"] = {**cfg["simulation"], **FAST, "constraint": "current"}
    cfg["rate_scenarios"] = {"미국만 +100": {"US": {2: 100, 30: 100}}, "같이 +50": {2: 50, 30: 50}}
    r = build_report(cfg, demo=True)
    assert r.scenarios_per_market and r.sim_info["constraint"] == [sim.COMOVE]
    g = r.grid
    assert g.loc["114260", "미국만 +100"] == pytest.approx(g.loc["114260", "금리 불변"])  # 한국 종목은 그대로
    assert g.loc["TLT", "미국만 +100"] < g.loc["TLT", "금리 불변"] - 0.1
    cfg["simulation"]["constraint"] = "hedge"
    cfg["joint_scenarios"] = cfg["joint_scenarios"][:1]  # 침체 시나리오만 남기면 장기채가 답이 된다
    h = build_report(cfg, demo=True)
    assert h.mix.long_share > r.mix.long_share and h.sim_info["constraint"] == [sim.HEDGE]
    cfg["simulation"]["constraint"] = "nope"
    with pytest.raises(ValueError):
        build_report(cfg, demo=True)
    cfg["simulation"].update(constraint="worst", rate_drift="forwards", vol_mode="none")
    f = build_report(cfg, demo=True)
    assert f.sim_info["rate_drift"] == "forwards" and "선도금리로 수렴" in render_markdown(f)


def test_ecos_codes_are_configurable_and_checkable(monkeypatch, capsys, tmp_path):
    """응답 꼴만 흉내 낸 검사. 실제 ECOS 응답과 같은지는 확인하지 못했다."""
    assert data.ECOS_CODES_VERIFIED is False
    seen = []

    def fake(url, timeout=30.0):
        seen.append(url)
        if "StatisticItemList" in url:
            return {"StatisticItemList": {"row": [
                {"ITEM_CODE": "010200000", "ITEM_NAME": "국고채(3년)", "CYCLE": "D"},
                {"ITEM_CODE": "010210000", "ITEM_NAME": "국고채(10년)", "CYCLE": "D"},
                {"ITEM_CODE": "010300000", "ITEM_NAME": "회사채(3년, AA-)", "CYCLE": "D"}]}}
        if url.endswith("/NOPE"):
            return {"RESULT": {"CODE": "INFO-200", "MESSAGE": "해당하는 데이터가 없습니다."}}
        return {"StatisticSearch": {"row": [{"TIME": "20240102", "DATA_VALUE": "3.25"}]}}

    monkeypatch.setattr(data, "_http_json", fake)
    kr = data.fetch_ecos_yields("2024-01-01", "2024-01-05", api_key="K", items={3.0: "AAA", 7.0: "NOPE"}, stat_code="999Y001")
    assert list(kr.columns) == [3.0] and kr.attrs["missing_tenors"] == [7.0]
    assert any("/999Y001/D/" in u and u.endswith("/AAA") for u in seen)
    monkeypatch.setenv("ECOS_API_KEY", "K")
    cmp_ = data.compare_ecos_items(data.fetch_ecos_item_list(), {3.0: "010200000", 5.0: "010200001"})
    assert cmp_["found"].tolist() == [True, False] and cmp_.loc[0, "name"] == "국고채(3년)"
    monkeypatch.chdir(tmp_path)
    assert main(["check-ecos"]) == 1  # 기본 코드 중 목록에 없는 것이 있다
    out = capsys.readouterr().out
    assert "국고채(10년)" in out and "회사채" not in out.split("이름에 '국고채'")[1]
    monkeypatch.delenv("ECOS_API_KEY")
    assert main(["check-ecos"]) == 2


def test_fx_loader_sources(tmp_path):
    fx = data.load_fx("synthetic")
    assert fx.index.equals(data.load_yields("KR", "synthetic").index) and 800 < fx.iloc[-1] < 2200
    r = fx.pct_change().dropna()
    assert r.std() == pytest.approx(0.005, rel=0.1)
    eqf = data._synthetic_core(7, data.SYN_DAYS, data.SYN_END)["equity_factor"]
    assert np.corrcoef(r, eqf.iloc[1:])[0, 1] == pytest.approx(-0.4, abs=0.06)
    fx.to_frame().to_csv(tmp_path / "fx.csv")
    np.testing.assert_allclose(data.load_fx("csv", csv_path=tmp_path / "fx.csv").to_numpy(), fx.to_numpy())
    with pytest.raises(ValueError):
        data.load_fx("nope")
    # 원화로 거래되는 환노출 해외채권 ETF 의 합성 가격에는 환율이 들어간다
    m = {"X": {"market": "US", "tenor": 5.0, "duration": 4.5, "currency": "USD", "price_currency": "KRW", "hedged": False},
         "Y": {"market": "US", "tenor": 5.0, "duration": 4.5, "currency": "USD", "price_currency": "USD", "hedged": False}}
    p = data.load_prices(["X", "Y"], "synthetic", etf_meta=m).pct_change().dropna()
    assert p["X"].std() > 1.3 * p["Y"].std()
    from rates_barbell.etf import empirical_duration
    us = data.load_yields("US", "synthetic")
    px = data.load_prices(["X"], "synthetic", etf_meta=m)["X"]
    assert empirical_duration(px, us, 5.0, fx=fx, lookback=None)["duration"] == pytest.approx(4.5, rel=0.05)
    assert empirical_duration(px, us, 5.0, lookback=None)["r2"] < 0.6  # 환율을 안 빼면 설명력이 떨어진다
