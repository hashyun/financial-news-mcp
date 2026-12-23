import copy

import pytest
import yaml

from vol_target.cli import main
from vol_target.portfolio import DEMO_PORTFOLIO, load_portfolio, parse_portfolio
from vol_target.report import DISCLAIMER, build_report, render_markdown

from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "portfolio.example.yaml"


def test_parse_weights_and_values():
    pf = parse_portfolio(copy.deepcopy(DEMO_PORTFOLIO))
    assert pf.cash_weight == pytest.approx(0.05)
    b = pf.budgets()
    assert b[pf.holdings["asset_class"] == "equity"].sum() == pytest.approx(0.8)
    pf2 = parse_portfolio({"cash": 100, "holdings": [{"ticker": "A", "value": 300}, {"ticker": "B", "value": 600}]})
    assert pf2.holdings["weight"].tolist() == pytest.approx([0.3, 0.6]) and pf2.cash_weight == pytest.approx(0.1)
    assert pf2.budgets() is None
    with pytest.raises(ValueError):
        parse_portfolio({"holdings": [{"ticker": "A", "weight": 0.7}, {"ticker": "B", "weight": 0.6}]})
    with pytest.raises(ValueError):
        parse_portfolio({"holdings": [{"ticker": "A", "weight": 0.5}, {"ticker": "B", "value": 10}]})
    with pytest.raises(ValueError):
        parse_portfolio({"holdings": []})


def test_example_yaml_parses():
    pf = load_portfolio(EXAMPLE)
    assert len(pf.tickers) == 5 and pf.settings["source"] == "yahoo"
    assert pf.holdings["weight"].sum() + pf.cash_weight == pytest.approx(1.0)


def test_report_numbers_are_consistent():
    raw = copy.deepcopy(DEMO_PORTFOLIO)
    raw["holdings"] = raw["holdings"][:2] + raw["holdings"][3:4]
    pf = parse_portfolio(raw)
    rep = build_report(pf, run_eval=False)
    a = rep.assets
    assert (a[["ewma", "garch", "gjr", "har", "lhar", "selected"]] > 0).all().all()
    assert ((a["pctile"] >= 0) & (a["pctile"] <= 1)).all()
    # 사용 모형(mean)은 다섯 모형 분산의 평균
    v = (a[["ewma", "garch", "gjr", "har", "lhar"]].astype(float) ** 2).mean(axis=1) ** 0.5
    assert (v - a["selected"].astype(float)).abs().max() < 1e-10
    assert ((a["exposure"] > 0) & (a["exposure"] <= 1.0)).all()
    tg = rep.targets
    assert tg["applied"] == pytest.approx(min(tg["target_vol"], tg["loss_vol"]))
    assert rep.sizing.summary["scale_vol"] <= tg["applied"] + 1e-9
    assert tg["loss_scale"] <= tg["loss_budget"]["max_loss"] + 1e-9
    md = render_markdown(rep)
    assert DISCLAIMER in md and "표본외 검증을 실행하지 않았다" in md


def test_cli_demo_writes_report(tmp_path, capsys):
    cfg = copy.deepcopy(DEMO_PORTFOLIO)
    cfg["holdings"] = cfg["holdings"][:1] + cfg["holdings"][3:4]
    cfg["settings"]["eval_refit_every"] = 500
    path = tmp_path / "pf.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    rc = main(["report", "--demo", "--portfolio", str(path), "--out", str(tmp_path / "out")])
    assert rc == 0
    out = capsys.readouterr().out
    assert "DEMO_STOCK_A" in out and DISCLAIMER in out
    files = list((tmp_path / "out").glob("*.md"))
    assert len(files) == 1
    text = files[0].read_text(encoding="utf-8")
    assert "## 5. 검증 (보조)" in text and "QLIKE" in text and DISCLAIMER in text


def test_cli_requires_portfolio_or_demo(capsys):
    assert main(["report"]) == 2


# ---------------------------------------------------------------- v2
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vol_target.data import load_fx, load_many  # noqa: E402
from vol_target.evaluation import walk_forward  # noqa: E402
from vol_target.models import EWMA  # noqa: E402
from vol_target.report import headline, to_json  # noqa: E402
from vol_target.sizing import loss_budget_to_vol  # noqa: E402
from vol_target.worlds import render_ranking, world_ranking  # noqa: E402


def small_demo(**settings):
    raw = copy.deepcopy(DEMO_PORTFOLIO)
    raw["holdings"] = [raw["holdings"][0], raw["holdings"][2], raw["holdings"][3]]  # 원화 주식, 달러 주식, 달러 채권
    raw["settings"].update({"eval_refit_every": 500, "eval_mcs_boot": 150, **settings})
    return parse_portfolio(raw)


@pytest.fixture(scope="module")
def full_report():
    return build_report(small_demo(), run_eval=True)


def test_validation_is_at_the_headline_horizon(full_report):
    rep = full_report
    ev = rep.evaluation
    h = rep.settings["horizon_days"]
    assert h == 21 and set(rep.eval_detail["DEMO_STOCK_A"]["by_h"]) == {1, 5, 21}
    by_h = rep.eval_detail["DEMO_STOCK_A"]["by_h"][h]
    # 리포트의 검증표는 예측 기간과 같은 21일 평가에서 나온다
    assert ev.loc["DEMO_STOCK_A", "n_oos"] == by_h["n"] and ev.loc["DEMO_STOCK_A", "n_blocks"] == by_h["n"] // h
    assert ev.loc["DEMO_STOCK_A", "qlike_mean"] == pytest.approx(by_h["qlike"]["mean"])
    assert ev.loc["DEMO_STOCK_A", "best"] == min(by_h["qlike"], key=by_h["qlike"].get)
    assert set(by_h["mcs_in"]) <= set(by_h["qlike"]) and by_h["mcs_block"] == 2 * h
    for col in ("qlike_ewma", "qlike_lhar", "qlike_combo_inv", "qlike_combo_opt", "mz_b", "dm_p_vs_ewma", "dm_p_nonoverlap"):
        assert np.isfinite(ev[col].astype(float)).all(), col
    w = rep.eval_detail["DEMO_STOCK_A"]["combo_w"]
    for k in ("inv_qlike", "optimal"):
        assert sum(w[k].values()) == pytest.approx(1.0) and set(w[k]) == {"ewma", "garch", "gjr", "har", "lhar"}
    md = render_markdown(rep)
    assert "## 5. 검증 (보조) — 21일 예측을 21일 실현분산으로" in md and "Model Confidence Set" in md
    assert "실시간 백분위" in md and "## 3. 손실 한도와 꼬리 두께" in md and DISCLAIMER in md


def test_percentile_uses_real_time_forecast_path():
    # 사용 모형이 EWMA 하나면 실시간 경로를 직접 만들어 비교할 수 있다
    pf = small_demo(model="ewma")
    rep = build_report(pf, run_eval=True)
    a = rep.assets
    assert (a["pctile_kind"] == "realtime").all()
    prices = load_many(["DEMO_STOCK_A"], source="synthetic", asset_classes={"DEMO_STOCK_A": "equity"}, world="mixed")
    path = np.sqrt(walk_forward(EWMA(), prices["DEMO_STOCK_A"], h=21, min_train=750, refit_every=500) * 252)
    cur = a.loc["DEMO_STOCK_A", "selected"]
    assert a.loc["DEMO_STOCK_A", "pctile"] == pytest.approx(float((path <= cur).mean()))
    assert a.loc["DEMO_STOCK_A", "pctile_n"] == len(path)
    # 검증을 끄면 표본내 백분위로 물러나고 그렇게 표시된다
    fast = build_report(pf, run_eval=False)
    assert (fast.assets["pctile_kind"] == "insample").all()
    assert (fast.assets["pctile"] == fast.assets["pctile_insample"]).all()
    assert "표본내" in render_markdown(fast) and any("표본내" in w for w in to_json(fast)["warnings"])


def test_fx_conversion_in_report(full_report):
    rep = full_report
    assert list(rep.fx.index) == ["DEMO_STOCK_C", "DEMO_BOND_10Y"] and (rep.fx["currency"] == "USD").all()
    assert rep.assets.loc["DEMO_STOCK_A", "currency"] == "KRW"
    for t, r in rep.fx.iterrows():
        assert r["base_vol"] == pytest.approx(rep.assets.loc[t, "selected"])
        assert abs(r["base_vol"] - r["local_vol"]) > 1e-4  # 환산하면 달라진다
        # 환산 변동성은 두 변동성의 차와 합 사이
        assert abs(r["local_vol"] - r["fx_vol"]) * 0.7 < r["base_vol"] < (r["local_vol"] + r["fx_vol"]) * 1.3
    # 변동성이 낮은 채권은 환율이 더해져 원화 기준 변동성이 커진다
    assert rep.fx.loc["DEMO_BOND_10Y", "base_vol"] > rep.fx.loc["DEMO_BOND_10Y", "local_vol"]
    # currency 를 지우면 현지 통화 기준 (v1 과 같은 동작)
    raw = copy.deepcopy(DEMO_PORTFOLIO)
    raw["holdings"] = [{k: v for k, v in h.items() if k != "currency"} for h in raw["holdings"][2:4]]
    local = build_report(parse_portfolio(raw), run_eval=False)
    assert local.fx is None
    assert local.assets.loc["DEMO_BOND_10Y", "selected"] == pytest.approx(rep.fx.loc["DEMO_BOND_10Y", "local_vol"], rel=1e-6)
    # 가격을 직접 넘길 때 환율이 없으면 조용히 넘어가지 않는다
    pf = small_demo()
    prices = load_many(pf.tickers, source="synthetic", asset_classes=pf.asset_classes, world="mixed")
    with pytest.raises(ValueError, match="환율"):
        build_report(pf, prices=prices, run_eval=False)
    ok = build_report(pf, prices=prices, run_eval=False, fx={"USD": load_fx("USD", "KRW", "synthetic")})
    assert ok.assets.loc["DEMO_STOCK_C", "selected"] == pytest.approx(rep.assets.loc["DEMO_STOCK_C", "selected"])


def test_correlation_methods_and_constrained_budget(full_report):
    rep = full_report
    ca = rep.corr_alt
    assert set(ca["vols"]) == {"static", "ewma", "dcc"} and ca["used"] == "static"
    assert ca["vols"]["static"] == pytest.approx(rep.sizing.summary["current_vol"])
    assert all(0.5 < v / ca["vols"]["static"] < 1.5 for v in ca["vols"].values())
    assert 0 <= ca["dcc"]["a"] < 0.5 and ca["dcc"]["lr_stat"] >= -1e-6
    dcc = build_report(small_demo(corr_method="dcc"), run_eval=False)
    assert dcc.corr_alt["used"] == "dcc"
    assert dcc.sizing.summary["current_vol"] == pytest.approx(dcc.corr_alt["vols"]["dcc"])
    np.testing.assert_allclose(np.diag(dcc.corr), 1.0)
    with pytest.raises(ValueError):
        build_report(small_demo(corr_method="garch"), run_eval=False)
    t, sm = rep.sizing.table, rep.sizing.summary
    assert t["budget"].max() <= rep.settings["max_weight"] + 1e-9
    assert t["budget_target"].sum() == pytest.approx(1.0) and t["rc_budget"].sum() == pytest.approx(1.0)
    assert sm["budget_vol"] <= rep.targets["applied"] * (1 + 1e-4)
    md = render_markdown(rep)
    assert "B 제안의 목표 위험예산과 실제 위험기여" in md and "상관 추정 방법별 포트폴리오 변동성" in md


def test_loss_budget_tail_estimate_and_scaling(full_report):
    rep = full_report
    tg, tl = rep.targets, rep.tail
    assert tg["df_auto"] and 3.0 <= tg["df_used"] <= 30.0
    assert tg["df_used"] == pytest.approx(min(max(tl["nu"], 3.0), 30.0))
    lb = tg["loss_budget"]
    assert tg["loss_vol"] == pytest.approx(loss_budget_to_vol(lb["max_loss"], 21, 0.975, "t", tg["df_used"]))
    assert tg["loss_scale"] <= lb["max_loss"] + 1e-9
    labels = [x["label"] for x in tg["sensitivity"]]
    assert labels[0] == "정규" and any("추정" in x for x in labels) and labels[-1].startswith("FHS")
    limits = {x["label"]: x["vol_limit"] for x in tg["sensitivity"]}
    assert limits["정규"] > limits["t(df=5)"] > limits["t(df=3)"]  # 꼬리가 두꺼울수록 한도가 빡빡
    assert 2.0 < tl["fhs_multiplier"] < 4.0 and tl["topdown_vol"] > 0 and tl["hill"] > 1
    # 숫자 df 는 v1 과 같은 값을 준다
    fixed = build_report(small_demo(loss_budget={"max_loss": 0.06, "df": 5}), run_eval=False)
    assert fixed.targets["df_used"] == 5.0 and not fixed.targets["df_auto"]
    assert fixed.targets["loss_vol"] == pytest.approx(loss_budget_to_vol(0.06, 21, 0.975, "t", 5.0))
    # scaling: garch 는 FHS 배수를 쓴다
    g = build_report(small_demo(loss_budget={"max_loss": 0.06, "scaling": "garch"}), run_eval=False)
    assert g.targets["loss_scaling"] == "garch" and g.targets["loss_multiplier"] == pytest.approx(g.tail["fhs_multiplier"])
    assert g.targets["loss_vol"] == pytest.approx(0.06 / (g.tail["fhs_multiplier"] * np.sqrt(21 / 252)))
    # 손실 기간이 예측 기간과 다르면 모형 기간구조 비율이 들어간다
    g5 = build_report(small_demo(loss_budget={"max_loss": 0.03, "scaling": "garch", "horizon_days": 5}), run_eval=False)
    assert g5.targets["term_ratio"] != 1.0 and 0.5 < g5.targets["term_ratio"] < 1.5
    with pytest.raises(ValueError):
        build_report(small_demo(loss_budget={"max_loss": 0.06, "scaling": "linear"}), run_eval=False)


def test_combo_model_uses_learned_weights():
    rep = build_report(small_demo(model="combo", combo_method="optimal"), run_eval=True)
    a = rep.assets
    for t in a.index:
        w = rep.eval_detail[t]["combo_w"]["optimal"]
        ref = sum(w[m] * float(a.loc[t, m]) ** 2 for m in w) ** 0.5
        assert a.loc[t, "selected"] == pytest.approx(ref, rel=1e-9)
    assert "qlike_combo_opt" in rep.evaluation.columns
    # 검증을 끄면 동일가중으로 물러나고 주의가 붙는다
    fb = build_report(small_demo(model="combo"), run_eval=False)
    v = (fb.assets[["ewma", "garch", "gjr", "har", "lhar"]].astype(float) ** 2).mean(axis=1) ** 0.5
    assert (v - fb.assets["selected"].astype(float)).abs().max() < 1e-10
    assert any("동일가중" in n for n in fb.notes)


def test_json_output_follows_conventions(tmp_path, full_report):
    doc = to_json(full_report, "out/x.md")
    assert set(doc) == {"schema", "project", "as_of", "data_source", "headline", "signals", "weights", "warnings", "report_path"}
    assert doc["schema"] == 1 and doc["project"] == "vol-target" and doc["data_source"] == "synthetic"
    assert doc["as_of"] == "2026-11-30" and doc["report_path"] == "out/x.md"
    assert 1 <= len(doc["headline"]) <= 3 and all(isinstance(x, str) and len(x) < 120 for x in doc["headline"])
    assert doc["headline"] == headline(full_report)
    assert "변동성" in doc["headline"][0] and "목표" in doc["headline"][1] and "조정" in doc["headline"][2]
    w = doc["weights"]
    assert set(w) == set(full_report.assets.index) | {"CASH"}
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-3) and all(0 <= v <= 1 for v in w.values())
    sig = doc["signals"]
    assert sig["horizon_days"] == 21 and sig["validation"]["horizon_days"] == 21
    for t, a in sig["assets"].items():
        assert a["level"] in ("high", "low", "normal") and 0 <= a["pctile"] <= 1 and a["pctile_kind"] == "realtime"
    assert sig["portfolio"]["vol_to_target"] == pytest.approx(sig["portfolio"]["vol_forecast"] / sig["portfolio"]["target_vol_applied"], rel=1e-2)
    big = sig["proposal"]["largest_change"]
    assert big["change"] == pytest.approx(big["to"] - big["from"], abs=1e-3)
    assert any("합성" in x for x in doc["warnings"]) and any("투자 권유가 아니라" in x for x in doc["warnings"])
    text = json.dumps(doc, ensure_ascii=False)
    json.loads(text)  # NaN 같은 비표준 값이 없어야 한다
    assert "NaN" not in text and "Infinity" not in text
    # 금액이 들어가지 않는다: 숫자는 모두 비중·비율·통계량 크기
    def numbers(x):
        if isinstance(x, dict):
            for v in x.values():
                yield from numbers(v)
        elif isinstance(x, list):
            for v in x:
                yield from numbers(v)
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            yield x
    assert max(abs(v) for v in numbers(doc)) < 10_000
    # primary_proposal: scale 이면 A 제안이 weights 로 나간다
    alt = build_report(small_demo(primary_proposal="scale"), run_eval=False)
    d2 = to_json(alt)
    assert d2["signals"]["proposal"]["primary"] == "scale" and d2["report_path"] is None
    assert d2["weights"]["DEMO_STOCK_A"] == pytest.approx(alt.sizing.table.loc["DEMO_STOCK_A", "scale"], abs=1e-4)


def test_json_with_values_never_contains_amounts():
    # 금액(value)으로 적은 보유 내역: JSON 에는 비중만 나간다
    raw = {"settings": {"source": "synthetic", "target_vol": 0.10}, "cash": 5_000_000,
           "holdings": [{"ticker": "AAA", "value": 31_234_567}, {"ticker": "BBB", "asset_class": "bond", "value": 12_345_678}]}
    rep = build_report(parse_portfolio(raw), run_eval=False)
    text = json.dumps(to_json(rep), ensure_ascii=False)
    for secret in ("31234567", "12345678", "5000000", "48580245"):
        assert secret not in text
    md = render_markdown(rep)
    assert "31234567" not in md and "31,234,567" not in md


def test_cli_json_option_and_example_yaml(tmp_path, capsys):
    out = tmp_path / "o"
    rc = main(["report", "--demo", "--portfolio", str(EXAMPLE), "--no-eval", "--out", str(out), "--json", str(out / "j" / "latest.json")])
    assert rc == 0
    doc = json.loads((out / "j" / "latest.json").read_text(encoding="utf-8"))
    assert doc["project"] == "vol-target" and doc["report_path"].endswith(".md") and len(doc["headline"]) == 3
    assert set(doc["weights"]) == {"005930.KS", "000660.KS", "MSFT", "TLT", "IEF", "CASH"}
    assert doc["signals"]["assets"]["MSFT"]["currency"] == "USD" and doc["signals"]["assets"]["005930.KS"]["currency"] == "KRW"
    assert doc["signals"]["loss_budget"]["df_used"] == 5.0  # 예시 파일의 df: 5 는 그대로 쓰인다
    assert "JSON:" in capsys.readouterr().out


def test_world_ranking_table():
    tab = world_ranking(worlds=("gjr", "ms"), seeds=(1,), n=1300, horizons=(5,), min_train=700, refit_every=300, n_boot=100)
    assert set(tab["world"]) == {"gjr", "ms"} and set(tab["h"]) == {5}
    assert set(tab["model"]) == {"ewma", "garch", "gjr", "har", "lhar", "mean", "combo_inv", "combo_opt"}
    for w, sub in tab.groupby("world"):
        assert sorted(sub["rank"]) == list(range(1, 9)) and sub["wins"].sum() == 1
        assert sub.loc[sub["rank"].idxmin(), "loss_latent"] == sub["loss_latent"].min()
        assert ((sub["mcs_in"] >= 0) & (sub["mcs_in"] <= 1)).all() and (sub["loss_latent"] > 0).all()
    md = render_ranking(tab)
    assert "국면전환" in md and "GJR-GARCH" in md and "투자 권유가 아니라 계산 결과" in md


def test_cli_worlds_command(tmp_path, capsys):
    assert main(["worlds", "--out", str(tmp_path), "--seeds", "1", "--n", "1100"]) == 0
    assert (tmp_path / "model_ranking.md").exists() and "합성 세계별 모형 순위" in capsys.readouterr().out
