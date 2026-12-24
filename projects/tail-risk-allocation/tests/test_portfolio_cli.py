import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from tail_risk_allocation.cli import main
from tail_risk_allocation.config import DEFAULT_CONFIG, load_config
from tail_risk_allocation.pooling import ShrinkageChoice
from tail_risk_allocation.portfolio import analyse_portfolio, load_portfolio

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "portfolio.example.yaml"
DEMO_NAMES = {"KR_EQ", "US_EQ", "KR_BOND", "US_BOND", "CREDIT", "GOLD", "KR_STOCK"}

# version-1 style keys only (plus the knobs that keep the run small): old configuration files must keep working
SMALL = {
    "synthetic": {"n_days": 2200, "seed": 7},
    "evt": {"lr_bootstrap": 20, "vol_model": "ewma", "threshold_method": "quantile", "shape_bootstrap": 10,
            "shift_tests": 39},
    "tree": {"criterion": "bic"},
    "scenarios": {"n_sims": 3000},
    "allocation": {"lp_max_scenarios": 2000, "stability_bootstrap": 6},
    "dependence": {"copula_bootstrap": 8},
    "backtest": {"window": 600, "step": 100, "selection_step": 200, "n_sim": 200,
                 "methods": ["historical", "evt", "cond_evt", "regime_evt", "regime_shrunk", "regime_smooth"]},
}


def test_example_portfolio_loads():
    pf = load_portfolio(EXAMPLE)
    assert pf.weights.sum() == pytest.approx(1.0)
    assert "현금" in pf.weights.index
    assert set(pf.tickers(demo=True).values()) <= DEMO_NAMES
    assert "현금" not in pf.tickers()
    assert pf.tickers()["국내 대형주 ETF"] == "069500.KS"


def test_portfolio_validation(tmp_path):
    p = tmp_path / "pf.yaml"
    p.write_text("holdings: []\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_portfolio(p)
    p.write_text(yaml.safe_dump({"holdings": [{"name": "x", "ticker": "AAA", "value": 10}]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_portfolio(p).tickers(demo=True)  # no demo_asset


def test_portfolio_analysis(market, regimes):
    pf = load_portfolio(EXAMPLE)
    tick = pf.tickers(demo=True)
    rets = market.returns[list(tick.values())].copy()
    rets.columns = list(tick.keys())
    rep = analyse_portfolio(pf, rets, regimes, n_sims=4000, threshold_method="quantile",
                            shrinkage=ShrinkageChoice(40.0, 20.0, "test"), shift_tests=39)
    assert rep.current == regimes.current and rep.calm == "calm"
    c = rep.contributions
    assert c["ES_share_current"].sum() == pytest.approx(1.0)
    assert c["ES_share_calm"].sum() == pytest.approx(1.0)
    assert c.loc["현금", "ES_share_current"] == 0.0
    # the concentrated stock carries more tail risk than its weight
    assert c.loc["국내 개별주 A", "ES_share_current"] > c.loc["국내 개별주 A", "weight"]
    r = rep.risk
    assert r.loc[("stress", 0.99), "ES"] > r.loc[("calm", 0.99), "ES"]
    for _, row in r.iterrows():
        assert row["VaR_lo"] <= row["VaR"] <= row["VaR_hi"]
        assert row["VaR"] < row["ES"] <= row["ES_hi"]
    assert r.loc[("calm", 0.995), "VaR"] > r.loc[("calm", 0.99), "VaR"]
    assert rep.conditional.loc[0.99, "ES"] > rep.conditional.loc[0.99, "VaR"] > 0
    # partially pooled figures: same ordering, pulled toward each other
    s = rep.risk_shrunk
    assert set(s.index) == set(r.index) and rep.shrinkage.lam_gpd == 40.0
    assert s.loc[("stress", 0.99), "ES"] > s.loc[("calm", 0.99), "ES"]
    gap_own = r.loc[("stress", 0.99), "VaR"] - r.loc[("calm", 0.99), "VaR"]
    gap_pooled = s.loc[("stress", 0.99), "VaR"] - s.loc[("calm", 0.99), "VaR"]
    assert 0 < gap_pooled < gap_own
    for _, row in s.iterrows():
        assert row["ES_lo"] < row["ES"] < row["ES_hi"]
    assert 0.0 < rep.shift_p <= 1.0 and rep.choice.method == "quantile"
    assert set(rep.engines.index) == {"fhs", "t_copula"} and (rep.engines["ES_0.99"] > 0).all()
    assert rep.engines.loc["t_copula", "nu"] > 2


def test_config_merge_and_backward_compatibility(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("evt:\n  levels: [0.975]\nregimes:\n  quantiles: [0.7]\n  names: [calm, stress]\n", encoding="utf-8")
    cfg = load_config(p)
    assert cfg["evt"]["levels"] == [0.975] and cfg["evt"]["ci_level"] == 0.95
    assert cfg["data"]["source"] == "yahoo"
    demo = load_config(p, demo=True)
    assert demo["data"]["source"] == "synthetic" and demo["epu"]["source"] == "synthetic"
    assert {a["name"] for a in demo["data"]["assets"]} == DEMO_NAMES - {"KR_STOCK"}
    # every version-1 key is still present with a usable value; the shipped example still loads
    v1 = {"data": ["source", "start", "end", "path", "cache_dir", "assets"],
          "epu": ["source", "series", "path", "smooth_days", "lag_days"], "regimes": ["quantiles", "names"],
          "evt": ["levels", "threshold_method", "threshold_quantile", "threshold_min_exceedances",
                  "min_exceedances", "ci_level", "lr_bootstrap", "vol_model"],
          "tree": ["criterion", "max_depth", "min_exceedances", "change_days"], "dependence": ["level"],
          "scenarios": ["n_sims", "vol_model", "tail_frac", "seed"],
          "allocation": ["level", "lower", "upper", "budgets", "lp_max_scenarios"],
          "backtest": ["window", "step", "levels"], "synthetic": ["n_days", "end", "seed"]}
    for section, keys in v1.items():
        assert set(keys) <= set(DEFAULT_CONFIG[section]), section
    example = load_config(ROOT / "examples" / "config.example.yaml")
    assert example["evt"]["threshold_method"] in ("forward_stop", "strong_stop", "quantile", "stability")
    assert example["data"]["assets"][0]["ticker"] == "^KS11"


def test_cli_demo_report_and_json(tmp_path, capsys):
    cfg = tmp_path / "small.yaml"
    cfg.write_text(yaml.safe_dump(SMALL), encoding="utf-8")
    out = tmp_path / "out"
    js = out / "latest.json"
    assert main(["report", "--demo", "--config", str(cfg), "--out", str(out), "--json", str(js)]) == 0
    files = list(out.glob("tail_risk_report_*_demo.md"))
    assert len(files) == 1
    text = files[0].read_text(encoding="utf-8")
    assert "투자 권유가 아니라 계산 결과" in text
    for heading in ("현재 불확실성 국면", "자산별 꼬리 추정", "국면 간 차이 검정", "비중", "내 포트폴리오",
                    "워크포워드 검증", "꼬리위험 예산과 변동성 ERC는 왜 다른가", "직전 대비 조정",
                    "시나리오 엔진 비교", "읽을 때 주의"):
        assert heading in text
    assert "합성 데이터" in text and "nan" not in text.lower()
    printed = capsys.readouterr().out
    assert "현재 국면" in printed and "투자 권유가 아니라 계산 결과" in printed and "JSON:" in printed
    from tail_risk_allocation.analysis import resolve_portfolio_path
    assert resolve_portfolio_path(None, demo=True).name == "portfolio.example.yaml"
    assert resolve_portfolio_path("x.yaml", demo=False) == Path("x.yaml")

    # ---- machine-readable output (CONVENTIONS.md) ---------------------------------------------- #
    raw = js.read_text(encoding="utf-8")
    doc = json.loads(raw)
    assert list(doc)[:5] == ["schema", "project", "as_of", "data_source", "headline"]
    assert doc["schema"] == 1 and doc["project"] == "tail-risk-allocation" and doc["data_source"] == "synthetic"
    assert set(doc) == {"schema", "project", "as_of", "data_source", "headline", "signals", "weights", "warnings",
                        "report_path"}
    assert 1 <= len(doc["headline"]) <= 3 and all(isinstance(h, str) and len(h) < 120 for h in doc["headline"])
    assert "국면" in doc["headline"][0] and "ES" in doc["headline"][1] and "비중" in doc["headline"][2]
    w = doc["weights"]
    assert set(w) == DEMO_NAMES - {"KR_STOCK"} and sum(w.values()) == pytest.approx(1.0, abs=1e-4)
    assert all(0.0 <= v <= 1.0 for v in w.values())
    assert Path(doc["report_path"]).name == files[0].name
    assert any("합성 데이터" in x for x in doc["warnings"])
    assert "NaN" not in raw and "Infinity" not in raw  # strict JSON
    # ratios and weights only: no money amounts, no currency, no account identifiers
    assert "43000000" not in raw.replace(",", "") and "KRW" not in raw and "total" not in raw.lower()
    sig = doc["signals"]
    assert sig["regime"]["current"] in ("calm", "elevated", "stress")
    assert set(sig["shrinkage"]) == {"regime_shrunk", "regime_smooth"}
    assert sig["portfolio"]["es_now"] > 0 and sig["portfolio"]["ratio_now_over_calm"] > 0
    assert sig["weights"]["turnover_used"] <= 0.2 + 1e-9
    assert set(sig["tails_by_asset"]["KR_EQ"]) >= {"xi_now", "es99_now", "es99_calm", "threshold_method"}

    # ---- next month: the previous JSON is the starting point of the turnover-aware update ------- #
    old = dict(doc)
    old["as_of"] = "2020-01-31"
    old["weights"] = {k: 1.0 / len(w) for k in w}
    js.write_text(json.dumps(old, ensure_ascii=False), encoding="utf-8")
    assert main(["report", "--demo", "--config", str(cfg), "--out", str(out), "--json", str(js)]) == 0
    new = json.loads(js.read_text(encoding="utf-8"))
    ws = new["signals"]["weights"]
    assert "2020-01-31" in ws["previous_source"]
    assert all(v == pytest.approx(1.0 / len(w), abs=1e-5) for v in ws["previous"].values())
    moved = sum(abs(new["weights"][k] - ws["previous"][k]) for k in w)
    assert moved == pytest.approx(ws["turnover_used"], abs=1e-4) and moved <= 0.2 + 1e-6  # capped, not a jump to target
    assert ws["turnover_to_target"] > 0.2
    assert np.isclose(sum(new["weights"].values()), 1.0, atol=1e-4)
