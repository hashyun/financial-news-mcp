"""독립 검수(2026-12)에서 나온 결함의 회귀 테스트."""
import json

import numpy as np
import pandas as pd

from risk_attribution.data import long_gaps, to_returns
from risk_attribution.var import cornish_fisher_valid


def test_reopening_return_after_long_halt_is_kept():
    idx = pd.bdate_range("2024-01-01", periods=30)
    a = pd.Series(100.0, index=idx)
    b = pd.Series(100.0, index=idx)
    b.iloc[10:20] = np.nan          # 10일 거래정지
    b.iloc[20:] = 60.0              # 40% 낮게 재개
    rets = to_returns(pd.DataFrame({"A": a, "B": b}))
    assert rets["B"].notna().all()
    assert abs(rets["B"].min() - (-0.40)) < 1e-12
    assert long_gaps(pd.DataFrame({"A": a, "B": b})) == {"B": 10}


def test_trailing_missing_prices_are_not_filled():
    idx = pd.bdate_range("2024-01-01", periods=20)
    b = pd.Series(np.linspace(100, 110, 20), index=idx)
    b.iloc[15:] = np.nan
    rets = to_returns(pd.DataFrame({"B": b}))
    assert rets["B"].iloc[-5:].isna().all()


def test_cf_domain_warning_rate_on_normal_data_is_low():
    from scipy import stats
    rng = np.random.default_rng(0)
    bad = 0
    for _ in range(200):
        x = rng.standard_normal(500)
        bad += not cornish_fisher_valid(float(stats.skew(x)), float(stats.kurtosis(x)))
    assert bad <= 4                 # 고치기 전에는 약 60%
    assert not cornish_fisher_valid(-3.0, 20.0)


def test_share_trade_json_does_not_reveal_portfolio_value(tmp_path):
    from risk_attribution.cli import main
    out = tmp_path / "w.json"
    code = main(["whatif", "--demo", "--trade", "FAKE_A:-10주", "--json", str(out)])
    assert code in (0, None)
    d = json.loads(out.read_text(encoding="utf-8"))
    for tr in d["signals"]["trades"]:
        for k in ("weight_before", "weight_after", "change"):
            assert round(tr[k], 3) == tr[k]
    for h in d["signals"]["holdings"].values():
        assert all(round(x, 3) == x for x in h["weight"])


def test_zero_variance_column_raises_named_error():
    import pytest
    from risk_attribution.covariance import ledoit_wolf
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"A": rng.standard_normal(200) * 0.01, "FLAT": 0.0})
    with pytest.raises(ValueError, match="FLAT"):
        ledoit_wolf(df)
    cov, _ = ledoit_wolf(df, target="identity")
    assert np.isfinite(cov.to_numpy()).all()


def test_weights_not_summing_to_one_warn():
    import pytest
    from risk_attribution.config import parse_portfolio, resolve_weights
    cfg = parse_portfolio({"benchmark": "B", "holdings": [{"ticker": "K1", "weight": 0.3}, {"ticker": "K2", "weight": 0.3}]})
    with pytest.warns(UserWarning, match="합이 0.600"):
        resolve_weights(cfg, pd.Series({"K1": 1.0, "K2": 1.0}))
