import numpy as np
import pandas as pd
import pytest

from vol_target.risk_budget import (correlation_from_returns, covariance_from_vols, portfolio_vol,
                                    risk_budget_weights, risk_contributions)


def random_cov(n, seed):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n + 3))
    c = a @ a.T
    d = np.sqrt(np.diag(c))
    vol = rng.uniform(0.05, 0.5, n)
    return c / np.outer(d, d) * np.outer(vol, vol)


def test_risk_contributions_sum_to_vol():
    S = random_cov(5, 0)
    w = np.array([0.3, 0.2, 0.2, 0.2, 0.1])
    assert risk_contributions(w, S, normalize=False).sum() == pytest.approx(portfolio_vol(w, S))
    assert risk_contributions(w, S).sum() == pytest.approx(1.0)


@pytest.mark.parametrize("seed", range(5))
def test_erc_equalises_contributions(seed):
    S = random_cov(6, seed)
    w = risk_budget_weights(S)
    assert w.sum() == pytest.approx(1.0) and (w > 0).all()
    np.testing.assert_allclose(risk_contributions(w, S), 1 / 6, atol=1e-7)


@pytest.mark.parametrize("seed", range(5))
def test_custom_budgets_are_matched(seed):
    S = random_cov(5, 10 + seed)
    b = np.array([0.4, 0.25, 0.2, 0.1, 0.05])
    w = risk_budget_weights(S, b)
    assert (w > 0).all()
    np.testing.assert_allclose(risk_contributions(w, S), b, atol=1e-7)
    # 정규화되지 않은 예산을 줘도 같은 답
    np.testing.assert_allclose(risk_budget_weights(S, 20 * b), w, atol=1e-9)


def test_known_solutions():
    # 무상관: 비중이 1/변동성 에 비례 (ERC)
    vol = np.array([0.1, 0.2, 0.4])
    w = risk_budget_weights(np.diag(vol**2))
    np.testing.assert_allclose(w, (1 / vol) / (1 / vol).sum(), atol=1e-9)
    # 무상관 + 예산 b: w_i ∝ sqrt(b_i) / vol_i
    b = np.array([0.5, 0.3, 0.2])
    w = risk_budget_weights(np.diag(vol**2), b)
    ref = np.sqrt(b) / vol
    np.testing.assert_allclose(w, ref / ref.sum(), atol=1e-9)
    # 두 자산: 상관과 무관하게 1/변동성 비례
    S = np.array([[0.04, 0.012], [0.012, 0.01]])
    np.testing.assert_allclose(risk_budget_weights(S), [1 / 3, 2 / 3], atol=1e-9)


def test_negative_correlation_and_bad_input():
    S = np.array([[0.09, -0.02, 0.0], [-0.02, 0.01, 0.001], [0.0, 0.001, 0.0025]])
    w = risk_budget_weights(S, [0.6, 0.2, 0.2])
    np.testing.assert_allclose(risk_contributions(w, S), [0.6, 0.2, 0.2], atol=1e-7)
    with pytest.raises(ValueError):
        risk_budget_weights(S, [0.5, 0.5, 0.0])
    with pytest.raises(ValueError):
        risk_budget_weights(S, [0.5, 0.5])


def test_correlation_and_covariance():
    rng = np.random.default_rng(1)
    f = rng.standard_normal(1500)
    r = pd.DataFrame({"a": f + rng.standard_normal(1500), "b": f + rng.standard_normal(1500),
                      "c": rng.standard_normal(1500)}) * 0.01
    c = correlation_from_returns(r, horizon=5, lookback=1500, shrink=0.0)
    assert c.loc["a", "b"] == pytest.approx(0.5, abs=0.12) and abs(c.loc["a", "c"]) < 0.2
    c2 = correlation_from_returns(r, horizon=5, lookback=1500, shrink=0.5)
    assert c2.loc["a", "b"] == pytest.approx(0.5 * c.loc["a", "b"])
    np.testing.assert_allclose(np.diag(c2), 1.0)
    assert np.linalg.eigvalsh(c2.to_numpy()).min() > 0
    vols = pd.Series({"a": 0.2, "b": 0.3, "c": 0.1})
    S = covariance_from_vols(vols, c)
    np.testing.assert_allclose(np.sqrt(np.diag(S)), [0.2, 0.3, 0.1])
    with pytest.raises(ValueError):
        correlation_from_returns(r.iloc[:30], horizon=5)


# ---------------------------------------------------------------- v2: 상한이 있는 위험예산
from vol_target.risk_budget import constrained_risk_budget  # noqa: E402


def five_asset_cov():
    vol = np.array([0.35, 0.30, 0.25, 0.10, 0.05])
    c = np.full((5, 5), 0.5)
    c[3:, :3] = c[:3, 3:] = -0.1
    c[3, 4] = c[4, 3] = 0.6
    np.fill_diagonal(c, 1.0)
    return np.outer(vol, vol) * c


B5 = np.array([0.8 / 3] * 3 + [0.1, 0.1])


def test_constrained_equals_unconstrained_when_nothing_binds():
    S = five_asset_cov()
    r = constrained_risk_budget(S, B5, 0.05)
    w = risk_budget_weights(S, B5)
    np.testing.assert_allclose(r.weights, w * 0.05 / portfolio_vol(w, S), rtol=1e-9)
    np.testing.assert_allclose(r.achieved, B5, atol=1e-7)
    assert r.reached and not r.at_cap.any() and not r.gross_binding and r.max_budget_gap < 1e-6
    assert r.cash == pytest.approx(1 - r.weights.sum())
    e = constrained_risk_budget(S, None, 0.05)  # 예산이 없으면 동일위험기여
    np.testing.assert_allclose(e.achieved, 0.2, atol=1e-7)


def test_cap_binds_free_assets_keep_budget_ratios():
    S = five_asset_cov()
    r = constrained_risk_budget(S, B5, 0.076, max_weight=0.30)
    assert r.reached and r.vol == pytest.approx(0.076, rel=1e-5)
    assert list(r.at_cap) == [False, False, False, False, True] and not r.gross_binding
    assert r.weights.max() <= 0.30 + 1e-9 and r.weights.sum() <= 1.0 + 1e-9
    # 상한에 걸리지 않은 자산끼리는 위험기여 비가 예산 비와 같다 (KKT: y_i (S y)_i = c b_i)
    free = ~r.at_cap
    ratio = r.achieved[free] / B5[free]
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-4)
    assert ratio[0] > 1.0  # 못 채운 위험을 나머지가 나눠 맡는다
    assert r.achieved[4] < B5[4] - 0.02  # 상한에 걸린 자산은 예산보다 적게 기여
    assert r.max_budget_gap == pytest.approx(B5[4] - r.achieved[4])
    # 잘라서 현금으로 보내는 방식은 변동성이 목표에 못 미친다
    w = risk_budget_weights(S, B5)
    naive = np.minimum(w * 0.076 / portfolio_vol(w, S), 0.30)
    assert portfolio_vol(naive, S) < 0.076 * 0.995
    assert naive.sum() < r.weights.sum()  # 제약을 넣고 풀면 현금이 덜 남는다


def test_constrained_solution_is_optimal_for_its_objective():
    # 해가 같은 제약 아래 무작위 후보들보다 목적함수 값이 작은지 (볼록 문제의 최적성)
    S = five_asset_cov()
    r = constrained_risk_budget(S, B5, 0.12, max_weight=0.20)
    assert r.reached and r.at_cap.sum() == 2
    free = ~r.at_cap
    c = float(np.mean(r.weights[free] * (S @ r.weights)[free] / B5[free]))  # KKT 에서 c 를 되찾는다

    def obj(y):
        return 0.5 * y @ S @ y / c - B5 @ np.log(y)

    rng = np.random.default_rng(0)
    base = obj(r.weights)
    for _ in range(300):
        y = np.clip(r.weights * np.exp(rng.standard_normal(5) * 0.05), 1e-6, 0.20)
        if y.sum() <= 1.0:
            assert obj(y) >= base - 1e-9


def test_unreachable_target_is_reported():
    S = five_asset_cov()
    r = constrained_risk_budget(S, B5, 0.50, max_weight=0.25, max_gross=1.0)
    assert not r.reached and r.vol < 0.50 and r.gross_binding
    assert r.weights.sum() == pytest.approx(1.0, abs=1e-6) and r.weights.max() <= 0.25 + 1e-9
    assert r.cash == pytest.approx(0.0, abs=1e-6)
    # 레버리지 상한만 있을 때도 합이 상한을 넘지 않는다
    g = constrained_risk_budget(S, B5, 0.10, max_gross=0.5)
    assert g.weights.sum() <= 0.5 + 1e-9 and g.gross_binding
    # 종목별로 다른 상한
    v = constrained_risk_budget(S, B5, 0.07, max_weight=np.array([0.05, 1, 1, 1, 1]))
    assert v.weights[0] <= 0.05 + 1e-9 and v.at_cap[0] and v.reached
    with pytest.raises(ValueError):
        constrained_risk_budget(S, B5, -0.1)
    with pytest.raises(ValueError):
        constrained_risk_budget(S, [0.5, 0.5, 0.0, 0.0, 0.0], 0.1)
    with pytest.raises(ValueError):
        constrained_risk_budget(S, B5, 0.1, max_weight=0.0)


@pytest.mark.parametrize("seed", range(4))
def test_constrained_random_problems_satisfy_constraints(seed):
    S = random_cov(6, 40 + seed)
    rng = np.random.default_rng(seed)
    b = rng.dirichlet(np.ones(6) * 3)
    w = risk_budget_weights(S, b)
    target = 1.3 * portfolio_vol(w, S) * 0.6
    cap = 0.6 * float((w * target / portfolio_vol(w, S)).max())  # 가장 큰 종목이 반드시 걸리게
    r = constrained_risk_budget(S, b, target, max_weight=cap, max_gross=1.0)
    assert r.weights.max() <= cap * (1 + 1e-6) and r.weights.sum() <= 1.0 + 1e-8 and (r.weights > 0).all()
    assert r.at_cap.any()
    assert r.vol <= target * (1 + 1e-4)
    if r.reached:
        assert r.vol == pytest.approx(target, rel=1e-4)
    assert r.achieved.sum() == pytest.approx(1.0)
