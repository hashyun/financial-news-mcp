"""교차 확인용 HMM: EM 이 맞게 도는지, 필터 확률에 미래 정보가 들어가지 않는지."""

import numpy as np
import pandas as pd
import pytest

from macro_regime_taa.config import QUADRANTS, load_config
from macro_regime_taa.hmm import (
    HMMParams,
    disagreement,
    em_step,
    fit_em,
    forward,
    initial_params,
    recursive_hmm,
    tilt_scale,
)

MP = load_config().model
G_UP = np.array([True, True, False, False])
I_UP = np.array([False, True, True, False])


def _simulate(n=360, seed=0, stay=0.95, mu=0.8, sd=0.5):
    """성장·물가 상태가 따로 도는 4-상태 세계. (관측, 상태 번호)."""
    rng = np.random.default_rng(seed)
    g = np.empty(n, dtype=bool)
    i = np.empty(n, dtype=bool)
    g[0], i[0] = True, False
    for t in range(1, n):
        g[t] = g[t - 1] if rng.random() < stay else not g[t - 1]
        i[t] = i[t - 1] if rng.random() < stay else not i[t - 1]
    x = np.column_stack([np.where(g, mu, -mu), np.where(i, mu, -mu)]) + rng.normal(0, sd, (n, 2))
    state = np.where(g, np.where(i, 1, 0), np.where(i, 2, 3))
    return x, state


def _obs(x, start="1996-01-31") -> pd.DataFrame:
    return pd.DataFrame(x, index=pd.date_range(start, periods=len(x), freq="ME"), columns=["growth", "inflation"])


def test_forward_gives_proper_probabilities():
    x, _ = _simulate(120)
    alpha, c, loglik = forward(x, initial_params(x))
    assert alpha.shape == (120, 4)
    assert np.allclose(alpha.sum(axis=1), 1.0) and (alpha >= 0).all()
    assert np.isfinite(loglik) and (c > 0).all()


def test_em_increases_the_likelihood():
    """사전 믿음이 없으면(stay_prior=0) EM 은 우도를 줄이지 않는다 (Baum-Welch 의 기본 성질)."""
    x, _ = _simulate(240, seed=1)
    p = initial_params(x)
    logliks = []
    for _ in range(25):
        p, ll = em_step(x, p, stay_prior=0.0)
        logliks.append(ll)
    assert (np.diff(logliks) > -1e-6).all()
    assert logliks[-1] > logliks[0] + 1.0


def test_em_recovers_states_and_parameters():
    x, state = _simulate(480, seed=2)
    p = fit_em(x, None, 100, MP.stay_prior)
    assert p.mu[0, 0] > p.mu[0, 1] and p.mu[1, 0] > p.mu[1, 1]  # 이름 고정: 상승 평균 > 하강 평균
    assert p.mu[:, 0] == pytest.approx([0.8, 0.8], abs=0.15) and p.mu[:, 1] == pytest.approx([-0.8, -0.8], abs=0.15)
    assert np.allclose(p.trans.sum(axis=1), 1.0)
    assert (np.diag(p.trans) > 0.8).all()  # 0.95^2 = 0.90 근처
    alpha, _, _ = forward(x, p)
    assert (alpha.argmax(axis=1) == state).mean() > 0.85


def test_labels_are_fixed_even_from_a_reversed_start():
    """평균을 거꾸로 준 시작점에서 출발해도 '상승' 상태의 평균이 더 크게 끝난다."""
    x, state = _simulate(360, seed=3)
    good = initial_params(x)
    flipped = HMMParams(good.mu[:, ::-1].copy(), good.var.copy(), good.trans.copy(), good.init.copy())
    p = fit_em(x, flipped, 60, MP.stay_prior)
    assert (p.mu[:, 0] > p.mu[:, 1]).all()
    alpha, _, _ = forward(x, p)
    assert (alpha.argmax(axis=1) == state).mean() > 0.8


def test_recursive_output_shape_and_schedule():
    x, _ = _simulate(200, seed=4)
    obs = _obs(x)
    res = recursive_hmm(obs, MP)
    assert list(res.probs.columns) == [*QUADRANTS, "p_growth_up", "p_inflation_up"]
    first = MP.min_obs - 1
    assert res.probs.iloc[:first].isna().all().all() and res.probs.iloc[first:].notna().all().all()
    rows = res.probs.iloc[first:]
    assert np.allclose(rows[list(QUADRANTS)].sum(axis=1), 1.0)
    assert np.allclose(rows["p_growth_up"], rows[["goldilocks", "reflation"]].sum(axis=1))
    assert np.allclose(rows["p_inflation_up"], rows[["reflation", "stagflation"]].sum(axis=1))
    assert res.n_fits == len(range(first, 200, MP.refit_every))
    assert res.last_fit == obs.index[first + (res.n_fits - 1) * MP.refit_every]
    assert np.allclose(res.forecast.iloc[first:][list(QUADRANTS)].sum(axis=1), 1.0)
    assert set(res.expected_durations()) == set(QUADRANTS)


def test_too_little_history_gives_no_model():
    x, _ = _simulate(MP.min_obs - 1)
    res = recursive_hmm(_obs(x), MP)
    assert res.params is None and res.n_fits == 0 and res.probs.isna().all().all()
    off = load_config(None, {"model": {"enabled": False}}).model
    assert recursive_hmm(_obs(_simulate(200)[0]), off).params is None


def test_filtered_probabilities_do_not_use_the_future():
    """T 뒤의 관측을 아무리 바꿔도 T 까지의 확률은 그대로다 (평활 확률이었다면 달라진다)."""
    x, _ = _simulate(260, seed=5)
    T = 180
    changed = x.copy()
    changed[T + 1:] = np.random.default_rng(9).normal(0, 3.0, changed[T + 1:].shape)
    a, b = recursive_hmm(_obs(x), MP), recursive_hmm(_obs(changed), MP)
    pd.testing.assert_frame_equal(a.probs.iloc[: T + 1], b.probs.iloc[: T + 1])
    pd.testing.assert_frame_equal(a.forecast.iloc[: T + 1], b.forecast.iloc[: T + 1])
    assert not np.allclose(a.probs.iloc[T + 1:].to_numpy(), b.probs.iloc[T + 1:].to_numpy())
    # 검정력: T 시점의 관측을 바꾸면 T 의 확률은 달라진다
    bumped = x.copy()
    bumped[T] = -bumped[T] * 3
    c = recursive_hmm(_obs(bumped), MP)
    assert not np.allclose(a.probs.iloc[T].to_numpy(), c.probs.iloc[T].to_numpy())
    pd.testing.assert_frame_equal(a.probs.iloc[:T], c.probs.iloc[:T])


@pytest.mark.parametrize("cut", [75, 131, 200])
def test_truncated_run_equals_prefix_of_full_run(cut):
    """자료를 cut 개월에서 잘라 다시 추정해도 전체 실행의 앞부분과 같다 (재추정 시점이 첫 달 기준이라서)."""
    x, _ = _simulate(260, seed=6)
    full = recursive_hmm(_obs(x), MP)
    part = recursive_hmm(_obs(x[:cut]), MP)
    pd.testing.assert_frame_equal(part.probs, full.probs.iloc[:cut])
    pd.testing.assert_frame_equal(part.forecast, full.forecast.iloc[:cut])


def test_parameters_at_t_come_from_data_up_to_the_last_refit():
    """재추정 사이의 달에는 직전 재추정 모수로 필터만 돌린다: 직접 계산한 값과 같다."""
    x, _ = _simulate(150, seed=7)
    res = recursive_hmm(_obs(x), MP)
    first = MP.min_obs - 1
    p0 = fit_em(x[: first + 1], None, MP.em_iter_first, MP.stay_prior)
    t = first + MP.refit_every - 1  # 두 번째 재추정 직전 달
    alpha, _, _ = forward(x[: t + 1], p0)
    assert res.probs.iloc[t][list(QUADRANTS)].to_numpy(dtype=float) == pytest.approx(alpha[-1])


def test_leading_missing_rows_are_skipped():
    x, _ = _simulate(150, seed=8)
    obs = _obs(x)
    obs.iloc[:10] = np.nan
    res = recursive_hmm(obs, MP)
    assert res.probs.index.equals(obs.index)
    assert res.probs.iloc[: 10 + MP.min_obs - 1].isna().all().all()
    assert res.probs.iloc[10 + MP.min_obs - 1:].notna().all().all()


def test_disagreement_measures_direction_not_sharpness():
    idx = pd.date_range("2020-01-31", periods=4, freq="ME")
    rule = pd.DataFrame({"p_growth_up": [0.7, 0.7, 0.9, 0.5], "p_inflation_up": [0.3, 0.3, 0.2, 0.5]}, index=idx)
    hmm = pd.DataFrame({"p_growth_up": [1.0, 0.0, 0.0, 0.0], "p_inflation_up": [0.0, 0.0, 1.0, np.nan]}, index=idx)
    d = disagreement(rule, hmm)
    assert d.loc[idx[0], "overall"] == 0.0  # 같은 쪽이면 HMM 이 더 확신해도 불일치가 아니다
    assert d.loc[idx[1], "growth"] == pytest.approx(0.4) and d.loc[idx[1], "inflation"] == 0.0
    assert d.loc[idx[2], "overall"] == pytest.approx(0.8)  # 둘 다 확신하면서 반대
    assert np.isnan(d.loc[idx[3], "overall"])
    scale = tilt_scale(d["overall"], 0.5)
    assert list(scale.round(6)) == [1.0, 0.8, 0.6, 1.0]  # HMM 이 없는 달은 줄이지 않는다
    assert (tilt_scale(d["overall"], 0.0) == 1.0).all()


def test_pipeline_shrinks_tilt_only_when_models_disagree(signals, cfg):
    scale, dis = signals.target.tilt_scale, signals.disagreement["overall"]
    live = dis.dropna().index
    assert len(live) > 150
    assert np.allclose(scale.loc[live], 1 - cfg.model.disagreement_shrink * dis.loc[live])
    assert (scale.loc[dis.isna()] == 1.0).all()
    assert scale.min() >= 1 - cfg.model.disagreement_shrink - 1e-12 and (scale < 1).any()
    agree = dis.loc[live] == 0
    assert agree.mean() > 0.5  # 합성 세계에서는 대부분의 달에 같은 방향을 가리킨다


def test_hmm_beats_chance_on_the_synthetic_world(signals, data):
    probs = signals.model.probs.dropna()
    truth = data.true_regime.reindex(probs.index)
    growth = ((probs["p_growth_up"] > 0.5) == truth.isin(["goldilocks", "reflation"])).mean()
    inflation = ((probs["p_inflation_up"] > 0.5) == truth.isin(["reflation", "stagflation"])).mean()
    # 이 시드는 물가 합성지수가 0 근처에 오래 머물러 HMM 이 약하다 (58%). 무작위(50%)보다 나은지만 본다.
    assert growth > 0.6 and inflation > 0.55 and (growth + inflation) / 2 > 0.6


def test_means_respect_the_sign_constraint(signals):
    """상승 상태의 평균은 0 이상, 하강 상태의 평균은 0 이하 (합성지수의 중립점 0 에 맞춘다)."""
    p = signals.model.params
    assert (p.mu[:, 0] >= 0).all() and (p.mu[:, 1] <= 0).all()
    x = np.column_stack([np.linspace(0.5, 2.0, 120), np.linspace(1.0, 3.0, 120)])  # 전부 양수인 표본
    q = fit_em(x, None, 40, MP.stay_prior)
    assert (q.mu[:, 1] <= 0).all()  # '낮은 편'을 하강이라고 부르지 않는다
    alpha, _, _ = forward(x, q)
    assert (alpha[:, [0, 3]].sum(axis=1) < 0.5).mean() > 0.7  # 물가는 대부분의 달에 상승 상태로 읽힌다
