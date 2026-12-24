"""교차 확인용 은닉 마르코프 모형 (Gaussian HMM, EM 추정).

규칙 기반 사분면(:mod:`regime`)과 따로, 같은 성장·물가 합성지수에 통계 모형을 맞춘다.
두 방법이 같은 국면을 가리키는지 보고, 어긋나면 국면 틸트를 줄인다.

모형
----
상태 k 는 사분면 4개 (goldilocks, reflation, stagflation, deflation) = (성장 상태, 물가 상태).
관측 x_t = (성장 합성지수 C_g, 물가 합성지수 C_pi).

    x_{g,t}  | 상태 ~ N( mu_g[성장 상태],  s2_g[성장 상태] )
    x_{pi,t} | 상태 ~ N( mu_pi[물가 상태], s2_pi[물가 상태] )       (상태가 주어지면 두 차원은 독립)
    P(상태_t = j | 상태_{t-1} = i) = A_ij                           (4 x 4, 제약 없음)

평균을 차원별로 묶고 부호를 제약한다: mu[상승] >= 0 >= mu[하강]. 합성지수는 0 이 중립인 모멘텀 점수라서
"상승" 상태는 평균이 양수, "하강" 상태는 음수여야 규칙 기반 사분면과 같은 것을 가리킨다. 제약이 없으면
HMM 은 "높은 편 / 낮은 편"으로 나누기 때문에, 지표가 오래 한쪽에 머문 표본에서는 둘 다 양수인 두 상태를
찾아 놓고 상승·하강이라고 부르게 된다. M 단계에서 가중평균을 0 에서 자르면 된다 (평균에 대한 목적함수가
이차식이라 잘린 값이 제약 아래의 최댓값이다).
전이행렬은 4 x 4 를 그대로 추정하므로, 규칙 기반 방식의 "두 차원은 독립" 가정을 쓰지 않는다.

추정: Baum-Welch (EM). E 단계는 척도 조정한 전진-후진 알고리즘
(Rabiner 1989, "A Tutorial on Hidden Markov Models", Proc. IEEE 77(2)),
국면 전환 모형의 필터는 Hamilton (1989, Econometrica 57(2)) 과 같은 것이다.
전이행렬에는 머무는 쪽으로 약한 사전 믿음(가상 관측)을 둔다. 표본이 짧을 때 한 번도 관측되지 않은
전이의 확률이 0으로 굳는 것을 막기 위해서다.

미래 참조 방지
--------------
- t 시점의 확률은 **필터 확률** P(상태_t | x_1..x_t) 이다. 평활 확률(미래 관측까지 쓴 값)은 쓰지 않는다.
- 모수는 ``refit_every`` 개월마다 그 시점까지의 자료로만 다시 추정한다. 다시 추정하는 달 사이에는
  직전에 추정한 모수를 고정하고 필터만 전진시킨다. 재추정 시점은 자료의 첫 달부터 센다
  (마지막 달 기준이 아니므로 자료를 잘라서 다시 돌려도 같은 값이 나온다).

한계: 합성지수는 이동평균으로 만든 값이라 자기상관이 크다. HMM 은 상태가 주어지면 관측이
독립이라고 보므로 확률이 0 과 1 쪽으로 쏠린다 (과신). 보정 점검은 :mod:`calibration` 에서 한다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import QUADRANTS, ModelParams

# 상태 순서는 QUADRANTS 와 같다: goldilocks(성장↑ 물가↓), reflation(↑↑), stagflation(↓↑), deflation(↓↓)
_G_UP = np.array([True, True, False, False])
_I_UP = np.array([False, True, True, False])
_UP = (_G_UP, _I_UP)
# 한 차원의 상승/하강 이름을 맞바꿀 때의 상태 치환
_FLIP = (np.array([3, 2, 1, 0]), np.array([1, 0, 3, 2]))
_VAR_FLOOR = 1e-3


@dataclass(frozen=True)
class HMMParams:
    mu: np.ndarray  # (2, 2): [차원, 0=상승 / 1=하강]
    var: np.ndarray  # (2, 2)
    trans: np.ndarray  # (4, 4)
    init: np.ndarray  # (4,)


@dataclass(frozen=True)
class HMMResult:
    """월별 필터 확률과 전망. 색인은 입력과 같고, 추정 전 구간은 NaN."""

    probs: pd.DataFrame  # 열: QUADRANTS + p_growth_up, p_inflation_up
    forecast: pd.DataFrame  # horizon 개월 뒤 확률 (같은 열)
    params: HMMParams | None  # 마지막으로 추정한 모수
    n_fits: int
    last_fit: pd.Timestamp | None
    horizon: int

    def expected_durations(self) -> dict[str, float]:
        """상태별 기대 지속 개월 수 1 / (1 - A_kk)."""
        if self.params is None:
            return {}
        stay = np.clip(np.diag(self.params.trans), 0.0, 1.0 - 1e-9)
        return {q: float(1.0 / (1.0 - s)) for q, s in zip(QUADRANTS, stay)}


def initial_params(x: np.ndarray) -> HMMParams:
    """0 위·아래의 평균으로 시작한다. 전이행렬은 차원별 유지 확률 0.93 의 곱."""
    mu, var = np.empty((2, 2)), np.empty((2, 2))
    for d in range(2):
        col = x[:, d]
        hi, lo = col[col >= 0], col[col < 0]
        spread = max(col.std(), 0.1)
        mu[d, 0] = hi.mean() if len(hi) else 0.5 * spread
        mu[d, 1] = lo.mean() if len(lo) else -0.5 * spread
        var[d, :] = max(col.var() / 2.0, _VAR_FLOOR)
    stay = 0.93
    trans = np.empty((4, 4))
    for i in range(4):
        for j in range(4):
            pg = stay if _G_UP[i] == _G_UP[j] else 1 - stay
            pi = stay if _I_UP[i] == _I_UP[j] else 1 - stay
            trans[i, j] = pg * pi
    return HMMParams(mu, var, trans, np.full(4, 0.25))


def emission(x: np.ndarray, p: HMMParams) -> np.ndarray:
    """관측 로그밀도 log b[t, k]. 쓰는 쪽에서 행 최댓값을 뺀 뒤 지수화한다 (언더플로 방지)."""
    logb = np.zeros((len(x), 4))
    for d, up in enumerate(_UP):
        idx = np.where(up, 0, 1)
        mu, var = p.mu[d, idx], p.var[d, idx]
        logb += -0.5 * (np.log(2 * np.pi * var)[None, :] + (x[:, d, None] - mu[None, :]) ** 2 / var[None, :])
    return logb


def forward(x: np.ndarray, p: HMMParams) -> tuple[np.ndarray, np.ndarray, float]:
    """전진 알고리즘. (필터 확률 alpha[t], 척도 c[t], 로그우도)."""
    logb = emission(x, p)
    shift = logb.max(axis=1)
    b = np.exp(logb - shift[:, None])
    n = len(x)
    alpha = np.empty((n, 4))
    c = np.empty(n)
    a = p.init * b[0]
    c[0] = a.sum()
    alpha[0] = a / c[0]
    trans = p.trans
    for t in range(1, n):
        a = (alpha[t - 1] @ trans) * b[t]
        c[t] = a.sum()
        alpha[t] = a / c[t]
    return alpha, c, float(np.log(c).sum() + shift.sum())


def _backward(x: np.ndarray, p: HMMParams, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    logb = emission(x, p)
    b = np.exp(logb - logb.max(axis=1)[:, None])
    n = len(x)
    beta = np.empty((n, 4))
    beta[-1] = 1.0
    trans = p.trans
    for t in range(n - 2, -1, -1):
        beta[t] = (trans @ (b[t + 1] * beta[t + 1])) / c[t + 1]
    return beta, b


def _relabel(p: HMMParams) -> HMMParams:
    """mu[상승] >= mu[하강] 이 되게 상태 이름을 맞춘다 (거꾸로 된 시작점에서 출발했을 때의 안전장치)."""
    mu, var, trans, init = p.mu.copy(), p.var.copy(), p.trans.copy(), p.init.copy()
    for d in range(2):
        if mu[d, 0] < mu[d, 1]:
            mu[d] = mu[d, ::-1]
            var[d] = var[d, ::-1]
            perm = _FLIP[d]
            trans = trans[np.ix_(perm, perm)]
            init = init[perm]
    return HMMParams(mu, var, trans, init)


def em_step(x: np.ndarray, p: HMMParams, stay_prior: float) -> tuple[HMMParams, float]:
    """EM 한 번. (새 모수, 갱신 전 모수의 로그우도)."""
    alpha, c, loglik = forward(x, p)
    beta, b = _backward(x, p, c)
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    # xi 합: sum_t alpha[t,i] A[i,j] b[t+1,j] beta[t+1,j] / c[t+1]
    xi = p.trans * (alpha[:-1].T @ (b[1:] * beta[1:] / c[1:, None]))
    prior = np.full((4, 4), 0.05 * stay_prior) + np.eye(4) * 0.95 * stay_prior
    trans = xi + prior
    trans /= trans.sum(axis=1, keepdims=True)
    mu, var = np.empty((2, 2)), np.empty((2, 2))
    for d, up in enumerate(_UP):
        total_var = max(x[:, d].var(), _VAR_FLOOR)
        for k, mask in enumerate((up, ~up)):
            w = gamma[:, mask].sum(axis=1)
            sw = w.sum()
            if sw < 1e-8:  # 그 상태에 관측이 사실상 없으면 이전 값을 둔다
                mu[d, k], var[d, k] = p.mu[d, k], p.var[d, k]
                continue
            m = float(w @ x[:, d]) / sw
            mu[d, k] = max(m, 0.0) if k == 0 else min(m, 0.0)  # 부호 제약: 상승 >= 0 >= 하강
            var[d, k] = max(float(w @ (x[:, d] - mu[d, k]) ** 2) / sw, 0.01 * total_var)
    init = 0.5 * gamma[0] + 0.5 * 0.25
    return _relabel(HMMParams(mu, var, trans, init / init.sum())), loglik


def fit_em(x: np.ndarray, start: HMMParams | None, n_iter: int, stay_prior: float, tol: float = 1e-6) -> HMMParams:
    """Baum-Welch. ``start`` 가 없으면 :func:`initial_params` 에서 시작한다."""
    p = start if start is not None else initial_params(x)
    prev = -np.inf
    for _ in range(n_iter):
        p, loglik = em_step(x, p, stay_prior)
        if abs(loglik - prev) < tol * max(1.0, abs(loglik)):
            break
        prev = loglik
    return p


def _columns(alpha: np.ndarray) -> np.ndarray:
    return np.column_stack([alpha, alpha[:, _G_UP].sum(axis=1), alpha[:, _I_UP].sum(axis=1)])


_CACHE: dict[tuple, HMMResult] = {}
_COLS = [*QUADRANTS, "p_growth_up", "p_inflation_up"]


def recursive_hmm(obs: pd.DataFrame, params: ModelParams) -> HMMResult:
    """미래 참조 없이 월별 필터 확률을 만든다.

    Parameters
    ----------
    obs : 열 ``growth``, ``inflation`` (평활 전 합성지수), 월말 색인. 값이 없는 달은 건너뛴다.
    """
    empty = pd.DataFrame(np.nan, index=obs.index, columns=_COLS)
    valid = obs[["growth", "inflation"]].dropna()
    x = np.ascontiguousarray(valid.to_numpy(dtype=float))
    n = len(x)
    if not params.enabled or n < params.min_obs:
        return HMMResult(empty, empty.copy(), None, 0, None, params.forecast_horizon)
    key = (x.tobytes(), tuple(valid.index.asi8[[0, -1]]), params)
    if key in _CACHE:
        cached = _CACHE[key]
        return HMMResult(cached.probs.reindex(obs.index), cached.forecast.reindex(obs.index), cached.params,
                         cached.n_fits, cached.last_fit, cached.horizon)

    filt = np.full((n, 6), np.nan)
    fcst = np.full((n, 6), np.nan)
    p: HMMParams | None = None
    fits, last = 0, None
    for start in range(params.min_obs - 1, n, params.refit_every):
        end = min(start + params.refit_every, n)
        p = fit_em(x[: start + 1], p, params.em_iter_first if p is None else params.em_iter_update, params.stay_prior)
        fits, last = fits + 1, valid.index[start]
        alpha, _, _ = forward(x[:end], p)
        block = alpha[start:end]
        filt[start:end] = _columns(block)
        fcst[start:end] = _columns(block @ np.linalg.matrix_power(p.trans, params.forecast_horizon))
    probs = pd.DataFrame(filt, index=valid.index, columns=_COLS)
    forecast = pd.DataFrame(fcst, index=valid.index, columns=_COLS)
    result = HMMResult(probs, forecast, p, fits, last, params.forecast_horizon)
    if len(_CACHE) > 32:
        _CACHE.clear()
    _CACHE[key] = result
    return HMMResult(probs.reindex(obs.index), forecast.reindex(obs.index), p, fits, last, params.forecast_horizon)


def disagreement(rule_probs: pd.DataFrame, hmm_probs: pd.DataFrame) -> pd.DataFrame:
    """규칙 기반과 HMM 이 방향에서 얼마나 어긋나는가 (차원별, 0~1).

    차원 d 에서 두 방법의 P(상승) 을 p, q 라 하면
        불일치_d = max(0, -(2p - 1)(2q - 1))
    같은 쪽(둘 다 0.5 위 또는 아래)이면 0 이고, 반대쪽이면 두 방법이 각자 확신하는 만큼 커진다.
    확률 분포의 거리(총변동거리 등)를 쓰지 않는 이유: HMM 의 필터 확률은 0 과 1 쪽으로 쏠리고 규칙 기반 점수는
    완만해서, 같은 국면을 가리켜도 분포 거리는 크게 나온다.

    열: growth, inflation, overall (= 두 차원 중 큰 값). HMM 이 없는 달은 NaN.
    """
    hmm = hmm_probs.reindex(rule_probs.index)
    out = {}
    for dim, col in (("growth", "p_growth_up"), ("inflation", "p_inflation_up")):
        out[dim] = (-(2.0 * rule_probs[col] - 1.0) * (2.0 * hmm[col] - 1.0)).clip(lower=0.0)
    frame = pd.DataFrame(out)
    frame["overall"] = frame[["growth", "inflation"]].max(axis=1, skipna=False)
    return frame


def tilt_scale(overall: pd.Series, shrink: float) -> pd.Series:
    """국면 틸트에 곱하는 값 1 - shrink * 불일치. HMM 이 없는 달은 1."""
    return (1.0 - shrink * overall).fillna(1.0).clip(0.0, 1.0).rename("tilt_scale")
