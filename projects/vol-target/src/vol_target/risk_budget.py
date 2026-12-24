"""위험예산(risk budgeting) 비중: 동일위험기여(ERC)와 사용자 지정 예산. 롱온리."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize


def portfolio_vol(weights: np.ndarray, cov: np.ndarray) -> float:
    """sigma_p = sqrt(w' S w)."""
    w = np.asarray(weights, dtype=float)
    return float(np.sqrt(max(w @ np.asarray(cov) @ w, 0.0)))


def risk_contributions(weights: np.ndarray, cov: np.ndarray, normalize: bool = True) -> np.ndarray:
    """위험기여 RC_i = w_i (S w)_i / sigma_p. 합은 sigma_p (오일러 분해).

    normalize=True 면 합이 1이 되게 나눈다.
    """
    w = np.asarray(weights, dtype=float)
    cov = np.asarray(cov, dtype=float)
    sig = portfolio_vol(w, cov)
    if sig == 0:
        return np.zeros_like(w)
    rc = w * (cov @ w) / sig
    return rc / sig if normalize else rc


def risk_budget_weights(
    cov: np.ndarray | pd.DataFrame,
    budgets: np.ndarray | None = None,
    tol: float = 1e-10,
    max_iter: int = 10_000,
) -> np.ndarray:
    """위험기여 비율이 budgets 와 같아지는 롱온리 비중 (합 1).

    Spinu (2013), "An algorithm for computing risk parity weights" 의 볼록 문제
        min_y  0.5 y' S y - sum_i b_i ln y_i,   y > 0
    를 좌표별로 푼다. y_i 에 대한 1계 조건 S_ii y_i^2 + c_i y_i - b_i = 0 (c_i = sum_{j != i} S_ij y_j) 의 양근
        y_i = (-c_i + sqrt(c_i^2 + 4 S_ii b_i)) / (2 S_ii)
    을 순환 갱신한다 (Griveau-Billion, Richard & Roncalli 2013, cyclical coordinate descent).
    해에서 y_i (S y)_i = b_i 이므로 w = y / sum(y) 의 위험기여 비율이 b 가 된다.
    목적함수가 강볼록이라 S 가 양의 정부호이면 해는 유일하다. budgets=None 이면 동일위험기여
    (Maillard, Roncalli & Teiletche 2010, J. Portfolio Management 36(4)).
    """
    S = np.asarray(cov, dtype=float)
    n = S.shape[0]
    if S.shape != (n, n):
        raise ValueError("cov는 정방행렬이어야 합니다")
    b = np.full(n, 1.0 / n) if budgets is None else np.asarray(budgets, dtype=float)
    if len(b) != n or np.any(b <= 0):
        raise ValueError("budgets는 자산 수와 길이가 같고 모두 양수여야 합니다")
    b = b / b.sum()
    d = np.sqrt(np.diag(S))
    if np.any(d <= 0):
        raise ValueError("분산이 0 이하인 자산이 있습니다")
    C = S / np.outer(d, d)  # 상관행렬에서 풀고 변동성으로 되돌린다 (척도 무관)
    y = np.sqrt(b)
    for _ in range(max_iter):
        y_old = y.copy()
        for i in range(n):
            c = C[i] @ y - C[i, i] * y[i]
            y[i] = (-c + np.sqrt(c * c + 4.0 * C[i, i] * b[i])) / (2.0 * C[i, i])
        if np.max(np.abs(y - y_old)) < tol:
            break
    w = y / d
    return w / w.sum()


@dataclass
class ConstrainedBudget:
    weights: np.ndarray        # 전체 자산 대비 비중 (나머지는 현금)
    vol: float                 # 이 비중의 포트폴리오 변동성
    target_vol: float
    reached: bool              # 목표 변동성에 도달했는지 (못 했으면 상한 때문에 그 아래)
    budgets: np.ndarray        # 목표 위험예산 (합 1)
    achieved: np.ndarray       # 실제 위험기여 비율 (합 1)
    at_cap: np.ndarray         # 종목별 상한에 걸린 자산 (bool)
    gross_binding: bool        # 위험자산 합 상한에 걸렸는지
    cash: float                # 1 - 비중 합

    @property
    def max_budget_gap(self) -> float:
        """목표 예산과 실제 위험기여의 가장 큰 차이."""
        return float(np.max(np.abs(self.achieved - self.budgets)))


def _solve_box(S: np.ndarray, b: np.ndarray, c: float, upper: np.ndarray, max_gross: float, y0: np.ndarray) -> np.ndarray:
    """min_y 0.5 y'Sy / c - sum_i b_i ln y_i,  0 < y_i <= upper_i, sum y <= max_gross (볼록, SLSQP)."""

    def obj(y: np.ndarray) -> float:
        return 0.5 * float(y @ S @ y) / c - float(b @ np.log(y))

    def grad(y: np.ndarray) -> np.ndarray:
        return S @ y / c - b / y

    lo = 1e-10
    cons = [{"type": "ineq", "fun": lambda y: max_gross - y.sum(), "jac": lambda y: -np.ones(len(y))}]
    y0 = np.clip(y0, lo, upper)
    if y0.sum() > max_gross:
        y0 = y0 * max_gross / y0.sum()
    res = minimize(obj, y0, jac=grad, method="SLSQP", bounds=[(lo, float(u)) for u in upper], constraints=cons,
                   options={"maxiter": 500, "ftol": 1e-15})
    y = np.clip(res.x, lo, upper)
    if y.sum() > max_gross:
        y = y * max_gross / y.sum()
    return y


def constrained_risk_budget(
    cov: np.ndarray | pd.DataFrame,
    budgets: np.ndarray | None,
    target_vol: float,
    max_weight: float | np.ndarray | None = None,
    max_gross: float = 1.0,
    tol: float = 1e-7,
) -> ConstrainedBudget:
    """종목별 상한과 위험자산 합 상한이 있을 때의 위험예산 비중. 현금은 1 - 합으로 명시적으로 남는다.

    상한이 없을 때 Spinu (2013) 의 문제 min 0.5 y'Sy - c sum b_i ln y_i 의 해는 y_i (S y)_i = c b_i 를 만족하고
    y'Sy = c 이므로, c = (목표 변동성)^2 으로 두면 위험예산 비중이 바로 목표 변동성 크기로 나온다.
    여기에 상자 제약 0 < y_i <= u_i 와 sum y <= L 을 넣은 문제를 그대로 푼다
    (Richard & Roncalli 2019, "Constrained risk budgeting portfolios", arXiv:1902.05710 과 같은 로그장벽 꼴).
    KKT 조건에서 상한에 걸리지 않은 자산은 y_i (S y)_i = c b_i 이므로 (합 제약이 안 걸렸을 때) 서로 간의
    위험기여 비가 예산 비와 같게 유지되고, 상한에 걸린 자산만 예산보다 적게 기여한다.

    상한이 걸리면 변동성이 목표보다 낮아지므로, c 를 키워 가며 (1차원 근 찾기) 변동성이 목표에 닿는 해를 찾는다.
    즉 상한에 걸린 자산이 못 채운 위험을 나머지가 예산 비율대로 나눠 맡는다. 위험자산 합 상한(max_gross)이 걸리면
    해는 ``max_gross * budgets`` (자본 비중 = 위험예산)로 수렴하고 거기서 멈춘다. 이 점은 그 제약 아래의 변동성 최대점이 아니다:
    예산 비율을 버리고 변동성 큰 자산을 늘리면 변동성을 더 올릴 수 있고, 이 점에서 실제 위험기여도 예산과 다르다
    (독립 검수 2026-12, 예: 변동성 20%/5%, 예산 0.8/0.2, 합 상한 1, 목표 18% → (0.80, 0.20) 에서 16.2%). 그렇게 멈추면
    그 해를 돌려주고 reached=False 로 표시한다. 상한을 넘는 부분을 잘라 현금으로 보내는 방식과 달리
    "목표 대비 실제 위험기여"를 같이 돌려준다.
    """
    S = np.asarray(cov, dtype=float)
    n = S.shape[0]
    b = np.full(n, 1.0 / n) if budgets is None else np.asarray(budgets, dtype=float)
    if len(b) != n or np.any(b <= 0):
        raise ValueError("budgets는 자산 수와 길이가 같고 모두 양수여야 합니다")
    b = b / b.sum()
    if target_vol <= 0 or max_gross <= 0:
        raise ValueError("target_vol 과 max_gross 는 양수여야 합니다")
    upper = np.full(n, float(max_gross)) if max_weight is None else np.minimum(np.broadcast_to(np.asarray(max_weight, dtype=float), (n,)), max_gross)
    if np.any(upper <= 0):
        raise ValueError("max_weight 는 양수여야 합니다")

    w_free = risk_budget_weights(S, b)
    y_free = w_free * target_vol / portfolio_vol(w_free, S)  # 제약이 없을 때의 해

    def finish(y: np.ndarray) -> ConstrainedBudget:
        vol = portfolio_vol(y, S)
        return ConstrainedBudget(
            weights=y, vol=vol, target_vol=target_vol, reached=bool(vol >= target_vol * (1.0 - 1e-4)), budgets=b,
            achieved=risk_contributions(y, S), at_cap=y >= upper * (1.0 - 1e-6),
            gross_binding=bool(y.sum() >= max_gross * (1.0 - 1e-6)), cash=float(1.0 - y.sum()),
        )

    if np.all(y_free <= upper * (1.0 + 1e-12)) and y_free.sum() <= max_gross * (1.0 + 1e-12):
        return finish(y_free)

    c0 = target_vol**2
    cache: dict[float, np.ndarray] = {}

    def solve(log_c: float) -> np.ndarray:
        if log_c not in cache:
            c = float(np.exp(log_c))
            cache[log_c] = _solve_box(S, b, c, upper, max_gross, y_free * np.sqrt(c / c0))
        return cache[log_c]

    def gap(log_c: float) -> float:
        return portfolio_vol(solve(log_c), S) - target_vol

    lo = np.log(c0)
    if gap(lo) >= -tol * target_vol:
        return finish(solve(lo))
    hi = lo
    for _ in range(40):  # c 를 4배씩 키운다. 2^80 배까지 가도 못 닿으면 제약이 전부 걸린 것
        hi += np.log(4.0)
        if gap(hi) >= 0:
            break
        if np.allclose(solve(hi), solve(hi - np.log(4.0)), rtol=1e-7, atol=1e-10):
            return finish(solve(hi))
    else:
        return finish(solve(hi))
    root = brentq(gap, lo, hi, xtol=1e-10, rtol=1e-12, maxiter=200)
    return finish(solve(root))


def correlation_from_returns(
    returns: pd.DataFrame, horizon: int = 5, lookback: int = 756, shrink: float = 0.1
) -> pd.DataFrame:
    """상관행렬 추정.

    서로 다른 시장(한국·미국)은 거래 시간이 달라 일간 수익률 상관이 낮게 나온다. 그래서 공통 거래일의
    로그수익률을 `horizon`일씩 겹치지 않게 더한 뒤 표본상관을 구한다. 표본오차를 줄이려고
    단위행렬 쪽으로 `shrink` 만큼 줄인다 (선형 축소의 가장 단순한 형태; Ledoit & Wolf 2004 의 최적 강도는 쓰지 않음).
    """
    r = returns.dropna().iloc[-lookback:]
    if horizon > 1:
        k = len(r) // horizon
        r = r.iloc[len(r) - k * horizon :]
        grp = np.repeat(np.arange(k), horizon)
        r = r.groupby(grp).sum()
    if len(r) < 20:
        raise ValueError("상관 추정에 쓸 공통 표본이 부족합니다")
    c = r.corr().to_numpy()
    c = (1.0 - shrink) * c + shrink * np.eye(len(c))
    return pd.DataFrame(c, index=returns.columns, columns=returns.columns)


def covariance_from_vols(vols: pd.Series, corr: pd.DataFrame) -> pd.DataFrame:
    """S = D C D, D = diag(예측 변동성)."""
    v = vols.reindex(corr.index).to_numpy(dtype=float)
    return pd.DataFrame(np.outer(v, v) * corr.to_numpy(), index=corr.index, columns=corr.columns)
