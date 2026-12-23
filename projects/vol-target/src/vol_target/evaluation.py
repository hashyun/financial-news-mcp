"""예측 평가: 워크포워드 표본외 예측(다기간), QLIKE, MSE, Mincer-Zarnowitz, Diebold-Mariano,
Model Confidence Set, 표본외에서 배운 결합 가중치."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .estimators import daily_variance_proxy
from .models import VolModel


def walk_forward(
    model: VolModel,
    ohlc: pd.DataFrame,
    h: int | Sequence[int] = 1,
    min_train: int = 750,
    refit_every: int = 63,
    window: int | None = None,
) -> pd.Series | pd.DataFrame:
    """표본외 분산 예측 (t 시점에 만든 t+1..t+h 평균 일간 분산).

    `refit_every` 거래일마다 그 시점까지의 자료로만 모수를 다시 추정하고 (window가 있으면 최근 window일),
    그 사이에는 모수를 고정한 채 필터만 굴린다. 따라서 모든 예측은 예측 시점 이전 자료만 쓴다.
    h 가 정수면 Series, 여러 개면 열이 h 인 DataFrame 을 돌려준다 (추정은 한 번만 한다).
    """
    n = len(ohlc)
    if n <= min_train:
        raise ValueError("표본이 min_train보다 짧습니다")
    hs = [int(h)] if np.isscalar(h) else [int(x) for x in h]
    pieces: dict[int, list[pd.Series]] = {k: [] for k in hs}
    for start in range(min_train, n, refit_every):
        lo = 0 if window is None else max(0, start - window)
        end = min(start + refit_every, n)
        model.fit(ohlc.iloc[lo:start])
        model.update(ohlc.iloc[lo:end])
        # 예측 시점: start-1 .. end-2 (ohlc 행 위치)
        dates = ohlc.index[start - 1 : end - 1]
        for k in hs:
            pieces[k].append(model.variance_history(k).reindex(dates))
    if np.isscalar(h):
        return pd.concat(pieces[hs[0]]).dropna().rename(model.name)
    return pd.concat({k: pd.concat(v) for k, v in pieces.items()}, axis=1).dropna()


def realized_target(ohlc: pd.DataFrame, h: int = 1, proxy: str = "sq") -> pd.Series:
    """예측 시점 t 기준 실현값: t+1..t+h 일간 분산 대용치의 평균."""
    v = daily_variance_proxy(ohlc, proxy)
    fwd = v.rolling(h).mean().shift(-h)
    return fwd.dropna().rename("realized")


# --------------------------------------------------------------------------
# 손실함수
# --------------------------------------------------------------------------
def qlike(realized: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """QLIKE 손실 L = log f + y / f  (y: 실현 분산 대용치, f: 분산 예측).

    Patton (2011), J. Econometrics 160(1): 대용치에 잡음이 있어도 (조건부 불편이면) 모형 순위가
    유지되는 손실함수 족에 MSE와 QLIKE가 들어간다. y/f - log(y/f) - 1 꼴과는 f 와 무관한 항만
    다르므로 순위와 DM 검정은 같다. 수익률이 정확히 0 인 날(y = 0)에도 유한한 이 꼴을 쓴다.
    """
    y = np.asarray(realized, dtype=float)
    f = np.asarray(forecast, dtype=float)
    return np.log(f) + y / f


def qlike_norm(realized: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """QLIKE 의 표준형 y/f - log(y/f) - 1 >= 0 (f = y 에서 0). `qlike` 와는 f 와 무관한 항만 다르다.

    y 가 0 이면 로그가 발산하므로 표본 평균의 1e-6 배를 바닥으로 둔다 (h일 실현분산에서는 거의 걸리지 않는다).
    """
    y = np.asarray(realized, dtype=float)
    f = np.asarray(forecast, dtype=float)
    y = np.maximum(y, 1e-6 * np.nanmean(y))
    ratio = y / f
    return ratio - np.log(ratio) - 1.0


def mse(realized: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """분산 단위 제곱오차."""
    return (np.asarray(realized, dtype=float) - np.asarray(forecast, dtype=float)) ** 2


LOSSES = {"qlike": qlike, "qlike_norm": qlike_norm, "mse": mse}


# --------------------------------------------------------------------------
# Mincer-Zarnowitz
# --------------------------------------------------------------------------
@dataclass
class MZResult:
    intercept: float
    slope: float
    r2: float
    wald_p: float  # H0: intercept = 0, slope = 1
    nobs: int


def mincer_zarnowitz(realized: pd.Series, forecast: pd.Series, h: int = 1, hac_lags: int | None = None) -> MZResult:
    """Mincer & Zarnowitz (1969) 회귀 y_t = a + b f_t + u_t, H0: a = 0, b = 1 의 결합 Wald 검정.

    표준오차는 Newey & West (1987) HAC. 분산 예측에의 적용은 Andersen & Bollerslev (1998), Int. Econ. Rev. 39(4).
    """
    import statsmodels.api as sm

    df = pd.concat([realized.rename("y"), forecast.rename("f")], axis=1).dropna()
    n = len(df)
    if hac_lags is None:
        # 자동 대역폭 (Newey & West 1994 의 경험칙). h일 겹침 목표값이면 최소 h-1.
        hac_lags = max(int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0))), h - 1)
    if n < 10 or np.ptp(df["f"].to_numpy()) <= 1e-12 * abs(df["f"].mean()):  # 상수 예측이면 기울기를 식별할 수 없다
        return MZResult(np.nan, np.nan, np.nan, np.nan, n)
    X = np.column_stack([np.ones(n), df["f"].to_numpy()])
    res = sm.OLS(df["y"].to_numpy(), X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    wald = res.wald_test((np.eye(2), np.array([0.0, 1.0])), use_f=False, scalar=True)
    return MZResult(float(res.params[0]), float(res.params[1]), float(res.rsquared), float(wald.pvalue), n)


# --------------------------------------------------------------------------
# Diebold-Mariano
# --------------------------------------------------------------------------
@dataclass
class DMResult:
    stat: float  # 음수면 첫 번째 모형의 손실이 작다
    p_value: float  # 양측
    mean_diff: float
    nobs: int


def long_run_variance(d: np.ndarray, lags: int, kernel: str = "bartlett") -> float:
    """평균을 뺀 계열의 장기분산 추정. kernel = "rect" (사각, lags 차까지 가중치 1) | "bartlett" (Newey-West 1987).

    사각 커널은 음수가 나올 수 있다. 그때는 같은 차수의 Bartlett 값으로 물러난다 (항상 0 이상).
    """
    d = np.asarray(d, dtype=float)
    n = len(d)
    dc = d - d.mean()
    lags = int(min(max(lags, 0), n - 1))
    g = np.array([float(dc[k:] @ dc[: n - k]) / n for k in range(lags + 1)])
    if kernel == "rect":
        lrv = g[0] + 2.0 * g[1:].sum()
        if lrv > 0:
            return float(lrv)
    elif kernel != "bartlett":
        raise ValueError("kernel은 rect 또는 bartlett")
    w = 1.0 - np.arange(1, lags + 1) / (lags + 1.0)
    return float(g[0] + 2.0 * (w * g[1:]).sum())


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, h: int = 1, kernel: str = "rect",
                    lags: int | None = None) -> DMResult:
    """Diebold & Mariano (1995), JBES 13(3): 손실 차이 d_t = L_a - L_b 의 평균이 0 인지 검정.

    h일 앞 예측을 매일 내면 목표값이 h-1 일 겹치므로 d_t 는 최소 MA(h-1) 이다.
    kernel="rect"     : h-1 차까지의 자기공분산 (원 논문) + Harvey, Leybourne & Newbold (1997,
                        Int. J. Forecasting 13(2)) 의 소표본 보정, t(n-1) 분포.
    kernel="bartlett" : Newey-West HAC. lags 기본값은 max(h-1, 1.5(h-1), n^(1/3)) 로 겹침 길이보다 넉넉하게 잡는다.
                        Bartlett 가중치는 h-1 차에서 자르면 겹침으로 생긴 자기공분산을 덜 반영하기 때문이다.
    손실 자체에 변동성 군집이 남아 있으면 h=1 에서도 자기상관이 있을 수 있다.
    """
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    dbar = float(d.mean())
    if kernel == "rect":
        L = h - 1 if lags is None else lags
    else:
        L = int(max(h - 1, np.ceil(1.5 * (h - 1)), np.floor(n ** (1.0 / 3.0)))) if lags is None else lags
    lrv = long_run_variance(d, L, kernel)
    if lrv <= 0:
        return DMResult(0.0, 1.0, dbar, n)
    stat = dbar / np.sqrt(lrv / n)
    if kernel == "rect":
        stat *= np.sqrt(max(n + 1 - 2 * h + h * (h - 1) / n, 1.0) / n)
    p = 2.0 * (1.0 - stats.t.cdf(abs(stat), df=n - 1))
    return DMResult(float(stat), float(p), dbar, n)


def dm_nonoverlap(loss_a: np.ndarray, loss_b: np.ndarray, h: int) -> DMResult:
    """겹치지 않는 블록만 쓰는 DM: h 번째마다 하나씩 뽑으면 목표 구간이 겹치지 않는다.

    겹침에서 오는 자기상관이 없어 장기분산 추정에 기대지 않지만 관측 수가 1/h 로 줄어 검정력이 낮다.
    마지막 관측에서 거꾸로 세어 뽑는다.
    """
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    d = d[np.isfinite(d)]
    sub = d[::-1][:: max(int(h), 1)][::-1]
    if len(sub) < 3:
        return DMResult(np.nan, np.nan, float(sub.mean()) if len(sub) else np.nan, len(sub))
    return diebold_mariano(sub, np.zeros_like(sub), h=1)


# --------------------------------------------------------------------------
# Model Confidence Set
# --------------------------------------------------------------------------
@dataclass
class MCSResult:
    pvalues: pd.Series           # 모형별 MCS p값 (클수록 남을 근거가 큼)
    included: list[str]          # p >= alpha 인 모형
    eliminated: list[str]        # 탈락 순서 (마지막 원소가 끝까지 남은 모형)
    alpha: float = 0.10
    block: int = 1
    nobs: int = 0


def model_confidence_set(losses: pd.DataFrame, alpha: float = 0.10, h: int = 1, block: int | None = None,
                         n_boot: int = 1000, seed: int = 0) -> MCSResult:
    """Model Confidence Set (Hansen, Lunde & Nason 2011, Econometrica 79(2)), T_max 통계량.

    남은 모형 집합 M 에서 d_i = (모형 i 의 평균 손실) - (M 평균 손실), t_i = d_i / se(d_i) 를 구하고
    T = max_i t_i 의 분포를 블록 붓스트랩으로 얻는다. "M 안의 모형이 모두 같다"가 기각되면 t_i 가 가장 큰
    모형을 빼고 반복한다. 모형 i 의 MCS p값은 그 모형이 빠질 때까지 나온 p값의 최댓값이다.
    p >= alpha 인 모형이 신뢰수준 1-alpha 의 집합이다. 여러 모형을 한꺼번에 비교하므로 쌍별 검정을 여러 번
    할 때의 다중비교 문제가 없다.

    붓스트랩은 순환 블록(circular block; Politis & Romano 1992)이고 블록 길이 기본값은 max(2h, n^(1/3)) 이다.
    h일 겹침 목표값이면 손실이 h-1 차까지 자기상관을 가지므로 블록이 그보다 길어야 한다.
    """
    L = losses.dropna()
    names = list(L.columns)
    X = L.to_numpy(dtype=float)
    n, m = X.shape
    if block is None:
        block = int(max(2 * h, np.ceil(n ** (1.0 / 3.0))))
    block = int(min(max(block, 1), n))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = ((starts[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(n_boot, -1)[:, :n]
    lbar = X.mean(axis=0)
    boot = np.empty((n_boot, m))
    for j in range(m):  # 모형별로 나눠 메모리를 아낀다
        boot[:, j] = X[idx, j].mean(axis=1)
    zeta = boot - lbar
    alive = list(range(m))
    pvals = np.ones(m)
    order: list[int] = []
    running = 0.0
    while len(alive) > 1:
        d = lbar[alive] - lbar[alive].mean()
        ds = zeta[:, alive] - zeta[:, alive].mean(axis=1, keepdims=True)
        se = np.sqrt((ds**2).mean(axis=0))
        if np.all(se <= 0):
            break
        se = np.where(se > 0, se, np.inf)
        t = d / se
        t_boot = (ds / se).max(axis=1)
        p = float((t_boot >= t.max()).mean())
        running = max(running, p)
        worst = alive[int(np.argmax(t))]
        pvals[worst] = running
        order.append(worst)
        alive.remove(worst)
    order += alive
    pser = pd.Series(pvals, index=names, name="mcs_p")
    return MCSResult(pser, [k for k in names if pser[k] >= alpha], [names[i] for i in order], alpha, block, n)


# --------------------------------------------------------------------------
# 예측 결합 (가중치를 표본외에서 배운다)
# --------------------------------------------------------------------------
def _optimal_simplex_weights(F: np.ndarray, y: np.ndarray) -> np.ndarray:
    """min_w mean QLIKE(y, F w),  w >= 0, sum w = 1 (SLSQP). 실패하면 동일가중."""
    from scipy.optimize import minimize

    m = F.shape[1]
    w0 = np.full(m, 1.0 / m)

    def obj(w: np.ndarray) -> float:
        f = F @ w
        return float(np.mean(np.log(f) + y / f))

    def grad(w: np.ndarray) -> np.ndarray:
        f = F @ w
        return ((1.0 / f - y / f**2)[:, None] * F).mean(axis=0)

    res = minimize(obj, w0, jac=grad, method="SLSQP", bounds=[(0.0, 1.0)] * m,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(m)}],
                   options={"maxiter": 200, "ftol": 1e-12})
    if not res.success or not np.all(np.isfinite(res.x)):
        return w0
    w = np.clip(res.x, 0.0, None)
    return w / w.sum()


def combination_weights(forecasts: pd.DataFrame, realized: pd.Series, h: int = 1, method: str = "inv_qlike",
                        min_obs: int = 250, refit_every: int = 21, final: bool = False) -> pd.DataFrame | pd.Series:
    """표본외 예측과 실현값에서 결합 가중치를 배운다. 시점 t 의 가중치는 t 에 이미 결과가 나온 예측만 쓴다.

    예측 시점 s 의 h일 실현값은 s+h 에 알려지므로, 위치 p 의 가중치에는 위치 p-h 이하의 (예측, 실현) 쌍만 들어간다.
    method="inv_qlike": w_i ∝ 1 / (표준형 QLIKE 평균). 손실이 작은 모형에 더 준다 (Bates & Granger 1969 의
                        역-오차분산 가중을 QLIKE 로 바꾼 것. 모형 간 상관은 무시한다).
    method="optimal"  : 결합 예측의 QLIKE 를 최소화하는 가중치, w >= 0, 합 1 (Granger & Ramanathan 1984 의
                        제약 회귀를 QLIKE 손실로 바꾼 것).
    쌍이 `min_obs` 개 모이기 전에는 동일가중이다. `refit_every` 위치마다 다시 계산한다 (확장 표본).
    final=True 면 지금 시점에 쓸 가중치 하나(Series)만 돌려준다: 결과가 나온 쌍을 전부 쓴다.
    """
    if method not in ("inv_qlike", "optimal"):
        raise ValueError("method는 inv_qlike 또는 optimal")
    F = forecasts.dropna()
    y = realized.reindex(F.index)
    cols = list(F.columns)
    m = len(cols)
    Fv, yv = F.to_numpy(dtype=float), y.to_numpy(dtype=float)
    known = np.isfinite(yv)  # 실현값이 있는 쌍 (표본 끝 h 개는 아직 없다)

    def solve(upto: int) -> np.ndarray:
        """위치 < upto 인 쌍으로 가중치를 구한다."""
        sel = known[:upto]
        if sel.sum() < min_obs:
            return np.full(m, 1.0 / m)
        Fs, ys = Fv[:upto][sel], yv[:upto][sel]
        if method == "optimal":
            return _optimal_simplex_weights(Fs, ys)
        loss = np.array([qlike_norm(ys, Fs[:, j]).mean() for j in range(m)])
        w = 1.0 / np.maximum(loss, 1e-12)
        return w / w.sum()

    n = len(F)
    if final:
        # 지금(마지막 예측 시점 다음)에는 위치 n-h 까지의 실현값이 알려져 있다
        return pd.Series(solve(max(n - h + 1, 0)), index=cols, name="weight")
    W = np.empty((n, m))
    cur = np.full(m, 1.0 / m)
    for p in range(n):
        if p % refit_every == 0:
            cur = solve(max(p - h + 1, 0))
        W[p] = cur
    return pd.DataFrame(W, index=F.index, columns=cols)


def combine(forecasts: pd.DataFrame, weights: pd.DataFrame | pd.Series) -> pd.Series:
    """가중치로 분산 예측을 결합한다."""
    F = forecasts.dropna()
    if isinstance(weights, pd.Series):
        return pd.Series(F.to_numpy() @ weights.reindex(F.columns).to_numpy(), index=F.index, name="combo")
    return (F * weights.reindex(F.index)[F.columns]).sum(axis=1).rename("combo")


# --------------------------------------------------------------------------
# 묶음
# --------------------------------------------------------------------------
def evaluate(forecasts: dict[str, pd.Series], realized: pd.Series, h: int = 1) -> pd.DataFrame:
    """모형별 QLIKE(상수 예측 대비), MSE, MZ 결과표. 모든 모형에 공통인 날짜만 쓴다."""
    df = pd.concat({k: v for k, v in forecasts.items()}, axis=1).join(realized.rename("y"), how="inner").dropna()
    # 표본 평균을 상수 예측으로 썼을 때의 QLIKE 를 빼서 보고한다: 0 보다 작으면 상수 예측보다 낫다.
    # (이 상수는 평가 표본 전체 평균이라 실제로는 쓸 수 없는 기준이다. 모형 간 차이에는 영향이 없다.)
    const = float(np.log(df["y"].mean()) + 1.0)
    rows = {}
    for name in forecasts:
        mz = mincer_zarnowitz(df["y"], df[name], h=h)
        rows[name] = {
            "qlike": float(qlike(df["y"], df[name]).mean()) - const,
            "mse": float(mse(df["y"], df[name]).mean()),
            "mz_a": mz.intercept,
            "mz_b": mz.slope,
            "mz_r2": mz.r2,
            "mz_p": mz.wald_p,
            "n": len(df),
        }
    return pd.DataFrame(rows).T


def dm_table(forecasts: dict[str, pd.Series], realized: pd.Series, loss: str = "qlike", h: int = 1,
             benchmark: str | None = None, kernel: str = "rect") -> pd.DataFrame:
    """기준 모형 대비 DM 통계량과 p값. 통계량이 음수면 해당 모형이 기준보다 낫다."""
    names = list(forecasts)
    benchmark = benchmark or names[0]
    df = pd.concat(forecasts, axis=1).join(realized.rename("y"), how="inner").dropna()
    fn = LOSSES[loss]
    base = fn(df["y"], df[benchmark])
    rows = {}
    for name in names:
        if name == benchmark:
            continue
        la = fn(df["y"], df[name])
        r = diebold_mariano(la, base, h=h, kernel=kernel)
        rows[name] = {"dm_stat": r.stat, "p_value": r.p_value}
        if h > 1:
            nb = dm_nonoverlap(la, base, h)
            rows[name].update({"dm_stat_nonoverlap": nb.stat, "p_nonoverlap": nb.p_value, "n_nonoverlap": nb.nobs})
    return pd.DataFrame(rows).T


# --------------------------------------------------------------------------
# 다기간 평가 묶음
# --------------------------------------------------------------------------
COMBO_COLUMNS = ("mean", "combo_inv", "combo_opt")


def oos_forecasts(models: dict[str, VolModel], ohlc: pd.DataFrame, horizons: Sequence[int],
                  min_train: int = 750, refit_every: int = 126) -> dict[int, pd.DataFrame]:
    """모형별 표본외 분산 예측을 기간별 표로 모은다: {h: DataFrame(열 = 모형)}. 모든 모형에 공통인 날짜만 남긴다."""
    hs = sorted({int(h) for h in horizons})
    per_model = {k: walk_forward(m, ohlc, h=hs, min_train=min_train, refit_every=refit_every) for k, m in models.items()}
    return {h: pd.concat({k: v[h] for k, v in per_model.items()}, axis=1).dropna() for h in hs}


def add_combinations(fc: pd.DataFrame, realized: pd.Series, h: int, min_obs: int = 250, refit_every: int = 21) -> pd.DataFrame:
    """개별 모형 예측 표에 결합 예측 세 가지를 붙인다.

    mean      : 동일가중 평균
    combo_inv : 역-QLIKE 가중 (그 시점까지 결과가 나온 예측으로만 배움)
    combo_opt : QLIKE 최소 가중, w >= 0, 합 1 (같은 방식으로 배움)
    """
    base = fc[[c for c in fc.columns if c not in COMBO_COLUMNS]]
    out = base.copy()
    out["mean"] = base.mean(axis=1)
    for col, method in (("combo_inv", "inv_qlike"), ("combo_opt", "optimal")):
        w = combination_weights(base, realized, h=h, method=method, min_obs=min_obs, refit_every=refit_every)
        out[col] = combine(base, w)
    return out


@dataclass
class HorizonEval:
    h: int
    nobs: int                 # 겹치는 표본외 예측 수
    n_blocks: int             # 겹치지 않는 h일 구간 수 (실질 표본 크기의 감)
    qlike: pd.Series          # 모형별 표준형 QLIKE 평균 (낮을수록 좋음)
    mcs: MCSResult
    best: str = field(default="")


def evaluate_horizon(fc: pd.DataFrame, realized: pd.Series, h: int, alpha: float = 0.10, n_boot: int = 500,
                     seed: int = 0) -> HorizonEval:
    """한 기간 h 에서의 모형 비교: 표준형 QLIKE 평균과 Model Confidence Set.

    실현값은 t+1..t+h 일간 수익률 제곱의 평균이다. h 가 크면 겹치지 않는 구간 수가 nobs / h 로 줄어든다는 점을
    같이 돌려준다: 21일 예측을 7년 평가해도 독립에 가까운 관측은 80개 남짓이다.
    """
    df = fc.join(realized.rename("_y"), how="inner").dropna()
    y = df.pop("_y")
    losses = pd.DataFrame({c: qlike_norm(y, df[c]) for c in df.columns}, index=df.index)
    ql = losses.mean()
    mcs = model_confidence_set(losses, alpha=alpha, h=h, n_boot=n_boot, seed=seed)
    return HorizonEval(h, len(df), len(df) // max(h, 1), ql, mcs, str(ql.idxmin()))
