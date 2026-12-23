"""예측 평가: 워크포워드 표본외 예측, QLIKE, MSE, Mincer-Zarnowitz, Diebold-Mariano."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .estimators import daily_variance_proxy
from .models import VolModel


def walk_forward(
    model: VolModel,
    ohlc: pd.DataFrame,
    h: int = 1,
    min_train: int = 750,
    refit_every: int = 63,
    window: int | None = None,
) -> pd.Series:
    """표본외 분산 예측 (t 시점에 만든 t+1..t+h 평균 일간 분산).

    `refit_every` 거래일마다 그 시점까지의 자료로만 모수를 다시 추정하고 (window가 있으면 최근 window일),
    그 사이에는 모수를 고정한 채 필터만 굴린다. 따라서 모든 예측은 예측 시점 이전 자료만 쓴다.
    """
    n = len(ohlc)
    if n <= min_train:
        raise ValueError("표본이 min_train보다 짧습니다")
    pieces = []
    for start in range(min_train, n, refit_every):
        lo = 0 if window is None else max(0, start - window)
        end = min(start + refit_every, n)
        model.fit(ohlc.iloc[lo:start])
        model.update(ohlc.iloc[lo:end])
        hist = model.variance_history(h)
        # 예측 시점: start-1 .. end-2 (ohlc 행 위치)
        dates = ohlc.index[start - 1 : end - 1]
        pieces.append(hist.reindex(dates))
    return pd.concat(pieces).dropna().rename(model.name)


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


def mse(realized: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """분산 단위 제곱오차."""
    return (np.asarray(realized, dtype=float) - np.asarray(forecast, dtype=float)) ** 2


LOSSES = {"qlike": qlike, "mse": mse}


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


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, h: int = 1) -> DMResult:
    """Diebold & Mariano (1995), JBES 13(3): 손실 차이 d_t = L_a - L_b 의 평균이 0 인지 검정.

    장기분산은 h-1 차까지의 자기공분산 (사각 커널), 소표본 보정과 t(n-1) 분포는
    Harvey, Leybourne & Newbold (1997), Int. J. Forecasting 13(2).
    """
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    dbar = float(d.mean())
    dc = d - dbar
    lrv = float(dc @ dc) / n
    for k in range(1, h):
        lrv += 2.0 * float(dc[k:] @ dc[:-k]) / n
    if lrv <= 0:  # 사각 커널은 음수가 될 수 있다. 이 경우 0차 분산으로 물러난다.
        lrv = float(dc @ dc) / n
    if lrv == 0:
        return DMResult(0.0, 1.0, dbar, n)
    stat = dbar / np.sqrt(lrv / n)
    stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2.0 * (1.0 - stats.t.cdf(abs(stat), df=n - 1))
    return DMResult(float(stat), float(p), dbar, n)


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
             benchmark: str | None = None) -> pd.DataFrame:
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
        r = diebold_mariano(fn(df["y"], df[name]), base, h=h)
        rows[name] = {"dm_stat": r.stat, "p_value": r.p_value}
    return pd.DataFrame(rows).T
