"""변동성 예측 모형: EWMA, GARCH(1,1), GJR-GARCH(1,1), HAR.

공통 인터페이스
    fit(ohlc)               모수 추정
    update(ohlc)            모수는 그대로 두고 새 데이터로 상태만 갱신 (워크포워드용)
    variance_history(h)     각 날짜 t에서 본 t+1..t+h 평균 일간 분산 예측 (Series)
    forecast(h)             가장 최근 시점의 h일 앞 연율화 변동성 예측 (float)
    forecast_history(h)     위 값을 모든 날짜에 대해 (Series)

variance_history의 t 시점 값은 t까지의 가격만 쓴다. 단, 모수는 fit에 들어간 표본 전체에서 추정된다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

from . import TRADING_DAYS
from .data import log_returns
from .estimators import daily_variance_proxy


class VolModel:
    """모든 모형의 기반 클래스."""

    name: str = "base"

    def fit(self, ohlc: pd.DataFrame) -> "VolModel":
        raise NotImplementedError

    def update(self, ohlc: pd.DataFrame) -> "VolModel":
        raise NotImplementedError

    def variance_history(self, h: int = 1) -> pd.Series:
        raise NotImplementedError

    def forecast_variance(self, h: int = 1) -> float:
        """t+1..t+h 평균 일간 분산 예측 (최근 시점)."""
        return float(self.variance_history(h).iloc[-1])

    def forecast_history(self, h: int = 21) -> pd.Series:
        """연율화 변동성 예측의 시계열."""
        return np.sqrt(self.variance_history(h) * TRADING_DAYS).rename(self.name)

    def forecast(self, h: int = 21) -> float:
        """h일 앞 연율화 변동성 예측."""
        return float(np.sqrt(self.forecast_variance(h) * TRADING_DAYS))


# --------------------------------------------------------------------------
# EWMA
# --------------------------------------------------------------------------
class EWMA(VolModel):
    """RiskMetrics 지수가중이동평균.

    sigma2_{t+1} = lam * sigma2_t + (1 - lam) * r_t^2,  평균 0 가정, 일간 lam = 0.94.
    J.P. Morgan/Reuters (1996), RiskMetrics Technical Document, 4th ed., 5.2절.
    IGARCH(1,1)에 상수항이 없는 꼴이라 다기간 예측의 기간구조는 평평하다.
    """

    name = "ewma"

    def __init__(self, lam: float = 0.94, init_window: int = 20):
        if not 0.0 < lam < 1.0:
            raise ValueError("lam은 (0, 1) 안이어야 합니다")
        self.lam = lam
        self.init_window = init_window
        self._s2: pd.Series | None = None

    def fit(self, ohlc: pd.DataFrame) -> "EWMA":
        return self.update(ohlc)

    def update(self, ohlc: pd.DataFrame) -> "EWMA":
        r = log_returns(ohlc)
        r2 = r.to_numpy() ** 2
        s0 = float(np.mean(r2[: self.init_window]))  # 초기값: 앞쪽 표본 분산
        # s2[t] = t까지 본 뒤의 다음 날 분산
        s2 = lfilter([1.0 - self.lam], [1.0, -self.lam], r2, zi=[self.lam * s0])[0]
        self._s2 = pd.Series(s2, index=r.index, name=self.name)
        return self

    def variance_history(self, h: int = 1) -> pd.Series:
        if self._s2 is None:
            raise RuntimeError("fit을 먼저 호출하세요")
        return self._s2


# --------------------------------------------------------------------------
# GARCH / GJR-GARCH
# --------------------------------------------------------------------------
def garch_variance(
    e: np.ndarray, omega: float, alpha: float, beta: float, gamma: float, s2_0: float
) -> np.ndarray:
    """GJR-GARCH(1,1) 조건부 분산 재귀. 길이 len(e)+1 배열을 돌려준다.

    out[t] = sigma2_t (t-1까지의 정보), out[len(e)] 는 표본 다음 날의 분산.
    sigma2_t = omega + (alpha + gamma 1[e_{t-1}<0]) e_{t-1}^2 + beta sigma2_{t-1}
    는 입력 x_t = omega + (alpha + gamma 1[.]) e_{t-1}^2 에 대한 1차 IIR 필터이므로 lfilter로 계산한다.
    """
    x = omega + (alpha + gamma * (e < 0)) * e**2
    out = np.empty(len(e) + 1)
    out[0] = s2_0
    out[1:] = lfilter([1.0], [1.0, -beta], x, zi=[beta * s2_0])[0]
    return out


def _neg_loglik(theta: np.ndarray, e: np.ndarray, s2_0: float, asym: bool) -> float:
    """가우시안 (준)로그우도의 음수. Bollerslev (1986); QMLE 성질은 Bollerslev & Wooldridge (1992)."""
    omega, alpha, beta = theta[0], theta[1], theta[2]
    gamma = theta[3] if asym else 0.0
    s2 = garch_variance(e, omega, alpha, beta, gamma, s2_0)[:-1]
    if not np.all(np.isfinite(s2)) or np.any(s2 <= 0):
        return 1e12
    return 0.5 * float(np.sum(np.log(2.0 * np.pi) + np.log(s2) + e**2 / s2))


@dataclass
class GarchParams:
    omega: float
    alpha: float
    beta: float
    gamma: float = 0.0
    mu: float = 0.0
    loglik: float = np.nan
    converged: bool = False

    @property
    def persistence(self) -> float:
        """alpha + beta + gamma/2 (대칭 분포 가정에서 E[1(e<0)] = 1/2)."""
        return self.alpha + self.beta + self.gamma / 2.0

    @property
    def unconditional_variance(self) -> float:
        return self.omega / (1.0 - self.persistence)


class GARCH(VolModel):
    """GARCH(1,1), 가우시안 QMLE. Bollerslev (1986), J. Econometrics 31.

    제약: omega > 0, alpha >= 0, beta >= 0, alpha + beta < 1 (공분산 정상성).
    수익률은 표본 평균을 뺀 뒤 100을 곱해 최적화한다 (수치 안정). 저장하는 모수는 원래 단위.
    """

    name = "garch"
    asym = False
    max_persistence = 0.9995

    def __init__(self) -> None:
        self.params: GarchParams | None = None
        self._s2: pd.Series | None = None
        self._s2_0: float = np.nan

    # -- 추정 ---------------------------------------------------------------
    def fit(self, ohlc: pd.DataFrame) -> "GARCH":
        r = log_returns(ohlc)
        self.fit_returns(r.to_numpy())
        return self.update(ohlc)

    def fit_returns(self, r: np.ndarray) -> GarchParams:
        """수익률 배열에서 직접 추정."""
        scale = 100.0
        mu = float(np.mean(r))
        e = (np.asarray(r, dtype=float) - mu) * scale
        var = float(np.var(e))
        s2_0 = var  # 재귀 초기값: 표본 분산
        asym = self.asym

        bounds = [(1e-8 * var, 10.0 * var), (0.0, 1.0), (0.0, 0.9999)]
        cons = []
        if asym:
            bounds.append((-1.0, 1.0))
            # 정상성: alpha + beta + gamma/2 < 1,  양수성: alpha + gamma >= 0
            cons.append({"type": "ineq", "fun": lambda th: self.max_persistence - th[1] - th[2] - th[3] / 2.0})
            cons.append({"type": "ineq", "fun": lambda th: th[1] + th[3]})
        else:
            cons.append({"type": "ineq", "fun": lambda th: self.max_persistence - th[1] - th[2]})

        starts = []
        for a, b in ((0.05, 0.90), (0.10, 0.85), (0.03, 0.95), (0.15, 0.70)):
            g = 0.05 if asym else 0.0
            th = [var * (1.0 - a - b - g / 2.0), a, b]
            if asym:
                th.append(g)
            starts.append(np.array(th))
        starts.sort(key=lambda th: _neg_loglik(th, e, s2_0, asym))

        best = None
        for th0 in starts[:2]:
            res = minimize(
                _neg_loglik, th0, args=(e, s2_0, asym), method="SLSQP",
                bounds=bounds, constraints=cons, options={"maxiter": 300, "ftol": 1e-10},
            )
            if best is None or res.fun < best.fun:
                best = res
        th = np.array(best.x, dtype=float)
        # SLSQP 는 제약을 허용오차 안에서만 지킨다. 경계를 살짝 넘으면 alpha, beta, gamma 를 같은 비율로 줄여 되돌린다.
        pers = th[1] + th[2] + (th[3] / 2.0 if asym else 0.0)
        if pers > self.max_persistence:
            th[1:] *= self.max_persistence / pers
        th[0] = max(th[0], bounds[0][0])
        th[1] = max(th[1], 0.0)
        th[2] = max(th[2], 0.0)
        final_nll = _neg_loglik(th, e, s2_0, asym)
        self.params = GarchParams(
            omega=float(th[0]) / scale**2,
            alpha=float(th[1]),
            beta=float(th[2]),
            gamma=float(th[3]) if asym else 0.0,
            mu=mu,
            # 원래 단위의 로그우도: 척도 변환의 야코비안 n*log(scale)을 더한다
            loglik=-final_nll + len(e) * np.log(scale),
            converged=bool(best.success),
        )
        self._s2_0 = s2_0 / scale**2
        return self.params

    # -- 필터 ---------------------------------------------------------------
    def update(self, ohlc: pd.DataFrame) -> "GARCH":
        if self.params is None:
            raise RuntimeError("fit을 먼저 호출하세요")
        r = log_returns(ohlc)
        p = self.params
        s2 = garch_variance(r.to_numpy() - p.mu, p.omega, p.alpha, p.beta, p.gamma, self._s2_0)
        self._s2 = pd.Series(s2[1:], index=r.index, name=self.name)  # t 시점: t+1의 분산
        return self

    def variance_history(self, h: int = 1) -> pd.Series:
        """h일 평균 분산 예측.

        E_t[sigma2_{t+k}] = V + p^{k-1} (sigma2_{t+1} - V),  V = omega / (1 - p), p = 지속성.
        k = 1..h 평균은 V + (sigma2_{t+1} - V) (1 - p^h) / (h (1 - p)).
        """
        if self._s2 is None:
            raise RuntimeError("fit을 먼저 호출하세요")
        if h == 1:
            return self._s2
        p = self.params.persistence
        v = self.params.unconditional_variance
        w = (1.0 - p**h) / (h * (1.0 - p))
        return (v + (self._s2 - v) * w).rename(self.name)


class GJRGARCH(GARCH):
    """GJR-GARCH(1,1): 음의 충격에 추가 계수 gamma.

    Glosten, Jagannathan & Runkle (1993), J. Finance 48(5).
    제약: alpha >= 0, alpha + gamma >= 0, alpha + beta + gamma/2 < 1.
    """

    name = "gjr"
    asym = True


# --------------------------------------------------------------------------
# HAR
# --------------------------------------------------------------------------
class HAR(VolModel):
    """HAR-RV 를 범위 기반 일간 분산 대용치에 적용.

    RV_{t+1:t+h} = c + b_d RV_t + b_w RV_{t-4:t} + b_m RV_{t-21:t} + e
    Corsi (2009), J. Financial Econometrics 7(2). 다기간은 직접(direct) 회귀로 맞춘다.

    - 대용치: Garman-Klass 또는 Parkinson + 야간 갭 제곱 (estimators.daily_variance_proxy).
    - scale_to_cc=True 면 추정 표본에서 mean(r^2)/mean(RV) 비율을 곱해 종가-종가 분산 수준에 맞춘다.
      장중 추정량을 하루 전체로 환산하는 Hansen & Lunde (2005, J. Financial Econometrics 3(4))의 척도 조정과 같은 생각.
    - 예측이 표본에서 본 최소값 아래로 내려가면 그 최소값으로 막는다
      (Bollerslev, Patton & Quaedvlieg 2016, J. Econometrics 192, 의 "insanity filter").
    """

    name = "har"

    def __init__(self, proxy: str = "gk", overnight: bool = True, scale_to_cc: bool = True,
                 lags: tuple[int, int, int] = (1, 5, 22)):
        self.proxy = proxy
        self.overnight = overnight
        self.scale_to_cc = scale_to_cc
        self.lags = lags
        self._rv: pd.Series | None = None
        self._X: np.ndarray | None = None
        self._n_fit: int = 0
        self._scale: float = 1.0
        self._floor: float = 0.0
        self._betas: dict[int, np.ndarray] = {}

    def _prepare(self, ohlc: pd.DataFrame) -> None:
        rv = daily_variance_proxy(ohlc, self.proxy, self.overnight).iloc[1:]  # 수익률 인덱스에 맞춤
        self._rv = rv
        cols = [np.ones(len(rv))] + [rv.rolling(k).mean().to_numpy() for k in self.lags]
        self._X = np.column_stack(cols)

    def fit(self, ohlc: pd.DataFrame) -> "HAR":
        self._prepare(ohlc)
        self._n_fit = len(self._rv)
        self._betas = {}
        rv = self._rv.to_numpy()
        if self._n_fit < max(self.lags) + 30:
            raise ValueError("HAR 추정에 필요한 표본이 부족합니다")
        if self.scale_to_cc:
            r2 = log_returns(ohlc).to_numpy() ** 2
            self._scale = float(np.mean(r2) / np.mean(rv))
        else:
            self._scale = 1.0
        pos = rv[rv > 0]
        self._floor = float(pos.min()) if len(pos) else 0.0
        return self

    def update(self, ohlc: pd.DataFrame) -> "HAR":
        if self._n_fit == 0:
            raise RuntimeError("fit을 먼저 호출하세요")
        self._prepare(ohlc)
        return self

    def coefficients(self, h: int = 1) -> np.ndarray:
        """(c, b_d, b_w, b_m). 추정 표본(fit 시점까지) 안의 관측만 써서 OLS."""
        if h not in self._betas:
            n = self._n_fit
            rv = self._rv.to_numpy()[:n]
            X = self._X[:n]
            # y[t] = mean(rv[t+1..t+h])
            csum = np.concatenate([[0.0], np.cumsum(rv)])
            t = np.arange(max(self.lags) - 1, n - h)
            y = (csum[t + 1 + h] - csum[t + 1]) / h
            beta, *_ = np.linalg.lstsq(X[t], y, rcond=None)
            self._betas[h] = beta
        return self._betas[h]

    def variance_history(self, h: int = 1) -> pd.Series:
        if self._rv is None:
            raise RuntimeError("fit을 먼저 호출하세요")
        fitted = self._X @ self.coefficients(h)
        fitted = np.where(np.isnan(fitted), np.nan, np.maximum(fitted, self._floor)) * self._scale
        return pd.Series(fitted, index=self._rv.index, name=self.name).dropna()


# --------------------------------------------------------------------------
# 결합
# --------------------------------------------------------------------------
@dataclass
class Combined(VolModel):
    """여러 모형의 분산 예측을 평균(mean)하거나 가장 큰 값(max)을 쓴다.

    단순 평균 결합이 개별 모형보다 안정적이라는 것은 예측 결합 문헌의 오래된 결과다
    (Timmermann 2006, Handbook of Economic Forecasting, ch. 4).
    """

    models: list[VolModel] = field(default_factory=list)
    how: str = "mean"

    def __post_init__(self) -> None:
        if self.how not in ("mean", "max"):
            raise ValueError("how는 mean 또는 max")
        self.name = self.how

    def fit(self, ohlc: pd.DataFrame) -> "Combined":
        for m in self.models:
            m.fit(ohlc)
        return self

    def update(self, ohlc: pd.DataFrame) -> "Combined":
        for m in self.models:
            m.update(ohlc)
        return self

    def variance_history(self, h: int = 1) -> pd.Series:
        df = pd.concat([m.variance_history(h) for m in self.models], axis=1).dropna()
        out = df.mean(axis=1) if self.how == "mean" else df.max(axis=1)
        return out.rename(self.name)


def default_models() -> dict[str, VolModel]:
    """리포트에서 쓰는 기본 모형 묶음."""
    return {"ewma": EWMA(), "garch": GARCH(), "gjr": GJRGARCH(), "har": HAR()}
