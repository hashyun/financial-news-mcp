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
from scipy.special import gammaln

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

    def term_structure(self, horizons: tuple[int, ...] = (1, 5, 21, 63)) -> dict[int, float]:
        """기간별 연율화 변동성 예측 {h: 변동성}. 각 값은 t+1..t+h 평균 분산의 제곱근."""
        return {int(h): self.forecast(int(h)) for h in horizons}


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


def _unpack(theta: np.ndarray, asym: bool, dist: str, target_var: float | None) -> tuple[float, float, float, float, float]:
    """모수 벡터 → (omega, alpha, beta, gamma, nu).

    순서는 [omega,] alpha, beta[, gamma][, nu]. target_var 가 있으면 (분산 타게팅) omega 는 벡터에 없고
    omega = target_var * (1 - 지속성) 으로 정해진다 (Engle & Mezrich 1996).
    """
    i = 0
    omega = None
    if target_var is None:
        omega = theta[0]
        i = 1
    alpha, beta = theta[i], theta[i + 1]
    i += 2
    gamma = 0.0
    if asym:
        gamma = theta[i]
        i += 1
    nu = theta[i] if dist == "t" else np.inf
    if omega is None:
        omega = target_var * (1.0 - alpha - beta - gamma / 2.0)
    return omega, alpha, beta, gamma, nu


def _loglik_obs(theta: np.ndarray, e: np.ndarray, s2_0: float, asym: bool, dist: str = "normal",
                target_var: float | None = None) -> np.ndarray:
    """관측별 로그우도 l_t.

    normal: -0.5 [log 2pi + log s2_t + e_t^2 / s2_t]   (Bollerslev 1986)
    t     : 분산 1 로 맞춘 Student-t(nu) (Bollerslev 1987, Rev. Econ. Stat. 69(3))
            lgamma((nu+1)/2) - lgamma(nu/2) - 0.5 log(pi (nu-2)) - 0.5 log s2_t
            - (nu+1)/2 log(1 + e_t^2 / (s2_t (nu-2)))
    분산이 양수가 아니면 nan 을 돌려준다.
    """
    omega, alpha, beta, gamma, nu = _unpack(theta, asym, dist, target_var)
    s2 = garch_variance(e, omega, alpha, beta, gamma, s2_0)[:-1]
    if not np.all(np.isfinite(s2)) or np.any(s2 <= 0):
        return np.full(len(e), np.nan)
    if dist == "t":
        if not nu > 2.0:
            return np.full(len(e), np.nan)
        c = gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0) - 0.5 * np.log(np.pi * (nu - 2.0))
        return c - 0.5 * np.log(s2) - 0.5 * (nu + 1.0) * np.log1p(e**2 / (s2 * (nu - 2.0)))
    return -0.5 * (np.log(2.0 * np.pi) + np.log(s2) + e**2 / s2)


def _neg_loglik(theta: np.ndarray, e: np.ndarray, s2_0: float, asym: bool, dist: str = "normal",
                target_var: float | None = None) -> float:
    """(준)로그우도의 음수. 가우시안 QMLE 의 성질은 Bollerslev & Wooldridge (1992)."""
    ll = _loglik_obs(theta, e, s2_0, asym, dist, target_var)
    if not np.all(np.isfinite(ll)):
        return 1e12
    return -float(ll.sum())


@dataclass
class GarchParams:
    omega: float
    alpha: float
    beta: float
    gamma: float = 0.0
    mu: float = 0.0
    loglik: float = np.nan
    converged: bool = False
    nu: float = np.inf          # Student-t 자유도 (가우시안이면 inf)
    dist: str = "normal"
    targeted: bool = False      # 분산 타게팅으로 추정했는지
    boundary: bool = False      # 첫 추정이 정상성 경계에 붙었거나 수렴하지 못했는지
    nobs: int = 0

    @property
    def persistence(self) -> float:
        """alpha + beta + gamma/2 (대칭 분포에서 E[z^2 1(z<0)] = 1/2)."""
        return self.alpha + self.beta + self.gamma / 2.0

    @property
    def unconditional_variance(self) -> float:
        return self.omega / (1.0 - self.persistence)

    @property
    def half_life(self) -> float:
        """충격이 절반으로 줄어드는 데 걸리는 거래일 수."""
        p = self.persistence
        return float(np.log(0.5) / np.log(p)) if 0.0 < p < 1.0 else np.inf


class GARCH(VolModel):
    """GARCH(1,1). Bollerslev (1986), J. Econometrics 31.

    dist="normal" 은 가우시안 준최우도(QMLE), dist="t" 는 자유도까지 추정하는 Student-t 최우도 (Bollerslev 1987).
    제약: omega > 0, alpha >= 0, beta >= 0, alpha + beta < 1 (공분산 정상성).
    targeting=True 면 omega 를 따로 추정하지 않고 장기 분산을 표본 분산에 고정한다 (분산 타게팅, Engle & Mezrich 1996).
    첫 추정이 정상성 경계(지속성 상한)에 붙거나 수렴하지 못하면 분산 타게팅으로 다시 추정하고 `params.boundary` 에 표시한다.
    수익률은 표본 평균을 뺀 뒤 100을 곱해 최적화한다 (수치 안정). 저장하는 모수는 원래 단위.

    t 우도는 분포가 맞으면 가우시안 QMLE 보다 효율적이지만, 분포가 틀리면 분산 모수의 일치성이 보장되지 않는다
    (Newey & Steigerwald 1997, Econometrica 65(3)). 가우시안 QMLE 는 분포가 틀려도 일치한다.
    """

    name = "garch"
    asym = False
    max_persistence = 0.9995
    boundary_tol = 1e-4
    _SCALE = 100.0

    def __init__(self, dist: str = "normal", targeting: bool = False, refit_on_boundary: bool = True) -> None:
        if dist not in ("normal", "t"):
            raise ValueError("dist는 normal 또는 t")
        self.dist = dist
        self.targeting = targeting
        self.refit_on_boundary = refit_on_boundary
        self.params: GarchParams | None = None
        self._s2: pd.Series | None = None
        self._s2_0: float = np.nan
        self._state: dict | None = None  # 표준오차 계산용 (척도 변환된 잔차와 모수 벡터)
        self._resid: np.ndarray | None = None

    # -- 추정 ---------------------------------------------------------------
    def fit(self, ohlc: pd.DataFrame) -> "GARCH":
        r = log_returns(ohlc)
        self.fit_returns(r.to_numpy())
        return self.update(ohlc)

    def _names(self, targeting: bool) -> list[str]:
        names = [] if targeting else ["omega"]
        names += ["alpha", "beta"]
        if self.asym:
            names.append("gamma")
        if self.dist == "t":
            names.append("nu")
        return names

    def _fit_once(self, e: np.ndarray, var: float, targeting: bool):
        asym, dist = self.asym, self.dist
        tv = var if targeting else None
        args = (e, var, asym, dist, tv)
        bounds = [] if targeting else [(1e-8 * var, 10.0 * var)]
        bounds += [(0.0, 1.0), (0.0, 0.9999)]
        off = 0 if targeting else 1
        npar = off + 2 + (1 if asym else 0) + (1 if dist == "t" else 0)
        # 제약은 모두 선형이라 야코비안을 상수로 준다 (수치미분을 피하면 추정이 훨씬 빠르다)
        j_pers = np.zeros(npar)
        j_pers[off], j_pers[off + 1] = -1.0, -1.0
        if asym:
            bounds.append((-1.0, 1.0))
            j_pers[off + 2] = -0.5
            j_pos = np.zeros(npar)
            j_pos[off], j_pos[off + 2] = 1.0, 1.0
            # 정상성: alpha + beta + gamma/2 < 1,  양수성: alpha + gamma >= 0
            cons = [{"type": "ineq", "fun": lambda th: self.max_persistence - th[off] - th[off + 1] - th[off + 2] / 2.0,
                     "jac": lambda th: j_pers},
                    {"type": "ineq", "fun": lambda th: th[off] + th[off + 2], "jac": lambda th: j_pos}]
        else:
            cons = [{"type": "ineq", "fun": lambda th: self.max_persistence - th[off] - th[off + 1], "jac": lambda th: j_pers}]
        if dist == "t":
            bounds.append((2.05, 500.0))

        starts = []
        for a, b in ((0.05, 0.90), (0.10, 0.85), (0.03, 0.95), (0.15, 0.70)):
            g = 0.05 if asym else 0.0
            th = [] if targeting else [var * (1.0 - a - b - g / 2.0)]
            th += [a, b]
            if asym:
                th.append(g)
            if dist == "t":
                th.append(8.0)
            starts.append(np.array(th))
        starts.sort(key=lambda th: _neg_loglik(th, *args))

        best = None
        for th0 in starts[:2]:
            res = minimize(_neg_loglik, th0, args=args, method="SLSQP", bounds=bounds, constraints=cons,
                           options={"maxiter": 300, "ftol": 1e-10})
            if best is None or res.fun < best.fun:
                best = res
        th = np.array(best.x, dtype=float)
        # SLSQP 는 제약을 허용오차 안에서만 지킨다. 경계를 살짝 넘으면 alpha, beta, gamma 를 같은 비율로 줄여 되돌린다.
        k = off + 2 + (1 if asym else 0)
        pers = th[off] + th[off + 1] + (th[off + 2] / 2.0 if asym else 0.0)
        if pers > self.max_persistence:
            th[off:k] *= self.max_persistence / pers
        if not targeting:
            th[0] = max(th[0], bounds[0][0])
        th[off] = max(th[off], 0.0)
        th[off + 1] = max(th[off + 1], 0.0)
        if asym and th[off] + th[off + 2] < 0:
            th[off + 2] = -th[off]
        if dist == "t":
            th[-1] = min(max(th[-1], 2.05), 500.0)
        return th, _neg_loglik(th, *args), bool(best.success)

    def fit_returns(self, r: np.ndarray) -> GarchParams:
        """수익률 배열에서 직접 추정."""
        scale = self._SCALE
        mu = float(np.mean(r))
        e = (np.asarray(r, dtype=float) - mu) * scale
        var = float(np.var(e))  # 재귀 초기값이자 분산 타게팅의 목표
        targeting = self.targeting
        th, nll, ok = self._fit_once(e, var, targeting)
        boundary = False
        if not targeting and self.refit_on_boundary:
            pers = _persistence(_unpack(th, self.asym, self.dist, None))
            if pers >= self.max_persistence - self.boundary_tol or not ok:
                boundary = True
                targeting = True
                th, nll, ok = self._fit_once(e, var, True)
        tv = var if targeting else None
        omega, alpha, beta, gamma, nu = _unpack(th, self.asym, self.dist, tv)
        self.params = GarchParams(
            omega=float(omega) / scale**2, alpha=float(alpha), beta=float(beta), gamma=float(gamma), mu=mu,
            # 원래 단위의 로그우도: 척도 변환의 야코비안 n*log(scale)을 더한다
            loglik=-nll + len(e) * np.log(scale), converged=ok, nu=float(nu), dist=self.dist,
            targeted=targeting, boundary=boundary, nobs=len(e),
        )
        self._s2_0 = var / scale**2
        self._state = {"e": e, "var": var, "theta": th, "targeting": targeting}
        return self.params

    def standard_errors(self, kind: str = "robust") -> dict[str, float]:
        """모수 표준오차 {이름: 값}. 추정한 모수만 들어간다 (분산 타게팅이면 omega 없음).

        kind="robust": Bollerslev & Wooldridge (1992, Econometric Reviews 11(2)) 의 샌드위치
            V = A^{-1} B A^{-1},  A = -sum_t d2 l_t / d theta2,  B = sum_t s_t s_t'  (s_t = d l_t / d theta).
            가우시안 우도면 분포가 정규가 아니어도 유효한 QMLE 표준오차다.
        kind="hessian": A^{-1} (분포가 맞을 때만 유효).
        도함수는 수치미분(statsmodels.tools.numdiff)이다. 모수가 경계(alpha = 0, 지속성 상한 등)에 있으면
        점근 정규성이 성립하지 않아 값을 믿을 수 없다. 분산 타게팅일 때는 표본 분산을 추정한 불확실성을 무시한다
        (Francq, Horvath & Zakoian 2011 이 다룬 보정은 넣지 않음). 계산이 안 되면 nan.
        """
        if self._state is None:
            raise RuntimeError("fit을 먼저 호출하세요")
        from statsmodels.tools.numdiff import approx_fprime, approx_hess

        st = self._state
        tv = st["var"] if st["targeting"] else None
        args = (st["e"], st["var"], self.asym, self.dist, tv)
        th = st["theta"]
        names = self._names(st["targeting"])
        nan = {k: np.nan for k in names}
        try:
            H = approx_hess(th, lambda x: float(np.sum(_loglik_obs(x, *args))))
            if not np.all(np.isfinite(H)):
                return nan
            A_inv = np.linalg.inv(-H)
            if kind == "hessian":
                V = A_inv
            else:
                S = approx_fprime(th, lambda x: _loglik_obs(x, *args), centered=True)
                if not np.all(np.isfinite(S)):
                    return nan
                V = A_inv @ (S.T @ S) @ A_inv
        except np.linalg.LinAlgError:
            return nan
        d = np.diag(V)
        se = np.where(d > 0, np.sqrt(np.abs(d)), np.nan)
        out = dict(zip(names, (float(x) for x in se)))
        if "omega" in out:
            out["omega"] /= self._SCALE**2
        return out

    # -- 필터 ---------------------------------------------------------------
    def update(self, ohlc: pd.DataFrame) -> "GARCH":
        return self.filter_series(log_returns(ohlc))

    def filter_series(self, r: pd.Series) -> "GARCH":
        """모수는 그대로 두고 수익률 시계열로 분산 재귀만 굴린다."""
        if self.params is None:
            raise RuntimeError("fit을 먼저 호출하세요")
        p = self.params
        self._resid = r.to_numpy(dtype=float) - p.mu
        s2 = garch_variance(self._resid, p.omega, p.alpha, p.beta, p.gamma, self._s2_0)
        self._s2 = pd.Series(s2[1:], index=r.index, name=self.name)  # t 시점: t+1의 분산
        return self

    def fit_series(self, r: pd.Series) -> "GARCH":
        """가격이 아니라 수익률 시계열(예: 포트폴리오 수익률)에 직접 맞춘다."""
        self.fit_returns(r.to_numpy(dtype=float))
        return self.filter_series(r)

    def conditional_variance(self) -> pd.Series:
        """각 날짜 t 의 수익률에 대한 조건부 분산 sigma2_t (t-1 까지의 정보). 표준화 잔차 계산용."""
        if self._s2 is None:
            raise RuntimeError("fit을 먼저 호출하세요")
        out = self._s2.shift(1)
        out.iloc[0] = self._s2_0
        return out

    def variance_history(self, h: int = 1) -> pd.Series:
        """h일 평균 분산 예측.

        E_t[sigma2_{t+k}] = V + p^{k-1} (sigma2_{t+1} - V),  V = omega / (1 - p), p = 지속성.
        k = 1..h 평균은 V + (sigma2_{t+1} - V) (1 - p^h) / (h (1 - p)).
        GJR 에서도 같다: E_t[(alpha + gamma 1[e<0]) e^2] = (alpha + gamma/2) sigma2 (충격이 0 에 대해 대칭일 때)
        이므로 p = alpha + beta + gamma/2 를 쓰면 된다. 수익률이 계열 무상관이면 h일 수익률의 분산은 이 평균의 h배다.
        """
        if self._s2 is None:
            raise RuntimeError("fit을 먼저 호출하세요")
        if h == 1:
            return self._s2
        p = self.params.persistence
        v = self.params.unconditional_variance
        w = (1.0 - p**h) / (h * (1.0 - p))
        return (v + (self._s2 - v) * w).rename(self.name)


def _persistence(unpacked: tuple[float, float, float, float, float]) -> float:
    _, alpha, beta, gamma, _ = unpacked
    return alpha + beta + gamma / 2.0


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

    수준형 (log=False):
        RV_{t+1:t+h} = c + b_d RV_t + b_w RV_{t-4:t} + b_m RV_{t-21:t} [+ b_l RV_t 1(r_t<0)] + e
    로그형 (log=True):
        log RV_{t+1:t+h} = c + b_d log RV_t + b_w log RV_{t-4:t} + b_m log RV_{t-21:t} [+ l_d r_t^- + l_w r_{t-4:t}^-] + e
        예측 = exp(X b) * mean(exp(잔차))
    Corsi (2009), J. Financial Econometrics 7(2). 다기간은 직접(direct) 회귀로 맞춘다.

    - 로그형은 오차가 덜 치우치고 예측이 항상 양수다. exp 를 씌울 때 생기는 아래쪽 치우침은
      Duan (1983, JASA 78) 의 smearing 계수 mean(exp(잔차)) 로 보정한다 (오차 정규성 가정이 필요 없다).
    - leverage=True: 음의 수익률 항. 로그형은 Corsi & Reno (2012, JBES 30(3)) 의 LHAR 처럼 r^- = min(r, 0) 의
      일·주 평균을, 수준형은 RV_t 1(r_t<0) 를 넣는다.
    - wls=True (수준형만): OLS 적합값 제곱의 역수를 가중치로 다시 추정한다. RV 의 측정오차 표준편차가 수준에
      비례한다는 점을 반영한 2단계 FGLS 다 (HAR 에 WLS 를 쓰는 예: Patton & Sheppard 2015, Rev. Econ. Stat. 97(3)).
    - 대용치: Garman-Klass 또는 Parkinson + 야간 갭 제곱 (estimators.daily_variance_proxy).
    - scale_to_cc=True 면 추정 표본에서 mean(r^2)/mean(RV) 비율을 곱해 종가-종가 분산 수준에 맞춘다.
      장중 추정량을 하루 전체로 환산하는 Hansen & Lunde (2005, J. Financial Econometrics 3(4))의 척도 조정과 같은 생각.
    - 예측이 추정 표본에서 본 범위 밖으로 나가면 그 범위 끝으로 막는다
      (Bollerslev, Patton & Quaedvlieg 2016, J. Econometrics 192, 의 "insanity filter").
    """

    name = "har"

    def __init__(self, proxy: str = "gk", overnight: bool = True, scale_to_cc: bool = True,
                 lags: tuple[int, int, int] = (1, 5, 22), log: bool = False, wls: bool = False,
                 leverage: bool = False, name: str | None = None):
        if log and wls:
            raise ValueError("wls 는 수준형(log=False)에서만 씁니다")
        self.proxy = proxy
        self.overnight = overnight
        self.scale_to_cc = scale_to_cc
        self.lags = lags
        self.log = log
        self.wls = wls
        self.leverage = leverage
        if name:
            self.name = name
        self._rv: pd.Series | None = None
        self._X: np.ndarray | None = None
        self._n_fit: int = 0
        self._scale: float = 1.0
        self._floor: float = 0.0
        self._cap: float = np.inf
        self._log_floor: float = 0.0
        self._betas: dict[int, np.ndarray] = {}
        self._smear: dict[int, float] = {}

    def _prepare(self, ohlc: pd.DataFrame) -> None:
        rv = daily_variance_proxy(ohlc, self.proxy, self.overnight).iloc[1:]  # 수익률 인덱스에 맞춤
        self._rv = rv
        r = log_returns(ohlc)
        means = [rv.rolling(k).mean().to_numpy() for k in self.lags]
        if self.log:
            fl = self._log_floor
            cols = [np.ones(len(rv))] + [np.log(np.maximum(m, fl)) for m in means]
            if self.leverage:
                neg = r.clip(upper=0.0)
                cols += [neg.to_numpy(), neg.rolling(self.lags[1]).mean().to_numpy()]
        else:
            cols = [np.ones(len(rv))] + means
            if self.leverage:
                cols.append(rv.to_numpy() * (r.to_numpy() < 0))
        self._X = np.column_stack(cols)

    def fit(self, ohlc: pd.DataFrame) -> "HAR":
        rv = daily_variance_proxy(ohlc, self.proxy, self.overnight).iloc[1:].to_numpy()
        n = len(rv)
        if n < max(self.lags) + 30:
            raise ValueError("HAR 추정에 필요한 표본이 부족합니다")
        pos = rv[rv > 0]
        self._floor = float(pos.min()) if len(pos) else 0.0
        self._cap = float(rv.max())
        # 로그를 취하기 전의 바닥값: 0 또는 아주 작은 대용치가 로그에서 큰 음수가 되는 것을 막는다
        self._log_floor = float(max(0.01 * np.median(pos), self._floor)) if len(pos) else 1e-12
        self._prepare(ohlc)
        self._n_fit = n
        self._betas, self._smear = {}, {}
        if self.scale_to_cc:
            r2 = log_returns(ohlc).to_numpy() ** 2
            self._scale = float(np.mean(r2) / np.mean(rv))
        else:
            self._scale = 1.0
        return self

    def update(self, ohlc: pd.DataFrame) -> "HAR":
        if self._n_fit == 0:
            raise RuntimeError("fit을 먼저 호출하세요")
        self._prepare(ohlc)
        return self

    def coefficients(self, h: int = 1) -> np.ndarray:
        """회귀계수 (상수, 일, 주, 월[, 레버리지...]). 추정 표본(fit 시점까지) 안의 관측만 쓴다."""
        if h not in self._betas:
            n = self._n_fit
            rv = self._rv.to_numpy()[:n]
            X = self._X[:n]
            # y[t] = mean(rv[t+1..t+h])
            csum = np.concatenate([[0.0], np.cumsum(rv)])
            t = np.arange(max(self.lags) - 1, n - h)
            if len(t) < X.shape[1] + 10:
                raise ValueError(f"HAR h={h} 추정에 필요한 표본이 부족합니다")
            y = (csum[t + 1 + h] - csum[t + 1]) / h
            Xt = X[t]
            if self.log:
                y = np.log(np.maximum(y, self._log_floor))
                beta, *_ = np.linalg.lstsq(Xt, y, rcond=None)
                self._smear[h] = float(np.mean(np.exp(y - Xt @ beta)))
            else:
                beta, *_ = np.linalg.lstsq(Xt, y, rcond=None)
                if self.wls:
                    # 가중치 1/적합값^2. 적합값이 너무 작으면 가중치가 폭주하므로 y 의 10% 분위로 막는다.
                    fit = np.maximum(Xt @ beta, np.quantile(y, 0.10))
                    w = 1.0 / fit
                    beta, *_ = np.linalg.lstsq(Xt * w[:, None], y * w, rcond=None)
            self._betas[h] = beta
        return self._betas[h]

    def variance_history(self, h: int = 1) -> pd.Series:
        if self._rv is None:
            raise RuntimeError("fit을 먼저 호출하세요")
        fitted = self._X @ self.coefficients(h)
        if self.log:
            fitted = np.exp(fitted) * self._smear[h]
        fitted = np.where(np.isnan(fitted), np.nan, np.clip(fitted, self._floor, self._cap)) * self._scale
        return pd.Series(fitted, index=self._rv.index, name=self.name).dropna()


# --------------------------------------------------------------------------
# 결합
# --------------------------------------------------------------------------
@dataclass
class Combined(VolModel):
    """여러 모형의 분산 예측을 평균(mean)하거나, 가장 큰 값(max)을 쓰거나, 준 가중치(weights)로 더한다.

    단순 평균 결합이 개별 모형보다 안정적이라는 것은 예측 결합 문헌의 오래된 결과다
    (Timmermann 2006, Handbook of Economic Forecasting, ch. 4). 가중치를 자료에서 배우는 방법은
    evaluation.combination_weights 에 있다.
    """

    models: list[VolModel] = field(default_factory=list)
    how: str = "mean"
    weights: dict[str, float] | None = None

    def __post_init__(self) -> None:
        if self.how not in ("mean", "max", "weights"):
            raise ValueError("how는 mean, max 또는 weights")
        if self.how == "weights":
            if not self.weights:
                raise ValueError("how='weights' 에는 weights 가 필요합니다")
            missing = [m.name for m in self.models if m.name not in self.weights]
            if missing:
                raise ValueError(f"가중치가 없는 모형: {missing}")
        self.name = "combo" if self.how == "weights" else self.how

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
        if self.how == "mean":
            out = df.mean(axis=1)
        elif self.how == "max":
            out = df.max(axis=1)
        else:
            w = np.array([self.weights[m.name] for m in self.models], dtype=float)
            out = pd.Series(df.to_numpy() @ (w / w.sum()), index=df.index)
        return out.rename(self.name)


def default_models(dist: str = "t") -> dict[str, VolModel]:
    """리포트에서 쓰는 기본 모형 묶음.

    ewma : RiskMetrics
    garch: GARCH(1,1), 우도 dist
    gjr  : GJR-GARCH(1,1), 우도 dist
    har  : 수준형 HAR, WLS
    lhar : 로그형 HAR + 레버리지 항, smearing 보정
    """
    return {
        "ewma": EWMA(),
        "garch": GARCH(dist=dist),
        "gjr": GJRGARCH(dist=dist),
        "har": HAR(wls=True),
        "lhar": HAR(log=True, leverage=True, name="lhar"),
    }
