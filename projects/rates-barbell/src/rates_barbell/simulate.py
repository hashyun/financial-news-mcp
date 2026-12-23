"""주식 수익률과 금리 곡선 변화의 결합 시뮬레이션.

순서
1. 시장별 일간 금리 변화에 PCA 를 걸어 수준·기울기·곡률 요인으로 줄인다
   (Litterman & Scheinkman 1991, "Common Factors Affecting Bond Returns", J. of Fixed Income 1(1)).
2. [주식 수익률, 환율 변화, 시장별 요인 점수] 일간 벡터를 같은 날짜끼리 묶은 채로 뽑는다.
   - 묶음 뽑기: stationary bootstrap (Politis & Romano 1994, JASA 89) — 평균 길이 block 일의 연속 구간.
     날짜를 통째로 뽑으므로 주식-금리-환율의 같은 날 동조성이 그대로 남고, 구간으로 뽑으므로 며칠짜리 지속성도 남는다.
   - 변동성 보정(선택): filtered historical simulation (Barone-Adesi, Giannopoulos & Vosper 1999,
     J. of Futures Markets 19) — EWMA 변동성으로 나눈 표준화 잔차를 뽑아 목표 변동성을 곱한다.
3. 보유기간만큼 이어 붙여 주식·환율은 복리로, 요인 점수는 합으로 누적하고, 요인 점수를 만기별 금리 변화로 되돌린다.

국면: 주식 수익률과 채권 수익률 대용치(금리 변화의 부호 반대)의 이동 상관이 -임계값 이하인 날을 '헤지' 국면,
+임계값보다 큰 날을 '동반 하락' 국면으로 나누고, 국면마다 그 날짜들에서만 뽑는다. 사이에 있는 날은 전체 분포에만 들어간다.
한 국면의 표본이 모자라면 다른 국면 표본의 금리 변화 부호를 뒤집어 쓴다 (mirrored, 리포트에 표시).

분포의 중심은 과거 평균을 쓰지 않는다: 뽑는 표본을 평균 0 으로 맞춘다 (주식 기대수익 0, 금리 불변).
과거에서 가져오는 것은 흩어짐과 동조성뿐이다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

HEDGE, COMOVE, POOLED, NEUTRAL = "hedge", "comove", "pooled", "neutral"
REGIME_LABEL = {HEDGE: "헤지 국면 (채권이 주식과 반대로)", COMOVE: "동반 하락 국면 (채권이 주식과 같이)", POOLED: "전체 기간", NEUTRAL: "중립"}


# ---------------------------------------------------------------- PCA
@dataclass(frozen=True)
class YieldPCA:
    """금리 변화의 주성분. loadings[j] 는 j 번째 요인이 1 움직일 때 만기별 금리 변화."""

    tenors: np.ndarray
    loadings: np.ndarray  # (요인 수, 만기 수), 행끼리 직교·길이 1
    explained: np.ndarray  # 요인별 분산 설명 비율
    scores: pd.DataFrame  # 날짜 x 요인 점수

    def reconstruct(self, scores: np.ndarray) -> np.ndarray:
        """요인 점수 (..., 요인 수) → 만기별 금리 변화 (..., 만기 수)."""
        return np.asarray(scores) @ self.loadings


def pca_yield_factors(dy: pd.DataFrame, k: int = 3) -> YieldPCA:
    """일간 금리 변화(열: 만기)의 공분산을 고유분해한다.

    부호 규약: 1번(수준)은 적재값 합이 양수, 2번(기울기)은 장기 - 단기가 양수, 3번 이후는 가장 긴 만기가 양수.
    """
    d = dy.dropna()
    tenors = np.array([float(c) for c in d.columns])
    order = np.argsort(tenors)
    tenors, X = tenors[order], d.to_numpy(dtype=float)[:, order]
    Xc = X - X.mean(axis=0)
    k = int(min(k, X.shape[1]))
    vals, vecs = np.linalg.eigh(np.cov(Xc, rowvar=False))
    idx = np.argsort(vals)[::-1][:k]
    L = vecs[:, idx].T.copy()
    for j in range(k):
        s = L[j].sum() if j == 0 else (L[j, -1] - L[j, 0]) if j == 1 else L[j, -1]
        if s < 0:
            L[j] = -L[j]
    scores = pd.DataFrame(Xc @ L.T, index=d.index, columns=[f"pc{j + 1}" for j in range(k)])
    return YieldPCA(tenors=tenors, loadings=L, explained=np.maximum(vals[idx], 0.0) / max(vals.sum(), 1e-300), scores=scores)


# ---------------------------------------------------------------- 변동성, 국면
def ewma_vol(x: np.ndarray, lam: float = 0.94, init: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """EWMA 변동성 (RiskMetrics 1996): s2_t = lam s2_{t-1} + (1 - lam) x_{t-1}^2.

    돌려주는 값: (각 날짜에 쓸 하루 앞 예측 sigma_t (T, d), 마지막 날 다음 날의 예측 sigma_{T+1} (d,)).
    """
    x = np.asarray(x, dtype=float)
    T = x.shape[0]
    s2 = np.empty_like(x)
    s2[0] = np.var(x[: min(init, T)], axis=0)
    for t in range(1, T):
        s2[t] = lam * s2[t - 1] + (1.0 - lam) * x[t - 1] ** 2
    nxt = lam * s2[-1] + (1.0 - lam) * x[-1] ** 2
    return np.sqrt(np.maximum(s2, 1e-300)), np.sqrt(np.maximum(nxt, 1e-300))


def regime_labels(equity: pd.Series, bond: pd.Series, window: int = 63, threshold: float = 0.0) -> pd.Series:
    """날짜별 국면. 이동 상관(주식, 채권 수익률 대용치)이 -threshold 이하면 'hedge', +threshold 보다 크면 'comove'.

    그 사이(|상관| 이 threshold 이내)는 'neutral' 로 두어 어느 국면 표본에도 넣지 않는다 — 이동 상관의
    추정 오차로 잘못 분류된 날을 줄이려는 것이다. 창이 차기 전은 NaN.
    """
    df = pd.concat([equity.rename("e"), bond.rename("b")], axis=1, sort=True).dropna()
    roll = df["e"].rolling(window).corr(df["b"])
    lab = pd.Series(np.where(roll <= -threshold, HEDGE, np.where(roll > threshold, COMOVE, NEUTRAL)), index=df.index, dtype=object)
    lab[roll.isna()] = np.nan
    return lab


def stationary_bootstrap_indices(
    in_pool: np.ndarray, n_paths: int, horizon: int, block: float, rng: np.random.Generator
) -> np.ndarray:
    """in_pool 이 True 인 날짜에서만 뽑는 stationary bootstrap 위치 (n_paths, horizon).

    표본 날짜들을 시간순으로 이어 붙여 원형으로 만든 뒤 (Politis & Romano 1994 의 circular 방식),
    매 단계 확률 1 - 1/block 로 그 줄의 다음 날로 이어가고 아니면 새 시작점을 고르게 뽑는다.
    이렇게 하면 표본의 모든 날이 같은 확률로 뽑힌다. 국면이 끊긴 자리에서는 서로 떨어진 날이 이어 붙는다
    (국면 구간 수만큼 생기는 이음매). 구간 끝에서 멈추는 방식은 구간 끝쪽 날을 더 자주 뽑아 평균과 상관이 틀어진다.
    """
    pool = np.flatnonzero(np.asarray(in_pool, dtype=bool))
    P = len(pool)
    if P == 0:
        raise ValueError("뽑을 날짜가 없다")
    k = np.empty((n_paths, horizon), dtype=np.int64)
    k[:, 0] = rng.integers(0, P, n_paths)
    p_new = 1.0 / max(float(block), 1.0)
    for t in range(1, horizon):
        cont = rng.random(n_paths) >= p_new
        k[:, t] = np.where(cont, (k[:, t - 1] + 1) % P, rng.integers(0, P, n_paths))
    return pool[k]


# ---------------------------------------------------------------- 시뮬레이션
@dataclass(frozen=True)
class SimResult:
    """보유기간 말 결과. equity, fx 는 누적 수익률, dy[시장] 은 만기별 누적 금리 변화(소수)."""

    regime: str
    equity: np.ndarray  # (n,)
    fx: np.ndarray  # (n,)
    dy: Mapping[str, np.ndarray]  # 시장 → (n, 만기 수)
    tenors: Mapping[str, np.ndarray]
    n_days_used: int
    mirrored: bool = False

    def level(self, market: str) -> np.ndarray:
        """만기 평균 금리 변화 (수준 요인 대용)."""
        return self.dy[market].mean(axis=1)


def build_daily_frame(equity: pd.Series, fx: pd.Series | None, pcas: Mapping[str, YieldPCA]) -> pd.DataFrame:
    """[eq, fx, 시장별 요인 점수] 를 공통 날짜로 맞춘 일간 표. fx 가 없으면 0."""
    parts = [equity.rename("eq")]
    parts.append((fx if fx is not None else pd.Series(0.0, index=equity.index)).rename("fx"))
    for mkt, p in pcas.items():
        parts.append(p.scores.add_prefix(f"{mkt}_"))
    return pd.concat(parts, axis=1, sort=True).dropna()


def simulate_joint(
    daily: pd.DataFrame,
    pcas: Mapping[str, YieldPCA],
    horizon_days: int,
    n_paths: int = 4000,
    block: float = 5.0,
    seed: int = 7,
    vol_mode: str = "blend",
    lam: float = 0.94,
    in_pool: np.ndarray | None = None,
    mirror: bool = False,
    regime: str = POOLED,
    equity_drift: float = 0.0,
) -> SimResult:
    """결합 분포에서 보유기간 말 (주식, 환율, 만기별 금리 변화) 를 n_paths 개 뽑는다.

    daily: build_daily_frame 의 결과. 열 'eq', 'fx', '<시장>_pc<j>'.
    vol_mode: 'none'   그대로 다시 뽑기 (묶음 붓스트랩)
              'current' EWMA 표준화 잔차 x 현재 EWMA 변동성 (FHS)
              'longrun' 표준화 잔차 x 전체 기간 변동성
              'blend'   표준화 잔차 x sqrt((현재^2 + 전체^2) / 2). 반년 사이 변동성이 평균으로 돌아가는 것을 거칠게 반영한 가정.
    in_pool: 뽑아도 되는 날짜 표시 (국면). None 이면 전부.
    mirror: 금리 요인 점수의 부호를 뒤집는다 (주식-금리 동조성의 방향만 반대로).
    equity_drift: 보유기간 주식 기대수익률(소수). 기본 0.
    """
    if vol_mode not in ("none", "current", "longrun", "blend"):
        raise ValueError("vol_mode must be none | current | longrun | blend")
    X = daily.to_numpy(dtype=float)
    T, d = X.shape
    pool = np.ones(T, dtype=bool) if in_pool is None else np.asarray(in_pool, dtype=bool)
    if pool.sum() < 2:
        raise ValueError("표본이 너무 적다")
    cols = list(daily.columns)
    if vol_mode == "none":
        Z, scale = X.copy(), np.ones(d)
    else:
        sig, sig_next = ewma_vol(X, lam)
        Z = X / sig
        # 뽑는 표본 안에서 표준편차 1 로 맞춘다: 국면이 달라도 변동성은 같은 목표값이고, 차이는 동조성에서만 온다
        sd = Z[pool].std(axis=0)
        Z = np.where(sd > 0, Z / np.where(sd > 0, sd, 1.0), 0.0)  # 움직임이 없는 열(환율 자료 없음 등)은 0
        longrun = X.std(axis=0)
        scale = {"current": sig_next, "longrun": longrun, "blend": np.sqrt(0.5 * (sig_next**2 + longrun**2))}[vol_mode]
    Z = Z - Z[pool].mean(axis=0)  # 중심 0: 과거 평균 수익률·금리 추세를 쓰지 않는다
    if mirror:
        for j, c in enumerate(cols):
            if "_pc" in c:
                Z[:, j] = -Z[:, j]
    rng = np.random.default_rng(seed)
    pos = stationary_bootstrap_indices(pool, n_paths, horizon_days, block, rng)
    S = Z[pos] * scale  # (n, H, d)
    ie, ifx = cols.index("eq"), cols.index("fx")
    eq = np.prod(1.0 + S[:, :, ie], axis=1) * (1.0 + equity_drift) - 1.0
    fx = np.prod(1.0 + S[:, :, ifx], axis=1) - 1.0
    dy, tenors = {}, {}
    for mkt, p in pcas.items():
        idx = [cols.index(f"{mkt}_{c}") for c in p.scores.columns]
        dy[mkt] = p.reconstruct(S[:, :, idx].sum(axis=1))
        tenors[mkt] = p.tenors
    return SimResult(regime=regime, equity=eq, fx=fx, dy=dy, tenors=tenors, n_days_used=int(pool.sum()), mirrored=mirror)


def simulate_regimes(
    daily: pd.DataFrame,
    pcas: Mapping[str, YieldPCA],
    labels: pd.Series,
    horizon_days: int,
    min_regime_days: int = 250,
    **kw,
) -> dict[str, SimResult]:
    """전체·헤지·동반 하락 세 가지 분포. 국면 표본이 min_regime_days 보다 적으면 반대 국면을 뒤집어 쓴다."""
    lab = labels.reindex(daily.index)
    masks = {HEDGE: (lab == HEDGE).to_numpy(), COMOVE: (lab == COMOVE).to_numpy()}
    out = {POOLED: simulate_joint(daily, pcas, horizon_days, regime=POOLED, **kw)}
    for name, other in ((HEDGE, COMOVE), (COMOVE, HEDGE)):
        if masks[name].sum() >= min_regime_days:
            out[name] = simulate_joint(daily, pcas, horizon_days, in_pool=masks[name], regime=name, **kw)
        elif masks[other].sum() >= min_regime_days:
            out[name] = simulate_joint(daily, pcas, horizon_days, in_pool=masks[other], mirror=True, regime=name, **kw)
        else:  # 둘 다 모자라면 전체 표본을 필요한 방향으로 맞춘다
            flip = _needs_flip(daily, pcas, name)
            out[name] = simulate_joint(daily, pcas, horizon_days, mirror=flip, regime=name, **kw)
            out[name] = SimResult(**{**out[name].__dict__, "mirrored": True})
    return out


def _needs_flip(daily: pd.DataFrame, pcas: Mapping[str, YieldPCA], want: str) -> bool:
    """전체 표본의 주식-수준 요인 상관 부호가 원하는 국면과 반대인지."""
    mkt = next(iter(pcas))
    c = float(np.corrcoef(daily["eq"], daily[f"{mkt}_pc1"])[0, 1])  # 금리와의 상관: 양수면 채권이 헤지
    is_hedge = c >= 0
    return is_hedge != (want == HEDGE)


# ---------------------------------------------------------------- 위험 척도, 상관 다시 짝짓기
def var_es(pnl: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """손익 표본의 VaR, ES (양수 = 손실). 가장 나쁜 ceil((1 - level) n) 개의 경계값과 평균.

    ES 정의는 Acerbi & Tasche (2002), "On the coherence of expected shortfall", J. of Banking & Finance 26.
    """
    x = np.sort(np.asarray(pnl, dtype=float))
    k = max(1, int(np.ceil((1.0 - level) * len(x) - 1e-9)))
    return float(-x[k - 1]), float(-x[:k].mean())


def es_lastaxis(pnl: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """마지막 축이 표본인 배열의 (VaR, ES). var_es 와 같은 정의."""
    n = pnl.shape[-1]
    k = max(1, int(np.ceil((1.0 - level) * n - 1e-9)))
    part = np.partition(pnl, k - 1, axis=-1)[..., :k]
    return -part.max(axis=-1), -part.mean(axis=-1)


def rank_pairing(a: np.ndarray, b: np.ndarray, rho: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """a, b 의 주변분포는 그대로 두고 순위 상관만 rho 근처가 되게 다시 짝짓는 위치 (ia, ib).

    정규 copula 에서 뽑은 순위에 맞춰 정렬된 표본을 배치한다 (Iman & Conover 1982,
    Communications in Statistics B11 의 두 변수 경우). a[ia] 와 b[ib] 를 같은 행으로 쓰면 된다.
    """
    n = len(a)
    if len(b) != n:
        raise ValueError("길이가 다르다")
    z1 = rng.standard_normal(n)
    z2 = rho * z1 + np.sqrt(max(1.0 - rho * rho, 0.0)) * rng.standard_normal(n)
    r1, r2 = np.argsort(np.argsort(z1)), np.argsort(np.argsort(z2))
    return np.argsort(a)[r1], np.argsort(b)[r2]
