"""국면 확률의 보정(calibration) 점검.

"P(성장 상승) = 70% 라고 한 달들 중 실제로 성장 상승이었던 달은 몇 %인가"를 본다.

- 신뢰도 표 (reliability table): 예측 확률을 구간으로 나눠 구간별 평균 예측과 실현 빈도를 비교한다.
- Brier 점수: mean((p - o)^2), o 는 0/1 실현값. 작을수록 좋다 (Brier 1950, Monthly Weather Review 78(1)).
- 기술 점수 (Brier skill score): 1 - BS / BS_ref, BS_ref 는 항상 표본 빈도를 내는 예측의 점수.
  0 보다 크면 "늘 평균 빈도만 말하는 것"보다 낫다는 뜻이다.
- 분해 (Murphy 1973): BS ≈ 신뢰도(reliability) - 분해능(resolution) + 불확실성(uncertainty).
  확률을 구간으로 묶어 계산하므로 구간 안 분산 항만큼 어긋난다 (데모에서 최대 0.004). 이산 예측에서만 정확히 성립한다.
  신뢰도 항이 0 에 가까울수록 확률이 실현 빈도와 맞는다.

실현값
------
- 합성 데이터: 생성기의 숨은 국면 (정답).
- 실제 데이터: 정답이 없다. 대신 **사후 판정**을 쓴다. 동행·후행 지표의 기준월 z(발표 시차를 적용하지
  않은 값)를 앞뒤 ``halfwindow`` 개월로 가운데 평균한 값이 양수인가. 즉 "나중에 자료가 다 나온 뒤에 보니
  그 달에 지표가 오르는 중이었나"다. 같은 지표로 만든 판정이라 독립된 정답은 아니다. 실시간 추정(발표 시차,
  한쪽 창)이 사후 판독과 얼마나 맞는지를 보는 점검이다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .config import IndicatorSpec


@dataclass(frozen=True)
class CalibrationResult:
    name: str  # 예: "규칙 기반 P(성장 상승)"
    table: pd.DataFrame  # 열: lo, hi, n, mean_pred, freq
    n: int
    brier: float
    brier_ref: float
    skill: float
    reliability: float
    resolution: float
    base_rate: float


def reliability_table(p: pd.Series, outcome: pd.Series, bins: int) -> pd.DataFrame:
    """구간별 (하한, 상한, 개수, 평균 예측, 실현 빈도). 빈 구간은 NaN."""
    frame = pd.DataFrame({"p": p, "o": outcome}).dropna()
    edges = np.linspace(0.0, 1.0, bins + 1)
    which = np.clip(np.digitize(frame["p"].to_numpy(dtype=float), edges[1:-1]), 0, bins - 1)
    rows = []
    for b in range(bins):
        sel = frame[which == b]
        rows.append({
            "lo": edges[b], "hi": edges[b + 1], "n": len(sel),
            "mean_pred": float(sel["p"].mean()) if len(sel) else np.nan,
            "freq": float(sel["o"].astype(float).mean()) if len(sel) else np.nan,
        })
    return pd.DataFrame(rows)


def brier_score(p: pd.Series, outcome: pd.Series) -> float:
    frame = pd.DataFrame({"p": p, "o": outcome}).dropna()
    if frame.empty:
        return float("nan")
    return float(((frame["p"] - frame["o"].astype(float)) ** 2).mean())


def evaluate(name: str, p: pd.Series, outcome: pd.Series, bins: int, min_obs: int = 1) -> CalibrationResult | None:
    """신뢰도 표와 Brier 점수. 표본이 ``min_obs`` 보다 적으면 None."""
    frame = pd.DataFrame({"p": p, "o": outcome}).dropna()
    n = len(frame)
    if n < max(min_obs, 1):
        return None
    table = reliability_table(frame["p"], frame["o"], bins)
    base = float(frame["o"].astype(float).mean())
    bs = brier_score(frame["p"], frame["o"])
    ref = base * (1.0 - base)
    filled = table[table["n"] > 0]
    reliability = float((filled["n"] * (filled["mean_pred"] - filled["freq"]) ** 2).sum() / n)
    resolution = float((filled["n"] * (filled["freq"] - base) ** 2).sum() / n)
    skill = 1.0 - bs / ref if ref > 0 else float("nan")
    return CalibrationResult(name, table, n, bs, ref, skill, reliability, resolution, base)


def hindsight_outcome(z_ref: pd.DataFrame, specs: Sequence[IndicatorSpec], dimension: str, halfwindow: int) -> pd.Series:
    """사후 판정: 기준월 z 의 가운데 이동평균이 양수인가 (True/False, 판정할 수 없는 달은 NaN).

    미래 값을 쓰는 계산이다. 검증에만 쓰고 신호에는 절대 쓰지 않는다.
    """
    chosen = [s for s in specs if s.dimension == dimension and s.timing != "leading"]
    if not chosen:
        chosen = [s for s in specs if s.dimension == dimension]
    w = pd.Series({s.id: s.weight for s in chosen})
    block = z_ref[w.index]
    den = block.notna().mul(w, axis=1).sum(axis=1)
    comp = block.mul(w, axis=1).sum(axis=1, min_count=1) / den.where(den > 0)
    width = 2 * halfwindow + 1
    centred = comp.rolling(width, min_periods=width, center=True).mean()
    return (centred > 0).where(centred.notna()).astype(object).rename(dimension)


def lead_lag_table(z: pd.DataFrame, target: pd.DataFrame, specs: Sequence[IndicatorSpec],
                   horizons: Sequence[int] = (0, 3, 6, 9, 12), min_obs: int = 36) -> pd.DataFrame:
    """지표 z_t 와 k 개월 뒤 동행 합성지수의 상관. 어떤 지표가 얼마나 앞서는지 보는 표.

    전체 표본으로 계산한 사후 진단이다 (신호에는 쓰지 않는다). 상관이 가장 큰 k 가 그 지표의 선행 개월 수 추정이다.
    """
    rows = []
    for spec in specs:
        y = target[spec.dimension]
        row = {"id": spec.id, "name": spec.name, "dimension": spec.dimension, "timing": spec.timing}
        best, best_k = -np.inf, None
        for k in horizons:
            pair = pd.DataFrame({"z": z[spec.id], "y": y.shift(-k)}).dropna()
            corr = float(pair["z"].corr(pair["y"])) if len(pair) >= min_obs else np.nan
            row[f"h{k}"] = corr
            if not np.isnan(corr) and corr > best:
                best, best_k = corr, k
        row["best"] = best_k
        rows.append(row)
    return pd.DataFrame(rows).set_index("id")
