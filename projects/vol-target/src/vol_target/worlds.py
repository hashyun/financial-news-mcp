"""합성 세계별 모형 순위.

한 가지 과정으로 만든 자료에서만 모형을 비교하면 그 과정과 같은 꼴의 모형이 유리하다. 그래서 변동성 과정이
서로 다른 세 세계(GJR-GARCH, 확률변동성+점프, 국면전환)에서 같은 평가를 돌리고 세계별 순위를 낸다.
어디서나 이기는 모형이 없다는 것을 숫자로 보여 주는 것이 목적이다.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import WORLDS, synthetic_world
from .evaluation import add_combinations, evaluate_horizon, oos_forecasts, qlike_norm, realized_target
from .models import default_models

WORLD_LABELS = {"gjr": "GJR-GARCH", "sv": "확률변동성+점프", "ms": "국면전환"}
MODEL_ORDER = ["ewma", "garch", "gjr", "har", "lhar", "mean", "combo_inv", "combo_opt"]
MODEL_LABELS = {"ewma": "EWMA", "garch": "GARCH", "gjr": "GJR", "har": "HAR", "lhar": "LHAR", "mean": "평균",
                "combo_inv": "역QLIKE", "combo_opt": "최적가중"}


def world_ranking(worlds: tuple[str, ...] = WORLDS, seeds: tuple[int, ...] = (1, 2, 3, 4, 5, 6), n: int = 2500,
                  horizons: tuple[int, ...] = (1, 21), min_train: int = 750, refit_every: int = 126,
                  dist: str = "t", asset_class: str = "equity", n_boot: int = 300, alpha: float = 0.10) -> pd.DataFrame:
    """세계 x 기간 x 모형 별 요약표.

    열:
      loss_latent : 잠재 분산(자료를 만든 sigma2 의 t+1..t+h 평균) 대비 표준형 QLIKE 의 경로 평균. 순위의 기준.
                    실제 자료에서는 볼 수 없는 값이고 합성 자료라서 쓸 수 있다. 수익률 제곱보다 잡음이 훨씬 작다.
      loss_realized: 수익률 제곱 평균 대비 같은 손실 (실제 자료에서 할 수 있는 평가).
      rank        : loss_latent 순위 (1 이 가장 좋음).
      wins        : 경로(seed) 가운데 그 모형이 loss_latent 1등인 수.
      mcs_in      : 수익률 제곱 기준 MCS(1-alpha) 에 남은 경로의 비율.
    """
    rows = []
    for world in worlds:
        acc: dict[tuple[int, str], list[tuple[float, float, bool]]] = {}
        for seed in seeds:
            ohlc, s2 = synthetic_world(f"WORLD_{seed}", n=n, seed=seed, asset_class=asset_class, world=world)
            fcs = oos_forecasts(default_models(dist), ohlc, horizons, min_train, refit_every)
            for h, fc in fcs.items():
                y = realized_target(ohlc, h, "sq")
                latent = s2.rolling(h).mean().shift(-h)
                ext = add_combinations(fc, y, h)
                ev = evaluate_horizon(ext, y, h, alpha=alpha, n_boot=n_boot, seed=seed)
                lat = ext.join(latent.rename("_s"), how="inner").dropna()
                for m in ext.columns:
                    acc.setdefault((h, m), []).append(
                        (float(qlike_norm(lat["_s"], lat[m]).mean()), float(ev.qlike[m]), m in ev.mcs.included))
        for h in sorted({k[0] for k in acc}):
            names = [m for m in MODEL_ORDER if (h, m) in acc]
            lat = np.array([[x[0] for x in acc[(h, m)]] for m in names])  # 모형 x 경로
            wins = (lat.argmin(axis=0)[None, :] == np.arange(len(names))[:, None]).sum(axis=1)
            mean_lat = lat.mean(axis=1)
            rank = mean_lat.argsort().argsort() + 1
            for i, m in enumerate(names):
                rows.append({"world": world, "h": h, "model": m, "loss_latent": mean_lat[i],
                             "loss_realized": float(np.mean([x[1] for x in acc[(h, m)]])), "rank": int(rank[i]),
                             "wins": int(wins[i]), "mcs_in": float(np.mean([x[2] for x in acc[(h, m)]])),
                             "n_paths": len(seeds)})
    return pd.DataFrame(rows)


def render_ranking(table: pd.DataFrame) -> str:
    """세계별 순위표 마크다운."""
    L = ["# 합성 세계별 모형 순위", "",
         "합성 자료에서만 한 비교다. 실제 시장의 모형 우열을 말해 주지 않는다. 이 문서는 투자 권유가 아니라 계산 결과다.", "",
         "- 값: 잠재 분산 대비 표준형 QLIKE (y/f - log(y/f) - 1) 의 경로 평균. 낮을수록 좋다. 괄호 안은 그 세계 안에서의 순위.",
         "- 평균 = 다섯 모형 동일가중, 역QLIKE·최적가중 = 그 시점까지의 표본외 성적으로 배운 가중 결합.",
         f"- 경로 수 {int(table['n_paths'].iloc[0])}개. 세계마다 같은 seed 를 쓰므로 난수는 같고 변동성 과정만 다르다.", ""]
    for h in sorted(table["h"].unique()):
        L.append(f"## {h}일 예측")
        L.append("")
        sub = table[table["h"] == h]
        names = [m for m in MODEL_ORDER if m in set(sub["model"])]
        L.append("| 세계 | " + " | ".join(MODEL_LABELS[m] for m in names) + " | 1등 |")
        L.append("|" + "---|" * (len(names) + 2))
        for w in sub["world"].unique():
            s = sub[sub["world"] == w].set_index("model")
            cells = [f"{s.loc[m, 'loss_latent']:.3f} ({int(s.loc[m, 'rank'])})" for m in names]
            L.append(f"| {WORLD_LABELS.get(w, w)} | " + " | ".join(cells) + f" | {MODEL_LABELS[s['rank'].idxmin()]} |")
        L.append("")
        L.append("수익률 제곱 기준 MCS(90%) 에 남은 경로 비율 (실제 자료에서 할 수 있는 검정으로는 얼마나 구분되는가):")
        L.append("")
        L.append("| 세계 | " + " | ".join(MODEL_LABELS[m] for m in names) + " |")
        L.append("|" + "---|" * (len(names) + 1))
        for w in sub["world"].unique():
            s = sub[sub["world"] == w].set_index("model")
            L.append(f"| {WORLD_LABELS.get(w, w)} | " + " | ".join(f"{100 * s.loc[m, 'mcs_in']:.0f}%" for m in names) + " |")
        L.append("")
    return "\n".join(L)


def write_ranking(table: pd.DataFrame, out_dir: str | Path = "out") -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "model_ranking.md"
    path.write_text(render_ranking(table), encoding="utf-8")
    return path
