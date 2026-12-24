"""Markdown report and terminal summary (Korean)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import Analysis
from .dependence import mean_offdiag

DISCLAIMER = "이 리포트는 투자 권유가 아니라 계산 결과다."

REGIME_KO = {"calm": "평온", "elevated": "상승", "stress": "스트레스", "all": "전체"}
METHOD_KO = {
    "tail_risk_budget": "꼬리위험 예산 (ES 기여도)",
    "min_cvar": "최소 CVaR (자산별 상한)",
    "min_cvar_div": "최소 CVaR (분산 제약)",
    "equal_weight": "동일가중",
    "60_40": "60/40",
    "erc_vol": "변동성 ERC",
}
BT_KO = {
    "normal": "정규분포",
    "historical": "역사적 시뮬레이션",
    "evt": "EVT (비조건부)",
    "cond_normal": "EWMA + 정규",
    "cond_evt": "EWMA + EVT",
    "garch_evt": "AR(1)-GARCH + EVT",
    "regime_evt": "국면별 EVT (단독)",
    "regime_shrunk": "국면별 EVT (부분 풀링)",
    "regime_smooth": "연속 공변량 EVT",
    "garch_regime": "AR(1)-GARCH + 국면 (부분 풀링)",
}
THRESHOLD_KO = {
    "forward_stop": "순차 적합도 검정(AD) + ForwardStop",
    "strong_stop": "순차 적합도 검정(AD) + StrongStop",
    "quantile": "고정 분위수",
    "quantile-fallback": "고정 분위수(후보 부족)",
    "stability-heuristic": "v1 휴리스틱(진단용)",
}
VOL_KO = {"ar1_garch": "AR(1)-GARCH(1,1) 가우시안 QML", "ar1_garch_t": "AR(1)-GARCH(1,1) Student-t",
          "garch": "GARCH(1,1) 상수 평균", "ewma": "EWMA(0.94)", "none": "필터 없음"}


# --------------------------------------------------------------------------- #
# formatting helpers
# --------------------------------------------------------------------------- #
def _missing(x) -> bool:
    return x is None or (isinstance(x, (float, np.floating)) and np.isnan(x))


def pct(x: float, digits: int = 2) -> str:
    if _missing(x):
        return "-"
    if np.isinf(x):
        return "∞"
    return f"{100.0 * x:.{digits}f}%"


def pp(x: float, digits: int = 1) -> str:
    """Signed percentage points."""
    if _missing(x):
        return "-"
    return f"{100.0 * x:+.{digits}f}%p"


def pct_ci(x: float, lo: float, hi: float, digits: int = 2) -> str:
    if _missing(x):
        return "-"
    return f"{pct(x, digits)} [{pct(lo, digits)}, {pct(hi, digits)}]"


def num(x: float, digits: int = 2) -> str:
    if _missing(x):
        return "-"
    if np.isinf(x):
        return "∞"
    return f"{x:.{digits}f}"


def num_ci(x: float, lo: float, hi: float, digits: int = 2) -> str:
    if _missing(x):
        return "-"
    return f"{x:.{digits}f} [{num(lo, digits)}, {num(hi, digits)}]"


def pval(p: float) -> str:
    if _missing(p):
        return "-"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def lam_str(lam: float) -> str:
    if _missing(lam):
        return "-"
    return "∞(국면 구분 안 함)" if np.isinf(lam) else f"{lam:g}"


def regime_ko(name: str) -> str:
    return f"{REGIME_KO[name]}({name})" if name in REGIME_KO else name


def md_table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _level_label(q: float) -> str:
    return f"{100 * q:g}%"


def _get(row, key, default=np.nan):
    try:
        v = row[key]
    except (KeyError, IndexError):
        return default
    return default if _missing(v) else v


# --------------------------------------------------------------------------- #
# sections
# --------------------------------------------------------------------------- #
def _header(a: Analysis) -> list[str]:
    dc = a.config["data"]
    if a.demo:
        world = a.config.get("synthetic", {}).get("world", "skewed")
        src = f"합성 데이터(--demo, 실제 시장 데이터 아님, world={world})"
    else:
        src = f"{dc['source']}"
    r = a.returns
    return [
        f"# 꼬리위험 배분 리포트 ({a.asof:%Y-%m-%d} 기준)",
        "",
        f"> {DISCLAIMER}",
        "",
        f"- 데이터: {src}",
        f"- 표본: {r.index[0]:%Y-%m-%d} ~ {r.index[-1]:%Y-%m-%d}, {len(r)}영업일, 자산 {len(r.columns)}개 "
        f"({', '.join(r.columns)})",
        "- 수익률은 일별 로그수익률, VaR·ES는 1일 손실률(양수 = 손실)이다.",
        "",
    ]


def _regime_section(a: Analysis) -> list[str]:
    info = a.regime_info
    names = a.regimes.names
    cuts = info["cuts"]
    qs = a.regimes.quantiles
    bands = []
    for i, name in enumerate(names):
        lo = "-" if i == 0 else f"{cuts[i - 1]:.1f}"
        hi = "-" if i == len(names) - 1 else f"{cuts[i]:.1f}"
        share = info["counts"][name] / max(info["counts"].sum(), 1)
        mark = " (현재)" if name == info["current"] else ""
        bands.append([regime_ko(name) + mark, lo, hi, str(int(info["counts"][name])), pct(share, 1)])
    moved = ("바뀌지 않음" if info["previous"] == info["current"]
             else f"{regime_ko(info['previous'])} → {regime_ko(info['current'])}")
    return [
        "## 1. 현재 불확실성 국면",
        "",
        f"- 현재 국면: **{regime_ko(info['current'])}**, 이 국면이 {info['run_length']}영업일째 이어지는 중",
        f"- {info['lookback_days']}영업일 전({info['previous_date']:%Y-%m-%d}): {regime_ko(info['previous'])}, "
        f"판정값 {info['previous_smoothed']:.1f} (백분위 {pct(info['previous_percentile'], 0)}) → "
        f"지금 {info['smoothed']:.1f} (백분위 {pct(info['percentile'], 0)}). 국면 변화: {moved}",
        f"- 불확실성 지수({info['series']}): 최근 원자료 {info['epu_last']:.1f} ({info['epu_last_date']:%Y-%m-%d}), "
        "판정값은 평활·시차를 적용한 값이다",
        f"- 국면 경계: 판정값의 표본 분위수 {', '.join(_level_label(q) for q in qs)} "
        "(전체 표본으로 정한 경계다. 한계 절 참고)",
        "",
        md_table(["국면", "하한", "상한", "일수", "비중"], bands),
        "",
    ]


def _asset_section(a: Analysis) -> list[str]:
    levels = [float(q) for q in a.config["evt"]["levels"]]
    ci = a.config["evt"]["ci_level"]
    sh, sm = a.shrinkage.get("regime_shrunk"), a.shrinkage.get("regime_smooth")
    src_ko = {"walk-forward": "자산별 워크포워드 예측 점수의 합으로 고름", "config": "설정 파일에서 지정",
              "default": "기본값"}
    out = [
        "## 2. 자산별 꼬리 추정 (국면별)",
        "",
        "임계값은 전체 표본에서 하나를 정한다. 국면별 꼬리는 세 가지로 추정했다.",
        "",
        "- **단독**: 국면마다 초과확률과 GPD 모수(ξ, β)를 따로 추정. 대괄호는 "
        f"{_level_label(ci)} 프로파일 가능도 구간. `*`는 초과 관측이 부족해 전체 표본 모수를 빌린 국면.",
        "- **부분 풀링**: 국면 추정치를 전체 표본 쪽으로 당긴 것(가중 가능도). 당기는 정도 λ는 "
        "'전체 표본에서 빌려 온 초과 관측 수'다. 0이면 단독, ∞이면 국면을 나누지 않은 것과 같다. "
        "대괄호는 λ를 고정했을 때의 근사 구간이라 실제 불확실성보다 좁다.",
        "- **연속 모형**: 국면을 자르지 않고 ξ, log β, 초과확률을 불확실성 지수의 1차 함수로 둔 것.",
        "",
    ]
    if sh is not None:
        out.append(f"부분 풀링 λ: GPD {lam_str(sh.lam_gpd)}, 초과확률 {lam_str(sh.lam_rate)} "
                   f"({src_ko.get(sh.source, sh.source)}).")
    if sm is not None:
        out.append(f"연속 모형 기울기 벌점: GPD {lam_str(sm.lam_gpd)}, 초과확률 {lam_str(sm.lam_rate)} "
                   f"({src_ko.get(sm.source, sm.source)}).")
    out += ["", "ξ가 클수록 꼬리가 두껍다. 주 추정치는 부분 풀링이고, 단독 추정은 비교용이다.", ""]
    for name, at in a.assets.items():
        fit = at.tails.pooled
        ch = at.choice
        extra = ""
        if ch.method in ("forward_stop", "strong_stop"):
            extra = (f", 후보 {len(ch.table)}개 중 아래쪽 {ch.n_rejected}개 기각(α={ch.alpha:g})"
                     + (" — **모든 후보 기각, 고정 분위수로 대체**" if ch.all_rejected else ""))
            row = ch.table[np.isclose(ch.table["quantile"], ch.quantile)]
            if not row.empty and "p_nc" in row.columns:
                extra += (f", 고른 임계값에서 AD p={pval(float(row['p_ad'].iloc[0]))}, "
                          f"Northrop-Coleman 점수검정 p={pval(float(row['p_nc'].iloc[0]))}")
        out += [
            f"### {name}",
            "",
            f"임계값: 손실률 {pct(ch.threshold)} (분위수 {_level_label(ch.quantile)}, "
            f"{THRESHOLD_KO.get(ch.method, ch.method)}{extra}), 초과 {fit.n_exc}개, "
            f"극단지수(runs, r=1) {fit.extremal_index:.2f}",
            "",
        ]
        header = ["국면", "일수", "초과수", "ξ 단독", "ξ 풀링"]
        for q in levels:
            header += [f"VaR {_level_label(q)} 풀링", f"ES {_level_label(q)} 단독", f"ES {_level_label(q)} 풀링"]
        rows = []
        for reg, row in at.table.iterrows():
            star = "*" if _get(row, "pooled_params", False) else ""
            cur = " (현재)" if reg == a.regime_info["current"] else ""
            pooled_row = reg == "all"
            cells = [regime_ko(str(reg)) + star + cur, str(int(row["n"])), str(int(row["n_exc"])),
                     num_ci(row["xi"], row["xi_lo"], row["xi_hi"]),
                     "-" if pooled_row else num_ci(_get(row, "xi_s"), _get(row, "xi_s_lo"), _get(row, "xi_s_hi"))]
            for q in levels:
                cells.append("-" if pooled_row else pct_ci(_get(row, f"VaR_{q}_s"), _get(row, f"VaR_{q}_s_lo"),
                                                           _get(row, f"VaR_{q}_s_hi")))
                cells.append(pct_ci(_get(row, f"ES_{q}"), _get(row, f"ES_{q}_lo"), _get(row, f"ES_{q}_hi")))
                cells.append("-" if pooled_row else pct_ci(_get(row, f"ES_{q}_s"), _get(row, f"ES_{q}_s_lo"),
                                                           _get(row, f"ES_{q}_s_hi")))
            rows.append(cells)
        out += [md_table(header, rows), ""]
        s = at.smooth_now
        if s:
            parts = [f"ξ {num_ci(s['xi'], s.get('xi_lo', np.nan), s.get('xi_hi', np.nan))}"]
            for q in levels:
                if f"ES_{q}" in s:
                    parts.append(f"ES {_level_label(q)} {pct_ci(s[f'ES_{q}'], s[f'ES_{q}_lo'], s[f'ES_{q}_hi'])} "
                                 f"(평온 국면 중앙값에서는 {pct(s[f'ES_{q}_calm'])})")
            out += [f"연속 모형, 현재 지수 값에서: {', '.join(parts)}. 지수 1표준편차당 기울기: "
                    f"ξ {s['slope_xi']:+.3f}, log β {s['slope_logbeta']:+.3f}, 초과확률 로짓 {s['slope_rate']:+.3f}.", ""]
    return out


def _stat(t) -> str:
    """LR statistic with its degrees of freedom, or a note when fewer than two regimes had their own fit."""
    if t.df == 0 or np.isnan(t.stat):
        return "검정 불가"
    return f"{t.stat:.1f} (df {t.df})"


def _test_section(a: Analysis) -> list[str]:
    out = [
        "## 3. 국면 간 차이 검정",
        "",
        "귀무가설은 '국면이 달라도 꼬리가 같다'이다. LR(ξ, β)는 두 모수가 모두 같다는 가설, "
        "LR(ξ)는 형상모수만 같다는 가설, 초과확률은 임계값을 넘는 빈도가 같다는 가설이다. "
        "p값은 세 가지다. χ²와 모수적 부트스트랩(부트)은 초과 관측이 서로 독립이라고 본다. "
        "순환이동은 국면 라벨을 손실 시계열에 대해 통째로 밀어서 얻은 p값으로, "
        "변동성 군집과 국면의 지속성을 그대로 둔 채 계산하므로 셋 중 가장 보수적이고 믿을 만하다. "
        "자체 추정이 가능한 국면이 둘 미만이면 '검정 불가'로 표시한다.",
        "",
    ]
    rows = []
    for name, at in a.assets.items():
        joint, shape, rate = at.tests
        sh = at.shift or {}
        rows.append([name, _stat(joint), pval(joint.pvalue), pval(joint.pvalue_boot), pval(sh.get("joint", np.nan)),
                     _stat(shape), pval(shape.pvalue), pval(shape.pvalue_boot),
                     _stat(rate), pval(rate.pvalue), pval(sh.get("rate", np.nan))])
    out += [md_table(["자산", "LR(ξ, β)", "p(χ²)", "p(부트)", "p(순환이동)", "LR(ξ)", "p(χ²)", "p(부트)",
                      "초과확률 χ²", "p(χ²)", "p(순환이동)"], rows), ""]
    return out


def _conditional_section(a: Analysis) -> list[str]:
    levels = [float(q) for q in a.config["evt"]["levels"]]
    model = VOL_KO.get(a.config["evt"]["vol_model"], a.config["evt"]["vol_model"])
    out = [
        "## 4. 오늘 변동성 기준 1일 VaR·ES (조건부 EVT)",
        "",
        f"{model} 필터로 표준화한 잔차에 GPD를 맞추고, 다음 영업일의 평균·변동성 예측치를 적용했다 "
        "(McNeil & Frey 2000). 2절은 '이런 국면의 평균적인 하루', 이 표는 '지금 변동성에서의 내일'이다.",
        "",
    ]
    header = ["자산", "다음 날 변동성(연율)", "잔차 ξ"]
    for q in levels:
        header += [f"VaR {_level_label(q)}", f"ES {_level_label(q)}"]
    rows = []
    for name, at in a.assets.items():
        cells = [name, pct(at.sigma_next * np.sqrt(252.0), 1), f"{at.cond_xi:.2f}"]
        for q in levels:
            cells += [pct(at.conditional.loc[q, "VaR"]), pct(at.conditional.loc[q, "ES"])]
        rows.append(cells)
    out += [md_table(header, rows), ""]
    return out


def _tree_section(a: Analysis) -> list[str]:
    tc = a.config["tree"]
    crit = tc["criterion"]
    how = {"permutation": "순열 검정(노드 크기에 비례한 유의수준으로 트리 전체의 잘못된 분할 확률을 "
                          f"{tc.get('alpha', 0.05):g} 이하로 묶음)", "bic": "BIC형 벌점(v1 규칙)",
           "lrt": "Bonferroni 보정 χ²(v1 규칙)"}.get(crit, crit)
    out = [
        "## 5. 트리가 찾은 분할 (국면 경계를 데이터에 맡겼을 때)",
        "",
        "임계값 초과분을 공변량으로 나눴을 때 GPD가 달라지는 분할점을 찾는다. 공변량은 평활 로그 불확실성 지수"
        f"(log_epu)와 그 {tc['change_days']}일 변화(d_log_epu), 분할 판정은 {how}, "
        f"자식 노드 최소 초과수 {tc['min_exceedances']}개"
        + (", 표본을 반으로 나눠 한쪽으로 분할을 고르고 다른 쪽으로 추정(honest)" if tc.get("honest") else "")
        + ". '전체 p'는 '공변량이 꼬리와 아무 관계가 없다'는 가설의 순열 p값이다. "
        "LR은 고른 분할의 가능도비 통계량이고 분할점을 탐색해서 얻은 값이라 χ² 분포로 읽으면 안 된다.",
        "",
    ]
    rows = []
    for r in a.tree.itertuples():
        gp = pval(r.global_p)
        if r.variable is None or (isinstance(r.variable, float) and np.isnan(r.variable)):
            rows.append([r.asset, gp, "분할 없음", "-", "-", f"{r.lr_stat:.1f}", r.leaves])
        else:
            level = f"{r.epu_level:.1f} (분위수 {pct(r.quantile, 0)})" if not np.isnan(r.epu_level) else "-"
            rows.append([r.asset, gp, r.variable, f"{r.split:.3f}", level, f"{r.lr_stat:.1f}", r.leaves])
    out += [md_table(["자산", "전체 p", "첫 분할 변수", "분할점", "지수 수준 환산", "LR", "잎 노드"], rows), ""]
    return out


def _dependence_section(a: Analysis) -> list[str]:
    q = float(a.config["dependence"]["level"])
    out = [
        "## 6. 꼬리 의존성 (국면별)",
        "",
        f"'동반 손실'은 손실 상위 {pct(1 - q, 0)} 구간에 두 자산이 함께 들어갈 조건부 확률의 추정치, "
        f"'동반 이익'은 같은 것을 이익 쪽에서 본 값이다(쌍 평균). 독립이면 둘 다 약 {1 - q:.2f}가 나온다. "
        "타원형 분포와 t-코퓰라에서는 두 값이 같아야 하므로, 동반 손실이 뚜렷이 크면 의존 구조가 비대칭이라는 뜻이다. "
        "t-코퓰라는 변동성 필터 잔차에 맞췄고(상관은 Kendall τ, 자유도 ν는 최대가능도), "
        "대괄호는 블록 부트스트랩 구간이다.",
        "",
    ]
    names = [n for n in a.regimes.names if n in a.dependence]
    if not names:
        return out + ["국면별 표본이 부족해 계산하지 않았다.", ""]
    asym = a.asymmetry.set_index("regime") if not a.asymmetry.empty else pd.DataFrame()
    rows = []
    for n in names:
        cop = a.copulas.get(n)
        lam_mean = "-"
        nu = "-"
        if cop is not None:
            lam = cop.tail_dependence
            lam_mean = f"{lam[~np.eye(lam.shape[0], dtype=bool)].mean():.2f}"
            nu = f"{cop.nu:.1f}" + ("" if np.isnan(cop.nu_ci[0]) else f" [{cop.nu_ci[0]:.1f}, {cop.nu_ci[1]:.1f}]")
        rows.append([regime_ko(n) + (" (현재)" if n == a.regime_info["current"] else ""),
                     f"{mean_offdiag(a.dependence[n]):.2f}",
                     num(asym.loc[n, "joint_gain"]) if n in asym.index else "-", nu, lam_mean])
    out += [md_table(["국면", "동반 손실(쌍 평균)", "동반 이익(쌍 평균)", "t-코퓰라 ν", "t-코퓰라 λ(쌍 평균)"], rows), ""]
    cur = a.regime_info["current"]
    if not a.dependence_ci.empty:
        cop = a.copulas.get(cur)
        assets = list(a.returns.columns)
        rows = []
        for r in a.dependence_ci.itertuples():
            x, y = r.pair.split(" - ")
            cell = "-"
            if cop is not None:
                i, j = assets.index(x), assets.index(y)
                lam = cop.tail_dependence[i, j]
                cell = (f"{lam:.2f}" if cop.lambda_lo is None
                        else f"{lam:.2f} [{cop.lambda_lo[i, j]:.2f}, {cop.lambda_hi[i, j]:.2f}]")
            rows.append([r.pair, num_ci(r._2, r.lo, r.hi), cell])
        out += [f"현재 국면({regime_ko(cur)})의 자산 쌍별 값. 경험적 추정은 수준 {_level_label(q)}에서의 값이고 "
                "t-코퓰라 λ는 극한값이라 수준이 달라 직접 비교하는 숫자가 아니다.", "",
                md_table(["자산 쌍", f"동반 손실 λ({_level_label(q)}) 경험적", "t-코퓰라 λ"], rows), ""]
    if not a.engines.empty:
        rows = [[r.portfolio, _level_label(r.level), pct(r.fhs), pct(r.t_copula), f"{r.t_copula / r.fhs:.2f}"]
                for r in a.engines.itertuples()]
        out += ["시나리오 엔진 비교 (현재 국면, 오늘 변동성, 주변분포는 같고 의존 구조만 다름). "
                "FHS는 과거에 실제로 같이 일어난 순위 조합을 그대로 쓰고, t-코퓰라는 모든 쌍에 하나의 ν와 대칭 꼬리를 가정한다.", "",
                md_table(["포트폴리오", "ES 수준", "FHS", "t-코퓰라", "t-코퓰라 / FHS"], rows), ""]
    return out


def _weights_rows(tab: pd.DataFrame, assets: list[str]) -> list[list[str]]:
    rows = []
    for method, r in tab.iterrows():
        rows.append([METHOD_KO.get(str(method), str(method))] + [pct(r[x], 1) for x in assets]
                    + [pct(r["vol"] * np.sqrt(252.0), 1), pct(r["ES"]), pct(r["max_ES_share"], 0),
                       num(_get(r, "n_eff"), 1)])
    return rows


def _weights_section(a: Analysis) -> list[str]:
    ac = a.config["allocation"]
    q = float(ac["level"])
    assets = list(a.returns.columns)
    engine = a.config["scenarios"].get("engine", "fhs")
    header = ["방법"] + assets + ["변동성(연율)", f"ES {_level_label(q)}", "최대 ES 기여 비중", "유효 자산 수"]
    n_eff = ac.get("min_effective_fraction", 0.8) * len(assets)
    out = [
        "## 7. 비중",
        "",
        f"시나리오: 변동성 필터({a.config['scenarios']['vol_model']}) 잔차로 만든 "
        f"{'필터드 역사적 시뮬레이션' if engine == 'fhs' else 't-코퓰라 시뮬레이션'} {a.config['scenarios']['n_sims']}개, "
        f"주변분포 양쪽 꼬리는 GPD. 위험 척도는 ES {_level_label(q)}, 기대수익률은 0으로 둔다(위험만 본다).",
        "",
        "- 꼬리위험 예산: 자산별 ES 기여도를 "
        f"{'설정한 예산 비율' if ac.get('budgets') else '균등'}에 맞춘 비중.",
        f"- 최소 CVaR (자산별 상한): 자산별 {pct(ac['lower'], 0)}~{pct(ac['upper'], 0)}. "
        "기대수익률이 없으면 답이 상한에 붙는다. 비교용이다.",
        f"- 최소 CVaR (분산 제약): 상한 대신 '유효 자산 수(비중 엔트로피의 지수) ≥ {n_eff:.1f}' 하나만 건다. "
        "제약은 항상 걸려 있지만 답이 상한 모서리가 아니라 내부에 놓인다.",
        "- 최소 CVaR은 두 경우 모두 시나리오 전체를 쓴다(절단면 알고리즘)."
        if ac.get("lp_max_scenarios") is None else
        f"- 최소 CVaR은 시나리오 {ac['lp_max_scenarios']}개를 무작위로 뽑아 푼다(설정값).",
        "",
        f"### 7.1 현재 국면 {regime_ko(a.regime_info['current'])}, 오늘 변동성 기준",
        "",
        md_table(header, _weights_rows(a.weights_current, assets)),
        "",
    ]
    if not a.why.empty:
        st = a.stability
        norm_ratio = float(np.exp(-0.5 * _norm_ppf(q) ** 2) / np.sqrt(2 * np.pi) / (1 - q))
        out += [
            "### 7.2 꼬리위험 예산과 변동성 ERC는 왜 다른가",
            "",
            f"'ES/변동성'은 자산 단독의 ES를 변동성으로 나눈 값(정규분포면 {norm_ratio:.2f})이다. "
            "'ERC에서의 ES 기여'는 변동성 ERC 비중으로 들고 있을 때 그 자산이 포트폴리오 ES에서 차지하는 몫으로, "
            f"모두 {pct(1 / len(assets), 1)}이면 ERC가 꼬리에서도 균형이라는 뜻이다. "
            "'꼬리 배수'는 그 몫을 변동성 기여 몫으로 나눈 값이다(1보다 크면 변동성이 말해 주는 것보다 꼬리에서 더 잃는다). "
            "'타원형 쌍둥이'는 공분산은 같고 모양만 다변량 t인 시나리오에 같은 꼬리위험 예산을 적용한 비중으로, "
            "분포가 타원형이면 ERC와 같아야 한다. 이 열과 ERC의 차이는 계산 잡음이고, "
            "꼬리위험 예산과 이 열의 차이가 꼬리 모양·꼬리 의존성에서 온 부분이다.",
            "",
        ]
        head = ["자산", "ES/변동성", "ERC에서의 ES 기여", "꼬리 배수", "변동성 ERC", "꼬리위험 예산", "차이",
                "타원형 쌍둥이"]
        if st is not None and not st.diffs.empty:
            head += [f"차이의 {_level_label(st.level)} 부트스트랩 구간", "판정"]
        rows = []
        for name, r in a.why.iterrows():
            cells = [str(name), f"{r['es_over_vol']:.2f}", pct(r["es_share_at_erc"], 1), f"{r['tail_beta']:.2f}",
                     pct(r["w_erc"], 1), pct(r["w_trb"], 1), pp(r["diff"]), pct(r["w_trb_twin"], 1)]
            if st is not None and not st.diffs.empty:
                d = st.diffs.loc[("tail_risk_budget - erc_vol", name)]
                cells += [f"[{pp(d['lo'])}, {pp(d['hi'])}]", "잡음 범위" if d["noise"] else "차이 있음"]
            rows.append(cells)
        out += [md_table(head, rows), ""]
        if st is not None:
            out += [f"부트스트랩: 현재 국면의 날짜를 {st.block}일 블록으로 {st.n_boot}회 재표집해 시나리오와 비중을 다시 계산했다. "
                    "구간이 0을 포함하면 두 방법의 차이를 표본 잡음과 구별할 수 없다.", ""]
    up = a.update
    if up and "previous" in up:
        out += [
            "### 7.3 직전 대비 조정 (회전율 고려)",
            "",
            f"직전 비중: {up['source']}. 목표는 7.1의 꼬리위험 예산 비중이다. "
            f"전체 이동(양방향 회전율)이 {pct(a.config['allocation'].get('turnover_band', 0.02), 0)} 미만이면 그대로 두고, "
            f"넘으면 목표 쪽으로 옮기되 한 번에 {pct(a.config['allocation'].get('max_turnover', 0.2) or 0, 0)}까지만 옮긴다. "
            "'잡음 폭'은 목표 비중의 부트스트랩 구간 반폭이고, 변화가 그보다 작으면 굳이 따라갈 근거가 약하다.",
            "",
        ]
        rows = []
        for x in assets:
            noise = up.get("noise_halfwidth")
            within = up.get("within_noise")
            rows.append([x, pct(up["previous"][x], 1), pct(up["target"][x], 1), pp(up["target"][x] - up["previous"][x]),
                         "-" if noise is None else f"±{100 * noise[x]:.1f}%p",
                         "-" if within is None else ("잡음 범위" if within[x] else "변화 있음"),
                         pct(up["proposal"][x], 1)])
        out += [md_table(["자산", "직전", "목표", "변화", "잡음 폭", "판정", "조정안"], rows), "",
                f"목표까지의 회전율 {pct(up['turnover_full'], 1)}, 이번에 쓰는 회전율 {pct(up['turnover_used'], 1)}"
                + ("" if up.get("traded") else " (이동이 기준보다 작아 조정하지 않음)") + ".", ""]
    out += ["### 7.4 국면별 비중 (그 국면의 평균 변동성 기준)", ""]
    for reg, tab in a.weights_by_regime.items():
        cur = " (현재)" if reg == a.regime_info["current"] else ""
        out += [f"**{regime_ko(reg)}{cur}**", "", md_table(header, _weights_rows(tab, assets)), ""]
    return out


def _norm_ppf(q: float) -> float:
    from scipy import stats

    return float(stats.norm.ppf(q))


def _portfolio_section(a: Analysis) -> list[str]:
    p = a.portfolio
    if p is None:
        return ["## 8. 내 포트폴리오", "",
                "포트폴리오 파일이 없어 생략했다. `portfolio.local.yaml`을 만들거나 `--portfolio`로 지정한다.", ""]
    levels = [float(q) for q in a.config["evt"]["levels"]]
    example = " (예시 파일의 가상 보유 내역)" if a.portfolio_source and "example" in a.portfolio_source else ""
    shown = Path(a.portfolio_source).name if a.portfolio_source else "-"
    ch = p.choice
    thr = (f"임계값 분위수 {_level_label(p.threshold_quantile)}"
           + (f" ({THRESHOLD_KO.get(ch.method, ch.method)})" if ch is not None else ""))
    sh = p.shrinkage
    out = [
        "## 8. 내 포트폴리오",
        "",
        f"- 파일: `{shown}`{example}",
        f"- 평가금액 합계: {p.total:,.0f} {p.currency}, 표본 {p.sample[0]:%Y-%m-%d} ~ {p.sample[1]:%Y-%m-%d} "
        f"({p.sample[2]}영업일). 현재 비중을 과거 수익률에 그대로 적용한 가상 이력이다.",
        f"- {thr}, 국면 차이 LR(ξ, β) = {_stat(p.test)}, p(χ²) = {pval(p.test.pvalue)}, "
        f"p(순환이동) = {pval(p.shift_p)}",
        f"- 부분 풀링 λ: GPD {lam_str(sh.lam_gpd)}, 초과확률 {lam_str(sh.lam_rate)}"
        + (" (이 포트폴리오의 워크포워드에서 고름)" if sh.source == "walk-forward" else ""),
        "",
        f"### 8.1 국면별 1일 VaR·ES (현재 국면: {regime_ko(p.current)})",
        "",
        "'풀링'이 주 추정치, '단독'은 국면만으로 추정한 값(프로파일 구간)이다.",
        "",
    ]
    header = ["국면", "수준", "VaR 풀링", "ES 풀링", "ES 금액(풀링)", "ES 단독", "ξ 풀링", "ξ 단독", "초과수"]
    rows = []
    for (reg, q), r in p.risk.iterrows():
        star = "*" if r["pooled_params"] else ""
        cur = " (현재)" if reg == p.current else ""
        s = p.risk_shrunk.loc[(reg, q)] if (reg, q) in p.risk_shrunk.index else None
        rows.append([regime_ko(reg) + star + cur, _level_label(q),
                     "-" if s is None else pct_ci(s["VaR"], s["VaR_lo"], s["VaR_hi"]),
                     "-" if s is None else pct_ci(s["ES"], s["ES_lo"], s["ES_hi"]),
                     "-" if s is None else f"{s['ES'] * p.total:,.0f}",
                     pct_ci(r["ES"], r["ES_lo"], r["ES_hi"]),
                     "-" if s is None else f"{s['xi']:.2f}", f"{r['xi']:.2f}", str(int(r["n_exc"]))])
    out += [md_table(header, rows), ""]
    tab = p.risk_shrunk if not p.risk_shrunk.empty else p.risk
    if p.current != p.calm:
        comp = []
        for q in levels:
            if (p.current, q) in tab.index and (p.calm, q) in tab.index:
                ratio = tab.loc[(p.current, q), "ES"] / tab.loc[(p.calm, q), "ES"]
                comp.append(f"ES {_level_label(q)} {ratio:.2f}배")
        if comp:
            out += [f"현재 국면의 ES는 평온 국면 대비 {', '.join(comp)} (풀링 기준).", ""]
    else:
        out += ["현재 국면이 평온 국면이다. 다른 국면 행은 국면이 바뀌면 어디까지 커지는지 보는 용도다.", ""]
    sig = p.conditional.attrs.get("sigma_next", float("nan"))
    out += [
        f"오늘 변동성 기준(조건부 EVT, 다음 날 변동성 연율 {pct(sig * np.sqrt(252.0), 1)}): "
        + ", ".join(f"VaR {_level_label(q)} {pct(p.conditional.loc[q, 'VaR'])} / "
                    f"ES {_level_label(q)} {pct(p.conditional.loc[q, 'ES'])}" for q in levels),
        "",
    ]
    if not p.engines.empty and {"fhs", "t_copula"} <= set(p.engines.index):
        parts = []
        for q in levels:
            f, t = p.engines.loc["fhs", f"ES_{q}"], p.engines.loc["t_copula", f"ES_{q}"]
            parts.append(f"ES {_level_label(q)} FHS {pct(f)} / t-코퓰라 {pct(t)} ({t / f:.2f}배)")
        out += ["시나리오 엔진별(현재 국면, 오늘 변동성): " + ", ".join(parts) + ".", ""]
    out += [
        "### 8.2 종목별 꼬리 기여도 (ES 99%, Euler 분해)",
        "",
        "기여 비중의 합은 100%다. 비중보다 기여 비중이 크면 그 종목이 꼬리위험을 끌어올리고 있다는 뜻이다.",
        "",
    ]
    rows = []
    for name, r in p.contributions.iterrows():
        rows.append([str(name), pct(r["weight"], 1), pct(r["ES_share_current"], 1),
                     pct(r["ES_share_calm"], 1), pct(r["standalone_ES_current"])])
    out += [md_table(["종목", "비중", "ES 기여 비중(현재 국면)", "ES 기여 비중(평온 국면)",
                      "단독 ES(현재 국면)"], rows), ""]
    return out


def _backtest_section(a: Analysis) -> list[str]:
    bc = a.config["backtest"]
    out = [
        "## 9. 워크포워드 검증 (표본 외)",
        "",
        f"직전 {bc['window']}일로 추정하고 이후 {bc['step']}일의 1일 VaR·ES를 예측한 뒤 실제 손실과 비교한다. "
        "미래 정보는 쓰지 않고, 부분 풀링의 λ도 그 시점까지의 예측 점수만으로 고른다.",
        "",
        "- Kupiec p: 초과 횟수가 기대와 맞는지(정확 이항분포). 독립성 p: 초과가 연달아 나오는지(순열 검정).",
        "- Z2 p: Acerbi-Szekely Z2. 초과 빈도와 초과 시 손실 크기를 함께 본다. 작으면 꼬리 손실을 과소 예측한 것이다.",
        "- MF p: McNeil-Frey. 초과한 날의 손실이 ES 예측보다 평균적으로 큰지(부트스트랩).",
        "- 틱손실/EVT: VaR 예측의 분위수 손실을 비조건부 EVT 대비 비율로 나타낸 값. 1보다 작으면 더 정확하다. "
        "DM p는 그 차이의 Diebold-Mariano 검정이다.",
        "",
        "초과 횟수만으로는 조건부 모형이 나은지 알 수 없다. 비조건부 모형도 전체 횟수는 맞추기 때문이다. "
        "그래서 틱손실과 국면별 초과율을 같이 본다.",
        "",
    ]
    if not a.backtests:
        return out + ["표본이 짧아 생략했다.", ""]
    for label, tab in a.backtests.items():
        rows = []
        for r in tab.itertuples():
            rows.append([BT_KO.get(r.method, r.method), _level_label(r.level), f"{r.expected:.1f}",
                         str(r.violations), pval(getattr(r, "kupiec_p_exact", np.nan)),
                         pval(getattr(r, "indep_p_exact", np.nan)), num(getattr(r, "z2", np.nan)),
                         pval(getattr(r, "z2_p", np.nan)), pval(getattr(r, "mf_p", np.nan)),
                         num(getattr(r, "tick_vs_evt", np.nan), 3), pval(getattr(r, "dm_p", np.nan))])
        out += [f"**{label}** (검증 {int(tab['days'].iloc[0])}일)", "",
                md_table(["방법", "수준", "기대 초과", "실제 초과", "Kupiec p", "독립성 p", "Z2", "Z2 p", "MF p",
                          "틱손실/EVT", "DM p"], rows), ""]
        wf = a.walkforward.get(label)
        if wf is None or wf.by_regime.empty:
            continue
        q0 = float(sorted(set(wf.by_regime["level"]))[0])
        sub = wf.by_regime[wf.by_regime["level"] == q0]
        names = a.regimes.names
        rows = []
        for m in dict.fromkeys(sub["method"]):
            cells = [BT_KO.get(m, m)]
            for c in range(len(names)):
                r = sub[(sub["method"] == m) & (sub["regime"] == c)]
                cells.append("-" if r.empty else f"{int(r['violations'].iloc[0])} / {r['expected'].iloc[0]:.1f} "
                                                 f"({r['ratio'].iloc[0]:.2f}배)")
            ls = wf.log_scores[wf.log_scores["method"] == m]
            cells.append("-" if ls.empty else f"{ls['diff_vs_evt_per_1000d'].iloc[0]:+.2f}")
            cells.append("-" if ls.empty else pval(ls["dm_p"].iloc[0]))
            rows.append(cells)
        out += [f"예측일의 국면별 초과 횟수 (VaR {_level_label(q0)}, 실제 / 기대)와 꼬리 로그 점수. "
                "국면은 예측 시점에 창 안의 분위수로 정한 것이다. 로그 점수 차이는 1000일당 값이고 클수록 좋다.", "",
                md_table(["방법"] + [regime_ko(n) for n in names] + ["로그 점수 - EVT", "DM p"], rows), ""]
        chosen = []
        for key, ko in (("regime_shrunk", "부분 풀링"), ("regime_smooth", "연속 모형"), ("garch_regime", "GARCH+국면")):
            ch = wf.shrinkage.get(key)
            if ch is not None:
                chosen.append(f"{ko} GPD {lam_str(ch.lam_gpd)} / 초과확률 {lam_str(ch.lam_rate)}")
        if chosen:
            out += ["검증이 끝난 시점에 예측 점수가 가장 좋았던 λ: " + "; ".join(chosen) + ".", ""]
    return out


def regime_verdict(a: Analysis) -> list[str]:
    """Plain-language reading of whether regime conditioning helped out of sample (used in report and JSON)."""
    out = []
    for label, wf in a.walkforward.items():
        s = wf.summary
        if "regime_shrunk" not in set(s["method"]) or "tick_vs_evt" not in s:
            continue
        parts = []
        for r in s[s["method"] == "regime_shrunk"].itertuples():
            sig = "유의" if (not _missing(r.dm_p) and r.dm_p < 0.05) else "유의하지 않음"
            parts.append(f"VaR {_level_label(r.level)} 틱손실 {r.tick_vs_evt:.3f}배(DM p={pval(r.dm_p)}, {sig})")
        out.append(f"{label}: 부분 풀링 국면 EVT 대 비조건부 EVT, " + ", ".join(parts))
    return out


def _limits_section(a: Analysis) -> list[str]:
    out = [
        "## 10. 읽을 때 주의",
        "",
        "- 국면별 초과 관측이 수십~수백 개라 ξ 구간이 넓다. 구간이 겹치면 차이를 단정하지 않는다.",
        "- 임계값은 순차 적합도 검정으로 골랐지만 검정력이 높지 않다. 낮은 임계값이 통과했다고 그 아래가 GPD라는 뜻은 아니다. "
        "`--plots`로 진단 그림을 확인한다.",
        "- 국면 경계는 전체 표본 분위수로 정했다. 2~8절은 표본 내 결과이고 9절만 표본 외 결과다.",
        "- 2절의 프로파일 구간과 3절의 χ²·부트스트랩 p값은 관측이 독립이라고 보고 계산했다. "
        "3절의 순환이동 p값만 시계열 의존을 반영한다.",
        "- 부분 풀링의 구간은 λ와 전체 표본 추정치를 아는 값으로 취급해 좁게 나온다.",
        "- 7.2, 7.3의 잡음 폭에는 국면 판정, 변동성 예측, 모형 선택의 불확실성이 들어 있지 않다.",
    ]
    verdict = regime_verdict(a)
    if verdict:
        out += ["", "국면 조건부 추정이 표본 외에서 도움이 됐는가:"] + [f"- {v}" for v in verdict]
    if a.warnings:
        out += ["", "경고:"] + [f"- {w}" for w in a.warnings]
    if a.notes:
        out += ["", "실행 중 기록:"] + [f"- {n}" for n in a.notes]
    out += ["", f"{DISCLAIMER}", ""]
    return out


def render_markdown(a: Analysis) -> str:
    parts: list[str] = []
    for section in (_header, _regime_section, _asset_section, _test_section, _conditional_section,
                    _tree_section, _dependence_section, _weights_section, _portfolio_section,
                    _backtest_section, _limits_section):
        parts += section(a)
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# terminal summary
# --------------------------------------------------------------------------- #
def _pad(label: str, width: int) -> str:
    used = sum(2 if ord(ch) > 0x1100 else 1 for ch in label)
    return label + " " * max(width - used, 1)


def render_summary(a: Analysis) -> str:
    info = a.regime_info
    q0 = float(a.config["evt"]["levels"][0])
    calm = a.regimes.names[0]
    cur = info["current"]
    moved = "변화 없음" if info["previous"] == cur else f"{regime_ko(info['previous'])}에서 바뀜"
    lines = [
        f"[tail-risk-allocation] {a.asof:%Y-%m-%d} 기준" + ("  (합성 데이터 demo)" if a.demo else ""),
        f"현재 국면: {regime_ko(cur)}, {info['run_length']}영업일째 | 국면 판정값 {info['smoothed']:.1f} "
        f"(백분위 {pct(info['percentile'], 0)}) | {info['lookback_days']}영업일 전 대비 {moved}",
    ]
    sh = a.shrinkage.get("regime_shrunk")
    if sh is not None:
        lines.append(f"부분 풀링 λ: GPD {lam_str(sh.lam_gpd)}, 초과확률 {lam_str(sh.lam_rate)}")
    lines += ["", f"자산별 꼬리 (ES {_level_label(q0)}, 1일, 부분 풀링): 현재 국면 vs 평온 국면"]
    for name, at in a.assets.items():
        t = at.table
        c, k = t.loc[cur], t.loc[calm]
        p = (at.shift or {}).get("joint", np.nan)
        tag = "순환이동"
        if _missing(p):
            joint = at.tests[0]
            p, tag = (joint.pvalue_boot, "부트") if not np.isnan(joint.pvalue_boot) else (joint.pvalue, "χ²")
        lines.append(
            f"  {name:<10} xi {_get(c, 'xi_s', c['xi']):+.2f} "
            f"[{_get(c, 'xi_s_lo', c['xi_lo']):+.2f}, {_get(c, 'xi_s_hi', c['xi_hi']):+.2f}]  "
            f"ES {pct(_get(c, f'ES_{q0}_s', _get(c, f'ES_{q0}')))} vs "
            f"{pct(_get(k, f'ES_{q0}_s', _get(k, f'ES_{q0}')))}  국면차 p({tag})={pval(p)}")
    assets = list(a.returns.columns)
    lines += ["", f"현재 국면 비중 (ES {_level_label(float(a.config['allocation']['level']))} 기준)",
              "  " + " " * 30 + "".join(f"{x:>10}" for x in assets) + f"{'ES':>9}"]
    for method, r in a.weights_current.iterrows():
        label = METHOD_KO.get(str(method), str(method))
        lines.append("  " + _pad(label, 30) + "".join(f"{pct(r[x], 1):>10}" for x in assets) + f"{pct(r['ES']):>9}")
    if not a.why.empty:
        d = a.why["diff"]
        st = a.stability
        flag = {}
        if st is not None and not st.diffs.empty:
            flag = {x: bool(st.diffs.loc[("tail_risk_budget - erc_vol", x), "noise"]) for x in assets}
        lines.append("  " + _pad("꼬리위험 예산 - 변동성 ERC", 30)
                     + "".join(f"{pp(d[x]) + ('' if flag.get(x, True) else '!'):>10}" for x in assets))
        if flag:
            lines.append("  (! = 부트스트랩 잡음 범위를 벗어난 차이)")
    up = a.update
    if up and "previous" in up:
        lines.append("  " + _pad("직전 대비 조정안", 30) + "".join(f"{pct(up['proposal'][x], 1):>10}" for x in assets)
                     + f"  회전율 {pct(up['turnover_used'], 1)}")
    if a.portfolio is not None:
        p = a.portfolio
        tab = p.risk_shrunk if not p.risk_shrunk.empty else p.risk
        lines += ["", f"내 포트폴리오 ({p.total:,.0f} {p.currency}, 부분 풀링)"]
        for reg in dict.fromkeys([p.current, p.calm]):
            for q in [float(x) for x in a.config["evt"]["levels"]]:
                if (reg, q) in tab.index:
                    r = tab.loc[(reg, q)]
                    lines.append(f"  {_pad(regime_ko(reg), 18)} {_level_label(q):>6}  VaR {pct(r['VaR'])}  "
                                 f"ES {pct(r['ES'])} [{pct(r['ES_lo'])}, {pct(r['ES_hi'])}]")
        top = p.contributions["ES_share_current"].sort_values(ascending=False).head(3)
        lines.append("  꼬리 기여 상위: " + ", ".join(f"{n} {pct(v, 0)}" for n, v in top.items()))
    verdict = regime_verdict(a)
    if verdict:
        lines += ["", "표본 외 검증:"] + [f"  {v}" for v in verdict]
    lines += ["", DISCLAIMER]
    return "\n".join(lines)


def write_report(a: Analysis, out_dir: str | Path = "out") -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_demo" if a.demo else ""
    path = out_dir / f"tail_risk_report_{a.asof:%Y%m%d}{suffix}.md"
    path.write_text(render_markdown(a), encoding="utf-8")
    return path
