"""One-day VaR and Expected Shortfall. Convention: losses are positive, level is the confidence
level (0.99 = 1% tail), inputs are daily simple returns."""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats

from .decomposition import tail_weights

METHODS = ["historical", "normal", "cornish_fisher", "fhs"]
METHOD_LABELS = {"historical": "역사적", "normal": "정규 모수", "cornish_fisher": "수정 (CF·BPC)", "fhs": "FHS(EWMA)",
                 "cf_tail_average": "CF 분위수 꼬리평균 (구식)"}


def historical_var_es(returns, level: float) -> tuple[float, float]:
    """Empirical quantile of losses and the Acerbi-Tasche (2002) tail-average ES."""
    losses = -np.asarray(returns, float)
    return float(np.quantile(losses, level)), float(tail_weights(losses, level) @ losses)


def normal_var_es(returns, level: float) -> tuple[float, float]:
    """VaR = -mu + sigma z_a,  ES = -mu + sigma phi(z_a)/(1-a) (McNeil, Frey & Embrechts 2015, ex. 2.11/2.14)."""
    r = np.asarray(returns, float)
    mu, sd = r.mean(), r.std(ddof=1)
    z = stats.norm.ppf(level)
    return float(-mu + sd * z), float(-mu + sd * stats.norm.pdf(z) / (1.0 - level))


def cornish_fisher_quantile(z: float, skew: float, exkurt: float) -> float:
    """Fourth-moment Cornish-Fisher expansion (Cornish & Fisher 1938; Zangari 1996):
    z_cf = z + (z^2-1)S/6 + (z^3-3z)K/24 - (2z^3-5z)S^2/36,  K = excess kurtosis."""
    return z + (z ** 2 - 1) * skew / 6 + (z ** 3 - 3 * z) * exkurt / 24 - (2 * z ** 3 - 5 * z) * skew ** 2 / 36


def cf_quantile_tail_average_multiplier(z, level: float, skew, exkurt):
    """OLD, non-standard ES multiplier kept for comparison: E[z_cf(Z) | Z > z] for standard normal Z,
    i.e. the tail average of the Cornish-Fisher *quantile function*.

    Integrating the polynomial against phi with int_a^inf z phi = phi(a),
    int z^2 phi = a phi(a) + 1 - Phi(a), int z^3 phi = (a^2 + 2) phi(a) gives
      phi(a)/(1-alpha) * [1 + a S/6 + (a^2-1) K/24 - (2a^2-1) S^2/36].
    This is internally consistent with the CF quantile but it is not the "modified ES"
    used in the literature; the report uses ``modified_es_multiplier`` instead.
    """
    return stats.norm.pdf(z) / (1.0 - level) * (
        1 + z * skew / 6 + (z ** 2 - 1) * exkurt / 24 - (2 * z ** 2 - 1) * skew ** 2 / 36
    )


def _upper_moments(g, nmax: int = 7) -> list:
    """U_n(g) = int_g^inf z^n phi(z) dz for n = 0..nmax, by parts:
    U_0 = 1 - Phi(g), U_1 = phi(g), U_n = g^(n-1) phi(g) + (n-1) U_(n-2)."""
    g = np.asarray(g, float)
    pdf = stats.norm.pdf(g)
    U = [stats.norm.sf(g), pdf]
    for n in range(2, nmax + 1):
        U.append(g ** (n - 1) * pdf + (n - 1) * U[n - 2])
    return U


def modified_es_multiplier(z, level: float, skew, exkurt, operational: bool = True):
    """Modified ES multiplier of Boudt, Peterson & Croux (2008), "Estimation and decomposition of
    downside risk for portfolios with non-normal returns", J. Risk 11(2), eq. for mES.

    The standardised loss is given the second-order Edgeworth density
      g(x) = phi(x) [1 + S/6 He3(x) + K/24 He4(x) + S^2/72 He6(x)],
      He3 = x^3-3x, He4 = x^4-6x^2+3, He6 = x^6-15x^4+45x^2-15,
    and ES is the mean of x beyond the Cornish-Fisher quantile g_a, divided by the nominal tail
    probability 1-alpha:
      E = [U1 + S/6 (U4 - 3U2) + K/24 (U5 - 6U3 + 3U1) + S^2/72 (U7 - 15U5 + 45U3 - 15U1)] / (1-alpha),
    with U_n = int_{g_a}^inf x^n phi(x) dx. In the paper's notation (returns, left tail, h = -g_a)
    U_(q+1) is their I^q up to sign, so this is the same expression written for losses.
    ``operational=True`` floors the result at the CF quantile so that ES >= VaR, which the
    Edgeworth approximation does not guarantee for large skewness/kurtosis.
    """
    g = cornish_fisher_quantile(z, skew, exkurt)
    U = _upper_moments(g)
    e = (U[1] + skew / 6 * (U[4] - 3 * U[2]) + exkurt / 24 * (U[5] - 6 * U[3] + 3 * U[1])
         + skew ** 2 / 72 * (U[7] - 15 * U[5] + 45 * U[3] - 15 * U[1])) / (1.0 - level)
    return np.maximum(e, g) if operational else e


def cornish_fisher_valid(skew: float, exkurt: float, z_max: float = 4.0) -> bool:
    """Is the Cornish-Fisher quantile monotone over the range actually used (|z| <= z_max)?

    z_cf = z + (z^2-1) S/6 + (z^3-3z) K/24 - (2z^3-5z) S^2/36, so
    dz_cf/dz = 1 + z S/3 + (z^2-1) K/8 - (6z^2-5) S^2/36.
    The global condition (Maillard 2012) fails for any slightly negative excess kurtosis even when the
    quantile only turns back far outside every confidence level in use, which made the warning fire on
    most normal samples. Checking the derivative on |z| <= 4 (beyond the 99.99% level) avoids that.
    """
    z = np.linspace(-z_max, z_max, 801)
    d = 1.0 + z * skew / 3.0 + (z ** 2 - 1.0) * exkurt / 8.0 - (6.0 * z ** 2 - 5.0) * skew ** 2 / 36.0
    return bool(d.min() > 0.0)


def cornish_fisher_domain_note(returns) -> str | None:
    """Warning text when the sample skewness/kurtosis of the losses fall outside the domain where the
    Cornish-Fisher quantile is monotone; ``None`` inside the domain."""
    losses = -np.asarray(returns, float)
    sk, ku = float(stats.skew(losses)), float(stats.kurtosis(losses))
    if cornish_fisher_valid(sk, ku):
        return None
    return (f"수정 VaR/ES (Cornish-Fisher): 손실 왜도 {sk:.2f}, 초과첨도 {ku:.2f} 가 쓰는 범위(|z| ≤ 4)에서 전개식이 단조가 아니다. "
            "이 행의 수치는 참고용으로도 믿기 어렵다 (Maillard 2012)")


def _loss_moments(returns):
    losses = -np.asarray(returns, float)
    return losses.mean(), losses.std(ddof=1), stats.skew(losses), stats.kurtosis(losses)


def cornish_fisher_var_es(returns, level: float) -> tuple[float, float]:
    """Modified VaR (Cornish-Fisher quantile; Zangari 1996) and modified ES (Boudt, Peterson & Croux 2008)
    on the loss distribution (skewness sign flipped relative to returns)."""
    mu, sd, s, k = _loss_moments(returns)
    z = stats.norm.ppf(level)
    return (float(mu + sd * cornish_fisher_quantile(z, s, k)),
            float(mu + sd * modified_es_multiplier(z, level, s, k)))


def cf_tail_average_var_es(returns, level: float) -> tuple[float, float]:
    """Same modified VaR, with the OLD tail-average-of-the-quantile ES (see cf_quantile_tail_average_multiplier)."""
    mu, sd, s, k = _loss_moments(returns)
    z = stats.norm.ppf(level)
    return (float(mu + sd * cornish_fisher_quantile(z, s, k)),
            float(mu + sd * cf_quantile_tail_average_multiplier(z, level, s, k)))


def ewma_vol(returns, lam: float = 0.94, init_window: int = 20) -> np.ndarray:
    """EWMA volatility forecasts, length T+1.

    sigma2_t = lam sigma2_{t-1} + (1-lam) r_{t-1}^2 (RiskMetrics Technical Document, 1996).
    Element t uses returns up to t-1 only; the last element is the forecast for the next day.
    The recursion is seeded with the variance of the first ``init_window`` returns.
    """
    r = np.asarray(returns, float)
    s2 = np.empty(len(r) + 1)
    s2[0] = np.mean(r[:init_window] ** 2)
    for t in range(len(r)):
        s2[t + 1] = lam * s2[t] + (1.0 - lam) * r[t] ** 2
    return np.sqrt(s2)


def fhs_var_es(returns, level: float, lam: float = 0.94) -> tuple[float, float]:
    """Filtered historical simulation with EWMA volatility.

    Standardise r_t / sigma_t, rescale by the forecast sigma_{T+1}, then take
    empirical VaR/ES (Hull & White 1998, "Incorporating volatility updating into
    the historical simulation method"; Barone-Adesi, Giannopoulos & Vosper 1999).
    """
    r = np.asarray(returns, float)
    sig = ewma_vol(r, lam)
    return historical_var_es(r / sig[:-1] * sig[-1], level)


_FUNCS = {"historical": historical_var_es, "normal": normal_var_es, "cornish_fisher": cornish_fisher_var_es,
          "cf_tail_average": cf_tail_average_var_es}


def var_es(returns, level: float, method: str, lam: float = 0.94) -> tuple[float, float]:
    if method == "fhs":
        return fhs_var_es(returns, level, lam)
    return _FUNCS[method](returns, level)


def var_es_table(returns: pd.Series, levels: list[float], lam: float = 0.94) -> pd.DataFrame:
    """Long table: one row per (method, level) with VaR and ES as positive loss fractions."""
    rows = []
    for m in METHODS:
        for lv in levels:
            v, e = var_es(returns.to_numpy(), lv, m, lam)
            rows.append({"method": m, "level": lv, "var": v, "es": e})
    return pd.DataFrame(rows)


def rolling_forecasts(returns: pd.Series, level: float, window: int, method: str, lam: float = 0.94) -> pd.DataFrame:
    """Out-of-sample one-day-ahead VaR/ES: the forecast for day t uses returns t-window..t-1 only.

    Returns a frame indexed by forecast date with columns var, es, loss (the realised loss).
    """
    r = returns.to_numpy(float)
    n = len(r) - window
    if n <= 0:
        raise ValueError("not enough data for the rolling window")
    win = sliding_window_view(r, window)[:n]          # row i = r[i : i+window], forecast for day i+window
    if method == "fhs":
        sig = ewma_vol(r, lam)                        # sig[t] uses r[:t]
        sig_win = sliding_window_view(sig[:-1], window)[:n]
        win = win / sig_win * sig[window:window + n, None]
    if method in ("historical", "fhs"):
        losses = -win
        var = np.quantile(losses, level, axis=1)
        srt = -np.sort(win, axis=1)                   # losses in descending order
        tw = tail_weights(-np.arange(window, dtype=float), level)   # weights by rank (rank 0 = worst)
        es = srt @ tw
    else:
        mu = -win.mean(axis=1)
        sd = win.std(axis=1, ddof=1)
        z = stats.norm.ppf(level)
        if method == "normal":
            var, es = mu + sd * z, mu + sd * stats.norm.pdf(z) / (1.0 - level)
        elif method == "cornish_fisher":
            s, k = stats.skew(-win, axis=1), stats.kurtosis(-win, axis=1)
            var = mu + sd * cornish_fisher_quantile(z, s, k)
            es = mu + sd * modified_es_multiplier(z, level, s, k)
        else:
            raise ValueError(f"unknown method: {method!r}")
    return pd.DataFrame({"var": var, "es": es, "loss": -r[window:]}, index=returns.index[window:])
