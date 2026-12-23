"""One-day VaR and Expected Shortfall. Convention: losses are positive, level is the confidence
level (0.99 = 1% tail), inputs are daily simple returns."""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats

from .decomposition import tail_weights

METHODS = ["historical", "normal", "cornish_fisher", "fhs"]
METHOD_LABELS = {"historical": "역사적", "normal": "정규 모수", "cornish_fisher": "Cornish-Fisher", "fhs": "FHS(EWMA)"}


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


def cornish_fisher_es_multiplier(z: float, level: float, skew: float, exkurt: float) -> float:
    """E[z_cf(Z) | Z > z] for standard normal Z, i.e. the tail average of the CF quantile function.

    Integrating the polynomial against phi with int_a^inf z phi = phi(a),
    int z^2 phi = a phi(a) + 1 - Phi(a), int z^3 phi = (a^2 + 2) phi(a) gives
      phi(a)/(1-alpha) * [1 + a S/6 + (a^2-1) K/24 - (2a^2-1) S^2/36].
    This is the ES implied by the CF quantile; it is close to but not the same
    formula as the Edgeworth-based "modified ES" of Boudt, Peterson & Croux (2008).
    """
    return stats.norm.pdf(z) / (1.0 - level) * (
        1 + z * skew / 6 + (z ** 2 - 1) * exkurt / 24 - (2 * z ** 2 - 1) * skew ** 2 / 36
    )


def cornish_fisher_valid(skew: float, exkurt: float) -> bool:
    """Monotonicity domain of the CF quantile (Maillard 2012, "A user's guide to the Cornish Fisher
    expansion"): the derivative of z_cf in z must stay positive, i.e. S^2/9 - 4 (K/8 - S^2/6)(1 - K/8 + 5S^2/36) <= 0."""
    return bool(skew ** 2 / 9 - 4 * (exkurt / 8 - skew ** 2 / 6) * (1 - exkurt / 8 + 5 * skew ** 2 / 36) <= 0)


def cornish_fisher_var_es(returns, level: float) -> tuple[float, float]:
    """Cornish-Fisher VaR/ES on the loss distribution (skewness sign flipped relative to returns)."""
    losses = -np.asarray(returns, float)
    mu, sd = losses.mean(), losses.std(ddof=1)
    s, k = stats.skew(losses), stats.kurtosis(losses)
    z = stats.norm.ppf(level)
    return (float(mu + sd * cornish_fisher_quantile(z, s, k)),
            float(mu + sd * cornish_fisher_es_multiplier(z, level, s, k)))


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


_FUNCS = {"historical": historical_var_es, "normal": normal_var_es, "cornish_fisher": cornish_fisher_var_es}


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
            es = mu + sd * cornish_fisher_es_multiplier(z, level, s, k)
        else:
            raise ValueError(f"unknown method: {method!r}")
    return pd.DataFrame({"var": var, "es": es, "loss": -r[window:]}, index=returns.index[window:])
