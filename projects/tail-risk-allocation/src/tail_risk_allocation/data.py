"""Data loading: asset prices, uncertainty indices, and a synthetic market.

Sources are interchangeable (``source="yahoo" | "fdr" | "csv" | "synthetic"``)
and third-party packages are imported inside the functions that need them.
Downloads are cached as CSV under ``cache_dir`` (default ``data/``).

NOTE: the network loaders (Yahoo, FinanceDataReader, FRED) could not be run in
the environment this project was built in; only ``csv`` and ``synthetic`` are
covered by tests.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

FRED_EPU_SERIES = {
    "us_daily": "USEPUINDXD",    # Economic Policy Uncertainty Index for United States (daily)
    "us_monthly": "USEPUINDXM",  # same, monthly
    "kr_monthly": "KOREAEPUINDXM",  # Economic Policy Uncertainty Index for South Korea
}


# --------------------------------------------------------------------------- #
# prices
# --------------------------------------------------------------------------- #
def _cache_path(cache_dir: str | Path, key: str) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in key)
    return Path(cache_dir) / f"{safe}.csv"


def _read_wide_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index)
    return df.sort_index()


def _load_yahoo(tickers: dict[str, str], start: str | None, end: str | None) -> pd.DataFrame:
    import yfinance as yf  # lazy: optional dependency

    cols = {}
    for name, ticker in tickers.items():
        raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
        if raw is None or len(raw) == 0:
            raise RuntimeError(f"Yahoo returned no data for {ticker}")
        close = raw["Close"]
        if isinstance(close, pd.DataFrame):  # yfinance returns a column MultiIndex for some versions
            close = close.iloc[:, 0]
        cols[name] = close.astype(float)
    return pd.DataFrame(cols)


def _load_fdr(tickers: dict[str, str], start: str | None, end: str | None) -> pd.DataFrame:
    import FinanceDataReader as fdr  # lazy: optional dependency

    cols = {}
    for name, ticker in tickers.items():
        raw = fdr.DataReader(ticker, start, end)
        col = "Adj Close" if "Adj Close" in raw.columns else "Close"
        cols[name] = raw[col].astype(float)
    return pd.DataFrame(cols)


def load_prices(
    tickers: dict[str, str] | list[str],
    source: str = "yahoo",
    start: str | None = None,
    end: str | None = None,
    path: str | Path | None = None,
    cache_dir: str | Path | None = "data",
    refresh: bool = False,
    synthetic_kwargs: dict | None = None,
) -> pd.DataFrame:
    """Daily price panel with one column per asset name.

    ``tickers`` maps the column name you want to the source's ticker (a list
    means name = ticker).  ``source="csv"`` reads a wide CSV at ``path`` whose
    first column is the date and whose other columns are named by ticker or
    by asset name.  ``source="synthetic"`` returns columns of the seeded
    synthetic market (ticker = synthetic asset name).
    """
    if not isinstance(tickers, dict):
        tickers = {t: t for t in tickers}
    if source == "synthetic":
        market = make_synthetic(**(synthetic_kwargs or {}))
        missing = [t for t in tickers.values() if t not in market.prices.columns]
        if missing:
            raise KeyError(f"not in the synthetic market: {missing}; available {list(market.prices.columns)}")
        out = market.prices[list(tickers.values())].copy()
        out.columns = list(tickers.keys())
        return out
    if source == "csv":
        if path is None:
            raise ValueError("source='csv' needs a path")
        raw = _read_wide_csv(path)
        cols = {}
        for name, ticker in tickers.items():
            key = ticker if ticker in raw.columns else name
            if key not in raw.columns:
                raise KeyError(f"column for {name} ({ticker}) not found in {path}")
            cols[name] = raw[key].astype(float)
        out = pd.DataFrame(cols)
    elif source in ("yahoo", "fdr"):
        loader = _load_yahoo if source == "yahoo" else _load_fdr
        cache = None
        if cache_dir is not None:
            key = f"prices_{source}_" + "_".join(sorted(tickers.values())) + f"_{start}_{end}"
            cache = _cache_path(cache_dir, key)
        if cache is not None and cache.exists() and not refresh:
            out = _read_wide_csv(cache)
        else:
            out = loader(tickers, start, end)
            out.index = pd.to_datetime(out.index).tz_localize(None)
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                out.to_csv(cache)
        out = out[list(tickers.keys())]
    else:
        raise ValueError(f"unknown price source: {source}")
    out = out.sort_index()
    if start is not None:
        out = out[out.index >= pd.Timestamp(start)]
    if end is not None:
        out = out[out.index <= pd.Timestamp(end)]
    return out


def to_returns(prices: pd.DataFrame, max_gap_fill: int = 3) -> pd.DataFrame:
    """Daily log returns on dates where every asset has a price.

    Markets with different holidays are aligned by forward-filling up to
    ``max_gap_fill`` days before differencing; rows that are still incomplete
    are dropped.  (Forward-filling creates zero returns on local holidays and
    shifts some co-movement by a day - see README limitations.)
    """
    px = prices.sort_index().ffill(limit=max_gap_fill).dropna(how="any")
    return np.log(px).diff().dropna(how="any")


def align_closes(returns: pd.DataFrame, late: list[str], method: str = "lag") -> pd.DataFrame:
    """Line up daily returns of markets that close at different times.

    Seoul closes at 15:30 KST; New York closes about 14 hours later, on the
    same calendar date.  So the Korean return dated t covers Seoul close t-1 to
    Seoul close t, and the US return dated t covers a window that starts and
    ends later; the US return dated t-1 lies entirely inside the Korean day t
    as far as its end point is concerned, and news that moves New York on date
    t reaches Seoul on date t+1.  Same-date pairs therefore share only part of
    their information and their correlation and tail dependence are biased
    toward zero (Burns, Engle & Mezrich 1998, J. Derivatives 5, on
    asynchronous closes).

    ``method="lag"``: columns in ``late`` (the later-closing market) are moved
    forward one row, so row t pairs the early market's return of date t with
    the late market's return of date t-1 - the last close a Korean investor has
    seen at Seoul's close.  The row is then a consistent mark-to-market at the
    early close.  It recovers the part of the co-movement that happens before
    Seoul closes and still misses the rest; ``dependence.sync_correlation``
    adds both parts for a linear correlation, and two-day returns
    (``simulate_scenarios(dependence_days=2)``) are the rank-based stopgap.

    ``method="none"`` returns the input.  The first row is dropped under "lag".
    """
    if method == "none" or not late:
        return returns
    if method != "lag":
        raise ValueError(f"unknown alignment method: {method}")
    missing = [c for c in late if c not in returns.columns]
    if missing:
        raise KeyError(f"not in the return panel: {missing}")
    out = returns.copy()
    out[late] = out[late].shift(1)
    return out.iloc[1:]


# --------------------------------------------------------------------------- #
# economic policy uncertainty
# --------------------------------------------------------------------------- #
def _load_fred(series: str, start: str | None) -> pd.Series:
    """FRED series via pandas-datareader, falling back to FRED's public CSV export (no API key)."""
    try:
        from pandas_datareader import data as pdr  # lazy: optional dependency

        s = pdr.DataReader(series, "fred", start=start or "1985-01-01")[series]
    except Exception:  # not installed, or incompatible with the installed pandas
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
        df = pd.read_csv(url)
        s = pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy(),
                      index=pd.to_datetime(df.iloc[:, 0]))
    s = s.dropna().astype(float)
    s.name = series
    return s


def load_epu_csv(path: str | Path, column: str | None = None) -> pd.Series:
    """Read an uncertainty index from a file you downloaded yourself.

    Accepts two layouts:
    * a date column followed by value columns (FRED export), or
    * ``Year``, ``Month`` (optionally ``Day``) columns followed by value
      columns, which is how policyuncertainty.com publishes country files
      (e.g. the Korea index).  ``.xlsx`` files are read with pandas if
      ``openpyxl`` is installed.
    ``column`` picks the value column; default is the first numeric one.
    """
    path = Path(path)
    df = pd.read_excel(path) if path.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(path)
    lower = {str(c).strip().lower(): c for c in df.columns}
    if "year" in lower and "month" in lower:
        year = pd.to_numeric(df[lower["year"]], errors="coerce")
        month = pd.to_numeric(df[lower["month"]], errors="coerce")
        day = pd.to_numeric(df[lower["day"]], errors="coerce") if "day" in lower else 1
        ok = year.notna() & month.notna()  # drops footnote rows
        df = df[ok]
        dates = pd.to_datetime(
            pd.DataFrame({"year": year[ok].astype(int), "month": month[ok].astype(int),
                          "day": day[ok].astype(int) if "day" in lower else 1})
        )
        value_cols = [c for k, c in lower.items() if k not in ("year", "month", "day")]
    else:
        dates = pd.to_datetime(df.iloc[:, 0], errors="coerce")
        df = df[dates.notna().to_numpy()]
        dates = dates.dropna()
        value_cols = list(df.columns[1:])
    if column is None:
        numeric = [c for c in value_cols if pd.to_numeric(df[c], errors="coerce").notna().any()]
        if not numeric:
            raise ValueError(f"no numeric value column in {path}")
        column = numeric[0]
    s = pd.Series(pd.to_numeric(df[column], errors="coerce").to_numpy(), index=pd.DatetimeIndex(dates))
    s = s.dropna().sort_index()
    s.name = str(column)
    return s


def load_epu(
    source: str = "fred",
    series: str = "USEPUINDXD",
    path: str | Path | None = None,
    start: str | None = None,
    cache_dir: str | Path | None = "data",
    refresh: bool = False,
    synthetic_kwargs: dict | None = None,
) -> pd.Series:
    """Economic policy uncertainty index (Baker, Bloom & Davis 2016).

    ``source="fred"``: FRED series id, e.g. ``USEPUINDXD`` (US daily),
    ``USEPUINDXM`` (US monthly), ``KOREAEPUINDXM`` (Korea monthly).
    ``source="csv"``: a file downloaded from policyuncertainty.com or FRED,
    see ``load_epu_csv``.  ``source="synthetic"``: the synthetic market's index.
    """
    if source == "synthetic":
        return make_synthetic(**(synthetic_kwargs or {})).epu
    if source == "csv":
        if path is None:
            raise ValueError("source='csv' needs a path")
        s = load_epu_csv(path)
    elif source == "fred":
        cache = _cache_path(cache_dir, f"epu_{series}") if cache_dir is not None else None
        if cache is not None and cache.exists() and not refresh:
            s = _read_wide_csv(cache).iloc[:, 0]
        else:
            s = _load_fred(series, start)
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                s.to_frame().to_csv(cache)
    else:
        raise ValueError(f"unknown EPU source: {source}")
    if start is not None:
        s = s[s.index >= pd.Timestamp(start)]
    return s


# --------------------------------------------------------------------------- #
# synthetic market
# --------------------------------------------------------------------------- #
SYNTHETIC_ASSETS: dict[str, dict] = {
    # name: asset class, annual volatility in the middle state, annual drift
    "KR_EQ": {"class": "equity", "vol": 0.18, "drift": 0.06},
    "US_EQ": {"class": "equity", "vol": 0.16, "drift": 0.07},
    "KR_BOND": {"class": "bond", "vol": 0.05, "drift": 0.03},
    "US_BOND": {"class": "bond", "vol": 0.07, "drift": 0.03},
    "GOLD": {"class": "alt", "vol": 0.15, "drift": 0.04},
    "KR_STOCK": {"class": "equity", "vol": 0.32, "drift": 0.08},  # one concentrated stock
    # credit-like asset: quiet most of the time, falls with equities when the common shock is large
    "CREDIT": {"class": "credit", "vol": 0.045, "drift": 0.045},
}
_CORE = 6  # assets driven by the correlation matrices below; CREDIT is built on top of them
# CREDIT: correlation with the equity factor and skewness loading by state (calm, elevated, stress)
_CREDIT_RHO = (0.25, 0.45, 0.70)
_CREDIT_SKEW = (-0.30, -0.90, -1.50)

# correlations in the calm and stress states (order as above); the middle state is the average
_CORR_CALM = np.array([
    [1.00, 0.55, -0.05, -0.10, 0.05, 0.65],
    [0.55, 1.00, -0.05, -0.20, 0.05, 0.40],
    [-0.05, -0.05, 1.00, 0.50, 0.10, -0.05],
    [-0.10, -0.20, 0.50, 1.00, 0.20, -0.10],
    [0.05, 0.05, 0.10, 0.20, 1.00, 0.05],
    [0.65, 0.40, -0.05, -0.10, 0.05, 1.00],
])
_CORR_STRESS = np.array([
    [1.00, 0.85, 0.10, -0.25, 0.20, 0.85],
    [0.85, 1.00, 0.05, -0.35, 0.15, 0.70],
    [0.10, 0.05, 1.00, 0.45, 0.10, 0.10],
    [-0.25, -0.35, 0.45, 1.00, 0.25, -0.20],
    [0.20, 0.15, 0.10, 0.25, 1.00, 0.15],
    [0.85, 0.70, 0.10, -0.20, 0.15, 1.00],
])


@dataclass
class SyntheticMarket:
    prices: pd.DataFrame
    returns: pd.DataFrame  # log returns
    epu: pd.Series  # daily uncertainty index (noisy)
    state: pd.Series  # true latent state 0/1/2 - for tests only
    classes: dict[str, str] = field(default_factory=dict)
    params: dict = field(default_factory=dict)


def _nearest_corr(c: np.ndarray) -> np.ndarray:
    """Clip negative eigenvalues and rescale to unit diagonal."""
    vals, vecs = np.linalg.eigh((c + c.T) / 2.0)
    c = (vecs * np.clip(vals, 1e-6, None)) @ vecs.T
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d)


# Skewness loadings gamma of the "skewed" world by state (calm, elevated, stress), asset order as
# SYNTHETIC_ASSETS.  Negative = the asset falls when the common mixing variable W is large.
_SKEW = np.array([
    # KR_EQ  US_EQ  KR_BOND US_BOND GOLD   KR_STOCK
    [-0.20, -0.20, 0.00, 0.08, 0.00, -0.20],
    [-0.45, -0.40, 0.00, 0.20, -0.05, -0.45],
    [-0.70, -0.65, 0.05, 0.35, -0.10, -0.70],
])
_DOF = {"elliptical": (12.0, 6.0, 3.5), "skewed": (14.0, 9.0, 6.0)}
SYNTHETIC_WORLDS = tuple(_DOF)


def _state_path(n_days: int, rng: np.random.Generator) -> np.ndarray:
    trans = np.array([[0.985, 0.015, 0.0], [0.02, 0.96, 0.02], [0.0, 0.04, 0.96]])
    state = np.empty(n_days, dtype=int)
    state[0] = 0
    u = rng.uniform(size=n_days)
    cum = np.cumsum(trans, axis=1)
    for t in range(1, n_days):
        state[t] = int(np.searchsorted(cum[state[t - 1]], u[t]))
    return state


def skewed_t_innovations(
    normals: np.ndarray, w: np.ndarray, chol: np.ndarray, gamma: np.ndarray, nu: float
) -> np.ndarray:
    """Unit-variance multivariate skewed-t innovations (normal mean-variance mixture).

        X = gamma (W - E[W]) + sqrt(W) L Z,   W ~ InverseGamma(nu/2, nu/2),  Z ~ N(0, I),

    the generalised hyperbolic skewed t of Demarta & McNeil (2005, Int. Statist.
    Rev. 73) and Aas & Haff (2006, J. Financial Econometrics 4).  gamma = 0
    gives the multivariate t.  Each margin is divided by its standard deviation
    sqrt(gamma_i^2 Var(W) + E[W]) with E[W] = nu / (nu - 2) and
    Var(W) = 2 nu^2 / ((nu - 2)^2 (nu - 4)), which needs nu > 4.  A margin with
    gamma_i < 0 has a power-law left tail driven by gamma_i W (tail index nu/2,
    heavier than the t tail) and a thinner right tail; margins that share the
    sign of gamma move together when W is large, so their dependence is
    stronger in that tail than in the opposite one.
    """
    if not nu > 4:
        raise ValueError("the skewed world needs nu > 4 for a finite variance")
    ew = nu / (nu - 2.0)
    vw = 2.0 * nu * nu / ((nu - 2.0) ** 2 * (nu - 4.0))
    x = gamma[None, :] * (w - ew)[:, None] + np.sqrt(w)[:, None] * (normals @ chol.T)
    return x / np.sqrt(gamma * gamma * vw + ew)[None, :]


def make_synthetic(
    n_days: int = 5040,
    end: str = "2025-12-31",
    seed: int = 7,
    dof: tuple[float, float, float] | None = None,
    vol_mult: tuple[float, float, float] = (0.85, 1.0, 1.35),
    garch: tuple[float, float] = (0.05, 0.90),
    world: str = "skewed",
    skew: np.ndarray | None = None,
    epu_noise: float = 0.35,
    state_effect: float = 1.0,
) -> SyntheticMarket:
    """Seeded synthetic market in which the tails depend on an uncertainty state.

    Common to both worlds:

    * A latent 3-state Markov chain (calm / elevated / stress) drives everything.
    * The uncertainty index is log-normal noise around a state-dependent level
      (daily noise ``epu_noise`` in logs), so it identifies the state only
      imperfectly, as a real EPU index would.
    * Volatility has a state multiplier ``vol_mult`` and a GARCH(1,1)-type
      clustering component with parameters ``garch`` = (alpha, beta).
    * Correlations move from ``_CORR_CALM`` to ``_CORR_STRESS``.
    * ``CREDIT`` is a low-volatility asset whose Gaussian part is the equity
      factor (the average of the two equity indices) with weight
      ``_CREDIT_RHO`` plus its own noise, and which shares the mixing variable
      of the other assets.  Its own noise comes from a separate random stream,
      so adding it did not change the other six series.

    ``world="skewed"`` (default) - deliberately not elliptical.  Innovations
    are multivariate skewed t (``skewed_t_innovations``) with state-dependent
    degrees of freedom ``dof`` (default 14 / 9 / 6) and skewness loadings
    ``_SKEW``: equities and the single stock load negatively and more so in
    stress, the US bond loads positively (it gains when equities crash), the
    Korean bond and gold are close to symmetric, and CREDIT loads the most
    negatively relative to its volatility (``_CREDIT_SKEW``).  Consequences,
    all by construction: equity and credit loss tails are heavier than their
    gain tails; they fall together more than they rise together, increasingly
    so in stress; expected shortfall is not a fixed multiple of volatility
    across assets, so tail-risk budgeting and volatility ERC give different
    weights - most visibly for CREDIT, which looks safe by volatility.

    ``world="elliptical"`` - the version-1 generator, kept bit-for-bit:
    multivariate Student-t with degrees of freedom 12 / 6 / 3.5.  Within a
    state the distribution is elliptical, ES is proportional to volatility,
    and the two budgeting rules should agree (the sanity check in the report).

    ``state_effect`` scales every difference between the states and the middle
    state: volatility multipliers, correlations, 1/dof and skewness loadings.
    1 is the world as described, 0 makes the three states identical (the index
    then carries no information about returns - a true null for the regime
    methods), 2 doubles the planted differences.  Used by the power study.

    The numbers are made up to resemble daily data; they are not calibrated to
    any market.
    """
    if world not in _DOF:
        raise ValueError(f"unknown synthetic world: {world}; choose from {SYNTHETIC_WORLDS}")
    dof = _DOF[world] if dof is None else tuple(dof)
    rng = np.random.default_rng(seed)
    names = list(SYNTHETIC_ASSETS)
    d = len(names)
    state = _state_path(n_days, rng)

    # uncertainty index: state level + persistent AR(1) + daily noise, in logs
    level = np.log(np.array([85.0, 125.0, 210.0]))[state]
    ar = np.empty(n_days)
    ar[0] = 0.0
    eps = rng.normal(scale=0.05, size=n_days)
    for t in range(1, n_days):
        ar[t] = 0.95 * ar[t - 1] + eps[t]
    epu = np.exp(level + ar + rng.normal(scale=epu_noise, size=n_days))

    mid = (_CORR_CALM + _CORR_STRESS) / 2.0
    gam = _SKEW if skew is None else np.asarray(skew, dtype=float)
    c_rho = np.asarray(_CREDIT_RHO, dtype=float)
    c_gam = np.asarray(_CREDIT_SKEW, dtype=float)
    corr_raw = [_CORR_CALM, mid, _CORR_STRESS]
    if state_effect != 1.0:  # shrink or stretch every state difference around the middle state
        e = float(state_effect)
        vol_mult = tuple(1.0 + e * (v - vol_mult[1]) / vol_mult[1] for v in vol_mult)
        inv = [1.0 / dof[1] + e * (1.0 / v - 1.0 / dof[1]) for v in dof]
        cap = 1.0 / 4.2 if world == "skewed" else 1.0 / 2.2  # keep the variance finite
        dof = tuple(1.0 / min(max(v, 1e-3), cap) for v in inv)
        gam = gam[1][None, :] + e * (gam - gam[1][None, :])
        c_gam = c_gam[1] + e * (c_gam - c_gam[1])
        c_rho = np.clip(c_rho[1] + e * (c_rho - c_rho[1]), -0.95, 0.95)
        corr_raw = [np.clip(mid + e * (c - mid), -0.97, 0.97) for c in corr_raw]
        for c in corr_raw:
            np.fill_diagonal(c, 1.0)
    corr = [_nearest_corr(c) for c in corr_raw]
    chol = [np.linalg.cholesky(c) for c in corr]
    base_vol = np.array([SYNTHETIC_ASSETS[n]["vol"] for n in names]) / np.sqrt(252.0)
    drift = np.array([SYNTHETIC_ASSETS[n]["drift"] for n in names]) / 252.0

    # standardised (unit variance) innovations per state
    normals = rng.standard_normal((n_days, _CORE))
    own = np.random.default_rng([seed, 2]).standard_normal(n_days)  # CREDIT's own noise, separate stream
    e = np.empty((n_days, d))
    for s in range(3):
        m = state == s
        nu = dof[s]
        chi = rng.chisquare(nu, size=int(m.sum()))
        w = nu / chi
        z = normals[m] @ chol[s].T
        z_eq = (z[:, 0] + z[:, 1]) / np.sqrt(2.0 + 2.0 * corr[s][0, 1])  # unit-variance equity factor
        g_c = c_rho[s] * z_eq + np.sqrt(1.0 - c_rho[s] ** 2) * own[m]
        if world == "elliptical":
            scale = np.sqrt(w) * np.sqrt((nu - 2.0) / nu)
            e[m, :_CORE] = z * scale[:, None]
            e[m, _CORE] = g_c * scale
        else:
            e[m, :_CORE] = skewed_t_innovations(normals[m], w, chol[s], gam[s], nu)
            ew, vw = nu / (nu - 2.0), 2.0 * nu * nu / ((nu - 2.0) ** 2 * (nu - 4.0))
            e[m, _CORE] = (c_gam[s] * (w - ew) + np.sqrt(w) * g_c) / np.sqrt(c_gam[s] ** 2 * vw + ew)

    a, b = garch
    g2 = np.ones(d)
    r = np.empty((n_days, d))
    mult = np.asarray(vol_mult)[state]
    for t in range(n_days):
        shock = np.sqrt(g2) * e[t]
        r[t] = drift + base_vol * mult[t] * shock
        g2 = (1.0 - a - b) + a * np.minimum(shock * shock, 50.0) + b * g2

    idx = pd.bdate_range(end=pd.Timestamp(end), periods=n_days)
    returns = pd.DataFrame(r, index=idx, columns=names)
    prices = 100.0 * np.exp(returns.cumsum())
    return SyntheticMarket(
        prices=prices,
        returns=returns,
        epu=pd.Series(epu, index=idx, name="EPU_synthetic"),
        state=pd.Series(state, index=idx, name="state"),
        classes={n: SYNTHETIC_ASSETS[n]["class"] for n in names},
        params={"dof": dof, "vol_mult": vol_mult, "garch": garch, "seed": seed, "world": world,
                "epu_noise": epu_noise, "state_effect": state_effect},
    )
