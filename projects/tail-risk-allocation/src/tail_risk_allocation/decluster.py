"""Runs declustering of threshold exceedances.

Coles (2001), Section 5.3: exceedances separated by fewer than ``runs``
consecutive non-exceedances belong to one cluster; the cluster maximum stands
for the cluster.  The ratio (number of clusters) / (number of exceedances) is
the runs estimator of the extremal index (Smith & Weissman 1994).
"""
from __future__ import annotations

import numpy as np


def cluster_ids(exceed_idx: np.ndarray, runs: int) -> np.ndarray:
    """Cluster number (0, 1, ...) for each exceedance position."""
    exceed_idx = np.asarray(exceed_idx)
    if exceed_idx.size == 0:
        return np.zeros(0, dtype=int)
    gaps = np.diff(exceed_idx) - 1  # non-exceedances between neighbours
    new_cluster = gaps >= max(runs, 0) if runs > 0 else np.ones(gaps.size, dtype=bool)
    return np.concatenate([[0], np.cumsum(new_cluster)]).astype(int)


def runs_decluster(
    x: np.ndarray, threshold: float, runs: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Positions and values of cluster maxima of ``x`` above ``threshold``.

    ``runs = 0`` returns every exceedance (no declustering).
    """
    x = np.asarray(x, dtype=float)
    idx = np.flatnonzero(x > threshold)
    if idx.size == 0:
        return idx, x[idx]
    cid = cluster_ids(idx, runs)
    peaks = np.empty(cid[-1] + 1, dtype=int)
    for c in range(cid[-1] + 1):
        members = idx[cid == c]
        peaks[c] = members[np.argmax(x[members])]
    return peaks, x[peaks]


def extremal_index_runs(x: np.ndarray, threshold: float, runs: int = 1) -> float:
    """Runs estimator of the extremal index: clusters / exceedances (1 = no clustering)."""
    x = np.asarray(x, dtype=float)
    idx = np.flatnonzero(x > threshold)
    if idx.size == 0:
        return float("nan")
    return float((cluster_ids(idx, runs)[-1] + 1) / idx.size)
