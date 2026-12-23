"""Regression tree for GPD tails: covariate splits chosen by likelihood gain.

A node holds a set of threshold excesses with covariates observed at the same
times.  A split "x_j <= s" sends each excess to one of two children, each with
its own GPD(xi, beta).  The split point maximises

    gain = loglik(left) + loglik(right) - loglik(parent),

subject to a minimum number of exceedances in each child.  2 * gain is the
likelihood-ratio statistic of "two GPDs" against "one GPD", but because the
split point was searched for, its null distribution is not chi-square(2)
(maximally selected statistics; Miller & Siegmund 1982, Biometrics 38;
Hothorn, Hornik & Zeileis 2006, JCGS 15 for the tree context).  Three stopping
criteria are offered:

* ``"bic"``          split if 2 * gain > penalty * log(n_node); default
                     penalty 3 = two extra GPD parameters plus the split point.
* ``"lrt"``          chi-square(2) p-value with a Bonferroni correction for the
                     number of candidate splits (conservative: candidates are
                     highly correlated).
* ``"permutation"``  permutes the covariate rows against the excesses inside
                     the node and recomputes the best gain; exact for the
                     search actually performed, slowest.

The splitter is generic: any covariates, any source of excesses (asset losses,
operational losses, ...).  Model-based recursive partitioning in general:
Zeileis, Hothorn & Hornik (2008), JCGS 17.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .gpd import GPDFit, fit_gpd_mle


@dataclass
class TreeNode:
    node_id: int
    depth: int
    n: int
    fit: GPDFit
    rule: str = "all"
    feature: int | None = None
    feature_name: str | None = None
    split: float | None = None
    gain: float = 0.0
    pvalue: float = float("nan")
    left: "TreeNode | None" = field(default=None, repr=False)
    right: "TreeNode | None" = field(default=None, repr=False)

    @property
    def is_leaf(self) -> bool:
        return self.left is None


class GPDTree:
    """Binary tree whose leaves are GPD fits.

    Parameters
    ----------
    max_depth : maximum number of successive splits.
    min_exceedances : minimum excesses in each child.
    criterion : "bic", "lrt" or "permutation" (see module docstring).
    penalty : multiplier of log(n) for the "bic" criterion.
    alpha : significance level for "lrt" and "permutation".
    n_perm : permutations for the "permutation" criterion.
    max_candidates : candidate split points tried per covariate and node
        (evenly spaced in rank among the admissible ones).
    """

    def __init__(
        self,
        max_depth: int = 2,
        min_exceedances: int = 30,
        criterion: str = "bic",
        penalty: float = 3.0,
        alpha: float = 0.05,
        n_perm: int = 199,
        max_candidates: int = 24,
        xi_bounds: tuple[float, float] = (-0.5, 2.0),
        seed: int | None = 0,
    ) -> None:
        if criterion not in ("bic", "lrt", "permutation"):
            raise ValueError(f"unknown criterion: {criterion}")
        self.max_depth = max_depth
        self.min_exceedances = min_exceedances
        self.criterion = criterion
        self.penalty = penalty
        self.alpha = alpha
        self.n_perm = n_perm
        self.max_candidates = max_candidates
        self.xi_bounds = xi_bounds
        self.seed = seed
        self.root: TreeNode | None = None
        self.feature_names: list[str] = []
        self._next_id = 0

    # ------------------------------------------------------------------ #
    def _candidates(self, x: np.ndarray) -> np.ndarray:
        """Admissible split points for one covariate (midpoints between distinct values)."""
        xs = np.sort(x)
        m = self.min_exceedances
        if xs.size < 2 * m:
            return np.array([])
        pos = np.arange(m, xs.size - m + 1)  # left child gets xs[:pos]
        pos = pos[xs[pos - 1] < xs[pos]]
        if pos.size == 0:
            return np.array([])
        if pos.size > self.max_candidates:
            pos = pos[np.unique(np.linspace(0, pos.size - 1, self.max_candidates).astype(int))]
        return 0.5 * (xs[pos - 1] + xs[pos])

    def _best_split(
        self, y: np.ndarray, X: np.ndarray, parent_ll: float
    ) -> tuple[float, int | None, float | None, int]:
        """Best (gain, feature, split) over all covariates, and the number of candidates tried."""
        best_gain, best_j, best_s, tried = -np.inf, None, None, 0
        for j in range(X.shape[1]):
            for s in self._candidates(X[:, j]):
                left = X[:, j] <= s
                try:
                    ll = (
                        fit_gpd_mle(y[left], self.xi_bounds).loglik
                        + fit_gpd_mle(y[~left], self.xi_bounds).loglik
                    )
                except ValueError:
                    continue
                tried += 1
                gain = ll - parent_ll
                if gain > best_gain:
                    best_gain, best_j, best_s = gain, j, float(s)
        return best_gain, best_j, best_s, tried

    def _accept(self, y: np.ndarray, X: np.ndarray, parent_ll: float, gain: float,
                tried: int, rng: np.random.Generator) -> tuple[bool, float]:
        lr = 2.0 * max(gain, 0.0)
        if self.criterion == "bic":
            return lr > self.penalty * np.log(y.size), float("nan")
        if self.criterion == "lrt":
            p = min(1.0, float(stats.chi2.sf(lr, 2)) * max(tried, 1))
            return p < self.alpha, p
        hits = 0
        for _ in range(self.n_perm):
            perm = rng.permutation(y.size)
            g, _, _, _ = self._best_split(y, X[perm], parent_ll)
            hits += g >= gain
        p = (hits + 1) / (self.n_perm + 1)
        return p < self.alpha, float(p)

    def _grow(self, y: np.ndarray, X: np.ndarray, depth: int, rule: str,
              rng: np.random.Generator) -> TreeNode:
        fit = fit_gpd_mle(y, self.xi_bounds)
        node = TreeNode(self._next_id, depth, int(y.size), fit, rule)
        self._next_id += 1
        if depth >= self.max_depth or y.size < 2 * self.min_exceedances:
            return node
        gain, j, s, tried = self._best_split(y, X, fit.loglik)
        if j is None:
            return node
        ok, p = self._accept(y, X, fit.loglik, gain, tried, rng)
        node.gain, node.pvalue = float(gain), p
        if not ok:
            return node
        name = self.feature_names[j]
        node.feature, node.feature_name, node.split = j, name, s
        left = X[:, j] <= s
        prefix = "" if rule == "all" else rule + " & "
        node.left = self._grow(y[left], X[left], depth + 1, f"{prefix}{name} <= {s:.4g}", rng)
        node.right = self._grow(y[~left], X[~left], depth + 1, f"{prefix}{name} > {s:.4g}", rng)
        return node

    # ------------------------------------------------------------------ #
    def fit(self, excesses: np.ndarray, X: np.ndarray | pd.DataFrame,
            feature_names: list[str] | None = None) -> "GPDTree":
        """Grow the tree on excesses (n,) and covariates (n, p)."""
        if isinstance(X, pd.DataFrame):
            feature_names = feature_names or [str(c) for c in X.columns]
            X = X.to_numpy(dtype=float)
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        y = np.asarray(excesses, dtype=float)
        if y.shape[0] != X.shape[0]:
            raise ValueError("excesses and covariates must have the same length")
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
            raise ValueError("missing values are not handled; drop them first")
        self.feature_names = feature_names or [f"x{j}" for j in range(X.shape[1])]
        self._next_id = 0
        self.root = self._grow(y, X, 0, "all", np.random.default_rng(self.seed))
        return self

    def _nodes(self) -> list[TreeNode]:
        out: list[TreeNode] = []
        stack = [self.root] if self.root is not None else []
        while stack:
            node = stack.pop()
            out.append(node)
            if not node.is_leaf:
                stack.extend([node.right, node.left])
        return out

    def leaves(self) -> list[TreeNode]:
        return [n for n in self._nodes() if n.is_leaf]

    @property
    def n_leaves(self) -> int:
        return len(self.leaves())

    def apply(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Leaf id for each covariate row (rows need not be exceedances)."""
        if self.root is None:
            raise RuntimeError("fit the tree first")
        X = np.asarray(X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        out = np.empty(X.shape[0], dtype=int)

        def walk(node: TreeNode, rows: np.ndarray) -> None:
            if node.is_leaf:
                out[rows] = node.node_id
                return
            go_left = X[rows, node.feature] <= node.split
            walk(node.left, rows[go_left])
            walk(node.right, rows[~go_left])

        walk(self.root, np.arange(X.shape[0]))
        return out

    def loglik(self) -> float:
        return float(sum(n.fit.loglik for n in self.leaves()))

    def summary(self) -> pd.DataFrame:
        """One row per leaf: rule, number of excesses, GPD estimates."""
        rows = [
            (n.node_id, n.rule, n.n, n.fit.xi, n.fit.xi_se, n.fit.beta, n.fit.beta_se)
            for n in self.leaves()
        ]
        return pd.DataFrame(rows, columns=["leaf", "rule", "n_exc", "xi", "xi_se", "beta", "beta_se"])

    def splits(self) -> pd.DataFrame:
        """One row per internal node: variable, split point, LR statistic, p-value if computed."""
        rows = [
            (n.node_id, n.depth, n.feature_name, n.split, 2.0 * n.gain, n.pvalue, n.n)
            for n in self._nodes() if not n.is_leaf
        ]
        return pd.DataFrame(rows, columns=["node", "depth", "variable", "split", "lr_stat", "pvalue", "n_exc"])
