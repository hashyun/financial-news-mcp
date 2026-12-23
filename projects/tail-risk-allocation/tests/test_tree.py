import numpy as np
import pytest

from tail_risk_allocation.gpd import gpd_rvs
from tail_risk_allocation.tree import GPDTree


def planted(rng, n=500):
    X = rng.uniform(size=(n, 2))
    y = np.where(X[:, 0] <= 0.6, gpd_rvs(0.05, 1.0, n, rng), gpd_rvs(0.45, 2.0, n, rng))
    return y, X


@pytest.mark.parametrize("criterion", ["bic", "lrt"])
def test_finds_planted_split(rng, criterion):
    y, X = planted(rng)
    tree = GPDTree(max_depth=1, criterion=criterion).fit(y, X, ["epu", "noise"])
    splits = tree.splits()
    assert len(splits) == 1
    assert splits.variable.iloc[0] == "epu"
    assert splits.split.iloc[0] == pytest.approx(0.6, abs=0.08)
    leaves = tree.summary()
    assert leaves.xi.iloc[1] > leaves.xi.iloc[0]
    assert leaves.n_exc.sum() == y.size
    assert tree.loglik() > tree.root.fit.loglik


def test_permutation_criterion(rng):
    y, X = planted(rng, n=300)
    tree = GPDTree(max_depth=1, criterion="permutation", n_perm=39, max_candidates=8).fit(y, X)
    assert tree.n_leaves == 2 and tree.root.pvalue == pytest.approx(1 / 40)
    assert tree.splits().variable.iloc[0] == "x0"
    y0 = gpd_rvs(0.2, 1.0, 300, rng)
    null = GPDTree(max_depth=1, criterion="permutation", n_perm=19, max_candidates=8, alpha=0.01).fit(y0, X)
    assert null.n_leaves == 1  # p cannot fall below 1/20 with 19 permutations, so alpha = 0.01 never splits


def test_rarely_splits_homogeneous_data():
    rng = np.random.default_rng(21)
    splits = {"bic": 0, "lrt": 0}
    reps = 40
    for _ in range(reps):
        y = gpd_rvs(0.2, 1.0, 300, rng)
        X = rng.uniform(size=(300, 2))
        for crit in splits:
            splits[crit] += GPDTree(criterion=crit).fit(y, X).n_leaves > 1
    assert splits["bic"] / reps <= 0.10
    assert splits["lrt"] / reps <= 0.15


def test_minimum_exceedances_and_apply(rng):
    y, X = planted(rng, n=400)
    tree = GPDTree(max_depth=2, min_exceedances=40).fit(y, X)
    assert (tree.summary().n_exc >= 40).all()
    leaf = tree.apply(X)
    counts = {int(k): int(v) for k, v in zip(*np.unique(leaf, return_counts=True))}
    assert counts == {int(r.leaf): int(r.n_exc) for r in tree.summary().itertuples()}
    # new rows (not exceedances) can be routed too
    assert set(tree.apply(rng.uniform(size=(50, 2)))) <= set(counts)


def test_too_few_points_gives_single_leaf(rng):
    y = gpd_rvs(0.2, 1.0, 50, rng)
    tree = GPDTree(min_exceedances=30).fit(y, rng.uniform(size=50))
    assert tree.n_leaves == 1 and tree.splits().empty


def test_rejects_missing_values(rng):
    X = rng.uniform(size=(100, 1))
    X[3, 0] = np.nan
    with pytest.raises(ValueError):
        GPDTree().fit(gpd_rvs(0.1, 1.0, 100, rng), X)
