import numpy as np
import pytest

from tail_risk_allocation.gpd import fit_gpd_mle, gpd_rvs, gpd_scores
from tail_risk_allocation.tree import GPDTree


def planted(rng, n=500):
    X = rng.uniform(size=(n, 2))
    y = np.where(X[:, 0] <= 0.6, gpd_rvs(0.05, 1.0, n, rng), gpd_rvs(0.45, 2.0, n, rng))
    return y, X


@pytest.mark.parametrize("kwargs", [dict(criterion="bic"), dict(criterion="lrt"), dict(criterion="permutation"),
                                    dict(criterion="bic", split_search="likelihood")])
def test_finds_planted_split(rng, kwargs):
    y, X = planted(rng)
    tree = GPDTree(max_depth=1, **kwargs).fit(y, X, ["epu", "noise"])
    splits = tree.splits()
    assert len(splits) == 1
    assert splits.variable.iloc[0] == "epu"
    assert splits.split.iloc[0] == pytest.approx(0.6, abs=0.08)
    leaves = tree.summary()
    assert leaves.xi.iloc[1] > leaves.xi.iloc[0]
    assert leaves.n_exc.sum() == y.size
    assert tree.loglik() > tree.root.fit.loglik


def test_score_scan_is_the_lagrange_multiplier_statistic(rng):
    # brute force: LM_j(k) = C' V^{-1} C n / (k (n - k)) with centred scores on the (xi, log beta) scale
    y, X = planted(rng, n=160)
    tree = GPDTree(max_depth=1, min_exceedances=30, criterion="bic").fit(y, X)
    fit = fit_gpd_mle(y)
    s = gpd_scores(y, fit.xi, fit.beta) * np.array([1.0, fit.beta])
    s = s - s.mean(axis=0)
    vinv = np.linalg.inv(s.T @ s / y.size)
    best = (-np.inf, None, None)
    for j in range(2):
        order = np.argsort(X[:, j], kind="stable")
        for k in range(30, y.size - 30 + 1):
            c = s[order[:k]].sum(axis=0)
            lm = float(c @ vinv @ c) * y.size / (k * (y.size - k))
            if lm > best[0]:
                best = (lm, j, 0.5 * (X[order[k - 1], j] + X[order[k], j]))
    assert tree.root.stat == pytest.approx(best[0], rel=1e-9)
    assert tree.root.feature == best[1] and tree.root.split == pytest.approx(best[2])


def test_permutation_criterion_and_global_pvalue(rng):
    y, X = planted(rng, n=300)
    tree = GPDTree(max_depth=1, criterion="permutation", n_perm=39).fit(y, X)
    assert tree.n_leaves == 2 and tree.root.pvalue == pytest.approx(1 / 40)
    assert tree.global_pvalue() == pytest.approx(1 / 40)
    assert tree.splits().variable.iloc[0] == "x0"
    y0 = gpd_rvs(0.2, 1.0, 300, rng)
    null = GPDTree(max_depth=1, criterion="permutation", n_perm=19, alpha=0.01).fit(y0, X)
    assert null.n_leaves == 1  # p cannot fall below 1/20 with 19 permutations, so alpha = 0.01 never splits
    assert 0.05 <= null.global_pvalue() <= 1.0
    assert np.isnan(GPDTree(criterion="bic").fit(y0, X).global_pvalue())
    shifted = GPDTree(max_depth=1, permutation="shift", n_perm=99).fit(y, X)
    assert shifted.n_leaves == 2 and shifted.root.pvalue <= 0.02


def test_false_split_rate_is_controlled_on_homogeneous_data():
    rng = np.random.default_rng(21)
    splits = {"bic": 0, "lrt": 0, "permutation": 0}
    reps = 80
    for i in range(reps):
        y = gpd_rvs(0.2, 1.0, 300, rng)
        X = rng.uniform(size=(300, 2))
        for crit in splits:
            splits[crit] += GPDTree(criterion=crit, seed=i).fit(y, X).n_leaves > 1
    assert splits["bic"] / reps <= 0.10
    assert splits["lrt"] / reps <= 0.15
    assert splits["permutation"] / reps <= 0.125  # nominal 0.05 for the whole tree


def test_node_levels_shrink_with_node_size_so_the_tree_wide_error_is_bounded(rng):
    tree = GPDTree(alpha=0.05)
    tree._n_root = 400
    assert tree._level(400) == pytest.approx(0.05) and tree._level(100) == pytest.approx(0.0125)
    assert GPDTree(alpha=0.05, fwer=False)._level(100) == 0.05
    # after a real first split, a second split of pure noise is rare
    extra = 0
    for i in range(40):
        y, X = planted(rng, n=600)
        extra += GPDTree(max_depth=2, n_perm=99, seed=i).fit(y, X).n_leaves > 2
    assert extra / 40 <= 0.15


def test_honest_tree_estimates_on_the_other_half(rng):
    y, X = planted(rng, n=800)
    tree = GPDTree(max_depth=2, honest=True, seed=3).fit(y, X, ["epu", "noise"])
    assert tree.n_selection + tree.n_estimation == 800 and 300 < tree.n_estimation < 500
    leaves = tree.summary()
    assert leaves.n_exc.sum() == tree.n_estimation  # leaf fits use only the estimation half
    sp = tree.splits()
    assert sp.variable.iloc[0] == "epu" and sp.pvalue_honest.iloc[0] < 0.01
    assert leaves.xi.iloc[-1] > leaves.xi.iloc[0]
    # the same seed gives the same tree; honest splitting never splits pure noise more often than not
    again = GPDTree(max_depth=2, honest=True, seed=3).fit(y, X, ["epu", "noise"])
    assert again.summary().equals(leaves)
    noise = sum(GPDTree(honest=True, seed=i).fit(gpd_rvs(0.2, 1.0, 400, rng), rng.uniform(size=(400, 2))).n_leaves > 1
                for i in range(30))
    assert noise <= 3
    with pytest.raises(ValueError):
        GPDTree(honest=True).fit(gpd_rvs(0.2, 1.0, 12, rng), rng.uniform(size=12))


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


def test_rejects_missing_values_and_bad_options(rng):
    X = rng.uniform(size=(100, 1))
    X[3, 0] = np.nan
    with pytest.raises(ValueError):
        GPDTree().fit(gpd_rvs(0.1, 1.0, 100, rng), X)
    for bad in (dict(criterion="aic"), dict(permutation="bootstrap"), dict(split_search="exhaustive")):
        with pytest.raises(ValueError):
            GPDTree(**bad)
    with pytest.raises(RuntimeError):
        GPDTree().apply(X)
