import numpy as np
import pandas as pd
import pytest

from vol_target.correlation import (_dcc_q, block_sum, correlation_set, dcc_fit, ewma_correlation,
                                    shrink_to_identity)


def simulate_dcc(n, m, a, b, rho, seed):
    rng = np.random.default_rng(seed)
    qbar = np.full((m, m), rho)
    np.fill_diagonal(qbar, 1.0)
    q = qbar.copy()
    x = np.empty((n, m))
    for t in range(n):
        d = np.sqrt(np.diag(q))
        x[t] = np.linalg.cholesky(q / np.outer(d, d)) @ rng.standard_normal(m)
        q = (1 - a - b) * qbar + a * np.outer(x[t], x[t]) + b * q
    return pd.DataFrame(x, columns=[f"a{i}" for i in range(m)])


def test_block_sum():
    idx = pd.bdate_range("2024-01-01", periods=13)
    r = pd.DataFrame({"x": np.arange(13.0), "y": 1.0}, index=idx)
    b = block_sum(r, 5)
    assert len(b) == 2 and b.index[-1] == idx[-1]  # 최근 쪽을 기준으로 맞추고 앞의 3개는 버린다
    assert b["x"].tolist() == [sum(range(3, 8)), sum(range(8, 13))] and b["y"].tolist() == [5.0, 5.0]
    pd.testing.assert_frame_equal(block_sum(r, 1), r)


def test_ewma_correlation_matches_loop():
    z = simulate_dcc(300, 3, 0.05, 0.9, 0.4, 0)
    lam = 0.95
    x = z.to_numpy()
    q = x[:26].T @ x[:26] / 26
    for row in x:
        q = lam * q + (1 - lam) * np.outer(row, row)
    d = np.sqrt(np.diag(q))
    c = ewma_correlation(z, lam)
    np.testing.assert_allclose(c.to_numpy(), q / np.outer(d, d), rtol=1e-10)
    np.testing.assert_allclose(np.diag(c), 1.0)
    assert np.linalg.eigvalsh(c.to_numpy()).min() > 0
    with pytest.raises(ValueError):
        ewma_correlation(z.iloc[:20])


def test_dcc_recursion_matches_loop():
    z = simulate_dcc(50, 3, 0.05, 0.9, 0.3, 1).to_numpy()
    qbar = np.corrcoef(z, rowvar=False)
    a, b = 0.07, 0.85
    ref = [qbar]
    for row in z:
        ref.append((1 - a - b) * qbar + a * np.outer(row, row) + b * ref[-1])
    np.testing.assert_allclose(_dcc_q(z, a, b, qbar), np.array(ref), rtol=1e-12)


def test_dcc_recovers_parameters():
    z = simulate_dcc(3000, 3, 0.05, 0.92, 0.4, 2)
    f = dcc_fit(z)
    assert f.converged and f.nobs == 3000
    assert f.a == pytest.approx(0.05, abs=0.02) and f.b == pytest.approx(0.92, abs=0.04)
    assert f.persistence < 1.0
    assert f.loglik > f.loglik_static + 20  # 동적 상관이 실제로 있으면 우도가 뚜렷이 좋아진다
    r1, r50 = f.forecast(1), f.forecast(2000)
    for r in (r1, r50):
        np.testing.assert_allclose(np.diag(r), 1.0)
        np.testing.assert_allclose(r, r.T)
        assert np.linalg.eigvalsh(r).min() > 0
    # 먼 미래까지 평균하면 장기 상관 쪽으로 간다
    assert np.abs(r50 - f.qbar).max() < np.abs(r1 - f.qbar).max() + 1e-12
    assert np.abs(r50 - f.qbar).max() < 0.05


def test_dcc_on_constant_correlation_stays_static():
    z = simulate_dcc(1500, 4, 0.0, 0.0, 0.5, 3)
    f = dcc_fit(z)
    assert f.a < 0.02
    assert f.loglik - f.loglik_static < 3.0
    np.testing.assert_allclose(f.forecast(4), f.qbar, atol=0.05)
    with pytest.raises(ValueError):
        dcc_fit(z.iloc[:30])
    with pytest.raises(ValueError):
        dcc_fit(z[["a0"]])


def test_correlation_set_and_shrink():
    z = simulate_dcc(2000, 3, 0.04, 0.93, 0.5, 4)
    z.index = pd.bdate_range("2015-01-01", periods=len(z))
    out = correlation_set(z, block=5, shrink=0.2, horizon_days=21)
    assert set(out) == {"ewma", "dcc", "dcc_fit"}
    for k in ("ewma", "dcc"):
        c = out[k]
        assert list(c.index) == list(z.columns)
        np.testing.assert_allclose(np.diag(c), 1.0)
        assert np.linalg.eigvalsh(c.to_numpy()).min() > 0
        assert np.abs(c.to_numpy()[np.triu_indices(3, 1)]).max() < 0.8 + 1e-9  # 0.2 축소면 비대각은 0.8 이하
    c = np.array([[1.0, 0.6], [0.6, 1.0]])
    np.testing.assert_allclose(shrink_to_identity(c, 0.5), [[1.0, 0.3], [0.3, 1.0]])
    # 자산이 하나면 DCC 는 빠지고 EWMA 만 남는다
    one = correlation_set(z[["a0"]], block=5)
    assert "dcc" not in one and one["ewma"].shape == (1, 1)
