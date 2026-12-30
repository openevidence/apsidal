"""No limit on the number of causal signals in finemap() or of cohorts in finemap_multi_ancestry().

A signal counts as found only if a narrow credible set (every pair of its variants with |r| >= 0.5) holds it. Wide sets can
cover many causal variants at once without telling them apart, so they never count. The seeds were fixed before the runs.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

import apsidal


def _blocks(p: int, rho: float = 0.85, size: int = 50) -> np.ndarray:
    i = np.arange(p)
    return np.where(i[:, None] // size == i[None, :] // size, rho ** np.abs(i[:, None] - i[None, :]), 0.0)


def _panel(L: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    X = rng.standard_normal((n, len(L))) @ L.T
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    R = X.T @ X / n
    np.fill_diagonal(R, 1.0)
    return (R + R.T) / 2


def _crowded(p: int, k: int, n_ref: int | None, seed: int = 20260000):
    """k signals of |z| 7.5 to 9.5 evenly spread over p variants; with a panel of n_ref people, 1% of the alleles are flipped."""
    rng = np.random.default_rng([seed, p, k, n_ref or 0])
    R = _blocks(p)
    L = np.linalg.cholesky(R + 1e-8 * np.eye(p))
    ref = R if n_ref is None else _panel(L, n_ref, rng)
    causal = np.linspace(5, p - 6, k).astype(int)
    b = rng.choice([-1.0, 1.0], k) * rng.uniform(7.5, 9.5, k)
    z = R[:, causal] @ b + L @ rng.standard_normal(p)
    if n_ref is not None:
        z[rng.choice(np.setdiff1d(np.arange(p), causal), p // 100, replace=False)] *= -1.0
    return z, ref, set(causal.tolist())


def _narrow(res, causal: set[int]) -> tuple[int, int, int]:
    """Narrow sets, those of them that hold a causal variant, and different causal variants in them."""
    sets = [set(s["variants"]) for s in res.credible_sets if s["purity"] >= 0.5]
    return len(sets), sum(bool(s & causal) for s in sets), len(set().union(*sets) & causal)


@pytest.mark.parametrize(
    "p, k, n_ref, least",
    [
        (400, 25, None, 23),  # 90% of the signals with exact LD
        (1200, 35, None, 32),
        (400, 25, 2000, 20),  # a separate panel, with flipped alleles
        (1200, 35, 2000, 25),
    ],
)
def test_crowded_region_resolves_each_signal(p: int, k: int, n_ref: int | None, least: int) -> None:
    z, R, causal = _crowded(p, k, n_ref)
    res = apsidal.finemap(z, R, seed=1, n_threads=2)
    n, hit, found = _narrow(res, causal)
    assert found >= least, f"{found} of {k} signals in {n} narrow sets"
    assert hit >= 0.9 * n, f"{n - hit} of {n} narrow sets hold no causal variant"


@pytest.mark.parametrize("background", [0.0, 2.0, 8.0])
def test_no_sets_without_sparse_signals(background: float) -> None:
    """Noise alone, and effects at every variant: nothing to fine-map, however many signals the model may use."""
    p = 200
    R = _blocks(p)
    L = np.linalg.cholesky(R + 1e-8 * np.eye(p))
    score = float((R * R).sum(axis=0).mean())
    for seed in range(4):
        rng = np.random.default_rng([seed, int(background)])
        z = R @ rng.standard_normal(p) * np.sqrt(background / score) + L @ rng.standard_normal(p)
        assert not apsidal.finemap(z, _panel(L, 500, rng), seed=1).credible_sets


def _cohorts(m: int, rng: np.random.Generator, signal: bool = True):
    p, z, R = 30, [], []
    for i in range(m):
        Ri = (0.65 + 0.25 * (i % 5) / 4) ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
        L = np.linalg.cholesky(Ri + 1e-8 * np.eye(p))
        z.append(L @ rng.standard_normal(p) + signal * (4.0 * Ri[:, 7] - 3.5 * Ri[:, 22]))
        R.append(Ri)
    return z, R


@pytest.mark.parametrize("m", [17, 24, 50])
def test_any_number_of_cohorts(m: int) -> None:
    rng = np.random.default_rng([m, 1])
    z, R = _cohorts(m, rng)
    res = apsidal.finemap_multi_ancestry(z, R, seed=1)
    assert _narrow(res, {7, 22}) == (2, 2, 2)
    if m == 50:
        return  # the order of the cohorts is checked with fewer of them, which is much faster
    q = rng.permutation(m)
    other = apsidal.finemap_multi_ancestry([z[i] for i in q], [R[i] for i in q], seed=1)
    assert np.array_equal(res.pip, other.pip), "the order of the cohorts matters"


def test_many_cohorts_null() -> None:
    for seed in range(3):
        z, R = _cohorts(24, np.random.default_rng([seed, 2]), signal=False)
        assert not apsidal.finemap_multi_ancestry(z, R, seed=1).credible_sets


def test_thread_limit_of_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    from apsidal._spectral import validate_runtime_args

    monkeypatch.setenv("OMP_THREAD_LIMIT", "2")
    assert validate_runtime_args(None, None, 8)[2] == 2
    assert validate_runtime_args(None, None, 1)[2] == 1
    for ignored in ("", "0", "-3", "many"):
        monkeypatch.setenv("OMP_THREAD_LIMIT", ignored)
        assert validate_runtime_args(None, None, 8)[2] == 8


@pytest.mark.skipif(os.environ.get("APSIDAL_DISABLE_NATIVE") == "1", reason="native engine only")
def test_limit_of_twelve_reproduces_small_regions() -> None:
    """With 12 signals allowed, a region with 3 gives the same numbers as with no limit."""
    from apsidal._engine import finemap_engine

    z, R, _ = _crowded(120, 3, None)
    a, b = finemap_engine(z, R, seed=1, Kmax=12), finemap_engine(z, R, seed=1)
    assert np.array_equal(a["pip"], b["pip"]) and a["cs"] == b["cs"]
