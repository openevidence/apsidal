"""Factored LD without the matrix, lazy pandas, running sums of sampled signals, and clear errors."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import apsidal
from apsidal import FactoredLD, _engine


def _study(n: int, p: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    for j in range(1, p):
        X[:, j] = 0.9 * X[:, j - 1] + 0.436 * X[:, j]
    X[:, 9] = 3.0  # does not vary
    X[:, 7] = -X[:, 40]  # the same variant, counted from the other allele
    X = X - X.mean(axis=0)
    X[:, np.arange(p) != 9] /= X[:, np.arange(p) != 9].std(axis=0)
    y = 0.5 * X[:, p // 3] - 0.45 * X[:, 2 * p // 3] + rng.standard_normal(n)
    return X, X.T @ (y - y.mean()) / (y.std() * n**0.5)


@pytest.mark.parametrize("n,p", [(150, 200), (300, 900), (90, 600)])
def test_factored_ld_gives_the_result_of_the_matrix(n: int, p: int) -> None:
    X, z = _study(n, p, n)
    R = X.T @ X / n
    a, b = apsidal.finemap_insample(z, R, seed=1), apsidal.finemap_insample(z, FactoredLD(X), seed=1)
    np.testing.assert_allclose(b.pip, a.pip, atol=1e-9)
    np.testing.assert_allclose(b.beta_mean, a.beta_mean, atol=1e-8)
    assert [s["indices"] for s in b.credible_sets] == [s["indices"] for s in a.credible_sets]
    assert b.sigma2 == pytest.approx(a.sigma2, rel=1e-9)
    assert b.pip[9] == 0.0 and b.pip[7] == pytest.approx(b.pip[40], abs=1e-12)


def test_factored_ld_never_builds_the_matrix() -> None:
    n, p = 300, 8000
    X, z = _study(n, p, 3)
    tracemalloc.start()
    try:
        res = apsidal.finemap_insample(z, FactoredLD(X), seed=1)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 0.75 * 8 * p * p  # 0.27 with native code, 0.50 without
    assert any(p // 3 in s["indices"] for s in res.credible_sets)


def test_import_does_not_load_pandas_but_link_genes_works() -> None:
    code = (
        "import sys, apsidal, numpy as np; assert 'pandas' not in sys.modules; import pandas as pd; "
        "g = pd.DataFrame({'gene': ['a', 'b'], 'chrom': ['1', '1'], 'tss': [100, 90000], 'start': [100, 90000], 'end': [900, 99000]}); "
        "o = apsidal._link._first_col(g, 'gene'); assert list(o) == ['a', 'b']"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_rows_taken_out_of_a_sum_leave_no_rest() -> None:
    p = 50
    A = sp.random(400, p, density=0.2, random_state=1, format="csr", dtype=np.float32)
    B = sp.random(300, p, density=0.1, random_state=2, format="csr", dtype=np.float32)

    def run(native: bool) -> tuple[np.ndarray, np.ndarray]:
        s = _engine.Signals([], np.arange(p), np.arange(p), np.arange(p), native=native)
        s.add(A.copy(), np.arange(400, dtype=np.int32), 400)
        s.add(B.copy(), np.arange(300, dtype=np.int32), 300)
        on = np.random.default_rng(3).random(700) < 0.3
        part = s._add(np.zeros(p, dtype=np.int64), on)
        assert np.array_equal(s._add(s.sum.copy(), ~on, -1), part)
        np.testing.assert_allclose(part * 2.0**-44, on.astype(float) @ sp.vstack([A, B]).astype(np.float64), atol=1e-10)
        assert np.array_equal(s._add(s.sum.copy(), np.ones(700, dtype=bool), -1), np.zeros(p, dtype=np.int64))
        return s.sum, part

    native, plain = run(True), run(False)
    assert np.array_equal(native[0], plain[0]) and np.array_equal(native[1], plain[1])


def test_partial_annotations_warn() -> None:
    p = 40
    R = 0.8 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    z = 7.0 * R[:, 10]
    A = (np.arange(p) % 2 == 0).astype(float)
    with pytest.warns(UserWarning, match="only 1 of 2 loci have annotations"):
        apsidal.finemap_batch([{"z": z, "R": R, "annotations": A}, {"z": z, "R": R}])


@pytest.mark.parametrize("run", [apsidal.finemap, apsidal.finemap_insample, lambda z, R: apsidal.coloc(z, z, R)])
def test_an_unreadable_matrix_is_a_value_error(run) -> None:
    class Matrix:
        shape, ndim, dtype = (40000, 40000), 2, np.dtype("f8")

    with pytest.raises(ValueError, match="cannot be read as a matrix|must be"):
        run(np.zeros(40000), Matrix())


_RUN = """
import ctypes, sys, numpy as np
import apsidal
from apsidal import _native
_native._find_library = lambda: sys.argv[1]
assert _native.native_available()
p = 220
R = 0.9 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
L = np.linalg.cholesky(R)
rng = np.random.default_rng(1)
z = [np.round(L @ rng.standard_normal(p) + 7 * R[:, 60] - 6 * R[:, 181], 8) for _ in range(3)]
X = rng.standard_normal((90, p)) @ L.T
X = (X - X.mean(0)) / X.std(0)
fits = [apsidal.finemap(z[0], R, seed=1), apsidal.finemap(z[1], R, n=500.0, seed=2), apsidal.finemap_insample(z[1], R, seed=1),
        apsidal.finemap_insample(z[2], apsidal.FactoredLD(X), seed=1), apsidal.finemap_multi_ancestry(z, [R] * 3, seed=1)]
c = apsidal.coloc(z[0], z[1], R, seed=1)
np.save(sys.argv[2], np.concatenate([f.pip for f in fits] + [[c.pp_h3, c.pp_h4]]))
"""


@pytest.mark.skipif(platform.machine() not in ("x86_64", "AMD64") or not sys.platform.startswith("linux") or shutil.which("g++") is None, reason="needs g++ on x86-64 Linux")
def test_both_vector_widths_give_the_same_bits(tmp_path: Path) -> None:
    """The library holds two copies of the hot loops. Without the second one (AVX2) every result is the same, to the last bit."""
    src = Path(apsidal.__file__).resolve().parent / "csrc"
    if not src.exists():
        pytest.skip("installed without the C++ sources")
    flags = "-std=c++20 -O3 -fPIC -shared -ffp-contract=off -fno-math-errno -fno-trapping-math -fopenmp-simd -pthread".split()
    out = []
    for name, extra in (("wide", []), ("narrow", ["-DAPSIDAL_NARROW"])):
        lib = tmp_path / f"{name}.so"
        subprocess.run(["g++", *flags, *extra, *map(str, sorted(src.glob("*.cpp"))), "-o", str(lib)], check=True)
        assert (b"_ZN4Data5exactEPKiib.avx2" in lib.read_bytes()) == (name == "wide")
        env = {k: v for k, v in os.environ.items() if k != "APSIDAL_DISABLE_NATIVE"}
        subprocess.run([sys.executable, "-c", _RUN, str(lib), str(tmp_path / name)], check=True, env=env)
        out.append(np.load(tmp_path / f"{name}.npy"))
    assert np.array_equal(out[0], out[1])
