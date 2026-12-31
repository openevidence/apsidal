"""Checks an installed wheel: the native code is there and loads, and every main function runs on it with the right answer."""
from __future__ import annotations

from pathlib import Path

import numpy as np

import apsidal
from apsidal import _native

here = Path(apsidal.__file__).resolve().parent
assert "site-packages" in here.parts, f"not the installed package: {here}"
assert _native.native_available() is True, f"no native code in {here}: {sorted(p.name for p in here.iterdir())}"

library = _native._find_library()
code = Path(library).read_bytes() if library else b""
assert code and b"libgomp" not in code and b"libomp" not in code, "the library needs an OpenMP runtime"
assert b"/Users/" not in code and b"csrc/" not in code, "the library names the folders it was built in"
assert not list(here.rglob("*.cpp")), "the wheel holds C++ sources"

p, a, b = 120, 30, 85
R = 0.8 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
noise = np.linalg.cholesky(R) @ np.random.default_rng(1).standard_normal((p, 2))
z = 9.0 * R[:, a] - 8.0 * R[:, b] + noise[:, 0]
z2 = 8.0 * R[:, a] + noise[:, 1]


def holds(sets: list, variant: int) -> bool:
    return any(variant in [int(j) for j in s] for s in sets)


for fit_one in (apsidal.finemap, apsidal.finemap_insample):
    sets = [s["indices"] for s in fit_one(z, R, seed=1, n_threads=2).credible_sets]
    assert holds(sets, a) and holds(sets, b), (fit_one.__name__, sets)
    assert np.array_equal(fit_one(z, R, seed=1, n_threads=1).pip, fit_one(z, R, seed=1, n_threads=4).pip), "the result depends on the number of threads"
fit = apsidal.fit_cohorts([apsidal.Same(np.arange(p), z, np.full(p, 100.0), R)], p, seed=1)
assert fit["pip"][a] > 0.5 and fit["pip"][b] > 0.5, fit["pip"][[a, b]]
assert apsidal.coloc(z, z2, R, seed=1).pp_h4 > 0.8
print("wheel ok:", apsidal.__version__, here)
