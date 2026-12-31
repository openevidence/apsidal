"""Sets withheld for a polygenic background, evidence that does not depend on the priors asked for, factored LD, argument lengths."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

import apsidal
from apsidal import FactoredLD
from apsidal._cli import main


def _ar(p: int, r: float) -> np.ndarray:
    return r ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))


def _polygenic(p: int, seed: int, size: float) -> tuple[np.ndarray, np.ndarray]:
    rng, R = np.random.default_rng(seed), _ar(p, 0.85)
    return R @ (rng.standard_normal(p) * size) + np.linalg.cholesky(R) @ rng.standard_normal(p), R


def test_withheld_sets_are_returned_with_their_support(tmp_path):
    ids = [f"rs{i}" for i in range(120)]
    seen = 0
    for seed in range(12):
        z, R = _polygenic(120, seed, 1.0)
        res = apsidal.finemap(z, R, variant_ids=ids, seed=1)
        assert res.diagnostics["withheld_sets"] == len(res.withheld_credible_sets)
        assert res.diagnostics["background_var"] is None and math.isnan(res.tau2_inf)  # not estimated: not reported as 0
        assert all(0.5 <= s["support"] <= 1.0 for s in res.credible_sets)
        for s in res.withheld_credible_sets:
            seen += 1
            assert 0.0 <= s["support"] < 0.5 and s["size"] == len(s["indices"]) == len(s["variant_ids"]) and s["lead"] in s["indices"]
            assert s["purity"] == pytest.approx(np.abs(R[np.ix_(s["indices"], s["indices"])]).min())
        if res.withheld_credible_sets:
            keep = np.r_[z[:50], np.nan, z[50:]]  # the same through the path for missing variants
            R2 = np.insert(np.insert(R, 50, 0.0, axis=0), 50, 0.0, axis=1)
            R2[50, 50] = 1.0
            two = apsidal.finemap(keep, R2, variant_ids=[*ids[:50], "gap", *ids[50:]], seed=1)
            assert [s["variant_ids"] for s in two.withheld_credible_sets] == [s["variant_ids"] for s in res.withheld_credible_sets]
            np.savetxt(tmp_path / "ld.txt", R)
            (tmp_path / "s.tsv").write_text("SNP\tA1\tA2\tZ\n" + "".join(f"{i}\tA\tG\t{v!r}\n" for i, v in zip(ids, z.tolist())))
            assert main(["finemap", "--sumstats", str(tmp_path / "s.tsv"), "--ld", str(tmp_path / "ld.txt"), "--out", str(tmp_path / "o.json")]) == 0
            assert len(json.loads((tmp_path / "o.json").read_text())["withheld_credible_sets"]) == len(res.withheld_credible_sets)
            break
    assert seen > 0


def test_coloc_evidence_does_not_depend_on_the_priors_asked_for():
    p, rng = 80, np.random.default_rng(3)
    R = _ar(p, 0.9)
    L = np.linalg.cholesky(R)
    for a, b in ((30, 30), (20, 60)):
        z1, z2 = 7 * R[:, a] + L @ rng.standard_normal(p), 6 * R[:, b] + L @ rng.standard_normal(p)
        ref = np.array(apsidal.coloc(z1, z2, R, seed=1).diagnostics["lbf5"])
        for kw in (dict(share=0.01), dict(share=0.5), dict(share=0.9), dict(p1_per_snp=1e-5), dict(p1_per_snp=1e-3)):
            np.testing.assert_allclose(apsidal.coloc(z1, z2, R, seed=1, **kw).diagnostics["lbf5"], ref, atol=1e-10)


@pytest.mark.parametrize("name, value", [
    ("variant_ids", ["a"] * 29), ("prior_weights", np.ones(31)), ("n", np.full(29, 1e4)), ("annotations", np.ones((29, 2))), ("af", np.full(31, 0.3)),
])
def test_arguments_of_the_wrong_length_are_an_error_also_with_missing_variants(name, value):
    R = _ar(30, 0.8)
    z = 8.0 * R[:, 10]
    gap = z.copy()
    gap[4] = np.nan
    for kw in (dict(z=z), dict(z=gap), dict(z=z, mask=np.arange(30) != 4)):
        with pytest.raises(ValueError, match=f"{name} must have one entry for each of the 30 variants"):
            apsidal.finemap(R=R, **kw, **{name: value})


def test_nothing_is_written_to_a_temporary_folder():
    """Large factored LD is read in tiles; none of them goes to disk, so a missing TMPDIR does not matter."""
    code = ("import numpy as np, apsidal; from apsidal import FactoredLD; r = np.random.default_rng(1); X = r.standard_normal((150, 2500)); "
            "X = (X - X.mean(0)) / X.std(0); z = X.T @ X[:, 700] / 150 * 9; a = apsidal.finemap(z, FactoredLD(X), seed=1); assert a.pip[700] > .5; "
            "b = apsidal.finemap_insample(z[600:900], FactoredLD(X[:, 600:900]), seed=1); assert b.pip[100] > .5")
    env = dict(os.environ, TMPDIR="/nowhere/x", PYTHONPATH=os.pathsep.join(sys.path))
    subprocess.run([sys.executable, "-W", "error", "-c", code], check=True, env=env)


def test_factored_ld_agrees_with_the_matrix_and_takes_panel_n():
    n, p, rng = 150, 200, np.random.default_rng(5)
    X = rng.standard_normal((n, p))
    for j in range(1, p):
        X[:, j] = 0.8 * X[:, j - 1] + 0.6 * X[:, j]
    X = (X - X.mean(0)) / X.std(0)
    R = X.T @ X / n
    np.fill_diagonal(R, 1.0)
    z = 7.0 * R[:, 90] + X.T @ rng.standard_normal(n) / math.sqrt(n)
    for kw in ({}, {"panel_n": n}):
        a, b = (apsidal.finemap_insample(z, L, seed=1, n_threads=2, **kw) for L in (R, FactoredLD(X)))
        np.testing.assert_allclose(a.pip, b.pip, atol=1e-9)
        assert [s["indices"] for s in a.credible_sets] == [s["indices"] for s in b.credible_sets]
    gone = X.copy()
    gone[:, 7] = 0.0  # a variant that does not vary
    c = apsidal.finemap_insample(z, FactoredLD(gone), seed=1)
    assert c.pip[7] == 0.0 and c.pip[90] > 0.5
    with pytest.raises(ValueError, match="FactoredLD must hold finite numbers for 199 variants"):
        apsidal.finemap_insample(z[1:], FactoredLD(X), seed=1)
    one, three = (apsidal.finemap_insample(z, FactoredLD(X), seed=1, n_threads=k) for k in (1, 3))
    assert np.array_equal(one.pip, three.pip)


def test_in_sample_results_do_not_depend_on_the_threads_of_blas():
    code = ("import numpy as np, apsidal; r = np.random.default_rng(3); X = r.standard_normal((700, 300)); "
            "X[:, 1:] += 0.9 * X[:, :-1]; R = np.corrcoef(X.T); z = 6 * R[:, 100] - 7 * R[:, 200] + np.linalg.cholesky(R) @ r.standard_normal(300); "
            "print(apsidal.finemap_insample(z, R, seed=1).pip.tobytes().hex())")
    out = []
    for k in ("1", "4"):
        env = dict(os.environ, OPENBLAS_NUM_THREADS=k, PYTHONPATH=os.pathsep.join(sys.path))
        prelude = "import numpy as np; np.random.seed(0); "
        out.append(subprocess.run([sys.executable, "-W", "error", "-c", prelude + code], check=True, env=env, capture_output=True, text=True).stdout)
    assert out[0] and out[0] == out[1]
