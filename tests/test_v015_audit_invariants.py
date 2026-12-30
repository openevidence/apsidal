"""Public API, container parity, permutation/coverage invariance, and coloc null tests for APSIDAL v0.15.0."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import aslinearoperator

import apsidal
import apsidal._engine as eng


def test_version_and_public_exports() -> None:
    assert apsidal.__version__ == "0.20.0"
    for sym in (
        "finemap", "finemap_batch", "finemap_multi_ancestry",
        "coloc", "coloc_batch", "coloc_multi", "link_genes",
        "Genotypes", "Reference", "FactoredLD", "SpectralLD",
        "FineMapResult", "ColocResult",
    ):
        assert hasattr(apsidal, sym)


def test_unlinked_identity_ld_dense_csr_genotypes_exact_parity() -> None:
    """R = I must recover both signals cleanly identically across Dense, CSR, and Genotypes(X)."""
    p = 100
    R_I = np.eye(p, dtype=np.float64)
    z = np.zeros(p, dtype=np.float64)
    z[20] = 9.0
    z[80] = -8.5
    Q, _ = np.linalg.qr(np.hstack([np.ones((p + 1, 1)), np.eye(p + 1)[:, :p]]))
    X_orth = Q[:, 1:]

    fd = apsidal.finemap(z, R_I)
    fc = apsidal.finemap(z, sp.csr_matrix(R_I))
    fg = apsidal.finemap(z, apsidal.Genotypes(X_orth))
    cs_exp = [[20], [80]]
    assert [c["indices"] for c in fd.credible_sets] == cs_exp
    assert [c["indices"] for c in fc.credible_sets] == cs_exp
    assert [c["indices"] for c in fg.credible_sets] == cs_exp
    assert float(np.max(np.abs(fd.pip - fc.pip))) < 1e-12
    assert float(np.max(np.abs(fd.pip - fg.pip))) < 1e-12


def test_mixed_linked_and_unlinked_polymorphic_dense_vs_genotypes_parity() -> None:
    """Mixed linked + orthogonal polymorphic variant matches across Dense, CSR, and Genotypes(X)."""
    rng = np.random.default_rng(7)
    X_mix = np.zeros((200, 60), dtype=np.float64)
    X_mix[:, 0] = rng.standard_normal(200)
    for j in range(1, 59):
        X_mix[:, j] = 0.85 * X_mix[:, j - 1] + np.sqrt(1.0 - 0.85 ** 2) * rng.standard_normal(200)
    u = rng.standard_normal(200)
    u -= u.mean()
    M = X_mix[:, :59] - X_mix[:, :59].mean(axis=0)
    u -= M @ np.linalg.lstsq(M, u, rcond=None)[0]
    u -= u.mean()
    X_mix[:, 59] = u
    R_mix = np.corrcoef(X_mix.T)
    R_mix[59, :59] = 0.0
    R_mix[:59, 59] = 0.0
    R_mix[59, 59] = 1.0

    z_mix = 12.0 * R_mix[:, 10] + rng.standard_normal(60)
    z_mix[59] = 10.0
    fd = apsidal.finemap(z_mix, R_mix)
    fc = apsidal.finemap(z_mix, sp.csr_matrix(R_mix))
    fg = apsidal.finemap(z_mix, apsidal.Genotypes(X_mix))
    assert any(10 in c["indices"] for c in fd.credible_sets) and fd.pip[10] > 0.5
    assert float(np.max(np.abs(fd.pip - fc.pip))) < 1e-12
    assert float(np.max(np.abs(fd.pip - fg.pip))) < 1e-12


def test_exact_permutation_invariance_tied_exchangeable_and_interleaved_duplicates() -> None:
    """Zero permutation drift on both 0.4 J + 0.6 I tied-z and interleaved [A1, B1, A2, B2] duplicates."""
    rng = np.random.default_rng(19)
    R_ex = 0.4 * np.ones((20, 20), dtype=np.float64) + 0.6 * np.eye(20, dtype=np.float64)
    z_ex = np.full(20, 8.0, dtype=np.float64)
    fe0 = apsidal.finemap(z_ex, R_ex)
    perm = rng.permutation(20)
    fe1 = apsidal.finemap(z_ex[perm], R_ex[np.ix_(perm, perm)])
    assert float(np.max(np.abs(fe0.pip[perm] - fe1.pip))) == 0.0

    R_ab = np.eye(4, dtype=np.float64)
    R_ab[0, 2] = R_ab[2, 0] = 1.0
    R_ab[1, 3] = R_ab[3, 1] = 1.0
    z_ab = np.full(4, 8.0, dtype=np.float64)
    fa0 = apsidal.finemap(z_ab, R_ab)
    p4 = np.array([0, 2, 1, 3])
    fa1 = apsidal.finemap(z_ab[p4], R_ab[np.ix_(p4, p4)])
    assert float(np.max(np.abs(fa0.pip[p4] - fa1.pip))) == 0.0


def test_coverage_invariance_of_pip_and_edge_hardening() -> None:
    """User coverage affects only post-hoc CS extraction; pip is bit-identical across coverages."""
    rng = np.random.default_rng(23)
    p = 80
    R = 0.9 ** np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    z = 9.0 * R[:, 25] + np.linalg.cholesky(R) @ rng.standard_normal(p)

    f95 = apsidal.finemap(z, R, coverage=0.95)
    f50 = apsidal.finemap(z, R, coverage=0.50)
    assert np.array_equal(f95.pip, f50.pip)

    # pu=0 and chains=1, min_rounds=1 must remain finite without NaN SE or xlog(0)
    f_edge = eng.finemap_engine(z, R, pu=0.0, chains=1, min_rounds=1)
    assert np.isfinite(f_edge["pip"]).all()

    # Single-variant monomorphic CS has purity == 1.0
    R_mono = R.copy()
    R_mono[0, :] = 0.0
    R_mono[:, 0] = 0.0
    z_mono = z.copy()
    z_mono[0] = 15.0
    fm = apsidal.finemap(z_mono, R_mono)
    c0 = [c for c in fm.credible_sets if c["indices"] == [0]]
    assert c0 and c0[0]["purity"] == 1.0


def test_input_validation_guards() -> None:
    with pytest.raises(ValueError):
        apsidal.finemap(np.full(10, np.nan), np.eye(10))
    with pytest.raises(ValueError):
        apsidal.finemap_multi_ancestry([np.full(10, np.nan), np.ones(10)], [np.eye(10), np.eye(10)])
    with pytest.raises(ValueError):
        apsidal.finemap(np.ones(5), np.eye(5) * 2.0)
    with pytest.raises(ValueError):
        apsidal.finemap(np.ones(5), np.ones((5, 4)))
    with pytest.raises(ValueError):
        apsidal.Genotypes(np.ones((1, 5)))


def test_coloc_polygenic_null_protection_and_public_apis() -> None:
    """Independent pure-polygenic bg=8 pairs yield 0/30 coloc false positives; all public APIs compose cleanly."""
    p = 80
    R = 0.9 ** np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    L = np.linalg.cholesky(R)
    fp = 0
    for rep in range(30):
        rg = np.random.default_rng(9900 + rep)
        b1 = rg.standard_normal(p) * np.sqrt(8.0 / p)
        b2 = rg.standard_normal(p) * np.sqrt(8.0 / p)
        if apsidal.coloc(R @ b1 + L @ rg.standard_normal(p), R @ b2 + L @ rg.standard_normal(p), R).pp_h4 > 0.5:
            fp += 1
    assert fp == 0, f"expected 0/30 bg=8 polygenic coloc FPs, got {fp}"

    # Full public API smoke: FactoredLD, SpectralLD, LinearOperator, beta/se/af, finemap_batch, multi_ancestry, coloc_batch, coloc_multi
    rng = np.random.default_rng(15)
    X = rng.standard_normal((200, 60))
    for j in range(1, 60):
        X[:, j] = 0.85 * X[:, j - 1] + np.sqrt(1.0 - 0.85 ** 2) * X[:, j]
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    R60 = (X.T @ X) / 200.0
    np.fill_diagonal(R60, 1.0)
    L60 = np.linalg.cholesky(R60)
    z1 = 9.0 * R60[:, 20] + L60 @ rng.standard_normal(60)
    z2 = 8.5 * R60[:, 20] + L60 @ rng.standard_normal(60)

    r_dense = apsidal.finemap(z1, R60)
    r_fac = apsidal.finemap(z1, apsidal.FactoredLD(X))
    r_spec = apsidal.finemap(z1, apsidal.prepare_spectral_ld(R60))
    r_lo = apsidal.finemap(z1, aslinearoperator(R60))
    r_bs = apsidal.finemap(None, R60, beta=z1 * 0.02, se=np.full(60, 0.02), af=np.full(60, 0.3), n=50000)
    assert float(np.max(np.abs(r_dense.pip - r_fac.pip))) < 1e-11
    assert float(np.max(np.abs(r_dense.pip - r_spec.pip))) < 1e-12
    assert float(np.max(np.abs(r_dense.pip - r_lo.pip))) < 0.15  # matrix-free LinearOperator runs unified pure-Python MCMC without R@I densification
    assert float(np.max(np.abs(r_dense.pip - r_bs.pip))) < 1e-12

    ann = np.zeros((60, 2), dtype=np.float64)
    ann[20, 0] = 1.0
    rb = apsidal.finemap_batch([{"z": z1, "R": R60, "annotations": ann}, {"z": z2, "R": R60, "annotations": ann}])
    assert len(rb["results"]) == 2 and rb["diagnostics"]["em_iters"] == 2

    m1 = np.ones(60, dtype=bool)
    m1[5] = False
    rma = apsidal.finemap_multi_ancestry([z1, z2], [R60, R60], masks=[m1, np.ones(60, dtype=bool)])
    assert rma.pip[20] > 0.5 and rma.diagnostics["n_ancestries"] == 2

    rc = apsidal.coloc(z1, z2, R60)
    assert rc.pp_h4 > 0.9
    rcb = apsidal.coloc_batch([{"z1": z1, "z2": z2, "R": R60}])
    assert rcb["results"][0].pp_h4 > 0.9
    rcm = apsidal.coloc_multi([z1, z2], R60, trait_names=["T1", "T2"])
    assert rcm["pairwise_pp_h4"][0, 1] > 0.9


def test_v015_tile_cap_2048_continuity() -> None:
    """Adding 1 unlinked null variant across p = 2,047 -> 2,048 -> 2,049 preserves active causal PIPs and CS smoothly."""
    rng = np.random.default_rng(2048)
    bw = 8
    rho = 0.7
    p0 = 2047
    diags = (
        [np.ones(p0, dtype=np.float64)]
        + [np.full(p0 - k, rho ** k, dtype=np.float64) for k in range(1, bw + 1)]
        + [np.full(p0 - k, rho ** k, dtype=np.float64) for k in range(1, bw + 1)]
    )
    offs = [0] + list(range(1, bw + 1)) + list(range(-1, -(bw + 1), -1))
    R0 = sp.diags(diags, offs, shape=(p0, p0), format="csr")
    b0 = np.zeros(p0, dtype=np.float64)
    b0[500] = 9.0
    b0[1500] = -8.5
    e0 = rng.standard_normal(p0)
    z0 = np.asarray(R0 @ b0, dtype=np.float64) + e0

    pips = []
    for extra in (0, 1, 2):
        if extra == 0:
            R_cur, z_cur = R0, z0
        else:
            R_cur = sp.block_diag([R0, sp.eye(extra, format="csr")], format="csr")
            z_cur = np.concatenate([z0, np.zeros(extra, dtype=np.float64)])
        res = apsidal.finemap(z_cur, R_cur)
        cs_sets = [set(c["indices"]) for c in res.credible_sets]
        assert any(500 in s for s in cs_sets)
        assert any(1500 in s for s in cs_sets)
        pips.append(res.pip[:p0])

    assert abs(float(pips[0][500]) - float(pips[1][500])) < 0.05
    assert abs(float(pips[1][500]) - float(pips[2][500])) < 0.05
    assert abs(float(pips[0][1500]) - float(pips[1][1500])) < 0.05
    assert abs(float(pips[1][1500]) - float(pips[2][1500])) < 0.05


def test_v015_pure_python_fallback_parity() -> None:
    """APSIDAL_DISABLE_NATIVE=1 pure-Python fallback recovers finemap, coloc, and multi-ancestry signals cleanly."""
    import os
    import subprocess
    import sys

    src_dir = str(apsidal.__file__).rsplit("/apsidal/", 1)[0]
    code = (
        "import numpy as np, apsidal, apsidal._native as nat\n"
        "assert not nat.native_available()\n"
        "rng = np.random.default_rng(77)\n"
        "p = 40\n"
        "R = 0.75 ** np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])\n"
        "L = np.linalg.cholesky(R)\n"
        "z1 = 9.0 * R[:, 12] + L @ rng.standard_normal(p)\n"
        "z2 = 8.5 * R[:, 12] + L @ rng.standard_normal(p)\n"
        "fm = apsidal.finemap(z1, R)\n"
        "assert fm.pip[12] > 0.85 and any(12 in c['indices'] for c in fm.credible_sets)\n"
        "co = apsidal.coloc(z1, z2, R)\n"
        "assert co.pp_h4 > 0.85\n"
        "ma = apsidal.finemap_multi_ancestry([z1, z2], [R, R])\n"
        "assert ma.pip[12] > 0.85 and any(12 in c['indices'] for c in ma.credible_sets)\n"
        "print('PURE_PY_OK', round(float(fm.pip[12]), 4), round(float(co.pp_h4), 4), round(float(ma.pip[12]), 4))\n"
    )
    env = dict(os.environ, APSIDAL_DISABLE_NATIVE="1", PYTHONPATH=src_dir, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    out = subprocess.check_output([sys.executable, "-W", "error", "-c", code], env=env, text=True)
    assert "PURE_PY_OK" in out


def test_v015_allele_sign_flip_exact_exchangeability() -> None:
    """Flipping allele sign on one of two tied high-LD SNPs preserves exact symmetric PIPs (0.0 drift)."""
    z_pos = np.array([9.0, 9.0], dtype=np.float64)
    R_pos = np.array([[1.0, 0.99], [0.99, 1.0]], dtype=np.float64)
    z_neg = np.array([9.0, -9.0], dtype=np.float64)
    R_neg = np.array([[1.0, -0.99], [-0.99, 1.0]], dtype=np.float64)
    r_pos = apsidal.finemap(z_pos, R_pos, seed=782)
    r_neg = apsidal.finemap(z_neg, R_neg, seed=782)
    assert abs(float(r_pos.pip[0]) - float(r_pos.pip[1])) == 0.0
    assert abs(float(r_neg.pip[0]) - float(r_neg.pip[1])) == 0.0
    assert float(np.max(np.abs(r_pos.pip - r_neg.pip))) == 0.0


def test_v015_r2_seventeen_cohorts_run() -> None:
    """17 cohorts, one more than earlier versions accepted, share one strong signal and find it."""
    R10 = np.eye(10, dtype=np.float64)
    z10 = np.zeros(10, dtype=np.float64)
    z10[0] = 8.0
    res = apsidal.finemap_multi_ancestry([z10] * 17, [R10] * 17)
    assert [s["variants"] for s in res.credible_sets] == [[0]]


def test_v015_r2_backend_cpp_numpy_and_validate_z_R() -> None:
    """backend='cpp' succeeds when native is built, backend='numpy' runs pure-Python, and validate_z_R works on dense R."""
    from apsidal import _native
    from apsidal._spectral import validate_z_R

    R10 = np.ascontiguousarray(0.5 ** np.abs(np.arange(10)[:, None] - np.arange(10)[None, :]), dtype=np.float64)
    z10 = np.zeros(10, dtype=np.float64)
    z10[3] = 8.0
    z_v, R_v = validate_z_R(z10, R10)
    assert z_v.shape == (10,) and R_v.shape == (10, 10)

    r_np = apsidal.finemap(np.array([2.5]), np.array([[1.0]]), backend="numpy")
    assert 0.05 < float(r_np.pip[0]) < 0.95
    if _native.native_available():
        r_auto = apsidal.finemap(np.array([2.5]), np.array([[1.0]]), backend="auto")
        r_cpp = apsidal.finemap(np.array([2.5]), np.array([[1.0]]), backend="cpp")
        assert np.array_equal(r_auto.pip, r_cpp.pip)
        assert np.isfinite(r_np.pip).all()
    else:
        with pytest.raises(RuntimeError):
            apsidal.finemap(np.array([2.5]), np.array([[1.0]]), backend="cpp")


def test_v015_r2_pure_python_p1_to_p2_smooth_continuity() -> None:
    """Pure-Python backend dilutes smoothly from p=1 to p=2 on intermediate z=2.5 with zero size-switch cliff."""
    p1 = float(apsidal.finemap(np.array([2.5]), np.array([[1.0]]), backend="numpy").pip[0])
    p2 = float(apsidal.finemap(np.array([2.5, 0.0]), np.eye(2), backend="numpy").pip[0])
    p2_hi = float(apsidal.finemap(np.array([3.5, 0.0]), np.eye(2), backend="numpy").pip[0])
    assert 0.05 < p2 < p1 < 0.90, (p1, p2)
    assert p2_hi > 0.60, p2_hi


def test_v015_r2_coloc_explicit_r2_and_p12_frac() -> None:
    """coloc(z1, z2, R, R2=R) and R2=R.copy() match R2=None bit-for-bit; explicit p12_frac shifts pp_h4 monotonically."""
    rng = np.random.default_rng(123)
    p = 80
    R = 0.9 ** np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    L = np.linalg.cholesky(R)
    e1 = rng.standard_normal(p)
    e2 = 0.8 * e1 + 0.6 * rng.standard_normal(p)
    z1 = 8.0 * R[:, 20] + L @ e1
    z2 = 8.0 * R[:, 20] + L @ e2
    c0 = apsidal.coloc(z1, z2, R)
    c_same = apsidal.coloc(z1, z2, R, R2=R)
    c_copy = apsidal.coloc(z1, z2, R, R2=R.copy())
    assert c0.pp_h4 == c_same.pp_h4 == c_copy.pp_h4
    assert c0.rho_overlap == c_same.rho_overlap == c_copy.rho_overlap > 0.4
    c_lo = apsidal.coloc(z1, z2, R, p12_frac=0.05)
    c_hi = apsidal.coloc(z1, z2, R, p12_frac=0.50)
    assert c_hi.pp_h4 > c_lo.pp_h4


def test_v015_r2_readme_quickstart_and_mixed_n_list() -> None:
    """README.md Quick Start (including ann['annotation_enrichment']) executes cleanly and mixed n_list raises ValueError."""
    rng = np.random.default_rng(321)
    p = 30
    R = 0.7 ** np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    L = np.linalg.cholesky(R)
    z = 8.0 * R[:, 10] + L @ rng.standard_normal(p)
    z2 = 8.0 * R[:, 10] + L @ rng.standard_normal(p)
    A_matrix = rng.standard_normal((p, 2))
    res = apsidal.finemap(z, R, n=50_000.0)
    assert res.pip.shape == (p,)
    joint = apsidal.finemap_multi_ancestry([z, z2], [R, R])
    assert joint.pip.shape == (p,)
    batch = apsidal.coloc_batch([{"z1": z, "z2": z2, "R": R}])
    assert "learned_priors" in batch
    ann = apsidal.finemap_batch([{"z": z, "R": R, "annotations": A_matrix}])
    assert "annotation_enrichment" in ann and ann["annotation_enrichment"] == ann["annotation_weights"]
    with pytest.raises(ValueError):
        apsidal.finemap_multi_ancestry([z, z2], [R, R], n_list=[50_000.0, None])


def test_v015_r3_multi_ancestry_backend_numpy_zero_cpp_and_pip_by_data(monkeypatch) -> None:
    """backend='numpy' runs pure-Python with 0 C++ calls on finemap() & finemap_multi_ancestry() and populates pip_by_data."""
    from apsidal import _native

    def _forbid_cpp(*args, **kwargs):
        raise AssertionError("C++ library must not be called under backend='numpy'")

    monkeypatch.setattr(_native, "get_library", _forbid_cpp)
    R = 0.7 ** np.abs(np.arange(16)[:, None] - np.arange(16)[None, :])
    z1 = 8.0 * R[:, 5]
    z2 = 7.5 * R[:, 5]

    r_single = apsidal.finemap(z1, R, backend="numpy")
    assert r_single.pip[5] > 0.90

    r_ma = apsidal.finemap_multi_ancestry([z1, z2], [R, R], backend="numpy")
    assert r_ma.pip[5] > 0.90
    assert "pip_by_data" in r_ma.diagnostics
    assert np.asarray(r_ma.diagnostics["pip_by_data"]).shape == (2, 16)

    # Also verify all-missing masked variant scatters pip_by_data cleanly to (M, p)
    m_all = np.ones(16, dtype=bool)
    m_all[0] = False
    r_ma_mask = apsidal.finemap_multi_ancestry([z1, z2], [R, R], masks=[m_all, m_all], backend="numpy")
    assert "pip_by_data" in r_ma_mask.diagnostics
    pbd = np.asarray(r_ma_mask.diagnostics["pip_by_data"])
    assert pbd.shape == (2, 16) and float(pbd[:, 0].max()) == 0.0


def test_v015_r3_duplicate_cs_boundary_expansion_native_and_numpy() -> None:
    """Four identical duplicates at coverage=0.5 return all 4 copies in both native and backend='numpy'."""
    R4 = np.ones((4, 4), dtype=np.float64)
    z4 = np.full(4, 8.0, dtype=np.float64)
    r_np = apsidal.finemap(z4, R4, coverage=0.5, backend="numpy")
    assert [c["indices"] for c in r_np.credible_sets] == [[0, 1, 2, 3]]
    from apsidal import _native
    if _native.native_available():
        r_nat = apsidal.finemap(z4, R4, coverage=0.5, backend="cpp")
        assert [c["indices"] for c in r_nat.credible_sets] == [[0, 1, 2, 3]]


def test_v015_r3_coloc_csr_and_genotypes_copy_parity() -> None:
    """coloc(..., R2=R.copy()) matches coloc(..., R2=None) bit-for-bit across CSR and FactoredLD/Genotypes containers."""
    rng = np.random.default_rng(456)
    p = 60
    R = 0.85 ** np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    L = np.linalg.cholesky(R)
    e1 = rng.standard_normal(p)
    e2 = 0.75 * e1 + np.sqrt(1.0 - 0.75 ** 2) * rng.standard_normal(p)
    z1 = 8.0 * R[:, 20] + L @ e1
    z2 = 8.0 * R[:, 20] + L @ e2

    R_csr = sp.csr_matrix(R)
    c_csr0 = apsidal.coloc(z1, z2, R_csr)
    c_csr_cp = apsidal.coloc(z1, z2, R_csr, R2=R_csr.copy())
    assert c_csr0.pp_h4 == c_csr_cp.pp_h4
    assert c_csr0.rho_overlap == c_csr_cp.rho_overlap > 0.3

    X = rng.standard_normal((120, p))
    X -= X.mean(0, keepdims=True)
    X /= np.maximum(np.sqrt(np.mean(X * X, axis=0, keepdims=True)), 1e-12)
    f1, f2 = apsidal.FactoredLD(X), apsidal.FactoredLD(X.copy())
    c_f0 = apsidal.coloc(z1, z2, f1)
    c_f_cp = apsidal.coloc(z1, z2, f1, R2=f2)
    assert c_f0.pp_h4 == c_f_cp.pp_h4
    assert c_f0.rho_overlap == c_f_cp.rho_overlap
