"""Regression tests for APSIDAL invariance, full-basis Ritz tie trimming, and Satterthwaite thin-tail colocalization:
  - Item 1: O(m)-invariant RMS norm guard in _estimate_rho_overlap and _estimate_rho_overlap_lanczos
            (pure SNP swap, joint allele recoding, and orthogonal basis rotations across coloc, coloc_batch, coloc_multi).
  - Item 2: Full-dimension tie-group trimming in _subspace_eigh when Q0.shape[1] == n_dim, plus empty-lam guard in _multi.py.
  - Item 3: Matrix-free O(pr) positive implicit-tail (lam_tail > 0) projection in _estimate_rho_overlap and _signal_energy
            with zero-constant Satterthwaite scaling 1 / kappa_tail using SpectralLD.r2_diag (matching dense LD to machine
            precision on flat tails while calibrating null df on non-flat truncated tails and opaque LinearOperators).
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

import apsidal
from apsidal._coloc import _estimate_rho_overlap
from apsidal._spectral import FactoredLD, SpectralLD, prepare_spectral_ld
from apsidal._types import FineMapResult


def _equicorr(p: int, r: float) -> np.ndarray:
    R = np.full((p, p), r, dtype=np.float64)
    np.fill_diagonal(R, 1.0)
    return R


def _ar1(p: int, r: float) -> np.ndarray:
    idx = np.arange(p)
    return (r ** np.abs(idx[:, None] - idx[None, :])).astype(np.float64)


def _block_diag(blocks: list[np.ndarray]) -> np.ndarray:
    p = sum(b.shape[0] for b in blocks)
    R = np.zeros((p, p), dtype=np.float64)
    off = 0
    for b in blocks:
        n = b.shape[0]
        R[off : off + n, off : off + n] = b
        off += n
    return R


def _block_diag_equicorr(block_specs: list[tuple[int, float]]) -> np.ndarray:
    return _block_diag([_equicorr(sz, r) for sz, r in block_specs])


def _null_fit(
    p: int,
    sigma2: float = 1.0,
    s_mismatch: float = 0.0,
    tau2_inf: float = 0.0,
    a_res: float = 0.0,
) -> FineMapResult:
    z0 = np.zeros(p, dtype=np.float64)
    return FineMapResult(
        pip=z0.copy(),
        alpha=np.zeros((0, p), dtype=np.float64),
        mu=np.zeros((0, p), dtype=np.float64),
        mu2=np.zeros((0, p), dtype=np.float64),
        lbf=np.zeros(0, dtype=np.float64),
        lbf_variable=np.zeros((0, p), dtype=np.float64),
        credible_sets=[],
        prior_weights=np.full(p, 1.0 / p, dtype=np.float64),
        beta_mean=z0.copy(),
        sigma2=sigma2,
        s_mismatch=s_mismatch,
        tau2_inf=tau2_inf,
        outlier_prob=z0.copy(),
        flip_prob=z0.copy(),
        elbo=0.0,
        converged=True,
        n_iter=1,
        diagnostics={"a_res": a_res},
    )


def _pp_vec(res) -> np.ndarray:
    return np.array([res.pp_h0, res.pp_h1, res.pp_h2, res.pp_h3, res.pp_h4], dtype=np.float64)


def test_coloc_norm_guard_invariant_under_pure_snp_swap():
    """Pure R-invariant SNP swap (0 <-> 1) must preserve rho_overlap and PP (fixed fit and default coloc)."""
    R = np.eye(60, dtype=np.float64)
    R[0, 1] = R[1, 0] = 0.5
    x = np.full(60, 0.25, dtype=np.float64)
    x[:2] = (np.sqrt(3.0) + np.array([1.0, -1.0])) / 8.0
    y = np.r_[x[:2], np.full(29, 0.125), np.full(29, 0.375)]
    perm = np.r_[1, 0, np.arange(2, 60)]
    assert np.array_equal(R[np.ix_(perm, perm)], R)

    # Fixed zero-signal fit
    spec = prepare_spectral_ld(R)
    f0 = apsidal.finemap(np.zeros(60, dtype=np.float64), spec)
    rho_f0_a = _estimate_rho_overlap(x, y, spec, f0, f0)
    rho_f0_b = _estimate_rho_overlap(x[perm], y[perm], spec, f0, f0)
    assert rho_f0_a > 0.85
    assert abs(rho_f0_a - rho_f0_b) < 1e-12

    # End-to-end default coloc (0.0000 vs 0.8951 on unpatched main)
    res_a = apsidal.coloc(x, y, R)
    res_b = apsidal.coloc(x[perm], y[perm], R[np.ix_(perm, perm)])
    assert res_a.rho_overlap > 0.85
    assert abs(res_a.rho_overlap - res_b.rho_overlap) < 1e-12
    assert abs(res_a.pp_h4 - res_b.pp_h4) < 1e-12
    assert np.max(np.abs(_pp_vec(res_a) - _pp_vec(res_b))) < 1e-12

    # Distinct-eigenvalue pure SNP-swap counterexample (30 distinct 2x2 blocks, min gap > 0.02):
    # stock main jumps 0.0000 vs 0.9491 on swapping variants 0 <-> 1 while R is unchanged.
    r_vals = np.linspace(0.15, 0.75, 30)
    R_dist = _block_diag_equicorr([(2, float(rv)) for rv in r_vals])
    spec_d = prepare_spectral_ld(R_dist)
    assert float(np.min(np.diff(spec_d.lam))) > 0.02
    a1 = np.full(60, 0.25, dtype=np.float64)
    a2 = np.linspace(0.125, 0.375, 60, dtype=np.float64)
    z1_d = spec_d.U @ (np.sqrt(spec_d.lam) * a1)
    z2_d = spec_d.U @ (np.sqrt(spec_d.lam) * a2)
    assert np.array_equal(R_dist[np.ix_(perm, perm)], R_dist)
    cd_a = apsidal.coloc(z1_d, z2_d, R_dist)
    cd_b = apsidal.coloc(z1_d[perm], z2_d[perm], R_dist)
    assert cd_a.rho_overlap > 0.90
    assert abs(cd_a.rho_overlap - cd_b.rho_overlap) < 1e-12


def test_coloc_norm_guard_invariant_under_fixed_eigenbasis_rotation():
    """Rotating the stored eigenbasis U_block -> U_block @ Q on a degenerate eigenspace
    while holding z1, z2, and fits strictly fixed must leave _estimate_rho_overlap invariant."""
    p = 60
    R = _equicorr(p, 0.4)  # 59-dimensional degenerate eigenspace at lam = 0.6
    spec = prepare_spectral_ld(R)
    f0 = _null_fit(p, sigma2=1.0, s_mismatch=0.0, tau2_inf=0.0)
    u1_w = np.full(p, 0.25, dtype=np.float64)
    u2_w = 0.25 * (0.6 + 0.8 * np.where(np.arange(p) % 2 == 0, 1.0, -1.0))
    z1 = spec.U @ (np.sqrt(spec.lam) * u1_w)
    z2 = spec.U @ (np.sqrt(spec.lam) * u2_w)

    rho_ref = _estimate_rho_overlap(z1, z2, spec, f0, f0)
    assert 0.40 < rho_ref < 0.85

    rng = np.random.default_rng(20260801)
    deg_idx = np.flatnonzero(np.abs(spec.lam - 0.6) < 1e-9)
    assert deg_idx.size == 59
    for _ in range(12):
        G = rng.normal(size=(59, 59))
        Q, R_qr = np.linalg.qr(G)
        Q = Q * np.sign(np.where(np.diag(R_qr) == 0.0, 1.0, np.diag(R_qr)))
        U_rot = spec.U.copy()
        U_rot[:, deg_idx] = spec.U[:, deg_idx] @ Q
        spec_rot = SpectralLD(
            R=spec.R,
            U=U_rot,
            U2=U_rot * U_rot,
            lam=spec.lam,
            is_isolated=spec.is_isolated,
            lam_min_raw=spec.lam_min_raw,
            m_eff=spec.m_eff,
            rank_pos=spec.rank_pos,
            p=spec.p,
        )
        rho_r = _estimate_rho_overlap(z1, z2, spec_rot, f0, f0)
        assert abs(rho_r - rho_ref) < 1e-12


def test_coloc_norm_guard_invariant_under_allele_recoding_and_orthogonal_rotation():
    """On I_60, constant z=ones(60), joint alternating sign flips, and O(60) rotations must match
    across coloc, coloc_batch, and coloc_multi."""
    p = 60
    R = np.eye(p, dtype=np.float64)
    z_const = np.ones(p, dtype=np.float64)
    signs = np.where(np.arange(p) % 2 == 0, 1.0, -1.0)
    z_flip = z_const * signs

    rng = np.random.default_rng(20261222)
    Q, _ = np.linalg.qr(rng.normal(size=(p, p)))
    z_rot = Q @ z_const

    # Single coloc
    r_c = apsidal.coloc(z_const, z_const, R)
    r_f = apsidal.coloc(z_flip, z_flip, R)
    r_q = apsidal.coloc(z_rot, z_rot, R)
    assert r_c.rho_overlap > 0.90
    assert abs(r_c.rho_overlap - r_f.rho_overlap) < 1e-12
    assert abs(r_c.rho_overlap - r_q.rho_overlap) < 1e-12
    assert np.max(np.abs(_pp_vec(r_c) - _pp_vec(r_f))) < 1e-12

    # coloc_batch
    batch = apsidal.coloc_batch([
        {"z1": z_const, "z2": z_const, "R": R},
        {"z1": z_flip, "z2": z_flip, "R": R},
        {"z1": z_rot, "z2": z_rot, "R": R},
    ])["results"]
    assert abs(batch[0].rho_overlap - batch[1].rho_overlap) < 1e-12
    assert abs(batch[0].rho_overlap - batch[2].rho_overlap) < 1e-12

    # coloc_multi
    m_c = apsidal.coloc_multi(np.vstack([z_const, z_const]), R)
    m_f = apsidal.coloc_multi(np.vstack([z_flip, z_flip]), R)
    m_q = apsidal.coloc_multi(np.vstack([z_rot, z_rot]), R)
    assert abs(float(m_c["rho_matrix"][0][1]) - float(m_f["rho_matrix"][0][1])) < 1e-12
    assert abs(float(m_c["rho_matrix"][0][1]) - float(m_q["rho_matrix"][0][1])) < 1e-12
    assert abs(float(m_c["rho_matrix"][0][1]) - r_c.rho_overlap) < 1e-12

    # Zero residual still returns exact 0.0 cleanly
    r_zero = apsidal.coloc(np.zeros(p), np.zeros(p), R)
    assert r_zero.rho_overlap == 0.0


def test_sparse_full_dim_subspace_eigh_trims_boundary_ties():
    """When Q0.shape[1] == n_dim in _subspace_eigh (e.g., p=70, max_rank=6, oversample=64),
    boundary tie groups must be trimmed so sparse finemap is strictly permutation- and sign-invariant."""
    R_dense = _block_diag_equicorr([(7, 0.766154)] * 10)
    p = R_dense.shape[0]
    R_csr = sp.csr_matrix(R_dense)
    rng = np.random.default_rng(7070)
    z = rng.normal(size=p)
    z[0] += 6.0

    spec1 = prepare_spectral_ld(R_csr, max_rank=6)
    assert spec1.lam.size == 0
    assert spec1.n_null_implicit == p
    assert spec1.lam_tail == pytest.approx(1.0, abs=1e-12)

    perm = rng.permutation(p)
    signs = rng.choice([-1.0, 1.0], size=p)
    R_perm = R_dense[np.ix_(perm, perm)] * np.outer(signs, signs)
    z_perm = z[perm] * signs

    f1 = apsidal.finemap(z, prepare_spectral_ld(R_csr, max_rank=6))
    f2 = apsidal.finemap(z_perm, prepare_spectral_ld(sp.csr_matrix(R_perm), max_rank=6))
    assert np.max(np.abs(f1.pip[perm] - f2.pip)) < 1e-12
    assert abs(f1.sigma2 - f2.sigma2) < 1e-12
    assert abs(f1.s_mismatch - f2.s_mismatch) < 1e-12

    # Case 2: 2 strictly larger blocks + 10 tied smaller blocks at max_rank=6 -> retains exact 2 top modes
    R_mix = _block_diag_equicorr([(9, 0.85)] * 2 + [(5, 0.70)] * 10)
    spec_mix = prepare_spectral_ld(sp.csr_matrix(R_mix), max_rank=6)
    assert spec_mix.lam.size == 2
    assert np.allclose(spec_mix.lam, 1.0 + 8.0 * 0.85, atol=1e-6)


def test_coloc_positive_implicit_tail_matches_dense_and_all_implicit():
    """Positive implicit tail (lam_tail > 0) in _estimate_rho_overlap matches dense LD across
    max_rank cutoffs {1, 58, 59, 60} and all-implicit spectra (lam.size == 0), while zero-tail
    FactoredLD skips the tail term and matches dense LD under the RMS guard."""
    p = 60
    R = _equicorr(p, 0.4)  # 1 mode at 24.6, 59 degenerate modes at 0.6 (flat tail -> kappa_tail == 1)
    R_csr = sp.csr_matrix(R)
    rng = np.random.default_rng(4242)
    L_chol = np.linalg.cholesky(R)
    e1 = L_chol @ rng.normal(size=p)
    e2 = L_chol @ (0.7 * (np.linalg.solve(L_chol, e1)) + np.sqrt(1.0 - 0.7**2) * rng.normal(size=p))
    z1 = e1 + R[:, 5] * 4.5
    z2 = e2 + R[:, 12] * 4.0

    spec_dense = prepare_spectral_ld(R)
    fit1_d = _null_fit(p, sigma2=1.1, s_mismatch=0.05, tau2_inf=0.01, a_res=0.04)
    fit2_d = _null_fit(p, sigma2=1.05, s_mismatch=0.03, tau2_inf=0.02, a_res=0.02)
    rho_dense_fixed = _estimate_rho_overlap(z1, z2, spec_dense, fit1_d, fit2_d)
    assert rho_dense_fixed > 0.50

    for mr in (1, 58, 59, 60):
        spec_thin = prepare_spectral_ld(R_csr, max_rank=mr)
        rho_thin_fixed = _estimate_rho_overlap(z1, z2, spec_thin, fit1_d, fit2_d)
        assert abs(rho_thin_fixed - rho_dense_fixed) < 1e-11, (
            f"Fixed-fit thin tail mismatch at max_rank={mr}: {rho_thin_fixed} vs {rho_dense_fixed}"
        )

    # Matched-fit null parity (exact machine-precision agreement on _estimate_rho_overlap)
    spec_thin1 = prepare_spectral_ld(R_csr, max_rank=1)
    f1_n = apsidal.finemap(e1, spec_dense)
    f2_n = apsidal.finemap(e2, spec_dense)
    rho_n_d = _estimate_rho_overlap(e1, e2, spec_dense, f1_n, f2_n)
    rho_n_t = _estimate_rho_overlap(e1, e2, spec_thin1, f1_n, f2_n)
    assert rho_n_t > 0.50
    assert abs(rho_n_t - rho_n_d) < 1e-12

    # End-to-end coloc parity on shared-sample null (stock returns 0.0 vs ~0.65)
    c_null_d = apsidal.coloc(e1, e2, spec_dense)
    c_null_t = apsidal.coloc(e1, e2, spec_thin1)
    assert c_null_t.rho_overlap > 0.50
    assert abs(c_null_t.rho_overlap - c_null_d.rho_overlap) < 1e-5
    assert np.max(np.abs(_pp_vec(c_null_t) - _pp_vec(c_null_d))) < 1e-5

    # End-to-end coloc on signal pair also recovers positive sample overlap (0.0 on unpatched main)
    c_sig_t = apsidal.coloc(z1, z2, spec_thin1)
    assert c_sig_t.rho_overlap > 0.45

    # All-implicit spectrum (lam.size == 0, n_null_implicit = p, lam_tail = 1.0) vs dense I_60
    R_id = np.eye(p, dtype=np.float64)
    z1_i = rng.normal(size=p)
    z2_i = 0.65 * z1_i + np.sqrt(1.0 - 0.65**2) * rng.normal(size=p)
    spec_id_dense = prepare_spectral_ld(R_id)
    spec_id_all_imp = SpectralLD(
        R=None,
        U=np.zeros((p, 0), dtype=np.float64),
        U2=np.zeros((p, 0), dtype=np.float64),
        lam=np.zeros(0, dtype=np.float64),
        is_isolated=np.zeros(0, dtype=bool),
        lam_min_raw=1.0,
        m_eff=float(p),
        rank_pos=p,
        p=p,
        n_null_implicit=p,
        lam_tail=1.0,
        u2_row_sum=np.zeros(p, dtype=np.float64),
        r2_diag=np.ones(p, dtype=np.float64),
        _ld_op=sp.eye(p, format="csr"),
    )
    rho_id_d = _estimate_rho_overlap(z1_i, z2_i, spec_id_dense, fit1_d, fit2_d)
    rho_id_i = _estimate_rho_overlap(z1_i, z2_i, spec_id_all_imp, fit1_d, fit2_d)
    assert rho_id_i > 0.45
    assert abs(rho_id_i - rho_id_d) < 1e-12

    # Zero-tail FactoredLD control (n_ref < p -> rank-deficient, lam_tail == 0.0)
    X = rng.normal(size=(25, p))
    X -= np.mean(X, axis=0, keepdims=True)
    X /= np.sqrt(np.mean(X * X, axis=0, keepdims=True))
    fld = FactoredLD(X)
    spec_f = prepare_spectral_ld(fld)
    assert spec_f.is_thin and spec_f.lam_tail == 0.0
    c_f = apsidal.coloc(z1_i, z2_i, spec_f)
    assert np.isfinite(c_f.rho_overlap) and np.all(np.isfinite(_pp_vec(c_f)))
    c_f_dense = apsidal.coloc(z1_i, z2_i, (X.T @ X) / float(X.shape[0]))
    assert abs(c_f.rho_overlap - c_f_dense.rho_overlap) < 1e-11


def test_coloc_nonflat_truncated_tail_satterthwaite_null_calibration():
    """Satterthwaite 1 / kappa_tail scaling calibrates effective tail df on non-flat truncated sparse tails
    (const_12x50_rank8 and ar1_10x7_rank6), matches the exact analytical nonzero James-Stein value on
    const_12x50_rank8, and applies a conservative bound on opaque LinearOperators (both lam.size == 0 and > 0)."""
    import math

    # 1. const_12x50_rank8 (12 blocks of 50 near-identical SNPs -> kappa_tail = 1 + 49*0.999^2 ~ 49.9, eff df ~ 9.02)
    R_c12 = _block_diag([_equicorr(50, 0.999)] * 12)
    spec_c12 = prepare_spectral_ld(sp.csr_matrix(R_c12), max_rank=8)
    assert spec_c12.lam.size == 0 and spec_c12.n_null_implicit == 600
    f0_600 = _null_fit(600)

    # Exact deterministic nonzero Satterthwaite verification (proves non-flat tails are NOT trivially zeroed)
    z_ones = np.ones(600, dtype=np.float64)
    rho_det = _estimate_rho_overlap(z_ones, z_ones, spec_c12, f0_600, f0_600)
    kappa_exact = 1.0 + 49.0 * (0.999 ** 2)
    df_exact = 600.0 / kappa_exact - 3.0
    a_sat = math.atanh(0.95)
    rho_expected = math.tanh(a_sat - 1.0 / (df_exact * a_sat))
    assert abs(rho_det - rho_expected) < 1e-12

    L_c12 = np.linalg.cholesky(R_c12)
    rng = np.random.default_rng(20261223)
    rhos_c12 = []
    for _ in range(40):
        z1 = L_c12 @ rng.normal(size=600)
        z2 = L_c12 @ rng.normal(size=600)
        rhos_c12.append(abs(_estimate_rho_overlap(z1, z2, spec_c12, f0_600, f0_600)))
    arr_c12 = np.array(rhos_c12)
    # Uncalibrated df=597 gives frac_nz ~ 0.90, mean|rho| ~ 0.215; Satterthwaite df ~ 9.02 gives ~0.27, ~0.07
    assert float(np.mean(arr_c12 > 0.0)) < 0.45
    assert float(np.mean(arr_c12)) < 0.11

    # 2. ar1_10x7_rank6 (10 blocks of 7 AR(1) r=0.85 SNPs truncated at max_rank=6 -> kappa_tail ~ 3.80)
    R_a10 = _block_diag([_ar1(7, 0.85)] * 10)
    spec_a10 = prepare_spectral_ld(sp.csr_matrix(R_a10), max_rank=6)
    assert spec_a10.lam.size == 0 and spec_a10.n_null_implicit == 70
    L_a10 = np.linalg.cholesky(R_a10)
    f0_70 = _null_fit(70)
    rhos_a10 = []
    for _ in range(40):
        z1 = L_a10 @ rng.normal(size=70)
        z2 = L_a10 @ rng.normal(size=70)
        rhos_a10.append(abs(_estimate_rho_overlap(z1, z2, spec_a10, f0_70, f0_70)))
    arr_a10 = np.array(rhos_a10)
    assert float(np.mean(arr_a10 > 0.0)) < 0.55
    assert float(np.mean(arr_a10)) < 0.11

    # 3. Opaque LinearOperator without exact diag(R^2): conservative bound on both lam.size == 0 and lam.size > 0
    lo_c12 = LinearOperator((600, 600), matvec=lambda v: R_c12 @ v, matmat=lambda V: R_c12 @ V, dtype=np.float64)
    spec_lo = prepare_spectral_ld(lo_c12, max_rank=8)
    assert spec_lo.lam.size == 0
    assert _estimate_rho_overlap(z_ones, z_ones, spec_lo, f0_600, f0_600) == 0.0

    R_eq = _equicorr(60, 0.4)  # lam_0 = 24.6, lam_tail = 0.6 -> conservative bound kappa = 24.6/0.6 = 41 -> sw < 3
    lo_eq = LinearOperator((60, 60), matvec=lambda v: R_eq @ v, matmat=lambda V: R_eq @ V, dtype=np.float64)
    spec_lo_eq = prepare_spectral_ld(lo_eq, max_rank=1)
    assert spec_lo_eq.lam.size == 1 and spec_lo_eq.n_null_implicit == 59
    f0_60 = _null_fit(60)
    assert _estimate_rho_overlap(np.ones(60), np.ones(60), spec_lo_eq, f0_60, f0_60) == 0.0


def test_lanczos_coloc_norm_guard_invariant_under_sign_flip():
    """On a periodic (circulant) banded sparse LD matrix with identical row sums, constant z = ones(p)
    produces constant whitened coordinates (collapsed to 0.0 by np.std on main) and must match
    joint alternating sign flips under the weighted RMS guard in _estimate_rho_overlap_lanczos."""
    p = 3000
    rows, cols, vals = [], [], []
    base = np.arange(p)
    for k in range(-2, 3):
        v = 0.2 ** abs(k)
        rows.append(base)
        cols.append((base + k) % p)
        vals.append(np.full(p, v))
    R_circ = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(p, p))
    spec_lz = prepare_spectral_ld(R_circ)
    assert spec_lz.is_lanczos
    f0 = _null_fit(p)
    z_const = np.ones(p, dtype=np.float64)
    signs = np.where(np.arange(p) % 2 == 0, 1.0, -1.0)
    R_flip = (sp.diags(signs) @ R_circ @ sp.diags(signs)).tocsr()
    spec_lz_f = prepare_spectral_ld(R_flip)
    rho_c = _estimate_rho_overlap(z_const, z_const, spec_lz, f0, f0)
    rho_f = _estimate_rho_overlap(z_const * signs, z_const * signs, spec_lz_f, f0, f0)
    assert rho_c > 0.90
    assert abs(rho_c - rho_f) < 1e-6


def test_multi_ancestry_empty_lam_guard_avoids_value_error(monkeypatch):
    """Guarding empty np.max(spec.lam) in _multi.py prevents ValueError if an all-implicit trimmed
    spectrum (lam.size == 0) is encountered (crash-avoidance guard; does not alter explicit-mode multi inference)."""
    import apsidal._multi as _multi_mod

    R_10 = _block_diag_equicorr([(7, 0.766154)] * 10)
    spec_imp = prepare_spectral_ld(sp.csr_matrix(R_10), max_rank=6)
    assert spec_imp.lam.size == 0
    rng = np.random.default_rng(20261224)
    L_10 = np.linalg.cholesky(R_10)
    g1 = rng.normal(size=70)
    g2 = 0.7 * g1 + np.sqrt(1.0 - 0.7**2) * rng.normal(size=70)
    res_c = apsidal.coloc(L_10 @ g1, L_10 @ g2, spec_imp)
    assert np.isfinite(res_c.rho_overlap) and res_c.rho_overlap > 0.30

    monkeypatch.setattr(_multi_mod, "prepare_spectral_ld", lambda *a, **kw: spec_imp)
    res_ma = apsidal.finemap_multi_ancestry([L_10 @ g1, L_10 @ g2], [R_10, R_10])
    assert res_ma.pip.shape == (70,) and np.all(np.isfinite(res_ma.pip))
