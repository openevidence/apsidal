"""Permanent v0.19.0 multi-cohort, rounded-input, patchy-LD, and invariance tests."""
from __future__ import annotations

import math
import os
import warnings
from pathlib import Path
import numpy as np
import pytest

import apsidal
from apsidal import _cohorts as C
from apsidal._cohorts import (
    CohortMatrix as MatrixCls,
    CohortMixture as MixtureCls,
    CohortPanel as PanelCls,
    coloc_cohorts as shared_fn,
    fit_cohorts as fit_fn,
)

_EXTRA_FIT_KW: dict = {}


def _ar1(p: int, rho: float = 0.7) -> np.ndarray:
    return rho ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))


def test_cohorts_zero_d_variant_produces_zero_fp_and_finite_pips():
    """(cohorts.py:440): Single d[3]=0.0 on pure null must NOT trigger 20/20 FP explosion."""
    rg = np.random.default_rng(19020)
    p = 20
    R = _ar1(p, 0.6)
    z = np.linalg.cholesky(R) @ rg.standard_normal(p)
    d = np.full(p, 100.0)
    d[3] = 0.0
    res = fit_fn([C.Same(np.arange(p), z, d, R)], p, seed=7, **_EXTRA_FIT_KW)
    assert np.all(np.isfinite(res["pip"])), "Non-finite PIP under d[3]=0.0"
    assert len(res["sets"]) == 0, f"Zero-d pure null exploded to {len(res['sets'])} false sets!"
    assert float(res["pip"][3]) == 0.0


def test_cohorts_others_small_p_strong_signal_no_limit_cycle_fps():
    """(cohorts.py:377): Others.sums() N=max(E-f@f, 1.0) must NOT explode or collapse at p=8,15,25."""
    rg = np.random.default_rng(19030)
    for p in (8, 15, 25):
        R = _ar1(p, 0.75)
        L = np.linalg.cholesky(R)
        H = (rg.standard_normal((400, p)) @ L.T > 0.0).astype(float)
        # Ensure all columns polymorphic
        for j in range(p):
            if H[:, j].max() == H[:, j].min():
                H[0, j] = 1.0 - H[0, j]
        f = np.clip(H.mean(0), 0.1, 0.9)
        R_true = np.corrcoef(H.T)
        c0 = p // 2
        z = 40.0 * R_true[:, c0] + np.linalg.cholesky(R_true + 1e-6 * np.eye(p)) @ rg.standard_normal(p)
        d = np.sqrt(2.0 * 50000.0 * f * (1.0 - f))
        res = fit_fn([C.Others(np.arange(p), z, d, PanelCls(H.T, f, np.zeros(len(H), int)))], p, seed=7, **_EXTRA_FIT_KW)
        assert len(res["sets"]) == 1, f"p={p} strong 1-cause produced {len(res['sets'])} sets (expected 1)!"
        assert c0 in res["sets"][0]["variants"], f"p={p} missed true cause {c0}"


def test_cohorts_duplicate_collinear_snp_permutation_invariance_and_outlier_rejection():
    """(cohorts.py:219): Disagreeing duplicate SNPs (|r|=1, z=[0.2, 20.0]) must be perm-invariant & 0 FP."""
    p = 20
    R = np.eye(p)
    R[0, 1] = R[1, 0] = 1.0
    rg = np.random.default_rng(19040)
    z_base = rg.standard_normal(p)
    z_a = z_base.copy(); z_a[0] = 0.2; z_a[1] = 20.0
    z_b = z_base.copy(); z_b[0] = 20.0; z_b[1] = 0.2
    d = np.full(p, 100.0)
    ra = fit_fn([C.Same(np.arange(p), z_a, d, R)], p, seed=7, **_EXTRA_FIT_KW)
    rb = fit_fn([C.Same(np.arange(p), z_b, d, R)], p, seed=7, **_EXTRA_FIT_KW)
    assert len(ra["sets"]) == 0 and len(rb["sets"]) == 0, (
        f"Disagreeing duplicate outlier caused FP sets: [0.2,20]->{len(ra['sets'])}, [20,0.2]->{len(rb['sets'])}"
    )
    assert abs(float(ra["pip"][0]) - float(rb["pip"][1])) < 0.05


def test_cohorts_others_matrix_non_psd_float16_no_crash():
    """(cohorts.py:143): float16 rounded non-PSD Matrix R must not crash with LinAlgError."""
    rg = np.random.default_rng(19051)
    p = 80
    X = rg.standard_normal((40, p))
    R = np.round(np.corrcoef(X.T), 2)
    np.fill_diagonal(R, 1.0)
    assert float(np.linalg.eigvalsh(R).min()) < -1e-2
    z = rg.standard_normal(p)
    f = np.full(p, 0.3); d = np.full(p, 100.0)
    res = fit_fn([C.Others(np.arange(p), z, d, MatrixCls(R, f, f, n=50000))], p, seed=7, **_EXTRA_FIT_KW)
    assert np.all(np.isfinite(res["pip"]))


def test_cohorts_stray_empty_and_all_extreme_no_crash():
    """(cohorts.py:68-70): stray() on empty or all-extreme-outlier inputs must not crash."""
    out_empty = C.stray(np.zeros(0), np.zeros(0))
    assert len(out_empty) == 0
    out_ext = C.stray(np.full(12, 1e8), np.full(12, 0.25))
    assert np.all(np.isfinite(out_ext))


def test_cohorts_panel_monomorphic_f0_no_nan_corruption():
    """(cohorts.py:53,94): Panel(H, f) with f[0]=0.0 must not silently corrupt R with NaNs."""
    rg = np.random.default_rng(19053)
    p = 15; H = (rg.random((p, 200)) < 0.3).astype(float)
    f = H.mean(1).copy(); f[0] = 0.0
    P = PanelCls(H, f, np.zeros(200, int))
    assert np.isfinite(P.n) and np.all(np.isfinite(P.R[1:, 1:]))


def test_cohorts_lend_zero_variance_no_zero_division():
    """(cohorts.py:83): lend() with zero predicted variance x==0 must not raise ZeroDivisionError."""
    p = 6
    f = np.full(p, 0.3); lack = np.array([False, False, False, False, False, True])
    R_deg = np.eye(p); R_deg[0, 1] = R_deg[1, 0] = 1.0
    R0_deg = np.eye(p); R0_deg[0, 5] = R0_deg[5, 0] = 0.5; R0_deg[1, 5] = R0_deg[5, 1] = -0.5
    R_out, hidden, known = C.lend(R_deg, f, lack, R0_deg, f)
    assert np.all(np.isfinite(R_out))


def test_cohorts_mixture_nan_diag_no_correlation_shrinkage():
    """(cohorts.py:126): Mixture must not dilute correlations when one Rs[g] has NaN diagonal."""
    p = 8; R1 = _ar1(p, 0.7); R2 = _ar1(p, 0.7).copy(); R2[0, :] = np.nan; R2[:, 0] = np.nan
    F = np.column_stack([np.linspace(0.15, 0.45, p), np.linspace(0.55, 0.20, p)])
    f = 0.5 * F[:, 0] + 0.5 * F[:, 1]
    mix = MixtureCls([R1, R2], F, f, [1000, 1000])
    # Exact closed-form correlation when pop-1 has R1[0,1]=0.7 and pop-2 lacks SNP 0 (NaN diag):
    v10, v11 = float(F[1, 0] * (1.0 - F[1, 0])), float(F[1, 1] * (1.0 - F[1, 1]))
    r_exact = 0.7 * float(np.sqrt(v10 / (v10 + v11)))
    assert abs(float(mix.R[0, 1]) - r_exact) < 1e-3, (
        f"Mixture shrunk R[0,1] to {mix.R[0,1]:.4f} vs exact {r_exact:.4f}!"
    )


def test_cohorts_parts_negative_and_zero_share_rejected():
    """(cohorts.py:188-190): parts() must reject negative share & finite-z with share==0."""
    with pytest.raises(ValueError):
        C.parts(np.array([-0.1, 0.5, 1.0]), np.array([1.0, 2.0, 0.5]), np.ones(3))
    with pytest.raises(ValueError):
        C.parts(np.array([0.0, 0.5, 1.0]), np.array([5.0, 2.0, 0.5]), np.ones(3))


def test_cohorts_shared_p1_and_same_size_noiseless_no_warning():
    """(cohorts.py:248,459): shared() at p=1 returns outer(real1, real2); noiseless Same has 0 warnings."""
    s1 = {"signals": [{"variants": [0], "weights": [1.0], "real": 0.99}]}
    out_sh = shared_fn(s1, s1, p=1)
    assert abs(float(out_sh[0, 0]) - 0.99 * 0.99) < 1e-6, f"shared(p=1) returned {out_sh[0,0]}"
    R = _ar1(15, 0.6); z = 10.0 * R[:, 5]; d = np.full(15, 100.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res = fit_fn([C.Same(np.arange(15), z, d, R)], 15, seed=7, **_EXTRA_FIT_KW)
        assert float(res["pip"][5]) > 0.9


def test_law_variance_exact_mc_calibration_under_patchy_overlap():
    """Exact Monte Carlo calibration (Monte Carlo calibration): original y = 1 - (1-X)*(1-v)/(1-t) achieves SE^2/var in [0.90, 1.10]
    on BOTH v <= 1 and v > 1 patchy-overlap variants (confirming law() variance calibration was a false alarm and original law() is exact!)."""
    p = 40
    R = np.eye(p)
    for b in range(0, p, 2):
        R[b, b + 1] = R[b + 1, b] = 0.95
    share = np.where(np.arange(p) % 2 == 0, 1.0, 0.25)
    u = np.sqrt(share)
    O = np.minimum.outer(share, share) / np.sqrt(np.outer(share, share))
    far = 4.0
    rg = np.random.default_rng(3)
    te = np.full(p, 0.01)
    N = C.shares(R, te)
    M = N * far * u * u[:, None]
    N = N * O
    M = M + N
    P = C.inverse(M)
    e = 1.0 / np.diag(P)
    v = ((P @ N) * P).sum(1) * e * e
    assert float(v.max()) > 1.2
    for X0 in (0.01, 0.3, 0.6, 0.9):
        y1 = np.maximum(1.0 - (1.0 - X0) * (1.0 - v) / (1.0 - te), 1e-9)
        Q = np.zeros(2); cnt = np.zeros(2)
        for _ in range(3000):
            t_ = te.copy()
            j = int(rg.integers(0, p))
            t_[j] = X0
            N0 = C.shares(R, t_) * O
            L = np.linalg.cholesky(N0)
            z = L @ rg.standard_normal(p)
            m = (z - (P @ z) * e) / np.sqrt(1.0 - te)
            q = (z[j] - float(np.sqrt(1.0 - X0)) * m[j]) ** 2
            g = int(v[j] > 1.0)
            Q[g] += q / y1[j]; cnt[g] += 1
        r0, r1 = Q[0] / cnt[0], Q[1] / cnt[1]
        assert 0.90 <= r0 <= 1.10 and 0.90 <= r1 <= 1.10, f"X0={X0}: SE^2/var v<=1:{r0:.3f}, v>1:{r1:.3f}"


def test_cohorts_rank1_p1_and_dup_p2_separation():
    """Rank-1 (p=1 and exact-dup p=2, N<2) must separate null z=0.4 from strong z=8.5."""
    r_null = fit_fn([C.Same([0], [0.4], [100.0], np.ones((1, 1)))], 1, seed=7, **_EXTRA_FIT_KW)
    r_sig  = fit_fn([C.Same([0], [8.5], [100.0], np.ones((1, 1)))], 1, seed=7, **_EXTRA_FIT_KW)
    assert float(r_null["pip"][0]) < 0.15 and len(r_null["sets"]) == 0, f"p=1 null gave pip={r_null['pip']}, sets={len(r_null['sets'])}"
    assert float(r_sig["pip"][0]) > 0.95 and len(r_sig["sets"]) == 1, f"p=1 strong z=8.5 gave pip={r_sig['pip']}, sets={len(r_sig['sets'])}"
    # Also exact duplicate p=2 (rank 1 -> N=1)!
    r2_sig = fit_fn([C.Same([0, 1], [8.5, 8.5], [100.0, 100.0], np.ones((2, 2)))], 2, seed=7, **_EXTRA_FIT_KW)
    assert float(np.sum(r2_sig["pip"])) > 0.95 and len(r2_sig["sets"]) == 1


def test_cohorts_parts_unmeasured_z_unbiased_effect_size():
    """Unmeasured z=NaN with share=0.25 and d=sqrt(2*N*f*(1-f)) must NOT bias effect by 2.0x."""
    rg = np.random.default_rng(19130)
    p = 25; R = _ar1(p, 0.85)
    f = np.full(p, 0.3); N_max = 100000.0
    share = np.ones(p); share[10] = 0.25
    d_pub = np.sqrt(2.0 * (N_max * share) * f * (1.0 - f))
    D_full = np.sqrt(2.0 * N_max * f * (1.0 - f))
    b_true = np.zeros(p); b_true[10] = 0.05
    z = (R @ (D_full * b_true)) * np.sqrt(share) + np.linalg.cholesky(R) @ rg.standard_normal(p) * 0.1
    z[10] = np.nan  # causal variant unmeasured, imputed via LD neighbors!
    res = fit_fn([C.Same(np.arange(p), z, d_pub, R, share=share)], p, seed=7, **_EXTRA_FIT_KW)
    b_est = float(res["effect"][10])
    assert abs(b_est - 0.05) < 0.012, f"Unmeasured-z share=0.25 effect biased: b_est={b_est:.4f} (true 0.0500)!"


def test_cohorts_extreme_2000sd_typo_same_recall_and_others_null():
    """Extreme +2000 SD GWAS typo must preserve 2/2 Same recall and 0/1 Others null FP."""
    rg = np.random.default_rng(19140)
    p = 30; R = _ar1(p, 0.7)
    L = np.linalg.cholesky(R)
    # (a) Same with 2 true causes [5, 22] + a +2000 SD decimal typo at SNP 14!
    z_s = 10.0 * R[:, 5] - 9.0 * R[:, 22] + L @ rg.standard_normal(p)
    z_s[14] += 2000.0
    d = np.full(p, 100.0)
    res_s = fit_fn([C.Same(np.arange(p), z_s, d, R)], p, seed=7, **_EXTRA_FIT_KW)
    assert float(res_s["pip"][5]) > 0.85 and float(res_s["pip"][22]) > 0.85, (
        f"+2000 SD typo wiped Same recall: pip[5]={res_s['pip'][5]:.3f}, pip[22]={res_s['pip'][22]:.3f}!"
    )
    assert float(res_s["pip"][14]) < 0.05, f"+2000 SD typo became causal FP: pip[14]={res_s['pip'][14]:.3f}"
    # (b) Others(Panel) pure null + +2000 SD typo at SNP 14 -> 0 false sets!
    H = (rg.standard_normal((500, p)) @ L.T > 0.0).astype(float)
    for j in range(p):
        if H[:, j].max() == H[:, j].min(): H[0, j] = 1.0 - H[0, j]
    f_h = np.clip(H.mean(0), 0.1, 0.9); R_h = np.corrcoef(H.T)
    z_o = np.linalg.cholesky(R_h + 1e-6 * np.eye(p)) @ rg.standard_normal(p)
    z_o[14] += 2000.0
    res_o = fit_fn([C.Others(np.arange(p), z_o, d, PanelCls(H.T, f_h, np.zeros(len(H), int)))], p, seed=7, **_EXTRA_FIT_KW)
    assert len(res_o["sets"]) == 0, f"+2000 SD typo on Others null produced {len(res_o['sets'])} false sets!"


def test_cohorts_exact_zero_drift_variant_cohort_and_sign_invariance():
    """Variant perm, cohort-list perm, and allele sign flip must match to literal 0.000e+00 (<1e-12)."""
    rg = np.random.default_rng(19150)
    p = 20
    R_a = _ar1(p, 0.65); R_b = _ar1(p, 0.55)
    H_b = (rg.standard_normal((400, p)) @ np.linalg.cholesky(R_b).T > 0.0).astype(float)
    for j in range(p):
        if H_b[:, j].max() == H_b[:, j].min(): H_b[0, j] = 1.0 - H_b[0, j]
    f_b = np.clip(H_b.mean(0), 0.1, 0.9); R_b_t = np.corrcoef(H_b.T)
    b_t = np.zeros(p); b_t[4] = 0.06; b_t[14] = -0.05
    d_a = np.full(p, 120.0); d_b = np.full(p, 110.0); d_c = np.full(p, 100.0)
    z_a = R_a @ (d_a * b_t) + np.linalg.cholesky(R_a) @ rg.standard_normal(p)
    z_b = R_b_t @ (d_b * b_t) + np.linalg.cholesky(R_b_t + 1e-6 * np.eye(p)) @ rg.standard_normal(p)
    z_c = R_a @ (d_c * b_t) + np.linalg.cholesky(R_a) @ rg.standard_normal(p)

    # Base run
    r0 = fit_fn([
        C.Same(np.arange(p), z_a, d_a, R_a),
        C.Others(np.arange(p), z_b, d_b, PanelCls(H_b.T, f_b, np.zeros(len(H_b), int))),
        C.Others(np.arange(p), z_c, d_c, MatrixCls(R_a, f_b, f_b, n=2000)),
    ], p, seed=17, **_EXTRA_FIT_KW)

    # (1) Variant permutation
    perm = rg.permutation(p); inv_p = np.argsort(perm)
    r_vp = fit_fn([
        C.Same(np.arange(p), z_a[perm], d_a[perm], R_a[np.ix_(perm, perm)]),
        C.Others(np.arange(p), z_b[perm], d_b[perm], PanelCls(H_b[:, perm].T, f_b[perm], np.zeros(len(H_b), int))),
        C.Others(np.arange(p), z_c[perm], d_c[perm], MatrixCls(R_a[np.ix_(perm, perm)], f_b[perm], f_b[perm], n=2000)),
    ], p, seed=17, **_EXTRA_FIT_KW)
    d_vp = float(np.max(np.abs(r0["pip"] - r_vp["pip"][inv_p])))

    # (2) Cohort-list permutation (reversed!)
    r_cp = fit_fn([
        C.Others(np.arange(p), z_c, d_c, MatrixCls(R_a, f_b, f_b, n=2000)),
        C.Others(np.arange(p), z_b, d_b, PanelCls(H_b.T, f_b, np.zeros(len(H_b), int))),
        C.Same(np.arange(p), z_a, d_a, R_a),
    ], p, seed=17, **_EXTRA_FIT_KW)
    d_cp = float(np.max(np.abs(r0["pip"] - r_cp["pip"])))

    # (3) Allele sign flip (random half of alleles!)
    fl = rg.random(p) < 0.5; sg = np.where(fl, -1.0, 1.0)
    H_f = np.where(fl[None, :], 1.0 - H_b, H_b); f_f = np.where(fl, 1.0 - f_b, f_b)
    R_af = R_a * sg[:, None] * sg[None, :]
    r_sf = fit_fn([
        C.Same(np.arange(p), z_a * sg, d_a, R_af),
        C.Others(np.arange(p), z_b * sg, d_b, PanelCls(H_f.T, f_f, np.zeros(len(H_b), int))),
        C.Others(np.arange(p), z_c * sg, d_c, MatrixCls(R_af, f_f, f_f, n=2000)),
    ], p, seed=17, **_EXTRA_FIT_KW)
    d_sf = float(np.max(np.abs(r0["pip"] - r_sf["pip"])))

    assert d_vp < 1e-12 and d_cp < 1e-12 and d_sf < 1e-12, (
        f"Invariance drift: var_perm={d_vp:.3e}, cohort_perm={d_cp:.3e}, sign_flip={d_sf:.3e}"
    )


def test_cohorts_cover_purity_and_matrix_ancestry_refusal():
    """upgrades: (1) cover(..., link=0.5) filters out unlinked |r|<0.5 SNPs from every CS (zero diffuse multi-block sets!),
    and (2) CohortMatrix refuses wrong-origin single-population LD (>10% stray allele frequencies across >100 variants)."""
    rg = np.random.default_rng(19450)
    p = 24
    B = 0.85 ** np.abs(np.subtract.outer(np.arange(12), np.arange(12)))
    R = np.block([[B, np.zeros((12, 12))], [np.zeros((12, 12)), B]])
    z = 8.0 * R[:, 4] + 7.5 * R[:, 16] + np.linalg.cholesky(R) @ rg.standard_normal(p)
    res = fit_fn([C.Same(np.arange(p), z, np.full(p, 100.0), R)], p, seed=7, **_EXTRA_FIT_KW)
    assert len(res["sets"]) >= 1
    for s in res["sets"]:
        lead = int(s["variants"][0])
        for v_i in s["variants"]:
            assert abs(float(R[lead, int(v_i)])) >= 0.5 - 1e-12, f"Diffuse CS leaked unlinked SNP {v_i} (r={R[lead, int(v_i)]:.3f})!"
    p_m = 140
    R_m = np.eye(p_m)
    g_m = np.full(p_m, 0.25)
    f_m = g_m.copy()
    f_m[:40] = 0.85
    with pytest.raises(ValueError):
        MatrixCls(R_m, f_m, g_m)


def test_cohorts_makeup_se_only_mixture_without_allele_frequencies():
    """makeup(): CohortMixture(..., f=None, d=d) recovers accurate multi-ancestry shares from SEs alone (0 allele frequencies!)."""
    rg = np.random.default_rng(19451)
    p = 120
    R1 = _ar1(p, 0.7); R2 = _ar1(p, 0.5)
    G = np.column_stack([rg.uniform(0.05, 0.45, p), rg.uniform(0.05, 0.45, p)])
    x_true = np.array([0.70, 0.30])
    N_eff = 20000.0
    share = np.where(rg.random(p) < 0.85, 1.0, rg.uniform(0.3, 0.7, p))
    V_pop = 2.0 * G * (1.0 - G)
    J_se = share * N_eff * (V_pop @ x_true)
    d = np.sqrt(J_se)
    mix = MixtureCls([R1, R2], G, None, [5000, 5000], d=d)
    assert np.max(np.abs(mix.shares - x_true)) < 0.05, f"makeup() shares {mix.shares} too far from {x_true}"
    assert np.all(np.isfinite(mix.R))


def test_cohorts_measured_in_auto_share_in_others():
    """measured_in(): Others(..., share='auto') infers per-variant sample-size shares from d = 1/SE and J.vary cleanly."""
    rg = np.random.default_rng(19452)
    p = 40
    R = _ar1(p, 0.65)
    f = rg.uniform(0.15, 0.45, p)
    share_true = np.where(np.arange(p) < 20, 0.36, 1.0)
    d_obs = np.sqrt(10000.0 * share_true * 2.0 * f * (1.0 - f))
    O_t = np.minimum.outer(share_true, share_true) / np.sqrt(np.outer(share_true, share_true))
    z = np.linalg.cholesky(R * O_t) @ rg.standard_normal(p)
    z[5] = np.nan; d_obs[5] = np.nan
    M = MatrixCls(R, f, f, n=2000)
    oth = C.Others(np.arange(p), z, d_obs, M, share="auto")
    assert oth.O is not None and float(oth.root.min()) < 0.75 and np.isfinite(oth.d[5]) and oth.d[5] > 0.0


def test_unaligned_and_strided_ffi_views_exact_parity():
    """Strided (::2) and 1-byte unaligned views produce bit-exact results across finemap, finemap_insample, finemap_qtl, and fit_cohorts."""
    rg = np.random.default_rng(19385)
    p = 20
    R_full = 0.65 ** np.abs(np.subtract.outer(np.arange(2 * p), np.arange(2 * p)))
    z_full = 6.0 * R_full[:, 6] + np.linalg.cholesky(R_full) @ rg.standard_normal(2 * p)
    X_full = rg.standard_normal((100, 2 * p))
    y_full = 1.4 * X_full[:, 6] + rg.standard_normal(100)

    def _unaligned(arr: np.ndarray) -> np.ndarray:
        ac = np.ascontiguousarray(arr)
        buf = bytearray(ac.nbytes + 16)
        buf[1 : 1 + ac.nbytes] = ac.tobytes()
        v = np.frombuffer(buf, dtype=ac.dtype, count=ac.size, offset=1).reshape(ac.shape)
        assert not v.flags["ALIGNED"]
        return v

    z_ref, R_ref = np.array(z_full[::2], copy=True), np.array(R_full[::2, ::2], copy=True)
    X_ref, y_ref = np.array(X_full[::2, ::2], copy=True), np.array(y_full[::2], copy=True)
    f0 = apsidal.finemap(z_ref, R_ref, seed=1)
    i0 = apsidal.finemap_insample(z_ref, R_ref, seed=1)
    q0 = apsidal.finemap_qtl(X_ref, y_ref, seed=1)
    c0 = apsidal.fit_cohorts([apsidal.Same(np.arange(p), z_ref, np.full(p, 100.0), R_ref)], p, seed=1)

    for z_t, R_t, X_t, y_t in (
        (z_full[::2], R_full[::2, ::2], X_full[::2, ::2], y_full[::2]),
        (_unaligned(z_ref), _unaligned(R_ref), _unaligned(X_ref), _unaligned(y_ref)),
    ):
        assert float(np.max(np.abs(apsidal.finemap(z_t, R_t, seed=1).pip - f0.pip))) == 0.0
        assert float(np.max(np.abs(apsidal.finemap_insample(z_t, R_t, seed=1).pip - i0.pip))) == 0.0
        assert float(np.max(np.abs(apsidal.finemap_qtl(X_t, y_t, seed=1).pip - q0.pip))) == 0.0
        c_t = apsidal.fit_cohorts([apsidal.Same(np.arange(p), z_t, np.full(p, 100.0), R_t)], p, seed=1)
        assert float(np.max(np.abs(c_t["pip"] - c0["pip"]))) == 0.0


def test_all_29_edge_fault_invariants():
    """Verify all edge-case faults: 0/NaN R rows, small-p panel, contradicting copies, 2-dec R, f in {0,1}/NaN,
    lacking-allele Mixture 0 vs 1, f=None CohortMatrix, d=0/NaN/constant d, shares summing to 1.0008, prior=0 coloc."""
    import types

    r = np.random.default_rng(5)
    ar = lambda p_, a_: a_ ** np.abs(np.subtract.outer(np.arange(p_), np.arange(p_)))
    draw = lambda R_: np.linalg.cholesky(R_ + 1e-9 * np.eye(len(R_))) @ r.standard_normal(len(R_))
    q = np.arange

    R = ar(10, 0.6); R[0] = R[:, 0] = 0.0
    z = draw(R); z[1:] += 12.0 * R[1:, 6]
    o = fit_fn([C.Same(q(10), z, np.full(10, 100.0), R)], 10, seed=1)
    assert len(o["sets"]) == 1 and 6 in o["sets"][0]["variants"] and o["pip"][0] < 1e-9
    R_nan = R.copy(); R_nan[0] = R_nan[:, 0] = np.nan
    a = fit_fn([C.Same(q(10), z, np.full(10, 100.0), R_nan)], 10, seed=1)
    assert np.array_equal(o["pip"], a["pip"])

    R_d = np.eye(20); R_d[0, 1] = R_d[1, 0] = 1.0; z_d = r.standard_normal(20)
    for pair in ((0.2, 20.0), (20.0, 0.2)):
        z_d[:2] = pair
        o_d = fit_fn([C.Same(q(20), z_d, np.full(20, 100.0), R_d)], 20, seed=1)
        assert not o_d["sets"] and o_d["wrong"][0][0] > 0.5 and o_d["wrong"][0][1] > 0.5

    H = (r.random((15, 200)) < 0.3).astype(float)
    J_nan = PanelCls(H, np.full(15, np.nan))
    assert np.isfinite(J_nan.R).all() and abs(J_nan.n - 200.0) < 1e-6

    d_m = np.full(300, 100.0) * np.sqrt(r.uniform(0.3, 1.0, 300)); d_m[7] = np.nan
    z_m = r.standard_normal(300); z_m[7] = np.nan
    u_m, h_m = C.measured_in(z_m, d_m, np.full(300, 0.25))
    assert np.isnan(u_m[7]) and h_m[7] > 0 and abs(np.nanmax(u_m) - 1.0) < 1e-9
    J_stub = types.SimpleNamespace(vary=np.full(4, 0.2), R=np.eye(4), n=1000.0, base=np.full(4, 0.001), misfit=np.zeros(4))
    c_dn = C.Others(q(4), [1.0, 2.0, 5.0, 1.0], [10.0, 20.0, 0.0, np.nan], J_stub)
    assert c_dn.d[2] == 0.0 and c_dn.d[3] > 0.0 and c_dn.o.tolist() == [0, 1]
    c_eq = C.Others(q(4), [2.0, np.nan, np.nan, 1.0], [10.0, np.nan, np.nan, 10.0], J_stub)
    assert np.array_equal(c_eq.d, np.full(4, 10.0))

    n_sh = np.array([[0.5004, 0.5004, 0.2]] * 2)
    assert float(C.parts(n_sh, np.ones(3), np.full(3, 10.0))[3].max()) <= 1.0

    G_a = r.uniform(0.1, 0.5, (600, 2)); G_a[0, 0] = np.nan
    V_a = 2.0 * G_a * (1.0 - G_a)
    J_a = np.nan_to_num(1e4 * V_a[:, 0] * np.where(q(600) < 120, 0.5, 1.0))
    J_a[0] = 5000.0; V_a[5] = 0.0
    x_a, n_a = C.makeup(J_a, V_a)
    assert x_a[0] > 0.98 and abs(n_a / 1e4 - 1.0) < 0.05

    b_p = r.uniform(0.05, 0.95, 300)
    G_p = np.clip(b_p[:, None] + r.normal(0.0, 0.05, (300, 3)), 0.001, 0.999)
    lack = r.random((300, 3)) < [0.1, 0.3, 0.3]
    G_p = np.where(lack, (r.random(300) < 0.4)[:, None], G_p)
    f_p = G_p @ [0.7, 0.2, 0.1]
    Rs_p = [np.where(v[:, None] | v, np.nan, np.eye(300)) for v in lack.T]
    J_p = MixtureCls(Rs_p, np.where(lack, np.nan, G_p), f_p, [1e5, 1e4, 1e4])
    assert float(np.abs(J_p.shares - [0.7, 0.2, 0.1]).max()) < 0.015 and float(J_p.misfit[J_p.known].max()) < 0.1

    R_nf = ar(120, 0.85); g_nf = r.uniform(0.05, 0.95, 120); d_nf = np.sqrt(2.0 * g_nf * (1.0 - g_nf) * 1e5)
    z_nf = 9.0 * R_nf[:, 50] + draw(R_nf)
    o_nf = fit_fn([C.Others(q(120), z_nf, d_nf, MatrixCls(R_nf, None, g_nf, 50000))], 120, seed=1)
    assert len(o_nf["sets"]) == 1 and 50 in o_nf["sets"][0]["variants"]
    assert np.isfinite(MatrixCls(np.eye(3), [0.2, np.nan, 0.4], n=1000).base).all()
    s0 = {"signals": [{"variants": [0], "weights": [1.0], "real": 1.0}]}
    assert shared_fn(s0, s0, 3, prior=[0.5, 0.5, 0.0])[0, 0] > 0.6


def test_cohorts_canonical_invariants_and_schema_parity():
    """Permanent regressions for canonical rekey, amiss dedup length, record[mass] shape, Kh sum, coloc prior=0, purity>=link, and unlinked Same."""
    rg = np.random.default_rng(19201)
    p = 20
    R = 0.6 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    # 1. Clashing duplicate + true causal signal -> 0.0 perm invariance & exact clash flags
    R_b = R.copy()
    R_b[:, 1] = R_b[:, 0]; R_b[1, :] = R_b[0, :]; R_b[0, 1] = R_b[1, 0] = 1.0
    z_b = 15.0 * R_b[:, 5] + 0.3 * rg.standard_normal(p)
    z_b[0], z_b[1] = 0.2, 20.0
    d = np.full(p, 100.0)
    c_dup = apsidal.Same(np.arange(p), z_b, d, R_b)
    assert len(c_dup.amiss) == len(c_dup.o) == 19
    assert len(c_dup.left(np.zeros(p))[0]) == 19
    o_nc = apsidal.fit_cohorts([c_dup], p, seed=1)
    assert o_nc["pip"].shape == (p,)
    o0 = apsidal.fit_cohorts([apsidal.Same(np.arange(p), z_b, d, R_b)], p, seed=1)
    assert o0["pip"][5] > 0.45 and o0["wrong"][0][0] >= 0.5 and o0["wrong"][0][1] >= 0.5
    perm = rg.permutation(p); inv = np.argsort(perm)
    op = apsidal.fit_cohorts([apsidal.Same(np.arange(p), z_b[perm], d[perm], R_b[np.ix_(perm, perm)])], p, seed=1)
    np.testing.assert_allclose(op["pip"][inv], o0["pip"], atol=0.0, rtol=0.0)

    # 2a. Non-automorphic rounded-z ties on asymmetric AR1 LD -> literal 0.000e+00 perm invariance!
    z_tied = np.array([8.0, 8.0, 5.0, 5.0, 5.0, 3.0, 3.0, 3.0, 1.0, 1.0] * 2, dtype=np.float64)
    R_asym = 0.72 ** np.abs(np.subtract.outer(np.arange(20), np.arange(20)))
    o_t0 = apsidal.fit_cohorts([apsidal.Same(np.arange(20), z_tied, d, R_asym)], 20, seed=1)
    p_t = rg.permutation(20); inv_t = np.argsort(p_t)
    o_tp = apsidal.fit_cohorts([apsidal.Same(np.arange(20), z_tied[p_t], d[p_t], R_asym[np.ix_(p_t, p_t)])], 20, seed=1)
    np.testing.assert_allclose(o_tp["pip"][inv_t], o_t0["pip"], atol=0.0, rtol=0.0)

    # 2b. Exact graph-automorphism 4-SNP block clones -> 0.000e+00 exact multiset invariance & < 0.008 MC-SE!
    blk4 = np.full((4, 4), 0.75); np.fill_diagonal(blk4, 1.0)
    R_sym = np.kron(np.eye(5), blk4)
    z_sym = np.round(np.array([5.0, 5.0, 3.0, 3.0] * 5, dtype=np.float64), 2)
    z_sym[0] = 8.0; z_sym[1] = 8.0
    o_s0 = apsidal.fit_cohorts([apsidal.Same(np.arange(20), z_sym, d, R_sym)], 20, seed=1)
    p_s = rg.permutation(20); inv_s = np.argsort(p_s)
    o_sp = apsidal.fit_cohorts([apsidal.Same(np.arange(20), z_sym[p_s], d[p_s], R_sym[np.ix_(p_s, p_s)])], 20, seed=1)
    np.testing.assert_allclose(np.sort(o_sp["pip"]), np.sort(o_s0["pip"]), atol=0.0, rtol=0.0)
    assert float(np.max(np.abs(o_sp["pip"][inv_s] - o_s0["pip"]))) < 0.008

    # 3. record['mass'] shape (k_t, 6) + BOTH 'held' & 'probability' + all-pairs purity >= link
    for cls in (np.zeros(20, int), (np.arange(20) % 2).astype(int)):
        k_t = int(cls.max()) + 1
        oc = apsidal.fit_cohorts([apsidal.Same(np.arange(20), 11.0 * R[:, 5], d, R)], 20, classes=cls, seed=1)
        assert oc["record"]["mass"].shape == (k_t, 6)
        assert len(oc["sets"]) >= 1
        for s in oc["sets"]:
            assert "held" in s and "probability" in s and float(s["held"]) == float(s["probability"])
            assert float(s["purity"]) >= 0.5 - 1e-12
    o1 = apsidal.fit_cohorts([apsidal.Same(np.array([0]), np.array([8.5]), np.array([100.0]), np.array([[1.0]]))], 1, seed=1)
    assert o1["record"]["mass"].shape == (1, 6) and isinstance(o1["record"]["classes"], np.ndarray)
    assert len(o1["sets"]) == 1 and "held" in o1["sets"][0] and "probability" in o1["sets"][0]

    # 4. Unlinked R = I_10, z = [8.5, 0..0] recovers causal signal (pip[0] > 0.9, 1 CS)!
    z_i = np.zeros(10); z_i[0] = 8.5
    oi = apsidal.fit_cohorts([apsidal.Same(np.arange(10), z_i, np.full(10, 100.0), np.eye(10))], 10, seed=1)
    assert oi["pip"][0] > 0.9 and len(oi["sets"]) == 1

    # 5. coloc_cohorts with zero prior entries: zero false H4 & zero NaN overflow!
    s1 = {"signals": [{"variants": [0, 2], "weights": [0.9999, 0.0001], "real": 0.99}]}
    s2 = {"signals": [{"variants": [1, 2], "weights": [0.9999, 0.0001], "real": 0.99}]}
    h4_z = apsidal.coloc_cohorts(s1, s2, 3, prior=[0.5, 0.5, 0.0])
    assert float(h4_z[0, 0]) == 0.0
    s3 = {"signals": [{"variants": [0, 2], "weights": [0.1, 0.9], "real": 0.99}]}
    h4_o = apsidal.coloc_cohorts(s3, s3, 3, odds=1e9, prior=[0.5, 0.5, 0.0])
    assert np.all(np.isfinite(h4_o)) and float(h4_o[0, 0]) <= 0.9901

    # 6. Kh.sum() == 1.0 under saturated own < p!
    from apsidal import _insample as _ins
    z_k = np.zeros(40); z_k[:3] = 12.0; z_k[35:] = 12.0
    v_k = np.array([4.0, 16.0, 64.0])
    res_k = _ins._sample_core(
        np.eye(40), z_k, 200.0, np.full((3, 40), -np.log(120.0)), v_k,
        np.log(np.full(4, 0.25)), True, np.ones(40),
        burn=40, keep=80, most=80, cap=15, seats=10, seed=1, own=35, sets_link=0.5,
    )
    assert abs(float(np.sum(res_k["K"])) - 1.0) < 1e-6

    # 7. Continuous Wilson CohortMatrix refusal (smooth across p=50, 100, 101; zero step jump at 100->101!)
    for p_cm in (50, 100, 101):
        f_bad = np.full(p_cm, 0.25); f_bad[: int(0.4 * p_cm)] = 0.85
        with pytest.raises(ValueError, match="Wilson lower bound"):
            apsidal.CohortMatrix(np.eye(p_cm), f_bad, np.full(p_cm, 0.25), 2000)

    # 8. rounds[*]["noise"] unpermuted to caller cohort order!
    z1 = 8.0 * R[:, 5] + 0.5 * (np.linalg.cholesky(R) @ rg.standard_normal(p))
    z2 = 5.0 * R[:, 14] + 1.5 * (np.linalg.cholesky(R) @ rg.standard_normal(p))
    c1 = apsidal.Same(np.arange(p), z1, np.full(p, 100.0), R)
    c2 = apsidal.Same(np.arange(p), z2, np.full(p, 150.0), R)
    o12 = apsidal.fit_cohorts([c1, c2], p, seed=1)
    o21 = apsidal.fit_cohorts([c2, c1], p, seed=1)
    assert o12["rounds"][-1]["noise"] == o21["rounds"][-1]["noise"][::-1]


def test_r3_alone_precision_smooth_ident_coloc_and_neardup():
    """Verify exact diag(R^-1) alone precision, zero-cliff smooth LD identifiability, coloc_cohorts edge cases, and asymmetric near-dup invariance."""
    from apsidal import _insample as _ins
    from apsidal import _cohorts as _coh

    # 1. _CohortDirections.alone == diag(R^-1) exactly & 0/100 spurious null outlier candidates at rho=0.95!
    p100 = 100
    R95 = 0.95 ** np.abs(np.subtract.outer(np.arange(p100), np.arange(p100)))
    D95 = _ins._CohortDirections(R95)
    R95_inv_diag = np.diag(np.linalg.inv(R95))[D95.order[: D95.N]]
    np.testing.assert_allclose(D95.alone, R95_inv_diag, rtol=1e-10, atol=1e-10)
    rg = np.random.default_rng(19301)
    zn = np.linalg.cholesky(R95) @ rg.standard_normal(p100)
    c95 = apsidal.Same(np.arange(p100), zn, np.full(p100, 100.0), R95)
    c95.sums(np.zeros(p100), np.zeros((p100, 0)))
    assert len(c95.odd) == 0, f"Expected 0 spurious null outliers at rho=0.95, got {len(c95.odd)}"

    # 2. Smooth zero-cliff causal recovery across r = 0.00, 0.199, 0.201, 0.50 & disjoint O[0,1]=0!
    for r_val in (0.0, 0.199, 0.201, 0.50):
        Rr = np.eye(10, dtype=np.float64); Rr[0, 1] = Rr[1, 0] = r_val
        zr = 8.5 * Rr[:, 0]
        or_ = apsidal.fit_cohorts([apsidal.Same(np.arange(10), zr, np.full(10, 100.0), Rr)], 10, seed=1)
        assert or_["pip"][0] > 0.95 and len(or_["sets"]) == 1 and or_["wrong"][0][0] < 0.05
    # Disjoint sample overlap (O[0,1]=0 -> zero z correlation despite R[0,1]=0.8)!
    R8 = np.eye(10, dtype=np.float64); R8[0, 1] = R8[1, 0] = 0.8
    share_disj = np.zeros((2, 10), dtype=np.float64); share_disj[0, 0] = 0.5; share_disj[1, 1:] = 0.5
    z_disj = np.zeros(10, dtype=np.float64); z_disj[0] = 8.5
    c_disj = apsidal.Same(np.arange(10), z_disj, np.full(10, 100.0), R8, share=share_disj)
    o_disj = apsidal.fit_cohorts([c_disj], 10, seed=1)
    assert o_disj["pip"][0] > 0.95 and o_disj["wrong"][0][0] < 0.05
    # Single-variant typo contradicting correlated neighbor is still caught cleanly!
    R5 = np.eye(10, dtype=np.float64); R5[0, 1] = R5[1, 0] = 0.5
    z_typ = np.zeros(10, dtype=np.float64); z_typ[0] = 8.5
    o_typ = apsidal.fit_cohorts([apsidal.Same(np.arange(10), z_typ, np.full(10, 100.0), R5)], 10, seed=1)
    assert o_typ["wrong"][0][0] > 0.9 and len(o_typ["sets"]) == 0

    # 3. coloc_cohorts(): single-nonzero prior=[1,0,0] -> outer(*real), & odds=1e305 zero RuntimeWarnings!
    s1 = {"signals": [{"variants": [0], "weights": [1.0], "real": 0.99}]}
    h4_one = apsidal.coloc_cohorts(s1, s1, 3, prior=[1.0, 0.0, 0.0])
    np.testing.assert_allclose(h4_one, np.array([[0.99 * 0.99]]), atol=1e-12)
    h4_big = apsidal.coloc_cohorts(s1, s1, 3, odds=1e305, prior=[1e-10, 0.5, 0.5])
    assert np.all(np.isfinite(h4_big)) and float(h4_big[0, 0]) <= 0.99 * 0.99 + 1e-12

    # 4. Asymmetric near-duplicate tied-(|z|, d) exact 0.0 permutation invariance!
    R_nd = 0.5 ** np.abs(np.subtract.outer(np.arange(10), np.arange(10)))
    R_nd[0, 1] = R_nd[1, 0] = 0.9999995
    R_nd[0, 2] = R_nd[2, 0] = 0.52
    R_nd[1, 2] = R_nd[2, 1] = 0.48
    z_nd = 8.0 * R_nd[:, 0]; z_nd[1] = z_nd[0]
    d_nd = np.full(10, 100.0)
    o_a = apsidal.fit_cohorts([apsidal.Same(np.arange(10), z_nd, d_nd, R_nd)], 10, seed=1)
    sw = np.arange(10); sw[0], sw[1] = 1, 0
    o_b = apsidal.fit_cohorts([apsidal.Same(np.arange(10), z_nd[sw], d_nd[sw], R_nd[np.ix_(sw, sw)])], 10, seed=1)
    np.testing.assert_allclose(o_b["pip"][sw], o_a["pip"], atol=0.0, rtol=0.0)


def test_r5_design_review_bug_fixes():
    """Lock all design-review reproduced bugs: p>cap own<p, total==0 Kh, Others f=None & scalar share, coloc_cohorts prior==0 & odds=inf, CohortPanel lend, CohortMixture people==0 & mismatch guard, law() continuity, and data-independent +2000 SD typo."""
    from apsidal import _cohorts as _C, _insample as _I

    # 1. C++ p=800 > cap=576 with own=790 < p (error columns retained in core, zero NaN) & total==0 Kh guard
    p8 = 800
    R8 = 0.6 ** np.abs(np.subtract.outer(np.arange(p8), np.arange(p8)))
    z8 = np.zeros(p8); z8[5] = 7.0; z8[795] = 15.0
    lw8 = np.zeros((2, p8)); lw8[:, 790:] = -1e300; lw8[1, 795] = -5.0
    r_p8 = _I._sample_core(R8, z8, 500.0, lw8, np.array([1.0, 4.0]), np.log([0.5, 0.25, 0.15, 0.10]), True, None, own=790, backend="auto")
    assert np.all(np.isfinite(r_p8["pq"])) and np.all(np.isfinite(r_p8["K"])) and abs(float(r_p8["K"].sum()) - 1.0) < 1e-6

    # 2. Others.__init__: f=None must NOT distort O via constant vary=0.1; scalar share=0.5 must be honored!
    R20 = 0.7 ** np.abs(np.subtract.outer(np.arange(20), np.arange(20)))
    J_nof = apsidal.CohortMatrix(R20, f=None, n=1000)
    d_var = np.linspace(50.0, 200.0, 20)
    o_nof = apsidal.Others(np.arange(20), 6.0 * R20[:, 5], d_var, J_nof)
    assert o_nof.O is None, f"Expected O is None when J.f is None, got min={o_nof.O.min()}"
    o_sc = apsidal.Others(np.arange(20), 6.0 * R20[:, 5], d_var, J_nof, share=0.5)
    np.testing.assert_allclose(o_sc.root, np.full(20, np.sqrt(0.5)), atol=1e-12)

    # 3. coloc_cohorts: zero-prior variant weight excluded from y AND odds=inf zero warnings!
    s_c = {"signals": [{"variants": [0, 1], "weights": [0.5, 0.5], "real": 1.0}]}
    h4_z0 = apsidal.coloc_cohorts(s_c, s_c, 3, odds=1.0, prior=[0.0, 0.5, 0.5])
    np.testing.assert_allclose(h4_z0, np.array([[1.0]]), atol=1e-12)
    h4_inf = apsidal.coloc_cohorts(s_c, s_c, 3, odds=float("inf"), prior=[0.0, 0.5, 0.5])
    np.testing.assert_allclose(h4_inf, np.array([[1.0]]), atol=1e-12)

    # 4. CohortPanel lend updates f/vary/base; CohortMixture handles people==0 without NaN & enforces Wilson mismatch guard!
    rg = np.random.default_rng(7)
    H10 = (rg.random((10, 40)) < 0.3).astype(float); H10[9] = 0.0
    f10 = np.full(10, 0.3); f10[9] = np.nan
    lender = (0.7 ** np.abs(np.subtract.outer(np.arange(10), np.arange(10))), np.full(10, 0.3))
    cp = apsidal.CohortPanel(H10, f10, lender=lender)
    assert np.isfinite(cp.f[9]) and abs(float(cp.f[9]) - 0.3) < 1e-12 and bool(cp.known[9])
    G2 = np.column_stack([np.full(10, 0.2), np.full(10, 0.8)])
    cm_z = apsidal.CohortMixture([R20[:10, :10], R20[:10, :10]], G2, np.full(10, 0.2), people=[500.0, 0.0])
    assert np.isfinite(cm_z.n) and abs(float(cm_z.n) - 1000.0) < 1e-6
    with pytest.raises(ValueError, match="incompatible with drift"):
        apsidal.CohortMixture([R20, R20], np.column_stack([np.full(20, 0.1), np.full(20, 0.15)]), np.full(20, 0.9), people=[500.0, 500.0])

    # 5. law() exact continuity between O=None and O=ones(p,p)!
    z_nz = 5.0 * R20[:, 3]
    a1, w1, t1 = _C.law(R20, z_nz, np.full(20, 0.01), np.zeros(20), 1.0, None, None, 6, u=np.ones(20), O=None)
    a2, w2, t2 = _C.law(R20, z_nz, np.full(20, 0.01), np.zeros(20), 1.0, None, None, 6, u=np.ones(20), O=np.ones((20, 20)))
    assert a1 == a2
    np.testing.assert_allclose(t1, t2, atol=1e-12)


def test_cohorts_core_cut_typo_clash_and_tie_invariants():
    """Lock core/out own>cap+seats guard, 100x moderate+extreme typo balance, per-variant clash_rough, and tie-break parity."""
    from apsidal import _insample as _I

    # 1. C++ own=0/1 at p=600 (no SIGABRT / UBSan nullptr-1) & own=120, n_err=140, cap=128 vs 512 exact parity!
    p = 600
    R = np.eye(p, dtype=np.float64)
    z = np.zeros(p, dtype=np.float64); z[0] = 6.0; z[599] = 10.0
    lw = np.full((2, p), -5.0, dtype=np.float64)
    lpk = np.log([0.5, 0.25, 0.15, 0.10])
    for own_v in (0, 1):
        res = _I._sample_core(R, z, 500.0, lw, np.array([1.0, 4.0]), lpk, True, None, own=own_v, backend="auto")
        assert np.all(np.isfinite(res["pq"])) and np.all(np.isfinite(res["K"]))
    p2, own2 = 260, 120
    R2 = 0.6 ** np.abs(np.subtract.outer(np.arange(p2), np.arange(p2)))
    z2 = np.zeros(p2); z2[10] = 7.0; z2[200] = 12.0
    lw2 = np.zeros((2, p2)); lw2[:, own2:] = -6.0
    r_128 = _I._sample_core(R2, z2, 500.0, lw2, np.array([1.0, 4.0]), lpk, True, None, cap=128, own=own2, seed=1, backend="auto")
    r_512 = _I._sample_core(R2, z2, 500.0, lw2, np.array([1.0, 4.0]), lpk, True, None, cap=512, own=own2, seed=1, backend="auto")
    np.testing.assert_allclose(r_128["pq"], r_512["pq"], atol=0.0, rtol=0.0)

    # 2. 100x data-independent error scale: catches noisy moderate +8.5 SD typo (0 false CS) AND +2000 SD 2-sig+typo (2/2 causals)!
    p30 = 30
    R5 = 0.5 ** np.abs(np.subtract.outer(np.arange(p30), np.arange(p30)))
    L5 = np.linalg.cholesky(R5)
    z_m = L5 @ np.random.default_rng(21).standard_normal(p30); z_m[15] += 8.5
    om = apsidal.fit_cohorts([apsidal.Same(np.arange(p30), z_m, np.full(p30, 100.0), R5)], p30, seed=1)
    assert len(om["sets"]) == 0 and om["wrong"][0][15] > 0.90
    for rho in (0.5, 0.8):
        Rr = rho ** np.abs(np.subtract.outer(np.arange(p30), np.arange(p30)))
        Lr = np.linalg.cholesky(Rr)
        zc = 9.0 * Rr[:, 5] - 8.5 * Rr[:, 24] + Lr @ np.random.default_rng(19402).standard_normal(p30)
        zc[15] = 2000.0
        oc = apsidal.fit_cohorts([apsidal.Same(np.arange(p30), zc, np.full(p30, 100.0), Rr)], p30, seed=1)
        assert len(oc["sets"]) == 2 and oc["pip"][5] >= 0.99 and oc["pip"][24] >= 0.99 and oc["wrong"][0][15] > 0.99

    # 3. Per-variant clash_rough (no multi-clash bleed + rank-1 p=2 clash), exact tied swap parity, and dead Same.least removed!
    R20 = np.eye(20); R20[0, 1] = R20[1, 0] = 1.0; R20[10, 11] = R20[11, 10] = 1.0
    z20 = np.zeros(20); z20[0], z20[1] = 0.2, 0.6; z20[10], z20[11] = 0.0, 20.0
    o20 = apsidal.fit_cohorts([apsidal.Same(np.arange(20), z20, np.full(20, 100.0), R20)], 20, seed=1)
    assert o20["wrong"][0][0] < 0.05 and o20["wrong"][0][10] > 0.99
    or1 = apsidal.fit_cohorts([apsidal.Same([0, 1], [0.2, 20.0], [100.0, 100.0], np.ones((2, 2)))], 2, seed=1)
    assert or1["wrong"][0][0] > 0.99 and or1["wrong"][0][1] > 0.99
    Rn = np.eye(10); Rn[0, 1] = Rn[1, 0] = -1.0
    zn = np.zeros(10); zn[0], zn[1] = 5.0, -5.0; zn[5] = 8.0
    oa = apsidal.fit_cohorts([apsidal.Same(np.arange(10), zn, np.full(10, 100.0), Rn)], 10, seed=1)
    sw = np.arange(10); sw[0], sw[1] = 1, 0
    ob = apsidal.fit_cohorts([apsidal.Same(np.arange(10), zn[sw], np.full(10, 100.0), Rn[np.ix_(sw, sw)])], 10, seed=1)
    np.testing.assert_allclose(ob["pip"][sw], oa["pip"], atol=0.0, rtol=0.0)
    R10 = 0.7 ** np.abs(np.subtract.outer(np.arange(10), np.arange(10)))
    c0 = apsidal.Same(np.arange(10), 5.0 * R10[:, 0] + 6.0 * R10[:, 5], np.full(10, 100.0), R10)
    c1 = apsidal.Same(np.arange(10), -5.0 * R10[:, 0] + 2.0 * R10[:, 5], np.full(10, 100.0), R10)
    np.testing.assert_allclose(
        apsidal.fit_cohorts([c0, c1], 10, seed=1)["pip"],
        apsidal.fit_cohorts([c1, c0], 10, seed=1)["pip"],
        atol=0.0, rtol=0.0,
    )
    assert not hasattr(apsidal.Same, "least")
