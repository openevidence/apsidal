"""Comprehensive unit, contract, invariance, and parity tests for APSIDAL."""
from __future__ import annotations

import hashlib
import inspect
import json
import math

import numpy as np
import pandas as pd
import pytest

import apsidal
from apsidal import _finemap, _native, _reference, _spectral

FORBIDDEN_KNOBS = {
    "l", "max_l", "l_max", "n_effects", "max_causal", "max_causals", "k", "max_k",
    "s", "s_init", "s_mismatch", "sigma", "sigma2", "residual_variance",
    "tau", "tau2", "tau_inf", "lambda", "lambda_", "lam", "ridge", "penalty",
    "alpha", "fdr", "p1", "p2", "p12", "p0", "p3", "p4", "priors", "prior_weights",
    "min_abs_corr", "min_purity", "purity", "z_thresh", "threshold",
    "kappa", "temp", "temperature", "prior_var", "refine", "null_weight",
}


def _ar1(p: int, rho: float) -> np.ndarray:
    idx = np.arange(p)
    R = rho ** np.abs(idx[:, None] - idx[None, :])
    return 0.5 * (R + R.T)


def test_version_and_zero_tuning_knobs():
    assert apsidal.__version__ == "0.11.0"
    for fname in (
        "finemap", "finemap_batch", "finemap_multi_ancestry",
        "coloc", "coloc_batch", "coloc_multi", "link_genes",
    ):
        fn = getattr(apsidal, fname)
        assert callable(fn)
        sig = inspect.signature(fn)
        for pname, param in sig.parameters.items():
            assert param.kind not in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            )
            assert pname.lower() not in FORBIDDEN_KNOBS, f"{fname} exposes knob {pname}"


@pytest.mark.parametrize(
    "z,R",
    [
        (np.array([np.nan, 0.0]), np.eye(2)),
        (np.array([np.inf, 0.0]), np.eye(2)),
        (np.array([1.0, 2.0]), np.array([[1.0, np.nan], [np.nan, 1.0]])),
        (np.array([1.0, 2.0]), np.eye(3)),
        (np.array([1.0, 2.0]), np.ones((2, 3))),
        (np.array([]), np.zeros((0, 0))),
    ],
)
def test_invalid_inputs_raise(z, R):
    with pytest.raises(ValueError):
        apsidal.finemap(z, R)


def test_nonfinite_annotations_raise():
    R = np.eye(5)
    z = np.array([8.0, 0.0, 0.0, 0.0, 0.0])
    A = np.zeros((5, 2))
    A[0, 1] = np.nan
    with pytest.raises(ValueError):
        apsidal.finemap(z, R, annotations=A)
    with pytest.raises(ValueError):
        apsidal.finemap_batch([{"z": z, "R": R, "annotations": A}])


def test_small_extreme_and_collinear():
    r1 = apsidal.finemap(np.array([9.0]), np.array([[1.0]]), n=50_000)
    assert r1.pip.shape == (1,) and r1.pip[0] > 0.9
    json.dumps(r1.diagnostics, allow_nan=False)

    r0 = apsidal.finemap(np.array([0.0, 1e-25]), np.eye(2), n=50_000)
    assert len(r0.credible_sets) == 0 and np.all(np.isfinite(r0.pip))

    R5 = 0.5 * np.ones((5, 5)) + 0.5 * np.eye(5)
    rh = apsidal.finemap(R5[:, 0] * 180.0, R5, n=1_300_000)
    assert np.all(np.isfinite(rh.pip)) and np.all((rh.pip >= 0) & (rh.pip <= 1))

    Rc = np.eye(8)
    Rc[0, 1] = Rc[1, 0] = 1.0
    zc = np.array([12.0, 12.0, 0.1, -0.2, 0.0, 0.3, -0.1, 0.2])
    rc = apsidal.finemap(zc, Rc, n=50_000)
    assert abs(float(rc.pip[0] - rc.pip[1])) < 1e-6
    assert float(rc.pip[0] + rc.pip[1]) > 0.9


def test_no_mutation_determinism_permutation_and_sign_flip():
    rng = np.random.default_rng(123)
    p = 45
    R = _ar1(p, 0.82)
    z = 10.0 * R[:, 8] - 8.0 * R[:, 31] + np.linalg.cholesky(R) @ rng.normal(size=p)
    hz = hashlib.sha256(z.tobytes()).hexdigest()
    hR = hashlib.sha256(R.tobytes()).hexdigest()
    ra = apsidal.finemap(z, R, n=50_000)
    rb = apsidal.finemap(z, R, n=50_000)
    assert hashlib.sha256(z.tobytes()).hexdigest() == hz
    assert hashlib.sha256(R.tobytes()).hexdigest() == hR
    assert np.max(np.abs(ra.pip - rb.pip)) <= 1e-12

    perm = rng.permutation(p)
    rp = apsidal.finemap(z[perm], R[np.ix_(perm, perm)], n=50_000)
    assert np.max(np.abs(rp.pip - ra.pip[perm])) <= 1e-6
    assert len(rp.credible_sets) == len(ra.credible_sets)

    sgn = np.ones(p)
    sgn[[0, 8, 15, 31, 44]] = -1.0
    rs = apsidal.finemap(z * sgn, R * np.outer(sgn, sgn), n=50_000)
    assert np.max(np.abs(rs.pip - ra.pip)) <= 1e-6
    assert np.max(np.abs(rs.beta_mean - ra.beta_mean * sgn)) <= 1e-5


def test_degenerate_eigenspace_rank_deficient_permutation():
    """Regression test: repeated lam=0 (rank-deficient) and lam=1 (monomorphic) eigenspaces."""
    rng = np.random.default_rng(77)
    G = rng.binomial(2, 0.3, size=(25, 45)).astype(float)
    G -= G.mean(axis=0)
    sd = np.sqrt(np.maximum((G * G).sum(axis=0), 1e-12))
    R = np.eye(60)
    R[:45, :45] = (G / sd).T @ (G / sd)
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)
    # Last 15 SNPs are monomorphic/uncorrelated (eigenvalue 1 with multiplicity 15)
    z = 11.0 * R[:, 5] + rng.normal(size=60)
    ra = apsidal.finemap(z, R, n=50_000)
    perm = rng.permutation(60)
    rp = apsidal.finemap(z[perm], R[np.ix_(perm, perm)], n=50_000)
    assert len(ra.credible_sets) == len(rp.credible_sets)
    assert np.max(np.abs(rp.pip - ra.pip[perm])) <= 1e-5


def test_twin_reference_parity():
    rng = np.random.default_rng(7)
    cases = [
        ("ar1_clean", 40, 0.85, 0.0, 0.0),
        ("ar1_oos", 40, 0.85, 0.08, 0.0),
        ("ar1_inf", 40, 0.85, 0.02, 0.5),
        ("rankdef", 50, None, 0.05, 0.0),
        ("indef", 30, "indef", 0.1, 0.1),
    ]
    for label, p, rho, s, t2 in cases:
        if rho == "indef":
            A = rng.normal(size=(15, p))
            R = np.corrcoef(A, rowvar=False)
            R[0, 1] = R[1, 0] = 0.99
            R[1, 2] = R[2, 1] = 0.99
            R[0, 2] = R[2, 0] = -0.8
        elif rho is None:
            A = rng.normal(size=(20, p))
            R = np.corrcoef(A, rowvar=False)
        else:
            R = _ar1(p, rho)
        z = 9.0 * R[:, 5] - 6.5 * R[:, 18] + rng.normal(size=p)
        ref = _reference.reference_finemap_fixed_noise(z, R, sigma2=1.0, s=s, tau2=t2)
        spec = _spectral.prepare_spectral_ld(R)
        uz = spec.U.T @ z
        lp = np.full(p, -math.log(p))
        lo = math.log(1.0 + spec.m_eff)
        fast = _finemap._run_ibss_fit(
            spec, uz, lp, lp, 1.0, s, t2,
            lo, 0.5, p, max_phase2=80, lock_noise_phase1=True, lock_noise_phase2=True,
        )
        assert len(fast["alphas"]) == ref["n_components"], label
        if fast["alphas"]:
            qa = np.array([_spectral.sigmoid(lm - lo) for lm in fast["lbfs"]])[:, None]
            Af = np.stack(fast["alphas"])
            Mf = np.stack(fast["mus"])
            pip_f = 1.0 - np.prod(1.0 - qa * Af, axis=0)
            beta_f = np.sum(qa * Af * Mf, axis=0)
        else:
            pip_f = np.zeros(p)
            beta_f = np.zeros(p)
        assert np.max(np.abs(ref["pip"] - pip_f)) < 1e-11, label
        assert np.max(np.abs(ref["beta_mean"] - beta_f)) < 1e-10, label


def test_native_cpp_bit_identity_if_built():
    if not _native.native_available():
        pytest.skip("Optional C++20 accelerator not built")
    rng = np.random.default_rng(11)
    a = rng.uniform(0.1, 10.0, 200)
    z2 = rng.exponential(2.0, 200)
    lp = np.full(200, -math.log(200))
    vg = np.geomspace(1e-4, 1e3, 25)
    assert np.array_equal(_native.ser_grid(a, z2, lp, vg, 0.0, 1), _native.ser_grid(a, z2, lp, vg, 0.0, 4))

    p = 120
    m11 = rng.uniform(1.1, 20.0, p)
    m22 = rng.uniform(1.1, 20.0, p)
    s1 = rng.normal(size=p)
    s2 = rng.normal(size=p)
    lp1 = np.full(p, -math.log(p))
    A12 = rng.uniform(-0.01, 0.01, (p, p))
    idx = np.arange(p, dtype=np.int64)
    r1 = _native.coloc_h3_rows(m11, m22, s1, s2, lp1, lp1, A12, idx, idx, 5.0, 1)
    r8 = _native.coloc_h3_rows(m11, m22, s1, s2, lp1, lp1, A12, idx, idx, 5.0, 8)
    assert np.array_equal(r1, r8)

    from apsidal._finemap import _SER_U13, _SER_U25
    c_ser = rng.normal(0.0, 2.5, 200)
    c_ser[20] = 12.0 * a[20]
    ss1 = _native.ser_step(a, c_ser, lp, _SER_U25, _SER_U13, 1)
    ss4 = _native.ser_step(a, c_ser, lp, _SER_U25, _SER_U13, 4)
    assert ss1 is not None and ss4 is not None
    assert all(np.array_equal(ss1[i], ss4[i]) for i in range(4))
    assert ss1[4] == ss4[4] and ss1[5] == ss4[5]

    import scipy.sparse as sp
    R_sp = sp.diags([np.full(199, 0.5), np.ones(200), np.full(199, 0.5)], [-1, 0, 1], format="csr", dtype=np.float64)
    T1 = np.ascontiguousarray(rng.standard_normal((200, 16)))
    T0 = np.ascontiguousarray(rng.standard_normal((200, 16)))
    o1 = np.empty_like(T1)
    o4 = np.empty_like(T1)
    assert _native.csr_cheb_step(R_sp.data, R_sp.indices.astype(np.int32), R_sp.indptr.astype(np.int32), T1, T0, 0.6, -1.1, -0.2, o1, 1)
    assert _native.csr_cheb_step(R_sp.data, R_sp.indices.astype(np.int32), R_sp.indptr.astype(np.int32), T1, T0, 0.6, -1.1, -0.2, o4, 4)
    assert np.array_equal(o1, o4)
    assert _native.validate_dense_ld(np.eye(30, dtype=np.float64)) == 0


def test_allele_flip_recovery_and_pure_null():
    rng = np.random.default_rng(5)
    p = 80
    R = _ar1(p, 0.88)
    L = np.linalg.cholesky(R)
    z_null = L @ rng.normal(size=p)
    rn = apsidal.finemap(z_null, R, n=50_000)
    assert len(rn.credible_sets) == 0

    z = 14.0 * R[:, 30] + L @ rng.normal(size=p)
    z[31] = -z[31]  # flip strongest LD tag (r = 0.88)
    rf = apsidal.finemap(z, R, n=50_000)
    assert any(30 in cs["indices"] for cs in rf.credible_sets)
    assert rf.flip_prob[31] > 0.5


def test_unbounded_rank_exceeds_ten_non_identity_ld():
    """Verify recovery of >10 causal variants on genuine correlated LD (not exact identity)."""
    rng = np.random.default_rng(17)
    p = 500
    R = _ar1(p, 0.8)
    L = np.linalg.cholesky(R)
    causals = list(range(15, 495, 40))  # 12 well-separated signals in correlated AR(1) LD
    z = L @ rng.normal(size=p)
    for c in causals:
        z += 10.0 * R[:, c]
    res = apsidal.finemap(z, R, n=100_000)
    assert len(res.credible_sets) >= 12
    assert all(any(c in cs["indices"] for cs in res.credible_sets) for c in causals)


def test_repeated_positive_eigenvalue_blocks_not_pooled():
    """Regression: identical 2x2 LD blocks must not pool positive eigenvalues in robust init."""
    rng = np.random.default_rng(23)
    p = 120
    R = np.zeros((p, p))
    for b in range(60):
        R[2 * b : 2 * b + 2, 2 * b : 2 * b + 2] = [[1.0, 0.6], [0.6, 1.0]]
    L = np.linalg.cholesky(R)
    causals = list(range(0, 120, 10))
    z = L @ rng.normal(size=p)
    for c in causals:
        z += 10.0 * R[:, c]
    res = apsidal.finemap(z, R, n=100_000)
    assert len(res.credible_sets) == 12


def test_multi_ancestry_annotations_and_all_false_mask():
    rng = np.random.default_rng(51)
    R = np.eye(30)
    R[0, 1] = R[1, 0] = 1.0
    z1 = np.zeros(30); z1[0] = z1[1] = 10.0
    z2 = np.zeros(30); z2[0] = z2[1] = 10.0
    with pytest.raises(ValueError):
        apsidal.finemap_multi_ancestry([z1, z2], [R, R], annotations=np.full((30, 2), np.nan))
    A = np.zeros((30, 1)); A[0, 0] = 5.0
    ra = apsidal.finemap_multi_ancestry([z1, z2], [R, R], annotations=A)
    assert ra.pip[0] > ra.pip[1] + 0.2
    rm1 = apsidal.finemap_multi_ancestry([z1], [R], masks=[np.zeros(30, bool)])
    assert rm1.pip.shape == (30,) and np.all(rm1.pip == 0.0) and len(rm1.credible_sets) == 0


def test_runtime_controls_validated_and_forwarded():
    rng = np.random.default_rng(61)
    R = _ar1(30, 0.8)
    L = np.linalg.cholesky(R)
    z1 = 10.0 * R[:, 5] + L @ rng.normal(size=30)
    z2 = 9.0 * R[:, 5] + L @ rng.normal(size=30)
    with pytest.raises(ValueError):
        apsidal.finemap(z1, R, device="invalid")
    with pytest.raises(ValueError):
        apsidal.finemap(z1, R, backend="invalid")
    with pytest.raises(ValueError):
        apsidal.finemap(z1, R, n_threads=0)
    if _native.native_available():
        calls = {"ser": 0, "h3": 0, "ss": 0, "fis": 0}
        os_, oh_, oss_, ofis_ = _native.ser_grid, _native.coloc_h3_rows, _native.ser_step, _native.fit_spectral_is
        try:
            _native.ser_grid = lambda *a, **k: (calls.__setitem__("ser", calls["ser"] + 1) or os_(*a, **k))
            _native.coloc_h3_rows = lambda *a, **k: (calls.__setitem__("h3", calls["h3"] + 1) or oh_(*a, **k))
            _native.ser_step = lambda *a, **k: (calls.__setitem__("ss", calls["ss"] + 1) or oss_(*a, **k))
            _native.fit_spectral_is = lambda *a, **k: (calls.__setitem__("fis", calls["fis"] + 1) or ofis_(*a, **k))
            apsidal.finemap(z1, R, backend="numpy")
            apsidal.finemap_batch([{"z": z1, "R": R}], backend="numpy")
            apsidal.finemap_multi_ancestry([z1, z2], [R, R], backend="numpy")
            apsidal.coloc(z1, z2, R, rho_overlap=0.4, backend="numpy")
            apsidal.coloc_batch([{"z1": z1, "z2": z2, "R": R, "rho_overlap": 0.4}], backend="numpy")
            apsidal.coloc_multi([z1, z2], R, backend="numpy")
        finally:
            _native.ser_grid, _native.coloc_h3_rows, _native.ser_step, _native.fit_spectral_is = os_, oh_, oss_, ofis_
        assert calls == {"ser": 0, "h3": 0, "ss": 0, "fis": 0}


def test_exits_validation_and_cache_key():
    R = _ar1(15, 0.5)
    z = np.zeros(15); z[2] = 9.0
    f = apsidal.finemap(z, R)
    zn = z.copy(); zn[0] = np.nan
    with pytest.raises(ValueError):
        apsidal.coloc_batch([{"z1": z, "z2": zn, "R": R, "fit1": f, "fit2": f}])
    cr1 = apsidal.coloc(np.array([8.0]), np.array([8.0]), np.array([[1.0]]), rho_overlap=0.5)
    json.dumps(cr1.diagnostics, allow_nan=False)
    assert math.isfinite(cr1.diagnostics["lbf_h3"])
    assert apsidal.finemap_batch([{"z": z, "R": R, "annotations": np.zeros((15, 0))}])["annotation_weights"] == []
    for bad in [
        lambda: apsidal.finemap(z, R, n=float("nan")),
        lambda: apsidal.finemap(z * 1e160, R),
        lambda: apsidal.coloc(z, z, R, rho_overlap=float("nan")),
        lambda: apsidal.finemap(z, np.triu(R)),
        lambda: apsidal.finemap(z, 3.0 * R),
        lambda: apsidal.finemap_batch([{"z": z}]),
        lambda: apsidal.coloc_multi([z, z], R, n_list=[1000]),
        lambda: apsidal.link_genes(f, np.array([np.nan] + [1.0] * 14), pd.DataFrame({"gene_id": ["G1"], "gene_name": ["G1"], "tss": [1.0]})),
        lambda: apsidal.link_genes(f, np.arange(15, dtype=float), pd.DataFrame({"gene_id": ["G1"], "gene_name": ["G1"], "tss": [np.nan]})),
        lambda: apsidal.link_genes(f, np.arange(15, dtype=float), pd.DataFrame({"gene_id": ["G1"], "gene_name": ["G1"], "tss": [1.0]}), is_coding=np.zeros(3, bool)),
    ]:
        with pytest.raises(ValueError):
            bad()
    _spectral.clear_ld_cache()
    _spectral.prepare_spectral_ld(R, device="cpu")
    _spectral.prepare_spectral_ld(R, device="cuda")
    assert len(_spectral._EIGH_CACHE) == 2
    assert _spectral._EIGH_CACHE_BYTES <= _spectral._EIGH_CACHE_MAX_BYTES


def test_coloc_symmetry_overlap_and_eb_batch():
    rng = np.random.default_rng(29)
    p = 60
    R = _ar1(p, 0.8)
    L = np.linalg.cholesky(R)
    e1 = rng.normal(size=p)
    e2 = 0.5 * e1 + math.sqrt(0.75) * rng.normal(size=p)
    z1 = 12.0 * R[:, 15] + L @ e1
    z2_h4 = 11.0 * R[:, 15] + L @ e2
    z2_h3 = 11.0 * R[:, 40] + L @ e2
    c_h4 = apsidal.coloc(z1, z2_h4, R, n1=50_000, n2=50_000)
    c_h4_sw = apsidal.coloc(z2_h4, z1, R, n1=50_000, n2=50_000)
    c_h3 = apsidal.coloc(z1, z2_h3, R, n1=50_000, n2=50_000)
    assert c_h4.pp_h4 > 0.9
    assert c_h3.pp_h3 > 0.9
    assert abs(c_h4.pp_h4 - c_h4_sw.pp_h4) < 1e-2
    assert abs(sum([c_h4.pp_h0, c_h4.pp_h1, c_h4.pp_h2, c_h4.pp_h3, c_h4.pp_h4]) - 1.0) < 1e-6

    pairs_h4 = [{"z1": 12.0 * R[:, 10 + i] + L @ rng.normal(size=p), "z2": 12.0 * R[:, 10 + i] + L @ rng.normal(size=p), "R": R} for i in range(10)]
    pairs_h0 = [{"z1": L @ rng.normal(size=p), "z2": L @ rng.normal(size=p), "R": R} for _ in range(10)]
    b4 = apsidal.coloc_batch(pairs_h4)
    b0 = apsidal.coloc_batch(pairs_h0)
    assert b4["learned_priors"]["p4"] > b0["learned_priors"]["p4"] + 0.5


def test_functional_null_collapses_and_link_genes_adapters():
    rng = np.random.default_rng(41)
    p = 50
    R = _ar1(p, 0.85)
    L = np.linalg.cholesky(R)
    loci = [{"z": 12.0 * R[:, 10 + (i % 30)] + L @ rng.normal(size=p), "R": R, "annotations": rng.normal(size=(p, 4))} for i in range(8)]
    bu = apsidal.finemap_batch([{"z": x["z"], "R": x["R"]} for x in loci])
    bn = apsidal.finemap_batch(loci)
    pu = np.concatenate([r.pip for r in bu["results"]])
    pn = np.concatenate([r.pip for r in bn["results"]])
    assert float(np.corrcoef(pu, pn)[0, 1]) > 0.99
    assert float(np.max(np.abs(bn["annotation_weights"]))) < 0.2

    pos = np.arange(100_000, 100_000 + p * 1000, 1000, dtype=np.int64)
    genes = pd.DataFrame({"gene_id": ["ENSG1", "ENSG2"], "gene_name": ["SORT1", "OTHER"], "tss": [110_000, 145_000], "start": [109_000, 144_000], "end": [115_000, 149_000]})
    intaglio = pd.DataFrame({"chrom": ["chr1"], "start": [109_500], "end": [110_500], "gene_name": ["SORT1"], "p_link": [0.95]})

    class MockGRN:
        tf_names = ["CEBPA"]
        gene_names = ["SORT1", "OTHER"]
        weights = np.array([[0.9, 0.05]])

    class MockIso:
        table = pd.DataFrame({"gene": ["SORT1", "OTHER"], "log2fc": [1.2, 0.0], "log2fc_shrunk": [1.0, 0.0], "pval": [1e-6, 0.8], "padj": [1e-5, 0.9], "lfsr": [1e-5, 0.5]})

    out = apsidal.link_genes(
        bu["results"][0], pos, genes, chrom=1,
        eqtl_coloc=[{"gene_id": "ENSG1", "tissue": "liver", "pp_h4": 0.95, "snp_pp_h4": bu["results"][0].pip}],
        intaglio_links=intaglio, nomos_grn=MockGRN(), isocline_de=MockIso(),
    )
    assert out["gene_scores"][0]["gene_name"] in ("SORT1", "OTHER")
    top = max(out["gene_scores"], key=lambda x: x["posterior"])
    assert top["gene_name"] == "SORT1"
    assert sum(g["posterior"] for g in out["gene_scores"]) <= 1.0 + 1e-6


def test_cache_retains_single_oversized_entry(monkeypatch):
    """Regression: a single locus larger than _EIGH_CACHE_MAX_BYTES stays cached for reuse."""
    _spectral.clear_ld_cache()
    monkeypatch.setattr(_spectral, "_EIGH_CACHE_MAX_BYTES", 1024)
    R1 = _ar1(20, 0.5)
    R2 = _ar1(20, 0.7)
    calls = {"n": 0}
    orig_eigh = _spectral.eigh

    def spy_eigh(*args, **kwargs):
        calls["n"] += 1
        return orig_eigh(*args, **kwargs)

    monkeypatch.setattr(_spectral, "eigh", spy_eigh)
    _spectral.prepare_spectral_ld(R1, device="cpu")
    _spectral.prepare_spectral_ld(R1, device="cpu")
    assert calls["n"] == 1
    assert len(_spectral._EIGH_CACHE) == 1
    _spectral.prepare_spectral_ld(R2, device="cpu")
    assert calls["n"] == 2
    assert len(_spectral._EIGH_CACHE) == 2
    _spectral.prepare_spectral_ld(R1, device="cpu")
    assert calls["n"] == 2  # still cached for two-LD coloc(R1, R2)!
    R3 = _ar1(20, 0.3)
    _spectral.prepare_spectral_ld(R3, device="cpu")
    assert calls["n"] == 3
    assert len(_spectral._EIGH_CACHE) == 2  # oldest (R2) evicted
    _spectral.clear_ld_cache()


def test_mixed_matched_ld_recovers_isolated_causal():
    """On matched LD (s=0), a genuine causal variant on an isolated SNP is still recovered."""
    rng = np.random.default_rng(101)
    R = np.eye(50)
    R[:40, :40] = _ar1(40, 0.8)
    L = np.linalg.cholesky(R)
    z = 11.0 * R[:, 10] + 10.0 * R[:, 45] + L @ rng.normal(size=50)
    res = apsidal.finemap(z, R, n=100_000)
    assert any(10 in cs["indices"] for cs in res.credible_sets)
    assert any(45 in cs["indices"] for cs in res.credible_sets)


def test_standalone_coloc_three_vs_three_distinct():
    """Standalone coloc controls multiplicity across 3x3 = 9 distinct-causal component pairs."""
    rng = np.random.default_rng(77)
    p = 200
    R = _ar1(p, 0.85)
    L = np.linalg.cholesky(R)
    fp = 0
    for _ in range(10):
        z1 = L @ rng.normal(size=p)
        z2 = L @ rng.normal(size=p)
        for c in (20, 90, 160):
            z1 += 10.0 * R[:, c]
        for c in (25, 95, 165):
            z2 += 10.0 * R[:, c]
        if apsidal.coloc(z1, z2, R).pp_h4 > 0.5:
            fp += 1
    assert fp == 0


def test_isolated_variance_continuous_at_s_zero():
    """Regression: no cliff at s -> 0+ when sigma2 > 1 or tau2 > 0, and twin ref matches default."""
    rng = np.random.default_rng(109)
    R = np.eye(60)
    R[:50, :50] = _ar1(50, 0.8)
    L = np.linalg.cholesky(R)
    z = 11.0 * R[:, 10] + 10.0 * R[:, 55] + L @ rng.normal(size=60)
    spec = _spectral.prepare_spectral_ld(R)
    lp = np.full(60, -np.log(60))
    lo = float(np.log(1.0 + spec.m_eff))
    r0 = _finemap._run_ibss_fit(spec, spec.U.T @ z, lp, lp, 1.5, 0.0, 0.5, lo, 0.5, 60, lock_noise_phase1=True, lock_noise_phase2=True)
    re = _finemap._run_ibss_fit(spec, spec.U.T @ z, lp, lp, 1.5, 1e-12, 0.5, lo, 0.5, 60, lock_noise_phase1=True, lock_noise_phase2=True)
    assert abs(max(r0["lbfs"]) - max(re["lbfs"])) < 1e-6
    ref = _reference.reference_finemap_fixed_noise(z, R, 1.0, 0.05, 0.0)
    rf = _finemap._run_ibss_fit(spec, spec.U.T @ z, lp, lp, 1.0, 0.05, 0.0, lo, 0.5, 60, max_phase2=80, lock_noise_phase1=True, lock_noise_phase2=True)
    qa = np.array([_spectral.sigmoid(lm - lo) for lm in rf["lbfs"]])[:, None]
    pf = 1.0 - np.prod(1.0 - qa * np.stack(rf["alphas"]), axis=0)
    assert float(np.max(np.abs(ref["pip"] - pf))) < 1e-11


def test_coloc_multi_schema_and_rho_continuity_and_scale_invariance():
    rng = np.random.default_rng(202)
    p = 80
    R = _ar1(p, 0.85)
    L = np.linalg.cholesky(R)
    # 1. coloc_multi omits pure-null singletons and returns JSON-serializable schema
    za = 10.0 * R[:, 10] + L @ rng.normal(size=p)
    zb = 10.0 * R[:, 10] + L @ rng.normal(size=p)
    zn = L @ rng.normal(size=p)
    cm = apsidal.coloc_multi([za, zb, zn], R, trait_names=["A", "B", "Null"])
    assert len(cm["clusters"]) == 1
    assert cm["clusters"][0]["trait_indices"] == [0, 1]
    assert "top_snp" in cm["clusters"][0] and "snp_pp" in cm["clusters"][0] and "mean_pairwise_pp_h4" in cm["clusters"][0]
    assert isinstance(cm["pairwise_pp_h4"], list) and isinstance(cm["rho_matrix"], list)
    assert cm["diagnostics"]["n_variants"] == p
    json.dumps(cm, allow_nan=False)
    # 2. coloc(R2, rho_overlap=0.5) raises ValueError
    with pytest.raises(ValueError):
        apsidal.coloc(za, zb, R, R2=R, rho_overlap=0.5)
    # 3. Continuous across |rho| = 1e-3 on multi-signal pair
    z1 = 10.0 * R[:, 20] + 10.0 * R[:, 23] + L @ rng.normal(size=p)
    z2 = 10.0 * R[:, 20] + 10.0 * R[:, 24] + L @ rng.normal(size=p)
    c_lo = apsidal.coloc(z1, z2, R, rho_overlap=0.0009)
    c_hi = apsidal.coloc(z1, z2, R, rho_overlap=0.0011)
    assert abs(c_hi.diagnostics["lbf_h4"] - c_lo.diagnostics["lbf_h4"]) < 1.0
    # 4. Scale-invariant rho_overlap under global inflation c=1.6
    e1 = L @ rng.normal(size=p)
    e2 = 0.5 * e1 + math.sqrt(0.75) * (L @ rng.normal(size=p))
    r_1 = apsidal.coloc(e1, e2, R).rho_overlap
    r_2 = apsidal.coloc(1.6 * e1, 1.6 * e2, R).rho_overlap
    assert abs(r_1 - r_2) < 0.08
    # 5. Exact joint allele-recoding invariance of rho_overlap
    sgn = rng.choice([-1.0, 1.0], size=p)
    r_flip = apsidal.coloc(sgn * e1, sgn * e2, R * np.outer(sgn, sgn)).rho_overlap
    assert abs(r_1 - r_flip) < 1e-10


def test_rho_overlap_finite_ref_null():
    """Regression: pure null overlap=0.5 with finite n_ref=500 reference is not collapsed to 0."""
    rng = np.random.default_rng(303)
    p = 200
    R0 = _ar1(p, 0.7)
    L0 = np.linalg.cholesky(R0)
    vals = []
    for _ in range(8):
        R = np.corrcoef(rng.normal(size=(500, p)) @ L0.T, rowvar=False)
        e1 = L0 @ rng.normal(size=p)
        e2 = 0.5 * e1 + math.sqrt(0.75) * (L0 @ rng.normal(size=p))
        vals.append(apsidal.coloc(e1, e2, R).rho_overlap)
    assert float(np.mean(vals)) > 0.35


def test_rho_overlap_empty_fit_strong_oos_attenuated():
    """Regression: when both fits return L=0 on a strong OOS shared signal, rho_overlap stays low."""
    from dataclasses import replace

    rng = np.random.default_rng(7)
    p = 200
    R_ar = _ar1(p, 0.90)
    R_dr = _ar1(p, 0.40)
    L_ar = np.linalg.cholesky(R_ar)
    L_dr = np.linalg.cholesky(R_dr)
    G = rng.normal(size=(80, p)) @ L_dr.T
    Rr = np.corrcoef(G, rowvar=False)
    Rr = 0.5 * (Rr + Rr.T)
    np.fill_diagonal(Rr, 1.0)
    z1 = 22.0 * R_ar[:, 100] + L_ar @ rng.normal(size=p)
    z2 = 18.0 * R_ar[:, 100] + L_ar @ rng.normal(size=p)
    f0_1 = replace(apsidal.finemap(np.zeros(p), Rr), sigma2=12.0, s_mismatch=0.25)
    f0_2 = replace(apsidal.finemap(np.zeros(p), Rr), sigma2=10.0, s_mismatch=0.25)
    cr = apsidal.coloc(z1, z2, Rr, fit1=f0_1, fit2=f0_2)
    assert abs(cr.rho_overlap) < 0.25
    # Verify exact allele-recoding invariance on the empty-fit probe path
    sgn = rng.choice([-1.0, 1.0], size=p)
    cr_f = apsidal.coloc(sgn * z1, sgn * z2, Rr * np.outer(sgn, sgn), fit1=f0_1, fit2=f0_2)
    assert abs(cr.rho_overlap - cr_f.rho_overlap) < 1e-12
    # Pure null with same empty fits still preserves true overlap=0.5
    e1 = L_dr @ rng.normal(size=p)
    e2 = 0.5 * e1 + math.sqrt(0.75) * (L_dr @ rng.normal(size=p))
    fn1 = replace(f0_1, sigma2=1.0, s_mismatch=0.05)
    fn2 = replace(f0_2, sigma2=1.0, s_mismatch=0.05)
    assert apsidal.coloc(e1, e2, Rr, fit1=fn1, fit2=fn2).rho_overlap > 0.30


def test_coloc_unconditional_bma_clean_and_zero_prior_probe():
    """Verify _clean_for_coloc invokes _clean_z_bayesian unconditionally for p > 1 and
    the residual overlap probe is not blinded by zero prior weight on the peak."""
    from dataclasses import replace
    from apsidal import _coloc

    rng = np.random.default_rng(19)
    p = 80
    R = _ar1(p, 0.85)
    z = 12.0 * R[:, 20] + np.linalg.cholesky(R) @ rng.normal(size=p)
    assert apsidal.coloc(np.zeros(p), np.zeros(p), R).rho_overlap == 0.0

    # Spy on _clean_z_bayesian with flip_prob=0.02 (< old 0.05 gate): fails on pre-change code
    calls = {"n": 0}
    orig = _coloc._clean_z_bayesian
    def spy(*a, **k):
        calls["n"] += 1
        return orig(*a, **k)
    _coloc._clean_z_bayesian = spy
    try:
        f = apsidal.finemap(z, R)
        fp_tiny = np.zeros(p)
        fp_tiny[0] = 0.02
        f_tiny = replace(f, flip_prob=fp_tiny, outlier_prob=np.zeros(p))
        cr = apsidal.coloc(z, z, R, fit1=f_tiny, fit2=f_tiny, backend="numpy")
        assert calls["n"] == 2
        assert math.isfinite(cr.pp_h4) and cr.pp_h4 > 0.9
    finally:
        _coloc._clean_z_bayesian = orig

    # Zero prior weight on the peak must give the exact same rho_overlap as uniform prior (uniform probe)
    z_hi = 22.0 * R[:, 20] + np.linalg.cholesky(R) @ rng.normal(size=p)
    pw = np.ones(p, dtype=np.float64)
    pw[15:26] = 0.0
    pw /= np.sum(pw)
    f0_u = replace(apsidal.finemap(np.zeros(p), R), sigma2=10.0, s_mismatch=0.25)
    f0_z = replace(f0_u, prior_weights=pw)
    cr_u = apsidal.coloc(z_hi, z_hi, R, fit1=f0_u, fit2=f0_u)
    cr_z = apsidal.coloc(z_hi, z_hi, R, fit1=f0_z, fit2=f0_z)
    assert abs(cr_z.rho_overlap - cr_u.rho_overlap) < 1e-12
    assert abs(cr_z.rho_overlap) < 0.25


def test_coloc_uncapped_above_eight_components():
    """Regression (M2): coloc detects a shared causal variant even when it is the 12th weakest signal."""
    rng = np.random.default_rng(314)
    p = 600
    R = _ar1(p, 0.70)
    L = np.linalg.cholesky(R)
    locs = list(range(20, 580, 46))[:12]
    z1 = L @ rng.normal(size=p)
    for idx, c in enumerate(locs):
        amp = 16.0 - 0.6 * idx  # 12th signal is weakest (~9.4)
        z1 += amp * R[:, c]
    z2 = 12.0 * R[:, locs[11]] + L @ rng.normal(size=p)
    cr = apsidal.coloc(z1, z2, R)
    assert cr.pp_h4 > 0.9


def test_coloc_inflated_overlap_null_no_collapse():
    """Regression (B1): robust median residual scale prevents inflated overlapped null collapse."""
    rng = np.random.default_rng(808)
    p = 200
    R = _ar1(p, 0.80)
    L = np.linalg.cholesky(R)
    rhos = []
    for _ in range(15):
        e1 = 2.0 * (L @ rng.normal(size=p))
        e2 = 0.5 * e1 + math.sqrt(0.75) * 2.0 * (L @ rng.normal(size=p))
        rhos.append(apsidal.coloc(e1, e2, R).rho_overlap)
    assert float(np.mean(rhos)) > 0.35


def test_v030_isolated_twin_parity_and_recall():
    """Twin reference matches v0.2.2 isolated-variant variance; isolated causals beside null coupled blocks stay recovered."""
    import math
    from apsidal import _finemap, _reference, _spectral

    rng = np.random.default_rng(123)
    p = 40
    R = np.eye(p)
    R[:32, :32] = 0.75 ** np.abs(np.arange(32)[:, None] - np.arange(32)[None, :])
    z = rng.normal(size=p)
    z[10] += 10.0
    z[35] += 22.0
    ref = _reference.reference_finemap_fixed_noise(z, R, sigma2=1.2, s=0.05, tau2=0.1)
    spec = _spectral.prepare_spectral_ld(R)
    lp = np.full(p, -math.log(p))
    lo = math.log(1.0 + spec.m_eff)
    fast = _finemap._run_ibss_fit(
        spec, spec.U.T @ z, lp, lp, 1.2, 0.05, 0.1,
        lo, 0.5, p, max_phase2=80, lock_noise_phase1=True, lock_noise_phase2=True,
    )
    qa = np.array([_spectral.sigmoid(lm - lo) for lm in fast["lbfs"]])[:, None]
    pip_f = 1.0 - np.prod(1.0 - qa * np.stack(fast["alphas"]), axis=0)
    assert float(np.max(np.abs(ref["pip"] - pip_f))) < 1e-11

    p_cpl = 600
    Rt = 0.8 ** np.abs(np.arange(p_cpl)[:, None] - np.arange(p_cpl)[None, :])
    Lt = np.linalg.cholesky(Rt)
    hits = 0
    for sd in range(10):
        rng2 = np.random.default_rng(500 + sd)
        X = rng2.normal(size=(500, p_cpl)) @ Lt.T
        X = (X - X.mean(0)) / X.std(0)
        Rr = np.eye(p_cpl + 5)
        Rr[:p_cpl, :p_cpl] = (X.T @ X) / 500.0
        np.fill_diagonal(Rr, 1.0)
        zn = np.concatenate([Lt @ rng2.normal(size=p_cpl), rng2.normal(size=5)])
        zn[p_cpl] = 6.5
        if any(cs["indices"] == [p_cpl] for cs in apsidal.finemap(zn, Rr).credible_sets):
            hits += 1
    assert hits >= 7

    # Note: hidden-tag suppression on isolated variants is deferred to v0.4.0 (v0.2.2 behavior preserved).


def test_v030_masked_cross_ld_disjoint_twins_and_onesided_nan():
    """Masked cross-LD recovers masked causals, preserves disjoint-twin CSs, and keeps the finite side of one-sided NaNs."""
    rng = np.random.default_rng(77)
    p = 60
    R = 0.80 ** np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    L = np.linalg.cholesky(R)
    z1 = 12.0 * R[:, 25] + L @ rng.normal(size=p)
    z2 = 10.0 * R[:, 25] + L @ rng.normal(size=p)
    m1 = np.ones(p, dtype=bool); m2 = np.ones(p, dtype=bool); m2[25] = False
    r_ma = apsidal.finemap_multi_ancestry([z1, z2], [R, R], masks=[m1, m2])
    assert any(25 in cs["indices"] for cs in r_ma.credible_sets)

    Rt = np.eye(40); Rt[10, 11] = Rt[11, 10] = 0.99
    za = np.zeros(40); za[10] = 10.0
    zb = np.zeros(40); zb[11] = 10.0
    ma = np.ones(40, dtype=bool); ma[11] = False
    mb = np.ones(40, dtype=bool); mb[10] = False
    rt = apsidal.finemap_multi_ancestry([za, zb], [Rt, Rt], masks=[ma, mb])
    assert len(rt.credible_sets) >= 1 and {10, 11}.issubset(set(rt.credible_sets[0]["indices"]))

    R_nan = R.copy(); R_nan[25, 24] = np.nan
    r_nan = apsidal.finemap_multi_ancestry([z1, z2], [R, R_nan], masks=[m1, m2])
    assert abs(float(r_nan.mu[0, 25]) - float(r_ma.mu[0, 25])) < 1e-10


def test_v030_coloc_indefinite_rankdef_and_both_orders_null():
    """coloc stays finite with 0 warnings and bounded probe steps on indefinite/rank-deficient LD, and swaps symmetrically."""
    import math, warnings
    from apsidal import _coloc

    orig_ser = _coloc._ser_step
    steps = {"n": 0}
    def counted_ser(*args, **kwargs):
        steps["n"] += 1
        return orig_ser(*args, **kwargs)

    rng = np.random.default_rng(0)
    R_ind = np.eye(1000)
    R_ind[0, 1] = R_ind[1, 0] = 0.9
    R_ind[0, 2] = R_ind[2, 0] = 0.9
    R_ind[1, 2] = R_ind[2, 1] = -0.9
    z1 = rng.normal(size=1000); z1[:3] = [15.0, -14.0, 13.0]
    z2 = 0.5 * z1 + math.sqrt(0.75) * rng.normal(size=1000); z2[:3] = [15.0, -14.0, 13.0]
    _coloc._ser_step = counted_ser
    try:
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always", RuntimeWarning)
            cr = apsidal.coloc(z1, z2, R_ind)
        assert not [w for w in ws if issubclass(w.category, RuntimeWarning)]
        assert steps["n"] <= 20
        assert math.isfinite(cr.rho_overlap) and -1.0 < cr.rho_overlap < 1.0 and math.isfinite(cr.pp_h4)

        R_rd = np.eye(200); R_rd[0, 1] = R_rd[1, 0] = 1.0
        z1r = rng.normal(size=200); z1r[:2] = [10.1, -10.0]
        z2r = rng.normal(size=200); z2r[:2] = [10.1, -10.0]
        steps["n"] = 0
        with warnings.catch_warnings(record=True) as ws2:
            warnings.simplefilter("always", RuntimeWarning)
            cr2 = apsidal.coloc(z1r, z2r, R_rd)
        assert not [w for w in ws2 if issubclass(w.category, RuntimeWarning)]
        assert steps["n"] <= 20
        assert math.isfinite(cr2.rho_overlap) and math.isfinite(cr2.pp_h4)

        # Note: multi-step PSD-projected coloc probe + sampling-noise weighting deferred to v0.4.0.
    finally:
        _coloc._ser_step = orig_ser

    Ra = 0.7 ** np.abs(np.arange(80)[:, None] - np.arange(80)[None, :])
    Rb = 0.85 ** np.abs(np.arange(80)[:, None] - np.arange(80)[None, :])
    za = np.linalg.cholesky(Ra) @ rng.normal(size=80)
    zb = np.linalg.cholesky(Rb) @ rng.normal(size=80)
    c_ab = apsidal.coloc(za, zb, Ra, R2=Rb)
    c_ba = apsidal.coloc(zb, za, Rb, R2=Ra)
    assert abs(c_ab.pp_h4 - c_ba.pp_h4) < 1e-12 and abs(c_ab.pp_h0 - c_ba.pp_h0) < 1e-12
    assert abs(c_ab.pp_h1 - c_ba.pp_h2) < 1e-12 and abs(c_ab.pp_h2 - c_ba.pp_h1) < 1e-12
    assert abs(c_ab.pp_h3 - c_ba.pp_h3) < 1e-12
    assert c_ab.pp_h4 < 0.05


def test_v030_nullspace_rotation_and_permutation_invariance():
    """_gauss_mle_ll is rotation-invariant on (0, tol_null], and all entrypoints are invariant to variant permutation."""
    import pandas as pd
    from apsidal import _finemap

    lam = np.array([0.0, 0.05, 2.0])
    q = np.array([1.0, 9.0, 4.0])
    q_rot = np.array([5.0, 5.0, 4.0])
    ll1 = _finemap._gauss_mle_ll(lam, q, lam_min_raw=-0.1)[0]
    ll2 = _finemap._gauss_mle_ll(lam, q_rot, lam_min_raw=-0.1)[0]
    assert abs(ll1 - ll2) < 1e-12

    rng = np.random.default_rng(77)
    p = 60
    R = 0.80 ** np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    L = np.linalg.cholesky(R)
    z1 = 12.0 * R[:, 25] + L @ rng.normal(size=p)
    z2 = 10.0 * R[:, 25] + L @ rng.normal(size=p)
    m1 = np.ones(p, dtype=bool); m2 = np.ones(p, dtype=bool); m2[25] = False
    perm = rng.permutation(p); inv = np.argsort(perm)
    r_fm = apsidal.finemap(z1, R)
    r_fm_p = apsidal.finemap(z1[perm], R[np.ix_(perm, perm)])
    assert float(np.max(np.abs(r_fm.pip - r_fm_p.pip[inv]))) < 1e-8
    r_ma = apsidal.finemap_multi_ancestry([z1, z2], [R, R], masks=[m1, m2])
    r_ma_p = apsidal.finemap_multi_ancestry(
        [z1[perm], z2[perm]], [R[np.ix_(perm, perm)], R[np.ix_(perm, perm)]], masks=[m1[perm], m2[perm]]
    )
    assert float(np.max(np.abs(r_ma.pip - r_ma_p.pip[inv]))) < 1e-8
    cr = apsidal.coloc(z1, z2, R)
    cr_p = apsidal.coloc(z1[perm], z2[perm], R[np.ix_(perm, perm)])
    assert abs(cr.pp_h4 - cr_p.pp_h4) < 1e-8 and abs(cr.rho_overlap - cr_p.rho_overlap) < 1e-8
    pos = np.arange(10_000, 10_000 + p * 1000, 1000, dtype=np.float64)
    genes = pd.DataFrame({
        "gene_id": ["G1", "G2"], "gene_name": ["G1", "G2"],
        "tss": [35_000.0, 55_000.0], "start": [34_000.0, 54_000.0], "end": [38_000.0, 58_000.0],
    })
    lg = {g["gene_id"]: g["posterior"] for g in apsidal.link_genes(r_fm, pos, genes)["gene_scores"]}
    lg_p = {g["gene_id"]: g["posterior"] for g in apsidal.link_genes(r_fm_p, pos[perm], genes)["gene_scores"]}
    assert max(abs(lg[k] - lg_p[k]) for k in lg) < 1e-8


def test_v040_coloc_declared_priors_and_fisher_z_continuity():
    """Declared-prior coloc() kwargs reproduce defaults exactly, validate bounds, and remove p=9/10 cliff."""
    rng = np.random.default_rng(42)
    R = _ar1(100, 0.7)
    L = np.linalg.cholesky(R)
    z1 = 6.0 * R[:, 40] + L @ rng.normal(size=100)
    z2 = 6.0 * R[:, 41] + L @ rng.normal(size=100)
    c_def = apsidal.coloc(z1, z2, R)
    c_exp = apsidal.coloc(z1, z2, R, p1_per_snp=1e-4, p12_frac=0.05, v_alt1=64.0, v_alt2=64.0)
    assert abs(c_def.pp_h4 - c_exp.pp_h4) == 0.0
    c_hi = apsidal.coloc(z1, z2, R, p12_frac=0.20)
    assert c_hi.pp_h4 > c_def.pp_h4
    with pytest.raises(ValueError):
        apsidal.coloc(z1, z2, R, p1_per_snp=0.0)
    with pytest.raises(ValueError):
        apsidal.coloc(z1, z2, R, p12_frac=1.5)
    with pytest.raises(ValueError):
        apsidal.coloc(z1, z2, R, v_alt1=-1.0)
    r_vals = []
    for pp in (9, 10):
        e1 = rng.normal(size=pp)
        e2 = 0.8 * e1 + 0.6 * rng.normal(size=pp)
        r_vals.append(apsidal.coloc(e1, e2, np.eye(pp)).rho_overlap)
    assert r_vals[0] > 0.0 and abs(r_vals[1] - r_vals[0]) < 0.35


def test_v040_link_genes_tiny_tss_continuity_and_cross_element_w0():
    """link_genes has zero 1-bp cliff across TSS/gene-body boundary (fails on v0.3.0)."""
    from types import SimpleNamespace
    pip = np.array([1.0, 0.0], dtype=float)
    genes = [
        {"gene_id": "A", "start": 10_000, "end": 10_000, "tss": 10_000},
        {"gene_id": "B", "start": 25_000, "end": 26_000, "tss": 25_000},
    ]
    posts = []
    for x in (9_999.0, 10_000.0, 10_001.0):
        res = apsidal.link_genes(SimpleNamespace(pip=pip, credible_sets=[]), np.array([x, 20_000.0]), genes)
        posts.append(float(next(r["posterior"] for r in res["gene_scores"] if r["gene_id"] == "A")))
    assert abs(posts[1] - posts[0]) < 1e-3 and abs(posts[2] - posts[1]) < 1e-3
    assert float(res["diagnostics"]["posterior_sum"]) < 0.95

def test_v040_resolvent_twin_parity():
    """Stieltjes resolvent variance matches dense twin reference to <= 1e-11."""
    import math
    from apsidal import _finemap, _reference, _spectral
    rng = np.random.default_rng(7)
    p = 40
    R = np.eye(p)
    R[:32, :32] = _ar1(32, 0.75)
    z = rng.normal(size=p)
    z[10] += 10.0
    z[35] += 20.0
    sp = _spectral.prepare_spectral_ld(R)
    lp = np.full(p, -math.log(p))
    lo = math.log(1.0 + sp.m_eff)
    for ar in (0.0, 0.15, 0.5):
        ref = _reference.reference_finemap_fixed_noise(z, R, sigma2=1.4, s=0.05, tau2=0.1, a_res=ar)
        fast = _finemap._run_ibss_fit(sp, sp.U.T @ z, lp, lp, 1.4, 0.05, 0.1, lo, 0.5, p, max_phase2=80, lock_noise_phase1=True, lock_noise_phase2=True, a_res_init=ar)
        qa = np.array([_spectral.sigmoid(lm - lo) for lm in fast["lbfs"]])[:, None]
        pip_f = (1.0 - np.prod(1.0 - qa * np.stack(fast["alphas"]), axis=0)) if fast["alphas"] else np.zeros(p)
        assert float(np.max(np.abs(ref["pip"] - pip_f))) <= 1e-11


def test_v040_sparse_permutation_and_flip_invariance_above_2048():
    """Sparse adaptive path above p=2,048 is invariant to permutation and allele flips; rejects asymmetric LinearOperator."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import LinearOperator
    from apsidal import _spectral

    p = 2600
    offs = list(range(-10, 11))
    R = sp.diags([np.full(p - abs(k), 0.8 ** abs(k)) for k in offs], offs, shape=(p, p), format="csr")
    rng = np.random.default_rng(901)
    z = rng.normal(size=p)
    z += 8.0 * (R @ (np.eye(1, p, 700).ravel() - np.eye(1, p, 1500).ravel()))
    _spectral.clear_ld_cache()
    r0 = apsidal.finemap(z, R, backend="numpy")
    perm = rng.permutation(p)
    sg = rng.choice([-1.0, 1.0], size=p)
    M = (sp.diags(sg) @ R @ sp.diags(sg)).tocsr()[perm, :][:, perm].tocsr()
    _spectral.clear_ld_cache()
    rp = apsidal.finemap((z * sg)[perm], M, backend="numpy")
    back = np.empty(p, dtype=int)
    back[perm] = np.arange(p)
    cs0 = sorted(tuple(sorted(c["indices"])) for c in r0.credible_sets)
    csp = sorted(tuple(sorted(int(perm[i]) for i in c["indices"])) for c in rp.credible_sets)
    assert cs0 == csp
    assert float(np.max(np.abs(rp.pip[back] - r0.pip))) < 1e-7

    # Precomputed SpectralLD with custom max_rank works directly in finemap()
    spec = apsidal.prepare_spectral_ld(R, max_rank=48)
    assert spec.U.shape[1] == 48
    rs = apsidal.finemap(z, spec, backend="numpy")
    assert rs.pip.shape == (p,)

    # Asymmetric LinearOperator is rejected
    A = np.eye(24)
    A[0, 5] = 0.5
    A[5, 0] = -0.5
    lo = LinearOperator((24, 24), matvec=lambda v: A @ v, matmat=lambda X: A @ X)
    with pytest.raises(ValueError):
        apsidal.prepare_spectral_ld(lo)


def test_v040_p1_single_variant_lbf_enter_boundary():
    """Single-variant (p=1) path applies the shared lbf_enter=0.5 threshold across 1 < |z| < 2 (issue #2 audit)."""
    R = np.ones((1, 1))
    r_lo = apsidal.finemap(np.array([1.5]), R)
    r_hi = apsidal.finemap(np.array([1.8]), R)
    r_cs = apsidal.finemap(np.array([2.0]), R)
    assert float(r_lo.pip[0]) == 0.0 and len(r_lo.credible_sets) == 0
    assert float(r_hi.pip[0]) > 0.45 and float(r_hi.lbf[0]) > 0.5 and len(r_hi.credible_sets) == 0
    assert len(r_cs.credible_sets) == 1


def test_v040_factored_colvar_within_tol_iso_detection():
    """FactoredLD isolated-variant detection compares against exact col_var^2 (not 1.0)."""
    from apsidal import _spectral

    rng = np.random.default_rng(7)
    A = rng.standard_normal((100, 10))
    A -= A.mean(0, keepdims=True)
    Q, _ = np.linalg.qr(A)
    X = Q * np.sqrt(100.0)
    X[:, 9] = 0.02 * X[:, 8] + np.sqrt(1.0 - 0.02 ** 2) * X[:, 9]
    X[:, 8] *= np.sqrt(0.9995)
    X[:, 9] *= np.sqrt(0.9995)
    spec = _spectral.prepare_spectral_ld(apsidal.FactoredLD(X))
    assert int(np.sum(spec.is_isolated)) == 8


def test_v040_sparse_tied_blocks_determinism_and_invariance():
    """Sparse block subspace solver trims tie groups at rank cut; 0 warnings & invariant under perm/flip."""
    import warnings
    import scipy.sparse as sp
    from apsidal import _spectral

    b = sp.csr_matrix(0.9 ** np.abs(np.arange(20)[:, None] - np.arange(20)[None, :]))
    R = sp.block_diag([b] * 10, format="csr")  # p=200, 10-fold tied top eigenvalue
    p = R.shape[0]
    rng = np.random.default_rng(8001)
    z = rng.normal(size=p)
    z[40:44] += 7.0
    spec = apsidal.prepare_spectral_ld(R, max_rank=6)  # 6 cuts inside 10-fold tie group -> trimmed
    assert spec.U.shape[1] == 0 and spec.n_null_implicit == p
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        r0 = apsidal.finemap(z, spec, backend="numpy")
        perm = rng.permutation(p)
        sg = rng.choice([-1.0, 1.0], size=p)
        M = (sp.diags(sg) @ R @ sp.diags(sg)).tocsr()[perm, :][:, perm].tocsr()
        _spectral.clear_ld_cache()
        sp_p = apsidal.prepare_spectral_ld(M, max_rank=6)
        rp = apsidal.finemap((z * sg)[perm], sp_p, backend="numpy")
    back = np.empty(p, dtype=int)
    back[perm] = np.arange(p)
    assert float(np.max(np.abs(rp.pip[back] - r0.pip))) < 1e-12


def test_v040_sparse_p10000_convergence():
    """Depth-3 Block-Krylov converges to relative Ritz residual <= 1e-8 on banded p=10,000 sparse LD."""
    import scipy.sparse as sp
    from apsidal import _spectral

    p = 10_000
    offs = list(range(-10, 11))
    R = sp.diags([np.full(p - abs(k), 0.75 ** abs(k)) for k in offs], offs, shape=(p, p), format="csr")
    _spectral.clear_ld_cache()
    spec = apsidal.prepare_spectral_ld(R, max_rank=64)
    U, lam = spec.U, spec.lam
    res = float(np.max(np.linalg.norm(R @ U - U * lam[None, :], axis=0))) / max(1.0, float(np.max(np.abs(lam))))
    assert res <= 1e-8, f"p=10,000 sparse residual {res:.3e} > 1e-8"


def test_v040_state4_local_ld_mismatch_null_and_matrix_free():
    """State 4 LOO-leverage local LD-mismatch blocks false outlier promotion and matches FactoredLD."""
    from apsidal import _spectral

    rng = np.random.default_rng(202612)
    p, n_ref = 120, 60
    R_true = 0.85 ** np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    X_true = rng.standard_normal((n_ref, p)) @ np.linalg.cholesky(R_true).T
    X_ref = (X_true - X_true.mean(0, keepdims=True)) / np.maximum(X_true.std(0, keepdims=True), 1e-12)
    R_ref = (X_ref.T @ X_ref) / float(n_ref)
    z = np.linalg.cholesky(R_true) @ rng.standard_normal(p)
    z[40] += 18.0
    z[75] = -z[75]
    _spectral.clear_ld_cache()
    rd = apsidal.finemap(z, R_ref, backend="numpy")
    _spectral.clear_ld_cache()
    rf = apsidal.finemap(z, apsidal.FactoredLD(X_ref), backend="numpy")
    assert float(np.max(np.abs(rd.pip - rf.pip))) < 1e-11
    assert float(np.max(np.abs(rd.outlier_prob - rf.outlier_prob))) < 1e-11
    # Pure mismatched null with max|z| < 3.5 must not emit a high-PIP outlier singleton
    z_null = np.linalg.cholesky(R_true) @ rng.standard_normal(p)
    z_null = np.clip(z_null, -3.2, 3.2)
    z_null[25] = 0.0
    rn = apsidal.finemap(z_null, R_ref, backend="numpy")
    assert not np.any((rn.outlier_prob > 0.5) & (rn.pip > 0.5))


def test_v040_sparse_rank_stop_reason_and_memory_cap(monkeypatch):
    """Sparse/operator calls expose sparse_rank_stop_reason and sparse_rank_memory_capped; dense omits them."""
    import scipy.sparse as sp
    from apsidal import _spectral

    p = 200
    R_sp = sp.diags([np.full(p - abs(k), 0.75 ** abs(k)) for k in range(-4, 5)], list(range(-4, 5)), shape=(p, p), format="csr")
    z = np.random.default_rng(11).standard_normal(p)
    z[100] += 8.0
    rd = apsidal.finemap(z, R_sp.toarray(), backend="numpy")
    assert "sparse_rank_stop_reason" not in rd.diagnostics
    assert "sparse_rank_memory_capped" not in rd.diagnostics
    _spectral.clear_ld_cache()
    ra = apsidal.finemap(z, R_sp, backend="numpy")
    assert ra.diagnostics["sparse_rank_stop_reason"] in {"exact_rank", "flat_tail", "full_rank", "flat_spectrum", "memory_cap"}
    assert "sparse_rank_memory_capped" not in ra.diagnostics
    _spectral.clear_ld_cache()
    re_ = apsidal.finemap(z, apsidal.prepare_spectral_ld(R_sp, max_rank=32), backend="numpy")
    assert re_.diagnostics["sparse_rank_stop_reason"] == "explicit_max_rank"
    # Force tight memory budget on LinearOperator (Krylov route) so memory_cap triggers
    from scipy.sparse.linalg import aslinearoperator
    monkeypatch.setattr(_spectral, "_available_memory_bytes", lambda: 64 * 1024)
    _spectral.clear_ld_cache()
    rm = apsidal.finemap(z, aslinearoperator(R_sp), backend="numpy")
    assert rm.diagnostics["sparse_rank_stop_reason"] == "memory_cap"
    assert rm.diagnostics.get("sparse_rank_memory_capped") is True


def test_v040_size_switch_boundary_parity_and_nulls():
    """Verify exact parity and 0 null CS across _SER_NATIVE_MIN_P (4095/4096) and dense shortcut (2828/2829)."""
    import scipy.sparse as sp
    from apsidal import _spectral

    rng = np.random.default_rng(314)
    # Steep-spectrum coupled matrix across 2,828 (dense shortcut) and 2,829 (Krylov -> dense crossover): BOTH reach full_rank
    for p in (2828, 2829):
        b = sp.csr_matrix(0.9 ** np.abs(np.arange(100)[:, None] - np.arange(100)[None, :]))
        R_sp = sp.block_diag([b, sp.eye(p - 100, format="csr")], format="csr")
        z = rng.standard_normal(p) + 8.0 * R_sp[:, 50].toarray().ravel()
        _spectral.clear_ld_cache()
        ra_s = apsidal.finemap(z, R_sp, backend="numpy")
        _spectral.clear_ld_cache()
        rd_s = apsidal.finemap(z, R_sp.toarray(), backend="numpy")
        assert ra_s.diagnostics.get("sparse_rank_stop_reason") in {"full_rank", "exact_rank", "flat_tail"}
        assert float(np.max(np.abs(ra_s.pip - rd_s.pip))) < 1e-10
        # Also check coupled n_cpl = 2828 exact full_rank vs dense, and pure-null banded 0 CS on both sides
        Rb = sp.diags([np.full(p - abs(k), 0.6 ** abs(k)) for k in range(-2, 3)], list(range(-2, 3)), shape=(p, p), format="csr")
        zn = rng.standard_normal(p)
        _spectral.clear_ld_cache()
        rb_s = apsidal.finemap(zn, Rb, backend="numpy")
        assert len(rb_s.credible_sets) == 0
        if p == 2828:
            assert rb_s.diagnostics.get("sparse_rank_stop_reason") == "full_rank"
    for p in (4095, 4096):
        X = rng.standard_normal((16, p))
        X = (X - X.mean(0, keepdims=True)) / np.maximum(X.std(0, keepdims=True), 1e-12)
        z = rng.standard_normal(p)
        _spectral.clear_ld_cache()
        rn = apsidal.finemap(z, apsidal.FactoredLD(X), backend="numpy", n_threads=4)
        ra = apsidal.finemap(z, apsidal.FactoredLD(X), backend="auto", n_threads=4)
        assert float(np.max(np.abs(rn.pip - ra.pip))) < 1e-12
        assert len(rn.credible_sets) == 0


def test_v040_noise_interval_refinement_stability():
    """On a well-separated 2-signal locus, accepted fit stays finite and stable under 2*dLL<=1 noise jitter."""
    from apsidal import _spectral

    p = 100
    R = 0.7 ** np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    z = np.linalg.cholesky(R) @ np.random.default_rng(99).standard_normal(p)
    z += 8.0 * R[:, 25] - 8.0 * R[:, 75]
    r0 = apsidal.finemap(z, R, backend="numpy")
    assert len(r0.credible_sets) == 2
    assert all(np.isfinite(r0.pip)) and np.isfinite(r0.elbo)


def test_v040_coloc_empty_spectrum_spectral_ld():
    """coloc() must handle empty-spectrum SpectralLD (lam.size == 0) without crashing."""
    import scipy.sparse as sp

    b = sp.csr_matrix(0.8 ** np.abs(np.arange(5)[:, None] - np.arange(5)[None, :]))
    R_blk = sp.block_diag([b] * 20, format="csr")
    spec0 = apsidal.prepare_spectral_ld(R_blk, max_rank=10)
    assert spec0.lam.size == 0
    rng = np.random.default_rng(42)
    res = apsidal.coloc(rng.standard_normal(100), rng.standard_normal(100), spec0)
    assert np.isfinite(res.pp_h4) and 0.0 <= res.pp_h4 <= 1.0


def test_v040_dense_precopy_float32_stub():
    """validate_z_R rejects dense p >= 32,768 before calling __array__ / copying float32."""
    class _NoCopyFloat32:
        shape = (32768, 32768)
        ndim = 2
        dtype = np.float32

        def __array__(self, dtype=None, copy=None):
            raise AssertionError("Dense R was copied before _DENSE_MAX_P check!")

    with pytest.raises(ValueError, match="32768"):
        apsidal.finemap(np.zeros(32768, dtype=np.float64), _NoCopyFloat32())


def test_v040_large_p_tiny_s_preserves_ares():
    """At large p_tot, tiny s <= 2e-5 must not discard a fitted Stieltjes-derivative term a_res."""
    from apsidal import _finemap

    lam_pos = np.linspace(0.7, 5.0, 1000)
    a0_t, a1_t = 5e-6, 1.0
    lam = np.concatenate([np.zeros(10), lam_pos])
    d_t = np.concatenate([
        np.full(10, a0_t),
        a0_t + a1_t * (lam_pos + 0.2 * (4.0 * lam_pos) / ((1.0 + lam_pos) ** 2)),
    ])
    dt_t = a0_t + a1_t * (0.6 + 0.2 * (4.0 * 0.6) / (1.6 ** 2))
    _, s_hat, _, ar_hat = _finemap._estimate_noise_4(
        lam, d_t, allow_tau=False, robust_sigma=False,
        n_null_implicit=99000, q_null_implicit=dt_t * 99000, lam_tail=0.6,
    )
    assert s_hat <= 2e-5
    assert ar_hat > 0.10


def test_v040_coloc_rejects_string_prior_and_rho():
    """coloc() rejects string/bytes arguments for declared priors and rho_overlap."""
    rng = np.random.default_rng(7)
    z1, z2, I50 = rng.standard_normal(50), rng.standard_normal(50), np.eye(50)
    for bad in ({"v_alt1": "64"}, {"v_alt2": "64"}, {"p1_per_snp": "1e-4"}, {"p12_frac": "0.05"}, {"rho_overlap": "0.2"}):
        with pytest.raises((TypeError, ValueError)):
            apsidal.coloc(z1, z2, I50, **bad)


def test_v040_linear_operator_krylov_and_paired_nonempty_invariance():
    """Block-Krylov LinearOperator path (no dense shortcut) and non-empty tied blocks stay permutation/flip invariant."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import aslinearoperator
    from apsidal import _spectral

    rng = np.random.default_rng(902)
    blks = []
    for _ in range(5):
        rho = float(rng.uniform(0.7, 0.9))
        b = sp.csr_matrix(rho ** np.abs(np.arange(20)[:, None] - np.arange(20)[None, :]))
        blks.extend([b, b.copy()])
    R = sp.block_diag(blks, format="csr")
    p = R.shape[0]
    z = rng.standard_normal(p)
    z += 8.0 * R[:, 30].toarray().ravel()
    spec = apsidal.prepare_spectral_ld(aslinearoperator(R), max_rank=40)
    assert spec.lam.size > 0
    _spectral.clear_ld_cache()
    r0 = apsidal.finemap(z, spec, backend="numpy")
    for _ in range(2):
        perm = rng.permutation(p)
        sg = rng.choice([-1.0, 1.0], size=p)
        Rp = (sp.diags(sg) @ R[perm][:, perm] @ sp.diags(sg)).tocsr()
        _spectral.clear_ld_cache()
        rp = apsidal.finemap(sg * z[perm], apsidal.prepare_spectral_ld(aslinearoperator(Rp), max_rank=40), backend="numpy")
        inv = np.empty(p, dtype=int)
        inv[perm] = np.arange(p)
        assert float(np.max(np.abs(r0.pip - rp.pip[inv]))) < 1e-7


def test_v040_sparse_tied_blocks_matches_dense_and_skips_single_tie_flat():
    """Sparse default skips truncation on full dense eigh (p<=2828) and never stops on a single tie group."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import aslinearoperator
    from apsidal import _spectral

    rng = np.random.default_rng(77)
    b = sp.csr_matrix(0.8 ** np.abs(np.arange(20)[:, None] - np.arange(20)[None, :]))
    Rid = sp.block_diag([b] * 130, format='csr')
    z = rng.standard_normal(2600)
    for c in (10, 410, 1210, 2010):
        z += 8.5 * Rid[:, c].toarray().ravel()
    _spectral.clear_ld_cache()
    rs = apsidal.finemap(z, Rid, backend='numpy')
    _spectral.clear_ld_cache()
    rd = apsidal.finemap(z, Rid.toarray(), backend='numpy')
    assert rs.diagnostics.get('sparse_rank_stop_reason') == 'full_rank'
    assert float(np.max(np.abs(rs.pip - rd.pip))) < 1e-12

    # LinearOperator on 100 identical 3x3 blocks (p=300): single 100-fold tie group must NOT trigger flat_spectrum
    b3 = sp.csr_matrix(0.7 ** np.abs(np.arange(3)[:, None] - np.arange(3)[None, :]))
    R3 = sp.block_diag([b3] * 100, format='csr')
    z3 = rng.standard_normal(300) + 8.0 * R3[:, 1].toarray().ravel()
    _spectral.clear_ld_cache()
    r3 = apsidal.finemap(z3, aslinearoperator(R3), backend='numpy')
    assert r3.diagnostics.get('sparse_rank_stop_reason') != 'flat_spectrum'



def test_v041_true_ncpl_2828_2829_size_switch():
    """True coupled n_cpl == 2828 vs 2829 crosses the 64 MB dense shortcut cleanly."""
    import scipy.sparse as sp
    from apsidal import _spectral

    rng = np.random.default_rng(282829)
    for p_sz, expect_full in ((2828, True), (2829, False)):
        R_band = sp.diags(
            [np.full(p_sz - abs(k), 0.55 ** abs(k)) for k in range(-2, 3)],
            list(range(-2, 3)),
            shape=(p_sz, p_sz),
            format="lil",
        )
        blk = 0.9 ** np.abs(np.arange(80)[:, None] - np.arange(80)[None, :])
        R_band[:80, :80] = blk
        R_sp = R_band.tocsr()

        _spectral.clear_ld_cache()
        spec = _spectral.prepare_spectral_ld(R_sp)
        n_cpl = spec.p - int(np.sum(spec.is_isolated))
        assert n_cpl == p_sz, f"Expected all variants coupled: n_cpl={n_cpl} != {p_sz}"
        if expect_full:
            assert spec.rank_stop_reason == "full_rank"
            assert spec.lam.size == p_sz
        else:
            assert spec.rank_stop_reason != "full_rank" or spec.lam.size == p_sz

        z_null = rng.standard_normal(p_sz)
        r_null = apsidal.finemap(z_null, R_sp, backend="numpy")
        assert len(r_null.credible_sets) == 0

        z_sig = z_null + 8.5 * R_sp[:, 40].toarray().ravel()
        r_sp = apsidal.finemap(z_sig, R_sp, backend="numpy")
        assert any(40 in cs["indices"] for cs in r_sp.credible_sets)
        if expect_full:
            _spectral.clear_ld_cache()
            r_dn = apsidal.finemap(z_sig, R_sp.toarray(), backend="numpy")
            assert float(np.max(np.abs(r_sp.pip - r_dn.pip))) < 1e-11


def test_v041_p4000_200x_identical_blocks_crossover():
    """p = 4,000 (200x identical 20x20 blocks) reaches full_rank and matches dense to 1e-11."""
    import scipy.sparse as sp
    from apsidal import _spectral

    rng = np.random.default_rng(4000200)
    b20 = sp.csr_matrix(0.8 ** np.abs(np.arange(20)[:, None] - np.arange(20)[None, :]))
    R_sp = sp.block_diag([b20] * 200, format="csr")
    z = rng.standard_normal(4000)
    for c in (10, 1010, 2510, 3810):
        z += 8.5 * R_sp[:, c].toarray().ravel()
    _spectral.clear_ld_cache()
    r_sp = apsidal.finemap(z, R_sp, backend="numpy")
    assert r_sp.diagnostics.get("sparse_rank_stop_reason") == "full_rank"
    _spectral.clear_ld_cache()
    r_dn = apsidal.finemap(z, R_sp.toarray(), backend="numpy")
    assert float(np.max(np.abs(r_sp.pip - r_dn.pip))) < 1e-11


def test_v041_u1_bernoulli_kl_elbo_continuity():
    """_compute_exact_elbo is smooth across lbf -> 0 (no -log_prior_odds jump on dead components)."""
    import math
    from apsidal import _finemap

    lam = np.array([2.0, 1.0, 0.5], dtype=np.float64)
    q_spec = np.array([2.0, 1.0, 0.5], dtype=np.float64)
    d_vec = np.array([2.0, 1.0, 0.5], dtype=np.float64)
    log_odds = 3.86

    base_elbo = _finemap._compute_exact_elbo(lam, q_spec, d_vec, [], [], log_odds, lbfs=[])
    prev_val = None
    vals = {}
    for lbf_v in (0.0, 1e-4, 0.035, 1.0, 4.0, 20.0):
        val = _finemap._compute_exact_elbo(
            lam, q_spec, d_vec, [lbf_v], [1.0 if lbf_v > 0.0 else 0.0], log_odds, lbfs=[lbf_v]
        ) - base_elbo
        vals[lbf_v] = val
        if prev_val is not None:
            assert val >= prev_val - 1e-12
        prev_val = val

    assert abs(vals[0.0]) < 1e-15
    assert abs(vals[1e-4]) < 1e-4
    assert 0.0 <= vals[0.035] < 5e-3
    expected_strong = 20.0 - (log_odds + math.log1p(math.exp(-log_odds)))
    assert abs(vals[20.0] - expected_strong) < 1e-5


def test_v041_u2_thin_spectrum_phase1_unbiasedness():
    """Phase-1 robust noise on thin spectra is unbiased (~1.00, not 1.35) across ranks 32, 64, 256."""
    import scipy.sparse as sp
    from apsidal import _finemap, _spectral

    p = 1000
    idx = np.arange(p)
    R_ar = 0.85 ** np.abs(idx[:, None] - idx[None, :])
    L_ar = np.linalg.cholesky(R_ar)
    R_sp = sp.csc_matrix(np.where(np.abs(R_ar) > 1e-6, R_ar, 0.0))
    rng = np.random.default_rng(4242)
    z_draws = [L_ar @ rng.standard_normal(p) for _ in range(8)]

    for rk in (32, 64, 256):
        spec = _spectral.prepare_spectral_ld(R_sp, max_rank=rk)
        s2_vals = []
        for zn in z_draws:
            uz = spec.U.T @ zn
            qt = max(0.0, float(np.dot(zn, zn) - np.dot(uz, uz)))
            s2, _, _, _ = _finemap._estimate_noise_4(
                spec.lam, uz * uz, allow_tau=False, robust_sigma=True,
                is_isolated=spec.is_isolated, lam_min_raw=spec.lam_min_raw,
                n_null_implicit=spec.n_null_implicit, q_null_implicit=qt, lam_tail=spec.lam_tail,
            )
            s2_vals.append(s2)
        mean_s2 = float(np.mean(s2_vals))
        assert 0.95 <= mean_s2 <= 1.12, f"rank={rk}: biased Phase-1 sigma2={mean_s2:.4f}"


def test_v041_u3_rank_deficient_nullspace_continuity():
    """Rank-deficient matched LD exhibits zero sigma2 / s cliff across eps crossing tol_q."""
    rng = np.random.default_rng(21203)
    X = rng.standard_normal((100, 300))
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    R = (X.T @ X) / 100.0
    vals, vecs = np.linalg.eigh(R)
    pos = vals > 1e-10
    Rs = (vecs[:, pos] * np.sqrt(vals[pos])) @ vecs[:, pos].T
    b = np.zeros(300)
    b[rng.choice(300, 12, replace=False)] = rng.choice([-1.0, 1.0], 12) * 5.0
    z = Rs @ rng.standard_normal(300) + R @ b
    eps_vec = rng.standard_normal(300)

    prev = None
    for eps in (0.0, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4):
        res = apsidal.finemap(z + eps * eps_vec, R, backend="numpy")
        if prev is not None:
            assert abs(res.sigma2 - prev.sigma2) < 0.02
            assert abs(res.s_mismatch - prev.s_mismatch) < 1e-3
            assert float(np.max(np.abs(res.pip - prev.pip))) < 0.01
        prev = res


def test_v041_loo_w2_norm_factored_dense_parity():
    """LOO pred / max(1, ||w||_2^2) produces identical PIPs and flip/outlier probs on FactoredLD vs dense."""
    from apsidal import _spectral

    rng = np.random.default_rng(90909)
    X = rng.standard_normal((120, 240))
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    R_d = (X.T @ X) / 120.0
    fl = apsidal.FactoredLD(X)
    vals, vecs = np.linalg.eigh(R_d)
    pos = vals > 1e-10
    L = (vecs[:, pos] * np.sqrt(vals[pos])) @ vecs[:, pos].T
    b = np.zeros(240)
    b[[30, 150]] = [7.5, -7.0]
    z = R_d @ b + L @ rng.standard_normal(240)
    z[31] = -z[31]
    z[200] += 9.5

    _spectral.clear_ld_cache()
    r_d = apsidal.finemap(z, R_d, backend="numpy")
    _spectral.clear_ld_cache()
    r_f = apsidal.finemap(z, fl, backend="numpy")
    assert float(np.max(np.abs(r_d.pip - r_f.pip))) < 1e-10
    assert float(np.max(np.abs(r_d.flip_prob - r_f.flip_prob))) < 1e-10
    assert float(np.max(np.abs(r_d.outlier_prob - r_f.outlier_prob))) < 1e-10


def test_v041_pip_independent_of_coverage():
    """Posterior inclusion probabilities must not depend on the requested CS coverage level."""
    rng = np.random.default_rng(20261221)
    p = 80
    X = rng.standard_normal((120, p))
    X = (X - X.mean(0)) / np.maximum(X.std(0), 1e-12)
    R = (X.T @ X) / 120.0
    np.fill_diagonal(R, 1.0)
    b = np.zeros(p)
    b[10] = 6.5; b[30] = -5.8; b[55] = 7.2
    z = R @ b + rng.multivariate_normal(np.zeros(p), R)
    p95 = apsidal.finemap(z, R, coverage=0.95, backend="numpy").pip
    for cov in (0.50, 0.80, 0.99):
        pc = apsidal.finemap(z, R, coverage=cov, backend="numpy").pip
        np.testing.assert_array_equal(p95, pc)


def test_v041_fixtie_concordant_and_opposing_twins():
    # Concordant tied LD-twin flips repair without halving; allele-flip & permutation invariant.
    rng = np.random.default_rng(20261221)
    p = 60
    ix = np.arange(p)
    R = 0.7 ** np.abs(ix[:, None] - ix[None, :])
    R[:10, 10:] = 0.0
    R[10:, :10] = 0.0
    R[:10, :10] = 0.999
    np.fill_diagonal(R, 1.0)
    z = rng.multivariate_normal(np.zeros(p), R)
    z[:10] = 12.0
    z[8:10] = -12.0
    r1 = apsidal.finemap(z, R, backend="numpy")
    assert len(r1.credible_sets) == 1
    assert r1.flip_prob[8] > 0.5 and r1.flip_prob[9] > 0.5
    perm = list(range(p))
    perm[8], perm[9] = perm[9], perm[8]
    r2 = apsidal.finemap(z[perm], R[np.ix_(perm, perm)], backend="numpy")
    np.testing.assert_allclose(r1.pip[perm], r2.pip, atol=1e-12)
    sgn = np.ones(p)
    sgn[9] = -1.0
    r3 = apsidal.finemap(z * sgn, R * np.outer(sgn, sgn), backend="numpy")
    np.testing.assert_allclose(r1.pip, r3.pip, atol=1e-12)
    np.testing.assert_allclose(r1.flip_prob, r3.flip_prob, atol=1e-12)


def test_v041_u3_elbo_no_collapse_on_rounded_z():
    # Guarding s <= 2e-5 snap on q0_val > 0 keeps returned ELBO finite/calibrated on rounded rank-deficient z.
    rng = np.random.default_rng(123)
    X = rng.standard_normal((250, 1000))
    X = (X - X.mean(0)) / np.maximum(X.std(0), 1e-12)
    R = (X.T @ X) / 250.0
    z_true = X.T @ (rng.standard_normal(250) / np.sqrt(250.0)) + 8.0 * R[:, 500]
    fl = apsidal.FactoredLD(X)
    for dec in (4, 3, 2):
        r = apsidal.finemap(np.round(z_true, dec), fl, backend="numpy")
        assert np.isfinite(r.elbo) and r.elbo > 0.0, (dec, r.elbo, r.s_mismatch)

def test_v050_coloc_p2048_to_2049_continuity_and_tiled_sparse_exactness():
    """Exact tiled and sparse H3 accumulation eliminates the p=2048->2049 cliff (< 1e-6 jump)."""
    from dataclasses import replace
    from scipy.sparse import diags, eye as speye
    from apsidal._coloc import _default_locus_priors, _pair_lbfs_overlap_marginal
    from apsidal._spectral import logsumexp_1d, softmax_1d

    # 1. Exact repro of the old k_top=512 cliff at p=2048 -> 2049 (was ~0.20 -> ~0.80, now < 1e-6)
    p48_pp = p49_pp = 0.0
    for p in (2048, 2049):
        z = np.zeros(p, dtype=np.float64)
        z[:2048] = 5.0
        lp = np.full(p, -math.log(p), dtype=np.float64)
        # Direct tiled dense path
        lbf_d, _ = _pair_lbfs_overlap_marginal(
            np.eye(p), z, z, np.ones(p), np.ones(p), 64.0, 64.0, 0.005, lp, lp, backend="numpy"
        )
        pr = _default_locus_priors(p, n_pairs=1.0)
        pp_d = float(softmax_1d(np.log([pr[f"p{k}"] for k in range(5)]) + lbf_d)[4])
        # Public API sparse path (exact O(p + nnz) decomposition)
        Rs = speye(p, format="csr")
        f0 = replace(apsidal.finemap(np.zeros(p), Rs, n_threads=1), sigma2=1.0, s_mismatch=0.0)
        cr_s = apsidal.coloc(z, z, Rs, rho_overlap=0.005, fit1=f0, fit2=f0, n_threads=1)
        assert abs(pp_d - cr_s.pp_h4) < 1e-12
        if p == 2048:
            p48_pp = pp_d
        else:
            p49_pp = pp_d
    assert 0.15 < p48_pp < 0.30
    assert abs(p49_pp - p48_pp) < 1e-6

    # 2. Exact parity (< 1e-12) between tiled dense, sparse, and brute-force full p x p at p=650
    rng = np.random.default_rng(2049)
    p6 = 650
    R_sp = diags([0.6 * np.ones(p6 - 1), np.ones(p6), 0.6 * np.ones(p6 - 1)], [-1, 0, 1], format="csr")
    R_dn = R_sp.toarray()
    z1 = rng.standard_normal(p6) * 1.5
    z2 = 0.5 * z1 + math.sqrt(0.75) * rng.standard_normal(p6) * 1.5
    z1[50] = 6.0
    z2[52] = 6.0
    lp6 = np.full(p6, -math.log(p6), dtype=np.float64)
    a1 = np.ones(p6, dtype=np.float64)
    lbf_tiled, _ = _pair_lbfs_overlap_marginal(R_dn, z1, z2, a1, a1, 30.0, 30.0, 0.5, lp6, lp6, backend="numpy")
    spec_sp = apsidal._spectral.prepare_spectral_ld(R_sp)
    lbf_sparse, _ = _pair_lbfs_overlap_marginal(spec_sp, z1, z2, a1, a1, 30.0, 30.0, 0.5, lp6, lp6, backend="numpy")
    # Brute-force reference
    inv_1m = 1.0 / 0.75
    c1 = inv_1m * (z1 - 0.5 * z2)
    c2 = inv_1m * (z2 - 0.5 * z1)
    m11 = inv_1m * 30.0 + 1.0
    m12 = (-inv_1m * 0.5 * 30.0) * R_dn
    det = m11 * m11 - m12 * m12
    s1v = math.sqrt(30.0) * c1
    s2v = math.sqrt(30.0) * c2
    quad = (m11 * s1v[:, None] ** 2 + m11 * s2v[None, :] ** 2 - 2.0 * m12 * s1v[:, None] * s2v[None, :]) / det
    lv3_bf = 0.5 * (-np.log(det) + quad) + lp6[:, None] + lp6[None, :]
    np.fill_diagonal(lv3_bf, -np.inf)
    lbf3_bf = logsumexp_1d(lv3_bf.ravel()) - math.log(1.0 - 1.0 / p6)
    assert abs(float(lbf_tiled[3]) - lbf3_bf) < 1e-12
    assert abs(float(lbf_sparse[3]) - lbf3_bf) < 1e-12
    # Exact trait-swap symmetry on tiled and sparse paths
    lbf_sw_d, _ = _pair_lbfs_overlap_marginal(R_dn, z2, z1, a1, a1, 30.0, 30.0, 0.5, lp6, lp6, backend="numpy")
    lbf_sw_s, _ = _pair_lbfs_overlap_marginal(spec_sp, z2, z1, a1, a1, 30.0, 30.0, 0.5, lp6, lp6, backend="numpy")
    assert abs(float(lbf_tiled[3]) - float(lbf_sw_d[3])) < 1e-12
    assert abs(float(lbf_sparse[3]) - float(lbf_sw_s[3])) < 1e-12


def test_v050_coloc_full_outlier_clean_and_q_weighted_multiplicity():
    """Full Bayesian outlier repair rejects single-SNP shared spikes (Option 1B), and dead comps do not halve p4."""
    from dataclasses import replace

    rng = np.random.default_rng(5050)
    p = 120
    # True LD has causal SNP 60 weakly tagged; reference LD disagrees at SNP 60 so op > 0.5, fp = 0.0
    R_ref = _ar1(p, 0.85)
    z1 = rng.standard_normal(p) * 0.5
    z2 = rng.standard_normal(p) * 0.5
    z1[60] = -9.5
    z2[60] = -9.5
    cr = apsidal.coloc(z1, z2, R_ref, n_threads=1)
    assert cr.pp_h4 < 0.05, cr.pp_h4

    # Inactive noise component (lbf = 0.1 << log(1 + m_eff)) must not halve p4 multiplicity
    L_ref = np.linalg.cholesky(R_ref)
    zs1 = 9.0 * R_ref[:, 30] + L_ref @ rng.standard_normal(p)
    zs2 = 9.0 * R_ref[:, 30] + L_ref @ rng.standard_normal(p)
    f1 = apsidal.finemap(zs1, R_ref, n_threads=1)
    f2 = apsidal.finemap(zs2, R_ref, n_threads=1)
    assert f1.alpha.shape[0] == 1
    f1_dead = replace(
        f1,
        alpha=np.vstack([f1.alpha, np.full((1, p), 1.0 / p)]),
        mu=np.vstack([f1.mu, np.zeros((1, p))]),
        mu2=np.vstack([f1.mu2, np.zeros((1, p))]),
        lbf=np.concatenate([f1.lbf, np.array([0.1])]),
    )
    c_clean = apsidal.coloc(zs1, zs2, R_ref, fit1=f1, fit2=f2, n_threads=1)
    c_dead = apsidal.coloc(zs1, zs2, R_ref, fit1=f1_dead, fit2=f2, n_threads=1)
    assert abs(c_clean.priors["p4"] - c_dead.priors["p4"]) / c_clean.priors["p4"] < 0.05
    assert abs(c_clean.pp_h4 - c_dead.pp_h4) < 0.01


def test_v050_coloc_nonflip_outlier_spike_guard():
    # Option 1B: full Bayesian flip+outlier repair in _clean_for_coloc keeps 0/10 false PP.H4 > 0.5
    # on shared single-SNP spikes (same & opposite sign, |z| = 5, 10, 20) and trait-1-on-trait-2 spikes.
    # Fails on v0.5.0 R1 (cc90cd14) which used flip-only repair (6-10/10 false PP.H4).
    p = 120
    R = _ar1(p, 0.9)
    L = np.linalg.cholesky(R + 1e-12 * np.eye(p))
    for spike in (5.0, 10.0, 20.0):
        for sign2 in (1.0, -1.0):
            fp = 0
            for sd in range(10):
                rng = np.random.default_rng(7000 + int(spike * 100) + (0 if sign2 > 0 else 50) + sd)
                z1 = L @ rng.standard_normal(p)
                z2 = L @ rng.standard_normal(p)
                z1[60] += spike
                z2[60] += sign2 * spike
                r = apsidal.coloc(z1, z2, R)
                fp += int(r.pp_h4 > 0.5)
            assert fp == 0, f"spike={spike} sign2={sign2} fp={fp}/10"
    # Trait-1-only non-flip spike landing directly on trait 2's causal SNP under H3
    R80 = _ar1(80, 0.8)
    L80 = np.linalg.cholesky(R80 + 1e-12 * np.eye(80))
    fp_on_c2 = 0
    for sd in range(10):
        rng = np.random.default_rng(8100 + sd)
        z1 = L80 @ rng.standard_normal(80) + 10.0 * R80[:, 20]
        z2 = L80 @ rng.standard_normal(80) + 10.0 * R80[:, 60]
        z1[60] += 15.0
        r = apsidal.coloc(z1, z2, R80)
        fp_on_c2 += int(r.pp_h4 > 0.5)
    assert fp_on_c2 == 0, f"trait1_on_t2_causal fp={fp_on_c2}/10"


def test_v050_coloc_sparse_h3_no_cancellation():
    # Exact addition-only tiled H3 eliminates catastrophic cancellation on sparse R (fails on R1 cc90cd14).
    import scipy.sparse as sp
    from apsidal._coloc import _pair_lbfs_overlap_marginal
    from apsidal._spectral import prepare_spectral_ld
    # Repro 1: end-to-end coloc() 2-SNP block rho=0.90
    p = 200
    R = np.eye(p)
    R[0, 1] = R[1, 0] = 0.98
    z1 = np.zeros(p)
    z1[0:2] = [16.0, 15.68]
    z2 = np.zeros(p)
    z2[0:2] = [-15.68, -16.0]
    z2[50] = 11.0
    rd = apsidal.coloc(z1, z2, R, rho_overlap=0.90)
    rs = apsidal.coloc(z1, z2, sp.csr_matrix(R), rho_overlap=0.90)
    assert abs(rd.pp_h3 - rs.pp_h3) < 1e-10 and abs(rd.pp_h4 - rs.pp_h4) < 1e-10
    assert rs.pp_h3 > 0.999
    # Repro 2: sparse.eye(200) dominant diagonal pair
    R2 = np.eye(200)
    za = np.zeros(200); za[0] = 12.0; za[1] = 2.0
    zb = np.zeros(200); zb[0] = 12.0; zb[2] = 2.0
    lp = np.full(200, -np.log(200.0)); a = np.ones(200)
    l_d, _ = _pair_lbfs_overlap_marginal(R2, za, zb, a, a, 64.0, 64.0, 0.3, lp, lp)
    l_s, _ = _pair_lbfs_overlap_marginal(prepare_spectral_ld(sp.csr_matrix(R2)), za, zb, a, a, 64.0, 64.0, 0.3, lp, lp)
    assert abs(l_d[3] - l_s[3]) < 1e-10
    # Repro 3: banded p=600, z=18, rho=0.3
    ix = np.arange(600)
    R3 = 0.8 ** np.abs(ix[:, None] - ix[None, :])
    R3[np.abs(ix[:, None] - ix[None, :]) > 8] = 0.0
    rng = np.random.default_rng(1)
    z1b = rng.standard_normal(600) * 0.1; z2b = rng.standard_normal(600) * 0.1
    z1b[100] = 18.0; z2b[100] = 18.0; z2b[400] = 10.0
    lp3 = np.full(600, -np.log(600.0)); a3 = np.ones(600)
    ld3, _ = _pair_lbfs_overlap_marginal(R3, z1b, z2b, a3, a3, 64.0, 64.0, 0.3, lp3, lp3)
    ls3, _ = _pair_lbfs_overlap_marginal(prepare_spectral_ld(sp.csr_matrix(R3)), z1b, z2b, a3, a3, 64.0, 64.0, 0.3, lp3, lp3)
    assert abs(ld3[3] - ls3[3]) < 1e-10


def test_v050_reference_parity_rank_deficient_zero_null_energy():
    # Rank-deficient q_null == 0 with s > 0: removing stale 1e-10 gate in _reference.py fixes 0.225 dPIP mismatch.
    from apsidal._finemap import _run_ibss_fit
    from apsidal._reference import reference_finemap_fixed_noise
    from apsidal._spectral import prepare_spectral_ld
    rng = np.random.default_rng(3)
    Xc = rng.standard_normal((40, 80))
    Xc = (Xc - Xc.mean(0)) / np.maximum(Xc.std(0), 1e-12)
    R = np.eye(85)
    R[:80, :80] = (Xc.T @ Xc) / 40.0
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)
    b = np.zeros(85); b[5] = 8.0
    z = R @ b
    ref = reference_finemap_fixed_noise(z, R, 2.0, 0.5, 0.0, 0.0)
    sp_r = prepare_spectral_ld(R)
    lp_r = np.full(85, -np.log(85.0))
    lpo_r = float(np.log1p(sp_r.m_eff))
    fit = _run_ibss_fit(sp_r, sp_r.U.T @ z, lp_r, lp_r, 2.0, 0.5, 0.0, lpo_r, 0.5, 10, max_phase1=None, lock_noise_phase1=True, lock_noise_phase2=True, use_native=False, z_vec=z, a_res_init=0.0)
    qa = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(fit["lbfs"]) - lpo_r, -500.0, 500.0)))
    pip_f = 1.0 - np.prod(1.0 - qa[:, None] * np.stack(fit["alphas"], axis=0), axis=0) if fit["alphas"] else np.zeros(85)
    beta_f = np.sum(qa[:, None] * np.stack(fit["alphas"], axis=0) * np.stack(fit["mus"], axis=0), axis=0) if fit["alphas"] else np.zeros(85)
    assert np.max(np.abs(ref["pip"] - pip_f)) <= 1e-10
    assert np.max(np.abs(ref["beta_mean"] - beta_f)) <= 1e-9


def test_v050_truncated_ld_zero_mismatch_elbo_continuity():
    # Continuous a_diag & r2_tail remove the +0.2..+7.4 nat ELBO step at s = 0 vs 1e-12 on truncated LD.
    import scipy.sparse as sp
    from apsidal._finemap import _run_ibss_fit
    from apsidal._spectral import prepare_spectral_ld
    p = 1500
    ix = np.arange(p)
    Rb = 0.85 ** np.abs(ix[:, None] - ix[None, :])
    Rb[np.abs(ix[:, None] - ix[None, :]) > 10] = 0.0
    spec = prepare_spectral_ld(sp.csr_matrix(Rb), max_rank=200)
    rng = np.random.default_rng(11)
    z = rng.standard_normal(p) + 8.0 * Rb[:, 200] + 7.5 * Rb[:, 900]
    lp_t = np.full(p, -np.log(float(p)))
    lpo_t = float(np.log1p(spec.m_eff))
    uz_t = spec.U.T @ z
    f0 = _run_ibss_fit(spec, uz_t, lp_t, lp_t, 1.0, 0.0, 0.0, lpo_t, 0.5, 5, max_phase1=None, lock_noise_phase1=True, lock_noise_phase2=True, use_native=False, z_vec=z, a_res_init=0.0)
    f1 = _run_ibss_fit(spec, uz_t, lp_t, lp_t, 1.0, 1e-12, 0.0, lpo_t, 0.5, 5, max_phase1=None, lock_noise_phase1=True, lock_noise_phase2=True, use_native=False, z_vec=z, a_res_init=0.0)
    assert abs(f0["elbo"] - f1["elbo"]) < 1e-6, abs(f0["elbo"] - f1["elbo"])
    p0 = 1.0 - np.prod(1.0 - np.stack(f0["alphas"], axis=0), axis=0) if f0["alphas"] else np.zeros(p)
    p1 = 1.0 - np.prod(1.0 - np.stack(f1["alphas"], axis=0), axis=0) if f1["alphas"] else np.zeros(p)
    assert np.max(np.abs(p0 - p1)) < 1e-10

def test_v050_link_genes_order_zero_and_coverage():
    """link_genes is gene-order invariant (0.0 diff), maps pip=0 -> post_g=0.0, and documents coverage behavior."""
    p = 40
    R = _ar1(p, 0.85)
    L = np.linalg.cholesky(R)
    rng = np.random.default_rng(42)
    z = L @ rng.standard_normal(p) + 5.5 * R[:, 15]
    f95 = apsidal.finemap(z, R, coverage=0.95, backend="numpy", n_threads=1)
    f50 = apsidal.finemap(z, R, coverage=0.50, backend="numpy", n_threads=1)
    assert float(np.max(np.abs(f95.pip - f50.pip))) == 0.0

    pos = np.arange(p) * 2000 + 100_000
    genes = [
        {"gene_id": "ENSG0001", "gene_name": "G1", "tss": 130_000, "start": 125_000, "end": 140_000},
        {"gene_id": "ENSG0002", "gene_name": "G2", "tss": 160_000, "start": 155_000, "end": 170_000},
        {"gene_id": "ENSG0003", "gene_name": "G3", "tss": 200_000, "start": 195_000, "end": 210_000},
    ]
    sp_h4 = np.zeros(p, dtype=np.float64)
    sp_h4[13:18] = [0.1, 0.2, 0.4, 0.2, 0.1]
    eqtl = [{"gene_id": "ENSG0002", "pp_h4": 0.92, "snp_pp_h4": sp_h4}]

    def by_id(lg):
        return {g["gene_id"]: g["posterior"] for g in lg["gene_scores"]}

    # 1. Exact gene-order permutation invariance (0.0 diff)
    lg_fwd = apsidal.link_genes(f95, pos, genes, eqtl_coloc=eqtl)
    lg_rev = apsidal.link_genes(f95, pos, list(reversed(genes)), eqtl_coloc=eqtl)
    assert max(abs(by_id(lg_fwd)[k] - by_id(lg_rev)[k]) for k in by_id(lg_fwd)) == 0.0

    # 2. pip == 0 -> post_g == 0.0 identically
    f_zero = apsidal.finemap(np.zeros(p, dtype=np.float64), R, backend="numpy", n_threads=1)
    lg_zero = apsidal.link_genes(f_zero, pos, genes, eqtl_coloc=eqtl)
    assert all(g["posterior"] == 0.0 for g in lg_zero["gene_scores"])

    # 3. Without eqtl_coloc, link_genes is strictly coverage-invariant (0.0 diff);
    #    with snp_pp_h4-based eqtl_coloc, CS-level pooling cs_pp depends on credible_sets coverage.
    lg95_no = apsidal.link_genes(f95, pos, genes)
    lg50_no = apsidal.link_genes(f50, pos, genes)
    assert max(abs(by_id(lg95_no)[k] - by_id(lg50_no)[k]) for k in by_id(lg95_no)) == 0.0
    lg50_eq = apsidal.link_genes(f50, pos, genes, eqtl_coloc=eqtl)
    cov_diff_eqtl = max(abs(by_id(lg_fwd)[k] - by_id(lg50_eq)[k]) for k in by_id(lg_fwd))
    assert cov_diff_eqtl > 0.0 and math.isfinite(cov_diff_eqtl)


def test_v050_multi_ancestry_tolq_continuity():
    """Unconditional ker(R) pooling in _estimate_noise_params eliminates the multi-ancestry tol_q cliff."""
    from apsidal import _spectral as S

    def _mk_r(n, p, seed):
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((n, p))
        X = (X - X.mean(0)) / X.std(0)
        return (X.T @ X) / float(n), rng

    for K, seed in ((12, 21203), (12, 33), (12, 5)):
        R1, rng = _mk_r(100, 300, seed)
        R2, _ = _mk_r(400, 300, seed + 1000)
        vals, vecs = np.linalg.eigh(R1)
        pos = vals > 1e-8
        Rs = (vecs[:, pos] * np.sqrt(vals[pos])) @ vecs[:, pos].T
        b = np.zeros(300, dtype=np.float64)
        b[rng.choice(300, K, replace=False)] = rng.choice([-1.0, 1.0], K) * 5.0
        Pn = vecs[:, ~pos] @ vecs[:, ~pos].T
        z1_0 = Rs @ rng.standard_normal(300) + R1 @ b
        z1_0 = z1_0 - Pn @ z1_0
        L2 = np.linalg.cholesky(R2 + 1e-9 * np.eye(300))
        z2 = L2 @ rng.standard_normal(300) + R2 @ b
        v = Pn @ rng.standard_normal(300)
        v *= math.sqrt(float(np.sum(~pos))) / float(np.linalg.norm(v))

        # Sweep across the historical tol_q crossing region [1e-6, 3e-5] (where v0.4.1 jumped
        # sigma2 by 0.055..0.873, s by 1e-5, PIP by 0.042..0.108, and CS count 2 -> 3).
        eps_grid = (0.0, 1e-6, 1e-5, 1.5e-5, 2.0e-5, 3.0e-5)
        prev = None
        for eps in eps_grid:
            S.clear_ld_cache()
            r = apsidal.finemap_multi_ancestry([z1_0 + eps * v, z2], [R1, R2], backend="numpy", n_threads=1)
            if prev is not None:
                ds2 = abs(r.diagnostics["sigma2_per_ancestry"][0] - prev.diagnostics["sigma2_per_ancestry"][0])
                ds = abs(r.diagnostics["s_mismatch_per_ancestry"][0] - prev.diagnostics["s_mismatch_per_ancestry"][0])
                dpip = float(np.max(np.abs(r.pip - prev.pip)))
                assert ds2 <= 1e-6, (K, seed, eps, ds2)
                assert ds <= 1e-8, (K, seed, eps, ds)
                assert dpip <= 1e-6, (K, seed, eps, dpip)
                assert len(r.credible_sets) == len(prev.credible_sets), (K, seed, eps)
            prev = r

        # Also verify exact 8e-12 relative-step continuity at the historical initial tol_q value
        spec1 = S.prepare_spectral_ld(R1)
        q_mean = float(np.mean((spec1.U.T @ z1_0) ** 2))
        eps_c = math.sqrt(1e-10 * max(1.0, q_mean))
        S.clear_ld_cache()
        ra = apsidal.finemap_multi_ancestry([z1_0 + eps_c * (1.0 - 4e-12) * v, z2], [R1, R2], backend="numpy", n_threads=1)
        S.clear_ld_cache()
        rb = apsidal.finemap_multi_ancestry([z1_0 + eps_c * (1.0 + 4e-12) * v, z2], [R1, R2], backend="numpy", n_threads=1)
        assert abs(ra.diagnostics["sigma2_per_ancestry"][0] - rb.diagnostics["sigma2_per_ancestry"][0]) <= 1e-10
        assert abs(ra.diagnostics["s_mismatch_per_ancestry"][0] - rb.diagnostics["s_mismatch_per_ancestry"][0]) <= 1e-10
        assert float(np.max(np.abs(ra.pip - rb.pip))) <= 1e-10
        assert len(ra.credible_sets) == len(rb.credible_sets)


def test_v050_a2b_w6_factored_parity():
    # FactoredLD vs dense parity under mismatch (s > 0, c0 > 0) with isolated SNPs mixed in.
    rng = np.random.default_rng(42)
    X_c = rng.standard_normal((100, 180))
    X_c = (X_c - X_c.mean(0)) / np.maximum(X_c.std(0), 1e-12)
    X_aug = np.zeros((105, 185))
    X_aug[:100, :180] = X_c * np.sqrt(105.0 / 100.0)
    for j in range(5):
        X_aug[100 + j, 180 + j] = np.sqrt(105.0)
    R_d = (X_aug.T @ X_aug) / 105.0
    R_d = 0.5 * (R_d + R_d.T)
    np.fill_diagonal(R_d, 1.0)
    z = rng.standard_normal(185) * 1.2 + 8.0 * R_d[:, 10] + 6.0 * R_d[:, 182]
    rd = apsidal.finemap(z, R_d, backend="numpy")
    rf = apsidal.finemap(z, apsidal.FactoredLD(X_aug), backend="numpy")
    assert rd.s_mismatch > 0.1 and rf.s_mismatch > 0.1
    assert np.max(np.abs(rd.pip - rf.pip)) <= 1e-12
    assert np.max(np.abs(rd.beta_mean - rf.beta_mean)) <= 1e-11
    assert len(rd.credible_sets) == len(rf.credible_sets)
    from apsidal._finemap import _effective_mean_spectrum
    assert callable(_effective_mean_spectrum)


def test_v050_a2b_w6_c0_zero_when_matched():
    # When s == 0, _effective_mean_spectrum returns lam_clean identically with c0 == 0.0.
    from apsidal._finemap import _effective_mean_spectrum
    from apsidal._spectral import prepare_spectral_ld
    R = _ar1(80, 0.7)
    spec = prepare_spectral_ld(R)
    lc = spec.lam.copy()
    lh, lht, c0 = _effective_mean_spectrum(spec, lc, 1.0, 0.0, 0.05, 0.0, 2.0, 0.5)
    assert c0 == 0.0 and lht == 0.0 and np.array_equal(lh, lc)

def test_v050_coloc_background_variance_inflation_calibration():
    """Background-variance s2_bg discounts inflated coloc noise while preserving uninflated and strong signals."""
    p = 150
    R = _ar1(p, 0.90)
    L = np.linalg.cholesky(R + 1e-12 * np.eye(p))
    p_inf1 = []
    p_inf25 = []
    for sd in range(12):
        rng = np.random.default_rng(31000 + sd)
        e1 = L @ rng.standard_normal(p)
        e2 = L @ rng.standard_normal(p)
        c1 = apsidal.coloc(e1 + 5.0 * R[:, 40], e2 + 5.0 * R[:, 40], R, backend="numpy", n_threads=1)
        c25 = apsidal.coloc(
            math.sqrt(2.5) * e1 + 5.0 * R[:, 40],
            math.sqrt(2.5) * e2 + 5.0 * R[:, 40],
            R,
            backend="numpy",
            n_threads=1,
        )
        p_inf1.append(float(c1.pp_h4))
        p_inf25.append(float(c25.pp_h4))
    assert float(np.mean(p_inf1)) > 0.80
    # Fails on v0.4.1 (and when s2_bg is disabled), where mean PP.H4 at infl=2.5 stays > 0.50.
    assert float(np.mean(p_inf25)) < 0.35
    # Strong-signal preservation: z=18 on an uninflated locus preserves PP.H4 > 0.99.
    rng_s = np.random.default_rng(31999)
    z1_s = L @ rng_s.standard_normal(p) + 18.0 * R[:, 40]
    z2_s = L @ rng_s.standard_normal(p) + 18.0 * R[:, 40]
    cs = apsidal.coloc(z1_s, z2_s, R, backend="numpy", n_threads=1)
    assert cs.pp_h4 > 0.99

def test_v060_factored_and_dense_readonly_no_mutation():
    """Zero-copy FactoredLD and dense validation paths never mutate caller-owned read-only arrays."""
    rng = np.random.default_rng(60101)
    n_ref, p = 48, 90
    X = rng.standard_normal((n_ref, p))
    X /= np.sqrt(np.mean(X * X, axis=0, keepdims=True))
    X_zero = X.copy()
    X_zero[:, 5] = 0.0

    R = _ar1(p, 0.85)
    L = np.linalg.cholesky(R + 1e-12 * np.eye(p))
    z1 = L @ rng.standard_normal(p) + 8.0 * R[:, 20]
    z2 = L @ rng.standard_normal(p) + 8.0 * R[:, 20]
    z3 = L @ rng.standard_normal(p) + 7.5 * R[:, 60]

    snaps = (X.copy(), X_zero.copy(), R.copy(), z1.copy(), z2.copy(), z3.copy())
    for arr in (X, X_zero, R, z1, z2, z3):
        arr.flags.writeable = False

    fld = apsidal.FactoredLD(X)
    fld_z = apsidal.FactoredLD(X_zero)

    for be in ("numpy", "cpp") if apsidal._native.native_available() else ("numpy",):
        _ = apsidal.finemap(z1, fld, backend=be, n_threads=1)
        _ = apsidal.finemap(z1, fld_z, backend=be, n_threads=1)
        _ = apsidal.finemap(z1, R, backend=be, n_threads=1)
        _ = apsidal.coloc(z1, z2, R, backend=be, n_threads=1)
        _ = apsidal.coloc(z1, z2, fld, backend=be, n_threads=1)
        _ = apsidal.coloc_batch([{"z1": z1, "z2": z2, "R": R}], backend=be, n_threads=1)
        _ = apsidal.coloc_multi([z1, z2, z3], R, backend=be, n_threads=1)
        _ = apsidal.finemap_multi_ancestry([z1, z2], [R, R], backend=be, n_threads=1)

    for arr, snap in zip((X, X_zero, R, z1, z2, z3), snaps):
        assert np.array_equal(arr, snap)


def test_v060_chefsi_sparse_accuracy_and_native_bit_identity():
    """CheFSI sparse solver matches ARPACK/dense accuracy, C++ matches Python, and 1t == 4t is bit-identical."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    from apsidal import _finemap, _native, _spectral

    p = 240
    R_dense = _ar1(p, 0.80)
    # Banded sparse correlation matrix (bandwidth 12)
    diags = [np.ones(p)]
    offs = [0]
    for d in range(1, 13):
        val = 0.80 ** d
        diags.extend([np.full(p - d, val), np.full(p - d, val)])
        offs.extend([d, -d])
    R_sp = sp.diags(diags, offs, shape=(p, p), format="csr")
    R_band = R_sp.toarray()

    spec_sp = _spectral.prepare_spectral_ld(R_sp, max_rank=40, n_threads=1)
    w_arp, _ = eigsh(R_sp, k=20, which="LA", tol=1e-12)
    w_arp = np.sort(w_arp)
    w_sp = np.sort(spec_sp.lam)[-20:]
    assert float(np.max(np.abs(w_sp - w_arp))) < 1e-8

    rng = np.random.default_rng(60202)
    L_b = np.linalg.cholesky(R_band + 1e-12 * np.eye(p))
    z = L_b @ rng.standard_normal(p) + 8.5 * R_band[:, 60] - 7.5 * R_band[:, 180]
    fm_d = apsidal.finemap(z, R_band, backend="numpy", n_threads=1)
    fm_s = apsidal.finemap(z, R_sp, backend="numpy", n_threads=1)
    assert float(np.max(np.abs(fm_d.pip - fm_s.pip))) < 0.02
    assert len(fm_s.credible_sets) == 2

    if _native.native_available():
        fm_c1 = apsidal.finemap(z, R_sp, backend="cpp", n_threads=1)
        fm_c4 = apsidal.finemap(z, R_sp, backend="cpp", n_threads=4)
        assert np.array_equal(fm_c1.pip, fm_c4.pip)
        assert float(np.max(np.abs(fm_c1.pip - fm_s.pip))) <= 1e-10

        # Direct 1t == 4t bit-identity on all native kernels
        a = rng.uniform(0.5, 2.0, p)
        c = rng.standard_normal(p) * 3.0
        lp = np.full(p, -math.log(p), dtype=np.float64)
        s1 = _native.ser_step(a, c, lp, _finemap._SER_U25, _finemap._SER_U13, n_threads=1)
        s4 = _native.ser_step(a, c, lp, _finemap._SER_U25, _finemap._SER_U13, n_threads=4)
        assert s1 is not None and s4 is not None
        for x, y in zip(s1, s4):
            assert np.array_equal(x, y)

        T1 = rng.standard_normal((p, 12))
        T0 = rng.standard_normal((p, 12))
        o1, o4 = np.empty_like(T1), np.empty_like(T1)
        assert _native.csr_cheb_step(R_sp.data, R_sp.indices, R_sp.indptr, T1, T0, 1.2, -0.3, -0.8, o1, n_threads=1)
        assert _native.csr_cheb_step(R_sp.data, R_sp.indices, R_sp.indptr, T1, T0, 1.2, -0.3, -0.8, o4, n_threads=4)
        assert np.array_equal(o1, o4)

        # Row #3 nested LR C++ vs Python parity across flat spectra eps = 1e-13..1e-2
        for eps in (0.0, 1e-13, 1e-8, 1e-4, 1e-2):
            lp_f = 1.0 + eps * np.linspace(-0.5, 0.5, 80)
            qp_f = lp_f * (1.0 + 0.8 * (rng.standard_normal(80) ** 2))
            w_f = np.ones(80, dtype=np.float64)
            th_c = _spectral.fit_spectral_basis_is(lp_f, qp_f, w_f, allow_tau=True, robust=False, allow_res=True, use_native=True)
            th_n = _spectral.fit_spectral_basis_is(lp_f, qp_f, w_f, allow_tau=True, robust=False, allow_res=True, use_native=False)
            assert float(np.max(np.abs(th_c - th_n))) <= 1e-12


def test_v060_coloc_oos_spikes_weakly_tagged_h4_and_c4b_rho():
    """Coloc-OOS preserves 0/70 matched+OOS single-SNP spikes, rescues weakly-tagged OOS H4, and fixes C4b rho."""
    from apsidal._coloc import _clean_for_coloc
    from apsidal._spectral import prepare_spectral_ld

    def _psd_chol(Rm):
        Rm = 0.5 * (Rm + Rm.T)
        np.fill_diagonal(Rm, 1.0)
        w, v = np.linalg.eigh(Rm)
        w = np.maximum(w, 1e-6)
        out = (v * w) @ v.T
        d = np.sqrt(np.diag(out))
        out = out / np.outer(d, d)
        out = 0.5 * (out + out.T)
        np.fill_diagonal(out, 1.0)
        return out

    # (1) 0/70 matched + OOS (n=300) single-SNP spikes (35 matched + 35 OOS)
    p = 150
    R_t = _ar1(p, 0.90)
    L_t = np.linalg.cholesky(R_t + 1e-12 * np.eye(p))
    spike_fp = 0
    for oos_n in (None, 300):
        for s_idx, (sign2, bg) in enumerate([(1.0, "null"), (-1.0, "null"), (1.0, "h3")]):
            for mi, spk in enumerate((5.0, 10.0, 20.0)):
                for sd in range(3):
                    rng = np.random.default_rng(60300 + (0 if oos_n is None else 10000) + s_idx * 1000 + mi * 100 + sd)
                    if oos_n is None:
                        Rr = R_t
                    else:
                        G = rng.standard_normal((oos_n, p)) @ L_t.T
                        Rr = _psd_chol(np.corrcoef(G, rowvar=False))
                    z1 = L_t @ rng.standard_normal(p)
                    z2 = L_t @ rng.standard_normal(p)
                    if bg == "h3":
                        z1 = z1 + 10.0 * R_t[:, 25]
                        z2 = z2 + 10.0 * R_t[:, 125]
                    z1[75] += spk
                    z2[75] += sign2 * spk
                    if apsidal.coloc(z1, z2, Rr, n_threads=1).pp_h4 > 0.5:
                        spike_fp += 1
        # 8 trait-1-on-trait-2-causal spikes (27 + 8 = 35 per LD regime -> 70 total)
        R80 = _ar1(80, 0.80)
        L80 = np.linalg.cholesky(R80 + 1e-12 * np.eye(80))
        for sd in range(8):
            rng = np.random.default_rng(60800 + (0 if oos_n is None else 500) + sd)
            if oos_n is None:
                Rr80 = R80
            else:
                G80 = rng.standard_normal((oos_n, 80)) @ L80.T
                Rr80 = _psd_chol(np.corrcoef(G80, rowvar=False))
            z1 = L80 @ rng.standard_normal(80) + 10.0 * R80[:, 20]
            z2 = L80 @ rng.standard_normal(80) + 10.0 * R80[:, 60]
            z1[60] += 15.0
            if apsidal.coloc(z1, z2, Rr80, n_threads=1).pp_h4 > 0.5:
                spike_fp += 1
    assert spike_fp == 0

    # (2) S7d-analogue weakly-tagged OOS H4 (fails on v0.5.0 where _clean_for_coloc erases z[50] to ~0.7)
    p_w = 200
    R_blk = np.eye(p_w)
    for b in range(0, p_w, 20):
        R_blk[b : b + 20, b : b + 20] = 0.96 ** np.abs(np.arange(20)[:, None] - np.arange(20)[None, :])
    L_blk = np.linalg.cholesky(R_blk + 1e-12 * np.eye(p_w))
    R_rw = R_blk.copy()
    R_rw[50, :] *= 0.25
    R_rw[:, 50] *= 0.25
    R_rw[50, 50] = 1.0
    ew, vw = np.linalg.eigh(R_rw)
    R_rw = (vw * np.maximum(ew, 1e-5)) @ vw.T
    dw = np.sqrt(np.diag(R_rw))
    R_rw = R_rw / np.outer(dw, dw)
    np.fill_diagonal(R_rw, 1.0)
    L_rw = np.linalg.cholesky(R_rw + 1e-12 * np.eye(p_w))
    rng_w = np.random.default_rng(1234)
    G_w = rng_w.standard_normal((160, p_w)) @ L_rw.T
    Rr_w = np.corrcoef(G_w, rowvar=False)
    Rr_w = 0.5 * (Rr_w + Rr_w.T)
    np.fill_diagonal(Rr_w, 1.0)
    z1_w = L_blk @ rng_w.standard_normal(p_w) + 26.0 * R_blk[:, 50]
    z2_w = L_blk @ rng_w.standard_normal(p_w) + 26.0 * R_blk[:, 50]
    zc1_w = _clean_for_coloc(z1_w, prepare_spectral_ld(Rr_w), False, 1)
    # Fails on v0.5.0 where _clean_for_coloc erases z[50] from ~26 down to ~0.7 and drops snp_pp_h4[50] to ~0.
    assert abs(float(zc1_w[50]) - float(z1_w[50])) < 1.0
    cr_w = apsidal.coloc(z1_w, z2_w, Rr_w, n_threads=1)
    assert cr_w.pp_h4 > 0.99 and float(cr_w.snp_pp_h4[50]) > 0.90

    # (3) C4b rank-deficient OOS empty-fit 2-signal |rho| < 0.05 (fails on v0.5.0 where |rho| = 0.4236)
    p2 = 200
    R9 = _ar1(p2, 0.90)
    L9 = np.linalg.cholesky(R9)
    R4 = _ar1(p2, 0.40)
    L4 = np.linalg.cholesky(R4)
    rng7 = np.random.default_rng(7)
    for idx_i in range(52):
        z1_i = 22.0 * R9[:, 100] + L9 @ rng7.normal(size=p2)
        z2_i = 18.0 * R9[:, 100] + L9 @ rng7.normal(size=p2)
        Rr_i = _psd_chol(np.corrcoef(rng7.normal(size=(80, p2)) @ L4.T, rowvar=False))
        if idx_i == 51:
            z1b = z1_i + 13.2 * R9[:, 40]
            z2b = z2_i + 10.8 * R9[:, 40]
            f1b = apsidal.finemap(z1b, Rr_i, n_threads=1)
            f2b = apsidal.finemap(z2b, Rr_i, n_threads=1)
            crb = apsidal.coloc(z1b, z2b, Rr_i, fit1=f1b, fit2=f2b, n_threads=1)
            assert abs(float(crb.rho_overlap)) < 0.05


def test_v060_row3_nested_lr_smooth_flat_spectrum():
    """Row #3 smooth nested LR recovers flat-spectrum multi-signal loci across eps = 1e-13..1e-2 with 0 FP."""
    rng = np.random.default_rng(7701)
    p = 100
    E = rng.standard_normal((p, p))
    E = 0.5 * (E + E.T)
    np.fill_diagonal(E, 0.0)
    E /= np.max(np.abs(E))
    z_base = np.random.default_rng(7702).standard_normal(p)
    z_base[:12] = np.linspace(7.5, 9.5, 12)
    for eps in (0.0, 1e-13, 1e-11, 1e-8, 1e-4, 1e-2):
        Rf = np.eye(p) + eps * E
        ev, eu = np.linalg.eigh(Rf)
        Rf = (eu * np.maximum(ev, 1e-12)) @ eu.T
        ds = np.sqrt(np.diag(Rf))
        Rf = Rf / np.outer(ds, ds)
        np.fill_diagonal(Rf, 1.0)
        z = z_base
        fm = apsidal.finemap(z, Rf, n_threads=1)
        tp = sum(1 for cs in fm.credible_sets if any(j < 12 for j in cs["indices"]))
        fp = sum(1 for cs in fm.credible_sets if all(j >= 12 for j in cs["indices"]))
        # Fails on v0.5.0 where tp collapses to 0..2/12 across eps = 1e-13..1e-2.
        assert tp >= 11 and fp == 0, f"eps={eps}: tp={tp}, fp={fp}"


def test_v060_row8_weyl1_indefinite_ld_zero_null_fp():
    """Row #8 exact Weyl 1.0x indefinite-LD floor eliminates null FPs at lam_min = -0.50 (fails 12/12 on v0.5.0)."""
    p = 240
    R_t = np.eye(p)
    for b in range(0, 200, 50):
        R_t[b : b + 50, b : b + 50] = 0.99
        np.fill_diagonal(R_t[b : b + 50, b : b + 50], 1.0)
    for b in range(200, 240, 2):
        R_t[b, b + 1] = R_t[b + 1, b] = 0.90
    L_t = np.linalg.cholesky(R_t + 1e-12 * np.eye(p))

    A = np.random.default_rng(3011).standard_normal((50, 50))
    E0 = 0.5 * (A + A.T)
    np.fill_diagonal(E0, 0.0)
    lo, hi = 0.0, 2.0
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        Rm_c = R_t.copy()
        Rm_c[:50, :50] = np.clip(R_t[:50, :50] + mid * E0, -1.0, 1.0)
        np.fill_diagonal(Rm_c, 1.0)
        if float(np.linalg.eigvalsh(Rm_c)[0]) > -0.50:
            lo = mid
        else:
            hi = mid
    Rm = R_t.copy()
    Rm[:50, :50] = np.clip(R_t[:50, :50] + hi * E0, -1.0, 1.0)
    np.fill_diagonal(Rm, 1.0)
    assert float(np.linalg.eigvalsh(Rm)[0]) <= -0.49

    null_fps = 0
    for sd in range(12):
        zn = L_t @ np.random.default_rng(7100 + sd).standard_normal(p)
        fm = apsidal.finemap(zn, Rm, n_threads=1)
        if fm.credible_sets:
            null_fps += 1
    assert null_fps == 0


def test_v060_row2_coloc_batch_smooth_conjugate_valt_shrinkage():
    """Row #2 coloc_batch uses smooth log-space conjugate v_alt shrinkage without [16, 1e4] clipping."""
    R = _ar1(60, 0.80)
    L = np.linalg.cholesky(R + 1e-12 * np.eye(60))
    pairs_hi = []
    for sd in range(4):
        rng = np.random.default_rng(9100 + sd)
        pairs_hi.append({
            "z1": L @ rng.standard_normal(60) + 200.0 * R[:, 30],
            "z2": L @ rng.standard_normal(60) + 200.0 * R[:, 30],
            "R": R,
        })
    cb_hi = apsidal.coloc_batch(pairs_hi, n_threads=1)
    # Fails on v0.5.0 which hard-clips v_alt at 10000.0.
    assert cb_hi["diagnostics"]["v_alt1"] > 10500.0
    assert cb_hi["diagnostics"]["v_alt2"] > 10500.0
    assert all(res.pp_h4 > 0.99 for res in cb_hi["results"])

    # Exact conjugate formula check on low-effect batch (no hard floor at 16.0)
    pairs_lo = []
    for sd in range(8):
        rng = np.random.default_rng(9500 + sd)
        pairs_lo.append({
            "z1": L @ rng.standard_normal(60) + 5.0 * R[:, 30],
            "z2": L @ rng.standard_normal(60) + 5.0 * R[:, 30],
            "R": R,
        })
    cb_lo = apsidal.coloc_batch(pairs_lo, n_threads=1)
    assert cb_lo["diagnostics"]["v_alt1"] != 16.0
    assert math.isfinite(cb_lo["diagnostics"]["v_alt1"]) and cb_lo["diagnostics"]["v_alt1"] > 0.0

# ==============================================================================
# v0.7.0 Regression & Mutant-Verified Invariance / Audit Tests
# ==============================================================================


def test_v070_om_invariance_equicorr60_and_near_eps_and_coloc():
    """O(m)-invariant Matern-3/2 pooling + ZCA Kent-Tyler overlap pass equicorr & near-eps (< 1e-10)."""
    p = 60
    R_eq = np.full((p, p), 0.4, dtype=np.float64)
    np.fill_diagonal(R_eq, 1.0)
    L_eq = np.linalg.cholesky(R_eq)

    def unperm(v: np.ndarray, perm: np.ndarray) -> np.ndarray:
        out = np.empty_like(v)
        out[perm] = v
        return out

    # (1) Equicorr finemap with spike (seed 9, +6.0; fails on v0.6.0, passes < 1e-10 on v0.7.0+)
    rng = np.random.default_rng(9)
    z1 = L_eq @ rng.standard_normal(p)
    z1[0] += 6.0
    r0 = apsidal.finemap(z1, R_eq, n_threads=1)
    max_dpip = 0.0
    for sd in range(6):
        perm = np.random.default_rng(100 + sd).permutation(p)
        rt = apsidal.finemap(z1[perm], R_eq[np.ix_(perm, perm)], n_threads=1)
        max_dpip = max(max_dpip, float(np.max(np.abs(unperm(rt.pip, perm) - r0.pip))))
    assert max_dpip < 1e-10, f"equicorr finemap max_dpip={max_dpip}"

    # (2) Equicorr pure-null rho=0.5 coloc overlap invariance (fails ~0.053 on v0.6.0)
    e1 = L_eq @ np.random.default_rng(1).standard_normal(p)
    e2 = 0.5 * e1 + math.sqrt(0.75) * (L_eq @ np.random.default_rng(2).standard_normal(p))
    c0 = apsidal.coloc(e1, e2, R_eq, n_threads=1)
    max_drho = 0.0
    for sd in range(6):
        perm = np.random.default_rng(200 + sd).permutation(p)
        ct = apsidal.coloc(e1[perm], e2[perm], R_eq[np.ix_(perm, perm)], n_threads=1)
        max_drho = max(max_drho, abs(ct.rho_overlap - c0.rho_overlap))
    assert max_drho < 1e-10, f"equicorr coloc max_drho={max_drho}"

    # (3) Strictly distinct near-machine-epsilon gap (~3.33e-15) coloc invariance
    vals, vecs = np.linalg.eigh(R_eq)
    vals_c = vals.copy()
    for i in range(p - 1):
        vals_c[i] = 0.6 + (i - (p - 2) / 2.0) * 3.33e-15
    R_c = (vecs * vals_c) @ vecs.T
    R_c = 0.5 * (R_c + R_c.T)
    dc = np.sqrt(np.diag(R_c))
    R_c = R_c / np.outer(dc, dc)
    np.fill_diagonal(R_c, 1.0)
    z2 = L_eq @ np.random.default_rng(3).standard_normal(p)
    z2[0] += 8.0
    cc0 = apsidal.coloc(z1, z2, R_c, n_threads=1)
    cn0 = apsidal.coloc(e1, e2, R_c, n_threads=1)
    max_dh4 = max_drho_c = 0.0
    for sd in range(6):
        perm = np.random.default_rng(300 + sd).permutation(p)
        Rp = R_c[np.ix_(perm, perm)]
        cct = apsidal.coloc(z1[perm], z2[perm], Rp, n_threads=1)
        cnt = apsidal.coloc(e1[perm], e2[perm], Rp, n_threads=1)
        max_dh4 = max(max_dh4, abs(cct.pp_h4 - cc0.pp_h4))
        max_drho_c = max(max_drho_c, abs(cnt.rho_overlap - cn0.rho_overlap))
    assert max_dh4 < 1e-10 and max_drho_c < 1e-10, f"near-eps max_dh4={max_dh4}, max_drho={max_drho_c}"


def test_v070_canon_c06_c07_c11_continuity():
    """Canonicalizations c06 (no 2e-5 snap), c07 (no 1e-5 LL floor), and c11 (exact median root 1.0)."""
    from apsidal import _finemap as F, _spectral as S

    # c06: tiny s in (0, 2e-5) is NOT snapped to 0.0 (v0.6.0 snaps s <= 2e-5 -> 0.0)
    lam_c6 = np.geomspace(1e-3, 10.0, 60)
    s_true = 1.0e-5
    q_c6 = (1.0 - s_true) * lam_c6 + s_true
    _, s_est_g, _ = F._estimate_noise_params(lam_c6, q_c6, allow_tau=False, robust_sigma=False, use_native=False)
    assert 0.0 < s_est_g < 2e-5, f"c06 expected continuous tiny s in (0, 2e-5), got {s_est_g}"
    _, s_est_4, _, _ = F._estimate_noise_4(lam_c6, q_c6, allow_tau=False, use_native=False)
    assert 0.0 < s_est_4 < 2e-5, f"c06 _estimate_noise_4 expected s in (0, 2e-5), got {s_est_4}"

    # c07: _gauss_mle_ll uses exact s_eff = s (no 1e-5 floor) when null-space energy is tiny
    lam_c7 = np.array([0.0, 0.0, 0.5, 1.0, 2.0, 4.0], dtype=np.float64)
    q_c7 = np.array([1e-7, 1e-7, 0.5, 1.0, 2.0, 4.0], dtype=np.float64)
    ll_7, s2_7, s_7, t2_7 = F._gauss_mle_ll(lam_c7, q_c7, use_native=False)
    d_exact = S.spectral_variance(lam_c7, s2_7, s_7, t2_7)
    ll_exact = float(-0.5 * np.sum(np.log(d_exact) + q_c7 / d_exact))
    assert abs(ll_7 - ll_exact) < 1e-9, f"c07 LL floored at 1e-5: ll={ll_7}, ll_exact={ll_exact}, s={s_7}"

    # c11: _estimate_robust_s_loo solves exact median ratio == 1.0 (not 1.05)
    p = 80
    R = _ar1(p, 0.85)
    spec = S.prepare_spectral_ld(R)
    d_min = (1.0 - 2e-3) * spec.lam + 2e-3
    inv_d = 1.0 / d_min
    p_diag = spec.precision_diag(inv_d, 0.0)
    # Construct z so exact LOO chi2 ratio at s_min equals 1.03 at every SNP (v0.6.0 returns 2e-3 since 1.03 <= 1.05)
    R_min = (1.0 - 2e-3) * R + 2e-3 * np.eye(p)
    signs = np.where(np.arange(p) % 2 == 0, 1.0, -1.0)
    z_c11 = R_min @ (signs * np.sqrt(1.03 * F._CHI2_1_MEDIAN * p_diag))
    s_rob = F._estimate_robust_s_loo(spec, spec.U.T @ z_c11, 1.0, z=z_c11)
    assert s_rob > 2e-3, f"c11 expected s_rob > 2e-3 at exact ratio=1.03, got {s_rob}"


def test_v070_annot_em_scale_invariance():
    """finemap_batch EM stopping is invariant to rescaling annotation columns by 1e3 or 1e5."""
    R = _ar1(50, 0.7)
    L = np.linalg.cholesky(R)
    rng = np.random.default_rng(77)
    loci_1, loci_3, loci_5 = [], [], []
    for _ in range(12):
        A = np.zeros((50, 2), dtype=np.float64)
        A[:5, 0] = 1.0
        A[25:30, 1] = 1.0
        z = L @ rng.standard_normal(50) + 6.5 * R[:, int(rng.integers(0, 5))]
        loci_1.append({"z": z, "R": R, "annotations": A})
        loci_3.append({"z": z, "R": R, "annotations": A * 1e3})
        loci_5.append({"z": z, "R": R, "annotations": A * 1e5})
    b1 = apsidal.finemap_batch(loci_1, n_threads=1)
    b3 = apsidal.finemap_batch(loci_3, n_threads=1)
    b5 = apsidal.finemap_batch(loci_5, n_threads=1)
    d3 = max(float(np.max(np.abs(r1.pip - r3.pip))) for r1, r3 in zip(b1["results"], b3["results"]))
    d5 = max(float(np.max(np.abs(r1.pip - r5.pip))) for r1, r5 in zip(b1["results"], b5["results"]))
    assert d3 < 1e-12 and d5 < 1e-12, f"scale invariance violated: d3={d3}, d5={d5}"
    assert b1["diagnostics"]["em_iters"] == b3["diagnostics"]["em_iters"] == b5["diagnostics"]["em_iters"]


def test_v070_partial_annotations_and_partial_nlist():
    """Partial annotations warn & fit annotated subset; partial n_list raises ValueError."""
    R = _ar1(40, 0.7)
    L = np.linalg.cholesky(R)
    rng = np.random.default_rng(7022)
    loci = []
    for i in range(12):
        A = np.zeros((40, 1), dtype=np.float64)
        A[:4, 0] = 1.0
        z = L @ rng.standard_normal(40) + 6.5 * R[:, int(rng.integers(0, 4))]
        loc = {"z": z, "R": R}
        if i < 11:
            loc["annotations"] = A
        loci.append(loc)
    with pytest.warns(UserWarning, match="omit 'annotations'"):
        out = apsidal.finemap_batch(loci, n_threads=1)
    assert out["annotation_weights"] is not None and len(out["annotation_weights"]) == 1
    assert out["diagnostics"]["has_annotations"] is True

    z1 = L @ rng.standard_normal(40) + 6.0 * R[:, 10]
    z2 = L @ rng.standard_normal(40) + 6.0 * R[:, 10]
    with pytest.raises(ValueError, match="n_list"):
        apsidal.finemap_multi_ancestry([z1, z2], [R, R], n_list=[400000.0, None], n_threads=1)


def test_v070_multi_masked_nonpsd_continuity():
    """finemap_multi_ancestry is continuous across masked cross-LD 0.0 -> 1e-8 -> 1e-6 -> 1e-4 on non-PSD LD."""
    rng = np.random.default_rng(123)
    p = 40
    R0 = _ar1(p, 0.8)
    E = rng.standard_normal((p, p))
    E = 0.5 * (E + E.T)
    np.fill_diagonal(E, 0.0)
    R_nonpsd = np.clip(R0 + 0.12 * E, -0.99, 0.99)
    np.fill_diagonal(R_nonpsd, 1.0)
    assert float(np.min(np.linalg.eigvalsh(R_nonpsd))) < -0.1
    L0 = np.linalg.cholesky(R0)
    z1 = L0 @ rng.standard_normal(p) + 6.0 * R0[:, 10]
    z2 = L0 @ rng.standard_normal(p) + 6.0 * R0[:, 10]
    m1 = np.ones(p, dtype=bool)
    m1[-1] = False
    m2 = np.ones(p, dtype=bool)

    pips = []
    for cld in (0.0, 1e-12, 1e-8, 1e-6, 1e-4):
        R1_t = R_nonpsd.copy()
        R1_t[-1, :-1] = cld
        R1_t[:-1, -1] = cld
        res = apsidal.finemap_multi_ancestry([z1, z2], [R1_t, R_nonpsd], masks=[m1, m2], n_threads=1)
        pips.append(res.pip)
    max_step = max(float(np.max(np.abs(pips[i + 1] - pips[i]))) for i in range(len(pips) - 1))
    assert max_step < 1e-8, f"non-PSD masked cross-LD cliff: max_step={max_step}"


def test_v070_repair_s_loo_p499_p500_continuity():
    """_estimate_robust_s_loo has zero jump from p=499 to p=500 when adding unlinked variants."""
    from apsidal import _finemap as F, _spectral as S

    R24_true = _ar1(24, 0.9)
    rg0 = np.random.default_rng(42)
    G24 = rg0.standard_normal((40, 24)) @ np.linalg.cholesky(R24_true).T
    R24_mis = np.corrcoef(G24, rowvar=False)
    R24_mis = 0.5 * (R24_mis + R24_mis.T)
    np.fill_diagonal(R24_mis, 1.0)
    L24_t = np.linalg.cholesky(R24_true)

    for sd in range(4):
        rg = np.random.default_rng(600 + sd)
        z24 = L24_t @ rg.standard_normal(24) + 5.0 * R24_true[:, 10]
        zu = rg.standard_normal(476)
        sv = []
        for p_tot in (499, 500):
            Rb = np.eye(p_tot)
            Rb[:24, :24] = R24_mis
            zb = np.concatenate([z24, zu[: p_tot - 24]])
            sp = S.prepare_spectral_ld(Rb)
            sv.append(F._estimate_robust_s_loo(sp, sp.U.T @ zb, 1.0, z=zb))
        assert abs(sv[0] - sv[1]) == 0.0, f"seed={sd} p499->500 jump: {sv[0]} -> {sv[1]}"

    # Breakdown resistance: 2-SNP linked pair with 1-SNP spike still rejected cleanly
    R2 = np.eye(100)
    R2[0, 1] = R2[1, 0] = 0.85
    L2 = np.linalg.cholesky(R2)
    z_spk = L2 @ np.random.default_rng(1234).standard_normal(100)
    z_spk[0] += 10.0
    assert len(apsidal.finemap(z_spk, R2, n_threads=1).credible_sets) == 0


def test_v070_coloc_select_best_pair_role_swap():
    """coloc _select_best_pair uses non-saturating log-odds and averages exact symmetric ties."""
    p = 60
    R = np.eye(p)
    # (1) Asymmetric saturated PP.H4 == 1.0 pair: swapping trait order must leave snp_pp_h4 invariant
    x = np.zeros(p)
    y = np.zeros(p)
    x[:2] = [20.0, 15.0]
    y[:2] = [13.0, 18.0]
    for ov in (None, 0.0):
        c_xy = apsidal.coloc(x, y, R, rho_overlap=ov, n_threads=1)
        c_yx = apsidal.coloc(y, x, R, rho_overlap=ov, n_threads=1)
        assert float(np.max(np.abs(c_xy.snp_pp_h4 - c_yx.snp_pp_h4))) < 1e-12
        assert c_xy.snp_pp_h4[1] > 0.999999

    # (2) Exact symmetric tie: [0.5, 0.5] in both trait orders AND under SNP swap 0 <-> 1
    xs = np.zeros(p)
    ys = np.zeros(p)
    xs[:2] = [20.0, 15.0]
    ys[:2] = [15.0, 20.0]
    perm = np.arange(p)
    perm[0], perm[1] = 1, 0
    for ov in (None, 0.0):
        cs_xy = apsidal.coloc(xs, ys, R, rho_overlap=ov, n_threads=1)
        cs_yx = apsidal.coloc(ys, xs, R, rho_overlap=ov, n_threads=1)
        cs_pm = apsidal.coloc(xs[perm], ys[perm], R, rho_overlap=ov, n_threads=1)
        assert abs(cs_xy.snp_pp_h4[0] - 0.5) < 1e-12 and abs(cs_xy.snp_pp_h4[1] - 0.5) < 1e-12
        assert float(np.max(np.abs(cs_xy.snp_pp_h4 - cs_yx.snp_pp_h4))) < 1e-12
        assert float(np.max(np.abs(cs_xy.snp_pp_h4 - cs_pm.snp_pp_h4[perm]))) < 1e-12



def test_v080_exact_gated_elbo_identity_and_correlated_lower_bound():
    """Returned ELBO equals exact Bernoulli-gated variational bound and never exceeds exact marginal."""
    import itertools
    import math
    from apsidal import _finemap, _spectral

    cases = [
        (np.array([0.5, -0.5, 0.0, 0.0]), np.eye(4)),
        (np.array([7.0, 7.0, 0.0, 0.0]), np.eye(4)),
        (np.array([7.0, -7.0, 0.0, 0.0]), np.eye(4)),
        (np.array([6.0, -5.0, 4.0, 0.0]), np.eye(4)),
        (np.array([5.5, -5.5, 0.2, -0.1]), 0.4 * np.ones((4, 4)) + 0.6 * np.eye(4)),
        (np.array([6.5, 0.5, -6.0, 0.2]), 0.7 ** np.abs(np.arange(4)[:, None] - np.arange(4)[None, :])),
    ]
    for z, R in cases:
        p = len(z)
        f = apsidal.finemap(z, R, n_threads=1)
        assert f.converged
        assert f.diagnostics["log_bf_repair"] == 0.0
        spec = _spectral.prepare_spectral_ld(R, n_threads=1)
        U, lam = spec.U, spec.lam
        lam_max = max(1e-12, float(np.max(lam)))
        tol_lam = max(1e-6 * lam_max, max(0.0, -spec.lam_min_raw))
        lc = np.where((lam > tol_lam) | spec.is_isolated, lam, 0.0)
        ml2 = float(np.sum(lc * lc)) / float(p)
        mg = float(np.sum((4.0 * lc) / ((1.0 + lc) * (1.0 + lc)))) / float(p)
        s2, sm, t2, ar = f.sigma2, f.s_mismatch, f.tau2_inf, float(f.diagnostics["a_res"])
        dv = _spectral.spectral_variance(lc, s2, sm, t2, a_res=ar)
        uz = U.T @ z
        dv = _spectral.apply_isolated_ld_variance(spec, dv, lc, uz, s2, sm, z_vec=z, a_res=ar)
        lh, _, _ = _finemap._effective_mean_spectrum(spec, lc, s2, sm, t2, ar, ml2, mg)
        k = f.alpha.shape[0]
        if k == 0:
            marg = -0.5 * float(np.sum(np.log(dv) + (uz * uz) / dv))
            assert abs(f.elbo - marg) < 1e-12
            continue
        pi = 1.0 / (2.0 + float(f.diagnostics["m_eff"]))
        lpo = math.log(1.0 + max(1.0, float(f.diagnostics["m_eff"])))
        h = f.mu2 - f.mu ** 2
        v = np.array([
            float(h[l, int(np.argmax(f.alpha[l]))])
            * math.exp(
                float(f.mu[l, int(np.argmax(f.alpha[l]))]) ** 2 / float(h[l, int(np.argmax(f.alpha[l]))])
                - 2.0 * float(f.lbf_variable[l, int(np.argmax(f.alpha[l]))])
            )
            for l in range(k)
        ])
        q = np.array([_spectral.sigmoid(float(lm) - lpo) for lm in f.lbf])
        prior = np.r_[1.0 - pi, pi * f.prior_weights]
        post = np.c_[1.0 - q, q[:, None] * f.alpha]
        col_u = U * lh[None, :]
        inv_d = 1.0 / dv
        logdet_d = float(np.sum(np.log(dv)))
        exact_terms = []
        bound_terms = []
        for J in itertools.product(range(p + 1), repeat=k):
            lpr = 0.0
            w = 1.0
            loss = 0.0
            res_u = uz.copy()
            spread_u = np.zeros(p, dtype=float)
            Sig = np.diag(dv)
            for i, j in enumerate(J):
                lpr += math.log(prior[j])
                w *= float(post[i, j])
                if j == 0:
                    continue
                a = j - 1
                cu = col_u[a]
                Sig += v[i] * np.outer(cu, cu)
                res_u -= f.mu[i, a] * cu
                spread_u += h[i, a] * (cu * cu)
                loss += 0.5 * (f.mu2[i, a] / v[i] - 1.0 - math.log(max(h[i, a], 1e-300) / v[i]))
            L_chol = np.linalg.cholesky(Sig)
            logdet_S = 2.0 * float(np.sum(np.log(np.diag(L_chol))))
            y_sol = np.linalg.solve(L_chol, uz)
            exact_terms.append(lpr - 0.5 * (logdet_S + float(y_sol @ y_sol)))
            if w > 0.0:
                exp_ll = -0.5 * (logdet_d + float(np.sum((res_u * res_u + spread_u) * inv_d)))
                bound_terms.append(w * (lpr - math.log(w) - loss + exp_ll))
        marginal = float(np.logaddexp.reduce(exact_terms))
        bound = math.fsum(bound_terms)
        assert f.elbo <= marginal + 1e-12, (f.elbo, marginal)
        assert abs(f.elbo - bound) < 1e-11, (f.elbo, bound)

    # Single-variant exact marginal equality
    for zv in (0.5, 2.5, 8.0):
        f1 = apsidal.finemap(np.array([zv]), np.array([[1.0]]), n_threads=1)
        if f1.alpha.shape[0] == 0:
            marg1 = -0.5 * zv * zv
        else:
            lpo1 = math.log(2.0)
            marg1 = -0.5 * zv * zv + _finemap._softplus_scalar(float(f1.lbf[0]) - lpo1) - _finemap._softplus_scalar(-lpo1)
        assert abs(f1.elbo - marg1) < 1e-12


def test_v080_gated_elbo_thin_dense_parity_and_kl_nonpositive():
    """Exact gated ELBO matches between dense and thin FactoredLD and _ser_neg_kl_exact is <= 0."""
    import math
    from apsidal import _finemap

    rng = np.random.default_rng(8080)
    X = rng.standard_normal((80, 120))
    X = X - X.mean(axis=0, keepdims=True)
    X = X / np.sqrt(np.mean(X * X, axis=0, keepdims=True))
    fld = apsidal.FactoredLD(X)
    R = (X.T @ X) / 80.0
    z = (X.T @ rng.standard_normal(80)) / math.sqrt(80.0) + 0.05 * rng.standard_normal(120) + 9.0 * R[:, 15] - 4.2 * R[:, 70]
    r_dense = apsidal.finemap(z, R, n_threads=1)
    r_thin = apsidal.finemap(z, fld, n_threads=1)
    assert np.isfinite(r_dense.elbo) and np.isfinite(r_thin.elbo)
    assert r_dense.alpha.shape[0] >= 1 and r_thin.alpha.shape[0] >= 1
    assert abs(r_dense.elbo - r_thin.elbo) < 1e-6, (r_dense.elbo, r_thin.elbo)

    # Direct conditional KL helper is strictly <= 0 and matches exact SER identity at creation (a, c)
    a_v = np.array([1.2, 0.8, 1.5, 1.0], dtype=np.float64)
    c_v = np.array([3.5, -2.0, 0.5, 0.1], dtype=np.float64)
    lp = np.full(4, -math.log(4.0), dtype=np.float64)
    al, mu, mu2, lv, lm, vl = _finemap._ser_step(a_v, c_v, lp, use_native=False)
    nkl_a = _finemap._ser_neg_kl_exact(al, mu, mu2, vl, lp, a_used=a_v)
    nkl_b = _finemap._ser_neg_kl_exact(al, mu, mu2, vl, lp, a_used=None)
    nkl_ser = float(lm - np.sum(al * (c_v * mu - 0.5 * a_v * mu2)))
    assert nkl_a <= 1e-15
    assert abs(nkl_a - nkl_ser) < 1e-12
    assert abs(nkl_a - nkl_b) < 1e-12


def test_v080_projector_ridge_permutation():
    """Scaled-projector LD matrices R^2 = c R are permutation-invariant and smooth under perturbation."""
    for q, h, a in ((5, 1, 8.0), (3, 2, 16.0)):
        r_blk = np.full((q, q), -1.0 / (q - 1), dtype=np.float64)
        np.fill_diagonal(r_blk, 1.0)
        R = np.kron(np.eye(h, dtype=np.float64), r_blk)
        z_base = np.zeros(q * h, dtype=np.float64)
        z_base[:q] = -1.0
        z_base[0] = a
        pips_c, pips_p, s2s, elbos = [], [], [], []
        for j in range(q):
            xj = z_base.copy()
            xj[:q] = np.roll(z_base[:q], j)
            rc = apsidal.finemap(xj, R, n_threads=1)
            rp = apsidal.finemap(xj, R, backend="numpy", n_threads=1)
            assert rc.converged and rp.converged
            assert float(np.max(np.abs(rc.pip - rp.pip))) < 1e-12
            assert abs(rc.sigma2 - rp.sigma2) < 1e-12
            assert abs(rc.tau2_inf - rp.tau2_inf) < 1e-12
            pips_c.append(float(rc.pip[j]))
            pips_p.append(float(rp.pip[j]))
            s2s.append(float(rc.sigma2))
            elbos.append(float(rc.elbo))
        assert max(pips_c) - min(pips_c) < 1e-12, f"(q={q},h={h}) cpp pips={pips_c}"
        assert max(pips_p) - min(pips_p) < 1e-12, f"(q={q},h={h}) py pips={pips_p}"
        assert max(s2s) - min(s2s) < 1e-11, f"(q={q},h={h}) s2s={s2s}"
        assert max(elbos) - min(elbos) < 1e-11, f"(q={q},h={h}) elbos={elbos}"

    # Continuity sweep R_eps = R_5 + eps * E across eps in [0, 1e-2]: smooth along this direction (8/30 random directions can still jump)
    r5 = np.full((5, 5), -0.25, dtype=np.float64)
    np.fill_diagonal(r5, 1.0)
    E = np.array(
        [
            [0.0, 1.0, -1.0, 0.5, -0.5],
            [1.0, 0.0, 0.3, -0.8, 0.2],
            [-1.0, 0.3, 0.0, 0.4, -0.7],
            [0.5, -0.8, 0.4, 0.0, 0.6],
            [-0.5, 0.2, -0.7, 0.6, 0.0],
        ],
        dtype=np.float64,
    )
    z5 = np.array([8.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float64)
    prev_s2 = None
    prev_pip = None
    for eps in (0.0, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2):
        res = apsidal.finemap(z5, r5 + eps * E, n_threads=1)
        if prev_s2 is not None:
            assert abs(res.sigma2 - prev_s2) < 1e-2, f"cliff at eps={eps}: {prev_s2} -> {res.sigma2}"
            assert abs(float(res.pip[0]) - prev_pip) < 1e-4, f"pip cliff at eps={eps}: {prev_pip} -> {res.pip[0]}"
        prev_s2 = float(res.sigma2)
        prev_pip = float(res.pip[0])


def test_v080_sparse_powerlaw_block_dense_parity():
    """Sparse input on power-law block LD (p=1,200) must match dense finemap closely."""
    import scipy.sparse as sp
    rng = np.random.default_rng(80801)
    blocks = []
    for b in range(40):
        rho = 0.88 + 0.08 * (b % 2)
        ix = np.arange(30)
        blocks.append(rho ** np.abs(ix[:, None] - ix[None, :]))
    R_dense = np.zeros((1200, 1200), dtype=np.float64)
    for b, blk in enumerate(blocks):
        s = b * 30
        R_dense[s:s + 30, s:s + 30] = blk
    R_sp = sp.csr_matrix(R_dense)
    L = np.linalg.cholesky(R_dense)
    z = L @ rng.standard_normal(1200)
    for c_idx in (45, 315, 675, 1005):
        z += 8.0 * R_dense[:, c_idx]
    r_d = apsidal.finemap(z, R_dense, backend="numpy", n_threads=1)
    r_s = apsidal.finemap(z, R_sp, backend="numpy", n_threads=1)
    assert float(np.max(np.abs(r_d.pip - r_s.pip))) < 1e-4
    assert [cs["indices"] for cs in r_d.credible_sets] == [cs["indices"] for cs in r_s.credible_sets]


def test_v090_stieltjes_deriv_and_post_c0_elbo():
    """v0.9.0 uses 4*lam/(1+lam)^2 basis and recomputes exact variational ELBO after post_c0."""
    import itertools
    import math
    from apsidal import _finemap, _reference, _spectral

    # 1. Stieltjes derivative basis 4*lam/(1+lam)^2 in spectral_variance + dense twin reference
    lam_v = np.array([0.0, 0.25, 1.0, 4.0], dtype=np.float64)
    got_d = _spectral.spectral_variance(lam_v, 1.0, 0.0, 0.0, a_res=0.5)
    exp_d = np.maximum(lam_v + 0.5 * (4.0 * lam_v) / ((1.0 + lam_v) ** 2), 1e-12)
    assert np.allclose(got_d, exp_d, atol=1e-14, rtol=0.0)
    assert abs(_spectral.spectral_variance_scalar(2.0, 1.0, 0.0, 0.0, a_res=0.5) - (2.0 + 0.5 * 8.0 / 9.0)) < 1e-14
    rng = np.random.default_rng(90901)
    R_tw = 0.6 ** np.abs(np.arange(8)[:, None] - np.arange(8)[None, :])
    z_tw = rng.standard_normal(8) + 6.0 * R_tw[:, 2]
    sp_tw = _spectral.prepare_spectral_ld(R_tw, n_threads=1)
    lp_tw = np.full(8, -math.log(8.0))
    lpo_tw = math.log(1.0 + sp_tw.m_eff)
    ref_tw = _reference.reference_finemap_fixed_noise(z_tw, R_tw, sigma2=1.2, s=0.08, tau2=0.05, a_res=0.4)
    fast_tw = _finemap._run_ibss_fit(
        sp_tw, sp_tw.U.T @ z_tw, lp_tw, lp_tw, 1.2, 0.08, 0.05, lpo_tw, 0.5, 8,
        max_phase2=80, lock_noise_phase1=True, lock_noise_phase2=True, a_res_init=0.4,
    )
    qa_tw = np.array([_spectral.sigmoid(lm - lpo_tw) for lm in fast_tw["lbfs"]])[:, None]
    pip_tw = 1.0 - np.prod(1.0 - np.clip(qa_tw * np.stack(fast_tw["alphas"]), 0.0, 1.0), axis=0)
    assert float(np.max(np.abs(ref_tw["pip"] - pip_tw))) < 1e-11

    # 2. Multi-component mismatched locus (L >= 2, s_mis > 0): post_c0 fires & exact ELBO holds
    rng2 = np.random.default_rng(9091)
    checked = 0
    for _ in range(40):
        p = 5
        Xt = rng2.standard_normal((120, p))
        Xt[:, 1] = 0.85 * Xt[:, 0] + 0.5 * rng2.standard_normal(120)
        Xt[:, 3] = 0.85 * Xt[:, 2] + 0.5 * rng2.standard_normal(120)
        Xt -= Xt.mean(0, keepdims=True)
        Xt /= np.sqrt(np.mean(Xt ** 2, 0, keepdims=True))
        Rt = (Xt.T @ Xt) / 120.0
        np.fill_diagonal(Rt, 1.0)
        Xr = rng2.standard_normal((15, p))
        Xr[:, 1] = 0.6 * Xr[:, 0] + 0.8 * rng2.standard_normal(15)
        Xr[:, 3] = 0.6 * Xr[:, 2] + 0.8 * rng2.standard_normal(15)
        Xr -= Xr.mean(0, keepdims=True)
        Xr /= np.sqrt(np.mean(Xr ** 2, 0, keepdims=True))
        Rr = (Xr.T @ Xr) / 15.0
        np.fill_diagonal(Rr, 1.0)
        ve, ue = np.linalg.eigh(Rt)
        Lt = (ue * np.sqrt(np.maximum(ve, 0.0))) @ ue.T
        z = Lt @ rng2.standard_normal(p) + 7.5 * Rt[:, 0] - 7.0 * Rt[:, 2] + 0.6 * rng2.standard_normal(p)
        fd = apsidal.finemap(z, Rr, n_threads=1)
        ff = apsidal.finemap(z, apsidal.FactoredLD(Xr), n_threads=1)
        if fd.alpha.shape[0] < 2 or fd.s_mismatch <= 0.0 or fd.diagnostics["log_bf_repair"] != 0.0:
            continue
        checked += 1
        assert abs(fd.elbo - ff.elbo) < 1e-10
        spec = _spectral.prepare_spectral_ld(Rr, n_threads=1)
        U, lam = spec.U, spec.lam
        tol = max(1e-6 * max(1e-12, float(np.max(lam))), max(0.0, -spec.lam_min_raw))
        lc = np.where((lam > tol) | spec.is_isolated, lam, 0.0)
        ml2 = float(np.sum(lc * lc)) / float(p)
        mg = float(np.sum((4.0 * lc) / ((1.0 + lc) ** 2))) / float(p)
        s2, sm, t2, ar = fd.sigma2, fd.s_mismatch, fd.tau2_inf, float(fd.diagnostics["a_res"])
        dv = _spectral.spectral_variance(lc, s2, sm, t2, a_res=ar)
        uz = U.T @ z
        dv = _spectral.apply_isolated_ld_variance(spec, dv, lc, uz, s2, sm, z_vec=z, a_res=ar)
        lh, _, _ = _finemap._effective_mean_spectrum(spec, lc, s2, sm, t2, ar, ml2, mg)
        k = fd.alpha.shape[0]
        pi = 1.0 / (2.0 + float(fd.diagnostics["m_eff"]))
        lpo = math.log(1.0 + max(1.0, float(fd.diagnostics["m_eff"])))
        h = fd.mu2 - fd.mu ** 2
        v = np.array([
            float(h[l, int(np.argmax(fd.alpha[l]))]) * math.exp(
                float(fd.mu[l, int(np.argmax(fd.alpha[l]))]) ** 2 / float(h[l, int(np.argmax(fd.alpha[l]))])
                - 2.0 * float(fd.lbf_variable[l, int(np.argmax(fd.alpha[l]))])
            )
            for l in range(k)
        ])
        q = np.array([_spectral.sigmoid(float(lm) - lpo) for lm in fd.lbf])
        prior = np.r_[1.0 - pi, pi * fd.prior_weights]
        post = np.c_[1.0 - q, q[:, None] * fd.alpha]
        col_u = U * lh[None, :]
        inv_d = 1.0 / dv
        logdet_d = float(np.sum(np.log(dv)))
        exact_terms, bound_terms = [], []
        for J in itertools.product(range(p + 1), repeat=k):
            lpr, w, loss = 0.0, 1.0, 0.0
            res_u = uz.copy()
            spread_u = np.zeros(p, dtype=float)
            Sig = np.diag(dv)
            for i, j in enumerate(J):
                lpr += math.log(prior[j])
                w *= float(post[i, j])
                if j == 0:
                    continue
                a = j - 1
                cu = col_u[a]
                Sig += v[i] * np.outer(cu, cu)
                res_u -= fd.mu[i, a] * cu
                spread_u += h[i, a] * (cu * cu)
                loss += 0.5 * (fd.mu2[i, a] / v[i] - 1.0 - math.log(max(h[i, a], 1e-300) / v[i]))
            Lc = np.linalg.cholesky(Sig)
            y_sol = np.linalg.solve(Lc, uz)
            exact_terms.append(lpr - 0.5 * (2.0 * float(np.sum(np.log(np.diag(Lc)))) + float(y_sol @ y_sol)))
            if w > 0.0:
                exp_ll = -0.5 * (logdet_d + float(np.sum((res_u * res_u + spread_u) * inv_d)))
                bound_terms.append(w * (lpr - math.log(w) - loss + exp_ll))
        marginal = float(np.logaddexp.reduce(exact_terms))
        bound = math.fsum(bound_terms)
        assert fd.elbo <= marginal + 1e-10
        assert abs(fd.elbo - bound) < 1e-10
    assert checked >= 1


def test_v090_posterior_weighted_offdiag_purity():
    """Posterior-weighted off-diagonal coherence rho_off>=0.50 in both _finemap and _multi."""
    from apsidal import _finemap, _multi, _spectral

    # 1. CARD9-like set: high-LD core (0,1: r=0.95) + small tail SNP (2: r=0.35), min|r|=0.35 < 0.50
    R = np.array(
        [
            [1.00, 0.95, 0.35, 0.00],
            [0.95, 1.00, 0.35, 0.00],
            [0.35, 0.35, 1.00, 0.00],
            [0.00, 0.00, 0.00, 1.00],
        ],
        dtype=np.float64,
    )
    alpha = np.array([0.48, 0.45, 0.04, 0.03], dtype=np.float64)
    css = _finemap._extract_credible_sets(R, [alpha], [15.0], [1.0], [0.999], 0.95, 2.0)
    assert len(css) == 1 and css[0]["indices"] == [0, 1, 2]
    assert css[0]["min_abs_corr"] < 0.50

    # Sync check in _multi._extract_mv_cs
    masks = [np.ones(4, dtype=bool), np.ones(4, dtype=bool)]
    css_m = _multi._extract_mv_cs([R, R], masks, [alpha], [15.0], [1.0], [0.999], 0.95, 2.0)
    assert len(css_m) == 1 and css_m[0]["indices"] == [0, 1, 2]

    # 2. Exact permutation and sign-flip invariance
    perm = np.array([2, 0, 3, 1])
    sgn = np.array([-1.0, 1.0, -1.0, 1.0])
    Rp = R[np.ix_(perm, perm)] * np.outer(sgn, sgn)
    ap_p = alpha[perm]
    css_p = _finemap._extract_credible_sets(Rp, [ap_p], [15.0], [1.0], [0.999], 0.95, 2.0)
    assert len(css_p) == 1
    assert sorted(int(perm[i]) for i in css_p[0]["indices"]) == css[0]["indices"]

    # 3. 1-SNP CS has purity == 1.0 (retained), uncorrelated multi-SNP CS has rho_off == 0.0 (rejected)
    alpha_1 = np.array([0.99, 0.005, 0.003, 0.002], dtype=np.float64)
    css_1 = _finemap._extract_credible_sets(np.eye(4), [alpha_1], [15.0], [1.0], [0.999], 0.95, 2.0)
    assert len(css_1) == 1 and css_1[0]["indices"] == [0]
    alpha_unc = np.array([0.85, 0.12, 0.02, 0.01], dtype=np.float64)
    css_unc = _finemap._extract_credible_sets(np.eye(4), [alpha_unc], [15.0], [1.0], [0.999], 0.95, 2.0)
    assert len(css_unc) == 0
    css_unc_m = _multi._extract_mv_cs([np.eye(4)], [np.ones(4, dtype=bool)], [alpha_unc], [15.0], [1.0], [0.999], 0.95, 2.0)
    assert len(css_unc_m) == 0


def test_v090_factored_lowrank_elbo_no_cancellation():
    """Low-rank FactoredLD orthogonal residual avoids float64 cancellation in tail energy & ELBO."""
    import math
    from apsidal import _spectral

    rng = np.random.default_rng(90903)
    p, n_ref = 20, 6
    X = rng.standard_normal((n_ref, p))
    X -= X.mean(axis=0, keepdims=True)
    X /= np.sqrt(np.mean(X * X, axis=0, keepdims=True))
    fld = apsidal.FactoredLD(X)
    spec = _spectral.prepare_spectral_ld(fld, n_threads=1)
    assert spec.is_thin and spec.n_null_implicit > 0

    # Construct near-span z with huge in-span norm (1e3) and tiny orthogonal component (1e-6):
    # z.z - uz.uz loses all precision (~1e-10 rounding vs 1e-12 true energy), whereas double projection is exact.
    v_in = spec.U @ (1e3 * rng.standard_normal(spec.U.shape[1]))
    raw_perp = rng.standard_normal(p)
    raw_perp -= spec.U @ (spec.U.T @ raw_perp)
    raw_perp -= spec.U @ (spec.U.T @ raw_perp)
    raw_perp /= np.linalg.norm(raw_perp)
    eps = 1e-6
    z = v_in + eps * raw_perp
    q_tail = spec.tail_energy_from_z(z, spec.U.T @ z)
    assert abs(q_tail - eps * eps) <= 1e-4 * (eps * eps), (q_tail, eps * eps)

    # Full finemap ELBO on near-span low-rank FactoredLD must not exceed exact null marginal
    z2 = spec.U @ (spec.U.T @ ((X.T @ rng.standard_normal(n_ref)) / math.sqrt(n_ref))) + 1e-5 * raw_perp
    res = apsidal.finemap(z2, fld, n_threads=1)
    assert np.isfinite(res.elbo)
    if res.alpha.shape[0] == 0:
        s2, sm, t2, ar = res.sigma2, res.s_mismatch, res.tau2_inf, float(res.diagnostics["a_res"])
        lam = spec.lam
        tol = max(1e-6 * max(1e-12, float(np.max(lam))), max(0.0, -spec.lam_min_raw))
        lc = np.where((lam > tol) | spec.is_isolated, lam, 0.0)
        dv = _spectral.spectral_variance(lc, s2, sm, t2, a_res=ar)
        dt = _spectral.spectral_variance_scalar(spec.lam_tail, s2, sm, t2, a_res=ar)
        uz = spec.U.T @ z2
        r2 = z2 - spec.U @ uz
        r2 = r2 - spec.U @ (spec.U.T @ r2)
        marg = -0.5 * float(np.sum(np.log(dv) + (uz * uz) / dv)) - 0.5 * (
            spec.n_null_implicit * math.log(dt) + float(np.dot(r2, r2)) / dt
        )
        assert res.elbo <= marg + 1e-10


def test_v090_branchfree_tau2_zero_continuity():
    """Branch-free w_res blend eliminates tau2=0 discontinuity in both C++ and pure-Python."""
    from apsidal import _spectral

    lam_s = np.array([0.0, 0.0, 0.5, 1.0, 2.5], dtype=np.float64)
    in_s = lam_s <= 0.0
    w_s = np.ones_like(lam_s)
    prev_c = None
    max_step = 0.0
    max_cpp_py = 0.0
    saw_zero_t2 = False
    saw_pos_t2 = False
    for s_val in np.linspace(-0.20, 0.55, 1501):
        q_s = np.where(
            in_s,
            0.25,
            np.maximum(0.25 + 1.0 * lam_s + 0.8 * (4.0 * lam_s / ((1.0 + lam_s) ** 2)) + s_val * (lam_s ** 2), 1e-4),
        )
        th_c = _spectral.fit_spectral_basis_is(
            lam_s, q_s, w_s, allow_tau=True, is_null=in_s, robust=False, allow_res=True, use_native=True,
        )
        th_p = _spectral.fit_spectral_basis_is(
            lam_s, q_s, w_s, allow_tau=True, is_null=in_s, robust=False, allow_res=True, use_native=False,
        )
        max_cpp_py = max(max_cpp_py, float(np.max(np.abs(th_c - th_p))))
        if th_c[3] <= 1e-12:
            saw_zero_t2 = True
        if th_c[3] > 1e-3:
            saw_pos_t2 = True
        if prev_c is not None:
            max_step = max(max_step, float(np.max(np.abs(th_c - prev_c))))
        prev_c = th_c
    assert saw_zero_t2 and saw_pos_t2
    assert max_step < 1e-3, f"discontinuity across tau2=0: max_step={max_step}"
    assert max_cpp_py < 1e-11, f"cpp vs py mismatch: {max_cpp_py}"

def test_v010_sparse_connected_components_and_lanczos_no_cliff():
    """Layer 1 connected-component decomposition & Layer 2 Lanczos eliminate the p=2828->2829 sparse cliff."""
    from scipy import sparse
    from apsidal import _spectral

    # 1. Layer 1: multi-block sparse LD uses exact connected-component decomposition with exact dense parity
    blocks = []
    for k in range(4):
        idx_b = np.arange(80)
        rho_b = 0.75 + 0.03 * k
        blocks.append(rho_b ** np.abs(idx_b[:, None] - idx_b[None, :]))
    R_blk_sp = sparse.block_diag([sparse.coo_matrix(b) for b in blocks], format="csr")
    R_blk_dn = R_blk_sp.toarray()
    p_blk = R_blk_dn.shape[0]
    z_blk = np.zeros(p_blk, dtype=np.float64)
    z_blk += 9.0 * R_blk_dn[:, 20] + 8.0 * R_blk_dn[:, 195]
    _spectral.clear_ld_cache()
    r_blk_sp = apsidal.finemap(z_blk, R_blk_sp, n_threads=1)
    _spectral.clear_ld_cache()
    r_blk_dn = apsidal.finemap(z_blk, R_blk_dn, n_threads=1)
    assert float(np.max(np.abs(r_blk_sp.pip - r_blk_dn.pip))) < 1e-10
    assert len(r_blk_sp.credible_sets) == len(r_blk_dn.credible_sets) == 2

    # 2. Layer 2: banded sparse LD across p=2828 -> 2829 (64 MB dense crossover) has no cliff & preserves flip repair
    def make_banded_csr(p_sz: int, bw: int = 5, rho: float = 0.75) -> sparse.csr_matrix:
        diags = [np.ones(p_sz, dtype=np.float64)]
        offs = [0]
        for d in range(1, bw + 1):
            v = np.full(p_sz - d, rho ** d, dtype=np.float64)
            diags.extend([v, v])
            offs.extend([d, -d])
        return sparse.diags(diags, offs, shape=(p_sz, p_sz), format="csr")

    R2828 = make_banded_csr(2828, bw=5, rho=0.75)
    R2829 = make_banded_csr(2829, bw=5, rho=0.75)
    # Two causal signals + 1 allele-flip outlier (live v0.9.0 collapses flip repair & emits false CS at p=2829)
    z2829 = np.zeros(2829, dtype=np.float64)
    z2829 += 10.0 * R2829[:, 600].toarray().ravel()
    z2829 += 8.5 * R2829[:, 2100].toarray().ravel()
    z2829[1400] = -8.0
    z2828 = z2829[:2828].copy()

    _spectral.clear_ld_cache()
    r2828 = apsidal.finemap(z2828, R2828, n_threads=1)
    _spectral.clear_ld_cache()
    r2829_1t = apsidal.finemap(z2829, R2829, n_threads=1)
    _spectral.clear_ld_cache()
    r2829_4t = apsidal.finemap(z2829, R2829, n_threads=4)

    jump = float(np.max(np.abs(r2828.pip - r2829_1t.pip[:2828])))
    assert jump < 0.01, f"p=2828->2829 sparse cliff detected: max|dPIP|={jump:.4f}"
    assert len(r2828.credible_sets) == len(r2829_1t.credible_sets) == 2
    assert r2829_1t.pip[1400] < 0.05, f"allele flip at 1400 leaked into PIP={r2829_1t.pip[1400]:.4f}"
    assert float(np.max(np.abs(r2829_1t.pip - r2829_4t.pip))) == 0.0


def test_v010_post_c0_om_invariance():
    """post_c0 Matern-3/2 pooling restores exact O(m) equicorrelation invariance and C^1 eps continuity."""
    from apsidal import _spectral

    n = 66
    p_rev = np.arange(n - 1, -1, -1)
    p_cyc = np.concatenate([np.roll(np.arange(64), 17), np.array([64, 65])])
    s_3rd = np.ones(n, dtype=np.float64)
    s_3rd[::3] = -1.0
    s_alt = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    p_oe = np.concatenate([np.arange(0, n, 2), np.arange(1, n, 2)])
    views = [
        ("rev", p_rev, np.ones(n, dtype=np.float64)),
        ("cyc64", p_cyc, np.ones(n, dtype=np.float64)),
        ("rev_s3", p_rev, s_3rd),
        ("alt_s", np.arange(n), s_alt),
        ("odd_even", p_oe, np.ones(n, dtype=np.float64)),
    ]

    idx64 = np.arange(64, dtype=np.float64)
    pert64 = np.cos(0.3 * (idx64[:, None] - idx64[None, :]))
    np.fill_diagonal(pert64, 0.0)

    for t in (15.0 / 16.0, 1.0):
        R = np.eye(n, dtype=np.float64)
        R[:64, :64] = 0.25 + 0.75 * np.eye(64)
        R[-1, -2] = R[-2, -1] = t
        z = np.zeros(n, dtype=np.float64)
        z[:64] = R[:64, 0] * 10.0 + R[:64, 1] * 7.0
        z[64] = 2.0
        z[65] = -2.0

        _spectral.clear_ld_cache()
        r0 = apsidal.finemap(z, R, n_threads=1)
        assert r0.s_mismatch > 0.0 and r0.alpha.shape[0] >= 2

        for vname, perm, sgn in views:
            zp = z[perm] * sgn
            Rp = R[np.ix_(perm, perm)] * np.outer(sgn, sgn)
            _spectral.clear_ld_cache()
            rp = apsidal.finemap(zp, Rp, n_threads=1)
            inv = np.argsort(perm)
            dpip = float(np.max(np.abs(r0.pip - rp.pip[inv])))
            assert dpip < 1e-10, f"t={t} view={vname} O(m) flip: max|dPIP|={dpip:.3e}"
            assert len(r0.credible_sets) == len(rp.credible_sets)

        # Smooth continuity across eps in [0, 1e-2]
        eps_grid = (0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2)
        pips_e = []
        for eps in eps_grid:
            Re = R.copy()
            Re[:64, :64] = R[:64, :64] + eps * pert64
            np.fill_diagonal(Re, 1.0)
            _spectral.clear_ld_cache()
            pips_e.append(apsidal.finemap(z, Re, n_threads=1).pip)
        assert float(np.max(np.abs(pips_e[1] - pips_e[0]))) < 1e-6
        assert float(np.max(np.abs(pips_e[2] - pips_e[1]))) < 1e-5
        assert float(np.max(np.abs(pips_e[3] - pips_e[2]))) < 1e-3


def test_v010_purity_boundary_permutation():
    """Exact upper-triangle fsum purity gate has zero reversal flips at the 0.5 boundary in single & multi-ancestry."""
    from apsidal import _finemap, _multi

    rng = np.random.default_rng(10023)
    m = 18
    sub_R = np.full((m, m), 0.5, dtype=np.float64)
    np.fill_diagonal(sub_R, 1.0)
    masks = [np.ones(m, dtype=bool), np.ones(m, dtype=bool)]

    for _ in range(50):
        w_raw = rng.uniform(0.01, 1.0, size=m)
        alpha = w_raw / np.sum(w_raw)
        cs1 = _finemap._extract_credible_sets(sub_R, [alpha], [10.0], [1.0], [0.99], 0.999, 1.0)
        cs1_rev = _finemap._extract_credible_sets(sub_R[::-1, ::-1], [alpha[::-1]], [10.0], [1.0], [0.99], 0.999, 1.0)
        assert len(cs1) == len(cs1_rev) == 1

        csm = _multi._extract_mv_cs([sub_R, sub_R], masks, [alpha], [10.0], [1.0], [0.99], 0.999, 1.0)
        csm_rev = _multi._extract_mv_cs([sub_R[::-1, ::-1], sub_R[::-1, ::-1]], masks, [alpha[::-1]], [10.0], [1.0], [0.99], 0.999, 1.0)
        assert len(csm) == len(csm_rev) == 1

    # Preserve 1-SNP purity == 1.0 (kept) and uncorrelated purity == 0.0 (dropped)
    eye5 = np.eye(5, dtype=np.float64)
    a1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    au = np.full(5, 0.2, dtype=np.float64)
    assert len(_finemap._extract_credible_sets(eye5, [a1], [10.0], [1.0], [0.99], 0.95, 1.0)) == 1
    assert len(_finemap._extract_credible_sets(eye5, [au], [10.0], [1.0], [0.99], 0.95, 1.0)) == 0
    m5 = [np.ones(5, dtype=bool), np.ones(5, dtype=bool)]
    assert len(_multi._extract_mv_cs([eye5, eye5], m5, [a1], [10.0], [1.0], [0.99], 0.95, 1.0)) == 1
    assert len(_multi._extract_mv_cs([eye5, eye5], m5, [au], [10.0], [1.0], [0.99], 0.95, 1.0)) == 0


def test_v010_zero_variance_component_zero_pip_and_coloc_eb():
    """Dead vl_n <= 0 rows after post_c0 are deleted before ELBO/PIP, and coloc_batch EB filters v > 0."""
    from dataclasses import replace

    p = 64
    R = np.eye(p, dtype=np.float64)
    R[:60, :60] = 0.92 ** np.abs(np.arange(60)[:, None] - np.arange(60)[None, :])
    R[60, 61] = R[61, 60] = 1.0
    R[62, 63] = R[63, 62] = 1.0

    # On v0.9.0 this leaves 2 dead rows (mu2 == 0) after post_c0, leaking nonzero PIP & collapsing coloc_batch v_alt
    z = R[:, 30] * 20.0 + R[:, 5] * 7.5 + R[:, 54] * 7.5
    z[60] = 2.5
    z[61] = -2.5
    z[62] = 2.5
    z[63] = -2.5

    r = apsidal.finemap(z, R, n_threads=1)
    assert r.alpha.shape[0] > 0
    row_v = np.sum(r.alpha * r.mu2, axis=1)
    assert bool(np.all(row_v > 0.0)), f"dead zero-variance component survived post_c0: {row_v}"
    assert float(np.min(r.pip)) < 1e-6, f"dead component leaked baseline PIP: min_pip={float(np.min(r.pip))}"
    assert np.isfinite(r.elbo)

    # coloc_batch with dead-slot loci + blank z=0 query pair must keep blank PP.H4 < 0.05
    batch = [{"z1": z, "z2": z, "R": R} for _ in range(10)] + [{"z1": np.zeros(p), "z2": np.zeros(p), "R": R}]
    cb = apsidal.coloc_batch(batch, n_threads=1)
    blank = cb["results"][-1]
    assert blank.pp_h4 < 0.05, f"blank z=0 query pair inflated to PP.H4={blank.pp_h4:.4f}"
    assert blank.pp_h0 > 0.85

    # Defense-in-depth in _coloc.py: precomputed FineMapResult containing explicit zero-variance rows
    dead_fit = replace(
        r,
        alpha=np.full((3, p), 1.0 / p, dtype=np.float64),
        mu=np.zeros((3, p), dtype=np.float64),
        mu2=np.zeros((3, p), dtype=np.float64),
        lbf=np.zeros(3, dtype=np.float64),
        lbf_variable=np.zeros((3, p), dtype=np.float64),
        pip=np.zeros(p, dtype=np.float64),
    )
    cb_def = apsidal.coloc_batch(
        [{"z1": np.zeros(p), "z2": np.zeros(p), "R": R, "fit1": dead_fit, "fit2": dead_fit} for _ in range(4)]
        + [{"z1": np.zeros(p), "z2": np.zeros(p), "R": R}],
        n_threads=1,
    )
    assert cb_def["results"][-1].pp_h4 < 0.05
    assert cb_def["diagnostics"]["v_alt1"] == 64.0



def test_v010_r2_lanczos_post_c0_mismatch_parity():
    # Local-BFS per-mode post_c0 in Lanczos matches dense eigh under mismatched multi-signal LD.
    import scipy.sparse as sp
    from apsidal._spectral import clear_ld_cache, prepare_spectral_ld

    def _hap(p: int, seed: int, bw: int, nr: int) -> np.ndarray:
        g = np.random.default_rng(seed)
        r = np.where(g.random(p) < 0.12, g.uniform(0.0, 0.3, p), g.uniform(0.75, 0.995, p))
        X = np.empty((nr, p))
        X[:, 0] = g.normal(size=nr)
        for j in range(1, p):
            X[:, j] = r[j] * X[:, j - 1] + np.sqrt(1.0 - r[j] ** 2) * g.normal(size=nr)
        f = g.uniform(0.05, 0.5, p)
        H = (X > np.array([np.quantile(X[:, j], 1.0 - f[j]) for j in range(p)])).astype(float)
        H = (H - H.mean(0)) / H.std(0)
        R = H.T @ H / nr
        idx = np.arange(p)
        R *= np.clip(1.0 - np.abs(idx[:, None] - idx[None, :]) / (bw + 1.0), 0.0, 1.0)
        np.fill_diagonal(R, 1.0)
        return R

    p = 2829
    Rt = _hap(p, 2, 12, 4000)
    Rr = _hap(p, 2, 12, 300)
    g = np.random.default_rng(11)
    b = np.zeros(p)
    b[g.choice(p, 6, replace=False)] = g.uniform(15.0, 35.0, 6) * g.choice([-1.0, 1.0], 6)
    L = np.linalg.cholesky(Rt)
    z = Rt @ b + L @ g.normal(size=p)
    R_csr = sp.csr_matrix(Rr)

    clear_ld_cache()
    spec = prepare_spectral_ld(R_csr, n_threads=2)
    assert spec.is_lanczos
    r_sp = apsidal.finemap(z, R_csr, n_threads=2)
    clear_ld_cache()
    r_dn = apsidal.finemap(z, Rr, n_threads=2)
    assert len(r_sp.credible_sets) == len(r_dn.credible_sets) == 6
    assert float(np.max(np.abs(r_sp.pip - r_dn.pip))) < 0.01

    perm = np.random.default_rng(999).permutation(p)
    sgn = np.random.default_rng(998).choice([-1.0, 1.0], p)
    zp = (z * sgn)[perm]
    Rp = sp.csr_matrix((Rr * np.outer(sgn, sgn))[np.ix_(perm, perm)])
    clear_ld_cache()
    r_p = apsidal.finemap(zp, Rp, n_threads=2)
    inv = np.argsort(perm)
    assert float(np.max(np.abs(r_p.pip[inv] - r_sp.pip))) < 1e-10


def test_lanczos_phase1_noise_fit_keeps_nuisance_tau2_like_dense():
    # Init/Phase 1 must fit tau2*lam^2 as a nuisance term on the Lanczos route too; otherwise
    # unmodeled causal signal inflates the noise floor and Phase 2 absorbs signals into tau2_inf.
    import scipy.linalg as sla
    import scipy.sparse as sp
    from apsidal._spectral import clear_ld_cache, prepare_spectral_ld

    p, bw = 2900, 12
    lag = np.arange(bw)
    c = 0.8 * 0.95**lag * (1.0 - lag / bw)
    c[0] = 1.0
    offs = range(1 - bw, bw)
    R = sp.csr_matrix(sp.diags([np.full(p - abs(k), c[abs(k)]) for k in offs], list(offs), shape=(p, p)))
    ch = sla.cholesky_banded(np.repeat(c[:, None], p, axis=1), lower=True)
    L = sp.diags([ch[k, : p - k] for k in range(bw)], [-k for k in range(bw)], shape=(p, p), format="csr")
    g = np.random.default_rng(17)
    causal = np.sort(g.choice(np.arange(20, p - 20, 60), 6, replace=False))
    b = np.zeros(p)
    b[causal] = 5.5 * g.choice([-1, 1], 6)
    b += 0.1 * g.standard_normal(p)
    z = R @ b + L @ g.standard_normal(p)

    clear_ld_cache()
    assert prepare_spectral_ld(R, n_threads=2).is_lanczos
    r_sp = apsidal.finemap(z, R, n_threads=2)
    clear_ld_cache()
    r_dn = apsidal.finemap(z, R.toarray(), n_threads=2)
    clear_ld_cache()

    cs_sp = [set(cs["indices"]) for cs in r_sp.credible_sets]
    assert len(cs_sp) == len(r_dn.credible_sets) == 4
    assert all(cs & set(causal) for cs in cs_sp)
    assert float(np.max(np.abs(r_sp.pip - r_dn.pip))) < 0.01
    assert abs(r_sp.tau2_inf - r_dn.tau2_inf) < 1e-3


def test_fit_spectral_basis_is_decoupled_newton_polish_precision():
    # Projected exact Newton polish removes O(sqrt(ftol)) ~ 1e-8 L-BFGS-B parameter jitter.
    from apsidal._spectral import fit_spectral_basis_is_decoupled

    g = np.random.default_rng(2026)
    ld, wd = np.geomspace(0.05, 8.0, 48), np.full(48, 2829.0 / 48.0)
    q_terms = []
    for _ in range(12):
        lq = np.geomspace(0.05, 8.0, 32) * g.uniform(0.95, 1.05, 32)
        q_terms.append((lq, (2829.0 / 384.0) * (0.08 + 1.12 * lq + 0.015 * lq * lq) * g.uniform(0.7, 1.3, 32)))
    ref = fit_spectral_basis_is_decoupled(ld, wd, q_terms, p_tot=2829.0)
    spread = max(
        float(np.max(np.abs(fit_spectral_basis_is_decoupled(
            ld, wd,
            [(q_terms[k][0], q_terms[k][1] * (1.0 + g.normal(0.0, 1e-15, q_terms[k][1].shape))) for k in g.permutation(len(q_terms))],
            p_tot=2829.0,
        ) - ref)))
        for _ in range(10)
    )
    assert spread < 1e-12


def test_fit_spectral_basis_is_decoupled_polish_converges_like_dense():
    # Needs both the 30-iteration cap and the step rule of fit_spectral_basis_is.
    from apsidal._spectral import fit_spectral_basis_is_decoupled

    g = np.random.default_rng(674)
    lam, wd = np.geomspace(0.2, 3.0, 24), np.full(24, 2829.0 / 24.0)
    q_terms = []
    for _ in range(6):
        lq = lam * g.uniform(0.95, 1.05, 24)
        q_terms.append((lq, (2829.0 / 144.0) * (0.01 + 1.12 * lq + 0.015 * lq * lq) * g.uniform(0.4, 1.6, 24)))
    ref = fit_spectral_basis_is_decoupled(lam, wd, q_terms, p_tot=2829.0)
    for _ in range(10):
        jittered = [(q_terms[k][0], q_terms[k][1] * (1.0 + g.normal(0.0, 1e-15, 24))) for k in g.permutation(6)]
        fit = fit_spectral_basis_is_decoupled(lam, wd, jittered, p_tot=2829.0)
        assert float(np.max(np.abs(np.subtract(fit, ref)))) < 1e-12


def test_v010_r2_linear_operator_full_rank_no_trim_ties_crash():
    # Full-rank LinearOperator at p=2,600 finishes cleanly via exact dense crossover without _trim_ties IndexError.
    import scipy.sparse as sp
    from scipy.sparse.linalg import aslinearoperator
    from apsidal._spectral import clear_ld_cache

    p = 2600
    bw = 10
    rho = 0.80
    offs = list(range(-bw, bw + 1))
    R = sp.diags([np.full(p - abs(k), rho ** abs(k)) for k in offs], offs, shape=(p, p), format="csr")
    z = np.random.default_rng(42).normal(size=p) + 9.0 * R[:, p // 2].toarray().ravel()
    clear_ld_cache()
    r_lo = apsidal.finemap(z, aslinearoperator(R), n_threads=2)
    clear_ld_cache()
    r_dn = apsidal.finemap(z, R.toarray(), n_threads=2)
    assert len(r_lo.credible_sets) == len(r_dn.credible_sets)
    assert float(np.max(np.abs(r_lo.pip - r_dn.pip))) < 1e-10

    # Bonus PR #20 catch: 400-variant banded LinearOperator with alternating allele sign flips (crashed _trim_ties on main)
    p4 = 400
    R4 = sp.diags([np.full(p4 - abs(k), 0.80 ** abs(k)) for k in offs], offs, shape=(p4, p4), format="csr")
    sgn4 = np.where(np.arange(p4) % 2 == 0, 1.0, -1.0)
    R4_flip = sp.diags(sgn4) @ R4 @ sp.diags(sgn4)
    z4 = np.random.default_rng(400).standard_normal(p4) + 8.0 * (R4_flip[:, 200].toarray().ravel())
    clear_ld_cache()
    r4_lo = apsidal.finemap(z4, aslinearoperator(R4_flip), n_threads=2)
    clear_ld_cache()
    r4_dn = apsidal.finemap(z4, R4_flip.toarray(), n_threads=2)
    assert float(np.max(np.abs(r4_lo.pip - r4_dn.pip))) < 1e-10


def test_v010_r2_wideband_golub_meurant_no_256_cliff():
    # Golub-Meurant quadrature stopping converges early on wide-band LD (avg_d > 256) with C++/Py parity.
    import scipy.sparse as sp
    from apsidal._spectral import _local_lanczos_python, _prepare_lanczos_ld, clear_ld_cache

    p = 700
    bw = 150
    rho = 0.97
    offs = list(range(-bw, bw + 1))
    R = sp.diags(
        [np.full(p - abs(k), (rho ** abs(k)) * (1.0 - abs(k) / (bw + 1.0))) for k in offs],
        offs,
        shape=(p, p),
        format="csr",
    )
    assert R.nnz / p > 256.0
    clear_ld_cache()
    spec_nat = _prepare_lanczos_ld(R, np.zeros(p, dtype=bool), np.asarray(R.multiply(R).sum(axis=1)).ravel(), n_threads=2)
    med_m = float(np.median(np.sum(spec_nat._lanczos["loc_w"] > 0.0, axis=1)))
    assert med_m <= 16.0, f"Expected Golub-Meurant early stop <= 16, got {med_m}"
    th_py, w_py = _local_lanczos_python(R, max_m=48, s_probe=0.05, tol_res=1e-3)
    f_eval = lambda t: (t * t) / np.maximum(0.05 + t, 1e-12)
    a_nat = np.sum(spec_nat._lanczos["loc_w"] * f_eval(spec_nat._lanczos["loc_th"]), axis=1)
    a_py = np.sum(w_py * f_eval(th_py), axis=1)
    assert float(np.max(np.abs(a_nat - a_py))) < 1e-11


def test_v010_r3_flips_outliers_2828_2829():
    # Sparse Lanczos uses robust Student-t noise init + local_mismatch_scale coloc cleaning + dense diagnostics keys.
    import scipy.sparse as sp
    from apsidal._spectral import clear_ld_cache

    def _panel(p: int, seed: int, n: int) -> np.ndarray:
        g = np.random.default_rng(seed)
        r = np.where(g.random(p) < 0.12, g.uniform(0.0, 0.3, p), g.uniform(0.75, 0.995, p))
        X = np.empty((n, p))
        X[:, 0] = g.normal(size=n)
        for j in range(1, p):
            X[:, j] = r[j] * X[:, j - 1] + np.sqrt(1.0 - r[j] ** 2) * g.normal(size=n)
        f = g.uniform(0.05, 0.5, p)
        H = (X > np.array([np.quantile(X[:, j], 1.0 - f[j]) for j in range(p)])).astype(float)
        return (H - H.mean(0)) / H.std(0)

    def _band(H: np.ndarray, bw: int = 12) -> np.ndarray:
        p_b = H.shape[1]
        idx = np.arange(p_b)
        R = H.T @ H / len(H) * np.clip(1.0 - np.abs(idx[:, None] - idx) / (bw + 1.0), 0.0, 1.0)
        np.fill_diagonal(R, 1.0)
        return R

    p = 2829
    seed = 2490
    H = _panel(p, seed, 4000)
    Rt = _band(H)
    Rr = _band(_panel(p, seed, 300))
    Rsp = sp.csr_matrix(Rr)
    g = np.random.default_rng(seed + 1)
    c1 = g.choice(np.arange(50, p - 50), 3, replace=False)
    z1 = Rt[:, c1] @ (g.uniform(8.0, 16.0, 3) * g.choice([-1.0, 1.0], 3)) + H.T @ g.normal(size=4000) / (4000.0 ** 0.5)
    z1[g.choice(np.flatnonzero(np.abs(z1) > 4.0), 3, replace=False)] *= -1.0
    z1[g.choice(p - 1, 2, replace=False)] += 12.0

    clear_ld_cache()
    r29 = apsidal.finemap(z1, Rsp, n_threads=2)
    clear_ld_cache()
    r28 = apsidal.finemap(z1[:-1], Rsp[:-1][:, :-1], n_threads=2)
    clear_ld_cache()
    rdn = apsidal.finemap(z1, Rr, n_threads=2)
    assert sorted(sorted(x["indices"]) for x in r29.credible_sets) == sorted(sorted(x["indices"]) for x in r28.credible_sets)
    assert sorted(sorted(x["indices"]) for x in r29.credible_sets) == sorted(sorted(x["indices"]) for x in rdn.credible_sets)
    assert float(np.max(np.abs(r29.pip - rdn.pip))) < 0.01
    for req_k in ("n_flagged_flip", "n_flagged_outlier", "s_rob_loo", "sigma2_rob_init", "max_prior_var"):
        assert req_k in r29.diagnostics, f"Missing diagnostics key {req_k}"

    # Coloc with flips + outliers across 2,828 -> 2,829
    z2 = Rt[:, c1] @ (g.uniform(8.0, 16.0, 3) * g.choice([-1.0, 1.0], 3)) + H.T @ g.normal(size=4000) / (4000.0 ** 0.5)
    z2[g.choice(np.flatnonzero(np.abs(z2) > 4.0), 2, replace=False)] *= -1.0
    z2[g.choice(p - 1, 2, replace=False)] += 12.0
    clear_ld_cache()
    c29 = apsidal.coloc(z1, z2, Rsp, n_threads=2)
    clear_ld_cache()
    c28 = apsidal.coloc(z1[:-1], z2[:-1], Rsp[:-1][:, :-1], n_threads=2)
    assert abs(c29.pp_h4 - c28.pp_h4) < 0.25 and abs(c29.pp_h3 - c28.pp_h3) < 0.25


def test_v010_r3_linear_operator_large_fullrank_bounded():
    # Full-rank LinearOperator at p >= 32,768 fails fast with ValueError instead of unbounded rank doubling.
    import pytest
    import scipy.sparse as sp
    from scipy.sparse.linalg import LinearOperator, aslinearoperator
    from apsidal._spectral import clear_ld_cache

    p = 33000
    offs = list(range(-5, 6))
    R = sp.diags([np.full(p - abs(k), 0.70 ** abs(k)) for k in offs], offs, shape=(p, p), format="csr")
    z = np.random.default_rng(123).standard_normal(p)
    clear_ld_cache()
    with pytest.raises(ValueError, match="High-rank LinearOperator"):
        apsidal.finemap(z, aslinearoperator(R), n_threads=2)

    # Low-rank LinearOperator (rank 8) at p = 33,000 still succeeds cleanly!
    rng = np.random.default_rng(124)
    X = rng.standard_normal((8, p))
    X -= X.mean(axis=0, keepdims=True)
    X /= np.maximum(np.linalg.norm(X, axis=0, keepdims=True), 1e-12)
    lo_lr = LinearOperator((p, p), matvec=lambda v: X.T @ (X @ v), rmatvec=lambda v: X.T @ (X @ v),
                           matmat=lambda M: X.T @ (X @ M), dtype=np.float64)
    clear_ld_cache()
    res_lr = apsidal.finemap(z, lo_lr, n_threads=2)
    assert res_lr.pip.shape == (p,)


def test_v010_r4_linear_operator_repeated_blocks_and_uncorrelated():
    # Repeated-block & uncorrelated LinearOperator must NOT falsely trigger exact_rank on positive ties!
    import scipy.sparse as sp
    from scipy.sparse.linalg import aslinearoperator
    from apsidal._spectral import clear_ld_cache

    # (a) 100 repeated 10-SNP AR(1) blocks (p=1,000) with 2 flipped alleles
    ix = np.arange(10)
    B10 = 0.85 ** np.abs(ix[:, None] - ix[None, :])
    R_rep = sp.block_diag([sp.csr_matrix(B10)] * 100, format="csr")
    Rd_rep = R_rep.toarray()
    rng = np.random.default_rng(701)
    ev, U = np.linalg.eigh(B10)
    L10 = U * np.sqrt(np.maximum(ev, 0.0))[None, :]
    z = np.concatenate([L10 @ rng.standard_normal(10) for _ in range(100)])
    z[:10] += 10.0 * B10[:, 3]
    z[50:60] -= 9.0 * B10[:, 6]
    z[4] *= -1.0
    z[55] *= -1.0
    clear_ld_cache()
    r_lo = apsidal.finemap(z, aslinearoperator(R_rep), n_threads=2)
    clear_ld_cache()
    r_dn = apsidal.finemap(z, Rd_rep, n_threads=2)
    assert sorted(sorted(c["indices"]) for c in r_lo.credible_sets) == sorted(sorted(c["indices"]) for c in r_dn.credible_sets)
    assert float(np.max(np.abs(r_lo.pip - r_dn.pip))) < 1e-6

    # (b) 120 coupled + 900 uncorrelated variants (eigenvalue 1.0 multiplicity 900)
    R_cpl = sp.block_diag([sp.csr_matrix(B10)] * 12 + [sp.eye(900, format="csr")], format="csr")
    Rd_cpl = R_cpl.toarray()
    z2 = np.concatenate([L10 @ rng.standard_normal(10) for _ in range(12)] + [rng.standard_normal(900)])
    z2[:10] += 9.0 * B10[:, 2]
    clear_ld_cache()
    r2_lo = apsidal.finemap(z2, aslinearoperator(R_cpl), n_threads=2)
    clear_ld_cache()
    r2_dn = apsidal.finemap(z2, Rd_cpl, n_threads=2)
    assert sorted(sorted(c["indices"]) for c in r2_lo.credible_sets) == sorted(sorted(c["indices"]) for c in r2_dn.credible_sets)
    assert float(np.max(np.abs(r2_lo.pip - r2_dn.pip))) < 1e-6


def test_v010_r4_tql_zero_r_and_structured_fuzz():
    # C++ implicit QL tql_first_row must track early exit explicitly (not r == 0.0 after normal loop end).
    import scipy.sparse as sp
    from apsidal._spectral import clear_ld_cache, prepare_spectral_ld

    B4 = np.array([
        [1.0, -0.5, 0.3, -0.5],
        [-0.5, 1.0, -0.1, 0.5],
        [0.3, -0.1, 1.0, 0.0],
        [-0.5, 0.5, 0.0, 1.0],
    ], dtype=np.float64)
    p_b = 2900
    offs = list(range(-5, 6))
    R_b = sp.diags([np.full(p_b - abs(k), 0.70 ** abs(k)) for k in offs], offs, shape=(p_b, p_b), format="csr")
    R_tot = sp.block_diag([sp.csr_matrix(B4), R_b], format="csr")
    rng = np.random.default_rng(702)
    z = rng.standard_normal(p_b + 4)
    z[:4] += 10.0 * B4[:, 3]

    clear_ld_cache()
    r_nat = apsidal.finemap(z, R_tot, backend="auto", n_threads=2)
    clear_ld_cache()
    r_py = apsidal.finemap(z, R_tot, backend="numpy", n_threads=2)
    assert float(np.max(np.abs(r_nat.pip - r_py.pip))) < 1e-8
    assert sorted(sorted(c["indices"]) for c in r_nat.credible_sets) == sorted(sorted(c["indices"]) for c in r_py.credible_sets)

    # Structured coarse-rounded tridiagonal fuzz: native local Lanczos must match pure Python <= 1e-11
    for sd in range(10):
        g = np.random.default_rng(710 + sd)
        blocks = []
        for _ in range(12):
            A = np.round(g.uniform(-1.0, 1.0, (4, 6)), 1)
            G = A @ A.T
            d = np.sqrt(np.maximum(np.diag(G), 1e-6))
            C = np.round(G / np.outer(d, d), 1)
            np.fill_diagonal(C, 1.0)
            blocks.append(sp.csr_matrix(C))
        R_fz = sp.block_diag(blocks, format="csr")
        clear_ld_cache()
        sp_nat = prepare_spectral_ld(R_fz, n_threads=2)
        indptr = np.ascontiguousarray(R_fz.indptr, dtype=np.int32)
        indices = np.ascontiguousarray(R_fz.indices, dtype=np.int32)
        data = np.ascontiguousarray(R_fz.data, dtype=np.float64)
        from apsidal._spectral import _local_lanczos_python
        from apsidal._native import csr_local_lanczos
        th_p, w_p = _local_lanczos_python(R_fz, max_m=24, s_probe=0.05, tol_res=1e-3)
        res_c = csr_local_lanczos(data, indices, indptr, R_fz.shape[0], 24, 0.05, 1e-3, 2)
        if res_c is not None:
            th_c, w_c = res_c[0], res_c[1]
            d_p = np.sum(w_p / np.maximum(0.05 + np.maximum(th_p, 0.0), 1e-12), axis=1)
            d_c = np.sum(w_c / np.maximum(0.05 + np.maximum(th_c, 0.0), 1e-12), axis=1)
            assert float(np.max(np.abs(d_p - d_c))) < 1e-10


def test_v010_r4_linear_operator_rank100_at_33k_succeeds():
    # Low-rank LinearOperator of rank >= 64 (e.g. rank 100) at p = 33,000 must succeed matching FactoredLD!
    from scipy.sparse.linalg import LinearOperator
    from apsidal._spectral import FactoredLD, clear_ld_cache

    p = 33000
    rng = np.random.default_rng(703)
    X = rng.standard_normal((100, p))
    X -= X.mean(axis=0, keepdims=True)
    X /= np.maximum(np.linalg.norm(X, axis=0, keepdims=True), 1e-12)
    z = rng.standard_normal(p) + 10.0 * (X.T @ X[:, 1234])
    lo = LinearOperator((p, p), matvec=lambda v: X.T @ (X @ v), rmatvec=lambda v: X.T @ (X @ v),
                        matmat=lambda M: X.T @ (X @ M), dtype=np.float64)
    fld = FactoredLD(X * (100.0 ** 0.5))
    clear_ld_cache()
    r_lo = apsidal.finemap(z, lo, n_threads=2)
    clear_ld_cache()
    r_fl = apsidal.finemap(z, fld, n_threads=2)
    assert float(np.max(np.abs(r_lo.pip - r_fl.pip))) < 1e-5


def test_v010_r5_linear_operator_rank512_vs_513_at_33k():
    # Exact boundary at p = 33,000: rank 512 (513-person panel) succeeds; rank 513 raises ValueError.
    # Run in an isolated child process so large p=33,000 x 513 subspace buffers never inflate parent ru_maxrss.
    import os
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import numpy as np, apsidal; "
        "from scipy.sparse.linalg import LinearOperator; "
        "from apsidal._spectral import FactoredLD, clear_ld_cache, prepare_spectral_ld; "
        "p = 33000; rng = np.random.default_rng(705); "
        "X512 = rng.standard_normal((513, p)); X512 -= X512.mean(axis=0, keepdims=True); "
        "X512 /= np.maximum(np.linalg.norm(X512, axis=0, keepdims=True), 1e-12); "
        "lo512 = LinearOperator((p, p), matvec=lambda v: X512.T @ (X512 @ v), rmatvec=lambda v: X512.T @ (X512 @ v), "
        "matmat=lambda M: X512.T @ (X512 @ M), dtype=np.float64); "
        "z = rng.standard_normal(p) + 10.0 * (X512.T @ X512[:, 2345]); "
        "clear_ld_cache(); r512 = apsidal.finemap(z, lo512, n_threads=2); "
        "clear_ld_cache(); rf512 = apsidal.finemap(z, FactoredLD(X512 * (513.0 ** 0.5)), n_threads=2); "
        "assert float(np.max(np.abs(r512.pip - rf512.pip))) < 1e-5; "
        "del X512, lo512, r512, rf512; clear_ld_cache(); "
        "X513 = rng.standard_normal((514, p)); X513 -= X513.mean(axis=0, keepdims=True); "
        "X513 /= np.maximum(np.linalg.norm(X513, axis=0, keepdims=True), 1e-12); "
        "lo513 = LinearOperator((p, p), matvec=lambda v: X513.T @ (X513 @ v), rmatvec=lambda v: X513.T @ (X513 @ v), "
        "matmat=lambda M: X513.T @ (X513 @ M), dtype=np.float64); "
        "raised = False\n"
        "try:\n"
        "    prepare_spectral_ld(lo513, n_threads=2)\n"
        "except ValueError as e:\n"
        "    assert 'High-rank LinearOperator' in str(e); raised = True\n"
        "assert raised\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(Path(apsidal.__file__).resolve().parents[1])] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Child failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_v010_r6_nearsingular_banded_flip_repair():
    # Near-singular PSD banded LD (8-12% eigenvalues < 0.01) with planted allele flips must not diverge
    # or jump across p=2,828 -> 2,829 (exact 48-step Gauss-Stieltjes repair diagonal refinement).
    import scipy.sparse as sp
    from apsidal._spectral import clear_ld_cache

    def _ma_ld(p_m: int, w_m: int, rng_m: np.random.Generator):
        rows, cols, vals = [], [], []
        r = rng_m.uniform(0.6, 1.0, size=(p_m, w_m + 1))
        for k in range(w_m + 1):
            rows.append(np.arange(p_m))
            cols.append(np.arange(p_m) + k)
            vals.append(r[:, k])
        B = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(p_m, p_m + w_m)).tocsr()
        nr = np.sqrt(np.asarray(B.multiply(B).sum(1)).ravel())
        B = sp.diags(1.0 / nr) @ B
        return B.tocsr(), (B @ B.T).tocsr()

    p = 2829
    rng = np.random.default_rng(302)  # w=3, seed=2 (gave 10 false sets & dPIP=1.0 on 9a7156c1!)
    B, A = _ma_ld(p, 3, rng)
    e = B @ rng.normal(size=B.shape[1])
    b = np.zeros(p)
    idx = rng.choice(p - 60, 4, replace=False) + 20
    b[idx] = rng.choice([-1.0, 1.0], 4) * rng.uniform(7.0, 14.0, 4)
    z = A @ b + e
    big = np.flatnonzero(np.abs(z[:2800]) > 3.5)
    fl = rng.choice(big, 2, replace=False)
    z[fl] *= -1.0

    clear_ld_cache()
    r28 = apsidal.finemap(z[:2828], A[:2828][:, :2828].tocsr(), n_threads=2)
    clear_ld_cache()
    r29 = apsidal.finemap(z, A, n_threads=2)
    assert len(r29.credible_sets) == len(r28.credible_sets) == 4
    assert float(np.max(np.abs(r28.pip - r29.pip[:2828]))) < 1e-3
    assert sorted(np.flatnonzero(r29.flip_prob > 0.5).tolist()) == sorted(fl.tolist())
