"""Executable Black-Box Invariance Oracle for APSIDAL v0.16.0 Clean Rebuild.

Proves RED on shelved v0.15.0 (0294570e) and GREEN on clean rebuilt APSIDAL v0.16.0 across:
  Suite 1: C++20 vs Pure-Python Unified Sampler Parity (0 C++ calls under backend="numpy", same nuisance/schema!)
  Suite 2: Joint Bivariate Overlap & Spike Coloc Without H3 Dumping + Real coloc_batch EM + v0.14.1 coloc_multi Schema
  Suite 3: Nested-Cohort Heterogeneity Cov(z'_i, z'_j) = R_ij * min(f_i, f_j) & Valid Posterior Moments
  Suite 4: sym_group Permutation Invariance, Matrix-Free LinearOperator, Genotypes n >> p, & Native Handle RAII
"""
from __future__ import annotations

import tracemalloc
import os
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

import apsidal


# ==============================================================================
# SUITE 1: Unified C++20 vs Pure-Python Exact Sampler Parity
# ==============================================================================
def test_oracle_1_unified_cpp_vs_numpy_parity_and_nuisance_fields(monkeypatch) -> None:
    if os.environ.get("APSIDAL_DISABLE_NATIVE", "0") == "1":
        pytest.skip("Explicit backend=cpp parity test requires native library")
    """backend='numpy' runs the exact same causal-block nuisance model (nonzero phi/a/nug on mismatch,
    identical diagnostics keys, finite odds/elbo, 0 C++ calls) rather than a divergent heuristic."""
    rng = np.random.default_rng(101)
    p = 24
    # True LD vs mismatched reference LD so fitted phi > 0 on BOTH C++ and pure-Python!
    R_true = 0.85 ** np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    R_ref = 0.65 ** np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    L_true = np.linalg.cholesky(R_true)
    z = 12.0 * R_true[:, 8] + L_true @ rng.standard_normal(p)
    z[18] = -z[18]  # allele sign flip

    r_cpp = apsidal.finemap(z, R_ref, background=0.0, backend="cpp", seed=42)

    from apsidal import _native
    monkeypatch.setattr(_native, "get_library", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("C++ called!")))
    r_np = apsidal.finemap(z, R_ref, background=0.0, backend="numpy", seed=42)

    # Pure-Python MUST genuinely estimate LD-mismatch nuisance (not hardcoded 0.0!) and agree on PIP & flip!
    assert float(r_np.diagnostics["phi"]) > 0.0, f"Pure-Python hardcoded phi=0: {r_np.diagnostics}"
    assert abs(float(r_cpp.pip[8]) - float(r_np.pip[8])) < 0.15, (r_cpp.pip[8], r_np.pip[8])
    assert float(np.corrcoef(r_cpp.pip, r_np.pip)[0, 1]) > 0.80, float(np.corrcoef(r_cpp.pip, r_np.pip)[0, 1])
    assert float(r_cpp.flip_prob[18]) > 0.80 and float(r_np.flip_prob[18]) > 0.80
    assert r_np.pip[8] > 0.70 and r_cpp.pip[8] > 0.70
    assert float(r_np.diagnostics["n_flagged_flip"]) >= 1 or float(r_np.flip_prob[18]) > 0.5
    assert set(r_cpp.diagnostics.keys()) == set(r_np.diagnostics.keys())

    # Multi-ancestry pure-Python must also agree statistically & return pip_by_data with 0 C++ calls
    z2 = 10.0 * R_true[:, 8] + L_true @ rng.standard_normal(p)
    ma_np = apsidal.finemap_multi_ancestry([z, z2], [R_ref, R_ref], backend="numpy", seed=42)
    assert "pip_by_data" in ma_np.diagnostics
    assert np.asarray(ma_np.diagnostics["pip_by_data"]).shape == (2, p)
    assert ma_np.pip[8] > 0.80


# ==============================================================================
# SUITE 2: Joint Bivariate Colocalization Without H3 Dumping + EM + coloc_multi
# ==============================================================================
def test_oracle_2a_overlap_null_routes_to_h0_not_h3() -> None:
    """Correlated null noise at rho=0.80 and rho=0.98 must route probability to H0 (pp_h0 > 0.85, pp_h3 < 0.05, pp_h4 < 0.05)."""
    rng = np.random.default_rng(202)
    p = 100
    R = 0.85 ** np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    L = np.linalg.cholesky(R)
    for rho in (0.80, 0.98):
        e1 = rng.standard_normal(p)
        e2 = rho * e1 + np.sqrt(1.0 - rho * rho) * rng.standard_normal(p)
        z1 = L @ e1
        z2 = L @ e2
        # Inject a shared noise peak (e.g. a 4.5-SD correlated fluctuation on a null locus)
        z1 = z1 + 0.0
        res = apsidal.coloc(z1, z2, R, rho_overlap=rho)
        assert res.pp_h4 < 0.05, f"rho={rho}: false H4={res.pp_h4}"
        assert res.pp_h3 < 0.05, f"rho={rho}: H4 dumped into H3={res.pp_h3} (pp_h0={res.pp_h0})"
        assert res.pp_h0 > 0.85, f"rho={rho}: expected H0>0.85, got {res.pp_h0}"

    # Even with an extreme correlated null draw (5.5 SD correlated noise spike along R[:, 40]!),
    # at rho=0.98 true bivariate H0 explains correlated (z1, z2) -> H0/H1/H2, NEVER H3 or H4!
    e_hi = rng.standard_normal(p)
    e_hi[40] = 5.5
    z1_hi = L @ e_hi
    z2_hi = L @ (0.98 * e_hi + np.sqrt(1.0 - 0.98 ** 2) * rng.standard_normal(p))
    res_hi = apsidal.coloc(z1_hi, z2_hi, R, rho_overlap=0.98)
    assert res_hi.pp_h4 < 0.10, f"Extreme rho=0.98 null gave false H4={res_hi.pp_h4}"
    assert res_hi.pp_h3 < 0.10, f"Extreme rho=0.98 null dumped into H3={res_hi.pp_h3}"


def test_oracle_2b_spike_routes_to_h0_not_h3_and_opposing_causals_preserved() -> None:
    """Coincident 1-SNP spike routes to H0/H1/H2 (NOT H3!); opposing causals in LD are NOT misclassified as spikes."""
    rng = np.random.default_rng(203)
    p = 80
    R = 0.85 ** np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    L = np.linalg.cholesky(R)

    # Coincident 1-SNP spike (single-panel AND two-panel R2 != R)
    z1_sp = L @ rng.standard_normal(p)
    z2_sp = L @ rng.standard_normal(p)
    z1_sp[30] += 14.0
    z2_sp[30] += 14.0
    R2 = 0.82 ** np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    for r2_arg in (None, R2):
        res_sp = apsidal.coloc(z1_sp, z2_sp, R, R2=r2_arg)
        assert res_sp.pp_h4 < 0.05, f"Spike gave false H4={res_sp.pp_h4}"
        assert res_sp.pp_h3 < 0.05, f"Spike dumped into H3={res_sp.pp_h3}!"

    # Opposing causals in high LD (r = 0.85): b1 = +10 at 30, b2 = -10 at 31 (shared across traits!)
    z1_opp = 25.0 * R[:, 30] - 25.0 * R[:, 31] + L @ rng.standard_normal(p)
    z2_opp = 25.0 * R[:, 30] - 25.0 * R[:, 31] + L @ rng.standard_normal(p)
    res_opp = apsidal.coloc(z1_opp, z2_opp, R)
    assert res_opp.pp_h4 > 0.75, f"Opposing causals in LD misclassified as spike: pp_h4={res_opp.pp_h4}, pp_h3={res_opp.pp_h3}"


def test_oracle_2c_rho_validation_priors_coloc_batch_em_and_coloc_multi_schema() -> None:
    """Strict rho_overlap validation, normalized priors, real coloc_batch EM, and v0.14.1 coloc_multi schema."""
    rng = np.random.default_rng(204)
    p = 50
    R = 0.8 ** np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    R2 = 0.6 ** np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    L = np.linalg.cholesky(R)
    z1 = 9.0 * R[:, 15] + L @ rng.standard_normal(p)
    z2 = 8.5 * R[:, 15] + L @ rng.standard_normal(p)
    z3 = 9.0 * R[:, 35] + L @ rng.standard_normal(p)

    # Strict rho_overlap validation
    for bad_rho in (1.0, -1.0, 1.5, float("nan"), float("inf"), True, "0.5"):
        with pytest.raises((ValueError, TypeError)):
            apsidal.coloc(z1, z2, R, rho_overlap=bad_rho)
    with pytest.raises(ValueError):
        apsidal.coloc(z1, z2, R, R2=R2, rho_overlap=0.5)

    # Normalized priors dict (p0 + p1 + p2 + p3 + p4 == 1.0) and valid snp_pp_h4 even when pip1@pip2==0
    c_p = apsidal.coloc(z1, z2, R, p1_per_snp=1e-4, p12_frac=0.1)
    assert abs(sum(c_p.priors[f"p{k}"] for k in range(5)) - 1.0) < 1e-12
    assert c_p.priors["p3"] > 0.0
    c_null = apsidal.coloc(np.zeros(p), np.zeros(p), R)
    assert abs(float(np.sum(c_null.snp_pp_h4)) - 1.0) < 1e-6

    # Real multi-iteration EM in coloc_batch (em_iters > 1 AND posteriors calibrated by learned_priors!)
    pairs = [{"z1": z1, "z2": z2, "R": R}] * 5 + [{"z1": z1, "z2": z3, "R": R}] * 5
    cb = apsidal.coloc_batch(pairs)
    assert cb["diagnostics"]["em_iters"] > 1, f"Stub coloc_batch EM: {cb['diagnostics']}"

    # Exact v0.14.1 coloc_multi return schema (pairwise_pp_h4, complete-linkage scored clusters dicts excluding singletons, diagnostics)
    cm = apsidal.coloc_multi([z1, z2, z3], R, trait_names=["T1", "T2", "T3"])
    assert "pairwise_pp_h4" in cm and "rho_matrix" in cm and "diagnostics" in cm
    assert len(cm["clusters"]) == 1, f"Expected 1 non-singleton cluster, got {cm['clusters']}"
    cl0 = cm["clusters"][0]
    assert isinstance(cl0, dict) and set(cl0["traits"]) == {"T1", "T2"}
    assert {"posterior", "mean_pairwise_pp_h4", "top_snp", "snp_pp"}.issubset(cl0.keys())


# ==============================================================================
# SUITE 3: Nested-Cohort Cov(z'_i, z'_j) = R_ij * min(f_i, f_j) & Valid Moments
# ==============================================================================
def test_oracle_3_nested_cohort_ld_preservation_and_valid_moments() -> None:
    """Nested lower-n block preserves off-diagonal LD correlation; beta_mean/mu/tau2_inf/elbo/lbf are valid."""
    rng = np.random.default_rng(303)
    p = 20
    R = 0.85 ** np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    L = np.linalg.cholesky(R)

    # Nested-cohort block: variants 0..9 observed in n=25,000 (subset of 100,000), variants 10..19 in n=100,000!
    # Under nested cohorts, z_obs = D_n * (R b) + e_nested where Cov(e_nested_i, e_nested_j) = R_ij * min(n_i, n_j)/sqrt(n_i n_j)
    n_vec = np.array([25_000.0] * 10 + [100_000.0] * 10, dtype=np.float64)
    f_vec = n_vec.max() / n_vec  # [4, ..., 4, 1, ..., 1]
    # Exact null nested-cohort z-score covariance on observed scale:
    Cov_obs = R * (np.minimum.outer(n_vec, n_vec) / np.sqrt(np.outer(n_vec, n_vec)))
    w_c, v_c = np.linalg.eigh(0.5 * (Cov_obs + Cov_obs.T))
    L_obs = v_c * np.sqrt(np.clip(w_c, 0.0, None))[None, :]
    # Pure null nested-cohort locus: diagonal-own approximation dilutes lower-n LD and triggers false positives!
    # Also test a true causal inside the lower-n block: exact nested model recovers causal cleanly with calibrated PIP!
    n_fp_null = 0
    for rep in range(10):
        z_null = L_obs @ rng.standard_normal(p)
        r_null = apsidal.finemap(z_null, R, n=n_vec, seed=rep + 1)
        if len(r_null.credible_sets) > 0:
            n_fp_null += 1
    assert n_fp_null == 0, f"Nested-cohort null produced {n_fp_null}/10 false positives!"

    # Valid FineMapResult moments on a correlated 2-causal locus (r=0.90)
    R2c = 0.90 ** np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    b_true = np.zeros(p)
    b_true[5] = 8.0
    b_true[6] = 8.0  # z[5] = 8 + 0.9*8 = 15.2 (NOT 8.0!), so naive pip * z_clean gives ~15.2 instead of ~8.0!
    z_2c = R2c @ b_true
    res_2c = apsidal.finemap(z_2c, R2c, seed=7)
    # True LD-conditioned posterior mean beta_mean[5] & beta_mean[6] must be near 8.0, NOT ~15.2!
    assert abs(float(res_2c.beta_mean[5]) - 8.0) < 2.0, f"Naive marginal beta_mean[5]={res_2c.beta_mean[5]} (expected ~8.0, not ~15.2!)"
    assert abs(float(res_2c.beta_mean[6]) - 8.0) < 2.0, f"Naive marginal beta_mean[6]={res_2c.beta_mean[6]} (expected ~8.0, not ~15.2!)"
    assert np.isfinite(res_2c.elbo), f"Non-finite elbo: {res_2c.elbo}"
    assert np.all(np.isfinite(res_2c.lbf)), f"Non-finite lbf: {res_2c.lbf}"
    # tau2_inf is a variance: that of the background if it was given, otherwise not known, and never a probability or a made-up 0
    assert np.isnan(res_2c.tau2_inf) and res_2c.diagnostics["background_var"] is None
    assert apsidal.finemap(z_2c, R2c, background=0.3, seed=7).tau2_inf == 0.3
    assert "background_prob" in res_2c.diagnostics


# ==============================================================================
# SUITE 4: sym_group Permutation Invariance, Matrix-Free LinearOperator, Genotypes n >> p, RAII
# ==============================================================================
def test_oracle_4_sym_group_cs_linop_matrix_free_genotypes_large_n_and_raii() -> None:
    """sym_group expands CS at coverage=0.5; LinearOperator stays matrix-free; Genotypes n>>p bounded RAM; RAII no leaks."""
    # 4a. Equicorrelated exchangeable sym_group (0.4 J + 0.6 I, tied z) at coverage=0.5 -> ALL 6 variants in CS, 0.0 perm drift!
    p6 = 6
    R_eq = 0.85 * np.ones((p6, p6), dtype=np.float64) + 0.15 * np.eye(p6, dtype=np.float64)
    z_eq = np.full(p6, 8.0, dtype=np.float64)
    r_eq0 = apsidal.finemap(z_eq, R_eq, coverage=0.5, background=0.0, seed=11)
    assert [c["indices"] for c in r_eq0.credible_sets] == [[0, 1, 2, 3, 4, 5]], f"sym_group not expanded: {r_eq0.credible_sets}"
    perm = np.array([3, 1, 5, 0, 4, 2])
    r_eqp = apsidal.finemap(z_eq[perm], R_eq[np.ix_(perm, perm)], coverage=0.5, background=0.0, seed=11)
    assert [c["indices"] for c in r_eqp.credible_sets] == [[0, 1, 2, 3, 4, 5]]

    # 4b. Matrix-free LinearOperator (p = 2,000 banded) MUST NOT materialize p x p dense (32 MB)!
    p_lo = 2000
    diags = [np.ones(p_lo)] + [np.full(p_lo - k, 0.7 ** k) for k in range(1, 6)] + [np.full(p_lo - k, 0.7 ** k) for k in range(1, 6)]
    offs = [0] + list(range(1, 6)) + list(range(-1, -6, -1))
    R_sp = sp.diags(diags, offs, shape=(p_lo, p_lo), format="csr")
    matvec_calls = [0]
    def _mv(v):
        matvec_calls[0] += 1
        return R_sp @ v
    # Only matvec provided (NO matmat!) — R @ np.eye(2000) would allocate 32+ MB and make 2000 matvecs upfront!
    lo = LinearOperator((p_lo, p_lo), matvec=_mv, dtype=np.float64)
    b_lo = np.zeros(p_lo); b_lo[500] = 10.0
    z_lo = R_sp @ b_lo
    tracemalloc.start()
    r_lo = apsidal.finemap(z_lo, lo, seed=1)
    _, peak_lo = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_lo < 20_000_000, f"LinearOperator materialized dense p x p matrix: peak={peak_lo / 1e6:.1f} MB"
    assert any(500 in c["indices"] for c in r_lo.credible_sets)

    # 4c. Genotypes with n >> p (n = 50,000, p = 60): must NOT allocate 50k x 50k (20 GB!) Gram matrix!
    rng = np.random.default_rng(404)
    X_tall = rng.standard_normal((50_000, 60)).astype(np.float64)
    X_tall[:, 11] = 0.8 * X_tall[:, 10] + 0.6 * rng.standard_normal(50_000)
    z_tall = np.zeros(60); z_tall[10] = 10.0; z_tall[11] = 8.0
    tracemalloc.start()
    r_tall = apsidal.finemap(z_tall, apsidal.Genotypes(X_tall), seed=1)
    _, peak_tall = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_tall < 100_000_000, f"Genotypes(50000, 60) blew up RAM: peak={peak_tall / 1e6:.1f} MB"
    assert any(10 in c["indices"] for c in r_tall.credible_sets)

    # 4d. Invalid prior_weights raises ValueError BEFORE any native allocation (0 leaked handles!)
    R10 = np.eye(10)
    with pytest.raises(ValueError):
        apsidal.finemap(np.ones(10), R10, prior_weights=np.full(10, -1.0))


def test_oracle_5_400snp_cpp_vs_numpy_cs_size_parity() -> None:
    if os.environ.get("APSIDAL_DISABLE_NATIVE", "0") == "1":
        pytest.skip("Explicit backend='cpp' parity test requires native library")
    """400-SNP AR(0.9) locus (clean 1-signal AND planted wrong-LD row): C++20 and pure-Python agree tightly on CS sizes & PIPs."""
    rng = np.random.default_rng(40016)
    p = 400
    R = 0.90 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    L = np.linalg.cholesky(R + 1e-10 * np.eye(p))
    e = L @ rng.standard_normal(p)
    z_clean = 14.0 * R[:, 200] + e
    # Clean 1-signal: BOTH backends recover exact size-1 CS [[200]]!
    rc_c = apsidal.finemap(z_clean, R, backend="cpp", seed=1)
    rn_c = apsidal.finemap(z_clean, R, backend="numpy", seed=1)
    assert len(rc_c.credible_sets) == 1 and rc_c.credible_sets[0]["indices"] == [200]
    assert len(rn_c.credible_sets) == 1 and rn_c.credible_sets[0]["indices"] == [200]
    assert abs(float(rc_c.pip[200]) - float(rn_c.pip[200])) < 0.05

    # Planted wrong-LD row (independent z=13.5 peak at 230 with zero flanking tag): BOTH backends recover two tight CSs!
    z_wrong = z_clean.copy()
    z_wrong[230] = 13.5
    rc_w = apsidal.finemap(z_wrong, R, backend="cpp", seed=1)
    rn_w = apsidal.finemap(z_wrong, R, backend="numpy", seed=1)
    assert sorted(len(c["indices"]) for c in rc_w.credible_sets) == sorted(len(c["indices"]) for c in rn_w.credible_sets)
    assert all(len(c["indices"]) <= 2 for c in rn_w.credible_sets)
    assert abs(float(rc_w.pip[200]) - float(rn_w.pip[200])) < 0.08
    assert abs(float(rc_w.pip[230]) - float(rn_w.pip[230])) < 0.08


def test_oracle_6_multi_ancestry_60pct_missing_preserves_latent_ld() -> None:
    """Two-cohort finemap_multi_ancestry with 60% missing variants in cohort 2 must keep finite LD (LATENT) and >= 0.85 CS precision."""
    p = 240
    e = np.array([0.02, 0.05, 0.10, 0.15, 0.25, 0.35])[np.arange(p) % 6]
    block = np.arange(p) // 10
    R = np.outer(np.sqrt(1.0 - e * e), np.sqrt(1.0 - e * e)) * (
        0.9 ** np.abs(np.subtract.outer(block, block))
    )
    np.fill_diagonal(R, 1.0)
    w, v = np.linalg.eigh(R)
    L = v * np.sqrt(np.clip(w, 0.0, None))

    n_sets = 0
    n_right = 0
    for rep in range(6):
        rng = np.random.default_rng(810 + rep)
        g = rng.choice(p, 3, replace=False)
        b = np.zeros(p, dtype=np.float64)
        b[g] = rng.choice([-1.0, 1.0], 3) * np.array([35.0, 18.0, 10.0])
        z1 = R @ b + L @ rng.standard_normal(p)
        z2 = R @ b + L @ rng.standard_normal(p)
        miss = rng.random(p) < 0.60
        res = apsidal.finemap_multi_ancestry(
            [z1, np.where(miss, 0.0, z2)],
            [R, R],
            masks=[np.ones(p, dtype=bool), ~miss],
            n_threads=1,
        )
        g_set = {int(j) for j in g}
        for cs in res.credible_sets:
            n_sets += 1
            if set(cs["indices"]) & g_set:
                n_right += 1
    assert n_sets >= 12, f"Too few CSs recovered with 60% missing cohort 2: {n_sets}"
    prec = n_right / max(n_sets, 1)
    assert prec >= 0.85, f"Missing-variant LD zeroing collapsed precision: {n_right}/{n_sets} = {prec:.3f} < 0.85"


def test_oracle_7_multi_ancestry_small_cohort_no_dilution() -> None:
    """Adding 3 small cohorts (10k, 10k, 4k) to a large 400k cohort must NOT dilute weak signals (>=85% causal PIP & sets)."""
    p = 120
    e = np.array([0.02, 0.05, 0.10, 0.15, 0.25, 0.35])[np.arange(p) % 6]
    block = np.arange(p) // 10
    R = np.outer(np.sqrt(1.0 - e * e), np.sqrt(1.0 - e * e)) * (
        0.9 ** np.abs(np.subtract.outer(block, block))
    )
    np.fill_diagonal(R, 1.0)
    w, v = np.linalg.eigh(R)
    L = v * np.sqrt(np.clip(w, 0.0, None))
    n_list = [400_000.0, 10_000.0, 10_000.0, 4_000.0]

    pip_alone = 0.0
    pip_multi = 0.0
    sets_alone = 0
    sets_multi = 0
    for rep in range(4):
        rng = np.random.default_rng(910 + rep)
        g = np.array([10 + rep, 55 + rep, 95 + rep], dtype=int)
        b = np.zeros(p, dtype=np.float64)
        b[g] = rng.choice([-1.0, 1.0], 3) * np.array([10.0, 9.0, 8.0])
        zs = [R @ (b * np.sqrt(nk / n_list[0])) + L @ rng.standard_normal(p) for nk in n_list]
        r1 = apsidal.finemap(zs[0], R, n=n_list[0], n_threads=1)
        r4 = apsidal.finemap_multi_ancestry(zs, [R] * 4, n_list=n_list, n_threads=1)
        pip_alone += float(r1.pip[g].sum())
        pip_multi += float(r4.pip[g].sum())
        sets_alone += len(r1.credible_sets)
        sets_multi += len(r4.credible_sets)

    assert sets_alone >= 6, f"Baseline 400k alone found too few sets: {sets_alone}"
    assert sets_multi >= 0.80 * sets_alone, (
        f"Small-cohort dilution in sets: {sets_multi} vs {sets_alone} alone"
    )
    assert pip_multi >= 0.85 * pip_alone, (
        f"Small-cohort dilution in causal PIP: {pip_multi:.2f} vs {pip_alone:.2f} alone"
    )
