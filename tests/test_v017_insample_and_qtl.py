"""Permanent v0.17.0 regression & contract tests for finemap_insample, finemap_qtl, Panel, _PyData, and positional n."""
from __future__ import annotations

import math
import os
import numpy as np
import pytest

import apsidal
from apsidal._insample import Panel, insample_loglik, _PyInsampleChain


def test_positional_n_backward_compat():
    rng = np.random.default_rng(1701)
    p = 40
    R = 0.8 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    z = 6.5 * R[:, 15] + np.linalg.cholesky(R) @ rng.standard_normal(p)
    r_pos = apsidal.finemap(z, R, 20000, seed=1)
    r_kw = apsidal.finemap(z, R, n=20000, seed=1)
    assert np.array_equal(r_pos.pip, r_kw.pip)
    assert r_pos.credible_sets == r_kw.credible_sets


def test_purepy_pydata_unequal_n_multi_ancestry_parity():
    rng = np.random.default_rng(1702)
    p = 50
    R = 0.85 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    L = np.linalg.cholesky(R)
    # Null locus with unequal per-variant sample sizes (weak-tag / FILLED pv regime)
    z1 = L @ rng.standard_normal(p)
    z2 = L @ rng.standard_normal(p)
    n1 = np.where(np.arange(p) % 3 == 0, 2000.0, 40000.0)
    n2 = np.where(np.arange(p) % 4 == 0, 1500.0, 35000.0)
    r_py = apsidal.finemap_multi_ancestry([z1, z2], [R, R], n_list=[n1, n2], backend="numpy", seed=1)
    assert np.all(np.isfinite(r_py.pip))
    assert float(np.max(r_py.pip)) < 0.25
    assert len(r_py.credible_sets) == 0
    # Direct _PyData.single_signal_lbf check on a FILLED missing variant (kind==3, pv[10]=0.25 != v=16.0):
    # Fails on v0.16.0 (scalar self.v) and passes on v0.17.0 (per-variant self.pv)!
    from apsidal._engine import Reference, _PyData
    z_sig = np.zeros(p, dtype=np.float64); z_sig[9] = 6.0
    pa_t = np.full(p, -1, dtype=np.int32); pa_t[10] = 9
    re_t = np.zeros(p, dtype=np.float64); re_t[10] = 0.85
    pv_vec = np.full(p, 16.0, dtype=np.float64); pv_vec[10] = 0.25
    pd = _PyData(
        ref=Reference(R, p), z_ord=z_sig, own_ord=np.zeros(p),
        pa=pa_t, vis=np.arange(p, dtype=np.int32), re=re_t,
        kind=np.where(np.arange(p) == 10, 3, 0).astype(np.int8),
        order=np.arange(p, dtype=np.int32), sign=np.ones(p),
        r2bar=0.0, om2=0.0, v=16.0, pu=0.0, s2=0.0, eps=0.0,
        A_grid=np.array([0.0]), E_grid=np.array([1.0]), U_grid=np.array([0.0]),
        lp_ae=np.zeros((1, 1)), lp_u=np.zeros(1), pv=pv_vec,
    )
    lbf_10 = float(pd.single_signal_lbf()[10])
    assert abs(lbf_10 - 1.595400) < 1e-4 and abs(lbf_10 - 3.762600) > 0.5
    if apsidal._native.native_available():
        r_nat = apsidal.finemap_multi_ancestry([z1, z2], [R, R], n_list=[n1, n2], backend="cpp", seed=1)
        assert abs(float(np.max(r_py.pip)) - float(np.max(r_nat.pip))) < 0.10


def test_exact_slot_permutation_detailed_balance():
    """Verify exact finite-state Markov stationary residual ||pi P - pi||_1 <= 1e-13 under uniform birth slot-permutation."""
    rng = np.random.default_rng(1703)
    p = 4
    R = 0.7 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    z = np.array([3.2, 2.5, -1.8, 0.9], dtype=np.float64)
    N = 100.0
    v = np.array([16.0], dtype=np.float64)
    info = np.ones(p, dtype=np.float64)
    lpk = np.log(np.array([0.5, 0.35, 0.15], dtype=np.float64))
    lw = np.full((1, p), -math.log(p), dtype=np.float64)

    # Enumerate ordered states of size K in {0, 1, 2} (unique variants, order matters!)
    states: list[tuple[int, ...]] = [()]
    for i in range(p):
        states.append((i,))
    for i in range(p):
        for j in range(p):
            if i != j:
                states.append((i, j))
    s_idx = {s: idx for idx, s in enumerate(states)}
    n_st = len(states)

    # Exact target distribution pi(ordered tuple S) = (1 / |S|!) * P(K=|S|) * prod w_j * L(S)
    log_pi = np.zeros(n_st, dtype=np.float64)
    for idx, s in enumerate(states):
        K = len(s)
        ll = insample_loglik(R[np.ix_(s, s)], z[list(s)], np.full(K, 16.0), np.ones(K), N) if K else 0.0
        log_pi[idx] = lpk[K] - K * math.log(p) + ll
    pi = np.exp(log_pi - np.max(log_pi))
    pi /= np.sum(pi)

    # Construct exact transition matrix P of Chain::step() with uniform birth slot permutation!
    ch = _PyInsampleChain(R, z, info, N, lw, v, lpk, gram=True, beta=1.0, seed=1)
    P_mat = np.zeros((n_st, n_st), dtype=np.float64)
    for idx, s in enumerate(states):
        ch.g = list(s)
        ch.m = [0] * len(s)
        K = len(s)
        choices = [(-1, 1.0)] if K == 0 else [(-1, 0.5)] + [(k, 0.5 / K) for k in range(K)]
        for drop_k, p_pick in choices:
            _lk = ch.look(drop_k); g0, T, top, total = _lk[0], _lk[9], _lk[10], _lk[11]
            K0 = len(g0)
            if K0 < 2 and total > 0.0:
                a = float(lpk[K0 + 1] - lpk[K0]) + top + math.log(total) - (0.0 if K0 else math.log(2.0))
                add = 1.0 / (1.0 + math.exp(-a))
            else:
                add = 0.0
            # Rejection / death branch
            if drop_k < 0:
                P_mat[idx, idx] += p_pick * (1.0 - add)
            else:
                # leave(drop_k) swaps last element into drop_k
                g_dead = list(s)
                g_dead[drop_k] = g_dead[-1]
                g_dead.pop()
                P_mat[idx, s_idx[tuple(g_dead)]] += p_pick * (1.0 - add)
            # Birth / replace branch
            if add > 0.0:
                probs = T / total
                for j in range(p):
                    if probs[j] <= 0.0:
                        continue
                    if drop_k < 0:
                        g_base = list(s) + [j]
                        K_new = len(g_base)
                        for u in range(K_new):
                            g_perm = list(g_base)
                            g_perm[u], g_perm[-1] = g_perm[-1], g_perm[u]
                            P_mat[idx, s_idx[tuple(g_perm)]] += p_pick * add * probs[j] / K_new
                    else:
                        g_rep = list(s)
                        g_rep[drop_k] = j
                        P_mat[idx, s_idx[tuple(g_rep)]] += p_pick * add * probs[j]

    assert np.allclose(P_mat.sum(axis=1), 1.0, atol=1e-13)
    resid = float(np.sum(np.abs(pi @ P_mat - pi)))
    assert resid <= 1e-13, f"Stationary residual {resid:.3e} violated exact detailed balance!"


def test_insample_and_qtl_8_of_8_exact_invariances():
    rng = np.random.default_rng(1704)
    n, p = 200, 60
    R = 0.85 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    Lr = np.linalg.cholesky(R)
    X = rng.standard_normal((n, p)) @ Lr.T
    C = rng.standard_normal((n, 3))
    y = 0.5 * X[:, 12] - 0.4 * X[:, 45] + C @ np.array([0.4, -0.3, 0.2]) + rng.standard_normal(n)
    z = 7.0 * R[:, 12] - 5.5 * R[:, 45] + Lr @ rng.standard_normal(p)

    perm = rng.permutation(p)
    sgn = rng.choice([-1.0, 1.0], size=p)
    rperm = rng.permutation(n)
    Q_rot, _ = np.linalg.qr(rng.standard_normal((3, 3)))

    bq = apsidal.finemap_qtl(X, y, covariates=C, seed=1)
    assert np.max(np.abs(apsidal.finemap_qtl(X[:, perm], y, covariates=C, seed=1).pip - bq.pip[perm])) == 0.0
    assert np.max(np.abs(apsidal.finemap_qtl(X * sgn[None, :], y, covariates=C, seed=1).pip - bq.pip)) == 0.0
    assert np.max(np.abs(apsidal.finemap_qtl(X[rperm], y[rperm], covariates=C[rperm], seed=1).pip - bq.pip)) == 0.0
    assert np.max(np.abs(apsidal.finemap_qtl(3.0 * X - 7.0, 100.0 - 5.0 * y, covariates=C, seed=1).pip - bq.pip)) == 0.0
    assert np.max(np.abs(apsidal.finemap_qtl(X, y, covariates=C @ Q_rot, seed=1).pip - bq.pip)) == 0.0

    bi = apsidal.finemap_insample(z, R, seed=1)
    assert np.max(np.abs(apsidal.finemap_insample(3.0 * z, R, seed=1).pip - bi.pip)) == 0.0
    assert np.max(np.abs(apsidal.finemap_insample(z[perm], R[np.ix_(perm, perm)], seed=1).pip - bi.pip[perm])) == 0.0
    assert np.max(np.abs(apsidal.finemap_insample(z * sgn, (R * sgn[:, None]) * sgn[None, :], seed=1).pip - bi.pip)) == 0.0

    # Panel(R) Ledoit-Wolf exact perm & sign invariance
    G_ref = rng.standard_normal((500, p)) @ Lr.T
    G_ref -= G_ref.mean(axis=0, keepdims=True)
    G_ref /= np.sqrt(np.sum(G_ref * G_ref, axis=0, keepdims=True))
    R_ref = 0.5 * (G_ref.T @ G_ref + (G_ref.T @ G_ref).T); np.fill_diagonal(R_ref, 1.0)
    bp = apsidal.finemap_insample(z, R_ref, panel_n=500, seed=1)
    assert np.max(np.abs(apsidal.finemap_insample(z[perm], R_ref[np.ix_(perm, perm)], panel_n=500, seed=1).pip - bp.pip[perm])) <= 1e-9
    assert np.max(np.abs(apsidal.finemap_insample(z * sgn, (R_ref * sgn[:, None]) * sgn[None, :], panel_n=500, seed=1).pip - bp.pip)) <= 1e-9


def test_symmetric_duplicate_grouping_both_modes():
    rng = np.random.default_rng(1705)
    n, p = 200, 30
    R0 = 0.8 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    L0 = np.linalg.cholesky(R0)
    X0 = rng.standard_normal((n, p)) @ L0.T
    y = 0.55 * X0[:, 10] + rng.standard_normal(n)
    X_dup = np.column_stack([X0, X0[:, 10], -X0[:, 10]])
    rq = apsidal.finemap_qtl(X_dup, y, seed=1)
    sh_q = rq.pip[[10, p, p + 1]]
    assert float(np.ptp(sh_q)) == 0.0 and float(np.sum(sh_q)) > 0.90

    # Summary-stat exact |r|==1 duplicate grouping in finemap_insample!
    idx_dup = list(range(p)) + [10, 10]
    s_dup = np.ones(p + 2); s_dup[-1] = -1.0
    R_dup = (R0[np.ix_(idx_dup, idx_dup)] * s_dup[:, None]) * s_dup[None, :]
    z0 = 7.5 * R0[:, 10] + L0 @ rng.standard_normal(p)
    z_dup = z0[idx_dup] * s_dup
    ri = apsidal.finemap_insample(z_dup, R_dup, seed=1)
    sh_i = ri.pip[[10, p, p + 1]]
    assert float(np.ptp(sh_i)) == 0.0 and float(np.sum(sh_i)) > 0.90


def test_degenerate_edge_guards_all_clean():
    rng = np.random.default_rng(1706)
    p = 20
    R = np.eye(p)
    # p == 0
    r0 = apsidal.finemap_insample(np.zeros(0), np.zeros((0, 0)))
    assert len(r0.pip) == 0 and r0.credible_sets == []
    rq0 = apsidal.finemap_qtl(np.zeros((20, 0)), rng.standard_normal(20))
    assert len(rq0.pip) == 0 and rq0.credible_sets == []

    # z == 0
    rz0 = apsidal.finemap_insample(np.zeros(p), R)
    assert np.all(rz0.pip == 0.0) and rz0.credible_sets == [] and np.all(np.isfinite(rz0.beta_mean))

    # Constant y AND y strictly in span(C) (relative 1e-12 residual guard)
    X = rng.standard_normal((50, p))
    C = rng.standard_normal((50, 3))
    ry_const = apsidal.finemap_qtl(X, np.full(50, 42.0), covariates=C)
    assert np.all(ry_const.pip == 0.0) and ry_const.credible_sets == []
    y_span = 100.0 + C @ np.array([3.0, -2.0, 5.0])
    ry_span = apsidal.finemap_qtl(X, y_span, covariates=C)
    assert np.all(ry_span.pip == 0.0) and ry_span.credible_sets == []

    # M > 16 raises clean ValueError (no stack overflow!)
    bad_tbl = {"rate": np.zeros((1, 20)).tolist(), "number": [0.9, 0.1]}
    with pytest.raises(ValueError):
        apsidal.finemap_insample(rng.standard_normal(p), R, tables=bad_tbl)

    # N < 2 raises clean ValueError
    with pytest.raises(ValueError):
        apsidal.finemap_qtl(rng.standard_normal((4, p)), rng.standard_normal(4), covariates=rng.standard_normal((4, 3)))

    # Pure-null learn_insample_priors returns finite valid table (no div-by-0!)
    tbl_null = apsidal.learn_insample_priors([rz0, ry_span])
    assert np.all(np.isfinite(np.asarray(tbl_null["rate"])))
    assert abs(sum(tbl_null["number"]) - 1.0) < 1e-6


@pytest.mark.skipif(not apsidal._native.native_available(), reason="p=1,430 diffuse-CS scaling test requires native C++20")
def test_diffuse_gt1000_snp_cs_and_purity_no_cliff():
    """Verify >1,000-SNP tight-LD CS is NEVER silently dropped and gets true purity > 0.9 (not hardcoded 0.0!)."""
    rng = np.random.default_rng(1707)
    n, p_block, p_bg = 300, 1400, 30
    # 1,400 distinct tightly correlated variants (r ~ 0.999, not exact duplicates) -> CS size > 1,000!
    f = rng.standard_normal((n, 1))
    X_blk = f + 0.015 * rng.standard_normal((n, p_block))
    X = np.hstack([X_blk, rng.standard_normal((n, p_bg))])
    y = 1.5 * f.ravel() + rng.standard_normal(n)
    res = apsidal.finemap_qtl(X, y, seed=1, tol=0.03)
    assert len(res.credible_sets) >= 1
    cs0 = res.credible_sets[0]
    assert cs0["size"] > 1000, f"Expected diffuse CS size > 1000, got {cs0['size']}"
    assert cs0["purity"] > 0.95, f"Expected real purity > 0.90 on diffuse tight-LD CS, got {cs0['purity']}"


def test_purepy_twin_zero_cpp_calls_and_exact_loglik(monkeypatch):
    rng = np.random.default_rng(1708)
    p = 35
    R = 0.85 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    Lr = np.linalg.cholesky(R)
    z = 7.0 * R[:, 10] - 5.5 * R[:, 25] + Lr @ rng.standard_normal(p)
    info = np.linspace(0.7, 1.0, p)

    # Exact log L(S) vs Woodbury identity (<= 1e-13!)
    for g_set in ([], [10], [10, 25], [5, 10, 25, 30]):
        vs = np.array([16.0 * (i + 1) for i in range(len(g_set))], dtype=np.float64)
        ll_py = insample_loglik(R[np.ix_(g_set, g_set)], z[g_set], vs, info[g_set], 200.0) if g_set else 0.0
        if g_set:
            ev = vs * info[g_set]
            Rs = R[np.ix_(g_set, g_set)]
            _, ld_w = np.linalg.slogdet(np.eye(len(g_set)) + np.diag(np.sqrt(ev)) @ Rs @ np.diag(np.sqrt(ev)))
            Q_w = float(z[g_set] @ np.linalg.solve(Rs + np.diag(1.0 / ev), z[g_set]))
            ll_w = -0.5 * float(ld_w) - 0.5 * 200.0 * math.log(max(1.0 - Q_w / 200.0, 1e-12))
        else:
            ll_w = 0.0
        assert abs(ll_py - ll_w) <= 1e-13

    r_nat = apsidal.finemap_insample(z, R, seed=1, tol=0.02)
    calls = []
    monkeypatch.setattr("apsidal._insample.get_library", lambda: (calls.append(1), None)[1])
    r_py = apsidal.finemap_insample(z, R, backend="numpy", seed=1, tol=0.02)
    assert len(calls) == 0, "backend='numpy' must make literal 0 C++ calls!"
    assert float(np.corrcoef(r_nat.pip, r_py.pip)[0, 1]) > 0.995


def test_zero_glue_composition_with_coloc_and_learn_priors():
    rng = np.random.default_rng(1709)
    n, p = 250, 50
    R = 0.8 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    Lr = np.linalg.cholesky(R)
    X = rng.standard_normal((n, p)) @ Lr.T
    y = 0.55 * X[:, 20] + rng.standard_normal(n)
    z_gwas = 7.5 * R[:, 20] + Lr @ rng.standard_normal(p)

    eqtl_fit = apsidal.finemap_qtl(X, y, seed=1)
    gwas_fit = apsidal.finemap_insample(z_gwas, R, seed=1)
    assert isinstance(eqtl_fit, apsidal.FineMapResult)
    assert isinstance(gwas_fit, apsidal.FineMapResult)

    # Unified sizes() lets finemap_qtl & finemap_insample combine directly into learn_insample_priors!
    tbl = apsidal.learn_insample_priors([eqtl_fit, gwas_fit])
    assert np.asarray(tbl["rate"]).shape == (1, 4)
    refit = apsidal.finemap_qtl(X, y, tables=tbl, seed=1)
    assert float(refit.pip[20]) > 0.5

    # Zero-glue composition with coloc()!
    z_eqtl = np.sqrt(n) * (X.T @ y) / (np.sqrt(np.sum(X * X, axis=0)) * np.linalg.norm(y))
    col = apsidal.coloc(z_eqtl, z_gwas, R, fit1=eqtl_fit, fit2=gwas_fit, seed=1)
    assert col.pp_h4 > 0.90


def test_tiny_loci_p1_z50_and_p2_k2_all_active():
    """Lock Tiny-locus contract: p=1 z=50 exact unit-noise BF (pip~1, 1 CS) and p=2 K=2 K0==p clean handling."""
    r1 = apsidal.finemap_insample(np.array([50.0]), np.array([[1.0]]), seed=1)
    assert float(r1.pip[0]) > 0.9999 and len(r1.credible_sets) == 1 and r1.credible_sets[0]["indices"] == [0]
    r1_null = apsidal.finemap_insample(np.array([0.2]), np.array([[1.0]]), seed=1)
    assert float(r1_null.pip[0]) < 0.25 and len(r1_null.credible_sets) == 0

    # p = 2 with 2 strong independent signals (triggers K0 == p inside Chain::look!)
    r2 = apsidal.finemap_insample(np.array([12.0, -11.0]), np.eye(2), seed=1)
    assert np.all(np.isfinite(r2.pip)) and np.all(np.isfinite(r2.beta_mean))
    r2_py = apsidal.finemap_insample(np.array([12.0, -11.0]), np.eye(2), backend="numpy", seed=1)
    assert np.all(np.isfinite(r2_py.pip))


def test_dense_multisignal_credible_sets_enforce_min_purity_and_coverage():
    """Every returned credible set must strictly satisfy purity >= min_purity and real >= coverage."""
    rng = np.random.default_rng(2026)
    n_blk = 16 if apsidal._native.native_available() else 4
    blk = 0.85 ** np.abs(np.subtract.outer(np.arange(20), np.arange(20)))
    R = np.kron(np.eye(n_blk), blk)
    p = R.shape[0]
    caus = np.arange(n_blk) * 20 + 10
    beta = rng.choice([-1.0, 1.0], size=n_blk) * 8.0
    z = R[:, caus] @ beta + np.linalg.cholesky(R) @ rng.standard_normal(p)
    prev_n = None
    for mp in (0.5, 0.75):
        res = apsidal.finemap_insample(z, R, coverage=0.95, min_purity=mp, seed=1)
        if mp == 0.5:
            assert len(res.credible_sets) >= max(n_blk - 2, 1)
        else:
            assert 1 <= len(res.credible_sets) <= prev_n
        prev_n = len(res.credible_sets)
        for cs in res.credible_sets:
            assert cs["purity"] >= mp - 1e-12, f"CS purity {cs['purity']} < {mp}"
            assert cs["real"] >= 0.95 - 1e-12, f"CS real {cs['real']} < 0.95"
            assert cs["size"] <= 20, f"CS bled across independent blocks: size={cs['size']}"


def test_strict_input_validation_and_degenerate_matrices():
    """Reject NaN/Inf/asymmetric/out-of-bounds/zero-rank R and NaN/Inf/bool panel_n cleanly."""
    z5 = np.array([8.0, 0.0, 0.0, 0.0, 0.0])
    R_nan = np.eye(5); R_nan[2, 2] = np.nan
    R_inf = np.full((5, 5), np.inf)
    R_neg = -np.eye(5)
    R_zero = np.zeros((5, 5))
    R_2x = 2.0 * np.eye(5)
    R_asym = np.eye(5); R_asym[0, 1] = 0.5
    for bad_R in (R_nan, R_inf, R_neg, R_zero, R_2x, R_asym, np.ones((3, 5))):
        with pytest.raises(ValueError):
            Panel(bad_R)
        with pytest.raises(ValueError):
            apsidal.finemap_insample(z5, bad_R)
        with pytest.raises(ValueError):
            apsidal.finemap_insample(z5, bad_R, panel_n=500)
    for bad_pn in (float("nan"), float("inf"), float("-inf"), 1.5, -5.0, True, "bad"):
        with pytest.raises(ValueError):
            apsidal.finemap_insample(z5, np.eye(5), panel_n=bad_pn)
    rng = np.random.default_rng(7)
    X_rd = rng.standard_normal((25, 40)); X_rd -= X_rd.mean(0); X_rd /= X_rd.std(0)
    R_rd = (X_rd.T @ X_rd) / 25.0
    with pytest.raises(ValueError):
        apsidal.finemap_insample(rng.standard_normal(40), R_rd, panel_n=float("nan"))


def test_rank1_p1_panel_monomorphic_purity_and_learn_priors():
    """Verify p=1 works with panel_n/Panel(R), zero-var SNPs get PIP=0, true purity enforced, and learn_insample_priors works."""
    r1a = apsidal.finemap_insample(np.array([8.0]), np.array([[1.0]]))
    r1b = apsidal.finemap_insample(np.array([8.0]), np.array([[1.0]]), panel_n=500)
    r1c = apsidal.finemap_insample(np.array([8.0]), Panel(np.array([[1.0]])))
    for rr in (r1a, r1b, r1c):
        assert rr.pip[0] > 0.9999 and len(rr.credible_sets) == 1 and rr.credible_sets[0]["indices"] == [0]
        assert "record" in rr.diagnostics and len(rr.diagnostics["number"]) == 128

    r_mono = apsidal.finemap_insample(np.array([6.0, 5.8]), np.array([[1.0, 0.0], [0.0, 0.0]]), min_purity=0.5)
    assert float(r_mono.pip[1]) == 0.0
    assert float(r_mono.pip[0]) > 0.99
    assert len(r_mono.credible_sets) == 1 and r_mono.credible_sets[0]["indices"] == [0]
    assert r_mono.credible_sets[0]["purity"] >= 0.5

    r3 = apsidal.finemap_insample(np.array([8.0, 0.0, 0.0]), np.eye(3), seed=1)
    tbl = apsidal.learn_insample_priors([r1a, r_mono, r3])
    assert "rate" in tbl and "number" in tbl and np.all(np.isfinite(tbl["rate"]))


def test_purepy_cover_probabilities_bounded_and_correlated_2signal():
    """Verify backend='numpy' strictly obeys 0 <= coverage <= real <= 1 and separates correlated 2-signal loci cleanly."""
    p = 50
    R = np.eye(p, dtype=np.float64)
    R[0, 1] = R[1, 0] = 0.9995
    R[2, 3] = R[3, 2] = 0.9995
    for a in (0, 1):
        for b in (2, 3):
            R[a, b] = R[b, a] = 0.65
    rng = np.random.default_rng(19)
    L = np.linalg.cholesky(R)
    z_2s = 8.0 * R[:, 0] + 7.5 * R[:, 2] + L @ rng.standard_normal(p)
    rn = apsidal.finemap_insample(z_2s, R, seed=19, backend="numpy")
    assert len(rn.credible_sets) == 2, f"Expected 2 pure sets, got {rn.credible_sets}"
    for cs in rn.credible_sets:
        assert 0.0 <= cs["coverage"] <= cs["real"] <= 1.0 + 1e-12
        assert 0.0 <= cs["probability"] <= 1.0 + 1e-12
        assert cs["purity"] >= 0.99

    R_ar = 0.85 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    Lr = np.linalg.cholesky(R_ar)
    rng_s = np.random.default_rng(1005)
    z_sub = 3.2 * R_ar[:, 15] + 3.2 * R_ar[:, 18] + Lr @ rng_s.standard_normal(p)
    rn_sub = apsidal.finemap_insample(z_sub, R_ar, seed=1005, backend="numpy")
    assert len(rn_sub.credible_sets) == 0


def test_insample_variant_perm_exact_zero_full_and_rank_deficient():
    """Verify canonical pre-sorting before Directions gives 0.0 variant-perm invariance even on rank-deficient R."""
    rng = np.random.default_rng(80150)
    n, p = 80, 150
    X = rng.standard_normal((n, p))
    X -= X.mean(0, keepdims=True); X /= np.sqrt(np.mean(X * X, 0, keepdims=True))
    R_rd = (X.T @ X) / n
    z_rd = 7.0 * R_rd[:, 25] - 6.0 * R_rd[:, 110] + (X.T @ rng.standard_normal(n)) / math.sqrt(n)
    perm = rng.permutation(p)
    inv_p = np.argsort(perm)
    r0 = apsidal.finemap_insample(z_rd, R_rd, seed=1)
    r1 = apsidal.finemap_insample(z_rd[perm], R_rd[np.ix_(perm, perm)], seed=1)
    assert float(np.max(np.abs(r0.pip - r1.pip[inv_p]))) == 0.0
    rp0 = apsidal.finemap_insample(z_rd, R_rd, panel_n=500, seed=1)
    rp1 = apsidal.finemap_insample(z_rd[perm], R_rd[np.ix_(perm, perm)], panel_n=500, seed=1)
    assert float(np.max(np.abs(rp0.pip - rp1.pip[inv_p]))) == 0.0


def test_panel_monomorphic_zero_variance_invariance_and_no_t_collapse():
    """Appending monomorphic zero-variance SNPs (diag(R)==0) must leave Panel(R) / panel_n bit-exact."""
    rng = np.random.default_rng(202603)
    R29 = 0.85 ** np.abs(np.subtract.outer(np.arange(29), np.arange(29)))
    L29 = np.linalg.cholesky(R29)
    X_ref = rng.standard_normal((500, 29)) @ L29.T
    X_ref -= X_ref.mean(0)
    X_ref /= np.maximum(X_ref.std(0), 1e-12)
    R_emp = (X_ref.T @ X_ref) / 500.0
    np.fill_diagonal(R_emp, 1.0)
    R_emp_m = np.zeros((30, 30), dtype=np.float64)
    R_emp_m[:29, :29] = R_emp

    z_null = L29 @ rng.standard_normal(29)
    r0 = apsidal.finemap_insample(z_null, R_emp, panel_n=500, seed=7)
    r1 = apsidal.finemap_insample(np.r_[z_null, 0.0], R_emp_m, panel_n=500, seed=7)
    r2 = apsidal.finemap_insample(np.r_[z_null, 8.0], R_emp_m, panel_n=500, seed=7)
    r0p = apsidal.finemap_insample(z_null, Panel(R_emp), seed=7)
    r3 = apsidal.finemap_insample(np.r_[z_null, 8.0], Panel(R_emp_m), seed=7)
    assert float(np.max(np.abs(r0.pip - r1.pip[:29]))) == 0.0 and r1.pip[29] == 0.0
    assert float(np.max(np.abs(r0.pip - r2.pip[:29]))) == 0.0 and r2.pip[29] == 0.0
    assert float(np.max(np.abs(r0p.pip - r3.pip[:29]))) == 0.0 and r3.pip[29] == 0.0
    assert r0.diagnostics["unseen"] == r1.diagnostics["unseen"] == r2.diagnostics["unseen"]
    assert r0p.diagnostics["unseen"] == r3.diagnostics["unseen"]

    R30_m = np.zeros((30, 30), dtype=np.float64)
    R30_m[:29, :29] = R29
    z_tiny = np.zeros(30, dtype=np.float64)
    z_tiny[0] = 1e-14
    z_tiny[29] = 8.0
    for R29_a, R30_a, kw in ((R29, R30_m, dict(panel_n=500)), (R29, R30_m, dict(panel_n="auto")), (Panel(R29), Panel(R30_m), {})):
        rt0 = apsidal.finemap_insample(z_tiny[:29], R29_a, seed=1, **kw)
        rt1 = apsidal.finemap_insample(z_tiny, R30_a, seed=1, **kw)
        assert rt1.pip[29] == 0.0 and all(29 not in cs["indices"] for cs in rt1.credible_sets)
        assert float(np.max(np.abs(rt0.pip - rt1.pip[:29]))) == 0.0

    z_sig = np.r_[7.0 * R29[:, 5] + L29 @ rng.standard_normal(29), 8.0]
    rs0 = apsidal.finemap_insample(z_sig[:29], R29, panel_n=500, seed=3)
    rs1 = apsidal.finemap_insample(z_sig, R30_m, panel_n=500, seed=3)
    assert float(np.max(np.abs(rs0.pip - rs1.pip[:29]))) == 0.0 and rs1.pip[29] == 0.0
    pri = apsidal.learn_insample_priors([rs1, r3])
    assert isinstance(pri, dict) and all(np.all(np.isfinite(np.asarray(v, dtype=float))) for v in pri.values() if isinstance(v, (np.ndarray, list, float, int)))


def test_qtl_extreme_shift_cancellation_invariance():
    """Two-pass centering prevents catastrophic float64 shift cancellation on X+1e12, y+1e12, C+1e12."""
    rng = np.random.default_rng(396)
    n, p = 300, 60
    R = 0.80 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    X = rng.standard_normal((n, p)) @ np.linalg.cholesky(R).T
    C = rng.standard_normal((n, 3))
    y = 0.8 * X[:, 12] - 0.75 * X[:, 45] + 0.5 * C[:, 0] - 0.3 * C[:, 1] + rng.standard_normal(n)

    base = apsidal.finemap_qtl(X, y, covariates=C, seed=11)
    shifted = apsidal.finemap_qtl(X + 1e12, y + 1e12, covariates=C + 1e12, seed=11)
    assert len(base.credible_sets) == 2 and len(shifted.credible_sets) == 2
    s_union = set().union(*(cs["indices"] for cs in shifted.credible_sets))
    assert 12 in s_union and 45 in s_union


def test_coverage_zero_cpp_numpy_parity_and_pydata_pv_zero_warning_free():
    """Verify coverage=0.0 returns 0 CS in both C++ & NumPy and direct _PyData(pv=0) emits zero warnings."""
    import warnings
    from apsidal._engine import _PyData, Reference

    rng = np.random.default_rng(707)
    R20 = 0.8 ** np.abs(np.subtract.outer(np.arange(20), np.arange(20)))
    z20 = 7.0 * R20[:, 5] + np.linalg.cholesky(R20) @ rng.standard_normal(20)
    r_np = apsidal.finemap_insample(z20, R20, coverage=0.0, backend="numpy", seed=5)
    assert len(r_np.credible_sets) == 0
    if os.environ.get("APSIDAL_DISABLE_NATIVE") != "1":
        r_cpp = apsidal.finemap_insample(z20, R20, coverage=0.0, backend="cpp", seed=5)
        assert len(r_cpp.credible_sets) == 0

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R5 = 0.6 ** np.abs(np.subtract.outer(np.arange(5), np.arange(5)))
        ref5 = Reference(R5)
        pd5 = _PyData(
            ref=ref5, z_ord=np.array([5.0, 2.0, 0.0, 1.0, 0.5]), own_ord=np.ones(5),
            pa=np.array([-1, 0, 1, 2, 3], dtype=np.int32), vis=np.arange(5, dtype=np.int32),
            re=np.array([0.0, 0.6, 0.6, 0.6, 0.6]),
            kind=np.array([0, 0, 2, 0, 0], dtype=np.int32),
            order=np.arange(5, dtype=np.int32), sign=np.ones(5),
            r2bar=0.5, om2=0.01, v=1.0, pu=0.01, s2=1.0, eps=0.0,
            A_grid=np.array([1.0]), E_grid=np.array([0.0]), U_grid=np.array([0.0]),
            lp_ae=np.array([0.0]), lp_u=np.array([0.0]),
            pv=np.array([1.0, 1.0, 0.0, 1.0, 1.0]),
        )
        lbf0 = pd5.single_signal_lbf()
        assert lbf0[2] == -1e300 and np.all(np.isfinite(lbf0))


def test_signals_report_lead_always_inside_credible_set_and_perm_invariant():
    """Signals._report() must always place cs['lead'] inside cs['indices'] even on closest-draw reassignment."""
    from apsidal._engine import Reference, Signals

    R = np.array([
        [1.0, 0.2, 0.1, 0.1],
        [0.2, 1.0, 0.85, 0.85],
        [0.1, 0.85, 1.0, 0.99999],
        [0.1, 0.85, 0.99999, 1.0],
    ], dtype=np.float64)
    sig = Signals([Reference(R)], np.arange(4, dtype=np.int32),
                  dup_group=np.array([0, 1, 2, 2], dtype=np.int32),
                  sym_group=np.array([0, 1, 2, 2], dtype=np.int32))
    cs, _ = sig._report(0, np.array([0.0, 0.01, 0.495, 0.495]), 1.0, 0.95)
    assert cs["lead"] in cs["indices"] and cs["indices"] == [2, 3] and cs["lead"] == 2


def test_multi_ancestry_k_list_ignores_masked_n_entries():
    """Masked (NaN z) entries in n_list must have 0.0 effect on multi-ancestry finemap_multi_ancestry()."""
    rng = np.random.default_rng(7171)
    p = 25
    R = 0.7 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    L = np.linalg.cholesky(R)
    z1 = 6.5 * R[:, 12] + L @ rng.standard_normal(p)
    z2 = 5.5 * R[:, 12] + L @ rng.standard_normal(p)
    z2[0] = np.nan
    n1 = np.full(p, 10000.0)
    n2_a = np.full(p, 10000.0)
    n2_b = np.full(p, 10000.0); n2_b[0] = 500000.0
    ra = apsidal.finemap_multi_ancestry([z1, z2], [R, R], n_list=[n1, n2_a], seed=5)
    rb = apsidal.finemap_multi_ancestry([z1, z2], [R, R], n_list=[n1, n2_b], seed=5)
    assert float(np.max(np.abs(ra.pip - rb.pip))) == 0.0


def test_qtl_keep_c_extreme_shift_tiny_scale_and_insample_monomorphic_max_class_and_p1_cov0():
    """Lock keep_c (1e-14), monomorphic highest class ID in learn_insample_priors, and p=1 cov=0."""
    rng = np.random.default_rng(202612)
    n, p = 300, 50
    R = 0.75 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    X = rng.standard_normal((n, p)) @ np.linalg.cholesky(R).T
    C = np.column_stack([rng.standard_normal(n), 0.4 * rng.standard_normal(n), rng.integers(0, 2, size=n).astype(float)])
    y = 0.8 * X[:, 10] - 0.75 * X[:, 35] + 1.5 * C[:, 0] + 1.2 * C[:, 1] + 2.0 * C[:, 2] + rng.standard_normal(n)
    base = apsidal.finemap_qtl(X, y, covariates=C, seed=7)
    C_sh = C.copy(); C_sh[:, 0] += 1e12; C_sh[:, 1] += 1e12; C_sh[:, 2] += 5e11
    r_sh = apsidal.finemap_qtl(X, y, covariates=C_sh, seed=7)
    r_tiny = apsidal.finemap_qtl(X, y, covariates=C * 1e-13, seed=7)
    assert base.diagnostics["dof"] == r_sh.diagnostics["dof"] == r_tiny.diagnostics["dof"] == 296
    assert float(np.max(np.abs(base.pip - r_tiny.pip))) == 0.0
    assert float(np.max(np.abs(base.pip - r_sh.pip))) < 0.02

    R20 = 0.8 ** np.abs(np.subtract.outer(np.arange(20), np.arange(20)))
    R21 = np.zeros((21, 21)); R21[:20, :20] = R20
    z21 = np.r_[7.0 * R20[:, 5] + np.linalg.cholesky(R20) @ rng.standard_normal(20), 0.0]
    cls21 = np.zeros(21, dtype=np.int64); cls21[20] = 2
    for kw in ({}, {"panel_n": 500}):
        fit = apsidal.finemap_insample(z21, R21, classes=cls21, seed=3, **kw)
        rec = fit.diagnostics["record"]
        assert len(rec["classes"]) == 3 and len(rec["mass"][0]) == 3
        pri = apsidal.learn_insample_priors([fit])
        assert isinstance(pri, dict)

    r_p1 = apsidal.finemap_insample(np.array([50.0]), np.array([[1.0]]), coverage=0.0)
    assert len(r_p1.credible_sets) == 0
