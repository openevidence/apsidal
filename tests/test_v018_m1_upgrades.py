"""Regression tests for APSIDAL v0.18.0 upgrades:
exact factored column-contraction MST (panel(513), 1t==4t, own_o, n_threads),
zero-OOM tiled min_abs_block, lbf5 prior-invariance & role-swap parity,
Noisy-OR + log-length V2G (close-rival intronic/3'UTR + 0.0 perm drift),
.pbx alignment/multi-cell-type anti-pseudoreplication/O(n) barcodes/fuzz hardening,
and finemap_insample reference_ld_suspected diagnostic.
"""
from __future__ import annotations

import base64
import json
import struct
import zlib

import numpy as np
import pandas as pd
import pytest

import apsidal
from apsidal._engine import Reference
from apsidal._native import native_available
from apsidal._pbx import CODEC_DEFLATE, HEADER, HEADER_LENGTH, MAGIC, VERSION, PbxError, PbxReader, _decompress, write_pbx_v1


def _build_cutidentity_panel(p: int) -> np.ndarray:
    """Construct standardized PSD factor matrix where top-16 graph drops the optimal 0.70 bridge."""
    r = 16
    half = (p - 1) // 2
    X = np.zeros((r, p), dtype=np.float64)
    X[0, 0] = 1.0
    X[0, 1] = 0.70
    X[1, 1] = np.sqrt(1.0 - 0.70**2)
    for j in range(2, half + 1):
        X[0, j] = 0.62 if j <= 18 else 0.0
        X[1, j] = 0.78 if j <= 18 else 0.995
        rem = max(0.0, 1.0 - X[0, j]**2 - X[1, j]**2)
        X[2 + (j % (r - 2)), j] = np.sqrt(rem)
    for j in range(half + 1, p):
        X[0, j] = 0.59 if j <= half + 18 else 0.0
        X[2, j] = 0.80 if j <= half + 18 else 0.995
        rem = max(0.0, 1.0 - X[0, j]**2 - X[2, j]**2)
        X[3 + (j % (r - 3)), j] = np.sqrt(rem)
    X /= np.linalg.norm(X, axis=0, keepdims=True)
    return X * np.sqrt(r)


def test_exact_factored_mst_panel513_1t_eq_4t_and_own_o():
    """FactoredLD tree recovers exact dense-matrix Prim MST on panel(513) (v0.17.1 fails by 26.84), 1t==4t, and own_o!=None."""
    X = _build_cutidentity_panel(513)
    p = X.shape[1]
    fld = apsidal.FactoredLD(X)
    ref_f = Reference(fld, p)
    R = np.clip(ref_f.X @ ref_f.X.T, -1.0, 1.0)
    np.fill_diagonal(R, 1.0)
    ord_ = np.arange(p, dtype=np.int32)
    sgn = np.ones(p, dtype=np.float64)
    own_o = np.linspace(0.0, 0.25, p, dtype=np.float64)

    ref_d = Reference(R, p)
    pa_d, _, lk_d = ref_d.tree_python(ord_, sgn, 0)
    w_exact = float(np.sum(np.abs(lk_d[pa_d >= 0])))
    pa_p, _, lk_p = ref_f.tree_python(ord_, sgn, 0)
    w_py = float(np.sum(np.abs(lk_p[pa_p >= 0])))
    assert abs(w_py - w_exact) < 1e-8

    pa_do, _, lk_do = ref_d.tree_python(ord_, sgn, 0, own_o=own_o)
    w_exact_o = float(np.sum(np.abs(lk_do[pa_do >= 0])))
    pa_po, _, lk_po = ref_f.tree_python(ord_, sgn, 0, own_o=own_o)
    assert abs(float(np.sum(np.abs(lk_po[pa_po >= 0]))) - w_exact_o) < 1e-8

    if native_available():
        pa_1, vis_1, lk_1 = ref_f.tree(None, ord_, sgn, 0, block=64, n_threads=1)
        pa_4, vis_4, lk_4 = ref_f.tree(None, ord_, sgn, 0, block=64, n_threads=4)
        assert abs(float(np.sum(np.abs(lk_1[pa_1 >= 0]))) - w_exact) < 1e-8
        assert np.array_equal(pa_1, pa_4) and np.array_equal(vis_1, vis_4) and np.array_equal(lk_1, lk_4)
        pa_co, _, lk_co = ref_f.tree(None, ord_, sgn, 0, block=64, own_o=own_o, n_threads=2)
        assert abs(float(np.sum(np.abs(lk_co[pa_co >= 0]))) - w_exact_o) < 1e-8


def test_tiled_min_abs_block_matches_dense_purity_bit_exact():
    """Zero-OOM streaming Reference.min_abs_block matches dense abs(R_oo).min() bit-identically for >512 SNPs."""
    rg = np.random.default_rng(18001)
    p = 650
    X = rg.standard_normal((40, p))
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    ref_f = Reference(apsidal.FactoredLD(X), p)
    idx = np.arange(p, dtype=np.int64)
    dense_min = float(np.abs(np.clip(ref_f.X[idx] @ ref_f.X[idx].T, -1.0, 1.0)).min())
    tiled_min = float(ref_f.min_abs_block(idx))
    assert tiled_min == dense_min


def test_coloc_lbf5_prior_invariance_and_role_swap():
    """Coloc Bayes factors lbf5 must be strictly invariant (0.0 drift) to p1_per_snp across 1e-5..0.05 and role-swap."""
    p = 200
    R = 0.85 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    L = np.linalg.cholesky(R)
    rg = np.random.default_rng(18002)
    z1 = 6.0 * R[:, 100] + L @ rg.standard_normal(p)
    z2 = 6.0 * R[:, 100] + L @ rg.standard_normal(p)
    c_base = apsidal.coloc(z1, z2, R, seed=1)
    c_swap = apsidal.coloc(z2, z1, R, seed=1)
    assert abs(float(c_base.pp_h4) - float(c_swap.pp_h4)) < 1e-12
    lbf_ref = np.asarray(c_base.diagnostics["lbf5"], dtype=float)
    for p1 in (1e-5, 1e-4, 1e-3, 1e-2, 5e-2):
        c_p = apsidal.coloc(z1, z2, R, p1_per_snp=p1, seed=1)
        lbf_p = np.asarray(c_p.diagnostics["lbf5"], dtype=float)
        assert float(np.max(np.abs(lbf_p - lbf_ref))) < 1e-10


def test_v2g_noisy_or_close_rival_long_gene_and_zero_permutation_drift():
    """Noisy-OR + log-length V2G beats close 25 kb bystander promoter on long intronic/3'UTR genes (fails on v0.17.1) with 0.0 perm drift."""
    rg = np.random.default_rng(18003)
    pos = np.sort(rg.uniform(0.0, 5e5, size=30))
    # Intronic causal SNP at 240 kb inside 260 kb gene G0 [0, 260 kb], with a close bystander promoter G1 at 265 kb (25 kb away!)
    pos[12] = 2.40e5
    pip_v = np.zeros(30); pip_v[12] = 0.90; pip_v[13] = 0.08
    class _FM: pass
    fm = _FM(); fm.pip = pip_v; fm.credible_sets = [{"indices": [12, 13], "component": 0}]
    fm.alpha = np.zeros((1, 30)); fm.alpha[0, [12, 13]] = [0.92, 0.08]
    genes = pd.DataFrame([
        {"gene_id": "G0", "gene_name": "LONG_INTRONIC", "tss": 0.0, "start": 0.0, "end": 2.60e5},
        {"gene_id": "G1", "gene_name": "CLOSE_BYSTANDER", "tss": 2.65e5, "start": 2.65e5, "end": 2.85e5},
    ])
    r0 = apsidal.link_genes(fm, pos, genes)
    assert r0["gene_scores"][0]["gene_name"] == "LONG_INTRONIC"
    pm = rg.permutation(30)
    fmp = _FM(); fmp.pip = pip_v[pm]
    fmp.credible_sets = [{"indices": [int(np.where(pm == 12)[0][0]), int(np.where(pm == 13)[0][0])], "component": 0}]
    fmp.alpha = fm.alpha[:, pm]
    r1 = apsidal.link_genes(fmp, pos[pm], genes)
    m0 = {x["gene_id"]: x["posterior"] for x in r0["gene_scores"]}
    m1 = {x["gene_id"]: x["posterior"] for x in r1["gene_scores"]}
    assert max(abs(m0[k] - m1[k]) for k in m0) == 0.0


def test_pbx_multi_cell_type_sequence_anti_pseudoreplication_and_fast_barcodes(tmp_path):
    """Sequence cell_type=['T_cell','B_cell'] with donor_col=None must still trigger anti-pseudoreplication guard; bulk barcodes hoist O(n)."""
    rg = np.random.default_rng(18040)
    n_donors, c_per = 12, 4
    n_cells = n_donors * c_per
    donors = [f"D_{i}" for i in range(n_donors) for _ in range(c_per)]
    cts = ["T_cell" if (i % 2 == 0) else "B_cell" for i in range(n_cells)]
    p_mc = tmp_path / "multi_ct.pbx"
    write_pbx_v1(
        p_mc,
        rg.poisson(2.0, size=(n_cells, 4)).astype(np.float32),
        gene_ids=["G0", "G1", "G2", "G3"],
        gene_names=["G0", "G1", "G2", "G3"],
        barcodes=[f"C{i}" for i in range(n_cells)],
        cell_columns={"donor": donors, "cell_type": cts},
    )
    X_c = rg.normal(size=(n_cells, 6))
    with pytest.raises(ValueError, match="repeated cells per donor"):
        apsidal.pbx_to_eqtl_z(X_c, p_mc, gene="G0", cell_type_col="cell_type", cell_type=["T_cell", "B_cell"])
    with pytest.raises(ValueError, match="repeated cells per donor"):
        apsidal.finemap_qtl(X_c, p_mc, gene="G0", cell_type_col="cell_type", cell_type=["T_cell", "B_cell"], seed=1)

    # Also verify donor_col=None bulk path calls reader.barcodes() only once (O(n), not O(n^2)!)
    p_bulk = tmp_path / "bulk_bcs.pbx"
    n_b = 40
    write_pbx_v1(
        p_bulk,
        rg.poisson(3.0, size=(n_b, 3)).astype(np.float32),
        gene_ids=["G0", "G1", "G2"],
        gene_names=["G0", "G1", "G2"],
        barcodes=[f"S{i}" for i in range(n_b)],
        cell_columns={"donor": [f"S{i}" for i in range(n_b)]},
    )
    calls = {"n": 0}
    orig_bc = PbxReader.barcodes
    def _counted_bc(self):
        calls["n"] += 1
        return orig_bc(self)
    PbxReader.barcodes = _counted_bc
    try:
        out_b = apsidal.read_pbx_expression(p_bulk, gene="G0", donor_col=None)
        y_b, sids = out_b["y"], out_b["donors"]
    finally:
        PbxReader.barcodes = orig_bc
    assert len(y_b) == n_b and len(sids) == n_b
    assert calls["n"] <= 2, f"O(n^2) barcodes regression: reader.barcodes() called {calls['n']} times for {n_b} cells!"


def test_pbx_fuzz_polishes_and_insample_reference_ld_suspected(tmp_path):
    """Verify fuzzed PBX schema errors raise PbxError, pbx_to_eqtl_z checks finite X/cov, and reference_ld_suspected flag."""
    co = zlib.compressobj(6, zlib.DEFLATED, -15)
    bomb = co.compress(b"A" * 4096) + co.flush()
    with pytest.raises(PbxError, match="exceeds"):
        _decompress(bomb, CODEC_DEFLATE, 16)

    small_d = base64.b64encode(np.array([0.0, 1.0], dtype="<f4").tobytes()).decode("ascii")
    dir_raw = json.dumps({"meta": {}, "blocks": [], "counts": {"dictionary": small_d, "cells": "not-a-dict", "genes": {"start": "bad", "offset": [], "size": [], "raw": [], "values": [], "crc": [], "index_width": 2, "codec": 1}}}).encode("utf-8")
    co2 = zlib.compressobj(6, zlib.DEFLATED, -15)
    dir_pk = co2.compress(dir_raw) + co2.flush()
    f_len = HEADER_LENGTH + len(dir_pk)
    hdr_wo = HEADER.pack(MAGIC, VERSION, HEADER_LENGTH, 0, 2, 2, HEADER_LENGTH, len(dir_pk), len(dir_raw), zlib.crc32(dir_pk) & 0xFFFFFFFF, f_len, f_len, f_len, 0)[:-4]
    p_fz = tmp_path / "fuzzed_schema.pbx"
    p_fz.write_bytes(hdr_wo + struct.pack("<I", zlib.crc32(hdr_wo) & 0xFFFFFFFF) + dir_pk)
    with PbxReader(p_fz) as r:
        with pytest.raises(PbxError):
            r.read_counts_csr()

    rg = np.random.default_rng(18004)
    p_ok = tmp_path / "ok.pbx"
    write_pbx_v1(
        p_ok,
        rg.poisson(2.0, size=(12, 3)).astype(np.float32),
        gene_ids=["G0", "G1", "G2"],
        gene_names=["G0", "G1", "G2"],
        barcodes=[f"C{i}" for i in range(12)],
        cell_columns={"donor": [f"D{i // 2}" for i in range(12)], "batch": ["B0", "B0", "B1", "B1", "B2", "B2", "B2", "B2", "B3", "B3", "B3", "B3"]},
    )
    X_bad = rg.normal(size=(4, 5)); X_bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        apsidal.pbx_to_eqtl_z(X_bad, p_ok, gene="G0", donor_col="donor", sample_ids=["D2", "D3", "D4", "D5"])
    X_ok = rg.normal(size=(4, 5))
    with pytest.raises(ValueError, match="rows"):
        apsidal.pbx_to_eqtl_z(X_ok, p_ok, gene="G0", donor_col="donor", sample_ids=["D2", "D3", "D4", "D5"], covariates=np.ones((3, 1)))
    cov_n = apsidal.read_pbx_expression(p_ok, gene="G0", donor_col="donor", donors=["D2", "D3", "D4", "D5"], covariate_cols=["batch"])["covariate_names"]
    assert cov_n == ["batch=B3"]

    p_i = 40
    R_i = 0.7 ** np.abs(np.subtract.outer(np.arange(p_i), np.arange(p_i)))
    L_i = np.linalg.cholesky(R_i)
    z_ok = 6.0 * R_i[:, 15] + L_i @ rg.standard_normal(p_i)
    res_ok = apsidal.finemap_insample(z_ok, R_i, seed=1)
    assert res_ok.diagnostics["reference_ld_suspected"] is False
    z_inf = 3.0 * (L_i @ rg.standard_normal(p_i))
    res_inf = apsidal.finemap_insample(z_inf, R_i, seed=1)
    assert res_inf.diagnostics["reference_ld_suspected"] is True
