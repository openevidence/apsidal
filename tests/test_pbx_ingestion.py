"""Self-contained offline pytest suite for APSIDAL PBX v1 (.pbx) ingestion & cis-eQTL integration."""
from __future__ import annotations

import json
import numpy as np
import apsidal
import pytest

from apsidal._pbx import PbxError, PbxReader, is_pbx_source, pbx_summary, read_pbx_expression, write_pbx_v1
from apsidal._cli import main as cli_main


def test_synthetic_pbx_roundtrip_and_finemap_qtl_e2e(tmp_path):
    rng = np.random.default_rng(2026171)
    n_donors, cells_per_donor, p_snps, n_genes = 160, 4, 60, 12
    n_cells = n_donors * cells_per_donor

    R = 0.80 ** np.abs(np.subtract.outer(np.arange(p_snps), np.arange(p_snps)))
    X = rng.standard_normal((n_donors, p_snps)) @ np.linalg.cholesky(R).T
    donor_ids = [f"DONOR_{i:03d}" for i in range(n_donors)]
    batch_d = np.array(["B1" if i % 3 == 0 else ("B2" if i % 3 == 1 else "B3") for i in range(n_donors)])
    age_d = rng.normal(50.0, 10.0, size=n_donors)
    batch_eff = np.where(batch_d == "B1", 0.0, np.where(batch_d == "B2", 0.8, -0.6))
    # True donor-level cis-eQTL expression for GENE_TARGET (index 5) driven by SNPs 14 and 42!
    eta_d = 4.0 + 0.55 * X[:, 14] - 0.50 * X[:, 42] + 0.04 * (age_d - 50.0) + batch_eff + rng.normal(0, 0.35, n_donors)

    # Expand to cells: 3 T_cell + 1 B_cell per donor (only T_cell carries the cis-eQTL!)
    cell_donor, cell_type, cell_batch, cell_age = [], [], [], []
    counts = np.zeros((n_cells, n_genes), dtype=np.float32)
    for d in range(n_donors):
        for c in range(cells_per_donor):
            ci = d * cells_per_donor + c
            cell_donor.append(donor_ids[d])
            ct = "T_cell" if c < 3 else "B_cell"
            cell_type.append(ct)
            cell_batch.append(batch_d[d])
            cell_age.append(float(age_d[d]))
            # Background genes give realistic total_counts (~1000/cell)
            counts[ci, :] = rng.poisson(80.0, size=n_genes).astype(np.float32)
            mu_target = float(np.exp(np.clip(eta_d[d], 0.5, 7.0))) if ct == "T_cell" else 30.0
            counts[ci, 5] = float(rng.poisson(mu_target))

    gnames = [f"GENE_{g}" if g != 5 else "APOE" for g in range(n_genes)]
    gids = [f"ENSG00000{100000 + g}.3" for g in range(n_genes)]
    pbx_path = write_pbx_v1(
        tmp_path / "eqtl_cohort.pbx", counts,
        gene_names=gnames, gene_ids=gids,
        cell_columns={"donor": cell_donor, "cell_type": cell_type, "batch": cell_batch, "age": np.array(cell_age, dtype=np.float32)},
        meta={"modality": "rna", "species": "homo_sapiens", "matrix": "molecule counts"},
    )
    assert is_pbx_source(pbx_path)
    info = pbx_summary(pbx_path)
    assert info["n_cells"] == n_cells and info["n_genes"] == n_genes and info["nnz"] == int(np.count_nonzero(counts))

    # 1. Exact bit-for-bit gene shard vs full CSR parity & Ensembl version-stripped lookup!
    with PbxReader(pbx_path) as r:
        g5_shard = r.read_gene_counts("APOE")
        g5_id = r.read_gene_counts("ENSG00000100005")
        csr_full = r.read_counts_csr(force_gene_fallback=True)
        np.testing.assert_array_equal(g5_shard, g5_id)
        np.testing.assert_allclose(g5_shard, counts[:, 5].astype(np.float64), atol=0.0, rtol=0.0)
        np.testing.assert_allclose(csr_full[:, 5].toarray().ravel(), counts[:, 5], atol=0.0, rtol=0.0)

    # 2. End-to-end finemap_qtl directly from .pbx with T_cell subsetting, donor alignment, & numeric+categorical covariates!
    perm_d = rng.permutation(n_donors)
    donors_shuf = [donor_ids[i] for i in perm_d]
    X_shuf = X[perm_d]
    res = apsidal.finemap_qtl(
        X_shuf, pbx_path, gene="APOE", donor_col="donor", donors=donors_shuf,
        cell_type_col="cell_type", cell_type="T_cell",
        covariate_cols=["age", "batch"], rank_int=True, seed=7,
    )
    assert res.diagnostics["pbx"]["gene_name"] == "APOE"
    assert res.diagnostics["pbx"]["covariate_names"] == ["age", "batch=B2", "batch=B3"]
    assert len(res.credible_sets) == 2
    cs_union = set().union(*(cs["indices"] for cs in res.credible_sets))
    assert 14 in cs_union and 42 in cs_union

    # 3. Exact 0.000e+00 cell-row & donor-order permutation invariance!
    cell_perm = rng.permutation(n_cells)
    pbx_perm = write_pbx_v1(
        tmp_path / "eqtl_cohort_perm.pbx", counts[cell_perm],
        gene_names=gnames, gene_ids=gids,
        cell_columns={
            "donor": [cell_donor[i] for i in cell_perm],
            "cell_type": [cell_type[i] for i in cell_perm],
            "batch": [cell_batch[i] for i in cell_perm],
            "age": np.array([cell_age[i] for i in cell_perm], dtype=np.float32),
        },
    )
    res_p = apsidal.finemap_qtl(
        X, pbx_perm, gene="ENSG00000100005.3", donor_col="donor", donors=donor_ids,
        cell_type_col="cell_type", cell_type="T_cell",
        covariate_cols=["age", "batch"], rank_int=True, seed=7,
    )
    assert float(np.max(np.abs(res.pip - res_p.pip))) == 0.0

    # 4. CLI pbx-info & finemap-qtl end-to-end!
    geno_p = tmp_path / "X.npy"; np.save(geno_p, X)
    don_p = tmp_path / "donors.txt"; don_p.write_text("\n".join(donor_ids) + "\n")
    out_p = tmp_path / "qtl_out.json"
    assert cli_main(["pbx-info", str(pbx_path)]) == 0
    assert cli_main([
        "finemap-qtl", "--genotypes", str(geno_p), "--pbx", str(pbx_path), "--gene", "APOE",
        "--donor-col", "donor", "--donors-file", str(don_p),
        "--cell-type-col", "cell_type", "--cell-type", "T_cell",
        "--covariate-cols", "age,batch", "--rank-int", "--seed", "7", "--out", str(out_p),
    ]) == 0
    j_out = json.loads(out_p.read_text())
    assert j_out["n_credible_sets"] == 2 and j_out["gene_name"] == "APOE"


def test_pbx_corrupt_crc_truncation_and_missing_errors(tmp_path):
    counts = np.array([[1.0, 0.0, 3.5], [0.0, 2.0, 0.0], [5.0, 1.0, 0.0]], dtype=np.float32)
    p = write_pbx_v1(tmp_path / "ok.pbx", counts, gene_names=["G0", "G1", "G2"])
    raw = bytearray(p.read_bytes())

    # Corrupt header CRC
    bad_h = bytearray(raw); bad_h[12] ^= 0x01
    ph = tmp_path / "bad_hdr.pbx"; ph.write_bytes(bad_h)
    with pytest.raises(PbxError, match="header CRC"):
        PbxReader(ph)

    # Corrupt directory byte
    bad_d = bytearray(raw); bad_d[70] ^= 0xFF
    pd_p = tmp_path / "bad_dir.pbx"; pd_p.write_bytes(bad_d)
    with pytest.raises(PbxError, match="directory CRC"):
        PbxReader(pd_p)

    # Truncated file
    pt = tmp_path / "trunc.pbx"; pt.write_bytes(raw[:-4])
    with pytest.raises(PbxError, match="Truncated"):
        PbxReader(pt)

    # Missing gene & missing donor
    with pytest.raises(KeyError, match="NO_SUCH_GENE"):
        read_pbx_expression(p, gene="NO_SUCH_GENE")
    with pytest.raises(ValueError, match="Requested barcode"):
        read_pbx_expression(p, gene="G0", donors=["MISSING_CELL"])


def test_pbx_eqtl_gwas_coloc_shared_distinct_and_null(tmp_path):
    rng = np.random.default_rng(7717)
    n_donors, p_snps = 220, 50
    R = 0.75 ** np.abs(np.subtract.outer(np.arange(p_snps), np.arange(p_snps)))
    L = np.linalg.cholesky(R)
    X = rng.standard_normal((n_donors, p_snps)) @ L.T
    donor_ids = [f"D{i:03d}" for i in range(n_donors)]

    # 2 cells per donor -> 440 cells; gene 0 driven by SNP 12 (shared with GWAS), gene 1 null!
    eta0 = 4.2 + 0.65 * X[:, 12] + rng.normal(0.0, 0.3, n_donors)
    counts = np.zeros((2 * n_donors, 4), dtype=np.float32)
    cell_donors = []
    for d in range(n_donors):
        for c in range(2):
            ci = 2 * d + c
            cell_donors.append(donor_ids[d])
            counts[ci, 1] = float(rng.poisson(60.0)); counts[ci, 2:] = rng.poisson(5000.0, size=2).astype(np.float32)
            counts[ci, 0] = float(rng.poisson(float(np.exp(np.clip(eta0[d], 0.5, 7.0)))))
    pbx_path = write_pbx_v1(
        tmp_path / "coloc_eqtl.pbx", counts,
        gene_names=["SORT1", "NULL_GENE", "BG1", "BG2"],
        cell_columns={"donor": cell_donors},
    )

    z_gwas_shared = 9.0 * R[:, 12] + L @ rng.standard_normal(p_snps)
    z_gwas_distinct = 9.0 * R[:, 38] + L @ rng.standard_normal(p_snps)

    c_shared = apsidal.coloc(
        z_gwas_shared, pbx_path, R, X2=X, gene2="SORT1", donor_col2="donor", donors2=donor_ids,
        rank_int2=True, n1=20000, seed=1,
    )
    c_distinct = apsidal.coloc(
        z_gwas_distinct, pbx_path, R, X2=X, gene2="SORT1", donor_col2="donor", donors2=donor_ids,
        rank_int2=True, n1=20000, seed=1,
    )
    c_null = apsidal.coloc(
        z_gwas_shared, pbx_path, R, X2=X, gene2="NULL_GENE", donor_col2="donor", donors2=donor_ids,
        rank_int2=True, n1=20000, seed=1,
    )
    assert c_shared.diagnostics["pbx"]["gene_name"] == "SORT1"
    assert c_shared.pp_h4 > 0.90, f"Expected shared H4 > 0.90, got {c_shared.pp_h4}"
    assert c_distinct.pp_h3 > 0.85 and c_distinct.pp_h4 < 0.10, f"Expected distinct H3, got H3={c_distinct.pp_h3}, H4={c_distinct.pp_h4}"
    assert c_null.pp_h4 < 0.05, f"Expected null H4 < 0.05, got {c_null.pp_h4}"


def test_pbx_http_range_url_matches_local_bit_exact(tmp_path):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading

    rng = np.random.default_rng(9091)
    n_donors, p_snps, n_genes = 120, 40, 2000  # > 256 KiB so gene shard read genuinely hits secondary HTTP Range!
    R = 0.75 ** np.abs(np.subtract.outer(np.arange(p_snps), np.arange(p_snps)))
    X = rng.standard_normal((n_donors, p_snps)) @ np.linalg.cholesky(R).T
    donor_ids = [f"HD{i:03d}" for i in range(n_donors)]

    # 3 cells/donor = 360 cells x 800 genes -> dense enough to exceed FRONT_READ (256 KiB)
    counts = rng.poisson(2.5, size=(3 * n_donors, n_genes)).astype(np.float32)
    eta = 3.8 + 0.6 * X[:, 17] + rng.normal(0.0, 0.3, n_donors)
    cell_donors = []
    for d in range(n_donors):
        for c in range(3):
            ci = 3 * d + c
            cell_donors.append(donor_ids[d])
            counts[ci, n_genes - 5] = float(rng.poisson(float(np.exp(np.clip(eta[d], 0.5, 6.5)))))
    gnames = [f"HG_{g:04d}" if g != n_genes - 5 else "HTTP_TARGET" for g in range(n_genes)]
    pbx_path = write_pbx_v1(
        tmp_path / "remote_eqtl.pbx", counts,
        gene_names=gnames, cell_columns={"donor": cell_donors},
        meta={"modality": "rna", "source": "http-range-test"},
    )
    payload = pbx_path.read_bytes()
    assert len(payload) > 256 * 1024, f"Expected >256 KiB test .pbx to exercise multi-Range fetches, got {len(payload)} B"
    range_requests: list[tuple[int, int]] = []

    class _RangeHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            rng_hdr = self.headers.get("Range")
            if rng_hdr and rng_hdr.startswith("bytes="):
                lo_s, hi_s = rng_hdr[6:].split("-", 1)
                lo = int(lo_s)
                hi = min(len(payload) - 1, int(hi_s)) if hi_s else len(payload) - 1
                chunk = payload[lo : hi + 1]
                range_requests.append((lo, hi))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(payload)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        def log_message(self, format, *args):
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{port}/remote_eqtl.pbx"
        url_upper = f"HTTP://127.0.0.1:{port}/remote_eqtl.pbx"
        assert is_pbx_source(url) and is_pbx_source(url_upper)
        assert pbx_summary(url_upper)["nnz"] == pbx_summary(pbx_path)["nnz"]
        info_loc = pbx_summary(pbx_path)
        info_url = pbx_summary(url)
        assert info_loc["n_cells"] == info_url["n_cells"] and info_loc["n_genes"] == info_url["n_genes"] and info_loc["nnz"] == info_url["nnz"]

        ex_loc = read_pbx_expression(pbx_path, gene="HTTP_TARGET", donor_col="donor", donors=donor_ids, rank_int=True)
        ex_url = read_pbx_expression(url, gene="HTTP_TARGET", donor_col="donor", donors=donor_ids, rank_int=True)
        np.testing.assert_array_equal(ex_loc["y"], ex_url["y"])

        res_loc = apsidal.finemap_qtl(X, pbx_path, gene="HTTP_TARGET", donor_col="donor", donors=donor_ids, rank_int=True, seed=5)
        res_url = apsidal.finemap_qtl(X, url, gene="HTTP_TARGET", donor_col="donor", donors=donor_ids, rank_int=True, seed=5)
        assert float(np.max(np.abs(res_loc.pip - res_url.pip))) == 0.0
        assert len(res_url.credible_sets) == 1 and 17 in res_url.credible_sets[0]["indices"]
        assert any(lo > 0 for lo, _ in range_requests), f"Expected secondary HTTP Range request beyond front read, got {range_requests}"
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5.0)


def test_pbx_overflow_oob_and_http_short_eof_errors(tmp_path):
    import struct, threading, zlib
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    counts = np.array([[1.0, 0.0, 3.5], [0.0, 2.0, 0.0], [5.0, 1.0, 0.0]], dtype=np.float32)
    ok = write_pbx_v1(tmp_path / "ok.pbx", counts, gene_names=["G0", "G1", "G2"])
    raw = bytearray(ok.read_bytes())

    # (1a) Header uint32 overflow / OOB dir_offset > file_length (with recomputed valid header CRC!)
    bad_oob = bytearray(raw)
    struct.pack_into("<II", bad_oob, 28, 0xFFFFFF00, 0x00000200)
    struct.pack_into("<I", bad_oob, 60, zlib.crc32(bad_oob[:60]) & 0xFFFFFFFF)
    p_oob = tmp_path / "oob_hdr.pbx"; p_oob.write_bytes(bad_oob)
    with pytest.raises(PbxError, match="Invalid PBX header bounds"):
        PbxReader(p_oob)

    # (1b) Malformed block offset > file_length inside directory JSON (with valid CRCs!)
    with PbxReader(ok) as r:
        d_bad = dict(r.directory)
        d_bad["blocks"] = [dict(b) for b in d_bad["blocks"]]
        d_bad["blocks"][0]["offset"] = 10**9
    raw_dir = json.dumps(d_bad, separators=(",", ":")).encode("utf-8")
    co = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
    pk_dir = co.compress(raw_dir) + co.flush()
    data_off = ((64 + len(pk_dir) + 7) // 8) * 8
    file_len = data_off + 64
    hdr_wo = struct.pack(
        "<8sHHIQIIIIIIQI", b"PBX1\x00\x00\x00\x00", 1, 64, 0, 3, 3,
        64, len(pk_dir), len(raw_dir), zlib.crc32(pk_dir) & 0xFFFFFFFF,
        data_off, file_len, data_off,
    )
    p_blk = tmp_path / "oob_blk.pbx"
    p_blk.write_bytes(hdr_wo + struct.pack("<I", zlib.crc32(hdr_wo) & 0xFFFFFFFF) + pk_dir + b"\x00" * (data_off - 64 - len(pk_dir)) + b"\x00" * 64)
    with PbxReader(p_blk) as r:
        with pytest.raises(PbxError, match="out of file_length"):
            r.barcodes()

    # (3) HTTP short-EOF (server returns truncated 206 Range bytes) -> clean PbxError!
    class _ShortHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            short = bytes(raw[:16])
            self.send_response(206)
            self.send_header("Content-Length", str(len(short)))
            self.end_headers()
            self.wfile.write(short)
        def log_message(self, format, *args):
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _ShortHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with pytest.raises(PbxError):
            PbxReader(f"HTTP://127.0.0.1:{srv.server_address[1]}/short.pbx")
    finally:
        srv.shutdown(); srv.server_close(); th.join(timeout=5.0)


def test_pbx_proteomics_missing_nan_and_sliced_cell_alignment(tmp_path):
    # (4) Proteomics missing == NaN preservation (never silently turned into 0.0!)
    prot_mat = np.array([
        [100.0, 0.0, 50.0],
        [0.0, 200.0, 60.0],
        [0.0, 0.0, 70.0],
        [400.0, 800.0, 0.0],
    ], dtype=np.float32)
    p_prot = write_pbx_v1(
        tmp_path / "prot.pbx", prot_mat,
        gene_names=["P1", "P2", "P3"],
        barcodes=["C0", "C1", "C2", "C3"],
        cell_columns={
            "donor": ["D1", "D1", "D2", "D2"],
            "cell_type": ["Macro", "Mono", "Macro", "Macro"],
            "n_umis": np.array([150.0, 260.0, 70.0, 1200.0], dtype=np.float32),
            "batch": ["B1", "B1", "B2", "B2"],
        },
        meta={"modality": "proteomics", "matrix": "protein intensity"},
    )
    with PbxReader(p_prot) as r:
        assert r.is_proteomics
        v_p1 = r.read_gene_counts("P1")
        assert np.isnan(v_p1[1]) and np.isnan(v_p1[2])
        assert v_p1[0] == 100.0 and v_p1[3] == 400.0
        # Explicit missing_as_nan=False still returns 0.0 when requested
        v_p1_z = r.read_gene_counts("P1", missing_as_nan=False)
        assert v_p1_z[1] == 0.0 and v_p1_z[2] == 0.0

    # Donor-level proteomics mean ignores NaNs instead of averaging missing as 0.0!
    ex_prot = read_pbx_expression(p_prot, gene="P1", donor_col="donor", aggregate="mean")
    assert ex_prot["donors"] == ["D1", "D2"]
    assert ex_prot["y"][0] == pytest.approx(100.0) and ex_prot["y"][1] == pytest.approx(400.0)
    # Donor with ALL-missing cells for P2 stays NaN (D1 has 200.0 in C1; subsetting Macro leaves D1 all-missing!)
    ex_prot_sub = read_pbx_expression(p_prot, gene="P2", donor_col="donor", cell_type_col="cell_type", cell_type="Macro", aggregate="mean")
    assert np.isnan(ex_prot_sub["y"][0]) and ex_prot_sub["y"][1] == pytest.approx(800.0)

    # (5) Sliced n_umis / barcodes / cell/* alignment when subsetting cell_type="Macro"!
    ex_cells = read_pbx_expression(
        p_prot, gene="P3", cell_type_col="cell_type", cell_type="Macro",
        covariate_cols=["n_umis", "batch"], aggregate="mean",
    )
    assert ex_cells["barcodes"] == ["C0", "C2", "C3"]
    assert ex_cells["donors"] == ["C0", "C2", "C3"]
    np.testing.assert_allclose(ex_cells["n_umis"], [150.0, 70.0, 1200.0])
    np.testing.assert_allclose(ex_cells["covariates"][:, 0], [150.0, 70.0, 1200.0])
    np.testing.assert_allclose(ex_cells["covariates"][:, 1], [0.0, 1.0, 1.0])
    assert ex_cells["y"][0] == 50.0 and ex_cells["y"][1] == 70.0 and np.isnan(ex_cells["y"][2])


def test_pbx_contract_held_back_blocks_stripped_name_lookup_and_fractional_em_counts(tmp_path):
    """Verify frozen seq=639 PBX v1 contract: 7 legacy blocks hidden, name/ID-only gene lookup, fractional EM counts exact."""
    frac_counts = np.array([
        [1.375, 0.625, 12.875],
        [0.125, 4.5, 0.0],
        [3.25, 0.0, 7.625],
    ], dtype=np.float32)
    held_cols = {
        "pseudotime": np.array([0.1, 0.5, 0.9], dtype=np.float32),
        "flow": np.array([1.0, 2.0, 3.0], dtype=np.float32),
        "branch": ["A", "B", "A"],
        "fates": np.array([0.2, 0.8, 0.5], dtype=np.float32),
        "fate_entropy": np.array([0.3, 0.4, 0.5], dtype=np.float32),
        "cyclic_phase": np.array([0.0, 1.5, 3.0], dtype=np.float32),
        "growth_rate": np.array([1.1, 1.2, 1.3], dtype=np.float32),
        "donor": ["D0", "D1", "D2"],
    }
    p = write_pbx_v1(
        tmp_path / "legacy_frac.pbx", frac_counts,
        gene_names=["EM_G0", "EM_G1", "EM_G2"],
        gene_ids=["ENSG00000000001.1", "ENSG00000000002.1", "ENSG00000000003.1"],
        cell_columns=held_cols,
        meta={"modality": "rna", "matrix": "molecule counts", "flow": {"bad": True}},
    )
    info = pbx_summary(p)
    for bad_col in ("pseudotime", "flow", "branch", "fates", "fate_entropy", "cyclic_phase", "growth_rate"):
        assert bad_col not in info["cell_columns"]
    assert "flow" not in info["meta"]
    assert "donor" in info["cell_columns"]

    with PbxReader(p) as r:
        for bad_col in ("pseudotime", "flow", "branch", "fates", "fate_entropy", "cyclic_phase", "growth_rate"):
            assert bad_col not in r.cell_columns
            with pytest.raises(KeyError):
                r.cell_column(bad_col)
        # Exact bit-for-bit fractional EM counts (NEVER floor/astype(int)!)
        np.testing.assert_array_equal(r.read_gene_counts("EM_G0"), np.array([1.375, 0.125, 3.25], dtype=np.float64))
        np.testing.assert_array_equal(r.read_gene_counts("ENSG00000000003"), np.array([12.875, 0.0, 7.625], dtype=np.float64))

    # read_pbx_expression must match strictly by name/ID (never bare column index!) and preserve fractional EM sums!
    ex_sum = read_pbx_expression(p, gene="EM_G0", donor_col="donor", aggregate="sum")
    np.testing.assert_array_equal(ex_sum["y"], np.array([1.375, 0.125, 3.25], dtype=np.float64))
    with pytest.raises(TypeError, match="never a column index"):
        read_pbx_expression(p, gene=0, donor_col="donor")  # type: ignore[arg-type]


def test_pbx_cell_mask_boolean_index_packed_bits_and_coordinates_summary(tmp_path):
    """Verify pbx-manifest/v1 cell_mask (bool, int indices, packed bits + kept dict) & meta['coordinates'] in pbx_summary."""
    mat = np.array([
        [10.0, 1.0],
        [20.0, 1.0],
        [0.0, 0.0],
        [40.0, 1.0],
        [60.0, 1.0],
        [0.0, 0.0],
    ], dtype=np.float32)
    p = write_pbx_v1(
        tmp_path / "masked_slide.pbx", mat,
        gene_names=["TARGET", "BG"],
        barcodes=[f"BC{i}" for i in range(6)],
        cell_columns={
            "donor": ["D0", "D0", "D0", "D1", "D1", "D1"],
            "n_umis": np.array([11.0, 21.0, 0.0, 41.0, 61.0, 0.0], dtype=np.float32),
            "age": np.array([30.0, 30.0, 999.0, 50.0, 50.0, 999.0], dtype=np.float32),
        },
        meta={"modality": "spatial", "coordinates": {"x": "right", "y": "down", "unit": "um"}},
    )
    info = pbx_summary(p)
    assert info["coordinates"] == {"x": "right", "y": "down", "unit": "um"}

    bool_mask = np.array([True, True, False, True, True, False], dtype=bool)
    idx_mask = [0, 1, 3, 4]
    packed_bytes = np.packbits(bool_mask.astype(np.uint8), bitorder="big").tobytes()
    mask_file = tmp_path / "passed.bin"
    mask_file.write_bytes(b"\x00\x00" + packed_bytes)
    manifest_mask = {"uri": str(mask_file), "offset": 2, "kept": 4}

    ex_all = read_pbx_expression(p, gene="TARGET", donor_col="donor", covariate_cols=["age"], aggregate="mean")
    assert ex_all["y"][0] == pytest.approx(10.0) and ex_all["covariates"][0, 0] > 100.0

    for m in (bool_mask, idx_mask, packed_bytes, manifest_mask):
        ex_m = read_pbx_expression(p, gene="TARGET", donor_col="donor", cell_mask=m, covariate_cols=["age"], aggregate="mean")
        np.testing.assert_allclose(ex_m["y"], [15.0, 50.0])
        np.testing.assert_allclose(ex_m["covariates"][:, 0], [30.0, 50.0])
        np.testing.assert_array_equal(ex_m["n_cells_per_sample"], [2, 2])
        np.testing.assert_allclose(ex_m["n_umis"], [32.0, 102.0])

    with pytest.raises(PbxError, match="kept count"):
        read_pbx_expression(p, gene="TARGET", cell_mask={"uri": str(mask_file), "offset": 2, "kept": 3})


def test_pbx_hostile_shape_overflow_and_unprefixed_legacy_blocks_stripped(tmp_path):
    from apsidal._pbx import _decode_array
    with pytest.raises(PbxError, match="product"):
        _decode_array(b"\x00" * 16, {"name": "bad", "dtype": "f32", "at": 0, "bytes": 16, "shape": [0x80000005, 2]})
    with pytest.raises(PbxError, match="negative"):
        _decode_array(b"\x00" * 16, {"name": "neg", "dtype": "f32", "at": 0, "bytes": 16, "shape": [-1, 4]})

    mat = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    p = write_pbx_v1(
        tmp_path / "strip_tools.pbx", mat, gene_names=["G0", "G1"],
        meta={"modality": "rna", "pseudotime": [0.1, 0.2], "growth_rate": [1.0, 1.0], "tools": {"apsidal": "0.18.0", "rheon": "0.1.0"}},
    )
    info = pbx_summary(p)
    assert "pseudotime" not in info["meta"] and "growth_rate" not in info["meta"]
    assert "rheon" not in info["meta"]["tools"] and info["meta"]["tools"]["apsidal"] == "0.18.0"


def test_pbx_hostile_headers_shards_codecs_and_categories_raise_pbx_error(tmp_path):
    """All malformed/hostile PBX headers, shard starts, corrupt codecs, and OOB categories raise PbxError cleanly."""
    import base64, json, struct, zlib
    from apsidal._pbx import CODEC_DEFLATE, HEADER, HEADER_LENGTH, MAGIC, VERSION, _decompress

    def _pack_custom(header_fields, dir_obj):
        dir_raw = json.dumps(dir_obj).encode("utf-8")
        co = zlib.compressobj(6, zlib.DEFLATED, -15)
        dir_pk = co.compress(dir_raw) + co.flush()
        dir_crc = zlib.crc32(dir_pk) & 0xFFFFFFFF
        f_len = HEADER_LENGTH + len(dir_pk)
        hdr_wo_crc = HEADER.pack(
            MAGIC, header_fields.get("ver", VERSION), header_fields.get("hlen", HEADER_LENGTH), 0,
            header_fields.get("nc", 3), header_fields.get("ng", 3),
            HEADER_LENGTH, len(dir_pk), len(dir_raw), dir_crc,
            f_len, f_len, f_len, 0,
        )[:-4]
        hcrc = zlib.crc32(hdr_wo_crc) & 0xFFFFFFFF
        return hdr_wo_crc + struct.pack("<I", hcrc) + dir_pk

    # 1. Hostile n_cells = (1<<63)+5 and 0x80000005 -> PbxError on open!
    for bad_nc in ((1 << 63) + 5, 0x80000005):
        p_bad = tmp_path / f"bad_nc_{bad_nc}.pbx"
        p_bad.write_bytes(_pack_custom({"nc": bad_nc, "ng": 3}, {"meta": {}, "blocks": []}))
        with pytest.raises(PbxError, match="dimensions"):
            PbxReader(p_bad)

    # 2. header_length != 64 -> PbxError!
    p_hl = tmp_path / "bad_hlen.pbx"
    p_hl.write_bytes(_pack_custom({"hlen": 128}, {"meta": {}, "blocks": []}))
    with pytest.raises(PbxError, match="header_length"):
        PbxReader(p_hl)

    # 3. Oversized counts.dictionary (>256 float32s) -> PbxError!
    p_dict = tmp_path / "bad_dict.pbx"
    big_d = base64.b64encode(np.zeros(300, dtype="<f4").tobytes()).decode("ascii")
    p_dict.write_bytes(_pack_custom({}, {"meta": {}, "blocks": [], "counts": {"dictionary": big_d}}))
    with pytest.raises(PbxError, match="dictionary"):
        PbxReader(p_dict)

    # 4. Corrupt deflate bytes & negative raw_size -> PbxError (never raw zlib.error / ValueError / MemoryError)!
    with pytest.raises(PbxError):
        _decompress(b"\xff\xff\xff\xff", CODEC_DEFLATE, 32)
    with pytest.raises(PbxError):
        _decompress(b"", CODEC_DEFLATE, -5)

    # 5. Truncated/oversized/unsorted shard starts & missing counts["genes"] -> PbxError (zero uninitialized memory)!
    small_d = base64.b64encode(np.array([0.0, 1.0], dtype="<f4").tobytes()).decode("ascii")
    for name, c_obj in (
        ("trunc_g", {"dictionary": small_d, "genes": {"start": [0, 1], "offset": [0], "size": [0], "raw": [0], "values": [0], "crc": [0], "index_width": 2, "codec": 1}}),
        ("over_g",  {"dictionary": small_d, "genes": {"start": [0, 5], "offset": [0], "size": [0], "raw": [0], "values": [0], "crc": [0], "index_width": 2, "codec": 1}}),
        ("unsort_g", {"dictionary": small_d, "genes": {"start": [0, 2, 1, 3], "offset": [0, 0, 0], "size": [0, 0, 0], "raw": [0, 0, 0], "values": [0, 0, 0], "crc": [0, 0, 0], "index_width": 2, "codec": 1}}),
        ("no_genes", {"dictionary": small_d}),
    ):
        p_sh = tmp_path / f"sh_{name}.pbx"
        p_sh.write_bytes(_pack_custom({"nc": 3, "ng": 3}, {"meta": {}, "blocks": [], "counts": c_obj}))
        with PbxReader(p_sh) as r:
            with pytest.raises(PbxError):
                r.read_counts_csr(force_gene_fallback=True)
            if name == "unsort_g":
                with pytest.raises(PbxError):
                    r.read_gene_counts(1)

    # 6. OOB category code in cell_column() & negative cell_mask offset -> PbxError!
    p_cat = write_pbx_v1(tmp_path / "cat_ok.pbx", np.eye(3, dtype=np.float32), gene_names=["G0", "G1", "G2"], cell_columns={"grp": ["A", "B", "A"]})
    with PbxReader(p_cat) as r:
        r.blocks["cell/grp"]["categories"] = ["A"]  # code 1 is now OOB!
        with pytest.raises(PbxError, match="category code"):
            r.cell_column("grp")
        with pytest.raises(PbxError, match="offset"):
            r.resolve_cell_mask({"uri": str(p_cat), "offset": -4})


def test_pbx_eqtl_rank_int_donor_isolation_scale_invariance_and_proteomics_edge_cases(tmp_path):
    """Verify 0.0 ungenotyped-donor rank-INT isolation, X*1e-14 / X+1e12 scale invariance, all-NaN & negative proteomics."""
    rng = np.random.default_rng(20261229)
    n_sub, n_extra, p = 60, 60, 20
    donors_sub = [f"D{i:03d}" for i in range(n_sub)]
    donors_all = donors_sub + [f"EXTRA{i:03d}" for i in range(n_extra)]
    X_sub = rng.binomial(2, 0.35, size=(n_sub, p)).astype(np.float64)
    y_sub_true = 1.6 * X_sub[:, 5] + rng.normal(0.0, 0.7, size=n_sub)
    y_extra = rng.normal(5.0, 2.0, size=n_extra)

    def _mk_pbx(path, d_list, y_vals):
        cnt = np.zeros((len(d_list), 4), dtype=np.float32)
        cnt[:, 0] = np.clip(np.exp(y_vals) * 20.0, 1.0, 1e5).astype(np.float32)
        cnt[:, 1:] = 50.0
        return write_pbx_v1(path, cnt, gene_names=["G0", "BG1", "BG2", "BG3"], cell_columns={"donor": d_list})

    p_sub = _mk_pbx(tmp_path / "only_sub.pbx", donors_sub, y_sub_true)
    p_all = _mk_pbx(tmp_path / "with_extra.pbx", donors_all, np.concatenate([y_sub_true, y_extra]))

    # 1. Ungenotyped extra donors in .pbx cause LITERAL 0.0 drift in BOTH finemap_qtl & pbx_to_eqtl_z under rank_int=True!
    f_sub = apsidal.finemap_qtl(X_sub, p_sub, gene="G0", donor_col="donor", sample_ids=donors_sub, rank_int=True, seed=1)
    f_all = apsidal.finemap_qtl(X_sub, p_all, gene="G0", donor_col="donor", sample_ids=donors_sub, rank_int=True, seed=1)
    assert float(np.max(np.abs(f_sub.pip - f_all.pip))) == 0.0

    z_sub, _, _ = apsidal.pbx_to_eqtl_z(X_sub, p_sub, gene="G0", donor_col="donor", sample_ids=donors_sub, rank_int=True)
    z_all, _, _ = apsidal.pbx_to_eqtl_z(X_sub, p_all, gene="G0", donor_col="donor", sample_ids=donors_sub, rank_int=True)
    assert float(np.max(np.abs(z_sub - z_all))) == 0.0

    # 2. Scale & shift invariance of pbx_to_eqtl_z (X * 1e-14 and X + 1e12 match X cleanly!)
    z_tiny, _, _ = apsidal.pbx_to_eqtl_z(X_sub * 1e-14, p_sub, gene="G0", donor_col="donor", sample_ids=donors_sub, rank_int=True)
    z_shft, _, _ = apsidal.pbx_to_eqtl_z(X_sub + 1e12, p_sub, gene="G0", donor_col="donor", sample_ids=donors_sub, rank_int=True)
    assert float(np.max(np.abs(z_sub - z_tiny))) < 1e-10
    assert float(np.max(np.abs(z_sub - z_shft))) < 1e-2 and float(np.max(np.abs(z_tiny))) > 4.0

    # 3. Missing sample_ids -> ValueError (never KeyError!); all-NaN proteomics -> ValueError (zero RuntimeWarning under -W error)!
    with pytest.raises(ValueError, match="not present"):
        apsidal.pbx_to_eqtl_z(X_sub[:3], p_sub, gene="G0", donor_col="donor", sample_ids=["D000", "D001", "NOPE"])

    prot_mat = np.zeros((10, 2), dtype=np.float32)
    prot_mat[:, 1] = np.array([-2.5, -1.8, -3.1, -0.5, 0.2, -2.0, -1.5, -2.8, -1.1, -0.9], dtype=np.float32)
    p_prot = write_pbx_v1(
        tmp_path / "prot_neg.pbx", prot_mat, gene_names=["P_ALLNAN", "P_NEG"],
        cell_columns={"donor": [f"R{i}" for i in range(10)]}, meta={"modality": "proteomics"},
    )
    # Negative plex-centered MS intensities work cleanly under default aggregate="log1p_cpm"!
    ex_neg = read_pbx_expression(p_prot, gene="P_NEG", donor_col="donor")
    assert np.allclose(ex_neg["y"], prot_mat[:, 1], atol=1e-6)
    with pytest.raises(ValueError, match="Fewer than 2 finite"):
        apsidal.pbx_to_eqtl_z(rng.normal(size=(10, 4)), p_prot, gene="P_ALLNAN", donor_col="donor", sample_ids=[f"R{i}" for i in range(10)])


def test_pbx_qtl_and_coloc_require_sample_ids_with_donor_col_and_reject_cell_pseudoreplication(tmp_path):
    """Require sample_ids when donor_col is set and reject repeated-donor single-cell .pbx without donor_col."""
    rng = np.random.default_rng(18099)
    n_donors, cells_per = 12, 4
    n_cells = n_donors * cells_per
    donors = [f"D{i}" for i in range(n_donors)]
    cell_donors = [d for d in donors for _ in range(cells_per)]
    cnt = rng.poisson(5.0, size=(n_cells, 4)).astype(np.float32)
    pbx_sc = write_pbx_v1(tmp_path / "sc_multi.pbx", cnt, gene_names=["G0", "G1", "G2", "G3"], cell_columns={"donor": cell_donors})
    X_d = rng.standard_normal((n_donors, 10))
    X_c = np.repeat(X_d, cells_per, axis=0)

    with pytest.raises(ValueError, match="sample_ids is required"):
        apsidal.finemap_qtl(X_d, pbx_sc, gene="G0", donor_col="donor")
    with pytest.raises(ValueError, match="sample_ids is required"):
        apsidal.pbx_to_eqtl_z(X_d, pbx_sc, gene="G0", donor_col="donor")

    with pytest.raises(ValueError, match="repeated cells per donor"):
        apsidal.finemap_qtl(X_c, pbx_sc, gene="G0")
    with pytest.raises(ValueError, match="repeated cells per donor"):
        apsidal.pbx_to_eqtl_z(X_c, pbx_sc, gene="G0")

    cnt_bulk = rng.poisson(10.0, size=(n_donors, 4)).astype(np.float32)
    pbx_bulk = write_pbx_v1(tmp_path / "bulk_1per.pbx", cnt_bulk, gene_names=["G0", "G1", "G2", "G3"], cell_columns={"donor": donors})
    z_b, _, _ = apsidal.pbx_to_eqtl_z(X_d, pbx_bulk, gene="G0")
    assert z_b.shape == (10,) and np.all(np.isfinite(z_b))


def test_pbx_duplicate_gene_symbol_or_id_raises_ambiguous_pbx_error(tmp_path):
    pb = tmp_path / "dup_genes.pbx"
    counts = np.array([[10.0, 20.0, 30.0, 40.0], [5.0, 15.0, 25.0, 35.0]], dtype=np.float32)
    write_pbx_v1(
        pb, counts,
        gene_names=["G1", "G1", "G2", "G3"],
        gene_ids=["ENSG001.1", "ENSG002.1", "ENSG002.1", "ENSG003.2"],
        cell_columns={"donor": ["D0", "D1"]},
    )
    with pytest.raises(apsidal.PbxError, match="Ambiguous gene symbol"):
        apsidal.read_pbx_expression(pb, gene="G1", donor_col="donor")
    with pytest.raises(apsidal.PbxError, match="Ambiguous gene ID"):
        apsidal.read_pbx_expression(pb, gene="ENSG002.1", donor_col="donor")
    # Unique gene/id still resolves cleanly even when its symbol is duplicated!
    res = apsidal.read_pbx_expression(pb, gene="ENSG001.1", donor_col="donor")
    assert res["gene_name"] == "G1" and res["gene_id"] == "ENSG001.1"
    res3 = apsidal.read_pbx_expression(pb, gene="ENSG003", donor_col="donor")
    assert res3["gene_name"] == "G3"


def test_pbx_prealloc_dos_bomb_rejected(tmp_path: Path) -> None:
    """Malformed .pbx claiming nnz=10^9 in a tiny raw shard raises PbxError before CSR allocation."""
    import json
    import zlib
    from apsidal._pbx import HEADER, PbxError, PbxReader, write_pbx_v1

    bomb_p = tmp_path / "dos_bomb.pbx"
    write_pbx_v1(
        bomb_p,
        np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32),
        gene_names=["G0", "G1"],
        barcodes=["C0", "C1"],
    )
    raw = bytearray(bomb_p.read_bytes())
    hdr = list(HEADER.unpack(bytes(raw[:64])))
    dir_off, dir_len = hdr[6], hdr[7]
    dj = json.loads(zlib.decompressobj(-15).decompress(bytes(raw[dir_off : dir_off + dir_len])).decode("utf-8"))
    dj["counts"]["cells"]["values"] = [10**9]
    dj["counts"]["genes"]["values"] = [10**9]
    new_raw = json.dumps(dj).encode("utf-8")
    co = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
    new_packed = co.compress(new_raw) + co.flush()
    out_b = bytearray(raw[:dir_off]) + bytearray(new_packed)
    hdr[7], hdr[8], hdr[9], hdr[11] = len(new_packed), len(new_raw), zlib.crc32(new_packed) & 0xFFFFFFFF, len(out_b)
    hdr[-1] = zlib.crc32(HEADER.pack(*hdr)[:-4]) & 0xFFFFFFFF
    out_b[:64] = HEADER.pack(*hdr)
    bomb_p.write_bytes(bytes(out_b))

    with pytest.raises(PbxError, match="impossible geometry"):
        with PbxReader(bomb_p) as reader:
            reader.read_counts_csr()


def test_pbx_widened_donor_cols_and_duplicate_sample_ids_rejected(tmp_path):
    """Widened repeated-donor columns (patient/subject/mouse/etc.) trigger pseudoreplication guard,
    and duplicate sample_ids are explicitly rejected with ValueError."""
    from apsidal._pbx import validate_pbx_genotype_alignment, write_pbx_v1

    pbx_path = tmp_path / "patient_cells.pbx"
    mat = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
    write_pbx_v1(
        pbx_path, mat,
        barcodes=["c0", "c1", "c2", "c3"],
        gene_names=["G0", "G1"],
        gene_ids=["G0", "G1"],
        cell_columns={"patient": ["P1", "P1", "P2", "P2"]},
    )
    with pytest.raises(ValueError, match="repeated cells per donor"):
        validate_pbx_genotype_alignment(pbx_path, donor_col=None, sample_ids=None)
    with pytest.raises(ValueError, match="duplicate"):
        validate_pbx_genotype_alignment(pbx_path, donor_col="patient", sample_ids=["P1", "P1"])
    with pytest.raises(ValueError, match="Duplicate"):
        read_pbx_expression(pbx_path, gene="G0", donor_col="patient", donors=["P1", "P1"])


def test_no_unregistered_pbx_optional_extra():
    """Verify installed package metadata declares no unregistered panbiota-pbx extra or requirement (works out-of-tree)."""
    import importlib.metadata as im
    try:
        meta = im.metadata("apsidal")
    except im.PackageNotFoundError:
        pytest.skip("apsidal distribution metadata not installed in this environment")
    extras = [str(e).lower() for e in (meta.get_all("Provides-Extra") or [])]
    assert "pbx" not in extras, f"Unregistered pbx extra still advertised: {extras}"
    reqs = [str(r).lower() for r in (im.requires("apsidal") or [])]
    assert not any("panbiota-pbx" in r for r in reqs), f"Unregistered panbiota-pbx requirement found: {reqs}"


def test_pbx_duplicate_sample_ids_rejected_even_when_donor_col_none(tmp_path):
    """Duplicate sample_ids/donors raise ValueError even when donor_col=None."""
    from apsidal._pbx import validate_pbx_genotype_alignment, write_pbx_v1
    pbx_p = tmp_path / "dup_none.pbx"
    mat = np.array([[5, 1], [8, 2], [3, 4], [9, 1]], dtype=np.int32)
    write_pbx_v1(pbx_p, mat, gene_names=["G0", "G1"], barcodes=["C0", "C1", "C2", "C3"])
    with pytest.raises(ValueError, match="duplicate"):
        validate_pbx_genotype_alignment(pbx_p, donor_col=None, sample_ids=["C0", "C0"])
    with pytest.raises(ValueError, match="duplicate"):
        apsidal.read_pbx_expression(pbx_p, gene="G0", donor_col=None, donors=["C0", "C0"])
