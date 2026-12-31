"""Readers, exporters, batch functions, command line and missing-value handling, end to end."""
from __future__ import annotations

import ctypes
import gzip
import importlib.util
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

import apsidal
from apsidal import _insample, _native, _spectral


def _ar_ld(p: int, rho: float = 0.75) -> np.ndarray:
    return rho ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))


def _coloc_bf_bf(lbf1: np.ndarray, lbf2: np.ndarray, p1: float = 1e-4, p2: float = 1e-4, p12: float = 1e-5) -> float:
    """Exact Wakefield/SuSiE coloc.bf_bf() PP.H4 formula given per-SNP log-BF vectors."""
    l1 = np.asarray(lbf1, dtype=np.float64).ravel()
    l2 = np.asarray(lbf2, dtype=np.float64).ravel()
    def _lse(a: np.ndarray) -> float:
        m = float(np.max(a))
        return m + math.log(float(np.sum(np.exp(a - m))))
    ls1 = _lse(l1)
    ls2 = _lse(l2)
    ls12 = _lse(l1 + l2)
    # exact H3 excludes i == j: log(exp(ls1+ls2) - exp(ls12))
    tot_pair = ls1 + ls2
    diff = tot_pair - ls12
    ls_h3 = tot_pair + math.log(max(1.0 - math.exp(-diff), 1e-300)) if diff > 1e-12 else -1e300
    lp = np.array([
        0.0,
        math.log(p1) + ls1,
        math.log(p2) + ls2,
        math.log(p1) + math.log(p2) + ls_h3,
        math.log(p12) + ls12,
    ], dtype=np.float64)
    lp -= float(np.max(lp))
    pp = np.exp(lp); pp /= float(np.sum(pp))
    return float(pp[4])


# ==============================================================================
# Valid SuSiE-compatible slots (mu, mu2, lbf, lbf_variable, converged, sigma2)
# ==============================================================================
def test_susie_compatible_slots_and_coloc_bf_bf():
    rg = np.random.default_rng(200101)
    p = 60
    R = _ar_ld(p, 0.80)
    L = np.linalg.cholesky(R)
    eps = L @ rg.standard_normal(p)

    # 2 distinct signals with very different strengths -> mu rows MUST differ, mu2 > mu**2, lbf scales with z^2/2!
    z_a = 10.0 * R[:, 12] - 7.5 * R[:, 45] + eps
    z_b = 30.0 * R[:, 12] + eps
    res_a = apsidal.finemap(z_a, R, seed=1)
    res_b = apsidal.finemap(z_b, R, seed=1)

    assert len(res_a.credible_sets) >= 2
    assert res_a.mu.shape == res_a.alpha.shape and res_a.mu2.shape == res_a.mu.shape
    # (a) Posterior conditional variance mu2 - mu^2 MUST be strictly positive (NOT mu2 == mu*mu!)
    assert np.all(res_a.mu2 > res_a.mu ** 2), "Posterior conditional variance mu2 - mu^2 must be strictly > 0!"
    # (b) Per-CS mu rows MUST be distinct per signal (NOT tiled identical rows!)
    assert float(np.max(np.abs(res_a.mu[0] - res_a.mu[1]))) > 0.5, "mu rows across distinct CSs must NOT be identical tiles!"
    # (c) True per-signal lbf scales with z^2/2 (z=30 >> z=10, NOT capped at ~2.94 logit of CS mass!)
    assert float(res_a.lbf[0]) > 20.0, f"Expected true log-BF > 20 for z=10, got {res_a.lbf[0]}"
    assert float(res_b.lbf[0]) > 250.0, f"Expected true log-BF > 250 for z=30, got {res_b.lbf[0]}"
    assert float(res_b.lbf[0]) > 4.0 * float(res_a.lbf[0])
    # (d) Real sigma2 (data-derived, not blindly hardcoded 1.0 when z scale differs) & real converged flag
    assert hasattr(res_a, "sigma2") and np.isfinite(res_a.sigma2) and res_a.sigma2 > 0.0
    assert isinstance(res_a.converged, bool)
    # (e) Feeding res.lbf_variable into Wakefield/SuSiE coloc.bf_bf() agrees with native coloc() (< 0.02 PP.H4)!
    z1 = 8.0 * R[:, 20] + L @ rg.standard_normal(p)
    z2 = 7.5 * R[:, 20] + L @ rg.standard_normal(p)
    r1 = apsidal.finemap(z1, R, seed=1)
    r2 = apsidal.finemap(z2, R, seed=1)
    co = apsidal.coloc(z1, z2, R, seed=1)
    h4_bf = _coloc_bf_bf(r1.lbf_variable[0], r2.lbf_variable[0])
    assert abs(h4_bf - co.pp_h4) < 0.02, f"coloc.bf_bf(lbf_variable)={h4_bf:.4f} vs coloc()={co.pp_h4:.4f}"
    # And distinct signals give H4 < 0.05 under coloc.bf_bf!
    z3 = 8.0 * R[:, 50] + L @ rg.standard_normal(p)
    r3 = apsidal.finemap(z3, R, seed=1)
    assert _coloc_bf_bf(r1.lbf_variable[0], r3.lbf_variable[0]) < 0.05


# ==============================================================================
# Variant metadata + purity triple + cs_log10bf + FinnGen & Open Targets exporters
# ==============================================================================
def test_variant_metadata_and_finngen_gentropy_exporters(tmp_path):
    rg = np.random.default_rng(200102)
    p = 40
    R = _ar_ld(p, 0.85)
    z = 9.0 * R[:, 15] + np.linalg.cholesky(R) @ rg.standard_normal(p)
    vids = [f"1:{100000 + 500 * i}:A:G" for i in range(p)]
    res = apsidal.finemap(z, R, variant_ids=vids, seed=1)

    assert res.variant_ids == vids
    assert len(res.credible_sets) >= 1
    cs0 = res.credible_sets[0]
    for k in ("min_abs_corr", "mean_abs_corr", "median_abs_corr", "cs_log10bf", "variant_ids", "lead_variant_id"):
        assert k in cs0, f"Missing CS metadata key {k!r}"
    assert cs0["min_abs_corr"] <= cs0["median_abs_corr"] + 1e-12
    assert cs0["min_abs_corr"] <= cs0["mean_abs_corr"] + 1e-12
    assert cs0["cs_log10bf"] > 5.0
    assert cs0["lead_variant_id"] == vids[cs0["lead"]]

    # to_dataframe()
    df = res.to_dataframe()
    assert len(df) == p
    for col in ("variant_id", "pip", "beta_mean", "cs"):
        assert col in df.columns

    # to_finngen(prefix) -> .snp + .cred TSVs matching FinnGen schema!
    fg_prefix = tmp_path / "locus1"
    paths = res.to_finngen(fg_prefix)
    snp_p = Path(paths["snp"])
    cred_p = Path(paths["cred"])
    assert snp_p.exists() and cred_p.exists()
    snp_hdr = snp_p.read_text().splitlines()[0].split("\t")
    cred_hdr = cred_p.read_text().splitlines()[0].split("\t")
    for col in ("rsid", "prob", "cs", "mean", "sd"):
        assert col in snp_hdr, f"Missing FinnGen .snp column {col}"
    for col in ("cs", "cs_log10bf", "cs_min_r2", "cs_avg_r2", "cs_size"):
        assert col in cred_hdr, f"Missing FinnGen .cred column {col}"

    # to_gentropy_parquet(path) -> Open Targets StudyLocus schema (parquet if pyarrow installed, else graceful JSON/TSV fallback)
    gt_p = tmp_path / "study_locus.parquet"
    if importlib.util.find_spec("pyarrow") is None:
        with pytest.warns(UserWarning, match="pyarrow"):
            out_gt = res.to_gentropy_parquet(gt_p, study_id="FINNGEN_R12_TEST")
    else:
        out_gt = res.to_gentropy_parquet(gt_p, study_id="FINNGEN_R12_TEST")
    assert Path(out_gt).exists() and Path(out_gt).stat().st_size > 0

    # ColocResult carries variant_ids too!
    co = apsidal.coloc(z, z, R, variant_ids=vids, seed=1)
    assert co.variant_ids == vids


# ==============================================================================
# Threads in finemap_insample() & finemap_qtl()
# ==============================================================================
def test_insample_and_qtl_multithreading(monkeypatch):
    # Exact 1t == 4t parity for BOTH finemap_insample and finemap_qtl + finemap_qtl_batch!
    rg = np.random.default_rng(200103)
    p = 80
    R = _ar_ld(p, 0.75)
    z = 7.5 * R[:, 18] - 6.0 * R[:, 55] + np.linalg.cholesky(R) @ rg.standard_normal(p)
    r1 = apsidal.finemap_insample(z, R, seed=3, n_threads=1)
    r4 = apsidal.finemap_insample(z, R, seed=3, n_threads=4)
    assert float(np.max(np.abs(r1.pip - r4.pip))) == 0.0

    X = rg.standard_normal((160, 50))
    ys = [1.4 * X[:, 10] + rg.standard_normal(160) for _ in range(8)]
    q1 = apsidal.finemap_qtl(X, ys[0], seed=3, n_threads=1)
    q4 = apsidal.finemap_qtl(X, ys[0], seed=3, n_threads=4)
    assert float(np.max(np.abs(q1.pip - q4.pip))) == 0.0

    # The number of threads arrives in the native sampler, and is held to the limit of the environment
    if _native.native_available():
        real, seen = _insample.get_library(), []

        class Spy:
            def __getattr__(self, name):
                return getattr(real, name)

            def insample_run(self, *a):
                seen.append(int(a[-6]))
                return real.insample_run(*a)

        monkeypatch.setattr(_insample, "get_library", lambda: Spy())
        for limit in (None, "2"):
            if limit:
                monkeypatch.setenv("OMP_THREAD_LIMIT", limit)
            else:
                monkeypatch.delenv("OMP_THREAD_LIMIT", raising=False)
            apsidal.finemap_insample(z, R, seed=3, n_threads=4)
            apsidal.finemap_insample(z, R, panel_n=500, seed=3, n_threads=4)
            apsidal.finemap_qtl(X, ys[0], seed=3, n_threads=4)
        half = len(seen) // 2
        assert half >= 3 and seen == [4] * half + [2] * half
        monkeypatch.undo()

    assert hasattr(apsidal, "finemap_qtl_batch"), "Missing finemap_qtl_batch()!"
    qb1 = apsidal.finemap_qtl_batch(X, ys, seed=3, n_threads=1)
    qb4 = apsidal.finemap_qtl_batch(X, ys, seed=3, n_threads=4)
    assert len(qb1) == 8 and len(qb4) == 8
    for a, b in zip(qb1, qb4):
        assert float(np.max(np.abs(a.pip - b.pip))) == 0.0


# ==============================================================================
# Threads in finemap(), finemap_batch() & coloc_batch()
# ==============================================================================
def test_finemap_and_batches_do_not_depend_on_the_threads():
    R = np.kron(np.eye(3), _ar_ld(100, 0.9))
    z = 7.0 * R[:, 50] - 6.0 * R[:, 220] + np.linalg.cholesky(R) @ np.random.default_rng(3).standard_normal(300)
    one = apsidal.finemap(z, R, seed=1, n_threads=1)
    for n in (2, 3, 5):
        res = apsidal.finemap(z, R, seed=1, n_threads=n)
        assert np.array_equal(res.pip, one.pip) and np.array_equal(res.beta_mean, one.beta_mean) and len(one.credible_sets) == 2

    # Parallel finemap_batch & coloc_batch parity: n_threads=1 == n_threads=4 literal 0.000e+00!
    rg = np.random.default_rng(200104)
    p = 35
    R = _ar_ld(p, 0.70)
    L = np.linalg.cholesky(R)
    loci = [(7.0 * R[:, 5 + (i % 20)] + L @ rg.standard_normal(p), R) for i in range(8)]
    fb1 = apsidal.finemap_batch(loci, seed=2, n_threads=1)
    fb4 = apsidal.finemap_batch(loci, seed=2, n_threads=4)
    r_fb1, r_fb4 = fb1["results"], fb4["results"]
    assert len(r_fb1) == 8 and len(r_fb4) == 8
    for a, b in zip(r_fb1, r_fb4):
        assert float(np.max(np.abs(a.pip - b.pip))) == 0.0

    pairs = [(loci[i][0], loci[i][0] + 0.3 * (L @ rg.standard_normal(p)), R) for i in range(6)]
    cb1 = apsidal.coloc_batch(pairs, seed=2, n_threads=1)
    cb4 = apsidal.coloc_batch(pairs, seed=2, n_threads=4)
    r_cb1, r_cb4 = cb1["results"], cb4["results"]
    assert len(r_cb1) == 6 and len(r_cb4) == 6
    for a, b in zip(r_cb1, r_cb4):
        assert abs(a.pp_h4 - b.pp_h4) == 0.0 and abs(a.pp_h3 - b.pp_h3) == 0.0


# ==============================================================================
# Genetics readers (PLINK1 .bed/.bim/.fam, LDstore2 .bcor, .ld, VCF, sumstats)
#       + GWAS-to-LD allele/strand/palindromic harmonizer!
# ==============================================================================
def _write_plink1(prefix: Path, G: np.ndarray, variants: list[tuple[str, str, int, str, str]]) -> None:
    """Write exact PLINK1 SNP-major .bed/.bim/.fam (0/1/2/NaN dosages of A1=ALT)."""
    n, p = G.shape
    # .fam
    (prefix.with_suffix(".fam")).write_text(
        "\n".join(f"F{i} I{i} 0 0 1 -9" for i in range(n)) + "\n"
    )
    # .bim: chr rsid cm pos a1 a2
    (prefix.with_suffix(".bim")).write_text(
        "\n".join(f"{c}\t{rs}\t0\t{pos}\t{a1}\t{a2}" for c, rs, pos, a1, a2 in variants) + "\n"
    )
    # .bed: magic 0x6c 0x1b 0x01, SNP-major, 2 bits/ind: 00=hom A1(2), 01=missing(NaN), 10=het(1), 11=hom A2(0)
    buf = bytearray([0x6C, 0x1B, 0x01])
    n_bytes = (n + 3) // 4
    for j in range(p):
        row = bytearray(n_bytes)
        for i in range(n):
            v = G[i, j]
            if np.isnan(v):
                code = 0b01
            elif int(round(v)) == 2:
                code = 0b00
            elif int(round(v)) == 1:
                code = 0b10
            else:
                code = 0b11
            row[i >> 2] |= (code << (2 * (i & 3)))
        buf.extend(row)
    prefix.with_suffix(".bed").write_bytes(bytes(buf))


def _write_bcor_v11(
    path: Path, R: np.ndarray, variants: list[tuple[str, str, int, str, str]], n_samples: int = 500, comp: int = 1
) -> None:
    """LDstore 2 .bcor v1.1 as LDstore's own Python reader expects it: every variant record starts with its length and index, and
    r is the unsigned integer (r + 1) x 2^(bits - 2), of 2, 4, 8 or 1 bytes for compression 0 to 3."""
    p, size = len(R), {0: 2, 1: 4, 2: 8, 3: 1}[comp]
    meta = bytearray()
    for i, (c, rs, pos, a1, a2) in enumerate(variants):
        c_, r_, x_, y_ = c.encode(), rs.encode(), a1.encode(), a2.encode()
        meta += struct.pack("<II", 20 + len(r_) + len(c_) + len(x_) + len(y_), i)
        meta += struct.pack("<H", len(r_)) + r_ + struct.pack("<I", pos) + struct.pack("<H", len(c_)) + c_
        meta += struct.pack("<I", len(x_)) + x_ + struct.pack("<I", len(y_)) + y_
    r = R[np.triu_indices(p, 1)]
    code = np.array([13 << (8 * size - 4) if np.isnan(x) else round((x + 1) * 2 ** (8 * size - 2)) for x in r.tolist()], dtype=f"<u{size}")
    off = 32 + len(meta)
    path.write_bytes(b"bcor1.1" + struct.pack("<QIIBQ", off + code.nbytes, n_samples, p, comp, off) + bytes(meta) + code.tobytes())


@pytest.mark.parametrize("comp, err", [(0, 2**-15), (1, 2**-31), (2, 1e-15), (3, 2**-7)])
def test_bcor_layout_of_ldstore(tmp_path, comp: int, err: float) -> None:
    R = _ar_ld(5, -0.8)
    R[1, 3] = R[3, 1] = np.nan  # LDstore marks a correlation it could not compute
    variants = [("22", f"rs{i}", 1000 + i, "A", "GT") for i in range(5)]
    _write_bcor_v11(tmp_path / "x.bcor", R, variants, comp=comp)
    got = apsidal.read_bcor(tmp_path / "x.bcor")
    np.testing.assert_allclose(got["R"], R, atol=err)
    assert [(v["chr"], v["rsid"], v["pos"], v["a1"], v["a2"]) for v in got["variants"]] == variants


def test_bcor_bytes_written_out() -> None:
    """Two variants with r = 0.5, 2 bytes: 1.5 x 2^14 = 24576 = 0x6000."""
    import tempfile

    rec = lambda i: struct.pack("<IIH2sIH1sI1sI1s", 25, i, 2, b"rs", 7, 1, b"1", 1, b"A", 1, b"C")
    body = rec(0) + rec(1)
    raw = b"bcor1.1" + struct.pack("<QIIBQ", 32 + len(body) + 2, 9, 2, 0, 32 + len(body)) + body + b"\x00\x60"
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "y.bcor").write_bytes(raw)
        got = apsidal.read_bcor(Path(d) / "y.bcor")
    assert got["R"].tolist() == [[1.0, 0.5], [0.5, 1.0]] and got["n_samples"] == 9


def test_minor_allele_frequency_is_not_an_effect_allele_frequency(tmp_path) -> None:
    f = tmp_path / "x.tsv"
    f.write_text("CHR\tBP\tSNP\tREF\tALT\tBETA\tSE\tMAF\n1\t5\trs1\tA\tT\t0.1\t0.01\t0.2\n")
    ss = apsidal.read_sumstats(f)
    assert ss["eaf"] is None
    panel = [{"chr": "1", "pos": 5, "rsid": "rs1", "ref": "A", "alt": "T", "eaf": 0.8}]
    with pytest.warns(UserWarning, match="1 A/T or C/G variant matched"):
        assert apsidal.harmonize_sumstats_ld(ss, panel)["signs"].tolist() == [1]


def _cohort_files(d: Path, name: str, z: np.ndarray, R: np.ndarray, keep: np.ndarray, swap: np.ndarray, order: np.ndarray):
    """A .bcor panel and summary statistics that hold the variants `keep` in their own order, some with the alleles exchanged."""
    ix = order[np.isin(order, keep)]
    s = np.where(swap[ix], -1.0, 1.0)
    var = [("1", f"rs{i}", 1000 + 10 * int(i), *(("G", "A") if not swap[i] else ("A", "G"))) for i in ix]  # a1: effect allele
    _write_bcor_v11(d / f"{name}.bcor", R[np.ix_(ix, ix)] * np.outer(s, s), var)
    rows = [f"1\t{v[2]}\t{v[1]}\t{v[4]}\t{v[3]}\t{z[i] * t:.8f}" for v, i, t in zip(var, ix, s)]
    (d / f"{name}.tsv").write_text("CHR\tBP\tSNP\tREF\tALT\tZ\n" + "\n".join(rows) + "\n")
    return str(d / f"{name}.tsv"), str(d / f"{name}.bcor")


def test_cli_aligns_variants_of_different_files(tmp_path) -> None:
    """Files that hold different variants, in a different order and with other effect alleles, are matched before they are combined."""
    from apsidal._cli import main

    rng = np.random.default_rng(4)
    p, causal = 40, 23
    R = _ar_ld(p, 0.8)
    L = np.linalg.cholesky(R)
    z = [8.0 * R[:, causal] + L @ rng.standard_normal(p) for _ in range(2)]
    every = np.arange(p)
    a = _cohort_files(tmp_path, "a", z[0], R, every[every != 3], np.zeros(p, bool), every)
    b = _cohort_files(tmp_path, "b", z[1], R, every[every != 30], rng.random(p) < 0.5, rng.permutation(p))

    assert main(["multi-ancestry", "--sumstats", a[0], b[0], "--ld", a[1], b[1], "--out", str(tmp_path / "m.json")]) == 0
    m = json.loads((tmp_path / "m.json").read_text())
    assert sorted(m["variant_ids"]) == sorted(f"rs{i}" for i in every)
    pip = dict(zip(m["variant_ids"], m["pip"]))
    z0, z1 = z[0].copy(), z[1].copy()
    z0[3], z1[30] = np.nan, np.nan
    direct = apsidal.finemap_multi_ancestry([z0, z1], [R, R], seed=1).pip
    np.testing.assert_allclose([pip[f"rs{i}"] for i in every], direct, atol=0.02)

    assert main(["coloc", "--sumstats1", a[0], "--sumstats2", b[0], "--ld", a[1], "--ld2", b[1], "--out", str(tmp_path / "c.json")]) == 0
    c = json.loads((tmp_path / "c.json").read_text())
    assert len(c["variant_ids"]) == p - 2 and c["pp_h4"] > 0.8
    assert c["variant_ids"][int(np.argmax(c["snp_pp_h4"]))] == f"rs{causal}"


def test_batches_from_several_threads_keep_their_loci() -> None:
    from concurrent.futures import ThreadPoolExecutor

    from apsidal._spectral import parallel_map_loci

    def batch(k: int) -> list[int]:
        return parallel_map_loci(lambda x: 1000 * k + x, list(range(8)), 4)

    with ThreadPoolExecutor(4) as ex:
        for k, got in enumerate(ex.map(batch, range(12))):
            assert got == [1000 * k + x for x in range(8)]


def test_every_form_of_ld_gives_the_same_purity_slots_and_mask() -> None:
    import scipy.sparse as sp
    from scipy.sparse.linalg import aslinearoperator

    rng = np.random.default_rng(8)
    p = 30
    G = rng.standard_normal((60, p)) @ np.linalg.cholesky(_ar_ld(p, 0.9)).T * 3.0 + 5.0  # raw genotypes: neither centred nor scaled
    X = (G - G.mean(0)) / G.std(0)
    R = X.T @ X / len(X)
    np.fill_diagonal(R, 1.0)
    z = 9.0 * R[:, 12] + rng.standard_normal(p) * 0.3
    mask = np.ones(p, bool)
    mask[[2, 25]] = False
    want = apsidal.finemap(z, R, seed=1), apsidal.finemap(z, R, mask=mask, seed=1)
    plain = (sp.csr_matrix(R), apsidal.Genotypes(G), apsidal.FactoredLD(X), aslinearoperator(R), apsidal.Reference(R))
    wrapped = tuple(apsidal.prepare_spectral_ld(form) for form in (R, sp.csr_matrix(R), apsidal.FactoredLD(X)))
    for form in plain + wrapped:
        got = apsidal.finemap(z, form, seed=1), apsidal.finemap(z, form, mask=mask, seed=1)
        if isinstance(form, type(aslinearoperator(R))):  # another engine: compare what does not depend on the sampler
            assert got[0].credible_sets and got[1].pip[2] == 0.0
            continue
        for a, b in zip(want, got):
            assert [c["indices"] for c in a.credible_sets] == [c["indices"] for c in b.credible_sets]
            np.testing.assert_allclose([c["purity"] for c in b.credible_sets], [c["purity"] for c in a.credible_sets], atol=1e-6)
            np.testing.assert_allclose(b.lbf, a.lbf, rtol=1e-4)


def test_bayes_factors_of_several_cohorts_come_from_their_data() -> None:
    """Given the causal variant cohorts are independent, so log Bayes factors add up; a cohort that lacks a variant says nothing of it."""
    p, rng = 40, np.random.default_rng(3)
    R = _ar_ld(p, 0.7)
    L = np.linalg.cholesky(R)
    zs = [b * R[:, 11] + L @ rng.standard_normal(p) for b in (9.0, 6.0, 7.0)]
    one = [apsidal.finemap(z, R, seed=1) for z in zs]
    joint = apsidal.finemap_multi_ancestry(zs, [R] * 3, seed=1)
    assert len(joint.credible_sets) == 1 and all(len(o.credible_sets) == 1 for o in one)
    np.testing.assert_allclose(joint.lbf_variable[0], sum(o.lbf_variable[0] for o in one), rtol=0.1, atol=2.0)
    assert joint.lbf[0] > max(o.lbf[0] for o in one) + 10
    assert np.all(joint.mu2 > joint.mu**2)

    gone = zs[2].copy()
    gone[20:] = np.nan
    part = apsidal.finemap_multi_ancestry([zs[0], gone], [R, R], seed=1)
    np.testing.assert_allclose(part.lbf_variable[0, 25:], one[0].lbf_variable[0, 25:], atol=1.0)


def test_purity_does_not_depend_on_the_order_of_cohorts() -> None:
    p, rng = 60, np.random.default_rng(1)
    R1, R2 = _ar_ld(p, 0.95), _ar_ld(p, 0.6)
    z1 = 8.0 * R1[:, 29] + np.linalg.cholesky(R1) @ rng.standard_normal(p)
    z2 = 1.0 * R2[:, 29] + np.linalg.cholesky(R2) @ rng.standard_normal(p)
    a = apsidal.finemap_multi_ancestry([z1, z2], [R1, R2], seed=1).credible_sets
    b = apsidal.finemap_multi_ancestry([z2, z1], [R2, R1], seed=1).credible_sets
    assert any(len(c["indices"]) > 1 for c in a)
    assert [(c["indices"], c["purity"]) for c in a] == [(c["indices"], c["purity"]) for c in b]


def test_genetics_readers_and_allele_harmonizer(tmp_path):
    assert hasattr(apsidal, "read_plink") and hasattr(apsidal, "read_bcor")
    assert hasattr(apsidal, "read_ld") and hasattr(apsidal, "read_vcf")
    assert hasattr(apsidal, "read_sumstats") and hasattr(apsidal, "harmonize_sumstats_ld")

    rg = np.random.default_rng(200105)
    n, p = 80, 12
    G = rg.choice([0.0, 1.0, 2.0], size=(n, p), p=[0.4, 0.45, 0.15])
    G[3, 2] = np.nan  # missing genotype
    variants = [
        ("1", f"rs{100 + j}", 10000 + 100 * j, ("A" if j % 3 else "C"), ("G" if j % 3 else "T"))
        for j in range(p)
    ]
    # Make variant 4 a palindromic A/T SNP with non-ambiguous EAF (0.2 vs 0.8)!
    variants[4] = ("1", "rs104", 10400, "A", "T")

    # 1. PLINK1 .bed/.bim/.fam roundtrip
    pfx = tmp_path / "cohort"
    _write_plink1(pfx, G, variants)
    plk = apsidal.read_plink(pfx)
    assert plk["X"].shape == (n, p)
    assert np.isnan(plk["X"][3, 2])
    mask_fin = np.isfinite(G)
    np.testing.assert_allclose(plk["X"][mask_fin], G[mask_fin], atol=0.0)
    assert len(plk["variants"]) == p and plk["variants"][0]["rsid"] == "rs100"

    # 2. LDstore2 .bcor v1.1 + text .ld.gz roundtrip
    R_true = _ar_ld(p, 0.7)
    bcor_p = tmp_path / "panel.bcor"
    _write_bcor_v11(bcor_p, R_true, variants, n_samples=500)
    bc = apsidal.read_bcor(bcor_p)
    np.testing.assert_allclose(bc["R"], R_true, atol=1e-6)
    assert len(bc["variants"]) == p and bc["n_samples"] == 500

    ld_gz = tmp_path / "panel.ld.gz"
    with gzip.open(ld_gz, "wt") as fh:
        for row in R_true:
            fh.write(" ".join(f"{v:.6f}" for v in row) + "\n")
    np.testing.assert_allclose(apsidal.read_ld(ld_gz), R_true, atol=1e-5)

    # 3. VCF.gz reader (GT + DS)
    vcf_p = tmp_path / "panel.vcf.gz"
    with gzip.open(vcf_p, "wt") as fh:
        fh.write("##fileformat=VCFv4.2\n")
        fh.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1\tS2\tS3\n")
        fh.write("1\t10000\trs100\tC\tT\t.\tPASS\t.\tGT\t0/0\t0/1\t1|1\t./.\n")
        fh.write("1\t10100\trs101\tA\tG\t.\tPASS\t.\tGT:DS\t0/0:0.1\t0/1:1.0\t1/1:1.9\t0/0:0.0\n")
    vo = apsidal.read_vcf(vcf_p)
    assert vo["X"].shape == (4, 2)
    assert np.isnan(vo["X"][3, 0]) and abs(vo["X"][2, 1] - 1.9) < 1e-6

    # 4. Sumstats TSV.gz + Harmonizer:
    #    - variant 0: REF/ALT swapped -> sign must flip (-1)!
    #    - variant 1: strand-complemented (A/G -> T/C) -> same sign (+1)!
    #    - variant 2: strand-complemented AND swapped (A/G -> C/T) -> sign flips (-1)!
    #    - variant 4: palindromic A/T with EAF_gwas=0.80 vs EAF_ld=0.20 -> sign flips (-1)!
    ss_p = tmp_path / "gwas.tsv.gz"
    z_orig = np.linspace(-3.0, 8.0, p)
    z_orig[5] = 9.0
    rows_ss = ["CHR\tBP\tSNP\tREF\tALT\tBETA\tSE\tN\tEAF"]
    for j, (c, rs, pos, a1, a2) in enumerate(variants):
        ref, alt, beta, eaf = a2, a1, z_orig[j] * 0.01, 0.25
        if j == 0:
            ref, alt, beta = a1, a2, -beta  # swapped!
        elif j == 1:
            comp = {"A": "T", "T": "A", "C": "G", "G": "C"}
            ref, alt = comp[ref], comp[alt]  # strand flipped, same direction
        elif j == 2:
            comp = {"A": "T", "T": "A", "C": "G", "G": "C"}
            ref, alt, beta = comp[alt], comp[ref], -beta  # strand flipped + swapped!
        elif j == 4:
            ref, alt, beta, eaf = "A", "T", -beta, 0.80  # palindromic opposite EAF vs LD eaf=0.20!
        rows_ss.append(f"{c}\t{pos}\t{rs}\t{ref}\t{alt}\t{beta:.6f}\t0.010000\t10000\t{eaf:.3f}")
    # Add duplicate/multi-allelic row for rs100 to verify clean dedup!
    rows_ss.append("1\t10000\trs100\tG\tT\t0.05\t0.01\t10000\t0.10")
    with gzip.open(ss_p, "wt") as fh:
        fh.write("\n".join(rows_ss) + "\n")

    ss = apsidal.read_sumstats(ss_p)
    ld_vars = [
        {"chr": c, "pos": pos, "rsid": rs, "ref": a2, "alt": a1, "eaf": (0.20 if j == 4 else 0.25)}
        for j, (c, rs, pos, a1, a2) in enumerate(variants)
    ]
    hm = apsidal.harmonize_sumstats_ld(ss, ld_vars, R_true)
    assert len(hm["z"]) == p
    np.testing.assert_allclose(hm["z"], z_orig, atol=1e-4)
    assert hm["signs"][0] == -1 and hm["signs"][1] == 1 and hm["signs"][2] == -1 and hm["signs"][4] == -1


# ==============================================================================
# NaN / Missing-Variant & Missing-Genotype handling across ALL entrypoints
# ==============================================================================
def test_nan_missing_variants_and_genotypes():
    rg = np.random.default_rng(200106)
    p = 45
    R = _ar_ld(p, 0.75)
    L = np.linalg.cholesky(R)
    z = 8.0 * R[:, 15] + L @ rg.standard_normal(p)

    # (a) finemap(..., mask=...) & auto-NaN masking!
    z_nan = z.copy(); z_nan[[2, 7, 30]] = np.nan
    r_nan = apsidal.finemap(z_nan, R, seed=1)
    assert np.all(np.isfinite(r_nan.pip)) and r_nan.pip[2] == 0.0 and r_nan.pip[15] > 0.5
    mask = np.ones(p, dtype=bool); mask[[2, 7, 30]] = False
    r_msk = apsidal.finemap(z, R, mask=mask, seed=1)
    assert float(np.max(np.abs(r_nan.pip - r_msk.pip))) == 0.0

    # (b) finemap_multi_ancestry(beta_list, se_list, masks=..., n_list=...) with NaN beta/se/n at masked SNPs!
    se = np.full(p, 0.01)
    b1 = (8.0 * R[:, 15] + L @ rg.standard_normal(p)) * se
    b2 = (7.0 * R[:, 15] + L @ rg.standard_normal(p)) * se
    se1 = se.copy(); se2 = se.copy()
    n1 = np.full(p, 10000.0); n2 = np.full(p, 8000.0)
    m1 = np.ones(p, dtype=bool); m1[[0, 3]] = False
    m2 = np.ones(p, dtype=bool); m2[[5, 9]] = False
    b1[~m1] = np.nan; se1[~m1] = np.nan; n1[~m1] = np.nan
    b2[~m2] = np.nan; se2[~m2] = 0.0; n2[~m2] = 0.0
    rma = apsidal.finemap_multi_ancestry(
        beta_list=[b1, b2], se_list=[se1, se2], R_list=[R, R],
        masks=[m1, m2], n_list=[n1, n2], seed=1,
    )
    assert np.all(np.isfinite(rma.pip)) and rma.pip[15] > 0.5

    # (c) finemap_qtl(X) with 3% NaN missing genotypes -> per-variant mean imputation, 0 crashes!
    X = rg.binomial(2, 0.35, size=(150, 30)).astype(np.float64)
    y = 1.5 * X[:, 12] + rg.standard_normal(150)
    X_nan = X.copy()
    miss = rg.random(X_nan.shape) < 0.03
    X_nan[miss] = np.nan
    rq = apsidal.finemap_qtl(X_nan, y, seed=1)
    assert np.all(np.isfinite(rq.pip)) and rq.pip[12] > 0.5


# ==============================================================================
# Complete Production CLI (--version, finemap, multi-ancestry, coloc, link-genes, finemap-qtl, pbx-info)
# ==============================================================================
def test_complete_production_cli(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(Path(apsidal.__file__).resolve().parents[1]))
    def _run(*args):
        return subprocess.run([sys.executable, "-m", "apsidal._cli", *args], env=env, capture_output=True, text=True)

    # 1. --version
    rv = _run("--version")
    assert rv.returncode == 0 and apsidal.__version__ in rv.stdout
    rh = _run("--help")
    assert rh.returncode == 0
    for sub_c in ("finemap", "multi-ancestry", "coloc", "link-genes", "finemap-qtl", "pbx-info"):
        assert sub_c in rh.stdout

    # Prepare synthetic sumstats TSV + LD .npy + genes TSV
    rg = np.random.default_rng(200107)
    p = 25
    R = _ar_ld(p, 0.75)
    L = np.linalg.cholesky(R)
    z1 = 8.5 * R[:, 10] + L @ rg.standard_normal(p)
    z2 = 7.5 * R[:, 10] + L @ rg.standard_normal(p)
    r_p = tmp_path / "ld.npy"; np.save(r_p, R)
    ss1 = tmp_path / "t1.tsv"
    ss2 = tmp_path / "t2.tsv"
    ss1.write_text("CHR\tBP\tSNP\tREF\tALT\tBETA\tSE\tZ\n" + "\n".join(
        f"1\t{100000+1000*i}\trs{i}\tA\tG\t{z1[i]*0.01:.6f}\t0.01\t{z1[i]:.6f}" for i in range(p)
    ) + "\n")
    ss2.write_text("CHR\tBP\tSNP\tREF\tALT\tBETA\tSE\tZ\n" + "\n".join(
        f"1\t{100000+1000*i}\trs{i}\tA\tG\t{z2[i]*0.01:.6f}\t0.01\t{z2[i]:.6f}" for i in range(p)
    ) + "\n")

    # 2. apsidal finemap -> FinnGen .snp & .cred + JSON
    fm_pfx = tmp_path / "fm_out"
    rf = _run("finemap", "--sumstats", str(ss1), "--ld", str(r_p), "--out", str(fm_pfx), "--finngen")
    assert rf.returncode == 0, rf.stderr
    assert (tmp_path / "fm_out.snp").exists() and (tmp_path / "fm_out.cred").exists()

    # 3. apsidal multi-ancestry
    ma_out = tmp_path / "ma_out.json"
    rm = _run("multi-ancestry", "--sumstats", str(ss1), str(ss2), "--ld", str(r_p), str(r_p), "--out", str(ma_out))
    assert rm.returncode == 0, rm.stderr
    assert ma_out.exists() and len(json.loads(ma_out.read_text())["pip"]) == p

    # 4. apsidal coloc
    co_out = tmp_path / "co_out.json"
    rc = _run("coloc", "--sumstats1", str(ss1), "--sumstats2", str(ss2), "--ld", str(r_p), "--out", str(co_out))
    assert rc.returncode == 0, rc.stderr
    assert json.loads(co_out.read_text())["pp_h4"] > 0.5

    # 5. apsidal link-genes
    g_tsv = tmp_path / "genes.tsv"
    g_tsv.write_text("gene\ttss\tstart\tend\nGENE_A\t110000\t108000\t115000\nGENE_B\t180000\t178000\t190000\n")
    lg_out = tmp_path / "v2g.json"
    rl = _run("link-genes", "--finemap-json", str(tmp_path / "fm_out.json"), "--genes", str(g_tsv), "--out", str(lg_out))
    assert rl.returncode == 0, rl.stderr
    assert lg_out.exists()


# ==============================================================================
# ColocResult.signal_pairs, coloc(beta1/se1/beta2/se2), M > 16 cohorts
# ==============================================================================
def test_signal_pairs_coloc_beta_se_and_gt16_cohorts():
    rg = np.random.default_rng(200108)
    p = 50
    R = _ar_ld(p, 0.70)
    L = np.linalg.cholesky(R)
    # 2-signal GWAS (10, 38) x 2-signal eQTL (10 shared, 25 distinct)
    z1 = 8.5 * R[:, 10] + 7.5 * R[:, 38] + L @ rg.standard_normal(p)
    z2 = 8.0 * R[:, 10] + 7.5 * R[:, 25] + L @ rg.standard_normal(p)
    se = np.full(p, 0.01)

    co = apsidal.coloc(beta1=z1 * se, se1=se, beta2=z2 * se, se2=se, R=R, seed=1)
    assert hasattr(co, "signal_pairs") and isinstance(co.signal_pairs, list) and len(co.signal_pairs) >= 2
    h4s = [sp["pp_h4"] for sp in co.signal_pairs]
    h3s = [sp["pp_h3"] for sp in co.signal_pairs]
    assert max(h4s) > 0.80 and max(h3s) > 0.70, f"Expected both shared (H4>0.8) and distinct (H3>0.7) pairs: {co.signal_pairs}"

    # 20 cohorts in finemap_multi_ancestry (lifts M > 16 hard cap!)
    p_s = 20
    Rs = _ar_ld(p_s, 0.65); Ls = np.linalg.cholesky(Rs)
    z_list = [4.0 * Rs[:, 8] + Ls @ rg.standard_normal(p_s) for _ in range(20)]
    r20 = apsidal.finemap_multi_ancestry(z_list, [Rs] * 20, seed=1)
    assert np.all(np.isfinite(r20.pip)) and r20.pip[8] > 0.5


def test_readme_quickstart_snippets_execute():
    """Verify every README Quick Start API call executes cleanly end-to-end."""
    rg = np.random.default_rng(20999)
    p = 50
    R = 0.7 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    L = np.linalg.cholesky(R)
    z = 7.5 * R[:, 10] + L @ rg.standard_normal(p)
    z2 = 6.5 * R[:, 10] + L @ rg.standard_normal(p)

    # 1. Single-locus finemap
    fm = apsidal.finemap(z, R, seed=1)
    assert fm.pip[10] > 0.5 and len(fm.credible_sets) >= 1
    # 2. Pairwise coloc
    co = apsidal.coloc(z, z2, R, seed=1)
    assert co.pp_h4 > 0.8
    # 3. Multi-ancestry
    ma = apsidal.finemap_multi_ancestry([z, z2], [R, R], seed=1)
    assert ma.pip[10] > 0.5
    # 4. In-sample + batch
    ins = apsidal.finemap_insample(z, R, seed=1, n_threads=4)
    assert ins.pip[10] > 0.5
    ib1 = apsidal.finemap_insample_batch([(z, R), (z2, R)], seed=1, n_threads=1)
    ib2 = apsidal.finemap_insample_batch([(z, R), (z2, R)], seed=1, n_threads=2)
    for a, b in zip(ib1, ib2):
        np.testing.assert_allclose(a.pip, b.pip, atol=0.0, rtol=0.0)
    # 5. Multi-cohort fit_cohorts
    fc = apsidal.fit_cohorts([apsidal.Same(np.arange(p), z, np.full(p, 100.0), R)], p, seed=1)
    assert fc["pip"].shape == (p,)


def test_hostile_files_and_empty_inputs(tmp_path):
    """Truncated or forged PLINK & .bcor, ambiguous palindromic SNPs, empty/all-NaN mask, 0-CS exports, p=1/0-CS/K=3 SuSiE slots, and mixed-NaN batch 1t==4t parity."""
    import struct
    rg = np.random.default_rng(202620)

    # 1. Truncated / bad-magic PLINK .bed & LDstore .bcor, also with a forged number of variants: a clear ValueError
    pfx = tmp_path / "bad_plink"
    (pfx.with_suffix(".fam")).write_text("F1 I1 0 0 1 -9\nF2 I2 0 0 2 -9\n")
    (pfx.with_suffix(".bim")).write_text("1 rs1 0 100 A G\n1 rs2 0 200 C T\n")
    (pfx.with_suffix(".bed")).write_bytes(b"\x00\x00\x01\x00\x00")
    with pytest.raises(ValueError, match="magic"):
        apsidal.read_plink(pfx)
    (pfx.with_suffix(".bed")).write_bytes(b"\x6c\x1b\x01")
    with pytest.raises(ValueError, match="size mismatch"):
        apsidal.read_plink(pfx)

    bad_bc = tmp_path / "bad.bcor"
    bad_bc.write_bytes(b"NOPE1.1" + b"\x00" * 30)
    with pytest.raises(ValueError, match="bcor header"):
        apsidal.read_bcor(bad_bc)
    bomb_hdr = b"bcor1.1" + struct.pack("<QIIBQ", 40, 500, 10**9, 0, 40) + b"\x00" * 8
    bad_bc.write_bytes(bomb_hdr)
    with pytest.raises(ValueError, match="Truncated or corrupt"):
        apsidal.read_bcor(bad_bc)
    trunc_hdr = b"bcor1.1" + struct.pack("<QIIBQ", 80, 500, 2, 0, 64) + b"\x00" * 32
    bad_bc.write_bytes(trunc_hdr)
    with pytest.raises(ValueError, match="Truncated"):
        apsidal.read_bcor(bad_bc)

    # 2. Ambiguous palindromic A/T & C/G SNPs (EAF ~ 0.50) excluded; unambiguous palindromic (0.15 vs 0.85) flipped accurately!
    ld_vars = [
        {"chr": "1", "pos": 100, "rsid": "rs_amb_at", "ref": "A", "alt": "T", "eaf": 0.48},
        {"chr": "1", "pos": 200, "rsid": "rs_amb_cg", "ref": "C", "alt": "G", "eaf": 0.52},
        {"chr": "1", "pos": 300, "rsid": "rs_unamb_at", "ref": "A", "alt": "T", "eaf": 0.15},
        {"chr": "1", "pos": 400, "rsid": "rs_normal", "ref": "A", "alt": "G", "eaf": 0.30},
    ]
    ss = {
        "variants": [
            {"chr": "1", "pos": 100, "rsid": "rs_amb_at", "ref": "A", "alt": "T"},
            {"chr": "1", "pos": 200, "rsid": "rs_amb_cg", "ref": "C", "alt": "G"},
            {"chr": "1", "pos": 300, "rsid": "rs_unamb_at", "ref": "A", "alt": "T"},
            {"chr": "1", "pos": 400, "rsid": "rs_normal", "ref": "G", "alt": "A"},
        ],
        "z": np.array([5.0, -4.0, 6.0, 7.0]),
        "beta": np.array([0.1, -0.08, 0.12, 0.14]),
        "se": np.array([0.02, 0.02, 0.02, 0.02]),
        "eaf": np.array([0.50, 0.49, 0.85, 0.70]),
    }
    R4 = np.eye(4, dtype=np.float64)
    harm = apsidal.harmonize_sumstats_ld(ss, ld_vars, R4)
    kept_rs = [v["rsid"] for v in harm["variants"]]
    assert "rs_amb_at" not in kept_rs and "rs_amb_cg" not in kept_rs
    assert kept_rs == ["rs_unamb_at", "rs_normal"]
    np.testing.assert_allclose(harm["z"], np.array([-6.0, -7.0]), atol=1e-12)
    np.testing.assert_allclose(harm["beta"], np.array([-0.12, -0.14]), atol=1e-12)

    # 3. All-NaN or empty mask -> crisp ValueError; 0-CS null locus -> schema-valid FinnGen & gentropy exports!
    R10 = 0.6 ** np.abs(np.subtract.outer(np.arange(10), np.arange(10)))
    with pytest.raises(ValueError):
        apsidal.finemap(np.full(10, np.nan), R10, seed=1)
    with pytest.raises(ValueError):
        apsidal.finemap(np.ones(10), R10, mask=np.zeros(10, dtype=bool), seed=1)

    z_null = np.zeros(10, dtype=np.float64)
    vids10 = [f"1:{1000+j}:A:G" for j in range(10)]
    r_null = apsidal.finemap(z_null, R10, variant_ids=vids10, seed=1)
    assert len(r_null.credible_sets) == 0
    assert np.all(np.isfinite(r_null.mu)) and np.all(np.isfinite(r_null.mu2)) and np.all(np.isfinite(r_null.lbf_variable))
    assert np.all(r_null.mu2 >= r_null.mu ** 2 - 1e-15)
    fg = r_null.to_finngen(tmp_path / "null_fg")
    cred_lns = Path(fg["cred"]).read_text(encoding="utf-8").strip().splitlines()
    snp_lns = Path(fg["snp"]).read_text(encoding="utf-8").strip().splitlines()
    assert len(cred_lns) == 1 and "cs" in cred_lns[0]
    assert len(snp_lns) == 11
    if importlib.util.find_spec("pyarrow") is None:
        with pytest.warns(UserWarning, match="pyarrow"):
            gq_p = Path(r_null.to_gentropy_parquet(tmp_path / "null_sl.parquet"))
    else:
        gq_p = Path(r_null.to_gentropy_parquet(tmp_path / "null_sl.parquet"))
    assert gq_p.exists()
    try:
        import pyarrow.parquet as pq
        tbl0 = pq.read_table(gq_p)
        assert tbl0.num_rows == 0 and "studyLocusId" in tbl0.column_names and "locus" in tbl0.column_names
    except ImportError:
        pass

    # 4. SuSiE slots on p=1 & K=3 multi-signal locus: 0 NaN/Inf, mu2 >= mu^2 always, mu2 > mu^2 on non-trivial CS!
    r_p1 = apsidal.finemap(np.array([8.0]), np.array([[1.0]]), variant_ids=["1:1:A:G"], seed=1)
    assert np.all(np.isfinite(r_p1.mu)) and np.all(np.isfinite(r_p1.mu2)) and np.all(np.isfinite(r_p1.lbf_variable))
    assert np.all(r_p1.mu2 >= r_p1.mu ** 2 - 1e-15)

    p3 = 45
    R3 = 0.7 ** np.abs(np.subtract.outer(np.arange(p3), np.arange(p3)))
    z3 = 10.0 * R3[:, 8] - 9.5 * R3[:, 22] + 9.0 * R3[:, 36] + 0.3 * (np.linalg.cholesky(R3) @ rg.standard_normal(p3))
    r_k3 = apsidal.finemap(z3, R3, seed=1)
    assert len(r_k3.credible_sets) >= 3
    assert np.all(np.isfinite(r_k3.mu)) and np.all(np.isfinite(r_k3.mu2)) and np.all(np.isfinite(r_k3.lbf_variable))
    assert np.all(r_k3.mu2 >= r_k3.mu ** 2 - 1e-15)
    assert np.any(r_k3.mu2 > r_k3.mu ** 2 + 1e-12)

    # 5. finemap_batch 1t == 4t bit-exact 0.0 parity with mixed NaN masks & variant_ids!
    loci_fm = []
    for li in range(8):
        pl = 24
        Rl = 0.65 ** np.abs(np.subtract.outer(np.arange(pl), np.arange(pl)))
        Ll = np.linalg.cholesky(Rl)
        z1 = 8.0 * Rl[:, 5] + 0.4 * (Ll @ rg.standard_normal(pl))
        z2 = (7.5 * Rl[:, 5] if li % 2 == 0 else 7.5 * Rl[:, 18]) + 0.4 * (Ll @ rg.standard_normal(pl))
        z1[(li + 9) % pl] = np.nan
        msk = np.ones(pl, dtype=bool); msk[5 if li % 2 else (li + 3) % pl] = False  # in every second locus the causal variant itself
        vids = [f"chr1:{li*1000+j}:A:T" for j in range(pl)]
        loci_fm.append({"z": z1, "R": Rl, "mask": msk, "variant_ids": vids, "seed": li + 1})

    fm1 = apsidal.finemap_batch(loci_fm, n_threads=1)
    fm4 = apsidal.finemap_batch(loci_fm, n_threads=4)
    for a, b in zip(fm1["results"], fm4["results"]):
        np.testing.assert_allclose(a.pip, b.pip, atol=0.0, rtol=0.0)
        assert a.variant_ids == b.variant_ids
    for item, a in zip(loci_fm, fm1["results"]):
        alone = apsidal.finemap(**item)
        assert np.all(a.pip[~item["mask"]] == 0.0) and a.variant_ids == item["variant_ids"]
        assert np.array_equal(a.pip, alone.pip) and a.credible_sets == alone.credible_sets
    assert apsidal.finemap(loci_fm[1]["z"], loci_fm[1]["R"]).pip[5] > 0.9  # what the mask takes away


def test_coloc_batch_gives_what_coloc_gives():
    rg = np.random.default_rng(200303)
    R = _ar_ld(24, 0.65)
    L = np.linalg.cholesky(R)
    loci_co = []
    for li in range(8):
        z1, z2 = (7.5 * R[:, k] + 0.4 * (L @ rg.standard_normal(24)) for k in (5, 5 if li % 2 == 0 else 18))
        loci_co.append({"z1": z1, "z2": z2, "R": R, "variant_ids": [f"chr1:{li*1000+j}:A:T" for j in range(24)], "seed": li + 1})
    co1 = apsidal.coloc_batch(loci_co, n_threads=1)
    co4 = apsidal.coloc_batch(loci_co, n_threads=4)
    for a, b in zip(co1["results"], co4["results"]):
        assert a.pp_h4 == b.pp_h4 and a.pp_h3 == b.pp_h3
        assert a.variant_ids == b.variant_ids
        np.testing.assert_equal(a.signal_pairs, b.signal_pairs)
    for item, a in zip(loci_co, co1["results"]):
        alone = apsidal.coloc(**item)
        assert a.variant_ids == item["variant_ids"] and len(a.signal_pairs) >= 1
        assert a.diagnostics["lbf5"] == alone.diagnostics["lbf5"]
        np.testing.assert_equal(a.signal_pairs, alone.signal_pairs)

    se = np.full(24, 0.02)
    pair = {"beta1": loci_co[0]["z1"] * se, "se1": se, "beta2": loci_co[0]["z2"] * se, "se2": se, "R": R, "seed": 4}
    res, alone = apsidal.coloc_batch([pair])["results"][0], apsidal.coloc(**pair)
    assert res.diagnostics["lbf5"] == alone.diagnostics["lbf5"] and len(res.signal_pairs) >= 1
    np.testing.assert_equal(res.signal_pairs, alone.signal_pairs)


def test_batches_take_the_arguments_of_the_single_functions():
    rg = np.random.default_rng(200301)
    p = 40
    R = _ar_ld(p, 0.7)
    L = np.linalg.cholesky(R)
    se = np.full(p, 0.02)
    beta = (8.0 * R[:, 12] + L @ rg.standard_normal(p)) * se
    mask = np.ones(p, dtype=bool)
    mask[[12, 30]] = False
    gone = beta.copy(), se.copy()
    gone[0][12], gone[1][12], gone[1][30] = np.nan, 0.0, -1.0  # allowed where the mask leaves them out
    items = [
        {"beta": gone[0], "se": gone[1], "R": R, "mask": mask, "n": 5000.0},
        {"beta": beta, "se": se, "R": R, "n": np.full(p, 4000.0), "background": 0.0, "seed": 9, "coverage": 0.8},
        {"z": beta / se, "R": R, "prior_weights": np.linspace(1.0, 2.0, p)},
    ]
    for item, res in zip(items, apsidal.finemap_batch(items)["results"]):
        alone = apsidal.finemap(**item)
        assert np.array_equal(res.pip, alone.pip) and res.credible_sets == alone.credible_sets
    # Weights of annotations are learned from the observed variants: what stands in the masked rows does not matter
    A = rg.standard_normal((p, 2))
    B = A.copy()
    B[~mask] = 50.0
    a, b = (apsidal.finemap_batch([{**items[0], "annotations": M}, {**items[1], "annotations": A}]) for M in (A, B))
    assert a["annotation_weights"] == b["annotation_weights"] and a["results"][0].pip[12] == 0.0

    z = 7.0 * R[:, 12] + L @ rg.standard_normal(p)
    tab = {"z": z, "R": R, "classes": np.arange(p) % 2, "seed": 5, "coverage": 0.9}
    assert np.array_equal(apsidal.finemap_insample_batch([tab])[0].pip, apsidal.finemap_insample(**tab).pip)
    for batch in (apsidal.finemap_batch, apsidal.finemap_insample_batch):
        with pytest.warns(UserWarning, match="colour"):
            batch([{"z": z, "R": R, "colour": 1}])


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_broken_numbers_are_errors_and_not_missing_variants(bad: float) -> None:
    R, ok, one = np.eye(4), np.array([6.0, 0.1, 0.2, 0.3]), np.full(4, 0.02)
    z = ok.copy()
    z[1] = bad
    keep = np.array([True, False, True, True])
    neg, zero, se_bad = one.copy(), one.copy(), one.copy()
    neg[1], zero[1], se_bad[1] = -0.01, 0.0, bad
    broken = [{"z": z}, {"beta": z, "se": one}, {"beta": ok, "se": neg}, {"beta": ok, "se": zero}, {"beta": ok, "se": se_bad}]
    for kw in broken:
        with pytest.raises(ValueError):
            apsidal.finemap(**kw, R=R)
        with pytest.raises(ValueError):
            apsidal.finemap_batch([{**kw, "R": R}])
        assert apsidal.finemap(**kw, R=R, mask=keep).pip[1] == 0.0  # left out by the mask
        many = {k + "_list": [v, ok if k != "se" else one] for k, v in kw.items()}
        with pytest.raises(ValueError):
            apsidal.finemap_multi_ancestry(**many, R_list=[R, R])
        assert np.all(np.isfinite(apsidal.finemap_multi_ancestry(**many, R_list=[R, R], masks=[keep, np.ones(4, bool)]).pip))
    for flat in (ok.reshape(2, 2), ok[:, None]):
        with pytest.raises(ValueError):
            apsidal.finemap(flat, R)
        with pytest.raises(ValueError):
            apsidal.finemap(beta=flat, se=np.full(flat.shape, 0.02), R=R)
        with pytest.raises(ValueError):
            apsidal.finemap_multi_ancestry(beta_list=[flat], se_list=[np.full(flat.shape, 0.02)], R_list=[R])
    miss = ok.copy()
    miss[1] = np.nan
    assert apsidal.finemap(miss, R).pip[1] == 0.0


def _blas_threads() -> list[int]:
    """Number of threads of every BLAS in this process, asked of the libraries themselves."""
    out = []
    if sys.platform.startswith("linux"):
        for path in sorted({ln.split()[-1] for ln in Path("/proc/self/maps").read_text().splitlines() if "openblas" in ln}):
            lib = ctypes.CDLL(path)
            for name in ("openblas_get_num_threads", "openblas_get_num_threads64_", "scipy_openblas_get_num_threads", "scipy_openblas_get_num_threads64_"):
                if hasattr(lib, name):
                    out.append(int(getattr(lib, name)()))
                    break
    return out


@pytest.mark.parametrize("workers", [1, 2, 3, 5])
def test_workers_are_capped_and_run_each_item_once(tmp_path, workers: int) -> None:
    np.linalg.inv(np.eye(300) * 2.0)  # the threads of BLAS exist
    before = _blas_threads()
    log = tmp_path / "log"

    def work(i: int):
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(f"{i}\n")
        t = time.monotonic()
        time.sleep(0.03)
        return i, os.getpid(), threading.get_ident(), _blas_threads(), t, time.monotonic()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = _spectral.parallel_map_loci(work, list(range(12)), workers)
    assert [g[0] for g in got] == list(range(12)) and sorted(map(int, log.read_text().split())) == list(range(12))
    assert len({(g[1], g[2]) for g in got}) <= workers
    assert max(sum(a[4] <= b[4] < a[5] for a in got) for b in got) <= workers
    assert all(n == 1 for g in got for n in g[3])
    assert _blas_threads() == before

    log.unlink()

    def fails(i: int):
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(f"{i}\n")
        if i in (1, 2):
            time.sleep(0.05 * (3 - i))  # the later one fails first
            raise OSError(f"locus {i}")
        return i

    with pytest.raises(OSError, match="locus 1"):
        _spectral.parallel_map_loci(fails, list(range(6)), workers)
    ran = log.read_text().split()
    assert len(ran) == len(set(ran)) and _blas_threads() == before


def test_genotype_column_without_any_value() -> None:
    rg = np.random.default_rng(200302)
    X = rg.binomial(2, 0.4, size=(120, 6)).astype(np.float64)
    y = 1.5 * X[:, 4] + rg.standard_normal(120)
    X[:, 0] = np.nan
    X[3, 4] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = apsidal.finemap_qtl(X, y, seed=1)
    assert res.pip[0] == 0.0 and res.pip[4] > 0.9


def test_source_package_holds_what_the_readme_runs(tmp_path) -> None:
    root = Path(__file__).resolve().parents[1]
    if not (root / "MANIFEST.in").exists():
        pytest.skip("not run from the source tree")
    pytest.importorskip("setuptools", minversion="77")
    src = tmp_path / "src"
    shutil.copytree(root, src, ignore=shutil.ignore_patterns(".git", "build", "dist", "*.egg-info", "__pycache__", "*.so"))
    subprocess.run([sys.executable, "-c", f"from setuptools.build_meta import build_sdist; build_sdist({str(tmp_path)!r})"], cwd=src, check=True, capture_output=True)
    with tarfile.open(next(tmp_path.glob("*.tar.gz"))) as tf:
        names = {n.split("/", 1)[-1] for n in tf.getnames()}
    assert {"benchmarks/reproduce.py", "benchmarks/reproduce_public.py", "METHOD.md", "CHANGELOG.md"} <= names
