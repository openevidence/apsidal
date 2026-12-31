#!/usr/bin/env python3
"""Self-contained public reproducibility & verification script for APSIDAL.

Tests the installed `apsidal` package end-to-end on clean, deterministic synthetic
loci covering all major workflows (no external downloads, no private paths):
  1. Single-locus fine-mapping under mismatched finite-sample LD + allele flips
  2. Pure-null calibration (Gaussian nulls across exact & identity LD)
  3. Multi-ancestry fine-mapping (`finemap_multi_ancestry`)
  4. Pairwise colocalization (`coloc`: shared, high-LD distinct, correlated null)
  5. Individual-level cis-eQTL fine-mapping (`finemap_qtl`) & in-sample LD (`finemap_insample`)
  6. Multi-cohort rounded-input + outlier-typo inference (`fit_cohorts`, `coloc_cohorts`)
  7. Variant-to-gene linking (`link_genes`)
  8. Exact invariances (repeat, multi-thread, permutation, sign-flip, trait-swap)

Usage:
    python3 reproduce_public.py [--out summary.json]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import apsidal


def _block_ar1_ld(p: int, rho: float = 0.82, n_blocks: int = 3) -> np.ndarray:
    """Create a realistic positive-definite block-AR(1) LD correlation matrix."""
    R = np.zeros((p, p), dtype=np.float64)
    edges = np.linspace(0, p, n_blocks + 1, dtype=int)
    for b in range(n_blocks):
        a, c = int(edges[b]), int(edges[b + 1])
        m = c - a
        R[a:c, a:c] = rho ** np.abs(np.subtract.outer(np.arange(m), np.arange(m)))
    np.fill_diagonal(R, 1.0)
    return R


def _sample_panel_ld(R_pop: np.ndarray, n_ref: int, rng: np.random.Generator) -> np.ndarray:
    """Draw a finite-sample external reference LD matrix from population LD."""
    p = R_pop.shape[0]
    L = np.linalg.cholesky(R_pop + 1e-8 * np.eye(p))
    X = rng.standard_normal((n_ref, p)) @ L.T
    X -= X.mean(axis=0, keepdims=True)
    X /= np.maximum(X.std(axis=0, keepdims=True), 1e-12)
    R_hat = (X.T @ X) / float(n_ref)
    R_hat = 0.5 * (R_hat + R_hat.T)
    np.fill_diagonal(R_hat, 1.0)
    return R_hat


def _cs_contains(credible_sets: list[dict[str, Any]], variant: int) -> bool:
    for cs in credible_sets:
        members = cs.get("indices", cs.get("variants", []))
        if variant in [int(j) for j in members]:
            return True
    return False


def _sanitize_json(obj: Any) -> Any:
    """Ensure strict RFC 8259 JSON (no NaN/Infinity literals)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def run_suite() -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(20260401)
    p = 80
    R_pop = _block_ar1_ld(p, rho=0.82, n_blocks=3)
    L_pop = np.linalg.cholesky(R_pop + 1e-8 * np.eye(p))

    # 1. Mismatched-LD + allele-flip fine-mapping (5 loci, 2 causals each)
    fm_hits = fm_cs = fm_cov = fm_low_purity = 0
    fm_sizes: list[int] = []
    c_a, c_b = 15, 60
    for i in range(5):
        z = 8.5 * R_pop[:, c_a] - 7.5 * R_pop[:, c_b] + L_pop @ rng.standard_normal(p)
        R_ref = _sample_panel_ld(R_pop, n_ref=400, rng=rng)
        z_obs = z.copy()
        z_obs[c_a + 1] *= -1.0  # allele flip on a strong LD neighbor
        res = apsidal.finemap(z_obs, R_ref, seed=i + 1)
        truth = {c_a, c_b}
        found: set[int] = set()
        for cs in res.credible_sets:
            fm_cs += 1
            idx = [int(x) for x in cs["indices"]]
            fm_sizes.append(len(idx))
            if float(cs.get("purity", 1.0)) < 0.5:
                fm_low_purity += 1
            hit = truth.intersection(idx)
            if hit:
                fm_cov += 1
                found.update(hit)
        fm_hits += len(found)

    finemap_out = {
        "n_loci": 5,
        "causal_recall": round(fm_hits / 10.0, 4),
        "cs_coverage": round(fm_cov / max(fm_cs, 1), 4),
        "median_cs_size": float(np.median(fm_sizes)) if fm_sizes else 0.0,
        "low_purity_cs_count": fm_low_purity,
    }
    assert finemap_out["causal_recall"] >= 0.8, finemap_out
    assert finemap_out["cs_coverage"] >= 0.8, finemap_out

    # 2. Pure-null calibration (exact LD + identity LD)
    null_fp_ar = 0
    for i in range(8):
        z0 = L_pop @ rng.standard_normal(p)
        if len(apsidal.finemap(z0, R_pop, seed=i + 1).credible_sets) > 0:
            null_fp_ar += 1
    null_fp_id = 0
    I200 = np.eye(200, dtype=np.float64)
    for i in range(4):
        if len(apsidal.finemap(rng.standard_normal(200), I200, seed=i + 1).credible_sets) > 0:
            null_fp_id += 1
    null_out = {"ar1_null_fp": null_fp_ar, "ar1_trials": 8, "identity_p200_null_fp": null_fp_id, "identity_trials": 4}
    assert null_fp_ar == 0 and null_fp_id == 0, null_out

    # 3. Multi-ancestry joint fine-mapping (3 cohorts with distinct LD)
    R_eur = _block_ar1_ld(p, rho=0.88, n_blocks=3)
    R_eas = _block_ar1_ld(p, rho=0.78, n_blocks=4)
    R_afr = _block_ar1_ld(p, rho=0.55, n_blocks=5)
    z_eur = 6.5 * R_eur[:, c_a] + np.linalg.cholesky(R_eur) @ rng.standard_normal(p)
    z_eas = 6.0 * R_eas[:, c_a] + np.linalg.cholesky(R_eas) @ rng.standard_normal(p)
    z_afr = 5.5 * R_afr[:, c_a] + np.linalg.cholesky(R_afr) @ rng.standard_normal(p)
    ma_res = apsidal.finemap_multi_ancestry([z_eur, z_eas, z_afr], [R_eur, R_eas, R_afr], seed=1)
    multi_anc_out = {
        "causal_recovered": _cs_contains(ma_res.credible_sets, c_a),
        "causal_pip": round(float(ma_res.pip[c_a]), 4),
        "n_cs": len(ma_res.credible_sets),
    }
    assert multi_anc_out["causal_recovered"] and multi_anc_out["causal_pip"] > 0.8, multi_anc_out

    # 4. Pairwise colocalization (shared vs high-LD distinct vs correlated null)
    z_t1 = 8.5 * R_pop[:, 20] + L_pop @ rng.standard_normal(p)
    z_t2_shared = 8.0 * R_pop[:, 20] + L_pop @ rng.standard_normal(p)
    z_t2_distinct = 8.5 * R_pop[:, 21] + L_pop @ rng.standard_normal(p)  # r = 0.82 neighbor
    e1 = L_pop @ rng.standard_normal(p)
    e2 = 0.7 * e1 + math.sqrt(1.0 - 0.49) * (L_pop @ rng.standard_normal(p))
    c_sh = apsidal.coloc(z_t1, z_t2_shared, R_pop, seed=1)
    c_di = apsidal.coloc(z_t1, z_t2_distinct, R_pop, seed=1)
    c_nu = apsidal.coloc(e1, e2, R_pop, seed=1)
    coloc_out = {
        "shared_pp_h4": round(float(c_sh.pp_h4), 4),
        "highld_distinct_pp_h3": round(float(c_di.pp_h3), 4),
        "highld_distinct_pp_h4": round(float(c_di.pp_h4), 4),
        "corr_null_pp_h0": round(float(c_nu.pp_h0), 4),
        "corr_null_pp_h4": round(float(c_nu.pp_h4), 4),
    }
    assert c_sh.pp_h4 > 0.8 and c_di.pp_h3 > 0.5 and c_nu.pp_h0 > 0.8, coloc_out

    # 5. Individual-level cis-eQTL (`finemap_qtl`) & exact in-sample LD (`finemap_insample`)
    X_geno = rng.standard_normal((320, p)) @ L_pop.T
    cov_mat = rng.standard_normal((320, 2))
    y_expr = 0.75 * X_geno[:, c_a] - 0.65 * X_geno[:, c_b] + 0.5 * cov_mat[:, 0] + rng.standard_normal(320)
    qtl_res = apsidal.finemap_qtl(X_geno, y_expr, covariates=cov_mat, seed=1)
    qtl_null = apsidal.finemap_qtl(X_geno, rng.standard_normal(320), covariates=cov_mat, seed=1)
    z_ins = 8.0 * R_pop[:, c_a] - 7.5 * R_pop[:, c_b] + L_pop @ rng.standard_normal(p)
    ins_res = apsidal.finemap_insample(z_ins, R_pop, seed=1)
    insample_qtl_out = {
        "qtl_both_recovered": _cs_contains(qtl_res.credible_sets, c_a) and _cs_contains(qtl_res.credible_sets, c_b),
        "qtl_null_cs": len(qtl_null.credible_sets),
        "insample_both_recovered": _cs_contains(ins_res.credible_sets, c_a) and _cs_contains(ins_res.credible_sets, c_b),
    }
    assert insample_qtl_out["qtl_both_recovered"] and insample_qtl_out["qtl_null_cs"] == 0 and insample_qtl_out["insample_both_recovered"], insample_qtl_out

    # 6. Multi-cohort rounded + typo-outlier (`fit_cohorts`, `coloc_cohorts`)
    z_round = np.round(8.5 * R_pop[:, c_a] + L_pop @ rng.standard_normal(p), 2)
    z_round[c_b] = 22.0  # +22 SD isolated summary-statistic typo
    d_vec = np.full(p, 120.0)
    coh_a = apsidal.fit_cohorts([apsidal.Same(np.arange(p), z_round, d_vec, R_pop)], p, seed=1)
    z_b_coh = np.round(8.0 * R_pop[:, c_a] + L_pop @ rng.standard_normal(p), 2)
    coh_b = apsidal.fit_cohorts([apsidal.Same(np.arange(p), z_b_coh, d_vec, R_pop)], p, seed=1)
    pp_coh = apsidal.coloc_cohorts(coh_a, coh_b, p)
    cohorts_out = {
        "causal_in_cs": _cs_contains(coh_a["sets"], c_a),
        "causal_pip": round(float(coh_a["pip"][c_a]), 4),
        "typo_in_cs": _cs_contains(coh_a["sets"], c_b),
        "typo_pip": round(float(coh_a["pip"][c_b]), 4),
        "coloc_cohorts_max_pp": round(float(np.max(pp_coh)), 4) if pp_coh.size else 0.0,
    }
    assert cohorts_out["causal_in_cs"] and (not cohorts_out["typo_in_cs"]) and coh_a["pip"][c_b] < 0.1 and pp_coh.size > 0 and float(np.max(pp_coh)) > 0.8, cohorts_out

    # 7. Variant-to-gene linking (`link_genes`)
    vpos = np.arange(p, dtype=np.int64) * 5_000 + 1_000_000
    genes = [
        {"gene_id": "GENE_TARGET", "tss": int(vpos[c_a]), "start": int(vpos[c_a]), "end": int(vpos[c_a] + 20_000)},
        {"gene_id": "GENE_DISTAL", "tss": int(vpos[c_b]), "start": int(vpos[c_b]), "end": int(vpos[c_b] + 20_000)},
    ]
    fm_v2g = apsidal.finemap(8.5 * R_pop[:, c_a] + L_pop @ rng.standard_normal(p), R_pop, seed=1)
    v2g = apsidal.link_genes(fm_v2g, variant_pos=vpos, genes=genes)
    top_gene = v2g["gene_scores"][0]["gene_id"]
    v2g_out = {"top_gene": top_gene, "top_score": round(float(v2g["gene_scores"][0]["posterior"]), 4)}
    assert top_gene == "GENE_TARGET", v2g_out

    # 8. Exact invariances (repeat, 1t vs 4t, permutation, sign-flip, role-swap)
    z_inv = 8.0 * R_pop[:, c_a] - 7.0 * R_pop[:, c_b] + L_pop @ rng.standard_normal(p)
    r_1t = apsidal.finemap(z_inv, R_pop, n_threads=1, seed=7)
    r_1t_rep = apsidal.finemap(z_inv, R_pop, n_threads=1, seed=7)
    r_4t = apsidal.finemap(z_inv, R_pop, n_threads=4, seed=7)
    perm = rng.permutation(p)
    inv_perm = np.argsort(perm)
    sgn = rng.choice([-1.0, 1.0], p)
    r_perm = apsidal.finemap(z_inv[perm], R_pop[np.ix_(perm, perm)], n_threads=1, seed=7)
    r_sign = apsidal.finemap(z_inv * sgn, R_pop * np.outer(sgn, sgn), n_threads=1, seed=7)
    c_ab = apsidal.coloc(z_t1, z_t2_shared, R_pop, seed=7)
    c_ba = apsidal.coloc(z_t2_shared, z_t1, R_pop, seed=7)

    inv_out = {
        "repeat_max_dpip": float(np.max(np.abs(r_1t.pip - r_1t_rep.pip))),
        "threads_1vs4_max_dpip": float(np.max(np.abs(r_1t.pip - r_4t.pip))),
        "perm_max_dpip": float(np.max(np.abs(r_perm.pip[inv_perm] - r_1t.pip))),
        "sign_max_dpip": float(np.max(np.abs(r_sign.pip - r_1t.pip))),
        "coloc_swap_dh4": abs(float(c_ab.pp_h4) - float(c_ba.pp_h4)),
    }
    assert inv_out["repeat_max_dpip"] == 0.0, inv_out
    assert inv_out["threads_1vs4_max_dpip"] < 1e-12, inv_out
    assert inv_out["perm_max_dpip"] == 0.0, inv_out
    assert inv_out["sign_max_dpip"] == 0.0, inv_out
    assert inv_out["coloc_swap_dh4"] < 1e-12, inv_out

    return _sanitize_json({
        "apsidal_version": apsidal.__version__,
        "wall_s": round(time.perf_counter() - t0, 2),
        "finemap_mismatched_flip": finemap_out,
        "null_calibration": null_out,
        "multi_ancestry": multi_anc_out,
        "coloc": coloc_out,
        "insample_and_qtl": insample_qtl_out,
        "cohorts": cohorts_out,
        "link_genes": v2g_out,
        "invariances": inv_out,
    })


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Public self-contained reproducibility check for APSIDAL.")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON summary output path.")
    args = ap.parse_args(argv)

    summary = run_suite()
    print(f"APSIDAL {summary['apsidal_version']} public reproducibility check PASSED in {summary['wall_s']:.2f} s")
    for section, vals in summary.items():
        if isinstance(vals, dict):
            print(f"  {section:24s}: " + ", ".join(f"{k}={v}" for k, v in vals.items()))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Wrote strict JSON summary to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
