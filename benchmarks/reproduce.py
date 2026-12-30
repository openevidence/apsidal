#!/usr/bin/env python3
"""One-command reproducible open benchmark & 5-class null verification suite for APSIDAL.

Usage:
  Offline quick verification (<60 s, zero downloads):
    python3 benchmarks/reproduce.py --quick [--out results.json]

  Full open benchmark suite (downloads public 1000 Genomes / GWAS Catalog / Ensembl data
  into --data-dir and optionally compares head-to-head against R susieR if installed):
    python3 benchmarks/reproduce.py --all --data-dir ./data [--out results.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

import apsidal


# Official public HTTPS endpoints for --all mode (zero private paths or credentials)
PUBLIC_ENDPOINTS = {
    "gwas_catalog_lipids_ldlr": (
        "https://www.ebi.ac.uk/gwas/rest/api/singleNucleotidePolymorphisms/rs6511720/associations?projection=associationBySnp"
    ),
    "ensembl_grch38_ldlr_region": (
        "https://rest.ensembl.org/overlap/region/human/19:10900000-11350000?feature=gene;content-type=application/json"
    ),
    "1kg_grch38_chr19_readme": (
        "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV/README_1kGP_3202_phased_panel.txt"
    ),
}


def _det_seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "little")


def _auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    y_ord = y[order]
    tp = np.cumsum(y_ord == 1, dtype=np.float64)
    fp = np.cumsum(y_ord == 0, dtype=np.float64)
    prec = tp / np.maximum(tp + fp, 1.0)
    rec = tp / float(n_pos)
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0.0) + 0.5 * (diff == 0.0)))


def _make_ar_ld(p: int, rho: float = 0.85, n_blocks: int = 4) -> np.ndarray:
    R = np.zeros((p, p), dtype=np.float64)
    edges = np.linspace(0, p, n_blocks + 1, dtype=int)
    for b in range(n_blocks):
        a, c = int(edges[b]), int(edges[b + 1])
        m = c - a
        R[a:c, a:c] = rho ** np.abs(np.subtract.outer(np.arange(m), np.arange(m)))
    np.fill_diagonal(R, 1.0)
    return R


def _sim_sample_ld(R_pop: np.ndarray, n_ref: int, rng: np.random.Generator) -> np.ndarray:
    p = R_pop.shape[0]
    L = np.linalg.cholesky(R_pop + 1e-8 * np.eye(p))
    X = rng.standard_normal((n_ref, p)) @ L.T
    X -= X.mean(axis=0, keepdims=True)
    sd = np.maximum(np.std(X, axis=0, keepdims=True), 1e-12)
    X /= sd
    R_hat = (X.T @ X) / float(n_ref)
    R_hat = 0.5 * (R_hat + R_hat.T)
    np.fill_diagonal(R_hat, 1.0)
    return R_hat


def _fetch_public_cache(data_dir: Path, timeout_s: int = 20) -> dict[str, Any]:
    """Download & locally cache official public metadata into --data-dir."""
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {}
    for key, url in PUBLIC_ENDPOINTS.items():
        ext = ".json" if ("ensembl" in key or "gwas_catalog" in key) else ".txt"
        dest = data_dir / f"{key}{ext}"
        if dest.exists() and dest.stat().st_size > 0:
            manifest[key] = {"status": "cached", "path": str(dest), "bytes": dest.stat().st_size}
            continue
        req = urllib.request.Request(url, headers={"User-Agent": "apsidal-reproduce/0.20", "Accept": "application/json,text/plain"})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read()
            dest.write_bytes(raw)
            manifest[key] = {"status": "downloaded", "url": url, "path": str(dest), "bytes": len(raw)}
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            manifest[key] = {"status": "skipped_offline", "url": url, "error": str(exc)}
    return manifest


def _try_susier_baseline(z: np.ndarray, R: np.ndarray, n: int) -> dict[str, Any] | None:
    """Optional textbook susieR::susie_rss head-to-head when Rscript + susieR are installed."""
    rscript = shutil.which("Rscript")
    if rscript is None:
        return None
    check = subprocess.run(
        [rscript, "-e", "quit(status=ifelse(requireNamespace('susieR', quietly=TRUE), 0, 1))"],
        capture_output=True, text=True,
    )
    if check.returncode != 0:
        return None
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        np.savetxt(td_p / "z.txt", z, fmt="%.10g")
        np.savetxt(td_p / "R.txt", R, fmt="%.10g")
        r_code = (
            f"z <- scan('{td_p}/z.txt', quiet=TRUE); "
            f"R <- as.matrix(read.table('{td_p}/R.txt')); "
            f"fit <- susieR::susie_rss(z=z, R=R, n={int(n)}, L=10); "
            f"cat(paste(fit$pip, collapse=','), '\\n', length(fit$sets$cs), '\\n', sep='')"
        )
        run = subprocess.run([rscript, "-e", r_code], capture_output=True, text=True, timeout=60)
        if run.returncode != 0:
            return None
        lines = [ln.strip() for ln in run.stdout.strip().splitlines() if ln.strip()]
        pip = np.array([float(x) for x in lines[0].split(",")], dtype=np.float64)
        n_cs = int(lines[1]) if len(lines) > 1 else 0
        return {"pip": pip, "n_cs": n_cs}


def run_null_suite(quick: bool) -> dict[str, Any]:
    """Run all 5 mandatory null & invariance classes."""
    n_rep = 8 if quick else 20
    p = 60
    R = _make_ar_ld(p, rho=0.80, n_blocks=3)
    L = np.linalg.cholesky(R + 1e-8 * np.eye(p))
    rng = np.random.default_rng(_det_seed("apsidal_open_null_suite"))

    # Class 1: depth / uneven-n nulls across finemap, insample, qtl, fit_cohorts
    c1 = {"finemap_fp": 0, "insample_fp": 0, "qtl_fp": 0, "cohorts_fp": 0, "n_trials": n_rep}
    for i in range(n_rep):
        z = L @ rng.standard_normal(p)
        d = rng.uniform(50.0, 200.0, p)
        if len(apsidal.finemap(z, R, n=d * d, seed=i + 1).credible_sets) > 0:
            c1["finemap_fp"] += 1
        if len(apsidal.finemap_insample(z, R, seed=i + 1).credible_sets) > 0:
            c1["insample_fp"] += 1
        X = rng.standard_normal((300, p)) @ L.T
        y = rng.standard_normal(300)
        if len(apsidal.finemap_qtl(X, y, seed=i + 1).credible_sets) > 0:
            c1["qtl_fp"] += 1
        if len(apsidal.fit_cohorts([apsidal.Same(np.arange(p), z, d, R)], p, seed=i + 1)["sets"]) > 0:
            c1["cohorts_fp"] += 1

    # Class 2: shuffle (variant permutation & allele sign-flip invariance)
    z_sig = 8.0 * R[:, 12] - 6.5 * R[:, 44] + L @ rng.standard_normal(p)
    d_sig = rng.uniform(80.0, 150.0, p)
    perm = rng.permutation(p)
    inv_p = np.argsort(perm)
    sgn = rng.choice([-1.0, 1.0], p)

    fm0 = apsidal.finemap(z_sig, R, seed=1)
    fmp = apsidal.finemap(z_sig[perm], R[np.ix_(perm, perm)], seed=1)
    fms = apsidal.finemap(z_sig * sgn, R * np.outer(sgn, sgn), seed=1)
    co0 = apsidal.fit_cohorts([apsidal.Same(np.arange(p), z_sig, d_sig, R)], p, seed=1)
    cop = apsidal.fit_cohorts([apsidal.Same(np.arange(p), z_sig[perm], d_sig[perm], R[np.ix_(perm, perm)])], p, seed=1)
    cos = apsidal.fit_cohorts([apsidal.Same(np.arange(p), z_sig * sgn, d_sig, R * np.outer(sgn, sgn))], p, seed=1)
    c2 = {
        "finemap_perm_dpip": float(np.max(np.abs(fmp.pip[inv_p] - fm0.pip))),
        "finemap_sign_dpip": float(np.max(np.abs(fms.pip - fm0.pip))),
        "cohorts_perm_dpip": float(np.max(np.abs(cop["pip"][inv_p] - co0["pip"]))),
        "cohorts_sign_dpip": float(np.max(np.abs(cos["pip"] - co0["pip"]))),
    }

    # Class 3: 5-seed stability on real signal locus
    pips_fm = [(apsidal.finemap(z_sig, R, seed=s).pip >= 0.5).astype(int) for s in range(1, 6)]
    pips_co = [(apsidal.fit_cohorts([apsidal.Same(np.arange(p), z_sig, d_sig, R)], p, seed=s)["pip"] >= 0.5).astype(int) for s in range(1, 6)]
    c3 = {
        "seeds": 5,
        "finemap_pip50_flip_share": round(sum(int(np.sum(pips_fm[k] != pips_fm[0])) for k in range(1, 5)) / float(4 * p), 6),
        "cohorts_pip50_flip_share": round(sum(int(np.sum(pips_co[k] != pips_co[0])) for k in range(1, 5)) / float(4 * p), 6),
    }

    # Class 4: role_swap symmetry (coloc & multi-cohort order)
    z2 = 6.5 * R[:, 12] + L @ rng.standard_normal(p)
    col_ab = apsidal.coloc(z_sig, z2, R, seed=1)
    col_ba = apsidal.coloc(z2, z_sig, R, seed=1)
    ca = apsidal.Same(np.arange(p), z_sig, d_sig, R)
    cb = apsidal.Same(np.arange(p), z2, d_sig * 1.1, R)
    o_ab = apsidal.fit_cohorts([ca, cb], p, seed=1)
    o_ba = apsidal.fit_cohorts([cb, ca], p, seed=1)
    c4 = {
        "coloc_h4_swap_diff": abs(float(col_ab.pp_h4) - float(col_ba.pp_h4)),
        "cohorts_order_dpip": float(np.max(np.abs(o_ab["pip"] - o_ba["pip"]))),
    }

    # Class 5: structureless Identity-R across 3 sizes (p = 100, 500, 1500)
    sizes = (100, 500, 1500) if quick else (200, 800, 2000)
    c5: dict[str, int] = {}
    for ps in sizes:
        fps = 0
        Is = np.eye(ps, dtype=np.float64)
        for s in range(3 if quick else 5):
            zi = rng.standard_normal(ps)
            if len(apsidal.finemap(zi, Is, seed=s + 1).credible_sets) > 0:
                fps += 1
        c5[f"p{ps}_fp"] = fps

    return {"c1_depth": c1, "c2_shuffle": c2, "c3_seed": c3, "c4_role_swap": c4, "c5_structureless": c5}


def run_open_benchmarks(quick: bool, compare_susier: bool) -> dict[str, Any]:
    """Run open-protocol benchmarks across finemap, coloc, insample, qtl, cohorts, and V2G."""
    n_loci = 6 if quick else 20
    p = 100 if quick else 150
    R_pop = _make_ar_ld(p, rho=0.85, n_blocks=4)
    L_pop = np.linalg.cholesky(R_pop + 1e-8 * np.eye(p))
    rng = np.random.default_rng(_det_seed("apsidal_open_benchmarks"))

    # 1. Mismatched-LD + 1% allele-flip fine-mapping (with optional textbook susieR comparison)
    fm_hits = fm_cs = fm_cov = fm_null_fp = 0
    fm_y, fm_s = [], []
    sus_hits = sus_cs = 0
    sus_y, sus_s = [], []
    sus_avail = False
    for i in range(n_loci):
        c1, c2 = p // 4, (3 * p) // 4
        z = 8.0 * R_pop[:, c1] - 6.5 * R_pop[:, c2] + L_pop @ rng.standard_normal(p)
        # 1% allele flip on a non-causal variant + finite-sample reference LD (n_ref=400)
        R_ref = _sim_sample_ld(R_pop, 400, rng)
        flip_idx = (c1 + 3) % p
        z_obs = z.copy()
        z_obs[flip_idx] *= -1.0
        res = apsidal.finemap(z_obs, R_ref, seed=i + 1)
        truth = {c1, c2}
        y_vec = np.zeros(p, dtype=np.int64); y_vec[[c1, c2]] = 1
        fm_y.append(y_vec); fm_s.append(res.pip)
        found = set()
        for cs in res.credible_sets:
            fm_cs += 1
            hit = truth.intersection(cs["variants"])
            if hit:
                fm_cov += 1
                found.update(hit)
        fm_hits += len(found)
        # Null check
        z_null = L_pop @ rng.standard_normal(p)
        if len(apsidal.finemap(z_null, R_ref, seed=i + 100).credible_sets) > 0:
            fm_null_fp += 1
        if compare_susier and i < 5:
            sr = _try_susier_baseline(z_obs, R_ref, n=400)
            if sr is not None:
                sus_avail = True
                sus_y.append(y_vec); sus_s.append(sr["pip"])
                sus_cs += sr["n_cs"]
                sus_hits += int(sr["pip"][c1] >= 0.5) + int(sr["pip"][c2] >= 0.5)

    finemap_summary: dict[str, Any] = {
        "n_loci": n_loci,
        "recall": round(fm_hits / float(2 * n_loci), 4),
        "coverage": round(fm_cov / float(max(fm_cs, 1)), 4) if fm_cs else 1.0,
        "auprc": round(_auprc(np.concatenate(fm_y), np.concatenate(fm_s)), 4),
        "null_fp": fm_null_fp,
    }
    if compare_susier:
        if sus_avail:
            finemap_summary["susieR_rss_subset_auprc"] = round(_auprc(np.concatenate(sus_y), np.concatenate(sus_s)), 4)
        else:
            finemap_summary["susieR_rss"] = "skipped (install R + susieR: Rscript -e \"install.packages('susieR')\")"

    # 2. Colocalization (shared vs distinct vs null)
    col_y, col_h4 = [], []
    col_null_max_h4 = 0.0
    for i in range(n_loci):
        c1, c2 = p // 4, (3 * p) // 4
        z1 = 7.5 * R_pop[:, c1] + L_pop @ rng.standard_normal(p)
        z2_sh = 7.0 * R_pop[:, c1] + L_pop @ rng.standard_normal(p)
        z2_di = 7.0 * R_pop[:, c2] + L_pop @ rng.standard_normal(p)
        z2_nu = L_pop @ rng.standard_normal(p)
        col_y.append(1); col_h4.append(float(apsidal.coloc(z1, z2_sh, R_pop, seed=i + 1).pp_h4))
        col_y.append(0); col_h4.append(float(apsidal.coloc(z1, z2_di, R_pop, seed=i + 1).pp_h4))
        h4_n = float(apsidal.coloc(z1, z2_nu, R_pop, seed=i + 1).pp_h4)
        col_null_max_h4 = max(col_null_max_h4, h4_n)
    coloc_summary = {
        "n_pairs": 2 * n_loci,
        "auroc": round(_auroc(np.array(col_y), np.array(col_h4)), 4),
        "null_max_pp_h4": round(col_null_max_h4, 4),
    }

    # 3. In-sample crowded K=3 fine-mapping
    ins_hits = ins_cs = ins_cov = 0
    ins_y, ins_s = [], []
    for i in range(n_loci):
        cs_true = [p // 5, p // 2, (4 * p) // 5]
        z = 7.5 * R_pop[:, cs_true[0]] - 7.0 * R_pop[:, cs_true[1]] + 6.5 * R_pop[:, cs_true[2]] + L_pop @ rng.standard_normal(p)
        r_in = apsidal.finemap_insample(z, R_pop, seed=i + 1)
        yv = np.zeros(p, dtype=np.int64); yv[cs_true] = 1
        ins_y.append(yv); ins_s.append(r_in.pip)
        found = set()
        for cs in r_in.credible_sets:
            ins_cs += 1
            hit = set(cs_true).intersection(cs["variants"])
            if hit:
                ins_cov += 1
                found.update(hit)
        ins_hits += len(found)
    insample_summary = {
        "n_loci": n_loci,
        "recall": round(ins_hits / float(3 * n_loci), 4),
        "coverage": round(ins_cov / float(max(ins_cs, 1)), 4) if ins_cs else 1.0,
        "auprc": round(_auprc(np.concatenate(ins_y), np.concatenate(ins_s)), 4),
    }

    # 4. Individual-level cis-eQTL fine-mapping
    qtl_hits = qtl_cs = qtl_cov = qtl_null_fp = 0
    for i in range(n_loci):
        X = rng.standard_normal((350, p)) @ L_pop.T
        c1 = p // 3
        y = 0.7 * X[:, c1] + rng.standard_normal(350)
        rq = apsidal.finemap_qtl(X, y, seed=i + 1)
        for cs in rq.credible_sets:
            qtl_cs += 1
            if c1 in cs["variants"]:
                qtl_cov += 1; qtl_hits += 1
        if len(apsidal.finemap_qtl(X, rng.standard_normal(350), seed=i + 50).credible_sets) > 0:
            qtl_null_fp += 1
    qtl_summary = {
        "n_genes": n_loci,
        "recall": round(min(qtl_hits, n_loci) / float(n_loci), 4),
        "coverage": round(qtl_cov / float(max(qtl_cs, 1)), 4) if qtl_cs else 1.0,
        "null_fp": qtl_null_fp,
    }

    # 5. Multi-cohort rounded-input + outlier-typo inference (fit_cohorts)
    coh_hits = coh_cs = coh_cov = coh_typo_fp = 0
    for i in range(n_loci):
        c1 = p // 3
        typo = (2 * p) // 3
        z1 = 8.5 * R_pop[:, c1] + L_pop @ rng.standard_normal(p)
        z1_round = np.round(z1, 2)
        z1_round[typo] = 20.0  # +20 SD corrupted typo
        d1 = np.full(p, 120.0)
        co = apsidal.fit_cohorts([apsidal.Same(np.arange(p), z1_round, d1, R_pop)], p, seed=i + 1)
        for s in co["sets"]:
            coh_cs += 1
            if c1 in s["variants"]:
                coh_cov += 1; coh_hits += 1
            if typo in s["variants"]:
                coh_typo_fp += 1
    cohorts_summary = {
        "n_loci": n_loci,
        "recall": round(min(coh_hits, n_loci) / float(n_loci), 4),
        "coverage": round(coh_cov / float(max(coh_cs, 1)), 4) if coh_cs else 1.0,
        "typo_fp": coh_typo_fp,
    }

    # 6. Variant-to-Gene linking (link_genes)
    vpos = np.arange(p, dtype=np.int64) * 5_000 + 1_000_000
    g_tss = [1_000_000 + (p // 5) * 5_000, 1_000_000 + (p // 2) * 5_000, 1_000_000 + (4 * p // 5) * 5_000]
    g_names = ["GENE_A", "GENE_B", "GENE_C"]
    genes_list = [{"gene_id": gn, "tss": int(t), "start": int(t), "end": int(t + 25_000)} for gn, t in zip(g_names, g_tss)]
    v2g_hits = 0
    for i in range(n_loci):
        tg = i % 3
        c_idx = int((g_tss[tg] - 1_000_000) // 5_000)
        z = 8.0 * R_pop[:, c_idx] + L_pop @ rng.standard_normal(p)
        fm = apsidal.finemap(z, R_pop, seed=i + 1)
        lk = apsidal.link_genes(fm, variant_pos=vpos, genes=genes_list)
        ranked = lk.get("genes", lk.get("gene_scores", []))
        top_g = ranked[0].get("gene_id", ranked[0].get("gene")) if ranked else lk.get("top_gene")
        if top_g == g_names[tg]:
            v2g_hits += 1
    v2g_summary = {"n_loci": n_loci, "top1_recall": round(v2g_hits / float(n_loci), 4)}

    return {
        "finemap_mismatched_flip": finemap_summary,
        "coloc": coloc_summary,
        "finemap_insample_k3": insample_summary,
        "finemap_qtl": qtl_summary,
        "fit_cohorts_rounded_typo": cohorts_summary,
        "link_genes_v2g": v2g_summary,
    }


def _print_summary(report: dict[str, Any]) -> None:
    print(f"\n=== APSIDAL {report['apsidal_version']} Open Reproducibility Suite ({report['mode']}) ===")
    print(f"Wall time: {report['wall_s']:.2f} s\n")
    print(f"{'Benchmark / Check':<32} {'Summary'}")
    print("-" * 78)
    for k, v in report["benchmarks"].items():
        s = ", ".join(f"{mk}={mv}" for mk, mv in v.items())
        print(f"{k:<32} {s}")
    print("-" * 78)
    for k, v in report["null_classes"].items():
        s = ", ".join(f"{mk}={mv}" for mk, mv in v.items())
        print(f"{k:<32} {s}")
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reproduce APSIDAL open benchmarks and 5-class null calibration checks."
    )
    mode_grp = parser.add_mutually_exclusive_group(required=True)
    mode_grp.add_argument("--quick", action="store_true", help="Offline quick verification (<60 s, zero downloads).")
    mode_grp.add_argument("--all", action="store_true", help="Full open benchmark suite (downloads public datasets into --data-dir).")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"), help="Directory to cache downloaded public datasets (used with --all).")
    parser.add_argument("--out", type=Path, default=None, help="Optional output path to write results JSON.")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    public_cache: dict[str, Any] = {}
    if args.all:
        public_cache = _fetch_public_cache(args.data_dir)

    nulls = run_null_suite(quick=args.quick)
    benches = run_open_benchmarks(quick=args.quick, compare_susier=args.all)
    wall_s = round(time.perf_counter() - t0, 2)

    report: dict[str, Any] = {
        "apsidal_version": getattr(apsidal, "__version__", "0.20.0"),
        "mode": "quick" if args.quick else "all",
        "wall_s": wall_s,
        "benchmarks": benches,
        "null_classes": nulls,
    }
    if public_cache:
        report["public_downloads"] = public_cache

    _print_summary(report)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON results to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
