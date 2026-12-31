#!/usr/bin/env python3
"""Benchmarks and null checks of APSIDAL on simulated data.

Everything is simulated here, with block-structured LD: nothing is downloaded, and no file is read. For a quick check of every
main function see reproduce_public.py beside this script.

    python3 benchmarks/reproduce.py --quick [--out results.json]   # under a minute
    python3 benchmarks/reproduce.py --all [--out results.json]     # more and larger regions; also runs susieR if R and susieR are installed
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

import apsidal


N_STUDY = 50_000  # people in the simulated GWAS; its z-scores are drawn directly on the z scale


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


def _pure(sets: list[list[int]], R: np.ndarray) -> list[list[int]]:
    """Credible sets in which every pair of variants has |r| of at least 0.5 (susieR's min_abs_corr)."""
    return [s for s in sets if s and float(np.min(np.abs(R[np.ix_(s, s)]))) >= 0.5]


SUSIE_R = """
suppressPackageStartupMessages(library(susieR))
folder <- commandArgs(TRUE)[1]; n <- as.numeric(commandArgs(TRUE)[2]); loci <- as.integer(commandArgs(TRUE)[3]); show <- function(name, i, fit) {
  sets <- susie_get_cs(fit, coverage = 0.95, min_abs_corr = 0.5, Xcorr = R)$cs
  cat(name, i, paste(format(susie_get_pip(fit), digits = 10, scientific = TRUE, trim = TRUE), collapse = ","), paste(vapply(sets, function(s) paste(s - 1, collapse = ","), ""), collapse = ";"), sep = "|"); cat("\\n")
}
run <- function(z, R) susie_rss(z = z, R = R, n = n, L = 10, estimate_residual_variance = FALSE)
for (i in seq_len(loci) - 1) {
  z <- scan(file.path(folder, paste0("z", i, ".txt")), quiet = TRUE); R <- as.matrix(read.table(file.path(folder, paste0("R", i, ".txt")))); dimnames(R) <- NULL
  show("susie_rss", i, run(z, R))
  s <- min(max(estimate_s_rss(z, R, n = n), 0), 0.99)  # how much the LD disagrees with the z-scores
  show("susie_rss_estimate_s", i, run(z, (1 - s) * R + s * diag(length(z))))
  q <- kriging_rss(z, R, n = n)$conditional_dist; wrong <- which(q$logLR > 2 & abs(q$z) > 2)  # likely allele flips, as in susieR's vignette
  z[wrong] <- -z[wrong]; show("susie_rss_kriging", i, run(z, R))
}
"""


def _susier(loci: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, list[tuple[np.ndarray, list[list[int]]]]] | None:
    """PIPs and credible sets of susieR::susie_rss() for external LD, plain and with its two checks of the LD; None if it is not installed."""
    rscript = shutil.which("Rscript")
    if rscript is None or subprocess.run([rscript, "-e", "library(susieR)"], capture_output=True).returncode != 0:
        return None
    out: dict[str, list[tuple[np.ndarray, list[list[int]]]]] = {}
    with tempfile.TemporaryDirectory() as td:
        for i, (z, R) in enumerate(loci):
            np.savetxt(Path(td) / f"z{i}.txt", z, fmt="%.12g")
            np.savetxt(Path(td) / f"R{i}.txt", R, fmt="%.12g")
        (Path(td) / "run.R").write_text(SUSIE_R, encoding="utf-8")
        run = subprocess.run([rscript, str(Path(td) / "run.R"), td, str(N_STUDY), str(len(loci))], capture_output=True, text=True)
    if run.returncode != 0:
        raise RuntimeError(f"susieR failed: {run.stderr[-500:]}")
    for line in run.stdout.splitlines():
        name, _, pip, sets = line.split("|")
        out.setdefault(name, []).append((np.array(pip.split(","), dtype=np.float64), [[int(j) for j in s.split(",")] for s in sets.split(";") if s]))
    return out


def _score(results: list[tuple[np.ndarray, list[list[int]]]], truths: list[set[int]]) -> dict[str, float]:
    y = np.concatenate([[int(j in c) for j in range(len(pip))] for (pip, _), c in zip(results, truths)])
    found = sum(len(c & {j for s in sets for j in s}) for (_, sets), c in zip(results, truths))
    right = [bool(c & set(s)) for (_, sets), c in zip(results, truths) for s in sets]
    return {
        "recall": round(found / float(sum(map(len, truths))), 4),
        "coverage": round(float(np.mean(right)), 4) if right else 1.0,
        "auprc": round(_auprc(y, np.concatenate([pip for pip, _ in results])), 4),
        "n_sets": len(right),
    }


def run_null_suite(quick: bool) -> dict[str, Any]:
    """Checks without a signal, and of what must not change the result."""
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

    return {"no_signal": c1, "reordered_or_flipped": c2, "other_seeds": c3, "swapped_order": c4, "no_ld_no_signal": c5}


def run_open_benchmarks(quick: bool, compare_susier: bool) -> dict[str, Any]:
    """Benchmarks on simulated signals for each main function."""
    n_loci = 6 if quick else 20
    p = 100 if quick else 150
    R_pop = _make_ar_ld(p, rho=0.85, n_blocks=4)
    L_pop = np.linalg.cholesky(R_pop + 1e-8 * np.eye(p))
    rng = np.random.default_rng(_det_seed("apsidal_open_benchmarks"))

    # 1. LD from a separate panel of 400 people, and one flipped allele
    loci, truths, ours, null_fp = [], [], [], 0
    c1, c2 = p // 4, (3 * p) // 4
    for i in range(n_loci):
        z = 8.0 * R_pop[:, c1] - 6.5 * R_pop[:, c2] + L_pop @ rng.standard_normal(p)
        R_ref = _sim_sample_ld(R_pop, 400, rng)
        z[(c1 + 3) % p] *= -1.0
        res = apsidal.finemap(z, R_ref, seed=i + 1)
        loci.append((z, R_ref))
        truths.append({c1, c2})
        ours.append((res.pip, [[int(j) for j in s["indices"]] for s in res.credible_sets]))
        null_fp += len(apsidal.finemap(L_pop @ rng.standard_normal(p), R_ref, seed=i + 100).credible_sets) > 0
    finemap_summary: dict[str, Any] = {"n_loci": n_loci, **_score(ours, truths), "null_fp": null_fp}
    pure = _score([(pip, _pure(sets, R)) for (pip, sets), (_, R) in zip(ours, loci)], truths)
    finemap_summary.update({f"filtered_{k}": pure[k] for k in ("recall", "coverage", "n_sets")})  # without loosely linked sets, as susieR
    susie: dict[str, Any] = {}
    if compare_susier:
        fits = _susier(loci)
        susie = {k: _score(v, truths) for k, v in fits.items()} if fits else {"susieR": {"skipped": "needs R with the package susieR"}}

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
        **{f"  same loci, {k}": v for k, v in susie.items()},
        "coloc": coloc_summary,
        "finemap_insample_k3": insample_summary,
        "finemap_qtl": qtl_summary,
        "fit_cohorts_rounded_typo": cohorts_summary,
        "link_genes_v2g": v2g_summary,
    }


def _print_summary(report: dict[str, Any]) -> None:
    print(f"\n=== APSIDAL {report['apsidal_version']} on simulated data ({report['mode']}) ===")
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
        description="Benchmarks and null checks of APSIDAL on simulated data."
    )
    mode_grp = parser.add_mutually_exclusive_group(required=True)
    mode_grp.add_argument("--quick", action="store_true", help="Few, small regions (under a minute).")
    mode_grp.add_argument("--all", action="store_true", help="More and larger regions; also runs susieR if it is installed.")
    parser.add_argument("--out", type=Path, default=None, help="Optional output path to write results JSON.")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    nulls = run_null_suite(quick=args.quick)
    benches = run_open_benchmarks(quick=args.quick, compare_susier=args.all)
    wall_s = round(time.perf_counter() - t0, 2)

    report: dict[str, Any] = {
        "apsidal_version": apsidal.__version__,
        "mode": "quick" if args.quick else "all",
        "wall_s": wall_s,
        "benchmarks": benches,
        "null_classes": nulls,
    }
    _print_summary(report)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON results to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
