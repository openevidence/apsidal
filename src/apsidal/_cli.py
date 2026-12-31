"""Complete production CLI for APSIDAL (`finemap`, `multi-ancestry`, `coloc`, `link-genes`, `finemap-qtl`, `pbx-info`, `--version`)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ._insample import fill_missing_genotypes


def _load_matrix(path: str) -> np.ndarray:
    p = Path(path)
    if p.suffix.lower() == ".npy":
        return np.asarray(np.load(p), dtype=np.float64)
    if p.suffix.lower() == ".npz":
        with np.load(p) as d:
            return np.asarray(d[d.files[0]], dtype=np.float64)
    delim = "," if p.suffix.lower() == ".csv" else None
    return np.asarray(np.loadtxt(p, delimiter=delim, dtype=np.float64), dtype=np.float64)


def _load_ld_and_variants(path: str) -> tuple[np.ndarray, list[dict[str, Any]] | None]:
    import apsidal

    p = Path(path)
    low = p.name.lower()
    if low.endswith(".bcor"):
        bc = apsidal.read_bcor(p)
        return bc["R"], bc["variants"]
    if low.endswith(".bed") or p.with_suffix(".bed").exists():
        plk = apsidal.read_plink(p)
        X = fill_missing_genotypes(plk["X"])
        Xc = X - X.mean(axis=0, keepdims=True)
        sd = np.maximum(np.sqrt(np.mean(Xc * Xc, axis=0, keepdims=True)), 1e-12)
        Xn = Xc / sd
        R = (Xn.T @ Xn) / float(max(Xn.shape[0], 1))
        np.fill_diagonal(R, 1.0)
        return R, plk["variants"]
    return apsidal.read_ld(p), None


def _known(se: np.ndarray) -> np.ndarray | None:
    return se if np.any(np.isfinite(se)) else None


def _load_sumstats_for_ld(ss_path: str, ld_path: str) -> tuple[np.ndarray, np.ndarray, list[str], list[dict[str, Any]] | None, np.ndarray | None, np.ndarray | None]:
    """z, R, names, variants, sample sizes, standard errors"""
    import apsidal

    ss = apsidal.read_sumstats(ss_path)
    R, ld_vars = _load_ld_and_variants(ld_path)
    if ld_vars is not None:
        hm = apsidal.harmonize_sumstats_ld(ss, ld_vars, R)
        # without the frequencies of the panel: they differ between ancestries, and would not tell the strand when files are matched to each other
        variants = [{k: x for k, x in v.items() if k != "eaf"} for v in hm["variants"]]
        return hm["z"], hm["R"], hm["variant_ids"], variants, hm["n"], _known(hm["se"])
    if len(ss["z"]) != len(R):
        raise ValueError(
            f"{ss_path} has {len(ss['z'])} variants and {ld_path} {len(R)}; an LD matrix without variant names must list the same variants in the same order"
        )
    return ss["z"], R, ss["variant_ids"], ss["variants"], ss["n"], _known(ss["se"])


def _align(files: list[tuple[Any, ...]], keep_all: bool) -> dict[str, Any]:
    """Bring several (z, R, ids, variants, n, se) to one list of variants, each with one effect allele.

    Files are matched by position and alleles (by name if there is no position). keep_all: every variant of any file, NaN where a file
    lacks it; otherwise only those that all files have.
    """
    from ._io import _match_allele_sign, _norm_chr

    merged: list[dict[str, Any]] = []
    ids: list[str] = []
    at: dict[Any, list[int]] = {}
    maps: list[dict[int, tuple[int, float]]] = []  # for every file: place in the merged list -> place in the file, sign
    for _, _, vids, variants, *_ in files:
        m: dict[int, tuple[int, float]] = {}
        for i, v in enumerate(variants):
            chrom = _norm_chr(v.get("chr", ""))
            key = (chrom, int(v["pos"])) if chrom else str(vids[i])
            for k in at.get(key, ()):
                sign = None if k in m else _match_allele_sign(
                    str(v.get("ref", "")), str(v.get("alt", "")), str(merged[k].get("ref", "")), str(merged[k].get("alt", "")),
                    eaf_ss=v.get("eaf"), eaf_ld=merged[k].get("eaf"),
                )
                if sign is not None:
                    m[k] = (i, float(sign))
                    break
            else:
                at.setdefault(key, []).append(len(merged))
                m[len(merged)] = (i, 1.0)
                merged.append(v)
                ids.append(str(vids[i]))
        maps.append(m)
    use = [k for k in range(len(merged)) if keep_all or all(k in m for m in maps)]
    if not use:
        raise ValueError("the files have no variant in common")
    out: dict[str, Any] = {"z": [], "R": [], "n": [], "se": [], "variants": [merged[k] for k in use], "ids": [ids[k] for k in use]}
    for (z, R, _, _, n, se), m in zip(files, maps):
        here = [a for a, k in enumerate(use) if k in m]
        src = [m[use[a]][0] for a in here]
        sign = np.array([m[use[a]][1] for a in here])
        zu = np.full(len(use), np.nan)
        zu[here] = np.asarray(z, dtype=np.float64)[src] * sign
        Ru = np.eye(len(use))
        Ru[np.ix_(here, here)] = np.asarray(R)[np.ix_(src, src)] * np.outer(sign, sign)
        out["z"].append(zu)
        out["R"].append(Ru)
        for name, values in (("n", n), ("se", se)):
            full = None
            if values is not None:
                full = np.full(len(use), np.nan)
                full[here] = np.asarray(values, dtype=np.float64)[src]
            out[name].append(full)
    return out


def _fm_json_dict(res: Any, variants: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "pip": res.pip.tolist(),
        "beta_mean": res.beta_mean.tolist(),  # z-score scale; times se: per allele
        "se": None if res.se is None else [float(s) if np.isfinite(s) else None for s in res.se],
        "lbf": res.lbf.tolist(),
        "sigma2": float(res.sigma2),
        "converged": bool(res.converged),
        "variant_ids": res.variant_ids,
        "positions": [int(v.get("pos", i)) for i, v in enumerate(variants)] if variants else None,
        "n_credible_sets": len(res.credible_sets),
        **({"gene_name": res.diagnostics["pbx"]["gene_name"]} if isinstance(res.diagnostics, dict) and isinstance(res.diagnostics.get("pbx"), dict) and "gene_name" in res.diagnostics["pbx"] else {}),
        "credible_sets": res.credible_sets,
        "withheld_credible_sets": res.withheld_credible_sets,
        "diagnostics": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in res.diagnostics.items()},
    }


def main(argv: Sequence[str] | None = None) -> int:
    import apsidal

    ap = argparse.ArgumentParser(prog="apsidal", description="APSIDAL Bayesian fine-mapping, colocalization, & V2G CLI")
    ap.add_argument("--version", action="version", version=f"apsidal {apsidal.__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("pbx-info", help="Inspect a local or HTTP(S) .pbx file")
    p_info.add_argument("pbx")

    p_fm = sub.add_parser("finemap", help="Single-locus Bayesian fine-mapping from sumstats + LD")
    p_fm.add_argument("--sumstats", required=True)
    p_fm.add_argument("--ld", required=True)
    p_fm.add_argument("--out", required=True)
    p_fm.add_argument("--coverage", type=float, default=0.95)
    p_fm.add_argument("--finngen", action="store_true")
    p_fm.add_argument("--gentropy", action="store_true")
    p_fm.add_argument("--study-id", default="APSIDAL_STUDY")
    p_fm.add_argument("--n-threads", type=int, default=None)
    p_fm.add_argument("--seed", type=int, default=1)

    p_ma = sub.add_parser("multi-ancestry", help="Multi-ancestry joint Bayesian fine-mapping")
    p_ma.add_argument("--sumstats", nargs="+", required=True)
    p_ma.add_argument("--ld", nargs="+", required=True)
    p_ma.add_argument("--out", required=True)
    p_ma.add_argument("--coverage", type=float, default=0.95)
    p_ma.add_argument("--n-threads", type=int, default=None)
    p_ma.add_argument("--seed", type=int, default=1)

    p_co = sub.add_parser("coloc", help="Pairwise empirical-Bayes colocalization")
    p_co.add_argument("--sumstats1", required=True)
    p_co.add_argument("--sumstats2", required=True)
    p_co.add_argument("--ld", required=True)
    p_co.add_argument("--ld2", default=None)
    p_co.add_argument("--out", required=True)
    p_co.add_argument("--share", type=float, default=0.1)
    p_co.add_argument("--n-threads", type=int, default=None)
    p_co.add_argument("--seed", type=int, default=1)

    p_lg = sub.add_parser("link-genes", help="Noisy-OR variant-to-gene (V2G) linking from fine-mapping JSON")
    p_lg.add_argument("--finemap-json", required=True)
    p_lg.add_argument("--genes", required=True)
    p_lg.add_argument("--out", required=True)

    p_qtl = sub.add_parser("finemap-qtl", help="Cis-eQTL fine-mapping directly from a .pbx expression file or matrix")
    p_qtl.add_argument("--genotypes", required=True)
    p_qtl.add_argument("--pbx", required=True)
    p_qtl.add_argument("--gene", required=True)
    p_qtl.add_argument("--donor-col", default=None)
    p_qtl.add_argument("--sample-ids", "--donors", "--donors-file", dest="sample_ids", default=None)
    p_qtl.add_argument("--cell-type-col", default=None)
    p_qtl.add_argument("--cell-type", default=None)
    p_qtl.add_argument("--covariate-cols", nargs="*", default=None)
    p_qtl.add_argument("--aggregate", default="log1p_cpm")
    p_qtl.add_argument("--rank-int", action="store_true")
    p_qtl.add_argument("--n-threads", type=int, default=None)
    p_qtl.add_argument("--seed", type=int, default=1)
    p_qtl.add_argument("--out", default=None)

    args = ap.parse_args(argv)

    if args.cmd == "pbx-info":
        print(json.dumps(apsidal.pbx_summary(args.pbx), indent=2, default=str))
        return 0

    if args.cmd == "finemap":
        z, R, vids, vmeta, n_arr, se = _load_sumstats_for_ld(args.sumstats, args.ld)
        res = apsidal.finemap(
            z, R, n=n_arr, se=se, coverage=args.coverage, variant_ids=vids,
            n_threads=args.n_threads, seed=args.seed,
        )
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        json_p = out_p if out_p.suffix.lower() == ".json" else Path(f"{out_p}.json")
        json_p.write_text(json.dumps(_fm_json_dict(res, vmeta), indent=2) + "\n", encoding="utf-8")
        if args.finngen:
            res.to_finngen(out_p.with_suffix("") if out_p.suffix.lower() == ".json" else out_p, variants_meta=vmeta)
        if args.gentropy:
            gt_p = out_p.with_suffix(".parquet") if out_p.suffix.lower() == ".json" else Path(f"{out_p}.parquet")
            res.to_gentropy_parquet(gt_p, study_id=args.study_id)
        return 0

    if args.cmd == "multi-ancestry":
        if len(args.sumstats) != len(args.ld):
            raise ValueError("--sumstats and --ld must receive the same number of files")
        al = _align([_load_sumstats_for_ld(sp, lp) for sp, lp in zip(args.sumstats, args.ld)], keep_all=True)
        vmeta_ref = al["variants"]
        res = apsidal.finemap_multi_ancestry(
            al["z"], al["R"], coverage=args.coverage, variant_ids=al["ids"],
            n_list=al["n"] if all(x is not None for x in al["n"]) else None,
            se_list=al["se"] if all(x is not None for x in al["se"]) else None,
            n_threads=args.n_threads, seed=args.seed,
        )
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(_fm_json_dict(res, vmeta_ref), indent=2) + "\n", encoding="utf-8")
        return 0

    if args.cmd == "coloc":
        al = _align([_load_sumstats_for_ld(args.sumstats1, args.ld), _load_sumstats_for_ld(args.sumstats2, args.ld2 or args.ld)], keep_all=False)
        (z1, z2), (R1, R2), (n1, n2), vids1 = al["z"], al["R"], al["n"], al["ids"]
        res = apsidal.coloc(
            z1, z2, R1, R2=(R2 if args.ld2 else None), n1=n1, n2=n2,
            share=args.share, variant_ids=vids1, n_threads=args.n_threads, seed=args.seed,
        )
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pp_h0": res.pp_h0, "pp_h1": res.pp_h1, "pp_h2": res.pp_h2,
            "pp_h3": res.pp_h3, "pp_h4": res.pp_h4,
            "rho_overlap": res.rho_overlap, "priors": res.priors,
            "variant_ids": res.variant_ids,
            "snp_pp_h4": res.snp_pp_h4.tolist(),
            "signal_pairs": [
                {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in sp.items()}
                for sp in res.signal_pairs
            ],
        }
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return 0

    if args.cmd == "link-genes":
        fm = json.loads(Path(args.finemap_json).read_text(encoding="utf-8"))
        pip = np.asarray(fm["pip"], dtype=np.float64)
        positions = np.asarray(fm["positions"] if fm.get("positions") is not None else np.arange(len(pip)), dtype=np.float64)
        lines = [ln.strip() for ln in Path(args.genes).read_text(encoding="utf-8").splitlines() if ln.strip()]
        hdr = [h.lower() for h in lines[0].split("\t")]
        i_g = hdr.index("gene")
        i_tss = hdr.index("tss")
        i_st = hdr.index("start") if "start" in hdr else -1
        i_en = hdr.index("end") if "end" in hdr else -1
        genes_in = []
        for ln in lines[1:]:
            toks = ln.split("\t")
            g_d: dict[str, Any] = {
                "gene_id": toks[i_g],
                "tss": float(toks[i_tss]),
                "start": float(toks[i_st]) if i_st >= 0 else float(toks[i_tss]),
                "end": float(toks[i_en]) if i_en >= 0 else float(toks[i_tss]),
            }
            genes_in.append(g_d)
        from types import SimpleNamespace
        fm_obj = SimpleNamespace(pip=pip, credible_sets=fm.get('credible_sets', []))
        v2g = apsidal.link_genes(fm_obj, positions, genes_in)
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(v2g, indent=2, default=str) + "\n", encoding="utf-8")
        return 0

    if args.cmd == "finemap-qtl":
        if str(args.genotypes).endswith(".bed") or Path(args.genotypes).with_suffix(".bed").exists():
            X = apsidal.read_plink(args.genotypes)["X"]
        else:
            X = _load_matrix(args.genotypes)
        s_ids = None
        if args.sample_ids is not None:
            s_ids = [ln.strip() for ln in Path(args.sample_ids).read_text(encoding="utf-8").splitlines() if ln.strip()]
        res = apsidal.finemap_qtl(
            X, args.pbx, gene=args.gene, donor_col=args.donor_col, sample_ids=s_ids,
            cell_type_col=args.cell_type_col, cell_type=args.cell_type,
            covariate_cols=[c.strip() for item in args.covariate_cols for c in item.split(',') if c.strip()] if args.covariate_cols else None, aggregate=args.aggregate,
            rank_int=args.rank_int, n_threads=args.n_threads, seed=args.seed,
        )
        payload = _fm_json_dict(res)
        txt = json.dumps(payload, indent=2)
        if args.out:
            Path(args.out).write_text(txt + "\n", encoding="utf-8")
        else:
            print(txt)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
