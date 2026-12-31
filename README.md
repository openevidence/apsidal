# APSIDAL

Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source computational biology stack.

**Statistical fine-mapping, multi-trait colocalization, single-cell eQTL mapping, and variant-to-gene linking built for mismatched LD.**

APSIDAL maps likely causal genetic variants from GWAS summary statistics, multi-ancestry cohorts, or individual-level genotypes without manual tuning knobs. It runs on CPU through NumPy, SciPy, and a portable multithreaded C++20 accelerator (with an automatic pure-Python fallback).

![Share of right credible sets, causal variants found, set size, AUPRC, false sets and time of APSIDAL, susieR, FINEMAP and CARMA](https://raw.githubusercontent.com/openevidence/apsidal/main/figures/fig1_finemap_robustness.png)

*When the LD panel does not match the study, most credible sets of APSIDAL still hold a causal variant, and those of the other tools mostly do not. The price is wider sets. We designed this simulation ourselves.*

## Why use APSIDAL

Out-of-sample linkage disequilibrium (LD) panels, allele flips, uneven per-variant sample sizes, and polygenic backgrounds routinely cause summary-statistic fine-mappers to emit false credible sets. APSIDAL addresses these failure modes inside a single probabilistic model:

- **Robust to mismatched LD:** Learns local LD mismatch, allele flips, and isolated summary-statistic outliers per locus rather than trusting the reference panel blindly.
- **Multi-ancestry, consortium & multi-trait ready:** Combines cohorts across exact in-sample LD (`Same`), weighted reference haplotypes (`CohortPanel`), drifted single-population matrices (`CohortMatrix`), and multi-ancestry mixtures (`CohortMixture`, including standard-error-only ancestry inference via `makeup()`), handling rounded summary statistics, missing variants, uneven per-variant sample sizes, and isolated summary-statistic typos in one joint model (`fit_cohorts()`), alongside multi-signal colocalization (`coloc()`, `coloc_cohorts()`) and variant-to-gene linking.
- **Individual-level eQTLs & crowded loci:** Includes a dedicated matrix-free sampler for individual-level cis-eQTLs (`finemap_qtl`) and exact in-sample LD regions with up to 127 signals (`finemap_insample`), alongside Ledoit-Wolf shrinkage (`Panel`) for same-population panels.
- **Direct `.pbx` single-cell ingestion:** Reads local or HTTP(S) Range `.pbx` v1 single-cell files directly into `finemap_qtl()` and `coloc()` with no extra required dependencies.
- **Signals or a polygenic background:** `finemap()` weighs every set of signals against a background of many small effects. It also returns the sets it holds back for this reason, each with the probability that it is a signal (`res.withheld_credible_sets`).
- **Few false calls without a signal:** In 90 simulated regions without any signal, a third of them with allele flips and a third with a panel of another ancestry, `finemap()` gave one credible set. With sets below |r| 0.5 left out, neither `finemap()` nor `susieR` nor CARMA gave any. A strong polygenic background is harder: see the limitations below.

## Installation

```bash
pip install apsidal
```

Linux (x86-64) and macOS 13 or newer (Apple silicon) get a prebuilt wheel; elsewhere pip compiles the C++ code if there is a compiler. To install from source using only the pure-Python fallback without compiling C++, set `APSIDAL_PURE_PYTHON=1`. APSIDAL runs on the CPU only. `pip install "apsidal[parquet]"` adds what Parquet exports need, `pip install "apsidal[dev]"` the development tools.

## Quick Start

```python
import apsidal

# 1. Summary-statistic fine-mapping (mismatched LD, uneven per-variant n)
res = apsidal.finemap(z, R, n=n_vec)
print(res.pip.shape, len(res.credible_sets))

# 2. Multi-ancestry & patchy-consortium fine-mapping (exact, panel, or mixture LD)
joint = apsidal.finemap_multi_ancestry([z_eur, z_eas, z_afr], [R_eur, R_eas, R_afr])
meta = apsidal.fit_cohorts([apsidal.Same(ix, z_a, d_a, R_a), apsidal.Others(ix, z_b, d_b, apsidal.CohortMatrix(R_b, f_b, g_b))], p=len(z_a))

# 3. Multi-signal colocalization with empirical-Bayes batch priors
col = apsidal.coloc(z_gwas, z_eqtl, R)
batch = apsidal.coloc_batch([{"z1": z_gwas, "z2": z_eqtl, "R": R}])

# 4. Individual-level cis-eQTL fine-mapping (arrays or direct .pbx single-cell file)
qtl = apsidal.finemap_qtl(X_geno, y_expr, covariates=C_cov)
pbx_qtl = apsidal.finemap_qtl(
    X_geno,
    "study.pbx",
    gene="APOE",
    donor_col="donor",
    sample_ids=geno_donors,
    cell_type_col="cell_type",
    cell_type="Microglia",
    rank_int=True,
)

# 5. Dense exact in-sample LD (up to 127 signals) and variant-to-gene linking
dense = apsidal.finemap_insample(z_insample, R_insample)
v2g = apsidal.link_genes(res, variant_pos, genes_df, eqtl_coloc=eqtl_results)
```

For donor-pseudobulk `.pbx` eQTL mapping, `sample_ids` is required whenever `donor_col` is passed (and multi-cell-per-donor files without `donor_col` are rejected) so genotype rows align explicitly by donor ID without silent misalignment or pseudoreplication. The commands `apsidal finemap`, `multi-ancestry`, `coloc`, `link-genes`, `finemap-qtl` and `pbx-info` do the same from files.

## Results

All results come from public data: LD of the 1000 Genomes Project (GRCh38) with simulated signals, and published GWAS loci.

- **Mismatched LD:** with a panel of other people, of another ancestry or with flipped alleles, 93% of the credible sets of `finemap()` hold a causal variant, against 42% for `susieR` with its LD correction `estimate_s_rss()`, the best of the others. That version of `susieR` finds more of the causal variants, though: 82% against 77%.
- **Matched LD:** all tools rank variants about equally well, and APSIDAL has no advantage.
- **Real GWAS loci:** in 14 to 16 of 17 disease loci, depending on the random seed, the known variant is inside a credible set. Many of these sets are wide: the median holds 37 variants, and the known variant is the top one in 4 loci.
- **Colocalization:** with one to three random signals per trait, `coloc()` tells shared from distinct signals better than `coloc.susie` (AUROC 0.84 against 0.80). When a weak shared signal sits beside strong distinct ones, `coloc.susie` does better (0.63 against 0.55). With one signal per trait, `coloc.abf` is the best of the three.
- **Crowded regions with exact LD:** with 50 signals per region, `finemap_insample()` finds 82% of them against 36% for `susieR` with `L = 50`, but takes minutes instead of seconds.
- **eQTLs:** `finemap_qtl()` finds 88% of the causal variants of simulated genes against 84% for `susieR`, and 96% of its sets hold one against 91%.
- **Large regions:** `finemap()` takes up to 50,000 variants as a dense or sparse matrix, `FactoredLD(X)` or a `LinearOperator`. `finemap_insample()` with `FactoredLD(X)` handles 25,000 variants in 500 people in about 2 seconds and 0.8 GB.

![Causal variants found, share of right credible sets, AUPRC and time of finemap_qtl, finemap_insample and Panel against susieR](https://raw.githubusercontent.com/openevidence/apsidal/main/figures/fig3_insample_qtl_benchmarks.png)

*Measured with APSIDAL 0.17.0 and susieR 0.14.2.*

## How It Works

For summary statistics with external LD, `finemap()` fits a causal-block Bayesian model over a Chow-Liu spanning tree of the reference panel. Each variant can act as a true causal signal, a local LD mismatch or allele flip, or an isolated outlier, and multi-chain reversible MCMC explores active configurations while integrating out local background noise. `coloc()` evaluates pairwise shared versus distinct hypotheses on canonical tree innovations with smooth background-scale shrinkage and sample-overlap estimation. When individual genotypes or exact in-sample LD are available, `finemap_qtl()` and `finemap_insample()` collapse causal effects and noise scale analytically under a Normal-Jeffreys likelihood with parallel tempering and return purity-filtered credible sets. See [METHOD.md](https://github.com/openevidence/apsidal/blob/main/METHOD.md) for the complete mathematical derivation.

## Choosing the right function

- **`finemap(z, R)`** for LD from a separate or mismatched panel, with any number of signals or cohorts, and for small eQTL cohorts (150 people or fewer).
- **`finemap_insample(z, R)`** for exact LD from the study itself, with up to 127 signals.
- **`finemap_qtl(X, y)`** for genotypes and expression of about 300 people or more.
- **`fit_cohorts([Same(...)])`** for exact LD or statistics that were rounded or lack some variants.

## Limitations and trade-offs

- **Loosely linked credible sets:** `susieR` drops credible sets in which some pair of variants has |r| below 0.5 (`min_abs_corr = 0.5`). `finemap()` keeps them, because with a mismatched panel they are often all the data can say. This raises its recall, so compare the two with the same filter: `finemap(z, R, min_purity=0.5)`. Filtered this way, `finemap()` finds fewer signals: 83% against 90% for `susieR` with matched LD, and 47% against 66% for `susieR` with `estimate_s_rss()` with mismatched LD. `finemap_insample()` and `finemap_qtl()` do filter, at `min_purity=0.5`.
- **Wide sets with a mismatched panel:** the more the panel differs from the study, the wider the sets. Tens of variants are common. With an African panel for a European study, the median set holds 63 variants, 80% of the sets are right, and few of them pass the |r| filter.
- **Many small effects:** with a strong polygenic background and no single signal, `finemap_insample()` gave false credible sets in 4 of 10 simulated regions with real LD, and `finemap()` in 1 of 8. Where many small effects are likely, prefer `finemap()`.
- **Very large studies:** at several hundred thousand people, `finemap()` can hold back real signals as possible background. Look at `res.withheld_credible_sets`.
- **Crowded regions need large panels:** with 25 or more strong signals, a separate panel of about 2,000 people separates most of them. With 500 people, most stay merged or are held back.
- **Speed:** `finemap()` takes about as long as `susieR` for a typical region. Regions with dozens of signals can take `finemap_insample()` minutes.
- **CPU only:** there is no GPU version.

## Reproduce

```bash
python3 benchmarks/reproduce_public.py   # checks every main function on simulated data, in seconds
python3 benchmarks/reproduce.py --quick  # simulated benchmarks and checks without a signal, under a minute
```

`reproduce.py --all` runs more regions and compares with `susieR` if R and the package are installed. Both scripts are self-contained and download nothing: [reproduce_public.py](https://github.com/openevidence/apsidal/blob/main/benchmarks/reproduce_public.py), [reproduce.py](https://github.com/openevidence/apsidal/blob/main/benchmarks/reproduce.py).

## Documentation and license

- [Method and derivations](https://github.com/openevidence/apsidal/blob/main/METHOD.md)
- [Changelog](https://github.com/openevidence/apsidal/blob/main/CHANGELOG.md)
- [Citation file](https://github.com/openevidence/apsidal/blob/main/CITATION.cff)
- Apache-2.0. Copyright 2026 Alexander Tarashansky, OpenEvidence.

## Citation

```bibtex
@software{apsidal2026,
  author  = {Tarashansky, Alexander and {OpenEvidence}},
  title   = {APSIDAL: Exact Multi-Signal Genetic Fine-Mapping, Colocalization, and Variant-to-Gene Linking},
  year    = {2026},
  url     = {https://github.com/openevidence/apsidal},
  note    = {Corresponding author: OpenEvidence}
}
```
