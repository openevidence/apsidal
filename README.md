# APSIDAL

Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source computational biology stack.

**Statistical fine-mapping, multi-trait colocalization, single-cell eQTL mapping, and variant-to-gene linking built for mismatched LD.**

APSIDAL maps likely causal genetic variants from GWAS summary statistics, multi-ancestry cohorts, or individual-level genotypes without manual tuning knobs. It runs on CPU through NumPy, SciPy, and a portable multithreaded C++20 accelerator (with an automatic pure-Python fallback).

![APSIDAL fine-mapping robustness, colocalization, and null calibration](figures/fig1_finemap_robustness.png)

*This plate was measured on an earlier release. The limit of 12 causal variants per region that its notes mention is gone.*

## Why use APSIDAL

Out-of-sample linkage disequilibrium (LD) panels, allele flips, uneven per-variant sample sizes, and polygenic backgrounds routinely cause summary-statistic fine-mappers to emit false credible sets. APSIDAL addresses these failure modes inside a single probabilistic model:

- **Robust to mismatched LD:** Learns local LD mismatch, allele flips, and isolated summary-statistic outliers per locus rather than trusting the reference panel blindly.
- **Multi-ancestry, consortium & multi-trait ready:** Combines cohorts across exact in-sample LD (`Same`), weighted reference haplotypes (`CohortPanel`), drifted single-population matrices (`CohortMatrix`), and multi-ancestry mixtures (`CohortMixture`, including standard-error-only ancestry inference via `makeup()`), handling rounded summary statistics, missing variants, uneven per-variant sample sizes, and isolated summary-statistic typos in one joint model (`fit_cohorts()`), alongside multi-signal colocalization (`coloc()`, `coloc_cohorts()`) and variant-to-gene linking.
- **Individual-level eQTLs & crowded loci:** Includes a dedicated matrix-free sampler for individual-level cis-eQTLs (`finemap_qtl`) and exact in-sample LD regions with up to 127 signals (`finemap_insample`), alongside Ledoit-Wolf shrinkage (`Panel`) for same-population panels.
- **Direct `.pbx` single-cell ingestion:** Reads local or HTTP(S) Range `.pbx` v1 single-cell files directly into `finemap_qtl()` and `coloc()` with no extra required dependencies.
- **Signals or a polygenic background:** `finemap()` weighs every set of signals against a background of many small effects. It also returns the sets it holds back for this reason, each with the probability that it is a signal (`res.withheld_credible_sets`).
- **Calibrated under the null:** Keeps false credible sets at zero across pure fine-mapping nulls and eliminates false distinct-signal calls across colocalization null suites.

## Installation

```bash
pip install apsidal
```

Linux (x86-64) and macOS 15 or newer (Apple silicon) get a prebuilt wheel; elsewhere pip compiles the C++ code if there is a compiler. To install from source using only the pure-Python fallback without compiling C++, set `APSIDAL_PURE_PYTHON=1`. Optional extras install CUDA support (`pip install "apsidal[cuda]"`), or development tools (`pip install "apsidal[dev]"`).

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

For donor-pseudobulk `.pbx` eQTL mapping, `sample_ids` is required whenever `donor_col` is passed (and multi-cell-per-donor files without `donor_col` are rejected) so genotype rows align explicitly by donor ID without silent misalignment or pseudoreplication. Command-line helpers are also available via `apsidal pbx-info` and `apsidal finemap-qtl --pbx`.

## Headline Results

The two benchmark plates summarize APSIDAL against real `susieR` and prior baselines on 1000 Genomes GRCh38 LD blocks, real public GWAS loci, and simulated eQTL genes (full provenance in [benchmarks/numbers.json](benchmarks/numbers.json) and [CLAIM.md](CLAIM.md)):

- **Higher recall under panel mismatch and errors:** Recovers causal variants in 19 of 21 lipid/immune/heart GWAS loci and 16 of 17 additional disease loci, while improving recall across mismatched-ancestry, small-panel, allele-flip, and outlier stress tests.
- **Stronger multi-signal colocalization:** Reaches 0.893 AUROC on pooled multi-signal pairs with zero false distinct-signal calls across 1,250 colocalization null pairs.
- **Crowded exact-LD loci & cis-eQTLs:** `finemap_insample()` reaches 82% causal recall at 50 signals per region against 36% for `susieR` (`L = 50`) with zero false sets under inflated exact-LD nulls; `finemap_qtl()` improves cis-eQTL AUPRC (0.360 vs 0.326) and credible-set coverage (96% vs 91%) with zero false sets across 150 permuted and heavy-tailed nulls.
- **Any number of signals and cohorts:** With exact LD, `finemap()` separated nearly all of 25, 35 and 60 strong signals in simulated regions, each in its own narrow credible set. With a separate panel of 2,000 people and some flipped alleles it separated most of them, though one region in ten resolved poorly. `finemap_multi_ancestry()` was checked with up to 50 cohorts.
- **Matrix-free large-locus support & gene linking:** `finemap()` accepts dense arrays, sparse CSR matrices, `FactoredLD(X)`, and `LinearOperator` inputs across regions up to 50,000 variants using exact column-contraction spanning trees (2.8x faster tree build and 3.3x lower tree memory at 50,000 variants). `finemap_insample()` takes `FactoredLD(X)` too and never builds the matrix when there are more variants than people: 25,000 variants in 500 people take about 2 seconds and 0.8 GB. Credible sets go on to Noisy-OR distance-and-length-balanced gene linking.

![Causal variants found, credible-set coverage, AUPRC, and runtime for finemap_qtl, finemap_insample, and Panel](figures/fig3_insample_qtl_benchmarks.png)

## How It Works

For summary statistics with external LD, `finemap()` fits a causal-block Bayesian model over a Chow-Liu spanning tree of the reference panel. Each variant can act as a true causal signal, a local LD mismatch or allele flip, or an isolated outlier, and multi-chain reversible MCMC explores active configurations while integrating out local background noise. `coloc()` evaluates pairwise shared versus distinct hypotheses on canonical tree innovations with smooth background-scale shrinkage and sample-overlap estimation. When individual genotypes or exact in-sample LD are available, `finemap_qtl()` and `finemap_insample()` collapse causal effects and noise scale analytically under a Normal-Jeffreys likelihood with parallel tempering and return purity-filtered credible sets. See [METHOD.md](METHOD.md) for the complete mathematical derivation.

## Choosing the Right Function & Limitations

- **Use `finemap(z, R)`** whenever LD comes from a separate or mismatched reference panel, with any number of signals or cohorts, or for small individual-genotype eQTL cohorts (`n <= 150`).
- **Use `finemap_insample(z, R)`** for exact in-sample LD with up to 127 signals, and **`finemap_qtl(X, y)`** for moderate-to-large individual-genotype cis-eQTL cohorts (`n >= 300`).
- **Crowded regions need large panels:** With 25 or more strong signals, a separate panel of about 2,000 people separates most of them; with 500 people most stay merged or are withheld.
- **Known tradeoffs:** Exact reversible MCMC is slower than variational approximations on dense 50-signal regions (minutes vs seconds) in exchange for higher recall and lower false-positive rates. With a strong polygenic background and no single signal, `finemap_insample()` still gave false credible sets in 4 of 10 simulated regions with real LD, and `finemap()` in 1 of 8: where many small effects are likely, prefer `finemap()`. At sample sizes of several hundred thousand, `finemap()` can hold back real signals as possible background: look at `withheld_credible_sets`. Use `fit_cohorts([Same(...)])` when exact in-sample summary statistics or LD matrices have been rounded or contain missing variants.

## Documentation, Citation & License

- **Release history & prior benchmark tables:** [CHANGELOG.md](CHANGELOG.md)
- **Mathematical formulation:** [METHOD.md](METHOD.md)
- **Verification contracts & open constants:** [CLAIM.md](CLAIM.md) · [Open Constants Audit](C3_CONSTANT_AUDIT.md)
- **Citation:** See [CITATION.cff](CITATION.cff)
- **License:** Apache-2.0. Copyright 2026 Alexander Tarashansky, OpenEvidence.

Reproduce the open benchmarks and null checks with `python3 benchmarks/reproduce.py --quick` (offline, <60 s) or `python3 benchmarks/reproduce.py --all --data-dir ./data`.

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
