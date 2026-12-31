# Changelog

## [0.22.1] - 2026-12-31

Results for valid input are those of 0.22.0.

### Added
- **`min_purity` in `finemap()`:** leaves out credible sets in which some two variants have |r| below it, as `min_abs_corr` does in susieR. The default 0 keeps all sets, as before.
- **`apsidal finemap-qtl --expr`** reads expression from a table or a list of numbers; before, only `.pbx` files worked.
- **`pip install "apsidal[parquet]"`** for Parquet exports.
- **Mac wheels work from macOS 13 on.** They needed macOS 15.

### Fixed
- **LD is checked in every function.** `finemap()`, `coloc()`, `finemap_multi_ancestry()` and `fit_cohorts()` used to accept matrices that were all zero, not symmetric, or had values beyond 1. Infinite z-scores in `Same` and `Others` are an error too; they were taken for missing.
- **Extremely large z-scores are an error.** Values such as 1e150 gave NaN as PIP.
- **`device="cuda"` is an error.** There is no GPU version, and the argument was ignored without a word. The extras `cuda` and `viz`, which did nothing, are gone.
- **Command line:**
  - `--out -` writes to the standard output, and names ending in `.gz` give compressed files. The name given is the name used: `region.json.gz` no longer becomes `region.json.gz.json`. Only a name without an ending, as in `finemap --out region`, still gets `.json`.
  - JSON output holds `null` where it had `NaN` or `Infinity`, which other programs could not read.
  - `--gentropy` without pyarrow stops with a message. It wrote a different kind of file without saying so.
  - `link-genes` accepts `gene_id`, `gene_name` and `symbol`, and says what is wrong with a gene table.
  - `finemap-qtl` creates the folder of its output.
- **`read_vcf()` splits sites with several ALT alleles** into one variant per allele. It used to add the alleles up.
- **`read_sumstats()` reads quoted fields** in CSV and TSV files.
- **`harmonize_sumstats_ld()` warns** when it matches A/T or C/G variants without allele frequencies.
- **Standard deviations in `to_dataframe()` and `to_finngen()`** were 0 for variants outside credible sets.
- **`finemap_qtl(rank_int=True)`** now also transforms expression given as an array.

### Removed
- About 1,600 lines of code that no function used. The source package shrinks from 4 MB to under 0.5 MB, and wheels no longer hold C++ sources.

## [0.22.0] - 2026-12-31

### Changed
- **`finemap()` is faster and needs less memory.** On one core the open benchmark takes a third less time, and its peak memory falls from about 540 to about 310 MiB. Credible sets are the same in all 2,880 regions compared; PIPs change by rounding only.
- **`finemap_insample()` takes about 40% less time** for 300 to 1,000 variants. With `FactoredLD(X)` and more variants than people it no longer builds the correlation matrix: 8,000 variants in 500 people need about 330 MiB instead of more than 5 GB.
- **No OpenMP.** The C++ code uses its own threads, so wheels bring no OpenMP library, and it works in processes started by `fork()`. On the Mac, a single region can now use several cores too.
- **`finemap()` gives the same bits for one thread as for several.** They used to differ by up to 4e-15.
- **x86-64 processors with AVX2 use it.** The library still runs on those without, with the same bits.
- **`import apsidal` no longer loads pandas,** which only `link_genes()` needs.

### Fixed
- **`read_vcf()`:** a genotype written as a single dot next to a dosage (`.:1.2`) gave an allele frequency above 1.
- **`finemap_batch()` warns when only some regions have annotations,** because their weights are then learned from each region alone.
- **An `R` that can't be read as a matrix** is a `ValueError` and no longer a `TypeError`.

## [0.21.0] - 2026-12-31

### Added
- **`FactoredLD(X)` in `finemap_insample()`**, also with `panel_n`: the result is that of the matrix, to within rounding.
- **Withheld sets:** `finemap()` returns the sets that are more probably part of a polygenic background as `withheld_credible_sets`, each with its `support`. Before, only their number was given.
- **Standard errors in `finemap_insample()`** (`se`), kept for exports with effects per allele.
- **Prebuilt wheels** for Linux (x86-64, glibc 2.28 or newer) and macOS 15 or newer (Apple silicon), so that no compiler is needed there.
- **Allele frequencies of PLINK and VCF panels** (`eaf`): A/T and C/G variants are now matched by frequency if the study has frequencies too. GEMMA files are read.

### Fixed
- **The check against a polygenic background** in `finemap()` weighed the uncertainty of the effects slightly wrongly. It is now exact and keeps more true signals, above all with panels of mixed ancestry.
- **`coloc()` evidence (`lbf5`) no longer depends on `share` and `p1_per_snp`.** Results with the default priors do not change.
- **`background_var` and `tau2_inf`** are `None` and NaN when the background was not given. They used to be 0, as if it had been estimated.
- **Summary statistics without any variant in common with the panel** are an error that says so.
- **Arguments of the wrong length** (`variant_ids`, `prior_weights`, `annotations`, `n`, `af`) are an error in `finemap()` also when some variants are missing.

### Changed
- **Factored LD of large regions** is read in tiles without building intermediate matrices. Results are the same to within rounding.
- **`finemap_insample()` does its linear algebra on one BLAS thread,** so that results do not depend on the number of threads.

## [0.20.1] - 2026-12-30

### Fixed
- **Wrong effect directions when reading some summary statistics.** If you read PLINK 2 or SAIGE files with 0.20.0, read them again:
  - PLINK 2 `.glm.*`: effects belong to `A1`, which can be `REF` as well as `ALT`; 0.20.0 took `ALT`. Rows for covariates are now left out.
  - SAIGE: effects belong to `Allele2`; 0.20.0 took `Allele1`, and read the score `Tstat` as a z-score.
  - REGENIE and BOLT-LMM: `ALLELE0` was not read, so effects were not aligned to the panel.
- **Missing alleles are an error.** Matching to a panel used to assume that the effect alleles agree if a file did not name both alleles.
- **Odds ratios:** files with `OR` and a standard error of its logarithm are read as `log(OR)`. A file with effects but no standard error now says so.
- **Effects per allele in exports:** the FinnGen `mean` and `sd` and the Open Targets `beta` were on the z-score scale. They are per allele if the standard errors are known, which `finemap()` and `finemap_multi_ancestry()` now keep in the result (`se`); the exporters also accept them. With several cohorts, variants that one of them lacks are left without an effect per allele. Effects inside a result stay on the z-score scale.
- z is always beta / se where both are given.

## [0.20.0] - 2026-12-30

### Added
- **No limit on causal signals in `finemap()`, `finemap_multi_ancestry()` and `coloc()`:** earlier versions stopped at 12. The number of signals now follows from the prior and the data. Workspaces grow with the signals in place, the warm-up is at least four sweeps long per signal, and credible sets are gathered around twice as many places as any sweep has signals. On simulated regions with exact LD, 25 signals in 400 variants and 35 in 1,200 were resolved almost completely in narrow sets (every pair at |r| >= 0.5), where version 0.19.0 resolved 0 to 7. With a separate panel of 2,000 people and 1% flipped alleles, most signals are resolved; one of ten 35-signal regions still resolved only 6. With panels of about 500 people, most signals in such regions stay merged in wide sets or are withheld.
- **No limit on cohorts in `finemap_multi_ancestry()`:** earlier versions stopped at 16. Checked with 17, 24 and 50 cohorts; the order of the cohorts does not change the result.
- **Readers, exporters and batch functions:** PLINK, LDstore `.bcor`, VCF and summary-statistic readers with allele harmonization, FinnGen and Open Targets exports, `finemap_qtl_batch()`, `finemap_insample_batch()`, missing-value handling, and commands for every main function.
- **`benchmarks/reproduce.py`:** open benchmarks and null checks in one command.

### Changed
- `lbf`, `lbf_variable`, `mu` and `mu2` of `finemap()` and `finemap_multi_ancestry()` are now computed from the data, so they can be passed to `coloc.bf_bf()` and `coloc.susie()`; earlier versions filled them with placeholders. With several cohorts the log Bayes factors of the cohorts add up. `sigma2` is the fitted noise variance of the z-scores (earlier always 1).
- `n_threads` caps the OpenMP threads of every native call and the workers of every batch function, whose BLAS (OpenBLAS, MKL or BLIS, on Linux and macOS) runs with one thread per worker. It is also held to `OMP_THREAD_LIMIT`. Items of a batch accept the arguments of the single function, such as `mask`, `variant_ids` and `seed`; unknown fields give a warning.
- `finemap()` and `finemap_multi_ancestry()` treat NaN as a missing variant. Infinite values and standard errors that are not positive remain errors.
- Regions in which the sampler never reaches more than 10 signals give bit-identical results to 0.19.0 with the native engine.

## [0.19.0] - 2026-12-29

### Added
- Multi-cohort fine-mapping and colocalization via `fit_cohorts()`, `coloc_cohorts()`, `CohortPanel`, `CohortMatrix`, `CohortMixture`, `Same`, `Others`, `makeup()`, and `measured_in()`, with a statistically equivalent pure-Python fallback.
- Support in cohort analyses for rounded `beta`/`se`, quantized `z` scores, float16 LD matrices (`R`), missing variants, per-variant sample sizes (`share="auto"`), and standard-error-only ancestry inference (`CohortMixture(..., f=None, d=d)`).
- Refusal of wrong-origin LD matrices and handling of extreme single-variant typos in cohort analyses, with analytic default priors and invariance to variant order, cohort order, and sign flips.
- Bit-exact backward compatibility with 0.18.0 for `finemap()`, `finemap_insample()`, `finemap_qtl()`, and `coloc()` when called with complete exact inputs.

### Fixed
- Malformed `.pbx` shard headers now raise `PbxError` before memory allocation or decompression, preventing memory spikes.
- Unaligned NumPy 2 array views are now safely handled by native routines.
- Updated type annotations for `cell_type` to `str | Sequence[str] | None`.

## [0.18.0] - 2026-12-29

### Added
- Added `diagnostics["reference_ld_suspected"]` to `finemap_insample()` to flag likely mismatched external reference LD panels.

### Changed
- Replaced `Reference.tree()` with an exact, thread-independent Chow-Liu minimum spanning tree honoring `n_threads`, cutting build time by 2.8x and peak memory by 3.3x with unchanged fine-mapping and colocalization outputs.
- Switched purity scoring to tiled computation to prevent out-of-memory errors.
- Updated `link_genes()` to combine multi-variant evidence using Noisy-OR and smooth log-length gene-body balancing, improving long intronic, 3'UTR, and close-rival gene prioritization without variant, gene, or duplicated-tissue order sensitivity.
- Breaking change: passing a `.pbx` input with `donor_col` now requires explicit `sample_ids` to prevent silent genotype-row scrambling.

### Fixed
- Prevented pseudoreplication by raising `ValueError` when a multi-cell-per-donor `.pbx` input is passed without `donor_col`, including with multi-label `cell_type` sequences.
- Raised `PbxError` on duplicate `gene/name` or `gene/id` lookups in `.pbx` inputs.
- Fixed quadratic scaling in `read_pbx_expression()` when `donor_col=None` so reading scales linearly with cell count.

## [0.17.1] - 2026-12-28

### Added
- Direct local and HTTP(S) Range `.pbx` single-cell ingestion (`PbxReader`, `PbxError`, `pbx_summary`, `read_pbx_expression`, `pbx_to_eqtl_z`) with no new mandatory dependencies, delegating to `panbiota-pbx` or `panbiota-atlas` when installed.
- `.pbx` input support in `finemap_qtl()` (with `gene`), `coloc()` (with `X2` and `gene2`), and the CLI (`apsidal pbx-info`, `apsidal finemap-qtl --pbx`).
- `.pbx` reader support for exact float64 fractional EM counts, missing proteomics `NaN` values, name- or ID-only gene lookup, `cell_mask` filtering, `meta["coordinates"]`, and stripping legacy trajectory blocks.

### Fixed
- Ensured multi-ancestry credible set lead variants always belong to their credible set indices after residual reassignment, invariant to variant ordering.
- Restricted multi-ancestry maximum sample-size tracking to observed variants so variants with masked `NaN` z-scores are excluded.
- Tightened covariate retention scaling in `finemap_qtl()` so covariates with very large shifts or tiny scales are not falsely dropped.
- Fixed a shape error in `learn_insample_priors()` when the highest `classes` ID occurs only on monomorphic variants.
- Made single-variant fine-mapping with zero `coverage` return no credible sets, matching multi-variant behavior.

## [0.17.0] - 2026-12-28

### Added
- `finemap_qtl(X, y, covariates=...)` adds matrix-free individual-level cis-eQTL fine-mapping with credible-set filtering (`coverage`, `min_purity`) and a `backend="numpy"` option, improving AUPRC, recall, coverage, and null false-positive control over susieR on simulated genes.
- `finemap_insample(z, R)` adds dense in-sample GWAS fine-mapping for up to 127 causal variants, achieving higher recall in dense synthetic regions and fewer false credible sets on inflated exact-LD nulls than susieR.
- `Panel(R)` adds Ledoit-Wolf analytical nonlinear shrinkage (via `panel_n=`) for reference LD panels, achieving the highest AUPRC with zero null false positives on 1,000-sample same-population panels.
- `learn_insample_priors(fits)` adds empirical-Bayes estimation of multi-class, multi-scale prior tables with guards for pure-null datasets.

### Fixed
- Restored backward-compatible positional `n` in `finemap(z, R, n)`, matching results from the keyword `n=` argument.
- Fixed per-variant variance scaling in the pure-Python backend, with no effect on native C++ results.

### Known limitations
- `finemap_qtl` is slower than susieR on genes containing causal signals, averaging 0.586 s per gene.
- `finemap_insample` is slow on very dense multi-signal regions, taking 419.4 s per region in the densest benchmark.
- `Panel(R)` has lower recall than the previous release and susieR on finite same-population reference panels up to 1,000 samples.

## [0.16.0] - 2026-12-28

### Added
- Multi-cohort fine-mapping now supports analytic missing-variant LD projection, per-variant sample-size and imputation-info scaling (`info_list`), small-cohort polygenic correction, learned cross-cohort effect sharing, and clean omission of all-masked cohorts.
- Leave-one-out Bayes mixture modeling for variants absent from the reference panel, preserving recall on isolated causal variants while guarding against monomorphic reference-panel variants.

### Changed
- Replaced legacy variational IBSS modules with a unified causal-block Chow-Liu engine (C++ and pure Python), improving fine-mapping recall on real GWAS loci (16/17 vs 13/17) and out-of-sample LD.
- Rebuilt `coloc()`, `coloc_batch()`, and `coloc_multi()` with linear-time Chow-Liu innovations, continuous sample-overlap and shrinkage handling, per-signal-pair EM, and joint clustering, raising multi-signal colocalization accuracy by 23.6 percentage points.
- Standardized continuous annotations with Blom rank-normal transformation in `finemap()` and `finemap_batch()` for outlier resistance, and made `check_beta_scale()` scale-free without requiring allele frequencies.
- Updated `link_genes()` to use genomic interval unions so variant-to-gene linking remains invariant to replicated tissues while retaining distal-only enhancer weights.

### Fixed
- Fixed phantom multi-trait clusters in `coloc_multi()`, false H4 calls on multi-signal H3 loci, false H3 calls on null pairs (0/1,250 vs 30/1,250), and permutation, sign-flip, or trait-swap drift.

### Known limitations
- Runtime is substantially slower, taking roughly 4.8x longer in single-threaded runs and also slower on multi-threaded and large-region runs.
- Peak memory is higher on large sparse or factored regions (reaching 628.6 MiB on large sparse loci), despite lower overall peak memory on typical benchmarks.
- More false credible sets occur under high-heritability polygenic stress and multi-causal LD mismatch (92/672 in polygenic stress regions).
- Calibrated credible sets are wider on real GWAS loci (median size 9), with lower rank correlation and modestly lower single-SNP AUPRC across several fine-mapping scenarios.
- Accuracy is slightly lower on some single-signal and high-LD out-of-sample colocalization scenarios (dropping to 0.811 on one single-signal benchmark).

## [0.14.1] - 2026-12-26

### Fixed
- Replaced bit-exact LD equality checks with a float64 rounding tolerance so lossless exact-alias compression activates on standard LD matrices (such as from `np.corrcoef`) containing exact or sign-flipped duplicate genotypes.
- Added per-variant inconsistency isolation so a single non-matching variant pair no longer aborts exact-alias compression for the rest of a locus.
- Added strict unit-diagonal validation and restricted off-diagonal isolation checks to finite unit-diagonal rows, eliminating Inf - Inf warnings.
- In benchmark evaluations, median runtime drops 5.5% and peak memory drops 10.8% (778.0 to 694.0 MiB), while 2,292-locus runtime improves 1.09x with lossless parity (maximum PIP difference at most 2.80e-09).
- On a 1,400-variant locus with 50% sign-flipped duplicate genotypes, lossless LD compression runs 2.66x faster with zero change in posterior inclusion probabilities.

## [0.14.0] - 2026-12-26

### Changed
- Fine-mapping and colocalization now losslessly compress perfectly collinear variants (including opposite-sign duplicates), cutting runtime by about 30% (1.32x faster on 1000 Genomes blocks) and peak memory by about 28%.
- Results remain unchanged across fine-mapping, colocalization, and null loci, with identical credible sets and colocalization calls and differences of at most 4.72e-9 for PIPs and 1.35e-11 for PP.H4.

## [0.11.0] - 2026-12-24

### Added
- Per-variant sample-size modeling for nested-cohort meta-analyses: pass a 1D vector `n` to `finemap()`, `coloc()`, `coloc_batch()`, or `coloc_multi()` to improve matched-LD and out-of-sample LD accuracy and coverage.
- LD-mismatch-aware placement, neighbor-corroborated allele-mismatch repair, and smooth sub-threshold variant ranking PIPs (with zero credible sets) when no signal passes the entry threshold.
- Matrix-free two-effect conditional-Gaussian pair evaluation, exact on dense and sparse LD and over active candidates on large `FactoredLD`, with `LinearOperator` support and lock-safe caching.

### Changed
- Cross-ancestry, out-of-sample LD, low-sample, and corrupted-LD fine-mapping gains higher accuracy and coverage, with cross-ancestry AUPRC nearly doubling and isolated out-of-sample LD outliers yielding zero false credible sets.
- Gene linking uses a tempered peak cis-contact background, improving real-GWAS Top-1 accuracy from 70/94 to 72/94 without introducing chromatin-null flips.

### Known limitations
- Fine-mapping is slower on large dense and sparse regions, and runs up to 4.1x slower on large `FactoredLD` regions.
- Above 4,096 variants when the tier factorization is large, uneven-`n` meta-analysis falls back to a signal-subspace approximation that can take several minutes and several gigabytes of memory on large reference panels.
- Gold-standard real GWAS recovery drops by 1 locus despite higher mean PIP and smaller credible sets; power dips modestly on some low-sample, high-sample, and out-of-sample Finnish benchmarks, alongside minor AUPRC or coverage dips.
- Under injected outliers in real reference regions, European AUPRC and coverage decline and Finnish multi-outlier coverage drops to 0.865, though Finnish single-outlier accuracy improves.
- Paired uneven-`n` null benchmarks now produce 1% false credible sets where none appeared before, while other null benchmarks remain calibrated.

## [0.10.0] - 2026-12-23

### Added
- Full-spectrum sparse and operator solver using exact connected-component block eigendecomposition and matrix-free Lanczos, with robust starting noise estimation and local mismatch-scale cleaning for colocalization.
- Matrix-free computation for colocalization, exact dense eigendecomposition crossover for full-rank `LinearOperator` inputs, and a `ValueError` guard for very large high-rank operators without `max_rank`.

### Changed
- Replaced the sparse rank-truncation heuristic, eliminating variant-count result jumps, sharply reducing false credible sets on near-singular LD with allele flips, and matching dense fine-mapping closely across banded, mismatched, and 1000G regions.
- Sparse fine-mapping now includes all dense `diagnostics` keys (plus two sparse keys), cuts peak memory by up to 37.5% on large banded regions, and runs 1.9–3.1x faster on single-signal and null sparse regions.

### Fixed
- Fixed equicorrelation and 0.5 purity-boundary numerical instabilities that previously caused credible-set flips, and fixed missing-value and type handling when linking variants to genes.
- Guarded `coloc_batch` against empty query inputs that previously produced inflated PP.H4 values, and eliminated large colocalization shifts under allele flips and outliers.
- Fixed a tie-trimming `IndexError`, a `LinearOperator` positive-tie early-stop bug, and an early-exit bug in the native solver, and made native library loading and eigendecomposition caching thread-safe.

### Known limitations
- Wide-band sparse regions run about 7x slower than before; multi-signal sparse fine-mapping and some medium-sized warm runs are also slower, with slightly higher memory use on medium regions.
- Exact dense crossover for full-rank `LinearOperator` inputs scales cubically in time and memory—exceeding 4 GiB on large regions—and raises `ValueError` on very large high-rank operators without `max_rank`.
- Out-of-sample fine-mapping coverage dips slightly to 0.908 alongside minor power and precision-recall dips; some banded and white-noise regions also report fewer credible sets than before, matching dense behavior with fewer false sets.
- Sparse fine-mapping still diverges from dense on some strongly indefinite banded LD regions, shows occasional dependence on stopping tolerances on near-singular LD, and loses recall with many false sets under heavy allele flips (like dense).
- In sparse `coloc()` under strong signal, estimated sample overlap is attenuated to 0.27 compared with dense estimates, though colocalization calls remain unchanged.

## [0.9.0] - 2026-12-22

### Added
- Added a directional residual LD-mismatch variance adjustment for multi-effect fine-mapping with exact ELBO recomputation, removing false credible sets and stabilizing cross-ancestry coverage.
- Added missing-value and type guards to `link_genes()`, along with chunked processing that runs up to 5.7x faster on large chromatin and DE tables.

### Changed
- Replaced the LD-mismatch spectral basis with a normalized Stieltjes-derivative basis, lifting out-of-sample fine-mapping power, shrinking credible sets, and reducing false colocalization calls under inflated nulls.
- Updated `min_purity` credible-set filtering from worst-pair minimum correlation to posterior-weighted off-diagonal coherence, improving real-GWAS recall and reducing credible-set sizes while preserving multi-ancestry performance.

### Fixed
- Eliminated floating-point cancellation in low-rank `FactoredLD` residual projections via two-pass orthogonal projection, enforcing a strict ELBO lower bound for both dense and `FactoredLD` inputs.
- Removed a numerical discontinuity at the zero-variance boundary using smooth branch-free blending.

### Known limitations
- Out-of-sample and cross-ancestry credible-set coverage drops slightly (cross-ancestry down to 83.3%), and AUPRC is lower on disjoint-reference and some out-of-sample fine-mapping benchmarks in exchange for higher power.
- False calls increase under combined polygenic and LD-mismatch stress (60/672), and isolated-tag false positives rise slightly (1/40).
- High-LD out-of-sample colocalization produces more high-posterior H3 calls (11/30), while overlapping-signal colocalization AUROC dips slightly.
- Dense fine-mapping and large `FactoredLD` runs are up to 1.15x slower due to the mismatch variance adjustment and two-pass orthogonal residual projection.
- End-to-end real-GWAS variant-to-gene Top-1 accuracy drops to 37/45 (Top-3 unchanged), difficult joined loci can need an extra Phase-2 iteration, and truncated sparse LD remains an ELBO approximation when `s` is positive.

## [0.8.0] - 2026-12-21

### Changed
- Improved fine-mapping accuracy and slightly tightened credible sets with fewer false positives on synthetic null loci, while reducing discrete jumps under small LD perturbations.
- Improved runtime on large sparse and factored LD workloads while maintaining peak memory usage and dense-versus-sparse solver agreement on real 1000G LD regions.

### Fixed
- Fixed variational lower bound (ELBO) exceedances on dense and full-rank `FactoredLD` inputs using exact Bernoulli-gated moments, keeping reported ELBO values strictly below the exact marginal likelihood.
- Fixed variant-order permutation flips on rank-deficient scaled-projector LD matrices via smooth Fisher-orthogonal shrinkage, eliminating permutation PIP differences while preserving standard behavior at typical 500-variant loci.
- Fixed the `n1` and `n2` parameter documentation for `coloc()`.

### Known limitations
- Lower recall in dense multi-causal sampled-LD regions (12 fewer causal variants recovered), along with slight drops in multi-causal recall, AUPRC, near-identity recall, and power on some regions.
- Shrinkage reduces recall on low-rank LD with few eigenvalues or haplotypes (21/200 on rank-deficient blocks), leaves occasional perturbation jumps, and introduces a small zero-variance step that can alter credible sets on small windows.
- Slightly more false positives in adjacent two-variant colocalization (one additional same-sign spike) and in polygenic LD-mismatch regions (one additional false positive).
- The strict ELBO lower bound holds only for dense and full-rank `FactoredLD`; low-rank `FactoredLD` can exceed the exact marginal by over 1 nat via floating-point cancellation, and truncated sparse LD remains an approximation.
- Slower runtime on typical single-locus workloads (1.13x slower), smaller sparse workloads, and large dense single runs (both cold and warm).

## [0.7.0] - 2026-12-21

### Changed
- Replaced spectral noise and sample-overlap estimation with continuous, rotation-invariant methods, removing sensitivity to eigenvector ordering when LD matrices have repeated or near-equal eigenvalues.
- Passing partial `annotations` now emits a `UserWarning` and keeps uniform priors on unannotated loci, while mixing numbers and `None` in `n_list` now raises a `ValueError`.
- Reduced peak memory by about 25 MiB on large loci (3,000–5,000 variants) and sped up large dense, sparse, and factored-LD runs.

### Fixed
- Fine-mapping with `annotations` is now invariant to rescaling annotation units, fixing a bug where scaling annotation values changed posterior inclusion probabilities.
- Fixed a discontinuity in multi-ancestry fine-mapping when `cross_ld` approaches zero under non-positive-semidefinite LD masking.
- Eliminated a jump in LD mismatch repair at 500 variants by using continuous tagging weights.
- Fixed colocalization trait-order asymmetry when `PP.H4` saturates at 1 or ties occur, by ranking on non-saturating log-odds and averaging exact ties.

### Known limitations
- Spectral kernel pooling adds up to 7% runtime overhead on dense moderate-sized loci, and small-sample `FactoredLD` runs are slightly slower.
- Fine-mapping power, AUPRC, high-LD colocalization AUROC, and credible-set coverage show small drops in some settings, with coverage up to 3.1 percentage points lower under mismatched, corrupted, or founder-population LD.
- False colocalization spikes on adjacent two-variant signals rose slightly (34/240 cases), and minor-ancestry causal recall drops sharply in multi-ancestry fine-mapping when sample sizes differ by 5,000:1 or more.
- Under extreme shared outlier signals with zero true overlap, the new sample-overlap estimator shifts more (+0.42) with slightly higher null variance, though colocalization calls remain essentially unchanged.
- The reported `elbo` is a variational approximation rather than a strict lower bound when multiple components are partially active, and large LD perturbations can still trigger discrete component-count changes.

## [0.6.0] - 2026-12-21

### Changed
- Replaced Block-Krylov with deterministic Chebyshev-Filtered Subspace Iteration (with exact NumPy/SciPy fallback), speeding up large sparse LD runs 5x–6x (50,000 variants in 14.4 s vs 71.8 s) with tighter spectral residuals.
- Accelerated dense LD fine-mapping 1.4x–1.5x and cut peak memory by up to 402 MiB at 5,000 variants, using non-mutating zero-copy `FactoredLD`, reused colocalization initialization, and slightly faster `link_genes`.
- Updated colocalization outlier scoring with a closed-form exponential integral and leave-one-out neighbor energy, cutting inflated-overlap false positives by 43% and reaching 45/45 GWAS variant-to-gene Top-3 accuracy while keeping `finemap()` unchanged.
- Replaced hard thresholds with a smooth nested likelihood-ratio hierarchy, improving near-identity LD signal detection without extra false positives, and switched `coloc_batch()` from clipping to log-space conjugate shrinkage.
- Clarified in documentation that `n`, `n1`, and `n2` are echoed in diagnostics only, whereas `n_list` in `finemap_multi_ancestry` is used.

### Fixed
- Replaced the conservative indefinite-LD floor with the exact Weyl lower bound, eliminating false positives on real 1000 Genomes indefinite-LD nulls (0/300, down from 2/300) without changing positive-semidefinite LD results.
- Eliminated empty-fit overlap correlation bias on out-of-sample LD and fixed variant-permutation sensitivity on exact identity LD matrices.

### Known limitations
- Same-sign adjacent variant-pair spikes on out-of-sample LD raise false colocalization to 98/120 by mimicking a causal cluster, and a weak spike on the other trait's causal variant can also trigger false calls.
- With small out-of-sample LD and two strong overlapping signals, estimated overlap correlation still attenuates to zero, and multi-signal out-of-sample colocalization remains below `coloc.abf` (0.899).
- LD matrices with repeated or nearly repeated eigenvalues (such as equicorrelated LD) remain sensitive to variant permutation because non-Gaussian spectral statistics depend on arbitrary eigenvector bases (PIP differences up to 1.0).
- Near-identity LD containing an almost collinear variant pair remains sensitive to the null-space tolerance, and minor single-metric regressions occur in tag false positives (22/40) and one detection score.
- Cold runs on large dense LD and large `FactoredLD` matrices are slightly slower within run-to-run variance (13.36 s), and `coloc_batch()` empirical Bayes shifts widen marginally.

## [0.5.0] - 2026-12-21

### Changed
- Single-locus `finemap()` now uses a debiased LD operator under LD mismatch (unchanged on matched LD and isolated variants) with continuous truncated-LD support, improving mismatch AUPRC and calibration while reducing polygenic false positives.
- Colocalization now applies weighted residuals, continuous multiplicity scaling, spectral-aware overlap estimation, and background-variance shrinkage, cutting false positives under inflated sample overlap by 69% while retaining single-SNP spike and allele-flip protection.
- `link_genes()` now uses exact total-probability gene posteriors, distance-scaled background weights, and order-independent summation, lifting real-GWAS top-1 gene accuracy from 37/45 to 40/45 and improving EPCrisprBenchmark K562 and Fulco2019 scores.

### Fixed
- Removed the H3 truncation discontinuity at 2,048 variants and sparse numerical cancellation by using an exact addition-only tiled H3 calculation across dense, `FactoredLD`, and sparse LD.
- Fixed eQTL double-counting and cross-credible-set bleeding in `link_genes()` by capping credible-set colocalization probability using gene-level `pp_h4`.
- Removed hard nullspace thresholding in fine-mapping noise estimation and ELBO calculations, improving rank-deficient and multi-ancestry continuity and raising validated joint GLGC recovery from 10/15 to 11/15 (LPL recovered).

### Known limitations
- Colocalization background-variance shrinkage reduces power under strongly inflated noise (down to 5/24 on moderate signals) and slightly lowers accuracy on overlapping out-of-sample traits.
- Fine-mapping has lower recall and power on some small-reference, European GLGC, and real-GWAS loci (13/17 recalled), wider credible sets in one small-reference dataset, and slight coverage (including corrupted inputs), calibration, and multi-ancestry AUPRC dips.
- Slightly more false positives occur on some untagged-variant, isolated-tag, and synthetic white-noise cases, and sparse versus dense LD can diverge on large banded white-noise matrices (up to 0.728 PIP difference).
- `link_genes()` slightly lowers AUPRC and gold-gene posteriors on some benchmarks; with `eqtl_coloc`, posteriors vary with `coverage` (up to 0.055), and the `pp_h4` fallback can flip top genes when credible sets emerge.
- Overall runtime takes up to 1.068x as long (including slightly slower `link_genes()` from sorted sums), and these gains have not yet been confirmed on independent unseen datasets.

## [0.4.1] - 2026-12-21

### Changed
- Replaced the discrete active-component penalty in the exact fine-mapping ELBO with a smooth version, lifting 12-causal recall (0.715 to 0.731), out-of-sample power, and colocalization AUROC (0.970 to 1.000).
- Attenuated local leave-one-out outlier repair targets to curb over-extrapolation, eliminating residual cross-ancestry false positives and lifting cross-ancestry coverage from 79.3% to 85.4%.

### Fixed
- Variant-to-gene linking now skips non-finite (NaN/inf), missing (`pd.NA`/`None`), and empty credible-set entries, rejects malformed string weights, matches chromosomes case-insensitively, and runs 38.8% faster for DataFrames and 4.7% faster for matrices.
- Posterior inclusion probabilities (`pip`) are now strictly invariant to the requested credible-set `coverage`, eliminating drift of up to 0.085 at low `coverage` settings.
- Added exact multivariate Student-t scaling for pooled low-rank spectral modes, removing the thin-spectrum LD variance bias seen in v0.4.0 while leaving dense modes unchanged.
- Single-locus `finemap()` now always pools rank-deficient LD nullspace modes during noise estimation, removing a variance discontinuity and keeping ELBO values calibrated on rank-deficient blocks.
- Restricted simultaneous tie damping during outlier detection to opposing updates so concordant flipped LD twins are not over-damped, improving power (0.918 to 0.932) and coverage (0.971 to 0.981) under 2% allele flips.

### Known limitations
- Removing the discrete ELBO penalty raises false calls under combined polygenic inflation and LD mismatch (40 of 600 loci) and slightly under polygenic inflation alone, though overall null false calls are unchanged.
- Small accuracy dips occur in a few settings: 1% allele-flip AUPRC (0.349), real-GWAS top-ranked gold accuracy (5 of 17, unchanged credible-set recall), and joint multi-ancestry PIP at HNF1A (0.810).
- Minor coverage, power, and AUPRC dips also occur on some out-of-sample regions, 12-causal coverage (0.908, despite higher recall), and some matched-LD evaluations and redraws.
- This patch was not re-evaluated on unseen datasets; the v0.4.0 caveat remains that real-GWAS gold-variant recall gains did not generalize to unseen complex-trait loci (0.333 recall, while quantitative traits were unaffected).
- Noise estimation in `finemap_multi_ancestry` and z-score cleaning still lacks the unconditional rank-deficient nullspace fix, and colocalization can still show a PP.H4 jump on large regions.

## [0.4.0] - 2026-12-20

### Added
- Exposed single-locus prior arguments (`p1_per_snp`, `p12_frac`, `v_alt1`, `v_alt2`) on `coloc()` for configuring colocalization priors.
- Added `sparse_ritz_residual`, `sparse_rank_stop_reason`, and `sparse_rank_memory_capped` entries to `diagnostics` for sparse and linear-operator runs.

### Changed
- Updated fine-mapping with a smooth LD-mismatch spectral model, Student-t noise estimation, and uncapped credible-set refinement, improving out-of-sample power, multi-signal recall, and real-GWAS recovery while lowering null false positives.
- Replaced the fixed sparse rank limit with adaptive memory-aware scaling (up to a quarter of available RAM), skipped truncation when dense decomposition runs, and limited `backend="auto"` native multithreading to larger regions.
- Updated `coloc()` with smooth empirical-Bayes shrinkage and scale-invariant LD weighting, and updated variant-to-gene scoring to remove the minimum gene-length floor and use log-odds channel weights.

### Fixed
- Added a local LD-mismatch state to corruption repair, reducing false credible sets caused by outlier promotion on cross-ancestry null loci.
- Replaced the order-dependent sparse stopping criterion with a permutation-invariant rule, eliminating variant-order sensitivity in sparse fine-mapping results.

### Known limitations
- Refining all active credible sets increases runtime on loci with many causal signals (about 12% slower on average on high-multiplicity workloads), although simpler regions are faster.
- Credible-set coverage drops below the nominal target on high-multiplicity loci (91.2%) and declines slightly across most evaluations with corrupted summary statistics.
- Recall is slightly lower on cross-ancestry loci (79.3%), allele-flip loci, and harsh isolated-causal simulations, with small AUPRC or PIP decreases on some multi-ancestry and real-GWAS regions.
- Out-of-sample colocalization AUROC declined on a smaller evaluation set (to 0.970), and top-ranked variant-to-gene accuracy dropped on a real-GWAS cohort despite improvements elsewhere.
- Sparse early stopping on banded LD can miss signals or add false positives, truncated pure-null spectra bias noise upward (up to 1.38x), and some stress cases show slightly more false positives.

## [0.3.1] - 2026-12-20

### Added
- Added `FactoredLD`, `SpectralLD`, and `prepare_spectral_ld` for matrix-free large-locus fine-mapping (`finemap`) and colocalization (`coloc`) without forming dense LD matrices.
- `FactoredLD` accepts a factored matrix `X` and computes its exact positive LD spectrum, scaling to 50,000 variants in seconds.
- Added deterministic `scipy.sparse` and symmetric `LinearOperator` LD inputs for `finemap` and `coloc` using a truncated approximation (default `max_rank` of 64 via `prepare_spectral_ld`), invariant to variant order and sign flips.
- Added `sparse_ritz_residual` to `diagnostics` (and `ritz_residual` on `SpectralLD`) to report convergence of sparse LD approximations; it is omitted for dense and `FactoredLD` runs.

### Changed
- Dense LD arrays with 32,768 or more variants, or exceeding available CUDA memory, now immediately raise a `ValueError` advising factored or sparse input.
- Dense fine-mapping, colocalization, multi-ancestry, and V2G results for fewer than 32,768 variants remain identical to version 0.3.0, with matching runtime and memory use.

### Known limitations
- `finemap_multi_ancestry` still requires dense LD arrays; `FactoredLD` and sparse LD inputs are supported only in `finemap` and `coloc`.
- Sparse and `LinearOperator` LD inputs use a truncated leading-rank approximation rather than the full spectrum (default `max_rank` of 64).
- Sparse LD runs are slower than `FactoredLD` on large loci (about 56 seconds versus a few seconds for `FactoredLD`).
- Because truncated sparse inputs only capture leading eigenpairs, negative eigenvalues are not reflected in `diagnostics["lam_min_raw"]`.
- On large or permuted sparse loci (up to 50,000 variants), the iterative solver may hit its restart cap before full convergence, though credible sets were unchanged.

## [0.3.0] - 2026-12-20

### Changed
- Fine-mapping outlier scoring now pools LD nullspace energy with a one-sided floor while preserving rotation invariance, lifting outlier AUROC to near 1.000 and real-GWAS recall from 11/17 to 12/17.
- Multi-ancestry fine-mapping now projects masked variants using cross-LD and retains disjoint high-LD pairs in credible sets, raising masked-causal recovery in imbalanced cohorts to 17/18 without altering unmasked ancestries.
- Masked rows and columns of multi-ancestry LD matrices are now read and clipped to [-1, 1]; supply symmetric cross-LD entries or NaN when missing (one-sided NaNs keep the finite value).

### Known limitations
- On indefinite LD matrices, supplying nonzero masked cross-LD triggers stricter eigenvalue filtering that lowers observed-variant causal PIPs and credible-set recall (mean causal PIP drops to 0.644 on severely indefinite loci).
- Pooled nullspace scoring causes small downward shifts (at most 0.006) in some out-of-sample AUPRC scores and joint real-GWAS variant PIPs.
- Full multi-locus runs are marginally slower than in the previous release (up to 1.04x runtime, within normal run-to-run variation).
- Isolated variants uncoupled from LD blocks remain unchanged from the previous release and still frequently form single-variant credible sets on hidden tags; calibrated tag-versus-causal inference is planned for v0.4.0.
- `coloc()` is unchanged, keeping inflated-overlap false positives (46/500), residual bias on two-signal pairs, and outlier-repair sensitivity to isolated noise on severely non-PSD matrices; updates await v0.4.0.

## [0.2.2] - 2026-12-19

### Fixed
- In `finemap_multi_ancestry`, reused cleaned flip and outlier probabilities to match `finemap` and prevent false-positive corruption cascades on clean LD neighbors, and validated `masks` so single-ancestry inputs accept masked-out NaN values.
- Fixed single-variant loci so signal is not absorbed into the noise parameter and signal-entry criteria match multi-variant loci.
- Preserved isolated variants in indefinite LD matrices when a disconnected block has a large negative eigenvalue; positive semidefinite LD matrices are unchanged.
- Made credible-set deduplication deterministic in single- and multi-ancestry solvers by processing components in descending evidence order, preventing stronger supersets from leaving overlapping weaker subsets behind.
- In `link_genes`, raised `ValueError` on non-finite `pip` values before clipping, and skipped or zeroed non-finite eQTL and chromatin-link inputs.

## [0.2.1] - 2026-12-19

### Changed
- Removed the cap on signal components in colocalization, so weaker shared causal variants in multi-signal loci are no longer dropped.
- Colocalization now applies Bayesian z-score cleaning unconditionally for multi-variant loci with non-zero z-scores, matching `finemap` BMA output.
- Fine-mapping now runs its second repair pass whenever the first pass modifies any z-score, selecting the better candidate by exact-Jacobian log Bayes factor and skipping unnecessary estimation on clean loci.
- Fine-mapping repair steps now scale with locus size instead of stopping at a fixed ceiling.
- Sample-overlap estimation in colocalization now evaluates residual signal energy even for empty fits, reducing inflated overlap estimates and improving out-of-sample sensitivity while preserving coverage and null false-positive rates.

## [0.2.0] - 2026-12-19

### Changed
- Simplified fine-mapping to a three-component spectral covariance model, speeding up runs, eliminating mismatched-LD suppressor false credible sets, and improving cross-continental coverage and real-GWAS causal-variant recall.
- Switched colocalization to conditional-marginal residuals with multi-signal variance propagation and scaled standalone `coloc` priors by signal-pair count, eliminating distinct-causal false positives while preserving `coloc_multi` and `coloc_batch` outputs.
- Replaced the colocalization sample-overlap estimator with a noise-weighted, scale- and sign-invariant normal-score correlation; `coloc` now raises `ValueError` when a non-zero `rho_overlap` is passed alongside `R2`.
- Replaced the flat gene-body bonus in variant-to-gene linking with a gene-length-normalized prior, giving shorter genes higher weight than very long genes.
- Retained at least the two most recent LD eigendecompositions in the cache, avoiding redundant recomputation during two-matrix `coloc` calls on large loci.

### Fixed
- Propagated mismatched-LD variance to isolated or monomorphic reference variants when correlated variants are present, preventing spurious singleton credible sets without altering matched-LD or identity-LD results.
- Relaxed credible-set tie-breaking tolerance so minor floating-point rounding differences across thread counts no longer flip tied multi-ancestry variants across credible-set boundaries.

### Known limitations
- Mean out-of-sample fine-mapping power is lower under the simplified covariance model (as low as 0.389).
- Single-ancestry cross-continental fine-mapping power is lower under the simplified covariance model (as low as 0.119).
- The false-positive rate on polygenic null loci increased under the simplified covariance model (up to 0.040).
- Sample-overlap correlation estimates in colocalization are attenuated toward zero in signal-bearing regions, underestimating true overlap when causal signals are present.

## [0.1.0] - 2026-12-19

### Added
- **Fine-mapping (`finemap`, `finemap_batch`):** Dynamic sum-of-single-effects solver with spectral noise modeling, variant-order invariance, Bayesian allele-flip and outlier repair (`flip_prob`, `outlier_prob`), and empirical-Bayes functional priors in `finemap_batch`.
- **Multi-ancestry fine-mapping (`finemap_multi_ancestry`):** Shared causal-variant inference across ancestries with per-ancestry spectral mismatch modeling, correlated heterogeneous effect priors, and optional variant masks for ancestry-specific alleles.
- **Colocalization (`coloc`, `coloc_batch`, `coloc_multi`):** Empirical-Bayes colocalization that learns prior probabilities jointly across loci without fixed defaults, estimates overlap (`rho_overlap`) from whitened residuals, and computes overlap-adjusted all-pairs Bayes factors.
- **Variant-to-gene linking (`link_genes`):** Links PIP-weighted credible sets to genes using TSS distance decay, gene-body, exon, and coding annotations, eQTL colocalization, and optional regulatory inputs.
- **Accelerated execution:** Multi-threaded OpenMP kernels (bit-identical across thread counts) for fine-mapping and colocalization, with automatic NumPy fallback and optional PyTorch CUDA eigendecomposition for large loci.
