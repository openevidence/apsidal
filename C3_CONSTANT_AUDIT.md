# APSIDAL Constant Audit (v0.22.0)

## Open in v0.22.0
These constants are choices, not derived, and halving or doubling them changes results. The rest of this page gives the measurements.

| Constant | Where |
|---|---|
| Size of the LD error `s2` = 5, prior variance of an effect `v` = 100, prior of a flipped variant `pu` = 0.01, the coupling `ratio` | `finemap()` |
| Error levels `ERRORS`, worth of the LD `WORTH` = 1300, outlier screen at 9 | `fit_cohorts()` |
| Distance, coding and exon priors, balance of gene length | `link_genes()` |

`ERRORS` matters most: recall in patchy cohorts moves by 21 points between half and twice its value. v0.22.0 adds no constant that changes a result: sampled signals are added up in units of 2^-44, sums run in four or eight parts, and factored LD keeps as many directions as leave less than 1e-9 of the variance of every variant, the rule that was already used for matrices.

## Executive Summary (v0.16.0)
- **Python AST Numeric Literals (`src/apsidal/*.py`):** Reduced **`5,695 -> 3960`** (`-30.5%`) by retiring the legacy variational IBSS stack (`_finemap.py`, `_multi.py`, `_meta_n.py`, `_pairs.py`, `_coloc.py`) and replacing it with the unified causal-block C++20/Python engine (`13,122` total `src/apsidal/` lines vs `17,307` in `v0.14.1`):
  - `_spectral.py`: `1779` (retained Householder exact-alias spectral eigensystem & validation utilities)
  - `_engine.py`: `1461` (unified causal-block engine, pure-Python fallback, and smooth $O(p)$ Chow-Liu colocalization)
  - `_reference.py`: `296` (exact reference parity twin)
  - `_api.py`: `238` (public API, batch annotation EM, multi-trait colocalization)
  - `_link.py`: `183` (variant-to-gene empirical-Bayes linking)
  - `_native.py`: `3`, `__init__.py`: `0`, `_types.py`: `0`
- **Primary Open Sensitive Fine-Mapping & V2G Constants:** **`8`** (`4` smooth causal-block priors/levels + `4` biological V2G priors in `_link.py`, down from `33` in `v0.14.1`). Across all `12` `0.5x / 2.0x` perturbations of the core fine-mapping constants on 30 real 1000G mismatched loci + 20 nulls, **`max |dAUPRC| <= 0.0112`** and **null FPs = `0 / 20` on every perturbation (`0` sensitivity cliffs)**.

## 1. Core Fine-Mapping `0.5x / 2.0x` Sensitivity Sweep (30 Real 1000G Mismatched Loci + 20 Nulls)

| Constant | File | Default | Sweep (`0.5x / 2x`) | Max `|dAUPRC|` | Max `|dRecall|` | Null FP (`0.5x / 2x`) | Classification |
|---|---|---:|---|---:|---:|---|---|
| `s2` (LD-error variance load) | `_engine.py` / `apsidal_core.cpp` | `5.0` | `2.5 / 10.0` | `0.0112` | `0.0334` | `0/20` / `0/20` | `OPEN_SENSITIVE` |
| `v` (causal effect prior variance) | `_engine.py` / `apsidal_core.cpp` | `100.0` | `50.0 / 200.0` | `0.0057` | `0.0500` | `0/20` / `0/20` | `OPEN_SENSITIVE` |
| `pu` (flip/outlier prior) | `_engine.py` / `apsidal_core.cpp` | `0.01` | `0.005 / 0.02` | `0.0057` | `0.0167` | `0/20` / `0/20` | `OPEN_SENSITIVE` |
| `ratio` (LD-error/shrinkage coupling) | `_engine.py` | `(1.5, 1.0)` | `(0.75, 1.0) / (3.0, 1.0)` & `(1.5, 0.5) / (1.5, 2.0)` | `0.0106` | `0.0500` | `0/20` / `0/20` | `OPEN_SENSITIVE` |
| `Kmax` (max causal signals) | `_engine.py` | none | n/a | n/a | n/a | n/a | `REMOVED` (no limit unless a caller sets one; the number of signals is inferred) |

## 2. Complete C++20 (`apsidal_core.cpp`), Colocalization (`_engine.py`), API (`_api.py`), and V2G (`_link.py`) Constant Inventory

| Constant / Grid | Location | Value | Classification & Provenance |
|---|---|---|---|
| `SQA` (quadratic shrinkage load) | `apsidal_core.cpp` | `6.0` | `EMPIRICAL_PRIOR` (measured across 30 1000G regions x 7 panel pairs, median 6.6) |
| `SQN` (quadratic variant-noise load) | `apsidal_core.cpp` | `2.0` | `DERIVED` (Gaussian 4th cumulant variance factor `2 sigma^4`) |
| `WMAX`, `w[10]` (background window cap/grid) | `apsidal_core.cpp` | `30`, log-spaced grid | `INFRA/GRID` (polygenic background quadrature grid) |
| `CORE = 16`, `HALO = 8`, `TILE_CAP = 2048` | `apsidal_core.cpp` | `16, 8, 2048` | `INFRA/TILE` (bounded-memory large-locus tiling; continuity verified across `2047->2049` & `4096->4097`) |
| `close(): q*q >= 0.1` | `apsidal_core.cpp` | `0.1` | `INFRA/PROPOSAL` (MCMC local swap candidate neighborhood; detailed balance preserved) |
| Warm-up sweeps per signal | `apsidal_core.cpp`, `_engine.py` | `4` | `DERIVED` (a sweep adds at most one signal every second time; twice that) |
| Places to gather sets around | `_engine.py` | `max(24, 2 x signals)` | `INFRA` (bounds the search for set centers, twice the most signals in a sweep) |
| Cached LD rows | `apsidal_core.cpp` | `max(96, 3 x signals)` | `INFRA/MEMORY` (cache size, no effect on results) |
| Analytic `Gap` missing-variant projection | `apsidal_core.cpp` | `0` new constants | `DERIVED` (closed-form precision-weighted LD mean + conditional variance for unmeasured variants) |
| Multi-cohort shared-effect `agree`/`shared` | `apsidal_core.cpp` | `0` new constants | `DERIVED` (empirical-Bayes cross-cohort effect correlation & per-cohort information `know`/`pv`) |
| Branchless `UNSEEN` leave-one-out Bayes mixture | `apsidal_core.cpp` | `0` new constants | `DERIVED` (`w_sq = (a+f)^2 / ((a+f)^2 + r2bar^2)` prior + `q = r2bar` spike-and-slab posterior) |
| `share` (`p12_frac` prior) | `_engine.py`, `_api.py` | `0.1` | `DECLARED_PRIOR` (user-overridable coloc shared-causal prior) |
| Coloc background mask (`|mu|<1.0`, `|z|<3.5`, `pip<0.1`, `m_bg>=16`) | `_engine.py` | `1.0, 3.5, 0.1, 16` | `DERIVED/INFRA` (excludes active causal shadows before robust Student-$t_4$ scale & Kent-Tyler rho estimation) |
| Coloc continuous log-sigma James-Stein shrinkage (`v_eb = 1/(n_b - 1)`) | `_engine.py` | `0` tuning knobs | `DERIVED` (positive-part empirical-Bayes shrinkage; strictly C^0 continuous at sigma = 1.0, zero cliff) |
| Coloc bivariate Gaussian overlap (`rho` clip `0.98`, `v_eff = 100.0`) | `_engine.py` | `0.98, 100.0` | `INFRA/PRIOR` (numerical PSD guard & matching causal prior variance; exact 0.0 shift at rho = 0) |
| Multi-signal pair multiplicity `1 / (K1 * K2)` & per-pair EM | `_engine.py`, `_api.py` | `0` new constants | `DERIVED` (exact component-pair normalization preventing H3-to-H4 collapse in multi-signal loci) |
| Once-per-trait joint `coloc_multi()` posterior | `_api.py` | `0` new constants | `DERIVED` (`prod_t q_t(j)` with joint-overlap clustering; eliminates phantom triangles & tie squaring) |
| Blom rank-normal annotation transform (`3/8`) | `_api.py` | `0.375` | `DERIVED` (standard Blom normal-score continuity correction; immune to extreme outliers) |
| `check_beta_scale()` `SD(Y)`-invariant IQR rule | `_spectral.py` | `0.05` log-IQR | `DERIVED` (Hardy-Weinberg `log(1/sqrt(2p(1-p)))` IQR vs constant `genotype_standardized` scale) |
| 1D interval-union `cov_sp` & deduplicated two-sided `v_cis` | `_link.py` | `0` new constants | `DERIVED` (replicate-invariant genomic union integral + deduplicated Normal(0, 1) cis-structure BF) |
| `_link.py` biological priors (`d0=10kb`, `decay=0.75`, `coding=3.5/exon=1.2`, `cis_bg=0.10`) | `_link.py` | `4` rows | `OPEN_SENSITIVE` (empirical genomic distance & regulatory priors) |
| Higham alias tolerance `min(1e-12, 64*eps*sqrt(p))` | `_spectral.py` | `64.0` | `HARMLESS_FLAT` (verified `0.0` dPIP across `32x/64x/128x` on 45 real 1000G blocks) |

## 3. Retired Legacy Constants (`v0.14.1 -> v0.16.0`)
Retiring `_finemap.py`, `_multi.py`, `_meta_n.py`, `_pairs.py`, and `_coloc.py` eliminated **25 open sensitive / heuristic constants** (IBSS ELBO convergence gates, spectral ridge floors, Schur spike ceilings, the hard `|rho| > 1e-3` sample-overlap gate, and multi-tier `m1`/outlier guards) in favor of one unified probabilistic engine with `0` sensitivity cliffs.


## v0.17.0 `apsidal_insample.cpp` & `_insample.py` Constant Audit (`0` New Cliffs)

- **Codebase totals (`v0.17.0`):** `src/apsidal/` = `15,802` LOC, Python AST numeric literals = `4,651`.
- **Eliminated all 3 extraction-audit cliffs before merge:** (1) replaced hard `w[j] > 1e-3 * n` drop and `size > 1000` purity zeroing in `cover()` with scale-invariant `(1e-6/p)*total` and deterministic top-128+128-strided pair purity; (2) removed hard `res_ratio < 1e-3` / `panel_law[5] < 0` regime switches (explicit `panel_n=` / `Panel(R)` API); (3) unified fixed 4-scale dimensionless effect-size grid `(4, 16, 64, 256)` across `finemap_qtl` and `finemap_insample`.
- **`0.5× / 2×` Empirical Sensitivity Sweep (10 real-1000G multi-signal loci, base AUPRC `0.23442`, CS Recall `0.6000`, CS Coverage `0.9231`):**
  - `tol` (`0.02`: `0.01 / 0.04`): `ΔAUPRC = -0.00098 / -0.00098`, `ΔRec = +0.0000 / +0.0000` (`HARMLESS_FLAT`)
  - `burn` (`100`: `50 / 200`): `ΔAUPRC = +0.00005 / +0.00039`, `ΔRec = +0.0500 / +0.0500` (`HARMLESS_FLAT`)
  - `keep` (`200`: `100 / 400`): `ΔAUPRC = -0.00008 / -0.00068`, `ΔRec = +0.0000 / +0.0500` (`HARMLESS_FLAT`)
  - `min_purity` (`0.50`: `0.25 / 0.75`): `ΔAUPRC = 0.00000 / 0.00000`, `CS n_sets = 13 -> 13 -> 10`, `CS cov = 0.9231 -> 0.9231 -> 1.0000` (monotone user-facing purity threshold, `USER_SETTING`)
  - Note: `burn` and `keep` are flat on AUPRC (`<= 0.00068`) while shifting CS recall by 1 of 20 causals (`12 -> 13`); raising `min_purity` to `0.75` shifts recall `12 -> 10` of 20 as expected for a user-facing purity threshold. `max |ΔAUPRC| = 0.00098` -> **0 new open C3 cliffs**.


## v0.18.0 Addendum (Noisy-OR V2G & Exact Column-Contraction MST)
- `_link.py:291` (`0.5` log-length balance factor in `1 + 0.5 * log1p(L_g / d0)`): **OPEN_SENSITIVE / CLIFF** (smooth biological promoter-vs-gene-body balance prior; `0.5x = 0.25` preserves long-gene intronic/3'UTR recall `100/100` but drops short-promoter-inside-mega-gene specificity `100/100 -> 0/100`, `1.0x = 0.50` achieves `79/100` long intronic, `100/100` 3'UTR, `100/100` short-vs-mega, and `100/100` short-upstream-in-mega, while `2.0x = 1.00` over-penalizes long gene bodies to `0/100`; `0` null FPs across all three settings). Tracked openly alongside `d0 = 10_000.0` and `decay = 0.75`.
- `apsidal_core.cpp` `panel_forest` (`block = 64`, `width = 16`, `columns = 6`, `0x1p40`): `INFRA/TILE` & `DERIVED` exact quantization constants matching `Forest::rank` (`2^40`); zero behavioral change (`0.0` exact MST gap across all block sizes).
- `_insample.py:1510` (`noise_est > 2.0` for `diagnostics['reference_ld_suspected']`): diagnostic-only boolean flag (zero effect on inference).

## `src/apsidal/_cohorts.py` (`v0.19.0` Multi-Cohort, Patchy-LD, & Rounded-Input Module)

- **AST Numeric Literal Count:** `849` total (`281` non-trivial excluding `{-1, 0, 1, 2}`).
- **Live `0.5x / 2x` Sensitivity Sweep (`12` Real 1000G GRCh38 Blocks, `K = 2` Signal + `12` Nulls per Config):**

| Mode | Config | Recall | Coverage | # CS | Null FPs |
|---|---|---:|---:|---:|---:|
| `Others_EUR_AMR` | `default` | `0.1667` | `0.6667` | `6` | `0/12` |
| `Others_EUR_AMR` | `ERRORS_0.5x` | `0.2500` | `0.6000` | `10` | `1/12` |
| `Others_EUR_AMR` | `ERRORS_2.0x` | `0.0417` | `1.0000` | `1` | `0/12` |
| `Others_EUR_AMR` | `WORTH_0.5x` | `0.1667` | `0.6667` | `6` | `0/12` |
| `Others_EUR_AMR` | `WORTH_2.0x` | `0.1667` | `0.6667` | `6` | `0/12` |
| `Others_EUR_AMR` | `SCATTER_0.5x` | `0.1667` | `0.6667` | `6` | `0/12` |
| `Others_EUR_AMR` | `SCATTER_2.0x` | `0.1667` | `0.6667` | `6` | `0/12` |
| `Others_EUR_AMR` | `WRONG_0.5x` | `0.1667` | `0.6667` | `6` | `0/12` |
| `Others_EUR_AMR` | `WRONG_2.0x` | `0.1667` | `0.6667` | `6` | `0/12` |
| `Same_z2dec` | `default` | `0.6667` | `1.0000` | `16` | `0/12` |
| `Same_z2dec` | `LARGEST_0.5x` | `0.6667` | `1.0000` | `16` | `0/12` |
| `Same_z2dec` | `LARGEST_2.0x` | `0.6667` | `1.0000` | `16` | `0/12` |
| `Same_z2dec` | `SCATTER_0.5x` | `0.6667` | `1.0000` | `16` | `0/12` |
| `Same_z2dec` | `SCATTER_2.0x` | `0.6667` | `1.0000` | `16` | `0/12` |
| `Same_z2dec` | `link=0.25` | `0.8750` | `1.0000` | `21` | `0/12` |
| `Same_z2dec` | `link=0.5` | `0.6667` | `1.0000` | `16` | `0/12` |
| `Same_z2dec` | `link=0.75` | `0.3750` | `1.0000` | `9` | `0/12` |

### Constant Classification Table (`src/apsidal/_cohorts.py`)

| Symbol / Literal | Value | Classification | Evidence (`0.5x -> 2x` Recall Span / Behavior) |
|---|---|---|---|
| `ERRORS` (`_cohorts.py:18`) | `0.30 * 0.82^k` (`(0.30, 0.246, 0.2017, 0.1654, 0.1356, 0.1112)` — smooth monotone decay) | **`OPEN_CLIFF`** | `Others_EUR_AMR` recall moves `20.8 pp` across `0.5x -> 2x` (`0/12` null FPs at default & `2x`, `1/12` null FP at `0.5x`). Empirical cross-study LD-mismatch error prior; tracked open cliff for future empirical-Bayes replacement. |
| `WORTH` (`_cohorts.py:19`) | `1300.0` | **`OPEN_CLIFF`** | `Others_EUR_AMR` recall moves `0.0 pp` across `0.5x -> 2x` (`0/12` null FPs). Effective LD-worth prior scale; tracked open cliff for data-driven replacement. |
| `CohortMatrix` Wilson refusal (`m >= 10, p_low > 0.10` at `z = 2.576`) | `10`, `0.10`, `2.576` | **`DERIVED`** | Continuous 99% Wilson lower-confidence-bound test on incompatible-frequency fraction (smoothly monotone in `m`, eliminating the `p=100` vs `p=101` step cliff). |
| `SCATTER` (`_cohorts.py:22`) | `0.1` | **`HARMLESS_FLAT`** | `Others_EUR_AMR` recall moves `0.0 pp` across `0.5x -> 2x` (`0/12` null FPs). |
| `LARGEST` (`_cohorts.py:20`) | `(0.03, 0.001)` | **`HARMLESS_FLAT`** | `Same_z2dec` recall moves `0.0 pp` across `0.5x -> 2x` (`0/12` null FPs). Duplicate-variant clash threshold. |
| `WRONG` (`_cohorts.py:21`) | `100` | **`INFRA/TILE`** | Maximum per-cohort outlier-column cap (`0.0 pp` across `50..200`, `0/12` null FPs). |
| `link` (`fit_cohorts` default) | `0.5` | **`DERIVED` / Convention** | Standard SuSiE / FINEMAP credible-set purity convention (`min |r| >= 0.5`; caller-configurable). |
| `strong()` `eff_least` (`min(30, max(9, 0.75*N))`) | `30.0`, `9.0`, `0.75` | **`DERIVED` / Initialization** | Smoothly caps initial greedy warm-start chi-square threshold for small-`p` (`N < 40`) loci without affecting MCMC posterior target or `N >= 40` loci. |
| `odd()` chi-square screen (`least = 9.0`) | `9.0` (`3 SD`) | **`OPEN_CLIFF`** | Candidate outlier screen (`12.5 pp` recall span across `4.5..18.0` on `Same_z2dec`, `0/12` null FPs); tracked for future empirical-Bayes replacement. |
