"""Public functions of APSIDAL."""
from __future__ import annotations

import os

import math
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from ._engine import (
    Genotypes,
    Reference,
    colocalize_engine,
    finemap_engine,
)
from ._spectral import (
    FactoredLD,
    check_beta_scale,
    item_arguments,
    parallel_map_loci,
    standard_errors,
    validate_optional_n,
    validate_runtime_args,
)
from ._pbx import PbxReader, is_pbx_source, read_pbx_expression, validate_pbx_genotype_alignment
from ._types import ColocResult, FineMapResult


def _z_from_inputs(
    z: np.ndarray | None,
    beta: np.ndarray | None,
    se: np.ndarray | None,
) -> tuple[np.ndarray, bool]:
    if z is not None:
        z_arr = np.asarray(z, dtype=np.float64)
        if z_arr.ndim != 1 or len(z_arr) < 1:
            raise ValueError("z must be a non-empty 1D array")
        return z_arr.copy(), False
    if beta is None or se is None:
        raise ValueError("Provide either z or both beta and se")
    b = np.asarray(beta, dtype=np.float64)
    s = np.asarray(se, dtype=np.float64)
    if b.ndim != 1 or s.ndim != 1 or b.shape != s.shape or len(b) < 1:
        raise ValueError("beta and se must be non-empty 1D arrays of equal length")
    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(s)) and np.all(s > 0)):
        raise ValueError("beta must be finite and se must be finite and strictly positive")
    return b / s, True


def _observed(z: Any, beta: Any, se: Any, mask: Any = None, where: str = "") -> tuple[np.ndarray, np.ndarray, bool]:
    """z-scores (NaN where not observed), which variants are observed, and whether z was made from beta and se.

    A variant is missing where the mask is False or a value is NaN. Infinite values and standard errors that are not positive are
    errors in the data, not missing variants, unless the mask leaves them out.
    """
    given = {"z": z} if z is not None else {"beta": beta, "se": se}
    if any(v is None for v in given.values()):
        raise ValueError(f"{where}Provide either z or both beta and se")
    a = {k: np.asarray(v, dtype=np.float64) for k, v in given.items()}
    for k, v in a.items():
        if v.ndim != 1 or len(v) < 1:
            raise ValueError(f"{where}{k} must be a non-empty 1D array, got shape {v.shape}")
    p = len(next(iter(a.values())))
    if any(len(v) != p for v in a.values()):
        raise ValueError(f"{where}beta length ({len(a['beta'])}) != se length ({len(a['se'])})")
    seen = np.ones(p, dtype=bool)
    if mask is not None:
        seen = np.array(mask, dtype=bool)
        if seen.ndim != 1 or len(seen) != p:
            raise ValueError(f"{where}mask must be 1D of length p ({p}), got shape {seen.shape}")
    for k, v in a.items():
        if np.any(np.isinf(v[seen])):
            raise ValueError(f"{where}{k} must be finite (NaN marks a missing variant)")
    if "se" in a and np.any(a["se"][seen] <= 0.0):
        raise ValueError(f"{where}se must be finite and strictly positive")
    for v in a.values():
        seen = seen & ~np.isnan(v)
    if "z" in a:
        return np.where(seen, a["z"], np.nan), seen, False
    return np.where(seen, a["beta"] / np.where(seen, a["se"], 1.0), np.nan), seen, True


def _standardize_annotation_design(loci_A: list[np.ndarray]) -> tuple[list[np.ndarray], np.ndarray]:
    """Outlier-invariant annotation design: exact binary columns preserved; continuous columns Blom rank-normalized."""
    from scipy.special import ndtri
    from scipy.stats import rankdata

    A_all = np.vstack(loci_A)
    n_tot, n_feat = A_all.shape
    X_all = np.zeros_like(A_all, dtype=np.float64)
    scales = np.ones(n_feat, dtype=np.float64)
    for j in range(n_feat):
        col = A_all[:, j]
        uniq = np.unique(col)
        if uniq.size <= 1:
            X_all[:, j] = 0.0
            scales[j] = 1.0
        elif uniq.size == 2:
            mu_j = float(col.mean())
            sd_j = max(float(col.std()), 1e-8)
            X_all[:, j] = (col - mu_j) / sd_j
            scales[j] = sd_j
        else:
            # Exact Blom rank-normal transform: strictly monotone, scale/shift invariant, zero cutoffs, 100% immune to 1e6 outliers!
            rk = rankdata(col, method="average")
            z_rk = ndtri((rk - 0.375) / (float(n_tot) + 0.25))
            sd_z = max(float(z_rk.std()), 1e-8)
            X_all[:, j] = z_rk / sd_z
            scales[j] = 1.0
    out_list: list[np.ndarray] = []
    off = 0
    for A_l in loci_A:
        m = A_l.shape[0]
        out_list.append(X_all[off : off + m])
        off += m
    return out_list, scales


def _annotations_prior_weights(
    annotations: np.ndarray | None,
    p: int,
    theta: np.ndarray,
) -> np.ndarray | None:
    if annotations is None:
        return None
    A = np.asarray(annotations, dtype=np.float64)
    if A.ndim == 1:
        A = A[:, None]
    if A.ndim != 2 or A.shape[0] != p:
        raise ValueError(f"annotations must have shape ({p}, m), got {A.shape}")
    if not np.all(np.isfinite(A)):
        raise ValueError("annotations must contain only finite values")
    th = np.asarray(theta, dtype=np.float64)
    logits = np.clip(A @ th, -30.0, 30.0)
    logits -= float(np.max(logits))
    w = np.exp(logits)
    w /= float(w.sum())
    return np.maximum(w, 1e-12)


def _fit_ard_weights(loci_X: list[np.ndarray], loci_pip: list[np.ndarray], n_feat: int) -> np.ndarray:
    """Scale- & outlier-invariant empirical-Bayes ARD logistic regression on standardized annotation design."""
    X = np.vstack(loci_X)
    y_all = np.concatenate(loci_pip)
    if X.shape[0] == 0 or n_feat == 0:
        return np.zeros(n_feat, dtype=np.float64)
    theta = np.zeros(n_feat, dtype=np.float64)
    lam = np.ones(n_feat, dtype=np.float64)
    base_rate = float(np.clip(y_all.mean(), 1e-4, 1.0 - 1e-4))
    b0 = math.log(base_rate / (1.0 - base_rate))
    for _ in range(8):
        for _ in range(15):
            eta = np.clip(b0 + X @ theta, -30.0, 30.0)
            pr = 1.0 / (1.0 + np.exp(-eta))
            w = np.maximum(pr * (1.0 - pr), 1e-6)
            X_aug = np.column_stack([np.ones(X.shape[0], dtype=np.float64), X])
            pen = np.concatenate([[1e-4], lam + 1e-4])
            g = X_aug.T @ (y_all - pr) - pen * np.concatenate([[0.0], theta])
            H = (X_aug.T * w[None, :]) @ X_aug + np.diag(pen)
            step = np.linalg.solve(H, g)
            max_st = float(np.max(np.abs(step)))
            if max_st > 1.0:
                step *= 1.0 / max_st
            b0 = float(np.clip(b0 + step[0], -15.0, 15.0))
            theta = np.clip(theta + step[1:], -5.0, 5.0)
            if float(np.max(np.abs(step))) < 1e-5:
                break
        lam = np.clip(1.0 / (theta * theta + 0.1), 0.05, 10.0)
    return theta




def _standardized(G: Genotypes, idx: Any = slice(None)) -> np.ndarray:
    """Genotype columns with mean 0 and mean square 1 (0 where a variant does not vary)."""
    X = np.asarray(G.X[:, idx], dtype=np.float64)
    X = X - X.mean(axis=0, keepdims=True)
    sd = np.sqrt(np.mean(X * X, axis=0))
    return np.where(sd > 1e-12, X / np.where(sd > 1e-12, sd, 1.0), 0.0)


def _plain_ld(R: Any) -> Any:
    """The LD itself in the form it was given: taken out of a decomposition (SpectralLD) if it is in one, without a copy."""
    if isinstance(R, (np.ndarray, Reference, Genotypes, FactoredLD, LinearOperator)) or sp.issparse(R):
        return R
    for inner in (getattr(R, "_ld_op", None), getattr(R, "R", None)):
        if inner is not None:
            return _plain_ld(inner)
    return Reference(R)


def _extract_sub_ld(R: Any, idx: list[int]) -> np.ndarray:
    """LD among the variants idx as a dense matrix with a unit diagonal, for any accepted form of R."""
    k, R = len(idx), _plain_ld(R)
    if k <= 1:
        return np.ones((k, k), dtype=np.float64)
    if isinstance(R, np.ndarray):
        return np.asarray(R[np.ix_(idx, idx)], dtype=np.float64)
    if sp.issparse(R):
        sub = np.asarray(R.tocsr()[idx][:, idx].toarray(), dtype=np.float64)
    elif isinstance(R, Reference):
        sub = np.asarray(R.block(np.asarray(idx)), dtype=np.float64)
    elif isinstance(R, Genotypes):
        Xs = _standardized(R, idx)
        sub = Xs.T @ Xs / len(Xs)
    elif isinstance(R, FactoredLD):
        Xs = np.asarray(R.X[:, idx], dtype=np.float64)
        sub = Xs.T @ Xs / len(Xs)
    else:
        E = np.zeros((R.shape[1], k))
        E[idx, np.arange(k)] = 1.0
        sub = np.asarray(R.matmat(E), dtype=np.float64)[idx]
    sub = np.clip((sub + sub.T) / 2, -1.0, 1.0)
    np.fill_diagonal(sub, 1.0)
    return sub


def _ld_times(R: Any, V: np.ndarray) -> np.ndarray:
    """R V for the columns of V and any accepted form of R."""
    R = _plain_ld(R)
    if isinstance(R, np.ndarray) or sp.issparse(R):
        return np.asarray(R @ V, dtype=np.float64)
    if isinstance(R, LinearOperator):
        return np.asarray(R.matmat(V), dtype=np.float64)
    if isinstance(R, Reference):
        return np.column_stack([R.matvec(v) for v in V.T])
    X = _standardized(R) if isinstance(R, Genotypes) else np.asarray(R.X, dtype=np.float64)
    return X.T @ (X @ V) / len(X)


def _susie_ser_slots(
    sets: list[dict[str, Any]],
    pi_vec: np.ndarray,
    pip: np.ndarray,
    cohorts: list[tuple[np.ndarray, Any, np.ndarray]],
    noise: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """SuSiE-compatible (alpha, mu, mu2, lbf, lbf_variable, sigma2) of the credible sets.

    cohorts: (z, R, posterior mean effects) of each. A signal is judged by what the other signals leave of z: with a normal effect
    whose variance is estimated from the lead variant, every variant has a posterior mean and variance and a log Bayes factor. Given
    the causal variant, cohorts are independent: their log Bayes factors add up (0 where a variant is not measured), and mu and mu2
    describe the mean of their effects. noise: variance of z beyond the signals, by cohort.
    """
    p, L, M = len(pip), len(sets), len(cohorts)
    sigma2 = float(np.mean(noise))
    mu, var, lbf_variable = (np.zeros((L, p), dtype=np.float64) for _ in range(3))
    if L == 0:
        return mu.copy(), mu, var, np.zeros(0, dtype=np.float64), lbf_variable, sigma2
    alpha = np.vstack([np.asarray(s["location"], dtype=np.float64) for s in sets])
    for (z, R, effects), s2 in zip(cohorts, noise.tolist()):
        seen = np.isfinite(z)
        if not seen.any():
            continue
        b = np.where(pip > 1e-8, effects / np.maximum(pip, 1e-8), 0.0)
        fit = _ld_times(R, (alpha * b).T).T
        total = np.sum(fit, axis=0)
        for a, s in enumerate(sets):
            left = np.where(seen, z - (total - fit[a]), 0.0)
            lead = int(s["lead"])
            if not seen[lead]:
                lead = int(np.argmax(np.where(seen, alpha[a], -1.0)))
            V = max(float(left[lead]) ** 2 - s2, 1.0)
            shrink = V / (V + s2)
            mu[a] += shrink * left / M
            var[a] += np.where(seen, s2 * shrink, V) / M**2
            lbf_variable[a] += np.where(seen, 0.5 * shrink * left * left / s2 - 0.5 * math.log1p(V / s2), 0.0)
    lw = np.log(np.maximum(pi_vec, 1e-300)) + lbf_variable
    top = lw.max(axis=1)
    lbf = top + np.log(np.sum(np.exp(lw - top[:, None]), axis=1))
    return alpha, mu, mu * mu + var, lbf, lbf_variable, sigma2


def _coloc_bf_bf_pair(
    lbf1: np.ndarray,
    lbf2: np.ndarray,
    p1: float,
    p2: float,
    p12: float,
) -> tuple[float, float, float, float, float, np.ndarray]:
    """Exact Wakefield/SuSiE coloc.bf_bf() posteriors & snp_pp_h4 for one signal pair."""
    l1 = np.asarray(lbf1, dtype=np.float64).ravel()
    l2 = np.asarray(lbf2, dtype=np.float64).ravel()
    def _lse(a: np.ndarray) -> float:
        m = float(np.max(a))
        return m + math.log(max(float(np.sum(np.exp(a - m))), 1e-300))
    ls1 = _lse(l1)
    ls2 = _lse(l2)
    l12 = l1 + l2
    ls12 = _lse(l12)
    tot = ls1 + ls2
    diff = tot - ls12
    ls_h3 = tot + math.log(max(1.0 - math.exp(-diff), 1e-300)) if diff > 1e-12 else -1e300
    lp = np.array([
        0.0,
        math.log(max(p1, 1e-300)) + ls1,
        math.log(max(p2, 1e-300)) + ls2,
        math.log(max(p1, 1e-300)) + math.log(max(p2, 1e-300)) + ls_h3,
        math.log(max(p12, 1e-300)) + ls12,
    ], dtype=np.float64)
    lp -= float(np.max(lp))
    pp = np.exp(lp); pp /= max(float(np.sum(pp)), 1e-300)
    w12 = np.exp(l12 - float(np.max(l12)))
    w12 /= max(float(np.sum(w12)), 1e-300)
    return float(pp[0]), float(pp[1]), float(pp[2]), float(pp[3]), float(pp[4]), w12


def _engine_dict_to_result(
    raw: dict[str, Any],
    p: int,
    prior_weights: np.ndarray | None,
    *,
    coverage: float = 0.95,
    extra_diag: dict[str, Any] | None = None,
    z_vec: np.ndarray | None = None,
    R_obj: Any = None,
    variant_ids: Sequence[str] | None = None,
    cohorts: list[tuple[np.ndarray, Any, np.ndarray]] | None = None,
    se: np.ndarray | None = None,
    min_purity: float = 0.0,
) -> FineMapResult:
    pip = np.asarray(raw["pip"], dtype=np.float64)
    sets = raw["sets"]
    L = len(sets)
    beta_mean = np.asarray(raw["beta_mean"], dtype=np.float64)
    pi_vec = np.full(p, 1.0 / max(p, 1), dtype=np.float64) if prior_weights is None else (
        np.asarray(prior_weights, dtype=np.float64) / float(np.sum(prior_weights))
    )
    vids_list = [str(x) for x in variant_ids] if variant_ids is not None else None
    if vids_list is not None and len(vids_list) != p:
        raise ValueError(f"variant_ids length {len(vids_list)} != p ({p})")

    a_val = raw["a"]
    phi_val = raw["phi"]
    nug_val = raw["nug"]
    if cohorts is None:
        cohorts = [(np.asarray(z_vec, dtype=np.float64), R_obj, beta_mean)]
    # z has sampling variance 1; the model adds the noise that it finds at every variant (shrinkage a and variant noise nug)
    noise = 1.0 + np.atleast_1d(np.asarray(a_val, dtype=np.float64)) + np.atleast_1d(np.asarray(nug_val, dtype=np.float64))
    alpha, mu, mu2, lbf, lbf_variable, sigma2 = _susie_ser_slots(sets, pi_vec, pip, cohorts, noise)

    def entry(s: dict[str, Any], log10bf: float | None) -> dict[str, Any]:
        ixs = [int(x) for x in s["indices"]]
        lead_j = int(s["lead"])
        min_r = float(s["purity"])
        mean_r = min_r
        med_r = min_r
        if len(ixs) <= 1:
            min_r = mean_r = med_r = 1.0
        elif R_obj is not None:
            sub = _extract_sub_ld(R_obj, ixs)
            if len(sub) > 1:
                iu = np.triu_indices(len(ixs), k=1)
                abs_r = np.abs(sub[iu])
                min_r = float(np.min(abs_r))
                mean_r = float(np.mean(abs_r))
                med_r = float(np.median(abs_r))
        cs_entry: dict[str, Any] = {
            "indices": ixs,
            "variants": ixs,
            "lead": lead_j,
            "coverage": float(s["mass"]),
            "purity": min_r,
            "min_abs_corr": min_r,
            "mean_abs_corr": mean_r,
            "median_abs_corr": med_r,
            "size": len(ixs),
            "support": float(s.get("support", 1.0)),
        }
        if log10bf is not None:
            cs_entry["cs_log10bf"] = log10bf
        if vids_list is not None:
            cs_entry["variant_ids"] = [vids_list[j] for j in ixs]
            cs_entry["lead_variant_id"] = vids_list[lead_j]
        return cs_entry

    credible_sets = [entry(s, float(b / math.log(10.0))) for s, b in zip(sets, lbf)]
    withheld = [entry(s, None) for s in raw.get("withheld", [])]
    keep = [i for i, cs in enumerate(credible_sets) if cs["purity"] >= min_purity]
    if len(keep) < L:
        credible_sets, alpha, mu, mu2, lbf, lbf_variable = [credible_sets[i] for i in keep], alpha[keep], mu[keep], mu2[keep], lbf[keep], lbf_variable[keep]

    flip = np.asarray(raw["flip"], dtype=np.float64)
    outlier = np.asarray(raw["outlier"], dtype=np.float64)
    flip_1d = flip.max(axis=0) if flip.ndim == 2 else flip
    out_1d = outlier.max(axis=0) if outlier.ndim == 2 else outlier
    n_flagged_flip = int(np.count_nonzero(flip_1d > 0.5))
    n_flagged_out = int(np.count_nonzero(out_1d > 0.5))

    s_mis = float(np.mean(phi_val)) if np.ndim(phi_val) else float(phi_val)
    background_var = raw.get("background_var")
    elbo = float(raw.get("elbo", 0.0))
    if not math.isfinite(elbo):
        elbo = 0.0
    converged_flag = bool(raw.get("converged", True))

    diag: dict[str, Any] = {
        "engine": "causal_block",
        "a": float(a_val) if np.ndim(a_val) == 0 else [float(x) for x in a_val],
        "phi": float(phi_val) if np.ndim(phi_val) == 0 else [float(x) for x in phi_val],
        "nug": float(nug_val) if np.ndim(nug_val) == 0 else [float(x) for x in nug_val],
        "background_prob": float(raw["background"]),
        "background_var": background_var,
        "odds": float(raw["odds"]),
        "K_posterior": np.asarray(raw["K"], dtype=np.float64).tolist(),
        "withheld_sets": len(withheld),
        "low_purity_sets": L - len(keep),
        "coverage_target": float(coverage),
        "n_flagged_outlier": n_flagged_out,
        "n_flagged_flip": n_flagged_flip,
        "n_active": len(keep),
        "per_variant_n": False,
        "phi_post": np.asarray(raw["phi_post"], dtype=np.float64),
    }
    if "pip_by_data" in raw:
        diag["pip_by_data"] = np.asarray(raw["pip_by_data"], dtype=np.float64)
    if "beta_by_data" in raw:
        diag["beta_by_data"] = np.asarray(raw["beta_by_data"], dtype=np.float64)
    if extra_diag:
        diag.update(extra_diag)

    res_obj = FineMapResult(
        pip=pip,
        alpha=alpha,
        mu=mu,
        mu2=mu2,
        lbf=lbf,
        lbf_variable=lbf_variable,
        credible_sets=credible_sets,
        sigma2=sigma2,
        s_mismatch=s_mis,
        tau2_inf=math.nan if background_var is None else background_var,
        outlier_prob=out_1d,
        flip_prob=flip_1d,
        beta_mean=beta_mean,
        elbo=elbo,
        converged=converged_flag,
        n_iter=int(raw.get("sweeps", 1)),
        prior_weights=pi_vec,
        diagnostics=diag,
        variant_ids=vids_list,
        se=se,
        withheld_credible_sets=withheld,
    )
    res_obj._engine_raw = raw
    return res_obj


def finemap(
    z: np.ndarray | None = None,
    R: Any = None,
    n: float | np.ndarray | None = None,
    *,
    beta: np.ndarray | None = None,
    se: np.ndarray | None = None,
    af: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    variant_ids: Sequence[str] | None = None,
    coverage: float = 0.95,
    min_purity: float = 0.0,
    annotations: np.ndarray | None = None,
    prior_weights: np.ndarray | None = None,
    background: float | None = None,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
    seed: int = 1,
) -> FineMapResult:
    """Single-cohort Bayesian fine-mapping via the unified causal-block Chow-Liu engine.

    Give z, or beta and se. se may also come with z: the result keeps it, for exports with effects per allele. The effects in the
    result itself are on the z-score scale.

    Every credible set has a "support": the probability that it is a signal rather than part of a polygenic background. Sets with less
    than one half are not among credible_sets; they are in withheld_credible_sets.

    min_purity: leave out credible sets in which some two variants have |r| below it, counted in diagnostics["low_purity_sets"]. With 0,
    the default, all are kept and each has its "purity"; susieR's min_abs_corr corresponds to 0.5. PIPs do not depend on it.
    """
    _, be, nt = validate_runtime_args(device, backend, n_threads)
    if R is None:
        raise ValueError("Reference LD panel R is required")
    if not 0.0 <= float(min_purity) <= 1.0:
        raise ValueError(f"min_purity must be between 0 and 1, got {min_purity!r}")
    z_raw, seen, from_beta_se = _observed(z, beta, se, mask)
    p = len(z_raw)
    for name, values in (("variant_ids", variant_ids), ("prior_weights", prior_weights), ("annotations", annotations), ("n", n), ("af", af)):
        if values is not None and np.ndim(values) > 0 and len(values) != p:
            raise ValueError(f"{name} must have one entry for each of the {p} variants, got {len(values)}")
    se_kept = None if se is None else standard_errors([se], seen[None, :])
    if not np.all(seen):
        idx_act = np.flatnonzero(seen)
        vids_full = [str(v) for v in variant_ids] if variant_ids is not None else None
        if len(idx_act) == 0:
            raise ValueError("All variants are masked or non-finite; at least one observed variant is required.")
        R_all = _plain_ld(R)
        if isinstance(R_all, (FactoredLD, Genotypes)):
            R_sub = type(R_all)(R_all.X[:, idx_act])
        elif sp.issparse(R_all):
            R_sub = R_all.tocsr()[idx_act][:, idx_act]
        else:
            R_sub = _extract_sub_ld(R_all, idx_act.tolist())
        n_sub = (np.asarray(n, dtype=np.float64)[idx_act] if (n is not None and np.ndim(n) > 0) else n)
        pw_sub = (np.asarray(prior_weights, dtype=np.float64)[idx_act] if prior_weights is not None else None)
        ann_sub = (np.asarray(annotations, dtype=np.float64)[idx_act] if annotations is not None else None)
        vids_sub = ([vids_full[int(i)] for i in idx_act] if vids_full is not None else None)
        inputs = {"z": z_raw[idx_act]}
        if from_beta_se:  # with af, their scale is checked
            inputs = {k: np.asarray(v, dtype=np.float64)[idx_act] for k, v in (("beta", beta), ("se", se), ("af", af)) if v is not None}
        sub_res = finemap(
            **inputs, R=R_sub, n=n_sub, coverage=coverage, min_purity=min_purity, annotations=ann_sub,
            prior_weights=pw_sub, background=background, variant_ids=vids_sub,
            device=device, backend=be, n_threads=nt, seed=seed,
        )
        L_s = sub_res.alpha.shape[0]
        pip_f = np.zeros(p, dtype=np.float64); pip_f[idx_act] = sub_res.pip
        bm_f = np.zeros(p, dtype=np.float64); bm_f[idx_act] = sub_res.beta_mean
        al_f = np.zeros((L_s, p), dtype=np.float64); mu_f = np.zeros((L_s, p), dtype=np.float64)
        mu2_f = np.zeros((L_s, p), dtype=np.float64); lv_f = np.full((L_s, p), -1e300, dtype=np.float64)
        if L_s > 0:
            al_f[:, idx_act] = sub_res.alpha; mu_f[:, idx_act] = sub_res.mu
            mu2_f[:, idx_act] = sub_res.mu2; lv_f[:, idx_act] = sub_res.lbf_variable
        out_f = np.zeros(p, dtype=np.float64); out_f[idx_act] = sub_res.outlier_prob
        flp_f = np.zeros(p, dtype=np.float64); flp_f[idx_act] = sub_res.flip_prob
        pw_f = np.zeros(p, dtype=np.float64); pw_f[idx_act] = sub_res.prior_weights
        def in_full(cs: dict[str, Any]) -> dict[str, Any]:
            ix = [int(idx_act[j]) for j in cs["indices"]]
            return dict(cs, indices=ix, variants=ix, lead=int(idx_act[cs["lead"]]))

        return FineMapResult(
            pip=pip_f, alpha=al_f, mu=mu_f, mu2=mu2_f, lbf=sub_res.lbf.copy(), lbf_variable=lv_f,
            credible_sets=[in_full(cs) for cs in sub_res.credible_sets],
            withheld_credible_sets=[in_full(cs) for cs in sub_res.withheld_credible_sets], prior_weights=pw_f, beta_mean=bm_f, sigma2=sub_res.sigma2,
            s_mismatch=sub_res.s_mismatch, tau2_inf=sub_res.tau2_inf, outlier_prob=out_f,
            flip_prob=flp_f, elbo=sub_res.elbo, converged=sub_res.converged, n_iter=sub_res.n_iter,
            diagnostics={**sub_res.diagnostics, "n_masked": int(p - len(idx_act))},
            variant_ids=vids_full, se=se_kept,
        )
    z_arr = z_raw
    n_val = validate_optional_n(n, "n", p=p, allow_vector=True) if n is not None else None
    scale_info = None
    if from_beta_se and af is not None and n_val is not None:
        b = np.asarray(beta, dtype=np.float64)
        s = np.asarray(se, dtype=np.float64)
        scale_info = check_beta_scale(b, n_val, se=s, af=af)
    pw = prior_weights
    if pw is None and annotations is not None:
        A_loc = np.asarray(annotations, dtype=np.float64)
        if A_loc.ndim == 1:
            A_loc = A_loc[:, None]
        if A_loc.ndim != 2 or A_loc.shape[0] != p or not np.all(np.isfinite(A_loc)):
            raise ValueError(f"annotations must be finite with shape ({p}, m)")
        raw0 = finemap_engine(
            z_arr, R, n=n_val, coverage=float(coverage), background=background,
            prior_weights=None, seed=int(seed), backend=be, n_threads=nt,
        )
        A_std = _standardize_annotation_design([A_loc])[0][0]
        theta_loc = _fit_ard_weights([A_std], [raw0["pip"]], A_std.shape[1])
        pw = _annotations_prior_weights(A_std, p, theta=theta_loc)
    raw = finemap_engine(
        z_arr,
        R,
        n=n_val,
        coverage=float(coverage),
        background=background,
        prior_weights=pw,
        seed=int(seed),
        backend=be,
        n_threads=nt,
    )
    extra: dict[str, Any] = {"per_variant_n": bool(n_val is not None and np.ndim(n_val) == 1)}
    if n_val is not None and np.ndim(n_val) == 0:
        extra["n"] = float(n_val)
    if scale_info is not None:
        extra["beta_scale_check"] = scale_info
    return _engine_dict_to_result(raw, p, pw, coverage=float(coverage), extra_diag=extra, z_vec=z_arr, R_obj=R, variant_ids=variant_ids, se=se_kept, min_purity=float(min_purity))


_LOCUS_FIELDS = ("z", "R", "n", "beta", "se", "af", "mask", "variant_ids", "coverage", "min_purity", "annotations", "prior_weights", "background", "seed")


def finemap_batch(
    loci: list[dict[str, Any]],
    *,
    coverage: float = 0.95,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
    seed: int = 1,
) -> dict[str, Any]:
    """finemap() for many loci, with annotation weights learned across them.

    A locus is (z, R), (z, R, n) or a dict of arguments of finemap(): z or beta and se, R, n, af, mask, variant_ids, annotations,
    prior_weights, background, coverage, min_purity, seed. Each result equals that of finemap() with these arguments.
    """
    _, be, nt = validate_runtime_args(device, backend, n_threads)
    n_loci = len(loci)
    if n_loci == 0:
        return {
            "results": [],
            "annotation_weights": None,
            "annotation_enrichment": None,
            "diagnostics": {"n_loci": 0, "em_iters": 0},
        }

    args: list[dict[str, Any]] = []
    for idx_l, item in enumerate(loci):
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            item = dict(zip(("z", "R", "n"), item))
        if not isinstance(item, dict) or item.get("R") is None:
            raise ValueError(f"loci[{idx_l}] must be a (z, R) tuple or dict containing 'R' and 'z' (or 'beta'/'se')")
        args.append({"coverage": float(coverage), "seed": int(seed), **item_arguments(item, _LOCUS_FIELDS, f"loci[{idx_l}]")})

    def _run_one_locus(kw: dict[str, Any]) -> FineMapResult:
        return finemap(**kw, device=device, backend=be, n_threads=1)

    # With annotations for every locus their weights are learned from all loci together, otherwise from each locus that has some.
    # Weights that a locus brings along are kept, as in finemap()
    some = sum("annotations" in kw for kw in args)
    together = some == n_loci
    if some and not together:
        warnings.warn(
            f"only {some} of {n_loci} loci have annotations: their weights are learned from each of these loci alone, not from all together",
            UserWarning, stacklevel=2,
        )
    A_list = [kw.pop("annotations") for kw in args] if together else []
    results = parallel_map_loci(_run_one_locus, args, nt)

    theta: np.ndarray | None = None
    em_iters = 0
    if together:
        seen = [_observed(kw.get("z"), kw.get("beta"), kw.get("se"), kw.get("mask"))[1] for kw in args]
        loci_A = []
        for A, ok in zip(A_list, seen):
            A_l = np.asarray(A, dtype=np.float64)
            A_l = A_l[:, None] if A_l.ndim == 1 else A_l
            if A_l.ndim != 2 or len(A_l) != len(ok):
                raise ValueError(f"annotations must have shape ({len(ok)}, m), got {A_l.shape}")
            loci_A.append(A_l[ok])
        n_feat = loci_A[0].shape[1]
        loci_X, _ = _standardize_annotation_design(loci_A)
        for em_it in range(2):
            em_iters = em_it + 1
            theta_new = _fit_ard_weights(loci_X, [r.pip[ok] for r, ok in zip(results, seen)], n_feat)
            if theta is not None and float(np.max(np.abs(theta_new - theta))) < 1e-3:
                theta = theta_new
                break
            theta = theta_new
            em_args = []
            for kw, X_l, ok in zip(args, loci_X, seen):
                pw = np.zeros(len(ok), dtype=np.float64)
                pw[ok] = _annotations_prior_weights(X_l, int(ok.sum()), theta=theta)
                em_args.append({"prior_weights": pw, **kw})
            results = parallel_map_loci(_run_one_locus, em_args, nt)

    ann_out = None if theta is None else theta.tolist()
    return {
        "results": results,
        "annotation_weights": ann_out,
        "annotation_enrichment": ann_out,
        "diagnostics": {"n_loci": n_loci, "em_iters": em_iters},
    }


def finemap_multi_ancestry(
    z_list: list[np.ndarray] | None = None,
    R_list: list[Any] | None = None,
    *,
    beta_list: list[np.ndarray] | None = None,
    se_list: list[np.ndarray] | None = None,
    af_list: list[np.ndarray | None] | None = None,
    n_list: list[float | np.ndarray | None] | None = None,
    info_list: Sequence[np.ndarray] | None = None,
    masks: list[np.ndarray] | None = None,
    variant_ids: Sequence[str] | None = None,
    coverage: float = 0.95,
    prior_weights: np.ndarray | None = None,
    background: float | list[float | None] | None = None,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
    seed: int = 1,
) -> FineMapResult:
    """Multi-ancestry joint Bayesian fine-mapping via the unified causal-block engine (any number of cohorts, tissues or cell types).

    Give z_list, or beta_list and se_list. se_list may also come with z_list: the result then has the standard error that turns the mean
    effect on the z-score scale into the effect per allele that the cohorts share. It is NaN for variants that a cohort lacks or has no
    standard error for, and exports leave their effects out.
    """
    _, be, nt = validate_runtime_args(device, backend, n_threads)
    if z_list is None and beta_list is not None and se_list is not None:
        if len(beta_list) != len(se_list):
            raise ValueError("beta_list and se_list must have equal length")
        if masks is not None and len(masks) != len(beta_list):
            raise ValueError("masks length mismatch: masks length must match beta_list length")
        z_list = []
        for idx_m, (b_raw, s_raw) in enumerate(zip(beta_list, se_list)):
            mk_m = None if masks is None else np.asarray(masks[idx_m], dtype=bool)
            zm, ok_bs, _ = _observed(None, b_raw, s_raw, mk_m, where=f"beta_list[{idx_m}]/se_list[{idx_m}]: ")
            if mk_m is not None and not np.all(ok_bs[mk_m]):
                raise ValueError(f"beta_list[{idx_m}]/se_list[{idx_m}] has non-finite values at unmasked positions")
            z_list.append(zm)
    if not z_list or not R_list or len(z_list) != len(R_list):
        raise ValueError("z_list and R_list must be non-empty lists of equal length")
    M = len(z_list)
    if masks is not None and len(masks) != M:
        raise ValueError("masks length mismatch: masks length must match z_list length")
    if se_list is not None and len(se_list) != M:
        raise ValueError(f"se_list has {len(se_list)} cohorts, z_list {M}")
    if n_list is not None:
        if len(n_list) != M:
            raise ValueError("n_list length must match z_list length")
        has_none = any(x is None for x in n_list)
        has_val = any(x is not None for x in n_list)
        if has_none and has_val:
            raise ValueError("n_list cannot mix numeric sample sizes with None; pass sample sizes for all cohorts or None")

    p = len(np.asarray(z_list[0]))
    if p < 1:
        raise ValueError("At least 1 variant is required")

    Z_proc: list[np.ndarray] = []
    N_proc: list[Any] = []
    obs_any = np.zeros(p, dtype=bool)
    for m in range(M):
        zm = np.asarray(z_list[m], dtype=np.float64).copy()
        if zm.ndim != 1 or len(zm) != p:
            raise ValueError(f"z_list[{m}] must be 1D of length {p}")
        if masks is None and np.any(np.isinf(zm)):
            raise ValueError(f"z_list[{m}] must be finite (NaN marks a missing variant)")
        if masks is not None:
            mk = np.asarray(masks[m], dtype=bool)
            if mk.ndim != 1 or len(mk) != p:
                raise ValueError(f"masks[{m}] must be 1D boolean of length {p}")
            if not np.all(np.isfinite(zm[mk])):
                raise ValueError(f"z_list[{m}] contains non-finite values at unmasked positions")
            zm[~mk] = np.nan
            obs_any |= mk
        else:
            obs_any |= np.isfinite(zm)
        Z_proc.append(zm)
        if n_list is not None and n_list[m] is not None:
            nm_raw = n_list[m]
            if np.ndim(nm_raw) > 0:
                nm_arr = np.asarray(nm_raw, dtype=np.float64).copy()
                obs_m = np.isfinite(zm)
                if np.any(~obs_m) and np.any(obs_m):
                    fin_n = nm_arr[obs_m & np.isfinite(nm_arr) & (nm_arr > 0.0)]
                    fill_n = float(np.median(fin_n)) if len(fin_n) else 1.0
                    nm_arr[~obs_m] = fill_n
                nm_raw = nm_arr
            N_proc.append(validate_optional_n(nm_raw, f"n_list[{m}]", p=p, allow_vector=True))
        else:
            N_proc.append(None)

    if not np.any(obs_any):
        if masks is not None:
            pi_u = np.full(p, 1.0 / max(p, 1), dtype=np.float64)
            return FineMapResult(
                pip=np.zeros(p, dtype=np.float64),
                alpha=np.zeros((0, p), dtype=np.float64),
                mu=np.zeros((0, p), dtype=np.float64),
                mu2=np.zeros((0, p), dtype=np.float64),
                lbf=np.zeros(0, dtype=np.float64),
                lbf_variable=np.zeros((0, p), dtype=np.float64),
                credible_sets=[],
                sigma2=1.0,
                s_mismatch=0.0,
                tau2_inf=0.0,
                outlier_prob=np.zeros(p, dtype=np.float64),
                flip_prob=np.zeros(p, dtype=np.float64),
                beta_mean=np.zeros(p, dtype=np.float64),
                elbo=0.0,
                converged=True,
                n_iter=0,
                prior_weights=pi_u,
                diagnostics={"engine": "causal_block", "n_ancestries": M, "sigma2_per_ancestry": [1.0] * M, "pip_by_data": np.zeros((M, p), dtype=np.float64)},
            )
        raise ValueError("At least one variant must be observed in at least one ancestry")

    pw = prior_weights
    # Sanitize masked-out entries in R_list when per-cohort masks exclude NaN variants
    R_clean_list = []
    for m_i, Rm in enumerate(R_list):
        if masks is not None:
            mk = np.asarray(masks[m_i], dtype=bool)
            if not np.all(mk) and isinstance(Rm, np.ndarray) and Rm.ndim == 2:
                R_cp = np.asarray(Rm, dtype=np.float64)
                if not np.isfinite(R_cp).all():
                    R_cp = np.where(np.isfinite(R_cp), R_cp, 0.0)
                    np.fill_diagonal(R_cp, 1.0)
                R_clean_list.append(R_cp)
                continue
        R_clean_list.append(Rm)

    # Drop completely masked-out (all-NaN) cohorts so M=2(all-masked) == M=1 bit-identically!
    if masks is None:
        for i in range(M):
            if not np.any(np.isfinite(Z_proc[i])):
                raise ValueError(f"z_list[{i}] must have at least one finite z-score")
        active_c = list(range(M))
    else:
        active_c = [i for i in range(M) if np.any(np.isfinite(Z_proc[i]))]
    Z_act = [Z_proc[i] for i in active_c]
    R_act = [R_clean_list[i] for i in active_c]
    N_act = [N_proc[i] for i in active_c]
    info_act = None if info_list is None else [info_list[i] for i in active_c]
    bg_act = [background[i] for i in active_c] if isinstance(background, (list, tuple)) else background

    def _expand_m(arr: np.ndarray, p_len: int) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float64)
        out_m = np.zeros((M, p_len), dtype=np.float64)
        if a.ndim == 1:
            out_m[active_c[0]] = a
        else:
            for k_a, orig_i in enumerate(active_c):
                out_m[orig_i] = a[k_a]
        return out_m

    def _run_active(Zl, Rl, Nl, infl, pwl):
        p_len = len(Zl[0])
        if len(Zl) == 1:
            bg1 = bg_act[0] if isinstance(bg_act, list) else bg_act
            info1 = None if infl is None else infl[0]
            out1 = finemap_engine(
                Zl[0], Rl[0], n=Nl[0], info=info1, coverage=float(coverage),
                background=bg1, prior_weights=pwl, seed=int(seed),
                backend=be, n_threads=nt,
            )
            out1["pip_by_data"] = _expand_m(out1["pip"], p_len)
            out1["flip"] = _expand_m(out1["flip"], p_len)
            out1["outlier"] = _expand_m(out1["outlier"], p_len)
            if "beta_by_data" in out1:
                out1["beta_by_data"] = _expand_m(out1["beta_by_data"], p_len)
            return out1
        outm = finemap_engine(
            Zl, Rl, n=Nl, info=infl, coverage=float(coverage),
            background=bg_act, prior_weights=pwl, seed=int(seed),
            backend=be, n_threads=nt,
        )
        if len(active_c) < M:
            outm["pip_by_data"] = _expand_m(outm.get("pip_by_data", np.zeros((len(active_c), p_len))), p_len)
            outm["flip"] = _expand_m(outm["flip"], p_len)
            outm["outlier"] = _expand_m(outm["outlier"], p_len)
            if "beta_by_data" in outm:
                outm["beta_by_data"] = _expand_m(outm["beta_by_data"], p_len)
        return outm

    if not np.all(obs_any):
        keep_idx = np.flatnonzero(obs_any)
        Z_sub = [zm[keep_idx] for zm in Z_act]
        R_sub = []
        for Rm in R_act:
            ref_m = Rm if isinstance(Rm, Reference) else Reference(Rm, p)
            if ref_m.dense is not None:
                R_sub.append(ref_m.dense[np.ix_(keep_idx, keep_idx)])
            elif ref_m.csr is not None:
                R_sub.append(ref_m.csr[keep_idx][:, keep_idx].tocsr())
            elif ref_m.X is not None:
                R_sub.append(ref_m.block(keep_idx))
            else:
                R_sub.append(ref_m.block(keep_idx))
        N_sub = [
            (nm[keep_idx] if (nm is not None and np.ndim(nm) == 1) else nm)
            for nm in N_act
        ]
        pw_sub = None if pw is None else pw[keep_idx]
        info_sub = None if info_act is None else [np.asarray(x, dtype=np.float64)[keep_idx] for x in info_act]
        raw_sub = _run_active(Z_sub, R_sub, N_sub, info_sub, pw_sub)
        pip_full = np.zeros(p, dtype=np.float64)
        pip_full[keep_idx] = raw_sub["pip"]
        beta_full = np.zeros(p, dtype=np.float64)
        beta_full[keep_idx] = raw_sub["beta_mean"]
        flip_s = np.asarray(raw_sub["flip"], dtype=np.float64)
        out_s = np.asarray(raw_sub["outlier"], dtype=np.float64)
        flip_full = np.zeros((M, p), dtype=np.float64)
        out_full = np.zeros((M, p), dtype=np.float64)
        if flip_s.ndim == 2:
            flip_full[:, keep_idx] = flip_s
            out_full[:, keep_idx] = out_s
        else:
            flip_full[0, keep_idx] = flip_s
            out_full[0, keep_idx] = out_s
        sets_full = []
        for s in raw_sub["sets"]:
            loc_f = np.zeros(p, dtype=np.float64)
            loc_f[keep_idx] = s["location"]
            sets_full.append({
                **s,
                "indices": [int(keep_idx[i]) for i in s["indices"]],
                "lead": int(keep_idx[s["lead"]]),
                "location": loc_f,
            })
        raw = {
            **raw_sub, "pip": pip_full, "beta_mean": beta_full,
            "flip": flip_full, "outlier": out_full, "sets": sets_full,
        }
        if "pip_by_data" in raw_sub:
            pbd_s = np.asarray(raw_sub["pip_by_data"], dtype=np.float64)
            pbd_full = np.zeros((M, p), dtype=np.float64)
            if pbd_s.ndim == 2:
                pbd_full[:, keep_idx] = pbd_s
            else:
                pbd_full[0, keep_idx] = pbd_s
            raw["pip_by_data"] = pbd_full
        if "beta_by_data" in raw_sub:
            bbd_s = np.asarray(raw_sub["beta_by_data"], dtype=np.float64)
            bbd_full = np.zeros((M, p), dtype=np.float64)
            if bbd_s.ndim == 2:
                bbd_full[:, keep_idx] = bbd_s
            else:
                bbd_full[0, keep_idx] = bbd_s
            raw["beta_by_data"] = bbd_full
    else:
        raw = _run_active(Z_act, R_act, N_act, info_act, pw)

    is_vec_n = any(nm is not None and np.ndim(nm) == 1 for nm in N_proc)
    return _engine_dict_to_result(
        raw, p, pw, coverage=float(coverage),
        extra_diag={"n_ancestries": M, "sigma2_per_ancestry": [1.0] * M, "per_variant_n": bool(is_vec_n)},
        variant_ids=variant_ids,
        cohorts=[
            (Z_proc[i], R_clean_list[i], raw["beta_by_data"][i] if "beta_by_data" in raw else raw["beta_mean"]) for i in active_c
        ],  # no R_obj: purity stays the best of all panels, whatever the order of the cohorts
        se=None if se_list is None else standard_errors([se_list[i] for i in active_c], np.array([np.isfinite(Z_proc[i]) for i in active_c])),
    )


def _coloc_result_from_raw(raw: dict[str, Any], priors_override: dict[str, float] | None = None) -> ColocResult:
    if priors_override is not None:
        lbf5 = np.asarray(raw["lbf5"], dtype=np.float64)
        lp = np.log(np.maximum(np.array([priors_override[f"p{k}"] for k in range(5)], dtype=np.float64), 1e-300))
        log_p = lp + lbf5
        log_p -= float(np.max(log_p))
        pp = np.exp(log_p)
        pp /= float(pp.sum())
        priors = dict(priors_override)
    else:
        pp = np.asarray(raw["pp"], dtype=np.float64)
        priors = dict(raw["priors"])
    return ColocResult(
        pp_h0=float(pp[0]),
        pp_h1=float(pp[1]),
        pp_h2=float(pp[2]),
        pp_h3=float(pp[3]),
        pp_h4=float(pp[4]),
        snp_pp_h4=np.asarray(raw["same"], dtype=np.float64),
        rho_overlap=float(raw["rho_overlap"]),
        priors=priors,
        diagnostics={
            "engine": "causal_block_bivariate",
            "lbf5": np.asarray(raw["lbf5"], dtype=np.float64).tolist(),
            "sigma_scale": raw["sigma_scale"],
        },
    )


def pbx_to_eqtl_z(
    X: np.ndarray,
    pbx_source: str | os.PathLike[str] | PbxReader,
    *,
    gene: str,
    donor_col: str | None = None,
    sample_ids: list[str] | tuple[str, ...] | np.ndarray | None = None,
    donors: list[str] | tuple[str, ...] | np.ndarray | None = None,
    cell_type_col: str | None = None,
    cell_type: str | None = None,
    cell_mask: Any = None,
    covariates: np.ndarray | None = None,
    covariate_cols: list[str] | tuple[str, ...] | None = None,
    aggregate: str = "log1p_cpm",
    rank_int: bool = False,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Compute marginal OLS cis-eQTL z-scores directly from genotypes `X` + a `.pbx` single-cell file."""
    X_a = np.asarray(X, dtype=np.float64)
    if X_a.ndim != 2:
        raise ValueError("X must be a 2D (n_samples, p_variants) array")
    if not np.all(np.isfinite(X_a)):
        raise ValueError("X must contain only finite values")
    if covariates is not None:
        c_chk = np.asarray(covariates, dtype=np.float64)
        if c_chk.ndim not in (1, 2) or c_chk.shape[0] != X_a.shape[0]:
            raise ValueError(f"covariates must have {X_a.shape[0]} rows matching X, got shape {c_chk.shape}")
        if not np.all(np.isfinite(c_chk)):
            raise ValueError("covariates must contain only finite values")
    eff_ids = sample_ids if sample_ids is not None else donors
    s_ids = None
    if eff_ids is not None:
        s_ids = [str(s) for s in eff_ids]
        if len(s_ids) != X_a.shape[0]:
            raise ValueError(f"sample_ids length {len(s_ids)} != X rows {X_a.shape[0]}")
    validate_pbx_genotype_alignment(
        pbx_source, donor_col=donor_col, sample_ids=(sample_ids if sample_ids is not None else donors),
        cell_type_col=cell_type_col, cell_type=cell_type, cell_mask=cell_mask,
    )
    ex = read_pbx_expression(
        pbx_source, gene=gene, donor_col=donor_col, cell_type_col=cell_type_col,
        cell_type=cell_type, cell_mask=cell_mask, covariate_cols=covariate_cols,
        aggregate=aggregate, rank_int=rank_int, donors=s_ids,
    )
    y_a = np.asarray(ex["y"], dtype=np.float64).ravel()
    cov_pbx = ex["covariates"]
    if len(y_a) != X_a.shape[0]:
        raise ValueError(f"Aligned .pbx sample count {len(y_a)} != X rows {X_a.shape[0]}")
    fin = np.isfinite(y_a)
    if not np.all(fin):
        if int(np.sum(fin)) < 2:
            raise ValueError("Fewer than 2 finite samples remain after excluding missing .pbx values")
        X_a = X_a[fin]; y_a = y_a[fin]
        cov_pbx = None if cov_pbx is None else cov_pbx[fin]
        if covariates is not None:
            c_t = np.asarray(covariates, dtype=np.float64)
            covariates = c_t[fin] if c_t.ndim == 2 else c_t[fin, None]
    n, p = X_a.shape
    if n < 2:
        raise ValueError(f"At least 2 samples are required for eQTL z-scores, got {n}")
    cov_list = []
    if covariates is not None:
        c_u = np.asarray(covariates, dtype=np.float64)
        cov_list.append(c_u[:, None] if c_u.ndim == 1 else c_u)
    if cov_pbx is not None:
        cov_list.append(cov_pbx)
    Xc = X_a - X_a.mean(axis=0, keepdims=True); Xc -= Xc.mean(axis=0, keepdims=True)
    yc = y_a - float(y_a.mean()); yc -= float(yc.mean())
    if cov_list:
        C_all = np.hstack(cov_list)
        Cc = C_all - C_all.mean(axis=0, keepdims=True); Cc -= Cc.mean(axis=0, keepdims=True)
        csd = np.sqrt(np.sum(Cc * Cc, axis=0))
        keep_c = (csd > 0.0) & (csd > 1e-14 * np.sqrt(np.sum(C_all * C_all, axis=0)))
        if np.any(keep_c):
            Qr, Rr = np.linalg.qr(Cc[:, keep_c] / csd[keep_c][None, :])
            dr = np.abs(np.diag(Rr))
            Qc = Qr[:, dr > 1e-9 * max(float(dr.max()) if len(dr) else 1.0, 1.0)]
            Xc = Xc - Qc @ (Qc.T @ Xc)
            yc = yc - Qc @ (Qc.T @ yc)
        else:
            Qc = np.empty((n, 0))
    else:
        Qc = np.empty((n, 0))
    dof = max(n - 2 - Qc.shape[1], 1)
    x_norm0 = np.sqrt(np.sum(X_a * X_a, axis=0))
    y_norm0 = float(np.sqrt(np.sum(y_a * y_a)))
    sx = np.sqrt(np.sum(Xc * Xc, axis=0))
    sy = float(np.sqrt(np.sum(yc * yc)))
    active_x = (sx > 0.0) & (sx > 1e-14 * x_norm0)
    if sy <= 0.0 or sy <= 1e-14 * y_norm0:
        R_eqtl = np.zeros((p, p), dtype=np.float64)
        np.fill_diagonal(R_eqtl, np.where(active_x, 1.0, 0.0))
        return np.zeros(p, dtype=np.float64), int(n), {**ex, "R_eqtl": R_eqtl}
    # Rescale unit columns before dot product so extreme scales (1e-14 or 1e+12) never under/overflow sx*sy!
    Xn = np.where(active_x[None, :], Xc / np.where(active_x[None, :], sx[None, :], 1.0), 0.0)
    yn = yc / sy
    r_v = np.where(active_x, Xn.T @ yn, 0.0)
    r_v = np.clip(r_v, -1.0 + 1e-12, 1.0 - 1e-12)
    z_eqtl = r_v * math.sqrt(float(dof))
    # Exact in-sample LD matrix of covariate-residualized eQTL genotypes (eliminates O(1/sqrt(n_eqtl)) LD mismatch!)
    R_eqtl = Xn.T @ Xn
    R_eqtl = 0.5 * (R_eqtl + R_eqtl.T)
    np.fill_diagonal(R_eqtl, np.where(active_x, 1.0, 0.0))
    ex = {**ex, "R_eqtl": R_eqtl}
    return np.asarray(z_eqtl, dtype=np.float64), int(n), ex


def _coloc_with_raw(
    z1: np.ndarray | None = None,
    z2: np.ndarray | str | os.PathLike[str] | PbxReader | None = None,
    R: Any = None,
    *,
    beta1: np.ndarray | None = None,
    se1: np.ndarray | None = None,
    beta2: np.ndarray | None = None,
    se2: np.ndarray | None = None,
    variant_ids: Sequence[str] | None = None,
    R2: Any = None,
    n1: float | np.ndarray | None = None,
    n2: float | np.ndarray | None = None,
    X2: np.ndarray | None = None,
    gene2: str | None = None,
    donor_col2: str | None = None,
    sample_ids2: list[str] | tuple[str, ...] | np.ndarray | None = None,
    donors2: list[str] | tuple[str, ...] | np.ndarray | None = None,
    cell_type_col2: str | None = None,
    cell_type2: str | None = None,
    cell_mask2: Any = None,
    covariates2: np.ndarray | None = None,
    covariate_cols2: list[str] | tuple[str, ...] | None = None,
    aggregate2: str = "log1p_cpm",
    rank_int2: bool = False,
    fit1: FineMapResult | None = None,
    fit2: FineMapResult | None = None,
    rho_overlap: float | None = None,
    p1_per_snp: float | None = None,
    p12_frac: float | None = None,
    share: float | None = None,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
    seed: int = 1,
) -> tuple[ColocResult, dict[str, Any]]:
    """coloc() and the raw result of the engine, from which coloc_batch() learns the priors"""
    _, be, nt = validate_runtime_args(device, backend, n_threads)
    z1_a, _ = _z_from_inputs(z1, beta1, se1)
    pbx_meta2: dict[str, Any] | None = None
    if is_pbx_source(z2):
        if X2 is None or gene2 is None:
            raise ValueError("X2 and gene2 must be provided when z2 is a .pbx source")
        z2_a, n2_pbx, ex2 = pbx_to_eqtl_z(
            X2, z2, gene=gene2, donor_col=donor_col2, sample_ids=sample_ids2 if sample_ids2 is not None else donors2,
            cell_type_col=cell_type_col2, cell_type=cell_type2, cell_mask=cell_mask2,
            covariates=covariates2, covariate_cols=covariate_cols2,
            aggregate=aggregate2, rank_int=rank_int2,
        )
        pbx_meta2 = {"gene_name": ex2["gene_name"], "gene_id": ex2["gene_id"], "n_samples": int(n2_pbx)}
        if R2 is None and "R_eqtl" in ex2:
            R2 = ex2["R_eqtl"]
        if n2 is None:
            n2 = float(n2_pbx)
    else:
        z2_a, _ = _z_from_inputs(z2, beta2, se2)
    p = len(z1_a)
    n1_v = validate_optional_n(n1, "n1", p=p, allow_vector=True) if n1 is not None else None
    n2_v = validate_optional_n(n2, "n2", p=p, allow_vector=True) if n2 is not None else None
    eff_share = 0.1
    if share is not None:
        eff_share = float(share)
    elif p12_frac is not None:
        eff_share = float(p12_frac)
    if not (0.0 < eff_share < 1.0):
        raise ValueError(f"share/p12_frac must be in (0, 1), got {eff_share}")

    raw1 = getattr(fit1, "_engine_raw", None) if fit1 is not None else None
    raw2 = getattr(fit2, "_engine_raw", None) if fit2 is not None else None
    raw = colocalize_engine(
        z1_a, z2_a, R, R2=R2, n1=n1_v, n2=n2_v,
        share=eff_share, p1_per_snp=p1_per_snp, rho_overlap=rho_overlap,
        fit1_raw=raw1, fit2_raw=raw2,
        seed=int(seed), backend=be, n_threads=nt,
    )
    res_c = _coloc_result_from_raw(raw)
    if variant_ids is not None:
        vids_c = [str(x) for x in variant_ids]
        if len(vids_c) != p:
            raise ValueError(f"variant_ids length {len(vids_c)} != p ({p})")
        res_c.variant_ids = vids_c
    f1_raw = raw.get("fit1")
    f2_raw = raw.get("fit2")
    if f1_raw is not None and f2_raw is not None:
        r_f1 = _engine_dict_to_result(f1_raw, p, None, z_vec=z1_a, R_obj=R, variant_ids=res_c.variant_ids)
        r_f2 = _engine_dict_to_result(f2_raw, p, None, z_vec=z2_a, R_obj=(R2 if R2 is not None else R), variant_ids=res_c.variant_ids)
        p1_s = float(p1_per_snp) if p1_per_snp is not None else 1e-4
        p12_s = p1_s * eff_share
        sig_pairs: list[dict[str, Any]] = []
        for i1, cs1 in enumerate(r_f1.credible_sets):
            for i2, cs2 in enumerate(r_f2.credible_sets):
                h0, h1, h2, h3, h4, sp_h4 = _coloc_bf_bf_pair(r_f1.lbf_variable[i1], r_f2.lbf_variable[i2], p1_s, p1_s, p12_s)
                entry_sp: dict[str, Any] = {
                    "cs1": i1 + 1, "cs2": i2 + 1,
                    "lead1": int(cs1["lead"]), "lead2": int(cs2["lead"]),
                    "pp_h0": h0, "pp_h1": h1, "pp_h2": h2, "pp_h3": h3, "pp_h4": h4,
                    "snp_pp_h4": sp_h4,
                }
                if res_c.variant_ids is not None:
                    entry_sp["lead1_variant_id"] = res_c.variant_ids[int(cs1["lead"])]
                    entry_sp["lead2_variant_id"] = res_c.variant_ids[int(cs2["lead"])]
                sig_pairs.append(entry_sp)
        res_c.signal_pairs = sig_pairs
    if pbx_meta2 is not None:
        res_c.diagnostics["pbx"] = pbx_meta2
    return res_c, raw


def coloc(
    z1: np.ndarray | None = None,
    z2: np.ndarray | str | os.PathLike[str] | PbxReader | None = None,
    R: Any = None,
    *,
    beta1: np.ndarray | None = None,
    se1: np.ndarray | None = None,
    beta2: np.ndarray | None = None,
    se2: np.ndarray | None = None,
    variant_ids: Sequence[str] | None = None,
    R2: Any = None,
    n1: float | np.ndarray | None = None,
    n2: float | np.ndarray | None = None,
    X2: np.ndarray | None = None,
    gene2: str | None = None,
    donor_col2: str | None = None,
    sample_ids2: list[str] | tuple[str, ...] | np.ndarray | None = None,
    donors2: list[str] | tuple[str, ...] | np.ndarray | None = None,
    cell_type_col2: str | None = None,
    cell_type2: str | None = None,
    cell_mask2: Any = None,
    covariates2: np.ndarray | None = None,
    covariate_cols2: list[str] | tuple[str, ...] | None = None,
    aggregate2: str = "log1p_cpm",
    rank_int2: bool = False,
    fit1: FineMapResult | None = None,
    fit2: FineMapResult | None = None,
    rho_overlap: float | None = None,
    p1_per_snp: float | None = None,
    p12_frac: float | None = None,
    share: float | None = None,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
    seed: int = 1,
) -> ColocResult:
    """First-principles O(p) joint bivariate Bayesian colocalization."""
    return _coloc_with_raw(
        z1=z1, z2=z2, R=R, beta1=beta1, se1=se1, beta2=beta2,
        se2=se2, variant_ids=variant_ids, R2=R2, n1=n1, n2=n2, X2=X2,
        gene2=gene2, donor_col2=donor_col2, sample_ids2=sample_ids2, donors2=donors2, cell_type_col2=cell_type_col2, cell_type2=cell_type2,
        cell_mask2=cell_mask2, covariates2=covariates2, covariate_cols2=covariate_cols2, aggregate2=aggregate2, rank_int2=rank_int2, fit1=fit1,
        fit2=fit2, rho_overlap=rho_overlap, p1_per_snp=p1_per_snp, p12_frac=p12_frac, share=share, device=device,
        backend=backend, n_threads=n_threads, seed=seed,
    )[0]


_PAIR_FIELDS = (
    "z1", "z2", "R", "beta1", "se1", "beta2", "se2", "variant_ids",
    "R2", "n1", "n2", "X2", "gene2", "donor_col2", "sample_ids2", "donors2",
    "cell_type_col2", "cell_type2", "cell_mask2", "covariates2", "covariate_cols2", "aggregate2", "rank_int2", "fit1",
    "fit2", "rho_overlap", "p1_per_snp", "p12_frac", "share", "seed",
)


def coloc_batch(
    pairs: list[dict[str, Any]],
    *,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
    seed: int = 1,
) -> dict[str, Any]:
    """coloc() for many pairs of traits, with the priors p0 to p4 learned across them (EM over the Bayes factors of the pairs).

    A pair is (z1, z2, R), (z1, z2, R, R2) or a dict of arguments of coloc(). Bayes factors, variant_ids and signal_pairs are those of
    coloc() with these arguments; pp_h0 to pp_h4 use the learned priors.
    """
    _, be, nt = validate_runtime_args(device, backend, n_threads)
    n_pairs = len(pairs)
    if n_pairs == 0:
        return {
            "results": [],
            "learned_priors": {"p0": 0.2, "p1": 0.2, "p2": 0.2, "p3": 0.2, "p4": 0.2},
            "diagnostics": {"n_pairs": 0, "em_iters": 0, "converged": True},
        }

    args: list[dict[str, Any]] = []
    for idx_p, item in enumerate(pairs):
        if isinstance(item, (tuple, list)) and len(item) >= 3:
            item = dict(zip(("z1", "z2", "R", "R2"), item))
        if not isinstance(item, dict) or item.get("R") is None:
            raise ValueError(f"pairs[{idx_p}] must be a (z1, z2, R) tuple or dict containing 'R', 'z1' (or 'beta1'/'se1') and 'z2' (or 'beta2'/'se2')")
        args.append({"seed": int(seed), **item_arguments(item, _PAIR_FIELDS, f"pairs[{idx_p}]")})

    done = parallel_map_loci(lambda kw: _coloc_with_raw(**kw, device=device, backend=be, n_threads=1), args, nt)
    raw_list = [raw for _, raw in done]
    lbf5_mat = np.array([raw["lbf5"] for raw in raw_list], dtype=np.float64)

    # Real multi-iteration empirical-Bayes EM over per-signal-pair (p0, p1, p2, p3, p4):
    # Each locus with K1*K2 signal pairs contributes n_pairs_i distinct pairs under H3 and (n_pairs_i - 1) distinct + 1 shared under H4
    # (reduces identically to locus-level EM when K1=K2=1; prevents multi-signal H3 loci from snowballing p4 -> 0.99!).
    n_sig_pairs = np.array(
        [max(int(r.get("n_signals_1", 1)) * int(r.get("n_signals_2", 1)), 1) for r in raw_list],
        dtype=np.float64,
    )
    pi0 = np.array([0.50, 0.15, 0.15, 0.16, 0.04], dtype=np.float64)
    alpha_dir = 5.0 * pi0
    pi = pi0.copy()
    em_iters = 0
    converged = False
    ll_prev = -float("inf")
    for it in range(50):
        em_iters = it + 1
        lp = np.log(np.maximum(pi, 1e-300))
        log_q = lbf5_mat + lp[None, :]
        mx = np.max(log_q, axis=1, keepdims=True)
        lse = mx[:, 0] + np.log(np.sum(np.exp(log_q - mx), axis=1))
        ll = float(np.sum(lse))
        q = np.exp(log_q - lse[:, None])
        eff_counts = np.array([
            float(np.sum(q[:, 0])),
            float(np.sum(q[:, 1])),
            float(np.sum(q[:, 2])),
            float(np.sum(q[:, 3] * n_sig_pairs + q[:, 4] * (n_sig_pairs - 1.0))),
            float(np.sum(q[:, 4])),
        ], dtype=np.float64)
        pi_new = (eff_counts + alpha_dir) / (float(np.sum(eff_counts)) + float(alpha_dir.sum()))
        diff = float(np.max(np.abs(pi_new - pi)))
        pi = pi_new
        if it >= 1 and diff < 1e-6 and abs(ll - ll_prev) < 1e-7:
            converged = True
            break
        ll_prev = ll

    learned = {f"p{k}": float(pi[k]) for k in range(5)}
    results = []
    for alone, raw in done:  # the pair as coloc() gives it, with the probabilities under the learned priors
        res = _coloc_result_from_raw(raw, priors_override=learned)
        res.variant_ids, res.signal_pairs = alone.variant_ids, alone.signal_pairs
        res.diagnostics = {**alone.diagnostics, **res.diagnostics}
        results.append(res)
    return {
        "results": results,
        "learned_priors": learned,
        "diagnostics": {
            "n_pairs": n_pairs,
            "em_iters": em_iters,
            "converged": converged,
        },
    }


def coloc_multi(
    z_list: list[np.ndarray],
    R: Any,
    n_list: list[float | np.ndarray | None] | None = None,
    trait_names: list[str] | None = None,
    *,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
    seed: int = 1,
) -> dict[str, Any]:
    """Multi-trait colocalization returning complete-linkage clusters, pairwise_pp_h4, rho_matrix, and diagnostics."""
    _, be, nt = validate_runtime_args(device, backend, n_threads)
    T = len(z_list)
    if T < 2:
        raise ValueError("coloc_multi requires at least 2 traits")
    names: list[str | int] = list(trait_names) if trait_names is not None else list(range(T))
    if len(names) != T:
        raise ValueError("trait_names length mismatch")
    if n_list is not None and len(n_list) != T:
        raise ValueError("n_list length mismatch")

    z_arrs = [np.asarray(z, dtype=np.float64) for z in z_list]
    p = len(z_arrs[0])
    if any(z.ndim != 1 or len(z) != p or not np.all(np.isfinite(z)) for z in z_arrs):
        raise ValueError("Every trait z-score vector must be finite 1D of identical length")
    ref = R if isinstance(R, Reference) else Reference(R, p)
    n_vals = [
        validate_optional_n(n_list[t], f"n_list[{t}]", p=p, allow_vector=True)
        if (n_list is not None and n_list[t] is not None) else None
        for t in range(T)
    ]

    # Fit each trait ONCE and reuse across all T*(T-1)/2 pairs!
    fits = [
        finemap_engine(z_arrs[t], ref, n=n_vals[t], seed=int(seed), backend=be, n_threads=nt)
        for t in range(T)
    ]
    pw_h4 = np.eye(T, dtype=np.float64)
    rho_mat = np.eye(T, dtype=np.float64)
    pair_res: dict[tuple[int, int], ColocResult] = {}
    for i in range(T):
        for j in range(i + 1, T):
            raw_ij = colocalize_engine(
                z_arrs[i], z_arrs[j], ref, n1=n_vals[i], n2=n_vals[j],
                fit1_raw=fits[i], fit2_raw=fits[j],
                seed=int(seed), backend=be, n_threads=nt,
            )
            cr = _coloc_result_from_raw(raw_ij)
            pw_h4[i, j] = pw_h4[j, i] = cr.pp_h4
            rho_mat[i, j] = rho_mat[j, i] = cr.rho_overlap
            pair_res[(i, j)] = cr

    # Per-trait normalized causal distributions q_t(j) counted EXACTLY ONCE per trait (zero K(K-1)/2 double-counting!).
    q_traits: list[np.ndarray] = []
    for t in range(T):
        pt = np.clip(np.asarray(fits[t]["pip"], dtype=np.float64), 0.0, 1.0)
        s_pt = float(pt.sum())
        if s_pt > 1e-12:
            q_traits.append(pt / s_pt)
        else:
            q_traits.append(np.full(p, 1.0 / max(p, 1), dtype=np.float64))

    def _joint_cluster_stats(clu_idx: list[int]) -> tuple[float, np.ndarray]:
        """Exact once-per-trait joint colocalization posterior & SNP posterior for trait subset clu_idx."""
        k_c = len(clu_idx)
        log_w = np.zeros(p, dtype=np.float64)
        for t in clu_idx:
            log_w += np.log(np.maximum(q_traits[t], 1e-300))
        mx_w = float(np.max(log_w))
        w_unnorm = np.exp(log_w - mx_w)
        sum_w = float(w_unnorm.sum())
        snp_pp_c = w_unnorm / max(sum_w, 1e-300)
        # Joint H4 vs H3 Bayes factor: p^(k-1) * sum_j prod_{t in clu} q_t(j) against distinct causals (1.0)
        # with prior odds share^(k-1) (share = 0.1)!
        log_bf_joint = (k_c - 1) * math.log(max(p, 1)) + mx_w + math.log(max(sum_w, 1e-300))
        log_odds_joint = log_bf_joint + (k_c - 1) * math.log(0.1 / 0.9)
        pp_joint_h4 = float(1.0 / (1.0 + math.exp(-min(max(log_odds_joint, -50.0), 50.0))))
        min_pw = float(min(pw_h4[a, b] for ia, a in enumerate(clu_idx) for b in clu_idx[ia + 1 :]))
        return float(min(pp_joint_h4, min_pw)), snp_pp_c

    # Joint-overlap hierarchical clustering: ONLY merge C1 + C2 when ALL traits in C1 U C2 genuinely share a variant!
    active: list[list[int]] = [[t] for t in range(T)]
    while len(active) >= 2:
        best_score = 0.0
        best_pair = (-1, -1)
        for ci in range(len(active)):
            for cj in range(ci + 1, len(active)):
                cand = sorted(active[ci] + active[cj])
                sc, _ = _joint_cluster_stats(cand)
                if sc > best_score:
                    best_score = sc
                    best_pair = (ci, cj)
        if best_score < 0.5 or best_pair[0] < 0:
            break
        ci, cj = best_pair
        active[ci] = sorted(active[ci] + active[cj])
        active.pop(cj)

    clusters: list[dict[str, Any]] = []
    for clu in active:
        if len(clu) < 2:
            continue
        pair_vals = [pw_h4[a, b] for idx_a, a in enumerate(clu) for b in clu[idx_a + 1 :]]
        post, snp_pp = _joint_cluster_stats(clu)
        clusters.append({
            "traits": [names[t] for t in clu],
            "trait_indices": [int(t) for t in clu],
            "posterior": post,
            "mean_pairwise_pp_h4": float(np.mean(pair_vals)),
            "top_snp": int(np.argmax(snp_pp)),
            "snp_pp": snp_pp.tolist(),
        })
    clusters.sort(key=lambda d: (-d["posterior"], -len(d["traits"])))

    return {
        "clusters": clusters,
        "pairwise_pp_h4": pw_h4,
        "rho_matrix": rho_mat,
        "diagnostics": {
            "n_traits": int(T),
            "n_clusters": int(len(clusters)),
            "n_variants": int(p),
        },
    }
