"""Multi-ancestry joint fine-mapping with correlated heterogeneous effects."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ._finemap import (
    _compute_expected_spectral_energy,
    _clean_z_bayesian,
    _estimate_noise_params,
    _fit_ard_logistic_weights,
    _solve_single_locus,
)
from ._spectral import (
    SpectralLD,
    apply_isolated_ld_variance,
    logsumexp_1d,
    prepare_spectral_ld,
    sigmoid,
    softmax_1d,
    spectral_variance,
    validate_optional_n,
    validate_runtime_args,
    validate_z_R,
)
from ._types import FineMapResult


def _mv_ser_step(
    a_mat: np.ndarray,
    c_mat: np.ndarray,
    scale_vec: np.ndarray,
    log_pi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Exact O(M*p) multivariate SER with shared+independent prior W = v_sh s s^T + v_in diag(s^2).

    a_mat, c_mat: shape (M, p) (0 where masked/absent).
    Returns (alpha, mu_mat, mu2_mat, lbf_var, lbf_model, v_opt, rho_opt).
    """
    M, p = a_mat.shape
    a_safe = np.maximum(a_mat, 0.0)
    any_pos = np.any(a_safe > 1e-12, axis=0) & np.isfinite(log_pi) & (log_pi > -1e9)
    if not np.any(any_pos):
        alpha = softmax_1d(log_pi)
        return (
            alpha,
            np.zeros((M, p)),
            np.zeros((M, p)),
            np.zeros(p),
            0.0,
            0.0,
            0.0,
        )

    s = scale_vec[:, None]  # (M, 1)
    s2 = s * s
    ap = a_safe[:, any_pos] * s2  # (M, m_pos)
    cp = c_mat[:, any_pos] * s    # (M, m_pos)
    lp = log_pi[any_pos]          # (m_pos,)

    # Smooth C^inf upper bound for v_tot from scaled sufficient stats (vanishes smoothly
    # as a_{mj} -> 0 so tiny cross-LD on masked variants never explodes v_hi).
    a_col_max = np.max(ap, axis=0, keepdims=True)
    v_mle = np.maximum(0.0, cp * cp - ap) / (ap * ap + 1e-6 * (a_col_max * a_col_max))
    v_max = float(np.max(v_mle))
    if v_max <= 1e-12:
        alpha = softmax_1d(log_pi)
        return (
            alpha,
            np.zeros((M, p)),
            np.zeros((M, p)),
            np.zeros(p),
            0.0,
            0.0,
            0.0,
        )

    v_hi = max(v_max * 4.0, 1.0)
    v_lo = max(1e-6, v_hi * 1e-7)
    v_grid = np.geomspace(v_lo, v_hi, 17)
    rho_grid = np.array([0.0, 0.4, 0.75, 0.95], dtype=np.float64)

    def eval_lbf(v_tot: float, rho: float) -> np.ndarray:
        v_sh = rho * v_tot
        v_in = (1.0 - rho) * v_tot
        d = 1.0 + v_in * ap                  # (M, m_pos)
        inv_d = 1.0 / d
        t_sum = np.sum(ap * inv_d, axis=0)   # (m_pos,)
        u_sum = np.sum(cp * inv_d, axis=0)   # (m_pos,)
        denom = 1.0 + v_sh * t_sum
        logdet = np.sum(np.log(d), axis=0) + np.log(denom)
        quad = np.sum(v_in * (cp * cp) * inv_d, axis=0) + v_sh * (u_sum * u_sum) / denom
        return 0.5 * (-logdet + quad)

    lp_norm = logsumexp_1d(lp)
    best_obj = 0.0
    best_v = 0.0
    best_rho = 0.75
    for rho in rho_grid:
        for vt in v_grid:
            lv = eval_lbf(float(vt), float(rho))
            obj = logsumexp_1d(lp + lv) - lp_norm
            if obj > best_obj:
                best_obj = obj
                best_v = float(vt)
                best_rho = float(rho)

    # Local refinement around best_v
    if best_v > 0.0:
        vi = int(np.argmin(np.abs(v_grid - best_v)))
        v_fine = np.geomspace(float(v_grid[max(0, vi - 1)]), float(v_grid[min(len(v_grid) - 1, vi + 1)]), 9)
        for vt in v_fine:
            lv = eval_lbf(float(vt), best_rho)
            obj = logsumexp_1d(lp + lv) - lp_norm
            if obj > best_obj:
                best_obj = obj
                best_v = float(vt)

    if best_obj <= 1e-10 or best_v <= 0.0:
        alpha = softmax_1d(log_pi)
        return alpha, np.zeros((M, p)), np.zeros((M, p)), np.zeros(p), 0.0, 0.0, 0.0

    lbf_var = np.zeros(p, dtype=np.float64)
    lbf_var[any_pos] = eval_lbf(best_v, best_rho)

    # Exact posterior mean and diagonal variance of beta_{m} | gamma=j via Woodbury
    v_sh = best_rho * best_v
    v_in = (1.0 - best_rho) * best_v
    mu_mat = np.zeros((M, p), dtype=np.float64)
    mu2_mat = np.zeros((M, p), dtype=np.float64)

    # Posterior mean and marginal variance in scaled coordinates beta_tilde = beta / s
    # via Woodbury: Cov(beta_tilde | y) = v_in D^{-1} + (v_sh / denom) (D^{-1} 1)(D^{-1} 1)^T,
    # where D = I + v_in A_tilde and denom = 1 + v_sh sum(a_tilde / d).
    d = 1.0 + v_in * ap
    inv_d = 1.0 / d
    denom = 1.0 + v_sh * np.sum(ap * inv_d, axis=0)  # (m_pos,)
    u_sum = np.sum(cp * inv_d, axis=0)               # (m_pos,)
    mu_tilde = v_in * cp * inv_d + (v_sh / denom)[None, :] * u_sum[None, :] * inv_d
    var_tilde = v_in * inv_d + (v_sh / denom)[None, :] * (inv_d * inv_d)
    mu_pos = mu_tilde * s
    var_pos = np.maximum(0.0, var_tilde * s2)
    mu_mat[:, any_pos] = mu_pos
    mu2_mat[:, any_pos] = mu_pos * mu_pos + var_pos

    logit = np.where(any_pos, log_pi + lbf_var, -np.inf)
    alpha = softmax_1d(logit)
    return alpha, mu_mat, mu2_mat, lbf_var, float(best_obj), float(best_v), float(best_rho)


def _extract_mv_cs(
    R_list: list[np.ndarray],
    masks: list[np.ndarray],
    alphas: list[np.ndarray],
    lbfs: list[float],
    vs: list[float],
    q_active: list[float],
    coverage: float,
    lbf_min: float,
    fin_masks: list[np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Extract purity-filtered credible sets across ancestries (max pairwise |r| across ancestries)."""
    css: list[dict[str, Any]] = []
    seen_sets: list[set[int]] = []
    p = masks[0].shape[0]
    min_purity = 0.5

    comp_order = sorted(range(len(alphas)), key=lambda i: (-lbfs[i], -vs[i], i))
    for l_idx in comp_order:
        alpha, lbf, vl, qa = alphas[l_idx], lbfs[l_idx], vs[l_idx], q_active[l_idx]
        if vl <= 0.0 or lbf < lbf_min or qa < 0.5:
            continue
        order = np.argsort(-alpha, kind="mergesort")
        csum = np.cumsum(alpha[order])
        k = min(int(np.searchsorted(csum, coverage, side="left")) + 1, p)
        if k < p:
            thresh = alpha[order[k - 1]]
            while k < p and (thresh - alpha[order[k]]) <= 1e-8:
                k += 1
        idx = sorted(int(i) for i in order[:k])
        cov_actual = math.fsum(alpha[idx].tolist())
        if len(idx) == 1:
            min_r = 1.0
            med_r = 1.0
            purity = 1.0
            passes_purity = True
        else:
            # Pairwise maximum |r| across ancestries where both variants are present
            sub_max = np.zeros((len(idx), len(idx)), dtype=np.float64)
            idx_arr = np.array(idx, dtype=np.int64)
            for m_i, (R_m, mask_m) in enumerate(zip(R_list, masks)):
                present = mask_m[idx_arr]
                if not np.any(present):
                    continue
                if fin_masks is not None:
                    fin_sub = fin_masks[m_i][np.ix_(idx_arr, idx_arr)]
                    both = (present[:, None] | present[None, :]) & fin_sub
                else:
                    both = np.outer(present, present)
                sub_m = np.abs(R_m[np.ix_(idx_arr, idx_arr)])
                sub_max = np.where(both, np.maximum(sub_max, sub_m), sub_max)
            np.fill_diagonal(sub_max, 1.0)
            min_r = float(np.min(sub_max))
            iu, ju = np.triu_indices(len(idx), k=1)
            tri = 0.5 * (sub_max[iu, ju] + sub_max[ju, iu])
            med_r = float(np.median(tri))
            w = alpha[idx] / max(1e-18, cov_actual)
            ww = w[iu] * w[ju]
            denom = math.fsum(ww.tolist())
            if 2.0 * denom <= 1e-12:
                purity = 1.0
                passes_purity = True
            else:
                centered = math.fsum((ww * (tri - min_purity)).tolist())
                passes_purity = centered >= 0.0
                purity = math.fsum((ww * tri).tolist()) / denom
        if not passes_purity:
            continue
        iset = set(idx)
        if any(len(iset & prev) >= 0.5 * min(len(iset), len(prev)) for prev in seen_sets):
            continue
        css.append({
            "component": int(l_idx),
            "indices": idx,
            "coverage": cov_actual,
            "requested_coverage": float(coverage),
            "min_abs_corr": min_r,
            "median_abs_corr": med_r,
            "lbf": float(lbf),
            "posterior_active": float(qa),
            "size": int(len(idx)),
        })
        seen_sets.append(iset)

    css.sort(key=lambda d: (-d["lbf"], d["indices"][0]))
    return css


def _solve_multi_core(
    z_list: list[np.ndarray],
    R_list: list[np.ndarray],
    n_list: list[float] | None,
    masks: list[np.ndarray] | None,
    log_pi: np.ndarray | None,
    coverage: float,
    device: str | None,
    backend: str,
    n_threads: int,
) -> FineMapResult:
    use_native = (backend != "numpy")
    M = len(z_list)
    if M == 1:
        if masks is not None:
            if len(masks) != 1:
                raise ValueError("masks length mismatch")
            z0 = np.asarray(z_list[0], dtype=np.float64)
            R0 = np.asarray(R_list[0], dtype=np.float64)
            if z0.ndim != 1:
                raise ValueError(f"z must be 1D, got shape {z0.shape}")
            p = z0.shape[0]
            if p == 0:
                raise ValueError("z must be non-empty")
            if R0.ndim != 2 or R0.shape != (p, p):
                raise ValueError(f"R must have shape ({p}, {p}), got {R0.shape}")
            mk = np.asarray(masks[0], dtype=bool)
            if mk.shape != (p,):
                raise ValueError("Mask 0 shape mismatch")
            if not np.any(mk):
                return FineMapResult(
                    pip=np.zeros(p), alpha=np.zeros((0, p)), mu=np.zeros((0, p)), mu2=np.zeros((0, p)),
                    lbf=np.zeros(0), lbf_variable=np.zeros((0, p)), credible_sets=[],
                    prior_weights=np.full(p, 1.0 / p), beta_mean=np.zeros(p),
                    sigma2=1.0, s_mismatch=0.0, tau2_inf=0.0,
                    outlier_prob=np.zeros(p), flip_prob=np.zeros(p),
                    elbo=0.0, converged=True, n_iter=0, diagnostics={"n_ancestries": 1, "n_cs": 0},
                )
            if not np.all(mk):
                lp_sub = log_pi[mk] if log_pi is not None else None
                sub = _solve_single_locus(z0[mk], R0[np.ix_(mk, mk)], log_pi=lp_sub, coverage=float(coverage), n=n_list[0] if n_list else None, device=device, backend=backend, n_threads=n_threads)
                pip = np.zeros(p); pip[mk] = sub.pip
                bm = np.zeros(p); bm[mk] = sub.beta_mean
                fp = np.zeros(p); fp[mk] = sub.flip_prob
                op = np.zeros(p); op[mk] = sub.outlier_prob
                pw = np.zeros(p); pw[mk] = sub.prior_weights
                pos_idx = np.where(mk)[0]
                L = sub.alpha.shape[0]
                al = np.zeros((L, p)); al[:, mk] = sub.alpha
                mu = np.zeros((L, p)); mu[:, mk] = sub.mu
                mu2 = np.zeros((L, p)); mu2[:, mk] = sub.mu2
                lv = np.zeros((L, p)); lv[:, mk] = sub.lbf_variable
                css = []
                for cs in sub.credible_sets:
                    c2 = dict(cs)
                    c2["indices"] = [int(pos_idx[i]) for i in cs["indices"]]
                    css.append(c2)
                return FineMapResult(
                    pip=pip, alpha=al, mu=mu, mu2=mu2, lbf=sub.lbf, lbf_variable=lv,
                    credible_sets=css, prior_weights=pw, beta_mean=bm,
                    sigma2=sub.sigma2, s_mismatch=sub.s_mismatch, tau2_inf=sub.tau2_inf,
                    outlier_prob=op, flip_prob=fp, elbo=sub.elbo,
                    converged=sub.converged, n_iter=sub.n_iter, diagnostics=sub.diagnostics,
                )
        return _solve_single_locus(z_list[0], R_list[0], log_pi=log_pi, coverage=float(coverage), n=n_list[0] if n_list else None, device=device, backend=backend, n_threads=n_threads)

    p = np.asarray(z_list[0]).shape[0]
    if p == 0:
        raise ValueError("Empty z vector")

    if masks is None:
        mask_arrs = [np.ones(p, dtype=bool) for _ in range(M)]
    else:
        if len(masks) != M:
            raise ValueError("masks length mismatch")
        mask_arrs = [np.asarray(m, dtype=bool) for m in masks]

    for m in range(M):
        if mask_arrs[m].shape != (p,):
            raise ValueError(f"Mask {m} shape mismatch")
    any_obs = np.logical_or.reduce(mask_arrs)

    R_full_list: list[np.ndarray] = []
    R_fin_list: list[np.ndarray] = []
    specs: list[SpectralLD | None] = []
    lam_clean_list: list[np.ndarray] = []
    lam_iso_list: list[np.ndarray] = []
    cross_list: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = []
    uz_list: list[np.ndarray] = []
    flip_prob = np.zeros(p, dtype=np.float64)
    outlier_prob = np.zeros(p, dtype=np.float64)

    for m in range(M):
        zm = np.asarray(z_list[m], dtype=np.float64)
        Rm = np.asarray(R_list[m], dtype=np.float64)
        if zm.shape != (p,) or Rm.shape != (p, p):
            raise ValueError(f"Ancestry {m} shape mismatch")
        mk = mask_arrs[m]
        if int(np.sum(mk)) == 0:
            R_full_list.append(np.eye(p))
            R_fin_list.append(np.eye(p, dtype=bool))
            specs.append(None)
            empty_l = np.zeros(0)
            lam_clean_list.append(empty_l)
            lam_iso_list.append(empty_l)
            cross_list.append(None)
            uz_list.append(np.zeros(0))
            continue
        z_sub, R_sub = validate_z_R(zm[mk], Rm[np.ix_(mk, mk)])
        spec = prepare_spectral_ld(R_sub, device=device)
        uz_raw = spec.U.T @ z_sub
        # fp_m and op_m from _clean_z_bayesian are already BMA-weighted by w_rep and scored
        # against the repaired neighborhood z_eff (matching single-locus _solve_single_locus).
        z_eff, fp_m, op_m, _, _, _ = _clean_z_bayesian(spec, z_sub, uz_raw, use_native=use_native, n_threads=n_threads)
        flip_prob[mk] = np.maximum(flip_prob[mk], fp_m)
        outlier_prob[mk] = np.maximum(outlier_prob[mk], op_m)
        f1 = np.isfinite(Rm)
        f2 = f1.T
        r1 = np.where(f1, Rm, 0.0)
        # Preserve the finite side when only one triangle entry of a cross-LD pair is NaN
        R_sym = np.where(f1 & f2, 0.5 * (r1 + r1.T), np.where(f1, r1, r1.T))
        np.clip(R_sym, -1.0, 1.0, out=R_sym)
        np.fill_diagonal(R_sym, 1.0)
        fin_pair = f1 | f2
        np.fill_diagonal(fin_pair, True)
        R_full_list.append(R_sym)
        R_fin_list.append(fin_pair)
        specs.append(spec)
        lam_top = float(np.max(spec.lam)) if spec.lam.size > 0 else float(spec.lam_tail)
        tol_m = max(1e-6 * max(1e-12, lam_top), max(0.0, -spec.lam_min_raw))
        lm_m = np.where((spec.lam > tol_m) | spec.is_isolated, spec.lam, 0.0)
        lam_iso_list.append(lm_m)
        miss = any_obs & (~mk)
        entry = None
        if np.any(miss):
            R_cross = R_sym[np.ix_(mk, miss)]
            if np.any(R_cross != 0.0):
                G_miss = spec.U.T @ R_cross
                pos_l = lm_m > 0.0
                G_miss[~pos_l, :] = 0.0
                if np.any(pos_l):
                    r2_schur = np.sum((G_miss[pos_l, :] * G_miss[pos_l, :]) / lm_m[pos_l, None], axis=0)
                    over = r2_schur > 1.0
                    if np.any(over):
                        G_miss[:, over] /= np.sqrt(r2_schur[over])[None, :]
                if np.any(G_miss != 0.0):
                    entry = (miss, G_miss, G_miss * G_miss)
        cross_list.append(entry)
        lam_clean_list.append(lm_m)
        uz_list.append(spec.U.T @ z_eff)

    if n_list is not None and len(n_list) == M and all(x is not None and float(x) > 0 for x in n_list):
        n_arr = np.asarray(n_list, dtype=np.float64)
        scale_vec = np.sqrt(n_arr / np.max(n_arr))
    else:
        scale_vec = np.ones(M, dtype=np.float64)

    if log_pi is None:
        lp = np.full(p, -math.log(p), dtype=np.float64)
    else:
        lp = log_pi - logsumexp_1d(log_pi)
    prior_weights = softmax_1d(lp)

    sigma2s = [1.0] * M
    s_miss = [0.0] * M
    tau2s = [0.0] * M
    for m, spec in enumerate(specs):
        if spec is not None:
            s2, sm, t2 = _estimate_noise_params(spec.lam, uz_list[m] ** 2, allow_tau=False, robust_sigma=True, is_isolated=spec.is_isolated, lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=n_threads)
            sigma2s[m], s_miss[m], tau2s[m] = s2, sm, t2

    def build_suff() -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        a_mat = np.zeros((M, p), dtype=np.float64)
        w_list: list[np.ndarray] = []
        inv_d_list: list[np.ndarray] = []
        for m, spec in enumerate(specs):
            if spec is None:
                w_list.append(np.zeros(0))
                inv_d_list.append(np.zeros(0))
                continue
            lm_m = lam_clean_list[m]
            d = spectral_variance(lm_m, sigma2s[m], s_miss[m], tau2s[m])
            d = apply_isolated_ld_variance(spec, d, lam_iso_list[m], uz_list[m], sigma2s[m], s_miss[m])
            inv_d = 1.0 / d
            a_mat[m, mask_arrs[m]] = spec.U2 @ ((lm_m * lm_m) * inv_d)
            cr = cross_list[m]
            if cr is not None:
                miss, _, G2 = cr
                a_mat[m, miss] = inv_d @ G2
            w_list.append(lm_m * inv_d)
            inv_d_list.append(inv_d)
        return a_mat, w_list, inv_d_list

    def build_c(ur_list: list[np.ndarray], w_list: list[np.ndarray], inv_d_list: list[np.ndarray]) -> np.ndarray:
        c_mat = np.zeros((M, p), dtype=np.float64)
        for m, spec in enumerate(specs):
            if spec is not None:
                c_mat[m, mask_arrs[m]] = spec.U @ (w_list[m] * ur_list[m])
                cr = cross_list[m]
                if cr is not None:
                    miss, Gm, _ = cr
                    c_mat[m, miss] = (inv_d_list[m] * ur_list[m]) @ Gm
        return c_mat

    def project_vec(m: int, v_full: np.ndarray) -> np.ndarray:
        spec = specs[m]
        assert spec is not None
        mk = mask_arrs[m]
        out_u = lam_clean_list[m] * (spec.U.T @ v_full[mk])
        cr = cross_list[m]
        if cr is not None:
            miss, Gm, _ = cr
            out_u = out_u + Gm @ v_full[miss]
        return out_u

    a_mat, w_list, inv_d_list = build_suff()
    ur_list = [u.copy() for u in uz_list]

    alphas: list[np.ndarray] = []
    mu_mats: list[np.ndarray] = []
    mu2_mats: list[np.ndarray] = []
    lbf_vars: list[np.ndarray] = []
    lbfs: list[float] = []
    vs: list[float] = []
    rhos: list[float] = []

    m_eff_max = max((sp.m_eff for sp in specs if sp is not None), default=1.0)
    log_prior_odds = math.log(1.0 + max(1.0, m_eff_max))
    lbf_enter = 0.5
    max_comp = max(1, min(p, int(math.ceil(m_eff_max * 2.0))))
    n_iter = 0
    converged = False

    def refresh_noise(allow_tau: bool = True, robust_sigma: bool = False) -> float:
        nd = 0.0
        for m, spec in enumerate(specs):
            if spec is None:
                continue
            mk = mask_arrs[m]
            lm_m = lam_clean_list[m]
            cr = cross_list[m]
            if cr is None or not alphas:
                al_s = [a[mk] for a in alphas]
                mu_s = [mm[m, mk] for mm in mu_mats]
                m2_s = [mm2[m, mk] for mm2 in mu2_mats]
                q_s, ur_s = _compute_expected_spectral_energy(spec.U, spec.U2, lm_m, uz_list[m], al_s, mu_s, m2_s)
            else:
                miss, Gm, G2 = cr
                ur_s = uz_list[m].copy()
                var_k = np.zeros_like(ur_s)
                lm2 = lm_m * lm_m
                for al_c, mm_c, mm2_c in zip(alphas, mu_mats, mu2_mats):
                    eg = lm_m * (spec.U.T @ (al_c[mk] * mm_c[m, mk])) + Gm @ (al_c[miss] * mm_c[m, miss])
                    eg2 = lm2 * (spec.U2.T @ (al_c[mk] * mm2_c[m, mk])) + G2 @ (al_c[miss] * mm2_c[m, miss])
                    ur_s = ur_s - eg
                    var_k = var_k + np.maximum(eg2 - eg * eg, 0.0)
                q_s = ur_s * ur_s + var_k
            ur_list[m] = ur_s
            s2_n, sm_n, t2_n = _estimate_noise_params(spec.lam, q_s, allow_tau=allow_tau, robust_sigma=robust_sigma, is_isolated=spec.is_isolated, lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=n_threads)
            nd = max(
                nd,
                abs(s2_n - sigma2s[m]) / max(1.0, sigma2s[m])
                + abs(sm_n - s_miss[m])
                + abs(t2_n - tau2s[m]) / max(1.0, tau2s[m])
            )
            sigma2s[m], s_miss[m], tau2s[m] = s2_n, sm_n, t2_n
        return nd

    # Sequential growth
    for _ in range(max_comp):
        c_mat = build_c(ur_list, w_list, inv_d_list)
        al, mm, mm2, lv, lm, vl, rl = _mv_ser_step(a_mat, c_mat, scale_vec, lp)
        if vl <= 0.0 or lm <= lbf_enter:
            break
        alphas.append(al)
        mu_mats.append(mm)
        mu2_mats.append(mm2)
        lbf_vars.append(lv)
        lbfs.append(lm)
        vs.append(vl)
        rhos.append(rl)
        for m, spec in enumerate(specs):
            if spec is not None:
                ur_list[m] = ur_list[m] - project_vec(m, al * mm[m])
        n_iter += 1
        refresh_noise(allow_tau=False, robust_sigma=True)
        a_mat, w_list, inv_d_list = build_suff()

    # Joint IBSS refinement
    for _ in range(50):
        n_iter += 1
        max_diff = 0.0
        for l_idx in range(len(alphas)):
            for m, spec in enumerate(specs):
                if spec is not None:
                    ur_list[m] = ur_list[m] + project_vec(m, alphas[l_idx] * mu_mats[l_idx][m])
            c_mat = build_c(ur_list, w_list, inv_d_list)
            al_n, mm_n, mm2_n, lv_n, lm_n, vl_n, rl_n = _mv_ser_step(a_mat, c_mat, scale_vec, lp)
            max_diff = max(max_diff, float(np.max(np.abs(al_n - alphas[l_idx]))))
            alphas[l_idx] = al_n
            mu_mats[l_idx] = mm_n
            mu2_mats[l_idx] = mm2_n
            lbf_vars[l_idx] = lv_n
            lbfs[l_idx] = lm_n
            vs[l_idx] = vl_n
            rhos[l_idx] = rl_n
            for m, spec in enumerate(specs):
                if spec is not None:
                    ur_list[m] = ur_list[m] - project_vec(m, al_n * mm_n[m])

        keep = [i for i, vl in enumerate(vs) if vl > 0.0 and lbfs[i] > 1e-6]
        if len(keep) < len(alphas):
            alphas = [alphas[i] for i in keep]
            mu_mats = [mu_mats[i] for i in keep]
            mu2_mats = [mu2_mats[i] for i in keep]
            lbf_vars = [lbf_vars[i] for i in keep]
            lbfs = [lbfs[i] for i in keep]
            vs = [vs[i] for i in keep]
            rhos = [rhos[i] for i in keep]
            max_diff = max(max_diff, 1e-2)

        nd = refresh_noise()
        a_mat, w_list, inv_d_list = build_suff()
        if max_diff < 1e-4 and nd < 1e-3:
            converged = True
            break

    # Sort components deterministically by descending lbf (matching _solve_single_locus)
    if alphas:
        comp_ord = sorted(range(len(alphas)), key=lambda i: (-lbfs[i], -vs[i], i))
        alphas = [alphas[i] for i in comp_ord]
        mu_mats = [mu_mats[i] for i in comp_ord]
        mu2_mats = [mu2_mats[i] for i in comp_ord]
        lbf_vars = [lbf_vars[i] for i in comp_ord]
        lbfs = [lbfs[i] for i in comp_ord]
        vs = [vs[i] for i in comp_ord]
        rhos = [rhos[i] for i in comp_ord]

    q_active = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(vs, lbfs)]
    if alphas:
        alpha_arr = np.stack(alphas, axis=0)
        # Report inverse-scale-averaged (reference ancestry 0 scale) mu & mu2
        w_sc = scale_vec / np.sum(scale_vec)
        mu_arr = np.stack([np.sum(w_sc[:, None] * mm, axis=0) for mm in mu_mats], axis=0)
        mu2_arr = np.stack([np.sum(w_sc[:, None] * mm2, axis=0) for mm2 in mu2_mats], axis=0)
        lbf_var_arr = np.stack(lbf_vars, axis=0)
        lbf_arr = np.array(lbfs, dtype=np.float64)
        qa_arr = np.array(q_active, dtype=np.float64)[:, None]
        pip = np.clip(1.0 - np.prod(1.0 - np.clip(qa_arr * alpha_arr, 0.0, 1.0), axis=0), 0.0, 1.0)
        beta_mean = np.sum(qa_arr * alpha_arr * mu_arr, axis=0)
    else:
        alpha_arr = np.zeros((0, p))
        mu_arr = np.zeros((0, p))
        mu2_arr = np.zeros((0, p))
        lbf_var_arr = np.zeros((0, p))
        lbf_arr = np.zeros(0)
        pip = np.zeros(p)
        beta_mean = np.zeros(p)

    css = _extract_mv_cs(R_full_list, mask_arrs, alphas, lbfs, vs, q_active, float(coverage), log_prior_odds, fin_masks=R_fin_list)

    return FineMapResult(
        pip=pip,
        alpha=alpha_arr,
        mu=mu_arr,
        mu2=mu2_arr,
        lbf=lbf_arr,
        lbf_variable=lbf_var_arr,
        credible_sets=css,
        prior_weights=prior_weights,
        beta_mean=beta_mean,
        sigma2=float(np.mean(sigma2s)),
        s_mismatch=float(np.mean(s_miss)),
        tau2_inf=float(np.mean(tau2s)),
        outlier_prob=np.clip(outlier_prob, 0.0, 1.0),
        flip_prob=np.clip(flip_prob, 0.0, 1.0),
        elbo=float(np.sum([max(0.0, lm) for lm in lbfs])),
        converged=bool(converged),
        n_iter=int(n_iter),
        diagnostics={
            "n_ancestries": int(M),
            "sigma2_per_ancestry": [float(x) for x in sigma2s],
            "s_mismatch_per_ancestry": [float(x) for x in s_miss],
            "tau2_per_ancestry": [float(x) for x in tau2s],
            "rho_per_component": [float(x) for x in rhos],
            "n_cs": int(len(css)),
        },
    )


def finemap_multi_ancestry(
    z_list: list[np.ndarray],
    R_list: list[np.ndarray],
    n_list: list[float] | None = None,
    masks: list[np.ndarray] | None = None,
    annotations: np.ndarray | None = None,
    coverage: float = 0.95,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
) -> FineMapResult:
    """Zero-tuning-knob multi-ancestry joint fine-mapping with per-ancestry mismatch modeling."""
    device, be, nt = validate_runtime_args(device, backend, n_threads)
    if not (np.isfinite(float(coverage)) and 0.0 < float(coverage) < 1.0):
        raise ValueError(f"coverage must be in (0, 1), got {coverage}")
    M = len(z_list)
    if M == 0 or len(R_list) != M:
        raise ValueError("z_list and R_list must be non-empty and have the same length")
    if n_list is not None:
        if len(n_list) != M:
            raise ValueError(f"n_list length {len(n_list)} != len(z_list) {M}")
        n_list = [validate_optional_n(x, f"n_list[{i}]") for i, x in enumerate(n_list)]  # type: ignore[misc]
        n_set = sum(x is not None for x in n_list)
        if 0 < n_set < M:
            raise ValueError(
                f"n_list must provide positive sample sizes for all {M} ancestries or be None; "
                f"got {n_set} of {M} non-None entries"
            )
    p = np.asarray(z_list[0]).shape[0] if np.asarray(z_list[0]).ndim >= 1 else 0
    A_arr: np.ndarray | None = None
    if annotations is not None:
        A_arr = np.asarray(annotations, dtype=np.float64)
        if A_arr.ndim == 1:
            A_arr = A_arr[:, None]
        if A_arr.ndim != 2 or A_arr.shape[0] != p:
            raise ValueError(f"annotations shape {A_arr.shape} incompatible with p={p}")
        if not np.all(np.isfinite(A_arr)):
            raise ValueError("annotations contain non-finite values")
    res = _solve_multi_core(z_list, R_list, n_list, masks, None, float(coverage), device, be, nt)
    if A_arr is not None and A_arr.shape[1] > 0:
        for _ in range(2):
            _, _, lps = _fit_ard_logistic_weights([A_arr], [res.pip])
            res = _solve_multi_core(z_list, R_list, n_list, masks, lps[0], float(coverage), device, be, nt)
    return res
