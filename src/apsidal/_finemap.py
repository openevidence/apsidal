"""Spectral-tempered infinitesimal dynamic SuSiE fine-mapping solver."""
from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.special import erf, erfcx, exp1

from . import _native
from ._pairs import pruned_pair_kernel
from ._spectral import (
    FactoredLD,
    SpectralLD,
    apply_isolated_ld_variance,
    logsumexp_1d,
    pool_nullspace_summary,
    prepare_spectral_ld,
    sigmoid,
    softmax_1d,
    spectral_variance,
    _STUDENT_T3_GAUSS_SCALE,
    _chi2_median_vec,
    _student_t3_scale_vec,
    fit_spectral_basis_is,
    _stieltjes_compress,
    fit_spectral_basis_is_decoupled,
    matern32_pool_log_lam,
    spectral_variance_scalar,
    _is_sparse_ld,
    _local_lanczos_for_meta_cols,
    _meta_overlap_scale,
    _sparse_meta_cov,
    check_beta_scale,
    validate_optional_n,
    validate_runtime_args,
    validate_z_R,
)
from ._types import FineMapResult

_CHI2_1_MEDIAN = 0.454936423119572
_SER_U25 = np.linspace(0.0, 1.0, 25, dtype=np.float64)
_SER_U13 = np.linspace(0.0, 1.0, 13, dtype=np.float64)
_SER_U13_INNER = _SER_U13[np.array([1, 2, 3, 4, 5, 7, 8, 9, 10, 11], dtype=np.int64)]
_SER_U13_EDGE = _SER_U13[1:-1]
_SER_NATIVE_MIN_P = 4096  # SIMD NumPy beats scalar-loop C++ below 4096 SNPs


def _ser_step(
    a: np.ndarray,
    c: np.ndarray,
    log_pi: np.ndarray,
    use_native: bool = True,
    n_threads: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Exact empirical-Bayes single-effect regression in precision-weighted coordinates.

    Returns (alpha, mu, mu2, lbf_var, lbf_model, V_opt).
    """
    if use_native:
        nat = _native.ser_step(a, c, log_pi, _SER_U25, _SER_U13, n_threads)
        if nat is not None:
            return nat
    p = a.shape[0]
    a_min = float(a.min()) if p > 0 else 0.0
    lp_min = float(log_pi.min()) if p > 0 else -np.inf
    lp_max = float(log_pi.max()) if p > 0 else -np.inf
    all_pos = (
        p > 0
        and a_min > 1e-12
        and lp_min > -1e9
        and math.isfinite(lp_min)
        and math.isfinite(lp_max)
    )
    if all_pos:
        a_pos = a
        c_pos = c
        lp_pos = log_pi
        z2_pos = (c_pos * c_pos) / a_pos
        v_max = float((np.maximum(0.0, z2_pos - 1.0) / a_pos).max())
        if v_max <= 1e-12:
            alpha = softmax_1d(log_pi)
            zeros = np.zeros(p, dtype=np.float64)
            return alpha, zeros, zeros, zeros, 0.0, 0.0
        a_min_pos = a_min
        pos = None
    else:
        a_safe = np.maximum(a, 0.0)
        pos = (a_safe > 1e-12) & np.isfinite(log_pi) & (log_pi > -1e9)
        if not np.any(pos):
            alpha = softmax_1d(log_pi)
            zeros = np.zeros(p, dtype=np.float64)
            return alpha, zeros, zeros, zeros, 0.0, 0.0
        a_pos = a_safe[pos]
        c_pos = c[pos]
        lp_pos = log_pi[pos]
        z2_pos = (c_pos * c_pos) / a_pos
        v_max = float((np.maximum(0.0, z2_pos - 1.0) / a_pos).max())
        if v_max <= 1e-12:
            alpha = softmax_1d(log_pi)
            zeros = np.zeros(p, dtype=np.float64)
            return alpha, zeros, zeros, zeros, 0.0, 0.0
        a_min_pos = float(a_pos.min())

    v_hi = max(v_max * 4.0, 1.0 / max(a_min_pos, 1e-6))
    v_lo = max(1e-6, v_hi * 1e-8)

    # Coarse log-grid over V > 0 (in-place SIMD NumPy, zero redundant temporaries)
    v_grid = v_lo * np.exp(_SER_U25 * math.log(v_hi / v_lo))
    lp_norm = logsumexp_1d(lp_pos)

    def _eval_grid_inplace(vg: np.ndarray) -> np.ndarray:
        av = np.outer(vg, a_pos)
        tmp = np.log1p(av)
        one_p = av + 1.0
        av /= one_p
        av *= z2_pos
        av -= tmp
        av *= 0.5
        av += lp_pos
        mx = av.max(axis=1)
        av -= mx[:, None]
        np.exp(av, out=av)
        return (mx + np.log(av.sum(axis=1))) - lp_norm

    obj_g = _eval_grid_inplace(v_grid)
    best_i = int(np.argmax(obj_g))
    best_obj = float(obj_g[best_i])
    best_v = float(v_grid[best_i])

    # Fine local log-grid refinement around best_v (skip endpoints/center already in v_grid)
    lo_i = max(0, best_i - 1)
    hi_i = min(len(v_grid) - 1, best_i + 1)
    v_f0 = float(v_grid[lo_i])
    log_fr = math.log(max(float(v_grid[hi_i]) / v_f0, 1.0))
    u_f = _SER_U13_INNER if (0 < best_i < 24) else _SER_U13_EDGE
    v_fine = v_f0 * np.exp(u_f * log_fr)
    obj_f = _eval_grid_inplace(v_fine)
    bf_i = int(np.argmax(obj_f))
    if float(obj_f[bf_i]) > best_obj:
        best_obj = float(obj_f[bf_i])
        best_v = float(v_fine[bf_i])

    # Compare against null V = 0 (lbf = 0)
    if best_obj <= 1e-10 or best_v <= 0.0:
        alpha = softmax_1d(log_pi)
        zeros = np.zeros(p, dtype=np.float64)
        return alpha, zeros, zeros, zeros, 0.0, 0.0

    av_opt = a_pos * best_v
    inv1p = 1.0 / (1.0 + av_opt)
    lbf_p = 0.5 * (-np.log1p(av_opt) + z2_pos * (av_opt * inv1p))
    pv_p = best_v * inv1p
    mu_p = pv_p * c_pos
    mu2_p = mu_p * mu_p + pv_p
    logit_p = lp_pos + lbf_p
    mx_l = float(logit_p.max())
    if not math.isfinite(mx_l):
        al_p = np.full_like(logit_p, 1.0 / max(1, logit_p.size), dtype=np.float64)
        lbf_model = mx_l - lp_norm
    else:
        ex_l = np.exp(logit_p - mx_l)
        s_l = float(ex_l.sum())
        lbf_model = (mx_l + math.log(s_l)) - lp_norm
        al_p = ex_l / s_l if (s_l > 0.0 and math.isfinite(s_l)) else np.full_like(logit_p, 1.0 / max(1, logit_p.size), dtype=np.float64)

    if all_pos:
        return al_p, mu_p, mu2_p, lbf_p, float(lbf_model), float(best_v)
    assert pos is not None
    alpha = np.zeros(p, dtype=np.float64)
    alpha[pos] = al_p
    mu = np.zeros(p, dtype=np.float64)
    mu[pos] = mu_p
    mu2 = np.zeros(p, dtype=np.float64)
    mu2[pos] = mu2_p
    lbf_var = np.zeros(p, dtype=np.float64)
    lbf_var[pos] = lbf_p
    return alpha, mu, mu2, lbf_var, float(lbf_model), float(best_v)


def _estimate_noise_4(
    lam: np.ndarray,
    q: np.ndarray,
    allow_tau: bool = True,
    robust_sigma: bool = False,
    is_isolated: np.ndarray | None = None,
    lam_min_raw: float = 0.0,
    use_native: bool = True,
    n_threads: int = 1,
    n_null_implicit: int = 0,
    q_null_implicit: float = 0.0,
    lam_tail: float = 0.0,
) -> tuple[float, float, float, float]:
    """Exact 4-parameter Stieltjes-resolvent spectral MLE with smooth Hill-2 mismatch coupling."""
    p_tot = lam.shape[0] + max(0, int(n_null_implicit))
    if p_tot <= 1:
        return 1.0, 0.0, 0.0, 0.0

    lam_p, q_p, has_null, q0_bar_pool, d0_imp = pool_nullspace_summary(
        lam,
        q,
        lam_min_raw=lam_min_raw,
        is_isolated=is_isolated,
        n_null_implicit=n_null_implicit,
        q_null_implicit=q_null_implicit,
        lam_tail=lam_tail,
    )
    pos = lam_p > 0.0
    if is_isolated is not None:
        cpl = pos & (~np.asarray(is_isolated, dtype=bool))
        if int(np.sum(cpl)) >= 4:
            pos = cpl

    la = lam_p[pos]
    qa = q_p[pos]
    n_imp_null_act = d0_imp
    n_imp_pos_act = (int(n_null_implicit) - d0_imp) if (n_null_implicit > 0 and lam_tail > 0.0) else 0
    if la.size + (1 if n_imp_pos_act > 0 else 0) < 4:
        s2, s, t2 = _estimate_noise_params(
            lam, q, allow_tau=allow_tau, robust_sigma=robust_sigma,
            is_isolated=is_isolated, lam_min_raw=lam_min_raw,
            use_native=use_native, n_threads=n_threads,
            n_null_implicit=n_null_implicit, q_null_implicit=q_null_implicit, lam_tail=lam_tail,
        )
        return s2, s, t2, 0.0

    wa = np.ones_like(la)
    is_null_v = np.zeros(la.size, dtype=bool)

    if n_imp_pos_act > 0:
        q_tail_bar = max(1e-10, max(0.0, float(q_null_implicit)) / float(n_imp_pos_act))
        la = np.concatenate((la, [float(lam_tail)]))
        qa = np.concatenate((qa, [q_tail_bar]))
        wa = np.concatenate((wa, [float(n_imp_pos_act)]))
        is_null_v = np.concatenate((is_null_v, [False]))

    null_m = lam_p == 0.0
    if is_isolated is not None:
        null_m = null_m & (~np.asarray(is_isolated, dtype=bool))
    n_null_exp = int(np.sum(null_m))
    n_null_tot = n_null_exp + n_imp_null_act
    q0_val = 0.0
    if n_null_tot > 0:
        q0_val = q0_bar_pool if n_imp_null_act > 0 else float(np.mean(q_p[null_m]))
        la = np.concatenate(([0.0], la))
        qa = np.concatenate(([max(0.0, q0_val)], qa))
        wa = np.concatenate(([float(n_null_tot)], wa))
        is_null_v = np.concatenate(([True], is_null_v))

    # During robust Init/Phase 1 (allow_tau=False), include nuisance tau2*lam^2 in the fit so
    # dense unexplained causal signals (which scale as lam^2) do not bias the linear noise floor a1.
    fit_tau = bool(allow_tau or robust_sigma)
    th = fit_spectral_basis_is(
        la, qa, wa, allow_tau=fit_tau, is_null=is_null_v, robust=robust_sigma,
        p_tot=float(p_tot), use_native=use_native,
    )
    a0, a_res, a1 = float(th[0]), float(th[1]), float(th[2])
    t2 = float(th[3]) if allow_tau else 0.0
    s2 = a0 + a1
    s = a0 / s2 if s2 > 0.0 else 0.0
    if s <= 0.0 and a_res <= 1e-12 and (n_null_tot == 0 or q0_val <= 0.0):
        s = 0.0
        s2 = a1
        a_res = 0.0
    return s2, s, t2, a_res


def _estimate_noise_params(
    lam: np.ndarray,
    q: np.ndarray,
    allow_tau: bool = True,
    robust_sigma: bool = False,
    is_isolated: np.ndarray | None = None,
    lam_min_raw: float = 0.0,
    use_native: bool = True,
    n_threads: int = 1,
    n_null_implicit: int = 0,
    q_null_implicit: float = 0.0,
    lam_tail: float = 0.0,
) -> tuple[float, float, float]:
    """Exact profile marginal-likelihood MLE for (sigma2, s, tau2) with sigma2 >= 1."""
    p_tot = lam.shape[0] + max(0, int(n_null_implicit))
    if p_tot <= 1:
        return 1.0, 0.0, 0.0

    lam_pool, q_pool, _, q0_bar_pool, d0_imp = pool_nullspace_summary(
        lam,
        q,
        lam_min_raw=lam_min_raw,
        is_isolated=is_isolated,
        n_null_implicit=n_null_implicit,
        q_null_implicit=q_null_implicit,
        lam_tail=lam_tail,
    )
    pos = lam_pool > 0.0
    if is_isolated is not None:
        pos = pos | np.asarray(is_isolated, dtype=bool)
    null_m = ~pos
    n_pos = int(np.sum(pos))
    n_null_exp = int(np.sum(null_m))
    n_imp_null_act = d0_imp
    n_imp_pos_act = (int(n_null_implicit) - d0_imp) if (n_null_implicit > 0 and lam_tail > 0.0) else 0
    q_tail_pos_bar = (max(0.0, float(q_null_implicit)) / float(n_imp_pos_act)) if n_imp_pos_act > 0 else 0.0
    n_null = n_null_exp + n_imp_null_act

    if n_pos == 0:
        if n_imp_pos_act > 0 and lam_tail > 1e-12:
            return max(1.0, float(q_null_implicit) / (float(n_imp_pos_act) * float(lam_tail))), 0.0, 0.0
        return 1.0, 0.0, 0.0

    la_r = lam_pool[pos]
    qa_r = q_pool[pos]
    la2_r = la_r * la_r
    q0_bar = max(0.0, q0_bar_pool if n_imp_null_act > 0 else (float(np.mean(q_pool[null_m])) if n_null_exp > 0 else 0.0))

    if not robust_sigma:
        # Exact continuous 3-parameter Gaussian IS-MLE in (a0, a1, tau2) with unconditional
        # ker(R) pooling (reuses fit_spectral_basis_is 3-mode Newton solver; zero tol_q or s floor).
        la = la_r
        qa = qa_r
        wa = np.ones_like(la)
        is_null_v = np.zeros(la.size, dtype=bool)
        if n_imp_pos_act > 0:
            la = np.concatenate((la, [float(lam_tail)]))
            qa = np.concatenate((qa, [max(1e-10, q_tail_pos_bar)]))
            wa = np.concatenate((wa, [float(n_imp_pos_act)]))
            is_null_v = np.concatenate((is_null_v, [False]))
        if n_null > 0:
            la = np.concatenate(([0.0], la))
            qa = np.concatenate(([q0_bar], qa))
            wa = np.concatenate(([float(n_null)], wa))
            is_null_v = np.concatenate(([True], is_null_v))
        th = fit_spectral_basis_is(
            la, qa, wa, allow_tau=allow_tau, is_null=is_null_v, robust=False,
            p_tot=float(p_tot), allow_res=False, use_native=use_native,
        )
        a0, a1 = float(th[0]), float(th[2])
        tau2_out = float(th[3]) if allow_tau else 0.0
        s2_out = a0 + a1
        s_out = a0 / s2_out if s2_out > 0.0 else 0.0
        if s_out <= 0.0 and (n_null == 0 or q0_bar <= 0.0):
            s_out = 0.0
            s2_out = a1
        return float(s2_out), float(s_out), tau2_out

    # Exact O(m)-invariant, C^infty Matern-3/2 kernel-pooled robust profile likelihood
    # over coupled modes (strictly isolated SNPs are canonical unit vectors, never mixed by eigh),
    # with continuous Gamma(nu/2, 2/nu) median and Gaussian-consistent Student-t3 scale.
    qb_r = qa_r.copy()
    lb_r = la_r.copy()
    l2b_r = la2_r.copy()
    nu_r = np.ones_like(la_r)
    cpl_r = (~np.asarray(is_isolated, dtype=bool)[pos]) if is_isolated is not None else np.ones(la_r.shape, dtype=bool)
    if int(np.sum(cpl_r)) >= 2:
        (qb_c, lb_c, l2b_c), nu_c = matern32_pool_log_lam(
            la_r[cpl_r], [qa_r[cpl_r], la_r[cpl_r], la2_r[cpl_r]], use_native=use_native,
        )
        qb_r[cpl_r] = qb_c
        lb_r[cpl_r] = lb_c
        l2b_r[cpl_r] = l2b_c
        nu_r[cpl_r] = nu_c
    med_nu = _chi2_median_vec(nu_r)
    c3_ratio = _student_t3_scale_vec(nu_r) / _STUDENT_T3_GAUSS_SCALE
    m_tot = float(n_pos + n_null + n_imp_pos_act)

    def eval_grid_robust(s_vals: np.ndarray, g_vals: np.ndarray) -> tuple[float, float, float, float]:
        s3 = s_vals[:, None, None]
        g3 = g_vals[None, :, None]
        gk = np.maximum((1.0 - s3) * lb_r[None, None, :] + s3 + g3 * l2b_r[None, None, :], 1e-12)
        rk = qb_r[None, None, :] / gk
        ratio = np.median(rk / med_nu[None, None, :], axis=2)
        s2_floor = 1.0 / np.maximum(1e-3, 1.0 - s3[:, :, 0])  # enforces sigma2 * (1 - s) >= 1
        s2 = np.maximum(s2_floor, ratio)
        sum_pos = (
            np.sum(np.log(gk), axis=2)
            + float(n_pos) * np.log(s2)
            + 4.0 * np.sum(np.log1p(rk / (3.0 * c3_ratio[None, None, :] * s2[:, :, None])), axis=2)
        )
        if n_imp_pos_act > 0:
            gk_t = np.maximum((1.0 - s_vals[:, None]) * lam_tail + s_vals[:, None] + g_vals[None, :] * (lam_tail * lam_tail), 1e-12)
            at = np.maximum(s2 * gk_t, 1e-12)
            sum_pos = sum_pos + float(n_imp_pos_act) * (np.log(at) + q_tail_pos_bar / at)
        if n_null > 0:
            a0 = np.maximum(s2 * s_vals[:, None], 1e-12)
            sum_null = float(n_null) * (np.log(a0) + q0_bar / a0)
        else:
            sum_null = 0.0
        nll = (sum_pos + sum_null) / m_tot
        flat_idx = int(np.argmin(nll))
        si, gi = divmod(flat_idx, len(g_vals))
        return (
            float(s2[si, gi]),
            float(s_vals[si]),
            float(g_vals[gi]),
            float(nll[si, gi]),
        )

    base_s = np.concatenate(([1e-5], np.geomspace(3e-5, 0.5, 11), [0.8, 0.99]))
    if n_null > 0:
        s2_med0 = max(1.0, float(np.median((qb_r / np.maximum(lb_r, 1e-12)) / med_nu)))
        s_q0 = float(np.clip(q0_bar / s2_med0, 0.0, 0.99))
        s_coarse = np.unique(np.concatenate(([0.0, s_q0], base_s)))
    else:
        s_coarse = base_s
    if allow_tau:
        g_coarse = np.concatenate(([0.0], np.geomspace(1e-5, 1e2, 11)))
    else:
        g_coarse = np.array([0.0], dtype=np.float64)

    s2_b, s_b, g_b, nll_b = eval_grid_robust(s_coarse, g_coarse)

    si = int(np.argmin(np.abs(s_coarse - s_b)))
    s_lo = float(s_coarse[max(0, si - 1)])
    s_hi = float(s_coarse[min(len(s_coarse) - 1, si + 1)])
    if n_null == 0:
        s_fine = np.geomspace(max(1e-6, s_lo), min(0.999, s_hi), 9)
    elif s_lo <= 0.0:
        s_fine = np.concatenate(([0.0], np.geomspace(1e-15, max(1e-14, s_hi), 8)))
    else:
        s_fine = np.geomspace(max(1e-15, s_lo), min(0.999, max(s_lo * 1.01, s_hi)), 9)

    if allow_tau:
        gi = int(np.argmin(np.abs(g_coarse - g_b)))
        if gi == 0:
            g_fine = np.concatenate(([0.0], np.geomspace(1e-7, float(g_coarse[1]), 6)))
        else:
            g_lo = max(1e-7, float(g_coarse[gi - 1]))
            g_hi = float(g_coarse[min(len(g_coarse) - 1, gi + 1)]) * (4.0 if gi == len(g_coarse) - 1 else 1.0)
            g_fine = np.geomspace(g_lo, g_hi, 7)
    else:
        g_fine = np.array([0.0], dtype=np.float64)

    s2_f, s_f, g_f, nll_f = eval_grid_robust(s_fine, g_fine)
    if nll_f < nll_b:
        s2_b, s_b, g_b = s2_f, s_f, g_f

    s_out = 0.0 if (s_b <= 0.0 and (n_null == 0 or q0_bar <= 0.0)) else float(np.clip(s_b, 0.0, 1.0))
    tau2_out = 0.0 if (not allow_tau or g_b <= 0.0) else float(s2_b * g_b)
    return float(s2_b), s_out, tau2_out

def _estimate_robust_s_loo(
    spec: SpectralLD,
    uz: np.ndarray,
    sigma2_gc: float,
    z: np.ndarray | None = None,
) -> float:
    """Unique root s_rob where median tagged-SNP LOO chi2 equals median chi2_1 * sigma2_gc."""
    p = spec.p
    if p <= 2:
        return 1e-2
    lam = spec.lam

    def med_ratio(s_val: float) -> float:
        d = sigma2_gc * ((1.0 - s_val) * lam + s_val)
        inv_d = 1.0 / np.maximum(d, 1e-10)
        if spec.is_thin:
            d_t = max(sigma2_gc * ((1.0 - s_val) * spec.lam_tail + s_val), 1e-10)
            inv_dt = 1.0 / d_t
        else:
            inv_dt = 0.0
        p_diag = spec.precision_diag(inv_d, inv_dt)
        # Continuous tagging weights (0 for untagged variants with r^2_loo <= 1 - 1/1.4 ~= 0.286;
        # invariant to adding unlinked variants) plus prior pseudo-mass w0=5 at t^2=0 in the
        # linearly interpolated weighted median for breakdown resistance on tiny LD pairs.
        ex = np.maximum(0.0, p_diag * sigma2_gc - 1.4)
        w_tag = ex / (1.0 + ex)
        mask_w = w_tag > 0.0
        w_tot = float(np.sum(w_tag))
        w0 = 5.0
        if w_tot <= w0 or not np.any(mask_w):
            return 0.0
        pr = spec.precision_matvec(z, uz, inv_d, inv_dt)
        t2 = (pr[mask_w] * pr[mask_w]) / p_diag[mask_w]
        wm = w_tag[mask_w]
        order = np.argsort(t2, kind="mergesort")
        vs = t2[order]
        ws = wm[order]
        cw = np.cumsum(ws)
        target = 0.5 * (w_tot - w0)
        idx = min(int(np.searchsorted(cw, target)), len(vs) - 1)
        c_hi = float(cw[idx])
        c_lo = float(cw[idx - 1]) if idx > 0 else 0.0
        v_lo = float(vs[idx - 1]) if idx > 0 else 0.0
        v_hi = float(vs[idx])
        frac = (target - c_lo) / max(c_hi - c_lo, 1e-30)
        med = v_lo + frac * (v_hi - v_lo)
        return float(med) / _CHI2_1_MEDIAN

    s_min, s_max = 2e-3, 0.95
    if med_ratio(s_min) <= 1.0:
        return s_min
    if med_ratio(s_max) >= 1.0:
        return s_max

    lo, hi = math.log(s_min), math.log(s_max)
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        if med_ratio(math.exp(mid)) > 1.0:
            lo = mid
        else:
            hi = mid
    return float(math.exp(hi))


def _llr_sigma_unif(
    diff: np.ndarray,
    p_diag: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
) -> np.ndarray:
    """Exact log-likelihood ratio of N(0, s^2) integrated over flat SD prior s ~ Uniform(sqrt(v0), sqrt(v1))
    relative to N(0, 1/p_diag). Closed form via exponential integral exp1; continuous limit N(0, v0) as v1 -> v0."""
    d2 = diff * diff
    s0 = np.sqrt(v0)
    s1 = np.sqrt(v1)
    vm = 0.5 * (v0 + v1)
    llr = 0.5 * (-np.log(p_diag * vm) + p_diag * d2 - d2 / vm)
    wide = s1 > s0 * (1.0 + 1e-4)
    if not np.any(wide):
        return llr
    ad = np.abs(diff[wide])
    pd_w = p_diag[wide]
    v0_w = v0[wide]
    v1_w = v1[wide]
    s0_w = s0[wide]
    s1_w = s1[wide]
    d2_w = d2[wide]
    ds = s1_w - s0_w
    out = np.empty_like(ad)
    tiny = ad < 1e-12
    if np.any(tiny):
        log_pmis_t = np.log(np.log(s1_w[tiny] / s0_w[tiny])) - 0.5 * math.log(2.0 * math.pi) - np.log(ds[tiny])
        log_p0_t = 0.5 * np.log(pd_w[tiny] / (2.0 * math.pi))
        out[tiny] = log_pmis_t - log_p0_t
    nt = ~tiny
    if np.any(nt):
        pd_n = pd_w[nt]
        v0_n = v0_w[nt]
        v1_n = v1_w[nt]
        d2_n = d2_w[nt]
        ds_n = ds[nt]
        t0 = 0.5 * d2_n / v0_n
        t1 = 0.5 * d2_n / v1_n

        def _scaled_e1(t_arr: np.ndarray) -> np.ndarray:
            res = np.empty_like(t_arr)
            lo = t_arr < 30.0
            if np.any(lo):
                tl = t_arr[lo]
                res[lo] = np.exp(tl) * exp1(tl)
            hi = ~lo
            if np.any(hi):
                inv = 1.0 / t_arr[hi]
                res[hi] = inv * (1.0 - inv * (1.0 - inv * (2.0 - inv * (6.0 - 24.0 * inv))))
            return res

        e1_1 = _scaled_e1(t1)
        e1_0 = _scaled_e1(t0)
        dt = np.minimum(t0 - t1, 700.0)
        num = np.maximum(e1_1 - np.exp(-dt) * e1_0, 1e-300)
        log_pmis = -t1 + np.log(num) - np.log(2.0 * math.sqrt(2.0 * math.pi) * ds_n)
        log_p0 = 0.5 * np.log(pd_n / (2.0 * math.pi)) - 0.5 * pd_n * d2_n
        out[nt] = log_pmis - log_p0
    llr[wide] = out
    return llr


def _estimate_w2_mismatch_phi(
    diff: np.ndarray,
    p_diag: np.ndarray,
    v_sig: np.ndarray,
    w2_norm: np.ndarray,
) -> float:
    """Breakdown-resistant weighted-median root phi_w >= 0 of excess LOO variance
    Var(diff_j) = 1 / p_diag_j + phi_w * v_sig_j * ||w_j||_2^2 under finite/OOS LD."""
    ex = np.maximum(0.0, p_diag * v_sig - 1.4)
    w_tag = (ex / (1.0 + ex)) * np.maximum(0.0, w2_norm)
    w_tot = math.fsum(w_tag.tolist())
    w0 = 5.0
    if w_tot <= w0:
        return 0.0
    d2 = diff * diff
    inv_pd = 1.0 / p_diag
    vw = v_sig * np.maximum(0.0, w2_norm)
    mask = (w_tag > 0.0) & (vw > 1e-12)
    if not np.any(mask):
        return 0.0
    d2m = d2[mask]
    ipm = inv_pd[mask]
    vwm = vw[mask]
    wm = w_tag[mask]
    target = 0.5 * (w_tot - w0)

    def _med_ratio(phi: float) -> float:
        t2 = d2m / (ipm + phi * vwm)
        order = np.argsort(t2, kind="mergesort")
        vs = t2[order]
        ws = wm[order]
        cw = np.cumsum(ws)
        idx = min(int(np.searchsorted(cw, target)), len(vs) - 1)
        c_hi = float(cw[idx])
        c_lo = float(cw[idx - 1]) if idx > 0 else 0.0
        v_lo = float(vs[idx - 1]) if idx > 0 else 0.0
        v_hi = float(vs[idx])
        frac = (target - c_lo) / max(c_hi - c_lo, 1e-30)
        return float(v_lo + frac * (v_hi - v_lo)) / _CHI2_1_MEDIAN

    if _med_ratio(0.0) <= 1.0:
        return 0.0
    if _med_ratio(1.0) >= 1.0:
        return 1.0
    lo, hi = math.log(1e-5), 0.0
    if _med_ratio(math.exp(lo)) <= 1.0:
        return float(math.exp(lo))
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        if _med_ratio(math.exp(mid)) > 1.0:
            lo = mid
        else:
            hi = mid
    return float(math.exp(hi))


def _llr_ld_atten(
    z_test: np.ndarray,
    pred: np.ndarray,
    p_eff: np.ndarray,
    v0: np.ndarray,
) -> np.ndarray:
    """Exact log-likelihood ratio of z_j | z_{-j}, theta ~ N((1 - theta) * pred_j, v0)
    marginalized over theta ~ Uniform(0, 1) relative to State 0 N(pred_j, 1 / p_eff)."""
    diff = z_test - pred
    d2 = diff * diff
    s0 = np.sqrt(np.maximum(v0, 1e-30))
    ap = np.abs(pred)
    llr = 0.5 * (-np.log(p_eff * v0) + p_eff * d2 - d2 / v0)
    wide = ap > 1e-4 * s0
    if not np.any(wide):
        return llr
    zw = z_test[wide]
    dw = diff[wide]
    s0w = s0[wide]
    apw = ap[wide]
    pew = p_eff[wide]
    lo = np.minimum(zw, dw) / s0w
    hi = np.maximum(zw, dw) / s0w
    inv_rt2 = 1.0 / math.sqrt(2.0)
    log_prob = np.empty_like(lo)
    same_pos = lo >= 0.0
    same_neg = hi <= 0.0
    cross = (~same_pos) & (~same_neg)
    if np.any(same_pos):
        a = lo[same_pos] * inv_rt2
        b = hi[same_pos] * inv_rt2
        a2 = a * a
        b2 = b * b
        val = np.maximum(erfcx(a) - np.exp(-np.minimum(b2 - a2, 700.0)) * erfcx(b), 1e-300)
        log_prob[same_pos] = -a2 + np.log(0.5 * val)
    if np.any(same_neg):
        a = (-hi[same_neg]) * inv_rt2
        b = (-lo[same_neg]) * inv_rt2
        a2 = a * a
        b2 = b * b
        val = np.maximum(erfcx(a) - np.exp(-np.minimum(b2 - a2, 700.0)) * erfcx(b), 1e-300)
        log_prob[same_neg] = -a2 + np.log(0.5 * val)
    if np.any(cross):
        a = hi[cross] * inv_rt2
        b = (-lo[cross]) * inv_rt2
        prob = np.maximum(0.5 * (erf(a) + erf(b)), 1e-300)
        log_prob[cross] = np.log(prob)
    log_pm = log_prob - np.log(apw)
    log_p0 = 0.5 * np.log(pew / (2.0 * math.pi)) - 0.5 * pew * (dw * dw)
    llr[wide] = log_pm - log_p0
    return llr


def _score_corruption_against(
    spec: SpectralLD,
    z_test: np.ndarray,
    ur_ref: np.ndarray,
    p_diag: np.ndarray,
    a_c: np.ndarray,
    inv_d: np.ndarray,
    z_ref: np.ndarray | None = None,
    inv_d_tail: float = 0.0,
    s_eff: float | None = None,
    local_mismatch_scale: bool = False,
    p_eff: np.ndarray | None = None,
    spec_mis: tuple[float, float, float, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 5-state (clean, flip, outlier, causal, local LD-mismatch) posterior for z_test given ref field.

    If z_ref is provided, evaluates z_test_j against the LOO prediction built from z_ref_{-j}
    so already-repaired neighbors do not contaminate clean variants.
    Returns (flip_prob, outlier_prob, pred, cor_odds).
    """
    p = z_test.shape[0]
    lam = spec.lam
    base = z_test if z_ref is None else z_ref
    pr_ref = spec.precision_matvec(base, ur_ref, inv_d, inv_d_tail)
    r_diff_ref = pr_ref / p_diag
    pred = base - r_diff_ref
    diff_test = z_test - pred
    pe = p_diag if (p_eff is None or local_mismatch_scale) else p_eff
    inv_pe = 1.0 / pe

    # Dual-space LD-mismatch coherence: requires BOTH coordinate-space LOO mismatch (bounded on isolated spikes)
    # AND mid-spectrum g(lam) mismatch (immune to matched-LD flips).
    s_eff_v = 2e-3 if s_eff is None else float(s_eff)
    sr_ex = max(0.0, s_eff_v - 2e-3)
    w_coord = sr_ex / (sr_ex + 2e-3)
    if spec_mis is not None:
        ar_v, f_pure, pur, g_diag, r2_off = spec_mis
    else:
        ar_v, f_pure, pur = 0.0, 0.0, 0.0
        g_diag = np.zeros(p, dtype=np.float64)
        r2_off = np.zeros(p, dtype=np.float64)
    f_eff = 0.0 if local_mismatch_scale else (f_pure * w_coord)
    ar_eff = 0.0 if local_mismatch_scale else (ar_v * pur * w_coord)
    s_cau = 0.0 if local_mismatch_scale else max(f_eff, sr_ex * pur)

    d_cur = 1.0 / np.maximum(inv_d, 1e-12)
    dt_cur = (1.0 / inv_d_tail) if (spec.is_thin and inv_d_tail > 0.0) else 0.0
    v_sig = np.maximum(spec.precision_diag(d_cur, dt_cur), 1.0)
    p2_diag = np.maximum(spec.precision_diag(inv_d * inv_d, inv_d_tail * inv_d_tail), p_diag * p_diag)
    w2_plus1 = p2_diag / (p_diag * p_diag)
    w2_only = np.maximum(0.0, w2_plus1 - 1.0)

    # Exact LOO log-likelihood ratios relative to clean N(pred_j, 1 / pe_j)
    # State 1: symmetric allele flip z_test_j -> -z_test_j (includes spectral LD-mismatch variance under OOS LD)
    v_fl = inv_pe + 0.5 * ar_eff * g_diag * w2_plus1
    s_sum = z_test + pred
    llr_flip = 0.5 * (-np.log(pe * v_fl) + pe * (diff_test * diff_test) - (s_sum * s_sum) / v_fl)

    # State 2: localized outlier spike eta_j ~ N(0, V_out)
    v_out = max(36.0, float(np.percentile(z_test * z_test, 99.0)))
    if v_out > 36.0 * (1.0 + 1e-4):
        llr_out = _llr_sigma_unif(diff_test, pe, inv_pe + 36.0, inv_pe + v_out)
    else:
        pv = pe * v_out
        pr_test = diff_test * pe
        llr_out = 0.5 * (-np.log1p(pv) + (pr_test * pr_test) * v_out / (1.0 + pv))

    # State 3: true causal effect beta_j ~ N(0, V_c) (protects genuine causal variants)
    c_c = spec.c_matvec(base, ur_ref, lam, inv_d, inv_d_tail)
    if z_ref is not None:
        # Adjust c_c for single-SNP swap z_ref_j -> z_test_j: delta_c_j = (R P)_{jj} * (z_test_j - z_ref_j)
        rp_diag = spec.rp_diag(lam, inv_d, inv_d_tail)
        c_c = c_c + rp_diag * (z_test - z_ref)
    v_c = max(16.0, float(np.max((c_c * c_c) / np.maximum(a_c * a_c, 1e-12))))
    av = a_c * v_c
    llr_cau = 0.5 * (-np.log1p(av) + (c_c * c_c) * v_c / (1.0 + av))

    # State 4: local LD-mismatch (clean z whose reference LD row is perturbed;
    # base LOO residual variance v0 = (P^2)_{jj} / P_{jj}^2 = 1 + ||w_j||_2^2).
    v0 = np.maximum(w2_plus1, inv_pe)

    # Conservative symmetric empirical-Bayes priors (1-step update without cascades)
    if local_mismatch_scale and s_eff is not None:
        s_est = float(s_eff)
    else:
        d_min = float(np.min(d_cur)) if d_cur.size > 0 else (dt_cur if dt_cur > 0.0 else 1.0)
        if dt_cur > 0.0:
            d_min = min(d_min, dt_cur)
        s_est = d_min / max(1.0, float(np.median(v_sig)))
    pi_f = 0.002
    pi_o = 0.002
    pi_c = min(0.02, 2.0 / p)
    pi_m = min(0.5, max(pi_o, s_est))
    pi_0 = max(1e-6, 1.0 - pi_f - pi_o - pi_c - pi_m)

    # Signal-coupled local LD-mismatch upper variance v1:
    # (a) Causal variant under OOS LD carries a same-sign neighbor-corroborated LD shadow above background noise SD
    #     (both precision LOO pred and marginal R z subtract sqrt(v_sig)), scaling with corroborated energy
    #     min(sh_s^2, z_test^2) so isolated spikes never grow v1 with z_test^2 and opposite-sign flips vanish.
    # (b) Correlated neighbors carrying signal contribute sandwich variance sc_s * max(0, sand - ||w_j||_2^2).
    v1 = v0.copy()
    if s_cau > 1e-12:
        sgn_z = np.where(z_test >= 0.0, 1.0, -1.0)
        sd_bg = np.sqrt(v_sig)
        sh_s = np.maximum(0.0, sgn_z * pred - sd_bg)
        if spec.is_thin or spec.R is not None or spec._ld_op is not None:
            rz_off = spec.rmatvec(base) - base
        else:
            rz_off = spec.u_matvec(lam * ur_ref) - base
        z_marg = np.where(r2_off > 1e-6, rz_off / np.maximum(r2_off, 1e-6), 0.0)
        sh_s = np.maximum(sh_s, np.maximum(0.0, sgn_z * z_marg - sd_bg))
        sh_s2 = sh_s * sh_s
        coh = sh_s2 / (sh_s2 + np.maximum(v0, v_sig))
        v1 = v1 + 2.0 * s_cau * w2_plus1 * coh * np.minimum(sh_s2, z_test * z_test)

    sc_s = 1.0 if local_mismatch_scale else f_eff
    if sc_s > 1e-12:
        # Exact algebraic bound: if both State 1 and State 2 logits <= lp0 - log(2), then
        # fp + op < 0.5 identically regardless of llr_mis; skip exact column matvec there.
        lp0_b = math.log(max(pi_0, 1e-12)) - math.log(2.0)
        lpf_b = math.log(max(pi_f, 1e-12))
        lpo_b = math.log(max(pi_o, 1e-12))
        cand_m = np.flatnonzero(
            (diff_test * diff_test > v0)
            & ((lpo_b + llr_out > lp0_b) | (lpf_b + llr_flip > lp0_b))
        )
        if cand_m.size > 0:
            base_sq = base * base
            if (not spec.is_thin) and (not spec.is_block_diag) and cand_m.size > 32 and p <= 2048:
                P_mat = (spec.U * inv_d) @ spec.U.T
                p_sub = P_mat[cand_m]
                sand = ((p_sub * p_sub) @ base_sq) / (p_diag[cand_m] * p_diag[cand_m]) - base_sq[cand_m]
            else:
                sand = np.empty(cand_m.size, dtype=np.float64)
                ej = np.zeros(p, dtype=np.float64)
                for idx_c, j in enumerate(cand_m):
                    ej[j] = 1.0
                    p_col = spec.precision_matvec(ej, spec.u_row(int(j)), inv_d, inv_d_tail)
                    ej[j] = 0.0
                    w_j = -p_col / p_diag[j]
                    w_j[j] = 0.0
                    sand[idx_c] = float(np.dot(w_j * w_j, base_sq))
            v1[cand_m] = v1[cand_m] + sc_s * np.maximum(0.0, sand - w2_only[cand_m])

    llr_mis_p = _llr_sigma_unif(diff_test, pe, v0, v1)
    if f_eff > 1e-12:
        llr_at = _llr_ld_atten(z_test, pred, pe, v0)
        llr_mis = np.logaddexp(
            math.log(max(1.0 - f_eff, 1e-12)) + llr_mis_p,
            math.log(min(f_eff, 1.0)) + llr_at,
        )
    else:
        llr_mis = llr_mis_p

    logits = np.stack(
        [
            np.full(p, math.log(max(pi_0, 1e-12))),
            math.log(max(pi_f, 1e-12)) + llr_flip,
            math.log(max(pi_o, 1e-12)) + llr_out,
            math.log(max(pi_c, 1e-12)) + llr_cau,
            math.log(max(pi_m, 1e-12)) + llr_mis,
        ],
        axis=1,
    )
    mx = np.max(logits, axis=1, keepdims=True)
    ex = np.exp(logits - mx)
    probs = ex / np.sum(ex, axis=1, keepdims=True)
    log_cor = np.maximum(logits[:, 1], logits[:, 2])
    log_ok = np.maximum(np.maximum(logits[:, 0], logits[:, 3]), logits[:, 4])
    cor_odds = log_cor - log_ok
    return probs[:, 1], probs[:, 2], pred, cor_odds


def _corruption_estep(
    spec: SpectralLD,
    z: np.ndarray,
    ur: np.ndarray,
    sigma2: float,
    s_rob: float,
    local_mismatch_scale: bool = False,
    spec_mis: tuple[float, float, float, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sequential, tie-safe coordinate repair of localized allele flips and outlier spikes.

    Updates one SNP (or exact tied equivalence class) per step so a single flipped variant
    cannot trigger false-positive outlier cascades across its LD neighbors.
    Returns (z_eff, flip_prob, outlier_prob).
    """
    p = z.shape[0]
    zeros = np.zeros(p, dtype=np.float64)
    if p <= 2:
        return z.copy(), zeros, zeros

    U, lam = spec.U, spec.lam
    s_eff = max(s_rob, 2e-3)
    d = spectral_variance(lam, sigma2, s_eff, 0.0)
    inv_d = 1.0 / d
    inv_d_tail = (1.0 / spectral_variance_scalar(spec.lam_tail, sigma2, s_eff, 0.0)) if spec.is_thin else 0.0
    dt_cur = (1.0 / inv_d_tail) if (spec.is_thin and inv_d_tail > 0.0) else 0.0
    p_diag = np.maximum(spec.precision_diag(inv_d, inv_d_tail), 1e-12)
    a_c = np.maximum(spec.a_diag(lam, inv_d, inv_d_tail), 1e-12)

    z_eff = z.copy()
    ur_cur = ur.copy()
    repaired = np.zeros(p, dtype=bool)
    max_repairs = max(1, p // 5)

    p2_diag = np.maximum(spec.precision_diag(inv_d * inv_d, inv_d_tail * inv_d_tail), p_diag * p_diag)
    w2_norm = np.maximum(0.0, p2_diag / (p_diag * p_diag) - 1.0)
    v_sig = np.maximum(spec.precision_diag(d, dt_cur), 1.0)
    sr_ex = max(0.0, s_eff - 2e-3)
    w_coord = sr_ex / (sr_ex + 2e-3)
    pur = spec_mis[2] if spec_mis is not None else 0.0
    if pur * w_coord > 1e-12:
        pr0 = spec.precision_matvec(z, ur, inv_d, inv_d_tail)
        phi_w = _estimate_w2_mismatch_phi(pr0 / p_diag, p_diag, v_sig, w2_norm) * (pur * w_coord)
        p_eff = 1.0 / (1.0 / p_diag + phi_w * v_sig * w2_norm)
    else:
        p_eff = p_diag
    # Require genuine LD tagging (r^2_loo = 1 - 1/(p_eff*sigma2) > 1 - 1/1.4 ~= 0.286) to repair
    tagged = ((p_diag if local_mismatch_scale else p_eff) * max(1.0, sigma2)) > 1.4

    for _ in range(max_repairs):
        fp, op, pred, cor_odds = _score_corruption_against(
            spec, z_eff, ur_cur, p_diag, a_c, inv_d, inv_d_tail=inv_d_tail,
            s_eff=s_eff, local_mismatch_scale=local_mismatch_scale, p_eff=p_eff, spec_mis=spec_mis,
        )
        score = np.where((~repaired) & tagged & ((fp + op) >= 0.5), cor_odds, -np.inf)
        best = float(np.max(score))
        if not np.isfinite(best) or best <= 0.0:
            break
        # Handle exact ties simultaneously (preserves exact permutation/collinear symmetry)
        ties = np.where(score >= best - 1e-7 * max(1.0, abs(best)))[0]
        raw_deltas = np.empty(len(ties), dtype=np.float64)
        for ti, j in enumerate(ties):
            if fp[j] >= op[j]:
                target_j = -z_eff[j]
            else:
                target_j = pred[j] / max(1.0, float(w2_norm[j]))
            raw_deltas[ti] = target_j - z_eff[j]
        tie_sub = spec.submatrix(ties, ties) if len(ties) > 1 else None
        for ti, j in enumerate(ties):
            if tie_sub is not None:
                dj = raw_deltas[ti]
                opp = math.fsum(
                    abs(float(tie_sub[ti, tk]))
                    for tk in range(len(ties))
                    if tk != ti and tie_sub[ti, tk] * dj * raw_deltas[tk] < 0.0
                )
                damp = 1.0 / (1.0 + opp)
            else:
                damp = 1.0
            delta_j = damp * raw_deltas[ti]
            z_eff[j] += delta_j
            ur_cur += spec.u_row(int(j)) * delta_j
            repaired[j] = True

    # Score original z against the clean repaired neighborhood (calibrated, cascade-free)
    fp_out, op_out, _, _ = _score_corruption_against(
        spec, z, ur_cur, p_diag, a_c, inv_d, z_ref=z_eff, inv_d_tail=inv_d_tail,
        s_eff=s_eff, local_mismatch_scale=local_mismatch_scale, p_eff=p_eff, spec_mis=spec_mis,
    )
    return z_eff, np.clip(fp_out, 0.0, 1.0), np.clip(op_out, 0.0, 1.0)


def _sparse_ut_matvec(U: np.ndarray, alpha: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Compute U.T @ (alpha * vals) using exact non-negligible support when sparse."""
    p = alpha.shape[0]
    nz = np.flatnonzero(alpha > 1e-12)
    if nz.size == 0:
        return np.zeros(U.shape[1], dtype=np.float64)
    if nz.size == 1:
        j = int(nz[0])
        return U[j] * float(alpha[j] * vals[j])
    if nz.size < (p >> 2):
        return (alpha[nz] * vals[nz]) @ U[nz]
    return (alpha * vals) @ U


def _compute_expected_spectral_energy(
    U: np.ndarray,
    U2: np.ndarray,
    lam: np.ndarray,
    uz: np.ndarray,
    alphas: list[np.ndarray],
    mus: list[np.ndarray],
    mu2s: list[np.ndarray],
    ubs: list[np.ndarray] | None = None,
    q_active: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact variational E_q[(U^T (z - R b))_k^2] and spectral residual ur."""
    p = lam.shape[0]
    ub_sum = np.zeros(p, dtype=np.float64)
    var_sum = np.zeros(p, dtype=np.float64)
    for idx_c, (alpha, mu, mu2) in enumerate(zip(alphas, mus, mu2s)):
        ql = 1.0 if q_active is None else float(q_active[idx_c])
        if ql <= 0.0:
            continue
        nz = np.flatnonzero(alpha > 1e-12)
        if nz.size == 0:
            continue
        if nz.size == 1:
            j = int(nz[0])
            aj = ql * float(alpha[j])
            ub_l = ubs[idx_c] if ubs is not None else (U[j] * (aj * float(mu[j])))
            eb2_l = U2[j] * (aj * float(mu2[j]))
        elif nz.size < (p >> 2):
            an = ql * alpha[nz]
            ub_l = ubs[idx_c] if ubs is not None else ((an * mu[nz]) @ U[nz])
            eb2_l = (an * mu2[nz]) @ U2[nz]
        else:
            aq = ql * alpha
            ub_l = ubs[idx_c] if ubs is not None else ((aq * mu) @ U)
            eb2_l = (aq * mu2) @ U2
        ub_sum += ub_l
        var_sum += np.maximum(0.0, eb2_l - ub_l * ub_l)
    ur = uz - lam * ub_sum
    q = ur * ur + (lam * lam) * var_sum
    return q, ur


def _effective_mean_spectrum(spec, lam_clean, s2_v, sm_v, t2_v, ar_v, mean_l2, mean_g):
    lt = float(spec.lam_tail) if spec.is_thin else 0.0
    if sm_v <= 0.0 or (lt <= 0.0 and not np.any(lam_clean > 0.0)):
        return lam_clean, lt, 0.0
    a0_v = s2_v * sm_v
    a1_v = max(s2_v * (1.0 - sm_v), 1e-12)
    tr_tot = max(a0_v + a1_v + ar_v * mean_g + t2_v * mean_l2, 1e-12)
    c0 = a0_v / tr_tot
    lam_hat = lam_clean + c0 / (1.0 + lam_clean)
    if np.any(spec.is_isolated):
        lam_hat = np.where(spec.is_isolated, lam_clean, lam_hat)
    lht = (lt + c0 / (1.0 + lt)) if spec.is_thin else 0.0
    return lam_hat, lht, c0


def _sparse_rmatvec(spec: SpectralLD, alpha: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Compute R @ (alpha * vals) efficiently without forming dense R."""
    nz = np.flatnonzero(alpha > 1e-12)
    if nz.size == 0:
        return np.zeros(spec.p, dtype=np.float64)
    if nz.size <= 8:
        return spec.columns(nz) @ (alpha[nz] * vals[nz])
    return spec.rmatvec(alpha * vals)


def _sparse_reff_matvec(
    spec: SpectralLD,
    alpha: np.ndarray,
    vals: np.ndarray,
    lam_clean: np.ndarray,
    lam_hat: np.ndarray,
    lam_hat_tail: float,
    c0: float,
) -> np.ndarray:
    """Compute R_eff @ (alpha * vals) matrix-free for thin LD operators."""
    if c0 == 0.0:
        return _sparse_rmatvec(spec, alpha, vals)
    nz = np.flatnonzero(alpha > 1e-12)
    if nz.size == 0:
        return np.zeros(spec.p, dtype=np.float64)
    if spec.lam_tail <= 0.0:
        uv = _sparse_ut_matvec(spec.U, alpha, vals)
        out = spec.U @ ((lam_hat - lam_hat_tail) * uv)
        if lam_hat_tail != 0.0:
            out[nz] += lam_hat_tail * (alpha[nz] * vals[nz])
        return out
    out = _sparse_rmatvec(spec, alpha, vals)
    inv_t = 1.0 / (1.0 + spec.lam_tail)
    out[nz] += (c0 * inv_t) * (alpha[nz] * vals[nz])
    uv = _sparse_ut_matvec(spec.U, alpha, vals)
    diff_g = np.where(spec.is_isolated, 0.0, 1.0 / (1.0 + lam_clean)) - inv_t
    out += c0 * (spec.U @ (diff_g * uv))
    return out


def _compute_expected_spectral_energy_thin(
    spec: SpectralLD,
    lam: np.ndarray,
    uz: np.ndarray,
    z_vec: np.ndarray,
    alphas: list[np.ndarray],
    mus: list[np.ndarray],
    mu2s: list[np.ndarray],
    lam_clean: np.ndarray | None = None,
    lam_hat_tail: float | None = None,
    c0: float = 0.0,
    ubs: list[np.ndarray] | None = None,
    q_active: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray | None]:
    """Compute expected spectral energy on explicit modes plus exact implicit tail energy."""
    if spec.is_block_diag:
        m_len = lam.shape[0]
        ub_sum = np.zeros(m_len, dtype=np.float64)
        var_sum = np.zeros(m_len, dtype=np.float64)
        for idx_c, (alpha, mu, mu2) in enumerate(zip(alphas, mus, mu2s)):
            ql = 1.0 if q_active is None else float(q_active[idx_c])
            if ql <= 0.0:
                continue
            ub_l = ubs[idx_c] if ubs is not None else (ql * spec.ut_sparse_matvec(alpha, mu))
            eb2_l = spec.u2_weighted_sum(alpha, mu2, ql=ql)
            ub_sum += ub_l
            var_sum += np.maximum(0.0, eb2_l - ub_l * ub_l)
        ur = uz - lam * ub_sum
        q = ur * ur + (lam * lam) * var_sum
    else:
        q, ur = _compute_expected_spectral_energy(
            spec.U, spec.U2, lam, uz, alphas, mus, mu2s, ubs=ubs, q_active=q_active
        )
    if not spec.is_thin:
        return q, ur, 0.0, None
    lt_eff = spec.lam_tail if lam_hat_tail is None else float(lam_hat_tail)
    if lt_eff <= 0.0:
        return q, ur, spec.tail_energy_from_z(z_vec, uz), None
    lc = lam if lam_clean is None else lam_clean
    b_sum = np.zeros(spec.p, dtype=np.float64)
    r2_base = np.maximum(0.0, spec.r2_diag - spec.U2 @ (lc * lc))
    dl2_t = lt_eff * lt_eff - spec.lam_tail * spec.lam_tail
    r2_tail = np.maximum(0.0, r2_base + dl2_t * (1.0 - spec.u2_row_sum)) if dl2_t != 0.0 else r2_base
    var_tail = 0.0
    for idx_c, (alpha, mu, mu2) in enumerate(zip(alphas, mus, mu2s)):
        ql = 1.0 if q_active is None else float(q_active[idx_c])
        if ql <= 0.0:
            continue
        nz = np.flatnonzero(alpha > 1e-12)
        if nz.size == 0:
            continue
        aq_nz = ql * alpha[nz]
        b_sum[nz] += aq_nz * mu[nz]
        eb2_t = float(np.dot(aq_nz * mu2[nz], r2_tail[nz]))
        rb_l = ql * _sparse_reff_matvec(spec, alpha, mu, lc, lam, lt_eff, c0)
        ub_l = lam * (ubs[idx_c] if ubs is not None else (ql * _sparse_ut_matvec(spec.U, alpha, mu)))
        mean2_t = max(0.0, float(np.dot(rb_l, rb_l)) - float(np.dot(ub_l, ub_l)))
        var_tail += max(0.0, eb2_t - mean2_t)
    if c0 == 0.0:
        r_vec = z_vec - spec.rmatvec(b_sum)
    elif spec.lam_tail <= 0.0:
        r_vec = z_vec - (spec.U @ ((lam - lt_eff) * (spec.U.T @ b_sum)) + lt_eff * b_sum)
    else:
        inv_t = 1.0 / (1.0 + spec.lam_tail)
        diff_g = np.where(spec.is_isolated, 0.0, 1.0 / (1.0 + lc)) - inv_t
        r_vec = z_vec - (spec.rmatvec(b_sum) + (c0 * inv_t) * b_sum + c0 * (spec.U @ (diff_g * (spec.U.T @ b_sum))))
    r_perp = r_vec - spec.U @ (spec.U.T @ r_vec)
    r_perp = r_perp - spec.U @ (spec.U.T @ r_perp)
    q_tail = float(np.dot(r_perp, r_perp)) + var_tail
    return q, ur, q_tail, r_vec


def _extract_credible_sets(
    R: np.ndarray | SpectralLD,
    alphas: list[np.ndarray],
    lbfs: list[float],
    vs: list[float],
    q_active: list[float],
    coverage: float,
    lbf_min: float,
) -> list[dict[str, Any]]:
    """Build purity-filtered, deduplicated credible sets from active SER components."""
    css: list[dict[str, Any]] = []
    seen_sets: list[set[int]] = []
    is_spec = isinstance(R, SpectralLD)
    p = R.p if is_spec else R.shape[0]
    min_purity = 0.5

    comp_order = sorted(range(len(alphas)), key=lambda i: (-lbfs[i], -vs[i], i))
    for l_idx in comp_order:
        alpha, lbf, v_l, qa = alphas[l_idx], lbfs[l_idx], vs[l_idx], q_active[l_idx]
        if v_l <= 0.0 or lbf < lbf_min or qa < 0.5:
            continue
        order = np.argsort(-alpha, kind="mergesort")
        csum = np.cumsum(alpha[order])
        k = int(np.searchsorted(csum, coverage, side="left")) + 1
        k = min(k, p)
        # Include exact ties at the boundary for exact collinear/permutation symmetry
        if k < p:
            thresh = alpha[order[k - 1]]
            while k < p and (thresh - alpha[order[k]]) <= 1e-8:
                k += 1
        idx = sorted(int(i) for i in order[:k])
        cov_actual = math.fsum(alpha[idx].tolist())
        if len(idx) == 1:
            min_r = 1.0
            med_r = 1.0
            mean_r2 = 1.0
            purity = 1.0
            passes_purity = True
        else:
            if is_spec or hasattr(R, "submatrix"):
                sub = np.abs(R.submatrix(idx, idx))
            elif _is_sparse_ld(R):
                sub = np.abs(R[idx][:, idx].toarray())
            else:
                sub = np.abs(R[np.ix_(idx, idx)])
            min_r = float(np.min(sub))
            iu, ju = np.triu_indices(len(idx), k=1)
            tri = 0.5 * (sub[iu, ju] + sub[ju, iu])
            med_r = float(np.median(tri))
            mean_r2 = float(np.mean(tri * tri))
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
        # Deduplicate against previously retained higher-LBF credible sets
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
            "mean_r2": mean_r2,
            "lbf": float(lbf),
            "posterior_active": float(qa),
            "size": int(len(idx)),
        })
        seen_sets.append(iset)

    css.sort(key=lambda d: (-d["lbf"], d["indices"][0]))
    return css


def _gauss_mle_ll(
    lam: np.ndarray,
    q: np.ndarray,
    is_isolated: np.ndarray | None = None,
    lam_min_raw: float = 0.0,
    use_native: bool = True,
    n_threads: int = 1,
    n_null_implicit: int = 0,
    q_null_implicit: float = 0.0,
    lam_tail: float = 0.0,
) -> tuple[float, float, float, float]:
    """Return exact Gaussian profile log-likelihood (up to additive const) and (sigma2, s, tau2)."""
    lam_pool, q_pool, _, q0_bar_pool, d0_imp = pool_nullspace_summary(
        lam,
        q,
        lam_min_raw=lam_min_raw,
        is_isolated=is_isolated,
        n_null_implicit=n_null_implicit,
        q_null_implicit=q_null_implicit,
        lam_tail=lam_tail,
    )
    null_m = lam_pool == 0.0
    s2, s, t2 = _estimate_noise_params(
        lam,
        q,
        allow_tau=True,
        robust_sigma=False,
        is_isolated=is_isolated,
        lam_min_raw=lam_min_raw,
        use_native=use_native,
        n_threads=n_threads,
        n_null_implicit=n_null_implicit,
        q_null_implicit=q_null_implicit,
        lam_tail=lam_tail,
    )
    s_eff = s
    d = spectral_variance(lam_pool, s2, s_eff, t2)
    if bool(np.any(null_m)):
        q0_b = max(1e-10, q0_bar_pool if d0_imp > 0 else float(np.mean(q_pool[null_m])))
        d = d.copy()
        d[null_m] = np.maximum(d[null_m], q0_b)
    ll = -0.5 * float(np.sum(np.log(d) + np.maximum(q_pool, 0.0) / d))
    if n_null_implicit > 0:
        if d0_imp > 0:
            d0 = max(spectral_variance_scalar(0.0, s2, s_eff, t2), max(1e-10, q0_bar_pool))
            ll += -0.5 * float(d0_imp) * (math.log(d0) + max(q0_bar_pool, 0.0) / d0)
        elif lam_tail > 0.0:
            qt_bar = max(0.0, float(q_null_implicit)) / float(n_null_implicit)
            dt = spectral_variance_scalar(lam_tail, s2, s_eff, t2)
            ll += -0.5 * float(n_null_implicit) * (math.log(dt) + qt_bar / dt)
    return ll, s2, s, t2


def _clean_z_bayesian(
    spec: SpectralLD,
    z: np.ndarray,
    uz_raw: np.ndarray,
    use_native: bool = True,
    n_threads: int = 1,
    local_mismatch_scale: bool = False,
    _precomputed_init: tuple[float, float] | None = None,
    _out_init: list[tuple[float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Exact Bayesian model-averaged sequential repair of localized flips and outlier spikes.

    Compares the repaired model (with exact observed-data Jacobian and per-SNP localization
    prior) against the unrepaired global LD-mismatch model via exact Gaussian profile ML.
    """
    p = z.shape[0]
    lam = spec.lam
    q_raw = uz_raw * uz_raw
    qn_raw = spec.tail_energy_from_z(z, uz_raw)

    if _precomputed_init is not None:
        s2_0, sr_0 = _precomputed_init
    else:
        s2_0, _, _ = _estimate_noise_params(
            lam, q_raw, allow_tau=False, robust_sigma=True, is_isolated=spec.is_isolated,
            lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=n_threads,
            n_null_implicit=spec.n_null_implicit, q_null_implicit=qn_raw, lam_tail=spec.lam_tail,
        )
        sr_0 = _estimate_robust_s_loo(spec, uz_raw, s2_0, z=z)
    if _out_init is not None:
        _out_init.append((s2_0, sr_0))

    lam_pos = np.maximum(lam, 0.0)
    g_lam = (4.0 * lam_pos) / ((1.0 + lam_pos) * (1.0 + lam_pos))
    lt_pos = max(0.0, float(spec.lam_tail)) if spec.is_thin else 0.0
    g_tail = ((4.0 * lt_pos) / ((1.0 + lt_pos) * (1.0 + lt_pos))) if spec.is_thin else 0.0
    mean_g = (float(np.sum(g_lam)) + float(spec.n_null_implicit) * g_tail) / float(max(1, p))
    g_diag = np.maximum(spec.precision_diag(g_lam, g_tail), 0.0)
    r2_d = (
        spec.r2_diag
        if spec.r2_diag is not None
        else spec.precision_diag(lam * lam, (float(spec.lam_tail) ** 2) if spec.is_thin else 0.0)
    )
    r2_off = np.maximum(r2_d - 1.0, 0.0)

    def _spectral_mis(q_cur: np.ndarray, qn_cur: float) -> tuple[float, float, float, np.ndarray, np.ndarray]:
        s2_4, s_4, _, ar_4 = _estimate_noise_4(
            lam, q_cur, allow_tau=False, robust_sigma=True, is_isolated=spec.is_isolated,
            lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=n_threads,
            n_null_implicit=spec.n_null_implicit, q_null_implicit=qn_cur, lam_tail=spec.lam_tail,
        )
        ar_e = max(0.0, float(ar_4))
        f_mis = (ar_e * mean_g) / max(float(s2_4) + ar_e * mean_g, 1e-12)
        pur = (ar_e / max(ar_e + max(0.0, float(s2_4) * float(s_4)), 1e-12)) if ar_e > 0.0 else 0.0
        return ar_e, float(f_mis * pur), float(pur), g_diag, r2_off

    smis_0 = _spectral_mis(q_raw, qn_raw)
    z_c1, fp1, op1 = _corruption_estep(
        spec, z, uz_raw, s2_0, sr_0, local_mismatch_scale=local_mismatch_scale, spec_mis=smis_0
    )
    uz_c1 = spec.ut_matvec(z_c1)

    # Evaluate a second sequential pass whenever pass 1 modified at least one entry;
    # exact-Jacobian log_BF below selects strictly between pass 1 and pass 2.
    cands = [(z_c1, fp1, op1, uz_c1, sr_0, s2_0)]
    if float(np.max(np.abs(z_c1 - z))) > 1e-8:
        qn_c1 = spec.tail_energy_from_z(z_c1, uz_c1)
        q_c1 = uz_c1 * uz_c1
        s2_1, _, _ = _estimate_noise_params(
            lam, q_c1, allow_tau=False, robust_sigma=True, is_isolated=spec.is_isolated,
            lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=n_threads,
            n_null_implicit=spec.n_null_implicit, q_null_implicit=qn_c1, lam_tail=spec.lam_tail,
        )
        sr_1 = _estimate_robust_s_loo(spec, uz_c1, s2_1, z=z_c1)
        smis_1 = _spectral_mis(q_c1, qn_c1)
        z_c2, _, _ = _corruption_estep(
            spec, z_c1, uz_c1, s2_1, sr_1, local_mismatch_scale=local_mismatch_scale, spec_mis=smis_1
        )
        uz_c2 = spec.ut_matvec(z_c2)
        # Score original z against final repaired field z_c2
        s_eff2 = max(sr_1, 2e-3)
        d2 = spectral_variance(lam, s2_1, s_eff2, 0.0)
        inv_d2 = 1.0 / d2
        inv_dt2 = (1.0 / spectral_variance_scalar(spec.lam_tail, s2_1, s_eff2, 0.0)) if spec.is_thin else 0.0
        dt2 = (1.0 / inv_dt2) if (spec.is_thin and inv_dt2 > 0.0) else 0.0
        pd2 = np.maximum(spec.precision_diag(inv_d2, inv_dt2), 1e-12)
        ac2 = np.maximum(spec.a_diag(lam, inv_d2, inv_dt2), 1e-12)
        p2d2 = np.maximum(spec.precision_diag(inv_d2 * inv_d2, inv_dt2 * inv_dt2), pd2 * pd2)
        w2n2 = np.maximum(0.0, p2d2 / (pd2 * pd2) - 1.0)
        vs2 = np.maximum(spec.precision_diag(d2, dt2), 1.0)
        sr_ex2 = max(0.0, s_eff2 - 2e-3)
        wc2 = sr_ex2 / (sr_ex2 + 2e-3)
        if smis_1[2] * wc2 > 1e-12:
            pr2 = spec.precision_matvec(z_c2, uz_c2, inv_d2, inv_dt2)
            phi2 = _estimate_w2_mismatch_phi(pr2 / pd2, pd2, vs2, w2n2) * (smis_1[2] * wc2)
            pe2 = pd2 if local_mismatch_scale else (1.0 / (1.0 / pd2 + phi2 * vs2 * w2n2))
        else:
            pe2 = pd2
        fp2, op2, _, _ = _score_corruption_against(
            spec, z, uz_c2, pd2, ac2, inv_d2, z_ref=z_c2, inv_d_tail=inv_dt2,
            s_eff=s_eff2, local_mismatch_scale=local_mismatch_scale, p_eff=pe2, spec_mis=smis_1,
        )
        cands.append((z_c2, np.clip(fp2, 0.0, 1.0), np.clip(op2, 0.0, 1.0), uz_c2, sr_1, s2_1))

    best_bf = -np.inf
    best_tuple = (z_c1, fp1, op1, sr_0, s2_0)
    v_out = max(36.0, float(np.percentile(z * z, 99.0)))

    for z_c, fp, op, uz_c, sr, s2 in cands:
        is_f = fp > 0.5
        is_o = (op > 0.5) & (~is_f)
        kf = int(np.sum(is_f))
        ko = int(np.sum(is_o))
        if kf + ko == 0:
            bf = 0.0
        else:
            q_c = uz_c * uz_c
            qn_c = spec.tail_energy_from_z(z_c, uz_c)
            ll0, _, _, _ = _gauss_mle_ll(lam, q_raw, spec.is_isolated, spec.lam_min_raw, use_native, n_threads, spec.n_null_implicit, qn_raw, spec.lam_tail)
            ll1, s2_m1, s_m1, t2_m1 = _gauss_mle_ll(lam, q_c, spec.is_isolated, spec.lam_min_raw, use_native, n_threads, spec.n_null_implicit, qn_c, spec.lam_tail)
            jac = 0.0
            if ko > 0:
                s_em1 = max(s_m1, 2e-3)
                d1 = spectral_variance(lam, s2_m1, s_em1, t2_m1)
                inv_dt1 = (1.0 / spectral_variance_scalar(spec.lam_tail, s2_m1, s_em1, t2_m1)) if spec.is_thin else 0.0
                pd = np.maximum(spec.precision_diag(1.0 / d1, inv_dt1), 1e-12)
                diff_o = z[is_o] - z_c[is_o]
                jac = float(
                    np.sum(
                        0.5 * np.log1p(pd[is_o] * v_out)
                        + 0.5 * (diff_o * diff_o) / (v_out + 1.0 / pd[is_o])
                    )
                )
            # Exact per-SNP selection prior matching pi_f = pi_o = 0.002 -> log(p * 500)
            pen = (kf + ko) * (math.log(max(2, p)) + math.log(500.0)) + jac
            bf = float(ll1 - ll0 - pen)
        if bf > best_bf:
            best_bf = bf
            best_tuple = (z_c, fp, op, sr, s2)

    z_cand, fp, op, sr_f, s2_f = best_tuple
    if best_bf == 0.0 and int(np.sum((fp > 0.5) | (op > 0.5))) == 0:
        return z.copy(), fp, op, sr_f, s2_f, 0.0
    w_rep = sigmoid(best_bf)
    z_use = (1.0 - w_rep) * z + w_rep * z_cand
    return (
        z_use,
        fp * w_rep,
        op * w_rep,
        sr_f,
        s2_f,
        best_bf,
    )


def _softplus_scalar(x: float) -> float:
    if x > 40.0:
        return x
    if x < -40.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def _neg_kl_bern_from_logit(lbf: float, log_prior_odds: float) -> tuple[float, float]:
    """Return (q_l, -KL(Bern(q_l) || Bern(pi_0))) for q_l = sigmoid(lbf - log_prior_odds)."""
    x = lbf - log_prior_odds
    if x >= 0.0:
        ex = math.exp(-x) if x < 700.0 else 0.0
        q = 1.0 / (1.0 + ex)
        one_m_q = ex * q
        neg_kl = one_m_q * lbf + math.log1p(ex) - _softplus_scalar(log_prior_odds)
    else:
        ex = math.exp(x) if x > -700.0 else 0.0
        q = ex / (1.0 + ex)
        neg_kl = math.log1p(ex) - _softplus_scalar(-log_prior_odds) - q * lbf
    return q, neg_kl


def _ser_neg_kl_exact(
    al: np.ndarray,
    mu: np.ndarray,
    mu2: np.ndarray,
    vl: float,
    lp_full: np.ndarray,
    a_used: np.ndarray | None = None,
) -> float:
    """Exact -KL(q_l^cond || p_l^cond) directly from variational parameters (never stale)."""
    if vl <= 0.0:
        return 0.0
    nz = np.flatnonzero(al > 0.0)
    if nz.size == 0:
        return 0.0
    a_nz = al[nz]
    mu_nz = mu[nz]
    lp_nz = lp_full[nz]
    if a_used is not None:
        av = np.maximum(a_used[nz], 0.0) * vl
        gauss_kl = 0.5 * ((mu_nz * mu_nz) / vl - av / (1.0 + av) + np.log1p(av))
    else:
        h_nz = np.maximum(mu2[nz] - mu_nz * mu_nz, 1e-300)
        gauss_kl = 0.5 * (mu2[nz] / vl - 1.0 - np.log(h_nz / vl))
    cat_kl = np.log(a_nz) - lp_nz
    return -float(np.sum(a_nz * (cat_kl + gauss_kl)))


def _compute_exact_elbo(
    lam: np.ndarray,
    q_spec: np.ndarray,
    d_vec: np.ndarray,
    neg_kls: list[float],
    vs: list[float],
    log_prior_odds: float,
    n_null_implicit: int = 0,
    q_null_implicit: float = 0.0,
    d_tail: float = 1.0,
    lbfs: list[float] | tuple[float, ...] = (),
) -> float:
    """Exact Bernoulli-gated SuSiE-inf variational ELBO under factorized spike-and-slab posterior.

    q_spec and q_null_implicit must be exact gated expected residual energies
    E_q[(U^T(z - R_eff b))^2] under q(z_l, b_l) = (1 - q_l) delta_0 + q_l q_l^cond,
    and neg_kls[l] = -KL(q_l^cond || p_l^cond).
    """
    if lam.size == 0 and n_null_implicit <= 0:
        return 0.0
    ell = 0.0
    if lam.size > 0:
        qa = np.maximum(q_spec, 0.0)
        ell += -0.5 * float(np.sum(np.log(d_vec) + qa / d_vec))
    if n_null_implicit > 0:
        dt = max(float(d_tail), 1e-12)
        qt_bar = max(0.0, float(q_null_implicit)) / float(n_null_implicit)
        ell += -0.5 * float(n_null_implicit) * (math.log(dt) + qt_bar / dt)
    comp_kl = 0.0
    if lbfs:
        for nkl, vl, lm in zip(neg_kls, vs, lbfs):
            if vl > 0.0:
                ql, neg_kl_bern = _neg_kl_bern_from_logit(float(lm), log_prior_odds)
                comp_kl += ql * float(nkl) + neg_kl_bern
    else:
        comp_kl = float(sum(neg_kls))
    return ell + comp_kl


def _run_ibss_fit(
    spec: SpectralLD,
    uz: np.ndarray,
    lp_full: np.ndarray,
    lp_init: np.ndarray,
    sigma2_init: float,
    s_init: float,
    tau2_init: float,
    log_prior_odds: float,
    lbf_enter: float,
    max_components: int,
    max_phase1: int | None = None,
    max_phase2: int = 60,
    lock_noise_phase1: bool = False,
    lock_noise_phase2: bool = False,
    use_native: bool = True,
    n_threads: int = 1,
    z_vec: np.ndarray | None = None,
    a_res_init: float = 0.0,
    use_native_ser: bool | None = None,
) -> dict[str, Any]:
    """Run two-phase dynamic IBSS: greedy growth under lp_init, then joint refinement under lp_full."""
    U, U2, lam = spec.U, spec.U2, spec.lam
    ser_nat = use_native if use_native_ser is None else bool(use_native_ser)
    sigma2 = float(sigma2_init)
    s_mis = float(s_init)
    tau2 = float(tau2_init)
    a_res = float(a_res_init)

    lam_max_loc = max(1e-12, float(np.max(lam)) if lam.size > 0 else float(spec.lam_tail))
    tol_lam_loc = max(1e-6 * lam_max_loc, max(0.0, -spec.lam_min_raw))
    lam_clean = np.where((lam > tol_lam_loc) | spec.is_isolated, lam, 0.0)
    mean_l2 = (float(np.sum(lam_clean * lam_clean)) + float(spec.n_null_implicit) * (spec.lam_tail * spec.lam_tail)) / float(max(1, spec.p))
    mean_g = (float(np.sum((4.0 * lam_clean) / ((1.0 + lam_clean) * (1.0 + lam_clean)))) + float(spec.n_null_implicit) * ((4.0 * spec.lam_tail) / ((1.0 + spec.lam_tail) * (1.0 + spec.lam_tail)))) / float(max(1, spec.p))

    def spectral_ops(s2_v: float, sm_v: float, t2_v: float, ar_v: float = 0.0):
        dv = spectral_variance(lam_clean, s2_v, sm_v, t2_v, a_res=ar_v)
        dv = apply_isolated_ld_variance(spec, dv, lam_clean, uz, s2_v, sm_v, z_vec=z_vec, a_res=ar_v)
        inv_d = 1.0 / dv
        dt = spectral_variance_scalar(spec.lam_tail, s2_v, sm_v, t2_v, a_res=ar_v) if spec.is_thin else 1.0
        inv_dt = (1.0 / dt) if spec.is_thin else 0.0
        lh, lht, mod_f = _effective_mean_spectrum(
            spec, lam_clean, s2_v, sm_v, t2_v, ar_v, mean_l2, mean_g,
        )
        av = spec.a_diag(lh, inv_d, inv_dt, lam_tail_eff=lht if mod_f != 0.0 else None)
        wv = lh * inv_d
        return lh, lht, mod_f, dv, av, wv, dt, inv_dt

    alphas: list[np.ndarray] = []
    mus: list[np.ndarray] = []
    mu2s: list[np.ndarray] = []
    ubs: list[np.ndarray] = []
    lbf_vars: list[np.ndarray] = []
    lbfs: list[float] = []
    vs: list[float] = []
    neg_kls: list[float] = []

    ur = uz.copy()
    lam_hat, lam_hat_tail, is_mod, d_vec, a_vec, w_vec, d_tail, inv_d_tail = spectral_ops(sigma2, s_mis, tau2, a_res)
    use_r_vec = bool(spec.is_thin and lam_hat_tail > 0.0 and z_vec is not None)
    r_vec = z_vec.copy() if use_r_vec else None
    n_iter = 0
    converged = False

    def compute_c(r_cur: np.ndarray | None, ur_cur: np.ndarray) -> np.ndarray:
        if not use_r_vec:
            return spec.u_matvec(w_vec * ur_cur)
        return spec.c_matvec(r_cur, ur_cur, lam_hat, 1.0 / d_vec, inv_d_tail, lam_tail_eff=lam_hat_tail if is_mod != 0.0 else None)

    p1_cap = max_components if max_phase1 is None else min(max_components, max_phase1)
    for _ in range(p1_cap):
        c_new = compute_c(r_vec, ur)
        al, mu, mu2, lv, lm, vl = _ser_step(a_vec, c_new, lp_init, use_native=ser_nat, n_threads=n_threads)
        if vl <= 0.0 or lm <= lbf_enter:
            break
        ub_new = spec.ut_sparse_matvec(al, mu)
        alphas.append(al)
        mus.append(mu)
        mu2s.append(mu2)
        ubs.append(ub_new)
        lbf_vars.append(lv)
        lbfs.append(lm)
        vs.append(vl)
        neg_kls.append(_ser_neg_kl_exact(al, mu, mu2, vl, lp_full, a_used=a_vec))
        ur = ur - lam_hat * ub_new
        if use_r_vec and r_vec is not None:
            r_vec = r_vec - _sparse_reff_matvec(spec, al, mu, lam_clean, lam_hat, lam_hat_tail, is_mod)

        # Coordinate-ascent sweep over existing components (every 2nd step beyond 6; Phase 2 converges all)
        if len(alphas) <= 6 or (len(alphas) % 2 == 0):
            for l_idx in range(len(alphas)):
                ur_l = ur + lam_hat * ubs[l_idx]
                r_l = (r_vec + _sparse_reff_matvec(spec, alphas[l_idx], mus[l_idx], lam_clean, lam_hat, lam_hat_tail, is_mod)) if (use_r_vec and r_vec is not None) else None
                c_l = compute_c(r_l, ur_l)
                al_n, mu_n, mu2_n, lv_n, lm_n, vl_n = _ser_step(a_vec, c_l, lp_init, use_native=ser_nat, n_threads=n_threads)
                ub_n = spec.ut_sparse_matvec(al_n, mu_n)
                alphas[l_idx], mus[l_idx], mu2s[l_idx], ubs[l_idx] = al_n, mu_n, mu2_n, ub_n
                lbf_vars[l_idx], lbfs[l_idx], vs[l_idx] = lv_n, lm_n, vl_n
                neg_kls[l_idx] = _ser_neg_kl_exact(al_n, mu_n, mu2_n, vl_n, lp_full, a_used=a_vec)
                ur = ur_l - lam_hat * ub_n
                if use_r_vec and r_l is not None:
                    r_vec = r_l - _sparse_reff_matvec(spec, al_n, mu_n, lam_clean, lam_hat, lam_hat_tail, is_mod)
        n_iter += 1
        if not lock_noise_phase1:
            q_spec, ur, q_tail, r_vec = _compute_expected_spectral_energy_thin(spec, lam_hat, uz, z_vec, alphas, mus, mu2s, lam_clean=lam_clean, lam_hat_tail=lam_hat_tail, c0=is_mod, ubs=ubs)
            sigma2, s_mis, tau2, a_res = _estimate_noise_4(
                lam, q_spec, allow_tau=False, robust_sigma=True, is_isolated=spec.is_isolated,
                lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=n_threads,
                n_null_implicit=spec.n_null_implicit, q_null_implicit=q_tail, lam_tail=spec.lam_tail,
            )
            lam_hat, lam_hat_tail, is_mod, d_vec, a_vec, w_vec, d_tail, inv_d_tail = spectral_ops(sigma2, s_mis, tau2, a_res)
            use_r_vec = bool(spec.is_thin and lam_hat_tail > 0.0 and z_vec is not None)
            if use_r_vec:
                _, ur, _, r_vec = _compute_expected_spectral_energy_thin(spec, lam_hat, uz, z_vec, alphas, mus, mu2s, lam_clean=lam_clean, lam_hat_tail=lam_hat_tail, c0=is_mod, ubs=ubs)
            else:
                _, ur, _, _ = _compute_expected_spectral_energy_thin(spec, lam_hat, uz, z_vec, alphas, mus, mu2s, lam_clean=lam_clean, lam_hat_tail=lam_hat_tail, c0=is_mod, ubs=ubs)
                r_vec = None

    # Phase 2: joint IBSS + exact spectral noise EM under unmasked lp_full
    for _ in range(max_phase2):
        n_iter += 1
        max_diff = 0.0
        for l_idx in range(len(alphas)):
            ur_l = ur + lam_hat * ubs[l_idx]
            r_l = (r_vec + _sparse_reff_matvec(spec, alphas[l_idx], mus[l_idx], lam_clean, lam_hat, lam_hat_tail, is_mod)) if (use_r_vec and r_vec is not None) else None
            c_l = compute_c(r_l, ur_l)
            al_n, mu_n, mu2_n, lv_n, lm_n, vl_n = _ser_step(a_vec, c_l, lp_full, use_native=ser_nat, n_threads=n_threads)
            diff = float(np.max(np.abs(al_n - alphas[l_idx])))
            if diff > max_diff:
                max_diff = diff
            ub_n = spec.ut_sparse_matvec(al_n, mu_n)
            alphas[l_idx], mus[l_idx], mu2s[l_idx], ubs[l_idx] = al_n, mu_n, mu2_n, ub_n
            lbf_vars[l_idx], lbfs[l_idx], vs[l_idx] = lv_n, lm_n, vl_n
            neg_kls[l_idx] = _ser_neg_kl_exact(al_n, mu_n, mu2_n, vl_n, lp_full, a_used=a_vec)
            ur = ur_l - lam_hat * ub_n
            if use_r_vec and r_l is not None:
                r_vec = r_l - _sparse_reff_matvec(spec, al_n, mu_n, lam_clean, lam_hat, lam_hat_tail, is_mod)

        # Prune dead components
        keep = [i for i, vl in enumerate(vs) if vl > 0.0 and lbfs[i] > 1e-6]
        if len(keep) < len(alphas):
            alphas = [alphas[i] for i in keep]
            mus = [mus[i] for i in keep]
            mu2s = [mu2s[i] for i in keep]
            ubs = [ubs[i] for i in keep]
            lbf_vars = [lbf_vars[i] for i in keep]
            lbfs = [lbfs[i] for i in keep]
            vs = [vs[i] for i in keep]
            neg_kls = [neg_kls[i] for i in keep]
            max_diff = max(max_diff, 1e-2)

        if not lock_noise_phase2:
            q_spec, ur, q_tail, r_vec = _compute_expected_spectral_energy_thin(spec, lam_hat, uz, z_vec, alphas, mus, mu2s, lam_clean=lam_clean, lam_hat_tail=lam_hat_tail, c0=is_mod, ubs=ubs)
            s2_n, sm_n, t2_n, ar_n = _estimate_noise_4(
                lam, q_spec, allow_tau=True, robust_sigma=False, is_isolated=spec.is_isolated,
                lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=n_threads,
                n_null_implicit=spec.n_null_implicit, q_null_implicit=q_tail, lam_tail=spec.lam_tail,
            )
            noise_diff = (
                abs(s2_n - sigma2) / max(1.0, sigma2)
                + abs(sm_n - s_mis)
                + abs(t2_n - tau2) / max(1.0, tau2)
                + abs(ar_n - a_res) / max(1.0, a_res)
            )
            sigma2, s_mis, tau2, a_res = s2_n, sm_n, t2_n, ar_n
            lam_hat, lam_hat_tail, is_mod, d_vec, a_vec, w_vec, d_tail, inv_d_tail = spectral_ops(sigma2, s_mis, tau2, a_res)
            use_r_vec = bool(spec.is_thin and lam_hat_tail > 0.0 and z_vec is not None)
            if use_r_vec:
                _, ur, _, r_vec = _compute_expected_spectral_energy_thin(spec, lam_hat, uz, z_vec, alphas, mus, mu2s, lam_clean=lam_clean, lam_hat_tail=lam_hat_tail, c0=is_mod, ubs=ubs)
            else:
                _, ur, _, _ = _compute_expected_spectral_energy_thin(spec, lam_hat, uz, z_vec, alphas, mus, mu2s, lam_clean=lam_clean, lam_hat_tail=lam_hat_tail, c0=is_mod, ubs=ubs)
                r_vec = None
        else:
            noise_diff = 0.0

        if max_diff < (1e-4 if lock_noise_phase2 else 1e-5) and noise_diff < 1e-5:
            if len(alphas) < max_components:
                c_new = compute_c(r_vec, ur)
                al, mu, mu2, lv, lm, vl = _ser_step(a_vec, c_new, lp_full, use_native=ser_nat, n_threads=n_threads)
                if vl > 0.0 and lm > log_prior_odds:
                    ub_new = spec.ut_sparse_matvec(al, mu)
                    alphas.append(al)
                    mus.append(mu)
                    mu2s.append(mu2)
                    ubs.append(ub_new)
                    lbf_vars.append(lv)
                    lbfs.append(lm)
                    vs.append(vl)
                    neg_kls.append(_ser_neg_kl_exact(al, mu, mu2, vl, lp_full, a_used=a_vec))
                    ur = ur - lam_hat * ub_new
                    if use_r_vec and r_vec is not None:
                        r_vec = r_vec - _sparse_reff_matvec(spec, al, mu, lam_clean, lam_hat, lam_hat_tail, is_mod)
                    continue
            converged = True
            break

    q_act_final = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(vs, lbfs)]
    ubs_gated = [ql * ub for ql, ub in zip(q_act_final, ubs)]
    q_final, _, q_tail_final, _ = _compute_expected_spectral_energy_thin(
        spec, lam_hat, uz, z_vec, alphas, mus, mu2s,
        lam_clean=lam_clean, lam_hat_tail=lam_hat_tail, c0=is_mod,
        ubs=ubs_gated, q_active=q_act_final,
    )
    elbo = _compute_exact_elbo(
        lam, q_final, d_vec, neg_kls, vs, log_prior_odds,
        n_null_implicit=spec.n_null_implicit, q_null_implicit=q_tail_final,
        d_tail=d_tail, lbfs=lbfs,
    )
    return {
        "alphas": alphas,
        "mus": mus,
        "mu2s": mu2s,
        "lbf_vars": lbf_vars,
        "lbfs": lbfs,
        "vs": vs,
        "sigma2": sigma2,
        "s_mis": s_mis,
        "tau2": tau2,
        "a_res": a_res,
        "elbo": elbo,
        "converged": converged,
        "n_iter": n_iter,
    }




def _ser_step_target_lbf(
    a_bl: np.ndarray,
    c_bl: np.ndarray,
    lp: np.ndarray,
    lbf_w: float,
    log_prior_odds: float,
    use_native_ser: bool,
    n_threads: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, np.ndarray]:
    """Exact Gaussian SER with smooth existence-gated precision scaling.

    For sub-threshold spectral components (lbf_w <= log_prior_odds), scales (a_bl, c_bl)
    by the unique monotone gamma in (0, 1] such that lbf <= lbf_w <= log_prior_odds,
    preserving null calibration while keeping exact Gaussian SER identities
    (lbf == logsumexp(lbf_variable + lp) and exact variational ELBO). For active
    components (lbf_w > log_prior_odds), smoothly releases gamma -> 1 via dw / (1 + dw).
    """
    al1, mu1, mu21, lv1, lm1, v1 = _ser_step(a_bl, c_bl, lp, use_native=use_native_ser, n_threads=n_threads)
    if v1 <= 0.0 or lbf_w <= 0.0 or lm1 <= lbf_w + 1e-9:
        return al1, mu1, mu21, lv1, lm1, v1, a_bl
    dw = max(0.0, lbf_w - log_prior_odds)
    w_act = dw / (1.0 + dw) if dw > 0.0 else 0.0
    target = lbf_w + w_act * (lm1 - lbf_w)
    if lm1 <= target + 1e-7:
        return al1, mu1, mu21, lv1, lm1, v1, a_bl
    lo_g = 0.0
    hi_g = 1.0
    for _ in range(24):
        mid = 0.5 * (lo_g + hi_g)
        al, mu, mu2, lv, lm, v = _ser_step(mid * a_bl, mid * c_bl, lp, use_native=use_native_ser, n_threads=n_threads)
        if lm > target:
            hi_g = mid
        else:
            lo_g = mid
            if (target - lm) <= 1e-6:
                return al, mu, mu2, lv, lm, v, mid * a_bl
    a_used = lo_g * a_bl
    al, mu, mu2, lv, lm, v = _ser_step(a_used, lo_g * c_bl, lp, use_native=use_native_ser, n_threads=n_threads)
    return al, mu, mu2, lv, lm, v, a_used


def _mismatch_variance_decomp(
    sigma2: float,
    s_mis: float,
    tau2: float,
    a_res: float,
    mean_g: float,
    mean_l2: float,
) -> tuple[float, float, float]:
    """Trace-conserving split of fitted spectral noise into (s2_bg, sig_mis, matched_var).

    Zero when s_mis == 0 and a_res == 0 so matched-LD loci are untouched identically.
    """
    a0 = sigma2 * s_mis
    a1 = sigma2 * (1.0 - s_mis)
    s2_bg = max(1.0, a1 - a_res)
    a1_mis = min(max(0.0, a1 - 1.0), max(0.0, a_res))
    sig_mis = max(0.0, a0 + a1_mis + max(0.0, a_res) * mean_g)
    matched_var = s2_bg + max(0.0, tau2) * mean_l2
    return s2_bg, sig_mis, matched_var


def _k0_smooth_ranking_pip(
    z_eff: np.ndarray,
    lp: np.ndarray,
    log_prior_odds: float,
    sigma2: float,
    s_mis: float,
    tau2: float,
    a_res: float,
    mean_g: float,
    mean_l2: float,
    use_native_ser: bool,
    n_threads: int,
    d_n: np.ndarray | None = None,
) -> np.ndarray:
    """Smooth sub-calling (PIP < 0.5, 0 CS) LD-free ranking when K == 0."""
    p = z_eff.shape[0]
    s2_bg, sig_mis, _ = _mismatch_variance_decomp(sigma2, s_mis, tau2, a_res, mean_g, mean_l2)
    tr0 = s2_bg / (s2_bg + sig_mis) if sig_mis > 0.0 else 1.0
    kap0 = s2_bg + tr0 * max(0.0, tau2) * mean_l2
    inv_k0 = 1.0 / max(kap0, 1e-12)
    if d_n is None:
        a0_f = np.full(p, inv_k0, dtype=np.float64)
        c0_f = z_eff * a0_f
    else:
        a0_f = (d_n * d_n) * inv_k0
        c0_f = (d_n * z_eff) * inv_k0
    al0, _, _, _, ev0, v0 = _ser_step(a0_f, c0_f, lp, use_native=use_native_ser, n_threads=n_threads)
    if v0 <= 0.0:
        return np.zeros(p, dtype=np.float64)
    q0 = 0.5 * sigmoid(ev0 - log_prior_odds)
    return np.clip(q0 * al0, 0.0, 0.5)



def _clean_pair_log_prior(lp: np.ndarray, outlier_prob: np.ndarray) -> np.ndarray:
    """Smooth Bayesian clean-variant log-prior for 2-effect pair evaluation (identical to lp when outlier_prob == 0)."""
    if not np.any(outlier_prob > 0.0):
        return lp
    lp_clean = lp + np.log(np.maximum(1.0 - np.clip(outlier_prob, 0.0, 1.0), 1e-6))
    fin = np.isfinite(lp_clean)
    if not np.any(fin):
        return lp
    return lp_clean - logsumexp_1d(lp_clean)


def _ld_score_diag(spec: SpectralLD, lam_clean: np.ndarray) -> np.ndarray:
    """Exact per-SNP LD score l_j = ||R_{:,j}||_2^2 in O(pm) matrix-free."""
    if spec.r2_diag is not None:
        return np.maximum(1.0, spec.r2_diag)
    l_s = spec.u2_matvec(lam_clean * lam_clean)
    if spec.is_thin and spec.lam_tail > 0.0 and spec.u2_row_sum is not None:
        l_s = l_s + (spec.lam_tail * spec.lam_tail) * np.maximum(0.0, 1.0 - spec.u2_row_sum)
    return np.maximum(1.0, l_s)


def _polish_ibss_candidate(
    spec: SpectralLD,
    uz: np.ndarray,
    z_eff: np.ndarray,
    lp: np.ndarray,
    log_prior_odds: float,
    lam_clean: np.ndarray,
    ml2: float,
    mg: float,
    al0: list[np.ndarray],
    mu0: list[np.ndarray],
    m20: list[np.ndarray],
    v0: list[float],
    lb0: list[float],
    lv0: list[np.ndarray],
    s2_0: float,
    sm_0: float,
    t2_0: float,
    ar_0: float,
    use_native: bool,
    use_native_ser: bool,
    nt: int,
    reest_once: bool = False,
    reest_em: bool = False,
    max_it: int = 25,
) -> dict[str, Any]:
    """Matrix-free warm-start IBSS polish with exact variational ELBO evaluation."""
    lam = spec.lam
    al_l = [a.copy() for a in al0]
    mu_l = [m.copy() for m in mu0]
    m2_l = [m.copy() for m in m20]
    v_l = list(v0)
    lb_l = list(lb0)
    lv_l = [x.copy() for x in lv0]
    s2, sm, t2, ar = float(s2_0), float(sm_0), float(t2_0), float(ar_0)
    if reest_once or reest_em:
        lh_b, lht_b, mod_b = _effective_mean_spectrum(spec, lam_clean, s2, sm, t2, ar, ml2, mg)
        qb, _, qtb, _ = _compute_expected_spectral_energy_thin(
            spec, lh_b, uz, z_eff, al_l, mu_l, m2_l,
            lam_clean=lam_clean, lam_hat_tail=lht_b, c0=mod_b,
        )
        s2, sm, t2, ar = _estimate_noise_4(
            lam, qb, allow_tau=True, robust_sigma=False, is_isolated=spec.is_isolated,
            lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=nt,
            n_null_implicit=spec.n_null_implicit, q_null_implicit=qtb, lam_tail=spec.lam_tail,
        )
    iters_used = 0
    pol_converged = False
    for _ in range(max_it):
        iters_used += 1
        lh_p, lht_p, mod_p = _effective_mean_spectrum(spec, lam_clean, s2, sm, t2, ar, ml2, mg)
        dv_p = spectral_variance(lam_clean, s2, sm, t2, a_res=ar)
        dv_p = apply_isolated_ld_variance(spec, dv_p, lam_clean, uz, s2, sm, z_vec=z_eff, a_res=ar)
        dt_p = spectral_variance_scalar(spec.lam_tail, s2, sm, t2, a_res=ar) if spec.is_thin else 1.0
        inv_dt_p = (1.0 / dt_p) if spec.is_thin else 0.0
        inv_dv_p = 1.0 / dv_p
        av_p = spec.a_diag(lh_p, inv_dv_p, inv_dt_p, lam_tail_eff=lht_p if mod_p != 0.0 else None)
        wv_p = lh_p * inv_dv_p
        use_r_p = bool(spec.is_thin and lht_p > 0.0)
        ubs_p = [spec.ut_sparse_matvec(a, m) for a, m in zip(al_l, mu_l)]
        ur_p = uz - lh_p * sum(ubs_p) if ubs_p else uz.copy()
        if use_r_p:
            r_p: np.ndarray | None = z_eff.copy()
            for a, m in zip(al_l, mu_l):
                r_p -= _sparse_reff_matvec(spec, a, m, lam_clean, lh_p, lht_p, mod_p)
        else:
            r_p = None
        md_p = 0.0
        for li in range(len(al_l)):
            ur_l = ur_p + lh_p * ubs_p[li]
            if use_r_p and r_p is not None:
                r_l = r_p + _sparse_reff_matvec(spec, al_l[li], mu_l[li], lam_clean, lh_p, lht_p, mod_p)
                c_l = spec.c_matvec(r_l, ur_l, lh_p, inv_dv_p, inv_dt_p, lam_tail_eff=lht_p if mod_p != 0.0 else None)
            else:
                r_l = None
                c_l = spec.u_matvec(wv_p * ur_l)
            an, mn, m2n, lvn, lmn, vn = _ser_step(av_p, c_l, lp, use_native=use_native_ser, n_threads=nt)
            md_p = max(md_p, float(np.max(np.abs(an - al_l[li]))))
            al_l[li], mu_l[li], m2_l[li], lv_l[li], lb_l[li], v_l[li] = an, mn, m2n, lvn, lmn, vn
            ubn = spec.ut_sparse_matvec(an, mn)
            ubs_p[li] = ubn
            ur_p = ur_l - lh_p * ubn
            if use_r_p and r_l is not None:
                r_p = r_l - _sparse_reff_matvec(spec, an, mn, lam_clean, lh_p, lht_p, mod_p)
        if reest_em:
            keep = [i for i, v in enumerate(v_l) if v > 0.0 and lb_l[i] > 1e-6]
            if len(keep) < len(al_l):
                al_l = [al_l[i] for i in keep]
                mu_l = [mu_l[i] for i in keep]
                m2_l = [m2_l[i] for i in keep]
                v_l = [v_l[i] for i in keep]
                lb_l = [lb_l[i] for i in keep]
                lv_l = [lv_l[i] for i in keep]
                md_p = max(md_p, 1e-2)
            qb, _, qtb, _ = _compute_expected_spectral_energy_thin(
                spec, lh_p, uz, z_eff, al_l, mu_l, m2_l,
                lam_clean=lam_clean, lam_hat_tail=lht_p, c0=mod_p,
            )
            s2n, smn, t2n, arn = _estimate_noise_4(
                lam, qb, allow_tau=True, robust_sigma=False, is_isolated=spec.is_isolated,
                lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=nt,
                n_null_implicit=spec.n_null_implicit, q_null_implicit=qtb, lam_tail=spec.lam_tail,
            )
            nd = (
                abs(s2n - s2) / max(1.0, s2)
                + abs(smn - sm)
                + abs(t2n - t2) / max(1.0, t2)
                + abs(arn - ar) / max(1.0, ar)
            )
            s2, sm, t2, ar = s2n, smn, t2n, arn
        else:
            nd = 0.0
        if md_p < 1e-4 and nd < 1e-4:
            pol_converged = True
            break

    lh_p, lht_p, mod_p = _effective_mean_spectrum(spec, lam_clean, s2, sm, t2, ar, ml2, mg)
    dv_p = spectral_variance(lam_clean, s2, sm, t2, a_res=ar)
    dv_p = apply_isolated_ld_variance(spec, dv_p, lam_clean, uz, s2, sm, z_vec=z_eff, a_res=ar)
    dt_p = spectral_variance_scalar(spec.lam_tail, s2, sm, t2, a_res=ar) if spec.is_thin else 1.0
    inv_dt_p = (1.0 / dt_p) if spec.is_thin else 0.0
    av_p = spec.a_diag(lh_p, 1.0 / dv_p, inv_dt_p, lam_tail_eff=lht_p if mod_p != 0.0 else None)
    nk_p = [_ser_neg_kl_exact(a, m, m2, v, lp, a_used=av_p) for a, m, m2, v in zip(al_l, mu_l, m2_l, v_l)]
    qa_p = [sigmoid(lm - log_prior_odds) if v > 0.0 else 0.0 for v, lm in zip(v_l, lb_l)]
    qf, _, qtf, _ = _compute_expected_spectral_energy_thin(
        spec, lh_p, uz, z_eff, al_l, mu_l, m2_l,
        lam_clean=lam_clean, lam_hat_tail=lht_p, c0=mod_p, q_active=qa_p,
    )
    elbo = _compute_exact_elbo(
        lam, qf, dv_p, nk_p, v_l, log_prior_odds,
        n_null_implicit=spec.n_null_implicit, q_null_implicit=qtf,
        d_tail=dt_p, lbfs=lb_l,
    )
    return {
        "alphas": al_l,
        "mus": mu_l,
        "mu2s": m2_l,
        "lbf_vars": lv_l,
        "lbfs": lb_l,
        "vs": v_l,
        "sigma2": s2,
        "s_mis": sm,
        "tau2": t2,
        "a_res": ar,
        "elbo": elbo,
        "converged": pol_converged,
        "n_iter": iters_used,
    }


def _m1_joint_pair_sweeps(
    spec: SpectralLD,
    z_eff: np.ndarray,
    lp: np.ndarray,
    lp_pair: np.ndarray,
    log_prior_odds: float,
    alphas: list[np.ndarray],
    mus: list[np.ndarray],
    mu2s: list[np.ndarray],
    lbf_vars: list[np.ndarray],
    lbfs: list[float],
    vs: list[float],
    s2_bg_m1: float,
    tau2: float,
    ml2: float,
    phi_mis_m1: float,
    trust_m1: float,
    mean_aW: float,
    l_score: np.ndarray | None,
    use_native: bool,
) -> bool:
    """In-place matrix-free joint (l, m) 2-effect pair sweeps for active M1 components under LD mismatch."""
    p = z_eff.shape[0]
    if len(alphas) < 2 or (1.0 - trust_m1) <= 0.02:
        return False
    qa_p = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(vs, lbfs)]
    act = [i for i, q in enumerate(qa_p) if q > 0.25 and vs[i] > 0.0]
    if len(act) < 2:
        return False
    # Bound combinatorial pair sweeps on extreme high-K loci to top 12 active components
    if len(act) > 12:
        act = sorted(act, key=lambda i: (-lbfs[i], -vs[i]))[:12]

    al_base = [a.copy() for a in alphas]
    mu_base = [m.copy() for m in mus]
    mu2_base = [m2.copy() for m2 in mu2s]
    b_cur = [qa_p[i] * alphas[i] * mus[i] for i in range(len(alphas))]
    f_cur = [_sparse_rmatvec(spec, qa_p[i] * alphas[i], mus[i]) for i in range(len(alphas))]
    cv_cur = [
        max(0.0, qa_p[i] * float(np.sum(alphas[i] * mu2s[i])) - float(np.dot(b_cur[i], f_cur[i])))
        for i in range(len(alphas))
    ]
    b_tot = np.zeros(p, dtype=np.float64)
    f_tot = np.zeros(p, dtype=np.float64)
    for b_i, f_i in zip(b_cur, f_cur):
        b_tot += b_i
        f_tot += f_i
    cv_tot = float(sum(cv_cur))

    changed = False
    for _sw in range(3):
        max_chg = 0.0
        for ai_i in range(len(act)):
            for aj_i in range(ai_i + 1, len(act)):
                li, mi = act[ai_i], act[aj_i]
                nf_l = float(np.linalg.norm(f_cur[li]))
                nf_m = float(np.linalg.norm(f_cur[mi]))
                f_corr = abs(float(np.dot(f_cur[li], f_cur[mi]))) / max(1e-12, nf_l * nf_m)
                if f_corr > 0.95:
                    continue
                b_o = b_tot - b_cur[li] - b_cur[mi]
                f_o = f_tot - f_cur[li] - f_cur[mi]
                T_o = max(0.0, float(np.dot(b_o, f_o)) + (cv_tot - cv_cur[li] - cv_cur[mi]))
                x_lm = z_eff - f_o
                kap_c = s2_bg_m1 + trust_m1 * max(0.0, tau2) * ml2
                kap_i = phi_mis_m1 * T_o
                sl = np.abs(f_cur[li])
                sm_p = np.abs(f_cur[mi])
                Vs_lm = max(vs[li], vs[mi])
                Vw_lm = min(vs[li], vs[mi])
                _, _, _, out_lm = pruned_pair_kernel(
                    x_lm, kap_c, kap_i, phi_mis_m1, spec, l_score, Vs_lm, Vw_lm, lp_pair,
                    sl=sl, sm=sm_p, block_scale=0.0, use_native=use_native,
                )
                aF_bar = 1.0 / max(1.0, kap_c + kap_i)
                w_spec = (trust_m1 * mean_aW) / max(1e-12, trust_m1 * mean_aW + (1.0 - trust_m1) * aF_bar)
                for slot, ci in ((0, li), (1, mi)):
                    aF = np.maximum(out_lm[slot, 0], 1e-300)
                    aF_s = float(np.sum(aF))
                    if aF_s <= 0.0 or not math.isfinite(aF_s):
                        continue
                    aF = aF / aF_s
                    mF = out_lm[slot, 1] / np.maximum(out_lm[slot, 0], 1e-300)
                    m2F = out_lm[slot, 2] / np.maximum(out_lm[slot, 0], 1e-300)
                    al_new = (1.0 - w_spec) * aF + w_spec * al_base[ci]
                    al_new = np.maximum(al_new, 1e-300)
                    al_new = al_new / float(np.sum(al_new))
                    lv_new = np.log(al_new) - lp + lbfs[ci]
                    mu_new = (1.0 - w_spec) * mF + w_spec * mu_base[ci]
                    mu2_new = (1.0 - w_spec) * m2F + w_spec * mu2_base[ci]
                    diff = float(np.max(np.abs(al_new - alphas[ci])))
                    if diff > max_chg:
                        max_chg = diff
                    changed = True
                    alphas[ci] = al_new
                    mus[ci] = mu_new
                    mu2s[ci] = mu2_new
                    lbf_vars[ci] = lv_new
                    b_new = qa_p[ci] * al_new * mu_new
                    f_new = _sparse_rmatvec(spec, qa_p[ci] * al_new, mu_new)
                    cv_new = max(0.0, qa_p[ci] * float(np.sum(al_new * mu2_new)) - float(np.dot(b_new, f_new)))
                    b_tot = b_tot - b_cur[ci] + b_new
                    f_tot = f_tot - f_cur[ci] + f_new
                    cv_tot = cv_tot - cv_cur[ci] + cv_new
                    b_cur[ci] = b_new
                    f_cur[ci] = f_new
                    cv_cur[ci] = cv_new
        if max_chg < 1e-4:
            break
    return changed


def _solve_single_locus_lanczos(
    spec: SpectralLD,
    z: np.ndarray,
    lp: np.ndarray,
    prior_weights: np.ndarray,
    coverage: float,
    n: float | np.ndarray | None,
    use_native: bool,
    use_native_ser: bool,
    nt: int,
    _return_clean_init: bool = False,
    _clean_only: bool = False,
    _local_mismatch_scale: bool = False,
    _meta_ctx: dict[str, Any] | None = None,
) -> Any:
    """Full-spectrum matrix-free Lanczos fine-mapping solver (matrix-free operator counterpart of _solve_single_locus)."""
    assert spec._lanczos is not None
    p = z.shape[0]
    lz = spec._lanczos
    dos_lam: np.ndarray = lz["dos_lam"]
    dos_w: np.ndarray = lz["dos_w"]
    loc_th: np.ndarray = lz["loc_th"]
    loc_w: np.ndarray = lz["loc_w"]
    iso_snp: np.ndarray = lz["is_isolated_snp"]
    has_iso = bool(lz["n_iso"] > 0)
    n_cpl = int(lz["n_cpl"])
    lam_max_loc = max(1e-12, float(lz["lam_max"]))
    tol_lam_loc = max(1e-6 * lam_max_loc, max(0.0, -spec.lam_min_raw))
    m_eff_use = float(_meta_ctx["m_eff_R"]) if _meta_ctx is not None else float(spec.m_eff)
    log_prior_odds = math.log(1.0 + max(1.0, m_eff_use))
    _R_cs_lz: Any = _meta_ctx["R_orig"] if _meta_ctx is not None else spec
    lbf_enter = 0.5
    M_global = 72

    def _clean_lam(l_arr: np.ndarray) -> np.ndarray:
        return np.where(l_arr > tol_lam_loc, l_arr, 0.0)

    def _z_cpl(v: np.ndarray) -> np.ndarray:
        if not has_iso:
            return v
        out = v.copy()
        out[iso_snp] = 0.0
        return out

    def _robust_s2_coord(z_in: np.ndarray) -> float:
        z2 = z_in * z_in
        c3_t = 3.0 * _STUDENT_T3_GAUSS_SCALE
        s2_c = max(1.0, float(np.median(z2)) / _CHI2_1_MEDIAN)
        for _ in range(12):
            s2_n = max(1.0, float(np.mean((4.0 * z2) / (c3_t * s2_c + z2))) * s2_c)
            if abs(s2_n - s2_c) <= 1e-8 * s2_c:
                s2_c = s2_n
                break
            s2_c = s2_n
        return s2_c

    def _robust_z_t3(z_in: np.ndarray) -> np.ndarray:
        s2_c = _robust_s2_coord(z_in)
        c3_t = 3.0 * _STUDENT_T3_GAUSS_SCALE
        z2 = z_in * z_in
        w_t = (4.0 * s2_c) / (c3_t * s2_c + z2)
        # Re-normalize marginally so E[z_tilde^2] == s2_c under pure Gaussian noise
        return z_in * np.sqrt(w_t)

    def _fit_noise(
        q_terms: list[tuple[np.ndarray, np.ndarray]],
        allow_tau: bool,
        allow_res: bool,
        apply_tau_lr_shrink: bool = True,
    ) -> tuple[float, float, float, float]:
        if n_cpl < 4:
            return 1.0, 0.0, 0.0, 0.0
        th = fit_spectral_basis_is_decoupled(
            dos_lam,
            dos_w,
            q_terms,
            p_tot=float(p),
            lam_min_raw=spec.lam_min_raw,
            # Init/Phase 1 (allow_tau=False) still fits tau2*lam^2 as a nuisance term, matching
            # _estimate_noise_4, so unmodeled causal signal does not inflate the noise floor a1.
            allow_tau=True,
            allow_res=allow_res,
            apply_tau_lr_shrink=apply_tau_lr_shrink,
        )
        a0, a_res, a1 = float(th[0]), float(th[1]), float(th[2])
        t2 = float(th[3]) if allow_tau else 0.0
        s2 = a0 + a1
        s = a0 / s2 if s2 > 0.0 else 0.0
        if s <= 0.0 and a_res <= 1e-12:
            s = 0.0
            s2 = a1
            a_res = 0.0
        return s2, s, t2, a_res

    def _est_s_loo(z_vec: np.ndarray, basis_z: tuple[float, np.ndarray, np.ndarray, np.ndarray], s2_gc: float) -> float:
        if p <= 2:
            return 1e-2

        def med_ratio(s_val: float) -> float:
            def inv_fn(l: np.ndarray) -> np.ndarray:
                return 1.0 / np.maximum(s2_gc * ((1.0 - s_val) * np.maximum(l, 0.0) + s_val), 1e-10)
            pd = spec.lanczos_diag(inv_fn)
            ex = np.maximum(0.0, pd * s2_gc - 1.4)
            w_tag = ex / (1.0 + ex)
            mask_w = w_tag > 0.0
            w_tot = float(np.sum(w_tag))
            w0 = 5.0
            if w_tot <= w0 or not np.any(mask_w):
                return 0.0
            pr = spec.lanczos_apply(z_vec, inv_fn, max_M=M_global, basis=basis_z, n_threads=nt, use_native=use_native)
            t2 = (pr[mask_w] * pr[mask_w]) / pd[mask_w]
            wm = w_tag[mask_w]
            order = np.argsort(t2, kind="mergesort")
            vs_o = t2[order]
            ws_o = wm[order]
            cw = np.cumsum(ws_o)
            target = 0.5 * (w_tot - w0)
            idx = min(int(np.searchsorted(cw, target)), len(vs_o) - 1)
            c_hi = float(cw[idx])
            c_lo = float(cw[idx - 1]) if idx > 0 else 0.0
            v_lo = float(vs_o[idx - 1]) if idx > 0 else 0.0
            v_hi = float(vs_o[idx])
            frac = (target - c_lo) / max(c_hi - c_lo, 1e-30)
            med = v_lo + frac * (v_hi - v_lo)
            return float(med) / _CHI2_1_MEDIAN

        s_min, s_max = 2e-3, 0.95
        if med_ratio(s_min) <= 1.0:
            return s_min
        if med_ratio(s_max) >= 1.0:
            return s_max
        lo, hi = math.log(s_min), math.log(s_max)
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            if med_ratio(math.exp(mid)) > 1.0:
                lo = mid
            else:
                hi = mid
        return float(math.exp(hi))

    def _refine_local_quad_exact(idx_arr: np.ndarray, max_m_ref: int = 48) -> tuple[np.ndarray, np.ndarray]:
        """Run full unstopped local Lanczos (max_m_ref steps) for a small subset of variants."""
        k_sub = int(idx_arr.size)
        th_out = np.zeros((k_sub, max_m_ref), dtype=np.float64)
        w_out = np.zeros((k_sub, max_m_ref), dtype=np.float64)
        if k_sub == 0:
            return th_out, w_out
        R_op_ref = spec._ld_op
        if use_native and sp.issparse(R_op_ref):
            from ._native import csr_local_lanczos_subset
            R_csr_r = R_op_ref if sp.isspmatrix_csr(R_op_ref) else R_op_ref.tocsr()
            res_sub = csr_local_lanczos_subset(
                R_csr_r.data, R_csr_r.indices, R_csr_r.indptr, p, idx_arr, max_m_ref, 0.05, 0.0, nt
            )
            if res_sub is not None:
                return res_sub[0], res_sub[1]
        from scipy.linalg import eigh_tridiagonal
        # Process in small chunks of <= 32 so memory stays tiny even at p = 50,000
        for s0 in range(0, k_sub, 32):
            s1 = min(k_sub, s0 + 32)
            sub_idx = idx_arr[s0:s1]
            m_b = int(sub_idx.size)
            V_prev = np.zeros((p, m_b), dtype=np.float64)
            V_cur = np.zeros((p, m_b), dtype=np.float64)
            V_cur[sub_idx, np.arange(m_b)] = 1.0
            al_mat = np.zeros((m_b, max_m_ref), dtype=np.float64)
            be_mat = np.zeros((m_b, max_m_ref), dtype=np.float64)
            b_prev = np.zeros(m_b, dtype=np.float64)
            active = np.ones(m_b, dtype=bool)
            used = np.zeros(m_b, dtype=np.int32)
            for k_step in range(max_m_ref):
                if not np.any(active):
                    break
                act_i = np.flatnonzero(active)
                Vc_a = V_cur[:, act_i]
                W_a = np.asarray(R_op_ref @ Vc_a, dtype=np.float64)
                if k_step > 0:
                    W_a -= V_prev[:, act_i] * b_prev[act_i][None, :]
                a_k = np.einsum("ij,ij->j", Vc_a, W_a)
                W_a -= Vc_a * a_k[None, :]
                b_k = np.sqrt(np.maximum(0.0, np.einsum("ij,ij->j", W_a, W_a)))
                al_mat[act_i, k_step] = a_k
                be_mat[act_i, k_step] = b_k
                used[act_i] = k_step + 1
                cont = b_k > 1e-12
                if np.any(cont):
                    c_idx = act_i[cont]
                    V_prev[:, c_idx] = Vc_a[:, cont]
                    V_cur[:, c_idx] = W_a[:, cont] / b_k[cont][None, :]
                    b_prev[c_idx] = b_k[cont]
                if not np.all(cont):
                    active[act_i[~cont]] = False
            for ii_r in range(m_b):
                m_u = int(used[ii_r])
                if m_u <= 1:
                    th_out[s0 + ii_r, 0] = al_mat[ii_r, 0]
                    w_out[s0 + ii_r, 0] = 1.0
                else:
                    ev_r, ec_r = eigh_tridiagonal(al_mat[ii_r, :m_u], be_mat[ii_r, :m_u - 1], check_finite=False)
                    wt_r = ec_r[0, :] * ec_r[0, :]
                    ws_r = float(np.sum(wt_r))
                    if ws_r > 0.0:
                        wt_r /= ws_r
                    th_out[s0 + ii_r, :m_u] = ev_r
                    w_out[s0 + ii_r, :m_u] = wt_r
        return th_out, w_out

    def _g_fn_lz(l: np.ndarray) -> np.ndarray:
        lp_ = np.maximum(l, 0.0)
        return (4.0 * lp_) / ((1.0 + lp_) * (1.0 + lp_))

    _mean_g_lz = (float(np.dot(dos_w, _g_fn_lz(dos_lam))) + float(lz["n_iso"])) / float(max(1, p))
    _g_diag_lz = np.maximum(spec.lanczos_diag(_g_fn_lz), 0.0)
    _r2_off_lz = np.maximum(
        (spec.r2_diag if spec.r2_diag is not None else np.ones(p, dtype=np.float64)) - 1.0,
        0.0,
    )

    def _spectral_mis_lz(z_cur: np.ndarray) -> tuple[float, float, float]:
        z_rob_c = _robust_z_t3(z_cur)
        b_rc = spec.lanczos_basis(_z_cpl(z_rob_c), max_M=M_global, n_threads=nt, use_native=use_native)
        q_rc = [(b_rc[2], (b_rc[0] * b_rc[0]) * (b_rc[3][0, :] * b_rc[3][0, :]))]
        s2_4, s_4, _, ar_4 = _fit_noise(q_rc, allow_tau=False, allow_res=True, apply_tau_lr_shrink=False)
        ar_e = max(0.0, float(ar_4))
        f_mis = (ar_e * _mean_g_lz) / max(float(s2_4) + ar_e * _mean_g_lz, 1e-12)
        pur = (ar_e / max(ar_e + max(0.0, float(s2_4) * float(s_4)), 1e-12)) if ar_e > 0.0 else 0.0
        return ar_e, float(f_mis * pur), float(pur)

    def _corruption_estep_lz(
        z_vec: np.ndarray,
        basis_z: tuple[float, np.ndarray, np.ndarray, np.ndarray],
        s2_v: float,
        s_rob: float,
        smis_lz: tuple[float, float, float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, np.ndarray, np.ndarray, np.ndarray]]:
        zeros = np.zeros(p, dtype=np.float64)
        if p <= 2:
            return z_vec.copy(), zeros, zeros, basis_z
        s_eff = max(s_rob, 2e-3)
        ar_v, f_pure, pur = smis_lz
        sr_ex = max(0.0, s_eff - 2e-3)
        w_coord = sr_ex / (sr_ex + 2e-3)
        f_eff = 0.0 if _local_mismatch_scale else (f_pure * w_coord)
        ar_eff = 0.0 if _local_mismatch_scale else (ar_v * pur * w_coord)
        s_cau = 0.0 if _local_mismatch_scale else max(f_eff, sr_ex * pur)

        def d_fn(l: np.ndarray) -> np.ndarray:
            return spectral_variance(np.maximum(l, 0.0), s2_v, s_eff, 0.0)

        def inv_fn(l: np.ndarray) -> np.ndarray:
            return 1.0 / d_fn(l)

        def inv2_fn(l: np.ndarray) -> np.ndarray:
            iv = inv_fn(l)
            return iv * iv

        def a_fn(l: np.ndarray) -> np.ndarray:
            lp_ = np.maximum(l, 0.0)
            return (lp_ * lp_) * inv_fn(l)

        def c_fn(l: np.ndarray) -> np.ndarray:
            return np.maximum(l, 0.0) * inv_fn(l)

        p_diag = np.maximum(spec.lanczos_diag(inv_fn), 1e-12)
        p2_diag = np.maximum(spec.lanczos_diag(inv2_fn), p_diag * p_diag)
        if _meta_ctx is not None:
            _dn_m = _meta_ctx["d_n"]
            _need_m = _meta_ctx["need_idx"]
            a_c = (_dn_m * _dn_m) * spec.lanczos_diag(a_fn)
            if _need_m.size > 0:
                a_c[_need_m] = _meta_ctx["h_norm2"] * np.sum(_meta_ctx["h_w"] * inv_fn(_meta_ctx["h_th"]), axis=1)
            a_c = np.maximum(a_c, 1e-12)
            rp_diag = _dn_m * p_diag
        else:
            a_c = np.maximum(spec.lanczos_diag(a_fn), 1e-12)
            rp_diag = spec.lanczos_diag(c_fn)
        v_sig = np.maximum(spec.lanczos_diag(d_fn), 1.0)
        w2_plus1 = p2_diag / (p_diag * p_diag)
        w2_norm = np.maximum(0.0, w2_plus1 - 1.0)
        g_diag_loc = _g_diag_lz.copy()
        if pur * w_coord > 1e-12:
            pr0_lz = spec.lanczos_apply(z_vec, inv_fn, max_M=M_global, basis=basis_z, n_threads=nt, use_native=use_native)
            phi_w_eff = _estimate_w2_mismatch_phi(pr0_lz / p_diag, p_diag, v_sig, w2_norm) * (pur * w_coord)
        else:
            phi_w_eff = 0.0
        p_eff = 1.0 / (1.0 / p_diag + phi_w_eff * v_sig * w2_norm) if phi_w_eff > 0.0 else p_diag.copy()
        v0 = np.maximum(w2_plus1, 1.0 / p_eff)
        if _local_mismatch_scale:
            s_est = float(s_eff)
        else:
            d_min = float(spectral_variance_scalar(max(0.0, spec.lam_min_raw), s2_v, s_eff, 0.0))
            s_est = d_min / max(1.0, float(np.median(v_sig)))
        pi_f = 0.002
        pi_o = 0.002
        pi_c = min(0.02, 2.0 / p)
        pi_m = min(0.5, max(pi_o, s_est))
        pi_0 = max(1e-6, 1.0 - pi_f - pi_o - pi_c - pi_m)
        tagged = (p_eff * max(1.0, s2_v)) > 1.4

        refined_diag = np.zeros(p, dtype=bool)

        def _ensure_refined(cand_idx: np.ndarray) -> None:
            nonlocal p_diag, p2_diag, p_eff, a_c, rp_diag, w2_plus1, w2_norm, v0, tagged, g_diag_loc
            need = cand_idx[~refined_diag[cand_idx]]
            if need.size == 0:
                return
            th_r, w_r = _refine_local_quad_exact(need, max_m_ref=48)
            th_c = np.maximum(th_r, 0.0)
            p_diag[need] = np.maximum(np.sum(w_r * inv_fn(th_c), axis=1), 1e-12)
            p2_diag[need] = np.maximum(np.sum(w_r * (inv_fn(th_c) ** 2), axis=1), p_diag[need] * p_diag[need])
            g_diag_loc[need] = np.maximum(np.sum(w_r * _g_fn_lz(th_c), axis=1), 0.0)
            if _meta_ctx is not None:
                _dn_r = _meta_ctx["d_n"]
                _no_hi = _meta_ctx["need_pos"][need] < 0
                if np.any(_no_hi):
                    _n0 = need[_no_hi]
                    a_c[_n0] = np.maximum((_dn_r[_n0] * _dn_r[_n0]) * np.sum(w_r[_no_hi] * a_fn(th_c[_no_hi]), axis=1), 1e-12)
                rp_diag[need] = _dn_r[need] * p_diag[need]
            else:
                a_c[need] = np.maximum(np.sum(w_r * a_fn(th_c), axis=1), 1e-12)
                rp_diag[need] = np.sum(w_r * c_fn(th_c), axis=1)
            w2_plus1[need] = p2_diag[need] / (p_diag[need] * p_diag[need])
            w2_norm[need] = np.maximum(0.0, w2_plus1[need] - 1.0)
            if phi_w_eff > 0.0:
                p_eff[need] = 1.0 / (1.0 / p_diag[need] + phi_w_eff * v_sig[need] * w2_norm[need])
            else:
                p_eff[need] = p_diag[need]
            v0[need] = np.maximum(w2_plus1[need], 1.0 / p_eff[need])
            tagged[need] = (p_eff[need] * max(1.0, s2_v)) > 1.4
            refined_diag[need] = True

        def score_against(
            z_test: np.ndarray,
            z_ref: np.ndarray | None,
            b_ref: tuple[float, np.ndarray, np.ndarray, np.ndarray],
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            base = z_test if z_ref is None else z_ref
            pr_ref = spec.lanczos_apply(base, inv_fn, max_M=M_global, basis=b_ref, n_threads=nt, use_native=use_native)
            if _meta_ctx is not None:
                _pr_for_c = pr_ref if z_ref is None else spec.lanczos_apply(z_test, inv_fn, max_M=M_global, n_threads=nt, use_native=use_native)
                c_c_base = np.asarray(_meta_ctx["R_orig"] @ (_meta_ctx["d_n"] * _pr_for_c), dtype=np.float64).ravel()
            else:
                c_c_base = spec.lanczos_apply(base, c_fn, max_M=M_global, basis=b_ref, n_threads=nt, use_native=use_native)
            z_marg_base = None
            if s_cau > 1e-12:
                rz_off = spec.rmatvec(base) - base
                z_marg_base = np.where(_r2_off_lz > 1e-6, rz_off / np.maximum(_r2_off_lz, 1e-6), 0.0)
            for _ref_pass in range(2):
                pred = base - pr_ref / p_diag
                diff_test = z_test - pred
                inv_pe = 1.0 / p_eff
                v_fl = inv_pe + 0.5 * ar_eff * g_diag_loc * w2_plus1
                s_sum = z_test + pred
                llr_flip = 0.5 * (-np.log(p_eff * v_fl) + p_eff * (diff_test * diff_test) - (s_sum * s_sum) / v_fl)
                v_out = max(36.0, float(np.percentile(z_test * z_test, 99.0)))
                if v_out > 36.0 * (1.0 + 1e-4):
                    llr_out = _llr_sigma_unif(diff_test, p_eff, inv_pe + 36.0, inv_pe + v_out)
                else:
                    pv = p_eff * v_out
                    pr_test = diff_test * p_eff
                    llr_out = 0.5 * (-np.log1p(pv) + (pr_test * pr_test) * v_out / (1.0 + pv))
                if _meta_ctx is not None:
                    c_c = c_c_base
                else:
                    c_c = c_c_base if z_ref is None else (c_c_base + rp_diag * (z_test - z_ref))
                v_c = max(16.0, float(np.max((c_c * c_c) / np.maximum(a_c * a_c, 1e-12))))
                av = a_c * v_c
                llr_cau = 0.5 * (-np.log1p(av) + (c_c * c_c) * v_c / (1.0 + av))
                v1 = v0.copy()
                if s_cau > 1e-12 and z_marg_base is not None:
                    sgn_z = np.where(z_test >= 0.0, 1.0, -1.0)
                    sd_bg = np.sqrt(v_sig)
                    sh_s = np.maximum(0.0, np.maximum(sgn_z * pred, sgn_z * z_marg_base) - sd_bg)
                    sh_s2 = sh_s * sh_s
                    coh = sh_s2 / (sh_s2 + np.maximum(v0, v_sig))
                    v1 = v1 + 2.0 * s_cau * w2_plus1 * coh * np.minimum(sh_s2, z_test * z_test)
                sc_s = 1.0 if _local_mismatch_scale else f_eff
                if sc_s > 1e-12:
                    lp0_b = math.log(max(pi_0, 1e-12)) - math.log(2.0)
                    lpf_b = math.log(max(pi_f, 1e-12))
                    lpo_b = math.log(max(pi_o, 1e-12))
                    cand_m = np.flatnonzero(
                        (diff_test * diff_test > v0)
                        & ((lpo_b + llr_out > lp0_b) | (lpf_b + llr_flip > lp0_b))
                    )
                    if cand_m.size > 0:
                        w2_only = np.maximum(0.0, w2_plus1 - 1.0)
                        base_sq = base * base
                        sand = np.empty(cand_m.size, dtype=np.float64)
                        ej = np.zeros(p, dtype=np.float64)
                        for idx_c, j_c in enumerate(cand_m):
                            ej[j_c] = 1.0
                            p_col = spec.lanczos_apply(ej, inv_fn, max_M=M_global, n_threads=nt, use_native=use_native)
                            ej[j_c] = 0.0
                            w_j = -p_col / p_diag[j_c]
                            w_j[j_c] = 0.0
                            sand[idx_c] = float(np.dot(w_j * w_j, base_sq))
                        v1[cand_m] = v1[cand_m] + sc_s * np.maximum(0.0, sand - w2_only[cand_m])
                llr_mis_p = _llr_sigma_unif(diff_test, p_eff, v0, v1)
                if f_eff > 1e-12:
                    llr_at = _llr_ld_atten(z_test, pred, p_eff, v0)
                    llr_mis = np.logaddexp(
                        math.log(max(1.0 - f_eff, 1e-12)) + llr_mis_p,
                        math.log(min(f_eff, 1.0)) + llr_at,
                    )
                else:
                    llr_mis = llr_mis_p
                if _meta_ctx is not None:
                    _fj = np.maximum(_meta_ctx["d_n"] * _meta_ctx["d_n"], 1e-12)
                    _Lj = np.maximum(0.0, 2.0 - 1.0 / _fj)
                    _vfh = np.maximum(inv_pe, 1.0 - _Lj * _Lj)
                    _llr_fh = 0.5 * (-np.log(p_eff * _vfh) + p_eff * (diff_test * diff_test) - (diff_test * diff_test) / _vfh)
                    llr_mis = np.maximum(llr_mis, _llr_fh)
                    _pim_v = np.minimum(0.5, np.maximum(pi_m, 1.0 - _fj))
                    _pi0_v = np.maximum(1e-6, 1.0 - pi_f - pi_o - pi_c - _pim_v)
                    logits = np.stack(
                        [
                            np.log(np.maximum(_pi0_v, 1e-12)),
                            np.full(p, math.log(pi_f)) + llr_flip,
                            np.full(p, math.log(pi_o)) + llr_out,
                            np.full(p, math.log(pi_c)) + llr_cau,
                            np.log(np.maximum(_pim_v, 1e-12)) + llr_mis,
                        ],
                        axis=1,
                    )
                else:
                    logits = np.stack(
                        [
                            np.full(p, math.log(max(pi_0, 1e-12))),
                            math.log(pi_f) + llr_flip,
                            math.log(pi_o) + llr_out,
                            math.log(pi_c) + llr_cau,
                            math.log(pi_m) + llr_mis,
                        ],
                        axis=1,
                    )
                mx = np.max(logits, axis=1, keepdims=True)
                ex = np.exp(logits - mx)
                probs = ex / np.sum(ex, axis=1, keepdims=True)
                if _ref_pass == 0:
                    cand_ref = np.flatnonzero(((probs[:, 1] + probs[:, 2]) >= 0.05) & tagged & (~refined_diag))
                    if cand_ref.size > 0:
                        _ensure_refined(cand_ref)
                        continue
                cor_odds = np.maximum(logits[:, 1], logits[:, 2]) - np.maximum(np.maximum(logits[:, 0], logits[:, 3]), logits[:, 4])
                return probs[:, 1], probs[:, 2], pred, cor_odds

        z_eff_c = z_vec.copy()
        b_cur = basis_z
        repaired = np.zeros(p, dtype=bool)
        max_repairs = max(1, p // 5)
        for _ in range(max_repairs):
            fp, op_p, pred, cor_odds = score_against(z_eff_c, None, b_cur)
            score = np.where((~repaired) & tagged & ((fp + op_p) >= 0.5), cor_odds, -np.inf)
            best_s = float(np.max(score))
            if not np.isfinite(best_s) or best_s <= 0.0:
                break
            ties = np.where(score >= best_s - 1e-7 * max(1.0, abs(best_s)))[0]
            raw_deltas = np.empty(len(ties), dtype=np.float64)
            if np.any(~refined_diag[ties]):
                _ensure_refined(ties)
                continue
            for ti, j in enumerate(ties):
                target_j = (-z_eff_c[j]) if fp[j] >= op_p[j] else (pred[j] / max(1.0, float(w2_norm[j])))
                raw_deltas[ti] = target_j - z_eff_c[j]
            tie_sub = spec.submatrix(ties, ties) if len(ties) > 1 else None
            for ti, j in enumerate(ties):
                if tie_sub is not None:
                    dj = raw_deltas[ti]
                    opp = math.fsum(
                        abs(float(tie_sub[ti, tk]))
                        for tk in range(len(ties))
                        if tk != ti and tie_sub[ti, tk] * dj * raw_deltas[tk] < 0.0
                    )
                    damp = 1.0 / (1.0 + opp)
                else:
                    damp = 1.0
                z_eff_c[j] += damp * raw_deltas[ti]
                repaired[j] = True
            b_cur = spec.lanczos_basis(z_eff_c, max_M=M_global, n_threads=nt, use_native=use_native)
        fp_out, op_out, _, _ = score_against(z_vec, z_eff_c, b_cur)
        return z_eff_c, np.clip(fp_out, 0.0, 1.0), np.clip(op_out, 0.0, 1.0), b_cur

    def _gauss_ll_lz(b_cpl: tuple[float, np.ndarray, np.ndarray, np.ndarray], z_full: np.ndarray) -> tuple[float, float, float, float]:
        nrm_v, _, th_v, Z_v = b_cpl
        qt = [(th_v, (nrm_v * nrm_v) * (Z_v[0, :] * Z_v[0, :]))]
        s2_m, s_m, t2_m, _ = _fit_noise(qt, allow_tau=True, allow_res=False, apply_tau_lr_shrink=False)
        d_dos = spectral_variance(np.maximum(dos_lam, 0.0), s2_m, s_m, t2_m)
        d_q = spectral_variance(np.maximum(th_v, 0.0), s2_m, s_m, t2_m)
        ll = -0.5 * (float(np.dot(dos_w, np.log(d_dos))) + float(np.dot(qt[0][1], 1.0 / d_q)))
        if has_iso:
            d_iso = spectral_variance_scalar(1.0, s2_m, s_m, t2_m)
            z_iso = z_full[iso_snp]
            ll += -0.5 * (float(z_iso.size) * math.log(d_iso) + float(np.dot(z_iso, z_iso)) / d_iso)
        return ll, s2_m, s_m, t2_m

    # Step 1: Bayesian corruption cleaning (2-pass sequential repair + exact-Jacobian BF)
    b_raw = spec.lanczos_basis(z, max_M=M_global, n_threads=nt, use_native=use_native)
    b_raw_cpl = b_raw if not has_iso else spec.lanczos_basis(_z_cpl(z), max_M=M_global, n_threads=nt, use_native=use_native)
    s2_0 = _robust_s2_coord(z)
    sr_0 = _est_s_loo(z, b_raw, s2_0)
    smis_lz0 = _spectral_mis_lz(z)
    z_c1, fp1, op1, b_c1 = _corruption_estep_lz(z, b_raw, s2_0, sr_0, smis_lz0)
    cands = [(z_c1, fp1, op1, b_c1, sr_0, s2_0)]
    if float(np.max(np.abs(z_c1 - z))) > 1e-8:
        b_c1_cpl = b_c1 if not has_iso else spec.lanczos_basis(_z_cpl(z_c1), max_M=M_global, n_threads=nt, use_native=use_native)
        s2_1 = _robust_s2_coord(z_c1)
        sr_1 = _est_s_loo(z_c1, b_c1, s2_1)
        smis_lz1 = _spectral_mis_lz(z_c1)
        z_c2, _, _, b_c2 = _corruption_estep_lz(z_c1, b_c1, s2_1, sr_1, smis_lz1)
        s_eff2 = max(sr_1, 2e-3)
        ar_1, fpure_1, pur_1 = smis_lz1
        sr_ex2 = max(0.0, s_eff2 - 2e-3)
        wc2 = sr_ex2 / (sr_ex2 + 2e-3)
        f_eff2 = 0.0 if _local_mismatch_scale else (fpure_1 * wc2)
        ar_eff2 = 0.0 if _local_mismatch_scale else (ar_1 * pur_1 * wc2)
        s_cau2 = 0.0 if _local_mismatch_scale else max(f_eff2, sr_ex2 * pur_1)
        d_fn2 = lambda l: spectral_variance(np.maximum(l, 0.0), s2_1, s_eff2, 0.0)
        inv_fn2 = lambda l: 1.0 / d_fn2(l)
        a_fn2 = lambda l: (np.maximum(l, 0.0) ** 2) * inv_fn2(l)
        c_fn2 = lambda l: np.maximum(l, 0.0) * inv_fn2(l)
        pd2 = np.maximum(spec.lanczos_diag(inv_fn2), 1e-12)
        p2d2 = np.maximum(spec.lanczos_diag(lambda l: inv_fn2(l) ** 2), pd2 * pd2)
        g_diag2 = _g_diag_lz.copy()
        if _meta_ctx is not None:
            _dn_m2 = _meta_ctx["d_n"]
            _need_m2 = _meta_ctx["need_idx"]
            ac2 = (_dn_m2 * _dn_m2) * spec.lanczos_diag(a_fn2)
            if _need_m2.size > 0:
                ac2[_need_m2] = _meta_ctx["h_norm2"] * np.sum(_meta_ctx["h_w"] * inv_fn2(_meta_ctx["h_th"]), axis=1)
            ac2 = np.maximum(ac2, 1e-12)
            rpd2 = _dn_m2 * pd2
        else:
            ac2 = np.maximum(spec.lanczos_diag(a_fn2), 1e-12)
            rpd2 = spec.lanczos_diag(c_fn2)
        v_sig2 = np.maximum(spec.lanczos_diag(d_fn2), 1.0)
        pr_ref2 = spec.lanczos_apply(z_c2, inv_fn2, max_M=M_global, basis=b_c2, n_threads=nt, use_native=use_native)
        cand_ref2 = np.flatnonzero((np.abs(z_c2 - z) > 1e-8) | ((pr_ref2 * pr_ref2) / pd2 > 25.0))
        if cand_ref2.size > 0:
            th_r2, w_r2 = _refine_local_quad_exact(cand_ref2, max_m_ref=48)
            th_c2 = np.maximum(th_r2, 0.0)
            pd2[cand_ref2] = np.maximum(np.sum(w_r2 * inv_fn2(th_c2), axis=1), 1e-12)
            p2d2[cand_ref2] = np.maximum(np.sum(w_r2 * (inv_fn2(th_c2) ** 2), axis=1), pd2[cand_ref2] * pd2[cand_ref2])
            g_diag2[cand_ref2] = np.maximum(np.sum(w_r2 * _g_fn_lz(th_c2), axis=1), 0.0)
            if _meta_ctx is not None:
                _dn_r2 = _meta_ctx["d_n"]
                _no_hi2 = _meta_ctx["need_pos"][cand_ref2] < 0
                if np.any(_no_hi2):
                    _n02 = cand_ref2[_no_hi2]
                    ac2[_n02] = np.maximum((_dn_r2[_n02] * _dn_r2[_n02]) * np.sum(w_r2[_no_hi2] * a_fn2(th_c2[_no_hi2]), axis=1), 1e-12)
                rpd2[cand_ref2] = _dn_r2[cand_ref2] * pd2[cand_ref2]
            else:
                ac2[cand_ref2] = np.maximum(np.sum(w_r2 * a_fn2(th_c2), axis=1), 1e-12)
                rpd2[cand_ref2] = np.sum(w_r2 * c_fn2(th_c2), axis=1)
        w2p2 = p2d2 / (pd2 * pd2)
        w2n2 = np.maximum(0.0, w2p2 - 1.0)
        if pur_1 * wc2 > 1e-12:
            phi2 = _estimate_w2_mismatch_phi(pr_ref2 / pd2, pd2, v_sig2, w2n2) * (pur_1 * wc2)
            pe2 = 1.0 / (1.0 / pd2 + phi2 * v_sig2 * w2n2)
        else:
            pe2 = pd2
        inv_pe2 = 1.0 / pe2
        v0_2 = np.maximum(w2p2, inv_pe2)
        s_est2 = float(s_eff2) if _local_mismatch_scale else (float(spectral_variance_scalar(max(0.0, spec.lam_min_raw), s2_1, s_eff2, 0.0)) / max(1.0, float(np.median(v_sig2))))
        pi_c2 = min(0.02, 2.0 / p)
        pi_m2 = min(0.5, max(0.002, s_est2))
        pi_02 = max(1e-6, 1.0 - 0.004 - pi_c2 - pi_m2)
        pred2 = z_c2 - pr_ref2 / pd2
        diff2 = z - pred2
        v_out2 = max(36.0, float(np.percentile(z * z, 99.0)))
        v_fl2 = inv_pe2 + 0.5 * ar_eff2 * g_diag2 * w2p2
        s_sum2 = z + pred2
        llr_f2 = 0.5 * (-np.log(pe2 * v_fl2) + pe2 * (diff2 * diff2) - (s_sum2 * s_sum2) / v_fl2)
        if v_out2 > 36.0 * (1.0 + 1e-4):
            llr_o2 = _llr_sigma_unif(diff2, pe2, inv_pe2 + 36.0, inv_pe2 + v_out2)
        else:
            pv2 = pe2 * v_out2
            llr_o2 = 0.5 * (-np.log1p(pv2) + ((diff2 * pe2) ** 2) * v_out2 / (1.0 + pv2))
        if _meta_ctx is not None:
            _pr_z2 = spec.lanczos_apply(z, inv_fn2, max_M=M_global, n_threads=nt, use_native=use_native)
            cc2 = np.asarray(_meta_ctx["R_orig"] @ (_meta_ctx["d_n"] * _pr_z2), dtype=np.float64).ravel()
        else:
            cc2 = spec.lanczos_apply(z_c2, c_fn2, max_M=M_global, basis=b_c2, n_threads=nt, use_native=use_native) + rpd2 * (z - z_c2)
        vc2 = max(16.0, float(np.max((cc2 * cc2) / np.maximum(ac2 * ac2, 1e-12))))
        av2 = ac2 * vc2
        llr_c2 = 0.5 * (-np.log1p(av2) + (cc2 * cc2) * vc2 / (1.0 + av2))
        v1_2 = v0_2.copy()
        if s_cau2 > 1e-12:
            rz_off2 = spec.rmatvec(z_c2) - z_c2
            z_marg2 = np.where(_r2_off_lz > 1e-6, rz_off2 / np.maximum(_r2_off_lz, 1e-6), 0.0)
            sgn_z2 = np.where(z >= 0.0, 1.0, -1.0)
            sd_bg2 = np.sqrt(v_sig2)
            sh_s2_v = np.maximum(0.0, np.maximum(sgn_z2 * pred2, sgn_z2 * z_marg2) - sd_bg2)
            sh_sq2 = sh_s2_v * sh_s2_v
            coh2 = sh_sq2 / (sh_sq2 + np.maximum(v0_2, v_sig2))
            v1_2 = v1_2 + 2.0 * s_cau2 * w2p2 * coh2 * np.minimum(sh_sq2, z * z)
        sc_s2 = 1.0 if _local_mismatch_scale else f_eff2
        if sc_s2 > 1e-12:
            lp0_2 = math.log(max(pi_02, 1e-12)) - math.log(2.0)
            lpf_2 = math.log(0.002)
            lpo_2 = math.log(0.002)
            cand2 = np.flatnonzero((diff2 * diff2 > v0_2) & ((lpo_2 + llr_o2 > lp0_2) | (lpf_2 + llr_f2 > lp0_2)))
            if cand2.size > 0:
                zc2_sq = z_c2 * z_c2
                sand2 = np.empty(cand2.size, dtype=np.float64)
                ej2 = np.zeros(p, dtype=np.float64)
                for idx_c, j_c in enumerate(cand2):
                    ej2[j_c] = 1.0
                    p_col2 = spec.lanczos_apply(ej2, inv_fn2, max_M=M_global, n_threads=nt, use_native=use_native)
                    ej2[j_c] = 0.0
                    w_j2 = -p_col2 / pd2[j_c]
                    w_j2[j_c] = 0.0
                    sand2[idx_c] = float(np.dot(w_j2 * w_j2, zc2_sq))
                v1_2[cand2] = v1_2[cand2] + sc_s2 * np.maximum(0.0, sand2 - w2n2[cand2])
        llr_m2_p = _llr_sigma_unif(diff2, pe2, v0_2, v1_2)
        if f_eff2 > 1e-12:
            llr_at2 = _llr_ld_atten(z, pred2, pe2, v0_2)
            llr_m2 = np.logaddexp(
                math.log(max(1.0 - f_eff2, 1e-12)) + llr_m2_p,
                math.log(min(f_eff2, 1.0)) + llr_at2,
            )
        else:
            llr_m2 = llr_m2_p
        if _meta_ctx is not None:
            _fj2 = np.maximum(_meta_ctx["d_n"] * _meta_ctx["d_n"], 1e-12)
            _Lj2 = np.maximum(0.0, 2.0 - 1.0 / _fj2)
            _vfh2 = np.maximum(inv_pe2, 1.0 - _Lj2 * _Lj2)
            _llr_fh2 = 0.5 * (-np.log(pe2 * _vfh2) + pe2 * (diff2 * diff2) - (diff2 * diff2) / _vfh2)
            llr_m2 = np.maximum(llr_m2, _llr_fh2)
            _pim2_v = np.minimum(0.5, np.maximum(pi_m2, 1.0 - _fj2))
            _pi02_v = np.maximum(1e-6, 1.0 - 0.004 - pi_c2 - _pim2_v)
            lg2 = np.stack([
                np.log(np.maximum(_pi02_v, 1e-12)),
                np.full(p, math.log(0.002)) + llr_f2,
                np.full(p, math.log(0.002)) + llr_o2,
                np.full(p, math.log(pi_c2)) + llr_c2,
                np.log(np.maximum(_pim2_v, 1e-12)) + llr_m2,
            ], axis=1)
        else:
            lg2 = np.stack([
                np.full(p, math.log(max(pi_02, 1e-12))),
                math.log(0.002) + llr_f2,
                math.log(0.002) + llr_o2,
                math.log(pi_c2) + llr_c2,
                math.log(pi_m2) + llr_m2,
            ], axis=1)
        ex2 = np.exp(lg2 - np.max(lg2, axis=1, keepdims=True))
        pr2 = ex2 / np.sum(ex2, axis=1, keepdims=True)
        cands.append((z_c2, np.clip(pr2[:, 1], 0.0, 1.0), np.clip(pr2[:, 2], 0.0, 1.0), b_c2, sr_1, s2_1))

    best_bf = -np.inf
    best_tuple = (z_c1, fp1, op1, sr_0, s2_0)
    v_out_all = max(36.0, float(np.percentile(z * z, 99.0)))
    ll0_cache: float | None = None
    for z_c, fp, op_p, b_c, sr, s2_c in cands:
        is_f = fp > 0.5
        is_o = (op_p > 0.5) & (~is_f)
        kf = int(np.sum(is_f))
        ko = int(np.sum(is_o))
        if kf + ko == 0:
            bf = 0.0
        else:
            if ll0_cache is None:
                ll0_cache, _, _, _ = _gauss_ll_lz(b_raw_cpl, z)
            b_c_cpl = b_c if not has_iso else spec.lanczos_basis(_z_cpl(z_c), max_M=M_global, n_threads=nt, use_native=use_native)
            ll1, s2_m1, s_m1, t2_m1 = _gauss_ll_lz(b_c_cpl, z_c)
            jac = 0.0
            if ko > 0:
                s_em1 = max(s_m1, 2e-3)
                pd1 = np.maximum(spec.lanczos_diag(lambda l: 1.0 / spectral_variance(np.maximum(l, 0.0), s2_m1, s_em1, t2_m1)), 1e-12)
                diff_o = z[is_o] - z_c[is_o]
                jac = float(np.sum(0.5 * np.log1p(pd1[is_o] * v_out_all) + 0.5 * (diff_o * diff_o) / (v_out_all + 1.0 / pd1[is_o])))
            pen = (kf + ko) * (math.log(max(2, p)) + math.log(500.0)) + jac
            bf = float(ll1 - ll0_cache - pen)
        if bf > best_bf:
            best_bf = bf
            best_tuple = (z_c, fp, op_p, sr, s2_c)

    z_cand, flip_prob, outlier_prob, s_rob, s2_rob = best_tuple
    if best_bf == 0.0 and int(np.sum((flip_prob > 0.5) | (outlier_prob > 0.5))) == 0:
        z_eff = z.copy()
        log_bf_rep = 0.0
    else:
        w_rep = sigmoid(best_bf)
        z_eff = (1.0 - w_rep) * z + w_rep * z_cand
        flip_prob = flip_prob * w_rep
        outlier_prob = outlier_prob * w_rep
        log_bf_rep = best_bf

    if _clean_only:
        return z_eff

    # Step 2: Initial noise + IBSS engine
    z_eff_rob = _robust_z_t3(z_eff)
    b_eff_cpl = spec.lanczos_basis(_z_cpl(z_eff_rob), max_M=M_global, n_threads=nt, use_native=use_native)
    q_eff0 = [(b_eff_cpl[2], (b_eff_cpl[0] * b_eff_cpl[0]) * (b_eff_cpl[3][0, :] * b_eff_cpl[3][0, :]))]
    s2_init, s_init, _, ar_init = _fit_noise(q_eff0, allow_tau=False, allow_res=True, apply_tau_lr_shrink=False)
    t2_init = 0.0
    max_components = max(1, min(p, int(math.ceil(m_eff_use * 2.0))))

    ld_clean = _clean_lam(dos_lam)
    mean_l2 = (float(np.dot(dos_w, ld_clean * ld_clean)) + float(lz["n_iso"])) / float(max(1, p))
    mean_g = (float(np.dot(dos_w, (4.0 * ld_clean) / ((1.0 + ld_clean) * (1.0 + ld_clean)))) + float(lz["n_iso"])) / float(max(1, p))

    def _make_ops(s2_v: float, sm_v: float, t2_v: float, ar_v: float):
        if _meta_ctx is not None:
            c0 = 0.0
            def lh_fn(l: np.ndarray) -> np.ndarray:
                return _clean_lam(l)
            def d_fn(l: np.ndarray) -> np.ndarray:
                return spectral_variance(_clean_lam(l), s2_v, sm_v, t2_v, a_res=ar_v)
            def c_fn(l: np.ndarray) -> np.ndarray:
                return 1.0 / d_fn(l)
            def a_fn(l: np.ndarray) -> np.ndarray:
                lc_ = _clean_lam(l)
                return (lc_ * lc_) / d_fn(l)
            _dn_op = _meta_ctx["d_n"]
            _need_op = _meta_ctx["need_idx"]
            av = (_dn_op * _dn_op) * spec.lanczos_diag(a_fn)
            if _need_op.size > 0:
                av[_need_op] = _meta_ctx["h_norm2"] * np.sum(_meta_ctx["h_w"] / d_fn(_meta_ctx["h_th"]), axis=1)
            av = np.maximum(av, 1e-12)
            iso_dv_add = 0.0
            if has_iso:
                z_c = _z_cpl(z_eff)
                sig_cpl = max(0.0, float(np.dot(z_c, z_c)) / float(max(1, n_cpl)) - 1.0)
                if sig_cpl > 0.0 and (sm_v > 0.0 or ar_v > 0.0):
                    pos_d = ld_clean > 0.0
                    if np.any(pos_d):
                        dv_d = d_fn(ld_clean[pos_d])
                        mis_num = s2_v * sm_v + (ar_v * (4.0 * ld_clean[pos_d]) / ((1.0 + ld_clean[pos_d]) ** 2) if ar_v != 0.0 else 0.0)
                        w_mis = float(np.dot(dos_w[pos_d], np.clip(mis_num / dv_d, 0.0, 1.0))) / max(1e-12, float(np.sum(dos_w[pos_d])))
                        iso_dv_add = w_mis * sig_cpl
                d_iso = spectral_variance_scalar(1.0, s2_v, sm_v, t2_v, a_res=ar_v) + iso_dv_add
                av[iso_snp] = (_dn_op[iso_snp] * _dn_op[iso_snp]) / max(d_iso, 1e-12)
            return c0, lh_fn, d_fn, c_fn, av, iso_dv_add

        if sm_v > 0.0 and float(np.sum(ld_clean > 0.0)) > 0:
            a0_v = s2_v * sm_v
            a1_v = max(s2_v * (1.0 - sm_v), 1e-12)
            c0 = a0_v / max(a0_v + a1_v + ar_v * mean_g + t2_v * mean_l2, 1e-12)
        else:
            c0 = 0.0

        def lh_fn(l: np.ndarray) -> np.ndarray:
            lc = _clean_lam(l)
            return (lc + c0 / (1.0 + lc)) if c0 > 0.0 else lc

        def d_fn(l: np.ndarray) -> np.ndarray:
            return spectral_variance(_clean_lam(l), s2_v, sm_v, t2_v, a_res=ar_v)

        def c_fn(l: np.ndarray) -> np.ndarray:
            return lh_fn(l) / d_fn(l)

        def a_fn(l: np.ndarray) -> np.ndarray:
            lh = lh_fn(l)
            return (lh * lh) / d_fn(l)

        av = np.maximum(spec.lanczos_diag(a_fn), 1e-12)
        iso_dv_add = 0.0
        if has_iso:
            z_c = _z_cpl(z_eff)
            sig_cpl = max(0.0, float(np.dot(z_c, z_c)) / float(max(1, n_cpl)) - 1.0)
            if sig_cpl > 0.0 and (sm_v > 0.0 or ar_v > 0.0):
                pos_d = ld_clean > 0.0
                if np.any(pos_d):
                    dv_d = d_fn(ld_clean[pos_d])
                    mis_num = s2_v * sm_v + (ar_v * (4.0 * ld_clean[pos_d]) / ((1.0 + ld_clean[pos_d]) ** 2) if ar_v != 0.0 else 0.0)
                    w_mis = float(np.dot(dos_w[pos_d], np.clip(mis_num / dv_d, 0.0, 1.0))) / max(1e-12, float(np.sum(dos_w[pos_d])))
                    iso_dv_add = w_mis * sig_cpl
            d_iso = spectral_variance_scalar(1.0, s2_v, sm_v, t2_v, a_res=ar_v) + iso_dv_add
            av[iso_snp] = 1.0 / max(d_iso, 1e-12)
        return c0, lh_fn, d_fn, c_fn, av, iso_dv_add

    def _apply_reff(alpha: np.ndarray, mu: np.ndarray, c0: float, lh_fn: Any) -> np.ndarray:
        nz = np.flatnonzero(alpha > 1e-12)
        if nz.size == 0:
            return np.zeros(p, dtype=np.float64)
        if _meta_ctx is not None:
            b_v = np.zeros(p, dtype=np.float64)
            b_v[nz] = alpha[nz] * mu[nz]
            return _meta_ctx["d_n"] * np.asarray(_meta_ctx["R_orig"] @ b_v, dtype=np.float64).ravel()
        if c0 == 0.0:
            if nz.size <= 8:
                return spec.columns(nz) @ (alpha[nz] * mu[nz])
            b_v = np.zeros(p, dtype=np.float64)
            b_v[nz] = alpha[nz] * mu[nz]
            return spec.rmatvec(b_v)
        b_v = np.zeros(p, dtype=np.float64)
        b_v[nz] = alpha[nz] * mu[nz]
        out = spec.lanczos_apply(b_v, lh_fn, max_M=24, n_threads=nt, use_native=use_native)
        if has_iso:
            out[iso_snp] = b_v[iso_snp]
        return out

    def _compute_c(r_cur: np.ndarray, s2_v: float, sm_v: float, t2_v: float, ar_v: float, c_fn: Any, iso_dv_add: float) -> np.ndarray:
        if _meta_ctx is not None:
            inv_r = spec.lanczos_apply(r_cur, c_fn, max_M=M_global, n_threads=nt, use_native=use_native)
            if has_iso:
                d_iso = spectral_variance_scalar(1.0, s2_v, sm_v, t2_v, a_res=ar_v) + iso_dv_add
                inv_r[iso_snp] = r_cur[iso_snp] / max(d_iso, 1e-12)
            return np.asarray(_meta_ctx["R_orig"] @ (_meta_ctx["d_n"] * inv_r), dtype=np.float64).ravel()
        if sm_v == 0.0 and t2_v == 0.0 and ar_v == 0.0 and spec.lam_min_raw > tol_lam_loc:
            return r_cur / max(s2_v, 1e-12)
        out = spec.lanczos_apply(r_cur, c_fn, max_M=M_global, n_threads=nt, use_native=use_native)
        if has_iso:
            d_iso = spectral_variance_scalar(1.0, s2_v, sm_v, t2_v, a_res=ar_v) + iso_dv_add
            out[iso_snp] = r_cur[iso_snp] / max(d_iso, 1e-12)
        return out

    def _expected_q_terms(
        alphas_l: list[np.ndarray],
        mus_l: list[np.ndarray],
        mu2s_l: list[np.ndarray],
        c0: float,
        lh_fn: Any,
        q_active: list[float] | None = None,
    ) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray, float]:
        r_cur = z_eff.copy()
        terms: list[tuple[np.ndarray, np.ndarray]] = []
        iso_q_var = 0.0
        for idx_c, (al, mu, mu2) in enumerate(zip(alphas_l, mus_l, mu2s_l)):
            ql = 1.0 if q_active is None else float(q_active[idx_c])
            if ql <= 0.0:
                continue
            nz = np.flatnonzero(al > 1e-12)
            if nz.size == 0:
                continue
            r_cur -= ql * _apply_reff(al, mu, c0, lh_fn)
            if has_iso:
                nz_iso = nz[iso_snp[nz]]
                if nz_iso.size > 0:
                    aq_i = ql * al[nz_iso]
                    iso_q_var += float(np.sum(np.maximum(0.0, aq_i * mu2[nz_iso] - (aq_i * mu[nz_iso]) ** 2)))
                nz_c = nz[~iso_snp[nz]]
            else:
                nz_c = nz
            if nz_c.size > 0:
                w_j = ql * al[nz_c] * mu2[nz_c]
                if _meta_ctx is not None:
                    _dn_q = _meta_ctx["d_n"]
                    _npos = _meta_ctx["need_pos"][nz_c]
                    _in_need = _npos >= 0
                    th_parts = []
                    q_parts = []
                    if np.any(~_in_need):
                        _nz0 = nz_c[~_in_need]
                        _w0 = w_j[~_in_need] * (_dn_q[_nz0] * _dn_q[_nz0])
                        _th0 = loc_th[_nz0]
                        th_parts.append(_th0.ravel())
                        q_parts.append((loc_w[_nz0] * (_clean_lam(_th0) ** 2) * _w0[:, None]).ravel())
                    if np.any(_in_need):
                        _p1 = _npos[_in_need]
                        _w1 = w_j[_in_need] * _meta_ctx["h_norm2"][_p1]
                        th_parts.append(_meta_ctx["h_th"][_p1].ravel())
                        q_parts.append((_meta_ctx["h_w"][_p1] * _w1[:, None]).ravel())
                    th_var_flat = np.concatenate(th_parts)
                    q_var_flat = np.concatenate(q_parts)
                    if th_var_flat.size > 256:
                        th_c_v, q_c_v = _stieltjes_compress(th_var_flat, q_var_flat, B=48)
                        terms.append((th_c_v, q_c_v))
                    else:
                        terms.append((th_var_flat, q_var_flat))
                    hb_v = _z_cpl(ql * _apply_reff(al, mu, 0.0, lh_fn))
                    nrm_b, _, th_b, Z_b = spec.lanczos_basis(hb_v, max_M=48, n_threads=nt, use_native=use_native)
                    if nrm_b > 1e-30:
                        terms.append((th_b, -(nrm_b * nrm_b) * (Z_b[0, :] * Z_b[0, :])))
                else:
                    th_nz = loc_th[nz_c]
                    lh2_nz = lh_fn(th_nz) ** 2
                    q_var_flat = (loc_w[nz_c] * lh2_nz * w_j[:, None]).ravel()
                    th_var_flat = th_nz.ravel()
                    if th_var_flat.size > 256:
                        th_c_v, q_c_v = _stieltjes_compress(th_var_flat, q_var_flat, B=48)
                        terms.append((th_c_v, q_c_v))
                    else:
                        terms.append((th_var_flat, q_var_flat))
                    b_v = np.zeros(p, dtype=np.float64)
                    b_v[nz_c] = ql * al[nz_c] * mu[nz_c]
                    nrm_b, _, th_b, Z_b = spec.lanczos_basis(b_v, max_M=48, n_threads=nt, use_native=use_native)
                    if nrm_b > 1e-30:
                        terms.append((th_b, -(nrm_b * nrm_b) * (Z_b[0, :] * Z_b[0, :]) * (lh_fn(th_b) ** 2)))
        r_cpl = _z_cpl(r_cur)
        nrm_r, _, th_r, Z_r = spec.lanczos_basis(r_cpl, max_M=M_global, n_threads=nt, use_native=use_native)
        terms.insert(0, (th_r, (nrm_r * nrm_r) * (Z_r[0, :] * Z_r[0, :])))
        iso_q_tot = (float(np.dot(r_cur[iso_snp], r_cur[iso_snp])) + iso_q_var) if has_iso else 0.0
        return terms, r_cur, iso_q_tot

    def _compute_elbo_lz(
        terms: list[tuple[np.ndarray, np.ndarray]],
        iso_q_tot: float,
        s2_v: float,
        sm_v: float,
        t2_v: float,
        ar_v: float,
        iso_dv_add: float,
        neg_kls_l: list[float],
        vs_l: list[float],
        lbfs_l: list[float],
    ) -> float:
        d_dos = spectral_variance(ld_clean, s2_v, sm_v, t2_v, a_res=ar_v)
        ell = -0.5 * float(np.dot(dos_w, np.log(d_dos)))
        for th_t, Q_t in terms:
            d_t = spectral_variance(_clean_lam(th_t), s2_v, sm_v, t2_v, a_res=ar_v)
            ell += -0.5 * float(np.dot(Q_t, 1.0 / d_t))
        if has_iso:
            d_iso = max(spectral_variance_scalar(1.0, s2_v, sm_v, t2_v, a_res=ar_v) + iso_dv_add, 1e-12)
            ell += -0.5 * (float(lz["n_iso"]) * math.log(d_iso) + iso_q_tot / d_iso)
        comp_kl = 0.0
        for nkl, vl, lm in zip(neg_kls_l, vs_l, lbfs_l):
            if vl > 0.0:
                ql, neg_kl_bern = _neg_kl_bern_from_logit(float(lm), log_prior_odds)
                comp_kl += ql * float(nkl) + neg_kl_bern
        return ell + comp_kl

    def _run_ibss_lz(
        lp_init_cur: np.ndarray,
        s2_in: float,
        sm_in: float,
        t2_in: float,
        ar_in: float,
        max_phase1: int | None = None,
        max_phase2: int = 60,
        lock_noise_p1: bool = False,
        lock_noise_p2: bool = False,
    ) -> dict[str, Any]:
        s2_v, sm_v, t2_v, ar_v = float(s2_in), float(sm_in), float(t2_in), float(ar_in)
        c0, lh_fn, _, c_fn, a_vec, iso_add = _make_ops(s2_v, sm_v, t2_v, ar_v)
        r_vec = z_eff.copy()
        alphas_l: list[np.ndarray] = []
        mus_l: list[np.ndarray] = []
        mu2s_l: list[np.ndarray] = []
        rbs_l: list[np.ndarray] = []
        lbf_vars_l: list[np.ndarray] = []
        lbfs_l: list[float] = []
        vs_l: list[float] = []
        neg_kls_l: list[float] = []
        n_iter = 0
        converged = False

        def _rebuild_rbs() -> np.ndarray:
            r_new = z_eff.copy()
            for idx_rb in range(len(alphas_l)):
                rb_v = _apply_reff(alphas_l[idx_rb], mus_l[idx_rb], c0, lh_fn)
                rbs_l[idx_rb] = rb_v
                r_new -= rb_v
            return r_new

        p1_cap = max_components if max_phase1 is None else min(max_components, max_phase1)
        for _ in range(p1_cap):
            c_new = _compute_c(r_vec, s2_v, sm_v, t2_v, ar_v, c_fn, iso_add)
            al, mu, mu2, lv, lm, vl = _ser_step(a_vec, c_new, lp_init_cur, use_native=use_native_ser, n_threads=nt)
            if vl <= 0.0 or lm <= lbf_enter:
                break
            rb_new = _apply_reff(al, mu, c0, lh_fn)
            alphas_l.append(al)
            mus_l.append(mu)
            mu2s_l.append(mu2)
            rbs_l.append(rb_new)
            lbf_vars_l.append(lv)
            lbfs_l.append(lm)
            vs_l.append(vl)
            neg_kls_l.append(_ser_neg_kl_exact(al, mu, mu2, vl, lp, a_used=a_vec))
            r_vec = r_vec - rb_new

            if len(alphas_l) <= 6 or (len(alphas_l) % 2 == 0):
                for l_idx in range(len(alphas_l)):
                    r_l = r_vec + rbs_l[l_idx]
                    c_l = _compute_c(r_l, s2_v, sm_v, t2_v, ar_v, c_fn, iso_add)
                    al_n, mu_n, mu2_n, lv_n, lm_n, vl_n = _ser_step(a_vec, c_l, lp_init_cur, use_native=use_native_ser, n_threads=nt)
                    rb_n = _apply_reff(al_n, mu_n, c0, lh_fn)
                    alphas_l[l_idx], mus_l[l_idx], mu2s_l[l_idx], rbs_l[l_idx] = al_n, mu_n, mu2_n, rb_n
                    lbf_vars_l[l_idx], lbfs_l[l_idx], vs_l[l_idx] = lv_n, lm_n, vl_n
                    neg_kls_l[l_idx] = _ser_neg_kl_exact(al_n, mu_n, mu2_n, vl_n, lp, a_used=a_vec)
                    r_vec = r_l - rb_n
            n_iter += 1
            if not lock_noise_p1:
                _, r_vec, _ = _expected_q_terms(alphas_l, mus_l, mu2s_l, c0, lh_fn)
                r_rob = _robust_z_t3(r_vec)
                b_rrob = spec.lanczos_basis(_z_cpl(r_rob), max_M=M_global, n_threads=nt, use_native=use_native)
                t_rrob = [(b_rrob[2], (b_rrob[0] * b_rrob[0]) * (b_rrob[3][0, :] * b_rrob[3][0, :]))]
                s2_v, sm_v, _, ar_v = _fit_noise(t_rrob, allow_tau=False, allow_res=True, apply_tau_lr_shrink=False)
                t2_v = 0.0
                c0_prev = c0
                c0, lh_fn, _, c_fn, a_vec, iso_add = _make_ops(s2_v, sm_v, t2_v, ar_v)
                if c0 != c0_prev:
                    r_vec = _rebuild_rbs()

        for _ in range(max_phase2):
            n_iter += 1
            max_diff = 0.0
            for l_idx in range(len(alphas_l)):
                r_l = r_vec + rbs_l[l_idx]
                c_l = _compute_c(r_l, s2_v, sm_v, t2_v, ar_v, c_fn, iso_add)
                al_n, mu_n, mu2_n, lv_n, lm_n, vl_n = _ser_step(a_vec, c_l, lp, use_native=use_native_ser, n_threads=nt)
                diff = float(np.max(np.abs(al_n - alphas_l[l_idx])))
                if diff > max_diff:
                    max_diff = diff
                rb_n = _apply_reff(al_n, mu_n, c0, lh_fn)
                alphas_l[l_idx], mus_l[l_idx], mu2s_l[l_idx], rbs_l[l_idx] = al_n, mu_n, mu2_n, rb_n
                lbf_vars_l[l_idx], lbfs_l[l_idx], vs_l[l_idx] = lv_n, lm_n, vl_n
                neg_kls_l[l_idx] = _ser_neg_kl_exact(al_n, mu_n, mu2_n, vl_n, lp, a_used=a_vec)
                r_vec = r_l - rb_n

            keep = [i for i, vl in enumerate(vs_l) if vl > 0.0 and lbfs_l[i] > 1e-6]
            if len(keep) < len(alphas_l):
                alphas_l = [alphas_l[i] for i in keep]
                mus_l = [mus_l[i] for i in keep]
                mu2s_l = [mu2s_l[i] for i in keep]
                rbs_l = [rbs_l[i] for i in keep]
                lbf_vars_l = [lbf_vars_l[i] for i in keep]
                lbfs_l = [lbfs_l[i] for i in keep]
                vs_l = [vs_l[i] for i in keep]
                neg_kls_l = [neg_kls_l[i] for i in keep]
                r_vec = z_eff.copy()
                for rb_v in rbs_l:
                    r_vec -= rb_v
                max_diff = max(max_diff, 1e-2)

            if not lock_noise_p2:
                terms, r_vec, _ = _expected_q_terms(alphas_l, mus_l, mu2s_l, c0, lh_fn)
                s2_n, sm_n, t2_n, ar_n = _fit_noise(terms, allow_tau=True, allow_res=True, apply_tau_lr_shrink=True)
                noise_diff = (
                    abs(s2_n - s2_v) / max(1.0, s2_v)
                    + abs(sm_n - sm_v)
                    + abs(t2_n - t2_v) / max(1.0, t2_v)
                    + abs(ar_n - ar_v) / max(1.0, ar_v)
                )
                c0_prev = c0
                s2_v, sm_v, t2_v, ar_v = s2_n, sm_n, t2_n, ar_n
                c0, lh_fn, _, c_fn, a_vec, iso_add = _make_ops(s2_v, sm_v, t2_v, ar_v)
                if c0 != c0_prev:
                    r_vec = _rebuild_rbs()
            else:
                noise_diff = 0.0

            if max_diff < (1e-4 if lock_noise_p2 else 1e-5) and noise_diff < 1e-5:
                if len(alphas_l) < max_components:
                    c_new = _compute_c(r_vec, s2_v, sm_v, t2_v, ar_v, c_fn, iso_add)
                    al, mu, mu2, lv, lm, vl = _ser_step(a_vec, c_new, lp, use_native=use_native_ser, n_threads=nt)
                    if vl > 0.0 and lm > log_prior_odds:
                        rb_new = _apply_reff(al, mu, c0, lh_fn)
                        alphas_l.append(al)
                        mus_l.append(mu)
                        mu2s_l.append(mu2)
                        rbs_l.append(rb_new)
                        lbf_vars_l.append(lv)
                        lbfs_l.append(lm)
                        vs_l.append(vl)
                        neg_kls_l.append(_ser_neg_kl_exact(al, mu, mu2, vl, lp, a_used=a_vec))
                        r_vec = r_vec - rb_new
                        continue
                converged = True
                break

        q_act_f = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(vs_l, lbfs_l)]
        terms_f, _, iso_qf = _expected_q_terms(alphas_l, mus_l, mu2s_l, c0, lh_fn, q_active=q_act_f)
        elbo_v = _compute_elbo_lz(terms_f, iso_qf, s2_v, sm_v, t2_v, ar_v, iso_add, neg_kls_l, vs_l, lbfs_l)
        return {
            "alphas": alphas_l,
            "mus": mus_l,
            "mu2s": mu2s_l,
            "lbf_vars": lbf_vars_l,
            "lbfs": lbfs_l,
            "vs": vs_l,
            "sigma2": s2_v,
            "s_mis": sm_v,
            "tau2": t2_v,
            "a_res": ar_v,
            "elbo": elbo_v,
            "converged": converged,
            "n_iter": n_iter,
        }

    best = _run_ibss_lz(lp, s2_init, s_init, t2_init, ar_init)
    total_iter = best["n_iter"]
    n_refines = 0

    for _rround in range(2):
        qa_cur = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(best["vs"], best["lbfs"])]
        css_cur = _extract_credible_sets(_R_cs_lz, best["alphas"], best["lbfs"], best["vs"], qa_cur, 0.95, log_prior_odds)
        if not css_cur:
            break
        improved = False
        best_round = best
        tried_masks: set[bytes] = set()
        for cs in css_cur:
            idx_cs = cs["indices"]
            if len(idx_cs) >= p:
                continue
            if _meta_ctx is not None:
                _cols_r = _meta_ctx["R_orig"][:, idx_cs].toarray().astype(np.float64, copy=False)
                max_r_cs = np.max(np.abs(_cols_r), axis=1)
            else:
                max_r_cs = np.max(np.abs(spec.columns(idx_cs)), axis=1)
            for thr in (0.90, 0.70):
                mask_drop = max_r_cs >= thr
                if int(np.sum(~mask_drop)) < 1:
                    mask_drop = np.zeros(p, dtype=bool)
                    mask_drop[idx_cs] = True
                mkey = mask_drop.tobytes()
                if mkey in tried_masks:
                    continue
                tried_masks.add(mkey)
                lp_mask = lp.copy()
                lp_mask[mask_drop] = -np.inf
                if not np.any(np.isfinite(lp_mask)):
                    continue
                cand = _run_ibss_lz(
                    lp_mask,
                    best["sigma2"],
                    best["s_mis"],
                    best["tau2"],
                    best["a_res"],
                    max_phase1=max(2, len(best["alphas"]) + 2),
                    max_phase2=30,
                    lock_noise_p1=True,
                    lock_noise_p2=True,
                )
                total_iter += cand["n_iter"]
                if cand["elbo"] > best_round["elbo"] + 1e-3:
                    best_round = cand
                    improved = True
        if not improved:
            break
        best = best_round
        n_refines += 1
        c0_b, lh_b, _, _, _, _ = _make_ops(best["sigma2"], best["s_mis"], best["tau2"], best["a_res"])
        terms_b, _, _ = _expected_q_terms(best["alphas"], best["mus"], best["mu2s"], c0_b, lh_b)
        s2_p, sm_p, t2_p, ar_p = _fit_noise(terms_b, allow_tau=True, allow_res=True, apply_tau_lr_shrink=True)
        best["sigma2"], best["s_mis"], best["tau2"], best["a_res"] = s2_p, sm_p, t2_p, ar_p
        c0_p, lh_p, _, c_p, av_p, iso_p = _make_ops(s2_p, sm_p, t2_p, ar_p)
        _, r_p, _ = _expected_q_terms(best["alphas"], best["mus"], best["mu2s"], c0_p, lh_p)
        nk_p = [0.0] * len(best["alphas"])
        for _ in range(15):
            md_p = 0.0
            for li in range(len(best["alphas"])):
                r_l = r_p + _apply_reff(best["alphas"][li], best["mus"][li], c0_p, lh_p)
                c_l = _compute_c(r_l, s2_p, sm_p, t2_p, ar_p, c_p, iso_p)
                al_n, mu_n, mu2_n, lv_n, lm_n, vl_n = _ser_step(av_p, c_l, lp, use_native=use_native_ser, n_threads=nt)
                md_p = max(md_p, float(np.max(np.abs(al_n - best["alphas"][li]))))
                best["alphas"][li], best["mus"][li], best["mu2s"][li] = al_n, mu_n, mu2_n
                best["lbf_vars"][li], best["lbfs"][li], best["vs"][li] = lv_n, lm_n, vl_n
                nk_p[li] = _ser_neg_kl_exact(al_n, mu_n, mu2_n, vl_n, lp, a_used=av_p)
                r_p = r_l - _apply_reff(al_n, mu_n, c0_p, lh_p)
            total_iter += 1
            if md_p < 1e-4:
                break
        qa_p = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(best["vs"], best["lbfs"])]
        terms_pf, _, iso_qpf = _expected_q_terms(best["alphas"], best["mus"], best["mu2s"], c0_p, lh_p, q_active=qa_p)
        best["elbo"] = _compute_elbo_lz(terms_pf, iso_qpf, s2_p, sm_p, t2_p, ar_p, iso_p, nk_p, best["vs"], best["lbfs"])

    alphas = list(best["alphas"])
    mus = list(best["mus"])
    mu2s = list(best["mu2s"])
    lbf_vars = list(best["lbf_vars"])
    lbfs = list(best["lbfs"])
    vs = list(best["vs"])
    sigma2 = best["sigma2"]
    s_mis = best["s_mis"]
    tau2 = best["tau2"]
    a_res_final = best["a_res"]
    elbo_final = float(best["elbo"])

    # Exact 1-pass symmetric marginalized LD-mismatch SER for multi-component loci under LD mismatch:
    # Isotropic spectral projection of c0 * lam^2 * sum_{m != l} q_m (u_k^T b_m)^2 gives
    # effective extra polygenic variance delta_tau2_l = (c0 / n_cpl) * sum_{m != l} q_m ||b_m||_2^2.
    if len(alphas) >= 2 and s_mis > 0.0 and n_cpl > 0:
        c0_m, lh_m, _, _, _, _ = _make_ops(sigma2, s_mis, tau2, a_res_final)
        if c0_m > 0.0:
            qa_m = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(vs, lbfs)]
            b_vecs = [al_l * mu_l for al_l, mu_l in zip(alphas, mus)]
            b2_m = [float(np.dot(bv, bv)) for bv in b_vecs]
            gsum_b2 = sum(ql * b2 for ql, b2 in zip(qa_m, b2_m))
            r_m = z_eff.copy()
            for al_l, mu_l in zip(alphas, mus):
                r_m -= _apply_reff(al_l, mu_l, c0_m, lh_m)
            n_al, n_mu, n_mu2, n_lv, n_lb, n_v, n_nk = [], [], [], [], [], [], []
            post_c0_changed = False
            _, _, _, c_fn_base, av_base, iso_base = _make_ops(sigma2, s_mis, tau2, a_res_final)
            R_csr_post = spec._ld_op
            def _bfs_local_cluster(seed_idx: np.ndarray, max_size: int = 384, max_hops: int = 8) -> np.ndarray:
                if seed_idx.size == 0:
                    return np.empty(0, dtype=np.int32)
                mask = np.zeros(p, dtype=bool)
                mask[seed_idx] = True
                cur = seed_idx
                for _ in range(max_hops):
                    if int(np.sum(mask)) >= max_size:
                        break
                    nxt_list = []
                    for u in cur:
                        nb = R_csr_post.indices[R_csr_post.indptr[u]:R_csr_post.indptr[u + 1]]
                        new_nb = nb[~mask[nb]]
                        if new_nb.size:
                            mask[new_nb] = True
                            nxt_list.append(new_nb)
                    if not nxt_list:
                        break
                    cur = np.concatenate(nxt_list)
                return np.flatnonzero(mask)
            active_comps = [m_i for m_i in range(len(alphas)) if qa_m[m_i] * b2_m[m_i] > 1e-18]
            comp_seeds = {}
            for m_i in active_comps:
                bv = b_vecs[m_i]
                mx_b = float(np.max(np.abs(bv)))
                comp_seeds[m_i] = np.flatnonzero(np.abs(bv) >= 1e-3 * mx_b)
            comp_nb = {m_i: _bfs_local_cluster(comp_seeds[m_i], max_size=512, max_hops=12) for m_i in active_comps}
            clusters = []
            visited_c = set()
            for m_i in active_comps:
                if m_i in visited_c:
                    continue
                cl_comps = [m_i]
                cl_set = set(comp_nb[m_i].tolist())
                visited_c.add(m_i)
                changed_cl = True
                while changed_cl:
                    changed_cl = False
                    for m_j in active_comps:
                        if m_j in visited_c:
                            continue
                        if any(int(x) in cl_set for x in comp_nb[m_j]):
                            cl_comps.append(m_j)
                            cl_set.update(comp_nb[m_j].tolist())
                            visited_c.add(m_j)
                            changed_cl = True
                S_cl = np.array(sorted(cl_set), dtype=np.int32)
                Rs_cl = R_csr_post[S_cl][:, S_cl].toarray()
                evs_cl, Us_cl = eigh(Rs_cl, check_finite=False)
                evs_c = np.maximum(evs_cl, 0.0)
                pos_cl = evs_c > 1e-10
                lhs_cl = lh_m(evs_c)
                d0s_cl = spectral_variance(evs_c, sigma2, s_mis, tau2, a_res=a_res_final)
                # Parameter-free boundary-density localization factor rho_in_k in [|S|/n_cpl, 1]:
                # localized block modes (e_bdry -> 0) keep exact 1.0 weight; delocalized Bloch waves
                # (e_bdry / |dS| == 1 / |S|) rescale exactly by |S| / n_cpl!
                n_s = int(S_cl.size)
                in_s_mask = np.zeros(p, dtype=bool)
                in_s_mask[S_cl] = True
                bdry_local = np.zeros(n_s, dtype=bool)
                for ii_s, u_s in enumerate(S_cl):
                    nb_s = R_csr_post.indices[R_csr_post.indptr[u_s]:R_csr_post.indptr[u_s + 1]]
                    if bool(np.any(~in_s_mask[nb_s])):
                        bdry_local[ii_s] = True
                if bool(np.any(bdry_local)):
                    # Expand boundary collar by 2 hops inside S_cl so Dirichlet endpoint zeros do not hide low-k Bloch waves
                    s_pos_map = {int(u_s): ii_s for ii_s, u_s in enumerate(S_cl)}
                    for _ in range(2):
                        cur_b = np.flatnonzero(bdry_local)
                        for ii_b in cur_b:
                            u_b = int(S_cl[ii_b])
                            for v_b in R_csr_post.indices[R_csr_post.indptr[u_b]:R_csr_post.indptr[u_b + 1]]:
                                j_b = s_pos_map.get(int(v_b))
                                if j_b is not None:
                                    bdry_local[j_b] = True
                n_bdry = int(np.sum(bdry_local))
                if n_bdry > 0 and n_cpl > n_s:
                    e_bdry = np.sum(Us_cl[bdry_local, :] ** 2, axis=0)
                    deloc = np.minimum(1.0, (float(n_s) * e_bdry) / float(n_bdry))
                    rho_in = float(n_s) / (float(n_s) + float(n_cpl - n_s) * deloc)
                else:
                    rho_in = np.ones(n_s, dtype=np.float64)
                deloc_v = deloc if (n_bdry > 0 and n_cpl > n_s) else np.zeros(n_s, dtype=np.float64)
                ub2_by_m = {}
                e_deloc_by_m = {}
                for m_c in cl_comps:
                    ub_mc = Us_cl.T @ b_vecs[m_c][S_cl]
                    ub2_raw = ub_mc * ub_mc
                    # Exact localized-vs-delocalized energy split (zero parameters!):
                    # delocalized energy goes to global dt2_glob; localized excess stays inside S_cl.
                    e_deloc_by_m[m_c] = qa_m[m_c] * float(np.dot(deloc_v, ub2_raw))
                    ub2_loc = (1.0 - deloc_v) * rho_in * ub2_raw
                    if int(np.sum(pos_cl)) >= 2:
                        lp_cl = np.log(np.maximum(evs_c[pos_cl], 1e-12))
                        h_g = float(n_cpl) ** (-1.5)
                        u_cl = np.abs(lp_cl[:, None] - lp_cl[None, :]) / h_g
                        K_cl = (1.0 + np.sqrt(3.0) * u_cl) * np.exp(-np.sqrt(3.0) * u_cl)
                        ub2_p = (K_cl @ ub2_loc[pos_cl]) / np.maximum(np.sum(K_cl, axis=1), 1e-12)
                        ub2_loc = ub2_loc.copy()
                        ub2_loc[pos_cl] = ub2_p
                    ub2_by_m[m_c] = qa_m[m_c] * ub2_loc
                clusters.append((cl_comps, S_cl, evs_c, Us_cl, lhs_cl, ub2_by_m, e_deloc_by_m))
            gsum_deloc = sum(sum(ed.values()) for *_, ed in clusters)
            for l_idx in range(len(alphas)):
                has_other = (gsum_b2 - qa_m[l_idx] * b2_m[l_idx]) > 1e-18
                if not has_other:
                    if vs[l_idx] > 0.0:
                        n_al.append(alphas[l_idx])
                        n_mu.append(mus[l_idx])
                        n_mu2.append(mu2s[l_idx])
                        n_lv.append(lbf_vars[l_idx])
                        n_lb.append(lbfs[l_idx])
                        n_v.append(vs[l_idx])
                        n_nk.append(_ser_neg_kl_exact(alphas[l_idx], mus[l_idx], mu2s[l_idx], vs[l_idx], lp, a_used=av_base))
                    else:
                        post_c0_changed = True
                    continue
                post_c0_changed = True
                el_self = sum(ed.get(l_idx, 0.0) for *_, ed in clusters)
                dt2_glob = (c0_m / float(n_cpl)) * max(0.0, gsum_deloc - el_self)
                t2_eff = tau2 + dt2_glob
                r_l = r_m + _apply_reff(alphas[l_idx], mus[l_idx], c0_m, lh_m)
                if dt2_glob > 1e-12:
                    def d_fn_l(l: np.ndarray, t2e: float = t2_eff) -> np.ndarray:
                        return spectral_variance(_clean_lam(l), sigma2, s_mis, t2e, a_res=a_res_final)
                    def c_fn_l(l: np.ndarray, dfn: Any = d_fn_l) -> np.ndarray:
                        return lh_m(l) / dfn(l)
                    def a_fn_l(l: np.ndarray, dfn: Any = d_fn_l) -> np.ndarray:
                        lhv = lh_m(l)
                        return (lhv * lhv) / dfn(l)
                    av_l = np.maximum(spec.lanczos_diag(a_fn_l), 1e-12)
                    if has_iso:
                        d_iso_l = spectral_variance_scalar(1.0, sigma2, s_mis, t2_eff, a_res=a_res_final) + iso_base
                        av_l[iso_snp] = 1.0 / max(d_iso_l, 1e-12)
                    c_l = _compute_c(r_l, sigma2, s_mis, t2_eff, a_res_final, c_fn_l, iso_base)
                else:
                    av_l = av_base.copy()
                    c_l = _compute_c(r_l, sigma2, s_mis, tau2, a_res_final, c_fn_base, iso_base)
                for cl_comps, S_cl, evs_c, Us_cl, lhs_cl, ub2_by_m, _ in clusters:
                    ub2_sum = np.zeros_like(evs_c)
                    any_m = False
                    for m_c in cl_comps:
                        if m_c != l_idx:
                            ub2_sum += ub2_by_m[m_c]
                            any_m = True
                    if not any_m:
                        continue
                    d0s_eff = spectral_variance(evs_c, sigma2, s_mis, t2_eff, a_res=a_res_final)
                    dd_cl = c0_m * (evs_c * evs_c) * ub2_sum
                    if float(np.max(dd_cl / np.maximum(d0s_eff, 1e-12))) <= 1e-12:
                        continue
                    deff_cl = d0s_eff + dd_cl
                    da_cl = (Us_cl * Us_cl) @ ((lhs_cl * lhs_cl) / deff_cl - (lhs_cl * lhs_cl) / d0s_eff)
                    urs_cl = Us_cl.T @ r_l[S_cl]
                    dc_cl = Us_cl @ ((lhs_cl / deff_cl - lhs_cl / d0s_eff) * urs_cl)
                    av_l[S_cl] = np.maximum(av_l[S_cl] + da_cl, 1e-12)
                    c_l[S_cl] += dc_cl
                al_n, mu_n, mu2_n, lv_n, lm_n, vl_n = _ser_step(av_l, c_l, lp, use_native=use_native_ser, n_threads=nt)
                if vl_n > 0.0:
                    n_al.append(al_n)
                    n_mu.append(mu_n)
                    n_mu2.append(mu2_n)
                    n_lv.append(lv_n)
                    n_lb.append(lm_n)
                    n_v.append(vl_n)
                    n_nk.append(_ser_neg_kl_exact(al_n, mu_n, mu2_n, vl_n, lp, a_used=av_l))
            alphas, mus, mu2s, lbf_vars, lbfs, vs = n_al, n_mu, n_mu2, n_lv, n_lb, n_v
            if post_c0_changed:
                qa_post = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(vs, lbfs)]
                terms_post, _, iso_qpost = _expected_q_terms(alphas, mus, mu2s, c0_m, lh_m, q_active=qa_post)
                elbo_final = _compute_elbo_lz(terms_post, iso_qpost, sigma2, s_mis, tau2, a_res_final, iso_base, n_nk, vs, lbfs)

    # M1: Mismatch-specific trust-weighted LD-free placement (matrix-free Lanczos path, equal-N and vector-N)
    if alphas:
        s2_bg_m1, sig_mis_m1, matched_var_m1 = _mismatch_variance_decomp(
            sigma2, s_mis, tau2, a_res_final, mean_g, mean_l2,
        )
        if sig_mis_m1 > 1e-12:
            d_n_m1 = _meta_ctx["d_n"] if _meta_ctx is not None else None
            d2_n_m1 = (d_n_m1 * d_n_m1) if d_n_m1 is not None else None
            qa_m1 = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(vs, lbfs)]
            b_all_m1 = [ql * al_l * mu_l for ql, al_l, mu_l in zip(qa_m1, alphas, mus)]
            if _meta_ctx is not None:
                R_orig_m1 = _meta_ctx["R_orig"]
                f_all_m1 = [d_n_m1 * (R_orig_m1 @ bl) for bl in b_all_m1]
            else:
                f_all_m1 = [_sparse_rmatvec(spec, ql * al_l, mu_l) for ql, al_l, mu_l in zip(qa_m1, alphas, mus)]
            b_sum_m1 = np.zeros(p, dtype=np.float64)
            f_sum_m1 = np.zeros(p, dtype=np.float64)
            comp_var_m1: list[float] = []
            for ql, al_l, mu2_l, bl, fl in zip(qa_m1, alphas, mu2s, b_all_m1, f_all_m1):
                b_sum_m1 += bl
                f_sum_m1 += fl
                if d_n_m1 is not None and d2_n_m1 is not None:
                    comp_var_m1.append(max(0.0, ql * float(np.sum(al_l * mu2_l * d2_n_m1)) - float(np.dot(d_n_m1 * bl, fl))))
                else:
                    comp_var_m1.append(max(0.0, ql * float(np.sum(al_l * mu2_l)) - float(np.dot(bl, fl))))
            sum_cv_m1 = float(sum(comp_var_m1))
            if d_n_m1 is not None:
                T_tot_m1 = max(0.0, float(np.dot(d_n_m1 * b_sum_m1, f_sum_m1)) + sum_cv_m1)
            else:
                T_tot_m1 = max(0.0, float(np.dot(b_sum_m1, f_sum_m1)) + sum_cv_m1)
            if T_tot_m1 > 1e-12:
                phi_mis_m1 = sig_mis_m1 / T_tot_m1
                trust_m1 = matched_var_m1 / (matched_var_m1 + sig_mis_m1)
                c0_m1, lh_m1, _, c_fn_m1, av_w_m1, iso_m1 = _make_ops(sigma2, s_mis, tau2, a_res_final)
                r_w_sum = z_eff.copy()
                reff_m1 = [_apply_reff(al_l, mu_l, c0_m1, lh_m1) for al_l, mu_l in zip(alphas, mus)]
                for rf_l in reff_m1:
                    r_w_sum -= rf_l
                n_al_1, n_mu_1, n_mu2_1, n_lv_1, n_lb_1, n_v_1, n_nk_1 = [], [], [], [], [], [], []
                for l_idx in range(len(alphas)):
                    b_o = b_sum_m1 - b_all_m1[l_idx]
                    f_o = f_sum_m1 - f_all_m1[l_idx]
                    if d_n_m1 is not None:
                        T_o = max(0.0, float(np.dot(d_n_m1 * b_o, f_o)) + (sum_cv_m1 - comp_var_m1[l_idx]))
                    else:
                        T_o = max(0.0, float(np.dot(b_o, f_o)) + (sum_cv_m1 - comp_var_m1[l_idx]))
                    r_l = z_eff - f_o
                    kap_l = s2_bg_m1 + trust_m1 * max(0.0, tau2) * mean_l2 + phi_mis_m1 * T_o
                    inv_k = 1.0 / max(kap_l, 1e-12)
                    if d_n_m1 is not None and d2_n_m1 is not None:
                        aF_l = d2_n_m1 * inv_k
                        cF_l = (d_n_m1 * r_l) * inv_k
                    else:
                        aF_l = np.full(p, inv_k, dtype=np.float64)
                        cF_l = r_l * aF_l
                    cW_l = _compute_c(r_w_sum + reff_m1[l_idx], sigma2, s_mis, tau2, a_res_final, c_fn_m1, iso_m1)
                    a_bl = trust_m1 * av_w_m1 + (1.0 - trust_m1) * aF_l
                    c_bl = trust_m1 * cW_l + (1.0 - trust_m1) * cF_l
                    al_n, mu_n, mu2_n, lv_n, lm_n, vl_n, a_u = _ser_step_target_lbf(
                        a_bl, c_bl, lp, lbfs[l_idx], log_prior_odds, use_native_ser, nt,
                    )
                    if vl_n > 0.0:
                        n_al_1.append(al_n)
                        n_mu_1.append(mu_n)
                        n_mu2_1.append(mu2_n)
                        n_lv_1.append(lv_n)
                        n_lb_1.append(lm_n)
                        n_v_1.append(vl_n)
                        n_nk_1.append(_ser_neg_kl_exact(al_n, mu_n, mu2_n, vl_n, lp, a_used=a_u))
                    elif vs[l_idx] > 0.0:
                        n_al_1.append(alphas[l_idx])
                        n_mu_1.append(mus[l_idx])
                        n_mu2_1.append(mu2s[l_idx])
                        n_lv_1.append(lbf_vars[l_idx])
                        n_lb_1.append(lbfs[l_idx])
                        n_v_1.append(vs[l_idx])
                        n_nk_1.append(_ser_neg_kl_exact(alphas[l_idx], mus[l_idx], mu2s[l_idx], vs[l_idx], lp, a_used=None))
                alphas, mus, mu2s, lbf_vars, lbfs, vs = n_al_1, n_mu_1, n_mu2_1, n_lv_1, n_lb_1, n_v_1
                lp_pair_lz = _clean_pair_log_prior(lp, outlier_prob)
                _lz_weq = (float(np.mean(d_n_m1)) ** 4) if d_n_m1 is not None else 1.0
                if _lz_weq > 0.5:
                    if _lz_weq >= 1.0 - 1e-12:
                        if _m1_joint_pair_sweeps(
                            spec, z_eff, lp, lp_pair_lz, log_prior_odds,
                            alphas, mus, mu2s, lbf_vars, lbfs, vs,
                            s2_bg_m1, tau2, mean_l2, phi_mis_m1, trust_m1,
                            float(np.mean(av_w_m1)), None, use_native,
                        ):
                            n_nk_1 = [_ser_neg_kl_exact(al_l, mu_l, mu2_l, vl_l, lp, a_used=None) for al_l, mu_l, mu2_l, vl_l in zip(alphas, mus, mu2s, vs)]
                    else:
                        al_p = [a.copy() for a in alphas]
                        mu_p = [m.copy() for m in mus]
                        m2_p = [m2.copy() for m2 in mu2s]
                        lv_p = [lv.copy() for lv in lbf_vars]
                        lb_p = list(lbfs)
                        v_p = list(vs)
                        if _m1_joint_pair_sweeps(
                            spec, z_eff, lp, lp_pair_lz, log_prior_odds,
                            al_p, mu_p, m2_p, lv_p, lb_p, v_p,
                            s2_bg_m1, tau2, mean_l2, phi_mis_m1, trust_m1,
                            float(np.mean(av_w_m1)), None, use_native,
                        ):
                            wb = (_lz_weq - 0.5) / 0.5
                            for li_z in range(len(alphas)):
                                alphas[li_z] = (1.0 - wb) * alphas[li_z] + wb * al_p[li_z]
                                mus[li_z] = (1.0 - wb) * mus[li_z] + wb * mu_p[li_z]
                                mu2s[li_z] = (1.0 - wb) * mu2s[li_z] + wb * m2_p[li_z]
                                lbf_vars[li_z] = (1.0 - wb) * lbf_vars[li_z] + wb * lv_p[li_z]
                                lbfs[li_z] = (1.0 - wb) * lbfs[li_z] + wb * lb_p[li_z]
                                vs[li_z] = (1.0 - wb) * vs[li_z] + wb * v_p[li_z]
                            n_nk_1 = [_ser_neg_kl_exact(al_l, mu_l, mu2_l, vl_l, lp, a_used=None) for al_l, mu_l, mu2_l, vl_l in zip(alphas, mus, mu2s, vs)]
                qa_m1_post = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(vs, lbfs)]
                terms_m1, _, iso_qm1 = _expected_q_terms(alphas, mus, mu2s, c0_m1, lh_m1, q_active=qa_m1_post)
                elbo_final = _compute_elbo_lz(terms_m1, iso_qm1, sigma2, s_mis, tau2, a_res_final, iso_m1, n_nk_1, vs, lbfs)

    if alphas:
        keep_pos = [i for i, vl in enumerate(vs) if vl > 0.0]
        if len(keep_pos) < len(alphas):
            alphas = [alphas[i] for i in keep_pos]
            mus = [mus[i] for i in keep_pos]
            mu2s = [mu2s[i] for i in keep_pos]
            lbf_vars = [lbf_vars[i] for i in keep_pos]
            lbfs = [lbfs[i] for i in keep_pos]
            vs = [vs[i] for i in keep_pos]
    if alphas:
        order = sorted(range(len(alphas)), key=lambda i: (-lbfs[i], -vs[i]))
        alphas = [alphas[i] for i in order]
        mus = [mus[i] for i in order]
        mu2s = [mu2s[i] for i in order]
        lbf_vars = [lbf_vars[i] for i in order]
        lbfs = [lbfs[i] for i in order]
        vs = [vs[i] for i in order]

    q_active = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(vs, lbfs)]
    if alphas:
        alpha_arr = np.stack(alphas, axis=0)
        mu_arr = np.stack(mus, axis=0)
        mu2_arr = np.stack(mu2s, axis=0)
        lbf_var_arr = np.stack(lbf_vars, axis=0)
        lbf_arr = np.array(lbfs, dtype=np.float64)
        qa_arr = np.array(q_active, dtype=np.float64)[:, None]
        pip = np.clip(1.0 - np.prod(1.0 - np.clip(qa_arr * alpha_arr, 0.0, 1.0), axis=0), 0.0, 1.0)
        beta_mean = np.sum(qa_arr * alpha_arr * mu_arr, axis=0)
    else:
        alpha_arr = np.zeros((0, p), dtype=np.float64)
        mu_arr = np.zeros((0, p), dtype=np.float64)
        mu2_arr = np.zeros((0, p), dtype=np.float64)
        lbf_var_arr = np.zeros((0, p), dtype=np.float64)
        lbf_arr = np.zeros(0, dtype=np.float64)
        pip = _k0_smooth_ranking_pip(
            z_eff, lp, log_prior_odds, sigma2, s_mis, tau2, a_res_final,
            mean_g, mean_l2, use_native_ser, nt,
            d_n=_meta_ctx["d_n"] if _meta_ctx is not None else None,
        )
        beta_mean = np.zeros(p, dtype=np.float64)

    css = _extract_credible_sets(_R_cs_lz, alphas, lbfs, vs, q_active, coverage, log_prior_odds)
    diag = {
        "m_eff": float(m_eff_use),
        "rank_pos": int(spec.rank_pos),
        "lam_min_raw": float(spec.lam_min_raw),
        "n_components": int(len(alphas)),
        "n_cs": int(len(css)),
        "a_res": float(a_res_final),
        "s_rob_loo": float(s_rob),
        "sigma2_rob_init": float(s2_rob),
        "log_bf_repair": float(log_bf_rep),
        "n_refines": int(n_refines),
        "n_flagged_flip": int(np.sum(flip_prob > 0.5)),
        "n_flagged_outlier": int(np.sum(outlier_prob > 0.5)),
        "max_prior_var": float(max(vs)) if vs else 0.0,
        "log_prior_odds": float(log_prior_odds),
        "n": float(np.median(n)) if isinstance(n, np.ndarray) else (float(n) if n is not None else None),
        "sparse_ritz_residual": float(spec.ritz_residual),
        "sparse_rank_stop_reason": str(spec.rank_stop_reason),
    }
    if _meta_ctx is not None:
        diag["n_min"] = float(np.min(_meta_ctx["n_vec"]))
        diag["n_max"] = float(np.max(_meta_ctx["n_vec"]))
        diag["per_variant_n"] = True
    res_out = FineMapResult(
        pip=pip,
        alpha=alpha_arr,
        mu=mu_arr,
        mu2=mu2_arr,
        lbf=lbf_arr,
        lbf_variable=lbf_var_arr,
        credible_sets=css,
        prior_weights=prior_weights,
        beta_mean=beta_mean,
        sigma2=float(sigma2),
        s_mismatch=float(s_mis),
        tau2_inf=float(tau2),
        outlier_prob=outlier_prob,
        flip_prob=flip_prob,
        elbo=float(elbo_final),
        converged=bool(best["converged"]),
        n_iter=int(total_iter),
        diagnostics=diag,
    )
    if _return_clean_init:
        return res_out, ("meta" if _meta_ctx is not None else "lanczos", z_eff)
    return res_out


def _solve_single_locus(
    z_in: np.ndarray,
    R_in: np.ndarray,
    log_pi: np.ndarray | None = None,
    coverage: float = 0.95,
    n: float | np.ndarray | None = None,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
    _return_clean_init: bool = False,
) -> Any:
    """Core single-locus dynamic spectral-tempered SuSiE-inf solver."""
    device, be, nt = validate_runtime_args(device, backend, n_threads)
    use_native = (be != "numpy")
    z, R_raw = validate_z_R(z_in, R_in)
    p = z.shape[0]
    n = validate_optional_n(n, p=p, allow_vector=True)
    use_native_ser = (be == "cpp") or (use_native and nt >= 4 and p >= _SER_NATIVE_MIN_P)

    if isinstance(n, np.ndarray) and p > 1 and float(np.max(np.abs(z))) > 1e-12:
        if log_pi is None:
            lp_v = np.full(p, -math.log(p), dtype=np.float64)
        else:
            lp_v = np.asarray(log_pi, dtype=np.float64).copy()
            if lp_v.shape != (p,):
                raise ValueError(f"log_pi shape {lp_v.shape} != ({p},)")
            lp_v = lp_v - logsumexp_1d(lp_v)
        pw_v = softmax_1d(lp_v)
        R_orig_sp = R_raw._ld_op if (isinstance(R_raw, SpectralLD) and _is_sparse_ld(R_raw._ld_op)) else (R_raw if _is_sparse_ld(R_raw) else None)
        if R_orig_sp is not None and p > 2048:
            d_n = _meta_overlap_scale(n)
            R_csr_o = R_orig_sp.tocsr().astype(np.float64, copy=False)
            R_meta = _sparse_meta_cov(R_csr_o, d_n)
            spec_M = prepare_spectral_ld(R_meta, device=device, n_threads=nt)
            if spec_M.is_lanczos:
                frob2_o = float(np.dot(R_csr_o.data, R_csr_o.data)) if R_csr_o.nnz > 0 else float(p)
                m_eff_R = max(1.0, min(float(p), float(p * p) / max(float(p), frob2_o)))
                counts_o = np.diff(R_csr_o.indptr)
                if R_csr_o.nnz > 0:
                    rows_o = np.repeat(np.arange(p, dtype=np.int64), counts_o)
                    has_hi = np.zeros(p, dtype=bool)
                    hi_edge = (d_n[R_csr_o.indices] > d_n[rows_o] + 1e-12) & (np.abs(R_csr_o.data) > 1e-12)
                    if np.any(hi_edge):
                        has_hi[rows_o[hi_edge]] = True
                    need_idx = np.flatnonzero(has_hi)
                else:
                    need_idx = np.empty(0, dtype=np.int64)
                h_n2, h_th, h_w = _local_lanczos_for_meta_cols(R_meta, R_csr_o, d_n, need_idx)
                need_pos = np.full(p, -1, dtype=np.int64)
                if need_idx.size > 0:
                    need_pos[need_idx] = np.arange(need_idx.size, dtype=np.int64)
                meta_ctx = {
                    "R_orig": R_csr_o,
                    "d_n": d_n,
                    "n_vec": n,
                    "m_eff_R": m_eff_R,
                    "need_idx": need_idx,
                    "need_pos": need_pos,
                    "h_norm2": h_n2,
                    "h_th": h_th,
                    "h_w": h_w,
                }
                return _solve_single_locus_lanczos(
                    spec_M, z, lp_v, pw_v, coverage, n, use_native, use_native_ser, nt,
                    _return_clean_init=_return_clean_init, _meta_ctx=meta_ctx,
                )
        from ._meta_n import _solve_single_locus_vector_n
        return _solve_single_locus_vector_n(
            z, R_raw, n, lp_v, pw_v, coverage, device, use_native, use_native_ser, nt,
            _return_clean_init=_return_clean_init,
        )

    spec = prepare_spectral_ld(R_raw, device=device, n_threads=nt)
    U, U2, lam = spec.U, spec.U2, spec.lam

    if log_pi is None:
        lp = np.full(p, -math.log(p), dtype=np.float64)
    else:
        lp = np.asarray(log_pi, dtype=np.float64).copy()
        if lp.shape != (p,):
            raise ValueError(f"log_pi shape {lp.shape} != ({p},)")
        lp = lp - logsumexp_1d(lp)
    prior_weights = softmax_1d(lp)

    # Data-driven multiplicity-calibrated component prior: p_comp = 1 / (2 + m_eff)
    log_prior_odds = math.log(1.0 + max(1.0, spec.m_eff))
    lbf_enter = 0.5

    if p == 1 or float(np.max(np.abs(z))) <= 1e-12:
        if p == 1 and abs(z[0]) > 1e-12:
            al, mu, mu2, lbf_v, lbf_m, v1 = _ser_step(np.array([1.0]), z.copy(), lp, use_native=use_native, n_threads=nt)
            if v1 > 0.0 and lbf_m > lbf_enter:
                qa = sigmoid(lbf_m - log_prior_odds)
                pip = np.array([qa * al[0]], dtype=np.float64)
                css = _extract_credible_sets(spec, [al], [lbf_m], [v1], [qa], coverage, log_prior_odds)
                res_1 = FineMapResult(
                    pip=pip, alpha=al[None, :], mu=mu[None, :], mu2=mu2[None, :],
                    lbf=np.array([lbf_m]), lbf_variable=lbf_v[None, :], credible_sets=css,
                    prior_weights=prior_weights, beta_mean=al * mu * qa,
                    sigma2=1.0, s_mismatch=0.0, tau2_inf=0.0,
                    outlier_prob=np.zeros(1), flip_prob=np.zeros(1),
                    elbo=float(-0.5 * float(z[0] * z[0]) + _softplus_scalar(lbf_m - log_prior_odds) - _softplus_scalar(-log_prior_odds)),
                    converged=True, n_iter=1,
                    diagnostics={"m_eff": 1.0, "n_active": 1, "lam_min_raw": spec.lam_min_raw},
                )
                return (res_1, None) if _return_clean_init else res_1
        res_0 = FineMapResult(
            pip=np.zeros(p, dtype=np.float64),
            alpha=np.zeros((0, p), dtype=np.float64), mu=np.zeros((0, p), dtype=np.float64),
            mu2=np.zeros((0, p), dtype=np.float64), lbf=np.zeros(0, dtype=np.float64),
            lbf_variable=np.zeros((0, p), dtype=np.float64), credible_sets=[],
            prior_weights=prior_weights, beta_mean=np.zeros(p, dtype=np.float64),
            sigma2=1.0, s_mismatch=0.0, tau2_inf=0.0,
            outlier_prob=np.zeros(p, dtype=np.float64), flip_prob=np.zeros(p, dtype=np.float64),
            elbo=float(-0.5 * float(np.dot(z, z))), converged=True, n_iter=1,
            diagnostics={"m_eff": spec.m_eff, "n_active": 0, "lam_min_raw": spec.lam_min_raw},
        )
        return (res_0, None) if _return_clean_init else res_0

    if spec.is_lanczos:
        return _solve_single_locus_lanczos(
            spec, z, lp, prior_weights, coverage, n, use_native, use_native_ser, nt,
            _return_clean_init=_return_clean_init,
        )
    uz_raw = spec.ut_matvec(z)
    clean_init_box: list[tuple[float, float]] | None = [] if _return_clean_init else None
    z_eff, flip_prob, outlier_prob, s_rob, s2_rob, log_bf_rep = _clean_z_bayesian(
        spec, z, uz_raw, use_native=use_native, n_threads=nt, _out_init=clean_init_box
    )
    uz = spec.ut_matvec(z_eff)

    qn_eff = spec.tail_energy_from_z(z_eff, uz)

    # Initial (sigma2, s_mis) via robust Student-t spectral profile ML (tau2=0 for greedy growth)
    s2_init, s_init, t2_init, ar_init = _estimate_noise_4(
        lam, uz * uz, allow_tau=False, robust_sigma=True, is_isolated=spec.is_isolated,
        lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=nt,
        n_null_implicit=spec.n_null_implicit, q_null_implicit=qn_eff, lam_tail=spec.lam_tail,
    )
    max_components = max(1, min(p, int(math.ceil(spec.m_eff * 2.0))))

    best = _run_ibss_fit(
        spec, uz, lp, lp, s2_init, s_init, t2_init,
        log_prior_odds, lbf_enter, max_components,
        use_native=use_native, n_threads=nt,
        z_vec=z_eff, a_res_init=ar_init, use_native_ser=use_native_ser,
    )
    total_iter = best["n_iter"]
    n_refines = 0

    # Canonical drop-CS-and-refit refinement (escapes multi-SNP LD-tagging IBSS local optima).
    # Compares candidates strictly at identical (sigma2, s_mis, tau2) so refinement cannot swap
    # a real sparse signal for inflated tau2; masks the CS and its tight LD twins (|r| >= 0.90).
    for _rround in range(2):
        qa_cur = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(best["vs"], best["lbfs"])]
        css_cur = _extract_credible_sets(spec, best["alphas"], best["lbfs"], best["vs"], qa_cur, 0.95, log_prior_odds)
        if not css_cur:
            break
        improved = False
        best_round = best
        tried_masks: set[bytes] = set()
        thrs = (0.90, 0.70)
        for cs in css_cur:
            idx_cs = cs["indices"]
            if len(idx_cs) >= p:
                continue
            max_r_cs = np.max(np.abs(spec.columns(idx_cs)), axis=1)
            for thr in thrs:
                mask_drop = max_r_cs >= thr
                if int(np.sum(~mask_drop)) < 1:
                    mask_drop = np.zeros(p, dtype=bool)
                    mask_drop[idx_cs] = True
                mkey = mask_drop.tobytes()
                if mkey in tried_masks:
                    continue
                tried_masks.add(mkey)
                lp_mask = lp.copy()
                lp_mask[mask_drop] = -np.inf
                if not np.any(np.isfinite(lp_mask)):
                    continue
                cand = _run_ibss_fit(
                    spec, uz, lp, lp_mask,
                    best["sigma2"], best["s_mis"], best["tau2"],
                    log_prior_odds, lbf_enter, max_components,
                    max_phase1=max(2, len(best["alphas"]) + 2),
                    max_phase2=30,
                    lock_noise_phase1=True,
                    lock_noise_phase2=True,
                    use_native=use_native, n_threads=nt,
                    z_vec=z_eff,
                    a_res_init=best["a_res"],
                    use_native_ser=use_native_ser,
                )
                total_iter += cand["n_iter"]
                if cand["elbo"] > best_round["elbo"] + 1e-3:
                    best_round = cand
                    improved = True
        if not improved:
            break
        best = best_round
        n_refines += 1
        # Warm-start polish of (sigma2, s_mis, tau2) and existing IBSS components on improved support
        tol_lc = max(1e-6 * max(1e-12, float(np.max(lam)) if lam.size > 0 else float(spec.lam_tail)), max(0.0, -spec.lam_min_raw))
        lc_p = np.where((lam > tol_lc) | spec.is_isolated, lam, 0.0)
        ml2_p = (float(np.sum(lc_p * lc_p)) + float(spec.n_null_implicit) * (spec.lam_tail * spec.lam_tail)) / float(max(1, spec.p))
        mg_p = (float(np.sum((4.0 * lc_p) / ((1.0 + lc_p) * (1.0 + lc_p)))) + float(spec.n_null_implicit) * ((4.0 * spec.lam_tail) / ((1.0 + spec.lam_tail) * (1.0 + spec.lam_tail)))) / float(max(1, spec.p))
        lh_b, lht_b, mod_b = _effective_mean_spectrum(spec, lc_p, best["sigma2"], best["s_mis"], best["tau2"], best["a_res"], ml2_p, mg_p)
        q_b, ur_p, qt_b, r_p = _compute_expected_spectral_energy_thin(spec, lh_b, uz, z_eff, best["alphas"], best["mus"], best["mu2s"], lam_clean=lc_p, lam_hat_tail=lht_b, c0=mod_b)
        s2_p, sm_p, t2_p, ar_p = _estimate_noise_4(
            lam, q_b, allow_tau=True, robust_sigma=False, is_isolated=spec.is_isolated,
            lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=nt,
            n_null_implicit=spec.n_null_implicit, q_null_implicit=qt_b, lam_tail=spec.lam_tail,
        )
        best["sigma2"], best["s_mis"], best["tau2"], best["a_res"] = s2_p, sm_p, t2_p, ar_p
        lh_p, lht_p, mod_p = _effective_mean_spectrum(spec, lc_p, s2_p, sm_p, t2_p, ar_p, ml2_p, mg_p)
        dv_p = spectral_variance(lc_p, s2_p, sm_p, t2_p, a_res=ar_p)
        dv_p = apply_isolated_ld_variance(spec, dv_p, lc_p, uz, s2_p, sm_p, z_vec=z_eff, a_res=ar_p)
        dt_p = spectral_variance_scalar(spec.lam_tail, s2_p, sm_p, t2_p, a_res=ar_p) if spec.is_thin else 1.0
        inv_dt_p = (1.0 / dt_p) if spec.is_thin else 0.0
        av_p = spec.a_diag(lh_p, 1.0 / dv_p, inv_dt_p, lam_tail_eff=lht_p if mod_p != 0.0 else None)
        wv_p = lh_p / dv_p
        use_r_p = bool(spec.is_thin and lht_p > 0.0)
        _, ur_p, _, r_p = _compute_expected_spectral_energy_thin(spec, lh_p, uz, z_eff, best["alphas"], best["mus"], best["mu2s"], lam_clean=lc_p, lam_hat_tail=lht_p, c0=mod_p)
        nk_p = [0.0] * len(best["alphas"])
        for _ in range(15):
            md_p = 0.0
            for li in range(len(best["alphas"])):
                ur_l = ur_p + lh_p * spec.ut_sparse_matvec(best["alphas"][li], best["mus"][li])
                if use_r_p and r_p is not None:
                    r_l = r_p + _sparse_reff_matvec(spec, best["alphas"][li], best["mus"][li], lc_p, lh_p, lht_p, mod_p)
                    c_l = spec.c_matvec(r_l, ur_l, lh_p, 1.0 / dv_p, inv_dt_p, lam_tail_eff=lht_p if mod_p != 0.0 else None)
                else:
                    r_l = None
                    c_l = spec.u_matvec(wv_p * ur_l)
                al_n, mu_n, mu2_n, lv_n, lm_n, vl_n = _ser_step(av_p, c_l, lp, use_native=use_native_ser, n_threads=nt)
                md_p = max(md_p, float(np.max(np.abs(al_n - best["alphas"][li]))))
                best["alphas"][li], best["mus"][li], best["mu2s"][li] = al_n, mu_n, mu2_n
                best["lbf_vars"][li], best["lbfs"][li], best["vs"][li] = lv_n, lm_n, vl_n
                nk_p[li] = _ser_neg_kl_exact(al_n, mu_n, mu2_n, vl_n, lp, a_used=av_p)
                ur_p = ur_l - lh_p * (spec.ut_sparse_matvec(al_n, mu_n))
                if use_r_p and r_l is not None:
                    r_p = r_l - _sparse_reff_matvec(spec, al_n, mu_n, lc_p, lh_p, lht_p, mod_p)
            total_iter += 1
            if md_p < 1e-4:
                break
        qa_p = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(best["vs"], best["lbfs"])]
        qp_f, _, qt_f, _ = _compute_expected_spectral_energy_thin(spec, lh_p, uz, z_eff, best["alphas"], best["mus"], best["mu2s"], lam_clean=lc_p, lam_hat_tail=lht_p, c0=mod_p, q_active=qa_p)
        best["elbo"] = _compute_exact_elbo(
            lam, qp_f, dv_p, nk_p, best["vs"], log_prior_odds,
            n_null_implicit=spec.n_null_implicit, q_null_implicit=qt_f,
            d_tail=dt_p, lbfs=best["lbfs"],
        )

    # R3A Stage 1: Exact-ELBO Correlated 2-Effect Saddle Escape (1->2 split + correlated (l, m) swap)
    # Strictly matrix-free, exact-ELBO gated, and correlation-restricted (escapes intermediate-tag traps
    # on matched/trusted LD without jumping onto unlinked outlier artifacts).
    if p >= 2 and best["alphas"]:
        tol_s1 = max(1e-6 * max(1e-12, float(np.max(lam)) if lam.size > 0 else float(spec.lam_tail)), max(0.0, -spec.lam_min_raw))
        lc_s1 = np.where((lam > tol_s1) | spec.is_isolated, lam, 0.0)
        ml2_s1 = (float(np.sum(lc_s1 * lc_s1)) + float(spec.n_null_implicit) * (spec.lam_tail * spec.lam_tail)) / float(max(1, spec.p))
        mg_s1 = (float(np.sum((4.0 * lc_s1) / ((1.0 + lc_s1) * (1.0 + lc_s1)))) + float(spec.n_null_implicit) * ((4.0 * spec.lam_tail) / ((1.0 + spec.lam_tail) * (1.0 + spec.lam_tail)))) / float(max(1, spec.p))
        lp_pair_s1 = _clean_pair_log_prior(lp, outlier_prob)
        l_score_s1 = _ld_score_diag(spec, lc_s1)

        def _mk_sharp_comp(idx_c: int, bv: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, np.ndarray]:
            a_c = np.zeros(p, dtype=np.float64)
            a_c[idx_c] = 1.0
            m_c = np.zeros(p, dtype=np.float64)
            m_c[idx_c] = bv
            m2_c = np.zeros(p, dtype=np.float64)
            m2_c[idx_c] = bv * bv + 1.0
            return a_c, m_c, m2_c, max(1.0, bv * bv), 10.0, np.zeros(p, dtype=np.float64)

        for _sround in range(2):
            s2_bg_s1, sig_mis_s1, mvar_s1 = _mismatch_variance_decomp(
                best["sigma2"], best["s_mis"], best["tau2"], best["a_res"], mg_s1, ml2_s1,
            )
            tr_s1 = mvar_s1 / (mvar_s1 + sig_mis_s1) if sig_mis_s1 > 0.0 else 1.0
            if tr_s1 < 0.99:
                break
            qa_s1 = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(best["vs"], best["lbfs"])]
            b_all_s1 = [ql * al * mu for ql, al, mu in zip(qa_s1, best["alphas"], best["mus"])]
            f_all_s1 = [_sparse_rmatvec(spec, ql * al, mu) for ql, al, mu in zip(qa_s1, best["alphas"], best["mus"])]
            b_sum_s1 = np.zeros(p, dtype=np.float64)
            f_sum_s1 = np.zeros(p, dtype=np.float64)
            for b_i, f_i in zip(b_all_s1, f_all_s1):
                b_sum_s1 += b_i
                f_sum_s1 += f_i
            T_tot_s1 = max(1e-12, float(np.dot(b_sum_s1, f_sum_s1)))
            phi_s1 = (sig_mis_s1 / T_tot_s1) if (sig_mis_s1 > 1e-12 and T_tot_s1 > 1e-12) else 0.0
            best_s1 = best
            improved_s1 = False

            # (1a) Correlated 1 -> 2 split escape on each active component
            for li in range(len(best["alphas"])):
                if best["lbfs"][li] <= log_prior_odds or best["vs"][li] <= 0.0:
                    continue
                b_o = b_sum_s1 - b_all_s1[li]
                f_o = f_sum_s1 - f_all_s1[li]
                x_l = z_eff - f_o
                T_o = max(0.0, float(np.dot(b_o, f_o)))
                kap_c = max(1.0, s2_bg_s1)
                kap_i = phi_s1 * T_o
                inv_k = np.full(p, 1.0 / max(1.0, kap_c + kap_i), dtype=np.float64)
                _, _, _, _, ev1_p, V1_p = _ser_step(inv_k, x_l * inv_k, lp_pair_s1, use_native=use_native_ser, n_threads=nt)
                if V1_p <= 0.0:
                    continue
                best_pr: tuple[float, int, int, float, float] | None = None
                min_ev_bar = float(ev1_p + log_prior_odds)
                for vm in (0.25, 1.0):
                    ev2_p, (s0, w0), (ms0, mw0), _ = pruned_pair_kernel(
                        x_l, kap_c, kap_i, phi_s1, spec, l_score_s1, V1_p, max(1.0, vm * V1_p),
                        lp_pair_s1, block_scale=0.0, use_native=use_native, min_ev=min_ev_bar,
                    )
                    if best_pr is None or ev2_p > best_pr[0]:
                        best_pr = (ev2_p, s0, w0, ms0, mw0)
                if best_pr is None:
                    continue
                ev2_p, s0, w0, ms0, mw0 = best_pr
                if ev2_p - ev1_p <= log_prior_odds or s0 < 0 or w0 < 0:
                    continue
                # Restrict matched-LD spectral split strictly to correlated tag pairs (|r| >= 0.15)
                r_sw = abs(float(spec.submatrix([s0], [w0])[0, 0]))
                if r_sw < 0.15:
                    continue
                c1 = _mk_sharp_comp(s0, ms0)
                c2 = _mk_sharp_comp(w0, mw0)
                ko = [j for j in range(len(best["alphas"])) if j != li]
                al0 = [best["alphas"][j] for j in ko] + [c1[0], c2[0]]
                mu0 = [best["mus"][j] for j in ko] + [c1[1], c2[1]]
                m20 = [best["mu2s"][j] for j in ko] + [c1[2], c2[2]]
                v0 = [best["vs"][j] for j in ko] + [c1[3], c2[3]]
                lb0 = [best["lbfs"][j] for j in ko] + [c1[4], c2[4]]
                lv0 = [best["lbf_vars"][j] for j in ko] + [c1[5], c2[5]]
                cand = _polish_ibss_candidate(
                    spec, uz, z_eff, lp, log_prior_odds, lc_s1, ml2_s1, mg_s1,
                    al0, mu0, m20, v0, lb0, lv0,
                    best["sigma2"], best["s_mis"], best["tau2"], best["a_res"],
                    use_native, use_native_ser, nt, reest_once=False, reest_em=False, max_it=25,
                )
                total_iter += cand["n_iter"]
                if cand["elbo"] > best_s1["elbo"] + 1e-3:
                    best_s1 = cand
                    improved_s1 = True
                elif best["tau2"] > 1e-4:
                    cand_u = _polish_ibss_candidate(
                        spec, uz, z_eff, lp, log_prior_odds, lc_s1, ml2_s1, mg_s1,
                        al0, mu0, m20, v0, lb0, lv0,
                        best["sigma2"], best["s_mis"], best["tau2"], best["a_res"],
                        use_native, use_native_ser, nt, reest_once=False, reest_em=True, max_it=25,
                    )
                    total_iter += cand_u["n_iter"]
                    if cand_u["elbo"] > best_s1["elbo"] + 1e-3 and cand_u["tau2"] < best["tau2"]:
                        best_s1 = cand_u
                        improved_s1 = True

            # (1b) Correlated (l, m) 2D saddle swap (locked-noise exact ELBO verified)
            act_l = [i for i in range(len(best["alphas"])) if best["lbfs"][i] > log_prior_odds and best["vs"][i] > 0.0]
            if len(act_l) >= 2:
                leads_s1 = [int(np.argmax(best["alphas"][i])) for i in act_l]
                R_leads = spec.submatrix(leads_s1, leads_s1)
                for ii_a in range(len(act_l)):
                    for jj_a in range(ii_a + 1, len(act_l)):
                        if abs(float(R_leads[ii_a, jj_a])) < 0.15:
                            continue
                        li, mi = act_l[ii_a], act_l[jj_a]
                        b_o = b_sum_s1 - b_all_s1[li] - b_all_s1[mi]
                        f_o = f_sum_s1 - f_all_s1[li] - f_all_s1[mi]
                        x_lm = z_eff - f_o
                        T_o = max(0.0, float(np.dot(b_o, f_o)))
                        Vs_lm = max(best["vs"][li], best["vs"][mi])
                        Vw_lm = min(best["vs"][li], best["vs"][mi])
                        # Swap check uses only the argmax pair (s0, w0), so cut=0.01 is exact for argmax!
                        _, (s0, w0), (ms0, mw0), _ = pruned_pair_kernel(
                            x_lm, max(1.0, s2_bg_s1), phi_s1 * T_o, phi_s1, spec, l_score_s1,
                            Vs_lm, Vw_lm, lp_pair_s1, block_scale=0.0, cut=0.01, use_native=use_native,
                        )
                        if s0 < 0 or w0 < 0 or {s0, w0} == {leads_s1[ii_a], leads_s1[jj_a]}:
                            continue
                        c1 = _mk_sharp_comp(s0, ms0)
                        c2 = _mk_sharp_comp(w0, mw0)
                        ko = [j for j in range(len(best["alphas"])) if j not in (li, mi)]
                        al0 = [best["alphas"][j] for j in ko] + [c1[0], c2[0]]
                        mu0 = [best["mus"][j] for j in ko] + [c1[1], c2[1]]
                        m20 = [best["mu2s"][j] for j in ko] + [c1[2], c2[2]]
                        v0 = [best["vs"][j] for j in ko] + [c1[3], c2[3]]
                        lb0 = [best["lbfs"][j] for j in ko] + [c1[4], c2[4]]
                        lv0 = [best["lbf_vars"][j] for j in ko] + [c1[5], c2[5]]
                        cand = _polish_ibss_candidate(
                            spec, uz, z_eff, lp, log_prior_odds, lc_s1, ml2_s1, mg_s1,
                            al0, mu0, m20, v0, lb0, lv0,
                            best["sigma2"], best["s_mis"], best["tau2"], best["a_res"],
                            use_native, use_native_ser, nt, reest_once=False, reest_em=False, max_it=25,
                        )
                        total_iter += cand["n_iter"]
                        if cand["elbo"] > best_s1["elbo"] + 1e-3:
                            best_s1 = cand
                            improved_s1 = True

            if not improved_s1:
                break
            best = _polish_ibss_candidate(
                spec, uz, z_eff, lp, log_prior_odds, lc_s1, ml2_s1, mg_s1,
                best_s1["alphas"], best_s1["mus"], best_s1["mu2s"], best_s1["vs"], best_s1["lbfs"], best_s1["lbf_vars"],
                best_s1["sigma2"], best_s1["s_mis"], best_s1["tau2"], best_s1["a_res"],
                use_native, use_native_ser, nt, reest_once=True, reest_em=False, max_it=15,
            )
            total_iter += best["n_iter"]
            n_refines += 1

    alphas = list(best["alphas"])
    mus = list(best["mus"])
    mu2s = list(best["mu2s"])
    lbf_vars = list(best["lbf_vars"])
    lbfs = list(best["lbfs"])
    vs = list(best["vs"])
    sigma2 = best["sigma2"]
    s_mis = best["s_mis"]
    tau2 = best["tau2"]
    a_res_final = best["a_res"]

    elbo_final = float(best["elbo"])
    # Exact 1-pass symmetric marginalized LD-mismatch SER for multi-component loci under LD mismatch:
    # For component l, partial residual r_{-l} = z - R_eff b_{-l} carries irreducible LD-mismatch
    # uncertainty Delta b_{-l} with per-mode variance c_0 * lam^2 * sum_{m != l} q_m (u_k^T b_m)^2.
    if len(alphas) >= 2 and s_mis > 0.0:
        tol_m = max(1e-6 * max(1e-12, float(np.max(lam)) if lam.size > 0 else float(spec.lam_tail)), max(0.0, -spec.lam_min_raw))
        lc_m = np.where((lam > tol_m) | spec.is_isolated, lam, 0.0)
        ml2_m = (float(np.sum(lc_m * lc_m)) + float(spec.n_null_implicit) * (spec.lam_tail * spec.lam_tail)) / float(max(1, spec.p))
        mg_m = (float(np.sum((4.0 * lc_m) / ((1.0 + lc_m) * (1.0 + lc_m)))) + float(spec.n_null_implicit) * ((4.0 * spec.lam_tail) / ((1.0 + spec.lam_tail) * (1.0 + spec.lam_tail)))) / float(max(1, spec.p))
        lh_m, lht_m, c0_m = _effective_mean_spectrum(spec, lc_m, sigma2, s_mis, tau2, a_res_final, ml2_m, mg_m)
        if c0_m > 0.0:
            dv_m = spectral_variance(lc_m, sigma2, s_mis, tau2, a_res=a_res_final)
            dv_m = apply_isolated_ld_variance(spec, dv_m, lc_m, uz, sigma2, s_mis, z_vec=z_eff, a_res=a_res_final)
            dt_m = spectral_variance_scalar(spec.lam_tail, sigma2, s_mis, tau2, a_res=a_res_final) if spec.is_thin else 1.0
            inv_dt_m = (1.0 / dt_m) if spec.is_thin else 0.0
            use_r_m = bool(spec.is_thin and lht_m > 0.0)
            l2_m = lc_m * lc_m
            ubs_m = [spec.ut_sparse_matvec(al, mu) for al, mu in zip(alphas, mus)]
            qa_m = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(vs, lbfs)]
            ub2_m = [ub_l * ub_l for ub_l in ubs_m]
            cpl_m = (lc_m > 0.0) & (~spec.is_isolated)
            if int(np.sum(cpl_m)) >= 2:
                ub2_pooled, _ = matern32_pool_log_lam(
                    lc_m[cpl_m], [u2[cpl_m] for u2 in ub2_m], use_native=use_native,
                )
                for idx_u, u2p in enumerate(ub2_pooled):
                    u2_new = ub2_m[idx_u].copy()
                    u2_new[cpl_m] = u2p
                    ub2_m[idx_u] = u2_new
            ub_sum_m = np.zeros_like(uz)
            ub2_gsum_m = np.zeros_like(uz)
            for ql_m, ub_l, ub2_l in zip(qa_m, ubs_m, ub2_m):
                ub_sum_m += ub_l
                if ql_m > 0.0:
                    ub2_gsum_m += ql_m * ub2_l
            ur_m = uz - lh_m * ub_sum_m
            if use_r_m:
                r_m = z_eff.copy()
                for al_l, mu_l in zip(alphas, mus):
                    r_m -= _sparse_reff_matvec(spec, al_l, mu_l, lc_m, lh_m, lht_m, c0_m)
            else:
                r_m = None
            av_base: np.ndarray | None = None
            n_al, n_mu, n_mu2, n_lv, n_lb, n_v, n_nk = [], [], [], [], [], [], []
            post_c0_changed = False
            for l_idx in range(len(alphas)):
                ub_l = ubs_m[l_idx]
                ub2_o = np.maximum(0.0, ub2_gsum_m - qa_m[l_idx] * ub2_m[l_idx])
                dd_l = (c0_m * l2_m) * ub2_o
                if dd_l.size == 0 or float(np.max(dd_l / dv_m)) <= 1e-12:
                    if vs[l_idx] > 0.0:
                        if av_base is None:
                            av_base = spec.a_diag(lh_m, 1.0 / dv_m, inv_dt_m, lam_tail_eff=lht_m)
                        n_al.append(alphas[l_idx])
                        n_mu.append(mus[l_idx])
                        n_mu2.append(mu2s[l_idx])
                        n_lv.append(lbf_vars[l_idx])
                        n_lb.append(lbfs[l_idx])
                        n_v.append(vs[l_idx])
                        n_nk.append(_ser_neg_kl_exact(alphas[l_idx], mus[l_idx], mu2s[l_idx], vs[l_idx], lp, a_used=av_base))
                    else:
                        post_c0_changed = True
                    continue
                post_c0_changed = True
                ur_l = ur_m + lh_m * ub_l
                inv_dl = 1.0 / (dv_m + dd_l)
                av_l = spec.a_diag(lh_m, inv_dl, inv_dt_m, lam_tail_eff=lht_m)
                if use_r_m and r_m is not None:
                    r_l = r_m + _sparse_reff_matvec(spec, alphas[l_idx], mus[l_idx], lc_m, lh_m, lht_m, c0_m)
                    c_l = spec.c_matvec(r_l, ur_l, lh_m, inv_dl, inv_dt_m, lam_tail_eff=lht_m)
                else:
                    c_l = spec.u_matvec((lh_m * inv_dl) * ur_l)
                al_n, mu_n, mu2_n, lv_n, lm_n, vl_n = _ser_step(av_l, c_l, lp, use_native=use_native_ser, n_threads=nt)
                if vl_n > 0.0:
                    n_al.append(al_n)
                    n_mu.append(mu_n)
                    n_mu2.append(mu2_n)
                    n_lv.append(lv_n)
                    n_lb.append(lm_n)
                    n_v.append(vl_n)
                    n_nk.append(_ser_neg_kl_exact(al_n, mu_n, mu2_n, vl_n, lp, a_used=av_l))
            alphas, mus, mu2s, lbf_vars, lbfs, vs = n_al, n_mu, n_mu2, n_lv, n_lb, n_v
            if post_c0_changed:
                qa_post = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(vs, lbfs)]
                q_post, _, qt_post, _ = _compute_expected_spectral_energy_thin(
                    spec, lh_m, uz, z_eff, alphas, mus, mu2s,
                    lam_clean=lc_m, lam_hat_tail=lht_m, c0=c0_m, q_active=qa_post,
                )
                elbo_final = _compute_exact_elbo(
                    lam, q_post, dv_m, n_nk, vs, log_prior_odds,
                    n_null_implicit=spec.n_null_implicit, q_null_implicit=qt_post,
                    d_tail=dt_m, lbfs=lbfs,
                )

    tol_m1 = max(1e-6 * max(1e-12, float(np.max(lam)) if lam.size > 0 else float(spec.lam_tail)), max(0.0, -spec.lam_min_raw))
    lc_m1 = np.where((lam > tol_m1) | spec.is_isolated, lam, 0.0)
    ml2_m1 = (float(np.sum(lc_m1 * lc_m1)) + float(spec.n_null_implicit) * (spec.lam_tail * spec.lam_tail)) / float(max(1, spec.p))
    mg_m1 = (float(np.sum((4.0 * lc_m1) / ((1.0 + lc_m1) * (1.0 + lc_m1)))) + float(spec.n_null_implicit) * ((4.0 * spec.lam_tail) / ((1.0 + spec.lam_tail) * (1.0 + spec.lam_tail)))) / float(max(1, spec.p))

    # M1: Mismatch-specific trust-weighted LD-free placement (dense / FactoredLD / thin path)
    if alphas:
        s2_bg_m1, sig_mis_m1, matched_var_m1 = _mismatch_variance_decomp(
            sigma2, s_mis, tau2, a_res_final, mg_m1, ml2_m1,
        )
        if sig_mis_m1 > 1e-12:
            qa_m1 = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(vs, lbfs)]
            b_all_m1 = [ql * al_l * mu_l for ql, al_l, mu_l in zip(qa_m1, alphas, mus)]
            f_all_m1 = [_sparse_rmatvec(spec, ql * al_l, mu_l) for ql, al_l, mu_l in zip(qa_m1, alphas, mus)]
            b_sum_m1 = np.zeros(p, dtype=np.float64)
            f_sum_m1 = np.zeros(p, dtype=np.float64)
            comp_var_m1: list[float] = []
            for ql, al_l, mu2_l, bl, fl in zip(qa_m1, alphas, mu2s, b_all_m1, f_all_m1):
                b_sum_m1 += bl
                f_sum_m1 += fl
                comp_var_m1.append(max(0.0, ql * float(np.sum(al_l * mu2_l)) - float(np.dot(bl, fl))))
            sum_cv_m1 = float(sum(comp_var_m1))
            T_tot_m1 = max(0.0, float(np.dot(b_sum_m1, f_sum_m1)) + sum_cv_m1)
            if T_tot_m1 > 1e-12:
                phi_mis_m1 = sig_mis_m1 / T_tot_m1
                trust_m1 = matched_var_m1 / (matched_var_m1 + sig_mis_m1)
                lh_m1, lht_m1, c0_m1 = _effective_mean_spectrum(spec, lc_m1, sigma2, s_mis, tau2, a_res_final, ml2_m1, mg_m1)
                dv_m1 = spectral_variance(lc_m1, sigma2, s_mis, tau2, a_res=a_res_final)
                dv_m1 = apply_isolated_ld_variance(spec, dv_m1, lc_m1, uz, sigma2, s_mis, z_vec=z_eff, a_res=a_res_final)
                dt_m1 = spectral_variance_scalar(spec.lam_tail, sigma2, s_mis, tau2, a_res=a_res_final) if spec.is_thin else 1.0
                inv_dt_m1 = (1.0 / dt_m1) if spec.is_thin else 0.0
                inv_dv_m1 = 1.0 / dv_m1
                av_w_m1 = spec.a_diag(lh_m1, inv_dv_m1, inv_dt_m1, lam_tail_eff=lht_m1 if c0_m1 != 0.0 else None)
                use_r_m1 = bool(spec.is_thin and lht_m1 > 0.0)
                ubs_m1 = [spec.ut_sparse_matvec(al_l, mu_l) for al_l, mu_l in zip(alphas, mus)]
                ur_w_sum = uz - lh_m1 * sum(ubs_m1)
                if use_r_m1:
                    r_w_sum = z_eff.copy()
                    reff_m1 = [_sparse_reff_matvec(spec, al_l, mu_l, lc_m1, lh_m1, lht_m1, c0_m1) for al_l, mu_l in zip(alphas, mus)]
                    for rf_l in reff_m1:
                        r_w_sum -= rf_l
                else:
                    r_w_sum = None
                    reff_m1 = []
                wv_m1 = lh_m1 * inv_dv_m1
                n_al_1, n_mu_1, n_mu2_1, n_lv_1, n_lb_1, n_v_1, n_nk_1 = [], [], [], [], [], [], []
                for l_idx in range(len(alphas)):
                    b_o = b_sum_m1 - b_all_m1[l_idx]
                    f_o = f_sum_m1 - f_all_m1[l_idx]
                    T_o = max(0.0, float(np.dot(b_o, f_o)) + (sum_cv_m1 - comp_var_m1[l_idx]))
                    r_l = z_eff - f_o
                    kap_l = s2_bg_m1 + trust_m1 * max(0.0, tau2) * ml2_m1 + phi_mis_m1 * T_o
                    aF_l = np.full(p, 1.0 / max(kap_l, 1e-12), dtype=np.float64)
                    cF_l = r_l * aF_l
                    ur_l = ur_w_sum + lh_m1 * ubs_m1[l_idx]
                    if use_r_m1 and r_w_sum is not None:
                        cW_l = spec.c_matvec(r_w_sum + reff_m1[l_idx], ur_l, lh_m1, inv_dv_m1, inv_dt_m1, lam_tail_eff=lht_m1 if c0_m1 != 0.0 else None)
                    else:
                        cW_l = spec.u_matvec(wv_m1 * ur_l)
                    a_bl = trust_m1 * av_w_m1 + (1.0 - trust_m1) * aF_l
                    c_bl = trust_m1 * cW_l + (1.0 - trust_m1) * cF_l
                    al_n, mu_n, mu2_n, lv_n, lm_n, vl_n, a_u = _ser_step_target_lbf(
                        a_bl, c_bl, lp, lbfs[l_idx], log_prior_odds, use_native_ser, nt,
                    )
                    if vl_n > 0.0:
                        n_al_1.append(al_n)
                        n_mu_1.append(mu_n)
                        n_mu2_1.append(mu2_n)
                        n_lv_1.append(lv_n)
                        n_lb_1.append(lm_n)
                        n_v_1.append(vl_n)
                        n_nk_1.append(_ser_neg_kl_exact(al_n, mu_n, mu2_n, vl_n, lp, a_used=a_u))
                    elif vs[l_idx] > 0.0:
                        n_al_1.append(alphas[l_idx])
                        n_mu_1.append(mus[l_idx])
                        n_mu2_1.append(mu2s[l_idx])
                        n_lv_1.append(lbf_vars[l_idx])
                        n_lb_1.append(lbfs[l_idx])
                        n_v_1.append(vs[l_idx])
                        n_nk_1.append(_ser_neg_kl_exact(alphas[l_idx], mus[l_idx], mu2s[l_idx], vs[l_idx], lp, a_used=None))
                alphas, mus, mu2s, lbf_vars, lbfs, vs = n_al_1, n_mu_1, n_mu2_1, n_lv_1, n_lb_1, n_v_1
                lp_pair_m1 = _clean_pair_log_prior(lp, outlier_prob)
                l_score_m1 = _ld_score_diag(spec, lc_m1)
                a0_m1 = sigma2 * s_mis
                r3a_m1_changed = False

                # R3A Stage 3: Exact Joint (l, m) 2-Effect Pair Sweeps under LD mismatch
                if _m1_joint_pair_sweeps(
                    spec, z_eff, lp, lp_pair_m1, log_prior_odds,
                    alphas, mus, mu2s, lbf_vars, lbfs, vs,
                    s2_bg_m1, tau2, ml2_m1, phi_mis_m1, trust_m1,
                    float(np.mean(av_w_m1)), l_score_m1, use_native,
                ):
                    r3a_m1_changed = True

                if r3a_m1_changed:
                    lh_m1, lht_m1, c0_m1 = _effective_mean_spectrum(spec, lc_m1, sigma2, s_mis, tau2, a_res_final, ml2_m1, mg_m1)
                    dv_m1 = spectral_variance(lc_m1, sigma2, s_mis, tau2, a_res=a_res_final)
                    dv_m1 = apply_isolated_ld_variance(spec, dv_m1, lc_m1, uz, sigma2, s_mis, z_vec=z_eff, a_res=a_res_final)
                    dt_m1 = spectral_variance_scalar(spec.lam_tail, sigma2, s_mis, tau2, a_res=a_res_final) if spec.is_thin else 1.0
                    n_nk_1 = [_ser_neg_kl_exact(al_l, mu_l, mu2_l, vl_l, lp, a_used=None) for al_l, mu_l, mu2_l, vl_l in zip(alphas, mus, mu2s, vs)]
                qa_m1_post = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(vs, lbfs)]
                q_m1_post, _, qt_m1_post, _ = _compute_expected_spectral_energy_thin(
                    spec, lh_m1, uz, z_eff, alphas, mus, mu2s,
                    lam_clean=lc_m1, lam_hat_tail=lht_m1, c0=c0_m1, q_active=qa_m1_post,
                )
                elbo_final = _compute_exact_elbo(
                    lam, q_m1_post, dv_m1, n_nk_1, vs, log_prior_odds,
                    n_null_implicit=spec.n_null_implicit, q_null_implicit=qt_m1_post,
                    d_tail=dt_m1, lbfs=lbfs,
                )

    if alphas:
        keep_pos = [i for i, vl in enumerate(vs) if vl > 0.0]
        if len(keep_pos) < len(alphas):
            alphas = [alphas[i] for i in keep_pos]
            mus = [mus[i] for i in keep_pos]
            mu2s = [mu2s[i] for i in keep_pos]
            lbf_vars = [lbf_vars[i] for i in keep_pos]
            lbfs = [lbfs[i] for i in keep_pos]
            vs = [vs[i] for i in keep_pos]

    # Sort components deterministically by descending lbf
    if alphas:
        order = sorted(range(len(alphas)), key=lambda i: (-lbfs[i], -vs[i]))
        alphas = [alphas[i] for i in order]
        mus = [mus[i] for i in order]
        mu2s = [mu2s[i] for i in order]
        lbf_vars = [lbf_vars[i] for i in order]
        lbfs = [lbfs[i] for i in order]
        vs = [vs[i] for i in order]

    q_active = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(vs, lbfs)]
    if alphas:
        alpha_arr = np.stack(alphas, axis=0)
        mu_arr = np.stack(mus, axis=0)
        mu2_arr = np.stack(mu2s, axis=0)
        lbf_var_arr = np.stack(lbf_vars, axis=0)
        lbf_arr = np.array(lbfs, dtype=np.float64)
        qa_arr = np.array(q_active, dtype=np.float64)[:, None]
        pip = np.clip(1.0 - np.prod(1.0 - np.clip(qa_arr * alpha_arr, 0.0, 1.0), axis=0), 0.0, 1.0)
        beta_mean = np.sum(qa_arr * alpha_arr * mu_arr, axis=0)
    else:
        alpha_arr = np.zeros((0, p), dtype=np.float64)
        mu_arr = np.zeros((0, p), dtype=np.float64)
        mu2_arr = np.zeros((0, p), dtype=np.float64)
        lbf_var_arr = np.zeros((0, p), dtype=np.float64)
        lbf_arr = np.zeros(0, dtype=np.float64)
        pip = _k0_smooth_ranking_pip(
            z_eff, lp, log_prior_odds, sigma2, s_mis, tau2, a_res_final,
            mg_m1, ml2_m1, use_native_ser, nt,
        )
        beta_mean = np.zeros(p, dtype=np.float64)

    css = _extract_credible_sets(spec, alphas, lbfs, vs, q_active, coverage, log_prior_odds)

    diag = {
        "m_eff": float(spec.m_eff),
        "rank_pos": int(spec.rank_pos),
        "lam_min_raw": float(spec.lam_min_raw),
        "n_components": int(len(alphas)),
        "n_cs": int(len(css)),
        "a_res": float(a_res_final),
        "s_rob_loo": float(s_rob),
        "sigma2_rob_init": float(s2_rob),
        "log_bf_repair": float(log_bf_rep),
        "n_refines": int(n_refines),
        "n_flagged_flip": int(np.sum(flip_prob > 0.5)),
        "n_flagged_outlier": int(np.sum(outlier_prob > 0.5)),
        "max_prior_var": float(max(vs)) if vs else 0.0,
        "log_prior_odds": float(log_prior_odds),
        "n": float(n) if n is not None else None,
    }
    if spec._ld_op is not None and not isinstance(spec._ld_op, FactoredLD):
        diag["sparse_ritz_residual"] = float(spec.ritz_residual)
        diag["sparse_rank_stop_reason"] = str(spec.rank_stop_reason)
        if spec.rank_memory_capped:
            diag["sparse_rank_memory_capped"] = True
    res_out = FineMapResult(
        pip=pip,
        alpha=alpha_arr,
        mu=mu_arr,
        mu2=mu2_arr,
        lbf=lbf_arr,
        lbf_variable=lbf_var_arr,
        credible_sets=css,
        prior_weights=prior_weights,
        beta_mean=beta_mean,
        sigma2=float(sigma2),
        s_mismatch=float(s_mis),
        tau2_inf=float(tau2),
        outlier_prob=np.clip(outlier_prob, 0.0, 1.0),
        flip_prob=np.clip(flip_prob, 0.0, 1.0),
        elbo=float(np.clip(elbo_final, -1e300, 1e300)) if math.isfinite(elbo_final) else (-1e300 if elbo_final < 0 else 0.0),
        converged=bool(best["converged"]),
        n_iter=int(total_iter),
        diagnostics=diag,
    )
    return (res_out, (uz_raw, clean_init_box[0][0], clean_init_box[0][1])) if (_return_clean_init and clean_init_box) else res_out


def _fit_ard_logistic_weights(
    A_list: list[np.ndarray],
    pip_list: list[np.ndarray],
    resp_list: list[list[tuple[float, np.ndarray]]] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Empirical-Bayes MacKay ARD + multiplicity-adjusted Laplace-BMA functional prior."""
    n_loci = len(A_list)
    q = A_list[0].shape[1] if n_loci > 0 else 0
    if q == 0:
        lps = [np.full(A.shape[0], -math.log(A.shape[0]), dtype=np.float64) for A in A_list]
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), lps

    A_cat = np.vstack([np.asarray(A, dtype=np.float64) for A in A_list])
    mean_f = np.mean(A_cat, axis=0)
    std_f = np.std(A_cat, axis=0)
    active = std_f > 1e-12
    safe_std = np.where(active, std_f, 1.0)
    A_std = [(np.asarray(A, dtype=np.float64) - mean_f[None, :]) / safe_std[None, :] for A in A_list]

    locus_w = np.zeros(n_loci, dtype=np.float64)
    emp_feat = np.zeros(q, dtype=np.float64)
    tot_w = 0.0
    if resp_list is not None:
        for b, rs in enumerate(resp_list):
            for wf, al in rs:
                if wf > 1e-4:
                    locus_w[b] += float(wf)
                    emp_feat += float(wf) * (al @ A_std[b])
                    tot_w += float(wf)
    else:
        for b, pip in enumerate(pip_list):
            pp = np.clip(np.asarray(pip, dtype=np.float64), 0.0, 1.0)
            wb = float(np.sum(pp))
            if wb > 1e-4:
                locus_w[b] += wb
                emp_feat += pp @ A_std[b]
                tot_w += wb

    if tot_w < 0.5 or not np.any(active):
        lps = [np.full(A.shape[0], -math.log(A.shape[0]), dtype=np.float64) for A in A_list]
        return np.zeros(q, dtype=np.float64), np.full(q, 1e12, dtype=np.float64), lps

    used = [b for b in range(n_loci) if locus_w[b] > 0.0]
    bounds = [(-6.0, 6.0) if active[f] else (0.0, 0.0) for f in range(q)]
    theta = np.zeros(q, dtype=np.float64)
    lam = np.where(active, 1.0, 1e12)
    H_data = np.zeros((q, q), dtype=np.float64)

    for _ in range(25):
        def nll_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
            nll = -float(np.dot(emp_feat, th)) + 0.5 * float(np.sum(lam * th * th))
            exp_f = np.zeros(q, dtype=np.float64)
            for b in used:
                Ab = A_std[b]
                wb = locus_w[b]
                logits = Ab @ th
                mx = float(np.max(logits))
                ex = np.exp(logits - mx)
                se = float(np.sum(ex))
                nll += wb * (mx + math.log(max(se, 1e-300)))
                exp_f += (wb / max(se, 1e-300)) * (ex @ Ab)
            grad = exp_f - emp_feat + lam * th
            grad[~active] = 0.0
            return nll, grad

        opt = minimize(
            nll_grad, theta, method="L-BFGS-B", jac=True, bounds=bounds,
            options={"ftol": 1e-11, "gtol": 1e-7, "maxiter": 40},
        )
        theta = opt.x.copy()
        H_data = np.zeros((q, q), dtype=np.float64)
        for b in used:
            Ab = A_std[b]
            wb = locus_w[b]
            logits = Ab @ theta
            logits -= float(np.max(logits))
            ex = np.exp(logits)
            pb = ex / float(np.sum(ex))
            diff = Ab - (pb @ Ab)[None, :]
            H_data += wb * ((diff * pb[:, None]).T @ diff)
        H = H_data + np.diag(lam)
        try:
            cov = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            cov = np.linalg.pinv(H)
        diag_cov = np.maximum(np.diag(cov), 1e-12)
        lam_new = np.where(active, 1.0 / np.maximum(theta * theta + diag_cov, 1e-6), 1e12)
        lam_new = np.clip(lam_new, 1e-4, 1e12)
        if float(np.max(np.abs(np.log(lam_new) - np.log(lam)))) < 1e-3:
            lam = lam_new
            break
        lam = lam_new

    q_act = int(np.sum(active))
    log_odds_prior = math.log(max(1.0, float(q_act)))
    H_diag = np.maximum(np.diag(H_data), 1e-12)
    theta_bma = np.zeros(q, dtype=np.float64)
    for f in range(q):
        if not active[f] or lam[f] > 1e6:
            continue
        hd = float(H_diag[f])
        vf = 1.0 / float(lam[f])
        zf2 = (theta[f] * theta[f]) * ((hd + lam[f]) ** 2) / hd
        lbf_f = 0.5 * (zf2 * (hd * vf) / (1.0 + hd * vf) - math.log(1.0 + hd * vf))
        theta_bma[f] = sigmoid(lbf_f - log_odds_prior) * theta[f]

    theta_bma = np.clip(theta_bma, -6.0, 6.0)
    theta_raw = np.where(active, theta_bma / safe_std, 0.0)
    lps: list[np.ndarray] = []
    for Ab in A_std:
        sc = np.clip(Ab @ theta_bma, -15.0, 15.0)
        lps.append(sc - logsumexp_1d(sc))
    return theta_raw, lam, lps

def _resolve_z_and_beta_scale(
    z: np.ndarray | None,
    beta: np.ndarray | None,
    se: np.ndarray | None,
    n: float | np.ndarray | None,
    af: np.ndarray | None,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """Resolve z-scores from (z, beta, se) and run the TD-028 beta/SE scale sanity guard when beta/se are provided."""
    if beta is None and se is None:
        if z is None:
            raise ValueError("Either z or both beta and se must be provided")
        return z, None
    if beta is None or se is None:
        raise ValueError("Both beta and se must be provided together")
    b_arr = np.asarray(beta, dtype=np.float64)
    se_arr = np.asarray(se, dtype=np.float64)
    if b_arr.ndim != 1 or b_arr.size == 0 or not np.all(np.isfinite(b_arr)):
        raise ValueError("beta must be a non-empty 1D array of finite numbers")
    if se_arr.shape != b_arr.shape or not np.all(np.isfinite(se_arr)) or np.any(se_arr <= 0.0):
        raise ValueError("se must match beta shape and contain strictly positive finite numbers")
    z_use = (b_arr / se_arr) if z is None else np.asarray(z, dtype=np.float64)
    if z_use.shape != b_arr.shape or not np.all(np.isfinite(z_use)):
        raise ValueError("z must match beta/se shape and contain finite numbers")
    scale_info: dict[str, Any] | None = None
    if n is not None:
        scale_info = check_beta_scale(b_arr, n, se=se_arr, z=z_use, af=af, warn=True)
    elif z is not None:
        z_bs = b_arr / se_arr
        info_m = (np.abs(z_use) > 1e-6) & (np.abs(b_arr) > 0.0)
        if np.any(info_m):
            rel_err = float(np.median(np.abs(z_bs[info_m] - z_use[info_m]) / np.maximum(1.0, np.abs(z_use[info_m]))))
            if rel_err > 0.1:
                raise ValueError(
                    f"Inconsistent beta/se vs z summary statistics (median relative diff {rel_err:.3f} > 0.1)"
                )
    return z_use, scale_info


def _attach_beta_scale_diag(res: FineMapResult, scale_info: dict[str, Any] | None) -> None:
    if scale_info is not None:
        res.diagnostics["beta_scale"] = scale_info["scale"]
        if math.isfinite(scale_info["median_ratio"]):
            res.diagnostics["beta_scale_median_ratio"] = float(scale_info["median_ratio"])
        if math.isfinite(scale_info["max_distortion_factor"]):
            res.diagnostics["beta_scale_max_distortion"] = float(scale_info["max_distortion_factor"])


def finemap(
    z: np.ndarray | None,
    R: np.ndarray,
    n: float | np.ndarray | None = None,
    annotations: np.ndarray | None = None,
    coverage: float = 0.95,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
    *,
    beta: np.ndarray | None = None,
    se: np.ndarray | None = None,
    af: np.ndarray | None = None,
) -> FineMapResult:
    """Zero-tuning-knob single-locus fine-mapping via spectral-tempered dynamic SuSiE.

    Parameters
    ----------
    n : float | np.ndarray | None, optional
        Optional GWAS sample size. A positive finite scalar (or constant length-``p`` vector)
        is recorded as metadata with bit-for-bit identical inference to ``n=None``; a varying
        length-``p`` vector of per-variant sample sizes activates exact raw-scale matrix-free
        meta-analysis covariance modeling ``z = D R b + eta, Cov(eta) = R * M``.
    beta, se, af : np.ndarray | None, optional
        Optional per-variant effect estimates, standard errors, and allele frequencies.
        When ``beta`` and ``se`` are provided, ``z`` defaults to ``beta / se`` if ``z`` is
        ``None`` and, when ``n`` is given, the dimensionless ``(|beta| / |z|) * sqrt(n)``
        scale guard flags 1-SD genotype-standardized vs per-allele summary statistics.
    """
    validate_runtime_args(device, backend, n_threads)
    n = validate_optional_n(n, allow_vector=True)
    if not (np.isfinite(float(coverage)) and 0.0 < float(coverage) < 1.0):
        raise ValueError(f"coverage must be in (0, 1), got {coverage}")
    z_use, scale_info = _resolve_z_and_beta_scale(z, beta, se, n, af)
    res = _solve_single_locus(z_use, R, log_pi=None, coverage=float(coverage), n=n, device=device, backend=backend, n_threads=n_threads)
    if annotations is not None:
        A = np.asarray(annotations, dtype=np.float64)
        if A.ndim == 1:
            A = A[:, None]
        if A.shape[0] != res.pip.shape[0]:
            raise ValueError(f"annotations rows {A.shape[0]} != len(z) {res.pip.shape[0]}")
        if not np.all(np.isfinite(A)):
            raise ValueError("annotations contain non-finite values")
        if A.shape[1] > 0:
            _, R_val = validate_z_R(z_use, R)
            spec_ann = prepare_spectral_ld(R_val, device=device, n_threads=n_threads)
            # 2 EM iterations of single-locus ARD empirical Bayes
            for _ in range(2):
                _, _, lps = _fit_ard_logistic_weights([A], [res.pip])
                res = _solve_single_locus(z_use, spec_ann, log_pi=lps[0], coverage=float(coverage), n=n, device=device, backend=backend, n_threads=n_threads)
    _attach_beta_scale_diag(res, scale_info)
    return res


def finemap_batch(
    loci: list[dict[str, Any]],
    coverage: float = 0.95,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
) -> dict[str, Any]:
    """Batch fine-mapping with joint ARD empirical-Bayes functional prior learning."""
    validate_runtime_args(device, backend, n_threads)
    if not (np.isfinite(float(coverage)) and 0.0 < float(coverage) < 1.0):
        raise ValueError(f"coverage must be in (0, 1), got {coverage}")
    resolved_z: list[np.ndarray] = []
    scale_infos: list[dict[str, Any] | None] = []
    for i, loc in enumerate(loci):
        if not isinstance(loc, dict) or "R" not in loc or ("z" not in loc and ("beta" not in loc or "se" not in loc)):
            raise ValueError(f"loci[{i}] must be a dict containing 'z' (or 'beta' and 'se') and 'R'")
        n_loc = validate_optional_n(loc.get("n"), name=f"loci[{i}]['n']", allow_vector=True)
        z_loc, sc_loc = _resolve_z_and_beta_scale(
            loc.get("z"), loc.get("beta"), loc.get("se"), n_loc, loc.get("af"),
        )
        resolved_z.append(z_loc)
        scale_infos.append(sc_loc)
    if len(loci) == 0:
        return {"results": [], "annotation_weights": None, "annotation_enrichment": None, "diagnostics": {"n_loci": 0}}

    ann_flags = ["annotations" in loc and loc["annotations"] is not None for loc in loci]
    any_ann = any(ann_flags)
    results = []
    for loc, z_loc, sc_loc in zip(loci, resolved_z, scale_infos):
        r_loc = _solve_single_locus(
            z_loc, loc["R"], log_pi=None, coverage=float(coverage), n=loc.get("n"),
            device=device, backend=backend, n_threads=n_threads,
        )
        _attach_beta_scale_diag(r_loc, sc_loc)
        results.append(r_loc)

    if not any_ann:
        return {
            "results": results,
            "annotation_weights": None,
            "annotation_enrichment": None,
            "diagnostics": {"n_loci": len(loci), "em_iters": 0, "has_annotations": False},
        }

    ann_indices = [i for i, flag in enumerate(ann_flags) if flag]
    if len(ann_indices) < len(loci):
        n_miss = len(loci) - len(ann_indices)
        warnings.warn(
            f"finemap_batch: {n_miss} of {len(loci)} loci omit 'annotations'; "
            f"fitting ARD weights on the {len(ann_indices)} annotated loci and applying a uniform prior to unannotated loci.",
            UserWarning,
            stacklevel=2,
        )

    A_list = []
    for idx in ann_indices:
        loc = loci[idx]
        r = results[idx]
        A = np.asarray(loc["annotations"], dtype=np.float64)
        if A.ndim == 1:
            A = A[:, None]
        if A.shape[0] != r.pip.shape[0]:
            raise ValueError("annotations row count mismatch in finemap_batch")
        if not np.all(np.isfinite(A)):
            raise ValueError("annotations contain non-finite values")
        A_list.append(A)

    q = A_list[0].shape[1]
    theta = np.zeros(q, dtype=np.float64)
    lam_ard = np.full(q, 1e6, dtype=np.float64)
    em_iters = 0

    if q == 0:
        return {"results": results, "annotation_weights": [], "annotation_enrichment": [], "diagnostics": {"n_loci": int(len(loci)), "n_annotations": 0, "em_iters": 0, "has_annotations": True, "max_abs_weight": 0.0, "min_ard_precision": 0.0}}
    if any(A.shape[1] != q for A in A_list):
        raise ValueError("annotations column count mismatch across loci in finemap_batch")
    lps_unif = [
        np.full(results[idx].pip.shape[0], -math.log(results[idx].pip.shape[0]), dtype=np.float64)
        for idx in ann_indices
    ]
    lps_prev = lps_unif
    for em_iters in range(1, 5):
        pips = [results[idx].pip for idx in ann_indices]
        resps = []
        for idx in ann_indices:
            r = results[idx]
            m_eff = float(r.diagnostics.get("m_eff", max(1.0, float(r.pip.shape[0]))))
            lo = math.log(1.0 + m_eff)
            resps.append([(sigmoid(float(r.lbf[k]) - lo), r.alpha[k]) for k in range(r.alpha.shape[0])])
        theta, lam_ard, lps = _fit_ard_logistic_weights(A_list, pips, resp_list=resps)
        # Unit-invariant log-prior criteria (invariant under arbitrary positive column rescaling of A)
        max_shift_unif = max(float(np.max(np.abs(lp - lu))) for lp, lu in zip(lps, lps_unif))
        if max_shift_unif < 1e-4:
            # All annotations shrunk cleanly to zero by ARD evidence; exact uniform prior
            break
        for idx, lp in zip(ann_indices, lps):
            loc = loci[idx]
            r_loc = _solve_single_locus(
                resolved_z[idx], loc["R"], log_pi=lp, coverage=float(coverage), n=loc.get("n"), device=device, backend=backend, n_threads=n_threads
            )
            _attach_beta_scale_diag(r_loc, scale_infos[idx])
            results[idx] = r_loc
        max_dlp = max(float(np.max(np.abs(lp - lpp))) for lp, lpp in zip(lps, lps_prev))
        if max_dlp < 1e-4:
            break
        lps_prev = lps

    return {
        "results": results,
        "annotation_weights": theta.tolist(),
        "annotation_enrichment": np.exp(np.clip(theta, -15.0, 15.0)).tolist(),
        "diagnostics": {
            "n_loci": int(len(loci)),
            "n_annotations": int(q),
            "em_iters": int(em_iters),
            "has_annotations": True,
            "max_abs_weight": float(np.max(np.abs(theta))) if q else 0.0,
            "min_ard_precision": float(np.min(lam_ard)) if q else 0.0,
        },
    }
