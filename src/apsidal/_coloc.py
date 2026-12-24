"""Overlap-adjusted empirical-Bayes multi-trait colocalization."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.sparse.linalg import LinearOperator

from . import _native
from ._finemap import (
    _CHI2_1_MEDIAN,
    _SER_NATIVE_MIN_P,
    _clean_z_bayesian,
    _ser_step,
    _solve_single_locus,
    _solve_single_locus_lanczos,
)
from ._spectral import (
    SpectralLD,
    logsumexp_1d,
    prepare_spectral_ld,
    sigmoid,
    softmax_1d,
    spectral_variance,
    spectral_variance_scalar,
    validate_optional_n,
    validate_runtime_args,
    validate_z_R,
)
from ._types import ColocResult, FineMapResult


def _validate_rho(rho_overlap: float | None) -> float | None:
    if rho_overlap is None:
        return None
    if isinstance(rho_overlap, (bool, str, bytes)):
        raise ValueError("rho_overlap must be finite and in (-1, 1)")
    rv = float(rho_overlap)
    if not math.isfinite(rv) or abs(rv) >= 1.0:
        raise ValueError(f"rho_overlap must be finite and in (-1, 1), got {rho_overlap!r}")
    return rv


def _validate_open_unit(val: float, name: str) -> float:
    if isinstance(val, (bool, str, bytes)):
        raise ValueError(f"{name} must be finite and in (0, 1)")
    fv = float(val)
    if not math.isfinite(fv) or fv <= 0.0 or fv >= 1.0:
        raise ValueError(f"{name} must be finite and in (0, 1), got {val!r}")
    return fv


def _validate_pos_finite(val: float, name: str) -> float:
    if isinstance(val, (bool, str, bytes)):
        raise ValueError(f"{name} must be finite and > 0")
    fv = float(val)
    if not math.isfinite(fv) or fv <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return fv


# Bounded symmetric single-locus declared prior (used only when no batch EM is supplied)
def _default_locus_priors(
    p: int,
    n_pairs: float = 1.0,
    p1_per_snp: float = 1e-4,
    p12_frac: float = 0.05,
) -> dict[str, float]:
    p1 = float(np.clip(p * p1_per_snp, 1e-3, 0.25))
    p2 = p1
    p3 = p1 * p2
    # Divide standalone per-pair H4 prior by posterior-expected active component pairs
    # so locus-level prior probability that some pair shares a causal variant stays constant.
    p4_base = p12_frac * p1
    p4 = p4_base / max(1.0, float(n_pairs))
    p0 = max(1e-6, 1.0 - p1 - p2 - p3 - p4)
    tot = p0 + p1 + p2 + p3 + p4
    return {"p0": p0 / tot, "p1": p1 / tot, "p2": p2 / tot, "p3": p3 / tot, "p4": p4 / tot}


def _estimate_rho_overlap_lanczos(
    z1: np.ndarray,
    z2: np.ndarray,
    spec: SpectralLD,
    fit1: FineMapResult,
    fit2: FineMapResult,
) -> float:
    """Matrix-free Lanczos operator counterpart of _estimate_rho_overlap for large sparse LD."""
    lz = spec._lanczos
    assert lz is not None
    dos_lam: np.ndarray = lz["dos_lam"]
    dos_w: np.ndarray = lz["dos_w"]
    n_iso = int(lz["n_iso"])
    has_iso = n_iso > 0
    if dos_lam.size == 0 and not has_iso:
        return 0.0
    lam_max = max(1.0, float(np.max(dos_lam)) if dos_lam.size > 0 else 1.0)
    tol_pos = 1e-6 * lam_max
    m_pos = float(np.sum(dos_w[dos_lam > tol_pos])) + float(n_iso)
    if m_pos <= 3.0:
        return 0.0

    r1 = z1 - spec.rmatvec(fit1.beta_mean)
    r2 = z2 - spec.rmatvec(fit2.beta_mean)
    s2_1, s_1 = max(1e-12, fit1.sigma2), fit1.s_mismatch
    s2_2, s_2 = max(1e-12, fit2.sigma2), fit2.s_mismatch
    ar_1 = float(fit1.diagnostics.get("a_res", 0.0)) if getattr(fit1, "diagnostics", None) else 0.0
    ar_2 = float(fit2.diagnostics.get("a_res", 0.0)) if getattr(fit2, "diagnostics", None) else 0.0
    lo_p = math.log(1.0 + max(1.0, spec.m_eff))
    lp_unif = np.full(z1.shape[0], -math.log(z1.shape[0]), dtype=np.float64)
    step_cap = max(1, int(math.ceil(spec.m_eff)))

    def _inv_sqrt_pos(l: np.ndarray) -> np.ndarray:
        return np.where(l > tol_pos, 1.0 / np.sqrt(np.maximum(l, tol_pos)), 0.0)

    def _inv_pos(l: np.ndarray) -> np.ndarray:
        return np.where(l > tol_pos, 1.0 / np.maximum(l, tol_pos), 0.0)

    def _pos_proj(l: np.ndarray) -> np.ndarray:
        return (l > tol_pos).astype(np.float64)

    h_pos = spec.lanczos_diag(_pos_proj)
    hp_m = h_pos > 1e-30 * max(1.0, float(np.max(h_pos)))

    def _signal_energy_lz(r_v: np.ndarray, fit: FineMapResult, s2_v: float, s_v: float, ar_v: float) -> float:
        if fit.alpha.shape[0] > 0:
            qa_f = np.array([sigmoid(float(lm) - lo_p) for lm in fit.lbf], dtype=np.float64)[:, None]
            e_fit = float(np.sum(qa_f * fit.alpha * fit.mu2)) / s2_v
        else:
            e_fit = 0.0
        r_proj = spec.lanczos_apply(r_v, _pos_proj)
        e_mahal = float(np.dot(r_proj, spec.lanczos_apply(r_proj, _inv_pos)))
        if not math.isfinite(e_mahal) or e_mahal <= 0.0:
            return e_fit
        snp_med = float(np.median(r_v * r_v)) / _CHI2_1_MEDIAN
        if np.any(hp_m):
            y_mahal = spec.lanczos_apply(r_proj, _inv_sqrt_pos)[hp_m]
            spec_med = float(np.median((y_mahal * y_mahal) / h_pos[hp_m])) / _CHI2_1_MEDIAN
        else:
            spec_med = snp_med
        s2_p = max(1e-12, min(snp_med, spec_med), max(0.0, s2_v - ar_v) * max(0.0, 1.0 - s_v))
        a_p = np.full(r_v.shape[0], 1.0 / s2_p, dtype=np.float64)
        e_add = 0.0
        r_cur = r_v
        for st in range(step_cap):
            al_p, mu_p, mu2_p, _, lm_p, v_p = _ser_step(a_p, r_cur * a_p, lp_unif, use_native=False)
            if v_p <= 0.0 or not math.isfinite(lm_p) or (st > 0 and lm_p <= lo_p):
                break
            qa = sigmoid(lm_p - lo_p)
            r_next = r_proj - spec.lanczos_apply(spec.rmatvec(qa * al_p * mu_p), _pos_proj)
            e_next = float(np.dot(r_next, spec.lanczos_apply(r_next, _inv_pos)))
            if not math.isfinite(e_next) or e_next >= e_mahal * (1.0 - 1e-12):
                break
            e_add += qa * float(np.sum(al_p * mu2_p)) / s2_p
            if lm_p <= lo_p:
                break
            r_proj = r_next
            e_mahal = e_next
            r_cur = r_proj
        return e_fit + e_add

    eb1 = _signal_energy_lz(r1, fit1, s2_1, s_1, ar_1)
    eb2 = _signal_energy_lz(r2, fit2, s2_2, s_2, ar_2)

    def _d1(l: np.ndarray) -> np.ndarray:
        return spectral_variance(np.maximum(l, 0.0), s2_1, s_1, fit1.tau2_inf, a_res=ar_1)

    def _d2(l: np.ndarray) -> np.ndarray:
        return spectral_variance(np.maximum(l, 0.0), s2_2, s_2, fit2.tau2_inf, a_res=ar_2)

    def _f1(l: np.ndarray) -> np.ndarray:
        return np.clip((s2_1 * (1.0 - s_1) * np.maximum(l, 0.0)) / np.maximum(_d1(l), 1e-12), 0.0, 1.0)

    def _f2(l: np.ndarray) -> np.ndarray:
        return np.clip((s2_2 * (1.0 - s_2) * np.maximum(l, 0.0)) / np.maximum(_d2(l), 1e-12), 0.0, 1.0)

    def _w_fn(l: np.ndarray) -> np.ndarray:
        wm1 = np.clip(1.0 - _f1(l), 0.0, 1.0)
        wm2 = np.clip(1.0 - _f2(l), 0.0, 1.0)
        return np.where(l > tol_pos, (1.0 / (1.0 + wm1 * eb1)) * (1.0 / (1.0 + wm2 * eb2)), 0.0)

    w_dos = _w_fn(dos_lam)
    one_a = np.array([1.0], dtype=np.float64)
    w_iso = float(_w_fn(one_a)[0]) if has_iso else 0.0
    sw = float(np.dot(dos_w, w_dos)) + float(n_iso) * w_iso
    if not math.isfinite(sw) or sw <= 3.0:
        return 0.0

    h_w = spec.lanczos_diag(_w_fn)
    hp_w = h_w > 1e-30 * max(1.0, float(np.max(h_w)))
    if not np.any(hp_w):
        return 0.0
    inv_sh = 1.0 / np.sqrt(h_w[hp_w])

    def _op1(l: np.ndarray) -> np.ndarray:
        return np.sqrt(np.maximum(_w_fn(l), 0.0) / np.maximum(_d1(l), 1e-12))

    def _op2(l: np.ndarray) -> np.ndarray:
        return np.sqrt(np.maximum(_w_fn(l), 0.0) / np.maximum(_d2(l), 1e-12))

    y1 = spec.lanczos_apply(r1, _op1)[hp_w] * inv_sh
    y2 = spec.lanczos_apply(r2, _op2)[hp_w] * inv_sh
    wn_p = h_w[hp_w] / float(np.sum(h_w[hp_w]))
    rms1 = math.sqrt(max(0.0, float(np.dot(wn_p, y1 * y1))))
    rms2 = math.sqrt(max(0.0, float(np.dot(wn_p, y2 * y2))))
    if not (math.isfinite(rms1) and math.isfinite(rms2)) or rms1 < 1e-12 or rms2 < 1e-12:
        return 0.0
    c11 = y1 * y1
    c22 = y2 * y2
    c12 = y1 * y2
    v1, v2, v12 = 1.0, 1.0, 0.0
    for _ in range(40):
        det = max(1e-24, v1 * v2 - v12 * v12)
        mk = np.maximum((v2 * c11 - 2.0 * v12 * c12 + v1 * c22) / det, 0.0)
        wt = wn_p * (5.0 / (3.0 + mk))
        swt = float(np.sum(wt))
        if swt <= 1e-24:
            break
        wt /= swt
        nv1 = max(1e-12, float(np.dot(wt, c11)))
        nv2 = max(1e-12, float(np.dot(wt, c22)))
        nv12 = float(np.dot(wt, c12))
        if max(abs(nv1 - v1) / max(1.0, v1), abs(nv2 - v2) / max(1.0, v2), abs(nv12 - v12) / math.sqrt(nv1 * nv2)) < 1e-13:
            v1, v2, v12 = nv1, nv2, nv12
            break
        v1, v2, v12 = nv1, nv2, nv12
    rho_raw = float(np.clip(v12 / math.sqrt(max(1e-24, v1 * v2)), -0.95, 0.95))
    df = sw - 3.0
    zf = math.atanh(rho_raw)
    js = max(0.0, 1.0 - 1.0 / max(df * zf * zf, 1e-12))
    rho_js = math.tanh(zf * js)
    f1_bar = max(1e-12, (float(np.dot(dos_w * w_dos, _f1(dos_lam))) + float(n_iso) * w_iso * float(_f1(one_a)[0])) / sw)
    f2_bar = max(1e-12, (float(np.dot(dos_w * w_dos, _f2(dos_lam))) + float(n_iso) * w_iso * float(_f2(one_a)[0])) / sw)
    r1_m = (1.0 - f1_bar) / f1_bar
    r2_m = (1.0 - f2_bar) / f2_bar
    fid = 1.0 / math.sqrt((1.0 + r1_m * eb1) * (1.0 + r2_m * eb2))
    return float(np.clip(rho_js * fid, -0.95, 0.95))


def _estimate_rho_overlap(
    z1: np.ndarray,
    z2: np.ndarray,
    spec: SpectralLD,
    fit1: FineMapResult,
    fit2: FineMapResult,
) -> float:
    """Wishart-attenuated empirical-Bayes sample-overlap correlation.

    For residuals r_t = (R_true - R_ref) b_t + e_t, signal-coupled LD-mismatch power scales
    with wm_{tk} * eb_t, where wm_{tk} = clip((sigma2_t * s_t) / d_{tk}, 0, 1) is the isotropic
    mismatch fraction and eb_t = E[||b_t||^2] / sigma2_t is the dimensionless posterior signal
    energy (0 on nulls; invariant under z -> c * z) plus a self-stopping greedy residual SER
    probe on each trait's post-fit residual projected onto range(R_psd). Uses an exact O(m)-invariant,
    C^infty ZCA-whitened SNP-space bivariate Student-t (nu=3) scatter M-estimator (Kent-Tyler 1991),
    with smooth mode weights 1 / (1 + wm_{tk} * eb_t) and conservative global attenuation
    1 / sqrt((1 + mean(wm_1) * eb_1) * (1 + mean(wm_2) * eb_2)) (no hard regime exit).
    """
    if spec.is_lanczos:
        return _estimate_rho_overlap_lanczos(z1, z2, spec, fit1, fit2)
    lam = spec.lam
    p = z1.shape[0]
    lam_max = max(1.0, float(np.max(lam)) if lam.size > 0 else 0.0, float(spec.lam_tail))
    pos = (lam > 1e-6 * lam_max) if lam.size > 0 else np.zeros(0, dtype=bool)
    m_exp = int(np.sum(pos))
    n_tail = int(spec.n_null_implicit) if (spec.n_null_implicit > 0 and spec.lam_tail > 1e-6 * lam_max) else 0
    has_tail = n_tail > 0
    m = m_exp + n_tail
    if m <= 3:
        return 0.0

    r1 = z1 - spec.rmatvec(fit1.beta_mean)
    r2 = z2 - spec.rmatvec(fit2.beta_mean)
    s2_1, s_1 = max(1e-12, fit1.sigma2), fit1.s_mismatch
    s2_2, s_2 = max(1e-12, fit2.sigma2), fit2.s_mismatch
    ar_1 = float(fit1.diagnostics.get("a_res", 0.0)) if getattr(fit1, "diagnostics", None) else 0.0
    ar_2 = float(fit2.diagnostics.get("a_res", 0.0)) if getattr(fit2, "diagnostics", None) else 0.0

    if lam.size > 0:
        d1 = spectral_variance(lam, s2_1, s_1, fit1.tau2_inf, a_res=ar_1)
        d2 = spectral_variance(lam, s2_2, s_2, fit2.tau2_inf, a_res=ar_2)
        utr1 = spec.ut_matvec(r1)
        utr2 = spec.ut_matvec(r2)
        u1 = utr1[pos] / np.sqrt(d1[pos]) if m_exp > 0 else np.zeros(0, dtype=np.float64)
        u2 = utr2[pos] / np.sqrt(d2[pos]) if m_exp > 0 else np.zeros(0, dtype=np.float64)
    else:
        d1 = np.zeros(0, dtype=np.float64)
        d2 = np.zeros(0, dtype=np.float64)
        utr1 = np.zeros(0, dtype=np.float64)
        utr2 = np.zeros(0, dtype=np.float64)
        u1 = np.zeros(0, dtype=np.float64)
        u2 = np.zeros(0, dtype=np.float64)

    if has_tail:
        d1_t = spectral_variance_scalar(spec.lam_tail, s2_1, s_1, fit1.tau2_inf, a_res=ar_1)
        d2_t = spectral_variance_scalar(spec.lam_tail, s2_2, s_2, fit2.tau2_inf, a_res=ar_2)

        def _orth_perp(vec: np.ndarray, ut_v: np.ndarray) -> np.ndarray:
            if lam.size == 0:
                return vec.copy()
            rp = vec - spec.u_matvec(ut_v)
            return rp - spec.u_matvec(spec.ut_matvec(rp))

        r1_perp = _orth_perp(r1, utr1)
        r2_perp = _orth_perp(r2, utr2)
        u2_sum = (
            spec.u2_row_sum
            if spec.u2_row_sum is not None
            else (np.clip(spec.u2_matvec(np.ones(lam.size, dtype=np.float64)), 0.0, 1.0) if lam.size > 0 else np.zeros(p, dtype=np.float64))
        )
        h_perp = np.maximum(0.0, 1.0 - u2_sum)
        # Satterthwaite variance inflation factor kappa_tail = n_tail * tr(R_perp^2) / (n_tail * lam_tail)^2 >= 1:
        # equals 1 identically on flat tails and calibrates effective tail df on non-flat truncated spectra.
        tail_flat_r2 = float(n_tail) * spec.lam_tail * spec.lam_tail
        if spec.r2_diag is not None and not isinstance(spec._ld_op, LinearOperator):
            tr_r2_perp = max(
                tail_flat_r2,
                float(np.sum(spec.r2_diag)) - (float(np.sum(lam * lam)) if lam.size > 0 else 0.0),
            )
            kappa_tail = max(1.0, tr_r2_perp / tail_flat_r2)
        elif lam.size > 0:
            # Conservative upper bound for opaque LinearOperator without exact diag(R^2):
            # every discarded eigenvalue <= min(lam), so tr(R_perp^2) <= min(lam) * tr(R_perp).
            lam_bound = max(spec.lam_tail, float(np.min(lam)))
            kappa_tail = max(1.0, lam_bound / spec.lam_tail)
        else:
            # All-implicit opaque LinearOperator without diag(R^2): conservative bound <= p / lam_tail.
            kappa_tail = max(1.0, float(p) / spec.lam_tail)
    else:
        d1_t = 1.0
        d2_t = 1.0
        r1_perp = np.zeros(0, dtype=np.float64)
        r2_perp = np.zeros(0, dtype=np.float64)
        h_perp = np.zeros(0, dtype=np.float64)
        kappa_tail = 1.0

    # Exact O(m)-invariant RMS norm guard (avoids basis-dependent centering of np.std).
    ss1 = float(np.dot(u1, u1)) + (float(np.dot(r1_perp, r1_perp)) / d1_t if has_tail else 0.0)
    ss2 = float(np.dot(u2, u2)) + (float(np.dot(r2_perp, r2_perp)) / d2_t if has_tail else 0.0)
    if not (math.isfinite(ss1) and math.isfinite(ss2)) or math.sqrt(max(0.0, ss1) / float(m)) < 1e-12 or math.sqrt(max(0.0, ss2) / float(m)) < 1e-12:
        return 0.0

    # Dimensionless posterior signal energy E[||b_t||^2] / sigma2_t (0 on nulls; scale-invariant)
    # times isotropic LD-mismatch fraction wm_{tk} (0 on matched LD; scale-invariant).
    lo_p = math.log(1.0 + max(1.0, spec.m_eff))

    lp_unif = np.full(p, -math.log(p), dtype=np.float64)

    step_cap = max(1, int(math.ceil(spec.m_eff)))

    def _signal_energy(r_v: np.ndarray, fit: FineMapResult, s2_v: float, s_v: float, ar_v: float) -> float:
        # Dimensionless signal energy: PIP-weighted fitted posterior sum(q_l * E[||b_l||^2]) / sigma^2
        # plus a self-stopping greedy marginal SER probe on residual r = z - R beta_mean using
        # robust scale min(median(r^2), median((U^T r)^2 / lam)) / _CHI2_1_MEDIAN and background
        # (sigma^2 - a_res) * (1 - s), preventing LD shadows or spectral mismatch from blinding the probe.
        if fit.alpha.shape[0] > 0:
            qa_f = np.array([sigmoid(float(lm) - lo_p) for lm in fit.lbf], dtype=np.float64)[:, None]
            e_fit = float(np.sum(qa_f * fit.alpha * fit.mu2)) / s2_v
        else:
            e_fit = 0.0
        # Project residual onto range(R_psd) (explicit positive modes + implicit positive tail) and
        # require strict Mahalanobis Lyapunov decrease so indefinite LD matrices cannot diverge.
        if m_exp > 0:
            lp_pos = lam if m_exp == lam.size else lam[pos]
            ut_rv = spec.ut_matvec(r_v)
            u_cur = ut_rv if m_exp == lam.size else ut_rv[pos]
            e_mahal = float(np.sum((u_cur * u_cur) / lp_pos))
        else:
            lp_pos = np.zeros(0, dtype=np.float64)
            ut_rv = spec.ut_matvec(r_v) if lam.size > 0 else np.zeros(0, dtype=np.float64)
            u_cur = np.zeros(0, dtype=np.float64)
            e_mahal = 0.0
        if has_tail:
            t_cur = _orth_perp(r_v, ut_rv)
            e_mahal += float(np.dot(t_cur, t_cur)) / spec.lam_tail
        else:
            t_cur = np.zeros(0, dtype=np.float64)
        if not math.isfinite(e_mahal) or e_mahal <= 0.0:
            return e_fit
        snp_med = float(np.median(r_v * r_v)) / _CHI2_1_MEDIAN
        h_pos = spec.u2_matvec(pos.astype(np.float64)) if lam.size > 0 else np.zeros(p, dtype=np.float64)
        if has_tail:
            h_pos = h_pos + h_perp
        hp_m = h_pos > 1e-30 * max(1.0, float(np.max(h_pos)))
        if np.any(hp_m):
            y_mahal_full = np.zeros(p, dtype=np.float64)
            if m_exp > 0:
                v_mahal = np.zeros(lam.size, dtype=np.float64)
                v_mahal[pos] = u_cur / np.sqrt(lp_pos)
                y_mahal_full = spec.u_matvec(v_mahal)
            if has_tail:
                y_mahal_full = y_mahal_full + t_cur / math.sqrt(spec.lam_tail)
            y_mahal = y_mahal_full[hp_m]
            spec_med = float(np.median((y_mahal * y_mahal) / h_pos[hp_m])) / _CHI2_1_MEDIAN
        else:
            spec_med = snp_med
        s2_p = max(1e-12, min(snp_med, spec_med), max(0.0, s2_v - ar_v) * max(0.0, 1.0 - s_v))
        a_p = np.full(p, 1.0 / s2_p, dtype=np.float64)
        e_add = 0.0
        r_cur = r_v
        for st in range(step_cap):
            al_p, mu_p, mu2_p, _, lm_p, v_p = _ser_step(a_p, r_cur * a_p, lp_unif, use_native=False)
            if v_p <= 0.0 or not math.isfinite(lm_p) or (st > 0 and lm_p <= lo_p):
                break
            qa = sigmoid(lm_p - lo_p)
            b_step = qa * al_p * mu_p
            ut_b = spec.ut_matvec(b_step) if lam.size > 0 else np.zeros(0, dtype=np.float64)
            if m_exp > 0:
                u_next = u_cur - lp_pos * ut_b[pos]
                e_next = float(np.sum((u_next * u_next) / lp_pos))
            else:
                u_next = u_cur
                e_next = 0.0
            if has_tail:
                b_perp = _orth_perp(b_step, ut_b)
                t_next = t_cur - spec.lam_tail * b_perp
                e_next += float(np.dot(t_next, t_next)) / spec.lam_tail
            else:
                t_next = t_cur
            if not math.isfinite(e_next) or e_next >= e_mahal * (1.0 - 1e-12):
                break
            e_add += qa * float(np.sum(al_p * mu2_p)) / s2_p
            if lm_p <= lo_p:
                break
            u_cur = u_next
            t_cur = t_next
            e_mahal = e_next
            if m_exp > 0:
                v_rc = np.zeros(lam.size, dtype=np.float64)
                v_rc[pos] = u_cur
                r_cur = spec.u_matvec(v_rc)
                if has_tail:
                    r_cur = r_cur + t_cur
            else:
                r_cur = t_cur
        return e_fit + e_add

    eb1 = _signal_energy(r1, fit1, s2_1, s_1, ar_1)
    eb2 = _signal_energy(r2, fit2, s2_2, s_2, ar_2)
    # Exact per-mode sampling-noise variance fraction s2*(1-s)*lam_k / d_{tk} in (0, 1]:
    # equals 1 under matched LD and smoothly downweights modes inflated by LD mismatch
    # (s > 0, a_res > 0, or tau2 > 0).
    if m_exp > 0:
        f1_k = np.clip((s2_1 * (1.0 - s_1) * lam[pos]) / np.maximum(d1[pos], 1e-12), 0.0, 1.0)
        f2_k = np.clip((s2_2 * (1.0 - s_2) * lam[pos]) / np.maximum(d2[pos], 1e-12), 0.0, 1.0)
        wm1 = np.clip(1.0 - f1_k, 0.0, 1.0)
        wm2 = np.clip(1.0 - f2_k, 0.0, 1.0)
        w = (1.0 / (1.0 + wm1 * eb1)) * (1.0 / (1.0 + wm2 * eb2))
    else:
        f1_k = np.zeros(0, dtype=np.float64)
        f2_k = np.zeros(0, dtype=np.float64)
        w = np.zeros(0, dtype=np.float64)
    if has_tail:
        f1_t = min(1.0, max(0.0, (s2_1 * (1.0 - s_1) * spec.lam_tail) / max(d1_t, 1e-12)))
        f2_t = min(1.0, max(0.0, (s2_2 * (1.0 - s_2) * spec.lam_tail) / max(d2_t, 1e-12)))
        wm1_t = min(1.0, max(0.0, 1.0 - f1_t))
        wm2_t = min(1.0, max(0.0, 1.0 - f2_t))
        w_t = ((1.0 / (1.0 + wm1_t * eb1)) * (1.0 / (1.0 + wm2_t * eb2))) / kappa_tail
    else:
        f1_t = 0.0
        f2_t = 0.0
        w_t = 0.0
    sw = float(np.sum(w)) + (float(n_tail) * w_t if has_tail else 0.0)
    if not math.isfinite(sw) or sw <= 3.0:
        return 0.0

    # For fixed fits, rotating an exactly repeated eigenblock preserves the
    # weighted SNP-space projection. Joint allele recoding applies the same
    # SNP signs to both traits, leaving the scatter cross-products unchanged.
    # Include the active implicit complement matrix-free with Satterthwaite weight w_t.
    w_pos = np.maximum(w, 0.0)
    sw_k = np.sqrt(w_pos)
    h_w = np.zeros(p, dtype=np.float64)
    if m_exp > 0:
        w_full = np.zeros(lam.size, dtype=np.float64)
        w_full[pos] = w_pos
        h_w = spec.u2_matvec(w_full)
    if has_tail and w_t > 0.0:
        h_w = h_w + w_t * h_perp
    hp_w = h_w > 1e-30 * max(1.0, float(np.max(h_w)))
    if not np.any(hp_w):
        return 0.0
    inv_sh = 1.0 / np.sqrt(h_w[hp_w])
    y1_full = np.zeros(p, dtype=np.float64)
    y2_full = np.zeros(p, dtype=np.float64)
    if m_exp > 0:
        v1_full = np.zeros(lam.size, dtype=np.float64)
        v2_full = np.zeros(lam.size, dtype=np.float64)
        v1_full[pos] = sw_k * u1
        v2_full[pos] = sw_k * u2
        y1_full = spec.u_matvec(v1_full)
        y2_full = spec.u_matvec(v2_full)
    if has_tail and w_t > 0.0:
        sw_t = math.sqrt(w_t)
        y1_full = y1_full + (sw_t / math.sqrt(d1_t)) * r1_perp
        y2_full = y2_full + (sw_t / math.sqrt(d2_t)) * r2_perp
    y1 = y1_full[hp_w] * inv_sh
    y2 = y2_full[hp_w] * inv_sh
    wn_p = h_w[hp_w] / float(np.sum(h_w[hp_w]))
    c11 = y1 * y1
    c22 = y2 * y2
    c12 = y1 * y2
    v1, v2, v12 = 1.0, 1.0, 0.0
    for _ in range(40):
        det = max(1e-24, v1 * v2 - v12 * v12)
        mk = np.maximum((v2 * c11 - 2.0 * v12 * c12 + v1 * c22) / det, 0.0)
        wt = wn_p * (5.0 / (3.0 + mk))
        swt = float(np.sum(wt))
        if swt <= 1e-24:
            break
        wt /= swt
        nv1 = max(1e-12, float(np.dot(wt, c11)))
        nv2 = max(1e-12, float(np.dot(wt, c22)))
        nv12 = float(np.dot(wt, c12))
        if max(abs(nv1 - v1) / max(1.0, v1), abs(nv2 - v2) / max(1.0, v2), abs(nv12 - v12) / math.sqrt(nv1 * nv2)) < 1e-13:
            v1, v2, v12 = nv1, nv2, nv12
            break
        v1, v2, v12 = nv1, nv2, nv12
    rho_raw = float(np.clip(v12 / math.sqrt(max(1e-24, v1 * v2)), -0.95, 0.95))

    # Continuous Fisher-z James-Stein positive-part shrinkage (Var(z_F) = 1 / (sw - 3),
    # smoothly zero for sw <= 3 with no arbitrary mode-count cutoff) times conservative
    # noise-to-total attenuation accounting for both signal-coupled mismatch and excess
    # spectral variance.
    df = sw - 3.0
    zf = math.atanh(rho_raw)
    js = max(0.0, 1.0 - 1.0 / max(df * zf * zf, 1e-12))
    rho_js = math.tanh(zf * js)
    # Under shared-sample nulls (eb1 = eb2 = 0), Cov(u1_k, u2_k) = rho * (u_k^T R_true u_k)
    # scales identically with Var(u_tk), so fid = 1 on nulls and attenuates only when
    # signal-coupled LD mismatch leakage (wm * eb > 0) is present.
    f1_bar = max(1e-12, (float(np.sum(w * f1_k)) + (float(n_tail) * w_t * f1_t if has_tail else 0.0)) / sw)
    f2_bar = max(1e-12, (float(np.sum(w * f2_k)) + (float(n_tail) * w_t * f2_t if has_tail else 0.0)) / sw)
    r1_m = (1.0 - f1_bar) / f1_bar
    r2_m = (1.0 - f2_bar) / f2_bar
    fid = 1.0 / math.sqrt((1.0 + r1_m * eb1) * (1.0 + r2_m * eb2))
    return float(np.clip(rho_js * fid, -0.95, 0.95))


def _pair_lbfs_independent(
    lv1: np.ndarray,
    lv2: np.ndarray,
    lp1: np.ndarray,
    lp2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Wallace-SuSiE log-BFs (H0..H4) and conditional log snp_pp_h4 for rho = 0."""
    lp1 = lp1 - logsumexp_1d(lp1)
    lp2 = lp2 - logsumexp_1d(lp2)
    lp_h4 = lp1 + lp2
    lp_h4 = lp_h4 - logsumexp_1d(lp_h4)

    lbf1 = logsumexp_1d(lp1 + lv1)
    lbf2 = logsumexp_1d(lp2 + lv2)

    joint_h4 = lp_h4 + lv1 + lv2
    lbf4 = logsumexp_1d(joint_h4)

    diag_log = logsumexp_1d(lp1 + lp2 + lv1 + lv2)
    tot_log = lbf1 + lbf2
    if tot_log > diag_log + 1e-12:
        num_h3 = tot_log + math.log(-math.expm1(diag_log - tot_log))
    else:
        num_h3 = -1e12
    pi1 = np.exp(lp1)
    pi2 = np.exp(lp2)
    denom_h3 = max(1e-12, 1.0 - float(np.sum(pi1 * pi2)))
    lbf3 = (num_h3 - math.log(denom_h3)) if math.isfinite(num_h3) else -1e12
    return np.array([0.0, lbf1, lbf2, lbf3, lbf4], dtype=np.float64), joint_h4


def _pair_lbfs_overlap_marginal(
    R_sym: np.ndarray | SpectralLD,
    r1: np.ndarray,
    r2: np.ndarray,
    a1: np.ndarray,
    a2: np.ndarray,
    v1: float,
    v2: float,
    rho: float,
    lp1: np.ndarray,
    lp2: np.ndarray,
    backend: str | None = None,
    n_threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact overlap-adjusted bivariate log-BFs (H0..H4) with per-SNP conditional precisions.

    Standardizing u_t = r_t * sqrt(a_t) with a_t = 1 / (1 + var_other_t) matches
    _pair_lbfs_independent identically as rho -> 0 (zero discontinuity at |rho| = 1e-3).
    """
    p = r1.shape[0]
    lp1 = lp1 - logsumexp_1d(lp1)
    lp2 = lp2 - logsumexp_1d(lp2)
    lp_h4 = lp1 + lp2
    lp_h4 = lp_h4 - logsumexp_1d(lp_h4)

    sa1 = np.sqrt(a1)
    sa2 = np.sqrt(a2)
    u1 = r1 * sa1
    u2 = r2 * sa2
    v1_j = v1 * a1
    v2_j = v2 * a2

    inv_1m = 1.0 / max(1e-6, 1.0 - rho * rho)
    c1 = inv_1m * (u1 - rho * u2)
    c2 = inv_1m * (u2 - rho * u1)

    if v1 > 1e-12:
        av1 = inv_1m * v1_j
        lv1 = 0.5 * (-np.log1p(av1) + (c1 * c1) * v1_j / (1.0 + av1))
    else:
        lv1 = np.zeros(p, dtype=np.float64)
    lbf1 = logsumexp_1d(lp1 + lv1)

    if v2 > 1e-12:
        av2 = inv_1m * v2_j
        lv2 = 0.5 * (-np.log1p(av2) + (c2 * c2) * v2_j / (1.0 + av2))
    else:
        lv2 = np.zeros(p, dtype=np.float64)
    lbf2 = logsumexp_1d(lp2 + lv2)

    if v1 <= 1e-12 or v2 <= 1e-12:
        joint_h4 = lp_h4 + lv1 + lv2
        return np.array([0.0, lbf1, lbf2, lbf1 + lbf2, logsumexp_1d(joint_h4)], dtype=np.float64), joint_h4

    m11_all = inv_1m * v1_j + 1.0
    m22_all = inv_1m * v2_j + 1.0
    sqrt_v12 = math.sqrt(v1 * v2)
    m12_d = -inv_1m * rho * sqrt_v12 * sa1 * sa2
    det_d = np.maximum(m11_all * m22_all - m12_d * m12_d, 1e-12)
    s1 = np.sqrt(v1_j) * c1
    s2 = np.sqrt(v2_j) * c2
    quad_h4 = (m22_all * s1 * s1 + m11_all * s2 * s2 - 2.0 * m12_d * s1 * s2) / det_d
    lv4 = 0.5 * (-np.log(det_d) + quad_h4)
    joint_h4 = lp_h4 + lv4
    lbf4 = logsumexp_1d(joint_h4)

    is_spec_r = isinstance(R_sym, SpectralLD)

    def _eval_h3_tile(i1: np.ndarray, i2: np.ndarray, is_full: bool = False) -> float:
        if is_full and is_spec_r and R_sym.R is not None:
            r_blk = R_sym.R
        elif is_full and not is_spec_r:
            r_blk = R_sym
        else:
            r_blk = R_sym.submatrix(i1, i2) if is_spec_r else R_sym[np.ix_(i1, i2)]
        A12_sub = ((-inv_1m * rho) * r_blk) * (sa1[i1][:, None] * sa2[i2][None, :])
        m11 = np.ascontiguousarray(m11_all[i1], dtype=np.float64)
        m22 = np.ascontiguousarray(m22_all[i2], dtype=np.float64)
        row_lse = None
        if backend != "numpy":
            nt = 4 if (n_threads is None and max(i1.size, i2.size) >= 256) else max(1, int(n_threads or 1))
            row_lse = _native.coloc_h3_rows(
                m11, m22, s1[i1], s2[i2], lp1[i1], lp2[i2],
                A12_sub, i1, i2, sqrt_v12, n_threads=nt,
            )
        if row_lse is not None:
            return logsumexp_1d(row_lse)
        m12_s = A12_sub * sqrt_v12
        m11_s = m11[:, None]
        m22_s = m22[None, :]
        det_sub = np.maximum(m11_s * m22_s - m12_s * m12_s, 1e-12)
        s1_s = s1[i1][:, None]
        s2_s = s2[i2][None, :]
        quad_sub = (m22_s * s1_s * s1_s + m11_s * s2_s * s2_s - 2.0 * m12_s * s1_s * s2_s) / det_sub
        lv3_sub = 0.5 * (-np.log(det_sub) + quad_sub) + lp1[i1][:, None] + lp2[i2][None, :]
        same = i1[:, None] == i2[None, :]
        lv3_sub = np.where(same, -np.inf, lv3_sub)
        return logsumexp_1d(lv3_sub.ravel())

    if p <= 512:
        idx_all = np.arange(p, dtype=np.int64)
        num_h3 = _eval_h3_tile(idx_all, idx_all, is_full=True)
    else:
        # Exact tiled H3 accumulation with separable AM-GM upper-bound early stop (< 1 float64 ULP).
        # Tile size 512 bounds temporary working memory to ~2 MiB while remaining numerically exact for all p.
        tile = 512
        abs_rho = abs(rho)
        b1 = lp1 - 0.5 * np.log(m11_all) + 0.5 * (s1 * s1) / ((1.0 - abs_rho) * m11_all)
        b2 = lp2 - 0.5 * np.log(m22_all) + 0.5 * (s2 * s2) / ((1.0 - abs_rho) * m22_all)
        c_ub = -0.5 * math.log(max(1e-12, 1.0 - rho * rho))
        ord1 = np.argsort(-b1, kind="mergesort").astype(np.int64)
        ord2 = np.argsort(-b2, kind="mergesort").astype(np.int64)
        tiles1 = [ord1[i : i + tile] for i in range(0, p, tile)]
        tiles2 = [ord2[i : i + tile] for i in range(0, p, tile)]
        u1_t = [logsumexp_1d(b1[t]) for t in tiles1]
        u2_t = [logsumexp_1d(b2[t]) for t in tiles2]
        tile_pairs = sorted(
            ((u1_t[ti] + u2_t[tj] + c_ub, ti, tj) for ti in range(len(tiles1)) for tj in range(len(tiles2))),
            key=lambda x: (-x[0], min(x[1], x[2]), max(x[1], x[2]), x[1], x[2]),
        )
        n_tp = len(tile_pairs)
        rem_ub = np.empty(n_tp, dtype=np.float64)
        acc_ub = -np.inf
        for k in range(n_tp - 1, -1, -1):
            acc_ub = float(np.logaddexp(acc_ub, tile_pairs[k][0]))
            rem_ub[k] = acc_ub
        ulp_margin = -math.log(float(np.finfo(np.float64).eps))
        tile_lses: list[float] = []
        running_lse = -np.inf
        for k, (_, ti, tj) in enumerate(tile_pairs):
            if k > 0 and math.isfinite(running_lse) and rem_ub[k] < running_lse - ulp_margin:
                break
            tl = _eval_h3_tile(tiles1[ti], tiles2[tj])
            if math.isfinite(tl):
                tile_lses.append(tl)
                running_lse = float(np.logaddexp(running_lse, tl))
        num_h3 = logsumexp_1d(np.asarray(tile_lses, dtype=np.float64)) if tile_lses else -np.inf

    pi1 = np.exp(lp1)
    pi2 = np.exp(lp2)
    denom_h3 = max(1e-12, 1.0 - float(np.sum(pi1 * pi2)))
    lbf3 = (num_h3 - math.log(denom_h3)) if math.isfinite(num_h3) else -1e12
    return np.array([0.0, lbf1, lbf2, lbf3, lbf4], dtype=np.float64), joint_h4


def _clean_for_coloc(
    z: np.ndarray,
    spec: SpectralLD,
    use_native: bool,
    n_threads: int,
    clean_init: Any = None,
) -> np.ndarray:
    """Return Bayesian flip- and outlier-repaired z for marginal coloc."""
    if z.shape[0] <= 1 or not np.any(z):
        return z
    if spec.is_lanczos:
        p = z.shape[0]
        lp = np.full(p, -math.log(p), dtype=np.float64)
        pw = np.full(p, 1.0 / float(p), dtype=np.float64)
        return _solve_single_locus_lanczos(
            spec, z, lp, pw, 0.95, None, use_native, use_native, n_threads,
            _clean_only=True, _local_mismatch_scale=True,
        )
    if clean_init is not None:
        if isinstance(clean_init, tuple) and len(clean_init) == 2 and clean_init[0] in ("meta", "lanczos"):
            return clean_init[1]
        uz, s2_0, sr_0 = clean_init
        pre: tuple[float, float] | None = (s2_0, sr_0)
    else:
        uz = spec.ut_matvec(z)
        pre = None
    z_eff, _, _, _, _, _ = _clean_z_bayesian(
        spec,
        z,
        uz,
        use_native=use_native,
        n_threads=n_threads,
        local_mismatch_scale=True,
        _precomputed_init=pre,
    )
    return z_eff


def _extract_conditional_marginal_comps(
    z: np.ndarray,
    spec: SpectralLD,
    fit: FineMapResult,
    lp: np.ndarray,
    v_alt: float,
    use_native: bool,
    n_threads: int,
    z_clean: np.ndarray | None = None,
    use_native_ser: bool | None = None,
) -> tuple[list[tuple[np.ndarray, float, np.ndarray, np.ndarray]], float]:
    """Compute conditional-marginal per-component (lbf_var, V_l, r_l, a_l) and effective active count.

    When L == 1 (or L == 0), r_l = z_clean identically so out-of-sample LD mismatch never
    flattens the marginal single-variant Bayes factor. When L > 1, r_l = z_clean - R b_{-l}
    weights each component by its exact posterior inclusion probability q_l = sigmoid(lbf_l - lo_p)
    so inactive noise components neither distort conditional residuals nor inflate pair multiplicity.
    """
    p = z.shape[0]
    ser_nat = use_native if use_native_ser is None else bool(use_native_ser)
    zc = z_clean if z_clean is not None else _clean_for_coloc(z, spec, use_native, n_threads)

    L = fit.alpha.shape[0]
    comps: list[tuple[np.ndarray, float, np.ndarray, np.ndarray]] = []
    n_eff = 1.0
    # Background marginal noise variance: exclude spectral LD-mismatch residual a_res and
    # detrend one marginal SER component so an unsubtracted OOS causal shadow cannot masquerade
    # as global null inflation, while genuinely inflated nulls (c > 1) are calibrated cleanly.
    ar_fit = float(fit.diagnostics.get("a_res", 0.0)) if getattr(fit, "diagnostics", None) else 0.0
    s2_nobg = max(1.0, float(fit.sigma2) - ar_fit)
    if s2_nobg > 1.0 and p > 1:
        r_bg = zc - spec.rmatvec(fit.beta_mean)
        al_bg, mu_bg, _, _, lm_bg, v_bg = _ser_step(
            np.ones(p, dtype=np.float64), r_bg, lp, use_native=ser_nat, n_threads=n_threads
        )
        if v_bg > 0.0 and lm_bg > 0.0:
            lo_bg = math.log(1.0 + max(1.0, spec.m_eff))
            r_bg = r_bg - spec.rmatvec(sigmoid(lm_bg - lo_bg) * al_bg * mu_bg)
        med_bg = float(np.median(r_bg * r_bg)) / _CHI2_1_MEDIAN
        med_zc = float(np.median(zc * zc)) / _CHI2_1_MEDIAN
        s2_raw = max(1.0, min(s2_nobg, med_bg, med_zc))
        ls_bg = math.log(s2_raw)
        js_bg = max(0.0, 1.0 - 2.0 / max(max(1.0, spec.m_eff) * ls_bg * ls_bg, 1e-12))
        s2_bg = math.exp(ls_bg * js_bg)
    else:
        s2_bg = 1.0
    if L > 0:
        is_vec_n = bool(getattr(fit, "diagnostics", None) and fit.diagnostics.get("per_variant_n"))
        lo_p = math.log(1.0 + max(1.0, spec.m_eff))
        ql = np.array([sigmoid(float(lm) - lo_p) for lm in fit.lbf], dtype=np.float64)
        n_eff = max(1.0, float(np.sum(ql)))
        q_alpha = ql[:, None] * fit.alpha
        b_all = q_alpha * fit.mu  # (L, p)
        am2 = q_alpha * fit.mu2  # (L, p)
        rb_all = spec.rmatmat(b_all.T).T  # (L, p)
        rb_tot = np.sum(rb_all, axis=0)
        if L > 1:
            if spec.R is not None:
                r_sq = spec.R * spec.R
                var_comp = np.maximum((r_sq @ am2.T).T - rb_all * rb_all, 0.0)
            else:
                am2_nz = np.where(q_alpha > 1e-12, am2, 0.0)
                e2_all = spec.r_sq_matmat(am2_nz.T).T
                var_comp = np.maximum(e2_all - rb_all * rb_all, 0.0)
            var_tot = np.sum(var_comp, axis=0)
        else:
            var_comp = None
            var_tot = None

        for l in range(L):
            r_l = zc - (rb_tot - rb_all[l])
            if var_tot is not None and var_comp is not None:
                a_l = 1.0 / (s2_bg + np.maximum(var_tot - var_comp[l], 0.0))
            else:
                a_l = np.full(p, 1.0 / s2_bg, dtype=np.float64)
            if is_vec_n and fit.lbf_variable.shape == (L, p) and np.all(np.isfinite(fit.lbf_variable[l])):
                # Preserve exact per-variant-n log Bayes factors computed under Sigma_0 = R * M
                lv_fit = np.asarray(fit.lbf_variable[l], dtype=np.float64)
                v_fit = float(fit.diagnostics.get("max_prior_var", v_alt)) if float(fit.lbf[l]) > 0.0 else float(v_alt)
                comps.append((lv_fit, max(v_fit, 1e-6), r_l, a_l))
                continue
            _, _, _, lv, lm, v_opt = _ser_step(a_l, r_l * a_l, lp, use_native=ser_nat, n_threads=n_threads)
            if v_opt > 0.0 and lm > 0.0:
                comps.append((lv, float(v_opt), r_l, a_l))
            else:
                vl = float(v_alt)
                av = a_l * vl
                lv_p = 0.5 * (-np.log1p(av) + (r_l * r_l * a_l) * (av / (1.0 + av)))
                comps.append((lv_p, vl, r_l, a_l))

    if not comps:
        vl = float(v_alt)
        a0 = np.full(p, 1.0 / s2_bg, dtype=np.float64)
        av0 = a0 * vl
        lv0 = 0.5 * (-np.log1p(av0) + (zc * zc * a0) * (av0 / (1.0 + av0)))
        comps.append((lv0, vl, zc, a0))

    return comps, n_eff


def _compute_pair_components(
    z1: np.ndarray,
    z2: np.ndarray,
    spec1: SpectralLD,
    spec2: SpectralLD | None,
    fit1: FineMapResult,
    fit2: FineMapResult,
    rho_override: float | None,
    v_alt1: float = 64.0,
    v_alt2: float = 64.0,
    backend: str | None = None,
    n_threads: int | None = None,
    z1_clean: np.ndarray | None = None,
    z2_clean: np.ndarray | None = None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], float, float]:
    """Compute list of (lbf_5vec, joint_log_snp_h4) across all active component pairs (l, m)."""
    same_ld = spec2 is None
    any_vec_n = bool(
        (getattr(fit1, "diagnostics", None) and fit1.diagnostics.get("per_variant_n"))
        or (getattr(fit2, "diagnostics", None) and fit2.diagnostics.get("per_variant_n"))
    )
    if not same_ld:
        if rho_override is not None and abs(float(rho_override)) > 1e-3:
            raise ValueError("Non-zero rho_overlap is only supported when R2 is None (shared LD matrix)")
        rho = 0.0
    elif rho_override is not None:
        if any_vec_n and abs(float(rho_override)) > 1e-3:
            raise ValueError("Non-zero rho_overlap is not supported with per-variant vector n")
        rho = 0.0 if any_vec_n else float(np.clip(rho_override, -0.95, 0.95))
    elif any_vec_n:
        rho = 0.0
    else:
        rho = _estimate_rho_overlap(z1, z2, spec1, fit1, fit2)

    use_native = (backend != "numpy")
    nt_ser = max(1, int(n_threads or 1))
    use_native_ser = (backend == "cpp") or (use_native and nt_ser >= 4 and z1.shape[0] >= _SER_NATIVE_MIN_P)
    lp1 = np.log(np.maximum(fit1.prior_weights, 1e-300))
    lp2 = np.log(np.maximum(fit2.prior_weights, 1e-300))

    c1_list, n1_eff = _extract_conditional_marginal_comps(z1, spec1, fit1, lp1, v_alt1, use_native, nt_ser, z_clean=z1_clean, use_native_ser=use_native_ser)
    c2_list, n2_eff = _extract_conditional_marginal_comps(z2, spec1 if same_ld else spec2, fit2, lp2, v_alt2, use_native, nt_ser, z_clean=z2_clean, use_native_ser=use_native_ser)

    use_overlap = same_ld and abs(rho) > 1e-3 and (not any_vec_n)
    pair_entries: list[tuple[np.ndarray, np.ndarray]] = []
    for lv1, v1, r1, a1 in c1_list:
        for lv2, v2, r2, a2 in c2_list:
            if use_overlap:
                lbf5, jh4 = _pair_lbfs_overlap_marginal(
                    spec1, r1, r2, a1, a2, v1, v2, rho, lp1, lp2,
                    backend=backend, n_threads=n_threads,
                )
            else:
                lbf5, jh4 = _pair_lbfs_independent(lv1, lv2, lp1, lp2)
            pair_entries.append((lbf5, jh4))
    return pair_entries, rho, n1_eff * n2_eff


def _select_best_pair(
    pair_entries: list[tuple[np.ndarray, np.ndarray]],
    log_priors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select the component pair with highest H4 log-odds (ties broken by non-null log-odds,
    and exact symmetric ties averaged uniformly for role-swap & SNP-permutation invariance)."""
    scored: list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray]] = []
    best_lo_h4 = -np.inf
    for lbf5, jh4 in pair_entries:
        lp = log_priors + lbf5
        lo_h4 = float(lp[4] - logsumexp_1d(lp[:4]))
        lo_nn = float(logsumexp_1d(lp[1:]) - lp[0])
        scored.append((lo_h4, lo_nn, softmax_1d(lp), lbf5, jh4))
        if lo_h4 > best_lo_h4:
            best_lo_h4 = lo_h4
    tol_h4 = 1e-12 * max(1.0, abs(best_lo_h4)) if math.isfinite(best_lo_h4) else 0.0
    h4_tied = [item for item in scored if (item[0] == best_lo_h4 or abs(item[0] - best_lo_h4) <= tol_h4)]
    best_lo_nn = max(item[1] for item in h4_tied)
    tol_nn = 1e-12 * max(1.0, abs(best_lo_nn)) if math.isfinite(best_lo_nn) else 0.0
    tied = [item for item in h4_tied if (item[1] == best_lo_nn or abs(item[1] - best_lo_nn) <= tol_nn)]
    if len(tied) == 1:
        _, _, post, lbf5, jh4 = tied[0]
        return post, lbf5, jh4
    n_t = float(len(tied))
    post_avg = sum(item[2] for item in tied) / n_t
    lbf5_avg = sum(item[3] for item in tied) / n_t
    norm_jh4 = [item[4] - logsumexp_1d(item[4]) for item in tied]
    jh4_avg = np.logaddexp.reduce(norm_jh4) - math.log(n_t)
    return post_avg, lbf5_avg, jh4_avg


def _safe_lbf_diag(lbf5: np.ndarray, n_pairs: int, rho_est: bool) -> dict[str, Any]:
    out: dict[str, Any] = {"n_component_pairs": int(n_pairs)}
    for k in range(1, 5):
        v = float(lbf5[k])
        out[f"lbf_h{k}"] = float(np.clip(v, -1e12, 1e12)) if math.isfinite(v) else -1e12
    out["rho_estimated"] = bool(rho_est)
    return out


def coloc(
    z1: np.ndarray,
    z2: np.ndarray,
    R: np.ndarray,
    n1: float | np.ndarray | None = None,
    n2: float | np.ndarray | None = None,
    R2: np.ndarray | None = None,
    fit1: FineMapResult | None = None,
    fit2: FineMapResult | None = None,
    rho_overlap: float | None = None,
    p1_per_snp: float = 1e-4,
    p12_frac: float = 0.05,
    v_alt1: float = 64.0,
    v_alt2: float = 64.0,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
) -> ColocResult:
    """Overlap-adjusted empirical-Bayes pairwise colocalization.

    Parameters
    ----------
    n1, n2 : float | None, optional
        Optional GWAS sample sizes, validated and ignored (not echoed in ``diagnostics``;
        colocalization operates directly on standardized z-scores).
    p1_per_snp : float, default 1e-4
        Declared single-locus per-SNP prior rate for a trait having an active signal
        (locus prior ``p1 = p2 = clip(p * p1_per_snp, 1e-3, 0.25)``). Non-identifiable
        from a single pair (``N = 1``); use :func:`coloc_batch` whenever multiple locus
        pairs are evaluated so ``(p0..p4, v_alt1, v_alt2)`` are learned directly by EM.
    p12_frac : float, default 0.05
        Declared single-locus conditional prior fraction ``p4_base = p12_frac * p1``
        (divided by the number of tested component pairs). Use :func:`coloc_batch` to
        estimate the H4 prior empirically across loci.
    v_alt1, v_alt2 : float, default 64.0
        Declared fallback alternative slab variances on the z-score scale used only when
        a trait has no active fine-mapped component (``L = 0``). Prior-free log Bayes
        factors are always returned in ``result.diagnostics``.
    """
    device, be, nt = validate_runtime_args(device, backend, n_threads)
    n1 = validate_optional_n(n1, "n1", allow_vector=True)
    n2 = validate_optional_n(n2, "n2", allow_vector=True)
    rho_overlap = _validate_rho(rho_overlap)
    p1_per_snp = _validate_open_unit(p1_per_snp, "p1_per_snp")
    p12_frac = _validate_open_unit(p12_frac, "p12_frac")
    v_alt1 = _validate_pos_finite(v_alt1, "v_alt1")
    v_alt2 = _validate_pos_finite(v_alt2, "v_alt2")
    z1_a, R1_a = validate_z_R(z1, R)
    if R2 is not None:
        z2_a, R2_a = validate_z_R(z2, R2)
    else:
        z2_a = np.asarray(z2, dtype=np.float64)
        if z2_a.shape != z1_a.shape or not np.all(np.isfinite(z2_a)) or np.any(np.abs(z2_a) > 1e100):
            raise ValueError("z2 must match z1 shape and contain finite values <= 1e100")
        R2_a = None

    if z1_a.shape != z2_a.shape:
        raise ValueError("z1 and z2 must have identical length")
    p = z1_a.shape[0]
    n1 = validate_optional_n(n1, "n1", p=p, allow_vector=True)
    n2 = validate_optional_n(n2, "n2", p=p, allow_vector=True)

    spec1 = prepare_spectral_ld(R1_a, device=device, n_threads=nt)
    spec2 = prepare_spectral_ld(R2_a, device=device, n_threads=nt) if R2_a is not None else None
    use_nat = (be != "numpy")
    if fit1 is not None:
        f1, z1_c = fit1, None
    else:
        f1, init1 = _solve_single_locus(z1_a, spec1, n=n1, device=device, backend=be, n_threads=nt, _return_clean_init=True)
        z1_c = _clean_for_coloc(z1_a, spec1, use_nat, nt, clean_init=init1)
    spec_t2 = spec1 if spec2 is None else spec2
    if fit2 is not None:
        f2, z2_c = fit2, None
    else:
        f2, init2 = _solve_single_locus(z2_a, spec_t2, n=n2, device=device, backend=be, n_threads=nt, _return_clean_init=True)
        z2_c = _clean_for_coloc(z2_a, spec_t2, use_nat, nt, clean_init=init2)

    pair_entries, rho, n_eff_pairs = _compute_pair_components(
        z1_a, z2_a, spec1, spec2, f1, f2, rho_overlap,
        v_alt1=v_alt1, v_alt2=v_alt2, backend=be, n_threads=n_threads,
        z1_clean=z1_c, z2_clean=z2_c,
    )
    priors = _default_locus_priors(
        p, n_pairs=n_eff_pairs, p1_per_snp=p1_per_snp, p12_frac=p12_frac,
    )
    lp = np.log(np.array([priors[f"p{k}"] for k in range(5)], dtype=np.float64))
    pp, lbf5, jh4 = _select_best_pair(pair_entries, lp)
    snp_pp = softmax_1d(jh4)

    return ColocResult(
        pp_h0=float(pp[0]), pp_h1=float(pp[1]), pp_h2=float(pp[2]), pp_h3=float(pp[3]), pp_h4=float(pp[4]),
        snp_pp_h4=snp_pp, rho_overlap=float(rho), priors=priors,
        diagnostics=_safe_lbf_diag(lbf5, len(pair_entries), rho_overlap is None),
    )


def coloc_batch(
    pairs: list[dict[str, Any]],
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
) -> dict[str, Any]:
    """Batch empirical-Bayes colocalization learning (p0..p4) directly via EM."""
    device, be, nt = validate_runtime_args(device, backend, n_threads)
    n_pairs = len(pairs)
    if n_pairs == 0:
        return {
            "results": [],
            "learned_priors": {"p0": 0.2, "p1": 0.2, "p2": 0.2, "p3": 0.2, "p4": 0.2},
            "diagnostics": {"n_pairs": 0, "em_iters": 0},
        }

    prepared = []
    active_v1: list[float] = []
    active_v2: list[float] = []
    for idx_p, item in enumerate(pairs):
        if not isinstance(item, dict) or "z1" not in item or "z2" not in item or "R" not in item:
            raise ValueError(f"pairs[{idx_p}] must be a dict containing 'z1', 'z2', and 'R'")
        z1_a, R1_a = validate_z_R(item["z1"], item["R"])
        R2_in = item.get("R2")
        if R2_in is not None:
            z2_a, R2_a = validate_z_R(item["z2"], R2_in)
        else:
            z2_a = np.asarray(item["z2"], dtype=np.float64)
            if not np.all(np.isfinite(z2_a)) or np.any(np.abs(z2_a) > 1e100):
                raise ValueError("z2 contains non-finite or extreme values in coloc_batch")
            R2_a = None
        if z2_a.ndim != 1 or z2_a.shape != z1_a.shape:
            raise ValueError("z1 and z2 must have identical 1D shape in coloc_batch")
        validate_optional_n(item.get("n1"), "n1", p=z1_a.shape[0], allow_vector=True)
        validate_optional_n(item.get("n2"), "n2", p=z1_a.shape[0], allow_vector=True)
        rho_ov = _validate_rho(item.get("rho_overlap"))
        spec1 = prepare_spectral_ld(R1_a, device=device, n_threads=nt)
        spec2 = prepare_spectral_ld(R2_a, device=device, n_threads=nt) if R2_a is not None else None
        use_nat = (be != "numpy")
        if item.get("fit1") is not None:
            f1, z1_c = item["fit1"], None
        else:
            f1, init1 = _solve_single_locus(z1_a, spec1, n=item.get("n1"), device=device, backend=be, n_threads=nt, _return_clean_init=True)
            z1_c = _clean_for_coloc(z1_a, spec1, use_nat, nt, clean_init=init1)
        spec_t2 = spec1 if spec2 is None else spec2
        if item.get("fit2") is not None:
            f2, z2_c = item["fit2"], None
        else:
            f2, init2 = _solve_single_locus(z2_a, spec_t2, n=item.get("n2"), device=device, backend=be, n_threads=nt, _return_clean_init=True)
            z2_c = _clean_for_coloc(z2_a, spec_t2, use_nat, nt, clean_init=init2)
        prepared.append((z1_a, z2_a, spec1, spec2, f1, f2, rho_ov, z1_c, z2_c))
        if f1.alpha.shape[0] > 0:
            for l in range(f1.alpha.shape[0]):
                v1_l = float(np.sum(f1.alpha[l] * f1.mu2[l]))
                if v1_l > 0.0 and math.isfinite(v1_l):
                    active_v1.append(v1_l)
        if f2.alpha.shape[0] > 0:
            for l in range(f2.alpha.shape[0]):
                v2_l = float(np.sum(f2.alpha[l] * f2.mu2[l]))
                if v2_l > 0.0 and math.isfinite(v2_l):
                    active_v2.append(v2_l)

    v_alt1 = math.exp((math.log(64.0) + len(active_v1) * math.log(max(1e-12, float(np.median(active_v1))))) / (1.0 + len(active_v1))) if active_v1 else 64.0
    v_alt2 = math.exp((math.log(64.0) + len(active_v2) * math.log(max(1e-12, float(np.median(active_v2))))) / (1.0 + len(active_v2))) if active_v2 else 64.0

    all_entries: list[list[tuple[np.ndarray, np.ndarray]]] = []
    all_rhos: list[float] = []
    all_rho_est: list[bool] = []
    for z1_a, z2_a, spec1, spec2, f1, f2, rho_ov, z1_c, z2_c in prepared:
        # coloc_batch learns locus-level EM priors (pi_0..pi_4) directly over each locus's
        # selected pair posteriors, so standalone per-pair n_pairs division is not applied here.
        entries, rho, _ = _compute_pair_components(
            z1_a, z2_a, spec1, spec2, f1, f2, rho_ov, v_alt1=v_alt1, v_alt2=v_alt2,
            backend=be, n_threads=n_threads, z1_clean=z1_c, z2_clean=z2_c,
        )
        all_entries.append(entries)
        all_rhos.append(rho)
        all_rho_est.append(rho_ov is None)

    pi = np.array([0.4, 0.2, 0.2, 0.1, 0.1], dtype=np.float64)
    pseudo = np.array([0.25, 0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    em_iters = 0
    for em_iters in range(1, 51):
        lp = np.log(np.maximum(pi, 1e-12))
        counts = pseudo.copy()
        for entries in all_entries:
            pp, _, _ = _select_best_pair(entries, lp)
            counts += pp
        pi_new = counts / np.sum(counts)
        if float(np.max(np.abs(pi_new - pi))) < 1e-5:
            pi = pi_new
            break
        pi = pi_new

    learned = {f"p{k}": float(pi[k]) for k in range(5)}
    lp_final = np.log(np.maximum(pi, 1e-12))
    results: list[ColocResult] = []
    for entries, rho, r_est in zip(all_entries, all_rhos, all_rho_est):
        pp, lbf5, jh4 = _select_best_pair(entries, lp_final)
        results.append(
            ColocResult(
                pp_h0=float(pp[0]), pp_h1=float(pp[1]), pp_h2=float(pp[2]), pp_h3=float(pp[3]), pp_h4=float(pp[4]),
                snp_pp_h4=softmax_1d(jh4), rho_overlap=float(rho), priors=dict(learned),
                diagnostics=_safe_lbf_diag(lbf5, len(entries), r_est),
            )
        )
    return {
        "results": results,
        "learned_priors": learned,
        "diagnostics": {"n_pairs": int(n_pairs), "em_iters": int(em_iters), "mean_rho_overlap": float(np.mean(all_rhos)), "v_alt1": float(v_alt1), "v_alt2": float(v_alt2)},
    }


def coloc_multi(
    z_list: list[np.ndarray],
    R: np.ndarray,
    n_list: list[float] | None = None,
    trait_names: list[str] | None = None,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
) -> dict[str, Any]:
    """Multi-trait colocalization returning colocalized trait clusters, pairwise PP.H4, and rho."""
    device, be, nt_arg = validate_runtime_args(device, backend, n_threads)
    T = len(z_list)
    if T < 2:
        raise ValueError("coloc_multi requires at least 2 traits")
    names: list[str | int] = list(trait_names) if trait_names is not None else list(range(T))
    if len(names) != T:
        raise ValueError("trait_names length mismatch")
    if n_list is not None and len(n_list) != T:
        raise ValueError("n_list length mismatch")

    z0, R_val = validate_z_R(z_list[0], np.asarray(R, dtype=np.float64))
    p = z0.shape[0]
    spec_m = prepare_spectral_ld(R_val, device=device, n_threads=nt_arg)
    z_arrs = []
    z_cleans = []
    fits = []
    for t in range(T):
        zt, _ = (z0, spec_m) if t == 0 else validate_z_R(z_list[t], spec_m)
        z_arrs.append(zt)
        n_t = validate_optional_n(n_list[t], f"n_list[{t}]", p=p, allow_vector=True) if (n_list is not None and n_list[t] is not None) else None
        ft, init_t = _solve_single_locus(zt, spec_m, n=n_t, device=device, backend=be, n_threads=nt_arg, _return_clean_init=True)
        fits.append(ft)
        z_cleans.append(_clean_for_coloc(zt, spec_m, be != "numpy", nt_arg, clean_init=init_t))

    pw_h4 = np.eye(T, dtype=np.float64)
    rho_mat = np.eye(T, dtype=np.float64)
    pair_res: dict[tuple[int, int], ColocResult] = {}

    for i in range(T):
        for j in range(i + 1, T):
            pair_entries, rho, n_eff_pairs = _compute_pair_components(
                z_arrs[i], z_arrs[j], spec_m, None, fits[i], fits[j], None,
                v_alt1=64.0, v_alt2=64.0, backend=be, n_threads=n_threads,
                z1_clean=z_cleans[i], z2_clean=z_cleans[j],
            )
            priors = _default_locus_priors(z_arrs[0].shape[0], n_pairs=n_eff_pairs)
            lp_p = np.log(np.array([priors[f"p{k}"] for k in range(5)], dtype=np.float64))
            pp, lbf5, jh4 = _select_best_pair(pair_entries, lp_p)
            cr = ColocResult(
                pp_h0=float(pp[0]), pp_h1=float(pp[1]), pp_h2=float(pp[2]), pp_h3=float(pp[3]), pp_h4=float(pp[4]),
                snp_pp_h4=softmax_1d(jh4), rho_overlap=float(rho), priors=priors,
                diagnostics=_safe_lbf_diag(lbf5, len(pair_entries), True),
            )
            pw_h4[i, j] = pw_h4[j, i] = cr.pp_h4
            rho_mat[i, j] = rho_mat[j, i] = cr.rho_overlap
            pair_res[(i, j)] = cr

    active: list[list[int]] = [[t] for t in range(T)]
    while len(active) >= 2:
        best_score = 0.0
        best_pair = (-1, -1)
        for ci in range(len(active)):
            for cj in range(ci + 1, len(active)):
                sc = float(min(pw_h4[a, b] for a in active[ci] for b in active[cj]))
                if sc > best_score:
                    best_score = sc
                    best_pair = (ci, cj)
        if best_score < 0.5 or best_pair[0] < 0:
            break
        ci, cj = best_pair
        active[ci] = sorted(active[ci] + active[cj])
        active.pop(cj)

    p = z_arrs[0].shape[0]
    lp = np.full(p, -math.log(p), dtype=np.float64)
    clusters: list[dict[str, Any]] = []
    for clu in active:
        if len(clu) < 2:
            continue
        pair_vals = [pw_h4[a, b] for idx_a, a in enumerate(clu) for b in clu[idx_a + 1 :]]
        post = float(np.clip(min(pair_vals), 0.0, 1.0))
        log_sp = lp.copy()
        for idx_a, a in enumerate(clu):
            for b in clu[idx_a + 1 :]:
                sp_ab = np.maximum(pair_res[(a, b)].snp_pp_h4, 1e-300)
                log_sp += np.log(sp_ab)
        snp_pp = softmax_1d(log_sp)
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
        "pairwise_pp_h4": pw_h4.tolist(),
        "rho_matrix": rho_mat.tolist(),
        "diagnostics": {
            "n_traits": int(T),
            "n_clusters": int(len(clusters)),
            "n_variants": int(p),
        },
    }
