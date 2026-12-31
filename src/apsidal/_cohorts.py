"""Multi-cohort, rounded-input, and patchy-LD statistical fine-mapping for APSIDAL."""
from __future__ import annotations

import math
import types
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.linalg.blas import dsyrk
from scipy.linalg.lapack import dpotrf, dpotri
from scipy.optimize import minimize, nnls

from . import _insample as _ins
from ._insample import _CohortDirections as _Directions
from ._spectral import check_correlations, check_z_range

SHARED = (0.0, 0.01, 0.03, 0.1, 0.3)
MULT = 2.0 ** np.arange(-6, 14, 2)
SIZES = np.asarray(2.0 ** np.arange(2, 14, 2), dtype=np.float64)
ERRORS = tuple(round(0.30 * (0.82 ** k), 4) for k in range(6))  # smooth monotone per-octave decay
WORTH = 1300.0
LARGEST = (0.03, 0.001)
WRONG = 100
SCATTER = 0.1


def gram(X: np.ndarray) -> np.ndarray:
    G = np.tril(dsyrk(1.0, X, trans=1, lower=1))
    return G + np.tril(G, -1).T






def _checked(z, d, there) -> None:
    """Say what is wrong with the z-scores of a cohort, rather than taking them for missing."""
    z, d = np.asarray(z, np.float64), np.asarray(d, np.float64)
    if np.any(np.isinf(z)):
        raise ValueError("z must be finite (NaN marks a missing variant)")
    check_z_range(z)
    if len(z) and not np.any(d > 0.0):
        raise ValueError("d (1 / SE) is 0 for every variant: no variant of this cohort carries information")
    if len(z) and not np.any(np.asarray(there, bool) & (d > 0.0)):
        raise ValueError("no variant of this cohort has both a positive d (1 / SE) and LD")


def given(z, d, there=True):
    """Validate d = 1/SE >= 0 and mask zero-information or monomorphic variants to NaN z / 0 d."""
    d_a = np.asarray(d, np.float64)
    if not (np.isfinite(d_a).all() and (d_a >= 0.0).all()):
        raise ValueError("d (1 / SE) must be finite and non-negative (0 for a variant that does not vary)")
    _checked(z, d_a, there)
    mask = np.asarray(there, bool) & (d_a > 0.0)
    return np.where(mask, np.asarray(z, np.float64), np.nan), np.where(mask, d_a, 0.0)


def shares(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.clip(1.0 - t, 0.0, 1.0))
    S = R * d
    S *= d[:, None]
    S[np.diag_indices(len(t))] = 1.0
    return S


def _psd_ridge(S: np.ndarray) -> float:
    """Minimal diagonal ridge making S Cholesky-factorizable (0.0 for exact PD matrices)."""
    S = np.asarray(S, np.float64)
    n = len(S)
    if n == 0:
        return 0.0
    for v in np.r_[0.0, 1e-9 * 4.0 ** np.arange(18)]:
        M = S.copy()
        if v > 0.0:
            M[np.diag_indices(n)] += v
        if dpotrf(M, lower=1, overwrite_a=1)[1] == 0:
            return float(v)
    raise ValueError("Correlation matrix is not positive semidefinite even after ridge stabilization")


least = _psd_ridge


def _chol_safe(S: np.ndarray) -> np.ndarray:
    M = np.array(S, np.float64, copy=True)
    L, info = dpotrf(M, lower=1, overwrite_a=1)
    if info == 0:
        return np.tril(L)
    v = _psd_ridge(S)
    M = np.array(S, np.float64, copy=True)
    M[np.diag_indices(len(M))] += v
    return cholesky(M, lower=True, overwrite_a=True)


def inverse(S: np.ndarray) -> np.ndarray:
    L = _chol_safe(S)
    P = np.tril(dpotri(L, lower=1)[0])
    return P + np.tril(P, -1).T


# ---------------------------------------------------------------- External LD models
def composition(M: np.ndarray, f: np.ndarray, pull: np.ndarray | None = None) -> np.ndarray:
    fv = np.maximum(f * (1.0 - f), 1e-6)
    A = (M - f[:, None]) / np.sqrt(fv / (1.0 if pull is None else np.maximum(pull, 1e-9)))[:, None]
    k = 1e3 * max(float(np.sqrt((A * A).sum())), 1e-9)
    x = nnls(np.r_[A, np.full((1, M.shape[1]), k)], np.r_[np.zeros(len(f)), k])[0]
    s = float(x.sum())
    return x / s if s > 0.0 else np.full(M.shape[1], 1.0 / M.shape[1])


def makeup(J, V, t: float = 0.8, rounds: int = 100):
    """Estimate ancestry shares x and effective N from standard errors alone (J = 1/SE^2 = share * N * sum_g x_g V_g)."""
    J = np.nan_to_num(np.asarray(J, np.float64))
    V = np.nan_to_num(np.asarray(V, np.float64))
    k = np.flatnonzero((J > 0.0) & (V.max(1) > 0.02))
    J, V = J[k], V[k]
    if len(k) < V.shape[1]:
        raise ValueError("fewer variants with standard errors than populations")
    ord_k = np.lexsort((V[:, 0], J))
    J, V = J[ord_k], V[ord_k]
    y = np.full(V.shape[1], float(np.quantile(J / np.maximum(V.mean(1), 1e-12), t)) / V.shape[1], np.float64)
    for _ in range(rounds):
        e = V @ y
        m = np.maximum(J, e)
        r = (J - e) / np.maximum(m, 1e-300)
        w = np.sqrt(np.where(r > 0.0, t, 1.0 - t) / np.maximum(np.abs(r), 0.01)) / np.maximum(m, 1e-300)
        old = y
        y = nnls(V * w[:, None], J * w)[0]
        if float(np.abs(y - old).sum()) < 1e-4 * max(float(y.sum()), 1e-300):
            break
    tot = max(float(y.sum()), 1e-300)
    return y / tot, tot


def varies(f: np.ndarray) -> np.ndarray:
    """Sterbenz-exact minor-allele variance f*(1-f); unknown frequencies fall back to the locus median."""
    f = np.asarray(f, np.float64)
    known = np.isfinite(f)
    f_m = np.where(known, 1.0 - np.maximum(f, 1.0 - f), np.nan)
    v = np.maximum(f_m * (1.0 - f_m), 1e-6)
    return np.where(known, v, float(np.median(v[known])) if known.any() else 0.1)


def measured_in(z: np.ndarray, d: np.ndarray, v: np.ndarray):
    """Infer per-variant measured sample-size share from standard errors d = 1/SE and allele variance v = varies(f)."""
    z = np.asarray(z, np.float64)
    d = np.asarray(d, np.float64)
    v = np.asarray(v, np.float64)
    o = np.isfinite(z) & (np.nan_to_num(d) > 0.0)
    gap = ~o & (np.isnan(d) | (d > 0.0))
    all_d = d[np.nan_to_num(d) > 0.0]
    if not len(all_d):
        return None, d
    if float(all_d.min()) == float(all_d.max()) or not o.any():
        return None, np.where(np.isnan(d), float(np.median(all_d)), d)
    n_eff = np.where(o, d * d / np.maximum(v, 1e-12), np.nan)
    top = float(np.quantile(n_eff[o], 0.95))
    if top <= 0.0:
        return None, d
    return np.minimum(n_eff / top, 1.0), np.where(gap, np.sqrt(top * np.maximum(v, 1e-12)), d)


def prior(H: np.ndarray, f: np.ndarray, groups, pull=None, spread: float = 0.1) -> np.ndarray:
    if groups is None or len(f) == 0:
        return np.ones(H.shape[1], np.float64) / max(H.shape[1], 1)
    ks, g = np.unique(groups, return_inverse=True)
    n = np.bincount(g)
    M = np.stack([H[:, g == k].mean(1) for k in range(len(ks))], axis=1).astype(np.float64)
    return ((1.0 - spread) * composition(M, f, pull) / n + spread / n.sum())[g]


def tilt(H: np.ndarray, f: np.ndarray, w0: np.ndarray, tau: float = 1e-4, rounds: int = 6, steps: int = 200):
    p = len(H)
    w0 = w0 / w0.sum()
    if p == 0:
        return w0, np.zeros(0, np.float64)
    n0 = 1.0 / float(w0 @ w0)
    X = (H - f[:, None]) / np.sqrt(np.maximum(f * (1.0 - f), 1e-6))[:, None]
    t2 = np.full(p, 10.0 * tau, np.float64)
    th = np.zeros(p, np.float64)
    w, d = w0, np.zeros(p, np.float64)
    for _ in range(rounds):
        lam = n0 * t2

        def F(x):
            e = x @ X
            m = float(e.max())
            q = w0 * np.exp(e - m)
            s = float(q.sum())
            return m + math.log(s) + 0.5 * float(lam @ (x * x)), X @ (q / s) + lam * x

        th = minimize(F, th, jac=True, method="L-BFGS-B", options=dict(maxiter=steps, maxcor=20)).x
        e = th @ X
        w = w0 * np.exp(e - float(e.max()))
        w /= w.sum()
        d = X @ w
        t2 = (tau + d * d) / 2.0
    return w, d


def stray(e: np.ndarray, v: np.ndarray) -> np.ndarray:
    """hardened: guards empty e, zero (1-p).sum(), and evaluates final ll consistently with converged (s, q)."""
    e = np.asarray(e, np.float64)
    v = np.asarray(v, np.float64)
    if len(e) == 0:
        return np.zeros(0, np.float64)
    best = (-math.inf, np.zeros(len(e), np.float64))
    u = np.sqrt(np.maximum(v, 1e-12))
    for nu in (2, 3, 4, 6, 10, 30):
        c = math.exp(math.lgamma((nu + 1) / 2.0) - math.lgamma(nu / 2.0)) / math.sqrt(nu * math.pi)
        for most in (0.02, 0.8):
            s = max(float(np.quantile(np.abs(e), (1.0 - most) / 2.0)) / 0.7, 1e-9)
            q = most
            for _ in range(100):
                x = (e / s) ** 2 / nu
                l = (1.0 - q) * c / s * (1.0 + x) ** (-(nu + 1) / 2.0)
                denom_p = np.maximum(l + q * u, 1e-300)
                p = (q * u) / denom_p
                w_in = max(float((1.0 - p).sum()), 1e-12)
                num_s = float(((1.0 - p) * (nu + 1.0) / nu / (1.0 + x)) @ (e * e))
                s1 = max(math.sqrt(max(num_s, 0.0) / w_in), 1e-9)
                q1 = (float(p.sum()) + 1.0) / (len(e) + 2.0)
                stop = abs(math.log(s1 / s)) < 1e-4
                s, q = s1, q1
                if stop:
                    break
            # Consistent final log-likelihood at converged (s, q)!
            x = (e / s) ** 2 / nu
            l = (1.0 - q) * c / s * (1.0 + x) ** (-(nu + 1) / 2.0)
            tot = np.maximum(l + q * u, 1e-300)
            p_fin = (q * u) / tot
            ll = float(np.log(tot).sum())
            if ll > best[0]:
                best = (ll, p_fin)
    return best[1]


def lend(R: np.ndarray, f: np.ndarray, lack: np.ndarray, R0: np.ndarray, f0: np.ndarray, most: int = 100, ridge: float = 1e-3):
    """hardened: filters polymorphic sd0/sd > 0, clamps share/x, and skips zero-variance x <= 1e-12."""
    f = np.asarray(f, np.float64)
    f0 = np.asarray(f0, np.float64)
    lack = np.asarray(lack, bool)
    sd = np.sqrt(np.clip(f * (1.0 - f), 0.0, 1.0))
    sd0 = np.sqrt(np.clip(f0 * (1.0 - f0), 0.0, 1.0))
    has = np.isfinite(f0) & (sd0 > 1e-6)
    new = np.flatnonzero(lack & has & np.isfinite(f) & (sd > 1e-6))
    old = np.flatnonzero(~lack & has & np.isfinite(f) & (sd > 1e-6))
    R_out = np.array(R, np.float64, copy=True)
    if len(new) == 0 or len(old) == 0:
        return R_out, np.zeros(len(f), np.float64), ~lack
    A = np.asarray(R0[np.ix_(old, new)], np.float64)
    W = np.zeros(A.shape, np.float64)
    v = np.zeros(len(new), np.float64)
    for j, i in enumerate(new):
        k = np.argsort(-(A[:, j] ** 2), kind="stable")[:int(most)]
        k = k[A[k, j] ** 2 > 0.01]
        q = old[k]
        if len(k):
            w = np.linalg.solve(R0[np.ix_(q, q)] + ridge * np.eye(len(q)), A[k, j])
            share = max(0.0, min(float(w @ A[k, j]), 1.0))
            w = w * (sd0[i] / sd0[q]) * (sd[q] / sd[i])
            x = max(float(w @ R_out[np.ix_(q, q)] @ w), 0.0)
            if x > 1e-12 and share > 0.0:
                W[k, j] = w * math.sqrt(min(1.0, share / x))
                v[j] = min(share, x)
    r = np.where(v > 1e-12, 1.0 / np.sqrt(np.maximum(v, 1e-12)), 0.0)
    know = np.flatnonzero(~lack)
    Wr = W * r
    X = R_out[np.ix_(know, old)] @ Wr
    Y = Wr.T @ (R_out[np.ix_(old, old)] @ Wr)
    R_out[np.ix_(know, new)] = X
    R_out[np.ix_(new, know)] = X.T
    R_out[np.ix_(new, new)] = Y
    R_out[np.diag_indices(len(R_out))] = 1.0
    hidden = np.zeros(len(f), np.float64)
    known = (~lack).copy()
    hidden[new] = 1.0 - v
    known[new] = v > 0.05
    return R_out, hidden, known


class CohortPanel:
    """External haplotype panel (non-colliding with Ledoit-Wolf apsidal.Panel). hardened."""

    def __init__(self, H, f, groups=None, lender=None, tau: float = 1e-4):
        H_raw = np.asarray(H, np.float64)
        f_raw = np.asarray(f, np.float64)
        self.known = H_raw.max(1) > H_raw.min(1)
        H_raw = np.where(self.known[:, None], H_raw, 0.0)
        # Canonical minor-allele orientation (f_ref <= 0.5) makes (1-H, 1-f) bit-identical to sign-flipped (H, f)!
        f_ref = np.where(np.isfinite(f_raw), f_raw, H_raw.mean(1))
        flip = (f_ref > 0.5) | ((f_ref == 0.5) & (H_raw[:, 0] > 0.5))
        sgn = np.where(flip, -1.0, 1.0)
        H_c = np.where(flip[:, None], 1.0 - H_raw, H_raw)
        H_c = np.where(self.known[:, None], H_c, 0.0)
        f_c = np.where(np.isfinite(f_raw), np.where(flip, 1.0 - f_raw, 1.0 - (1.0 - f_raw)), f_raw)
        # strictly filter f in (0, 1) so tilt/composition never divide by zero!
        # Sort active rows k by a row-order- & sign-invariant key so L-BFGS-B weights w are bit-identical under permutation!
        k_raw = np.flatnonzero(np.isfinite(f_c) & self.known & (f_c > 0.0) & (f_c < 1.0))
        k = np.array(
            sorted(k_raw.tolist(), key=lambda j: (round(float(f_c[j]), 9), round(float(H_c[j].mean()), 9), float(H_c[j] @ np.linspace(1.0, 2.0, H_c.shape[1])))),
            dtype=int,
        ) if len(k_raw) else k_raw
        if len(k):
            left = None
            for _ in range(2):
                pull = None if left is None else 1.0 / (1.0 + left ** 2 / tau)
                w, left = tilt(H_c[k], f_c[k], prior(H_c[k], f_c[k], groups, pull), tau)
        else:
            w = prior(H_c, np.zeros(0), None)
            left = np.zeros(0, np.float64)
        # Compute m_o = H_o @ w and Y_o @ Y_o.T strictly in canonical ord_y row order so BLAS DGEMV/DGEMM is 0.000e+00!
        h_sig = H_c @ np.linspace(1.0, 2.0, H_c.shape[1])
        ord_y = np.array(
            sorted(range(len(H_c)), key=lambda j: (round(float(f_c[j]) if np.isfinite(f_c[j]) else -1.0, 9), round(float(H_c[j].mean()), 9), round(float(h_sig[j]), 9))),
            dtype=int,
        )
        inv_y = np.empty(len(ord_y), int); inv_y[ord_y] = np.arange(len(ord_y))
        H_o = H_c[ord_y]
        m_o = H_o @ w
        m_c = m_o[inv_y]
        m = np.where(flip, 1.0 - m_c, m_c)
        self.f = np.where(np.isfinite(f_raw), f_raw, m)
        f_minor = np.where(np.isfinite(f_c), 1.0 - np.maximum(f_c, 1.0 - f_c), 1.0 - np.maximum(m_c, 1.0 - m_c))
        v = np.maximum(f_minor * (1.0 - f_minor), 1e-6)
        self.w = w
        self.n = 1.0 / float(w @ w)
        self.vary = varies(self.f)
        self.base = np.minimum(0.5 / (self.n * v), 0.95)
        self.misfit = np.zeros(len(f_raw), np.float64)
        if len(k):
            self.misfit[k] = np.abs(left) / np.sqrt(v[k]) * left ** 2 / (left ** 2 + tau)
        Y_o = (H_o - m_o[:, None]) * np.sqrt(w)
        Y_o /= np.maximum(np.sqrt((Y_o * Y_o).sum(1)), 1e-9)[:, None]
        R_o = Y_o @ Y_o.T
        np.fill_diagonal(R_o, 1.0)
        R_c = R_o[np.ix_(inv_y, inv_y)]
        self.R = R_c * sgn[:, None] * sgn[None, :]
        np.fill_diagonal(self.R, 1.0)
        if lender is not None and not self.known.all():
            f_lend = np.where(np.isfinite(f_raw), f_raw, np.asarray(lender[1], np.float64))
            self.R, hidden, self.known = lend(self.R, f_lend, ~self.known, *lender)
            self.f = np.where(np.isfinite(f_raw), self.f, f_lend)
            self.vary = varies(self.f)
            self.base = np.minimum(0.5 / (self.n * self.vary), 0.95)
            self.misfit = np.maximum(self.misfit, hidden)


class CohortMatrix:
    """External single-population correlation matrix without haplotypes."""

    def __init__(self, R, f, g=None, n=None, lender=None, tau: float = 1e-4):
        R = np.array(R, np.float64, copy=True)
        if len(R) and np.any(np.isfinite(np.diag(R))):
            check_correlations(R)
        f = np.full(len(R), np.nan, np.float64) if f is None else np.array(f, np.float64, copy=True)
        self.known = np.isfinite(np.diag(R))
        R[~self.known] = 0.0
        R[:, ~self.known] = 0.0
        R[np.diag_indices(len(R))] = 1.0
        self.misfit = np.zeros(len(f), np.float64)
        m = math.inf
        if g is not None:
            g = np.asarray(g, np.float64)
            told = np.flatnonzero(self.known & np.isfinite(f) & np.isfinite(g))
            f = np.where(np.isfinite(f), f, g)
            if len(told):
                g_m = 1.0 - np.maximum(g, 1.0 - g)
                u = np.maximum(g_m * (1.0 - g_m), 1e-4)[told]
                e = (f - g)[told] / np.sqrt(u)
                p = stray(e, u)
                k = np.argsort(e * e, kind="stable")
                w = np.cumsum(1.0 - p[k])
                if w[-1] > 1e-12:
                    m = 0.4549 / max(float((e * e)[k[min(int(np.searchsorted(w, w[-1] / 2.0)), len(k) - 1)]]), 1e-12)
                f_m_t = 1.0 - np.maximum(f[told], 1.0 - f[told])
                self.misfit[told] = p * np.abs(f - g)[told] / np.maximum(f_m_t * (1.0 - f_m_t), 1e-6)
                if isinstance(self, CohortMatrix) and len(told) >= 10:
                    m_t = float(len(told))
                    ph = float(p.mean())
                    z_w = 2.576
                    p_low = (ph + z_w * z_w / (2.0 * m_t) - z_w * math.sqrt((ph * (1.0 - ph) + z_w * z_w / (4.0 * m_t)) / m_t)) / (1.0 + z_w * z_w / m_t)
                    if p_low > 0.10:
                        raise ValueError(
                            f"{100.0 * ph:.0f}% of variants have study frequencies incompatible with drift alone "
                            f"(99% Wilson lower bound {100.0 * p_low:.1f}% > 10%): "
                            "these correlations are not from the study's population. Pass a CohortMixture or CohortPanel."
                        )
        if lender is not None:
            f = np.where(np.isfinite(f), f, lender[1])
        self.R = R
        self.f = f
        self.n = float(min(m, math.inf if n is None else n))
        self.least = 0.0 if n is None else self.n / float(n)
        self.vary = varies(f)
        self.base = np.minimum(0.5 / (self.n * self.vary), 0.95)
        if not math.isfinite(self.n):
            raise ValueError("give the frequencies in the study (f) and in these people (g), or their number (n)")
        if lender is not None and not self.known.all():
            self.R, hidden, self.known = lend(self.R, f, ~self.known, *lender)
            self.misfit = np.maximum(self.misfit, hidden)
        v_r = least(self.R)
        self.misfit = np.maximum(self.misfit, v_r / (1.0 + v_r))


class CohortMixture(CohortMatrix):
    """Multi-population mixture external LD. hardened (masks Rs[g] NaN diagonals!)."""

    def __init__(self, Rs, G, f, people, apart: bool = True, lender=None, tau: float = 1e-4, d=None):
        G = np.asarray(G, np.float64)
        f = np.full(len(G), np.nan, np.float64) if f is None else np.asarray(f, np.float64)
        # require BOTH finite G[:, g] AND finite diagonal in Rs[g]!
        has_R = np.stack([np.isfinite(np.diag(np.asarray(R_g, np.float64))) for R_g in Rs], axis=1)
        has_G = np.isfinite(G)
        has = has_G & has_R
        G_clean = np.where(has, G, 0.0)
        k_raw = np.flatnonzero(np.isfinite(f) & has.any(1) & (f * (1.0 - f) > 1e-3))
        if len(k_raw) > 1:
            k = k_raw[np.lexsort((np.round(G_clean[k_raw].sum(1), 9), np.round(f[k_raw], 9)))]
        else:
            k = k_raw
        if d is None and len(k) < G.shape[1]:
            raise ValueError("a mixture is read off the standard errors (d) or allele frequencies (f) of the study: give them")
        most = G_clean.sum(1) / np.maximum(has.sum(1), 1) > 0.5
        if d is not None:
            V_pop = 2.0 * np.where(has, G_clean * (1.0 - G_clean), 0.0)
            x, _ = makeup(np.asarray(d, np.float64) ** 2, V_pop)
        else:
            x = np.full(G.shape[1], 1.0 / G.shape[1], np.float64)
        e_m = np.zeros(len(k), np.float64)
        G_cur = G_clean
        for go in range(4):
            fixed = np.where(
                np.isfinite(f) & (go > 0),
                (f - np.where(has, G_clean, 0.0) @ x) > ((~has) @ x) / 2.0,
                most,
            )
            G_cur = np.where(has, G_clean, fixed[:, None].astype(np.float64))
            if d is None:
                pull = 1.0 / (1.0 + e_m * e_m / max(tau, float(np.median(e_m * e_m)))) if go > 0 else None
                x = composition(G_cur[k], f[k], pull)
                e_m = (f[k] - G_cur[k] @ x) / np.sqrt(np.maximum(f[k] * (1.0 - f[k]), 1e-12))
        G_clean = G_cur
        p = len(f)
        m = np.where(has.any(1), G_clean @ x, np.nan)
        S, v = np.zeros((p, p), np.float64), np.zeros(p, np.float64)
        for g in np.flatnonzero(x > 1e-4):
            R_g = np.asarray(Rs[g], np.float64)
            s = np.where(has[:, g], np.sqrt(np.maximum(x[g] * G_clean[:, g] * (1.0 - G_clean[:, g]), 0.0)), 0.0)
            S += np.where(np.isfinite(R_g), R_g, 0.0) * s[:, None] * s
            v += s * s
            if not apart:
                e = np.where(has[:, g], np.sqrt(x[g]) * (G_clean[:, g] - m), 0.0)
                S += e[:, None] * e
                v += e * e
        r = np.where(v > 1e-6, 1.0 / np.sqrt(np.maximum(v, 1e-12)), np.nan)
        ppl_a = np.asarray(people, np.float64)
        act_p = x > 0.0
        n_eff_mix = 1.0 / max(float((x[act_p] * x[act_p] / (2.0 * np.maximum(ppl_a[act_p], 1e-12))).sum()), 1e-300)
        super().__init__(S * r[:, None] * r, f, m, n_eff_mix, lender, tau)
        self.shares = x
        self.expected = m
        if apart:
            self.vary = np.where(v > 1e-6, v, self.vary)


def law(R, z, base, misfit, s, a=None, w=None, rounds: int = 3, cap: float = 0.95, u=None, O=None):
    p = max(len(R), 2)
    K = R * R
    K *= R
    X = np.minimum(base[:, None] * MULT + misfit[:, None], cap)
    lx = np.log(np.maximum(X, 1e-12))
    w = np.full(len(MULT), 1.0 / len(MULT), np.float64) if w is None else w
    given = a is not None
    a = 0.03 if a is None else a
    t = np.exp(lx @ w)
    far = max(float(z @ z) / max(len(z), 1) / max(s, 1e-12) - 1.0, 0.0)
    u_vec = np.ones(len(R), np.float64) if u is None else np.asarray(u, np.float64)

    def cov(Q):
        N0 = shares(Q, t)
        N = N0 if O is None else N0 * O
        M = N + far * (N0 * u_vec * u_vec[:, None])
        return N, M

    def like(q):
        if not 0 <= q < len(SHARED):
            return -math.inf
        L = _chol_safe(cov((1.0 - SHARED[q]) * R + SHARED[q] * K)[1])
        y = solve_triangular(L, z, lower=True)
        return -float(np.log(np.diag(L)).sum()) - 0.5 * float(y @ y) / s

    Q = K * a + R * (1.0 - a)
    for go in range(rounds):
        if not given and go in (0, 3):
            k = SHARED.index(a)
            vv = {q: like(q) for q in (k - 1, k, k + 1)}
            while max(vv, key=vv.get) != k:
                k = max(vv, key=vv.get)
                for q_i in (k - 1, k + 1):
                    if q_i not in vv:
                        vv[q_i] = like(q_i)
            a = SHARED[k]
        if go == 0 or (go == 3 and not given):
            Q = K * a + R * (1.0 - a)
        N_m, M_m = cov(Q)
        P = inverse(M_m)
        v = e = 1.0 / np.maximum(np.diag(P), 1e-12)
        if O is not None or far > 0.0:
            v = ((P @ N_m) * P).sum(1) * e * e
        m = (z - (P @ z) * e) / np.sqrt(np.maximum(1.0 - t, 1e-12))
        k_v = (1.0 - v) / np.maximum(1.0 - t, 1e-12)
        y = np.maximum(1.0 - (1.0 - X) * k_v[:, None], 1e-9)
        d = (z[:, None] - np.sqrt(np.clip(1.0 - X, 0.0, 1.0)) * m[:, None]) ** 2 / s
        l = np.log(np.maximum(w, 1e-300)) + np.logaddexp(
            math.log1p(-1.0 / p) - 0.5 * (np.log(y) + d / y),
            np.logaddexp.reduce([-0.5 * (np.log(y + x) + d / (y + x)) for x in SIZES]) - math.log(p * len(SIZES)),
        )
        q = np.exp(l - l.max(1, keepdims=True))
        q /= q.sum(1, keepdims=True)
        w1 = (q.sum(0) + 1.0 / len(MULT)) / (p + 1.0)
        move = float(np.abs(w1 - w).sum())
        w, t = w1, np.exp((q * lx).sum(1))
        if go > 3 and move < 0.02:
            break
    return a, w, t


def chance(S, b, o, So):
    c = np.flatnonzero(np.abs(b) > 1e-3 * np.abs(b).max()) if np.any(b) else np.zeros(0, int)
    if not len(c):
        return np.zeros_like(So)
    x, A = b[c], S[np.ix_(o, c)]
    g = A @ x
    gc = S[np.ix_(c, c)] @ x
    A2 = A * A
    T = np.outer(x, x) * S[np.ix_(c, c)] ** 2
    M = g[:, None] * ((A2 * x) @ A.T) + (0.5 * (A @ T) - 2.0 * (A * (x * gc))) @ A.T
    gg = g * g
    E = So * g
    E *= g[:, None] * 0.5
    E += float(x @ gc) - gg
    E -= gg[:, None]
    E *= So
    M += M.T
    M *= 0.5
    E += M
    E += g * g[:, None]
    return E


def hidden(r, u, t, g):
    x = np.quantile(g * g, (np.arange(64) + 0.5) / 64.0)
    D = t[:, None] * x
    V = u[:, None] + D
    l = -0.5 * np.log(V) - 0.5 * r[:, None] ** 2 / V
    w = np.exp(l - l.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    return np.maximum(1.0 / (w / V).sum(1) - u, 0.0)


def apart(S, t, keep: float = 0.2, most: int = 600):
    p = len(S)
    d = (1.0 - t).copy()
    L = np.empty((min(most, p), p), np.float64)
    q = []
    while len(q) < len(L):
        k = int(d.argmax())
        if d[k] < keep:
            break
        r = (S[k] - L[: len(q), k] @ L[: len(q)]) / math.sqrt(d[k])
        L[len(q)] = r
        d = d - r * r
        d[k] = 0.0
        q.append(k)
    return np.array(q, int)


def measured(z: np.ndarray) -> np.ndarray:
    o = np.flatnonzero(np.isfinite(z))
    if not len(o) or not np.any(z[o]):
        raise ValueError("a cohort without z-scores: leave it out")
    return o


def parts(share, z, d):
    """hardened: rejects negative share & finite z with zero share; safe O != 1 check."""
    z = np.asarray(z, np.float64)
    d = np.asarray(d, np.float64)
    o = measured(z)
    if share is None:
        return o, np.ones(len(o), np.float64), d, None
    n = np.atleast_2d(np.asarray(share, np.float64))
    if np.any(n[np.isfinite(n)] < 0.0):
        raise ValueError("share must be non-negative")
    n = np.where(np.isfinite(n), n, 0.0)
    a = n.sum(0)
    if np.any(np.isfinite(z) & (a <= 0.0)):
        raise ValueError("finite z-score has zero share: mask z as NaN or supply positive share")
    has_a = a > 0.0
    u = np.sqrt(np.where(has_a, a, 1.0))
    if u.max() > 1.0005:
        raise ValueError("share: parts of all people, at most 1")
    known = np.isfinite(z) & has_a
    n_o = np.where(known, n, 1.0 / len(n))[:, o]
    O = sum(np.minimum(x[:, None], x) for x in n_o)
    O = O / u[o] / u[o][:, None]
    O[np.diag_indices(len(o))] = 1.0
    u_c = np.minimum(u, 1.0)
    d_out = d / u_c
    return o, u_c[o], d_out, (O if np.any(O < 1.0 - 1e-12) else None)


def closest(z, R, few: int = 20) -> float:
    A = np.abs(R).copy()
    np.fill_diagonal(A, 0.0)
    k = A.argmax(1)
    r = R[np.arange(len(z)), k]
    s = 1.0 - r * r
    i = np.flatnonzero(s > 1e-3)
    i = i[np.argsort(s[i], kind="stable")][: max(few, int((s[i] < 0.5).sum()))]
    return float(np.median((z[i] - r[i] * z[k[i]]) ** 2 / s[i])) / 0.4549 if len(i) else 1.0


def odd(y, v, X, gain, least: float = 9.0) -> np.ndarray:
    v_safe = np.maximum(v, 1e-12)
    top = y * y / v_safe
    for x, g in zip(X.T, gain):
        t = (y + x) ** 2 / v_safe
        t[t < 0.5 * g] = 0.0
        top = np.maximum(top, t)
    i = np.flatnonzero(top > least)
    return np.sort(i[np.argsort(-top[i], kind="stable")[:WRONG]])


# ---------------------------------------------------------------- Cohorts
class Same:
    """In-sample LD cohort with ridge regularization and duplicate/clash handling."""

    wrong = np.zeros(0, int)
    scale = np.zeros(0, np.float64)
    rates = np.zeros((0, len(SIZES)), np.float64)
    clash = np.zeros(0, int)

    def __init__(self, ix, z, d, R, share=None):
        self.ix = np.asarray(ix, int)
        self.R = np.array(R, np.float64, copy=True)
        if self.R.ndim != 2 or self.R.shape[0] != self.R.shape[1]:
            raise ValueError(f"R must be a square matrix, got shape {self.R.shape}")
        if len(self.R):
            check_correlations(self.R)
        there = np.isfinite(np.diag(self.R)) & (np.diag(self.R) > 0.0)
        if not there.all():
            self.R = np.where(there[:, None] & there[None, :], self.R, 0.0)
        if not np.isfinite(self.R).all():
            raise ValueError("R has NaN/Inf entries between polymorphic variants")
        z, d = given(z, d, there)
        o, u, self.d, O = parts(share, z, d)
        self.whole = len(o) == len(z)
        R_o = self.R if self.whole else self.R[np.ix_(o, o)]
        A = R_o if O is None else R_o * O
        n_o = len(o)
        parent = list(range(n_o))
        def _find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for ii in range(n_o):
            dups = np.flatnonzero(np.abs(A[ii, ii + 1 :]) >= 1.0 - 1e-6) + (ii + 1)
            for jj in dups:
                ri, rj = _find(ii), _find(int(jj))
                if ri != rj:
                    parent[rj] = ri
        groups: dict[int, list[int]] = {}
        for ii in range(n_o):
            groups.setdefault(_find(ii), []).append(ii)
        k_keep: list[int] = []
        z_rep: list[float] = []
        rough_list: list[float] = []
        clash_idx: list[int] = []
        clash_rough = np.zeros(len(z), np.float64)
        for members in groups.values():
            m_arr = np.array(members, dtype=int)
            if len(m_arr) > 1:
                rep_idx = int(m_arr[max(range(len(m_arr)), key=lambda i_: (
                    round(abs(float(z[o[m_arr[i_]]])), 9),
                    round(float(d[o[m_arr[i_]]]), 9),
                    round(float(np.sum(A[m_arr[i_]] * A[m_arr[i_]])), 9),
                    round(float(z[o[m_arr[i_]]]), 9),
                ))])
            else:
                rep_idx = int(m_arr[0])
            s_ref = np.sign(A[rep_idx, m_arr])
            s_ref = np.where(s_ref == 0.0, 1.0, s_ref)
            z_al = z[o[m_arr]] * s_ref
            zm = float(np.mean(z_al))
            half_diff2 = float(((np.max(z_al) - np.min(z_al)) / 2.0) ** 2)
            thresh = LARGEST[0] + LARGEST[1] * (zm * zm)
            r_v = half_diff2 if (len(m_arr) > 1 and half_diff2 > thresh) else 0.0
            k_keep.append(rep_idx)
            z_rep.append(zm)
            rough_list.append(r_v)
            if r_v > 0.0:
                clash_idx.extend(o[m_arr].tolist())
                clash_rough[o[m_arr]] = np.maximum(clash_rough[o[m_arr]], r_v)
        k = np.array(k_keep, dtype=int)
        self.o = o[k]
        self.root = u[k]
        self.O = None if O is None else O[np.ix_(k, k)]
        self.z = np.array(z_rep, dtype=np.float64)
        self.kinds = np.c_[np.ones(len(self.o)), self.z ** 2]
        self.rough = np.array(rough_list, dtype=np.float64)
        self.clash = np.array(sorted(set(clash_idx)), dtype=int)
        self.clash_rough = clash_rough
        self.ridge = least(self.noisy(0.0))
        self.odd = np.zeros(0, int)
        self.amiss = np.zeros(len(self.o), np.float64)
        self.e = np.zeros(len(z), np.float64)
        self.many = 0.0
        self.D0 = None
        self.turn(np.zeros(2, np.float64))
        D = self.D0 = self.D
        self.ident = np.zeros(len(self.o), np.float64)
        self.ident[D.order[: D.N]] = D.r2
        self.T2 = D.squares().astype(np.float32)
        self.grain = self.T2 @ self.kinds[D.order[: D.N]]
        self.base = np.maximum(1.0 - self.ridge * self.grain[:, 0], 1e-9)
        self.s = self.noise(self.u, 0.0)

    def noisy(self, v):
        S = self.R[np.ix_(self.o, self.o)].copy()
        if self.O is not None:
            S *= self.O
        S[np.diag_indices(len(S))] += v
        return S

    def rows(self, k):
        return self.R[self.o[k]] * self.root[k, None]

    def turn(self, v):
        self.v = v
        own = self.ridge + self.rough + self.kinds @ v
        self.D = D = self.D0 if (self.D0 is not None and not v.any()) else _Directions(self.noisy(own))
        self.u = D(self.z)
        X = self.rows(D.order[: D.N])
        a = D.squares() @ np.c_[own, np.full(len(own), self.ridge)][D.order[: D.N]] if own.any() else np.zeros((D.N, 2))
        self.known, self.real = np.maximum(1.0 - a.T, 0.0)
        self.exact = not own.any()
        self.G = self.R if (self.exact and self.whole and self.O is None) else gram(solve_triangular(D.C[: D.N, : D.N], X, lower=True))
        self.y = X.T @ D.back(self.u)

    def noise(self, r, lost) -> float:
        if self.D.N < 2:
            return 1.0
        return max(float(self.known @ (r * r)) / max(float(self.known @ self.real) - lost, 1.0), 1e-12)

    def size(self, u, grids=(np.r_[0.0, np.geomspace(1e-9, 0.03, 31)], np.r_[0.0, np.geomspace(1e-12, 0.001, 37)])):
        """Coordinate-ascent profile-MLE noise-scale estimation."""
        q, n, g, a = u * u, max(self.D0.N, 2), self.grain, self.base
        price = 0.5 * math.log(n)

        def like(v):
            f = a + g @ v
            k = np.argsort(q / f, kind="stable")
            w = np.cumsum((a / f)[k])
            s = max(float((q / f)[k][min(int(np.searchsorted(w, 0.5 * w[-1])), len(k) - 1)]) / 0.4549, 1e-12)
            fs = f * s
            ll = float(
                np.logaddexp(
                    math.log1p(-1.0 / n) - 0.5 * (np.log(fs) + q / fs),
                    np.logaddexp.reduce([-0.5 * (np.log(fs + x * g[:, 0]) + q / (fs + x * g[:, 0])) for x in SIZES])
                    - math.log(n * len(SIZES)),
                ).sum()
            ) - price * np.count_nonzero(v)
            return ll, s

        v = np.zeros(2, np.float64)
        best = (v, *like(v))
        for first in (0, 1):
            v = np.zeros(2, np.float64)
            l = -math.inf
            for go in range(8):
                k = (first + go) % 2
                L = [like(np.where(np.arange(2) == k, x, v))[0] for x in grids[k]]
                b = int(np.argmax(L))
                if L[b] <= l + 1e-9 and go:
                    break
                v, l = np.where(np.arange(2) == k, grids[k][b], v), L[b]
            if l > best[1]:
                best = (v, *like(v))
        return best

    def fine(self, r):
        D, u, off, n = self.D0, self.D0(r), np.zeros(len(r), np.float64), len(r)
        v, top, s = self.size(u)
        for _ in range(n // 4):
            f = np.maximum(s * (self.base + self.grain @ v), 1e-12)
            y, h = D.back(u / f), np.maximum(self.T2.T @ (1.0 / f), 1e-12)
            ident = D.r2
            sc_f = ident * (y * y / h)
            k = int(np.argmax(sc_f))
            if sc_f[k] <= 1e-12:
                break
            e = np.zeros(n, np.float64)
            e[D.order[k]] = y[k] / h[k]
            u1 = u - D(e)
            one = self.size(u1)
            if one[1] - top < 2.0 * math.log(max(n, 2)):
                break
            u, off, (v, top, s) = u1, off + e, one
        return v, off

    def footprints(self, X):
        return (self.R @ (self.d[:, None] * X[self.ix]))[self.o] * self.root[:, None]

    def energy(self, V):
        F = self.D(self.footprints(V))
        return (F * F).sum(0) / max(self.s, 1e-12)

    def learn(self, b, V, K, phi):
        X = self.footprints(V)
        x = np.ones(X.shape[1], np.float64)
        amiss0 = self.amiss.copy()
        for go in range(2):
            v, off = self.fine(self.z - amiss0 - X @ x)
            self.amiss = amiss0 + off
            old = self.ridge + self.kinds @ self.v + 1e-10
            new = self.ridge + self.kinds @ v + 1e-10
            if np.abs(np.log(new / old)).max() > 0.7:
                self.turn(v)
            elif go:
                break
            F = self.D(X)
            r = self.u - self.D(self.amiss)
            A, y = F.T @ F, F.T @ r
            for _ in range(5):
                Q = np.linalg.inv(np.diag(1.0 / np.maximum(phi, 1e-12)) + A / self.s)
                x = 1.0 + Q @ (y - A.sum(1)) / self.s
                self.s = self.noise(r - F @ x, K + float((Q * A).sum()) / self.s)

    def seen(self, k):
        return self.R[np.ix_(self.o, k)] * self.root[:, None]

    def left(self, b):
        return self.z - self.amiss - self.footprints(b[:, None])[:, 0], np.full(len(self.z), self.s)

    def sums(self, b, V):
        D, s, G, y, E, N = self.D, self.s, self.G, self.y, float(self.u @ self.u), self.D.N
        q = D.order[:N]
        F = D(self.footprints(V))
        f = F.sum(1)
        r = self.u - f
        ident = self.ident[q]
        r_eff = np.where(ident > 1e-12, D.back(r) / s, 0.0)
        v_eff = np.where(ident > 1e-12, (D.alone / s) / np.maximum(ident, 1e-12), 1e300)
        i = odd(r_eff, v_eff, D.back(F) / s, (2.0 * F.T @ r + (F * F).sum(0)) / s)
        self.odd = q[i]
        f = f + D(self.amiss)
        if len(i):
            e = np.zeros((len(self.z), len(i)), np.float64)
            e[self.odd, np.arange(len(i))] = 1.0
            e = D(e)
            X = self.rows(q).T @ D.back(e)
            G = np.block([[G, X], [X.T, e.T @ e]])
            y = np.r_[y, e.T @ self.u]
        if not self.exact:
            a = float(f @ f)
            E = a + max(E - a, N * s)
        return G / s, y / s, E / s, float(N)


class Others:
    """External-LD cohort with automatic per-variant sample-size inference from standard errors."""

    clash = Same.clash

    def __init__(self, ix, z, d, J, share=None, floor: float = 1.0):
        z = np.asarray(z, np.float64)
        d = np.asarray(d, np.float64)
        _checked(z, np.nan_to_num(d), True)
        if share is None or (isinstance(share, str) and share == "auto"):
            j_f = getattr(J, "f", None)
            has_af = (j_f is not None and np.isfinite(np.asarray(j_f, np.float64)).any()) or (
                j_f is None and hasattr(J, "vary") and not isinstance(J, CohortMatrix)
            )
            if has_af:
                z = np.where(np.nan_to_num(d) > 0.0, z, np.nan)
                share, d = measured_in(z, d, getattr(J, "vary", varies(j_f)))
            else:
                z = np.where(np.nan_to_num(d) > 0.0, z, np.nan)
                d = np.where(np.isfinite(d), d, 0.0)
                share = None
        elif np.ndim(share) == 0:
            share = np.full(len(z), float(share), np.float64)
        ix = np.asarray(ix, int)
        z, d = given(z, d)
        if not getattr(J, "known", np.ones(1, bool)).all():
            k = np.flatnonzero(J.known)
            ix, z, d = ix[k], z[k], d[k]
            share = None if share is None else np.atleast_2d(share)[:, k]
            J = types.SimpleNamespace(
                R=J.R[np.ix_(k, k)], n=J.n, base=J.base[k], misfit=J.misfit[k], least=getattr(J, "least", 1.0)
            )
        # ensure J.R is PSD-stabilized cleanly if rounded/float16!
        ridge = _psd_ridge(J.R)
        if ridge > 0.0:
            R_psd = J.R / (1.0 + ridge)
            R_psd[np.diag_indices(len(R_psd))] = 1.0
            J = types.SimpleNamespace(
                R=R_psd, n=J.n, base=J.base, misfit=J.misfit, least=getattr(J, "least", 1.0)
            )
        self.ix, self.J, self.floor = ix, J, float(floor)
        o, self.root, self.d, self.O = parts(share, z, d)
        self.o, self.z = o, z[o]
        self.whole = len(o) == len(z)
        self.R0 = J.R if self.whole else J.R[np.ix_(o, o)]
        self.odd = np.zeros(0, int)
        self.amiss = np.zeros(len(o), np.float64)
        self.many = 0.0
        self.e = np.zeros(len(z), np.float64)
        self.wrong, self.scale, self.rates = Same.wrong, Same.scale, Same.rates
        self.a = self.w = None
        self.k = 1.0
        self.s = max(closest(self.z, self.mix(self.R0)), self.floor)
        self.law(6)
        self.q = apart(self.So, self.t)
        self.C, self.part, self.L = 0.0, None, None

    def mix(self, R):
        return R if self.O is None else R * self.O

    def footprints(self, X):
        return (self.S[self.o] @ X) * self.root[:, None]

    def chance(self, x):
        return chance(self.S, x, self.o, self.Soo) * (self.root * self.root[:, None]) / self.J.n

    def doubt(self, signals, V, most: int = 5):
        W = self.d[:, None] * V[self.ix]
        F = self.S @ W
        z2 = np.maximum((W * F).sum(0), 1e-12)
        r2 = np.minimum(F * F / z2, 1.0)
        r2 /= np.maximum(r2.sum(0), 1e-300)
        left = np.maximum(z2 - F * F, 0.0) * min(self.k * WORTH / self.J.n, 1.0)
        at = np.full(len(V), -1)
        at[self.ix] = np.arange(len(self.ix))
        found = {}
        for s in signals:
            i = at[np.asarray(s["variants"], int)]
            w = np.asarray(s["weights"], float)
            i, w = i[i >= 0], w[i >= 0]
            lead = i[np.argsort(-w)[:most]]
            for j in lead.tolist():
                if left[j].max() > 1.0:
                    found.setdefault(j, r2[i].sum(0) / max(len(lead), 1))
        self.wrong = np.array(list(found), int)
        self.scale = left[self.wrong].max(1, initial=0.0)
        self.rates = np.zeros((len(self.wrong), len(SIZES)), np.float64)
        for k, j in enumerate(self.wrong):
            for m in np.flatnonzero(left[j] > 0.0):
                o_s = np.arange(len(SIZES)) - int(round(math.log(self.scale[k] / left[j, m], SIZES[1] / SIZES[0])))
                t_m = o_s >= 0
                np.add.at(self.rates[k], o_s[t_m], found[int(j)][m] * np.asarray(ERRORS)[t_m])

    def law(self, rounds: int):
        o, J, a = self.o, self.J, self.a
        self.a, self.w, self.t = law(self.R0, self.z - self.amiss, J.base[o], J.misfit[o], self.s, self.a, self.w, rounds, u=self.root, O=self.O)
        t = self.t
        if not self.whole:
            t = np.exp(np.log(np.minimum(J.base[:, None] * MULT + J.misfit[:, None], 0.95)) @ self.w)
            t[o] = self.t
        if a != self.a or not hasattr(self, "Sa"):
            self.Sa = J.R * J.R
            self.Sa *= self.a * J.R
            self.Sa += J.R * (1.0 - self.a)
        self.S = shares(self.Sa, t)
        self.Soo = self.S if self.whole else self.S[np.ix_(o, o)]
        self.So = self.mix(self.Soo)

    def energy(self, V):
        if self.L is None:
            self.L = _chol_safe(self.s * self.So)
        F = solve_triangular(self.L, self.footprints(self.d[:, None] * V[self.ix]), lower=True)
        return (F * F).sum(0)

    def seen(self, k):
        return self.S[self.o][:, k] * self.root[:, None]

    def left(self, b):
        x = self.d * b[self.ix]
        g = self.footprints(x[:, None])[:, 0]
        return self.z - self.amiss - g, self.s + self.t * (g * g).mean() + (np.diag(self.chance(x)) * self.k if x.any() else 0.0)

    def suspects(self, b, most: int = 60, least: float = 3.0):
        x, v = self.left(b)
        c = np.abs(x) / np.sqrt(np.maximum(v, 1e-12))
        out = []
        while len(out) < most and len(c) and c.max() >= least:
            j = int(np.argmax(c))
            r2 = self.Soo[j] ** 2
            k = np.flatnonzero(r2 > 0.8)
            out.append(dict(variants=self.ix[self.o[k]].tolist(), weights=(c[k] / c[k].sum()).tolist()))
            c[r2 > 0.5] = 0.0
        return out

    def learn(self, b, V, K, phi):
        b_c = self.d * b[self.ix]
        F = self.footprints(self.d[:, None] * V[self.ix])
        C = self.chance(b_c)
        s, self.k = self.level(self.z - self.amiss - F.sum(1) - self.footprints(self.e[:, None])[:, 0], C, (F * phi) @ F.T, K)
        if abs(math.log(s / self.s)) > 0.05:
            self.s = s
            self.law(3)
            C = self.chance(b_c)
        self.C = self.k * C

    def level(self, r, C, B, K):
        least = getattr(self.J, "least", 1.0)
        if not len(self.q):
            return self.s, 1.0
        q, i = self.q, np.diag_indices(len(self.q))
        A = self.So[np.ix_(q, q)].copy()
        A[i] -= self.t[q]
        C_q, B_q = C[np.ix_(q, q)], B[np.ix_(q, q)].copy()
        B_q[i] += self.s * self.t[q]
        r_q = r[q]

        def fit_k(k_val):
            s = self.s
            for _ in range(50):
                N = s * A + k_val * C_q + B_q
                P = inverse(N)
                y = P @ r_q
                num = max(float(y @ (A @ y)), 0.0)
                den = max(float((P * A).sum()), 1e-300)
                old, s = s, max(s * math.sqrt(num / den), self.floor)
                if abs(math.log(s / old)) < 2e-3:
                    break
            # Consistent final N at converged s!
            N_fin = s * A + k_val * C_q + B_q
            L_fin = _chol_safe(N_fin)
            y_fin = solve_triangular(L_fin, r_q, lower=True)
            return s, float(np.log(np.diag(L_fin)).sum()) + 0.5 * float(y_fin @ y_fin)

        ks = np.geomspace(max(least, 1e-3), 1.0, 7) if (least < 1.0 and np.any(C_q)) else np.ones(1)
        ls = np.array([fit_k(kv)[1] for kv in ks])
        w = np.exp(ls.min() - ls)
        k_hat = float(np.exp(w @ np.log(ks) / w.sum()))
        s_hat = fit_k(k_hat)[0]
        return max(s_hat * len(q) / max(len(q) - K * len(self.o) / max(len(self.ix), 1), 1.0), self.floor), k_hat

    def sums(self, b, V):
        """fixed: degrees-of-freedom floor len(self.o) mirroring Same.sums() prevents small-p N->1.0 collapse."""
        S = (self.S if self.whole else self.S[self.o]) * self.root[:, None]
        z = self.z
        i = np.diag_indices(len(self.o))
        x = self.d * b[self.ix] + self.e
        N = self.s * self.So + self.C
        if x.any():
            g = S @ x
            r = z - self.amiss - g
            first = self.part is None
            t = self.t * (self.root ** 2)
            part = 0.5 * float((g * g).mean()) * t if first else self.part
            for _ in range(2 if first else 1):
                M = N.copy()
                M[i] += part
                P = inverse(M)
                v = np.diag(P).copy()
                part = hidden(P @ r / v + x[self.o] * self.root, np.maximum(1.0 / v - part, 1e-9), t, g)
            self.part = part
            N[i] += part
            F = S @ (self.d[:, None] * V[self.ix])
            X = P @ F
            r_tot = r + self.amiss
            self.odd = odd(P @ r_tot, v, X, 2.0 * X.T @ r_tot + (F * X).sum(0))
        else:
            P = inverse(N)
            v = np.diag(P).copy()
            self.odd = odd(P @ z, v, np.zeros((len(z), 0)), np.zeros(0))
        L = self.L = _chol_safe(N)
        H = solve_triangular(L, S, lower=True)
        u = solve_triangular(L, z, lower=True)
        f = H @ x
        E = float(u @ u)
        if len(self.odd):
            e_m = np.zeros((len(z), len(self.odd)), np.float64)
            e_m[self.odd, np.arange(len(self.odd))] = 1.0
            e_m = solve_triangular(L, e_m, lower=True)
            f = f + e_m @ self.amiss[self.odd]
            H = np.c_[H, e_m]
        a = float(f @ f)
        n_dof = float(len(self.o))
        E = a + max(E - a, n_dof)
        return gram(H), H.T @ u, E, n_dof


def split(signals, b):
    V, left = [], b.copy()
    for s in signals:
        v = np.zeros(len(b), np.float64)
        i = np.asarray(s["variants"], int)
        v[i] = left[i]
        left[i] = 0.0
        if v.any():
            V.append(v)
    return np.array(V + [left]).T


def contrasts(a, phi):
    w = a / np.maximum(a.sum(0), 1e-300)
    return [phi * (P @ P.T) for P in (np.eye(len(a)) - w[:, m] for m in range(a.shape[1]))]


def together(cohorts, p, b, V, phi):
    q = p + sum(len(c.wrong) + WRONG for c in cohorts)
    V_ext = np.r_[V, np.zeros((q - p, V.shape[1]))]
    G, y, full = np.zeros((q, q)), np.zeros(q), np.zeros(q)
    E, N = 0.0, 0.0
    U, t, rate = [], [], []
    at = p
    for c in cohorts:
        g, x, e, n = c.sums(b, V_ext[:p])
        pc, m, k = len(c.ix), len(c.wrong), len(c.odd)
        l = np.r_[np.arange(pc), c.wrong, pc + np.arange(k)]
        ix = np.r_[c.ix, at + np.arange(m + k)]
        at += m + k
        if m:
            g, x = g[l[:, None], l], x[l]
        d = np.r_[c.d, c.d[c.wrong], np.ones(k)]
        W = V_ext[ix]
        y[ix] += x * d
        full[c.ix] += c.d * c.d / c.s
        # Data-independent wide error scale (100x SIZES = 100..102,400) covers +8..+3200 SD discrepancies without peeking at x_odd.
        odd_full = np.full(k, (1.0 / c.s) / 100.0, np.float64) if k else np.zeros(0, np.float64)
        full[ix[pc:]] = np.r_[SIZES[-1] * c.d[c.wrong] ** 2 / np.maximum(c.scale, 1e-12), odd_full]
        E += e
        N += n
        u = np.zeros((q, V_ext.shape[1]))
        u[ix] = (g @ (d[:, None] * W)) * d[:, None]
        U.append(u)
        t.append(W.T @ (x * d))
        for a_i in range(0, len(d), 512):
            m_ = g[a_i : a_i + 512] * d
            m_ *= d[a_i : a_i + 512, None]
            G[ix[a_i : a_i + 512, None], ix] += m_
        rate += [
            np.log(np.maximum(c.rates, 1e-12)),
            np.full((k, len(SIZES)), math.log((1.0 / len(c.o) + c.many) / len(c.o) / len(SIZES))),
        ]
    G, y, full, U = G[:at, :at], y[:at], full[:at], [u[:at] for u in U]
    own_fn = lambda b_in: np.zeros((len(cohorts), p))
    if V_ext.shape[1]:
        k_c, m_s = len(U), V_ext.shape[1]
        V_s = V_ext[:at]
        A_m, S_m = np.zeros((k_c * m_s, k_c * m_s)), np.zeros((k_c * m_s, k_c * m_s))
        at_m = np.arange(k_c * m_s).reshape(k_c, m_s)
        for i in range(k_c):
            A_m[np.ix_(at_m[i], at_m[i])] = V_s.T @ U[i]
        for i, c_cov in enumerate(contrasts(np.diag(A_m).reshape(k_c, m_s), phi)):
            S_m[np.ix_(at_m[:, i], at_m[:, i])] = c_cov
        M_m = S_m @ np.linalg.inv(np.eye(k_c * m_s) + A_m @ S_m)
        U_cat = np.concatenate(U, 1)
        t_cat = np.concatenate(t)
        M_m = 0.5 * (M_m + M_m.T)
        G -= (U_cat @ M_m) @ U_cat.T
        y -= U_cat @ (M_m @ t_cat)
        E -= float(t_cat @ M_m @ t_cat)
        own_fn = lambda b_in: ((M_m @ (t_cat - U_cat.T @ b_in)).reshape(k_c, m_s) @ V_s.T)[:, :p]
    return G, y, full, E, N, (np.concatenate(rate) if rate else np.zeros((0, len(SIZES)))), own_fn


def strong(cohorts, p, least: float = 30.0, most: int = 20):
    b, use = np.zeros(p, np.float64), []
    for _ in range(most):
        t, h = np.zeros(p, np.float64), np.zeros(p, np.float64)
        L = [c.left(b) for c in cohorts]
        for c, (x, v) in zip(cohorts, L):
            j = c.ix[c.o]
            d = c.d[c.o] * c.root
            t[j] += d * x / v
            h[j] += d * d / v
        q = t * t / np.maximum(h, 1e-300)
        q[use] = 0.0
        i = int(np.argmax(q))
        n_tot_c = sum(len(c.o) for c in cohorts)
        eff_least = min(float(least), max(9.0, 0.75 * float(n_tot_c)))
        if q[i] < eff_least:
            break
        use.append(i)
        A_l, y_l = [], []
        for c, (x, v) in zip(cohorts, L):
            at = np.full(p, -1)
            at[c.ix] = np.arange(len(c.ix))
            k = at[use]
            o = np.isin(c.o, k[k >= 0])
            w = 1.0 / np.sqrt(np.maximum(v[o], 1e-12))
            X = np.where(k >= 0, c.seen(np.maximum(k, 0))[o] * c.d[np.maximum(k, 0)], 0.0)
            A_l.append(X * w[:, None])
            y_l.append(c.z[o] * w)
        A = np.concatenate(A_l)
        y = np.concatenate(y_l)
        n = np.sqrt((A * A).sum(0)) + 1e-300
        b = np.zeros(p, np.float64)
        b[use] = np.linalg.solve((A / n).T @ (A / n) + 1e-3 * np.eye(len(use)), (A / n).T @ y) / n
    V = np.zeros((p, len(use) + 1), np.float64)
    if use:
        V[use, np.arange(len(use))] = b[use]
    return b, V, [dict(variants=[i], weights=[1.0]) for i in use]


def _rank1_fit_cohorts(
    G: np.ndarray,
    y: np.ndarray,
    full: np.ndarray,
    p: int,
    classes: np.ndarray,
    tables: dict,
    cohorts,
    own_fn,
    coverage: float = 0.95,
) -> dict:
    """Exact unit-noise (s=1) Gaussian Wakefield BF for rank-1 loci (N < 2, e.g. p=1 or exact-duplicate p=2)."""
    diag_G = np.diag(G)[:p].copy()
    full_p = full[:p]
    active = (full_p > 0.0) & (diag_G > 0.0)
    idx_act = np.flatnonzero(active)
    rate = np.asarray(tables["rate"], np.float64)
    num = np.asarray(tables["number"], np.float64)
    num = num / np.sum(num)
    p0 = max(float(num[0]), 1e-12)
    p1 = max(float(num[1]) if len(num) > 1 else 0.1, 1e-12)
    M = len(SIZES)
    pip = np.zeros(p, np.float64)
    eff = np.zeros(p, np.float64)
    pq_full = np.zeros((M, p), np.float64)
    post_p1 = 0.0
    if len(idx_act):
        h_a = np.maximum(diag_G[idx_act], 1e-9 * full_p[idx_act])
        r_a = 1.0 / np.sqrt(h_a)
        z_a = y[idx_act] * r_a
        info_a = h_a / full_p[idx_act]
        v_eff = SIZES[:, None] * info_a[None, :]
        lam = np.exp(rate)[classes[idx_act]].T
        lam_norm = lam / max(float(lam.sum()), 1e-300)
        lbf = -0.5 * np.log1p(v_eff) + 0.5 * (z_a[None, :] ** 2) * (v_eff / (1.0 + v_eff))
        lt = np.log(np.maximum(lam_norm, 1e-300)) + lbf
        mx = float(np.max(lt))
        wv = np.exp(np.maximum(lt - mx, -700.0))
        lbf_avg = mx + math.log(max(float(wv.sum()), 1e-300))
        post_p1 = 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, math.log(p1 / p0) + lbf_avg))))
        pq_a = (wv / max(float(wv.sum()), 1e-300)) * post_p1
        pq_full[:, idx_act] = pq_a
        pip[idx_act] = np.minimum(pq_a.sum(0), 1.0)
        eff[idx_act] = np.sum(pq_a * (v_eff / (1.0 + v_eff)) * z_a[None, :], axis=0) * r_a
    sets_out, sigs_out = [], []
    if len(idx_act) and post_p1 >= 0.5:
        ord_a = idx_act[np.argsort(-pip[idx_act], kind="stable")]
        w_a = pip[ord_a]
        tot_w = max(float(w_a.sum()), 1e-300)
        cs_ix, cs_w, acc = [], [], 0.0
        for j, wj in zip(ord_a.tolist(), w_a.tolist()):
            cs_ix.append(j); cs_w.append(wj / tot_w); acc += wj
            if acc >= coverage * post_p1:
                break
        rec = dict(variants=cs_ix, weights=cs_w, held=float(acc), probability=float(acc), real=float(post_p1), purity=1.0)
        sigs_out.append(rec)
        if post_p1 >= coverage:
            sets_out.append(rec)
    num_out = np.zeros(len(num), np.float64)
    num_out[0] = 1.0 - post_p1
    if len(num_out) > 1:
        num_out[1] = post_p1
    b_ext = np.zeros(len(y), np.float64); b_ext[:p] = eff
    return {
        "pip": pip, "effect": eff, "number": num_out, "sets": sets_out, "signals": sigs_out,
        "wrong": [(1.0 - np.exp(-0.5 * np.maximum(c.clash_rough, 0.0))) if hasattr(c, "clash_rough") else np.zeros(len(c.ix), np.float64) for c in cohorts],
        "record": dict(classes=np.bincount(classes, minlength=len(rate)).astype(np.float64),
                       mass=np.array([[float(pq_full[q, classes == c_i].sum()) for q in range(M)] for c_i in range(len(rate))], dtype=np.float64),
                       number=num_out.copy(), draws=[]),
        "effects": eff + own_fn(b_ext),
        "noise": [c.s for c in cohorts],
        "fine": [[c.ridge, *c.v.tolist()] if isinstance(c, Same) else [0.0, 0.0, 0.0] for c in cohorts],
        "rounds": [dict(number=round(post_p1, 2), sets=len(sets_out), energy=0.0, noise=[round(c.s, 3) for c in cohorts])],
    }


def _canonical_rekey_cohort(c, inv_var: np.ndarray, var_sgn: np.ndarray):
    """Return a lightweight copy of cohort `c` with canonicalized variant indices, sorted internal order, and canonical allele signs."""
    import copy
    c2 = copy.copy(c)
    new_ix = inv_var[c.ix]
    ord_c = np.argsort(new_ix, kind="stable")
    inv_c = np.empty(len(ord_c), int); inv_c[ord_c] = np.arange(len(ord_c))
    s_c = var_sgn[c.ix[ord_c]]
    c2.ix = new_ix[ord_c]
    c2.d = c.d[ord_c].copy()
    c2.e = (c.e[ord_c] * s_c).copy()
    # Map measured subset c.o through ord_c and sort so c2.o is canonical!
    o_mapped = inv_c[c.o]
    ord_o = np.argsort(o_mapped, kind="stable")
    c2.o = o_mapped[ord_o]
    s_o = var_sgn[c.ix[c.o[ord_o]]]
    c2.z = (c.z[ord_o] * s_o).copy()
    c2.root = c.root[ord_o].copy()
    c2.amiss = (c.amiss[ord_o] * s_o).copy()
    c2.O = None if c.O is None else c.O[np.ix_(ord_o, ord_o)].copy()
    c2.odd = np.zeros(0, int)
    if isinstance(c, Same):
        R_n = c.R[np.ix_(ord_c, ord_c)] * s_c[:, None] * s_c[None, :]
        np.fill_diagonal(R_n, np.diag(c.R)[ord_c])
        c2.R = R_n
        c2.rough = c.rough[ord_o].copy()
        c2.clash = np.sort(inv_c[c.clash]) if len(c.clash) else np.zeros(0, int)
        c2.clash_rough = c.clash_rough[ord_c].copy() if hasattr(c, "clash_rough") else np.zeros(len(ord_c), np.float64)
        c2.kinds = np.c_[np.ones(len(c2.o)), c2.z ** 2]
        c2.D0 = None
        c2.turn(np.zeros(2, np.float64))
        c2.D0 = c2.D
        c2.ident = np.zeros(len(c2.o), np.float64)
        c2.ident[c2.D0.order[: c2.D0.N]] = c2.D0.r2
        c2.T2 = c2.D.squares().astype(np.float32)
        c2.grain = c2.T2 @ c2.kinds[c2.D.order[: c2.D.N]]
        c2.base = np.maximum(1.0 - c2.ridge * c2.grain[:, 0], 1e-9)
        c2.s = c2.noise(c2.u, 0.0)
    else:
        R_n = c.J.R[np.ix_(ord_c, ord_c)] * s_c[:, None] * s_c[None, :]
        np.fill_diagonal(R_n, 1.0)
        c2.J = types.SimpleNamespace(
            R=R_n, n=c.J.n, base=c.J.base[ord_c].copy(), misfit=c.J.misfit[ord_c].copy(), least=getattr(c.J, "least", 1.0)
        )
        c2.R0 = R_n if c2.whole else R_n[np.ix_(c2.o, c2.o)]
        c2.a = None; c2.w = None; c2.k = 1.0
        if hasattr(c2, "Sa"):
            delattr(c2, "Sa")
        c2.s = max(closest(c2.z, c2.mix(c2.R0)), c2.floor)
        c2.law(6)
        c2.q = apart(c2.So, c2.t)
        c2.L = None; c2.part = None; c2.C = 0.0
    return c2, ord_c


def fit_cohorts(cohorts, p: int, classes=None, tables=None, phi: float = SCATTER, rounds: int = 8, tol: float = 0.02, backend: str = "auto", **kw):
    """Hardened multi-cohort fine-mapping with zero-information column protection."""
    known = np.zeros(p, bool)
    for c in cohorts:
        known[c.ix] = True
    if not known.all():
        raise ValueError(f"{int((~known).sum())} of {p} variants are known to no cohort: leave them out")
    if p >= 1:
        # Build deterministic variant permutation, cohort permutation, and allele sign vector invariant to all 3!
        agg_z2 = np.zeros(p, np.float64)
        agg_d2 = np.zeros(p, np.float64)
        agg_r2 = np.zeros(p, np.float64)
        agg_zs = np.zeros(p, np.float64)
        for c in cohorts:
            j_o = c.ix[c.o]
            agg_z2[j_o] += c.z * c.z
            agg_zs[j_o] += c.z
            agg_d2[c.ix] += c.d * c.d
            R_mat = c.R if isinstance(c, Same) else c.J.R
            agg_r2[c.ix] += np.sum(R_mat * R_mat, axis=1)
        # Canonical allele sign: make aggregate signed z non-negative (or +1 on tie)
        # Canonical cohort order (invariant to cohort perm, variant perm, AND allele sign flips!)
        coh_keys = [
            (type(c).__name__, len(c.ix), len(c.o), round(float(np.sum(c.z * c.z)), 5), round(float(np.sum(c.d * c.d)), 5),
             tuple(sorted(round(float(v_), 5) for v_ in np.abs(c.z))[:16]))
            for c in cohorts
        ]
        coh_perm = sorted(range(len(cohorts)), key=lambda i: coh_keys[i])
        inv_coh = [0] * len(cohorts)
        for new_i, old_i in enumerate(coh_perm):
            inv_coh[old_i] = new_i
        # Exact sign-flip-equivariant orientation: orient nonzero agg_zs > 0; break exact 0 ties in canonical coh_perm order!
        var_sgn = np.where(agg_zs < 0.0, -1.0, 1.0)
        zero_s = np.abs(agg_zs) <= 1e-12
        if np.any(zero_s):
            max_abs = np.zeros(p, np.float64)
            lead_s = np.ones(p, np.float64)
            for old_i in coh_perm:
                c = cohorts[old_i]
                j_o = c.ix[c.o]
                az_c = np.abs(c.z)
                better = az_c > max_abs[j_o] + 1e-12
                if np.any(better):
                    jb = j_o[better]
                    max_abs[jb] = az_c[better]
                    lead_s[jb] = np.where(c.z[better] < 0.0, -1.0, 1.0)
            var_sgn = np.where(zero_s, lead_s, var_sgn)
        # Canonical variant order (invariant to variant perm, cohort perm, AND allele sign flips!)
        # Permutation-invariant secondary LD-neighbor signature breaks exact (z^2, d^2, sum r^2) ties without using caller index j!
        agg_r4 = np.zeros(p, np.float64)
        agg_rz = np.zeros(p, np.float64)
        for c in cohorts:
            R_mat = c.R if isinstance(c, Same) else c.J.R
            R2 = R_mat * R_mat
            agg_r4[c.ix] += np.sum(R2 * R2, axis=1)
            z_full_c = np.zeros(len(c.ix), np.float64)
            z_full_c[c.o] = c.z * c.z
            agg_rz[c.ix] += R2 @ z_full_c
        # Exact sorted-neighbor multiset signature for any remaining ties (strictly invariant to variant & cohort permutation!)
        base_keys = [
            (-round(float(agg_z2[j]), 5), -round(float(agg_d2[j]), 5), -round(float(agg_r2[j]), 5), -round(float(agg_rz[j]), 5), -round(float(agg_r4[j]), 5))
            for j in range(p)
        ]
        from collections import Counter
        kc = Counter(base_keys)
        if any(v_c > 1 for v_c in kc.values()):
            # Build permutation-invariant neighbor multiset + aggregate |R| adjacency for tied variants
            tie_sig: dict[int, tuple] = {}
            R_adj = np.zeros((p, p), np.float64)
            for c in cohorts:
                R_mat = np.abs(c.R if isinstance(c, Same) else c.J.R)
                R_adj[np.ix_(c.ix, c.ix)] = np.maximum(R_adj[np.ix_(c.ix, c.ix)], R_mat)
            np.fill_diagonal(R_adj, 0.0)
            for j in range(p):
                if kc[base_keys[j]] > 1:
                    nz_k = np.flatnonzero(R_adj[j] > 1e-6)
                    sig_list = sorted((-round(float(R_adj[j, k]), 5), base_keys[int(k)]) for k in nz_k)
                    tie_sig[j] = tuple(sig_list[:64])
            full_keys = [(base_keys[j], tie_sig.get(j, ())) for j in range(p)]
            # Group connected LD components contiguously (ordered by canonical component signature) so even
            # 100% graph-isomorphic symmetric LD blocks map to BIT-IDENTICAL (R_c, z_c) under ANY permutation!
            visited = np.zeros(p, dtype=bool)
            comps: list[tuple[tuple, list[int]]] = []
            for start in sorted(range(p), key=lambda j: full_keys[j]):
                if visited[start]:
                    continue
                comp = []
                stack = [start]
                visited[start] = True
                while stack:
                    u = stack.pop()
                    comp.append(u)
                    for nb in np.flatnonzero((R_adj[u] > 1e-6) & (~visited)):
                        visited[int(nb)] = True
                        stack.append(int(nb))
                # Order members inside component greedily by (full_key, -|R| to already-placed members)
                rem = set(comp)
                seed_u = min(rem, key=lambda j: full_keys[j])
                ordered = [seed_u]
                rem.remove(seed_u)
                while rem:
                    nxt = min(
                        rem,
                        key=lambda j: (
                            full_keys[j],
                            tuple(-round(float(R_adj[j, prev]), 5) for prev in ordered[:8]),
                        ),
                    )
                    ordered.append(nxt)
                    rem.remove(nxt)
                comp_sig = tuple(full_keys[j] for j in ordered)
                comps.append((comp_sig, ordered))
            comps.sort(key=lambda item: item[0])
            var_perm = np.array([j for _, ord_c in comps for j in ord_c], dtype=int)
        else:
            var_perm = np.array(sorted(range(p), key=lambda j: base_keys[j]), dtype=int)
        inv_var = np.empty(p, int); inv_var[var_perm] = np.arange(p)
        rekeyed = [_canonical_rekey_cohort(cohorts[old_i], inv_var, var_sgn) for old_i in coh_perm]
        coh_canon = [x[0] for x in rekeyed]
        ord_cs = [x[1] for x in rekeyed]
        cl_canon = None if classes is None else np.asarray(classes, int)[var_perm]
        out_c = _fit_cohorts_inner(coh_canon, p, classes=cl_canon, tables=tables, phi=phi, rounds=rounds, tol=tol, backend=backend, **kw)
        # Unpermute outputs back to exact caller variant indices, signs, and cohort order!
        out_u = dict(out_c)
        out_u["pip"] = out_c["pip"][inv_var]
        out_u["effect"] = out_c["effect"][inv_var] * var_sgn
        out_u["effects"] = out_c["effects"][inv_coh][:, inv_var] * var_sgn[None, :]
        out_u["noise"] = [out_c["noise"][i] for i in inv_coh]
        out_u["fine"] = [out_c["fine"][i] for i in inv_coh]
        out_u["rounds"] = [
            {**r_d, "noise": [r_d["noise"][i] for i in inv_coh]}
            for r_d in out_c["rounds"]
        ]
        wrong_u = []
        for old_i in range(len(cohorts)):
            new_i = inv_coh[old_i]
            w_new = out_c["wrong"][new_i]
            w_old = np.zeros_like(w_new)
            w_old[ord_cs[new_i]] = w_new
            wrong_u.append(w_old)
        out_u["wrong"] = wrong_u
        for key_s in ("sets", "signals"):
            remapped = []
            for s_rec in out_c[key_s]:
                sr = dict(s_rec)
                sr["variants"] = [int(var_perm[v_i]) for v_i in s_rec["variants"]]
                remapped.append(sr)
            out_u[key_s] = remapped
        return out_u
    return _fit_cohorts_inner(cohorts, p, classes=classes, tables=tables, phi=phi, rounds=rounds, tol=tol, backend=backend, **kw)


def _fit_cohorts_inner(cohorts, p: int, classes=None, tables=None, phi: float = SCATTER, rounds: int = 8, tol: float = 0.02, backend: str = "auto", **kw):
    last, hist, v0 = False, [], 0.0
    others = [c for c in cohorts if isinstance(c, Others)]
    classes = np.zeros(p, int) if classes is None else np.asarray(classes, int)
    tables = tables or _ins._flat_cohort_tables(int(classes.max()) + 1, len(SIZES))
    _n_tab = np.maximum(np.asarray(tables["number"], np.float64), 1e-12)
    if len(_n_tab) < _ins._MAX_SIGNALS + 1:
        _ratio = min(float(_n_tab[-1] / _n_tab[-2]), 1.0) if len(_n_tab) >= 2 else 1.0
        _n_tab = np.r_[_n_tab, _n_tab[-1] * (_ratio ** np.arange(1, _ins._MAX_SIGNALS + 2 - len(_n_tab)))]
    tables = dict(tables, number=_n_tab.tolist())

    def learn(signals):
        s2 = [np.diag(c_cov) for c_cov in contrasts(np.array([c.energy(V) for c in cohorts]), phi)]
        for i, c in enumerate(cohorts):
            c.learn(b, V, K0, np.array([q_s[i] for q_s in s2]))
        for c in others:
            c.doubt(signals + c.suspects(b), V)

    b, V, first = strong(cohorts, p)
    K0 = float(len(first))
    learn(first)
    for go in range(rounds + 1):
        last = last or go == rounds
        G, y, full, E, N, rate, own_fn = together(cohorts, p, b, V, phi)
        if N < 2.0:
            return _rank1_fit_cohorts(G, y, full, p, classes, tables, cohorts, own_fn, coverage=kw.get("coverage", 0.95))
        # isolate zero-information columns cleanly so r=1/sqrt(h) & h/full NEVER produce inf/NaN!
        diag_G = np.diag(G).copy()
        active = (full > 0.0) & (diag_G > 0.0)
        h = np.where(active, np.maximum(diag_G, 1e-9 * full), 1.0)
        r = np.where(active, 1.0 / np.sqrt(h), 0.0)
        G_norm = G * r * r[:, None]
        if not np.all(active):
            inactive = ~active
            G_norm[inactive, :] = 0.0
            G_norm[:, inactive] = 0.0
            G_norm[inactive, inactive] = 1.0
        f_sc = math.sqrt(N / max(E, 1e-12))
        z_norm = np.where(active, y * r * f_sc, 0.0)
        info_norm = np.where(active, h / np.where(active, full, 1.0), 1.0)
        if len(rate):
            more, c_inv = np.unique(np.round(rate, 3), axis=0, return_inverse=True)
            cl = np.r_[classes, len(tables["rate"]) + np.ravel(c_inv)]
            tb = dict(tables, rate=np.r_[np.asarray(tables["rate"], float), more].tolist())
        else:
            cl = classes
            tb = tables
        o = _ins._fit_cohorts_core(
            G_norm, z_norm, N, SIZES, True, cl, tb,
            info=info_norm, active=active, own=p, tol=tol if last else max(tol, 0.05), backend=backend, **kw,
        )
        b2 = np.where(active, o["effect"] * r / f_sc, 0.0)
        b1 = b2[:p]
        o["effect"] = b1
        o["pip"][~active] = 0.0
        # Energy v1 on active genetic columns
        act_p = active[:p]
        b1_s = np.where(act_p, b1 / np.where(act_p, r[:p], 1.0), 0.0)
        v1 = float(b1_s @ G_norm[:p, :p] @ b1_s)
        wrong, o["pip"], a_pos = o["pip"][p:], o["pip"][:p], 0
        o["wrong"] = []
        for c in cohorts:
            m, k = len(c.wrong), len(c.odd)
            e_c = np.zeros(len(c.ix), np.float64)
            w_c = np.zeros(len(c.o), np.float64)
            q_c = np.zeros(len(c.ix), np.float64)
            e_c[c.wrong] = c.d[c.wrong] * b2[p + a_pos : p + a_pos + m]
            w_c[c.odd] = b2[p + a_pos + m : p + a_pos + m + k]
            q_c[c.o[c.odd]] = wrong[a_pos + m : a_pos + m + k]
            if hasattr(c, "clash_rough") and np.any(c.clash_rough > 0.0):
                q_c = np.maximum(q_c, 1.0 - np.exp(-0.5 * np.maximum(c.clash_rough, 0.0)))
            c.many = float(q_c.sum())
            o["wrong"].append(q_c)
            a_pos += m + k
            c.e = 0.5 * (c.e + e_c) if go else e_c
            c.amiss = w_c
        K = float(o["number"] @ np.arange(len(o["number"])))
        hist.append(dict(number=round(K, 2), sets=len(o["sets"]), energy=round(v1, 1), noise=[round(c.s, 3) for c in cohorts]))
        same = bool(go and abs(math.log((v1 + 5.0) / (v0 + 5.0))) < 0.05 and abs(K - K0) < 0.1 * max(K, 3.0))
        K0, v0 = K, v1
        if last:
            break
        b = 0.5 * (b + b1) if go else b1
        V = split(o["signals"], b)
        learn(o["signals"])
        last = same
    k_t = len(tables["rate"])
    rec = o["record"]
    o["record"] = dict(
        classes=rec["classes"][:k_t],
        mass=np.asarray(rec["mass"][:k_t], dtype=np.float64),
        number=rec["number"],
        draws=[list(map(list, zip(*[(c_i, s_i) for c_i, s_i in zip(*d_r) if c_i < k_t]))) or [[], []] for d_r in rec["draws"]],
    )
    o["effects"] = b1 + own_fn(b2)
    o["noise"] = [c.s for c in cohorts]
    o["fine"] = [[c.ridge, *c.v.tolist()] if isinstance(c, Same) else [0.0, 0.0, 0.0] for c in cohorts]
    o["rounds"] = hist
    return o


def coloc_cohorts(one: dict, two: dict, p: int, odds: float = 1.0, prior=None) -> np.ndarray:
    """Multi-cohort pairwise colocalization posterior matrix across trait signals."""
    real = [np.array([s["real"] for s in o["signals"]], np.float64) for o in (one, two)]
    if p <= 0 or len(real[0]) == 0 or len(real[1]) == 0:
        return np.zeros((len(real[0]), len(real[1])), np.float64)
    if p == 1:
        return np.outer(*real)
    W = [np.zeros((len(o["signals"]), p), np.float64) for o in (one, two)]
    for w_m, o in zip(W, (one, two)):
        for k, s in enumerate(o["signals"]):
            wt = np.asarray(s["weights"], np.float64)
            w_m[k, np.asarray(s["variants"], int)] = wt / max(float(wt.sum()), 1e-300)
    if prior is None:
        q = np.full(p, 1.0 / p, np.float64)
    else:
        pr_a = np.maximum(np.asarray(prior, np.float64), 0.0)
        s_pr = float(np.sum(pr_a))
        if s_pr <= 0.0:
            return np.zeros((len(real[0]), len(real[1])), np.float64)
        q = pr_a / s_pr
    pos_q = q > 0.0
    n_pos = int(np.sum(pos_q))
    W0_m = np.where(pos_q[None, :], W[0], 0.0)
    W1_m = np.where(pos_q[None, :], W[1], 0.0)
    if n_pos == 1:
        # Degenerate single-variant prior: identical to p == 1 when both traits have support on that variant.
        j0 = int(np.flatnonzero(pos_q)[0])
        has_both = (W0_m[:, j0 : j0 + 1] > 0.0) & (W1_m[:, j0 : j0 + 1].T > 0.0)
        return np.where(has_both, np.outer(*real), 0.0)
    inv_q = np.where(pos_q, 1.0 / np.where(pos_q, q, 1.0), 0.0)
    overlap = (W0_m * inv_q[None, :]) @ W1_m.T
    one_minus_q2 = max(1.0 - float(q @ q), 0.0)
    y = np.maximum(W0_m.sum(1)[:, None] * W1_m.sum(1)[None, :] - W0_m @ W1_m.T, 0.0)
    odds_f = float(odds)
    ratio = np.zeros_like(overlap)
    pos_ov = (overlap > 0.0) & (odds_f > 0.0) & (one_minus_q2 > 0.0)
    if np.any(pos_ov):
        if math.isinf(odds_f):
            ratio = np.where(pos_ov, 1.0, 0.0)
        else:
            log_x = math.log(odds_f) + np.log(np.where(pos_ov, overlap, 1.0)) + math.log(one_minus_q2)
            pos_y = pos_ov & (y > 0.0)
            ratio = np.where(pos_ov & (y <= 0.0), 1.0, ratio)
            if np.any(pos_y):
                diff = log_x - np.log(np.where(pos_y, y, 1.0))
                e_m = np.exp(-np.minimum(np.abs(diff), 700.0))
                sig = np.where(diff >= 0.0, 1.0 / (1.0 + e_m), e_m / (1.0 + e_m))
                ratio = np.where(pos_y, sig, ratio)
    return np.outer(*real) * ratio
