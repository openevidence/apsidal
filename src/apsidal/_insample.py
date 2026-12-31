"""Exact in-sample GWAS, same-population Ledoit-Wolf LD panel, and individual-genotype QTL fine-mapping.

Provides:
- ``finemap_insample(z, R, ...)``: exact in-sample LD fine-mapping (or same-population denoised LD
  via ``Panel(R)`` / ``panel_n=...``) with analytic Jeffreys noise integration and adaptive MCMC
  up to 127 causal signals per locus. For external / mismatched-ancestry LD panels, use
  :func:`apsidal.finemap`.
- ``finemap_qtl(X, y, ...)``: individual-level genotype-phenotype (eQTL / molecular QTL) fine-mapping
  with exact covariate projection and bounded-memory on-the-fly LD caching (zero O(p^2) LD matrix).
- ``Panel(R)``: Ledoit-Wolf (2020) analytical nonlinear shrinkage denoised correlation panel.
- ``learn_insample_priors(fits, ...)``: empirical-Bayes multi-locus functional & effect-size prior learning.
"""
from __future__ import annotations

import ctypes
from collections import OrderedDict
import math
import os
from typing import Any, Sequence

import numpy as np
from scipy.linalg import solve_triangular
from scipy.linalg.lapack import dpstrf, dtrtri

from ._native import get_library
from ._pbx import PbxReader, _blom_rank_int, is_pbx_source, read_pbx_expression, validate_pbx_genotype_alignment
from ._types import FineMapResult
from ._spectral import FactoredLD, _OneBlasThread, check_correlations, check_z_range, read_matrix, standard_errors, validate_runtime_args

_DEFAULT_SIZES: tuple[float, ...] = (4.0, 16.0, 64.0, 256.0)
_DEFAULT_HEAT: tuple[float, ...] = (1.0, 0.7, 0.45)
_MAX_SCALES: int = 16
_MAX_SIGNALS: int = 127

_V = ctypes.c_void_p
_D = ctypes.POINTER(ctypes.c_double)
_F = ctypes.POINTER(ctypes.c_float)
_I = ctypes.POINTER(ctypes.c_int)
_L = ctypes.POINTER(ctypes.c_int64)


def _ptr(arr: np.ndarray, ctype: Any) -> Any:
    return arr.ctypes.data_as(ctype)


def _negbin_number_prior(mean: float, disp: float, most: int = _MAX_SIGNALS) -> list[float]:
    """Negative-binomial prior probabilities for K = 0..most causal variants."""
    mean = max(float(mean), 1e-6)
    disp = max(float(disp), 1e-6)
    k = np.arange(most + 1, dtype=np.float64)
    p_nb = disp / (disp + mean)
    log_p = (
        np.array([math.lgamma(x + disp) - math.lgamma(disp) - math.lgamma(x + 1.0) for x in k])
        + disp * math.log(max(p_nb, 1e-300))
        + k * math.log(max(1.0 - p_nb, 1e-300))
    )
    w = np.exp(log_p - float(np.max(log_p)))
    return (w / float(np.sum(w))).tolist()


def _flat_tables(n_classes: int = 1, n_sizes: int = 4, mean_signals: float = 0.25, most: int = _MAX_SIGNALS) -> dict[str, Any]:
    """Uniform default prior tables across functional classes and effect-size scales."""
    return {
        "rate": np.zeros((max(int(n_classes), 1), int(n_sizes)), dtype=np.float64).tolist(),
        "number": _negbin_number_prior(mean_signals, 1.0, most),
    }


def _effect_sizes(N: float | None = None, base: tuple[float, ...] = _DEFAULT_SIZES) -> np.ndarray:
    """Unified variance-scale grid compatible across finemap_qtl() and finemap_insample()."""
    # Fixed dimensionless z^2-scale grid (4, 16, 64, 256) so tables learned across cohorts/genes compose directly.
    del N
    return np.asarray(base, dtype=np.float64)


def insample_loglik(
    R_S: np.ndarray,
    z_S: np.ndarray,
    v_S: np.ndarray,
    info_S: np.ndarray,
    N: float,
) -> float:
    """Exact marginal log-likelihood log L(S) integrating out b_S ~ N(0, s diag(v*info)) and s ~ 1/s."""
    K = len(z_S)
    if K == 0:
        return 0.0
    eff_v = np.asarray(v_S, dtype=np.float64) * np.asarray(info_S, dtype=np.float64)
    A = np.asarray(R_S, dtype=np.float64) + np.diag(1.0 / eff_v)
    sgn, ld = np.linalg.slogdet(A)
    if sgn <= 0:
        return -1e300
    ld = float(ld) + float(np.sum(np.log(eff_v)))
    Q = float(z_S @ np.linalg.solve(A, z_S))
    return -0.5 * ld - 0.5 * float(N) * math.log(max(1.0 - Q / float(N), 1e-12))


def _validate_corr_matrix(R: Any, expected_p: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Validate a finite symmetric correlation matrix (diagonal in {0, 1}, |R_ij| <= 1, non-zero positive rank)."""
    R_a = read_matrix(R)
    if R_a.ndim != 2 or R_a.shape[0] != R_a.shape[1]:
        raise ValueError(f"R must be a square 2D correlation matrix (got shape {R_a.shape})")
    p = R_a.shape[0]
    if expected_p is not None and p != expected_p:
        raise ValueError(f"R shape ({p}, {p}) does not match z length ({expected_p})")
    if p == 0:
        return R_a, np.zeros(0, dtype=bool)
    if not np.all(np.isfinite(R_a)):
        raise ValueError("R must contain only finite values (found NaN or Inf)")
    check_correlations(R_a, beyond=1e-4)  # exact LD, which is used as it is
    diag = np.diag(R_a)
    is_one = np.abs(diag - 1.0) <= 1e-3
    is_zero = np.abs(diag) <= 1e-9
    if not np.all(is_one | is_zero):
        raise ValueError("R diagonal entries must be 1.0 (or 0.0 for monomorphic variants)")
    if np.any(is_zero):
        if float(np.max(np.abs(R_a[is_zero]))) > 1e-6:
            raise ValueError("Zero-variance (monomorphic) rows of R must be identically zero")
    if not np.any(is_one):
        raise ValueError("R has zero positive-variance variants (zero rank)")
    return 0.5 * (R_a + R_a.T), is_one


class Panel:
    """Ledoit-Wolf (2020) analytical nonlinear shrinkage denoised correlation matrix for same-population panels."""

    def __init__(self, R: np.ndarray) -> None:
        R_sym, active = _validate_corr_matrix(R)
        self.p_full = R_sym.shape[0]
        self.active = active.copy()
        self.idx_act = np.flatnonzero(active)
        R_act = R_sym if len(self.idx_act) == self.p_full else R_sym[np.ix_(self.idx_act, self.idx_act)]
        w, U = np.linalg.eigh(R_act)
        floor = max(float(-w[0]), 1e-9 * max(float(w[-1]), 1.0)) if len(w) else 0.0
        keep = w > floor
        l_vec = w[keep].copy()
        self.U = U[:, keep].copy()
        self.l = l_vec
        self.p = len(self.idx_act)
        self.r = len(l_vec)
        if self.p > 0 and self.r == 0:
            raise ValueError("Panel R has zero positive eigenvalues")
        r = self.r
        self.f = np.empty(r, dtype=np.float64)
        self.h = np.empty(r, dtype=np.float64)
        if r > 0:
            bw = float(r) ** (-1.0 / 3.0)
            H = bw * l_vec
            q = math.sqrt(5.0)
            for a0 in range(0, r, 512):
                a1 = min(a0 + 512, r)
                X = (l_vec[a0:a1, None] - l_vec[None, :]) / H[None, :]
                Y = 1.0 - 0.2 * X * X
                self.f[a0:a1] = ((0.75 / q) * np.maximum(Y, 0.0) / H[None, :]).mean(axis=1)
                denom = np.where(np.abs(q + X) > 1e-15, q + X, 1.0)
                ratio = np.maximum(np.abs((q - X) / denom), 1e-300)
                T = (-0.3 / math.pi) * X + (0.75 / (q * math.pi)) * Y * np.log(ratio)
                T = np.where(np.abs(Y) < 1e-12, (-0.3 / math.pi) * X, T)
                far = np.abs(X) > 50.0
                if np.any(far):
                    Xf = X[far]
                    T[far] = -(1.0 / Xf + 1.0 / (Xf * Xf * Xf)) / math.pi
                self.h[a0:a1] = (T / H[None, :]).mean(axis=1)

    def variance(self, n_people: float) -> np.ndarray:
        """Population eigenvalues from sample eigenvalues of n_people draws (Ledoit & Wolf 2020, eq. 4.8)."""
        c = min(self.r / float(n_people), 1.0)
        re = 1.0 - c - math.pi * c * self.l * self.h
        im = math.pi * c * self.l * self.f
        return np.maximum(self.l / np.maximum(re * re + im * im, 1e-12), 1e-9)

    def turn(self, z: np.ndarray) -> tuple[np.ndarray, float]:
        z_a = np.asarray(z, dtype=np.float64)
        a = self.U.T @ z_a
        return a, max(float(z_a @ z_a) - float(a @ a), 0.0)

    def matrix(self, d: np.ndarray, rest: float = 0.0) -> np.ndarray:
        M = (self.U * (d - rest)[None, :]) @ self.U.T
        if rest != 0.0:
            M[np.diag_indices(self.p)] += rest
        return 0.5 * (M + M.T)


_PANEL_N_MULT = (math.inf, 100.0, 30.0, 10.0, 5.0, 3.0, 2.0, 1.5, 1.25, 1.1, 1.05, 1.0)
_PANEL_T_GRID = np.r_[0.0, np.geomspace(1e-6, 3.0, 40)]


def _panel_fit_nll(P: Panel, n_people: float, t_unseen: float, a: np.ndarray, rest: float, m: np.ndarray) -> tuple[float, float]:
    k0 = P.p - P.r
    if k0 > 0 and t_unseen <= 0.0:
        return -1e300, 1.0
    d = P.l if math.isinf(n_people) else P.variance(n_people)
    tr_scale = max(float(np.sum(d)) / float(P.p) + t_unseen, 1e-12)
    v = (d + t_unseen) / tr_scale
    t_norm = t_unseen / tr_scale
    q = float(np.sum(((a - m * v) ** 2) / v)) + (rest / t_norm if k0 > 0 else 0.0)
    s = max(q / float(P.p), 1e-300)
    ll = -0.5 * (float(np.sum(np.log(v))) + (k0 * math.log(t_norm) if k0 > 0 else 0.0)) - 0.5 * float(P.p) * math.log(s)
    return ll, s


def _read_panel(P: Panel, a: np.ndarray, rest: float, m: np.ndarray, panel_n: float | None = None) -> tuple[float, float, float, float]:
    """Select denoised panel (n_people, unseen variance t) maximizing marginal likelihood."""
    N_grid = [float(panel_n)] if panel_n is not None else [x * float(P.r) for x in _PANEL_N_MULT]
    best = (-1e300, 1.0, math.inf, 0.0)
    for n_c in N_grid:
        for t_c in _PANEL_T_GRID:
            if P.r < P.p and t_c <= 0.0:
                continue
            ll, s = _panel_fit_nll(P, n_c, float(t_c), a, rest, m)
            if ll > best[0]:
                best = (ll, s, n_c, float(t_c))
    return best


class Directions:
    """Pivoted Cholesky orthogonal directions of exact correlation matrix R."""

    def __init__(self, R: np.ndarray) -> None:
        R_a = 0.5 * (np.asarray(R, dtype=np.float64) + np.asarray(R, dtype=np.float64).T)
        C, piv, rank, _ = dpstrf(R_a, lower=1, tol=1e-9)
        order = piv - 1
        d = np.diag(C)
        # Keep strictly positive pivoted directions; handle rank-deficient exact LD cleanly.
        self.N = max(int(rank), 1)
        self.whole = self.N == R_a.shape[0]
        self.order = order
        self.C = np.tril(C)
        self.d = d

    def __call__(self, z: np.ndarray) -> np.ndarray:
        return solve_triangular(self.C[: self.N, : self.N], np.asarray(z, dtype=np.float64)[self.order[: self.N]], lower=True, check_finite=False)

    def weigh(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Reconstruct rank-reduced correlation matrix, projected scores, and per-variant information."""
        L = self.C[:, : self.N]
        G = L @ L.T
        h = np.maximum(np.diag(G), 1e-12)
        y = L @ u
        inv_o = np.empty_like(self.order)
        inv_o[self.order] = np.arange(len(inv_o))
        inv_s = 1.0 / np.sqrt(h)
        G = (G * inv_s[None, :]) * inv_s[:, None]
        np.fill_diagonal(G, 1.0)
        return G[np.ix_(inv_o, inv_o)], (y * inv_s)[inv_o], h[inv_o]


def _dedup_symmetric_gram(R: np.ndarray, z: np.ndarray, info: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Canonical sign-aligned exact |r|==1 duplicate collapsing for summary-stat (z, R) inputs."""
    p = len(z)
    s_u = np.where(z < -1e-12, -1.0, 1.0)
    z_al = z * s_u
    R_al = (R * s_u[:, None]) * s_u[None, :]
    ord_u = np.lexsort((-np.round(info, 9), -np.round(z_al, 9)))
    group_ord = np.full(p, -1, dtype=np.int64)
    first_ord: list[int] = []
    i = 0
    while i < p:
        j = i + 1
        while j < p and abs(z_al[ord_u[j]] - z_al[ord_u[i]]) <= 1e-4:
            j += 1
        loc: list[tuple[int, int]] = []
        for idx in range(i, j):
            col = int(ord_u[idx])
            hit = -1
            for rid, rcol in loc:
                if abs(float(R_al[col, rcol])) >= 1.0 - 1e-9 and abs(float(info[col] - info[rcol])) <= 1e-6:
                    # Confirm full column equivalence up to sign
                    if float(np.max(np.abs(R_al[col] - np.sign(R_al[col, rcol]) * R_al[rcol]))) <= 1e-6:
                        hit = rid
                        break
            if hit >= 0:
                group_ord[idx] = hit
            else:
                rid = len(first_ord)
                first_ord.append(col)
                loc.append((rid, col))
                group_ord[idx] = rid
        i = j
    first = np.asarray(first_ord, dtype=np.int64)
    group = np.empty(p, dtype=np.int64)
    group[ord_u] = group_ord
    signs = np.array([1.0 if R[i_v, first[group[i_v]]] >= 0.0 else -1.0 for i_v in range(p)], dtype=np.float64)
    return R[np.ix_(first, first)], z[first], info[first], group, signs


def _dedup_symmetric_genotypes(U: np.ndarray, y: np.ndarray, N: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Canonical sign-aligned |z|-bucket duplicate collapsing for individual genotypes (zero RNG, 0.0 perm invariance)."""
    z_u = math.sqrt(N) * (U.T @ y)
    s_u = np.where(z_u < -1e-12, -1.0, 1.0)
    U_al = U * s_u[None, :]
    z_al = z_u * s_u
    ord_u = np.argsort(-np.round(z_al, 9), kind="mergesort")
    m_u = len(ord_u)
    group_ord = np.full(m_u, -1, dtype=np.int64)
    first_ord: list[int] = []
    i = 0
    while i < m_u:
        j = i + 1
        while j < m_u and abs(z_al[ord_u[j]] - z_al[ord_u[i]]) <= 1e-4:
            j += 1
        loc: list[tuple[int, int]] = []
        for idx in range(i, j):
            col = int(ord_u[idx])
            uv = U_al[:, col]
            hit = -1
            for rid, rcol in loc:
                if abs(float(uv @ U_al[:, rcol])) >= 1.0 - 1e-9:
                    hit = rid
                    break
            if hit >= 0:
                group_ord[idx] = hit
            else:
                rid = len(first_ord)
                first_ord.append(col)
                loc.append((rid, col))
                group_ord[idx] = rid
        i = j
    first = np.asarray(first_ord, dtype=np.int64)
    group = np.empty(m_u, dtype=np.int64)
    group[ord_u] = group_ord
    signs = np.where(np.sum(U * U[:, first][:, group], axis=0) >= 0.0, 1.0, -1.0)
    return first, group, z_u[first], signs


# ==============================================================================
# Exact Pure-Python (backend="numpy" / APSIDAL_DISABLE_NATIVE=1) Reference Twin
# ==============================================================================
class _PyInsampleChain:
    """Exact FP64 NumPy chain mirroring C++20 apsidal_insample::Chain (incl. slot-permutation detailed balance)."""

    def __init__(
        self,
        G: np.ndarray,
        z: np.ndarray,
        info: np.ndarray,
        N: float,
        lw: np.ndarray,
        v: np.ndarray,
        lpk: np.ndarray,
        gram: bool,
        beta: float,
        seed: int,
        own: int | None = None,
    ) -> None:
        self.wide = not gram and G.dtype == np.float64  # columns that stand for a matrix, which holds rounded numbers
        self.G = G.astype(np.float64)
        self.p = len(z)
        self.gram = bool(gram)
        self.z = z.astype(np.float64)
        self.inv_info = 1.0 / info.astype(np.float64)
        self.N = float(N)
        self.lw = lw.astype(np.float64)
        self.v = v.astype(np.float64)
        self.M = len(v)
        self.lpk = lpk.astype(np.float64)
        self.Kmax = len(lpk) - 1
        self.KM = _MAX_SIGNALS
        self.own = self.p if own is None else int(own)
        self.err_mask = np.zeros(self.p, dtype=np.float64)
        if self.own < self.p:
            self.err_mask[self.own:] = 1.0
        self.beta = float(beta)
        self.rng = np.random.default_rng(int(seed))
        self.g: list[int] = []
        self.m: list[int] = []
        self.ll = 0.0
        self._rcache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._rcache_cap = 512

    def _row(self, j: int) -> np.ndarray:
        r = self._rcache.get(j)
        if r is not None:
            self._rcache.move_to_end(j)
            return r
        r = self.G[j].copy() if self.gram else (self.G @ self.G[j])
        if self.wide:
            r = np.round(r, 11).astype(np.float32).astype(np.float64)
        r[j] = 1.0
        self._rcache[j] = r
        if len(self._rcache) > self._rcache_cap:
            self._rcache.popitem(last=False)
        return r

    def corr(self, i: int, j: int) -> float:
        if i == j:
            return 1.0
        if self.gram:
            return float(self.G[i, j])
        r = self._rcache.get(j)
        if r is not None:
            return float(r[i])
        r = self._rcache.get(i)
        if r is not None:
            return float(r[j])
        return float(np.dot(self.G[i], self.G[j])) if not self.wide else float(self._row(j)[i])

    def look(self, drop_idx: int):
        g0 = [self.g[a] for a in range(len(self.g)) if a != drop_idx]
        m0 = [self.m[a] for a in range(len(self.m)) if a != drop_idx]
        K0 = len(g0)
        e0 = sum(1 for j in g0 if j < self.own)
        res = self.z.copy()
        hh = np.ones(self.p, dtype=np.float64)
        Q0 = 0.0
        l0 = 0.0
        if K0 > 0:
            R_rows = np.vstack([self._row(j) for j in g0])
            A = R_rows[:, g0].copy()
            eff_v0 = self.v[m0] / self.inv_info[g0]
            for a in range(K0):
                A[a, a] = 1.0 + 1.0 / eff_v0[a]
            try:
                L = np.linalg.cholesky(A)
            except np.linalg.LinAlgError:
                return None
            I_A = np.linalg.inv(A)
            ld0 = 2.0 * float(np.sum(np.log(np.diag(L)))) + float(np.sum(np.log(eff_v0)))
            zg = self.z[g0]
            w = I_A @ zg
            Q0 = float(w @ zg)
            l0 = -0.5 * ld0 - 0.5 * self.N * math.log(max(1.0 - Q0 / self.N, 1e-12))
            res -= w @ R_rows
            hh -= np.sum(R_rows * (I_A @ R_rows), axis=0)
        hh = np.maximum(hh, 0.0)
        left = 1.0 / max(self.N - Q0, 1e-6 * self.N)
        hN = 0.5 * self.N * self.beta
        hb = 0.5 * self.beta
        iv = 1.0 / self.v[:, None]
        x = (res[None, :] ** 2) / (hh[None, :] + iv * self.inv_info[None, :]) * left
        y = np.minimum(x, 0.999999)
        W = self.lw - hb * np.log1p(self.v[:, None] * hh[None, :] / self.inv_info[None, :]) - hN * np.log1p(-y)
        if self.own < self.p:
            if e0 < self.Kmax:
                x_own = float(self.lpk[e0 + 1] - self.lpk[e0]) + math.log(e0 + 1.0)
                W = W - x_own * self.err_mask[None, :]
            else:
                W[:, : self.own] = -1e300
        if K0 > 0:
            W[:, g0] = -1e300
        top = float(np.max(W))
        if top <= -1e200:
            return None
        E = np.where(W <= -1e200, 0.0, np.exp(np.maximum(W - top, -700.0)))
        T = np.sum(E, axis=0)
        total = float(math.fsum(T.tolist()))
        bad = float(math.fsum((self.err_mask * T).tolist())) if self.own < self.p else 0.0
        return g0, m0, e0, l0, res, hh, Q0, W, E, T, top, total, bad

    def gain(self, res: np.ndarray, hh: np.ndarray, Q0: float, j: int, q: int) -> float:
        hj = max(float(hh[j]), 0.0)
        eff_v = float(self.v[q]) / float(self.inv_info[j])
        x = (float(res[j]) ** 2) / (hj + 1.0 / eff_v) / max(self.N - Q0, 1e-6 * self.N)
        return -0.5 * math.log1p(eff_v * hj) - 0.5 * self.N * math.log1p(-min(x, 0.999999))

    def draw(self, E: np.ndarray, T: np.ndarray, total: float) -> tuple[int, int]:
        u = float(self.rng.random()) * total
        j = min(max(int(np.searchsorted(np.cumsum(T), u, side="right")), 0), self.p - 1)
        wj = E[:, j]
        u2 = float(self.rng.random()) * float(np.sum(wj))
        q = min(max(int(np.searchsorted(np.cumsum(wj), u2, side="right")), 0), self.M - 1)
        return j, q

    def step(self) -> tuple[int, float, float] | None:
        K = len(self.g)
        drop_k = int(self.rng.random() * K) if (K > 0 and self.rng.random() < 0.5) else -1
        st = self.look(drop_k)
        if st is None:
            return None
        g0, m0, e0, l0, res, hh, Q0, W, E, T, top, total, bad = st
        K0 = len(g0)
        add = 0.0
        can_add = (K0 < self.Kmax) if self.own == self.p else (K0 < self.KM - 1)
        if can_add and total > 0.0:
            if self.own == self.p:
                delta = float(self.lpk[K0 + 1] - self.lpk[K0])
            elif e0 < self.Kmax:
                delta = float(self.lpk[e0 + 1] - self.lpk[e0]) + math.log(e0 + 1.0) - math.log(K0 + 1.0)
            else:
                delta = -math.log(K0 + 1.0)
            a = delta + top + math.log(max(total, 1e-300)) - (0.0 if K0 else math.log(2.0))
            add = 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, a))))
        eff_share = 1.0 if self.own == self.p else (max(0.0, 1.0 - bad / total) if (e0 < self.Kmax and total > 0.0) else 0.0)
        if self.rng.random() < add:
            j, q = self.draw(E, T, total)
            if drop_k < 0:
                g_new = g0 + [j]
                m_new = m0 + [q]
                if len(g_new) > 1:
                    u = int(self.rng.random() * len(g_new))
                    if u < len(g_new) - 1:
                        g_new[u], g_new[-1] = g_new[-1], g_new[u]
                        m_new[u], m_new[-1] = m_new[-1], m_new[u]
                self.g, self.m = g_new, m_new
            else:
                g_new = list(self.g)
                m_new = list(self.m)
                g_new[drop_k] = j
                m_new[drop_k] = q
                self.g, self.m = g_new, m_new
            self.ll = l0 + self.gain(res, hh, Q0, j, q)
        else:
            if drop_k >= 0 and drop_k < len(self.g) - 1:
                g_dead = list(self.g)
                m_dead = list(self.m)
                g_dead[drop_k] = g_dead[-1]
                m_dead[drop_k] = m_dead[-1]
                g_dead.pop()
                m_dead.pop()
                self.g, self.m = g_dead, m_dead
            else:
                self.g, self.m = g0, m0
            self.ll = l0
        return e0, add, eff_share


class _PyRows:
    """Exact pure-Python port of C++ Rows (per-sweep sparse conditional signal rows with halving)."""

    def __init__(self, p: int) -> None:
        self.p = int(p)
        self.sweeps: list[int] = []
        self.ix: list[np.ndarray] = []
        self.val: list[np.ndarray] = []

    def add(self, sweep: int, T: np.ndarray, total: float) -> None:
        if total <= 0.0:
            return
        cut = (1e-6 / max(self.p, 1)) * total
        idx = np.flatnonzero(T > cut)
        if len(idx) == 0:
            return
        self.sweeps.append(int(sweep))
        self.ix.append(idx.astype(np.int32))
        self.val.append((T[idx] / total).astype(np.float64))

    def halve(self) -> None:
        ns, nix, nv = [], [], []
        for s, idx, val in zip(self.sweeps, self.ix, self.val):
            if (s & 1) == 0:
                ns.append(s >> 1)
                nix.append(idx)
                nv.append(val)
        self.sweeps, self.ix, self.val = ns, nix, nv


class _PyError:
    """Exact pure-Python port of C++ Error (10 equal-length batch-means SE merger)."""

    PARTS = 10

    def __init__(self, p: int, keep: int) -> None:
        self.each = max(int(keep) // self.PARTS, 1)
        self.in_part = 0
        self.now = np.zeros(p, dtype=np.float64)
        self.parts: list[np.ndarray] = []

    def add(self, delta: np.ndarray) -> None:
        self.now += delta

    def finish(self) -> bool:
        self.in_part += 1
        if self.in_part < self.each:
            return False
        self.parts.append(self.now.copy())
        self.now.fill(0.0)
        self.in_part = 0
        return len(self.parts) == self.PARTS

    def largest(self) -> float:
        arr = np.vstack(self.parts)
        mean = arr.mean(axis=0)
        w = float(np.max(np.sum((arr - mean[None, :]) ** 2, axis=0)))
        return math.sqrt(w / (self.PARTS - 1) / self.PARTS) / float(self.each)

    def merge(self) -> None:
        half = self.PARTS // 2
        self.parts = [self.parts[2 * b] + self.parts[2 * b + 1] for b in range(half)]
        self.each *= 2


def _cover_python(
    chain: _PyInsampleChain,
    A: _PyRows,
    n: int,
    level: float,
    least: float,
    leads: int,
    link: float,
    whole: bool,
) -> list[tuple[np.ndarray, np.ndarray, float, float, float]]:
    """Exact pure-Python port of C++ cover(): per-sweep conditional signal decomposition (0 <= held <= real <= 1)."""
    N = len(A.sweeps)
    if N == 0 or n <= 0:
        return []
    w_full = np.zeros(chain.p, dtype=np.float64)
    for idx, val in zip(A.ix, A.val):
        w_full[idx] += val
    own_p = int(getattr(chain, 'own', chain.p))
    if own_p < chain.p:
        w_full[own_p:] = 0.0
    on = np.flatnonzero(w_full > 0.0).astype(np.int32)
    p = len(on)
    if p == 0:
        return []
    to = np.full(chain.p, -1, dtype=np.int32)
    to[on] = np.arange(p, dtype=np.int32)

    row_ix: list[np.ndarray] = []
    row_val: list[np.ndarray] = []
    col_rows: list[list[int]] = [[] for _ in range(p)]
    col_vals: list[list[float]] = [[] for _ in range(p)]
    for r in range(N):
        j_loc = to[A.ix[r]]
        mask = j_loc >= 0
        jl = j_loc[mask]
        vl = A.val[r][mask]
        row_ix.append(jl)
        row_val.append(vl)
        for jj, vv in zip(jl.tolist(), vl.tolist()):
            col_rows[jj].append(r)
            col_vals[jj].append(vv)
    col_r_arr = [np.asarray(cr, dtype=np.int32) for cr in col_rows]
    col_v_arr = [np.asarray(cv, dtype=np.float64) for cv in col_vals]

    sw_arr = np.asarray(A.sweeps, dtype=np.int32)
    first = np.searchsorted(sw_arr, np.arange(n + 1, dtype=np.int32), side="left")
    sw_nonempty = [s for s in range(n) if first[s] < first[s + 1]]

    free = np.ones(N, dtype=bool)
    close_cache: dict[int, np.ndarray] = {}
    link2_cache: dict[int, np.ndarray] = {}
    link2_cut = float(link) * float(link)

    def none_prob(q_vec: np.ndarray) -> float:
        t = float(n)
        for s in sw_nonempty:
            r0, r1 = int(first[s]), int(first[s + 1])
            f_sl = free[r0:r1]
            if f_sl.any():
                x = float(np.prod(np.maximum(1.0 - q_vec[r0:r1][f_sl], 0.0)))
                t += x - 1.0
        return t / float(n)

    def grow(q_vec: np.ndarray, order_list: list[int], fr: int, to_: int) -> None:
        for k in range(fr, to_):
            j = order_list[k]
            cr = col_r_arr[j]
            if len(cr):
                q_vec[cr] += col_v_arr[j]

    out: list[tuple[np.ndarray, np.ndarray, float, float, float]] = []
    sure = True
    while True:
        best_ix: list[int] = []
        best_mass: np.ndarray | None = None
        best_held = 0.0
        best_real = 0.0
        held_q: np.ndarray | None = None

        w = np.zeros(p, dtype=np.float64)
        for j in range(p):
            cr = col_r_arr[j]
            if len(cr):
                f_m = free[cr]
                if f_m.any():
                    w[j] = float(np.sum(col_v_arr[j][f_m])) / float(n)
        todo = w > 0.0

        for _ in range(leads):
            rem = np.where(todo, w, -1.0)
            l = int(np.argmax(rem))
            if rem[l] <= 0.0:
                break
            todo[l] = False
            if l not in close_cache:
                r_l = chain._row(int(on[l]))[on]
                l2 = r_l * r_l
                link2_cache[l] = l2
                cl = np.zeros(N, dtype=np.float64)
                for r in range(N):
                    if len(row_ix[r]):
                        cl[r] = float(np.dot(row_val[r], l2[row_ix[r]]))
                close_cache[l] = cl
            cl_l = close_cache[l]
            l2_l = link2_cache[l]

            a = np.zeros(p, dtype=np.float64)
            for s in sw_nonempty:
                r0, r1 = int(first[s]), int(first[s + 1])
                f_sl = free[r0:r1]
                if not f_sl.any():
                    continue
                sub_cl = np.where(f_sl, cl_l[r0:r1], -1.0)
                b = r0 + int(np.argmax(sub_cl))
                if len(row_ix[b]):
                    a[row_ix[b]] += row_val[b]

            cand = np.flatnonzero((a > 0.0) & (l2_l >= link2_cut))
            if len(cand) == 0:
                continue
            order = sorted(cand.tolist(), key=lambda j: (-float(a[j]), j))
            sum_w = float(np.sum(w[cand]))
            need = level if sure else max(least, best_real)
            all_n = len(order)
            real = 0.0
            q_vec = np.zeros(N, dtype=np.float64)
            if sum_w >= need:
                grow(q_vec, order, 0, all_n)
                real = 1.0 - none_prob(q_vec)
            lo = 0
            hi = 0
            most_sz = min(all_n, len(best_ix) - 1) if (sure and best_ix) else all_n
            found = False
            goal = level if whole else level * real
            at_vec = np.zeros(N, dtype=np.float64)
            if real >= need and real > (0.0 if sure else best_real):
                q_vec.fill(0.0)
                while not found and hi < most_sz:
                    lo = hi
                    hi = min(most_sz, hi + 1 + hi // 4)
                    at_vec = q_vec.copy()
                    grow(q_vec, order, lo, hi)
                    found = (1.0 - none_prob(q_vec)) >= goal
                while found and hi - lo > 1:
                    mid = (lo + hi) // 2
                    q_vec = at_vec.copy()
                    grow(q_vec, order, lo, mid)
                    if (1.0 - none_prob(q_vec)) >= goal:
                        hi = mid
                    else:
                        lo = mid
                        at_vec = q_vec.copy()
            if not found:
                for k_i in range(min(5, all_n)):
                    todo[order[k_i]] = False
                continue
            q_vec = at_vec.copy()
            grow(q_vec, order, lo, hi)
            best_ix = order[:hi]
            best_mass = np.array([a[j] / float(n) for j in best_ix], dtype=np.float64)
            best_held = 1.0 - none_prob(q_vec)
            best_real = real
            held_q = q_vec.copy()
            todo[order[0]] = False

        if not best_ix:
            if not sure:
                break
            sure = False
            continue

        assert held_q is not None and best_mass is not None
        for s in sw_nonempty:
            r0, r1 = int(first[s]), int(first[s + 1])
            sl_h = held_q[r0:r1]
            m_pos = free[r0:r1] & (sl_h > 0.0)
            if m_pos.any():
                b = r0 + int(np.argmax(np.where(m_pos, sl_h, -1.0)))
                free[b] = False

        orig_ix = on[np.asarray(best_ix, dtype=np.int32)]
        pur = 1.0
        sz = len(orig_ix)
        if sz > 1000:
            head = min(128, sz)
            sub_list = orig_ix[:head].tolist()
            step = max((sz - head) // 128, 1)
            sub_list.extend(orig_ix[head::step].tolist())
            if sub_list[-1] != int(orig_ix[-1]):
                sub_list.append(int(orig_ix[-1]))
            sub_arr = np.asarray(sub_list, dtype=np.int32)
            for i_idx in range(len(sub_arr)):
                if pur <= 0.01:
                    break
                si = int(sub_arr[i_idx])
                for j_idx in range(i_idx):
                    pur = min(pur, abs(chain.corr(si, int(sub_arr[j_idx]))))
                    if pur <= 0.01:
                        break
        elif sz > 1:
            for i_idx in range(sz):
                if pur <= 0.01:
                    break
                si = int(orig_ix[i_idx])
                for j_idx in range(i_idx):
                    pur = min(pur, abs(chain.corr(si, int(orig_ix[j_idx]))))
                    if pur <= 0.01:
                        break

        out.append((orig_ix, best_mass, float(pur), float(best_held), float(best_real)))
    return out


def _sample_python(
    G: np.ndarray,
    z: np.ndarray,
    N: float,
    lw: np.ndarray,
    v: np.ndarray,
    num: np.ndarray,
    gram: bool,
    info: np.ndarray,
    *,
    coverage: float,
    link: float,
    least: float,
    leads: int,
    burn: int,
    keep: int,
    most: int,
    tol: float,
    heat: tuple[float, ...],
    seed: int,
    own: int | None = None,
    sets_link: float = 0.0,
    n_threads: int = 1,
) -> dict[str, Any]:
    """Exact pure-Python FP64 adaptive MCMC twin (literal 0 C++ calls; exact port of C++ Rows/Error/cover)."""
    p = len(z)
    Kmax = len(num) - 1
    M = len(v)
    own_i = p if own is None else int(own)
    chains = [_PyInsampleChain(G, z, info, N, lw, v, num, gram, b, seed * 1000003 + ci, own=own_i) for ci, b in enumerate(heat)]
    sw_rng = np.random.default_rng(int(seed) * 7919 + 17)
    swaps = np.zeros(max(len(heat) - 1, 1), dtype=np.float64)

    for it in range(burn):
        for ch in chains:
            for k in range(len(ch.g)):
                st = ch.look(k)
                if st is None:
                    continue
                g0, m0, e0, l0, res, hh, Q0, W, E, T, top, total, _bad = st
                j, q_s = ch.draw(E, T, total)
                g_new = list(ch.g); m_new = list(ch.m)
                g_new[k] = j; m_new[k] = q_s
                ch.g, ch.m, ch.ll = g_new, m_new, l0 + ch.gain(res, hh, Q0, j, q_s)
            for _ in range(2):
                ch.step()
        for ci in range(it & 1, len(chains) - 1, 2):
            a, b = chains[ci], chains[ci + 1]
            d = (a.beta - b.beta) * (b.ll - a.ll)
            if d >= 0.0 or sw_rng.random() < math.exp(max(d, -700.0)):
                a.g, b.g = b.g, a.g; a.m, b.m = b.m, a.m; a.ll, b.ll = b.ll, a.ll

    pq = np.zeros((M, p), dtype=np.float64)
    eff = np.zeros(p, dtype=np.float64)
    Kh = np.zeros(Kmax + 2, dtype=np.float64)
    draws: list[tuple[np.ndarray, np.ndarray]] = []
    rows = _PyRows(p)
    err_est = _PyError(p, keep)
    every = 1
    kept = 0
    sweeps = 0
    err = 1.0
    iv = 1.0 / v[:, None]

    for s in range(most):
        for ci, ch in enumerate(chains):
            rec = (ci == 0) and ((s % every) == 0)
            for k in range(len(ch.g)):
                st = ch.look(k)
                if st is None:
                    continue
                g0, m0, e0, l0, res, hh, Q0, W, E, T, top, total, _bad = st
                if ci == 0 and total > 0.0:
                    inv_t = 1.0 / total
                    t_norm = T * inv_t
                    err_est.add(t_norm)
                    pq += E * inv_t
                    eff += np.sum(E * res[None, :] / (hh[None, :] + iv * ch.inv_info[None, :]), axis=0) * inv_t
                    if rec:
                        T_rec = T.copy() if own_i < p else T
                        if own_i < p:
                            T_rec[own_i:] = 0.0
                        rows.add(kept, T_rec, total)
                j, q_s = ch.draw(E, T, total)
                g_new = list(ch.g); m_new = list(ch.m)
                g_new[k] = j; m_new[k] = q_s
                ch.g, ch.m, ch.ll = g_new, m_new, l0 + ch.gain(res, hh, Q0, j, q_s)
            for _ in range(2):
                out_s = ch.step()
                if ci == 0:
                    if out_s is not None:
                        e0_s, add_s, b_sh = out_s
                        inc_s = add_s * b_sh
                        Kh[e0_s] += 0.5 * (1.0 - inc_s)
                        if e0_s < Kmax:
                            Kh[e0_s + 1] += 0.5 * inc_s
                    else:
                        e_cur = sum(1 for g_i in ch.g if g_i < own_i)
                        if e_cur <= Kmax:
                            Kh[e_cur] += 0.5
            if rec:
                kept += 1
                if kept == 1000:
                    rows.halve()
                    kept //= 2
                    every *= 2
        for ci in range(s & 1, len(chains) - 1, 2):
            a, b = chains[ci], chains[ci + 1]
            d = (a.beta - b.beta) * (b.ll - a.ll)
            if d >= 0.0 or sw_rng.random() < math.exp(max(d, -700.0)):
                a.g, b.g = b.g, a.g; a.m, b.m = b.m, a.m; a.ll, b.ll = b.ll, a.ll
                if ci < len(swaps):
                    swaps[ci] += 1.0
        draws.append((np.array(chains[0].g, dtype=np.int32), np.array(chains[0].m, dtype=np.int32)))
        sweeps = s + 1
        if err_est.finish():
            err = err_est.largest()
            if err <= tol:
                break
            err_est.merge()

    pq /= float(max(sweeps, 1))
    eff /= float(max(sweeps, 1))
    Kh /= float(max(sweeps, 1))
    sets_out = _cover_python(chains[0], rows, kept, coverage, coverage, leads, sets_link, True) if coverage > 0.0 else []
    signals_out = _cover_python(chains[0], rows, kept, coverage, least, leads, link, False) if coverage > 0.0 else []
    return {
        "pq": pq, "eff": eff, "K": Kh[: Kmax + 1], "swaps": swaps,
        "sweeps": sweeps, "error": err, "sets": sets_out, "signals": signals_out, "draws": draws,
    }

def _sample_core(
    G: np.ndarray,
    z: np.ndarray,
    N: float,
    lw: np.ndarray,
    v: np.ndarray,
    num: np.ndarray,
    gram: bool,
    info: np.ndarray | None = None,
    *,
    coverage: float = 0.95,
    link: float = 0.5,
    least: float = 0.5,
    leads: int = 24,
    burn: int = 100,
    keep: int = 200,
    most: int = 12800,
    tol: float = 0.02,
    cap: int = 512,
    seats: int = 16,
    heat: tuple[float, ...] = _DEFAULT_HEAT,
    seed: int = 1,
    backend: str = "auto",
    own: int | None = None,
    sets_link: float = 0.0,
    n_threads: int = 1,
    wide: bool = False,
) -> dict[str, Any]:
    """Canonicalized AOT C++20 / Pure-Python MCMC core (0.0 perm, sign, scale invariance).

    wide: G holds columns (gram is False) and stays in double precision, for the same correlations as in a matrix of them."""
    G_in = np.asarray(G, dtype=np.float64)
    p, n_cols = G_in.shape
    z_in = np.asarray(z, dtype=np.float64)
    lw_in = np.asarray(lw, dtype=np.float64)
    v_a = np.require(v, dtype=np.float64, requirements=("C", "A"))
    b_a = np.require(heat, dtype=np.float64, requirements=("C", "A"))
    num_a = np.require(num, dtype=np.float64, requirements=("C", "A"))
    info_in = np.ones(p, dtype=np.float64) if info is None else np.asarray(info, dtype=np.float64)

    if len(v_a) == 0 or len(v_a) > _MAX_SCALES:
        raise ValueError(f"Effect-size grid must have 1..{_MAX_SCALES} scales (got {len(v_a)})")
    if float(N) < 2.0:
        raise ValueError(f"Degrees of freedom N must be >= 2 (got {N})")

    sgn = np.where(z_in < -1e-12, -1.0, 1.0)
    z_al = np.round(z_in * sgn, 11)
    info_al = np.round(info_in, 11)
    own_i = p if own is None else int(own)
    if own_i >= p:
        m_lw = float(np.max(lw_in))
        lw_norm = lw_in - (m_lw + math.log(max(math.fsum(sorted(np.exp(lw_in - m_lw).ravel().tolist())), 1e-300)))
        lw_key = np.round(np.sum(np.exp(lw_norm), axis=0), 9)
        ord_c = np.lexsort((-np.round(info_al, 9), -lw_key, -np.round(z_al, 9)))
    else:
        lw_norm = lw_in.copy()
        eff_lw = lw_norm[:, :own_i]
        m_lw = float(np.max(eff_lw)) if eff_lw.size else -1e300
        if m_lw > -1e200:
            ex_e = np.where(eff_lw <= -1e200, 0.0, np.exp(np.maximum(eff_lw - m_lw, -700.0)))
            lse_e = m_lw + math.log(max(math.fsum(sorted(ex_e.ravel().tolist())), 1e-300))
            lw_norm[:, :own_i] = np.where(eff_lw <= -1e200, -1e300, eff_lw - lse_e)
        lw_key = np.round(np.sum(np.where(lw_norm <= -1e200, 0.0, np.exp(np.maximum(lw_norm, -700.0))), axis=0), 9)
        ord_real = np.lexsort((-np.round(info_al[:own_i], 9), -lw_key[:own_i], -np.round(z_al[:own_i], 9)))
        ord_err = own_i + np.lexsort((-np.round(info_al[own_i:], 9), -lw_key[own_i:], -np.round(z_al[own_i:], 9)))
        ord_c = np.concatenate([ord_real, ord_err])
    inv_c = np.empty(p, dtype=np.int64)
    inv_c[ord_c] = np.arange(p)

    if gram:
        G_al = (G_in * sgn[:, None]) * sgn[None, :]
        G_c = np.require(np.round(G_al[np.ix_(ord_c, ord_c)], 11), dtype=np.float32, requirements=("C", "A"))
    else:
        G_c = np.require(G_in[ord_c] * sgn[ord_c, None], dtype=np.float64 if wide else np.float32, requirements=("C", "A"))
    z_c = np.require(z_al[ord_c], dtype=np.float64, requirements=("C", "A"))
    info_c = np.require((info_al if own_i >= p else info_in)[ord_c], dtype=np.float64, requirements=("C", "A"))
    _lw_ord = lw_norm[:, ord_c]
    _lw_fin = np.where(_lw_ord <= -1e200, 0.0, _lw_ord)
    lw_c = np.require(np.where(_lw_ord <= -1e200, -1e300, np.round(_lw_fin, 11)), dtype=np.float64, requirements=("C", "A"))

    use_native = (str(backend).lower() != "numpy") and (os.environ.get("APSIDAL_DISABLE_NATIVE", "") != "1")
    lib = get_library() if use_native else None
    if lib is not None and hasattr(lib, "insample_run"):
        K = min(len(num_a) - 1, _MAX_SIGNALS)
        M = len(v_a)
        pq_c = np.zeros((M, p), dtype=np.float64)
        eff_c = np.zeros(p, dtype=np.float64)
        Kh_all = np.zeros(K + 2, dtype=np.float64)
        sw_all = np.zeros(len(b_a), dtype=np.float64)
        run = np.zeros(2, dtype=np.float64)
        handle = _V(
            lib.insample_run(
                0 if gram else int(n_cols),
                int(p),
                None if wide else _ptr(G_c, _F),
                _ptr(G_c, _D) if wide else None,
                _ptr(z_c, _D),
                _ptr(info_c, _D),
                float(N),
                _ptr(lw_c, _D),
                int(M),
                _ptr(v_a, _D),
                int(K),
                _ptr(num_a, _D),
                int(len(b_a)),
                _ptr(b_a, _D),
                int(burn),
                int(keep),
                int(most),
                float(tol),
                int(cap),
                int(seats),
                int(seed),
                float(coverage),
                float(least),
                float(link),
                int(leads),
                int(own_i),
                float(sets_link),
                int(n_threads) if int(n_threads) > 0 else 1,
                _ptr(pq_c, _D),
                _ptr(eff_c, _D),
                _ptr(Kh_all, _D),
                _ptr(sw_all, _D),
                _ptr(run, _D),
            )
        )
        taken = False
        try:
            sz = np.zeros(5, dtype=np.int64)
            lib.insample_size(handle, _ptr(sz, _L))
            k_tot = int(sz[2] + sz[3])
            arrs = [np.zeros(max(int(i), 1), dtype=np.int32) for i in (sz[1], sz[0], sz[0], k_tot, sz[4])]
            mass = np.zeros(max(int(sz[4]), 1), dtype=np.float32)
            held, real, pur = np.zeros((3, max(k_tot, 1)), dtype=np.float64)
            lib.insample_take(handle, *[_ptr(a, _I) for a in arrs], _ptr(mass, _F), _ptr(held, _D), _ptr(real, _D), _ptr(pur, _D))
            taken = True
        finally:
            if not taken and handle:
                lib.insample_free(handle)
        ptr, st, sl, size_a, ix = arrs
        ends = np.r_[0, np.cumsum(size_a[:k_tot])]
        S_all = [
            (ix[ends[i] : ends[i + 1]], mass[ends[i] : ends[i + 1]].astype(float), float(pur[i]), float(held[i]), float(real[i]))
            for i in range(k_tot)
        ]
        S_sets, S_sigs = S_all[: int(sz[2])], S_all[int(sz[2]) :]
        Kh_c, sw_c, swp, err = Kh_all[: K + 1], sw_all[:-1], int(run[0]), float(run[1])
        D_c = [(st[ptr[i] : ptr[i + 1]], sl[ptr[i] : ptr[i + 1]]) for i in range(swp)]
    else:
        res_py = _sample_python(
            G_c, z_c, N, lw_c, v_a, num_a, gram, info_c,
            coverage=coverage, link=link, least=least, leads=leads,
            burn=burn, keep=keep, most=most, tol=tol, heat=heat, seed=seed,
            own=own_i, sets_link=sets_link,
        )
        pq_c, eff_c, Kh_c, sw_c = res_py["pq"], res_py["eff"], res_py["K"], res_py["swaps"]
        swp, err, S_sets, S_sigs, D_c = res_py["sweeps"], res_py["error"], res_py["sets"], res_py["signals"], res_py["draws"]

    pq = pq_c[:, inv_c]
    eff = eff_c[inv_c] * sgn
    S_sets_u = [(ord_c[c].astype(np.int32), l, pu, h, r) for c, l, pu, h, r in S_sets]
    S_sigs_u = [(ord_c[c].astype(np.int32), l, pu, h, r) for c, l, pu, h, r in S_sigs]
    D_out = [(ord_c[gd].astype(np.int32), md) for gd, md in D_c]
    return {
        "pq": pq, "eff": eff, "K": Kh_c, "swaps": sw_c,
        "sweeps": swp, "error": err, "sets": S_sets_u, "signals": S_sigs_u, "draws": D_out,
    }


def _fit_grouped(
    G: np.ndarray,
    z: np.ndarray,
    N: float,
    v: np.ndarray,
    gram: bool,
    classes: np.ndarray | None,
    tables: dict[str, Any] | None,
    group: np.ndarray,
    *,
    thin: int = 200,
    **kw: Any,
) -> dict[str, Any]:
    p_orig = len(group)
    cls = np.zeros(p_orig, dtype=np.int64) if classes is None else np.asarray(classes, dtype=np.int64)
    if len(cls) != p_orig:
        raise ValueError(f"classes length ({len(cls)}) must match variants ({p_orig})")
    tbl = _flat_tables(int(cls.max()) + 1 if p_orig else 1, len(v)) if tables is None else tables
    rate = np.asarray(tbl["rate"], dtype=np.float64)
    if rate.ndim != 2 or rate.shape[1] != len(v):
        raise ValueError(f"tables['rate'] must have {len(v)} effect-size columns (got shape {rate.shape})")
    if rate.shape[1] > _MAX_SCALES:
        raise ValueError(f"tables['rate'] supports at most {_MAX_SCALES} scales")
    nc = rate.shape[0]
    lam = np.exp(rate)[cls].T  # (M, p_orig)
    q = len(z)
    tot = np.stack([np.bincount(group, weights=lam[s], minlength=q) for s in range(len(v))])
    r = _sample_core(G, z, N, np.log(np.maximum(tot, 1e-300)), v, np.log(np.maximum(tbl["number"], 1e-12)), gram, **kw)
    pq = r["pq"][:, group] * lam / np.maximum(tot[:, group], 1e-300)
    pip = np.minimum(pq.sum(axis=0), 1.0)
    part = pip / np.maximum(r["pq"].sum(axis=0)[group], 1e-300)
    order = np.argsort(group, kind="stable")
    at = np.r_[0, np.cumsum(np.bincount(group, minlength=q))]

    def _expand(S_list: list[Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for c, l, pu, held, real in S_list:
            pairs = sorted(
                ((int(i_v), float(f * part[i_v])) for k_g, f in zip(c, l) for i_v in order[at[k_g] : at[k_g + 1]]),
                key=lambda t: (-t[1], t[0]),
            )
            idx_list = [i_v for i_v, _ in pairs]
            w_list = [f for _, f in pairs]
            out.append({
                "indices": idx_list,
                "variants": idx_list,
                "weights": w_list,
                "lead": idx_list[0] if idx_list else -1,
                "coverage": float(held),
                "probability": float(held),
                "real": float(real),
                "purity": float(pu),
                "size": len(idx_list),
            })
        return out

    first_rep = np.zeros(q, dtype=np.int64)
    o2 = np.argsort(part, kind="stable")
    first_rep[group[o2]] = o2
    step_d = max(len(r["draws"]) // max(thin, 1), 1)
    draws_thin = r["draws"][::step_d]
    return {
        "pip": pip,
        "effect": r["eff"][group] * part,
        "sets": _expand(r["sets"]),
        "signals": _expand(r["signals"]),
        "number": r["K"],
        "sweeps": r["sweeps"],
        "error": r["error"],
        "swaps": r["swaps"],
        "record": {
            "classes": np.bincount(cls, minlength=nc).tolist(),
            "mass": [np.bincount(cls, weights=m, minlength=nc).tolist() for m in pq],
            "number": r["K"].tolist(),
            "draws": [[cls[first_rep[g_d]].tolist(), m_d.tolist()] for g_d, m_d in draws_thin],
        },
    }



def _filter_credible_sets(
    signals: list[dict[str, Any]],
    coverage: float,
    min_purity: float,
) -> list[dict[str, Any]]:
    """Return purity-aware credible sets with posterior signal probability >= coverage and purity >= min_purity."""
    return [
        s for s in signals
        if float(s.get("real", s.get("coverage", 0.0))) >= float(coverage) - 1e-12
        and float(s.get("purity", 0.0)) >= float(min_purity) - 1e-12
    ]


def _pad_record_classes(rec: dict[str, Any], classes: np.ndarray | None, p: int) -> dict[str, Any]:
    cls_all = np.zeros(p, dtype=np.int64) if classes is None else np.asarray(classes, dtype=np.int64)
    counts = np.bincount(cls_all, minlength=len(rec["classes"])).tolist()
    nc = len(counts)
    mass_old = rec.get("mass", [])
    if mass_old and len(mass_old[0]) < nc:
        mass_pad = [list(row) + [0.0] * (nc - len(row)) for row in mass_old]
        return {**rec, "classes": counts, "mass": mass_pad}
    return {**rec, "classes": counts}


def _to_finemap_result(
    p: int,
    pip: np.ndarray,
    beta_mean: np.ndarray,
    sets: list[dict[str, Any]],
    *,
    engine_name: str,
    sigma2: float = 1.0,
    sweeps: int = 0,
    converged: bool = True,
    diag_extra: dict[str, Any] | None = None,
) -> FineMapResult:
    """Wrap insample / QTL posterior into standard FineMapResult for zero-glue coloc() & link_genes()."""
    pi_vec = np.full(p, 1.0 / max(p, 1), dtype=np.float64) if p > 0 else np.zeros(0, dtype=np.float64)
    L = len(sets)
    if L > 0 and p > 0:
        alpha = np.zeros((L, p), dtype=np.float64)
        lbf = np.zeros(L, dtype=np.float64)
        for li, s in enumerate(sets):
            idx = np.asarray(s["indices"], dtype=np.int64)
            w = np.asarray(s.get("weights", np.ones(len(idx))), dtype=np.float64)
            ws = float(np.sum(w))
            if ws > 0.0 and len(idx) > 0:
                alpha[li, idx] = w / ws
            mass = min(max(float(s.get("coverage", 0.95)), 1e-9), 1.0 - 1e-9)
            lbf[li] = math.log(mass / (1.0 - mass))
        cond_b = np.where(pip > 1e-8, beta_mean / np.maximum(pip, 1e-8), 0.0)
        mu = np.tile(cond_b, (L, 1))
        lbf_var = np.log(np.maximum(alpha, 1e-300)) - np.log(np.maximum(pi_vec[None, :], 1e-300)) + lbf[:, None]
    else:
        alpha = np.zeros((0, p), dtype=np.float64)
        mu = np.zeros((0, p), dtype=np.float64)
        lbf = np.zeros(0, dtype=np.float64)
        lbf_var = np.zeros((0, p), dtype=np.float64)

    diag: dict[str, Any] = {"engine": engine_name}
    if diag_extra:
        diag.update(diag_extra)
    return FineMapResult(
        pip=pip,
        alpha=alpha,
        mu=mu,
        mu2=mu * mu,
        lbf=lbf,
        lbf_variable=lbf_var,
        credible_sets=sets,
        prior_weights=pi_vec,
        beta_mean=beta_mean,
        sigma2=float(sigma2),
        s_mismatch=0.0,
        tau2_inf=0.0,
        outlier_prob=np.zeros(p, dtype=np.float64),
        flip_prob=np.zeros(p, dtype=np.float64),
        elbo=0.0,
        converged=bool(converged),
        n_iter=int(sweeps),
        diagnostics=diag,
    )


def _empty_result(p: int, engine_name: str, nc: int = 1, ns: int = len(_DEFAULT_SIZES)) -> FineMapResult:
    rec = {
        "classes": [p] + [0] * (nc - 1),
        "mass": [[0.0] * nc for _ in range(ns)],
        "number": [1.0] + [0.0] * _MAX_SIGNALS,
        "draws": [],
    }
    return _to_finemap_result(
        p, np.zeros(p, dtype=np.float64), np.zeros(p, dtype=np.float64), [],
        engine_name=engine_name, sigma2=0.0, sweeps=0, converged=True,
        diag_extra={"noise": 0.0, "people": math.inf, "unseen": 0.0, "signals": [], "number": rec["number"], "pip_se": 0.0, "record": rec},
    )


def _canonical_order_insample(z_a: np.ndarray, R_a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic permutation- and allele-sign-invariant ordering prior to Directions/Panel factorization."""
    rz = R_a @ z_a
    s_pre = np.where(z_a < -1e-12, -1.0, np.where(z_a > 1e-12, 1.0, np.where(rz < -1e-12, -1.0, 1.0)))
    z_s = z_a * s_pre
    R_s = R_a * np.outer(s_pre, s_pre)
    rz_s = R_s @ z_s
    r2_sum = np.sum(R_s * R_s, axis=1)
    perm = np.lexsort((-np.round(rz_s, 9), -np.round(r2_sum, 9), -np.round(z_s, 9))).astype(np.int64)
    return perm, s_pre


def _remap_cs_list(cs_list: list[dict[str, Any]], perm: np.ndarray) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for cs in cs_list:
        idx_orig = [int(perm[i]) for i in cs["indices"]]
        pairs = sorted(zip(idx_orig, cs["weights"]), key=lambda t: (-float(t[1]), int(t[0])))
        ix_s = [i for i, _ in pairs]
        w_s = [float(w) for _, w in pairs]
        out.append({
            **cs,
            "indices": ix_s,
            "variants": ix_s,
            "weights": w_s,
            "lead": ix_s[0] if ix_s else -1,
            "size": len(ix_s),
        })
    return out


def _rank1_unit_noise_result(
    p: int,
    idx_act: np.ndarray,
    z_a: np.ndarray,
    R_act: np.ndarray | None,
    v_grid: np.ndarray,
    classes: np.ndarray | None,
    tables: dict[str, Any] | None,
    coverage: float,
    min_purity: float,
    rank_val: int,
    people_val: float,
) -> FineMapResult:
    """Exact unit-noise (s=1) Gaussian Wakefield BF for p=1 or rank-1 loci with true purity & full record."""
    cls = np.zeros(p, dtype=np.int64) if classes is None else np.asarray(classes, dtype=np.int64)
    if len(cls) != p:
        raise ValueError(f"classes length ({len(cls)}) must match variants ({p})")
    tbl = _flat_tables(int(cls.max()) + 1 if p else 1, len(v_grid)) if tables is None else tables
    rate = np.asarray(tbl["rate"], dtype=np.float64)
    if rate.ndim != 2 or rate.shape[1] != len(v_grid):
        raise ValueError(f"tables['rate'] must have {len(v_grid)} effect-size columns (got shape {rate.shape})")
    nc = rate.shape[0]
    p0_prior = max(float(tbl["number"][0]), 1e-12)
    p1_prior = max(float(tbl["number"][1]) if len(tbl["number"]) > 1 else 0.25, 1e-12)

    z_act = z_a[idx_act]
    cls_act = cls[idx_act]
    lam_act = np.exp(rate)[cls_act].T  # (M, n_act)
    lam_norm = lam_act / max(float(np.sum(lam_act)), 1e-300)
    lbf_scales = -0.5 * np.log1p(v_grid[:, None]) + 0.5 * (z_act[None, :] ** 2) * (v_grid[:, None] / (1.0 + v_grid[:, None]))
    log_terms = np.log(np.maximum(lam_norm, 1e-300)) + lbf_scales
    mx_l = float(np.max(log_terms))
    w_v = np.exp(np.maximum(log_terms - mx_l, -700.0))
    lbf_avg = mx_l + math.log(max(float(np.sum(w_v)), 1e-300))
    log_odds = math.log(p1_prior / p0_prior) + lbf_avg
    post_p1 = 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, log_odds))))

    pq_act = (w_v / max(float(np.sum(w_v)), 1e-300)) * post_p1  # (M, n_act)
    pq_full = np.zeros((len(v_grid), p), dtype=np.float64)
    pq_full[:, idx_act] = pq_act
    pip_full = np.minimum(pq_full.sum(axis=0), 1.0)
    b_full = np.zeros(p, dtype=np.float64)
    b_full[idx_act] = np.sum(pq_act * (v_grid[:, None] / (1.0 + v_grid[:, None])) * z_act[None, :], axis=0)

    signals_1: list[dict[str, Any]] = []
    if coverage > 0.0 and post_p1 > 0.0 and len(idx_act) > 0:
        w_act = pip_full[idx_act]
        ord_a = np.argsort(-w_act, kind="mergesort")
        goal = float(coverage) * post_p1
        k1 = int(np.searchsorted(np.cumsum(w_act[ord_a]), goal)) + 1
        sub_loc = ord_a[: min(k1, len(idx_act))]
        idx_orig = [int(idx_act[i]) for i in sub_loc]
        if len(sub_loc) <= 1 or R_act is None:
            pur = 1.0
        else:
            pur = float(np.min(np.abs(R_act[np.ix_(sub_loc, sub_loc)])))
        held = float(np.sum(w_act[sub_loc]))
        signals_1.append({
            "indices": idx_orig,
            "variants": idx_orig,
            "weights": [float(pip_full[i]) for i in idx_orig],
            "lead": idx_orig[0],
            "coverage": min(held, post_p1),
            "probability": min(held, post_p1),
            "real": float(post_p1),
            "purity": float(pur),
            "size": len(idx_orig),
        })

    cs_filt = _filter_credible_sets(signals_1, float(coverage), float(min_purity))
    num_full = np.zeros(_MAX_SIGNALS + 1, dtype=np.float64)
    num_full[0] = 1.0 - post_p1
    num_full[1] = post_p1
    rec = {
        "classes": np.bincount(cls, minlength=nc).tolist(),
        "mass": [np.bincount(cls, weights=m, minlength=nc).tolist() for m in pq_full],
        "number": num_full.tolist(),
        "draws": [],
    }
    return _to_finemap_result(
        p, pip_full, b_full, cs_filt,
        engine_name="insample_unit_noise_rank1", sigma2=1.0, sweeps=1, converged=True,
        diag_extra={
            "noise": 1.0, "people": float(people_val), "unseen": 0.0, "rank": int(rank_val),
            "signals": signals_1, "number": num_full.tolist(), "pip_se": 0.0, "record": rec,
        },
    )


def finemap_insample(
    z: np.ndarray,
    R: np.ndarray | FactoredLD | Panel,
    *,
    panel_n: float | str | None = None,
    classes: np.ndarray | None = None,
    tables: dict[str, Any] | None = None,
    coverage: float = 0.95,
    min_purity: float = 0.5,
    tol: float = 0.02,
    se: np.ndarray | None = None,
    seed: int = 1,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
    **kw: Any,
) -> FineMapResult:
    """In-sample or same-population summary-statistic fine-mapping (exact Normal-Jeffreys model, K <= 127).

    Scope: Designed strictly for exact in-sample LD (``panel_n=None``) or un-regularized same-population
    external LD panels (``panel_n=<n_ref>`` or ``panel_n="auto"``, denoised via Ledoit-Wolf 2020 ``Panel(R)``).
    For cross-ancestry, mismatched, or allele-flipped external LD panels, use ``apsidal.finemap()``.

    ``R`` may be ``FactoredLD(X)``: the result is that of the correlation matrix of ``X``, which is not built if there are more
    variants than people and ``panel_n`` is not given.
    ``se``: standard errors per allele. The result keeps them, for exports with effects per allele.
    """
    with _OneBlasThread():  # so that the result does not depend on the number of BLAS threads
        res = _fit_insample(
            z, _factored_input(R, np.size(z), panel_n) if isinstance(R, FactoredLD) else R, panel_n=panel_n, classes=classes, tables=tables,
            coverage=coverage, min_purity=min_purity, tol=tol, seed=seed, device=device, backend=backend, n_threads=n_threads, **kw,
        )
    if se is not None:
        res.se = standard_errors([se], np.ones((1, len(res.pip)), dtype=bool))
    return res


class _Columns:
    """Factored LD with more variants than rows: standardized genotypes X (rows x variants), zero where a variant does not vary."""

    def __init__(self, X: np.ndarray) -> None:
        self.X = X
        self.active = np.any(X != 0.0, axis=0)

    def region(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Order and signs of the variants that vary, as _canonical_order_insample() finds them, and F and u with R = F F', z = F u: from
        the eigenvectors of X X', which has one row per person and not per variant."""
        X, z_a = self.X[:, self.active], z[self.active]
        K = X @ X.T / len(X)
        rz = X.T @ (X @ z_a) / len(X)
        sign = np.where(z_a < -1e-12, -1.0, np.where(z_a > 1e-12, 1.0, np.where(rz < -1e-12, -1.0, 1.0)))
        r2 = np.einsum("ij,ij->j", X, K @ X) / len(X)
        perm = np.lexsort((-np.round(rz * sign, 9), -np.round(r2, 9), -np.round(z_a * sign, 9))).astype(np.int64)
        lam, V = np.linalg.eigh(K)
        F = (X.T @ V[:, ::-1])[perm] * (sign[perm] / math.sqrt(len(X)))[:, None]
        # as many directions as leave less than 1e-9 of the variance of every variant, the rule of Directions
        left = np.max(np.cumsum((F * F)[:, ::-1], axis=1), axis=0)
        F = F[:, : max(F.shape[1] - int(np.searchsorted(left, 1e-9, side="right")), 1)]
        return perm, sign, F, (F.T @ (z_a * sign)[perm]) / np.maximum(lam[::-1][: F.shape[1]], 1e-300)


def _factored_input(R: FactoredLD, p: int, panel_n: Any) -> np.ndarray | _Columns:
    """Factored LD as the correlation matrix, or as columns where that takes less memory and the matrix itself is not needed."""
    X = np.asarray(R.X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != p or not np.all(np.isfinite(X)):
        raise ValueError(f"FactoredLD must hold finite numbers for {p} variants, got shape {X.shape}")
    size = np.sqrt(np.mean(X * X, axis=0))
    some = size > 1e-6
    X = X * np.where(some, 1.0 / np.where(some, size, 1.0), 0.0)
    if p > len(X) and panel_n is None:
        return _Columns(X)
    out = X.T @ X / len(X)
    np.fill_diagonal(out, some.astype(np.float64))
    return out


def _fit_insample(
    z: np.ndarray,
    R: np.ndarray | Panel | _Columns,
    *,
    panel_n: float | str | None,
    classes: np.ndarray | None,
    tables: dict[str, Any] | None,
    coverage: float,
    min_purity: float,
    tol: float,
    seed: int,
    device: str | None,
    backend: str | None,
    n_threads: int | None,
    **kw: Any,
) -> FineMapResult:
    _, be, nt = validate_runtime_args(device, backend, n_threads)
    z_a = np.asarray(z, dtype=np.float64).ravel()
    p = len(z_a)
    if p == 0:
        return _empty_result(0, "insample")
    if not np.all(np.isfinite(z_a)):
        raise ValueError("z must contain finite values")
    check_z_range(z_a)

    # Strict panel_n validation (reject bool, NaN, Inf, -Inf, < 2, or invalid string)
    explicit_n: float | None = None
    if panel_n is not None:
        if isinstance(panel_n, bool):
            raise ValueError(f"panel_n must be 'auto' or a finite number >= 2 (got {panel_n!r})")
        if isinstance(panel_n, str):
            if panel_n.lower() != "auto":
                raise ValueError(f"panel_n must be 'auto' or a finite number >= 2 (got {panel_n!r})")
        else:
            explicit_n = float(panel_n)
            if not math.isfinite(explicit_n) or explicit_n < 2.0:
                raise ValueError(f"panel_n must be a finite number >= 2 (got {explicit_n})")

    # Strict R validation for BOTH Panel and ndarray inputs before any early returns!
    if isinstance(R, Panel):
        if R.p_full != p:
            raise ValueError(f"R shape ({R.p_full}, {R.p_full}) does not match z length ({p})")
        active = R.active.copy()
        R_valid: np.ndarray | None = None
    elif isinstance(R, _Columns):
        active, R_valid = R.active, None
        if not np.any(active):
            raise ValueError("R has zero positive-variance variants (zero rank)")
    else:
        R_valid, active = _validate_corr_matrix(R, expected_p=p)

    if float(np.dot(z_a[active], z_a[active])) <= 1e-30:
        nc = int(np.max(classes)) + 1 if classes is not None and len(classes) else 1
        return _empty_result(p, "insample", nc=nc)

    v_grid = _effect_sizes()
    idx_act = np.flatnonzero(active)
    if len(idx_act) == 1:
        R_sub1 = R_valid[np.ix_(idx_act, idx_act)] if R_valid is not None else np.ones((1, 1), dtype=np.float64)
        return _rank1_unit_noise_result(
            p, idx_act, z_a, R_sub1, v_grid, classes, tables,
            float(coverage), float(min_purity), rank_val=1,
            people_val=explicit_n if explicit_n is not None else math.inf,
        )

    sampler_kw = dict(coverage=float(coverage), link=float(min_purity), tol=float(tol), seed=int(seed), backend=be, n_threads=nt, **kw)

    # Panel(R) Ledoit-Wolf (2020) denoised same-population mode (strictly on polymorphic idx_act)
    if isinstance(R, Panel) or panel_n is not None:
        p_act = len(idx_act)
        if isinstance(R, Panel):
            P = R
            perm_p = np.arange(p_act, dtype=np.int64)
            s_pre_p = np.ones(p_act, dtype=np.float64)
            z_p = z_a[idx_act]
            orig_map_p = idx_act
            cls_p = None if classes is None else np.asarray(classes, dtype=np.int64)[orig_map_p]
        else:
            assert R_valid is not None
            z_act_p = z_a[idx_act]
            R_act_p = R_valid[np.ix_(idx_act, idx_act)]
            perm_p, s_pre_p = _canonical_order_insample(z_act_p, R_act_p)
            z_p = (z_act_p * s_pre_p)[perm_p]
            R_p = (R_act_p * np.outer(s_pre_p, s_pre_p))[np.ix_(perm_p, perm_p)]
            P = Panel(R_p)
            orig_map_p = idx_act[perm_p]
            cls_p = None if classes is None else np.asarray(classes, dtype=np.int64)[orig_map_p]
        b_vec = np.zeros(p_act, dtype=np.float64)
        n_est = math.inf
        t_est = 0.0
        out_raw: dict[str, Any] = {}
        for go in range(5):
            a_proj, rest_proj = P.turn(z_p)
            m_proj = P.U.T @ b_vec
            best = _read_panel(P, a_proj, rest_proj, m_proj, panel_n=explicit_n)
            if go and best[0] - _panel_fit_nll(P, n_est, t_est, a_proj, rest_proj, m_proj)[0] < 1.0:
                break
            n_est, t_est = best[2], best[3]
            d_eig = P.l if math.isinf(n_est) else P.variance(n_est)
            S_mat = P.matrix(d_eig + t_est, t_est if P.r < p_act else 0.0)
            h_sc = np.sqrt(np.maximum(np.diag(S_mat), 1e-12))
            S_mat = (S_mat / h_sc[None, :]) / h_sc[:, None]
            np.fill_diagonal(S_mat, 1.0)
            a1, rest1 = P.turn(h_sc * z_p)
            s0 = math.sqrt(max((float(np.sum(a1 * a1 / (d_eig + t_est))) + (rest1 / t_est if P.r < p_act else 0.0)) / p_act, 1e-30))
            G_d, z_d, inf_d, grp, sgns = _dedup_symmetric_gram(np.round(S_mat, 10), np.round(z_p / s0, 10), np.ones(p_act, dtype=np.float64))
            out_raw = _fit_grouped(G_d, z_d, float(p_act), v_grid, True, cls_p, tables, grp, info=inf_d, **sampler_kw)
            b_vec = out_raw["effect"] * sgns * s0
            r_res = h_sc * (z_p - S_mat @ b_vec)
            a_r, rest_r = P.turn(r_res)
            noise_est = (float(np.sum(a_r * a_r / (d_eig + t_est))) + (rest_r / t_est if P.r < p_act else 0.0)) / p_act
            out_raw["effect"] = b_vec
            out_raw["noise"] = noise_est
            out_raw["people"] = n_est
            out_raw["unseen"] = t_est
            out_raw["rank"] = P.r

        pip_orig = np.zeros(p, dtype=np.float64)
        eff_orig = np.zeros(p, dtype=np.float64)
        pip_orig[orig_map_p] = out_raw["pip"]
        eff_orig[orig_map_p] = out_raw["effect"] * s_pre_p[perm_p]
        sigs_orig = _remap_cs_list(out_raw["signals"], orig_map_p)
        cs_filt = _filter_credible_sets(sigs_orig, float(coverage), float(min_purity))
        rec_p = out_raw["record"]
        if p_act < p:
            rec_p = _pad_record_classes(rec_p, classes, p)
        return _to_finemap_result(
            p, pip_orig, eff_orig, cs_filt,
            engine_name="insample_panel", sigma2=float(out_raw["noise"]), sweeps=int(out_raw["sweeps"]),
            converged=bool(out_raw["error"] <= tol),
            diag_extra={
                "noise": float(out_raw["noise"]), "people": float(out_raw["people"]), "unseen": float(out_raw["unseen"]),
                "rank": int(out_raw["rank"]), "signals": sigs_orig, "number": out_raw["number"].tolist(),
                "pip_se": float(out_raw["error"]), "record": rec_p, "reference_ld_suspected": False,
            },
        )

    # Exact in-sample LD: variants that vary, in canonical order; u are the coordinates of z in the N directions of R
    if isinstance(R, _Columns):
        R_act = None
        perm_a, s_pre_a, F, u = R.region(z_a)
        N = F.shape[1]
    else:
        assert R_valid is not None
        z_act = z_a[idx_act]
        R_act = R_valid[np.ix_(idx_act, idx_act)]
        perm_a, s_pre_a = _canonical_order_insample(z_act, R_act)
        z_c = (z_act * s_pre_a)[perm_a]
        R_c = (R_act * np.outer(s_pre_a, s_pre_a))[np.ix_(perm_a, perm_a)]
        D_obj = Directions(R_c)
        N = D_obj.N
        u = D_obj(z_c) if N >= 2 else np.zeros(1)
    orig_map = idx_act[perm_a]
    if N < 2:
        return _rank1_unit_noise_result(
            p, idx_act, z_a, R_act, v_grid, classes, tables,
            float(coverage), float(min_purity), rank_val=int(N), people_val=math.inf,
        )
    u_norm2 = float(u @ u)
    if u_norm2 <= 1e-30:
        nc = int(np.max(classes)) + 1 if classes is not None and len(classes) else 1
        return _empty_result(p, "insample", nc=nc)
    s_rms = math.sqrt(u_norm2 / N)
    cls_c = None if classes is None else np.asarray(classes, dtype=np.int64)[orig_map]
    if isinstance(R, _Columns):
        h_info = np.maximum(np.einsum("ij,ij->i", F, F), 1e-12)
        unit = F / np.sqrt(h_info)[:, None]
        first, grp, z_d, sgns = _dedup_symmetric_genotypes(unit.T, u / math.sqrt(u_norm2), float(N))
        out_raw = _fit_grouped(unit[first], z_d, float(N), v_grid, False, cls_c, tables, grp, info=h_info[first], wide=True, **sampler_kw)
        b_c = out_raw["effect"] * sgns * s_rms / np.sqrt(h_info)
        left = u - F.T @ b_c
    else:
        G_mat, y_sc, h_info = (R_c, z_c, np.ones(len(z_c), dtype=np.float64)) if D_obj.whole else D_obj.weigh(u)
        G_d, z_d, inf_d, grp, sgns = _dedup_symmetric_gram(G_mat, y_sc / s_rms, h_info)
        out_raw = _fit_grouped(G_d, z_d, float(N), v_grid, True, cls_c, tables, grp, info=inf_d, **sampler_kw)
        b_c = out_raw["effect"] * sgns * s_rms / np.sqrt(h_info)
        left = u - D_obj(R_c @ b_c)
    k_exp = float(np.dot(out_raw["number"], np.arange(len(out_raw["number"]))))
    noise_est = float(np.sum(left**2)) / max(float(N) - k_exp, 1.0)

    pip_orig = np.zeros(p, dtype=np.float64)
    eff_orig = np.zeros(p, dtype=np.float64)
    pip_orig[orig_map] = out_raw["pip"]
    eff_orig[orig_map] = b_c * s_pre_a[perm_a]
    sigs_orig = _remap_cs_list(out_raw["signals"], orig_map)
    cs_filt = _filter_credible_sets(sigs_orig, float(coverage), float(min_purity))
    rec_out = out_raw["record"]
    if len(idx_act) < p:
        rec_out = _pad_record_classes(rec_out, classes, p)
    return _to_finemap_result(
        p, pip_orig, eff_orig, cs_filt,
        engine_name="insample", sigma2=noise_est, sweeps=int(out_raw["sweeps"]),
        converged=bool(out_raw["error"] <= tol),
        diag_extra={
            "noise": noise_est, "people": math.inf, "unseen": 0.0, "rank": int(N),
            "signals": sigs_orig, "number": out_raw["number"].tolist(),
            "pip_se": float(out_raw["error"]), "record": rec_out, "reference_ld_suspected": bool(noise_est > 2.0),
        },
    )

def fill_missing_genotypes(X: np.ndarray) -> np.ndarray:
    """NaN genotypes replaced by the mean of the variant among the people who have one (0 if nobody has)."""
    miss = np.isnan(X)
    if not miss.any():
        return X
    seen = np.maximum(np.sum(~miss, axis=0), 1)
    return np.where(miss, np.sum(np.where(miss, 0.0, X), axis=0) / seen, X)


def finemap_qtl(
    X: np.ndarray,
    y: np.ndarray | str | os.PathLike[str] | PbxReader,
    *,
    covariates: np.ndarray | None = None,
    removed_covariates: int = 0,
    classes: np.ndarray | None = None,
    gene: str | None = None,
    donor_col: str | None = None,
    sample_ids: list[str] | tuple[str, ...] | np.ndarray | None = None,
    donors: list[str] | tuple[str, ...] | np.ndarray | None = None,
    cell_type_col: str | None = None,
    cell_type: str | None = None,
    cell_mask: Any = None,
    covariate_cols: list[str] | tuple[str, ...] | None = None,
    aggregate: str = "log1p_cpm",
    rank_int: bool = False,
    tables: dict[str, Any] | None = None,
    coverage: float = 0.95,
    min_purity: float = 0.5,
    tol: float = 0.02,
    seed: int = 1,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
    **kw: Any,
) -> FineMapResult:
    """Individual-level genotype-phenotype (cis-eQTL / molecular QTL) fine-mapping with zero O(p^2) LD matrix.

    Intended for exact in-sample individual genotypes and approximately Gaussian residuals.
    For heavy-tailed quantitative traits (especially with rare MAF < 2% variants), apply a
    Blom rank inverse-normal transformation to ``y`` before calling.
    """
    _, be, nt = validate_runtime_args(device, backend, n_threads)
    X_a = np.asarray(X, dtype=np.float64)
    pbx_info_diag: dict[str, Any] | None = None
    if is_pbx_source(y):
        if gene is None:
            raise ValueError("gene must be provided when y is a .pbx file, URL, or PbxReader")
        eff_ids = sample_ids if sample_ids is not None else donors
        s_ids = None
        if eff_ids is not None:
            s_ids = [str(s) for s in eff_ids]
            if len(s_ids) != X_a.shape[0]:
                raise ValueError(f"sample_ids length {len(s_ids)} != X rows {X_a.shape[0]}")
        # Pass donors=s_ids directly so Blom rank-INT & categorical covariates compute strictly over genotyped samples!
        validate_pbx_genotype_alignment(
            y, donor_col=donor_col, sample_ids=(sample_ids if sample_ids is not None else donors),
            cell_type_col=cell_type_col, cell_type=cell_type, cell_mask=cell_mask,
        )
        pbx_ex = read_pbx_expression(
            y, gene=gene, donor_col=donor_col, cell_type_col=cell_type_col,
            cell_type=cell_type, cell_mask=cell_mask, covariate_cols=covariate_cols,
            aggregate=aggregate, rank_int=rank_int, donors=s_ids,
        )
        y_a = np.asarray(pbx_ex["y"], dtype=np.float64).ravel()
        pbx_cov = pbx_ex["covariates"]
        n_cells_al = np.asarray(pbx_ex["n_cells_per_sample"], dtype=np.int64)
        if not np.all(np.isfinite(y_a)):
            fin = np.isfinite(y_a)
            if int(np.sum(fin)) < 2:
                raise ValueError("Fewer than 2 finite samples remain after excluding missing .pbx values")
            X_a = X_a[fin]
            y_a = y_a[fin]
            n_cells_al = n_cells_al[fin]
            if pbx_cov is not None:
                pbx_cov = pbx_cov[fin]
            if covariates is not None:
                cov_tmp = np.asarray(covariates, dtype=np.float64)
                covariates = cov_tmp[fin] if cov_tmp.ndim == 2 else cov_tmp[fin, None]
        if pbx_cov is not None:
            if covariates is None:
                covariates = pbx_cov
            else:
                cov_u = np.asarray(covariates, dtype=np.float64)
                if cov_u.ndim == 1:
                    cov_u = cov_u[:, None]
                covariates = np.hstack([cov_u, pbx_cov])
        pbx_info_diag = {
            "gene_name": pbx_ex["gene_name"],
            "gene_id": pbx_ex["gene_id"],
            "gene_index": int(pbx_ex["gene_index"]),
            "covariate_names": list(pbx_ex["covariate_names"]),
            "n_samples": int(len(y_a)),
            "n_cells_total": int(np.sum(n_cells_al)),
        }
    else:
        y_a = np.asarray(y, dtype=np.float64).ravel()
    if X_a.ndim != 2:
        raise ValueError(f"X must be 2D (n_samples, n_variants), got shape {X_a.shape}")
    n, p0 = X_a.shape
    if len(y_a) != n:
        raise ValueError(f"y length ({len(y_a)}) must match X rows ({n})")
    if p0 == 0:
        return _empty_result(0, "insample_qtl")
    if not np.all(np.isfinite(y_a)):
        raise ValueError("y must contain finite values")
    if rank_int and pbx_info_diag is None:  # a .pbx source is transformed as it is read
        y_a = _blom_rank_int(y_a)
    if np.any(np.isinf(X_a)):
        raise ValueError("X must not contain Inf values")
    X_a = fill_missing_genotypes(X_a)

    # Two-pass shifted mean centering eliminates catastrophic shift cancellation on X/y/covariates
    X_c = X_a - X_a.mean(axis=0, keepdims=True)
    X_c -= X_c.mean(axis=0, keepdims=True)
    y_c = y_a - float(y_a.mean())
    y_c -= float(y_c.mean())

    if covariates is None:
        Q_c = np.empty((n, 0), dtype=np.float64)
    else:
        cov_a = np.asarray(covariates, dtype=np.float64)
        if cov_a.ndim == 1:
            cov_a = cov_a[:, None]
        if cov_a.shape[0] != n or not np.all(np.isfinite(cov_a)):
            raise ValueError(f"covariates must be finite with {n} rows")
        cov_c = cov_a - cov_a.mean(axis=0, keepdims=True)
        cov_c -= cov_c.mean(axis=0, keepdims=True)
        c_sd = np.sqrt(np.sum(cov_c * cov_c, axis=0))
        keep_c = (c_sd > 0.0) & (c_sd > 1e-14 * np.sqrt(np.sum(cov_a * cov_a, axis=0)))
        if np.any(keep_c):
            cov_u = cov_c[:, keep_c] / c_sd[keep_c][None, :]
            Q_raw, r_qr = np.linalg.qr(cov_u)
            diag_r = np.abs(np.diag(r_qr))
            Q_c = Q_raw[:, diag_r > 1e-9 * max(float(diag_r.max()) if len(diag_r) else 1.0, 1.0)]
        else:
            Q_c = np.empty((n, 0), dtype=np.float64)

    N_dof = n - 1 - Q_c.shape[1] - int(removed_covariates)
    if N_dof < 2:
        raise ValueError(f"Residual degrees of freedom N={N_dof} must be >= 2")

    sd0 = np.sqrt(np.sum(X_c * X_c, axis=0))
    X_res = X_c - Q_c @ (Q_c.T @ X_c) if Q_c.shape[1] > 0 else X_c
    y_res = y_c - Q_c @ (Q_c.T @ y_c) if Q_c.shape[1] > 0 else y_c
    sx = np.sqrt(np.sum(X_res * X_res, axis=0))
    sy = math.sqrt(float(y_res @ y_res))
    y_c_norm = math.sqrt(float(y_c @ y_c))
    use = np.flatnonzero((sd0 > 0.0) & (sx > 1e-6 * np.maximum(sd0, 1e-300)))
    if y_c_norm <= 0.0 or sy <= 1e-12 * max(1.0, y_c_norm) or len(use) == 0:
        nc = int(np.max(classes)) + 1 if classes is not None and len(classes) else 1
        return _empty_result(p0, "insample_qtl", nc=nc)

    U = X_res[:, use] / sx[use][None, :]
    y_u = y_res / sy
    first, group, z_first, sgns = _dedup_symmetric_genotypes(U, y_u, float(N_dof))
    y_skew = 1.0 if float(np.sum(y_u ** 3)) >= 0.0 else -1.0
    y_ord = np.argsort(y_u * y_skew, kind="mergesort")
    cls_use = None if classes is None else np.asarray(classes, dtype=np.int64)[use]
    v_grid = _effect_sizes(float(N_dof))

    out_raw = _fit_grouped(
        U[y_ord][:, first].T, z_first, float(N_dof), v_grid, False, cls_use, tables, group,
        coverage=float(coverage), link=float(min_purity), tol=float(tol), seed=int(seed), backend=be, n_threads=nt, **kw,
    )
    pip_full = np.zeros(p0, dtype=np.float64)
    eff_full = np.zeros(p0, dtype=np.float64)
    pip_full[use] = out_raw["pip"]
    eff_full[use] = out_raw["effect"] * sgns * sy / (math.sqrt(float(N_dof)) * sx[use])

    for s_list in (out_raw["sets"], out_raw["signals"]):
        for cs in s_list:
            mapped = [int(use[i_v]) for i_v in cs["indices"]]
            cs["indices"] = mapped
            cs["variants"] = mapped
            cs["lead"] = mapped[0] if mapped else -1

    y_hat = X_res @ eff_full
    k_exp = float(np.dot(out_raw["number"], np.arange(len(out_raw["number"]))))
    sigma2 = float(np.sum((y_res - y_hat) ** 2)) / max(float(N_dof) - k_exp, 1.0)
    cs_filt = _filter_credible_sets(out_raw["signals"], float(coverage), float(min_purity))
    return _to_finemap_result(
        p0, pip_full, eff_full, cs_filt,
        engine_name="insample_qtl", sigma2=sigma2, sweeps=int(out_raw["sweeps"]),
        converged=bool(out_raw["error"] <= tol),
        diag_extra={
            "dof": int(N_dof), "signals": out_raw["signals"], "number": out_raw["number"].tolist(),
            "pip_se": float(out_raw["error"]),
            "record": _pad_record_classes(out_raw["record"], classes, p0) if len(use) < p0 else out_raw["record"],
            **({"pbx": pbx_info_diag} if pbx_info_diag is not None else {}),
        },
    )


def _update_tables(
    M_mat: np.ndarray,
    H_vec: np.ndarray,
    B_mat: np.ndarray,
    q_vec: np.ndarray,
    rate: np.ndarray,
    most: int,
    features: list[list[int]] | None = None,
    smooth: float = 3.0,
    tie: float = 10.0,
) -> dict[str, Any]:
    N_c = B_mat.sum(axis=0)
    r_c = np.exp(np.asarray(rate, dtype=np.float64)).sum(axis=1)
    q_sum = float(q_vec.sum())
    if q_sum <= 1e-12 or float(N_c.sum()) <= 0.0:
        return _flat_tables(M_mat.shape[0], M_mat.shape[1], mean_signals=0.05, most=most)
    E_c = B_mat.T @ (q_vec / np.maximum(B_mat @ r_c, 1e-300))
    E_c = E_c * q_sum / max(float(E_c @ r_c), 1e-300)
    m_c = M_mat.sum(axis=1)
    pi_s = (M_mat.sum(axis=0) + 0.5) / (float(M_mat.sum()) + 0.5 * M_mat.shape[1])
    top = 1e-9 * max(float(E_c.max()), 1e-300)
    if features is None:
        c_vec = (m_c + smooth * N_c / N_c.sum() + 0.02) / np.maximum(E_c, top)
    else:
        c_vec = np.full(len(m_c), q_sum / max(float(E_c.sum()), 1e-300), dtype=np.float64)
        for _ in range(30):
            for feat in features:
                f_idx = np.asarray(feat, dtype=np.int64)
                e_f = np.bincount(f_idx, weights=E_c * c_vec)
                s_f = smooth * np.bincount(f_idx, weights=N_c) / N_c.sum()
                c_vec = c_vec * ((np.bincount(f_idx, weights=m_c) + s_f + 0.02) / np.maximum(e_f + s_f + 0.02, 1e-300))[f_idx]
    lam = c_vec[:, None] * (M_mat + tie * pi_s[None, :]) / (m_c + tie)[:, None]
    lam = np.maximum(lam, 1e-300)
    k_arr = np.arange(most + 1, dtype=np.float64)
    H_norm = H_vec / max(float(H_vec.sum()), 1e-300)
    obj = lambda t: -float(H_norm @ np.log(np.maximum(_negbin_number_prior(math.exp(t[0]), math.exp(t[1]), most), 1e-300)))
    t_par = np.array([math.log(max(float(H_norm @ k_arr), 0.05)), 0.0], dtype=np.float64)
    step_h, cur_v = 0.5, obj(t_par)
    while step_h > 1e-3:
        moved = False
        for d_step in ((step_h, 0.0), (-step_h, 0.0), (0.0, step_h), (0.0, -step_h)):
            u_par = t_par + d_step
            if abs(u_par[0]) < 6.0 and abs(u_par[1]) < 6.0:
                val = obj(u_par)
                if val < cur_v - 1e-12:
                    t_par, cur_v, moved = u_par, val, True
        if not moved:
            step_h *= 0.5
    return {
        "rate": np.log(lam / float(lam.max())).round(4).tolist(),
        "number": _negbin_number_prior(math.exp(t_par[0]), math.exp(t_par[1]), most),
    }


def learn_insample_priors(
    fits: list[FineMapResult | dict[str, Any]],
    *,
    tables: dict[str, Any] | None = None,
    features: list[list[int]] | None = None,
    steps: int = 50,
    min_ess_frac: float = 0.3,
    smooth: float = 3.0,
    tie: float = 10.0,
) -> dict[str, Any]:
    """Learn empirical-Bayes functional-class & effect-size prior tables across loci/genes."""
    if not fits:
        raise ValueError("fits must be a non-empty list of FineMapResult or record dicts")
    records = [f.diagnostics["record"] if isinstance(f, FineMapResult) else f for f in fits]
    B_mat = np.array([g["classes"] for g in records], dtype=np.float64)
    most = len(records[0]["number"]) - 1
    M_mat = np.sum([np.array(g["mass"], dtype=np.float64).T for g in records], axis=0)
    nc, ns = M_mat.shape
    G = len(records)
    q_vec = np.array([float(np.dot(np.arange(most + 1), g["number"])) for g in records], dtype=np.float64)
    base_tbl = _flat_tables(nc, ns, most=most) if tables is None else tables
    new_tbl = _update_tables(M_mat, np.mean([g["number"] for g in records], axis=0), B_mat, q_vec, np.asarray(base_tbl["rate"], dtype=np.float64), most, features, smooth=smooth, tie=tie)
    T_min = min(len(g.get("draws", [])) for g in records)
    if T_min == 0 or float(q_vec.sum()) <= 1e-12:
        return new_tbl

    k_list, ci_list, si_list, di_list = [], [], [], []
    for a, g in enumerate(records):
        for t in range(T_min):
            b_d, s_d = g["draws"][t]
            k_list.append(len(b_d))
            ci_list.extend(b_d)
            si_list.extend(s_d)
            di_list.extend([a * T_min + t] * len(b_d))
    k_arr = np.asarray(k_list, dtype=np.int64)
    ci_arr = np.asarray(ci_list, dtype=np.int64) * ns + np.asarray(si_list, dtype=np.int64)
    di_arr = np.asarray(di_list, dtype=np.int64)

    def _unpack(tbl: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(tbl["rate"], dtype=np.float64).ravel(), np.log(np.maximum(tbl["number"], 1e-12))

    def _tot_log(r_flat: np.ndarray) -> np.ndarray:
        return np.log(np.maximum(B_mat @ np.exp(r_flat).reshape(nc, ns).sum(axis=1), 1e-300))

    r0, n0 = _unpack(base_tbl)
    L0 = _tot_log(r0)
    best_tbl = new_tbl
    for _ in range(int(steps)):
        r1, n1 = _unpack(new_tbl)
        w = (n1[k_arr] - n0[k_arr] + np.bincount(di_arr, weights=(r1 - r0)[ci_arr], minlength=G * T_min) - k_arr * np.repeat(_tot_log(r1) - L0, T_min)).reshape(G, T_min)
        w = np.exp(w - np.max(w, axis=1, keepdims=True))
        w /= np.maximum(np.sum(w, axis=1, keepdims=True), 1e-300)
        if float(np.median(1.0 / np.maximum(np.sum(w * w, axis=1), 1e-300))) / T_min < float(min_ess_frac):
            break
        best_tbl = new_tbl
        wf = w.ravel()
        new_tbl = _update_tables(
            np.bincount(ci_arr, weights=wf[di_arr], minlength=nc * ns).reshape(nc, ns),
            np.bincount(k_arr, weights=wf, minlength=most + 1) / G,
            B_mat,
            np.bincount(np.arange(G * T_min) // T_min, weights=wf * k_arr, minlength=G),
            np.asarray(new_tbl["rate"], dtype=np.float64),
            most, features, smooth=smooth, tie=tie,
        )
    return best_tbl


class _CohortDirections:
    """Pivoted Cholesky orthonormal noise-direction decomposition of a correlation/covariance matrix."""

    def __init__(self, R: np.ndarray, tol: float = 1e-10) -> None:
        from scipy.linalg import solve_triangular
        from scipy.linalg.lapack import dpstrf

        R_a = np.asarray(R, dtype=np.float64)
        C, order, rank, info = dpstrf(R_a, lower=1, tol=tol)
        if info < 0:
            raise ValueError(f"dpstrf failed with info={info}")
        C = np.tril(C)
        self.C = C
        self.order = order - 1
        self.N = int(rank)
        self._tri = solve_triangular
        self._dtrtri = dtrtri
        if self.N > 0:
            T = np.tril(dtrtri(self.C[: self.N, : self.N], lower=1)[0])
            self._T2 = T * T
            self.alone = np.maximum(self._T2.sum(axis=0), 1e-12)
            self.diag = np.maximum(np.diag(R_a)[self.order[: self.N]], 1e-12)
            self.r2 = np.clip(1.0 - 1.0 / np.maximum(self.diag * self.alone, 1.0), 0.0, 1.0)
        else:
            self._T2 = np.zeros((0, 0), dtype=np.float64)
            self.alone = np.zeros(0, dtype=np.float64)
            self.diag = np.zeros(0, dtype=np.float64)
            self.r2 = np.zeros(0, dtype=np.float64)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self._tri(self.C[: self.N, : self.N], np.asarray(x, dtype=np.float64)[self.order[: self.N]], lower=True)

    def back(self, u: np.ndarray) -> np.ndarray:
        return self._tri(self.C[: self.N, : self.N], np.asarray(u, dtype=np.float64), lower=True, trans="T")

    def squares(self) -> np.ndarray:
        return self._T2


def _flat_cohort_tables(n_classes: int = 1, n_sizes: int = 6, Kmax: int = 15) -> dict[str, Any]:
    """Zero-leakage analytic flat prior tables for multi-cohort inference."""
    return {
        "number": [1.0] * (int(Kmax) + 1),
        "rate": np.zeros((int(n_classes), int(n_sizes)), dtype=np.float64).tolist(),
    }


def _fit_cohorts_core(
    G: np.ndarray,
    z: np.ndarray,
    N: float,
    sizes: np.ndarray,
    gram: bool,
    classes: np.ndarray,
    tables: dict[str, Any],
    *,
    info: np.ndarray | None = None,
    active: np.ndarray | None = None,
    own: int | None = None,
    coverage: float = 0.95,
    least: float = 0.5,
    link: float = 0.5,
    leads: int = 24,
    burn: int = 100,
    keep: int = 200,
    most: int = 12800,
    tol: float = 0.02,
    seed: int = 1,
    backend: str = "auto",
) -> dict[str, Any]:
    """Unified C++20 / Pure-Python bridge used by apsidal._cohorts.fit_cohorts()."""
    G_a = np.asarray(G, dtype=np.float64)
    z_a = np.asarray(z, dtype=np.float64)
    p = len(z_a)
    own_i = p if own is None else int(own)
    v = np.asarray(sizes, dtype=np.float64)
    cl = np.asarray(classes, dtype=np.int64)
    rate_tab = np.asarray(tables["rate"], dtype=np.float64)
    lw = rate_tab[cl].T.copy()
    if active is not None:
        lw[:, ~np.asarray(active, dtype=bool)] = -1e300
    num_t = np.asarray(tables["number"], dtype=np.float64)
    num_t = num_t / max(float(np.sum(num_t)), 1e-300)
    lpk = np.log(np.maximum(num_t, 1e-300))
    res = _sample_core(
        G_a, z_a, float(N), lw, v, lpk, bool(gram), info,
        coverage=coverage, link=link, least=least, leads=leads,
        burn=burn, keep=keep, most=most, tol=tol,
        heat=(1.0, 0.5, 0.25, 0.125),
        seed=int(seed), backend=backend, own=own_i, sets_link=float(link),
    )
    pq = res["pq"]
    pip = np.clip(pq.sum(axis=0), 0.0, 1.0)
    sets_fmt = [
        {"variants": ix.tolist(), "weights": w.tolist(), "purity": float(pu), "held": float(h), "probability": float(h), "real": float(r)}
        for ix, w, pu, h, r in res["sets"]
        if float(pu) >= float(link) - 1e-12
    ]
    sigs_fmt = [
        {"variants": ix.tolist(), "weights": w.tolist(), "purity": float(pu), "held": float(h), "probability": float(h), "real": float(r)}
        for ix, w, pu, h, r in res["signals"]
    ]
    return {
        "pip": pip,
        "effect": res["eff"],
        "number": res["K"],
        "sets": sets_fmt,
        "signals": sigs_fmt,
        "sweeps": int(res["sweeps"]),
        "error": float(res["error"]),
        "record": {
            "classes": np.bincount(cl[:own_i], minlength=int(rate_tab.shape[0])).astype(np.float64),
            "mass": np.array(
                [pq[:, :own_i][:, cl[:own_i] == c].sum(axis=1) for c in range(int(rate_tab.shape[0]))],
                dtype=np.float64,
            ),
            "number": res["K"],
            "draws": [(cl[g].tolist(), s.tolist()) for g, s in res["draws"]],
        },
    }


def finemap_qtl_batch(
    X: np.ndarray,
    Y_list: Sequence[np.ndarray] | np.ndarray,
    *,
    covariates: np.ndarray | None = None,
    coverage: float = 0.95,
    min_purity: float = 0.5,
    tol: float = 0.02,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
    seed: int = 1,
) -> list[FineMapResult]:
    """Multi-gene cis-eQTL fine-mapping (the results do not depend on n_threads)."""
    _, be, nt = validate_runtime_args(device, backend, n_threads)
    if isinstance(Y_list, np.ndarray) and Y_list.ndim == 2:
        ys = [Y_list[:, j] for j in range(Y_list.shape[1])]
    else:
        ys = list(Y_list)
    if not ys:
        return []

    def _one(y_i: np.ndarray) -> FineMapResult:
        return finemap_qtl(
            X, y_i, covariates=covariates, coverage=coverage, min_purity=min_purity,
            tol=tol, device=device, backend=be, n_threads=1, seed=int(seed),
        )

    from ._spectral import parallel_map_loci
    return parallel_map_loci(_one, ys, nt)


_LOCUS_FIELDS = ("z", "R", "panel_n", "classes", "tables", "coverage", "min_purity", "tol", "se", "seed")


def finemap_insample_batch(
    loci: Sequence[tuple[np.ndarray, Any] | dict[str, Any]],
    *,
    coverage: float = 0.95,
    min_purity: float = 0.5,
    tol: float = 0.02,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
    seed: int = 1,
) -> list[FineMapResult]:
    """finemap_insample() for many loci (the results do not depend on n_threads).

    A locus is (z, R), (z, R, panel_n) or a dict of arguments of finemap_insample(): z, R, panel_n, classes, tables, coverage,
    min_purity, tol, seed.
    """
    from ._spectral import item_arguments, parallel_map_loci

    _, be, nt = validate_runtime_args(device, backend, n_threads)
    norm: list[dict[str, Any]] = []
    for idx_l, item in enumerate(loci):
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            d_i: dict[str, Any] = {"z": item[0], "R": item[1]}
            if len(item) >= 3:
                d_i["panel_n"] = item[2]
            norm.append(d_i)
        elif isinstance(item, dict) and "z" in item and "R" in item:
            norm.append(item_arguments(item, _LOCUS_FIELDS, f"loci[{idx_l}]"))
        else:
            raise ValueError(f"loci[{idx_l}] must be a (z, R) tuple or dict containing 'z' and 'R'")

    def _one_l(item: dict[str, Any]) -> FineMapResult:
        kw = {"coverage": coverage, "min_purity": min_purity, "tol": tol, "seed": int(seed), **item}
        return finemap_insample(**kw, device=device, backend=be, n_threads=1)

    return parallel_map_loci(_one_l, norm, nt)
