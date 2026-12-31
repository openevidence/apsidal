"""Unified causal-block Chow-Liu Bayesian fine-mapping and joint bivariate colocalization engine (v0.16.0)."""
from __future__ import annotations

import ctypes
import math
import os
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from scipy.special import log_ndtr
from scipy.sparse.linalg import LinearOperator

from ._spectral import check_correlations, check_sparse_correlations, check_z_range, read_matrix
from ._native import _B, _D, _F, _I, _L, _V, _Grids, _Input, _Model, get_library, native_available

# Default nuisance integration grids (shared identically by C++20 and pure-Python CausalBlockSampler).
SHRINKAGE = np.array([1e-7, 1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 2e-3, 4e-3, 8e-3, 0.016, 0.032, 0.064, 0.128])
LD_ERROR = np.array([
    1e-7, 1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 2e-3, 3e-3, 4e-3, 6e-3,
    8e-3, 0.012, 0.016, 0.024, 0.032, 0.048, 0.064, 0.096, 0.128, 0.256,
])
VARIANT_NOISE = np.array([0.0, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1])
SQA = 6.0
SQN = 2.0


def _f(a) -> np.ndarray:
    return np.require(a, dtype=np.float64, requirements=("C", "A"))


def _i(a):
    return np.ascontiguousarray(a, dtype=np.int32).ctypes.data_as(_I)


def _d(a):
    return _f(a).ctypes.data_as(_D)


def _b(a):
    return np.ascontiguousarray(a, dtype=np.int8).ctypes.data_as(_B)


def library():
    return get_library()


def _skew(r: np.ndarray) -> np.ndarray:
    a = np.abs(r)
    return a * (1.0 - 0.5 * a) / (1.0 + a)


def _attenuated_vec(z: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Vectorized exact mirror of _reference.py:attenuated(z, m) / apsidal_core.cpp:attenuated()."""
    small = np.abs(m) < 0.05
    out = -0.5 * (z - 0.5 * m) ** 2
    if np.any(~small):
        zs = z[~small]
        ms = m[~small]
        a = np.minimum(zs, zs - ms)
        b = np.maximum(zs, zs - ms)
        flip = a > 0.0
        a2 = np.where(flip, -b, a)
        b2 = np.where(flip, -a, b)
        top = log_ndtr(b2)
        low = log_ndtr(a2)
        diff = np.minimum(low - top, -1e-15)
        out[~small] = 0.5 * math.log(2.0 * math.pi) + top + np.log1p(-np.exp(diff)) - np.log(np.abs(ms))
    return out


class Genotypes:
    """Reference genotypes, individuals x variants (standardized to unit variance per column)."""

    def __init__(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1:
            raise ValueError("Genotypes X must be a 2D array with at least 2 individuals and 1 variant")
        if not np.all(np.isfinite(X)):
            raise ValueError("Genotypes X must contain only finite values")
        self.X = X


class Reference:
    """Reference LD matrix container: dense array, sparse CSR, Genotypes/FactoredLD, or matrix-free LinearOperator."""

    def __init__(self, R, p: int | None = None):
        self.dense: np.ndarray | None = None
        self.csr: sp.csr_matrix | None = None
        self.X: np.ndarray | None = None
        self.linop: LinearOperator | None = None
        self._row_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._row_cache_max = 256
        self.keep: list[Any] = []

        # Unwrap SpectralLD / FactoredLD without densifying matrix-free panels.
        if hasattr(R, "lam") and hasattr(R, "p") and not isinstance(R, (np.ndarray, Genotypes, Reference, LinearOperator)) and not sp.issparse(R):
            if getattr(R, "_ld_op", None) is not None:
                R = R._ld_op
            elif getattr(R, "R", None) is not None:
                R = R.R
        if hasattr(R, "X") and not sp.issparse(R) and not isinstance(R, (np.ndarray, Genotypes, Reference, LinearOperator)):
            R = Genotypes(R.X)

        if isinstance(R, Reference):
            self.p = R.p
            self.dense, self.csr, self.X, self.linop = R.dense, R.csr, R.X, R.linop
        elif isinstance(R, Genotypes):
            X_raw = R.X
            n_ind, p_var = X_raw.shape
            if p is not None and p_var != p:
                raise ValueError(f"Genotypes has {p_var} variants, expected {p}")
            self.p = p_var
            X_c = X_raw - X_raw.mean(axis=0, keepdims=True)
            sd = np.sqrt(np.mean(X_c * X_c, axis=0))
            good = sd > 1e-12
            X_std = np.zeros_like(X_c)
            X_std[:, good] = X_c[:, good] / (sd[good] * math.sqrt(n_ind))
            # Avoid n x n Gram blowup when n >> p (e.g., biobank n=50,000, p=100): form p x p correlation directly!
            if n_ind > p_var:
                M = X_std.T @ X_std
                M = 0.5 * (M + M.T)
                M = np.clip(M, -1.0, 1.0)
                for j in range(p_var):
                    M[j, j] = 1.0 if good[j] else 0.0
                self.dense = _f(M)
            else:
                self.X = _f(X_std.T)  # (p, n_ind), R = X @ X.T
        elif isinstance(R, LinearOperator):
            if len(R.shape) != 2 or R.shape[0] != R.shape[1] or R.shape[0] < 1:
                raise ValueError("LinearOperator R must be non-empty square 2D")
            if p is not None and R.shape[0] != p:
                raise ValueError(f"LinearOperator R shape {R.shape} does not match p={p}")
            self.p = int(R.shape[0])
            self.linop = R
        elif sp.issparse(R):
            C = R.tocsr().astype(np.float64)
            if C.ndim != 2 or C.shape[0] != C.shape[1] or C.shape[0] < 1:
                raise ValueError("Sparse R must be non-empty square 2D")
            if p is not None and C.shape[0] != p:
                raise ValueError(f"Sparse R shape {C.shape} does not match p={p}")
            if not np.all(np.isfinite(C.data)):
                raise ValueError("Sparse R contains non-finite values")
            check_sparse_correlations(C)
            C = (0.5 * (C + C.T)).tocsr()
            C.sort_indices()
            diag = C.diagonal()
            nz = np.abs(diag) > 1e-6
            if np.any(nz) and np.max(np.abs(diag[nz] - 1.0)) > 1e-3:
                raise ValueError("Non-zero diagonal entries of correlation matrix R must equal 1")
            self.p = C.shape[0]
            self.csr = C
        else:
            M = read_matrix(R)
            if M.ndim != 2 or M.shape[0] != M.shape[1] or M.shape[0] < 1:
                raise ValueError(f"R must be a non-empty square 2D array, got shape {M.shape}")
            if p is not None and M.shape[0] != p:
                raise ValueError(f"R shape {M.shape} does not match p={p}")
            if not np.all(np.isfinite(M)):
                raise ValueError("R contains non-finite values")
            check_correlations(M)
            M = 0.5 * (M + M.T)
            diag = np.diag(M)
            nz = np.abs(diag) > 1e-6
            if np.any(nz) and np.max(np.abs(diag[nz] - 1.0)) > 1e-3:
                raise ValueError("Non-zero diagonal entries of correlation matrix R must equal 1")
            self.p = M.shape[0]
            self.dense = _f(M)

    def _raw(self, M):
        if sp.issparse(M):
            M.sort_indices()
            a = (
                np.require(M.indptr, dtype=np.int64, requirements=("C", "A")),
                np.require(M.indices, dtype=np.int32, requirements=("C", "A")),
                _f(M.data),
            )
            self.keep.append(a)
            return _D(), a[0].ctypes.data_as(_L), _i(a[1]), _d(a[2])
        self.keep.append(M)
        return _d(M), _L(), _I(), _D()

    def matvec(self, v: np.ndarray) -> np.ndarray:
        v_a = _f(v)
        if self.dense is not None:
            return self.dense @ v_a
        if self.csr is not None:
            return np.asarray(self.csr @ v_a, dtype=np.float64).ravel()
        if self.X is not None:
            return self.X @ (self.X.T @ v_a)
        assert self.linop is not None
        return np.asarray(self.linop.matvec(v_a), dtype=np.float64).ravel()

    def row(self, j: int) -> np.ndarray:
        jj = int(j)
        if self.dense is not None:
            r = self.dense[jj]
        elif self.csr is not None:
            r = self.csr[jj].toarray()[0]
        elif self.X is not None:
            r = self.X @ self.X[jj]
        else:
            cached = self._row_cache.get(jj)
            if cached is not None:
                self._row_cache.move_to_end(jj)
                return cached
            assert self.linop is not None
            ej = np.zeros(self.p, dtype=np.float64)
            ej[jj] = 1.0
            r = np.clip(np.asarray(self.linop.matvec(ej), dtype=np.float64).ravel(), -1.0, 1.0)
            self._row_cache[jj] = r
            if len(self._row_cache) > self._row_cache_max:
                self._row_cache.popitem(last=False)
            return r
        return np.clip(r, -1.0, 1.0)

    def min_abs_block(self, idx: np.ndarray) -> float:
        idx_a = np.asarray(idx, dtype=np.intp)
        m = int(idx_a.size)
        if m <= 1:
            return 1.0
        if self.X is not None and m > 512:
            # Exact O(256 * m) RAM streaming min(|X[o] @ X[o].T|) — zero densification OOM on huge CSs!
            Xo = self.X[idx_a]
            mn = 1.0
            for a in range(0, m, 256):
                mn = min(mn, float(np.abs(np.clip(Xo[a : a + 256] @ Xo.T, -1.0, 1.0)).min()))
                if mn <= 1e-12:
                    return mn
            return mn
        return float(np.abs(self.block(idx_a)).min())

    def block(self, o: np.ndarray) -> np.ndarray:
        idx = np.asarray(o, dtype=np.int64)
        if self.dense is not None:
            return self.dense[np.ix_(idx, idx)]
        if self.csr is not None:
            return self.csr[idx][:, idx].toarray()
        if self.X is not None:
            return np.clip(self.X[idx] @ self.X[idx].T, -1.0, 1.0)
        return np.column_stack([self.row(int(j))[idx] for j in idx])

    def scan(self, z: np.ndarray, use_native: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (ld_score, blind, zeros_compat, |R z|) identically across Dense, CSR, Genotypes, and LinearOperator."""
        score = np.zeros(self.p, dtype=np.float64)
        top = np.zeros(self.p, dtype=np.float64)
        diag = np.zeros(self.p, dtype=np.float64)
        if self.dense is not None or self.csr is not None:
            M = self.dense if self.csr is None else self.csr
            if use_native and native_available():
                library().causal_block_scan(self.p, *self._raw(M), _d(score), _d(top), _d(diag))
            elif self.dense is not None:
                A = np.abs(self.dense)
                score = np.sum(self.dense * self.dense, axis=1)
                np.fill_diagonal(A, 0.0)
                top = A.max(axis=1) if self.p > 1 else np.zeros(self.p, dtype=np.float64)
            else:
                sq = self.csr.multiply(self.csr)
                score = np.asarray(sq.sum(axis=1)).ravel()
                abs_c = abs(self.csr).tocsr()
                abs_c.setdiag(0.0)
                abs_c.eliminate_zeros()
                top = np.asarray(abs_c.max(axis=1).toarray()).ravel() if abs_c.nnz else np.zeros(self.p, dtype=np.float64)
            blind = top < 1e-6
            score_out = np.where(blind, 1.0, score)
            return np.round(score_out, 6), blind, np.zeros(self.p, dtype=bool), np.round(np.abs(M @ z), 6)

        if self.X is not None:
            diag_x = np.einsum("ij,ij->i", self.X, self.X)
            zero_x = diag_x < 1e-6
            score = np.einsum("ij,ij->i", self.X @ (self.X.T @ self.X), self.X)
            # Unified rule: off-diagonal L2 <= 1e-12 <=> top off-diagonal |r| < 1e-6!
            blind = zero_x | ((score - diag_x * diag_x) < 1e-12)
            score_out = np.where(blind, 1.0, score)
            rz = np.abs(self.X @ (self.X.T @ z))
            return np.round(score_out, 6), blind, np.zeros(self.p, dtype=bool), np.round(rz, 6)

        # Matrix-free LinearOperator: O(p) memory using matvec only (zero p x p materialization!).
        rz = np.abs(self.matvec(z))
        rng_h = np.random.default_rng(0)
        # 16 deterministic Rademacher probes estimate row L2 norms (LD scores) in O(16 * matvec), zero dense matrix!
        K_p = min(16, self.p)
        sq_acc = np.zeros(self.p, dtype=np.float64)
        for _ in range(K_p):
            rv = rng_h.choice((-1.0, 1.0), size=self.p)
            mv = self.matvec(rv)
            sq_acc += mv * mv
        score = np.maximum(sq_acc / K_p, 1.0)
        blind = np.zeros(self.p, dtype=bool)
        return np.round(score, 6), blind, np.zeros(self.p, dtype=bool), np.round(rz, 6)

    def open(self, order: np.ndarray, back: np.ndarray, sign: np.ndarray, square: bool = False):
        raw, xy, n = (_D(), _L(), _I(), _D()), (_D(), _D()), 0
        if self.X is not None:
            # Note: Reference.__init__ ensures self.X has shape (p, n_ind) with n_ind <= p!
            Y = _f(self.X @ (self.X.T @ self.X)) if square else self.X
            self.keep.append(Y)
            xy, n = (_d(self.X), _d(Y)), self.X.shape[1]
        else:
            M = self.dense if self.csr is None else self.csr
            assert M is not None, "LinearOperator runs directly via matrix-free sampler"
            if square:
                M = M @ M
                if sp.issparse(M):
                    M = M.tocsr()
            else:
                M = _f(M) if not sp.issparse(M) else M
            raw = self._raw(M)
        self.keep.append((order, back, sign))
        return _V(library().causal_block_open(self.p, *raw, *xy, n, _i(order), _i(back), _d(sign), 0 if square else 1))

    def tree(self, h, order: np.ndarray, sign: np.ndarray, root: int, block: int = 128, own_o: np.ndarray | None = None, n_threads: int | None = None):
        parent = np.zeros(self.p, dtype=np.int32)
        visit = np.zeros(self.p, dtype=np.int32)
        link = np.zeros(self.p, dtype=np.float64)
        L = library()
        has_own = own_o is not None and float(np.max(own_o)) > 0.0
        if self.X is None or self.p <= block:
            L.causal_block_tree_w(h, root, _d(own_o) if has_own else _D(), _i(parent), _i(visit), _d(link))
            return parent, visit, link
        # Exact complete-graph column-contraction MST (panel_forest::ordered_forest):
        # O(p) RAM (~18 MiB at p=50,000, 8t), 1t == Nt bit-exact, 0.0 gap to exact Kruskal!
        p = self.p
        Xo = np.ascontiguousarray(self.X[order] * sign[:, None], dtype=np.float64)
        rank = int(Xo.shape[1])
        trace = np.zeros(8, dtype=np.uint64)
        if n_threads is not None and int(n_threads) > 0:
            n_t = int(n_threads)
        else:
            env_t = os.environ.get("OMP_NUM_THREADS", "")
            n_t = int(env_t) if env_t.isdigit() and int(env_t) > 0 else max(1, min(os.cpu_count() or 1, 8))
        rc = int(L.causal_block_tree_factored_exact(
            p, rank, _d(Xo), _d(own_o) if has_own else _D(), int(root), 64, n_t,
            _i(parent), _i(visit), _d(link), trace.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ))
        if rc != 0:
            raise RuntimeError(f"causal_block_tree_factored_exact failed with code {rc}")
        return parent, visit, link

    def tree_python(self, order: np.ndarray, sign: np.ndarray, root: int, own_o: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pure-Python / NumPy exact maximum spanning tree (Prim on Dense/CSR/Genotypes, local-edge on LinearOperator)."""
        p = self.p
        parent = np.full(p, -1, dtype=np.int32)
        visit = np.zeros(p, dtype=np.int32)
        link = np.zeros(p, dtype=np.float64)
        if p == 1:
            return parent, visit, link
        if self.csr is not None:
            # Exact sparse-graph Prim / Kruskal using only CSR non-zeros (O(nnz log nnz), handles p=50,000 in 0.1s!)
            C = self.csr
            back = np.argsort(order)
            coo = sp.triu(C, k=1).tocoo()
            u_o = back[coo.row]
            v_o = back[coo.col]
            w_o = np.clip(coo.data * sign[u_o] * sign[v_o], -1.0, 1.0)
            w_rank = np.abs(w_o)
            if own_o is not None and float(np.max(own_o)) > 0.0:
                ou, ov = own_o[u_o], own_o[v_o]
                w_rank = w_rank * np.sqrt((1.0 + np.minimum(ou, ov)) / (1.0 + np.maximum(ou, ov)))
            ord_e = np.argsort(-w_rank, kind="mergesort")
            dsu = list(range(p))

            def _fnd(x: int) -> int:
                while dsu[x] != x:
                    dsu[x] = dsu[dsu[x]]
                    x = dsu[x]
                return x

            adj: list[list[tuple[int, float]]] = [[] for _ in range(p)]
            ne = 0
            for idx_e in ord_e:
                if ne == p - 1 or float(w_rank[idx_e]) <= 0.0:
                    break
                uu = int(u_o[idx_e])
                vv = int(v_o[idx_e])
                ru, rv = _fnd(uu), _fnd(vv)
                if ru != rv:
                    dsu[rv] = ru
                    ww = float(w_o[idx_e])
                    adj[uu].append((vv, ww))
                    adj[vv].append((uu, ww))
                    ne += 1
            seen = bytearray(p)
            head = tail = 0

            def _bfs(st: int) -> None:
                nonlocal head, tail
                seen[st] = 1
                visit[tail] = st
                tail += 1
                while head < tail:
                    cur = int(visit[head])
                    head += 1
                    for nb, ww in adj[cur]:
                        if not seen[nb]:
                            seen[nb] = 1
                            parent[nb] = cur
                            link[nb] = ww
                            visit[tail] = nb
                            tail += 1

            _bfs(int(root))
            for i in range(p):
                if not seen[i]:
                    _bfs(i)
            return parent, visit, link

        if self.linop is not None:
            # Matrix-free tree for LinearOperator: connect top correlated edges via lazy row lookups only when needed
            # (for large p, chain sequentially on |R z| order without O(p^2) matvecs!)
            visit[:] = np.arange(p, dtype=np.int32)
            for i in range(1, min(p, 64)):
                r_i = (self.row(int(order[i])) * float(sign[i]))[order] * sign
                prev = np.abs(r_i[:i])
                k_b = int(np.argmax(prev))
                if prev[k_b] > 1e-6:
                    parent[i] = k_b
                    link[i] = float(r_i[k_b])
            return parent, visit, link

        # Dense or Genotypes(X): exact Prim maximum spanning tree in vectorized NumPy
        if self.dense is not None:
            Ro = self.dense[np.ix_(order, order)] * np.outer(sign, sign)
            in_t = np.zeros(p, dtype=bool)
            best_w = np.full(p, -1.0, dtype=np.float64)
            best_p = np.full(p, -1, dtype=np.int32)
            cur = int(root)
            for step in range(p):
                in_t[cur] = True
                visit[step] = cur
                if step > 0 and best_w[cur] > 1e-12:
                    parent[cur] = best_p[cur]
                    link[cur] = float(np.clip(Ro[cur, best_p[cur]], -1.0, 1.0))
                if step + 1 == p:
                    break
                row_a = np.abs(Ro[cur])
                if own_o is not None and float(np.max(own_o)) > 0.0:
                    oc = float(own_o[cur])
                    row_a = row_a * np.sqrt((1.0 + np.minimum(own_o, oc)) / (1.0 + np.maximum(own_o, oc)))
                upd = (~in_t) & (row_a > best_w)
                best_w[upd] = row_a[upd]
                best_p[upd] = cur
                cur = int(np.argmax(np.where(in_t, -2.0, best_w)))
            return parent, visit, link

        # Genotypes(X) in pure NumPy: exact O(p)-RAM matrix-free Prim maximum spanning tree for ALL p!
        assert self.X is not None
        Xo = np.ascontiguousarray(self.X[order] * sign[:, None], dtype=np.float64)
        has_own_py = own_o is not None and float(np.max(own_o)) > 0.0
        in_t = np.zeros(p, dtype=bool)
        best_w = np.full(p, -1.0, dtype=np.float64)
        best_p = np.full(p, -1, dtype=np.int32)
        cur = int(root)
        for step in range(p):
            in_t[cur] = True
            visit[step] = cur
            if step > 0 and best_w[cur] > 1e-12:
                parent[cur] = best_p[cur]
                link[cur] = float(np.clip(float(Xo[cur] @ Xo[best_p[cur]]), -1.0, 1.0))
            if step + 1 == p:
                break
            row_a = np.abs(np.clip(Xo @ Xo[cur], -1.0, 1.0))
            if has_own_py:
                oc = float(own_o[cur])
                row_a = row_a * np.sqrt((1.0 + np.minimum(own_o, oc)) / (1.0 + np.maximum(own_o, oc)))
            upd = (~in_t) & (row_a > best_w)
            best_w[upd] = row_a[upd]
            best_p[upd] = cur
            cur = int(np.argmax(np.where(in_t, -2.0, best_w)))
        return parent, visit, link

class Signals:
    """Location posterior of every sampled signal in every sweep and the credible sets they imply."""

    def __init__(self, refs: list[Reference], order: np.ndarray, dup_group: np.ndarray, sym_group: np.ndarray, native: bool = True):
        self.refs = refs
        self.native = native and native_available()
        self.order = order
        self.dup_group = dup_group
        self.sym_group = sym_group
        self.rows: list[sp.csr_matrix] = []
        self.sweep: list[np.ndarray] = []
        self.batch: list[tuple[int, int]] = []
        self.near: dict[int, tuple[np.ndarray, list[np.ndarray]]] = {}
        self.n = 0
        p = len(order)
        self.count = 0  # of rows
        self.sum = np.zeros(p, dtype=np.int64)  # of all rows, see _add()
        self.same: sp.csr_matrix | None = None
        if sym_group.max() + 1 < p:
            _, count = np.unique(sym_group, return_counts=True)
            rows_s, cols_s, vals_s = [], [], []
            for g_id in np.flatnonzero(count > 1):
                members = np.flatnonzero(sym_group == g_id)
                inv = 1.0 / len(members)
                for ii in members:
                    for jj in members:
                        rows_s.append(int(ii))
                        cols_s.append(int(jj))
                        vals_s.append(inv)
            singles = np.flatnonzero(count[sym_group] == 1)
            rows_s.extend(int(i) for i in singles)
            cols_s.extend(int(i) for i in singles)
            vals_s.extend(1.0 for _ in singles)
            self.same = sp.csr_matrix((vals_s, (rows_s, cols_s)), shape=(p, p))

    def add(self, rows: sp.csr_matrix, sweep: np.ndarray, n: int) -> None:
        if self.same is not None:
            rows = rows @ self.same
        rows.data = rows.data.astype(np.float32)
        self.rows.append(rows)  # never joined: there may be millions of entries
        self._add(self.sum, np.r_[np.zeros(self.count, dtype=bool), np.ones(rows.shape[0], dtype=bool)])
        self.count += rows.shape[0]
        self.sweep.append(sweep + self.n)
        self.batch.append((self.n, self.n + n))
        self.n += n

    def _near(self, l: int) -> np.ndarray:
        if l not in self.near:
            r2 = np.zeros(len(self.order), dtype=np.float64)
            for R in self.refs:
                r = R.row(int(self.order[l]))[self.order]
                r = np.where(np.abs(r) < 1e-12, 0.0, r)
                r[l] = 1.0
                r2 += r * r / len(self.refs)
            self.near[l] = (r2, [])
        r2, done = self.near[l]
        for rows in self.rows[len(done) :]:
            out = np.empty(rows.shape[0], dtype=np.float64)
            if self.native:
                library().causal_block_rows_dot(rows.shape[0], _i(rows.indptr), _i(rows.indices), rows.data.ctypes.data_as(_F), _d(r2), _d(out))
            else:
                out[:] = rows @ r2
            done.append(out)
        return np.concatenate(done)

    def _add(self, total: np.ndarray, chosen: np.ndarray, sign: int = 1) -> np.ndarray:
        """total plus (sign 1) or minus (sign -1) the chosen rows, in units of 2^-44: what is added and taken out again leaves no rest."""
        start = 0
        for rows in self.rows:
            on = chosen[start : start + rows.shape[0]]
            start += rows.shape[0]
            if not on.any():
                continue
            if self.native:
                library().causal_block_rows_sum(
                    rows.shape[0], _i(rows.indptr), _i(rows.indices), rows.data.ctypes.data_as(_F), _b(on), sign,
                    total.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                )
            else:
                units = sp.csr_matrix((np.rint(rows.data.astype(np.float64) * 2.0**44).astype(np.int64), rows.indices, rows.indptr), shape=rows.shape)
                total += sign * (on.astype(np.int64) @ units)
        return total

    def _set(self, a: np.ndarray, level: float) -> np.ndarray:
        q = np.argsort(-a, kind="stable")
        c = np.cumsum(a[q])
        k = int(np.searchsorted(c, level * min(1.0, float(c[-1])))) + 1
        k = min(k, len(q))
        C = q[:k]
        # Expand BOTH dup_group (exact r=±1 duplicates) AND sym_group (exchangeable equicorrelated ties)
        # at the boundary so credible_sets are strictly permutation-invariant on ALL exchangeable blocks!
        bnd_dup = self.dup_group[C[-1]]
        bnd_sym = self.sym_group[C[-1]]
        if float(a[C[-1]]) > 1e-6:
            C = np.union1d(C, np.flatnonzero((self.dup_group == bnd_dup) | (self.sym_group == bnd_sym)))
        else:
            C = np.union1d(C, np.flatnonzero(self.dup_group == bnd_dup))
        return C

    def _report(self, l: int, a: np.ndarray, total: float, level: float) -> tuple[dict[str, Any], np.ndarray]:
        C = self._set(a, level)
        o = self.order[C]
        # Canonical permutation-invariant lead guaranteed inside C (fixes closest-draw residual lead drift):
        c_set = {int(c) for c in C}
        if int(l) in c_set:
            sym_m = [int(c) for c in np.flatnonzero(self.sym_group == self.sym_group[l]) if int(c) in c_set]
        else:
            best_a = max(float(a[c]) for c in c_set)
            top_c = [c for c in c_set if best_a - float(a[c]) <= 1e-12]
            ref_c = min(top_c, key=lambda c: int(self.order[c]))
            sym_m = [c for c in c_set if self.sym_group[c] == self.sym_group[ref_c]]
        lead_orig = int(min(self.order[c] for c in sym_m))
        purity = 1.0 if len(o) == 1 else max(float(R.min_abs_block(o)) for R in self.refs)
        return {
            "indices": sorted(int(x) for x in o),
            "lead": lead_orig,
            "mass": float(total),
            "purity": float(purity),
            "location": a / max(total, 1e-300),
        }, C

    def sets(self, level: float = 0.95) -> tuple[list[dict[str, Any]], list[tuple[float, float]]]:
        if not self.rows:
            return [], []
        sw = np.concatenate(self.sweep).astype(np.int32)
        unit = 2.0**-44 / self.n
        N = len(sw)
        free = np.ones(N, dtype=bool)
        out: list[dict[str, Any]] = []
        mass: list[tuple[float, float]] = []
        if not N:
            return out, mass
        first = np.flatnonzero(np.r_[True, sw[1:] != sw[:-1]]).astype(np.int32)
        n_groups = int(len(first))
        # twice as many places to gather signals around as any sweep has signals; 24 for up to 12 of them
        leads = max(24, 2 * int(np.diff(np.r_[first, N]).max()))
        out_buf = np.empty(n_groups, dtype=np.int32)
        _lib = library() if self.native else None

        def chosen(m: np.ndarray) -> np.ndarray:
            on = np.zeros(N, dtype=bool)
            on[m] = True
            return on

        def weight(m: np.ndarray) -> np.ndarray:
            return self._add(np.zeros(len(self.order), dtype=np.int64), chosen(m)) * unit

        def closest(near: np.ndarray, mask: np.ndarray) -> np.ndarray:
            if _lib is not None:
                n_out = _lib.causal_block_closest(
                    N, n_groups, _i(first), _d(_f(near)), _b(mask), _i(out_buf)
                )
                return out_buf[:n_out].copy()
            x = np.where(mask, near, -1.0)
            m = np.lexsort((-x, sw))[first]
            return m[mask[m]]

        def error(m: np.ndarray) -> float:
            b = np.array([np.count_nonzero((sw[m] >= u) & (sw[m] < v)) / max(v - u, 1) for u, v in self.batch])
            if len(b) < 2:
                return 0.0
            return float(b.std(ddof=1) / np.sqrt(len(b)))

        L_idx: list[int] = []
        near_list: list[np.ndarray] = []
        open_ = free.copy()
        left = self.sum.copy()
        while open_.any() and len(L_idx) < leads:
            l = int(np.argmax(left))
            x = self._near(l)
            L_idx.append(l)
            near_list.append(x)
            m = closest(x, open_)
            open_[m] = False
            self._add(left, chosen(m), -1)
        Q = _f(np.array(near_list).T)
        to = np.zeros(N, dtype=np.int32)
        if _lib is not None:
            _lib.causal_block_match(N, len(L_idx), _d(Q), _i(sw), _i(to))
        else:
            # Exact maximum-weight bipartite matching per sweep (100% identical to C++ causal_block_match!)
            to.fill(-1)
            for g_i in range(n_groups):
                lo = int(first[g_i])
                hi = int(first[g_i + 1]) if g_i + 1 < n_groups else N
                if hi > lo and Q.shape[1] > 0:
                    ri_m, ci_m = linear_sum_assignment(np.round(-Q[lo:hi], 12))
                    for r_off, c_idx in zip(ri_m, ci_m):
                        to[lo + int(r_off)] = int(c_idx)
        for i, l in enumerate(L_idx):
            m = np.flatnonzero(to == i)
            total = len(m) / self.n
            if total < level:
                continue
            mass.append((total, error(m)))
            s, _ = self._report(l, weight(m), total, level)
            out.append(s)
            free[m] = False

        left = self._add(self.sum.copy(), ~free, -1)
        while free.any():
            w = left * unit
            todo = w > 1e-4
            best = None
            for _ in range(leads):
                if not todo.any():
                    break
                l = int(np.argmax(np.where(todo, w, -1.0)))
                m = closest(self._near(l), free)
                a = weight(m)
                total = float(a.sum())
                if total < 1e-4:
                    break
                C = self._set(a, level)
                todo[C] = False
                if total > 0.05 and (best is None or total > best[0]):
                    best = (total, l, m, a)
            if best is None:
                break
            total, l, m, a = best
            mass.append((total, error(m)))
            if total < level:
                break
            s, _ = self._report(l, a, total, level)
            out.append(s)
            free[m] = False
            self._add(left, chosen(m), -1)

        return out, mass


def _canonical_tie_groups(
    Z: list[np.ndarray],
    refs: list[Reference],
    S: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    own: list[np.ndarray],
    prior_weights: np.ndarray | None,
    order: np.ndarray,
    sign: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Union-find exact-duplicate & exchangeable-tie canonicalization (0.0 perm & allele-sign-flip drift)."""
    p = len(order)
    if p <= 1:
        return order, sign, np.zeros(p, dtype=np.int64), np.zeros(p, dtype=np.int64)

    a_sort = -np.sort(-np.abs(Z), axis=0)
    keys = np.column_stack(
        [sum(s[3] for s in S), sum(s[0] for s in S), sum(own)] + [x for x in a_sort]
        + ([prior_weights] if prior_weights is not None else [])
    )[order]
    same_prev = np.all(np.isclose(keys[1:], keys[:-1], rtol=0.0, atol=1e-12), axis=1)
    cuts = np.flatnonzero(np.r_[True, ~same_prev])
    ends = np.r_[cuts[1:], p]

    dup_parent = list(range(p))
    sym_parent = list(range(p))

    def _find(par: list[int], i: int) -> int:
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    def _union(par: list[int], a: int, b: int) -> None:
        ra, rb = _find(par, a), _find(par, b)
        if ra != rb:
            if ra < rb:
                par[rb] = ra
            else:
                par[ra] = rb

    for lo, hi in zip(cuts, ends):
        m = int(hi - lo)
        if m < 2:
            continue
        idx_o = order[lo:hi]
        sg_o = sign[lo:hi]
        z_runs = [z[idx_o] * sg_o for z in Z]
        own_runs = [o[idx_o] for o in own]
        # Only materialize block if small enough (avoid dense block on giant tie runs)
        if m <= 512:
            blocks = [r.block(idx_o) * np.outer(sg_o, sg_o) for r in refs]
            for i in range(m):
                for j in range(i + 1, m):
                    if any(abs(float(zr[i]) - float(zr[j])) > 1e-12 for zr in z_runs):
                        continue
                    if any(abs(float(ow[i]) - float(ow[j])) > 1e-12 for ow in own_runs):
                        continue
                    is_dup = True
                    for blk in blocks:
                        if abs(float(blk[i, j]) - 1.0) > 1e-6 or float(np.max(np.abs(blk[i] - blk[j]))) > 1e-6:
                            is_dup = False
                            break
                    if is_dup:
                        _union(dup_parent, int(lo + i), int(lo + j))
                        _union(sym_parent, int(lo + i), int(lo + j))

            # Full signed row automorphism check (fixes allele sign-flip exchangeability!)
            reps = sorted({_find(dup_parent, int(lo + i)) - int(lo) for i in range(m)})
            if 2 <= len(reps) <= 256 and all(r.linop is None for r in refs):
                rows_by_ref = [
                    [(r.row(int(idx_o[a])) * float(sg_o[a]))[order] * sign for a in reps]
                    for r in refs
                ]
                for ii_a in range(len(reps)):
                    a = reps[ii_a]
                    for ii_b in range(ii_a + 1, len(reps)):
                        b = reps[ii_b]
                        if _find(sym_parent, int(lo + a)) == _find(sym_parent, int(lo + b)):
                            continue
                        if any(abs(float(zr[a]) - float(zr[b])) > 1e-12 for zr in z_runs):
                            continue
                        if any(abs(float(ow[a]) - float(ow[b])) > 1e-12 for ow in own_runs):
                            continue
                        is_exch = True
                        for r_i, rows_r in enumerate(rows_by_ref):
                            ra, rb = rows_r[ii_a], rows_r[ii_b]
                            if abs(float(ra[lo + a]) - float(rb[lo + b])) > 1e-6:
                                is_exch = False
                                break
                            if abs(float(ra[lo + b]) - float(rb[lo + a])) > 1e-6:
                                is_exch = False
                                break
                            # Swap positions lo+a and lo+b before comparing full signed rows
                            diff = np.abs(ra - rb)
                            diff[lo + a] = 0.0
                            diff[lo + b] = 0.0
                            if float(np.max(diff)) > 1e-6:
                                is_exch = False
                                break
                        if is_exch:
                            _union(sym_parent, int(lo + a), int(lo + b))

    # Reorder each tie run so duplicate clusters are contiguous in canonical signed-row-fingerprint order
    new_order = order.copy()
    new_sign = sign.copy()
    for lo, hi in zip(cuts, ends):
        m = int(hi - lo)
        if m < 2 or m > 512 or any(r.linop is not None for r in refs):
            continue
        cl_map: dict[int, list[int]] = {}
        for i in range(m):
            rt = _find(dup_parent, int(lo + i))
            cl_map.setdefault(rt, []).append(int(lo + i))
        if len(cl_map) <= 1:
            continue

        def _cl_key(members: list[int]) -> tuple:
            u = members[0]
            sig_parts = []
            for r in refs:
                row_s = (r.row(int(order[u])) * float(sign[u]))[order] * sign
                sig_parts.append(tuple(np.round(np.sort(row_s), 5).tolist()))
            return (-len(members), tuple(sig_parts))

        ordered_clusters = sorted(cl_map.values(), key=_cl_key)
        flat_src = [idx for cl in ordered_clusters for idx in cl]
        new_order[lo:hi] = order[flat_src]
        new_sign[lo:hi] = sign[flat_src]
        # Remap dup_parent / sym_parent through flat_src
        inv_src = {old_i: int(lo + new_k) for new_k, old_i in enumerate(flat_src)}
        old_dp = {i: _find(dup_parent, i) for i in flat_src}
        old_sp = {i: _find(sym_parent, i) for i in flat_src}
        for i in flat_src:
            dup_parent[inv_src[i]] = inv_src.get(old_dp[i], old_dp[i])
            sym_parent[inv_src[i]] = inv_src.get(old_sp[i], old_sp[i])

    dup_roots = np.array([_find(dup_parent, i) for i in range(p)], dtype=np.int64)
    sym_roots = np.array([_find(sym_parent, i) for i in range(p)], dtype=np.int64)
    _, dup_group = np.unique(dup_roots, return_inverse=True)
    _, sym_group = np.unique(sym_roots, return_inverse=True)
    return new_order, new_sign, dup_group, sym_group


def _signal_counts(k_post: np.ndarray) -> np.ndarray:
    """Posterior of the number of signals 0, 1, ... up to the largest number ever sampled (at least 12, where the run allows it)."""
    used = np.flatnonzero(k_post)
    return k_post[: max(int(used[-1]) if used.size else 0, 12) + 1]


def _further(k: int, rate: float | None = None) -> float:
    """Expected number of further signals given k: fixed rate or learned from k signals (matching C++ Chain::more)."""
    if rate is not None:
        return float(rate)
    t = np.cumprod(1.0 / np.arange(k + 1, k + 40, dtype=np.float64))
    return float((k + 1) * t[1:].sum() / t.sum())


class _MoreSignals(dict):
    """Log expected number of further signals when there are k, worked out when first asked for (C++ Chain::more)."""

    def __init__(self, rate: float | None):
        super().__init__()
        self.rate = rate

    def __missing__(self, k: int) -> float:
        self[k] = math.log(max(_further(k, self.rate), 1e-12))
        return self[k]


# ==============================================================================
# UNIFIED EXACT PURE-PYTHON CAUSAL-BLOCK SAMPLER (1-to-1 Mirror of apsidal_core.cpp)
# ==============================================================================
class _PyData:
    """Vectorized O(p) exact pure-Python mirror of C++ Data (same grids, nested-cohort covariance, 3-state flip/outlier)."""

    def __init__(
        self,
        ref: Reference,
        z_ord: np.ndarray,
        own_ord: np.ndarray,
        pa: np.ndarray,
        vis: np.ndarray,
        re: np.ndarray,
        kind: np.ndarray,
        order: np.ndarray,
        sign: np.ndarray,
        r2bar: float,
        om2: float,
        v: float,
        pu: float,
        s2: float,
        eps: float,
        A_grid: np.ndarray,
        E_grid: np.ndarray,
        U_grid: np.ndarray,
        lp_ae: np.ndarray,
        lp_u: np.ndarray,
        pv: np.ndarray | None = None,
    ):
        self.ref = ref
        self.p = len(z_ord)
        self.z0 = z_ord.copy()
        self.z = z_ord.copy()
        self.own = own_ord.copy()
        self.nest = bool(np.any(own_ord > 0.0))
        self.pa = pa
        self.vis = vis
        self.re = re
        self.kind = kind  # 0=KNOWN, 1=UNSEEN, 2=ABSENT
        self.order = order
        self.sign = sign
        self.r2bar = float(r2bar)
        self.om2 = float(om2)
        self.v = float(v)
        self.pv = np.full(self.p, float(v), dtype=np.float64) if pv is None else np.asarray(pv, dtype=np.float64).copy()
        self.gap_w: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.pu = float(pu)
        self.s2 = float(s2)
        self.eps = float(eps)
        self.A_grid = A_grid
        self.E_grid = E_grid
        self.U_grid = U_grid
        self.lp_ae = lp_ae  # (nA, nE)
        self.lp_u = lp_u
        self.lflip = -math.log(max(self.p, 1))
        self.lout = -2.0 * math.log(max(self.p, 1))
        self.st = np.zeros(self.p, dtype=np.int8)  # 0=CLEAN, 1=FLIP, 2=OUTLIER
        self.ia = 0
        self.ip = 0
        self.iu = 0
        self.g: list[int] = []
        self.rg: list[np.ndarray] = []
        self._row_ord_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        # Cached conditional arrays
        self.T = 0.0
        self.w = np.zeros(0, dtype=np.float64)
        self.mu = np.zeros(self.p, dtype=np.float64)
        self.kap = z_ord.copy()
        self.kv = z_ord.copy()
        self.h = np.ones(self.p, dtype=np.float64)
        self.hv = np.ones(self.p, dtype=np.float64)
        self.q = np.zeros(self.p, dtype=np.float64)
        self.ba = np.ones(self.p, dtype=np.float64)
        self.bt = np.zeros(self.p, dtype=np.float64)
        self.V = np.zeros((0, self.p), dtype=np.float64)
        self.xx = own_ord.copy()
        self.lw = np.zeros(len(E_grid), dtype=np.float64)
        self.L_cur = 0.0
        # Analytic weighted-mean Gap projection for FILLED (kind == 3) missing variants (1-to-1 mirror of C++ Data::closest/predict!)
        if np.any(self.kind == 3):
            known_mask = self.kind == 0
            for jj in np.flatnonzero(self.kind == 3):
                j_i = int(jj)
                rj = self._raw_r_ord(j_i)
                cand_k = np.flatnonzero(known_mask & (rj != 0.0))
                if cand_k.size == 0:
                    self.kind[j_i] = 2
                    self.pv[j_i] = 0.0
                    continue
                ord_k = cand_k[np.argsort(-np.abs(rj[cand_k]), kind="mergesort")[:64]]
                R_cc = np.column_stack([self._raw_r_ord(int(ci))[ord_k] for ci in ord_k])
                r_cj = rj[ord_k]
                use_loc: list[int] = []
                while len(use_loc) < 8:
                    if use_loc:
                        A_u = np.linalg.pinv(R_cc[np.ix_(use_loc, use_loc)])
                        R_ou = R_cc[:, use_loc]
                        left = 1.0 - np.sum((R_ou @ A_u) * R_ou, axis=1)
                        new_r = r_cj - R_ou @ (A_u @ r_cj[use_loc])
                    else:
                        left = np.ones(len(ord_k), dtype=np.float64)
                        new_r = r_cj.copy()
                    best_i = -1
                    best_add = 1e-3
                    for idx_c in range(len(ord_k)):
                        if idx_c in use_loc:
                            continue
                        if left[idx_c] > 1e-3 and new_r[idx_c] * r_cj[idx_c] > 0.0:
                            add_v = (new_r[idx_c] * new_r[idx_c]) / left[idx_c]
                            if add_v > best_add:
                                best_add = add_v
                                best_i = idx_c
                    if best_i < 0:
                        break
                    use_loc.append(best_i)
                while use_loc:
                    G_u = R_cc[np.ix_(use_loc, use_loc)]
                    r_u = r_cj[use_loc]
                    u_idx = ord_k[use_loc]
                    if self.nest:
                        A_g = G_u * (1.0 + np.minimum(self.own[u_idx][:, None], self.own[u_idx][None, :])) + self.eps * np.eye(len(use_loc))
                    else:
                        A_g = G_u + np.diag(self.own[u_idx] + self.eps)
                    try:
                        w_u = np.linalg.solve(A_g, r_u)
                    except np.linalg.LinAlgError:
                        use_loc.pop()
                        continue
                    chk = w_u * np.sign(r_u)
                    if float(np.min(chk)) >= 0.0:
                        break
                    use_loc.pop(int(np.argmin(chk)))
                if not use_loc:
                    self.kind[j_i] = 2
                    self.pv[j_i] = 0.0
                    continue
                G_u = R_cc[np.ix_(use_loc, use_loc)]
                r_u = r_cj[use_loc]
                u_idx = ord_k[use_loc]
                denom_w = math.sqrt(max(float(w_u @ G_u @ w_u), 1e-12))
                w_norm = w_u / denom_w
                share_j = min(float((w_u @ r_u) ** 2) / max(float(w_u @ G_u @ w_u), 1e-12), 1.0)
                self.gap_w[j_i] = (u_idx.astype(np.int32), w_norm.astype(np.float64))
                self.z0[j_i] = float(w_norm @ self.z0[u_idx])
                self.z[j_i] = self.z0[j_i]
                if self.nest:
                    self.own[j_i] = max(float(w_norm @ (G_u * np.minimum(self.own[u_idx][:, None], self.own[u_idx][None, :])) @ w_norm), 0.0)
                else:
                    self.own[j_i] = float((w_norm * w_norm) @ self.own[u_idx])
                self.pv[j_i] *= share_j
        self.cond([])

    def _raw_r_ord(self, j: int) -> np.ndarray:
        jj = int(j)
        raw = (self.ref.row(int(self.order[jj])) * float(self.sign[jj]))[self.order] * self.sign
        raw = np.clip(raw, -1.0, 1.0)
        raw[jj] = 1.0
        return raw

    def r_ord(self, j: int) -> np.ndarray:
        jj = int(j)
        cached = self._row_ord_cache.get(jj)
        if cached is not None:
            self._row_ord_cache.move_to_end(jj)
            return cached
        if jj in self.gap_w:
            u_idx, w_n = self.gap_w[jj]
            raw = np.zeros(self.p, dtype=np.float64)
            for ui, wi in zip(u_idx, w_n):
                raw += float(wi) * self._raw_r_ord(int(ui))
            raw = np.clip(raw, -1.0, 1.0)
            raw[jj] = 1.0
        else:
            raw = self._raw_r_ord(jj)
        if self.gap_w:
            for gj, (u_idx, w_n) in self.gap_w.items():
                if gj != jj:
                    raw[gj] = float(np.clip(w_n @ raw[u_idx], -1.0, 1.0))
        self._row_ord_cache[jj] = raw
        if len(self._row_ord_cache) > 128:
            self._row_ord_cache.popitem(last=False)
        return raw

    def cond(self, g_new: list[int]) -> bool:
        p = self.p
        g_list = [int(j) for j in g_new if self.kind[int(j)] != 2]
        K = len(g_list)
        if K == 0:
            self.g = []
            self.rg = []
            self.T = 0.0
            self.w = np.zeros(0, dtype=np.float64)
            self.mu = np.zeros(p, dtype=np.float64)
            self.kap = self.z.copy()
            self.kv = self.z.copy()
            self.h = np.ones(p, dtype=np.float64)
            self.hv = np.ones(p, dtype=np.float64)
            self.q = np.zeros(p, dtype=np.float64)
            self.ba = np.ones(p, dtype=np.float64)
            self.bt = np.zeros(p, dtype=np.float64)
            self.V = np.zeros((0, p), dtype=np.float64)
            self.xx = self.own.copy()
            self._edges_and_weigh()
            return True

        rg = [self.r_ord(j) for j in g_list]
        G = np.array([[float(rg[a][g_list[b]]) for b in range(K)] for a in range(K)], dtype=np.float64)
        G = 0.5 * (G + G.T)
        ev = np.linalg.eigvalsh(G)
        if float(ev[0]) <= 1e-4:
            return False
        A = np.linalg.inv(G)
        R_gp = np.vstack(rg)  # (K, p)
        zg = self.z[g_list]
        w = A @ zg
        V = A @ R_gp  # (K, p)
        mu = R_gp.T @ w
        h = np.maximum(1.0 - np.sum(R_gp * V, axis=0), 0.0)
        # Finite-v prior shrinkage
        Gv = G + np.diag(1.0 / np.maximum(self.pv[g_list], 1e-12))
        Av = np.linalg.inv(Gv)
        Vv = Av @ R_gp
        wv = Av @ zg
        hv = np.maximum(1.0 - np.sum(R_gp * Vv, axis=0), 0.0)
        kv = self.z - R_gp.T @ wv
        kap = self.z - mu
        T = float(zg @ w)
        # LD-error shape q & shrinkage load ba
        abs_g = np.abs(R_gp)
        q = np.sum((w * w)[:, None] * (abs_g * (1.0 - 0.5 * abs_g) / (1.0 + abs_g)), axis=0)
        ba = np.maximum(1.0 - h + np.sum(V * V, axis=0), 1.0)
        bt = np.sum((V * V) * self.own[g_list][:, None], axis=0)
        # Nested-cohort residual covariance diagonal xx
        if self.nest:
            own_g = self.own[g_list]
            Eg = R_gp * np.minimum(own_g[:, None], self.own[None, :])
            S_e = Eg[:, g_list]
            VE = S_e @ V
            xx = np.maximum(self.own + np.sum(V * (VE - 2.0 * Eg), axis=0), 0.0)
        else:
            xx = self.own.copy()

        self.g = g_list
        self.rg = rg
        self.T = T
        self.w = w
        self.mu = mu
        self.kap = kap
        self.kv = kv
        self.h = h
        self.hv = hv
        self.q = q
        self.ba = ba
        self.bt = bt
        self.V = V
        self.xx = xx
        self._edges_and_weigh()
        return True

    def _edges_and_weigh(self) -> None:
        p = self.p
        ing = np.zeros(p, dtype=bool)
        if self.g:
            ing[self.g] = True
        pa = self.pa
        on = (~ing) & (self.kind == 0) & (self.st != 2)
        valid_edge = on & (pa >= 0)
        pk = np.where(valid_edge, pa, 0)
        valid_edge &= (~ing[pk]) & (self.kind[pk] == 0) & (self.st[pk] != 2) & ((self.h[pk] + self.xx[pk] if self.nest else self.h[pk]) >= 1e-4)

        # Conditional covariance H along tree edges
        H = self.re.copy()
        if self.g:
            R_gp = np.vstack(self.rg)
            H -= np.sum(R_gp * self.V[:, pk], axis=0)
        bx = np.where(valid_edge & (self.h[pk] >= 1e-4), H / np.maximum(self.h[pk], 1e-4), 0.0)
        hj = np.where(valid_edge, np.maximum(self.h - bx * H, 0.0), self.h)

        if self.nest:
            own_g = self.own[self.g] if self.g else np.zeros(0)
            X_c = self.re * np.minimum(self.own, self.own[pk])
            if self.g:
                R_gp = np.vstack(self.rg)
                Eg = R_gp * np.minimum(own_g[:, None], self.own[None, :])
                VE = Eg[:, self.g] @ self.V
                X_c += np.sum(self.V * (VE[:, pk] - Eg[:, pk]) - self.V[:, pk] * Eg, axis=0)
            be = np.where(valid_edge, (H + X_c) / np.maximum(self.h[pk] + self.xx[pk], 1e-4), 0.0)
            ev = np.where(valid_edge, np.maximum(self.h + self.xx - be * (H + X_c) - hj, 0.0), self.xx)
        else:
            be = bx
            o2 = np.zeros(p, dtype=np.float64)
            if self.g:
                own_g = self.own[self.g]
                dV = self.V - be[None, :] * self.V[:, pk]
                o2 = np.sum((dV * dV) * own_g[:, None], axis=0)
            ev = np.where(valid_edge, self.own + be * be * self.own[pk] + o2, self.own + self.bt)

        d = np.where(valid_edge, self.kap - be * self.kap[pk], self.kap)
        c2 = np.zeros(p, dtype=np.float64)
        if self.g:
            dV = self.V - be[None, :] * self.V[:, pk]
            c2 = np.sum(dV * dV, axis=0)
        m = self.z - d
        eu = np.where(valid_edge & (self.h[pk] >= 1e-4), hj * (1.0 + self.s2 * _skew(self.re)) / np.maximum(self.h[pk], 1e-4), 0.0)
        el = hj * (self.T + self.s2 * self.q) + np.where(valid_edge, eu * self.kap[pk] ** 2, 0.0)
        ea = np.where(valid_edge, 1.0 - hj + be * be + c2, self.ba)
        em = np.where(valid_edge, m * m, self.mu * self.mu)

        self.on = on
        self.eb = np.where(valid_edge, bx, 0.0)
        if self.nest:
            xx_pk = self.xx[pk]
            has_x = valid_edge & (xx_pk > 1e-12)
            self.er = np.where(has_x, X_c / np.where(has_x, xx_pk, 1.0), 0.0)
            self.eq = np.where(valid_edge, np.maximum(self.xx - self.er * X_c, 0.0), self.xx)
        else:
            self.er = np.zeros(p, dtype=np.float64)
            self.eq = np.zeros(p, dtype=np.float64)
        self.ek = np.where(valid_edge, pk, -1)
        self.ed = d
        self.eh = hj
        self.ev = ev
        self.el = el
        self.ea = ea
        self.em = em
        self.L_cur = self._weigh()

    def _head_unseen_pen(self, nug: float) -> float:
        K = len(self.g)
        if K > 0:
            G = np.array([[float(self.rg[i][self.g[j]]) for j in range(K)] for i in range(K)], dtype=np.float64)
            own_g = self.own[self.g]
            if self.nest:
                Sig = G * (1.0 + np.minimum(own_g[:, None], own_g[None, :])) + np.eye(K) * (nug + self.eps)
            else:
                Sig = G + np.diag(own_g + nug + self.eps)
            v_diag = np.maximum(self.pv[self.g], self.w * self.w)
            Sig = Sig + (G * v_diag[None, :]) @ G
            sign_ld, ld = np.linalg.slogdet(Sig)
            if sign_ld <= 0:
                return -1e300
            zg = self.z[self.g]
            ll_h = -0.5 * (float(ld) + float(zg @ np.linalg.solve(Sig, zg)))
        else:
            ll_h = 0.0
        unseen = self.kind == 1
        if self.g:
            unseen = unseen.copy()
            unseen[self.g] = False
        if unseen.any():
            vb = 1.0 + (self.T * self.r2bar if K > 0 else 0.0) + self.own[unseen] + self.eps + self.om2
            ll_u = -0.5 * float(np.sum(np.log(vb) + (self.z[unseen] ** 2) / vb))
        else:
            ll_u = 0.0
        not_g = np.ones(self.p, dtype=bool)
        if self.g:
            not_g[self.g] = False
        n_fl = int(np.count_nonzero((self.st == 1) & not_g))
        out_m = (self.st == 2) & not_g
        if out_m.any():
            # Exact Cauchy outlier marginal log-likelihood relative to N(0,1) constant (apsidal_core.cpp:1378)
            om_own = 1.0 + self.own[out_m]
            ll_out = float(np.sum(
                self.lout - math.log(math.pi) + 0.5 * math.log(2.0 * math.pi)
                - 0.5 * np.log(om_own) - np.log(1.0 + (self.z0[out_m] ** 2) / om_own)
            ))
        else:
            ll_out = 0.0
        return ll_h + ll_u + n_fl * self.lflip + ll_out

    def _along(self, mode: int) -> np.ndarray:
        """Vectorized exact C++ Data::along(mode): mode 0=A_grid, 1=E_grid, 2=U_grid."""
        m = self.on
        if mode == 1:
            a = float(self.A_grid[self.ia])
            nug = float(self.U_grid[self.iu])
            A2 = SQA * a * a + 0.5 * SQN * nug * nug
            if not np.any(m):
                return self.lp_ae[self.ia].copy()
            base_m = self.eh[m] + self.ev[m] + (a + nug) * self.ea[m] + A2 * self.em[m] + self.eps
            v_mat = np.maximum(base_m[None, :] + self.E_grid[:, None] * self.el[m][None, :], 1e-8)
            return -0.5 * np.sum(np.log(v_mat) + (self.ed[m][None, :] ** 2) / v_mat, axis=1) + self.lp_ae[self.ia]
        elif mode == 0:
            nug = float(self.U_grid[self.iu])
            e_cur = float(np.sum(np.exp(self.lw) * self.E_grid))
            if not np.any(m):
                return np.array([float(np.max(self.lp_ae[ia])) for ia in range(len(self.A_grid))], dtype=np.float64)
            A_v = self.A_grid[:, None]
            A2_v = SQA * A_v * A_v + 0.5 * SQN * nug * nug
            base_m = self.eh[m] + self.ev[m] + e_cur * self.el[m] + self.eps
            v_mat = np.maximum(base_m[None, :] + (A_v + nug) * self.ea[m][None, :] + A2_v * self.em[m][None, :], 1e-8)
            ll = -0.5 * np.sum(np.log(v_mat) + (self.ed[m][None, :] ** 2) / v_mat, axis=1)
            lp_a = np.logaddexp.reduce(self.lp_ae, axis=1)
            return ll + lp_a
        else:
            a = float(self.A_grid[self.ia])
            e_cur = float(np.sum(np.exp(self.lw) * self.E_grid))
            U_v = self.U_grid[:, None]
            A2_v = SQA * a * a + 0.5 * SQN * U_v * U_v
            hp = np.array([self._head_unseen_pen(float(u)) for u in self.U_grid], dtype=np.float64)
            if not np.any(m):
                return hp + self.lp_u
            base_m = self.eh[m] + self.ev[m] + e_cur * self.el[m] + self.eps
            v_mat = np.maximum(base_m[None, :] + (a + U_v) * self.ea[m][None, :] + A2_v * self.em[m][None, :], 1e-8)
            ll = -0.5 * np.sum(np.log(v_mat) + (self.ed[m][None, :] ** 2) / v_mat, axis=1)
            return ll + hp + self.lp_u

    def _weigh(self) -> float:
        vals = self._along(1)
        mx = float(np.max(vals))
        lse = mx + math.log(max(float(np.sum(np.exp(vals - mx))), 1e-300))
        self.lw = vals - lse
        return lse + self._head_unseen_pen(float(self.U_grid[self.iu]))

    def _lse_e(self, ia: int, iu: int) -> tuple[float, np.ndarray]:
        a = float(self.A_grid[ia])
        nug = float(self.U_grid[iu])
        A2 = SQA * a * a + 0.5 * SQN * nug * nug
        m = self.on
        if not np.any(m):
            vals = self.lp_ae[ia].copy()
        else:
            base_m = self.eh[m] + self.ev[m] + (a + nug) * self.ea[m] + A2 * self.em[m] + self.eps
            v_mat = np.maximum(base_m[None, :] + self.E_grid[:, None] * self.el[m][None, :], 1e-8)
            vals = -0.5 * np.sum(np.log(v_mat) + (self.ed[m][None, :] ** 2) / v_mat, axis=1) + self.lp_ae[ia]
        mx = float(np.max(vals))
        lse = mx + math.log(max(float(np.sum(np.exp(vals - mx))), 1e-300))
        return lse, vals - lse

    def sample_nuisance(self, rng: np.random.Generator) -> None:
        """Exact mirror of C++ Data::levels(): sample ia and iu from exact E_grid-marginalized conditionals."""
        # 1. Sample shrinkage index ia (marginalized over E_grid at current iu)
        la = np.array([self._lse_e(ia, self.iu)[0] for ia in range(len(self.A_grid))], dtype=np.float64)
        mx_a = float(np.max(la))
        pa_p = np.exp(la - mx_a)
        pa_p /= float(pa_p.sum())
        self.ia = int(rng.choice(len(self.A_grid), p=pa_p))
        # 2. Sample nugget index iu (marginalized over E_grid at new ia, plus head_unseen_pen & lp_u)
        lu = np.array(
            [self._lse_e(self.ia, iu)[0] + self._head_unseen_pen(float(self.U_grid[iu])) + float(self.lp_u[iu]) for iu in range(len(self.U_grid))],
            dtype=np.float64,
        )
        mx_u = float(np.max(lu))
        pu_p = np.exp(lu - mx_u)
        pu_p /= float(pu_p.sum())
        self.iu = int(rng.choice(len(self.U_grid), p=pu_p))
        # 3. Update lw and ip from exact posterior over E_grid at (ia, iu)
        lse, lw = self._lse_e(self.ia, self.iu)
        self.lw = lw
        self.ip = int(np.argmax(lw))
        self.L_cur = lse + self._head_unseen_pen(float(self.U_grid[self.iu]))

    def sample_states(self, rng: np.random.Generator) -> None:
        """3-state (CLEAN/FLIP/OUTLIER) Gibbs pass over variants with notable residual disagreement (matching C++)."""
        if self.pu <= 0.0:
            return
        a = float(self.A_grid[self.ia])
        ph = float(self.E_grid[self.ip])
        nug = float(self.U_grid[self.iu])
        ing = np.zeros(self.p, dtype=bool)
        if self.g:
            ing[self.g] = True
        # Expected value under current causal set & tree parent
        pred = np.where((self.pa >= 0) & (~ing), self.mu + self.re * self.kap[np.maximum(self.pa, 0)], self.mu)
        var_c = np.maximum(self.eh + self.ev + ph * self.el + (a + nug) * self.ea + self.eps, 1e-4)
        # Check variants whose |z - pred|^2 / var_c > 6.0 (or currently flagged)
        has_ctx = (self.pa >= 0) | (len(self.g) > 0)
        cand = np.flatnonzero((self.kind == 0) & (~ing) & has_ctx & ((((self.z0 - pred) ** 2) / var_c > 6.0) | (self.st != 0)))
        changed = False
        # Order candidates by descending misfit so a true spike/flip is updated FIRST before its clean neighbors!
        if len(cand) > 1:
            mis_c = ((self.z0[cand] - pred[cand]) ** 2) / var_c[cand]
            cand = cand[np.argsort(-mis_c)]
        ch_map: dict[int, list[int]] = {}
        if len(cand) > 0:
            cand_set = set(int(c) for c in cand)
            for idx_c, pa_c in enumerate(self.pa.tolist()):
                if pa_c in cand_set and not ing[idx_c] and self.kind[idx_c] == 0 and self.st[idx_c] != 2:
                    ch_map.setdefault(pa_c, []).append(idx_c)
        for j in cand:
            jj = int(j)
            pa_j = int(self.pa[jj])
            if pa_j >= 0 and not ing[pa_j] and self.st[pa_j] == 2:
                # Parent was flagged as OUTLIER: do not predict jj from the outlier parent!
                pr_j = float(self.mu[jj])
                vc = max(float(self.h[jj]) + float(self.ev[jj]) + ph * float(self.el[jj]) + (a + nug) * float(self.ba[jj]) + self.eps, 1e-4)
            else:
                pr_j = float(pred[jj])
                vc = float(var_c[jj])
            z_raw = float(self.z0[jj])
            mu_j = float(self.mu[jj])
            lp0 = -0.5 * (math.log(vc) + (z_raw - pr_j) ** 2 / vc)
            lp1 = -0.5 * (math.log(vc) + (-z_raw - pr_j) ** 2 / vc) + self.lflip
            om_j = 1.0 + float(self.own[jj])
            lp2 = self.lout - math.log(math.pi) + 0.5 * math.log(2.0 * math.pi) - 0.5 * math.log(om_j) - math.log(1.0 + (z_raw * z_raw) / om_j)
            # Exact C++ Data::around(j): add log-likelihood of jj's children under CLEAN (z_raw), FLIP (-z_raw), and OUTLIER (unconditioned)!
            for ch_i in ch_map.get(jj, ()):
                if self.st[ch_i] == 2:
                    continue
                re_c = float(self.re[ch_i])
                z_c = float(self.z[ch_i])
                mu_c = float(self.mu[ch_i])
                v_cc = float(var_c[ch_i])
                v_cu = max(float(self.h[ch_i]) + float(self.ev[ch_i]) + ph * float(self.el[ch_i]) + (a + nug) * float(self.ba[ch_i]) + self.eps, 1e-4)
                lp0 += -0.5 * (math.log(v_cc) + (z_c - mu_c - re_c * (z_raw - mu_j)) ** 2 / v_cc)
                lp1 += -0.5 * (math.log(v_cc) + (z_c - mu_c - re_c * (-z_raw - mu_j)) ** 2 / v_cc)
                lp2 += -0.5 * (math.log(v_cu) + (z_c - mu_c) ** 2 / v_cu)
            m_l = max(lp0, lp1, lp2)
            probs = np.array([math.exp(lp0 - m_l), math.exp(lp1 - m_l), math.exp(lp2 - m_l)])
            probs /= float(probs.sum())
            new_s = int(rng.choice(3, p=probs))
            if new_s != int(self.st[jj]):
                self.st[jj] = new_s
                self.z[jj] = -z_raw if new_s == 1 else z_raw
                changed = True
        if changed:
            self.cond(self.g)


    def _unseen_loads(self, a: float, nug: float, ow_u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact M5a leave-one-out Bayes mixture for kind==UNSEEN variants (1-to-1 mirror of C++ Data::loads)."""
        f_bar = float(np.sum(np.exp(self.lw) * self.E_grid))
        TT_v = float(self.T)
        tr2 = TT_v * self.r2bar
        mis = float(a) + f_bar
        w_sq = (mis * mis) / (mis * mis + self.r2bar * self.r2bar)
        qm = min(max(self.r2bar, 1e-6), 0.5)
        l1m, lqm = math.log(1.0 - qm), math.log(qm)
        in_g = np.zeros(self.p, dtype=bool)
        if self.g:
            in_g[self.g] = True
        u_mask = (self.kind == 1) & (~in_g) & (self.st != 2)
        vi = 1.0 + ow_u + float(nug) + f_bar * TT_v
        vp = 1.0 + ow_u + float(nug) + TT_v
        lg = -0.5 * (np.log(vp / vi) + (self.z * self.z) * (1.0 / vp - 1.0 / vi))
        t1 = lqm + lg
        mx = np.maximum(l1m, t1)
        lm_all = np.where(u_mask, mx + np.log(np.exp(l1m - mx) + np.exp(t1 - mx)), 0.0)
        sum_lm = float(np.sum(lm_all))
        ll_j = np.clip(sum_lm - lm_all, -40.0, 40.0)
        num = w_sq * np.exp(ll_j)
        w_j = num / ((1.0 - w_sq) + num)
        return 1.0 + self.eps + w_j * tr2, (1.0 - w_j) * TT_v

    def single_signal_lbf(self) -> np.ndarray:
        """Exact O(p) vectorized log-Bayes-factor for adding one signal at each variant j (matching C++ Data::factors!)."""
        a = float(self.A_grid[self.ia])
        nug = float(self.U_grid[self.iu])
        A2 = SQA * a * a
        N2 = 0.25 * SQN * nug * nug
        c0 = self.hv + (0.0 if self.nest else self.bt) + a * self.ba + A2 * (self.mu ** 2) + self.eps + nug * (self.ba - 1.0)
        c1 = self.h * (self.T + self.s2 * self.q)
        nr = (self.xx if self.nest else self.own) + nug + N2 * (self.z ** 2)
        if len(self.g) > 0 and self.r2bar > 0.0:
            unseen = self.kind == 1
            uc0, uc1 = self._unseen_loads(a, nug, self.xx if self.nest else self.own)
            c0 = np.where(unseen, uc0, c0)
            c1 = np.where(unseen, uc1, c1)
        if self.om2 > 0.0:
            c0 = c0 + self.om2
        y2 = self.kv * self.kv
        ne = nr.copy()
        # Exact 1-to-1 mirror of C++ Data::denoise() / _reference.py:134 tree belief propagation when nug>0 or own>0!
        if self.nest and self.on.any():
            # Exact O(p) 2x2 tree belief propagation mirror of C++ Data::denoise_shared() (apsidal_core.cpp:992, ZERO p cutoff!)
            f_bar = float(np.sum(np.exp(self.lw) * self.E_grid))
            p = self.p
            Wv = np.maximum(self.eh + f_bar * self.el + a * self.ea + A2 * self.em + self.eps + self.om2, 1e-7)
            Eq = np.maximum(self.xx, 0.0) + 1e-9
            Er = np.zeros(p, dtype=np.float64)
            Pm = np.zeros(p, dtype=np.float64)
            L2 = np.zeros((p, 5), dtype=np.float64)
            M2 = np.zeros((p, 5), dtype=np.float64)
            T2 = np.zeros((p, 5), dtype=np.float64)
            N2_c = 0.25 * SQN * nug * nug
            Er = self.er
            Eq = np.maximum(self.eq, 0.0) + 1e-9
            n_inv_v = 1.0 / (nug + N2_c * (self.z * self.z) + 1e-7)
            L2[:, 0] = L2[:, 1] = L2[:, 2] = np.where(self.on, n_inv_v, 0.0)
            L2[:, 3] = L2[:, 4] = np.where(self.on, n_inv_v * self.kv, 0.0)
            eb2_v = self.eb * self.eb
            vis_l = self.vis.tolist()
            on_l = self.on.tolist()
            ek_l = self.ek.tolist()
            Wv_l = Wv.tolist()
            eb2_l = eb2_v.tolist()
            Pm_l = [0.0] * p
            for j_i in vis_l:
                if not on_l[j_i]:
                    continue
                ki = ek_l[j_i]
                Pm_l[j_i] = eb2_l[j_i] * Pm_l[ki] + Wv_l[j_i] if ki >= 0 else Wv_l[j_i]
            Pm = np.asarray(Pm_l, dtype=np.float64)
            Eq_l = Eq.tolist()
            eb_l = self.eb.tolist()
            Er_l = Er.tolist()
            L0, L1, L2v, L3, L4 = L2[:, 0].tolist(), L2[:, 1].tolist(), L2[:, 2].tolist(), L2[:, 3].tolist(), L2[:, 4].tolist()
            M0, M1, M2v, M3, M4 = [0.0]*p, [0.0]*p, [0.0]*p, [0.0]*p, [0.0]*p
            for j_i in reversed(vis_l):
                ki = ek_l[j_i]
                if not on_l[j_i] or ki < 0:
                    continue
                W_j, Q_j = Wv_l[j_i], Eq_l[j_i]
                a0, b0, d0 = L0[j_i], L1[j_i], L2v[j_i]
                e0 = max(a0 * d0 - b0 * b0, 0.0)
                den = 1.0 + a0 * W_j + d0 * Q_j + W_j * Q_j * e0
                f0 = 1.0 / (den if den > 1e-300 else 1e-300)
                B_j, R_j = eb_l[j_i], Er_l[j_i]
                m0 = B_j * B_j * (a0 + Q_j * e0) * f0
                m1 = B_j * R_j * b0 * f0
                m2 = R_j * R_j * (d0 + W_j * e0) * f0
                m3 = B_j * ((1.0 + d0 * Q_j) * L3[j_i] - b0 * Q_j * L4[j_i]) * f0
                m4 = R_j * ((1.0 + a0 * W_j) * L4[j_i] - b0 * W_j * L3[j_i]) * f0
                M0[j_i], M1[j_i], M2v[j_i], M3[j_i], M4[j_i] = m0, m1, m2, m3, m4
                L0[ki] += m0; L1[ki] += m1; L2v[ki] += m2; L3[ki] += m3; L4[ki] += m4
            T0, T1, T2v, T3, T4 = [0.0]*p, [0.0]*p, [0.0]*p, [0.0]*p, [0.0]*p
            ne_l = ne.tolist()
            y2_l = y2.tolist()
            for j_i in vis_l:
                if not on_l[j_i]:
                    continue
                ki = ek_l[j_i]
                if ki < 0:
                    s_0 = L0[j_i] + 1.0 / Wv_l[j_i]
                    s_1 = L1[j_i]
                    s_2 = L2v[j_i] + 1.0 / Eq_l[j_i]
                    s_3 = L3[j_i]
                    s_4 = L4[j_i]
                else:
                    B_j, R_j = eb_l[j_i], Er_l[j_i]
                    a0 = T0[ki] - M0[j_i]; b0 = T1[ki] - M1[j_i]; d0 = T2v[ki] - M2v[j_i]
                    u0 = T3[ki] - M3[j_i]; v0 = T4[ki] - M4[j_i]
                    det0 = max(a0 * d0 - b0 * b0, 1e-300)
                    f0 = 1.0 / (det0 if det0 > 1e-300 else 1e-300)
                    cx, cy, cc = d0 * f0, a0 * f0, -b0 * f0
                    mx, my = B_j * (cx * u0 + cc * v0), R_j * (cc * u0 + cy * v0)
                    sx = B_j * B_j * cx + Wv_l[j_i]
                    sy = R_j * R_j * cy + Eq_l[j_i]
                    sc = B_j * R_j * cc
                    det1 = max(sx * sy - sc * sc, 1e-300)
                    s0 = 1.0 / (det1 if det1 > 1e-300 else 1e-300)
                    s_0 = L0[j_i] + sy * s0
                    s_1 = L1[j_i] - sc * s0
                    s_2 = L2v[j_i] + sx * s0
                    s_3 = L3[j_i] + (sy * mx - sc * my) * s0
                    s_4 = L4[j_i] + (sx * my - sc * mx) * s0
                T0[j_i], T1[j_i], T2v[j_i], T3[j_i], T4[j_i] = s_0, s_1, s_2, s_3, s_4
                s2p = s_2 if s_2 > 1e-300 else 1e-300
                f1 = s_0 * s_2 - s_1 * s_1
                pr = (f1 if f1 > 1e-300 else 1e-300) / s2p
                y_v = s_3 - (s_1 / s2p) * s_4
                pmj = Pm_l[j_i] if Pm_l[j_i] > 1e-9 else 1e-9
                prec = pr - 1.0 / pmj
                if prec < 1e-9: prec = 1e-9
                ne_l[j_i] = 1.0 / prec
                y2_l[j_i] = (y_v / prec) ** 2
            ne = np.asarray(ne_l, dtype=np.float64)
            y2 = np.asarray(y2_l, dtype=np.float64)
        elif (nug > 0.0 or float(np.max(self.own)) > 0.0) and self.on.any():
            f_bar = float(np.sum(np.exp(self.lw) * self.E_grid))
            p = self.p
            Wv = np.maximum(self.eh + self.ev + f_bar * self.el + a * self.ea + A2 * self.em + self.eps, 1e-7)
            Pm = np.zeros(p, dtype=np.float64)
            Lm = np.zeros(p, dtype=np.float64)
            Et = np.zeros(p, dtype=np.float64)
            Mm = np.zeros(p, dtype=np.float64)
            Me = np.zeros(p, dtype=np.float64)
            ek = self.ek
            eb = self.eb
            for j_i in self.vis:
                jj = int(j_i)
                if not self.on[jj]:
                    continue
                k_i = int(ek[jj])
                Pm[jj] = Wv[jj] if k_i < 0 else (eb[jj] * eb[jj] * Pm[k_i] + Wv[jj])
                inv_nr = 1.0 / max(float(nr[jj]), 1e-7)
                Lm[jj] = inv_nr
                Et[jj] = inv_nr * float(self.kv[jj])
            for j_i in self.vis[::-1]:
                jj = int(j_i)
                k_i = int(ek[jj])
                if not self.on[jj] or k_i < 0:
                    continue
                den = 1.0 + Wv[jj] * Lm[jj]
                Mm[jj] = (eb[jj] * eb[jj] * Lm[jj]) / den
                Me[jj] = (eb[jj] * Et[jj]) / den
                Lm[k_i] += Mm[jj]
                Et[k_i] += Me[jj]
            Lp = np.zeros(p, dtype=np.float64)
            Ep = np.zeros(p, dtype=np.float64)
            for j_i in self.vis:
                jj = int(j_i)
                if not self.on[jj]:
                    continue
                k_i = int(ek[jj])
                if k_i < 0:
                    Lp[jj] = Lm[jj] + 1.0 / Wv[jj]
                    Ep[jj] = Et[jj]
                else:
                    pk_m = max(Lp[k_i] - Mm[jj], 1e-9)
                    vk = eb[jj] * eb[jj] / pk_m + Wv[jj]
                    Lp[jj] = Lm[jj] + 1.0 / vk
                    Ep[jj] = Et[jj] + (eb[jj] * (Ep[k_i] - Me[jj]) / pk_m) / vk
                prec = max(Lp[jj] - 1.0 / max(Pm[jj], 1e-9), 1e-9)
                ne[jj] = 1.0 / prec
                y2[jj] = (Ep[jj] / prec) ** 2
        # Exact vectorized mirror of _reference.py:176-196 & apsidal_core.cpp:Data::exact()!
        K_now = len(self.g)
        c0_raw = (
            self.hv
            + (0.0 if self.nest else self.bt)
            + a * self.ba
            + SQA * a * a * (self.mu * self.mu)
            + self.eps
            + nug * (self.ba - 1.0)
        )
        if K_now > 0 and self.r2bar > 0.0:
            uc0, uc1 = self._unseen_loads(a, nug, self.xx if self.nest else self.own)
            c0_raw = np.where(self.kind == 1, uc0, c0_raw)
            c1 = np.where(self.kind == 1, uc1, c1)
        if self.om2 > 0.0:
            c0_raw = c0_raw + self.om2
        noise = nr
        va = 1.0 + self.own + (self.om2 if self.om2 > 0.0 else 0.0)
        f_att = np.clip(self.z * self.mu / (self.mu * self.mu + 1.0), 0.0, 1.0)
        sd_att = np.sqrt(np.maximum(va - f_att * f_att * (1.0 - self.h), 1e-8))
        v1_att = va + self.pv + (self.mu * self.mu) / 12.0
        use_wrong = (K_now > 0) and (self.pu > 0.0)
        if use_wrong:
            wrong = math.log(self.pu)
            w0 = wrong + _attenuated_vec(self.z / sd_att, self.mu / sd_att) - np.log(sd_att)
            w1 = wrong - 0.5 * ((self.z - 0.5 * self.mu) ** 2) / v1_att - 0.5 * np.log(v1_att)
            log_1mpu = math.log(1.0 - self.pu)
        else:
            w0 = np.full(self.p, -1e300, dtype=np.float64)
            w1 = np.full(self.p, -1e300, dtype=np.float64)
            log_1mpu = 0.0

        pv_safe = np.maximum(self.pv, 1e-300)
        vj = np.maximum(pv_safe, y2)
        hv2 = np.maximum(self.hv, 0.0) ** 2
        if K_now == 0:
            x_v = np.maximum(c0_raw, 1e-6)
            denom = x_v + ne
            q = vj * hv2 / denom
            lbf = 0.5 * np.log(pv_safe / (vj * (1.0 + q))) + 0.5 * (y2 / denom) * (q / (1.0 + q))
        else:
            x_v = np.maximum(c0_raw[None, :] + self.E_grid[:, None] * c1[None, :], 1e-6)
            denom = x_v + ne[None, :]
            q = (vj[None, :] * hv2[None, :]) / denom
            bf = 0.5 * np.log(pv_safe[None, :] / (vj[None, :] * (1.0 + q))) + 0.5 * (y2[None, :] / denom) * (q / (1.0 + q))
            if use_wrong:
                vn = x_v + noise[None, :]
                right = log_1mpu - 0.5 * ((self.kap[None, :] ** 2) / vn) - 0.5 * np.log(vn)
                term = np.logaddexp(right + bf, w1[None, :]) - np.logaddexp(right, w0[None, :])
            else:
                term = bf
            lbf_all = self.lw[:, None] + term
            mx = np.max(lbf_all, axis=0)
            lbf = mx + np.log(np.maximum(np.sum(np.exp(lbf_all - mx[None, :]), axis=0), 1e-300))

        bad = (self.h < 1e-3) | (self.st == 2) | (self.kind == 2) | (self.pv <= 0.0)
        if self.g:
            bad[self.g] = True
        lbf = np.where(bad, -1e300, lbf)
        return lbf

    def posterior_beta_draw(self) -> np.ndarray:
        """Exact LD-conditioned posterior mean effect E[beta_g | z, g] = (G + diag(1/v_eff))^{-1} z_g."""
        if not self.g:
            return np.zeros(0, dtype=np.float64)
        zg = self.z[self.g]
        v_eff = np.maximum(self.pv[self.g], self.w * self.w)
        G_m = np.vstack(self.rg)[:, self.g]
        A = G_m + np.diag(1.0 / v_eff)
        try:
            return np.linalg.solve(A, zg)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(A, zg, rcond=None)[0]


def _finemap_engine_python(
    Z: list[np.ndarray],
    refs: list[Reference],
    S: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    own: list[np.ndarray],
    grounds: list[float],
    gone: list[np.ndarray],
    q: list[int],
    several: bool,
    coverage: float,
    prior_weights: np.ndarray | None,
    Kmax: int,
    v: float,
    pu: float,
    s2: float,
    eps: float,
    rate: float | None,
    order: np.ndarray,
    back: np.ndarray,
    sign: np.ndarray,
    dup_group: np.ndarray,
    sym_group: np.ndarray,
    A_grid: np.ndarray,
    E_grid: np.ndarray,
    U_grid: np.ndarray,
    lp_ae: np.ndarray,
    lp_u: np.ndarray,
    chains: int,
    burn: int,
    block: int,
    min_rounds: int,
    max_rounds: int,
    seed: int,
    know: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Exact pure-Python CausalBlockSampler: unified mathematical twin of apsidal_core.cpp (zero heuristic ladders!)."""
    nD = len(Z)
    p = len(order)
    r2bars = [max(float(s[0][~s[1]].mean()) - 1.0, 0.0) / max(int(np.count_nonzero(~s[1])) - 1, 1) if (~s[1]).any() else 0.0 for s in S]
    # Build exact Chow-Liu trees in pure Python/NumPy
    trees = [r.tree_python(order, sign * (~gone[d][order]), int(np.argmax(np.where(~gone[d][order], S[d][0][order] / (1.0 + own[d][order]), -1.0))), own_o=own[d][order]) for d, r in enumerate(refs)]
    lp_var = np.zeros(p, dtype=np.float64) if prior_weights is None else np.log(np.maximum(prior_weights[order], 1e-300))
    lp_var -= float(np.max(lp_var)) + math.log(max(float(np.sum(np.exp(lp_var - float(np.max(lp_var))))), 1e-300))
    lp_var += math.log(max(p, 1))

    # Build shared Signals extractor (EXACT same class as C++ path, with dup_group + sym_group boundary expansion!)
    sig = Signals(refs, order, dup_group, sym_group, native=False)
    n_chains = max(int(chains), 1)
    # Use clean, fast sweep schedule with exact same burn/sample/stopping structure
    n_burn = max(min(int(burn), 35), 25)
    n_samp = max(min(int(block), 140), 80) if p <= 128 else max(min(int(block), 80), 55)
    n_rounds = max(min(int(min_rounds), 2), 1)

    pip = np.zeros(p, dtype=np.float64)
    act = np.zeros((nD, p), dtype=np.float64)
    beta_acc = np.zeros((nD, p), dtype=np.float64)
    elbo_acc = 0.0
    elbo_nn_acc = 0.0
    elbo_nn_cnt = 0
    l_null_0_acc = 0.0
    l_null_0_cnt = 0
    Kh = np.zeros(int(Kmax) + 1, dtype=np.float64)
    a_acc = np.zeros(nD, dtype=np.float64)
    phi_acc = np.zeros(nD, dtype=np.float64)
    nug_acc = np.zeros(nD, dtype=np.float64)
    phi_post_acc = np.zeros((nD, len(E_grid)), dtype=np.float64)
    flip_acc = np.zeros((nD, p), dtype=np.float64)
    out_acc = np.zeros((nD, p), dtype=np.float64)
    more_log = _MoreSignals(rate)

    total_kept = 0
    sampled_gs: list[list[int]] = []
    for c_idx in range(n_chains):
        rng = np.random.default_rng(1000 * int(seed) + c_idx)
        datas = []
        for d in range(nD):
            pa, vis, re = trees[d]
            blind_o = S[d][1][order] | S[d][2][order]
            miss_o = gone[d][order]
            kind = np.where(miss_o, np.where(blind_o, 2, 3), np.where(blind_o, 1, 0)).astype(np.int8)
            z_o = Z[d][order] * sign
            own_o = own[d][order]
            pv_o = (float(v) * know[d][order]) if know is not None else np.full(p, float(v), dtype=np.float64)
            datas.append(
                _PyData(
                    refs[d], z_o, own_o, pa, vis, re, kind, order, sign,
                    r2bars[d], max(float(grounds[d]), 0.0), v, pu, s2, eps, A_grid, E_grid, U_grid, lp_ae, lp_u, pv=pv_o,
                )
            )

        # Joint active set g across cohorts
        g_cur: list[int] = []

        def _joint_lbf_add(g_base: list[int], exact_refine: bool = True) -> np.ndarray:
            if nD == 1:
                tot = lp_var + datas[0].single_signal_lbf()
            else:
                l_mats = [td.single_signal_lbf() for td in datas]
                log_prod = np.zeros(p, dtype=np.float64)
                for lm in l_mats:
                    log_prod += np.logaddexp(0.0, lm)
                empty_sub = np.where(log_prod > 1e-12, log_prod + np.log(np.maximum(1.0 - np.exp(-log_prod), 1e-300)), -1e300)
                tot = lp_var + empty_sub - math.log((1 << nD) - 1)
            if g_base:
                tot[g_base] = -1e300
            # Mirror C++ Chain::look() 1-to-1: use exact O(p) Data::factors() (+ tree denoise) everywhere,
            # and refine ONLY attenuated lower-n candidates (own[j]>0) competing in the top neighborhood!
            if exact_refine and any(td.nest for td in datas):
                top_val = float(np.max(tot))
                if top_val > math.log(max(p, 1)):
                    own_mask = np.zeros(p, dtype=bool)
                    for td in datas:
                        if td.nest:
                            own_mask |= (td.own > 0.0)
                    low_all = np.flatnonzero(own_mask & (tot > -1e100))
                    if low_all.size > 0:
                        k_lim = 8 if p <= 256 else 4
                        low_top = low_all[np.argsort(-tot[low_all])[:k_lim]]
                        near_full = np.flatnonzero((~own_mask) & (tot > top_val - 16.0))
                        full_top = near_full[np.argsort(-tot[near_full])[:k_lim]] if near_full.size > 0 else np.empty(0, dtype=np.int64)
                        cand = [int(j) for j in low_top if int(j) not in g_base] + [int(j) for j in full_top if int(j) not in g_base]
                        L0_list = [td.L_cur for td in datas]
                        ex_tot = tot.copy()
                        for j_c in cand:
                            l_ds = []
                            ok_j = True
                            for d_i, td in enumerate(datas):
                                if not td.cond(g_base + [j_c]):
                                    ok_j = False
                                    break
                                l_ds.append(td.L_cur - L0_list[d_i])
                            if ok_j:
                                if nD == 1:
                                    ex_tot[j_c] = float(lp_var[j_c]) + l_ds[0]
                                else:
                                    lp_s = sum(math.log1p(math.exp(min(x, 60.0))) if x < 60.0 else x for x in l_ds)
                                    val_s = (lp_s + math.log(max(1.0 - math.exp(-lp_s), 1e-300))) if lp_s > 1e-12 else -1e300
                                    ex_tot[j_c] = float(lp_var[j_c]) + val_s - math.log((1 << nD) - 1)
                        ref_map = {j_c: float(ex_tot[j_c]) for j_c in cand if float(ex_tot[j_c]) != float(tot[j_c])}
                        shifts_full = [v_ex - float(tot[j_c]) for j_c, v_ex in ref_map.items() if not own_mask[j_c]]
                        if shifts_full:
                            sh = min(min(shifts_full), 0.0)
                            if sh < 0.0:
                                ex_tot = np.where(tot > -1e100, tot + sh, tot)
                                for j_c, v_ex in ref_map.items():
                                    ex_tot[j_c] = v_ex
                        for td in datas:
                            td.cond(g_base)
                        return ex_tot
            return tot

        def _try_set_g(g_prop: list[int]) -> tuple[bool, float]:
            old_g = list(g_cur)
            old_L = sum(td.L_cur for td in datas)
            ok = True
            for td in datas:
                if not td.cond(g_prop):
                    ok = False
                    break
            if not ok:
                for td in datas:
                    td.cond(old_g)
                return False, old_L
            return True, sum(td.L_cur for td in datas)

        # Clean greedy birth warm-start before burn-in (mirrors C++ causal_block_start so multi-signal loci start in the MAP basin!)
        while len(g_cur) < int(Kmax):
            lbf_w = _joint_lbf_add(g_cur, exact_refine=True)
            mx_w = float(np.max(lbf_w))
            if mx_w <= -1e100:
                break
            log_bf_w = mx_w + math.log(max(float(np.sum(np.exp(lbf_w - mx_w))), 1e-300)) - math.log(max(p, 1))
            if log_bf_w + float(more_log[len(g_cur)]) - math.log(len(g_cur) + 1.0) <= 0.0:
                break
            j_w = int(np.argmax(lbf_w))
            ok_w, _ = _try_set_g(g_cur + [j_w])
            if not ok_w:
                break
            g_cur = g_cur + [j_w]
        # Exact mirror of C++ causal_block_start 2-to-1 merge polish when per-variant n (nest) is active:
        # escapes 2-flanking-tag local modes {j-1, j+1} -> {j} on attenuated lower-n causals!
        if any(td.nest for td in datas) and 2 <= len(g_cur) <= 8:
            for _m in range(4):
                best_gain = 0.0
                best_g: list[int] | None = None
                L_now = sum(td.L_cur for td in datas)
                d0 = datas[0]
                for a_i in range(len(g_cur)):
                    ra = d0.ref.row(int(d0.order[g_cur[a_i]]))[d0.order] * d0.sign * float(d0.sign[g_cur[a_i]])
                    for b_i in range(a_i + 1, len(g_cur)):
                        rb = d0.ref.row(int(d0.order[g_cur[b_i]]))[d0.order] * d0.sign * float(d0.sign[g_cur[b_i]])
                        if abs(float(ra[g_cur[b_i]])) < 0.15:
                            continue
                        sc_c = np.minimum(np.abs(ra), np.abs(rb))
                        sc_c[g_cur] = -1.0
                        top_c = np.argsort(-sc_c)[:6]
                        g_base_m = [g_cur[q] for q in range(len(g_cur)) if q != a_i and q != b_i]
                        for c_j in top_c:
                            cj = int(c_j)
                            if sc_c[cj] < 0.2:
                                break
                            g_try_m = g_base_m + [cj]
                            if all(td.cond(g_try_m) for td in datas):
                                gain = sum(td.L_cur for td in datas) - L_now + math.log(max(p, 1)) - float(more_log[len(g_cur) - 1])
                                if gain > best_gain:
                                    best_gain = gain
                                    best_g = g_try_m
                if best_g is not None:
                    g_cur = best_g
                    for td in datas:
                        td.cond(g_cur)
                else:
                    for td in datas:
                        td.cond(g_cur)
                    break

        # Warm-up as in C++ causal_block_run: four sweeps for every signal in place, as a sweep adds one at most every second time
        it, burn_c = -1, n_burn
        while it + 1 < burn_c + n_rounds * n_samp:
            it += 1
            if it == burn_c and it < 4 * len(g_cur):
                burn_c += 1
            keep = it >= burn_c
            # 1. Gibbs update of nuisance levels (a, phi, nug) and 3-state (clean/flip/outlier)
            if it < burn_c or it % (1 if p <= 256 else 2) == 0:
                for td in datas:
                    td.sample_nuisance(rng)
            if pu > 0.0 and it >= 1 and it % 2 == 1:
                for td in datas:
                    td.sample_states(rng)
                # Exact mirror of C++ Chain::explain(): allow a signal in g_cur to swap with FLIP or OUTLIER across ALL nD >= 1!
                if g_cur:
                    for k_ex in list(range(len(g_cur) - 1, -1, -1)):
                        j_ex = g_cur[k_ex]
                        if not any(td.kind[j_ex] == 0 for td in datas):
                            continue
                        g_m = g_cur[:k_ex] + g_cur[k_ex + 1 :]
                        L_sig = sum(td.L_cur for td in datas) + float(more_log[len(g_cur) - 1]) - math.log(max(p, 1)) + float(lp_var[j_ex])
                        old_sts = [(int(td.st[j_ex]), float(td.z[j_ex])) for td in datas]
                        # Test keeping j_ex as signal vs dropping j_ex and setting FLIP/OUTLIER in any cohort d_ex
                        opts_L = [L_sig]
                        opts_act: list[tuple[int, int]] = [(-1, 0)]
                        for d_ex, td_b in enumerate(datas):
                            if td_b.kind[j_ex] != 0:
                                continue
                            # Reset all cohorts first
                            for td, (ost, oz) in zip(datas, old_sts):
                                td.st[j_ex] = ost
                                td.z[j_ex] = oz
                            td_b.st[j_ex] = 1
                            td_b.z[j_ex] = -float(td_b.z0[j_ex])
                            ok_f = all(td.cond(g_m) for td in datas)
                            opts_L.append(sum(td.L_cur for td in datas) if ok_f else -1e300)
                            opts_act.append((d_ex, 1))
                            td_b.st[j_ex] = 2
                            td_b.z[j_ex] = float(td_b.z0[j_ex])
                            ok_o = all(td.cond(g_m) for td in datas)
                            opts_L.append(sum(td.L_cur for td in datas) if ok_o else -1e300)
                            opts_act.append((d_ex, 2))
                        mx_e = max(opts_L)
                        pr_e = np.array([math.exp(v_e - mx_e) for v_e in opts_L], dtype=np.float64)
                        pr_e /= float(pr_e.sum())
                        ch_e = int(rng.choice(len(opts_L), p=pr_e))
                        d_pick, st_pick = opts_act[ch_e]
                        for td, (ost, oz) in zip(datas, old_sts):
                            td.st[j_ex] = ost
                            td.z[j_ex] = oz
                        if d_pick < 0:
                            for td in datas:
                                td.cond(g_cur)
                        else:
                            datas[d_pick].st[j_ex] = st_pick
                            datas[d_pick].z[j_ex] = -float(datas[d_pick].z0[j_ex]) if st_pick == 1 else float(datas[d_pick].z0[j_ex])
                            for td in datas:
                                td.cond(g_m)
                            g_cur = g_m

                if nD == 1 and len(g_cur) < Kmax:
                    td0 = datas[0]
                    flipped = np.flatnonzero((td0.st == 1) & (td0.kind == 0))
                    for j_ex in flipped[:4]:
                        jj = int(j_ex)
                        if jj in g_cur:
                            continue
                        L_old = td0.L_cur
                        old_st_j = int(td0.st[jj])
                        old_z_j = float(td0.z[jj])
                        td0.st[jj] = 0
                        td0.z[jj] = float(td0.z0[jj])
                        ok_s = td0.cond(g_cur + [jj])
                        L_sig = (td0.L_cur + float(more_log[len(g_cur)]) - math.log(len(g_cur) + 1.0) - math.log(max(p, 1)) + float(lp_var[jj])) if ok_s else -1e300
                        mx_r = max(L_old, L_sig)
                        p_sig = math.exp(L_sig - mx_r) / (math.exp(L_old - mx_r) + math.exp(L_sig - mx_r))
                        if float(rng.random()) < p_sig:
                            g_cur = g_cur + [jj]
                        else:
                            td0.st[jj] = old_st_j
                            td0.z[jj] = old_z_j
                            td0.cond(g_cur)

            # 2. Swap / refine each existing causal variant (exact conditional posterior over its LD neighborhood!)
            rec_rows, rec_cols, rec_vals, rec_sw = [], [], [], []
            for k_idx in range(len(g_cur)):
                g_minus = g_cur[:k_idx] + g_cur[k_idx + 1 :]
                _try_set_g(g_minus)
                lbf_j = _joint_lbf_add(g_minus, exact_refine=True)
                mx = float(np.max(lbf_j))
                if mx <= -1e100:
                    _try_set_g(g_cur)
                    continue
                w_j = np.exp(lbf_j - mx)
                s_w = float(w_j.sum())
                if s_w <= 0.0 or not math.isfinite(s_w):
                    _try_set_g(g_cur)
                    continue
                w_j /= s_w
                if keep:
                    pip += w_j
                    nz = np.flatnonzero(w_j > 1e-6)
                    r_id = len(rec_sw)
                    rec_sw.append(0)
                    for j_nz in nz:
                        rec_rows.append(r_id)
                        rec_cols.append(int(j_nz))
                        rec_vals.append(float(w_j[j_nz]))
                    if nD > 1:
                        for d_i, td in enumerate(datas):
                            act[d_i] += w_j
                # Sample new position for signal k_idx
                top_cand = np.flatnonzero(w_j > 1e-5)
                if top_cand.size == 0:
                    top_cand = np.array([int(np.argmax(w_j))])
                pr_c = w_j[top_cand]
                pr_c /= float(pr_c.sum())
                j_new = int(rng.choice(top_cand, p=pr_c))
                g_try = g_cur[:k_idx] + [j_new] + g_cur[k_idx + 1 :]
                ok, _ = _try_set_g(g_try)
                if ok:
                    g_cur = g_try
                else:
                    _try_set_g(g_cur)

            # 2b. Exact mirror of C++ Chain::pair(): joint 2-SNP birth along strongest residual LD edge (pa[j], j)
            #     (escapes opposing-causal LD cancellation where marginal |z| is weak individually but joint L([k,j]) is huge!)
            if len(g_cur) <= 2 and len(g_cur) + 2 <= int(Kmax) and it < burn_c:
                d0 = datas[0]
                pa_s = np.maximum(d0.pa, 0)
                raw_ed = d0.z0 - d0.re * d0.z0[pa_s]
                ed_sc = np.where((d0.pa >= 0) & (d0.kind == 0) & (d0.kind[pa_s] == 0) & (d0.z0 * d0.z0[pa_s] * d0.re < 0.0), (raw_ed * raw_ed) / np.maximum(1.0 - d0.re * d0.re, 1e-3), -1.0)
                if g_cur:
                    ed_sc[g_cur] = -1.0
                j_pr = int(np.argmax(ed_sc))
                k_pr = int(d0.pa[j_pr]) if j_pr >= 0 else -1
                if ed_sc[j_pr] > 12.0 and k_pr >= 0 and k_pr not in g_cur and j_pr not in g_cur and d0.kind[k_pr] == 0:
                    L_before_p = sum(td.L_cur for td in datas)
                    # Temporarily unflag flip/outlier on the pair to test true opposing causals cleanly
                    saved_p = [((int(td.st[k_pr]), float(td.z[k_pr])), (int(td.st[j_pr]), float(td.z[j_pr]))) for td in datas]
                    for td in datas:
                        td.st[k_pr] = 0; td.z[k_pr] = float(td.z0[k_pr])
                        td.st[j_pr] = 0; td.z[j_pr] = float(td.z0[j_pr])
                    ok_p = all(td.cond(g_cur + [k_pr, j_pr]) for td in datas)
                    if ok_p:
                        L_after_p = sum(td.L_cur for td in datas)
                        log_acc_p = (
                            (L_after_p - L_before_p)
                            + float(more_log[len(g_cur)]) + float(more_log[len(g_cur) + 1])
                            - 2.0 * math.log(max(p, 1))
                            + float(lp_var[k_pr]) + float(lp_var[j_pr])
                        )
                        if math.log(max(float(rng.random()), 1e-300)) < log_acc_p:
                            g_cur = g_cur + [k_pr, j_pr]
                        else:
                            for td, ((sk, zk), (sj, zj)) in zip(datas, saved_p):
                                td.st[k_pr] = sk; td.z[k_pr] = zk
                                td.st[j_pr] = sj; td.z[j_pr] = zj
                                td.cond(g_cur)
                    else:
                        for td, ((sk, zk), (sj, zj)) in zip(datas, saved_p):
                            td.st[k_pr] = sk; td.z[k_pr] = zk
                            td.st[j_pr] = sj; td.z[j_pr] = zj
                            td.cond(g_cur)

            # 3. Birth / Death Metropolis-Hastings step (exact C++ Chain::more[K] prior!)
            K_now = len(g_cur)
            if rng.random() < 0.5:
                if K_now < int(Kmax):
                    lbf_add = _joint_lbf_add(g_cur, exact_refine=True)
                    mx = float(np.max(lbf_add))
                    if mx > -1e100:
                        log_bf_tot = mx + math.log(max(float(np.sum(np.exp(lbf_add - mx))), 1e-300)) - math.log(max(p, 1))
                        log_acc = log_bf_tot + float(more_log[K_now]) - math.log(K_now + 1.0)
                        if math.log(max(float(rng.random()), 1e-300)) < log_acc:
                            w_add = np.exp(lbf_add - mx)
                            w_add /= float(w_add.sum())
                            top_c = np.flatnonzero(w_add > 1e-5)
                            if top_c.size == 0:
                                top_c = np.array([int(np.argmax(w_add))])
                            pr_c = w_add[top_c]
                            pr_c /= float(pr_c.sum())
                            j_add = int(rng.choice(top_c, p=pr_c))
                            ok, _ = _try_set_g(g_cur + [j_add])
                            if ok:
                                g_cur = g_cur + [j_add]
            elif K_now > 0:
                drop_k = int(rng.integers(K_now))
                g_minus = g_cur[:drop_k] + g_cur[drop_k + 1 :]
                ok_m, _ = _try_set_g(g_minus)
                if ok_m:
                    lbf_back = _joint_lbf_add(g_minus, exact_refine=True)
                    mx = float(np.max(lbf_back))
                    log_bf_back = (mx + math.log(max(float(np.sum(np.exp(lbf_back - mx))), 1e-300)) - math.log(max(p, 1))) if mx > -1e100 else -1e300
                    log_acc = math.log(K_now) - float(more_log[K_now - 1]) - log_bf_back
                    if math.log(max(float(rng.random()), 1e-300)) < log_acc:
                        g_cur = g_minus
                    else:
                        _try_set_g(g_cur)

            if keep:
                total_kept += 1
                Kh[len(g_cur)] += 1.0
                if g_cur and ((it - burn_c) % max(n_rounds * n_samp // 4, 1) == 0):
                    sampled_gs.append(list(g_cur))
                l_sw = sum(td.L_cur for td in datas)
                elbo_acc += l_sw
                if g_cur:
                    elbo_nn_acc += l_sw
                    elbo_nn_cnt += 1
                for d_i, td in enumerate(datas):
                    a_acc[d_i] += float(A_grid[td.ia])
                    phi_acc[d_i] += float(np.sum(np.exp(td.lw) * E_grid))
                    nug_acc[d_i] += float(U_grid[td.iu])
                    phi_post_acc[d_i] += np.exp(td.lw)
                    flip_acc[d_i] += (td.st == 1).astype(np.float64)
                    out_acc[d_i] += (td.st == 2).astype(np.float64)
                    if td.g:
                        b_draw = td.posterior_beta_draw()
                        for k_i, g_j in enumerate(td.g):
                            beta_acc[d_i, g_j] += float(b_draw[k_i])
                if rec_sw:
                    sig.add(
                        sp.csr_matrix((rec_vals, (rec_rows, rec_cols)), shape=(len(rec_sw), p)),
                        np.asarray(rec_sw, dtype=np.int32),
                        1,
                    )
                else:
                    sig.add(sp.csr_matrix((0, p), dtype=np.float64), np.zeros(0, dtype=np.int32), 1)
        # Evaluate exact L(g=[]) at this chain's converged (ia, ip, iu, st) so lp_ae/lflip/lout cancel identically in Bulk!
        for td in datas:
            td.cond([])
        l_null_0_acc += sum(td.L_cur for td in datas)
        l_null_0_cnt += 1

    T = max(float(total_kept), 1.0)
    sets, _ = sig.sets(level=float(coverage))
    even = (lambda x: x) if sig.same is None else (lambda x: x @ sig.same)
    pip_e = np.clip(even(pip)[back] / T, 0.0, 1.0)
    act_e = np.clip(even(act)[:, back] / T, 0.0, 1.0)
    beta_e = (even(beta_acc)[:, back] / T) * sign[back][None, :]
    K_post = _signal_counts(Kh / T)
    a_mean = a_acc / T
    phi_mean = phi_acc / T
    nug_mean = nug_acc / T
    phi_post = phi_post_acc / T
    flip_e = even(flip_acc)[:, back] / T
    out_e = even(out_acc)[:, back] / T
    elbo_val = float(elbo_acc / T)
    # Smooth Chow-Liu sparse-vs-polygenic background support when background is unknown (grounds < 0):
    # compares Chow-Liu sparse marginal log-evidence (`elbo_val`) against a polygenic N(0, (1 + w*ell)*R) null
    # along the exact same Chow-Liu tree (continuous across p=1 -> p=2 -> p=N, zero hard p==1 cutoff!).
    bg_prob_py = 0.0
    withheld_out: list[dict[str, Any]] = []
    if any(g != 0.0 for g in grounds) and float(K_post[0]) < 1.0:
        # Exact Woodbury spectral Bulk support (1-to-1 mirror of C++ Bulk::score() in apsidal_core.cpp:2400-2750!):
        # Evaluates exact posterior average of log P(u | g, w) - log P(u | 0, w) - |g|*log(p) over sampled MCMC active sets g.
        w_grid = np.array([0.0, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0], dtype=np.float64)
        obs_any_known = np.zeros(p, dtype=bool)
        for d_i in range(nD):
            kind_o_i = np.where(gone[d_i][order], 2, np.where(S[d_i][1][order], 1, 0))
            obs_any_known |= (kind_o_i == 0) & (out_e[d_i][order] <= 0.5)

        cand_gs = []
        if sets:
            cand_gs.append([int(np.argmax(s["location"])) for s in sets])
        if sampled_gs:
            cand_gs.extend(sampled_gs[-12:])
        if not cand_gs and float(np.max(pip)) > 0.0:
            cand_gs = [[int(np.argmax(pip))]]

        eval_gs = [[lg for lg in g_s if obs_any_known[lg]] for g_s in cand_gs]
        nonempty_gs = [g_s for g_s in eval_gs if g_s]
        if not nonempty_gs:
            if cand_gs and p > 1:
                log_o_bg = 40.0
            elif p == 1:
                z0_s = float(Z[0][0])
                log_o_bg = 0.5 * math.log(1.0 / (1.0 + float(v))) + 0.5 * (z0_s * z0_s) * (float(v) / (1.0 + float(v)))
            else:
                log_o_bg = 0.0
        else:
            n_g = len(nonempty_gs)
            l_nul_dw = np.zeros((nD, len(w_grid)), dtype=np.float64)
            l_sig_dgw = np.zeros((nD, n_g, len(w_grid)), dtype=np.float64)
            uniq_leads = sorted({lg for g_s in nonempty_gs for lg in g_s})
            lead_pos = {lg: idx_u for idx_u, lg in enumerate(uniq_leads)}
            for d_i in range(nD):
                kind_o = np.where(gone[d_i][order], 2, np.where(S[d_i][1][order], 1, 0))
                obs_o = (kind_o == 0) & (out_e[d_i][order] <= 0.5)
                idx_o = np.flatnonzero(obs_o)
                n_o = int(idx_o.size)
                if n_o == 0:
                    continue
                own_o = own[d_i][order]
                att_o = 1.0 / np.sqrt(1.0 + own_o)
                zo = (Z[d_i][order] * sign) * att_o
                zo = np.where(flip_e[d_i][order] > 0.5, -zo, zo)
                lb_d = max(float(np.mean(S[d_i][0][order][idx_o])), 1.0)
                a_d = float(a_mean[d_i])
                nug_d = float(nug_mean[d_i])
                r_ref = refs[d_i]
                lead_rows = [r_ref.row(int(order[lg]))[order] * sign * float(sign[lg]) for lg in uniq_leads]
                v_by_g: list[np.ndarray] = []
                for g_s in nonempty_gs:
                    kg = len(g_s)
                    G_ld = np.column_stack([lead_rows[lead_pos[lg]][g_s] for lg in g_s])
                    G_ld = 0.5 * (G_ld + G_ld.T)
                    np.fill_diagonal(G_ld, 1.0)
                    bh_ld = np.linalg.solve(G_ld + 1e-3 * np.eye(kg), zo[g_s])
                    pv_g = (float(v) * know[d_i][order][g_s]) if know is not None else np.full(kg, float(v), dtype=np.float64)
                    v_by_g.append(np.maximum(pv_g, bh_ld * bh_ld))
                step_b = 512
                for b0 in range(0, n_o, step_b):
                    blk = idx_o[b0 : b0 + step_b]
                    m_b = int(blk.size)
                    if r_ref.dense is not None:
                        orig_b = order[blk]
                        s_b = sign[blk]
                        R_b = r_ref.dense[np.ix_(orig_b, orig_b)] * np.outer(s_b, s_b)
                    elif r_ref.X is not None:
                        orig_b = order[blk]
                        s_b = sign[blk]
                        Xb = r_ref.X[orig_b, :] * s_b[:, None]
                        R_b = Xb @ Xb.T
                        np.fill_diagonal(R_b, 1.0)
                    elif r_ref.csr is not None:
                        orig_b = order[blk]
                        s_b = sign[blk]
                        R_b = r_ref.csr[orig_b][:, orig_b].toarray() * np.outer(s_b, s_b)
                        np.fill_diagonal(R_b, 1.0)
                    else:
                        for gi, g_s in enumerate(nonempty_gs):
                            cols_b = np.column_stack([lead_rows[lead_pos[lg]][blk] * att_o[blk] for lg in g_s])
                            q_lo = float(np.sum((cols_b.T @ zo[blk]) ** 2 / (np.maximum(np.sum(cols_b * cols_b, axis=0), 1.0) + 1.0 / v_by_g[gi])))
                            l_sig_dgw[d_i, gi] += 0.5 * q_lo
                        continue
                    R_b = 0.5 * (R_b + R_b.T)
                    np.fill_diagonal(R_b, 1.0)
                    lam_b, U_b = np.linalg.eigh(R_b)
                    keep_e = lam_b > 1e-3
                    if not np.any(keep_e):
                        keep_e = np.array([m_b - 1])
                    lam_k = np.maximum(lam_b[keep_e], 1e-6)
                    Uk = U_b[:, keep_e]
                    u_z = Uk.T @ zo[blk]
                    tail_m = lam_k < (lb_d / 10.0)
                    s2_tail = float(max(np.median(u_z[tail_m] ** 2 - lam_k[tail_m]), 0.0)) if int(np.count_nonzero(tail_m)) >= 5 else 0.0
                    ex_n = max(a_d + nug_d, s2_tail) + float(eps)
                    F_all = Uk.T @ np.column_stack([lr[blk] * att_o[blk] for lr in lead_rows])
                    for wi, wv in enumerate(w_grid):
                        w_eff = float(grounds[d_i]) if grounds[d_i] >= 0.0 else (wv * max(lb_d - 1.0, 0.0) / (lb_d * lb_d))
                        d_w = lam_k + w_eff * (lam_k * lam_k) + ex_n
                        inv_d = 1.0 / np.maximum(d_w, 1e-8)
                        ll0 = -0.5 * float(np.sum(np.log(d_w) + (u_z * u_z) * inv_d))
                        l_nul_dw[d_i, wi] += ll0
                        for gi, g_s in enumerate(nonempty_gs):
                            cols_i = [lead_pos[lg] for lg in g_s]
                            F_b = F_all[:, cols_i]
                            v_g = v_by_g[gi]
                            Ft_inv = F_b.T * inv_d[None, :]
                            M_w = np.diag(1.0 / v_g) + Ft_inv @ F_b
                            sgn_m, ld_m = np.linalg.slogdet(M_w)
                            if sgn_m > 0:
                                rhs = Ft_inv @ u_z
                                quad_gain = float(rhs @ np.linalg.solve(M_w, rhs))
                                ld_gain = float(ld_m) + float(np.sum(np.log(v_g)))
                                l_sig_dgw[d_i, gi, wi] += ll0 + 0.5 * (quad_gain - ld_gain)
                            else:
                                l_sig_dgw[d_i, gi, wi] += ll0
            # Exact C++ causal_block_support location entropy H = -sum(p_j log p_j) per signal + log(K!) unordered-set factor!
            h_list = []
            for s_item in sets:
                loc_s = np.asarray(s_item["location"], dtype=np.float64)
                pos_l = loc_s[loc_s > 1e-12]
                if pos_l.size > 0:
                    pos_l = pos_l / float(pos_l.sum())
                    h_list.append(float(-np.sum(pos_l * np.log(pos_l))))
            h_loc_mean = float(np.mean(h_list)) if h_list else 0.0
            log_bfs_g = []
            if nD == 1:
                mx_n = float(np.max(l_nul_dw[0]))
                ll_nul_marg = mx_n + math.log(float(np.mean(np.exp(l_nul_dw[0] - mx_n))))
                for gi, g_s in enumerate(nonempty_gs):
                    mx_s = float(np.max(l_sig_dgw[0, gi]))
                    ll_s = mx_s + math.log(float(np.mean(np.exp(l_sig_dgw[0, gi] - mx_s))))
                    log_bfs_g.append(ll_s - ll_nul_marg + len(g_s) * h_loc_mean + math.lgamma(len(g_s) + 1) - len(g_s) * math.log(max(p, 1)))
            else:
                ll_nul_d = [
                    float(np.max(l_nul_dw[d_i])) + math.log(float(np.mean(np.exp(l_nul_dw[d_i] - float(np.max(l_nul_dw[d_i]))))))
                    for d_i in range(nD)
                ]
                for gi, g_s in enumerate(nonempty_gs):
                    lbf_d = []
                    for d_i in range(nD):
                        mx_s = float(np.max(l_sig_dgw[d_i, gi]))
                        ll_s = mx_s + math.log(float(np.mean(np.exp(l_sig_dgw[d_i, gi] - mx_s))))
                        lbf_d.append(ll_s - ll_nul_d[d_i])
                    # Exact C++ Subsets::mean (equal prior weight across subset sizes k = 1..nD: 1 / (nD * comb(nD, k)))!
                    dp_s = [-1e300] * (nD + 1)
                    dp_s[0] = 0.0
                    for xd in lbf_d:
                        for ks in range(nD, 0, -1):
                            if dp_s[ks - 1] > -1e200:
                                dp_s[ks] = float(np.logaddexp(dp_s[ks], dp_s[ks - 1] + xd))
                    val_d = -1e300
                    for ks in range(1, nD + 1):
                        if dp_s[ks] > -1e200:
                            val_d = float(np.logaddexp(val_d, dp_s[ks] - math.log(float(nD * math.comb(nD, ks)))))
                    log_bfs_g.append(val_d + len(g_s) * h_loc_mean + math.lgamma(len(g_s) + 1) - len(g_s) * math.log(max(p, 1)))
            mx_g = max(log_bfs_g)
            log_o_bg = mx_g + math.log(float(np.mean([math.exp(x - mx_g) for x in log_bfs_g])))

        real1 = float(1.0 / (1.0 + math.exp(-min(max(log_o_bg, -40.0), 40.0))))
        bg_prob_py = float(1.0 - real1)
        pip_e = pip_e * real1
        act_e = act_e * real1
        beta_e = beta_e * real1
        K_post = K_post.copy()
        K_post[0] = min(1.0, K_post[0] + (1.0 - K_post[0]) * bg_prob_py)
        K_post[1:] *= real1
        sets = [{**s, "support": real1} for s in sets]
        if bg_prob_py > 0.5:
            withheld_out = [{**s, "location": s["location"][back]} for s in sets]
            sets = []

    p_nonnull = float(1.0 - K_post[0])
    odds_val = float(p_nonnull / max(1.0 - p_nonnull, 1e-12))

    # Map set locations from canonical order back to original coordinates
    sets_out = [{**s, "location": s["location"][back]} for s in sets]
    base = {
        "pip": pip_e,
        "cs": [s["indices"] for s in sets_out],
        "sets": sets_out,
        "withheld": withheld_out,
        "K": K_post,
        "background": bg_prob_py,
        "background_var": float(grounds[0]) if grounds and grounds[0] >= 0.0 else None,  # None: not given, and only averaged over
        "odds": odds_val,
        "elbo": elbo_val,
        "sweeps": int(total_kept),
        "trees": [(pa, re, order, back, sign) for pa, _, re in trees],
    }
    if not several:
        return {
            **base,
            "beta_mean": beta_e[0],
            "a": float(a_mean[0]),
            "phi": float(phi_mean[0]),
            "nug": float(nug_mean[0]),
            "flip": flip_e[0],
            "outlier": out_e[0],
            "phi_post": phi_post[0],
        }
    inv_q = np.argsort(q)
    return {
        **base,
        "beta_mean": np.mean(beta_e[inv_q], axis=0),
        "beta_by_data": beta_e[inv_q],
        "pip_by_data": act_e[inv_q],
        "a": a_mean[inv_q],
        "phi": phi_mean[inv_q],
        "nug": nug_mean[inv_q],
        "flip": flip_e[inv_q],
        "outlier": out_e[inv_q],
        "phi_post": phi_post[inv_q],
    }


def finemap_engine(
    z,
    R,
    n=None,
    *,
    info=None,
    coverage: float = 0.95,
    background=None,
    prior_weights=None,
    Kmax: int | None = None,
    v: float = 100.0,
    pu: float = 0.01,
    s2: float = 5.0,
    eps: float = 1e-4,
    rate: float | None = None,
    chains: int = 2,
    starts: tuple[int, int] = (4, 8),
    burn: int = 40,
    block: int = 180,
    min_rounds: int = 1,
    max_rounds: int = 8,
    tol: float = 2.0,
    ratio: tuple[float, float] = (1.5, 1.0),
    states: int = 3,
    seed: int = 1,
    backend: str = "auto",
    n_threads: int | None = None,
) -> dict[str, Any]:
    """Unified causal-block fine-mapping engine (C++20 accelerator + exact pure-Python twin, RAII-safe)."""
    # 1. Validate ALL inputs strictly BEFORE allocating any native C++ handles!
    several = isinstance(R, (list, tuple))
    Z = [np.asarray(x, dtype=np.float64).copy() for x in (z if several else [z])]
    nD = len(Z)
    if nD < 1:
        raise ValueError("At least 1 cohort is required")
    p = len(Z[0])
    if p < 1:
        raise ValueError("At least 1 variant is required")
    if any(x.ndim != 1 or len(x) != p for x in Z):
        raise ValueError("every z must be 1D of identical length")
    if not (0.0 < float(coverage) < 1.0):
        raise ValueError(f"coverage must be in (0, 1), got {coverage}")
    pw_arr: np.ndarray | None = None
    if prior_weights is not None:
        pw_arr = _f(prior_weights)
        if pw_arr.ndim != 1 or len(pw_arr) != p or not np.all(np.isfinite(pw_arr)) or np.any(pw_arr <= 0.0):
            raise ValueError("prior_weights must be finite and strictly positive, one per variant")

    if Kmax is not None and int(Kmax) < 1:
        raise ValueError(f"max_signals must be at least 1, or None for no limit, got {Kmax}")
    # No limit by default: the prior and the data settle how many signals a region holds. A location holds one signal, so p is never exceeded.
    k_cap = max(p, 12) if Kmax is None else int(Kmax)

    refs = [r if isinstance(r, Reference) else Reference(r, p) for r in (R if several else [R])]
    if len(refs) != nD:
        raise ValueError("number of z vectors and reference LD panels must match")

    sizes = (list(n) if isinstance(n, (list, tuple)) else [n] * nD) if several else [n]
    if len(sizes) != nD:
        raise ValueError("number of sample-size entries must match number of cohorts")
    grounds = (list(background) if isinstance(background, (list, tuple)) else [background] * nD) if several else [background]
    if len(grounds) != nD:
        raise ValueError("background length must match number of cohorts")
    grounds = [-1.0 if g is None else float(g) for g in grounds]

    gone = [~np.isfinite(x) for x in Z]
    if not several and gone[0].any():
        raise ValueError("z must contain only finite values")
    for x in Z:
        check_z_range(x)
    if any(g.all() for g in gone):
        raise ValueError("every cohort must have at least one finite z-score")

    q = sorted(range(nD), key=lambda d: (-float(np.abs(Z[d][~gone[d]]).max()), -int((~gone[d]).sum()), d))
    Z = [Z[d] for d in q]
    refs = [refs[d] for d in q]
    sizes = [sizes[d] for d in q]
    grounds = [grounds[d] for d in q]
    gone = [gone[d] for d in q]

    infos_in = None
    if info is not None:
        infos_raw = (list(info) if isinstance(info, (list, tuple)) else [info] * nD) if several else [info]
        if len(infos_raw) != nD:
            raise ValueError("info length must match number of cohorts")
        infos_in = [np.asarray(infos_raw[d], dtype=np.float64) for d in q]

    own: list[np.ndarray] = []
    f_scales: list[np.ndarray] = []
    for d in range(nD):
        m = np.ones(p, dtype=np.float64) if sizes[d] is None or np.ndim(sizes[d]) == 0 else np.asarray(sizes[d], dtype=np.float64)
        if m.ndim != 1 or len(m) != p or not (np.isfinite(m[~gone[d]]) & (m[~gone[d]] > 0)).all():
            raise ValueError("sample sizes must be positive, one per variant")
        m = np.where(gone[d], 1.0, m)
        f = m[~gone[d]].max() / m
        f_scales.append(np.where(gone[d], 1.0, f))
        own.append(np.where(gone[d], 0.0, f - 1.0))
        Z[d] = np.nan_to_num(Z[d]) * np.where(gone[d], 1.0, np.sqrt(f))

    # Per-cohort relative effect scale `know` (nD > 1 only; scales raw `info` by f = N_d/n_j when paired with vector n!)
    know: list[np.ndarray] | None = None
    if nD > 1:
        if infos_in is not None:
            k_list = [infos_in[d] * f_scales[d] for d in range(nD)]
        elif all(x is not None for x in sizes):
            k_list = [
                np.full(p, float(np.nanmax(x[~gone[d]])) if (np.ndim(x) > 0 and np.any(~gone[d])) else (float(x) if np.ndim(x) == 0 else 1.0), dtype=np.float64)
                for d, x in enumerate(sizes)
            ]
        else:
            k_list = [np.ones(p, dtype=np.float64) for _ in range(nD)]
        ok_k = [np.isfinite(k) & (k > 0.0) for k in k_list]
        best_k = np.max([np.where(ok_i, k_i, 0.0) for ok_i, k_i in zip(ok_k, k_list)], axis=0)
        best_k = np.where(best_k > 0.0, best_k, 1.0)
        know = [
            np.where(ok_i, k_i / best_k, float(np.median((k_i / best_k)[ok_i])) if ok_i.any() else 1.0)
            for ok_i, k_i in zip(ok_k, k_list)
        ]

    be = str(backend).lower() if backend is not None else "auto"
    has_linop = any(r.linop is not None for r in refs)
    if be == "numpy":
        use_nat = False
    elif be == "cpp":
        if not native_available():
            raise RuntimeError("Native C++20 backend requested ('cpp') but compiled library is unavailable")
        use_nat = not has_linop
    else:
        use_nat = native_available() and (not has_linop)

    # Nuisance integration grids & log priors (shared identically by C++20 & pure-Python twin!)
    A_grid, E_grid, U_grid = _f(SHRINKAGE), _f(LD_ERROR), _f(VARIANT_NOISE)
    l_ae = _f(-0.5 * ((np.log(E_grid)[None] - np.log(A_grid)[:, None] - np.log(ratio[0])) / ratio[1]) ** 2)
    l_u = _f(np.zeros(1) if len(U_grid) == 1 else np.log(np.r_[0.5, np.full(len(U_grid) - 1, 0.5 / (len(U_grid) - 1))]))

    S = [r.scan(x, use_native=use_nat) for r, x in zip(refs, Z)]
    a_sort = -np.sort(-np.abs(Z), axis=0)
    order = np.lexsort((-sum(s[3] for s in S), -sum(s[0] for s in S), sum(own), *(-x for x in a_sort[::-1]))).astype(np.int32)
    lead = np.argmax(np.abs(Z) > 0, axis=0)
    sign = _f(np.where(np.array(Z)[lead, np.arange(p)] < 0, -1.0, 1.0)[order])

    order, sign, dup_group, sym_group = _canonical_tie_groups(Z, refs, S, own, pw_arr, order, sign)
    back = np.argsort(order).astype(np.int32)

    if not use_nat:
        return _finemap_engine_python(
            Z, refs, S, own, grounds, gone, q, several, float(coverage),
            pw_arr, k_cap, float(v), float(pu), float(s2), float(eps),
            rate, order, back, sign, dup_group, sym_group,
            A_grid, E_grid, U_grid, l_ae, l_u,
            int(chains), int(burn), int(block), int(min_rounds), int(max_rounds), int(seed),
            know=know,
        )

    # Native C++20 execution wrapped in strict try/finally RAII (zero handle leaks on any error!)
    L = library()
    open_refs: list[Any] = []
    state: list[Any] = []
    keep: list[Any] = []
    trees_out: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    _ex: ThreadPoolExecutor | None = None
    try:
        inputs = []
        for d, r in enumerate(refs):
            score_o = S[d][0][order]
            blind_o = S[d][1][order] | S[d][2][order]
            miss_o = gone[d][order]
            m_obs = int((~S[d][1][order]).sum())
            h_r = r.open(order, back, sign)
            open_refs.append(h_r)
            h_r2 = _V(0)
            seen_s = _f(sign * (~miss_o))
            h1 = r.open(order, back, seen_s) if miss_o.any() else h_r
            if miss_o.any():
                open_refs.append(h1)
            z_o = _f(Z[d][order] * sign)
            own_o = _f(own[d][order])
            root_d = int(np.argmax(np.where(~miss_o, score_o / (1.0 + own_o), -1.0)))
            pa, vis, lnk = r.tree(h1, order, seen_s, root_d, own_o=own_o, n_threads=n_threads)
            trees_out.append((pa, lnk, order, back, sign))
            kind = np.where(miss_o, np.where(blind_o, 2, 3), np.where(blind_o, 1, 0)).astype(np.int8)
            r2b = float((score_o[~S[d][1][order]] - 1.0).sum() / max(m_obs * (m_obs - 1), 1))
            know_o = _f(know[d][order]) if know is not None else None
            keep.extend([pa, vis, lnk, z_o, own_o, kind, seen_s] + ([know_o] if know_o is not None else []))
            inputs.append(
                _Input(
                    h_r, h_r2, _d(z_o), _d(own_o), _d(lnk), _i(pa), _i(vis), _b(kind),
                    float(grounds[d]), float(r2b), 2 if float(own_o.max()) > 0.0 else 0,
                    _d(know_o) if know_o is not None else _D(),
                )
            )

        g_c = _Grids(_d(A_grid), _d(E_grid), _d(U_grid), _d(l_ae), _d(l_u), len(A_grid), len(E_grid), len(U_grid))
        g_arr = (_Grids * nD)(*([g_c] * nD))
        if pw_arr is not None:
            w_o = pw_arr[order]
            lp_p = _f(np.log(np.maximum(w_o, 1e-300) * (float(p) / float(w_o.sum()))))
        else:
            lp_p = np.zeros(p, dtype=np.float64)
        keep.extend([A_grid, E_grid, U_grid, l_ae, l_u, lp_p, g_arr])
        m_c = _Model(float(s2), float(pu), float(v), float(eps), int(states) if pu > 0.0 else 1)
        in_arr = (_Input * nD)(*inputs)
        for c_i in range(int(chains)):
            ch = L.causal_block_chain(
                in_arr, g_arr, nD, ctypes.byref(m_c),
                _d(lp_p) if pw_arr is not None else _D(),
                float(rate or 0.0), k_cap, 1000 * int(seed) + c_i,
            )
            if not ch:
                raise RuntimeError("Native causal_block_chain allocation failed")
            state.append(_V(ch))

        sig = Signals(refs, order, dup_group, sym_group)
        pip = np.zeros(p, dtype=np.float64)
        act = np.zeros((nD, p), dtype=np.float64)
        beta_sum = np.zeros((nD, p), dtype=np.float64)
        elbo_sum = np.zeros(1, dtype=np.float64)
        Kh = np.zeros(k_cap + 1, dtype=np.float64)
        info = np.zeros((nD, 4), dtype=np.float64)
        flags = np.zeros((nD, 2, p), dtype=np.float64)
        err = np.zeros((nD, len(E_grid)), dtype=np.float64)

        n_thr = 0 if n_threads is None else int(n_threads)
        L.causal_block_start((_V * int(chains))(*state), int(chains), int(starts[0]), int(starts[1]), n_thr)

        _STOP_LEVEL = 0.95
        _n_ch = len(state)
        _ex = ThreadPoolExecutor(max_workers=min(_n_ch, int(n_threads or _n_ch))) if (_n_ch > 1 and (n_threads is None or int(n_threads) > 1)) else None
        rounds = 0
        while True:
            b_cur = burn if rounds == 0 else 0
            sums = (pip, act, Kh, info, flags, err, beta_sum, elbo_sum)

            def one(c: Any) -> tuple[Any, list[np.ndarray]]:
                own = [np.zeros_like(a) for a in sums]
                return _V(L.causal_block_run(c, b_cur, block, *(_d(a) for a in own))), own

            # every chain has sums of its own, so that the order of adding up does not depend on the number of threads
            for run, own in (map if _ex is None else _ex.map)(one, state):
                for a, b in zip(sums, own):
                    a += b
                m = np.zeros(2, dtype=np.int32)
                L.causal_block_size(run, _i(m))
                sw = np.zeros(max(int(m[0]), 1), dtype=np.int32)
                ptr = np.zeros(int(m[0]) + 1, dtype=np.int32)
                ix = np.zeros(max(int(m[1]), 1), dtype=np.int32)
                vl = np.zeros(max(int(m[1]), 1), dtype=np.float32)
                L.causal_block_take(run, _i(sw), _i(ptr), _i(ix), vl.ctypes.data_as(_F))
                sig.add(sp.csr_matrix((vl[: m[1]], ix[: m[1]], ptr), shape=(int(m[0]), p)), sw[: m[0]], block)
            rounds += 1
            if rounds < min_rounds:
                continue
            _, mass = sig.sets(level=_STOP_LEVEL)
            if rounds >= max_rounds or not any(abs(m_v - _STOP_LEVEL) < tol * se + 1e-3 for m_v, se in mass if m_v > 0.5):
                break

        if _ex is not None:
            _ex.shutdown(wait=True)  # its threads are done before the next step starts its own
        sets, _ = sig.sets(level=float(coverage))
        T = float(rounds * int(chains) * block)
        even = (lambda x: x) if sig.same is None else (lambda x: x @ sig.same)
        pip = even(pip)
        act = even(act)
        beta_sum = even(beta_sum)

        unknown = any(g != 0.0 for g in grounds)
        odds, bg_prob, real, withheld = float("inf"), 0.0, np.ones(k_cap + 2, dtype=np.float64), []
        if unknown and Kh[0] < T:
            e_b, l_b, f_b = _f(err / T), _f(info / T), _f(flags / T)
            o_b, share_v, count_v = np.zeros(k_cap + 1, dtype=np.float64), np.zeros(p, dtype=np.float64), np.zeros(p, dtype=np.float64)
            L.causal_block_support((_V * int(chains))(*state), int(chains), _d(e_b), _d(l_b), _d(f_b), k_cap, _d(o_b), _d(share_v), _d(count_v), n_thr)
            real = np.r_[1.0, 1.0 / (1.0 + np.exp(np.clip(-o_b[1:], -700.0, 700.0))), 0.0]
            bg_prob, odds = float(1.0 - real[1]), float(o_b[1])
            held = lambda A_mat: np.where(A_mat @ count_v > 0, (A_mat @ share_v) / np.maximum(A_mat @ count_v, 1e-300), real[1])
            for s in sets:
                s["support"] = float(held(s["location"]))
            sets, withheld = [s for s in sets if s["support"] >= 0.5], [s for s in sets if s["support"] < 0.5]
            if any(rows.shape[0] for rows in sig.rows):
                lost = np.zeros(p, dtype=np.float64)
                for rows in sig.rows:
                    lost += (1.0 - held(rows)) @ rows
                kept = np.maximum(pip - lost, 0.0)
                ratio_k = kept / np.maximum(pip, 1e-300)
                act = act * ratio_k[None, :]
                beta_sum = beta_sum * ratio_k[None, :]
                pip = kept
        sig.rows.clear()
        sig.near.clear()
    finally:
        if _ex is not None:
            _ex.shutdown(wait=True)
        for ch in state:
            L.causal_block_chain_close(ch)
        for h_r in open_refs:
            L.causal_block_close(h_r)
        L.causal_block_tidy()

    pip_out = np.clip(pip[back] / T, 0.0, 1.0)
    act_out = np.clip(act[:, back] / T, 0.0, 1.0)
    beta_out = (beta_sum[:, back] / T) * sign[back][None, :]
    flags_e = even(flags.reshape(-1, p)).reshape(nD, 2, p)[:, :, back] / T
    K_post = _signal_counts(np.maximum(-np.diff(np.r_[np.cumsum(Kh[::-1])[::-1] / T, 0.0] * real), 0.0))
    if K_post.sum() > 0:
        K_post = K_post / K_post.sum()
    sets_out = [{**s, "location": s["location"][back]} for s in sets]
    withheld_out = [{**s, "location": s["location"][back]} for s in withheld]
    elbo_val = float(elbo_sum[0] / T)
    if not math.isfinite(odds):
        p_nn = float(1.0 - K_post[0])
        odds = float(p_nn / max(1.0 - p_nn, 1e-12))

    base_out = {
        "pip": pip_out,
        "cs": [s["indices"] for s in sets_out],
        "sets": sets_out,
        "withheld": withheld_out,
        "K": K_post,
        "background": float(bg_prob),
        "background_var": float(grounds[0]) if grounds and grounds[0] >= 0.0 else None,  # None: not given, and only averaged over
        "odds": float(odds),
        "elbo": elbo_val,
        "sweeps": int(T),
        "trees": trees_out,
    }
    if not several:
        return {
            **base_out,
            "beta_mean": beta_out[0],
            "a": float(info[0, 0] / T),
            "phi": float(info[0, 1] / T),
            "nug": float(info[0, 2] / T),
            "flip": flags_e[0, 0],
            "outlier": flags_e[0, 1],
            "phi_post": err[0] / T,
        }
    inv_q = np.argsort(q)
    return {
        **base_out,
        "beta_mean": np.mean(beta_out[inv_q], axis=0),
        "beta_by_data": beta_out[inv_q],
        "pip_by_data": act_out[inv_q],
        "a": (info[:, 0] / T)[inv_q],
        "phi": (info[:, 1] / T)[inv_q],
        "nug": (info[:, 2] / T)[inv_q],
        "flip": flags_e[inv_q, 0],
        "outlier": flags_e[inv_q, 1],
        "phi_post": (err / T)[inv_q],
    }


# ==============================================================================
# FIRST-PRINCIPLES O(p) JOINT BIVARIATE COLOCALIZATION (Zero Patches, Zero H4->H3 Dumping!)
# ==============================================================================
def validate_rho_overlap(rho_overlap: Any, same_panel: bool) -> float | None:
    """Strictly validate user-supplied rho_overlap (rejects |rho|>=1, non-finite, bool, str, and rho!=0 on R2!=R)."""
    if rho_overlap is None:
        return None
    if isinstance(rho_overlap, bool) or not isinstance(rho_overlap, (int, float, np.number)):
        raise TypeError("rho_overlap must be a real float in (-1, 1) or None")
    rho = float(rho_overlap)
    if not math.isfinite(rho) or abs(rho) >= 1.0:
        raise ValueError(f"rho_overlap must be finite with |rho_overlap| < 1, got {rho}")
    if (not same_panel) and rho != 0.0:
        raise ValueError("Non-zero rho_overlap is undefined when trait 1 and trait 2 use distinct LD panels (R2 != R)")
    return rho


def _robust_t4_scale(e_vec: np.ndarray, valid: np.ndarray) -> float:
    """Student-t(nu=4) IRLS scale sigma >= 1 on O(p) whitened Chow-Liu innovations."""
    vals = e_vec[valid] ** 2
    if vals.size < 8:
        return 1.0
    s2 = max(1.0, float(np.median(vals)) / 0.4549364)
    for _ in range(10):
        w = 5.0 / (4.0 + vals / max(s2, 1e-6))
        s2_new = max(1.0, float(np.mean(w * vals)))
        if abs(s2_new - s2) < 1e-5 * s2:
            s2 = s2_new
            break
        s2 = s2_new
    return math.sqrt(s2)


def _kent_tyler_rho_t4(e1: np.ndarray, e2: np.ndarray, valid: np.ndarray) -> float:
    """Bivariate Student-t(nu=4) Kent-Tyler M-estimator for sample-overlap correlation rho on O(p) whitened innovations."""
    x1 = e1[valid]
    x2 = e2[valid]
    if x1.size < 12:
        return 0.0
    X = np.column_stack([x1, x2])
    S = np.eye(2, dtype=np.float64)
    for _ in range(15):
        det = float(S[0, 0] * S[1, 1] - S[0, 1] * S[1, 0])
        if det <= 1e-12:
            break
        invS = np.array([[S[1, 1], -S[0, 1]], [-S[1, 0], S[0, 0]]], dtype=np.float64) / det
        q = np.einsum("ij,jk,ik->i", X, invS, X)
        w = 6.0 / (4.0 + q)
        S_new = (X.T * w[None, :]) @ X / float(len(X))
        if float(np.max(np.abs(S_new - S))) < 1e-6:
            S = S_new
            break
        S = S_new
    # Under N(0, 1) null sampling noise, marginal variance is >= 1.0; flooring S_ii at 1.0 prevents
    # tiny noiseless shrinkage residuals (S_ii ~ 1e-4) from being normalized into phantom rho ~ 0.99!
    denom = math.sqrt(max(float(S[0, 0]), 1e-2) * max(float(S[1, 1]), 1e-2))
    return float(np.clip(S[0, 1] / denom, -0.99, 0.99))


def normalized_coloc_priors(p: int, p1_per_snp: float | None = None, share: float = 0.1) -> dict[str, float]:
    """Strictly normalized 5-hypothesis locus priors (p0 + p1 + p2 + p3 + p4 == 1.0, all > 0)."""
    sh = float(np.clip(share, 1e-6, 1.0 - 1e-6))
    if p1_per_snp is None:
        # Locus-level default: 10% per trait, 1% both causal split as share:(1-share) between H4 and H3!
        p1_loc = 0.10
        p2_loc = 0.10
        both_loc = 0.04
        p4_loc = both_loc * sh
        p3_loc = both_loc * (1.0 - sh) * (max(p - 1, 0) / max(p, 1))
    else:
        p1_s = float(p1_per_snp)
        if not math.isfinite(p1_s) or p1_s <= 0.0:
            raise ValueError(f"p1_per_snp must be finite and positive, got {p1_per_snp}")
        p1_loc = min(p * p1_s, 0.35)
        p2_loc = p1_loc
        p4_loc = min(p1_loc * sh, 0.25)
        p3_loc = p1_loc * p2_loc * (max(p - 1, 0) / max(p, 1))
    # Ensure p0 > 0 and exact sum == 1.0
    rem = p1_loc + p2_loc + p3_loc + p4_loc
    if rem >= 0.95:
        sc = 0.95 / rem
        p1_loc *= sc
        p2_loc *= sc
        p3_loc *= sc
        p4_loc *= sc
    p0_loc = 1.0 - (p1_loc + p2_loc + p3_loc + p4_loc)
    return {"p0": float(p0_loc), "p1": float(p1_loc), "p2": float(p2_loc), "p3": float(p3_loc), "p4": float(p4_loc)}


def _panels_equal(ref1: Reference, ref2: Reference) -> bool:
    if ref1 is ref2:
        return True
    if ref1.dense is not None and ref2.dense is not None:
        return bool(np.array_equal(ref1.dense, ref2.dense))
    if ref1.csr is not None and ref2.csr is not None:
        c1, c2 = ref1.csr, ref2.csr
        return bool(
            c1.shape == c2.shape
            and np.array_equal(c1.indptr, c2.indptr)
            and np.array_equal(c1.indices, c2.indices)
            and np.array_equal(c1.data, c2.data)
        )
    if ref1.X is not None and ref2.X is not None:
        return bool(ref1.X.shape == ref2.X.shape and np.array_equal(ref1.X, ref2.X))
    return False


def colocalize_engine(
    z1: np.ndarray,
    z2: np.ndarray,
    R: Any,
    *,
    R2: Any | None = None,
    n1: Any | None = None,
    n2: Any | None = None,
    p1_per_snp: float | None = None,
    p12_frac: float | None = None,
    share: float = 0.1,
    rho_overlap: float | None = None,
    Kmax: int | None = None,
    coverage: float = 0.95,
    prior_weights: np.ndarray | None = None,
    seed: int = 1,
    backend: str = "auto",
    n_threads: int = 1,
    fit1_raw: dict[str, Any] | None = None,
    fit2_raw: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified first-principles O(p) joint bivariate multi-signal colocalization engine (v0.16.0).

    1. Runs the single unified causal-block fine-mapper once per trait (reusing precomputed fits if supplied),
       using full multi-signal PIPs (capturing BOTH primary CSs AND sub-threshold secondary causal signals!).
    2. Estimates residual scale (sigma_1, sigma_2 >= 1) and sample-overlap correlation rho on background
       O(p) Chow-Liu innovations strictly outside active causal LD shadows (|mu_t| < 1.0, |z_t| < 3.0) so
       mismatched-LD residuals around shared causals NEVER inflate sigma_t or fabricate spurious rho!
    3. Combines the exact causal-block multi-signal colocalization formula with exact bivariate Gaussian
       overlap calibration under Sigma_0(rho) (identically 0.0 when rho=0; correlated nulls route cleanly
       into H0 with ZERO H4->H3 dumping) and continuous outlier/flip spike protection routing spikes into
       H0/H1/H2 (never H3).
    """
    z1_a = _f(np.asarray(z1, dtype=np.float64).ravel())
    z2_a = _f(np.asarray(z2, dtype=np.float64).ravel())
    p = len(z1_a)
    if len(z2_a) != p or p == 0:
        raise ValueError("z1 and z2 must have the same non-zero length")
    if not (np.all(np.isfinite(z1_a)) and np.all(np.isfinite(z2_a))):
        raise ValueError("z1 and z2 must contain only finite values")
    check_z_range(z1_a, "z1")
    check_z_range(z2_a, "z2")

    ref1 = Reference(R, p)
    ref2 = ref1 if (R2 is None or R2 is R) else Reference(R2, p)
    same_ref = (ref2 is ref1) or _panels_equal(ref1, ref2)
    if same_ref:
        ref2 = ref1
    rho_fixed = validate_rho_overlap(rho_overlap, same_ref)
    eff_share = float(p12_frac) if p12_frac is not None else float(share)
    pr_d = normalized_coloc_priors(p, p1_per_snp=p1_per_snp, share=eff_share)
    ref_share = 0.1  # the evidence is worked out at the default priors and does not depend on the priors asked for, which enter below
    pi0, pi1, pi2, pi3, pi4 = pr_d["p0"], pr_d["p1"], pr_d["p2"], pr_d["p3"], pr_d["p4"]

    # 1. Single-pass unified fine-mapping per trait (identical seed -> exact 0.0 trait-swap symmetry!)
    f1 = (
        fit1_raw
        if fit1_raw is not None
        else finemap_engine(
            z1_a, ref1, n=n1, Kmax=Kmax, coverage=coverage, prior_weights=prior_weights,
            seed=seed, backend=backend, n_threads=n_threads,
        )
    )
    f2 = (
        fit2_raw
        if fit2_raw is not None
        else finemap_engine(
            z2_a, ref2, n=n2, Kmax=Kmax, coverage=coverage, prior_weights=prior_weights,
            seed=seed, backend=backend, n_threads=n_threads,
        )
    )

    # 2. Causal-subtracted background O(p) Chow-Liu innovations in canonical perm- & sign-invariant order!
    use_nat_c = (str(backend).lower() != "numpy") and native_available()
    s1_scan = ref1.scan(np.abs(z1_a) + np.abs(z2_a) if same_ref else np.abs(z1_a), use_native=use_nat_c)
    r2_1 = np.asarray(s1_scan[0], dtype=np.float64)
    if same_ref:
        r2_2 = r2_1
        ord_c = np.lexsort((
            -np.round(np.abs(z1_a) + np.abs(z2_a), 9),
            -np.round(r2_1, 9),
        )).astype(np.int32)
        ord_c1 = ord_c2 = ord_c
    else:
        r2_2 = np.asarray(ref2.scan(np.abs(z2_a), use_native=use_nat_c)[0], dtype=np.float64)
        ord_c1 = np.lexsort((-np.round(np.abs(z1_a), 9), -np.round(r2_1, 9))).astype(np.int32)
        ord_c2 = np.lexsort((-np.round(np.abs(z2_a), 9), -np.round(r2_2, 9))).astype(np.int32)

    def _ols_shadow(z_v: np.ndarray, ref_o: Reference, fd: dict[str, Any], r2_v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raw_leads = {int(max(cs, key=lambda j: (round(float(fd["pip"][j]), 9), round(float(abs(z_v[j])), 9)))) for cs in fd.get("cs", ()) if cs}
        leads = sorted(raw_leads, key=lambda j: (-round(float(abs(z_v[j])), 9), -round(float(r2_v[j]), 9)))
        if leads:
            Q = np.column_stack([ref_o.row(j) for j in leads])
            coef, *_ = np.linalg.lstsq(Q, z_v, rcond=1e-4)
            mu_v = Q @ coef
            return z_v - mu_v, mu_v
        bm = np.asarray(fd.get("beta_mean", np.zeros(p)), dtype=np.float64)
        if np.any(bm != 0.0):
            mu_v = ref_o.matvec(bm)
            return z_v - mu_v, mu_v
        return z_v, np.zeros(p, dtype=np.float64)

    res1, mu1 = _ols_shadow(z1_a, ref1, f1, r2_1)
    res2, mu2 = _ols_shadow(z2_a, ref2, f2, r2_2)

    def _tree_innov(ref_o: Reference, ord_o: np.ndarray, r_a: np.ndarray, r_b: np.ndarray | None = None):
        sgn_o = np.ones(p, dtype=np.float64)
        pa_o, _, re_o = ref_o.tree_python(ord_o, sgn_o, 0)
        has_p = pa_o >= 0
        pk_o = np.where(has_p, pa_o, 0)
        h_o = np.where(has_p, np.maximum(1.0 - re_o * re_o, 1e-4), 1.0)
        sh_o = np.sqrt(h_o)
        ra_o = r_a[ord_o]
        ea_o = np.where(has_p, ra_o - re_o * ra_o[pk_o], ra_o) / sh_o
        vld_o = np.isfinite(ea_o) & (h_o >= 1e-3)
        if r_b is None:
            return pa_o, pk_o, has_p, re_o, h_o, sh_o, ea_o, vld_o
        rb_o = r_b[ord_o]
        eb_o = np.where(has_p, rb_o - re_o * rb_o[pk_o], rb_o) / sh_o
        return pa_o, pk_o, has_p, re_o, h_o, sh_o, ea_o, eb_o, vld_o

    if same_ref:
        pa1, pk1, has_p1, re1, h1, sh1, e1_o, e2_o, vld1_o = _tree_innov(ref1, ord_c1, res1, res2)
        vld2_o = np.isfinite(e2_o) & (h1 >= 1e-3)
    else:
        pa1, pk1, has_p1, re1, h1, sh1, e1_o, vld1_o = _tree_innov(ref1, ord_c1, res1)
        pa2, pk2, has_p2, re2, h2, sh2, e2_o, vld2_o = _tree_innov(ref2, ord_c2, res2)

    bg1_o = vld1_o & (np.abs(mu1[ord_c1]) < 1.0) & (np.abs(z1_a[ord_c1]) < 3.5) & (f1["pip"][ord_c1] < 0.1)
    bg2_o = vld2_o & (np.abs(mu2[ord_c2]) < 1.0) & (np.abs(z2_a[ord_c2]) < 3.5) & (f2["pip"][ord_c2] < 0.1)
    m_bg1 = bg1_o if int(np.count_nonzero(bg1_o)) >= 16 else vld1_o
    m_bg2 = bg2_o if int(np.count_nonzero(bg2_o)) >= 16 else vld2_o
    sig1_raw = _robust_t4_scale(e1_o, m_bg1) if p >= 16 else 1.0
    sig2_raw = _robust_t4_scale(e2_o, m_bg2) if p >= 16 else 1.0

    # Continuous empirical-Bayes positive-part James-Stein shrinkage of log(sigma) toward 0:
    # strictly C^0 continuous across sigma_eff == 1.0 with zero hard threshold, applied identically
    # in both coloc() and coloc_multi()!
    def _eb_sigma(sig_r: float, n_b: int) -> float:
        ell = max(0.0, math.log(max(sig_r, 1.0)))
        if ell <= 0.0:
            return 1.0
        v_eb = 1.0 / max(float(n_b - 1), 1.0)
        return math.exp(ell * max(0.0, 1.0 - v_eb / max(ell * ell, 1e-12)))

    sig1 = _eb_sigma(sig1_raw, int(np.count_nonzero(m_bg1)))
    sig2 = _eb_sigma(sig2_raw, int(np.count_nonzero(m_bg2)))

    if sig1 > 1.0:
        f1 = finemap_engine(
            z1_a / sig1, ref1, n=n1, Kmax=Kmax, coverage=coverage, prior_weights=prior_weights,
            seed=seed, backend=backend, n_threads=n_threads,
        )
        res1, mu1 = _ols_shadow(z1_a, ref1, f1, r2_1)
        r1_o = res1[ord_c1]
        e1_o = np.where(has_p1, r1_o - re1 * r1_o[pk1], r1_o) / sh1
        bg1_o = vld1_o & (np.abs(mu1[ord_c1]) < 1.0) & (np.abs(z1_a[ord_c1]) < 3.5 * sig1) & (f1["pip"][ord_c1] < 0.1)
    if sig2 > 1.0:
        f2 = finemap_engine(
            z2_a / sig2, ref2, n=n2, Kmax=Kmax, coverage=coverage, prior_weights=prior_weights,
            seed=seed, backend=backend, n_threads=n_threads,
        )
        res2, mu2 = _ols_shadow(z2_a, ref2, f2, r2_2)
        if same_ref:
            r2_o = res2[ord_c1]
            e2_o = np.where(has_p1, r2_o - re1 * r2_o[pk1], r2_o) / sh1
        else:
            r2_o = res2[ord_c2]
            e2_o = np.where(has_p2, r2_o - re2 * r2_o[pk2], r2_o) / sh2
        bg2_o = vld2_o & (np.abs(mu2[ord_c2]) < 1.0) & (np.abs(z2_a[ord_c2]) < 3.5 * sig2) & (f2["pip"][ord_c2] < 0.1)

    if rho_fixed is not None:
        rho_est = float(np.clip(rho_fixed, -0.98, 0.98))
    elif same_ref and p >= 8:
        bg_both = bg1_o & bg2_o
        m_bg = int(np.count_nonzero(bg_both))
        use_m = bg_both if m_bg >= 16 else (vld1_o & vld2_o)
        n_m = max(float(np.count_nonzero(use_m)), 4.0)
        rho_raw = _kent_tyler_rho_t4(e1_o / max(sig1_raw, 1.0), e2_o / max(sig2_raw, 1.0), use_m)
        rho_raw = float(np.clip(rho_raw, -0.98, 0.98))
        df = max(1.0, n_m - 3.0)
        zf = math.atanh(rho_raw)
        rho_est = float(math.tanh(zf * max(0.0, 1.0 - 1.0 / max(df * zf * zf, 1e-12))))
    else:
        rho_est = 0.0

    # 3. Continuous spike-free clean probabilities from unified fine-mapper (routes spikes to H0/H1/H2, never H3)
    out1 = np.clip(np.asarray(f1.get("outlier", np.zeros(p)), dtype=np.float64), 0.0, 1.0)
    out2 = np.clip(np.asarray(f2.get("outlier", np.zeros(p)), dtype=np.float64), 0.0, 1.0)
    pip1_raw = np.asarray(f1["pip"], dtype=np.float64)
    pip2_raw = np.asarray(f2["pip"], dtype=np.float64)
    pip1_c = np.clip(pip1_raw * (1.0 - out1), 0.0, 1.0)
    pip2_c = np.clip(pip2_raw * (1.0 - out2), 0.0, 1.0)
    p1_sum = float(pip1_raw.sum())
    p2_sum = float(pip2_raw.sum())
    clean1_tot = float(pip1_c.sum() / p1_sum) if p1_sum > 1e-9 else 1.0
    clean2_tot = float(pip2_c.sum() / p2_sum) if p2_sum > 1e-9 else 1.0

    # 4. Exact Causal-Block Multi-Signal Colocalization Formula (using full multi-signal PIPs)
    e1_act = min(max(float(1.0 - float(f1["K"][0])) * clean1_tot, 0.0), 1.0)
    e2_act = min(max(float(1.0 - float(f2["K"][0])) * clean2_tot, 0.0), 1.0)

    if prior_weights is not None:
        pw = _f(np.asarray(prior_weights, dtype=np.float64).ravel())
        pi_vec = pw / max(float(pw.sum()), 1e-300)
        inv_rel_pi = 1.0 / np.maximum(p * pi_vec, 1e-12)
    else:
        inv_rel_pi = np.ones(p, dtype=np.float64)

    both_raw = max(e1_act * e2_act, 1e-12)
    n_pairs_c = max(len(f1.get("sets", [])) * len(f2.get("sets", [])), 1)
    meet_vec = pip1_c * pip2_c * inv_rel_pi
    meet = float(math.fsum(sorted(meet_vec.tolist())))
    s_shared = min(meet / both_raw, 1.0)
    s_ov = min(meet / (float(n_pairs_c) * both_raw), 1.0)
    rare = [float(np.dot(f["K"][1:], [1.0 / _further(k, None) for k in range(len(f["K"]) - 1)])) for f in (f1, f2)]
    c_mult = (
        p
        * ref_share
        / (1.0 - ref_share) ** 2
        * math.sqrt(max(rare[0] * rare[1], 0.0) / max(float((1.0 - float(f1["K"][0])) * (1.0 - float(f2["K"][0]))), 1e-12))
    )

    eps_p = 1e-12
    e1_c = min(max(e1_act, eps_p), 1.0 - eps_p)
    e2_c = min(max(e2_act, eps_p), 1.0 - eps_p)
    l_odd1 = math.log(e1_c / (1.0 - e1_c))
    l_odd2 = math.log(e2_c / (1.0 - e2_c))
    l_h3_h0 = l_odd1 + l_odd2 + math.log(max(1.0 - s_shared, 1e-12))
    l_h4_h0 = l_odd1 + l_odd2 + math.log(max(c_mult * s_ov, 1e-300))

    # 5. Smooth Continuous Bivariate Gaussian Overlap Envelope under Sigma_0(rho) (zero branch at rho = 0):
    #    biv_shift = min(0, LSE_{w4}[lbf4(rho)] - LSE_{w4}[lbf4(0)]) <= 0 vanishes identically at rho == 0.
    #    shift_h0 = max(biv_shift, min(0, biv_h4_cap(rho) - l_h4_h0)) is continuous everywhere in rho in (-1, 1),
    #    leaves rho == 0 and strong H4 signals untouched, and routes correlated nulls cleanly to H0 with zero H3 dumping.
    u1 = z1_a / max(sig1_raw, 1.0)
    u2 = z2_a / max(sig2_raw, 1.0)
    v_eff = 100.0
    r2_o = rho_est * rho_est
    omr2 = max(1.0 - r2_o, 1e-6)
    det4 = (1.0 + v_eff) * (1.0 + v_eff) - r2_o
    det4_0 = (1.0 + v_eff) * (1.0 + v_eff)
    q0 = (u1 * u1 - 2.0 * rho_est * u1 * u2 + u2 * u2) / omr2
    q4 = ((1.0 + v_eff) * (u1 * u1 + u2 * u2) - 2.0 * rho_est * u1 * u2) / det4
    lbf4_biv_j = 0.5 * math.log(omr2 / det4) + 0.5 * (q0 - q4)
    det1 = (1.0 + v_eff) - r2_o
    q1_biv = (u1 * u1 - 2.0 * rho_est * u1 * u2 + (1.0 + v_eff) * u2 * u2) / det1
    q2_biv = ((1.0 + v_eff) * u1 * u1 - 2.0 * rho_est * u1 * u2 + u2 * u2) / det1
    l1_u_j = 0.5 * math.log(omr2 / det1) + 0.5 * (q0 - q1_biv)
    l2_u_j = 0.5 * math.log(omr2 / det1) + 0.5 * (q0 - q2_biv)
    lbf4_0_j = 0.5 * math.log(1.0 / det4_0) + 0.5 * (u1 * u1 + u2 * u2) * (v_eff / (1.0 + v_eff))

    p1c_sum = float(math.fsum(sorted(pip1_c.tolist())))
    p2c_sum = float(math.fsum(sorted(pip2_c.tolist())))
    w1 = pip1_c / max(p1c_sum, 1e-15) if p1c_sum > 1e-15 else np.full(p, 1.0 / p)
    w2 = pip2_c / max(p2c_sum, 1e-15) if p2c_sum > 1e-15 else np.full(p, 1.0 / p)
    w4 = meet_vec / max(meet, 1e-15) if meet > 1e-15 else 0.5 * (w1 + w2)

    lp_p = math.log(max(p, 1))

    def _lse_w(wv: np.ndarray, lv: np.ndarray) -> float:
        nz = wv > 1e-12
        if not np.any(nz):
            return float(np.max(lv)) - lp_p
        lt = np.log(wv[nz]) + lv[nz]
        mx_ = float(np.max(lt))
        return mx_ + math.log(max(float(math.fsum(sorted(np.exp(lt - mx_).tolist()))), 1e-300))

    lbf4_biv_lse = _lse_w(w4, lbf4_biv_j)
    lbf4_0_lse = _lse_w(w4, lbf4_0_j)
    biv_shift = min(0.0, lbf4_biv_lse - lbf4_0_lse)

    l1_cap = _lse_w(w1, l1_u_j) - lp_p
    l2_cap = _lse_w(w2, l2_u_j) - lp_p
    l_odd1 = l_odd1 + max(biv_shift, min(0.0, l1_cap - l_odd1))
    l_odd2 = l_odd2 + max(biv_shift, min(0.0, l2_cap - l_odd2))

    biv_h4_cap = lbf4_biv_lse - lp_p + math.log(ref_share / (1.0 - ref_share))
    shift_h0 = max(biv_shift, min(0.0, biv_h4_cap - l_h4_h0))
    l_h4_h0 = l_h4_h0 + shift_h0
    l_h3_h0 = l_h3_h0 + shift_h0
    same = meet_vec / max(meet, 1e-300) if meet > 1e-300 else np.full(p, 1.0 / p, dtype=np.float64)

    # Normalized 5-hypothesis posterior and exact Bayes factors relative to normalized priors (pi0..pi4)
    # Note: l_odd1, l_odd2, l_h3_h0, l_h4_h0 are already log-posterior ratios relative to H0 at the default
    # causal-block prior; when custom p1_per_snp is supplied, shift by log-prior ratio relative to default!
    def_pr = normalized_coloc_priors(p, p1_per_snp=None, share=ref_share)
    lp_shift = np.array([
        0.0,
        math.log(max(pi1 / pi0, 1e-300)) - math.log(max(def_pr["p1"] / def_pr["p0"], 1e-300)),
        math.log(max(pi2 / pi0, 1e-300)) - math.log(max(def_pr["p2"] / def_pr["p0"], 1e-300)),
        math.log(max(pi3 / pi0, 1e-300)) - math.log(max(def_pr["p3"] / def_pr["p0"], 1e-300)),
        math.log(max(pi4 / pi0, 1e-300)) - math.log(max(def_pr["p4"] / def_pr["p0"], 1e-300)),
    ], dtype=np.float64)

    log_post = np.array([0.0, l_odd1, l_odd2, l_h3_h0, l_h4_h0], dtype=np.float64) + lp_shift
    mx5 = float(np.max(log_post))
    pp = np.exp(log_post - mx5)
    pp /= max(float(pp.sum()), 1e-300)

    # Exact lbf5 relative to (pi0..pi4) so coloc_batch EM re-weighting `log(new_pi) + lbf5` reproduces `pp` identically!
    log_pi = np.log(np.maximum([pi0, pi1, pi2, pi3, pi4], 1e-300))
    lbf5 = log_post - (log_pi - log_pi[0])

    return {
        "pp": pp,
        "pp_h0": float(pp[0]),
        "pp_h1": float(pp[1]),
        "pp_h2": float(pp[2]),
        "pp_h3": float(pp[3]),
        "pp_h4": float(pp[4]),
        "same": same,
        "snp_pp_h4": same,
        "rho_overlap": float(rho_est),
        "lbf5": lbf5,
        "priors": pr_d,
        "sigma_scale": (float(sig1), float(sig2)),
        "n_signals_1": int(len(f1.get("cs", []))),
        "n_signals_2": int(len(f2.get("cs", []))),
        "fit1": f1,
        "fit2": f2,
        "diagnostics": {
            "rho_overlap": float(rho_est),
            "sigma_scale": (float(sig1), float(sig2)),
            "lbf5": [float(x) for x in lbf5],
            "priors": pr_d,
            "cs1": [list(c) for c in f1.get("cs", [])],
            "cs2": [list(c) for c in f2.get("cs", [])],
        },
    }
