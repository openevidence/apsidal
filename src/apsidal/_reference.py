"""Plain NumPy twin of the kernel: the formulas of METHOD.md written out with explicit matrices, no recursions, no caching, no short cuts. Used only to check causal_block.cpp."""

import numpy as np
from itertools import combinations, product
from math import comb, exp, factorial, log, pi, sqrt
from scipy.special import betaln, log_ndtr, ndtr

SQA, SQN = 6.0, 2.0  # E f^2 / (E f)^2 of panel shrinkage and of the share of its own noise that a variant carries


def skew(r):
    x = np.abs(r)
    return x * (1 - 0.5 * x) / (1 + x)


def logsum(x, axis=None):
    m = np.max(x, axis=axis, keepdims=True)
    return np.squeeze(m, axis) + np.log(np.exp(x - m).sum(axis))


def attenuated(z, m):
    """log of sqrt(2 pi) x density of z when its mean is f m with f uniform on (0, 1)"""
    if abs(m) < 0.05:
        return -0.5 * (z - 0.5 * m) ** 2
    a, b = min(z, z - m), max(z, z - m)
    a, b = (-b, -a) if a > 0 else (a, b)  # in the lower tail, where the logarithms are exact
    top, low = log_ndtr(b), log_ndtr(a)
    return 0.5 * log(2 * pi) + top + np.log1p(-np.exp(low - top)) - log(abs(m))


def filled(z, own, R, gap, status, eps=1e-5, most=8, least=1e-3):
    """a data set that did not measure some variants (gap) as one that did. Every gap is the weighted mean of measured variants that
    predicts it best: of the 8 x most variants in strongest LD with it those that together say most (at most `most`, each at least
    `least` of its variance), without outliers. Every weight has the sign of the variant's LD with the gap, for differences of near copies
    hold little else than the errors of the LD: the variant that would get the other sign most clearly is left out, until there is none.
    Scaled to variance 1. Returns z-scores (flipped alleles turned over), noise, LD, the share of the information on a gap that is left,
    and the variant closest to each gap"""
    p, W, share, closest = len(z), np.diag(np.where(gap, 0.0, 1.0)), np.where(gap, 0.0, 1.0), np.full(len(z), -1)
    z = np.where(status == 1, -z, z)
    for j in np.flatnonzero(gap):
        o = sorted((i for i in range(p) if not gap[i] and R[i, j] != 0), key=lambda i: (-abs(R[i, j]), i))[: 8 * most]
        use = []
        while len(use) < most:  # what every candidate adds to those in use
            A = np.linalg.inv(R[np.ix_(use, use)]) if use else np.zeros((0, 0))
            left = {i: 1 - R[i, use] @ A @ R[use, i] for i in o if i not in use}
            new = {i: R[i, j] - R[i, use] @ A @ R[use, j] for i in left}
            adds = {i: new[i] ** 2 / h for i, h in left.items() if h > 1e-3 and new[i] * R[i, j] > 0}
            if not adds or max(adds.values()) <= least:
                break
            use.append(max(adds, key=lambda i: adds[i]))
        closest[j] = use[0] if use else -1
        use = [i for i in use if status[i] != 2]
        while use:
            G, r = R[np.ix_(use, use)], R[use, j]
            w = np.linalg.solve(G + np.diag(own[use] + eps), r)
            if min(w * np.sign(r)) >= 0:
                break
            use.pop(int(np.argmin(w * np.sign(r))))
        if not use:
            continue
        W[j, use] = w / sqrt(w @ G @ w)
        share[j] = min((w @ r) ** 2 / (w @ G @ w), 1)
    R2 = W @ R @ W.T
    np.fill_diagonal(R2, 1)
    return W @ z, (W * W) @ own, R2, share, closest


def predictor(j, parent, visit, out):
    """the variant that predicts j: its parent in the tree. If that is an outlier, everything that hangs on it, directly or through
    other outliers, is put in the order in which the tree was built (visit); the first one takes the outlier's place, the others
    hang on the first"""

    def hangs(x, k):
        x = parent[x]
        while x >= 0 and out[x] and x != k:
            x = parent[x]
        return x == k

    k = parent[j]
    while k >= 0 and out[k]:
        first = min((x for x in range(len(parent)) if not out[x] and hangs(x, k)), key=lambda x: list(visit).index(x))
        if first != j:
            return first
        k = parent[k]
    return k


def state(z, R, g, tree, blind, status, own, v, nest=False):
    """residuals and innovations of all variants given the z-scores at g. tree: parent of every variant, order in which the tree was
    built; blind: variants without an innovation (the reference says nothing about them, or they were not measured); status: 0 clean, 1
    flipped, 2 outlier; own: noise a variant has because fewer people were measured, N/n - 1; v: prior variance of an effect (one number,
    or one per variant)"""
    p, g = len(z), np.asarray(g, int)
    v = np.broadcast_to(v, p)[g]
    z = np.where(status == 1, -z, z)
    Rg, G = R[:, g], R[np.ix_(g, g)]
    A = np.linalg.inv(G) if len(g) else np.zeros((0, 0))
    w = A @ z[g]
    T = float(z[g] @ w)
    V = Rg @ A
    mu = Rg @ w
    k = z - mu
    h = np.maximum(1 - (Rg * V).sum(1), 0)
    q = skew(Rg) @ (w * w)
    b = 1 - h + (V * V).sum(1)
    bo = np.zeros(p) if nest else (V * V) @ own[g]
    C = R - V @ Rg.T  # C: covariance of the residuals
    if nest:
        E0 = R * np.minimum(own[:, None], own[None, :])
        Eg = E0[:, g]
        Ex = E0 - V @ Eg.T - Eg @ V.T + V @ E0[np.ix_(g, g)] @ V.T
        xx = np.maximum(np.diag(Ex), 0.0)
    else:
        Ex = None
        xx = own.copy()
    Av = np.linalg.inv(G + np.diag(1 / np.maximum(v, w * w))) if len(g) else A
    kv = z - Rg @ (Av @ z[g])
    hv = np.maximum(1 - (Rg * (Rg @ Av)).sum(1), h)  # the same with effects of finite variance
    e = {}
    for j in range(p):
        if j in g or blind[j] or status[j] == 2:
            continue
        i = predictor(j, *tree, status == 2)
        if i < 0 or i in g or blind[i] or ((h[i] + xx[i]) if nest else h[i]) < 1e-4:
            e[j] = (-1, 0.0, k[j], h[j], xx[j] if nest else (own[j] + bo[j]), 0.0 if nest else bo[j], "top")
            continue
        bx = C[j, i] / h[i] if h[i] >= 1e-4 else 0.0
        hj = max(h[j] - bx * C[j, i], 0.0)
        if nest:
            Xji = float(Ex[j, i])
            be = (C[j, i] + Xji) / (h[i] + xx[i])
            c = V[j] - be * V[i]
            o1 = max(h[j] + xx[j] - be * (C[j, i] + Xji) - hj, 0.0)
            e[j] = (i, be, k[j] - be * k[i], hj, o1, 0.0, c)
        else:
            be = bx
            c = V[j] - be * V[i]
            sig = float((c * c) @ own[g])
            e[j] = (i, be, k[j] - be * k[i], hj, own[j] + be * be * own[i] + sig, sig, c)
    return dict(z=z, g=g, T=T, w=w, V=V, mu=mu, k=k, h=h, q=q, b=b, bo=bo, C=C, Ex=Ex, xx=xx, e=e, kv=kv, hv=hv, own=own, nest=nest)


def loads(s, R, s2):
    """per innovation: index, predictor, weight, value, sampling share, LD-error load, shrinkage load, square of the explained part, own noise of all variants involved, of the signals only"""
    o = []
    for j, (i, be, d, hj, o1, o2, c) in s["e"].items():
        if i < 0:
            o.append((j, i, be, d, hj, hj * (s["T"] + s2 * s["q"][j]), s["b"][j], s["mu"][j] ** 2, o1, o2))
        else:
            o.append(
                (
                    j,
                    i,
                    be,
                    d,
                    hj,
                    hj * (s["T"] + s2 * s["q"][j] + (s["k"][i] ** 2 / s["h"][i] * (1 + s2 * skew(R[j, i])) if s["h"][i] >= 1e-4 else 0.0)),
                    1 - hj + be * be + c @ c,
                    (s["z"][j] - d) ** 2,
                    o1,
                    o2,
                )
            )
    return o


def loglik(L, a, phi, nug, eps):
    """log likelihood of the innovations"""
    t = 0.0
    for j, i, be, d, hj, l, sh, m2, o1, o2 in L:
        v = hj + o1 + phi * l + (a + nug) * sh + (SQA * a * a + 0.5 * SQN * nug * nug) * m2 + eps
        t += log(v) + d * d / v
    return -0.5 * t


def factors(z, R, g, tree, blind, status, own, a, nug, grid, lp, s2, pu, v, eps, r2bar, gap=None, nest=False):
    """log Bayes factor of one more signal at every variant, averaged over the LD-error level (-inf where there cannot be one; 0 where
    nothing is known). gap: variants that were not measured, filled()"""
    p = len(z)
    gap = np.zeros(p, bool) if gap is None else gap
    v = np.broadcast_to(v, p)
    s = state(z, R, g, tree, blind | gap, status, own, v, nest=nest)
    L = loads(s, R, s2)
    ll = np.array([loglik(L, a, f, nug, eps) for f in grid]) + lp
    W = np.exp(ll - logsum(ll))
    K = len(s["g"])
    c0 = s["hv"] + s["bo"] + a * s["b"] + SQA * a * a * s["mu"] ** 2 + eps + nug * (s["b"] - 1)
    c1 = s["h"] * (s["T"] + s2 * s["q"])
    noise = (s['xx'] if nest else own) + nug + 0.25 * SQN * nug * nug * s['z'] ** 2
    if K and r2bar > 0:
        f_bar = float(np.sum(W * grid))
        TT_v = float(s["T"])
        tr2 = TT_v * r2bar
        mis = float(a) + f_bar
        w_sq = (mis * mis) / (mis * mis + r2bar * r2bar)
        qm = min(max(float(r2bar), 1e-6), 0.5)
        l1m, lqm = log(1.0 - qm), log(qm)
        ow_u = s["xx"] if nest else own
        in_g = np.zeros(p, dtype=bool)
        if len(g):
            in_g[list(g)] = True
        u_mask = blind & (~in_g) & (status != 2)
        zz_u = s["z"]
        vi = 1.0 + ow_u + float(nug) + f_bar * TT_v
        vp = 1.0 + ow_u + float(nug) + TT_v
        lg = -0.5 * (np.log(vp / vi) + (zz_u * zz_u) * (1.0 / vp - 1.0 / vi))
        t1 = lqm + lg
        mx = np.maximum(l1m, t1)
        lm_all = np.where(u_mask, mx + np.log(np.exp(l1m - mx) + np.exp(t1 - mx)), 0.0)
        sum_lm = float(np.sum(lm_all))
        ll_j = np.clip(sum_lm - lm_all, -40.0, 40.0)
        num = w_sq * np.exp(ll_j)
        w_j = num / ((1.0 - w_sq) + num)
        c0 = np.where(blind, 1.0 + eps + w_j * tr2, c0)
        c1 = np.where(blind, (1.0 - w_j) * TT_v, c1)
    y2, ne = s["kv"] ** 2, noise.copy()
    if (nug > 0 or own.max() > 0) and L:  # what the tree neighbours say about a variant, as one equivalent observation
        f = float(W @ grid)
        ix = [x[0] for x in L]
        pos = {j: n for n, j in enumerate(ix)}
        m = len(ix)
        Bm = np.zeros((m, m))
        Wd = np.zeros(m)
        Rm_e = np.zeros((m, m))
        Qd_e = np.zeros(m)
        for n, (j, i, be, d, hj, l, sh, m2, o1, o2) in enumerate(L):
            if nest:
                bx = s["C"][j, i] / s["h"][i] if (i >= 0 and s["h"][i] >= 1e-4) else 0.0
                Wd[n] = max(hj + f * l + a * sh + SQA * a * a * m2 + eps, 1e-7)
                if i >= 0:
                    Bm[n, pos[i]] = bx
                    Xji = float(s["Ex"][j, i])
                    r_e = Xji / s["xx"][i] if s["xx"][i] > 1e-12 else 0.0
                    Rm_e[n, pos[i]] = r_e
                    Qd_e[n] = max(s["xx"][j] - r_e * Xji, 0.0) + 1e-9
                else:
                    Qd_e[n] = s["xx"][j] + 1e-9
            else:
                Wd[n] = max(hj + o2 + f * l + a * sh + SQA * a * a * m2 + eps + nug * (sh - 1 - be * be), 1e-7)
                if i >= 0:
                    Bm[n, pos[i]] = be
        J = np.linalg.inv(np.eye(m) - Bm)
        P = J @ np.diag(Wd) @ J.T
        if nest:
            Jr = np.linalg.inv(np.eye(m) - Rm_e)
            Q_mat = Jr @ np.diag(Qd_e) @ Jr.T
            N_mat = Q_mat + np.diag(nug + 0.25 * SQN * nug * nug * s["z"][ix] ** 2 + 1e-7)
        else:
            N_mat = np.diag(noise[ix] + 1e-9)
        k = s["kv"][ix]
        S = np.linalg.inv(P + N_mat)
        mean = P @ S @ k
        post = 1 / (np.diag(P) - np.einsum("ij,jk,ki->i", P, S, P))
        pr = np.maximum(post - 1 / np.diag(P), 1e-9)
        y2[ix] = (mean * post / pr) ** 2
        ne[ix] = 1 / pr
    o = np.full(p, -np.inf)
    for j in range(p):
        if v[j] == 0 or gap[j] and status[j] == 2:
            o[j] = 0
            continue
        if s["h"][j] < 1e-3 or j in s["g"] or status[j] == 2:
            continue
        va = 1 + own[j]
        f_ = min(max(s["z"][j] * s["mu"][j] / (s["mu"][j] ** 2 + 1), 0), 1)
        sd = sqrt(va - f_ * f_ * (1 - s["h"][j]))
        v1 = va + v[j] + s["mu"][j] ** 2 / 12
        wrong = log(pu) if K else -np.inf  # the reference is wrong about this variant: without and with a signal
        w0 = wrong + attenuated(s["z"][j] / sd, s["mu"][j] / sd) - log(sd)
        w1 = wrong - 0.5 * (s["z"][j] - 0.5 * s["mu"][j]) ** 2 / v1 - 0.5 * log(v1)
        t = []
        for f, w in zip(grid if K else grid[:1], W if K else [1.0]):
            x = max(c0[j] + (f if K else 0) * c1[j], 1e-6)
            vj = max(v[j], y2[j])
            q = vj * s["hv"][j] ** 2 / (x + ne[j])
            bf = 0.5 * log(v[j] / (vj * (1 + q))) + 0.5 * y2[j] / (x + ne[j]) * q / (1 + q)
            right = log(1 - pu if K else 1) - 0.5 * s["k"][j] ** 2 / (x + noise[j]) - 0.5 * log(x + noise[j])
            t.append(log(max(w, 1e-300)) + np.logaddexp(right + bf, w1) - np.logaddexp(right, w0))
        o[j] = logsum(np.array(t))
    return o


def subsets(x):
    """x: log Bayes factor of one signal in each data set. (log of the mean over the non-empty subsets in which it may act, every size equally likely; probability of acting in each data set)"""
    n = len(x)
    S = [c for k in range(1, n + 1) for c in combinations(range(n), k)]
    l = np.array([sum(x[d] for d in c) - log(n * comb(n, len(c))) for c in S])
    m = logsum(l)
    return float(m), np.array([sum(exp(y - m) for y, c in zip(l, S) if d in c) for d in range(n)])


def evidence(z, R, g, post, a, nug, grid, ground=None, s2=5.0, v=100.0, pu=0.01, eps=1e-5, phi=0.0, own=None, gap=None):
    """log evidence of the first m = 0 .. K signals of g in a region that may also hold a polygenic background: exact eigenvectors,
    explicit matrices. post: posterior of the LD-error level (grid); a, phi, nug: mean levels; ground: variance of the background per
    variant, if known; own: noise of its own of every variant; gap: variants
    that were not measured, filled(): they can carry signals, but leading directions and background are those of the measured ones"""
    p, g, K = len(z), np.asarray(g, int), len(g)
    own = np.zeros(p) if own is None else np.asarray(own, float)
    v = np.broadcast_to(v, p)[g]
    seen = np.arange(p) if gap is None else np.flatnonzero(~gap)
    lam, U = np.linalg.eigh(R[np.ix_(seen, seen)])
    p = len(seen)
    lb = float((lam**2).sum() / p)
    sizes = (0, 0.1, 0.2, 0.5, 1, 2, 4, 8, 15, 30) if ground is None else (ground * lb,)
    keep = lam >= lb / max(30, *sizes)
    lam, U = lam[keep], U[:, keep]
    G, R2, zg, og = R[np.ix_(g, g)], R[np.ix_(g, seen)] @ R[np.ix_(seen, g)], z[g], own[g]
    y, noise = U.T @ z[seen] / np.sqrt(lam), (a + nug + (U * U).T @ own[seen]) / lam
    F = U.T @ R[np.ix_(seen, g)] / np.sqrt(lam)[:, None]  # signals (columns) as the leading directions see them
    s, S = F.T @ y, F.T @ F

    def fit(m, err):  # effects of the first m signals and the variances of their priors; noise R + diag(own noise + LD error)
        b, d, O = np.zeros(m), v[:m], np.diag(og[:m] + a + nug + err)
        for k in range(2):
            d = np.maximum(v[:m], b * b)
            b = np.linalg.solve(G[:m, :m] + np.diag(1 / d) + O @ np.linalg.inv(G[:m, :m] + eps * np.eye(m)) / d, zg[:m])
        return b, d

    err = 0.0  # LD error that the signals bring: phi times their energy
    if phi > 0 and K:
        b, _ = fit(K, phi * float((zg**2 / (1 + og)).max()))
        err = phi * max(float(b @ G @ b), 0)
    fits = [fit(m, err) for m in range(K + 1)]
    TK, fine, out = float(fits[K][0] @ G @ fits[K][0]), np.zeros(len(grid)), []
    for m, (b, d) in enumerate(fits):
        r, T = y - F[:, :m] @ b, float(b @ G[:m, :m] @ b)
        load = (y - r) ** 2 + s2 * ((U * U).T @ (skew(R[np.ix_(seen, g[:m])]) @ (b * b)))
        if m:  # fine scale: the m-th signal against none, along the contrast that it moves
            j, x = m - 1, b - np.r_[fits[m - 1][0], 0]
            left = zg[:m] - s[:m] - (G - S)[:m, :j] @ fits[j][0]
            h = max(float(x @ (G - S)[:m, :m] @ x), 0) / x[j] ** 2 + eps
            t, u = sqrt(h) * abs(x[j]), float(x @ left)
            n = 1 + grid * TK + (a + nug + og[j]) / h
            right = lambda e: log(1 - pu) - 0.5 * e * e / n - 0.5 * np.log(n)
            v1, wrong = 1 + v[j] + s[j] ** 2 / 12, log(pu) + 0.5 * log(h)
            signal = np.logaddexp(right(u / t - t), wrong - 0.5 * log(v1) - 0.5 * (zg[j] - 0.5 * s[j]) ** 2 / v1)
            fine = fine + signal - np.logaddexp(right(u / t), wrong + attenuated(zg[j], s[j]))
        level = []
        for c in sizes:
            V = 1 + (noise + c * lam / lb)[:, None] + np.outer(T + c * p / lb + load + c * lam / lb, grid)
            e = (0.5 * (r * r)[:, None] * (1 - 1 / V) - 0.5 * np.log(V)).sum(0)
            if m:
                N = G[:m, :m] + c / lb * R2[:m, :m] + np.diag(og[:m])
                M = N + G[:m, :m] @ np.diag(d) @ G[:m, :m]
                left = zg[:m] - G[:m, :m] @ b  # what the effects b leave: the marginal density over that at b, whatever b is
                e = e + 0.5 * (left @ np.linalg.solve(N, left) - zg[:m] @ np.linalg.solve(M, zg[:m])) + 0.5 * np.log(v[:m] / d).sum()
                e = e - 0.5 * (np.linalg.slogdet(M)[1] - np.linalg.slogdet(N)[1])
            level.append(e + 0.5 * (y @ y - r @ r) + fine + np.log(post + 1e-300))
        out.append(float(logsum(np.array(level).ravel())))
    return np.array(out)


def enumerate_all(z, R, v, Kmax=2):
    """log density of every state of a small region without LD error: every causal set of at most Kmax variants (expected number of
    signals uniform between 0 and 1) with every combination of clean, flipped and outlying variants"""
    p, L = len(z), {}
    size = [1 - sum(exp(-1) / factorial(i) for i in range(k + 1)) for k in range(Kmax + 1)]
    for k in range(Kmax + 1):
        for g in combinations(range(p), k):
            S = R + v * R[:, list(g)] @ R[list(g)] if k else R
            for st in product(range(3), repeat=p):
                x, clean = np.array(st), [j for j in range(p) if st[j] < 2]
                if any(st[j] == 2 for j in g):
                    continue
                y = np.where(x == 1, -z, z)[clean]
                l = log(size[k]) + log(factorial(k)) - k * log(p) - (x == 1).sum() * log(p) - 2 * (x == 2).sum() * log(p)
                l -= np.log(pi * (1 + z[x == 2] ** 2)).sum()
                if clean:
                    A = S[np.ix_(clean, clean)]
                    l -= 0.5 * y @ np.linalg.solve(A, y) + 0.5 * np.linalg.slogdet(2 * pi * A)[1]
                L[g, st] = float(l)
    return L


def enumerate_doubts(z, R, pu):
    """log density of every state of a small region without signals and without LD error. An outlier is a z-score of any size (probability
    1/p^2, Cauchy law) or belongs to a variant whose LD in the reference is wrong (share d of the variants, d ~ Beta(1, 1 + p (1/pu - 1)),
    integrated out; law: uniform up to the largest other |z|, blurred by the noise)"""
    p, L, a = len(z), {}, np.abs(z)
    big = np.array([max(1.0, np.delete(a, j).max()) for j in range(p)])
    alone = -2 * log(p) - np.log(pi * (1 + z * z))
    lost = np.log((ndtr(a + big) - ndtr(a - big)) / (2 * big))
    share = [betaln(1 + t, 1 + p / pu - t) - betaln(1, 1 + p / pu - p) for t in range(p + 1)]  # E d^t (1 - d)^(p - t)
    for st in product(range(3), repeat=p):
        x, clean = np.array(st), [j for j in range(p) if st[j] < 2]
        y, out = np.where(x == 1, -z, z)[clean], np.flatnonzero(x == 2)
        l = -(x == 1).sum() * log(p)
        if clean:
            A = R[np.ix_(clean, clean)]
            l -= 0.5 * y @ np.linalg.solve(A, y) + 0.5 * np.linalg.slogdet(2 * pi * A)[1]
        kinds = [share[sum(t)] + sum(lost[j] if w else alone[j] for j, w in zip(out, t)) for t in product((0, 1), repeat=len(out))]
        L[(), st] = float(l + logsum(np.array(kinds)))
    return L


def enumerate_several(Z, R, v, weights=None, Kmax=2, know=None, rho=(1, 0.99, 0.96, 0.85, 0.5)):
    """exact posterior of a small region in several data sets without LD error: every causal set of at most Kmax variants, every signal
    acting with one effect in all data sets, up to relative differences between them (correlation rho, all equally likely), or in any
    non-empty subset (all sizes of subset equally likely) with effects that have nothing to do with each other; the share of the first
    form among the signals of the region is unknown (uniform). NaN: not measured; weights: relative prior probability of every variant; know: what every data set knows about the effect of every
    variant, relative to the best one. Returns the PIPs, the probability that a variant is causal and acts in each data set, and the
    posterior of the number of signals"""
    p, n = len(Z[0]), len(Z)
    size = [1 - sum(exp(-1) / factorial(i) for i in range(k + 1)) for k in range(Kmax + 1)]
    w = np.zeros(p) if weights is None else np.log(weights / np.mean(weights))
    know = np.ones((n, p)) if know is None else np.asarray(know)
    subsets = [s for k in range(1, n + 1) for s in combinations(range(n), k)]
    forms = [(range(n), 1 / len(rho), r + (1 - r) * np.eye(n), 1) for r in rho] if n > 1 else []  # where it acts, prior, correlation
    forms += [(s, 1 / (n * comb(n, len(s))), np.diag([1.0 * (d in s) for d in range(n)]), 0) for s in subsets]
    seen = [np.flatnonzero(~np.isnan(z)) for z in Z]
    y, own = np.concatenate([z[s] for z, s in zip(Z, seen)]), np.concatenate([np.full(len(s), d) for d, s in enumerate(seen)])
    noise = np.where(own[:, None] == own, 1.0, 0)
    at = np.concatenate(seen)
    noise *= np.array([[R[a][i, k] for b, k in zip(own, at)] for a, i in zip(own, at)])
    trace = np.array([[R[d][i, j] * sqrt(v * know[d][j]) for j in range(p)] for d, i in zip(own, at)])  # of an effect of variance 1
    logs, states = [], []
    for k in range(Kmax + 1):
        for g in combinations(range(p), k):
            for S in product(forms, repeat=k):
                A = noise + sum(np.outer(trace[:, j], trace[:, j]) * f[2][np.ix_(own, own)] for j, f in zip(g, S))
                l = log(size[k]) + log(factorial(k)) - k * log(p) + w[list(g)].sum() + sum(log(f[1]) for f in S)
                if n > 1:
                    l += betaln(1 + sum(f[3] for f in S), 1 + k - sum(f[3] for f in S))
                logs.append(l - 0.5 * y @ np.linalg.solve(A, y) - 0.5 * np.linalg.slogdet(A)[1])
                states.append((g, S))
    pip, act, K = np.zeros(p), np.zeros((n, p)), np.zeros(Kmax + 1)
    for q, (g, S) in zip(np.exp(np.array(logs) - logsum(np.array(logs))), states):
        K[len(g)] += q
        for j, f in zip(g, S):
            pip[j] += q
            act[list(f[0]), j] += q
    return pip, act, K
