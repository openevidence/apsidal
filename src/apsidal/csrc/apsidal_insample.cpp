// Fine-mapping in the people of the study: genotypes X and trait y of the same people, or z-scores and the correlations R of the variants in these people.
//   y = X b + e, e ~ N(0, s)      or      z ~ N(R b, s R);      s unknown, density 1 / s
// S: set of causal variants, each with a scale v of its effect, which is N(0, s v). Prior: P(K) K! prod(w(variant, scale)), where w sums to 1 over
// all variants and scales. Effects and s are integrated out:
//   log L(S) = -1/2 log |1 + V R_S| - N/2 log(1 - z' (R_S + 1/V)^-1 z / N)
// N: number of independent directions, z scaled so that z' R^-1 z = N. With X and y: N = people minus covariates, z = sqrt(N) x'y for columns of length 1.
// With z-scores: N = rank of R.
// The chain stops when the standard error of every PIP is small.
// The sampler places one causal variant at a time anew, by the exact probabilities of all places. After a first phase it looks only at the places
// that matter (core) every time; the others are represented by a few drawn at random, with weights that keep the probabilities exact (iterated
// sampling importance resampling). Hotter chains (L to a power below 1) keep the sampler from getting stuck.
#include <algorithm>
#include <cmath>
#include "threads.hpp"
#include "vec.hpp"
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>
namespace apsidal_insample {
typedef float F;
using std::vector;
static constexpr int KM = 128, MM = 16; // most causal variants, most scales
static constexpr D NEVER = -1e300;
INLINE D exd(D x) { return x < -700.0 ? 0.0 : xexp(x); }
struct Rng {
  uint64_t s[4];
  explicit Rng(uint64_t x) {
    for (uint64_t& a : s) {
      uint64_t z = (x += 0x9e3779b97f4a7c15ull);
      z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
      z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
      a = z ^ (z >> 31);
    }
  }
  uint64_t next() {
    const uint64_t r = ((s[1] * 5) << 7 | (s[1] * 5) >> 57) * 9, t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = s[3] << 45 | s[3] >> 19;
    return r;
  }
  D u() { return (D)(next() >> 11) * 0x1.0p-53; }
};
static bool invert(int n, const D* A, D* I, D* logdet) { // positive definite, by Cholesky
  vector<D> L((size_t)n * n, 0.0), Y((size_t)n * n, 0.0);
  D ld = 0;
  for (int i = 0; i < n; i++)
    for (int j = 0; j <= i; j++) {
      D s = A[i * n + j];
      for (int k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
      if (i == j) {
        if (!(s > 1e-12)) return false;
        L[i * n + i] = std::sqrt(s);
        ld += std::log(s);
      } else
        L[i * n + j] = s / L[j * n + j];
    }
  for (int c = 0; c < n; c++)
    for (int i = 0; i < n; i++) {
      D s = i == c;
      for (int k = 0; k < i; k++) s -= L[i * n + k] * Y[k * n + c];
      Y[i * n + c] = s / L[i * n + i];
    }
  for (int a = 0; a < n; a++)
    for (int b = 0; b <= a; b++) {
      D s = 0;
      for (int k = a; k < n; k++) s += Y[k * n + a] * Y[k * n + b];
      I[a * n + b] = I[b * n + a] = s;
    }
  *logdet = ld;
  return true;
}
static inline D dot(const F* a, const F* b, int n) {
  D t = 0;
  for (int k = 0; k < n; k++) t += (D)a[k] * (D)b[k];
  return t;
}
WIDE static D dot(const D* a, const D* b, int n) { // in eight parts, so that it is fast on every machine and has the same rounding
  D t[8] = {0};
  int k = 0;
  for (; k + 8 <= n; k += 8)
    for (int i = 0; i < 8; i++) t[i] += a[k + i] * b[k + i];
  D s = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
  for (; k < n; k++) s += a[k] * b[k];
  return s;
}
// some of the variants, with their correlations to those that carry a signal
struct View {
  int p = 0;
  vector<int> id;
  vector<D> z, in, lw, err, res, h, W, T; // z-score, 1 / info, log w by scale, 1.0 for error col; residual, var left, log W, T
  D sum = 0, bad = 0;            // of T, of error columns among T
  vector<vector<D>> row;
  vector<int> slot, who;
  vector<int64_t> used;
  int64_t now = 0;
};
struct Problem {
  int n, p, M, Kmax, own;
  const F* X; // n > 0: p x n genotypes, rows of length 1; n = 0: p x p correlations
  const D* wide; // the genotypes in double precision instead of X, or null: gives the correlations that a matrix of them would hold
  D N;        // independent directions
  const D *z, *lw, *info; // z-scores; log w, scale by scale; information on the effect of a variant relative to a z-score of variance 1: its prior variance is v x info
  vector<D> v, lpk; // scales; log P(K)
  vector<int> core_id;
  int seats_n = 0, n_threads = 1;
  bool full = true;      // look at all variants
  vector<int> where, out; // place of a variant in the core, or -1 - its place among those outside
  vector<D> cum, lq;      // of those outside: cumulated probability to be drawn, log of the expected number of draws
  D corr(int i, int j) const {
    if (i == j) return 1.0;
    if (wide) return (D)(F)(std::rint(dot(wide + (size_t)i * n, wide + (size_t)j * n, n) * 1e11) / 1e11);
    return n ? dot(X + (size_t)i * n, X + (size_t)j * n, n) : (D)X[(size_t)i * p + j];
  }
  void open(View& V, const vector<int>& id) const {
    V = View();
    V.p = (int)id.size();
    V.id = id;
    for (vector<D>* a : {&V.z, &V.in, &V.err, &V.res, &V.h, &V.T}) a->assign(V.p, 0.0);
    for (vector<D>* a : {&V.lw, &V.W}) a->assign((size_t)V.p * M, NEVER);
    V.slot.assign(p, -1);
    for (int i = 0; i < V.p; i++) {
      V.z[i] = z[id[i]];
      V.in[i] = 1 / info[id[i]];
      V.err[i] = id[i] >= own ? 1.0 : 0.0;
      for (int q = 0; q < M; q++) V.lw[(size_t)q * V.p + i] = lw[(size_t)q * p + id[i]];
    }
  }
  const D* R(View& V, int j) const { // correlations of variant j with those of the view
    V.now++;
    if (V.slot[j] >= 0) {
      V.used[V.slot[j]] = V.now;
      return V.row[V.slot[j]].data();
    }
    int s = (int)V.row.size();
    if ((size_t)s * V.p < (size_t)1 << 23 || s < 2 * KM) {
      V.row.emplace_back(V.p);
      V.who.push_back(j);
      V.used.push_back(V.now);
    } else {
      s = (int)(std::min_element(V.used.begin(), V.used.end()) - V.used.begin());
      V.slot[V.who[s]] = -1;
      V.who[s] = j;
      V.used[s] = V.now;
    }
    V.slot[j] = s;
    D* r = V.row[s].data();
    for (int i = 0; i < V.p; i++) r[i] = corr(V.id[i], j);
    return r;
  }
  // the core: the places with most of the probability `act` seen so far
  void close(const vector<D>& act, int cap, int seats) {
    vector<int> gen(own);
    std::iota(gen.begin(), gen.end(), 0);
    const int gen_cap = std::min(own, cap);
    std::nth_element(gen.begin(), gen.begin() + gen_cap, gen.end(), [&](int a, int b) { return act[a] != act[b] ? act[a] > act[b] : a < b; });
    out.assign(gen.begin() + gen_cap, gen.end());
    vector<int> o(gen.begin(), gen.begin() + gen_cap);
    for (int j = own; j < p; j++) o.push_back(j);
    cap = (int)o.size();
    std::sort(o.begin(), o.end());
    std::sort(out.begin(), out.end());
    core_id = o;
    seats_n = seats;
    where.assign(p, 0);
    for (int i = 0; i < cap; i++) where[o[i]] = i;
    D a = 1e-300, b = 1e-300;
    vector<D> w(p, 0);
    for (int q = 0; q < M; q++)
      for (int j = 0; j < p; j++) w[j] += std::exp(lw[(size_t)q * p + j]);
    for (const int j : out) {
      a += act[j];
      b += w[j];
    }
    cum.resize(out.size());
    lq.resize(out.size());
    D c = 0;
    for (size_t i = 0; i < out.size(); i++) {
      const D q = 0.5 * act[out[i]] / a + 0.5 * w[out[i]] / b;
      where[out[i]] = -1 - (int)i;
      cum[i] = c += q;
      lq[i] = std::log(std::max(q * seats, 1e-300));
    }
    // Per-chain core_v/rest_v are opened on each Chain after close()
    full = false;
  }
};
struct Chain {
  const Problem& P;
  Rng r;
  D beta;
  View all_v, core_v, rest_v;
  int K = 0, g[KM] = {0}, m[KM] = {0};
  D C[KM][KM] = {{0}}; // correlations of the present set S
  D ll = 0;    // its log likelihood against none
  // I = (R_S + 1/V)^-1, w = I z_S, Q = z_S' w, ld = log |1 + V R_S|; for all places of the view: residual, variance left, B = I R_S (K rows)
  D I[KM][KM] = {{0}}, w[KM] = {0}, Q = 0, ld = 0;
  vector<D> res, var, B;
  // the last look: S without one member; its log likelihood; the sum of all weights is total x exp(top)
  int K0 = 0, e0 = 0, a0[KM];
  D I0[KM][KM], w0[KM], Q0 = 0, ld0 = 0, l0 = 0, top = 0, total = 0;
  Chain(const Problem& P_, D b, uint64_t seed, const vector<int>& id) : P(P_), r(seed), beta(b) { P.open(all_v, id); }
  void sync_core() {
    P.open(core_v, P.core_id);
    P.open(rest_v, vector<int>(P.seats_n, 0));
    rest_v.row.assign(KM, vector<D>(P.seats_n));
  }
  View& view() { return P.full ? all_v : core_v; }
  D size(int k) const { return P.v[m[k]] * P.info[g[k]]; }
  WIDE bool fresh() { // all of this from the set
    View& V = view();
    const int p = V.p;
    res = V.z;
    var.assign(p, 1.0f);
    if (B.size() != (size_t)KM * p) B.assign((size_t)KM * p, 0.0f);
    Q = ld = 0;
    if (!K) return true;
    D A[KM * KM], J[KM * KM];
    for (int a = 0; a < K; a++)
      for (int b = 0; b < K; b++) A[a * K + b] = a == b ? 1 + 1 / size(a) : (D)C[a][b];
    if (!invert(K, A, J, &ld)) return false;
    const D* R[KM];
    for (int a = 0; a < K; a++) {
      w[a] = 0;
      for (int b = 0; b < K; b++) {
        I[a][b] = J[a * K + b];
        w[a] += I[a][b] * P.z[g[b]];
      }
      Q += w[a] * P.z[g[a]];
      ld += std::log(size(a));
      R[a] = P.R(V, g[a]);
    }
    for (int from = 0; from < p; from += 256) { // blocks that stay in the first cache
      const int to = std::min(from + 256, p);
      for (int a = 0; a < K; a++) {
        D* b = &B[(size_t)a * p];
        for (int j = from; j < to; j++) b[j] = 0;
        for (int c = 0; c < K; c++) {
          const D x = I[a][c], *Rc = R[c];
          for (int j = from; j < to; j++) b[j] += x * Rc[j];
        }
        const D x = w[a], *Ra = R[a];
        for (int j = from; j < to; j++) {
          res[j] -= x * Ra[j];
          var[j] -= b[j] * Ra[j];
        }
      }
    }
    ll = K ? -0.5 * ld - 0.5 * P.N * std::log(std::max(1 - Q / P.N, 1e-12)) : 0;
    return true;
  }
  // log weights of the places of a view by scale, from the residuals and the variance left
  WIDE void weigh(View& V) const {
    const int p = V.p, M = P.M;
    const D left = 1 / std::max(P.N - Q0, 1e-6 * P.N), hN = 0.5 * P.N * beta, hb = 0.5 * beta;
    for (int from = 0; from < p; from += 256) {
      const int len = std::min(256, p - from);
      D *rb = &V.res[from], *vb = &V.h[from];
      const D* in = &V.in[from];
      for (int j = 0; j < len; j++) vb[j] = vb[j] < 0 ? 0 : vb[j];
      for (int q = 0; q < M; q++) {
        const D v = P.v[q], iv = 1 / v, *lw = &V.lw[(size_t)q * p + from];
        D* o = &V.W[(size_t)q * p + from];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
        for (int j = 0; j < len; j++) {
          const D x = rb[j] * rb[j] / (vb[j] + iv * in[j]) * left, y = x < 0.999999 ? x : 0.999999;
          o[j] = lw[j] - hb * xlog(1 + v * vb[j] / in[j]) - hN * xlog(1 - y);
        }
      }
    }
    if (P.own < P.p) {
      if (e0 < P.Kmax) {
        const D x = P.lpk[e0 + 1] - P.lpk[e0] + std::log((D)(e0 + 1));
        for (int q = 0; q < M; q++)
          for (int j = 0; j < p; j++) V.W[(size_t)q * p + j] -= x * V.err[j];
      } else {
        for (int q = 0; q < M; q++)
          for (int j = 0; j < p; j++)
            if (V.err[j] == 0.0) V.W[(size_t)q * p + j] = NEVER;
      }
    }
  }
  WIDE static void add_up(View& V, int M, D best, bool errors) {
    D* t = V.T.data();
    const int p = V.p;
    std::fill(V.T.begin(), V.T.end(), 0.0);
    for (int q = 0; q < M; q++) {
      const D* w = &V.W[(size_t)q * p];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
      for (int j = 0; j < p; j++) t[j] += exd(w[j] - best);
    }
    V.sum = 0;
    for (int a = 0; a < p; a += 64) {
      D s = 0;
      for (int j = a; j < std::min(a + 64, p); j++) s += t[j];
      V.sum += s;
    }
    V.bad = 0;
    if (errors)
      for (int j = 0; j < p; j++) V.bad += V.err[j] * t[j];
  }
  static D largest(const View& V) {
    D b = NEVER;
    for (const D x : V.W) b = x > b ? x : b;
    return b;
  }
  void shut(View& V, int i) { // no signal can go there
    for (int q = 0; q < P.M; q++) V.W[(size_t)q * V.p + i] = NEVER;
  }
  // weights of all places for one more variant, given the present set without its member k (-1: with all)
  WIDE bool look(int k) {
    View& V = view();
    const int p = V.p;
    K0 = 0;
    e0 = 0;
    for (int a = 0; a < K; a++)
      if (a != k) a0[K0++] = a, e0 += (g[a] < P.own);
    if (k < 0) {
      for (int a = 0; a < K; a++) {
        w0[a] = w[a];
        for (int b = 0; b < K; b++) I0[a][b] = I[a][b];
      }
      Q0 = Q;
      ld0 = ld;
      V.res = res;
      V.h = var;
    } else { // one row and column less of an inverse
      const D s = 1 / I[k][k];
      for (int a = 0; a < K0; a++) {
        w0[a] = w[a0[a]] - I[a0[a]][k] * s * w[k];
        for (int b = 0; b < K0; b++) I0[a][b] = I[a0[a]][a0[b]] - I[a0[a]][k] * s * I[k][a0[b]];
      }
      Q0 = Q - w[k] * w[k] * s;
      ld0 = ld - std::log(size(k) * s);
      const D x = w[k] * s, y = s, *b = &B[(size_t)k * p];
      for (int j = 0; j < p; j++) {
        V.res[j] = res[j] + x * b[j];
        V.h[j] = var[j] + y * b[j] * b[j];
      }
    }
    l0 = K0 ? -0.5 * ld0 - 0.5 * P.N * std::log(std::max(1 - Q0 / P.N, 1e-12)) : 0;
    weigh(V);
    for (int a = 0; a < K0; a++) // a place is taken only once
      if (const int i = P.full ? g[a0[a]] : P.where[g[a0[a]]]; i >= 0) shut(V, i);
    D best = largest(V);
    if (best <= NEVER && P.full) return false;
    if (!P.full) {
      View& U = rest_v;
      const int seat = k >= 0 && P.where[g[k]] < 0 ? (int)(r.u() * U.p) : -1; // a present place outside the core keeps a seat
      for (int i = 0; i < U.p; i++) {
        const size_t o = i == seat ? (size_t)(-1 - P.where[g[k]]) : (size_t)(std::lower_bound(P.cum.begin(), P.cum.end() - 1, r.u() * P.cum.back()) - P.cum.begin());
        const int j = U.id[i] = P.out[o];
        U.z[i] = P.z[j];
        U.in[i] = 1 / P.info[j];
        U.err[i] = j >= P.own ? 1.0 : 0.0;
        for (int q = 0; q < P.M; q++) U.lw[(size_t)q * U.p + i] = P.lw[(size_t)q * P.p + j] - P.lq[o];
        D c[KM], x = P.z[j], h = 1;
        for (int a = 0; a < K0; a++) x -= w0[a] * (c[a] = P.corr(j, g[a0[a]]));
        for (int a = 0; a < K0; a++)
          for (int b = 0; b < K0; b++) h -= c[a] * I0[a][b] * c[b];
        U.res[i] = x;
        U.h[i] = h;
      }
      weigh(U);
      for (int a = 0; a < K0; a++)
        if (P.where[g[a0[a]]] < 0)
          for (int i = 0; i < U.p; i++)
            if (U.id[i] == g[a0[a]]) shut(U, i);
      best = std::max(best, largest(U));
      add_up(U, P.M, best, P.own < P.p);
    }
    if (best <= NEVER) return false;
    add_up(V, P.M, best, P.own < P.p);
    top = best;
    total = V.sum + (P.full ? 0 : rest_v.sum);
    return total > 0;
  }
  // a place and a scale by their weights
  void draw(int* j, int* q) {
    D u = r.u() * total;
    View* V = &view();
    if (!P.full && u >= V->sum) {
      u -= V->sum;
      V = &rest_v;
    }
    const int p = V->p;
    const D* T = V->T.data();
    int a = 0;
    for (; a + 64 < p; a += 64) {
      D x = 0;
      for (int i = a; i < a + 64; i++) x += T[i];
      if (u < x) break;
      u -= x;
    }
    for (; a < p - 1; a++) {
      if (u < T[a]) break;
      u -= T[a];
    }
    while (a > 0 && !(T[a] > 0)) a--;
    D s = 0, x[MM] = {0};
    for (int i = 0; i < P.M; i++) s += x[i] = exd(V->W[(size_t)i * p + a] - top);
    u = r.u() * s;
    int i = 0;
    for (; i < P.M - 1; i++) {
      if (u < x[i]) break;
      u -= x[i];
    }
    *j = V->id[a];
    *q = i;
  }
  // the set of the last look (k: the member it left out, or K) becomes the present one
  WIDE void take_out(int k) {
    View& V = view();
    const int p = V.p;
    if (k < K) {
      const D* bk = &B[(size_t)k * p];
      for (int a = 0; a < K; a++)
        if (a != k) {
          const D x = (I[a][k] / I[k][k]);
          D* b = &B[(size_t)a * p];
          for (int j = 0; j < p; j++) b[j] -= x * bk[j];
        }
      for (int a = 0; a < K0; a++) {
        w[a0[a]] = w0[a];
        for (int b = 0; b < K0; b++) I[a0[a]][a0[b]] = I0[a][b];
      }
      res.swap(V.res);
      var.swap(V.h);
    }
    Q = Q0;
    ld = ld0;
    ll = l0;
  }
  // variant j with scale q becomes member k (K: one more) of the set of the last look
  WIDE void put(int k, int j, int q) {
    if (k < K && g[k] == j && m[k] == q) return;
    take_out(k);
    if (k == K) K++;
    View& V = view();
    const int p = V.p;
    g[k] = j;
    m[k] = q;
    D c[KM], t[KM], s = 1 + 1 / size(k), x = P.z[j];
    for (int a = 0; a < K; a++)
      if (a != k) c[a] = C[a][k] = C[k][a] = P.corr(g[a], j);
    for (int a = 0; a < K; a++)
      if (a != k) {
        t[a] = 0;
        for (int b = 0; b < K; b++)
          if (b != k) t[a] += I[a][b] * c[b];
        s -= t[a] * c[a];
        x -= w[a] * c[a];
      }
    s = std::max(s, 1 / size(k));
    x /= s;
    D* bk = &B[(size_t)k * p];
    std::memcpy(bk, P.R(V, j), p * sizeof(D));
    for (int a = 0; a < K; a++)
      if (a != k) {
        const D y = c[a], *b = &B[(size_t)a * p];
        for (int i = 0; i < p; i++) bk[i] -= y * b[i];
      }
    const D is = 1 / s, xs = x * s, fs = s;
    for (int i = 0; i < p; i++) {
      bk[i] *= is;
      res[i] -= xs * bk[i];
      var[i] -= fs * bk[i] * bk[i];
    }
    for (int a = 0; a < K; a++)
      if (a != k) {
        const D y = t[a];
        D* b = &B[(size_t)a * p];
        for (int i = 0; i < p; i++) b[i] -= y * bk[i];
        for (int b2 = 0; b2 < K; b2++)
          if (b2 != k) I[a][b2] += t[a] * t[b2] / s;
        I[a][k] = I[k][a] = -t[a] / s;
        w[a] -= t[a] * x;
      }
    I[k][k] = 1 / s;
    w[k] = x;
    Q += x * x * s;
    ld += std::log(size(k) * s);
    ll = -0.5 * ld - 0.5 * P.N * std::log(std::max(1 - Q / P.N, 1e-12));
  }
  void leave(int k) { // the member that the last look left out goes
    take_out(k);
    K--;
    if (k == K) return;
    g[k] = g[K];
    m[k] = m[K];
    w[k] = w[K];
    const int p = view().p;
    std::memcpy(&B[(size_t)k * p], &B[(size_t)K * p], p * sizeof(D));
    for (int a = 0; a < K; a++)
      if (a != k) {
        C[a][k] = C[k][a] = C[a][K];
        I[a][k] = I[k][a] = I[a][K];
      }
    I[k][k] = I[K][K];
  }
  // a variant more or less: the set, or (as likely) the set without one of its members, is the base; then the base alone or with one
  // variant, by their probabilities. Returns the probability of the larger one
  void swap_slots(int a, int b) {
    if (a == b) return;
    std::swap(g[a], g[b]);
    std::swap(m[a], m[b]);
    std::swap(w[a], w[b]);
    for (int i = 0; i < K; i++) {
      if (i == a || i == b) continue;
      std::swap(C[a][i], C[b][i]);
      std::swap(C[i][a], C[i][b]);
      std::swap(I[a][i], I[b][i]);
      std::swap(I[i][a], I[i][b]);
    }
    std::swap(C[a][a], C[b][b]);
    std::swap(I[a][a], I[b][b]);
    const int p = view().p;
    D* ba = &B[(size_t)a * p];
    D* bb = &B[(size_t)b * p];
    for (int i = 0; i < p; i++) std::swap(ba[i], bb[i]);
  }
  bool step(D* more_out, D* effect_out) {
    const int k = K && r.u() < 0.5 ? (int)(r.u() * K) : -1;
    if (!look(k)) return false;
    D more = 0;
    const bool can_add = P.own == P.p ? (K0 < P.Kmax) : (K0 < KM - 1);
    if (can_add && total > 0) {
      D delta = 0.0;
      if (P.own == P.p) {
        delta = P.lpk[K0 + 1] - P.lpk[K0];
      } else if (e0 < P.Kmax) {
        delta = P.lpk[e0 + 1] - P.lpk[e0] + std::log((D)(e0 + 1)) - std::log((D)(K0 + 1));
      } else {
        delta = -std::log((D)(K0 + 1));
      }
      more = 1 / (1 + std::exp(-(delta + top + std::log(total) - (K0 ? 0 : std::log(2.0)))));
    }
    *more_out = more;
    *effect_out = (P.own == P.p) ? 1.0 : ((e0 < P.Kmax && total > 0.0) ? std::max(0.0, 1.0 - (view().bad + (P.full ? 0.0 : rest_v.bad)) / total) : 0.0);
    if (r.u() < more) {
      int j, q;
      draw(&j, &q);
      const int pos = k < 0 ? K : k;
      put(pos, j, q);
      if (k < 0 && K > 1) {
        const int u = (int)(r.u() * K);
        if (u < K - 1) swap_slots(u, K - 1);
      }
    } else if (k >= 0)
      leave(k);
    return true;
  }
};
// location distribution of every signal of every sweep
struct Rows {
  vector<int> sweep, ix;
  vector<int64_t> ptr{0};
  vector<F> val;
  void halve() { // only every second sweep
    int m = 0;
    int64_t e = 0;
    for (size_t r = 0; r < sweep.size(); r++) {
      const int64_t from = ptr[r], to = ptr[r + 1];
      if (sweep[r] & 1) continue;
      for (int64_t k = from; k < to; k++, e++) {
        ix[e] = ix[k];
        val[e] = val[k];
      }
      sweep[m++] = sweep[r] / 2;
      ptr[m] = e;
    }
    sweep.resize(m);
    ptr.resize(m + 1);
    ix.resize(e);
    val.resize(e);
  }
};
// the standard error of the PIPs, from their sums over stretches of the chain of equal length
struct Error {
  static constexpr int PARTS = 10;
  vector<vector<D>> part;
  vector<D> now;
  int each, in = 0;
  Error(int p, int first) : now(p, 0), each(std::max(first / PARTS, 1)) {}
  bool full() { // at the end of a sweep: have all stretches come to their end?
    if (++in < each) return false;
    part.push_back(now);
    std::fill(now.begin(), now.end(), 0.0);
    in = 0;
    return (int)part.size() == PARTS;
  }
  D largest() const {
    D w = 0;
    for (size_t j = 0; j < now.size(); j++) {
      D a = 0, v = 0;
      for (const auto& x : part) a += x[j] / PARTS;
      for (const auto& x : part) v += (x[j] - a) * (x[j] - a);
      w = std::max(w, v);
    }
    return std::sqrt(w / (PARTS - 1) / PARTS) / each;
  }
  void merge() { // half as many, twice as long
    for (int b = 0; b < PARTS / 2; b++)
      for (size_t j = 0; j < now.size(); j++) part[b][j] = part[2 * b][j] + part[2 * b + 1][j];
    part.resize(PARTS / 2);
    each *= 2;
  }
};
struct Set {
  vector<int> ix;
  vector<F> mass;
  D held = 0, real = 0, purity = 0;
};
// Credible sets. A set starts at a lead variant and takes only variants whose |r| with the lead is at least `link`, in the order of the mass of the signals
// closest to the lead (expected r^2), one signal per sweep. `real`: share of the sweeps in which a signal that no earlier set has used lies among all of
// these variants: the probability that there is one more causal variant here. The set is the smallest part of them that holds `level` of it (whole: a causal
// variant with probability `level`). First come
// the signals with real >= level, the one with the smallest set first; then the others, the most probable first, down to `least`
static void cover(const Problem& P, const Rows& A, int n, D level, D least, int leads, D link, bool whole, vector<Set>* out) {
  const int N = (int)A.sweep.size();
  if (!N) return;
  vector<D> w(P.p, 0);
  for (size_t e = 0; e < A.ix.size(); e++) w[A.ix[e]] += A.val[e];
  vector<int> on, to(P.p, -1);
  for (int j = 0; j < P.own; j++)
    if (w[j] > 0.0) {
      to[j] = (int)on.size();
      on.push_back(j);
    }
  const int p = (int)on.size();
  vector<int64_t> rp(N + 1, 0), cp(p + 1, 0);
  vector<int> ri, cr;
  vector<F> rv, cv;
  for (int r = 0; r < N; r++) {
    for (int64_t e = A.ptr[r]; e < A.ptr[r + 1]; e++)
      if (const int j = to[A.ix[e]]; j >= 0) {
        ri.push_back(j);
        rv.push_back(A.val[e]);
        cp[j + 1]++;
      }
    rp[r + 1] = (int64_t)ri.size();
  }
  for (int j = 0; j < p; j++) cp[j + 1] += cp[j];
  cr.resize(ri.size());
  cv.resize(ri.size());
  vector<int64_t> f(cp.begin(), cp.end() - 1);
  for (int r = 0; r < N; r++)
    for (int64_t e = rp[r]; e < rp[r + 1]; e++) {
      cr[f[ri[e]]] = r;
      cv[f[ri[e]]++] = rv[e];
    }
  vector<int> first(n + 1, N); // rows of a sweep
  for (int r = N - 1; r >= 0; r--) first[A.sweep[r]] = r;
  for (int s = n - 1; s >= 0; s--) first[s] = std::min(first[s], first[s + 1]);
  vector<char> free(N, 1), todo(p);
  vector<vector<F>> close(p), link2(p);
  vector<D> a(p);
  vector<F> q(N), at(N);
  vector<int> order;
  // share of the sweeps in which no free signal lies among the variants whose mass is in q
  auto none = [&](const vector<F>& q_) {
    D t = n;
    for (int s = 0; s < n; s++) {
      D x = 1;
      for (int r = first[s]; r < first[s + 1]; r++)
        if (free[r]) x *= std::max(1 - (D)q_[r], 0.0);
      t += x - 1;
    }
    return t / n;
  };
  auto grow = [&](vector<F>& q_, size_t from, size_t to_) {
    for (size_t k = from; k < to_; k++)
      for (int64_t e = cp[order[k]]; e < cp[order[k] + 1]; e++) q_[cr[e]] += cv[e];
  };
  for (bool sure = true;;) {
    Set best;
    best.real = 0;
    vector<F> held;
    w.assign(p, 0);
    for (int j = 0; j < p; j++) {
      for (int64_t e = cp[j]; e < cp[j + 1]; e++)
        if (free[cr[e]]) w[j] += cv[e];
      w[j] /= n;
      todo[j] = w[j] > 0.0;
    }
    for (int t = 0; t < leads; t++) {
      int l = -1;
      for (int j = 0; j < p; j++)
        if (todo[j] && (l < 0 || w[j] > w[l])) l = j;
      if (l < 0) break;
      todo[l] = 0;
      if (close[l].empty()) {
        link2[l].resize(p);
        close[l].assign(N, 0);
        for (int j = 0; j < p; j++) {
          const F c = P.corr(on[j], on[l]);
          link2[l][j] = c * c;
        }
        for (int r = 0; r < N; r++) {
          D x = 0;
          for (int64_t e = rp[r]; e < rp[r + 1]; e++) x += rv[e] * link2[l][ri[e]];
          close[l][r] = x;
        }
      }
      std::fill(a.begin(), a.end(), 0.0);
      for (int s = 0; s < n; s++) {
        int b = -1;
        for (int r = first[s]; r < first[s + 1]; r++)
          if (free[r] && (b < 0 || close[l][r] > close[l][b])) b = r;
        if (b >= 0)
          for (int64_t e = rp[b]; e < rp[b + 1]; e++) a[ri[e]] += rv[e];
      }
      order.clear();
      for (int j = 0; j < p; j++)
        if (a[j] > 0 && link2[l][j] >= link * link) order.push_back(j);
      D sum = 0; // expected number of free signals among them: no less than the probability of at least one
      for (const int k : order) sum += w[k];
      const D need = sure ? level : std::max(least, best.real);
      const size_t all = order.size();
      std::sort(order.begin(), order.end(), [&](int x, int y) { return a[x] != a[y] ? a[x] > a[y] : x < y; });
      D real = 0;
      if (sum >= need) {
        std::fill(q.begin(), q.end(), 0.0f);
        grow(q, 0, all);
        real = 1 - none(q);
      }
      size_t lo = 0, hi = 0, most = sure && !best.ix.empty() ? std::min(all, best.ix.size() - 1) : all; // only a smaller set is of interest
      bool found = false;
      const D goal = whole ? level : level * real;
      if (real >= need && real > (sure ? 0 : best.real)) {
        std::fill(q.begin(), q.end(), 0.0f);
        while (!found && hi < most) { // in growing steps, then by halves
          lo = hi;
          hi = std::min(most, hi + 1 + hi / 4);
          at = q;
          grow(q, lo, hi);
          found = 1 - none(q) >= goal;
        }
        while (found && hi - lo > 1) {
          const size_t mid = (lo + hi) / 2;
          q = at;
          grow(q, lo, mid);
          if (1 - none(q) >= goal)
            hi = mid;
          else {
            lo = mid;
            at = q;
          }
        }
      }
      if (!found) {
        for (size_t i = 0; i < std::min<size_t>(5, all); i++) todo[order[i]] = 0;
        continue;
      }
      q = at;
      grow(q, lo, hi);
      best.ix.assign(order.begin(), order.begin() + hi);
      best.mass.resize(hi);
      for (size_t i = 0; i < hi; i++) best.mass[i] = (F)(a[order[i]] / n);
      best.held = 1 - none(q);
      best.real = real;
      held = q;
      todo[order[0]] = 0;
    }
    if (best.ix.empty()) {
      if (!sure) break;
      sure = false;
      continue;
    }
    for (int s = 0; s < n; s++) { // in every sweep the signal of which most lies in the set is used up
      int b = -1;
      for (int r = first[s]; r < first[s + 1]; r++)
        if (free[r] && held[r] > 0 && (b < 0 || held[r] > held[b])) b = r;
      if (b >= 0) free[b] = 0;
    }
    best.purity = 1;
    for (int& j : best.ix) j = on[j];
    if (best.ix.size() > 1000) {
      vector<int> sub;
      const size_t sz = best.ix.size();
      const size_t head = std::min<size_t>(128, sz);
      for (size_t i = 0; i < head; i++) sub.push_back(best.ix[i]);
      const size_t step = std::max<size_t>((sz - head) / 128, 1);
      for (size_t i = head; i < sz; i += step) sub.push_back(best.ix[i]);
      if (sub.back() != best.ix.back()) sub.push_back(best.ix.back());
      for (size_t i = 0; i < sub.size() && best.purity > 0.01; i++)
        for (size_t j = 0; j < i; j++) best.purity = std::min(best.purity, (D)std::fabs(P.corr(sub[i], sub[j])));
    } else {
      for (size_t i = 0; i < best.ix.size() && best.purity > 0.01; i++)
        for (size_t j = 0; j < i; j++) best.purity = std::min(best.purity, (D)std::fabs(P.corr(best.ix[i], best.ix[j])));
    }
    out->push_back(best);
  }
}
struct Out {
  vector<int> set_ptr{0}, set, scale; // the causal set at the end of every sweep
  vector<Set> sets, signals;
};
} // namespace apsidal_insample

extern "C" {
// X: p x n floats, rows of length 1 (n > 0), or p x p correlations (n = 0); info: relative information per variant; lw: log w, M x p. Averages over the kept sweeps of the first chain:
// pq (M x p: probability that a variant has an effect, by scale), eff (posterior mean effects, z-score scale), Kh (number of effects); swaps:
// accepted changes between chains per sweep. `keep` sweeps, then twice as many until no PIP has a standard error above tol, at most `most`; run: sweeps, largest standard error
void* insample_run(int n, int p, const float* X, const double* wide, const double* z, const double* info, double N, const double* lw, int M, const double* v, int Kmax, const double* lpk, int C, const double* beta, int burn,
              int keep, int most, double tol, int cap, int seats, uint64_t seed, double level, double least, double link, int leads, int own, double sets_link, int n_threads, double* pq, double* eff, double* Kh, double* swaps,
              double* run) {
  using namespace apsidal_insample;
  if (p <= 0 || M <= 0 || M > MM || Kmax < 0 || C <= 0 || N < 2.0 || cap <= 0 || seats <= 0 || own < 0 || own > p) return new Out;
  Problem P;
  P.n = n;
  P.p = p;
  P.own = own;
  P.n_threads = n_threads > 0 ? n_threads : 1;
  P.M = M;
  P.Kmax = std::min(Kmax, KM - 1);
  P.X = X;
  P.wide = wide;
  P.N = N;
  P.z = z;
  P.info = info;
  P.lw = lw;
  P.v.assign(v, v + M);
  P.lpk.assign(lpk, lpk + Kmax + 1);
  vector<int> id(p);
  std::iota(id.begin(), id.end(), 0);
  vector<Chain> c;
  c.reserve(C);
  for (int i = 0; i < C; i++) c.emplace_back(P, beta[i], seed * 1000003 + i, id);
  Rng r(seed * 7919 + 17);
  Out* o = new Out;
  Rows A; // of at most 2 x ROWS sweeps
  const int ROWS = 500;
  int every = 1, rows = 0, kept = 0;
  Error E(p, keep);
  D err = 0;
  vector<D> act(p, 0);
  const bool cut = own > cap + seats;
  const int one = cut ? burn / 4 : 0, two = one + (burn - one) / 2; // first phase: only the first chain, all places. The core is chosen at its end, and once more
  Team team(std::min(P.n_threads, C));
  for (int it = 0;; it++) {
    const bool on = it >= burn, store = on && kept % every == 0;
    if (cut && (it == one || it == two)) {
      P.close(act, cap, seats);
      for (int i = 0; i < C; i++) c[i].sync_core();
      if (it == one)
        for (int i = 1; i < C; i++) {
          c[i].K = c[0].K;
          c[i].ll = c[0].ll;
          std::memcpy(c[i].g, c[0].g, sizeof c[0].g);
          std::memcpy(c[i].m, c[0].m, sizeof c[0].m);
          std::memcpy(c[i].C, c[0].C, sizeof c[0].C);
        }
    }
    const int n_run = it < one ? 1 : C;
    team.each(n_run, [&](int i, int) {
      Chain& x = c[i];
      if (!x.fresh()) x.K = 0, x.ll = 0, x.fresh();
      for (int k = 0; k < x.K; k++) { // every member in turn is placed anew
        if (!x.look(k)) continue;
        if (i == 0 && (on || cut)) {
          const D is = 1 / x.total;
          for (View* V : {P.full ? &x.all_v : &x.core_v, P.full ? nullptr : &x.rest_v}) {
            if (!V) continue;
            const D* T = V->T.data();
            if (!on) {
              for (int j = 0; j < V->p; j++) act[V->id[j]] += T[j] * is;
              continue;
            }
            for (int j = 0; j < V->p; j++) E.now[V->id[j]] += T[j] * is;
            const D least = (1e-6 / std::max(V->p, 1)) * x.total;
            for (int j = 0; store && j < V->p; j++)
              if (T[j] > least) {
                A.ix.push_back(V->id[j]);
                A.val.push_back((F)(T[j] * is));
              }
            for (int q = 0; q < M; q++) {
              const D *w = &V->W[(size_t)q * V->p], iv = 1 / v[q], t = x.top;
              for (int j = 0; j < V->p; j++) {
                const D u = exd(w[j] - t) * is;
                pq[(size_t)q * p + V->id[j]] += u;
                eff[V->id[j]] += u * V->res[j] / (V->h[j] + iv * V->in[j]);
              }
            }
          }
          if (store) {
            A.ptr.push_back((int64_t)A.ix.size());
            A.sweep.push_back(rows);
          }
        }
        int j, q;
        x.draw(&j, &q);
        x.put(k, j, q);
      }
      for (int t = 0; t < (it < one ? 4 : 2); t++) {
        D a = 0, b = 1;
        if (x.step(&a, &b)) {
          if (i == 0 && on) {
            const D inc = a * b;
            Kh[x.e0] += 0.5 * (1.0 - inc);
            if (x.e0 < P.Kmax) Kh[x.e0 + 1] += 0.5 * inc;
          }
        } else if (i == 0 && on) {
          int e_cur = 0;
          for (int ka = 0; ka < x.K; ka++) e_cur += (x.g[ka] < P.own);
          if (e_cur <= P.Kmax) Kh[e_cur] += 0.5;
        }
      }
    });
    for (int i = it & 1; it >= one && i + 1 < C; i += 2) { // neighbours in temperature change places
      Chain &a = c[i], &b = c[i + 1];
      const D d = (a.beta - b.beta) * (b.ll - a.ll);
      if (d >= 0 || r.u() < std::exp(d)) {
        std::swap(a.K, b.K);
        std::swap(a.ll, b.ll);
        std::swap(a.g, b.g);
        std::swap(a.m, b.m);
        std::swap(a.C, b.C);
        swaps[i] += 1;
      }
    }
    if (!on) continue;
    for (int k = 0; k < c[0].K; k++) {
      o->set.push_back(c[0].g[k]);
      o->scale.push_back(c[0].m[k]);
    }
    o->set_ptr.push_back((int)o->set.size());
    kept++;
    rows += store;
    if (rows == 2 * ROWS && kept % every == 0) {
      A.halve();
      rows /= 2;
      every *= 2;
    }
    if (E.full()) {
      err = E.largest();
      if (err <= tol || 2 * kept > most) break;
      E.merge();
    }
  }
  for (int j = 0; j < p; j++) eff[j] /= kept;
  for (size_t j = 0; j < (size_t)M * p; j++) pq[j] /= kept;
  for (int k = 0; k <= P.Kmax + 1; k++) Kh[k] /= kept;
  for (int i = 0; i + 1 < C; i++) swaps[i] /= 0.5 * (burn + kept);
  run[0] = kept;
  run[1] = err;
  if (level > 0) {
    cover(P, A, rows, level, level, leads, sets_link, true, &o->sets);
    cover(P, A, rows, level, least, leads, link, false, &o->signals);
  }
  return o;
}
void insample_size(void* o_, int64_t* s) {
  using namespace apsidal_insample;
  Out* o = (Out*)o_;
  s[0] = (int64_t)o->set.size();
  s[1] = (int64_t)o->set_ptr.size();
  s[2] = (int64_t)o->sets.size();
  s[3] = (int64_t)o->signals.size();
  s[4] = 0;
  for (const vector<Set>* a : {&o->sets, &o->signals})
    for (const Set& x : *a) s[4] += (int64_t)x.ix.size();
}
void insample_take(void* o_, int* set_ptr, int* set, int* scale, int* size, int* ix, float* mass, double* held, double* real, double* purity) {
  using namespace apsidal_insample;
  Out* o = (Out*)o_;
  std::copy(o->set_ptr.begin(), o->set_ptr.end(), set_ptr);
  std::copy(o->set.begin(), o->set.end(), set);
  std::copy(o->scale.begin(), o->scale.end(), scale);
  for (const vector<Set>* a : {&o->sets, &o->signals})
    for (const Set& x : *a) {
      *size++ = (int)x.ix.size();
      ix = std::copy(x.ix.begin(), x.ix.end(), ix);
      mass = std::copy(x.mass.begin(), x.mass.end(), mass);
      *held++ = x.held;
      *real++ = x.real;
      *purity++ = x.purity;
    }
  delete o;
}
void insample_free(void* o_) {
  using namespace apsidal_insample;
  delete (Out*)o_;
}
}
