// causal_block: fine-mapping that conditions on the causal block only. One model for every quality of the reference LD, for one
// data set or several.
//
//   z = R_true b + noise.  Given the z-scores at the current causal set g, everything else is explained by
//     h      sampling noise left after conditioning on g
//     phi    error of the reference LD (acts on the signals already in g)
//     a      shrinkage of the reference LD (near-duplicates in the panel that are not duplicates in the study)
//     nug    noise of its own at every variant (imputation quality, missing samples)
//   The three levels are read off the innovations of z along the maximum-|r| spanning tree of the LD graph.
//   Evidence for one more signal at j is a marginal Bayes factor.  A single-signal Bayes factor is exact for ANY true LD, so the
//   reference matters only through signals already found.  No inverse beyond |g| x |g|, no eigen-decomposition; R need not be
//   positive semi-definite. A variant contradicted by its tree neighbours is an allele flip (prior 1/p) or an outlier (prior
//   1/p^2). Effects are N(0, v) in z units up to the scale sqrt(v) and have a Cauchy-type tail beyond it (variance = square of
//   the effect seen, density ~ 1/effect^2): a very strong signal is not split to please the prior. Several data sets (ancestries,
//   cohorts) share one causal set.  Each has its own LD, noise levels and variant states; a signal acts in any non-empty subset
//   of them. Evidence stays on the log scale.  exp and log are written out in IEEE arithmetic: they vectorise without fast-math,
//   and every machine computes the same numbers.
#include <bit>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include "threads.hpp"
#include "vec.hpp"
#include <optional>
#include <vector>
#include <map>
#include <cstdint>
#include <cstring>
#ifdef __GLIBC__ // defined by the headers above
#include <malloc.h>
#endif
#include <algorithm>
using std::vector;
typedef double D;
// log of nothing
static constexpr D NONE = -1e300;
// E f^2 / (E f)^2 of two unknown positive fractions. Shrinkage of the panel: most of its near-duplicates are duplicates in the
// study, a few are not (measured on 30 regions x 7 panel pairs: median 6.6). Noise of its own: exponential law
static constexpr D SQA = 6.0, SQN = 2.0;
// constants of densities: log pi, log sqrt(2 pi)
static constexpr D LPI = 1.1447298858494002, LS2PI = 0.9189385332046727;
INLINE D most(D a, D b) { return a > b ? a : b; }
INLINE D join(D a, D b) { return a > b ? a + xlog(1 + xexp(b - a)) : b + xlog(1 + xexp(a - b)); } // log(e^a + e^b)
INLINE D skew(D r) {
  const D a = std::fabs(r);
  return a * (1 - 0.5 * a) / (1 + a);
} // allele-frequency part of the LD-error variance (binary haplotypes)
// exp(x^2/2) times the upper normal tail at x >= 0 (Chebyshev fit, relative error 1e-7)
INLINE D mills(D x) {
  const D t = 1 / (1 + 0.3535533905932738 * x);
  D q = 0.17087277;
  q = q * t - 0.82215223;
  q = q * t + 1.48851587;
  q = q * t - 1.13520398;
  q = q * t + 0.27886807;
  q = q * t - 0.18628806;
  q = q * t + 0.09678418;
  q = q * t + 0.37409196;
  q = q * t + 1.00002368;
  q = q * t - 1.26551223;
  return 0.5 * t * xexp(q);
}
// log of sqrt(2 pi) x density of z when its predicted mean m is attenuated by an unknown factor in (0, 1)
INLINE D attenuated(D z, D m) {
  const D am = std::fabs(m), hi = m < 0 ? -z : z, lo = hi - am;
  const bool turn = hi + lo < 0;
  const D a = turn ? -hi : lo, b = turn ? -lo : hi, u = z - 0.5 * m;
  const D qa = mills(std::fabs(a)), qb = mills(std::fabs(b)), e = xexp(-0.5 * (b - a) * (b + a)), s = xexp(-0.5 * a * a),
          in = a > 0 ? qa - e * qb : 1 - s * (qa + e * qb);
  return am < 0.05 ? -0.5 * u * u
                   : (a > 0 ? -0.5 * a * a : 0) + xlog(in > 1e-300 ? in : 1e-300) - xlog(am > 0.05 ? am : 0.05) + LS2PI;
}
// log of ( N(z; m/2, 1 + v + m^2/12) over the average of N(z; f m, 1), f uniform on (0, 1) ) is at most this
INLINE D unsure(D z, D m, D v) {
  const D am = std::fabs(m), t = m < 0 ? -z : z, w = t < 0 ? -t : t > am ? t - am : 0, w1 = most((1 + w) * am, 1);
  return 0.5 * w * w + 1.5 + 0.5 * xlog(w1 * w1 / (1 + v + am * am / 12));
}
// If the reference overstates the LD of j with the causal set by an unknown factor f, its z-score has mean f m and noise 1 - f^2
// (1 - h). The noise is taken at the most likely f, given z (extra: noise that does not depend on f)
INLINE D spread(D z, D m, D h, D extra) {
  D f = z * m / (m * m + 1);
  f = f < 0 ? 0 : f > 1 ? 1 : f;
  return std::sqrt(1 - f * f * (1 - h) + extra);
}
struct Rng { // SplitMix64. The seed is hashed first; without that, two seeds would give the same stream, shifted
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed) { s = n(); }
  uint64_t n() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  D u() { return ((n() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
  D normal() {
    const D x = u();
    return std::sqrt(-2 * std::log(x)) * std::cos(6.283185307179586 * u());
  }
};
// workspace that only grows: room for n numbers, contents not kept. Nothing is allocated once the largest problem has been seen
struct Room {
  vector<D> x;
  D* operator()(size_t n) {
    if (x.size() < n) {
      const size_t m = std::max(n, 2 * x.size());
      x.clear();
      x.shrink_to_fit();
      x.resize(m);
    }
    return x.data();
  }
};
// u' A^-1 u and log|A| of a positive definite matrix (destroyed); c: room for K numbers
static bool normal(int K, D* A, const D* u, D& q, D& logdet, D* c) {
  q = logdet = 0;
  for (int a = 0; a < K; a++) {
    for (int b = 0; b <= a; b++) {
      D t = A[a * K + b];
      for (int e = 0; e < b; e++) t -= A[a * K + e] * A[b * K + e];
      if (a == b) {
        if (t < 1e-12) return false;
        A[a * K + a] = std::sqrt(t);
        logdet += xlog(t);
      } else
        A[a * K + b] = t / A[b * K + b];
    }
    c[a] = u[a];
    for (int e = 0; e < a; e++) c[a] -= A[a * K + e] * c[e];
    c[a] /= A[a * K + a];
    q += c[a] * c[a];
  }
  return true;
}
static bool invert(int K, D* A, D* I) {
  for (int i = 0; i < K * K; i++) I[i] = 0;
  for (int i = 0; i < K; i++) I[i * K + i] = 1;
  for (int c = 0; c < K; c++) {
    int b = c;
    for (int r = c + 1; r < K; r++)
      if (std::fabs(A[r * K + c]) > std::fabs(A[b * K + c])) b = r;
    if (std::fabs(A[b * K + c]) < 1e-12) return false;
    if (b != c)
      for (int k = 0; k < K; k++) {
        std::swap(A[b * K + k], A[c * K + k]);
        std::swap(I[b * K + k], I[c * K + k]);
      }
    const D d = 1.0 / A[c * K + c];
    for (int k = 0; k < K; k++) {
      A[c * K + k] *= d;
      I[c * K + k] *= d;
    }
    for (int r = 0; r < K; r++)
      if (r != c) {
        const D f = A[r * K + c];
        if (f != 0)
          for (int k = 0; k < K; k++) {
            A[r * K + k] -= f * A[c * K + k];
            I[r * K + k] -= f * I[c * K + k];
          }
      }
  }
  return true;
}
static int draw(const D* pr, int p, D u) {
  D c = 0;
  for (int j = 0; j < p; j++) {
    c += pr[j];
    if (c >= u) return j;
  }
  for (int j = p - 1; j >= 0; j--)
    if (pr[j] > 0) return j;
  return 0;
}
static int cat(const D* l, int n, D u) {
  D m = NONE, t = 0, c = 0;
  for (int i = 0; i < n; i++) m = most(m, l[i]);
  for (int i = 0; i < n; i++) t += xexp(l[i] - m);
  u *= t;
  for (int i = 0; i < n; i++) {
    c += xexp(l[i] - m);
    if (c >= u) return i;
  }
  return n - 1;
}

// the reference LD in canonical order and allele coding, read one row at a time: dense matrix, sparse matrix (CSR) or genotypes
// X, standardised, with R = X X'. Entries are kept within [-1, 1], the diagonal is 1
INLINE D unit(D r) { return r > 1 ? 1 : r < -1 ? -1 : r; }
struct Ref {
  int p, n;
  const D* R;
  const int64_t* ptr;
  const int* idx;
  const D* val;
  const D *X, *Y;
  const int *od, *back;
  const D* sg;
  bool one;
  vector<D> Xo, Yo; // contiguous sign-scaled pre-permuted factor matrices (p x n) eliminating random od[i] gathers!
  void init_factors() {
    if (!R && !ptr && X && Y && n > 0) {
      Xo.resize((size_t)p * n);
      for (int i = 0; i < p; i++) {
        const D* src = X + (size_t)od[i] * n;
        D* dst = Xo.data() + (size_t)i * n;
        const D s = sg[i];
        for (int k = 0; k < n; k++) dst[k] = s * src[k];
      }
      if (Y != X) {
        Yo.resize((size_t)p * n);
        for (int i = 0; i < p; i++) {
          const D* src = Y + (size_t)od[i] * n;
          D* dst = Yo.data() + (size_t)i * n;
          const D s = sg[i];
          for (int k = 0; k < n; k++) dst[k] = s * src[k];
        }
      }
    }
  }
  const D* y_ord() const { return Yo.empty() ? Xo.data() : Yo.data(); }
  D fix(D r) const { return !one ? r : r > 1 ? 1 : r < -1 ? -1 : r; }
  D at(int i, int j) const {
    if (one && i == j) return 1;
    const int a = od[i], b = od[j];
    D r = 0;
    if (R)
      r = R[(size_t)a * p + b];
    else if (ptr) {
      const int *l = idx + ptr[a], *h = idx + ptr[a + 1], *q = std::lower_bound(l, h, b);
      if (q < h && *q == b) r = val[q - idx];
    } else if (!Xo.empty()) {
      const D *x = Xo.data() + (size_t)i * n, *y = y_ord() + (size_t)j * n;
#if defined(__GNUC__) && !defined(__clang__) // needs -fopenmp-simd
#pragma omp simd reduction(+ : r)
#endif
      for (int k = 0; k < n; k++) r += x[k] * y[k];
      return fix(r);
    } else {
      const D *x = X + (size_t)a * n, *y = Y + (size_t)b * n;
#if defined(__GNUC__) && !defined(__clang__) // needs -fopenmp-simd
#pragma omp simd reduction(+ : r)
#endif
      for (int k = 0; k < n; k++) r += x[k] * y[k];
    }
    return fix(r * sg[i] * sg[j]);
  }
  void fill(int j, D* o) const {
    const int a = od[j];
    const D sj = sg[j];
    if (R) {
      const D* r = R + (size_t)a * p;
      for (int i = 0; i < p; i++) o[i] = sj * sg[i] * r[od[i]];
    } else if (ptr) {
      std::fill(o, o + p, 0.0);
      for (int64_t q = ptr[a]; q < ptr[a + 1]; q++) {
        int i = back[idx[q]];
        o[i] = sj * sg[i] * val[q];
      }
    } else if (!Xo.empty()) {
      const D* x = Xo.data() + (size_t)j * n;
      const D* Yp = y_ord();
      int i = 0;
      for (; i + 3 < p; i += 4) {
        const D* y0 = Yp + (size_t)i * n;
        const D* y1 = y0 + n;
        const D* y2 = y1 + n;
        const D* y3 = y2 + n;
        D r0 = 0, r1 = 0, r2 = 0, r3 = 0;
#if defined(__GNUC__) && !defined(__clang__) // needs -fopenmp-simd
#pragma omp simd reduction(+ : r0, r1, r2, r3)
#endif
        for (int k = 0; k < n; k++) {
          const D xv = x[k];
          r0 += xv * y0[k];
          r1 += xv * y1[k];
          r2 += xv * y2[k];
          r3 += xv * y3[k];
        }
        o[i] = r0;
        o[i + 1] = r1;
        o[i + 2] = r2;
        o[i + 3] = r3;
      }
      for (; i < p; i++) {
        const D* y0 = Yp + (size_t)i * n;
        D r0 = 0;
#if defined(__GNUC__) && !defined(__clang__) // needs -fopenmp-simd
#pragma omp simd reduction(+ : r0)
#endif
        for (int k = 0; k < n; k++) r0 += x[k] * y0[k];
        o[i] = r0;
      }
    } else {
      const D* x = X + (size_t)a * n;
      for (int i = 0; i < p; i++) {
        const D* y = Y + (size_t)od[i] * n;
        D r = 0;
#if defined(__GNUC__) && !defined(__clang__) // needs -fopenmp-simd
#pragma omp simd reduction(+ : r)
#endif
        for (int k = 0; k < n; k++) r += x[k] * y[k];
        o[i] = sj * sg[i] * r;
      }
    }
    if (one) {
      for (int i = 0; i < p; i++) o[i] = unit(o[i]);
      o[j] = 1;
    }
  }
  // LD of the sum of m variants J, with weights w, with every variant (fast contiguous Xo path when factored!)
  void mix(const int* J, const D* w, int m, D* o) const {
    std::fill(o, o + p, 0.0);
    if (!R && !ptr && !Xo.empty()) {
      vector<D> x(n, 0.0);
      for (int a = 0; a < m; a++) {
        const D* y = Xo.data() + (size_t)J[a] * n;
        const D wa = w[a];
        for (int k = 0; k < n; k++) x[k] += wa * y[k];
      }
      const D* Yp = y_ord();
      int i = 0;
      for (; i + 3 < p; i += 4) {
        const D* y0 = Yp + (size_t)i * n;
        const D* y1 = y0 + n;
        const D* y2 = y1 + n;
        const D* y3 = y2 + n;
        D r0 = 0, r1 = 0, r2 = 0, r3 = 0;
#if defined(__GNUC__) && !defined(__clang__) // needs -fopenmp-simd
#pragma omp simd reduction(+ : r0, r1, r2, r3)
#endif
        for (int k = 0; k < n; k++) {
          const D xv = x[k];
          r0 += xv * y0[k];
          r1 += xv * y1[k];
          r2 += xv * y2[k];
          r3 += xv * y3[k];
        }
        o[i] = unit(r0);
        o[i + 1] = unit(r1);
        o[i + 2] = unit(r2);
        o[i + 3] = unit(r3);
      }
      for (; i < p; i++) {
        const D* y0 = Yp + (size_t)i * n;
        D r0 = 0;
#if defined(__GNUC__) && !defined(__clang__) // needs -fopenmp-simd
#pragma omp simd reduction(+ : r0)
#endif
        for (int k = 0; k < n; k++) r0 += x[k] * y0[k];
        o[i] = unit(r0);
      }
      return;
    }
    vector<D> x(X ? n : p, 0.0);
    for (int a = 0; a < m; a++) {
      if (X && !R && !ptr) {
        const D *y = X + (size_t)od[J[a]] * n, f = w[a] * sg[J[a]];
        for (int k = 0; k < n; k++) x[k] += f * y[k];
      } else {
        fill(J[a], x.data());
        for (int i = 0; i < p; i++) o[i] += w[a] * x[i];
      }
    }
    if (X && !R && !ptr) {
      for (int i = 0; i < p; i++) {
        const D* y = Y + (size_t)od[i] * n;
        D r = 0;
#if defined(__GNUC__) && !defined(__clang__) // needs -fopenmp-simd
#pragma omp simd reduction(+ : r)
#endif
        for (int k = 0; k < n; k++) r += x[k] * y[k];
        o[i] = sg[i] * r;
      }
    }
    for (int i = 0; i < p; i++) o[i] = unit(o[i]);
  }
};
// A variant j that a data set did not measure is replaced by what the measured ones say about it: the sum of those (at most M) that
// together say most, with the weights w = (R + O)^-1 r of the best prediction (r: their LD with j, R: with each other, O: noise of
// their own), scaled to variance 1. This sum is a variant like any other: its z-score, LD and noise are the same sums
struct Gap {
  static constexpr int M = 8;
  int j = -1, n = 0, at[M] = {0};
  D r[M] = {0}, R[M * M] = {0}, w[M] = {0};
};
// only the rows of active variants are ever materialised: the last ones used, and those held for the signals in place, whose
// addresses stay valid until release(). There is room for three times as many rows as signals, and for no fewer than LEAST
struct Panel {
  const Ref& f;
  int p;
  static constexpr int LEAST = 96;
  vector<vector<D>> buf; // filled as they are needed
  vector<int> tag, slot;
  vector<long> age, seen;
  vector<char> held;
  long clock = 0, now = 0; // now: counts the changes of the gaps, seen: those that a row knows of
  vector<Gap> gaps;
  vector<int> gap; // number of the gap at a variant, -1: measured
  Panel(const Ref& f_) : f(f_), p(f_.p), slot(f_.p, -1), gap(f_.p, -1) { room(0); }
  void room(int K) {
    const size_t m = std::max<size_t>(LEAST, (size_t)3 * K);
    if (m <= buf.size()) return;
    buf.resize(m);
    tag.resize(m, -1);
    age.resize(m, 0);
    seen.resize(m, 0);
    held.resize(m, 0);
  }
  const D* hold(int j) {
    const D* o = row(j);
    held[slot[j]] = 1;
    return o;
  }
  void release() { std::fill(held.begin(), held.end(), 0); }
  const D* row(int j) {
    int s = slot[j];
    if (s < 0) {
      for (int i = 0; i < (int)buf.size(); i++)
        if (!held[i] && (s < 0 || age[i] < age[s])) s = i;
      if (tag[s] >= 0) slot[tag[s]] = -1;
      tag[s] = j;
      slot[j] = s;
      seen[s] = -1;
      buf[s].resize(p);
      if (gap[j] < 0)
        f.fill(j, buf[s].data());
      else
        f.mix(gaps[gap[j]].at, gaps[gap[j]].w, gaps[gap[j]].n, buf[s].data());
    }
    age[s] = ++clock;
    D* o = buf[s].data();
    if (seen[s] != now) {
      for (const Gap& x : gaps) {
        D y = 0;
        for (int a = 0; a < x.n; a++) y += x.w[a] * o[x.at[a]];
        o[x.j] = x.j == j ? 1 : unit(y);
      }
      seen[s] = now;
    }
    return o;
  }
  D at(int i, int j) { return gap[i] < 0 && gap[j] < 0 ? f.at(i, j) : row(i)[j]; }
  void changed(int j) { // the gap at j
    now++;
    if (slot[j] >= 0) {
      age[slot[j]] = 0;
      held[slot[j]] = 0;
      tag[slot[j]] = -1;
      slot[j] = -1;
    }
  }
};

enum { CLEAN = 0, FLIP = 1, OUTLIER = 2 };
// UNSEEN: the panel says nothing about the variant. ABSENT: nor was it measured in this data set. FILLED: it was not measured, but
// others say something about it (Gap)
enum { KNOWN = 0, UNSEEN = 1, ABSENT = 2, FILLED = 3 };
// one data set. z: z-scores on the scale of the full sample; own: noise a variant has because it was measured in fewer people,
// N/n - 1; link, parent, visit: spanning tree; ground: variance per variant of a polygenic background (-1: not known);
// r2bar: mean r^2 between variants
struct Input {
  const Ref *R, *R2;
  const D *z, *own, *link;
  const int *parent, *visit;
  const signed char* kind;
  D ground, r2bar;
  int vary;      // 0: constant n, 1: independent own, 2: nested-cohort own (Cov = R * min(own_i, own_j))
  const D* know; // several data sets: what this one knows about the effect of every variant, relative to the best one (null: 1)
};
// integration grids of the levels and their log priors (lap: shrinkage x LD error, ln: noise)
struct Grids {
  const D *a, *phi, *nug, *lap, *ln;
  int nA, nP, nN;
};
struct Model {
  D s2, pu, v, eps;
  int states;
};
struct Par {
  D a, phi, nug;
};

// one data set given a causal set
struct Data {
  const Input in;
  const Grids G;
  const Model c;
  const int p;
  Panel ld;
  const D* z0;
  vector<D> re; // the spanning tree of the measured variants, on which every gap hangs by the variant closest to it: LD with the parent,
  vector<int> pa, ord; // parent, order in which it was built
  const signed char* kind;
  const bool vary, nest;
  const D lflip;
  vector<D> alone, odd;
  vector<D> xx, dim, Eg, VE, er, eq, L2, M2, T2; // nested-cohort shared own-noise buffers (allocated only when nest == true)
  int ia = 0, ip = 0, iu = 0;
  int K = 0, seats = 0; // signals in place, signals there is room for
  vector<int> g;
  vector<const D*> rg;
  D T = 0;
  vector<D> w, wv, Gi, Gv; // effects of the signals: exact and with variance v
  Room matA, vecU, vecC;
  // given g: explained part mu, residual kap (exact) and kv (effects of variance v), signal shares h and hv, LD-error shape q,
  // shrinkage load ba, own noise passed on by the signals bt
  vector<D> z, mu, kap, kv, h, hv, q, ba, bt, V;
  // innovations ed along the tree on predictor ek with weight eb, and their variance loads: sampling eh, own noise ev (ew: of the
  // signals only), LD error el (eu: per squared residual of the predictor), shrinkage ea and em
  vector<D> on, ed, eh, ev, ew, el, eu, ea, em, eb;
  vector<int> ek, pk;
  // log Bayes factors lbf, log weights lw of the LD-error levels, and work space
  vector<D> lbf, lw, C0, C1, Nr, Ne, Y2, Mx, Sx, Wv, Pm, Lm, Et, Mm, Me, Lp, Ep, t1, t2, cq, ub, un, pack, tally, pairs;
  vector<D> pv; // prior variance of an effect at every variant
  // several data sets: what this one says about the effect lam of a signal at a variant, exp(Bn lam - An lam^2 / 2), at the most probable
  // LD-error level Lv, and the probability Gn that the reference is right about the variant; Ys: residual of Y2 with its sign
  vector<D> Ys, An, Bn, Gn, Lv;
  vector<int> cp, ci, when, lv; // children in the tree, place of a variant in tree order
  vector<D> own;                // noise a z-score has of its own
  vector<char> mute, late, has; // variants about which this data set says nothing; gaps whose measured variants have changed their state;
                                // variants with an innovation (on: only those of measured variants count for anything but their own state)
  vector<int> due, first, hangs;  // the late ones; the gaps that hang on every variant
  int top = 0;
  D steep = 0, hi = 0, hu = 0;
  vector<signed char> st;
  vector<char> ing, redo;
  Data(const Input& i_, const Grids& g_, const Model& m_)
      : in(i_), G(g_), c(m_), p(i_.R->p), ld(*i_.R), z0(i_.z), re(i_.link, i_.link + p), pa(i_.parent, i_.parent + p), ord(i_.visit, i_.visit + p),
        kind(i_.kind), vary(i_.vary != 0), nest(i_.vary == 2), lflip(-xlog((D)p)), alone(p), z(i_.z, i_.z + p), mu(p), kap(p), kv(p),
        h(p), hv(p), q(p), ba(p), bt(p), on(p), ed(p), eh(p), ev(p), ew(p), el(p), eu(p), ea(p), em(p),
        eb(p), ek(p), pk(p), lbf(p), lw(g_.nP), C0(p), C1(p), Nr(p), Ne(p), Y2(p), Mx(p), Sx(p), Wv(p), Pm(p), Lm(p), Et(p),
        Mm(p), Me(p), Lp(p), Ep(p), t1(p), t2(p), cq(p), ub(p), un(p), pack((size_t)p * 14), tally(2 * g_.nP),
        pairs((size_t)p * 6), cp(p + 1, 0), ci(p), when(p), own(i_.own, i_.own + p), mute(p, 0), late(p, 0), has(p, 0), first(p + 1, 0), st(p, CLEAN), ing(p, 0), redo(p, 0) {
    std::fill_n(tally.begin(), G.nP, 1.0);
    for (int j = 0; j < p; j++) alone[j] = wild(j);
    odd = alone;
    if (nest) {
      xx = own;
      dim = own;
      er.assign(p, 0.0);
      eq.assign(p, 0.0);
      L2.assign((size_t)p * 5, 0.0);
      M2.assign((size_t)p * 5, 0.0);
      T2.assign((size_t)p * 5, 0.0);
    }
    pv.assign(p, c.v);
    for (vector<D>* a : {&Ys, &An, &Bn, &Gn, &Lv}) a->assign(p, 0);
    if (in.know)
      for (int j = 0; j < p; j++) pv[j] *= in.know[j];
    for (int j = 0; j < p; j++) {
      mute[j] = kind[j] == ABSENT;
      if (kind[j] != FILLED) continue;
      ld.gap[j] = (int)ld.gaps.size();
      ld.gaps.push_back(closest(j));
    }
    for (const Gap& x : ld.gaps)
      for (int a = 0; a < x.n; a++) first[x.at[a] + 1]++;
    for (int j = 0; j < p; j++) first[j + 1] += first[j];
    hangs.resize(first[p]);
    vector<int> f(first.begin(), first.end() - 1);
    for (int i = 0; i < (int)ld.gaps.size(); i++)
      for (int a = 0; a < ld.gaps[i].n; a++) hangs[f[ld.gaps[i].at[a]]++] = i;
    for (Gap& x : ld.gaps) {
      if (x.n) pa[x.j] = x.at[0];
      predict(x);
    }
    std::stable_partition(ord.begin(), ord.end(), [&](int j) { return kind[j] != FILLED; });
    for (int j = 0; j < p; j++) {
      pk[j] = pa[j] >= 0 ? pa[j] : j;
      if (pa[j] >= 0) cp[pa[j] + 1]++;
    }
    for (int j = 0; j < p; j++) cp[j + 1] += cp[j];
    vector<int> o(cp.begin(), cp.end() - 1);
    for (int i = 0; i < p; i++) { // children in the order in which the tree was built
      const int j = ord[i];
      when[j] = i;
      if (pa[j] >= 0) ci[o[pa[j]]++] = j;
    }
  }
  Par par() const { return Par{G.a[ia], G.phi[ip], G.nug[iu]}; }
  // room for n signals, doubled when it runs out: a region holds as many signals as its data support
  void seat(int n) {
    if (n <= seats) return;
    seats = std::max({n, 2 * seats, 4});
    g.resize(seats);
    rg.resize(seats);
    for (vector<D>* a : {&w, &wv}) a->resize(seats);
    for (vector<D>* a : {&Gi, &Gv}) a->resize((size_t)seats * seats);
    for (vector<D>* a : {&V, &Eg, &VE}) {
      if (a != &V && !nest) continue;
      vector<D>().swap(*a); // written anew for every causal set
      a->resize((size_t)seats * p);
    }
    ld.room(seats);
  }
  D wild(int j) const { // log prior and density of a z-score that nothing explains
    const D v = 1 + own[j];
    return -2 * xlog((D)p) - LPI - 0.5 * xlog(v) - xlog(1 + z[j] * z[j] / v) + LS2PI;
  }
  // the measured variants that together say most about variant j, picked among those in strongest LD with it: always the one that
  // adds most to the share of its variance that is explained
  Gap closest(int j) const {
    Gap x;
    x.j = j;
    vector<D> r(p);
    vector<int> o;
    in.R->fill(j, r.data());
    for (int i = 0; i < p; i++)
      if (kind[i] == KNOWN && r[i] != 0) o.push_back(i);
    const int n = std::min(8 * Gap::M, (int)o.size());
    std::partial_sort(o.begin(), o.begin() + n, o.end(), [&](int a, int b) {
      return std::fabs(r[a]) != std::fabs(r[b]) ? std::fabs(r[a]) > std::fabs(r[b]) : a < b;
    });
    vector<D> c(n), h(n, 1), L((size_t)n * Gap::M);
    for (int i = 0; i < n; i++) c[i] = r[o[i]];
    while (x.n < Gap::M) {
      int b = -1;
      D m = 1e-3;
      for (int i = 0; i < n; i++)
        if (h[i] > 1e-3 && c[i] * r[o[i]] > 0 && c[i] * c[i] / h[i] > m * (1 + 1e-9)) {
          m = c[i] * c[i] / h[i];
          b = i;
        }
      if (b < 0) break;
      const D s = std::sqrt(h[b]), y = c[b] / s;
      for (int i = 0; i < n; i++) {
        D l = in.R->at(o[i], o[b]);
        for (int a = 0; a < x.n; a++) l -= L[(size_t)i * Gap::M + a] * L[(size_t)b * Gap::M + a];
        L[(size_t)i * Gap::M + x.n] = l /= s;
        c[i] -= l * y;
        h[i] -= l * l;
      }
      h[b] = 0;
      x.r[x.n] = r[o[b]];
      x.at[x.n++] = o[b];
    }
    for (int a = 0; a < x.n; a++)
      for (int b = 0; b < x.n; b++) x.R[a * Gap::M + b] = in.R->at(x.at[a], x.at[b]);
    return x;
  }
  // a gap given the present states of the measured variants it hangs on: outliers say nothing
  void predict(Gap& x) {
    constexpr int M = Gap::M;
    D A[M * M], I[M * M], v = 0, y = 0;
    int o[M], n = 0;
    const int j = x.j;
    for (int a = 0; a < x.n; a++)
      if (st[x.at[a]] != OUTLIER) o[n++] = a;
    // a weighted mean: every weight has the sign of the LD with j. Differences of near copies say much about j in theory, but they hold
    // little else than the errors of the LD. The variant that would get the other sign most clearly is left out, until there is none
    for (int out = 0; out >= 0;) {
      std::fill(x.w, x.w + M, 0.0);
      for (int a = 0; a < n; a++)
        for (int b = 0; b < n; b++)
          A[a * n + b] = nest
              ? x.R[o[a] * M + o[b]] * (1 + std::min(own[x.at[o[a]]], own[x.at[o[b]]])) + (a == b ? c.eps : 0)
              : x.R[o[a] * M + o[b]] + (a == b ? own[x.at[o[a]]] + c.eps : 0);
      out = -1;
      D s = 0;
      if (!n || !invert(n, A, I)) break;
      for (int a = 0; a < n; a++) {
        for (int b = 0; b < n; b++) x.w[o[a]] += I[a * n + b] * x.r[o[b]];
        const D u = x.r[o[a]] > 0 ? x.w[o[a]] : -x.w[o[a]];
        if (u < s) {
          s = u;
          out = a;
        }
      }
      if (out >= 0) std::copy(o + out + 1, o + n--, o + out);
    }
    for (int a = 0; a < x.n; a++) {
      y += x.w[a] * x.r[a];
      for (int b = 0; b < x.n; b++) v += x.w[a] * x.R[a * M + b] * x.w[b];
    }
    z[j] = own[j] = 0;
    mute[j] = !(v > 0);
    const D s = mute[j] ? 0 : 1 / std::sqrt(v);
    for (int a = 0; a < x.n; a++) {
      x.w[a] *= s;
      z[j] += x.w[a] * z[x.at[a]];
      if (!nest) own[j] += x.w[a] * x.w[a] * own[x.at[a]];
    }
    if (nest) {
      D on_v = 0;
      for (int a = 0; a < x.n; a++)
        for (int b = 0; b < x.n; b++) on_v += x.w[a] * x.w[b] * x.R[a * M + b] * std::min(own[x.at[a]], own[x.at[b]]);
      own[j] = most(on_v, 0);
    }
    pv[j] = c.v * (in.know ? in.know[j] : 1) * most(std::min(y * y * s * s, 1.0), 1e-6); // the share of the information on j that is left
    odd[j] = alone[j] = wild(j);
    re[j] = 0;
    for (int a = 0; a < x.n; a++) re[j] += x.w[a] * x.R[a * M];
    ld.changed(j);
  }
  // the state of a measured variant has changed: so do the gaps that hang on it
  void touch(int j) {
    for (int i = first[j]; i < first[j + 1]; i++)
      if (!late[ld.gaps[hangs[i]].j]) {
        late[ld.gaps[hangs[i]].j] = 1;
        due.push_back(hangs[i]);
      }
  }
  // all states at once
  void take(const vector<signed char>& to) {
    st = to;
    for (int j = 0; j < p; j++)
      if (kind[j] != FILLED) z[j] = st[j] == FLIP ? -z0[j] : z0[j];
    for (Gap& x : ld.gaps) predict(x);
  }
  // predict them anew, except those that carry a signal, whose turn comes when it has moved on; follow: what depends on them, too
  void renew(bool follow = false) {
    vector<int> wait, done;
    for (int i : due) (ing[ld.gaps[i].j] ? wait : done).push_back(i);
    due = wait;
    for (int i : done) {
      predict(ld.gaps[i]);
      late[ld.gaps[i].j] = 0;
    }
    if (!follow || done.empty()) return;
    ld.release();
    for (int a = 0; a < K; a++) rg[a] = ld.hold(g[a]);
    for (int i : done) {
      const int j = ld.gaps[i].j;
      project(j, j + 1);
      if (nest) extra();
      edge(j);
    }
  }

  // condition everything on the z-scores of the causal set gg: exactly for the noise model, and with effects of variance v for
  // Bayes factors (then the order in which signals are added does not matter)
  bool cond(const int* gg, int KK) {
    for (int i = 0; i < K; i++) ing[g[i]] = 0;
    K = KK;
    seat(K);
    for (int i = 0; i < K; i++) {
      g[i] = gg[i];
      ing[gg[i]] = 1;
    }
    renew();
    T = 0;
    ld.release();
    if (K) {
      D *A = matA((size_t)K * K), *u = vecU(K);
      for (int a = 0; a < K; a++) rg[a] = ld.hold(g[a]);
      for (int a = 0; a < K; a++) {
        u[a] = z[g[a]];
        for (int b = 0; b < K; b++) A[a * K + b] = a == b ? 1.0 : rg[a][g[b]];
      }
      if (!invert(K, A, Gi.data())) return false;
      for (int a = 0; a < K; a++) {
        w[a] = 0;
        for (int b = 0; b < K; b++) w[a] += Gi[a * K + b] * u[b];
        T += w[a] * u[a];
      }
      if (T < 0) T = 0;
      for (int a = 0; a < K; a++)
        for (int b = 0; b < K; b++) A[a * K + b] = a == b ? 1 + 1 / most(pv[g[a]], w[a] * w[a]) : rg[a][g[b]];
      if (!invert(K, A, Gv.data())) return false;
      for (int a = 0; a < K; a++) {
        wv[a] = 0;
        for (int b = 0; b < K; b++) wv[a] += Gv[a * K + b] * u[b];
      }
    }
    project(0, p);
    if (nest) extra();
    return true;
  }
  void extra() {
    D* S = matA((size_t)K * K);
    for (int j = 0; j < p; j++) xx[j] = own[j];
    for (int a = 0; a < K; a++) {
      const D *ra = rg[a], ua = own[g[a]];
      D* e = &Eg[(size_t)a * p];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
      for (int j = 0; j < p; j++) e[j] = ra[j] * (own[j] < ua ? own[j] : ua);
      for (int b = 0; b < K; b++) S[a * K + b] = e[g[b]];
    }
    for (int a = 0; a < K; a++) {
      const D *Va = &V[(size_t)a * p], *e = &Eg[(size_t)a * p];
      D* y = &VE[(size_t)a * p];
      std::fill(y, y + p, 0.0);
      for (int b = 0; b < K; b++) {
        const D *Vb = &V[(size_t)b * p], s = S[a * K + b];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
        for (int j = 0; j < p; j++) y[j] += s * Vb[j];
      }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
      for (int j = 0; j < p; j++) xx[j] += Va[j] * (y[j] - 2 * e[j]);
    }
    for (int j = 0; j < p; j++) {
      xx[j] = xx[j] > 0 ? xx[j] : 0;
      dim[j] = xx[j];
    }
  }
  D cross(int j, int k, D r) const {
    D s = r * std::min(own[j], own[k]);
    for (int a = 0; a < K; a++) {
      const size_t o = (size_t)a * p;
      s += V[o + j] * (VE[o + k] - Eg[o + k]) - V[o + k] * Eg[o + j];
    }
    return s;
  }
  // what the signals leave of the variants from .. to
  WIDE void project(int from, int to) {
    D *m = mu.data(), *mv = kv.data(), *hh = h.data(), *hw = hv.data(), *qq = q.data(), *ab = ba.data(), *ka = kap.data(),
      *bo = bt.data();
    const D* zz = z.data();
    for (int j = from; j < to; j++) {
      m[j] = mv[j] = qq[j] = ab[j] = bo[j] = 0;
      hh[j] = hw[j] = 1;
    }
    for (int a = 0; a < K; a++) {
      const D t = w[a], tv = wv[a], w2 = t * t;
      D* Va = &V[(size_t)a * p];
      const D* ra = rg[a];
      for (int j = from; j < to; j++) Va[j] = 0;
      int b = 0;
      for (; b + 3 < K; b += 4) { // the same sums in the same order, in fewer passes over the variants
        const D *r0 = rg[b], *r1 = rg[b + 1], *r2 = rg[b + 2], *r3 = rg[b + 3], *x = &Gi[a * K + b], *y = &Gv[a * K + b];
        const D x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3], y0 = y[0], y1 = y[1], y2 = y[2], y3 = y[3];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
        for (int j = from; j < to; j++) {
          Va[j] = Va[j] + x0 * r0[j] + x1 * r1[j] + x2 * r2[j] + x3 * r3[j];
          hw[j] = hw[j] - y0 * ra[j] * r0[j] - y1 * ra[j] * r1[j] - y2 * ra[j] * r2[j] - y3 * ra[j] * r3[j];
        }
      }
      for (; b < K; b++) {
        const D *rb = rg[b], x = Gi[a * K + b], y = Gv[a * K + b];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
        for (int j = from; j < to; j++) {
          Va[j] += x * rb[j];
          hw[j] -= y * ra[j] * rb[j];
        }
      }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
      for (int j = from; j < to; j++) {
        const D x = std::fabs(ra[j]);
        m[j] += t * ra[j];
        mv[j] += tv * ra[j];
        hh[j] -= ra[j] * Va[j];
        qq[j] += w2 * x * (1 - 0.5 * x) / (1 + x);
        ab[j] += Va[j] * Va[j];
      }
      if (vary && !nest)
        for (int j = from; j < to; j++) bo[j] += Va[j] * Va[j] * own[g[a]];
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
    for (int j = from; j < to; j++) {
      hh[j] = hh[j] < 0 ? 0 : hh[j];
      hw[j] = hw[j] < hh[j] ? hh[j] : hw[j];
      ab[j] += 1 - hh[j];
      mv[j] = zz[j] - mv[j];
      ka[j] = zz[j] - m[j];
    }
  }
  // the first variant in tree order that hangs on outlier n directly or through other outliers; -1: none
  int heir(int n) const {
    int b = -1;
    for (int i = cp[n]; i < cp[n + 1] && (b < 0 || when[ci[i]] < when[b]); i++) {
      if (kind[ci[i]] == FILLED) break; // they come last, and take nobody's place
      const int x = st[ci[i]] == OUTLIER ? heir(ci[i]) : ci[i];
      if (x >= 0 && (b < 0 || when[x] < when[b])) b = x;
    }
    return b;
  }
  // the variant that predicts j: its parent in the tree. The place of an outlier is taken by its heir, the variant closest to it,
  // so that what hung on the outlier stays linked. Exact if correlations multiply along the tree and it does not branch there
  int anchor(int j) const {
    int k = pa[j];
    while (k >= 0 && st[k] == OUTLIER) {
      const int x = heir(k);
      if (x >= 0 && x != j) return x;
      k = pa[k];
    }
    return k;
  }
  // innovation of variant j given the variant that predicts it and g, with the load of every noise source
  void edge(int j) {
    has[j] = !(ing[j] || mute[j] || kind[j] == UNSEEN || st[j] == OUTLIER);
    on[j] = has[j] && kind[j] == KNOWN;
    if (!has[j]) {
      ed[j] = 0;
      eh[j] = 1;
      ev[j] = ew[j] = 0;
      el[j] = ea[j] = em[j] = eb[j] = 0;
      ek[j] = -1;
      return;
    }
    const int k = anchor(j);
    const D Tj = T + c.s2 * q[j];
    if (k < 0 || ing[k] || kind[k] || (nest ? (h[k] + xx[k]) : h[k]) < 1e-4) {
      ed[j] = kap[j];
      eh[j] = h[j];
      ew[j] = nest ? 0 : bt[j];
      ev[j] = nest ? xx[j] : own[j] + bt[j];
      if (nest) {
        er[j] = 0;
        eq[j] = xx[j];
      }
      el[j] = h[j] * Tj;
      ea[j] = ba[j];
      em[j] = mu[j] * mu[j];
      eb[j] = 0;
      ek[j] = -1;
      return;
    }
    const D r = k == pa[j] ? re[j] : ld.at(k, j);
    D H = r;
    for (int a = 0; a < K; a++) H -= rg[a][j] * V[(size_t)a * p + k];
    const D bx = h[k] >= 1e-4 ? H / h[k] : 0, hj = most(h[j] - bx * H, 0);
    const D X = nest ? cross(j, k, r) : 0, be = nest ? (H + X) / (h[k] + xx[k]) : bx, d = kap[j] - be * kap[k];
    D c2 = 0, o2 = 0;
    for (int a = 0; a < K; a++) {
      const D x = V[(size_t)a * p + j] - be * V[(size_t)a * p + k];
      c2 += x * x;
      if (!nest) o2 += x * x * own[g[a]];
    }
    const D m = z[j] - d;
    ed[j] = d;
    eh[j] = hj;
    ew[j] = nest ? 0 : o2;
    ev[j] = nest ? most(h[j] + xx[j] - be * (H + X) - hj, 0) : own[j] + be * be * own[k] + o2;
    if (nest) {
      er[j] = xx[k] > 1e-12 ? X / xx[k] : 0;
      eq[j] = most(xx[j] - er[j] * X, 0);
    }
    eu[j] = h[k] >= 1e-4 ? hj * (1 + c.s2 * skew(r)) / h[k] : 0;
    el[j] = hj * Tj + eu[j] * kap[k] * kap[k];
    ea[j] = 1 - hj + be * be + c2;
    em[j] = m * m;
    eb[j] = bx;
    ek[j] = k;
  }
  // all innovations: the regular case in vector form, exceptions one by one
  WIDE void edges() {
    const int* k_ = pk.data();
    D *H = t1.data(), *c2 = t2.data(), *be = eb.data();
    const D *hh = h.data(), *ka = kap.data(), *qq = q.data(), *zz = z.data(), *re_ = re.data();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
    for (int j = 0; j < p; j++) {
      H[j] = re_[j];
      c2[j] = 0;
    }
    for (int a = 0; a < K; a++) {
      const D *ra = rg[a], *Va = &V[(size_t)a * p];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
      for (int j = 0; j < p; j++) H[j] -= ra[j] * Va[k_[j]];
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
    for (int j = 0; j < p; j++) be[j] = hh[k_[j]] >= 1e-4 ? H[j] / hh[k_[j]] : 0;
    if (nest) {
      edges_shared(H, c2);
      return;
    }
    for (int a = 0; a < K; a++) {
      const D* Va = &V[(size_t)a * p];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
      for (int j = 0; j < p; j++) {
        const D x = Va[j] - be[j] * Va[k_[j]];
        c2[j] += x * x;
      }
    }
    if (vary) {
      for (int j = 0; j < p; j++) ew[j] = 0;
      for (int a = 0; a < K; a++) {
        const D *Va = &V[(size_t)a * p], oa = own[g[a]];
        for (int j = 0; j < p; j++) {
          const D x = Va[j] - be[j] * Va[k_[j]];
          ew[j] += x * x * oa;
        }
      }
      for (int j = 0; j < p; j++) ev[j] = own[j] + be[j] * be[j] * own[k_[j]] + ew[j];
    }
    D *o = on.data(), *d_ = ed.data(), *e_ = eh.data(), *l_ = el.data(), *a_ = ea.data(), *m_ = em.data(), *u_ = eu.data();
    int* ek_ = ek.data();
    const D TT = T, ss = c.s2;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
    for (int j = 0; j < p; j++) {
      const int k = k_[j];
      const D b = be[j], hj = most(hh[j] - b * H[j], 0), d = ka[j] - b * ka[k], x = std::fabs(re_[j]),
              sk = x * (1 - 0.5 * x) / (1 + x), m = zz[j] - d, u = hj * (1 + ss * sk) / most(hh[k], 1e-4);
      o[j] = 1;
      d_[j] = d;
      e_[j] = hj;
      u_[j] = u;
      l_[j] = hj * (TT + ss * qq[j]) + u * ka[k] * ka[k];
      a_[j] = 1 - hj + b * b + c2[j];
      m_[j] = m * m;
      ek_[j] = k;
    }
    for (int j = 0; j < p; j++) {
      const int k = pa[j];
      has[j] = 1;
      if (k < 0 || ing[j] || mute[j] || kind[j] == UNSEEN || st[j] == OUTLIER || ing[k] || kind[k] || st[k] == OUTLIER || hh[k] < 1e-4)
        edge(j);
      else
        o[j] = kind[j] == KNOWN;
    }
  }
  void edges_shared(const D* H, D* c2) {
    const int* k_ = pk.data();
    D *X = Wv.data(), *b2 = Pm.data();
    for (int j = 0; j < p; j++) X[j] = re[j] * std::min(own[j], own[k_[j]]);
    for (int a = 0; a < K; a++) {
      const D *Va = &V[(size_t)a * p], *Y = &VE[(size_t)a * p], *e = &Eg[(size_t)a * p];
      for (int j = 0; j < p; j++) X[j] += Va[j] * (Y[k_[j]] - e[k_[j]]) - Va[k_[j]] * e[j];
    }
    for (int j = 0; j < p; j++) b2[j] = (H[j] + X[j]) / most(h[k_[j]] + xx[k_[j]], 1e-4);
    for (int a = 0; a < K; a++) {
      const D* Va = &V[(size_t)a * p];
      for (int j = 0; j < p; j++) {
        const D x = Va[j] - b2[j] * Va[k_[j]];
        c2[j] += x * x;
      }
    }
    for (int j = 0; j < p; j++) {
      const int k = k_[j];
      const D b = b2[j], hj = most(h[j] - eb[j] * H[j], 0), d = kap[j] - b * kap[k], m = z[j] - d,
              u = h[k] >= 1e-4 ? hj * (1 + c.s2 * skew(re[j])) / h[k] : 0;
      has[j] = 1;
      on[j] = kind[j] == KNOWN;
      ed[j] = d;
      eh[j] = hj;
      eu[j] = u;
      ew[j] = 0;
      ev[j] = most(h[j] + xx[j] - b * (H[j] + X[j]) - hj, 0);
      el[j] = hj * (T + c.s2 * q[j]) + u * kap[k] * kap[k];
      ea[j] = 1 - hj + b * b + c2[j];
      em[j] = m * m;
      ek[j] = k;
      er[j] = xx[k] > 1e-12 ? X[j] / xx[k] : 0;
      eq[j] = most(xx[j] - er[j] * X[j], 0);
    }
    for (int j = 0; j < p; j++) {
      const int k = pa[j];
      if (k < 0 || ing[j] || mute[j] || kind[j] == UNSEEN || st[j] == OUTLIER || ing[k] || kind[k] || st[k] == OUTLIER || (h[k] + xx[k]) < 1e-4)
        edge(j);
    }
  }
  D evar(int j, const Par& t) const {
    return eh[j] + ev[j] + t.phi * el[j] + (t.a + t.nug) * ea[j] + (SQA * t.a * t.a + 0.5 * SQN * t.nug * t.nug) * em[j] + c.eps;
  }
  D l1(int j, const Par& t) const {
    if (!has[j]) return 0;
    const D v = evar(j, t);
    return -0.5 * (xlog(v) + ed[j] * ed[j] / v);
  }
  // log likelihood of the innovations along a grid of one level, everything else fixed (t). which: 0 shrinkage, 1 LD error, 2
  // noise of its own, 3 only t itself
  WIDE void along(Par t, int which, const D* grid, int n, D* L) {
    const D *o = on.data(), *d = ed.data(), *hh = eh.data(), *l = el.data(), *aa = ea.data(), *f = em.data(), *e1 = ev.data(),
            *x = which == 1 ? l : aa, *y = which == 1 ? on.data() : f;
    D *v0 = t1.data(), *dd = t2.data(), *x1 = Lp.data(), *x2 = Ep.data();
    const D ph = which == 1 ? 0 : t.phi,
            A = which == 0   ? t.nug
                : which == 2 ? t.a
                             : t.a + t.nug,
            A2 = (which == 0 ? 0 : SQA * t.a * t.a) + (which == 2 ? 0 : 0.5 * SQN * t.nug * t.nug), e = c.eps;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
    for (int j = 0; j < p; j++) {
      v0[j] = o[j] * (hh[j] + e1[j] + ph * l[j] + A * aa[j] + A2 * f[j] + e) + (1 - o[j]);
      dd[j] = o[j] * d[j] * d[j];
      x1[j] = o[j] * x[j];
      x2[j] = o[j] * y[j];
    }
    for (int i = 0; i < n; i++) {
      const D g_ = which == 3 ? 0 : grid[i], g2_ = which == 0 ? SQA * g_ * g_ : which == 2 ? 0.5 * SQN * g_ * g_ : 0;
      D r = 0;
      for (int q = 0; q < p; q += 32) {
        const int m = std::min(q + 32, p);
        D Ps[4] = {1, 1, 1, 1}, Qs[4] = {0, 0, 0, 0}; // one logarithm per 32 variances; four parts, whatever the width of a vector
        int k = q;
        for (; k + 4 <= m; k += 4)
#if defined(__GNUC__) && !defined(__clang__) // needs -fopenmp-simd
#pragma omp simd
#endif
          for (int a = 0; a < 4; a++) {
            const D v = v0[k + a] + g_ * x1[k + a] + g2_ * x2[k + a];
            Ps[a] *= v;
            Qs[a] += dd[k + a] / v;
          }
        for (; k < m; k++) {
          const D v = v0[k] + g_ * x1[k] + g2_ * x2[k];
          Ps[0] *= v;
          Qs[0] += dd[k] / v;
        }
        const D P = (Ps[0] * Ps[1]) * (Ps[2] * Ps[3]);
        r += (Qs[0] + Qs[1]) + (Qs[2] + Qs[3]);
        if (P > 1e-290 && P < 1e290)
          r += xlog(P);
        else
          for (int j = q; j < m; j++) r += xlog(v0[j] + g_ * x1[j] + g2_ * x2[j]);
      }
      L[i] = -0.5 * r;
    }
  }
  D loglik(const Par& t) {
    D L;
    along(t, 3, nullptr, 1, &L);
    return L;
  }
  // per-variant noise removed by belief propagation on the tree: what the neighbours add is expressed as one equivalent
  // observation per variant, residual y_j with noise Ne_j in place of kv_j with noise Nr_j
  WIDE void denoise(const Par& t) {
    const D A2 = SQA * t.a * t.a, N2 = 0.25 * SQN * t.nug * t.nug;
    for (int i = 0; i < p; i++) {
      const int j = ord[i];
      if (on[j] == 0) continue;
      const D W =
          most(eh[j] + ew[j] + t.phi * el[j] + t.a * ea[j] + A2 * em[j] + c.eps + t.nug * (ea[j] - 1 - eb[j] * eb[j]), 1e-7);
      Wv[j] = W;
      Pm[j] = ek[j] < 0 ? W : eb[j] * eb[j] * Pm[ek[j]] + W;
      const D n = 1 / (own[j] + t.nug + N2 * z[j] * z[j] + 1e-9);
      Lm[j] = n;
      Et[j] = kv[j] * n;
    }
    for (int i = p - 1; i >= 0; i--) {
      const int j = ord[i];
      if (on[j] == 0 || ek[j] < 0) continue;
      const D d = eb[j] / (1 + Wv[j] * Lm[j]);
      Mm[j] = eb[j] * Lm[j] * d;
      Me[j] = Et[j] * d;
      Lm[ek[j]] += Mm[j];
      Et[ek[j]] += Me[j];
    }
    for (int i = 0; i < p; i++) {
      const int j = ord[i];
      if (on[j] == 0) {
        Ne[j] = Nr[j];
        Ys[j] = kv[j];
        Y2[j] = kv[j] * kv[j];
        continue;
      }
      if (ek[j] < 0) {
        Lp[j] = Lm[j] + 1 / Pm[j];
        Ep[j] = Et[j];
      } else {
        const int k = ek[j];
        const D x = 1 / (Lp[k] - Mm[j]), Q = eb[j] * eb[j] * x + Wv[j];
        Lp[j] = Lm[j] + 1 / Q;
        Ep[j] = Et[j] + eb[j] * (Ep[k] - Me[j]) * x / Q;
      }
      const D prec = most(Lp[j] - 1 / Pm[j], 1e-9), y = Ep[j] / prec;
      Ne[j] = 1 / prec;
      Ys[j] = y;
      Y2[j] = y * y;
    }
  }
  void denoise_shared(const Par& t) {
    const D A2 = SQA * t.a * t.a, N2 = 0.25 * SQN * t.nug * t.nug, tiny = 1e-9;
    for (int i = 0; i < p; i++) {
      const int j = ord[i];
      if (on[j] == 0) continue;
      const D W = most(eh[j] + t.phi * el[j] + t.a * ea[j] + A2 * em[j] + c.eps, 1e-7),
              n = 1 / (t.nug + N2 * z[j] * z[j] + 1e-7);
      Wv[j] = W;
      Pm[j] = ek[j] < 0 ? W : eb[j] * eb[j] * Pm[ek[j]] + W;
      D* L = &L2[(size_t)j * 5];
      L[0] = L[1] = L[2] = n;
      L[3] = L[4] = n * kv[j];
    }
    for (int i = p - 1; i >= 0; i--) {
      const int j = ord[i];
      if (on[j] == 0 || ek[j] < 0) continue;
      const D *L = &L2[(size_t)j * 5], W = Wv[j], Q = eq[j] + tiny, a = L[0], b = L[1], d = L[2], e = most(a * d - b * b, 0.0),
              f = 1 / (1 + a * W + d * Q + W * Q * e), B = eb[j], R = er[j];
      D *M = &M2[(size_t)j * 5], *P = &L2[(size_t)ek[j] * 5];
      M[0] = B * B * (a + Q * e) * f;
      M[1] = B * R * b * f;
      M[2] = R * R * (d + W * e) * f;
      M[3] = B * ((1 + d * Q) * L[3] - b * Q * L[4]) * f;
      M[4] = R * ((1 + a * W) * L[4] - b * W * L[3]) * f;
      for (int q_ = 0; q_ < 5; q_++) P[q_] += M[q_];
    }
    for (int i = 0; i < p; i++) {
      const int j = ord[i];
      if (on[j] == 0) {
        Ne[j] = Nr[j];
        Ys[j] = kv[j];
        Y2[j] = kv[j] * kv[j];
        continue;
      }
      D* S = &T2[(size_t)j * 5];
      const D* L = &L2[(size_t)j * 5];
      if (ek[j] < 0) {
        S[0] = L[0] + 1 / Wv[j];
        S[1] = L[1];
        S[2] = L[2] + 1 / (eq[j] + tiny);
        S[3] = L[3];
        S[4] = L[4];
      } else {
        const D *P = &T2[(size_t)ek[j] * 5], *M = &M2[(size_t)j * 5], B = eb[j], R = er[j];
        const D a = P[0] - M[0], b = P[1] - M[1], d = P[2] - M[2], u = P[3] - M[3], v = P[4] - M[4],
                f = 1 / most(a * d - b * b, 1e-300);
        const D cx = d * f, cy = a * f, cc = -b * f, mx = B * (cx * u + cc * v), my = R * (cc * u + cy * v);
        const D sx = B * B * cx + Wv[j], sy = R * R * cy + eq[j] + tiny, sc = B * R * cc,
                s = 1 / most(sx * sy - sc * sc, 1e-300);
        S[0] = L[0] + sy * s;
        S[1] = L[1] - sc * s;
        S[2] = L[2] + sx * s;
        S[3] = L[3] + (sy * mx - sc * my) * s;
        S[4] = L[4] + (sx * my - sc * mx) * s;
      }
      const D f = most(S[0] * S[2] - S[1] * S[1], 1e-300), pr = f / S[2], y = (S[3] - S[1] / S[2] * S[4]);
      const D prec = most(pr - 1 / Pm[j], 1e-9), y_hat = y / prec;
      Ne[j] = 1 / prec;
      Ys[j] = y_hat;
      Y2[j] = y_hat * y_hat;
    }
  }
  // log posterior of the LD-error level given the causal set, at the present shrinkage and noise; returns the log likelihood of
  // the region given the causal set, averaged over the levels
  D weigh() {
    Par t = par();
    along(t, 1, G.phi, G.nP, lw.data());
    for (int i = 0; i < G.nP; i++) lw[i] += G.lap[ia * G.nP + i];
    return norm();
  }
  D norm() {
    D m = NONE, y = 0;
    for (D x : lw) m = most(m, x);
    for (D x : lw) y += xexp(x - m);
    m += xlog(y);
    for (D& x : lw) x -= m;
    return m;
  }
  // Bayes factor of one more signal at j, averaged over the LD-error level: density of the residual with a signal over density
  // without, both (1 - pu) x "the reference is right about j" + pu x "it overstates the LD of j with the causal set by an unknown
  // factor". loads: what the densities are made of; own noise is replaced by what the neighbours leave of it
  WIDE void loads(bool all = true) {
    const Par t = par();
    const D *kw = kv.data(), *hw = hv.data(), *hh = h.data(), *bo = bt.data(), *ow = nest ? dim.data() : own.data(), *qq = q.data(), *ab = ba.data(),
            *m = mu.data(), *zz = z.data();
    D *c0 = C0.data(), *c1 = C1.data(), *nr = Nr.data(), *ne = Ne.data(), *y2 = Y2.data(), *ys = Ys.data();
    const D a = t.a, A2 = SQA * t.a * t.a, e = c.eps, TT = T, s2 = c.s2, nu = t.nug, N2 = 0.25 * SQN * nu * nu;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
    for (int j = 0; j < p; j++) {
      c0[j] = hw[j] + bo[j] + a * ab[j] + A2 * m[j] * m[j] + e + nu * (ab[j] - 1);
      c1[j] = hh[j] * (TT + s2 * qq[j]);
      nr[j] = ne[j] = ow[j] + nu + N2 * zz[j] * zz[j];
      ys[j] = kw[j];
      y2[j] = kw[j] * kw[j];
    }
    if (K && in.r2bar > 0) {
      D f_bar = 0;
      for (int i = 0; i < G.nP; i++) f_bar += xexp(lw[i]) * G.phi[i];
      const D tr2 = TT * in.r2bar, mis = a + f_bar;
      const D w_sq = (mis * mis) / (mis * mis + in.r2bar * in.r2bar);
      const D qm = std::clamp(in.r2bar, 1e-6, 0.5);
      const D l1m = log(1 - qm), lqm = log(qm);
      D sum_lm = 0;
      for (int k = 0; k < p; k++) {
        if (kind[k] == UNSEEN && !ing[k] && st[k] != OUTLIER) {
          const D vi = 1 + ow[k] + nu + f_bar * TT;
          const D vp = 1 + ow[k] + nu + TT;
          const D lg = -0.5 * (log(vp / vi) + zz[k] * zz[k] * (1 / vp - 1 / vi));
          const D t0 = l1m, t1 = lqm + lg, mx = std::max(t0, t1);
          sum_lm += mx + log(exp(t0 - mx) + exp(t1 - mx));
        }
      }
      for (int j = 0; j < p; j++)
        if (kind[j] == UNSEEN) {
          D lm_j = 0;
          if (!ing[j] && st[j] != OUTLIER) {
            const D vi = 1 + ow[j] + nu + f_bar * TT;
            const D vp = 1 + ow[j] + nu + TT;
            const D lg = -0.5 * (log(vp / vi) + zz[j] * zz[j] * (1 / vp - 1 / vi));
            const D t0 = l1m, t1 = lqm + lg, mx = std::max(t0, t1);
            lm_j = mx + log(exp(t0 - mx) + exp(t1 - mx));
          }
          const D ll_j = std::clamp(sum_lm - lm_j, -40.0, 40.0);
          const D num = w_sq * exp(ll_j);
          const D w_j = num / ((1.0 - w_sq) + num);
          c0[j] = 1 + e + w_j * tr2;
          c1[j] = (1 - w_j) * TT;
        }
    }
    if (all) borrow();
  }
  void borrow() {
    Par t = par();
    if (!(t.nug > 0 || vary)) return;
    D f = 0;
    for (int i = 0; i < G.nP; i++) f += xexp(lw[i]) * G.phi[i];
    t.phi = f;
    if (nest) denoise_shared(t); else denoise(t);
  }
  bool usable(int j) const { return !(mute[j] || h[j] < 1e-3 || ing[j] || st[j] == OUTLIER); }
  bool silent(int j) const { return mute[j] || (kind[j] == FILLED && st[j] == OUTLIER); }
  bool judged(int j) const { return kind[j] == KNOWN || (kind[j] == FILLED && !mute[j]); } // may be an outlier
  // bound: no log Bayes factor of j exceeds max(ub_j x (1 + stretch(i)), un_j) at level i. ub: "the reference is right", at the
  // most probable level; un: "it is not"
  WIDE void bound() {
    top = 0;
    if (K)
      for (int i = 1; i < G.nP; i++)
        if (lw[i] > lw[top]) top = i;
    const D f = K ? G.phi[top] : 0, *v = pv.data();
    const bool att = K > 0 && c.pu > 0;
    const D *c0 = C0.data(), *c1 = C1.data(), *ne = Ne.data(), *y2 = Y2.data(), *m = mu.data(), *zz = z.data();
    D *b = ub.data(), *u = un.data();
    D R = 0;
#if defined(__GNUC__) && !defined(__clang__) // needs -fopenmp-simd
#pragma omp simd reduction(max : R)
#endif
    for (int j = 0; j < p; j++) {
      const D x0 = most(c0[j], 1e-6) + ne[j], x1 = most(c0[j] + f * c1[j], 1e-6) + ne[j], y = c1[j] / x0;
      b[j] = 0.5 * y2[j] / x1;
      R = y > R ? y : R;
    }
    if (att) {
      const D *hh = h.data(), *ow = own.data();
#if defined(__GNUC__) && !defined(__clang__) // needs -fopenmp-simd
#pragma omp simd
#endif
      for (int j = 0; j < p; j++) {
        const D i = 1 / spread(zz[j], m[j], hh[j], ow[j]);
        u[j] = unsure(zz[j] * i, m[j] * i, v[j] * i * i);
      }
    }
    steep = R;
    for (int j = 0; j < p; j++)
      if (!usable(j))
        b[j] = u[j] = silent(j) ? 0 : NONE;
      else if (!att)
        u[j] = NONE;
    hi = 0;
    for (int j = 0; j < p; j++) hi = most(hi, b[j]);
    hu = 0;
    if (att)
      for (int j = 0; j < p; j++) hu = most(hu, u[j]);
  }
  D stretch(int i) const {
    const D f = G.phi[top], g_ = G.phi[i];
    return g_ < f ? (f - g_) * steep / (1 + g_ * steep) : 0;
  }
  // levels that can matter when every log value below `low` is negligible; returns the largest stretch among them
  D levels_above(D low) {
    lv.clear();
    if (!K) {
      lv.push_back(0);
      return 0;
    }
    D x = 0;
    for (int i = 0; i < G.nP; i++) {
      const D y = stretch(i);
      if (lw[i] + most(hi * (1 + y), hu) > low) {
        lv.push_back(i);
        x = most(x, y);
      }
    }
    if (lv.empty()) lv.push_back(top);
    return x;
  }
  // exact: log of the sum over the levels lv of weight x Bayes factor, for the variants J
  WIDE void exact(const int* J, int n, bool share = false) {
    D* x[14];
    for (int a = 0; a < 14; a++) x[a] = &pack[(size_t)a * p];
    const D *c0_ = C0.data(), *c1_ = C1.data(), *nr_ = Nr.data(), *ne_ = Ne.data(), *y2_ = Y2.data(), *ka_ = kap.data(),
            *hw_ = hv.data(), *m_ = mu.data(), *z_ = z.data();
    for (int i = 0; i < n; i++) {
      const int j = J[i];
      x[0][i] = c0_[j];
      x[1][i] = c1_[j];
      x[2][i] = nr_[j];
      x[3][i] = ne_[j];
      x[4][i] = y2_[j];
      x[5][i] = ka_[j];
      x[6][i] = hw_[j];
      x[7][i] = m_[j];
      x[8][i] = z_[j];
      x[13][i] = pv[j];
    }
    const D *c0 = x[0], *c1 = x[1], *nr = x[2], *ne = x[3], *y2 = x[4], *ka = x[5], *hw = x[6], *m = x[7], *zz = x[8], *v = x[13];
    D *lb = x[9], *l1_ = x[10], *M = Mx.data(), *S = Sx.data(), *at_ = Lv.data();
    const bool att = K > 0 && c.pu > 0;
    const D core = att ? 1 - c.pu : 1, lpu = att ? xlog(c.pu) : 0;
    for (int j = 0; j < n; j++) {
      M[j] = lb[j] = l1_[j] = NONE;
      S[j] = 0;
    }
    if (att) {
      D *hj = x[11], *ex = x[12];
      for (int i = 0; i < n; i++) {
        hj[i] = h[J[i]];
        ex[i] = own[J[i]];
      }
#if defined(__GNUC__) && !defined(__clang__) // needs -fopenmp-simd
#pragma omp simd
#endif
      for (int j = 0; j < n; j++) {
        const D i = 1 / spread(zz[j], m[j], hj[j], ex[j]), u = zz[j] - 0.5 * m[j], v1 = 1 + ex[j] + v[j] + m[j] * m[j] / 12;
        lb[j] = lpu + attenuated(zz[j] * i, m[j] * i) + xlog(i);
        l1_[j] = lpu - 0.5 * (u * u / v1 + xlog(v1));
      }
    }
    for (int i : lv) {
      const D W = K ? lw[i] : 0, f = K ? G.phi[i] : 0;
#if defined(__GNUC__) && !defined(__clang__) // needs -fopenmp-simd
#pragma omp simd
#endif
      for (int j = 0; j < n; j++) {
        const D x_ = most(c0[j] + f * c1[j], 1e-6), sm = x_ + nr[j], t = x_ + ne[j], vj = most(v[j], y2[j]), V = vj * hw[j] * hw[j],
                tV = t + V, d = 1 / (sm * t * tV), i0 = d * t * tV, y0 = -0.5 * ka[j] * ka[j] * i0,
                y1 = y0 + 0.5 * y2[j] * V * d * sm, r0 = core * std::sqrt(i0), r1 = r0 * std::sqrt(v[j] * t * (d * sm * t) / vj);
        const D b0 = y0 - lb[j], b1 = y1 - l1_[j], e0 = xexp(-std::fabs(b0)), e1 = xexp(-std::fabs(b1)),
                den = b0 > 0 ? r0 + e0 : r0 * e0 + 1, num = b1 > 0 ? r1 + e1 : r1 * e1 + 1,
                x1 = W + (b1 > 0 ? y1 : l1_[j]) - (b0 > 0 ? y0 : lb[j]), g_ = num / den;
        const D up = x1 - M[j], k = xexp(-std::fabs(up));
        S[j] = up > 0 ? S[j] * k + g_ : S[j] + g_ * k;
        M[j] = up > 0 ? x1 : M[j];
        at_[j] = up > 0 ? f : at_[j];
      }
    }
    for (int j = 0; share && j < n; j++) {
      const int i = J[j];
      const D t = most(c0[j] + at_[j] * c1[j], 1e-6) + ne[j], sm = t - ne[j] + nr[j], vj = most(v[j], y2[j]), V = vj * hw[j] * hw[j];
      An[i] = hw[j] * hw[j] / t;
      Bn[i] = hw[j] * Ys[i] / t;
      const D right = xlog(core) + 0.5 * xlog(v[j] * t / (vj * sm * (t + V))) - 0.5 * ka[j] * ka[j] / sm + 0.5 * y2[j] * V / (t * (t + V)),
              o = l1_[j] - right;
      Gn[i] = att ? 1 / (1 + xexp(o > 700 ? 700 : o < -700 ? -700 : o)) : 1;
    }
#if defined(__GNUC__) && !defined(__clang__) // needs -fopenmp-simd
#pragma omp simd
#endif
    for (int j = 0; j < n; j++) S[j] = M[j] + xlog(most(S[j], 1e-300));
    for (int j = 0; j < n; j++) lbf[J[j]] = silent(J[j]) ? 0 : usable(J[j]) ? S[j] : NONE;
  }
  // give variant j another state; the log ratio of the likelihoods, new to old, averaged over the LD-error levels. lw, normalised
  // for the state before, follows
  D turn(int j, int to) {
    if (st[j] == to) return 0;
    Par t = par();
    t.phi = 0;
    const int nP = G.nP;
    const D* f = G.phi;
    D *P = tally.data(), *Q = P + nP, a = 0;
    for (const D sign : {-1.0, 1.0}) {
      if (sign > 0) set(j, to);
      int n = 0;
      auto flush = [&] {
        for (int i = 0; i < nP; i++) {
          lw[i] -= sign * 0.5 * (xlog(P[i]) + Q[i]);
          P[i] = 1;
          Q[i] = 0;
        }
      };
      auto add = [&](int x) {
        if (x == j ? !has[x] : on[x] == 0) return;
        const D v0 = evar(x, t), l = el[x], e2 = ed[x] * ed[x];
#if defined(__GNUC__) && !defined(__clang__) // needs -fopenmp-simd
#pragma omp simd
#endif
        for (int i = 0; i < nP; i++) {
          const D v = v0 + f[i] * l;
          P[i] *= v;
          Q[i] += e2 / v;
        }
        if (++n % 32 == 0) flush(); // one logarithm per 32 variances
      };
      add(j);
      around(j, add);
      flush();
      a += sign * state(j);
    }
    return a + norm();
  }
  // log Bayes factor of a signal at variant j, whose state may have changed since loads(); quick: from its own z-score alone,
  // without what the neighbours say about its noise
  D single(int j, bool quick) {
    Ne[j] = Nr[j];
    Ys[j] = kv[j];
    Y2[j] = kv[j] * kv[j];
    if (!quick) borrow();
    all();
    exact(&j, 1);
    return lbf[j];
  }
  void all() {
    lv.resize(K ? G.nP : 1);
    for (int i = 0; i < (int)lv.size(); i++) lv[i] = i;
  }

  // the other variants whose innovation depends on the state of j: all that hang on j, or on the same outliers as j
  template <class F> void around(int j, F f) const {
    int top = j;
    while (pa[top] >= 0 && st[pa[top]] == OUTLIER) top = pa[top];
    below(top, j, f);
  }
  template <class F> void below(int n, int j, F f) const {
    for (int i = cp[n]; i < cp[n + 1]; i++) {
      const int x = ci[i];
      if (x == j || st[x] == OUTLIER)
        below(x, j, f);
      else
        f(x);
    }
  }
  void set(int j, int to) {
    if (to != st[j]) touch(j);
    st[j] = to;
    if (!kind[j]) z[j] = to == FLIP ? -z0[j] : z0[j];
    kv[j] += z[j] - mu[j] - kap[j];
    kap[j] = z[j] - mu[j];
    edge(j);
    around(j, [&](int x) { edge(x); });
  }
  D local(int j, int to, const Par& t) {
    set(j, to);
    D L = l1(j, t);
    around(j, [&](int x) { L += on[x] != 0 ? l1(x, t) : 0; });
    return L + state(j);
  }
  // log prior of the state of j; for an outlier with the density of its z-score
  D state(int j) const { return st[j] == FLIP ? lflip : st[j] == OUTLIER ? odd[j] : 0; }
  void misfit(const Par& t) {
    for (int j = 0; j < p; j++) cq[j] = has[j] ? ed[j] * ed[j] / evar(j, t) : 0;
    for (int j = 0; j < p; j++) t1[j] = cq[j];
    for (int j = 0; j < p; j++)
      if (on[j] != 0 && ek[j] >= 0) cq[ek[j]] += t1[j];
    for (int j = 0; j < p; j++) cq[j] = 1.5 * xexp(cq[j] < 1400 ? 0.5 * cq[j] : 700) * (xexp(lflip) + xexp(odd[j]));
  }
  // Gibbs update of all variant states. The probability of leaving "clean" is at most e^(misfit/2)/p per alternative, so one
  // uniform number settles most variants without looking further. Once a state changes, the bound of its neighbours no longer
  // holds: they are looked at in full (redo)
  void states(Rng& r) {
    const Par t = par();
    misfit(t);
    std::fill(redo.begin(), redo.end(), 0);
    for (int j = 0; j < p; j++) {
      const D u = r.u();
      if (ing[j] || !judged(j) || (st[j] == CLEAN && !redo[j] && u > cq[j])) continue;
      const int now = st[j];
      D l[3], m = NONE, n = 0;
      for (int k = 0; k < c.states; k++) {
        l[k] = k == FLIP && kind[j] ? NONE : local(j, k, t);
        m = most(m, l[k]);
      }
      for (int k = 0; k < c.states; k++) n += xexp(l[k] - m);
      int to = CLEAN;
      D a = 0;
      for (int k = c.states - 1; k > 0 && to == CLEAN; k--) {
        a += xexp(l[k] - m) / n;
        if (u < a) to = k;
      }
      set(j, to);
      if (to == now || kind[j]) continue;
      if (ek[j] >= 0) redo[ek[j]] = 1;
      around(j, [&](int x) {
        redo[x] = 1;
        if (ek[x] >= 0) redo[ek[x]] = 1;
      });
    }
  }
  // All allele codings at once, given outliers, signals and levels. An innovation depends on the coding of a variant and of the
  // one that predicts it, so the codings are drawn exactly, along the tree. One by one, a group of variants that is coded the
  // wrong way round could not turn over
  void codings(Rng& r) {
    const Par t = par();
    const D A2 = SQA * t.a * t.a + 0.5 * SQN * t.nug * t.nug;
    // w: log weight of every pair (coding of j, coding of its predictor), hang: of everything that hangs on j, for its two
    // codings
    D *w = pairs.data(), *hang = w + (size_t)4 * p;
    std::fill(hang, hang + (size_t)2 * p, 0.0);
    for (int i = p - 1; i >= 0; i--) {
      const int j = ord[i], k = ek[j];
      if (on[j] == 0) continue;
      for (int b = 0; b < (k < 0 ? 1 : 2); b++) {
        const D x = k < 0 ? 0 : (b ? -z0[k] : z0[k]) - mu[k], e = mu[j] + eb[j] * x,
                v = k < 0 ? evar(j, t)
                          : eh[j] + ev[j] + t.phi * (eh[j] * (T + c.s2 * q[j]) + eu[j] * x * x) + (t.a + t.nug) * ea[j] +
                                A2 * e * e + c.eps,
                l = -0.5 * xlog(v), d0 = z0[j] - e, d1 = -z0[j] - e;
        w[4 * j + b] = l - 0.5 * d0 * d0 / v + hang[2 * j];
        w[4 * j + 2 + b] = l - 0.5 * d1 * d1 / v + hang[2 * j + 1] + lflip;
        const D x0 = w[4 * j + b], x1 = w[4 * j + 2 + b];
        if (k >= 0) hang[2 * k + b] += std::fabs(x0 - x1) > 37 ? most(x0, x1) : join(x0, x1);
      }
    }
    bool any = false;
    for (int i = 0; i < p; i++) {
      const int j = ord[i], b = ek[j] < 0 ? 0 : st[ek[j]] == FLIP;
      if (on[j] == 0) continue;
      const D u = r.u();
      const int to = xlog(u / (1 - u)) < w[4 * j + 2 + b] - w[4 * j + b] ? FLIP : CLEAN;
      if (to == st[j]) continue;
      any = true;
      touch(j);
      st[j] = to;
      z[j] = to == FLIP ? -z0[j] : z0[j];
      kv[j] += z[j] - mu[j] - kap[j];
      kap[j] = z[j] - mu[j];
    }
    if (any) edges();
  }
  // new levels. The steps on signals integrate the LD-error level out, so it is drawn first, then shrinkage and noise given it
  void levels(Rng& r, D* occupancy) {
    weigh();
    ip = cat(lw.data(), G.nP, r.u());
    if (occupancy)
      for (int i = 0; i < G.nP; i++) occupancy[i] += xexp(lw[i]);
    D L[64];
    along(par(), 0, G.a, G.nA, L);
    for (int i = 0; i < G.nA; i++) L[i] += G.lap[i * G.nP + ip];
    ia = cat(L, G.nA, r.u());
    if (G.nN > 1) {
      along(par(), 2, G.nug, G.nN, L);
      for (int i = 0; i < G.nN; i++) L[i] += G.ln[i];
      iu = cat(L, G.nN, r.u());
    }
  }
};

struct Out {
  vector<int> sw, ptr, idx;
  vector<float> val;
};
// the data sets in which a signal acts, any number of them: 256 in place, more on the heap. one: the signal has one effect in all data
// sets in which it can act
struct Mask {
  static constexpr int WORDS = 4;
  uint64_t in[WORDS] = {0};
  vector<uint64_t> more;
  bool one = false;
  Mask() = default;
  explicit Mask(int n) : more(n > 64 * WORDS ? (n + 63) / 64 - WORDS : 0) {}
  static Mask of(int n, int d) {
    Mask m(n);
    m.set(d);
    return m;
  }
  uint64_t& word(int i) { return i < WORDS ? in[i] : more[i - WORDS]; }
  uint64_t word(int i) const { return i < WORDS ? in[i] : more[i - WORDS]; }
  int words() const { return WORDS + (int)more.size(); }
  void set(int d) { word(d >> 6) |= 1ull << (d & 63); }
  bool has(int d) const { return word(d >> 6) >> (d & 63) & 1; }
  int size() const {
    int k = 0;
    for (int i = 0; i < words(); i++) k += std::popcount(word(i));
    return k;
  }
  bool only(int d) const { return has(d) && size() == 1; }
  void join(const Mask& o) {
    for (int i = 0; i < words(); i++) word(i) |= o.word(i);
    one |= o.one;
  }
};
// a signal acts in a non-empty subset of the n data sets; every size of subset is equally likely, and so is every subset of one
// size. x: log Bayes factor of the signal in each data set (NONE: impossible there)
struct Subsets {
  int n;
  vector<D> ls, e, F, B, N; // ls: log prior of one subset of every size; the others: work space
  Subsets(int n_) : n(n_), ls(n_ + 1), e(n_ + 1), F((size_t)(n_ + 1) * (n_ + 1)), B(n_ + 1), N(n_ + 1) {
    D b = 1; // number of subsets of size s, over 2^shift, so that it stays a finite number for any n
    int shift = 0;
    for (int s = 1; s <= n; s++) {
      b = b * (n - s + 1) / s;
      for (; b > 0x1p900; shift += 800) b *= 0x1p-800;
      for (; b < 0x1p100 && shift; shift -= 800) b *= 0x1p800;
      ls[s] = -xlog(n * b) - (shift ? shift * 0.6931471805599453 : 0);
    }
  }
  D prior(const Mask& m) const { return ls[m.size()]; }
  D mean(const D* x) {
    if (n == 1) return x[0];
    e[0] = 0;
    for (int i = 1; i <= n; i++) e[i] = NONE;
    for (int d = 0; d < n; d++)
      if (x[d] > NONE / 2)
        for (int i = d + 1; i > 0; i--) e[i] = join(e[i], e[i - 1] + x[d]);
    D y = NONE;
    for (int i = 1; i <= n; i++) y = join(y, e[i] + ls[i]);
    return y;
  }
  // at(d, i): weight of i data sets among the first d
  D& at(int d, int i) { return F[(size_t)d * (n + 1) + i]; }
  void head(const D* x) {
    for (int i = 0; i <= n; i++) at(0, i) = i ? NONE : 0;
    for (int d = 0; d < n; d++)
      for (int i = 0; i <= n; i++) at(d + 1, i) = i && x[d] > NONE / 2 ? join(at(d, i), at(d, i - 1) + x[d]) : at(d, i);
  }
  // posterior probability that the signal acts in each data set. B[i]: weight of i among the first d, all later data sets summed
  // over
  void act(const D* x, D* a) {
    if (n == 1) {
      a[0] = 1;
      return;
    }
    D all = NONE;
    head(x);
    for (int i = 0; i <= n; i++) B[i] = ls[i];
    for (int i = 1; i <= n; i++) all = join(all, at(n, i) + ls[i]);
    for (int d = n - 1; d >= 0; d--) {
      const bool ok = x[d] > NONE / 2;
      D y = NONE;
      if (ok)
        for (int i = 0; i <= d; i++) y = join(y, at(d, i) + x[d] + B[i + 1]);
      a[d] = xexp(y - all);
      for (int i = 0; i <= n; i++) {
        N[i] = i ? B[i] : NONE;
        if (ok && i < n) N[i] = join(N[i], B[i + 1] + x[d]);
      }
      B.swap(N);
    }
  }
  Mask draw(const D* x, Rng& r) {
    Mask m(n);
    if (n == 1) {
      m.set(0);
      return m;
    }
    head(x);
    for (int i = 1; i <= n; i++) e[i - 1] = at(n, i) + ls[i];
    int k = cat(e.data(), n, r.u()) + 1;
    for (int d = n - 1; d >= 0 && k; d--)
      if (x[d] > NONE / 2 && xlog(r.u()) < at(d, k - 1) + x[d] - at(d + 1, k)) {
        m.set(d);
        k--;
      }
    return m;
  }
};
// n data sets say exp(B lam - A lam^2 / 2) about the effect lam of a signal, whose prior variance is v0 in each (widened to v if the
// effect is larger). Log ratio of the evidence for one effect per allele, up to relative differences of 0, .1, .2, .42 or 1 between the
// data sets (correlation rho), and for effects that have nothing to do with each other. Effects are measured in units of what each data
// set knows, v0 / scale. a: room for 2 n numbers
static D agree(int n, const D* A, const D* B, const D* v0, const D* v, D scale, D* a) {
  static const D rho[5] = {1, 0.99, 0.96, 0.85, 0.5};
  D *b = a + n, own = 0, sa = 0, sb = 0, L[5], M = NONE, s = 0;
  for (int d = 0; d < n; d++) {
    const D k = v0[d] / scale;
    own += 0.5 * (xlog(v0[d] / v[d]) - xlog(1 + v[d] * A[d]) + v[d] * B[d] * B[d] / (1 + v[d] * A[d]));
    sa += a[d] = A[d] * k;
    sb += b[d] = B[d] * std::sqrt(k);
  }
  const D e = sa > 1e-12 ? sb / sa : 0, w = most(scale, e * e);
  for (int i = 0; i < 5; i++) {
    const D tau = (1 - rho[i]) * w;
    D l = 0.5 * xlog(scale / w), pa = 0, pb = 0;
    for (int d = 0; d < n; d++) {
      const D u = 1 + tau * a[d];
      l += 0.5 * (tau * b[d] * b[d] / u - xlog(u));
      pa += a[d] / u;
      pb += b[d] / u;
    }
    const D u = 1 + rho[i] * w * pa;
    L[i] = l + 0.5 * (rho[i] * w * pb * pb / u - xlog(u));
    M = most(M, L[i]);
  }
  for (int i = 0; i < 5; i++) s += xexp(L[i] - M) / 5;
  return M + xlog(s) - own;
}
// state of the causal set at one sweep, kept for the comparison with a polygenic background; H: entropy of every location
struct Snap {
  int K = 0;
  vector<int> g;
  vector<Mask> m;
  vector<D> H;
};
// sampler over causal sets. A signal acts in a non-empty subset of the data sets, every size of subset being equally likely; with
// one data set this is the plain model
struct Chain {
  vector<Snap> snaps;
  const int p, nD, Kmax;
  const Model c;
  const D lp;
  const D* lpw;
  Rng r;
  vector<Data*> t;
  int K = 0;
  vector<int> g;
  vector<Mask> gm;
  const D rate;
  vector<D> further; // log expected number of further signals when there are k
  Subsets parts;
  vector<D> xs, acts, fourA, H;
  vector<D> bf, lo, one; // one: probability that a signal has one effect in all data sets in which it can act
  vector<char> at;
  vector<int> near, now, then;
  struct Seen {
    vector<D> bf, lo, one;
    vector<int> near;
    vector<vector<D>> lbf;
  } aside;
  // sums over recorded sweeps
  Out* out = nullptr;
  D *pip = nullptr, *own = nullptr, *Kh = nullptr, *info = nullptr, *sf = nullptr, *hp = nullptr, *beta_sum = nullptr, *elbo_sum = nullptr;
  Chain(const Input* in, const Grids* gr, int nD_, const Model& m, const D* lpw_, D rate_, int Kmax_, uint64_t seed)
      : p(in[0].R->p), nD(nD_), Kmax(Kmax_), c(m), lp(xlog((D)p)), lpw(lpw_), r(seed), rate(rate_), parts(nD_), xs(nD_), acts(nD_),
        fourA((size_t)6 * nD_), bf(p), lo(p), one(p), at(p, 0) {
    for (int d = 0; d < nD; d++) t.push_back(new Data(in[d], gr[d], m));
    aside = Seen{vector<D>(p), vector<D>(p), vector<D>(p), {}, vector<vector<D>>(nD, vector<D>(p))};
  }
  // a known rate, or the rate learned from k signals if the expected number is anywhere between 0 and 1: E[rate | k] =
  // (k+1) b/a, where a and b are the sums of k!/i! over i > k and i > k + 1
  D more(int n) {
    for (int k = (int)further.size(); k <= n; k++) {
      D a = 0, b = 0, f = 1;
      for (int i = k + 1; i < k + 40; i++) {
        f /= i;
        a += f;
        if (i > k + 1) b += f;
      }
      further.push_back(xlog(rate > 0 ? rate : (k + 1) * b / a));
    }
    return further[n];
  }
  // one more signal at j, which acts in the data sets m
  void put(int j, Mask m) {
    g.resize(K);
    gm.resize(K);
    g.push_back(j);
    gm.push_back(std::move(m));
    K++;
  }
  ~Chain() {
    for (Data* x : t) delete x;
  }
  // A signal acts in all data sets in which it can with one effect (ONE), or in any subset with effects that have nothing to do with each
  // other. The share of the first form is unknown, and learned from the n other signals of the region, of which `ones` have it:
  // (1 + ones) / (2 + n). lone, lany: log prior of the two forms for the next signal
  D lone = 0, lany = 0;
  void share(int ones, int n) {
    lone = nD > 1 ? xlog((1.0 + ones) / (2 + n)) : NONE;
    lany = nD > 1 ? xlog((1.0 + n - ones) / (2 + n)) : 0;
  }
  void share() { // given the signals in place
    int n = 0, ones = 0;
    for (int k = 0; k < K; k++)
      if (at[g[k]]) {
        n++;
        ones += gm[k].one;
      }
    share(ones, n);
  }
  // log prior of the data sets m in which the next signal acts, both forms together. C: log ratio of the evidence for one effect and for
  // independent ones
  D sub(const Mask& m, D C = 0) const {
    const D a = parts.prior(m) + lany;
    return m.one ? join(a, C + lone) : a;
  }
  // the data sets in which a signal at j can act
  Mask able(int j) const {
    Mask m(nD);
    for (int d = 0; d < nD; d++)
      if (t[d]->lbf[j] > NONE / 2) m.set(d);
    return m;
  }
  // log Bayes factor of a signal at j that acts with one effect in all data sets in which it can: the independent evidence of the
  // data sets, corrected by the ratio of the two integrals over the effects as far as the reference is right about the variant
  D shared(int j) {
    const D* x = logs(j);
    D y = 0, sure = 1, *A = fourA.data(), *B = A + nD, *v0 = B + nD, *v = v0 + nD;
    int n = 0;
    bool any = false;
    for (int d = 0; d < nD; d++) {
      if (x[d] <= NONE / 2) continue;
      any = true;
      y += x[d];
      const Data& q = *t[d];
      if (q.silent(j)) continue;
      A[n] = q.An[j];
      B[n] = q.Bn[j];
      v0[n] = q.pv[j];
      v[n++] = most(q.pv[j], q.Y2[j]);
      sure *= q.Gn[j];
    }
    if (!any) return NONE;
    if (n < 2) return y;
    const D C = agree(n, A, B, v0, v, c.v, v + nD);
    return y + (C > 0 ? C + xlog(sure + (1 - sure) * xexp(-C)) : xlog(most(1 - sure + sure * xexp(C), 1e-300)));
  }
  D both(int j) {
    const D a = parts.mean(logs(j)) + lany;
    if (nD == 1) return a;
    const D b = shared(j) + lone, y = join(a, b);
    one[j] = y > NONE / 2 ? xexp(b - y) : 0;
    return y;
  }
  const D* logs(int j) {
    for (int d = 0; d < nD; d++) xs[d] = t[d]->lbf[j];
    return xs.data();
  }
  bool coin(D a) {
    const D u = r.u();
    return xlog(u / (1 - u)) < a;
  }
  bool given(int d, int skip) {
    now.clear();
    for (int k = 0; k < K; k++)
      if (k != skip && gm[k].has(d) && !t[d]->silent(g[k])) now.push_back(g[k]);
    if (!t[d]->cond(now.data(), (int)now.size())) return false;
    t[d]->edges();
    return true;
  }
  // log mean Bayes factor of one more signal over all data sets, and its location posterior bf. Only the variants (`near`) and
  // LD-error levels are evaluated whose share cannot be ruled out by a bound; what is left out is below 1e-7 of the total. The
  // whole evaluation is skipped if the mean cannot exceed `enough`
  D look(int must = -1, D enough = NONE) {
    share();
    for (Data* x : t) {
      x->loads();
      x->bound();
    }
    D* o = lo.data();
    int b = -1;
    D m = NONE;
    for (int j = 0; j < p; j++) {
      if (at[j]) continue;
      D y = lpw ? lpw[j] : 0, n = 0;
      for (Data* x : t)
        if (x->ub[j] > NONE / 2) {
          y += x->ub[j];
          n++;
        }
      if (n > 0 && y > m) {
        m = y;
        b = j;
      }
    }
    std::fill(bf.begin(), bf.end(), 0.0);
    near.clear();
    if (b < 0) {
      std::fill(one.begin(), one.end(), 0.0);
      for (int j = 0; j < p; j++) {
        bf[j] = 1.0 / p;
        near.push_back(j);
      }
      return NONE;
    }
    near.push_back(b);
    for (Data* x : t) {
      x->all();
      x->exact(&b, 1, nD > 1);
    }
    const D low = pool() - 16; // the most promising variant sets the scale
    D rest = 0;
    for (Data* x : t) rest += most(x->hi, x->hu);
    for (int j = 0; j < p; j++) o[j] = at[j] ? NONE : lpw ? lpw[j] : 0;
    for (Data* x : t) {
      const D y = 1 + x->levels_above(low - (rest - most(x->hi, x->hu)));
      const D *u = x->ub.data(), *w = x->un.data();
      if (nD == 1)
        for (int j = 0; j < p; j++) o[j] += most(u[j] * y, w[j]);
      else
        for (int j = 0; j < p; j++) o[j] += most(most(u[j] * y, w[j]), 0);
    }
    if (enough > NONE) {
      D G = NONE, y = 0;
      for (int j = 0; j < p; j++) G = most(G, o[j]);
#if defined(__GNUC__) && !defined(__clang__) // needs -fopenmp-simd
#pragma omp simd reduction(+ : y)
#endif
      for (int j = 0; j < p; j++) y += xexp(o[j] - G);
      if (G + xlog(y) - lp < enough) return NONE;
    }
    bf[b] = 0;
    near.clear();
    for (int j = 0; j < p; j++)
      if (o[j] > low || j == must || j == b) near.push_back(j);
    for (Data* x : t) {
      x->exact(near.data(), (int)near.size(), nD > 1);
      if (x->nest && !near.empty()) {
        vector<int> ref_c, low_n, full_n;
        for (int jc : near) {
          if (x->lbf[jc] <= NONE / 2) continue;
          if (x->own[jc] > 0) low_n.push_back(jc);
          else full_n.push_back(jc);
        }
        if (!low_n.empty()) {
          auto cmp_l = [&](int a, int b_) { return x->lbf[a] > x->lbf[b_]; };
          if (low_n.size() > 4) { std::partial_sort(low_n.begin(), low_n.begin() + 4, low_n.end(), cmp_l); low_n.resize(4); }
          if (full_n.size() > 4) { std::partial_sort(full_n.begin(), full_n.begin() + 4, full_n.end(), cmp_l); full_n.resize(4); }
          ref_c = low_n;
          ref_c.insert(ref_c.end(), full_n.begin(), full_n.end());
        }
        auto data_lml = [&](Data& dx) -> D {
          D ll = dx.weigh();
          if (dx.K > 0) {
            D *A = dx.matA((size_t)dx.K * dx.K), *u = dx.vecU(dx.K), q_, l_;
            for (int a = 0; a < dx.K; a++) {
              u[a] = dx.z[dx.g[a]];
              for (int b_ = 0; b_ < dx.K; b_++) {
                A[a * dx.K + b_] = dx.rg[a][dx.g[b_]] * (1 + std::min(dx.own[dx.g[a]], dx.own[dx.g[b_]]))
                                   + (a == b_ ? dx.G.nug[dx.iu] : 0);
                for (int c_ = 0; c_ < dx.K; c_++)
                  A[a * dx.K + b_] += dx.rg[a][dx.g[c_]] * most(dx.pv[dx.g[c_]], dx.w[c_] * dx.w[c_]) * dx.rg[b_][dx.g[c_]];
              }
            }
            if (!normal(dx.K, A, u, q_, l_, dx.vecC(dx.K))) return NONE;
            ll -= 0.5 * (q_ + l_);
          }
          return ll;
        };
        const int K0 = x->K;
        then.assign(x->g.begin(), x->g.begin() + K0);
        const D L0 = ref_c.empty() ? NONE : data_lml(*x);
        if (L0 > NONE / 2) {
          now = then;
          now.push_back(-1);
          for (int jc : ref_c) {
            if (x->lbf[jc] <= NONE / 2) continue;
            now[K0] = jc;
            if (x->cond(now.data(), K0 + 1)) {
              x->edges();
              const D L1 = data_lml(*x);
              x->lbf[jc] = L1 > NONE / 2 ? (L1 - L0) : NONE;
            } else {
              x->lbf[jc] = NONE;
            }
          }
          x->cond(then.data(), K0);
          x->edges();
          x->weigh();
        }
      }
    }
    return pool();
  }
  D pool() {
    D *o = lo.data(), *b = bf.data(), G = NONE, y = 0;
    for (int j : near) {
      if (at[j]) {
        o[j] = NONE;
        continue;
      }
      o[j] = both(j);
      if (lpw) o[j] += lpw[j];
      G = most(G, o[j]);
    }
    for (int j : near) y += b[j] = xexp(o[j] - G);
    for (int j : near) b[j] /= y;
    return G + xlog(y) - lp;
  }
  D fresh(D enough = NONE) {
    for (int d = 0; d < nD; d++) {
      if (!given(d, -1)) return NONE;
      t[d]->weigh();
    }
    return look(-1, enough);
  }
  void place(int k) {
    const int j = draw(bf.data(), p, r.u());
    if (k == K) put(j, Mask(nD));
    g[k] = j;
    if (nD > 1 && r.u() < one[j]) {
      gm[k] = able(j);
      gm[k].one = true;
    } else
      gm[k] = parts.draw(logs(j), r);
    if (!gm[k].size()) gm[k].set(0);
    at[j] = 1;
  }
  // is variant i close enough to j, in the LD of data set d, to take over a signal from it? (limits the search, not the result)
  bool close(int d, int i, int j) const {
    const D q = t[d]->ld.row(j)[i];
    return i == j || q * q >= 0.1;
  }
  // the evaluation of all places for a signal that look() has left behind can be put aside and taken back
  void swap(Seen& o) {
    std::swap(bf, o.bf);
    std::swap(lo, o.lo);
    std::swap(one, o.one);
    std::swap(near, o.near);
    for (int d = 0; d < nD; d++) std::swap(t[d]->lbf, o.lbf[d]);
  }
  // Joint step on the state of variant j in data set d and the place of signal k, all else fixed and the LD-error level
  // integrated out: either k sits at j, whose state is free, or j is flipped or an outlier and k sits close to it. A new state is
  // proposed from the tree alone and accepted by the ratio of the evidence of k, summed over the places it may have. E: evidence
  // of k at the present states, if look() was the last to touch it (known)
  void exchange(int d, int j, int k, D& E, bool& known) {
    Data& x = *t[d];
    const int now = x.st[j];
    D l[3], a = 0;
    for (int s = 0; s < c.states; s++) l[s] = s == FLIP && x.kind[j] ? NONE : a += x.turn(j, s);
    x.turn(j, now);
    const int to = cat(l, c.states, r.u());
    if (to == now) return;
    auto here = [&](int i) { return i == j || (x.st[j] != CLEAN && close(d, i, j)); };
    auto sum = [&] {
      D y = NONE;
      for (int i : near)
        if (here(i)) y = join(y, lo[i]);
      return y;
    };
    if (!known) E = look(g[k]);
    known = true;
    const D u = sum();
    swap(aside);
    x.turn(j, to);
    x.renew(true);
    const D e = look(j), v = sum();
    if (v > NONE / 2 && xlog(r.u()) < v - u) {
      D y = 0;
      vector<D> all(bf);
      for (int i : near) y += bf[i] = here(i) ? xexp(lo[i] - v) : 0;
      for (int i : near) bf[i] /= y;
      place(k);
      at[g[k]] = 0;
      bf = all;
      E = e;
    } else {
      x.turn(j, now);
      x.renew(true);
      swap(aside);
    }
  }
  // log evidence for signal k given all others, after the joint steps on the states of the variants around it
  D others(int k) {
    at[g[k]] = 0;
    for (int d = 0; d < nD; d++)
      if (!given(d, k)) {
        std::fill(bf.begin(), bf.end(), 0.0);
        std::fill(one.begin(), one.end(), 0.0);
        bf[g[k]] = 1;
        near.assign(1, g[k]);
        return NONE;
      }
    for (int d = 0; d < nD; d++) t[d]->weigh();
    D E = NONE;
    bool known = false;
    if (c.states > 1)
      for (int d = 0; d < nD; d++)
        for (int j = 0; j < p; j++)
          if (t[d]->judged(j) && !at[j] && (g[k] == j || (t[d]->st[j] != CLEAN && close(d, g[k], j)))) exchange(d, j, k, E, known);
    return known ? E : look(g[k]);
  }
  // A variant that disagrees with its surroundings carries a signal, or its allele is flipped, or its z-score is wrong. Step
  // between these explanations for every variant that has one of them: flipped or an outlier without a signal, or a signal of its
  // own (acting in this data set only) with the allele as coded or flipped. The next one is drawn from quick weights, which
  // settle most variants, and accepted by the exact ones
  void explain() {
    static const int to[4] = {FLIP, OUTLIER, CLEAN, FLIP}; // the last two with a signal
    for (int d = 0; d < nD; d++) {
      Data& x = *t[d];
      bool ready = false;
      for (int j = 0; j < p; j++) {
        int k = 0;
        while (k < K && g[k] != j) k++;
        const bool own = k < K && gm[k].only(d);
        if (x.kind[j] || !(own || (k == K && x.st[j] != CLEAN && K < Kmax))) continue;
        if (own || !ready) {
          if (!given(d, own ? k : -1)) return;
          x.weigh();
          x.loads(false);
          ready = !own;
        }
        at[j] = 0;
        share();
        at[j] = own;
        const D signal = sub(Mask::of(nD, d)) + more(own ? K - 1 : K) - lp + (lpw ? lpw[j] : 0);
        const int now = own ? (x.st[j] == CLEAN ? 2 : 3) : x.st[j] == FLIP ? 0 : 1;
        D l[4] = {NONE, NONE, NONE, NONE}, a = x.turn(j, CLEAN);
        l[2] = a + x.single(j, true) + signal;
        a += x.turn(j, FLIP);
        l[0] = a;
        l[3] = a + x.single(j, true) + signal;
        if (c.states > OUTLIER) l[1] = a += x.turn(j, OUTLIER);
        const int i = cat(l, 4, r.u());
        x.turn(j, to[i]);
        if (i == now) continue;
        auto lack = [&](int e) { // of the quick weight of explanation e, which must be the present state of j
          if (e < 2) return 0.0;
          const D q = x.single(j, true);
          return x.single(j, false) - q;
        };
        a = lack(i);
        x.turn(j, to[now]);
        a -= lack(now);
        if (xlog(r.u()) > a) continue;
        x.turn(j, to[i]);
        if (i >= 2 && !own) {
          put(j, Mask::of(nD, d));
          at[j] = 1;
          ready = false;
        } else if (i < 2 && own)
          drop(k);
      }
    }
  }
  void record(int it) {
    const D* b = bf.data();
    for (int j : near) {
      pip[j] += b[j];
      if (b[j] > 1e-6) {
        out->idx.push_back(j);
        out->val.push_back((float)b[j]);
        if (nD > 1) {
          const D* x = logs(j);
          D* a = acts.data();
          parts.act(x, a);
          for (int d = 0; d < nD; d++) own[(size_t)d * p + j] += b[j] * (one[j] * (x[d] > NONE / 2) + (1 - one[j]) * a[d]);
        }
      }
    }
    if ((int)out->idx.size() > out->ptr.back()) {
      out->sw.push_back(it);
      out->ptr.push_back((int)out->idx.size());
    }
  }
  void drop(int k) {
    at[g[k]] = 0;
    g[k] = g[K - 1];
    gm[k] = gm[K - 1];
    K--;
  }
  // log density of the present explanation of the data (causal set, states of the variants, shrinkage and noise; averaged over
  // the LD-error level)
  D density() {
    D L = 0;
    for (int k = 0, ones = 0; k < K; ones += gm[k++].one) {
      share(ones, k);
      L += more(k) - lp + sub(gm[k]) + (lpw ? lpw[g[k]] : 0);
    }
    for (int d = 0; d < nD; d++) {
      if (!given(d, -1)) return NONE;
      Data& x = *t[d];
      L += x.weigh() + x.G.ln[x.iu];
      for (int j = 0; j < p; j++) L += x.st[j] != CLEAN && !x.kind[j] ? x.state(j) : 0;
      D *A = x.matA((size_t)x.K * x.K), *u = x.vecU(x.K), q, l;
      for (int a = 0; a < x.K; a++) {
        u[a] = x.z[x.g[a]];
        for (int b = 0; b < x.K; b++) {
          A[a * x.K + b] = x.nest
              ? x.rg[a][x.g[b]] * (1 + std::min(x.own[x.g[a]], x.own[x.g[b]])) + (a == b ? x.G.nug[x.iu] : 0)
              : x.rg[a][x.g[b]] + (a == b ? x.own[x.g[a]] + x.G.nug[x.iu] : 0);
          for (int c_ = 0; c_ < x.K; c_++) A[a * x.K + b] += x.rg[a][x.g[c_]] * most(x.pv[x.g[c_]], x.w[c_] * x.w[c_]) * x.rg[b][x.g[c_]];
        }
      }
      if (x.K && !normal(x.K, A, u, q, l, x.vecC(x.K))) return NONE;
      if (x.K) L -= 0.5 * (q + l);
    }
    return L;
  }
  // an explanation of the data: causal set, states of the variants, noise levels
  struct State {
    D L = NONE; // its log density
    int K = 0;
    vector<int> g;
    vector<Mask> gm;
    vector<vector<signed char>> st;
    vector<int> level;
  };
  State save() {
    State s;
    s.L = density();
    s.K = K;
    s.g.assign(g.begin(), g.begin() + K);
    s.gm.assign(gm.begin(), gm.begin() + K);
    for (Data* x : t) {
      s.st.push_back(x->st);
      s.level.insert(s.level.end(), {x->ia, x->ip, x->iu});
    }
    return s;
  }
  void load(const State& s) {
    std::fill(at.begin(), at.end(), 0);
    K = s.K;
    g.assign(s.g.begin(), s.g.begin() + K);
    gm.assign(s.gm.begin(), s.gm.begin() + K);
    for (int j : g) at[j] = 1;
    for (int d = 0; d < nD; d++) {
      Data& x = *t[d];
      x.take(s.st.empty() ? vector<signed char>(p, CLEAN) : s.st[d]);
      x.ia = s.level.empty() ? 0 : s.level[3 * d];
      x.ip = s.level.empty() ? 0 : s.level[3 * d + 1];
      x.iu = s.level.empty() ? 0 : s.level[3 * d + 2];
    }
  }
  void sweep(int it, bool keep) {
    for (int d = 0; d < nD; d++) {
      Data& x = *t[d];
      given(d, -1);
      x.levels(r, keep ? hp + (size_t)d * x.G.nP : nullptr);
      if (c.states > 1) {
        if (it % 4 == 0) x.codings(r);
        x.states(r);
      }
      if (keep) {
        const Par q = x.par();
        D* f = info + 4 * d;
        f[0] += q.a;
        f[1] += q.phi;
        f[2] += q.nug;
        f[3] += x.T;
        D* s = sf + (size_t)2 * p * d;
        if (c.states > 1)
          for (int j = 0; j < p; j++)
            if (x.st[j] != CLEAN) s[(size_t)(x.st[j] - 1) * p + j] += 1;
      }
    }
    if (c.states > 1) explain();
    // every signal in turn, in rotated order: the last one is a uniform pick and doubles as the candidate for removal
    const int n = K, first = K ? std::min((int)(r.u() * K), K - 1) : 0;
    int last = -1;
    D El = 0;
    H.resize(n);
    for (int i = 0; i < n; i++) {
      const int k = (first + i) % n;
      const D E = others(k);
      if (keep) {
        record(it);
        H[k] = 0;
        if (it % 2 == 1)
          for (int j : near)
            if (bf[j] > 1e-300) H[k] -= bf[j] * xlog(bf[j]);
      }
      place(k);
      last = k;
      El = E;
    }
    if (keep && it % 2 == 1) {
      Snap q;
      q.K = K;
      q.g.assign(g.begin(), g.begin() + K);
      q.m.assign(gm.begin(), gm.begin() + K);
      q.H = H;
      snaps.push_back(std::move(q));
    }
    if (r.u() < 0.5) {
      if (K < Kmax) {
        const D enough = xlog(r.u()) - more(K) + xlog(K + 1.0);
        if (fresh(enough) > enough) place(K);
      }
    } else if (last >= 0 && xlog(r.u()) < xlog((D)K) - more(K - 1) - El)
      drop(last);
    if (keep) {
      Kh[K] += 1;
      if (elbo_sum) elbo_sum[0] += save().L;
      if (beta_sum) {
        for (int d = 0; d < nD; d++) {
          const Data& td = *t[d];
          const int kd = td.K;
          if (kd <= 0) continue;
          Data& w = *t[d];
          D *A_m = w.matA((size_t)2 * kd * kd), *Inv_m = A_m + (size_t)kd * kd, *rhs = w.vecU(kd);
          for (int a = 0; a < kd; a++) {
            rhs[a] = td.z[td.g[a]];
            const D inv_va = 1.0 / most(td.pv[td.g[a]], 1e-6);
            for (int b = 0; b < kd; b++) {
              const D r_ab = td.rg[a][td.g[b]];
              A_m[a * kd + b] = td.nest
                  ? r_ab * (1.0 + std::min(td.own[td.g[a]], td.own[td.g[b]])) + (a == b ? inv_va + td.G.nug[td.iu] : 0)
                  : r_ab + (a == b ? inv_va + td.own[td.g[a]] + td.G.nug[td.iu] : 0);
            }
          }
          if (invert(kd, A_m, Inv_m)) {
            for (int a = 0; a < kd; a++) {
              D s_v = 0;
              for (int b = 0; b < kd; b++) s_v += Inv_m[a * kd + b] * rhs[b];
              beta_sum[(size_t)d * p + td.g[a]] += s_v;
            }
          }
        }
      }
    }
  }
};

// eigenvectors of a symmetric matrix by Jacobi rotations: A (destroyed) -> eigenvalues on the diagonal, U'A U = diag, rows of U
// are the vectors. Off-diagonal elements below 1e-10 of the mean eigenvalue are left alone
static void jacobi(int m, vector<D>& A, vector<D>& U) {
  U.assign((size_t)m * m, 0);
  D tiny = 0;
  for (int i = 0; i < m; i++) {
    U[(size_t)i * m + i] = 1;
    tiny += 1e-10 * std::fabs(A[(size_t)i * m + i]) / m;
  }
  bool done = false;
  for (int sweep = 0; sweep < 40 && !done; sweep++) {
    done = true;
    for (int i = 0; i < m; i++)
      for (int j = i + 1; j < m; j++) {
        const D a = A[(size_t)i * m + j];
        if (std::fabs(a) <= tiny) continue;
        done = false;
        const D th = (A[(size_t)j * m + j] - A[(size_t)i * m + i]) / (2 * a),
                t = (th < 0 ? -1 : 1) / (std::fabs(th) + std::sqrt(1 + th * th)), c = 1 / std::sqrt(1 + t * t), s = t * c;
        for (int k = 0; k < m; k++) {
          const D x = A[(size_t)k * m + i], y = A[(size_t)k * m + j];
          A[(size_t)k * m + i] = c * x - s * y;
          A[(size_t)k * m + j] = s * x + c * y;
        }
        D *ai = &A[(size_t)i * m], *aj = &A[(size_t)j * m], *ui = &U[(size_t)i * m], *uj = &U[(size_t)j * m];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
        for (int k = 0; k < m; k++) {
          const D x = ai[k], y = aj[k], p_ = ui[k], q = uj[k];
          ai[k] = c * x - s * y;
          aj[k] = s * x + c * y;
          ui[k] = c * p_ - s * q;
          uj[k] = s * p_ + c * q;
        }
      }
  }
}
// Evidence of a causal set in a region that may also hold a polygenic background, with the size of the background integrated out.
// It is computed on the leading directions of the region: the eigenvectors of the LD matrix down to the point where even the
// largest background considered would only double the variance; what lies below is judged at the signals (fine scale). The noise
// levels are those read off the tree.
// Large regions are done in tiles, so that the work grows in proportion to the region: a log likelihood is a sum over variants
// (log det A = sum_j [log A]_jj, z'Az = sum_j z_j [Az]_j), every variant is counted once, in the core of one tile, and evaluated
// together with the variants in strongest LD with the core, its halo. Cores are runs of the depth-first order of the spanning
// tree, CORE mean LD scores long; a halo has HALO.
static D dot(const D* a, const D* b, int n) {
  D t = 0;
#if defined(__GNUC__) && !defined(__clang__) // needs -fopenmp-simd
#pragma omp simd reduction(+ : t)
#endif
  for (int j = 0; j < n; j++) t += a[j] * b[j];
  return t;
}
static void add(vector<D>& y, D f, const D* x) { // y += f x
  D* o = y.data();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
  for (size_t j = 0; j < y.size(); j++) o[j] += f * x[j];
}
// leading directions of a set of variants C, the first `core` of which are counted here: eigenvectors U (rows), square roots of
// the eigenvalues, scores y of the z-scores (variance 1 under pure sampling noise) and yc of their core part, share c of every
// direction that lies in the core, background load lam (1: as an average variant), noise of its own
struct Tile {
  int n, core, m = 0;
  vector<int> C;
  vector<D> U, root, y, yc, c, lam, own;
  Tile(const Data& x, vector<int> C_, int core_, D cut, D lb, const D* level)
      : n((int)C_.size()), core(core_), C(std::move(C_)) {
    // representatives: the variant with the largest residual LD score, again and again. Their residual LD rows, made orthonormal,
    // are the basis Q; one product with R per representative updates all LD scores and gives R Q as well
    const Ref& rf = x.ld.f;
    const int m_ref = rf.n;
    bool use_mf = (!rf.R && !rf.ptr && !rf.Xo.empty() && rf.Yo.empty() && m_ref > 0 && m_ref * 2 < n);
    vector<D> Xc, x_diag;
    if (use_mf) {
      Xc.resize((size_t)n * m_ref);
      x_diag.resize(n);
      for (int i = 0; i < n; i++) {
        const D* src = rf.Xo.data() + (size_t)C[i] * m_ref;
        std::copy(src, src + m_ref, Xc.data() + (size_t)i * m_ref);
        x_diag[i] = dot(src, src, m_ref);
        // Only run matrix-free when row norms <= 1 + 1e-6 so Cauchy-Schwarz guarantees |dot| <= 1 (`rf.fix` is identity!)
        if (x_diag[i] > 1.0 + 1e-6) { use_mf = false; Xc.clear(); x_diag.clear(); break; }
      }
    }
    vector<D> R(use_mf ? 0 : (size_t)n * n), rest(n), score(n), Q, RQ, v(n), w(n), tmp_m(use_mf ? m_ref : 0);
    if (use_mf) {
      vector<D> G_m((size_t)m_ref * m_ref, 0.0);
      for (int i = 0; i < n; i++) {
        const D* xi = Xc.data() + (size_t)i * m_ref;
        for (int a = 0; a < m_ref; a++) {
          const D xa = xi[a];
          D* ga = G_m.data() + (size_t)a * m_ref;
          for (int b_ = 0; b_ <= a; b_++) ga[b_] += xa * xi[b_];
        }
      }
      for (int a = 0; a < m_ref; a++)
        for (int b_ = 0; b_ < a; b_++) G_m[(size_t)b_ * m_ref + a] = G_m[(size_t)a * m_ref + b_];
      for (int i = 0; i < n; i++) {
        const D* xi = Xc.data() + (size_t)i * m_ref;
        D sc = 0;
        for (int a = 0; a < m_ref; a++) sc += xi[a] * dot(&G_m[(size_t)a * m_ref], xi, m_ref);
        rest[i] = rf.one ? 1.0 : rf.fix(x_diag[i]);
        score[i] = sc + (rf.one ? (1.0 - x_diag[i] * x_diag[i]) : 0.0);
      }
    } else if (!rf.R && !rf.ptr && !rf.Xo.empty() && rf.Yo.empty()) {
      vector<D> Xc_d((size_t)n * m_ref);
      for (int i = 0; i < n; i++) {
        const D* src = rf.Xo.data() + (size_t)C[i] * m_ref;
        std::copy(src, src + m_ref, Xc_d.data() + (size_t)i * m_ref);
      }
      constexpr int JB = 64;
      for (int i0 = 0; i0 < n; i0 += 4) {
        const int i_end = std::min(i0 + 4, n);
        for (int j0 = 0; j0 <= i0; j0 += JB) {
          const int j_end = std::min(j0 + JB, n);
          if (i_end - i0 == 4) {
            const D* a0 = Xc_d.data() + (size_t)(i0 + 0) * m_ref;
            const D* a1 = Xc_d.data() + (size_t)(i0 + 1) * m_ref;
            const D* a2 = Xc_d.data() + (size_t)(i0 + 2) * m_ref;
            const D* a3 = Xc_d.data() + (size_t)(i0 + 3) * m_ref;
            const int j_lim = std::min(j_end, i0 + 4);
            for (int j = j0; j < j_lim; j++) {
              const D* b = Xc_d.data() + (size_t)j * m_ref;
              D s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#if defined(__GNUC__) && !defined(__clang__) // needs -fopenmp-simd
#pragma omp simd reduction(+ : s0, s1, s2, s3)
#endif
              for (int k_ = 0; k_ < m_ref; k_++) {
                const D bv = b[k_];
                s0 += a0[k_] * bv; s1 += a1[k_] * bv; s2 += a2[k_] * bv; s3 += a3[k_] * bv;
              }
              if (j <= i0 + 0) { const D v0 = (j == i0 + 0 && rf.one) ? 1.0 : rf.fix(s0); R[(size_t)(i0 + 0) * n + j] = R[(size_t)j * n + (i0 + 0)] = v0; }
              if (j <= i0 + 1) { const D v1 = (j == i0 + 1 && rf.one) ? 1.0 : rf.fix(s1); R[(size_t)(i0 + 1) * n + j] = R[(size_t)j * n + (i0 + 1)] = v1; }
              if (j <= i0 + 2) { const D v2 = (j == i0 + 2 && rf.one) ? 1.0 : rf.fix(s2); R[(size_t)(i0 + 2) * n + j] = R[(size_t)j * n + (i0 + 2)] = v2; }
              if (j <= i0 + 3) { const D v3 = (j == i0 + 3 && rf.one) ? 1.0 : rf.fix(s3); R[(size_t)(i0 + 3) * n + j] = R[(size_t)j * n + (i0 + 3)] = v3; }
            }
          } else {
            for (int i = i0; i < i_end; i++) {
              const D* ai = Xc_d.data() + (size_t)i * m_ref;
              const int j_lim = std::min(j_end, i + 1);
              for (int j = j0; j < j_lim; j++) {
                const D* bj = Xc_d.data() + (size_t)j * m_ref;
                D s_ = 0;
#if defined(__GNUC__) && !defined(__clang__) // needs -fopenmp-simd
#pragma omp simd reduction(+ : s_)
#endif
                for (int k_ = 0; k_ < m_ref; k_++) s_ += ai[k_] * bj[k_];
                const D v_ = (i == j && rf.one) ? 1.0 : rf.fix(s_);
                R[(size_t)i * n + j] = R[(size_t)j * n + i] = v_;
              }
            }
          }
        }
      }
    } else {
      for (int i = 0; i < n; i++)
        for (int j = 0; j <= i; j++) R[(size_t)i * n + j] = R[(size_t)j * n + i] = x.ld.f.at(C[i], C[j]);
    }
    if (!use_mf) {
      for (int i = 0; i < n; i++) {
        rest[i] = R[(size_t)i * n + i];
        score[i] = dot(&R[(size_t)i * n], &R[(size_t)i * n], n);
      }
    }
    vector<D> P; // residual LD rows of the representatives: R = P'P + what is left
    int k = 0;
    while (k < n) {
      int b = -1;
      D e = 0.25 * cut; // deep enough for the directions at the cut to be found to a few per cent
      for (int i = 0; i < n; i++)
        if (rest[i] >= 1e-3 && score[i] / rest[i] > e * (1 + 1e-9)) {
          e = score[i] / rest[i];
          b = i;
        }
      if (b < 0) break;
      if (use_mf) {
        const D* xb = Xc.data() + (size_t)b * m_ref;
        for (int i = 0; i < n; i++)
          v[i] = (i == b && rf.one) ? 1.0 : dot(Xc.data() + (size_t)i * m_ref, xb, m_ref);
      } else {
        const D* r = &R[(size_t)b * n];
        std::copy(r, r + n, v.begin());
      }
      for (int a = 0; a < k; a++) add(v, -P[(size_t)a * n + b], &P[(size_t)a * n]);
      for (D& y_v : v) y_v /= std::sqrt(rest[b]);
      if (use_mf) {
        std::fill(tmp_m.begin(), tmp_m.end(), 0.0);
        for (int i = 0; i < n; i++) {
          const D vi = v[i];
          const D* xi = Xc.data() + (size_t)i * m_ref;
          for (int k_ = 0; k_ < m_ref; k_++) tmp_m[k_] += vi * xi[k_];
        }
        for (int i = 0; i < n; i++)
          w[i] = dot(Xc.data() + (size_t)i * m_ref, tmp_m.data(), m_ref) + (rf.one ? (1.0 - x_diag[i]) * v[i] : 0.0);
      } else {
        for (int i = 0; i < n; i++) w[i] = dot(&R[(size_t)i * n], v.data(), n);
      }
      vector<D> q(v), Rq(w), left(w);
      for (int a = 0; a < k; a++) add(left, -dot(&P[(size_t)a * n], v.data(), n), &P[(size_t)a * n]);
      const D vv = dot(v.data(), v.data(), n);
      for (int i = 0; i < n; i++) {
        score[i] -= v[i] * (2 * left[i] - v[i] * vv);
        rest[i] -= v[i] * v[i];
      }
      P.insert(P.end(), v.begin(), v.end());
      for (int pass = 0; pass < 2; pass++)
        for (int a = 0; a < k; a++) {
          const D f = -dot(&Q[(size_t)a * n], q.data(), n);
          add(q, f, &Q[(size_t)a * n]);
          add(Rq, f, &RQ[(size_t)a * n]);
        }
      const D size = std::sqrt(dot(q.data(), q.data(), n));
      for (D& y : q) y /= size;
      for (D& y : Rq) y /= size;
      Q.insert(Q.end(), q.begin(), q.end());
      RQ.insert(RQ.end(), Rq.begin(), Rq.end());
      k++;
    }
    vector<D> M((size_t)k * k), V;
    for (int a = 0; a < k; a++)
      for (int b = 0; b <= a; b++) M[(size_t)a * k + b] = M[(size_t)b * k + a] = dot(&Q[(size_t)a * n], &RQ[(size_t)b * n], n);
    jacobi(k, M, V);
    for (int i = 0; i < k; i++) {
      const D th = M[(size_t)i * k + i];
      if (th < cut) continue;
      U.resize((size_t)(m + 1) * n, 0);
      D *u = &U[(size_t)m * n], t = 0, f = 0, fc = 0, s = 0;
      for (int b = 0; b < k; b++)
        for (int j = 0; j < n; j++) u[j] += V[(size_t)i * k + b] * Q[(size_t)b * n + j];
      for (int j = 0; j < n; j++) {
        t += u[j] * u[j] * x.own[C[j]];
        f += u[j] * x.z[C[j]];
        if (j + 1 == core) fc = f;
        if (j < core) s += u[j] * u[j];
      }
      root.push_back(std::sqrt(th));
      y.push_back(f / root[m]);
      yc.push_back(fc / root[m]);
      c.push_back(s);
      lam.push_back(th / lb);
      own.push_back((level[0] + level[2] + t) / th);
      m++;
    }
  }
};
// threads for n items: no more than asked for, or than there are processors if nothing was asked for
static int threads(int asked, int n) { return std::max(1, std::min(asked > 0 ? asked : (int)std::max(1u, std::thread::hardware_concurrency()), n)); }
struct Bulk {
  Data& x;
  const D* post;
  vector<Tile> tiles;
  D dirs = 0, noise, phi; // number of independent directions of the region; noise of its own at every variant; LD error
  static constexpr D CORE = 16, HALO = 8;
  // sizes of the background in units of the noise at an average variant, equally likely; if its size is known, that one. The number of
  // people sets no limit to them: a region may hold far more background than an average one of the genome
  static constexpr int NW = 10;
  D size[NW] = {0, .1, .2, .5, 1, 2, 4, 8, 15, 30}, largest = 30;
  // one signal as the leading directions of every tile see it: loading F, its core part Fc, shape S of the LD error; empty where
  // the signal has no LD with the tile
  struct View {
    vector<vector<D>> F, Fc, S;
  };
  std::map<int, View> views;
  std::map<std::pair<int, int>, vector<D>> quiet; // gain of a tile without LD to the signals, by tile and signal energy
  vector<int> home;                               // the tile whose core holds a variant
  // flip: share of the sweeps in which the allele of a variant was flipped, then in which it was an outlier; its state is the frequent one
  Bulk(Data& x_, const D* post_, const D* flip, const D* level, int n_threads = 0)
      : x(x_), post(post_), noise(level[0] + level[2]), phi(level[1]), home(x_.p, -1) {
    vector<signed char> st(x.p);
    for (int j = 0; j < x.p; j++) st[j] = flip[j] > 0.5 ? FLIP : flip[x.p + j] > 0.5 ? OUTLIER : CLEAN;
    x.take(st);
    const vector<int> line = walk();
    const D N = (D)line.size(), lb = 1 + x.in.r2bar * (N - 1); // mean LD score
    if (N < 1) return;
    dirs = N / lb;
    known = (int)N;
    if (x.in.ground >= 0) std::fill(size, size + NW, x.in.ground * lb);
    largest = most(largest, size[NW - 1]);
    static constexpr int TILE_CAP = 2048;
    const int T = std::min((int)std::ceil(CORE * lb), TILE_CAP), k = (int)std::ceil(N / T);
    vector<int> cut{0};
    for (int i = 1; i < k; i++) cut.push_back(quietest(line, (int)(N * i / k), T / 4, (int)lb + 1));
    cut.push_back((int)N);
    vector<vector<int>> tile_C;
    vector<int> tile_core;
    tile_C.reserve(k);
    tile_core.reserve(k);
    for (int i = 0; i < k; i++) {
      vector<int> C(line.begin() + cut[i], line.begin() + cut[i + 1]);
      const int core = (int)C.size();
      if (!core) continue;
      const int tid_ = (int)tile_C.size();
      for (int j : C) home[j] = tid_;
      if (k > 1) surround(C, std::min((int)std::ceil(HALO * lb), TILE_CAP / 4));
      tile_C.push_back(std::move(C));
      tile_core.push_back(core);
    }
    const int nt = (int)tile_C.size();
    vector<std::optional<Tile>> built(nt);
    Team(threads(n_threads, nt)).each(nt, [&](int t, int) { built[t].emplace(x, std::move(tile_C[t]), tile_core[t], lb / largest, lb, level); });
    tiles.reserve(nt);
    for (int t = 0; t < nt; t++) tiles.push_back(std::move(*built[t]));
    for (const Gap& g : x.ld.gaps)
      for (int a = g.n; a-- > 0;)
        if (home[g.at[a]] >= 0) home[g.j] = home[g.at[a]];
  }
  // the variants in line: along the longest path of every tree, with all side branches at the place where they leave it
  vector<int> walk() const {
    const int p = x.p;
    vector<vector<int>> nb(p);
    for (int j = 0; j < p; j++)
      if (x.pa[j] >= 0) {
        nb[j].push_back(x.pa[j]);
        nb[x.pa[j]].push_back(j);
      }
    vector<int> line, up(p), size(p), order;
    // breadth-first order of a tree from a given variant; the last one reached is an end of a longest path
    auto spread = [&](int from) {
      order.assign(1, from);
      up[from] = -1;
      for (size_t i = 0; i < order.size(); i++)
        for (int c : nb[order[i]])
          if (c != up[order[i]]) {
            up[c] = order[i];
            order.push_back(c);
          }
      return order.back();
    };
    for (int i = 0; i < p; i++)
      if (const int r = x.ord[i]; x.pa[r] < 0) {
        const int end = spread(r);
        spread(end);
        for (int j : order) size[j] = 1;
        for (size_t i = order.size(); i-- > 1;) size[up[order[i]]] += size[order[i]];
        vector<int> stack{end};
        while (!stack.empty()) {
          const int j = stack.back();
          stack.pop_back();
          if (x.kind[j] == KNOWN && x.st[j] != OUTLIER) line.push_back(j);
          vector<int> c;
          for (int i : nb[j])
            if (i != up[j]) c.push_back(i);
          std::sort(c.begin(), c.end(), [&](int a, int b) { return size[a] != size[b] ? size[a] > size[b] : a < b; });
          stack.insert(stack.end(), c.begin(), c.end()); // the largest branch comes last
        }
      }
    return line;
  }
  // the place within `reach` of `at` with the smallest z-scores around it, so that no strong signal straddles a cut
  int quietest(const vector<int>& line, int at, int reach, int width) const {
    int best = at;
    D m = -NONE;
    for (int c = at - reach; c <= at + reach; c++) {
      if (c < 1 || c >= (int)line.size()) continue;
      D e = 0;
      for (int i = std::max(c - width, 0); i < std::min(c + width, (int)line.size()); i++) e = most(e, std::fabs(x.z0[line[i]]));
      if (e < m || (e == m && std::abs(c - at) < std::abs(best - at))) {
        m = e;
        best = c;
      }
    }
    return best;
  }
  // add the variants in strongest LD with a set: by the sum of r^2 with up to 64 members spread over it
  void surround(vector<int>& C, int more) const {
    vector<D> h(x.p, 0), row(x.p);
    const int core = (int)C.size(), step = (core + 63) / 64;
    for (int i = step / 2; i < core; i += step) {
      x.ld.f.fill(C[i], row.data());
      for (int j = 0; j < x.p; j++) h[j] += row[j] * row[j];
    }
    for (int j : C) h[j] = -1;
    vector<int> o;
    for (int j = 0; j < x.p; j++)
      if (x.kind[j] == KNOWN && h[j] > 0) o.push_back(j);
    more = std::min(more, (int)o.size());
    std::partial_sort(o.begin(), o.begin() + more, o.end(), [&](int a, int b) { return h[a] != h[b] ? h[a] > h[b] : a < b; });
    C.insert(C.end(), o.begin(), o.begin() + more);
  }
  const View& view(int j) {
    auto it = views.find(j);
    if (it != views.end()) return it->second;
    View& v = views[j];
    const D* o = x.ld.row(j);
    for (const Tile& t : tiles) {
      vector<D> F, Fc, S, r(t.n);
      bool any = false;
      for (int i = 0; i < t.n; i++) any |= (r[i] = o[t.C[i]]) != 0;
      if (any)
        for (int i = 0; i < t.m; i++) {
          const D* u = &t.U[(size_t)i * t.n];
          D k = 0;
          for (int a = 0; a < t.n; a++) k += u[a] * u[a] * skew(r[a]);
          F.push_back(dot(u, r.data(), t.n) / t.root[i]);
          Fc.push_back(dot(u, r.data(), t.core) / t.root[i]);
          S.push_back(k);
        }
      v.F.push_back(F);
      v.Fc.push_back(Fc);
      v.S.push_back(S);
    }
    return v;
  }
  // effects b of a causal set by least squares, variance v of their prior (an effect larger than its scale widens it), z-scores u
  // with noise R + O, O the noise every variant has of its own, with the LD error e that signals of this energy bring:
  // b = V R (R V R + R + O)^-1 u = (R + V^-1 + O R^-1 V^-1)^-1 u
  // var: variance of what is not known about each effect
  bool fit(const int* g, int K, D e, D* R, D* u, D* b, D* v, D* var = nullptr) {
    const size_t KK = (size_t)K * K;
    D *A = fitR(5 * KK), *I = A + KK, *J = I + KK, *Om = J + KK, *OJ = Om + KK;
    bool noisy = false;
    for (int a = 0; a < K; a++) {
      u[a] = x.z[g[a]];
      for (int c = 0; c < K; c++) R[a * K + c] = x.ld.at(g[a], g[c]);
    }
    for (int a = 0; a < K; a++)
      for (int c = 0; c < K; c++) {
        Om[a * K + c] = x.nest
            ? R[a * K + c] * std::min(x.own[g[a]], x.own[g[c]]) + (a == c ? noise + e : 0)
            : (a == c ? x.own[g[a]] + noise + e : 0);
        noisy |= Om[a * K + c] != 0;
      }
    if (noisy) {
      for (int a = 0; a < K; a++)
        for (int c = 0; c < K; c++) A[a * K + c] = R[a * K + c] + (a == c ? x.c.eps : 0);
      if (!invert(K, A, J)) return false;
      for (int a = 0; a < K; a++)
        for (int c = 0; c < K; c++) {
          D s_ = 0;
          for (int d_ = 0; d_ < K; d_++) s_ += Om[a * K + d_] * J[d_ * K + c];
          OJ[a * K + c] = s_;
        }
    }
    for (int pass = 0; pass < 2; pass++) {
      for (int a = 0; a < K; a++) v[a] = pass ? most(x.pv[g[a]], b[a] * b[a]) : x.pv[g[a]];
      for (int a = 0; a < K; a++)
        for (int c = 0; c < K; c++)
          A[a * K + c] = R[a * K + c] + (a == c ? 1 / v[a] : 0) + (noisy ? OJ[a * K + c] / v[c] : 0);
      if (!invert(K, A, I)) return false;
      for (int a = 0; a < K; a++) {
        b[a] = 0;
        for (int c = 0; c < K; c++) b[a] += I[a * K + c] * u[c];
      }
    }
    for (int a = 0; var && a < K; a++) {
      var[a] = 1;
      for (int c = 0; c < K; c++) var[a] -= I[a * K + c] * R[c * K + a];
      var[a] = most(v[a] * var[a], 1e-12);
    }
    return true;
  }
  // LD error that a causal set brings: phi times the energy of its signals; -1: no fit
  D lderror(const int* g, int K) {
    D *R = errR((size_t)K * K + 3 * K), *u = R + (size_t)K * K, *b = u + K, *v = b + K, T = 0;
    for (int a = 0; a < K; a++) T = most(T, x.z[g[a]] * x.z[g[a]] / (1 + x.own[g[a]]));
    if (!K || !(phi > 0)) return 0;
    if (!fit(g, K, phi * T, R, u, b, v)) return -1;
    D E = 0;
    for (int a = 0; a < K; a++)
      for (int c = 0; c < K; c++) E += b[a] * R[a * K + c] * b[c];
    return phi * most(E, 0);
  }
  // log evidence E[m] of the first m = 0 .. K signals of a causal set, averaged over background sizes w and LD-error levels phi:
  // (1) the z-scores at the signals, exact whatever the reference: N(0, N_g + R_gg v R_gg), N_g = R_gg + w/lb (R^2)_gg the noise
  // of sampling and background; (2) the leading directions: energy the signals remove there, and gain of the variance V_i = 1 +
  // own_i + w lam_i + phi L_i of what they leave, r_i; (3) the fine scale.
  // The pattern of a signal reaches over many tiles; it is counted once, at the signal: with r0 = residuals after all K signals,
  // c = change of the effects, r'Dr = r0'D r0 + sum over signals a of c_a F_a'D (r0 + r), in the tile whose core holds a
  bool evidence(const int* g, int K, D* E) {
    const int nP = x.G.nP;
    vector<D> b_((size_t)(K + 1) * K), T(K + 1), Q((size_t)(K + 1) * NW), R_((size_t)K * K), u_(K), v_(K);
    D *R = R_.data(), *u = u_.data(), *v = v_.data();
    auto b = [&](int m) { return b_.data() + (size_t)m * K; }; // effects of the first m signals
    vector<int> step(K + 1);
    x.ld.room(K);
    squares(g, K);
    const D err = lderror(g, K);
    if (err < 0) return false;
    for (int m = 0; m <= K; m++) {
      T[m] = 0;
      if (m && (!fit(g, m, err, R, u, b(m), v) || !at_signals(g, m, K, R, u, b(m), v, &Q[(size_t)m * NW]))) return false;
      for (int a = 0; a < m; a++)
        for (int c = 0; c < m; c++) T[m] += b(m)[a] * R[a * m + c] * b(m)[c];
      step[m] = T[m] > 0 ? (int)std::floor(64 * xlog(T[m]) + 0.5) : -1000000; // to 1.5%, so that quiet tiles are done once
      T[m] = T[m] > 0 ? xexp(step[m] / 64.0) : 0;
    }
    vector<const View*> w(K);
    for (int a = 0; a < K; a++) w[a] = &view(g[a]);
    vector<vector<D>> sum(K + 1, vector<D>((size_t)NW * nP, 0));
    vector<D> r0, r, e0, e, load;
    for (int t = 0; t < (int)tiles.size(); t++) {
      const Tile& q = tiles[t];
      bool near = false;
      for (int a = 0; a < K; a++) near |= !w[a]->F[t].empty();
      e0.resize(q.m);
      if (!near) {
        for (int m = 0; m <= K; m++) {
          vector<D>& h = quiet[{t, step[m]}];
          if (h.empty()) {
            h.assign((size_t)NW * nP, 0);
            load.assign(q.m, 0);
            for (int i = 0; i < q.m; i++) e0[i] = q.y[i] * q.yc[i];
            gain(q, e0.data(), load.data(), T[m], h.data());
          }
          for (size_t i = 0; i < h.size(); i++) sum[m][i] += h[i];
        }
        continue;
      }
      r0 = q.y;
      e0 = q.yc;
      for (int a = 0; a < K; a++)
        if (!w[a]->F[t].empty())
          for (int i = 0; i < q.m; i++) {
            r0[i] -= w[a]->F[t][i] * b(K)[a];
            e0[i] -= w[a]->Fc[t][i] * b(K)[a];
          }
      for (int i = 0; i < q.m; i++) e0[i] *= r0[i];
      for (int m = 0; m <= K; m++) {
        r = q.y;
        load.assign(q.m, 0);
        for (int a = 0; a < m; a++)
          if (!w[a]->F[t].empty())
            for (int i = 0; i < q.m; i++) {
              r[i] -= w[a]->F[t][i] * b(m)[a];
              load[i] += x.c.s2 * w[a]->S[t][i] * b(m)[a] * b(m)[a];
            }
        for (int i = 0; i < q.m; i++) load[i] += (q.y[i] - r[i]) * (q.y[i] - r[i]);
        e = e0;
        for (int a = 0; a < K; a++)
          if (home[g[a]] == t) {
            const D c = b(K)[a] - (a < m ? b(m)[a] : 0);
            for (int i = 0; i < q.m; i++) e[i] += c * w[a]->F[t][i] * (r0[i] + r[i]);
          }
        gain(q, e.data(), load.data(), T[m], sum[m].data());
      }
    }
    // what the leading directions say at the signals: predictions s, share S of R_gg
    vector<D> s(K, 0), S((size_t)K * K, 0), fine((size_t)(K + 1) * nP, 0);
    for (int a = 0; a < K; a++) {
      const int t = home[g[a]];
      if (t < 0) continue;
      s[a] = dot(w[a]->F[t].data(), tiles[t].y.data(), tiles[t].m);
      for (int c = 0; c < K; c++)
        if (!w[c]->F[t].empty()) {
          const D y = 0.5 * dot(w[a]->F[t].data(), w[c]->F[t].data(), tiles[t].m);
          S[a * K + c] += y;
          S[c * K + a] += y;
        }
    }
    for (int m = 1; m <= K; m++)
      add(g, m, K, b(m - 1), b(m), R, u, s.data(), S.data(), T[K], &fine[(size_t)(m - 1) * nP], &fine[(size_t)m * nP]);
    for (int m = 0; m <= K; m++) {
      D lead = 0;
      for (int a = 0; a < m; a++) {
        lead += b(m)[a] * s[a];
        for (int c = 0; c < m; c++) lead -= 0.5 * b(m)[a] * S[a * K + c] * b(m)[c];
      }
      E[m] = NONE;
      for (int i = 0; i < NW; i++)
        for (int c = 0; c < nP; c++)
          if (post[c] > 1e-300)
            E[m] = join(E[m], sum[m][(size_t)i * nP + c] + Q[(size_t)m * NW + i] + lead + fine[(size_t)m * nP + c] + xlog(post[c]));
    }
    return true;
  }
  // Fine-scale evidence of the m-th signal given the others, added to `from`, for every LD-error level. It moves the effects by
  // d; along this contrast the leading directions leave the data y = d'(u - s - (R - S) b) with variance H = d'(R - S) d, where
  // the signal predicts H: N(y; H, n H) against N(y; 0, n H), noise n = 1 + phi T + own noise, T the energy of all signals (with
  // which phi was fitted). As in the sampler, the reference may be wrong about a variant, with probability pu: the z-score is
  // then anywhere between 0 and its prediction s without a signal, and anything with one. So a variant that disagrees with its
  // near-duplicates cannot outweigh the rest of the region
  void add(const int* g, int m, int K, const D* before, const D* after, const D* R, const D* u, const D* s, const D* S, D T,
           const D* from, D* to) {
    const int j = m - 1;
    D *d = fitR(m), y = 0, H = 0;
    for (int a = 0; a < m; a++) d[a] = after[a] - (a < j ? before[a] : 0);
    for (int a = 0; a < m; a++) {
      D e = u[a] - s[a];
      for (int c = 0; c < j; c++) e -= (R[a * K + c] - S[a * K + c]) * before[c];
      y += d[a] * e;
      for (int c = 0; c < m; c++) H += d[a] * (R[a * K + c] - S[a * K + c]) * d[c];
    }
    const D d2 = most(d[j] * d[j], 1e-12), h = most(H, 0) / d2 + x.c.eps, t = std::sqrt(h * d2), z = y / t,
            off = u[j] - 0.5 * s[j], v1 = 1 + x.pv[g[j]] + s[j] * s[j] / 12, right = xlog(1 - x.c.pu),
            wrong = xlog(x.c.pu) + 0.5 * xlog(h), w1 = wrong - 0.5 * (off * off / v1 + xlog(v1)),
            w0 = wrong + attenuated(u[j], s[j]);
    if (home[g[j]] < 0) T = 0; // the reference says nothing about this variant, so nothing wrong either
    for (int c = 0; c < x.G.nP; c++) {
      const D n = 1 + x.G.phi[c] * T + (noise + x.own[g[j]]) / h, l = right - 0.5 * xlog(n);
      to[c] = from[c] + join(l - 0.5 * (z - t) * (z - t) / n, w1) - join(l - 0.5 * z * z / n, w0);
    }
  }
  // gain of extra variance in a tile (e: squared residuals) for every background size and LD-error level
  WIDE void gain(const Tile& t, const D* e, const D* load, D T, D* sum) {
    const int nP = x.G.nP, m = t.m;
    buf.resize(m);
    D* l = buf.data();
    for (int i = 0; i < NW; i++)
      for (int c = 0; c < nP; c++) {
        if (!(post[c] > 1e-300)) continue;
        const D w = size[i], phi = x.G.phi[c], T_ = T + w * dirs;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
        for (int j = 0; j < m; j++) {
          const D V = 1 + t.own[j] + w * t.lam[j] + phi * (T_ + load[j] + w * t.lam[j]);
          l[j] = 0.5 * (e[j] * (1 - 1 / V) - t.c[j] * xlog(V));
        }
        D s[4] = {0, 0, 0, 0}; // in four parts, whatever the width of a vector
        int j = 0;
        for (; j + 4 <= m; j += 4)
#if defined(__GNUC__) && !defined(__clang__) // needs -fopenmp-simd
#pragma omp simd
#endif
          for (int a = 0; a < 4; a++) s[a] += l[j + a];
        for (; j < m; j++) s[0] += l[j];
        sum[(size_t)i * nP + c] += (s[0] + s[1]) + (s[2] + s[3]);
      }
  }
  // R^2 at all signals of a causal set: sums over the measured variants, whose background it is
  void squares(const int* g, int K) {
    R2.resize((size_t)K * K);
    for (int a = 0; a < K; a++) {
      const D* ra = x.ld.row(g[a]);
      for (int c = 0; c <= a; c++) {
        const D* rc = x.ld.row(g[c]);
        D t = dot(ra, rc, x.p);
        for (const Gap& y : x.ld.gaps) t -= ra[y.j] * rc[y.j];
        R2[(size_t)a * K + c] = R2[(size_t)c * K + a] = t;
      }
    }
  }
  // Marginal evidence of the signals = what the effects b explain (the rest of evidence()) + q'N^-1 q / 2 - u'M^-1 u / 2 - log |M| / |N| / 2,
  // q = u - R b, N the noise of sampling and background at the signals, M = N + R V R: here all but the first, for every background
  // size. This holds for any b, also where the most probable effects under this background are others
  // The first K of all signals for which squares() was called
  bool at_signals(const int* g, int K, int all, const D* R, const D* u, const D* b, const D* v, D* Q) {
    const size_t KK = (size_t)K * K;
    D *N = sigR(4 * KK + K), *M = N + KK, *A = M + KK, *work = A + KK, tail = 0;
    for (int a = 0; a < K; a++) tail += 0.5 * xlog(x.pv[g[a]] / v[a]);
    for (int i = 0; i < NW; i++) {
      const D w = size[i] * dirs / most((D)known, 1);
      D q1, q2, d1, d2;
      for (int a = 0; a < K; a++)
        for (int c = 0; c < K; c++) {
          N[a * K + c] = M[a * K + c] = x.nest
              ? R[a * K + c] * (1 + std::min(x.own[g[a]], x.own[g[c]])) + w * R2[(size_t)a * all + c]
              : R[a * K + c] + w * R2[(size_t)a * all + c] + (a == c ? x.own[g[a]] : 0);
          for (int e = 0; e < K; e++) M[a * K + c] += R[a * K + e] * v[e] * R[e * K + c];
        }
      for (int a = 0; a < K; a++) {
        A[a] = u[a];
        for (int c = 0; c < K; c++) A[a] -= R[a * K + c] * b[c];
      }
      if (!normal(K, N, A, q1, d1, work) || !normal(K, M, u, q2, d2, work)) return false;
      Q[i] = 0.5 * (q1 - q2) - 0.5 * (d2 - d1) + tail;
    }
    return true;
  }
  vector<D> buf, R2;
  Room fitR, errR, sigR;
  int known = 0;
};

// maximum-|r| spanning forest. Links are compared by |r| (to 1e-12), then by position, so every way of computing R gives the same
// tree
static inline D rank(D r) { return std::floor(std::fabs(r) * 1099511627776.0 + 0.5); }
static inline bool ahead(D x, int i, int j, D y, int k, int l) {
  if (x != y) return x > y;
  const int a = std::min(i, j), b = std::min(k, l);
  return a != b ? a < b : std::max(i, j) < std::max(k, l);
}
struct Forest {
  int p;
  vector<D> b;
  vector<char> in;
  vector<int> pa;
  vector<D> re;
  vector<int> ord;
  explicit Forest(int p_) : p(p_), b(p_, 0), in(p_, 0), pa(p_, -1), re(p_, 0) {}
  void offer(int j, int i, D r, D scale = 1.0) {
    if (in[i]) return;
    const D x = rank(r * scale);
    if (x > 0 && (pa[i] < 0 || ahead(x, j, i, b[i], pa[i], i))) {
      b[i] = x;
      pa[i] = j;
      re[i] = r;
    }
  }
  int next() const {
    int n = -1;
    for (int i = 0; i < p; i++)
      if (!in[i] && pa[i] >= 0 && (n < 0 || ahead(b[i], pa[i], i, b[n], pa[n], n))) n = i;
    return n;
  }
  template <class F> void grow(int root, F links) {
    int j = root, free_ = 0;
    for (int it = 0; it < p; it++) {
      if (j < 0) {
        while (in[free_]) free_++;
        j = free_;
      }
      in[j] = 1;
      ord.push_back(j);
      links(j);
      j = next();
    }
  }
};

namespace panel_forest {
using std::size_t;
using std::vector;
using Real=double;
using Word=uint64_t;

struct Edge {
    Real value=0.;
    int source=-1,target=-1;
};
static inline bool earlier(const Edge& a,const Edge& b) {
    if(a.value!=b.value)return a.value>b.value;
    if(a.source!=b.source)return a.source<b.source;
    return a.target<b.target;
}
static inline Real dot(const Real* a,const Real* b,int rank) {
    Real even=0.,odd=0.;
    int k=0;
    for(;k+1<rank;k+=2){
        even+=a[k]*b[k];
        odd+=a[k+1]*b[k+1];
    }
    if(k<rank)even+=a[k]*b[k];
    return std::clamp(even+odd,-1.,1.);
}
static inline Real weight(Real value){return std::floor(std::abs(value)*0x1p40+.5);}
static inline Real loss(Real x,Real y){return std::sqrt(std::min(x,y)/std::max(x,y));}
struct Matrix {
    int n,rank;
    const Real* X;
    const Real* size;
    const Real* row(int i)const{return X+size_t(i)*rank;}
    Real link(int i,int j)const{return dot(row(i),row(j),rank);}
    Real score(int i,int j)const{
        Real v=link(i,j);
        return weight(size ? v*loss(size[i],size[j]):v);
    }
};
struct Union {
    vector<int> f;
    explicit Union(int n):f(n){}
    void empty(){std::fill(f.begin(),f.end(),-1);}
    int root(int i){
        while(f[i]>=0){
            int j=f[i];
            if(f[j]>=0)f[i]=f[j];
            i=j;
        }
        return i;
    }
    bool join(int i,int j){
        int a=root(i),b=root(j);
        if(a==b)return false;
        if(f[a]>f[b])std::swap(a,b);
        f[a]+=f[b];f[b]=a;return true;
    }
};
struct Certificate {
    int n;
    Union dsu;
    vector<Edge> tree,next;
    explicit Certificate(int p):n(p),dsu(p){tree.reserve(p);next.reserve(p);}
    // Earlier edges on a cycle already suffice in any larger graph.
    void merge(const vector<Edge>& chunk){
        if(chunk.empty())return;
        dsu.empty();next.clear();size_t i=0,j=0;
        while((i<tree.size()||j<chunk.size())&&next.size()<size_t(n-1)){
            const Edge e=(j>=chunk.size()||(i<tree.size()&&earlier(tree[i],chunk[j])))?tree[i++]:chunk[j++];
            if(dsu.join(e.source,e.target))next.push_back(e);
        }
        next.swap(tree);
    }
};
struct Later {bool operator()(const Edge& a,const Edge& b)const{return earlier(b,a);}};
// The globally first crossing edge is in the unique ordered forest.
static bool orient(const Matrix& R,const vector<Edge>& tree,int root,int* parent,int* order,Real* link){
    std::priority_queue<Edge,vector<Edge>,Later> fringe;
    vector<int> off(R.n+1,0),ptr;
    for(auto e:tree){++off[e.source+1];++off[e.target+1];}
    for(int i=0;i<R.n;++i)off[i+1]+=off[i];
    vector<Edge> graph(2*tree.size());ptr=off;
    for(auto e:tree){graph[ptr[e.source]++]=e;graph[ptr[e.target]++]=e;}
    vector<unsigned char> used(R.n,0);
    int i=root,next=0,prev=-1;
    for(int j=0;j<R.n;++j){
        if(i<0){while(next<R.n&&used[next])++next;i=next;}
        if(i>=R.n||used[i])return false;
        used[i]=1;order[j]=i;parent[i]=prev;link[i]=prev<0?0.:R.link(i,prev);
        for(int k=off[i];k<off[i+1];++k){
            auto e=graph[k];
            if(!used[e.source]||!used[e.target])fringe.push(e);
        }
        i=-1;prev=-1;
        if(!fringe.empty()){
            auto e=fringe.top();fringe.pop();int a=e.source,b=e.target;
            if(used[b])std::swap(a,b);
            if(!used[a]||used[b]||e.value!=R.score(a,b))return false;
            prev=a;i=b;
        }
    }
    return fringe.empty();
}
struct Tiles {
    const Matrix& R;
    // Two partial sums per output preserve the scalar product order.
    // This shape holds 24 512-bit accumulators plus operand registers.
    static constexpr int width=16,columns=6;
    struct alignas(64) Row {Real x[width];};
    int pitch;
    vector<Row> packed;
    vector<Real> scores;
    explicit Tiles(const Matrix& data,int block):R(data),pitch((block+width-1)/width*width),packed(size_t(pitch/width)*R.rank),scores(size_t(columns)*pitch){}
    void start(int a,int b){
        for(int i=0;i<b;i+=width){
            Row* rows=packed.data()+size_t(i/width)*R.rank;
            for(int j=0;j<width;++j){
                const Real* row=(i+j<b)?R.row(a+i+j):nullptr;
                for(int k=0;k<R.rank;++k)rows[k].x[j]=row?row[k]:0.;
            }
        }
    }
    // A column of the entire remaining matrix is a suffix vertex.
    // No dot product exchanges partial sums across the factor dimension.
    [[gnu::noinline]] static void tile(const Row* __restrict__ F,const Real* __restrict__ Y,int r,Real* __restrict__ out,int stride){
        alignas(64) Real even[columns][width]={},odd[columns][width]={};
        int k=0;
        for(;k+1<r;k+=2){
            #if defined(__GNUC__) && !defined(__clang__)
            #pragma GCC unroll 6
            #endif
            for(int j=0;j<columns;++j){
                const Real u=Y[size_t(j)*r+k],v=Y[size_t(j)*r+k+1];
#if defined(__GNUC__) && !defined(__clang__) // needs -fopenmp-simd
                #pragma omp simd
#endif
                for(int i=0;i<width;++i){
                    even[j][i]+=F[k].x[i]*u;
                    odd[j][i]+=F[k+1].x[i]*v;
                }
            }
        }
        if(k<r){
            for(int j=0;j<columns;++j){
                const Real z=Y[size_t(j)*r+k];
                for(int i=0;i<width;++i)even[j][i]+=F[k].x[i]*z;
            }
        }
        for(int j=0;j<columns;++j){
            Real* dst=out+size_t(j)*stride;
            for(int i=0;i<width;++i)dst[i]=std::min(1.,std::abs(even[j][i]+odd[j][i]));
        }
    }
    template<class Op> void suffix(int base,int b,Op write){
        int j=base+b;
        for(;R.n-j>=columns;j+=columns){
            for(int i=0;i<b;i+=width){
                tile(packed.data()+size_t(i/width)*R.rank,R.row(j),R.rank,scores.data()+i,pitch);
            }
            for(int c=0;c<columns;++c){
                Real* w=scores.data()+size_t(c)*pitch;
                if(R.size){
                    Real y=R.size[j+c];
                    for(int i=0;i<b;++i)w[i]=weight(w[i]*loss(R.size[base+i],y));
                }else{
                    for(int i=0;i<b;++i)w[i]=weight(w[i]);
                }
                write(j+c,w);
            }
        }
        for(;j<R.n;++j){
            for(int i=0;i<b;++i)scores[i]=R.score(base+i,j);
            write(j,scores.data());
        }
    }
};
struct Work {
    const Matrix& R;
    Certificate certificate;
    Tiles tiles;
    vector<Real> tab;
    vector<int> via;
    vector<Edge> direct,chunk,best;
    vector<unsigned char> used;
    Word pairs=0,stars=0,cores=0,panels=0;
    Work(const Matrix& data,int B):R(data),certificate(R.n),tiles(data,B),tab(size_t(B)*B),via(size_t(B)*B),direct(size_t(B)*B),best(B),used(B){chunk.reserve(R.n);}
    // All suffix vertices are independent in this edge partition. Their
    // unique heaviest incident edges form stars and may be contracted.
    void star(int id,int a,int b,const Real* w){
        Real v=0.;
#if defined(__GNUC__) && !defined(__clang__) // needs -fopenmp-simd
        #pragma omp simd reduction(max:v)
#endif
        for(int i=0;i<b;++i)if(w[i]>v)v=w[i];
        if(v==0.)return;
        int j=b;
#if defined(__GNUC__) && !defined(__clang__) // needs -fopenmp-simd
        #pragma omp simd reduction(min:j)
#endif
        for(int i=0;i<b;++i)if(v==w[i]&&i<j)j=i;
        chunk.push_back({v,a+j,id});
        Real* dst=tab.data()+size_t(j)*b;
        int* arg=via.data()+size_t(j)*b;
        // Suffix IDs arrive in increasing order, including on ties.
#if defined(__GNUC__) && !defined(__clang__) // needs -fopenmp-simd
        #pragma omp simd
#endif
        for(int i=0;i<b;++i)if(w[i]>dst[i]){dst[i]=w[i];arg[i]=id;}
    }
    Edge parallel(int a,int b,int i,int j)const{
        const size_t k=size_t(i)*b+j;
        return {tab[k],a+j,via[k]};
    }
    void contract(int a,int b){
        for(int i=0;i<b;++i)for(int j=i+1;j<b;++j){
            Edge u=parallel(a,b,i,j),v=parallel(a,b,j,i);
            Edge e{R.score(a+i,a+j),a+i,a+j};
            if(earlier(u,e))e=u;
            if(earlier(v,e))e=v;
            direct[size_t(i)*b+j]=direct[size_t(j)*b+i]=e;
        }
        std::fill_n(used.begin(),b,0);
        std::fill_n(best.begin(),b,Edge{});
        for(int step=0;step<b;++step){
            int i=-1;
            for(int j=0;j<b;++j)if(!used[j]&&(i<0||earlier(best[j],best[i])))i=j;
            if(best[i].value>0.)chunk.push_back(best[i]);
            used[i]=1;
            const Edge* row=direct.data()+size_t(i)*b;
            for(int j=0;j<b;++j)if(!used[j]&&earlier(row[j],best[j]))best[j]=row[j];
        }
    }
    void consume(int a,int b){
        chunk.clear();std::fill_n(tab.begin(),size_t(b)*b,0.);
        tiles.start(a,b);
        tiles.suffix(a,b,[&](int c,const Real* w){star(c,a,b,w);});
        const size_t s=chunk.size();stars+=s;
        contract(a,b);cores+=chunk.size()-s;++panels;
        pairs+=Word(b)*(R.n-a-b)+Word(b)*(b-1)/2;
        std::sort(chunk.begin(),chunk.end(),earlier);certificate.merge(chunk);
    }
};
}

extern "C" {
void* causal_block_open(int p, const D* R, const int64_t* ptr, const int* idx, const D* val, const D* X, const D* Y, int n,
                        const int* od, const int* back, const D* sg, int one) {
  Ref* r = new Ref{p, n, R, ptr, idx, val, X, Y, od, back, sg, one != 0, {}, {}};
  r->init_factors();
  return r;
}
void causal_block_close(void* h) { delete (Ref*)h; }
void causal_block_scan(int p, const D* R, const int64_t* ptr, const int* idx, const D* val, D* ell, D* mx, D* diag) {
  if (R) {
    for (int i = 0; i < p; i++) {
      const D* r = R + (size_t)i * p;
      D s = 0, m = 0;
      for (int j = 0; j < p; j++) {
        const D x = r[j], a = std::fabs(x);
        s += x * x;
        if (j != i && a > m) m = a;
      }
      ell[i] = s;
      mx[i] = m;
      if (diag) diag[i] = r[i];
    }
    return;
  }
  for (int i = 0; i < p; i++) {
    D s = 0, m = 0, d_i = 0;
    bool has_d = false;
    for (int64_t q = ptr[i]; q < ptr[i + 1]; q++) {
      const D x = val[q], a = std::fabs(x);
      s += x * x;
      if (idx[q] == i) {
        d_i = x;
        has_d = true;
      } else if (a > m)
        m = a;
    }
    if (!has_d) s += 1;
    ell[i] = s;
    mx[i] = m;
    if (diag) diag[i] = has_d ? d_i : 1.0;
  }
}
void causal_block_tree_w(const void* h, int root, const D* own, int* pa, int* ord, D* re) {
  const Ref& f = *(const Ref*)h;
  const int p = f.p;
  Forest F(p);
  vector<D> row(p);
  F.grow(root, [&](int j) {
    if (f.ptr) {
      const int a = f.od[j];
      const D sj = f.sg[j], oj = own ? own[j] : 0.0;
      for (int64_t q = f.ptr[a]; q < f.ptr[a + 1]; q++) {
        const int i = f.back[f.idx[q]];
        if (i != j) {
          const D oi = own ? own[i] : 0.0;
          const D sc = own ? std::sqrt((1.0 + std::min(oj, oi)) / (1.0 + std::max(oj, oi))) : 1.0;
          F.offer(j, i, sj * f.sg[i] * f.val[q], sc);
        }
      }
      return;
    }
    if (f.R) {
      const int a = f.od[j];
      const D *r = f.R + (size_t)a * p, sj = f.sg[j], oj = own ? own[j] : 0.0;
      for (int i = 0; i < p; i++)
        if (i != j) {
          const D oi = own ? own[i] : 0.0;
          const D sc = own ? std::sqrt((1.0 + std::min(oj, oi)) / (1.0 + std::max(oj, oi))) : 1.0;
          F.offer(j, i, sj * f.sg[i] * r[f.od[i]], sc);
        }
      return;
    }
    f.fill(j, row.data());
    const D oj = own ? own[j] : 0.0;
    for (int i = 0; i < p; i++)
      if (i != j) {
        const D oi = own ? own[i] : 0.0;
        const D sc = own ? std::sqrt((1.0 + std::min(oj, oi)) / (1.0 + std::max(oj, oi))) : 1.0;
        F.offer(j, i, row[i], sc);
      }
  });
  std::copy(F.pa.begin(), F.pa.end(), pa);
  std::copy(F.ord.begin(), F.ord.end(), ord);
  std::copy(F.re.begin(), F.re.end(), re);
}
void causal_block_tree(const void* h, int root, int* pa, int* ord, D* re) {
  causal_block_tree_w(h, root, nullptr, pa, ord, re);
}
void* causal_block_chain(const Input* in, const Grids* gr, int nD, const Model* m, const D* lpw, D rate, int Kmax,
                         uint64_t seed) {
  if (nD < 1) return nullptr;
  return new Chain(in, gr, nD, *m, lpw, rate, Kmax, seed);
}
void causal_block_chain_close(void* c) { delete (Chain*)c; }
void causal_block_tidy() { // gives freed memory back to the system: glibc keeps it, and a run can free hundreds of megabytes
#ifdef __GLIBC__
  malloc_trim(0);
#endif
}
void* causal_block_run(void* chain, int nb, int ns, D* pip, D* own, D* Kh, D* info, D* sf, D* hp, D* beta_sum, D* elbo_sum) {
  Chain& x = *(Chain*)chain;
  Out* o = new Out;
  o->ptr.push_back(0);
  x.out = o;
  x.pip = pip;
  x.own = own;
  x.Kh = Kh;
  x.info = info;
  x.sf = sf;
  x.hp = hp;
  x.beta_sum = beta_sum;
  x.elbo_sum = elbo_sum;
  for (int it = 0; it < nb; it++) x.sweep(it - nb, false);
  // A sweep adds a signal at most every second time, so the warm-up goes on until it is twice as long as the signals in place needed to
  // come in one by one: by then half of all chances to add another one have passed unused
  if (nb > 0)
    for (int it = nb; it < 4 * x.K; it++) x.sweep((it - nb) % 4 - 4, false);
  for (int it = 0; it < ns; it++) x.sweep(it, true);
  return o;
}
void causal_block_start(void** chain, int n, int m, int nb, int n_threads) {
  vector<Chain::State> own(n);
  Team(threads(n_threads, n)).each(n, [&](int c, int) {
    Chain& x = *(Chain*)chain[c];
    for (int i = 0; i < m; i++) {
      x.load(Chain::State());
      for (int d = 0; d < x.nD && (c + i) % 2 == 0; d++)
        if (x.c.states > 1 && x.given(d, -1)) {
          x.t[d]->codings(x.r);
          x.t[d]->states(x.r);
        }
      for (int it = 0; it < nb; it++) x.sweep(it, false);
      Chain::State s = x.save();
      if (s.K >= 2 && s.K <= 8 && x.nD >= 1 && x.t[0]->nest) {
        bool improved = true;
        while (improved && s.K >= 2) {
          improved = false;
          Data& d0 = *x.t[0];
          for (int a = 0; a < s.K && !improved; a++) {
            for (int b = a + 1; b < s.K && !improved; b++) {
              const int ga = s.g[a], gb = s.g[b];
              const D* ra_p = d0.ld.row(ga);
              vector<D> ra(ra_p, ra_p + x.p);
              const D* rb = d0.ld.row(gb);
              if (std::fabs(ra[gb]) < 0.15) continue;
              int best_j[6] = {0};
              D best_sc[6] = {0};
              int nc = 0;
              for (int j = 0; j < x.p; j++) {
                if (j == ga || j == gb || x.at[j]) continue;
                const D sc = std::min(std::fabs(ra[j]), std::fabs(rb[j]));
                if (sc < 0.25) continue;
                if (nc == 6 && sc <= best_sc[5]) continue;
                int pos = nc < 6 ? nc++ : 5;
                while (pos > 0 && sc > best_sc[pos - 1]) {
                  best_sc[pos] = best_sc[pos - 1];
                  best_j[pos] = best_j[pos - 1];
                  pos--;
                }
                best_sc[pos] = sc;
                best_j[pos] = j;
              }
              for (int ci = 0; ci < nc; ci++) {
                Chain::State cand = s;
                cand.g[a] = best_j[ci];
                cand.gm[a].join(cand.gm[b]);
                cand.g[b] = cand.g[cand.K - 1];
                cand.gm[b] = cand.gm[cand.K - 1];
                cand.K--;
                x.load(cand);
                const D Lc = x.density();
                if (Lc > s.L + 1e-6) {
                  cand.L = Lc;
                  s = std::move(cand);
                  improved = true;
                  break;
                }
              }
            }
          }
          x.load(s);
        }
      }
      if (i == 0 || s.L > own[c].L) own[c] = std::move(s);
    }
  });
  int b = 0;
  for (int c = 1; c < n; c++)
    if (own[c].L > own[b].L) b = c;
  for (int c = 0; c < n; c++) {
    Chain& x = *(Chain*)chain[c];
    x.load(own[c != b && xlog(x.r.u()) > own[c].L - own[b].L ? b : c]);
  }
}
D causal_block_state(void* chain, int sweeps, int* K, int* g, signed char* st) {
  Chain& c = *(Chain*)chain;
  Chain::State s;
  s.K = std::max(0, *K);
  s.g.assign(g, g + s.K);
  s.gm.assign(s.K, Mask::of(c.nD, 0));
  s.st.push_back(vector<signed char>(st, st + c.p));
  s.level.assign(3, 0);
  c.load(s);
  for (int i = 0; i < sweeps; i++) c.sweep(i, false);
  s = c.save();
  *K = s.K;
  std::copy(s.g.begin(), s.g.end(), g);
  std::copy(s.st[0].begin(), s.st[0].end(), st);
  return s.L;
}
void causal_block_support(void** chain, int n, const D* post, const D* level, const D* flip, int cap, D* odds, D* share, D* count,
                          int n_threads) {
  Chain& c = *(Chain*)chain[0];
  vector<Bulk> B;
  B.reserve(c.nD);
  for (int d = 0; d < c.nD; d++)
    B.emplace_back(*c.t[d], post + (size_t)d * c.t[d]->G.nP, flip + (size_t)2 * c.p * d, level + 4 * d, n_threads);
  vector<vector<int>> order;
  vector<D> seen(cap + 1, 0.0);
  std::fill(odds, odds + cap + 1, 0.0);
  for (int i = 0; i < n; i++)
    for (const Snap& S : ((Chain*)chain[i])->snaps) {
      vector<D> e(S.K, 0.0), l(S.K + 1, 0.0);
      vector<int> o(S.K), g(S.K), at(S.K);
      bool ok = true;
      auto acting = [&](int d) {
        int K = 0;
        for (int k = 0; k < S.K; k++)
          if (S.m[o[k]].has(d) && !c.t[d]->silent(S.g[o[k]])) {
            at[K] = k;
            g[K++] = S.g[o[k]];
          }
        return K;
      };
      const int nD = c.nD;
      vector<D> A((size_t)S.K * nD), Y(A), v0(A), w(A), work(2 * nD);
      vector<int> nd(S.K, 0);
      for (int k = 0; k < S.K; k++) o[k] = k;
      for (int d = 0; d < c.nD && ok; d++) {
        const int K = acting(d);
        c.t[d]->ld.room(K);
        vector<D> R((size_t)K * K), u(K), b(K), v(K), var(K);
        const D err = K ? B[d].lderror(g.data(), K) : 0;
        ok = !K || (err >= 0 && B[d].fit(g.data(), K, err, R.data(), u.data(), b.data(), v.data(), var.data()));
        for (int k = 0; k < K && ok; k++) {
          const int a = at[k];
          const size_t i_ = (size_t)a * nD + nd[a]++;
          e[a] += b[k] * b[k];
          v0[i_] = c.t[d]->pv[g[k]];
          w[i_] = v[k];
          A[i_] = most(1 / var[k] - 1 / v[k], 0);
          Y[i_] = b[k] / var[k];
        }
      }
      std::sort(o.begin(), o.end(), [&](int a, int b) { return e[a] != e[b] ? e[a] > e[b] : S.g[a] < S.g[b]; });
      for (int d = 0; d < c.nD && ok; d++) {
        const int K = acting(d);
        if (!K) continue;
        vector<D> E(K + 1);
        ok = B[d].evidence(g.data(), K, E.data());
        for (int k = 1, m = 0; k <= S.K && ok; k++) {
          if (m < K && at[m] == k - 1) m++;
          l[k] += E[m] - E[0];
        }
      }
      if (!ok || !S.K) continue;
      order.emplace_back();
      D prior = 0, less = NONE;
      vector<D> more(S.K + 2);
      for (int k = 0, ones = 0; k <= S.K; k++) {
        if (k) {
          const int a = o[k - 1], j = S.g[a];
          order.back().push_back(j);
          const size_t i_ = (size_t)a * nD;
          const D C = S.m[a].one && nd[a] > 1 ? agree(nd[a], &A[i_], &Y[i_], &v0[i_], &w[i_], c.c.v, work.data()) : 0;
          c.share(ones, k - 1);
          ones += S.m[a].one;
          prior += S.H[a] - c.lp + xlog((D)k) + c.sub(S.m[a], C) + (c.lpw ? c.lpw[j] : 0);
        }
        l[k] += prior - xlog(k + 1.0) - (k < S.K ? xlog(k + 2.0) : 0);
      }
      more[S.K + 1] = NONE;
      for (int k = S.K; k >= 0; k--) more[k] = join(more[k + 1], l[k]);
      for (int k = 1; k <= S.K; k++) {
        less = join(less, l[k - 1]);
        odds[k] += more[k] - less;
        seen[k] += 1;
      }
    }
  odds[0] = -NONE;
  for (int k = 1; k <= cap; k++) odds[k] = seen[k] > 0 ? std::min(odds[k] / seen[k], odds[k - 1]) : NONE;
  for (const vector<int>& o : order)
    for (size_t k = 0; k < o.size(); k++) {
      share[o[k]] += 1 / (1 + xexp(std::min(-odds[k + 1], 700.0)));
      count[o[k]] += 1;
    }
}
void causal_block_evidence(void* chain, int d, const D* post, const D* level, const D* flip, const int* g, int K, D* E) {
  Bulk(*((Chain*)chain)->t[d], post, flip, level, 0).evidence(g, std::max(0, K), E);
}
void causal_block_size(void* h, int* n) {
  Out* o = (Out*)h;
  n[0] = (int)o->sw.size();
  n[1] = (int)o->idx.size();
}
void causal_block_take(void* h, int* sw, int* ptr, int* idx, float* val) {
  Out* o = (Out*)h;
  std::copy(o->sw.begin(), o->sw.end(), sw);
  std::copy(o->ptr.begin(), o->ptr.end(), ptr);
  std::copy(o->idx.begin(), o->idx.end(), idx);
  std::copy(o->val.begin(), o->val.end(), val);
  delete o;
}
void causal_block_match(int n, int L, const D* near, const int* sw, int* to) {
  std::fill(to, to + n, -1);
  for (int a = 0; a < n;) {
    int b = a;
    while (b < n && sw[b] == sw[a]) b++;
    const int k = b - a;
    vector<D> A((size_t)k * L);
    for (int i = 0; i < k; i++)
      for (int l = 0; l < L; l++) A[(size_t)i * L + l] = near[(size_t)(a + i) * L + l];
    vector<char> ul(L, 0), ui(k, 0);
    for (int t = 0; t < std::min(k, L); t++) {
      int bi = -1, bl = -1;
      D bm = -1;
      for (int i = 0; i < k; i++)
        if (!ui[i])
          for (int l = 0; l < L; l++)
            if (!ul[l] && A[(size_t)i * L + l] > bm) {
              bm = A[(size_t)i * L + l];
              bi = i;
              bl = l;
            }
      if (bi < 0) break;
      to[a + bi] = bl;
      ui[bi] = 1;
      ul[bl] = 1;
    }
    a = b;
  }
}
// sum of the rows of a sparse matrix that `on` chooses, in units of 2^-44, so that rows can be taken out again without a rest. sign: 1 or -1
void causal_block_rows_sum(int n, const int* ptr, const int* ix, const float* val, const signed char* on, int64_t sign, int64_t* sum) {
  for (int r = 0; r < n; r++)
    if (on[r])
      for (int k = ptr[r]; k < ptr[r + 1]; k++) sum[ix[k]] += sign * std::llrint((D)val[k] * 0x1p44);
}
void causal_block_rows_dot(int n, const int* ptr, const int* ix, const float* val, const D* x, D* out) {
  for (int r = 0; r < n; r++) {
    D s = 0;
    for (int k = ptr[r]; k < ptr[r + 1]; k++) s += (D)val[k] * x[ix[k]];
    out[r] = s;
  }
}
void causal_block_subsets(int n, const D* x, D* mean, D* act) {
  Subsets s(n);
  *mean = s.mean(x);
  s.act(x, act);
}
void causal_block_probe(const Input* in, const Grids* gr, const Model* m, const int* g, int K, const signed char* st, int ia,
                        int ip, int iu, D* out, D* lbf) {
  Data x(*in, *gr, *m);
  x.take(vector<signed char>(st, st + x.p));
  x.ia = ia;
  x.ip = ip;
  x.iu = iu;
  x.cond(g, std::max(0, K));
  x.edges();
  out[0] = x.loglik(x.par());
  x.weigh();
  x.loads();
  x.all();
  vector<int> J(x.p);
  for (int j = 0; j < x.p; j++) J[j] = j;
  x.exact(J.data(), x.p);
  std::copy(x.lbf.begin(), x.lbf.end(), lbf);
}

// O(N) linear argmax per pre-sorted sweep group (exact replacement for np.lexsort((-x, sw))[first] in Signals.sets).
int causal_block_closest(
    int N, int n_groups, const int* first, const double* near, const signed char* mask, int* out_idx) {
  int out_n = 0;
  for (int g = 0; g < n_groups; g++) {
    const int lo = first[g];
    const int hi = (g + 1 < n_groups) ? first[g + 1] : N;
    int best = -1;
    double best_x = -2.0;
    for (int i = lo; i < hi; i++) {
      if (!mask[i]) continue;
      const double x = near[i];
      if (x > best_x) {
        best_x = x;
        best = i;
      }
    }
    if (best >= 0) out_idx[out_n++] = best;
  }
  return out_n;
}


int causal_block_tree_factored_exact(int n,int rank,const double* X,const double* own,int root,int block,int threads,int* parent,int* order,double* link,uint64_t* trace){
    using namespace panel_forest;
    if(n<=0||rank<=0||root<0||root>=n||block<1||threads<=0||!X||!parent||!order||!link||!trace)return 1;
    try{
        vector<Real> size;
        if(own){
            size.resize(n);
            for(int i=0;i<n;++i){
                if(!(own[i]>=0.)||!std::isfinite(own[i]))return 2;
                size[i]=1.+own[i];
            }
        }
        Matrix R{n,rank,X,own?size.data():nullptr};
        int B=std::min(block,n),groups=1+(n-1)/B,T=std::min(threads,groups);
        vector<Work> workers;workers.reserve(T);
        for(int i=0;i<T;++i)workers.emplace_back(R,B);
        std::atomic<int> failure{0};
        Team(T).each(groups,[&](int j,int me){
            const int a=j*B;
            try{workers[me].consume(a,std::min(B,n-a));}
            catch(...){failure=3;}
        });
        if(failure)return failure;
        Certificate& total=workers[0].certificate;
        std::fill_n(trace,8,0);
        for(int j=0;j<T;++j){
            Work& w=workers[j];
            trace[0]+=w.panels;trace[1]+=w.pairs;trace[2]+=w.stars;trace[3]+=w.cores;
            trace[4]+=w.certificate.tree.size();trace[5]+=w.panels>0;
            if(j)total.merge(w.certificate.tree);
        }
        trace[6]=total.tree.size();trace[7]=Word(n)-trace[6];
        if(trace[0]!=Word(groups)||trace[1]!=Word(n)*(n-1)/2)return 4;
        if(!orient(R,total.tree,root,parent,order,link))return 5;
        return 0;
    }catch(...){return 6;}
}
}
