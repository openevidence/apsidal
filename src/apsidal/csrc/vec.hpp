// exp and log for loops over variants. They are written out in IEEE arithmetic: they vectorise without fast-math, and every machine computes the same numbers.
#pragma once
#include <cstdint>
#include <cstring>
typedef double D;
// WIDE: a second copy of the function for processors with vectors of four numbers, chosen when the library is loaded. There are no fused operations and no reordered sums,
// so both copies give the same bits. The whole library is compiled for any x86-64 processor. -DAPSIDAL_NARROW leaves the second copy out, to compare the two
#if !defined(APSIDAL_NARROW) && defined(__x86_64__) && defined(__gnu_linux__) && defined(__GNUC__) && !defined(__clang__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
#define WIDE __attribute__((target_clones("avx2", "default")))
#else
#define WIDE
#endif
// loops over variants are vectorized only if what they call is inlined
#define INLINE static inline __attribute__((always_inline))

INLINE int64_t bits(D x) {
  int64_t i;
  std::memcpy(&i, &x, 8);
  return i;
}
INLINE D real(int64_t i) {
  D x;
  std::memcpy(&x, &i, 8);
  return x;
}
INLINE D xexp(D x) { // exp for x < 709; 0 below -708
  const D big = 6755399441055744.0, t = x * 1.4426950408889634 + big, n = t - big,
          r = (x - n * 0.69314718036912381649) - n * 1.90821492927058770002e-10;
  D q = 1.6059043836821613e-10;
  q = q * r + 2.08767569878681e-9;
  q = q * r + 2.505210838544172e-8;
  q = q * r + 2.755731922398589e-7;
  q = q * r + 2.7557319223985893e-6;
  q = q * r + 2.48015873015873e-5;
  q = q * r + 1.984126984126984e-4;
  q = q * r + 1.388888888888889e-3;
  q = q * r + 8.333333333333333e-3;
  q = q * r + 4.1666666666666664e-2;
  q = q * r + 0.16666666666666666;
  q = q * r + 0.5;
  q = q * r + 1;
  q = q * r + 1;
  const D s = real((int64_t)((uint64_t)(bits(t) - 0x4338000000000000LL + 1023) << 52));
  return x < -708 ? 0 : q * s;
}
INLINE D xlog(D x) { // log for x > 0
  const int64_t i = bits(x);
  const uint64_t u = (uint64_t)i - 0x3fe6a09e667f3bcdULL + 0x8000000000000000ULL;
  const int64_t k = (int64_t)(u >> 52) - 2048;
  const D m = real(i - (int64_t)((uint64_t)k << 52)), n = real(k + 0x4338000000000000LL) - 6755399441055744.0, f = m - 1,
          s = f / (2 + f), z = s * s, w = z * z, h = 0.5 * f * f;
  const D R =
      z * (0.6666666666666735130 + w * (0.2857142874366239149 + w * (0.1818357216161805012 + w * 0.1479819860511658591))) +
      w * (0.3999999999940941908 + w * (0.2222219843214978396 + w * 0.1531383769920937332));
  return n * 0.69314718036912381649 - ((h - (s * (h + R) + n * 1.90821492927058770002e-10)) - f);
}
