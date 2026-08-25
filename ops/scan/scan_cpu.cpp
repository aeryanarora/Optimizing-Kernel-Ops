// Inclusive prefix (scan) sum over an int array: dest[i] = sum(source[0..i]).
//
// Stages 1-3 keep the exact intrinsic tree-scan technique from the original
// assignment (SSE4: 2 shifts + 3 adds + a broadcast per 4-wide vector; AVX2:
// the same idea widened to 8-wide with a lane-crossing carry step). Stage 4 is
// new: those per-vector kernels are inherently single-threaded because each
// vector's carry depends on the previous one, so getting OpenMP parallelism
// requires the standard three-phase scan structure -- the same shape the CUDA
// version in scan.cu uses with block_sums:
//   1. split the array into P chunks, each thread scans its chunk locally
//   2. one thread does a small serial scan over the P chunk totals
//   3. each thread adds its chunk's carry-in to every element of its chunk
// Phase 1 and 3 are embarrassingly parallel; only phase 2 is serial, and it
// operates on P numbers, not N, so its cost disappears into the noise for any
// reasonable N.

#include <climits>
#include <omp.h>
#include <x86intrin.h>
#include <immintrin.h>
#include <vector>

#include "../../common/bench.h"

#define ALIGN 32

// ------------------------------------------------------------- 1. baseline
// no-tree-vectorize: this loop is a textbook auto-vectorization target (the
// running sum is exactly what -ftree-vectorize looks for), so without pinning
// it scalar the "baseline" would silently already be SIMD.
__attribute__((optimize("no-tree-vectorize")))
int scan_baseline(const int* __restrict__ src, int* __restrict__ dst, int n) {
  int tmp = 0;
  for (int i = 0; i < n; ++i) {
    tmp += src[i];
    dst[i] = tmp;
  }
  return tmp;
}

// --------------------------------------------------------------- 2. cpu-opt
// 4-way unrolled carry chain. The dependency (tmp needs tmp) doesn't go away,
// but unrolling cuts loop-overhead instructions per element the same way the
// stencil3d "licm_unrolled" kernel does, and gives the compiler more
// independent-looking work to schedule between dependent adds.
__attribute__((optimize("no-tree-vectorize")))
int scan_unrolled(const int* __restrict__ src, int* __restrict__ dst, int n) {
  int tmp = 0;
  int i = 0;
  for (; i + 3 < n; i += 4) {
    tmp += src[i + 0]; dst[i + 0] = tmp;
    tmp += src[i + 1]; dst[i + 1] = tmp;
    tmp += src[i + 2]; dst[i + 2] = tmp;
    tmp += src[i + 3]; dst[i + 3] = tmp;
  }
  for (; i < n; ++i) { tmp += src[i]; dst[i] = tmp; }
  return tmp;
}

// ------------------------------------------------------------------ 3. simd
// Tree-scan idea over one 128-bit vector: 2 shifts + 3 adds + a broadcast.
// [d,c,b,a] -> shift+add -> [c+d,b+c,a+b,a] -> shift+add -> [a+b+c+d,a+b+c,a+b,a]
// then add in the running offset from the previous vector.
int scan_sse4(const int* __restrict__ src, int* __restrict__ dst, int n) {
  __m128i offset = _mm_setzero_si128();
  const int stride = 128 / (sizeof(int) * CHAR_BIT);
  int i = 0;
  for (; i + stride <= n; i += stride) {
    __m128i x = _mm_loadu_si128((const __m128i*)&src[i]);
    __m128i t0 = _mm_slli_si128(x, 4);
    __m128i t1 = _mm_add_epi32(x, t0);
    __m128i t2 = _mm_slli_si128(t1, 8);
    __m128i out = _mm_add_epi32(t2, t1);
    out = _mm_add_epi32(out, offset);
    _mm_storeu_si128((__m128i*)&dst[i], out);
    offset = _mm_shuffle_epi32(out, _MM_SHUFFLE(3, 3, 3, 3));
  }
  for (; i < n; ++i) { dst[i] = (i ? dst[i - 1] : 0) + src[i]; }
  return dst[n - 1];
}

// Same idea, 8-wide. AVX2 has no cross-lane shift, so the 128-bit tree-scan is
// done per lane, then the low lane's total is broadcast into the high lane
// before the final add -- the "lane-crossing carry" step that has no SSE4
// analogue.
int scan_avx2(const int* __restrict__ src, int* __restrict__ dst, int n) {
  __m256i offset = _mm256_setzero_si256();
  const int stride = 256 / (sizeof(int) * CHAR_BIT);
  int i = 0;
  for (; i + stride <= n; i += stride) {
    __m256i x = _mm256_loadu_si256((const __m256i*)&src[i]);
    __m256i t0 = _mm256_slli_si256(x, 4);
    __m256i t1 = _mm256_add_epi32(x, t0);
    __m256i t2 = _mm256_slli_si256(t1, 8);
    __m256i t3 = _mm256_add_epi32(t1, t2);
    __m128i low = _mm256_castsi256_si128(t3);
    __m128i carry = _mm_shuffle_epi32(low, _MM_SHUFFLE(3, 3, 3, 3));
    __m256i t4 = _mm256_insertf128_si256(_mm256_setzero_si256(), carry, 1);
    __m256i out = _mm256_add_epi32(t3, t4);
    out = _mm256_add_epi32(out, offset);
    _mm256_storeu_si256((__m256i*)&dst[i], out);
    __m128i hi = _mm256_extracti128_si256(out, 1);
    offset = _mm256_set1_epi32(_mm_extract_epi32(hi, 3));
  }
  for (; i < n; ++i) dst[i] = (i ? dst[i - 1] : 0) + src[i];
  return dst[n - 1];
}

// ---------------------------------------------------------------- 4. openmp
// Three-phase parallel scan built on top of the AVX2 kernel above.
int scan_omp(const int* __restrict__ src, int* __restrict__ dst, int n) {
  const int P = omp_get_max_threads();
  std::vector<int> chunk_total(P, 0);
  std::vector<int> chunk_offset(P, 0);
  const int chunk = (n + P - 1) / P;

  // Phase 1: each thread scans its own chunk independently -- no shared state,
  // so no synchronisation needed here.
#pragma omp parallel for schedule(static)
  for (int t = 0; t < P; ++t) {
    const int lo = t * chunk, hi = std::min(lo + chunk, n);
    if (lo < hi) chunk_total[t] = scan_avx2(src + lo, dst + lo, hi - lo);
  }

  // Phase 2: serial exclusive scan over P chunk totals. P is the thread count,
  // not N, so this is O(threads) and negligible next to phase 1 and 3.
  int running = 0;
  for (int t = 0; t < P; ++t) {
    chunk_offset[t] = running;
    running += chunk_total[t];
  }

  // Phase 3: each thread adds its carry-in to every element of its own chunk
  // -- again disjoint memory per thread, no synchronisation.
#pragma omp parallel for schedule(static)
  for (int t = 0; t < P; ++t) {
    const int lo = t * chunk, hi = std::min(lo + chunk, n);
    const int off = chunk_offset[t];
    if (off == 0) continue;
    for (int i = lo; i < hi; ++i) dst[i] += off;
  }
  return n > 0 ? dst[n - 1] : 0;
}

// ----------------------------------------------------------------- driver
//
// Size choice: 2^16 .. 2^24. Below 2^16 the whole array fits in L2 and the
// scan is compute-bound on the carry chain; past 2^22 it's streaming through
// L3/DRAM and the memory-bound AVX2/OpenMP gap over baseline narrows again.
int main(int argc, char** argv) {
  const auto sizes = bench::sizes_from_args(argc, argv, {1 << 16, 1 << 20, 1 << 22, 1 << 24});

  bench::Runner runner("scan", "GB/s", "N");
  runner.set_threads(omp_get_max_threads());

  for (long long Nl : sizes) {
    const int n = (int)Nl;
    int* src = static_cast<int*>(bench::alloc_aligned((size_t)n * sizeof(int), ALIGN));
    int* dst = static_cast<int*>(bench::alloc_aligned((size_t)n * sizeof(int), ALIGN));
    int* ref = static_cast<int*>(bench::alloc_aligned((size_t)n * sizeof(int), ALIGN));
    bench::fill_random_i32(src, n, 3);

    scan_baseline(src, ref, n);
    // Every partial sum is an exact integer sum regardless of the order the
    // tree-scan or the parallel phases combine it in, so the check is exact.
    auto check = [&] { return bench::exact_equal(ref, dst, (size_t)n); };

    std::vector<bench::Variant> variants = {
      {bench::BASELINE, "naive carry chain",
       [&] { scan_baseline(src, dst, n); }, check},
      {bench::CPU_OPT, "4-way unrolled",
       [&] { scan_unrolled(src, dst, n); }, check},
      {bench::SIMD, "SSE4 tree-scan (4-wide)",
       [&] { scan_sse4(src, dst, n); }, check},
      {bench::SIMD, "AVX2 tree-scan (8-wide)",
       [&] { scan_avx2(src, dst, n); }, check},
      {bench::OPENMP, "AVX2 3-phase parallel",
       [&] { scan_omp(src, dst, n); }, check},
    };

    // Read src once, write dst once.
    const double gb = 2.0 * n * sizeof(int) / 1e9;
    runner.run(n, variants, [gb](double ms) { return gb / (ms / 1e3); });

    free(src); free(dst); free(ref);
  }
  std::printf("\nthreads=%d\n", omp_get_max_threads());
  return 0;
}
