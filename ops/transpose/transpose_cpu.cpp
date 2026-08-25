// Out-of-place matrix transpose: B = A^T, row-major, float.
//
// Transpose does zero arithmetic -- it is a pure memory-movement kernel, so the
// only meaningful metric is effective bandwidth (read A + write B = 2*N*N*4
// bytes). That makes it the cleanest demonstration in the repo of the fact that
// *access pattern alone* determines performance.
//
//   1. naive     B[j*N+i] = A[i*N+j]. Reads A along a row (unit stride, good)
//                but writes B down a column (stride N). Every write touches a
//                new cache line, so a 64-byte line is fetched, 4 bytes are
//                written, and it is evicted before the other 60 are used --
//                16x write amplification for float.
//   2. blocked   Process TILE x TILE sub-blocks. Both the read and write side
//                stay inside a small working set, so lines are fully consumed
//                before eviction. TILE is chosen so a tile row of A and of B
//                co-reside in L1 without conflict-missing against each other.
//   3. simd      Blocked + an 8x8 in-register transpose using AVX2 unpack /
//                permute. Eight rows are loaded as ymm registers, transposed
//                entirely in registers with no memory traffic, then stored as
//                eight unit-stride rows. This removes the strided store
//                completely: both sides of the copy are now sequential.
//   4. openmp    (3) parallelised over tile rows.
//
// Note the diagonal: a naive transpose is also a textbook cache-conflict case.
// When N is a power of two, A[i*N+j] and B[j*N+i] can map to the same L1 set,
// so the blocked version's win is partly conflict avoidance, not just reuse.

#include <immintrin.h>
#include <omp.h>

#include "../../common/bench.h"

#define STR_(x) #x
#define STR(x) STR_(x)

#ifndef TILE
#define TILE 32
#endif

// ---------------------------------------------------------------- 1. naive
void transpose_naive(int N, const float* __restrict A, float* __restrict B) {
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) B[(size_t)j * N + i] = A[(size_t)i * N + j];
}

// -------------------------------------------------------------- 2. blocked
void transpose_blocked(int N, const float* __restrict A, float* __restrict B) {
  for (int ii = 0; ii < N; ii += TILE) {
    const int imax = std::min(ii + TILE, N);
    for (int jj = 0; jj < N; jj += TILE) {
      const int jmax = std::min(jj + TILE, N);
      for (int i = ii; i < imax; ++i)
        for (int j = jj; j < jmax; ++j)
          B[(size_t)j * N + i] = A[(size_t)i * N + j];
    }
  }
}

// ------------------------------------------------------- 3. AVX2 8x8 SIMD

// Transpose an 8x8 float block held in eight ymm registers, entirely in
// registers. Three rounds of shuffles: unpacklo/hi pairs adjacent elements,
// shuffle_ps pairs 2-element groups, permute2f128 swaps the 128-bit lanes.
static inline void transpose8x8_avx(__m256& r0, __m256& r1, __m256& r2, __m256& r3,
                                    __m256& r4, __m256& r5, __m256& r6, __m256& r7) {
  __m256 t0 = _mm256_unpacklo_ps(r0, r1);
  __m256 t1 = _mm256_unpackhi_ps(r0, r1);
  __m256 t2 = _mm256_unpacklo_ps(r2, r3);
  __m256 t3 = _mm256_unpackhi_ps(r2, r3);
  __m256 t4 = _mm256_unpacklo_ps(r4, r5);
  __m256 t5 = _mm256_unpackhi_ps(r4, r5);
  __m256 t6 = _mm256_unpacklo_ps(r6, r7);
  __m256 t7 = _mm256_unpackhi_ps(r6, r7);

  __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44);
  __m256 s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
  __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44);
  __m256 s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
  __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44);
  __m256 s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
  __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44);
  __m256 s7 = _mm256_shuffle_ps(t5, t7, 0xEE);

  r0 = _mm256_permute2f128_ps(s0, s4, 0x20);
  r1 = _mm256_permute2f128_ps(s1, s5, 0x20);
  r2 = _mm256_permute2f128_ps(s2, s6, 0x20);
  r3 = _mm256_permute2f128_ps(s3, s7, 0x20);
  r4 = _mm256_permute2f128_ps(s0, s4, 0x31);
  r5 = _mm256_permute2f128_ps(s1, s5, 0x31);
  r6 = _mm256_permute2f128_ps(s2, s6, 0x31);
  r7 = _mm256_permute2f128_ps(s3, s7, 0x31);
}

static inline void transpose_block_8x8(int N, const float* A, float* B) {
  __m256 r0 = _mm256_loadu_ps(A + 0 * N);
  __m256 r1 = _mm256_loadu_ps(A + 1 * N);
  __m256 r2 = _mm256_loadu_ps(A + 2 * N);
  __m256 r3 = _mm256_loadu_ps(A + 3 * N);
  __m256 r4 = _mm256_loadu_ps(A + 4 * N);
  __m256 r5 = _mm256_loadu_ps(A + 5 * N);
  __m256 r6 = _mm256_loadu_ps(A + 6 * N);
  __m256 r7 = _mm256_loadu_ps(A + 7 * N);
  transpose8x8_avx(r0, r1, r2, r3, r4, r5, r6, r7);
  _mm256_storeu_ps(B + 0 * N, r0);
  _mm256_storeu_ps(B + 1 * N, r1);
  _mm256_storeu_ps(B + 2 * N, r2);
  _mm256_storeu_ps(B + 3 * N, r3);
  _mm256_storeu_ps(B + 4 * N, r4);
  _mm256_storeu_ps(B + 5 * N, r5);
  _mm256_storeu_ps(B + 6 * N, r6);
  _mm256_storeu_ps(B + 7 * N, r7);
}

void transpose_simd(int N, const float* __restrict A, float* __restrict B) {
  const int Nb = (N / 8) * 8;  // 8x8-aligned region
  for (int ii = 0; ii < Nb; ii += TILE) {
    const int imax = std::min(ii + TILE, Nb);
    for (int jj = 0; jj < Nb; jj += TILE) {
      const int jmax = std::min(jj + TILE, Nb);
      for (int i = ii; i < imax; i += 8)
        for (int j = jj; j < jmax; j += 8)
          transpose_block_8x8(N, A + (size_t)i * N + j, B + (size_t)j * N + i);
    }
  }
  // Scalar cleanup for the ragged right/bottom edge when N % 8 != 0.
  for (int i = 0; i < N; ++i)
    for (int j = (i < Nb ? Nb : 0); j < N; ++j)
      B[(size_t)j * N + i] = A[(size_t)i * N + j];
  for (int i = Nb; i < N; ++i)
    for (int j = 0; j < N; ++j) B[(size_t)j * N + i] = A[(size_t)i * N + j];
}

// ------------------------------------------------------------------ 4. omp
void transpose_omp(int N, const float* __restrict A, float* __restrict B) {
  const int Nb = (N / 8) * 8;
  // Parallelise over tile rows: each thread writes a disjoint horizontal band
  // of B, so no two threads ever touch the same output cache line.
#pragma omp parallel for schedule(static)
  for (int ii = 0; ii < Nb; ii += TILE) {
    const int imax = std::min(ii + TILE, Nb);
    for (int jj = 0; jj < Nb; jj += TILE) {
      const int jmax = std::min(jj + TILE, Nb);
      for (int i = ii; i < imax; i += 8)
        for (int j = jj; j < jmax; j += 8)
          transpose_block_8x8(N, A + (size_t)i * N + j, B + (size_t)j * N + i);
    }
  }
  for (int i = 0; i < N; ++i)
    for (int j = (i < Nb ? Nb : 0); j < N; ++j)
      B[(size_t)j * N + i] = A[(size_t)i * N + j];
  for (int i = Nb; i < N; ++i)
    for (int j = 0; j < N; ++j) B[(size_t)j * N + i] = A[(size_t)i * N + j];
}

// ----------------------------------------------------------------- driver
//
// Size choice: N = 1024 .. 8192. Below ~1024 the whole matrix fits in L2 and
// the strided-write penalty never materialises, so the naive version looks
// deceptively fine. The interesting regime is N*N*4 >> L3.
int main(int argc, char** argv) {
  const auto sizes = bench::sizes_from_args(argc, argv, {1024, 2048, 4096, 8192});

  bench::Runner runner("transpose", "GB/s", "N");
  runner.set_threads(omp_get_max_threads());

  for (long long Nl : sizes) {
    const int N = (int)Nl;
    const size_t n = (size_t)N * N;

    float* A = bench::alloc_n<float>(n);
    float* B = bench::alloc_n<float>(n);
    float* Bref = bench::alloc_n<float>(n);
    bench::fill_random(A, n, 7);

    transpose_naive(N, A, Bref);
    // Transpose only moves bytes, it never recomputes them, so the comparison
    // is exact -- no floating-point tolerance needed here.
    auto check = [&] { return bench::exact_equal(Bref, B, n); };
    auto reset = [&] { std::memset(B, 0, n * sizeof(float)); };

    std::vector<bench::Variant> variants = {
      {bench::BASELINE, "naive (strided store)",
       [&] { reset(); transpose_naive(N, A, B); }, check},
      {bench::CPU_OPT, "cache blocked " STR(TILE) "x" STR(TILE),
       [&] { reset(); transpose_blocked(N, A, B); }, check},
      {bench::SIMD, "AVX2 8x8 in-register",
       [&] { reset(); transpose_simd(N, A, B); }, check},
      {bench::OPENMP, "AVX2 8x8 + OpenMP",
       [&] { reset(); transpose_omp(N, A, B); }, check},
    };

    // Read A once, write B once.
    const double gb = 2.0 * n * sizeof(float) / 1e9;
    runner.run(N, variants, [gb](double ms) { return gb / (ms / 1e3); });

    free(A); free(B); free(Bref);
  }
  std::printf("\ntile=%d | threads=%d\n", TILE, omp_get_max_threads());
  return 0;
}
