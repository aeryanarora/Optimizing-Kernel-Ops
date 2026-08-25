// Single-precision GEMM: C = alpha*A*B + beta*C, row-major, on CPU.
//
// This file walks the standard optimisation ladder, one idea at a time, so the
// contribution of each step is measurable in isolation:
//
//   1. naive        i-j-k. B is walked down a column in the inner loop, so
//                   every inner iteration touches a new cache line -> one miss
//                   per FLOP at large N.
//   2. reordered    i-k-j. Now both B and C are walked along rows in the inner
//                   loop, which is unit-stride and vectorisable. This single
//                   change is usually worth more than everything after it.
//   3. blocked      Cache blocking over all three loops. Works on MC x KC and
//                   KC x NC panels sized to sit in L2, so each element loaded
//                   is reused O(block) times instead of O(1).
//   4. packed_simd  Blocking + explicit AVX2/FMA microkernel with a register
//                   tile (MR x NR accumulators held in ymm registers) and a
//                   packed, contiguous copy of the B panel. The packing pass
//                   costs a copy but makes every microkernel load unit-stride
//                   and removes TLB pressure from striding through B.
//   5. omp          (4) parallelised over the i-panels.
//
// Correctness is checked against the naive version with a relative tolerance,
// because FP addition is not associative -- reordering the k-loop legitimately
// changes the last bits of the result, and an exact comparison would flag the
// fast versions as wrong.

#include <cstring>
#include <immintrin.h>
#include <omp.h>

#include "../../common/bench.h"

#ifndef N_DEFAULT
#define N_DEFAULT 1024
#endif

// Cache block sizes. Rough targets: an MC x KC panel of A and a KC x NC panel
// of B should both fit in L2 alongside the MC x NC block of C.
#ifndef MC
#define MC 128
#endif
#ifndef KC
#define KC 256
#endif
#ifndef NC
#define NC 512
#endif

// Register tile: 6 rows x 16 columns of floats = 6 x 2 ymm accumulators = 12
// registers, leaving room for the A broadcast and B loads within the 16
// available ymm registers.
#define MR 6
#define NR 16

using std::size_t;

// ---------------------------------------------------------------- 1. naive
void gemm_naive(int M, int Nn, int Kk, float alpha, const float* A, const float* B,
                float beta, float* C) {
  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < Nn; ++j) {
      float acc = 0.f;
      for (int k = 0; k < Kk; ++k) acc += A[i * Kk + k] * B[k * Nn + j];
      C[i * Nn + j] = alpha * acc + beta * C[i * Nn + j];
    }
  }
}

// ------------------------------------------------------------ 2. reordered
void gemm_reordered(int M, int Nn, int Kk, float alpha, const float* A,
                    const float* B, float beta, float* C) {
  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < Nn; ++j) C[i * Nn + j] *= beta;
    for (int k = 0; k < Kk; ++k) {
      const float a = alpha * A[i * Kk + k];
      const float* brow = B + k * Nn;
      float* crow = C + i * Nn;
      for (int j = 0; j < Nn; ++j) crow[j] += a * brow[j];
    }
  }
}

// -------------------------------------------------------------- 3. blocked
void gemm_blocked(int M, int Nn, int Kk, float alpha, const float* A,
                  const float* B, float beta, float* C) {
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < Nn; ++j) C[i * Nn + j] *= beta;

  for (int jc = 0; jc < Nn; jc += NC) {
    const int jmax = std::min(jc + NC, Nn);
    for (int kc = 0; kc < Kk; kc += KC) {
      const int kmax = std::min(kc + KC, Kk);
      for (int ic = 0; ic < M; ic += MC) {
        const int imax = std::min(ic + MC, M);
        for (int i = ic; i < imax; ++i) {
          for (int k = kc; k < kmax; ++k) {
            const float a = alpha * A[i * Kk + k];
            const float* brow = B + k * Nn;
            float* crow = C + i * Nn;
            for (int j = jc; j < jmax; ++j) crow[j] += a * brow[j];
          }
        }
      }
    }
  }
}

// --------------------------------------------------- 4. packed AVX2 kernel

// Pack a KC x NR slice of B into contiguous memory in the order the
// microkernel consumes it: all NR columns of k=0, then all of k=1, ...
static inline void pack_B_panel(const float* B, int ldb, int kc_len, int nr_len,
                                float* dst) {
  for (int k = 0; k < kc_len; ++k) {
    const float* src = B + (size_t)k * ldb;
    int j = 0;
    for (; j < nr_len; ++j) dst[(size_t)k * NR + j] = src[j];
    for (; j < NR; ++j) dst[(size_t)k * NR + j] = 0.f;  // zero-pad edge tiles
  }
}

// Pack an MR x KC slice of A so the microkernel's broadcasts are sequential.
static inline void pack_A_panel(const float* A, int lda, int mr_len, int kc_len,
                                float* dst) {
  for (int k = 0; k < kc_len; ++k) {
    int i = 0;
    for (; i < mr_len; ++i) dst[(size_t)k * MR + i] = A[(size_t)i * lda + k];
    for (; i < MR; ++i) dst[(size_t)k * MR + i] = 0.f;
  }
}

// MR x NR microkernel: C_tile += packA * packB, accumulators live in registers
// for the whole k-loop so C is touched only once at the start and end.
static inline void microkernel_6x16(int kc_len, const float* packA,
                                    const float* packB, float alpha, float* C,
                                    int ldc, int mr_len, int nr_len) {
  __m256 c[MR][2];
#pragma unroll
  for (int i = 0; i < MR; ++i) {
    c[i][0] = _mm256_setzero_ps();
    c[i][1] = _mm256_setzero_ps();
  }

  for (int k = 0; k < kc_len; ++k) {
    const __m256 b0 = _mm256_loadu_ps(packB + (size_t)k * NR + 0);
    const __m256 b1 = _mm256_loadu_ps(packB + (size_t)k * NR + 8);
    const float* a = packA + (size_t)k * MR;
#pragma unroll
    for (int i = 0; i < MR; ++i) {
      const __m256 av = _mm256_set1_ps(a[i]);
      c[i][0] = _mm256_fmadd_ps(av, b0, c[i][0]);
      c[i][1] = _mm256_fmadd_ps(av, b1, c[i][1]);
    }
  }

  const __m256 va = _mm256_set1_ps(alpha);
  alignas(32) float tmp[NR];
  for (int i = 0; i < mr_len; ++i) {
    _mm256_store_ps(tmp + 0, _mm256_mul_ps(c[i][0], va));
    _mm256_store_ps(tmp + 8, _mm256_mul_ps(c[i][1], va));
    float* crow = C + (size_t)i * ldc;
    for (int j = 0; j < nr_len; ++j) crow[j] += tmp[j];
  }
}

void gemm_packed_simd(int M, int Nn, int Kk, float alpha, const float* A,
                      const float* B, float beta, float* C) {
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < Nn; ++j) C[i * Nn + j] *= beta;

  float* packA = (float*)bench::alloc_aligned((size_t)MR * KC * sizeof(float));
  float* packB = (float*)bench::alloc_aligned((size_t)KC * NR * sizeof(float));

  for (int kc = 0; kc < Kk; kc += KC) {
    const int kc_len = std::min(KC, Kk - kc);
    for (int jc = 0; jc < Nn; jc += NR) {
      const int nr_len = std::min(NR, Nn - jc);
      pack_B_panel(B + (size_t)kc * Nn + jc, Nn, kc_len, nr_len, packB);
      for (int ic = 0; ic < M; ic += MR) {
        const int mr_len = std::min(MR, M - ic);
        pack_A_panel(A + (size_t)ic * Kk + kc, Kk, mr_len, kc_len, packA);
        microkernel_6x16(kc_len, packA, packB, alpha, C + (size_t)ic * Nn + jc, Nn,
                         mr_len, nr_len);
      }
    }
  }
  free(packA);
  free(packB);
}

// ------------------------------------------------------------------ 5. omp
void gemm_omp(int M, int Nn, int Kk, float alpha, const float* A, const float* B,
              float beta, float* C) {
#pragma omp parallel for schedule(static)
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < Nn; ++j) C[i * Nn + j] *= beta;

  // Parallelise over row panels of C. Each thread owns a disjoint set of C
  // rows, so there is no write sharing and no need for atomics -- and because
  // panels are MR rows tall (a multiple of a cache line for MR>=6 floats plus
  // row stride), threads do not share cache lines on the output either.
#pragma omp parallel
  {
    float* packA = (float*)bench::alloc_aligned((size_t)MR * KC * sizeof(float));
    float* packB = (float*)bench::alloc_aligned((size_t)KC * NR * sizeof(float));

    const int n_panels = (M + MR - 1) / MR;
#pragma omp for schedule(static)
    for (int p = 0; p < n_panels; ++p) {
      const int ic = p * MR;
      const int mr_len = std::min(MR, M - ic);
      for (int kc = 0; kc < Kk; kc += KC) {
        const int kc_len = std::min(KC, Kk - kc);
        pack_A_panel(A + (size_t)ic * Kk + kc, Kk, mr_len, kc_len, packA);
        for (int jc = 0; jc < Nn; jc += NR) {
          const int nr_len = std::min(NR, Nn - jc);
          pack_B_panel(B + (size_t)kc * Nn + jc, Nn, kc_len, nr_len, packB);
          microkernel_6x16(kc_len, packA, packB, alpha, C + (size_t)ic * Nn + jc,
                           Nn, mr_len, nr_len);
        }
      }
    }
    free(packA);
    free(packB);
  }
}

// ----------------------------------------------------------------- driver
//
// Size choice: N = 256 .. 1536. At N=256 all three matrices (768 KB) fit in a
// typical L2/L3, so blocking has little to do and the SIMD kernel dominates. By
// N=1024 the working set (12 MB) exceeds most L3s, which is where cache
// blocking starts paying and where the naive i-j-k version collapses.
int main(int argc, char** argv) {
  const auto sizes = bench::sizes_from_args(argc, argv, {256, 512, 1024, 1536});

  bench::Runner runner("gemm", "GFLOP/s", "N");
  runner.set_threads(omp_get_max_threads());

  for (long long Nsz : sizes) {
    const int M = (int)Nsz, Nn = (int)Nsz, Kk = (int)Nsz;
    const float alpha = 1.0f, beta = 0.0f;
    const size_t szA = (size_t)M * Kk, szB = (size_t)Kk * Nn, szC = (size_t)M * Nn;

    float* A = bench::alloc_n<float>(szA);
    float* B = bench::alloc_n<float>(szB);
    float* C = bench::alloc_n<float>(szC);
    float* Cref = bench::alloc_n<float>(szC);
    bench::fill_random(A, szA, 1);
    bench::fill_random(B, szB, 2);

    // Establish the reference result once, outside the timed loop.
    std::memset(Cref, 0, szC * sizeof(float));
    gemm_naive(M, Nn, Kk, alpha, A, B, beta, Cref);

    // Reassociating a K-term float sum accumulates O(K*eps) of legitimate
    // difference, so the tolerance has to scale with K.
    const double tol = 1e-6 * Kk;
    auto check = [&] { return bench::almost_equal(Cref, C, szC, tol); };
    auto reset = [&] { std::memset(C, 0, szC * sizeof(float)); };

    std::vector<bench::Variant> variants = {
      {bench::BASELINE, "naive i-j-k",
       [&] { reset(); gemm_naive(M, Nn, Kk, alpha, A, B, beta, C); }, check},
      {bench::CPU_OPT, "reordered i-k-j",
       [&] { reset(); gemm_reordered(M, Nn, Kk, alpha, A, B, beta, C); }, check},
      {bench::CPU_OPT, "cache blocked",
       [&] { reset(); gemm_blocked(M, Nn, Kk, alpha, A, B, beta, C); }, check},
      {bench::SIMD, "packed AVX2+FMA 6x16",
       [&] { reset(); gemm_packed_simd(M, Nn, Kk, alpha, A, B, beta, C); }, check},
      {bench::OPENMP, "packed AVX2 + OpenMP",
       [&] { reset(); gemm_omp(M, Nn, Kk, alpha, A, B, beta, C); }, check},
    };

    const double gflop = 2.0 * M * Nn * Kk / 1e9;  // one mul + one add per (i,j,k)
    runner.run(Nsz, variants, [gflop](double ms) { return gflop / (ms / 1e3); });

    free(A); free(B); free(C); free(Cref);
  }
  std::printf("\nblocking: MC=%d KC=%d NC=%d | register tile: %dx%d | threads=%d\n",
              MC, KC, NC, MR, NR, omp_get_max_threads());
  return 0;
}
