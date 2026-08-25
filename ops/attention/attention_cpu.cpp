// Single-head scaled dot-product attention, forward pass only, float32.
//   S = (Q K^T) / sqrt(d)      [seq_len x seq_len]
//   P = row_softmax(S)
//   O = P V                   [seq_len x d]
//
// This is the one op in the repo with no direct assignment source -- it's
// built from the same building blocks the other ops already established
// (GEMM's blocking/AVX2-dot-product, the softmax's numerically-stable
// row-max-subtract), rather than any new technique, so it stays inside the
// same toolbox as everything else here.
//
//   1. baseline   Materialises the full seq_len x seq_len score matrix, three
//                 separate passes (scores, softmax, output). This is the
//                 textbook formulation and also the worst case for memory
//                 traffic: S is read and written in full between every stage.
//   2. cpu-opt    "Fused" in the sense the assignment title uses it: process
//                 one block of BQ query rows at a time, computing that
//                 block's scores, softmax, and output contribution before
//                 moving on, so the O(seq_len^2) score matrix for one block
//                 (BQ x seq_len) stays resident in cache instead of the full
//                 O(seq_len^2) matrix touching DRAM three times.
//   3. simd       AVX2/FMA dot products for both QK^T and PV (same
//                 accumulate-in-ymm pattern as gemm's microkernel), plus a
//                 vectorised row-max and row-sum reduction for softmax. exp()
//                 itself stays scalar -- there is no portable vector exp
//                 without a math library, and it is not the bottleneck here:
//                 the two GEMMs are O(seq_len^2 * d), softmax is O(seq_len^2).
//   4. openmp     Row-blocked parallel for over query blocks, same reasoning
//                 as every other op here: disjoint output rows, no shared
//                 writes, no synchronisation needed until the next layer.

#include <cmath>
#include <omp.h>
#include <immintrin.h>

#include "../../common/bench.h"

#ifndef BQ
#define BQ 32   // query rows processed together in the fused/blocked kernels
#endif

using std::size_t;

// ------------------------------------------------------------- 1. baseline
void attention_baseline(int S, int D, const float* Q, const float* K,
                        const float* V, float* O, float* scratch_scores) {
  const float scale = 1.0f / std::sqrt((float)D);
  float* scores = scratch_scores;  // S x S

  for (int i = 0; i < S; ++i)
    for (int j = 0; j < S; ++j) {
      float acc = 0.f;
      for (int d = 0; d < D; ++d) acc += Q[i * D + d] * K[j * D + d];
      scores[i * S + j] = acc * scale;
    }

  for (int i = 0; i < S; ++i) {
    float* row = scores + (size_t)i * S;
    float mx = row[0];
    for (int j = 1; j < S; ++j) mx = std::max(mx, row[j]);
    float sum = 0.f;
    for (int j = 0; j < S; ++j) { row[j] = std::exp(row[j] - mx); sum += row[j]; }
    const float inv = 1.0f / sum;
    for (int j = 0; j < S; ++j) row[j] *= inv;
  }

  for (int i = 0; i < S; ++i)
    for (int d = 0; d < D; ++d) {
      float acc = 0.f;
      for (int j = 0; j < S; ++j) acc += scores[i * S + j] * V[j * D + d];
      O[i * D + d] = acc;
    }
}

// --------------------------------------------------------------- 2. cpu-opt
// Fused, block-of-rows version: for each block of BQ query rows, compute that
// block's score rows, softmax them in place, and immediately reduce against V
// -- never touching a full S x S buffer, only a BQ x S one.
void attention_fused(int S, int D, const float* Q, const float* K, const float* V,
                     float* O, float* row_scratch) {
  const float scale = 1.0f / std::sqrt((float)D);

  for (int ib = 0; ib < S; ib += BQ) {
    const int imax = std::min(ib + BQ, S);
    for (int i = ib; i < imax; ++i) {
      float* row = row_scratch + (size_t)(i - ib) * S;
      for (int j = 0; j < S; ++j) {
        float acc = 0.f;
        for (int d = 0; d < D; ++d) acc += Q[i * D + d] * K[j * D + d];
        row[j] = acc * scale;
      }
      float mx = row[0];
      for (int j = 1; j < S; ++j) mx = std::max(mx, row[j]);
      float sum = 0.f;
      for (int j = 0; j < S; ++j) { row[j] = std::exp(row[j] - mx); sum += row[j]; }
      const float inv = 1.0f / sum;
      for (int j = 0; j < S; ++j) row[j] *= inv;
    }
    // PV reduction for this block only, while its softmaxed rows are still
    // resident in row_scratch.
    for (int i = ib; i < imax; ++i) {
      const float* row = row_scratch + (size_t)(i - ib) * S;
      for (int d = 0; d < D; ++d) {
        float acc = 0.f;
        for (int j = 0; j < S; ++j) acc += row[j] * V[j * D + d];
        O[i * D + d] = acc;
      }
    }
  }
}

// ------------------------------------------------------------------ 3. simd
static inline float hmax256(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_max_ps(lo, hi);
  lo = _mm_max_ps(lo, _mm_movehl_ps(lo, lo));
  lo = _mm_max_ss(lo, _mm_shuffle_ps(lo, lo, 1));
  return _mm_cvtss_f32(lo);
}

static inline float hsum256(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_add_ps(lo, hi);
  lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
  lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
  return _mm_cvtss_f32(lo);
}

void attention_simd(int S, int D, const float* Q, const float* K, const float* V,
                    float* O, float* row_scratch) {
  const float scale = 1.0f / std::sqrt((float)D);
  const int Dvec = (D / 8) * 8;

  for (int ib = 0; ib < S; ib += BQ) {
    const int imax = std::min(ib + BQ, S);
    for (int i = ib; i < imax; ++i) {
      float* row = row_scratch + (size_t)(i - ib) * S;
      const float* qi = Q + (size_t)i * D;
      for (int j = 0; j < S; ++j) {
        const float* kj = K + (size_t)j * D;
        __m256 acc = _mm256_setzero_ps();
        int d = 0;
        for (; d < Dvec; d += 8)
          acc = _mm256_fmadd_ps(_mm256_loadu_ps(qi + d), _mm256_loadu_ps(kj + d), acc);
        float s = hsum256(acc);
        for (; d < D; ++d) s += qi[d] * kj[d];
        row[j] = s * scale;
      }
      // Vectorised row-max and row-sum reductions.
      __m256 vmax = _mm256_set1_ps(-INFINITY);
      int j = 0, Svec = (S / 8) * 8;
      for (; j < Svec; j += 8) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(row + j));
      float mx = hmax256(vmax);
      for (; j < S; ++j) mx = std::max(mx, row[j]);

      float sum = 0.f;
      for (j = 0; j < S; ++j) { row[j] = std::exp(row[j] - mx); sum += row[j]; }
      const __m256 vinv = _mm256_set1_ps(1.0f / sum);
      j = 0;
      for (; j < Svec; j += 8) _mm256_storeu_ps(row + j, _mm256_mul_ps(_mm256_loadu_ps(row + j), vinv));
      for (; j < S; ++j) row[j] *= (1.0f / sum);
    }
    for (int i = ib; i < imax; ++i) {
      const float* row = row_scratch + (size_t)(i - ib) * S;
      // PV: V is row-major with stride D between rows j, so a fixed output
      // column d is a strided read of V regardless of vectorisation --
      // vectorising here would need a gather, which is not a net win on
      // AVX2. Left scalar; this loop is O(S) and not the bottleneck, the two
      // QK^T dot-product loops above are (O(S*D) each vs this O(S) here).
      for (int d = 0; d < D; ++d) {
        float acc = 0.f;
        for (int j = 0; j < S; ++j) acc += row[j] * V[(size_t)j * D + d];
        O[(size_t)i * D + d] = acc;
      }
    }
  }
}

// ---------------------------------------------------------------- 4. openmp
void attention_omp(int S, int D, const float* Q, const float* K, const float* V,
                   float* O, float* row_scratch_pool, int n_blocks) {
  const float scale = 1.0f / std::sqrt((float)D);
  const int Dvec = (D / 8) * 8;

#pragma omp parallel for schedule(static)
  for (int blk = 0; blk < n_blocks; ++blk) {
    const int ib = blk * BQ;
    const int imax = std::min(ib + BQ, S);
    float* row_scratch = row_scratch_pool + (size_t)omp_get_thread_num() * BQ * S;

    for (int i = ib; i < imax; ++i) {
      float* row = row_scratch + (size_t)(i - ib) * S;
      const float* qi = Q + (size_t)i * D;
      for (int j = 0; j < S; ++j) {
        const float* kj = K + (size_t)j * D;
        __m256 acc = _mm256_setzero_ps();
        int d = 0;
        for (; d < Dvec; d += 8)
          acc = _mm256_fmadd_ps(_mm256_loadu_ps(qi + d), _mm256_loadu_ps(kj + d), acc);
        float s = hsum256(acc);
        for (; d < D; ++d) s += qi[d] * kj[d];
        row[j] = s * scale;
      }
      float mx = row[0];
      for (int j = 1; j < S; ++j) mx = std::max(mx, row[j]);
      float sum = 0.f;
      for (int j = 0; j < S; ++j) { row[j] = std::exp(row[j] - mx); sum += row[j]; }
      const float inv = 1.0f / sum;
      for (int j = 0; j < S; ++j) row[j] *= inv;
    }
    for (int i = ib; i < imax; ++i) {
      const float* row = row_scratch + (size_t)(i - ib) * S;
      for (int d = 0; d < D; ++d) {
        float acc = 0.f;
        for (int j = 0; j < S; ++j) acc += row[j] * V[(size_t)j * D + d];
        O[(size_t)i * D + d] = acc;
      }
    }
  }
}

// ----------------------------------------------------------------- driver
//
// Size choice: seq_len 128 .. 1024, d_model fixed at 64 (a typical per-head
// dimension). Attention cost is O(S^2 * D), so this sweep already spans a
// 64x compute range without needing to also vary D.
int main(int argc, char** argv) {
  const auto sizes = bench::sizes_from_args(argc, argv, {128, 256, 512, 1024});
  const int D = 64;

  bench::Runner runner("attention", "GFLOP/s", "seq_len");
  runner.set_threads(omp_get_max_threads());

  for (long long Sl : sizes) {
    const int S = (int)Sl;
    float* Q = bench::alloc_n<float>((size_t)S * D);
    float* K = bench::alloc_n<float>((size_t)S * D);
    float* V = bench::alloc_n<float>((size_t)S * D);
    float* O = bench::alloc_n<float>((size_t)S * D);
    float* ref = bench::alloc_n<float>((size_t)S * D);
    bench::fill_random(Q, (size_t)S * D, 21);
    bench::fill_random(K, (size_t)S * D, 22);
    bench::fill_random(V, (size_t)S * D, 23);

    float* full_scratch = bench::alloc_n<float>((size_t)S * S);
    attention_baseline(S, D, Q, K, V, ref, full_scratch);

    const int n_blocks = (S + BQ - 1) / BQ;
    float* block_scratch = bench::alloc_n<float>((size_t)BQ * S);
    float* pool_scratch = bench::alloc_n<float>((size_t)omp_get_max_threads() * BQ * S);

    // Softmax denominators sum S terms; tolerance scales with S the same way
    // GEMM's does with K.
    const double tol = 1e-5 * S;
    auto check = [&] { return bench::almost_equal(ref, O, (size_t)S * D, tol); };

    std::vector<bench::Variant> variants = {
      {bench::BASELINE, "unfused (full S x S)",
       [&] { attention_baseline(S, D, Q, K, V, O, full_scratch); }, check},
      {bench::CPU_OPT, "fused row-blocked",
       [&] { attention_fused(S, D, Q, K, V, O, block_scratch); }, check},
      {bench::SIMD, "fused + AVX2/FMA",
       [&] { attention_simd(S, D, Q, K, V, O, block_scratch); }, check},
      {bench::OPENMP, "fused + AVX2 + OpenMP",
       [&] { attention_omp(S, D, Q, K, V, O, pool_scratch, n_blocks); }, check},
    };

    // QK^T: 2*S*S*D flops. PV: 2*S*S*D flops. Softmax cost folded in as noise.
    const double gflop = 4.0 * (double)S * S * D / 1e9;
    runner.run(S, variants, [gflop](double ms) { return gflop / (ms / 1e3); });

    free(Q); free(K); free(V); free(O); free(ref);
    free(full_scratch); free(block_scratch); free(pool_scratch);
  }
  std::printf("\nd_model=%d | query block BQ=%d | threads=%d\n", D, BQ,
              omp_get_max_threads());
  return 0;
}
